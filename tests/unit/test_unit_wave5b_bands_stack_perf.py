"""Wave 5B unit tests: stored-bands compile-bloat kill, pre-mirrored border-mixing CG,
fused shard_map Stack._spread_program/_collect_program, and Preparation._fields cleanup.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402
from common import collectives  # noqa: E402
from gw.forces import bands, energies, planewaves as pw, preparation as prep_mod  # noqa: E402
from gw.forces.preparation import Joined, Preparation, Stack  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield


@pytest.fixture(scope="module")
def cpu_mesh_1x1():
    devs = np.array(jax.devices("cpu")[:1]).reshape(1, 1)
    return Mesh(devs, ("x", "y"))


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _hermitian(rng, *shape):
    a = _random(rng, *shape)
    return 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))


def _face(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.FACE))


def _rows(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.ROWS))


# ---------------------------------------------------------------------------
# 1. Pre-mirrored overlaps / project_out_rows & border-mixing / following CG
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mesh_name", ["1x1", "2x2"])
@pytest.mark.parametrize("dtype", [np.complex128, np.float64])
@pytest.mark.parametrize("n_k,n_l,n_r", [(1, 8, 12), (2, 12, 12), (1, 12, 8)])
def test_overlaps_and_project_out_rows_mirrored_parity_and_zero_transpose_comm(
    cpu_mesh_1x1, cpu_mesh_2x2, monkeypatch, mesh_name, dtype, n_k, n_l, n_r,
):
    """overlaps(mirrored_right=True) and project_out_rows(mirrored_basis=...) match < 1e-14 with 0 basis ppermutes."""
    mesh = cpu_mesh_1x1 if mesh_name == "1x1" else cpu_mesh_2x2
    rng = np.random.default_rng(501 + n_k * 17 + n_l * 7 + n_r + (0 if dtype is np.float64 else 100))
    n_g = 29

    # Build orthonormal basis rows and arbitrary x rows
    basis_np = np.zeros((n_k, n_r, n_g), dtype=dtype)
    for ik in range(n_k):
        raw = rng.normal(size=(n_g, n_r)) if dtype is np.float64 else _random(rng, n_g, n_r)
        q, _ = np.linalg.qr(raw)
        basis_np[ik] = q.T
    x_np = rng.normal(size=(n_k, n_l, n_g)) if dtype is np.float64 else _random(rng, n_k, n_l, n_g)

    x_sh = _rows(x_np, mesh)
    basis_sh = _rows(basis_np, mesh)
    mir_basis = pw.mirror_rows(basis_sh, mesh)
    assert mir_basis.sharding == NamedSharding(mesh, pw.MIRRORED_ROWS)

    # 1. Exact parity of overlaps(..., mirrored_right=True) vs overlaps(..., mirrored_right=False)
    ov_ref = pw.overlaps(x_sh, basis_sh, mesh)
    ov_mir = pw.overlaps(x_sh, mir_basis, mesh, mirrored_right=True)
    assert ov_mir.sharding == ov_ref.sharding
    np.testing.assert_allclose(np.asarray(ov_mir), np.asarray(ov_ref), atol=1e-14, rtol=1e-14)

    # 2. Exact parity of project_out_rows(..., mirrored_basis=mir_basis) vs unmirrored
    proj_ref = pw.project_out_rows(x_sh, basis_sh, mesh)
    proj_mir = pw.project_out_rows(x_sh, basis_sh, mesh, mirrored_basis=mir_basis)
    assert proj_mir.sharding == proj_ref.sharding
    np.testing.assert_allclose(np.asarray(proj_mir), np.asarray(proj_ref), atol=1e-14, rtol=1e-14)

    # Verify orthogonality: <basis | proj_mir> == 0
    resid = np.asarray(pw.overlaps(basis_sh, proj_mir, mesh))
    np.testing.assert_allclose(resid, 0.0, atol=1e-13)

    # 3. On 2x2 mesh: prove mirrored _overlap_program & _combine_program emit ZERO to_transpose_partner calls!
    if mesh_name == "2x2" and dtype is np.complex128 and (n_k, n_l, n_r) == (1, 8, 12):
        pw._overlap_program.cache_clear()
        pw._combine_program.cache_clear()
        transpose_calls = []
        orig_ttp = collectives.to_transpose_partner

        def _spy_ttp(*a, **kw):
            transpose_calls.append(1)
            return orig_ttp(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(collectives, "to_transpose_partner", _spy_ttp)
            # Mirrored path traces ZERO to_transpose_partner calls!
            ov_m = pw.overlaps(x_sh, mir_basis, mesh, mirrored_right=True)
            _ = pw.combine(ov_m, mir_basis, mesh, conj=True, mirrored=True)
            assert len(transpose_calls) == 0, f"mirrored path invoked to_transpose_partner {len(transpose_calls)} times"
            # Unmirrored path traces 2 to_transpose_partner calls (1 in overlaps + 1 in combine)
            ov_u = pw.overlaps(x_sh, basis_sh, mesh)
            _ = pw.combine(ov_u, basis_sh, mesh, conj=True)
            assert len(transpose_calls) == 2

    mir_basis.delete()


def test_internal_bands_and_following_pre_mirror_once_and_release_cleanly(cpu_mesh_2x2, monkeypatch):
    """_internal_bands and _following pre-mirror bands.rows once, match unmirrored CG < 1e-13, and delete on exit."""
    from lxkit import memory as lx_mem

    mesh, rng = cpu_mesh_2x2, np.random.default_rng(502)
    n_k, n_occ, n_b, n_g = 1, 4, 12, 27
    q_orth, _ = np.linalg.qr(_random(rng, n_g, n_b))
    c_all = q_orth.T[None]
    energy = np.array([[-1.5, -1.0, -0.6, -0.2, 0.3, 0.6, 0.9, 1.2, 1.6, 3.2, 3.8, 4.2]])

    rows_b = _rows(c_all, mesh)
    rows_o = _rows(c_all[:, :n_occ], mesh)
    orb_b = pw.Orbitals(rows_b, None, energy, 0, n_b)
    orb_o = pw.Orbitals(rows_o, None, energy[:, :n_occ], 0, n_occ)

    h_diag = np.linspace(5.0, 12.0, n_g)
    field = NS(
        short_waves=pw.everywhere((1.0 / h_diag)[None, None, :], mesh),
        shifted=lambda x, orb: x * pw.everywhere(h_diag[None, None, :] - orb.energy[..., None], mesh),
        as_complex=lambda x: x,
    )
    sb = NS(mesh=mesh, bands=orb_b, occupied=orb_o)
    prep = NS(mesh=mesh, n_occ=n_occ, device_budget=1e9, receipt={})
    work = NS(prep=prep, stored=sb, field=field)
    back = bands.Backward(sb)
    back.open = _rows(_random(rng, n_k, n_b, n_g), mesh)
    back.final = _rows(_random(rng, n_k, n_occ, n_g), mesh)
    back.mixing = _face(_hermitian(rng, n_k, n_b, n_b), mesh)

    # 1. Run _internal_bands with tiny room (unmirrored reference)
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 64)
        sl_ref = energies.Slope(rhs=jnp.zeros_like(rows_o))
        energies._internal_bands(work, back, sl_ref)

    # 2. Run _internal_bands with ample room: mirror_rows called ONCE and freed on exit!
    mirrored_bufs = []
    orig_mirror = bands.mirror_rows

    def _spy_mirror(r, m):
        buf = orig_mirror(r, m)
        mirrored_bufs.append(buf)
        return buf

    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 34)
        mp.setattr(bands, "mirror_rows", _spy_mirror)
        sl_mir = energies.Slope(rhs=jnp.zeros_like(rows_o))
        energies._internal_bands(work, back, sl_mir)

    assert len(mirrored_bufs) == 1
    assert mirrored_bufs[0].is_deleted()
    np.testing.assert_allclose(np.asarray(sl_mir.rhs), np.asarray(sl_ref.rhs), atol=1e-13)
    np.testing.assert_allclose(np.asarray(sl_mir.pairs[-1][1]), np.asarray(sl_ref.pairs[-1][1]), atol=1e-13)

    # 3. Verify _following ALSO mirrors once, matches < 1e-13, and deletes mir_bands even on CG exception!
    own = pw.Orbitals(_rows(c_all[:, 2:6], mesh), None, energy[:, 2:6], 2, 4)
    outer_stub = NS(orbitals=own, open=_rows(_random(rng, n_k, 4, n_g), mesh))
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 64)
        chi_ref = energies._following(work, outer_stub, back)

    mirrored_bufs.clear()
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 34)
        mp.setattr(bands, "mirror_rows", _spy_mirror)
        chi_mir = energies._following(work, outer_stub, back)

    assert len(mirrored_bufs) == 1 and mirrored_bufs[0].is_deleted()
    np.testing.assert_allclose(np.asarray(chi_mir), np.asarray(chi_ref), atol=1e-13)

    # Exception inside CG must still release mir_bands in finally!
    mirrored_bufs.clear()
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 34)
        mp.setattr(bands, "mirror_rows", _spy_mirror)
        mp.setattr(energies, "conjugate_gradients", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cg_boom")))
        with pytest.raises(RuntimeError, match="cg_boom"):
            energies._internal_bands(work, back, energies.Slope(rhs=jnp.zeros_like(rows_o)))
    assert len(mirrored_bufs) == 1 and mirrored_bufs[0].is_deleted()


# ---------------------------------------------------------------------------
# 2. StoredBands balanced chunking, 2-width range, & exchange_minus_xc reuse
# ---------------------------------------------------------------------------

def test_balanced_chunk_zero_remainder_and_compile_count_reduction(cpu_mesh_2x2, monkeypatch):
    """Balanced chunk eliminates remainder on 537 (3x179), matches n=3 to n=5, and eliminates empty-bucket compiles."""
    # Direct arithmetic verification on Hackmanite dimensions (per_rank=537, self.chunk=110, room=2 -> raw=220)
    for per_rank, base_chunk, room, n, want_chunk in (
        (537, 110, 2, 5, 179),                                      # 537 = 3 * 179 (exact 0 remainder!)
        (537, 110, 2, 3, 179),                                      # exchange_minus_xc (n=3) matches response_terms (n=5)!
        (16, 5, 1, 5, 4),                                           # 16 = 4 * 4 (0 remainder vs 5+5+5+1)
        (16, 5, 1, 3, 4),                                           # n=3 matches n=5
    ):
        n_ref = max(n, 5)
        raw_chunk = max(1, min(per_rank, room * 5 * base_chunk // n_ref))
        n_chunks = -(-per_rank // raw_chunk)
        chunk = -(-per_rank // n_chunks)
        assert chunk == want_chunk
        assert chunk <= raw_chunk
        assert per_rank % chunk == 0

    # End-to-end compile-count & parity verification across 14 minimax times + exchange_minus_xc!
    from lxkit import memory as lx_mem
    from tests.unit.test_unit_wave4e_bands_hbm import _make_gamma_system

    mesh, rng = cpu_mesh_2x2, np.random.default_rng(503)
    n_occ, n_b = 4, 20                                              # hybrid: l_occ=1, l_emp=4, l_tot=5
    spheres, c_all, energy, meta, n_mu = _make_gamma_system(rng, n_b, n_occ, real_gamma=True, n_k=1)
    # Wide empty spectrum so 14 minimax times span all decay ranges (would have hit 5 empty buckets before!)
    energy = np.concatenate([np.linspace(-2.0, -0.3, n_occ), np.geomspace(0.25, 25.0, n_b - n_occ)])[None]

    f_raw = _random(rng, 1, n_mu, spheres.g.shape[1])
    f_even = 0.5 * (f_raw + np.conj(f_raw[:, :, spheres.partner[0]]))
    fields_dev = _rows(f_even.real - f_even.imag, mesh)
    frame_dev = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    wfn = NS(
        trs_holds=True, nspinor=1,
        kvecs=lambda k="full_bz": spheres.k_crys,
        gvecs=lambda k="full_bz": spheres.g,
        ngk_valid=lambda k="full_bz": np.array([spheres.g.shape[1]]),
        load=lambda *, bands, k="full_bz", sharding=None, pad_to=None: c_all[:, bands[0]:bands[1], None, :],
    )
    prep = NS(
        mesh=mesh, wfn=wfn, meta=meta, energy=energy, n_occ=n_occ, n_mu=n_mu, n_q=1,
        g_s=2.0, q_weight=np.array([1.0]), levels=NS(n_stored=n_b), even=True,
        device_budget=1e9, fields=fields_dev, frame=NS(all_q=lambda row: frame_dev),
        potentials=NS(q=spheres.k_crys, g=np.moveaxis(spheres.g, 1, 2), live=spheres.live),
        lap=lambda *_a, **_kw: None, receipt={},
    )
    sb = bands.StoredBands(prep)
    # Force multi-chunk execution: per_rank = 16 // 4 = 4, room = 2, self.chunk = 1 -> raw_chunk = 2 -> chunk = 2 (2x2)!
    sb.chunk, sb.wide = 1, 2

    # Build 14 real minimax response times spanning [0.05, 30.0]
    times_14 = 1.0j * np.geomspace(0.05, 30.0, 14)
    z_mats = _hermitian(rng, 1, 14, n_mu, n_mu).real
    mats = NS(all_q=lambda ch: _face(z_mats[:, ch], mesh))
    terms_14 = list(bands.response_terms(energy, n_occ, times_14, first=0))

    # Spy on chunk counts, slice_face_cols, slice_mirrored, and combine_all shapes!
    seen_part_counts = []
    slice_mir_calls = []
    slice_fcols_calls = []
    orig_part = bands.part
    orig_sl_mir = bands._slice_mirrored_local_program
    orig_part_prog = bands._part_program

    def _spy_part(a, axis, start, count, m):
        seen_part_counts.append((axis, count, a.shape))
        return orig_part(a, axis, start, count, m)

    def _spy_sl_mir(m, k_s):
        slice_mir_calls.append(k_s)
        return orig_sl_mir(m, k_s)

    def _spy_part_prog(m, axis, k_w, spin_up=False):
        slice_fcols_calls.append((axis, k_w))
        return orig_part_prog(m, axis, k_w, spin_up=spin_up)

    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 34)
        mp.setattr(bands, "part", _spy_part)
        mp.setattr(bands, "_slice_mirrored_local_program", _spy_sl_mir)
        mp.setattr(bands, "_part_program", _spy_part_prog)

        compiles: list[str] = []
        listener = lambda ev, dur, **kw: compiles.append(ev) if "backend_compile" in ev else None
        jax.monitoring.register_event_duration_secs_listener(listener)
        try:
            bk, out = bands.Backward(sb), bands.Outer(sb.occupied, mesh)
            mp.setattr(bk, "takes_few", lambda *_a: False)
            bk.add(terms_14[:1], mats, out)
            c_after_t0 = len(compiles)
            bk.add(terms_14[1:], mats, out)
            c_after_t13 = len(compiles)
            assert c_after_t13 - c_after_t0 == 0, f"expected 0 compiles on times 1..13, got {c_after_t13 - c_after_t0}"

            # Zero empty-bucket slicing across ALL 14 minimax times!
            assert slice_mir_calls == []
            assert slice_fcols_calls == []
            resp_chunk_counts = {c for ax, c, sh in seen_part_counts if ax == 2 or sh[2] != n_mu}
            resp_wide_counts = {c for ax, c, sh in seen_part_counts if ax == 1 and sh[2] == n_mu}
            assert resp_chunk_counts == {2}, f"expected single balanced chunk width 2 across 14 times, got {resp_chunk_counts}"
            assert resp_wide_counts == {4}, f"expected single wide width 4 across 14 times, got {resp_wide_counts}"

            # Now run exchange_minus_xc: must reuse EXACT same chunk & wide widths, mir_fields, mir_occ, and ZERO slicing,
            # triggering <= 1 XLA compile inside StoredBands.act (only _convolution_program(need_t=False))!
            seen_part_counts.clear()
            ex_act_compiles = []
            orig_act = sb.act

            def _spy_act(*a, **kw):
                b0 = len(compiles)
                res = orig_act(*a, **kw)
                ex_act_compiles.append(len(compiles) - b0)
                return res

            mp.setattr(sb, "act", _spy_act)
            field_stub = NS(
                v_xc=lambda: np.zeros(4), replaced=lambda: np.zeros(4), ground=(np.zeros(4),), missing=0.0,
                on=lambda v, orb: jnp.zeros_like(orb.rows),
                volume_element=1.0,
            )
            work_ex = NS(prep=prep, field=field_stub, stored=sb)
            e_ex, sl_ex = energies.exchange_minus_xc(work_ex)
            assert ex_act_compiles and ex_act_compiles[0] <= 1, f"expected <= 1 act compile, got {ex_act_compiles}"
        finally:
            if hasattr(jax.monitoring, "unregister_event_duration_secs_listener"):
                jax.monitoring.unregister_event_duration_secs_listener(listener)

        assert slice_mir_calls == []
        assert slice_fcols_calls == []
        ex_chunk_counts = {c for ax, c, sh in seen_part_counts if ax == 2 or sh[2] != n_mu}
        ex_wide_counts = {c for ax, c, sh in seen_part_counts if ax == 1 and sh[2] == n_mu}
        assert ex_chunk_counts == {2}, f"exchange_minus_xc must reuse chunk width 2, got {ex_chunk_counts}"
        assert ex_wide_counts == {4}, f"exchange_minus_xc must reuse wide width 4, got {ex_wide_counts}"
        # exchange_minus_xc must NOT touch self.by_point (uses outer.by_point directly -> shape col dim == n_occ_pad!)
        ex_ax1_shapes = {sh for ax, _, sh in seen_part_counts if ax == 1 and sh[2] != n_mu}
        assert ex_ax1_shapes == {(1, n_mu, sb.occupied.rows.shape[1])}

    # Verify exact < 1e-14 parity of exchange_minus_xc against unmirrored need_t=True act!
    term_ex = bands.exchange_term(energy, n_occ, np.ones(energy.shape), 0)
    half_ex = sb.frame * jnp.asarray(-prep.q_weight)[:, None, None]
    y_ref = sb.act(
        [half_ex], bands.Outer(sb.occupied, mesh), [term_ex.f], [term_ex.g],
        ((0, 0, 0, 1.0),), trs_spinor_ok=True, need_t=True,
    )[1][0]
    live = jnp.asarray(sb.occupied.live * 1.0)[None, :, None]
    per_k = prep.g_s / len(energy)
    np.testing.assert_allclose(np.asarray(sl_ex.rhs), np.asarray(per_k * live * y_ref), atol=1e-14, rtol=1e-14)
    ref_e_ex = 0.5 * per_k * float(np.sum((np.asarray(sb.occupied.rows).conj() * np.asarray(y_ref * live)).real))
    assert e_ex == pytest.approx(ref_e_ex, rel=1e-14, abs=1e-14)


# ---------------------------------------------------------------------------
# 3. Fused shard_map Stack._spread_program & _collect_program (Tier-1 device)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("real_mask", [[True, True, True], [False, False, False], [True, False, False]])
def test_stack_device_fused_spread_and_collect_parity_and_fixed_arity(cpu_mesh_2x2, real_mask, monkeypatch):
    """Tier-1 device Stack.mixed & Stack.add use fused _spread_program/_collect_program with < 1e-14 parity & 0 ops.lin."""
    from gw import band_tail_algebra as algebra

    rng, mesh, n_mu, n_q, n_rows = np.random.default_rng(504 + sum(real_mask)), cpu_mesh_2x2, 8, 3, 7
    q_weight = np.array([0.4, 0.35, 0.25])
    real_arr = np.asarray(real_mask, bool)

    def _make_prep(roomy: bool):
        p = object.__new__(Preparation)
        p.mesh, p.n_q, p.n_mu = mesh, n_q, n_mu
        p.real, p.q_weight = real_arr.copy(), q_weight
        p.receipt, p.stacks = {}, set()
        p.roomy = lambda size=0.0: roomy
        return p

    p_dev, p_host = _make_prep(True), _make_prep(False)
    s_dev = Stack(p_dev, n_rows, waits=False)
    s_host = Stack(p_host, n_rows, readonly_ok=True)
    assert s_dev.store.tier == "device" and s_host.store.tier == "host"

    raw = rng.normal(size=(n_rows, n_q, n_mu, n_mu))
    if not real_arr.all():
        raw = raw + 1j * rng.normal(size=(n_rows, n_q, n_mu, n_mu))
        for iq, r in enumerate(real_arr):
            if r:
                raw[:, iq] = raw[:, iq].real
    raw = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))

    for rows in (range(0, 1), range(1, 3)):
        for l_idx in range(n_rows):
            s_dev.put(l_idx, rows, _face(raw[l_idx, rows.start:rows.stop], mesh))
            s_host.put(l_idx, rows, _face(raw[l_idx, rows.start:rows.stop], mesh))

    # Sparse weights with DIFFERENT nnz per column (would have compiled many _lin_program arities before!)
    w_mix = rng.normal(size=(5, n_rows))
    w_mix[:, 2] = 0.0                                               # completely inactive row
    w_mix[0::2, 0] = 0.0                                            # 2 nonzeros
    w_mix[1:, 1] = 0.0                                              # 1 nonzero
    w_mix[3:, 3] = 0.0                                              # 3 nonzeros

    spread_calls = []
    collect_calls = []
    orig_spread = prep_mod._spread_program
    orig_collect = prep_mod._collect_program

    def _spy_spread(m, count, donate=True):
        spread_calls.append((count, donate))
        return orig_spread(m, count, donate=donate)

    def _spy_collect(m, count, donate=True):
        collect_calls.append((count, donate))
        return orig_collect(m, count, donate=donate)

    # Forbid algebra.face_ops(mesh).lin during Stack.mixed and Stack.add!
    orig_face_ops = algebra.face_ops

    def _forbid_lin_ops(m):
        base = orig_face_ops(m)
        return NS(**{**base.__dict__, "lin": lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ops.lin called!"))})

    with monkeypatch.context() as mp:
        mp.setattr(prep_mod, "_spread_program", _spy_spread)
        mp.setattr(prep_mod, "_collect_program", _spy_collect)
        mp.setattr(algebra, "face_ops", _forbid_lin_ops)

        # 1. Tier-1 device Stack.mixed: 1 fused _spread_program call per active l_idx (6 active rows, NOT 6*5=30!)
        for rows in (range(0, 1), range(1, 3)):
            spread_calls.clear()
            got_dev = s_dev.mixed(w_mix, rows)
            assert len(spread_calls) == 6
            got_host = s_host.mixed(w_mix, rows)                    # several mixtures of rows on the host: made there too
            assert len(spread_calls) == 12
            assert all(cnt == 5 and don is True for cnt, don in spread_calls)
            ref_np = np.einsum("rl,lqij->rqij", w_mix, raw[:, rows.start:rows.stop])
            for r in range(5):
                np.testing.assert_allclose(np.asarray(got_dev[r]), ref_np[r], atol=1e-13, rtol=1e-13)
                np.testing.assert_allclose(np.asarray(got_dev[r]), np.asarray(got_host[r]), atol=1e-13, rtol=1e-13)

        # 2. Mixed-tier Joined (host + device): one mixture uses host combine + fused _spread_program for the device remainder
        s_dev_b = Stack(p_dev, 2, waits=False)
        for l_idx in range(2):
            s_dev_b.put(l_idx, range(0, 3), _face(raw[l_idx, 0:3], mesh))
        w_join = rng.normal(size=(3, n_rows + 2))
        ref_j = np.einsum("rl,lqij->rqij", w_join, np.concatenate([raw, raw[:2]], axis=0))
        for n_out, n_spread in ((1, 2), (3, n_rows + 2)):
            spread_calls.clear()
            got_j = Joined(s_host, s_dev_b).mixed(w_join[:n_out], range(0, 3))
            assert len(spread_calls) == n_spread and all(cnt == n_out and don is True for cnt, don in spread_calls)
            for r in range(n_out):
                np.testing.assert_allclose(np.asarray(got_j[r]), ref_j[r], atol=1e-13, rtol=1e-13)
        s_dev_b.release()

        # 3. Tier-1 device Stack.add: fixed arity n_parts=4 across ALL active columns regardless of nnz!
        acc_dev = Stack(p_dev, n_rows, waits=False)
        acc_host = Stack(p_host, n_rows)
        w_add = rng.normal(size=(4, n_rows))
        w_add[:, 5] = 0.0                                           # inactive column
        w_add[1:, 0] = 0.0                                          # nnz = 1
        w_add[2:, 1] = 0.0                                          # nnz = 2
        w_add[3:, 2] = 0.0                                          # nnz = 3
        parts_g0 = [_face(raw[i, 0:1].real if real_arr[0] else raw[i, 0:1], mesh) for i in range(4)]
        parts_g1 = [_face(raw[i, 1:3].real if real_arr[1:3].all() else raw[i, 1:3], mesh) for i in range(4)]

        collect_calls.clear()
        acc_dev.add(w_add, range(0, 1), parts_g0)
        acc_host.add(w_add, range(0, 1), parts_g0)
        # Second accumulation onto existing entries (donating existing copy!)
        acc_dev.add(0.5 * w_add, range(0, 1), parts_g0)
        acc_host.add(0.5 * w_add, range(0, 1), parts_g0)
        acc_dev.add(w_add, range(1, 3), parts_g1)
        acc_host.add(w_add, range(1, 3), parts_g1)

        # Every call across all 3 invocations (6 active columns each = 18 calls) had FIXED arity 4 with donation!
        assert len(collect_calls) == 18
        assert all(cnt == 4 and don is True for cnt, don in collect_calls)

        # Mixed-dtype promotion guard: complex parts into a float64 q-group safely disables donation!
        if real_arr[0] and not real_arr.all():
            collect_calls.clear()
            parts_g0_cplx = [_face(raw[i, 0:1].astype(np.complex128), mesh) for i in range(4)]
            acc_dev.add(0.25 * w_add, range(0, 1), parts_g0_cplx)
            acc_host.add(0.25 * w_add, range(0, 1), parts_g0_cplx)
            assert len(collect_calls) == 6
            assert all(cnt == 4 and don is False for cnt, don in collect_calls)

        for l_idx in range(n_rows):
            np.testing.assert_allclose(
                np.asarray(acc_dev.all_q(l_idx)), np.asarray(acc_host.all_q(l_idx)), atol=1e-13, rtol=1e-13,
            )

        # 4. Complex weights on real stack safely disable donation without XLA dtype-mismatch errors!
        if real_arr.all():
            w_cplx = w_mix + 0.3j * rng.normal(size=w_mix.shape)
            got_cplx = s_dev.mixed(w_cplx, range(0, 1))
            ref_cplx = np.einsum("rl,lqij->rqij", w_cplx, raw[:, 0:1])
            for r in range(len(w_cplx)):
                assert got_cplx[r].dtype == jnp.complex128
                np.testing.assert_allclose(np.asarray(got_cplx[r]), ref_cplx[r], atol=1e-13)

        acc_dev.release()
        acc_host.release()
    s_dev.release()
    s_host.release()


# ---------------------------------------------------------------------------
# 4. Bonus Preparation._fields cleanup (no duplicate make_waves, direct float64)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_q", [1, 2])
def test_preparation_fields_skips_duplicate_waves_and_keeps_float64_directly(cpu_mesh_2x2, monkeypatch, n_q):
    """all_trim scalar _fields skips duplicate potentials.waves and complex_rows->real_rows round-trip."""
    mesh, n_mu, n_g = cpu_mesh_2x2, 4, 9
    rng = np.random.default_rng(505 + n_q)
    grid = (6, 6, 6)
    g0 = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.int64)
    g_all = np.zeros((n_q, 3, n_g), dtype=np.int64)
    live_all = np.zeros((n_q, n_g), dtype=bool)
    q_arr = np.zeros((n_q, 3), dtype=np.float64)
    g_all[0] = g0.T
    live_all[0] = True
    if n_q == 2:
        q_arr[1] = [0.5, 0.0, 0.0]
        g1 = np.array([[i, j, 0] for i in (-1, 0) for j in (-1, 0, 1)], dtype=np.int64)
        g_all[1, :, :len(g1)] = g1.T
        live_all[1, :len(g1)] = True

    v_mats = []
    for _ in range(n_q):
        a = rng.normal(size=(n_mu, n_mu))
        v_mats.append(a @ a.T + 2.0 * np.eye(n_mu))
    v_arr = _face(np.stack(v_mats), mesh)

    f_by_q = [rng.normal(size=(1, n_mu, n_g)) for _ in range(n_q)]
    waves_calls = []

    class _RealLikePotentials:
        def __init__(self):
            self.q = q_arr
            self.g = g_all
            self.live = live_all
            self.plan = NS(fft_grid=grid)

        def fixed(self, iq):
            return True

        def waves(self, iq):
            waves_calls.append(iq)
            return NS(partner=pw.everywhere(np.arange(n_g, dtype=np.int32), mesh)), True

        def make(self, iq, h_inv, *, real: bool):
            w, paired = self.waves(iq)
            paired = paired and real
            return _rows(f_by_q[iq], mesh), w, paired, 0.0

        def closure(self, f, waves, paired):
            return _face(np.ones((4, n_mu, n_mu), dtype=np.float64), mesh)

    prep = object.__new__(Preparation)
    prep.mesh, prep.n_q, prep.n_mu = mesh, n_q, n_mu
    prep.levels = NS(sets=[np.ones((1, 1))])
    prep.wfn = NS(nspinor=1, trs_holds=True)
    prep.trs_holds = True
    prep.real = np.zeros(n_q, bool)
    prep.q_weight = np.full(n_q, 1.0 / n_q)
    prep.receipt, prep.stacks = dict(seconds={}), set()
    prep.lap = lambda *a, **kw: None
    prep.roomy = lambda size=0.0: True
    prep.potentials = _RealLikePotentials()

    complex_rows_calls = []
    real_rows_prog_calls = []
    monkeypatch.setattr(prep_mod, "complex_rows", lambda *a, **kw: complex_rows_calls.append(1))
    monkeypatch.setattr(prep_mod, "real_rows_sharded_program", lambda *a, **kw: real_rows_prog_calls.append(1))

    prep._fields(v_arr)
    # 1. potentials.waves called ONCE per q (inside make), NEVER duplicated in all_trim pre-pass!
    assert waves_calls == list(range(n_q))
    # 2. ZERO complex_rows and ZERO real_rows_sharded_program round-trip!
    assert complex_rows_calls == []
    assert real_rows_prog_calls == []
    assert prep.fields.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(prep.fields), np.concatenate(f_by_q, axis=0), atol=1e-15)
    prep.release()
