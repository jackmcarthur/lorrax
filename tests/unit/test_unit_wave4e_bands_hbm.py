"""Wave 4E unit tests: hybrid contiguous-occupied + cyclic-empty band layout, float64 overlaps,
active-band CG, HBM peak fixes, quadrature n_line=7 fix, and driver/head cohesion.
"""
from __future__ import annotations

import contextlib
from dataclasses import replace
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402
from common import collectives  # noqa: E402
from common.units import RYD_TO_EV  # noqa: E402
from gw.forces import bands, driver, energies, head, planewaves as pw, quadrature  # noqa: E402
from gw.forces.kernel import Kernel  # noqa: E402
from gw.forces.preparation import Preparation, Stack  # noqa: E402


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


def _make_gamma_system(rng, n_b: int, n_occ: int, *, real_gamma: bool, n_k: int = 1):
    """Build synthetic orthonormal orbitals on a Gamma (or multi-k) G-sphere."""
    grid = (6, 6, 6)
    g_base = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.int64)
    n_g = g_base.shape[0]
    if n_k == 1:
        k_crys = np.zeros((1, 3), dtype=np.float64)
        kgrid = (1, 1, 1)
    else:
        k_crys = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
        kgrid = (2, 1, 1)
    g = np.tile(g_base[None], (n_k, 1, 1))
    live = np.ones((n_k, n_g), dtype=bool)
    partner = pw.partners(k_crys, g, live, grid)
    spheres = pw.Spheres(grid, kgrid, k_crys, pw.grid_place(k_crys, kgrid), g, live, partner, spins=1)

    c_all = np.zeros((n_k, n_b, n_g), dtype=np.complex128)
    for ik in range(n_k):
        raw = _random(rng, n_b, n_g)
        if real_gamma:
            raw = 0.5 * (raw + np.conj(raw[:, partner[ik]]))
        q_orth, _ = np.linalg.qr(raw.T)
        c_k = q_orth.T
        if real_gamma:
            for b in range(n_b):
                c_k[b] = 0.5 * (c_k[b] + np.conj(c_k[b, partner[ik]]))
                for prev in range(b):
                    c_k[b] -= np.vdot(c_k[prev], c_k[b]) * c_k[prev]
                c_k[b] /= np.linalg.norm(c_k[b])
        c_all[ik] = c_k

    # Strictly separated energies across bands (all below 0 for occ, > 0.3 for empty)
    e_occ = np.linspace(-2.0, -0.2, n_occ) if n_occ > 0 else np.zeros(0)
    e_emp = np.linspace(0.35, 3.5, n_b - n_occ) if n_b > n_occ else np.zeros(0)
    e_1d = np.concatenate([e_occ, e_emp])
    energy = np.stack([e_1d + 0.03 * ik for ik in range(n_k)], axis=0)

    n_mu = 16
    r_idx = np.stack(np.meshgrid(np.arange(4), np.arange(4), [0], indexing="ij"), -1).reshape(-1, 3).astype(np.int32)
    meta = NS(
        nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2], fft_grid=grid, sys_dim=3,
        mu_basis=NS(
            lattice=grid, packed_indices=r_idx, canonical_indices=r_idx,
            active_mask=np.ones(n_mu, dtype=np.float64),
        ),
    )
    return spheres, c_all, energy, meta, n_mu


def _make_contiguous_stored_reference(c_all, energy, spheres, meta, n_occ, fields_dev, frame_dev, mesh, *, real_gamma):
    """Build a purely contiguous (order=None) StoredBands mock as an exact ground-truth reference."""
    ranks = int(mesh.size)
    n_k, n_b, n_g = c_all.shape
    nb_pad = -(-n_b // ranks) * ranks
    no_pad = -(-n_occ // ranks) * ranks
    c_b = np.pad(c_all, ((0, 0), (0, nb_pad - n_b), (0, 0)))
    c_o = np.pad(c_all[:, :n_occ], ((0, 0), (0, no_pad - n_occ), (0, 0)))
    e_b = energy[:, np.minimum(np.arange(nb_pad), n_b - 1)]
    e_o = energy[:, np.minimum(np.arange(no_pad), n_occ - 1)]

    def _orb(c_arr, e_arr, count):
        r_sh = _rows(c_arr, mesh)
        pts = pw.at_points(r_sh, spheres, meta, mesh, real_gamma=real_gamma)
        if real_gamma:
            from gw.wave_rows import real_rows_sharded_program
            sp = real_rows_sharded_program(mesh, pw.ROWS)(r_sh)
        else:
            sp = None if spheres.partner is None else pw.split(r_sh, pw.everywhere(spheres.partner, mesh), mesh)
        return pw.Orbitals(r_sh, pts, e_arr, 0, count, sp, real_gamma=real_gamma, order=None)

    sb = object.__new__(bands.StoredBands)
    sb.mesh, sb.spheres = mesh, spheres
    sb.gauge, sb.real_gamma = None, real_gamma
    sb.prep = NS(
        mesh=mesh, n_mu=meta.mu_basis.packed_indices.shape[0], n_q=len(spheres.k_crys),
        even=True, device_budget=1e9, fields=fields_dev, energy=energy, n_occ=n_occ,
        wfn=NS(trs_holds=real_gamma, nspinor=1), meta=meta,
    )
    sb.bands = _orb(c_b, e_b, n_b)
    sb.occupied = sb.bands if n_occ == n_b else _orb(c_o, e_o, n_occ)
    sb.by_point = collectives.transpose_xy(sb.bands.points, mesh)
    sb.frame = frame_dev
    sb.convolution = pw.Convolution(spheres, spheres.k_crys, spheres.g, spheres.live, mesh)
    sb.opposite = None if jnp.iscomplexobj(fields_dev) else tuple(
        pw.everywhere(x, mesh) for x in (
            spheres.partner, pw.partners(spheres.k_crys, spheres.g, spheres.live, sb.convolution.grid),
        )
    )
    sb.chunk, sb.wide = 2, 4
    sb._mirrored_fields = sb._mirrored_fields_src = None
    return sb


# ---------------------------------------------------------------------------
# 1. Contiguous -> Cyclic permutation & zero-comm local slice/add/embed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("l_loc", [1, 2, 3, 4, 5, 7])
def test_contiguous_to_cyclic_rows_exact_all_L(cpu_mesh_2x2, cpu_mesh_1x1, l_loc):
    """_contiguous_to_cyclic_rows is exact for all (P, L) including L < P and L % P != 0, and no-op at P=1."""
    rng = np.random.default_rng(100 + l_loc)
    # P = 1 identity no-op
    x1 = _rows(_random(rng, 2, l_loc, 13), cpu_mesh_1x1)
    y1 = pw._contiguous_to_cyclic_rows(x1, cpu_mesh_1x1)
    assert y1 is x1

    # P = 4 (2x2) exact permutation: rank r, local slot j holds global e = j * P + r
    ranks = int(cpu_mesh_2x2.size)
    x_np = _random(rng, 2, ranks * l_loc, 13)
    y_dev = pw._contiguous_to_cyclic_rows(_rows(x_np, cpu_mesh_2x2), cpu_mesh_2x2)
    y_np = np.asarray(y_dev).reshape(2, ranks, l_loc, 13)
    expected = np.empty_like(y_np)
    for r in range(ranks):
        for j in range(l_loc):
            expected[:, r, j] = x_np[:, j * ranks + r]
    np.testing.assert_allclose(y_np, expected, atol=1e-15)


def test_zero_comm_local_slice_add_embed_programs(cpu_mesh_2x2):
    """Direct parity of all rank-local zero-comm slice/add/embed programs on 2x2 mesh."""
    rng, mesh = np.random.default_rng(202), cpu_mesh_2x2
    ranks, n_k, l_tot, n_g, m_tot = 4, 2, 6, 11, 8
    rows_np = _random(rng, n_k, ranks * l_tot, n_g)
    rows_dev = _rows(rows_np, mesh)
    mir_dev = pw.mirror_rows(rows_dev, mesh)

    j_lo, k_w = 2, 3
    j_lo_dev = pw.everywhere(np.int32(j_lo), mesh)

    # 1. _slice_rows_local_program
    sl_rows = pw._slice_rows_local_program(mesh, k_w)(rows_dev, j_lo_dev)
    exp_rows = rows_np.reshape(n_k, ranks, l_tot, n_g)[:, :, j_lo:j_lo + k_w, :].reshape(n_k, ranks * k_w, n_g)
    np.testing.assert_allclose(np.asarray(sl_rows), exp_rows, atol=1e-15)

    # 2. _slice_mirrored_local_program matches mirror_rows(sliced_rows) identically
    sl_mir = pw._slice_mirrored_local_program(mesh, k_w)(mir_dev, j_lo_dev)
    ref_mir = pw.mirror_rows(sl_rows, mesh)
    np.testing.assert_allclose(np.asarray(sl_mir), np.asarray(ref_mir), atol=1e-15)

    # 3. _slice_face_cols_local_program & _slice_face_rows_local_program align with combine_all
    mat_cols_np = _random(rng, n_k, m_tot, ranks * l_tot)
    sl_cols = pw._slice_face_cols_local_program(mesh, k_w)(_face(mat_cols_np, mesh), j_lo_dev)
    exp_cols = mat_cols_np.reshape(n_k, m_tot, ranks, l_tot)[:, :, :, j_lo:j_lo + k_w].reshape(n_k, m_tot, ranks * k_w)
    np.testing.assert_allclose(np.asarray(sl_cols), exp_cols, atol=1e-15)

    # Full combine_all using sliced face cols + sliced mirrored rows == exact reference on sliced inputs!
    out_sliced = pw.combine_all([sl_cols], None, mesh, mirrored_rows=sl_mir)[0]
    out_ref = pw.combine(_face(exp_cols, mesh), _rows(exp_rows, mesh), mesh)
    np.testing.assert_allclose(np.asarray(out_sliced), np.asarray(out_ref), atol=1e-13)

    mat_rows_np = _random(rng, n_k, ranks * l_tot, m_tot)
    sl_frows = pw._slice_face_rows_local_program(mesh, k_w)(_face(mat_rows_np, mesh), j_lo_dev)
    exp_frows = mat_rows_np.reshape(n_k, ranks, l_tot, m_tot)[:, :, j_lo:j_lo + k_w, :].reshape(n_k, ranks * k_w, m_tot)
    np.testing.assert_allclose(np.asarray(sl_frows), exp_frows, atol=1e-15)

    # 4. _add_leading_rows_local_program
    l_occ = 2
    src_np = _random(rng, n_k, ranks * l_occ, n_g)
    added = pw._add_leading_rows_local_program(mesh)(rows_dev, _rows(src_np, mesh))
    exp_added = rows_np.reshape(n_k, ranks, l_tot, n_g).copy()
    exp_added[:, :, :l_occ, :] += src_np.reshape(n_k, ranks, l_occ, n_g)
    np.testing.assert_allclose(np.asarray(added), exp_added.reshape(n_k, ranks * l_tot, n_g), atol=1e-15)

    # 5. _embed_rows_local_program
    emb = pw._embed_rows_local_program(mesh, l_tot)(sl_rows, j_lo_dev)
    exp_emb = np.zeros((n_k, ranks, l_tot, n_g), dtype=np.complex128)
    exp_emb[:, :, j_lo:j_lo + k_w, :] = exp_rows.reshape(n_k, ranks, k_w, n_g)
    np.testing.assert_allclose(np.asarray(emb), exp_emb.reshape(n_k, ranks * l_tot, n_g), atol=1e-15)


# ---------------------------------------------------------------------------
# 2. Hybrid StoredBands + cut_sums + float64 overlaps + 1.0x WFN read
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mesh_name", ["1x1", "2x2"])
@pytest.mark.parametrize("real_gamma", [True, False])
@pytest.mark.parametrize("n_occ,n_b", [(3, 13), (5, 11), (4, 4)])
def test_hybrid_stored_bands_parity_and_float64_overlaps(
    cpu_mesh_1x1, cpu_mesh_2x2, monkeypatch, mesh_name, real_gamma, n_occ, n_b,
):
    """Hybrid StoredBands matches contiguous reference < 1e-13 across response, carrier, exchange, power terms."""
    mesh = cpu_mesh_1x1 if mesh_name == "1x1" else cpu_mesh_2x2
    rng = np.random.default_rng(300 + 31 * n_occ + 7 * n_b + int(real_gamma) + (1000 if mesh_name == "2x2" else 0))
    spheres, c_all, energy, meta, n_mu = _make_gamma_system(rng, n_b, n_occ, real_gamma=real_gamma, n_k=1)

    # Build real fields at Gamma (real_rows)
    f_raw = _random(rng, 1, n_mu, spheres.g.shape[1])
    f_even = 0.5 * (f_raw + np.conj(f_raw[:, :, spheres.partner[0]]))
    fields_dev = _rows(f_even.real - f_even.imag, mesh)
    frame_np = rng.normal(size=(1, n_mu, n_mu))
    frame_dev = _face(frame_np, mesh)

    loaded_bands = []
    at_points_calls = [0]
    orig_at_points = bands.at_points

    def _spy_at_points(*a, **kw):
        at_points_calls[0] += 1
        return orig_at_points(*a, **kw)

    def _wfn_load(*, bands: tuple, k="full_bz", sharding=None, pad_to=None):
        loaded_bands.append(bands)
        return c_all[:, bands[0]:bands[1], None, :]

    wfn = NS(
        trs_holds=real_gamma, nspinor=1,
        kvecs=lambda k="full_bz": spheres.k_crys,
        gvecs=lambda k="full_bz": spheres.g,
        ngk_valid=lambda k="full_bz": np.array([spheres.g.shape[1]]),
        load=_wfn_load,
    )
    prep = NS(
        mesh=mesh, wfn=wfn, meta=meta, energy=energy, n_occ=n_occ, n_mu=n_mu, n_q=1,
        levels=NS(n_stored=n_b), even=True, device_budget=1e9, fields=fields_dev,
        frame=NS(all_q=lambda row: frame_dev),
        potentials=NS(q=spheres.k_crys, g=np.moveaxis(spheres.g, 1, 2), live=spheres.live),
    )

    monkeypatch.setattr(bands, "at_points", _spy_at_points)
    monkeypatch.setattr(pw, "at_points", _spy_at_points)
    sb_hyb = bands.StoredBands(prep)
    monkeypatch.undo()

    # Invariant: 1.0x WFN read and 1x at_points FFT (zero duplicate occupied load/FFT!)
    assert sum(hi - lo for lo, hi in loaded_bands) == n_b
    assert at_points_calls[0] == 1
    assert sb_hyb.occupied.order is None
    assert pw.is_hybrid_occ_prefix(sb_hyb.bands, sb_hyb.occupied, mesh) is True
    if n_occ == n_b:
        assert sb_hyb.occupied is sb_hyb.bands

    sb_ref = _make_contiguous_stored_reference(
        c_all, energy, spheres, meta, n_occ, fields_dev, frame_dev, mesh, real_gamma=real_gamma,
    )

    # Verify hybrid occupied matches contiguous occupied to < 1e-14 (gauge-adjusted if rotated)
    if real_gamma:
        assert sb_hyb.real_gamma is True
        assert sb_hyb.gauge is not None
        # Compare in the same gauge: rotate sb_ref orbitals by sb_hyb.gauge
        m_full = sb_hyb.gauge.submatrix(0, n_b)
        c_rot = np.einsum("ab,kbg->kag", m_full, c_all)
        sb_ref = _make_contiguous_stored_reference(
            c_rot, energy, spheres, meta, n_occ, fields_dev, frame_dev, mesh, real_gamma=True,
        )
    np.testing.assert_allclose(np.asarray(sb_hyb.occupied.rows), np.asarray(sb_ref.occupied.rows), atol=1e-14)
    np.testing.assert_allclose(np.asarray(sb_hyb.occupied.points), np.asarray(sb_ref.occupied.points), atol=1e-14)

    # Build terms covering response, carrier (hole + electron windows), exchange, and power_terms!
    z_mats = _hermitian(rng, 1, 10, n_mu, n_mu).real
    mats = NS(all_q=lambda ch: _face(z_mats[:, ch], mesh))
    weight_p = np.zeros_like(energy)
    weight_p[:, 0] = -0.6
    if n_b > n_occ:
        weight_p[:, n_occ] = 0.6
    terms = [
        *bands.response_terms(energy, n_occ, [0.5j, 2.5j], first=0),
        bands.exchange_term(energy, n_occ, weight_p, channel=2),
        *bands.power_terms(energy, weight_p, first=3),
    ]
    if n_b > n_occ:
        c_rule = quadrature.CarrierRule(
            windows=(quadrature.Window((0.0, 1.5), (0.0, 1.5), np.array([1.2j, 4.0j])),),
            c=np.ones((1, 2)), points=np.zeros(0, complex),
            response_times=np.zeros(0, complex), response_c=np.zeros((0, 0)),
            error=1e-4, lowest=0.35,
        )
        # Shift channels of carrier terms to 7, 8
        car_terms = [
            replace(t, cos=7 + t.cos, sin=None if t.sin is None else 7 + t.sin)
            for t in bands.carrier_terms(energy, n_occ, weight_p, 0.35, c_rule)
        ]
        terms.extend(car_terms)

    # Spy on overlaps in bands.py to verify float64 overlaps are used in real_gamma mode!
    ov_dtypes = []
    orig_ov = bands.overlaps

    def _spy_ov(left, right, m):
        ov_dtypes.append((left.dtype, right.dtype))
        return orig_ov(left, right, m)

    monkeypatch.setattr(bands, "overlaps", _spy_ov)
    bk_hyb, out_hyb = bands.Backward(sb_hyb), bands.Outer(sb_hyb.occupied, mesh)
    bk_hyb.add(terms, mats, out_hyb)
    monkeypatch.undo()

    if real_gamma:
        assert ov_dtypes, "expected overlaps calls"
        assert all(dl == jnp.float64 and dr == jnp.float64 for dl, dr in ov_dtypes)

    bk_ref, out_ref = bands.Backward(sb_ref), bands.Outer(sb_ref.occupied, mesh)
    bk_ref.add(terms, mats, out_ref)

    # Compare outer.open, outer.mixing, back.final (all on identical contiguous occupied slots!)
    np.testing.assert_allclose(np.asarray(out_hyb.open), np.asarray(out_ref.open), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(out_hyb.mixing), np.asarray(out_ref.mixing), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(bk_hyb.final), np.asarray(bk_ref.final), atol=1e-13, rtol=1e-13)

    # Compare back.open and back.mixing mapped back to logical band indices!
    slots = sb_hyb.bands.slots_of(sb_ref.bands)[:n_b]
    open_hyb_logical = np.asarray(bk_hyb.open)[:, slots]
    open_ref_logical = np.asarray(bk_ref.open)[:, :n_b]
    np.testing.assert_allclose(open_hyb_logical, open_ref_logical, atol=1e-13, rtol=1e-13)

    mix_hyb_logical = np.asarray(bk_hyb.mixing)[:, slots][:, :, slots]
    mix_ref_logical = np.asarray(bk_ref.mixing)[:, :n_b, :n_b]
    np.testing.assert_allclose(mix_hyb_logical, mix_ref_logical, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 3. Hybrid Cell + float64 velocity overlaps + zero-comm _add_leading_rows_local
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("real_gamma", [True, False])
def test_hybrid_cell_follow_and_float64_v_overlaps_parity(cpu_mesh_2x2, monkeypatch, real_gamma):
    """Cell.__init__ + Cell.follow on hybrid StoredBands match contiguous reference < 1e-13 with float64 v overlaps."""
    from psp import vnl_ops
    rng, mesh = np.random.default_rng(404 + int(real_gamma)), cpu_mesh_2x2
    n_occ, n_b = 3, 11                                              # both non-multiples of P=4!
    spheres, c_all, energy, meta, n_mu = _make_gamma_system(rng, n_b, n_occ, real_gamma=real_gamma, n_k=1)
    b_cart = np.diag([0.8, 0.9, 1.1])
    wfn_base = NS(
        blat=1.0, bvec=b_cart, cell_volume=42.0, trs_holds=real_gamma, nspinor=1,
        kvecs=lambda k="full_bz": spheres.k_crys,
        gvecs=lambda k="full_bz": spheres.g,
        ngk_valid=lambda k="full_bz": np.array([spheres.g.shape[1]]),
        load=lambda *, bands, k="full_bz", sharding=None, pad_to=None: c_all[:, bands[0]:bands[1], None, :],
    )

    g_cart = spheres.g[0] @ b_cart
    taus = np.array([[0.13, -0.27, 0.05], [-0.21, 0.17, -0.09]])
    q_max, n_q = 8.0, 801
    q_grid = np.linspace(0.0, q_max, n_q)
    g_tab = np.stack([np.exp(-a * q_grid * q_grid) for a in (0.15, 0.25)])
    gp_tab = np.stack([-2.0 * a * q_grid * np.exp(-a * q_grid * q_grid) for a in (0.15, 0.25)])
    ch0 = vnl_ops.ChannelMeta(
        l=0, nbeta=1, msize=1, R=1, tau=taus[0:1].copy(),
        E=np.diag([0.35, 0.35]).reshape(2, 2, 1, 1).astype(np.complex128),
        beta_table_start=0, natoms=1, z_atomic=14,
    )
    ch1 = vnl_ops.ChannelMeta(
        l=0, nbeta=1, msize=1, R=1, tau=taus[1:2].copy(),
        E=np.diag([-0.22, -0.22]).reshape(2, 2, 1, 1).astype(np.complex128),
        beta_table_start=1, natoms=1, z_atomic=16,
    )
    vnl_setup = vnl_ops.VNLSetup(
        channels=[ch0, ch1], dq=q_max / (n_q - 1), n_q=n_q, q_max=q_max,
        G_table=jnp.asarray(g_tab, dtype=jnp.float64),
        Gp_table=jnp.asarray(gp_tab, dtype=jnp.float64),
        prefactor=float(4.0 * np.pi / np.sqrt(42.0)), B=b_cart, cell_volume=42.0,
        total_R=2, nspinor=1, soc=False, l_max=0,
        row_beta_idx=jnp.asarray([0, 1], dtype=jnp.int32),
        row_l=jnp.asarray([0, 0], dtype=jnp.int32),
        row_m=jnp.asarray([0, 0], dtype=jnp.int32),
        row_tau=jnp.asarray(taus, dtype=np.float64),
        coupled_row_blocks=((0, 1, 0), (1, 2, 1)),
    )
    vnl_setup.E_compact = vnl_ops.compact_vnl_coupling(vnl_setup)
    vnl_pack = vnl_ops.build_vnl_streaming_pack(vnl_setup, mesh=mesh, grid_max=(1, 1, 1))
    kin_diag = 0.5 * np.sum(g_cart**2, axis=1) + 2.5

    f_raw = _random(rng, 1, n_mu, spheres.g.shape[1])
    f_even = 0.5 * (f_raw + np.conj(f_raw[:, :, spheres.partner[0]]))
    fields_dev = _rows(f_even.real - f_even.imag, mesh)
    frame_dev = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    prep_base = NS(
        mesh=mesh, wfn=wfn_base, meta=meta, energy=energy, n_occ=n_occ, n_mu=n_mu, n_q=1,
        qids=np.array([0]), g_s=2.0, q_weight=np.array([1.0]), real=np.array([real_gamma]),
        levels=NS(n_stored=n_b), even=True, device_budget=1e9, fields=fields_dev,
        frame=NS(all_q=lambda row: frame_dev),
        potentials=NS(q=spheres.k_crys, g=np.moveaxis(spheres.g, 1, 2), live=spheres.live),
    )

    sb_hyb = bands.StoredBands(prep_base)
    c_ref = np.einsum("ab,kbg->kag", sb_hyb.gauge.submatrix(0, n_b), c_all) if sb_hyb.gauge is not None else c_all
    sb_ref = _make_contiguous_stored_reference(
        c_ref, energy, spheres, meta, n_occ, fields_dev, frame_dev, mesh, real_gamma=real_gamma,
    )

    put = lambda a: pw.everywhere(a, mesh)
    kin_dev = put(kin_diag[None, None, :])
    field = NS(
        put=put, g=put(spheres.g.astype(np.int32)), k_crys=put(spheres.k_crys), live=put(spheres.live),
        vnl_pack=vnl_pack, setup=vnl_setup,
        shifted=lambda x, orb: x * (kin_dev - put(orb.energy[..., None])),
    )
    nu = np.array([0.15, 0.5, 1.4, 3.0])
    share = np.array([0.2, 0.35, 0.5, 0.65])
    pot_imag = {i: (1j * rng.normal(size=(n_mu, 3)) if real_gamma else _random(rng, n_mu, 3)) for i in range(len(nu))}
    slopes = np.array([0.5 * (m + m.T) for m in rng.normal(size=(len(nu), 3, 3))])

    v_ov_dtypes = []
    select_calls = [0]
    orig_head_ov = head.overlaps
    orig_select = head._select_program

    def _spy_head_ov(l_arr, r_arr, m):
        v_ov_dtypes.append((l_arr.dtype, r_arr.dtype))
        return orig_head_ov(l_arr, r_arr, m)

    def _spy_select(*a, **kw):
        select_calls[0] += 1
        return orig_select(*a, **kw)

    monkeypatch.setattr(head, "overlaps", _spy_head_ov)
    monkeypatch.setattr(head, "_select_program", _spy_select)
    work_hyb = NS(prep=prep_base, stored=sb_hyb, field=field)
    cell_hyb = head.Cell(work_hyb, nu, share)
    assert len(v_ov_dtypes) >= 3
    if real_gamma:
        assert all(dl == jnp.float64 and dr == jnp.float64 for dl, dr in v_ov_dtypes[:3])
    cell_hyb.potential = dict(pot_imag)
    cell_hyb.slope = slopes.copy()
    bk_hyb = bands.Backward(sb_hyb)
    sl_hyb = NS(pairs=[], projector=np.zeros((2, 3)))
    cell_hyb.follow(bk_hyb, sl_hyb)
    assert select_calls[0] == 0, "hybrid Cell.follow must use zero-comm _add_leading_rows_local_program"
    monkeypatch.undo()

    work_ref = NS(prep=prep_base, stored=sb_ref, field=field)
    cell_ref = head.Cell(work_ref, nu, share)
    cell_ref.potential = dict(pot_imag)
    cell_ref.slope = slopes.copy()
    bk_ref = bands.Backward(sb_ref)
    sl_ref = NS(pairs=[], projector=np.zeros((2, 3)))
    cell_ref.follow(bk_ref, sl_ref)

    np.testing.assert_allclose(cell_hyb.direct, cell_ref.direct, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(cell_hyb.wing, cell_ref.wing, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(sl_hyb.projector, sl_ref.projector, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(bk_hyb.final), np.asarray(bk_ref.final), atol=1e-13, rtol=1e-13)
    slots = sb_hyb.bands.slots_of(sb_ref.bands)[:n_b]
    np.testing.assert_allclose(np.asarray(bk_hyb.open)[:, slots], np.asarray(bk_ref.open)[:, :n_b], atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(bk_hyb.mixing)[:, slots][:, :, slots], np.asarray(bk_ref.mixing)[:, :n_b, :n_b], atol=1e-13,
    )


# ---------------------------------------------------------------------------
# 4. need_t=False in exchange_minus_xc & captured Sigma_x in _finish_carriers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("real_gamma", [True, False])
def test_need_t_false_and_captured_bare_exchange_parity(cpu_mesh_2x2, real_gamma):
    """need_t=False matches need_t=True to < 1e-14, and captured Sigma_x matches standalone bare-exchange < 1e-14."""
    rng, mesh = np.random.default_rng(505 + int(real_gamma)), cpu_mesh_2x2
    n_occ, n_b = 3, 11
    spheres, c_all, energy, meta, n_mu = _make_gamma_system(rng, n_b, n_occ, real_gamma=real_gamma, n_k=1)
    f_raw = _random(rng, 1, n_mu, spheres.g.shape[1])
    f_even = 0.5 * (f_raw + np.conj(f_raw[:, :, spheres.partner[0]]))
    fields_dev = _rows(f_even.real - f_even.imag, mesh)
    frame_dev = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    sb = _make_contiguous_stored_reference(
        c_all, energy, spheres, meta, n_occ, fields_dev, frame_dev, mesh, real_gamma=real_gamma,
    )
    q_w = np.array([1.0])
    half = sb.frame * jnp.asarray(-q_w)[:, None, None]
    outer = bands.Outer(sb.occupied, mesh)
    term_ex = bands.exchange_term(energy, n_occ, np.ones(energy.shape), 0)

    t_full, y_full = sb.act([half], outer, [term_ex.f], [term_ex.g], ((0, 0, 0, 1.0),), need_t=True)
    t_skip, y_skip = sb.act([half], outer, [term_ex.f], [term_ex.g], ((0, 0, 0, 1.0),), need_t=False)
    assert (len(list(t_full)), len(list(t_skip))) == (1, 0)
    np.testing.assert_allclose(np.asarray(y_skip[0]), np.asarray(y_full[0]), atol=1e-14, rtol=1e-14)

    # Verify Backward.add capture_y gives bit-identical Sigma_x to standalone act!
    p = np.zeros_like(energy)
    p[0, 0], p[0, n_occ] = -0.4, 0.4
    own = sb.occupied.pad(p) / len(energy)
    ref_ex = float((own * pw.row_products(sb.occupied.rows, y_full[0], mesh)).sum())

    z_neg_id = _face(-q_w[:, None, None] * np.eye(n_mu)[None], mesh)
    mats = NS(all_q=lambda ch: z_neg_id)
    captured = {7: None}
    bk = bands.Backward(sb)
    bk.add([bands.exchange_term(energy, n_occ, p, 7)], mats, bands.Outer(sb.occupied, mesh), capture_y=captured)
    got_ex = float((own * captured[7]).sum())
    assert abs(ref_ex) > 1e-6
    assert got_ex == pytest.approx(ref_ex, rel=1e-14, abs=1e-14)


# ---------------------------------------------------------------------------
# 5. Active-band sliced _internal_bands CG parity (< 1e-13)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("real", [False, True])
def test_internal_bands_active_slice_cg_parity(cpu_mesh_2x2, monkeypatch, real):
    """Active-band sliced CG on hybrid cyclic-empty bands runs on k_act < L and matches full-band CG < 1e-13.

    ``real``: all functions are real at Gamma, and the solver works on their real rows; the reference is complex."""
    rng, mesh = np.random.default_rng(606), cpu_mesh_2x2
    n_occ, n_b = 3, 15
    spheres, c_all, energy, meta, n_mu = _make_gamma_system(rng, n_b, n_occ, real_gamma=True, n_k=1)
    # Place empty bands spanning [0.3, 4.5] so ~half are below e_max - _BELOW_BORDER (3.5)
    energy = np.array([[-1.5, -0.9, -0.3, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.5, 3.6, 3.8, 4.0, 4.2, 4.5]])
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
        levels=NS(n_stored=n_b), even=True, device_budget=1e9, fields=fields_dev,
        frame=NS(all_q=lambda row: frame_dev),
        potentials=NS(q=spheres.k_crys, g=np.moveaxis(spheres.g, 1, 2), live=spheres.live),
        receipt={},
    )
    sb = bands.StoredBands(prep)
    l_tot = int(sb.bands.rows.shape[1]) // int(mesh.size)           # 1 + 3 = 4

    mirrored = spheres.partner[0]
    partner = pw.everywhere(spheres.partner, mesh)
    h_diag = np.linspace(5.0, 12.0, spheres.g.shape[1])
    h_diag = 0.5 * (h_diag + h_diag[mirrored])

    def random_functions(shape):
        x = _random(rng, *shape)
        return _rows(0.5 * (x + np.conj(x[..., mirrored])), mesh)
    field = NS(
        short_waves=pw.everywhere((1.0 / h_diag)[None, None, :], mesh),
        shifted=lambda x, orb: x * pw.everywhere(h_diag[None, None, :] - orb.energy[..., None], mesh),
        _real_gamma=real, real=lambda x: _rows(np.asarray(x).real - np.asarray(x).imag, mesh),
        as_complex=lambda x: x if jnp.iscomplexobj(x) else pw.complex_rows(x, partner, mesh),
    )
    work = NS(prep=prep, stored=sb, field=field)
    back = bands.Backward(sb)
    back.open = random_functions(sb.bands.rows.shape)
    back.final = random_functions(sb.occupied.rows.shape)
    back.mixing = _face(_hermitian(rng, 1, sb.bands.rows.shape[1], sb.bands.rows.shape[1]), mesh)

    # Run on tiny synthetic system: default _ACTIVE_CG_MIN_SAVED_ELEMS gate skips slicing (avoids +6 cold compiles)
    cg_widths = []
    orig_cg = energies.conjugate_gradients

    def _spy_cg(apply, rhs, precond, m, **kw):
        assert jnp.iscomplexobj(rhs) != real
        cg_widths.append(int(rhs.shape[1]) // int(m.size))
        return orig_cg(apply, rhs, precond, m, **kw)

    monkeypatch.setattr(energies, "conjugate_gradients", _spy_cg)
    slope_full_gated = energies.Slope(rhs=jnp.zeros_like(sb.occupied.rows))
    energies._internal_bands(work, back, slope_full_gated)
    assert cg_widths == [l_tot], f"tiny system must skip active-CG slicing, got {cg_widths}"

    # Force scale-only active-slice branch (_ACTIVE_CG_MIN_SAVED_ELEMS=0): runs on k_act < L with < 1e-13 parity!
    cg_widths.clear()
    monkeypatch.setattr(energies, "_ACTIVE_CG_MIN_SAVED_ELEMS", 0)
    slope_sliced = energies.Slope(rhs=jnp.zeros_like(sb.occupied.rows))
    energies._internal_bands(work, back, slope_sliced)
    monkeypatch.undo()

    assert len(cg_widths) == 1 and 0 < cg_widths[0] < l_tot, f"expected active slice < {l_tot}, got {cg_widths}"

    # Reference full-band CG without slicing
    place = sb.bands.band_indices
    live = sb.bands.live
    low = live & (place >= n_occ) & (sb.bands.energy < float(sb.bands.energy[:, live].max(axis=1).min()) - energies._BELOW_BORDER)
    chi_ref, steps_ref = orig_cg(
        lambda x: back.outside(field.shifted(x, sb.bands)),
        -1.0 * back.outside(back.open * pw.everywhere((low * 1.0)[..., None], mesh)),
        lambda r: back.outside(r * field.short_waves), mesh,
        what="reference full-band CG",
    )
    assert work.prep.receipt["steps_border"][-1] == steps_ref
    np.testing.assert_allclose(np.asarray(slope_sliced.pairs[-1][1]), np.asarray(chi_ref), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(slope_sliced.rhs), np.asarray(back.outside(back.final)), atol=1e-13)


# ---------------------------------------------------------------------------
# 6. Quadrature MoS2 n_line <= 8 + accuracy across regimes
# ---------------------------------------------------------------------------

def test_quadrature_mos2_n_line_and_accuracy():
    """MoS2 108-atom parameters need n_line <= 12 for an error below 2e-3."""
    gap_mos2 = 1.7872 / RYD_TO_EV
    depth_mos2 = (0.570 / RYD_TO_EV, 0.973 / RYD_TO_EV)
    edge_mos2 = 50.848 / RYD_TO_EV
    top_mos2 = 60.0 / RYD_TO_EV
    rule = quadrature.response_rule(gap_mos2, top_mos2, deep=False, closest=gap_mos2 - max(depth_mos2))
    line = quadrature.carrier_rule(
        rule, depth=depth_mos2, lowest=gap_mos2,
        far=(top_mos2 - gap_mos2, 13.0 / RYD_TO_EV),
        edge=edge_mos2 - gap_mos2 - depth_mos2[0],
        eta=0.25 / RYD_TO_EV,
    )
    assert line.c.shape[1] <= 12
    assert line.error < 2.0e-3

    # Narrow definite window keeps <= 1e-4 relative accuracy
    t_narrow = quadrature._box_times(1.0, 2.0, 0.0, False)
    d_grid = np.linspace(1.0, 2.0, 300)
    w_exp = np.exp(-np.abs(t_narrow.imag)[None, :] * d_grid[:, None])
    coef, *_ = np.linalg.lstsq(w_exp, 1.0 / d_grid, rcond=None)
    assert float(np.max(np.abs(w_exp @ coef - 1.0 / d_grid) * d_grid)) <= 1.0e-4


# ---------------------------------------------------------------------------
# 7. HBM peak fixes: blocks(..., both=True), _screen stack order, early z.release
# ---------------------------------------------------------------------------

def test_blocks_both_sizing_and_early_z_release(cpu_mesh_2x2, monkeypatch):
    """Preparation.blocks(both=True) uses tighter share/work, and _outer_slope releases z BEFORE closure."""
    from lxkit import memory
    prep = object.__new__(Preparation)
    prep.mesh, prep.n_q, prep.n_mu = cpu_mesh_2x2, 1, 1024
    prep.real = np.array([True])
    prep.device_budget = 80e9
    mat_bytes = prep.matrix(range(0, 1))
    # Give room enough for 60 matrices so both=False vs both=True produce distinct block sizes
    monkeypatch.setattr(memory, "room", lambda bucketed=False: 60.0 * mat_bytes)
    b_single = prep.blocks(16, range(0, 1), held=3, both=False)
    b_both = prep.blocks(16, range(0, 1), held=3, both=True)
    assert len(b_both[0]) < len(b_single[0])
    assert len(b_single[0]) == 10 and len(b_both[0]) == 5

    # Early z release before work.closure in _outer_slope
    mesh = cpu_mesh_2x2
    prep_s = object.__new__(Preparation)
    prep_s.mesh, prep_s.n_q, prep_s.n_mu = mesh, 1, 8
    prep_s.real = np.array([True])
    prep_s.receipt, prep_s.stacks = {"seconds": {}}, set()
    prep_s.roomy = lambda size=0.0: True
    prep_s.lap = lambda *a, **kw: None
    z_stack = Stack(prep_s, 2)
    pulls_stack = Stack(prep_s, 4)

    events = []
    orb = pw.Orbitals(
        _rows(np.zeros((1, 4, 5), dtype=np.complex128), mesh),
        _face(np.zeros((1, 4, 8), dtype=np.complex128), mesh),
        np.zeros((1, 4)), 0, 4,
    )
    outer = NS(orbitals=orb, mixing=pw.zeros((1, 4, 4), pw.FACE, mesh), open=jnp.zeros_like(orb.rows))
    back = NS(
        mixing=pw.zeros((1, 4, 4), pw.FACE, mesh),
        add=lambda terms, z, out, **kw: events.append(("add", z.store.is_deleted())),
    )

    def _closure(pulls, row, orbitals, weight):
        events.append(("closure", z_stack.store.is_deleted(), pulls.store.is_deleted()))
        return jnp.zeros_like(orb.rows), jnp.zeros_like(orb.rows), 0.0, 0.0

    _closure.aside = back.aside = contextlib.nullcontext
    work = NS(prep=prep_s, field=NS(rest=lambda: None), closure=_closure)
    energies._outer_slope(work, [], z_stack, pulls_stack, 0, outer, np.ones((1, 4)), back)
    assert events == [("add", False), ("closure", True, False)]
    pulls_stack.release()


# ---------------------------------------------------------------------------
# 8. Driver cohesion: without_small clamp, degenerate kernel gate, skip pruning
# ---------------------------------------------------------------------------

def test_driver_without_small_clamp_kernel_degen_gate_and_skip_pruning(tmp_path, monkeypatch):
    """without_small clamps share>=1, _refuse_split_kernel_window gates all systems, and shallow kernel skips prune."""
    # 1. without_small clamp for share >= 1.0 (never IndexError)
    p = np.array([[0.1, 0.3, 0.6, -0.2, -0.8]])
    for sh in (1.0, 1.5, 2.0):
        out = driver.without_small(p, share=sh)
        assert np.isfinite(out).all()
        assert np.sum(np.maximum(out, 0.0)) == pytest.approx(1.0)
        assert np.sum(np.maximum(-out, 0.0)) == pytest.approx(1.0)

    # 2. _refuse_split_kernel_window refuses split degenerate multiplet at first OR stop (no RealGammaGauge!)
    e_deg = np.array([[-2.0, -1.0, -1.0, -1.0, 0.5, 0.5, 1.5]])     # multiplets [0], [1,4), [4,6), [6]
    k_ok = Kernel("eg.h5", 1, 0.5, 0.4, 0.05, 0.05, (1, 1, 1), np.zeros((1, 5, 5)), None, np.zeros((1, 5)))
    driver._refuse_split_kernel_window(k_ok, e_deg)                 # [1, 6) closed -> passes!

    k_split_lo = Kernel("eg.h5", 2, 0.5, 0.4, 0.05, 0.05, (1, 1, 1), np.zeros((1, 4, 4)), None, np.zeros((1, 4)))
    with pytest.raises(ValueError, match="GATE exciton_gradient_orbitals"):
        driver._refuse_split_kernel_window(k_split_lo, e_deg)

    k_split_hi = Kernel("eg.h5", 1, 0.5, 0.4, 0.05, 0.05, (1, 1, 1), np.zeros((1, 4, 4)), None, np.zeros((1, 4)))
    with pytest.raises(ValueError, match="GATE exciton_gradient_orbitals"):
        driver._refuse_split_kernel_window(k_split_hi, e_deg)

    # 3. run_forces skips without_small when kernel is present and max_depth <= REACH * gap,
    #    but prunes when kernel is None OR max_depth > REACH * gap.
    from gw.forces import preparation as forces_prep
    seen_carriers = []

    class _AbortPrep:
        def __init__(self, *_a, carriers=None, **_kw):
            seen_carriers.append(carriers.copy())
            raise RuntimeError("stop_after_prep")

    e_grid = np.array([[-2.0, -0.2, 0.0, 1.0, 1.2, 3.0]])           # n_occ=3, top=0.0, gap=1.0
    occ_grid = np.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    p_shallow = np.array([[0.0, -1e-4, -0.9999, 0.9999, 1e-4, 0.0]])  # max_depth = 0.2 <= 0.75 * 1.0
    p_deep = np.array([[-1e-4, 0.0, -0.9999, 0.9999, 0.0, 1e-4]])     # max_depth = 2.0 > 0.75 * 1.0
    k_stub = Kernel("eg.h5", 0, 0.5, 0.4, 0.05, 0.05, (1, 1, 1), np.zeros((1, 6, 6)), None, np.zeros((1, 6)))
    wfn_stub = NS(ntran=1, kvecs=lambda k="full_bz": np.zeros((1, 3)))
    sym_stub = NS(nk_tot=1, q_irr_full_idx=np.array([0]))
    meta_stub = NS(b_id_3=6)
    cfg = NS(input_dir=str(tmp_path), forces=NS(rpa=False, density_file="x.h5", density_state=1, frequencies=0),
             sigma=NS(regularization_ev=0.1))

    for p_in, kern_in, expect_pruned in ((p_shallow, k_stub, False), (p_shallow, None, True), (p_deep, k_stub, True)):
        seen_carriers.clear()
        with monkeypatch.context() as mp:
            mp.setattr("gw._bank_quadrature.response_weights", lambda *_a, **_kw: (e_grid, occ_grid))
            mp.setattr(driver, "read_weights", lambda *_a, _p=p_in, **_kw: (_p.copy(), "exc"))
            mp.setattr("gw.forces.kernel.read_kernel", lambda *_a, _k=kern_in, **_kw: _k)
            mp.setattr(forces_prep, "Preparation", _AbortPrep)
            with pytest.raises(RuntimeError, match="stop_after_prep"):
                driver.run_forces(None, wfn_stub, meta_stub, cfg, sym=sym_stub, V_q=None, zeta_source=None, mesh_xy=None)
        if expect_pruned:
            assert not np.array_equal(seen_carriers[0], p_in)
        else:
            np.testing.assert_array_equal(seen_carriers[0], p_in)


def test_head_compress_potentials_native_complex_broadcast(monkeypatch):
    """Cell._compress_potentials broadcasts complex128 directly via broadcast_from_process (no real/imag split)."""
    rng = np.random.default_rng(707)
    u_cplx = _random(rng, 4, 6, 3)
    seen_dtypes = []

    def _spy_bcast(x, *, src_rank=0, mesh=None):
        arr = np.asarray(x)
        seen_dtypes.append(arr.dtype)
        return arr

    monkeypatch.setattr(collectives, "process_rank_world", lambda: (0, 2))
    monkeypatch.setattr(collectives, "broadcast_from_process", _spy_bcast)
    q_b, c_b = head.Cell._compress_potentials(u_cplx, None, is_real=False)
    assert q_b.dtype == np.complex128 and c_b.dtype == np.complex128
    assert seen_dtypes == [np.int64, np.complex128, np.complex128]
    reconstructed = np.einsum("mk,kna->nma", q_b, c_b)
    np.testing.assert_allclose(reconstructed, u_cplx, atol=1e-13)


def test_active_local_range_bucketing_and_screen_stack_order(cpu_mesh_2x2, monkeypatch):
    """_active_local_range buckets cleanly (MoS2 dimensions) and _screen(both=True) allocates RPA stacks first."""
    # MoS2 108-atom layout: n_occ=486, n_stored=4212, P=4 -> L_occ=122, L_emp=932, L=1054
    n_occ, n_stored, ranks = 486, 4212, 4
    l_occ, l_emp = -(-n_occ // ranks), -(-(n_stored - n_occ) // ranks)
    l_tot = l_occ + l_emp
    order = np.full((ranks, l_tot), -1, dtype=np.int32)
    r_arr = np.arange(ranks, dtype=np.int32)[:, None]
    occ_b = r_arr * l_occ + np.arange(l_occ, dtype=np.int32)[None, :]
    order[:, :l_occ] = np.where(occ_b < n_occ, occ_b, np.int32(-1))
    emp_b = n_occ + np.arange(l_emp, dtype=np.int32)[None, :] * ranks + r_arr
    order[:, l_occ:] = np.where(emp_b < n_stored, emp_b, np.int32(-1))
    orb_mock = pw.Orbitals(
        NS(shape=(1, ranks * l_tot, 1)), None, np.zeros((1, ranks * l_tot)), 0, n_stored, order=order.reshape(-1),
    )

    g_hole = (np.arange(n_stored) < n_occ).astype(np.float64)[None]
    assert bands._active_local_range(g_hole, orb_mock, n_occ, ranks) == (0, l_occ)

    g_all = np.ones((1, n_stored), dtype=np.float64)
    assert bands._active_local_range(g_all, orb_mock, n_occ, ranks) == (0, l_tot)

    g_zero = np.zeros((1, n_stored), dtype=np.float64)
    assert bands._active_local_range(g_zero, orb_mock, n_occ, ranks) == (0, l_occ)

    # Wave 5B two-width contract: empty-band weights stay at full l_tot (0 intermediate empty-bucket compiles)
    seen_widths = {l_occ}
    for n_act in (10, 400, 1200, 2200, 3300, 3726):
        g_e = np.zeros((1, n_stored), dtype=np.float64)
        g_e[0, n_occ:n_occ + n_act] = 1.0
        j_lo, k_w = bands._active_local_range(g_e, orb_mock, n_occ, ranks)
        assert (j_lo, k_w) == (0, l_tot)
        seen_widths.add(k_w)
    assert seen_widths == {l_occ, l_tot}

    # Verify _screen(both=True) allocates z_rpa (n_chi_c) & pulls_rpa (5) BEFORE z, pulls, z_line!
    alloc_ns = []

    class _StopStack:
        def __init__(self, prep, n, **_kw):
            alloc_ns.append(int(n))
            if len(alloc_ns) == 5:
                raise RuntimeError("stop_after_allocs")

        def release(self):
            pass

    monkeypatch.setattr(energies, "Stack", _StopStack)
    monkeypatch.setattr(energies, "_carriers_in_trial", lambda prep: 0.0)
    prep_stub = NS(
        mesh=cpu_mesh_2x2, g_s=2.0, levels=NS(edge_ry=3.0),
        groups=[], q_weight=np.array([1.0]), n_q=1, n_mu=8,
    )
    work_stub = NS(prep=prep_stub, rule=NS(nu=np.ones(2), c=np.ones((2, 11))))
    car_rule_stub = NS(points=np.zeros(0, complex))
    with pytest.raises(RuntimeError, match="stop_after_allocs"):
        energies._screen(
            work_stub, None, np.ones((2, 13)),
            line=NS(), c_line=np.ones((2, 7)), rule=car_rule_stub, both=True,
        )
    # Order must be: z_rpa (11), pulls_rpa (5), z (13), pulls (10), z_line (7 + 1 + 4 = 12)
    assert alloc_ns == [11, 5, 13, 10, 12]


def test_driver_read_weights_periodic_kpoint_bijection(tmp_path):
    """read_weights wraps periodic k-points via match_kpoints_periodic and rejects duplicates."""
    import h5py
    k_wfn = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    energy = np.array([[-1.0, 1.0], [-0.9, 1.1]])

    # Wrapped + swapped k-points succeed and permute weights back to k_wfn order
    p_ok = tmp_path / "wrapped.h5"
    with h5py.File(p_ok, "w") as f:
        f.create_dataset("kpts", data=np.array([[-0.5, 1.0, 0.0], [1.0, -1.0, 0.0]]))
        f.create_dataset("density", data=np.array([[-0.3, 0.3], [-0.7, 0.7]]))
    got, _ = driver.read_weights(str(p_ok), 1, n_occ=1, k_crys=k_wfn, energy=energy, mesh=None)
    np.testing.assert_allclose(got, np.array([[-0.7, 0.7], [-0.3, 0.3]]), atol=1e-15)

    # Duplicate k-points fail closed with GATE gw_density_file
    p_dup = tmp_path / "dup.h5"
    with h5py.File(p_dup, "w") as f:
        f.create_dataset("kpts", data=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        f.create_dataset("density", data=np.array([[-0.3, 0.3], [-0.7, 0.7]]))
    with pytest.raises(ValueError, match="GATE gw_density_file"):
        driver.read_weights(str(p_dup), 1, n_occ=1, k_crys=k_wfn, energy=energy, mesh=None)

