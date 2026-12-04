"""Wave 3 Worker 1 regression & micro-benchmark suite (P=4 GPU):
- Upgraded symmetry_maps.project_little_group_operator (local chunked fori_loop,
  paired-TRIM halving, separated unitary/antiunitary, nonlocal precomputed phases,
  O(1) fast cache, fused fixed-q projection + stats).
- QSGW-W_hat: lr_channels ordered_psum + cached AOT executables (3 compiles cold,
  0 repeat) + donated FchiW; ladder_tangential fused checks; ladder_head_fit batched
  quad24+48 & 1-collective agreed_max; screening_bse on_z streaming.
- CD-GW & sector_sigma: zero jit(lambda), cached module-level JITs, donated
  accumulators/Dyson buffers, empty knot chunk Dyson skip, cd_accumulator_code_digest,
  sector_sigma donated _merge_components.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import time
from types import SimpleNamespace

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

_STACK = (runtime.initialize_communicator_stack()
          if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None)

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    if _STACK is not None:
        return _STACK.mesh
    if jax.device_count() < 4:
        pytest.skip("requires 4 devices for 2x2 mesh tests")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _put(mesh: Mesh, arr: np.ndarray, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a, NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _reference_little_group(plus_h, partner_h, *, qids, qfrac, rotations, perm, wraps, active, kgrid, nsp):
    """Independent NumPy reference for Reynolds little-group projection."""
    grid = np.asarray(kgrid, dtype=np.int64)
    denom = int(np.lcm.reduce(grid))
    coords = np.stack(np.unravel_index(qids, tuple(grid)), axis=1)
    scaled = coords * (denom // grid)[None, :]
    w_ref = np.zeros_like(plus_h)
    wt_ref = np.zeros_like(partner_h)
    for p, pt in enumerate(scaled):
        rows = active[np.all((rotations[active] @ pt - pt) % denom == 0, axis=1)]
        scale = 1.0 / float(rows.size)
        for s in rows:
            s = int(s)
            anti = s >= nsp
            ph = np.exp(2j * np.pi * (wraps[s] @ qfrac[p]))
            pr = perm[s]
            src_w = partner_h[p] if anti else plus_h[p]
            src_wt = plus_h[p] if anti else partner_h[p]
            gw = src_w[np.ix_(pr, pr)]
            gwt = src_wt[np.ix_(pr, pr)]
            if anti:
                w_ref[p] += scale * (np.conj(ph)[:, None] * gw * ph[None, :])
                wt_ref[p] += scale * (ph[:, None] * gwt * np.conj(ph)[None, :])
            else:
                w_ref[p] += scale * (ph[:, None] * gw * np.conj(ph)[None, :])
                wt_ref[p] += scale * (np.conj(ph)[:, None] * gwt * ph[None, :])
    return w_ref, wt_ref


@pytest.mark.parametrize("is_local", [True, False])
@pytest.mark.parametrize("trs_measured", [True, False])
@pytest.mark.parametrize("n_parents", [3, 18])
def test_project_little_group_operator_parity_and_bounded_hlo(is_local, trs_measured, n_parents):
    """Upgraded project_little_group_operator matches exact NumPy reference for local & nonlocal maps."""
    from gw.qgrid_symmetry import tangential_operator_realizer
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    from symmetry_maps import project_little_group_operator

    mesh = _mesh_2x2()
    grid = (4, 4, 4)
    nsp = 2
    eye = np.eye(3, dtype=np.int32)
    rotations = np.stack([eye, -eye, -eye, eye], axis=0)
    m = 16
    id_perm = np.arange(m, dtype=np.int32)
    # Local involution swaps within each shard (0..7, 8..15); nonlocal rolls across shards.
    inv_perm = (np.array([i ^ 1 for i in range(m)], dtype=np.int32) if is_local
                else np.roll(id_perm, m // 2).astype(np.int32))
    sym_perm = np.stack([id_perm, inv_perm, id_perm, inv_perm], axis=0)
    rng = np.random.default_rng(700 + 100 * int(is_local) + 10 * int(trs_measured) + n_parents)
    L_inv = rng.integers(-1, 2, size=(m, 3), dtype=np.int32)
    L_zero = np.zeros((m, 3), dtype=np.int32)
    L_table = np.stack([L_zero, L_inv, L_zero, L_inv], axis=0)

    qids = (np.array([0, 2 * 16, 1 * 16], dtype=np.int32) if n_parents == 3
            else np.arange(n_parents, dtype=np.int32))
    qfrac = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, dtype=np.float64)[None, :]
    n_full = int(np.prod(grid))
    active = np.array([0, 1, 2, 3], dtype=np.int32) if trs_measured else np.array([0, 1, 3], dtype=np.int32)

    plus_h = rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m))
    # Use a non-transpose partner to verify algebraic generality (not just symmetric inputs).
    partner_h = rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m))
    plus = _put(mesh, plus_h, P(None, "x", "y"))
    partner = _put(mesh, partner_h, P(None, "x", "y"))

    got_w, got_wt = project_little_group_operator(
        plus, transposed_partner=partner, q_full_idx=qids, q_irr_frac=qfrac,
        sym_mats_k=rotations, sym_perm=sym_perm, L_table=L_table,
        active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp, mesh=mesh)
    ref_w, ref_wt = _reference_little_group(
        plus_h, partner_h, qids=qids, qfrac=qfrac, rotations=rotations,
        perm=sym_perm, wraps=L_table, active=active, kgrid=grid, nsp=nsp)

    np.testing.assert_allclose(_gather(got_w), ref_w, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(got_wt), ref_wt, rtol=1e-13, atol=1e-13)

    if trs_measured:
        # Paired TRIM parent q=0 satisfies W_lg == Wt_lg identically.
        np.testing.assert_allclose(_gather(got_w)[0], _gather(got_wt)[0], rtol=1e-14, atol=1e-14)

    # Also test complex64 dtype preservation on local path.
    if is_local and n_parents == 3:
        got_w32, got_wt32 = project_little_group_operator(
            _put(mesh, plus_h.astype(np.complex64), P(None, "x", "y")),
            transposed_partner=_put(mesh, partner_h.astype(np.complex64), P(None, "x", "y")),
            q_full_idx=qids, q_irr_frac=qfrac, sym_mats_k=rotations, sym_perm=sym_perm,
            L_table=L_table, active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp, mesh=mesh)
        assert got_w32.dtype == jnp.complex64 and got_wt32.dtype == jnp.complex64
        np.testing.assert_allclose(_gather(got_w32), ref_w.astype(np.complex64), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_gather(got_wt32), ref_wt.astype(np.complex64), rtol=1e-5, atol=1e-5)

    # Exercise tangential_operator_realizer fast cache path + bounded HLO on local large panel.
    if is_local and n_parents == 18:
        class _IdentityAxis:
            def pack_permutations_host(self, arr, require_local=False):
                return np.asarray(arr, dtype=np.int32)
            def pack_host(self, arr, axis=1, fill_value=0):
                return np.asarray(arr, dtype=np.int32)

        meta = SimpleNamespace(mu_basis=SimpleNamespace(
            mesh_xy=mesh, n_logical=m, n_packed=m, active_mask=np.ones(m, dtype=bool),
            layout=SimpleNamespace(axis=_IdentityAxis())))
        header = dict(
            recipe=dict(operator_realization=shared_real_pole_v1_r3b["operator_realization"]),
            representation="scalar-trs-even-s" if trs_measured else "scalar-ordered-ph",
            nspinor=2, q_order="canonical-full-flat", q_shift=np.zeros(3),
            grid=grid, n_mu_logical=m, n_q_irr=len(qids), q_irr_full_idx=qids,
            qirr=dict(n_sym_spatial=nsp, irr_idx_q=np.zeros(n_full, np.int32),
                      sym_idx_q=np.zeros(n_full, np.int32), q_irr_frac=qfrac,
                      sym_perm=sym_perm, L_table=L_table),
            operations=dict(rows=np.arange(2 * nsp, dtype=np.int32),
                            antiunitary=np.arange(2 * nsp) >= nsp,
                            rotation=rotations, authorized_rows=active, typing_source="test"))
        realize = tangential_operator_realizer(meta, header, q_full_idx=qids, mesh_xy=mesh)
        w1, wt1 = realize(plus, partner)
        w2, wt2 = realize(plus, partner)
        np.testing.assert_allclose(_gather(w1), ref_w, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(_gather(wt2), ref_wt, rtol=1e-13, atol=1e-13)

        # Verify bounded HLO size for local chunked projector.
        from symmetry_maps import qgrid_trs
        proj = list(qgrid_trs._LITTLE_GROUP_FAST_CACHE.values())[-1][1]
        hlo_lines = len(proj.lower(plus, partner).as_text().splitlines())
        assert hlo_lines < 700, f"expected compact chunked HLO (<700 lines), got {hlo_lines}"


def test_project_fixed_q_fused_parity():
    """Fused QgridTrsPolicy.project_fixed_q matches exact (A + conj(A))/2 and residual."""
    from symmetry_maps import build_qgrid_trs_policy, trs_project_self_negative_q_rows

    mesh = _mesh_2x2()
    grid = (2, 2, 2)
    qids = np.array([0, 1, 4], dtype=np.int32)  # 0=(0,0,0) TRIM, 1=(0,0,1) TRIM, 4=(1,0,0) TRIM on 2x2x2
    grid4 = (4, 4, 4)
    qids4 = np.array([0, 1, 2 * 16], dtype=np.int32)  # 0 TRIM, 1 non-TRIM, 32=(2,0,0) TRIM
    n_full = 64
    policy_trs = build_qgrid_trs_policy(
        trs_measured=True, irr_idx_q=np.arange(n_full, dtype=np.int32),
        sym_idx_q=np.zeros(n_full, dtype=np.int32), q_irr_full_idx=np.arange(n_full, dtype=np.int32),
        kgrid=grid4, n_sym_spatial=1, context="test_fused")
    policy_no_trs = build_qgrid_trs_policy(
        trs_measured=False, irr_idx_q=np.arange(n_full, dtype=np.int32),
        sym_idx_q=np.zeros(n_full, dtype=np.int32), q_irr_full_idx=np.arange(n_full, dtype=np.int32),
        kgrid=grid4, n_sym_spatial=1, context="test_fused_notrs")

    rng = np.random.default_rng(811)
    op_h = rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))
    op = _put(mesh, op_h, P(None, "x", "y"))

    out, removed = policy_trs.project_fixed_q(op, qids4)
    expected = op_h.copy()
    expected[[0, 2]] = np.real(op_h[[0, 2]])
    np.testing.assert_allclose(_gather(out), expected, rtol=1e-14, atol=1e-14)
    ref_rem = np.max(np.abs(op_h[[0, 2]] - np.conj(op_h[[0, 2]]))) / np.max(np.abs(op_h))
    assert removed == pytest.approx(ref_rem, rel=1e-13)

    standalone = trs_project_self_negative_q_rows(op, qids4, kgrid=grid4)
    np.testing.assert_allclose(_gather(standalone), expected, rtol=1e-14, atol=1e-14)

    out_nt, rem_nt = policy_no_trs.project_fixed_q(op, qids4)
    assert rem_nt is None
    np.testing.assert_array_equal(_gather(out_nt), op_h)


def test_lr_channels_ordered_psum_cached_compile_and_donate(tmp_path, monkeypatch):
    """lr_channels uses ordered_psum, caches AOT executables (3 cold, 0 repeat), donates FchiW."""
    from gw import lr_channels as LC, w_isdf, restart_q_storage
    from runtime import aot_memory

    mesh = _mesh_2x2()
    nq, nl, logical = 3, 2, 12
    rng = np.random.default_rng(919)
    F = 0.02 * (rng.normal(size=(nq, nl, logical)) + 1j * rng.normal(size=(nq, nl, logical)))
    X = 0.02 * (rng.normal(size=(nq, logical, logical)) + 1j * rng.normal(size=(nq, logical, logical)))
    chi = -X @ X.conj().transpose(0, 2, 1)
    v = np.array([[0.0, 0.2], [0.1, 0.3], [0.4, 0.05]])
    V = 0.5 * np.eye(logical)[None] + np.einsum("qam,qa,qan->qmn", F.conj(), v, F)
    W = np.linalg.solve(np.eye(logical)[None] - V @ chi, V)
    fchi_ref = F @ chi
    chif_ref = chi @ F.conj().transpose(0, 2, 1)
    G_ref = F + fchi_ref @ W
    Q_ref = G_ref @ chif_ref
    A_ref = np.eye(nl)[None] + Q_ref * v[:, None, :]
    expected_Ft = np.linalg.solve(A_ref, G_ref)
    expected_P = np.linalg.solve(A_ref, Q_ref)
    expected_P = 0.5 * (expected_P + expected_P.conj().transpose(0, 2, 1))

    fdev = _put(mesh, F, P(None, None, ("x", "y")))
    cdev = _put(mesh, chi, P(None, "x", "y"))
    wdev = _put(mesh, W, P(None, "x", "y"))
    q = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]])
    ch = SimpleNamespace(v=v, gvec=np.zeros((nq, nl, 3), np.int32))
    monkeypatch.setattr(LC, "read_channel_rows", lambda *a, **kw: (fdev, ch, 0, "point", logical))
    monkeypatch.setattr(w_isdf, "_w_solve_pref_scalar", lambda meta: 1.0)
    captured = {}
    monkeypatch.setattr(restart_q_storage, "deposit_lr_channels", lambda p: captured.update(p))

    (tmp_path / "tmp").mkdir(exist_ok=True)
    (tmp_path / "tmp" / "zeta_q.h5").touch()

    config = SimpleNamespace(input_dir=str(tmp_path), head=SimpleNamespace(mc_average_vcoul_body=False))
    meta = SimpleNamespace(sys_dim=3, mu_basis=None, kgrid=(3, 1, 1))

    LC._LR_COMPILED.clear()
    quotes = []
    orig_quote = aot_memory.compiled_new_bytes
    monkeypatch.setattr(aot_memory, "compiled_new_bytes", lambda exe: (quotes.append(exe), orig_quote(exe))[1])

    state1 = LC.begin(cdev, config=config, meta=meta, sym=None, centroid_indices=None,
                      wedge=({"q_irr_frac": q},), mesh_xy=mesh)
    LC.finish(state1, wdev)
    assert len(quotes) == 4
    # F*chi and (F*chi)*W share one compiled executable -> only 3 distinct executables cached!
    assert len(LC._LR_COMPILED) == 3
    np.testing.assert_allclose(_gather(captured["Ft"]), expected_Ft, rtol=3e-14, atol=3e-14)
    np.testing.assert_allclose(captured["P"], expected_P, rtol=3e-14, atol=3e-14)

    # Second run reuses all 3 cached executables (0 new compiles) while still admitting memory!
    before_keys = set(LC._LR_COMPILED.keys())
    state2 = LC.begin(cdev, config=config, meta=meta, sym=None, centroid_indices=None,
                      wedge=({"q_irr_frac": q},), mesh_xy=mesh)
    LC.finish(state2, wdev)
    assert set(LC._LR_COMPILED.keys()) == before_keys
    assert len(quotes) == 8


def test_ladder_tangential_head_fit_and_streaming():
    """Fused ladder_tangential checks, batched quad24+48 + 1-collective head fit, streaming wc_source."""
    from gw.ladder_tangential import _first_sample_checks, _relative_difference
    from gw.ladder_head_fit import fit_ladder_head_actions
    from gw import screening_bse as sb

    mesh = _mesh_2x2()
    rng = np.random.default_rng(1024)
    wc = _put(mesh, rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8)), P(None, "x", "y"))
    wc_neg = wc + 1e-8
    m0 = _put(mesh, np.zeros((2, 8, 8), dtype=np.complex128), P(None, "x", "y"))
    m1 = _put(mesh, np.ones((2, 8, 8), dtype=np.complex128) * 2.0, P(None, "x", "y"))
    m2 = _put(mesh, np.full((2, 8, 8), 1e-9, dtype=np.complex128), P(None, "x", "y"))
    m3 = _put(mesh, np.full((2, 8, 8), 0.5, dtype=np.complex128), P(None, "x", "y"))
    got = np.asarray(jax.device_get(_first_sample_checks(mesh)(wc, wc_neg, m0, m1, m2, m3)))
    ref_even = float(jax.device_get(_relative_difference(mesh)(wc, wc_neg)))
    assert got[0] == pytest.approx(ref_even, rel=1e-14)
    assert got[1] == 0.0
    assert got[2] == pytest.approx(2e-9, rel=1e-13)

    # Head fit on P=4 mesh: quad24+quad48 batched -> exactly 2 evaluate calls on smooth 4-pole oracle!
    omega = np.array([0.07, 0.23, 0.9, 2.7])
    residue = np.array([0.03, 0.17, 0.8, 0.3])
    batch_sizes = []
    def evaluate(z):
        batch_sizes.append(len(z))
        s = z[:, None] ** 2
        return dict(z=z, Wc=np.sum(2 * omega * residue / (s - omega ** 2), axis=1),
                    dWc_ds=-np.sum(2 * omega * residue / (s - omega ** 2) ** 2, axis=1),
                    vc0=12.0, M1=np.sum(omega * residue), M3=np.sum(omega ** 3 * residue))
    recipe = dict(eta_ev=0.25, bank_rule_tolerance=1e-8, direction_cutoff=1e-3,
                  accuracy="production", fit_ids=[0, 1, 2], held_ids=[3, 4],
                  z_ry=[0.3 + 0.15j, 0.8 + 0.15j, 1.5 + 0.15j, 0.55 + 0.15j, 0.4j],
                  distinct_id=[0, 1, 2, 3, 4])
    model, _ = fit_ladder_head_actions(evaluate, recipe, [0j, 0.4 + 0.2j, 1j, 2 + 0.2j], gap=0.12, mesh=mesh)
    assert model["completion"] is True
    assert len(batch_sizes) == 2, f"expected 2 batched callbacks (fit|held, quad24+48), got {batch_sizes}"

    # Verify screening_bse.make_ladder_wc_source streams via on_z (never stacks all z).
    written = []
    orig_prep = sb.prepare_ladder_restart
    orig_wedge = sb._ladder_wedge
    orig_assert = sb._assert_wedge_matches_run
    orig_head = sb._finalize_ladder_head
    import file_io.mpa_store as mpa_store
    orig_write = mpa_store.write_w_slab_collective
    try:
        sb.prepare_ladder_restart = lambda *a, **k: None
        sb._assert_wedge_matches_run = lambda *a, **k: None
        sb._finalize_ladder_head = lambda *a, **k: "head_ok"
        mpa_store.write_w_slab_collective = lambda path, ds, idx, arr, **kw: written.append(idx)

        def fake_ladder_wedge(tf, z_all, m_, **kw):
            assert kw.get("on_z") is not None, "make_ladder_wc_source must pass on_z for streaming"
            for i, z in enumerate(z_all):
                kw["on_z"](i, complex(z), _put(mesh, np.zeros((2, 4, 4), np.complex128), P(None, "x", "y")))
            return SimpleNamespace(wc=None)

        sb._ladder_wedge = fake_ladder_wedge
        src = sb.make_ladder_wc_source(
            None, None, quad=None, e_ref=0.0, sym=None, centroid_indices=None,
            config=SimpleNamespace(input_file="deck.in"), meta=None, mesh_xy=mesh,
            tensors_filename="r.h5", head_resolver=SimpleNamespace(wfn=None))
        V_dummy = _put(mesh, np.zeros((2, 4, 4), np.complex128), P(None, "x", "y"))
        out = src("s.h5", V_dummy, np.array([0j, 1j, 2j]), np.array([0, 1]),
                  SimpleNamespace(n_rmu=4, mu_basis=None), mesh,
                  wc_ready=np.array([False, True, False]))
        assert out == "head_ok"
        assert written == [0, 2], f"expected only unready slabs [0, 2] streamed, got {written}"
    finally:
        sb.prepare_ladder_restart = orig_prep
        sb._ladder_wedge = orig_wedge
        sb._assert_wedge_matches_run = orig_assert
        sb._finalize_ladder_head = orig_head
        mpa_store.write_w_slab_collective = orig_write


def test_cd_sigma_caches_donate_dyson_and_empty_chunk_skip(tmp_path):
    """CD-GW: cached kernels, donated Dyson pair/value parity, digest intact, empty chunk skipped."""
    from gw.cd import sigma as cd

    mesh = _mesh_2x2()
    # 1. Accumulator code digest intact.
    d = cd.cd_accumulator_code_digest()
    assert isinstance(d, str) and len(d) == 64

    # 2. Caching of build_dyson_kernels, qz_flat_programs, cd_to_qpar_program, build_contraction_kernels.
    dp1, dv1 = cd.build_dyson_kernels(mesh, n=8, pref=-0.5)
    dp2, dv2 = cd.build_dyson_kernels(mesh, n=8, pref=-0.5)
    assert dp1 is dp2 and dv1 is dv2
    assert cd.qz_flat_programs(mesh, nq_irr=4, n=8) is cd.qz_flat_programs(mesh, nq_irr=4, n=8)
    assert cd.cd_to_qpar_program(mesh, 2) is cd.cd_to_qpar_program(mesh, 2)
    k1 = cd.build_contraction_kernels(mesh, nk=4, nq_loc=1, eta=0.02, h_ry=0.05, beta=(0.1, 0.5))
    k2 = cd.build_contraction_kernels(mesh, nk=4, nq_loc=1, eta=0.02, h_ry=0.05, beta=(0.1, 0.5))
    assert k1 is k2

    # 3. Donated Dyson pair & value exact parity on P=4 GPU mesh.
    rng = np.random.default_rng(1234)
    b, n = 4, 8
    A = rng.normal(size=(b, n, n)) + 1j * rng.normal(size=(b, n, n))
    H = 0.05 * (A + A.conj().transpose(0, 2, 1))
    chi = 0.02 * (rng.normal(size=(b, n, n)) + 1j * rng.normal(size=(b, n, n)))
    dchi = 0.01 * (rng.normal(size=(b, n, n)) + 1j * rng.normal(size=(b, n, n)))
    pref = -0.5
    spec = P(("x", "y"), None, None)
    wc_got, dw_got = dp1(_put(mesh, H, spec), _put(mesh, chi, spec), _put(mesh, dchi, spec))
    wv_got = dv1(_put(mesh, H, spec), _put(mesh, chi, spec))
    eye = np.eye(n, dtype=np.complex128)[None]
    X = pref * (H @ chi @ H)
    wc_ref = H @ (X @ np.linalg.solve(eye - X, np.broadcast_to(eye, X.shape))) @ H
    w_ref = wc_ref + H @ H
    dw_ref = w_ref @ (pref * dchi) @ w_ref
    np.testing.assert_allclose(_gather(wc_got), wc_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(wv_got), wc_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(dw_got), dw_ref, rtol=1e-13, atol=1e-13)

    # 4. End-to-end P=4 GPU compute_sigma_c_cd_omega_grid: verify empty knot chunks skip Dyson,
    #    and a repeat call reuses all cached module-level JITs with exact bit-for-bit parity.
    grid, nk, nb, s, n_c = (2, 2, 1), 4, 8, 1, 8
    rng2 = np.random.default_rng(42)
    c_arr = lambda *sh: rng2.normal(size=sh) + 1j * rng2.normal(size=sh)
    enk = np.sort(rng2.uniform(-0.4, 0.5, (nk, nb)), axis=1)
    enk[:, 4:] += 0.35
    occ = (np.arange(nb)[None, :] < 4).astype(float) * np.ones((nk, 1))
    efermi = float(0.5 * (enk[:, 3].max() + enk[:, 4].min()))
    psi = c_arr(nk, nb, s, n_c) / 4.0
    A2 = c_arr(nk, n_c, n_c) / 6.0
    Vq = np.einsum("qij,qkj->qik", A2, A2.conj()) + 0.3 * np.eye(n_c)[None]
    kq = np.array([[np.ravel_multi_index(
        tuple((np.array(np.unravel_index(k, grid)) - np.array(np.unravel_index(q, grid))) % grid), grid)
        for k in range(nk)] for q in range(nk)])
    sym = SimpleNamespace(q_irr_full_idx=np.arange(nk), kq_map=kq.T, irr_idx_k=np.arange(nk),
                          sym_idx_k=np.zeros(nk, int), sym_mats_k=np.zeros((2, 3, 3)), nk_red=nk)
    meta = SimpleNamespace(kgrid=grid, nkx=2, nky=2, nkz=1, nk_tot=nk, nspin=1, nspinor_wfnfile=1,
                           b_id_4_chi_user=nb,
                           mu_basis=SimpleNamespace(n_packed=n_c, n_logical=n_c, pack_operator=None))
    slices = SimpleNamespace(sigma=slice(2, 6), sigma_sum=slice(0, nb), full=slice(0, nb), b0=0, b4_logical=nb)
    wfns = SimpleNamespace(
        enk=_put(mesh, enk, P()), occ=_put(mesh, occ, P()), slices=slices,
        psi_nmu=_put(mesh, psi, P(None, "x", None, "y")), green_parent=None)
    B = c_arr(nk, n_c, n_c) / 40.0

    def fake_bank_chi0(wfns_, meta_, mesh_, z_ry, *, q_ids, mu_ry, rule_tolerance, slots, windows=None,
                       rule_capacity=None, rules_file=None, time_reversal=False, save_path=None,
                       allow_partial=False, band_windows=False, remote_margin_ry=None, print_fn=print):
        def chi(points):
            z = np.asarray(points, np.complex128).ravel()[:, None, None, None]
            return _put(mesh_, B[None] / (z - 0.9) - np.conj(np.swapaxes(B, 1, 2))[None] / (z + 0.9),
                        P(None, None, "x", "y"))
        return chi, dict(source="analytic test chi0", points=int(np.asarray(z_ry).size),
                         windows=len(windows or []), rule_groups=[dict(sampled_error=0.0)],
                         rule_nodes=0, rule_tolerance=float(rule_tolerance), band_windows=None)

    orig_bank = cd.bank_chi0
    orig_dyson = cd.build_dyson_kernels
    dyson_calls = []
    def counting_dyson(m_, *, n, pref):
        dp, dv = orig_dyson(m_, n=n, pref=pref)
        def wrapped_dp(*a):
            dyson_calls.append("pair")
            return dp(*a)
        return wrapped_dp, dv
    try:
        cd.bank_chi0 = fake_bank_chi0
        cd.build_dyson_kernels = counting_dyson
        omega_grid = np.linspace(-0.2, 0.2, 3)
        # Deliberately give reach wider than needed so trailing knot chunks have bands == ()!
        handle = dict(V_q=_put(mesh, Vq, P(None, "x", "y")), imaginary_nodes=6, knot_step_ev=1.5,
                      residue_reach_ev=25.0, knot_chunk=1, band_tile=0)
        res1 = cd.compute_sigma_c_cd_omega_grid(
            wfns, handle, meta, mesh, sym=sym, config=None, omega_grid_ry=omega_grid,
            efermi_ry=efermi, regularization_width_ry=0.02, print_fn=lambda *a: None, run_dir=None)
        n_pair_first = len(dyson_calls)
        # Total knot chunks for reach=25 eV / 1.5 eV + 2 = 19 chunks; live residues span <15 eV -> empty chunks skipped!
        assert n_pair_first < 15, f"expected empty real chunks to skip Dyson, ran {n_pair_first} pair calls"

        # Repeat call: verify bit-exact parity and cached kernel reuse.
        before_cache_sizes = (len(cd._CONTRACTION_KERNELS), len(cd._DYSON_KERNELS),
                              len(cd._QZ_FLAT_PROGRAMS), len(cd._TO_QPAR_PROGRAMS),
                              cd._cd_jit.cache_info().currsize)
        res2 = cd.compute_sigma_c_cd_omega_grid(
            wfns, handle, meta, mesh, sym=sym, config=None, omega_grid_ry=omega_grid,
            efermi_ry=efermi, regularization_width_ry=0.02, print_fn=lambda *a: None, run_dir=None)
        after_cache_sizes = (len(cd._CONTRACTION_KERNELS), len(cd._DYSON_KERNELS),
                             len(cd._QZ_FLAT_PROGRAMS), len(cd._TO_QPAR_PROGRAMS),
                             cd._cd_jit.cache_info().currsize)
        assert after_cache_sizes == before_cache_sizes, (
            f"repeat CD call added cached JITs: {before_cache_sizes} -> {after_cache_sizes}")
        np.testing.assert_allclose(_gather(res2.sigma_c_kij), _gather(res1.sigma_c_kij), rtol=0, atol=0)
    finally:
        cd.bank_chi0 = orig_bank
        cd.build_dyson_kernels = orig_dyson


def test_sector_sigma_named_jits_and_zero_jit_lambdas_in_owned_files():
    """sector_sigma named jits + donated _merge_components work on P=4; zero jit(lambda) in owned files."""
    from gw.mpa.sector_sigma import _merge_components, _placer, _set_q_rows, _zeros

    mesh = _mesh_2x2()
    z = _zeros(mesh, (4, 8, 8))()
    assert z.shape == (4, 8, 8)
    part = _put(mesh, np.ones((2, 8, 8), dtype=np.complex128), P(None, "x", "y"))
    upd = _set_q_rows(mesh)(z, part, jnp.int32(1))
    got_u = _gather(upd)
    np.testing.assert_array_equal(got_u[1:3], np.ones((2, 8, 8), dtype=np.complex128))
    np.testing.assert_array_equal(got_u[0], np.zeros((8, 8), dtype=np.complex128))

    # Donated _merge_components: (nq, m, nc, K) at P(None,'x',None,'y') -> (nq, m*nc, K) at P(None,'x','y')
    rng = np.random.default_rng(777)
    raw_h = rng.normal(size=(2, 4, 3, 6)) + 1j * rng.normal(size=(2, 4, 3, 6))
    raw_d = _put(mesh, raw_h, P(None, "x", None, "y"))
    merged = _merge_components(mesh, raw_h.shape)(raw_d)
    np.testing.assert_array_equal(_gather(merged), raw_h.reshape(2, 12, 6))

    placed = _placer(mesh, P(None, "x", None))(merged)
    np.testing.assert_array_equal(_gather(placed), raw_h.reshape(2, 12, 6))

    # AST guard: zero jax.jit(lambda ...) across all 8 Wave 3 W1 owned files.
    root = Path(__file__).resolve().parents[1]
    owned = [
        "services/symmetry_maps/src/symmetry_maps/qgrid_trs.py",
        "src/gw/qgrid_symmetry.py",
        "src/gw/cd/sigma.py",
        "src/gw/ladder_tangential.py",
        "src/gw/ladder_head_fit.py",
        "src/gw/lr_channels.py",
        "src/gw/screening_bse.py",
        "src/gw/mpa/sector_sigma.py",
    ]
    bad = []
    for rel in owned:
        tree = ast.parse((root / rel).read_text(), filename=rel)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "jit"
                    and node.args
                    and isinstance(node.args[0], ast.Lambda)):
                bad.append(f"{rel}:{node.lineno}")
    assert not bad, f"found anonymous jax.jit(lambda ...) sites: {bad}"


def test_project_little_group_microbenchmark():
    """Micro-benchmark upgraded local chunked vs legacy unroll=8 projector at realistic tile scale."""
    from jax import shard_map
    from symmetry_maps import project_little_group_operator
    from symmetry_maps.maps import _apply_unfold_phase_and_trs_local, _permute_isdf_operator_axes_local, certify_endpoint_locality

    mesh = _mesh_2x2()
    grid = (4, 4, 4)
    nsp = 12
    eye = np.eye(3, dtype=np.int32)
    rotations = np.stack([eye if i % 2 == 0 else -eye for i in range(2 * nsp)], axis=0)
    m = 512
    base = np.arange(m, dtype=np.int32)
    perms_local = np.stack([np.bitwise_xor(base, i % 16).astype(np.int32) for i in range(nsp)] * 2, axis=0)
    rng = np.random.default_rng(2026)
    wraps = rng.integers(-1, 2, size=(2 * nsp, m, 3), dtype=np.int32)
    wraps[0] = 0
    wraps[nsp:] = wraps[:nsp]
    qids = np.array([0, 2 * 16, 1 * 16, 5, 10, 17, 21, 34], dtype=np.int32)
    qfrac = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, dtype=np.float64)[None, :]
    active = np.arange(2 * nsp, dtype=np.int32)
    for arr in (qids, qfrac, rotations, perms_local, wraps, active):
        arr.flags.writeable = False

    plus = _put(mesh, rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m)),
                P(None, "x", "y"))
    partner = _put(mesh, rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m)),
                   P(None, "x", "y"))

    # Legacy baseline (unroll=8, in-loop FP64 exp, where(anti) tile copies).
    certs = {ax: certify_endpoint_locality(perms_local, mesh=mesh, mesh_axis=ax) for ax in ("x", "y")}
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    from symmetry_maps.qgrid_trs import _little_group_operations
    stabs = _little_group_operations(qids, kgrid=grid, sym_mats_k=rotations, active_symmetry_rows=active)
    steps = max(int(r.size) for r in stabs)
    ops_tab = np.zeros((steps, len(qids)), dtype=np.int32)
    val_tab = np.zeros((steps, len(qids)), dtype=np.float64)
    for p, r in enumerate(stabs):
        ops_tab[:r.size, p] = r
        val_tab[:r.size, p] = 1.0 / r.size

    def _legacy_local(p_in, t_in):
        x, y = jax.lax.axis_index("x"), jax.lax.axis_index("y")
        ml, nl = p_in.shape[1:]
        def step(idx, accs):
            rows = jnp.asarray(ops_tab)[idx]
            weight = jnp.asarray(val_tab)[idx]
            phase = jnp.exp(2j * jnp.pi * jnp.einsum("qi,qmi->qm", jnp.asarray(qfrac), jnp.asarray(wraps)[rows]))
            anti = rows >= nsp
            sp = jnp.asarray(perms_local)[rows]
            phx = jax.lax.dynamic_slice_in_dim(phase, x * ml, ml, axis=1)
            phy = jax.lax.dynamic_slice_in_dim(phase, y * nl, nl, axis=1)
            out = []
            for tr, acc in zip((False, True), accs):
                src = jnp.where(anti[:, None, None], p_in, t_in) if tr else jnp.where(anti[:, None, None], t_in, p_in)
                trf = _permute_isdf_operator_axes_local(
                    src, sp, sp, mesh_x=px, mesh_y=py,
                    left_local_source_map=jnp.asarray(certs["x"]["local_perm"])[rows],
                    right_local_source_map=jnp.asarray(certs["y"]["local_perm"])[rows])
                trf = _apply_unfold_phase_and_trs_local(trf, phx, phy, anti, pair_transpose=True, transposed=tr)
                out.append(acc + weight[:, None, None] * trf)
            return tuple(out)
        return jax.lax.fori_loop(0, steps, step, (jnp.zeros_like(p_in), jnp.zeros_like(p_in)),
                                 unroll=max(1, min(8, steps)))

    legacy_fn = jax.jit(shard_map(_legacy_local, mesh=mesh, in_specs=(P(None, "x", "y"),) * 2,
                                  out_specs=(P(None, "x", "y"),) * 2, check_vma=False))

    # Warmup both & verify exact parity.
    lw, lwt = legacy_fn(plus, partner)
    nw, nwt = project_little_group_operator(
        plus, transposed_partner=partner, q_full_idx=qids, q_irr_frac=qfrac,
        sym_mats_k=rotations, sym_perm=perms_local, L_table=wraps,
        active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp, mesh=mesh)
    jax.block_until_ready((lw, lwt, nw, nwt))
    np.testing.assert_allclose(_gather(nw), _gather(lw), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_gather(nwt), _gather(lwt), rtol=1e-12, atol=1e-12)

    n_iters = 20
    t0 = time.perf_counter()
    for _ in range(n_iters):
        lw, lwt = legacy_fn(plus, partner)
    jax.block_until_ready((lw, lwt))
    ms_legacy = 1e3 * (time.perf_counter() - t0) / n_iters

    t0 = time.perf_counter()
    for _ in range(n_iters):
        nw, nwt = project_little_group_operator(
            plus, transposed_partner=partner, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=rotations, sym_perm=perms_local, L_table=wraps,
            active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp, mesh=mesh)
    jax.block_until_ready((nw, nwt))
    ms_new = 1e3 * (time.perf_counter() - t0) / n_iters

    from symmetry_maps import qgrid_trs
    proj_fn = list(qgrid_trs._LITTLE_GROUP_FAST_CACHE.values())[-1][1]
    hlo_legacy = len(legacy_fn.lower(plus, partner).as_text().splitlines())
    hlo_new = len(proj_fn.lower(plus, partner).as_text().splitlines())

    if jax.process_index() == 0:
        print(f"\n[bench] project_little_group_operator(b={len(qids)}, m={m}, ops={2*nsp}): "
              f"legacy_unroll8={ms_legacy:.3f} ms ({hlo_legacy} HLO lines) vs "
              f"upgraded_chunked={ms_new:.3f} ms ({hlo_new} HLO lines) "
              f"({ms_legacy / ms_new:.2f}x speedup, {hlo_legacy / hlo_new:.2f}x smaller HLO)")
    assert np.isfinite(ms_new) and ms_new > 0
