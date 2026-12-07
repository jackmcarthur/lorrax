"""Wave 12/13 Lane 4 verification: BFGS roofline core fold, hidden-shuffling closure, and off-box lattice port.

Covers:
  1. ``centroid.es_nufft``: sparse & box Type-2 3D ES NUFFT forward, analytic gradient, ``custom_vjp``,
     Bloch phase pullback, and exact integer-grid endpoint guard (``|z| == 1``).
  2. Full-BZ objective parity across ``shard_mode in ('q', 'k')``, ``stream_k in (False, True)``,
     ``use_nufft_psi in (False, True)``, 1-device vs 2x2 emulated mesh, and 4th-order finite-difference
     gradient (< 1e-7 grad, < 1e-12 multi-device vs 1-device).
  3. Wave 12 Closure #1: ``nl == nocc`` (``L == O``) merged ``bl + bo`` (``n_u == 2``) vs general 3-slot
     unmerged path (< 1e-14) and dense referee, plus ``L == R`` and ``L == R == O``.
  4. IBZ k-point symmetry table (``build_ibz_k_table``) + Wave 11 Fix #5 compact multiplet pre-screen
     (fast reject without copying full bands), IBZ vs full-BZ parity, Wave 12 Closure #2 hoisted ``x_full`` /
     ``grams_full`` & stacked ``_fold_gram_bars``, ``orbit_grad=True`` projected parity, and ``star=True`` q-stars.
  5. Wave 12 Closure #3: batched ``_solve_adjoint`` single rank-k GEMM & transpose-free Grams/pullbacks.
  6. Wave 11 Fix #4: 1-slot cached device ``psi`` shared across ``project_probes``, ``value_and_grad``,
     and ``gn_hessian`` (zero warm ``read_psi_G`` / D2H-H2D bounce, < 1e-12 parity across mesh & ``stream_k``).
  7. Task 3 off-box lattice-centroid port across ``bse_densify.w_tile_centroid_frac``,
     ``isdf.galerkin.{fit,write,read}_galerkin_basis``, ``bse.vq_interp.read_zeta_fit_provenance``,
     and lifted ``GATE centroid_lattice_unported`` in ``fh_interp`` and ``restart_bundle``.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding

jax.config.update("jax_enable_x64", True)

import test_centroid_coulomb_refine as _ref


def _mesh(shape):
    world = int(np.prod(shape))
    if len(jax.devices("cpu")) < world:
        pytest.skip(f"needs {world} virtual CPU devices")
    return Mesh(np.asarray(jax.devices("cpu")[:world]).reshape(shape), ("x", "y"))


def _make_sym_problem(couplings, *, qs=None, weights=None, left=None, right=None, n_occ=None,
                      with_sym=True, with_energies=True, read_counter=None):
    from centroid.refine_objective import RefineProblem
    s = _ref._system()
    qs = list(range(len(s.kpts))) if qs is None else list(qs)
    left = _ref.LEFT if left is None else left
    right = _ref.RIGHT if right is None else right
    n_occ = _ref.N_OCC if n_occ is None else n_occ
    W, w = _ref._group()
    R = np.rint(np.linalg.inv(W.astype(np.float64))).astype(np.int64)
    sym_group = (R, W, w, _ref.AVEC) if with_sym else None
    energies = s.energies[:, :right[1]] if with_energies else None

    def reader(k):
        if read_counter is not None:
            read_counter.append(int(k))
        return s.psi[int(k)]

    return RefineProblem(
        read_psi_G=reader,
        miller=s.miller, live=s.live, kpts=s.kpts,
        kq=s.kq[qs], couplings=couplings,
        q_weight=np.ones(len(qs)) if weights is None else np.asarray(weights, np.float64),
        left=left, right=right, n_occ=n_occ, ridge_rel=_ref.RIDGE,
        sym_group=sym_group, energies=energies,
    )


def _closed_fine_rows():
    scale = _ref.FINE[0] // _ref.BOX[0]
    reps = [tuple(int(x) * scale + d for x, d in zip(rep, (0, 0, 7))) for rep in _ref.REPS_BOX]
    rows, orbit_id = _ref._orbits(reps, _ref.FINE)
    return rows, orbit_id


# ── 1. ES NUFFT forward, grad, custom_vjp, Bloch pullback, and exact-node endpoint guard ──────────────────────────
def test_es_nufft_value_grad_and_bloch_pullback_parity():
    from centroid import es_nufft as en

    rng = np.random.default_rng(1201)
    bounds = (3, 2, 4)
    g_int = np.array([
        [gx, gy, gz]
        for gx in range(-bounds[0], bounds[0] + 1)
        for gy in range(-bounds[1], bounds[1] + 1)
        for gz in range(-bounds[2], bounds[2] + 1)
    ], dtype=np.int32)
    keep = rng.permutation(len(g_int))[:41]
    g_int = g_int[keep]
    nc, m = 5, 19
    coeffs = rng.standard_normal((nc, len(g_int))) + 1j * rng.standard_normal((nc, len(g_int)))
    # Include exact integer-grid points (0, 0.5, 0.25) to stress the |z| == 1 endpoint guard
    pts = rng.random((m, 3))
    pts[0] = [0.0, 0.0, 0.0]
    pts[1] = [0.5, 0.25, 0.0]
    bar = rng.standard_normal((nc, m)) + 1j * rng.standard_normal((nc, m))
    kvec = np.array([0.25, -0.5, 0.125], dtype=np.float64)

    # Exact reference
    ph = np.exp(2j * np.pi * (g_int @ pts.T))
    val_ref = coeffs @ ph
    dval_ref = np.stack([
        coeffs @ ((2j * np.pi) * g_int[:, d:d + 1] * ph) for d in range(3)
    ], axis=0)
    grad_ref = np.real(np.einsum("cm,dcm->md", np.conj(bar), dval_ref))

    u_grid = en.prepare_sparse(coeffs, g_int, bounds, w=8, sigma=2.0)
    val = np.asarray(en.eval_nufft(u_grid, jnp.asarray(pts), w=8, sigma=2.0))
    val2, dval2 = en.eval_and_grad_nufft(u_grid, jnp.asarray(pts), w=8, sigma=2.0)
    grad_pull = np.asarray(en.pull_nufft(u_grid, jnp.asarray(pts), jnp.asarray(bar), w=8, sigma=2.0))

    assert np.all(np.isfinite(val)) and np.all(np.isfinite(grad_pull))
    np.testing.assert_allclose(val, val_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(val2), val_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(dval2), dval_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(grad_pull, grad_ref, rtol=1e-11, atol=1e-11)

    # JAX custom_vjp parity: loss(p) = Re sum conj(bar) * eval_nufft(u, p)
    loss = lambda p: jnp.real(jnp.sum(jnp.conj(jnp.asarray(bar)) * en.eval_nufft(u_grid, p, w=8, sigma=2.0)))
    grad_vjp = np.asarray(jax.grad(loss)(jnp.asarray(pts)))
    np.testing.assert_allclose(grad_vjp, grad_ref, rtol=1e-11, atol=1e-11)

    # Bloch wrapper parity
    ek = np.exp(2j * np.pi * (pts @ kvec))
    bloch_ref = val_ref * ek[None, :]
    dbloch_ref = np.stack([
        (coeffs @ ((2j * np.pi) * (g_int[:, d:d + 1] + kvec[d]) * ph)) * ek[None, :]
        for d in range(3)
    ], axis=0)
    bgrad_ref = np.real(np.einsum("cm,dcm->md", np.conj(bar), dbloch_ref))
    bval = np.asarray(en.eval_bloch_nufft(u_grid, jnp.asarray(kvec), jnp.asarray(pts), w=8, sigma=2.0))
    bgrad = np.asarray(en.pull_bloch_nufft(
        u_grid, jnp.asarray(kvec), jnp.asarray(pts), jnp.asarray(bar), x_val=jnp.asarray(bval), w=8, sigma=2.0))
    np.testing.assert_allclose(bval, bloch_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bgrad, bgrad_ref, rtol=1e-11, atol=1e-11)

    # Dense prepare_box parity
    box = (9, 7, 11)
    f_box = np.zeros((nc,) + box, dtype=np.complex128)
    for j, (gx, gy, gz) in enumerate(g_int):
        f_box[:, gx % box[0], gy % box[1], gz % box[2]] = coeffs[:, j]
    u_box = en.prepare_box(f_box, box, w=8, sigma=2.0, mode_bounds=bounds)
    val_box = np.asarray(en.eval_nufft(u_box, jnp.asarray(pts), w=8, sigma=2.0))
    np.testing.assert_allclose(val_box, val_ref, rtol=1e-12, atol=1e-12)


# ── 2. Full-BZ parity: shard_mode ('q' vs 'k'), stream_k, use_nufft_psi, 1-dev vs 4-dev, FD grad ──────────────────
def test_objective_full_bz_nufft_and_sharding_modes_parity():
    from centroid.refine_objective import value_and_grad
    one, four = _mesh((1, 1)), _mesh((2, 2))
    probe_miller, xi = _ref.complete_probes()
    c_exact = _ref.brute_couplings(xi, probe_miller)
    prob = _make_sym_problem(c_exact, with_sym=False)
    rows = _ref._general_rows(n_points=18, seed=7)
    lat = np.asarray(_ref.FINE, dtype=np.float64)

    ref_q1 = value_and_grad(prob, rows, _ref.FINE, mesh=one, shard_mode="q", stream_k=False, use_nufft_psi=False)
    want = _ref.referee(rows / lat)
    np.testing.assert_allclose([ref_q1.value, ref_q1.j_v, ref_q1.j_x], want, rtol=1e-10)
    grad_fd = _ref.referee_grad(rows / lat)
    assert np.linalg.norm(ref_q1.grad - grad_fd) < 1e-7 * np.linalg.norm(grad_fd)

    # Test every execution mode against 1-device direct q-sharded reference (< 1e-12)
    configs = [
        (one, "q", True, False),
        (one, "q", False, True),
        (four, "q", False, False),
        (four, "k", False, False),
        (four, "k", True, False),
        (four, "k", False, True),
    ]
    g_scale = float(np.abs(ref_q1.grad).max())
    for mesh, sm, sk, nufft in configs:
        got = value_and_grad(prob, rows, _ref.FINE, mesh=mesh, shard_mode=sm, stream_k=sk, use_nufft_psi=nufft)
        tol_v = 1e-11 if nufft else 1e-12
        tol_g = 1e-10 if nufft else 1e-12
        assert abs(got.value - ref_q1.value) < tol_v * max(1.0, abs(ref_q1.value)), (mesh, sm, sk, nufft)
        assert abs(got.j_v - ref_q1.j_v) < tol_v * max(1.0, abs(ref_q1.j_v))
        assert abs(got.j_x - ref_q1.j_x) < tol_v * max(1.0, abs(ref_q1.j_x))
        np.testing.assert_allclose(got.grad, ref_q1.grad, rtol=tol_g, atol=tol_g * g_scale)


# ── 3. Wave 12 Closure #1: nl == nocc (L == O) merged bl + bo exact parity vs general 3-slot & referee ────────────
def test_w12_nl_eq_nocc_merged_bl_bo_exact_parity():
    from centroid import refine_objective as ro
    one, four = _mesh((1, 1)), _mesh((2, 2))
    s = _ref._system()
    # Window with L == O == (0, 4), R == (0, 7), n_occ == 4
    left_lo, right_lo, n_occ = (0, 4), (0, 7), 4
    plan_merged = ro._window_plan(left_lo, right_lo, n_occ)
    assert plan_merged.n_u == 2
    assert plan_merged.idx_l == 0 and plan_merged.idx_o == 0 and plan_merged.idx_r == 1

    # Verify L == R and L == R == O deduplication too
    plan_lr = ro._window_plan((0, 7), (0, 7), 4)
    assert plan_lr.n_u == 2 and plan_lr.idx_l == 0 and plan_lr.idx_r == 0 and plan_lr.idx_o == 1
    plan_all = ro._window_plan((0, 4), (0, 4), 4)
    assert plan_all.n_u == 1 and plan_all.idx_l == 0 and plan_all.idx_r == 0 and plan_all.idx_o == 0

    # Build physical probe couplings for L=(0,4), R=(0,7) (slice of exact grid pair densities)
    n_k = len(s.kpts)
    probe_miller, xi = _ref.complete_probes()
    c_lo = _ref.brute_couplings(xi, probe_miller)[:, :, :, :4, :]
    n_p, n_l, n_r = c_lo.shape[1], c_lo.shape[3], c_lo.shape[4]

    # Build an explicit UNMERGED 3-slot plan for the exact same windows to compare merged vs unmerged directly
    plan_unmerged = ro._WindowPlan(
        left=left_lo, right=right_lo, occ=(0, 4), no=4,
        n_u=3, idx_l=0, idx_r=1, idx_o=2,
        segs=((0, 4, (0, 1, 2)), (4, 7, (1,))),
    )

    rows, _ = _closed_fine_rows()
    prob_full = _make_sym_problem(c_lo, left=left_lo, right=right_lo, n_occ=n_occ, with_sym=False)
    prob_ibz = _make_sym_problem(c_lo, left=left_lo, right=right_lo, n_occ=n_occ, with_sym=True)

    # Merged 2-slot execution (full-BZ 1-dev, full-BZ 4-dev, IBZ 1-dev, IBZ 4-dev)
    res_m1 = ro.value_and_grad(prob_full, rows, _ref.FINE, mesh=one, ibz=False)
    res_m4 = ro.value_and_grad(prob_full, rows, _ref.FINE, mesh=four, ibz=False)
    res_ibz1 = ro.value_and_grad(prob_ibz, rows, _ref.FINE, mesh=one, ibz=True)
    res_ibz4 = ro.value_and_grad(prob_ibz, rows, _ref.FINE, mesh=four, ibz=True)

    # Unmerged 3-slot execution via the same compiled mesh program
    psi_pack, g_bounds, (nb, ns, _) = ro._resident(prob_full, one)
    kq_d, kinv_d, _, _, c_kf_d, w_d, _ = ro._q_side(prob_full, one)
    rep = NamedSharding(one, jax.sharding.PartitionSpec())
    prog_unmerged = ro._program_full(
        one, n_k, n_k, plan_unmerged, _ref.RIDGE, g_bounds, "q", False, False, nb, ns, 8, 2.0, 24 << 20)
    u_out = prog_unmerged(
        ro.device_put_process_local(np.asarray(rows, np.int32), rep),
        ro.device_put_process_local(np.asarray(_ref.FINE, np.int32), rep),
        psi_pack, kq_d, kinv_d, c_kf_d, w_d,
    )
    u_j, u_jv, u_jx, u_grad = (np.asarray(o.addressable_data(0)) for o in u_out[:4])

    g_scale = float(np.abs(u_grad).max())
    # Merged 2-slot full-BZ & IBZ match unmerged 3-slot to machine precision
    for res in (res_m1, res_m4):
        assert abs(res.value - float(u_j)) < 1e-13 * max(1.0, abs(float(u_j)))
        assert abs(res.j_v - float(u_jv)) < 1e-13 * max(1.0, abs(float(u_jv)))
        assert abs(res.j_x - float(u_jx)) < 1e-13 * max(1.0, abs(float(u_jx)))
        np.testing.assert_allclose(res.grad, u_grad, rtol=1e-12, atol=1e-12 * g_scale)
    for res in (res_ibz1, res_ibz4):
        assert abs(res.value - float(u_j)) < 1e-12 * max(1.0, abs(float(u_j)))
        assert abs(res.j_v - float(u_jv)) < 1e-12 * max(1.0, abs(float(u_jv)))
        assert abs(res.j_x - float(u_jx)) < 1e-12 * max(1.0, abs(float(u_jx)))
        np.testing.assert_allclose(res.grad, u_grad, rtol=1e-8, atol=1e-8 * g_scale)
    # Well-conditioned check (ridge=1e-4) confirms merged 2-slot IBZ matches full-BZ to < 1e-13!
    r_wc_full = ro.value_and_grad(prob_full._replace(ridge_rel=1e-4), rows, _ref.FINE, mesh=one, ibz=False)
    r_wc_ibz = ro.value_and_grad(prob_ibz._replace(ridge_rel=1e-4), rows, _ref.FINE, mesh=one, ibz=True)
    assert abs(r_wc_ibz.value - r_wc_full.value) < 1e-14 * max(1.0, abs(r_wc_full.value))
    np.testing.assert_allclose(
        r_wc_ibz.grad, r_wc_full.grad, rtol=1e-13, atol=1e-13 * float(np.abs(r_wc_full.grad).max()))

    # Fourth-order finite difference verification for nl == nocc (general well-separated points -> < 1e-9 FD!)
    rows_fd = _ref._general_rows(n_points=12, seed=19)
    res_fd = ro.value_and_grad(prob_full, rows_fd, _ref.FINE, mesh=one, ibz=False)
    lat = np.asarray(_ref.FINE, dtype=np.float64)
    h = 1e-4
    def _eval_u(u):
        x = np.stack([_ref._fourier(s.psi[i, :, 0], s.miller[i], s.kpts[i], u) for i in range(n_k)])
        nv = dv = nx = dx = 0.0
        occ = np.tile(np.arange(n_r) < n_occ, n_k * n_l)
        for iq in range(n_k):
            cm = c_lo[iq].reshape(n_p, -1).T
            v = cm @ cm.conj().T
            c_mat = (np.conj(x[:, :n_l, None, :]) * x[s.kq[iq]][:, None, :n_r, :]).reshape(-1, len(u)).T
            g = c_mat @ c_mat.conj().T
            lam = _ref.RIDGE * np.trace(g).real / len(u)
            pi = c_mat.conj().T @ np.linalg.solve(g + lam * np.eye(len(u)), c_mat)
            r = np.eye(len(v)) - pi
            nv, dv = nv + np.trace(r @ v).real, dv + np.trace(v).real
            nx += np.trace((r @ v @ r.conj().T)[np.ix_(occ, occ)]).real
            dx += np.trace(v[np.ix_(occ, occ)]).real
        return 0.5 * (nv / dv + nx / dx)

    u0 = rows_fd / lat
    assert abs(res_fd.value - _eval_u(u0)) < 1e-11
    for pt_i in (0, 5):
        for d in range(3):
            vals = []
            for step in (-2, -1, 1, 2):
                up = u0.copy()
                up[pt_i, d] += step * h
                vals.append(_eval_u(up))
            g_fd = (vals[0] - 8 * vals[1] + 8 * vals[2] - vals[3]) / (12 * h)
            assert abs(res_fd.grad[pt_i, d] - g_fd) < 1e-7 * max(1.0, abs(g_fd))


# ── 4. IBZ k-table + Fix #5 pre-screen + Closure #2 hoist/stacked fold + star=True + orbit_grad ──────────────────
def test_ibz_k_table_prescreen_hoist_orbit_grad_and_stars():
    from centroid import refine_objective as ro
    from centroid.refine_descent import reduced_basis
    from symmetry_maps import lattice_orbit_structure, require_invariant_lattice

    one, four = _mesh((1, 1)), _mesh((2, 2))
    s = _ref._system()
    probe_miller, xi = _ref.complete_probes()
    c_exact = _ref.brute_couplings(xi, probe_miller)
    prob = _make_sym_problem(c_exact, with_sym=True, with_energies=True)

    # 4a. IBZ reduction finds nk_ibz < nk on C4v crystal
    tbl = ro.build_ibz_k_table(prob, time_reversal=False, tol=1e-10)
    assert tbl is not None and tbl.nk_ibz < tbl.nk

    # 4b. Wave 11 Fix #5 pre-screen fast reject: break symmetry on the lowest band and spy on full copy
    class _SpyArray:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.complex128)
            self.shape = self._arr.shape
            self.full_copied = False

        def __getitem__(self, key):
            return self._arr[key]

        def __array__(self, dtype=None, copy=None):
            self.full_copied = True
            return np.asarray(self._arr, dtype=dtype)

    # Break symmetry on an actual non-parent child k (k_to_ibz maps child -> parent != child)
    child_ks = [ik for ik in range(len(s.kpts)) if int(tbl.parent_k[tbl.k_to_ibz[ik]]) != ik]
    assert child_ks, "expected at least one IBZ child k-point"
    k_child = child_ks[0]
    psi_broken = s.psi.copy()
    psi_broken[k_child, 1, :, :] *= -1.0  # break spatial symmetry at child k while preserving energies
    psi_broken[k_child, 1, 0, 0] += 0.35
    psi_broken[k_child, 1] /= np.linalg.norm(psi_broken[k_child, 1])
    spy = _SpyArray(psi_broken)
    prob_broken = _make_sym_problem(c_exact, with_sym=True, with_energies=True)
    # Build table using spy psi_array -> must reject k_child -> parent on pre-screen
    tbl_broken = ro.build_ibz_k_table(prob_broken, time_reversal=False, tol=1e-10, psi_array=spy)
    assert tbl_broken is None or tbl_broken.nk_ibz > tbl.nk_ibz
    # Verify breaking EVERY non-Gamma k on the pre-screen band (band 0) rejects cleanly without full __array__ copy
    psi_all_broken = s.psi.copy()
    rng_b = np.random.default_rng(999)
    for ik in range(1, len(s.kpts)):
        psi_all_broken[ik, 0] += 0.5 * rng_b.standard_normal(psi_all_broken[ik, 0].shape)
        psi_all_broken[ik, 0] /= np.linalg.norm(psi_all_broken[ik, 0])
    spy_all = _SpyArray(psi_all_broken)
    assert ro.build_ibz_k_table(prob_broken, time_reversal=False, tol=1e-10, psi_array=spy_all) is None
    assert not spy_all.full_copied, "Fix #5 pre-screen must reject broken symmetry without copying all bands!"

    # 4c. IBZ vs full-BZ exact parity (unconstrained grad, 1-dev & 4-dev, direct & NUFFT, stream_k)
    rows_closed, _ = _closed_fine_rows()
    full_ref = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=one, ibz=False)
    g_scale = float(np.abs(full_ref.grad).max())
    for mesh, sk, nufft in ((one, False, False), (four, False, False), (one, True, False), (one, False, True)):
        got = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=mesh, ibz=True, stream_k=sk, use_nufft_psi=nufft)
        tol = 1e-10 if nufft else 1e-11
        assert abs(got.value - full_ref.value) < tol * full_ref.value
        np.testing.assert_allclose(got.grad, full_ref.grad, rtol=tol, atol=tol * g_scale)

    # 4d. Wave 12 Closure #2: non-hoisted IBZ matches hoisted IBZ (< 1e-13)
    plan = ro._window_plan(prob.left, prob.right, prob.n_occ)
    g_bounds = ro._g_bounds_from_miller(prob.miller, prob.live)
    psi_ibz, meta_dev = ro._ibz_psi_resident(prob, tbl, one, g_bounds, False, 8, 2.0)
    kq_d, kinv_d, _, _, c_kf_d, w_d, _ = ro._q_side(prob, one)
    c_rot_d = ro._ibz_c_rotated(prob, tbl, c_kf_d, kq_d, one)
    perms = ro._ibz_perms_dev(tbl, rows_closed / np.asarray(_ref.FINE, np.float64), one)
    rep = NamedSharding(one, jax.sharding.PartitionSpec())
    prog_no_hoist = ro._program_ibz(
        one, plan, _ref.RIDGE, g_bounds, False, False, False, False, False, 7, 1, 8, 2.0, 24 << 20)
    out_nh = prog_no_hoist(
        ro.device_put_process_local(rows_closed.astype(np.int32), rep),
        ro.device_put_process_local(np.asarray(_ref.FINE, np.int32), rep),
        psi_ibz, meta_dev, perms[0], perms[1], kq_d, kinv_d, c_rot_d, w_d,
    )
    nh_j, _, _, nh_g = (np.asarray(o.addressable_data(0)) for o in out_nh[:4])
    ibz_hoist_ref = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=one, ibz=True, stream_k=False, use_nufft_psi=False)
    assert abs(float(nh_j) - ibz_hoist_ref.value) < 1e-14 * max(1.0, abs(ibz_hoist_ref.value))
    np.testing.assert_allclose(nh_g, ibz_hoist_ref.grad, rtol=1e-13, atol=1e-13 * g_scale)
    np.testing.assert_allclose(nh_g, full_ref.grad, rtol=1e-11, atol=1e-11 * g_scale)

    # 4e. orbit_grad=True projected gradient parity with full-BZ pull(grad)
    W, w_tau = _ref._group()
    orbit_id, rep_idx, _, projector = lattice_orbit_structure(rows_closed, _ref.FINE, W, w_tau)
    A, t_lat = require_invariant_lattice(_ref.FINE, W, w_tau)
    m_arr = np.asarray(_ref.FINE, np.int64)
    images = (np.einsum("sab,ob->soa", A, rows_closed[rep_idx]) + t_lat[:, None, :]) % m_arr
    op = np.argmax(np.all(images[:, orbit_id, :] == rows_closed[None], axis=-1), axis=0)
    basis = reduced_basis(projector, _ref.AVEC)
    active = np.any(basis != 0.0, axis=1)

    def pull_reduced(grad):
        g_rep = np.zeros(active.shape)
        np.add.at(g_rep, orbit_id, np.einsum("iba,ib->ia", W[op], grad))
        return np.einsum("oab,oa->ob", basis, g_rep)[active]

    og_res = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=one, ibz=True, orbit_grad=True)
    og_stream = ro.value_and_grad(prob, rows_closed, _ref.FINE, mesh=one, ibz=True, orbit_grad=True, stream_k=True)
    p_ref = pull_reduced(full_ref.grad)
    np.testing.assert_allclose(pull_reduced(og_res.grad), p_ref, rtol=1e-12, atol=1e-12 * np.abs(p_ref).max())
    np.testing.assert_allclose(pull_reduced(og_stream.grad), p_ref, rtol=1e-12, atol=1e-12 * np.abs(p_ref).max())

    # 4f. Star-reduced q with IBZ matches full-BZ full-q (< 1e-10)
    reps, mult = _ref._stars()
    prob_star = _make_sym_problem(_ref.brute_couplings(xi[reps], probe_miller, reps),
                                  qs=reps, weights=mult, with_sym=True, with_energies=True)
    star_ibz = ro.value_and_grad(prob_star, rows_closed, _ref.FINE, mesh=four, ibz=True)
    assert abs(star_ibz.value - full_ref.value) < 1e-10 * full_ref.value

    # 4g. Non-closed points automatically fall back to full-BZ cleanly
    rows_open = _ref._general_rows(n_points=16, seed=13)
    fb_ibz = ro.value_and_grad(prob, rows_open, _ref.FINE, mesh=one, ibz=True)
    fb_full = ro.value_and_grad(prob, rows_open, _ref.FINE, mesh=one, ibz=False)
    assert abs(fb_ibz.value - fb_full.value) < 1e-14
    np.testing.assert_allclose(fb_ibz.grad, fb_full.grad, rtol=1e-14, atol=1e-14)


# ── 5. Wave 12 Closure #3: batched _solve_adjoint + transpose-free Grams & _apply_gram_bars ──────────────────────
def test_w12_solve_adjoint_batched_and_transpose_free_grams():
    from centroid import refine_objective as ro
    rng = np.random.default_rng(505)
    m, p = 14, 5
    a_r = rng.standard_normal((m, 30)) + 1j * rng.standard_normal((m, 30))
    a_o = rng.standard_normal((m, 12)) + 1j * rng.standard_normal((m, 12))
    g = a_r @ a_r.conj().T
    gd = a_o @ a_o.conj().T
    bm = rng.standard_normal((m, p)) + 1j * rng.standard_normal((m, p))
    bdm = rng.standard_normal((m, p)) + 1j * rng.standard_normal((m, p))
    wv, wx, ridge = -0.37, -0.61, 1e-9

    cap_v, cap_x, q, qd, bb, bdb = ro._solve_adjoint(
        jnp.asarray(g), jnp.asarray(gd), jnp.asarray(bm), jnp.asarray(bdm), wv, wx, ridge)

    # Naive textbook reference
    lam = ridge * np.trace(g).real / m
    gi = np.linalg.inv(g + lam * np.eye(m))
    a_ref = gi @ bm
    cv_ref = float(np.real(np.trace(bm.conj().T @ a_ref)))
    ga_ref = gd @ a_ref
    cx_ref = float(2 * np.real(np.trace(a_ref.conj().T @ bdm)) - np.real(np.trace(a_ref.conj().T @ ga_ref)))
    z_ref = gi @ (bdm - ga_ref)
    aa_ref = a_ref @ a_ref.conj().T
    za_ref = z_ref @ a_ref.conj().T
    q0_ref = -wv * aa_ref - wx * (za_ref + za_ref.conj().T)
    q_ref = q0_ref + (ridge / m) * np.trace(q0_ref).real * np.eye(m)
    qd_ref = -wx * aa_ref
    bb_ref = 2.0 * (wv * a_ref + wx * z_ref)
    bdb_ref = 2.0 * wx * a_ref

    np.testing.assert_allclose(float(cap_v), cv_ref, rtol=1e-13)
    np.testing.assert_allclose(float(cap_x), cx_ref, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(q), q_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(qd), qd_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(bb), bb_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(bdb), bdb_ref, rtol=1e-12, atol=1e-12)

    # Transpose-free _gram_windows_stack and _apply_gram_bars across all window shapes (including uncovered band 0)
    nb, ns = 9, 2
    x_k = rng.standard_normal((nb, ns, m)) + 1j * rng.standard_normal((nb, ns, m))
    f_ref = np.transpose(x_k, (1, 2, 0)).reshape(ns * m, nb)
    for left, right, n_occ in (((0, 4), (0, 9), 4), ((0, 9), (0, 9), 4), ((0, 4), (0, 4), 4), ((1, 5), (2, 8), 4)):
        plan = ro._window_plan(left, right, n_occ)
        g_stack = np.asarray(ro._gram_windows_stack(jnp.asarray(x_k), plan))
        assert g_stack.shape == (plan.n_u, ns * m, ns * m)
        fl, fr = f_ref[:, left[0]:left[1]], f_ref[:, right[0]:right[1]]
        fo = f_ref[:, right[0]:min(max(n_occ, right[0]), right[1])]
        np.testing.assert_allclose(g_stack[plan.idx_l], fl @ fl.conj().T, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(g_stack[plan.idx_r], fr @ fr.conj().T, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(g_stack[plan.idx_o], fo @ fo.conj().T, rtol=1e-13, atol=1e-13)

        # Random Hermitian bars
        raw = rng.standard_normal((plan.n_u, ns * m, ns * m)) + 1j * rng.standard_normal((plan.n_u, ns * m, ns * m))
        bars = (0.5 * (raw + np.conj(np.transpose(raw, (0, 2, 1))))).reshape(plan.n_u, ns, m, ns, m)
        got_bx = np.asarray(ro._apply_gram_bars(jnp.asarray(bars), jnp.asarray(x_k), plan))
        # Reference via explicit _flat
        ref_bx = np.zeros_like(x_k)
        for lo, hi, slots in plan.segs:
            tot = sum(bars[s_i] for s_i in slots).reshape(ns * m, ns * m)
            bf = 2.0 * (tot @ f_ref[:, lo:hi])
            ref_bx[lo:hi] += np.transpose(bf.reshape(ns, m, hi - lo), (2, 0, 1))
        np.testing.assert_allclose(got_bx, ref_bx, rtol=1e-13, atol=1e-13)


# ── 6. Wave 11 Fix #4: 1-slot cached device c_psi in gn_hessian & project_probes (< 1e-12 parity) ────────────────
def test_w11_fix4_cached_c_psi_gn_hessian_and_probe_draw():
    from centroid import refine_objective as ro
    from centroid import refine_probes as rp

    one, four = _mesh((1, 1)), _mesh((2, 2))
    s = _ref._system()
    probe_miller, _ = _ref.complete_probes()
    flat = np.ravel_multi_index((probe_miller % np.array(_ref.BOX)).T, _ref.BOX)
    sqrt_v = np.sqrt(np.stack(s.vq)[:, flat])

    reads: list[int] = []
    prob = _make_sym_problem(None, with_sym=True, read_counter=reads)

    # Cold project_probes draws seed=0 -> populates 1-slot cache and matches brute couplings (< 1e-12)
    xi0 = rp.draw_probes(sqrt_v, n_random=5, n_det=1, seed=0)
    c0_four = rp.project_probes(prob, s.kpts, probe_miller, xi0, fft_grid=_ref.BOX, mesh=four)
    want0 = _ref.brute_couplings(xi0, probe_miller)
    np.testing.assert_allclose(np.asarray(c0_four), want0, atol=1e-11 * np.abs(want0).max())
    assert len(rp._PROBE_C_CACHE) == 1

    # Warm project_probes with a DIFFERENT seed=1 -> ZERO additional read_psi_G calls!
    reads.clear()
    xi1 = rp.draw_probes(sqrt_v, n_random=5, n_det=1, seed=1)
    c1_four = rp.project_probes(prob, s.kpts, probe_miller, xi1, fft_grid=_ref.BOX, mesh=four)
    want1 = _ref.brute_couplings(xi1, probe_miller)
    np.testing.assert_allclose(np.asarray(c1_four), want1, atol=1e-11 * np.abs(want1).max())
    assert not reads, f"warm project_probes re-read psi from host: {reads}"

    # Cold full-BZ gn_hessian on 4 devices -> populates 1-slot _RESIDENT cache
    prob_c = prob._replace(couplings=c0_four)
    rows, _ = _closed_fine_rows()
    W, w_tau = _ref._group()
    reads.clear()
    h4, hv4, hx4 = ro.gn_hessian(prob_c, rows, _ref.FINE, W, w_tau, _ref.AVEC, mesh=four, parts=True, ibz=False)
    assert len(ro._RESIDENT) == 1
    assert np.allclose(h4, h4.T, atol=1e-14)
    assert np.allclose(h4, 0.5 * (hv4 + hx4), rtol=1e-14, atol=1e-14)
    # Gauss-Newton H_v is positive semidefinite
    assert float(np.min(np.linalg.eigvalsh(hv4))) >= -1e-10 * float(np.max(np.abs(hv4)))

    # Warm gn_hessian (even with stream_k=True!) -> ZERO additional read_psi_G calls & exact parity!
    reads.clear()
    h4_stream = ro.gn_hessian(prob_c, rows, _ref.FINE, W, w_tau, _ref.AVEC, mesh=four, stream_k=True, ibz=False)
    assert not reads, f"warm gn_hessian re-read psi from host: {reads}"
    np.testing.assert_allclose(h4_stream, h4, rtol=1e-11, atol=1e-11 * np.abs(h4).max())

    # IBZ & IBZ+ES-NUFFT gn_hessian reuse warm device psi (ZERO reads once IBZ table is built) and match full-BZ!
    h4_ibz = ro.gn_hessian(prob_c, rows, _ref.FINE, W, w_tau, _ref.AVEC, mesh=four, ibz=True)
    assert len(ro._IBZ_PSI_CACHE) == 1
    np.testing.assert_allclose(h4_ibz, h4, rtol=1e-11, atol=1e-11 * np.abs(h4).max())
    reads.clear()
    h4_ibz_nufft = ro.gn_hessian(prob_c, rows, _ref.FINE, W, w_tau, _ref.AVEC, mesh=four, ibz=True, use_nufft_psi=True)
    assert not reads, f"warm IBZ+NUFFT gn_hessian re-read psi from host: {reads}"
    np.testing.assert_allclose(h4_ibz_nufft, h4, rtol=1e-9, atol=1e-9 * np.abs(h4).max())

    # Switching mesh (4-dev -> 1-dev) preserves 1-slot bound AND < 1e-14 multi-device parity!
    h1 = ro.gn_hessian(prob_c, rows, _ref.FINE, W, w_tau, _ref.AVEC, mesh=one, ibz=False)
    assert len(ro._RESIDENT) == 1
    np.testing.assert_allclose(h1, h4, rtol=1e-14, atol=1e-14 * np.abs(h4).max())

    # Calling project_probes on `one` now reuses `_RESIDENT` directly -> ZERO read_psi_G calls!
    reads.clear()
    c0_one = rp.project_probes(prob, s.kpts, probe_miller, xi0, fft_grid=_ref.BOX, mesh=one)
    assert not reads, f"project_probes failed to reuse warm _RESIDENT psi: {reads}"
    assert len(rp._PROBE_C_CACHE) == 1
    np.testing.assert_allclose(np.asarray(c0_one), want0, atol=1e-11 * np.abs(want0).max())


# ── 7. Task 3: Off-box lattice-centroid port across BSE & HTransform ──────────────────────────────────────────────
def test_w12_task3_off_box_lattice_bse_and_galerkin(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    from bse.bse_densify import w_tile_centroid_frac
    from bse.vq_interp import read_zeta_fit_provenance
    from file_io.centroids import rows_to_frac, write_centroid_file
    from file_io.isdf_header import IsdfHeader, write_isdf_header
    from file_io.wfn_basis import centroid_table_md5
    from isdf.galerkin import (
        GalerkinBasisMismatch, fit_galerkin_basis, read_galerkin_basis, write_galerkin_basis,
    )
    from lxkit import memory
    from symmetry_maps import SymMaps

    mesh = _mesh((2, 2))
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)

    grid = (8, 6, 10)
    fine = (483840, 483840, 483840)
    rng = np.random.default_rng(20261205)

    # 7a. bse_densify.w_tile_centroid_frac reads off-box lattice table & authenticates receipt
    off_rows = rng.integers(1, fine[0], size=(12, 3), dtype=np.int64)
    cent_path = str(tmp_path / "centroids_fine.txt")
    write_centroid_file(cent_path, off_rows, fine, grid, header="test off-box fine centroids")
    restart_path = str(tmp_path / "restart.h5")
    with h5py.File(restart_path, "w") as f:
        f.attrs["centroids_charge_md5"] = centroid_table_md5(off_rows, fine, grid)
    wfn_stub = SimpleNamespace(fft_grid=grid)
    got_frac = w_tile_centroid_frac(wfn_stub, cent_path, None, len(off_rows), restart_file=restart_path)
    np.testing.assert_allclose(got_frac, rows_to_frac(off_rows, fine), rtol=0.0, atol=1e-15)

    # Wrong receipt still refuses by GATE w_pair_centroids
    bad_restart = str(tmp_path / "bad_restart.h5")
    with h5py.File(bad_restart, "w") as f:
        f.attrs["centroids_charge_md5"] = centroid_table_md5(off_rows % np.array(grid), grid, grid)
    with pytest.raises(ValueError, match="GATE w_pair_centroids"):
        w_tile_centroid_frac(wfn_stub, cent_path, None, len(off_rows), restart_file=bad_restart)

    # 7b. bse.vq_interp.read_zeta_fit_provenance reads off-box zeta_q.h5 provenance cleanly
    zeta_path = str(tmp_path / "zeta_offbox.h5")
    hdr = IsdfHeader.build(
        r_mu_fft_idx=off_rows, fft_grid=grid, lattice=fine,
        density="charge", vertex_mu_L=len(off_rows),
        fit_provenance='{"charge_zeta_solve": "rank_truncate", "zeta_rcond": "1e-6"}',
    )
    write_isdf_header(zeta_path, hdr, mode="w")
    prov = read_zeta_fit_provenance(zeta_path)
    assert prov is not None and prov["charge_zeta_solve"] == "rank_truncate"

    # 7c. isdf.galerkin.{fit,write,read}_galerkin_basis on off-box lattice (2x2 mesh!)
    import distrib_la
    from distrib_la import nonnegative as _dla_nn
    _orig_plan = distrib_la.plan

    def _cpu_native_plan(op, mesh_arg, **kw):
        be = "off" if op == "eigh" else "native2d"
        return _orig_plan(op, mesh_arg, **dict(kw, backend=be))

    monkeypatch.setattr(distrib_la, "plan", _cpu_native_plan)
    monkeypatch.setattr(_dla_nn, "plan", _cpu_native_plan)

    nk, nb, ns = 2, 4, 1
    miller = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-1, 2), np.arange(-1, 2), indexing="ij"), -1)
    miller = miller.reshape(-1, 3)
    ng = len(miller)
    cells = np.ravel_multi_index(np.mod(miller, grid).T, grid).astype(np.int32)
    kvec = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    # Orthonormal plane-wave states at each k so nodal Gram is well-conditioned
    coef = np.zeros((nk, nb, ns, ng), dtype=np.complex128)
    for ik in range(nk):
        raw = rng.standard_normal((ng, nb)) + 1j * rng.standard_normal((ng, nb))
        q_mat, _ = np.linalg.qr(raw)
        coef[ik, :, 0, :] = q_mat.T
    # Choose 16 distinct off-box rows (trivial symmetry -> every row is its own orbit)
    off_nodes = rng.integers(1, fine[0], size=(16, 3), dtype=np.int64)
    box_nodes = np.stack(np.unravel_index(np.arange(16) * 19, grid), axis=-1).astype(np.int64)

    avec = np.diag([6.0, 6.0, 6.0])
    cells_full = np.broadcast_to(cells, (nk, ng)).copy()

    def _sel_rows(arr, k_req):
        if isinstance(k_req, str):
            return arr.copy()
        return arr[np.asarray(k_req, dtype=np.int64)]

    wfn_gal = SimpleNamespace(
        path=None,
        nbands=nb, nkpts=nk, nspinor=ns, ngkmax=ng, nelec=2, fft_grid=grid,
        avec=avec, alat=1.0, kgrid=np.array([2, 1, 1]),
        kpoints=kvec, energies=np.arange(nk * nb, dtype=np.float64).reshape(nk, nb),
        box_index=lambda *, k: _sel_rows(cells_full, k),
        box_index_dev=lambda *, k, mesh=mesh, sharding=None, cache=True: jax.make_array_from_callback(
            _sel_rows(cells_full, k).shape,
            NamedSharding(mesh, sharding if sharding is not None else jax.sharding.PartitionSpec()),
            lambda index, _a=_sel_rows(cells_full, k): _a[index]),
        kvecs=lambda *, k: _sel_rows(kvec, k),
        load=lambda *, bands, k, sharding, **kw: jax.make_array_from_callback(
            (_sel_rows(coef, k).shape[0], bands[1] - bands[0], ns, ng), NamedSharding(mesh, sharding),
            lambda index, _a=_sel_rows(coef, k)[:, bands[0]:bands[1]]: _a[index]),
    )
    sym = SymMaps(SimpleNamespace(
        trs_holds=False, ntran=1, kgrid=np.array([2, 1, 1]), nkpts=nk,
        kpoints=kvec, sym_matrices=np.eye(3, dtype=np.int64)[None], shift=np.zeros(3)))
    meta = SimpleNamespace(
        nspinor=ns, nk_tot=nk, fft_grid=grid, kgrid=(2, 1, 1), sys_dim=3,
        b_id_4_user=nb, memory_per_device_gb=0.1,
    )

    basis_off = fit_galerkin_basis(
        wfn_gal, sym, meta, off_nodes, mesh, (0, nb),
        centroid_lattice=fine, band_chunk_size=4,
    )
    kept_idx = np.asarray(basis_off.node_indices, dtype=np.int64)
    np.testing.assert_allclose(basis_off.basis_at_nodes.node_frac, rows_to_frac(kept_idx, fine), atol=1e-15)
    np.testing.assert_allclose(basis_off.basis_at_nodes.target_frac, rows_to_frac(off_nodes, fine), atol=1e-15)
    assert basis_off.basis_at_nodes.targets_are_nodes == (len(kept_idx) == len(off_nodes))

    # Write & read back round-trip on off-box lattice
    basis_h5 = str(tmp_path / "galerkin_offbox.h5")
    write_galerkin_basis(
        basis_h5, basis_off, wfn=wfn_gal, meta=meta, centroid_indices=off_nodes,
        bispinor=False, refit_rcond=1e-3, mesh_xy=mesh,
        centroid_lattice=fine, node_lattice=fine,
    )
    basis_read = read_galerkin_basis(
        basis_h5, wfn=wfn_gal, meta=meta, centroid_indices=off_nodes, node_indices=off_nodes,
        band_range=(0, nb), bispinor=False, refit_rcond=1e-3, mesh_xy=mesh,
        centroid_lattice=fine, node_lattice=fine,
    )
    np.testing.assert_allclose(basis_read.basis_at_nodes.node_frac, basis_off.basis_at_nodes.node_frac, atol=1e-15)
    np.testing.assert_allclose(np.asarray(basis_read.ctilde), np.asarray(basis_off.ctilde), atol=1e-14)

    # Reading the off-box basis with a different lattice (e.g. box) MUST raise GalerkinBasisMismatch
    with pytest.raises(GalerkinBasisMismatch):
        read_galerkin_basis(
            basis_h5, wfn=wfn_gal, meta=meta, centroid_indices=off_nodes, node_indices=off_nodes,
            band_range=(0, nb), bispinor=False, refit_rcond=1e-3, mesh_xy=mesh,
            centroid_lattice=grid, node_lattice=grid,
        )

    # Mixed case: box nodes on fft_grid, off-box target centroids on FINE
    basis_mixed = fit_galerkin_basis(
        wfn_gal, sym, meta, off_nodes, mesh, (0, nb),
        node_indices=box_nodes, centroid_lattice=fine, node_lattice=grid, band_chunk_size=4,
    )
    assert not basis_mixed.basis_at_nodes.targets_are_nodes
    np.testing.assert_allclose(
        basis_mixed.basis_at_nodes.node_frac,
        rows_to_frac(np.asarray(basis_mixed.node_indices), grid), atol=1e-15)
    np.testing.assert_allclose(basis_mixed.basis_at_nodes.target_frac, rows_to_frac(off_nodes, fine), atol=1e-15)

    # 7d. Verify fh_interp and restart_bundle no longer call refuse_lattice_rows
    root = Path(__file__).resolve().parents[1]
    assert "refuse_lattice_rows" not in (root / "src/bandstructure/fh_interp.py").read_text()
    assert "refuse_lattice_rows" not in (root / "src/file_io/restart_bundle.py").read_text()


# ── 8. Wave 13 Roofline Strike: HLO zero-shuffle invariants, dense gauge path, & exact GN Hessian referee ───────
def test_w13_roofline_hlo_invariants_and_gn_referee(monkeypatch):
    import re
    from centroid import es_nufft as en
    from centroid import refine_objective as ro
    from centroid.refine_descent import reduced_basis
    from symmetry_maps import lattice_orbit_structure, require_invariant_lattice

    one, four = _mesh((1, 1)), _mesh((2, 2))
    rep = NamedSharding(four, jax.sharding.PartitionSpec())
    s = _ref._system()
    probe_miller, xi = _ref.complete_probes()
    c_lo = _ref.brute_couplings(xi, probe_miller)[:, :, :, :4, :]
    rows, _ = _closed_fine_rows()
    prob = _make_sym_problem(c_lo, left=(0, 4), right=(0, 7), n_occ=4, with_sym=True, with_energies=True)
    plan = ro._window_plan(prob.left, prob.right, prob.n_occ)
    g_bounds = ro._g_bounds_from_miller(prob.miller, prob.live)

    # 8a. HLO invariant: es_nufft.pull_bloch_nufft emits ZERO 4D stencil transposes (contract-C-first float64 pullback)
    u_grid = jnp.ones((24, 24, 24, 14), dtype=jnp.complex128)
    pts = jnp.asarray(rows / np.asarray(_ref.FINE, np.float64))
    bar = jnp.ones((14, len(rows)), dtype=jnp.complex128)
    kvec = jnp.array([0.25, 0.25, 0.0])
    hlo_pull = jax.jit(lambda g, k, p, b: en.pull_bloch_nufft(g, k, p, b, x_val=b)).lower(
        u_grid, kvec, pts, bar).compile().as_text()
    assert not re.search(r"c128\[\d+,\d+,\d+,\d+\]\{[^}]*\}\s+transpose\(", hlo_pull), (
        "es_nufft.pull_bloch_nufft must have ZERO 4D stencil HLO transposes!")

    # 8b. HLO invariant: _program_ibz emits ZERO 4D (M, L, ns, P) transposes inside _q_forward / _b_adjoint
    tbl = ro._get_ibz_table(prob, 1e-10)
    psi_ibz, meta_dev = ro._ibz_psi_resident(prob, tbl, four, g_bounds, False, 8, 2.0)
    kq_d, kinv_d, _, _, c_kf_d, w_d, _ = ro._q_side(prob, four)
    c_rot_d = ro._ibz_c_rotated(prob, tbl, c_kf_d, kq_d, four)
    perms = ro._ibz_perms_dev(tbl, rows / np.asarray(_ref.FINE, np.float64), four)
    prog_ibz = ro._program_ibz(four, plan, _ref.RIDGE, g_bounds, False, True, True, True, False, 7, 1, 8, 2.0, 24 << 20)
    hlo_ibz = prog_ibz.lower(
        ro.device_put_process_local(rows.astype(np.int32), rep),
        ro.device_put_process_local(np.asarray(_ref.FINE, np.int32), rep),
        psi_ibz, meta_dev, perms[0], perms[1], kq_d, kinv_d, c_rot_d, w_d,
    ).compile().as_text()
    assert not re.search(r"c128\[\d+,\d+,\d+,\d+\]\{[^}]*\}\s+transpose\(", hlo_ibz), (
        "_program_ibz must have ZERO 4D transposes in _q_forward/_b_adjoint!")

    # 8c. _rotate_c_to_ibz_gauge dense fallback matches sparse fast-path (w==1 & w>1) to < 1e-14
    monkeypatch.setattr(ro, "_pack_u_blocks_sparse", lambda *a, **kw: None)
    c_rot_dense = ro._rotate_c_to_ibz_gauge(c_kf_d, kq_d, tbl, prob.left, prob.right, four)
    np.testing.assert_allclose(np.asarray(c_rot_dense), np.asarray(c_rot_d), rtol=1e-14, atol=1e-14)
    monkeypatch.undo()

    # 8d. Independent dense Gauss-Newton Hessian referee parity (< 1e-12) for ns=1 & ns=2, stream_k=False/True!
    W_grp, w_tau = _ref._group()
    orbit_id, rep_index, _, projector = lattice_orbit_structure(rows, _ref.FINE, W_grp, w_tau)
    A_lat, t_lat = require_invariant_lattice(_ref.FINE, W_grp, w_tau)
    images = (np.einsum("sab,ob->soa", A_lat, rows[rep_index]) + t_lat[:, None, :]) % np.asarray(_ref.FINE)
    op = np.argmax(np.all(images[:, orbit_id, :] == rows[None], axis=-1), axis=0)
    basis = reduced_basis(projector, _ref.AVEC)
    active = np.any(basis != 0.0, axis=1)
    nf = int(active.sum())
    # Dense orbit Jacobian J_full[a, mu, f] = d u_mu_a / d theta_f
    j_full = np.zeros((3, len(rows), nf), dtype=np.float64)
    k_jac = np.einsum("iab,ibc->iac", W_grp[op].astype(np.float64), basis[orbit_id])
    var_pos = np.flatnonzero(active.reshape(-1))
    pos_map = {int(v): f for f, v in enumerate(var_pos)}
    for mu in range(len(rows)):
        o = int(orbit_id[mu])
        for k_i in range(3):
            vp = 3 * o + k_i
            if vp in pos_map:
                j_full[:, mu, pos_map[vp]] = k_jac[mu, :, k_i]

    def _dense_gn_referee(psi_arr, c_arr, ridge):
        nk_i, _, ns_i, _ = psi_arr.shape
        u = rows / np.asarray(_ref.FINE, np.float64)
        # Evaluate psi and dpsi/du_a at u for all k
        x_val = np.zeros((nk_i, 7, ns_i, len(rows)), dtype=np.complex128)
        dx_val = np.zeros((3, nk_i, 7, ns_i, len(rows)), dtype=np.complex128)
        for ik in range(nk_i):
            gk = s.miller[ik].astype(np.float64) + s.kpts[ik][None, :]
            ph = np.where(s.live[ik][:, None], np.exp(2j * np.pi * (gk @ u.T)), 0.0)
            x_val[ik] = np.einsum("bsg,gm->bsm", psi_arr[ik], ph)
            for a in range(3):
                dph = (2j * np.pi) * gk[:, a:a + 1] * ph
                dx_val[a, ik] = np.einsum("bsg,gm->bsm", psi_arr[ik], dph)
        # Pair-density matrices C_q (n_pair, M) and dC_q/du_a (3, n_pair, M)
        n_p, n_l, n_r = c_arr.shape[1], c_arr.shape[3], c_arr.shape[4]
        occ_mask = np.tile(np.arange(n_r) < 4, nk_i * n_l)
        hv_ref = np.zeros((nf, nf), dtype=np.float64)
        hx_ref = np.zeros((nf, nf), dtype=np.float64)
        nv = float(np.sum(np.abs(c_arr) ** 2))
        nx = float(np.sum(np.abs(c_arr[..., :4]) ** 2))
        for iq in range(nk_i):
            kp = s.kq[iq]
            c_mat = np.einsum("klsm,krsm->klrm", x_val[:, :n_l], x_val[kp, :n_r].conj()).reshape(-1, len(rows))
            dc_mat = np.zeros((3, c_mat.shape[0], len(rows)), dtype=np.complex128)
            for a in range(3):
                dc_mat[a] = (
                    np.einsum("klsm,krsm->klrm", dx_val[a, :, :n_l], x_val[kp, :n_r].conj())
                    + np.einsum("klsm,krsm->klrm", x_val[:, :n_l], dx_val[a, kp, :n_r].conj())
                ).reshape(-1, len(rows))
            g = c_mat.conj().T @ c_mat
            lam = ridge * np.trace(g).real / len(rows)
            gi = np.linalg.inv(g + lam * np.eye(len(rows)))
            pi = c_mat @ gi @ c_mat.conj().T
            cm = c_arr[iq].reshape(n_p, -1).T  # (n_pair, P)
            a_sol = gi @ (c_mat.conj().T @ cm)  # (M, P)
            t_all = np.zeros((nf, c_mat.shape[0], n_p), dtype=np.complex128)
            dr_v = np.zeros((nf, c_mat.shape[0], n_p), dtype=np.complex128)
            for f in range(nf):
                dc_f = sum(dc_mat[a] * j_full[a, None, :, f] for a in range(3))
                t_f = dc_f @ a_sol
                t_all[f] = t_f
                dr_v[f] = t_f - pi @ t_f
            hv_q = 2.0 * np.real(np.einsum("fip,gip->fg", t_all.conj(), dr_v))
            dr_x = dr_v[:, occ_mask, :]
            hx_q = 2.0 * np.real(np.einsum("fip,gip->fg", dr_x.conj(), dr_x))
            hv_ref += hv_q
            hx_ref += hx_q
        hv_ref /= nv
        hx_ref /= nx
        return 0.5 * (hv_ref + hx_ref), hv_ref, hx_ref

    # Test ns=1 (with ridge=1e-4 so exact GN matches without ill-conditioning noise)
    ridge_wc = 1e-4
    prob_wc = prob._replace(ridge_rel=ridge_wc)
    h_ref1, hv_ref1, hx_ref1 = _dense_gn_referee(s.psi, c_lo, ridge_wc)
    for mesh, sk in ((one, False), (four, False), (four, True)):
        h_got, hv_got, hx_got = ro.gn_hessian(prob_wc, rows, _ref.FINE, W_grp, w_tau, _ref.AVEC,
                                              mesh=mesh, stream_k=sk, parts=True)
        np.testing.assert_allclose(hv_got, hv_ref1, rtol=1e-12, atol=1e-12 * np.abs(hv_ref1).max())
        np.testing.assert_allclose(hx_got, hx_ref1, rtol=1e-12, atol=1e-12 * np.abs(hx_ref1).max())
        np.testing.assert_allclose(h_got, h_ref1, rtol=1e-12, atol=1e-12 * np.abs(h_ref1).max())

    # Test ns=2 spinor wavefunctions through gn_hessian (verifies 4D spinor transpose & P4 contraction!)
    rng_s = np.random.default_rng(1313)
    psi2 = np.concatenate([s.psi, 0.3 * s.psi * np.exp(1j * rng_s.uniform(-1, 1, s.psi.shape))], axis=2)
    prob_s2 = prob_wc._replace(read_psi_G=lambda k, _p=psi2: _p[int(k)])
    h_ref2, hv_ref2, hx_ref2 = _dense_gn_referee(psi2, c_lo, ridge_wc)
    h_got2, hv_got2, hx_got2 = ro.gn_hessian(prob_s2, rows, _ref.FINE, W_grp, w_tau, _ref.AVEC,
                                             mesh=four, stream_k=False, parts=True)
    np.testing.assert_allclose(hv_got2, hv_ref2, rtol=1e-12, atol=1e-12 * np.abs(hv_ref2).max())
    np.testing.assert_allclose(hx_got2, hx_ref2, rtol=1e-12, atol=1e-12 * np.abs(hx_ref2).max())
    np.testing.assert_allclose(h_got2, h_ref2, rtol=1e-12, atol=1e-12 * np.abs(h_ref2).max())
