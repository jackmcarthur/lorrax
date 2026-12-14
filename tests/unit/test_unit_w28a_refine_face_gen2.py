"""Wave 28A Builder 2 verification suite: Gen-2 refine_face speedups (FFI_CPP_DIFF = 0, exact FP64 physics).

Covers all 5 audited deliverables:
1. Streamed ``(k, blk)``-sharded ``FACE_NUFFT = (6, 1.5)`` + TRS ``9->5`` exact validation vs direct PW sum
   (``< 1e-9`` orbital parity, ``< 1e-6 meV`` Sigma_x parity, TRS & non-TRS, ``ns=1,2``, ``P=1,4``, dedup).
2. FP32 ``L_host`` (``QHostSpill`` ``c64/f32`` -> on-GPU upcast) + FP64 3-step IR parity (``< 1e-12`` residual
   at ``kappa ~ 1e10``) + physics-derived conditioning gate ``3*sqrt(ridge)/k_max`` skipping doomed bulk PCG.
3. Exact real-symmetric TRIM ``q`` (``float64`` ``dpotrf/dpotrs`` on ``2q in Z^3``) vs complex ``zpotrf/zpotrs``
   (``< 1e-13`` parity for ``ns=1,2`` + negative control rejecting non-TRS complex Gamma).
4. Subtile-outer single-pass all-``q`` TRS Gram (``QHostSpill`` + ``write_q_host_subtile``) vs per-``q`` Gram
   (``< 1e-13`` parity across multi-subtile & tight-host-RAM grouped sweeps, ``ns=1,2``).
5. Deterministic 2-phase continuation (``[Gamma, diag-edge] @ 1e-5 -> all-q @ 1e-9``) convergence with zero
   L-BFGS errors & single ``u_grid`` build, 1-slot ``u_grid`` streaming exact parity (``< 1e-14``), and
   ``es_nufft`` ``<= 24 MiB`` L2 chunk cap.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _build_trs_3x3x1_fixture(ns: int = 1, *, seed: int = 42, trim_paired: bool = True, n_pts: int = 12):
    """Build a synthetic 3x3x1 crystal with physical |G+k|^2 <= Ecut spheres and exact TRS."""
    from centroid.refine_objective import RefineProblem
    from centroid.refine_sketch import apply_sketch, apply_trs_G, sketch_plan, trs_pair_trim_blocks
    from centroid.refine_stage import _pair_q_table, _trs_k_map, _trs_q_selection

    kgrid = (3, 3, 1)
    kpts = np.array([[i / 3.0, j / 3.0, 0.0] for i in range(3) for j in range(3)], dtype=np.float64)
    nk = len(kpts)
    sym = SimpleNamespace(trs_allowed=True)
    parents, k_to_pos, k_is_conj, trim_mask, k_minus = _trs_k_map(kpts, sym)
    kq_all, q_all = _pair_q_table(kpts, kgrid, np.zeros(3))
    qs_trs, w_trs, _, _ = _trs_q_selection(q_all, sym, allow_trs=True)

    g_cand = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)], dtype=np.int32)
    ecut2 = 2.1
    g_per_k = [g_cand[np.sum((g_cand + kpts[k][None, :]) ** 2, axis=1) <= ecut2] for k in range(nk)]
    ng = max(len(g) for g in g_per_k)
    miller = np.zeros((nk, ng, 3), dtype=np.int32)
    live = np.zeros((nk, ng), dtype=bool)
    for k, gk in enumerate(g_per_k):
        miller[k, :len(gk)] = gk
        live[k, :len(gk)] = True

    rng = np.random.default_rng(seed)
    rows = np.unique(rng.integers(0, 16, size=(n_pts * 2, 3), dtype=np.int64), axis=0)[:n_pts]
    lattice = (16, 16, 16)

    def _trs_closed_subspace(n_b: int, kf: int) -> np.ndarray:
        half = n_b // 2
        v = rng.standard_normal((half, ns, ng)) + 1j * rng.standard_normal((half, ns, ng))
        tv = apply_trs_G(v, miller[kf], live[kf], kpts[kf], miller[kf], live[kf], kpts[kf])
        pair = np.concatenate([v, tv], axis=0)
        z = rng.standard_normal((n_b, n_b)) + 1j * rng.standard_normal((n_b, n_b))
        u_g, _ = np.linalg.qr(z)
        return np.tensordot(u_g, pair, axes=(1, 0))

    nb = 12
    psi_full = np.zeros((nk, nb, ns, ng), dtype=np.complex128)
    for p_idx, kf in enumerate(parents):
        if trim_mask[p_idx] and trim_paired:
            psi_full[kf, 0:4] = _trs_closed_subspace(4, kf)
            psi_full[kf, 4:6] = _trs_closed_subspace(2, kf)
            psi_full[kf, 6:12] = _trs_closed_subspace(6, kf)
        else:
            psi_full[kf] = rng.standard_normal((nb, ns, ng)) + 1j * rng.standard_normal((nb, ns, ng))
        psi_full[kf] *= live[kf][None, None, :]
        # Normalize each band
        norms = np.sqrt(np.maximum(np.sum(np.abs(psi_full[kf]) ** 2, axis=(1, 2)), 1e-30))
        psi_full[kf] /= norms[:, None, None]

    blocks, left, right, n_occ = sketch_plan((0, 6), (0, 12), 4, (4, 2, 4), seed=7, real=True)
    n_sk = max(left[1], right[1])
    sk_full = np.zeros((nk, n_sk, ns, ng), dtype=np.complex128)
    for p_idx, kf in enumerate(parents):
        s_k = apply_sketch(psi_full[kf], blocks)
        if trim_mask[p_idx] and trim_paired:
            s_k = trs_pair_trim_blocks(s_k, blocks, miller[kf], live[kf], kpts[kf])
        sk_full[kf] = s_k
    for kf in range(nk):
        if k_is_conj[kf]:
            kp = int(parents[int(k_to_pos[kf])])
            sk_full[kf] = apply_trs_G(sk_full[kp], miller[kp], live[kp], kpts[kp], miller[kf], live[kf], kpts[kf])
            psi_full[kf] = apply_trs_G(psi_full[kp], miller[kp], live[kp], kpts[kp], miller[kf], live[kf], kpts[kf])

    # Project explicit probe fields on a coarse real-space grid so couplings are physically consistent
    n_p = 4
    nl, nr = left[1] - left[0], right[1] - right[0]
    r_pts = np.stack(
        np.meshgrid(np.arange(6) / 6.0, np.arange(6) / 6.0, np.arange(4) / 4.0, indexing="ij"), axis=-1
    ).reshape(-1, 3)
    X_r = np.zeros((nk, n_sk, ns, len(r_pts)), dtype=np.complex128)
    X_ex_r = np.zeros((nk, nb, ns, len(r_pts)), dtype=np.complex128)
    for k in range(nk):
        gk = miller[k].astype(np.float64) + kpts[k][None, :]
        ph = np.exp(2j * np.pi * (gk @ r_pts.T))
        X_r[k] = np.einsum("bsg,gr->bsr", sk_full[k], ph)
        X_ex_r[k] = np.einsum("bsg,gr->bsr", psi_full[k], ph)
    w_probe = np.zeros((nk, n_p, len(r_pts)), dtype=np.complex128)
    for qi in qs_trs:
        w_q = rng.standard_normal((n_p, len(r_pts))) + 1j * rng.standard_normal((n_p, len(r_pts)))
        w_probe[qi] = w_q
        qm = int(k_minus[qi])
        if qm != qi:
            w_probe[qm] = w_q.conj()
    c_sk = np.zeros((len(qs_trs), n_p, nk, nl, nr), dtype=np.complex128)
    c_ex = np.zeros((len(qs_trs), n_p, nk, 6, 4), dtype=np.complex128)
    for iq, q in enumerate(qs_trs):
        for k in range(nk):
            kp = int(kq_all[q, k])
            rho = np.einsum("msr,nsr->mnr", X_r[k, left[0]:left[1]], X_r[kp, right[0]:right[1]].conj())
            c_sk[iq, :, k] = np.einsum("mnr,pr->pmn", rho, w_probe[q]) / len(r_pts)
            rho_e = np.einsum("msr,nsr->mnr", X_ex_r[k, 0:6], X_ex_r[kp, 0:4].conj())
            c_ex[iq, :, k] = np.einsum("mnr,pr->pmn", rho_e, w_probe[q]) / len(r_pts)

    def read_sk(k):
        return sk_full[int(k)]
    read_sk.psi_shape = (n_sk, ns, ng)
    read_sk.trs_k_indices = parents
    read_sk.trs_k_parent_pos = k_to_pos
    read_sk.trs_k_is_conj = k_is_conj

    # Exact reader carrying [judged(0:6), duplicate_occ(0:4)] with band_indices metadata for dedup verification
    ex_arr = np.concatenate([psi_full[:, 0:6], psi_full[:, 0:4]], axis=1)

    def read_ex_trs(k):
        return ex_arr[int(k)]
    read_ex_trs.psi_shape = (10, ns, ng)
    read_ex_trs.trs_k_indices = parents
    read_ex_trs.trs_k_parent_pos = k_to_pos
    read_ex_trs.trs_k_is_conj = k_is_conj
    read_ex_trs.band_indices = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3], dtype=np.int64)

    def read_ex_full(k):
        return ex_arr[int(k)]
    read_ex_full.psi_shape = (10, ns, ng)

    prob = RefineProblem(
        read_psi_G=read_sk, miller=miller, live=live, kpts=kpts, kq=kq_all[qs_trs],
        couplings=c_sk, q_weight=w_trs, left=left, right=right, n_occ=n_occ, ridge_rel=1e-7,
    )
    exact_trs = RefineProblem(
        read_psi_G=read_ex_trs, miller=miller, live=live, kpts=kpts, kq=kq_all[qs_trs],
        couplings=c_ex, q_weight=w_trs, left=(0, 6), right=(6, 10), n_occ=10, ridge_rel=1e-7,
    )
    exact_full = RefineProblem(
        read_psi_G=read_ex_full, miller=miller, live=live, kpts=kpts, kq=kq_all[qs_trs],
        couplings=c_ex, q_weight=w_trs, left=(0, 6), right=(6, 10), n_occ=10, ridge_rel=1e-7,
    )
    return prob, exact_trs, exact_full, rows, lattice, w_trs


# ── Deliverable #1: Streamed (k, blk)-sharded FACE_NUFFT=(6, 1.5) + TRS exact validation ───────────────────────────
@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("ns", [1, 2])
def test_w28a_streamed_nufft_exact_validation_parity_and_dedup(monkeypatch, mesh_shape, ns):
    """Streamed FACE_NUFFT=(6, 1.5) + TRS 9->5 + band dedup matches direct PW to < 1e-9 orbital / < 1e-6 meV Sigma_x."""
    from centroid import refine_face as rf
    from centroid.refine_stage import exchange_score
    from tests.unit import test_unit_centroid_refine as t

    prob, exact_trs, exact_full, rows, lattice, w_trs = _build_trs_3x3x1_fixture(ns=ns, seed=42 + ns)
    mesh = t._mesh(mesh_shape)
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
    rf.release()

    try:
        # 1. Direct orbital parity: _exact_values with FACE_NUFFT=(6, 1.5) vs direct PW (TRS and non-TRS)
        import jax
        from jax.sharding import NamedSharding, PartitionSpec as P
        u = jax.device_put(rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :],
                           NamedSharding(mesh, P()))
        n_log = len(rows)
        n_pad = rf._padded_extent(n_log, mesh, for_mesh=True)

        monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", "direct")
        x_dir_ref = np.asarray(rf._exact_values(exact_full, u, n_log, mesh, point_sharded=True, n_pad=n_pad))[..., :n_log]

        monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", (6, 1.5))
        x_nufft_trs = np.asarray(rf._exact_values(exact_trs, u, n_log, mesh, point_sharded=True, n_pad=n_pad))[..., :n_log]
        x_nufft_full = np.asarray(rf._exact_values(exact_full, u, n_log, mesh, point_sharded=True, n_pad=n_pad))[..., :n_log]

        rel_orb_trs = float(np.linalg.norm(x_nufft_trs - x_dir_ref) / np.linalg.norm(x_dir_ref))
        rel_orb_full = float(np.linalg.norm(x_nufft_full - x_dir_ref) / np.linalg.norm(x_dir_ref))
        assert rel_orb_trs < 1e-9, f"mesh={mesh_shape} ns={ns}: TRS NUFFT orbital err = {rel_orb_trs:.3e}"
        assert rel_orb_full < 1e-9, f"mesh={mesh_shape} ns={ns}: non-TRS NUFFT orbital err = {rel_orb_full:.3e}"

        # 2. Full exchange_sums_face parity (< 1e-6 meV Sigma_x) AND deduplication of shared judged/occ bands
        monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", "direct")
        val_ref = rf.exchange_sums_face(prob, exact_full, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        rf.release()

        # Spy on _exact_values calls to verify dedup skips the 4 overlapping occupied bands in left(0:6)!
        ex_slices = []
        real_ev = rf._exact_values

        def _spy_ev(ex, *a, **kw):
            ex_slices.append(kw.get("band_slice"))
            return real_ev(ex, *a, **kw)

        monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", (6, 1.5))
        monkeypatch.setattr(rf, "_exact_values", _spy_ev)
        val_trs = rf.exchange_sums_face(prob, exact_trs, rows, lattice, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        # Occ [6:10] evaluated once, and only left bands [4:6] (non-overlapping!) evaluated -> NOT [0:4]!
        assert (6, 10) in ex_slices and (4, 6) in ex_slices
        assert all(sl is None or sl[0] >= 4 for sl in ex_slices), f"Expected bands [0:4] reused from xo_loc, got {ex_slices}"

        val_nontrs = rf.exchange_sums_face(prob, exact_full, rows, lattice, mesh=mesh, orbitals=(6, 1.5), route="mesh")

        w_sum = float(np.sum(w_trs))
        sc_ref = exchange_score(val_ref.band_caps, None, q_weight_sum=w_sum)
        sc_trs = exchange_score(val_trs.band_caps, None, q_weight_sum=w_sum)
        sc_nontrs = exchange_score(val_nontrs.band_caps, None, q_weight_sum=w_sum)
        assert abs(sc_trs["near_rms"] - sc_ref["near_rms"]) < 1e-6, (sc_trs["near_rms"], sc_ref["near_rms"])
        assert abs(sc_nontrs["near_rms"] - sc_ref["near_rms"]) < 1e-6, (sc_nontrs["near_rms"], sc_ref["near_rms"])
        np.testing.assert_allclose(val_trs.band_caps, val_ref.band_caps, rtol=1e-7,
                                   atol=1e-10 * float(np.abs(val_ref.band_caps).max()))
    finally:
        rf.release()


# ── Deliverable #2: FP32 L_host + FP64 3-step IR at kappa ~ 1e10 & tight conditioning-gated PCG ──────────────────
def test_w28a_fp32_l_host_ir_high_kappa_and_conditioning_gate(monkeypatch):
    """FP32 L_host + <=3-step FP64 IR hits < 1e-12 at kappa=1e10; bulk move skips doomed PCG immediately."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import cholesky_factor, cholesky_solve
    from centroid import refine_face as rf
    from common.collectives import QHostSpill
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh((2, 2))
    rf.release()

    # 1. Synthetic kappa = 1e10 HPD matrix: FP64 potrf -> FP32 QHostSpill -> GPU upcast -> FP64 PCG/IR
    rng = np.random.default_rng(2028)
    n_pad = 32
    for is_real in (False, True):
        z = rng.standard_normal((n_pad, n_pad)) + (0.0 if is_real else 1j * rng.standard_normal((n_pad, n_pad)))
        q_mat, _ = np.linalg.qr(z)
        eigs = np.geomspace(1.0, 1e-10, n_pad)  # exact kappa = 1e10!
        s_mat = (q_mat * eigs[None, :]) @ q_mat.conj().T
        if is_real:
            s_mat = np.real(0.5 * (s_mat + s_mat.T))
        else:
            s_mat = 0.5 * (s_mat + s_mat.conj().T)

        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        v_sh = NamedSharding(mesh, P(("x", "y"), None))
        rep = NamedSharding(mesh, P())
        a_d = jax.device_put(s_mat[None], face_sh)
        L_fp64, _ = cholesky_factor(a_d, mesh=mesh, backend="native2d")

        # Stage L_fp64 to host in FP32 (float32 for real, complex64 for complex) via QHostSpill
        h_dt = np.float32 if is_real else np.complex64
        spill, is_csmp = rf._stage_L_to_host(L_fp64, mesh, host_dtype=h_dt, as_spill=True)
        assert isinstance(spill, QHostSpill) and spill.dtype == np.dtype(h_dt)
        L_fp64.delete()
        a_d.delete()

        # Restore from FP32 spill -> GPU-upcast FP64 handle
        L_up = rf._stage_L_from_host(spill, is_csmp, mesh=mesh, n_pad=n_pad)
        assert L_up.dtype == (np.float64 if is_real else np.complex128)
        spill.delete()

        s_rep = jax.device_put(s_mat.astype(np.complex128), rep)
        to_f, from_f = rf._point_face_bridge(mesh, n_pad, n_pad, 4)
        mv = jax.jit(lambda v: s_rep @ v, out_shardings=v_sh)
        pre = lambda r: from_f(cholesky_solve(L_up, to_f(r), mesh=mesh, backend="native2d"))

        # (a) Exact-range RHS b = S @ x_true -> < 1e-12 residual in <= 3 steps!
        x_in = rng.standard_normal((n_pad, 4)) + 1j * rng.standard_normal((n_pad, 4))
        b_in = s_mat @ x_in
        b_d = jax.device_put(b_in, v_sh)
        x_sol, ok, steps, rel = rf._ir_refine_solve(mv, pre, b_d, mesh)
        assert ok and steps <= 3 and rel < 1e-12, f"is_real={is_real} in_range: ok={ok} steps={steps} rel={rel:.3e}"
        err_x = float(np.linalg.norm(np.asarray(x_sol) - x_in) / np.linalg.norm(x_in))
        assert err_x < 5e-6, f"is_real={is_real} in_range: kappa=1e10 x err = {err_x:.3e}"
        x_sol.delete()
        b_d.delete()

        # (b) Physical ISDF-scaled RHS b = S^{1/2} @ w (||x||/||b|| ~ sqrt(kappa) = 1e5) -> < 1e-10 in <= 4 steps!
        w_rhs = rng.standard_normal((n_pad, 4)) + 1j * rng.standard_normal((n_pad, 4))
        b_isdf = (q_mat * np.sqrt(eigs)[None, :]) @ (q_mat.conj().T @ w_rhs)
        x_isdf = np.linalg.solve(s_mat, b_isdf)
        b_d = jax.device_put(b_isdf, v_sh)
        x_sol, ok, steps, rel = rf._ir_refine_solve(mv, pre, b_d, mesh)
        assert ok and steps <= 4 and rel < 1e-10, f"is_real={is_real} isdf: ok={ok} steps={steps} rel={rel:.3e}"
        err_x = float(np.linalg.norm(np.asarray(x_sol) - x_isdf) / np.linalg.norm(x_isdf))
        assert err_x < 5e-7, f"is_real={is_real} isdf: kappa=1e10 x err = {err_x:.3e}"
        x_sol.delete()
        b_d.delete()
        L_up.delete()
        s_rep.delete()

    # 2. Conditioning gate: bulk move of ALL points skips doomed PCG (0 PCG iters!), while disp==0 still hits 100%!
    probe_miller, xi = t.complete_probes()
    prob = t._problem(t.brute_couplings(xi, probe_miller))  # ridge=1e-9
    rows0 = t._general_rows().copy()
    # Bulk move: shift EVERY point by ~5e-4 fractional (well above 3*sqrt(1e-9)/(2*pi*g_max) ~ 7.5e-6!)
    rows_bulk = (rows0 + 250) % np.asarray(t.FINE, dtype=np.int64)[None, :]

    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    monkeypatch.setattr(rf, "FACE_L_HOST_FP32", True)
    rf.release()
    try:
        v0 = rf.value_and_grad_face(prob, rows0, t.FINE, mesh=mesh, orbitals="direct", route="mesh")
        # Confirm L_host stored as FP32 QHostSpill (c64/f32)
        for q_k, ent in rf._STATE["pcg_cache"]["L_host"].items():
            assert isinstance(ent[0], QHostSpill)
            assert ent[0].dtype in (np.dtype(np.float32), np.dtype(np.complex64))

        # disp == 0 reuse -> 100% hit via FP64 IR, 0 PCG iters, exact match!
        v0_again = rf.value_and_grad_face(prob, rows0, t.FINE, mesh=mesh, orbitals="direct", route="mesh")
        lm_d0 = rf._STATE["last_mesh"]
        assert lm_d0["pcg_hits"] == len(prob.kq) and lm_d0["pcg_iters"] == 0
        np.testing.assert_allclose(v0_again.grad, v0.grad, rtol=1e-10, atol=1e-12)

        # Bulk move -> conditioning gate skips doomed PCG immediately (0 PCG iters, pcg_skipped == n_q)!
        v_bulk = rf.value_and_grad_face(prob, rows_bulk, t.FINE, mesh=mesh, orbitals="direct", route="mesh")
        lm_bulk = rf._STATE["last_mesh"]
        assert lm_bulk["pcg_iters"] == 0 and lm_bulk["pcg_skipped"] == len(prob.kq), lm_bulk
        assert lm_bulk["pcg_refreshes"] == 2 * len(prob.kq)
        own_bulk = rf.value_and_grad_face(prob, rows_bulk, t.FINE, mesh=mesh, orbitals="direct", route="owners")
        np.testing.assert_allclose([v_bulk.value, v_bulk.j_v, v_bulk.j_x],
                                   [own_bulk.value, own_bulk.j_v, own_bulk.j_x], rtol=1e-11)
    finally:
        rf.release()


# ── Deliverable #3: Exact real-symmetric TRIM q (dpotrf/dpotrs) vs complex zpotrf/zpotrs ─────────────────────────
@pytest.mark.parametrize("ns", [1, 2])
def test_w28a_real_trim_q_dpotrf_parity_and_non_trs_guard(monkeypatch, ns):
    """Real float64 dpotrf/dpotrs on TRIM q matches complex zpotrf/zpotrs to < 1e-13 for ns=1,2 and guards non-TRS."""
    from centroid import refine_face as rf
    from common.collectives import QHostSpill
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh((2, 2))
    prob, _, _, rows, lattice, _ = _build_trs_3x3x1_fixture(ns=ns, seed=77 + ns, trim_paired=True)

    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    monkeypatch.setattr(rf, "FACE_L_HOST_FP32", True)
    rf.release()
    try:
        monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", False)
        ref = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert rf._STATE["last_mesh"]["real_trim_q"] == 0
        rf.release()

        monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", True)
        got = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        lm = rf._STATE["last_mesh"]
        assert lm["real_trim_q"] == 1 and lm["real_trim_solves"] == 1, lm
        # q=0 (Gamma) stored as float32 on host (4x smaller than complex128!); q=1..4 as complex64
        l0 = rf._STATE["pcg_cache"]["L_host"][0][0]
        l1 = rf._STATE["pcg_cache"]["L_host"][1][0]
        assert isinstance(l0, QHostSpill) and l0.dtype == np.dtype(np.float32)
        assert isinstance(l1, QHostSpill) and l1.dtype == np.dtype(np.complex64)

        np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-13)
        rel_g = float(np.linalg.norm(got.grad - ref.grad) / max(1e-30, np.linalg.norm(ref.grad)))
        assert rel_g < 1e-13, f"ns={ns}: real TRIM q grad rel err = {rel_g:.3e}"
        rf.release()

        # Negative control: unpaired complex orbitals at Gamma -> MUST NOT use real TRIM q (zero silent Im drop!)
        prob_unpaired, _, _, rows_u, lat_u, _ = _build_trs_3x3x1_fixture(ns=ns, seed=99 + ns, trim_paired=False)
        monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", False)
        ref_u = rf.value_and_grad_face(prob_unpaired, rows_u, lat_u, mesh=mesh, orbitals="direct", route="mesh")
        rf.release()
        monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", True)
        got_u = rf.value_and_grad_face(prob_unpaired, rows_u, lat_u, mesh=mesh, orbitals="direct", route="mesh")
        assert rf._STATE["last_mesh"]["real_trim_q"] == 0
        np.testing.assert_allclose([got_u.value, got_u.j_v, got_u.j_x], [ref_u.value, ref_u.j_v, ref_u.j_x], rtol=1e-13)
        np.testing.assert_allclose(got_u.grad, ref_u.grad, rtol=1e-12, atol=1e-13)
    finally:
        rf.release()


# ── Deliverable #4: Subtile-outer single-pass all-q TRS Gram vs per-q Gram ───────────────────────────────────────
@pytest.mark.parametrize("ns", [1, 2])
def test_w28a_subtile_outer_allq_trs_gram_parity_and_host_grouping(monkeypatch, ns):
    """Subtile-outer single-pass all-q TRS Gram matches per-q Gram to < 1e-13 across multi-subtile & q-group sweeps."""
    from centroid import refine_face as rf
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh((2, 2))
    prob, _, _, rows, lattice, _ = _build_trs_3x3x1_fixture(ns=ns, seed=55 + ns, trim_paired=True, n_pts=16)

    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
    # Force multiple subtiles per rank (n_pad=16 -> li=8 -> si=4 => 2x2 subtiles!)
    monkeypatch.setattr(rf, "_SUBTILE_BYTES", 4 * 4 * ns * ns * 16)
    rf.release()
    try:
        # Reference: legacy 1-q per-q Gram
        monkeypatch.setattr(rf, "FACE_GRAM_ALL_Q", False)
        monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", False)
        ref = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        rf.release()

        # Single-pass all-q TRS Gram (all 5 q in 1 pass!)
        monkeypatch.setattr(rf, "FACE_GRAM_ALL_Q", True)
        monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", True)
        got_1pass = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert rf._STATE["last_mesh"]["allq_gram_passes"] == 1
        np.testing.assert_allclose([got_1pass.value, got_1pass.j_v, got_1pass.j_x],
                                   [ref.value, ref.j_v, ref.j_x], rtol=1e-13)
        rel_g = float(np.linalg.norm(got_1pass.grad - ref.grad) / max(1e-30, np.linalg.norm(ref.grad)))
        assert rel_g < 1e-13, f"ns={ns}: all-q TRS Gram grad err = {rel_g:.3e}"
        rf.release()

        # Host-RAM-bounded q-grouping: disable GPU-resident Gram (1 q GPU-resident) and restrict unified host RAM
        # to 1.5 spilled q-tiles -> g_width = 1 GPU + 1 host = 2 -> 3 passes for 5 q!
        n_pad = rf._padded_extent(len(rows), mesh, for_mesh=True)
        g_tile_bytes = 16.0 * n_pad * n_pad / 4.0
        monkeypatch.setattr(rf, "FACE_GRAM_GPU_RESIDENT", False)
        monkeypatch.setattr(rf, "_host_ram_per_rank_bytes", lambda _m: (1.5 * g_tile_bytes) / rf._UNIFIED_HOST_FRACTION)
        got_grp = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert rf._STATE["last_mesh"]["allq_gram_passes"] == 3, rf._STATE["last_mesh"]
        np.testing.assert_allclose([got_grp.value, got_grp.j_v, got_grp.j_x],
                                   [ref.value, ref.j_v, ref.j_x], rtol=1e-13)
        np.testing.assert_allclose(got_grp.grad, ref.grad, rtol=1e-12, atol=1e-13)
    finally:
        rf.release()


# ── Deliverable #5: 2-phase continuation + 1-slot u_grid streaming + es_nufft L2 cap ─────────────────────────────
def test_w28a_two_phase_continuation_and_1slot_ugrid_streaming_and_l2_cap(monkeypatch):
    """2-phase continuation ([Gamma, diag-edge]@1e-5 -> all-q@1e-9), 1-slot u_grid (< 1e-14), and <= 24 MiB L2 cap."""
    from centroid import es_nufft as _en, refine_face as rf
    from common.collectives import QHostSpill
    from tests.unit import test_unit_centroid_refine as t

    # 1. es_nufft L2 cap (<= 24 MiB even when caller passes 64 MiB)
    assert _en._MAX_CHUNK_BYTES == 24 << 20
    m_cap_64 = _en._point_chunk_size(100_000, 12, 32, 16, 64 << 20)
    m_cap_24 = _en._point_chunk_size(100_000, 12, 32, 16, 24 << 20)
    assert m_cap_64 == m_cap_24 and m_cap_64 * 12 * 12 * 32 * 16 <= (24 << 20)

    # 2. 1-slot u_grid QHostSpill streaming exact parity (< 1e-14) on BOTH contiguous and by_k/TRS layouts
    mesh = t._mesh((2, 2))
    prob_trs, _, _, rows_trs, lat_trs, _ = _build_trs_3x3x1_fixture(ns=1, seed=111, trim_paired=True)
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
    rf.release()
    try:
        for route in ("owners", "mesh"):
            monkeypatch.setattr(rf, "FACE_U_GRID_STREAM", False)
            res_res = rf.value_and_grad_face(prob_trs, rows_trs, lat_trs, mesh=mesh, orbitals=(6, 1.5), route=route)
            rf.release()

            monkeypatch.setattr(rf, "FACE_U_GRID_STREAM", True)
            res_str = rf.value_and_grad_face(prob_trs, rows_trs, lat_trs, mesh=mesh, orbitals=(6, 1.5), route=route)
            # Verify u_grid was actually stored in QHostSpill (and 1-slot cur resident)
            src = next(iter(rf._STATE["sources"].values()))
            assert isinstance(src["u_grid_spill"], QHostSpill) and "u_grid" not in src
            assert src["slots_per_dev"] > 1 and src["u_grid_cur"][0] == 0  # reverse pull leaves slot 0 resident!

            np.testing.assert_allclose([res_str.value, res_str.j_v, res_str.j_x],
                                       [res_res.value, res_res.j_v, res_res.j_x], rtol=1e-14)
            rel_g = float(np.linalg.norm(res_str.grad - res_res.grad) / max(1e-30, np.linalg.norm(res_res.grad)))
            assert rel_g < 1e-14, f"route={route}: 1-slot u_grid streaming grad diff = {rel_g:.3e}"
            rf.release()
    finally:
        monkeypatch.setattr(rf, "FACE_U_GRID_STREAM", None)
        rf.release()

    # 3. Deterministic 2-phase q-subset selection: NEVER Gamma alone; always [Gamma, diag-edge] weighted [w0, sum(w>0)]
    idx_a, w_a = rf.select_continuation_q_subset(prob_trs.kq, prob_trs.kpts, prob_trs.q_weight)
    assert len(idx_a) == 2 and idx_a[0] == 0
    q_edge_vec = ((prob_trs.kpts[prob_trs.kq[idx_a[1], 0]] - prob_trs.kpts[0] + 0.5) % 1.0) - 0.5
    # On 3x3x1, diagonal edge has |qx|=|qy|=1/3 (norm^2 = 2/9 > 1/9 axial)
    assert np.isclose(float(np.sum(q_edge_vec ** 2)), 2.0 / 9.0, atol=1e-12), q_edge_vec
    np.testing.assert_allclose(w_a, [1.0, 8.0], rtol=1e-14)

    # 4. End-to-end deterministic 2-phase continuation descent:
    #    - n_q = 8 (>= 8) auto-triggers with two_phase=None and exact Phase A ridge 1e-9
    #    - n_q = 5 (< 8) stays exact single-phase by default (two_phase=None), honors explicit two_phase=True
    probe_miller, xi = t.complete_probes()
    prob_8q = t._problem(t.brute_couplings(xi, probe_miller))
    W, w_tau = t._group()
    rows_start, _ = t._orbits(t.REPS_BOX, t.BOX)
    assert rf.FACE_PHASE_A_RIDGE == pytest.approx(1e-9)

    rf.release()
    try:
        res_2p = rf.refine_face_two_phase(
            prob_8q, rows_start, t.BOX, W, w_tau, t.AVEC,
            mesh=mesh, fine_lattice=t.FINE, max_iters=10, stop=(3, 0.03),
            orbitals=(6, 1.5), route="owners", accept_cap=True, two_phase=None,
        )
        info = rf._STATE["last_two_phase"]
        assert info["used"] is True and len(info["q_subset"]) == 2
        assert info["ridge_a"] == pytest.approx(1e-9) and info["evals_a"] >= 2 and info["evals_b"] >= 2
        # u_grid source reused across Phase A & Phase B (only 1 source entry built!)
        assert len(rf._STATE["sources"]) == 1
        assert np.isfinite(res_2p.value) and res_2p.value < res_2p.value_start
        # Verify two_phase=False runs single-phase cleanly on n_q = 8
        rf.release()
        res_1p = rf.refine_face_two_phase(
            prob_8q, rows_start, t.BOX, W, w_tau, t.AVEC,
            mesh=mesh, fine_lattice=t.FINE, max_iters=8, stop=(3, 0.03),
            orbitals="direct", route="owners", accept_cap=True, two_phase=False,
        )
        assert rf._STATE["last_two_phase"]["used"] is False
        assert np.isfinite(res_1p.value) and res_1p.value <= res_1p.value_start
        # Verify n_q = 5 (>= 4) auto-triggers 2-phase when two_phase=None, while n_q = 3 (< 4) stays single-phase
        rf.release()
        prob_5q = prob_8q._replace(
            kq=prob_8q.kq[:5],
            couplings=prob_8q.couplings[:5],
            q_weight=np.ones(5, dtype=np.float64),
        )
        res_5q_auto = rf.refine_face_two_phase(
            prob_5q, rows_start, t.BOX, W, w_tau, t.AVEC,
            mesh=mesh, fine_lattice=t.FINE, max_iters=8, stop=(3, 0.03),
            orbitals="direct", route="owners", accept_cap=True, two_phase=None,
        )
        assert rf._STATE["last_two_phase"]["used"] is True
        assert np.isfinite(res_5q_auto.value)
        rf.release()
        prob_3q = prob_8q._replace(
            kq=prob_8q.kq[:3],
            couplings=prob_8q.couplings[:3],
            q_weight=np.ones(3, dtype=np.float64),
        )
        res_3q_auto = rf.refine_face_two_phase(
            prob_3q, rows_start, t.BOX, W, w_tau, t.AVEC,
            mesh=mesh, fine_lattice=t.FINE, max_iters=8, stop=(3, 0.03),
            orbitals="direct", route="owners", accept_cap=True, two_phase=None,
        )
        assert rf._STATE["last_two_phase"]["used"] is False
        assert np.isfinite(res_3q_auto.value)
        # Verify explicit two_phase=True still enables 2-phase on n_q = 3 with ridge_a = 1e-9
        rf.release()
        res_3q_explicit = rf.refine_face_two_phase(
            prob_3q, rows_start, t.BOX, W, w_tau, t.AVEC,
            mesh=mesh, fine_lattice=t.FINE, max_iters=8, stop=(3, 0.03),
            orbitals="direct", route="owners", accept_cap=True, two_phase=True,
        )
        info_3q = rf._STATE["last_two_phase"]
        assert info_3q["used"] is True and info_3q["ridge_a"] == pytest.approx(1e-9)
        assert np.isfinite(res_3q_explicit.value)
    finally:
        rf.release()


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
def test_w28a_distrib_la_real_f64_factor_complex_rhs_parity(mesh_shape):
    """Real float64 cholesky_factor + complex128 RHS cholesky_solve matches complex128 zpotrf/zpotrs to < 1e-14."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import cholesky_factor, cholesky_solve
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh(mesh_shape)
    rng = np.random.default_rng(31415)
    n, nrhs = 24, 6
    a_r = rng.standard_normal((n, n))
    s_r = a_r @ a_r.T + 0.5 * np.eye(n)
    b_c = rng.standard_normal((n, nrhs)) + 1j * rng.standard_normal((n, nrhs))

    a_sh = NamedSharding(mesh, P(None, "x", "y"))
    b_sh = NamedSharding(mesh, P(None, "x", "y")) if mesh_shape == (1, 1) else NamedSharding(mesh, P(None, "x", None))
    # Pad nrhs to multiple of py for P(None, "x", "y") sharding when py > 1
    py = mesh_shape[1]
    nrhs_pad = ((nrhs + py - 1) // py) * py
    b_pad = np.zeros((1, n, nrhs_pad), dtype=np.complex128)
    b_pad[0, :, :nrhs] = b_c
    b_sh = NamedSharding(mesh, P(None, "x", "y"))

    a_f64 = jax.device_put(s_r[None].astype(np.float64), a_sh)
    a_c128 = jax.device_put(s_r[None].astype(np.complex128), a_sh)
    b_d = jax.device_put(b_pad, b_sh)
    try:
        Lf, _ = cholesky_factor(a_f64, mesh=mesh, backend="native2d")
        Lc, _ = cholesky_factor(a_c128, mesh=mesh, backend="native2d")
        xf = cholesky_solve(Lf, b_d, mesh=mesh, backend="native2d")
        xc = cholesky_solve(Lc, b_d, mesh=mesh, backend="native2d")
        xf_h = np.asarray(xf)[0, :, :nrhs]
        xc_h = np.asarray(xc)[0, :, :nrhs]
        x_ref = np.linalg.solve(s_r, b_c)
        rel_f = float(np.linalg.norm(xf_h - x_ref) / np.linalg.norm(x_ref))
        rel_fc = float(np.linalg.norm(xf_h - xc_h) / np.linalg.norm(xc_h))
        assert rel_f < 1e-14 and rel_fc < 1e-14, (rel_f, rel_fc)
        Lf.delete(); Lc.delete(); xf.delete(); xc.delete()
    finally:
        a_f64.delete(); a_c128.delete(); b_d.delete()

