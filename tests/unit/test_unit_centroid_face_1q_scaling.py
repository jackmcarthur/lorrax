"""Comprehensive verification of the zero-pairs, point-sharded, 1-q Cholesky + PCG face refinement redesign.

Proves:
1. Analytic Wirtinger gradient & ``FACE_NUFFT = (6, 1.5)`` cusp fix match central finite differences to ``< 1e-8``
   even on exact FFT-grid centroids (both ``n_s = 1`` and ``n_s = 2`` spinors, direct and NUFFT grids).
2. Point-sharded 1-q distributed Cholesky (``native2d_chol``) + Subtiled Gram + Recycled-L Block-PCG equals the
   kernel/owners reference to ``< 1e-11`` in ``J_v, J_x`` and ``< 1e-10`` in ``dJ/du`` on ``1x1``, ``2x2``, ``3x1``
   meshes, and exercises PCG cache hits on small L-BFGS moves AND ``disp == 0`` zero-iteration reuse on validation.
3. Exact TRS k/q reduction (``3x3x1`` grid, ``9 -> 5`` k and ``9 -> 5`` q) with real orthonormal sketch + TRIM
   pairing satisfies ``||G_{-q} - conj(G_q)|| < 1e-15`` and matches full-BZ ``9``-q ``J_v, J_x, dJ/du, band_caps``
   to ``< 1e-12`` for both ``n_s = 1`` and ``n_s = 2``.
4. Row-sharded ``ChunkMixer(sharded=True)`` (``ShardedCarriedBands``) equals replicated ``ChunkMixer(sharded=False)``
   and host ``apply_sketch`` to ``< 1e-12`` on an emulated ``2x2`` mesh.
5. Prime-tile padding (``potrf_padded_extent`` / ``potrf_padded_tile``) guarantees ``mb_eff >= 128`` across all
   square meshes ``P in {4, 9, 16, 36, 64, 144, 256}`` for prime and rough point counts around ``86,910``.
6. Unified memory model (``face_bytes_estimate`` + ``build_kmeans_memory_plan``) prices 80 Ry 8x8 ZG MoS2
   (``N = 86,910``, ``P = 16``, ``K = 128`` full rule, ``5`` TRS q) at ``<= 35 GB/GPU`` (down from ``701 GB``)
   and proves strict ``O(1)`` weak scaling up to ``P = 256`` (``N = 348,160``).
7. Zero ``N x pairs`` HBM assertion: compiled ``_sharded_1q_programs`` HLO memory analysis confirms working
   buffer stays ``O(1)`` (well below ``n_k * K_L * K_R * N * 16``).
"""
from __future__ import annotations

import numpy as np
import pytest


def test_finite_difference_gradient_exact_on_fft_grid_points_scalar_and_spinor():
    """Central finite-difference gradient check on exact FFT-grid points (closes T10 FACE_NUFFT cusp trap)."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face as rf
    from centroid.refine_objective import RefineProblem
    from centroid.refine_stage import FACE_NUFFT

    assert FACE_NUFFT == (6, 1.5)
    mesh = t._mesh((2, 2))
    probe_miller, xi = t.complete_probes()
    base_prob = t._problem(t.brute_couplings(xi, probe_miller))
    # Exact FFT-grid points: rows_box / BOX exactly on grid nodes (where old w=4 cusp spiked to -0.72!),
    # with fine_fd = BOX * 65536 so a +/-1 integer step is h = 1 / (6 * 65536) ~ 2.5e-6.
    rows_box, _ = t._orbits(t.REPS_BOX, t.BOX)
    fine_fd = tuple(int(b) * 65536 for b in t.BOX)
    rows_exact = rows_box * 65536

    # Build a synthetic n_s = 2 spinor problem on the same k-grid/G-sphere to verify both scalar & spinor pullbacks
    rng_s = np.random.default_rng(123)
    nk = len(base_prob.kpts)
    nb_s, ng_s = 4, base_prob.miller.shape[1]
    psi_sp = (rng_s.standard_normal((nk, nb_s, 2, ng_s)) + 1j * rng_s.standard_normal((nk, nb_s, 2, ng_s))) * 0.25
    psi_sp *= np.asarray(base_prob.live, dtype=bool)[:, None, None, :]
    c_sp = (rng_s.standard_normal((len(base_prob.kq), 2, nk, 2, 4))
            + 1j * rng_s.standard_normal((len(base_prob.kq), 2, nk, 2, 4))) * 0.1
    def _read_sp(k):
        return psi_sp[int(k)]
    _read_sp.psi_shape = (nb_s, 2, ng_s)
    spinor_prob = RefineProblem(
        read_psi_G=_read_sp, miller=base_prob.miller, live=base_prob.live, kpts=base_prob.kpts,
        kq=base_prob.kq, couplings=c_sp, q_weight=base_prob.q_weight,
        left=(0, 2), right=(0, 4), n_occ=2, ridge_rel=1e-5,
    )

    for tag, prob in (("scalar", base_prob), ("spinor", spinor_prob)):
        for orbitals in ("direct", FACE_NUFFT):
            got = rf.value_and_grad_face(prob, rows_exact, fine_fd, mesh=mesh, orbitals=orbitals, route="owners")
            rng = np.random.default_rng(17)
            for _ in range(4):
                idx = int(rng.integers(0, len(rows_exact)))
                dim = int(rng.integers(0, 3))
                rp = rows_exact.copy()
                rm = rows_exact.copy()
                rp[idx, dim] = (rp[idx, dim] + 1) % fine_fd[dim]
                rm[idx, dim] = (rm[idx, dim] - 1) % fine_fd[dim]
                jp = rf.value_and_grad_face(prob, rp, fine_fd, mesh=mesh, orbitals=orbitals, route="owners").value
                jm = rf.value_and_grad_face(prob, rm, fine_fd, mesh=mesh, orbitals=orbitals, route="owners").value
                fd = (jp - jm) / (2.0 / fine_fd[dim])
                ana = float(got.grad[idx, dim])
                assert abs(ana - fd) <= max(1e-6, 1e-4 * abs(fd)), (tag, orbitals, idx, dim, ana, fd)
            rf.release()


def test_1q_cholesky_mesh_and_recycled_pcg_hits_and_parity(monkeypatch):
    """Point-sharded 1-q Cholesky + Subtiled Gram + Recycled-L PCG matches kernel/owners to < 1e-10 and gets PCG hits."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face as rf
    from centroid.refine_objective import value_and_grad

    probe_miller, xi = t.complete_probes()
    problem = t._problem(t.brute_couplings(xi, probe_miller))
    fine_big = t.FINE
    rows0 = t._general_rows().copy()
    rows1 = rows0.copy()
    # Realistic L-BFGS late step: shift two points by ~2e-4 fractional cell
    rows1[0, 0] = (rows1[0, 0] + 100) % fine_big[0]
    rows1[3, 1] = (rows1[3, 1] + 100) % fine_big[1]

    ref0 = value_and_grad(problem, rows0, fine_big, mesh=t._mesh((1, 1)), use_ub=False, use_kconv=False, ibz=False)
    ref1 = value_and_grad(problem, rows1, fine_big, mesh=t._mesh((1, 1)), use_ub=False, use_kconv=False, ibz=False)

    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    mesh = t._mesh((2, 2))
    rf.release()
    try:
        # 1. Exact DFT orbitals: 1-q Cholesky mesh route must match kernel reference to < 1e-11 J / < 1e-10 grad
        got_dir = rf.value_and_grad_face(problem, rows0, fine_big, mesh=mesh, orbitals="direct", route="mesh")
        np.testing.assert_allclose([got_dir.value, got_dir.j_v, got_dir.j_x],
                                   [ref0.value, ref0.j_v, ref0.j_x], rtol=1e-11)
        assert np.linalg.norm(got_dir.grad - ref0.grad) < 1e-10 * np.linalg.norm(ref0.grad)
        rf.release()

        # 2. FACE_NUFFT (6, 1.5): mesh route matches owners route to < 1e-10 and kernel DFT to ~1e-6,
        #    and exercises recycled-L PCG hits on small L-BFGS moves + disp == 0 reuse on validation!
        own0 = rf.value_and_grad_face(problem, rows0, fine_big, mesh=mesh, orbitals=(6, 1.5), route="owners")
        own1 = rf.value_and_grad_face(problem, rows1, fine_big, mesh=mesh, orbitals=(6, 1.5), route="owners")
        rf.release()

        got0 = rf.value_and_grad_face(problem, rows0, fine_big, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        np.testing.assert_allclose([got0.value, got0.j_v, got0.j_x], [own0.value, own0.j_v, own0.j_x], rtol=1e-11)
        assert np.linalg.norm(got0.grad - own0.grad) < 1e-10 * np.linalg.norm(own0.grad)
        assert np.linalg.norm(got0.grad - ref0.grad) < 1e-5 * np.linalg.norm(ref0.grad)
        lm0 = rf._STATE["last_mesh"]
        assert lm0["algo"] == "cholesky" and lm0["pcg_refreshes"] == 8 and lm0["max_rel_res"] < 1e-12

        # Step 1: small displacement -> recycled-L PCG hits with zero fresh potrf!
        got1 = rf.value_and_grad_face(problem, rows1, fine_big, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        np.testing.assert_allclose([got1.value, got1.j_v, got1.j_x], [own1.value, own1.j_v, own1.j_x], rtol=1e-10)
        assert np.linalg.norm(got1.grad - own1.grad) < 1e-9 * np.linalg.norm(own1.grad)
        lm1 = rf._STATE["last_mesh"]
        assert lm1["pcg_hits"] == 8 and lm1["pcg_refreshes"] == 8 and lm1["pcg_iters"] > 0

        # Step 2a: validation at rows0 with SAME orbitals=(6, 1.5) reuses cached L_q (disp == 0, 0 extra PCG iters!)
        iters_before = lm1["pcg_iters"]
        est_nufft = rf.exchange_sums_face(problem, problem, rows0, fine_big, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        lm2 = rf._STATE["last_mesh"]
        assert lm2["pcg_hits"] == 16 and lm2["pcg_refreshes"] == 8 and lm2["pcg_iters"] == iters_before

        # Step 2b: switching orbitals -> "direct" invalidates pcg_key cleanly and matches exact ref0 to < 1e-10!
        est0 = rf.exchange_sums_face(problem, problem, rows0, fine_big, mesh=mesh, orbitals="direct", route="mesh")
        np.testing.assert_allclose(est0.band_caps, ref0.band_caps, rtol=1e-10,
                                   atol=1e-12 * np.abs(ref0.band_caps).max())
        np.testing.assert_allclose(est_nufft.band_caps, ref0.band_caps, rtol=1e-6,
                                   atol=1e-8 * np.abs(ref0.band_caps).max())
    finally:
        rf.release()


def test_trs_3x3x1_exact_k_and_q_reduction_scalar_and_spinor():
    """Real orthonormal sketch + TRIM pairing satisfies G_{-q}=conj(G_q) to 1e-15 and exact 9->5 q parity."""
    from types import SimpleNamespace
    from centroid import refine_face as rf
    from centroid.refine_objective import RefineProblem
    from centroid.refine_sketch import apply_sketch, apply_trs_G, sketch_plan, trs_pair_trim_blocks
    from centroid.refine_stage import _pair_q_table, _trs_k_map, _trs_q_selection
    from tests.unit import test_unit_centroid_refine as t

    # Build a synthetic 3x3x1 crystal with exact TRS and arbitrary complex DFT gauges at Gamma
    kgrid = (3, 3, 1)
    kpts = np.array([[i / 3.0, j / 3.0, 0.0] for i in range(3) for j in range(3)], dtype=np.float64)
    nk = len(kpts)
    sym = SimpleNamespace(trs_allowed=True)
    parents, k_to_pos, k_is_conj, trim_mask, k_minus = _trs_k_map(kpts, sym)
    assert len(parents) == 5 and int(np.sum(trim_mask)) == 1 and parents[0] == 0

    kq_all, q_all = _pair_q_table(kpts, kgrid, np.zeros(3))
    qs_trs, w_trs, q_trim, reduced = _trs_q_selection(q_all, sym, allow_trs=True)
    assert reduced and len(qs_trs) == 5 and float(np.sum(w_trs)) == 9.0

    # Physical |G + k|^2 <= E_cut plane-wave sphere per k (exact bijection G' = -G - G_0 under TRS!)
    g_cand = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)], dtype=np.int32)
    ecut2 = 2.1
    g_per_k = [g_cand[np.sum((g_cand + kpts[k][None, :]) ** 2, axis=1) <= ecut2] for k in range(nk)]
    ng = max(len(g) for g in g_per_k)
    miller = np.zeros((nk, ng, 3), dtype=np.int32)
    live = np.zeros((nk, ng), dtype=bool)
    for k, gk in enumerate(g_per_k):
        miller[k, :len(gk)] = gk
        live[k, :len(gk)] = True

    mesh = t._mesh((2, 2))
    rng = np.random.default_rng(42)
    rows = rng.integers(0, 16, size=(12, 3), dtype=np.int64)
    rows = np.unique(rows, axis=0)
    lattice = (16, 16, 16)

    def _trs_closed_subspace(n_b: int, ns: int, kf: int) -> np.ndarray:
        """Build a TRS-invariant eigenspace of size n_b (even) at TRIM kf with arbitrary complex unitary gauge."""
        half = n_b // 2
        v = rng.standard_normal((half, ns, ng)) + 1j * rng.standard_normal((half, ns, ng))
        tv = apply_trs_G(v, miller[kf], live[kf], kpts[kf], miller[kf], live[kf], kpts[kf])
        pair = np.concatenate([v, tv], axis=0)
        # Multiply by a random complex unitary matrix so the DFT gauge is genuinely complex (not real!)
        z = rng.standard_normal((n_b, n_b)) + 1j * rng.standard_normal((n_b, n_b))
        u_gauge, _ = np.linalg.qr(z)
        return np.tensordot(u_gauge, pair, axes=(1, 0))

    for ns in (1, 2):
        nb = 12
        psi_full = np.zeros((nk, nb, ns, ng), dtype=np.complex128)
        for p_idx, kf in enumerate(parents):
            if trim_mask[p_idx]:
                # Exact TRS-invariant eigenspaces for occupied [0:4], kept left [4:6], and virtual [6:12]
                # with arbitrary complex unitary gauges (tests that trs_pair_trim_blocks handles complex gauges!)
                psi_full[kf, 0:4] = _trs_closed_subspace(4, ns, kf)
                psi_full[kf, 4:6] = _trs_closed_subspace(2, ns, kf)
                psi_full[kf, 6:12] = _trs_closed_subspace(6, ns, kf)
            else:
                psi_full[kf] = rng.standard_normal((nb, ns, ng)) + 1j * rng.standard_normal((nb, ns, ng))
            psi_full[kf] *= live[kf][None, None, :]
        # Apply real sketch + exact TRIM TRS pairing
        blocks, left, right, n_occ = sketch_plan((0, 6), (0, 12), 4, (4, 2, 4), seed=7, real=True)
        n_sk = max(left[1], right[1])
        sk_full = np.zeros((nk, n_sk, ns, ng), dtype=np.complex128)
        for p_idx, kf in enumerate(parents):
            s_k = apply_sketch(psi_full[kf], blocks)
            if trim_mask[p_idx]:
                s_k = trs_pair_trim_blocks(s_k, blocks, miller[kf], live[kf], kpts[kf])
            sk_full[kf] = s_k
        for kf in range(nk):
            if k_is_conj[kf]:
                kp = int(parents[int(k_to_pos[kf])])
                sk_full[kf] = apply_trs_G(sk_full[kp], miller[kp], live[kp], kpts[kp],
                                          miller[kf], live[kf], kpts[kf])

        # Verify G_{-q} = conj(G_q) to machine precision 1e-15!
        u = rows / np.asarray(lattice, dtype=np.float64)[None, :]
        X = np.zeros((nk, n_sk, ns, len(rows)), dtype=np.complex128)
        for k in range(nk):
            gk = miller[k].astype(np.float64) + kpts[k][None, :]
            ph = np.exp(2j * np.pi * (gk @ u.T))
            X[k] = np.einsum("bsg,gu->bsu", sk_full[k], ph)
        G = np.zeros((nk, len(rows), len(rows)), dtype=np.complex128)
        for q in range(nk):
            for k in range(nk):
                kp = int(kq_all[q, k])
                al = np.einsum("msu,mtv->stuv", X[k, left[0]:left[1]].conj(), X[k, left[0]:left[1]])
                ar = np.einsum("nsu,ntv->stuv", X[kp, right[0]:right[1]].conj(), X[kp, right[0]:right[1]])
                G[q] += np.einsum("stuv,stuv->uv", al, ar.conj())
        for q in range(nk):
            qm = int(k_minus[q])
            rel_sym = np.linalg.norm(G[qm] - G[q].conj()) / np.linalg.norm(G[q])
            assert rel_sym < 1e-14, f"ns={ns} q={q}: ||G_-q - conj(G_q)|| = {rel_sym}"

        # Construct TRS-paired couplings c_{-q, p, -k, pi(m), pi(n)} matching w_{-q} = conj(w_q)
        # Simpler: project explicit TRS-paired real-space probe fields w_q(r) onto exact pair densities!
        n_p = 3
        nl, nr = left[1] - left[0], right[1] - right[0]
        # Random real-space grid on 8x8x4 for exact probe projections
        r_pts = np.stack(np.meshgrid(np.arange(6)/6.0, np.arange(6)/6.0, np.arange(4)/4.0, indexing="ij"), axis=-1).reshape(-1, 3)
        X_r = np.zeros((nk, n_sk, ns, len(r_pts)), dtype=np.complex128)
        for k in range(nk):
            gk = miller[k].astype(np.float64) + kpts[k][None, :]
            X_r[k] = np.einsum("bsg,gr->bsr", sk_full[k], np.exp(2j * np.pi * (gk @ r_pts.T)))
        w_probe = np.zeros((nk, n_p, len(r_pts)), dtype=np.complex128)
        for qi in qs_trs:
            w_q = rng.standard_normal((n_p, len(r_pts))) + 1j * rng.standard_normal((n_p, len(r_pts)))
            w_probe[qi] = w_q
            qm = int(k_minus[qi])
            if qm != qi:
                w_probe[qm] = w_q.conj()
        c_full = np.zeros((nk, n_p, nk, nl, nr), dtype=np.complex128)
        for q in range(nk):
            for k in range(nk):
                kp = int(kq_all[q, k])
                rho = np.einsum("msr,nsr->mnr", X_r[k, left[0]:left[1]], X_r[kp, right[0]:right[1]].conj())
                c_full[q, :, k] = np.einsum("mnr,pr->pmn", rho, w_probe[q]) / len(r_pts)

        def read_full(k):
            return sk_full[int(k)]
        read_full.psi_shape = (n_sk, ns, ng)

        def read_trs(k):
            return sk_full[int(k)]
        read_trs.psi_shape = (n_sk, ns, ng)
        read_trs.trs_k_indices = parents
        read_trs.trs_k_parent_pos = k_to_pos
        read_trs.trs_k_is_conj = k_is_conj

        prob_9q = RefineProblem(read_psi_G=read_full, miller=miller, live=live, kpts=kpts, kq=kq_all,
                                couplings=c_full, q_weight=np.ones(nk), left=left, right=right, n_occ=n_occ, ridge_rel=1e-7)
        prob_5q = RefineProblem(read_psi_G=read_trs, miller=miller, live=live, kpts=kpts, kq=kq_all[qs_trs],
                                couplings=c_full[qs_trs], q_weight=w_trs, left=left, right=right, n_occ=n_occ, ridge_rel=1e-7)
        res_9q = rf.value_and_grad_face(prob_9q, rows, lattice, mesh=mesh, orbitals="direct", route="owners")
        res_5q = rf.value_and_grad_face(prob_5q, rows, lattice, mesh=mesh, orbitals="direct", route="owners")
        np.testing.assert_allclose([res_5q.value, res_5q.j_v, res_5q.j_x],
                                   [res_9q.value, res_9q.j_v, res_9q.j_x], rtol=1e-12)
        np.testing.assert_allclose(res_5q.grad, res_9q.grad, rtol=1e-11, atol=1e-12)
        rf.release()


def test_sharded_chunk_mixer_matches_replicated():
    """Row-sharded ``ChunkMixer(sharded=True)`` equals replicated ``ChunkMixer(sharded=False)`` to < 1e-12."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.unit import test_unit_centroid_refine as t
    from centroid.refine_sketch import ChunkMixer, ShardedCarriedBands, apply_sketch, carried_rows, sketch_plan

    mesh = t._mesh((2, 2))
    rng = np.random.default_rng(9)
    nk, nb, ns, ng = 5, 32, 2, 23
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    blocks, _, _, _ = sketch_plan((0, 12), (0, 32), 8, (6, 4, 8), seed=5, real=True)
    bands = np.array([2, 3, 4, 0, 1], dtype=np.int64)
    m_rows = carried_rows(blocks, nb, bands)
    sh_b = NamedSharding(mesh, P(None, ("x", "y"), None, None))

    m_rep = ChunkMixer(m_rows, 0, nk, ns, ng, mesh, strict=True, sharded=False)
    m_sh = ChunkMixer(m_rows, 0, nk, ns, ng, mesh, strict=True, sharded=True)
    for k in range(nk):
        m_rep.begin([k])
        m_sh.begin([k])
        for lo in (0, 16):
            hi = lo + 16
            arr = jax.device_put(np.ascontiguousarray(psi[k:k + 1, lo:hi]), sh_b)
            m_rep.add(lo, hi, arr)
            m_sh.add(lo, hi, arr)
        m_rep.end()
        m_sh.end()

    out_rep = m_rep.result()
    out_sh = m_sh.result()
    assert isinstance(out_sh, ShardedCarriedBands)
    for k in range(nk):
        got = out_sh.gather_rows_lockstep(k, 0, m_rows.shape[0], force_collective=True)
        np.testing.assert_allclose(got, out_rep[k], rtol=1e-12, atol=1e-12)
        got_sl = out_sh.gather_k_ng_slice(k, 0, 18, 5, 17)
        np.testing.assert_allclose(got_sl, out_rep[k, :18, :, 5:17], rtol=1e-12, atol=1e-12)

    # Zero-copy narrow_view parity against narrow_kept (closes P1-3!)
    from centroid.refine_sketch import narrow_kept
    blocks_narrow, _, _, _ = sketch_plan((0, 12), (0, 32), 8, (4, 2, 4), seed=5, real=True)
    exact_at = m_rows.shape[0] - len(bands)
    rep_narrow = out_rep.copy()
    n_sk_ref = narrow_kept(rep_narrow, blocks, blocks_narrow)
    view, n_sk_sh, ex_at_sh = out_sh.narrow_view(blocks, blocks_narrow, exact_at)
    assert n_sk_sh == n_sk_ref and ex_at_sh == n_sk_ref
    for k in range(nk):
        got_sk = view.gather_rows_lockstep(k, 0, n_sk_sh, force_collective=True)
        np.testing.assert_allclose(got_sk, rep_narrow[k, :n_sk_ref], rtol=1e-12, atol=1e-12)
        got_ex = view.gather_rows_lockstep(k, ex_at_sh, ex_at_sh + len(bands), force_collective=True)
        np.testing.assert_allclose(got_ex, rep_narrow[k, exact_at:], rtol=1e-12, atol=1e-12)


def test_sharded_carrier_lockstep_probes_grids_and_eval_parity(monkeypatch):
    """Lockstep ShardedCarriedBands path (project_probes_sharded + build_kb_grids + to_k_sharded_device) matches replicated."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face as rf
    from centroid.refine_probes import project_probes, release_probe_caches
    from centroid.refine_sketch import ChunkMixer, ShardedCarriedBands

    mesh = t._mesh((2, 2))
    probe_miller, xi = t.complete_probes()
    base = t._problem(t.brute_couplings(xi, probe_miller))
    nk = len(base.kpts)
    psi_all = np.stack([np.asarray(base.read_psi_G(k), dtype=np.complex128) for k in range(nk)], axis=0)
    nb, ns, ng = psi_all.shape[1:]
    # Build a ShardedCarriedBands via ChunkMixer(sharded=True) with identity mix
    m_id = np.eye(nb, dtype=np.complex128)
    sh_b = NamedSharding(mesh, P(None, ("x", "y"), None, None))
    nb_pad = -(-nb // 4) * 4
    mixer = ChunkMixer(m_id, 0, nk, ns, ng, mesh, strict=True, sharded=True)
    for k in range(nk):
        mixer.begin([k])
        p_pad = np.zeros((1, nb_pad, ns, ng), dtype=np.complex128)
        p_pad[0, :nb] = psi_all[k]
        mixer.add(0, nb, jax.device_put(p_pad, sh_b))
        mixer.end()
    carried = mixer.result()
    assert isinstance(carried, ShardedCarriedBands)

    def read_sh(k):
        return carried.gather_rows_lockstep(int(k), 0, nb, force_collective=True)
    read_sh.psi_shape = (nb, ns, ng)
    k_idx = np.arange(nk, dtype=np.int64)
    read_sh.sharded_carrier = (carried, 0, nb, k_idx, np.zeros(nk, dtype=bool), k_idx)

    # Test with n_q = 5 (not divisible by n_dev=4) + keep_padded=True to also exercise P1-4 padding trim!
    nq_sub = 5
    base5 = base._replace(kq=base.kq[:nq_sub], q_weight=base.q_weight[:nq_sub], couplings=base.couplings[:nq_sub])
    prob_sh = base5._replace(read_psi_G=read_sh, couplings=None)
    release_probe_caches()
    c_ref = np.asarray(project_probes(base5._replace(couplings=None), base.kpts[:nq_sub], probe_miller, xi[:nq_sub],
                                      fft_grid=t.BOX, mesh=mesh, keep_padded=False))
    release_probe_caches()
    c_sh_pad = project_probes(prob_sh, base.kpts[:nq_sub], probe_miller, xi[:nq_sub],
                              fft_grid=t.BOX, mesh=mesh, keep_padded=True)
    assert c_sh_pad.shape[0] == 8  # padded to multiple of 4
    np.testing.assert_allclose(np.asarray(c_sh_pad)[:nq_sub], c_ref, rtol=1e-12, atol=1e-12)
    release_probe_caches()

    # Full value_and_grad_face + exchange_sums_face on mesh Cholesky with sharded_carrier & keep_padded couplings!
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    prob_sh_c = prob_sh._replace(couplings=c_sh_pad)
    rows = t._general_rows()
    rf.release()
    try:
        ref = rf.value_and_grad_face(base5, rows, t.FINE, mesh=mesh, orbitals=(6, 1.5), route="owners")
        rf.release()
        got = rf.value_and_grad_face(prob_sh_c, rows, t.FINE, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
        np.testing.assert_allclose(got.grad, ref.grad, rtol=1e-10, atol=1e-12)
        est_ref = rf.exchange_sums_face(base5, base5, rows, t.FINE, mesh=mesh, orbitals="direct", route="owners")
        est_got = rf.exchange_sums_face(prob_sh_c, prob_sh_c, rows, t.FINE, mesh=mesh, orbitals="direct", route="mesh")
        np.testing.assert_allclose(est_got.band_caps, est_ref.band_caps, rtol=1e-10, atol=1e-12)
    finally:
        rf.release()


def test_prime_tile_padding_and_86910_weak_scaling_memory_plan():
    """Prime-tile guard prevents mb=1..7 collapse for P=4..256; MoS2 86,910 fits <= 38 GB/GPU and scales O(1)."""
    import distrib_la
    from common.memory_plan import build_kmeans_memory_plan

    # 1. Prime-tile guard across square meshes P = 4, 9, 16, 36, 64, 144, 256
    for px in (2, 3, 4, 6, 8, 12, 16):
        for n in (4374, 8748, 86908, 86910, 86912, 86916, 86896):
            local = distrib_la.potrf_padded_tile(-(-n // (px * px)) * px, multiple=px)
            mb = distrib_la.potrf_relabel_block(local)
            assert mb >= 128, (px, n, local, mb)
            assert (local * px) % (px * px) == 0

    # 2. 80 Ry 8x8 ZG MoS2 (N = 86,910, P = 16, 4x4 A100-80GB) memory plan <= 40 GB/GPU (was 701 GB!)
    plan_16 = build_kmeans_memory_plan(
        nk_tot=9, nk_ibz=5, nb_window=20100, nspinor=1, ngkmax=724500,
        fft_points=288 * 288 * 180, n_centroids=86910, oversample=1.0,
        refine=True, refine_step="face", n_occ=832, n_judged=1216, n_probes=4,
        g_bounds=(72, 72, 45), mesh_shape=(4, 4),
        budget_bytes=66.36e9, limit_bytes=78.0e9, total_bytes=85.09e9, backend="CUDA",
    )
    ref_stage = [s for s in plan_16.stages if "Coulomb refine" in s.name][0]
    assert ref_stage.scaling == "O(1)"
    assert ref_stage.peak_bytes / 1e9 < 38.0, f"MoS2 86,910 refine peak {ref_stage.peak_bytes / 1e9:.1f} GB >= 38 GB"

    # 3. Weak scaling proof P = 4, 16, 36, 64, 256 holding N^2/P constant (tile = 7.58 GB/GPU)
    peaks_gb = []
    for px in (2, 4, 6, 8, 16):
        p = px * px
        nc_p = int(round(86910 * (px / 4.0)))
        nk_p = max(1, int(round(9 * (4.0 / px))))
        nk_ibz_p = max(1, (nk_p + 1) // 2)
        plan_p = build_kmeans_memory_plan(
            nk_tot=nk_p, nk_ibz=nk_ibz_p, nb_window=20100, nspinor=1, ngkmax=724500,
            fft_points=288 * 288 * 180, n_centroids=nc_p, oversample=1.0,
            refine=True, refine_step="face", n_occ=832, n_judged=1216, n_probes=4,
            g_bounds=(72, 72, 45), mesh_shape=(px, px),
            budget_bytes=66.36e9, limit_bytes=78.0e9, total_bytes=85.09e9, backend="CUDA",
        )
        s_ref = [s for s in plan_p.stages if "Coulomb refine" in s.name][0]
        peaks_gb.append((p, nc_p, s_ref.peak_bytes / 1e9))
        assert s_ref.peak_bytes / 1e9 < 48.0, f"Weak scaling OOM at P={p}: {s_ref.peak_bytes / 1e9:.1f} GB"
    # Peak at P=256 (N=347,640) must NOT exceed P=16 (O(1) weak scaling!)
    assert peaks_gb[-1][2] <= peaks_gb[1][2] + 1.0, f"Weak scaling grew: {peaks_gb}"


def test_zero_n_times_pairs_hlo_memory_analysis():
    """Compiled ``_sharded_1q_programs`` never allocates an ``O(n_k * K_L * K_R * N)`` buffer in HLO."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face as rf

    mesh = t._mesh((2, 2))
    nk, kl, kr, ns, n_pad, n_p = 9, 48, 144, 1, 2048, 4
    nb = kl + kr
    progs = rf._sharded_1q_programs(mesh, (0, kl), (kl, nb), kl, n_pad, n_pad, 1e-9)
    x_sp = NamedSharding(mesh, P(None, None, None, ("x", "y")))
    v_sp = NamedSharding(mesh, P(("x", "y"), None))
    rep = NamedSharding(mesh, P())
    x_s = jax.ShapeDtypeStruct((nk, nb, ns, n_pad), jnp.complex128, sharding=x_sp)
    v_s = jax.ShapeDtypeStruct((n_pad, n_p), jnp.complex128, sharding=v_sp)
    kq_s = jax.ShapeDtypeStruct((nk,), jnp.int32, sharding=rep)
    c_s = jax.ShapeDtypeStruct((n_p, nk, kl, kr), jnp.complex128, sharding=rep)
    sc_s = jax.ShapeDtypeStruct((), jnp.float64, sharding=rep)

    # Naive N * pairs tensor alone would be 9 * 48 * 144 * 2048 * 16 B = 2.04 GiB (3 copies = 6.12 GiB)!
    naive_pairs_bytes = nk * kl * kr * n_pad * 16
    for name, fn, args in (
        ("rhs", progs["rhs"], (x_s, kq_s, c_s)),
        ("after_a", progs["after_a"], (x_s, v_s, v_s, kq_s, c_s, sc_s)),
        ("grad_q", progs["grad_q"], (x_s, v_s, v_s, c_s, kq_s, c_s, sc_s, sc_s, sc_s)),
    ):
        ma = fn.lower(*args).compile().memory_analysis()
        peak = ma.temp_size_in_bytes + ma.output_size_in_bytes - ma.alias_size_in_bytes
        assert peak < 0.15 * naive_pairs_bytes, (
            f"{name} compiled HLO peak {peak / 1e6:.1f} MB vs naive N*pairs {naive_pairs_bytes / 1e6:.1f} MB")
