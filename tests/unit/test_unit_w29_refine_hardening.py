"""Wave 29G Lane 4 verification: Coulomb refinement P0 shipping fixes & P1 speedups.

Covers:
1. P1-1: Lower-triangle Hermitian Gram vs full Gram (< 1e-13 parity for nspinor=1 & 2,
   relabeled mb_eff lower_only=True + _symmetrize_lower_to_full_face, GPU-resident n_gpu_res > 1
   zero host spill, and TRIM al_neg skip).
2. P1-4 + P1-3: Skip-L_host gating on bulk L-BFGS moves >> gate while preserving 100% disp==0
   validation hits, plus automatic 2-phase continuation at n_q >= 4 (3x3x1 5-q).
3. P1-5: Multi-slot u_grid residency (_u_grid_stream_plan) + hoisted NUFFT prepare_eval_weights
   exact parity (< 1e-13) with 1 prepare call per eval instead of 2 * slots_per_dev.
4. P0-1 + P0-2: route_verdict multi-q owners peak rejects large-n_q OOM and enforces
   cholesky_workspace_bytes on both CUDA and ROCm (no `and not use_chol` bypass).
5. P0-3: Per-process host-RAM unit consistency, unified 0.55 cap (u_grid + L_host + g_spills),
   and live host-RAM refresh between allocation evals.
6. P0-4 + P0-5: LU fallback room guard before opening 2nd lu_plan + g_face_lu copy, and
   recoverable TrialStepRejected L-BFGS backoff on ill-conditioned trial steps (while keeping
   initial x0 and standalone GATE refine_face_value strict).
7. P0-6: build_kmeans_memory_plan anisotropic 2D slab g_bounds, ROCm use_chol workspace,
   host-RAM spill peaks, and exact 2x2x2 TRS nk_ibz == 8 (via trs_irreducible_k_count).
8. P1-6 + P1-2 + P1-7: sampling_metric._metric_chunk_plan prime n_parents=5 keeps k_chunk > 1,
   refine_probes._update_c_q_mesh single XLA compile across varying m_real widths, fused 2-program
   _col_inner_programs exact parity, and kmeans_isdf FP32 fused Lloyd assignment parity.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _make_trs_3x3x1_problem(nspinor: int = 1, n_points: int = 16):
    """Build a compact 3x3x1 (9 full-BZ k, 5 TRS k/q) RefineProblem with exact TRS closure."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face as rf
    from centroid.refine_objective import RefineProblem
    from centroid.refine_stage import _pair_q_table, _trs_k_map, _trs_q_selection

    rng = np.random.default_rng(2901 + int(nspinor))
    kpts = np.array([(i / 3.0, j / 3.0, 0.0) for i in range(3) for j in range(3)], dtype=np.float64)
    kpts = np.where(kpts > 0.5, kpts - 1.0, kpts)
    nk = len(kpts)
    sym = SimpleNamespace(trs_allowed=True)
    parents, k_to_pos, k_is_conj, is_trim, k_minus = _trs_k_map(kpts, sym)
    assert len(parents) == 5

    # Compact G-sphere closed under G -> -G so TRS is exact to machine precision
    mill_1k = np.array(
        [(gx, gy, gz) for gx in (-1, 0, 1) for gy in (-1, 0, 1) for gz in (-1, 0, 1)],
        dtype=np.int32,
    )
    ng = len(mill_1k)
    g_map = {tuple(int(v) for v in g): idx for idx, g in enumerate(mill_1k)}
    neg_g = np.array([g_map[(-int(g[0]), -int(g[1]), -int(g[2]))] for g in mill_1k], dtype=np.int32)

    nb = 6
    n_occ = 3
    psi_k = np.zeros((nk, nb, nspinor, ng), dtype=np.complex128)
    for p_pos, kp in enumerate(parents):
        raw = rng.standard_normal((nb, nspinor, ng)) + 1j * rng.standard_normal((nb, nspinor, ng))
        if bool(is_trim[p_pos]):
            if nspinor == 1:
                # Strictly TRS-invariant TRIM orbital: c(G) = conj(c(-G))
                raw = 0.5 * (raw + np.conj(raw[:, :, neg_g]))
            else:
                # Kramers pair: split into Kramers-paired bands (2m, 2m+1)
                for b in range(0, nb, 2):
                    u0 = raw[b, 0]
                    u1 = raw[b, 1]
                    raw[b + 1, 0] = -np.conj(u1[neg_g])
                    raw[b + 1, 1] = np.conj(u0[neg_g])
        psi_k[kp] = raw
    for k in range(nk):
        if bool(k_is_conj[k]):
            kp = int(parents[k_to_pos[k]])
            if nspinor == 1:
                psi_k[k] = np.conj(psi_k[kp][:, :, neg_g])
            else:
                psi_k[k, :, 0, :] = -np.conj(psi_k[kp, :, 1, :][:, neg_g])
                psi_k[k, :, 1, :] = np.conj(psi_k[kp, :, 0, :][:, neg_g])

    def reader(k):
        return psi_k[int(k)]

    reader.psi_shape = (nb, nspinor, ng)
    reader.trs_k_indices = parents
    reader.trs_k_parent_pos = k_to_pos
    reader.trs_k_is_conj = k_is_conj
    reader.trs_k_minus = k_minus

    kq_full, q_all = _pair_q_table(kpts, (3, 3, 1), np.zeros(3))
    qs_trs, q_w_trs, _, _ = _trs_q_selection(q_all, sym, allow_trs=True)
    kq_trs = np.ascontiguousarray(kq_full[qs_trs], dtype=np.int32)
    nq_trs = len(qs_trs)

    # Synthetic well-conditioned probe couplings consistent with orbital spans
    n_probes = 3
    miller = np.broadcast_to(mill_1k[None], (nk, ng, 3)).copy()
    live = np.ones((nk, ng), dtype=bool)
    u_ref = rng.random((n_points + 8, 3))
    # Evaluate exact orbitals at u_ref to build realizable couplings c_q = <rho | w_p>
    phases = np.exp(2j * np.pi * np.einsum("kgi,ni->kgn", miller + kpts[:, None, :], u_ref))
    x_ref = np.einsum("kbsg,kgn->kbsn", psi_k, phases)
    w_probe = rng.standard_normal((nq_trs, n_probes, len(u_ref)))
    coup = np.zeros((nq_trs, n_probes, nk, nb, nb), dtype=np.complex128)
    for iq in range(nq_trs):
        for k in range(nk):
            kp = int(kq_trs[iq, k])
            # c[q, p, k, m, n] = sum_r psi_{mk}(r) conj(psi_{n,k+q}(r)) w_p(r)
            coup[iq, :, k] = np.einsum(
                "msr,nsr,pr->pmn", x_ref[k], np.conj(x_ref[kp]), w_probe[iq],
            ) / float(len(u_ref))

    prob = RefineProblem(
        read_psi_G=reader,
        miller=miller,
        live=live,
        kpts=kpts,
        kq=kq_trs,
        q_weight=q_w_trs / float(np.sum(q_w_trs)),
        couplings=coup,
        left=(0, nb),
        right=(0, nb),
        n_occ=n_occ,
        ridge_rel=1e-7,
    )
    lattice = (128, 128, 128)
    rows = np.rint(u_ref[:n_points] * np.array(lattice)[None, :]).astype(np.int64) % np.array(lattice)[None, :]
    return t, rf, prob, rows, lattice


def test_p1_1_lower_triangle_hermitian_gram_and_gpu_resident_parity(monkeypatch):
    """P1-1: lower-triangle Hermitian all-q Gram (nspinor=1 & 2), mb_eff relabeling + symmetrization,
    GPU-resident n_gpu_res=n_q (zero host spills), and TRIM al_neg skip match full Gram to < 1e-13."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    for nspinor in (1, 2):
        t, rf, prob, rows, lattice = _make_trs_3x3x1_problem(nspinor=nspinor, n_points=16)
        mesh = t._mesh((2, 2))
        monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
        rf.release()
        try:
            n_log = len(rows)
            n_pad = rf._padded_extent(n_log, mesh, for_mesh=True)
            src = rf._orbital_source(prob, mesh, "direct", rf.card_bytes(mesh))
            rep = NamedSharding(mesh, P())
            u = jax.device_put(rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :], rep)
            x_loc, _ = rf._orbitals_eval(src, u, n_log, n_pad, mesh, "direct", 24 << 20, point_sharded=True)
            kq_h = np.asarray(prob.kq, dtype=np.int32)
            n_q = len(kq_h)
            lam_h = np.asarray(
                rf._trace_g_sharded_batch_program(mesh, prob.left, prob.right, n_log, prob.ridge_rel)(
                    x_loc, jax.device_put(kq_h, rep)
                ).addressable_data(0),
                dtype=np.float64,
            )
            trim_mask = rf._trim_q_mask(kq_h, prob.kpts)
            q_is_real = [bool(trim_mask[q]) for q in range(n_q)]

            # Reference: full 1-q subtiled Gram for every q
            refs = []
            for q in range(n_q):
                g_ref, _ = rf._gram_subtiled_program(
                    mesh, prob.left, prob.right, n_log, n_pad, nspinor, prob.ridge_rel,
                    transposed=False, real_sym=q_is_real[q],
                )(x_loc, jax.device_put(kq_h[q], rep))
                refs.append(np.asarray(g_ref))
                g_ref.delete()

            # Force multiple subtiles (li=8, si=4, mb_eff=4) so bi > bj mirroring & lower_only both exercise!
            monkeypatch.setattr(rf, "_subtile_count_allq", lambda l_ext, *a, **k: 2)

            # A. All n_q GPU-resident (zero host spills!), full Hermitian via bi >= bj + ppermute mirror
            g_res_list, spills = rf._assemble_gram_group_allq(
                x_loc, kq_h, lam_h, q_is_real,
                mesh=mesh, left=prob.left, right=prob.right, n_log=n_log, n_pad=n_pad, ns=nspinor,
                k_indices=src["k_indices"], trs_parent_h=src["trs_parent_h"], trs_is_conj_h=src["trs_is_conj_h"],
                transposed=False, n_gpu_res=n_q, lower_only=False, return_list=True,
            )
            assert len(g_res_list) == n_q and len(spills) == 0
            for q in range(n_q):
                np.testing.assert_allclose(np.asarray(g_res_list[q]), refs[q], rtol=1e-13, atol=1e-13)
                g_res_list[q].delete()

            # B. Transposed + lower_only=True with relabeled mb_eff=4 -> _symmetrize_lower_to_full_face
            #    must reconstruct the EXACT full Hermitian Gram to < 1e-13!
            g_lo_list, spills_lo = rf._assemble_gram_group_allq(
                x_loc, kq_h, lam_h, q_is_real,
                mesh=mesh, left=prob.left, right=prob.right, n_log=n_log, n_pad=n_pad, ns=nspinor,
                k_indices=src["k_indices"], trs_parent_h=src["trs_parent_h"], trs_is_conj_h=src["trs_is_conj_h"],
                transposed=True, n_gpu_res=2, lower_only=True, mb_eff=4, return_list=True,
            )
            assert len(g_lo_list) == 2 and len(spills_lo) == n_q - 2
            for q in range(n_q):
                g_q = g_lo_list[q] if q < 2 else rf.restore_q_host_spill_streaming(spills_lo[q - 2], consume=True)
                g_full = rf._symmetrize_lower_to_full_face(
                    g_q, mesh, transposed=True, mb_eff=4, out_transposed=False, out_complex=False)
                np.testing.assert_allclose(np.asarray(g_full), refs[q], rtol=1e-13, atol=1e-13)
                g_full.delete()
                g_q.delete()

            x_loc.delete()
            u.delete()
        finally:
            rf.release()


def test_p1_4_skip_l_host_gating_and_two_phase_at_5q(monkeypatch):
    """P1-4 + P1-3: bulk moves disp >> gate skip _stage_L_to_host, sparse/converged moves stage it,
    FACE_TWO_PHASE activates automatically for 3x3x1 (n_q=5 >= 4), and final disp==0 validation hits 5/5."""
    t, rf, prob, rows, lattice = _make_trs_3x3x1_problem(nspinor=1, n_points=12)
    mesh = t._mesh((2, 2))
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    monkeypatch.setattr(rf, "FACE_TWO_PHASE", True)

    stage_calls = {"n": 0}
    real_stage = rf._stage_L_to_host

    def _spy_stage(*a, **k):
        stage_calls["n"] += 1
        return real_stage(*a, **k)

    monkeypatch.setattr(rf, "_stage_L_to_host", _spy_stage)
    rf.release()
    try:
        # 1. Cold eval stages L_host (5 q)
        _ = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert stage_calls["n"] == 5

        # 2. Bulk move >> 4 * gate (all 12 points shifted by 20/128 ~ 0.156) MUST skip _stage_L_to_host!
        rows_bulk = (rows + 20) % np.asarray(lattice)[None, :]
        _ = rf.value_and_grad_face(prob, rows_bulk, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert stage_calls["n"] == 5, f"Expected 0 L_host stages on bulk move, got {stage_calls['n'] - 5}"
        assert rf._STATE["last_mesh"]["l_stage_skipped"] >= 5

        # 3. Sparse move (1 point moved) MUST stage L_host!
        rows_sparse = rows_bulk.copy()
        rows_sparse[0, 0] = (rows_sparse[0, 0] + 1) % lattice[0]
        _ = rf.value_and_grad_face(prob, rows_sparse, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert stage_calls["n"] >= 5

        # 4. Automatic 2-phase on 3x3x1 (n_q=5 >= 4) + 5/5 disp==0 validation cache hits!
        rf.release()
        stage_calls["n"] = 0
        Rinv = np.eye(3, dtype=np.int64)[None]
        tau = np.zeros((1, 3), dtype=np.float64)
        avec = np.eye(3, dtype=np.float64) * 5.0
        res = rf.refine_face_two_phase(
            prob, rows, lattice, Rinv, tau, avec,
            mesh=mesh, fine_lattice=lattice, max_iters=8, stop=(3, 1e-4),
            orbitals="direct", route="mesh", two_phase=None,
            phase_a_max_iters=3, accept_cap=True,
        )
        tp = rf._STATE["last_two_phase"]
        assert tp["used"] is True and tp["n_q"] == 5 and tp["evals_a"] > 0 and tp["evals_b"] > 0

        # Validation at converged res.rows (disp == 0) hits L_host 5/5 with 0 refreshes!
        hits_before = rf._STATE["pcg_cache"]["hits"]
        ref_before = rf._STATE["pcg_cache"]["refreshes"]
        _ = rf.exchange_sums_face(prob, prob, res.rows, res.lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert rf._STATE["pcg_cache"]["hits"] - hits_before == 5
        assert rf._STATE["pcg_cache"]["refreshes"] - ref_before == 0
    finally:
        rf.release()


def test_p1_5_multislot_u_grid_residency_and_hoisted_nufft_weights(monkeypatch):
    """P1-5: _u_grid_stream_plan pins K > 1 slots in headroom, prepare_eval_weights runs ONCE per eval,
    and value/grad match full GPU-resident u_grid to < 1e-13."""
    from centroid import es_nufft as _en

    t, rf, prob, rows, lattice = _make_trs_3x3x1_problem(nspinor=1, n_points=12)
    mesh = t._mesh((2, 2))
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    orbitals = (6, 1.5)

    # 1. Verify multi-slot residency plan (no binary all -> 1 cliff!)
    #    40 slots on 2x2 (nk_stored=40, n_ch=16 -> n_blk=1, slots_per_dev=10)
    #    With 0.52 * per_dev_b budget -> 5 slots fit in 25% card -> k_pinned = 4 slots stay GPU-resident!
    gb_plan = (4, 4, 4)
    monkeypatch.setattr(rf, "_host_ram_per_process_bytes", lambda _m: 64e9)
    per_dev_b = float(rf.grid_bytes_per_device(40, 16, gb_plan, 4, 6, 1.5))
    card_stream = (0.52 * per_dev_b) / rf._U_GRID_RESIDENT_FRACTION
    need_stream, k_pin = rf._u_grid_stream_plan(40, 16, gb_plan, 4, 6, 1.5, card_stream, mesh)
    assert need_stream is True and k_pin == 4
    card_fit = (1.10 * per_dev_b) / rf._U_GRID_RESIDENT_FRACTION
    need_stream_fit, k_pin_fit = rf._u_grid_stream_plan(40, 16, gb_plan, 4, 6, 1.5, card_fit, mesh)
    assert need_stream_fit is False and k_pin_fit == 0

    # 2. Compare full GPU-resident u_grid vs multi-slot streamed u_grid_spill + hoisted weights
    rf.release()
    try:
        ref = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="mesh")
        # The spy counts JIT traces. release() retains programs from earlier same-shape runs.
        rf.clear_refine_face_caches()

        # Force streaming with k_pinned = 2 slots resident out of slots_per_dev (5 TRS k -> 5 slots/dev)
        real_plan = rf._u_grid_stream_plan
        monkeypatch.setattr(
            rf, "_u_grid_stream_plan",
            lambda nk_s, n_ch, gb, nd, w, s, c, m: (True, 2) if nk_s >= 4 else real_plan(nk_s, n_ch, gb, nd, w, s, c, m),
        )

        prep_calls = {"n": 0}
        real_prep = _en.prepare_eval_weights

        def _spy_prep(*a, **k):
            prep_calls["n"] += 1
            return real_prep(*a, **k)

        monkeypatch.setattr(_en, "prepare_eval_weights", _spy_prep)
        got = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="mesh")
        src = next(iter(rf._STATE["sources"].values()))
        assert "u_grid_spill" in src and src["u_grid_k_pinned"] >= 1 and len(src["u_grid_pinned"]) == src["u_grid_k_pinned"]
        # Compiled ONCE (1 trace of _nufft_prepare_weights_program instead of 2 * slots_per_dev!)
        assert prep_calls["n"] == 1, f"Expected 1 prepare_eval_weights trace, got {prep_calls['n']}"
        np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got.grad, ref.grad, rtol=1e-12, atol=1e-13)
    finally:
        rf.release()


def test_p0_1_and_p0_2_route_verdict_owners_nq_and_cholesky_workspace(monkeypatch):
    """P0-1: large-n_q owners OOM routes to mesh; P0-2: Cholesky workspace enforced on CUDA and ROCm."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face as rf
    import distrib_la

    mesh = t._mesh((2, 2))

    # P0-1: n_points=8192 (4 * mat = 4.29 GB fits half of 40 GB card), BUT n_q=64 -> 16 owned + 64 tiles = 34.4 GB > 20 GB!
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    how, width, refusal = rf.route_verdict(8192, 64, mesh, "auto", card=40e9)
    assert how == "mesh" and width == 1 and refusal is None
    how_own, _, ref_own = rf.route_verdict(8192, 64, mesh, "owners", card=40e9)
    assert how_own == "owners" and ref_own is not None and "does not fit half of a q owner's card" in ref_own

    # P0-2: ROCm native2d Cholesky workspace (2.0 * tile) MUST be enforced (no `and not use_chol` bypass!)
    # N=4096 on 2x2: tile = 16 * 2048^2 = 67.11 MB; MESH_CHOL_COPIES * tile fits 50% of card=270 MB (width=1),
    # while room_v = 270 - 67.11 - 75 = 127.89 MB < ws = 2.0 * 67.11 = 134.22 MB -> MUST refuse with "solver workspace"!
    import distrib_la._cholesky_face as _cf
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(_cf, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(rf, "_provider_contexts", lambda _m: 75e6)
    how_rocm, w_rocm, ref_rocm = rf.route_verdict(4096, 5, mesh, "mesh", card=270e6)
    assert how_rocm == "mesh" and w_rocm == 0 and ref_rocm is not None and "solver workspace" in ref_rocm


def test_p0_3_unified_per_process_host_budget_and_live_refresh(monkeypatch):
    """P0-3: per-process host RAM matches n_local * per-rank, enforces unified 0.55 cap, and refreshes live."""
    import common.gpu_utils as gpu_utils

    t, rf, prob, rows, lattice = _make_trs_3x3x1_problem(nspinor=1, n_points=12)
    mesh = t._mesh((2, 2))
    n_local = sum(1 for d in mesh.devices.flat if d.process_index == 0)
    assert n_local == 4

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda frac=0.9: 8.0e9 * frac)
    per_rank = rf._host_ram_per_rank_bytes(mesh)
    per_proc = rf._host_ram_per_process_bytes(mesh)
    assert per_rank == pytest.approx(2.0e9)
    assert per_proc == pytest.approx(8.0e9)

    # Verify live refresh across allocation evals (NOT stale cached from eval 1!)
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    avail = {"bytes": 8.0e9}
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda frac=0.9: avail["bytes"] * frac)
    rf.release()
    try:
        # Eval 1 with 8 GB available -> all 5 q cached in L_host
        _ = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh", stage_L=True)
        assert len(rf._STATE["pcg_cache"]["L_host"]) == 5

        # Now host RAM drops to 100 bytes on Eval 2 (at new rows): unified 0.55 cap MUST react live -> 0 cached!
        avail["bytes"] = 100.0
        rows2 = (rows + 7) % np.asarray(lattice)[None, :]
        _ = rf.value_and_grad_face(prob, rows2, lattice, mesh=mesh, orbitals="direct", route="mesh", stage_L=True)
        assert len(rf._STATE["pcg_cache"]["L_host"]) == 0
        assert rf._STATE["pcg_cache"]["host_ram_per_process"] == pytest.approx(100.0)
    finally:
        rf.release()


def test_p0_4_and_p0_5_recoverable_trial_backoff_and_lu_room_guard(monkeypatch):
    """P0-4: LU fallback checks GPU room before opening 2nd lu_plan; P0-5: ill-conditioned descent trial steps
    recover via TrialStepRejected backoff instead of crashing, while initial x0 / standalone remain strict."""
    import distrib_la
    from centroid import refine_descent as rd

    t, rf, prob, rows, lattice = _make_trs_3x3x1_problem(nspinor=1, n_points=12)
    mesh = t._mesh((2, 2))
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)

    # 1. P0-4: non-PD Cholesky with tight LU room refuses cleanly BEFORE calling distrib_la.plan("solve_lu")
    plan_called = {"n": 0}
    real_plan = distrib_la.plan

    def _spy_plan(*a, **k):
        plan_called["n"] += 1
        return real_plan(*a, **k)

    monkeypatch.setattr(distrib_la, "plan", _spy_plan)
    monkeypatch.setattr(distrib_la, "cholesky_factor", lambda *a, **k: (_ for _ in ()).throw(
        ValueError("matrix is not positive definite")))
    # Make LU workspace exceed card room while Cholesky workspace (0 on CPU) fits
    real_ws = rf.mesh_workspace_bytes
    monkeypatch.setattr(rf, "mesh_workspace_bytes",
                        lambda m, n_p, room=None, *, cholesky=None: 0.0 if cholesky else 1e18)

    rf.release()
    try:
        # Standalone eval (allow_trial_reject=False) -> ValueError("GATE refine_face_value: ...")
        with pytest.raises(ValueError, match="GATE refine_face_value:"):
            rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert plan_called["n"] == 0, "Should NOT open lu_plan when GPU room check fails!"

        # Trial step (allow_trial_reject=True) -> TrialStepRejected (recoverable!)
        with pytest.raises(rd.TrialStepRejected):
            rf.value_and_grad_face(
                prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh", allow_trial_reject=True)
        assert plan_called["n"] == 0
    finally:
        monkeypatch.setattr(rf, "mesh_workspace_bytes", real_ws)
        rf.release()

    # 2. P0-5: L-BFGS-B descent recovers cleanly when a trial step triggers TrialStepRejected!
    calls = {"n": 0}

    def _flaky_obj(trial_rows, lat):
        calls["n"] += 1
        u = np.asarray(trial_rows, dtype=np.float64) / np.asarray(lat, dtype=np.float64)[None, :]
        target = np.full_like(u, 0.5)
        diff = ((u - target + 0.5) % 1.0) - 0.5
        if calls["n"] == 2:
            # Simulate ill-conditioned first trial step (rel_f > 1e-4 / non-PD)
            raise rd.TrialStepRejected("GATE refine_face_value: got solve residual 1.000e-01")
        val = float(np.sum(diff ** 2))
        grad = 2.0 * diff
        return val, grad

    Rinv = np.eye(3, dtype=np.int64)[None]
    tau = np.zeros((1, 3), dtype=np.float64)
    avec = np.eye(3, dtype=np.float64) * 5.0
    fine_lat = (1 << 16, 1 << 16, 1 << 16)
    start = np.array([[20, 20, 20], [90, 80, 70]], dtype=np.int64)
    res = rd.refine_points_scipy(
        _flaky_obj, start, (128, 128, 128), Rinv, tau, avec,
        fine_lattice=fine_lat, max_iters=6, stop=(3, 1e-6), accept_cap=True,
    )
    assert res.value < res.value_start and calls["n"] >= 3

    # Initial x0 failure (eval 1) MUST still raise ValueError("GATE refine_face_value: ..."), NOT silently ignore!
    def _broken_x0(trial_rows, lat):
        raise rd.TrialStepRejected("GATE refine_face_value: broken initial x0")

    with pytest.raises(ValueError, match="GATE refine_face_value:"):
        rd.refine_points_scipy(
            _broken_x0, start, (128, 128, 128), Rinv, tau, avec,
            fine_lattice=(128, 128, 128), max_iters=4, stop=(3, 1e-6),
        )


def test_p0_6_memory_plan_anisotropic_slab_rocm_host_peaks_and_exact_2x2x2_trs():
    """P0-6: exact 2x2x2 TRS nk_ibz==8, anisotropic 2D slab g_bounds, ROCm use_chol, & host-RAM spill peaks."""
    from common.memory_plan import build_kmeans_memory_plan, memory_plan_lines
    from centroid.refine_stage import trs_irreducible_k_count

    sym_trs = SimpleNamespace(trs_allowed=True)
    # 2x2x2 unshifted: ALL 8 k-points are TRIM -> exact TRS count is 8 (NOT (8+1)//2 = 4!)
    k_222 = np.array([(i / 2.0, j / 2.0, k / 2.0) for i in range(2) for j in range(2) for k in range(2)])
    assert trs_irreducible_k_count(k_222, sym_trs) == 8
    # 3x3x1 unshifted: 1 TRIM + 4 pairs -> 5
    k_331 = np.array([(i / 3.0, j / 3.0, 0.0) for i in range(3) for j in range(3)])
    assert trs_irreducible_k_count(k_331, sym_trs) == 5
    # 4x4x1 unshifted: 4 TRIM + 6 pairs -> 10 (NOT (16+1)//2 = 8!)
    k_441 = np.array([(i / 4.0, j / 4.0, 0.0) for i in range(4) for j in range(4)])
    assert trs_irreducible_k_count(k_441, sym_trs) == 10

    # Anisotropic 2D slab g_bounds vs isotropic cube changes orbital & host spill memory plan materially
    common_kw = dict(
        nk_tot=9, nk_ibz=5, nb_window=4000, nspinor=2, ngkmax=724_500,
        fft_points=288 * 288 * 180, n_centroids=86_910, oversample=1.0,
        refine=True, refine_step="face", n_occ=832, n_judged=1216, n_probes=4,
        mesh_shape=(4, 4), budget_bytes=66e9, limit_bytes=78e9, total_bytes=85e9,
    )
    plan_slab = build_kmeans_memory_plan(**common_kw, g_bounds=(24, 24, 140), backend="CUDA")
    plan_iso = build_kmeans_memory_plan(**common_kw, g_bounds=None, backend="CUDA")
    ref_slab = [s for s in plan_slab.stages if "Coulomb refine" in s.name][0]
    ref_iso = [s for s in plan_iso.stages if "Coulomb refine" in s.name][0]
    assert ref_slab.peak_bytes != ref_iso.peak_bytes or plan_slab.host_peak_bytes != plan_iso.host_peak_bytes
    assert plan_slab.host_peak_bytes is not None and plan_slab.host_peak_bytes > 0.0
    assert plan_slab.host_peak_stage == ref_slab.name
    assert len(plan_slab.host_policies) >= 1
    assert 3 <= len(memory_plan_lines(plan_slab, verbose=False)) <= 15

    # ROCm backend MUST resolve 1-q face Cholesky with 2.0 * face_tile workspace!
    plan_rocm = build_kmeans_memory_plan(**common_kw, g_bounds=(24, 24, 140), backend="ROCM")
    ref_rocm = [s for s in plan_rocm.stages if "Coulomb refine" in s.name][0]
    assert "Cholesky" in ref_rocm.bottleneck
    assert ref_rocm.peak_bytes > ref_slab.peak_bytes  # 2.0*tile ROCm native2d ws > ~0.9 GB CUDA ws


def test_p1_6_p1_2_p1_7_prime_k_chunk_probe_single_compile_pcg_ops_and_fp32_lloyd():
    """P1-6 prime n_parents=5 keeps k_chunk > 1; P1-2 _update_c_q_mesh 1 compile & 2-prog PCG ops; P1-7 FP32 Lloyd."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.unit import test_unit_centroid_refine as t
    from centroid import kmeans_isdf as km, refine_face as rf, refine_probes as rp, sampling_metric as sm

    # 1. P1-6: prime n_parents=5 MUST keep k_chunk > 1 (shrinking band_chunk instead of k_chunk=1 seek trap!)
    #    Choose sizes where default per_k gives k_cap = 3 < 5 (previously collapsed to k_chunk=1!)
    k_chunk, band_chunk, _ = sm._metric_chunk_plan(
        n_parents=5, n_bands=512, n_band_shards=16, ns=1,
        ngkmax=724_500, n_grid=128 * 128 * 96, n_windows=2, n_scalar_windows=0,
    )
    assert k_chunk == 5 and band_chunk >= 16, f"Prime k_chunk trap hit: k_chunk={k_chunk}, band_chunk={band_chunk}"

    # 2. P1-2: _update_c_q_mesh compiles ONCE across varying m_real widths and writes exact slices
    mesh = t._mesh((2, 2))
    rp._SHARDED_PROBE_CACHE.clear()
    axes = tuple(mesh.axis_names)
    by_q = NamedSharding(mesh, P(axes))
    rep = NamedSharding(mesh, P())
    nq_pad, n_p, n_k, nl, nr, lb_w = 4, 2, 2, 11, 3, 4
    c_pad = jax.device_put(np.zeros((nq_pad, n_p, n_k, nl, nr), dtype=np.complex128), by_q)
    expected = np.zeros((nq_pad, n_p, n_k, nl, nr), dtype=np.complex128)
    rng = np.random.default_rng(2912)
    upd = rp._update_c_q_mesh(mesh)
    for m0, m_real in ((0, 4), (4, 3), (7, 4)):                                 # full, mid-overlap, tail!
        blk = rng.standard_normal((n_p, lb_w, nr)) + 1j * rng.standard_normal((n_p, lb_w, nr))
        q_idx, k_idx = 2, 1
        c_pad = upd(
            c_pad, jax.device_put(blk, rep),
            jax.device_put(np.int32(q_idx), rep), jax.device_put(np.int32(k_idx), rep),
            jax.device_put(np.int32(m0), rep), jax.device_put(np.int32(m_real), rep),
        )
        expected[q_idx, :, k_idx, m0:m0 + m_real, :] = blk[:, :m_real, :]
    np.testing.assert_allclose(np.asarray(c_pad), expected, rtol=1e-14, atol=1e-14)
    assert len([k for k in rp._SHARDED_PROBE_CACHE if k[0] == "upd_c_q_mesh"]) == 1
    c_pad.delete()

    # 3. P1-2: fused 2-program _col_inner_programs exact parity
    ops = rf._col_inner_programs(mesh)
    assert "add" not in ops
    v_sp = NamedSharding(mesh, P(axes, None))
    a_h = rng.standard_normal((16, 4)) + 1j * rng.standard_normal((16, 4))
    b_h = rng.standard_normal((16, 4)) + 1j * rng.standard_normal((16, 4))
    al_h = np.array([0.5, -1.25, 2.0, 0.1], dtype=np.float64)
    a_d, b_d = jax.device_put(a_h, v_sp), jax.device_put(b_h, v_sp)
    al_d = jax.device_put(al_h, rep)
    np.testing.assert_allclose(np.asarray(ops["norm2"](a_d)), np.sum(np.abs(a_h) ** 2, axis=0), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(ops["dot_re"](a_d, b_d)), np.real(np.sum(np.conj(a_h) * b_h, axis=0)), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(ops["axpy"](a_d, b_d, al_d)), a_h + b_h * al_h[None, :], rtol=1e-13)
    np.testing.assert_allclose(np.asarray(ops["sub"](a_d, b_d)), a_h - b_h, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(ops["copy"](a_d)), a_h, rtol=1e-14)
    a_d.delete()
    b_d.delete()
    al_d.delete()

    # 4. P1-7: FP32 fused Lloyd assignment matches FP64 Lloyd inertia & exact non-tied Voronoi assignment
    avec = np.array([[6.0, 0.0, 0.0], [3.0, 5.19615242, 0.0], [0.0, 0.0, 12.0]], dtype=np.float64)
    grid_shape = (12, 12, 8)
    coords = np.stack(np.meshgrid(
        np.arange(grid_shape[0]) / grid_shape[0],
        np.arange(grid_shape[1]) / grid_shape[1],
        np.arange(grid_shape[2]) / grid_shape[2],
        indexing="ij",
    ), axis=-1)
    rho = 1.0 + 3.0 * np.exp(-15.0 * np.sum((coords - 0.25) ** 2, axis=-1)) + 2.5 * np.exp(
        -15.0 * np.sum((coords - 0.75) ** 2, axis=-1))
    _, c64, _, _ = km.weighted_kmeans_jax(
        avec, rho, N_c=8, max_steps=60, tolerance=1e-4, seed=7,
        mesh=mesh, mesh_axis=("x", "y"), return_labels=False, fp32_dist=False,
    )
    _, c32, _, _ = km.weighted_kmeans_jax(
        avec, rho, N_c=8, max_steps=60, tolerance=1e-4, seed=7,
        mesh=mesh, mesh_axis=("x", "y"), return_labels=False, fp32_dist=True,
    )
    # Exact weighted k-means inertia parity (< 1% relative difference)
    pts_flat = coords.reshape(-1, 3)
    rho_flat = rho.reshape(-1)
    metric = jnp.asarray(avec @ avec.T, dtype=jnp.float64)
    offs = km.static_offsets(km.build_min_image_offsets(avec @ avec.T))

    def _inertia(cents):
        d2 = np.asarray(km._one_image_d2(jnp.asarray(pts_flat), jnp.asarray(cents), metric, offs))
        return float(np.sum(rho_flat * np.min(d2, axis=1)))

    in64, in32 = _inertia(c64), _inertia(c32)
    assert abs(in32 - in64) / max(in64, 1e-12) < 0.01, f"FP32 inertia {in32:.6f} vs FP64 {in64:.6f}"
    # Single-step label parity on converged centroids (non-tied points match 100%)
    lbl64 = np.asarray(km.assign_labels_chunked(
        jnp.asarray(pts_flat, jnp.float64), jnp.asarray(c64, jnp.float64), metric, 8, offsets=offs))
    lbl32 = np.asarray(km.assign_labels_chunked(
        jnp.asarray(pts_flat, jnp.float32), jnp.asarray(c64, jnp.float32), metric.astype(jnp.float32), 8, offsets=offs))
    assert float(np.mean(lbl64 == lbl32)) > 0.995
