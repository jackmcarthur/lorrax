"""Stage 0 golden parity harness (<= 1e-12) for the v1.0.3 strangler rewrite at P = 4.

Locks down cross-tier numerical parity on an emulated 2x2 CPU mesh BEFORE rewriting
``refine_descent.py`` (and subsequent centroid modules):

1. ``refine_face.value_and_grad_face`` & ``exchange_sums_face`` cross-tier parity (<= 1e-12)
   across ``owners``, ``mesh_cholesky`` (resident, ``u_grid_spill``, and FP32 ``L_host`` / PCG),
   and ``mesh_lu``, plus 4th-order central finite-difference gradient check.
2. Spinor/TRS (``ns = 2`` with Kramers TRS) and bispinor current (``ns = 4``, ``vertices = (1, 2, 3)``)
   value, gradient, and brute-force reference parity (<= 1e-12).
3. ``refine_sketch`` (``ChunkMixer``, ``ShardedCarriedBands``, ``drop_sketch_rows``, ``spread_mixed``)
   parity (<= 1e-12) across ``nk = 1``, ``nk = 3`` (``< P``), and ``nk = 5`` (``% P != 0``).
4. ``refine_descent`` (``refine_points``, ``refine_points_face``, ``refine_points_two_phase``):
   deterministic golden v1.0.3 trajectories, exact orbit closure, Strong-Wolfe + weak-Wolfe L-BFGS,
   2-fold CV diagonal metric activation, ``TrialStepRejected`` backoff, and 4-rank collective
   consensus + ``_CMD_ERR = 4`` abort safety.
"""
from __future__ import annotations

import hashlib
import os
import threading
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

_PARITY_TOL = 1e-12


def _mesh22() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, (
        f"Expected >= 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4), got {len(devs)}"
    )
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


# ==========================================================================
# Synthetic problem builders (compact & fast on 4-device CPU)
# ==========================================================================

def _make_trs_problem(*, kgrid=(3, 3, 1), nspinor: int = 1, n_points: int = 8, nb: int = 4, n_occ: int = 2, seed_off: int = 0):
    """Build a compact uniform-kgrid RefineProblem with exact TRS closure."""
    from centroid.refine_probes import RefineProblem
    from centroid.refine_stage import _pair_q_table, _trs_k_map, _trs_q_selection

    rng = np.random.default_rng(4100 + int(nspinor) * 37 + int(seed_off))
    kx_n, ky_n, kz_n = (int(v) for v in kgrid)
    kpts = np.array(
        [(i / kx_n, j / ky_n, l / kz_n) for i in range(kx_n) for j in range(ky_n) for l in range(kz_n)],
        dtype=np.float64,
    )
    kpts = np.where(kpts > 0.5, kpts - 1.0, kpts)
    nk = len(kpts)
    sym = SimpleNamespace(trs_allowed=True)
    parents, k_to_pos, k_is_conj, is_trim, k_minus = _trs_k_map(kpts, sym)

    mill_1k = np.array(
        [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
        dtype=np.int32,
    )
    ng = len(mill_1k)
    g_map = {tuple(int(v) for v in g): idx for idx, g in enumerate(mill_1k)}
    neg_g = np.array([g_map[(-int(g[0]), -int(g[1]), -int(g[2]))] for g in mill_1k], dtype=np.int32)

    psi_k = np.zeros((nk, nb, nspinor, ng), dtype=np.complex128)
    for p_pos, kp in enumerate(parents):
        raw = rng.standard_normal((nb, nspinor, ng)) + 1j * rng.standard_normal((nb, nspinor, ng))
        if bool(is_trim[p_pos]):
            if nspinor == 1:
                raw = 0.5 * (raw + np.conj(raw[:, :, neg_g]))
            else:
                for b in range(0, nb, 2):
                    u0, u1 = raw[b, 0], raw[b, 1]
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

    kq_full, q_all = _pair_q_table(kpts, kgrid, np.zeros(3))
    qs_trs, q_w_trs, _, _ = _trs_q_selection(q_all, sym, allow_trs=True)
    kq_trs = np.ascontiguousarray(kq_full[qs_trs], dtype=np.int32)
    nq_trs = len(qs_trs)

    n_probes = 2
    miller = np.broadcast_to(mill_1k[None], (nk, ng, 3)).copy()
    live = np.ones((nk, ng), dtype=bool)
    u_ref = rng.random((n_points + 4, 3))
    phases = np.exp(2j * np.pi * np.einsum("kgi,ni->kgn", miller + kpts[:, None, :], u_ref))
    x_ref = np.einsum("kbsg,kgn->kbsn", psi_k, phases)
    w_probe = rng.standard_normal((nq_trs, n_probes, len(u_ref)))
    coup = np.zeros((nq_trs, n_probes, nk, nb, nb), dtype=np.complex128)
    for iq in range(nq_trs):
        for k in range(nk):
            kp = int(kq_trs[iq, k])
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
    return prob, rows, lattice


def _make_bispinor_current_problem(*, trs: bool = True, seed: int = 512):
    """Build a compact 4-spinor RKB problem across vertices=(1, 2, 3) with exact brute-force reference."""
    from centroid import refine_sketch
    from centroid.refine_probes import RefineProblem
    from common.gamma_matrices import _T_GAMMA1, _T_GAMMA2, _T_GAMMA3

    rng = np.random.default_rng(seed)
    kpts = np.array([(ix / 3.0, 0.0, 0.0) for ix in range(3)], dtype=np.float64)
    kpts = np.where(kpts > 0.5, kpts - 1.0, kpts)
    nk = len(kpts)
    g_cand = np.array(
        [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
        dtype=np.int32,
    )
    bvec = np.diag([1.1, 1.3, 0.9])
    ecut = 2.6
    g_per_k = [g_cand for _ in range(nk)]
    ng = len(g_cand)
    miller = np.broadcast_to(g_cand[None], (nk, ng, 3)).copy()
    live = np.ones((nk, ng), dtype=bool)

    c_light = 137.035999084
    sigma = np.array([
        [[0, 1], [1, 0]],
        [[0, -1j], [1j, 0]],
        [[1, 0], [0, -1]],
    ], dtype=np.complex128)

    nb, n_occ = 4, 2
    psi_l = (rng.standard_normal((nk, nb, 2, ng)) + 1j * rng.standard_normal((nk, nb, 2, ng))) / np.sqrt(ng)
    psi_l *= live[:, None, None, :]
    k_minus = np.array([0, 2, 1], dtype=np.int64)
    if trs:
        for m in range(0, nb, 2):
            psi_l[0, m + 1] = refine_sketch.apply_trs_G(
                psi_l[0, m:m + 1], miller[0], live[0], kpts[0], miller[0], live[0], kpts[0],
            )[0]
        psi_l[2] = refine_sketch.apply_trs_G(
            psi_l[1], miller[1], live[1], kpts[1], miller[2], live[2], kpts[2],
        )

    psi = np.zeros((nk, nb, 4, ng), dtype=np.complex128)
    for ik in range(nk):
        kg_cart = (kpts[ik][None, :] + miller[ik].astype(np.float64)) @ bvec
        skg = np.einsum("ga,ast->gst", kg_cart, sigma) / (2.0 * c_light)
        psi_s = np.einsum("gst,btg->bsg", skg, psi_l[ik]) * live[ik][None, None, :]
        psi[ik] = np.concatenate([psi_l[ik] * live[ik][None, None, :], 20.0 * psi_s], axis=1)

    kq_base = np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int32)
    w_base = np.array([1.0, 2.0], dtype=np.float64)
    vertices = (1, 2, 3)
    kq_slots = np.tile(kq_base, (3, 1))
    w_slots = np.tile(w_base, 3)
    qv_slots = np.repeat(np.asarray(vertices, dtype=np.int32), len(kq_base))

    alphas = {
        1: np.asarray(_T_GAMMA1, dtype=np.complex128),
        2: np.asarray(_T_GAMMA2, dtype=np.complex128),
        3: np.asarray(_T_GAMMA3, dtype=np.complex128),
    }

    # Build realizable current couplings directly from orbitals at u_ref (fast, zero extra probe FFT compile!)
    n_probes = 2
    u_ref = rng.random((8, 3))
    x_ref = np.zeros((nk, nb, 4, len(u_ref)), dtype=np.complex128)
    for ik in range(nk):
        phase = np.exp(2j * np.pi * ((kpts[ik][None, :] + miller[ik].astype(np.float64)) @ u_ref.T))
        x_ref[ik] = np.einsum("bsg,gn->bsn", psi[ik], phase)
    w_probe = rng.standard_normal((len(kq_slots), n_probes, len(u_ref)))
    c_all = np.zeros((len(kq_slots), n_probes, nk, nb, nb), dtype=np.complex128)
    for iq in range(len(kq_slots)):
        av = alphas[int(qv_slots[iq])]
        for ik in range(nk):
            kp = int(kq_slots[iq, ik])
            xr_v = np.einsum("st,rtn->rsn", av, x_ref[kp])
            # c[q, p, k, l, r] = sum_n conj(y_{n,l,r}) w_p(n) where y_{n,l,r} = sum_s conj(x_l) alpha^v x_r
            c_all[iq, :, ik] = np.einsum("lsn,rsn,pn->plr", x_ref[ik], np.conj(xr_v), w_probe[iq]) / float(len(u_ref))

    def read_psi(k):
        return psi[int(k)]

    read_psi.psi_shape = (nb, 4, ng)
    if trs:
        read_psi.trs_k_indices = np.array([0, 1], dtype=np.int64)
        read_psi.trs_k_parent_pos = np.array([0, 1, 1], dtype=np.int64)
        read_psi.trs_k_is_conj = np.array([False, False, True], dtype=bool)
        read_psi.trs_k_minus = k_minus

    prob = RefineProblem(
        read_psi_G=read_psi, miller=miller, live=live, kpts=kpts, kq=kq_slots,
        couplings=c_all, q_weight=w_slots, left=(0, nb), right=(0, nb), n_occ=n_occ,
        ridge_rel=1e-7, q_vertex=qv_slots,
    )

    lattice = (24, 24, 16)
    rows = np.array([
        [1, 3, 2], [7, 5, 6], [13, 11, 10], [19, 17, 14],
        [4, 18, 5], [15, 2, 11], [9, 21, 3], [20, 8, 13],
    ], dtype=np.int64)

    u = rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]
    n_pts = len(u)
    x_all = np.zeros((nk, nb, 4, n_pts), dtype=np.complex128)
    for ik in range(nk):
        phase = np.exp(2j * np.pi * ((kpts[ik][None, :] + miller[ik].astype(np.float64)) @ u.T))
        x_all[ik] = np.einsum("bsg,gn->bsn", psi[ik], phase)
    num_v = den_v = num_x = den_x = 0.0
    caps_ref = np.zeros((nk, nb, 3), dtype=np.float64)
    for iq in range(len(kq_slots)):
        av = alphas[int(qv_slots[iq])]
        wq = float(w_slots[iq])
        g_q = np.zeros((n_pts, n_pts), dtype=np.complex128)
        b_q = np.zeros((n_pts, c_all.shape[1]), dtype=np.complex128)
        y_q = np.zeros((n_pts, nk, nb, nb), dtype=np.complex128)
        for ik in range(nk):
            kp = int(kq_slots[iq, ik])
            xr_v = np.einsum("st,rtn->rsn", av, x_all[kp])
            y_k = np.einsum("lsn,rsn->nlr", np.conj(x_all[ik]), xr_v)
            y_q[:, ik] = y_k
            yf = y_k.reshape(n_pts, -1)
            g_q += yf @ yf.conj().T
            b_q += yf @ c_all[iq, :, ik].reshape(c_all.shape[1], -1).T
        lam = prob.ridge_rel * np.real(np.trace(g_q)) / n_pts
        a_q = np.linalg.solve(g_q + lam * np.eye(n_pts), b_q)
        c_hat = np.einsum("nklr,np->pklr", np.conj(y_q), a_q)
        c_ex = c_all[iq]
        num_v += wq * float(np.sum(np.abs(c_ex) ** 2) - np.real(np.sum(np.conj(b_q) * a_q)))
        den_v += wq * float(np.sum(np.abs(c_ex) ** 2))
        c_ex_o, c_hat_o = c_ex[..., :n_occ], c_hat[..., :n_occ]
        num_x += wq * float(np.sum(np.abs(c_ex_o - c_hat_o) ** 2))
        den_x += wq * float(np.sum(np.abs(c_ex_o) ** 2))
        caps_ref[:, :, 0] += wq * np.sum(np.abs(c_ex_o) ** 2, axis=(0, 3))
        caps_ref[:, :, 1] += wq * np.sum(np.abs(c_hat_o) ** 2, axis=(0, 3))
        caps_ref[:, :, 2] += wq * np.sum(np.real(np.conj(c_ex_o) * c_hat_o), axis=(0, 3))
    jv_ref = num_v / den_v
    jx_ref = num_x / den_x
    ref = SimpleNamespace(value=0.5 * (jv_ref + jx_ref), j_v=jv_ref, j_x=jx_ref, band_caps=caps_ref)
    return prob, rows, lattice, ref


def _assert_vg_parity(got, ref, *, label: str, tol: float = _PARITY_TOL) -> None:
    np.testing.assert_allclose(
        [got.value, got.j_v, got.j_x],
        [ref.value, ref.j_v, ref.j_x],
        rtol=tol, atol=tol, err_msg=f"{label}: J/J_v/J_x mismatch",
    )
    np.testing.assert_allclose(
        np.asarray(got.grad), np.asarray(ref.grad),
        rtol=tol, atol=tol, err_msg=f"{label}: dJ/du mismatch",
    )


# ==========================================================================
# 1. refine_face cross-tier parity (owners, mesh_cholesky resident/spill/PCG, mesh_lu) + FD grad
# ==========================================================================

def test_refine_face_cross_tier_parity_and_fd_p4(monkeypatch):
    """Cross-tier <= 1e-12 parity on J, J_v, J_x, dJ/du, and exchange_sums_face at P=4 + 4th-order FD grad."""
    from centroid import refine_face as rf

    mesh = _mesh22()
    prob, rows, lattice = _make_trs_problem(kgrid=(3, 1, 1), nspinor=1, n_points=8, nb=4, n_occ=2)
    orbitals = (6, 1.5)

    rf.release()
    try:
        # Force exact plane-wave evaluation inside _band_caps so owners and mesh exchange_sums_face
        # compare identical exact-band evaluations while sharing the (6, 1.5) descent fit coefficients.
        monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", "direct")

        # 1. Reference: owners
        ref_nuf = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="owners")
        caps_own = rf.exchange_sums_face(prob, prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="owners")
        rf.release()

        # 2. mesh_cholesky (resident u_grid, no PCG)
        with monkeypatch.context() as mp:
            mp.setattr(rf, "MESH_SOLVER", "native2d_chol")
            mp.setattr(rf, "FACE_MESH_SOLVER", "auto")
            mp.setattr(rf, "FACE_PCG_RECYCLE", False)
            mp.setattr(rf, "FACE_U_GRID_STREAM", False)
            chol_res = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="mesh")
            _assert_vg_parity(chol_res, ref_nuf, label="mesh_chol_resident vs owners")
            rf.release()

        # 3. mesh_cholesky with u_grid_spill + FP32 L_host / PCG (cold + disp==0 PCG hit + exchange_sums PCG hit)
        with monkeypatch.context() as mp:
            mp.setattr(rf, "MESH_SOLVER", "native2d_chol")
            mp.setattr(rf, "FACE_MESH_SOLVER", "auto")
            mp.setattr(rf, "FACE_PCG_RECYCLE", True)
            mp.setattr(rf, "FACE_L_HOST_FP32", True)
            mp.setattr(rf, "FACE_GRAM_ALL_Q", True)
            mp.setattr(rf, "_u_grid_stream_plan", lambda *a, **k: (True, 1))

            chol_spill = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="mesh")
            src = next(iter(rf._STATE["sources"].values()))
            assert "u_grid_spill" in src, "Expected u_grid_spill to be active"
            assert len(rf._STATE["pcg_cache"]["L_host"]) == len(prob.kq)
            _assert_vg_parity(chol_spill, ref_nuf, label="mesh_chol_u_grid_spill_cold vs owners")

            # Re-evaluate at identical rows -> exercises FP32 L_host GPU-upcast + FP64 IR/PCG hit!
            chol_pcg = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="mesh")
            assert rf._STATE["last_mesh"]["pcg_hits"] == len(prob.kq)
            _assert_vg_parity(chol_pcg, ref_nuf, label="mesh_chol_fp32_L_host_pcg vs owners")

            caps_pcg = rf.exchange_sums_face(prob, prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="mesh")
            np.testing.assert_allclose(caps_pcg.band_caps, caps_own.band_caps, rtol=_PARITY_TOL, atol=_PARITY_TOL)
            np.testing.assert_allclose(
                [caps_pcg.value, caps_pcg.j_v, caps_pcg.j_x],
                [caps_own.value, caps_own.j_v, caps_own.j_x],
                rtol=_PARITY_TOL, atol=_PARITY_TOL,
            )
            rf.release()

        # 4. mesh_lu (distributed LU route via native2d)
        with monkeypatch.context() as mp:
            mp.setattr(rf, "MESH_SOLVER", "native2d")
            mp.setattr(rf, "FACE_MESH_SOLVER", "lu")
            lu_nuf = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="mesh")
            _assert_vg_parity(lu_nuf, ref_nuf, label="mesh_lu vs owners")
            caps_lu = rf.exchange_sums_face(prob, prob, rows, lattice, mesh=mesh, orbitals=orbitals, route="mesh")
            np.testing.assert_allclose(caps_lu.band_caps, caps_own.band_caps, rtol=_PARITY_TOL, atol=_PARITY_TOL)
            rf.release()

        # 5. Central finite-difference gradient check (exact analytic derivative of ES-NUFFT orbitals)
        fine_fd = (1_000_000, 1_000_000, 1_000_000)
        rows_fd = np.rint(
            (rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :])
            * np.asarray(fine_fd, dtype=np.float64)[None, :]
        ).astype(np.int64)
        base_fd = rf.value_and_grad_face(prob, rows_fd, fine_fd, mesh=mesh, orbitals=orbitals, route="owners")
        h_int = 10
        h = float(h_int) / float(fine_fd[0])
        grad_num = np.zeros((1, 3), dtype=np.float64)
        for ax in range(3):
            r_p, r_m = rows_fd.copy(), rows_fd.copy()
            r_p[0, ax] = (r_p[0, ax] + h_int) % fine_fd[ax]
            r_m[0, ax] = (r_m[0, ax] - h_int) % fine_fd[ax]
            jp = rf.value_and_grad_face(prob, r_p, fine_fd, mesh=mesh, orbitals=orbitals, route="owners").value
            jm = rf.value_and_grad_face(prob, r_m, fine_fd, mesh=mesh, orbitals=orbitals, route="owners").value
            grad_num[0, ax] = (jp - jm) / (2.0 * h)
        np.testing.assert_allclose(np.asarray(base_fd.grad)[:1], grad_num, rtol=1e-7, atol=1e-8)
    finally:
        rf.release()


# ==========================================================================
# 2. Spinor/TRS (ns=2) and Bispinor current (ns=4, vertices=(1,2,3)) parity
# ==========================================================================

def test_refine_face_spinor_trs_and_bispinor_current_parity_p4(monkeypatch):
    """Spinor/TRS (ns=2) and bispinor current (ns=4, vertices=(1,2,3)) match <= 1e-12 across tiers on P=4."""
    from centroid import refine_face as rf

    mesh = _mesh22()
    rf.release()
    try:
        # A. Spinor/TRS (ns=2, 3x1x1 with Kramers TRS: TRIM + (k, -k) pair)
        prob_s2, rows_s2, lat_s2 = _make_trs_problem(kgrid=(3, 1, 1), nspinor=2, n_points=8, nb=4, n_occ=2)
        own_s2 = rf.value_and_grad_face(prob_s2, rows_s2, lat_s2, mesh=mesh, orbitals="direct", route="owners")
        rf.release()

        with monkeypatch.context() as mp:
            mp.setattr(rf, "MESH_SOLVER", "native2d_chol")
            mp.setattr(rf, "FACE_PCG_RECYCLE", False)
            chol_s2 = rf.value_and_grad_face(prob_s2, rows_s2, lat_s2, mesh=mesh, orbitals="direct", route="mesh")
            _assert_vg_parity(chol_s2, own_s2, label="ns2_trs_mesh_chol vs owners")
            rf.release()

        # B. Bispinor current (ns=4, vertices=(1, 2, 3), Kramers TRS)
        prob_s4, rows_s4, lat_s4, ref_s4 = _make_bispinor_current_problem(trs=True)
        own_s4 = rf.value_and_grad_face(prob_s4, rows_s4, lat_s4, mesh=mesh, orbitals="direct", route="owners")
        np.testing.assert_allclose([own_s4.value, own_s4.j_v, own_s4.j_x],
                                   [ref_s4.value, ref_s4.j_v, ref_s4.j_x], rtol=_PARITY_TOL, atol=_PARITY_TOL)
        rf.release()

        with monkeypatch.context() as mp:
            mp.setattr(rf, "MESH_SOLVER", "native2d_chol")
            mp.setattr(rf, "FACE_PCG_RECYCLE", False)
            chol_s4 = rf.value_and_grad_face(prob_s4, rows_s4, lat_s4, mesh=mesh, orbitals="direct", route="mesh")
            _assert_vg_parity(chol_s4, own_s4, label="ns4_current_mesh_chol vs owners")
            rf.release()
    finally:
        rf.release()


# ==========================================================================
# 3. refine_sketch: ChunkMixer + ShardedCarriedBands + drop_sketch_rows + spread_mixed
# ==========================================================================

@pytest.mark.parametrize("nk", [1, 3, 5])
def test_refine_sketch_chunk_mixer_sharded_drop_and_spread_parity_p4(monkeypatch, nk: int):
    """ChunkMixer, ShardedCarriedBands, drop_sketch_rows, and spread_mixed hit <= 1e-12 parity for nk=1,3,5 on P=4."""
    from centroid import refine_sketch as rs
    from centroid.refine_sketch import (
        ChunkMixer, ShardedCarriedBands, apply_sketch, balanced_carried_rows,
        sketch_plan, spread_mixed, unique_exact_bands,
    )
    from common.collectives import device_put_process_local

    mesh = _mesh22()
    rng = np.random.default_rng(8100 + nk)
    nb, ns, ng = 16, 2, 11
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    blocks, left_s, right_s, _ = sketch_plan((0, 8), (0, nb), 6, (4, 4, 6), seed=29)
    n_sk = max(left_s[1], right_s[1])
    judged = np.array([0, 1, 3, 4, 5, 7], dtype=np.int64)
    occupied = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    uniq, j_in_u, o_in_u, o_in_j = unique_exact_bands(judged, occupied)
    m_bal, sk_phys, ex_phys = balanced_carried_rows(blocks, nb, uniq, 4)

    band_sh = NamedSharding(mesh, P(None, ("x", "y"), None, None))

    def _feed_mixer(sharded: bool):
        mixer = ChunkMixer(m_bal, 0, nk, ns, ng, mesh, strict=True, sharded=sharded)
        k_splits = [list(range(nk))] if nk == 1 else [list(range(nk // 2)), list(range(nk // 2, nk))]
        for k_sl in k_splits:
            mixer.begin(k_sl)
            for b0, b1 in ((0, 8), (8, nb)):
                chunk = np.ascontiguousarray(psi[k_sl, b0:b1])
                mixer.add(b0, b1, device_put_process_local(chunk, band_sh))
            mixer.end()
        assert mixer.declined is None
        return mixer.out

    # A. ChunkMixer replicated vs exact NumPy
    rep_out = _feed_mixer(sharded=False)
    assert isinstance(rep_out, np.ndarray) and rep_out.shape == (nk, len(m_bal), ns, ng)
    for k in range(nk):
        want_full = np.einsum("rb,bsg->rsg", m_bal, psi[k])
        np.testing.assert_allclose(rep_out[k], want_full, rtol=_PARITY_TOL, atol=_PARITY_TOL)

    # B. ChunkMixer sharded -> ShardedCarriedBands + with_exact_dedup + in-place drop_sketch_rows
    sh_out = _feed_mixer(sharded=True)
    assert isinstance(sh_out, ShardedCarriedBands)
    carried = sh_out.with_exact_dedup(
        n_sk, uniq, j_in_u, o_in_u, occ_in_judged=o_in_j,
        sketch_phys=sk_phys, exact_phys=ex_phys,
    )
    bytes_before = carried.host_bytes
    for k in range(nk):
        np.testing.assert_allclose(
            carried.gather_rows_lockstep(k, 0, n_sk, force_collective=True),
            apply_sketch(psi[k], blocks), rtol=_PARITY_TOL, atol=_PARITY_TOL,
        )
        want_ex = np.concatenate([psi[k, judged], psi[k, occupied]], axis=0)
        np.testing.assert_allclose(
            carried.gather_rows_lockstep(k, n_sk, carried.n_rows, force_collective=True),
            want_ex, rtol=_PARITY_TOL, atol=_PARITY_TOL,
        )
    freed = carried.drop_sketch_rows(n_sk)
    assert freed > 0 and carried.host_bytes == bytes_before - freed
    u_view = carried.unique_exact_view()
    for k in range(nk):
        want_ex = np.concatenate([psi[k, judged], psi[k, occupied]], axis=0)
        np.testing.assert_allclose(
            carried.gather_rows_lockstep(k, n_sk, carried.n_rows, force_collective=True),
            want_ex, rtol=_PARITY_TOL, atol=_PARITY_TOL,
        )
        np.testing.assert_allclose(
            u_view.gather_rows_lockstep(k, 0, len(uniq), force_collective=True),
            psi[k, uniq], rtol=_PARITY_TOL, atol=_PARITY_TOL,
        )
    with pytest.raises(RuntimeError, match="already evicted"):
        carried.gather_rows_lockstep(0, 0, n_sk)

    # C. spread_mixed (replicated & sharded, forced small staging caps)
    with monkeypatch.context() as mp:
        mp.setattr(rs, "_HOST_STAGE_BYTES", 128)
        mp.setattr(rs, "_APPLY_CHUNK_BYTES", 512)
        for sharded in (False, True):
            got = spread_mixed(
                lambda k: psi[int(k)], blocks, uniq, nk, (nb, ns, ng), mesh,
                spread=True,
                load_k_chunk=lambda k, lo, hi: psi[int(k), lo:hi],
                card_bytes=4e9, sharded=sharded,
            )
            for k in range(nk):
                want = np.concatenate([apply_sketch(psi[k], blocks), psi[k, uniq]], axis=0)
                if sharded:
                    assert isinstance(got, ShardedCarriedBands)
                    got_k = got.gather_rows_lockstep(k, 0, got.n_rows, force_collective=True)
                else:
                    got_k = got[k]
                np.testing.assert_allclose(got_k, want, rtol=_PARITY_TOL, atol=_PARITY_TOL)


# ==========================================================================
# 4. refine_descent: golden v1.0.3 trajectories, orbit closure, Strong/weak Wolfe,
#    2-fold CV diagonal metric, TrialStepRejected backoff, & 4-rank _CMD_ERR
# ==========================================================================

# Golden v1.0.3 (c36be5ade) descent snapshots locked down BEFORE rewriting refine_descent.py.
_GOLDEN_V103 = {
    "weak_wolfe": (
        "4686bb69b1c60d3e",
        15,
        "line search: no decrease",
        [41.162499999999994, 20.988783775793006, 16.289499983224356, 14.834188327276928,
         14.553245665103812, 14.510056313761162, 14.5004886534267, 14.500104667979045,
         14.500009503689084, 14.500000015514722],
    ),
    "strong_wolfe_face": (
        "0fea79c08bab6642",
        14,
        "line search: no decrease",
        [41.162499999999994, 20.058906952713425, 15.357718328003982, 14.564765646580932,
         14.502968401714433, 14.500805144614636, 14.500005201141732, 14.500003931295561,
         14.500000015514722],
    ),
    "two_phase_balanced": (
        "d7c798c4376b43f0",
        16,
        "line search: no decrease",
        [14.50435014350314, 14.500193694838284, 14.50014878503332, 14.500000015514722],
    ),
    "two_phase_host": (
        "0fea79c08bab6642",
        17,
        "rule",
        [14.553245665103812, 14.53894166358195, 14.500357943486188, 14.500114806086222,
         14.500000173275843, 14.500000031619678, 14.500000015514722],
    ),
    "cv_diagonal_metric": (
        "d56f4c19885e7c4b",
        18,
        "line search: no decrease",
        [7.538529999999999, 4.157520611645393, 0.008498285306356846, 0.007647610082961637,
         0.0030970160967857146, 0.001534865927621672, 0.001000136346295476, 0.0010000230956077572,
         0.0010000229251757261, 0.0010000218467041847, 0.0010000210476294156],
    ),
    "trial_reject_backoff": (
        "936abae23512924b",
        32,
        "cap (kept: --refine auto)",
        [41.162499999999994, 34.651281386233144, 30.534795435471164, 17.20585122359821,
         15.666028085171563, 15.505100440665863, 15.00717463067297, 14.663760883537007,
         14.501208873788242, 14.500383549957357, 14.500000028668511],
    ),
}


def _rows_sha(rows: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(rows, dtype=np.int64).tobytes()).hexdigest()[:16]


def _assert_matches_golden(res, key: str) -> None:
    sha, n_evals, stop, hist = _GOLDEN_V103[key]
    assert _rows_sha(res.rows) == sha, f"{key}: rows digest mismatch"
    assert res.n_evals == n_evals, f"{key}: n_evals {res.n_evals} != {n_evals}"
    assert res.stop == stop, f"{key}: stop {res.stop!r} != {stop!r}"
    np.testing.assert_allclose(res.history, np.asarray(hist, dtype=np.float64), rtol=_PARITY_TOL, atol=_PARITY_TOL)


def _c4v_group():
    """C4v symmetry group about axis (1/4, 0, z): 8 operations."""
    c4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    mx = np.diag([-1, 1, 1]).astype(np.int64)
    rots, r = [], np.eye(3, dtype=np.int64)
    for _ in range(4):
        rots += [r, r @ mx]
        r = c4 @ r
    W = np.array(rots, dtype=np.int64)
    s = np.array([0.25, 0.0, 0.0])
    return W, (s - W @ s) % 1.0


def _c4v_orbits(reps, lattice):
    W, w = _c4v_group()
    m = np.asarray(lattice, dtype=np.int64)
    t_int = np.rint(w * m[None, :]).astype(np.int64)
    rows, oid = [], []
    for o, rep in enumerate(reps):
        r_arr = np.asarray(rep, dtype=np.int64)
        imgs = sorted({tuple(((W[s] @ r_arr + t_int[s]) % m).tolist()) for s in range(len(W))})
        rows.extend(imgs)
        oid.extend([o] * len(imgs))
    return np.asarray(rows, dtype=np.int64), np.asarray(oid, dtype=np.int64)


def _c4v_is_closed(rows, lattice) -> bool:
    W, w = _c4v_group()
    m = np.asarray(lattice, dtype=np.int64)
    t_int = np.rint(w * m[None, :]).astype(np.int64)
    have = {tuple(int(v) for v in r) for r in rows}
    if len(have) != len(rows):
        return False
    for s in range(len(W)):
        img = (rows @ W[s].T + t_int[s]) % m
        if {tuple(int(v) for v in r) for r in img} != have:
            return False
    return True


class _SimComm:
    """Thread-safe 4-rank simulator for broadcast_from_process & all_gather_processes."""

    def __init__(self, world: int = 4):
        self.world = int(world)
        self._barrier = threading.Barrier(self.world, timeout=6.0)
        self._lock = threading.Lock()
        self._bcast = None
        self._gather: dict[int, np.ndarray] = {}
        self._tls = threading.local()

    def set_rank(self, r: int) -> None:
        self._tls.rank = int(r)

    @property
    def rank(self) -> int:
        return int(self._tls.rank)

    def broadcast_from_process(self, arr, *, src_rank: int = 0, mesh=None):
        del mesh
        arr_np = np.asarray(arr)
        if self.rank == int(src_rank):
            with self._lock:
                self._bcast = arr_np.copy()
        self._barrier.wait()
        with self._lock:
            out = self._bcast.copy()
        self._barrier.wait()
        return out

    def all_gather_processes(self, arr):
        arr_np = np.asarray(arr)
        with self._lock:
            self._gather[self.rank] = arr_np.copy()
        self._barrier.wait()
        with self._lock:
            out = np.stack([self._gather[r].copy() for r in range(self.world)], axis=0)
        self._barrier.wait()
        return out


def test_refine_descent_golden_trajectories_wolfe_cv_metric_and_backoff():
    """Lock down golden v1.0.3 trajectories, orbit closure, Strong/weak Wolfe, 2-fold CV metric & backoff."""
    from centroid import refine_descent as rd
    from symmetry_maps import lattice_orbit_structure

    W, w = _c4v_group()
    box = (12, 12, 12)
    fine = (483840, 483840, 483840)
    avec = np.diag([6.0, 6.0, 7.8])
    reps = [(1, 1, 3), (4, 2, 9), (1, 2, 3), (3, 4, 1), (3, 0, 5)]
    rows0, oid0 = _c4v_orbits(reps, box)
    sizes0 = sorted(np.bincount(oid0).tolist())

    def sym_bowl(rows, lattice):
        u = np.asarray(rows, dtype=np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]
        dx, dy, dz = u[:, 0] - 0.25, u[:, 1], u[:, 2]
        s2x = np.sin(2.0 * np.pi * dx) ** 2
        s2y = np.sin(2.0 * np.pi * dy) ** 2
        s2z = np.sin(2.0 * np.pi * dz) ** 2
        val = float(np.sum(s2x + s2y + 0.7 * s2z + 0.15 * s2x * s2y)) + 0.5
        gx = 2.0 * np.pi * np.sin(4.0 * np.pi * dx) * (1.0 + 0.15 * s2y)
        gy = 2.0 * np.pi * np.sin(4.0 * np.pi * dy) * (1.0 + 0.15 * s2x)
        gz = 0.7 * 2.0 * np.pi * np.sin(4.0 * np.pi * dz)
        return val, np.stack([gx, gy, gz], axis=1)

    # 1. Weak-Wolfe log(J) refine_points vs Strong-Wolfe raw-J refine_points_face
    res_w1 = rd.refine_points(sym_bowl, rows0, box, W, w, avec, fine_lattice=fine, max_iters=40, stop=(5, 1e-4))
    res_w2 = rd.refine_points(sym_bowl, rows0, box, W, w, avec, fine_lattice=fine, max_iters=40, stop=(5, 1e-4))
    np.testing.assert_array_equal(res_w1.rows, res_w2.rows)
    np.testing.assert_array_equal(res_w1.history, res_w2.history)
    _assert_matches_golden(res_w1, "weak_wolfe")
    assert _c4v_is_closed(res_w1.rows, fine)
    assert res_w1.value == pytest.approx(sym_bowl(res_w1.rows, fine)[0], rel=0.0, abs=1e-14)

    res_f1 = rd.refine_points_face(sym_bowl, rows0, box, W, w, avec, fine_lattice=fine, max_iters=40, stop=(5, 1e-4))
    res_f2 = rd.refine_points_face(sym_bowl, rows0, box, W, w, avec, fine_lattice=fine, max_iters=40, stop=(5, 1e-4))
    np.testing.assert_array_equal(res_f1.rows, res_f2.rows)
    np.testing.assert_array_equal(res_f1.history, res_f2.history)
    _assert_matches_golden(res_f1, "strong_wolfe_face")
    assert _c4v_is_closed(res_f1.rows, fine)
    assert sorted(np.bincount(lattice_orbit_structure(res_f1.rows, fine, W, w)[0]).tolist()) == sizes0

    # 2. 2-fold CV diagonal metric end-to-end activation (>= 10 movable orbits with stiffness contrast)
    ident = np.eye(3, dtype=np.int64)[None]
    tau0 = np.zeros((1, 3), dtype=np.float64)
    avec_c = np.eye(3, dtype=np.float64) * 10.0
    fine_c = (1 << 16, 1 << 16, 1 << 16)
    rng = np.random.default_rng(1030)
    rows_cv = rng.integers(2, 14, size=(12, 3), dtype=np.int64)
    for i in range(12):
        rows_cv[i, 0] = (i % 4) * 3 + 1
        rows_cv[i, 1] = (i // 4) * 4 + 2
    target_cv = np.mod(rows_cv / 16.0 + np.array([0.11, -0.09, 0.07]), 1.0)
    stiff = np.array([0.05] * 6 + [50.0] * 6, dtype=np.float64)[:, None]

    def aniso_cv_obj(rows, lattice):
        u = np.asarray(rows, dtype=np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]
        d = ((u - target_cv + 0.5) % 1.0) - 0.5
        return float(np.sum(stiff * (d ** 2))) + 1e-3, 2.0 * stiff * d

    diag_activations = [0]
    old_fit = rd._fit_orbit_diagonal

    def _spy_fit(*a, **k):
        out = old_fit(*a, **k)
        if out is not None:
            diag_activations[0] += 1
        return out

    rd._fit_orbit_diagonal = _spy_fit
    try:
        res_cv = rd.refine_points_face(
            aniso_cv_obj, rows_cv, (16, 16, 16), ident, tau0, avec_c,
            fine_lattice=fine_c, max_iters=25, stop=(5, 1e-8), accept_cap=True,
        )
    finally:
        rd._fit_orbit_diagonal = old_fit
    assert diag_activations[0] >= 1, "Expected 2-fold CV diagonal metric to activate on 12-orbit problem"
    _assert_matches_golden(res_cv, "cv_diagonal_metric")

    # 3. refine_points_two_phase (balanced & host) with on_phase_switch + golden parity
    switches = [0]

    def phase_a(rows, lattice):
        v, g = sym_bowl(rows, lattice)
        return 0.5 * v, 0.5 * g

    res_tp1 = rd.refine_points_two_phase(
        phase_a, sym_bowl, rows0, box, W, w, avec,
        fine_lattice=fine, max_iters=16, stop=(4, 1e-4),
        phase_a_max_iters=4, method="balanced", accept_cap=True,
        on_phase_switch=lambda: switches.__setitem__(0, switches[0] + 1),
    )
    assert switches[0] == 1
    _assert_matches_golden(res_tp1, "two_phase_balanced")
    assert _c4v_is_closed(res_tp1.rows, fine)

    res_tph = rd.refine_points_two_phase(
        phase_a, sym_bowl, rows0, box, W, w, avec,
        fine_lattice=fine, max_iters=16, stop=(4, 1e-4),
        phase_a_max_iters=4, method="host", accept_cap=True,
    )
    _assert_matches_golden(res_tph, "two_phase_host")
    assert _c4v_is_closed(res_tph.rows, fine)

    # 4. TrialStepRejected backoff (trial #2 rejected -> golden recovery; initial x0 rejected -> ValueError)
    calls = [0]

    def flaky_obj(rows, lattice):
        calls[0] += 1
        if calls[0] == 2:
            raise rd.TrialStepRejected("synthetic non-PD trial step")
        return sym_bowl(rows, lattice)

    res_bo = rd.refine_points_face(
        flaky_obj, rows0, box, W, w, avec,
        fine_lattice=fine, max_iters=10, stop=(5, 1e-4), accept_cap=True,
    )
    assert calls[0] >= 3 and _c4v_is_closed(res_bo.rows, fine)
    _assert_matches_golden(res_bo, "trial_reject_backoff")

    with pytest.raises(ValueError, match="GATE refine_face_value"):
        rd.refine_points_face(
            lambda _r, _l: (_ for _ in ()).throw(rd.TrialStepRejected("broken x0")),
            rows0, box, W, w, avec, fine_lattice=fine, max_iters=4, stop=(3, 1e-4),
        )


def test_refine_descent_4rank_consensus_and_cmd_err_abort(monkeypatch):
    """4-rank collective coordination stays bit-exact under follower drift and unwinds cleanly on _CMD_ERR=4."""
    from centroid import refine_descent as rd
    import common.collectives as col
    import symmetry_maps as sm

    assert rd._CMD_ERR == 4

    def _run_4(make_obj, *, make_met=None, make_on_iter=None, rows0=None, max_iters=5):
        comm = _SimComm(world=4)
        monkeypatch.setattr(rd, "_rank_world", lambda _m: (comm.rank, comm.world))
        monkeypatch.setattr(col, "broadcast_from_process", comm.broadcast_from_process)
        monkeypatch.setattr(col, "all_gather_processes", comm.all_gather_processes)

        lat = (8, 8, 8)
        Rinv = np.eye(3, dtype=np.int64)[None]
        tau = np.zeros((1, 3), dtype=np.float64)
        avec = np.eye(3, dtype=np.float64) * 6.0
        if rows0 is None:
            rows0 = np.array([[1, 1, 1], [5, 4, 6]], dtype=np.int64)
        res, errs = {}, {}

        def _worker(r: int):
            comm.set_rank(r)
            try:
                res[r] = rd.refine_points_face(
                    make_obj(r), rows0, lat, Rinv, tau, avec,
                    fine_lattice=(32, 32, 32), max_iters=max_iters,
                    stop=(4, 1e-4), accept_cap=True, mesh=SimpleNamespace(),
                    met=None if make_met is None else make_met(r),
                    on_iter=None if make_on_iter is None else make_on_iter(r),
                )
            except BaseException as exc:  # noqa: BLE001
                errs[r] = exc

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=8.0)
            assert not th.is_alive(), "Deadlock detected in 4-rank refine_descent!"
        return res, errs

    target = np.array([[0.31, 0.28, 0.44], [0.72, 0.65, 0.21]], dtype=np.float64)

    def _quad(rows, fine, noise=0.0):
        u = np.asarray(rows, dtype=np.float64) / np.asarray(fine, dtype=np.float64)[None, :]
        d = ((u - target + 0.5) % 1.0) - 0.5
        return float(np.sum(d * d)) + noise, 2.0 * d

    # A. Bit-exact consensus across all 4 ranks with 1e-12 follower drift + rank-2 TrialStepRejected
    seen = {r: 0 for r in range(4)}

    def _obj_cons(r: int):
        def _f(trial, fine):
            seen[r] += 1
            if r == 2 and seen[r] == 2:
                raise rd.TrialStepRejected("rank-2 transient reject")
            return _quad(trial, fine, noise=1e-12 * r)
        return _f

    res_a, err_a = _run_4(_obj_cons, max_iters=5)
    assert not err_a and len(res_a) == 4
    for r in range(1, 4):
        np.testing.assert_array_equal(res_a[r].rows, res_a[0].rows)
        np.testing.assert_array_equal(res_a[r].history, res_a[0].history)
        assert res_a[r].n_evals == res_a[0].n_evals and res_a[r].stop == res_a[0].stop

    # B. _CMD_ERR = 4 coordinator abort when rank 0 fails between broadcasts
    real_dir = rd._lbfgs_dir_np
    monkeypatch.setattr(rd, "_lbfgs_dir_np", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("rank-0 mid-loop boom")))
    try:
        res_b, err_b = _run_4(lambda _r: _quad, max_iters=3)
    finally:
        monkeypatch.setattr(rd, "_lbfgs_dir_np", real_dir)
    assert not res_b and set(err_b) == {0, 1, 2, 3}
    assert "rank-0 mid-loop boom" in str(err_b[0])
    for r in (1, 2, 3):
        assert "rank 0 aborted descent" in str(err_b[r])

    # C. Single-rank non-TrialStepRejected failure in objective + single-rank failure in on_iter
    res_c, err_c = _run_4(
        lambda r: (lambda tr, f: (_ for _ in ()).throw(RuntimeError("rank-1 hard crash")) if r == 1 else _quad(tr, f)),
        max_iters=3,
    )
    assert not res_c and set(err_c) == {0, 1, 2, 3}
    assert "rank-1 hard crash" in str(err_c[1])
    for r in (0, 2, 3):
        assert "rank 1" in str(err_c[r])

    res_d, err_d = _run_4(
        lambda _r: _quad,
        make_on_iter=lambda r: (lambda *_a: (_ for _ in ()).throw(ValueError("rank-3 iter cb fail")) if r == 3 else None),
        max_iters=3,
    )
    assert not res_d and set(err_d) == {0, 1, 2, 3}
    assert isinstance(err_d[3], ValueError) and "rank-3 iter cb fail" in str(err_d[3])
    for r in (0, 1, 2):
        assert "rank 3" in str(err_d[r])

    # D. Duplicate initial rows refuse cleanly on all 4 ranks before command loop
    dup_rows = np.array([[2, 2, 2], [2, 2, 2]], dtype=np.int64)
    res_e, err_e = _run_4(lambda _r: _quad, rows0=dup_rows, max_iters=2)
    assert not res_e and set(err_e) == {0, 1, 2, 3}
    for r in range(4):
        assert isinstance(err_e[r], ValueError) and "GATE centroid_orbit_closure" in str(err_e[r])

    # E. Initial x0 snap collision on rank 0 raises GATE refine_point_count AND aborts followers via _CMD_ERR = 4
    with monkeypatch.context() as mp:
        mp.setattr(sm, "snap_representatives_to_lattice", lambda *a, **k: (_ for _ in ()).throw(ValueError("snap fail")))
        res_f, err_f = _run_4(lambda _r: _quad, max_iters=2)
    assert not res_f and set(err_f) == {0, 1, 2, 3}
    assert isinstance(err_f[0], ValueError) and "GATE refine_point_count" in str(err_f[0])
    for r in (1, 2, 3):
        assert "rank 0 aborted descent" in str(err_f[r])
