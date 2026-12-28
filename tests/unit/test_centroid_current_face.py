"""Unit tests for unified current-centroid (`--density-mode current`) FACE refinement & selection.

Covers:
1. Host-static L2 Dirac-alpha monomial vertex tables vs `common.gamma_matrices`.
2. 4-spinor Kramers TRS (`apply_trs_G`, `_trs_expand_x`, `_trs_fold_gx` Wirtinger adjoint).
3. Multi-vertex (`vertices=(1, 2, 3)`) `project_probes` and `face_projection.project_pair` exact parity vs brute force.
4. Multi-vertex (`ns=4`, `q_vertex in {1, 2, 3}`) objective, Gram, `face_split` (Schedules A & B), `owners`, `mesh`,
   and `exchange_sums_face` exact parity vs brute-force NumPy on both magnetic (no-TRS) and TRS-preserving 4-spinors.
5. Central finite-difference Wirtinger gradient verification on `vertices=(1, 2, 3)` (including imaginary `alpha^2`).
6. Vertex-aware 2-phase continuation (`select_continuation_q_subset` + `refine_face_two_phase`).
7. Unified 0.5x current auto count rule (`CURRENT_COUNT_SCALE = 0.5`) and `sampling_metric` `return_densities`/`band_sink`.
"""
from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from centroid import (
    count_rule,
    face_gram,
    face_grid,
    face_projection,
    face_split,
    production_output,
    refine_face,
    refine_probes,
    refine_sketch,
)
from centroid.refine_probes import RefineProblem


def _mesh_1d(n: int = 1) -> Mesh:
    devs = jax.devices()[:n]
    return Mesh(np.array(devs).reshape(1, len(devs)), ("x", "y"))


def _mesh_2d() -> Mesh:
    devs = jax.devices()
    if len(devs) >= 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))


def _make_synthetic_4spinor(
    kgrid=(2, 2, 1),
    fft_grid=(6, 6, 4),
    n_band=6,
    n_occ=3,
    seed=11,
    trs=False,
):
    """Build a synthetic 4-spinor RKB wavefunction on a uniform k-grid (magnetic or exact Kramers-TRS)."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = fft_grid
    kx_n, ky_n, kz_n = kgrid
    kpts = np.array(
        [(ix / kx_n, iy / ky_n, iz / kz_n) for ix in range(kx_n) for iy in range(ky_n) for iz in range(kz_n)],
        dtype=np.float64,
    )
    nk = len(kpts)
    # Physical G-sphere |k + G|^2 <= ecut so k+G <-> -(k+G) is an EXACT bijection for every k/-k pair!
    g_cand = np.array(
        [(gx, gy, gz) for gx in range(-2, 3) for gy in range(-2, 3) for gz in range(-1, 2)],
        dtype=np.int32,
    )
    bvec = np.diag([1.1, 1.3, 0.9])
    ecut = 2.6
    g_per_k = []
    for ik in range(nk):
        kg = (kpts[ik][None, :] + g_cand.astype(np.float64)) @ bvec
        mask = np.sum(kg * kg, axis=1) <= ecut + 1e-12
        g_per_k.append(g_cand[mask])
    ng = max(len(g) for g in g_per_k)
    miller = np.zeros((nk, ng, 3), dtype=np.int32)
    live = np.zeros((nk, ng), dtype=bool)
    for ik, g in enumerate(g_per_k):
        miller[ik, :len(g)] = g
        live[ik, :len(g)] = True
    c_light = 137.035999084

    sigma = np.array([
        [[0, 1], [1, 0]],
        [[0, -1j], [1j, 0]],
        [[1, 0], [0, -1]],
    ], dtype=np.complex128)

    def _lift_rkb(psi_l_k, k_frac, m_k, lv_k):
        # psi_l_k: (nb, 2, ng)
        kg_cart = (k_frac[None, :] + m_k.astype(np.float64)) @ bvec  # (ng, 3)
        skg = np.einsum("ga,ast->gst", kg_cart, sigma) / (2.0 * c_light)  # (ng, 2, 2)
        psi_s_k = np.einsum("gst,btg->bsg", skg, psi_l_k) * lv_k[None, None, :]
        # Boost small component by 20x in synthetic test so J_current is well-conditioned O(1)
        return np.concatenate([psi_l_k * lv_k[None, None, :], 20.0 * psi_s_k], axis=1)

    psi_l = (rng.standard_normal((nk, n_band, 2, ng)) + 1j * rng.standard_normal((nk, n_band, 2, ng))) / np.sqrt(ng)
    psi_l *= live[:, None, None, :]
    # Map -k for each k
    k_minus = np.zeros(nk, dtype=np.int64)
    for i in range(nk):
        for j in range(nk):
            d = kpts[i] + kpts[j]
            if np.all(np.abs(d - np.rint(d)) < 1e-9):
                k_minus[i] = j
                break

    if trs:
        # Enforce exact Kramers TRS on large component: at TRIM pair bands (2m, 2m+1); at -k set psi_{-k}(-G) = T psi_k(G)
        visited = set()
        for i in range(nk):
            if i in visited:
                continue
            j = int(k_minus[i])
            if i == j:
                visited.add(i)
                # Build exact TRIM Kramers pairs for every pair of bands
                out_k = psi_l[i].copy()
                for m in range(0, n_band - 1, 2):
                    src = out_k[m:m + 1]
                    partner = refine_sketch.apply_trs_G(
                        src, miller[i], live[i], kpts[i], miller[i], live[i], kpts[i]
                    )[0]
                    out_k[m + 1] = partner
                psi_l[i] = out_k
            else:
                visited.add(i)
                visited.add(j)
                psi_l[j] = refine_sketch.apply_trs_G(
                    psi_l[i], miller[i], live[i], kpts[i], miller[j], live[j], kpts[j]
                )

    psi = np.stack([_lift_rkb(psi_l[ik], kpts[ik], miller[ik], live[ik]) for ik in range(nk)], axis=0)  # (nk, nb, 4, ng)

    # Full q-table
    kq_all = np.zeros((nk, nk), dtype=np.int64)
    q_all = np.zeros((nk, 3), dtype=np.float64)
    for iq in range(nk):
        q = kpts[iq] - kpts[0]
        q_all[iq] = q - np.rint(q)
        for ik in range(nk):
            tgt = kpts[ik] + q_all[iq]
            for jk in range(nk):
                d = tgt - kpts[jk]
                if np.all(np.abs(d - np.rint(d)) < 1e-9):
                    kq_all[iq, ik] = jk
                    break

    def read_psi(k):
        return psi[int(k)]

    read_psi.psi_shape = (n_band, 4, ng)
    if trs:
        parents = []
        parent_pos = np.full(nk, -1, dtype=np.int64)
        is_conj = np.zeros(nk, dtype=bool)
        for i in range(nk):
            if parent_pos[i] >= 0:
                continue
            p_idx = len(parents)
            parents.append(i)
            parent_pos[i] = p_idx
            is_conj[i] = False
            j = int(k_minus[i])
            if j != i:
                parent_pos[j] = p_idx
                is_conj[j] = True
        read_psi.trs_k_indices = np.asarray(parents, dtype=np.int64)
        read_psi.trs_k_parent_pos = parent_pos
        read_psi.trs_k_is_conj = is_conj
        read_psi.trs_k_minus = k_minus

    return dict(
        psi=psi,
        psi_l=psi_l,
        read_psi=read_psi,
        miller=miller,
        live=live,
        kpts=kpts,
        kq_all=kq_all,
        q_all=q_all,
        k_minus=k_minus,
        fft_grid=fft_grid,
        n_occ=n_occ,
        n_band=n_band,
    )


def _alpha_mats() -> dict[int, np.ndarray]:
    from common.gamma_matrices import _T_GAMMA0, _T_GAMMA1, _T_GAMMA2, _T_GAMMA3
    return {
        0: np.asarray(_T_GAMMA0, dtype=np.complex128),
        1: np.asarray(_T_GAMMA1, dtype=np.complex128),
        2: np.asarray(_T_GAMMA2, dtype=np.complex128),
        3: np.asarray(_T_GAMMA3, dtype=np.complex128),
    }


def _bruteforce_current_couplings(psi, miller, live, kpts, kq, qpts, pm, xi, left, right, vertices=(1, 2, 3)):
    """Exact O(nk * ng^2) reference for <psi_{l,k}^dag alpha^v psi_{r,k+q} | xi_{q,p}>."""
    l0, l1 = left
    r0, r1 = right
    nk, _, _, _ = psi.shape
    nq, npb, ngp = xi.shape
    alphas = _alpha_mats()
    out = np.zeros((len(vertices) * nq, npb, nk, l1 - l0, r1 - r0), dtype=np.complex128)
    for iq in range(nq):
        for ik in range(nk):
            kp = int(kq[iq, ik])
            # Umklapp g0 = k_l + q - k_r (integer)
            g0 = np.rint(kpts[ik] + qpts[iq] - kpts[kp]).astype(np.int64)
            ml = miller[ik]  # (ng, 3)
            mr = miller[kp] - g0[None, :]  # (ng, 3)
            # Build lookup from (G_r - G_l) -> probe index in pm (live G slots only)
            pm_map = {(int(r[0]), int(r[1]), int(r[2])): j for j, r in enumerate(pm)}
            # Precompute matching (gl, gr, gp) triples
            gl_idx, gr_idx, gp_idx = [], [], []
            for gl in range(len(ml)):
                if not live[ik, gl]:
                    continue
                for gr in range(len(mr)):
                    if not live[kp, gr]:
                        continue
                    diff = mr[gr] - ml[gl]
                    j = pm_map.get((int(diff[0]), int(diff[1]), int(diff[2])))
                    if j is not None:
                        gl_idx.append(gl)
                        gr_idx.append(gr)
                        gp_idx.append(j)
            gl_a = np.asarray(gl_idx, dtype=np.int64)
            gr_a = np.asarray(gr_idx, dtype=np.int64)
            gp_a = np.asarray(gp_idx, dtype=np.int64)
            # Pair coefficients psi_l^*[l, s, gl] * alpha[s, t] * psi_r[r, t, gr] * conj(xi[iq, p, gp])
            pl = psi[ik, l0:l1]  # (nl, 4, ng)
            pr = psi[kp, r0:r1]  # (nr, 4, ng)
            for vi, v in enumerate(vertices):
                av = alphas[v]
                pr_v = np.einsum("st,rtg->rsg", av, pr)
                # project_probes convention: C_{q,p,k,l,r} = sum_G xi_{q,p}(G) * conj(rho_{q,k,l,r}(G))
                pair = np.einsum("lse,rse->lre", np.conj(pl[:, :, gl_a]), pr_v[:, :, gr_a])
                xi_q = xi[iq][:, gp_a]  # (npb, n_edges)
                out[vi * nq + iq, :, ik] = np.einsum("pe,lre->plr", xi_q, np.conj(pair))
    return out


def _bruteforce_objective_and_caps(psi, miller, kpts, kq, q_weight, q_vertex, couplings, rows, lattice, left, right, n_occ, ridge_rel=1e-9):
    """Exact NumPy reference for J_v, J_x, per-q Grams, and band_caps on multi-vertex 4-spinor problems."""
    l0, l1 = left
    r0, r1 = right
    nk, nb, _, _ = psi.shape
    u = np.asarray(rows, dtype=np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]  # (N, 3)
    n_pts = len(u)
    alphas = _alpha_mats()
    # Evaluate full Bloch state psi_{b,k}(r_mu) = sum_G psi_{b,k}(G) exp(2pi i (k + G) . u_mu)
    x_all = np.zeros((nk, nb, 4, n_pts), dtype=np.complex128)
    for ik in range(nk):
        gk = kpts[ik][None, :] + miller[ik].astype(np.float64)
        phase = np.exp(2j * np.pi * (gk @ u.T))  # (ng, N)
        x_all[ik] = np.einsum("bsg,gn->bsn", psi[ik], phase)
    xl = x_all[:, l0:l1]
    xr = x_all[:, r0:r1]
    n_occ_r = int(n_occ) - int(r0)
    nq = len(kq)
    num_v = den_v = num_x = den_x = 0.0
    caps = np.zeros((nk, l1 - l0, 3), dtype=np.float64)
    grams = []
    for iq in range(nq):
        v = int(q_vertex[iq]) if q_vertex is not None else 0
        av = alphas[v]
        wq = float(q_weight[iq])
        # Build Y_q (N, nk, nl, nr) and G_q = Y_q Y_q^H
        g_q = np.zeros((n_pts, n_pts), dtype=np.complex128)
        b_q = np.zeros((n_pts, couplings.shape[1]), dtype=np.complex128)
        y_q = np.zeros((n_pts, nk, l1 - l0, r1 - r0), dtype=np.complex128)
        for ik in range(nk):
            kp = int(kq[iq, ik])
            xr_v = np.einsum("st,rtn->rsn", av, xr[kp])
            y_k = np.einsum("lsn,rsn->nlr", np.conj(xl[ik]), xr_v)
            y_q[:, ik] = y_k
            y_flat = y_k.reshape(n_pts, -1)
            g_q += y_flat @ y_flat.conj().T
            b_q += y_flat @ couplings[iq, :, ik].reshape(couplings.shape[1], -1).T
        grams.append(g_q)
        lam = ridge_rel * np.real(np.trace(g_q)) / n_pts
        a_q = np.linalg.solve(g_q + lam * np.eye(n_pts), b_q)  # (N, npb)
        c_hat = np.einsum("nklr,np->pklr", np.conj(y_q), a_q)
        c_ex = couplings[iq]
        # Full virtual/all regularized residual ||C - Y^H A||^2 + lam ||A||^2 = ||C||^2 - Re<B, A>
        num_v += wq * float(np.sum(np.abs(c_ex) ** 2) - np.real(np.sum(np.conj(b_q) * a_q)))
        den_v += wq * float(np.sum(np.abs(c_ex) ** 2))
        # Occupied exchange regularized residual: ||C_o - Y_o^H A||^2 + lam ||A_o||^2 (actually J_x uses unregularized fit residual)
        c_ex_o = c_ex[..., :n_occ_r]
        c_hat_o = c_hat[..., :n_occ_r]
        num_x += wq * float(np.sum(np.abs(c_ex_o - c_hat_o) ** 2))
        den_x += wq * float(np.sum(np.abs(c_ex_o) ** 2))
        caps[:, :, 0] += wq * np.sum(np.abs(c_ex_o) ** 2, axis=(0, 3))
        caps[:, :, 1] += wq * np.sum(np.abs(c_hat_o) ** 2, axis=(0, 3))
        caps[:, :, 2] += wq * np.sum(np.real(np.conj(c_ex_o) * c_hat_o), axis=(0, 3))
    j_v = num_v / max(den_v, 1e-30)
    j_x = num_x / max(den_x, 1e-30)
    return 0.5 * (j_v + j_x), j_v, j_x, grams, caps


def test_vertex_monomial_tables_match_gamma_matrices():
    """Host-static L2 monomial vertex tables in face_grid.py match common.gamma_matrices exactly."""
    alphas = _alpha_mats()
    for v in (0, 1, 2, 3):
        mat = np.zeros((4, 4), dtype=np.complex128)
        for s in range(4):
            mat[s, face_grid._VERTEX_PERM[v, s]] = face_grid._VERTEX_PHASE[v, s]
        np.testing.assert_allclose(mat, alphas[v], atol=0.0, rtol=0.0)
        # Verify conjugate phase table = conj(alpha^v) = (alpha^v)^T (since alpha^v is Hermitian)
        mat_t = np.zeros((4, 4), dtype=np.complex128)
        for s in range(4):
            mat_t[s, face_grid._VERTEX_PERM[v, s]] = face_grid._VERTEX_PHASE_CONJ[v, s]
        np.testing.assert_allclose(mat_t, alphas[v].T, atol=0.0, rtol=0.0)
        # Verify flattened (s, t) pair-Gram sign & perm: (A_v)_{s,t} = phi_v[s] * conj(phi_v[t]) * A_{p[s], p[t]}
        a_rand = np.random.default_rng(100 + v).standard_normal((4, 4)) + 1j * np.random.default_rng(200 + v).standard_normal((4, 4))
        expected = alphas[v] @ a_rand @ alphas[v].conj().T
        got_flat = face_grid._VERTEX_ST_SIGN[v] * a_rand.reshape(16)[face_grid._VERTEX_ST_PERM[v]]
        np.testing.assert_allclose(got_flat.reshape(4, 4), expected, atol=1e-14, rtol=0.0)


def test_4spinor_trs_rkb_and_wirtinger_adjoint():
    """Verify 4-spinor Kramers TRS on RKB states (non-TRIM pair!) and Wirtinger adjoint of _trs_expand_x / _trs_fold_gx."""
    syn = _make_synthetic_4spinor(kgrid=(3, 1, 1), n_band=4, n_occ=2, seed=7, trs=True)
    psi = syn["psi"]
    miller, live, kpts, k_minus = syn["miller"], syn["live"], syn["kpts"], syn["k_minus"]
    # Verify apply_trs_G on 4-spinor RKB wavefunctions: T(parent) == +partner, T(partner) == -parent (Kramers T^2 = -1!)
    is_conj_k = syn["read_psi"].trs_k_is_conj
    for ik in range(len(kpts)):
        jk = int(k_minus[ik])
        if jk == ik:
            continue
        unfolded = refine_sketch.apply_trs_G(psi[ik], miller[ik], live[ik], kpts[ik], miller[jk], live[jk], kpts[jk])
        sign = -1.0 if bool(is_conj_k[ik]) else 1.0
        np.testing.assert_allclose(unfolded, sign * psi[jk], atol=1e-13, rtol=1e-13)

    # Verify exact Wirtinger adjoint <expand(x), y>_R = <x, fold(y)>_R for ns == 4
    rng = np.random.default_rng(42)
    pos = jnp.asarray(syn["read_psi"].trs_k_parent_pos, dtype=jnp.int32)
    is_conj = jnp.asarray(syn["read_psi"].trs_k_is_conj, dtype=jnp.bool_)
    n_par = len(syn["read_psi"].trs_k_indices)
    x_par = jnp.asarray(rng.standard_normal((n_par, 4, 4, 7)) + 1j * rng.standard_normal((n_par, 4, 4, 7)))
    y_full = jnp.asarray(rng.standard_normal((len(kpts), 4, 4, 7)) + 1j * rng.standard_normal((len(kpts), 4, 4, 7)))
    ex = face_grid._trs_expand_x(x_par, pos, is_conj)
    fy = face_grid._trs_fold_gx(y_full, pos, is_conj, n_par)
    lhs = float(np.real(np.sum(np.asarray(ex) * np.asarray(y_full))))
    rhs = float(np.real(np.sum(np.asarray(x_par) * np.asarray(fy))))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("trs", [False, True])
def test_current_probe_projection_parity(trs):
    """project_probes and face_projection.project_pair with vertices=(1, 2, 3) match brute force to < 1e-11."""
    syn = _make_synthetic_4spinor(kgrid=(3, 1, 1), fft_grid=(6, 6, 4), n_band=4, n_occ=2, seed=19 + int(trs), trs=trs)
    mesh = _mesh_2d()
    qpts = syn["q_all"][:2]  # Gamma + 1 non-Gamma q
    kq = syn["kq_all"][:2]
    pm = syn["miller"][0]
    rng = np.random.default_rng(31)
    xi = rng.standard_normal((len(qpts), 4, len(pm))) + 1j * rng.standard_normal((len(qpts), 4, len(pm)))

    prob = RefineProblem(
        read_psi_G=syn["read_psi"],
        miller=syn["miller"],
        live=syn["live"],
        kpts=syn["kpts"],
        kq=kq,
        couplings=None,
        q_weight=np.ones(len(qpts)),
        left=(0, 4),
        right=(0, 4),
        n_occ=2,
        ridge_rel=1e-9,
    )
    ref = _bruteforce_current_couplings(
        syn["psi"], syn["miller"], syn["live"], syn["kpts"], kq, qpts, pm, xi, (0, 4), (0, 4), vertices=(1, 2, 3)
    )
    c_direct = np.asarray(
        refine_probes.project_probes(prob, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh, vertices=(1, 2, 3))
    )
    np.testing.assert_allclose(c_direct, ref, rtol=1e-11, atol=1e-11)

    pair = face_projection.project_pair(
        prob, prob, qpts, pm, xi, xi[:, :2], fft_grid=syn["fft_grid"], mesh=mesh, cache={}, vertices=(1, 2, 3)
    )
    if mesh.devices.size > 1:
        assert pair is not None
        c_p1, c_p2 = np.asarray(pair[0]), np.asarray(pair[1])
        np.testing.assert_allclose(c_p1, ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c_p2, ref[:, :2], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("trs", [False, True])
def test_current_face_objective_grad_split_and_caps(trs):
    """Exact parity (< 1e-11) of J_v, J_x, Grams, face_split, exchange_sums_face, and Wirtinger grad (< 1e-7)
    across vertices=(1, 2, 3) on both magnetic and Kramers-TRS 4-spinor systems."""
    syn = _make_synthetic_4spinor(kgrid=(3, 1, 1), fft_grid=(6, 6, 4), n_band=4, n_occ=2, seed=23 + int(trs), trs=trs)
    mesh = _mesh_1d(1)
    nq_base = 2
    qpts = syn["q_all"][:nq_base]
    kq_base = syn["kq_all"][:nq_base]
    w_base = np.array([1.0, 2.0])
    pm = syn["miller"][0]
    rng = np.random.default_rng(77)
    xi = rng.standard_normal((nq_base, 3, len(pm))) + 1j * rng.standard_normal((nq_base, 3, len(pm)))

    prob_base = RefineProblem(
        read_psi_G=syn["read_psi"],
        miller=syn["miller"],
        live=syn["live"],
        kpts=syn["kpts"],
        kq=kq_base,
        couplings=None,
        q_weight=w_base,
        left=(0, 4),
        right=(0, 4),
        n_occ=2,
        ridge_rel=1e-9,
    )
    c_all = np.asarray(
        refine_probes.project_probes(prob_base, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh, vertices=(1, 2, 3))
    )
    vertices = (1, 2, 3)
    kq_slots = np.tile(kq_base, (3, 1))
    w_slots = np.tile(w_base, 3)
    qv_slots = np.repeat(np.asarray(vertices, dtype=np.int32), nq_base)
    prob = prob_base._replace(kq=kq_slots, q_weight=w_slots, q_vertex=qv_slots, couplings=c_all)

    lattice = (24, 24, 16)
    rows = np.array([
        [1, 3, 2],
        [7, 5, 6],
        [13, 11, 10],
        [19, 17, 14],
        [4, 18, 5],
        [15, 2, 11],
        [9, 21, 3],
        [20, 8, 13],
    ], dtype=np.int64)

    ref_j, ref_jv, ref_jx, ref_grams, ref_caps = _bruteforce_objective_and_caps(
        syn["psi"], syn["miller"], syn["kpts"], kq_slots, w_slots, qv_slots, c_all, rows, lattice,
        (0, 4), (0, 4), 2, ridge_rel=1e-9,
    )

    # On TRS system, verify TRIM q=0 (slots 0, 2, 4 -> v=1, 2, 3) has strictly real-symmetric G_q!
    if trs:
        for slot in (0, nq_base, 2 * nq_base):
            assert float(np.max(np.abs(np.imag(ref_grams[slot])))) < 1e-12

    refine_face.release()
    # 1. Direct owners route
    out_own = refine_face.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="owners")
    np.testing.assert_allclose(out_own.value, ref_j, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(out_own.j_v, ref_jv, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(out_own.j_x, ref_jx, rtol=1e-11, atol=1e-11)

    # 2. Direct face_gram.gram_owner parity against brute-force Grams (with ridge=0)
    u_dev = jnp.asarray(rows / np.asarray(lattice, dtype=np.float64))
    src = refine_face._orbital_source(prob, mesh, "direct", 24 << 20)
    t_q = refine_face._q_tables(prob, mesh, len(rows))
    x_full, _ = refine_face._orbitals_at(src, u_dev, len(rows), mesh, "direct", 24 << 20)
    g_own = np.asarray(
        face_gram.gram_owner(mesh, prob.left, prob.right, len(rows), x_full, t_q, src,
                             jnp.asarray(0.0, dtype=jnp.float64), room=8e9, stream=False)
    )[:, :len(rows), :len(rows)]
    for iq in range(len(kq_slots)):
        np.testing.assert_allclose(g_own[iq], ref_grams[iq], rtol=1e-11, atol=1e-11)

    # 2b. Multi-device 2x2 mesh route parity (when 4+ devices are available)
    mesh2 = _mesh_2d()
    if mesh2.devices.size >= 4:
        refine_face.release()
        out_own2 = refine_face.value_and_grad_face(prob, rows, lattice, mesh=mesh2, orbitals="direct", route="owners")
        np.testing.assert_allclose(out_own2.value, ref_j, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(out_own2.j_v, ref_jv, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(out_own2.j_x, ref_jx, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(np.asarray(out_own2.grad), np.asarray(out_own.grad), rtol=1e-10, atol=1e-10)
        ex_val2 = refine_face.exchange_sums_face(prob, prob, rows, lattice, mesh=mesh2, orbitals="direct", route="owners")
        np.testing.assert_allclose(ex_val2.band_caps, ref_caps, rtol=1e-11, atol=1e-11)
        # Also exercise the whole-mesh (Cholesky / LU) route if a distributed solver resolves
        if refine_face.mesh_provider(mesh2, refine_face._padded_extent(len(rows), mesh2, for_mesh=True))[0] is not None:
            refine_face.release()
            out_mesh = refine_face.value_and_grad_face(prob, rows, lattice, mesh=mesh2, orbitals="direct", route="mesh")
            np.testing.assert_allclose(out_mesh.value, ref_j, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(np.asarray(out_mesh.grad), np.asarray(out_own.grad), rtol=1e-9, atol=1e-9)
            ex_mesh = refine_face.exchange_sums_face(prob, prob, rows, lattice, mesh=mesh2, orbitals="direct", route="mesh")
            np.testing.assert_allclose(ex_mesh.band_caps, ref_caps, rtol=1e-10, atol=1e-10)
        refine_face.release()

    # 3. Direct face_split.try_split on 2x2 mesh: Schedule B (n_q=3 < P=4, v=(1,2,3)) & Schedule A (n_q=5, n_q%4==1)!
    if mesh2.devices.size >= 4:
        for sub_slots, want_sched_a in (([0, nq_base, 2 * nq_base], False), ([0, 1, nq_base, nq_base + 1, 2 * nq_base], True)):
            if want_sched_a and not trs:
                continue  # Schedule A requires real_trim_q (TRS)
            sub_idx = np.asarray(sub_slots, dtype=np.int64)
            prob_sub = prob._replace(
                kq=kq_slots[sub_idx],
                q_weight=w_slots[sub_idx],
                q_vertex=qv_slots[sub_idx],
                couplings=c_all[sub_idx],
            )
            refine_face.release()
            ref_sub = refine_face.value_and_grad_face(prob_sub, rows, lattice, mesh=mesh, orbitals="direct", route="owners")
            refine_face.release()
            # Evaluate on 2x2 mesh directly via face_split.try_split and verify exact J & gX match!
            src2 = refine_face._orbital_source(prob_sub, mesh2, "direct", 24 << 20)
            t2 = refine_face._q_tables(prob_sub, mesh2, len(rows))
            u2 = jnp.asarray(rows / np.asarray(lattice, dtype=np.float64))
            x2, _ = refine_face._orbitals_at(src2, u2, len(rows), mesh2, "direct", 24 << 20)
            ridge2 = jnp.asarray(prob_sub.ridge_rel, dtype=jnp.float64)
            face2 = face_gram.gram_owner(mesh2, prob_sub.left, prob_sub.right, len(rows), x2, t2, src2,
                                         ridge2, room=8e9, stream=False)
            sp_out = face_split.try_split(
                prob_sub, mesh2, x2, face2, t2, ridge2, 8e9, len(rows), real_trim_q=bool(trs),
            )
            assert sp_out is not None
            j_sp, gx_sp = sp_out
            j_sp_np = np.asarray(j_sp)
            np.testing.assert_allclose(float(j_sp_np[0]), ref_sub.j_v, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(float(j_sp_np[1]), ref_sub.j_x, rtol=1e-11, atol=1e-11)
            # Also compare full owners gradient on 2x2 (which invokes try_split!) against P=1 reference gradient
            out_sp2 = refine_face.value_and_grad_face(prob_sub, rows, lattice, mesh=mesh2, orbitals="direct", route="owners")
            np.testing.assert_allclose(np.asarray(out_sp2.grad), np.asarray(ref_sub.grad), rtol=1e-10, atol=1e-10)
            refine_face.release()

    # 4. Central finite-difference Wirtinger gradient check (specifically validates alpha^2 conjugate pullback!)
    # Use a fine lattice so +/- 1 step is eps = 1e-6 in fractional coordinates
    fine_fd = (1_000_000, 1_000_000, 1_000_000)
    rows_fd = np.rint((rows / np.asarray(lattice, dtype=np.float64)) * np.asarray(fine_fd, dtype=np.float64)).astype(np.int64)
    out_fd = refine_face.value_and_grad_face(prob, rows_fd, fine_fd, mesh=mesh, orbitals="direct", route="owners")
    grad_analytic = np.asarray(out_fd.grad, dtype=np.float64)
    eps_step = 1
    du = 1.0 / float(fine_fd[0])
    grad_num = np.zeros_like(grad_analytic)
    # Test first 3 points across all 3 Cartesian axes (9 components)
    for p_idx in range(3):
        for axis in range(3):
            r_p = rows_fd.copy()
            r_m = rows_fd.copy()
            r_p[p_idx, axis] += eps_step
            r_m[p_idx, axis] -= eps_step
            jp = refine_face.value_and_grad_face(prob, r_p, fine_fd, mesh=mesh, orbitals="direct", route="owners").value
            jm = refine_face.value_and_grad_face(prob, r_m, fine_fd, mesh=mesh, orbitals="direct", route="owners").value
            grad_num[p_idx, axis] = (jp - jm) / (2.0 * du)
    np.testing.assert_allclose(grad_analytic[:3], grad_num[:3], rtol=1e-6, atol=1e-7)

    # 5. Exact exchange_sums_face parity vs brute-force band_caps
    ex_val = refine_face.exchange_sums_face(prob, prob, rows, lattice, mesh=mesh, orbitals="direct", route="owners")
    np.testing.assert_allclose(ex_val.j_v, ref_jv, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ex_val.j_x, ref_jx, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ex_val.band_caps, ref_caps, rtol=1e-11, atol=1e-11)
    refine_face.release()


def test_current_continuation_and_descent_decreases_objective():
    """Vertex-aware select_continuation_q_subset and refine_face_two_phase decrease J on vertices=(1, 2, 3)."""
    syn = _make_synthetic_4spinor(kgrid=(2, 2, 1), fft_grid=(6, 6, 4), n_band=4, n_occ=2, seed=53, trs=False)
    mesh = _mesh_1d(1)
    nq_base = len(syn["q_all"])
    qpts = syn["q_all"]
    kq_base = syn["kq_all"]
    w_base = np.ones(nq_base, dtype=np.float64)
    pm = syn["miller"][0]
    rng = np.random.default_rng(61)
    xi = rng.standard_normal((nq_base, 3, len(pm))) + 1j * rng.standard_normal((nq_base, 3, len(pm)))

    prob_base = RefineProblem(
        read_psi_G=syn["read_psi"],
        miller=syn["miller"],
        live=syn["live"],
        kpts=syn["kpts"],
        kq=kq_base,
        couplings=None,
        q_weight=w_base,
        left=(0, 4),
        right=(0, 4),
        n_occ=2,
        ridge_rel=1e-9,
    )
    c_all = np.asarray(
        refine_probes.project_probes(prob_base, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh, vertices=(1, 2, 3))
    )
    kq_slots = np.tile(kq_base, (3, 1))
    w_slots = np.tile(w_base, 3)
    qv_slots = np.repeat(np.array([1, 2, 3], dtype=np.int32), nq_base)
    prob = prob_base._replace(kq=kq_slots, q_weight=w_slots, q_vertex=qv_slots, couplings=c_all)

    # Check vertex-aware continuation subset: 2 slots (Gamma + edge) per vertex = 6 total, exact weights
    sub_idx, sub_w = refine_face.select_continuation_q_subset(kq_slots, syn["kpts"], w_slots, q_vertex=qv_slots)
    assert len(sub_idx) == 6
    assert list(qv_slots[sub_idx]) == [1, 1, 2, 2, 3, 3]
    for vi in range(3):
        np.testing.assert_allclose(np.sum(sub_w[2 * vi:2 * vi + 2]), float(np.sum(w_base)), rtol=1e-14)

    # Run a short 2-phase descent and verify J strictly decreases
    rows = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 0], [1, 2, 1], [4, 5, 2]], dtype=np.int64)
    ident = np.eye(3, dtype=np.int64)[None]
    tau = np.zeros((1, 3), dtype=np.float64)
    avec = np.diag([6.0, 6.0, 4.0])
    refine_face.release()
    res = refine_face.refine_face_two_phase(
        prob, rows, syn["fft_grid"], ident, tau, avec,
        mesh=mesh, fine_lattice=(24, 24, 16), max_iters=6, stop=(5, 0.01),
        orbitals="direct", route="owners", accept_cap=True, two_phase=True,
    )
    assert res.value < res.value_start
    refine_face.release()


def test_current_count_rule_half_scale_and_reporting():
    """CURRENT_COUNT_SCALE == 0.5 scales count_rule refined & unrefined counts and displays cleanly."""
    assert count_rule.CURRENT_COUNT_SCALE == pytest.approx(0.5)
    nz = 24
    z = np.arange(nz)
    rho = np.where((z >= 6) & (z < 18), 1.0, 1e-12)
    rho = np.broadcast_to(rho[None, None, :], (8, 8, nz)).copy()
    rho_l = rho * (10.0 / rho.mean())
    rho_r = rho * (40.0 / rho.mean())

    charge, _ = count_rule.count_rule_for_windows(
        n_electrons=26.0, atomic_numbers=[42, 16, 16], tolerance_mev=5,
        densities=(rho_l, rho_r), cell_volume=4000.0,
        left=(0, 10), right=(0, 40), nspinor=2, n_occ_bands=10,
    )
    curr, species = count_rule.count_rule_for_windows(
        n_electrons=26.0, atomic_numbers=[42, 16, 16], tolerance_mev=5,
        densities=(rho_l, rho_r), cell_volume=4000.0,
        left=(0, 10), right=(0, 40), nspinor=2, n_occ_bands=10,
        count_scale=count_rule.CURRENT_COUNT_SCALE,
    )
    assert curr.scale == pytest.approx(0.5)
    assert abs(curr.refined - 0.5 * charge.refined) <= 1.0
    assert abs(curr.unrefined - 0.5 * charge.unrefined) <= 1.0
    lines = production_output.count_rule_lines(curr, species=species, written=curr.refined, refined=True)
    assert any("0.5x charge rule" in line for line in lines)
    compact = production_output.compact_count_rule_rows(curr, written=curr.refined, refined=True)
    assert any("0.5x charge" in v for _, v in compact)


def test_lift_to_4spinor_host_matches_jax_lift_and_scan_q_gram():
    """Pure-NumPy host RKB lift matches JAX lift_to_4spinor to 1e-14, and face_gram scan_q=True (nq>8) matches brute force."""
    from common.bispinor_init import LARGE_BLOCK_LIFT, RAW_KINETIC_BALANCE_LIFT, lift_to_4spinor, lift_to_4spinor_host

    rng = np.random.default_rng(123)
    psi_2 = rng.standard_normal((3, 5, 2, 17)) + 1j * rng.standard_normal((3, 5, 2, 17))
    gvecs = rng.integers(-3, 4, size=(3, 17, 3)).astype(np.float64)
    kvecs = rng.uniform(-0.5, 0.5, size=(3, 3))
    bvec = np.array([[1.2, 0.1, 0.0], [0.0, 1.1, 0.2], [0.05, 0.0, 0.9]])
    for rep in (RAW_KINETIC_BALANCE_LIFT, LARGE_BLOCK_LIFT):
        got_host = lift_to_4spinor_host(psi_2, gvecs, kvecs, bvec, representation=rep)
        got_jax = np.asarray(
            lift_to_4spinor(jnp.asarray(psi_2), jnp.asarray(gvecs), jnp.asarray(kvecs), jnp.asarray(bvec), representation=rep)
        )
        np.testing.assert_allclose(got_host, got_jax, rtol=1e-14, atol=1e-14)

    # Exercise face_gram.gram_owner with scan_q=True (nq = 12 = 4 q * 3 vertices > 8) on 2x2 mesh!
    syn = _make_synthetic_4spinor(kgrid=(2, 2, 1), fft_grid=(6, 6, 4), n_band=4, n_occ=2, seed=91, trs=False)
    mesh2 = _mesh_2d()
    nq_base = len(syn["q_all"])  # 4
    qpts = syn["q_all"]
    kq_base = syn["kq_all"]
    w_base = np.ones(nq_base, dtype=np.float64)
    pm = syn["miller"][0]
    xi = rng.standard_normal((nq_base, 2, len(pm))) + 1j * rng.standard_normal((nq_base, 2, len(pm)))
    prob_base = RefineProblem(
        read_psi_G=syn["read_psi"], miller=syn["miller"], live=syn["live"], kpts=syn["kpts"],
        kq=kq_base, couplings=None, q_weight=w_base, left=(0, 4), right=(0, 4), n_occ=2, ridge_rel=1e-9,
    )
    c_all = np.asarray(
        refine_probes.project_probes(prob_base, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh2, vertices=(1, 2, 3))
    )
    kq_slots = np.tile(kq_base, (3, 1))  # 12 slots -> scan_q=True!
    w_slots = np.tile(w_base, 3)
    qv_slots = np.repeat(np.array([1, 2, 3], dtype=np.int32), nq_base)
    prob = prob_base._replace(kq=kq_slots, q_weight=w_slots, q_vertex=qv_slots, couplings=c_all)
    lattice = (24, 24, 16)
    rows = np.array([[1, 3, 2], [7, 5, 6], [13, 11, 10], [19, 17, 14], [4, 18, 5], [15, 2, 11], [9, 21, 3], [20, 8, 13]], dtype=np.int64)
    ref_j, ref_jv, ref_jx, ref_grams, _ = _bruteforce_objective_and_caps(
        syn["psi"], syn["miller"], syn["kpts"], kq_slots, w_slots, qv_slots, c_all, rows, lattice,
        (0, 4), (0, 4), 2, ridge_rel=1e-9,
    )
    refine_face.release()
    face_gram._PROGRAMS.clear()
    out_scan = refine_face.value_and_grad_face(prob, rows, lattice, mesh=mesh2, orbitals="direct", route="owners")
    np.testing.assert_allclose(out_scan.value, ref_j, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(out_scan.j_v, ref_jv, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(out_scan.j_x, ref_jx, rtol=1e-11, atol=1e-11)
    assert any(isinstance(k, tuple) and k[0] == "gram_owner_scan" for k in face_gram._PROGRAMS)
    refine_face.release()


def test_gram_owner_tiled_runs_under_stream_and_tile_plan_budgeting(monkeypatch):
    """gram_owner runs its tiled path even when legacy stream=True fires on ns=4, n_v=3, and _tile_plan accounts
    for has_v (4*nk) and same_lr=False; refine_face invokes try_split on grad=True regardless of stream."""
    syn = _make_synthetic_4spinor(kgrid=(2, 2, 1), fft_grid=(6, 6, 4), n_band=4, n_occ=2, seed=97, trs=False)
    mesh2 = _mesh_2d()
    nq_base = len(syn["q_all"])  # 4
    qpts = syn["q_all"]
    kq_base = syn["kq_all"]
    w_base = np.ones(nq_base, dtype=np.float64)
    pm = syn["miller"][0]
    rng = np.random.default_rng(98)
    xi = rng.standard_normal((nq_base, 2, len(pm))) + 1j * rng.standard_normal((nq_base, 2, len(pm)))
    prob_base = RefineProblem(
        read_psi_G=syn["read_psi"], miller=syn["miller"], live=syn["live"], kpts=syn["kpts"],
        kq=kq_base, couplings=None, q_weight=w_base, left=(0, 4), right=(0, 4), n_occ=2, ridge_rel=1e-9,
    )
    c_all = np.asarray(
        refine_probes.project_probes(prob_base, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh2, vertices=(1, 2, 3))
    )
    kq_slots = np.tile(kq_base, (3, 1))
    w_slots = np.tile(w_base, 3)
    qv_slots = np.repeat(np.array([1, 2, 3], dtype=np.int32), nq_base)
    prob = prob_base._replace(kq=kq_slots, q_weight=w_slots, q_vertex=qv_slots, couplings=c_all)

    # 1. _tile_plan budgets 4*nk when scan_q and has_v, and extra nk when not scan_q and not same_lr.
    p_no_v = face_gram._tile_plan(128, 128, 8, 16, 24, 64, 4, 2.0e9, scan_q=True, has_v=False, same_lr=True)
    p_v = face_gram._tile_plan(128, 128, 8, 16, 24, 64, 4, 2.0e9, scan_q=True, has_v=True, same_lr=True)
    assert p_no_v is not None and p_v is not None and p_v[0] <= p_no_v[0]
    # Pick a room right on the 3*nk vs 4*nk boundary to assert strict tightening (small face so 0.15*room binds).
    a3 = 16 * ((2 * 8 + 3 * 16) * 16 + 2 * 24 + 4)
    b_c = 16 * (4 * 8 * 64 * 4)
    cap_64 = a3 * 64 * 64 + b_c * 64
    room_edge = (cap_64 + 1024) / 0.15
    assert face_gram._tile_plan(128, 128, 8, 16, 24, 64, 4, room_edge, scan_q=True, has_v=False)[0] == 64
    assert face_gram._tile_plan(128, 128, 8, 16, 24, 64, 4, room_edge, scan_q=True, has_v=True)[0] < 64

    a_same = 16 * ((8 + 2 * 16) * 16 + 2 * 6 + 4)
    cap_same_64 = a_same * 64 * 64 + b_c * 64
    room_same = (cap_same_64 + 1024) / 0.15
    assert face_gram._tile_plan(128, 128, 8, 16, 6, 64, 4, room_same, scan_q=False, same_lr=True)[0] == 64
    assert face_gram._tile_plan(128, 128, 8, 16, 6, 64, 4, room_same, scan_q=False, same_lr=False)[0] < 64

    # 2. gram_owner runs tiled gram_owner_scan even when stream=True is passed!
    lattice = (24, 24, 16)
    rows = np.array([[1, 3, 2], [7, 5, 6], [13, 11, 10], [19, 17, 14], [4, 18, 5], [15, 2, 11], [9, 21, 3], [20, 8, 13]], dtype=np.int64)
    refine_face.release()
    src = refine_face._orbital_source(prob, mesh2, "direct", 24 << 20)
    t_q = refine_face._q_tables(prob, mesh2, len(rows))
    u_dev = jnp.asarray(rows / np.asarray(lattice, dtype=np.float64))
    x_full, _ = refine_face._orbitals_at(src, u_dev, len(rows), mesh2, "direct", 24 << 20)
    ridge_d = jnp.asarray(prob.ridge_rel, dtype=jnp.float64)

    face_gram._PROGRAMS.clear()
    g_tiled = face_gram.gram_owner(mesh2, prob.left, prob.right, len(rows), x_full, t_q, src,
                                   ridge_d, room=8e9, stream=True)
    assert any(isinstance(k, tuple) and k[0] == "gram_owner_scan" for k in face_gram._PROGRAMS)
    assert not any(isinstance(k, tuple) and k[0] == "gram" for k in face_gram._PROGRAMS)

    # Reference fallback when room=0.0 (_tile_plan returns None -> _gram_program(stream=True))
    g_fallback = face_gram.gram_owner(mesh2, prob.left, prob.right, len(rows), x_full, t_q, src,
                                      ridge_d, room=0.0, stream=False)
    assert any(isinstance(k, tuple) and k[0] == "gram" and k[5] is True for k in face_gram._PROGRAMS)
    np.testing.assert_allclose(np.asarray(g_tiled), np.asarray(g_fallback), rtol=1e-11, atol=1e-11)

    # 3. refine_face invokes try_split on grad=True even when legacy stream heuristic is True.
    split_calls = []
    real_try_split = face_split.try_split

    def _spy_split(*args, **kwargs):
        split_calls.append(True)
        return real_try_split(*args, **kwargs)

    monkeypatch.setattr(face_split, "try_split", _spy_split)
    # 3 q-slots on 2x2 mesh: gram_bytes=(4+2)*16*16*16=24576, 2*3*16*16=1536 -> 26112 > 0.6*40000=24000 -> stream=True,
    # while owners route requires _owners_matrix_bytes(8, 3, 4) = 4*64*16 = 4096 <= 20000 (fits!).
    sub_idx = np.array([0, nq_base, 2 * nq_base], dtype=np.int64)
    prob_sub = prob._replace(
        kq=kq_slots[sub_idx], q_weight=w_slots[sub_idx], q_vertex=qv_slots[sub_idx], couplings=c_all[sub_idx]
    )
    refine_face.release()
    out_stream = refine_face.value_and_grad_face(prob_sub, rows, lattice, mesh=mesh2, orbitals="direct",
                                                 route="owners", budget=40000.0)
    assert refine_face._STATE["last_route"] == ("owners", True)
    assert len(split_calls) == 1
    assert np.isfinite(out_stream.value)
    refine_face.release()


@pytest.mark.parametrize("trs", [False, True])
def test_project_probes_sharded_multi_v_parity_budget_and_validation(trs):
    """project_probes_sharded with vertices=(1,2,3) matches project_probes on both hoisted and streamed paths,
    uses _update_c_qv_mesh, scales _plan_sharded_probe_batches by n_v, and rejects ns != 4."""
    syn = _make_synthetic_4spinor(kgrid=(3, 1, 1), fft_grid=(6, 6, 4), n_band=4, n_occ=2, seed=111 + int(trs), trs=trs)
    mesh = _mesh_2d()
    n_dev = int(mesh.devices.size)
    psi = syn["psi"]
    nk, nb, ns, ng = psi.shape
    qpts = syn["q_all"][:2]
    kq = syn["kq_all"][:2]
    pm = syn["miller"][0]
    rng = np.random.default_rng(115)
    xi = rng.standard_normal((len(qpts), 4, len(pm))) + 1j * rng.standard_normal((len(qpts), 4, len(pm)))

    # Build a real ShardedCarriedBands carrier (rows_per_dev = nb // n_dev on 4 devs, or nb on 1 dev).
    rpd = max(1, nb // n_dev)
    if trs:
        parents = list(int(k) for k in syn["read_psi"].trs_k_indices)
        slot_of_k = np.asarray(syn["read_psi"].trs_k_parent_pos, dtype=np.int64)
        is_conj_of_k = np.asarray(syn["read_psi"].trs_k_is_conj, dtype=bool)
        k_par_of_k = np.asarray([parents[int(p)] for p in slot_of_k], dtype=np.int64)
        local_data = psi[parents].copy()
    else:
        slot_of_k = np.arange(nk, dtype=np.int64)
        is_conj_of_k = np.zeros(nk, dtype=bool)
        k_par_of_k = np.arange(nk, dtype=np.int64)
        local_data = psi.copy()

    carried = refine_sketch.ShardedCarriedBands(
        local_data, n_rows=nb, rows_per_dev=rpd, mesh=mesh, local_ords=list(range(n_dev)),
    )

    def _read_sh(k):
        return psi[int(k)]

    _read_sh.psi_shape = (nb, ns, ng)
    _read_sh.sharded_carrier = (carried, 0, nb, slot_of_k, is_conj_of_k, k_par_of_k)

    prob_ref = RefineProblem(
        read_psi_G=syn["read_psi"], miller=syn["miller"], live=syn["live"], kpts=syn["kpts"],
        kq=kq, couplings=None, q_weight=np.ones(len(qpts)), left=(0, nb), right=(0, nb), n_occ=2, ridge_rel=1e-9,
    )
    prob_sh = prob_ref._replace(read_psi_G=_read_sh)

    c_ref = np.asarray(
        refine_probes.project_probes(prob_ref, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh, vertices=(1, 2, 3))
    )

    # 1. Hoisted cr_all path + fused _update_c_qv_mesh
    refine_probes.release_probe_caches()
    c_hoist = refine_probes.project_probes_sharded(
        prob_sh, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh, card_bytes=8e9, vertices=(1, 2, 3),
    )
    np.testing.assert_allclose(np.asarray(c_hoist), c_ref, rtol=1e-11, atol=1e-11)
    assert ("upd_c_qv_mesh", mesh, True) in refine_probes._SHARDED_PROBE_CACHE  # True: bands stay sharded
    c_hoist.delete()

    # 2. Streaming cr fallback path (force hoist_cr_all=False via tiny card_bytes)
    c_stream = refine_probes.project_probes_sharded(
        prob_sh, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh, card_bytes=1e3, vertices=(1, 2, 3),
    )
    np.testing.assert_allclose(np.asarray(c_stream), c_ref, rtol=1e-11, atol=1e-11)
    c_stream.delete()

    # 3. _plan_sharded_probe_batches scales lb_loc / pb with n_v
    lb1, pb1, _, _ = refine_probes._plan_sharded_probe_batches(
        nl=128, nr=256, n_p=8, n_s=4, m_r=32, ng_pad=32, ng_p=32, n_dev=4, budget=10e6, n_v=1,
    )
    lb3, pb3, _, _ = refine_probes._plan_sharded_probe_batches(
        nl=128, nr=256, n_p=8, n_s=4, m_r=32, ng_pad=32, ng_p=32, n_dev=4, budget=10e6, n_v=3,
    )
    assert lb3 * pb3 < lb1 * pb1

    # 4. Defensive validation: non-scalar vertices must raise ValueError on ns != 4!
    psi2 = syn["psi_l"]
    carried2 = refine_sketch.ShardedCarriedBands(
        psi2.copy(), n_rows=nb, rows_per_dev=rpd, mesh=mesh, local_ords=list(range(n_dev)),
    )

    def _read_ns2(k):
        return psi2[int(k)]

    _read_ns2.psi_shape = (nb, 2, ng)
    prob_ns2 = prob_ref._replace(read_psi_G=_read_ns2)
    with pytest.raises(ValueError, match="n_s=4"):
        refine_probes.project_probes(prob_ns2, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh, vertices=(1, 2, 3))

    _read_ns2.sharded_carrier = (
        carried2, 0, nb, np.arange(nk, dtype=np.int64), np.zeros(nk, dtype=bool), np.arange(nk, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="n_s=4"):
        refine_probes.project_probes_sharded(
            prob_ns2, qpts, pm, xi, fft_grid=syn["fft_grid"], mesh=mesh, vertices=(1, 2, 3),
        )

    with pytest.raises(ValueError, match="size 4"):
        face_grid._apply_vertex_right(jnp.zeros((2, 2, 3)), 1, axis=1)
    with pytest.raises(ValueError, match="size 16"):
        face_grid._apply_vertex_pair_flat(jnp.zeros((2, 4, 3)), 1, axis=1)


def test_memory_plan_and_face_bytes_estimate_current_vertices():
    """build_kmeans_memory_plan(..., n_vertices=3) scales n_q_eff by 3x and face_bytes_estimate respects n_k_stored."""
    from common.memory_plan import build_kmeans_memory_plan
    from centroid import refine_stage

    common_kw = dict(
        nk_tot=16, nb_window=64, nspinor=4, ngkmax=2048, fft_points=32768,
        n_centroids=4000, oversample=1.0, refine=True, nk_ibz=9, n_occ=16,
        n_judged=24, n_probes=4, mesh_shape=(2, 2),
        budget_bytes=32e9, limit_bytes=40e9, total_bytes=40e9, backend="CUDA",
    )
    plan_v1 = build_kmeans_memory_plan(**common_kw, n_vertices=1)
    plan_v3 = build_kmeans_memory_plan(**common_kw, n_vertices=3)

    ref_v1 = [s for s in plan_v1.stages if "Coulomb refine" in s.name][0]
    ref_v3 = [s for s in plan_v3.stages if "Coulomb refine" in s.name][0]
    assert "9 q" in ref_v1.bottleneck and "x 3 v" not in ref_v1.bottleneck
    assert "9 q x 3 v" in ref_v3.bottleneck
    # At 4000 centroids on 2x2 CUDA (40 GB), 3x q-slots scales owners/host memory significantly!
    assert (ref_v3.peak_bytes > ref_v1.peak_bytes) or (
        (ref_v3.host_peak_bytes or 0.0) > (ref_v1.host_peak_bytes or 0.0)
    )

    # Force Cholesky mesh route (large n_centroids=16000) to verify host_peak_bytes (L_host) scales ~3x!
    chol_kw = dict(common_kw, n_centroids=16000, budget_bytes=32e9, limit_bytes=40e9, total_bytes=40e9)
    p_c1 = build_kmeans_memory_plan(**chol_kw, n_vertices=1)
    p_c3 = build_kmeans_memory_plan(**chol_kw, n_vertices=3)
    s_c1 = [s for s in p_c1.stages if "Coulomb refine" in s.name][0]
    s_c3 = [s for s in p_c3.stages if "Coulomb refine" in s.name][0]
    assert "1-q face Cholesky" in s_c3.bottleneck and "9 q x 3 v" in s_c3.bottleneck
    assert s_c3.host_peak_bytes is not None and s_c1.host_peak_bytes is not None
    assert s_c3.host_peak_bytes > 2.5 * s_c1.host_peak_bytes

    # Verify face_bytes_estimate respects n_k_stored so n_q = 3 * n_k_stored > n_k does not saturate to n_k!
    # Pass orbit_bytes > projection budgets so descent (which contains hoisted TRS gram panels) is the active peak.
    est_stored = refine_stage.face_bytes_estimate(
        n_k=16, n_s=4, n_g=64, n_points=8192, n_q=27, n_probes=4, n_validation=4,
        sketch=(16, 16), n_sketch=256, n_judged=8, n_occ=8, mesh_shape=(2, 2),
        orbit_bytes=25e9, limit_bytes=80e9, route="mesh", q_group=1,
        solver_bytes=0.0, cholesky_mesh=True, provider_context_bytes=0.0,
        n_k_stored=9,
    )
    est_sat = refine_stage.face_bytes_estimate(
        n_k=16, n_s=4, n_g=64, n_points=8192, n_q=27, n_probes=4, n_validation=4,
        sketch=(16, 16), n_sketch=256, n_judged=8, n_occ=8, mesh_shape=(2, 2),
        orbit_bytes=25e9, limit_bytes=80e9, route="mesh", q_group=1,
        solver_bytes=0.0, cholesky_mesh=True, provider_context_bytes=0.0,
        n_k_stored=None,
    )
    assert est_stored < est_sat


def test_bispinor_host_validation_and_wfn_as_numpy(monkeypatch):
    """lift_to_4spinor_host validates shapes strictly; WfnLoader.load_process_local(as_numpy=True) avoids H2D."""
    from pathlib import Path
    from common.bispinor_init import LARGE_BLOCK_LIFT, RAW_KINETIC_BALANCE_LIFT, lift_to_4spinor_host
    from centroid import refine_stage
    from wfn_loader import WfnLoader

    rng = np.random.default_rng(314)
    psi_ok = rng.standard_normal((2, 3, 2, 5)) + 1j * rng.standard_normal((2, 3, 2, 5))
    g_ok = np.zeros((2, 5, 3), dtype=np.float64)
    k_ok = np.zeros((2, 3), dtype=np.float64)
    b_ok = np.eye(3, dtype=np.float64)

    with pytest.raises(ValueError, match="shape"):
        lift_to_4spinor_host(psi_ok[0], g_ok, k_ok, b_ok, representation=RAW_KINETIC_BALANCE_LIFT)
    with pytest.raises(ValueError, match="shape"):
        lift_to_4spinor_host(np.zeros((2, 3, 4, 5)), g_ok, k_ok, b_ok, representation=LARGE_BLOCK_LIFT)
    with pytest.raises(ValueError, match="gvecs"):
        lift_to_4spinor_host(psi_ok, np.zeros((2, 4, 3)), k_ok, b_ok, representation=RAW_KINETIC_BALANCE_LIFT)
    with pytest.raises(ValueError, match="kvecs"):
        lift_to_4spinor_host(psi_ok, g_ok, np.zeros((3, 3)), b_ok, representation=RAW_KINETIC_BALANCE_LIFT)
    with pytest.raises(ValueError, match="bvec_cart_bohr"):
        lift_to_4spinor_host(psi_ok, g_ok, k_ok, np.eye(2), representation=RAW_KINETIC_BALANCE_LIFT)

    # Real WfnLoader.load_process_local(..., as_numpy=True) must return np.ndarray with ZERO jax.device_put!
    fixture_wfn = Path(__file__).resolve().parents[1] / "hsuite" / "fixture" / "WFN.h5"
    wfn = WfnLoader(str(fixture_wfn))
    try:
        ref_dev = wfn.load_process_local(bands=(0, 2), k=[0])
        ref_np = np.asarray(ref_dev, dtype=np.complex128)
        ref_dev.delete()

        def _forbid_put(*args, **kwargs):
            raise AssertionError("jax.device_put must not be called when as_numpy=True")

        monkeypatch.setattr(jax, "device_put", _forbid_put)
        got_np = wfn.load_process_local(bands=(0, 2), k=[0], as_numpy=True)
        assert isinstance(got_np, np.ndarray) and not isinstance(got_np, jax.Array)
        np.testing.assert_array_equal(got_np, ref_np)

        # _load_host_free_dev uses as_numpy=True on real WfnLoader
        got_helper = refine_stage._load_host_free_dev(wfn, bands=(0, 2), k=[0])
        assert isinstance(got_helper, np.ndarray)
        np.testing.assert_array_equal(got_helper, ref_np)
    finally:
        wfn.close()

    # _load_host_free_dev preserves fallback for mock wfn objects that do not accept as_numpy
    class _LegacyMockWfn:
        def load_process_local(self, *, bands, k):
            return np.ones((len(k), bands[1] - bands[0], 1, 4), dtype=np.complex128)

    mock_out = refine_stage._load_host_free_dev(_LegacyMockWfn(), bands=(0, 2), k=[0])
    assert isinstance(mock_out, np.ndarray) and mock_out.shape == (1, 2, 1, 4)


def test_current_mode_reporting_fmt_mev_and_defensive_checks():
    """Verify current-mode _exchange_text, consolidated _fmt_mev(0.0), receipt_line vertices, and q_vertex guards."""
    from types import SimpleNamespace
    from centroid import kmeans_cli, refine_stage

    # Consolidated _fmt_mev formatting including 0.0
    for val, expected in ((0.0, "0.00"), (3.21, "3.21"), (0.0198, "0.0198"), (3.1e-5, "3.10e-05")):
        assert refine_stage._fmt_mev(val) == expected
        assert kmeans_cli._fmt_mev(val) == expected

    # Current-mode _exchange_text omits charge tolerance ('5 meV asked')
    rec = dict(step="face", validation_probes=(7, 1), x_near=0.0198, x_near_max=0.0403, x_near_bands=12)
    txt_cur = kmeans_cli._exchange_text(rec, 5.0, 1, 1, False, False, is_current=True)
    assert "0.0198 meV rms (max 0.0403)" in txt_cur
    assert "(transverse exchange)" in txt_cur
    assert "5 meV asked" not in txt_cur
    assert "not met" not in txt_cur

    txt_cur_rms = kmeans_cli._exchange_text(rec, 5.0, 2, 3, True, False, rms_limit=0.05, is_current=True)
    assert "RMS < 0.05 meV required. Start 2 met it." in txt_cur_rms
    assert "5 meV asked" not in txt_cur_rms

    # receipt_line appends x 3 vertices in current mode, leaves scalar mode unchanged
    base_rc = dict(
        j_start=1e-2, j_end=1e-3, evals=10, iterates=5, stop="rule", last_decrease=0.01,
        probes=(3, 1), q_eval=5, n_q=9, sys_dim=2, seed=0,
    )
    assert "q stars 5/9, sys_dim" in refine_stage.receipt_line(dict(base_rc, n_vertices=1))
    assert "q stars 5/9 x 3 vertices, sys_dim" in refine_stage.receipt_line(dict(base_rc, n_vertices=3))

    # select_continuation_q_subset validates len(q_vertex)
    with pytest.raises(ValueError, match="q_vertex"):
        refine_face.select_continuation_q_subset(
            np.array([[0, 1], [1, 0]]), np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
            np.array([1.0, 1.0]), q_vertex=np.array([1]),
        )

    # exchange_sums_face validates exact.q_vertex == problem.q_vertex
    p1 = RefineProblem(
        read_psi_G=None, miller=np.zeros((1, 1, 3)), live=np.ones((1, 1), bool),
        kpts=np.zeros((1, 3)), kq=np.zeros((2, 1), np.int32),
        couplings=np.zeros((2, 2, 1, 1, 1)), q_weight=np.ones(2), left=(0, 1), right=(0, 1),
        n_occ=1, ridge_rel=1e-9, q_vertex=np.array([1, 2], dtype=np.int32),
    )
    p2 = p1._replace(q_vertex=np.array([1, 3], dtype=np.int32))
    with pytest.raises(ValueError, match="Lorentz vertices"):
        refine_face.exchange_sums_face(p1, p2, np.zeros((1, 3), np.int64), (4, 4, 4), mesh=_mesh_1d(1))

    # kmeans_settings_rows formats CURRENT_COUNT_SCALE dynamically
    args_s = SimpleNamespace(
        n_centroids=count_rule.AUTO_COUNT, n_centroids_default=True, oversample=3.0,
        density_mode="current", tolerance=5.0, start="auto", refine="auto",
        seed=0, fit_window=None, input=None, no_symmetries=False,
        weight_power=5.0 / 6.0, sketch_rows=0, sketch_block=0, sketch_gamma=0.7,
        starts=0, semicore_bands=None,
    )
    s_rows = production_output.kmeans_settings_rows(args_s, source=lambda *f: "default")
    assert any(f"{count_rule.CURRENT_COUNT_SCALE:g}x the charge count rule" in r.effect for r in s_rows)

