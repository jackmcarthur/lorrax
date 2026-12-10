"""Unit & dense-oracle verification tests for cRPA mask, tangential downfold,
dynamical direct BSE, pole-window diagnostics, Real-PCG orbital response,
omitted GW vertex K_dW (stat-W and i*nu), and Phi-derivable SOSEX.

Every numerical operator is verified against an independent dense 4-index
reference on a multi-k (2x2x1), spinor (nspinor=2), broken-TRS complex system.
"""
from __future__ import annotations

# Canonical bootstrap before importing jax
from runtime import bootstrap
bootstrap()

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common.collectives import device_put_process_local, gather_to_host, single_device_mesh
from bse.bse_dynamical import (
    dynamical_direct_matvec,
    dynamical_direct_subspace_rr,
    orbital_spectral_moments,
    screening_sensitivity_and_pole_windows,
    solve_nonlinear_subspace,
    solve_orbital_response_minres,
    solve_orbital_response_pcg,
)
from bse.bse_io import make_w_densifier
from bse.bse_ring_comm import make_bse_shardings
from bse.bse_vertex import (
    k_dw_cohsex_subspace_rr,
    k_dw_subspace_rr,
    sosex_sigma_and_kernel_subspace,
)
from gw.downfold import BandWindow
from gw.downfold_tangential import (
    compress_tangential_poles_1q,
    project_tangential_factor_1q,
    validate_downfolded_tangential_window,
)
from gw.gw_config import parse_chi0_mask_bands
from gw.response_bank import crpa_mask_blocks
from symmetry_maps import QirrTables


def _make_mesh() -> Mesh:
    import os
    if int(os.environ.get("SLURM_NTASKS", "1") or "1") > 1:
        from runtime import initialize_communicator_stack
        initialize_communicator_stack()
    devs = jax.devices()
    if len(devs) >= 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return single_device_mesh()


def _kgrid_tables(kgrid: tuple[int, int, int]):
    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    ijk = np.stack(
        np.meshgrid(np.arange(nkx), np.arange(nky), np.arange(nkz), indexing="ij"),
        axis=-1,
    ).reshape(nk, 3)

    def _flat(c):
        return (c[..., 0] * nky + c[..., 1]) * nkz + c[..., 2]

    add = _flat((ijk[:, None, :] + ijk[None, :, :]) % np.array([nkx, nky, nkz])[None, None, :])
    diff = _flat((ijk[:, None, :] - ijk[None, :, :]) % np.array([nkx, nky, nkz])[None, None, :])
    minus = _flat((-ijk) % np.array([nkx, nky, nkz])[None, :])
    return add, diff, minus


def _build_broken_trs_fixture(mesh_xy: Mesh, *, seed: int = 42):
    """Build a small 2x2x1, nspinor=2, broken-TRS complex ISDF-BSE + tangential pole fixture."""
    rng = np.random.default_rng(seed)
    kgrid = (2, 2, 1)
    nk = 4
    nv, nc, ns = 2, 2, 2
    nb = nv + nc
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nmu = max(4, 2 * int(np.lcm(px, py)))
    n_poles = max(4, 2 * int(np.lcm(px, py)))

    add, diff, minus = _kgrid_tables(kgrid)
    psi = (rng.standard_normal((nk, nb, ns, nmu))
           + 1j * rng.standard_normal((nk, nb, ns, nmu))) / np.sqrt(ns * nmu)
    eps_v = np.sort(-1.6 + 0.35 * rng.standard_normal((nk, nv)), axis=1)
    eps_c = np.sort(+1.8 + 0.35 * rng.standard_normal((nk, nc)), axis=1)

    # Broken-TRS bare Coulomb V_q: Hermitian, V(-q) = V(q)^T
    V_q = np.zeros((nk, nmu, nmu), dtype=np.complex128)
    for q in range(nk):
        qm = minus[q]
        if q < qm:
            A = rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))
            H = (A @ A.conj().T) * 0.08 + 0.1 * np.eye(nmu)
            V_q[q] = H
            V_q[qm] = H.T
        elif q == qm:
            A = rng.standard_normal((nmu, nmu))
            V_q[q] = (A @ A.T) * 0.08 + 0.1 * np.eye(nmu)

    # Broken-TRS ordered tangential poles: b_q (nk, nmu, n_poles), om_q (nk, n_poles) > 0
    b_q = (rng.standard_normal((nk, nmu, n_poles))
           + 1j * rng.standard_normal((nk, nmu, n_poles))) * 0.12
    om_q = np.sort(rng.uniform(0.6, 5.5, size=(nk, n_poles)), axis=1)

    # Static Wc(q, 0) = -sum_j b_j(q) b_j(q)^H / (2 om_j^2) - [same at -q]^T
    Wc0_q = np.zeros((nk, nmu, nmu), dtype=np.complex128)
    for q in range(nk):
        qm = minus[q]
        wp = -1.0 / (2.0 * om_q[q] ** 2)
        wm = -1.0 / (2.0 * om_q[qm] ** 2)
        Wc0_q[q] = ((b_q[q] * wp[None, :]) @ b_q[q].conj().T
                    + ((b_q[qm] * wm[None, :]) @ b_q[qm].conj().T).T)
    W0_q = V_q + Wc0_q

    def mo_chem(M_q, p, kp, r, kr, s, ks, t, kt):
        """(p kp, r kr | M_{kp-kr} | s ks, t kt) = (1/nk) rho_pr(mu) M_q[mu, nu] rho_st(nu)."""
        q = diff[kp, kr]
        rho1 = np.einsum("sm,sm->m", psi[kp, p].conj(), psi[kr, r])
        rho2 = np.einsum("sn,sn->n", psi[ks, s].conj(), psi[kt, t])
        return (rho1 @ M_q[q] @ rho2) / nk

    # Place sharded BSE bundle & pole_model on mesh_xy
    sh = make_bse_shardings(mesh_xy)
    psi_v_X = device_put_process_local(psi[:, :nv], sh.psi_x)
    psi_v_Y = device_put_process_local(psi[:, :nv], sh.psi_y)
    psi_c_X = device_put_process_local(psi[:, nv:], sh.psi_x)
    psi_c_Y = device_put_process_local(psi[:, nv:], sh.psi_y)
    eps_v_d = device_put_process_local(eps_v, sh.eps)
    eps_c_d = device_put_process_local(eps_c, sh.eps)

    W0_5d_np = W0_q.transpose(1, 2, 0).reshape(nmu, nmu, *kgrid)
    V_5d_np = V_q.transpose(1, 2, 0).reshape(nmu, nmu, *kgrid)
    W0_5d = device_put_process_local(W0_5d_np, sh.W)
    V_5d = device_put_process_local(V_5d_np, sh.W)
    W0_R = make_w_densifier(mesh_xy, sh.W.spec, kgrid, output="R")(W0_5d)
    V_q0 = device_put_process_local(V_q[0], sh.V)

    bse_data = {
        "kgrid": kgrid,
        "n_val": nv,
        "n_cond": nc,
        "psi_v_X": psi_v_X,
        "psi_v_Y": psi_v_Y,
        "psi_c_X": psi_c_X,
        "psi_c_Y": psi_c_Y,
        "eps_v": eps_v_d,
        "eps_c": eps_c_d,
        "W_q": W0_5d,
        "W_R": W0_R,
        "V_q": V_5d,
        "V_q0": V_q0,
    }

    # Trivial full-BZ QirrTables for pole_model
    q_frac = np.stack(
        np.meshgrid(np.arange(kgrid[0]), np.arange(kgrid[1]), np.arange(kgrid[2]), indexing="ij"),
        axis=-1,
    ).reshape(nk, 3) / np.array(kgrid, dtype=np.float64)[None, :]
    qirr = QirrTables(
        irr_idx_q=np.arange(nk, dtype=np.int32),
        sym_idx_q=np.zeros((nk,), dtype=np.int32),
        q_irr_frac=q_frac,
        sym_perm=np.arange(nmu, dtype=np.int32)[None, :],
        L_table=np.zeros((1, nmu, 3), dtype=np.int32),
        n_sym_spatial=1,
    )
    pole_model = {
        "representation": "scalar-ordered-ph",
        "ordered": True,
        "b_irr": device_put_process_local(b_q, NamedSharding(mesh_xy, P(None, "x", "y"))),
        "poles2": om_q ** 2,
        "omega": om_q,
        "active": np.ones((nk, n_poles), dtype=bool),
        "K": np.full((nk,), n_poles, dtype=np.int64),
        "Kmax": n_poles,
        "K_pad": n_poles,
        "n_mu_logical": nmu,
        "mu_pad": nmu,
        "n_q_irr": nk,
        "kgrid": kgrid,
        "qirr": qirr,
        "q_irr_full_idx": np.arange(nk, dtype=np.int64),
    }

    return {
        "kgrid": kgrid,
        "nk": nk,
        "nv": nv,
        "nc": nc,
        "nb": nb,
        "ns": ns,
        "nmu": nmu,
        "add": add,
        "diff": diff,
        "minus": minus,
        "psi": psi,
        "eps_v": eps_v,
        "eps_c": eps_c,
        "V_q": V_q,
        "Wc0_q": Wc0_q,
        "W0_q": W0_q,
        "b_q": b_q,
        "om_q": om_q,
        "mo_chem": mo_chem,
        "bse_data": bse_data,
        "pole_model": pole_model,
    }


def test_crpa_chi0_mask_partition():
    """Verify exact two-block positive partition and syntax parsing for chi0_mask_bands."""
    assert parse_chi0_mask_bands("") is None
    assert parse_chi0_mask_bands(None) is None
    assert parse_chi0_mask_bands("32:48, 48:52") == (32, 48, 48, 52)
    with pytest.raises(ValueError, match="GATE chi0_mask_bands_syntax"):
        parse_chi0_mask_bands("bad_syntax")
    with pytest.raises(ValueError, match="GATE chi0_mask_bands_range"):
        parse_chi0_mask_bands("10:5,12:15")

    nk, nb = 4, 12
    energy = np.tile(np.linspace(-4.0, 6.0, nb), (nk, 1))
    f = np.zeros((nk, nb))
    f[:, :5] = 1.0
    u = 1.0 - f
    mask = (2, 5, 5, 8)
    blocks = crpa_mask_blocks(energy, f, u, mask, band_start=0)
    assert len(blocks) == 2

    # Verify sum_b f_b u_b^T == f u^T - (f*in_v)(u*in_c)^T identically
    got = sum(b["f"][:, :, None] * b["u"][:, None, :] for b in blocks)
    band = np.arange(nb)[None, :]
    in_v = (band >= 2) & (band < 5)
    in_c = (band >= 5) & (band < 8)
    expected = f[:, :, None] * u[:, None, :] - (f * in_v)[:, :, None] * (u * in_c)[:, None, :]
    np.testing.assert_allclose(got, expected, atol=0.0, rtol=0.0)
    for b in blocks:
        assert np.all(b["f"] >= 0.0) and np.all(b["u"] >= 0.0) and b["lo"] > 0.0


def test_downfold_tangential_broken_trs_and_compression():
    """Verify b_S(q) = T(q) b_L(q) and asymmetric window gate on mesh."""
    with pytest.raises(ValueError, match="GATE downfold_tangential_asymmetric_window"):
        validate_downfolded_tangential_window(BandWindow(left=(0, 4), right=(2, 6)))
    validate_downfolded_tangential_window(BandWindow(left=(0, 6), right=(0, 6)))

    mesh = _make_mesh()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    div = int(np.lcm(px, py))
    mu_L, mu_S, K = 4 * div, 2 * div, 4 * div
    rng = np.random.default_rng(101)
    T_np = rng.standard_normal((1, mu_S, mu_L)) + 1j * rng.standard_normal((1, mu_S, mu_L))
    b_L_np = rng.standard_normal((1, mu_L, K)) + 1j * rng.standard_normal((1, mu_L, K))
    face = NamedSharding(mesh, P(None, "x", "y"))
    b_S = project_tangential_factor_1q(
        device_put_process_local(T_np, face),
        device_put_process_local(b_L_np, face),
        mesh,
        mu_L_logical=mu_L,
    )
    np.testing.assert_allclose(gather_to_host(b_S), T_np @ b_L_np, rtol=1e-12, atol=1e-12)

    # Check static-preserving Ritz compression when target_k < K
    poles2 = np.sort(rng.uniform(0.5, 40.0, size=(K,))) ** 2
    b_cmp, p2_cmp, k_cmp = compress_tangential_poles_1q(
        b_S, poles2, K, target_k=min(mu_S + 2, K - 1), mu_S_logical=mu_S,
        mesh_xy=mesh, optical_cutoff_ev=5.0,
    )
    assert k_cmp <= min(mu_S + 2, K - 1)
    b_s_h = np.asarray(gather_to_host(b_S))[0]
    b_c_h = np.asarray(gather_to_host(b_cmp))[0, :, :k_cmp]
    wc0_orig = -((b_s_h / (2.0 * poles2)[None, :]) @ b_s_h.conj().T)
    wc0_cmp = -((b_c_h / (2.0 * p2_cmp[:k_cmp])[None, :]) @ b_c_h.conj().T)
    rel = np.linalg.norm(wc0_cmp - wc0_orig) / np.linalg.norm(wc0_orig)
    assert rel < 1e-11


def test_dynamical_direct_and_pole_windows_vs_dense_oracle():
    """Verify Delta H_dyn^W(Omega) RR, matvec, and pole-window sum rule vs dense 4-index poles."""
    mesh = _make_mesh()
    fx = _build_broken_trs_fixture(mesh, seed=17)
    rng = np.random.default_rng(19)
    sh = make_bse_shardings(mesh)
    M, nc, nv, nk = 3, fx["nc"], fx["nv"], fx["nk"]
    X_np = rng.standard_normal((M, nc, nv, nk)) + 1j * rng.standard_normal((M, nc, nv, nk))
    X_dev = device_put_process_local(X_np, sh.X)
    Omega = 1.25

    # Exact dense 4-index pole sum
    H_ex = np.zeros((M, M), dtype=np.complex128)
    psi_c, psi_v = fx["psi"][:, nv:], fx["psi"][:, :nv]
    ec, ev, b_q, om_q = fx["eps_c"], fx["eps_v"], fx["b_q"], fx["om_q"]
    diff, minus = fx["diff"], fx["minus"]
    for k in range(nk):
        for kp in range(nk):
            q = diff[k, kp]
            qm = minus[q]
            for c in range(nc):
                for v in range(nv):
                    for cp in range(nc):
                        for vp in range(nv):
                            rc = np.einsum("sm,sm->m", psi_c[k, c].conj(), psi_c[kp, cp])
                            rv = np.einsum("sm,sm->m", psi_v[kp, vp].conj(), psi_v[k, v])
                            den_p = om_q[q] + ec[kp, cp] - ev[k, v] - Omega
                            elem_p = np.sum((rc @ b_q[q]) * (b_q[q].conj().T @ rv) / (2.0 * om_q[q] * den_p))
                            den_m = om_q[qm] + ec[k, c] - ev[kp, vp] - Omega
                            elem_m = np.sum((rc @ b_q[qm].conj()) * (b_q[qm].T @ rv) / (2.0 * om_q[qm] * den_m))
                            stat_elem = -(rc @ fx["Wc0_q"][q] @ rv)
                            H_ex += ((elem_p + elem_m - stat_elem) / nk) * np.outer(
                                X_np[:, c, v, k].conj(), X_np[:, cp, vp, kp]
                            )

    rr = dynamical_direct_subspace_rr(X_dev, fx["pole_model"], fx["bse_data"], mesh, n_tau=24)
    H_got = rr["eval_delta_h"](Omega)
    rel_rr = np.max(np.abs(H_got - H_ex)) / np.max(np.abs(H_ex))
    assert rel_rr < 1e-8
    assert np.max(np.abs(H_got - H_got.conj().T)) < 1e-13

    # Verify matrix-free dynamical_direct_matvec matches RR projection
    Y_mv = dynamical_direct_matvec(X_dev, Omega, fx["pole_model"], fx["bse_data"], mesh, n_tau=24)
    H_mv = np.einsum("acvk,bcvk->ab", X_np.conj(), np.asarray(gather_to_host(Y_mv)))
    rel_mv = np.max(np.abs(H_mv - H_ex)) / np.max(np.abs(H_ex))
    assert rel_mv < 1e-8

    # Verify pole-window sum rule to machine precision
    pw = screening_sensitivity_and_pole_windows(
        X_dev, fx["pole_model"], fx["bse_data"], mesh,
        windows_ev=((0.0, 20.0), (20.0, 45.0), (45.0, float("inf"))),
    )
    assert pw["sum_rule_max_err_ry"] < 1e-12

    # Verify nonlinear subspace solver runs cleanly
    H0 = np.diag([1.0, 1.5, 2.0]).astype(np.complex128)
    nl = solve_nonlinear_subspace(H0, rr["eval_delta_h"], n_iter=6)
    assert nl["evals_sc_ry"].shape == (M,)


def test_real_pcg_orbital_response_vs_dense():
    """Verify Real-PCG on R-linear SPD F(X) = A X + B conj(X) = rhs vs dense real 2N solve."""
    mesh = _make_mesh()
    sh = make_bse_shardings(mesh)
    rng = np.random.default_rng(23)
    nc, nv, nk = 2, 2, 4
    N = nc * nv * nk
    # Build random complex Hermitian A (SPD) and complex symmetric B with ||B|| < ||A||
    M1 = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    A = M1 @ M1.conj().T + 5.0 * np.eye(N)
    M2 = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    B = 0.08 * (M2 + M2.T)

    # Dense 2N real representation of F(X) = A X + B conj(X)
    F_real = np.block([
        [A.real + B.real, -A.imag + B.imag],
        [A.imag + B.imag, A.real - B.real],
    ])
    rhs_np = (rng.standard_normal((1, nc, nv, nk)) + 1j * rng.standard_normal((1, nc, nv, nk)))
    rhs_vec = rhs_np.reshape(N)
    x_real = np.linalg.solve(F_real, np.concatenate([rhs_vec.real, rhs_vec.imag]))
    x_ref = (x_real[:N] + 1j * x_real[N:]).reshape(1, nc, nv, nk)

    def apply_F(X_dev):
        xv = np.asarray(gather_to_host(X_dev), dtype=np.complex128).reshape(N)
        yv = (A @ xv + B @ np.conj(xv)).reshape(1, nc, nv, nk)
        return device_put_process_local(yv, sh.X)

    diag_d = device_put_process_local(np.diag(A).real.reshape(1, nc, nv, nk), sh.X)
    rhs_d = device_put_process_local(rhs_np, sh.X)
    sol = solve_orbital_response_pcg(apply_F, rhs_d, diag_d, mesh, rtol=1e-11, max_iter=100)
    assert sol["converged"]
    np.testing.assert_allclose(gather_to_host(sol["x"]), x_ref, rtol=1e-9, atol=1e-9)

    # Verify Real-MINRES matches dense reference on the same R-linear full-BSE system
    sol_mr = solve_orbital_response_minres(apply_F, rhs_d, diag_d, mesh, rtol=1e-11, max_iter=100)
    assert sol_mr["converged"]
    np.testing.assert_allclose(gather_to_host(sol_mr["x"]), x_ref, rtol=1e-9, atol=1e-9)

    # Also test spectral moments sum rule on TDA A
    evals, evecs = np.linalg.eigh(A)
    X_sub = device_put_process_local(evecs.T.reshape(N, nc, nv, nk), sh.X)
    moms = orbital_spectral_moments(
        rhs_d, evals, X_sub, mesh,
        apply_A_minus_B=lambda v: device_put_process_local(
            (A @ np.asarray(gather_to_host(v)).reshape(N)).reshape(1, nc, nv, nk), sh.X
        ),
        X_static_resp=device_put_process_local(
            np.linalg.solve(A, rhs_vec).reshape(1, nc, nv, nk), sh.X
        ),
    )
    np.testing.assert_allclose(moms["m0_sub"], moms["m0_full"], rtol=1e-11)
    np.testing.assert_allclose(moms["m1_sub_ry"], moms["m1_full_ry"], rtol=1e-11)
    np.testing.assert_allclose(moms["m_neg1_sub_ry_inv"], moms["m_neg1_full_ry_inv"], rtol=1e-11)


def test_k_dw_4channel_and_static_limit_inu_vs_dense_oracle():
    """Verify 4-channel K_dW^{stat-W}(Omega) vs dense 4-index MO AND K_dW^{i*nu}(0) static limit."""
    mesh = _make_mesh()
    fx = _build_broken_trs_fixture(mesh, seed=31)
    rng = np.random.default_rng(37)
    sh = make_bse_shardings(mesh)
    M, nc, nv, nk = 3, fx["nc"], fx["nv"], fx["nk"]
    X_np = rng.standard_normal((M, nc, nv, nk)) + 1j * rng.standard_normal((M, nc, nv, nk))
    X_dev = device_put_process_local(X_np, sh.X)
    Omega = 1.1

    # Dense 4-index MO reference for A1, A2, B1, B2
    ec, ev, W0_q, mo = fx["eps_c"], fx["eps_v"], fx["W0_q"], fx["mo_chem"]
    diff, add = fx["diff"], fx["add"]
    A1_ex = np.zeros((M, M), dtype=np.complex128)
    A2_ex = np.zeros((M, M), dtype=np.complex128)
    B1_ex = np.zeros((M, M), dtype=np.complex128)
    B2_ex = np.zeros((M, M), dtype=np.complex128)
    for k in range(nk):
        for kp in range(nk):
            for q in range(nk):
                k1 = diff[k, q]
                k2_ph = diff[kp, q]
                k2_pp = add[kp, q]
                for c in range(nc):
                    for v in range(nv):
                        for cp in range(nc):
                            for vp in range(nv):
                                bk = np.outer(X_np[:, c, v, k].conj(), X_np[:, cp, vp, kp])
                                for c1 in range(nc):
                                    for v1 in range(nv):
                                        w1 = mo(W0_q, nv + c, k, nv + c1, k1, v1, k2_ph, nv + cp, kp)
                                        w2 = mo(W0_q, vp, kp, v1, k2_ph, nv + c1, k1, v, k)
                                        A2_ex += (w1 * w2 / ((ec[k1, c1] - ev[k2_ph, v1]) + (ec[kp, cp] - ev[k, v]) - Omega)) * bk
                                        w1a = mo(W0_q, nv + c, k, v1, k1, nv + c1, k2_ph, nv + cp, kp)
                                        w2a = mo(W0_q, vp, kp, nv + c1, k2_ph, v1, k1, v, k)
                                        A1_ex += (w1a * w2a / ((ec[k2_ph, c1] - ev[k1, v1]) + (ec[k, c] - ev[kp, vp]) - Omega)) * bk
                                for c1 in range(nc):
                                    for c2 in range(nc):
                                        w1 = mo(W0_q, nv + c, k, nv + c1, k1, vp, kp, nv + c2, k2_pp)
                                        w2 = mo(W0_q, nv + c2, k2_pp, nv + cp, kp, nv + c1, k1, v, k)
                                        B1_ex += (w1 * w2 / ((ec[k1, c1] - ev[k, v]) + (ec[k2_pp, c2] - ev[kp, vp]) - Omega)) * bk
                                for v1 in range(nv):
                                    for v2 in range(nv):
                                        w1 = mo(W0_q, nv + c, k, v1, k1, vp, kp, v2, k2_pp)
                                        w2 = mo(W0_q, v2, k2_pp, nv + cp, kp, v1, k1, v, k)
                                        B2_ex += (w1 * w2 / ((ec[k, c] - ev[k1, v1]) + (ec[kp, cp] - ev[k2_pp, v2]) - Omega)) * bk

    # Pass zero-pole model + V_q = W0_q to ALSO test K_dW^{i*nu}(0) in the static W limit!
    zero_pole = dict(fx["pole_model"], b_irr=jnp.zeros_like(fx["pole_model"]["b_irr"]))
    res = k_dw_subspace_rr(
        X_dev, fx["bse_data"], mesh,
        W0_q_5d=fx["bse_data"]["W_q"],
        pole_model=zero_pole,
        V_q_5d=fx["bse_data"]["W_q"],
        n_tau=20,
        n_nu=24,
    )
    st = res["eval_stat_w"](Omega)
    for name, got, ex in (("A1", st["A1"], A1_ex), ("A2", st["A2"], A2_ex),
                          ("B1", st["B1"], B1_ex), ("B2", st["B2"], B2_ex)):
        rel = np.max(np.abs(got - ex)) / np.max(np.abs(ex))
        assert rel < 1e-7, f"K_dW channel {name} rel_err={rel:.2e}"

    # Verify static-W limit of K_dW^{i*nu}(0) == K_dW^{stat-W}(0)
    st0 = res["eval_stat_w"](0.0)
    rel_inu = np.max(np.abs(res["K_inu_total"] - st0["K_tot"])) / np.max(np.abs(st0["K_tot"]))
    assert rel_inu < 1e-5, f"K_dW^inu static-W limit rel_err={rel_inu:.2e}"

    # Verify static COHSEX K_dW smoke & Hermiticity
    csx = k_dw_cohsex_subspace_rr(
        X_dev, fx["bse_data"], mesh, W0_q_5d=fx["bse_data"]["W_q"], n_tau=16
    )
    assert csx["K_cohsex_total"].shape == (M, M)
    np.testing.assert_allclose(
        csx["K_cohsex_total"], csx["K_cohsex_total"].conj().T, atol=1e-12
    )
    np.testing.assert_allclose(
        csx["K_cohsex_total"], csx["K_cohsex_sex"] + csx["K_cohsex_coh"], atol=1e-12
    )


def test_sosex_sigma_and_3diagram_kernel_vs_dense_oracle():
    """Verify ISDF SOSEX Sigma^(2x) (2p1h+2h1p) AND K_pp, K_hh, K_ph^(2x) vs dense 4-index MO."""
    mesh = _make_mesh()
    fx = _build_broken_trs_fixture(mesh, seed=41)
    rng = np.random.default_rng(43)
    sh = make_bse_shardings(mesh)
    M, nc, nv, nk = 2, fx["nc"], fx["nv"], fx["nk"]
    X_np = rng.standard_normal((M, nc, nv, nk)) + 1j * rng.standard_normal((M, nc, nv, nk))
    X_dev = device_put_process_local(X_np, sh.X)
    Omega = 0.85

    ec, ev, W0_q, mo = fx["eps_c"], fx["eps_v"], fx["W0_q"], fx["mo_chem"]
    diff = fx["diff"]

    # Dense 4-index oracle for Sig_c (2p1h, 2h1p), Sig_v (2p1h, 2h1p), K_pp, K_hh, K_ph
    sig_c_2p_ex = np.zeros((nk, nc, nc), dtype=np.complex128)
    sig_c_2h_ex = np.zeros((nk, nc, nc), dtype=np.complex128)
    sig_v_2p_ex = np.zeros((nk, nv, nv), dtype=np.complex128)
    sig_v_2h_ex = np.zeros((nk, nv, nv), dtype=np.complex128)
    K_pp_ex = np.zeros((M, M), dtype=np.complex128)
    K_hh_ex = np.zeros((M, M), dtype=np.complex128)
    K_ph_ex = np.zeros((M, M), dtype=np.complex128)

    for k in range(nk):
        for q1 in range(nk):
            k1 = diff[k, q1]
            for q2 in range(nk):
                k2 = diff[k, q2]
                k3 = diff[k1, q2]
                # Self-energies
                for c in range(nc):
                    for cp in range(nc):
                        for a in range(nc):
                            for b in range(nc):
                                for i in range(nv):
                                    w1 = mo(W0_q, nv + c, k, nv + a, k1, i, k3, nv + b, k2)
                                    w2 = mo(W0_q, nv + a, k1, i, k3, nv + b, k2, nv + cp, k)
                                    sig_c_2p_ex[k, c, cp] += -w1 * w2 / (ec[k, c] + ev[k3, i] - ec[k1, a] - ec[k2, b])
                        for i in range(nv):
                            for j in range(nv):
                                for a in range(nc):
                                    w1 = mo(W0_q, nv + c, k, i, k1, nv + a, k3, j, k2)
                                    w2 = mo(W0_q, i, k1, nv + a, k3, j, k2, nv + cp, k)
                                    sig_c_2h_ex[k, c, cp] += -w1 * w2 / (ec[k, c] + ec[k3, a] - ev[k1, i] - ev[k2, j])
                for v in range(nv):
                    for vp in range(nv):
                        for a in range(nc):
                            for b in range(nc):
                                for i in range(nv):
                                    w1 = mo(W0_q, v, k, nv + a, k1, i, k3, nv + b, k2)
                                    w2 = mo(W0_q, nv + a, k1, i, k3, nv + b, k2, vp, k)
                                    sig_v_2p_ex[k, v, vp] += -w1 * w2 / (ev[k, v] + ev[k3, i] - ec[k1, a] - ec[k2, b])
                        for i in range(nv):
                            for j in range(nv):
                                for a in range(nc):
                                    w1 = mo(W0_q, v, k, i, k1, nv + a, k3, j, k2)
                                    w2 = mo(W0_q, i, k1, nv + a, k3, j, k2, vp, k)
                                    sig_v_2h_ex[k, v, vp] += -w1 * w2 / (ev[k, v] + ec[k3, a] - ev[k1, i] - ev[k2, j])

                # 3 kernel diagrams (kp = k3 for pp/hh; kp = k1 for ph)
                kp = k3
                for c in range(nc):
                    for v in range(nv):
                        for cp in range(nc):
                            for vp in range(nv):
                                bk_pp = np.outer(X_np[:, c, v, k].conj(), X_np[:, cp, vp, kp])
                                for a in range(nc):
                                    for b in range(nc):
                                        w1 = mo(W0_q, nv + c, k, nv + a, k1, vp, kp, nv + b, k2)
                                        w2 = mo(W0_q, nv + a, k1, nv + cp, kp, nv + b, k2, v, k)
                                        K_pp_ex += (-w1 * w2 / (Omega + ev[k, v] + ev[kp, vp] - ec[k1, a] - ec[k2, b])) * bk_pp
                                for i in range(nv):
                                    for j in range(nv):
                                        w2_c = mo(W0_q, v, k, i, k1, nv + cp, kp, j, k2)
                                        w1_c = mo(W0_q, i, k1, vp, kp, j, k2, nv + c, k)
                                        K_hh_ex += (-np.conj(w2_c) * np.conj(w1_c) / (Omega + ev[k1, i] + ev[k2, j] - ec[k, c] - ec[kp, cp])) * bk_pp
                                bk_ph = np.outer(X_np[:, c, v, k].conj(), X_np[:, cp, vp, k1])
                                for a in range(nc):
                                    for i in range(nv):
                                        d_ph = Omega + ev[k, v] + ev[k3, i] - ec[k1, cp] - ec[k2, a]
                                        w1a = mo(W0_q, nv + c, k, nv + cp, k1, i, k3, nv + a, k2)
                                        w2a = np.conj(mo(W0_q, v, k, nv + a, k2, i, k3, vp, k1))
                                        w1b = mo(W0_q, nv + c, k, nv + a, k2, i, k3, nv + cp, k1)
                                        w2b = mo(W0_q, nv + a, k2, i, k3, vp, k1, v, k)
                                        inc = ((w1a * w2a + w1b * w2b) / d_ph) * bk_ph
                                        K_ph_ex += inc + inc.conj().T

    got = sosex_sigma_and_kernel_subspace(
        X_dev, fx["bse_data"], mesh,
        W_a_q_5d=fx["bse_data"]["W_q"],
        omega_ry=Omega,
    )
    for name, g, ex in (
        ("sig_c_2p1h", got["sig_c_2p1h_ry"], sig_c_2p_ex),
        ("sig_c_2h1p", got["sig_c_2h1p_ry"], sig_c_2h_ex),
        ("sig_v_2p1h", got["sig_v_2p1h_ry"], sig_v_2p_ex),
        ("sig_v_2h1p", got["sig_v_2h1p_ry"], sig_v_2h_ex),
        ("K_pp_dir", got["K_pp_dir_ry"], K_pp_ex),
        ("K_hh_dir", got["K_hh_dir_ry"], K_hh_ex),
        ("K_ph_2x", got["K_ph_2x_ry"], K_ph_ex),
    ):
        rel = np.max(np.abs(g - ex)) / max(1e-30, np.max(np.abs(ex)))
        assert rel < 1e-11, f"SOSEX {name} rel_err={rel:.2e}"
