"""Unit and physics-parity tests for true G-space f-sum-rule HL-PPM -> ISDF."""
from __future__ import annotations

from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

RYD_TO_EV = 13.605693122994


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Expected >= 4 JAX devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _build_epm_crystal(
    material: str = "Si",
    kgrid: tuple[int, int, int] = (2, 2, 2),
    ecutwfc_ry: float = 6.0,
    n_bands: int = 10,
) -> dict:
    """Self-contained 3D empirical-pseudopotential crystal (Diamond Si or Zincblende GaAs)."""
    if material == "Si":
        a = 10.263
        vs = {3: -0.21, 8: 0.04, 11: 0.08}
        va = {}
    elif material == "GaAs":
        a = 10.683
        vs = {3: -0.23, 8: 0.01, 11: 0.06}
        va = {3: 0.07, 4: 0.05, 11: 0.01}
    else:
        raise ValueError(material)

    avec = (a / 2.0) * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
    )
    cell_volume = abs(float(np.linalg.det(avec)))
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    tau = (a / 8.0) * np.array([1.0, 1.0, 1.0], dtype=np.float64)

    nkx, nky, nkz = kgrid
    k_frac = np.array(
        [[ix / nkx, iy / nky, iz / nkz]
         for ix in range(nkx) for iy in range(nky) for iz in range(nkz)],
        dtype=np.float64,
    )
    nk = len(k_frac)

    gmax = int(np.ceil(np.sqrt(ecutwfc_ry) / (2.0 * np.pi / a))) + 2
    nfft_1d = 2 * gmax + 2
    fft_grid = (nfft_1d, nfft_1d, nfft_1d)
    miller_all = np.array(
        [[gx, gy, gz]
         for gx in range(-gmax, gmax + 1)
         for gy in range(-gmax, gmax + 1)
         for gz in range(-gmax, gmax + 1)],
        dtype=np.int64,
    )
    g_cart_all = miller_all @ bvec
    g2_all = np.sum(g_cart_all ** 2, axis=1)
    keep = g2_all <= ecutwfc_ry + 1e-12
    order = np.argsort(g2_all[keep], kind="stable")
    gvecs = miller_all[keep][order].astype(np.int32)
    ng = len(gvecs)

    dG = gvecs[:, None, :] - gvecs[None, :, :]
    dG_cart = dG @ bvec
    n2 = np.rint(np.sum(dG_cart ** 2, axis=-1) / ((2.0 * np.pi / a) ** 2)).astype(np.int64)
    phase = dG_cart @ tau
    V_loc = np.zeros((ng, ng), dtype=np.complex128)
    for k2, val in vs.items():
        V_loc += np.where(n2 == k2, val * np.cos(phase), 0.0)
    for k2, val in va.items():
        V_loc += np.where(n2 == k2, 1j * val * np.sin(phase), 0.0)

    n_occ = 4
    nb = min(n_bands, ng)
    enk = np.zeros((nk, nb), dtype=np.float64)
    psi_G = np.zeros((nk, nb, ng), dtype=np.complex128)
    for ik in range(nk):
        kG = (k_frac[ik][None, :] + gvecs) @ bvec
        H = V_loc.copy()
        H[np.arange(ng), np.arange(ng)] += np.sum(kG ** 2, axis=1)
        evals, evecs = np.linalg.eigh(H)
        enk[ik] = evals[:nb]
        psi_G[ik] = evecs[:, :nb].T

    nr = int(np.prod(fft_grid))
    u_r = np.zeros((nk, nb, nr), dtype=np.complex128)
    gx_i = gvecs[:, 0] % fft_grid[0]
    gy_i = gvecs[:, 1] % fft_grid[1]
    gz_i = gvecs[:, 2] % fft_grid[2]
    for ik in range(nk):
        for n in range(nb):
            box = np.zeros(fft_grid, dtype=np.complex128)
            box[gx_i, gy_i, gz_i] = psi_G[ik, n]
            u_r[ik, n] = (nr / np.sqrt(cell_volume)) * np.fft.ifftn(box).ravel()

    f_spin = 2.0
    rho_r = (f_spin / nk) * np.sum(np.abs(u_r[:, :n_occ, :]) ** 2, axis=(0, 1)).reshape(fft_grid)
    n_elec = float(np.sum(rho_r) * cell_volume / nr)
    rho_G_box = (cell_volume / nr) * np.fft.fftn(rho_r)

    return dict(
        name=material,
        avec=avec, bvec=bvec, cell_volume=cell_volume,
        kgrid=kgrid, k_frac=k_frac, nk=nk,
        fft_grid=fft_grid, nr=nr,
        gvecs=gvecs, ng=ng,
        enk=enk, psi_G=psi_G, u_r=u_r,
        n_occ=n_occ, nb=nb, f_spin=f_spin, n_elec=n_elec,
        rho_r=rho_r, rho_G_box=rho_G_box,
    )


def _pair_density_G(u_r, k_frac, ik, iq, gvecs, fft_grid, cell_volume, kgrid):
    nkx, nky, nkz = kgrid
    kf = k_frac[ik]
    qf = k_frac[iq]
    kmq_raw = kf - qf
    g_umk = np.floor(kmq_raw + 1e-9).astype(np.int64)
    kmq_frac = kmq_raw - g_umk
    ix = int(np.rint(kmq_frac[0] * nkx)) % nkx
    iy = int(np.rint(kmq_frac[1] * nky)) % nky
    iz = int(np.rint(kmq_frac[2] * nkz)) % nkz
    ik_mq = (ix * nky + iy) * nkz + iz
    g_umk = np.rint(kf - k_frac[ik_mq] - qf).astype(np.int64)

    nb = u_r.shape[1]
    ng = gvecs.shape[0]
    g_shift = gvecs - g_umk[None, :]
    gx = g_shift[:, 0] % fft_grid[0]
    gy = g_shift[:, 1] % fft_grid[1]
    gz = g_shift[:, 2] % fft_grid[2]
    uk = u_r[ik].reshape(nb, *fft_grid)
    ukmq = u_r[ik_mq].reshape(nb, *fft_grid)
    M = np.empty((nb, nb, ng), dtype=np.complex128)
    for n in range(nb):
        prod = np.conj(uk[n])[None, ...] * ukmq
        ft = np.fft.ifftn(prod, axes=(-3, -2, -1)) * cell_volume
        M[n] = ft[:, gx, gy, gz]
    return ik_mq, M


def _build_isdf_crystal_operators(crys: dict, n_mu: int):
    """Build exact G-space chi0/epsinv AND converged ISDF (Z, V, W0, W(200 Ry)) on crys."""
    from scipy.linalg import qr

    u_r = crys["u_r"]
    nk, nb, nr = u_r.shape
    ng = crys["ng"]
    gvecs = crys["gvecs"]
    bvec = crys["bvec"]
    vol = crys["cell_volume"]
    fft_grid = crys["fft_grid"]
    kgrid = crys["kgrid"]
    k_frac = crys["k_frac"]
    enk = crys["enk"]
    n_occ = crys["n_occ"]
    f_spin = crys["f_spin"]

    # QRCP centroid selection
    rng = np.random.default_rng(42)
    n_sketch = min(max(2 * n_mu, 192), nk * nb * nb)
    rows = np.empty((n_sketch, nr), dtype=np.complex128)
    for s in range(n_sketch):
        ik = s % nk
        c1 = rng.standard_normal(nb) + 1j * rng.standard_normal(nb)
        c2 = rng.standard_normal(nb) + 1j * rng.standard_normal(nb)
        rows[s] = np.tensordot(c1, np.conj(u_r[ik]), axes=(0, 0)) * np.tensordot(c2, u_r[ik], axes=(0, 0))
    _, _, piv = qr(rows, pivoting=True, mode="economic")
    centroids = np.sort(piv[:n_mu])

    nx, ny, nz = fft_grid
    ix = centroids // (ny * nz)
    iy = (centroids // nz) % ny
    iz = centroids % nz
    r_frac = np.stack([ix / nx, iy / ny, iz / nz], axis=-1)
    k_phase = np.exp(2j * np.pi * (k_frac @ r_frac.T))
    phi_mu = u_r[:, :, centroids] * k_phase[:, None, :]

    Z_all = np.zeros((nk, ng, n_mu), dtype=np.complex128)
    M_cache = {}
    for iq in range(nk):
        Y_list, C_list = [], []
        for ik in range(nk):
            ik_mq, M_nm = _pair_density_G(u_r, k_frac, ik, iq, gvecs, fft_grid, vol, kgrid)
            M_cache[(ik, iq)] = (ik_mq, M_nm)
            Y_list.append(np.conj(M_nm).reshape(nb * nb, ng).T)
            C_nm = phi_mu[ik, :, None, :] * np.conj(phi_mu[ik_mq, None, :, :])
            C_list.append(C_nm.reshape(nb * nb, n_mu).T)
        Y = np.concatenate(Y_list, axis=1)
        C = np.concatenate(C_list, axis=1)
        evals, evecs = np.linalg.eigh(C @ C.conj().T)
        keep = evals > 1e-12 * evals.max()
        CCt_pinv = (evecs[:, keep] / evals[keep]) @ evecs[:, keep].conj().T
        Z_all[iq] = (Y @ C.conj().T) @ CCt_pinv

    def _v_q(iq):
        qG = (k_frac[iq][None, :] + gvecs) @ bvec
        qG2 = np.sum(qG * qG, axis=1)
        return np.where(qG2 > 1e-12, 8.0 * np.pi / (vol * np.where(qG2 > 1e-12, qG2, 1.0)), 0.0)

    def _chi0_G(iq, z):
        chi = np.zeros((ng, ng), dtype=np.complex128)
        for ik in range(nk):
            ik_mq, M_nm = M_cache[(ik, iq)]
            M_vc = np.conj(M_nm[:n_occ, n_occ:, :])
            dE = enk[ik, :n_occ, None] - enk[ik_mq, None, n_occ:]
            denom = (1.0 / (z + dE) - 1.0 / (z - dE)).ravel()
            M_flat = M_vc.reshape(-1, ng)
            chi += (f_spin / nk) * ((M_flat * denom[:, None]).T @ np.conj(M_flat))
        return chi

    v_all = np.stack([_v_q(iq) for iq in range(nk)], axis=0)
    V_all = np.empty((nk, n_mu, n_mu), dtype=np.complex128)
    W0_all = np.empty((nk, n_mu, n_mu), dtype=np.complex128)
    W200_all = np.empty((nk, n_mu, n_mu), dtype=np.complex128)
    epsinv_exact_all = np.empty((nk, ng, ng), dtype=np.complex128)
    for iq in range(nk):
        v = v_all[iq]
        Z = Z_all[iq]
        V = Z.conj().T @ (v[:, None] * Z)
        V = 0.5 * (V + V.conj().T)
        V_all[iq] = V
        chi0_0 = _chi0_G(iq, 0.0 + 0.0j)
        eps_0 = np.eye(ng, dtype=np.complex128) - v[:, None] * chi0_0
        epsinv_0 = np.linalg.inv(eps_0)
        epsinv_exact_all[iq] = epsinv_0
        Wc0_G = (epsinv_0 - np.eye(ng)) * v[None, :]
        W0_all[iq] = V + 0.5 * (Z.conj().T @ Wc0_G @ Z + (Z.conj().T @ Wc0_G @ Z).conj().T)

        chi0_200 = _chi0_G(iq, 200.0 + 0.0j)
        epsinv_200 = np.linalg.inv(np.eye(ng, dtype=np.complex128) - v[:, None] * chi0_200)
        Wc200_G = (epsinv_200 - np.eye(ng)) * v[None, :]
        W200_all[iq] = V + 0.5 * (Z.conj().T @ Wc200_G @ Z + (Z.conj().T @ Wc200_G @ Z).conj().T)

    return dict(
        Z_all=Z_all, phi_mu=phi_mu, M_cache=M_cache,
        v_all=v_all, V_all=V_all, W0_all=W0_all, W200_all=W200_all,
        epsinv_exact_all=epsinv_exact_all,
    )


def _bgw_gspace_hl_sigma_c(crys: dict, ops: dict, *, invalid_mode: str = "static_limit",
                           fallback_omega: float = 2.0, eta: float = 0.1 / RYD_TO_EV):
    """Exact BerkeleyGW frequency_dependence 1 (HL-GPP) Sigma_c(E_nk) directly in G-space."""
    from gw.hl_ppm import HL_GPP_COS_PHI_TOL, HL_GPP_IEPS_TOL, HL_GPP_LAMBDA_TOL, invalid_mode_code

    nk, nb, n_occ = crys["nk"], crys["nb"], crys["n_occ"]
    ng = crys["ng"]
    gvecs = crys["gvecs"]
    bvec = crys["bvec"]
    k_frac = crys["k_frac"]
    enk = crys["enk"]
    rho_G_box = crys["rho_G_box"]
    nx, ny, nz = rho_G_box.shape
    dG = gvecs[:, None, :] - gvecs[None, :, :]
    rho_diff = rho_G_box[dG[..., 0] % nx, dG[..., 1] % ny, dG[..., 2] % nz]
    inv_code = invalid_mode_code(invalid_mode)

    nb_eval = min(6, nb)
    sigma_diag = np.zeros((nk, nb_eval), dtype=np.complex128)
    for iq in range(nk):
        v = ops["v_all"][iq]
        epsinv = ops["epsinv_exact_all"][iq]
        qG = (k_frac[iq][None, :] + gvecs) @ bvec
        qG2 = np.sum(qG * qG, axis=1)
        live = (qG2 > 1e-12) & (v > 0.0)
        live_2d = live[:, None] & live[None, :]
        I_eps = np.where(live_2d, np.eye(ng) - epsinv, 0.0 + 0.0j)
        Wc0 = np.where(live_2d, -I_eps * v[None, :], 0.0 + 0.0j)
        Omega2 = np.where(
            live_2d,
            (2.0 * v[:, None]) * (qG @ qG.T) * rho_diff,
            0.0 + 0.0j,
        )
        safe = live_2d & (np.abs(I_eps) > HL_GPP_IEPS_TOL)
        lam = np.where(safe, Omega2 / np.where(safe, I_eps, 1.0), 0.0 + 0.0j)
        abs_lam = np.abs(lam)
        cos_phi = np.where(abs_lam > HL_GPP_LAMBDA_TOL, np.real(lam) / np.where(abs_lam > HL_GPP_LAMBDA_TOL, abs_lam, 1.0), 0.0)
        valid = safe & (abs_lam > HL_GPP_LAMBDA_TOL) & (cos_phi > HL_GPP_COS_PHI_TOL)
        wtilde = np.sqrt(np.maximum(np.where(valid, abs_lam / np.where(valid, cos_phi, 1.0), 0.0), 0.0))
        invalid = safe & (~valid)

        for ik in range(nk):
            ik_mq, M_nm = ops["M_cache"][(ik, iq)]
            M_sub = M_nm[:nb_eval]
            for n in range(nb_eval):
                om_eval = enk[ik, n]
                acc = 0.0 + 0.0j
                for m in range(nb):
                    em = enk[ik_mq, m]
                    mm = M_sub[n, m]
                    is_occ = m < n_occ
                    w_occ = -0.5 if is_occ else +0.5
                    sgn = -1.0 if is_occ else +1.0
                    # Static invalid contribution
                    if inv_code == 3:
                        W_inv = np.where(invalid, Wc0, 0.0)
                        acc += w_occ * complex(mm @ W_inv @ np.conj(mm))
                    # Dynamic pole contribution
                    dyn = valid | invalid if inv_code == 2 else valid
                    w_m = np.where(invalid, fallback_omega, wtilde) if inv_code == 2 else wtilde
                    R_m = np.where(dyn, -0.5 * Wc0 * w_m, 0.0)
                    ker = np.where(
                        dyn,
                        R_m / (om_eval - em - sgn * (w_m - 1j * eta)),
                        0.0,
                    )
                    acc += complex(mm @ ker @ np.conj(mm))
                sigma_diag[ik, n] += acc / nk
    return sigma_diag


def _eval_shared_poles_sigma_c(crys: dict, ops: dict, w_nodes: np.ndarray,
                               R_all: np.ndarray, Wst_all: np.ndarray,
                               *, eta: float = 0.1 / RYD_TO_EV):
    """Evaluate exact analytic Sigma_c(E_nk) for shared poles (w_nodes, R_all, Wst_all)."""
    nk, nb, n_occ = crys["nk"], crys["nb"], crys["n_occ"]
    enk = crys["enk"]
    phi_mu = ops["phi_mu"]
    nb_eval = min(6, nb)
    K = len(w_nodes)
    w_st_b = np.where(np.arange(nb) < n_occ, -0.5, +0.5)
    sgn_b = np.where(np.arange(nb) < n_occ, -1.0, +1.0)
    sigma_diag = np.zeros((nk, nb_eval), dtype=np.complex128)
    for iq in range(nk):
        Wst = Wst_all[iq]
        Rs = R_all[iq]
        for ik in range(nk):
            ik_mq, _ = ops["M_cache"][(ik, iq)]
            C_sub = phi_mu[ik, :nb_eval, None, :] * np.conj(phi_mu[ik_mq, None, :, :])
            # Static part
            s_st = np.einsum("nmi,ij,nmj->nm", np.conj(C_sub), Wst, C_sub)
            sigma_diag[ik] += (s_st @ w_st_b) / nk
            # Dynamic shared poles
            for p_i in range(K):
                s_p = np.einsum("nmi,ij,nmj->nm", np.conj(C_sub), Rs[p_i], C_sub)
                denom = enk[ik, :nb_eval, None] - enk[ik_mq, None, :] - sgn_b[None, :] * (w_nodes[p_i] - 1j * eta)
                sigma_diag[ik] += np.sum(s_p / denom, axis=1) / nk
    return sigma_diag


def _legacy_200ry_probe_sigma_c(crys: dict, ops: dict, *, eta: float = 0.1 / RYD_TO_EV):
    """Legacy 200 Ry real-frequency probe elementwise ISDF HL-PPM (baseline comparison)."""
    nk, nb, n_occ = crys["nk"], crys["nb"], crys["n_occ"]
    enk = crys["enk"]
    phi_mu = ops["phi_mu"]
    nb_eval = min(6, nb)
    Om2 = 200.0 ** 2
    w_st_b = np.where(np.arange(nb) < n_occ, -0.5, +0.5)
    sgn_b = np.where(np.arange(nb) < n_occ, -1.0, +1.0)
    sigma_diag = np.zeros((nk, nb_eval), dtype=np.complex128)
    for iq in range(nk):
        Wc0 = ops["W0_all"][iq] - ops["V_all"][iq]
        Wcp = ops["W200_all"][iq] - ops["V_all"][iq]
        denom_f = Wcp - Wc0
        safe = np.abs(denom_f) > 1e-14
        om2 = np.where(safe, Om2 * np.real(Wcp / np.where(safe, denom_f, 1.0)), 0.0)
        valid = safe & np.isfinite(om2) & (om2 > 1e-10)
        om = np.where(valid, np.sqrt(np.maximum(om2, 0.0)), 0.0)
        R_mat = np.where(valid, -0.5 * Wc0 * om, 0.0)
        Wst = np.where(valid, 0.0, Wc0)
        vi, vj = np.nonzero(valid)
        for ik in range(nk):
            ik_mq, _ = ops["M_cache"][(ik, iq)]
            C_sub = phi_mu[ik, :nb_eval, None, :] * np.conj(phi_mu[ik_mq, None, :, :])
            s_st = np.einsum("nmi,ij,nmj->nm", np.conj(C_sub), Wst, C_sub)
            sigma_diag[ik] += (s_st @ w_st_b) / nk
            if vi.size:
                om_v = om[vi, vj]
                r_v = R_mat[vi, vj]
                for n in range(nb_eval):
                    for m in range(nb):
                        c_nm = C_sub[n, m]
                        wt = np.conj(c_nm[vi]) * r_v * c_nm[vj]
                        den = enk[ik, n] - enk[ik_mq, m] - sgn_b[m] * (om_v - 1j * eta)
                        sigma_diag[ik, n] += np.sum(wt / den) / nk
    return sigma_diag


@pytest.mark.parametrize("material", ["Si", "GaAs"])
def test_hl_ppm_matches_exact_bgw_gspace_si_and_gaas(material):
    """Production tiled G-space HL-PPM -> ISDF matches exact BGW HL-GPP to < 2 meV
    on BOTH centrosymmetric Si and non-centrosymmetric GaAs, vs > 20 meV error for
    the legacy 200 Ry real-frequency probe hack."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw.epsmat_export import eigh_plan
    from gw.hl_ppm import default_hl_pole_nodes_ry, project_hl_ppm_1q_tiled

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    crys = _build_epm_crystal(material, kgrid=(2, 2, 2), ecutwfc_ry=6.0, n_bands=10)
    ng = crys["ng"]
    # Keep n_mu divisible by P=4 with well-converged ISDF (< 1 meV across all
    # degenerate VBM/CBM states regardless of BLAS/LAPACK eigh/zgeqp3 tie-breaking).
    n_mu = ((max(ng + 96, 160) + 3) // 4) * 4
    ops = _build_isdf_crystal_operators(crys, n_mu=n_mu)

    sig_bgw = _bgw_gspace_hl_sigma_c(crys, ops, invalid_mode="static_limit")
    sig_old200 = _legacy_200ry_probe_sigma_c(crys, ops)

    w_nodes = default_hl_pole_nodes_ry(crys["n_elec"], crys["cell_volume"], n_poles=24)
    rho_G_dev = device_put_process_local(np.asarray(crys["rho_G_box"], dtype=np.complex128), rep)
    eigh_op = eigh_plan(mesh, n_mu)
    mu_mask = np.ones(n_mu, dtype=bool)

    nk = crys["nk"]
    K = len(w_nodes)
    R_all = np.empty((nk, K, n_mu, n_mu), dtype=np.complex128)
    Wst_all = np.empty((nk, n_mu, n_mu), dtype=np.complex128)
    # Use multi-tile g_tile_size=32 < ng to exercise tile loops on P=4!
    for iq in range(nk):
        V_1q = device_put_process_local(ops["V_all"][iq : iq + 1], face_sh)
        Wc0_1q = device_put_process_local((ops["W0_all"] - ops["V_all"])[iq : iq + 1], face_sh)
        zeta_1q = device_put_process_local(ops["Z_all"][iq].T[None, :, :], mush)
        R_1q, Wst_1q, _, _ = project_hl_ppm_1q_tiled(
            V_1q=V_1q,
            Wc0_1q=Wc0_1q,
            zeta_1q=zeta_1q,
            gvecs_q=crys["gvecs"],
            q_frac=crys["k_frac"][iq],
            bvec=crys["bvec"],
            v_q=ops["v_all"][iq],
            rho_G_box=rho_G_dev,
            cell_volume=crys["cell_volume"],
            w_nodes_ry=w_nodes,
            mesh_xy=mesh,
            eigh_op=eigh_op,
            mu_active_mask=mu_mask,
            invalid_mode="static_limit",
            g_tile_size=32,
        )
        R_all[iq] = np.asarray(gather_to_host(R_1q))
        Wst_all[iq] = np.asarray(gather_to_host(Wst_1q))

    sig_new = _eval_shared_poles_sigma_c(crys, ops, w_nodes, R_all, Wst_all)

    # VBM is band 3 at Gamma (k=0), CBM is band 4 at Gamma (k=0).
    d_vbm_new = abs(float(np.real(sig_new[0, 3] - sig_bgw[0, 3]))) * RYD_TO_EV * 1e3
    d_cbm_new = abs(float(np.real(sig_new[0, 4] - sig_bgw[0, 4]))) * RYD_TO_EV * 1e3
    d_gap_new = abs(float(np.real((sig_new[0, 4] - sig_new[0, 3]) - (sig_bgw[0, 4] - sig_bgw[0, 3])))) * RYD_TO_EV * 1e3

    d_vbm_old = abs(float(np.real(sig_old200[0, 3] - sig_bgw[0, 3]))) * RYD_TO_EV * 1e3
    d_cbm_old = abs(float(np.real(sig_old200[0, 4] - sig_bgw[0, 4]))) * RYD_TO_EV * 1e3

    assert d_vbm_new < 2.0, f"{material}: new HL-PPM VBM err {d_vbm_new:.2f} meV >= 2.0 meV"
    assert d_cbm_new < 2.0, f"{material}: new HL-PPM CBM err {d_cbm_new:.2f} meV >= 2.0 meV"
    assert d_gap_new < 2.0, f"{material}: new HL-PPM gap err {d_gap_new:.2f} meV >= 2.0 meV"
    # Verify legacy 200 Ry probe is dramatically worse (> 20 meV on VBM or CBM).
    assert max(d_vbm_old, d_cbm_old) > 20.0, (
        f"{material}: expected legacy 200 Ry probe error > 20 meV, got VBM={d_vbm_old:.2f}, CBM={d_cbm_old:.2f}"
    )


def test_hl_ppm_p4_vs_p1_multitile_and_nonuniform_v_parity():
    """Verify exact P=4 vs P=1, multi-tile vs single-tile, padded-mu masking,
    Hermiticity, and exact (I,J)+(J,I) pairing under non-uniform MC-averaged v(q+G)."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw.epsmat_export import eigh_plan
    from gw.hl_ppm import default_hl_pole_nodes_ry, project_hl_ppm_1q_tiled

    crys = _build_epm_crystal("GaAs", kgrid=(2, 2, 2), ecutwfc_ry=5.0, n_bands=8)
    ng = crys["ng"]
    n_mu_log = ng + 6
    n_mu_pad = ((n_mu_log + 7) // 8) * 8  # includes inactive padding slots
    ops = _build_isdf_crystal_operators(crys, n_mu=n_mu_log)

    iq = 1  # nonzero q so G=0 is live; perturb v[0] to emulate MC-averaged v(q+0)
    v_q = ops["v_all"][iq].copy()
    v_q[0] *= 1.17  # non-uniform v(q+G)*|q+G|^2 tests exact asymmetric (I,J) vs (J,I)!

    Z_pad = np.zeros((n_mu_pad, ng), dtype=np.complex128)
    Z_pad[:n_mu_log] = ops["Z_all"][iq].T
    V_pad = np.zeros((1, n_mu_pad, n_mu_pad), dtype=np.complex128)
    V_pad[0, :n_mu_log, :n_mu_log] = Z_pad[:n_mu_log].conj() @ (v_q[:, None] * Z_pad[:n_mu_log].T)
    V_pad[0] = 0.5 * (V_pad[0] + V_pad[0].conj().T)
    Wc0_pad = np.zeros((1, n_mu_pad, n_mu_pad), dtype=np.complex128)
    Wc0_pad[0, :n_mu_log, :n_mu_log] = ops["W0_all"][iq] - ops["V_all"][iq]
    mu_mask = np.arange(n_mu_pad) < n_mu_log
    w_nodes = default_hl_pole_nodes_ry(crys["n_elec"], crys["cell_volume"], n_poles=12)

    def _run(mesh, g_tile):
        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        mush = NamedSharding(mesh, P(None, ("x", "y"), None))
        rep = NamedSharding(mesh, P())
        R, Wst, pw, st = project_hl_ppm_1q_tiled(
            V_1q=device_put_process_local(V_pad, face_sh),
            Wc0_1q=device_put_process_local(Wc0_pad, face_sh),
            zeta_1q=device_put_process_local(Z_pad[None], mush),
            gvecs_q=crys["gvecs"],
            q_frac=crys["k_frac"][iq],
            bvec=crys["bvec"],
            v_q=v_q,
            rho_G_box=device_put_process_local(crys["rho_G_box"], rep),
            cell_volume=crys["cell_volume"],
            w_nodes_ry=w_nodes,
            mesh_xy=mesh,
            eigh_op=eigh_plan(mesh, n_mu_pad),
            mu_active_mask=mu_mask,
            invalid_mode="static_limit",
            g_tile_size=g_tile,
        )
        return np.asarray(gather_to_host(R)), np.asarray(gather_to_host(Wst)), pw, st

    R_p1, Wst_p1, pw_p1, st_p1 = _run(_mesh_1x1(), ng)
    R_p4_single, Wst_p4_single, pw_p4s, st_p4s = _run(_mesh_2x2(), ng)
    R_p4_multi, Wst_p4_multi, pw_p4m, st_p4m = _run(_mesh_2x2(), 19)

    # P=4 single-tile vs P=1 parity (eigh whitening with rcond=1e-8 amplifies ~1e-16 -> ~1e-11)
    assert float(np.max(np.abs(R_p4_single - R_p1))) < 1e-9
    assert float(np.max(np.abs(Wst_p4_single - Wst_p1))) < 1e-11
    np.testing.assert_array_equal(st_p4s, st_p1)

    # Multi-tile (B_G=19 with padding) vs single-tile on the same P=4 mesh: machine precision!
    assert float(np.max(np.abs(R_p4_multi - R_p4_single))) < 1e-12
    assert float(np.max(np.abs(Wst_p4_multi - Wst_p4_single))) < 1e-12
    np.testing.assert_allclose(pw_p4m, pw_p4s, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(st_p4m, st_p4s)

    # Exact Hermiticity and zero inactive padding slots
    for p_i in range(len(w_nodes)):
        assert float(np.max(np.abs(R_p4_multi[p_i] - R_p4_multi[p_i].conj().T))) < 1e-13
    assert float(np.max(np.abs(Wst_p4_multi - Wst_p4_multi.conj().T))) < 1e-13
    assert float(np.max(np.abs(R_p4_multi[:, n_mu_log:, :]))) == 0.0
    assert float(np.max(np.abs(R_p4_multi[:, :, n_mu_log:]))) == 0.0
    assert float(np.max(np.abs(Wst_p4_multi[n_mu_log:, :]))) == 0.0
    assert float(np.max(np.abs(Wst_p4_multi[:, n_mu_log:]))) == 0.0


def test_hl_ppm_invalid_mode_policies():
    """Verify static_limit (BGW mode 3), zero (BGW mode 0), and 2ry (BGW mode 2)
    in project_hl_ppm_1q_tiled, plus error guards for imaginary / unknown."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw.epsmat_export import eigh_plan
    from gw.hl_ppm import default_hl_pole_nodes_ry, invalid_mode_code, project_hl_ppm_1q_tiled

    assert invalid_mode_code("static_limit") == 3
    assert invalid_mode_code("infinity") == 3
    assert invalid_mode_code("zero") == 0
    assert invalid_mode_code("skip") == 0
    assert invalid_mode_code("2ry") == 2
    with pytest.raises(NotImplementedError):
        invalid_mode_code("imaginary")
    with pytest.raises(ValueError):
        invalid_mode_code("bogus_mode")

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    crys = _build_epm_crystal("GaAs", kgrid=(2, 2, 2), ecutwfc_ry=5.0, n_bands=8)
    n_mu = ((crys["ng"] + 16 + 3) // 4) * 4
    ops = _build_isdf_crystal_operators(crys, n_mu=n_mu)
    w_nodes = default_hl_pole_nodes_ry(crys["n_elec"], crys["cell_volume"], n_poles=24)
    rho_G_dev = device_put_process_local(crys["rho_G_box"], rep)
    eigh_op = eigh_plan(mesh, n_mu)
    mu_mask = np.ones(n_mu, dtype=bool)

    for mode_name in ("static_limit", "zero", "2ry"):
        sig_ref = _bgw_gspace_hl_sigma_c(crys, ops, invalid_mode=mode_name, fallback_omega=2.0)
        R_all = np.empty((crys["nk"], len(w_nodes), n_mu, n_mu), dtype=np.complex128)
        Wst_all = np.empty((crys["nk"], n_mu, n_mu), dtype=np.complex128)
        for iq in range(crys["nk"]):
            R_1q, Wst_1q, _, _ = project_hl_ppm_1q_tiled(
                V_1q=device_put_process_local(ops["V_all"][iq : iq + 1], face_sh),
                Wc0_1q=device_put_process_local((ops["W0_all"] - ops["V_all"])[iq : iq + 1], face_sh),
                zeta_1q=device_put_process_local(ops["Z_all"][iq].T[None], mush),
                gvecs_q=crys["gvecs"],
                q_frac=crys["k_frac"][iq],
                bvec=crys["bvec"],
                v_q=ops["v_all"][iq],
                rho_G_box=rho_G_dev,
                cell_volume=crys["cell_volume"],
                w_nodes_ry=w_nodes,
                mesh_xy=mesh,
                eigh_op=eigh_op,
                mu_active_mask=mu_mask,
                invalid_mode=mode_name,
                fallback_omega=2.0,
                g_tile_size=32,
            )
            R_all[iq] = np.asarray(gather_to_host(R_1q))
            Wst_all[iq] = np.asarray(gather_to_host(Wst_1q))
        sig_got = _eval_shared_poles_sigma_c(crys, ops, w_nodes, R_all, Wst_all)
        d_vbm = abs(float(np.real(sig_got[0, 3] - sig_ref[0, 3]))) * RYD_TO_EV * 1e3
        d_cbm = abs(float(np.real(sig_got[0, 4] - sig_ref[0, 4]))) * RYD_TO_EV * 1e3
        assert max(d_vbm, d_cbm) < 2.0, f"invalid_mode={mode_name}: VBM={d_vbm:.2f}, CBM={d_cbm:.2f} meV"


def test_shared_pole_source_sigma_resident_host_staged_and_wedge_parity():
    """End-to-end SharedPoleSource inside compute_sigma_c_ppm_omega_grid on P=4:
    resident == QHostSpill host-staged == IBZ q_wedge == direct analytic formula."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local, spill_to_q_host
    from ffi import fft as F
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.ppm_sigma import PPMBuildResult, compute_sigma_c_ppm_omega_grid
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import SymMaps
    from symmetry_maps.unfold_load import QirrOperator

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    rep = NamedSharding(mesh, P())

    rng = np.random.default_rng(2026)
    kgrid = (3, 1, 1)
    fft_grid = (2, 2, 2)
    nk = 3
    nb = 4
    n_occ = 2
    mu = 8
    K = 6
    cidx = np.stack(np.unravel_index(np.arange(mu), fft_grid), 1).astype(np.int32)
    kfull = np.stack(np.unravel_index(np.arange(nk), kgrid), 1) / np.asarray(kgrid, dtype=np.float64)

    wfn_stub = NS(
        kgrid=kgrid,
        fft_grid=fft_grid,
        nk=nk,
        kpoints=kfull,
        sym_matrices=np.eye(3, dtype=np.int32)[None, :, :],
        sym_translations=np.zeros((1, 3), dtype=np.float64),
        trs_holds=True,
        nbands=nb,
        nspinor=1,
        celvol=125.0,
        bvec=np.eye(3, dtype=np.float64),
    )
    sym = SymMaps(wfn_stub)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan_u = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=1,
        parent_k_frac=kfull, layout=basis.layout,
    )

    enk = np.array(
        [[-0.8, -0.3, 0.4, 0.9],
         [-0.7, -0.25, 0.45, 0.95],
         [-0.7, -0.25, 0.45, 0.95]],
        dtype=np.float64,
    )
    occ_np = np.array([[1.0, 1.0, 0.0, 0.0]] * nk, dtype=np.float64)
    psi_k = (rng.standard_normal((nk, nb, mu)) + 1j * rng.standard_normal((nk, nb, mu))) * 0.25
    psi_pk = psi_k[:, :, None, :]
    nmu_dev = device_put_process_local(psi_pk, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    mun_dev = device_put_process_local(
        psi_pk.transpose(0, 2, 3, 1).copy(), NamedSharding(mesh, P(None, None, "x", "y"))
    )
    enk_dev = device_put_process_local(enk, rep)
    occ_dev = device_put_process_local(occ_np, rep)
    parent = ParentGreenCarrier(nmu_dev, mun_dev, enk_dev, occ_dev, plan_u)
    slices = BandSlices.from_band_edges(0, 0, n_occ, nb, nb, b4_logical=nb)
    wfns = Wavefunctions(enk_dev, occ_dev, slices, green_parent=parent)

    # Symmetric 2-q IBZ wedge (q=0, q=1; q=2 is antiunitary TRS image of q=1: conj(A[p1, p1])).
    perm = np.stack([
        np.arange(mu, dtype=np.int32),
        np.arange(mu, dtype=np.int32).reshape(-1, 2)[:, ::-1].ravel(),
    ])
    tables = dict(
        irr_idx=np.array([0, 1, 1], dtype=np.int32),
        sym_idx=np.array([0, 0, 1], dtype=np.int32),
        sym_perm=perm,
        L_table=np.zeros((2, mu, 3), dtype=np.float64),
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [1.0 / 3.0, 0.0, 0.0]], dtype=np.float64),
        n_sym_spatial=1,
        full_rows=np.array([0, 1], dtype=np.int32),
    )

    def _rand_herm(rng_i):
        a = rng_i.standard_normal((mu, mu)) + 1j * rng_i.standard_normal((mu, mu))
        return 0.02 * (a + a.conj().T)

    w_nodes = np.geomspace(0.3, 4.0, K).astype(np.float64)
    R_wedge_np = np.zeros((K, 2, mu, mu), dtype=np.complex128)
    Wst_wedge_np = np.zeros((2, mu, mu), dtype=np.complex128)
    for iq in range(2):
        Wst_wedge_np[iq] = -0.1 * _rand_herm(rng)
        for p_i in range(K):
            R_wedge_np[p_i, iq] = _rand_herm(rng)

    # Antiunitary sym_idx=1 (>= n_sym_spatial=1) unfolds q=2 as conj(W_wedge[1][p1, p1])!
    R_full_np = np.zeros((K, nk, mu, mu), dtype=np.complex128)
    Wst_full_np = np.zeros((nk, mu, mu), dtype=np.complex128)
    p1 = perm[1]
    Wst_full_np[0] = Wst_wedge_np[0]
    Wst_full_np[1] = Wst_wedge_np[1]
    Wst_full_np[2] = np.conj(Wst_wedge_np[1][np.ix_(p1, p1)])
    for p_i in range(K):
        R_full_np[p_i, 0] = R_wedge_np[p_i, 0]
        R_full_np[p_i, 1] = R_wedge_np[p_i, 1]
        R_full_np[p_i, 2] = np.conj(R_wedge_np[p_i, 1][np.ix_(p1, p1)])

    omega_grid_ry = np.array([-0.5, 0.05, 0.6], dtype=np.float64)
    eta_ev = 0.05 * RYD_TO_EV
    eta_ry = eta_ev / RYD_TO_EV

    meta = NS(
        kgrid=kgrid,
        nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
        nk_tot=nk,
        nb_sigma=nb,
        b_id_4_sigma_user=nb,
        nelec=n_occ,
        nspin=1,
        nspinor=1,
        nspinor_wfnfile=1,
        mu_basis=basis,
        mu_active_mask=np.ones(mu, dtype=bool),
        n_rmu=mu,
        cell_volume=125.0,
        bvec=np.eye(3, dtype=np.float64),
        fft_grid=fft_grid,
    )
    sigma_cfg = NS(
        regularization_ev=eta_ev,
        window_edge_factor=1.0,
        quadrature_eps=1e-7,
        omega_step_ev=0.1,
    )
    ppm_cfg = NS(invalid_mode="static_limit", fallback_omega=2.0)
    mpa_cfg = NS(pole_batch_size=3)

    with F.xla_reference():
        # 1. Resident full-BZ
        ppm_res = PPMBuildResult(
            omega_p=1.0,
            Wc0_q=None, B_q=None, Omega_q=None, valid_mask_q=None,
            unfulfilled_fraction=0.0, n_nodes_static=4,
            q_wedge=None,
            host_staged=False,
            shared_omega_ry=w_nodes,
            shared_B_poles=device_put_process_local(R_full_np, sh_4d),
            shared_W_static_q=device_put_process_local(Wst_full_np, face_sh),
            shared_pole_live=np.ones(K, dtype=bool),
            fit_protocol="hl_gspace_fsum_shared_poles",
        )
        out_res = compute_sigma_c_ppm_omega_grid(
            wfns, ppm_res, meta, mesh,
            consume_ppm=False, ppm_cfg=ppm_cfg, sigma_cfg=sigma_cfg, mpa_cfg=mpa_cfg,
            omega_grid_ry=omega_grid_ry, ansatz=ComputeMode.HL_PPM,
            screening_diagrams=ScreeningDiagrams.W_RPA,
            print_fn=lambda *a, **k: None,
        )
        sig_res = np.asarray(out_res.sigma_c_kij.point(0))

        # 2. Host-staged full-BZ (QHostSpill per pole + QHostSpill W_st)
        R_spills = [
            spill_to_q_host(device_put_process_local(R_full_np[p_i], face_sh), delete=True)
            for p_i in range(K)
        ]
        Wst_spill = spill_to_q_host(device_put_process_local(Wst_full_np, face_sh), delete=True)
        ppm_host = PPMBuildResult(
            omega_p=1.0,
            Wc0_q=None, B_q=None, Omega_q=None, valid_mask_q=None,
            unfulfilled_fraction=0.0, n_nodes_static=4,
            q_wedge=None,
            host_staged=True,
            shared_omega_ry=w_nodes,
            shared_B_poles=R_spills,
            shared_W_static_q=Wst_spill,
            shared_pole_live=np.ones(K, dtype=bool),
            fit_protocol="hl_gspace_fsum_shared_poles",
        )
        out_host = compute_sigma_c_ppm_omega_grid(
            wfns, ppm_host, meta, mesh,
            consume_ppm=True, ppm_cfg=ppm_cfg, sigma_cfg=sigma_cfg, mpa_cfg=mpa_cfg,
            omega_grid_ry=omega_grid_ry, ansatz=ComputeMode.HL_PPM,
            screening_diagrams=ScreeningDiagrams.W_RPA,
            print_fn=lambda *a, **k: None,
        )
        sig_host = np.asarray(out_host.sigma_c_kij.point(0))

        # 3. Resident IBZ q_wedge
        q_wedge = QirrOperator(values=None, **tables)
        ppm_wedge = PPMBuildResult(
            omega_p=1.0,
            Wc0_q=None, B_q=None, Omega_q=None, valid_mask_q=None,
            unfulfilled_fraction=0.0, n_nodes_static=4,
            q_wedge=q_wedge,
            host_staged=False,
            shared_omega_ry=w_nodes,
            shared_B_poles=device_put_process_local(R_wedge_np, sh_4d),
            shared_W_static_q=device_put_process_local(Wst_wedge_np, face_sh),
            shared_pole_live=np.ones(K, dtype=bool),
            fit_protocol="hl_gspace_fsum_shared_poles",
        )
        out_wedge = compute_sigma_c_ppm_omega_grid(
            wfns, ppm_wedge, meta, mesh,
            consume_ppm=False, ppm_cfg=ppm_cfg, sigma_cfg=sigma_cfg, mpa_cfg=mpa_cfg,
            omega_grid_ry=omega_grid_ry, ansatz=ComputeMode.HL_PPM,
            screening_diagrams=ScreeningDiagrams.W_RPA,
            print_fn=lambda *a, **k: None,
        )
        sig_wedge = np.asarray(out_wedge.sigma_c_kij.point(0))

    # 4. Independent direct analytic evaluation of Sigma_c(w, k, i, j)
    efermi = float(out_res.efermi_ry)
    w_abs = omega_grid_ry + efermi
    sig_ref = np.zeros((len(omega_grid_ry), nk, nb, nb), dtype=np.complex128)
    for iw, w_val in enumerate(w_abs):
        for ik in range(nk):
            for iq in range(nk):
                ik_mq = (ik - iq) % nk
                for m in range(nb):
                    em = enk[ik_mq, m]
                    is_occ = m < n_occ
                    w_st_m = -0.5 if is_occ else +0.5
                    sgn_m = -1.0 if is_occ else +1.0
                    C_im = psi_k[ik] * np.conj(psi_k[ik_mq, m])[None, :]
                    W_eff = w_st_m * Wst_full_np[iq]
                    for p_i in range(K):
                        W_eff = W_eff + R_full_np[p_i, iq] / (
                            w_val - em - sgn_m * (w_nodes[p_i] - 1j * eta_ry)
                        )
                    sig_ref[iw, ik] += (np.conj(C_im) @ W_eff @ C_im.T) / nk

    np.testing.assert_allclose(sig_host, sig_res, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sig_wedge, sig_res, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sig_res, sig_ref, rtol=1e-5, atol=1e-5)


def test_hl_ppm_screening_requests_trs_and_analytic_head():
    """Verify HL-PPM requests static W(0) only, allows broken TRS, and analytic head
    matches BerkeleyGW omega_p^2 / (1 - epsinv_00)."""
    import math
    from gw.gw_config import ComputeMode
    from gw.head_correction import HeadSample, fit_head_hl_analytic_from_sample
    from gw.ppm_pipeline import refuse_hl_ppm_without_trs
    from gw.screening import screening_requests_for

    cfg = NS(
        compute_mode=ComputeMode.HL_PPM,
        ppm=NS(omega_p=200.0),
    )
    reqs = screening_requests_for(ComputeMode.HL_PPM, cfg)
    assert len(reqs) == 1
    assert reqs[0].role == "static"
    assert reqs[0].omega_ry == 0.0 + 0.0j

    # Broken TRS is allowed for true G-space f-sum-rule HL-PPM (Hermitian static W0 + M1).
    refuse_hl_ppm_without_trs(cfg, NS(trs_allowed=False))

    # Analytic 3D q->0 head matches BerkeleyGW HL-GPP head exactly from static sample only.
    vol = 270.0
    nelec = 8.0
    vc0 = 1.8
    epsinv_00 = 0.085
    wcoul0 = epsinv_00 * vc0
    wc0_head = wcoul0 - vc0
    sample = HeadSample(
        vc0=vc0,
        wcoul0=wcoul0,
        source="s_tensor",
        omega=0.0 + 0.0j,
        sys_dim=3,
    )
    wp2_ref = 16.0 * math.pi * nelec / vol
    h_fit = fit_head_hl_analytic_from_sample(sample, omega_p_sq_ry=wp2_ref)
    wh_ref = math.sqrt(wp2_ref / (1.0 - epsinv_00))
    assert float(h_fit.omega_h) == pytest.approx(wh_ref, rel=1e-13)
    assert float(h_fit.wc_head_0) == pytest.approx(wc0_head, rel=1e-13)


def test_hl_ppm_live_zeta_without_write_zeta_and_missing_gate(monkeypatch):
    """Verify build_hl_ppm_poles works with a live ZetaG-like source (write_zeta=False),
    wires through compute_ppm_sigma_pipeline without W_probe_q, and enforces GATE hl_ppm_requires_zeta."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw import ppm_pipeline as PP, ppm_sigma as ps
    from gw.gw_config import ComputeMode
    from gw.hl_ppm import build_hl_ppm_poles
    from symmetry_maps.unfold_load import QirrOperator

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    crys = _build_epm_crystal("Si", kgrid=(2, 2, 2), ecutwfc_ry=5.0, n_bands=8)
    nk = crys["nk"]
    ng = crys["ng"]
    n_mu = ((ng + 12 + 3) // 4) * 4
    ops = _build_isdf_crystal_operators(crys, n_mu=n_mu)

    class _FakeLiveZetaG:
        """Minimal live ZetaG duck-type (write_zeta=False, streams 1 q on demand)."""

        def __init__(self):
            self.store = NS(Q=nk)
            self.ngk_per_q = np.full(nk, ng, dtype=np.int32)
            self.gvec_components = np.broadcast_to(crys["gvecs"].T[None, :, :], (nk, 3, ng)).copy()
            self.calls: list[int] = []

        def materialize_1q_zeta(self, q_idx: int):
            self.calls.append(int(q_idx))
            return device_put_process_local(ops["Z_all"][int(q_idx)].T[None], mush)

    live_z = _FakeLiveZetaG()
    V_op = QirrOperator.whole_zone(device_put_process_local(ops["V_all"], face_sh))
    W0_op = QirrOperator.whole_zone(device_put_process_local(ops["W0_all"], face_sh))
    kvecs_ints = np.rint(crys["k_frac"] * np.asarray(crys["kgrid"])[None, :]).astype(np.int32)
    sym = NS(trs_allowed=False, kvecs_asints=kvecs_ints)
    wfn = NS(
        avec=crys["avec"], bvec=crys["bvec"], blat=1.0,
        cell_volume=crys["cell_volume"],
        num_electrons=crys["n_elec"],
        ecutwfc_ry=5.0,
    )
    meta = NS(
        kgrid=crys["kgrid"], nk_tot=nk, n_rmu=n_mu,
        cell_volume=crys["cell_volume"], sys_dim=3,
        fft_grid=crys["fft_grid"],
        mu_active_mask=np.ones(n_mu, dtype=bool),
        mu_solve_extent=n_mu,
        mu_basis=None,
    )
    cfg = NS(
        do_screened=True,
        sys_dim=3,
        compute_mode=ComputeMode.HL_PPM,
        ppm=NS(omega_p=200.0, invalid_mode="static_limit", fallback_omega=2.0),
        head=NS(bare_coulomb_cutoff=5.0, screened_coulomb_cutoff=None, mc_average_vcoul_body=False),
        debug=NS(sigma_omega_grid_debug=True, sigma_freq_debug_output=False),
        omega_grid_ry=np.array([0.1]),
        sigma=None, mpa=None,
        screening=NS(diagrams="w_rpa"),
        sc_coarse_windows_ev=None,
    )
    rho_dev = device_put_process_local(crys["rho_G_box"], rep)

    # 1. Missing zeta_source fires GATE hl_ppm_requires_zeta cleanly.
    with pytest.raises(ValueError, match="GATE hl_ppm_requires_zeta"):
        build_hl_ppm_poles(
            V_q=V_op, W_static_q=W0_op, zeta_source=None,
            wfn=wfn, sym=sym, meta=meta, config=cfg, mesh_xy=mesh,
            rho_G_box=rho_dev, n_poles=8,
        )

    # 2. Live ZetaG works end-to-end through compute_ppm_sigma_pipeline without W_probe_q.
    captured: list = []
    plan_stub = NS(enabled=False, n_brackets=1, bounds=((0, 4),), counts=(4,))
    monkeypatch.setattr(PP, "plan_sigma_band_brackets", lambda *a, **k: plan_stub)
    monkeypatch.setattr(PP, "band_count_point", lambda a, i: a[i])
    monkeypatch.setattr(PP, "_fit_head_correction", lambda *a, **k: None)
    monkeypatch.setattr(PP, "_compute_analytic_head_diag", lambda *a, **k: None)
    monkeypatch.setattr(
        PP, "compute_sigma_c_ppm_omega_grid",
        lambda wfns, ppm, *a, **k: (
            captured.append(ppm),
            ps.SigmaOmegaResult(np.zeros((1, 1, 1, 1)), band_axis=None, efermi_ry=0.0),
        )[1],
    )
    PP.compute_ppm_sigma_pipeline(
        wfns=NS(), V_q=V_op, W_static_q=W0_op, W_probe_q=None,
        hl_zeta_source=live_z, rho_G_box=rho_dev,
        quad=NS(node_count=5), config=cfg, meta=meta, mesh_xy=mesh,
        head_resolver=None, band_slices=None, wfn=wfn, sym=sym,
        consume_screening=False, print_fn=lambda *a, **k: None,
    )
    assert len(captured) == 1
    ppm_built = captured[0]
    assert ppm_built.fit_protocol == "hl_gspace_fsum_shared_poles"
    assert ppm_built.n_nodes_static == 5
    assert live_z.calls == list(range(nk))
    assert ppm_built.shared_omega_ry is not None and len(ppm_built.shared_omega_ry) == 24
    R_built = np.asarray(gather_to_host(ppm_built.shared_B_poles))
    Wst_built = np.asarray(gather_to_host(ppm_built.shared_W_static_q))
    assert R_built.shape == (24, nk, n_mu, n_mu)
    assert Wst_built.shape == (nk, n_mu, n_mu)
    assert np.all(np.isfinite(R_built)) and np.all(np.isfinite(Wst_built))


def test_hl_ppm_real_wfn_live_zeta_vs_disk_exact_parity(tmp_path):
    """End-to-end production test on real QE magnetic spinor WFN.h5 (tests/hsuite/fixture):
    verifies compute_valence_rho_G_box, live ZetaG.materialize_1q_zeta (write_zeta=False)
    vs disk zeta.h5 (write_zeta=True) bit-for-bit parity, static-only IBZ screening,
    build_hl_ppm_poles, and full compute_sigma_xc(ComputeMode.HL_PPM)."""
    import os
    import shutil
    from pathlib import Path
    from common.collectives import gather_to_host
    from common.wfn_transforms import get_enk_bandrange
    from ffi import fft as F
    from gw.gw_config import ComputeMode, LorraxConfig
    from gw.gw_init import prepare_band_metadata, prepare_isdf_and_wavefunctions
    from gw.head_correction import HeadResolver
    from gw.hl_ppm import build_hl_ppm_poles, compute_valence_rho_G_box
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import compute_screening_model
    from gw.sigma_dispatch import compute_sigma_xc
    from symmetry_maps import SymMaps
    from wfn_loader import WfnLoader

    fixture = Path(__file__).resolve().parents[1] / "hsuite" / "fixture"
    if not (fixture / "WFN.h5").is_file():
        pytest.skip("tests/hsuite/fixture/WFN.h5 not present")

    mesh = _mesh_2x2()
    for fn in ("WFN.h5", "data-file-schema.xml"):
        shutil.copy2(fixture / fn, tmp_path / fn)

    with F.xla_reference():
        with WfnLoader(str(tmp_path / "WFN.h5"), mesh=mesh) as wfn:
            sym = SymMaps(wfn)
            # 1. Valence density rho_phys(G) from real WFN.h5 matches num_electrons to 1e-12.
            rho_G = compute_valence_rho_G_box(wfn, sym, meta=None, mesh_xy=mesh)
            ne_rho = float(np.real(jax.device_get(rho_G[0, 0, 0])))
            assert abs(ne_rho - float(wfn.num_electrons)) < 1e-12

            # 2. Orbit-closed centroid subset on the real FFT grid.
            grid = tuple(int(g) for g in wfn.fft_grid)
            pts = [
                (ix, iy, iz)
                for ix in range(0, grid[0], max(1, grid[0] // 2))
                for iy in range(0, grid[1], max(1, grid[1] // 2))
                for iz in range(0, grid[2], max(1, grid[2] // 2))
            ]
            perm_fft = sym.fft_grid_pullback(sym.active_symmetry_rows, grid)
            seen = set()
            for p in pts:
                flat = np.ravel_multi_index(p, grid)
                for row in perm_fft:
                    seen.add(int(row[flat]))
            cidx = np.stack(np.unravel_index(sorted(seen), grid), axis=1).astype(np.int32)
            cfile = tmp_path / "centroids.dat"
            np.savetxt(cfile, cidx, fmt="%d")
            noop = lambda *a, **k: None

            def _make_cfg(*, write_zeta: bool):
                deck = tmp_path / ("live.in" if not write_zeta else "disk.in")
                deck.write_text(
                    f'[system]\ncoulomb_truncation = "none"\nwfn_file = "{tmp_path / "WFN.h5"}"\n\n'
                    f'[gw]\ninterp_points_file = "{cfile}"\nnval = 3\nncond = 2\nnumber_bands = 7\n'
                    f'relativity = "2c"\ncalculation = "g0w0"\nfrequency_dependence = "hl_ppm"\n'
                    f'restart = false\nwrite_zeta = {"true" if write_zeta else "false"}\n'
                    f'broadening = 0.25\n\n'
                    f'[expert]\nhead_correction = "off"\nwrite_restart_tensors = true\n'
                    f'sigma_freq_debug_output = false\nhighest_occupied_band = 3\n'
                    f'band_degeneracy = "off"\nmemory_per_device_gb = 2.0\n'
                )
                return LorraxConfig.from_input_file(str(deck), print_fn=noop)

            cfg_live = _make_cfg(write_zeta=False)
            cfg_disk = _make_cfg(write_zeta=True)

            # 3. Stage 1 with write_zeta=False retains live ZetaG without writing zeta*.h5.
            meta_l, bs_l, _ = prepare_band_metadata(
                cidx, cfg_live, mesh, len(cidx), noop, sym, wfn, lattice=grid
            )
            enk_l = get_enk_bandrange(wfn, sym, (bs_l.b0, bs_l.b3), (bs_l.b0, bs_l.b3))[0]
            tmp_l = tmp_path / "tmp_live"
            tmp_l.mkdir()
            isdf_l = prepare_isdf_and_wavefunctions(
                cfg=cfg_live, wfn=wfn, sym=sym, meta=meta_l,
                centroid_indices=cidx, band_slices=bs_l, mesh_xy=mesh,
                tmp_dir=str(tmp_l), tensors_filename=str(tmp_l / "interactions.h5"),
                print0=noop, bgw_v_grid_fn=None,
            )
            try:
                assert isdf_l.hl_zeta_source is not None
                assert hasattr(isdf_l.hl_zeta_source, "materialize_1q_zeta")
                assert not list(tmp_l.glob("zeta*.h5"))

                # 4. Stage 2 static-only IBZ screening + Stage 3 HL-PPM poles & Sigma_xc.
                quad_l, e_ref_l = build_static_quadrature(
                    isdf_l.wf_bundle, cfg_live.minimax_config, print_fn=noop
                )
                W_by_role = compute_screening_model(
                    ComputeMode.HL_PPM, isdf_l.wf_bundle, isdf_l.V_qmunu,
                    quad=quad_l, e_ref=e_ref_l, sym=sym, centroid_indices=cidx,
                    config=cfg_live, meta=meta_l, mesh_xy=mesh,
                    run_dir=str(tmp_path), label="live", wfn=wfn,
                    material_class="insulator", print_fn=noop,
                    V_q_scr=isdf_l.V_q_scr,
                )
                assert list(W_by_role.keys()) == ["static"]
                ppm_l = build_hl_ppm_poles(
                    V_q=isdf_l.V_qmunu, W_static_q=W_by_role["static"],
                    zeta_source=isdf_l.hl_zeta_source, wfn=wfn, sym=sym, meta=meta_l,
                    config=cfg_live, mesh_xy=mesh, V_q_scr=isdf_l.V_q_scr,
                    print_fn=noop,
                )
                R_live = np.asarray(gather_to_host(ppm_l.shared_B_poles))
                Wst_live = np.asarray(gather_to_host(ppm_l.shared_W_static_q))

                head_res = HeadResolver(cfg_live, str(tmp_path), wfn, sym, meta_l, noop, mesh=mesh)
                sig_l = compute_sigma_xc(
                    ComputeMode.HL_PPM,
                    wfns=isdf_l.wf_bundle, V_q=isdf_l.V_qmunu, W_by_role=W_by_role,
                    e_qp_ev=np.asarray(enk_l, dtype=np.float64) * RYD_TO_EV,
                    static_head_terms=None, head_resolver=head_res,
                    quad=quad_l, config=cfg_live, meta=meta_l, mesh_xy=mesh,
                    sym=sym, wfn=wfn, band_slices=bs_l,
                    input_dir=str(tmp_path), write_sigma_omega_h5=False,
                    omit_v_h=True, material_class="insulator",
                    print_fn=noop,
                    hl_zeta_source=isdf_l.hl_zeta_source, V_q_scr=isdf_l.V_q_scr,
                )
                sig_xc_live = np.asarray(gather_to_host(sig_l.sigma_xc_kij_ry))
                assert np.all(np.isfinite(sig_xc_live))
            finally:
                if isdf_l.hl_zeta_source is not None:
                    isdf_l.hl_zeta_source.close()

            # 5. Stage 1 with write_zeta=True writes zeta.h5; feeding the SAME (V_q, W0)
            #    into build_hl_ppm_poles matches live ZetaG bit-for-bit (< 1e-13).
            meta_d, bs_d, _ = prepare_band_metadata(
                cidx, cfg_disk, mesh, len(cidx), noop, sym, wfn, lattice=grid
            )
            tmp_d = tmp_path / "tmp_disk"
            tmp_d.mkdir()
            isdf_d = prepare_isdf_and_wavefunctions(
                cfg=cfg_disk, wfn=wfn, sym=sym, meta=meta_d,
                centroid_indices=cidx, band_slices=bs_d, mesh_xy=mesh,
                tmp_dir=str(tmp_d), tensors_filename=str(tmp_d / "interactions.h5"),
                print0=noop, bgw_v_grid_fn=None,
            )
            # The file is written behind the V pass; closing the live source completes it.
            held = isdf_d.hl_zeta_source
            assert held.holds_zeta and held.writing
            held.close()
            isdf_d.hl_zeta_source = held.path
            assert isinstance(isdf_d.hl_zeta_source, str) and os.path.isfile(isdf_d.hl_zeta_source)
            ppm_d = build_hl_ppm_poles(
                V_q=isdf_l.V_qmunu, W_static_q=W_by_role["static"],
                zeta_source=isdf_d.hl_zeta_source, wfn=wfn, sym=sym, meta=meta_l,
                config=cfg_live, mesh_xy=mesh, V_q_scr=isdf_l.V_q_scr,
                print_fn=noop,
            )
            R_disk = np.asarray(gather_to_host(ppm_d.shared_B_poles))
            Wst_disk = np.asarray(gather_to_host(ppm_d.shared_W_static_q))
            assert float(np.max(np.abs(R_live - R_disk))) < 1e-13
            assert float(np.max(np.abs(Wst_live - Wst_disk))) < 1e-13
            sig_d = compute_sigma_xc(
                ComputeMode.HL_PPM,
                wfns=isdf_l.wf_bundle, V_q=isdf_l.V_qmunu, W_by_role=W_by_role,
                e_qp_ev=np.asarray(enk_l, dtype=np.float64) * RYD_TO_EV,
                static_head_terms=None, head_resolver=head_res,
                quad=quad_l, config=cfg_live, meta=meta_l, mesh_xy=mesh,
                sym=sym, wfn=wfn, band_slices=bs_l,
                input_dir=str(tmp_path), write_sigma_omega_h5=False,
                omit_v_h=True, material_class="insulator",
                print_fn=noop,
                hl_zeta_source=isdf_d.hl_zeta_source, V_q_scr=isdf_l.V_q_scr,
            )
            sig_xc_disk = np.asarray(gather_to_host(sig_d.sigma_xc_kij_ry))
            assert float(np.max(np.abs(sig_xc_live - sig_xc_disk))) < 1e-13


def _build_2d_slab_epm_crystal(
    kgrid: tuple[int, int, int] = (2, 2, 1),
    a: float = 7.5,
    Lz: float = 20.0,
    ecutwfc_ry: float = 3.5,
    n_bands: int = 8,
) -> dict:
    """Self-contained 2D slab EPM insulator (localized sheet in vacuum, Ismail-Beigi slab)."""
    avec = np.diag([a, a, Lz]).astype(np.float64)
    cell_volume = float(a * a * Lz)
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    zc = 0.5 * Lz

    nkx, nky, nkz = kgrid
    k_frac = np.array(
        [[ix / nkx, iy / nky, iz / nkz]
         for ix in range(nkx) for iy in range(nky) for iz in range(nkz)],
        dtype=np.float64,
    )
    nk = len(k_frac)

    gmax_xy = int(np.ceil(np.sqrt(ecutwfc_ry) / bvec[0, 0])) + 1
    gmax_z = int(np.ceil(np.sqrt(ecutwfc_ry) / bvec[2, 2])) + 1
    fft_grid = (2 * gmax_xy + 2, 2 * gmax_xy + 2, 2 * gmax_z + 2)
    miller_all = np.array(
        [[gx, gy, gz]
         for gx in range(-gmax_xy, gmax_xy + 1)
         for gy in range(-gmax_xy, gmax_xy + 1)
         for gz in range(-gmax_z, gmax_z + 1)],
        dtype=np.int64,
    )
    g_cart_all = miller_all @ bvec
    g2_all = np.sum(g_cart_all ** 2, axis=1)
    keep = g2_all <= ecutwfc_ry + 1e-12
    order = np.argsort(g2_all[keep], kind="stable")
    gvecs = miller_all[keep][order].astype(np.int32)
    ng = len(gvecs)

    # Localized 2D sheet potential V(x,y,z) = [-0.65 - 0.30*(cos(2pi x/a) + cos(2pi y/a))] * exp(-z^2/(2*w^2))
    nx, ny, nz = fft_grid
    xg = np.arange(nx) / nx
    yg = np.arange(ny) / ny
    zg = (np.arange(nz) / nz)
    zg = np.where(zg > 0.5, zg - 1.0, zg) * Lz
    w_sheet = 1.6
    v_xy = -0.75 - 0.35 * (np.cos(2.0 * np.pi * xg)[:, None] + np.cos(2.0 * np.pi * yg)[None, :])
    v_r = v_xy[:, :, None] * np.exp(-0.5 * (zg / w_sheet) ** 2)[None, None, :]
    v_G_box = np.fft.fftn(v_r) / float(nx * ny * nz)

    dG = gvecs[:, None, :] - gvecs[None, :, :]
    V_loc = v_G_box[dG[..., 0] % nx, dG[..., 1] % ny, dG[..., 2] % nz]
    V_loc = 0.5 * (V_loc + V_loc.conj().T)

    n_occ = 1
    nb = min(n_bands, ng)
    enk = np.zeros((nk, nb), dtype=np.float64)
    psi_G = np.zeros((nk, nb, ng), dtype=np.complex128)
    for ik in range(nk):
        kG = (k_frac[ik][None, :] + gvecs) @ bvec
        H = V_loc.copy()
        H[np.arange(ng), np.arange(ng)] += np.sum(kG ** 2, axis=1)
        evals, evecs = np.linalg.eigh(H)
        enk[ik] = evals[:nb]
        psi_G[ik] = evecs[:, :nb].T

    # Ensure finite gap between valence and conduction manifolds.
    assert float(np.min(enk[:, n_occ:]) - np.max(enk[:, :n_occ])) > 0.05

    nr = int(np.prod(fft_grid))
    u_r = np.zeros((nk, nb, nr), dtype=np.complex128)
    gx_i = gvecs[:, 0] % nx
    gy_i = gvecs[:, 1] % ny
    gz_i = gvecs[:, 2] % nz
    for ik in range(nk):
        for n in range(nb):
            box = np.zeros(fft_grid, dtype=np.complex128)
            box[gx_i, gy_i, gz_i] = psi_G[ik, n]
            u_r[ik, n] = (nr / np.sqrt(cell_volume)) * np.fft.ifftn(box).ravel()

    f_spin = 2.0
    rho_r = (f_spin / nk) * np.sum(np.abs(u_r[:, :n_occ, :]) ** 2, axis=(0, 1)).reshape(fft_grid)
    n_elec = float(np.sum(rho_r) * cell_volume / nr)
    rho_G_box = (cell_volume / nr) * np.fft.fftn(rho_r)

    return dict(
        name="slab2d_epm",
        avec=avec, bvec=bvec, cell_volume=cell_volume, zc=zc,
        kgrid=kgrid, k_frac=k_frac, nk=nk,
        fft_grid=fft_grid, nr=nr,
        gvecs=gvecs, ng=ng,
        enk=enk, psi_G=psi_G, u_r=u_r,
        n_occ=n_occ, nb=nb, f_spin=f_spin, n_elec=n_elec,
        rho_r=rho_r, rho_G_box=rho_G_box,
    )


def test_hl_ppm_2d_slab_body_wing_matches_exact_bgw_gspace():
    """2D slab HL-PPM body/wing uses truncated Ismail-Beigi v_2D(q+G) in Omega^2_{GG'}(q),
    matching exact BerkeleyGW 2D wpeff.f90 G-space HL-GPP to < 2 meV (unlike untruncated 3D)."""
    from scipy.linalg import qr
    from common.collectives import device_put_process_local, gather_to_host
    from gw.epsmat_export import eigh_plan
    from gw.hl_ppm import default_hl_pole_nodes_ry, project_hl_ppm_1q_tiled

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    crys = _build_2d_slab_epm_crystal(kgrid=(2, 2, 1), a=7.5, Lz=20.0, ecutwfc_ry=3.0, n_bands=8)
    nk, nb, nr = crys["u_r"].shape
    ng = crys["ng"]
    n_mu = ((max(ng + 24, 96) + 3) // 4) * 4

    # Build ISDF basis + exact 2D slab truncated Coulomb operators.
    u_r = crys["u_r"]
    gvecs = crys["gvecs"]
    bvec = crys["bvec"]
    vol = crys["cell_volume"]
    zc = crys["zc"]
    fft_grid = crys["fft_grid"]
    kgrid = crys["kgrid"]
    k_frac = crys["k_frac"]
    enk = crys["enk"]
    n_occ = crys["n_occ"]
    f_spin = crys["f_spin"]

    rng = np.random.default_rng(7)
    n_sketch = min(max(2 * n_mu, 192), nk * nb * nb)
    rows = np.empty((n_sketch, nr), dtype=np.complex128)
    for s in range(n_sketch):
        ik = s % nk
        c1 = rng.standard_normal(nb) + 1j * rng.standard_normal(nb)
        c2 = rng.standard_normal(nb) + 1j * rng.standard_normal(nb)
        rows[s] = np.tensordot(c1, np.conj(u_r[ik]), axes=(0, 0)) * np.tensordot(c2, u_r[ik], axes=(0, 0))
    _, _, piv = qr(rows, pivoting=True, mode="economic")
    centroids = np.sort(piv[:n_mu])

    nx, ny, nz = fft_grid
    ix = centroids // (ny * nz)
    iy = (centroids // nz) % ny
    iz = centroids % nz
    r_frac = np.stack([ix / nx, iy / ny, iz / nz], axis=-1)
    k_phase = np.exp(2j * np.pi * (k_frac @ r_frac.T))
    phi_mu = u_r[:, :, centroids] * k_phase[:, None, :]

    Z_all = np.zeros((nk, ng, n_mu), dtype=np.complex128)
    M_cache = {}
    for iq in range(nk):
        Y_list, C_list = [], []
        for ik in range(nk):
            ik_mq, M_nm = _pair_density_G(u_r, k_frac, ik, iq, gvecs, fft_grid, vol, kgrid)
            M_cache[(ik, iq)] = (ik_mq, M_nm)
            Y_list.append(np.conj(M_nm).reshape(nb * nb, ng).T)
            C_nm = phi_mu[ik, :, None, :] * np.conj(phi_mu[ik_mq, None, :, :])
            C_list.append(C_nm.reshape(nb * nb, n_mu).T)
        Y = np.concatenate(Y_list, axis=1)
        C = np.concatenate(C_list, axis=1)
        evals, evecs = np.linalg.eigh(C @ C.conj().T)
        keep = evals > 1e-12 * evals.max()
        CCt_pinv = (evecs[:, keep] / evals[keep]) @ evecs[:, keep].conj().T
        Z_all[iq] = (Y @ C.conj().T) @ CCt_pinv

    def _v_2d_q(iq):
        qG = (k_frac[iq][None, :] + gvecs) @ bvec
        qG2 = np.sum(qG * qG, axis=1)
        kxy = np.sqrt(qG[:, 0] ** 2 + qG[:, 1] ** 2)
        kz = qG[:, 2]
        f2d = 1.0 - np.exp(-zc * kxy) * np.cos(kz * zc)
        return np.where(qG2 > 1e-12, (8.0 * np.pi / (vol * np.where(qG2 > 1e-12, qG2, 1.0))) * f2d, 0.0)

    def _chi0_G(iq, z):
        chi = np.zeros((ng, ng), dtype=np.complex128)
        for ik in range(nk):
            ik_mq, M_nm = M_cache[(ik, iq)]
            M_vc = np.conj(M_nm[:n_occ, n_occ:, :])
            dE = enk[ik, :n_occ, None] - enk[ik_mq, None, n_occ:]
            denom = (1.0 / (z + dE) - 1.0 / (z - dE)).ravel()
            M_flat = M_vc.reshape(-1, ng)
            chi += (f_spin / nk) * ((M_flat * denom[:, None]).T @ np.conj(M_flat))
        return chi

    v_all = np.stack([_v_2d_q(iq) for iq in range(nk)], axis=0)
    V_all = np.empty((nk, n_mu, n_mu), dtype=np.complex128)
    W0_all = np.empty((nk, n_mu, n_mu), dtype=np.complex128)
    epsinv_exact_all = np.empty((nk, ng, ng), dtype=np.complex128)
    for iq in range(nk):
        v = v_all[iq]
        Z = Z_all[iq]
        V = 0.5 * (Z.conj().T @ (v[:, None] * Z) + (Z.conj().T @ (v[:, None] * Z)).conj().T)
        V_all[iq] = V
        epsinv_0 = np.linalg.inv(np.eye(ng, dtype=np.complex128) - v[:, None] * _chi0_G(iq, 0.0 + 0.0j))
        epsinv_exact_all[iq] = epsinv_0
        Wc0_G = (epsinv_0 - np.eye(ng)) * v[None, :]
        W0_all[iq] = V + 0.5 * (Z.conj().T @ Wc0_G @ Z + (Z.conj().T @ Wc0_G @ Z).conj().T)

    ops = dict(
        Z_all=Z_all, phi_mu=phi_mu, M_cache=M_cache,
        v_all=v_all, V_all=V_all, W0_all=W0_all, epsinv_exact_all=epsinv_exact_all,
    )
    sig_bgw_2d = _bgw_gspace_hl_sigma_c(crys, ops, invalid_mode="static_limit")

    w_nodes = default_hl_pole_nodes_ry(crys["n_elec"], crys["cell_volume"], n_poles=24)
    assert float(w_nodes[-1]) >= 40.0  # vacuum-safe upper pole ceiling
    rho_G_dev = device_put_process_local(np.asarray(crys["rho_G_box"], dtype=np.complex128), rep)
    eigh_op = eigh_plan(mesh, n_mu)
    mu_mask = np.ones(n_mu, dtype=bool)
    K = len(w_nodes)
    R_all = np.empty((nk, K, n_mu, n_mu), dtype=np.complex128)
    Wst_all = np.empty((nk, n_mu, n_mu), dtype=np.complex128)
    for iq in range(nk):
        R_1q, Wst_1q, _, _ = project_hl_ppm_1q_tiled(
            V_1q=device_put_process_local(V_all[iq : iq + 1], face_sh),
            Wc0_1q=device_put_process_local((W0_all - V_all)[iq : iq + 1], face_sh),
            zeta_1q=device_put_process_local(Z_all[iq].T[None], mush),
            gvecs_q=gvecs,
            q_frac=k_frac[iq],
            bvec=bvec,
            v_q=v_all[iq],
            rho_G_box=rho_G_dev,
            cell_volume=vol,
            w_nodes_ry=w_nodes,
            mesh_xy=mesh,
            eigh_op=eigh_op,
            mu_active_mask=mu_mask,
            invalid_mode="static_limit",
            g_tile_size=32,
        )
        R_all[iq] = np.asarray(gather_to_host(R_1q))
        Wst_all[iq] = np.asarray(gather_to_host(Wst_1q))

    sig_new = _eval_shared_poles_sigma_c(crys, ops, w_nodes, R_all, Wst_all)
    d_vbm = abs(float(np.real(sig_new[0, n_occ - 1] - sig_bgw_2d[0, n_occ - 1]))) * RYD_TO_EV * 1e3
    d_cbm = abs(float(np.real(sig_new[0, n_occ] - sig_bgw_2d[0, n_occ]))) * RYD_TO_EV * 1e3
    d_gap = abs(float(np.real(
        (sig_new[0, n_occ] - sig_new[0, n_occ - 1]) - (sig_bgw_2d[0, n_occ] - sig_bgw_2d[0, n_occ - 1])
    ))) * RYD_TO_EV * 1e3
    assert d_vbm < 2.0, f"2D slab HL-PPM VBM err {d_vbm:.2f} meV >= 2.0 meV"
    assert d_cbm < 2.0, f"2D slab HL-PPM CBM err {d_cbm:.2f} meV >= 2.0 meV"
    assert d_gap < 2.0, f"2D slab HL-PPM gap err {d_gap:.2f} meV >= 2.0 meV"


def test_hl_ppm_2d_slab_head_ws_cubature_and_vacuum_invariance():
    """2D slab HL-PPM head integrates the truncated 2D f-sum rule on the exact WS cubature,
    matches brute-force WS cubature to < 0.05 meV, preserves the static head to 1e-13, and
    keeps its q->0 plasmon limit invariant under doubling vacuum height L_z."""
    import math
    from vcoul import CoulombGeometry, Slab2D, slab_minibz_photon_cubature
    from gw.head_correction import (
        HeadSample,
        HeadSigmaDiag,
        compute_ppm_head_sigma_diag,
        fit_head_hl_analytic_from_sample,
        on_shell_occupied_head_sigma_ry,
    )

    a = 6.02  # monolayer MoS2 in-plane lattice constant (bohr)
    kgrid = (6, 6, 1)
    nelec = 26.0
    alpha_2d_ha = 5.5
    nk_tot = 36
    A_2d = (math.sqrt(3.0) / 2.0) * a * a
    wt_q0_analytic = math.sqrt((2.0 * (nelec / A_2d)) / (0.5 * alpha_2d_ha))

    q0_min_poles = []
    for Lz in (24.0, 48.0):
        avec = np.array([
            [a, 0.0, 0.0],
            [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, Lz],
        ], dtype=np.float64)
        vol = abs(float(np.linalg.det(avec)))
        bvec = 2.0 * np.pi * np.linalg.inv(avec).T
        geom = CoulombGeometry(bvec=bvec, cell_volume=vol)
        # Physical 2D sheet polarizability: S_cart scales as 1/L_z.
        S_cart = np.diag([-(alpha_2d_ha / (2.0 * Lz)), -(alpha_2d_ha / (2.0 * Lz)), 0.0]).astype(np.complex128)
        vc0, wcoul0 = Slab2D().q0_average(geom, kgrid, S_cart=S_cart)
        sample = HeadSample(
            vc0=complex(vc0), wcoul0=complex(wcoul0),
            source="s_tensor", omega=0.0j, S_cart=S_cart, sys_dim=2,
        )
        wp2 = 16.0 * math.pi * nelec / vol
        head = fit_head_hl_analytic_from_sample(
            sample, omega_p_sq_ry=wp2, geometry=geom, kgrid=kgrid,
        )
        assert head.poles_ry is not None and head.residues_ry is not None
        assert len(head.poles_ry) >= 8
        assert all(p > 0.0 for p in head.poles_ry)
        assert all(r > 0.0 for r in head.residues_ry)

        # 1. Exact static COHSEX head sum rule: sum_p (-2 R_p / Omega_p) == W^c_head(0).
        wc_reconstructed = sum(-2.0 * r / p for p, r in zip(head.poles_ry, head.residues_ry))
        assert wc_reconstructed == pytest.approx(float(np.real(wcoul0 - vc0)), rel=1e-13, abs=1e-13)

        # 2. Exact match against brute-force WS cubature on-shell AND off-shell (delta = -0.3 Ry).
        receipt = slab_minibz_photon_cubature(Slab2D(), geom, kgrid)
        chunk = receipt.chunks[-1]
        nv = int(chunk.physical_count)
        w = np.asarray(chunk.sample_weight[:nv], dtype=np.float64)
        w = w / np.sum(w)
        qc = np.asarray(chunk.q_cart[:nv], dtype=np.float64)
        q2 = np.sum(qc * qc, axis=1)
        v = np.asarray(chunk.D_raw[:nv, 0, 0], dtype=np.float64)
        neg_qSq = -np.real(np.einsum("qi,ij,qj->q", qc, S_cart, qc))
        eps = 1.0 + v * neg_qSq
        wc_q = v / eps - v
        wt_q = np.sqrt((wp2 / (8.0 * np.pi)) * (q2 / neg_qSq) * eps)
        R_q = -0.5 * wc_q * wt_q

        omega_grid = np.array([-0.3, 0.0, +0.3], dtype=np.float64)
        enk = np.array([[0.0, 0.2]], dtype=np.float64)
        eta = 1.0e-6
        sig_got = compute_ppm_head_sigma_diag(
            head, omega_grid_ry=omega_grid, enk_ry=enk, efermi_ry=0.0,
            n_occ=1, cell_volume=vol, nk_tot=nk_tot, eta=eta,
        )
        # HeadSigmaDiag matches compute_ppm_head_sigma_diag to machine precision.
        hsd = HeadSigmaDiag.build(
            omega_grid_ry=omega_grid, enk_ry=enk, efermi_ry=0.0,
            occupations=np.array([1.0, 0.0]),
            poles_ry=np.asarray(head.poles_ry, dtype=np.complex128) - 1j * eta,
            residues_ry=np.asarray(head.residues_ry, dtype=np.float64),
            cell_volume=vol, nk_tot=nk_tot,
        )
        np.testing.assert_allclose(np.asarray(hsd), sig_got, rtol=1e-14, atol=1e-14)
        assert on_shell_occupied_head_sigma_ry(head, cell_volume=vol, nk_tot=nk_tot, eta=eta) == pytest.approx(
            float(np.real(sig_got[1, 0, 0])), rel=1e-13
        )

        # Brute-force reference at delta = -0.3 Ry for occupied state (n=0) and empty state (n=1).
        pref = 1.0 / (vol * nk_tot)
        ref_occ = pref * np.sum(w * R_q / (-0.3 + wt_q - 1j * eta))
        ref_emp = pref * np.sum(w * R_q / ((-0.3 - 0.2) - (wt_q - 1j * eta)))
        assert abs(float(np.real(sig_got[0, 0, 0] - ref_occ))) * RYD_TO_EV * 1e3 < 0.05
        assert abs(float(np.real(sig_got[0, 0, 1] - ref_emp))) * RYD_TO_EV * 1e3 < 0.05

        # 3. q->0 plasmon limit is L_z-independent and matches sqrt(2 n_2D / alpha_2D).
        q0_min_poles.append(min(head.poles_ry))
        assert min(head.poles_ry) == pytest.approx(wt_q0_analytic, rel=0.02)

        # 4. S_cart=None fallback uses exact moment-matched effective 2D pole.
        sample_nos = HeadSample(
            vc0=complex(vc0), wcoul0=complex(wcoul0),
            source="epshead", omega=0.0j, S_cart=None, sys_dim=2,
        )
        head_nos = fit_head_hl_analytic_from_sample(
            sample_nos, omega_p_sq_ry=wp2, geometry=geom, kgrid=kgrid,
        )
        assert head_nos.poles_ry is None
        assert head_nos.omega_h == pytest.approx(head.omega_h, rel=1e-12)

    assert q0_min_poles[0] == pytest.approx(q0_min_poles[1], rel=1e-3)


def test_hl_ppm_full_cutoff_hybrid_tail_exact_static_and_parity(tmp_path):
    """Full-cutoff hybrid (exact core G-space HL-GPP + exact full-cutoff complement
    Delta W_c^tail = V_full chi^mu V_full - V_core chi^mu V_core at w_tail = sqrt(E_core*ecut)):
    1. Preserves exact full-cutoff static W_0 - V (non-zero q) across resident AND
       host-streamed _HostZeta1Q + pole-batched Tier-2 spill paths (< 1e-12 parity).
    2. Frees V_1q and Wc0_1q BEFORE on_pole_batch runs (gn_ppm HBM parity).
    3. Recovers full-cutoff Sigma_c far more accurately than truncating at E_core."""
    from common.collectives import (
        device_put_process_local,
        gather_to_host,
        release_host_spill,
        slice_host_spill,
    )
    from gw.epsmat_export import eigh_plan
    from gw.gw_config import ComputeMode
    from gw.hl_ppm import build_hl_ppm_poles, default_hl_pole_nodes_ry, project_hl_ppm_1q_tiled
    from symmetry_maps.unfold_load import QirrOperator

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    crys = _build_epm_crystal("Si", kgrid=(2, 2, 2), ecutwfc_ry=6.0, n_bands=10)
    nk, ng = crys["nk"], crys["ng"]
    n_mu = ((max(ng + 48, 128) + 3) // 4) * 4
    ops = _build_isdf_crystal_operators(crys, n_mu=n_mu)

    class _FakeZeta:
        def __init__(self):
            self.store = NS(Q=nk)
            self.ngk_per_q = np.full(nk, ng, dtype=np.int32)
            self.gvec_components = np.broadcast_to(crys["gvecs"].T[None, :, :], (nk, 3, ng)).copy()

        def materialize_1q_zeta(self, q_idx: int, *, to_host: bool = False):
            arr = device_put_process_local(ops["Z_all"][int(q_idx)].T[None], mush)
            if not to_host:
                return arr
            shards = {
                sh.device: np.asarray(jax.device_get(sh.data), dtype=np.complex128)[0]
                for sh in arr.addressable_shards
            }
            arr.delete()
            return shards

    V_op = QirrOperator.whole_zone(device_put_process_local(ops["V_all"], face_sh))
    W0_op = QirrOperator.whole_zone(device_put_process_local(ops["W0_all"], face_sh))
    kvecs_ints = np.rint(crys["k_frac"] * np.asarray(crys["kgrid"])[None, :]).astype(np.int32)
    sym = NS(trs_allowed=True, kvecs_asints=kvecs_ints)
    ecut_full_q = max(
        float(np.max(np.sum(((crys["k_frac"][iq][None, :] + crys["gvecs"]) @ crys["bvec"]) ** 2, axis=1)))
        for iq in range(nk)
    ) + 0.1
    wfn = NS(
        avec=crys["avec"], bvec=crys["bvec"], blat=1.0,
        cell_volume=crys["cell_volume"], num_electrons=crys["n_elec"], ecutwfc_ry=ecut_full_q,
    )
    meta = NS(
        kgrid=crys["kgrid"], nk_tot=nk, n_rmu=n_mu,
        cell_volume=crys["cell_volume"], sys_dim=3, fft_grid=crys["fft_grid"],
        mu_active_mask=np.ones(n_mu, dtype=bool), mu_basis=None, tmp_dir=str(tmp_path),
    )
    cfg = NS(
        sys_dim=3, compute_mode=ComputeMode.HL_PPM,
        ppm=NS(invalid_mode="static_limit", fallback_omega=2.0),
        head=NS(bare_coulomb_cutoff=ecut_full_q, screened_coulomb_cutoff=None, mc_average_vcoul_body=False),
    )
    rho_dev = device_put_process_local(crys["rho_G_box"], rep)
    zsrc = _FakeZeta()

    # 1. Exact full-sphere (core_cutoff_ry=0.0 disables hybrid)
    ppm_full = build_hl_ppm_poles(
        V_q=V_op, W_static_q=W0_op, zeta_source=zsrc,
        wfn=wfn, sym=sym, meta=meta, config=cfg, mesh_xy=mesh,
        rho_G_box=rho_dev, n_poles=24, g_tile_size=24, core_cutoff_ry=0.0,
        print_fn=lambda *a, **k: None,
    )
    R_full = np.asarray(gather_to_host(ppm_full.shared_B_poles))
    Wst_full = np.asarray(gather_to_host(ppm_full.shared_W_static_q))
    w24 = ppm_full.shared_omega_ry

    # 2. Full-cutoff hybrid at E_core = 3.5 Ry (strictly < 6.0 Ry) — resident vs host-zeta + pole-batched spill
    ppm_hyb = build_hl_ppm_poles(
        V_q=V_op, W_static_q=W0_op, zeta_source=zsrc,
        wfn=wfn, sym=sym, meta=meta, config=cfg, mesh_xy=mesh,
        rho_G_box=rho_dev, n_poles=24, g_tile_size=24, core_cutoff_ry=3.5,
        print_fn=lambda *a, **k: None,
    )
    R_hyb = np.asarray(gather_to_host(ppm_hyb.shared_B_poles))
    Wst_hyb = np.asarray(gather_to_host(ppm_hyb.shared_W_static_q))

    ppm_hyb_t2 = build_hl_ppm_poles(
        V_q=V_op, W_static_q=W0_op, zeta_source=zsrc,
        wfn=wfn, sym=sym, meta=meta, config=cfg, mesh_xy=mesh,
        rho_G_box=rho_dev, n_poles=24, g_tile_size=24, core_cutoff_ry=3.5,
        max_pole_batch=4, force_stage_poles=True, force_host_zeta=True,
        print_fn=lambda *a, **k: None,
    )
    try:
        R_hyb_t2 = np.stack(
            [np.asarray(gather_to_host(slice_host_spill(sp, 0, nk))) for sp in ppm_hyb_t2.shared_B_poles],
            axis=0,
        )
        Wst_hyb_t2 = np.asarray(gather_to_host(slice_host_spill(ppm_hyb_t2.shared_W_static_q, 0, nk)))
        assert float(np.max(np.abs(R_hyb_t2 - R_hyb))) < 1.0e-12
        assert float(np.max(np.abs(Wst_hyb_t2 - Wst_hyb))) < 1.0e-12
    finally:
        for sp in ppm_hyb_t2.shared_B_poles:
            release_host_spill(sp)
        release_host_spill(ppm_hyb_t2.shared_W_static_q)

    # Exact static full-cutoff sum rule at every q: W_hyb(0) == W_full(0) (exact full 6 Ry cutoff!)
    W0_from_full = Wst_full + np.tensordot(-2.0 / w24, R_full, axes=([0], [0]))
    W0_from_hyb = Wst_hyb + np.tensordot(-2.0 / w24, R_hyb, axes=([0], [0]))
    rel_static = float(np.linalg.norm(W0_from_hyb - W0_from_full) / np.linalg.norm(W0_from_full))
    assert rel_static < 1.0e-4, f"Hybrid static full-cutoff drift {rel_static:.3e}"

    # Verify Sigma_c: hybrid (full cutoff) beats naive truncation at E_core = 3.5 Ry dramatically!
    cfg_trunc = NS(
        sys_dim=3, compute_mode=ComputeMode.HL_PPM,
        ppm=NS(invalid_mode="static_limit", fallback_omega=2.0),
        head=NS(bare_coulomb_cutoff=ecut_full_q, screened_coulomb_cutoff=3.5, mc_average_vcoul_body=False),
    )
    ppm_trunc = build_hl_ppm_poles(
        V_q=V_op, W_static_q=W0_op, zeta_source=zsrc,
        wfn=wfn, sym=sym, meta=meta, config=cfg_trunc, mesh_xy=mesh,
        rho_G_box=rho_dev, n_poles=24, g_tile_size=24, core_cutoff_ry=0.0,
        print_fn=lambda *a, **k: None,
    )
    R_trunc = np.asarray(gather_to_host(ppm_trunc.shared_B_poles))
    Wst_trunc = np.asarray(gather_to_host(ppm_trunc.shared_W_static_q))

    sig_full = _eval_shared_poles_sigma_c(crys, ops, w24, R_full.transpose(1, 0, 2, 3), Wst_full)
    sig_hyb = _eval_shared_poles_sigma_c(crys, ops, w24, R_hyb.transpose(1, 0, 2, 3), Wst_hyb)
    sig_trunc = _eval_shared_poles_sigma_c(crys, ops, w24, R_trunc.transpose(1, 0, 2, 3), Wst_trunc)

    mae_hyb = float(np.mean(np.abs(np.real(sig_hyb - sig_full)))) * RYD_TO_EV * 1e3
    mae_trunc = float(np.mean(np.abs(np.real(sig_trunc - sig_full)))) * RYD_TO_EV * 1e3
    gap_hyb = abs(float(np.real((sig_hyb[0, 4] - sig_hyb[0, 3]) - (sig_full[0, 4] - sig_full[0, 3])))) * RYD_TO_EV * 1e3
    gap_trunc = abs(float(np.real((sig_trunc[0, 4] - sig_trunc[0, 3]) - (sig_full[0, 4] - sig_full[0, 3])))) * RYD_TO_EV * 1e3
    assert mae_hyb < mae_trunc, f"Expected hybrid ({mae_hyb:.2f} meV) < truncated ({mae_trunc:.2f} meV)"
    assert gap_hyb < 0.5 * gap_trunc, (
        f"Expected hybrid gap err ({gap_hyb:.2f} meV) < 0.5 * truncated ({gap_trunc:.2f} meV)"
    )

    # 3. Verify V_1q & Wc0_1q are consumed BEFORE on_pole_batch executes when tail_pole_omega_ry is set!
    iq = 1
    qG = (crys["k_frac"][iq][None, :] + crys["gvecs"]) @ crys["bvec"]
    keep_c = np.sum(qG * qG, axis=1) <= 3.5 + 1e-10
    V_d = device_put_process_local(ops["V_all"][iq : iq + 1], face_sh)
    Wc_d = device_put_process_local((ops["W0_all"] - ops["V_all"])[iq : iq + 1], face_sh)
    Z_d = device_put_process_local(ops["Z_all"][iq][keep_c].T[None], mush)
    cb_ran = [0]

    def _cb(p0, p1, R_b, Wst_b):
        assert V_d.is_deleted() and Wc_d.is_deleted()
        cb_ran[0] += 1
        R_b.delete()
        if Wst_b is not None:
            Wst_b.delete()

    project_hl_ppm_1q_tiled(
        V_1q=V_d, Wc0_1q=Wc_d, zeta_1q=Z_d,
        gvecs_q=crys["gvecs"][keep_c], q_frac=crys["k_frac"][iq], bvec=crys["bvec"],
        v_q=ops["v_all"][iq][keep_c], rho_G_box=rho_dev, cell_volume=crys["cell_volume"],
        w_nodes_ry=default_hl_pole_nodes_ry(crys["n_elec"], crys["cell_volume"], n_poles=12),
        mesh_xy=mesh, eigh_op=eigh_plan(mesh, n_mu), mu_active_mask=np.ones(n_mu, dtype=bool),
        g_tile_size=16, pole_batch_size=4, on_pole_batch=_cb,
        consume_v=True, consume_wc0=True, tail_pole_omega_ry=4.5,
    )
    assert cb_ran[0] == 3



