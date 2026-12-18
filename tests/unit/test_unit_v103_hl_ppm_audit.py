"""v1.0.3 Lane A Audit: HL-PPM 2D-sharding, hoisting, HBM ceiling, spilling, logging & one-shot guard.

Covers:
1. Exact numerical parity (< 1e-12) of the hoisted full-2D ('x','y') HL-PPM G-space
   f-sum-rule kernel against brute-force G-space NumPy reference at both P=4 (2x2) and P=1.
2. Tight-HBM pole batching (K_blk = 1, 3, 4, 6, 12, 24), host-streamed O(N_G^0) zeta
   (_HostZeta1Q), Tier-2 QHostSpill, and Tier-3 QDiskSpill (LORRAX_DISK_Q_SPILL=on) exact
   parity (< 1e-12) + peak per-batch device shape & owned-operand deletion guarantees.
3. Retaining ZetaG.L_q off GPU (_spill_hl_fit_factor_off_device) into Tier-2/Tier-3 spills
   and ZetaG.materialize_1q_zeta(..., to_host=True) exact parity with device path.
4. SharedPoleSource 1D scalar Omega (no 4D broadcast!), 2D sub-tile parity (< 1e-12),
   dead-pole filtering, progressive per-batch spill release, Tier-3 QDiskSpill cleanup,
   and 1.0*q_face_b pricing in choose_sigma_subtile_plan.
5. GATE hl_ppm_one_shot_only across TOML, INI, legacy keys, and direct run_sc_driver entry,
   while preserving one-shot g0w0 + hl_ppm and w_bse gate precedence.
6. Production logging (LoopProgress + emit_milestone), GWProductionReport timing table
   attribution of hl_ppm.build, and build_gw_memory_plan GPU HBM parity with gn_ppm.
"""
from __future__ import annotations

import logging
import math
from types import SimpleNamespace as NS
from unittest.mock import patch

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"Need >= 4 JAX devices for 2x2 mesh; got {len(devs)}")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _reference_hl_gspace_1q(
    *,
    V_mat: np.ndarray,
    Wc0_mat: np.ndarray,
    Z_mat: np.ndarray,
    gvecs: np.ndarray,
    q_frac: np.ndarray,
    bvec: np.ndarray,
    v_q: np.ndarray,
    rho_G_box: np.ndarray,
    cell_volume: float,
    w_nodes: np.ndarray,
    mu_active_mask: np.ndarray,
    invalid_mode: str = "static_limit",
    fallback_omega: float = 2.0,
    v_rcond: float = 1.0e-8,
):
    """Brute-force exact G-space f-sum-rule HL-PPM projection in plain NumPy."""
    from gw.hl_ppm import (
        HL_GPP_COS_PHI_TOL,
        HL_GPP_IEPS_TOL,
        HL_GPP_LAMBDA_TOL,
        invalid_mode_code,
    )

    evals, evecs = np.linalg.eigh(0.5 * (V_mat + V_mat.conj().T))
    vmax = float(np.max(np.abs(evals))) if evals.size else 0.0
    keep = evals > float(v_rcond) * max(vmax, 1.0e-30)
    inv_sqrt = np.where(keep, 1.0 / np.sqrt(np.where(keep, evals, 1.0)), 0.0)
    B_w = evecs * inv_sqrt[None, :]
    K_w = B_w.conj().T @ Wc0_mat @ B_w
    K_w = 0.5 * (K_w + K_w.conj().T)
    chi_mu = B_w @ K_w @ B_w.conj().T

    # Z_mat: (ng, mu_pad)
    S = Z_mat @ chi_mu @ Z_mat.conj().T
    S = 0.5 * (S + S.conj().T)
    qG = (q_frac[None, :] + gvecs) @ bvec
    qG2 = np.sum(qG * qG, axis=1)
    live = (qG2 > 1.0e-12) & (v_q > 0.0)
    live2 = live[:, None] & live[None, :]
    I_eps = np.where(live2, -v_q[:, None] * S, 0.0 + 0.0j)
    Wc0_G = np.where(live2, -I_eps * v_q[None, :], 0.0 + 0.0j)

    nx, ny, nz = rho_G_box.shape
    dG = gvecs[:, None, :] - gvecs[None, :, :]
    rho_diff = rho_G_box[dG[..., 0] % nx, dG[..., 1] % ny, dG[..., 2] % nz]
    inv_qG2 = np.where(live, 1.0 / np.where(live, qG2, 1.0), 0.0)
    Omega2 = np.where(
        live2,
        (16.0 * math.pi / cell_volume) * ((qG @ qG.T) * inv_qG2[:, None]) * rho_diff,
        0.0 + 0.0j,
    )

    safe_I = live2 & (np.abs(I_eps) > HL_GPP_IEPS_TOL)
    lam = np.where(safe_I, Omega2 / np.where(safe_I, I_eps, 1.0), 0.0 + 0.0j)
    abs_lam = np.abs(lam)
    cos_phi = np.where(
        abs_lam > HL_GPP_LAMBDA_TOL,
        lam.real / np.where(abs_lam > HL_GPP_LAMBDA_TOL, abs_lam, 1.0),
        0.0,
    )
    valid = safe_I & (abs_lam > HL_GPP_LAMBDA_TOL) & (cos_phi > HL_GPP_COS_PHI_TOL)
    wtilde2 = np.where(valid, abs_lam / np.where(valid, cos_phi, 1.0), 0.0)
    wtilde = np.sqrt(np.maximum(wtilde2, 0.0))
    invalid = safe_I & (~valid)

    code = invalid_mode_code(invalid_mode)
    if code == 2:
        dyn = valid | invalid
        w_eff = np.where(invalid, fallback_omega, wtilde)
        c_st_inv = np.zeros_like(w_eff)
    elif code == 0:
        dyn = valid
        w_eff = wtilde
        c_st_inv = np.zeros_like(w_eff)
    else:
        dyn = valid
        w_eff = wtilde
        c_st_inv = np.where(invalid, 1.0, 0.0)

    K = len(w_nodes)
    w0, w_last = w_nodes[0], w_nodes[-1]
    log_w = np.log(w_nodes)
    m_lo = dyn & (w_eff <= w0)
    m_hi = dyn & (w_eff >= w_last)
    m_mid = dyn & (w_eff > w0) & (w_eff < w_last)
    w_safe = np.where(m_mid, w_eff, w0)
    idx_mid = np.clip(np.searchsorted(log_w, np.log(np.maximum(w_safe, 1e-300)), side="right") - 1, 0, K - 2)
    wa, wb = w_nodes[idx_mid], w_nodes[idx_mid + 1]
    wm2 = w_safe * w_safe
    a_lo = (wa * wa) / (wa * wa + wm2)
    a_hi = (wb * wb) / (wb * wb + wm2)
    t_mid = np.clip((0.5 - a_lo) / np.maximum(a_hi - a_lo, 1e-30), 0.0, 1.0)
    we2 = w_eff * w_eff
    c0_lo = (2.0 * we2) / (we2 + w0 * w0)
    cl_hi = (2.0 * w_last * w_last) / (we2 + w_last * w_last)

    idx_lo = np.where(m_mid, idx_mid, np.where(m_hi, K - 2, 0))
    wt_lo = np.where(m_mid, 1.0 - t_mid, np.where(m_lo, c0_lo, 0.0))
    wt_hi = np.where(m_mid, t_mid, np.where(m_hi, cl_hi, 0.0))
    c_st = c_st_inv + np.where(m_hi, 1.0 - cl_hi, 0.0)

    m2 = mu_active_mask[:, None] & mu_active_mask[None, :]
    Wst = Z_mat.conj().T @ (Wc0_G * c_st) @ Z_mat
    Wst = np.where(m2, 0.5 * (Wst + Wst.conj().T), 0.0)

    R_ref = np.zeros((K, V_mat.shape[0], V_mat.shape[1]), dtype=np.complex128)
    pw_ref = np.zeros(K, dtype=np.float64)
    for p in range(K):
        c_p = np.where(idx_lo == p, wt_lo, 0.0) + np.where((idx_lo + 1) == p, wt_hi, 0.0)
        M_p = (-0.5 * w_nodes[p]) * (Wc0_G * c_p)
        rp = Z_mat.conj().T @ M_p @ Z_mat
        R_ref[p] = np.where(m2, 0.5 * (rp + rp.conj().T), 0.0)
        pw_ref[p] = float(np.sum(np.abs(M_p)))
    stats = np.array([np.sum(safe_I), np.sum(valid), np.sum(invalid)], dtype=np.int64)
    return R_ref, Wst, pw_ref, stats


def _synthetic_1q_problem(*, seed: int = 103, ng: int = 37, mu_pad: int = 24, n_act_mu: int = 20):
    rng = np.random.default_rng(seed)
    bvec = np.diag([0.75, 0.85, 0.95])
    cell_vol = (2.0 * math.pi) ** 3 / float(abs(np.linalg.det(bvec)))
    # Non-trivial G sphere including G=0 at index 0.
    grid_pts = [
        (gx, gy, gz)
        for gx in range(-2, 3)
        for gy in range(-2, 3)
        for gz in range(-2, 3)
    ]
    grid_pts.sort(key=lambda t: (t[0] ** 2 + t[1] ** 2 + t[2] ** 2, t))
    gvecs = np.asarray(grid_pts[:ng], dtype=np.int32)
    q_frac = np.array([0.125, -0.25, 0.0], dtype=np.float64)
    qG = (q_frac[None, :] + gvecs) @ bvec
    qG2 = np.sum(qG * qG, axis=1)
    # Non-uniform v(q+G) including a tiny head/mc tweak to verify asymmetry handling.
    v_q = np.where(qG2 > 1e-12, 8.0 * math.pi / (cell_vol * np.maximum(qG2, 1e-12)), 0.0)
    v_q[0] = 0.0  # force dead/zero slot at G=0

    # Real non-centrosymmetric valence density -> complex rho_G_box with Hermitian symmetry.
    fft_grid = (10, 10, 10)
    rho_r = 0.25 + 0.08 * rng.random(fft_grid)
    rho_r *= 8.0 / (float(np.mean(rho_r)) * cell_vol)
    rho_G_box = np.fft.fftn(rho_r) * (cell_vol / float(np.prod(fft_grid)))

    mu_mask = np.zeros(mu_pad, dtype=bool)
    mu_mask[:n_act_mu] = True
    Z_raw = (rng.standard_normal((ng, mu_pad)) + 1j * rng.standard_normal((ng, mu_pad))) * 0.2
    Z_raw[:, ~mu_mask] = 0.0
    # Positive definite V_1q = Z^H diag(v) Z + small active ridge.
    V_mat = Z_raw.conj().T @ (v_q[:, None] * Z_raw)
    V_mat += np.diag(np.where(mu_mask, 0.05, 0.0))
    V_mat = 0.5 * (V_mat + V_mat.conj().T)

    # Negative-semidefinite static polarizability chi -> Wc0 = V chi V.
    A = (rng.standard_normal((n_act_mu, 6)) + 1j * rng.standard_normal((n_act_mu, 6))) * 0.15
    chi_act = -(A @ A.conj().T)
    chi_full = np.zeros((mu_pad, mu_pad), dtype=np.complex128)
    chi_full[:n_act_mu, :n_act_mu] = chi_act
    Wc0_mat = V_mat @ chi_full @ V_mat
    Wc0_mat = 0.5 * (Wc0_mat + Wc0_mat.conj().T)
    return dict(
        V_mat=V_mat, Wc0_mat=Wc0_mat, Z_mat=Z_raw, gvecs=gvecs, q_frac=q_frac,
        bvec=bvec, v_q=v_q, rho_G_box=rho_G_box, cell_volume=cell_vol,
        mu_active_mask=mu_mask, mu_pad=mu_pad, ng=ng,
    )


def test_v103_hl_ppm_hoisted_2d_kernel_exact_parity_and_p4_vs_p1():
    """Hoisted full-2D ('x','y') HL-PPM kernel matches exact brute-force G-space ref (< 1e-12)
    at both P=4 (2x2) and P=1 (1x1) with multi-tile G blocking and partial tail padding."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw.epsmat_export import eigh_plan
    from gw.hl_ppm import default_hl_pole_nodes_ry, project_hl_ppm_1q_tiled

    prob = _synthetic_1q_problem(seed=103, ng=37, mu_pad=24, n_act_mu=20)
    w_nodes = default_hl_pole_nodes_ry(8.0, prob["cell_volume"], n_poles=12)
    R_ref, Wst_ref, pw_ref, st_ref = _reference_hl_gspace_1q(
        V_mat=prob["V_mat"], Wc0_mat=prob["Wc0_mat"], Z_mat=prob["Z_mat"],
        gvecs=prob["gvecs"], q_frac=prob["q_frac"], bvec=prob["bvec"],
        v_q=prob["v_q"], rho_G_box=prob["rho_G_box"], cell_volume=prob["cell_volume"],
        w_nodes=w_nodes, mu_active_mask=prob["mu_active_mask"],
    )

    results = {}
    for tag, mesh in (("p4", _mesh_2x2()), ("p1", _mesh_1x1())):
        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        mush = NamedSharding(mesh, P(None, ("x", "y"), None))
        rep = NamedSharding(mesh, P())
        R_q, Wst_q, pw_q, st_q = project_hl_ppm_1q_tiled(
            V_1q=device_put_process_local(prob["V_mat"][None], face_sh),
            Wc0_1q=device_put_process_local(prob["Wc0_mat"][None], face_sh),
            zeta_1q=device_put_process_local(prob["Z_mat"].T[None], mush),
            gvecs_q=prob["gvecs"],
            q_frac=prob["q_frac"],
            bvec=prob["bvec"],
            v_q=prob["v_q"],
            rho_G_box=device_put_process_local(prob["rho_G_box"], rep),
            cell_volume=prob["cell_volume"],
            w_nodes_ry=w_nodes,
            mesh_xy=mesh,
            eigh_op=eigh_plan(mesh, prob["mu_pad"]),
            mu_active_mask=prob["mu_active_mask"],
            g_tile_size=11,  # 4 tiles (37 -> 44 padded)
        )
        R_np = np.asarray(gather_to_host(R_q))
        Wst_np = np.asarray(gather_to_host(Wst_q))
        assert np.max(np.abs(R_np - R_ref)) < 1.0e-12, f"{tag} R diff={np.max(np.abs(R_np - R_ref))}"
        assert np.max(np.abs(Wst_np - Wst_ref)) < 1.0e-12, f"{tag} Wst diff={np.max(np.abs(Wst_np - Wst_ref))}"
        assert np.max(np.abs(pw_q - pw_ref)) < 1.0e-12
        assert np.array_equal(st_q, st_ref)
        results[tag] = (R_np, Wst_np)

    assert np.max(np.abs(results["p4"][0] - results["p1"][0])) < 1.0e-13
    assert np.max(np.abs(results["p4"][1] - results["p1"][1])) < 1.0e-13


def test_v103_hl_ppm_pole_batching_host_zeta_and_tier2_tier3_spill_parity(monkeypatch, tmp_path):
    """Verify tight-HBM pole batching (K_blk=1..24), _HostZeta1Q O(N_G^0), Tier-2 QHostSpill,
    and Tier-3 QDiskSpill (LORRAX_DISK_Q_SPILL=on) match resident build to < 1e-12."""
    from common.collectives import (
        device_put_process_local,
        gather_to_host,
        is_disk_spill,
        is_host_spill,
        release_host_spill,
        slice_host_spill,
    )
    from gw.epsmat_export import eigh_plan
    from gw.gw_config import ComputeMode
    from gw.hl_ppm import (
        build_hl_ppm_poles,
        choose_hl_pole_batch_size,
        default_hl_pole_nodes_ry,
        project_hl_ppm_1q_tiled,
        _should_stream_zeta_from_host,
    )
    from symmetry_maps.unfold_load import QirrOperator

    mesh = _mesh_2x2()

    # 1. HBM ceiling sizer: on a 1-node max-band system where M = 10 GB/GPU, room = 50 GB/GPU,
    #    gn_ppm fits (~40 GB), old hl_ppm (24*M = 240 GB) OOMed -> new K_blk == 1 (<= 4*M)!
    mu_10gb = int(math.isqrt(int((10e9 * 4) // 16)))  # ~50,000 -> M = 10 GB/GPU at P=4
    assert choose_hl_pole_batch_size(24, mu_10gb, mesh, room_bytes=50e9) == 1
    k_med = choose_hl_pole_batch_size(24, 22360, mesh, room_bytes=50e9)  # M = 2 GB/GPU -> avail=23.8 GB
    assert 1 <= k_med <= 12 and (24 % k_med == 0)
    assert choose_hl_pole_batch_size(24, 4000, mesh, room_bytes=50e9) == 24
    # Host zeta trigger keeps GPU HBM O(N_G^0) on giant G spheres.
    assert _should_stream_zeta_from_host(100_000, 60_000, mesh, room_bytes=40e9) is True
    assert _should_stream_zeta_from_host(1000, 2000, mesh, room_bytes=40e9) is False

    # 2. Direct project_hl_ppm_1q_tiled pole-batch streaming + consume_v/consume_wc0 checks.
    prob = _synthetic_1q_problem(seed=207, ng=35, mu_pad=24, n_act_mu=20)
    w_nodes = default_hl_pole_nodes_ry(8.0, prob["cell_volume"], n_poles=12)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())
    eigh_op = eigh_plan(mesh, prob["mu_pad"])

    R_ref, Wst_ref, pw_ref, st_ref = project_hl_ppm_1q_tiled(
        V_1q=device_put_process_local(prob["V_mat"][None], face_sh),
        Wc0_1q=device_put_process_local(prob["Wc0_mat"][None], face_sh),
        zeta_1q=device_put_process_local(prob["Z_mat"].T[None], mush),
        gvecs_q=prob["gvecs"], q_frac=prob["q_frac"], bvec=prob["bvec"],
        v_q=prob["v_q"], rho_G_box=device_put_process_local(prob["rho_G_box"], rep),
        cell_volume=prob["cell_volume"], w_nodes_ry=w_nodes, mesh_xy=mesh,
        eigh_op=eigh_op, mu_active_mask=prob["mu_active_mask"], g_tile_size=12,
    )
    R_ref_np = np.asarray(gather_to_host(R_ref))
    Wst_ref_np = np.asarray(gather_to_host(Wst_ref))

    for k_blk in (1, 3, 4, 6):
        V_d = device_put_process_local(prob["V_mat"][None], face_sh)
        Wc_d = device_put_process_local(prob["Wc0_mat"][None], face_sh)
        Z_d = device_put_process_local(prob["Z_mat"].T[None], mush)
        batch_shapes: list[tuple[int, int, int]] = []
        R_got = np.zeros_like(R_ref_np)
        Wst_got = None

        def _cb(p0, p1, R_b, Wst_b):
            nonlocal Wst_got
            # V_1q and Wc0_1q MUST already be freed before R_acc batches finish!
            assert V_d.is_deleted() and Wc_d.is_deleted()
            batch_shapes.append(tuple(int(s) for s in R_b.shape))
            R_got[p0:p1] = np.asarray(gather_to_host(R_b))
            R_b.delete()
            if Wst_b is not None:
                Wst_got = np.asarray(gather_to_host(Wst_b))
                Wst_b.delete()

        ret_r, ret_w, pw_b, st_b = project_hl_ppm_1q_tiled(
            V_1q=V_d, Wc0_1q=Wc_d, zeta_1q=Z_d,
            gvecs_q=prob["gvecs"], q_frac=prob["q_frac"], bvec=prob["bvec"],
            v_q=prob["v_q"], rho_G_box=device_put_process_local(prob["rho_G_box"], rep),
            cell_volume=prob["cell_volume"], w_nodes_ry=w_nodes, mesh_xy=mesh,
            eigh_op=eigh_op, mu_active_mask=prob["mu_active_mask"],
            g_tile_size=12, pole_batch_size=k_blk, on_pole_batch=_cb,
            consume_v=True, consume_wc0=True,
        )
        assert ret_r is None and ret_w is None
        assert all(sh[0] == k_blk for sh in batch_shapes)
        assert len(batch_shapes) == 12 // k_blk
        assert np.max(np.abs(R_got - R_ref_np)) < 1.0e-12
        assert np.max(np.abs(Wst_got - Wst_ref_np)) < 1.0e-12
        assert np.max(np.abs(pw_b - pw_ref)) < 1.0e-12
        assert np.array_equal(st_b, st_ref)

    # 3. Full build_hl_ppm_poles across resident vs Tier-2 QHostSpill + _HostZeta1Q
    #    vs Tier-3 QDiskSpill + _HostZeta1Q + pole_batch=3!
    from tests.unit.test_unit_hl_ppm_fsum import _build_epm_crystal, _build_isdf_crystal_operators

    crys = _build_epm_crystal("Si", kgrid=(2, 2, 2), ecutwfc_ry=5.0, n_bands=8)
    nk, ng = crys["nk"], crys["ng"]
    n_mu = ((ng + 8 + 3) // 4) * 4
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
    wfn = NS(
        avec=crys["avec"], bvec=crys["bvec"], blat=1.0,
        cell_volume=crys["cell_volume"], num_electrons=crys["n_elec"], ecutwfc_ry=5.0,
    )
    meta = NS(
        kgrid=crys["kgrid"], nk_tot=nk, n_rmu=n_mu,
        cell_volume=crys["cell_volume"], sys_dim=3, fft_grid=crys["fft_grid"],
        mu_active_mask=np.ones(n_mu, dtype=bool), mu_basis=None, tmp_dir=str(tmp_path),
    )
    cfg = NS(
        sys_dim=3, compute_mode=ComputeMode.HL_PPM,
        ppm=NS(invalid_mode="static_limit", fallback_omega=2.0),
        head=NS(bare_coulomb_cutoff=5.0, screened_coulomb_cutoff=None, mc_average_vcoul_body=False),
    )
    rho_dev = device_put_process_local(crys["rho_G_box"], rep)
    zsrc = _FakeZeta()

    ppm_res = build_hl_ppm_poles(
        V_q=V_op, W_static_q=W0_op, zeta_source=zsrc,
        wfn=wfn, sym=sym, meta=meta, config=cfg, mesh_xy=mesh,
        rho_G_box=rho_dev, n_poles=12, g_tile_size=12, print_fn=lambda *a, **k: None,
    )
    R_res_np = np.asarray(gather_to_host(ppm_res.shared_B_poles))
    Wst_res_np = np.asarray(gather_to_host(ppm_res.shared_W_static_q))
    assert not ppm_res.host_staged

    # Tier-2 QHostSpill + _HostZeta1Q + pole_batch=4
    ppm_t2 = build_hl_ppm_poles(
        V_q=V_op, W_static_q=W0_op, zeta_source=zsrc,
        wfn=wfn, sym=sym, meta=meta, config=cfg, mesh_xy=mesh,
        rho_G_box=rho_dev, n_poles=12, g_tile_size=12,
        max_pole_batch=4, force_stage_poles=True, force_host_zeta=True,
        print_fn=lambda *a, **k: None,
    )
    try:
        assert ppm_t2.host_staged is True
        assert is_host_spill(ppm_t2.shared_B_poles[0]) and not is_disk_spill(ppm_t2.shared_B_poles[0])
        R_t2 = np.stack([np.asarray(gather_to_host(slice_host_spill(sp, 0, nk))) for sp in ppm_t2.shared_B_poles], axis=0)
        Wst_t2 = np.asarray(gather_to_host(slice_host_spill(ppm_t2.shared_W_static_q, 0, nk)))
        assert np.max(np.abs(R_t2 - R_res_np)) < 1.0e-12
        assert np.max(np.abs(Wst_t2 - Wst_res_np)) < 1.0e-12
    finally:
        for sp in ppm_t2.shared_B_poles:
            release_host_spill(sp)
        release_host_spill(ppm_t2.shared_W_static_q)

    # Tier-3 QDiskSpill (LORRAX_DISK_Q_SPILL=on) + _HostZeta1Q + pole_batch=3
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "on")
    ppm_t3 = build_hl_ppm_poles(
        V_q=V_op, W_static_q=W0_op, zeta_source=zsrc,
        wfn=wfn, sym=sym, meta=meta, config=cfg, mesh_xy=mesh,
        rho_G_box=rho_dev, n_poles=12, g_tile_size=12,
        max_pole_batch=3, force_host_zeta=True,
        print_fn=lambda *a, **k: None,
    )
    try:
        assert ppm_t3.host_staged is True
        assert is_disk_spill(ppm_t3.shared_B_poles[0])
        assert is_disk_spill(ppm_t3.shared_W_static_q)
        R_t3 = np.stack([np.asarray(gather_to_host(slice_host_spill(sp, 0, nk))) for sp in ppm_t3.shared_B_poles], axis=0)
        Wst_t3 = np.asarray(gather_to_host(slice_host_spill(ppm_t3.shared_W_static_q, 0, nk)))
        assert np.max(np.abs(R_t3 - R_res_np)) < 1.0e-12
        assert np.max(np.abs(Wst_t3 - Wst_res_np)) < 1.0e-12
    finally:
        for sp in ppm_t3.shared_B_poles:
            release_host_spill(sp)
        release_host_spill(ppm_t3.shared_W_static_q)


def test_v103_hl_ppm_spill_retained_lq_and_materialize_to_host(monkeypatch, tmp_path):
    """Verify _spill_hl_fit_factor_off_device migrates ZetaG.L_q off device to Tier-2/Tier-3
    spills, and ZetaG.materialize_1q_zeta(to_host=True) matches to_host=False bit-for-bit."""
    from common.collectives import (
        device_put_process_local,
        gather_to_host,
        is_disk_spill,
        is_host_spill,
        release_host_spill,
        slice_host_spill,
    )
    from gw.gw_init_vcoul import _spill_hl_fit_factor_off_device
    from isdf.zeta_mubatch import ZetaG

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rng = np.random.default_rng(77)

    # 1. _spill_hl_fit_factor_off_device (Tier 2 and Tier 3)
    nq, mu_pad = 3, 16
    lq_np = rng.standard_normal((nq, mu_pad, mu_pad)) + 1j * rng.standard_normal((nq, mu_pad, mu_pad))
    for disk_flag in (False, True):
        monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "on" if disk_flag else "off")
        lq_dev = device_put_process_local(lq_np, face_sh)
        fake_z = NS(contract_v=lambda *a, **k: None, L_q=lq_dev)
        moved = _spill_hl_fit_factor_off_device(
            fake_z, mesh, meta=NS(tmp_dir=str(tmp_path)), force=True, check_room=False,
        )
        assert moved is True
        assert lq_dev.is_deleted()
        assert is_host_spill(fake_z.L_q)
        assert is_disk_spill(fake_z.L_q) is disk_flag
        restored = np.asarray(gather_to_host(slice_host_spill(fake_z.L_q, 0, nq)))
        assert np.max(np.abs(restored - lq_np)) == 0.0
        release_host_spill(fake_z.L_q)

    # 2. Multi-tile ZetaG.materialize_1q_zeta(to_host=False vs to_host=True) exact parity.
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "off")
    ngk_q = 25
    Z_tiles_np = rng.standard_normal((1, mu_pad, 30)) + 1j * rng.standard_normal((1, mu_pad, 30))

    class _FakeStore:
        Q = 1
        g_tile = 10
        n_tiles = 3
        mu_pad = 16
        def read_tile(self, t, q_idx=0):
            return device_put_process_local(Z_tiles_np[:, :, t * 10 : (t + 1) * 10], mush)
        def close(self):
            pass

    # Identity B factor (rank_truncate) so materialize_1q_zeta exercises full solve+fill loop.
    B_np = np.broadcast_to(np.eye(mu_pad, dtype=np.complex128)[None], (1, mu_pad, mu_pad)).copy()
    z_obj = ZetaG(
        _FakeStore(),
        mesh=mesh,
        L_q=device_put_process_local(B_np, face_sh),
        lu_piv=None,
        solver_kind="rank_truncate",
        batched_route="face",
        n_rmu_solve=mu_pad,
        n_rmu=mu_pad,
        mu_basis=None,
        ngk_per_q=np.array([ngk_q], dtype=np.int32),
        gvec_components=np.zeros((1, 3, ngk_q), dtype=np.int32),
        path=str(tmp_path / "dummy.h5"),
    )
    z_dev = z_obj.materialize_1q_zeta(0, to_host=False)
    z_host_shards = z_obj.materialize_1q_zeta(0, to_host=True)
    # Reassemble host shards onto mush to compare bit-for-bit against z_dev.
    dev_bufs = [
        jax.device_put(z_host_shards[d][None, :, :], d)
        for d in mush.addressable_devices
    ]
    z_from_host = jax.make_array_from_single_device_arrays((1, mu_pad, ngk_q), mush, dev_bufs)
    assert np.max(np.abs(np.asarray(gather_to_host(z_dev)) - np.asarray(gather_to_host(z_from_host)))) == 0.0
    z_dev.delete()
    z_from_host.delete()
    z_obj.close()


def test_v103_shared_pole_source_scalar_omega_subtile_and_progressive_release(monkeypatch, tmp_path):
    """SharedPoleSource returns 1D scalar Omega (never 4D), filters dead poles, supports
    2D sub-tile + Tier-2/Tier-3 progressive release with exact (< 1e-12) Sigma_c parity,
    and prices 1.0*q_face_b in choose_sigma_subtile_plan."""
    from common.collectives import (
        allocate_q_host_spill,
        device_put_process_local,
        gather_to_host,
        is_disk_spill,
        write_q_host_slice,
    )
    from common.centroid_basis import PackedCentroidBasis
    from common.units import RYD_TO_EV
    from common.q_sweep import allocate_q_spill_output
    from ffi import fft as F
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.mpa.sigma import compute_sigma_c_mpa_omega_grid
    from gw.mpa.sigma_pole_source import SharedPoleSource
    from gw.ppm_sigma import PPMBuildResult, compute_sigma_c_ppm_omega_grid
    from gw.ppm_tau_kernel import choose_sigma_subtile_plan
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import SymMaps

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    rep = NamedSharding(mesh, P())

    # 1. Verify SharedPoleSource returns 1D scalar Omega across read / read_row_slab / read_subtile_2d.
    nq, mu_pad = 2, 16
    w_nodes = np.array([0.4, 1.2, 3.0, 8.0], dtype=np.float64)
    rng = np.random.default_rng(314)
    R_np = rng.standard_normal((4, nq, mu_pad, mu_pad)) + 1j * rng.standard_normal((4, nq, mu_pad, mu_pad))
    R_np = 0.5 * (R_np + np.conj(np.swapaxes(R_np, -1, -2)))
    R_spills = []
    for p in range(4):
        sp = allocate_q_host_spill((nq, mu_pad, mu_pad), np.complex128, face_sh)
        write_q_host_slice(sp, 0, device_put_process_local(R_np[p], face_sh), delete=True)
        R_spills.append(sp)

    src_h = SharedPoleSource(
        w_nodes, R_spills, n_mu_logical=mu_pad, mesh_xy=mesh,
        provenance={"screening_diagrams": "w_rpa"}, already_packed=True,
    )
    assert src_h.omega_is_scalar is True
    om1, b1, _ = src_h.read(slice(1, 3), return_sharded=True, to_unit="Ry")
    assert om1.ndim == 1 and om1.shape == (2,)
    assert np.allclose(np.asarray(jax.device_get(om1)), w_nodes[1:3])
    assert b1.shape == (2, nq, mu_pad, mu_pad)
    om2, b2, _ = src_h.read_row_slab(0, 4, pole_slice=slice(0, 2))
    assert om2.ndim == 1 and om2.shape == (2,)
    om3, b3, _ = src_h.read_subtile_2d(0, 4, 0, 4, pole_slice=slice(0, 3))
    assert om3.ndim == 1 and om3.shape == (3,)
    src_h.release_pole_range(0, 2)
    assert src_h.B[0] is None and src_h.B[1] is None and src_h.B[2] is not None
    src_h.release()

    # 2. Full Sigma_c parity across resident (dead-pole filtered) vs Tier-3 QDiskSpill
    #    vs 2D sub-tiled (_force_subtile_2d=(2, 2)) on both resident & host-staged sources.
    kgrid = (3, 1, 1)
    fft_grid = (4, 4, 4)
    nk, nb, n_occ, n_mu = 3, 4, 2, 16
    cidx = np.stack(np.unravel_index(np.arange(n_mu), fft_grid), 1).astype(np.int32)
    kfull = np.stack(np.unravel_index(np.arange(nk), kgrid), 1) / np.asarray(kgrid, dtype=np.float64)
    wfn_stub = NS(
        kgrid=kgrid, fft_grid=fft_grid, nk=nk, kpoints=kfull,
        sym_matrices=np.eye(3, dtype=np.int32)[None, :, :],
        sym_translations=np.zeros((1, 3), dtype=np.float64),
        trs_holds=True, nbands=nb, nspinor=1, celvol=125.0,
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
    psi_k = (rng.standard_normal((nk, nb, n_mu)) + 1j * rng.standard_normal((nk, nb, n_mu))) * 0.25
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

    meta = NS(
        kgrid=kgrid, nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2], nk_tot=nk,
        nb_sigma=nb, b_id_4_sigma_user=nb, nelec=n_occ,
        nspin=1, nspinor=1, nspinor_wfnfile=1,
        mu_basis=basis, mu_active_mask=np.ones(n_mu, dtype=bool),
        n_rmu=n_mu, cell_volume=125.0, bvec=np.eye(3, dtype=np.float64),
        fft_grid=fft_grid, tmp_dir=str(tmp_path),
    )
    eta_ev = 0.05 * RYD_TO_EV
    eta_ry = eta_ev / RYD_TO_EV
    sigma_cfg = NS(
        regularization_ev=eta_ev, quadrature_eps=1.0e-7, window_edge_factor=1.0,
        omega_step_ev=0.1,
    )
    ppm_cfg = NS(invalid_mode="static_limit", fallback_omega=2.0)
    mpa_cfg = NS(pole_batch_size=2)
    omega_grid = np.array([-0.4, 0.05, 0.5], dtype=np.float64)

    # 6 poles, with poles 1 and 4 DEAD (zero residues) to test dead-pole filtering!
    w6 = np.array([0.3, 0.7, 1.4, 2.5, 5.0, 9.0], dtype=np.float64)
    pole_live = np.array([True, False, True, True, False, True], dtype=bool)
    B6_np = np.zeros((6, nk, n_mu, n_mu), dtype=np.complex128)
    for p in np.flatnonzero(pole_live):
        raw = rng.standard_normal((nk, n_mu, n_mu)) + 1j * rng.standard_normal((nk, n_mu, n_mu))
        B6_np[p] = 0.01 * 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    raw_w = rng.standard_normal((nk, n_mu, n_mu)) + 1j * rng.standard_normal((nk, n_mu, n_mu))
    Wst_np = 0.01 * 0.5 * (raw_w + np.conj(np.swapaxes(raw_w, -1, -2)))

    with F.xla_reference():
        ppm_res = PPMBuildResult(
            omega_p=1.2, Wc0_q=None, B_q=None, Omega_q=None, valid_mask_q=None,
            unfulfilled_fraction=0.0, n_nodes_static=4, q_wedge=None,
            fallback_omega=2.0, host_staged=False,
            shared_omega_ry=w6,
            shared_B_poles=device_put_process_local(B6_np, sh_4d),
            shared_W_static_q=device_put_process_local(Wst_np, face_sh),
            shared_pole_live=pole_live,
            fit_protocol="hl_gspace_fsum_shared_poles",
        )
        sig_res = compute_sigma_c_ppm_omega_grid(
            wfns, ppm_res, meta, mesh, omega_grid_ry=omega_grid,
            sigma_cfg=sigma_cfg, ppm_cfg=ppm_cfg, mpa_cfg=mpa_cfg,
            ansatz=ComputeMode.HL_PPM, screening_diagrams=ScreeningDiagrams.W_RPA,
            consume_ppm=False, print_fn=lambda *a, **k: None,
        )
        sig_res_np = np.asarray(gather_to_host(sig_res.sigma_c_kij.point(0)))

        # Tier-3 QDiskSpill with consume_ppm=True (exercises dead-pole drop + progressive release!)
        monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "on")
        disk_B = []
        for p in range(6):
            sp = allocate_q_spill_output(
                (nk, n_mu, n_mu), np.complex128, face_sh,
                force_disk=True, source_hint=(str(tmp_path),), tag=f"v103_test_b_{p}",
            )
            write_q_host_slice(sp, 0, device_put_process_local(B6_np[p], face_sh), delete=True)
            sp.flush(agree=True)
            assert is_disk_spill(sp)
            disk_B.append(sp)
        disk_W = allocate_q_spill_output(
            (nk, n_mu, n_mu), np.complex128, face_sh,
            force_disk=True, source_hint=(str(tmp_path),), tag="v103_test_wst",
        )
        write_q_host_slice(disk_W, 0, device_put_process_local(Wst_np, face_sh), delete=True)
        disk_W.flush(agree=True)

        ppm_disk = PPMBuildResult(
            omega_p=1.2, Wc0_q=None, B_q=None, Omega_q=None, valid_mask_q=None,
            unfulfilled_fraction=0.0, n_nodes_static=4, q_wedge=None,
            fallback_omega=2.0, host_staged=True,
            shared_omega_ry=w6,
            shared_B_poles=disk_B,
            shared_W_static_q=disk_W,
            shared_pole_live=pole_live,
            fit_protocol="hl_gspace_fsum_shared_poles",
        )
        sig_disk = compute_sigma_c_ppm_omega_grid(
            wfns, ppm_disk, meta, mesh, omega_grid_ry=omega_grid,
            sigma_cfg=sigma_cfg, ppm_cfg=ppm_cfg, mpa_cfg=mpa_cfg,
            ansatz=ComputeMode.HL_PPM, screening_diagrams=ScreeningDiagrams.W_RPA,
            consume_ppm=True, print_fn=lambda *a, **k: None,
        )
        sig_disk_np = np.asarray(gather_to_host(sig_disk.sigma_c_kij.point(0)))
        assert np.max(np.abs(sig_disk_np - sig_res_np)) < 1.0e-12

        # Verify 2D sub-tiled execution (_force_subtile_2d=(2, 2)) on BOTH resident AND host-staged
        # SharedPoleSource with 1D scalar Omega matches full-face dynamic Sigma_c to < 1e-12!
        monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "off")
        efermi_ry = 0.05
        src_res = SharedPoleSource(
            w6, device_put_process_local(B6_np, sh_4d), n_mu_logical=n_mu, mesh_xy=mesh,
            provenance={"screening_diagrams": "w_rpa"}, pole_live=pole_live, already_packed=True,
        )
        dyn_full = compute_sigma_c_mpa_omega_grid(
            wfns, src_res, meta, mesh,
            omega_grid_ry=omega_grid, efermi_ry=efermi_ry,
            regularization_width_ry=eta_ry,
            quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.1,
            pole_batch_size=6, print_fn=lambda *a, **k: None,
        )
        dyn_sub_res = compute_sigma_c_mpa_omega_grid(
            wfns, src_res, meta, mesh,
            omega_grid_ry=omega_grid, efermi_ry=efermi_ry,
            regularization_width_ry=eta_ry,
            quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.1,
            pole_batch_size=3, _force_subtile_2d=(2, 2), print_fn=lambda *a, **k: None,
        )
        host_B = []
        for p in range(6):
            sp = allocate_q_host_spill((nk, n_mu, n_mu), np.complex128, face_sh)
            write_q_host_slice(sp, 0, device_put_process_local(B6_np[p], face_sh), delete=True)
            host_B.append(sp)
        src_host = SharedPoleSource(
            w6, host_B, n_mu_logical=n_mu, mesh_xy=mesh,
            provenance={"screening_diagrams": "w_rpa"}, pole_live=pole_live, already_packed=True,
        )
        dyn_sub_host = compute_sigma_c_mpa_omega_grid(
            wfns, src_host, meta, mesh,
            omega_grid_ry=omega_grid, efermi_ry=efermi_ry,
            regularization_width_ry=eta_ry,
            quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.1,
            pole_batch_size=2, consume_source=True, odd_reference=False,
            _force_subtile_2d=(2, 2), print_fn=lambda *a, **k: None,
        )
        assert src_host.B is None
        df_np = np.asarray(gather_to_host(dyn_full.sigma_c_kij.point(0) if hasattr(dyn_full.sigma_c_kij, "point") else dyn_full.sigma_c_kij))
        sub_r_np = np.asarray(gather_to_host(dyn_sub_res.sigma_c_kij.point(0) if hasattr(dyn_sub_res.sigma_c_kij, "point") else dyn_sub_res.sigma_c_kij))
        sub_h_np = np.asarray(gather_to_host(dyn_sub_host.sigma_c_kij.point(0) if hasattr(dyn_sub_host.sigma_c_kij, "point") else dyn_sub_host.sigma_c_kij))
        assert np.max(np.abs(sub_r_np - df_np)) < 1.0e-12
        assert np.max(np.abs(sub_h_np - df_np)) < 1.0e-12
        src_res.release()
    assert choose_sigma_subtile_plan(
        mesh_xy=mesh, kgrid=kgrid, face_shape=(nk, 1, n_mu, nb),
        n_q_pole=nk, n_p_batch=4, omega_is_scalar=True,
    ) is None


def test_v103_hl_ppm_one_shot_only_gate(tmp_path):
    """GATE hl_ppm_one_shot_only refuses QSGW/self-consistent + hl_ppm across TOML, INI,
    legacy keys, and direct run_sc_driver entry, while admitting g0w0 + hl_ppm."""
    from gw.gw_config import ComputeMode, LorraxConfig, QPSolver
    from gw.sc_iteration import run_sc_driver

    noop = lambda *a, **k: None
    wfn_stub = tmp_path / "WFN.h5"
    wfn_stub.write_bytes(b"")
    c_stub = tmp_path / "centroids.dat"
    c_stub.write_text("0 0 0\n")

    # 1. TOML: calculation = "qsgw" + frequency_dependence = "hl_ppm" -> REFUSED!
    toml_bad = tmp_path / "qsgw_hl.in"
    toml_bad.write_text(
        f'[system]\ncoulomb_truncation = "none"\nwfn_file = "{wfn_stub}"\n\n'
        f'[gw]\ninterp_points_file = "{c_stub}"\nnval = 2\nncond = 2\n'
        f'calculation = "qsgw"\nfrequency_dependence = "hl_ppm"\n'
    )
    with pytest.raises(ValueError, match="GATE hl_ppm_one_shot_only") as ei:
        LorraxConfig.from_input_file(str(toml_bad), print_fn=noop)
    msg = str(ei.value)
    assert "calculation = qsgw, frequency_dependence = hl_ppm" in msg
    assert "calculation = g0w0" in msg
    assert "f-sum rule" in msg

    # 2. INI: qp_solver = self_consistent + compute_mode = hl_ppm -> REFUSED!
    ini_bad = tmp_path / "ini_sc_hl.in"
    ini_bad.write_text(
        f"[cohsex]\nwfn_file = {wfn_stub}\nsys_dim = 3\n"
        "compute_mode = hl_ppm\nqp_solver = self_consistent\n"
    )
    with pytest.raises(ValueError, match="GATE hl_ppm_one_shot_only"):
        LorraxConfig.from_input_file(str(ini_bad), print_fn=noop)

    # 3. Direct refuse_unsupported_hl_ppm with legacy self_consistent=True + w_bse precedence check.
    from gw.gw_config import refuse_unsupported_hl_ppm
    with pytest.raises(ValueError, match="GATE hl_ppm_one_shot_only"):
        refuse_unsupported_hl_ppm(NS(compute_mode="hl_ppm", self_consistent=True))
    wbse_hl = tmp_path / "wbse_sc_hl.in"
    wbse_hl.write_text(
        f"[cohsex]\nwfn_file = {wfn_stub}\nsys_dim = 3\n"
        "compute_mode = hl_ppm\nqp_solver = self_consistent\n"
        "screening_diagrams = w_bse\n"
    )
    with pytest.raises(ValueError, match="GATE w_bse_hl_ppm_broadening_unimplemented"):
        LorraxConfig.from_input_file(str(wbse_hl), print_fn=noop)

    # 4. TOML one-shot: calculation = "g0w0" + frequency_dependence = "hl_ppm" -> ADMITTED!
    toml_ok = tmp_path / "g0w0_hl.in"
    toml_ok.write_text(
        f'[system]\ncoulomb_truncation = "none"\nwfn_file = "{wfn_stub}"\n\n'
        f'[gw]\ninterp_points_file = "{c_stub}"\nnval = 2\nncond = 2\n'
        f'calculation = "g0w0"\nfrequency_dependence = "hl_ppm"\n'
    )
    cfg_ok = LorraxConfig.from_input_file(str(toml_ok), print_fn=noop)
    assert cfg_ok.compute_mode is ComputeMode.HL_PPM
    assert cfg_ok.qp_solver is QPSolver.ONE_SHOT_DFT

    # 5. Defense-in-depth at run_sc_driver entry.
    with pytest.raises(ValueError, match="GATE hl_ppm_one_shot_only"):
        run_sc_driver(
            None, None, None,
            quad=None, e_ref=0.0, static_head_terms=None, head_resolver=None,
            config=NS(compute_mode=ComputeMode.HL_PPM, qp_solver=QPSolver.SELF_CONSISTENT),
            meta=None, mesh_xy=None, sym=None, wfn=None, centroid_indices=None,
            band_slices=NS(sigma_range=(0, 4)), input_dir="", tensors_filename="",
            enk_dft=None, material_class="insulator",
        )


def test_v103_hl_ppm_logging_progress_milestone_timing_and_memory_plan(tmp_path):
    """Verify LoopProgress, emit_milestone, GWProductionReport hl_ppm.build attribution,
    and build_gw_memory_plan GPU HBM parity with gn_ppm across small & massive 8x8 regimes."""
    from common.collectives import device_put_process_local
    from common.memory_plan import build_gw_memory_plan
    from gw.gw_config import ComputeMode
    from gw.hl_ppm import build_hl_ppm_poles
    from gw.production_report import GWProductionReport
    from symmetry_maps.unfold_load import QirrOperator
    from tests.unit.test_unit_hl_ppm_fsum import _build_epm_crystal, _build_isdf_crystal_operators

    mesh = _mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    crys = _build_epm_crystal("Si", kgrid=(2, 2, 2), ecutwfc_ry=5.0, n_bands=8)
    nk, ng = crys["nk"], crys["ng"]
    n_mu = ((ng + 8 + 3) // 4) * 4
    ops = _build_isdf_crystal_operators(crys, n_mu=n_mu)

    class _ZSrc:
        store = NS(Q=nk)
        ngk_per_q = np.full(nk, ng, dtype=np.int32)
        gvec_components = np.broadcast_to(crys["gvecs"].T[None, :, :], (nk, 3, ng)).copy()
        def materialize_1q_zeta(self, q_idx: int):
            return device_put_process_local(ops["Z_all"][int(q_idx)].T[None], mush)

    V_op = QirrOperator.whole_zone(device_put_process_local(ops["V_all"], face_sh))
    W0_op = QirrOperator.whole_zone(device_put_process_local(ops["W0_all"], face_sh))
    kvecs_ints = np.rint(crys["k_frac"] * np.asarray(crys["kgrid"])[None, :]).astype(np.int32)
    sym = NS(trs_allowed=True, kvecs_asints=kvecs_ints)
    wfn = NS(
        avec=crys["avec"], bvec=crys["bvec"], blat=1.0,
        cell_volume=crys["cell_volume"], num_electrons=crys["n_elec"], ecutwfc_ry=5.0,
    )
    meta = NS(
        kgrid=crys["kgrid"], nk_tot=nk, n_rmu=n_mu,
        cell_volume=crys["cell_volume"], sys_dim=3, fft_grid=crys["fft_grid"],
        mu_active_mask=np.ones(n_mu, dtype=bool), mu_basis=None,
    )
    cfg = NS(
        sys_dim=3, compute_mode=ComputeMode.HL_PPM,
        ppm=NS(invalid_mode="static_limit", fallback_omega=2.0),
        head=NS(bare_coulomb_cutoff=5.0, screened_coulomb_cutoff=None, mc_average_vcoul_body=False),
    )

    prog_msgs: list[str] = []
    card_msgs: list[str] = []

    class _Cap(logging.Handler):
        def __init__(self, sink):
            super().__init__()
            self._sink = sink
        def emit(self, record):
            self._sink.append(record.getMessage())

    log_prog = logging.getLogger("lorrax.progress")
    log_card = logging.getLogger("lorrax.card")
    h_p, h_c = _Cap(prog_msgs), _Cap(card_msgs)
    prev_p, prev_c = log_prog.level, log_card.level
    log_prog.setLevel(logging.INFO)
    log_card.setLevel(logging.INFO)
    log_prog.addHandler(h_p)
    log_card.addHandler(h_c)
    try:
        build_hl_ppm_poles(
            V_q=V_op, W_static_q=W0_op, zeta_source=_ZSrc(),
            wfn=wfn, sym=sym, meta=meta, config=cfg, mesh_xy=mesh,
            rho_G_box=device_put_process_local(crys["rho_G_box"], rep),
            n_poles=8, g_tile_size=12, print_fn=lambda *a, **k: None,
        )
    finally:
        log_prog.removeHandler(h_p)
        log_card.removeHandler(h_c)
        log_prog.setLevel(prev_p)
        log_card.setLevel(prev_c)

    prog_txt = "\n".join(prog_msgs)
    card_txt = "\n".join(card_msgs)
    assert "Starting Building W(q, omega) via HL-PPM f-sum rule" in prog_txt
    assert "Completed Building W(q, omega) via HL-PPM f-sum rule" in prog_txt
    assert "tiles" in prog_txt and "valid" in prog_txt and "ETA" in prog_txt
    card_flat = " ".join(card_txt.split())
    assert "Built W(q, omega) via HL-PPM f-sum rule" in card_flat
    assert "invalid_freq = static_limit" in card_flat
    assert "modes" in card_txt and "tiling" in card_txt and "storage" in card_txt
    assert "shared poles" not in card_txt

    # 2. Verify GWProductionReport attributes hl_ppm.build cleanly (not lumped into "other").
    def _rec(name, path, inc, peak=0.0):
        return {"name": name, "path": path, "inclusive": inc, "self": inc, "count": 1, "peak": peak}

    recs = [
        _rec("gw_jax.screening", ("gw_jax.screening",), 10.0, 8e9),
        _rec("chi.exec", ("gw_jax.screening", "chi.exec"), 4.0, 8e9),
        _rec("W.exec", ("gw_jax.screening", "W.exec"), 6.0, 8e9),
        _rec("gw_jax.sigma", ("gw_jax.sigma",), 20.0, 12e9),
        _rec("sigma.exchange", ("gw_jax.sigma", "sigma.exchange"), 2.0, 6e9),
        _rec("hl_ppm.build", ("gw_jax.sigma", "hl_ppm.build"), 8.0, 10e9),
        _rec("hl_ppm.rho_G", ("gw_jax.sigma", "hl_ppm.build", "hl_ppm.rho_G"), 0.5, 4e9),
        _rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 9.5, 12e9),
    ]
    for verbose, want_label in ((False, "HL-PPM G-space f-sum poles"), (True, "HL-PPM f-sum poles")):
        out_f = tmp_path / f"hl_report_v{int(verbose)}.out"
        rpt = GWProductionReport(
            str(out_f), runtime=NS(process_index=0, facts={}), debug=verbose, stdout=lambda *a: None,
        )
        with patch("lxkit.memory.run", return_value={"budget": 40e9}):
            rpt.timings(recs, wall=30.0, config=NS(compute_mode=NS(value="hl_ppm")))
        rpt.close()
        txt = out_f.read_text()
        assert want_label in txt, f"Missing {want_label!r} in:\n{txt}"
        assert "8.00" in txt, f"Expected hl_ppm.build 8.00 in:\n{txt}"

    # 3. Verify build_gw_memory_plan GPU HBM parity (hl_ppm <= gn_ppm * 1.05) on BOTH medium
    #    and massive 8x8 supercell regimes (and automatic disk spillover for 25*QM > host_cap).
    for kw in (
        dict(nk=64, n_parent=10, nq_irr=10, nb_sigma=200, nb_chi=400, n_mu=10000,
             nspinor=1, mesh_shape=(2, 2), budget_bytes=63.4e9, ngkmax=8000,
             fft_grid=(40, 40, 40), kgrid=(4, 4, 4)),
        dict(nk=64, n_parent=10, nq_irr=10, nb_sigma=600, nb_chi=1200, n_mu=60000,
             nspinor=1, mesh_shape=(4, 4), budget_bytes=36.0e9, host_budget_bytes=40.0e9,
             ngkmax=50000, fft_grid=(120, 120, 120), kgrid=(8, 8, 1)),
    ):
        mp_hl = build_gw_memory_plan(**kw, compute_mode="hl_ppm")
        mp_gn = build_gw_memory_plan(**kw, compute_mode="gn_ppm")
        assert mp_hl.stages[2].peak_bytes <= mp_gn.stages[2].peak_bytes * 1.01
        assert mp_hl.stages[3].peak_bytes <= mp_gn.stages[3].peak_bytes * 1.05
    mp_big_hl = build_gw_memory_plan(
        nk=64, n_parent=10, nq_irr=10, nb_sigma=600, nb_chi=1200, n_mu=60000,
        nspinor=1, mesh_shape=(4, 4), budget_bytes=36.0e9, host_budget_bytes=40.0e9,
        ngkmax=50000, fft_grid=(120, 120, 120), kgrid=(8, 8, 1), compute_mode="hl_ppm",
    )
    assert mp_big_hl.disk_poles_bytes > 0.0
