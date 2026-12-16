"""Unit tests for screened_coulomb_cutoff, zero-alloc shell gather, zeta_vq_lr, and restart zeta backfill."""
from __future__ import annotations

import ast
from contextlib import nullcontext
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest


def _cpu_mesh_2x2() -> Mesh:
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip("requires XLA_FLAGS=--xla_force_host_platform_device_count=4")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_cfg_stub(
    *,
    bare_coulomb_cutoff=40.0,
    screened_coulomb_cutoff=None,
    bispinor=False,
    bispinor_gw="off",
    screening_source="isdf",
    screening_diagrams="w_rpa",
    sys_dim=3,
):
    return SimpleNamespace(
        sys_dim=sys_dim,
        bispinor=bispinor,
        bispinor_gw=bispinor_gw,
        screening_source=screening_source,
        screening_diagrams=screening_diagrams,
        head=SimpleNamespace(
            bare_coulomb_cutoff=bare_coulomb_cutoff,
            screened_coulomb_cutoff=screened_coulomb_cutoff,
            use_bgw_vcoul=False,
            bgw_vcoul_file="",
            mc_average_vcoul_body=False,
            mc_average_placement="off",
            mc_average_placement_vcoul=None,
            mc_minibz_nsamp=100,
            mc_minibz_seed=0,
            mc_minibz_subgrid=1,
            mc_minibz_n_shells=0,
            mc_minibz_g_cut=None,
            mc_minibz_eps=None,
            mc_minibz_r_cut=None,
            zeta_cutoff=None,
        ),
    )


# ---------------------------------------------------------------------------
# 1. screened_coulomb_cutoff validation gates & Coulomb policy legacy compat
# ---------------------------------------------------------------------------


def test_screened_coulomb_cutoff_validation_gates_and_fast_path():
    from gw.gw_init_vcoul import is_split_screened_coulomb, resolve_screened_coulomb_cutoff
    from gw.lr_channels import validate_scr_cutoff_above_lr_channels

    wfn_stub = SimpleNamespace(ecutwfc=30.0)

    # Fast-path identity: unset -> (bare, bare, False)
    cfg_none = _make_cfg_stub(bare_coulomb_cutoff=None, screened_coulomb_cutoff=None)
    assert resolve_screened_coulomb_cutoff(cfg_none, wfn_stub) == (30.0, 30.0, False)
    assert is_split_screened_coulomb(cfg_none, wfn_stub) is False

    # Fast-path identity: equal within 1e-12 -> (bare, bare, False)
    cfg_eq = _make_cfg_stub(bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=40.0 - 5e-13)
    bare, scr, split = resolve_screened_coulomb_cutoff(cfg_eq, wfn_stub)
    assert split is False and bare == 40.0 and scr == 40.0
    assert is_split_screened_coulomb(cfg_eq, wfn_stub) is False

    # Valid split cutoff -> (40.0, 15.0, True)
    cfg_split = _make_cfg_stub(bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=15.0)
    assert resolve_screened_coulomb_cutoff(cfg_split, wfn_stub) == (40.0, 15.0, True)
    assert is_split_screened_coulomb(cfg_split, wfn_stub) is True

    # Invalid values: <= 0, NaN, Inf
    for bad_val in (0.0, -5.0, float("nan"), float("inf"), float("-inf")):
        cfg_bad = _make_cfg_stub(bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=bad_val)
        with pytest.raises(ValueError, match="GATE screened_coulomb_cutoff_invalid"):
            resolve_screened_coulomb_cutoff(cfg_bad, wfn_stub)

    # Exceeds bare
    cfg_hi = _make_cfg_stub(bare_coulomb_cutoff=25.0, screened_coulomb_cutoff=25.5)
    with pytest.raises(ValueError, match="GATE screened_coulomb_cutoff_exceeds_bare"):
        resolve_screened_coulomb_cutoff(cfg_hi, wfn_stub)

    # Bispinor: bare_transverse allowed; full_static_cohsex & full_tangential refused
    cfg_bt = _make_cfg_stub(
        bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=15.0,
        bispinor=True, bispinor_gw="bare_transverse",
    )
    assert resolve_screened_coulomb_cutoff(cfg_bt, wfn_stub) == (40.0, 15.0, True)

    for mode in ("full_static_cohsex", "full_tangential"):
        cfg_bf = _make_cfg_stub(
            bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=15.0,
            bispinor=True, bispinor_gw=mode,
        )
        with pytest.raises(ValueError, match="GATE screened_coulomb_cutoff_bispinor_full"):
            resolve_screened_coulomb_cutoff(cfg_bf, wfn_stub)

    # BGW epsmat screening_source refused
    cfg_bgw = _make_cfg_stub(
        bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=15.0,
        screening_source="bgw_epsmat",
    )
    with pytest.raises(ValueError, match="GATE screened_coulomb_cutoff_bgw_epsmat"):
        resolve_screened_coulomb_cutoff(cfg_bgw, wfn_stub)

    # Non-w_rpa screening_diagrams refused
    cfg_bse = _make_cfg_stub(
        bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=15.0,
        screening_diagrams="w_bse",
    )
    with pytest.raises(ValueError, match="GATE screened_coulomb_cutoff_w_bse"):
        resolve_screened_coulomb_cutoff(cfg_bse, wfn_stub)

    # LR channels cutoff gate: |q+G_a|^2 > scr_ry refused
    bvec = np.eye(3, dtype=np.float64) * 2.0  # |G=(0,0,1)|^2 = 4.0 Ry
    q_frac = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    gvec = np.array([[0, 0], [0, 0], [0, 1]], dtype=np.int32)  # max |q+G|^2 = 4.0
    validate_scr_cutoff_above_lr_channels(q_frac, gvec, bvec, scr_ry=5.0)  # ok
    with pytest.raises(ValueError, match="GATE screened_coulomb_cutoff_below_lr_channels"):
        validate_scr_cutoff_above_lr_channels(q_frac, gvec, bvec, scr_ry=3.5)


def test_coulomb_policy_screened_cutoff_legacy_compat():
    from file_io.tagged_arrays import (
        COULOMB_POLICY_KEYS,
        compare_coulomb_policy,
        coulomb_policy_from_config,
        verify_artifact_identity,
    )

    assert "screened_coulomb_cutoff" in COULOMB_POLICY_KEYS

    cfg_default = _make_cfg_stub(bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=None)
    cfg_equal = _make_cfg_stub(bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=40.0)
    cfg_split = _make_cfg_stub(bare_coulomb_cutoff=40.0, screened_coulomb_cutoff=12.5)

    p_def = coulomb_policy_from_config(cfg_default)
    p_eq = coulomb_policy_from_config(cfg_equal)
    p_spl = coulomb_policy_from_config(cfg_split)

    assert p_def["screened_coulomb_cutoff"] == ""
    assert p_eq["screened_coulomb_cutoff"] == ""
    assert p_spl["screened_coulomb_cutoff"] == "12.5"

    # Legacy bundle missing screened_coulomb_cutoff matches default/equal cleanly
    p_legacy = {k: v for k, v in p_def.items() if k != "screened_coulomb_cutoff"}
    assert compare_coulomb_policy(p_legacy, p_def) == []
    assert compare_coulomb_policy(p_legacy, p_eq) == []

    # Legacy bundle disagrees with split cutoff
    diffs = compare_coulomb_policy(p_legacy, p_spl)
    assert any(k == "screened_coulomb_cutoff" for k, _, _ in diffs)

    # verify_artifact_identity also treats legacy missing screened_coulomb_cutoff == ""
    id_legacy = {"schema": 1, "sections": {"coulomb": {"policy": p_legacy}}}
    id_def = {"schema": 1, "sections": {"coulomb": {"policy": p_def}}}
    id_spl = {"schema": 1, "sections": {"coulomb": {"policy": p_spl}}}
    verify_artifact_identity(
        id_legacy, id_def,
        required_sections=("coulomb",),
        gate_name="test_legacy_compat",
        artifact_path="legacy.h5",
    )
    with pytest.raises(ValueError, match="GATE test_split_compat"):
        verify_artifact_identity(
            id_legacy, id_spl,
            required_sections=("coulomb",),
            gate_name="test_split_compat",
            artifact_path="legacy.h5",
        )


# ---------------------------------------------------------------------------
# 2. Exact 2-cutoff screening physics, Woodbury LR invariant, and PPM fit
# ---------------------------------------------------------------------------


def test_two_cutoff_screening_woodbury_and_ppm_physics(monkeypatch):
    from gw import lr_channels as LC
    from gw import screening as SCR
    from gw import w_isdf as WISDF
    from gw.gw_init_vcoul import clear_screened_coulomb
    from gw.ppm_sigma import fit_ppm
    from gw.screening import ScreeningRequest, _compute_static_w_host_staged, compute_screening, compute_static_w

    mesh = _cpu_mesh_2x2()
    rng = np.random.default_rng(42)
    nq, n_mu, nG_low, nG_high = 2, 8, 6, 4
    nG = nG_low + nG_high

    # Synthetic Z_q (nq, nG, n_mu) and positive v_G (low-G kept in scr, high-G only in bare)
    Z = (rng.standard_normal((nq, nG, n_mu)) + 1j * rng.standard_normal((nq, nG, n_mu))) * 0.25
    v_bare_g = np.concatenate([np.linspace(2.0, 0.5, nG_low), np.linspace(0.3, 0.1, nG_high)])
    v_scr_g = np.concatenate([v_bare_g[:nG_low], np.zeros(nG_high)])

    V_bare_np = np.zeros((nq, n_mu, n_mu), dtype=np.complex128)
    V_scr_np = np.zeros((nq, n_mu, n_mu), dtype=np.complex128)
    chi0_np = np.zeros((nq, n_mu, n_mu), dtype=np.complex128)
    for q in range(nq):
        Vb = Z[q].conj().T @ (v_bare_g[:, None] * Z[q])
        Vs = Z[q].conj().T @ (v_scr_g[:, None] * Z[q])
        V_bare_np[q] = 0.5 * (Vb + Vb.conj().T)
        V_scr_np[q] = 0.5 * (Vs + Vs.conj().T)
        # Negative semidefinite Hermitian chi0
        A = (rng.standard_normal((n_mu, n_mu)) + 1j * rng.standard_normal((n_mu, n_mu))) * 0.12
        chi0_np[q] = -(A.conj().T @ A)

    # Exact reference Dyson on V_scr using LORRAX's exact _w_solve_pref_scalar
    from gw.w_dyson import _w_solve_pref_scalar
    nk_tot = nq
    meta = SimpleNamespace(
        nk_tot=nk_tot, kgrid=(nq, 1, 1), n_rmu=n_mu, n_rmu_padded=n_mu,
        sys_dim=3, nspin=1, nspinor=2, nspinor_wfnfile=2, mu_basis=None,
    )
    pref = float(_w_solve_pref_scalar(meta))
    W_scr_ref = np.zeros_like(V_bare_np)
    Wc_scr_ref = np.zeros_like(V_bare_np)
    W0_full_ref = np.zeros_like(V_bare_np)
    I_mu = np.eye(n_mu, dtype=np.complex128)
    for q in range(nq):
        chi_phys = chi0_np[q] * pref
        W_scr_ref[q] = np.linalg.solve(I_mu - V_scr_np[q] @ chi_phys, V_scr_np[q])
        Wc_scr_ref[q] = W_scr_ref[q] - V_scr_np[q]
        W0_full_ref[q] = V_bare_np[q] + Wc_scr_ref[q]

    sh = NamedSharding(mesh, P(None, "x", "y"))
    V_bare_dev = jax.device_put(jnp.asarray(V_bare_np), sh)
    V_scr_dev = jax.device_put(jnp.asarray(V_scr_np), sh)
    chi0_dev = jax.device_put(jnp.asarray(chi0_np), sh)
    cfg = SimpleNamespace(
        sys_dim=3,
        bispinor=False,
        bispinor_gw="bare_transverse",
        head=SimpleNamespace(
            bare_coulomb_cutoff=40.0,
            screened_coulomb_cutoff=15.0,
            mc_average_placement="off",
            mc_average_vcoul_body=False,
            correction=SimpleNamespace(value="none"),
        ),
        backend=SimpleNamespace(distrib_la_batched_route="auto"),
        minimax_config=SimpleNamespace(target_error=1e-6),
        memory=SimpleNamespace(per_device_gb=8.0),
    )
    quad = SimpleNamespace(tau=np.array([0.1, 0.5]), weights=np.array([0.5, 0.5]), node_count=2)

    monkeypatch.setattr(WISDF, "precompile_chi0", lambda *a, **k: None)
    monkeypatch.setattr(WISDF, "compute_chi0", lambda *a, **k: jnp.copy(chi0_dev))
    monkeypatch.setattr(SCR, "_trs_verdict", lambda *a, **k: True)
    monkeypatch.setattr(LC, "begin", lambda *a, **k: None)

    clear_screened_coulomb()
    # (a) Resident compute_static_w with V_q_scr
    gamma_scr_box = []
    W0_op = compute_static_w(
        None, V_bare_dev, quad,
        e_ref=0.0, sym=None, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh,
        force_full_bz=True, V_q_scr=V_scr_dev,
        _gamma_scr_out=gamma_scr_box,
    )
    W0_res_np = np.asarray(jax.device_get(W0_op.values))
    np.testing.assert_allclose(W0_res_np, W0_full_ref, rtol=1e-12, atol=1e-12)
    # COHSEX correlation W0_full - V_bare == Wc_scr (zero DeltaV_high leak)
    np.testing.assert_allclose(W0_res_np - V_bare_np, Wc_scr_ref, rtol=1e-12, atol=1e-12)
    # Captured Gamma row is W_scr(Gamma), NOT W0_full(Gamma)
    assert len(gamma_scr_box) == 1
    from common.collectives import restore_any_host_spill
    W_gamma_scr_cap = np.asarray(jax.device_get(restore_any_host_spill(gamma_scr_box[0], consume=True)))
    np.testing.assert_allclose(W_gamma_scr_cap[0], W_scr_ref[0], rtol=1e-12, atol=1e-12)

    # (b) Resident compute_screening with V_q_scr
    W_map = compute_screening(
        None, V_bare_dev, [ScreeningRequest(role="static", omega_ry=0.0j)],
        quad=quad, e_ref=0.0, sym=None, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh, V_q_scr=V_scr_dev,
    )
    np.testing.assert_allclose(np.asarray(jax.device_get(W_map["static"].values)), W0_full_ref, rtol=1e-12, atol=1e-12)

    # (c) Host-staged 1-q static W path with V_q_scr
    from common.collectives import spill_to_q_host
    from symmetry_maps import QirrOperator
    V_bare_hs = QirrOperator.of(spill_to_q_host(V_bare_dev, delete=False))
    V_scr_hs = QirrOperator.of(spill_to_q_host(V_scr_dev, delete=False))
    W0_hs_res = _compute_static_w_host_staged(
        None, V_bare_hs, quad,
        e_ref=0.0, sym=None, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh,
        V_op_scr_host=V_scr_hs,
    )
    W0_hs_op = W0_hs_res[0] if isinstance(W0_hs_res, tuple) else W0_hs_res
    W0_hs_np = np.asarray(jax.device_get(restore_any_host_spill(W0_hs_op.values, consume=True)))
    np.testing.assert_allclose(W0_hs_np, W0_full_ref, rtol=1e-12, atol=1e-12)

    # (d) Woodbury LR channel invariant: F_a drawn from low-G (a < 2 < nG_low).
    #     Feeding W_scr(0) reproduces W_scr(0) = W_short + Ft^H (diag(1/v) - P)^-1 Ft
    #     while feeding W0_full contaminates Ft by DeltaV_high!
    n_L = 2
    v_L = v_scr_g[:n_L]
    F_np = Z[:, :n_L, :]  # (nq, n_L, n_mu)
    F_row_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    F_col_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    F_dev = jax.device_put(jnp.asarray(F_np), F_row_sh)
    chi_phys_np = chi0_np * pref
    Fchi_np = np.einsum("qlm,qmn->qln", F_np, chi_phys_np)
    chiFh_np = np.einsum("qmn,qln->qml", chi_phys_np, np.conj(F_np))
    ch_stub = SimpleNamespace(
        gvec=np.broadcast_to(np.array([[0, 0, 0], [0, 0, 1]], dtype=np.int32)[None], (nq, n_L, 3)).copy(),
        v=np.tile(v_L[None, :], (nq, 1)),
    )
    q_frac_lr = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)

    def _make_lr_state():
        return dict(
            F_run=F_dev,
            Fchi=jax.device_put(jnp.asarray(Fchi_np), F_row_sh),
            chiFh=jax.device_put(jnp.asarray(chiFh_np), F_col_sh),
            ch=ch_stub,
            n_z=1,
            head_kernel="trunc2d",
            q_frac=q_frac_lr,
            n_rmu=n_mu,
            sys_dim=2,
            basis=None,
            mesh_xy=mesh,
        )

    from gw.restart_q_storage import take_lr_channels

    W_scr_dev = jax.device_put(jnp.asarray(W_scr_ref), sh)
    st_scr = _make_lr_state()
    slices_scr = [LC.fchiw_slice(st_scr, q, W_scr_dev[q:q + 1]) for q in range(nq)]
    LC.finish_from_fchiw(st_scr, slices_scr)
    rec_scr = take_lr_channels()
    assert rec_scr is not None
    Ft_scr = np.asarray(jax.device_get(rec_scr["Ft"]))
    P_scr = np.asarray(jax.device_get(rec_scr["P"]))

    for q in range(nq):
        chi_phys = chi_phys_np[q]
        V_short_q = V_scr_np[q] - F_np[q].conj().T @ (v_L[:, None] * F_np[q])
        W_short_q = np.linalg.solve(I_mu - V_short_q @ chi_phys, V_short_q)
        K_inv = np.linalg.inv(np.diag(1.0 / v_L) - P_scr[q])
        W_lr_q = Ft_scr[q].conj().T @ K_inv @ Ft_scr[q]
        np.testing.assert_allclose(W_short_q + W_lr_q, W_scr_ref[q], rtol=1e-11, atol=1e-11)

    # Confirm contaminating lr_channels with W0_full breaks Woodbury by O(||DeltaV_high||)
    st_bad = _make_lr_state()
    W0_full_dev = jax.device_put(jnp.asarray(W0_full_ref), sh)
    slices_bad = [LC.fchiw_slice(st_bad, q, W0_full_dev[q:q + 1]) for q in range(nq)]
    LC.finish_from_fchiw(st_bad, slices_bad)
    rec_bad = take_lr_channels()
    err_bad = float(np.max(np.abs(np.asarray(jax.device_get(rec_bad["Ft"])) - Ft_scr)))
    assert err_bad > 1e-4, "expected DeltaV_high contamination when W0_full is fed directly"

    # (e) PPM fit_ppm(..., V_q_scr=V_scr) on (W_scr(0), W_scr(probe)) AND
    #     resident fit_ppm on (W0_full, Wprobe_full, V_bare) both recover exact Wc_scr!
    chi0_probe_np = 0.5 * chi0_np
    W_probe_scr_np = np.zeros_like(V_bare_np)
    W_probe_full_np = np.zeros_like(V_bare_np)
    for q in range(nq):
        chi_p = chi0_probe_np[q] * pref
        W_probe_scr_np[q] = np.linalg.solve(I_mu - V_scr_np[q] @ chi_p, V_scr_np[q])
        W_probe_full_np[q] = V_bare_np[q] + (W_probe_scr_np[q] - V_scr_np[q])
    W_probe_scr_dev = jax.device_put(jnp.asarray(W_probe_scr_np), sh)
    W_probe_full_dev = jax.device_put(jnp.asarray(W_probe_full_np), sh)

    ppm_ref = fit_ppm(
        W_scr_dev, W_probe_scr_dev, V_scr_dev, 0.5j, mesh, n_mu_logical=n_mu,
    )
    ppm_via_vscr = fit_ppm(
        W_scr_dev, W_probe_scr_dev, V_bare_dev, 0.5j, mesh,
        n_mu_logical=n_mu, V_q_scr=V_scr_dev,
    )
    ppm_via_full = fit_ppm(
        W0_full_dev, W_probe_full_dev, V_bare_dev, 0.5j, mesh, n_mu_logical=n_mu,
    )
    for ppm_cand in (ppm_via_vscr, ppm_via_full):
        np.testing.assert_allclose(
            np.asarray(jax.device_get(ppm_cand.B_q)),
            np.asarray(jax.device_get(ppm_ref.B_q)),
            rtol=1e-11, atol=1e-11,
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(ppm_cand.Omega_q)),
            np.asarray(jax.device_get(ppm_ref.Omega_q)),
            rtol=1e-11, atol=1e-11,
        )


# ---------------------------------------------------------------------------
# 3. Zero-allocation take_along_axis shell gather & zero-tile skipping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g_t", [6, 7])  # both divisible and non-divisible by py=2
def test_zero_alloc_shell_gather_matches_dense_hit_einsum(g_t):
    from isdf import zeta_mubatch as zmb

    mesh = _cpu_mesh_2x2()
    rng = np.random.default_rng(123 + g_t)
    q_loc = 2
    n_mu = 8
    n_keep = 9
    tile_idx = 2
    g0 = tile_idx * g_t

    # zeta_np shape (q_loc, n_mu, g_t) for 3-GEMM _gather_shell_from_face
    zeta_np = rng.standard_normal((q_loc, n_mu, g_t)) + 1j * rng.standard_normal((q_loc, n_mu, g_t))
    # Include sentinels (-1), out-of-tile slots (< g0, >= g0+g_t), boundary slots, and duplicates
    sl_np = np.array(
        [
            [-1, 0, g0, g0 + 1, g0 + g_t - 1, g0 + g_t, g0 + 2, g0 + 1, 999],
            [g0 + g_t - 1, -1, g0, -5, g0 + 3, g0 + 3, g0 + g_t, g0 + 2, g0],
        ],
        dtype=np.int32,
    )

    # Old dense hit einsum reference for 3-GEMM: einsum('qmg,qgs->qms', zeta, hit)
    g_idx = np.arange(g0, g0 + g_t, dtype=np.int32)
    hit_ref = (sl_np[:, None, :] == g_idx[None, :, None]).astype(zeta_np.dtype)
    s_ref = np.einsum("qmg,qgs->qms", zeta_np, hit_ref)

    sh_face = NamedSharding(mesh, P(None, "x", "y"))
    sh_rep = NamedSharding(mesh, P())
    zeta_dev = jax.device_put(
        jnp.asarray(zeta_np),
        sh_face if g_t % int(mesh.shape["y"]) == 0 else NamedSharding(mesh, P(None, ("x", "y"), None)),
    )
    sl_dev = jax.device_put(jnp.asarray(sl_np), sh_rep)

    # (a) 3-GEMM _gather_shell_from_face matches dense hit einsum bit-for-bit!
    s_got = jax.jit(
        lambda z_, sl_: zmb._gather_shell_from_face(mesh, z_, sl_, jnp.int32(g0), g_t),
    )(zeta_dev, sl_dev)
    np.testing.assert_allclose(np.asarray(jax.device_get(s_got)), s_ref, rtol=0.0, atol=1e-14)

    # (b) 2-GEMM kernel (_face_step_2gemm_kernel) end-to-end shell capture parity!
    #     Only runs when g_t % py == 0 (face layout P(None, 'x', 'y') on (Q, mu, g_t)).
    if g_t % int(mesh.shape["y"]) == 0:
        step_2g = zmb._face_step_2gemm_kernel(mesh, Q=q_loc, g_tile=g_t, direct_face=True)
        # With B = I (identity factor) and Z = zeta_np:
        # y = conj(Z)^T @ B = conj(Z)^T (shape (Q, g_t, mu)), so conj(y)^T = Z (shape (Q, mu, g_t))!
        # Thus W_shell accumulates Z[:, :, sl] == s_ref AND M accumulates Z @ diag(v) @ Z^H!
        Z_dev = jax.device_put(jnp.asarray(zeta_np), sh_face)
        B_dev = jax.device_put(
            jnp.broadcast_to(jnp.eye(n_mu, dtype=jnp.complex128)[None], (q_loc, n_mu, n_mu)),
            sh_face,
        )
        n_g_tot = g0 + g_t + 2
        v_np = np.ones((q_loc, n_g_tot), dtype=np.float64)
        ngk_np = np.full((q_loc,), n_g_tot, dtype=np.int32)
        v_dev = jax.device_put(jnp.asarray(v_np), sh_rep)
        ngk_dev = jax.device_put(jnp.asarray(ngk_np), sh_rep)
        M_in = jax.device_put(jnp.zeros((q_loc, n_mu, n_mu), dtype=jnp.complex128), sh_face)
        W_in = jax.device_put(
            jnp.zeros((q_loc, n_mu, n_keep), dtype=jnp.complex128),
            NamedSharding(mesh, P(None, "y", None)),
        )
        M_out, W_out = step_2g(B_dev, Z_dev, v_dev, ngk_dev, sl_dev, jnp.int32(tile_idx), M_in, W_in)
        np.testing.assert_allclose(np.asarray(jax.device_get(W_out)), s_ref, rtol=1e-13, atol=1e-13)
        M_ref = np.einsum("qmg,qng->qmn", zeta_np, np.conj(zeta_np))
        np.testing.assert_allclose(np.asarray(jax.device_get(M_out)), M_ref, rtol=1e-13, atol=1e-13)


def test_active_g_tiles_and_v_chunks_skip_zero_tiles():
    from gw.v_q_g_flat import _active_v_chunks
    from isdf.zeta_mubatch import _active_g_tiles

    # 4 tiles of width 4 (ng=16): tile 0 nonzero v, tile 1 all-zero v & no keep,
    # tile 2 all-zero v BUT has keep slot 9, tile 3 all-zero v & no keep
    v_np = np.zeros((2, 16), dtype=np.float64)
    v_np[0, 1] = 3.5
    keep = np.array([[0, -1], [9, -1]], dtype=np.int32)

    assert _active_g_tiles(v_np, keep, g_tile=4, n_Gt=4, need_zt=False) == [0, 2]
    # When need_zt=True (writing zeta_q.h5), NEVER skip tiles!
    assert _active_g_tiles(v_np, keep, g_tile=4, n_Gt=4, need_zt=True) == [0, 1, 2, 3]

    # Disk chunk skipper: chunk 0 has v, chunk 1 empty, chunk 2 has v
    v_disk = np.zeros((2, 12), dtype=np.float64)
    v_disk[1, 2] = 1.0
    v_disk[0, 10] = 2.0
    assert _active_v_chunks(v_disk, ngkmax=12, g_chunk=4) == (0, 2)


# ---------------------------------------------------------------------------
# 4. zeta_vq_lr, fit metadata, V_qmunu_scr roundtrip & epsmat_missing_zeta
# ---------------------------------------------------------------------------


def test_slab_vq_lr_gset_and_restart_bundle_roundtrip(tmp_path):
    from bse.vq_interp import lr_fit_degrees
    from file_io.restart_bundle import (
        load_restart_state_from_h5,
        open_restart_bundle_v3_session,
        read_downfold_geometry,
        read_zeta_fit_metadata_from_bundle,
        read_zeta_fit_provenance_from_bundle,
        read_zeta_vq_lr,
        read_zeta_vq_lr_q_slice,
    )
    from gw.lr_channels import slab_shells, slab_vq_lr_gset, slab_vq_lr_slots

    mesh = _cpu_mesh_2x2()

    # Pure-NumPy slab_shells parity with bse.vq_interp.lr_fit_degrees
    bvec = np.diag([0.5, 0.5, 0.15])
    adot = np.diag([(2 * np.pi / 0.5) ** 2, (2 * np.pi / 0.5) ** 2, (2 * np.pi / 0.15) ** 2])
    n_z_pure = slab_shells(bvec)
    n_z_bse = max(lr_fit_degrees({"bvec": bvec}))
    assert n_z_pure == n_z_bse

    # IBZ-closed slab_vq_lr_gset & slot indexing
    sym_mats = np.array(
        [np.eye(3, dtype=np.int32), np.diag([-1, -1, 1]).astype(np.int32)],
        dtype=np.int32,
    )
    q_full = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.75, 0.0, 0.0]], dtype=np.float64)
    q_irr = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
    irr_idx = np.array([0, 1, 1], dtype=np.int32)
    sym_idx = np.array([0, 0, 1], dtype=np.int32)
    g_lr, n_z_gset = slab_vq_lr_gset(
        bvec, q_irr_frac=q_irr, q_full_frac=q_full,
        irr_idx=irr_idx, sym_idx=sym_idx, sym_matrices=sym_mats, n_sym_spatial=2,
    )
    assert g_lr.shape[0] == 3 and g_lr.shape[1] >= 2 * n_z_pure + 1
    assert n_z_gset == n_z_pure
    # Slot lookup: embed g_lr into a synthetic per-q sphere table
    nG_lr = g_lr.shape[1]
    sphere = np.tile(g_lr[None, :, :], (2, 1, 1))
    slots = slab_vq_lr_slots(sphere, g_lr, ngk_per_q=np.array([nG_lr, nG_lr - 1], dtype=np.int32))
    np.testing.assert_array_equal(slots[0], np.arange(nG_lr, dtype=np.int32))
    assert int(slots[1, nG_lr - 1]) == -1

    # Roundtrip V_qmunu_scr, zeta_vq_lr, and lightweight fit metadata in restart_bundle
    rng = np.random.default_rng(7)
    nq, n_mu, nb, nk_p, ns = 2, 4, 4, 2, 1
    V_bare = rng.standard_normal((nq, n_mu, n_mu)) + 1j * rng.standard_normal((nq, n_mu, n_mu))
    V_bare = 0.5 * (V_bare + np.swapaxes(V_bare.conj(), -1, -2))
    V_scr = 0.7 * V_bare
    psi_y = rng.standard_normal((nk_p, nb, ns, n_mu)) + 1j * rng.standard_normal((nk_p, nb, ns, n_mu))
    enk = np.linspace(-1.0, 2.0, nk_p * nb).reshape(nk_p, nb)
    zeta_lr_arr = rng.standard_normal((nq, n_mu, nG_lr)) + 1j * rng.standard_normal((nq, n_mu, nG_lr))
    rmu_idx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int32)
    prov_str = json.dumps({"schema": 2, "wfn_file": "/fake/WFN.h5", "zeta_cutoff": 30.0}, sort_keys=True)

    sh_v = NamedSharding(mesh, P(None, "x", "y"))
    sh_psi = NamedSharding(mesh, P(None, "x", None, "y"))
    bs = SimpleNamespace(b0=0, b1=0, b2=2, b3=nb, b4=nb, b4_logical=nb, b4_chi=nb, b4_sigma=nb)

    h5_with_scr = str(tmp_path / "isdf_with_scr.h5")
    sess = open_restart_bundle_v3_session(
        h5_with_scr,
        n_rmu_logical=n_mu,
        V_qmunu=jax.device_put(jnp.asarray(V_bare), sh_v),
        V_qmunu_scr=jax.device_put(jnp.asarray(V_scr), sh_v),
        W0_qmunu=jax.device_put(jnp.asarray(V_bare), sh_v),
        enk_full=enk,
        psi_parent_y=jax.device_put(jnp.asarray(psi_y), sh_psi),
        parent_k_rows=np.arange(nk_p, dtype=np.int64),
        band_slices=bs,
        kgrid=(2, 1, 1),
        mesh=mesh,
        zeta_vq_lr={
            "zeta": zeta_lr_arr,
            "gvec": g_lr,
            "q_frac": q_irr,
            "alpha": 0.30,
            "eps_lr": 1e-8,
            "e_cut_fit": 1.0,
            "n_z": n_z_gset,
            "bvec": bvec,
            "adot": adot,
            "cell_volume": 123.4,
            "zeta_cutoff_ry": 30.0,
            "n_rmu_logical": n_mu,
            "q_storage": "ibz",
        },
        zeta_fit_provenance=prov_str,
        zeta_cutoff_ry=30.0,
        r_mu_fft_idx=rmu_idx,
        r_mu_fft_idx_attrs={"centroid_lattice": (4, 4, 8), "fft_grid": (4, 4, 8)},
        sym_matrices=sym_mats,
    )
    sess.close()

    # Load with require_v_scr=True succeeds and returns exact V_qmunu_scr
    rs = load_restart_state_from_h5(h5_with_scr, mesh, require_v_scr=True)
    assert rs.v_scr_ready is True
    np.testing.assert_allclose(np.asarray(jax.device_get(rs.V_qmunu)), V_bare, atol=1e-14)
    np.testing.assert_allclose(np.asarray(jax.device_get(rs.V_qmunu_scr)), V_scr, atol=1e-14)

    # Read zeta_vq_lr + metadata + downfold geometry
    zlr_full = read_zeta_vq_lr(h5_with_scr, mesh=mesh, spill_to_host=False)
    assert zlr_full is not None
    np.testing.assert_allclose(np.asarray(jax.device_get(zlr_full["zeta"])), zeta_lr_arr, atol=1e-14)
    np.testing.assert_array_equal(zlr_full["gvec"], g_lr)
    np.testing.assert_allclose(zlr_full["q_frac"], q_irr)
    assert zlr_full["n_z"] == n_z_pure
    assert zlr_full["n_rmu_logical"] == n_mu
    assert zlr_full["cell_volume"] == pytest.approx(123.4)
    q1_sl = np.asarray(jax.device_get(read_zeta_vq_lr_q_slice(h5_with_scr, 1, mesh=mesh)))
    np.testing.assert_allclose(q1_sl[0, :n_mu, :], zeta_lr_arr[1], atol=1e-14)

    assert read_zeta_fit_provenance_from_bundle(h5_with_scr, mesh=mesh) == json.loads(prov_str)
    zmeta = read_zeta_fit_metadata_from_bundle(h5_with_scr, mesh=mesh)
    assert zmeta["zeta_cutoff_ry"] == pytest.approx(30.0)
    np.testing.assert_array_equal(zmeta["r_mu_fft_idx"], rmu_idx)
    assert zmeta["r_mu_fft_idx_attrs"]["centroid_lattice"] == (4, 4, 8)
    assert zmeta["r_mu_fft_idx_attrs"]["fft_grid"] == (4, 4, 8)
    np.testing.assert_array_equal(zmeta["sym_matrices"], sym_mats)

    geom = read_downfold_geometry(h5_with_scr, mesh=mesh)
    assert geom["has_zeta_vq_lr"] is True
    assert geom["zeta_vq_lr_meta"]["nG_lr"] == nG_lr
    assert geom["zeta_fit_metadata"]["zeta_cutoff_ry"] == pytest.approx(30.0)

    # Bundle WITHOUT V_qmunu_scr refuses require_v_scr=True with GATE restart_missing_v_scr
    h5_no_scr = str(tmp_path / "isdf_no_scr.h5")
    sess2 = open_restart_bundle_v3_session(
        h5_no_scr,
        n_rmu_logical=n_mu,
        V_qmunu=jax.device_put(jnp.asarray(V_bare), sh_v),
        enk_full=enk,
        psi_parent_y=jax.device_put(jnp.asarray(psi_y), sh_psi),
        parent_k_rows=np.arange(nk_p, dtype=np.int64),
        band_slices=bs,
        kgrid=(2, 1, 1),
        mesh=mesh,
    )
    sess2.close()
    with pytest.raises(ValueError, match="GATE restart_missing_v_scr"):
        load_restart_state_from_h5(h5_no_scr, mesh, require_v_scr=True)


def test_epsmat_export_refuses_missing_zeta_with_backfill_hint(tmp_path):
    from gw.epsmat_export import open_export_source

    mesh = _cpu_mesh_2x2()
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    bundle = tmp_dir / "isdf_tensors_8.h5"
    with h5py.File(bundle, "w") as f:
        f.create_dataset("kgrid", data=np.array([1, 1, 1], dtype=np.int64))
    cfg = SimpleNamespace(
        source_restart=str(bundle),
        zeta_file="",
        parent_input_file=str(tmp_path / "cohsex.in"),
    )
    with pytest.raises(ValueError) as exc_info:
        open_export_source(cfg, mesh, require_w0=True)
    msg = str(exc_info.value)
    assert "GATE epsmat_missing_zeta" in msg
    assert "write_zeta = false by default" in msg
    assert "restart = true, write_zeta = true" in msg
    assert "frequency_dependence = 'hf'" in msg


# ---------------------------------------------------------------------------
# 5. _prepare_restart_isdf zeta backfill (preserving W0_qmunu) & decoupled flag
# ---------------------------------------------------------------------------


def test_prepare_restart_isdf_backfills_missing_zeta_without_touching_w0(tmp_path, monkeypatch):
    import file_io.isdf_header as isdf_header
    import file_io.qp_wfn as qp_wfn
    from gw import gw_init, isdf_fitting
    import gw.restart_q_storage as rqs
    import gw.v_q_bispinor as vqb

    mesh = _cpu_mesh_2x2()
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    tensors_h5 = tmp_dir / "isdf_tensors_4.h5"
    zeta_h5 = tmp_dir / "zeta_q.h5"

    # Write a real restart bundle carrying W0_qmunu + W0_lr to prove it is NEVER modified!
    w0_orig = (np.eye(4, dtype=np.complex128) * 3.25)[None, :, :]
    with h5py.File(tensors_h5, "w") as f:
        ds = f.create_dataset("W0_qmunu", data=w0_orig)
        ds.attrs["W0_ready"] = True
        g_lr = f.create_group("W0_lr")
        g_lr.create_dataset("Ft", data=np.ones((1, 2, 4), dtype=np.complex128))
    orig_bytes = tensors_h5.read_bytes()
    orig_stat = tensors_h5.stat()

    fit_calls = []
    stamped = []
    closed = []

    class _FakeZetaG:
        def __init__(self, path):
            self.path = path
            self.pending_file = None

        def close(self):
            closed.append(self.path)

    def _fake_fit_zeta_to_h5(**kwargs):
        fit_calls.append(kwargs)
        out_path = kwargs["output_files"][0]
        with h5py.File(out_path, "w") as hf:
            g = hf.create_group("isdf_header")
            g.create_dataset("zeta_is_done", data=True)
        return 0, {0: _FakeZetaG(out_path)}

    def _fake_stamp(path, prov):
        stamped.append((path, prov))
        with h5py.File(path, "a") as hf:
            hf["isdf_header"].create_dataset("fit_provenance", data=str(prov))

    reuse_state = {"charge": False}

    def _fake_resolve_contract(*_a, **_k):
        return SimpleNamespace(
            zeta_h5_path=str(zeta_h5),
            band_range_left=(0, 2),
            band_range_right=(0, 4),
            band_norms=None,
            zeta_cutoff=25.0,
            zeta_vcoul_cutoff=25.0,
            write_ibz_only_charge=True,
            provenance='{"schema":2,"backfill":true}',
            reuse=reuse_state["charge"],
            reuse_charge=reuse_state["charge"],
            meta_transverse=None,
            centroids_transverse=None,
            transverse_identity=None,
            write_ibz_only_transverse=False,
            zeta_transverse_paths=(),
            provenance_transverse=(),
            reuse_transverse=(),
        )

    monkeypatch.setattr(qp_wfn, "authenticate_restart_qp_state_source_for_wfn", lambda **k: (None, None))
    monkeypatch.setattr(gw_init, "_should_use_lazy_disk_v_restart", lambda *a, **k: False)
    monkeypatch.setattr(gw_init, "_should_return_v_host_spill_restart", lambda *a, **k: False)
    monkeypatch.setattr(
        gw_init, "_read_authenticated_restart",
        lambda *a, **k: (SimpleNamespace(bare_lr_channels=None, V_qmunu_scr=None), {"scheme": "s"}, np.ones((1, 4, 4))),
    )
    monkeypatch.setattr(gw_init, "_restart_charge_basis", lambda *a, **k: ({}, None))
    monkeypatch.setattr(rqs, "clear_bare_lr_channels", lambda: None)
    carrier_stub = SimpleNamespace(
        plan=SimpleNamespace(n_parent=1),
        psi_nmu=np.zeros((1, 4, 1, 4), dtype=np.complex128),
        psi_mun=None,
    )
    monkeypatch.setattr(
        gw_init, "_restart_charge_carrier",
        lambda *a, **k: ("wfns_c", carrier_stub, carrier_stub, None),
    )
    monkeypatch.setattr(vqb, "forget_resident_bispinor_v", lambda *a, **k: None)
    monkeypatch.setattr(gw_init, "_resolve_zeta_fit_contract", _fake_resolve_contract)
    monkeypatch.setattr(gw_init, "_plan_route_g_for_channel", lambda **k: {"mubatch": SimpleNamespace(source="resident")})
    monkeypatch.setattr(gw_init, "zeta_sphere_ngkmax", lambda *a, **k: 16)
    monkeypatch.setattr(gw_init, "_route_g_cylinder", lambda *a, **k: (4, 4))
    monkeypatch.setattr(gw_init, "_gate_fresh_zeta_rank_findings", lambda *a, **k: None)
    monkeypatch.setattr(isdf_fitting, "fit_zeta_to_h5", _fake_fit_zeta_to_h5)
    monkeypatch.setattr(isdf_header, "stamp_fit_provenance", _fake_stamp)
    monkeypatch.setattr(gw_init, "barrier", lambda *_a, **_k: None, raising=False)

    cfg = SimpleNamespace(
        bispinor=False,
        bispinor_gw="bare_transverse",
        write_zeta_file=True,
        head=SimpleNamespace(mc_average_placement="off", screened_coulomb_cutoff=None, bare_coulomb_cutoff=25.0),
        backend=SimpleNamespace(gamma_contract_mode="take", zeta_rcond=1e-8),
    )
    meta = SimpleNamespace(
        nspinor=1, n_rmu=4, nk_tot=1, sys_dim=3, fft_grid=(4, 4, 4),
        mu_basis=SimpleNamespace(lattice=(4, 4, 4)),
    )
    sym = SimpleNamespace(q_irr_full_idx=np.array([0], dtype=np.int32))
    wfn = SimpleNamespace(ecutwfc=25.0, ngkmax=16)

    # First call: zeta_q.h5 missing -> backfill runs!
    extra1 = {}
    gw_init._prepare_restart_isdf(
        None, (0, 4), lambda arr, *a: arr, SimpleNamespace(b4=4), None,
        np.zeros((4, 3), dtype=np.int32), cfg, None, mesh, meta, None,
        lambda *a: None, sym, str(tensors_h5), str(tmp_dir), None, wfn,
        state_out=extra1,
    )
    assert extra1["zeta_backfilled"] is True
    assert len(fit_calls) == 1
    assert fit_calls[0]["write_zeta_file"] is True
    assert fit_calls[0]["defer_zeta_write"] is False
    assert zeta_h5.is_file()
    assert stamped == [(str(zeta_h5), '{"schema":2,"backfill":true}')]
    assert closed == [str(zeta_h5)]

    # Verify isdf_tensors_4.h5 (W0_qmunu & W0_lr) was NEVER modified!
    assert tensors_h5.read_bytes() == orig_bytes
    assert tensors_h5.stat().st_mtime_ns == orig_stat.st_mtime_ns
    with h5py.File(tensors_h5, "r") as f:
        np.testing.assert_array_equal(np.asarray(f["W0_qmunu"]), w0_orig)
        assert "W0_lr/Ft" in f

    # Second call: zeta_q.h5 already valid (reuse=True) -> backfill skipped!
    reuse_state["charge"] = True
    extra2 = {}
    gw_init._prepare_restart_isdf(
        None, (0, 4), lambda arr, *a: arr, SimpleNamespace(b4=4), None,
        np.zeros((4, 3), dtype=np.int32), cfg, None, mesh, meta, None,
        lambda *a: None, sym, str(tensors_h5), str(tmp_dir), None, wfn,
        state_out=extra2,
    )
    assert extra2["zeta_backfilled"] is False
    assert len(fit_calls) == 1


def test_write_zeta_file_decoupled_from_write_restart_tensors(monkeypatch):
    """Explicit write_zeta_file=True writes zeta even when write_restart_tensors=False."""
    import file_io.isdf_header as isdf_header
    from gw import isdf_fitting

    zeta = SimpleNamespace(pending_file={"complete": True, "provenance": None})
    calls = []

    def _fit(**kwargs):
        calls.append(kwargs)
        return 0, {0: zeta}

    monkeypatch.setattr(isdf_fitting, "fit_zeta_to_h5", _fit)
    monkeypatch.setattr(isdf_header, "stamp_fit_provenance", lambda *_a: None)

    source = Path(__file__).parents[2] / "src/gw/gw_init.py"
    node = next(
        n for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_fit_charge_zeta_channel"
    )
    ns = dict(
        jax=SimpleNamespace(process_index=lambda: 0),
        timing=SimpleNamespace(section=lambda *_a: nullcontext()),
        jax_profile=SimpleNamespace(trace_section=lambda *_a: nullcontext()),
        log=SimpleNamespace(info=lambda *_a: None),
        _gate_fresh_zeta_rank_findings=lambda *_a, **_k: None,
        barrier=lambda *_a: None,
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), ns)
    caller = ns["_fit_charge_zeta_channel"]

    args = {name: None for name in inspect.signature(caller).parameters}
    args.update(
        _provenance='{"decoupled":1}',
        _reuse_charge=False,
        _write_ibz_only_charge=True,
        _zeta_cutoff=25.0,
        chunks={"mubatch": object()},
        cfg=SimpleNamespace(
            write_restart_tensors=False,
            write_zeta_file=True,
            backend=SimpleNamespace(zeta_rcond=1e-8),
        ),
        meta=SimpleNamespace(nspinor=1),
        representation=SimpleNamespace(charge_lift=None),
    )
    caller(**args)
    assert calls[0]["write_zeta_file"] is True
    assert calls[0]["defer_zeta_write"] is True
