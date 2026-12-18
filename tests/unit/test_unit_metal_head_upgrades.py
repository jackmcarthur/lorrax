"""Unit tests for metallic q->0 head upgrades, overrides, and v1.0.7 log fixes."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

jax.config.update("jax_enable_x64", True)


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _synthetic_metal_atoms(*, anisotropic: bool = False):
    """Build exact FermiSurfaceIntraband velocity atoms with known N0 and D."""
    from gw.fermi_surface import FermiSurfaceIntraband

    rs = 3.93
    n_el = 3.0 / (4.0 * np.pi * rs ** 3)
    k_f = (3.0 * np.pi ** 2 * n_el) ** (1.0 / 3.0)
    v_f = 2.0 * k_f
    kappa2_tf = 4.0 * k_f / np.pi
    n0 = kappa2_tf / (8.0 * np.pi)
    d_scalar = 2.0 * n_el

    # 32 antipodal pairs on Fibonacci sphere -> 64 atoms with sum(W u) = 0
    n_half = 32
    idx = np.arange(n_half, dtype=np.float64) + 0.5
    mu = 1.0 - 2.0 * idx / n_half
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    phi = np.pi * (1.0 + np.sqrt(5.0)) * idx
    dirs = np.column_stack([sin_t * np.cos(phi), sin_t * np.sin(phi), mu])
    dirs = np.vstack([dirs, -dirs])
    nk = dirs.shape[0]
    omega_cell = 512.0
    capacity = 2.0
    surface = np.full((nk, 1), n0 * omega_cell / capacity, dtype=np.float64)
    w_atoms = (capacity / (nk * omega_cell)) * surface[:, 0]
    u_raw = v_f * dirs
    m2_raw = np.einsum("s,sa,sb->ab", w_atoms, u_raw, u_raw)
    lam, vec = np.linalg.eigh(m2_raw)
    d_target = np.diag([d_scalar * 0.8, d_scalar * 1.0, d_scalar * 1.25]) if anisotropic else (d_scalar * np.eye(3))
    mu_t, p_t = np.linalg.eigh(d_target)
    a_map = (p_t @ (np.sqrt(mu_t)[:, None] * p_t.T)) @ (vec @ ((1.0 / np.sqrt(lam))[:, None] * vec.T))
    u_atoms = u_raw @ a_map.T

    vel_diag = u_atoms.T[:, :, None]  # (3, nk, 1)
    spread = np.zeros((nk, 1, 3, 3), dtype=np.float64)
    atoms = FermiSurfaceIntraband(
        surface, vel_diag, spread, d_target.astype(np.complex128),
        capacity=capacity, cell_volume=omega_cell, nk_tot=nk,
    )
    atoms.physical_drude = d_target.astype(np.complex128)
    return atoms, kappa2_tf, d_target.astype(np.complex128)


def _mock_wfn_meta(a: float = 8.0, kgrid=(4, 4, 4)):
    avec = np.eye(3, dtype=np.float64)
    bvec = (2.0 * np.pi / a) * np.eye(3, dtype=np.float64)
    wfn = SimpleNamespace(
        alat=a,
        blat=1.0,
        avec=avec,
        bvec=bvec,
        cell_volume=a ** 3,
        kgrid=tuple(int(x) for x in kgrid),
        nspin=1,
        nspinor=1,
    )
    meta = SimpleNamespace(
        sys_dim=3,
        cell_volume=a ** 3,
        nkx=int(kgrid[0]),
        nky=int(kgrid[1]),
        nkz=int(kgrid[2]),
        nk_tot=int(np.prod(kgrid)),
        nspinor_wfnfile=1,
    )
    return wfn, meta


def _head_cfg(
    *,
    metal_head_model: str = "drude",
    omega_p_ev: float | None = None,
    kappa_bohr: float | None = None,
    gamma0_ev: float = 0.0,
    gamma_width_ev: float = 1.0,
    analytic_sphere: bool = True,
):
    from gw.gw_config import HeadConfig, HeadCorrection

    head = HeadConfig(
        correction=HeadCorrection.FULL,
        dense_file="",
        drude_gamma0_ev=gamma0_ev,
        drude_gamma_width_ev=gamma_width_ev,
        wcoul0_source="s_tensor",
        wcoul0_eta=0.0,
        vhead=None,
        whead_0freq=None,
        whead_imfreq=None,
        mc_average_vcoul_body=True,
        mc_average_placement="off",
        mc_average_placement_vcoul=None,
        head_minibz_average=analytic_sphere,
        bare_coulomb_cutoff=None,
        zeta_cutoff=None,
        use_bgw_vcoul=False,
        bgw_vcoul_file=None,
        bgw_vcoul_sym_wfn=None,
        metal_head_model=metal_head_model,
        metal_drude_omega_p_ev=omega_p_ev,
        metal_thomas_fermi_kappa_bohr=kappa_bohr,
    )
    return SimpleNamespace(
        head=head,
        mpa=SimpleNamespace(metal_origin_shift_ry=None),
    )


# ---------------------------------------------------------------------------
# 1. Config parsing & validation (TOML + INI + insulator refusals)
# ---------------------------------------------------------------------------

def test_metal_head_keys_toml_and_ini_parsing_and_validation(tmp_path):
    """TOML [gw] and legacy [cohsex] INI parse metallic head keys and reject bad values / insulators."""
    from gw.gw_config import LorraxConfig, validate_material_inputs

    # 1a. Valid TOML [gw]
    toml_deck = tmp_path / "metal_ok.toml"
    toml_deck.write_text(
        '[system]\n'
        'coulomb_truncation = "none"\n'
        '[gw]\n'
        'calculation = "g0w0"\n'
        'frequency_dependence = "tangential"\n'
        'number_bands = 32\n'
        'nval = 4\n'
        'ncond = 4\n'
        'smearing = 0.1\n'
        'metal_head_model = "lindhard"\n'
        'metal_drude_omega_p_ev = 6.05\n'
        'metal_thomas_fermi_kappa_bohr = 0.78\n'
        'head_drude_gamma0_ev = 0.05\n'
        'head_drude_gamma_width_ev = 0.5\n',
        encoding="utf-8",
    )
    cfg_toml = LorraxConfig.from_input_file(str(toml_deck), print_fn=lambda *_: None)
    assert cfg_toml.head.metal_head_model == "lindhard"
    assert cfg_toml.head.metal_drude_omega_p_ev == pytest.approx(6.05)
    assert cfg_toml.head.metal_thomas_fermi_kappa_bohr == pytest.approx(0.78)
    assert cfg_toml.head.drude_gamma0_ev == pytest.approx(0.05)
    assert cfg_toml.head.drude_gamma_width_ev == pytest.approx(0.5)
    validate_material_inputs(cfg_toml, "metal")

    # 1b. Valid legacy [cohsex] INI
    ini_deck = tmp_path / "metal_ok.in"
    ini_deck.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = tangential\n"
        "number_bands = 32\n"
        "nval = 4\n"
        "ncond = 4\n"
        "occ_smearing_width_ry = 0.00735\n"
        "metal_head_model = lindhard\n"
        "metal_drude_omega_p_ev = 5.5\n"
        "metal_thomas_fermi_kappa_bohr = 0.9\n"
        "head_drude_gamma0_ev = 0.02\n"
        "head_drude_gamma_width_ev = 0.8\n",
        encoding="utf-8",
    )
    cfg_ini = LorraxConfig.from_input_file(str(ini_deck), print_fn=lambda *_: None)
    assert cfg_ini.head.metal_head_model == "lindhard"
    assert cfg_ini.head.metal_drude_omega_p_ev == pytest.approx(5.5)
    assert cfg_ini.head.metal_thomas_fermi_kappa_bohr == pytest.approx(0.9)
    assert cfg_ini.head.drude_gamma0_ev == pytest.approx(0.02)
    assert cfg_ini.head.drude_gamma_width_ev == pytest.approx(0.8)

    # 1c. Invalid values refuse in both TOML and INI
    for bad_line, match in (
        ("metal_drude_omega_p_ev = 0.0", "toml_invalid_value"),
        ("metal_drude_omega_p_ev = -2.0", "toml_invalid_value"),
        ("metal_drude_omega_p_ev = nan", "toml_invalid_value"),
        ("metal_drude_omega_p_ev = inf", "toml_invalid_value"),
        ("metal_drude_omega_p_ev = true", "toml_invalid_value"),
        ("metal_thomas_fermi_kappa_bohr = 0.0", "toml_invalid_value"),
        ("metal_thomas_fermi_kappa_bohr = -0.5", "toml_invalid_value"),
        ("metal_thomas_fermi_kappa_bohr = nan", "toml_invalid_value"),
        ('metal_head_model = "invalid"', "toml_invalid_value"),
        ("head_drude_gamma0_ev = -0.1", "toml_invalid_value"),
        ("head_drude_gamma_width_ev = 0.0", "toml_invalid_value"),
    ):
        p = tmp_path / "bad.toml"
        p.write_text(
            '[system]\ncoulomb_truncation = "none"\n[gw]\n'
            f'frequency_dependence = "tangential"\nnumber_bands = 16\nnval = 2\nncond = 2\n{bad_line}\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=match):
            LorraxConfig.from_input_file(str(p), print_fn=lambda *_: None)

    for bad_line, match in (
        ("metal_drude_omega_p_ev = -1.0", "GATE metal_drude_omega_p_ev"),
        ("metal_drude_omega_p_ev = 0.0", "GATE metal_drude_omega_p_ev"),
        ("metal_drude_omega_p_ev = nan", "GATE metal_drude_omega_p_ev"),
        ("metal_thomas_fermi_kappa_bohr = -0.2", "GATE metal_thomas_fermi_kappa_bohr"),
        ("metal_thomas_fermi_kappa_bohr = inf", "GATE metal_thomas_fermi_kappa_bohr"),
        ("metal_head_model = bogus", "GATE metal_head_model"),
    ):
        p = tmp_path / "bad.in"
        p.write_text(
            "[cohsex]\nsys_dim = 3\ncompute_mode = tangential\nnumber_bands = 16\nnval = 2\nncond = 2\n"
            f"{bad_line}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=match):
            LorraxConfig.from_input_file(str(p), print_fn=lambda *_: None)

    # 1d. Insulator refusals in validate_material_inputs
    for key_line, match in (
        ("metal_drude_omega_p_ev = 6.0", "GATE metal_head_override_insulator"),
        ("metal_thomas_fermi_kappa_bohr = 0.8", "GATE metal_head_override_insulator"),
        ('metal_head_model = "lindhard"', "GATE metal_head_model_insulator"),
    ):
        p = tmp_path / "ins.toml"
        p.write_text(
            '[system]\ncoulomb_truncation = "none"\n[gw]\n'
            f'frequency_dependence = "tangential"\nnumber_bands = 16\nnval = 2\nncond = 2\n{key_line}\n',
            encoding="utf-8",
        )
        cfg_ins = LorraxConfig.from_input_file(str(p), print_fn=lambda *_: None)
        with pytest.raises(ValueError, match=match):
            validate_material_inputs(cfg_ins, "insulator")


# ---------------------------------------------------------------------------
# 2. Override physics: omega_p, kappa_TF, Schur-bypass, and summary logging
# ---------------------------------------------------------------------------

def test_metal_overrides_exact_tensor_rescaling_schur_bypass_and_head_samples(monkeypatch):
    """Overrides set exact isotropic D, bypass static kappa Schur fold, preserve S_inter, and log cleanly."""
    from common import RYD_TO_EV
    from gw import head_correction as hc_mod
    from gw.fermi_surface import FermiSurfaceIntraband, isotropic_drude_tensor
    from gw.qsgw_head import (
        head_samples_from_s,
        iteration_head_sample_terms,
        metal_head_summary,
    )

    _orig_screened = hc_mod.compute_q0_averages_screened
    monkeypatch.setattr(
        hc_mod,
        "compute_q0_averages_screened",
        lambda *a, **kw: _orig_screened(*a, nsamples=2**12, qmc_reps=4, **kw),
    )

    atoms, kappa2_tf, d_ab = _synthetic_metal_atoms(anisotropic=True)
    wp_override_ev = 9.25
    kappa_override = 1.15
    d_ov = isotropic_drude_tensor(wp_override_ev)
    expected_d_diag = ((wp_override_ev / RYD_TO_EV) ** 2) / (8.0 * np.pi)
    np.testing.assert_allclose(d_ov, expected_d_diag * np.eye(3), rtol=1e-14, atol=1e-15)

    # Rescaling anisotropic atoms to isotropic override preserves N0 and hits exact D_override
    atoms_ov = FermiSurfaceIntraband.with_drude_override(atoms, d_ov)
    assert atoms_ov.dos == pytest.approx(atoms.dos, rel=1e-13)
    m2_ov = np.einsum("s,sa,sb->ab", atoms_ov.weights, atoms_ov.velocities, atoms_ov.velocities)
    np.testing.assert_allclose(m2_ov, np.real(d_ov), rtol=1e-12, atol=1e-14)

    # Check head_samples_from_s: overriding omega_p + kappa_TF matches exact reference
    wfn, meta = _mock_wfn_meta(a=8.0, kgrid=(4, 4, 4))
    z_dyn = 0.35 + 0.2j
    omegas = (0.0j, z_dyn)
    s_inter_0 = -0.04 * np.eye(3, dtype=np.complex128)
    s_inter_dyn = -0.025 * np.eye(3, dtype=np.complex128)

    # S built with ab initio D_ab on dynamic row
    s_with_ab_d = np.stack([s_inter_0, s_inter_dyn + d_ab / (z_dyn ** 2)], axis=0)
    # S built with already-overridden D_ov on dynamic row (idempotence check!)
    s_with_ov_d = np.stack([s_inter_0, s_inter_dyn + d_ov / (z_dyn ** 2)], axis=0)

    cfg_ov = _head_cfg(
        metal_head_model="drude",
        omega_p_ev=wp_override_ev,
        kappa_bohr=kappa_override,
        analytic_sphere=True,
    )
    cfg_ref = _head_cfg(metal_head_model="drude", analytic_sphere=True)

    # Overridden via ab initio S + ab initio atoms
    samps_ov_from_ab = head_samples_from_s(
        s_with_ab_d, omegas, wfn=wfn, meta=meta, config=cfg_ov,
        static_kappa2_bohr2=kappa2_tf, intraband=atoms,
    )
    # Overridden via already-overridden S + overridden atoms (must match bit-for-bit / ~1e-14!)
    samps_ov_idemp = head_samples_from_s(
        s_with_ov_d, omegas, wfn=wfn, meta=meta, config=cfg_ov,
        static_kappa2_bohr2=kappa_override ** 2, intraband=atoms_ov,
    )
    # Explicit reference with no deck override, passing D_ov and kappa_override^2 directly
    samps_ref = head_samples_from_s(
        s_with_ov_d, omegas, wfn=wfn, meta=meta, config=cfg_ref,
        static_kappa2_bohr2=kappa_override ** 2, intraband=atoms_ov,
    )
    for idx in (0, 1):
        assert samps_ov_from_ab[idx].wcoul0 == pytest.approx(samps_ref[idx].wcoul0, rel=1e-13)
        assert samps_ov_idemp[idx].wcoul0 == pytest.approx(samps_ref[idx].wcoul0, rel=1e-14)
        np.testing.assert_allclose(samps_ov_from_ab[idx].S_cart, samps_ref[idx].S_cart, rtol=1e-13, atol=1e-14)

    # Check static Schur bypass in iteration_head_sample_terms:
    # W_body_gamma folds S_eff(0) cleanly, while static_kappa2 becomes exact kappa_override^2
    # without calling _fold_static_kappa2 (even if static_Y_x / static_Z_y would otherwise fold it).
    mesh = _mesh_1x1()
    mu = 4
    rng = np.random.default_rng(7)
    y_wing = 0.05 * (rng.normal(size=(2, 3, mu)) + 1j * rng.normal(size=(2, 3, mu)))
    z_wing = np.conj(np.swapaxes(y_wing, 1, 2))
    v_mat = np.eye(mu) * 4.0
    a_fs = rng.normal(size=(mu, 2))
    chi_fs = -0.1 * (a_fs @ a_fs.T)
    w_inter = np.linalg.inv(np.linalg.inv(v_mat) + 0.02 * np.eye(mu))
    resp = SimpleNamespace(
        omegas=omegas,
        S_direct=jnp.asarray(s_with_ov_d),
        Y_x=jnp.asarray(y_wing),
        Z_y=jnp.asarray(z_wing),
        fold_scale=None,
        static_kappa2_bohr2=kappa2_tf,
        static_Y_x=None,  # would raise if _fold_static_kappa2 were called!
        static_Z_y=None,
        static_chi_fs=jnp.asarray(chi_fs[None], dtype=jnp.complex128),
        drude_tensor=d_ov,
        fermi_surface=atoms_ov,
        drude_omega_p_override_ev=wp_override_ev,
        static_kappa_override_bohr=kappa_override,
    )
    meta_fold = SimpleNamespace(
        sys_dim=3, nk_tot=64, n_rmu=mu, mu_solve_extent=mu, mu_basis=None,
        nspinor_wfnfile=1, nspin=1, cell_volume=512.0,
    )
    term0 = iteration_head_sample_terms(
        resp, 0, jnp.asarray(w_inter, dtype=jnp.complex128),
        meta=meta_fold, config=cfg_ov, mesh=mesh,
    )
    assert term0["static_row"]
    assert term0["static_kappa2"] == pytest.approx(kappa_override ** 2, rel=1e-15)
    # Interband S_eff(0) still receives the microscopic local-field fold (differs from S_direct[0])
    assert np.max(np.abs(np.asarray(term0["S_effective"]) - s_inter_0)) > 1e-6

    # Check metal_head_summary clearly tags deck overrides
    occ_state = SimpleNamespace(smearing_family="fd", mu_ry=0.25, occ_hash="abc123")
    summary = metal_head_summary(resp, occ_state)
    assert "9.2500 eV (isotropic deck override)" in summary
    assert "kappa_TF = 1.1500 bohr^-1, deck override" in summary


# ---------------------------------------------------------------------------
# 3. Anisotropic Lindhard physics: limits, Landau continuum, passivity, fit
# ---------------------------------------------------------------------------

def test_anisotropic_lindhard_exact_limits_landau_continuum_and_passivity():
    """Verify exact TF limit, high-z Drude limit, Landau damping, passivity, and LF rescaling."""
    from gw.fermi_surface import _intraband_blocks, rescale_intraband_atoms, scalar_lindhard_chi_rows

    atoms, kappa2_tf, d_ab = _synthetic_metal_atoms(anisotropic=True)
    f_lf = 0.72
    kappa2_eff = f_lf * kappa2_tf
    w_eff, u_eff = rescale_intraband_atoms(atoms, target_kappa2_bohr2=kappa2_eff)
    assert float(np.sum(w_eff)) == pytest.approx(kappa2_eff / (8.0 * np.pi), rel=1e-13)
    np.testing.assert_allclose(
        np.einsum("s,sa,sb->ab", w_eff, u_eff, u_eff), np.real(d_ab), rtol=1e-12, atol=1e-14
    )
    wb, ub = _intraband_blocks(w_eff, u_eff)
    wb_j, ub_j = jnp.asarray(wb), jnp.asarray(ub)

    q_pts = np.array([
        [0.08, 0.00, 0.00],
        [0.00, 0.07, 0.05],
        [0.04, -0.06, 0.03],
    ], dtype=np.float64)
    q_j = jnp.asarray(q_pts)

    # (a) Static limit z -> 0 at fixed q: chi_intra -> -kappa_eff^2 / (8 pi)
    z_tiny = np.array([1.0e-7j], dtype=np.complex128)
    chi_static = np.asarray(scalar_lindhard_chi_rows(q_j, z_tiny * z_tiny, wb_j, ub_j))[0]
    np.testing.assert_allclose(chi_static, -kappa2_eff / (8.0 * np.pi), rtol=1e-8, atol=1e-12)

    # (b) High-frequency Drude limit |z| >> q v_F: chi_intra -> q.D.q / z^2 to O((q v_F / z)^4)
    z_hi = np.array([50.0 + 10.0j, 80.0j], dtype=np.complex128)
    chi_hi = np.asarray(scalar_lindhard_chi_rows(q_j, z_hi * z_hi, wb_j, ub_j))
    qDq = np.einsum("qa,ab,qb->q", q_pts, np.real(d_ab), q_pts)
    for iz, z in enumerate(z_hi):
        drude_lim = qDq / (z * z)
        np.testing.assert_allclose(chi_hi[iz], drude_lim, rtol=1e-5)

    # (c) Landau particle-hole continuum: Im chi < 0 for 0 < Re z < max |q.u_s|, Im z > 0
    max_qu = np.max(np.abs(q_pts @ u_eff.T), axis=1)
    z_landau = np.array([0.4 * float(np.min(max_qu)) + 0.005j], dtype=np.complex128)
    chi_landau = np.asarray(scalar_lindhard_chi_rows(q_j, z_landau * z_landau, wb_j, ub_j))[0]
    assert np.all(np.imag(chi_landau) < -1e-4)

    # (d) Imaginary axis: strictly real and in [-kappa_eff^2/(8 pi), 0)
    z_im = 1j * np.array([0.01, 0.05, 0.2, 1.0, 5.0], dtype=np.complex128)
    chi_im = np.asarray(scalar_lindhard_chi_rows(q_j, z_im * z_im, wb_j, ub_j))
    assert np.max(np.abs(np.imag(chi_im))) < 1e-15
    assert np.all(np.real(chi_im) < 0.0)
    assert np.all(np.real(chi_im) >= -kappa2_eff / (8.0 * np.pi) - 1e-14)

    # (e) Passivity in Quadrant I with Fermi-liquid memory damping (gamma0 > 0)
    from gw.qsgw_head import drude_memory_damping
    cfg_damped = _head_cfg(metal_head_model="lindhard", gamma0_ev=0.5, gamma_width_ev=1.5)
    z_q1 = np.array([0.03 + 0.02j, 0.15 + 0.05j, 0.8 + 0.2j], dtype=np.complex128)
    z_eff2 = np.asarray([z * z / (1.0 - drude_memory_damping(z, cfg_damped)) for z in z_q1])
    chi_q1 = np.asarray(scalar_lindhard_chi_rows(q_j, z_eff2, wb_j, ub_j))
    assert np.all(np.imag(chi_q1) < 0.0)


@pytest.mark.parametrize("analytic_sphere", [False, True])
def test_lindhard_head_samples_no_double_count_m1_and_pole_fit(analytic_sphere, monkeypatch):
    """End-to-end Lindhard head_samples_from_s: no D/z^2 double-counting, finite Drude M1, clean fit."""
    from gw import head_correction as hc_mod
    from gw.head_fit import double_parallel_grid, fit_head_samples
    from gw.qsgw_head import head_moment_m1, head_quadrature_rule, head_samples_from_s

    _orig_screened = hc_mod.compute_q0_averages_screened
    monkeypatch.setattr(
        hc_mod,
        "compute_q0_averages_screened",
        lambda *a, **kw: _orig_screened(*a, nsamples=2**12, qmc_reps=4, **kw),
    )

    atoms, kappa2_tf, d_ab = _synthetic_metal_atoms(anisotropic=False)
    wfn, meta = _mock_wfn_meta(a=8.0, kgrid=(8, 8, 8))
    f_lf = 0.85
    kappa2_eff = f_lf * kappa2_tf

    # Realistic multi-pole metallic interband S_inter(z)
    inter_poles = ((0.25, -0.08), (0.55, -0.05), (0.95, -0.03), (1.6, -0.02), (2.5, -0.01))

    def s_inter(z):
        val = sum(s0 * (w * w) / (w * w - z * z) for w, s0 in inter_poles)
        return val * np.eye(3, dtype=np.complex128)

    z_fit = double_parallel_grid(8, 3.0, material_class="metal", alpha=2, energy_unit="Ry")
    xi_q, _ = head_quadrature_rule()
    z_all = np.concatenate([z_fit, 1j * xi_q])
    is_static = np.abs(z_all - z_fit[0]) < 1e-12

    # Build S_cart_omega as produced by head_s_tensor_sharded (interband + D/z^2 on dynamic rows)
    s_all = np.stack([
        s_inter(0.0j) if st else (s_inter(z) + d_ab / (z * z))
        for z, st in zip(z_all, is_static)
    ], axis=0)

    cfg_drude = _head_cfg(metal_head_model="drude", analytic_sphere=analytic_sphere)
    cfg_lind = _head_cfg(metal_head_model="lindhard", analytic_sphere=analytic_sphere)

    samps_d = head_samples_from_s(
        s_all, z_all, wfn=wfn, meta=meta, config=cfg_drude,
        static_kappa2_bohr2=kappa2_eff, intraband=atoms,
    )
    samps_l = head_samples_from_s(
        s_all, z_all, wfn=wfn, meta=meta, config=cfg_lind,
        static_kappa2_bohr2=kappa2_eff, intraband=atoms,
    )

    # Static TF row must match identically
    assert samps_l[0].wcoul0 == pytest.approx(samps_d[0].wcoul0, rel=1e-13)
    # S_cart on dynamic Lindhard rows has D/z^2 removed (no double-counting!)
    np.testing.assert_allclose(samps_l[1].S_cart, s_inter(z_all[1]), rtol=1e-13, atol=1e-14)
    # High-frequency node (largest |z| >> q v_F) agrees closely with Drude (zero double-counting!)
    hi_idx = int(np.argmax(np.abs(z_all)))
    wc_d_hi = samps_d[hi_idx].wcoul0 - samps_d[hi_idx].vc0
    wc_l_hi = samps_l[hi_idx].wcoul0 - samps_l[hi_idx].vc0
    assert abs(wc_l_hi - wc_d_hi) / max(abs(wc_d_hi), 1e-30) < 1e-4

    # Moment M_1 under Lindhard uses companion Drude quadrature rows -> finite & exact match to Drude M_1
    m1_d = head_moment_m1(samps_d, z_all, metal=True)
    m1_l = head_moment_m1(samps_l, z_all, metal=True)
    assert np.isfinite(m1_l.real) and m1_l.real > 0.0
    assert m1_l == pytest.approx(m1_d, rel=1e-12)

    # fit_head_samples converges cleanly on Lindhard fit nodes with pinned static TF & M_1
    fit_l = fit_head_samples(
        samps_l[:len(z_fit)], z_fit, 8, model="qsgw_schur_loewner",
        solve="loewner", moment_m1=m1_l,
    )
    assert fit_l["provenance"]["n_valid"] >= 4
    assert np.all(np.real(fit_l["Omega_p"]) > 0.0)
    assert np.all(np.imag(fit_l["Omega_p"]) <= 1e-12)
    assert fit_l["diagnostics"]["fit_max_abs_residual"] < 5e-2
    # Exact static pin and exact M_1 pin
    om, bp = fit_l["Omega_p"], fit_l["B_p"]
    m1_fit = np.sum(bp / (om * om))
    assert m1_fit == pytest.approx(m1_l, rel=1e-10)
    wc0_fit = np.sum(2.0 * om * bp / (z_fit[0] ** 2 - om ** 2))
    wc0_target = samps_l[0].wcoul0 - samps_l[0].vc0
    assert wc0_fit == pytest.approx(wc0_target, rel=1e-10)


# ---------------------------------------------------------------------------
# 4. Metallic METHOD log, HL-PPM title fix, and FFI dense_la route filter
# ---------------------------------------------------------------------------

def test_metallic_method_q0_head_lines_width_and_overrides(tmp_path):
    """Metallic METHOD q->0 head formats Greek Unicode <= 92 cols; insulator stays unchanged."""
    from common import report_blocks as blocks
    from gw.production_report import GWProductionReport, method_rows, parameter_rows

    def _mk_cfg(*, metal_head_model="drude", wp_ov=None, kp_ov=None, gamma0=0.0, onebody="onebody.h5"):
        raw = set()
        if wp_ov is not None:
            raw.add("metal_drude_omega_p_ev")
        if kp_ov is not None:
            raw.add("metal_thomas_fermi_kappa_bohr")
        if metal_head_model != "drude":
            raw.add("metal_head_model")
        return SimpleNamespace(
            compute_mode=SimpleNamespace(value="tangential", needs_screening=True, is_dynamic=True),
            qp_solver=SimpleNamespace(value="one_shot_dft"),
            screening=SimpleNamespace(
                diagrams=SimpleNamespace(value="w_rpa"), source="compute",
                minimax_target_error=1e-6, minimax_max_nodes=64,
            ),
            head=SimpleNamespace(
                correction=SimpleNamespace(value="full"),
                wcoul0_source="s_tensor", dense_file="", head_minibz_average=False,
                mc_average_vcoul_body=True, mc_average_placement="off",
                vhead=None, whead_0freq=None, whead_imfreq=None,
                metal_head_model=metal_head_model,
                metal_drude_omega_p_ev=wp_ov,
                metal_thomas_fermi_kappa_bohr=kp_ov,
                drude_gamma0_ev=gamma0,
                drude_gamma_width_ev=1.0,
            ),
            sigma=SimpleNamespace(frequency_integration="pole_model", regularization_ev=0.25, quadrature_eps=1e-4),
            mpa=SimpleNamespace(n_poles=8),
            ppm=SimpleNamespace(omega_p=1.0),
            sys_dim=3, bispinor=False, restart=False,
            paths=SimpleNamespace(hubbard_input=None, onebody_file=onebody, dipole_file="", kin_ion_file=""),
            write_restart_tensors=False,
            raw_input_keys=frozenset(raw),
            density_self_consistent=False,
            backend=SimpleNamespace(zeta_rcond=1e-8),
            memory=None,
        )

    # Default metal Drude
    cfg_d = _mk_cfg()
    m_d = dict(method_rows(cfg_d, material_class="metal"))
    q0_d = m_d["q->0 head"]
    assert "χ_head(q,ω) = χ_inter(q,ω) + χ_intra(q,ω)" in q0_d
    assert "interband: χ⁰ head & wings (onebody.h5) + W_body(Γ,ω)" in q0_d
    assert "intraband: Thomas-Fermi (ω→0) ↔ Drude (q→0)" in q0_d

    # Metal Lindhard with overrides
    cfg_l = _mk_cfg(metal_head_model="lindhard", wp_ov=6.05, kp_ov=0.8)
    m_l = dict(method_rows(cfg_l, material_class="metal"))
    q0_l = m_l["q->0 head"]
    assert "anisotropic Lindhard (q→0)" in q0_l
    assert "ω_p=6.05 eV" in q0_l
    assert "κ_TF=0.8 bohr⁻¹" in q0_l

    # PARAMETERS rows show active overrides
    p_rows = {r.name: (r.value, r.source) for r in parameter_rows(cfg_l, compact=True)}
    assert p_rows["metal head model"] == ("lindhard", "deck")
    assert "6.05 eV (deck override)" in p_rows["metal omega_p"][0]
    assert "0.8 bohr^-1 (deck override)" in p_rows["metal kappa_TF"][0]

    # Rendered via GWProductionReport.settings_block stays strictly <= 92 columns
    out = tmp_path / "gw_metal.out"
    rt = SimpleNamespace(process_index=0, facts={"backend": "cpu"})
    rep = GWProductionReport(str(out), runtime=rt, debug=False, stdout=lambda *_: None)
    rep.settings_block(config=cfg_l, n_mu=64, n_q_irr=4, processes=1, material_class="metal")
    rep.close()
    rendered = out.read_text(encoding="utf-8").splitlines()
    assert all(len(ln) <= blocks.WIDTH for ln in rendered), [ln for ln in rendered if len(ln) > blocks.WIDTH]

    # Insulator q->0 head output stays unchanged
    m_ins = dict(method_rows(cfg_d, material_class="insulator"))
    assert "χ_head(ω) = χ⁰_head(ω) + χ⁰_wing(ω) W_body(Γ,ω) χ⁰_wing(ω)" in m_ins["q->0 head"]
    assert "χ_intra" not in m_ins["q->0 head"]


def test_hl_ppm_title_no_double_gerund_and_ffi_routes_rejects_mem_tokens():
    """HL-PPM title drops 'Building' double gerund; _format_ffi_routes_value rejects first/batch_reshard."""
    from common import report_blocks as blocks
    from gw import hl_ppm
    from gw.production_report import _format_ffi_routes_value, runtime_health_lines

    src = inspect.getsource(hl_ppm)
    assert 'title="W(q, omega) via HL-PPM f-sum rule"' in src
    assert 'title="Building W(q, omega) via HL-PPM f-sum rule"' not in src

    # Generic lxkit.memory.routes() tokens must never leak into dense_la=
    noisy_mem_routes = [
        {"site": "zeta_fit.first", "route": "first", "reason": "fits"},
        {"site": "distrib_la (4, 128, 128)", "route": "batch_reshard", "reason": "local"},
        {"site": "distrib_la (4, 128, 128)", "route": "scan", "reason": "local"},
        {"site": "tangential constructor", "route": "staged", "reason": "fits"},
        {"site": "W Dyson", "route": "distributed-face", "reason": "non-distrib_la site"},
    ]
    val = _format_ffi_routes_value(
        platform="CUDA",
        demoted={},
        decisions=[SimpleNamespace(route="local-batch", platform="CUDA")],
        mem_routes=noisy_mem_routes,
        max_len=73,
    )
    assert "dense_la=" not in val
    assert "first" not in val
    assert "batch_reshard" not in val
    assert val == "kconv=mathdx, active_gemm=device; demotions: 0"

    # Genuine distributed dense-LA route from Plan.routing_decisions() still surfaces
    val_dist = _format_ffi_routes_value(
        platform="CUDA",
        demoted={},
        decisions=[SimpleNamespace(route="distributed-face", platform="CUDA")],
        mem_routes=noisy_mem_routes,
        max_len=73,
    )
    assert "dense_la=distributed-face" in val_dist
    assert "first" not in val_dist and "batch_reshard" not in val_dist

    # Genuine distrib_la-scoped host-staged route in mem_routes also surfaces cleanly
    val_host = _format_ffi_routes_value(
        platform="CUDA",
        demoted={},
        decisions=[],
        mem_routes=noisy_mem_routes + [
            {"site": "distrib_la (16, 4096, 4096)", "route": "host-staged-1q", "reason": "budget"},
        ],
        max_len=73,
    )
    assert "dense_la=host-staged-1q" in val_host
    assert "first" not in val_host and "batch_reshard" not in val_host

    lines = runtime_health_lines(
        [], wall=10.0, platform="CUDA",
        cache_stats={"enabled": True, "hits": 1, "compiles": 0, "keys": ["k1"], "demotions": {}},
        demotions={},
        routing_decisions=[SimpleNamespace(route="local-batch", platform="CUDA")],
        memory_routes=noisy_mem_routes,
    )
    assert all(len(ln) <= blocks.WIDTH for ln in lines)
    assert all("first" not in ln and "batch_reshard" not in ln for ln in lines)
