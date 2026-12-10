"""Unit tests for unified ``lorrax.toml`` BerkeleyGW-aligned input decks across all drivers."""
from __future__ import annotations

import types

import pytest

from common.deck_toml import (
    RY_TO_EV,
    deck_display_rows,
    is_toml_deck,
    migrate_ini_to_toml,
)
from gw.gw_config import (
    ComputeMode,
    HeadCorrection,
    LorraxConfig,
    QPSolver,
    read_lorrax_input,
    resolve_band_request,
)


def test_lorrax_toml_gw_bse_bands_full_pipeline(tmp_path):
    """One minimal lorrax.toml parses cleanly across GW, BSE, bands, NSCF, downfold, epsmat."""
    # Stage sibling files for auto-discovery checks
    (tmp_path / "WFN.h5").write_bytes(b"stub")
    (tmp_path / "centroids_frac_1200.txt").write_text("0.0 0.0 0.0\n")
    (tmp_path / "dipole.h5").write_bytes(b"stub")
    (tmp_path / "eqp1.dat").write_text("0 0 0 1\n1 1 0.0 0.5\n")
    (tmp_path / "QE.save").mkdir()

    deck = tmp_path / "lorrax.toml"
    deck.write_text(
        """
[system]
coulomb_truncation = "slab"
kgrid              = [8, 8, 1]
pseudo_dir         = "upfs"

[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"
number_bands         = 400
nval                 = 16
ncond                = 16
sigma_omega_range    = [-8.0, 8.0]
broadening           = 0.25
band_extrapolation   = true
head_correction      = "auto"
restart              = "auto"

[centroids]
n_centroids = "auto"
refine      = "coulomb"

[bands]
kpath = { points = ["G", "M", "K", "G"], n_per_segment = 12 }
eqp_corrections = "auto"
color = ["spin"]

[bse]
nval               = 6
ncond              = 8
number_eigenvalues = 12
kgrid_fine         = [16, 16, 1]
kshift_fine        = [0.5, 0.5, 0.0]
full_bse           = false
eqp_corrections    = "auto"
energy_resolution  = 0.10
broadening_type    = "gaussian"
omega_range_ev     = [0.0, 6.0, 0.01]
write_eigenvectors = true
polarization       = [1, 1, 0]
use_velocity       = true
qpath = { coords = [[0, 0, 0], [0.3333333, 0.3333333, 0]], labels = ["G", "K"], counts = [10, 1] }

[nscf]
save_dir     = "QE.save"
number_bands = 400
nosym        = false

[downfold]
output_restart = "downfolded"
n_centroids    = "auto"
tolerance_mev  = 1.0

[epsmat]
source_restart = "."
output_dir     = "eps_out"
epsmat_ecut    = 25.0
q0_vector      = [0.001, 0.0, 0.0]
"""
    )

    assert is_toml_deck(str(deck))
    params = read_lorrax_input(str(deck))
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *a: None)

    assert cfg.sys_dim == 2
    assert cfg.qp_solver is QPSolver.ONE_SHOT_DFT
    assert cfg.compute_mode is ComputeMode.TANGENTIAL
    assert cfg.nband == 400
    assert cfg.nval == 16 and cfg.ncond == 16
    assert cfg.sigma.omega_min_ev == -8.0 and cfg.sigma.omega_max_ev == 8.0
    assert cfg.sigma.regularization_ev == 0.25
    assert cfg.sigma.band_extrapolation is True
    assert cfg.head.correction is HeadCorrection.FULL
    assert cfg.restart is False  # no tmp/isdf_tensors_1200.h5 yet
    assert cfg.paths.centroids_file.endswith("centroids_frac_1200.txt")
    assert cfg._pseudo_dir == str(tmp_path / "upfs")

    # Cross-check kgrid: matching WFN passes, wrong kgrid refuses with GATE kgrid_mismatch
    good_wfn = types.SimpleNamespace(kgrid=(8, 8, 1), kgrid_shift=(0.0, 0.0, 0.0), nelec=52)
    bad_wfn = types.SimpleNamespace(kgrid=(4, 4, 1), kgrid_shift=(0.0, 0.0, 0.0), nelec=52)
    assert cfg.with_band_request(good_wfn).nval == 16
    with pytest.raises(ValueError, match="GATE kgrid_mismatch"):
        cfg.with_band_request(bad_wfn)

    # Restart = "auto" switches to True once tmp/isdf_tensors_1200.h5 exists
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp" / "isdf_tensors_1200.h5").write_bytes(b"stub")
    assert read_lorrax_input(str(deck))["restart"] is True

    # BSE keys + auto dipole + auto eqp_co_corrections routing
    from bse import bse_deck, bse_window, exciton_bands

    b_params, b_named = bse_deck.deck_params(str(deck))
    assert b_params["number_val_bands_fine"] == "6"
    assert b_params["number_cond_bands_fine"] == "8"
    assert b_params["number_eigenvalues"] == "12"
    assert b_params["write_eigenvectors"] == "12"
    assert b_params["dipole_file"] == "dipole.h5"
    assert b_params["kgrid_fine"] == "16 16 1"
    assert b_params["kgrid_fine_shift"] == "0.5 0.5 0.0"
    assert bse_deck.eqp_file(b_params, b_named, str(deck)).endswith("eqp1.dat")
    assert bse_window.deck_raw_values(str(deck))["sys_dim"] == "2"

    # exciton_bands honors [bse] qpath verbatim (10 + 1 = 11 points, NOT inflated to 16)
    n_q = exciton_bands.apply_q_per_segment(b_params, 16)
    assert n_q == 11
    assert len(b_params["kpoints_crystal_b"]["segments"]) == 2
    assert b_params["kpoints_crystal_b"]["segments"][0]["label"] == "G"

    # NSCF inherits [system] kgrid
    from psp.nscf_input import read_nscf_input

    nscf = read_nscf_input(str(deck))
    assert nscf.nbnd == 400 and nscf.kgrid == (8, 8, 1) and nscf.save_dir == str(tmp_path / "QE.save")

    # Downfold inherits [bse] nval/ncond and parent_input_file
    from gw.downfold_config import DownfoldConfig, read_downfold_input

    df_p = read_downfold_input(str(deck))
    assert df_p["bse_val_bands"] == "6" and df_p["bse_cond_bands"] == "8"
    assert df_p["mu_small"] == "auto" and df_p["downfold_tolerance_mev"] == 1.0
    df_cfg = DownfoldConfig.from_input_file(str(deck))
    assert df_cfg.bse_val_bands == 6 and df_cfg.bse_cond_bands == 8
    assert df_cfg.parent_input_file == str(deck)

    # Epsmat reads [epsmat] cleanly
    from gw.epsmat_config import EpsmatConfig

    ep_cfg = EpsmatConfig.from_input_file(str(deck))
    assert ep_cfg.epsmat_ecut == 25.0 and ep_cfg.q0_vector == (0.001, 0.0, 0.0)

    # INPUT FLAGS echo & runtime.deck_verbose work cleanly
    rows = deck_display_rows(str(deck), sections=("system", "gw"))
    assert ("coulomb_truncation", "slab") in rows
    assert ("frequency_dependence", "tangential") in rows
    import runtime
    assert runtime.deck_verbose(str(deck)) is False


def test_lorrax_toml_qsgw_metal_4c_auto_nval_and_expert(tmp_path):
    """Test QSGW + 4c metal smearing (eV->Ry), auto nval, screening=bse_ladder, and [expert]."""
    (tmp_path / "centroids_frac_800.txt").write_text("0 0 0\n")
    (tmp_path / "centroids_frac_800_current.txt").write_text("0 0 0\n")
    deck = tmp_path / "metal.toml"
    deck.write_text(
        f"""
[system]
coulomb_truncation = "none"
kgrid              = [4, 4, 4]
verbose            = true

[gw]
calculation          = "qsgw"
frequency_dependence = "tangential"
relativity           = "4c"
number_bands         = 200
ncond                = 12
broadening           = 0.25
smearing             = {0.01 * RY_TO_EV:.12f}
sc                   = {{ max_iter = 6, tol_ev = 0.005, semicore = "auto" }}

[expert]
zeta_rcond = 1.0e-7
"""
    )
    params = read_lorrax_input(str(deck))
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *a: None)
    assert cfg.qp_solver is QPSolver.SELF_CONSISTENT
    assert cfg.bispinor is True
    assert cfg.occ_smearing_width_ry == pytest.approx(0.01, rel=1e-9)
    assert cfg.sc.max_iter == 6 and cfg.sc.tol_ev == 0.005
    assert cfg.paths.centroids_file_current.endswith("centroids_frac_800_current.txt")
    assert params["zeta_rcond"] == pytest.approx(1.0e-7)
    assert "zeta_rcond" in cfg._expert_keys

    # One-shot BSE-ladder screening (w_bse) works cleanly via screening = "bse_ladder"
    ladder = tmp_path / "ladder.toml"
    ladder.write_text(
        '[system]\ncoulomb_truncation = "none"\nkgrid = [4, 4, 4]\n'
        '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
        'screening = "bse_ladder"\nnumber_bands = 100\nnval = 8\nncond = 8\n'
        'broadening = 0.25\n'
    )
    l_cfg = LorraxConfig.from_input_file(str(ladder), resolve_hardware=False, print_fn=lambda *a: None)
    assert l_cfg.screening.diagrams.value == "w_bse"

    # Auto-nval fills wfn.nelec cleanly
    wfn = types.SimpleNamespace(kgrid=(4, 4, 4), kgrid_shift=(0.0, 0.0, 0.0), nelec=36)
    resolved_cfg = cfg.with_band_request(wfn)
    assert resolved_cfg.nval == 36 and resolved_cfg.ncond == 12
    resolve_band_request(params, wfn)
    assert params["nval"] == 36 and params["ncond"] == 12

    import runtime
    assert runtime.deck_verbose(str(deck)) is True


def test_lorrax_toml_refusals_and_migration(tmp_path):
    """Unknown tables/keys refuse cleanly; ambiguous centroids refuse; INI migrates to valid TOML."""
    bad_tbl = tmp_path / "bad_tbl.toml"
    bad_tbl.write_text("[unknown_sec]\nfoo = 1\n")
    with pytest.raises(ValueError, match="GATE toml_unknown_table"):
        read_lorrax_input(str(bad_tbl))

    bad_key = tmp_path / "bad_key.toml"
    bad_key.write_text('[system]\ncoulomb_truncation = "none"\n[gw]\nmade_up = 1\n')
    with pytest.raises(ValueError, match="GATE toml_unknown_key"):
        read_lorrax_input(str(bad_key))

    # Ambiguous centroids auto-discovery refuses
    amb_dir = tmp_path / "amb"
    amb_dir.mkdir()
    (amb_dir / "centroids_frac_400.txt").write_text("0 0 0\n")
    (amb_dir / "centroids_frac_800.txt").write_text("0 0 0\n")
    amb_deck = amb_dir / "lorrax.toml"
    amb_deck.write_text('[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 60\n')
    with pytest.raises(ValueError, match="GATE centroids_ambiguous"):
        read_lorrax_input(str(amb_deck))

    # Migrate a legacy [cohsex] INI deck and re-parse as TOML
    ini = tmp_path / "legacy.in"
    ini.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = gn_ppm\n"
        "qp_solver = one_shot_dft\n"
        "number_bands = 100\n"
        "nval = 8\n"
        "ncond = 8\n"
        "sigma_omega_min_ev = -12.0\n"
        "sigma_omega_max_ev = 8.0\n"
        "sigma_regularization_ev = 0.25\n"
        "use_band_extrapolation = true\n"
        "centroids_file = centroids_frac_500.txt\n"
        "number_val_bands_fine = 4\n"
        "number_cond_bands_fine = 4\n"
        "number_eigenvalues = 10\n"
        "kgrid_fine = 8 8 8\n"
        "kgrid_fine_shift = 0.5 0.5 0.5\n"
    )
    toml_text = migrate_ini_to_toml(str(ini))
    migrated = tmp_path / "migrated.toml"
    migrated.write_text(toml_text)
    p_ini = read_lorrax_input(str(ini))
    p_toml = read_lorrax_input(str(migrated))
    for key in (
        "sys_dim", "compute_mode", "qp_solver", "number_bands", "nval", "ncond",
        "sigma_omega_min_ev", "sigma_omega_max_ev", "sigma_regularization_ev",
        "use_band_extrapolation", "centroids_file",
        "number_val_bands_fine", "number_cond_bands_fine", "number_eigenvalues",
        "kgrid_fine", "kgrid_fine_shift",
    ):
        assert p_toml[key] == p_ini[key], f"mismatch on {key}: {p_toml[key]!r} vs {p_ini[key]!r}"
