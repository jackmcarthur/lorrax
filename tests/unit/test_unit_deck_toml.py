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

[interp_points]
n_points = "auto"
refine   = "coulomb"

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
n_points       = "auto"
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
    assert params["nband"] == 400
    assert params["_restart_mode"] == "auto"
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
    from gw.restart_state import RestartMode
    assert cfg.restart is False
    assert cfg.restart_mode is RestartMode.AUTO
    assert cfg.paths.centroids_file.endswith("centroids_frac_1200.txt")
    assert cfg._pseudo_dir == str(tmp_path / "upfs")

    # Cross-check kgrid: matching WFN passes, wrong kgrid refuses with GATE kgrid_mismatch
    good_wfn = types.SimpleNamespace(kgrid=(8, 8, 1), kgrid_shift=(0.0, 0.0, 0.0), nelec=52)
    bad_wfn = types.SimpleNamespace(kgrid=(4, 4, 1), kgrid_shift=(0.0, 0.0, 0.0), nelec=52)
    assert cfg.with_band_request(good_wfn).nval == 16
    with pytest.raises(ValueError, match="GATE kgrid_mismatch"):
        cfg.with_band_request(bad_wfn)

    # Restart = "auto" passes straight through to collective rank-0 restart_state (no rank-local probe!)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp" / "isdf_tensors_1200.h5").write_bytes(b"stub")
    p_auto = read_lorrax_input(str(deck))
    assert p_auto["restart"] is False
    assert p_auto["_restart_mode"] == "auto"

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

    # Retired linalg key refuses cleanly in TOML ([expert] and [gw])
    for section in ("expert", "gw"):
        bad_la = tmp_path / f"retired_linalg_{section}.toml"
        bad_la.write_text(f'[system]\ncoulomb_truncation = "none"\n[{section}]\nlinalg = "local"\n')
        with pytest.raises(ValueError, match="linalg"):
            read_lorrax_input(str(bad_la))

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


def test_lorrax_toml_wave31_5_fixes_qe2wfn_bsemat_and_downfold_staging(tmp_path):
    """Cover Wave 31.5 TOML bug fixes, [qe2wfn], [bsemat], write_zeta_file, QSGW-hat, and TOML downfold staging."""
    import argparse

    from bse import bsemat_cli
    from common.deck_toml import (
        explicit_cli_dests,
        extract_epsmat_toml,
        extract_qe2wfn_toml,
        stage_downfold_bse_toml,
    )
    from file_io import qe2wfn
    from gw.downfold_config import (
        DownfoldConfig,
        discover_parent_input_file,
        read_parent_cohsex_section,
    )
    from gw.epsmat_config import EpsmatConfig
    from psp.nscf_input import read_nscf_input

    (tmp_path / "WFN.h5").write_bytes(b"stub")
    (tmp_path / "WFN_co.h5").write_bytes(b"stub")
    (tmp_path / "dipole.h5").write_bytes(b"stub")
    (tmp_path / "eqp1.dat").write_text("0 0 0 1\n1 1 0.0 0.5\n")
    (tmp_path / "centroids_frac_600.txt").write_text("0 0 0\n")
    (tmp_path / "calc.save").mkdir()

    # 1. screening="rpa" -> w_rpa; sigma_omega_range; write_zeta=false
    deck = tmp_path / "lorrax.toml"
    deck.write_text(
        """
[system]
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]
kshift             = [0.0, 0.0, 0.0]
wfn_file           = "WFN.h5"
verbose            = true

[qe2wfn]
save_dir    = "calc.save"
workers     = 16
verify_norm = true
copy_schema = false

[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"
screening            = "rpa"
number_bands         = 120
nval                 = 8
ncond                = 8
sigma_omega_range    = [-6.0, 6.0]
broadening           = 0.25
write_zeta           = false

[interp_points]
n_points = 600
refine   = "coulomb"
seed     = 7

[bands]
kgrid_fine  = [12, 12, 1]
kshift_fine = [0.25, 0.25, 0.0]

[bse]
nval               = 4
ncond              = 6
number_cond_bands_coarse = 12
kgrid_fine         = [18, 18, 1]
kshift_fine        = [0.5, 0.5, 0.0]
number_eigenvalues = 8
dipole_file        = "dipole.h5"
use_velocity       = false
broadening_type    = "lorentzian"

[bsemat]
wfn_co      = "WFN_co.h5"
gauge       = ["map", "identity"]
q0_body     = "dipole"
mu_small    = ["off", "auto"]
output      = "out_bsemat.h5"

[nscf]
save_dir     = "calc.save"
number_bands = 120

[downfold]
output_restart = "bse_small"
n_points       = "auto"

[epsmat]
output_dir  = "eps_out"
epsmat_ecut = 20.0
"""
    )

    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *a: None)
    assert cfg.screening.diagrams.value == "w_rpa"
    assert cfg.sigma.omega_min_ev == -6.0 and cfg.sigma.omega_max_ev == 6.0
    assert cfg.write_zeta_file is False

    # 2. [qe2wfn] extraction + CLI > [qe2wfn] > [system] precedence (zero JAX)
    q_tbl = extract_qe2wfn_toml(str(deck))
    assert q_tbl["save_dir"] == str(tmp_path / "calc.save")
    assert q_tbl["out"] == str(tmp_path / "WFN.h5")
    assert q_tbl["kgrid"] == [6, 6, 1]
    assert q_tbl["workers"] == 16 and q_tbl["copy_schema"] is False
    q_args = qe2wfn.resolve_qe2wfn_args(qe2wfn.build_parser(), ["-i", str(deck)])
    assert q_args.workers == 16 and q_args.copy_schema is False and q_args.verify_norm is True
    q_override = qe2wfn.resolve_qe2wfn_args(
        qe2wfn.build_parser(), ["-i", str(deck), "--workers", "1", "--copy-schema"]
    )
    assert q_override.workers == 1 and q_override.copy_schema is True

    # 3. [bsemat] inherits [bse] nval/ncond and CLI overrides [bsemat]
    bp = bsemat_cli.build_parser()
    b_argv = ["-i", str(deck)]
    ba = bp.parse_args(b_argv)
    bsemat_cli.kernel_settings(bp, ba, b_argv)
    assert ba.wfn_co == str(tmp_path / "WFN_co.h5")
    assert ba.n_val == 4 and ba.n_cond == 6
    assert ba.gauge == ["map", "identity"] and ba.q0_body == ["dipole"]
    assert ba.mu_small == ["off", "auto"]
    combos = bsemat_cli.file_combinations(bp, ba)
    assert len(combos) == 4
    b_argv_cli = ["-i", str(deck), "--gauge", "identity", "--mu-small", "off"]
    ba_cli = bp.parse_args(b_argv_cli)
    bsemat_cli.kernel_settings(bp, ba_cli, b_argv_cli)
    assert ba_cli.gauge == ["identity"] and ba_cli.mu_small == ["off"]

    # 4. [epsmat] defaults source_restart="." and inherits [system] verbose=true
    ep_raw = extract_epsmat_toml(str(deck))
    assert ep_raw["source_restart"] == "." and ep_raw["verbose"] is True
    ep_cfg = EpsmatConfig.from_input_file(str(deck))
    assert ep_cfg.source_restart == str(tmp_path)

    # 5. [nscf] ignores [system] kshift cleanly; explicit [nscf] kshift refuses
    nscf = read_nscf_input(str(deck))
    assert nscf.kgrid == (6, 6, 1)
    bad_nscf = tmp_path / "bad_nscf.toml"
    bad_nscf.write_text('[nscf]\nsave_dir = "calc.save"\nkgrid = [2, 2, 2]\nkshift = [0.5, 0.5, 0.5]\nnbnd = 20\n')
    with pytest.raises(ValueError, match="GATE toml_unsupported_key"):
        read_nscf_input(str(bad_nscf))

    # 6. [bands] kgrid_fine wins in htransform even when [bse] coexists (Bug #8);
    #    omitted [bands] eqp_corrections defaults to "auto" and picks up eqp1.dat.
    from bandstructure.htransform import _load_htransform_deck
    ht_args = argparse.Namespace(
        input=str(deck), eqp_file=None, qp_rotations=None, color=None, velocity=None
    )
    ht_params = _load_htransform_deck(ht_args, str(tmp_path))
    assert ht_params["kgrid_fine"] == "12 12 1"
    assert ht_params["get_centroids_fi"] is True
    assert ht_params["_toml_bands"]["eqp_corrections"] == "auto"
    assert ht_args.eqp_file == "eqp1.dat"

    # 7. [centroids] explicit CLI flags beat [centroids] even when equal to parser default (Bug #10)
    from centroid import kmeans_cli
    kp = kmeans_cli.build_parser()
    k_argv = ["-i", str(deck), "--refine", "auto", "--seed", "0"]
    ka = kp.parse_args(k_argv)
    ka._explicit_cli_dests = explicit_cli_dests(kp, k_argv)
    kmeans_cli._resolve_deck(ka)
    assert ka.refine == "auto" and ka.seed == 0 and ka.n_centroids == 600

    # 8. Downfold TOML discovery, parent section, and TOML staging (Bug #11)
    assert discover_parent_input_file(str(tmp_path)) == str(deck)
    psec = read_parent_cohsex_section(str(deck))
    assert psec is not None and psec["compute_mode"] == "tangential"
    df_cfg = DownfoldConfig.from_input_file(str(deck))
    assert df_cfg.verbose is True
    win = types.SimpleNamespace(symmetric=True, left=(10, 18))
    staged_toml = stage_downfold_bse_toml(
        str(deck),
        str(tmp_path / "bse_small" / "tmp" / "centroids_frac_128_downfold.txt"),
        default_parent_present={"WFN.h5": True, "dipole.h5": True, "kin_ion.h5": False},
        window=win,
        n_occ=14,
    )
    child_deck = tmp_path / "child_lorrax.toml"
    child_deck.write_text(staged_toml)
    child_params = read_lorrax_input(str(child_deck))
    assert child_params["number_val_bands_fine"] == "4"
    assert child_params["number_cond_bands_fine"] == "4"
    # kgrid_fine is set, so number_cond_bands_coarse preserves H-transform guard bands (12)
    assert child_params["number_cond_bands_coarse"] == "12"
    assert child_params["centroids_file"].endswith("centroids_frac_128_downfold.txt")

    # 9. Refusals: head_correction="direct", [gw] dipole_file, [bse] downfold_file, and QSGW-hat gates
    for fname, body, match in (
        ("bad_hc.toml", '[system]\ncoulomb_truncation="none"\n[gw]\nhead_correction="direct"\n', "GATE toml_invalid_value"),
        ("bad_dip.toml", '[system]\ncoulomb_truncation="none"\n[gw]\ndipole_file="dipole.h5"\n', "GATE toml_unknown_key"),
        ("bad_df.toml", '[system]\ncoulomb_truncation="none"\n[bse]\ndownfold_file="x.h5"\n', "GATE toml_unknown_key"),
    ):
        p = tmp_path / fname
        p.write_text(body)
        with pytest.raises(ValueError, match=match):
            read_lorrax_input(str(p))

    # QSGW + screening="bse_ladder" passes under tangential with default sc.head_update, refuses mpa
    qsgw_hat = tmp_path / "qsgw_hat.toml"
    qsgw_hat.write_text(
        '[system]\ncoulomb_truncation="none"\nkgrid=[2, 2, 2]\n'
        '[gw]\ncalculation="qsgw"\nfrequency_dependence="tangential"\n'
        'screening="bse_ladder"\nnumber_bands=40\nnval=4\nncond=4\nbroadening=0.25\n'
        'sc={ head_update = "berry" }\n'
    )
    qh_cfg = LorraxConfig.from_input_file(str(qsgw_hat), resolve_hardware=False, print_fn=lambda *a: None)
    assert qh_cfg.qp_solver is QPSolver.SELF_CONSISTENT
    assert qh_cfg.screening.diagrams.value == "w_bse"

    qsgw_hat_mpa = tmp_path / "qsgw_hat_mpa.toml"
    qsgw_hat_mpa.write_text(
        '[system]\ncoulomb_truncation="none"\nkgrid=[2, 2, 2]\n'
        '[gw]\ncalculation="qsgw"\nfrequency_dependence="mpa"\n'
        'screening="bse_ladder"\nnumber_bands=40\nnval=4\nncond=4\n'
    )
    with pytest.raises(ValueError, match="GATE mpa_removed"):
        LorraxConfig.from_input_file(str(qsgw_hat_mpa), resolve_hardware=False, print_fn=lambda *a: None)

    # 10. migrate_ini_to_toml preserves broadening_type, use_velocity, dipole_file, write_zeta_file (Bug #6)
    ini_bse = tmp_path / "legacy_bse.in"
    ini_bse.write_text(
        "[cohsex]\n"
        "sys_dim = 2\n"
        "number_bands = 80\n"
        "nval = 4\n"
        "ncond = 4\n"
        "write_zeta_file = false\n"
        "lorentzian_broadening = true\n"
        "use_momentum = true\n"
        "dipole_file = my_dipole.h5\n"
    )
    mig_text = migrate_ini_to_toml(str(ini_bse))
    assert "write_zeta" in mig_text and "false" in mig_text
    assert 'broadening_type    = "lorentzian"' in mig_text
    assert "use_velocity       = false" in mig_text
    assert 'dipole_file        = "my_dipole.h5"' in mig_text
    mig_path = tmp_path / "migrated_bse.toml"
    mig_path.write_text(mig_text)
    mig_p = read_lorrax_input(str(mig_path))
    assert mig_p["write_zeta_file"] is False
    assert str(mig_p["lorentzian_broadening"]).lower() == "true"
    assert str(mig_p["use_momentum"]).lower() == "true"
    assert mig_p["dipole_file"] == "my_dipole.h5"


def test_lorrax_in_toml_detection_eqp_tolerance_and_metal_smearing_message(tmp_path, monkeypatch):
    """1.0 contract: lorrax.in parses as TOML everywhere, eqp_tolerance validates & forwards, metal smearing guides eV/K."""
    from bse import bse_deck, bse_window, bsemat_cli
    from centroid import kmeans_cli
    from common.deck_toml import explicit_cli_dests
    from file_io import qe2wfn
    from gw.downfold_config import DownfoldConfig
    from gw.epsmat_config import EpsmatConfig
    from gw.gw_config import (
        ComputeMode,
        HeadCorrection,
        ScreeningDiagrams,
        validate_material_inputs,
    )
    from gw.production_report import deck_flags
    from psp.nscf_input import read_nscf_input

    # 1. lorrax.in (TOML syntax in a .in file) works seamlessly across all drivers
    (tmp_path / "WFN.h5").write_bytes(b"stub")
    (tmp_path / "WFN_co.h5").write_bytes(b"stub")
    (tmp_path / "interp_points.dat").write_text("0 0 0\n", encoding="utf-8")
    (tmp_path / "si.save").mkdir()

    deck_in = tmp_path / "lorrax.in"
    deck_in.write_text(
        """
[system]
coulomb_truncation = "none"
kgrid = [4, 4, 4]

[qe2wfn]
save_dir = "si.save"
workers = 4

[gw]
calculation = "g0w0"
frequency_dependence = "tangential"
number_bands = 80
nval = 4
ncond = 4
eqp_tolerance = 2.5

[interp_points]
n_points = "auto"
refine = "coulomb"
seed = 11

[bse]
nval = 4
ncond = 4

[bsemat]
wfn_co = "WFN_co.h5"

[nscf]
save_dir = "si.save"
number_bands = 80

[downfold]
output_restart = "df_out"
n_points = "auto"

[epsmat]
output_dir = "eps_out"
epsmat_ecut = 20.0
""",
        encoding="utf-8",
    )

    assert is_toml_deck(str(deck_in)) is True
    cfg = LorraxConfig.from_input_file(str(deck_in), resolve_hardware=False, print_fn=lambda *a: None)
    assert cfg.sys_dim == 3 and cfg.nband == 80
    b_params, _ = bse_deck.deck_params(str(deck_in))
    assert b_params["number_val_bands_fine"] == "4"
    assert bse_window.deck_raw_values(str(deck_in))["sys_dim"] == "3"
    assert read_nscf_input(str(deck_in)).nbnd == 80
    assert DownfoldConfig.from_input_file(str(deck_in)).bse_val_bands == 4
    assert EpsmatConfig.from_input_file(str(deck_in)).epsmat_ecut == 20.0
    q_args = qe2wfn.resolve_qe2wfn_args(qe2wfn.build_parser(), ["-i", str(deck_in)])
    assert q_args.save_dir == str(tmp_path / "si.save") and q_args.workers == 4
    bp = bsemat_cli.build_parser()
    ba = bp.parse_args(["-i", str(deck_in)])
    bsemat_cli.kernel_settings(bp, ba, ["-i", str(deck_in)])
    assert ba.wfn_co == str(tmp_path / "WFN_co.h5")
    assert ("coulomb_truncation", "none") in deck_flags(str(deck_in))

    # 2. Pure numeric/boolean TOML in .in (no quoted strings, no lists) still detects as TOML
    no_quotes = tmp_path / "numeric_only.in"
    no_quotes.write_text("[gw]\nnumber_bands = 64\nnval = 4\nncond = 4\neqp_tolerance = 3.25\n", encoding="utf-8")
    assert is_toml_deck(str(no_quotes)) is True
    assert is_toml_deck(str(no_quotes), no_quotes.read_text(encoding="utf-8")) is True

    # 3. Legacy [cohsex] INI (even all-numeric valid TOML) & unquoted INI sections still detect as INI
    for fname, body in (
        ("legacy_cohsex.in", "[cohsex]\nsys_dim = 3\nnumber_bands = 100\n"),
        ("legacy_upper.in", "  [COHSEX]  \nsys_dim = 3\n"),
        ("legacy_gw.in", "[gw]\nwfn_file = WFN.h5\n"),
        ("legacy_nscf.in", "[nscf]\nsave_dir = si.save\nkgrid = 4 4 4\nnbnd = 80\n"),
        ("legacy_df.in", "[downfold]\nsource_restart = .\noutput_restart = out\n"),
        ("legacy_eps.in", "[epsmat]\nsource_restart = .\nparent_input_file = gw.in\noutput_dir = out\n"),
    ):
        p = tmp_path / fname
        p.write_text(body, encoding="utf-8")
        assert is_toml_deck(str(p)) is False, f"{fname} should parse as legacy INI"
    assert is_toml_deck(str(tmp_path / "does_not_exist.in")) is False
    assert read_lorrax_input(str(tmp_path / "legacy_cohsex.in"))["sys_dim"] == 3

    # 4. eqp_tolerance accepted in [gw] and [interp_points] for continuous floats in [1.0, 10.0]
    for sec, val in (
        ("gw", 1.0),
        ("gw", 2.75),
        ("gw", 10.0),
        ("interp_points", 1.5),
        ("interp_points", 8.25),
    ):
        p = tmp_path / f"ptol_{sec}_{val}.in"
        extra = f"\n[{sec}]\neqp_tolerance = {val}\n" if sec != "gw" else ""
        gw_extra = f"eqp_tolerance = {val}\n" if sec == "gw" else ""
        p.write_text(
            f'[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 40\nncond = 4\n{gw_extra}{extra}',
            encoding="utf-8",
        )
        parsed = read_lorrax_input(str(p))
        assert parsed["_toml_centroids"]["eqp_tolerance"] == pytest.approx(val)
        assert parsed["_toml_centroids"]["tolerance"] == pytest.approx(val)

    # Matching [gw] and [interp_points] eqp_tolerance passes; conflicting values refuse with GATE toml_duplicate_key
    match_p = tmp_path / "ptol_match.in"
    match_p.write_text(
        '[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 40\nncond = 4\neqp_tolerance = 2.0\n'
        '[interp_points]\neqp_tolerance = 2.0\n',
        encoding="utf-8",
    )
    assert read_lorrax_input(str(match_p))["_toml_centroids"]["eqp_tolerance"] == pytest.approx(2.0)

    conflict_p = tmp_path / "ptol_conflict.in"
    conflict_p.write_text(
        '[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 40\nncond = 4\neqp_tolerance = 2.0\n'
        '[interp_points]\neqp_tolerance = 4.0\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE toml_duplicate_key"):
        read_lorrax_input(str(conflict_p))

    # Out-of-range (< 1.0 or > 10.0) and non-numeric values reject immediately in deck_toml
    for sec, bad_lit in (
        ("gw", "0.5"),
        ("gw", "0.0"),
        ("gw", "-2.0"),
        ("gw", "10.1"),
        ("gw", "20.0"),
        ("gw", "true"),
        ("interp_points", "0.99"),
        ("interp_points", "15.0"),
    ):
        p = tmp_path / f"bad_ptol_{sec}_{bad_lit}.in"
        extra = f"\n[{sec}]\neqp_tolerance = {bad_lit}\n" if sec != "gw" else ""
        gw_extra = f"eqp_tolerance = {bad_lit}\n" if sec == "gw" else ""
        p.write_text(
            f'[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 40\nncond = 4\n{gw_extra}{extra}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"GATE toml_invalid_value.*1 to 10 meV"):
            read_lorrax_input(str(p))

    # 5. kmeans_cli parser defaults (--refine auto, --refine-step face), --eqp-tolerance alias, and deck forwarding
    kp = kmeans_cli.build_parser()
    base_args = kp.parse_args([])
    assert base_args.refine == "auto"
    assert base_args.refine_step == "face"
    assert base_args.tolerance == pytest.approx(5.0)
    assert kp.parse_args(["--eqp-tolerance", "2.25"]).tolerance == pytest.approx(2.25)

    # _resolve_deck reads eqp_tolerance from [gw] / [interp_points], while explicit CLI --eqp-tolerance beats deck
    ka = kp.parse_args(["-i", str(deck_in)])
    ka._explicit_cli_dests = explicit_cli_dests(kp, ["-i", str(deck_in)])
    kmeans_cli._resolve_deck(ka)
    assert ka.tolerance == pytest.approx(2.5)
    assert ka.refine == "coulomb"
    assert ka.seed == 11

    k_cli = ["-i", str(deck_in), "--eqp-tolerance", "5.0"]
    ka_cli = kp.parse_args(k_cli)
    ka_cli._explicit_cli_dests = explicit_cli_dests(kp, k_cli)
    kmeans_cli._resolve_deck(ka_cli)
    assert ka_cli.tolerance == pytest.approx(5.0)

    # run_interp_points_in_process forwards [gw] eqp_tolerance + [interp_points] refine/seed/n_points without clobbering
    captured_args: list[object] = []

    def _fake_select_with_wfn(args, wfn, wfn_path, **kw):
        captured_args.append(args)
        return types.SimpleNamespace(
            wfn=wfn, n_unique=4, lattice=(4, 4, 4), fft_grid=(4, 4, 4),
            orbit_aware=False, refine=None, refine_reason="stub", starts=(),
        )

    monkeypatch.setattr(kmeans_cli, "_select_points_with_wfn", _fake_select_with_wfn)
    monkeypatch.setattr(kmeans_cli, "_build_selection_header", lambda *a, **k: ("# hdr", None, None, None, None, None))
    monkeypatch.setattr(kmeans_cli, "_publish_selection", lambda *a, **k: None)

    kmeans_cli.run_interp_points_in_process(
        input_file=str(deck_in), output_dir=str(tmp_path), wfn=object(), mesh=None,
    )
    assert captured_args[-1].tolerance == pytest.approx(2.5)
    assert captured_args[-1].refine == "coulomb"
    assert captured_args[-1].seed == 11
    assert captured_args[-1].n_centroids == "auto"

    # Explicit [interp_points] n_points and fit_window are also honored during do_preprocessing
    custom_ip = tmp_path / "custom_ip.in"
    custom_ip.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\nnumber_bands = 80\nnval = 4\nncond = 4\n'
        '[interp_points]\nn_points = 300\neqp_tolerance = 3.5\nrefine = "none"\nseed = 19\nfit_window = "0:8,0:40"\n',
        encoding="utf-8",
    )
    kmeans_cli.run_interp_points_in_process(
        input_file=str(custom_ip), output_dir=str(tmp_path), wfn=object(), mesh=None,
    )
    assert captured_args[-1].n_centroids == 300
    assert captured_args[-1].tolerance == pytest.approx(3.5)
    assert captured_args[-1].refine == "none"
    assert captured_args[-1].seed == 19
    assert captured_args[-1].fit_window == "0:8,0:40"

    kmeans_cli.run_interp_points_in_process(
        input_file=str(deck_in), output_dir=str(tmp_path), wfn=object(), mesh=None, eqp_tolerance=1.5,
    )
    assert captured_args[-1].tolerance == pytest.approx(1.5)

    # 6. Metal smearing refusal message guides eV, Kelvin (1160 K), smearing, and legacy occ_smearing_width_ry
    metal_cfg_missing_smearing = types.SimpleNamespace(
        sys_dim=3,
        compute_mode=ComputeMode.TANGENTIAL,
        compute_mode_raw="tangential",
        head=types.SimpleNamespace(correction=HeadCorrection.FULL),
        ppm=types.SimpleNamespace(head_omega_h_ry=None),
        sc=types.SimpleNamespace(head_update="off"),
        sigma=types.SimpleNamespace(w_model="tangential"),
        screening=types.SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA),
        bispinor=False,
        bispinor_gw="off",
        occ_smearing_family=None,
        occ_smearing_width_ry=None,
        mpa=types.SimpleNamespace(metal_origin_shift_ry=None),
    )
    with pytest.raises(ValueError) as exc_info:
        validate_material_inputs(metal_cfg_missing_smearing, "metal")
    msg = str(exc_info.value)
    assert "metallic WFN occupations require" in msg
    assert "WFN.h5 does not store" in msg
    assert "Fermi-Dirac" in msg
    assert "smearing = 0.1" in msg
    assert "eV" in msg
    assert "1160 K" in msg
    assert "occ_smearing_width_ry" in msg


def test_default_auto_eqp_in_bse_and_bands_and_explicit_dft_opt_out(tmp_path):
    """#2: Omitted eqp_corrections in [bse] and [bands] defaults to auto; explicit dft/none/off/false stays DFT."""
    import argparse
    from bandstructure.htransform import _load_htransform_deck
    from bse import bse_deck

    # --- Case 1: Empty directory -> clean DFT fallback (no crash) ---
    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    deck_empty = d_empty / "lorrax.in"
    deck_empty.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "g0w0"\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\n'
        '[bands]\nkpath = ["G", "M", "K", "G"]\n',
        encoding="utf-8",
    )
    bp_e, bn_e = bse_deck.deck_params(str(deck_empty))
    assert bse_deck.eqp_file(bp_e, bn_e, str(deck_empty)) is None
    assert "qp_rotations_file" not in bn_e
    assert bp_e["_toml_bands"]["eqp_corrections"] == "auto"

    logged_e: list[str] = []
    args_e = argparse.Namespace(input=str(deck_empty), eqp_file=None, qp_rotations=None, color=None, velocity=None)
    _load_htransform_deck(args_e, str(d_empty), log=logged_e.append)
    assert args_e.eqp_file is None and args_e.qp_rotations is None
    assert any("DFT" in msg for msg in logged_e)

    # --- Case 2: G0W0 + eqp1.dat present -> auto-wired into [bse] & [bands] ---
    d_g0w0 = tmp_path / "g0w0"
    d_g0w0.mkdir()
    (d_g0w0 / "eqp1.dat").write_text("0 0 0 1\n1 1 0.0 0.5\n", encoding="utf-8")

    # Coarse BSE (no kgrid_fine) -> eqp_corrections
    deck_co = d_g0w0 / "lorrax_co.in"
    deck_co.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "g0w0"\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\n'
        '[bands]\nkpath = ["G", "M", "K", "G"]\n',
        encoding="utf-8",
    )
    bp_co, bn_co = bse_deck.deck_params(str(deck_co))
    assert "eqp_corrections" in bn_co and "eqp_co_corrections" not in bn_co
    assert bse_deck.eqp_file(bp_co, bn_co, str(deck_co)).endswith("eqp1.dat")

    # Fine BSE (kgrid_fine set) -> eqp_co_corrections
    deck_fi = d_g0w0 / "lorrax_fi.in"
    deck_fi.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "g0w0"\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\nkgrid_fine = [8, 8, 8]\n'
        '[bands]\nkpath = ["G", "M", "K", "G"]\n',
        encoding="utf-8",
    )
    bp_fi, bn_fi = bse_deck.deck_params(str(deck_fi))
    assert "eqp_co_corrections" in bn_fi and "eqp_corrections" not in bn_fi
    assert bse_deck.eqp_file(bp_fi, bn_fi, str(deck_fi)).endswith("eqp1.dat")

    # [bands] auto-discovers eqp1.dat and logs source clearly
    logged_g: list[str] = []
    args_g = argparse.Namespace(input=str(deck_co), eqp_file=None, qp_rotations=None, color=None, velocity=None)
    _load_htransform_deck(args_g, str(d_g0w0), log=logged_g.append)
    assert args_g.eqp_file == "eqp1.dat" and args_g.qp_rotations is None
    assert any("eqp1.dat" in msg for msg in logged_g)

    # [expert] explicit eqp_corrections overrides omitted [bse] auto without duplicate-key crash
    deck_exp = d_g0w0 / "lorrax_exp.in"
    deck_exp.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "g0w0"\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\n'
        '[expert]\neqp_corrections = "custom_eqp.dat"\n',
        encoding="utf-8",
    )
    bp_exp, bn_exp = bse_deck.deck_params(str(deck_exp))
    assert bse_deck.eqp_file(bp_exp, bn_exp, str(deck_exp)).endswith("custom_eqp.dat")

    # --- Case 3: QSGW + sigma_mnk.h5 present -> auto-wired into qp_rotations_file / qp_rotations ---
    d_qsgw = tmp_path / "qsgw"
    d_qsgw.mkdir()
    (d_qsgw / "sigma_mnk.h5").write_bytes(b"stub")
    (d_qsgw / "qp_wfn_rotations.h5").write_bytes(b"stub")
    (d_qsgw / "eqp1.dat").write_text("0 0 0 1\n1 1 0.0 0.5\n", encoding="utf-8")
    deck_qs = d_qsgw / "lorrax.in"
    deck_qs.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "qsgw"\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\n'
        '[bands]\nkpath = ["G", "M", "K", "G"]\n',
        encoding="utf-8",
    )
    bp_qs, bn_qs = bse_deck.deck_params(str(deck_qs))
    assert bp_qs["qp_rotations_file"] == "sigma_mnk.h5"
    assert "eqp_corrections" not in bn_qs

    logged_q: list[str] = []
    args_q = argparse.Namespace(input=str(deck_qs), eqp_file=None, qp_rotations=None, color=None, velocity=None)
    _load_htransform_deck(args_q, str(d_qsgw), log=logged_q.append)
    assert args_q.qp_rotations == "sigma_mnk.h5" and args_q.eqp_file is None
    assert any("sigma_mnk.h5" in msg for msg in logged_q)

    # --- Case 4: Explicit DFT opt-out stays DFT even when eqp1.dat + sigma_mnk.h5 exist ---
    for opt_out in ('"dft"', '"none"', '"off"', "false"):
        deck_dft = d_qsgw / f"dft_{opt_out.strip(chr(34))}.in"
        deck_dft.write_text(
            '[system]\ncoulomb_truncation = "none"\n'
            '[gw]\ncalculation = "qsgw"\nnumber_bands = 40\nnval = 4\nncond = 4\n'
            f'[bse]\nnval = 4\nncond = 4\neqp_corrections = {opt_out}\n'
            f'[bands]\nkpath = ["G", "M", "K", "G"]\neqp_corrections = {opt_out}\n',
            encoding="utf-8",
        )
        bp_d, bn_d = bse_deck.deck_params(str(deck_dft))
        assert bse_deck.eqp_file(bp_d, bn_d, str(deck_dft)) is None
        assert "qp_rotations_file" not in bn_d

        args_d = argparse.Namespace(input=str(deck_dft), eqp_file=None, qp_rotations=None, color=None, velocity=None)
        _load_htransform_deck(args_d, str(d_qsgw))
        assert args_d.eqp_file is None and args_d.qp_rotations is None

        # CLI --eqp-file still overrides [bands] eqp_corrections = "dft"
        args_cli = argparse.Namespace(
            input=str(deck_dft), eqp_file="eqp_co.dat", qp_rotations=None, color=None, velocity=None
        )
        _load_htransform_deck(args_cli, str(d_qsgw))
        assert args_cli.eqp_file == "eqp_co.dat"


def test_compact_kpath_and_qpath_syntax_and_bandstructure_header(tmp_path):
    """#4 compact kpath/qpath shorthand (labels, inline coords, kpath_points/qpath_points) & #10 bandstructure header."""
    import numpy as np
    from bse import exciton_bands
    from bandstructure.htransform import write_bands_to_file

    # 1. Label list shorthand with default 30 pts/seg + sibling qpath_points override
    d1 = tmp_path / "labels.in"
    d1.write_text(
        '[system]\ncoulomb_truncation = "slab"\n'
        '[gw]\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bands]\nkpath = ["G", "M", "K", "G"]\n'
        '[bse]\nnval = 4\nncond = 4\nqpath = ["Γ", "M", "K", "Γ"]\nqpath_points = 12\n',
        encoding="utf-8",
    )
    p1 = read_lorrax_input(str(d1))
    segs = p1["kpoints_crystal_b"]["segments"]
    assert [s["label"] for s in segs] == ["G", "M", "K", "G"]
    assert [s["n"] for s in segs] == [30, 30, 30, 1]
    assert segs[1]["k"] == pytest.approx([0.5, 0.0, 0.0])
    assert segs[2]["k"] == pytest.approx([1.0 / 3.0, 1.0 / 3.0, 0.0])

    qsegs = p1["_toml_bse_qpath"]["segments"]
    assert [s["n"] for s in qsegs] == [12, 12, 12, 1]
    assert exciton_bands.apply_q_per_segment(dict(p1), 16) == 37

    # 2. Label list with explicit kpath_points = 40
    d2 = tmp_path / "labels_pts.in"
    d2.write_text(
        '[system]\ncoulomb_truncation = "slab"\n'
        '[gw]\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bands]\nkpath = ["G", "M", "K", "A", "H", "L"]\nkpath_points = 40\n',
        encoding="utf-8",
    )
    p2 = read_lorrax_input(str(d2))
    assert [s["n"] for s in p2["kpoints_crystal_b"]["segments"]] == [40, 40, 40, 40, 40, 1]

    # 3. Compact coordinate + label list (3-, 4-, 5-element vertices + mixed label string)
    d3 = tmp_path / "coords_compact.in"
    d3.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\nnumber_bands = 40\nnval = 4\nncond = 4\n'
        '[bands]\n'
        'kpath_points = 25\n'
        'kpath = [\n'
        '  [0.5, 0.5, 0.5, "L"],\n'
        '  [0, 0, 0, "G", 50],\n'
        '  [0.25, 0.0, 0.25],\n'
        '  [0.5, 0.0, 0.5, "X"],\n'
        ']\n'
        '[bse]\nnval = 4\nncond = 4\n'
        'qpath = [\n'
        '  [0.0, 0.0, 0.0, "G", 8],\n'
        '  [0.003, 0.003, 0.0, 28],\n'
        '  [0.333333333333, 0.333333333333, 0.0, "K"],\n'
        ']\n',
        encoding="utf-8",
    )
    p3 = read_lorrax_input(str(d3))
    c3 = p3["kpoints_crystal_b"]["segments"]
    assert c3 == [
        {"k": [0.5, 0.5, 0.5], "n": 25, "label": "L"},
        {"k": [0.0, 0.0, 0.0], "n": 50, "label": "G"},
        {"k": [0.25, 0.0, 0.25], "n": 25, "label": None},
        {"k": [0.5, 0.0, 0.5], "n": 1, "label": "X"},
    ]
    q3 = p3["_toml_bse_qpath"]["segments"]
    assert [(s["n"], s["label"]) for s in q3] == [(8, "G"), (28, None), (1, "K")]
    assert exciton_bands.apply_q_per_segment(dict(p3), 16) == 37

    # 4. Ambiguous lattice-dependent labels ("X", "W") refuse with inline-coord example
    for bad_lbl in ("X", "W"):
        dbad = tmp_path / f"ambig_{bad_lbl}.in"
        dbad.write_text(
            '[system]\ncoulomb_truncation = "none"\n'
            f'[bands]\nkpath = ["G", "{bad_lbl}", "G"]\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=rf'Bravais lattice.*\[\[0\.5, 0\.0, 0\.5, "{bad_lbl}"\]'):
            read_lorrax_input(str(dbad))

    # Invalid kpath_points / qpath_points refuse cleanly
    for bad_pts in ("0", "-4", "true"):
        dbp = tmp_path / f"bad_pts_{bad_pts}.in"
        dbp.write_text(
            '[system]\ncoulomb_truncation = "none"\n'
            f'[bands]\nkpath = ["G", "M"]\nkpath_points = {bad_pts}\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="GATE toml_invalid_value"):
            read_lorrax_input(str(dbp))

    # 5. #10 bandstructure.dat starts with `# LORRAX 1.0 | bands | ...` and preserves column headers + data
    bs_path = tmp_path / "bandstructure.dat"
    e_ry = np.array([[0.1, 0.5], [0.2, 0.6]], dtype=np.float64)
    k_frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    x_arc = np.array([0.0, 0.5], dtype=np.float64)
    write_bands_to_file(
        str(bs_path),
        e_ry,
        k_frac,
        x_arc,
        band_start=2,
        nb_fit=6,
        energy_reference_ry=0.25,
        energy_zero="VBM",
        energy_source="QP (eqp1.dat, diagonal)",
    )
    lines = bs_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# LORRAX 1.0 | bands | QP (eqp1.dat, diagonal) | 2 bands x 2 k-points | rel. VBM"
    assert lines[1] == "# idx_k idx_b kx ky kz s energy_eV"
    assert lines[2].startswith("# energy_reference_eV=")
    assert lines[3] == "# energy_zero=VBM"
    assert lines[4] == "# absolute_band_window=[2,4) fit_bands=6 guard_bands=4"
    table = np.loadtxt(bs_path)
    assert table.shape == (4, 7)


_RECIPE = dict(w_band_tail=True, sigma_band_tail=True, band_tail_outside=True, band_tail_moments=5, band_tail_exact=True,
               sigma_w_accuracy="fine", sigma_w_qp_window_ev="-2.5:2.5")


@pytest.mark.parametrize("form", ["toml", "ini"])
def test_band_tail_switch_sets_what_the_deck_does_not_name(tmp_path, form):
    """``band_tail = true`` equals the seven keys spelled out; a named key wins; forces get what their pass accepts."""
    from dataclasses import fields
    expert = {"sigma_w_accuracy", "sigma_w_qp_window_ev"}

    def text(v):
        return ("true" if v else "false") if isinstance(v, bool) else f'"{v}"' if form == "toml" and isinstance(v, str) else str(v)

    def read(**keys):
        deck = tmp_path / "deck.in"
        if form == "toml":
            gw = "".join(f"{k} = {text(v)}\n" for k, v in keys.items() if k not in expert)
            ex = "".join(f"{k} = {text(v)}\n" for k, v in keys.items() if k in expert)
            deck.write_text('[system]\ncoulomb_truncation = "none"\n[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
                            f"number_bands = 60\nnval = 4\nncond = 4\n{gw}" + (f"[expert]\n{ex}" if ex else ""), encoding="utf-8")
        else:
            deck.write_text("[cohsex]\nsys_dim = 3\nbispinor = false\ncompute_mode = tangential\nqp_solver = one_shot_dft\n"
                            "number_bands = 60\nnval = 4\nncond = 4\n" + "".join(f"{k} = {text(v)}\n" for k, v in keys.items()),
                            encoding="utf-8")
        flat = read_lorrax_input(str(deck))
        return {k: flat[k] for k in _RECIPE}, LorraxConfig.from_input_file(
            str(deck), resolve_hardware=False, print_fn=lambda *a: None)

    plain, cfg_plain = read()
    assert all(plain[k] != v for k, v in _RECIPE.items())           # the switch would change every key
    got, cfg = read(band_tail=True)
    assert got == _RECIPE
    assert all(f"{k} = {str(v).lower() if isinstance(v, bool) else v}" in cfg._band_tail_note for k, v in _RECIPE.items())
    assert cfg_plain._band_tail_note == ""
    spelled, cfg_spelled = read(**_RECIPE)
    assert spelled == got
    for group in ("sigma", "screening"):
        for f in fields(getattr(cfg, group)):
            assert getattr(getattr(cfg, group), f.name) == getattr(getattr(cfg_spelled, group), f.name), f.name
    assert cfg.sigma.band_tail_exact and not cfg_plain.sigma.band_tail_exact
    other = dict(band_tail_outside=False, band_tail_moments=4, band_tail_exact=False, sigma_w_accuracy="production",
                 sigma_w_qp_window_ev="-4.0:3.0")
    for key, value in other.items():                                # a named key keeps its value, the others are set
        want = {**_RECIPE, key: value}
        if key == "sigma_w_accuracy":
            want["sigma_w_qp_window_ev"] = ""
        assert read(band_tail=True, **{key: value})[0] == want
    assert read(band_tail=True, sigma_band_tail=False)[0] == {
        **plain, "w_band_tail": True, "sigma_w_accuracy": "fine", "sigma_w_qp_window_ev": "-2.5:2.5"}
    four = {**_RECIPE, "band_tail_outside": False, "band_tail_moments": 4, "band_tail_exact": False}
    for ask in (dict(rpa_forces=True), dict(gw_density_file="exciton_gradient.h5")):
        flat, cfg = read(band_tail=True, **ask)
        assert flat == four and cfg.forces is not None


@pytest.mark.parametrize("force", ["rpa_forces = true\nforces_only = true", "gw_density_file = w.h5", "exciton_weights = 1.0"])
@pytest.mark.parametrize("key", ["band_tail_moments = 5", "band_tail_outside = true", "band_tail_exact = true"])
def test_forces_refuse_the_additions_to_the_closure(tmp_path, key, force):
    """Each addition with each force key is refused by name, also beside ``band_tail = true``; either alone is read."""
    deck = tmp_path / "deck.in"

    def read(*lines):
        deck.write_text("[cohsex]\nsys_dim = 3\nbispinor = false\ncompute_mode = tangential\nqp_solver = one_shot_dft\n"
                        "number_bands = 60\nnval = 4\nncond = 4\n" + "\n".join(lines) + "\n", encoding="utf-8")
        return LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *a: None)
    both = "w_band_tail = true\nsigma_band_tail = true"
    for base in (both, "band_tail = true") + (() if "moments" in key else ("w_band_tail = true",)):
        with pytest.raises(ValueError, match=f"GATE band_tail_outside_forces: got: {key} with {force.split()[0]}; want: .*why: .*fix: "):
            read(base, key, force)
    read(both, key)
    read(both, force)
    read("band_tail = true", force)


def test_band_tail_five_outside_exact_and_fine_toml_roundtrip(tmp_path):
    """[gw] band_tail_exact, band_tail_outside, band_tail_moments=5 and [expert] fine tier round-trip cleanly."""
    from gw.gw_config import band_tail_identity

    deck = tmp_path / "tail5.in"
    deck.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\n'
        'calculation = "g0w0"\n'
        'frequency_dependence = "tangential"\n'
        'number_bands = 60\n'
        'nval = 4\n'
        'ncond = 4\n'
        'w_band_tail = true\n'
        'sigma_band_tail = true\n'
        'band_tail_outside = true\n'
        'band_tail_moments = 5\n'
        'band_tail_exact = true\n'
        '[expert]\n'
        'sigma_w_accuracy = "fine"\n'
        'sigma_w_qp_window_ev = "-3.0:4.0"\n',
        encoding="utf-8",
    )
    flat = read_lorrax_input(str(deck))
    assert flat["w_band_tail"] is True
    assert flat["sigma_band_tail"] is True
    assert flat["band_tail_outside"] is True
    assert flat["band_tail_exact"] is True
    assert flat["band_tail_moments"] == 5
    assert flat["sigma_w_accuracy"] == "fine"
    assert flat["sigma_w_qp_window_ev"] == "-3.0:4.0"

    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *a: None)
    assert cfg.screening.w_band_tail is True
    assert cfg.sigma.band_tail is True
    assert cfg.sigma.band_tail_outside is True
    assert cfg.sigma.band_tail_exact is True
    assert cfg.sigma.band_tail_moments == 5
    assert cfg.sigma.w_accuracy == "fine"
    assert cfg.sigma.w_qp_window_ev == (-3.0, 4.0)
    assert cfg.sigma.w_qp_window_given is True
    ident = band_tail_identity(cfg)
    assert ident["band_tail_outside"] is True
    assert ident["band_tail_exact"] is True
    assert ident["band_tail_moments"] == 5
    assert band_tail_identity(cfg, sigma_sum=False)["band_tail_moments"] == 5

    # Reject bool/non-int for band_tail_moments and non-bool for band_tail_exact / band_tail_outside.
    for snippet, pat in (
        ("band_tail_moments = true", "GATE toml_invalid_value"),
        ('band_tail_moments = "5"', "GATE toml_invalid_value"),
        ('band_tail_exact = "yes"', "GATE toml_invalid_value"),
        ("band_tail_outside = 1", "GATE toml_invalid_value"),
    ):
        bad = tmp_path / "bad_toml.in"
        bad.write_text(
            '[system]\ncoulomb_truncation = "none"\n'
            f'[gw]\nnumber_bands = 60\n{snippet}\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=pat):
            read_lorrax_input(str(bad))

    # Reject unsupported moment counts and 5 moments without both closures at gw_config parse.
    for extra in ("band_tail_moments = 6\n", "w_band_tail = true\nband_tail_moments = 5\n"):
        bad_cfg = tmp_path / "bad_cfg.in"
        bad_cfg.write_text(
            '[system]\ncoulomb_truncation = "none"\n'
            f'[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\nnumber_bands = 60\n{extra}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="GATE band_tail_moments"):
            LorraxConfig.from_input_file(str(bad_cfg), resolve_hardware=False, print_fn=lambda *a: None)

