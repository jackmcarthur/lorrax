"""Wave 4A unit tests: LORRAX 1.0 deck pruning, defaults, restart/do_preprocessing,
LORRAX_* env overrides, lorrax.toml 1.0 schema, and production_report updates.
"""
from __future__ import annotations

import h5py
import numpy as np
import pytest

import common.deck_toml as deck_toml
from gw.downfold_config import DOWNFOLD_DEFAULTS, DownfoldConfig, read_downfold_input
from gw.gw_config import (
    ComputeMode,
    HeadCorrection,
    LorraxConfig,
    QPSolver,
    read_lorrax_input,
    resolve_mpa_sampling_alpha,
)
from gw.restart_state import RestartMode


# ---------------------------------------------------------------------------
# 1. LORRAX 1.0 defaults & converged dataclass constants
# ---------------------------------------------------------------------------

def test_lorrax_1_0_defaults_ini_and_toml(tmp_path):
    ini = tmp_path / "gw.in"
    ini.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = tangential\n"
        "qp_solver = one_shot_dft\n"
        "number_bands = 60\n"
        "nval = 4\n"
        "ncond = 4\n",
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(ini), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg.write_zeta_file is False
    assert cfg.paths.report_file == str(tmp_path / "gw.out")
    assert cfg.paths.centroids_file == str(tmp_path / "interp_points.dat")
    assert cfg.paths.onebody_file == ""
    assert cfg.restart is False
    assert cfg.restart_mode is RestartMode.OFF
    assert cfg.do_preprocessing is False

    # Converged constants stay populated on dataclasses for downstream consumers
    assert cfg.screening.method == "minimax"
    assert cfg.sigma.band_extrapolation_estimator == "spectral_shell"
    assert cfg.backend.zeta_ridge == 0.0
    assert cfg.backend.gamma_contract_mode == "take"
    assert cfg.sc.accelerator == "anderson"
    assert cfg.mpa.n_poles == 8
    assert cfg.mpa.sampling_alpha is None
    assert cfg.mpa.sampling_schedule == "nested"
    assert cfg.mpa.pole_solver == "loewner"
    assert cfg.mpa.varpi_near_ry == 0.2
    assert cfg.mpa.varpi_far_ry == 2.0
    assert cfg.mpa.metal_origin_shift_ry is None

    # resolve_mpa_sampling_alpha derives alpha without checking deck keys
    ins = resolve_mpa_sampling_alpha(cfg, "insulator", print_fn=lambda *_: None)
    met = resolve_mpa_sampling_alpha(cfg, "metal", print_fn=lambda *_: None)
    assert ins.mpa.sampling_alpha == 1 and ins.mpa.sampling_alpha_provenance == "default for nonmetal"
    assert met.mpa.sampling_alpha == 2 and met.mpa.sampling_alpha_provenance == "default for metal"

    # Explicit onebody_file resolves against input_dir
    ini_ob = tmp_path / "gw_ob.in"
    ini_ob.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = tangential\n"
        "number_bands = 60\n"
        "nval = 4\n"
        "ncond = 4\n"
        "onebody_file = custom/onebody.h5\n",
        encoding="utf-8",
    )
    cfg_ob = LorraxConfig.from_input_file(str(ini_ob), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg_ob.paths.onebody_file == str(tmp_path / "custom" / "onebody.h5")

    # Same defaults via minimal lorrax.toml
    toml_p = tmp_path / "lorrax.toml"
    toml_p.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
        'number_bands = 60\nnval = 4\nncond = 4\n',
        encoding="utf-8",
    )
    tcfg = LorraxConfig.from_input_file(str(toml_p), resolve_hardware=False, print_fn=lambda *_: None)
    assert tcfg.write_zeta_file is False
    assert tcfg.paths.report_file == str(tmp_path / "gw.out")
    assert tcfg.paths.centroids_file == str(tmp_path / "interp_points.dat")
    assert tcfg.do_preprocessing is False
    assert tcfg.restart_mode is RestartMode.OFF


# ---------------------------------------------------------------------------
# 2. restart & do_preprocessing in INI and TOML
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "ini_lines,exp_restart,exp_mode,exp_preproc",
    [
        ("restart = false\n", False, RestartMode.OFF, False),
        ("restart = true\n", True, RestartMode.ON, False),
        ("restart = auto\n", False, RestartMode.AUTO, False),
        ("restart = do_preprocessing\n", False, RestartMode.DO_PREPROCESSING, True),
        ("restart = preprocess\n", False, RestartMode.DO_PREPROCESSING, True),
        ("do_preprocessing = true\n", False, RestartMode.OFF, True),
        ("do_preprocessing\n", False, RestartMode.OFF, True),
        ("restart = true\ndo_preprocessing = true\n", True, RestartMode.ON, True),
    ],
)
def test_restart_modes_and_do_preprocessing_ini(tmp_path, ini_lines, exp_restart, exp_mode, exp_preproc):
    p = tmp_path / "r.in"
    p.write_text(
        "[cohsex]\nsys_dim = 3\ncompute_mode = tangential\nnumber_bands = 40\nnval = 4\nncond = 4\n"
        + ini_lines,
        encoding="utf-8",
    )
    params = read_lorrax_input(str(p))
    assert params["restart"] is exp_restart
    assert params["_restart_mode"] == exp_mode.value
    assert params["do_preprocessing"] is exp_preproc

    cfg = LorraxConfig.from_input_file(str(p), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg.restart is exp_restart
    assert cfg.restart_mode is exp_mode
    assert cfg.do_preprocessing is exp_preproc


@pytest.mark.parametrize(
    "toml_lines,exp_restart,exp_mode,exp_preproc",
    [
        ("restart = false\n", False, RestartMode.OFF, False),
        ("restart = true\n", True, RestartMode.ON, False),
        ('restart = "auto"\n', False, RestartMode.AUTO, False),
        ('restart = "do_preprocessing"\n', False, RestartMode.DO_PREPROCESSING, True),
        ('restart = "preprocess"\n', False, RestartMode.DO_PREPROCESSING, True),
    ],
)
def test_restart_modes_and_do_preprocessing_toml(tmp_path, toml_lines, exp_restart, exp_mode, exp_preproc):
    assert not hasattr(deck_toml, "_discover_restart_present")
    (tmp_path / "tmp").mkdir(exist_ok=True)
    (tmp_path / "tmp" / "interactions.h5").write_bytes(b"stub")
    p = tmp_path / "lorrax.toml"
    p.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
        'number_bands = 40\nnval = 4\nncond = 4\n'
        + toml_lines,
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(p), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg.restart is exp_restart
    assert cfg.restart_mode is exp_mode
    assert cfg.do_preprocessing is exp_preproc


def test_invalid_restart_values_refused(tmp_path):
    bad_ini = tmp_path / "bad_r.in"
    bad_ini.write_text("[cohsex]\nsys_dim = 3\nrestart = maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="GATE restart_invalid_value"):
        read_lorrax_input(str(bad_ini))

    bad_toml = tmp_path / "bad_r.toml"
    bad_toml.write_text('[system]\ncoulomb_truncation = "none"\n[gw]\nrestart = "maybe"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        read_lorrax_input(str(bad_toml))


# ---------------------------------------------------------------------------
# 3. Deleted single-value / dead keys refused (GW & Downfold)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "key,val",
    [
        ("screening_method", "minimax"),
        ("w_head_densify", "srlr"),
        ("band_extrapolation_estimator", "spectral_shell"),
        ("zeta_ridge", "0.0"),
        ("gamma_contract_mode", "take"),
        ("sc_accelerator", "anderson"),
        ("sc_mixing", "1.0"),
    ],
)
def test_deleted_single_value_gw_keys_refused(tmp_path, key, val):
    ini = tmp_path / f"dead_{key}.in"
    ini.write_text(f"[cohsex]\nsys_dim = 3\n{key} = {val}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"`{key}` was removed"):
        read_lorrax_input(str(ini))

    tval = f'"{val}"' if not val.replace(".", "", 1).isdigit() else val
    toml_p = tmp_path / f"dead_{key}.toml"
    toml_p.write_text(
        f'[system]\ncoulomb_truncation = "none"\n[expert]\n{key} = {tval}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=f"`{key}` was removed"):
        read_lorrax_input(str(toml_p))


def test_downfold_pruned_keys_refused(tmp_path):
    for key in ("plan", "n_val", "n_cond"):
        assert key not in DOWNFOLD_DEFAULTS

    src = tmp_path / "parent"
    src.mkdir()
    (src / "gw.in").write_text("[cohsex]\nsys_dim = 3\n", encoding="utf-8")

    df_plan = tmp_path / "df_plan.in"
    df_plan.write_text(
        f"[downfold]\nsource_restart = {src}\noutput_restart = {tmp_path / 'out_p'}\n"
        "band_range = 1:6\nmu_small = 16\nplan = auto\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE downfold_retired_plan"):
        read_downfold_input(str(df_plan))

    df_nv = tmp_path / "df_nv.in"
    df_nv.write_text(
        f"[downfold]\nsource_restart = {src}\noutput_restart = {tmp_path / 'out_nv'}\n"
        "n_val = 2\nn_cond = 2\nmu_small = 16\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE downfold_retired_n_val"):
        DownfoldConfig.from_input_file(str(df_nv))

    # Valid downfold deck still populates cfg.plan == "auto"
    df_ok = tmp_path / "df_ok.in"
    df_ok.write_text(
        f"[downfold]\nsource_restart = {src}\noutput_restart = {tmp_path / 'out_ok'}\n"
        "band_range = 1:6\nmu_small = 16\n",
        encoding="utf-8",
    )
    cfg = DownfoldConfig.from_input_file(str(df_ok))
    assert cfg.plan == "auto"


# ---------------------------------------------------------------------------
# 4. Retired MPA head-fit keys refused
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "key,val",
    [
        ("mpa_n_poles", "8"),
        ("mpa_sampling_alpha", "1"),
        ("mpa_sampling_schedule", "nested"),
        ("mpa_pole_solver", "loewner"),
        ("mpa_varpi_near_ry", "0.2"),
        ("mpa_varpi_far_ry", "2.0"),
        ("mpa_metal_origin_shift_ry", "2e-5"),
    ],
)
def test_retired_mpa_head_fit_keys_refused(tmp_path, key, val):
    ini = tmp_path / f"mpa_{key}.in"
    ini.write_text(f"[cohsex]\nsys_dim = 3\ncompute_mode = tangential\n{key} = {val}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"`{key}` was removed.*MPA deck keys were removed"):
        read_lorrax_input(str(ini))


# ---------------------------------------------------------------------------
# 5. Retired legacy INI aliases refused
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "key,val,expected_repl",
    [
        ("nband", "80", "number_bands"),
        ("do_screened", "false", "compute_mode"),
        ("use_ppm_sigma", "true", "compute_mode = gn_ppm"),
        ("ppm_model", "hl", "compute_mode = gn_ppm"),
        ("self_consistent", "true", "qp_solver = self_consistent"),
        ("sigma_at_dft_energies", "true", "qp_solver = one_shot_dft"),
        ("sigma_band_extrapolation", "false", "use_band_extrapolation"),
        ("do_G0", "false", "head_correction = full"),
        ("do_g0", "false", "head_correction = full"),
    ],
)
def test_retired_legacy_ini_aliases_refused(tmp_path, key, val, expected_repl):
    ini = tmp_path / f"alias_{key}.in"
    ini.write_text(f"[cohsex]\nsys_dim = 3\n{key} = {val}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=expected_repl):
        read_lorrax_input(str(ini))


def test_canonical_keys_still_mirror_downstream_attributes(tmp_path):
    ini = tmp_path / "canon.in"
    ini.write_text(
        "[cohsex]\nsys_dim = 3\ncompute_mode = x_only\nqp_solver = self_consistent\n"
        "head_correction = off\nnumber_bands = 48\nnval = 4\nncond = 4\n",
        encoding="utf-8",
    )
    params = read_lorrax_input(str(ini))
    assert params["nband"] == 48
    cfg = LorraxConfig.from_input_file(str(ini), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg.nband == 48
    assert cfg.compute_mode is ComputeMode.X_ONLY
    assert cfg.do_screened is False
    assert cfg.qp_solver is QPSolver.SELF_CONSISTENT
    assert cfg.self_consistent is True
    assert cfg.head.correction is HeadCorrection.OFF
    assert cfg.do_G0 is False


# ---------------------------------------------------------------------------
# 6. Moved chunk/tile/storage keys refused + LORRAX_* env overrides work
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "key,val,env_var",
    [
        ("vq_g_chunk_size", "512", "LORRAX_VQ_G_CHUNK_SIZE"),
        ("ladder_probe_chunk", "64", "LORRAX_LADDER_PROBE_CHUNK"),
        ("cd_knot_chunk", "16", "LORRAX_CD_KNOT_CHUNK"),
        ("cd_band_tile", "32", "LORRAX_CD_BAND_TILE"),
        ("wfn_fi_q_chunk", "8", "LORRAX_WFN_FI_Q_CHUNK"),
        ("restart_q_storage", "ibz", "LORRAX_RESTART_Q_STORAGE"),
        ("qp_rotations_k_storage", "full", "LORRAX_QP_ROTATIONS_K_STORAGE"),
    ],
)
def test_moved_chunk_tile_storage_keys_refused_naming_env_var(tmp_path, key, val, env_var):
    ini = tmp_path / f"moved_{key}.in"
    ini.write_text(f"[cohsex]\nsys_dim = 3\n{key} = {val}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=env_var):
        read_lorrax_input(str(ini))


def test_all_seven_env_overrides_populate_lorrax_config(tmp_path, monkeypatch):
    ini = tmp_path / "env_test.in"
    ini.write_text(
        "[cohsex]\nsys_dim = 3\ncompute_mode = tangential\nnumber_bands = 40\nnval = 4\nncond = 4\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("LORRAX_VQ_G_CHUNK_SIZE", "256")
    monkeypatch.setenv("LORRAX_LADDER_PROBE_CHUNK", "32")
    monkeypatch.setenv("LORRAX_CD_KNOT_CHUNK", "12")
    monkeypatch.setenv("LORRAX_CD_BAND_TILE", "24")
    monkeypatch.setenv("LORRAX_WFN_FI_Q_CHUNK", "16")
    monkeypatch.setenv("LORRAX_RESTART_Q_STORAGE", "IBZ")
    monkeypatch.setenv("LORRAX_QP_ROTATIONS_K_STORAGE", "FULL")

    params = read_lorrax_input(str(ini))
    assert params["wfn_fi_q_chunk"] == 16

    cfg = LorraxConfig.from_input_file(str(ini), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg.memory.vq_g_chunk_size == 256
    assert cfg.screening.ladder_probe_chunk == 32
    assert cfg.sigma.cd_knot_chunk == 12
    assert cfg.sigma.cd_band_tile == 24
    assert cfg.bse.wfn_fi_q_chunk == 16
    assert cfg.restart_q_storage_raw == "ibz"
    assert cfg.qp_rotations_k_storage == "full"

    # Invalid negative int refuses
    monkeypatch.setenv("LORRAX_VQ_G_CHUNK_SIZE", "-5")
    with pytest.raises(ValueError, match="LORRAX_VQ_G_CHUNK_SIZE"):
        LorraxConfig.from_input_file(str(ini), resolve_hardware=False, print_fn=lambda *_: None)

    # Invalid storage token refuses
    monkeypatch.setenv("LORRAX_VQ_G_CHUNK_SIZE", "0")
    monkeypatch.setenv("LORRAX_RESTART_Q_STORAGE", "bogus")
    with pytest.raises(ValueError, match="LORRAX_RESTART_Q_STORAGE"):
        LorraxConfig.from_input_file(str(ini), resolve_hardware=False, print_fn=lambda *_: None)


# ---------------------------------------------------------------------------
# 7. lorrax.toml 1.0 schema, auto-discovery, dropped aliases, and migration
# ---------------------------------------------------------------------------

def test_lorrax_toml_1_0_keys_interp_points_and_auto_discovery(tmp_path):
    # Canonical files beat legacy siblings in auto-discovery
    (tmp_path / "interp_points.dat").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    (tmp_path / "centroids_frac_999.txt").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    (tmp_path / "interp_points_current.dat").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    (tmp_path / "centroids_frac_999_current.txt").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    import h5py
    with h5py.File(tmp_path / "onebody.h5", "w") as _h5:
        _h5.create_group("dipole")
    (tmp_path / "dipole.h5").write_bytes(b"stub")
    (tmp_path / "sigma_mnk.h5").write_bytes(b"stub")

    assert deck_toml.discover_interp_points_file(str(tmp_path)) == "interp_points.dat"
    assert deck_toml.discover_interp_points_file(str(tmp_path), current=True) == "interp_points_current.dat"

    deck = tmp_path / "lorrax.toml"
    deck.write_text(
        """
[system]
coulomb_truncation = "slab"
kgrid = [4, 4, 1]

[gw]
calculation             = "qsgw"
frequency_dependence    = "tangential"
relativity              = "4c"
number_bands            = 120
nval                    = 6
ncond                   = 6
restart                 = "do_preprocessing"
write_zeta              = true
write_wfn               = true
write_poles             = true
write_qsgw_datasets     = true
bare_coulomb_cutoff     = 40.0
screened_coulomb_cutoff = 15.0
zeta_cutoff             = 45.0
onebody_file            = "onebody.h5"

[interp_points]
n_points = 512
refine   = "coulomb"
seed     = 3

[bse]
nval            = 4
ncond           = 4
eqp_corrections = "auto"

[expert]
write_restart_tensors = false
report_file           = "custom_gw.out"
kin_ion_file          = "legacy_kin.h5"
parallel_transport_file = "legacy_pt.h5"
""",
        encoding="utf-8",
    )

    params = read_lorrax_input(str(deck))
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    assert cfg.restart is False
    assert cfg.restart_mode is RestartMode.DO_PREPROCESSING
    assert cfg.do_preprocessing is True
    assert cfg.write_zeta_file is True
    assert cfg.debug.write_wfn_h5 is True
    assert cfg.write_poles is True
    assert cfg.write_qsgw_datasets is True
    assert cfg.write_restart_tensors is False
    assert cfg.head.bare_coulomb_cutoff == pytest.approx(40.0)
    assert cfg.head.screened_coulomb_cutoff == pytest.approx(15.0)
    assert cfg.head.zeta_cutoff == pytest.approx(45.0)
    assert cfg.paths.centroids_file == str(tmp_path / "interp_points.dat")
    assert cfg.paths.centroids_file_current == str(tmp_path / "interp_points_current.dat")
    assert cfg.paths.onebody_file == str(tmp_path / "onebody.h5")
    assert cfg.paths.report_file == str(tmp_path / "custom_gw.out")
    assert params["_toml_centroids"]["n_points"] == 512
    assert params["_toml_centroids"]["n_centroids"] == 512
    assert params["dipole_file"] == "onebody.h5"
    assert params["qp_rotations_file"] == "sigma_mnk.h5"


def test_lorrax_toml_dropped_aliases_and_moved_expert_keys_refuse(tmp_path):
    cases = (
        ('[system]\nsys_dim = 3\n', "GATE toml_retired_alias.*coulomb_truncation"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\ncentroids_file = "c.txt"\n',
         "GATE toml_retired_alias.*interp_points_file"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\ncentroids_file_current = "cc.txt"\n',
         "GATE toml_retired_alias.*interp_points_file_current"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nwrite_zeta_file = true\n',
         "GATE toml_retired_alias.*write_zeta"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nwrite_wfn_h5 = true\n',
         "GATE toml_retired_alias.*write_wfn"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nsigma_omega_min_ev = -8.0\n',
         "GATE toml_retired_alias.*sigma_omega_range"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nsigma_omega_max_ev = 8.0\n',
         "GATE toml_retired_alias.*sigma_omega_range"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nqp_window_ev = [-6.0, 6.0]\n',
         "GATE toml_retired_alias.*sigma_omega_range"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\ndo_preprocessing = true\n',
         'GATE toml_retired_alias.*restart = "do_preprocessing"'),
        ('[system]\ncoulomb_truncation = "none"\n[centroids]\nn_points = 10\n',
         r"GATE toml_retired_table.*table \[centroids\] was renamed to \[interp_points\]"),
        ('[system]\ncoulomb_truncation = "none"\n[interp_points]\nn_points = 10\n[centroids]\nn_centroids = 10\n',
         r"GATE toml_retired_table.*table \[centroids\] was renamed to \[interp_points\]"),
        ('[system]\ncoulomb_truncation = "none"\n[interp_points]\nn_centroids = 100\n',
         "GATE toml_retired_alias.*n_points"),
        ('[system]\ncoulomb_truncation = "none"\n[interp_points]\ntolerance = 2.0\n',
         "GATE toml_retired_alias.*eqp_tolerance"),
        ('[system]\ncoulomb_truncation = "none"\n[bse]\nnumber_val_bands = 4\n', "GATE toml_retired_alias.*nval"),
        ('[system]\ncoulomb_truncation = "none"\n[bse]\nnumber_cond_bands = 4\n', "GATE toml_retired_alias.*ncond"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nwrite_restart_tensors = false\n', "GATE toml_unknown_key"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nreport_file = "x.out"\n', "GATE toml_unknown_key"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nkin_ion_file = "k.h5"\n', "GATE toml_unknown_key"),
        ('[system]\ncoulomb_truncation = "none"\n[gw]\nparallel_transport_file = "p.h5"\n', "GATE toml_unknown_key"),
    )
    for i, (text, pattern) in enumerate(cases):
        for ext in ("toml", "in"):
            p = tmp_path / f"bad_toml_{i}.{ext}"
            p.write_text(text, encoding="utf-8")
            assert deck_toml.is_toml_deck(str(p)) is True
            with pytest.raises(ValueError, match=pattern):
                read_lorrax_input(str(p))

    # [qe2wfn] retired aliases: output -> out, nbnd -> number_bands
    for key, val, repl in (("output", '"WFN.h5"', "out"), ("nbnd", "80", "number_bands")):
        qp = tmp_path / f"bad_qe2wfn_{key}.in"
        qp.write_text(f'[qe2wfn]\nsave_dir = "si.save"\n{key} = {val}\n', encoding="utf-8")
        with pytest.raises(ValueError, match=f"GATE toml_retired_alias.*{repl}"):
            deck_toml.extract_qe2wfn_toml(str(qp))

    # [downfold] retired aliases: tolerance_ev -> tolerance_mev, n_centroids -> n_points
    for key, val, repl in (("tolerance_ev", "0.002", "tolerance_mev"), ("n_centroids", '"auto"', "n_points")):
        dp = tmp_path / f"bad_downfold_{key}.in"
        dp.write_text(f'[downfold]\noutput_restart = "out"\n{key} = {val}\n', encoding="utf-8")
        with pytest.raises(ValueError, match=f"GATE toml_retired_alias.*{repl}"):
            deck_toml.extract_downfold_toml(str(dp))

    # Canonical [qe2wfn] out/number_bands and [downfold] n_points/tolerance_mev parse cleanly
    ok_qe = tmp_path / "ok_qe2wfn.in"
    ok_qe.write_text('[qe2wfn]\nsave_dir = "si.save"\nout = "WFN_custom.h5"\nnumber_bands = 120\n', encoding="utf-8")
    q_parsed = deck_toml.extract_qe2wfn_toml(str(ok_qe))
    assert q_parsed["out"].endswith("WFN_custom.h5") and q_parsed["nbnd"] == 120

    ok_df = tmp_path / "ok_downfold.in"
    ok_df.write_text('[downfold]\noutput_restart = "out"\nn_points = 128\ntolerance_mev = 1.5\n', encoding="utf-8")
    d_parsed = deck_toml.extract_downfold_toml(str(ok_df))
    assert d_parsed["mu_small"] == 128 and d_parsed["downfold_tolerance_mev"] == pytest.approx(1.5)


def test_migrate_ini_to_toml_emits_1_0_gw_keys_and_roundtrips(tmp_path):
    ini = tmp_path / "v1.in"
    ini.write_text(
        "[cohsex]\n"
        "sys_dim = 2\n"
        "compute_mode = tangential\n"
        "qp_solver = one_shot_dft\n"
        "number_bands = 80\n"
        "nval = 4\n"
        "ncond = 4\n"
        "restart = do_preprocessing\n"
        "write_zeta_file = true\n"
        "write_wfn_h5 = true\n"
        "write_poles = true\n"
        "write_qsgw_datasets = true\n"
        "centroids_file = interp_points.dat\n"
        "onebody_file = onebody.h5\n"
        "bare_coulomb_cutoff = 30.0\n"
        "screened_coulomb_cutoff = 12.0\n"
        "zeta_cutoff = 35.0\n",
        encoding="utf-8",
    )
    toml_txt = deck_toml.migrate_ini_to_toml(str(ini))
    for needle in (
        'restart              = "do_preprocessing"',
        "write_zeta           = true",
        "write_wfn            = true",
        "write_poles          = true",
        "write_qsgw_datasets  = true",
        'interp_points_file   = "interp_points.dat"',
        'onebody_file         = "onebody.h5"',
        "bare_coulomb_cutoff  = 30",
        "screened_coulomb_cutoff = 12",
        "zeta_cutoff          = 35",
    ):
        assert needle in toml_txt, f"missing {needle!r} in:\n{toml_txt}"

    mig = tmp_path / "migrated_v1.toml"
    mig.write_text(toml_txt, encoding="utf-8")
    c_ini = LorraxConfig.from_input_file(str(ini), resolve_hardware=False, print_fn=lambda *_: None)
    c_toml = LorraxConfig.from_input_file(str(mig), resolve_hardware=False, print_fn=lambda *_: None)
    assert c_toml.restart_mode is c_ini.restart_mode is RestartMode.DO_PREPROCESSING
    assert c_toml.do_preprocessing is True
    assert c_toml.write_zeta_file is True
    assert c_toml.debug.write_wfn_h5 is True
    assert c_toml.write_poles is True
    assert c_toml.write_qsgw_datasets is True
    assert c_toml.head.screened_coulomb_cutoff == pytest.approx(12.0)
    assert c_toml.paths.onebody_file == c_ini.paths.onebody_file

    # Standalone legacy INI do_preprocessing + single-sided sigma_omega_min_ev migrate cleanly
    ini_pre = tmp_path / "legacy_pre.in"
    ini_pre.write_text(
        "[cohsex]\nsys_dim = 3\nnumber_bands = 60\nnval = 4\nncond = 4\n"
        "do_preprocessing = true\nsigma_omega_min_ev = -15.0\n",
        encoding="utf-8",
    )
    mig_pre = deck_toml.migrate_ini_to_toml(str(ini_pre))
    assert 'restart              = "do_preprocessing"' in mig_pre
    assert "do_preprocessing     =" not in mig_pre
    assert "[expert]\nsigma_omega_min_ev = -15" in mig_pre
    mig_pre_path = tmp_path / "migrated_pre.in"
    mig_pre_path.write_text(mig_pre, encoding="utf-8")
    c_pre = LorraxConfig.from_input_file(str(mig_pre_path), resolve_hardware=False, print_fn=lambda *_: None)
    assert c_pre.do_preprocessing is True
    assert c_pre.restart_mode is RestartMode.DO_PREPROCESSING
    assert c_pre.sigma.omega_min_ev == pytest.approx(-15.0)
    assert c_pre.sigma.omega_max_ev is None


# ---------------------------------------------------------------------------
# 8. production_report parameter_rows & auxiliary_files onebody/interp_points
# ---------------------------------------------------------------------------

def test_production_report_parameter_rows_and_onebody_auxiliary_files(tmp_path):
    from types import SimpleNamespace
    from file_io.commit_state import set_commit_state
    from gw.production_report import GWProductionReport, parameter_rows

    (tmp_path / "interp_points.dat").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    ob = tmp_path / "onebody.h5"
    with h5py.File(ob, "w") as h5:
        set_commit_state(h5, True)
        h5.attrs["onebody_components"] = "kin_ion,dipole"
        gk = h5.create_group("kin_ion")
        dsk = gk.create_dataset("kin_ion", data=np.zeros((1, 4, 4), dtype=np.complex128))
        dsk.attrs["nk"] = 1
        dsk.attrs["nb"] = 4
        gd = h5.create_group("dipole")
        gd.create_dataset("dipole_cart", data=np.zeros((3, 1, 4, 4), dtype=np.complex128))

    deck = tmp_path / "lorrax.toml"
    deck.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\ncalculation = "qsgw"\nfrequency_dependence = "tangential"\n'
        'number_bands = 4\nnval = 2\nncond = 2\n',
        encoding="utf-8",
    )
    cfg = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)

    p_rows = {r.name: (r.value, r.source) for r in parameter_rows(cfg)}
    assert p_rows["head rational poles"][1] == "default"
    assert p_rows["zeta_rcond"][0] == "1e-08"

    out_path = tmp_path / "gw.out"
    rep = GWProductionReport(str(out_path), runtime=None, debug=False, stdout=lambda *a, **k: None)
    wfn = SimpleNamespace(kgrid=(1, 1, 1), energies=np.zeros((1, 4)), nspinor=1)
    sym = SimpleNamespace(nk_tot=1, nk_red=1)
    rep.auxiliary_files(config=cfg, wfn=wfn, sym=sym, strict=False)
    rep.close()
    txt = out_path.read_text(encoding="utf-8")
    assert "ISDF interp. points" in txt
    assert "onebody.h5" in txt
