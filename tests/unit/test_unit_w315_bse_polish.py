"""Wave 31.5 regression tests: BSE/downfold input polish, omega_range_ev auto-sizing,
bse_jax stage-row cleanup, and exciton_bands banner/timing alignment.
"""
from __future__ import annotations

import inspect
import types

import numpy as np
import pytest

from common.deck_toml import (
    extract_bsemat_toml,
    extract_downfold_toml,
    stage_downfold_bse_toml,
)
from gw.downfold_config import DownfoldConfig
from gw.gw_config import read_lorrax_input


# ---------------------------------------------------------------------------
# 1. [bse] omega_range_ev auto-sizing (including 18 eV wide-gap insulator)
# ---------------------------------------------------------------------------

def test_omega_range_ev_auto_sizing_wide_gap_and_explicit_verbatim(tmp_path):
    """Omitted omega_range_ev auto-sizes above wide-gap 18 eV spectra; explicit range stays verbatim."""
    from bse import bse_jax
    from common.units import RYD_TO_EV

    # 1. Wide-gap insulator (LiF-like 18 eV excitons) is NEVER truncated at 15 eV.
    lif_eigs_ev = np.array([12.6, 14.2, 16.5, 18.0], dtype=np.float64)
    hi_lif = bse_jax.auto_omega_max_ev(lif_eigs_ev, broadening_ev=0.1)
    assert hi_lif >= 20.0 and hi_lif == pytest.approx(20.0)

    # Larger broadening widens padding to 8 * eta (e.g. 18.0 + 8*0.5 = 22.0 eV).
    hi_broad = bse_jax.auto_omega_max_ev(lif_eigs_ev, broadening_ev=0.5)
    assert hi_broad == pytest.approx(22.0)

    # Independent-particle window transitions above the lowest n_eig roots are also covered.
    hi_ip = bse_jax.auto_omega_max_ev(
        np.array([11.0, 12.5]),
        broadening_ev=0.15,
        ip_transitions_ev=18.4,
    )
    assert hi_ip == pytest.approx(21.0)

    # Narrow/medium-gap semiconductor keeps the comfortable 15 eV floor.
    hi_si = bse_jax.auto_omega_max_ev(np.array([3.2, 4.1]), broadening_ev=0.1, ip_transitions_ev=7.5)
    assert hi_si == pytest.approx(15.0)

    # _window_max_transition_ev reads only live (unpadded) bands from replicated tables.
    eps_v = np.array([[0.0, -0.5, -100.0]], dtype=np.float64)
    eps_c = np.array([[0.5, 1.0, +100.0]], dtype=np.float64)
    max_ip = bse_jax._window_max_transition_ev({"eps_v": eps_v, "eps_c": eps_c}, n_val=2, n_cond=2)
    assert max_ip == pytest.approx((1.0 - (-0.5)) * RYD_TO_EV)

    # 2. End-to-end parse_args + _spectrum_settings + _haydock_settings + _resolve_auto_omega.
    (tmp_path / "interp_points.dat").write_text("0 0 0\n", encoding="utf-8")
    (tmp_path / "dipole.h5").write_bytes(b"stub")

    # (a) Omitted omega_range_ev in lorrax.in -> auto-sized on both spectrum & Haydock.
    deck_auto = tmp_path / "lif_auto.in"
    deck_auto.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\nnumber_bands = 60\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\nenergy_resolution = 0.15\nhaydock = true\n',
        encoding="utf-8",
    )
    _, args_auto = bse_jax.parse_args(["-i", str(deck_auto)])
    assert args_auto.omega_max_auto is True
    assert args_auto.haydock_omega_max_ev is None
    spec_auto = bse_jax._spectrum_settings(args_auto)
    hay_auto = bse_jax._haydock_settings(args_auto)
    assert spec_auto is not None and spec_auto["omega_max_auto"] is True and spec_auto["omegas_ev"] is None
    assert hay_auto is not None and hay_auto["omega_max_auto"] is True and hay_auto["omega_max_ev"] is None

    spec_res, hay_res = bse_jax._resolve_auto_omega(
        lif_eigs_ev, spectrum=spec_auto, haydock=hay_auto, ip_transitions_ev=19.2,
    )
    assert spec_res["omega_max_ev"] == pytest.approx(22.0)
    assert spec_res["omegas_ev"][0] == pytest.approx(0.0)
    assert spec_res["omegas_ev"][-1] == pytest.approx(22.0)
    assert spec_res["n_omega"] == 2201
    assert hay_res["omega_max_ev"] == pytest.approx(22.0)
    assert hay_res["n_omega"] == 2201

    # (b) Explicit omega_range_ev = "auto" also auto-sizes cleanly.
    deck_str_auto = tmp_path / "lif_str_auto.in"
    deck_str_auto.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\nnumber_bands = 60\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\nomega_range_ev = "auto"\n',
        encoding="utf-8",
    )
    _, args_sa = bse_jax.parse_args(["-i", str(deck_str_auto)])
    assert args_sa.omega_max_auto is True

    # (c) Explicit omega_range_ev = [0.0, 8.0, 0.02] is honored verbatim (never overridden).
    deck_exp = tmp_path / "explicit.in"
    deck_exp.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\nnumber_bands = 60\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\nomega_range_ev = [0.0, 8.0, 0.02]\nhaydock = true\n',
        encoding="utf-8",
    )
    _, args_exp = bse_jax.parse_args(["-i", str(deck_exp)])
    assert args_exp.omega_max_auto is False
    assert args_exp.haydock_omega_max_ev == pytest.approx(8.0)
    assert args_exp.haydock_n_omega == 401
    spec_exp = bse_jax._spectrum_settings(args_exp)
    hay_exp = bse_jax._haydock_settings(args_exp)
    spec_exp2, hay_exp2 = bse_jax._resolve_auto_omega(
        lif_eigs_ev, spectrum=spec_exp, haydock=hay_exp, ip_transitions_ev=25.0,
    )
    assert spec_exp2["omegas_ev"][-1] == pytest.approx(8.0)
    assert len(spec_exp2["omegas_ev"]) == 401
    assert hay_exp2["omega_max_ev"] == pytest.approx(8.0)
    assert hay_exp2["n_omega"] == 401

    # (d) Legacy INI with custom delta_frequency and omitted omega_max_ev uses custom step on auto-size.
    deck_ini = tmp_path / "legacy_auto.in"
    deck_ini.write_text(
        "[cohsex]\nsys_dim = 3\nnumber_bands = 60\nnval = 4\nncond = 4\n"
        "centroids_file = interp_points.dat\n"
        "number_val_bands_fine = 4\nnumber_cond_bands_fine = 4\n"
        "dipole_file = dipole.h5\ndelta_frequency = 0.05\n",
        encoding="utf-8",
    )
    _, args_ini = bse_jax.parse_args(["-i", str(deck_ini)])
    assert args_ini.omega_max_auto is True
    spec_ini, _ = bse_jax._resolve_auto_omega(
        lif_eigs_ev, spectrum=bse_jax._spectrum_settings(args_ini),
    )
    assert spec_ini["omega_max_ev"] == pytest.approx(20.0)
    assert spec_ini["n_omega"] == 401


# ---------------------------------------------------------------------------
# 2. [bse] exciton_q = [Qx, Qy, Qz] sign convention & [bsemat] unification
# ---------------------------------------------------------------------------

def test_bse_exciton_q_mapping_sign_convention_and_bsemat_roundtrip(tmp_path):
    """[bse] exciton_q maps physical +Q to BGW exciton_Q_shift = [Qflag, -Qx, -Qy, -Qz]."""
    from bse import bsemat_cli

    (tmp_path / "WFN_co.h5").write_bytes(b"stub")
    (tmp_path / "WFNq_co.h5").write_bytes(b"stub")

    def _run_bsemat(deck_path):
        bp = bsemat_cli.build_parser()
        argv = ["-i", str(deck_path)]
        ba = bp.parse_args(argv)
        bsemat_cli.kernel_settings(bp, ba, argv)
        return ba

    # (a) Q = [0, 0, 0] -> Qflag 1, zero shift.
    d_zero = tmp_path / "q_zero.in"
    d_zero.write_text(
        '[system]\ncoulomb_truncation = "none"\nkgrid = [4, 4, 4]\n'
        '[bse]\nnval = 4\nncond = 4\nexciton_q = [0.0, 0.0, 0.0]\n'
        '[bsemat]\nwfn_co = "WFN_co.h5"\n',
        encoding="utf-8",
    )
    p0 = read_lorrax_input(str(d_zero))
    assert p0["exciton_Q_shift"] == "1 0.0 0.0 0.0"
    ba0 = _run_bsemat(d_zero)
    assert ba0.exciton_qflag == 1 and ba0.exciton_Q == pytest.approx([0.0, 0.0, 0.0])

    # (b) On-grid finite Q = [0.25, -0.5, 0.0] on 4x4x4 -> Qflag 2, negated shift [-0.25, 0.5, 0.0].
    d_on = tmp_path / "q_ongrid.in"
    d_on.write_text(
        '[system]\ncoulomb_truncation = "none"\nkgrid = [4, 4, 4]\n'
        '[bse]\nnval = 4\nncond = 4\nexciton_q = [0.25, -0.5, 0.0]\n'
        '[bsemat]\nwfn_co = "WFN_co.h5"\n',
        encoding="utf-8",
    )
    pon = read_lorrax_input(str(d_on))
    assert pon["exciton_Q_shift"] == "2 -0.25 0.5 0.0"
    ba_on = _run_bsemat(d_on)
    assert ba_on.exciton_qflag == 2
    assert ba_on.exciton_Q == pytest.approx([0.25, -0.5, 0.0])

    # (c) Off-grid finite Q = [0.1, 0.2, 0.0] on 4x4x4 with wfnq_co -> Qflag 0, negated shift.
    d_off = tmp_path / "q_offgrid.in"
    d_off.write_text(
        '[system]\ncoulomb_truncation = "none"\nkgrid = [4, 4, 4]\n'
        '[bse]\nnval = 4\nncond = 4\nexciton_q = [0.1, 0.2, 0.0]\n'
        '[bsemat]\nwfn_co = "WFN_co.h5"\nwfnq_co = "WFNq_co.h5"\n',
        encoding="utf-8",
    )
    poff = read_lorrax_input(str(d_off))
    assert poff["exciton_Q_shift"] == "0 -0.1 -0.2 0.0"
    ba_off = _run_bsemat(d_off)
    assert ba_off.exciton_qflag == 0
    assert ba_off.exciton_Q == pytest.approx([0.1, 0.2, 0.0])

    # (d) [bsemat] exciton_q overrides [bse] exciton_q cleanly.
    d_ov = tmp_path / "q_override.in"
    d_ov.write_text(
        '[system]\ncoulomb_truncation = "none"\nkgrid = [4, 4, 4]\n'
        '[bse]\nnval = 4\nncond = 4\nexciton_q = [0.25, 0.0, 0.0]\n'
        '[bsemat]\nwfn_co = "WFN_co.h5"\nexciton_q = [0.5, 0.25, 0.0]\n',
        encoding="utf-8",
    )
    bm_ov = extract_bsemat_toml(str(d_ov))
    assert bm_ov["exciton_q_shift"] == pytest.approx([2.0, -0.5, -0.25, 0.0])
    ba_ov = _run_bsemat(d_ov)
    assert ba_ov.exciton_qflag == 2 and ba_ov.exciton_Q == pytest.approx([0.5, 0.25, 0.0])

    # (e) [expert] exciton_q_shift and legacy INI exciton_Q_shift remain accepted.
    d_exp = tmp_path / "q_expert.in"
    d_exp.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[bse]\nnval = 4\nncond = 4\n'
        '[bsemat]\nwfn_co = "WFN_co.h5"\n'
        '[expert]\nexciton_q_shift = [2, -0.25, 0.0, 0.0]\n',
        encoding="utf-8",
    )
    ba_exp = _run_bsemat(d_exp)
    assert ba_exp.exciton_qflag == 2 and ba_exp.exciton_Q == pytest.approx([0.25, 0.0, 0.0])

    # (f) [bse] exciton_q_shift refuses cleanly guiding to exciton_q / [expert].
    d_ret = tmp_path / "q_retired.in"
    d_ret.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[bse]\nnval = 4\nncond = 4\nexciton_q_shift = [2, -0.25, 0.0, 0.0]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"GATE toml_retired_alias.*exciton_q"):
        read_lorrax_input(str(d_ret))

    # (g) [bsemat] unifies on nval/ncond and retires number_val_bands / number_cond_bands.
    for old_k in ("number_val_bands", "number_cond_bands"):
        d_bm = tmp_path / f"bm_{old_k}.in"
        d_bm.write_text(
            f'[bsemat]\nwfn_co = "WFN_co.h5"\n{old_k} = 4\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"GATE toml_retired_alias.*n(val|cond)"):
            extract_bsemat_toml(str(d_bm))


# ---------------------------------------------------------------------------
# 3. [bse] dipoles = true | false | "<path>" & coexistence with legacy keys
# ---------------------------------------------------------------------------

def test_bse_dipoles_tri_state_and_downfold_staging(tmp_path):
    """[bse] dipoles accepts true, false, and explicit path alongside dipole_file/use_velocity."""
    (tmp_path / "WFN.h5").write_bytes(b"stub")
    (tmp_path / "onebody.h5").write_bytes(b"stub")
    (tmp_path / "dipole.h5").write_bytes(b"stub")

    # (a) dipoles = true -> auto-discovers onebody.h5 (preferred over dipole.h5).
    d_true = tmp_path / "dip_true.in"
    d_true.write_text(
        '[system]\ncoulomb_truncation = "slab"\n[bse]\nnval = 4\nncond = 4\ndipoles = true\n',
        encoding="utf-8",
    )
    assert read_lorrax_input(str(d_true))["dipole_file"] == "onebody.h5"

    # (b) dipoles = false -> disables dipole discovery even when onebody.h5 & dipole.h5 exist.
    d_false = tmp_path / "dip_false.in"
    d_false.write_text(
        '[system]\ncoulomb_truncation = "slab"\n[bse]\nnval = 4\nncond = 4\ndipoles = false\n',
        encoding="utf-8",
    )
    p_false = read_lorrax_input(str(d_false))
    assert p_false["dipole_file"] == ""

    # (c) dipoles = "<path>" -> sets dipole_file to explicit path.
    d_path = tmp_path / "dip_path.in"
    d_path.write_text(
        '[system]\ncoulomb_truncation = "slab"\n[bse]\nnval = 4\nncond = 4\ndipoles = "custom/my_dip.h5"\n',
        encoding="utf-8",
    )
    assert read_lorrax_input(str(d_path))["dipole_file"] == "custom/my_dip.h5"

    # (d) Coexistence: dipole_file + use_velocity still work unchanged.
    d_leg = tmp_path / "dip_leg.in"
    d_leg.write_text(
        '[system]\ncoulomb_truncation = "slab"\n'
        '[bse]\nnval = 4\nncond = 4\ndipole_file = "dipole.h5"\nuse_velocity = true\n',
        encoding="utf-8",
    )
    p_leg = read_lorrax_input(str(d_leg))
    assert p_leg["dipole_file"] == "dipole.h5" and str(p_leg["use_velocity"]).lower() == "true"

    # (e) Contradictory dipoles = false + dipole_file refuses cleanly; bad types refuse cleanly.
    d_conflict = tmp_path / "dip_conflict.in"
    d_conflict.write_text(
        '[system]\ncoulomb_truncation = "slab"\n'
        '[bse]\nnval = 4\nncond = 4\ndipoles = false\ndipole_file = "dipole.h5"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE toml_duplicate_key"):
        read_lorrax_input(str(d_conflict))

    for bad_lit in ('""', "42"):
        d_bad = tmp_path / f"dip_bad_{bad_lit.strip(chr(34)) or 'empty'}.in"
        d_bad.write_text(
            f'[system]\ncoulomb_truncation = "slab"\n[bse]\nnval = 4\nncond = 4\ndipoles = {bad_lit}\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="GATE toml_invalid_value"):
            read_lorrax_input(str(d_bad))

    # (f) stage_downfold_bse_toml respects dipoles = false and resolves dipoles = "<path>".
    staged_off = stage_downfold_bse_toml(
        str(d_false),
        str(tmp_path / "downfold" / "interp_points.dat"),
        default_parent_present={"WFN.h5": True, "onebody.h5": True, "dipole.h5": True},
    )
    assert "dipoles = false" in staged_off
    assert "dipole_file" not in staged_off

    staged_custom = stage_downfold_bse_toml(
        str(d_path),
        str(tmp_path / "downfold" / "interp_points.dat"),
        default_parent_present={"WFN.h5": True, "onebody.h5": True},
    )
    assert f'dipoles = "{tmp_path / "custom" / "my_dip.h5"}"' in staged_custom
    assert "dipole_file" not in staged_custom


# ---------------------------------------------------------------------------
# 4. [downfold] output_restart default -> "downfold"
# ---------------------------------------------------------------------------

def test_downfold_output_restart_defaults_to_downfold(tmp_path):
    """[downfold] output_restart defaults cleanly to 'downfold' when omitted in lorrax.in."""
    deck = tmp_path / "lorrax.in"
    deck.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\nnumber_bands = 60\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\n'
        '[downfold]\nn_points = "auto"\ntolerance_mev = 1.0\n',
        encoding="utf-8",
    )
    df_raw = extract_downfold_toml(str(deck))
    assert df_raw["output_restart"] == "downfold"
    assert df_raw["source_restart"] == "."

    df_cfg = DownfoldConfig.from_input_file(str(deck))
    assert df_cfg.output_restart == str(tmp_path / "downfold")
    assert df_cfg.source_restart == str(tmp_path)

    # Explicit output_restart is honored verbatim.
    deck_exp = tmp_path / "lorrax_exp.in"
    deck_exp.write_text(
        '[system]\ncoulomb_truncation = "none"\n'
        '[gw]\nnumber_bands = 60\nnval = 4\nncond = 4\n'
        '[bse]\nnval = 4\nncond = 4\n'
        '[downfold]\noutput_restart = "custom_df"\nn_points = "auto"\n',
        encoding="utf-8",
    )
    assert extract_downfold_toml(str(deck_exp))["output_restart"] == "custom_df"
    assert DownfoldConfig.from_input_file(str(deck_exp)).output_restart == str(tmp_path / "custom_df")


# ---------------------------------------------------------------------------
# 5. bse_jax stage-row cleanup & exciton_bands banner/timing alignment
# ---------------------------------------------------------------------------

def test_bse_jax_stage_rows_and_exciton_bands_banner_timing(tmp_path, monkeypatch):
    """bse_jax routes eigensolve header via stage_row; exciton_bands uses driver='exciton-bands' and common.timing."""
    from bse import bse_jax, exciton_bands as exb
    from common import timing

    # 1. Zero stray log.info() calls inside bse_jax._preview_lanczos; stage_row("problem"/"solver") used instead.
    src = inspect.getsource(bse_jax._preview_lanczos)
    assert "log.info(" not in src
    assert 'stage_row(\n            "problem",' in src
    assert 'stage_row(\n                "solver",' in src

    # 2. exciton_bands banner aligns to driver="exciton-bands" and declarative _EXB_STAGES on common.timing.
    fake_rt = types.SimpleNamespace(process_index=0, process_count=1, facts={})
    monkeypatch.setattr(exb, "_ensure_runtime", lambda: fake_rt)
    monkeypatch.setattr(exb, "RUNTIME", fake_rt)
    exb._load_deps()
    sess = exb._open_session(str(tmp_path / "exb.out"))
    assert sess._report_labels["driver"] == "exciton-bands"
    assert sess._stages == exb._EXB_STAGES
    assert tuple(sec for _, sec in exb._EXB_STAGES) == (
        "exb.load_bse",
        "exb.htransform",
        "exb.exchange",
        "exb.direct_kernel",
        "exb.solve",
        "exb.outputs",
    )

    # _exb_timing_rows maps gathered cross-rank peaks via runtime.run_session._record_peak cleanly.
    monkeypatch.setattr(
        timing,
        "records",
        lambda: [
            {"name": "exb.solve", "peak": 1.0e9, "peak_ranks": [1.0e9, 2.5e9]},
            {"name": "exb.load_bse", "peak": 0.5e9, "peak_ranks": None},
        ],
    )
    rows = dict(
        (lbl, (sec, peak))
        for lbl, sec, peak in exb._exb_timing_rows({"load_bse": 1.2, "solve_scan_cold": 4.5})
    )
    assert rows["read inputs & restart"] == (1.2, 0.5e9)
    assert rows["Q-path Davidson solve"] == (4.5, 2.5e9)
