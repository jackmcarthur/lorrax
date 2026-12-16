"""Unit tests for structured ``gw.restart_state`` checklist and output reconciliation."""
from __future__ import annotations

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from file_io.commit_state import set_commit_state
from gw.restart_state import (
    DiskStatus,
    PlannedAction,
    RestartMode,
    format_preprocessing_checklist,
    format_restart_checklist,
    parse_restart_mode,
    probe_preprocessing_state,
    probe_restart_state,
)


def _dummy_wfn(nbands=20, nelec=8):
    return SimpleNamespace(kgrid=(2, 2, 2), nbands=nbands, nelec=nelec, ecutwfc=20.0)


def _dummy_sym(nk_ibz=3):
    return SimpleNamespace(nk_ibz=nk_ibz)


def _dummy_cfg(tmp_path, *, restart="off", write_zeta=False, compute_mode="tangential",
               qp_solver="one_shot_dft", bispinor=False, write_poles=False, write_wfn=False,
               scr_cut=None):
    mode, do_p = parse_restart_mode(restart)
    return SimpleNamespace(
        input_dir=str(tmp_path),
        restart=(mode is RestartMode.ON),
        restart_mode=mode,
        do_preprocessing=do_p,
        bispinor=bispinor,
        ncond=4,
        number_bands=16,
        compute_mode=compute_mode,
        qp_solver=qp_solver,
        write_restart_tensors=True,
        write_zeta_file=write_zeta,
        head=SimpleNamespace(head_correction="full", bare_coulomb_cutoff=20.0, screened_coulomb_cutoff=scr_cut),
        sc=SimpleNamespace(max_iter=6),
        debug=SimpleNamespace(
            write_poles=write_poles,
            write_wfn_h5=write_wfn,
            write_qsgw_datasets=False,
            sigma_omega_grid_debug=False,
        ),
        paths=SimpleNamespace(
            wfn_file=str(tmp_path / "WFN.h5"),
            centroids_file=str(tmp_path / "interp_points.dat"),
            centroids_file_current=str(tmp_path / "interp_points_current.dat"),
            kin_ion_file=str(tmp_path / "kin_ion.h5"),
            parallel_transport_file=str(tmp_path / "parallel_transport.h5"),
            sigma_omega_h5_file=str(tmp_path / "sigma_mnk.h5"),
        ),
    )


def test_parse_restart_mode_variants():
    assert parse_restart_mode(False) == (RestartMode.OFF, False)
    assert parse_restart_mode("fresh") == (RestartMode.OFF, False)
    assert parse_restart_mode(True) == (RestartMode.ON, False)
    assert parse_restart_mode("auto") == (RestartMode.AUTO, False)
    assert parse_restart_mode("do_preprocessing") == (RestartMode.DO_PREPROCESSING, True)
    with pytest.raises(ValueError, match="GATE restart_invalid_value"):
        parse_restart_mode("bogus")


def test_probe_preprocessing_state_detects_missing_and_onebody_groups(tmp_path):
    cfg = _dummy_cfg(tmp_path, restart="do_preprocessing", qp_solver="self_consistent")
    plan = probe_preprocessing_state(cfg, wfn=_dummy_wfn(), sym=_dummy_sym())
    assert plan.need_interp_points_charge is True
    assert plan.need_interp_points_current is False
    assert plan.need_onebody_groups == ("kin_ion", "dipole", "parallel_transport")
    txt = "\n".join(format_preprocessing_checklist(plan, base_dir=str(tmp_path)))
    assert "PREPROCESSING CHECKLIST" in txt
    assert "will run" in txt

    # Populate interp_points.dat + onebody.h5 with committed groups
    (tmp_path / "interp_points.dat").write_text("0 0 0\n1 0 0\n", encoding="utf-8")
    with h5py.File(tmp_path / "onebody.h5", "w") as h5:
        set_commit_state(h5, True)
        g_k = h5.create_group("kin_ion")
        ds_k = g_k.create_dataset("kin_ion", data=np.zeros((3, 12, 12), dtype=np.complex128))
        ds_k.attrs["nb"] = 12
        g_d = h5.create_group("dipole")
        g_d.create_dataset("dipole_cart", data=np.zeros((3, 8, 16, 16), dtype=np.complex128))
        g_p = h5.create_group("parallel_transport")
        g_p.create_dataset("links_ibz", data=np.zeros((3, 1, 12, 12), dtype=np.complex128))
        g_p.create_dataset("complete", data=np.int32(1))
        g_p.create_dataset("band_stop", data=np.int32(12))

    plan2 = probe_preprocessing_state(cfg, wfn=_dummy_wfn(), sym=_dummy_sym())
    assert plan2.need_interp_points_charge is False
    assert plan2.need_onebody_groups == ()
    assert plan2.resolved_onebody_path == str(tmp_path / "onebody.h5")


def test_probe_restart_state_reconciles_missing_zeta_and_partial_w0(tmp_path):
    tdir = tmp_path / "tmp"
    tdir.mkdir()
    bundle = tdir / "interactions.h5"
    with h5py.File(bundle, "w") as h5:
        set_commit_state(h5, True)
        ds_v = h5.create_dataset("V_qmunu", data=np.zeros((4, 8, 8), dtype=np.complex128))
        ds_v.attrs["V_ready"] = True
        ds_w = h5.create_dataset("W0_qmunu", data=np.zeros((4, 8, 8), dtype=np.complex128))
        ds_w.attrs["W0_ready"] = False

    cfg = _dummy_cfg(tmp_path, restart=True, write_zeta=True, compute_mode="x_only", write_wfn=True)
    meta = SimpleNamespace(n_rmu=8)
    plan = probe_restart_state(
        cfg, wfn=_dummy_wfn(), sym=_dummy_sym(), meta=meta, band_slices=None,
        centroid_basis=None, tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan.fatal_errors == ()
    assert plan.reuse_isdf_tensors is True
    assert plan.need_backfill_zeta_channels == (0,)
    assert plan.need_write_wfn_qp is True
    zeta_check = next(c for c in plan.checks if c.key == "zeta")
    assert zeta_check.disk_status is DiskStatus.MISSING
    assert zeta_check.action is PlannedAction.BACKFILL
    txt = "\n".join(format_restart_checklist(plan, base_dir=str(tmp_path)))
    assert "will backfill" in txt
    assert "V_q 4/4 q ready" in txt

    # Screened restart on V_q-only bundle schedules W0 append
    cfg_scr = _dummy_cfg(tmp_path, restart=True, write_zeta=False, compute_mode="tangential", write_poles=True)
    plan_scr = probe_restart_state(
        cfg_scr, wfn=_dummy_wfn(), sym=_dummy_sym(), meta=meta, band_slices=None,
        centroid_basis=None, tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan_scr.reuse_isdf_tensors is True
    assert plan_scr.need_append_w0 is True
    assert plan_scr.need_export_poles is True
    assert plan_scr.need_backfill_zeta_channels == ()

    # Missing V_scr when screened_coulomb_cutoff splits V refuses strictly on restart=true
    cfg_cut = _dummy_cfg(tmp_path, restart=True, compute_mode="tangential", scr_cut=10.0)
    plan_cut = probe_restart_state(
        cfg_cut, wfn=_dummy_wfn(), sym=_dummy_sym(), meta=meta, band_slices=None,
        centroid_basis=None, tensors_filename=str(bundle), tmp_dir=str(tdir),
    )
    assert plan_cut.reuse_isdf_tensors is False
    assert any("V_qmunu_scr" in e for e in plan_cut.fatal_errors)
