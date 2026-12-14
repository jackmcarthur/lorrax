"""Wave 31.5 R3 unit tests: UX, preflight, WARNING classification, config/downfold/epsmat,
W0_lr_bare provenance, eqp_bgw, qe2wfn, tangential_store, dipole, hdf5_owner,
rotate_wfn_to_qp, kin_ion_io, get_dipole_mtxels, and docs/quickstart.md.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. input_preflight.py & head_correction.py
# ---------------------------------------------------------------------------

def test_input_preflight_remedies_and_fused_semicore_eqp(tmp_path):
    from common.input_preflight import (
        InputFileSpec,
        _REMEDIES,
        _inspect_eqp,
        validate_input_files,
    )

    assert "write_zeta_file = true" in _REMEDIES["zeta"]
    assert "write_zeta = true" not in _REMEDIES["zeta"]
    assert "python -m file_io.qe2wfn" in _REMEDIES["wfn"]
    assert "pw2bgw" in _REMEDIES["wfn"]

    # Fused deep-semicore BGW (2i8, 2f15.9) rows where E <= -1000 eV fuse adjacent tokens.
    eqp = tmp_path / "eqp1.dat"
    eqp.write_text(
        "  0.000000000  0.000000000  0.000000000       3\n"
        f"{1:8d}{1:8d}{-1031.650469281:15.9f}{-1032.123456789:15.9f}\n"
        f"{1:8d}{2:8d}{-100.123456789:15.9f}{-1001.234567890:15.9f}\n"
        f"{1:8d}{3:8d}{1.234567890:15.9f}{1.987654321:15.9f}\n"
        "# provenance footer\n",
        encoding="utf-8",
    )
    sp = InputFileSpec("QP corrections", str(eqp), kind="eqp", min_bands=3)
    detail, err = _inspect_eqp(str(eqp), sp)
    assert err is None
    assert "1 k" in detail and "bands [1:3]" in detail

    # Free-format short rows still work via .split() fallback.
    eqp_short = tmp_path / "eqp_short.dat"
    eqp_short.write_text("0.0 0.0 0.0 2\n1 4 -1.0 -1.1\n1 5 1.0 1.2\n", encoding="utf-8")
    detail2, err2 = _inspect_eqp(
        str(eqp_short), InputFileSpec("QP corrections", str(eqp_short), kind="eqp", min_bands=5),
    )
    assert err2 is None
    assert "bands [4:5]" in detail2

    # Multiple missing inputs join ALL collected errors (not just errs[0]).
    with pytest.raises(ValueError) as exc_info:
        validate_input_files(
            [
                InputFileSpec("dipole", str(tmp_path / "missing_dipole.h5"), kind="dipole"),
                InputFileSpec("kin_ion", str(tmp_path / "missing_kin.h5"), kind="kin_ion"),
            ],
            strict=True,
            collective=False,
        )
    msg = str(exc_info.value)
    assert "missing_dipole.h5" in msg
    assert "missing_kin.h5" in msg


def test_input_preflight_need_W_rejects_vq_only_and_checks_kin_ion_prov(tmp_path, monkeypatch):
    from common.input_preflight import InputFileSpec, _inspect_h5, validate_input_files
    from file_io.commit_state import set_commit_state

    # V_q-only restart must be rejected when need_W=True, accepted when need_W=False.
    vq_only = tmp_path / "isdf_vq_only.h5"
    with h5py.File(vq_only, "w") as f:
        set_commit_state(f, True)
        f.create_dataset("V_q", data=np.zeros((1, 4, 4), dtype=np.complex128))
    detail, err = _inspect_h5(str(vq_only), InputFileSpec("restart", str(vq_only), kind="restart", need_W=True))
    assert err is not None and "missing screened W" in err
    detail_ok, err_ok = _inspect_h5(str(vq_only), InputFileSpec("restart", str(vq_only), kind="restart", need_W=False))
    assert err_ok is None and "4 centroids" in detail_ok

    # W0_qmunu with W0_ready=False must refuse; W0_ready=True passes.
    w0_unready = tmp_path / "isdf_w0_unready.h5"
    with h5py.File(w0_unready, "w") as f:
        set_commit_state(f, True)
        ds = f.create_dataset("W0_qmunu", data=np.zeros((1, 4, 4), dtype=np.complex128))
        ds.attrs["W0_ready"] = False
    _, err_unready = _inspect_h5(str(w0_unready), InputFileSpec("restart", str(w0_unready), kind="restart", need_W=True))
    assert err_unready is not None and "W0_ready=False" in err_unready

    with h5py.File(w0_unready, "r+") as f:
        f["W0_qmunu"].attrs["W0_ready"] = True
    _, err_ready = _inspect_h5(str(w0_unready), InputFileSpec("restart", str(w0_unready), kind="restart", need_W=True))
    assert err_ready is None

    # kin_ion accepts prov_wfn_sha256 (on dataset OR root) as well as wfn_fingerprint.
    ki = tmp_path / "kin_ion.h5"
    with h5py.File(ki, "w") as f:
        set_commit_state(f, True)
        f.attrs["prov_wfn_sha256"] = "abc1234567890"
        ds = f.create_dataset("kin_ion", data=np.zeros((2, 4, 4), dtype=np.complex128))
        ds.attrs["nk"] = 2
        ds.attrs["nb"] = 4
    det_ki, err_ki = _inspect_h5(
        str(ki),
        InputFileSpec("kin_ion", str(ki), kind="kin_ion", expected_wfn_fingerprint="abc1234567890"),
    )
    assert err_ki is None and "WFN ok" in det_ki
    _, err_ki_bad = _inspect_h5(
        str(ki),
        InputFileSpec("kin_ion", str(ki), kind="kin_ion", expected_wfn_fingerprint="deadbeef0000"),
    )
    assert err_ki_bad is not None and "mismatch" in err_ki_bad

    # validate_input_files(collective=True) must propagate rank0_read failures instead of falling back to _run().
    import common.collectives as coll

    def _boom(*_a, **_k):
        raise RuntimeError("coord store unavailable")

    monkeypatch.setattr(coll, "rank0_read", _boom)
    with pytest.raises(RuntimeError, match="coord store unavailable"):
        validate_input_files(
            [InputFileSpec("deck", str(vq_only), kind="deck")],
            strict=True,
            collective=True,
        )


def test_head_correction_hl_analytic_remedy_key():
    from gw.head_correction import fit_head_hl_analytic

    with pytest.raises(ValueError, match="ppm_head_omega_h_ry") as exc_info:
        fit_head_hl_analytic(vc0=1.0, wcoul0_static=0.5, omega_p_sq_ry=1.0, sys_dim=2)
    assert "set head_omega_h_ry" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 2. WARNING [unclassified] elimination, read_eqp_table, format_host_mem_line
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw_text,expected_id",
    [
        (
            "RuntimeWarning: memory over budget at chi0_W: local needs 12.0 GB/rank, room 10.0 GB/rank, within the allocator limit 14.0 GB/rank; continuing (an OOM is possible)",
            "memory_over_budget",
        ),
        (
            "RuntimeWarning: memory: dyson priced over the limit (local 45.0 GB/rank over 36.0 GB/rank); estimated minimum P = 16",
            "memory_over_allocator_limit",
        ),
        (
            "RuntimeWarning: memory_per_device_gb = 80 exceeds the memory model's 35.10 GB on this card (linalg = local); running at 35.10 GB",
            "memory_budget_clamped",
        ),
        (
            "RuntimeWarning: SYMMETRY PROVENANCE WARNING: no authenticated QE data-file-schema.xml is available at SymMaps initialization (missing).",
            "symmetry_schema_missing",
        ),
        (
            "RuntimeWarning: SymMaps: global time reversal is OFF for this WFN (no QE schema found).",
            "time_reversal_off",
        ),
        (
            "RuntimeWarning: two-component TRS reference check failed to run on WFN.h5: OSError('bad'). Global time reversal is disabled.",
            "time_reversal_off",
        ),
        (
            "DeprecationWarning: Input key 'chunk_size' is no longer supported and will be ignored.",
            "deprecated_deck_key",
        ),
        (
            "DeprecationWarning: Input key 'self_consistent' is deprecated; it is honored via qp_solver = auto.",
            "deprecated_deck_key",
        ),
        (
            "RuntimeWarning: tangential round: local eigh returned non-finite eigenpairs at q=[0]; re-solved the round by Jacobi",
            "tangential_eigh_jacobi_fallback",
        ),
        (
            "RuntimeWarning: tangential CT round: local eigh returned non-finite eigenpairs; re-solved the round by Jacobi",
            "tangential_eigh_jacobi_fallback",
        ),
        (
            "RuntimeWarning: the density moved by 2.345e-04 (relative) under the space-group average.",
            "rho_symmetrization_drift",
        ),
        (
            "RuntimeWarning: rho symmetrisation is UNAVAILABLE on the (8, 8, 8) grid: ValueError('bad').",
            "rho_symmetrization_drift",
        ),
        (
            "RuntimeWarning: ResidentBank: Wc and any later field the filesystem refuses (capacity) are held in host memory",
            "tangential_store_host_spill",
        ),
        (
            "RuntimeWarning: lorrax_ffi: pre-opening cuda accelerator leg before host failed (FfiAbiMismatch: bad); continuing with host leg only",
            "ffi_accelerator_preopen_failed",
        ),
    ],
)
def test_legacy_message_classifies_all_service_warnings(raw_text, expected_id):
    from common.production_report import _legacy_message

    msg, _quiet = _legacy_message(raw_text)
    assert msg.id == expected_id
    assert msg.id != "unclassified"


def test_zero_bare_log_warnings_in_r3_owned_files():
    """Every .warning(...) call in our owned files must pass structured extra=message(...)."""
    owned = [
        "src/common/input_preflight.py",
        "src/common/production_report.py",
        "src/common/gpu_utils.py",
        "src/common/wfn_transforms.py",
        "src/common/jax_profile.py",
        "src/gw/production_report.py",
        "src/gw/gw_config.py",
        "src/gw/head_correction.py",
        "src/gw/downfold_config.py",
        "src/gw/downfold_cli.py",
        "src/gw/downfold_run.py",
        "src/gw/epsmat_config.py",
        "src/gw/gw_jax.py",
        "src/gw/gw_init.py",
        "src/gw/gw_init_vcoul.py",
        "src/gw/lr_channels.py",
        "src/gw/v_q_g_flat.py",
        "src/gw/eqp_bgw.py",
        "src/gw/kin_ion_io.py",
        "src/gw/ppm_sigma.py",
        "src/gw/sigma_dispatch.py",
        "src/gw/tangential_recipe.py",
        "src/gw/screening.py",
        "src/centroid/kmeans_cli.py",
        "src/file_io/restart_bundle.py",
        "src/file_io/qe2wfn.py",
        "src/file_io/tangential_store.py",
        "src/file_io/dipole.py",
        "src/file_io/hdf5_owner.py",
        "src/postprocess/rotate_wfn_to_qp.py",
        "src/psp/get_dipole_mtxels.py",
        "src/ffi/common/ffi_loader.py",
    ]
    bare: list[str] = []
    for rel in owned:
        path = _REPO_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "warning"
            ):
                kw_names = {kw.arg for kw in node.keywords}
                if "extra" not in kw_names:
                    bare.append(f"{rel}:{node.lineno}")
    assert bare == [], f"Found bare .warning() calls without extra=: {bare}"


def test_gw_report_read_eqp_table_fused_semicore_and_gpu_utils_units(tmp_path):
    from common.gpu_utils import format_host_mem_line
    from gw.production_report import read_eqp_table

    eqp = tmp_path / "eqp1.dat"
    eqp.write_text(
        "  0.000000000  0.000000000  0.000000000       2\n"
        f"{1:8d}{1:8d}{-1050.123456789:15.9f}{-1051.987654321:15.9f}\n"
        f"{1:8d}{2:8d}{-2.500000000:15.9f}{-2.100000000:15.9f}\n",
        encoding="utf-8",
    )
    parsed = read_eqp_table(str(eqp))
    assert parsed is not None
    labels, bands, e_dft, e_qp = parsed
    np.testing.assert_array_equal(labels, [1])
    np.testing.assert_array_equal(bands, [1, 2])
    np.testing.assert_allclose(e_dft[0], [-1050.123456789, -2.5], atol=1e-9)
    np.testing.assert_allclose(e_qp[0], [-1051.987654321, -2.1], atol=1e-9)

    mem_line = format_host_mem_line("test_stage")
    assert "GiB" not in mem_line
    assert mem_line.count(" GB") == 2


# ---------------------------------------------------------------------------
# 3. Config, Downfold, Epsmat & cli_main() wrappers
# ---------------------------------------------------------------------------

def test_gw_config_hardening_gates(tmp_path):
    from gw.gw_config import LorraxConfig, read_lorrax_input

    # (a) head_dense_file skips sc_head_update auto-promotion even when dipole.h5/parallel_transport.h5 exist.
    (tmp_path / "dipole.h5").write_bytes(b"placeholder")
    (tmp_path / "parallel_transport.h5").write_bytes(b"placeholder")
    (tmp_path / "dense_head.h5").write_bytes(b"placeholder")
    deck_hd = tmp_path / "hd.in"
    deck_hd.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = tangential\n"
        "qp_solver = self_consistent\n"
        "nval = 1\n"
        "ncond = 2\n"
        "number_bands = 6\n"
        "head_dense_file = dense_head.h5\n",
        encoding="utf-8",
    )
    cfg_hd = LorraxConfig.from_input_file(
        str(deck_hd), print_fn=lambda *_: None, resolve_hardware=False,
    )
    assert cfg_hd.sc.head_update == "off"

    # (b) bare_transverse metal with parallel_transport.h5 but NO dipole.h5 stays off (not dft_velocity!).
    d_bt = tmp_path / "bt_no_dip"
    d_bt.mkdir()
    (d_bt / "parallel_transport.h5").write_bytes(b"placeholder")
    deck_bt = d_bt / "bt.in"
    deck_bt.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = tangential\n"
        "qp_solver = self_consistent\n"
        "bispinor = true\n"
        "bispinor_gw = bare_transverse\n"
        "occ_smearing_width_ry = 0.01\n"
        "nval = 1\n"
        "ncond = 2\n"
        "number_bands = 6\n",
        encoding="utf-8",
    )
    cfg_bt_off = LorraxConfig.from_input_file(
        str(deck_bt), print_fn=lambda *_: None, resolve_hardware=False,
    )
    assert cfg_bt_off.sc.head_update == "off"

    # Once dipole.h5 is present, it downgrades cleanly to dft_velocity.
    (d_bt / "dipole.h5").write_bytes(b"placeholder")
    cfg_bt_vel = LorraxConfig.from_input_file(
        str(deck_bt), print_fn=lambda *_: None, resolve_hardware=False,
    )
    assert cfg_bt_vel.sc.head_update == "dft_velocity"

    # (c) tangential + bgw_metal_q0_treatment = bgw_q0shift refuses at parse time.
    deck_q0 = tmp_path / "q0.in"
    deck_q0.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = tangential\n"
        "bgw_metal_q0_treatment = bgw_q0shift\n"
        "nval = 1\n"
        "ncond = 2\n"
        "number_bands = 6\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE bgw_q0shift_requires_mpa"):
        LorraxConfig.from_input_file(str(deck_q0), print_fn=lambda *_: None, resolve_hardware=False)

    # (d) contour_deformation + cd_chi0_band_windows = auto + occ_smearing_width_ry refuses at parse time.
    deck_cd = tmp_path / "cd.in"
    deck_cd.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "compute_mode = mpa\n"
        "sigma_frequency_integration = contour_deformation\n"
        "head_correction = off\n"
        "linalg = local\n"
        "use_band_extrapolation = false\n"
        "occ_smearing_width_ry = 0.01\n"
        "cd_chi0_band_windows = auto\n"
        "nval = 1\n"
        "ncond = 2\n"
        "number_bands = 6\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE cd_chi0_band_windows_metal"):
        read_lorrax_input(str(deck_cd))

    # (e) unwired screened_coulomb_cutoff refuses cleanly, while ecutrho remains accepted.
    deck_scc = tmp_path / "scc.in"
    deck_scc.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "screened_coulomb_cutoff = 15.0\n"
        "nval = 1\n"
        "ncond = 2\n"
        "number_bands = 6\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"GATE screened_coulomb_cutoff_unwired.*zeta_cutoff.*bare_coulomb_cutoff"):
        read_lorrax_input(str(deck_scc))

    deck_ecutrho = tmp_path / "ecutrho.in"
    deck_ecutrho.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "ecutrho = 80.0\n"
        "nval = 1\n"
        "ncond = 2\n"
        "number_bands = 6\n",
        encoding="utf-8",
    )
    parsed_er = read_lorrax_input(str(deck_ecutrho))
    assert float(parsed_er["ecutrho"]) == 80.0


def test_downfold_bgw_aware_parent_parsing_and_epsmat_bool(tmp_path):
    from gw.downfold_cli import resolve_downfold_linalg
    from gw.downfold_config import (
        _is_cohsex_ini,
        _read_parent_bse_band_counts,
        discover_parent_input_file,
    )
    from gw.downfold_run import stage_bse_deck
    from gw.epsmat_config import read_epsmat_input

    parent_dir = tmp_path / "gw_run"
    parent_dir.mkdir()
    (parent_dir / "tmp").mkdir()
    parent_deck = parent_dir / "gw.in"
    parent_deck.write_text(
        "[cohsex]\n"
        "wfn_file = WFN.h5\n"
        "sys_dim = 3\n"
        "linalg = distributed\n"
        "full_bse\n"
        "number_val_bands_fine 4\n"
        "number_cond_bands_fine 6\n"
        "K_POINTS {crystal_b}\n"
        "2\n"
        "0.0 0.0 0.0 10\n"
        "0.5 0.0 0.0 1\n",
        encoding="utf-8",
    )
    assert _is_cohsex_ini(str(parent_deck)) is True
    assert discover_parent_input_file(str(parent_dir / "tmp")) == str(parent_deck.resolve())
    assert _read_parent_bse_band_counts(str(parent_deck)) == (4, 6)
    cfg_stub = SimpleNamespace(linalg=None, parent_input_file=str(parent_deck))
    assert resolve_downfold_linalg(cfg_stub) == "distributed"

    out_dir = tmp_path / "df_out"
    out_dir.mkdir()
    staged = stage_bse_deck(
        str(parent_deck), str(out_dir), child_centroids_file=str(out_dir / "c.txt"),
    )
    txt = Path(staged).read_text(encoding="utf-8")
    assert "full_bse = true" in txt
    assert "number_val_bands_fine = 4" in txt

    # epsmat_config boolean coercion for verbose = false / true
    em_false = tmp_path / "em_false.in"
    em_false.write_text(
        "[epsmat]\n"
        "source_restart = /tmp/src\n"
        "parent_input_file = /tmp/gw.in\n"
        "output_dir = /tmp/out\n"
        "verbose = false\n",
        encoding="utf-8",
    )
    parsed_f = read_epsmat_input(str(em_false))
    assert parsed_f["verbose"] is False

    em_true = tmp_path / "em_true.in"
    em_true.write_text(
        "[epsmat]\n"
        "source_restart = /tmp/src\n"
        "parent_input_file = /tmp/gw.in\n"
        "output_dir = /tmp/out\n"
        "verbose = true\n",
        encoding="utf-8",
    )
    assert read_epsmat_input(str(em_true))["verbose"] is True


def test_cli_main_wrappers_and_gw_jax_required_input():
    import centroid.kmeans_cli as kmeans_cli
    import file_io.qe2wfn as qe2wfn
    import gw.downfold_cli as downfold_cli
    import gw.gw_jax as gw_jax
    import gw.kin_ion_io as kin_ion_io
    import postprocess.rotate_wfn_to_qp as rotate_wfn_to_qp
    import psp.get_dipole_mtxels as get_dipole_mtxels

    # gw_jax requires -i/--input (no stale cohsex_test.in default).
    with pytest.raises(SystemExit) as exc_info:
        gw_jax.build_parser().parse_args([])
    assert exc_info.value.code == 2

    for mod in (
        gw_jax,
        kmeans_cli,
        downfold_cli,
        kin_ion_io,
        get_dipole_mtxels,
        qe2wfn,
        rotate_wfn_to_qp,
    ):
        assert callable(getattr(mod, "cli_main", None)), f"{mod.__name__} missing cli_main"
        with pytest.raises(SystemExit) as exc_bad:
            mod.cli_main(["--definitely-not-a-valid-flag-w31r3"])
        assert exc_bad.value.code == 2
        with pytest.raises(SystemExit) as exc_help:
            mod.cli_main(["-h"])
        assert exc_help.value.code == 0


# ---------------------------------------------------------------------------
# 4. Real W0_lr_bare provenance wiring & eqp_bgw / restart_bundle fixes
# ---------------------------------------------------------------------------

def test_w0_lr_bare_provenance_roundtrip_and_lr_channels_begin(tmp_path):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.collectives import spill_to_host
    from file_io.restart_bundle import open_restart_bundle_v3_session, read_bare_lr_channels
    from gw import lr_channels
    from gw import restart_q_storage as rqs

    devs = jax.devices()
    mesh = (
        Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
        if len(devs) >= 4 else Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))
    )
    n_rmu = 4
    q_frac = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    bvec = np.diag([1.0, 1.0, 0.5])
    gvec = np.array([[[0, 0, 0]]], dtype=np.int32)
    F_dev = jax.device_put(
        np.ones((1, 1, n_rmu), dtype=np.complex128),
        NamedSharding(mesh, P(None, None, ("x", "y"))),
    )
    bare_payload = dict(
        F_spill=spill_to_host(F_dev),
        q_frac=q_frac,
        bvec=bvec,
        cell_volume=120.0,
        sys_dim=3,
        n_z=0,
        gvec=gvec,
        n_rmu=n_rmu,
        centroid_md5="md5_cent_good",
        zeta_cutoff=25.0,
        wfn_id="wfn_fp_good",
        mesh_shape=(int(mesh.shape["x"]), int(mesh.shape["y"])),
        device_ids=tuple(int(d.id) for d in np.asarray(mesh.devices).flat),
    )

    h5_path = tmp_path / "isdf_tensors_4.h5"
    sess = open_restart_bundle_v3_session(
        str(h5_path),
        mesh=mesh,
        n_rmu_logical=n_rmu,
        bare_lr_channels=bare_payload,
        kgrid=(1, 1, 1),
        mode="w",
    )
    sess.close()

    restored = read_bare_lr_channels(str(h5_path), mesh=mesh)
    assert restored is not None
    assert restored["centroid_md5"] == "md5_cent_good"
    assert restored["zeta_cutoff"] == pytest.approx(25.0)
    assert restored["wfn_id"] == "wfn_fp_good"

    # Legacy unstamped W0_lr_bare still reads back cleanly without crashing.
    with h5py.File(h5_path, "r+") as f:
        for k in ("centroid_md5", "zeta_cutoff", "wfn_id"):
            del f["W0_lr_bare"].attrs[k]
    restored_legacy = read_bare_lr_channels(str(h5_path), mesh=mesh)
    assert restored_legacy is not None
    assert "centroid_md5" not in restored_legacy

    # lr_channels.begin derives bvec/zeta_cutoff/wfn_id from wfn when meta lacks .bvec,
    # and rejects a mismatched stamped W0_lr_bare!
    from file_io.wfn_basis import centroid_table_md5

    cent_idx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32)
    fft_grid = (4, 4, 4)
    good_cent_md5 = centroid_table_md5(cent_idx, fft_grid, fft_grid)
    basis_stub = SimpleNamespace(
        lattice=fft_grid,
        n_logical=n_rmu,
        pack_axis=lambda arr, _ax: arr,
    )
    meta_no_bvec = SimpleNamespace(
        sys_dim=3, n_rmu=n_rmu, kgrid=(1, 1, 1), fft_grid=fft_grid,
        cell_volume=120.0, mu_basis=basis_stub,
        nk_tot=1, nspin=1, nspinor=1, nspinor_wfnfile=1,
    )
    wfn_good = SimpleNamespace(
        blat=1.0, bvec=bvec, cell_volume=120.0, ecutwfc=25.0,
    )
    cfg = SimpleNamespace(
        input_dir=str(tmp_path),
        restart=False,
        write_restart_tensors=False,
        head=SimpleNamespace(mc_average_vcoul_body=False, zeta_cutoff=None),
    )
    chi0 = jax.device_put(
        np.zeros((1, n_rmu, n_rmu), dtype=np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    wedge = ({"q_irr_frac": q_frac}, None)

    # Mismatched bvec on wfn must be rejected by lr_channels.begin even when meta has no .bvec!
    wfn_bad_bvec = SimpleNamespace(
        blat=1.0, bvec=2.0 * bvec, cell_volume=120.0, ecutwfc=25.0,
    )
    rqs.clear_bare_lr_channels()
    bare_stamped = dict(restored, centroid_md5=good_cent_md5, zeta_cutoff=25.0, wfn_id="wfn_fp_good")
    rqs.deposit_bare_lr_channels(bare_stamped)
    try:
        res_bad_bvec = lr_channels.begin(
            chi0, config=cfg, meta=meta_no_bvec, sym=None,
            centroid_indices=cent_idx, wedge=wedge, mesh_xy=mesh, wfn=wfn_bad_bvec,
        )
        assert res_bad_bvec is None

        # Mismatched zeta_cutoff (from wfn.ecutwfc) must also be rejected!
        wfn_bad_zcut = SimpleNamespace(
            blat=1.0, bvec=bvec, cell_volume=120.0, ecutwfc=10.0,
        )
        res_bad_zcut = lr_channels.begin(
            chi0, config=cfg, meta=meta_no_bvec, sym=None,
            centroid_indices=cent_idx, wedge=wedge, mesh_xy=mesh, wfn=wfn_bad_zcut,
        )
        assert res_bad_zcut is None

        # Exact match succeeds!
        res_ok = lr_channels.begin(
            chi0, config=cfg, meta=meta_no_bvec, sym=None,
            centroid_indices=cent_idx, wedge=wedge, mesh_xy=mesh, wfn=wfn_good,
        )
        assert res_ok is not None
    finally:
        rqs.clear_bare_lr_channels()


def test_eqp_bgw_gates_and_read_bgw_eqp_validation(tmp_path):
    from file_io.restart_bundle import read_bgw_eqp
    from gw.eqp_bgw import (
        ON_SHELL_AT_DFT,
        ON_SHELL_AT_EVAL,
        ON_SHELL_COVERED,
        ON_SHELL_DSIGMA,
        _eqp_body_fields,
        assemble_eqp,
        write_bgw_eqp,
    )

    k = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    # 15-char width overflow refuses for <= -10000 and >= 100000
    with pytest.raises(ValueError, match="GATE eqp_width_overflow"):
        write_bgw_eqp(
            str(tmp_path / "overflow_neg.dat"),
            k, np.array([[-10000.0]]), np.array([[-10000.0]]), band_offset=0,
        )
    with pytest.raises(ValueError, match="GATE eqp_width_overflow"):
        write_bgw_eqp(
            str(tmp_path / "overflow_pos.dat"),
            k, np.array([[100000.0]]), np.array([[100000.0]]), band_offset=0,
        )
    # Deep semicore -1050 eV fits in 15 chars and writes cleanly
    deep_path = tmp_path / "deep.dat"
    write_bgw_eqp(
        str(deep_path),
        k, np.array([[-1050.5]]), np.array([[-1051.25]]), band_offset=0,
    )
    assert deep_path.is_file()

    # nspin > 1 with 2D e_dft refuses instead of duplicating spin-1 rows
    with pytest.raises(ValueError, match="GATE eqp_nspin_2d_refused"):
        write_bgw_eqp(
            str(tmp_path / "spin2.dat"),
            k, np.array([[-1.0]]), np.array([[-1.1]]), band_offset=0, nspin=2,
        )

    # _eqp_body_fields rejects overflow bleeding past col 46, accepts space-separated trailing columns
    assert _eqp_body_fields(f"{1:8d}{1:8d}{-10000.0:15.9f}{-10000.0:15.9f}\n") is None
    assert _eqp_body_fields(f"{1:8d}{1:8d}{-1050.5:15.9f}{-1051.25:15.9f}  0.850\n") is not None

    # assemble_eqp refuses mismatched eval energies against on-shell receipt energies
    on_shell = np.zeros((4, 1, 2), dtype=np.complex128)
    on_shell[ON_SHELL_AT_DFT] = -0.2
    on_shell[ON_SHELL_AT_EVAL] = -0.2
    on_shell[ON_SHELL_DSIGMA] = -0.2
    on_shell[ON_SHELL_COVERED] = 1.0
    e_dft = np.array([[-5.0, 2.0]])
    with pytest.raises(ValueError, match="GATE eqp_on_shell_eval_energies_mismatch"):
        assemble_eqp(
            kpoints_irr_frac=k,
            band_offset=0,
            e_dft_ev=e_dft,
            kin_ion_diag_ev=e_dft + 5.0,
            hartree_diag_ev=np.zeros_like(e_dft),
            sigma_x_diag_ev=np.zeros_like(e_dft),
            sigma_c_on_shell=on_shell,
            e_dft_rel_ev=e_dft,
            e_eval_ev=e_dft + 0.5,
            e_eval_rel_ev=e_dft + 0.5,
            on_shell_eval_rel_ev=e_dft,
            mean_field_gate=False,
        )

    # read_bgw_eqp skips blank lines between k-blocks instead of breaking early
    eqp_blank = tmp_path / "blank_lines.dat"
    eqp_blank.write_text(
        "\n"
        "  0.000000000  0.000000000  0.000000000       2\n"
        f"{1:8d}{3:8d}{-2.0:15.9f}{-2.2:15.9f}\n"
        f"{1:8d}{4:8d}{1.0:15.9f}{1.3:15.9f}\n"
        "\n"
        "  0.500000000  0.000000000  0.000000000       2\n"
        f"{1:8d}{3:8d}{-1.5:15.9f}{-1.7:15.9f}\n"
        f"{1:8d}{4:8d}{1.5:15.9f}{1.8:15.9f}\n",
        encoding="utf-8",
    )
    kpts_r, ed_r, eq_r, off_r = read_bgw_eqp(str(eqp_blank))
    assert kpts_r.shape == (2, 3) and off_r == 2
    np.testing.assert_allclose(eq_r[1], [-1.7, 1.8])

    # read_bgw_eqp refuses ispin != 1 and non-contiguous iband
    eqp_spin2 = tmp_path / "bad_spin.dat"
    eqp_spin2.write_text(
        "  0.000000000  0.000000000  0.000000000       1\n"
        f"{2:8d}{1:8d}{-1.0:15.9f}{-1.1:15.9f}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE eqp_ispin_unsupported"):
        read_bgw_eqp(str(eqp_spin2))

    eqp_gap = tmp_path / "noncontig.dat"
    eqp_gap.write_text(
        "  0.000000000  0.000000000  0.000000000       2\n"
        f"{1:8d}{1:8d}{-1.0:15.9f}{-1.1:15.9f}\n"
        f"{1:8d}{3:8d}{1.0:15.9f}{1.1:15.9f}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE eqp_bands_noncontiguous"):
        read_bgw_eqp(str(eqp_gap))


# ---------------------------------------------------------------------------
# 5. qe2wfn, tangential_store, dipole, hdf5_owner, rotate_wfn_to_qp, kin_ion, dipole CLI
# ---------------------------------------------------------------------------

def test_qe2wfn_default_copy_schema_atomic_replace_and_mpi_error_agreement(tmp_path, monkeypatch):
    import file_io.qe2wfn as qmod
    from tests.unit.test_unit_qe2wfn import _write_synthetic_qe_save

    # CLI defaults --copy-schema to True and supports --no-copy-schema
    p = qmod.build_parser()
    assert p.parse_args(["--save-dir", "s", "--out", "o"]).copy_schema is True
    assert p.parse_args(["--save-dir", "s", "--out", "o", "--no-copy-schema"]).copy_schema is False
    assert p.parse_args(["--save-dir", "s", "--out", "o", "--copy-schema"]).copy_schema is True

    # Atomic replace overwrites stale XML, and skips cleanly when src == dst
    save_dir = tmp_path / "calc.save"
    _write_synthetic_qe_save(save_dir, nbnd=4, n_occ=2, seed=3101)
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    stale_xml = out_dir / "data-file-schema.xml"
    stale_xml.write_text("<stale/>", encoding="utf-8")

    qmod.qe_save_to_wfn_h5(save_dir, out_dir / "WFN.h5", backend="h5py-serial", verbose=False)
    fresh_xml = (save_dir / "data-file-schema.xml").read_text(encoding="utf-8")
    assert stale_xml.read_text(encoding="utf-8") == fresh_xml

    # Output inside save_dir itself does not truncate/corrupt save_dir/data-file-schema.xml
    qmod.qe_save_to_wfn_h5(save_dir, save_dir / "WFN.h5", backend="h5py-serial", verbose=False)
    assert (save_dir / "data-file-schema.xml").read_text(encoding="utf-8") == fresh_xml

    # Multi-rank _convert_posix_direct agrees worker error via comm.allgather BEFORE comm.Barrier()
    barrier_calls = []

    class _FakeComm:
        def __init__(self, rank=0, size=2):
            self._rank = rank
            self._size = size
            self.allgather_calls = []

        def Get_rank(self):
            return self._rank

        def Get_size(self):
            return self._size

        def bcast(self, obj, root=0):
            return obj

        def allgather(self, obj):
            self.allgather_calls.append(obj)
            if isinstance(obj, (int, float)):
                return [obj, obj]
            # Simulate rank 1 having failed while rank 0 succeeded
            return [obj, (1, "OSError", "corrupt wfc2.hdf5")]

        def Barrier(self):
            barrier_calls.append("Barrier")

    fake_comm = _FakeComm(rank=0, size=2)
    with pytest.raises(RuntimeError, match="qe2wfn posix-direct rank 1 failed.*corrupt wfc2"):
        qmod._convert_posix_direct(
            save_dir,
            tmp_path / "mpi_fail.h5",
            workers=1,
            kgrid=None,
            kshift=None,
            nbnd=None,
            real_or_complex=2,
            symm_type="cubic",
            chunk_mb=None,
            verify_norm=False,
            copy_schema=False,
            require_charge_density=True,
            comm=fake_comm,
            log_file=None,
            verbose=False,
            t0=0.0,
        )
    assert barrier_calls == [], "Barrier() must NOT be entered after a peer worker error!"

    # Multi-rank _convert_h5py agrees worker error via comm.allgather BEFORE comm.Barrier()
    h5py_barriers: list[str] = []

    class _FakeH5pyComm:
        def __init__(self):
            self.allgather_idx = 0

        def Get_rank(self):
            return 0

        def Get_size(self):
            return 2

        def bcast(self, obj, root=0):
            return obj

        def allgather(self, obj):
            self.allgather_idx += 1
            if isinstance(obj, (int, float)):
                return [obj, obj]
            # First None allgather is hdr_err (all ok); second None allgather is worker local_err (rank 1 failed)
            if self.allgather_idx <= 2:
                return [obj, None]
            return [obj, (1, "OSError", "corrupt wfc3.hdf5")]

        def Barrier(self):
            h5py_barriers.append(f"Barrier@{self.allgather_idx}")

    fake_h5_comm = _FakeH5pyComm()
    monkeypatch.setattr(qmod, "_resolve_mpi", lambda _c: (fake_h5_comm, 0, 2, True))
    real_create = qmod._create_aligned_h5
    monkeypatch.setattr(
        qmod, "_create_aligned_h5",
        lambda path, *, align_bytes, comm=None: real_create(path, align_bytes=align_bytes, comm=None),
    )
    with pytest.raises(RuntimeError, match="qe2wfn h5py rank 1 failed.*corrupt wfc3"):
        qmod._convert_h5py(
            save_dir,
            tmp_path / "mpi_h5py_fail.h5",
            backend_name="h5py-mpio",
            kgrid=None,
            kshift=None,
            nbnd=None,
            real_or_complex=2,
            symm_type="cubic",
            chunk_mb=None,
            verify_norm=False,
            copy_schema=False,
            require_charge_density=True,
            comm=fake_h5_comm,
            log_file=None,
            verbose=False,
            t0=0.0,
        )
    # Only the pre-worker header barrier ran; the post-worker barrier was never entered!
    assert len(h5py_barriers) == 1

    # cli_main calls runtime.finalize_process(rc) when slabio initialized the communicator stack
    finalized: list[int] = []
    monkeypatch.setattr(qmod, "main", lambda _argv=None: 0)
    monkeypatch.setattr(qmod, "_SLABIO_INITIALIZED_RUNTIME", True)
    import runtime as _rt
    monkeypatch.setattr(_rt, "finalize_process", lambda rc=0: finalized.append(int(rc)))
    qmod.cli_main(["--save-dir", "s", "--out", "o"])
    assert finalized == [0]


def test_tangential_store_export_is_current_rank0_and_strict(tmp_path, monkeypatch):
    from file_io import tangential_store as ts
    from file_io.commit_state import set_commit_state

    ident = {"kgrid": [2, 2, 1], "n_mu": 4}
    recipe = {"line": [0.0, 1.0]}

    def _write_h5(name: str, header: dict) -> Path:
        p = tmp_path / name
        with h5py.File(p, "w") as f:
            set_commit_state(f, True)
            f.create_dataset("header_json", data=np.bytes_(ts._json(header)))
        return p

    # Track that rank0_read is invoked
    r0_stages: list[str] = []
    real_r0 = ts.rank0_read

    def _spy_r0(path, *, stage, read):
        r0_stages.append(stage)
        return real_r0(path, stage=stage, read=read)

    monkeypatch.setattr(ts, "rank0_read", _spy_r0)

    # poles: must require finalized=True AND non-empty stamped == {digest}
    p_unfin = _write_h5("p_unfin.h5", {
        "identity": ident, "finalized": False,
        "construction_receipts": [{"receipt": {"source_model_digest": "d1"}}],
    })
    assert ts._export_is_current(p_unfin, identity=ident, digest="d1", kind="poles") is False

    p_empty = _write_h5("p_empty.h5", {
        "identity": ident, "finalized": True, "construction_receipts": [],
    })
    assert ts._export_is_current(p_empty, identity=ident, digest="d1", kind="poles") is False

    p_none = _write_h5("p_none.h5", {
        "identity": ident, "finalized": True,
        "construction_receipts": [{"receipt": {"source_model_digest": None}}],
    })
    assert ts._export_is_current(p_none, identity=ident, digest="d1", kind="poles") is False

    p_ok = _write_h5("p_ok.h5", {
        "identity": ident, "finalized": True,
        "construction_receipts": [{"receipt": {"source_model_digest": "d1"}}],
    })
    assert ts._export_is_current(p_ok, identity=ident, digest="d1", kind="poles") is True

    # w: must require complete=True AND matching identity + recipe
    w_incomp = _write_h5("w_incomp.h5", {"identity": ident, "complete": False, "recipe": recipe})
    assert ts._export_is_current(w_incomp, identity=ident, digest="d1", kind="w", recipe=recipe) is False

    w_bad_rec = _write_h5("w_bad_rec.h5", {"identity": ident, "complete": True, "recipe": {"line": [0.0, 2.0]}})
    assert ts._export_is_current(w_bad_rec, identity=ident, digest="d1", kind="w", recipe=recipe) is False

    w_ok = _write_h5("w_ok.h5", {"identity": ident, "complete": True, "recipe": recipe})
    assert ts._export_is_current(w_ok, identity=ident, digest="d1", kind="w", recipe=recipe) is True
    assert "tangential_export_current.poles" in r0_stages
    assert "tangential_export_current.w" in r0_stages


def test_dipole_sha256_rank0_and_hdf5_owner_symlink(tmp_path, monkeypatch):
    import file_io.commit_state as cs
    from file_io.dipole import (
        DIPOLE_FORMAT_ATTR,
        DIPOLE_FORMAT_VERSION,
        authenticate_dipole_h5,
    )
    from file_io.hdf5_owner import STACK_FFI, STACK_H5PY, _norm, note_close, note_open

    dip = tmp_path / "dipole.h5"
    with h5py.File(dip, "w") as f:
        f.attrs[DIPOLE_FORMAT_ATTR] = DIPOLE_FORMAT_VERSION
        f.attrs["nk"] = 1
        f.attrs["nbands"] = 2
        f.attrs["skip_vnl"] = False
        f.attrs["prov_wfn_sha256"] = "fp_xyz"
        f.create_dataset("dipole_cart", data=np.zeros((3, 1, 2, 2), dtype=np.complex128))
        f.create_dataset("band_energies", data=np.zeros((1, 2), dtype=np.float64))

    stages: list[str] = []
    real_r0p = cs.rank0_read_payload

    def _spy_r0p(path, *, stage, read, mesh=None):
        stages.append(stage)
        return real_r0p(path, stage=stage, read=read, mesh=mesh)

    monkeypatch.setattr(cs, "rank0_read_payload", _spy_r0p)
    info = authenticate_dipole_h5(str(dip), wfn_sha256="fp_xyz", nk=1, nb_needed=2)
    assert len(info["dipole_sha256"]) == 64
    assert "dipole.authenticate.sha256" in stages

    # hdf5_owner._norm resolves symlinks so dual-stack conflict through symlink is refused
    real_h5 = tmp_path / "real.h5"
    real_h5.write_bytes(b"")
    link_h5 = tmp_path / "link.h5"
    link_h5.symlink_to(real_h5)
    assert _norm(real_h5) == _norm(link_h5)

    tok = note_open(real_h5, STACK_H5PY, "r+", where="test_real")
    try:
        with pytest.raises(RuntimeError, match="HDF5|owner|conflict|overlap|stack"):
            note_open(link_h5, STACK_FFI, "r", where="test_symlink")
    finally:
        note_close(real_h5, tok)


def test_rotate_wfn_to_qp_cwd_paths_mesh_and_cli_aliases(tmp_path, monkeypatch):
    import gw.kin_ion_io as kin_ion_io
    import postprocess.rotate_wfn_to_qp as rot_mod
    import psp.get_dipole_mtxels as dip_mod

    # Docstring no longer cites retired `lx run`
    assert "lx run" not in (rot_mod.__doc__ or "")

    # rotate_wfn_to_qp resolves explicit relative paths against CWD (not dirname(wfn_file))
    wfn_dir = tmp_path / "shared_wfn"
    run_dir = tmp_path / "my_run"
    wfn_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    captured = {}

    import runtime as _rt
    monkeypatch.setattr(_rt, "initialize_communicator_stack", lambda *a, **k: None)
    monkeypatch.setattr(rot_mod, "_is_rank0", lambda: False)
    monkeypatch.setattr(
        rot_mod, "rotate_wfn_coefficients",
        lambda wfn_f, rot_f, out_f, verbose=True, mesh=None: captured.update(
            wfn=wfn_f, rot=rot_f, out=out_f,
        ),
    )
    rot_mod.main([str(wfn_dir / "WFN.h5"), "qp_wfn_rotations.h5", "-o", "WFN_qp_custom.h5"])
    assert captured["wfn"] == str((wfn_dir / "WFN.h5").resolve())
    assert captured["rot"] == str((run_dir / "qp_wfn_rotations.h5").resolve())
    assert captured["out"] == str((run_dir / "WFN_qp_custom.h5").resolve())

    # Omitted --output still defaults to dirname(wfn_file)/WFN_qp.h5
    captured.clear()
    rot_mod.main([str(wfn_dir / "WFN.h5"), "qp_wfn_rotations.h5"])
    assert captured["out"] == str((wfn_dir / "WFN_qp.h5").resolve())

    # rotate_wfn_coefficients passes mesh=mesh to WfnLoader
    rot_src = (_REPO_ROOT / "src" / "postprocess" / "rotate_wfn_to_qp.py").read_text(encoding="utf-8")
    assert "WfnLoader(wfn_file, mesh=mesh)" in rot_src

    # kin_ion_io aliases: --pseudo-dir, --sys-dim, --out
    ki_args = kin_ion_io.build_argparser().parse_args([
        "-i", "gw.in", "--out", "k.h5", "--sys-dim", "2", "--pseudo-dir", "/tmp/psp",
    ])
    assert ki_args.output == "k.h5"
    assert ki_args.sys_dim == 2
    assert ki_args.pseudo_dir == "/tmp/psp"

    # get_dipole_mtxels aliases (-o, --output) & scrubbed help & zero parser.error inside main()
    dp_p = dip_mod.build_parser()
    assert dp_p.parse_args(["-i", "gw.in", "-o", "d1.h5"]).out == "d1.h5"
    assert dp_p.parse_args(["-i", "gw.in", "--output", "d2.h5"]).out == "d2.h5"
    help_txt = dp_p.format_help()
    assert "tests/" not in help_txt

    dip_tree = ast.parse((_REPO_ROOT / "src" / "psp" / "get_dipole_mtxels.py").read_text(encoding="utf-8"))
    main_fn = next(n for n in dip_tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    in_main_parser_errors = [
        n.lineno for n in ast.walk(main_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "error"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "parser"
    ]
    assert in_main_parser_errors == [], f"parser.error left inside get_dipole_mtxels.main: {in_main_parser_errors}"


# ---------------------------------------------------------------------------
# 6. docs/quickstart.md correctness
# ---------------------------------------------------------------------------

def test_quickstart_doc_correctness():
    text = (_REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    assert "compute_mode = tangential" in text
    assert "sigma_w_model = tangential" not in text
    assert "dipole_file = dipole.h5" in text
    assert "eqp_corrections = eqp1.dat" in text
    assert "python -m file_io.qe2wfn --save-dir <prefix>.save --out WFN.h5 --workers 32" in text
