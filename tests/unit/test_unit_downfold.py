"""Unit tests for ``build_downfold_memory_plan``, ``gw.downfold_cli``, and ``downfold.out``."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import numpy as np
import pytest
from jax.sharding import Mesh

from common import memory_plan as mp
from common import report_blocks as blocks


_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_NA = _REPO_ROOT / "tests" / "hsuite" / "fixture_na"


@pytest.fixture(scope="module", autouse=True)
def _xla_kconv_on_ffiless_cpu():
    """Use native FFI when built, else ``ffi.fft.xla_reference()`` on FFI-less CPU."""
    from ffi import fft as ffi_fft
    try:
        from ffi.loader import load_ffi
        load_ffi("cpu")
        has_host_ffi = True
    except Exception:
        has_host_ffi = False
    if has_host_ffi:
        yield
    else:
        with ffi_fft.xla_reference():
            yield


# ---------------------------------------------------------------------------
# 1. build_downfold_memory_plan
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["overlap", "cur"])
@pytest.mark.parametrize("report_residual", [False, True])
def test_build_downfold_memory_plan_scaling_and_formatting(mode, report_residual):
    """Downfold MEMORY PLAN scales monotonically with P and stays <= 92 cols."""
    kw = dict(
        mu_large=8000, mu_small=1200, nk_parent=6, nk_tot=16, nq_disk=6,
        nb_window=24, nb_parent=256, nspinor=2,
        mode=mode, report_residual=report_residual,
        budget_bytes=31.47e9, limit_bytes=35.0e9, total_bytes=42.4e9,
        backend="CUDA", linalg="auto",
    )
    p1 = mp.build_downfold_memory_plan(mesh_shape=(1, 1), **kw)
    p4 = mp.build_downfold_memory_plan(mesh_shape=(2, 2), **kw)
    p16 = mp.build_downfold_memory_plan(mesh_shape=(4, 4), **kw)

    assert p1.driver == "downfold"
    assert len(p1.stages) == 3
    assert p16.peak_bytes < p4.peak_bytes < p1.peak_bytes
    for idx in range(3):
        assert p16.stages[idx].peak_bytes < p4.stages[idx].peak_bytes < p1.stages[idx].peak_bytes
    assert p1.min_square_p is not None and p1.min_square_p >= 1
    assert p16.min_square_p == p1.min_square_p

    for plan in (p1, p4, p16):
        lines_def = mp.memory_plan_lines(plan, verbose=False)
        assert 3 <= len(lines_def) <= 15
        assert all(len(ln) <= blocks.WIDTH for ln in lines_def)
        assert all("GiB" not in ln for ln in lines_def)
        assert all("O(1)" not in ln for ln in lines_def)
        lines_v = mp.memory_plan_lines(plan, verbose=True)
        assert all(len(ln) <= blocks.WIDTH for ln in lines_v)


def test_build_downfold_memory_plan_mos2_8x8_and_mode_ordering():
    """MoS2 8x8 (mu_L=45120 -> mu_S=6144, P=16) stays well below 15 GB/rank."""
    base = dict(
        mu_large=45120, mu_small=6144, nk_parent=5, nk_tot=9, nq_disk=5,
        nb_window=32, nb_parent=1920, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=66.36e9, limit_bytes=75.0e9,
        total_bytes=85.0e9, backend="CUDA", linalg="auto",
    )
    ov_nores = mp.build_downfold_memory_plan(mode="overlap", report_residual=False, **base)
    ov_res = mp.build_downfold_memory_plan(mode="overlap", report_residual=True, **base)
    cur_nores = mp.build_downfold_memory_plan(mode="cur", report_residual=False, **base)

    # All variants comfortably under 15 GB/rank at P=16 (far below GW ~35-39 GB/rank).
    assert 2.0e9 < ov_nores.peak_bytes < 15.0e9
    assert 5.0e9 < ov_res.peak_bytes < 15.0e9
    assert 2.0e9 < cur_nores.peak_bytes < 15.0e9

    # CUR Stage 1 includes 1-q S_LL(q=0) so it exceeds overlap Stage 1; residual raises Stage 3.
    assert cur_nores.stages[0].peak_bytes > ov_nores.stages[0].peak_bytes
    assert ov_res.stages[2].peak_bytes > ov_nores.stages[2].peak_bytes

    # min_square_p is always populated and <= 16.
    assert ov_nores.min_square_p is not None and ov_nores.min_square_p <= 16
    assert mp.memory_plan_warning(ov_nores) is None

    # Tight budget triggers upfront OOM warning with min_square_p recommendation.
    tight = mp.build_downfold_memory_plan(
        mu_large=45120, mu_small=6144, nk_parent=5, nk_tot=9, nq_disk=5,
        nb_window=32, nb_parent=1920, nspinor=1,
        mode="overlap", report_residual=True,
        mesh_shape=(1, 1), budget_bytes=20.0e9, limit_bytes=24.0e9, backend="CUDA",
    )
    warn = mp.memory_plan_warning(tight)
    assert warn is not None and warn.id == "estimated_memory_over_limit"
    assert tight.min_square_p is not None and tight.min_square_p >= 4
    assert f"P = {tight.min_square_p}" in (warn.fix or "")


# ---------------------------------------------------------------------------
# 2. downfold_cli.build_parser() & JAX-free --print-schema
# ---------------------------------------------------------------------------

def test_downfold_cli_parser_and_print_schema_jax_free():
    """build_parser() and --print-schema stay 100% JAX-free and print all schema keys to stdout."""
    env = dict(os.environ)
    svc_paths = [str(p) for p in sorted((_REPO_ROOT / "services").glob("*/src"))]
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT / "src")] + svc_paths)
    env["LORRAX_SOURCE_ROOT"] = str(_REPO_ROOT)

    code = (
        "import sys\n"
        "from gw import downfold_cli\n"
        "p = downfold_cli.build_parser()\n"
        "assert p.get_default('report_file') == 'downfold.out'\n"
        "assert p.get_default('px') is None and p.get_default('py') is None\n"
        "assert p.get_default('print_schema') is False\n"
        "rc = downfold_cli.main(['--print-schema'])\n"
        "assert rc == 0\n"
        "assert 'jax' not in sys.modules, f'jax leaked: {[m for m in sys.modules if m.startswith(\"jax\")]}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    out = proc.stdout
    assert "[downfold] input-file schema" in out

    from gw.downfold_config import DOWNFOLD_DEFAULTS
    for key in DOWNFOLD_DEFAULTS:
        assert key in out, f"key {key!r} missing from --print-schema output:\n{out}"
    assert "1e-08" in out
    assert "downfold_tolerance_mev" in out and "1.0" in out
    assert "<retired>" in out


# ---------------------------------------------------------------------------
# 3. End-to-end downfold_cli.main(...) writing modern downfold.out
# ---------------------------------------------------------------------------

def test_downfold_cli_end_to_end_report_and_width(tmp_path, monkeypatch):
    """End-to-end downfold_cli.main writes a modern <=92-col downfold.out with MEMORY PLAN & 5 stages."""
    from file_io.centroids import write_centroid_file
    from gw import downfold_cli
    from tests.unit.test_unit_w23_downfold_engine import (
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
    )
    from wfn_loader import WfnLoader

    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 JAX devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    mesh2x2 = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))

    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))

    parent = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / "parent_gw", indices_L=idx_L,
        include_w0_lr=True, include_head_wings=True,
    )
    cent_S_file = tmp_path / "centroids_small.txt"
    write_centroid_file(str(cent_S_file), idx_S, fft_grid, fft_grid, header="test small")

    out_dir = tmp_path / "child"
    df_in = tmp_path / "downfold.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_dir}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        "band_range = 1:8\n"
        "downfold_rcond = 1e-8\n"
        "report_residual = true\n"
        "write_bse_deck = true\n",
        encoding="utf-8",
    )

    # Run inside tmp_path so relative display paths keep EVERY line <= 92 cols!
    # Stub RUNTIME directly on downfold_cli so FFI-less CPU runs do not invoke
    # hardware CUDA/FFI startup probes in initialize_communicator_stack().
    rt_stub = SimpleNamespace(
        process_index=0,
        process_count=1,
        n_devices=4,
        device_kind="cpu",
        mesh=mesh2x2,
        facts={
            "process_count": 1,
            "n_devices": 4,
            "n_local_devices": 4,
            "backend": "cpu",
            "device_kind": "cpu",
            "mesh_shape": (2, 2),
            "device_memory": {
                "budget": 32.0e9,
                "limit": 36.0e9,
                "reservation": 36.0e9,
                "headroom": 4.0e9,
                "total": 40.0e9,
                "outside_max": None,
            },
        },
        reshape=lambda px, py, **kw: mesh2x2,
    )
    monkeypatch.setattr(downfold_cli, "RUNTIME", rt_stub)
    monkeypatch.chdir(tmp_path)
    report_path = out_dir / "custom_downfold.out"
    rc = downfold_cli.main(["-i", str(df_in), "--report-file", str(report_path)])
    assert rc == 0
    assert report_path.is_file()
    assert (out_dir / "bse.in").is_file()
    assert (out_dir / "tmp" / f"isdf_tensors_{len(idx_S)}.h5").is_file()
    assert (out_dir / "tmp" / f"centroids_frac_{len(idx_S)}_downfold.txt").is_file()

    text = report_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # Every production block and all 5 stages must be present.
    for needle in (
        "LORRAX downfold · ISDF interaction downfolding",
        "RESOURCES",
        "4 CPU devices, 4 per rank",
        "2x2 CPU, P=4",
        "MEMORY PLAN",
        "1. Fit psi & small basis",
        "2. 1-q Gram & transfer",
        "3. 1-q Congruence & I/O",
        "INPUT PARAMETERS",
        "overlap (fresh-centroid overlap projection)",
        "1e-08",
        "[1/5] Parent metadata & symmetry",
        "[2/5] Fit-window wavefunctions",
        "[3/5] Small ISDF basis selection",
        "[4/5] 1-q Q_ibz overlap transfer & projection",
        "[5/5] Child bundle, provenance & BSE deck",
        "RESULTS",
        "compression",
        "Q_ibz",
        "retained rank",
        "kappa_eff",
        "W0_lr transport",
        "enables w_head_densify = srlr",
        "head wings",
        "eps_W (W0)",
        "BSE validation",
        "1-2 meV",
        "TIMING",
        "OUTPUT FILES AND INPUTS",
        f"isdf_tensors_{len(idx_S)}.h5",
        f"centroids_frac_{len(idx_S)}_downfold.txt",
        "bse.in",
        "LORRAX downfold COMPLETED",
    ):
        assert needle in text, f"missing {needle!r} in downfold.out:\n{text}"

    # Pure QE/LORRAX .out hygiene: no [stage ...] plumbing leaks and strictly <= 92 columns.
    assert not any("[stage " in ln for ln in lines)
    body_lines = text.split("OUTPUT FILES AND INPUTS", 1)[0].splitlines()
    over_body = [ln for ln in body_lines if len(ln) > blocks.WIDTH]
    assert not over_body, f"body lines exceed {blocks.WIDTH} cols:\n" + "\n".join(over_body)
    over = [ln for ln in lines if len(ln) > blocks.WIDTH and str(_REPO_ROOT) not in ln]
    assert not over, f"lines exceed {blocks.WIDTH} cols:\n" + "\n".join(over)

    # Also verify default --report-file resolves inside output_restart as downfold.out.
    out_dir_default = tmp_path / "child_cli_default"
    df_in2 = tmp_path / "downfold_default.in"
    df_in2.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_dir_default}\n"
        "mode = cur\n"
        "band_range = 1:8\n"
        "mu_small = 49\n"
        "downfold_rcond = 1e-8\n"
        "write_bse_deck = true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LORRAX_DEBUG_PRINT", "1")
    rc2 = downfold_cli.main(["-i", str(df_in2)])
    assert rc2 == 0
    default_report = out_dir_default / "downfold.out"
    assert default_report.is_file()
    txt2 = default_report.read_text(encoding="utf-8")
    assert "basis axes X x Y" in txt2
    assert "cur (orbit-closed CUR subset)" in txt2
    assert "LORRAX downfold COMPLETED" in txt2


def test_build_downfold_memory_plan_calibrated_against_perlmutter_mos2():
    """Calibrated downfold MEMORY PLAN matches measured Perlmutter P=4 and P=16 HBM peaks."""
    # Measured Perlmutter CUDA peaks (GB/rank) from MoS2 4x4 (P=4) and 8x8 (P=16):
    #   4x4 df_16x  (11280 -> 1024, P=4):  2.15 GB
    #   4x4 df_1mev (11280 -> 5268, P=4):  3.43 GB
    #   8x8 df_16x  (45120 -> 4096, P=16): 6.50 GB
    #   8x8 df_24x  (45120 -> 6144, P=16): 6.83 GB
    anchors = [
        (11280, 1024, 64, 1400, (2, 2), 31.60e9, 2.15e9),
        (11280, 5268, 64, 1400, (2, 2), 31.60e9, 3.43e9),
        (45120, 4096, 256, 5057, (4, 4), 66.36e9, 6.50e9),
        (45120, 6144, 256, 5057, (4, 4), 66.36e9, 6.83e9),
    ]
    for ml, ms, nbw, nbp, mesh_shape, budget, measured in anchors:
        plan = mp.build_downfold_memory_plan(
            mu_large=ml, mu_small=ms, nk_parent=5, nk_tot=9, nq_disk=5,
            nb_window=nbw, nb_parent=nbp, nspinor=1,
            mode="overlap", report_residual=False,
            mesh_shape=mesh_shape, budget_bytes=budget,
            limit_bytes=budget * 1.15, total_bytes=budget * 1.28,
            backend="CUDA", linalg="auto",
        )
        rel_err = abs(plan.peak_bytes - measured) / measured
        assert rel_err < 0.12, (
            f"calibrated plan drift for ({ml}->{ms}, {mesh_shape}): "
            f"pred={plan.peak_bytes/1e9:.2f} GB vs measured={measured/1e9:.2f} GB"
        )


def test_stage_bse_deck_overrides_band_window_and_emits_fine_grid_hint(tmp_path):
    """stage_bse_deck overrides wider parent fine band counts and documents eqp_co_corrections."""
    from gw.downfold import BandWindow
    from gw.downfold_run import stage_bse_deck

    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    (parent_dir / "gw.in").write_text(
        "[gw]\n"
        "wfn_file = WFN.h5\n"
        "number_val_bands_fine = 256\n"
        "number_cond_bands_fine = 256\n"
        "eqp_corrections = eqp1.dat\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "child"
    cent_s = out_dir / "tmp" / "centroids_frac_1024_downfold.txt"
    cent_s.parent.mkdir(parents=True)
    cent_s.write_text("# centroids\n", encoding="utf-8")

    staged = stage_bse_deck(
        str(parent_dir / "gw.in"), str(out_dir), str(cent_s),
        window=BandWindow(left=(704, 960), right=(704, 960)),
        n_occ=832,
    )
    assert staged is not None
    txt = Path(staged).read_text(encoding="utf-8")
    assert "number_val_bands_fine = 128" in txt
    assert "number_cond_bands_fine = 128" in txt
    assert "eqp_co_corrections" in txt
    assert "w_head_densify = srlr" in txt


# ---------------------------------------------------------------------------
# 4. Wave 31.7 DF-2 regressions: band_divisor, pre-commit gates, attrs, spill
# ---------------------------------------------------------------------------

def _require_mesh2x2():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 JAX devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


@pytest.fixture(scope="module")
def _w31_7_parent_bundle(tmp_path_factory):
    """Shared P=4 fixture_na parent bundle for fast DF-2 regression tests."""
    from file_io.centroids import write_centroid_file
    from tests.unit.test_unit_w23_downfold_engine import (
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
    )
    from wfn_loader import WfnLoader

    mesh2x2 = _require_mesh2x2()
    base = tmp_path_factory.mktemp("w31_7_df2_parent")
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        nbands = int(wfn.nbands)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))
    parent = _build_fixture_na_gw_parent(
        mesh2x2, base / "parent_gw", indices_L=idx_L,
        include_w0_lr=False, include_head_wings=True,
    )
    cent_S = base / "centroids_small.txt"
    write_centroid_file(str(cent_S), idx_S, fft_grid, fft_grid, header="df2 test small")
    return dict(
        mesh2x2=mesh2x2,
        parent=parent,
        idx_L=idx_L,
        idx_S=idx_S,
        cent_S=cent_S,
        fft_grid=fft_grid,
        nbands=nbands,
    )


def _clone_parent_dir(src_dir: Path, dst_dir: Path) -> Path:
    import shutil
    shutil.copytree(src_dir, dst_dir)
    return dst_dir


def _make_df_cfg(
    tmp_path: Path,
    name: str,
    *,
    source_restart: Path,
    output_restart: Path,
    centroids_file_small: Path | None = None,
    band_range: tuple[int, int] = (1, 8),
    mode: str = "overlap",
    downfold_rcond: float = 1e-8,
    report_residual: bool = False,
    residual_refuse_above: float | None = None,
    write_bse_deck: bool = False,
    linalg: str | None = "local",
):
    from gw.downfold_config import DownfoldConfig

    lines = [
        "[downfold]",
        f"source_restart = {source_restart}",
        f"output_restart = {output_restart}",
        f"mode = {mode}",
        f"band_range = {int(band_range[0])}:{int(band_range[1])}",
        f"downfold_rcond = {downfold_rcond}",
        f"report_residual = {'true' if report_residual else 'false'}",
        f"write_bse_deck = {'true' if write_bse_deck else 'false'}",
    ]
    if centroids_file_small is not None:
        lines.append(f"centroids_file_small = {centroids_file_small}")
    if residual_refuse_above is not None:
        lines.append(f"residual_refuse_above = {residual_refuse_above}")
    if linalg is not None:
        lines.append(f"linalg = {linalg}")
    df_in = tmp_path / f"{name}.in"
    df_in.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return DownfoldConfig.from_input_file(str(df_in))


def test_read_raw_parent_psi_slice_band_divisor_and_non_divisible_overlap(
    tmp_path, _w31_7_parent_bundle
):
    """P0-1: band_divisor aligns read_raw_parent_psi_slice to P and mode='overlap' runs with nb_win % P != 0."""
    from common.collectives import gather_to_host
    from file_io.restart_bundle import read_downfold_provenance, read_raw_parent_psi_slice
    from gw.downfold_run import run_downfold
    from runtime.padding import mesh_divisor

    mesh2x2 = _w31_7_parent_bundle["mesh2x2"]
    parent = _w31_7_parent_bundle["parent"]
    cent_S = _w31_7_parent_bundle["cent_S"]
    nbands = _w31_7_parent_bundle["nbands"]
    src_h5 = str(parent["bundle_h5"])

    # nb_slice = 6: divisible by lcm(2,2)=2 but NOT by P=mesh_divisor=4!
    psi_default = read_raw_parent_psi_slice(src_h5, mesh2x2, band_range=(1, 7))
    assert psi_default.shape[1] == 6

    psi_p4 = read_raw_parent_psi_slice(
        src_h5, mesh2x2, band_range=(1, 7), band_divisor=mesh_divisor(mesh2x2),
    )
    assert psi_p4.shape[1] == 8
    h_def = np.asarray(gather_to_host(psi_default))
    h_p4 = np.asarray(gather_to_host(psi_p4))
    np.testing.assert_allclose(h_p4[:, :6], h_def, atol=0.0, rtol=0.0)
    np.testing.assert_array_equal(h_p4[:, 6:], 0.0)
    psi_default.delete()
    psi_p4.delete()

    with pytest.raises(ValueError, match="band_divisor"):
        read_raw_parent_psi_slice(src_h5, mesh2x2, band_range=(1, 7), band_divisor=3)

    # End-to-end mode='overlap' with nb_win % P != 0 AND b_hi == wfn.nbands (previously crashed!).
    b_lo = nbands - 6 if (nbands - 6) % 4 != 0 or 6 % 4 != 0 else nbands - 5
    if (nbands - b_lo) % 4 == 0:
        b_lo = max(0, nbands - 6)
    assert (nbands - b_lo) % 4 != 0
    out_dir = tmp_path / "child_nondiv"
    cfg = _make_df_cfg(
        tmp_path,
        "nondiv",
        source_restart=parent["parent_dir"],
        output_restart=out_dir,
        centroids_file_small=cent_S,
        band_range=(b_lo, nbands),
    )
    res = run_downfold(cfg, mesh2x2)
    assert Path(res.output_file).is_file()
    prov = read_downfold_provenance(res.output_file)
    assert prov is not None
    # Verify no unpublished .tmp staging leftovers remain
    assert not list((out_dir / "tmp").glob("*.tmp*"))


def test_downfold_precommit_gates_nan_non_hermitian_and_atomic_staging(
    tmp_path, monkeypatch, _w31_7_parent_bundle
):
    """P0-3/P0-4: non-finite, non-Hermitian, and NaN residual/P refuse BEFORE atomic publish."""
    import h5py
    import gw.downfold_run as dr

    mesh2x2 = _w31_7_parent_bundle["mesh2x2"]
    parent = _w31_7_parent_bundle["parent"]
    cent_S = _w31_7_parent_bundle["cent_S"]
    mu_S = int(_w31_7_parent_bundle["idx_S"].shape[0])
    bundle_name = parent["bundle_h5"].name

    # (A) Non-finite W0_qmunu -> GATE downfold_nonfinite, destination NOT published, no .tmp left.
    p_nan = _clone_parent_dir(parent["parent_dir"], tmp_path / "parent_nan")
    with h5py.File(p_nan / "tmp" / bundle_name, "r+") as f:
        w0 = np.asarray(f["W0_qmunu"][:])
        w0[0, 0, 0] = np.nan
        f["W0_qmunu"][...] = w0
    out_nan = tmp_path / "out_nan"
    cfg_nan = _make_df_cfg(
        tmp_path,
        "nan",
        source_restart=p_nan,
        output_restart=out_nan,
        centroids_file_small=cent_S,
        band_range=(1, 8),
    )
    with pytest.raises(ValueError, match="GATE downfold_nonfinite"):
        dr.run_downfold(cfg_nan, mesh2x2)
    assert not (out_nan / "tmp" / f"isdf_tensors_{mu_S}.h5").exists()
    assert not list((out_nan / "tmp").glob("*.tmp*"))

    # (B) Non-Hermitian W0_qmunu -> GATE downfold_non_hermitian, destination NOT published.
    p_nh = _clone_parent_dir(parent["parent_dir"], tmp_path / "parent_nh")
    with h5py.File(p_nh / "tmp" / bundle_name, "r+") as f:
        w0 = np.asarray(f["W0_qmunu"][:])
        w0[0, 0, 1] += 5.0
        f["W0_qmunu"][...] = w0
    out_nh = tmp_path / "out_nh"
    cfg_nh = _make_df_cfg(
        tmp_path,
        "nh",
        source_restart=p_nh,
        output_restart=out_nh,
        centroids_file_small=cent_S,
        band_range=(1, 8),
    )
    with pytest.raises(ValueError, match="GATE downfold_non_hermitian"):
        dr.run_downfold(cfg_nh, mesh2x2)
    assert not (out_nh / "tmp" / f"isdf_tensors_{mu_S}.h5").exists()
    assert not list((out_nh / "tmp").glob("*.tmp*"))

    # (C) NaN-swallowing refusal in residual_refuse_above: zero norm -> eps=NaN must refuse!
    dr._load_deps()
    monkeypatch.setattr(
        dr, "observable_norm2",
        lambda A, S, m: dr.jnp.asarray([0.0], dtype=dr.jnp.float64),
    )
    out_res_nan = tmp_path / "out_res_nan"
    cfg_res_nan = _make_df_cfg(
        tmp_path,
        "res_nan",
        source_restart=parent["parent_dir"],
        output_restart=out_res_nan,
        centroids_file_small=cent_S,
        band_range=(1, 8),
        report_residual=True,
        residual_refuse_above=0.5,
    )
    with pytest.raises(ValueError, match="GATE downfold_residual_above_limit"):
        dr.run_downfold(cfg_res_nan, mesh2x2)
    assert not (out_res_nan / "tmp" / f"isdf_tensors_{mu_S}.h5").exists()
    assert not list((out_res_nan / "tmp").glob("*.tmp*"))

    # (D) NaN-swallowing refusal in reconstruct_w0_lr_sidecar P eigval check!
    import common.gpu_utils as gpu_utils
    from gw import lr_channels as lr_mod
    real_dress = lr_mod.dress

    def _nan_P_dress(*args, **kwargs):
        Ft_d, P_d = real_dress(*args, **kwargs)
        P_bad = np.asarray(P_d, dtype=np.complex128)
        P_bad[0, 0, 0] = np.nan
        return Ft_d, dr.jnp.asarray(P_bad)

    monkeypatch.setattr(lr_mod, "dress", _nan_P_dress)
    # Keep emulated-CPU factor_c_q immune to low-RAM host RSS pressure on small dev machines.
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda stage: 1 << 30)
    sidecar_out = tmp_path / "w0_lr_nan.h5"
    with pytest.raises(ValueError, match="GATE reconstruct_w0_lr_negative_P"):
        dr.reconstruct_w0_lr_sidecar(
            str(parent["parent_dir"]),
            str(parent["gw_in"]),
            str(sidecar_out),
            mesh2x2,
        )
    assert not sidecar_out.exists()
    assert not list(tmp_path.glob("w0_lr_nan.h5*.tmp*"))


def test_gate_g0_against_zeta_raises_before_mark_zeta_done(tmp_path, monkeypatch):
    """P0-4: _gate_g0_against_zeta raises on mismatch/NaN and runs BEFORE mark_zeta_done."""
    import h5py
    import file_io.isdf_header as isdf_hdr
    from file_io.isdf_header import IsdfHeader, mark_zeta_done, write_isdf_header
    from file_io.mf_header import copy_mf_header
    from gw.downfold_run import _gate_g0_against_zeta, write_downfolded_zeta

    mesh2x2 = _require_mesh2x2()

    # Direct unit checks on _gate_g0_against_zeta
    v = np.array([1.0 + 0.2j, -0.5 + 0.1j], dtype=np.complex128)
    _gate_g0_against_zeta(v, v.copy(), print)
    with pytest.raises(ValueError, match="GATE downfold_zeta_g0_mismatch"):
        _gate_g0_against_zeta(v, v * (1.0 + 1e-6), print)
    with pytest.raises(ValueError, match="GATE downfold_zeta_g0_mismatch"):
        _gate_g0_against_zeta(np.array([np.nan, 0.0]), v, print)
    with pytest.raises(ValueError, match="GATE downfold_zeta_g0_mismatch"):
        _gate_g0_against_zeta(v, np.array([1.0, np.inf]), print)

    # End-to-end ordering check in write_downfolded_zeta: gate must fire BEFORE mark_zeta_done!
    src_dir = tmp_path / "src_z"
    out_dir = tmp_path / "out_z"
    src_dir.mkdir()
    out_dir.mkdir()
    src_restart = src_dir / "isdf_tensors_4.h5"
    src_restart.write_bytes(b"")
    src_zeta = src_dir / "zeta_q.h5"
    mu_L, mu_S, n_q, ngk = 4, 4, 1, 4
    g_comp = np.zeros((n_q, 3, ngk), dtype=np.int32)
    for i in range(ngk):
        g_comp[0, 0, i] = i
    r_idx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32)
    copy_mf_header(str(_FIXTURE_NA / "WFN.h5"), str(src_zeta))
    with h5py.File(src_zeta, "a") as f:
        f.create_dataset("zeta_q_G", data=np.ones((n_q, mu_L, ngk), dtype=np.complex128))
        f.create_dataset("q_list", data=np.zeros((n_q, 3), dtype=np.float64))
    write_isdf_header(
        str(src_zeta),
        IsdfHeader.build(
            r_mu_fft_idx=r_idx,
            fft_grid=(24, 24, 24),
            density="scalar",
            vertex_mu_L=0,
            zeta_is_done=False,
            zeta_layout="G_flat",
            gvec_components=g_comp,
            ngk_per_q=np.array([ngk], dtype=np.int32),
            zeta_cutoff_ry=10.0,
        ),
    )
    mark_zeta_done(str(src_zeta))

    marked_calls = []
    orig_mark = isdf_hdr.mark_zeta_done
    monkeypatch.setattr(
        isdf_hdr, "mark_zeta_done",
        lambda path: (marked_calls.append(path), orig_mark(path))[1],
    )
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec as P
    T_id = device_put_process_local(
        np.eye(mu_L, dtype=np.complex128)[None, :, :],
        NamedSharding(mesh2x2, P(None, "x", "y")),
    )
    bad_g0 = np.full((mu_S,), 999.0 + 0.0j, dtype=np.complex128)
    with pytest.raises(ValueError, match="GATE downfold_zeta_g0_mismatch"):
        write_downfolded_zeta(
            str(src_restart),
            str(out_dir / "isdf_tensors_4.h5"),
            T_id,
            keep_idx=np.arange(mu_S, dtype=np.int64),
            mu_S=mu_S,
            n_q=n_q,
            kgrid=(1, 1, 1),
            g0_S=bad_g0,
        )
    T_id.delete()
    assert marked_calls == [], f"mark_zeta_done was called before g0 gate: {marked_calls}"
    assert not (out_dir / "zeta_q.h5").exists()
    assert not list(out_dir.glob("*.tmp*"))


def test_assert_committed_on_read_downfold_provenance(tmp_path):
    """P0-3: read_downfold_provenance refuses COMMIT_STATE != 1 and allows committed/legacy."""
    import h5py
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import DOWNFOLD_PROVENANCE_GROUP, read_downfold_provenance

    uncommitted = tmp_path / "uncommitted.h5"
    with h5py.File(uncommitted, "w") as f:
        set_commit_state(f, False)
        g = f.create_group(DOWNFOLD_PROVENANCE_GROUP)
        g.attrs["mode"] = "overlap"
    with pytest.raises(ValueError, match="GATE io_global_commit"):
        read_downfold_provenance(str(uncommitted))

    committed = tmp_path / "committed.h5"
    with h5py.File(committed, "w") as f:
        set_commit_state(f, False)
        g = f.create_group(DOWNFOLD_PROVENANCE_GROUP)
        g.attrs["mode"] = "overlap"
        set_commit_state(f, True)
    prov = read_downfold_provenance(str(committed))
    assert prov is not None and prov["mode"] == "overlap"

    legacy = tmp_path / "legacy.h5"
    with h5py.File(legacy, "w") as f:
        g = f.create_group(DOWNFOLD_PROVENANCE_GROUP)
        g.attrs["mode"] = "cur"
    prov_leg = read_downfold_provenance(str(legacy))
    assert prov_leg is not None and prov_leg["mode"] == "cur"


def test_whead_and_s_cart_head_attrs_preserved(tmp_path, _w31_7_parent_bundle):
    """P0-6: whead and S_cart_head provenance attrs round-trip through read_downfold_geometry and run_downfold."""
    import h5py
    from file_io.restart_bundle import read_downfold_geometry
    from gw.downfold_run import run_downfold

    mesh2x2 = _w31_7_parent_bundle["mesh2x2"]
    parent = _w31_7_parent_bundle["parent"]
    cent_S = _w31_7_parent_bundle["cent_S"]
    bundle_name = parent["bundle_h5"].name

    p_attr = _clone_parent_dir(parent["parent_dir"], tmp_path / "parent_attrs")
    with h5py.File(p_attr / "tmp" / bundle_name, "r+") as f:
        f["whead"].attrs["head_correction"] = "exact_srlr"
        f["whead"].attrs["response_kind"] = "screened_static"
        f["whead"].attrs["head_source"] = "analytic_dipoles"
        f["S_cart_head"].attrs["convention"] = "cart_3x3_ry"
        f["S_cart_head"].attrs["omega_ry"] = 0.0

    geom = read_downfold_geometry(str(p_attr / "tmp" / bundle_name))
    assert geom["whead_attrs"] == {
        "head_correction": "exact_srlr",
        "response_kind": "screened_static",
        "head_source": "analytic_dipoles",
    }
    assert geom["S_cart_attrs"] == {"convention": "cart_3x3_ry", "omega_ry": 0.0}

    out_dir = tmp_path / "child_attrs"
    cfg = _make_df_cfg(
        tmp_path,
        "attrs",
        source_restart=p_attr,
        output_restart=out_dir,
        centroids_file_small=cent_S,
        band_range=(1, 8),
    )
    res = run_downfold(cfg, mesh2x2)
    child_geom = read_downfold_geometry(res.output_file)
    assert child_geom["whead_attrs"] == geom["whead_attrs"]
    assert child_geom["S_cart_attrs"] == geom["S_cart_attrs"]


def test_stage_bse_deck_clamps_coarse_bands_and_absolutizes_extra_paths(tmp_path):
    """P0-6: stage_bse_deck clamps coarse band counts to window and absolutizes co/charge paths."""
    from gw.downfold import BandWindow
    from gw.downfold_run import stage_bse_deck

    parent_dir = tmp_path / "parent_co"
    parent_dir.mkdir()
    (parent_dir / "gw.in").write_text(
        "[gw]\n"
        "wfn_file = WFN.h5\n"
        "wfn_co_file = WFN_co.h5\n"
        "wfnq_co_file = WFNq_co.h5\n"
        "centroids_file_charge = centroids_charge.txt\n"
        "number_val_bands_fine = 64\n"
        "number_cond_bands_fine = 64\n"
        "number_val_bands_coarse = 40\n"
        "number_cond_bands_coarse = 50\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "child_co"
    cent_s = out_dir / "tmp" / "centroids_frac_128_downfold.txt"
    cent_s.parent.mkdir(parents=True)
    cent_s.write_text("# centroids\n", encoding="utf-8")

    staged = stage_bse_deck(
        str(parent_dir / "gw.in"), str(out_dir), str(cent_s),
        window=BandWindow(left=(10, 38), right=(10, 38)),
        n_occ=22,  # nv=12, nc=16
    )
    txt = Path(staged).read_text(encoding="utf-8")
    assert "number_val_bands_fine = 12" in txt
    assert "number_cond_bands_fine = 16" in txt
    assert "number_val_bands_coarse = 12" in txt
    assert "number_cond_bands_coarse = 16" in txt
    assert f"wfn_co_file = {parent_dir / 'WFN_co.h5'}" in txt
    assert f"wfnq_co_file = {parent_dir / 'WFNq_co.h5'}" in txt
    assert f"centroids_file_charge = {parent_dir / 'centroids_charge.txt'}" in txt

    # Smaller coarse counts must NOT be widened past their parent setting.
    (parent_dir / "gw_small_co.in").write_text(
        "[gw]\n"
        "wfn_file = WFN.h5\n"
        "number_val_bands_coarse = 4\n"
        "number_cond_bands_coarse = 6\n",
        encoding="utf-8",
    )
    out_dir2 = tmp_path / "child_co2"
    staged2 = stage_bse_deck(
        str(parent_dir / "gw_small_co.in"), str(out_dir2), str(cent_s),
        window=BandWindow(left=(10, 38), right=(10, 38)),
        n_occ=22,
    )
    txt2 = Path(staged2).read_text(encoding="utf-8")
    assert "number_val_bands_coarse = 4" in txt2
    assert "number_cond_bands_coarse = 6" in txt2


def test_magnetic_extend_trs_false_preserved(tmp_path, _w31_7_parent_bundle):
    """P0-6: magnetic parent without TRS rows preserves extend_trs=False on child QirrTables."""
    import h5py
    from file_io.restart_bundle import read_interaction_orbits
    from gw.downfold_run import run_downfold
    from symmetry_maps import QirrTables, stamp_qirr_tensor, verify_centroid_orbit_closure
    from wfn_loader import WfnLoader

    mesh2x2 = _w31_7_parent_bundle["mesh2x2"]
    parent = _w31_7_parent_bundle["parent"]
    cent_S = _w31_7_parent_bundle["cent_S"]
    idx_L = _w31_7_parent_bundle["idx_L"]
    fft_grid = _w31_7_parent_bundle["fft_grid"]
    bundle_name = parent["bundle_h5"].name

    p_mag = _clone_parent_dir(parent["parent_dir"], tmp_path / "parent_mag")
    p_h5 = p_mag / "tmp" / bundle_name
    orig_tables = read_interaction_orbits(str(p_h5), int(idx_L.shape[0]), print)
    n_sp = int(orig_tables.n_sym_spatial)
    # Trim sym_perm / L_table to spatial-only rows (no TRS extension -> magnetic parent).
    mag_tables = QirrTables(
        irr_idx_q=np.asarray(orig_tables.irr_idx_q, dtype=np.int32),
        sym_idx_q=np.asarray(orig_tables.sym_idx_q, dtype=np.int32) % n_sp,
        q_irr_frac=np.asarray(orig_tables.q_irr_frac, dtype=np.float64),
        sym_perm=np.asarray(orig_tables.sym_perm, dtype=np.int32)[:n_sp],
        L_table=np.asarray(orig_tables.L_table, dtype=np.int8)[:n_sp],
        n_sym_spatial=n_sp,
    )
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        sym_mats = np.asarray(wfn.sym_matrices)
        tnp = np.asarray(wfn.translations)[: int(sym_mats.shape[0])]
    closure_L = verify_centroid_orbit_closure(
        idx_L.astype(np.float64) / np.asarray(fft_grid, dtype=np.float64)[None, :],
        sym_mats, tnp=tnp,
    )
    with h5py.File(p_h5, "r+") as f:
        for tname in ("V_qmunu", "W0_qmunu", "V_qmunu_nohead", "W0_qmunu_nohead"):
            if tname not in f:
                continue
            stamp_qirr_tensor(
                f, tname, tables=mag_tables, closure_verdict=closure_L,
                n_rmu_logical=int(idx_L.shape[0]), data_ready=True,
            )

    parent_tables = read_interaction_orbits(str(p_h5), int(idx_L.shape[0]), print)
    assert int(parent_tables.n_sym_spatial) == n_sp
    assert int(parent_tables.sym_perm.shape[0]) == n_sp

    out_dir = tmp_path / "child_mag"
    cfg = _make_df_cfg(
        tmp_path,
        "mag",
        source_restart=p_mag,
        output_restart=out_dir,
        centroids_file_small=cent_S,
        band_range=(1, 8),
    )
    res = run_downfold(cfg, mesh2x2)
    child_tables = read_interaction_orbits(res.output_file, int(_w31_7_parent_bundle["idx_S"].shape[0]), print)
    assert int(child_tables.n_sym_spatial) == n_sp
    assert int(child_tables.sym_perm.shape[0]) == n_sp
    assert int(child_tables.L_table.shape[0]) == n_sp


def test_should_use_disk_q_spill_for_downfold_gating(monkeypatch):
    """P1-1: _should_use_disk_q_spill_for_downfold follows CPU/GPU host-RAM budget policy."""
    import common.gpu_utils as gpu_utils
    import distrib_la
    from gw.downfold_run import _should_use_disk_q_spill_for_downfold

    mesh2x2 = _require_mesh2x2()

    # On CPU, never spills to disk unless force=True.
    assert _should_use_disk_q_spill_for_downfold(100e9, mesh2x2) is False
    assert _should_use_disk_q_spill_for_downfold(1024.0, mesh2x2, force=True) is True

    # On GPU with 4 GiB total process host budget across 4 local devices -> 1 GiB/device cap.
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "CUDA")
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.5: 4.0 * (1 << 30))

    assert _should_use_disk_q_spill_for_downfold(0.5 * (1 << 30), mesh2x2, live_host_bytes=0.0) is False
    assert _should_use_disk_q_spill_for_downfold(1.5 * (1 << 30), mesh2x2, live_host_bytes=0.0) is True
    assert _should_use_disk_q_spill_for_downfold(
        0.6 * (1 << 30), mesh2x2, live_host_bytes=0.6 * (1 << 30)
    ) is True
    assert _should_use_disk_q_spill_for_downfold(10.0 * (1 << 30), mesh2x2, force=False) is False
