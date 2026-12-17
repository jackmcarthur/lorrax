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
        backend="CUDA",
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
        total_bytes=85.0e9, backend="CUDA",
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
    for pruned in ("n_val", "n_cond", "plan"):
        assert pruned not in DOWNFOLD_DEFAULTS
        assert f"  {pruned} " not in out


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
    assert (out_dir / "tmp" / "interactions.h5").is_file()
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
        "interactions.h5",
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
            backend="CUDA",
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
# 4. Downfold P0/P1/DF-2 regressions: band_divisor, retired linalg, gates, attrs, spill, mode=auto
# ---------------------------------------------------------------------------

def _require_mesh2x2():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 JAX devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def test_p0_1_overlap_band_padding_parity_nonmultiple_of_P(tmp_path, monkeypatch):
    """P0-1: overlap mode handles nb_win % P != 0 (ceil(nb/lcm) != ceil(nb/P)) and tail b_hi == nbands."""
    from common import psi_G_store
    from common.collectives import gather_to_host
    from file_io.centroids import write_centroid_file
    from file_io.restart_bundle import read_raw_parent_psi_slice
    from gw.downfold_config import DownfoldConfig
    from gw.downfold_run import run_downfold
    from tests.unit.test_unit_w23_downfold_engine import (
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
        _sample_parent_psi_exact,
    )
    from wfn_loader import WfnLoader

    mesh2x2 = _require_mesh2x2()
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        sym = wfn.symmetry()
        nb_total = int(wfn.nbands)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))
        ref_psi_S_all = _sample_parent_psi_exact(wfn, sym, idx_S, fft_grid, (0, nb_total))

    parent = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / "parent_p01", indices_L=idx_L,
        include_w0_lr=False, include_head_wings=False,
    )

    # 1. Direct read_raw_parent_psi_slice band_divisor check: nb_win=5 on 2x2 has lcm(2,2)=2 -> 6, P=4 -> 8.
    psi_lcm = read_raw_parent_psi_slice(str(parent["bundle_h5"]), mesh2x2, band_range=(1, 6))
    psi_p4 = read_raw_parent_psi_slice(
        str(parent["bundle_h5"]), mesh2x2, band_range=(1, 6), band_divisor=4
    )
    assert int(psi_lcm.shape[1]) == 6
    assert int(psi_p4.shape[1]) == 8
    psi_p4_host = np.asarray(gather_to_host(psi_p4), dtype=np.complex128)
    assert np.all(psi_p4_host[:, 5:, :, :] == 0.0), "padded tail past b_hi must be exact zero"
    with pytest.raises(ValueError, match="band_divisor"):
        read_raw_parent_psi_slice(str(parent["bundle_h5"]), mesh2x2, band_range=(1, 6), band_divisor=3)

    cent_S_file = tmp_path / "cent_small.txt"
    write_centroid_file(str(cent_S_file), idx_S, fft_grid, fft_grid, header="p01 small")

    # 2. Full overlap downfold with nb_win=5 (band_range=1:6, 5 % 4 == 1) and tail window 9:14 (b_hi == nbands).
    seen_calls: list[tuple[tuple[int, int], bool]] = []
    orig_load = psi_G_store.load_parent_psi_G

    def _spy_load(*args, **kwargs):
        seen_calls.append((tuple(kwargs["band_range"]), bool(kwargs.get("single_face", False))))
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(psi_G_store, "load_parent_psi_G", _spy_load)

    for tag, b_lo, b_hi in (
        ("interior_5", 1, 6),
        ("tail_5", nb_total - 5, nb_total),
    ):
        seen_calls.clear()
        out_dir = tmp_path / f"child_{tag}"
        df_in = tmp_path / f"df_{tag}.in"
        df_in.write_text(
            "[downfold]\n"
            f"source_restart = {parent['parent_dir']}\n"
            f"output_restart = {out_dir}\n"
            "mode = overlap\n"
            f"centroids_file_small = {cent_S_file}\n"
            f"band_range = {b_lo}:{b_hi}\n"
            "downfold_rcond = 1e-8\n",
            encoding="utf-8",
        )

        cfg = DownfoldConfig.from_input_file(str(df_in))
        res = run_downfold(cfg, mesh2x2)
        assert len(seen_calls) == 1
        assert seen_calls[0] == ((b_lo, b_hi), True)
        psi_child = read_raw_parent_psi_slice(
            res.output_file, mesh2x2, band_range=(b_lo, b_hi), band_divisor=4
        )
        got = np.asarray(gather_to_host(psi_child), dtype=np.complex128)[:, :5, :, :len(idx_S)]
        ref = ref_psi_S_all[:, b_lo:b_hi, :, :]
        rel = float(np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-30))
        assert rel < 1e-13, f"overlap nb_win=5 ({tag}) parity drift rel={rel:.3e}"

    # 3. Verify _cached_wfn_window never misses when b_hi == wfn.nbands and nb_win % P != 0.
    from gw.downfold_run import _cached_wfn_window

    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        orig_wfn_load = wfn.load
        orig_load_calls: list[tuple[int, int]] = []

        def _counting_orig_load(*, bands, k="full_bz", sharding=None, bispinor=False, bispinor_lift=None, pad_to=None):
            orig_load_calls.append((int(bands[0]), int(bands[1])))
            return orig_wfn_load(
                bands=bands, k=k, sharding=sharding,
                bispinor=bispinor, bispinor_lift=bispinor_lift, pad_to=pad_to,
            )

        monkeypatch.setattr(wfn, "load", _counting_orig_load)
        tail_lo, tail_hi = nb_total - 5, nb_total
        with _cached_wfn_window(wfn, mesh2x2, (tail_lo, tail_hi)) as active:
            assert active is True
            populate_calls = len(orig_load_calls)
            meta_tail = SimpleNamespace(
                nspinor=int(wfn.nspinor),
                nk_tot=int(sym.nk_tot),
                fft_grid=fft_grid,
                b_id_4_user=tail_hi,
                memory_per_device_gb=0.0,
            )
            loaded = orig_load(
                wfn=wfn,
                mesh_xy=mesh2x2,
                meta=meta_tail,
                band_range=(tail_lo, tail_hi),
                band_chunk=8,
                centroid_indices=idx_S,
                centroid_lattice=fft_grid,
                placement="none",
                bispinor=False,
                k_domain=sym.parent_k_domain,
                single_face=True,
                print_fn=lambda *a, **k: None,
            )
            assert len(orig_load_calls) == populate_calls, (
                "_cached_wfn_window missed on tail window b_hi == wfn.nbands!"
            )
            loaded.faces[0].delete()


def test_p0_2_linalg_and_verbose_schema_validation_and_forwarding(tmp_path, monkeypatch):
    """P0-2: DownfoldConfig refuses retired linalg, validates verbose/finite gates, and auto-routes eigh."""
    import distrib_la
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from gw.downfold import build_transfer, pool_gram_spectrum
    from gw.downfold_config import DownfoldConfig

    src_dir = tmp_path / "src_parent"
    src_dir.mkdir()
    (src_dir / "gw.in").write_text("[gw]\nwfn_file = WFN.h5\n", encoding="utf-8")
    dst_dir = tmp_path / "dst_child"

    # 1. Valid verbose + numeric gate parsing (without retired linalg key).
    deck = tmp_path / "ok.in"
    deck.write_text(
        "[downfold]\n"
        f"source_restart = {src_dir}\n"
        f"output_restart = {dst_dir}\n"
        "mode = cur\n"
        "band_range = 1:8\n"
        "mu_small = 16\n"
        "verbose = true\n"
        "residual_refuse_above = 0.05\n"
        "memory_per_device_gb = 32.0\n",
        encoding="utf-8",
    )
    cfg = DownfoldConfig.from_input_file(str(deck))
    assert cfg.verbose is True
    assert cfg.residual_refuse_above == pytest.approx(0.05)
    assert cfg.memory_per_device_gb == pytest.approx(32.0)

    # 2. Retired linalg / non-finite / out-of-range numeric gates refused.
    for bad_key, bad_val, needle in (
        ("linalg", "local", "downfold_retired_linalg"),
        ("linalg", "distributed", "downfold_retired_linalg"),
        ("linalg", "bogus", "downfold_retired_linalg"),
        ("residual_refuse_above", "nan", "downfold_residual_refuse_above"),
        ("residual_refuse_above", "inf", "downfold_residual_refuse_above"),
        ("residual_refuse_above", "0.0", "downfold_residual_refuse_above"),
        ("residual_refuse_above", "-0.1", "downfold_residual_refuse_above"),
        ("memory_per_device_gb", "nan", "downfold_memory_budget"),
        ("memory_per_device_gb", "inf", "downfold_memory_budget"),
        ("memory_per_device_gb", "-2.0", "downfold_memory_budget"),
    ):
        bad_deck = tmp_path / f"bad_{bad_key}_{bad_val}.in"
        bad_deck.write_text(
            "[downfold]\n"
            f"source_restart = {src_dir}\n"
            f"output_restart = {dst_dir}\n"
            "mode = cur\n"
            "band_range = 1:8\n"
            "mu_small = 16\n"
            f"{bad_key} = {bad_val}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=needle):
            DownfoldConfig.from_input_file(str(bad_deck))

    # 3. pool_gram_spectrum & build_transfer auto-route via backend='auto', batched_route='auto'.
    mesh2x2 = _require_mesh2x2()
    seen_plans: list[tuple[str, str]] = []
    orig_plan = distrib_la.plan

    def _spy_plan(op, *args, **kwargs):
        if op == "eigh":
            seen_plans.append((str(kwargs.get("backend")), str(kwargs.get("batched_route"))))
        return orig_plan(op, *args, **kwargs)

    monkeypatch.setattr(distrib_la, "plan", _spy_plan)
    rng = np.random.default_rng(7)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    H = A @ A.conj().T + np.eye(8)
    S_q0 = device_put_process_local(H, NamedSharding(mesh2x2, P("x", "y")))
    ev_pool = pool_gram_spectrum(S_q0, mesh2x2, 8)
    assert ev_pool.shape == (8,) and np.all(np.isfinite(ev_pool))
    assert seen_plans[-1] == ("auto", "auto")

    S_stack = device_put_process_local(H[None, :, :], NamedSharding(mesh2x2, P(None, "x", "y")))
    T_x, _, _, ev_bt = build_transfer(
        S_stack, S_stack, mesh2x2, rcond=1e-10, announce=False,
    )
    assert ev_bt.shape == (1, 8) and np.all(np.isfinite(ev_bt))
    assert seen_plans[-1] == ("auto", "auto")
    T_x.delete()


def test_p0_4_precommit_gates_nan_rejection_and_atomic_staging(tmp_path, monkeypatch):
    """P0-4 & P0-3: assert_committed, _gate_g0_against_zeta, non-finite/non-Hermitian/NaN residual reject pre-commit."""
    import h5py
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import read_downfold_provenance
    from gw import downfold_run as dr
    from gw.downfold_config import DownfoldConfig
    from gw.downfold_report import peek_downfold_memory_inputs
    from tests.unit.test_unit_w23_downfold_engine import (
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
    )
    from wfn_loader import WfnLoader

    # 1. _gate_g0_against_zeta passes on match and raises on mismatch, NaN, or Inf.
    g0 = np.array([1.0 + 0.5j, -0.25 + 0.75j, 2.0 - 1.0j], dtype=np.complex128)
    dr._gate_g0_against_zeta(g0 * (1.0 + 1e-12), g0, lambda *a, **k: None)
    with pytest.raises(ValueError, match="downfold_zeta_g0_mismatch"):
        dr._gate_g0_against_zeta(g0 * 1.05, g0, lambda *a, **k: None)
    g0_nan = g0.copy()
    g0_nan[1] = np.nan
    with pytest.raises(ValueError, match="downfold_zeta_g0_mismatch"):
        dr._gate_g0_against_zeta(g0_nan, g0, lambda *a, **k: None)
    g0_inf = g0.copy()
    g0_inf[2] = np.inf
    with pytest.raises(ValueError, match="downfold_zeta_g0_mismatch"):
        dr._gate_g0_against_zeta(g0, g0_inf, lambda *a, **k: None)

    # 2. assert_committed refuses uncommitted bundles (COMMIT_STATE=0) in peek & read_downfold_provenance.
    uncommitted = tmp_path / "uncommitted.h5"
    with h5py.File(uncommitted, "w") as fh:
        fh.create_dataset("V_qmunu", shape=(1, 4, 4), dtype=np.complex128)
        set_commit_state(fh, False)
    uncommitted_cfg = SimpleNamespace(
        source_restart=str(uncommitted),
        mode="cur",
        mu_small="16",
        centroids_file_small="",
        band_range_left=(0, 4),
        band_range_right=(0, 4),
        bse_val_bands=None,
        bse_cond_bands=None,
        w0_lr_file="",
        report_residual=False,
    )
    with pytest.raises(ValueError, match="io_global_commit"):
        peek_downfold_memory_inputs(uncommitted_cfg)
    with pytest.raises(ValueError, match="io_global_commit"):
        read_downfold_provenance(str(uncommitted))

    mesh2x2 = _require_mesh2x2()
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))

    def _run_poisoned(tag: str, *, poison: str):
        parent = _build_fixture_na_gw_parent(
            mesh2x2, tmp_path / f"parent_{tag}", indices_L=idx_L,
            include_w0_lr=False, include_head_wings=False,
        )
        if poison in ("nan", "non_hermitian"):
            with h5py.File(parent["bundle_h5"], "r+") as fh:
                W0 = np.array(fh["W0_qmunu"][...])
                if poison == "nan":
                    W0[0, 0, 0] = np.nan + 0.0j
                else:
                    W0[0, 0, 1] += 10.0 + 5.0j
                fh["W0_qmunu"][...] = W0
                set_commit_state(fh, True)
        out_dir = tmp_path / f"child_{tag}"
        df_in = tmp_path / f"df_{tag}.in"
        extra = "report_residual = true\nresidual_refuse_above = 0.5\n" if poison == "nan_residual" else ""
        df_in.write_text(
            "[downfold]\n"
            f"source_restart = {parent['parent_dir']}\n"
            f"output_restart = {out_dir}\n"
            "mode = cur\n"
            "band_range = 1:8\n"
            "mu_small = 49\n"
            "downfold_rcond = 1e-8\n"
            + extra,
            encoding="utf-8",
        )
        return DownfoldConfig.from_input_file(str(df_in)), out_dir

    # 3a. Non-finite W0_qmunu refuses before commit and leaves no published file or .tmp artifact.
    cfg_nan, out_nan = _run_poisoned("nan", poison="nan")
    with pytest.raises(ValueError, match="downfold_nonfinite"):
        dr.run_downfold(cfg_nan, mesh2x2)
    assert not (out_nan / "tmp" / "interactions.h5").exists()
    assert not list((out_nan / "tmp").glob("isdf_tensors_*.h5"))
    assert not list((out_nan / "tmp").glob("*.tmp"))

    # 3b. Non-Hermitian W0_qmunu refuses before commit and leaves no published file or .tmp artifact.
    cfg_nh, out_nh = _run_poisoned("nh", poison="non_hermitian")
    with pytest.raises(ValueError, match="downfold_non_hermitian"):
        dr.run_downfold(cfg_nh, mesh2x2)
    assert not (out_nh / "tmp" / "interactions.h5").exists()
    assert not list((out_nh / "tmp").glob("isdf_tensors_*.h5"))
    assert not list((out_nh / "tmp").glob("*.tmp"))

    # 3c. NaN eps_W must NOT be swallowed by residual_refuse_above (must trip GATE & leave no published file).
    import jax.numpy as jnp
    cfg_nr, out_nr = _run_poisoned("nan_res", poison="nan_residual")
    dr._load_deps()
    monkeypatch.setattr(
        dr, "observable_norm2",
        lambda A, S, m: jnp.asarray([jnp.nan], dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="downfold_residual_above_limit"):
        dr.run_downfold(cfg_nr, mesh2x2)
    assert not (out_nr / "tmp" / "interactions.h5").exists()
    assert not list((out_nr / "tmp").glob("isdf_tensors_*.h5"))
    assert not list((out_nr / "tmp").glob("*.tmp"))


def test_p0_6_parent_gw_header_bse_coarse_clamp_head_attrs_and_magnetic_trs(tmp_path):
    """P0-6: [gw] parent deck, stage_bse_deck coarse-band clamp, whead/S_cart_head attrs, magnetic extend_trs=False."""
    import configparser
    import h5py
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import read_downfold_geometry
    from gw.downfold import BandWindow
    from gw.downfold_config import (
        DownfoldConfig,
        discover_parent_input_file,
        read_parent_cohsex_section,
    )
    from gw.downfold_run import run_downfold, stage_bse_deck
    from tests.unit.test_unit_w23_downfold_engine import (
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
    )
    from wfn_loader import WfnLoader

    # 1. [gw] parent header accepted by read_parent_cohsex_section and discover_parent_input_file.
    p_dir = tmp_path / "gw_header_parent"
    (p_dir / "tmp").mkdir(parents=True)
    gw_in = p_dir / "gw.in"
    gw_in.write_text(
        "[gw]\n"
        "wfn_file = WFN.h5\n"
        "kgrid_fine = 4 4 4\n"
        "number_val_bands_coarse = 20\n"
        "number_cond_bands_coarse = 30\n"
        "number_val_bands_fine = 16\n"
        "number_cond_bands_fine = 24\n",
        encoding="utf-8",
    )
    sec = read_parent_cohsex_section(str(gw_in))
    assert sec["wfn_file"] == "WFN.h5"
    assert sec["number_cond_bands_coarse"] == "30"
    fake_bundle = p_dir / "tmp" / "isdf_tensors_16.h5"
    fake_bundle.write_bytes(b"")
    assert discover_parent_input_file(str(fake_bundle)) == str(gw_in.resolve())

    # 2. stage_bse_deck clamps number_val_bands_coarse & number_cond_bands_coarse when present,
    #    and omits them when absent in parent deck.
    out_clamp = tmp_path / "staged_clamp"
    cent_f = out_clamp / "tmp" / "centroids_frac_16_downfold.txt"
    cent_f.parent.mkdir(parents=True)
    cent_f.write_text("# c\n", encoding="utf-8")
    staged = stage_bse_deck(
        str(gw_in), str(out_clamp), str(cent_f),
        window=BandWindow(left=(2, 9), right=(2, 9)),
        n_occ=5,
    )
    cp = configparser.ConfigParser()
    cp.read(staged)
    sec_name = "gw" if "gw" in cp else "cohsex"
    assert int(cp[sec_name]["number_val_bands_coarse"]) == 3
    # kgrid_fine is set, so number_cond_bands_coarse preserves H-transform guard bands (30)
    assert int(cp[sec_name]["number_cond_bands_coarse"]) == 30
    assert int(cp[sec_name]["number_val_bands_fine"]) == 3
    assert int(cp[sec_name]["number_cond_bands_fine"]) == 4

    gw_no_coarse = p_dir / "gw_no_coarse.in"
    gw_no_coarse.write_text("[gw]\nwfn_file = WFN.h5\n", encoding="utf-8")
    staged_nc = stage_bse_deck(
        str(gw_no_coarse), str(tmp_path / "staged_nc"), str(cent_f),
        window=BandWindow(left=(2, 9), right=(2, 9)),
        n_occ=5,
    )
    cp_nc = configparser.ConfigParser()
    cp_nc.read(staged_nc)
    sec_nc = "gw" if "gw" in cp_nc else "cohsex"
    assert "number_cond_bands_coarse" not in cp_nc[sec_nc]
    assert "number_val_bands_coarse" not in cp_nc[sec_nc]

    # 3. whead / S_cart_head attrs preserved AND magnetic parent (no TRS rows) keeps extend_trs=False.
    mesh2x2 = _require_mesh2x2()
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        sym = wfn.symmetry()
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        sym_mats_sp = np.asarray(sym.sym_matrices, dtype=np.int32)
        tnp_sp = np.asarray(sym.translations, dtype=np.float64)

    parent = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / "parent_p06", indices_L=idx_L,
        include_w0_lr=False, include_head_wings=True,
    )
    from file_io.centroids import rows_to_frac
    from file_io.restart_bundle import read_interaction_orbits
    from symmetry_maps import QirrTables, stamp_qirr_tensor, verify_centroid_orbit_closure

    parent_tables = read_interaction_orbits(
        str(parent["bundle_h5"]), len(idx_L), lambda *a, **k: None, mesh=mesh2x2
    )
    n_spat = int(parent_tables.n_sym_spatial)
    verdict_L = verify_centroid_orbit_closure(
        rows_to_frac(idx_L, fft_grid), sym_mats_sp, tnp=tnp_sp,
    )
    # Convert parent q_irr tables to magnetic (spatial-only, no TRS rows; sym_idx_q < n_spat).
    mag_tables = QirrTables(
        irr_idx_q=np.asarray(parent_tables.irr_idx_q),
        sym_idx_q=np.asarray(parent_tables.sym_idx_q) % n_spat,
        q_irr_frac=np.asarray(parent_tables.q_irr_frac),
        sym_perm=np.asarray(parent_tables.sym_perm)[:n_spat, :],
        L_table=np.asarray(parent_tables.L_table)[:n_spat, :],
        n_sym_spatial=n_spat,
    )
    with h5py.File(parent["bundle_h5"], "r+") as fh:
        wh = fh["whead"] if "whead" in fh else fh.create_dataset("whead", data=np.complex128(1.23))
        wh.attrs["head_correction"] = "analytic_3d"
        wh.attrs["response_kind"] = "rpa"
        wh.attrs["head_source"] = "gw_exact_head"
        sc = fh["S_cart_head"] if "S_cart_head" in fh else fh.create_dataset(
            "S_cart_head", data=np.eye(3, dtype=np.complex128)
        )
        sc.attrs["convention"] = "cart_dipole_ry"
        sc.attrs["omega_ry"] = np.float64(0.0)
        for tname in ("V_qmunu", "W0_qmunu"):
            if tname in fh:
                stamp_qirr_tensor(
                    fh, tname, tables=mag_tables,
                    closure_verdict=verdict_L,
                    n_rmu_logical=len(idx_L), data_ready=True,
                )
        set_commit_state(fh, True)

    out_dir = tmp_path / "child_p06"
    df_in = tmp_path / "df_p06.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_dir}\n"
        "mode = cur\n"
        "band_range = 1:8\n"
        "mu_small = 49\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    cfg = DownfoldConfig.from_input_file(str(df_in))
    res = run_downfold(cfg, mesh2x2)

    child_geom = read_downfold_geometry(res.output_file, mesh=mesh2x2)
    assert child_geom["whead_attrs"]["head_correction"] == "analytic_3d"
    assert child_geom["whead_attrs"]["response_kind"] == "rpa"
    assert child_geom["whead_attrs"]["head_source"] == "gw_exact_head"
    assert child_geom["S_cart_attrs"]["convention"] == "cart_dipole_ry"
    assert float(child_geom["S_cart_attrs"]["omega_ry"]) == pytest.approx(0.0)
    child_tables = read_interaction_orbits(
        res.output_file, len(idx_L), lambda *a, **k: None, mesh=mesh2x2
    )
    assert int(child_tables.sym_perm.shape[0]) == n_spat, (
        f"magnetic parent (no TRS) must preserve n_sym_spatial={n_spat} rows, "
        f"got {child_tables.sym_perm.shape[0]}"
    )


def test_downfold_mode_auto_selects_overlap_on_dft_and_cur_on_qp_parent(tmp_path):
    """mode='auto' (default) picks 'overlap' on DFT parents and 'cur' on QP-rotated parents;
    explicit mode='overlap' still refuses GATE downfold_overlap_qp_wfn on QP-rotated parents."""
    h5py = pytest.importorskip("h5py")
    from common.parallel_transport import WFN_FINGERPRINT_SCHEME, wfn_fingerprint
    from file_io.centroids import write_centroid_file
    from file_io.commit_state import set_commit_state
    from file_io.qp_wfn import (
        QP_STATE_SOURCE_DATASET,
        QP_STATE_SOURCE_SCHEMA,
        encode_qp_state_source_provenance,
    )
    from gw.downfold_config import DOWNFOLD_DEFAULTS, DownfoldConfig
    from gw.downfold_report import peek_downfold_memory_inputs
    from gw.downfold_run import run_downfold
    from tests.unit.test_unit_w23_downfold_engine import (
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
    )
    from wfn_loader import WfnLoader

    assert DOWNFOLD_DEFAULTS["mode"] == "auto"

    mesh2x2 = _require_mesh2x2()
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))
        wfn_fp = str(wfn_fingerprint(wfn))

    # 1. DFT-orbital parent bundle: omitted mode (= "auto") -> overlap
    parent_dft = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / "parent_dft", indices_L=idx_L,
        include_w0_lr=False, include_head_wings=False,
    )
    cent_S_file = tmp_path / "cent_small_auto.txt"
    write_centroid_file(str(cent_S_file), idx_S, fft_grid, fft_grid, header="auto small")

    df_dft = tmp_path / "df_dft_auto.in"
    df_dft.write_text(
        "[downfold]\n"
        f"source_restart = {parent_dft['parent_dir']}\n"
        f"output_restart = {tmp_path / 'child_dft_auto'}\n"
        f"centroids_file_small = {cent_S_file}\n"
        "band_range = 1:7\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    cfg_dft = DownfoldConfig.from_input_file(str(df_dft))
    assert cfg_dft.mode == "auto"
    pf_dft = peek_downfold_memory_inputs(cfg_dft)
    assert pf_dft["is_qp_rotated"] is False
    assert pf_dft["resolved_mode"] == "overlap"
    res_dft = run_downfold(cfg_dft, mesh2x2)
    assert res_dft.mode == "overlap"

    # 2. QP-rotated parent bundle: mode = "auto" -> cur; explicit mode = "overlap" -> GATE downfold_overlap_qp_wfn
    parent_qp = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / "parent_qp", indices_L=idx_L,
        include_w0_lr=False, include_head_wings=False,
    )
    with WfnLoader(parent_qp["wfn_path"]) as wfn_qp_src:
        wfn_fp = str(wfn_fingerprint(wfn_qp_src))
    qp_record = {
        "schema": QP_STATE_SOURCE_SCHEMA,
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "wfn_fingerprint": wfn_fp,
        "qp_wfn_stamp": {
            "scheme": "lorrax.qp-wfn.v1",
            "band_start": 0,
            "band_stop": 10,
            "source": "unit_test_qsgw",
        },
    }
    with h5py.File(parent_qp["bundle_h5"], "r+") as fh:
        if QP_STATE_SOURCE_DATASET in fh:
            del fh[QP_STATE_SOURCE_DATASET]
        fh.create_dataset(QP_STATE_SOURCE_DATASET, data=encode_qp_state_source_provenance(qp_record))
        set_commit_state(fh, True)

    df_qp = tmp_path / "df_qp_auto.in"
    df_qp.write_text(
        "[downfold]\n"
        f"source_restart = {parent_qp['parent_dir']}\n"
        f"output_restart = {tmp_path / 'child_qp_auto'}\n"
        "band_range = 1:7\n"
        "mu_small = 49\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    cfg_qp = DownfoldConfig.from_input_file(str(df_qp))
    assert cfg_qp.mode == "auto"
    pf_qp = peek_downfold_memory_inputs(cfg_qp)
    assert pf_qp["is_qp_rotated"] is True
    assert pf_qp["resolved_mode"] == "cur"
    res_qp = run_downfold(cfg_qp, mesh2x2)
    assert res_qp.mode == "cur"

    # Explicit mode = overlap on QP-rotated parent MUST still refuse GATE downfold_overlap_qp_wfn
    df_qp_ov = tmp_path / "df_qp_overlap.in"
    df_qp_ov.write_text(
        "[downfold]\n"
        f"source_restart = {parent_qp['parent_dir']}\n"
        f"output_restart = {tmp_path / 'child_qp_overlap'}\n"
        "mode = overlap\n"
        "band_range = 1:7\n"
        "mu_small = 32\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    cfg_qp_ov = DownfoldConfig.from_input_file(str(df_qp_ov))
    with pytest.raises(ValueError, match="GATE downfold_overlap_qp_wfn"):
        run_downfold(cfg_qp_ov, mesh2x2)

    # mode = auto with overlap-only multiplier (e.g. 16x) refuses cleanly when resolved to cur
    df_qp_mult = tmp_path / "df_qp_mult.in"
    df_qp_mult.write_text(
        "[downfold]\n"
        f"source_restart = {parent_qp['parent_dir']}\n"
        f"output_restart = {tmp_path / 'child_qp_mult'}\n"
        "band_range = 1:7\n"
        "mu_small = 16x\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    cfg_qp_mult = DownfoldConfig.from_input_file(str(df_qp_mult))
    with pytest.raises(ValueError, match="GATE downfold_mu_small_multiplier_mode"):
        run_downfold(cfg_qp_mult, mesh2x2)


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
