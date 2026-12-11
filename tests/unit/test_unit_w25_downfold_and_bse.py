"""Unit tests for Wave 25C downfold & fine-grid BSE fixes:

1. Task 1 (Frontier ROCm/CUDA multi-process crash fix): ``downfold_run.run_downfold``
   resolves ``memory_per_device_gb > 0`` through ``common.gpu_utils.resolve_device_budget_gb``
   (keeping ``lxkit.memory._HOOK['agree']`` intact for ``P >= 2``) and safely resolves
   ``memory_per_device_gb == 0`` via ``device_budget_bytes()``.
2. Task 2 (78x WFN I/O speedup in Stage 3): ``mode = 'overlap'`` samples ONLY the
   retained ``[b_lo, b_hi)`` window (padded to ``nb_win_pad`` with ``b_id_4_user = b_hi``)
   instead of all ``nb_parent`` bands, matches full-band sampling to ``< 1e-13``, handles
   tail-touching odd windows, and loads cleanly in coarse BSE.
3. Task 3 (``mu_small = auto`` BSE OOM guard): warns prominently with predicted ``N_mu_df``
   and implied ``20x20x1`` fine-grid ``W_R_fine`` size (``8 * N_mu_df^2 * 400 / P``) when
   ``N_mu_df > 10_000``, without altering small/medium runs.
4. Task 4 (``bse_setup`` ``need_x=False`` & downfolded coarse valence window tightening):
   ``compute_wfns_fi(..., need_x=False)`` skips allocating ``psi_rmuT_X`` with identical
   ``psi_rmu_Y``/``enk_full``, ``bse_densify`` passes ``need_x=False``, and
   ``_resolve_coarse_valence_window`` tightens downfolded coarse valence windows across
   verified multiplet-clean global sub-gaps (``>= 0.5 eV``) with exact H-transform parity
   and exact ``eqp_co_corrections`` absolute band alignment.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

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


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 JAX devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


# ===========================================================================
# Task 1: resolve_device_budget_gb in downfold_run (P >= 2 agree-hook safety)
# ===========================================================================


@pytest.mark.parametrize("mem_gb", [40.0, 0.0])
def test_downfold_run_resolves_budget_with_agree_hook_intact(
    mesh2x2, tmp_path, monkeypatch, mem_gb
):
    """run_downfold uses resolve_device_budget_gb / device_budget_bytes so _HOOK['agree'] is set."""
    from common import gpu_utils
    from file_io.centroids import write_centroid_file
    from gw.downfold_config import DownfoldConfig
    from gw.downfold_run import run_downfold
    from lxkit import memory
    from tests.unit.test_unit_w23_downfold_engine import (
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
    )
    from wfn_loader import WfnLoader

    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))

    parent = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / f"parent_{int(mem_gb)}", indices_L=idx_L,
        include_w0_lr=False, include_head_wings=False,
    )
    cent_S_file = tmp_path / f"cent_small_{int(mem_gb)}.txt"
    write_centroid_file(str(cent_S_file), idx_S, fft_grid, fft_grid, header="test small")

    df_in = tmp_path / f"downfold_{int(mem_gb)}.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {tmp_path / f'child_{int(mem_gb)}'}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        "band_range = 3:7\n"
        f"memory_per_device_gb = {mem_gb}\n",
        encoding="utf-8",
    )

    # Clear memory state (simulating fresh process where _HOOK['agree'] is None).
    memory.reset(run=True)
    assert memory._HOOK["agree"] is None

    seen_calls: list[float] = []
    orig_resolve = gpu_utils.resolve_device_budget_gb

    def _spy_resolve(deck_gb: float = 0.0, linalg: str = "local") -> float:
        seen_calls.append(float(deck_gb))
        return orig_resolve(deck_gb, linalg=linalg)

    monkeypatch.setattr(gpu_utils, "resolve_device_budget_gb", _spy_resolve)

    cfg = DownfoldConfig.from_input_file(str(df_in))
    res = run_downfold(cfg, mesh2x2)
    assert os.path.isfile(res.output_file)

    assert len(seen_calls) >= 1
    assert seen_calls[0] == pytest.approx(mem_gb)
    assert memory._HOOK["agree"] is gpu_utils.minimum_process_budget_gb
    assert "budget" in memory.run()

    # Verify multi-process memory.room() succeeds with _HOOK['agree'] populated.
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(
        gpu_utils, "minimum_process_budget_gb", lambda val: float(val)
    )
    memory._HOOK["agree"] = gpu_utils.minimum_process_budget_gb
    room_val = memory.room(bucketed=False)
    assert isinstance(room_val, int) and room_val >= 0


# ===========================================================================
# Task 2: Stage-3 narrow band read parity (< 1e-13) + coarse BSE round-trip
# ===========================================================================


@pytest.mark.parametrize(
    "band_range_str,b_lo,b_hi,expected_pad",
    [
        ("3:7", 3, 7, 4),    # even interior window (4 of 14 bands)
        ("1:8", 1, 8, 8),    # odd interior window (7 -> padded to 8)
        ("7:14", 7, 14, 8),  # tail-touching odd window (b_lo + nb_win_pad = 15 > nbands = 14)
    ],
)
def test_downfold_overlap_stage3_reads_only_retained_window_with_exact_parity(
    mesh2x2, tmp_path, monkeypatch, band_range_str, b_lo, b_hi, expected_pad
):
    """mode='overlap' reads ONLY [b_lo, b_lo + nb_win_pad) from WFN.h5 and matches full-band < 1e-13."""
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

    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        sym = wfn.symmetry()
        nb_total = int(wfn.nbands)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))
        ref_psi_S_all = _sample_parent_psi_exact(wfn, sym, idx_S, fft_grid, (0, nb_total))

    tag = band_range_str.replace(":", "_")
    parent = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / f"parent_{tag}", indices_L=idx_L,
        include_w0_lr=True, include_head_wings=True,
    )
    # Append explicit GW band counts matching the parent bundle's band_window [0, 0, 5, nb, nb]
    # so coarse BSE's unfold_parent_faces authenticates the staged bse.in end-to-end.
    with open(parent["gw_in"], "a", encoding="utf-8") as fh:
        fh.write(f"compute_mode = cohsex\nnval = 5\nncond = {nb_total - 5}\nnband = {nb_total}\n")
    cent_S_file = tmp_path / f"cent_small_{tag}.txt"
    write_centroid_file(str(cent_S_file), idx_S, fft_grid, fft_grid, header="test small")

    out_dir = tmp_path / f"child_{tag}"
    df_in = tmp_path / f"downfold_{tag}.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_dir}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        f"band_range = {band_range_str}\n"
        "downfold_rcond = 1e-8\n"
        "write_bse_deck = true\n",
        encoding="utf-8",
    )

    seen_loads: list[tuple[tuple[int, int], int]] = []
    orig_load = psi_G_store.load_parent_psi_G

    def _spy_load(*args, **kwargs):
        seen_loads.append((tuple(kwargs["band_range"]), int(kwargs["meta"].b_id_4_user)))
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(psi_G_store, "load_parent_psi_G", _spy_load)

    cfg = DownfoldConfig.from_input_file(str(df_in))
    res = run_downfold(cfg, mesh2x2)

    assert len(seen_loads) == 1
    got_range, got_b_id_4_user = seen_loads[0]
    assert got_range == (b_lo, b_lo + expected_pad)
    assert got_b_id_4_user == b_hi
    assert (got_range[1] - got_range[0]) < nb_total

    # Child psi_parent_y on [b_lo, b_hi) matches brute-force full-band sampling to < 1e-13!
    psi_child_win = read_raw_parent_psi_slice(
        res.output_file, mesh2x2, band_range=(b_lo, b_hi)
    )
    got_psi = np.asarray(gather_to_host(psi_child_win), dtype=np.complex128)[
        :, : (b_hi - b_lo), :, : len(idx_S)
    ]
    ref_slice = ref_psi_S_all[:, b_lo:b_hi, :, :]
    rel_err = float(
        np.max(np.abs(got_psi - ref_slice))
        / max(float(np.max(np.abs(ref_slice))), 1e-30)
    )
    assert rel_err < 1e-13, f"narrow-band Stage 3 psi mismatch rel={rel_err:.3e}"

    with h5py.File(res.output_file, "r") as fh:
        assert tuple(int(v) for v in fh["downfold_provenance"].attrs["psi_populated_band_range"]) == (
            b_lo, b_hi
        )
        assert int(fh["psi_parent_y"].shape[1]) == nb_total

    # End-to-end coarse BSE load on the staged bse.in for the VBM-centered 3:7 window (2v x 2c, n_occ=5).
    if (b_lo, b_hi) == (3, 7):
        from bse.bse_loading import load_bse_data_from_restart_sharded

        bse_data = load_bse_data_from_restart_sharded(
            res.output_file,
            n_val=2,
            n_cond=2,
            mesh_xy=mesh2x2,
            input_file=res.bse_deck_file,
            n_occ=5,
            degeneracy_mode="off",
            coupling_legs=False,
        )
        assert bse_data["n_val"] == 2 and bse_data["n_cond"] == 2
        assert bse_data["n_rmu"] == len(idx_S)
        psi_v = np.asarray(gather_to_host(bse_data["psi_v_Y"]))[:, :2, :, : len(idx_S)]
        psi_c = np.asarray(gather_to_host(bse_data["psi_c_X"]))[:, :2, :, : len(idx_S)]
        assert np.all(np.isfinite(psi_v)) and float(np.linalg.norm(psi_v)) > 0.0
        assert np.all(np.isfinite(psi_c)) and float(np.linalg.norm(psi_c)) > 0.0


# ===========================================================================
# Task 3: mu_small = auto large-grid BSE OOM warning
# ===========================================================================


def test_auto_mu_small_large_prediction_warning(caplog, monkeypatch, mesh2x2):
    """mu_small = auto warns with predicted N_mu_df and implied 20x20x1 W_R_fine size when > 10,000."""
    from gw import downfold_run as DR
    from gw.downfold import BandWindow

    # Direct helper checks (threshold boundary + exact 73.7 GB/rank calculation at 19200, P=16).
    with caplog.at_level(logging.WARNING, logger="gw.downfold_run"):
        assert DR._warn_if_auto_mu_small_large(6000, 16) is False
        assert DR._warn_if_auto_mu_small_large(10_000, 16) is False
        assert len(caplog.records) == 0

        assert DR._warn_if_auto_mu_small_large(19_200, 16) is True
        assert len(caplog.records) == 1
        rec = caplog.records[0]
        assert "19200" in rec.message
        assert "73.7 GB/rank" in rec.message
        assert "20x20x1" in rec.message
        assert "P=16" in rec.message
        assert rec.lorrax["id"] == "downfold_auto_mu_small_bse_oom_risk"

    # Integration check through _generate_small_centroids_for_window(target_n="auto") vs explicit int.
    import centroid.count_rule as cc_rule
    import centroid.kmeans_isdf as cc_km
    import centroid.sampling_metric as cc_sm
    import centroid.sketch_select as cc_sk

    fake_fft = (30, 30, 30)  # n_rtot = 27,000 > 19,200
    fake_wfn = SimpleNamespace(
        fft_grid=fake_fft,
        avec=np.eye(3, dtype=np.float64),
        alat=10.0,
        atom_crys=None,
        atom_types=None,
        nspinor=1,
        nelec=8,
        num_electrons=16.0,
        cell_volume=1000.0,
        adopt_mesh=lambda _m: None,
    )
    fake_rule = SimpleNamespace(predicted=lambda _ref: 19_200)
    monkeypatch.setattr(
        cc_sm,
        "build_feature_metric_diagonal",
        lambda *a, **k: (np.ones(fake_fft, dtype=np.float64), None),
    )
    monkeypatch.setattr(cc_rule, "count_rule_for_windows", lambda **k: (fake_rule, {}))
    monkeypatch.setattr(
        cc_km,
        "weighted_kmeans_jax",
        lambda *a, **k: (None, np.zeros((4, 3), dtype=np.float64), None, None),
    )
    monkeypatch.setattr(
        cc_km,
        "snap_centroids_to_grid",
        lambda c, g, deduplicate=True: (np.zeros((4, 3), dtype=np.int64), c, 0),
    )
    monkeypatch.setattr(
        cc_sk,
        "prune_candidates_by_sketch",
        lambda **k: (k["cand_idx"], 4),
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="gw.downfold_run"):
        DR._generate_small_centroids_for_window(
            wfn=fake_wfn,
            sym=SimpleNamespace(),
            window=BandWindow((2, 10), (2, 10)),
            target_n="auto",
            mesh_xy=mesh2x2,
            oversample=1.0,
        )
    assert any("19200" in r.message and "20x20x1" in r.message for r in caplog.records)

    # Explicit integer target_n does NOT emit the auto-sizing warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="gw.downfold_run"):
        DR._generate_small_centroids_for_window(
            wfn=fake_wfn,
            sym=SimpleNamespace(),
            window=BandWindow((2, 10), (2, 10)),
            target_n=19_200,
            mesh_xy=mesh2x2,
            oversample=1.0,
        )
    assert not any("mu_small = auto" in r.message for r in caplog.records)


def test_generate_small_centroids_decide_init_uses_kmeans_target(mesh2x2, monkeypatch):
    """Audit L1: _decide_init_method receives kmeans_target (not N_c), so 6000*3=18000 -> 'random'."""
    import centroid.count_rule as cc_rule
    import centroid.kmeans_isdf as cc_km
    import centroid.sampling_metric as cc_sm
    import centroid.sketch_select as cc_sk
    from gw import downfold_run as DR
    from gw.downfold import BandWindow

    # 80x80x80 = 512,000 grid points: 6000 <= 8192 ('kpp'), 18000 > 8192 ('random').
    fake_fft = (80, 80, 80)
    fake_wfn = SimpleNamespace(
        fft_grid=fake_fft,
        avec=np.eye(3, dtype=np.float64),
        alat=10.0,
        atom_crys=None,
        atom_types=None,
        nspinor=1,
        nelec=8,
        num_electrons=16.0,
        cell_volume=1000.0,
        adopt_mesh=lambda _m: None,
    )
    monkeypatch.setattr(
        cc_sm,
        "build_feature_metric_diagonal",
        lambda *a, **k: (np.ones(fake_fft, dtype=np.float64), None),
    )
    monkeypatch.setattr(
        cc_rule,
        "count_rule_for_windows",
        lambda **k: (SimpleNamespace(predicted=lambda _ref: 6000), {}),
    )
    seen_init: list[tuple[int, str]] = []

    def _spy_kmeans(*a, **k):
        seen_init.append((int(k["N_c"]), str(k["init_method"])))
        return None, np.zeros((4, 3), dtype=np.float64), None, None

    monkeypatch.setattr(cc_km, "weighted_kmeans_jax", _spy_kmeans)
    monkeypatch.setattr(
        cc_km,
        "snap_centroids_to_grid",
        lambda c, g, deduplicate=True: (np.zeros((4, 3), dtype=np.int64), c, 0),
    )
    monkeypatch.setattr(
        cc_sk,
        "prune_candidates_by_sketch",
        lambda **k: (k["cand_idx"], 4),
    )

    # N_c = 6000 <= 8192, oversample = 3.0 -> kmeans_target = 18000 > 8192 -> 'random'.
    DR._generate_small_centroids_for_window(
        wfn=fake_wfn,
        sym=SimpleNamespace(),
        window=BandWindow((2, 10), (2, 10)),
        target_n=6000,
        mesh_xy=mesh2x2,
        oversample=3.0,
    )
    # Small kmeans_target = 64 <= 8192 -> 'kpp'.
    DR._generate_small_centroids_for_window(
        wfn=fake_wfn,
        sym=SimpleNamespace(),
        window=BandWindow((2, 10), (2, 10)),
        target_n=64,
        mesh_xy=mesh2x2,
        oversample=1.0,
    )
    assert seen_init == [(18_000, "random"), (64, "kpp")]


def test_nested_cur_downfold_respects_parent_psi_populated_band_range(mesh2x2, tmp_path, monkeypatch):
    """Audit H2: nested mode='cur' on an overlap parent streams ONLY [pop_lo, pop_hi) and gates out-of-range windows."""
    from file_io.centroids import write_centroid_file
    from file_io.restart_bundle import read_downfold_provenance
    from file_io.slab_io import SlabIO
    from gw.downfold_config import DownfoldConfig
    from gw.downfold_run import run_downfold
    from tests.unit.test_unit_w23_downfold_engine import (
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
    )
    from wfn_loader import WfnLoader

    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))

    parent = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / "parent_gw", indices_L=idx_L,
        include_w0_lr=False, include_head_wings=False,
    )
    cent_S_file = tmp_path / "centroids_small.txt"
    write_centroid_file(str(cent_S_file), idx_S, fft_grid, fft_grid, header="small")

    # Step 1: overlap downfold populating ONLY [2, 9) out of [0, 14).
    ov_dir = tmp_path / "child_ov"
    ov_in = tmp_path / "df_ov.in"
    ov_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {ov_dir}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        "band_range = 2:9\n"
        "downfold_rcond = 1e-8\n"
        "report_residual = false\n"
        "write_bse_deck = false\n",
        encoding="utf-8",
    )
    res_ov = run_downfold(DownfoldConfig.from_input_file(str(ov_in)), mesh2x2)
    ov_prov = read_downfold_provenance(res_ov.output_file)
    assert ov_prov is not None
    assert tuple(int(v) for v in ov_prov["psi_populated_band_range"]) == (2, 9)

    # Poison unpopulated bands [0, 2) and [9, 14) with NaN to prove nested CUR never reads them.
    with h5py.File(res_ov.output_file, "r+") as f:
        psi_ov = np.asarray(f["psi_parent_y"])
        psi_ov[:, :2] = np.nan
        psi_ov[:, 9:] = np.nan
        f["psi_parent_y"][...] = psi_ov
        psi_ov_pop = np.asarray(f["psi_parent_y"][:, 2:9]).copy()

    # Step 2a: nested window extending outside [2, 9) MUST be refused by gate.
    bad_in = tmp_path / "df_cur_bad.in"
    bad_in.write_text(
        "[downfold]\n"
        f"source_restart = {ov_dir}\n"
        f"output_restart = {tmp_path / 'child_cur_bad'}\n"
        f"parent_input_file = {parent['gw_in']}\n"
        f"parent_centroids_file = {cent_S_file}\n"
        "mode = cur\n"
        f"mu_small = {int(idx_S.shape[0])}\n"
        "band_range = 1:7\n"
        "downfold_rcond = 1e-8\n"
        "report_residual = false\n"
        "write_bse_deck = false\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE downfold_window_outside_parent_populated"):
        run_downfold(DownfoldConfig.from_input_file(str(bad_in)), mesh2x2)

    # Step 2b: nested CUR on [3, 7) inside [2, 9) reads ONLY bands inside [2, 9) and preserves provenance.
    read_psi_spans: list[tuple[int, int]] = []
    orig_read_slab = SlabIO.read_slab

    def _spy_read_slab(self, name, *args, **kwargs):
        if name == "psi_parent_y":
            off = kwargs.get("offset")
            vsh = kwargs.get("valid_shape")
            if off is not None and vsh is not None:
                read_psi_spans.append((int(off[1]), int(off[1]) + int(vsh[1])))
        return orig_read_slab(self, name, *args, **kwargs)

    monkeypatch.setattr(SlabIO, "read_slab", _spy_read_slab)
    cur_dir = tmp_path / "child_cur_ok"
    cur_in = tmp_path / "df_cur_ok.in"
    cur_in.write_text(
        "[downfold]\n"
        f"source_restart = {ov_dir}\n"
        f"output_restart = {cur_dir}\n"
        f"parent_input_file = {parent['gw_in']}\n"
        f"parent_centroids_file = {cent_S_file}\n"
        "mode = cur\n"
        f"mu_small = {int(idx_S.shape[0])}\n"
        "band_range = 3:7\n"
        "downfold_rcond = 1e-8\n"
        "report_residual = false\n"
        "write_bse_deck = false\n",
        encoding="utf-8",
    )
    res_cur = run_downfold(DownfoldConfig.from_input_file(str(cur_in)), mesh2x2)
    assert read_psi_spans, "expected at least one psi_parent_y read_slab call"
    assert all(lo >= 2 and hi <= 9 for lo, hi in read_psi_spans), read_psi_spans
    assert (2, 9) in read_psi_spans

    cur_prov = read_downfold_provenance(res_cur.output_file)
    assert cur_prov is not None
    assert tuple(int(v) for v in cur_prov["psi_populated_band_range"]) == (2, 9)
    keep_idx = np.asarray(cur_prov["keep_idx"], dtype=np.int64)
    with h5py.File(res_cur.output_file, "r") as f:
        psi_cur_pop = np.asarray(f["psi_parent_y"][:, 2:9])
    assert np.all(np.isfinite(psi_cur_pop))
    np.testing.assert_allclose(psi_cur_pop, psi_ov_pop[:, :, :, keep_idx], atol=1e-13, rtol=1e-13)


# ===========================================================================
# Task 4A: bse_setup.compute_wfns_fi(need_x=False) & bse_densify wiring
# ===========================================================================


@pytest.mark.parametrize("return_coeffs", [False, True])
def test_compute_wfns_fi_need_x_false_skips_psi_rmuT_X_with_identical_psi_rmu_Y(
    mesh2x2, return_coeffs
):
    """need_x=False returns psi_rmuT_X=None while matching need_x=True psi_rmu_Y/enk_full/lam_fi < 1e-14."""
    from bandstructure.bse_setup import compute_wfns_fi
    from common.collectives import device_put_process_local, gather_to_host
    from common.gpu_utils import device_budget_bytes
    from isdf.galerkin import NodalInterp

    device_budget_bytes()
    rng = np.random.default_rng(2504 + int(return_coeffs))
    kgrid_co = (2, 2, 1)
    kgrid_fine = (3, 3, 1)
    nk_co = 4
    nb_co = 8
    n_nodes = 12
    n_mu = 10
    ns = 1
    rank = n_nodes * ns

    lat = np.array([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 20.0]], dtype=np.float64)
    node_frac = rng.random((n_nodes, 3))
    target_frac = rng.random((n_mu, 3))

    # Build orthonormal ctilde (nk_co, nb_co, rank) and smooth nodal/target values.
    ctilde_np = np.zeros((nk_co, nb_co, rank), dtype=np.complex128)
    for k in range(nk_co):
        q_mat, _ = np.linalg.qr(
            rng.standard_normal((rank, nb_co)) + 1j * rng.standard_normal((rank, nb_co))
        )
        ctilde_np[k] = q_mat.T
    target_np = (
        rng.standard_normal((nk_co, nb_co, n_mu))
        + 1j * rng.standard_normal((nk_co, nb_co, n_mu))
    ) * 0.25
    enk_np = np.linspace(-1.0, 0.8, nb_co, dtype=np.float64)[:, None] + rng.uniform(
        -0.01, 0.01, (nb_co, nk_co)
    )
    enk_np = np.sort(enk_np, axis=0)

    ctilde_dev = device_put_process_local(
        ctilde_np, NamedSharding(mesh2x2, P(None, None, ("x", "y")))
    )
    nodal_dev = device_put_process_local(
        ctilde_np, NamedSharding(mesh2x2, P(None, None, ("x", "y")))
    )
    target_dev = device_put_process_local(
        target_np, NamedSharding(mesh2x2, P(None, None, None))
    )
    enk_dev = device_put_process_local(enk_np, NamedSharding(mesh2x2, P()))
    B_at_mu = NodalInterp(
        nodal_dev, node_frac, lat, sys_dim=2, nspinor=ns,
        target=target_dev, target_frac=target_frac,
    )

    common_kw = dict(
        ctilde=ctilde_dev,
        B_at_mu=B_at_mu,
        enk_sigma=enk_dev,
        kgrid_co=kgrid_co,
        kgrid_fine=kgrid_fine,
        band_window_fi=(0, 4),
        mesh_xy=mesh2x2,
        return_coeffs=return_coeffs,
        n_mu_out=12,
        log_fn=lambda *_a, **_k: None,
    )
    b_with_x = compute_wfns_fi(**common_kw, need_x=True)
    b_no_x = compute_wfns_fi(**common_kw, need_x=False)

    assert b_with_x.psi_rmuT_X is not None
    assert b_with_x.psi_rmuT_X.shape == (9, 12, 4, 1)
    assert b_no_x.psi_rmuT_X is None

    np.testing.assert_allclose(
        np.asarray(gather_to_host(b_no_x.psi_rmu_Y)),
        np.asarray(gather_to_host(b_with_x.psi_rmu_Y)),
        atol=1e-14,
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(gather_to_host(b_no_x.enk_full)),
        np.asarray(gather_to_host(b_with_x.enk_full)),
        atol=1e-14,
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(gather_to_host(b_no_x.lam_fi)),
        np.asarray(gather_to_host(b_with_x.lam_fi)),
        atol=1e-14,
        rtol=1e-14,
    )
    if return_coeffs:
        np.testing.assert_allclose(
            np.asarray(gather_to_host(b_no_x.coeffs_fi)),
            np.asarray(gather_to_host(b_with_x.coeffs_fi)),
            atol=1e-14,
            rtol=1e-14,
        )


def test_bse_densify_passes_need_x_false_to_compute_wfns_fi(mesh2x2, monkeypatch):
    """_interpolate_bse_data_to_grid passes need_x=False to compute_wfns_fi."""
    from bandstructure import bse_setup as ht_bs
    from bandstructure import fh_interp as ht_fh
    from bse import bse_densify as BD
    from bse import bse_window as bw
    from bse import exciton_bands as exb
    from bse.bse_ring_comm import make_bse_shardings
    from common.collectives import device_put_process_local
    from file_io import qp_wfn
    from gw import gw_config

    sh = make_bse_shardings(mesh2x2)
    nk_f, nv, nc, ns, n_rmu = 4, 4, 4, 1, 8
    fake_wfn = SimpleNamespace(fft_grid=(8, 8, 8))
    fake_sym = SimpleNamespace(unfolded_kpts=np.zeros((2, 3)))
    fake_meta = SimpleNamespace(sys_dim=2)
    fake_basis = SimpleNamespace(
        ctilde=np.zeros((2, nv + nc + 4, 4)),
        basis_at_nodes=np.zeros((4, n_rmu)),
        band_range=(0, nv + nc + 4),
    )
    fake_bundle = SimpleNamespace(
        psi_rmu_Y=device_put_process_local(
            np.zeros((nk_f, nv + nc, ns, n_rmu), dtype=np.complex128),
            NamedSharding(mesh2x2, P(None, None, None, "y")),
        ),
        psi_rmuT_X=None,
        enk_full=device_put_process_local(
            np.zeros((nk_f, nv + nc), dtype=np.float64), NamedSharding(mesh2x2, P())
        ),
    )

    seen_need_x: list[object] = []

    def _spy_wfns_fi(*a, **kw):
        seen_need_x.append(kw.get("need_x", "<missing>"))
        return fake_bundle

    monkeypatch.setattr(
        gw_config, "read_lorrax_input",
        lambda *a, **k: {"nval": nv, "ncond": nc + 4, "head_minibz_average": False},
    )
    monkeypatch.setattr(gw_config, "resolve_distrib_la_batched_route", lambda *a, **k: "auto")
    monkeypatch.setattr(gw_config, "resolve_band_request", lambda *a, **k: None)
    monkeypatch.setattr(bw, "_parse_wfn_path", lambda *a, **k: "WFN.h5")
    monkeypatch.setattr(qp_wfn, "refuse_conflicting_qp_state_sources", lambda **k: None)
    monkeypatch.setattr(exb, "resolve_isdf_basis", lambda *a, **k: ("child.txt", None))
    monkeypatch.setattr(
        ht_fh, "initialize_wfns",
        lambda *a, **k: (fake_wfn, fake_sym, fake_meta, mesh2x2, fake_basis, np.zeros((2, nv + nc + 4))),
    )
    monkeypatch.setattr(ht_bs, "compute_wfns_fi", _spy_wfns_fi)

    base_data = {
        "nkx": 2, "nky": 1, "nkz": 1,
        "n_val": nv, "n_cond": nc, "n_val_pad": nv, "n_cond_pad": nc,
        "n_rmu": n_rmu, "n_rmu_pad": n_rmu,
        "V_q0": device_put_process_local(np.zeros((n_rmu, n_rmu), dtype=np.complex128), sh.V),
        "V_q_full": None, "W_q": None, "w_loaded": False,
        "q0_head": "rank1", "q0_head_ry": 0.0, "exchange_channel": "singlet",
    }
    BD._interpolate_bse_data_to_grid(
        base_data, (2, 2, 1), "rst.h5", "deck.in", mesh2x2,
        coupling_legs=False, wfn=fake_wfn, sym=fake_sym,
    )
    assert seen_need_x == [False]


def test_read_stored_velocity_sharded_passes_require_square(mesh2x2, monkeypatch):
    """Audit H1: _read_stored_velocity_sharded passes require_square=True to read_dipole_parent_window."""
    from bse import bse_densify as BD
    from file_io import dipole as fi_dip
    from file_io import restart_bundle as fi_rb

    monkeypatch.setattr(
        fi_dip,
        "velocity_stamp",
        lambda path, *, wfn, wfn_path: ("v_DFT", "dft", np.zeros((4, 8), dtype=np.float64)),
    )
    seen_kw: list[dict] = []

    def _spy_read_dipole(path, rows, b0, b1, **kw):
        seen_kw.append(dict(kw))
        return np.zeros((3, len(rows), 4, 4), dtype=np.complex128)

    monkeypatch.setattr(fi_rb, "read_dipole_parent_window", _spy_read_dipole)
    sym = SimpleNamespace(kirr_fullids=np.array([0, 1]), nk_tot=4)
    BD._read_stored_velocity_sharded(
        "dipole.h5", wfn=SimpleNamespace(), wfn_path="WFN.h5",
        sym=sym, mesh=mesh2x2, band_range=(0, 4),
    )
    assert len(seen_kw) == 1
    assert seen_kw[0].get("require_square") is True


# ===========================================================================
# Task 4B: Downfolded coarse valence tightening, H-transform parity & eqp alignment
# ===========================================================================


def test_resolve_coarse_valence_window_downfolded_subgap_and_safety():
    """Downfolded tightening uses >= 0.5 eV verified global sub-gaps and never cuts entangled/multiplets."""
    from bse.bse_densify import (
        DOWNFOLD_LOWER_MANIFOLD_MIN_GAP_EV,
        _resolve_coarse_valence_window,
    )
    from common.units import RYD_TO_EV

    assert DOWNFOLD_LOWER_MANIFOLD_MIN_GAP_EV == 0.5

    # Spectrum:
    #   [0:8)   deep semicore around -35 eV  (20 eV gap above)
    #   [8:16)  deeper upper valence [-8, -6] eV  (2.0 eV global sub-gap above!)
    #   [16:24) connected top valence [-4.0, -1.5] eV (internal band spacing ~0.36 eV < 0.5 eV)
    #   [24:32) conduction [2.0, 6.0] eV
    e_sc = np.linspace(-36.0, -34.0, 8)
    e_v_lo = np.linspace(-8.0, -6.0, 8)
    e_v_hi = np.linspace(-4.0, -1.5, 8)
    e_c = np.linspace(2.0, 6.0, 8)
    e_row = np.concatenate([e_sc, e_v_lo, e_v_hi, e_c])
    e_ry = np.stack([e_row, e_row + 0.05, e_row - 0.05], axis=0) / RYD_TO_EV
    occs = np.zeros_like(e_ry)
    occs[:, :24] = 2.0
    wfn_gapped = SimpleNamespace(nelec=24, energies=e_ry, occs=occs)

    # 1. Native bundle (is_downfolded=False): stops at deep semicore split (nval 24 -> 16).
    logs_nat: list[str] = []
    out_nat = _resolve_coarse_valence_window(
        {"nval": 24, "ncond": 8},
        wfn=wfn_gapped, n_val=6, qp_rotations_file=None,
        is_downfolded=False, log_fn=logs_nat.append,
    )
    assert out_nat["nval"] == 16
    assert any("semicore gap" in ln for ln in logs_nat)

    # 2. Downfolded bundle (is_downfolded=True): strips deep semicore AND tightens above 1.3 eV sub-gap (24 -> 16 -> 8).
    logs_df: list[str] = []
    out_df = _resolve_coarse_valence_window(
        {"nval": 24, "ncond": 8},
        wfn=wfn_gapped, n_val=6, qp_rotations_file=None,
        is_downfolded=True, log_fn=logs_df.append,
    )
    assert out_df["nval"] == 8
    assert any("tightening coarse valence fit window" in ln and "nval 16 -> 8" in ln for ln in logs_df)

    # 3. qp_rotations_file or explicit htransform_a_band skips BOTH Tier 1 and Tier 2 (Audit M3).
    out_qp = _resolve_coarse_valence_window(
        {"nval": 24, "ncond": 8},
        wfn=wfn_gapped, n_val=6, qp_rotations_file="qp_rot.h5",
        is_downfolded=True, log_fn=lambda *_: None,
    )
    assert out_qp["nval"] == 24
    for is_df in (False, True):
        out_ab = _resolve_coarse_valence_window(
            {"nval": 24, "ncond": 8},
            wfn=wfn_gapped, n_val=6, qp_rotations_file=None,
            is_downfolded=is_df, htransform_a_band=10, log_fn=lambda *_: None,
        )
        assert out_ab["nval"] == 24

    # 4. Entangled / multiplet-crossing upper valence (no >= 0.5 eV sub-gap): refuses unsafe cut!
    e_ent_v = np.linspace(-6.0, 0.0, 16)
    e_ent = np.stack([
        np.concatenate([e_sc, e_ent_v, e_c]),
        np.concatenate([e_sc, e_ent_v + 0.45, e_c]),
    ], axis=0) / RYD_TO_EV
    wfn_ent = SimpleNamespace(nelec=24, energies=e_ent, occs=occs[:2])
    logs_ent: list[str] = []
    out_ent = _resolve_coarse_valence_window(
        {"nval": 24, "ncond": 8},
        wfn=wfn_ent, n_val=4, qp_rotations_file=None,
        is_downfolded=True, log_fn=logs_ent.append,
    )
    assert out_ent["nval"] == 16
    assert any("retaining nval=16" in ln for ln in logs_ent)


def test_downfolded_valence_tightening_htransform_parity_and_eqp_alignment(tmp_path):
    """Tightening across a >= 0.5 eV global sub-gap keeps < 0.1 meV H-transform parity and exact eqp indexing."""
    from bandstructure.fh_interp import f_transform_eigs, newton_inv, qp_window_energies
    from bse.bse_densify import _resolve_coarse_valence_window
    from common.units import RYD_TO_EV
    from common.ws_images import pair_ws_code_fourier, pair_ws_code_table, pair_ws_images

    # 2D crystal: 6 deeper valence + 6 upper valence (global sub-gap ~ 1.0 eV) + 4 conduction = 16 bands.
    A = np.array([[12.0, 0.0, 0.0], [-6.0, 12.0 * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 20.0]])
    rng = np.random.default_rng(2507)
    sites = rng.random((16, 3))
    sites[:, 2] = 0.5 + 0.05 * (sites[:, 2] - 0.5)
    R_lat = np.array([[rx, ry, 0] for rx in range(-2, 3) for ry in range(-2, 3)], dtype=np.float64)
    d = sites[:, None, None, :] + R_lat[None, :, None, :] - sites[None, None, :, :]
    dist = np.linalg.norm(d @ A, axis=-1)
    is_lo = np.arange(16) < 6
    is_c = np.arange(16) >= 12
    same_blk = (
        (is_lo[:, None] & is_lo[None, :])
        | ((~is_lo & ~is_c)[:, None] & (~is_lo & ~is_c)[None, :])
        | (is_c[:, None] & is_c[None, :])
    )[:, None, :]
    t_hop = np.where(
        same_blk,
        -0.018 * np.exp(-((dist / 3.5) ** 2)) * (dist < 16.0),
        -0.006 * np.exp(-((dist / 3.0) ** 2)) * (dist < 14.0),
    )
    onsite = np.where(is_lo, -2.0 / RYD_TO_EV, np.where(is_c, 2.5 / RYD_TO_EV, 0.0))

    def _H(k_frac):
        ph = np.exp(-2j * np.pi * (np.atleast_2d(k_frac) @ R_lat.T))
        Hk = np.einsum("qr,irj->qij", ph, t_hop) + np.diag(onsite)[None]
        return 0.5 * (Hk + np.conj(np.swapaxes(Hk, -1, -2)))

    kgrid = (3, 3, 1)
    k_co = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), -1
    ).reshape(-1, 3)
    E_co, C_co = np.linalg.eigh(_H(k_co))
    occs = np.zeros_like(E_co)
    occs[:, :12] = 2.0

    # Verify _resolve_coarse_valence_window tightens nval 12 -> 6 on downfolded bundle.
    wfn_stub = SimpleNamespace(nelec=12, energies=E_co, occs=occs)
    tight = _resolve_coarse_valence_window(
        {"nval": 12, "ncond": 4},
        wfn=wfn_stub, n_val=4, qp_rotations_file=None, is_downfolded=True,
    )
    assert tight["nval"] == 6
    b_split = 12 - tight["nval"]
    assert b_split == 6

    # Verify exact off-grid H-transform parity (< 0.1 meV) between full [0, 16) and tightened [6, 16).
    images = pair_ws_images(kgrid, A, sites, 2)
    table = pair_ws_code_table(images)
    q_off = rng.random((12, 3)) - 0.5
    q_off[:, 2] = 0.0

    bse_abs_lo, bse_abs_hi = 8, 14  # 4v x 2c
    interp = {}
    for label, b0 in (("full", 0), ("tight", b_split)):
        E_w, C_w = E_co[:, b0:16], C_co[:, :, b0:16]
        f_eps, a_f, n_f, shift = f_transform_eigs(E_w.T)
        X_k = np.einsum("kin,kn,kjn->kij", C_w, np.asarray(f_eps).T, C_w.conj())
        X_R = np.fft.ifftn(
            X_k.reshape(kgrid + X_k.shape[1:]), axes=(0, 1, 2)
        ).reshape((-1,) + X_k.shape[1:])
        Hq = np.asarray(pair_ws_code_fourier(X_R, table, q_off))
        Hq = 0.5 * (Hq + np.conj(np.swapaxes(Hq, -1, -2)))
        ev = np.linalg.eigvalsh(Hq)[:, : (16 - b0)]
        nval_in = 12 - b0
        b_min, b_max = nval_in - 4, nval_in + 2
        assert b0 + b_min == bse_abs_lo and b0 + b_max == bse_abs_hi
        E_got, inv_res = newton_inv(a_f, n_f, shift, ev[:, b_min:b_max])
        assert float(inv_res) < 1e-12
        interp[label] = np.asarray(E_got)

    diff_mev = RYD_TO_EV * 1e3 * float(np.max(np.abs(interp["tight"] - interp["full"])))
    assert diff_mev < 0.1, f"tightened H-transform drift {diff_mev:.4f} meV >= 0.1 meV"

    # Verify eqp_co_corrections (qp_window_energies) indexes exact absolute bands on tightened window!
    eqp_path = tmp_path / "eqp1.dat"
    nk_co = k_co.shape[0]
    qp_shifts_ev = np.linspace(-0.8, 1.2, 16)
    lines = []
    for k in range(nk_co):
        kx, ky, kz = k_co[k]
        lines.append(f"{kx:13.9f}{ky:13.9f}{kz:13.9f}{16:8d}")
        for b in range(16):
            e_dft_ev = float(E_co[k, b] * RYD_TO_EV)
            e_qp_ev = e_dft_ev + float(qp_shifts_ev[b])
            lines.append(f"{1:8d}{b + 1:8d}{e_dft_ev:15.9f}{e_qp_ev:15.9f}")
    eqp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sym_stub = SimpleNamespace(
        nk_tot=nk_co,
        nk_red=nk_co,
        unfolded_kpts=k_co,
        kirr_fullids=np.arange(nk_co, dtype=np.int64),
        irr_idx_k=np.arange(nk_co, dtype=np.int64),
        kgrid=kgrid,
    )
    enk_qp_full = np.asarray(
        qp_window_energies(str(eqp_path), sym_stub, (0, 16), E_co.T, nelec=12)
    )
    enk_qp_tight = np.asarray(
        qp_window_energies(str(eqp_path), sym_stub, (b_split, 16), E_co[:, b_split:].T, nelec=12)
    )
    # BSE window [b_min, b_max) inside tightened [6, 16) matches absolute [8, 14) bit-for-bit!
    nval_tight = tight["nval"]
    np.testing.assert_allclose(
        enk_qp_tight[(nval_tight - 4) : (nval_tight + 2)],
        enk_qp_full[bse_abs_lo:bse_abs_hi],
        atol=1e-13,
        rtol=1e-13,
    )
