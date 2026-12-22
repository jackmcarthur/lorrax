"""Wave 47-D unit tests: async SlabIO lifetime, deferred value snapshotting,
direct-POSIX P>=256 Lustre gating, PHDF5 stripe_count=0, rocm_env NVMe toggle,
RankLocalScratchFile orphan unlink, and rocprof_analyze / frontier_profile_suite fixes.
"""
from __future__ import annotations

import errno
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
LXKIT_SRC = REPO_ROOT / "services" / "lxkit" / "src"
for _p in (str(SRC_DIR), str(LXKIT_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_tool(name: str):
    path = REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_w47_tool_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeMesh:
    def __init__(self, px: int, py: int, *, platform: str = "cpu"):
        devs = [SimpleNamespace(id=i, platform=platform) for i in range(px * py)]
        self.shape = {"x": int(px), "y": int(py)}
        self.axis_names = ("x", "y")
        self.size = int(px * py)
        self.devices = np.empty((px, py), dtype=object)
        self.local_devices = devs[:1]
        self._key = (int(px), int(py), str(platform))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other) -> bool:
        return isinstance(other, _FakeMesh) and self._key == other._key


# ---------------------------------------------------------------------------
# 1. [P0] rocprof_analyze.py: .kd canonicalization, bounded depth-2 discovery,
#    and multi-source merge_intervals grouping
# ---------------------------------------------------------------------------


def _write_synth_rocpd_db(
    db_path: Path,
    *,
    kernel_name: str,
    dispatches: list[tuple[int, int, int, int]],
    pmc_defs: list[tuple[int, str]],
    pmc_events: list[tuple[int, int, float]],
    dmas: list[tuple[int, int]] = (),
    regions: list[tuple[str, int, int]] = (),
    vgpr: int = 96,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE rocpd_info_kernel (
                id INTEGER PRIMARY KEY, name TEXT,
                vgpr_count INTEGER, accum_vgpr_count INTEGER
            );
            CREATE TABLE rocpd_kernel_dispatch (
                id INTEGER PRIMARY KEY, event_id INTEGER, kernel_id INTEGER,
                start INTEGER, end INTEGER
            );
            CREATE TABLE rocpd_memory_copy (
                id INTEGER PRIMARY KEY, start INTEGER, end INTEGER
            );
            CREATE TABLE regions (
                id INTEGER PRIMARY KEY, name TEXT, start INTEGER, end INTEGER, extdata TEXT
            );
            CREATE TABLE rocpd_info_pmc (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE rocpd_pmc_event (
                event_id INTEGER, pmc_id INTEGER, value REAL
            );
            """
        )
        conn.execute(
            "INSERT INTO rocpd_info_kernel VALUES (1, ?, ?, 64)",
            (kernel_name, int(vgpr)),
        )
        conn.executemany(
            "INSERT INTO rocpd_kernel_dispatch VALUES (?, ?, 1, ?, ?)",
            dispatches,
        )
        for idx, (s, e) in enumerate(dmas, 1):
            conn.execute("INSERT INTO rocpd_memory_copy VALUES (?, ?, ?)", (idx, s, e))
        for idx, (rname, s, e) in enumerate(regions, 1):
            conn.execute(
                "INSERT INTO regions VALUES (?, 'roctxProcessRangeA', ?, ?, ?)",
                (idx, s, e, json.dumps({"message": rname})),
            )
        conn.executemany("INSERT INTO rocpd_info_pmc VALUES (?, ?)", pmc_defs)
        conn.executemany("INSERT INTO rocpd_pmc_event VALUES (?, ?, ?)", pmc_events)
        conn.commit()
    finally:
        conn.close()


def test_w47_rocprof_analyze_kd_canon_and_db_csv_dedup(tmp_path):
    """P0 regression: SQLite ``foo.kd`` + CSV ``foo`` must merge cleanly with 0 phantom calls=0 rows."""
    an = _load_tool("rocprof_analyze")

    assert an._canon_kernel_name("active_gemm_mfma.kd") == "active_gemm_mfma"
    assert an._canon_kernel_name("  active_gemm_mfma.kd  ") == "active_gemm_mfma"
    assert an._canon_kernel_name("active_gemm_mfma") == "active_gemm_mfma"
    assert an._canon_kernel_name("a.kd_helper") == "a.kd_helper"
    assert an._canon_kernel_name("") == ""

    db_path = tmp_path / "job6216429_results.db"
    _write_synth_rocpd_db(
        db_path,
        kernel_name="active_gemm_mfma.kd",
        dispatches=[(1, 5001, 0, 1000), (2, 5002, 2000, 3000)],
        pmc_defs=[(1, "SQ_INSTS_VALU_MFMA_MOPS_F64")],
        pmc_events=[(5001, 1, 50000.0)],
        vgpr=112,
    )

    csv_path = tmp_path / "job6216429_counter_collection.csv"
    csv_path.write_text(
        "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp,"
        "SQ_INSTS_VALU_MFMA_MOPS_F64,SQ_INSTS_VALU_ADD_F64\n"
        "active_gemm_mfma,1,0,1000,50000,10000\n",
        encoding="utf-8",
    )

    rep = an.analyze_inputs(db_paths=(db_path,), csv_paths=(csv_path,))
    assert len(rep["kernels"]) == 1, f"Duplicate/phantom kernel rows emitted: {rep['kernels']}"
    assert all(k["calls"] > 0 for k in rep["kernels"]), "Phantom calls=0 kernel row detected"

    k = rep["kernels"][0]
    assert k["name"] == "active_gemm_mfma"
    assert k["calls"] == 2
    assert k["total_dur_ns"] == 2000
    assert k["mfma_fp64_tflops"] == pytest.approx(25.6)  # deduplicated (not 51.2)
    assert k["valu_fp64_tflops"] == pytest.approx(0.64)  # novel CSV counter merged onto same kernel
    assert k["resources"]["vgpr"] == 112


def test_w47_rocprof_analyze_bounded_hostname_discovery_and_multi_source_intervals(tmp_path):
    """Depth<=2 ``<hostname>/`` + ``pass_*/<hostname>/`` discovery and per-source interval unions."""
    an = _load_tool("rocprof_analyze")

    root = tmp_path / "rocprof_out"
    db_host = root / "frontier0001" / "101_results.db"
    db_p1 = root / "pass_1" / "frontier0001" / "201_results.db"
    db_p2 = root / "pass_2" / "frontier0002" / "202_results.db"
    csv_p1 = root / "pass_1" / "frontier0001" / "201_counter_collection.csv"
    # Out-of-bounds deeper / non-pass nested files must NEVER be traversed.
    db_too_deep = root / "pass_1" / "frontier0001" / "nested" / "bad_results.db"
    db_wrong_nested = root / "other_dir" / "sub" / "bad_results.db"

    _write_synth_rocpd_db(
        db_host,
        kernel_name="host_k.kd",
        dispatches=[(1, 10, 0, 500)],
        pmc_defs=[(1, "FETCH_SIZE")],
        pmc_events=[(10, 1, 250.0)],
    )
    _write_synth_rocpd_db(
        db_p1,
        kernel_name="mp_k.kd",
        dispatches=[(1, 20, 0, 800)],
        pmc_defs=[(1, "SQ_INSTS_VALU_MFMA_MOPS_F64")],
        pmc_events=[(20, 1, 40000.0)],
        dmas=[(800, 900)],
        regions=[("stage_x", 0, 1000)],
    )
    _write_synth_rocpd_db(
        db_p2,
        kernel_name="mp_k.kd",
        dispatches=[(1, 30, 0, 800)],
        pmc_defs=[(1, "FETCH_SIZE"), (2, "WRITE_SIZE")],
        pmc_events=[(30, 1, 400.0), (30, 2, 400.0)],
        dmas=[(800, 900)],
        regions=[("stage_x", 0, 1000)],
    )
    csv_p1.write_text(
        "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp,SQ_INSTS_VALU_ADD_F64\n"
        "mp_k,1,0,800,8000\n",
        encoding="utf-8",
    )
    _write_synth_rocpd_db(
        db_too_deep, kernel_name="ignored_deep.kd", dispatches=[(1, 99, 0, 100)], pmc_defs=[], pmc_events=[],
    )
    _write_synth_rocpd_db(
        db_wrong_nested, kernel_name="ignored_other.kd", dispatches=[(1, 98, 0, 100)], pmc_defs=[], pmc_events=[],
    )

    found_dbs = an._discover_bounded(root, "db")
    assert found_dbs == sorted([db_host, db_p1, db_p2])
    assert an._discover_bounded(root, "csv") == [csv_p1]

    # Multi-source interval grouping with identical relative timestamps [0, 1000] across passes:
    # pass 1 + pass 2 must NOT collapse into a single [0, 800] interval or cross-contaminate ROCTX.
    rep_mp = an.analyze_inputs(db_paths=(db_p1, db_p2), csv_paths=(csv_p1,))
    tl = rep_mp["timeline"]
    assert tl["wall_ns"] == 2000
    assert tl["gpu_busy_ns"] == 1600
    assert tl["gpu_busy_pct"] == pytest.approx(80.0)
    assert tl["dma_ns"] == 200
    assert tl["dma_pct"] == pytest.approx(10.0)
    assert tl["gpu_or_dma_busy_pct"] == pytest.approx(90.0)

    assert len(rep_mp["roctx_stages"]) == 1
    st = rep_mp["roctx_stages"][0]
    assert st["stage"] == "stage_x"
    assert st["count"] == 2
    assert st["wall_ms"] == pytest.approx(0.002)
    assert st["gpu_busy_ms"] == pytest.approx(0.0016)
    assert st["gpu_busy_pct"] == pytest.approx(80.0)
    assert st["dma_pct"] == pytest.approx(10.0)
    assert st["top_kernels"][0]["name"] == "mp_k"
    assert st["top_kernels"][0]["dur_ms"] == pytest.approx(0.0016)

    assert len(rep_mp["kernels"]) == 1
    assert rep_mp["kernels"][0]["name"] == "mp_k"
    assert rep_mp["kernels"][0]["calls"] == 2
    assert rep_mp["kernels"][0]["valu_fp64_tflops"] is not None

    # Full bounded directory ingestion finds host + pass_1 + pass_2 and skips deeper/other files.
    rep_dir = an.analyze_inputs(db_paths=(root,), csv_paths=(root,))
    names = {k["name"] for k in rep_dir["kernels"]}
    assert names == {"host_k", "mp_k"}


# ---------------------------------------------------------------------------
# 2. [P0] gw_output._stream_write_w0_slab syncs async SlabIO before caller delete
# ---------------------------------------------------------------------------


def test_w47_stream_write_w0_slab_syncs_before_caller_delete():
    """P0 regression: whole-tensor fast branch in _stream_write_w0_slab must call io.sync_writes()."""
    from gw.gw_output import _stream_write_w0_slab

    mesh = _FakeMesh(2, 2)  # P=4 -> carrier multiple of 4
    events: list[str] = []

    class _MockDeviceArray:
        def __init__(self, shape, dtype):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = np.dtype(dtype)
            self._deleted = False

        def is_deleted(self) -> bool:
            return self._deleted

        def delete(self) -> None:
            events.append("delete")
            self._deleted = True

    class _MockSlabIO:
        def create_dataset(self, name, *, shape, dtype, attrs=None):
            events.append(f"create:{name}")

        def write_slab(self, name, arr, **kwargs):
            assert not arr.is_deleted()
            events.append(f"write_slab:{name}")

        def sync_writes(self):
            assert not W_full.is_deleted(), "W_full was deleted before sync_writes() drained!"
            events.append("sync_writes")

    W_full = _MockDeviceArray((2, 8, 8), np.complex128)
    io = _MockSlabIO()

    out_shape = _stream_write_w0_slab(
        "/tmp/unused.h5",
        W_full,
        n_rmu_logical=6,
        mesh=mesh,
        mu_basis=None,
        qirr=None,
        name="W0_qmunu",
        slab_io=io,
    )
    # Caller deletes immediately after _stream_write_w0_slab returns (persist_w0_and_head:1905).
    W_full.delete()

    assert out_shape == (2, 6, 6)
    assert events == ["create:W0_qmunu", "write_slab:W0_qmunu", "sync_writes", "delete"]


# ---------------------------------------------------------------------------
# 3. [P1] Deferred SlabIO attr/dataset-attr snapshotting survives caller mutation
# ---------------------------------------------------------------------------


def test_w47_deferred_slab_io_attrs_snapshot_survives_mutation(tmp_path):
    """SlabIO.write_attr (contig suspended), stamp_dataset_attrs, and create_dataset(attrs=...) snapshot."""
    from file_io._slab_io_contig import create_early_alloc_dataset_on_h5
    from file_io._slab_io_ffi import (
        _FfiBackend,
        _host_attr_value,
        _publish_metadata,
        _snapshot_deferred_attrs,
        _snapshot_deferred_value,
    )
    from file_io._slab_io_serial import _SerialBackend
    from file_io.io_timing import DISABLED as _TIMING_DISABLED
    from file_io.slab_io import SlabIO, _BackendStateSnapshot

    # (a) Direct helper snapshotting for ndarray, list, tuple, bytearray
    a0 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    lst = [a0]
    ba = bytearray(b"abc")
    snap_a = _snapshot_deferred_value(a0)
    snap_l = _snapshot_deferred_value(lst)
    snap_b = _snapshot_deferred_value(ba)
    snap_d = _snapshot_deferred_attrs({"arr": a0, "nested": (a0,), "s": "keep"})
    a0[:] = -999.0
    lst.append(np.array([42.0]))
    ba[:] = b"zzz"
    np.testing.assert_array_equal(snap_a, [1.0, 2.0, 3.0])
    assert len(snap_l) == 1
    np.testing.assert_array_equal(snap_l[0], [1.0, 2.0, 3.0])
    assert snap_b == b"abc"
    np.testing.assert_array_equal(snap_d["arr"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(snap_d["nested"][0], [1.0, 2.0, 3.0])
    assert snap_d["s"] == "keep"

    # (b) SlabIO with _backend_open == False (contig-suspended mode): write_attr & stamp_dataset_attrs
    io = object.__new__(SlabIO)
    io.path = str(tmp_path / "suspended.h5")
    io.mode = "a"
    io._group = ""
    io._stack = "h5py"
    io._backend_open = False
    io._backend = None
    io._timing = _TIMING_DISABLED
    io._backend_snapshot = _BackendStateSnapshot()

    whead = np.array([1.5 + 0.5j, -2.0 + 0.25j], dtype=np.complex128)
    omega = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    io.write_attr("whead", whead)
    io.stamp_dataset_attrs("whead", {"omega_grid": omega, "tag": "ok"})

    # Mutate caller arrays in place BEFORE close/publish!
    whead[:] = 0.0
    omega[:] = -777.0

    with h5py.File(io.path, "w"):
        pass
    attrs, ds_attrs, slabs = io._backend_snapshot.take_deferred()
    _publish_metadata(io.path, attrs, ds_attrs, slabs)
    with h5py.File(io.path, "r") as f:
        np.testing.assert_allclose(f["whead"][:], [1.5 + 0.5j, -2.0 + 0.25j])
        np.testing.assert_allclose(f["whead"].attrs["omega_grid"], [0.0, 0.5, 1.0])
        assert f["whead"].attrs["tag"] == "ok"

    # (c) _FfiBackend.create_dataset(attrs=...) & _SerialBackend.create_dataset / stamp_dataset_attrs
    ffi_be = object.__new__(_FfiBackend)
    ffi_be.path = str(tmp_path / "ffi_attrs.h5")
    ffi_be.mode = "a"
    ffi_be.fh = 1
    ffi_be._geom_init()
    ffi_be._ds_ids = {}
    ffi_be._deferred_attrs = []
    ffi_be._deferred_ds_attrs = []
    ffi_be._drain_pending = lambda: 0
    ffi_be._loader = SimpleNamespace(phdf5_ensure_dataset=lambda *a, **k: 7)

    ffi_grid = np.array([10.0, 20.0], dtype=np.float64)
    ffi_be.create_dataset("ds", shape=(2,), dtype=np.float64, attrs={"grid": ffi_grid})
    ffi_grid[:] = -1.0
    np.testing.assert_array_equal(ffi_be._deferred_ds_attrs[0][1]["grid"], [10.0, 20.0])

    ser_path = str(tmp_path / "serial_attrs.h5")
    ser_be = object.__new__(_SerialBackend)
    ser_be.path = ser_path
    ser_be.mode = "w"
    ser_be._h5 = h5py.File(ser_path, "w")
    ser_be._geom_init()
    ser_be._deferred_attrs = []
    ser_be._deferred_ds_attrs = []
    ser_be._closed = False
    ser_be._owner_token = None
    try:
        s_grid1 = np.array([3.0, 4.0], dtype=np.float64)
        s_grid2 = np.array([5.0, 6.0], dtype=np.float64)
        ser_be.create_dataset("ds", shape=(2,), dtype=np.float64, attrs={"g1": s_grid1})
        ser_be.stamp_dataset_attrs("ds", {"g2": s_grid2})
        s_grid1[:] = -1.0
        s_grid2[:] = -2.0
    finally:
        ser_be.close()

    with h5py.File(ser_path, "r") as f:
        np.testing.assert_array_equal(f["ds"].attrs["g1"], [3.0, 4.0])
        np.testing.assert_array_equal(f["ds"].attrs["g2"], [5.0, 6.0])

    # (d) create_early_alloc_dataset_on_h5 routes attrs through _host_attr_value
    early_path = str(tmp_path / "early_attrs.h5")
    with h5py.File(early_path, "w") as f:
        off = create_early_alloc_dataset_on_h5(
            f, "arr", shape=(4,), dtype=np.float64,
            attrs={"s": "hello", "t": (1, 2, 3), "a": np.array([7.0, 8.0])},
        )
        assert off >= 0
        assert f["arr"].attrs["s"] == "hello"
        np.testing.assert_array_equal(f["arr"].attrs["t"], [1, 2, 3])
        np.testing.assert_array_equal(f["arr"].attrs["a"], [7.0, 8.0])
    assert _host_attr_value("text") == "text"
    np.testing.assert_array_equal(_host_attr_value((1, 2)), [1, 2])


# ---------------------------------------------------------------------------
# 4. [P1] direct_posix_contig_write_allowed() gating across SlabIO & callers
# ---------------------------------------------------------------------------


def test_w47_direct_posix_contig_write_gating_and_spmd_agreement(tmp_path, monkeypatch):
    """P >= 256 Lustre gating: SPMD agreement, SlabIO fallback, _screening_io, DirectW0SlabWriter, qp_wfn."""
    from common import collectives as coll
    from file_io import _rank_local_scratch as rls
    from file_io import _slab_io_contig as contig
    from file_io import qp_wfn
    from file_io.slab_io import SlabIO
    from gw import _screening_io as sio
    from gw.gw_output import DirectW0SlabWriter

    # (a) SPMD cross-rank agreement: if ANY rank sees shared FS at P>=256, ALL ranks return False.
    mesh_256 = _FakeMesh(16, 16)
    monkeypatch.setattr(rls, "_world_size", lambda: 256)
    monkeypatch.setattr(rls, "fstype_of_path", lambda _p, mounts=None: "xfs")  # local rank thinks NVMe
    monkeypatch.setattr(coll, "process_count", lambda: 256)
    monkeypatch.setattr(coll, "mesh_is_emulated", lambda _m: False)
    monkeypatch.setattr(
        coll,
        "all_gather_processes",
        lambda arr: np.asarray([[1], [0]], dtype=np.int32),  # peer rank disagrees (False)
    )
    assert contig.direct_posix_contig_write_allowed(str(tmp_path / "f.h5"), mesh=mesh_256, agree=True) is False
    monkeypatch.setattr(
        coll,
        "all_gather_processes",
        lambda arr: np.asarray([[1], [1]], dtype=np.int32),  # all ranks agree (True)
    )
    assert contig.direct_posix_contig_write_allowed(str(tmp_path / "f.h5"), mesh=mesh_256, agree=True) is True

    # Reset world/process_count mocks for downstream fallback checks.
    monkeypatch.setattr(rls, "_world_size", lambda: 1)
    monkeypatch.setattr(coll, "process_count", lambda: 1)
    monkeypatch.setattr(coll, "mesh_is_emulated", lambda _m: True)
    monkeypatch.setattr(contig, "direct_posix_contig_write_allowed", lambda *a, **k: False)

    # (b) SlabIO.open_contig_local(mode="a") returns None when direct POSIX writes are disallowed.
    assert SlabIO.open_contig_local(
        str(tmp_path / "x.h5"), {"a": ((2,), np.float64)}, mode="a", mesh=_FakeMesh(2, 2),
    ) is None

    # (c) SlabIO._prepare_contig_write_qualified returns False BEFORE suspending PHDF5.
    fake_io = object.__new__(SlabIO)
    fake_io.path = str(tmp_path / "prep.h5")
    fake_io.mode = "a"
    fake_io.mesh = _FakeMesh(2, 2)
    fake_io._closed = False
    fake_io._has_phdf5_prefetch = False
    fake_io._early_alloc_specs = {"W0": ((2, 4, 4), np.complex128)}
    fake_io._created_specs = {}
    fake_io._contig_prefetchers = set()
    fake_io._contig_writer = None
    fake_io._suspend_backend_for_contig = lambda **kw: (_ for _ in ()).throw(
        AssertionError("must not suspend PHDF5 when direct_posix_contig_write_allowed() is False")
    )
    assert fake_io._prepare_contig_write_qualified(("W0",)) is False

    # (d) SlabIO.open_contig_writer itself falls back to collective SlabIO (zero contig prealloc).
    created_calls: list[tuple] = []
    init_kwargs: list[dict] = []

    class _FakeFallbackSlabIO(SlabIO):
        def __init__(self, path, *, mode, mesh=None, expected_bytes=None, group="",
                     skip_commit_check=False, commit_on_close=True):
            init_kwargs.append({
                "path": path,
                "mode": mode,
                "expected_bytes": expected_bytes,
                "skip_commit_check": skip_commit_check,
                "commit_on_close": commit_on_close,
            })

        def create_dataset(self, name, *, shape, dtype, attrs=None, early_alloc=False):
            created_calls.append((name, shape, dtype, attrs, early_alloc))

    monkeypatch.setattr(
        "file_io.slab_io._create_contig_early_alloc",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("POSIX prealloc must be skipped!")),
    )
    fb = _FakeFallbackSlabIO.open_contig_writer(
        str(tmp_path / "sub" / "fb.h5"),
        {"W0": ((2, 4, 4), np.complex128)},
        mesh=_FakeMesh(2, 2),
        mode="w",
        expected_bytes=4096,
        attrs_by_name={"W0": {"k": np.array([1.0])}},
        commit_on_close=False,
        require_committed=False,
    )
    assert isinstance(fb, _FakeFallbackSlabIO)
    assert init_kwargs[0]["commit_on_close"] is False
    assert init_kwargs[0]["skip_commit_check"] is True
    assert init_kwargs[0]["expected_bytes"] == 4096
    assert created_calls[0][0] == "W0" and created_calls[0][4] is False

    # (e) gw._screening_io._resolve_direct_w0_spec disables use_posix_pwrite when disallowed.
    w0_file = tmp_path / "interactions.h5"
    w0_file.write_bytes(b"")
    mesh2 = _FakeMesh(2, 2)
    monkeypatch.setattr("file_io.commit_state.agreed_path_exists", lambda _p, mesh=None: True)
    monkeypatch.setattr("gw.gw_output.restart_tensor_writes_enabled", lambda _c, _p: True)
    monkeypatch.setattr(
        "gw.restart_q_storage.resolve_restart_q_storage_for_run",
        lambda *a, **k: SimpleNamespace(store_wedge=False),
    )
    spec = sio._resolve_direct_w0_spec(
        str(w0_file),
        chi0_shape=(2, 8, 8),
        use_ibz_w=False,
        tables=None,
        config=SimpleNamespace(),
        sym=None,
        centroid_indices=None,
        meta=SimpleNamespace(n_rmu=8, mu_basis=None),
        mesh_xy=mesh2,
        disk_v=None,
        host_plan=None,
        _force_posix_io=True,
    )
    assert spec is not None
    assert spec.use_posix_pwrite is False

    # (f) DirectW0SlabWriter.__enter__ uses SlabIO (NOT open_contig_writer) when disallowed.
    opened_paths: list[str] = []

    class _MockPHDF5SlabIO:
        def __init__(self, path, *, mode, mesh=None, **kw):
            opened_paths.append(f"SlabIO:{mode}")

        def create_dataset(self, name, *, shape, dtype, attrs=None, **kw):
            assert kw.get("early_alloc", False) is False
            opened_paths.append(f"create:{name}")

        def prepare_contig_write(self, *a, **k):
            raise AssertionError("prepare_contig_write must not run when POSIX is disallowed")

        def close(self):
            opened_paths.append("close")

        def __exit__(self, *a):
            opened_paths.append("exit")

    _MockPHDF5SlabIO.direct_posix_contig_write_allowed = staticmethod(lambda *a, **k: False)
    _MockPHDF5SlabIO.open_contig_writer = classmethod(
        lambda cls, *a, **k: (_ for _ in ()).throw(AssertionError("open_contig_writer must not run"))
    )
    monkeypatch.setattr("file_io.slab_io.SlabIO", _MockPHDF5SlabIO)
    with DirectW0SlabWriter(
        str(w0_file), src_shape=(2, 8, 8), n_rmu_logical=8, mesh=mesh2, use_posix_pwrite=True,
    ) as dw:
        assert dw.d2h_done_on_submit is False
    assert opened_paths == ["SlabIO:a", "create:W0_qmunu", "close"]

    # (g) Verify tangential_store.py gates POSIX and qp_wfn.py executes live end-to-end
    # when direct_posix_contig_write_allowed is False (no shape-mismatch crash!).
    ts_src = (REPO_ROOT / "src" / "file_io" / "tangential_store.py").read_text(encoding="utf-8")
    assert ts_src.count("direct_posix_contig_write_allowed") >= 1
    assert hasattr(qp_wfn, "_copy_inactive_band_strips")

    # Restore real SlabIO for live qp_wfn PHDF5-fallback execution tests.
    monkeypatch.undo()
    monkeypatch.setattr(contig, "direct_posix_contig_write_allowed", lambda *a, **k: False)
    monkeypatch.setattr(SlabIO, "direct_posix_contig_write_allowed", staticmethod(lambda *a, **k: False))

    import h5py
    import jax
    mesh_emul = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    nbands, nspinor, nk, ngk0, ngk1 = 8, 1, 2, 8, 8
    ngktot = ngk0 + ngk1
    rng = np.random.default_rng(47)
    coeffs = rng.standard_normal((nbands, nspinor, ngktot, 2))
    src_wfn = tmp_path / "src_wfn.h5"
    dst_wfn = tmp_path / "dst_wfn.h5"
    with h5py.File(src_wfn, "w") as f:
        f.create_dataset("wfns/coeffs", data=coeffs)
        f.attrs["lorrax_commit_state"] = np.int32(1)
    with h5py.File(dst_wfn, "w") as f:
        f.create_dataset("wfns/coeffs", shape=(nbands, nspinor, ngktot, 2), dtype=np.float64)
        f.attrs["lorrax_commit_state"] = np.int32(0)

    qp_wfn._copy_inactive_band_strips(
        str(src_wfn),
        str(dst_wfn),
        mesh=mesh_emul,
        band_ranges=((0, 2), (6, nbands)),
        nbands=nbands,
        nspinor=nspinor,
        ngktot=ngktot,
    )
    U_kmn = np.zeros((nk, 4, 4), dtype=np.complex128)
    for ik in range(nk):
        U_kmn[ik] = np.eye(4, dtype=np.complex128)
    qp_wfn._write_rotated_active_coefficients(
        str(src_wfn),
        str(dst_wfn),
        mesh=mesh_emul,
        U_kmn=U_kmn,
        gauge={},
        band_start=2,
        band_stop=6,
        nbands=nbands,
        nb_pad=4,
        nspinor=nspinor,
        ngk=np.array([ngk0, ngk1], dtype=np.int64),
        kpt_starts=np.array([0, ngk0], dtype=np.int64),
        panel_bytes=1 << 20,
    )
    with h5py.File(dst_wfn, "r") as f:
        got = f["wfns/coeffs"][:]
        assert int(f.attrs["lorrax_commit_state"]) == 0
    np.testing.assert_allclose(got, coeffs, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 5. [P0] frontier_profile_suite.py --dry-run creates missing parent directories
# ---------------------------------------------------------------------------


def test_w47_frontier_profile_suite_dry_run_creates_parent_dirs(tmp_path):
    """--dry-run must mkdir(parents=True, exist_ok=True) for --out-json and --out-md."""
    out_json = tmp_path / "missing_json_dir" / "nested" / "suite.json"
    out_md = tmp_path / "missing_md_dir" / "nested" / "suite.md"
    assert not out_json.parent.exists()
    assert not out_md.parent.exists()

    subprocess.check_call(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "frontier_profile_suite.py"),
            "--mode", "micro",
            "--dry-run",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ],
        stdout=subprocess.DEVNULL,
    )
    assert out_json.is_file()
    assert out_md.is_file()
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["meta"]["mode"] == "micro"
    assert len(doc["benchmarks"]) > 0
    assert "MI250X" in out_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. [P2] rocm_env.sh case-insensitive LORRAX_DISABLE_NVME, context.cc
#    stripe_count==0 guard, and RankLocalScratchFile orphan 0-byte unlink
# ---------------------------------------------------------------------------


def test_w47_rocm_env_case_insensitive_disable_nvme(tmp_path):
    """config/frontier/rocm_env.sh handles True/Yes/On/tRuE/1 case-insensitively."""
    sp = tmp_path / "sp"
    core_lib = sp / "_rocm_sdk_core" / "lib"
    core_lib.mkdir(parents=True)
    (core_lib / "libhsa-runtime64.so.1").write_bytes(b"ELF_HSA")
    (sp / "_rocm_sdk_core" / "__init__.py").write_text("", encoding="utf-8")

    bb_dir = tmp_path / "nvme_bb"
    bb_dir.mkdir()
    rocm_env = REPO_ROOT / "config" / "frontier" / "rocm_env.sh"
    test_user = f"w47nvme_{os.getpid()}"

    try:
        for val in ("True", "Yes", "On", "tRuE", "1"):
            out = subprocess.check_output(
                [
                    "bash", "-euo", "pipefail", "-c",
                    f'source "{rocm_env}" && printf "%s\\n" "$LORRAX_ROCR_SHIM"',
                ],
                env={
                    "PATH": f"{os.path.dirname(sys.executable)}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                    "PYTHONPATH": str(sp),
                    "BBPATH": str(bb_dir),
                    "LORRAX_DISABLE_NVME": val,
                    "USER": test_user,
                    "HOME": str(tmp_path / "home"),
                },
                text=True,
            ).strip()
            shim_link = out.split("=", 1)[0]
            assert not shim_link.startswith(str(bb_dir)), (
                f"LORRAX_DISABLE_NVME={val!r} failed to bypass NVMe BBPATH ({shim_link})"
            )

        # Positive control: LORRAX_DISABLE_NVME=0 uses BBPATH.
        out_on = subprocess.check_output(
            [
                "bash", "-euo", "pipefail", "-c",
                f'source "{rocm_env}" && printf "%s\\n" "$LORRAX_ROCR_SHIM"',
            ],
            env={
                "PATH": f"{os.path.dirname(sys.executable)}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "PYTHONPATH": str(sp),
                "BBPATH": str(bb_dir),
                "LORRAX_DISABLE_NVME": "0",
                "USER": test_user,
                "HOME": str(tmp_path / "home"),
            },
            text=True,
        ).strip()
        assert out_on.split("=", 1)[0].startswith(str(bb_dir))
    finally:
        shutil.rmtree(f"/tmp/lorrax-{test_user}", ignore_errors=True)


def test_w47_phdf5_context_cc_stripe_count_zero_omits_striping_hints():
    """LORRAX_PHDF5_STRIPE_COUNT=0 must omit striping_factor & striping_unit while keeping cb_nodes."""
    ctx_path = REPO_ROOT / "src" / "ffi" / "cpp" / "phdf5" / "context.cc"
    src = ctx_path.read_text(encoding="utf-8")
    assert "if (stripe_count > 0)" in src

    gpp = shutil.which("g++")
    if gpp is None:
        return

    start = src.index("static long stripe_policy_count")
    end = src.index("//  Staging buffers")
    snippet = src[start:end]
    harness = r'''
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

struct FakeInfo { std::map<std::string, std::string> kv; };
using MPI_Info = FakeInfo*;
static int MPI_Info_set(MPI_Info info, char* k, char* v) {
    info->kv[k] = v;
    return 0;
}
''' + "\n" + snippet + "\n" + r'''
int main() {
    // (1) LORRAX_PHDF5_STRIPE_COUNT=0 -> omit BOTH striping_factor and striping_unit; cb_nodes still > 0.
    setenv("LORRAX_PHDF5_STRIPE_COUNT", "0", 1);
    unsetenv("LORRAX_PHDF5_STRIPE_SIZE_FS");
    {
        FakeInfo info;
        populate_stripe_hints(16, 0, &info, 2);
        if (info.kv.count("striping_factor")) return 21;
        if (info.kv.count("striping_unit")) return 22;
        if (!info.kv.count("cb_nodes") || std::stol(info.kv["cb_nodes"]) <= 0) return 23;
    }
    // (2) LORRAX_PHDF5_STRIPE_COUNT=16 -> sets striping_factor="16" and striping_unit.
    setenv("LORRAX_PHDF5_STRIPE_COUNT", "16", 1);
    {
        FakeInfo info;
        populate_stripe_hints(16, 0, &info, 2);
        if (info.kv["striping_factor"] != "16") return 24;
        if (!info.kv.count("striping_unit")) return 25;
    }
    // (3) Unset -> policy sets both striping_factor and striping_unit.
    unsetenv("LORRAX_PHDF5_STRIPE_COUNT");
    {
        FakeInfo info;
        populate_stripe_hints(16, 0, &info, 2);
        if (!info.kv.count("striping_factor")) return 26;
        if (!info.kv.count("striping_unit")) return 27;
    }
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as td:
        cpp_f = os.path.join(td, "probe_stripe_zero.cc")
        bin_f = os.path.join(td, "probe_stripe_zero")
        Path(cpp_f).write_text(harness, encoding="utf-8")
        res_c = subprocess.run(
            [gpp, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", cpp_f, "-o", bin_f],
            capture_output=True, text=True, check=False,
        )
        assert res_c.returncode == 0, f"g++ compile failed:\n{res_c.stderr}"
        res_r = subprocess.run([bin_f], capture_output=True, text=True, check=False)
        assert res_r.returncode == 0, f"probe_stripe_zero failed rc={res_r.returncode}"


def test_w47_rank_local_scratch_unlinks_orphan_file_on_open_failure(tmp_path, monkeypatch):
    """If os.open fails right after _dispatch_prestripe creates a 0-byte file, ensure_open unlinks it."""
    from file_io import _rank_local_scratch as rls

    sc = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path),
        tag="w47_orphan",
        total_bytes=8192,
        max_stage_bytes=8192,
        direct=False,
    )
    target = sc.path
    assert not os.path.lexists(target)

    def _fake_prestripe(path, *, stripe_count, stripe_size):
        # Simulate lfs setstripe creating an empty 0-byte file before os.open.
        Path(path).write_bytes(b"")

    orig_open = os.open

    def _fail_open(path, flags, mode=0o777):
        if os.fspath(path) == target:
            raise PermissionError(errno.EACCES, "simulated open failure", target)
        return orig_open(path, flags, mode)

    monkeypatch.setattr(rls, "_dispatch_prestripe", _fake_prestripe)
    monkeypatch.setattr(os, "open", _fail_open)

    try:
        with pytest.raises(PermissionError, match="simulated open failure"):
            sc.ensure_open(record_err=False)
        assert not os.path.lexists(target), f"Orphaned 0-byte prestriped file leaked at {target}"
    finally:
        sc.close()


def test_w47_critic_edge_cases(tmp_path, monkeypatch):
    """Verify Critic W47-2 P1 edge cases: list[str] attr, cached POSIX check, [clone .kd], source_count."""
    import h5py
    import jax
    import jax.numpy as jnp
    from file_io import _slab_io_ffi
    from file_io.slab_io import SlabIO

    # 1. list[str] preserved for h5py attribute assignment (no '<U...' TypeError).
    val = _slab_io_ffi._host_attr_value(["alpha", "beta_long"])
    assert val == ["alpha", "beta_long"]
    p = tmp_path / "str_attr.h5"
    with h5py.File(p, "w") as f:
        ds = f.create_dataset("x", data=np.zeros(2))
        ds.attrs["labels"] = val
        assert list(ds.attrs["labels"]) == ["alpha", "beta_long"]

    # 2. SlabIO caches direct_posix_contig_write_allowed across repeated async_contig writes.
    calls = {"n": 0}

    def _deny(*a, **k):
        calls["n"] += 1
        return False

    monkeypatch.setattr(SlabIO, "direct_posix_contig_write_allowed", staticmethod(_deny))
    mesh_emul = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    with SlabIO(str(tmp_path / "cached.h5"), mode="w", mesh=mesh_emul) as io:
        io.create_dataset("d", shape=(4, 2), dtype=np.float64, early_alloc=False)
        for i in range(4):
            io.write_slab("d", jnp.ones((1, 2)), offset=(i, 0), async_contig=True)
        io.flush()
    assert calls["n"] == 1, f"expected 1 cached POSIX check, got {calls['n']}"

    # 3. rocprof_analyze canonicalizes '[clone .kd]' and exposes source_count + bounded multi-src span.
    ra = _load_tool("rocprof_analyze")
    assert ra._canon_kernel_name("void foo<int>(double*) [clone .kd]") == "void foo<int>(double*)"
    state = ra._new_state()
    state["dispatches"] = [
        {"name": "k", "start": 0, "end": 1000, "src_idx": 0},
        {"name": "k", "start": 0, "end": 1000, "src_idx": 1},
    ]
    rep = ra._finalize_analysis(state)
    assert rep["timeline"]["source_count"] == 2
    assert rep["timeline"]["wall_ns"] == 2000
    assert rep["timeline"]["gpu_busy_pct"] == pytest.approx(100.0)
