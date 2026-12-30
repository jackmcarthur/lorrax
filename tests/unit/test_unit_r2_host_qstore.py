"""Regression tests for R2-B5b host spill & QStore P0-2 / P1-1 hardening and compression.

Covers:
1. P0-2 (host side):
   - ``_open_disk_strip_reader`` honors ``agree=False`` (zero collectives on hot-path
     strip ``slice_host_spill`` / ``DiskQStore.get_device``, local error propagation,
     and used-prefetch cleanup) and single collective when ``agree=True``.
   - Single collective (zero double collectives!) on ``consume=True`` and ``consume=False``
     in ``_restore_q_region_to_device`` (``restore_q_host_spill*``) and
     ``stream_q_host_subtile_4d`` (empty, CPU-fast, and strip-streaming paths).
   - ``plan_nd_strip_shape`` integration in ``_stream_q_slice_to_device`` (disk & host,
     1D and 2D splits) and bounded LRU caches in ``common.host_spill``.
2. P1-1 (QStore parity & HBM):
   - ``QStore.get_device(..., agree=...)`` accepted across ALL 5 store classes
     (``DeviceQStore``, ``HostQStore``, ``DiskQStore``, ``Hdf5ReadOnlyQStore``, ``QStoreRowView``).
   - 4D ``DiskQStore.put_subtile`` performs agreed read on existing slots (and sticky errors).
   - 4D ``_get_subtile_4d(..., consume=True)`` and 3D ``get_subtile(..., q_rows=..., consume=True)``
     release wrapped legacy ``HostSpill``.
   - ``QStoreRowView.get_device``, ``Hdf5ReadOnlyQStore.get_device``, and
     ``Hdf5ReadOnlyQStore.get_subtile`` stream row-by-row into a preallocated sharded buffer
     without calling ``concat_q_arrays`` or keeping > 1 row slice live simultaneously.
   - ``DiskQStore.prefetch(seq)`` skips out-of-bounds and invalid slots safely.
"""
from __future__ import annotations

import contextlib
import errno

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import collectives as coll, host_spill as hs, q_store
from file_io import _disk_spill as ds_mod
from file_io.slab_io import QDiskSpill


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Expected >= 4 devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _put_sharded(arr_np: np.ndarray, sh: NamedSharding) -> jax.Array:
    return coll.device_put_process_local(arr_np, sh)


class _SpyHdf5Source:
    """Duck-typed read-only HDF5 source WITHOUT ``read_q_span`` / ``select_rows`` to exercise row streaming."""

    def __init__(self, data_np: np.ndarray, sharding: NamedSharding) -> None:
        self._full = np.ascontiguousarray(data_np)
        self.shape = tuple(int(s) for s in data_np.shape)
        self.dtype = np.dtype(data_np.dtype)
        self.sharding = sharding
        self.mesh_xy = sharding.mesh
        self.fetched: list[jax.Array] = []
        self.max_concurrent_live: int = 0

    @contextlib.contextmanager
    def open_session(self, q_order=None):
        del q_order
        yield self

    def read_q(self, q: int) -> jax.Array:
        # Prior temporary row slices must ALREADY be deleted before the next row is allocated!
        live_before = sum(1 for a in self.fetched if not a.is_deleted())
        self.max_concurrent_live = max(self.max_concurrent_live, live_before)
        arr = _put_sharded(self._full[int(q) : int(q) + 1], self.sharding)
        self.fetched.append(arr)
        self.max_concurrent_live = max(self.max_concurrent_live, sum(1 for a in self.fetched if not a.is_deleted()))
        return arr


# ---------------------------------------------------------------------------
# 1. P0-2: _open_disk_strip_reader agree=False, hot strip slice, no double collectives
# ---------------------------------------------------------------------------


def test_p0_2_open_disk_strip_reader_honors_agree_flag_and_local_errors(tmp_path, monkeypatch):
    """_open_disk_strip_reader(..., agree=False) runs 0 collectives, cleans prefetch, and surfaces local OSError."""
    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(20510)
    ref = rng.standard_normal((2, 8, 8)).astype(np.float64)

    agreed: list[tuple[BaseException | None, str]] = []
    orig_agree = coll.agree_io_error

    def _spy_agree(err, *, path, stage):
        agreed.append((err, str(stage)))
        return orig_agree(err, path=path, stage=stage)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

    with QDiskSpill((2, 8, 8), np.float64, sh3, scratch_dir=str(tmp_path), tag="r2_strip_ag") as sp:
        coll.write_q_host_slice(sp, 0, _put_sharded(ref, sh3), delete=True)
        sp.flush(agree=False)

        # Healthy partial from_full read with agree=False -> 0 collectives & prefetch dropped cleanly.
        sp.prefetch(0)
        assert sp._prefetch_state is not None and sp._prefetch_state[0] == "full"
        row_b = int(sp.local_shape[2]) * np.dtype(np.float64).itemsize
        tasks = [(0, 0, 0, (1, 2, int(sp.local_shape[2])))]
        agreed.clear()
        with hs._open_disk_strip_reader(sp, tasks, stage="q_disk_spill.hot", agree=False) as strips:
            got = list(strips)
        assert len(got) == 1
        assert agreed == [], f"Expected 0 collectives with agree=False, got {agreed}"
        assert sp._prefetch_state is None, "Used partial from_full prefetch must be cleaned up even when agree=False"
        assert sp.nbytes_host == 0

        # Local worker_err during agree=False -> 0 collectives AND raises local OSError (never silent garbage!).
        agreed.clear()
        sp._scratch.record_err(OSError(errno.EIO, "local_strip_eio"))
        with pytest.raises(OSError, match="local_strip_eio"):
            with hs._open_disk_strip_reader(sp, [(0, 0, 0, (1, 1, int(sp.local_shape[2])))], stage="q_disk_spill.hot", agree=False) as strips:
                for _m, _bm in strips:
                    pass
        assert agreed == []
        sp.worker_err = None

        # Explicit agree=True (default) -> exactly 1 collective.
        agreed.clear()
        with hs._open_disk_strip_reader(sp, [(0, 0, row_b, (1, 1, int(sp.local_shape[2])))], stage="q_disk_spill.agreed") as strips:
            for _m, _bm in strips:
                pass
        assert agreed == [(None, "q_disk_spill.agreed")]


def test_p0_2_hot_strip_slice_zero_collectives_and_explicit_agree_single_collective(tmp_path, monkeypatch):
    """Strip-chunked slice_host_spill honors agree=False (0 collectives) and agree=True (1 collective) on 3D & 4D."""
    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(20511)

    agreed: list[tuple[BaseException | None, str]] = []
    orig_agree = coll.agree_io_error
    monkeypatch.setattr(coll, "agree_io_error", lambda err, *, path, stage: (agreed.append((err, str(stage))), orig_agree(err, path=path, stage=stage))[1])
    monkeypatch.setattr(coll, "_is_cpu_devices", lambda _d: False)

    # 3D (1D strip split) AND 4D (2D strip split: local_shape=(1, 2, 4, 4) * 8B = 256 B/dev, 4 devs -> 1024 B > cap=128 B)
    for label, sh, arr_np, cap in (
        ("3d_1d_strip", sh3, rng.standard_normal((2, 8, 8)).astype(np.float64), 128),
        ("4d_2d_strip", sh4, rng.standard_normal((2, 2, 8, 8)).astype(np.float64), 256),
    ):
        monkeypatch.setattr(coll, "_pinned_burst_cap", lambda _c=cap: _c)
        with QDiskSpill(arr_np.shape, np.float64, sh, scratch_dir=str(tmp_path), tag=label, max_stage_bytes=cap) as sp:
            coll.write_q_host_slice(sp, 0, _put_sharded(arr_np, sh), delete=True)
            sp.flush(agree=False)

            # Confirm plan_nd_strip_shape splits axis 1 (and axis 2 for 4D!)
            plan = ds_mod.plan_nd_strip_shape(sp.local_shape, sp.dtype.itemsize, cap, n_devs=len(sp.local_devices))
            assert plan.split_ax1 is not None
            if arr_np.ndim == 4:
                assert plan.split_ax2 is not None

            # Hot-path default agree=False -> ZERO collectives, bit-exact!
            agreed.clear()
            got0 = coll.slice_host_spill(sp, 0, 1)
            assert agreed == [], f"{label}: expected 0 collectives for strip slice_host_spill(agree=False), got {agreed}"
            np.testing.assert_array_equal(np.asarray(got0), arr_np[0:1])
            got0.delete()

            # Explicit agree=True -> EXACTLY ONE collective, bit-exact!
            agreed.clear()
            got1 = coll.slice_host_spill(sp, 1, 2, agree=True)
            assert len(agreed) == 1 and agreed[0][0] is None, f"{label}: expected 1 collective for agree=True, got {agreed}"
            np.testing.assert_array_equal(np.asarray(got1), arr_np[1:2])
            got1.delete()

            # Explicit agree=True with pre-strip error (e.g. zeros OOM on 1 rank) -> STILL agrees once!
            agreed.clear()
            with monkeypatch.context() as mp:
                mp.setattr(hs, "_get_stream_restore_zeros_fn", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("zeros_oom")))
                with pytest.raises(MemoryError, match="zeros_oom"):
                    coll.slice_host_spill(sp, 0, 1, agree=True)
            assert len(agreed) == 1 and isinstance(agreed[0][0], MemoryError)
            sp.worker_err = None


def test_p0_2_no_double_collectives_in_restore_and_subtile_4d(tmp_path, monkeypatch):
    """_restore_q_region_to_device and stream_q_host_subtile_4d execute EXACTLY 1 collective on consume=True/False."""
    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(20512)
    ref = rng.standard_normal((2, 8, 8)).astype(np.float64)

    agreed: list[tuple[BaseException | None, str]] = []
    orig_agree = coll.agree_io_error
    monkeypatch.setattr(coll, "agree_io_error", lambda err, *, path, stage: (agreed.append((err, str(stage))), orig_agree(err, path=path, stage=stage))[1])

    def _make_sp(tag: str, *, max_stage_bytes: int = 128) -> QDiskSpill:
        sp = QDiskSpill(ref.shape, np.float64, sh3, scratch_dir=str(tmp_path), tag=tag, max_stage_bytes=max_stage_bytes)
        coll.write_q_host_slice(sp, 0, _put_sharded(ref, sh3), delete=True)
        sp.flush(agree=False)
        return sp

    # 1. restore_q_host_spill_streaming on strip path (split_ax1 is not None) with consume=True AND consume=False
    with monkeypatch.context() as mp:
        mp.setattr(coll, "_is_cpu_devices", lambda _d: False)
        mp.setattr(coll, "_pinned_burst_cap", lambda: 128)
        for consume in (False, True):
            sp = _make_sp(f"rst_c{int(consume)}")
            try:
                agreed.clear()
                out = coll.restore_q_host_spill_streaming(sp, consume=consume)
                np.testing.assert_array_equal(np.asarray(out), ref)
                out.delete()
                assert len(agreed) == 1, f"restore_q_host_spill_streaming(consume={consume}) expected 1 collective, got {agreed}"
                expected_stage = "q_disk_spill.close" if consume else "q_disk_spill.restore"
                assert agreed[0] == (None, expected_stage)
                assert sp.closed is consume
            finally:
                if not sp.closed:
                    sp.close(agree=False)

    # 2. stream_q_host_subtile_4d: empty (sm=0), CPU-fast, and strip-streaming x (consume=False, consume=True)
    for mode, cpu_flag, cap, sm, sn in (
        ("empty", True, 4096, 0, 2),
        ("cpu_fast", True, 4096, 3, 3),
        ("stream", False, 128, 3, 3),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(coll, "_is_cpu_devices", lambda _d, _c=cpu_flag: _c)
            mp.setattr(coll, "_pinned_burst_cap", lambda _cap=cap: _cap)
            for consume in (False, True):
                sp = _make_sp(f"sub4_{mode}_{int(consume)}", max_stage_bytes=cap)
                try:
                    agreed.clear()
                    out4 = coll.stream_q_host_subtile_4d(sp, 0, sm, 0, sn, sh4, consume=consume)
                    assert tuple(out4.shape) == (1, 2, 2 * sm, 2 * sn)
                    out4.delete()
                    assert len(agreed) == 1, f"stream_q_host_subtile_4d({mode}, consume={consume}) expected 1 collective, got {agreed}"
                    expected_stage = "q_disk_spill.close" if consume else "q_disk_spill.subtile_4d"
                    assert agreed[0] == (None, expected_stage)
                    assert sp.closed is consume
                finally:
                    if not sp.closed:
                        sp.close(agree=False)

    # 3. Pre-strip failure inside stream_q_host_subtile_4d(consume=False) STILL executes 1 collective (no hang!).
    sp_fail = _make_sp("sub4_preerr", max_stage_bytes=128)
    try:
        agreed.clear()
        with monkeypatch.context() as mp:
            mp.setattr(coll, "_is_cpu_devices", lambda _d: False)
            mp.setattr(coll, "_pinned_burst_cap", lambda: 128)
            mp.setattr(hs, "_get_stream_restore_zeros_fn", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("sub4_zeros_oom")))
            with pytest.raises(MemoryError, match="sub4_zeros_oom"):
                coll.stream_q_host_subtile_4d(sp_fail, 0, 3, 0, 3, sh4, consume=False)
        assert len(agreed) == 1 and isinstance(agreed[0][0], MemoryError)
    finally:
        sp_fail.close(suppress_error=True, agree=False)


def test_p0_2_bounded_jit_caches_and_host_2d_strip_plan(monkeypatch):
    """Module-level JIT caches are bounded LRU caches, and host _stream_q_slice_to_device consumes plan_nd_strip_shape."""
    for name in (
        "_DYNAMIC_SLICE_SUBTILE_CACHE", "_DYNAMIC_SLICE_DIM_CACHE", "_DYNAMIC_SLICE_ND_CACHE",
        "_DYNAMIC_UPDATE_DIM_CACHE", "_SINGLE_DEV_ZEROS_CACHE",
        "_STREAM_RESTORE_ZEROS_CACHE", "_STREAM_RESTORE_UPDATE_CACHE", "_STREAM_RESTORE_STRIP_CACHE",
    ):
        cache = getattr(hs, name)
        assert isinstance(cache, hs._BoundedCache), f"{name} must be a bounded cache"
        assert cache.maxsize > 0

    # Verify LRU eviction on _BoundedCache
    c = hs._BoundedCache(maxsize=2)
    c["a"] = 1
    c["b"] = 2
    assert c.get("a") == 1  # refreshes "a"
    c["c"] = 3              # evicts "b"
    assert list(c.keys()) == ["a", "c"]

    # Host-mode 4D 2D-split via plan_nd_strip_shape(contiguous_only=False)
    mesh = _mesh2x2()
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(20513)
    ref4 = rng.standard_normal((2, 3, 8, 8)).astype(np.float64)
    qh = coll.spill_to_q_host(_put_sharded(ref4, sh4), delete=True)
    try:
        monkeypatch.setattr(coll, "_is_cpu_devices", lambda _d: False)
        monkeypatch.setattr(coll, "_pinned_burst_cap", lambda: 64)
        got = coll.slice_host_spill(qh, 0, 2)
        np.testing.assert_array_equal(np.asarray(got), ref4)
        got.delete()
    finally:
        coll.release_host_spill(qh)


# ---------------------------------------------------------------------------
# 2. P1-1: QStore.get_device(..., agree=...) parity across all 5 store classes
# ---------------------------------------------------------------------------


def test_p1_1_get_device_agree_protocol_parity_all_five_stores(tmp_path, monkeypatch):
    """ALL 5 QStore classes accept get_device(..., agree=bool) with no TypeError and exact collective behavior."""
    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(20520)
    ref = rng.standard_normal((5, 6, 8)).astype(np.float64)

    dev_s = q_store.DeviceQStore(_put_sharded(ref, sh3))
    host_s = q_store.allocate_q_store(ref.shape, ref.dtype, sh3, tier="host")
    disk_s = q_store.allocate_q_store(ref.shape, ref.dtype, sh3, tier="disk", scratch_dir=str(tmp_path), tag="p11_ag")
    host_s.put_device(0, _put_sharded(ref, sh3), delete=True)
    disk_s.put_device(0, _put_sharded(ref, sh3), delete=True)
    disk_s.flush(agree=True)
    hdf5_s = q_store.Hdf5ReadOnlyQStore(_SpyHdf5Source(ref, sh3))

    agreed: list[tuple[BaseException | None, str]] = []
    orig_agree = coll.agree_io_error
    monkeypatch.setattr(coll, "agree_io_error", lambda err, *, path, stage: (agreed.append((err, str(stage))), orig_agree(err, path=path, stage=stage))[1])

    try:
        all_stores = (
            dev_s, host_s, disk_s, hdf5_s,
            dev_s.select_rows([4, 1, 3]),
            host_s.select_rows([4, 1, 3]),
            disk_s.select_rows([4, 1, 3]),
            hdf5_s.select_rows([4, 1, 3]),
        )
        for st in all_stores:
            assert isinstance(st, q_store.QStore)
            expected = ref[[4, 1, 3]] if isinstance(st, q_store.QStoreRowView) else ref
            for ag in (False, True):
                agreed.clear()
                a1 = st.get_device(0, 1, agree=ag)
                np.testing.assert_array_equal(np.asarray(a1), expected[0:1])
                if a1 is not st.raw:
                    a1.delete()
                if st.tier == "disk" and not isinstance(st.raw, _SpyHdf5Source):
                    assert len(agreed) == (1 if ag else 0), f"{type(st).__name__}(agree={ag}) -> {agreed}"

                agreed.clear()
                a3 = st.get_device(0, 3, agree=ag)
                np.testing.assert_array_equal(np.asarray(a3), expected[0:3])
                if a3 is not st.raw:
                    a3.delete()
                if st.tier == "disk" and not isinstance(st.raw, _SpyHdf5Source):
                    assert len(agreed) == (1 if ag else 0), f"{type(st).__name__} 3-row(agree={ag}) -> {agreed}"
    finally:
        for st in (dev_s, host_s, disk_s, hdf5_s):
            st.release()


# ---------------------------------------------------------------------------
# 3. P1-1: 4D DiskQStore.put_subtile agreed read & legacy HostSpill consume release
# ---------------------------------------------------------------------------


def test_p1_1_4d_disk_put_subtile_agreed_read_and_legacy_host_spill_consume_release(tmp_path, monkeypatch):
    """4D DiskQStore.put_subtile uses agreed read on RMW; 4D & 3D q_rows consume=True release legacy HostSpill."""
    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(20521)
    ref4 = rng.standard_normal((3, 2, 6, 8)).astype(np.float64)

    # A) 4D DiskQStore.put_subtile performs agreed read on valid slot AND agrees on 1-rank read error!
    agreed: list[tuple[BaseException | None, str]] = []
    orig_agree = coll.agree_io_error
    monkeypatch.setattr(coll, "agree_io_error", lambda err, *, path, stage: (agreed.append((err, str(stage))), orig_agree(err, path=path, stage=stage))[1])

    k4 = q_store.allocate_q_store(ref4.shape, ref4.dtype, sh4, tier="disk", scratch_dir=str(tmp_path), tag="p11_4d_rmw")
    try:
        # First write on unwritten slot q=1 starts from zeros: no read, but the same one agreement as a
        # written slot, so the ranks stay in step when an earlier write left the slot unwritten on some.
        sub_a = _put_sharded(ref4[1:2, :, :4, :4], sh4)
        agreed.clear()
        k4.put_subtile(1, 0, 0, sub_a, delete=True)
        k4.flush(agree=False)
        assert agreed == [(None, "q_disk_spill.read")]

        # That agreement carries an earlier write error of this rank on a slot nobody has written.
        agreed.clear()
        k4.raw._scratch.record_err(OSError(errno.EIO, "earlier_write_eio"))
        with pytest.raises(RuntimeError, match="earlier_write_eio"):
            k4.put_subtile(2, 0, 0, _put_sharded(ref4[2:3, :, :4, :4], sh4), delete=True)
        assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)
        k4.raw.worker_err = None

        # Second overlapping put_subtile on valid slot q=1 -> RMW read MUST pass agree=True!
        sub_b = _put_sharded(ref4[1:2, :, 2:6, 4:8], sh4)
        agreed.clear()
        k4.put_subtile(1, 1, 2, sub_b, delete=True)
        k4.flush(agree=False)
        assert len(agreed) == 1 and agreed[0] == (None, "q_disk_spill.read"), f"Expected agreed RMW read, got {agreed}"

        # Simulated 1-rank EIO during RMW read -> surfaces via agree_io_error (never hangs peers!).
        agreed.clear()
        k4.raw._scratch.record_err(OSError(errno.EIO, "rmw_read_eio"))
        sub_c = _put_sharded(ref4[1:2, :, :4, :4], sh4)
        with pytest.raises(RuntimeError, match="rmw_read_eio"):
            k4.put_subtile(1, 0, 0, sub_c, delete=True)
        assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)
        k4.raw.worker_err = None
    finally:
        k4.release()

    # B) 4D legacy HostSpill wrapped in HostQStore: get_subtile(..., consume=True) releases legacy HostSpill!
    for q_rows in (None, [2, 0]):
        legacy4 = coll.spill_to_host(_put_sharded(ref4, sh4), delete=True)
        hs4 = q_store.wrap_q_store(legacy4)
        assert hs4.host_resident_bytes() == ref4.nbytes
        got4 = hs4.get_subtile(1, 2, 1, 3, sh4, q_rows=q_rows, consume=True)
        ref_dev = q_store.DeviceQStore(_put_sharded(ref4, sh4))
        try:
            exp4 = ref_dev.get_subtile(1, 2, 1, 3, sh4, q_rows=q_rows)
            np.testing.assert_array_equal(np.asarray(got4), np.asarray(exp4))
            exp4.delete()
        finally:
            ref_dev.release()
        got4.delete()
        assert legacy4.is_deleted() is True, f"4D legacy HostSpill leaked on consume=True (q_rows={q_rows})"
        assert hs4.is_deleted() is True and hs4.host_resident_bytes() == 0

    # C) 3D legacy HostSpill with q_rows is not None & consume=True releases legacy HostSpill too!
    ref3 = rng.standard_normal((3, 6, 8)).astype(np.float64)
    legacy3 = coll.spill_to_host(_put_sharded(ref3, sh3), delete=True)
    hs3 = q_store.wrap_q_store(legacy3)
    got3 = hs3.get_subtile(0, 2, 1, 2, sh3, q_rows=[2, 0], consume=True)
    got3.delete()
    assert legacy3.is_deleted() is True and hs3.host_resident_bytes() == 0


# ---------------------------------------------------------------------------
# 4. P1-1: Row-streaming 1x HBM peak in QStoreRowView & Hdf5ReadOnlyQStore
# ---------------------------------------------------------------------------


def test_p1_1_row_view_and_hdf5_stream_row_by_row_without_concat(tmp_path, monkeypatch):
    """QStoreRowView.get_device & Hdf5ReadOnlyQStore.get_device/get_subtile stream 1 row at a time (0 concat)."""
    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(20522)
    ref3 = rng.standard_normal((5, 6, 8)).astype(np.float64)

    # Forbid concat_q_arrays across all 3 streaming paths!
    monkeypatch.setattr(q_store, "concat_q_arrays", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("2x HBM concat_q_arrays must not be called!")))

    # 1. Hdf5ReadOnlyQStore.get_device streams 1 row at a time (max_concurrent_live == 1, 0 leaked after).
    src1 = _SpyHdf5Source(ref3, sh3)
    h1 = q_store.Hdf5ReadOnlyQStore(src1)
    got_span = h1.get_device(0, 5)
    np.testing.assert_array_equal(np.asarray(got_span), ref3)
    got_span.delete()
    assert len(src1.fetched) == 5
    assert src1.max_concurrent_live == 1, f"Expected <= 1 live row at a time, got {src1.max_concurrent_live}"
    assert all(a.is_deleted() for a in src1.fetched)

    # 2. Hdf5ReadOnlyQStore.get_subtile(..., q_rows=...) streams 1 row at a time (3D & 4D out) and deletes 1q temps!
    for sh_out in (sh3, sh4):
        src2 = _SpyHdf5Source(ref3, sh3)
        h2 = q_store.Hdf5ReadOnlyQStore(src2)
        got_sub = h2.get_subtile(1, 2, 1, 3, sh_out, q_rows=[4, 1, 3, 0])
        exp_sub = q_store.slice_subtile(_put_sharded(ref3, sh3), 1, 2, 1, 3, sh_out, q_rows=[4, 1, 3, 0])
        np.testing.assert_array_equal(np.asarray(got_sub), np.asarray(exp_sub))
        got_sub.delete()
        exp_sub.delete()
        assert len(src2.fetched) == 4
        assert src2.max_concurrent_live == 1, f"get_subtile leaked intermediate rows: max_live={src2.max_concurrent_live}"
        assert all(a.is_deleted() for a in src2.fetched)

    # 3. QStoreRowView.get_device over HostQStore & DiskQStore streams non-contiguous rows without concat!
    host_s = q_store.allocate_q_store(ref3.shape, ref3.dtype, sh3, tier="host")
    disk_s = q_store.allocate_q_store(ref3.shape, ref3.dtype, sh3, tier="disk", scratch_dir=str(tmp_path), tag="p11_rv")
    try:
        host_s.put_device(0, _put_sharded(ref3, sh3), delete=True)
        disk_s.put_device(0, _put_sharded(ref3, sh3), delete=True)
        disk_s.flush(agree=True)
        for st in (host_s, disk_s):
            fetched_rows: list[jax.Array] = []
            max_live = [0]
            orig_get = st.get_device

            def _spy_get(q0, q1=None, _orig=orig_get, _fr=fetched_rows, _ml=max_live, **kw):
                _ml[0] = max(_ml[0], sum(1 for a in _fr if not a.is_deleted()))
                arr = _orig(q0, q1, **kw)
                _fr.append(arr)
                _ml[0] = max(_ml[0], sum(1 for a in _fr if not a.is_deleted()))
                return arr

            monkeypatch.setattr(st, "get_device", _spy_get)
            rv = st.select_rows([4, 1, 3, 0])
            out_rv = rv.get_device(0, 4)
            np.testing.assert_array_equal(np.asarray(out_rv), ref3[[4, 1, 3, 0]])
            out_rv.delete()
            assert len(fetched_rows) == 4
            assert max_live[0] == 1, f"{type(st).__name__} RowView materialized >1 row concurrently: {max_live[0]}"
            assert all(a.is_deleted() for a in fetched_rows)
    finally:
        host_s.release()
        disk_s.release()


# ---------------------------------------------------------------------------
# 5. P1-1: DiskQStore.prefetch(seq) bounds & _slot_valid safety
# ---------------------------------------------------------------------------


def test_p1_1_disk_q_store_prefetch_skips_oob_and_invalid_slots(tmp_path, monkeypatch):
    """DiskQStore.prefetch(seq) filters out negative, >= n_q, and unwritten/invalid slots before advise_willneed."""
    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(20523)
    ref = rng.standard_normal((4, 4, 4)).astype(np.float64)

    disk_s = q_store.allocate_q_store(ref.shape, ref.dtype, sh3, tier="disk", scratch_dir=str(tmp_path), tag="p11_pf")
    try:
        # Populate ONLY slots 0 and 2 (slots 1 and 3 remain invalid!)
        disk_s.put_device(0, _put_sharded(ref[0:1], sh3), delete=True)
        disk_s.put_device(2, _put_sharded(ref[2:3], sh3), delete=True)
        disk_s.flush(agree=True)
        assert [disk_s.raw.slot_valid(i) for i in range(4)] == [True, False, True, False]

        advised: list[tuple[tuple[int, int], ...]] = []
        orig_advise = disk_s.raw._scratch.advise_willneed
        monkeypatch.setattr(
            disk_s.raw._scratch, "advise_willneed",
            lambda ranges, **kw: (advised.append(tuple(ranges)), orig_advise(ranges, **kw))[1],
        )

        stride = int(disk_s.raw.slot_stride_bytes)
        # Mixed valid, invalid, negative, and OOB indices -> ONLY slot 2 advised in qs[1:]!
        disk_s.prefetch([0, -1, 1, 2, 3, 99])
        assert advised == [((2 * stride, stride),)], f"Unexpected advise_willneed ranges: {advised}"

        # All qs[1:] invalid or OOB -> advise_willneed MUST NOT be called!
        advised.clear()
        disk_s.prefetch([0, -5, 1, 3, 10])
        assert advised == [], f"advise_willneed called for invalid/OOB slots: {advised}"

        # OOB qs[0] and qs[1:] -> safe no-op!
        advised.clear()
        disk_s.prefetch([-1, 99])
        assert advised == []
    finally:
        disk_s.release()
