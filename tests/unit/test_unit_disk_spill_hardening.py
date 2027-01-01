"""Regression tests for ``file_io._disk_spill`` clean-room extraction and P0/P1 hardening.

Covers:
1. P0-6: ``validate_scratch_dir`` / lazy ``RankLocalScratchFile.ensure_open`` on ``tmpfs``
   uses purely rank-local ``get_host_memory_available_gb`` and calls ZERO cross-rank collectives.
2. P0-3: ``RankLocalScratchMixin.worker_err`` public property exposes sticky errors;
   failed ``ensure_open`` leaves ``QDiskSpill._slot_valid`` and ``ZDiskSpill._batch_written``
   strictly ``False``.
3. P1-2:
   - ``RankLocalScratchFile`` tracks ``created_file`` so ``close()`` / GC NEVER unlinks a
     pre-existing ``explicit_path`` when ``ensure_open()`` is skipped or fails preflight.
   - ``QDiskSpill`` partial ``"from_full"`` strip reads clean up prefetched host buffers
     via ``clear_prefetch()``, slot transition, and read-session completion.
   - ``QDiskSpill.prefetch`` on 4D ``local_shape=(1, 1, 64, 64)`` splits along the first
     non-trivial trailing axis, respects ``max_stage_bytes``, and hits ``submit_read_strip``.
   - ``_release_idle_shared_executors`` protects external ``SerialLane`` borrowers and
     refcounted ``acquire_shared_io_pool_ref()`` holders.
4. P1-4: ``QDiskSpill.read_diag_sum`` and ``add_diag_elements`` validate ``q_idx``, ``dev``,
   ``r_idx``, and ``c_idx`` bounds, and ``n_el == 0`` does NOT mark an unwritten slot valid.
5. Extraction & dual monkeypatch compatibility across ``_disk_spill`` and ``_slab_io_contig``.
"""
from __future__ import annotations

import errno
import gc
import os
import threading
import weakref

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh_1x1() -> Mesh:
    return Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"need 4 devices, found {len(devs)}")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. P0-6: validate_scratch_dir on tmpfs performs ZERO cross-rank collectives
# ---------------------------------------------------------------------------


def test_p0_6_validate_scratch_dir_tmpfs_zero_collectives(tmp_path, monkeypatch):
    """validate_scratch_dir and lazy ensure_open on tmpfs must NEVER call all_gather_processes."""
    from common import collectives, gpu_utils
    from file_io import _rank_local_scratch as rls

    collective_calls: list[str] = []
    local_probe_calls: list[int] = []

    def _forbid_all_gather(*_a, **_kw):
        collective_calls.append("all_gather_processes")
        raise AssertionError("P0-6 DEADLOCK: all_gather_processes called inside validate_scratch_dir!")

    def _forbid_host_bytes(*_a, **_kw):
        collective_calls.append("host_bytes_per_process")
        raise AssertionError("P0-6 DEADLOCK: host_bytes_per_process called inside validate_scratch_dir!")

    def _fake_local_avail_gb() -> float:
        local_probe_calls.append(1)
        return 8.0  # 8 GB node MemAvailable

    monkeypatch.setattr(collectives, "all_gather_processes", _forbid_all_gather)
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", _forbid_host_bytes)
    monkeypatch.setattr(gpu_utils, "get_host_memory_available_gb", _fake_local_avail_gb)

    base = str(tmp_path)
    tmpfs_mounts = ((base, "tmpfs"), ("/", "ext4"))

    # Direct validate_scratch_dir on tmpfs succeeds with 0 collectives and >= 1 local probe.
    resolved = rls.validate_scratch_dir(base, 8 << 20, mounts=tmpfs_mounts)
    assert resolved == os.path.abspath(base)
    assert collective_calls == []
    assert len(local_probe_calls) >= 1

    # Lazy RankLocalScratchFile.ensure_open() on tmpfs also executes 0 collectives.
    with rls.RankLocalScratchFile(
        scratch_dir=base,
        tag="p06_tmpfs",
        total_bytes=4096,
        mounts=tmpfs_mounts,
        collective_close=False,
    ) as scratch:
        fd = scratch.ensure_open(record_err=False)
        assert fd is not None
        assert collective_calls == []

    # Tight rank-local MemAvailable still triggers GATE rank_local_scratch_on_tmpfs (with 0 collectives).
    monkeypatch.setattr(gpu_utils, "get_host_memory_available_gb", lambda: 0.01)  # 10 MB -> 5 MB cap
    with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
        rls.validate_scratch_dir(base, 16 << 20, mounts=tmpfs_mounts)
    assert collective_calls == []


# ---------------------------------------------------------------------------
# 2. P0-3: RankLocalScratchMixin.worker_err + failed ensure_open slot validity
# ---------------------------------------------------------------------------


def test_p0_3_mixin_worker_err_and_failed_ensure_open_keeps_slots_invalid(tmp_path, monkeypatch):
    """Public worker_err exposes sticky errors and failed ensure_open never marks slots/batches valid."""
    from file_io._disk_spill import QDiskSpill, ZDiskSpill

    mesh = _mesh_1x1()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    dev0 = jax.devices()[:1][0]

    # A) QDiskSpill: public .worker_err getter/setter + failed ensure_open across all put_* methods
    with pytest.raises(RuntimeError, match="ensure_open_failed"):
        with QDiskSpill((2, 4, 4), np.complex128, sh3, scratch_dir=str(tmp_path), tag="p03_q") as sp:
            assert sp.worker_err is None
            err = OSError(errno.ENOSPC, "synthetic_q_enospc")
            sp._scratch.record_err(err)
            assert getattr(sp, "worker_err", None) is err
            sp.worker_err = None
            assert sp.worker_err is None

            def _fail_open(*_a, **_kw):
                sp._scratch.record_err(OSError(errno.ENOSPC, "ensure_open_failed"))
                return None

            monkeypatch.setattr(sp._scratch, "ensure_open", _fail_open)

            arr = np.ones((1, 4, 4), dtype=np.complex128)
            sp.put_async(0, {dev0: arr})
            assert sp.slot_valid(0) is False
            assert sp._slot_valid[0] is False
            assert sp.worker_err is not None

            sp.put_strip_async(0, dev0, 0, np.ones((1, 2, 4), dtype=np.complex128))
            assert sp.slot_valid(0) is False

            sp.put_subtile_async(0, dev0, 0, 0, np.ones((2, 2), dtype=np.complex128))
            assert sp.slot_valid(0) is False

            sp.put_subtile_batch_async([(0, dev0, 0, 0, np.ones((2, 2), dtype=np.complex128))])
            assert sp.slot_valid(0) is False

            sp.put_cols_async(
                0, dev0, 0, np.ones((2, 2), dtype=np.complex128),
                np.array([0, 1], dtype=np.int64), np.array([0, 2], dtype=np.int64),
            )
            assert sp.slot_valid(0) is False
            assert 0 not in sp._deferred_evict_slots

    # B) ZDiskSpill: public .worker_err + failed ensure_open keeps _batch_written False (async & sync)
    for async_w in (True, False):
        with pytest.raises(RuntimeError, match="z_open_failed"):
            with ZDiskSpill(
                n_batch=2, n_Gt=2, Q=1, c=4, g_tile=4,
                local_devices=[dev0], scratch_dir=str(tmp_path),
                tag=f"p03_z_{int(async_w)}", async_write=async_w,
            ) as zs:
                def _fail_z_open(*_a, _zs=zs, **_kw):
                    _zs._scratch.record_err(OSError(errno.ENOSPC, "z_open_failed"))
                    return None

                monkeypatch.setattr(zs._scratch, "ensure_open", _fail_z_open)
                zs.put_batch_strip_async(0, dev0, 0, np.ones((1, 2, 4, 4), dtype=np.complex128))
                assert zs._batch_written[0] is False
                assert getattr(zs, "worker_err", None) is not None


# ---------------------------------------------------------------------------
# 3. P1-2: explicit_path protection, partial from_full cleanup, 4D prefetch,
#    and shared IO pool safety for external SerialLane borrowers
# ---------------------------------------------------------------------------


def test_p1_2_explicit_path_not_unlinked_unless_created(tmp_path, monkeypatch):
    """RankLocalScratchFile must NEVER unlink a pre-existing explicit_path if ensure_open wasn't completed."""
    from file_io import _rank_local_scratch as rls

    sentinel = tmp_path / "preexisting_sentinel.bin"
    payload = b"DO_NOT_UNLINK_PREEXISTING_FILE"
    sentinel.write_bytes(payload)

    # Case 1: close() without ever calling ensure_open()
    sc1 = rls.RankLocalScratchFile(
        explicit_path=str(sentinel), total_bytes=4096, unlink_on_open=False, collective_close=False,
    )
    assert sc1.created_file is False
    sc1.close(agree=False)
    assert sentinel.exists() and sentinel.read_bytes() == payload

    # Case 2: GC finalizer without ever calling ensure_open()
    sc2 = rls.RankLocalScratchFile(
        explicit_path=str(sentinel), total_bytes=4096, unlink_on_open=False, collective_close=False,
    )
    ref = weakref.ref(sc2)
    del sc2
    gc.collect()
    assert ref() is None
    assert sentinel.exists() and sentinel.read_bytes() == payload

    # Case 3: ensure_open(record_err=True) fails preflight before opening file
    sc3 = rls.RankLocalScratchFile(
        explicit_path=str(sentinel), total_bytes=4096, unlink_on_open=False, collective_close=False,
    )
    monkeypatch.setattr(
        rls, "check_scratch_free_space",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "preflight_enospc")),
    )
    assert sc3.ensure_open(record_err=True) is None
    assert sc3.created_file is False
    assert sc3.worker_err is not None
    sc3.close(suppress_error=True, agree=False)
    assert sentinel.exists() and sentinel.read_bytes() == payload

    # Case 4: positive control — once ensure_open() succeeds, close() DOES unlink owned file.
    monkeypatch.undo()
    owned = tmp_path / "owned_scratch.bin"
    sc4 = rls.RankLocalScratchFile(
        explicit_path=str(owned), total_bytes=4096, unlink_on_open=False, collective_close=False,
    )
    fd = sc4.ensure_open(record_err=False)
    assert fd is not None and sc4.created_file is True and owned.exists()
    sc4.close(agree=False)
    assert not owned.exists()


def test_p1_2_partial_from_full_prefetch_cleanup_and_subtile_4d(tmp_path):
    """Partial from_full reads clean up retained host buffers via clear_prefetch, slot move, and session end."""
    from common import collectives as coll
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(10301)
    arr_np = (rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8))).astype(np.complex128)
    arr_dev = coll.device_put_process_local(arr_np, sh3)

    with QDiskSpill((2, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="pf_clean") as sp:
        coll.write_q_host_slice(sp, 0, arr_dev, delete=False)
        sp.flush(agree=True)

        # 1. Explicit clear_prefetch() after partial from_full read drops retained full buffer.
        sp.prefetch(0)
        assert sp._prefetch_state is not None and sp._prefetch_state[0] == "full"
        tok0 = sp.submit_read_strip(0, 0, (1, 2, 4))
        assert tok0[0] == "from_full"
        _ = sp.finish_read_strip(tok0, agree=False, raise_err=True)
        assert sp._prefetch_state is not None
        sp.clear_prefetch()
        assert sp._prefetch_state is None
        assert sp.nbytes_host == 0

        # 2. Moving to a different q evicts stale full prefetch immediately.
        sp.prefetch(0)
        tok_q0 = sp.submit_read_strip(0, 0, (1, 2, 4))
        assert tok_q0[0] == "from_full"
        _ = sp.finish_read_strip(tok_q0, agree=False, raise_err=True)
        assert sp._prefetch_state is not None and sp._prefetch_state[1] == 0
        tok_q1 = sp.submit_read_strip(1, 0, (1, 2, 4))
        assert sp._prefetch_state is None, "moving to q=1 must evict stale q=0 full prefetch"
        _ = sp.finish_read_strip(tok_q1, agree=False, raise_err=True)
        assert sp.nbytes_host == 0

        # 3. Partial subtile stream via stream_q_host_subtile_4d leaves zero leaked prefetch buffers.
        sp.prefetch(1)
        assert sp._prefetch_state is not None and sp._prefetch_state[0] == "full"
        got_sub = np.asarray(coll.stream_q_host_subtile_4d(sp, 0, 2, 0, 2, sh4, consume=False))
        assert sp._prefetch_state is None, "partial subtile read session must evict used full prefetch"
        assert sp.nbytes_host == 0
        h_ref = coll.spill_to_q_host(arr_dev, delete=True)
        try:
            ref_sub = np.asarray(coll.stream_q_host_subtile_4d(h_ref, 0, 2, 0, 2, sh4, consume=False))
            np.testing.assert_array_equal(got_sub, ref_sub)
        finally:
            coll.release_host_spill(h_ref)


def test_p1_2_prefetch_4d_leading_singleton_respects_max_stage_bytes(tmp_path):
    """QDiskSpill.prefetch with local_shape=(1,1,64,64) splits axis 2, stays <= max_stage_bytes, and caches."""
    from file_io._disk_spill import QDiskSpill

    rng = np.random.default_rng(10302)

    # Single-device 4D: local_shape = (1, 1, 64, 64), dev_slot_bytes = 65536 > max_stage_bytes = 4096.
    mesh1 = _mesh_1x1()
    sh4_1 = NamedSharding(mesh1, P(None, None, "x", "y"))
    dev0 = jax.devices()[:1][0]
    arr = (rng.standard_normal((1, 1, 64, 64)) + 1j * rng.standard_normal((1, 1, 64, 64))).astype(np.complex128)

    with QDiskSpill(
        (2, 1, 64, 64), np.complex128, sh4_1, scratch_dir=str(tmp_path), tag="pf4d_1", max_stage_bytes=4096,
    ) as sp:
        assert sp.local_shape == (1, 1, 64, 64)
        sp.put_async(0, {dev0: arr})
        sp.flush(agree=True)

        sp.prefetch(0)
        assert sp._prefetch_state is not None
        assert sp._prefetch_state[0] == "strip", f"Expected bounded strip prefetch, got {sp._prefetch_state[0]}"
        st_shape = sp._prefetch_state[3]
        assert st_shape == (1, 1, 2, 64), f"Expected axis-2 split (1, 1, 2, 64), got {st_shape}"
        assert sp.nbytes_host <= sp.max_stage_bytes, (
            f"Prefetch buffer {sp.nbytes_host} B exceeded max_stage_bytes={sp.max_stage_bytes} B"
        )

        # Matching strip-0 request consumes the prefetch entry (cache hit) with bit-exact values.
        tok = sp.submit_read_strip(0, 0, st_shape)
        assert sp._prefetch_state is None, "matching strip-0 submit_read_strip must consume strip prefetch"
        got = sp.finish_read_strip(tok, agree=False, raise_err=True)[dev0]
        np.testing.assert_array_equal(got, arr[:, :, :2, :])

    # Multi-device 4D (4 devices, local_shape=(1, 1, 64, 64)): nbytes_host across all 4 devs <= max_stage_bytes.
    mesh4 = _mesh_2x2()
    sh4_4 = NamedSharding(mesh4, P(None, None, "x", "y"))
    with QDiskSpill(
        (2, 1, 128, 128), np.complex128, sh4_4, scratch_dir=str(tmp_path), tag="pf4d_4", max_stage_bytes=4096,
    ) as sp4:
        assert sp4.local_shape == (1, 1, 64, 64)
        sp4.put_async(0, {d: arr for d in sp4.local_devices})
        sp4.flush(agree=True)
        sp4.prefetch(0)
        assert sp4._prefetch_state is not None and sp4._prefetch_state[0] == "strip"
        assert sp4.nbytes_host <= sp4.max_stage_bytes, (
            f"4-device prefetch {sp4.nbytes_host} B exceeded max_stage_bytes={sp4.max_stage_bytes} B"
        )


def test_p1_2_release_idle_shared_executors_safe_for_serial_lane_borrowers():
    """_release_idle_shared_executors respects active SerialLane jobs and explicit IO pool refs."""
    from file_io import _rank_local_scratch as rls

    # 1. Explicit refcount blocks idle teardown until released.
    pool_ref = rls.acquire_shared_io_pool_ref()
    try:
        rls._release_idle_shared_executors()
        assert rls._SHARED_IO_POOL is pool_ref
    finally:
        rls.release_shared_io_pool_ref()

    # 2. Active SerialLane job on shared IO pool blocks idle teardown and completes cleanly.
    lane = rls.SerialLane(rls._get_shared_io_pool)
    started = threading.Event()
    release = threading.Event()

    def _blocking_job():
        started.set()
        release.wait(timeout=5.0)
        return 42

    fut1 = lane.submit(_blocking_job)
    assert started.wait(timeout=5.0)
    live_pool = rls._SHARED_IO_POOL
    assert live_pool is not None
    rls._release_idle_shared_executors()
    assert rls._SHARED_IO_POOL is live_pool, "must not shut down shared IO pool while SerialLane is active"
    fut2 = lane.submit(lambda: 99)
    release.set()
    assert fut1.result(timeout=5.0) == 42
    assert fut2.result(timeout=5.0) == 99
    lane.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 4. P1-4: read_diag_sum / add_diag_elements bounds checks & n_el == 0 guard
# ---------------------------------------------------------------------------


def test_p1_4_diag_bounds_validation_and_empty_add_does_not_mark_valid(tmp_path):
    """read_diag_sum & add_diag_elements reject OOB q/dev/r/c; n_el==0 never sets _slot_valid."""
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_1x1()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    dev0 = jax.devices()[:1][0]

    with QDiskSpill((2, 6, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="p14_diag") as sp:
        mat0 = np.arange(48, dtype=np.float64).reshape(1, 6, 8).astype(np.complex128)
        sp.put_async(0, {dev0: mat0})
        sp.flush(agree=True)

        # Out-of-bounds q_i (-1, 2)
        for bad_q in (-1, 2):
            with pytest.raises(IndexError, match="out of bounds"):
                sp.read_diag_sum(bad_q, dev0, np.array([0]), np.array([0]))
            with pytest.raises(IndexError, match="out of bounds"):
                sp.add_diag_elements(bad_q, dev0, np.array([0]), np.array([0]), 1.0)

        # Out-of-bounds dev_idx
        for bad_dev in (-1, 1):
            with pytest.raises(IndexError, match="out of bounds"):
                sp.read_diag_sum(0, bad_dev, np.array([0]), np.array([0]))
            with pytest.raises(IndexError, match="out of bounds"):
                sp.add_diag_elements(0, bad_dev, np.array([0]), np.array([0]), 1.0)

        # Length mismatch
        with pytest.raises(ValueError, match="mismatch"):
            sp.read_diag_sum(0, dev0, np.array([0, 1]), np.array([0]))
        with pytest.raises(ValueError, match="mismatch"):
            sp.add_diag_elements(0, dev0, np.array([0, 1]), np.array([0]), 1.0)

        # Out-of-bounds r_idx and c_idx
        for r_bad, c_bad in (([-1], [0]), ([6], [0]), ([0], [-1]), ([0], [8])):
            with pytest.raises(IndexError, match="out of bounds"):
                sp.read_diag_sum(0, dev0, np.array(r_bad), np.array(c_bad))
            with pytest.raises(IndexError, match="out of bounds"):
                sp.add_diag_elements(0, dev0, np.array(r_bad), np.array(c_bad), 1.0)

        # n_el == 0 on unwritten slot q=1 must NOT mark slot 1 valid.
        assert sp.slot_valid(1) is False
        sp.add_diag_elements(1, dev0, np.array([], dtype=np.int64), np.array([], dtype=np.int64), 5.0)
        assert sp.slot_valid(1) is False
        assert sp._slot_valid[1] is False
        assert sp.read_diag_sum(1, dev0, np.array([], dtype=np.int64), np.array([], dtype=np.int64)) == 0.0

        # Valid in-bounds diagonal read/update still works bit-exactly without corrupting slot 0.
        before = sp.read_diag_sum(0, dev0, np.array([0, 5]), np.array([0, 7]))
        assert before == pytest.approx(0.0 + 47.0, abs=1e-13)
        sp.add_diag_elements(0, dev0, np.array([0, 5]), np.array([0, 7]), 3.5 + 1.0j)
        after = sp.read_diag_sum(0, dev0, np.array([0, 5]), np.array([0, 7]))
        assert after == pytest.approx(47.0 + 7.0, abs=1e-13)


# ---------------------------------------------------------------------------
# 5. Clean-room extraction identity & dual monkeypatch compatibility
# ---------------------------------------------------------------------------


def test_disk_spill_reexports_and_dual_monkeypatch_compat(tmp_path, monkeypatch):
    """slab_io, _disk_spill, and _slab_io_contig share one class identity and honor dual spies."""
    from file_io import _disk_spill as ds_mod, _slab_io_contig as contig, slab_io

    assert slab_io.QDiskSpill is ds_mod.QDiskSpill is contig.QDiskSpill
    assert slab_io.ZDiskSpill is ds_mod.ZDiskSpill is contig.ZDiskSpill

    dev0 = jax.devices()[:1][0]
    data = np.arange(32, dtype=np.float64).reshape(1, 2, 4, 4).astype(np.complex128)

    with ds_mod.ZDiskSpill(
        n_batch=1, n_Gt=2, Q=1, c=4, g_tile=4,
        local_devices=[dev0], scratch_dir=str(tmp_path), tag="dual_mp",
    ) as zs:
        zs.put_batch_strip_async(0, dev0, 0, data)
        zs.flush(agree=True)

        for target_mod in (ds_mod, contig):
            seen: list[int] = []
            orig = target_mod._dispatch_pread_exact

            def _spy(fd, dst, off, nb, _orig=orig, _seen=seen):
                _seen.append(int(nb))
                return _orig(fd, dst, off, nb)

            with monkeypatch.context() as mp:
                mp.setattr(target_mod, "_dispatch_pread_exact", _spy)
                got = zs.read_tile_host(0, q_idx=0, io_threads=1, agree=False)[dev0]
            assert seen, f"monkeypatch on {target_mod.__name__}._dispatch_pread_exact was not invoked"
            np.testing.assert_array_equal(got[0, 0], data[0, 0])


# ===========================================================================
# 6. Lane O1 Hardening & L3 QStore / QSweep / Spill Reliability Regression Suite
# ===========================================================================


def _put_sharded_local(arr_np: np.ndarray, sharding: NamedSharding) -> jax.Array:
    from common import collectives as coll

    idx_map = sharding.addressable_devices_indices_map(arr_np.shape)
    pairs = [(dev, np.ascontiguousarray(arr_np[idx_map[dev]])) for dev in sharding.mesh.local_devices]
    return coll.put_local_device_shards(arr_np.shape, sharding, pairs)


def _make_hermitian(rng: np.random.Generator, nq: int, n: int, *, real: bool) -> np.ndarray:
    a = rng.standard_normal((nq, n, n))
    if real:
        return (0.5 * (a + np.swapaxes(a, -1, -2))).astype(np.float64)
    b = rng.standard_normal((nq, n, n))
    z = a + 1j * b
    return (0.5 * (z + np.conj(np.swapaxes(z, -1, -2)))).astype(np.complex128)


# ---------------------------------------------------------------------------
# 6a. P0-2: QDiskSpill.release_slot() zero cleanliness on partial & RMW writes
# ---------------------------------------------------------------------------


def test_o1_p0_2_qdiskspill_release_slot_zero_clean_all_partial_and_rmw_writes(tmp_path):
    """After release_slot(q), partial subtile/col/strip and add_diag_elements writes see strict 0.0."""
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sentinel = np.full((1, 4, 4), 99.0 + 77.0j, dtype=np.complex128)

    with QDiskSpill((2, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="o1_p02") as sp:
        devs = list(sp.local_devices)

        def _populate_sentinel() -> None:
            sp.put_async(0, {d: sentinel.copy() for d in devs})
            sp.flush(agree=False)
            assert sp.slot_valid(0) and sp._slot_dirty_on_disk[0]

        # 1) release_slot + put_subtile_batch_async -> untouched entries strictly 0.0
        _populate_sentinel()
        sp.release_slot(0)
        assert not sp.slot_valid(0) and sp._slot_dirty_on_disk[0]
        patch = np.full((2, 2), 3.0 - 2.0j, dtype=np.complex128)
        sp.put_subtile_batch_async([(0, d, 0, 0, patch) for d in devs])
        sp.flush(agree=False)
        got = sp.get_slot_host(0, agree=False)
        expected = np.zeros((1, 4, 4), dtype=np.complex128)
        expected[0, :2, :2] = patch
        for d in devs:
            np.testing.assert_array_equal(got[d], expected)

        # 2) release_slot + put_cols_async -> untouched entries strictly 0.0
        _populate_sentinel()
        sp.release_slot(0)
        cols_blk = np.array([[5.0 + 1.0j, 6.0 + 2.0j], [7.0 + 3.0j, 8.0 + 4.0j]], dtype=np.complex128)
        for d in devs:
            sp.put_cols_async(
                0, d, 1, cols_blk,
                np.array([0, 1], dtype=np.int64), np.array([1, 3], dtype=np.int64),
            )
        sp.flush(agree=False)
        got = sp.get_slot_host(0, agree=False)
        expected = np.zeros((1, 4, 4), dtype=np.complex128)
        expected[0, 1:3, 1] = cols_blk[:, 0]
        expected[0, 1:3, 3] = cols_blk[:, 1]
        for d in devs:
            np.testing.assert_array_equal(got[d], expected)

        # 3) release_slot + add_diag_elements -> diagonal equals 0 + delta (not sentinel + delta)
        _populate_sentinel()
        sp.release_slot(0)
        r_idx = np.array([0, 2, 3], dtype=np.int64)
        c_idx = np.array([0, 2, 3], dtype=np.int64)
        delta = np.array([1.5 + 0.5j, -2.5 + 1.0j, 4.0 - 3.0j], dtype=np.complex128)
        for d in devs:
            sp.add_diag_elements(0, d, r_idx, c_idx, delta, agree=False)
        got = sp.get_slot_host(0, agree=False)
        expected = np.zeros((1, 4, 4), dtype=np.complex128)
        expected[0, r_idx, c_idx] = delta
        for d in devs:
            np.testing.assert_array_equal(got[d], expected)

        # 4) release_slot + put_strip_async -> untouched rows strictly 0.0
        _populate_sentinel()
        sp.release_slot(0)
        row2 = np.full((1, 1, 4), -11.0 + 4.0j, dtype=np.complex128)
        row_bytes = 4 * np.dtype(np.complex128).itemsize
        for d in devs:
            sp.put_strip_async(0, d, 2 * row_bytes, row2)
        sp.flush(agree=False)
        got = sp.get_slot_host(0, agree=False)
        expected = np.zeros((1, 4, 4), dtype=np.complex128)
        expected[0, 2:3, :] = row2[0]
        for d in devs:
            np.testing.assert_array_equal(got[d], expected)

        # 5) reset_for_reuse clears _slot_dirty_on_disk cleanly
        sp.reset_for_reuse((2, 8, 8), np.complex128, sh3, agree=False)
        assert sp._slot_dirty_on_disk == [False, False]


# ---------------------------------------------------------------------------
# 6b. P0-1: Agreed DiskQStore reads by default & staged_q_sweep disk read faults
# ---------------------------------------------------------------------------


def test_o1_p0_1_disk_qstore_agreed_reads_default_and_staged_q_sweep_fault(tmp_path, monkeypatch):
    """DiskQStore.get_device defaults agree=True on disk tier, and staged_q_sweep agrees disk faults."""
    from common import collectives as coll, q_store, q_sweep

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(7011)
    ref = (rng.standard_normal((4, 8, 8)) + 1j * rng.standard_normal((4, 8, 8))).astype(np.complex128)

    host_s = q_store.allocate_q_store(ref.shape, ref.dtype, sh3, tier="host")
    disk_s = q_store.allocate_q_store(ref.shape, ref.dtype, sh3, tier="disk", scratch_dir=str(tmp_path), tag="o1_p01")
    try:
        host_s.put_device(0, _put_sharded_local(ref, sh3), delete=True)
        disk_s.put_device(0, _put_sharded_local(ref, sh3), delete=True)
        disk_s.flush(agree=True)

        agreed: list[tuple[BaseException | None, str]] = []
        orig_agree = coll.agree_io_error

        def _spy_agree(err, *, path, stage):
            agreed.append((err, str(stage)))
            return orig_agree(err, path=path, stage=stage)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

        # Default get_device (agree=None): DiskQStore agrees (1), HostQStore does not (0).
        agreed.clear()
        a_h = host_s.get_device(0, 2)
        assert agreed == []
        a_h.delete()

        agreed.clear()
        a_d = disk_s.get_device(0, 2)
        assert len(agreed) == 1 and agreed[0][0] is None
        np.testing.assert_array_equal(np.asarray(a_d), ref[0:2])
        a_d.delete()

        # Explicit agree=False remains opt-out (0 collectives).
        agreed.clear()
        a_d0 = disk_s.get_device(0, 1, agree=False)
        assert agreed == []
        a_d0.delete()

        # Simulated peer-rank fault (healthy local rank receives agreed RuntimeError instead of hanging!).
        def _peer_failed_agree(err, *, path, stage):
            agreed.append((err, str(stage)))
            raise RuntimeError(f"GATE io_global_commit: path={path}; stage={stage}; failing rank=1; OSError: peer_eio")

        with monkeypatch.context() as mp:
            mp.setattr(coll, "agree_io_error", _peer_failed_agree)
            # 1) Direct DiskQStore.get_device (default agree=None -> True)
            with pytest.raises(RuntimeError, match="failing rank=1; OSError: peer_eio"):
                disk_s.get_device(0, 1)
            # 2) QStoreRowView non-contiguous over DiskQStore
            rv = disk_s.select_rows([3, 1])
            with pytest.raises(RuntimeError, match="failing rank=1; OSError: peer_eio"):
                rv.get_device(0, 2)
            # 3) staged_q_sweep reading DiskQStore & raw QDiskSpill inputs (contiguous + non-contiguous)
            for inp_obj, qs in ((disk_s, [0, 1]), (disk_s, [3, 0]), (disk_s.raw, [0, 1]), (disk_s.raw, [2, 0])):
                with pytest.raises(RuntimeError, match="failing rank=1; OSError: peer_eio"):
                    q_sweep.staged_q_sweep(
                        qs, mesh_xy=mesh, batch_q=2, inputs=(inp_obj,),
                        step_fn=lambda ch, _qc, _pc, _rl: None,
                    )

        # Simulated failing local rank under process_count()==2: verifies sys.exc_info() is cleared
        # before agree_io_error so MPI Allreduce / KV store stay in lockstep (no leave_io_agreement!).
        leave_calls: list[str] = []
        mpi_lockstep_checks: list[bool] = []

        def _check_lockstep_agree(err, *, path, stage):
            import sys as _sys
            mpi_lockstep_checks.append(_sys.exc_info()[1] is None)
            agreed.append((err, str(stage)))
            if err is not None:
                raise RuntimeError(f"GATE io_global_commit: stage={stage}; {type(err).__name__}: {err}")

        with monkeypatch.context() as mp:
            mp.setattr(coll, "process_count", lambda: 2)
            mp.setattr(coll, "leave_io_agreement", lambda *a, **kw: leave_calls.append("leave"))
            mp.setattr(coll, "agree_io_error", _check_lockstep_agree)
            mp.setattr(
                disk_s.raw, "get_slot_host",
                lambda q, *, agree=True: (_ for _ in ()).throw(OSError(errno.EIO, "rank1_local_eio")),
            )
            agreed.clear()
            with pytest.raises(OSError, match="rank1_local_eio"):
                disk_s.get_device(0, 1)
            assert leave_calls == [], f"Disk read boundary must enter agree_io_error in lockstep, not leave: {leave_calls}"
            assert mpi_lockstep_checks == [True], f"sys.exc_info()[1] must be None during agree_io_error: {mpi_lockstep_checks}"
            assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)
    finally:
        host_s.release()
        disk_s.release()


# ---------------------------------------------------------------------------
# 6c. PackedHermitianQStore, QStoreBase.__getitem__, reshape_lead_axis0, zeros_sharded
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tier", ["device", "host", "disk"])
@pytest.mark.parametrize("local_b,real", [(4, True), (3, False)])
def test_o1_packed_hermitian_qstore_roundtrip_and_indexing(tmp_path, tier, local_b, real):
    """PackedHermitianQStore roundtrips on device/host/disk, supports packed I/O, and QStore.__getitem__."""
    from common import q_store, q_sweep

    mesh = _mesh_2x2()
    n_mu = 2 * local_b
    nq = 3
    sh_face = NamedSharding(mesh, P(None, "x", "y"))
    dt = np.float64 if real else np.complex128
    rng = np.random.default_rng(7020 + local_b * 10 + int(real))
    ref = _make_hermitian(rng, nq, n_mu, real=real)

    st = q_store.allocate_q_store(
        ref.shape, dt, sh_face, tier=tier, scratch_dir=str(tmp_path),
        tag=f"pack_{tier}_{local_b}", hermitian_pack=True,
    )
    try:
        assert isinstance(st, q_store.PackedHermitianQStore)
        assert st.is_packed is True
        assert st.tier == tier
        assert st.shape == ref.shape
        assert st.n_q == nq
        assert st.dtype == np.dtype(dt)
        assert st.base.shape == (nq, *st.pack_shape)
        assert st.base.shape[1] * st.base.shape[2] < n_mu * n_mu

        # Auto-pack via AsyncQStoreWriter & put_device
        with q_store.AsyncQStoreWriter(st) as writer:
            for q in range(nq):
                writer.submit(st, q, _put_sharded_local(ref[q : q + 1], sh_face), delete=True)
            writer.flush()
        st.flush(agree=True)

        if tier == "host":
            assert st.host_resident_bytes() == st.base.nbytes_total() < ref.nbytes

        # Auto-unpack via get_device, materialize_device, and __getitem__
        got_all = st.materialize_device(consume=False)
        np.testing.assert_allclose(np.asarray(got_all), ref, atol=1e-13, rtol=1e-13)
        got_all.delete()

        # __getitem__: int, negative int, slice, empty slice, tuple slice
        q1 = st[1]
        np.testing.assert_allclose(np.asarray(q1), ref[1], atol=1e-13, rtol=1e-13)
        q1.delete()
        q_last = st[-1]
        np.testing.assert_allclose(np.asarray(q_last), ref[-1], atol=1e-13, rtol=1e-13)
        q_last.delete()
        sl = st[0:2]
        np.testing.assert_allclose(np.asarray(sl), ref[0:2], atol=1e-13, rtol=1e-13)
        sl.delete()
        empty = st[2:2]
        assert tuple(empty.shape) == (0, n_mu, n_mu)
        empty.delete()
        tup_sl = st[1, :3, :4]
        np.testing.assert_allclose(np.asarray(tup_sl), ref[1, :3, :4], atol=1e-13, rtol=1e-13)
        tup_sl.delete()
        tup_s2 = st[0:2, :, :3]
        np.testing.assert_allclose(np.asarray(tup_s2), ref[0:2, :, :3], atol=1e-13, rtol=1e-13)
        tup_s2.delete()
        with pytest.raises(IndexError):
            _ = st[0:3:2]
        with pytest.raises(TypeError):
            _ = st["bad"]

        # Direct packed read/write (both (q0, arr) and (q0, q1, arr) forms)
        p01 = st.get_packed_device(0, 2)
        assert tuple(p01.shape) == (2, *st.pack_shape)
        st2 = q_sweep.allocate_q_spill_output(
            ref.shape, dt, sh_face, force_disk=(tier == "disk"),
            scratch_dir=str(tmp_path), tag=f"pack2_{tier}_{local_b}",
            as_q_store=True, hermitian_pack=True,
        )
        try:
            assert isinstance(st2, q_store.PackedHermitianQStore)
            st2.put_packed_device(0, 2, p01, delete=True)
            p2 = st.get_packed_device(2, 3)
            st2.put_packed_device(2, p2, delete=True)
            st2.flush(agree=True)
            np.testing.assert_allclose(np.asarray(st2.get_device(0, nq)), ref, atol=1e-13, rtol=1e-13)
        finally:
            st2.release()
    finally:
        st.release()


def test_o1_hermitian_pack_fallbacks_and_public_qstore_helpers(tmp_path):
    """hermitian_pack=True falls back cleanly on non-square/non-3D/B<2/non-face; reshape_lead_axis0 & zeros_sharded."""
    from common import q_store, q_sweep

    mesh = _mesh_2x2()
    sh_face = NamedSharding(mesh, P(None, "x", "y"))
    sh_rep = NamedSharding(mesh, P())
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))

    # Fallbacks -> standard non-packed QStore
    for shape, sh in (
        ((2, 4, 8), sh_face),      # non-square face
        ((2, 2, 4, 4), sh_4d),     # 4D
        ((2, 8, 8), sh_rep),       # non-2D face sharding
        ((2, 2, 2), sh_face),      # local B = 1 < 2
    ):
        s1 = q_store.allocate_q_store(shape, np.complex128, sh, tier="host", hermitian_pack=True)
        s2 = q_sweep.allocate_q_spill_output(shape, np.complex128, sh, force_disk=False, as_q_store=True, hermitian_pack=True)
        try:
            assert not isinstance(s1, q_store.PackedHermitianQStore) and s1.is_packed is False
            assert not isinstance(s2, q_store.PackedHermitianQStore) and s2.is_packed is False
            assert s1.shape == shape and s2.shape == shape
        finally:
            s1.release()
            s2.release()

    # DeviceQStore(n_q=1)[0] must NOT donate/destroy store.raw
    one = _put_sharded_local(np.ones((1, 4, 4), dtype=np.float64), sh_face)
    d1 = q_store.DeviceQStore(one)
    try:
        v0 = d1[0]
        assert not one.is_deleted()
        np.testing.assert_array_equal(np.asarray(v0), np.ones((4, 4), dtype=np.float64))
        v0.delete()
    finally:
        d1.release()

    # Public zeros_sharded & reshape_lead_axis0 expand/squeeze roundtrip
    sh_xy = NamedSharding(mesh, P(("x", "y"), None))
    sh_exp = NamedSharding(mesh, P(None, ("x", "y"), None))
    z = q_store.zeros_sharded((8, 6), np.float64, sh_xy)
    assert tuple(z.shape) == (8, 6)
    np.testing.assert_array_equal(np.asarray(z), np.zeros((8, 6), dtype=np.float64))
    z_exp = q_store.reshape_lead_axis0(z, sh_exp, expand=True)
    assert tuple(z_exp.shape) == (1, 8, 6)
    z_sq = q_store.reshape_lead_axis0(z_exp, sh_xy, expand=False)
    assert tuple(z_sq.shape) == (8, 6)
    z_sq.delete()


# ---------------------------------------------------------------------------
# 6d. ParkedArraySet across host & forced-disk tiers + agreed error handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_disk", [False, True])
def test_o1_parked_array_set_host_and_disk_roundtrip_and_fault(tmp_path, monkeypatch, force_disk):
    """ParkedArraySet parks heterogeneous sharded arrays, flushes disk with agree=True, and restores exact."""
    from common import collectives as coll, q_sweep

    mesh = _mesh_2x2()
    rng = np.random.default_rng(7030 + int(force_disk))
    a_face_np = (rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))).astype(np.complex128)
    a_row_np = rng.standard_normal((8, 6)).astype(np.float64)
    a_rep_np = rng.standard_normal((5,)).astype(np.float32)

    sh_face = NamedSharding(mesh, P(None, "x", "y"))
    sh_row = NamedSharding(mesh, P(("x", "y"), None))
    sh_rep = NamedSharding(mesh, P())

    a_face = _put_sharded_local(a_face_np, sh_face)
    a_row = _put_sharded_local(a_row_np, sh_row)
    a_rep = _put_sharded_local(a_rep_np, sh_rep)

    agreed: list[tuple[BaseException | None, str]] = []
    orig_agree = coll.agree_io_error
    monkeypatch.setattr(
        coll, "agree_io_error",
        lambda err, *, path, stage: (agreed.append((err, str(stage))), orig_agree(err, path=path, stage=stage))[1],
    )

    parked = q_sweep.ParkedArraySet.park(
        (a_face, a_row, a_rep),
        mesh=mesh,
        live_host_bytes=0.0,
        tag="o1_park",
        force_disk=force_disk,
        scratch_dir=str(tmp_path),
    )
    try:
        assert len(parked) == 3
        expected_tier = "disk" if force_disk else "host"
        assert parked.tier == expected_tier
        if force_disk:
            assert parked.host_bytes == 0.0
            assert sum(1 for _, st in agreed if st == "q_disk_spill.flush") == 3
        else:
            assert parked.host_bytes > 0.0

        # Non-consuming restore preserves parked arrays for a second restore.
        r1 = parked.restore(consume=False)
        try:
            np.testing.assert_array_equal(np.asarray(r1[0]), a_face_np)
            np.testing.assert_array_equal(np.asarray(r1[1]), a_row_np)
            np.testing.assert_array_equal(np.asarray(r1[2]), a_rep_np)
            assert not parked.is_released
        finally:
            for arr in r1:
                arr.delete()

        # On disk tier, simulated peer fault during restore raises agreed error cleanly.
        if force_disk:
            with monkeypatch.context() as mp:
                mp.setattr(
                    coll, "agree_io_error",
                    lambda err, *, path, stage: (_ for _ in ()).throw(
                        RuntimeError(f"GATE io_global_commit: stage={stage}; failing rank=1; OSError: park_eio")
                    ),
                )
                with pytest.raises(RuntimeError, match="park_eio"):
                    parked.restore(consume=False)

        # Consuming restore returns exact arrays and releases all backing stores.
        r2 = parked.restore(consume=True)
        try:
            np.testing.assert_array_equal(np.asarray(r2[0]), a_face_np)
            np.testing.assert_array_equal(np.asarray(r2[1]), a_row_np)
            np.testing.assert_array_equal(np.asarray(r2[2]), a_rep_np)
        finally:
            for arr in r2:
                arr.delete()
        assert parked.is_released and parked.host_bytes == 0.0
    finally:
        parked.release()


# ---------------------------------------------------------------------------
# 6e. P1-4: DiskQStore.get_row_strip_device byte-count & chunked 4D _get_subtile_4d
# ---------------------------------------------------------------------------


def test_o1_p1_4_disk_qstore_row_strip_byte_count_and_chunked_4d_subtile(tmp_path, monkeypatch):
    """get_row_strip_device reads ONLY [r0:r1) bytes from disk; 4D DiskQStore.get_subtile chunks without get_slot_host."""
    from common import collectives as coll, q_store

    mesh = _mesh_2x2()
    sh_row = NamedSharding(mesh, P(None, ("x", "y"), None))
    rng = np.random.default_rng(7040)
    # ExactProduct-like shape: (nq=4, n_mu=16 [n_loc=4 per device], n_G=8)
    ref = (rng.standard_normal((4, 16, 8)) + 1j * rng.standard_normal((4, 16, 8))).astype(np.complex128)

    dev_s = q_store.DeviceQStore(_put_sharded_local(ref, sh_row))
    host_s = q_store.allocate_q_store(ref.shape, ref.dtype, sh_row, tier="host")
    disk_s = q_store.allocate_q_store(ref.shape, ref.dtype, sh_row, tier="disk", scratch_dir=str(tmp_path), tag="o1_strip")
    try:
        host_s.put_device(0, _put_sharded_local(ref, sh_row), delete=True)
        disk_s.put_device(0, _put_sharded_local(ref, sh_row), delete=True)
        disk_s.flush(agree=True)

        read_bytes: list[int] = []
        orig_pread = disk_s.raw._scratch._pread_direct_aware

        def _spy_pread(fd, dst, off, nb, *, stripe_pool=None):
            read_bytes.append(int(nb))
            return orig_pread(fd, dst, off, nb, stripe_pool=stripe_pool)

        monkeypatch.setattr(disk_s.raw._scratch, "_pread_direct_aware", _spy_pread)

        # Read ONLY rows [1:3) (2 of 4 local rows) for q=[1:3) (2 slots)
        exp_dev = dev_s.get_row_strip_device(1, 1, 3, q1=3)
        got_host = host_s.get_row_strip_device(1, 1, 3, q1=3)
        got_disk = disk_s.get_row_strip_device(1, 1, 3, q1=3)
        try:
            assert tuple(got_disk.shape) == (2, 8, 8)  # 2 q * (4 devs * 2 local rows) * 8 G
            np.testing.assert_array_equal(np.asarray(got_host), np.asarray(exp_dev))
            np.testing.assert_array_equal(np.asarray(got_disk), np.asarray(exp_dev))
            # Exact disk bytes read: 2 q * 4 devs * 2 rows * 8 cols * 16 B (50% of 2 full slots!)
            expected_bytes = 2 * 4 * 2 * 8 * np.dtype(np.complex128).itemsize
            assert sum(read_bytes) == expected_bytes, f"Expected exact strip read {expected_bytes} B, got {sum(read_bytes)} B"
        finally:
            exp_dev.delete()
            got_host.delete()
            got_disk.delete()

        # QStoreRowView.get_row_strip_device parity on non-contiguous rows
        read_bytes.clear()
        rv_disk = disk_s.select_rows([3, 0])
        rv_dev = dev_s.select_rows([3, 0])
        got_rv = rv_disk.get_row_strip_device(0, 2, 4, q1=2)
        exp_rv = rv_dev.get_row_strip_device(0, 2, 4, q1=2)
        try:
            np.testing.assert_array_equal(np.asarray(got_rv), np.asarray(exp_rv))
            assert sum(read_bytes) == 2 * 4 * 2 * 8 * np.dtype(np.complex128).itemsize
        finally:
            got_rv.delete()
            exp_rv.delete()
    finally:
        dev_s.release()
        host_s.release()
        disk_s.release()

    # Chunked 4D DiskQStore._get_subtile_4d: NEVER calls full-slot get_slot_host even under tiny stage cap!
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    ref4 = rng.standard_normal((3, 2, 8, 8)).astype(np.float64)
    dev4 = q_store.DeviceQStore(_put_sharded_local(ref4, sh4))
    disk4 = q_store.allocate_q_store(ref4.shape, ref4.dtype, sh4, tier="disk", scratch_dir=str(tmp_path), tag="o1_4d")
    try:
        disk4.put_device(0, _put_sharded_local(ref4, sh4), delete=True)
        disk4.flush(agree=True)
        monkeypatch.setattr(
            disk4.raw, "get_slot_host",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("4D DiskQStore._get_subtile_4d must not call full-slot get_slot_host!")),
        )
        for cpu_flag, cap in ((True, 4096), (False, 128)):
            with monkeypatch.context() as mp:
                mp.setattr(coll, "_is_cpu_devices", lambda _d, _c=cpu_flag: _c)
                mp.setattr(coll, "_pinned_burst_cap", lambda _cap=cap: _cap)
                mp.setattr(disk4.raw, "max_stage_bytes", cap)
                got4 = disk4.get_subtile(1, 2, 1, 3, sh4, q_rows=[2, 0])
                exp4 = dev4.get_subtile(1, 2, 1, 3, sh4, q_rows=[2, 0])
                try:
                    np.testing.assert_array_equal(np.asarray(got4), np.asarray(exp4))
                finally:
                    got4.delete()
                    exp4.delete()
    finally:
        dev4.release()
        disk4.release()


# ---------------------------------------------------------------------------
# 6f. P1-4: stream_q_host_subtile_4d row-slab cache reduces disk reads n_col_slabs x
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cpu_flag", [True, False])
def test_o1_p1_4_stream_q_host_subtile_4d_row_slab_cache(tmp_path, monkeypatch, cpu_flag):
    """Row-slab cache in stream_q_host_subtile_4d reads disk 1x across 4 column slabs and frees on last slab."""
    from common import collectives as coll
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(7050 + int(cpu_flag))
    # Global (2, 8, 16) -> local (1, 4, 8) per device: 2 row slabs (S_mu=2) x 4 col slabs (S_nu=2)
    ref = rng.standard_normal((2, 8, 16)).astype(np.float64)
    h_ref = coll.spill_to_q_host(_put_sharded_local(ref, sh3), delete=True)

    monkeypatch.setattr(coll, "_is_cpu_devices", lambda _d: cpu_flag)

    with QDiskSpill(ref.shape, ref.dtype, sh3, scratch_dir=str(tmp_path), tag=f"o1_rc_{int(cpu_flag)}") as sp:
        try:
            coll.write_q_host_slice(sp, 0, _put_sharded_local(ref, sh3), delete=True)
            sp.flush(agree=True)

            read_calls: list[int] = []
            orig_pread = sp._scratch._pread_direct_aware

            def _spy_pread(fd, dst, off, nb, *, stripe_pool=None):
                read_calls.append(int(nb))
                return orig_pread(fd, dst, off, nb, stripe_pool=stripe_pool)

            monkeypatch.setattr(sp._scratch, "_pread_direct_aware", _spy_pread)

            # Sweep all 4 column slabs of row slab rs=0: disk must be read ONLY on cs=0!
            for c_idx, cs in enumerate((0, 2, 4, 6)):
                before = len(read_calls)
                got = coll.stream_q_host_subtile_4d(sp, 0, 2, cs, 2, sh4, consume=False)
                exp = coll.stream_q_host_subtile_4d(h_ref, 0, 2, cs, 2, sh4, consume=False)
                try:
                    np.testing.assert_array_equal(np.asarray(got), np.asarray(exp))
                finally:
                    got.delete()
                    exp.delete()
                if c_idx == 0:
                    assert len(read_calls) > before, "first column slab should populate row-slab cache from disk"
                    assert sp._row_slab_cache is not None
                else:
                    assert len(read_calls) == before, f"column slab cs={cs} re-read disk instead of hitting row-slab cache!"
            # Final column slab (c1 == cols_tot) evicted cache immediately!
            assert sp._row_slab_cache is None and sp._row_slab_cache_bytes == 0

            # Moving to next row slab rs=2 without finishing rs=0 still evicts rs=0 before caching rs=2
            t0 = coll.stream_q_host_subtile_4d(sp, 0, 2, 0, 2, sh4, consume=False)
            t0.delete()
            assert sp._row_slab_cache is not None and sp._row_slab_cache[0][1] == 0
            t2 = coll.stream_q_host_subtile_4d(sp, 2, 2, 0, 2, sh4, consume=False)
            t2.delete()
            assert sp._row_slab_cache is not None and sp._row_slab_cache[0][1] == 2
        finally:
            coll.release_host_spill(h_ref)


# ---------------------------------------------------------------------------
# 6g. P0-6: StreamedBank.reset_group() & per-span read-error agreement in reader()
# ---------------------------------------------------------------------------


def test_o1_p0_6_streamed_bank_reset_group_and_per_span_reader_agreement(tmp_path, monkeypatch):
    """reset_group() clears written/digests across multi-group reuse; reader() agrees every span before yielding."""
    from file_io import _slab_io_rank as sir

    mesh = _mesh_2x2()
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    # 2 segments splitting local (4, 4) into two (2, 4) row halves
    segs = (
        (2, 4, ((0, 0, 0, 0, 2, 4),)),
        (2, 4, ((0, 0, 2, 0, 2, 4),)),
    )
    rng = np.random.default_rng(7060)
    seg0 = _put_sharded_local((rng.standard_normal((2, 1, 4, 8)) + 1j * rng.standard_normal((2, 1, 4, 8))).astype(np.complex128), sh4)
    seg1 = _put_sharded_local((rng.standard_normal((2, 1, 4, 8)) + 1j * rng.standard_normal((2, 1, 4, 8))).astype(np.complex128), sh4)

    with sir.StreamedBank(
        mesh, root=str(tmp_path), label="o1_p06", kind="file", n_out=2, q=1, segments=segs, tile=(4, 4),
    ) as bank:
        assert bank.fits
        # Group 1: write both segments, commit, read succeeds.
        bank.put(0, seg0, [(0, 0), (1, 1)])
        bank.put(1, seg1, [(0, 0), (1, 1)])
        bank.commit()
        assert bool(bank.written.all())
        vals = list(bank.reader([(0, 1), (1, 2)]))
        assert len(vals) == 2
        for v in vals:
            v.delete()

        # Group 2: reset_group() clears written bitmask -> omitting segment 1 MUST be caught!
        bank.reset_group()
        assert not bool(bank.written.any())
        bank.put(0, seg0, [(0, 0), (1, 1)])
        bank.commit()
        with pytest.raises(RuntimeError, match="were not all written"):
            list(bank.reader([(0, 1)]))

        # Re-populate both segments, then verify per-span agreement BEFORE yield even with agree=False!
        bank.reset_group()
        bank.put(0, seg0, [(0, 0), (1, 1)])
        bank.put(1, seg1, [(0, 0), (1, 1)])
        bank.commit()

        for ag in (True, False):
            yielded: list[int] = []
            agreed_calls: list[tuple[BaseException | None, str]] = []
            orig_agree = sir.agree_io_error

            def _spy_agree(err, *, path, stage):
                agreed_calls.append((err, str(stage)))
                return orig_agree(err, path=path, stage=stage)

            def _fail_first_start(runs, q_span=None):
                raise OSError(errno.EIO, "span0_read_boom")

            with monkeypatch.context() as mp:
                mp.setattr(sir, "agree_io_error", _spy_agree)
                mp.setattr(bank, "_start", _fail_first_start)
                with pytest.raises(RuntimeError, match="span0_read_boom"):
                    for span_arr in bank.reader([(0, 1), (1, 2)], agree=ag):
                        yielded.append(1)
                        span_arr.delete()
            assert yielded == [], f"reader(agree={ag}) yielded silent zeros before agreeing span 0 error!"
            assert any(isinstance(e, OSError) for e, _ in agreed_calls)

    seg0.delete()
    seg1.delete()


# ---------------------------------------------------------------------------
# 6h. P0-5: ResidentBankPayload late host-capacity GATE & immediate _agree_reads
# ---------------------------------------------------------------------------


def test_o1_p0_5_resident_bank_late_capacity_gate_and_immediate_agree_reads(tmp_path, monkeypatch):
    """Late dataset file->host fallback refuses with GATE streamed_bank_capacity when RAM is insufficient;
    read_slab_packed and read_multi call _agree_reads() immediately inside `with bank:`."""
    from common import gpu_utils
    from file_io import tangential_store as ts

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))

    # A) Late dataset fails file capacity + tight host RAM -> GATE streamed_bank_capacity (no silent OOM!)
    bank = ts.ResidentBankPayload(mesh, carrier=4, label="o1_late", memory_kind="file", root=str(tmp_path))
    try:
        bank.create_dataset("M1", shape=(2, 4, 4), dtype=np.complex128)
        bank.header_json = "{}"  # Simulate post-init state (late line_charge_* creation)

        orig_tier_store = bank._tier_store

        def _fail_file_tier(name, stored, kind):
            st = orig_tier_store(name, stored, kind)
            if kind == "file":
                st.fits = False
            return st

        monkeypatch.setattr(bank, "_tier_store", _fail_file_tier)
        with monkeypatch.context() as mp:
            mp.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 16.0)
            with pytest.raises(RuntimeError, match="GATE streamed_bank_capacity"):
                bank.create_dataset("line_charge_0", shape=(2, 4, 4), dtype=np.complex128)
            assert "line_charge_0" not in bank._fields

        # Sufficient host RAM -> late host fallback succeeds cleanly with RuntimeWarning.
        with monkeypatch.context() as mp:
            mp.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: float(64 << 20))
            with pytest.warns(RuntimeWarning, match="held in host memory"):
                bank.create_dataset("line_charge_0", shape=(2, 4, 4), dtype=np.complex128)
            assert "line_charge_0" in bank._fields
            assert bank._fields["line_charge_0"].kind == "host"
    finally:
        bank.release()

    # B) Immediate _agree_reads() inside `with bank:` on BOTH read_slab_packed and read_multi!
    bank2 = ts.ResidentBankPayload(mesh, carrier=4, label="o1_imm", memory_kind="file", root=str(tmp_path))
    try:
        bank2.create_dataset("M1", shape=(2, 4, 4), dtype=np.complex128)
        bank2.create_dataset("M3", shape=(2, 4, 4), dtype=np.complex128)
        arr = _put_sharded_local(np.ones((2, 4, 4), dtype=np.complex128), sh3)
        bank2.write_slab("M1", arr, offset=(0, 0, 0))
        bank2.write_slab("M3", arr, offset=(0, 0, 0))
        bank2.sync_writes()
        arr.delete()

        # Inside `with bank2:` (_depth == 1), a single-rank read fault MUST raise IMMEDIATELY
        # on read_slab_packed AND on read_multi (never returning silent zeros until __exit__!).
        with monkeypatch.context() as mp:
            mp.setattr(
                bank2._fields["M1"], "check_reads",
                lambda: OSError(errno.EIO, "immediate_read_slab_eio"),
            )
            reached_after_read = False
            with pytest.raises(RuntimeError, match="immediate_read_slab_eio"):
                with bank2:
                    assert bank2._depth == 1
                    _ = bank2.read_slab_packed(
                        "M1", shape=(2, 4, 4), offset=(0, 0, 0),
                        dtype=np.complex128, partition_spec=P(None, "x", "y"),
                    )
                    reached_after_read = True
            assert not reached_after_read, "read_slab_packed must agree immediately inside `with bank:`!"

        bank2._io_err = None
        for s in bank2._fields.values():
            s._io_err = None

        with monkeypatch.context() as mp:
            mp.setattr(
                bank2._fields["M3"], "check_reads",
                lambda: OSError(errno.EIO, "immediate_read_multi_eio"),
            )
            agree_count = [0]
            orig_agree_reads = bank2._agree_reads

            def _spy_agree_reads(**kw):
                agree_count[0] += 1
                return orig_agree_reads(**kw)

            mp.setattr(bank2, "_agree_reads", _spy_agree_reads)
            reached_after_multi = False
            with pytest.raises(RuntimeError, match="immediate_read_multi_eio"):
                with bank2:
                    _ = bank2.read_multi(
                        [
                            dict(name="M1", shape=(2, 4, 4), offset=(0, 0, 0), dtype=np.complex128),
                            dict(name="M3", shape=(2, 4, 4), offset=(0, 0, 0), dtype=np.complex128),
                        ],
                        partition_spec=P(None, "x", "y"),
                    )
                    reached_after_multi = True
            assert not reached_after_multi, "read_multi must agree immediately inside `with bank:`!"
            # 1 immediate agreement for the batch + 1 unconditional __exit__ agreement
            assert agree_count[0] >= 1
    finally:
        bank2._io_err = None
        for s in bank2._fields.values():
            s._io_err = None
        bank2.release()


# ---------------------------------------------------------------------------
# 6i. P2-1 & P2-2: tmp_dir guard, shard bucket pruning, and _HOST_PROMISED ledger
# ---------------------------------------------------------------------------


def test_o1_p2_1_tmp_dir_forwarding_and_shard_bucket_pruning(tmp_path):
    """QDiskSpill forwards tmp_dir into validate_scratch_dir; empty b00/ shard buckets are pruned on close()."""
    from file_io import _rank_local_scratch as rls
    from file_io._disk_spill import QDiskSpill

    # 1) tmp_dir forwarding prevents silent tmpfs fallback when non-tmpfs tmp_dir is configured.
    fake_tmpfs = str(tmp_path / "ram_tmp")
    fake_disk = str(tmp_path / "real_disk")
    os.makedirs(fake_tmpfs, exist_ok=True)
    os.makedirs(fake_disk, exist_ok=True)
    mounts = ((fake_tmpfs, "tmpfs"), (fake_disk, "ext4"), ("/", "ext4"))
    with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
        rls.RankLocalScratchFile(
            scratch_dir=fake_tmpfs, tmp_dir=fake_disk, total_bytes=4096,
            mounts=mounts, collective_close=False,
        )

    # 2) choose_rank_local_scratch_dir respects tmp_dir when requested_dir is None.
    chosen = rls.choose_rank_local_scratch_dir(
        None, 4096, allow_nvme=False, tmp_dir=fake_disk, shard_shared=False,
    )
    assert os.path.abspath(chosen) == os.path.abspath(fake_disk)

    # 3) Empty shard bucket b00/ is pruned on close(); non-empty b01/ is preserved.
    b00 = tmp_path / "b00"
    b00.mkdir()
    with rls.RankLocalScratchFile(
        scratch_dir=str(b00), tag="prune_ok", total_bytes=4096, collective_close=False,
    ) as sc:
        assert sc.ensure_open(record_err=False) is not None
    assert not b00.exists(), "empty shard bucket b00/ should be pruned on close()"

    b01 = tmp_path / "b01"
    b01.mkdir()
    keep = b01 / "other_rank.bin"
    keep.write_bytes(b"live")
    with rls.RankLocalScratchFile(
        scratch_dir=str(b01), tag="prune_keep", total_bytes=4096, collective_close=False,
    ) as sc2:
        assert sc2.ensure_open(record_err=False) is not None
    assert b01.exists() and keep.exists(), "non-empty shard bucket b01/ must be preserved"

    # QDiskSpill accepts tmp_dir cleanly
    mesh = _mesh_1x1()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    with QDiskSpill((2, 4, 4), np.float64, sh3, scratch_dir=None, tmp_dir=fake_disk, tag="o1_td") as sp:
        assert os.path.abspath(sp.scratch_dir).startswith(os.path.abspath(fake_disk))


def test_o1_p2_2_host_promised_ledger_lazy_qhostspill_and_streamed_bank(tmp_path, monkeypatch):
    """_HOST_PROMISED tracks lazy QHostSpill(preallocate=False) & StreamedBank(kind='host') without leaks or drift."""
    from common import collectives as coll, gpu_utils, host_spill as hs
    from file_io._slab_io_rank import StreamedBank

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    base_prom = hs.promised_host_bytes()

    # 1) Lazy QHostSpill(preallocate=False) promises full size, decrements per written slot, zeroes on release.
    qh = coll.allocate_q_host_spill((3, 8, 8), np.complex128, sh3, preallocate=False)
    expected_total = 3 * 8 * 8 * np.dtype(np.complex128).itemsize
    expected_slot = expected_total // 3
    assert hs.promised_host_bytes() == base_prom + expected_total

    # effective_host_bytes_per_process subtracts _HOST_PROMISED
    with monkeypatch.context() as mp:
        mp.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: float(100 << 20))
        eff = hs.effective_host_bytes_per_process(0.9)
        assert eff == pytest.approx(float(100 << 20) - float(base_prom + expected_total))

    # Writing slot 0 decrements exactly 1 slot; overwriting slot 0 does NOT double-decrement!
    sl0 = _put_sharded_local(np.ones((1, 8, 8), dtype=np.complex128), sh3)
    coll.write_q_host_slice(qh, 0, sl0, delete=False)
    assert hs.promised_host_bytes() == base_prom + expected_total - expected_slot
    coll.write_q_host_slice(qh, 0, sl0, delete=True)
    assert hs.promised_host_bytes() == base_prom + expected_total - expected_slot

    # Releasing remaining slots / spill returns cleanly to base_prom (idempotent, zero negative drift)
    coll.release_host_spill(qh)
    coll.release_host_spill(qh)
    assert hs.promised_host_bytes() == base_prom

    # 2) Preallocated QHostSpill(preallocate=True) does NOT add to _HOST_PROMISED (already in MemAvailable)
    qh_pre = coll.allocate_q_host_spill((2, 4, 4), np.float64, sh3, preallocate=True)
    assert hs.promised_host_bytes() == base_prom
    coll.release_host_spill(qh_pre)
    assert hs.promised_host_bytes() == base_prom

    # 3) StreamedBank(kind="host") adds to _HOST_PROMISED, decrements on write, and zeroes on release.
    segs = ((4, 4, ((0, 0, 0, 0, 4, 4),)),)
    carry = _put_sharded_local(np.ones((2, 1, 8, 8), dtype=np.complex128), sh4)
    try:
        with StreamedBank(
            mesh, root=str(tmp_path), label="o1_hp", kind="host", n_out=2, q=1, segments=segs, tile=(4, 4),
        ) as bank:
            bank_total = int(bank.nbytes) * len(bank.stores)
            assert hs.promised_host_bytes() == base_prom + bank_total
            bank.put(0, carry, [(0, 0)])
            assert hs.promised_host_bytes() == base_prom + bank_total // 2
            # Overwriting output 0 must NOT double-decrement!
            bank.put(0, carry, [(0, 0)])
            assert hs.promised_host_bytes() == base_prom + bank_total // 2
        assert hs.promised_host_bytes() == base_prom
    finally:
        carry.delete()

