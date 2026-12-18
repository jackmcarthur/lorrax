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
