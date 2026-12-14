"""Wave 29G Lane 1 unit tests: RankLocalScratchFile, SlabIO, and collectives hardening.

Covers all 7 RankLocalScratchFile survival invariants plus QDiskSpill, ZDiskSpill,
StreamedBank, _ContigMultiDatasetWriter, SlabPrefetcher, SlabIO, and collectives.py:
  1. Single-owner rank_local_stripe_policy in commit_state.py + tmpfs/DVS guard.
  2. Crash-proof unlink_on_open=True default + weakref.finalize GC cleanup + shared pools.
  3. Exact pread/pwrite loops (short-return & 0-return OSError -> zero infinite loops).
  4. 2-slot trailing sync_file_range + DONTNEED eviction & bounded WILLNEED cap.
  5. Range-tracked pending reads & writes + sticky worker_err & agree_io_error.
  6. 1-rank exception deadlock immunity across SlabIO, _ContigMultiDatasetWriter,
     AsyncQHostWriter, and StreamedBank.
  7. Collective host_avail_bytes agreement & active contig prefetcher PHDF5 refusal.
  8. QDiskSpill default unlink_on_open, stream_q_host_subtile_4d / row_slab_4d,
     sparse clustered diag RMW, zero-copy from_full, and bounded non-3D streaming.
  9. ZDiskSpill shared-pool tile prefetch, n_batch==1 stripe parallelization, and
     sync sticky error capture.
 10. _ContigMultiDatasetWriter CPU delete=True UAF immunity, can_write_3d_face guard,
     mode='a' prestripe & assert_committed, and native 4D P(None,'x',None,'y') face
     async write + prefetch bit-exact parity.
"""
from __future__ import annotations

import errno
import gc
import os
import threading
import time

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Need >= 4 emulated CPU devices, got {len(devs)}"
    return Mesh(np.asarray(devs[:4]).reshape(shape), ("x", "y"))


# ===========================================================================
# 1. Striping Single Owner + tmpfs / DVS Guards
# ===========================================================================


def test_rank_local_stripe_policy_single_owner_in_commit_state():
    from file_io import _slab_io_contig as contig
    from file_io import commit_state

    assert contig._rank_local_stripe_policy is commit_state.rank_local_stripe_policy
    for nranks, want_sc in [(1, 4), (4, 4), (16, 4), (64, 4), (128, 2), (256, 1), (1024, 1)]:
        sc, ss = commit_state.rank_local_stripe_policy(nranks)
        assert sc == want_sc, (nranks, sc, want_sc)
        assert ss == 4 << 20
        assert sc * min(nranks, 256) <= 256


def test_rank_local_scratch_tmpfs_and_dvs_guard(tmp_path):
    from file_io._rank_local_scratch import (
        RankLocalScratchFile,
        _TMPFS_REFUSE_BYTES,
        validate_scratch_dir,
    )
    from file_io.paths import DVS_COLLECTIVE_LIMIT

    base = str(tmp_path)
    tmpfs_mounts = ((base, "tmpfs"), ("/", "ext4"))
    ramfs_mounts = ((base, "ramfs"), ("/", "ext4"))
    lustre_mounts = ((base, "lustre"), ("/", "ext4"))
    dvs_mounts = ((base, "dvs"), ("/", "ext4"))

    # Small <= 64 MiB (and <= 256 MiB) unit-test spills on tmpfs are allowed.
    assert validate_scratch_dir(base, 64 << 20, mounts=tmpfs_mounts) == base
    assert validate_scratch_dir(base, _TMPFS_REFUSE_BYTES, mounts=tmpfs_mounts) == base

    # Large > 256 MiB spills on tmpfs/ramfs are refused with GATE rank_local_scratch_on_tmpfs.
    with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
        validate_scratch_dir(base, (300 << 20), mounts=tmpfs_mounts)
    with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
        RankLocalScratchFile(
            scratch_dir=base,
            tag="oom_guard",
            total_bytes=(300 << 20),
            mounts=ramfs_mounts,
        )

    # Large spills on Lustre are permitted.
    assert validate_scratch_dir(base, (4 << 30), mounts=lustre_mounts) == base

    # Large > DVS_COLLECTIVE_LIMIT spills on DVS are refused.
    with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_dvs"):
        validate_scratch_dir(base, DVS_COLLECTIVE_LIMIT + 4096, mounts=dvs_mounts)


# ===========================================================================
# 2. Crash-Proof unlink_on_open=True + weakref.finalize + Shared Pools
# ===========================================================================


def test_rank_local_scratch_unlink_on_open_weakref_and_shared_pools(tmp_path):
    from file_io._rank_local_scratch import (
        RankLocalScratchFile,
        _get_shared_hint_exec,
        _get_shared_io_pool,
        _get_shared_stripe_pool,
    )

    # Shared process-wide pools are singletons (zero per-instance pool churn).
    assert _get_shared_stripe_pool() is _get_shared_stripe_pool()
    assert _get_shared_io_pool() is _get_shared_io_pool()
    assert _get_shared_hint_exec() is _get_shared_hint_exec()

    # A) Default unlink_on_open=True leaves zero directory entries while open and working.
    dir_u = tmp_path / "unlinked"
    dir_u.mkdir()
    data = np.arange(512, dtype=np.float64)
    sc = RankLocalScratchFile(
        scratch_dir=str(dir_u),
        tag="uopen",
        total_bytes=data.nbytes,
    )
    fd = sc.ensure_open()
    assert fd is not None
    assert sc.unlinked is True
    assert not os.path.exists(sc.path)
    assert list(dir_u.iterdir()) == []
    sc.write_sync(data, 0)
    out = np.empty_like(data)
    sc.read_sync(out, 0)
    np.testing.assert_array_equal(out, data)
    sc.close()
    with pytest.raises(OSError) as exc_info:
        os.fstat(fd)
    assert exc_info.value.errno == errno.EBADF

    # B) GC without close() triggers weakref.finalize -> closes fd & unlinks file.
    dir_gc = tmp_path / "gc_test"
    dir_gc.mkdir()
    sc_gc = RankLocalScratchFile(
        scratch_dir=str(dir_gc),
        tag="gc_leak",
        total_bytes=4096,
        unlink_on_open=False,
    )
    gc_fd = sc_gc.ensure_open()
    gc_path = sc_gc.path
    assert gc_fd is not None and os.path.exists(gc_path)
    del sc_gc
    gc.collect()
    assert not os.path.exists(gc_path)
    with pytest.raises(OSError) as exc_info2:
        os.fstat(gc_fd)
    assert exc_info2.value.errno == errno.EBADF


# ===========================================================================
# 3. Exact pread/pwrite Loops (Short-Return & 0-Return OSError)
# ===========================================================================


def test_pread_pwrite_exact_short_and_zero_return_raises_oserror(tmp_path, monkeypatch):
    from file_io._rank_local_scratch import pread_exact, pwrite_exact

    p = tmp_path / "exact.bin"
    fd = os.open(str(p), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        src = np.arange(128, dtype=np.int64)
        real_pwrite = os.pwrite
        real_pread = os.pread
        real_preadv = getattr(os, "preadv", None)

        # Short-return pwrite (writes 13 bytes per call) completes bit-exactly.
        w_calls = [0]

        def short_pwrite(f, buf, off):
            w_calls[0] += 1
            mv = memoryview(buf).cast("B")
            return real_pwrite(f, mv[: min(13, len(mv))], off)

        monkeypatch.setattr(os, "pwrite", short_pwrite)
        pwrite_exact(fd, src, 0, src.nbytes)
        assert w_calls[0] > 10

        # Short-return preadv/pread completes bit-exactly.
        r_calls = [0]
        if real_preadv is not None:
            def short_preadv(f, bufs, off):
                r_calls[0] += 1
                mv = memoryview(bufs[0]).cast("B")
                take = min(17, len(mv))
                chunk = real_pread(f, take, off)
                mv[: len(chunk)] = chunk
                return len(chunk)

            monkeypatch.setattr(os, "preadv", short_preadv)
        else:
            def short_pread(f, n, off):
                r_calls[0] += 1
                return real_pread(f, min(17, n), off)

            monkeypatch.setattr(os, "pread", short_pread)

        dst = np.empty_like(src)
        pread_exact(fd, dst, 0, dst.nbytes)
        assert r_calls[0] > 10
        np.testing.assert_array_equal(dst, src)

        # 0-return pwrite MUST raise OSError(EIO), never infinite-loop!
        monkeypatch.setattr(os, "pwrite", lambda f, buf, off: 0)
        with pytest.raises(OSError) as w_err:
            pwrite_exact(fd, src, 0, src.nbytes)
        assert w_err.value.errno == errno.EIO

        # 0-return preadv/pread MUST raise OSError(EIO)!
        if real_preadv is not None:
            monkeypatch.setattr(os, "preadv", lambda f, bufs, off: 0)
        else:
            monkeypatch.setattr(os, "pread", lambda f, n, off: b"")
        with pytest.raises(OSError) as r_err:
            pread_exact(fd, dst, 0, dst.nbytes)
        assert r_err.value.errno == errno.EIO
    finally:
        os.close(fd)


# ===========================================================================
# 4. 2-Slot Trailing sync_file_range + DONTNEED & Bounded WILLNEED
# ===========================================================================


def test_trailing_eviction_2slot_window_and_bounded_willneed(tmp_path, monkeypatch):
    from file_io import _rank_local_scratch as rls

    kicks: list[tuple[int, int]] = []
    evicts: list[tuple[int, int]] = []
    willneeds: list[tuple[int, int]] = []

    monkeypatch.setattr(
        rls, "sync_file_range_kick",
        lambda fd, off, nb: (kicks.append((int(off), int(nb))) or True),
    )
    monkeypatch.setattr(
        rls, "evict_written_range",
        lambda fd, off, nb: evicts.append((int(off), int(nb))),
    )
    monkeypatch.setattr(
        rls, "fadvise_willneed",
        lambda fd, off, nb: willneeds.append((int(off), int(nb))),
    )

    sc = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path),
        tag="trail",
        total_bytes=3 * 4096,
        max_stage_bytes=8192,
    )
    try:
        blk = np.ones(512, dtype=np.float64)  # 4096 B
        sc.write_sync(blk, 0)
        assert kicks == [(0, 4096)]
        assert evicts == []  # strip 0 still in trailing slot

        sc.write_sync(blk, 4096)
        assert kicks == [(0, 4096), (4096, 4096)]
        assert evicts == [(0, 4096)]  # strip 0 evicted while strip 1 kicks

        sc.write_sync(blk, 8192)
        assert evicts == [(0, 4096), (4096, 4096)]

        sc.flush()
        assert evicts == [(0, 4096), (4096, 4096), (8192, 4096)]

        # Bounded WILLNEED strictly capped <= min(max_stage_bytes, 512 MiB).
        sc.advise_willneed([(0, 10 << 30), (4096, 10 << 30)], max_bytes=16384)
        sc.drain_hints()
        assert willneeds
        assert sum(nb for _, nb in willneeds) <= 16384
    finally:
        sc.close()


# ===========================================================================
# 5. Range-Tracked Read/Write Serialization + Sticky Errors
# ===========================================================================


def test_range_tracked_read_write_serialization_and_sticky_error(tmp_path, monkeypatch):
    from file_io import _rank_local_scratch as rls

    sc = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path),
        tag="range_rw",
        total_bytes=16384,
    )
    try:
        init_a = np.full(512, 1.0, dtype=np.float64)  # [0, 4096)
        init_b = np.full(512, 2.0, dtype=np.float64)  # [8192, 12288)
        sc.write_sync(init_a, 0)
        sc.write_sync(init_b, 8192)
        sc.flush()

        # Hold an async read on [0, 4096) open while submitting an overlapping write
        # on [0, 4096); the overlapping write MUST wait for the read to finish first!
        read_started = threading.Event()
        release_read = threading.Event()
        real_pread = rls.pread_exact

        def slow_pread(fd, dst, off, nb):
            if off == 0:
                read_started.set()
                release_read.wait(timeout=5.0)
            return real_pread(fd, dst, off, nb)

        monkeypatch.setattr(rls, "pread_exact", slow_pread)

        read_dst = np.zeros(512, dtype=np.float64)
        rfut = sc.submit_read_segments([(0, read_dst, 4096)])
        assert rfut is not None
        assert read_started.wait(timeout=5.0)

        # Non-overlapping write on [8192, 12288) does NOT block on the read at [0, 4096)!
        new_b = np.full(512, 9.0, dtype=np.float64)
        wfut_b = sc.submit_write_segments([(8192, new_b, 4096)])
        assert wfut_b is not None
        wfut_b.result(timeout=2.0)

        # Overlapping write on [0, 4096) MUST wait for read to complete before overwriting!
        new_a = np.full(512, 7.0, dtype=np.float64)
        overwrite_done = threading.Event()

        def _do_overwrite():
            sc.submit_write_segments([(0, new_a, 4096)])
            overwrite_done.set()

        t_wr = threading.Thread(target=_do_overwrite)
        t_wr.start()
        time.sleep(0.05)
        assert not overwrite_done.is_set(), "Overlapping write must wait for pending read!"
        release_read.set()
        t_wr.join(timeout=5.0)
        assert overwrite_done.is_set()

        # The pending read saw pristine init_a (1.0), NOT torn 7.0!
        sc.finish_read_future(rfut, agree=False, raise_err=True)
        np.testing.assert_array_equal(read_dst, init_a)

        # Subsequent read sees new_a (7.0) after waiting on overlapping write.
        after_a = np.zeros(512, dtype=np.float64)
        sc.read_sync(after_a, 0)
        np.testing.assert_array_equal(after_a, new_a)

        # Sticky error from background write MUST be raised before returning read data.
        monkeypatch.setattr(rls, "pread_exact", real_pread)
        sc.record_err(OSError(errno.ENOSPC, "sticky disk full"))
        with pytest.raises(OSError, match="sticky disk full"):
            sc.read_sync(after_a, 0, agree=False, raise_err=True)
    finally:
        sc.close(suppress_error=True)


# ===========================================================================
# 6. 1-Rank Exception Deadlock Immunity Across All 4 Context Managers
# ===========================================================================


def test_1rank_exception_agree_io_error_immunity_all_context_managers(tmp_path, monkeypatch):
    from common import collectives as coll
    from file_io import _slab_io_rank as srank
    from file_io._slab_io_rank import StreamedBank
    from file_io.commit_state import read_commit_state
    from file_io.slab_io import SlabIO

    mesh = _mesh4((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))

    events: list[tuple[str, str, str]] = []
    orig_agree = coll.agree_io_error
    orig_barrier = coll.barrier

    def spy_agree(exc, *, path="", stage=""):
        events.append(("agree", type(exc).__name__ if exc is not None else "None", str(stage)))
        return orig_agree(exc, path=path, stage=stage)

    def spy_barrier(name):
        events.append(("barrier", "", str(name)))
        return orig_barrier(name)

    monkeypatch.setattr(coll, "agree_io_error", spy_agree)
    monkeypatch.setattr(srank, "agree_io_error", spy_agree)
    monkeypatch.setattr(coll, "barrier", spy_barrier)

    # A) SlabIO with active _contig_writer
    p_sio = str(tmp_path / "sio_err.h5")
    events.clear()
    with pytest.raises(ValueError, match="rank_k_slabio_boom"):
        with SlabIO(p_sio, mode="w", mesh=mesh) as io:
            io.create_dataset("W", shape=(2, 8, 8), dtype=np.complex128, early_alloc=True)
            assert io.prepare_contig_write(("W",)) is True
            io.write_slab(
                "W",
                coll.device_put_process_local(np.ones((1, 8, 8), dtype=np.complex128), sh3),
                offset=(0, 0, 0),
                async_contig=True,
                delete=True,
            )
            events.clear()
            raise ValueError("rank_k_slabio_boom")
    assert any(ev[0] == "agree" and ev[1] == "ValueError" for ev in events), events
    assert not any(ev[0] == "barrier" and "commit" in ev[2] for ev in events), events
    assert read_commit_state(p_sio) == 0

    # B) Standalone _ContigMultiDatasetWriter (__exit__)
    p_cw = str(tmp_path / "cw_err.h5")
    events.clear()
    with pytest.raises(ValueError, match="rank_k_cw_boom"):
        with SlabIO.open_contig_writer(
            p_cw, {"W": ((2, 8, 8), np.complex128)}, mesh=mesh, mode="w", commit_on_close=True,
        ) as cw:
            events.clear()
            raise ValueError("rank_k_cw_boom")
    assert cw._fd is None
    assert any(ev[0] == "agree" and ev[1] == "ValueError" for ev in events), events
    assert read_commit_state(p_cw) == 0

    # C) AsyncQHostWriter with tracked QDiskSpill + close() & GC finalizer
    events.clear()
    with coll.allocate_q_disk_spill(
        (2, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="aqw_err",
    ) as dspill:
        with pytest.raises(ValueError, match="rank_k_aqw_boom"):
            with coll.AsyncQHostWriter() as aqw:
                aqw.submit(
                    dspill,
                    0,
                    coll.device_put_process_local(np.ones((1, 8, 8), dtype=np.complex128), sh3),
                    delete=True,
                )
                events.clear()
                raise ValueError("rank_k_aqw_boom")
    assert any(
        ev[0] == "agree" and ev[1] == "ValueError" and ev[2] == "q_disk_spill.flush"
        for ev in events
    ), events

    aqw_direct = coll.AsyncQHostWriter()
    aqw_direct._enqueue_host_copy([], async_copy=True)
    aqw_direct.close()
    assert aqw_direct._copy_exec is None

    # D) StreamedBank.__exit__
    events.clear()
    segs = ((4, 4, ((0, 0, 0, 0, 4, 4),)),)
    with pytest.raises(ValueError, match="rank_k_bank_boom"):
        with StreamedBank(
            mesh, root=tmp_path, label="err_bank", kind="file",
            n_out=2, q=1, segments=segs, tile=(4, 4),
        ) as bank:
            assert bank.fits is True
            events.clear()
            raise ValueError("rank_k_bank_boom")
    assert any(
        ev[0] == "agree" and ev[1] == "ValueError" and "streamed_bank" in ev[2]
        for ev in events
    ), events


# ===========================================================================
# 7. host_avail_bytes Rank Agreement + Active Contig Prefetcher PHDF5 Refusal
# ===========================================================================


def test_host_avail_bytes_rank_agreement_and_active_prefetcher_refusal(tmp_path, monkeypatch):
    from common import collectives as coll
    from file_io import _slab_io_contig as contig
    from file_io.slab_io import SlabIO

    mesh = _mesh4((2, 2))
    p = str(tmp_path / "agree_avail.h5")
    with SlabIO(p, mode="w", mesh=mesh) as io:
        io.create_dataset("V", shape=(2, 8, 8), dtype=np.complex128, early_alloc=True)
        io.write_slab("V", np.ones((2, 8, 8), dtype=np.complex128))

    # Simulate multi-rank asymmetric host RAM: rank 0 sees 10 GiB, rank 1 sees 1 B.
    # Agreed min MUST be 1.0 B so rank 0 also declines POSIX tier (zero rank split!).
    with SlabIO(p, mode="a", mesh=mesh) as io_a:
        io_a.create_dataset("W", shape=(2, 8, 8), dtype=np.complex128, early_alloc=True)
        with monkeypatch.context() as mp:
            mp.setattr(coll, "process_count", lambda: 2)
            mp.setattr(coll, "mesh_is_emulated", lambda _m: False)
            mp.setattr(
                coll, "all_gather_processes",
                lambda arr: np.asarray([float(arr[0]), 1.0], dtype=np.float64),
            )
            assert contig._agree_host_avail_bytes(10e9, mesh) == 1.0
            assert io_a.prepare_contig_write(("W",), host_avail_bytes=10e9) is False
    pre_info = SlabIO.probe_contiguous(p, "V", mesh=mesh)
    assert pre_info is not None
    with SlabIO(p, mode="r", mesh=mesh) as io_r:
        with monkeypatch.context() as mp:
            mp.setattr(coll, "process_count", lambda: 2)
            mp.setattr(coll, "mesh_is_emulated", lambda _m: False)
            mp.setattr(
                coll, "all_gather_processes",
                lambda arr: np.asarray([float(arr[0]), 1.0], dtype=np.float64),
            )
            mp.setattr(contig, "probe_contiguous_dataset", lambda *_a, **_kw: pre_info)
            pf = io_r.open_prefetch(
                "V",
                partition_spec=P(None, "x", "y"),
                shard_shape=(1, 8, 8),
                dtype=np.complex128,
                host_avail_bytes=10e9,
            )
            assert pf.is_contig is False
            pf.close()

    # Writable SlabIO(mode="a") MUST refuse reopening PHDF5 while contig prefetcher is active!
    with SlabIO(p, mode="a", mesh=mesh) as io_w:
        pf = io_w.open_prefetch(
            "V",
            partition_spec=P(None, "x", "y"),
            shard_shape=(1, 8, 8),
            dtype=np.complex128,
        )
        assert pf.is_contig is True
        with pytest.raises(RuntimeError, match="GATE slab_io_active_contig_prefetcher"):
            io_w.read_slab("V", shape=(2, 8, 8), partition_spec=P(None, "x", "y"))
        with pytest.raises(RuntimeError, match="GATE slab_io_active_contig_prefetcher"):
            io_w.create_dataset("Z2", shape=(2, 4), dtype=np.float64)
        pf.close()
        # Once prefetcher is closed, PHDF5 backend resumes cleanly!
        got = np.asarray(io_w.read_slab("V", shape=(2, 8, 8), partition_spec=P(None, "x", "y")))
        np.testing.assert_array_equal(got, np.ones((2, 8, 8), dtype=np.complex128))


# ===========================================================================
# 8. QDiskSpill: Default unlink, subtile_4d, sparse diag, from_full zero-copy, non-3D cap
# ===========================================================================


def test_qdiskspill_default_unlink_subtile_4d_sparse_diag_and_non3d_cap(tmp_path, monkeypatch):
    from common import collectives as coll
    from file_io import _slab_io_contig as contig

    mesh = _mesh4((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(29)

    # A) Default unlink_on_open=True + stream_q_host_subtile_4d & stream_q_host_row_slab_4d
    dir_q = tmp_path / "q4d"
    dir_q.mkdir()
    nq, n = 3, 12
    arr_np = (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n))).astype(np.complex128)
    arr_dev = coll.device_put_process_local(arr_np, sh3)
    h_ref = coll.spill_to_q_host(arr_dev, delete=False)

    d_spill = coll.spill_to_q_disk(arr_dev, delete=False, scratch_dir=str(dir_q), tag="sub4d", max_stage_bytes=1024)
    try:
        d_spill.flush(agree=True)
        # Default unlink_on_open=True -> zero visible files in scratch dir!
        assert d_spill._unlinked is True
        assert list(dir_q.iterdir()) == []

        # Partial 2D subtile parity vs QHostSpill
        got_sub = np.asarray(coll.stream_q_host_subtile_4d(d_spill, 1, 3, 2, 3, sh4, consume=False))
        ref_sub = np.asarray(coll.stream_q_host_subtile_4d(h_ref, 1, 3, 2, 3, sh4, consume=False))
        np.testing.assert_array_equal(got_sub, ref_sub)

        # Full row slab parity vs QHostSpill (and consume=True closes cleanly with agree=True)
        agree_calls: list[str] = []
        orig_agree = coll.agree_io_error

        def spy_agree(exc, *, path="", stage=""):
            agree_calls.append(str(stage))
            return orig_agree(exc, path=path, stage=stage)

        with monkeypatch.context() as mp:
            mp.setattr(coll, "agree_io_error", spy_agree)
            got_row = np.asarray(coll.stream_q_host_row_slab_4d(d_spill, 1, 4, sh4, consume=True))
        ref_row = np.asarray(coll.stream_q_host_row_slab_4d(h_ref, 1, 4, sh4, consume=False))
        np.testing.assert_array_equal(got_row, ref_row)
        assert d_spill.closed is True
        assert "q_disk_spill.close" in agree_calls
    finally:
        d_spill.close(suppress_error=True)
        coll.release_host_spill(h_ref)

    # B) Zero-copy from_full in finish_read_strip
    with coll.allocate_q_disk_spill((2, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="zcopy") as sp_zc:
        small = (rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8))).astype(np.complex128)
        coll.write_q_host_slice(sp_zc, 0, coll.device_put_process_local(small, sh3), delete=True)
        sp_zc.flush(agree=True)
        sp_zc.prefetch(0)
        assert sp_zc._prefetch_state is not None and sp_zc._prefetch_state[0] == "full"
        full_buf_ref = sp_zc._prefetch_state[3]
        row_b = 4 * 16
        tok0 = sp_zc.submit_read_strip(0, 0, (1, 2, 4))
        assert tok0[0] == "from_full"
        s0 = sp_zc.finish_read_strip(tok0, agree=False, raise_err=True)
        for dev, arr_view in s0.items():
            assert np.shares_memory(arr_view, full_buf_ref[dev]), "from_full should return zero-copy view"
        tok1 = sp_zc.submit_read_strip(0, 2 * row_b, (1, 2, 4))
        s1 = sp_zc.finish_read_strip(tok1, agree=False, raise_err=True)
        assert sp_zc._prefetch_state is None
        assert len(s1) == len(sp_zc.local_devices)

    # C) Sparse clustered diag reads/writes: two sparse elements separated by > 256 KiB gap
    #    MUST NOT read/rewrite the untouched gap!
    sh1 = NamedSharding(Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y")), P(None, "x", "y"))
    nr_sp, nc_sp = 64, 512  # row stride = 8 KiB -> 64 rows = 512 KiB (> 256 KiB gap between row 0 and row 63)
    with coll.allocate_q_disk_spill((1, nr_sp, nc_sp), np.complex128, sh1, scratch_dir=str(tmp_path), tag="spdiag") as sp_d:
        mat = np.zeros((1, nr_sp, nc_sp), dtype=np.complex128)
        mat[0, 0, 3] = 5.0 + 1.0j
        mat[0, 63, 500] = 7.0 - 2.0j
        sp_d.put_async(0, {sp_d.local_devices[0]: mat})
        sp_d.flush(agree=True)

        read_bytes = []
        write_bytes = []
        orig_pr = contig._dispatch_pread_exact
        orig_pw = contig._dispatch_pwrite_exact

        def spy_pr(fd, dst, off, nb):
            read_bytes.append(int(nb))
            return orig_pr(fd, dst, off, nb)

        def spy_pw(fd, src, off, nb):
            write_bytes.append(int(nb))
            return orig_pw(fd, src, off, nb)

        with monkeypatch.context() as mp:
            mp.setattr(contig, "_dispatch_pread_exact", spy_pr)
            mp.setattr(contig, "_dispatch_pwrite_exact", spy_pw)
            r_idx = np.array([63, 0, 0], dtype=np.int64)  # unsorted + duplicate!
            c_idx = np.array([500, 3, 3], dtype=np.int64)
            got_sum = sp_d.read_diag_sum(0, sp_d.local_devices[0], r_idx, c_idx)
            assert got_sum == pytest.approx(5.0 + 5.0 + 7.0, abs=1e-13)
            assert sum(read_bytes) <= 64, f"Sparse diag read must not scan gap, read {sum(read_bytes)} B"

            read_bytes.clear()
            sp_d.add_diag_elements(0, sp_d.local_devices[0], r_idx, c_idx, 2.0 + 0.5j)
            assert sum(read_bytes) <= 64
            assert sum(write_bytes) <= 64

        after = sp_d.get_slot_host(0, agree=False)[sp_d.local_devices[0]]
        assert after[0, 0, 3] == pytest.approx(9.0 + 2.0j)  # added twice!
        assert after[0, 63, 500] == pytest.approx(9.0 - 1.5j)

        # Sticky error checked BEFORE reading in read_diag_sum
        sp_d._worker_err = OSError(errno.EIO, "sticky prior write fail")
        with pytest.raises(OSError, match="sticky prior write fail"):
            sp_d.read_diag_sum(0, sp_d.local_devices[0], r_idx, c_idx)
        sp_d._worker_err = None

    # D) Non-3D 4D QDiskSpill with local_shape[1] == 1 streams bounded strips <= max_stage_bytes!
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    nd_np = (rng.standard_normal((2, 1, 32, 32)) + 1j * rng.standard_normal((2, 1, 32, 32))).astype(np.complex128)
    nd_dev = coll.device_put_process_local(nd_np, sh_4d)
    strip_sizes: list[int] = []
    with coll.allocate_q_disk_spill(
        (2, 1, 32, 32), np.complex128, sh_4d, scratch_dir=str(tmp_path), tag="nd4_cap", max_stage_bytes=4096,
    ) as sp_nd:
        orig_put_strip = sp_nd.put_strip_async

        def spy_put_strip(q_idx, dev, byte_off, host_strip):
            strip_sizes.append(int(np.asarray(host_strip).nbytes))
            return orig_put_strip(q_idx, dev, byte_off, host_strip)

        sp_nd.put_strip_async = spy_put_strip
        coll.write_q_host_slice(sp_nd, 0, nd_dev, delete=True)
        sp_nd.flush(agree=True)
        assert strip_sizes and max(strip_sizes) <= 4096, strip_sizes
        got_nd = np.asarray(coll.restore_q_host_spill(sp_nd, consume=False))
        np.testing.assert_array_equal(got_nd, nd_np)


# ===========================================================================
# 9. ZDiskSpill: Shared Pool, n_batch==1 Large Window Parallelization & Sync Err
# ===========================================================================


def test_zdiskspill_shared_pool_nbatch1_parallel_and_sync_sticky_error(tmp_path, monkeypatch):
    from file_io import _slab_io_contig as contig
    from file_io._slab_io_contig import ZDiskSpill

    devs = [jax.devices()[0]]
    rng = np.random.default_rng(99)
    Q, n_Gt, c, g_tile = 2, 4, 8, 16  # atom_bytes = 8*16*16 = 2048 B, 4-tile win = 8192 B
    data = (rng.standard_normal((Q, n_Gt, c, g_tile)) + 1j * rng.standard_normal((Q, n_Gt, c, g_tile))).astype(
        np.complex128
    )

    # Shrink stripe threshold so n_batch == 1 4-tile window (8192 B) splits into parallel byte-stripes!
    monkeypatch.setattr(contig, "_DEFAULT_STRIPE_BYTES", 2048)
    pread_chunks: list[int] = []
    orig_pr = contig._dispatch_pread_exact

    def spy_pr(fd, dst, off, nb):
        pread_chunks.append(int(nb))
        return orig_pr(fd, dst, off, nb)

    monkeypatch.setattr(contig, "_dispatch_pread_exact", spy_pr)

    with ZDiskSpill(
        n_batch=1, n_Gt=n_Gt, Q=Q, c=c, g_tile=g_tile,
        local_devices=devs, scratch_dir=str(tmp_path), tag="nb1_par",
    ) as zs:
        zs.put_batch_strip_async(0, devs[0], 0, data)
        zs.flush(agree=True)

        pread_chunks.clear()
        with zs.open_tile_prefetcher(max_inflight=2, io_threads=4, coalesce_bytes=16384) as pf:
            for q_i in range(Q):
                tok0 = pf.submit_tile(0, q_idx=q_i)
                for t in range(n_Gt):
                    tok_next = pf.submit_tile(t + 1, q_idx=q_i) if (t + 1 < n_Gt) else None
                    got = pf.get_tile(tok0, agree=True)[devs[0]]
                    np.testing.assert_array_equal(got[0, 0], data[q_i, t])
                    tok0 = tok_next
        # 2 q-windows * 4 stripes of 2048 B each == 8 parallel stripe preads!
        assert len(pread_chunks) == Q * 4, pread_chunks
        assert all(sz == 2048 for sz in pread_chunks)

    # Sync write (async_write=False) captures OSError into sticky worker_err for flush(agree=True).
    with ZDiskSpill(
        n_batch=1, n_Gt=2, Q=1, c=4, g_tile=4,
        local_devices=devs, scratch_dir=str(tmp_path), tag="sync_err", async_write=False,
    ) as zs_sync:
        zs_sync._ensure_open()
        monkeypatch.setattr(
            contig, "_pwrite_parallel",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "sync_write_enospc")),
        )
        # Must NOT raise mid-call; records into sticky worker_err!
        zs_sync.put_batch_strip_async(0, devs[0], 0, np.ones((1, 2, 4, 4), dtype=np.complex128))
        with pytest.raises(RuntimeError, match="sync_write_enospc"):
            zs_sync.flush(agree=True)


# ===========================================================================
# 10. _ContigMultiDatasetWriter: CPU delete=True UAF, can_write_3d_face, mode='a', 4D Face
# ===========================================================================


def test_contig_writer_cpu_delete_uaf_3d_guard_mode_a_and_4d_face_parity(tmp_path, monkeypatch):
    from common import collectives as coll
    from file_io import _slab_io_contig as contig
    from file_io.commit_state import set_commit_state
    from file_io.slab_io import SlabIO

    mesh = _mesh4((2, 2))
    rng = np.random.default_rng(123)

    # A) CPU write_nd_sharded(delete=True, overlap=True) with small strip_bytes -> zero UAF!
    p_uaf = str(tmp_path / "cpu_uaf.h5")
    sh_nd = NamedSharding(mesh, P("x", "y", None))
    nd_ref = (rng.standard_normal((8, 8, 16)) + 1j * rng.standard_normal((8, 8, 16))).astype(np.complex128)
    orig_pw = contig._dispatch_pwrite_exact

    def delayed_pw(fd, src, off, nb):
        time.sleep(0.01)
        return orig_pw(fd, src, off, nb)

    with monkeypatch.context() as mp:
        mp.setattr(contig, "_dispatch_pwrite_exact", delayed_pw)
        with SlabIO.open_contig_writer(
            p_uaf, {"ND": (nd_ref.shape, np.complex128)}, mesh=mesh, mode="w", strip_bytes=512,
        ) as cw:
            nd_arr = coll.device_put_process_local(nd_ref, sh_nd)
            assert cw.write_nd_sharded("ND", nd_arr, delete=True, overlap=True) is True
            assert nd_arr.is_deleted() is True
    with h5py.File(p_uaf, "r") as f:
        np.testing.assert_array_equal(f["ND"][:], nd_ref)

    # B) write_slab checks can_write_3d_face (3D non-P(None,'x','y') does NOT call write_3d_face_1q!)
    p_3g = str(tmp_path / "guard_3d.h5")
    sh_wrong_3d = NamedSharding(mesh, P(None, ("x", "y"), None))
    arr_3d = coll.device_put_process_local(np.ones((1, 8, 8), dtype=np.complex128), sh_wrong_3d)
    with SlabIO.open_contig_writer(
        p_3g, {"M": ((1, 8, 8), np.complex128)}, mesh=mesh, mode="w",
    ) as cw3:
        assert cw3.can_write_3d_face("M", arr_3d) is False
        called_3d = [False]
        cw3.write_3d_face_1q = lambda *_a, **_kw: called_3d.__setitem__(0, True)
        cw3.write_slab("M", arr_3d, offset=(0, 0, 0), delete=True)
        assert called_3d[0] is False

    # C) create_contiguous_datasets_early_alloc(mode='a') prestripes new files & checks assert_committed
    prestripe_calls = []
    orig_prestripe = contig.prestripe_new_file
    with monkeypatch.context() as mp:
        mp.setattr(
            contig, "prestripe_new_file",
            lambda path, **kw: (prestripe_calls.append((str(path), kw)), orig_prestripe(path, **kw))[1],
        )
        p_new_a = str(tmp_path / "new_mode_a.h5")
        contig.create_contiguous_datasets_early_alloc(
            p_new_a, {"A": ((2, 4), np.float64)}, mesh=mesh, mode="a",
        )
        assert any(os.path.abspath(c[0]) == os.path.abspath(p_new_a) for c in prestripe_calls)

    p_uncomm = str(tmp_path / "uncommitted.h5")
    with h5py.File(p_uncomm, "w") as f:
        set_commit_state(f, False)
    with pytest.raises(ValueError, match="GATE io_global_commit"):
        contig.create_contiguous_datasets_early_alloc(
            p_uncomm, {"A": ((2, 4), np.float64)}, mesh=mesh, mode="a", require_committed=True,
        )

    # D) Native 4D (K, B, S, mu) P(None, 'x', None, 'y') face async write + SlabPrefetcher face4d parity
    #    (covers padded B_pad > B_l, odd b_loc not divisible by py, and padded mu_pad > mu_l!)
    p_4d = str(tmp_path / "psi_4d_face.h5")
    K, B_l, S, mu_l = 3, 5, 2, 10
    B_pad, mu_pad = 6, 12  # px=2 -> b_loc=3 (odd vs py=2!), py=2 -> mu_pad % 2 == 0
    sh_4face = NamedSharding(mesh, P(None, "x", None, "y"))
    psi_logical = (rng.standard_normal((K, B_l, S, mu_l)) + 1j * rng.standard_normal((K, B_l, S, mu_l))).astype(
        np.complex128
    )
    psi_padded = np.zeros((K, B_pad, S, mu_pad), dtype=np.complex128)
    psi_padded[:, :B_l, :, :mu_l] = psi_logical

    with SlabIO(p_4d, mode="w", mesh=mesh, expected_bytes=psi_logical.nbytes) as io4:
        io4.create_dataset("psi_parent_y", shape=(K, B_l, S, mu_l), dtype=np.complex128, early_alloc=True)
        assert io4.prepare_contig_write(("psi_parent_y",), strip_bytes=1024) is True
        psi_dev = coll.device_put_process_local(psi_padded, sh_4face)
        assert io4._contig_writer.can_write_4d_face(
            "psi_parent_y", psi_dev, valid_shape=(K, B_l, S, mu_l),
        ) is True
        io4.write_slab(
            "psi_parent_y",
            psi_dev,
            offset=(0, 0, 0, 0),
            valid_shape=(K, B_l, S, mu_l),
            async_contig=True,
            delete=True,
        )

    with h5py.File(p_4d, "r") as f:
        np.testing.assert_array_equal(f["psi_parent_y"][:], psi_logical)

    # Read back 1-k at a time via SlabPrefetcher face4d mode with lookahead + tiny strips!
    with SlabIO(p_4d, mode="r", mesh=mesh) as rio4:
        with rio4.open_prefetch(
            "psi_parent_y",
            partition_spec=P(None, "x", None, "y"),
            shard_shape=(1, B_pad, S, mu_pad),
            dtype=np.complex128,
            strip_bytes=1024,
        ) as pf4:
            assert pf4.is_contig is True
            assert pf4._mode == "face4d"
            tok = pf4.submit(offset=(0, 0, 0, 0), valid_shape=(1, B_l, S, mu_l))
            for k in range(K):
                tok_next = (
                    pf4.submit(offset=(k + 1, 0, 0, 0), valid_shape=(1, B_l, S, mu_l))
                    if (k + 1 < K)
                    else None
                )
                got_k = np.asarray(pf4.get(tok))
                assert got_k.shape == (1, B_pad, S, mu_pad)
                np.testing.assert_array_equal(got_k[0, :B_l, :, :mu_l], psi_logical[k])
                np.testing.assert_array_equal(got_k[0, B_l:, :, :], 0.0)
                np.testing.assert_array_equal(got_k[0, :, :, mu_l:], 0.0)
                tok = tok_next
            assert pf4.served_from_prefetch == K
