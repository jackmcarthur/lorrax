"""Unit tests for Wave 38 I/O engines & async spill hardening fixes (P0-1..P0-8, P1-2..P1-8)."""
from __future__ import annotations

import ctypes
import errno
import os
import threading
import types

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh_1x1() -> Mesh:
    jax.config.update("jax_enable_x64", True)
    dev = jax.devices("cpu")[0]
    return Mesh(np.array([[dev]]), ("x", "y"))


# ---------------------------------------------------------------------------
# P0-1: evict_written_range rc != 0 handling & qp_wfn non-rank-0 flush
# ---------------------------------------------------------------------------


def test_p0_1_evict_written_range_checks_sync_file_range_rc_and_falls_back(tmp_path, monkeypatch):
    """evict_written_range must propagate ENOSPC/EIO from sync_file_range and fall back to fdatasync."""
    from file_io import _rank_local_scratch as rls

    fpath = tmp_path / "p01_evict.bin"
    fd = os.open(str(fpath), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.pwrite(fd, b"x" * 4096, 0)
        dontneeds: list[tuple[int, int]] = []
        monkeypatch.setattr(rls, "_LIBC_INIT", True)
        monkeypatch.setattr(
            rls, "_dispatch_fadvise_dontneed",
            lambda _fd, off, nb: dontneeds.append((int(off), int(nb))),
        )

        # Case A: sync_file_range returns -1 with ENOSPC -> raise OSError(ENOSPC), skip DONTNEED.
        def _sfr_enospc(*_args):
            ctypes.set_errno(errno.ENOSPC)
            return -1

        monkeypatch.setattr(rls, "_LIBC_SYNC_FILE_RANGE", _sfr_enospc)
        with pytest.raises(OSError) as exc_info:
            rls.evict_written_range(fd, 0, 4096)
        assert exc_info.value.errno == errno.ENOSPC
        assert dontneeds == []

        # Case B: sync_file_range returns -1 with ENOSYS -> falls back to fdatasync; succeeds -> DONTNEED.
        fdatasync_calls: list[int] = []

        def _sfr_enosys(*_args):
            ctypes.set_errno(errno.ENOSYS)
            return -1

        monkeypatch.setattr(rls, "_LIBC_SYNC_FILE_RANGE", _sfr_enosys)
        monkeypatch.setattr(os, "fdatasync", lambda f: fdatasync_calls.append(int(f)))
        rls.evict_written_range(fd, 0, 4096)
        assert fdatasync_calls == [fd]
        assert dontneeds == [(0, 4096)]

        # Case C: fallback fdatasync fails with EIO -> raises OSError(EIO), no DONTNEED.
        dontneeds.clear()

        def _fdatasync_eio(_f):
            raise OSError(errno.EIO, "disk_writeback_failed")

        monkeypatch.setattr(os, "fdatasync", _fdatasync_eio)
        with pytest.raises(OSError) as exc_eio:
            rls.evict_written_range(fd, 0, 4096)
        assert exc_eio.value.errno == errno.EIO
        assert dontneeds == []
    finally:
        os.close(fd)


def test_p0_1_qp_wfn_copy_inactive_flushes_nonzero_ranks_before_fsync(tmp_path, monkeypatch):
    """_copy_inactive_band_strips must flush written ranges on every rank before rank-0 fsync."""
    from common import collectives as coll
    from file_io import _slab_io_contig as contig
    from file_io import qp_wfn
    from file_io.commit_state import set_commit_state

    mesh = _mesh_1x1()
    src_path = str(tmp_path / "src_wfn.h5")
    dst_path = str(tmp_path / "dst_wfn.h5")
    shape = (4, 1, 8, 2)
    rng = np.random.default_rng(3801)
    src_data = rng.standard_normal(shape)

    for p, committed, fill in ((src_path, True, src_data), (dst_path, False, np.zeros(shape))):
        with h5py.File(p, "w") as f:
            grp = f.create_group("wfns")
            ds = grp.create_dataset("coeffs", shape=shape, dtype=np.float64)
            ds[:] = fill
            set_commit_state(f, committed)

    events: list[str] = []
    orig_flush = contig.SlabContigHandle.flush_writes
    orig_fsync = contig.SlabContigHandle.fsync
    orig_agree = coll.agree_io_error

    def _spy_flush(self, *, evict: bool = False):
        events.append(f"flush:{evict}")
        return orig_flush(self, evict=evict)

    def _spy_fsync(self):
        events.append("fsync")
        return orig_fsync(self)

    def _spy_agree(err, *, path, stage):
        events.append(f"agree:{stage}")
        return orig_agree(err, path=path, stage=stage)

    monkeypatch.setattr(contig.SlabContigHandle, "flush_writes", _spy_flush)
    monkeypatch.setattr(contig.SlabContigHandle, "fsync", _spy_fsync)
    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

    qp_wfn._copy_inactive_band_strips(
        src_path,
        dst_path,
        mesh=mesh,
        band_ranges=[(0, 2), (3, 4)],
        nbands=4,
        nspinor=1,
        ngktot=8,
    )

    assert "flush:True" in events
    assert "fsync" in events
    assert events.index("flush:True") < events.index("agree:qp_wfn.copy_inactive_bands")
    assert events.index("agree:qp_wfn.copy_inactive_bands") < events.index("fsync")
    assert "agree:qp_wfn.copy_inactive_bands.fsync" in events
    with h5py.File(dst_path, "r") as f:
        np.testing.assert_allclose(f["wfns/coeffs"][0:2], src_data[0:2], atol=0.0)
        np.testing.assert_allclose(f["wfns/coeffs"][3:4], src_data[3:4], atol=0.0)
        np.testing.assert_allclose(f["wfns/coeffs"][2:3], 0.0, atol=0.0)


# ---------------------------------------------------------------------------
# P0-2: QDiskSpillRowView under consume=True agrees errors without closing backing
# ---------------------------------------------------------------------------


def test_p0_2_qdiskspill_row_view_consume_agrees_errors_without_closing_backing(tmp_path, monkeypatch):
    """_run_disk_read_boundary(consume=True) and row_view.close() must agree errors on backing."""
    from common import collectives as coll
    from common import host_spill as hs
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    sh = NamedSharding(mesh, P(None, "x", "y"))
    sp = QDiskSpill((3, 4, 4), np.complex128, sh, scratch_dir=str(tmp_path), tag="p02_rv")
    try:
        for q in range(3):
            sp.put_async(q, {dev0: np.full((1, 4, 4), q + 1.0, dtype=np.complex128)})
        sp.flush(agree=False)

        rv = hs.view_q_spill_rows(sp, [0, 2])
        assert isinstance(rv, hs.QDiskSpillRowView)

        agreed_stages: list[tuple[str, BaseException | None]] = []
        orig_agree = coll.agree_io_error

        def _spy_agree(err, *, path, stage):
            agreed_stages.append((str(stage), err))
            return orig_agree(err, path=path, stage=stage)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

        # 1) Clean _run_disk_read_boundary(..., consume=True) agrees and keeps backing open.
        got = hs._run_disk_read_boundary(rv, "restore", "q_disk_spill.restore", lambda: "ok", consume=True)
        assert got == "ok"
        assert sp.closed is False
        assert any(st == "q_disk_spill.restore" and err is None for st, err in agreed_stages)

        # 2) Sticky worker_err on backing MUST be surfaced under consume=True without closing backing.
        agreed_stages.clear()
        sp._scratch.record_err(OSError(errno.EIO, "row_view_eio_boom"))
        with pytest.raises(RuntimeError, match="row_view_eio_boom"):
            hs._run_disk_read_boundary(rv, "restore", "q_disk_spill.restore", lambda: "ok", consume=True)
        assert sp.closed is False
        assert len(agreed_stages) == 1
        assert isinstance(agreed_stages[0][1], OSError)

        # 3) Direct row_view.close(agree=True) agrees errors without closing backing.
        agreed_stages.clear()
        sp._scratch.record_err(OSError(errno.EIO, "row_view_close_boom"))
        with pytest.raises(RuntimeError, match="row_view_close_boom"):
            rv.close(agree=True, suppress_error=False, stage="close")
        assert sp.closed is False
        assert len(agreed_stages) == 1
    finally:
        sp.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# P0-3: DiskQStore._put_subtile_host_slots unconditional agreement
# ---------------------------------------------------------------------------


def test_p0_3_disk_q_store_put_subtile_unconditional_agreement(tmp_path, monkeypatch):
    """_put_subtile_host_slots must call check_errors(agree=True) even when slot is invalid and worker_err is None."""
    from common import collectives as coll
    from common.q_store import DiskQStore
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_1x1()
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    sp = QDiskSpill((2, 2, 4, 4), np.complex128, sh4, scratch_dir=str(tmp_path), tag="p03_qs")
    try:
        store = DiskQStore(sp, mesh_xy=mesh)
        assert sp.slot_valid(0) is False
        assert sp.worker_err is None

        agreed: list[tuple[str, BaseException | None]] = []
        orig_agree = coll.agree_io_error

        def _spy_agree(err, *, path, stage):
            agreed.append((str(stage), err))
            return orig_agree(err, path=path, stage=stage)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

        sub = jax.device_put(np.ones((1, 2, 2, 2), dtype=np.complex128), sh4)
        store._put_subtile_host_slots(0, 0, 0, sub, delete=True, rlo=0, rhi=2, clo=0, chi=2, agree=True)
        assert any(st == "q_disk_spill.read" for st, _ in agreed), (
            f"Expected unconditional q_disk_spill.read agreement on invalid slot; got {agreed}"
        )
    finally:
        sp.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# P0-4: QDiskSpill / ZDiskSpill close() drains scratch workers BEFORE release
# ---------------------------------------------------------------------------


def test_p0_4_qdiskspill_and_zdiskspill_close_drains_before_release(tmp_path, monkeypatch):
    """RankLocalScratchMixin._drain_io_workers drains scratch writes BEFORE _release_io_resources."""
    from file_io import _rank_local_scratch as rls
    from file_io._disk_spill import QDiskSpill, ZDiskSpill

    assert rls.RankLocalScratchMixin.close is rls.CollectiveIOGuard.close
    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    sh = NamedSharding(mesh, P(None, "x", "y"))

    # 1) QDiskSpill: gated in-flight async write must complete BEFORE _release_io_resources runs.
    sp = QDiskSpill((2, 8, 8), np.complex128, sh, scratch_dir=str(tmp_path), tag="p04_q")
    events: list[str] = []
    entered = threading.Event()
    allow = threading.Event()
    orig_pwrite = sp._scratch._pwrite_direct_aware
    orig_drain = sp._scratch._drain_io_workers
    orig_rel = sp._release_io_resources

    def _gated_pwrite(*a, **kw):
        entered.set()
        assert allow.wait(timeout=5.0)
        res = orig_pwrite(*a, **kw)
        events.append("worker_finished")
        return res

    def _spy_drain():
        events.append("scratch_drain_start")
        allow.set()
        res = orig_drain()
        events.append("scratch_drain_end")
        return res

    def _spy_rel():
        events.append("release_resources")
        return orig_rel()

    monkeypatch.setattr(sp._scratch, "_pwrite_direct_aware", _gated_pwrite)
    monkeypatch.setattr(sp._scratch, "_drain_io_workers", _spy_drain)
    monkeypatch.setattr(sp, "_release_io_resources", _spy_rel)

    sp.put_async(0, {dev0: np.ones((1, 8, 8), dtype=np.complex128)})
    assert entered.wait(timeout=5.0)
    sp.close(agree=False)
    assert events.index("worker_finished") < events.index("release_resources")
    assert events.index("scratch_drain_end") < events.index("release_resources")
    # Idempotent double close
    sp.close(agree=False)

    # 2) ZDiskSpill: scratch drain also runs BEFORE _release_io_resources.
    zs = ZDiskSpill(
        n_batch=2, n_Gt=2, Q=1, c=4, g_tile=4,
        local_devices=[dev0], scratch_dir=str(tmp_path), tag="p04_z", async_write=True,
    )
    z_events: list[str] = []
    orig_z_drain = zs._scratch._drain_io_workers
    orig_z_rel = zs._release_io_resources
    monkeypatch.setattr(zs._scratch, "_drain_io_workers", lambda: (z_events.append("z_scratch_drain"), orig_z_drain())[1])
    monkeypatch.setattr(zs, "_release_io_resources", lambda: (z_events.append("z_release_resources"), orig_z_rel())[1])
    zs.put_batch_strip_async(0, dev0, 0, np.ones((1, 2, 4, 4), dtype=np.complex128))
    zs.close(agree=False)
    assert z_events.index("z_scratch_drain") < z_events.index("z_release_resources")
    zs.close(agree=False)


# ---------------------------------------------------------------------------
# P0-5: MemoryPoleSource zero-collective loop & wrapper sync
# ---------------------------------------------------------------------------


def test_p0_5_memory_pole_source_zero_collective_loop_and_wrapper_sync(tmp_path, monkeypatch):
    """MemoryPoleSource.__init__ avoids mid-loop collectives; _read_staged_fields & release sync mutated wrappers."""
    from common import collectives as coll
    from file_io._disk_spill import QDiskSpill
    from gw.mpa import sigma_pole_source as sps

    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    sh3 = NamedSharding(mesh, P(None, "x", "y"))

    def _make_pole_spills(tag_pfx: str, om_val: float, b_val: complex):
        om = QDiskSpill((2, 4, 4), np.float64, sh3, scratch_dir=str(tmp_path), tag=f"{tag_pfx}_om")
        b = QDiskSpill((2, 4, 4), np.complex128, sh3, scratch_dir=str(tmp_path), tag=f"{tag_pfx}_b")
        for q in range(2):
            om.put_async(q, {dev0: np.full((1, 4, 4), om_val + q, dtype=np.float64)})
            b.put_async(q, {dev0: np.full((1, 4, 4), b_val + q, dtype=np.complex128)})
        om.flush(agree=False)
        b.flush(agree=False)
        return om, b

    # Part A: 1-rank exception on q=0 enters unified finally agreement with ZERO mid-loop q_disk_spill.read.
    om1, b1 = _make_pole_spills("p05a", 1.5, 0.25 + 0.1j)
    agreed_stages: list[tuple[str, BaseException | None]] = []
    orig_agree = coll.agree_io_error

    def _spy_agree(err, *, path, stage):
        agreed_stages.append((str(stage), err))
        return orig_agree(err, path=path, stage=stage)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

    def _boom_chunk(*_a, **_kw):
        raise ValueError("injected_q0_pole_failure")

    with monkeypatch.context() as mp:
        mp.setattr(sps, "_zero_and_validate_pole_chunk", _boom_chunk)
        with pytest.raises(ValueError, match="injected_q0_pole_failure"):
            sps.MemoryPoleSource(
                om1, b1,
                n_mu_logical=4,
                mesh_xy=mesh,
                provenance={"test": "p05a"},
                host_staged=True,
                consume=False,
            )
    stages_only = [s for s, _ in agreed_stages]
    assert "q_disk_spill.read" not in stages_only, f"Mid-loop collective read must not run: {stages_only}"
    assert any(s == "memory_pole_source.init" and isinstance(e, ValueError) for s, e in agreed_stages)
    om1.close(suppress_error=True, agree=False)
    b1.close(suppress_error=True, agree=False)

    # Part B: Mutating src.Omega / src.B syncs _read_staged_fields() and release().
    om_orig, b_orig = _make_pole_spills("p05b_orig", 2.0, 1.0 + 0.0j)
    om_new, b_new = _make_pole_spills("p05b_new", 7.0, 9.0 + 0.0j)
    src = sps.MemoryPoleSource(
        om_orig, b_orig,
        n_mu_logical=4,
        mesh_xy=mesh,
        provenance={"test": "p05b"},
        host_staged=True,
        consume=True,
    )
    try:
        src.Omega = om_new
        src.B = b_new
        om_slab, b_slab, _ = src.read_row_slab(0, 4, include_odd=False, consume=False)
        np.testing.assert_allclose(np.asarray(om_slab)[0, 0], 7.0, atol=0.0)
        np.testing.assert_allclose(np.asarray(b_slab)[0, 0], 9.0, atol=0.0)
        assert src._omega_store.raw is om_new
        assert src._b_store.raw is b_new

        # Replace Omega once more without reading, then release() -> both old store and new raw released!
        om_extra, b_extra = _make_pole_spills("p05b_extra", 3.0, 4.0 + 0.0j)
        src.Omega = om_extra
        src.B = b_extra
        src.release()
        assert om_new.closed is True
        assert b_new.closed is True
        assert om_extra.closed is True
        assert b_extra.closed is True
    finally:
        for sp in (om_orig, b_orig, om_new, b_new):
            if not sp.closed:
                sp.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# P0-6: RankLocalScratchFile init agrees validation & shared Lustre quota probe
# ---------------------------------------------------------------------------


def test_p0_6_scratch_init_agrees_validation_and_shared_lustre_quota(tmp_path, monkeypatch):
    """RankLocalScratchFile.__init__ agrees validate_scratch_dir failures; check_scratch_free_space uses Lustre quota."""
    from common import collectives as coll
    from file_io import _rank_local_scratch as rls
    from file_io import _slab_io_rank as srank

    assert srank._cached_lfs_quota_room is rls._cached_lfs_quota_room

    agreed: list[tuple[str, BaseException | None]] = []
    orig_agree = coll.agree_io_error

    def _spy_agree(err, *, path, stage):
        agreed.append((str(stage), err))
        if err is not None:
            raise RuntimeError(f"GATE io_global_commit: {err}")
        return orig_agree(err, path=path, stage=stage)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

    # Multi-rank init agrees validate_scratch_dir tmpfs failure while preserving original RuntimeError.
    real_tmp = os.path.realpath(str(tmp_path))
    fake_mounts = ((real_tmp, "tmpfs"),)
    with monkeypatch.context() as mp:
        mp.setattr(rls, "_world_size", lambda: 4)
        with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
            rls.RankLocalScratchFile(
                scratch_dir=str(tmp_path),
                tag="p06_tmpfs",
                total_bytes=rls._TMPFS_REFUSE_BYTES + 4096,
                mounts=fake_mounts,
            )
    assert len(agreed) == 1
    assert agreed[0][0] == "rank_local_scratch.init"
    assert isinstance(agreed[0][1], RuntimeError)

    # Explicit agree=False skips collective agreement on init.
    agreed.clear()
    with monkeypatch.context() as mp:
        mp.setattr(rls, "_world_size", lambda: 4)
        with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
            rls.RankLocalScratchFile(
                scratch_dir=str(tmp_path),
                tag="p06_no_agree",
                total_bytes=rls._TMPFS_REFUSE_BYTES + 4096,
                mounts=fake_mounts,
                agree=False,
            )
    assert agreed == []

    # Shared Lustre quota probe honored inside check_scratch_free_space.
    lustre_mounts = ((real_tmp, "lustre"),)
    with monkeypatch.context() as mp:
        mp.setattr(rls, "statvfs_free_bytes", lambda _d: 100 * (1 << 30))  # 100 GiB statvfs free
        mp.setattr(rls.shutil, "which", lambda cmd: "/usr/bin/lfs" if cmd == "lfs" else None)
        mp.setattr(rls, "_cached_lfs_quota_room", lambda _d, _fsid: 1 << 20)  # only 1 MiB Lustre quota
        with pytest.raises(OSError, match="GATE rank_local_scratch_space.*Lustre quota"):
            rls.check_scratch_free_space(str(tmp_path), 4 << 20, mounts=lustre_mounts)


# ---------------------------------------------------------------------------
# P0-7: _ZDiskSpillTilePrefetcher single-agree close inside `with`
# ---------------------------------------------------------------------------


def test_p0_7_zdiskspill_tile_prefetcher_single_agree_on_explicit_close(tmp_path, monkeypatch):
    """Calling pf.close() inside `with zspill.open_tile_prefetcher() as pf:` must emit ONE agree_io."""
    from common import collectives as coll
    from file_io._disk_spill import ZDiskSpill

    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    zs = ZDiskSpill(
        n_batch=2, n_Gt=2, Q=1, c=4, g_tile=4,
        local_devices=[dev0], scratch_dir=str(tmp_path), tag="p07_pf", async_write=False,
    )
    try:
        zs.put_batch_strip_async(0, dev0, 0, np.ones((1, 2, 4, 4), dtype=np.complex128))
        agreed: list[str] = []
        orig_agree = coll.agree_io_error

        def _spy_agree(err, *, path, stage):
            agreed.append(str(stage))
            return orig_agree(err, path=path, stage=stage)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
        with zs.open_tile_prefetcher(agree=False) as pf:
            pf.close(agree=True)
            assert pf._io_agreed_close is True
            # Explicit second close is also a no-op.
            pf.close(agree=True)
        assert agreed == ["z_disk_spill.close_tile_pf"], f"Expected exactly 1 agree_io, got {agreed}"
    finally:
        zs.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# P0-8: _FfiBackend.close(mode="r") agrees _context_error & preserves traceback
# ---------------------------------------------------------------------------


def test_p0_8_ffi_backend_close_mode_r_agrees_context_error_and_preserves_traceback(monkeypatch):
    """_FfiBackend.close in mode='r' must pass _context_error to agree_io_error and preserve local traceback."""
    from common import collectives as coll
    from file_io._slab_io_ffi import _FfiBackend

    def _make_stub_backend(ctx_err):
        be = object.__new__(_FfiBackend)
        be.fh = 1
        be.path = "dummy_read.h5"
        be.mode = "r"
        be._context_error = ctx_err
        be._timing_enabled = False
        be._owner_token = None
        be._deferred_attrs = []
        be._deferred_ds_attrs = []
        be._deferred_slab_writes = []
        be._deferred_slab_bytes = 0
        be._deferred_slab_names = set()
        be._dispatcher = types.SimpleNamespace(pending=0, error=None, close=lambda: None)
        be._drain_pending = lambda: 0
        be._close_file = lambda _fh, timing=False: None
        return be

    seen: list[tuple[BaseException | None, str]] = []

    def _fake_agree(err, *, path, stage):
        seen.append((err, str(stage)))
        if err is not None:
            raise RuntimeError(f"GATE io_global_commit: {err}")

    monkeypatch.setattr(coll, "agree_io_error", _fake_agree)

    # Case 1: Failing rank inside `with SlabIO(..., mode="r"):` agrees error & lets original exception unwind.
    be_fail = _make_stub_backend(ValueError("rank1_mode_r_boom"))
    be_fail.close()
    assert len(seen) == 1
    assert isinstance(seen[0][0], ValueError) and "rank1_mode_r_boom" in str(seen[0][0])
    assert seen[0][1] == "SlabIO.data_close"

    # Case 2: Healthy peer rank (`_context_error=None`) wakes up with GATE io_global_commit when another rank failed.
    def _peer_agree(err, *, path, stage):
        raise RuntimeError("GATE io_global_commit: failing rank=1; ValueError: rank1_mode_r_boom")

    monkeypatch.setattr(coll, "agree_io_error", _peer_agree)
    be_peer = _make_stub_backend(None)
    with pytest.raises(RuntimeError, match="GATE io_global_commit"):
        be_peer.close()


# ---------------------------------------------------------------------------
# P1-2: _coalesce_extents never bridges > 4 MiB gaps & disjoint multi-dataset
# ---------------------------------------------------------------------------


def test_p1_2_coalesce_extents_never_bridges_wide_gaps_and_disjoint_blocks(tmp_path, monkeypatch):
    """_coalesce_extents must never bridge gaps > 4 MiB; submit_host_blocks must not collapse datasets."""
    from file_io import _slab_io_contig as contig
    from file_io.slab_io import SlabIO

    # 1) > 1024 extents separated by 16 MiB (> 4 MiB) MUST NOT be bridged into giant bounding box.
    step_wide = 16 << 20
    wide = [(i * step_wide, i * step_wide + 4096) for i in range(1100)]
    res_wide = contig._coalesce_extents(wide)
    assert len(res_wide) == 1100
    assert all((hi - lo) == 4096 for lo, hi in res_wide)

    # 2) > 1024 extents separated by 1 MiB (<= 4 MiB) coalesce down cleanly to <= 1024.
    step_small = 1 << 20
    narrow = [(i * step_small, i * step_small + 4096) for i in range(1100)]
    res_narrow = contig._coalesce_extents(narrow)
    assert len(res_narrow) <= 1024

    # 3) Multi-dataset submit_host_blocks issues disjoint kicks per dataset (no cross-dataset bounding box).
    mesh = _mesh_1x1()
    kicks: list[tuple[int, int]] = []
    monkeypatch.setattr(contig, "_should_evict_page_cache", lambda **kw: False)
    monkeypatch.setattr(contig, "sync_file_range_kick", lambda fd, off, nb: (kicks.append((int(off), int(nb))) or True))

    p = tmp_path / "p12_multi.h5"
    specs = {
        "ds_a": ((4, 4), np.float64),
        "ds_pad": ((1024, 16), np.float64),  # 128 KiB separator between ds_a and ds_b
        "ds_b": ((4, 4), np.float64),
    }
    with SlabIO.open_contig_writer(str(p), specs, mesh=mesh, mode="w") as w:
        off_a = w.offsets["ds_a"]
        off_b = w.offsets["ds_b"]
        assert abs(off_b - off_a) > 4096
        w.submit_host_blocks(
            [
                ("ds_a", (0, 0), np.ones((4, 4), dtype=np.float64)),
                ("ds_b", (0, 0), np.full((4, 4), 2.0, dtype=np.float64)),
            ],
            overlap=False,
        )
    assert len(kicks) == 2, f"Expected 2 disjoint dataset kicks, got {kicks}"
    assert all(nb == 4 * 4 * 8 for _, nb in kicks), f"Collapsed cross-dataset bounding box: {kicks}"


# ---------------------------------------------------------------------------
# P1-4: open_contig_writer DVS refusal & non-ENOENT unlink error propagation
# ---------------------------------------------------------------------------


def test_p1_4_open_contig_writer_dvs_refusal_and_unlink_error(tmp_path, monkeypatch):
    """open_contig_writer must refuse DVS writes > limit and never swallow non-ENOENT unlink OSError."""
    from file_io import _slab_io_contig as contig
    from file_io import paths as io_paths
    from file_io.slab_io import SlabIO

    mesh = _mesh_1x1()
    p_dvs = tmp_path / "p14_dvs.h5"
    with monkeypatch.context() as mp:
        mp.setattr(io_paths, "dvs_reason", lambda _p, **kw: "mock CFS/DVS mount")
        mp.setattr(io_paths, "DVS_COLLECTIVE_LIMIT", 64)
        with pytest.raises(RuntimeError, match="GATE collective_write_on_dvs"):
            SlabIO.open_contig_writer(
                str(p_dvs), {"arr": ((16, 16), np.float64)}, mesh=mesh, mode="w",
            )
    assert not p_dvs.exists()

    # Non-ENOENT unlink failure in mode="w" must propagate instead of reusing the old inode.
    p_locked = tmp_path / "p14_locked.h5"
    p_locked.write_bytes(b"old_inode")
    orig_unlink = os.unlink

    def _deny_unlink(path):
        if os.fspath(path) == str(p_locked):
            raise PermissionError(errno.EACCES, "cannot unlink", str(path))
        return orig_unlink(path)

    with monkeypatch.context() as mp:
        mp.setattr(os, "unlink", _deny_unlink)
        with pytest.raises((OSError, RuntimeError), match="could not unlink existing file"):
            contig.create_contiguous_datasets_early_alloc(
                str(p_locked), {"arr": ((4, 4), np.float64)}, mesh=mesh, mode="w",
            )


# ---------------------------------------------------------------------------
# P1-5: Shared pool world-size cap rebuild, refcounting & wfn_loader delegation
# ---------------------------------------------------------------------------


def test_p1_5_shared_pools_cap_rebuild_and_refcounting(tmp_path, monkeypatch):
    """Shared Lustre stripe pool tracks capped_stripe_workers while _SHARED_IO_POOL stays fixed at 4 threads."""
    from file_io import _rank_local_scratch as rls
    from file_io._disk_spill import ZDiskSpill
    from wfn_loader import loader as wl

    # 1) wfn_loader._contig_io_threads delegates to capped_stripe_workers.
    assert wl._contig_io_threads(64) == 4
    assert wl._contig_io_threads(128) == 2
    assert wl._contig_io_threads(256) == 1

    # 2) Lustre stripe pool rebuilds when _world_size() changes cap (1 -> 256 -> 1),
    #    while _SHARED_IO_POOL stays fixed at 4 threads so read+write SerialLanes never deadlock at P >= 256.
    with monkeypatch.context() as mp:
        mp.setattr(rls, "_world_size", lambda: 1)
        sp1 = rls._get_shared_stripe_pool()
        io1 = rls._get_shared_io_pool()
        assert sp1._max_workers == 4
        assert io1._max_workers == 4

        mp.setattr(rls, "_world_size", lambda: 256)
        sp256 = rls._get_shared_stripe_pool()
        io256 = rls._get_shared_io_pool()
        assert sp256._max_workers == 1 and sp256 is not sp1
        assert io256._max_workers == 4 and io256 is io1

    # After monkeypatch exit (_world_size == 1 again), Lustre stripe pool resizes back to 4.
    assert rls._get_shared_stripe_pool()._max_workers == 4
    assert rls._get_shared_io_pool()._max_workers == 4

    # 3) ZDiskSpill tile prefetcher acquires/releases _STRIPE_POOL_REFS cleanly.
    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    base_refs = int(rls._STRIPE_POOL_REFS)
    zs = ZDiskSpill(
        n_batch=2, n_Gt=2, Q=1, c=4, g_tile=4,
        local_devices=[dev0], scratch_dir=str(tmp_path), tag="p15_z", async_write=False,
    )
    try:
        with zs.open_tile_prefetcher(agree=False) as pf:
            assert int(rls._STRIPE_POOL_REFS) == base_refs + 1
            pf.close(agree=False)
        assert int(rls._STRIPE_POOL_REFS) == base_refs
    finally:
        zs.close(suppress_error=True, agree=False)

    # 4) RankLocalScratchFile.stripe_pool() holds _STRIPE_POOL_REFS until close().
    sc = rls.RankLocalScratchFile(scratch_dir=str(tmp_path), tag="p15_sc", total_bytes=1 << 20, stripe_workers=4)
    try:
        pool = sc.stripe_pool(op_bytes=0)
        assert pool is not None
        assert int(rls._STRIPE_POOL_REFS) == base_refs + 1
    finally:
        sc.close(agree=False)
    assert int(rls._STRIPE_POOL_REFS) == base_refs


# ---------------------------------------------------------------------------
# P1-6: Unified dirty cap, add_diag_elements singleton, reset skips writeback
# ---------------------------------------------------------------------------


def test_p1_6_unified_dirty_cap_diag_singleton_and_reset_skips_writeback(tmp_path, monkeypatch):
    """QDiskSpill shares scratch dirty ledger, accounts singleton diag RMW, and skips writeback on reset."""
    from file_io import _rank_local_scratch as rls
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    sh = NamedSharding(mesh, P(None, "x", "y"))

    evicts: list[tuple[int, int]] = []
    monkeypatch.setattr(rls, "sync_file_range_kick", lambda fd, off, nb: True)
    monkeypatch.setattr(rls, "evict_written_range", lambda fd, off, nb: evicts.append((int(off), int(nb))))

    # 1) Unified dirty cap across put_async (full slot) + put_cols_async (deferred):
    # slot = (1, 16, 8) complex128 = 2048 B; half-cols = 1024 B; set cap = 3072 B.
    with monkeypatch.context() as mp:
        mp.setattr(rls, "_should_evict_page_cache", lambda **kw: False)
        mp.setattr(rls, "_UNEVICTED_DIRTY_CAP_BYTES", 3072)
        sp = QDiskSpill((2, 16, 8), np.complex128, sh, scratch_dir=str(tmp_path), tag="p16_uni")
        try:
            sp.put_async(0, {dev0: np.ones((1, 16, 8), dtype=np.complex128)})
            sp._scratch.drain_all_writes()
            assert sp._unevicted_write_bytes == 2048
            assert evicts == []

            # Adding 1024 B via deferred put_cols_async crosses unified 3072 B cap -> evicts both!
            half = np.ones((16, 4), dtype=np.complex128)
            sp.put_cols_async(1, dev0, 0, half, np.arange(4), np.arange(4))
            sp._scratch.drain_all_writes()
            assert len(evicts) >= 1
            assert sp._unevicted_write_bytes == 0

            # 2) Singleton diagonal RMW (1 element = 16 B) accounts page-aligned dirty footprint!
            evicts.clear()
            mp.setattr(rls, "_UNEVICTED_DIRTY_CAP_BYTES", 8192)
            sp.add_diag_elements(0, dev0, np.array([0]), np.array([0]), 2.0, agree=False)
            assert sp._unevicted_write_bytes == rls._ALIGN_BYTES
            # Second singleton crosses 8192 B cap -> evicts!
            sp.add_diag_elements(1, dev0, np.array([0]), np.array([0]), 3.0, agree=False)
            assert len(evicts) >= 1
            assert sp._unevicted_write_bytes == 0
        finally:
            sp.close(suppress_error=True, agree=False)

    # 3) reset_for_reuse() and RankLocalScratchFile.reset() skip blocking evict_written_range even under pressure!
    evicts.clear()
    with monkeypatch.context() as mp:
        mp.setattr(rls, "_should_evict_page_cache", lambda **kw: True)
        mp.setattr(rls, "_UNEVICTED_DIRTY_CAP_BYTES", 1 << 20)
        sp2 = QDiskSpill((2, 8, 8), np.complex128, sh, scratch_dir=str(tmp_path), tag="p16_rst")
        try:
            # First write sits in the trailing dirty slot (no eviction yet).
            sp2.put_async(0, {dev0: np.ones((1, 8, 8), dtype=np.complex128)})
            sp2._scratch.drain_all_writes()
            assert len(evicts) == 0
            assert sp2._unevicted_write_bytes > 0

            # reset_for_reuse() MUST NOT run blocking evict_written_range right before ftruncate(0)!
            sp2.reset_for_reuse((2, 8, 8), np.complex128, sh, agree=False)
            assert evicts == [], f"reset_for_reuse must not evict right before ftruncate(0); got {evicts}"
            assert sp2._unevicted_write_extents == []
            assert sp2._unevicted_write_bytes == 0
        finally:
            sp2.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# P1-7 & P1-8: SlabContigHandle, ResidentBankPayload, StreamedBank, AsyncQHostWriter
# ---------------------------------------------------------------------------


def test_p1_7_and_p1_8_contig_handle_resident_bank_streamed_bank_and_async_writer(tmp_path, monkeypatch):
    """Verify SlabContigHandle hygiene, ResidentBankPayload drain, StreamedBank error guard, and strip_cap/n_loc."""
    from common import collectives as coll
    from common import host_spill as hs
    from file_io import _slab_io_contig as contig
    from file_io._disk_spill import QDiskSpill
    from file_io._slab_io_rank import StreamedBank
    from file_io.slab_io import SlabIO
    from file_io.tangential_store import ResidentBankPayload

    mesh = _mesh_1x1()

    # A) SlabContigHandle: write eviction, read dontneed, and agree_io_error on close().
    h5_p = str(tmp_path / "p17_handle.h5")
    with h5py.File(h5_p, "w") as f:
        f.create_dataset("arr", data=np.zeros((4, 4), dtype=np.float64))
    flushes: list[tuple[int, int]] = []
    dontneeds: list[tuple[int, int]] = []
    agreed: list[str] = []
    orig_agree = coll.agree_io_error

    with monkeypatch.context() as mp:
        mp.setattr(contig, "_should_evict_page_cache", lambda **kw: False)
        mp.setattr(contig, "sync_file_range_flush", lambda fd, off, nb: flushes.append((int(off), int(nb))))
        mp.setattr(contig, "_dispatch_fadvise_dontneed", lambda fd, off, nb: dontneeds.append((int(off), int(nb))))
        mp.setattr(coll, "agree_io_error", lambda err, *, path, stage: (agreed.append(str(stage)), orig_agree(err, path=path, stage=stage))[1])
        with SlabIO.open_contig_local(h5_p, {"arr": ((4, 4), np.float64)}, mode="a", mesh=mesh) as h:
            assert h is not None
            h.write_block("arr", (0, 0), np.ones((4, 4), dtype=np.float64))
            h.flush_writes(evict=True)
            _ = h.read_block("arr", (0, 0), (4, 4), dontneed=True)
        assert len(flushes) >= 1
        assert len(dontneeds) >= 2
        assert "slab_io.contig_handle.close" in agreed

    # B) ResidentBankPayload: sync_writes() drains _pending and __exit__() surfaces store.current_io_error().
    bank = ResidentBankPayload(mesh, carrier=4, label="p17_rb", memory_kind="host", root=str(tmp_path))
    try:
        bank.create_dataset("W", shape=(2, 4, 4), dtype=np.complex128)
        st = bank._fields["W"]
        bank._pending.add("W")
        st.record_io_error(OSError(errno.EIO, "resident_sync_boom"))
        with pytest.raises((OSError, RuntimeError), match="resident_sync_boom"):
            bank.sync_writes()
        assert "W" not in bank._pending

        # Also check __exit__ drains _pending, surfaces store.current_io_error(),
        # and clears the agreed sub-store error in finally so release() never double-agrees.
        st._io_err = None
        bank._io_err = None
        with pytest.raises((OSError, RuntimeError), match="resident_exit_boom"):
            with bank:
                bank._pending.add("W")
                st.record_io_error(OSError(errno.EIO, "resident_exit_boom"))
        assert st.current_io_error() is None
    finally:
        bank._io_err = None
        for s in bank._fields.values():
            s._io_err = None
        bank.release()

    # C) StreamedBank.put catching (OSError, MemoryError) MUST NOT mark written[o, p] = True.
    sb = StreamedBank(
        mesh, root=str(tmp_path), label="p18_sb", kind="host",
        n_out=2, q=1, segments=((2, 2, ((0, 0, 0, 0, 2, 2),)),), tile=(2, 2),
    )
    try:
        sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
        carry = jax.device_put(np.ones((2, 1, 2, 2), dtype=np.complex128), sh4)
        with monkeypatch.context() as mp:
            import file_io._slab_io_rank as srank_mod
            mp.setattr(srank_mod, "_parallel_copy_2d", lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("oom_host_copy")))
            sb.put(0, carry, [(0, 0), (1, 1)])
        assert isinstance(sb.current_io_error(), MemoryError)
        assert not bool(sb.written[0, 0]) and not bool(sb.written[1, 0])
    finally:
        sb.release(suppress_error=True, agree=False)

    # D) AsyncQHostWriter._submit_strip_chunked divides strip_cap by n_loc on disk spills.
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    dsp = QDiskSpill((2, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="p18_aw")
    try:
        seen_strip_caps: list[int] = []
        arr = jax.device_put(np.ones((1, 8, 8), dtype=np.complex128), sh3)
        fake_shards = [arr.addressable_shards[0], arr.addressable_shards[0]]
        writer = hs.AsyncQHostWriter()
        try:
            with monkeypatch.context() as mp:
                # Return empty task list so we test exact strip_cap calculation for n_loc=2 without writing fake shard[1].
                mp.setattr(hs, "_plan_3d_subtile_tasks", lambda *a: (seen_strip_caps.append(int(a[-1])), [])[1])
                writer._submit_strip_chunked(dsp, 0, arr, fake_shards, cap=1024, delete=False, overlap=True)
            assert seen_strip_caps == [hs._double_buf_strip_cap(1024) // 2]
        finally:
            writer.close(suppress_error=True)
    finally:
        dsp.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# R2A-P0-1: RankLocalScratchFile.flush(agree=True) latches evict_written_range OSError
# ---------------------------------------------------------------------------


def test_r2a_p0_1_scratch_flush_evict_error_latches_and_agrees(tmp_path, monkeypatch):
    """evict_written_range OSError during flush(agree=True) must latch into _io_err, drain hints, and agree."""
    from common import collectives as coll
    from file_io import _rank_local_scratch as rls

    sc = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="r2a_p01", total_bytes=65536, stripe_workers=1,
    )
    try:
        hints_drained: list[bool] = []
        orig_drain_hints = sc.drain_hints
        monkeypatch.setattr(sc, "drain_hints", lambda: (hints_drained.append(True), orig_drain_hints())[1])
        monkeypatch.setattr(rls, "_should_evict_page_cache", lambda **kw: True)
        monkeypatch.setattr(rls, "sync_file_range_kick", lambda *_a: True)

        # Single write sits in trailing dirty slot without triggering immediate eviction.
        sc.write_sync(np.ones(1024, dtype=np.float64), 0, evict=True)
        assert sc._dirty_span is not None

        agreed: list[tuple[str, BaseException | None]] = []
        orig_agree = coll.agree_io_error

        def _spy_agree(err, *, path, stage):
            agreed.append((str(stage), err))
            return orig_agree(err, path=path, stage=stage)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
        monkeypatch.setattr(
            rls, "evict_written_range",
            lambda *_a: (_ for _ in ()).throw(OSError(errno.ENOSPC, "r2a_ost_flush_boom")),
        )

        with pytest.raises(RuntimeError, match="r2a_ost_flush_boom"):
            sc.flush(agree=True, stage="r2a.scratch.flush")

        assert hints_drained == [True], "drain_hints() must still execute after flush_trailing_eviction failure"
        assert len(agreed) == 1
        assert agreed[0][0] == "r2a.scratch.flush"
        assert isinstance(agreed[0][1], OSError) and agreed[0][1].errno == errno.ENOSPC
    finally:
        sc.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# R2A-P0-2: restart_bundle SlabContigHandle single-agree & non-collective close on error
# ---------------------------------------------------------------------------


def test_r2a_p0_2_restart_bundle_contig_single_agree_and_safe_close(tmp_path, monkeypatch):
    """DiskVStaticSource.read_subtile_3d must agree ONCE on read and never collectively close on error."""
    from common import collectives as coll
    from file_io import _slab_io_contig as contig_mod
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import DiskVStaticSource

    mesh = _mesh_1x1()
    h5_path = tmp_path / "r2a_p02_v.h5"
    ref = np.arange(2 * 4 * 4, dtype=np.complex128).reshape(2, 4, 4)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("V_qmunu", data=ref)
        set_commit_state(f, True)

    src = DiskVStaticSource(
        path=str(h5_path), dataset_name="V_qmunu", shape=(2, 4, 4), dtype=np.complex128,
        mesh_xy=mesh, mu_logical=4, n_can=4, disk_rows=np.arange(2, dtype=np.int64),
    )
    sh = NamedSharding(mesh, P(None, "x", "y"))

    # A) Happy path: ZERO slab_io.contig_handle.close double-collective; single open + single read agree.
    seen_stages: list[tuple[str, BaseException | None]] = []
    close_calls: list[dict] = []
    orig_agree = coll.agree_io_error
    orig_close = contig_mod.SlabContigHandle.close

    def _spy_agree(err, *, path, stage):
        seen_stages.append((str(stage), err))
        return orig_agree(err, path=path, stage=stage)

    def _spy_close(self, **kw):
        close_calls.append(dict(kw))
        return orig_close(self, **kw)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
    monkeypatch.setattr(contig_mod.SlabContigHandle, "close", _spy_close)

    out = src.read_subtile_3d(0, 2, 0, 2, sh)
    np.testing.assert_allclose(np.asarray(out), ref[:, :2, :2], atol=0.0)
    out.delete()
    stage_names = [s for s, _ in seen_stages]
    assert "slab_io.contig_handle.close" not in stage_names
    assert stage_names.count("restart.read_subtile_3d.open.V_qmunu") == 1
    assert stage_names.count("restart.read_subtile_3d.read.V_qmunu") == 1
    assert close_calls and close_calls[-1].get("agree") is False and close_calls[-1].get("suppress_error") is True

    # B) Read failure: local close uses agree=False, suppress_error=True; single read agreement surfaces error.
    seen_stages.clear()
    close_calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(
            contig_mod.SlabContigHandle, "read_block",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EIO, "r2a_subtile_read_eio")),
        )
        with pytest.raises(RuntimeError, match="r2a_subtile_read_eio"):
            src.read_subtile_3d(0, 2, 0, 2, sh)
    stage_names_b = [s for s, _ in seen_stages]
    assert "slab_io.contig_handle.close" not in stage_names_b
    assert stage_names_b.count("restart.read_subtile_3d.read.V_qmunu") == 1
    assert close_calls and close_calls[-1].get("agree") is False and close_calls[-1].get("suppress_error") is True

    # C) Open agreement raises on healthy rank: contig closed with agree=False, suppress_error=True (no 2nd agree).
    seen_stages.clear()
    close_calls.clear()

    def _fail_open_agree(err, *, path, stage):
        seen_stages.append((str(stage), err))
        if stage == "restart.read_subtile_3d.open.V_qmunu":
            raise RuntimeError("GATE io_global_commit: peer open failed")
        return orig_agree(err, path=path, stage=stage)

    with monkeypatch.context() as mp:
        mp.setattr(coll, "agree_io_error", _fail_open_agree)
        with pytest.raises(RuntimeError, match="peer open failed"):
            src.read_subtile_3d(0, 2, 0, 2, sh)
    assert [s for s, _ in seen_stages] == [
        "slab_io.contig_handle_open",
        "restart.read_subtile_3d.open.V_qmunu",
    ]
    assert close_calls == [{"agree": False, "suppress_error": True}]


# ---------------------------------------------------------------------------
# R2A-P0-3: Retired pools never shut down synchronously; stripe_pool outside _fd_lock
# ---------------------------------------------------------------------------


def test_r2a_p0_3_pool_retirement_refcount_safe_and_no_fd_lock_inversion(tmp_path, monkeypatch):
    """Cap changes must defer shutdown into _RETIRED_POOLS; stripe_pool must not hold _fd_lock."""
    from file_io import _rank_local_scratch as rls

    assert not hasattr(rls, "_get_shared_io_pool_locked"), "Unused _get_shared_io_pool_locked must be removed"

    # A) Active stripe-pool borrower can still submit work after world-size cap resize.
    with monkeypatch.context() as mp:
        mp.setattr(rls, "_world_size", lambda: 1)
        sp1 = rls.acquire_shared_stripe_pool()
        sp2 = None
        try:
            mp.setattr(rls, "_world_size", lambda: 256)
            sp2 = rls.acquire_shared_stripe_pool()
            assert sp2 is not sp1
            assert sp1 in rls._RETIRED_POOLS
            # Must NOT raise "cannot schedule new futures after shutdown"!
            assert sp1.submit(lambda: 42).result(timeout=5.0) == 42
            assert sp2.submit(lambda: 99).result(timeout=5.0) == 99
        finally:
            if sp2 is not None:
                rls.release_shared_stripe_pool()
            rls.release_shared_stripe_pool()

    # B) SerialLane.submit() from inside a worker thread during a cap change must not self-join deadlock.
    with monkeypatch.context() as mp:
        ws = [1]
        mp.setattr(rls, "_world_size", lambda: ws[0])
        lane_a = rls.SerialLane()
        lane_b = rls.SerialLane()

        def _nested_submit():
            ws[0] = 256
            return lane_b.submit(lambda: "nested_ok").result(timeout=5.0)

        assert lane_a.submit(_nested_submit).result(timeout=5.0) == "nested_ok"
        lane_a.shutdown(wait=True)
        lane_b.shutdown(wait=True)

    # C) RankLocalScratchFile.stripe_pool() must acquire shared pool strictly OUTSIDE self._fd_lock,
    #    from the OST pool on a shared filesystem and from the NVMe pool on node-local scratch.
    orig_acquire = rls.acquire_shared_stripe_pool
    orig_acquire_nvme = rls.acquire_shared_nvme_stripe_pool
    for fstype, expect in (("lustre", "ost"), ("ext4", "nvme")):
        sc = rls.RankLocalScratchFile(
            scratch_dir=str(tmp_path), tag=f"r2a_p03_lock_{fstype}", total_bytes=1 << 20, stripe_workers=4,
            mounts=(("/", fstype),),
        )
        lock_states: list[tuple[str, bool]] = []

        def _spy_acquire():
            lock_states.append(("ost", sc._fd_lock.locked()))
            return orig_acquire()

        def _spy_acquire_nvme(path=None, *, mounts=None):
            lock_states.append(("nvme", sc._fd_lock.locked()))
            return orig_acquire_nvme(path=path, mounts=mounts)

        try:
            with monkeypatch.context() as mp:
                mp.setattr(rls, "_local_ranks_per_node", lambda: 1)
                mp.setattr(rls, "acquire_shared_stripe_pool", _spy_acquire)
                mp.setattr(rls, "acquire_shared_nvme_stripe_pool", _spy_acquire_nvme)
                pool = sc.stripe_pool(op_bytes=0)
                assert pool is not None
            assert lock_states == [(expect, False)], (
                f"stripe pool acquire called while holding _fd_lock: {lock_states}")
        finally:
            sc.close(agree=False)


# ---------------------------------------------------------------------------
# R2A-P0-4 & R2A-P2-19: ResidentBankPayload single agree_io, overlap & __exit__ pending
# ---------------------------------------------------------------------------


def test_r2a_p0_4_and_p2_19_resident_bank_sync_agrees_and_exit_preserves_pending(tmp_path, monkeypatch):
    """sync_writes() agrees once across ranks (never rank-local raise); __exit__ keeps _pending for read_slab."""
    from common import collectives as coll
    from file_io import tangential_store as ts
    from file_io._slab_io_rank import StreamedBank

    mesh = _mesh_1x1()
    bank = ts.ResidentBankPayload(mesh, carrier=4, label="r2a_rb", memory_kind="host", root=str(tmp_path))
    try:
        bank.create_dataset("M1", shape=(2, 4, 4), dtype=np.complex128)
        bank.create_dataset("M3", shape=(2, 4, 4), dtype=np.complex128)

        agreed: list[tuple[str, BaseException | None]] = []
        commits: list[str] = []
        orig_agree = coll.agree_io_error
        orig_commit = StreamedBank.commit

        def _spy_agree(err, *, path, stage):
            agreed.append((str(stage), err))
            return orig_agree(err, path=path, stage=stage)

        def _spy_commit(self):
            commits.append(str(self.label))
            return orig_commit(self)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
        monkeypatch.setattr(StreamedBank, "commit", _spy_commit)

        # A) sync_writes() over 2 pending fields agrees ONCE via resident_bank.sync_writes (0 per-field commits).
        bank._pending.update({"M1", "M3"})
        bank.sync_writes()
        assert bank._pending == set()
        assert commits == [], f"sync_writes must not call per-field StreamedBank.commit: {commits}"
        assert [s for s, _ in agreed] == ["resident_bank.sync_writes"]

        # B) Sticky store error during sync_writes() MUST go through agree_io (never rank-local raise!).
        agreed.clear()
        bank._fields["M1"].record_io_error(OSError(errno.EIO, "r2a_sync_agree_boom"))
        with pytest.raises(RuntimeError, match="r2a_sync_agree_boom"):
            bank.sync_writes()
        assert len(agreed) == 1
        assert agreed[0][0] == "resident_bank.sync_writes"
        assert isinstance(agreed[0][1], OSError)

        # C) P2-19: exiting `with bank:` without sync_writes() preserves _pending so read_slab() commits!
        bank._fields["M1"]._io_err = None
        bank._io_err = None
        agreed.clear()
        commits.clear()
        sh3 = NamedSharding(mesh, P(None, "x", "y"))
        arr = jax.device_put(np.ones((2, 4, 4), dtype=np.complex128), sh3)
        with bank:
            bank.write_slab("M1", arr, offset=(0, 0, 0))
        assert "M1" in bank._pending, "__exit__/_drain_io_workers must keep _pending until eviction/commit"
        val = bank.read_slab(
            "M1", shape=(2, 4, 4), offset=(0, 0, 0),
            dtype=np.complex128, partition_spec=P(None, "x", "y"),
        )
        np.testing.assert_allclose(np.asarray(val), 1.0, atol=0.0)
        val.delete()
        assert "bank_M1" in commits
        assert "M1" not in bank._pending

        # D) _write_bank_payload must NOT call per-field sync_writes() on ResidentBankPayload.
        sync_calls: list[int] = []
        with monkeypatch.context() as mp:
            mp.setattr(bank, "sync_writes", lambda: sync_calls.append(1))
            header = {"bank_shape": {"nq": 2, "d": 4}, "odd_moments": False}
            meta = types.SimpleNamespace(
                mu_basis=types.SimpleNamespace(
                    is_identity=True, n_packed=4, active_mask=None,
                    unpack_operator=lambda a, spec: a,
                )
            )
            prepared = (0, 2, [], [("M1", arr), ("M3", arr)], None, {"moment_written": np.zeros((2, 2), dtype=bool)})
            ts._write_bank_payload(bank, header, meta, prepared)
        assert sync_calls == [], f"_write_bank_payload must preserve cross-field overlap on ResidentBankPayload: {sync_calls}"
        arr.delete()
    finally:
        bank._io_err = None
        for s in bank._fields.values():
            s._io_err = None
        bank.release()


# ---------------------------------------------------------------------------
# R2A-P1-9: open_contig_writer creates parent dir before _assert_shared_directory + math.prod
# ---------------------------------------------------------------------------


def test_r2a_p1_9_open_contig_writer_creates_parent_dir_before_shared_check(tmp_path, monkeypatch):
    """open_contig_writer must create new parent directories before _assert_shared_directory and avoid int64 overflow."""
    from file_io import paths as io_paths
    from file_io import slab_io as sio_mod
    from file_io.slab_io import SlabIO

    mesh = _mesh_1x1()
    new_dir = tmp_path / "r2a_brand_new" / "nested_sub"
    out_p = new_dir / "contig.h5"
    assert not new_dir.exists()

    seen_dir_exists: list[bool] = []
    orig_assert_shared = sio_mod._assert_shared_directory

    def _spy_shared(p: str) -> None:
        seen_dir_exists.append(os.path.isdir(os.path.dirname(p) or "."))
        return orig_assert_shared(p)

    with monkeypatch.context() as mp:
        mp.setattr(sio_mod, "_assert_shared_directory", _spy_shared)
        with SlabIO.open_contig_writer(str(out_p), {"arr": ((4, 4), np.float64)}, mesh=mesh, mode="w"):
            pass
    assert seen_dir_exists == [True], f"Parent dir was not created before _assert_shared_directory: {seen_dir_exists}"
    assert out_p.exists()

    # Huge shape (> int64 max elements) must NOT overflow np.prod when checking DVS_COLLECTIVE_LIMIT.
    p_big = tmp_path / "r2a_huge_dvs.h5"
    with monkeypatch.context() as mp:
        mp.setattr(io_paths, "dvs_reason", lambda _p, **kw: "mock DVS")
        with pytest.raises(RuntimeError, match="GATE collective_write_on_dvs"):
            SlabIO.open_contig_writer(
                str(p_big), {"huge": ((10**7, 10**7, 10**6), np.float64)}, mesh=mesh, mode="w",
            )
    assert not p_big.exists()


# ---------------------------------------------------------------------------
# R2A-P1-10: QDiskSpillRowView idempotent close() / __exit__ (single agree_io)
# ---------------------------------------------------------------------------


def test_r2a_p1_10_qdiskspill_row_view_idempotent_close(tmp_path, monkeypatch):
    """Calling rv.close(agree=True) twice or inside `with rv:` must emit ONE agree_io."""
    from common import collectives as coll
    from common import host_spill as hs
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    sh = NamedSharding(mesh, P(None, "x", "y"))
    sp = QDiskSpill((2, 4, 4), np.complex128, sh, scratch_dir=str(tmp_path), tag="r2a_p110")
    try:
        sp.put_async(0, {dev0: np.ones((1, 4, 4), dtype=np.complex128)})
        sp.flush(agree=False)

        agreed: list[str] = []
        orig_agree = coll.agree_io_error
        monkeypatch.setattr(
            coll, "agree_io_error",
            lambda err, *, path, stage: (agreed.append(str(stage)), orig_agree(err, path=path, stage=stage))[1],
        )
        with hs.view_q_spill_rows(sp, [0]) as rv:
            assert isinstance(rv, hs.QDiskSpillRowView)
            rv.close(agree=True)
            assert rv._io_agreed_close is True
            rv.close(agree=True)
        assert len(agreed) == 1 and "close" in agreed[0], f"Expected exactly 1 close agree_io, got {agreed}"
        assert sp.closed is False
    finally:
        sp.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# R2A-P1-11: SlabContigHandle.write_block(..., evict=False) tracks _unflushed_extents
# ---------------------------------------------------------------------------


def test_r2a_p1_11_contig_handle_write_block_evict_false_tracks_unflushed(tmp_path, monkeypatch):
    """write_block(..., evict=False) must still track _unflushed_extents for flush_writes()/close()."""
    from file_io import _slab_io_contig as contig
    from file_io.slab_io import SlabIO

    mesh = _mesh_1x1()
    h5_p = str(tmp_path / "r2a_p111.h5")
    with h5py.File(h5_p, "w") as f:
        f.create_dataset("arr", data=np.zeros((4, 4), dtype=np.float64))

    kicks: list[tuple[int, int]] = []
    flushes: list[tuple[int, int]] = []
    evicts: list[tuple[int, int]] = []
    dontneeds: list[tuple[int, int]] = []

    with monkeypatch.context() as mp:
        mp.setattr(contig, "_should_evict_page_cache", lambda **kw: False)
        mp.setattr(contig, "sync_file_range_kick", lambda fd, off, nb: (kicks.append((int(off), int(nb))) or True))
        mp.setattr(contig, "sync_file_range_flush", lambda fd, off, nb: flushes.append((int(off), int(nb))))
        mp.setattr(contig, "evict_written_range", lambda fd, off, nb: evicts.append((int(off), int(nb))))
        mp.setattr(contig, "_dispatch_fadvise_dontneed", lambda fd, off, nb: dontneeds.append((int(off), int(nb))))
        with SlabIO.open_contig_local(h5_p, {"arr": ((4, 4), np.float64)}, mode="a", mesh=mesh) as h:
            assert h is not None
            h.write_block("arr", (0, 0), np.ones((2, 4), dtype=np.float64), evict=False)
            assert len(kicks) == 1
            assert len(h._unflushed_extents) == 1
            assert h._unevicted_extents == []
            assert evicts == []
            assert dontneeds == []
            # A subsequent evict=True write under pressure must NOT drop the prior evict=False extent.
            mp.setattr(contig, "_should_evict_page_cache", lambda **kw: True)
            mp.setattr(contig, "_UNEVICTED_DIRTY_CAP_BYTES", 1)
            h.write_block("arr", (2, 0), np.full((2, 4), 2.0, dtype=np.float64), evict=True)
            assert len(evicts) == 1
            assert len(h._unflushed_extents) == 1, "Prior evict=False extent must remain tracked until flushed"
            mp.setattr(contig, "_should_evict_page_cache", lambda **kw: False)
        # close() flushes the remaining evict=False extent via sync_file_range_flush!
        assert len(flushes) == 1
        assert flushes[0][1] == 2 * 4 * 8


# ---------------------------------------------------------------------------
# R2A-P2-20: qp_wfn no redundant barrier & MemoryPoleSource clears agreed _io_err
# ---------------------------------------------------------------------------


def test_r2a_p2_20_qp_wfn_no_redundant_barrier_and_pole_source_clears_agreed_err(tmp_path, monkeypatch):
    """_copy_inactive_band_strips drops redundant barrier; MemoryPoleSource clears latched _io_err after agree."""
    from common import collectives as coll
    from file_io import qp_wfn
    from file_io._disk_spill import QDiskSpill
    from file_io.commit_state import set_commit_state
    from gw.mpa import sigma_pole_source as sps

    mesh = _mesh_1x1()
    # A) qp_wfn._copy_inactive_band_strips must not call barrier() after agree_io_error even at world > 1.
    src_p = str(tmp_path / "r2a_src_wfn.h5")
    dst_p = str(tmp_path / "r2a_dst_wfn.h5")
    shape = (2, 1, 4, 2)
    for p, committed in ((src_p, True), (dst_p, False)):
        with h5py.File(p, "w") as f:
            grp = f.create_group("wfns")
            grp.create_dataset("coeffs", data=np.ones(shape, dtype=np.float64))
            set_commit_state(f, committed)

    barrier_calls: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(coll, "process_rank_world", lambda: (0, 2))
        mp.setattr(coll, "barrier", lambda name="": barrier_calls.append(str(name)))
        mp.setattr(coll, "agree_io_error", lambda err, *, path, stage: (_ for _ in ()).throw(err) if err else None)
        qp_wfn._copy_inactive_band_strips(
            src_p, dst_p, mesh=mesh, band_ranges=[(0, 1)], nbands=2, nspinor=1, ngktot=4,
        )
    assert "qp_wfn.copy_inactive_bands.fsync" not in barrier_calls

    # B) MemoryPoleSource.__init__ clears latched _io_err on disk stores once agreed via agree_io_error.
    dev0 = mesh.local_devices[0]
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    om = QDiskSpill((2, 4, 4), np.float64, sh3, scratch_dir=str(tmp_path), tag="r2a_p220_om")
    b = QDiskSpill((2, 4, 4), np.complex128, sh3, scratch_dir=str(tmp_path), tag="r2a_p220_b")
    try:
        for q in range(2):
            om.put_async(q, {dev0: np.full((1, 4, 4), 1.5 + q, dtype=np.float64)})
            b.put_async(q, {dev0: np.full((1, 4, 4), 0.5 + q, dtype=np.complex128)})
        om.flush(agree=False)
        b.flush(agree=False)

        orig_flush = om.flush

        def _fail_flush(*, agree: bool = False):
            if not agree:
                raise OSError(errno.EIO, "r2a_pole_flush_boom")
            return orig_flush(agree=agree)

        with monkeypatch.context() as mp:
            mp.setattr(om, "flush", _fail_flush)
            with pytest.raises(RuntimeError, match="r2a_pole_flush_boom"):
                sps.MemoryPoleSource(
                    om, b,
                    n_mu_logical=4,
                    mesh_xy=mesh,
                    provenance={"test": "r2a_p220"},
                    host_staged=True,
                    consume=True,
                )
        assert om.current_io_error() is None, "Agreed _io_err must not stay latched on om after memory_pole_source.init"
        assert b.current_io_error() is None
    finally:
        om.close(suppress_error=True, agree=False)
        b.close(suppress_error=True, agree=False)
