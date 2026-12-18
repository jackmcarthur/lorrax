"""Regression tests for R2-B5a disk spill & rank-local scratch hardening and compression.

Covers:
1. P0-1: Zero cross-rank collectives in ``_resolve_zspill_coalesce_bytes`` and
   ``ZDiskSpill.open_tile_prefetcher(agree=False)``; ``ZStore.open_read_prefetcher``
   forwards ``host_avail_bytes=avail`` and ``agree=False`` (no redundant ``flush(agree=True)``).
2. P0-2:
   - ``QDiskSpill.submit_read_strip`` / ``finish_read_strip`` propagates ``MemoryError``
     before any ``buf_map[dev]`` lookup (never masked as ``KeyError``).
   - ``QDiskSpill.reset_for_reuse`` and ``RankLocalScratchFile.reset`` execute at most
     ONE ``agree_io_error`` collective (down from 3x redundant collectives).
   - 0-byte writes mark ``_slot_valid[q] = True`` across ``put_strip_async``,
     ``put_subtile_async``, and ``put_subtile_batch_async`` when open succeeds
     (while keeping ``False`` when ``ensure_open`` fails).
   - ``ZDiskSpill.put_batch_strip_async(..., async_write=False)`` catches ``BaseException``
     into sticky ``worker_err`` for deadlock-free ``flush(agree=True)`` agreement.
   - Reusable ``plan_nd_strip_shape`` / ``NDStripPlan`` parity across 1D/3D/4D layouts,
     multi-device caps, and ``contiguous_only`` modes.
3. Compression invariants: unified box/cols worker, ``RankLocalScratchMixin`` close
   inheritance, and ``_local_ranks_per_node`` single-rank / multi-rank delegation.
"""
from __future__ import annotations

import errno
from concurrent.futures import Future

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
# 1. P0-1: Zero collectives in _resolve_zspill_coalesce_bytes & open_tile_prefetcher
# ---------------------------------------------------------------------------


def test_p0_1_resolve_zspill_coalesce_and_open_tile_prefetcher_zero_collectives(tmp_path, monkeypatch):
    """_resolve_zspill_coalesce_bytes and open_tile_prefetcher(agree=False) execute ZERO collectives."""
    from common import collectives, gpu_utils
    from file_io import _disk_spill as ds_mod

    MiB, GiB = 1 << 20, 1 << 30
    forbidden_calls: list[str] = []

    def _forbid(name):
        def _fn(*_a, **_kw):
            forbidden_calls.append(name)
            raise AssertionError(f"P0-1 DEADLOCK: collective {name}() called!")
        return _fn

    monkeypatch.setattr(collectives, "all_gather_processes", _forbid("all_gather_processes"))
    monkeypatch.setattr(collectives, "agree_io_error", _forbid("agree_io_error"))
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", _forbid("host_bytes_per_process"))
    monkeypatch.setattr(gpu_utils, "minimum_process_budget_gb", _forbid("minimum_process_budget_gb"))

    # Node 64 GiB across 4 local ranks -> 16 GiB/rank -> 10% = 1.6 GiB -> clamped to 1 GiB
    monkeypatch.setattr(gpu_utils, "get_host_memory_available_bytes", lambda: 64 * GiB)
    monkeypatch.setattr(gpu_utils, "local_ranks_per_node", lambda: 4)
    assert ds_mod._resolve_zspill_coalesce_bytes(256 * MiB, atom_bytes=512 * 1024) == 1 * GiB
    assert forbidden_calls == []

    # Node 16 GiB across 4 local ranks -> 4 GiB/rank -> 10% = 409.6 MiB
    monkeypatch.setattr(gpu_utils, "get_host_memory_available_bytes", lambda: 16 * GiB)
    monkeypatch.setattr(gpu_utils, "local_ranks_per_node", lambda: 4)
    assert ds_mod._resolve_zspill_coalesce_bytes(256 * MiB, atom_bytes=512 * 1024) == int(0.10 * 4 * GiB)
    assert forbidden_calls == []

    # Fallback when local_ranks_per_node() returns None: still 0 collectives
    monkeypatch.setattr(gpu_utils, "local_ranks_per_node", lambda: None)
    got_fallback = ds_mod._resolve_zspill_coalesce_bytes(256 * MiB, atom_bytes=512 * 1024)
    assert got_fallback >= 256 * MiB
    assert forbidden_calls == []

    # End-to-end ZDiskSpill.open_tile_prefetcher(agree=False) with host_avail_bytes=None: 0 collectives
    dev0 = jax.devices("cpu")[0]
    rng = np.random.default_rng(20501)
    ref = (rng.standard_normal((2, 2, 4, 4, 4)) + 1j * rng.standard_normal((2, 2, 4, 4, 4))).astype(np.complex128)
    zs = ds_mod.ZDiskSpill(
        n_batch=2, n_Gt=4, Q=2, c=4, g_tile=4,
        local_devices=[dev0], scratch_dir=str(tmp_path), tag="p01_z",
        async_write=False,
    )
    try:
        for beta in range(2):
            zs.put_batch_strip_async(beta, dev0, 0, ref[beta])
        zs.flush(agree=False)
        pf = zs.open_tile_prefetcher(max_inflight=2, io_threads=2, agree=False)
        try:
            tok = pf.submit_tile(0, q_idx=1)
            got = pf.get_tile(tok, agree=False)[dev0]
            np.testing.assert_array_equal(got[0], ref[:, 1, 0, :, :])
        finally:
            pf.close(agree=False)
        assert forbidden_calls == []
    finally:
        zs.close(agree=False)


def test_p0_1_zstore_open_read_prefetcher_forwards_avail_and_skips_redundant_flush(tmp_path, monkeypatch):
    """ZStore.open_read_prefetcher forwards host_avail_bytes=avail and agree=False (single agree_io_error)."""
    from common import collectives as coll
    from isdf.zstore import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh_1x1()
    q_ax = padded_axis(2, 1, name="q2")
    g_ax = padded_axis(8, 4, name="g8")
    st = ZStore(
        mesh=mesh, q_axis=q_ax, mu_pad=4, g_axis=g_ax, b=4,
        placement="disk", scratch_path=str(tmp_path / "zs_p01.bin"),
    )
    try:
        agree_calls: list[str] = []
        orig_agree = coll.agree_io_error

        def _spy_agree(err, *, path, stage):
            agree_calls.append(str(stage))
            return orig_agree(err, path=path, stage=stage)

        pf_kwargs_seen: list[dict] = []
        orig_open_pf = st._zspill.open_tile_prefetcher

        def _spy_open_pf(**kw):
            pf_kwargs_seen.append(dict(kw))
            return orig_open_pf(**kw)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
        monkeypatch.setattr(st._zspill, "open_tile_prefetcher", _spy_open_pf)

        avail_val = float(16 * (1 << 30))
        active = st.open_read_prefetcher(single_q=True, host_avail_bytes=avail_val)
        assert active is True
        assert len(pf_kwargs_seen) == 1
        assert pf_kwargs_seen[0]["host_avail_bytes"] == avail_val
        assert pf_kwargs_seen[0]["agree"] is False
        # Only ONE agree_io_error (from _wait_async(agree=True)), NOT a redundant 2nd inside open_tile_prefetcher.
        assert len(agree_calls) == 1
        st.close_read_prefetcher()
    finally:
        st.close()


# ---------------------------------------------------------------------------
# 2. P0-2: MemoryError propagation, single-collective reset, 0-byte validity,
#    ZDiskSpill sync BaseException capture, and plan_nd_strip_shape parity
# ---------------------------------------------------------------------------


def test_p0_2_submit_read_strip_memory_error_not_masked_as_key_error(tmp_path, monkeypatch):
    """Allocation MemoryError in submit_read_strip surfaces as MemoryError, never KeyError."""
    from common import collectives as coll, host_spill as hs_mod
    from file_io import _disk_spill as ds_mod

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(20502)
    arr = (rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8))).astype(np.complex128)
    dev_arr = coll.device_put_process_local(arr, sh3)

    with ds_mod.QDiskSpill((2, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="memerr") as sp:
        coll.write_q_host_slice(sp, 0, dev_arr, delete=True)
        sp.flush(agree=True)

        # Case A: np.empty fails on the 2nd local device (partial allocation) -> must raise MemoryError, not KeyError.
        real_empty = np.empty
        calls = {"n": 0}

        def _oom_on_second(shape, *a, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise MemoryError("simulated_host_oom_dev1")
            return real_empty(shape, *a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(ds_mod.np, "empty", _oom_on_second)
            tok = sp.submit_read_strip(0, 0, (1, 2, 4))
            assert isinstance(sp.worker_err, MemoryError)
            with pytest.raises(MemoryError, match="simulated_host_oom_dev1"):
                sp.finish_read_strip(tok, agree=False, raise_err=False)
        sp.worker_err = None

        # Case B: End-to-end _open_disk_strip_reader with np.empty raising MemoryError -> raises MemoryError
        # AND enters agree_io_error with the MemoryError (never masked as KeyError).
        agreed_errs: list[BaseException | None] = []
        orig_agree = coll.agree_io_error

        def _spy_agree(err, *, path, stage):
            agreed_errs.append(err)
            return orig_agree(err, path=path, stage=stage)

        with monkeypatch.context() as mp:
            mp.setattr(coll, "agree_io_error", _spy_agree)
            mp.setattr(ds_mod.np, "empty", lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("strip_oom_e2e")))
            tasks = [(0, 0, 0, (1, 2, 4))]
            with pytest.raises(MemoryError, match="strip_oom_e2e"):
                with hs_mod._open_disk_strip_reader(sp, tasks, stage="test.memerr") as strips:
                    for _meta, buf_map in strips:
                        _ = [buf_map[d] for d in sp.local_devices]
        assert any(isinstance(e, MemoryError) for e in agreed_errs)
        sp.worker_err = None

        # Case C: Positive control — complete buf_map with background OSError still defers when raise_err=False.
        bad_fut: Future = Future()
        bad_fut.set_exception(OSError(errno.EIO, "bg_pread_fail"))
        full_bufs = {d: np.zeros((1, 2, 4), dtype=np.complex128) for d in sp.local_devices}
        out_map = sp.finish_read_strip((bad_fut, full_bufs, None), agree=False, raise_err=False)
        assert set(out_map.keys()) == set(sp.local_devices)
        assert isinstance(sp.worker_err, OSError)
        sp.worker_err = None


def test_p0_2_reset_for_reuse_single_collective(tmp_path, monkeypatch):
    """QDiskSpill.reset_for_reuse and RankLocalScratchFile.reset perform at most ONE agree_io_error."""
    from common import collectives as coll
    from file_io import _disk_spill as ds_mod, _rank_local_scratch as rls

    mesh = _mesh_1x1()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    dev0 = jax.devices()[:1][0]

    agreed: list[tuple[BaseException | None, str]] = []
    orig_agree = coll.agree_io_error

    def _spy_agree(err, *, path, stage):
        agreed.append((err, str(stage)))
        return orig_agree(err, path=path, stage=stage)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

    with ds_mod.QDiskSpill((2, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="rst1") as sp:
        sp.put_async(0, {dev0: np.ones((1, 8, 8), dtype=np.complex128)})
        sp.put_cols_async(
            1, dev0, 0, np.ones((4, 2), dtype=np.complex128),
            np.array([0, 1], dtype=np.int64), np.array([0, 2], dtype=np.int64),
        )
        sp.flush(agree=False)
        sp.prefetch(0)
        assert sp._prefetch_state is not None

        agreed.clear()
        sp.reset_for_reuse((2, 6, 6), np.complex128, sh3)
        assert len(agreed) == 1, f"Expected 1 collective in reset_for_reuse, got {len(agreed)}: {agreed}"
        assert agreed[0] == (None, "q_disk_spill.reset")
        assert sp._prefetch_state is None
        assert not sp._deferred_evict_slots
        assert sp.slot_valid(0) is False

        # agree=False performs 0 collectives
        agreed.clear()
        sp.reset_for_reuse((2, 4, 4), np.complex128, sh3, agree=False)
        assert agreed == []

        # Reuse works bit-exactly after reset
        payload = np.arange(16, dtype=np.float64).reshape(1, 4, 4).astype(np.complex128)
        sp.put_async(0, {dev0: payload})
        sp.flush(agree=False)
        np.testing.assert_array_equal(sp.get_slot_host(0, agree=False)[dev0], payload)

        # Sticky error from prior async I/O surfaces through the single collective
        agreed.clear()
        sp._scratch.record_err(OSError(errno.EIO, "prior_sticky_eio"))
        with pytest.raises(RuntimeError, match="prior_sticky_eio"):
            sp.reset_for_reuse((2, 4, 4), np.complex128, sh3)
        assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)

    # Direct RankLocalScratchFile.reset(agree=True) also runs exactly 1 collective
    with rls.RankLocalScratchFile(scratch_dir=str(tmp_path), tag="rst_sc", total_bytes=4096, collective_close=False) as sc:
        sc.ensure_open()
        agreed.clear()
        sc.reset(8192, agree=True, stage="unit.reset")
        assert len(agreed) == 1 and agreed[0] == (None, "unit.reset")


def test_p0_2_zero_byte_slot_valid_parity(tmp_path, monkeypatch):
    """0-byte puts mark _slot_valid[q]=True iff ensure_open succeeds across all QDiskSpill put_* APIs."""
    from file_io._disk_spill import QDiskSpill

    mesh = _mesh_1x1()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    dev0 = jax.devices()[:1][0]

    with QDiskSpill((4, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="zbyte_ok") as sp:
        sp.put_strip_async(0, dev0, 0, np.empty((0,), dtype=np.complex128))
        assert sp.slot_valid(0) is True

        sp.put_subtile_async(1, dev0, 0, 0, np.empty((0, 4), dtype=np.complex128))
        assert sp.slot_valid(1) is True

        sp.put_subtile_batch_async([
            (2, dev0, 0, 0, np.empty((0, 4), dtype=np.complex128)),
            (3, dev0, 0, 0, np.empty((2, 0), dtype=np.complex128)),
        ])
        assert sp.slot_valid(2) is True
        assert sp.slot_valid(3) is True

    # Negative control: failed ensure_open keeps _slot_valid False even on 0-byte writes
    with QDiskSpill((3, 8, 8), np.complex128, sh3, scratch_dir=str(tmp_path), tag="zbyte_fail") as sp2:
        def _fail_open(*_a, **_kw):
            sp2._scratch.record_err(OSError(errno.ENOSPC, "open_fail_0b"))
            return None

        monkeypatch.setattr(sp2._scratch, "ensure_open", _fail_open)
        sp2.put_strip_async(0, dev0, 0, np.empty((0,), dtype=np.complex128))
        sp2.put_subtile_async(1, dev0, 0, 0, np.empty((0, 4), dtype=np.complex128))
        sp2.put_subtile_batch_async([(2, dev0, 0, 0, np.empty((2, 0), dtype=np.complex128))])
        assert [sp2.slot_valid(i) for i in range(3)] == [False, False, False]
        sp2.worker_err = None


def test_p0_2_zdiskspill_sync_write_captures_base_exception(tmp_path, monkeypatch):
    """ZDiskSpill.put_batch_strip_async(..., async_write=False) captures non-OSError BaseException."""
    from file_io._disk_spill import ZDiskSpill

    dev0 = jax.devices("cpu")[0]
    data = np.ones((1, 2, 4, 4), dtype=np.complex128)

    with ZDiskSpill(
        n_batch=2, n_Gt=2, Q=1, c=4, g_tile=4,
        local_devices=[dev0], scratch_dir=str(tmp_path), tag="zsync_exc",
        async_write=False,
    ) as zs:
        def _boom(*_a, **_kw):
            raise RuntimeError("synthetic_non_oserror_sync_fail")

        monkeypatch.setattr(zs._scratch, "_pwrite_direct_aware", _boom)
        zs.put_batch_strip_async(0, dev0, 0, data)
        assert zs._batch_written[0] is False
        assert isinstance(zs.worker_err, RuntimeError)
        with pytest.raises(RuntimeError, match="synthetic_non_oserror_sync_fail"):
            zs.flush(agree=True)


def test_plan_nd_strip_shape_parity_and_invariants(tmp_path):
    """plan_nd_strip_shape matches QDiskSpill._prefetch_strip_shape and enforces caps across 1D/3D/4D."""
    from file_io import _disk_spill as ds_mod
    from file_io._disk_spill import NDStripPlan, QDiskSpill, plan_nd_strip_shape

    assert "plan_nd_strip_shape" in ds_mod.__all__
    assert "NDStripPlan" in ds_mod.__all__

    # 1. Fits within full_cap -> no split
    p_fit = plan_nd_strip_shape((1, 8, 8), 16, 4096, n_devs=2)
    assert isinstance(p_fit, NDStripPlan)
    assert p_fit.strip_shape == (1, 8, 8)
    assert p_fit.split_ax1 is None and p_fit.split_ax2 is None

    # 2. 4D leading-singleton 1-dev & 4-dev parity with QDiskSpill._prefetch_strip_shape
    for mesh, gshape, cap in (
        (_mesh_1x1(), (2, 1, 64, 64), 4096),
        (_mesh_2x2(), (2, 1, 128, 128), 4096),
        (_mesh_2x2(), (2, 1, 128, 128), 2048),
        (_mesh_1x1(), (2, 4, 8, 16), 1024),
    ):
        sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
        with QDiskSpill(gshape, np.complex128, sh4, scratch_dir=str(tmp_path), tag="plan_par") as sp:
            n_d = len(sp.local_devices)
            plan = plan_nd_strip_shape(sp.local_shape, sp.dtype.itemsize, cap, n_devs=n_d)
            assert sp._prefetch_strip_shape(cap) == plan.strip_shape
            assert int(np.prod(plan.strip_shape)) * sp.dtype.itemsize * n_d <= cap

    # 3. 4D contiguous_only=True vs False when immediate inner axis still exceeds full_cap
    # shape=(1, 4, 8, 16), itemsize=16 -> shard=8192 B, row_bytes(ax1=1)=2048 B.
    # With full_cap=128 B, row_bytes//8=256 > 128, row_bytes//16=128 <= 128:
    p_contig = plan_nd_strip_shape((1, 4, 8, 16), 16, 128, n_devs=1, contiguous_only=True)
    p_host = plan_nd_strip_shape((1, 4, 8, 16), 16, 128, n_devs=1, contiguous_only=False)
    assert (p_contig.split_ax1, p_contig.split_ax2, p_contig.strip_shape) == (1, 2, (1, 1, 1, 16))
    assert (p_host.split_ax1, p_host.split_ax2, p_host.strip_shape) == (1, 3, (1, 1, 8, 1))


# ---------------------------------------------------------------------------
# 3. Compression structural invariants
# ---------------------------------------------------------------------------


def test_compression_invariants_box_cols_mixin_close_and_local_ranks(tmp_path, monkeypatch):
    """Collapsed box/cols worker, inherited Mixin.close, and _local_ranks_per_node behave identically."""
    from file_io import _disk_spill as ds_mod, _rank_local_scratch as rls

    # Mixin inherits CollectiveIOGuard.close directly (no duplicate close implementation)
    assert rls.RankLocalScratchMixin.close is rls.CollectiveIOGuard.close

    # _local_ranks_per_node preserves world <= 1 -> 1 even with SLURM_NTASKS_PER_NODE=4
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4")
    monkeypatch.setattr(rls, "_world_size", lambda: 1)
    assert rls._local_ranks_per_node() == 1
    monkeypatch.setattr(rls, "_world_size", lambda: 8)
    assert rls._local_ranks_per_node() == 4

    # Collapsed _qspill_write_box_worker handles full-row, RMW strip (h>16), and per-row paths bit-exactly
    mesh = _mesh_1x1()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    dev0 = jax.devices()[:1][0]
    rng = np.random.default_rng(20503)
    with ds_mod.QDiskSpill((1, 24, 16), np.float64, sh3, scratch_dir=str(tmp_path), tag="box_cmp") as sp:
        base = rng.standard_normal((1, 24, 16))
        sp.put_async(0, {dev0: base})
        # RMW strip path (h=20 > 16, w=6 < 16)
        patch_rmw = rng.standard_normal((20, 6))
        sp.put_subtile_async(0, dev0, 2, 5, patch_rmw)
        # Per-row path (h=4 <= 16, w=5 < 16)
        patch_row = rng.standard_normal((4, 5))
        sp.put_subtile_async(0, dev0, 0, 1, patch_row)
        # Full-row fast path (c0=0, w=16)
        patch_full = rng.standard_normal((2, 16))
        sp.put_subtile_async(0, dev0, 22, 0, patch_full)
        sp.flush(agree=False)

        expected = base[0].copy()
        expected[2:22, 5:11] = patch_rmw
        expected[0:4, 1:6] = patch_row
        expected[22:24, :] = patch_full
        got = sp.get_slot_host(0, agree=False)[dev0][0]
        np.testing.assert_array_equal(got, expected)
    assert sp.closed is True
    assert sp._scratch.closed is True
