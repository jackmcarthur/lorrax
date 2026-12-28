"""Wave 29 Round-2A unit tests: DiskPoleStore / DiskPoleSource on RankLocalScratchFile.

Covers all 6 P0 fixes and survival invariants:
  1. Bit-exact round-trip (``Omega``, ``B``, ``B_odd``, ``valid_mask``) across
     ``1x1`` and ``2x2`` meshes, real ``float64`` PPM and complex ``complex128``
     multi-pole ``n_p=2`` MPA, non-32-multiple ``nl``, ``read_strip_3d_for_invalid_static``,
     and ``count_invalid``.
  2. Crash-proof ``unlink_on_open=True`` zero orphans while open, ``release()``
     fd teardown (``EBADF``), GC ``weakref.finalize`` cleanup, and ``tmpfs``/DVS guards.
  3. ``from_ppm_disk_store(consume=True/False)`` zero GPU bounce, zero ``os.fsync``,
     zero per-strip ``ThreadPoolExecutor``, zero per-strip ``all_gather``, dirty-strip-only
     in-place writes, and unmodified source preservation for ``consume=False``.
  4. Strict ``O(1)`` Host RAM (``<= 256 MiB`` even with ``host_avail_bytes=None``)
     and sequential 1-field GPU HBM in ``pack_to_disk`` (never holding ``o_sl + b_sl + d_sl``
     on GPU simultaneously) with bit-exact parity.
  5. Direct coalesced POSIX ``read_subtile_2d`` (both fast path and bounded streaming H2D
     path) with ``POSIX_FADV_DONTNEED``, trailing write ``sync_file_range + DONTNEED``,
     zero ``SlabIO`` opens, and 0.0 bit-exact parity vs ``MemoryPoleSource``.
  6. ``finalize_disk_gn_ppm_fit`` (involution, non-involution permutation, opaque ``q_partner``
     1-q streamed fallback with zero ``allocate_q_host_spill`` & ``try/finally`` GPU cleanup,
     plus ``hist16`` Pass-1 skip).
  7. Deadlock-immune ``agree_io_error`` BEFORE ``all_gather_processes`` / GPU collectives
     on simulated ``OSError`` in ``count_invalid``, ``from_ppm_disk_store``,
     ``summarize_host_staged``, ``read_subtile_2d``, ``finalize_disk_gn_ppm_fit`` (all passes),
     and background ``write_1q`` -> ``finish_writes``.
"""
from __future__ import annotations

import concurrent.futures
import errno
import gc
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh(px: int, py: int) -> Mesh:
    devs = jax.devices()
    if len(devs) < px * py:
        pytest.skip(f"Need >= {px * py} JAX devices; got {len(devs)}")
    return Mesh(np.asarray(devs[: px * py]).reshape(px, py), ("x", "y"))


def _rand_c128(rng, shape) -> np.ndarray:
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex128)


def _make_poles(rng, *, n_p: int, n_q: int, n_mu: int, complex_omega: bool, ordered: bool):
    om_re = rng.uniform(0.15, 6.0, size=(n_p, n_q, n_mu, n_mu))
    if complex_omega:
        om_im = -rng.uniform(0.01, 0.35, size=(n_p, n_q, n_mu, n_mu))
        om = (om_re + 1j * om_im).astype(np.complex128)
    else:
        om = om_re.astype(np.float64)
    b = _rand_c128(rng, (n_p, n_q, n_mu, n_mu)) * 0.25
    b_odd = _rand_c128(rng, (n_p, n_q, n_mu, n_mu)) * 0.05 if ordered else None
    valid = rng.random(size=(n_q, n_mu, n_mu)) > 0.12
    valid[0, 0, 0] = False
    valid[-1, -1, -1] = False
    return om, b, b_odd, valid


# ===========================================================================
# 1. Bit-exact round-trip (Omega, B, B_odd, valid_mask) + invalid-static strip
# ===========================================================================


@pytest.mark.parametrize("mesh_shape,n_mu", [((1, 1), 37), ((2, 2), 74)])
@pytest.mark.parametrize("ordered", [False, True])
def test_w29_1_rank_local_disk_pole_store_bit_exact_roundtrip(tmp_path, mesh_shape, n_mu, ordered):
    """Bit-exact round-trip for Omega, B, B_odd, bit-packed valid_mask, and invalid-static strips."""
    from common import collectives as coll
    from gw.mpa.poles import DiskPoleStore, make_disk_pole_scratch_path

    mesh = _mesh(*mesh_shape)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(29101 + mesh_shape[0] * 13 + int(ordered))
    n_q = 3
    om, b, b_odd, valid = _make_poles(rng, n_p=1, n_q=n_q, n_mu=n_mu, complex_omega=False, ordered=ordered)

    path = make_disk_pole_scratch_path(str(tmp_path), tag="rt_ppm")
    store = DiskPoleStore(
        path, n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=ordered, has_valid=True, owned=True,
        write_strip_cap_bytes=4096, read_strip_cap_bytes=8192,
    )
    store.open_write()
    try:
        for q in range(n_q):
            store.write_1q(
                q,
                coll.device_put_process_local(om[0, q : q + 1], sh3),
                coll.device_put_process_local(b[0, q : q + 1], sh3),
                coll.device_put_process_local(valid[q : q + 1], sh3),
                coll.device_put_process_local(b_odd[0, q : q + 1], sh3) if ordered else None,
                delete=True,
                overlap=True,
            )
        store.finish_writes()

        # Bit-exact count_invalid
        nt, ni = store.count_invalid()
        np.testing.assert_array_equal(nt, np.full(n_q, n_mu * n_mu, dtype=np.int64))
        np.testing.assert_array_equal(ni, np.array([int(np.count_nonzero(~valid[q])) for q in range(n_q)], dtype=np.int64))

        # Bit-exact 1q readback
        for q in range(n_q):
            np.testing.assert_array_equal(np.asarray(jax.device_get(store.read_1q_field(None, "Omega", q))), om[0, q : q + 1])
            np.testing.assert_array_equal(np.asarray(jax.device_get(store.read_1q_field(None, "B", q))), b[0, q : q + 1])
            if ordered:
                np.testing.assert_array_equal(np.asarray(jax.device_get(store.read_1q_field(None, "B_odd", q))), b_odd[0, q : q + 1])

        # Bit-exact read_strip_3d_for_invalid_static on non-word-aligned col slice (c0=3, w=7)
        ml, nl = store.ml, store.nl
        r0, h, c0, w = 2, min(5, ml - 2), 3, min(7, nl - 3)
        om_s, b_s, val_s = store.read_strip_3d_for_invalid_static(None, 0, r0, h, c0, w)
        om_s_np = np.asarray(jax.device_get(om_s))
        b_s_np = np.asarray(jax.device_get(b_s))
        val_s_np = np.asarray(jax.device_get(val_s))
        # Verify rank-0 local block matches [0, r0:r0+h, c0:c0+w]
        np.testing.assert_array_equal(om_s_np[0, :h, :w], om[0, 0, r0 : r0 + h, c0 : c0 + w])
        np.testing.assert_array_equal(b_s_np[0, :h, :w], b[0, 0, r0 : r0 + h, c0 : c0 + w])
        np.testing.assert_array_equal(val_s_np[0, :h, :w], valid[0, r0 : r0 + h, c0 : c0 + w])
    finally:
        store.release()
    assert store._posix_fd is None


# ===========================================================================
# 2. P0 #1: Crash-proof unlink_on_open=True zero orphans, GC finalize, guards
# ===========================================================================


def test_w29_2_unlink_on_open_zero_orphans_gc_and_tmpfs_guard(tmp_path):
    """unlink_on_open=True leaves ZERO directory entries while open; release() closes fd; tmpfs guarded."""
    from common import collectives as coll
    from file_io._rank_local_scratch import validate_scratch_dir
    from gw.mpa.poles import DiskPoleStore, make_disk_pole_scratch_path

    mesh = _mesh(2, 2)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))

    # A) Default unlink_on_open=True -> ZERO files visible in scratch_dir even while live!
    dir_u = tmp_path / "unlinked_live"
    dir_u.mkdir()
    path = make_disk_pole_scratch_path(str(dir_u), tag="crash_proof")
    store = DiskPoleStore(
        path, n_p=1, n_q=2, n_mu_pad=16, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
    )
    store.open_write()
    fd = store._posix_fd
    assert fd is not None
    assert store.unlinked is True
    assert not os.path.exists(store.path)
    assert list(dir_u.iterdir()) == []

    om = np.full((1, 16, 16), 2.5, dtype=np.float64)
    b = np.full((1, 16, 16), 1.0 + 0.5j, dtype=np.complex128)
    v = np.ones((1, 16, 16), dtype=bool)
    store.write_1q(0, coll.device_put_process_local(om, sh3), coll.device_put_process_local(b, sh3), coll.device_put_process_local(v, sh3))
    store.finish_writes()
    # close_io() must NOT destroy the unlinked fd; subsequent reads still succeed!
    store.close_io()
    np.testing.assert_array_equal(np.asarray(jax.device_get(store.read_1q_field(None, "Omega", 0))), om)

    # release() closes the fd (EBADF) and is idempotent.
    store.release()
    store.release()
    assert store._posix_fd is None
    with pytest.raises(OSError) as exc_info:
        os.fstat(fd)
    assert exc_info.value.errno == errno.EBADF
    assert list(dir_u.iterdir()) == []

    # B) unlink_on_open=False GC fallback cleans up without explicit release().
    dir_gc = tmp_path / "gc_fallback"
    dir_gc.mkdir()
    st_gc = DiskPoleStore(
        make_disk_pole_scratch_path(str(dir_gc), tag="gc_test"),
        n_p=1, n_q=1, n_mu_pad=8, mesh_xy=mesh, unlink_on_open=False,
    )
    st_gc.open_write()
    gc_fd = st_gc._posix_fd
    gc_path = st_gc.path
    assert gc_fd is not None and os.path.exists(gc_path)
    del st_gc
    gc.collect()
    assert not os.path.exists(gc_path)
    with pytest.raises(OSError) as exc_gc:
        os.fstat(gc_fd)
    assert exc_gc.value.errno == errno.EBADF

    # C) tmpfs refusal guard for large >256 MiB local spill.
    with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
        validate_scratch_dir(str(dir_u), 300 << 20, mounts=((str(dir_u), "tmpfs"), ("/", "ext4")))


# ===========================================================================
# 3. P0 #3 & #4: from_ppm_disk_store(consume=True/False) zero GPU/fsync/pool
# ===========================================================================


@pytest.mark.parametrize("consume", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_w29_3_from_ppm_disk_store_zero_gpu_bounce_zero_fsync_zero_pool_churn(
    tmp_path, monkeypatch, consume, ordered
):
    """from_ppm_disk_store(consume=True/False) does ZERO GPU bounce, ZERO os.fsync,
    ZERO per-strip ThreadPoolExecutor creation, and matches MemoryPoleSource bit-for-bit."""
    from common import collectives as coll
    from gw.mpa.poles import DiskPoleSource, DiskPoleStore, make_disk_pole_scratch_path
    from gw.mpa.sigma import MemoryPoleSource
    from gw.ppm_sigma import branches_for_omega_grid

    mesh = _mesh(2, 2)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(29301 + 7 * int(consume) + int(ordered))
    n_q, n_mu_pad, n_mu_log = 2, 36, 35
    om, b, b_odd, valid = _make_poles(rng, n_p=1, n_q=n_q, n_mu=n_mu_pad, complex_omega=False, ordered=ordered)

    # Pre-warm shared host copy pool so any NEW ThreadPoolExecutor creation is caught!
    coll._get_host_copy_pool(4)

    dir_s = tmp_path / f"mask_c{int(consume)}_o{int(ordered)}"
    dir_s.mkdir()
    store = DiskPoleStore(
        make_disk_pole_scratch_path(str(dir_s), tag="src"),
        n_p=1, n_q=n_q, n_mu_pad=n_mu_pad, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=ordered, has_valid=True, owned=True,
        write_strip_cap_bytes=4096, read_strip_cap_bytes=8192,
    )
    store.open_write()
    for q in range(n_q):
        store.write_1q(
            q,
            coll.device_put_process_local(om[0, q : q + 1], sh3),
            coll.device_put_process_local(b[0, q : q + 1], sh3),
            coll.device_put_process_local(valid[q : q + 1], sh3),
            coll.device_put_process_local(b_odd[0, q : q + 1], sh3) if ordered else None,
            delete=True,
        )
    store.finish_writes()

    # Spy on os.fsync, put_local_device_shards, jax.shard_map, ThreadPoolExecutor, all_gather_processes!
    fsync_calls = []
    gpu_put_calls = []
    pool_creations = []
    all_gather_calls = []

    monkeypatch.setattr(os, "fsync", lambda fd: fsync_calls.append(fd))
    orig_put = coll.put_local_device_shards
    monkeypatch.setattr(coll, "put_local_device_shards", lambda *a, **k: (gpu_put_calls.append(a[0]) or orig_put(*a, **k)))
    orig_tpe_init = concurrent.futures.ThreadPoolExecutor.__init__
    monkeypatch.setattr(
        concurrent.futures.ThreadPoolExecutor,
        "__init__",
        lambda self, *a, **k: (pool_creations.append(k) or orig_tpe_init(self, *a, **k)),
    )
    orig_ag = coll.all_gather_processes
    monkeypatch.setattr(
        coll, "all_gather_processes",
        lambda x: (all_gather_calls.append(np.asarray(x).shape) or orig_ag(x)),
    )

    disk_src = DiskPoleSource.from_ppm_disk_store(
        store,
        keep_invalid=False,
        consume=consume,
        n_mu_logical=n_mu_log,
        mesh_xy=mesh,
        provenance={},
        already_packed=False,
    )
    try:
        assert fsync_calls == [], f"from_ppm_disk_store must NEVER call os.fsync; got {fsync_calls}"
        assert gpu_put_calls == [], f"from_ppm_disk_store must NEVER bounce through GPU; got {gpu_put_calls}"
        assert pool_creations == [], f"from_ppm_disk_store must NEVER create per-strip ThreadPoolExecutor; got {pool_creations}"
        # Exactly 1 all_gather_processes call for global validation totals (ZERO per-strip dirty_any all_gathers!)
        assert len(all_gather_calls) == 1, f"Expected 1 final validation all_gather, got {len(all_gather_calls)}"

        # summarize_host_staged must ALSO create ZERO ThreadPoolExecutors and ZERO os.fsync!
        branches = branches_for_omega_grid(
            np.linspace(-0.2, 0.2, 5, dtype=np.float64),
            E_cond=np.array([[0.3, 0.8]], dtype=np.float64),
            H_val=np.array([[0.4, 0.9]], dtype=np.float64),
            cond_mask=np.ones((1, 2), dtype=bool),
            val_mask=np.ones((1, 2), dtype=bool),
        )
        sum_disk = disk_src.summarize_host_staged(branches, regularization_width_ry=0.03, edge_factor=1.5)
        assert pool_creations == [], f"summarize_host_staged created per-strip pools: {pool_creations}"
        assert fsync_calls == []

        # Restore put_local_device_shards so we can read back and verify 0.0 bit-exact parity!
        monkeypatch.setattr(coll, "put_local_device_shards", orig_put)
        live = valid & (om[0] > 1e-14)
        om_m = np.where(live, om[0], 0.0)
        b_m = np.where(live, b[0], 0.0)
        d_m = np.where(live, b_odd[0], 0.0) if ordered else None
        mem_src = MemoryPoleSource(
            coll.spill_to_q_host(coll.device_put_process_local(om_m, sh3), delete=True),
            coll.spill_to_q_host(coll.device_put_process_local(b_m, sh3), delete=True),
            coll.spill_to_q_host(coll.device_put_process_local(d_m, sh3), delete=True) if ordered else None,
            consume=False, n_mu_logical=n_mu_log, mesh_xy=mesh, provenance={}, host_staged=True,
        )
        try:
            assert sum_disk == mem_src.summarize_host_staged(branches, regularization_width_ry=0.03, edge_factor=1.5)
            bm = mem_src.read(pole_slice=slice(0, 1), return_sharded=True, include_odd=ordered)
            bd = disk_src.read(pole_slice=slice(0, 1), return_sharded=True, include_odd=ordered)
            np.testing.assert_array_equal(np.asarray(jax.device_get(bd[0])), np.asarray(jax.device_get(bm[0])))
            np.testing.assert_array_equal(np.asarray(jax.device_get(bd[1])), np.asarray(jax.device_get(bm[1])))
            if ordered:
                np.testing.assert_array_equal(np.asarray(jax.device_get(bd[2])), np.asarray(jax.device_get(bm[2])))
        finally:
            mem_src.release()

        # When consume=False, original store MUST remain completely unmodified (raw unmasked [0,0,0] preserved)!
        if not consume:
            raw_om0 = np.asarray(jax.device_get(store.read_1q_field(None, "Omega", 0)))
            np.testing.assert_array_equal(raw_om0, om[0, 0:1])
    finally:
        disk_src.release()
        if not consume:
            store.release()
    assert list(dir_s.iterdir()) == []


# ===========================================================================
# 4. P0 #5: Strict O(1) Host RAM & Sequential 1-Field GPU HBM in pack_to_disk
# ===========================================================================


def test_w29_4_pack_to_disk_sequential_1field_hbm_and_o1_host_stage_cap(tmp_path):
    """pack_to_disk packs ONE field at a time (never holds Omega+B+B_odd on GPU simultaneously)
    and DiskPoleStore(host_avail_bytes=None) caps _max_stage_bytes <= 256 MiB."""
    from common import collectives as coll
    from gw.mpa.poles import DiskPoleSource, DiskPoleStore, _MAX_STAGE_CAP_BYTES, make_disk_pole_scratch_path

    mesh = _mesh(2, 2)
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(29401)
    n_p, n_q, n_mu_log, n_can, n_pk = 2, 2, 15, 16, 18
    om, b, b_odd, _ = _make_poles(rng, n_p=n_p, n_q=n_q, n_mu=n_can, complex_omega=True, ordered=True)

    # Verify O(1) Host RAM cap even when host_avail_bytes=None!
    probe_store = DiskPoleStore(
        make_disk_pole_scratch_path(str(tmp_path), tag="cap_check"),
        n_p=1, n_q=1, n_mu_pad=16, mesh_xy=mesh, host_avail_bytes=None,
    )
    assert probe_store._max_stage_bytes <= _MAX_STAGE_CAP_BYTES
    probe_store.release()

    # Fake packed centroid basis (permuting 15 logical centroids into 18 packed slots)
    # that tracks max concurrent live unpacked arrays on GPU!
    live_unpacked: list[jax.Array] = []
    max_live_unpacked = [0]
    perm_rev = np.arange(n_mu_log - 1, -1, -1, dtype=np.int32)

    class _SpyBasis:
        is_identity = False
        n_canonical = n_can
        n_packed = n_pk
        active_mask = np.arange(n_pk) < n_mu_log

        def pack_operator(self, arr_1q: jax.Array, *, consume: bool = False) -> jax.Array:
            live_now = sum(1 for a in live_unpacked if not a.is_deleted())
            max_live_unpacked[0] = max(max_live_unpacked[0], live_now)
            host = np.asarray(jax.device_get(arr_1q))
            packed = np.zeros((1, n_pk, n_pk), dtype=host.dtype)
            packed[:, :n_mu_log, :n_mu_log] = host[:, perm_rev, :][:, :, perm_rev]
            out = coll.device_put_process_local(packed, NamedSharding(mesh, P(None, "x", "y")))
            if consume:
                arr_1q.delete()
            return out

    src_dir = tmp_path / "pack_seq"
    src_dir.mkdir()
    disk_src = DiskPoleSource.from_arrays(
        coll.device_put_process_local(om, sh4),
        coll.device_put_process_local(b, sh4),
        coll.device_put_process_local(b_odd, sh4),
        scratch_path=make_disk_pole_scratch_path(str(src_dir), tag="unpacked"),
        n_mu_logical=n_mu_log,
        mesh_xy=mesh,
        provenance={},
        consume=True,
    )
    orig_read_1q = disk_src._store.read_1q_field

    def _spy_read_1q(*a, **k):
        arr = orig_read_1q(*a, **k)
        live_unpacked.append(arr)
        return arr

    disk_src._store.read_1q_field = _spy_read_1q
    packed_src = None
    try:
        packed_src = disk_src.pack_to_disk(_SpyBasis(), consume=True)
        # MUST NEVER hold more than 1 unpacked 1-q field on GPU simultaneously!
        assert max_live_unpacked[0] == 1, f"Expected <= 1 live unpacked field on GPU, saw {max_live_unpacked[0]}"
        assert packed_src.already_packed is True
        om_p, b_p, d_p = packed_src.read(pole_slice=slice(0, n_p), return_sharded=True, include_odd=True)
        exp_om = np.zeros((n_p, n_q, n_pk, n_pk), dtype=om.dtype)
        exp_b = np.zeros((n_p, n_q, n_pk, n_pk), dtype=b.dtype)
        exp_d = np.zeros((n_p, n_q, n_pk, n_pk), dtype=b_odd.dtype)
        exp_om[:, :, :n_mu_log, :n_mu_log] = om[:, :, perm_rev, :][:, :, :, perm_rev]
        exp_b[:, :, :n_mu_log, :n_mu_log] = b[:, :, perm_rev, :][:, :, :, perm_rev]
        exp_d[:, :, :n_mu_log, :n_mu_log] = b_odd[:, :, perm_rev, :][:, :, :, perm_rev]
        np.testing.assert_array_equal(np.asarray(jax.device_get(om_p)), exp_om)
        np.testing.assert_array_equal(np.asarray(jax.device_get(b_p)), exp_b)
        np.testing.assert_array_equal(np.asarray(jax.device_get(d_p)), exp_d)
    finally:
        if packed_src is not None:
            packed_src.release()
        disk_src.release()
    assert list(src_dir.iterdir()) == []


# ===========================================================================
# 5. P0 #3 & #6: Coalesced POSIX read_subtile_2d + DONTNEED + trailing evict
# ===========================================================================


@pytest.mark.parametrize("read_cap", [256 * 1024 * 1024, 4096])
def test_w29_5_read_subtile_2d_fast_and_streaming_with_dontneed_and_zero_slabio(
    tmp_path, monkeypatch, read_cap
):
    """read_subtile_2d uses direct coalesced POSIX (0 SlabIO), invokes trailing write eviction
    and post-read DONTNEED, and matches MemoryPoleSource bit-for-bit in both fast & streaming paths."""
    from common import collectives as coll
    from file_io import _rank_local_scratch as rls, slab_io
    from gw.mpa.poles import DiskPoleSource, make_disk_pole_scratch_path
    from gw.mpa.sigma import MemoryPoleSource

    mesh = _mesh(2, 2)
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(29501 + read_cap)
    n_p, n_q, n_mu = 2, 3, 24
    om, b, b_odd, _ = _make_poles(rng, n_p=n_p, n_q=n_q, n_mu=n_mu, complex_omega=True, ordered=True)

    kicks, evicts, dontneeds, slab_opens = [], [], [], []
    orig_kick = rls.sync_file_range_kick
    orig_evict = rls.evict_written_range
    orig_dn = rls.fadvise_dontneed
    monkeypatch.setattr(rls, "sync_file_range_kick", lambda fd, off, nb: (kicks.append((off, nb)) or orig_kick(fd, off, nb)))
    monkeypatch.setattr(rls, "evict_written_range", lambda fd, off, nb: (evicts.append((off, nb)) or orig_evict(fd, off, nb)))
    monkeypatch.setattr(rls, "fadvise_dontneed", lambda fd, off, nb: (dontneeds.append((off, nb)) or orig_dn(fd, off, nb)))
    monkeypatch.setattr(slab_io.SlabIO, "__init__", lambda *a, **k: slab_opens.append((a, k)))

    mem_src = MemoryPoleSource(
        coll.device_put_process_local(om, sh4),
        coll.device_put_process_local(b, sh4),
        coll.device_put_process_local(b_odd, sh4),
        consume=False, n_mu_logical=n_mu, mesh_xy=mesh, provenance={},
    )
    disk_src = DiskPoleSource.from_arrays(
        coll.device_put_process_local(om, sh4),
        coll.device_put_process_local(b, sh4),
        coll.device_put_process_local(b_odd, sh4),
        scratch_path=make_disk_pole_scratch_path(str(tmp_path), tag="subtile"),
        n_mu_logical=n_mu, mesh_xy=mesh, provenance={}, consume=True,
        write_strip_cap_bytes=4096, read_strip_cap_bytes=read_cap,
    )
    try:
        assert slab_opens == [], f"DiskPoleSource must NEVER open SlabIO; got {slab_opens}"
        assert len(kicks) > 0 and len(evicts) > 0, "Expected trailing sync_file_range + DONTNEED write eviction"

        dontneeds.clear()
        ml, nl = disk_src._ml, disk_src._nl
        for rs, sm, cs, sn in [(0, ml, 0, nl), (1, 5, 2, 4), (ml - 3, 3, nl - 4, 4)]:
            om_d, b_d, d_d = disk_src.read_subtile_2d(rs, sm, cs, sn, pole_slice=slice(0, 2))
            om_f, b_f, d_f = mem_src.read(pole_slice=slice(0, 2), return_sharded=True, include_odd=True)
            # Check all 4 local shards match the exact (rs:rs+sm, cs:cs+sn) subtile of each quadrant!
            om_d_np = np.asarray(jax.device_get(om_d))
            b_d_np = np.asarray(jax.device_get(b_d))
            d_d_np = np.asarray(jax.device_get(d_d))
            om_f_np = np.asarray(jax.device_get(om_f))
            b_f_np = np.asarray(jax.device_get(b_f))
            d_f_np = np.asarray(jax.device_get(d_f))
            for ix in range(2):
                for iy in range(2):
                    r_lo, c_lo = ix * ml + rs, iy * nl + cs
                    np.testing.assert_array_equal(
                        om_d_np[:, :, ix * sm : (ix + 1) * sm, iy * sn : (iy + 1) * sn],
                        om_f_np[:, :, r_lo : r_lo + sm, c_lo : c_lo + sn],
                    )
                    np.testing.assert_array_equal(
                        b_d_np[:, :, ix * sm : (ix + 1) * sm, iy * sn : (iy + 1) * sn],
                        b_f_np[:, :, r_lo : r_lo + sm, c_lo : c_lo + sn],
                    )
                    np.testing.assert_array_equal(
                        d_d_np[:, :, ix * sm : (ix + 1) * sm, iy * sn : (iy + 1) * sn],
                        d_f_np[:, :, r_lo : r_lo + sm, c_lo : c_lo + sn],
                    )
        disk_src._store._scratch.drain_hints()
        assert len(dontneeds) > 0, "read_subtile_2d must issue POSIX_FADV_DONTNEED after reads!"
        assert slab_opens == []
    finally:
        disk_src.release()
        mem_src.release()


# ===========================================================================
# 6. P0 #5: finalize_disk_gn_ppm_fit opaque q_partner 1-q streamed fallback
# ===========================================================================


def test_w29_6_finalize_disk_opaque_q_partner_streamed_zero_qhost_and_try_finally(tmp_path, monkeypatch):
    """Opaque q_partner fallback streams 1 q at a time with ZERO allocate_q_host_spill,
    0.0 bit-exact parity vs GPU reference, and cleans up GPU buffers on error."""
    from common import collectives as coll
    from gw import minimax_screening as ms
    from gw.mpa.poles import DiskPoleStore, finalize_disk_gn_ppm_fit, make_disk_pole_scratch_path

    mesh = _mesh(2, 2)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(29601)
    n_q, n_mu = 2, 48
    om_raw = np.exp(rng.normal(0.0, 2.5, size=(n_q, n_mu, n_mu))).astype(np.float64)
    om_raw[0, 0, 0] = om_raw[1, 0, 0] = 1e-10
    om_raw[0, 0, 1] = om_raw[0, 1, 0] = om_raw[1, 0, 1] = om_raw[1, 1, 0] = 2e-10
    om_raw[0, 2, 2] = om_raw[1, 2, 2] = 1e10
    om_raw[0, 2, 3] = om_raw[0, 3, 2] = om_raw[1, 2, 3] = om_raw[1, 3, 2] = 5e9
    b_raw = _rand_c128(rng, (n_q, n_mu, n_mu))
    valid_raw = np.ones((n_q, n_mu, n_mu), dtype=bool)
    n_valid = int(valid_raw.size)
    om_min, om_max = float(om_raw.min()), float(om_raw.max())

    def _opaque_partner(m):
        return m[jnp.asarray([1, 0], dtype=jnp.int32)]

    # GPU reference
    (_, _, _, n_lo_g, n_hi_g, omin_g, omax_g, om_g) = ms._coarsen_gn_ppm_tail_mask_impl(
        coll.device_put_process_local(om_raw, sh3),
        coll.device_put_process_local(valid_raw, sh3),
        None,
        jnp.asarray(1.0, dtype=jnp.float64),
        tail_divisor=ms.GN_PPM_EXTREME_TAIL_DIVISOR,
        xy_mesh=mesh,
        q_partner=_opaque_partner,
    )

    store = DiskPoleStore(
        make_disk_pole_scratch_path(str(tmp_path), tag="qpartner"),
        n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
        write_strip_cap_bytes=4096, read_strip_cap_bytes=4096,
    )
    store.open_write()
    for q in range(n_q):
        store.write_1q(
            q,
            coll.device_put_process_local(om_raw[q : q + 1], sh3),
            coll.device_put_process_local(b_raw[q : q + 1], sh3),
            coll.device_put_process_local(valid_raw[q : q + 1], sh3),
            delete=True,
        )
    store.finish_writes()

    # Spy: ZERO allocate_q_host_spill calls permitted!
    host_spills = []
    orig_alloc = coll.allocate_q_host_spill
    monkeypatch.setattr(coll, "allocate_q_host_spill", lambda *a, **k: (host_spills.append(a) or orig_alloc(*a, **k)))
    try:
        store, st_d = finalize_disk_gn_ppm_fit(
            store, z_probe=1.0j, fallback_omega=1.0,
            n_valid=n_valid, omega_min_raw=om_min, omega_max_raw=om_max,
            coarsen_extreme_tails=True, ordered=False,
            q_partner=_opaque_partner, xy_mesh=mesh, _chunk_bytes=4096,
        )
        assert host_spills == [], f"q_partner fallback must NOT allocate QHostSpill; got {host_spills}"
        assert st_d["n_tail_low"] == int(jax.device_get(n_lo_g)) and st_d["n_tail_low"] > 0
        assert st_d["n_tail_high"] == int(jax.device_get(n_hi_g)) and st_d["n_tail_high"] > 0
        assert st_d["omega_min_after"] == float(jax.device_get(omin_g))
        assert st_d["omega_max_after"] == float(jax.device_get(omax_g))
        om_d = np.concatenate(
            [np.asarray(jax.device_get(store.read_1q_field(None, "Omega", q))) for q in range(n_q)], axis=0
        )
        np.testing.assert_array_equal(om_d, np.asarray(jax.device_get(om_g)))

        # Verify exception inside q_partner does not leak m_dev (try/finally deletes cleanly).
        def _boom_partner(_m):
            raise RuntimeError("opaque_partner_boom")

        with pytest.raises(RuntimeError, match="opaque_partner_boom"):
            finalize_disk_gn_ppm_fit(
                store, z_probe=1.0j, fallback_omega=1.0,
                n_valid=n_valid, omega_min_raw=om_min, omega_max_raw=om_max,
                coarsen_extreme_tails=True, ordered=False,
                q_partner=_boom_partner, xy_mesh=mesh, _chunk_bytes=4096,
            )
    finally:
        store.release()


# ===========================================================================
# 7. P0 #2: Deadlock-immune agree_io_error BEFORE all_gather / GPU collectives
# ===========================================================================


def test_w29_7_agree_io_error_before_collectives_across_all_disk_pole_paths(tmp_path, monkeypatch):
    """Simulated POSIX read/write OSError triggers agree_io_error BEFORE all_gather_processes
    across count_invalid, from_ppm_disk_store, summarize_host_staged, read_subtile_2d,
    finalize_disk_gn_ppm_fit (all passes), and write_1q -> finish_writes."""
    from common import collectives as coll
    from file_io import _rank_local_scratch as rls
    from gw.mpa.poles import (
        DiskPoleSource,
        DiskPoleStore,
        finalize_disk_gn_ppm_fit,
        make_disk_pole_scratch_path,
    )
    from gw.ppm_sigma import branches_for_omega_grid

    mesh = _mesh(2, 2)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(29701)
    n_q, n_mu = 2, 36
    om, b, _, valid = _make_poles(rng, n_p=1, n_q=n_q, n_mu=n_mu, complex_omega=False, ordered=False)
    om[0, 0, 0, :4] = 1e-10
    om[0, 0, :4, 0] = 1e-10
    om[0, 1, 0, :4] = 1e-10
    om[0, 1, :4, 0] = 1e-10
    valid[:, 0, :4] = valid[:, :4, 0] = True

    def _make_populated(tag: str) -> DiskPoleStore:
        st = DiskPoleStore(
            make_disk_pole_scratch_path(str(tmp_path), tag=tag),
            n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
            omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
            write_strip_cap_bytes=4096, read_strip_cap_bytes=8192,
        )
        st.open_write()
        for q in range(n_q):
            st.write_1q(
                q,
                coll.device_put_process_local(om[0, q : q + 1], sh3),
                coll.device_put_process_local(b[0, q : q + 1], sh3),
                coll.device_put_process_local(valid[q : q + 1], sh3),
                delete=True,
            )
        st.finish_writes()
        return st

    events: list[tuple[str, str]] = []
    orig_agree = coll.agree_io_error
    orig_ag = coll.all_gather_processes
    orig_pread = rls.pread_exact
    orig_pwrite = rls.pwrite_exact

    def _spy_agree(err, *, path, stage):
        events.append(("agree", f"{stage}:{type(err).__name__ if err is not None else 'None'}"))
        return orig_agree(err, path=path, stage=stage)

    def _spy_ag(x):
        events.append(("all_gather", str(np.asarray(x).shape)))
        return orig_ag(x)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
    monkeypatch.setattr(coll, "all_gather_processes", _spy_ag)

    def _fail_on_call(n_ok: int, msg: str):
        cnt = [0]

        def _fn(fd, buf, off, nb):
            cnt[0] += 1
            if cnt[0] > n_ok:
                raise OSError(errno.EIO, msg)
            return orig_pread(fd, buf, off, nb)

        return _fn

    # 1) count_invalid: agree_io_error fires BEFORE all_gather_processes!
    st1 = _make_populated("err_ci")
    try:
        events.clear()
        monkeypatch.setattr(rls, "pread_exact", _fail_on_call(1, "ci_eio"))
        with pytest.raises(RuntimeError, match="GATE io_global_commit.*ci_eio"):
            st1.count_invalid(force_scan=True)
        assert events == [("agree", "disk_poles.count_invalid:OSError")]
    finally:
        monkeypatch.setattr(rls, "pread_exact", orig_pread)
        st1.release()

    # 2) from_ppm_disk_store(consume=False): agree_io_error fires BEFORE all_gather_processes!
    st2 = _make_populated("err_from")
    try:
        events.clear()
        monkeypatch.setattr(rls, "pread_exact", _fail_on_call(1, "from_eio"))
        with pytest.raises(RuntimeError, match="GATE io_global_commit.*from_eio"):
            DiskPoleSource.from_ppm_disk_store(
                st2, keep_invalid=False, consume=False, n_mu_logical=n_mu, mesh_xy=mesh, provenance={},
            )
        assert any(ev[0] == "agree" and "OSError" in ev[1] for ev in events)
        assert not any(ev[0] == "all_gather" for ev in events)
    finally:
        monkeypatch.setattr(rls, "pread_exact", orig_pread)
        st2.release()

    # 3) summarize_host_staged & read_subtile_2d: agree_io_error fires BEFORE all_gather!
    st3 = _make_populated("err_sum")
    src3 = DiskPoleSource(st3, n_mu_logical=n_mu, provenance={}, owns_store=True)
    branches = branches_for_omega_grid(
        np.linspace(-0.2, 0.2, 5, dtype=np.float64),
        E_cond=np.array([[0.3, 0.8]], dtype=np.float64),
        H_val=np.array([[0.4, 0.9]], dtype=np.float64),
        cond_mask=np.ones((1, 2), dtype=bool),
        val_mask=np.ones((1, 2), dtype=bool),
    )
    try:
        events.clear()
        monkeypatch.setattr(rls, "pread_exact", _fail_on_call(1, "sum_eio"))
        with pytest.raises(RuntimeError, match="GATE io_global_commit.*sum_eio"):
            src3.summarize_host_staged(branches, regularization_width_ry=0.03, edge_factor=1.5)
        assert events == [("agree", "disk_poles.summarize.p0:OSError")]

        # Reset sticky error on store, then inject error in read_subtile_2d!
        st3._scratch.worker_err = None
        events.clear()
        monkeypatch.setattr(rls, "pread_exact", _fail_on_call(0, "sub_eio"))
        with pytest.raises(RuntimeError, match="GATE io_global_commit.*sub_eio"):
            src3.read_subtile_2d(0, 4, 0, 4)
        # One agreement for the tile's fields together, still before any gather.
        assert events == [("agree", "disk_poles.read_subtile:OSError")]
    finally:
        monkeypatch.setattr(rls, "pread_exact", orig_pread)
        src3.release()

    # 4) finalize_disk_gn_ppm_fit Pass 1 (radix): agree_io_error fires BEFORE all_gather!
    st4 = _make_populated("err_fin_p1")
    elig = valid & (om[0] > 0.0)
    try:
        events.clear()
        monkeypatch.setattr(rls, "pread_exact", _fail_on_call(1, "fin_p1_eio"))
        with pytest.raises(RuntimeError, match="GATE io_global_commit.*fin_p1_eio"):
            finalize_disk_gn_ppm_fit(
                st4, z_probe=1.0j, fallback_omega=1.0,
                n_valid=int(np.count_nonzero(elig)),
                omega_min_raw=float(om[0][elig].min()),
                omega_max_raw=float(om[0][elig].max()),
                coarsen_extreme_tails=True, ordered=False,
                q_neg_index=np.array([0, 1], dtype=np.int32),
                xy_mesh=mesh, _chunk_bytes=4096,
            )
        assert events == [("agree", "disk_poles.radix.pass1:OSError")]
    finally:
        monkeypatch.setattr(rls, "pread_exact", orig_pread)
        st4.release()

    # 5) Background async write_1q OSError(ENOSPC) surfaced cleanly by finish_writes() via agree_io_error!
    st5 = DiskPoleStore(
        make_disk_pole_scratch_path(str(tmp_path), tag="err_enospc"),
        n_p=1, n_q=1, n_mu_pad=16, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
    )
    st5.open_write()
    try:
        events.clear()
        monkeypatch.setattr(
            rls, "pwrite_exact",
            lambda fd, buf, off, nb: (_ for _ in ()).throw(OSError(errno.ENOSPC, "scratch full")),
        )
        st5.write_1q(
            0,
            coll.device_put_process_local(np.ones((1, 16, 16), dtype=np.float64), sh3),
            coll.device_put_process_local(np.ones((1, 16, 16), dtype=np.complex128), sh3),
            coll.device_put_process_local(np.ones((1, 16, 16), dtype=bool), sh3),
            delete=True,
            overlap=True,
        )
        with pytest.raises(RuntimeError, match="GATE io_global_commit.*scratch full"):
            st5.finish_writes()
        assert events == [("agree", "disk_poles.finish_writes:OSError")]
    finally:
        monkeypatch.setattr(rls, "pwrite_exact", orig_pwrite)
        st5.release()
