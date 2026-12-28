"""Unit tests for Wave 37 I/O & BSE hardening fixes (P0-1, P1-5..P1-11, P2-1, P2-2)."""
from __future__ import annotations

import gc
import weakref

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh_1x1() -> Mesh:
    jax.config.update("jax_enable_x64", True)
    dev = jax.devices("cpu")[0]
    return Mesh(np.array([[dev]]), ("x", "y"))


# ---------------------------------------------------------------------------
# P0-1: StreamedBank(kind="host") holds _STRIPE_POOL_REFS across idle recycle
# ---------------------------------------------------------------------------

def test_p0_1_streamed_bank_host_survives_release_idle_shared_executors(tmp_path):
    """StreamedBank(..., kind='host') must acquire/release _STRIPE_POOL_REFS idempotently."""
    from file_io import _rank_local_scratch as rls
    from file_io._slab_io_rank import StreamedBank

    mesh = _mesh_1x1()
    base_refs = int(rls._STRIPE_POOL_REFS)
    bank = StreamedBank(
        mesh,
        root=str(tmp_path),
        label="p0_1_host",
        kind="host",
        n_out=2,
        q=2,
        segments=((2, 2, ((0, 0, 0, 0, 2, 2),)),),
        tile=(2, 2),
    )
    try:
        assert bank.fits is True
        assert bank._pool_acquired is True
        assert int(rls._STRIPE_POOL_REFS) == base_refs + 1
        pool_before = rls._SHARED_STRIPE_POOL
        assert pool_before is not None
        assert bank._pool is pool_before

        # Stage-boundary idle recycle must NOT shut down the pool while host bank is live.
        rls._release_idle_shared_executors()
        assert rls._SHARED_STRIPE_POOL is pool_before
        assert bank._pool.submit(lambda: 42).result() == 42

        # Subsequent put / commit / read_runs succeed cleanly.
        sh = NamedSharding(mesh, P(None, None, "x", "y"))
        carry = jax.device_put(
            (np.arange(2 * 2 * 2 * 2, dtype=np.float64) + 1j).reshape(2, 2, 2, 2),
            sh,
        )
        bank.put(0, carry, [(0, 0), (1, 1)])
        bank.commit()
        got = bank.read_runs([(0, 2)])
        assert bank.check_reads() is None
        np.testing.assert_allclose(np.asarray(got), np.asarray(carry), atol=0.0)
    finally:
        bank.release()

    # Release decrements refcount once and is idempotent.
    assert int(rls._STRIPE_POOL_REFS) == base_refs
    assert bank._pool_acquired is False
    bank._release_io_resources()
    assert int(rls._STRIPE_POOL_REFS) == base_refs


# ---------------------------------------------------------------------------
# P1-5 + P2-1: Unified Lustre OST concurrency cap + ContigWriter open agree
# ---------------------------------------------------------------------------

def test_p1_5_capped_stripe_workers_scaling_and_consumers(tmp_path, monkeypatch):
    """capped_stripe_workers enforces max(1, min(requested, 256 // P)) across I/O classes."""
    from file_io import _disk_spill as ds
    from file_io import _rank_local_scratch as rls
    from file_io import _slab_io_contig as contig
    from file_io._slab_io_rank import StreamedBank

    assert rls.capped_stripe_workers(4, n_ranks=1) == 4
    assert rls.capped_stripe_workers(4, n_ranks=4) == 4
    assert rls.capped_stripe_workers(4, n_ranks=64) == 4
    assert rls.capped_stripe_workers(4, n_ranks=128) == 2
    assert rls.capped_stripe_workers(4, n_ranks=256) == 1
    assert rls.capped_stripe_workers(4, n_ranks=576) == 1
    assert rls.capped_stripe_workers(0, n_ranks=4) == 1

    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    h5_path = tmp_path / "p1_5_cap.h5"
    with h5py.File(h5_path, "w") as f:
        dset = f.create_dataset("A", data=np.zeros((2, 4, 4), dtype=np.float64))
        off = int(dset.id.get_offset())

    # Simulate P=576 on a shared filesystem -> capped_stripe_workers(4) == 1 across all I/O consumers.
    monkeypatch.setattr(rls, "fstype_of_path", lambda _p, *, mounts=None: "lustre")
    monkeypatch.setattr(rls, "_world_size", lambda: 576)
    monkeypatch.setattr(rls, "rank_local_stripe_policy", lambda: (1, 4 << 20))

    pf = contig.AsyncContiguousH5RowPrefetcher(
        str(h5_path),
        "A",
        file_offset=off,
        nq_disk=2,
        mu_logical=4,
        mu_pad=4,
        dtype=np.float64,
        mesh_xy=mesh,
        r_loc=4,
        dev_blocks=[(dev0, 0, 0, 0)],
        io_threads=4,
    )
    assert pf._io_threads == 1

    writer = contig._ContigMultiDatasetWriter(
        str(h5_path),
        mesh=mesh,
        dataset_infos={"A": (off, (2, 4, 4), np.float64)},
        io_threads=4,
    )
    try:
        assert writer._io_threads == 1
        assert writer._stripe_pool is None
    finally:
        writer.close(fsync=False, agree_errors=False)

    bank = StreamedBank(
        mesh,
        root=str(tmp_path),
        label="p1_5_bank",
        kind="host",
        n_out=1,
        q=1,
        segments=((2, 2, ((0, 0, 0, 0, 2, 2),)),),
        tile=(2, 2),
    )
    try:
        assert bank._io_threads == 1
    finally:
        bank.release()

    zs = ds.ZDiskSpill(
        n_batch=2, n_Gt=2, Q=1, c=4, g_tile=4,
        local_devices=[dev0], scratch_dir=str(tmp_path), stripe_workers=4,
    )
    try:
        assert zs._stripe_workers == 1
        assert zs._tile_pf_io_threads == 1
        arr = np.ones((1, 2, 4, 4), dtype=np.complex128)
        zs.put_batch_strip_async(0, dev0, 0, arr)
        zs.flush(agree=False)
        out = zs.read_tile_host(0, q_idx=0, agree=False)
        assert out[dev0].shape == (1, 2, 4, 4)
    finally:
        zs.close(agree=False)


def test_p2_1_contig_writer_init_agrees_on_pool_failure(tmp_path, monkeypatch):
    """_ContigMultiDatasetWriter.__init__ must call agree_io on pool acquisition failure."""
    from file_io import _slab_io_contig as contig

    mesh = _mesh_1x1()
    h5_path = tmp_path / "p2_1_fail.h5"
    with h5py.File(h5_path, "w") as f:
        dset = f.create_dataset("A", data=np.zeros((1, 2, 2), dtype=np.float64))
        off = int(dset.id.get_offset())

    agreed_calls: list[tuple[str, BaseException | None]] = []

    def _boom_pool():
        raise RuntimeError("injected pool failure")

    orig_agree = contig._ContigMultiDatasetWriter.agree_io

    def _spy_agree(self, stage, *, context_error=None, extra_error=None, full_stage=None):
        agreed_calls.append((stage, extra_error))
        return orig_agree(self, stage, context_error=context_error, extra_error=extra_error, full_stage=full_stage)

    monkeypatch.setattr(contig, "acquire_shared_stripe_pool", _boom_pool)
    monkeypatch.setattr(contig._ContigMultiDatasetWriter, "agree_io", _spy_agree)

    with pytest.raises(RuntimeError, match="injected pool failure"):
        contig._ContigMultiDatasetWriter(
            str(h5_path),
            mesh=mesh,
            dataset_infos={"A": (off, (1, 2, 2), np.float64)},
        )
    assert len(agreed_calls) == 1
    assert agreed_calls[0][0] == "open"
    assert isinstance(agreed_calls[0][1], RuntimeError)


# ---------------------------------------------------------------------------
# P1-7: Disjoint dirty extents do NOT merge across a 4 GiB gap
# ---------------------------------------------------------------------------

def test_p1_7_disjoint_dirty_extents_do_not_span_4gib_gap(tmp_path, monkeypatch):
    """_trailing_evict_after_write coalesces nearby extents (<= 4 MiB) but never spans 4 GiB."""
    from file_io import _rank_local_scratch as rls

    kicks: list[tuple[int, int]] = []
    evicts: list[tuple[int, int]] = []
    monkeypatch.setattr(rls, "sync_file_range_kick", lambda fd, off, nb: (kicks.append((int(off), int(nb))) or True))
    monkeypatch.setattr(rls, "evict_written_range", lambda fd, off, nb: evicts.append((int(off), int(nb))))
    monkeypatch.setattr(rls, "_should_evict_page_cache", lambda **kw: False)
    monkeypatch.setattr(rls, "_UNEVICTED_DIRTY_CAP_BYTES", 8192)

    sc = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="p1_7_gap", total_bytes=16384, max_stage_bytes=16384,
    )
    try:
        four_gib = 4 << 30
        sc._trailing_evict_after_write(123, 0, 4096)
        assert sc._dirty_extents == [(0, 4096)]
        assert evicts == []

        # Second write 4 GiB away hits cap=8192 -> MUST evict TWO disjoint extents, NOT (0, 4 GiB + 4096)!
        sc._trailing_evict_after_write(123, four_gib, 4096)
        assert evicts == [(0, 4096), (four_gib, 4096)]
        assert sc._dirty_extents == []
        assert sc._unevicted_bytes == 0

        # Nearby writes within <= 4 MiB DO coalesce into one extent.
        evicts.clear()
        sc._trailing_evict_after_write(123, 0, 4096)
        sc._trailing_evict_after_write(123, 8192, 4096)  # gap = 4096 <= 4 MiB
        assert evicts == [(0, 12288)]
    finally:
        sc.close(agree=False)


# ---------------------------------------------------------------------------
# P1-6: QDiskSpill.put_cols_async / put_subtile_batch_async dirty cap eviction
# ---------------------------------------------------------------------------

def test_p1_6_qdiskspill_put_cols_and_subtile_bound_dirty_cache(tmp_path, monkeypatch):
    """QDiskSpill tracks accumulated dirty bytes and kicks+evicts once crossing cap."""
    from file_io import _disk_spill as ds
    from file_io import _rank_local_scratch as rls

    kicks: list[tuple[int, int]] = []
    evicts: list[tuple[int, int]] = []
    monkeypatch.setattr(rls, "sync_file_range_kick", lambda fd, off, nb: (kicks.append((int(off), int(nb))) or True))
    monkeypatch.setattr(rls, "evict_written_range", lambda fd, off, nb: evicts.append((int(off), int(nb))))
    monkeypatch.setattr(rls, "_should_evict_page_cache", lambda **kw: False)
    # 16 rows x 4 cols x 16 bytes = 1024 B per half-width write; set cap = 2048 B.
    monkeypatch.setattr(rls, "_UNEVICTED_DIRTY_CAP_BYTES", 2048)

    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    sh = NamedSharding(mesh, P(None, "x", "y"))
    sp = ds.QDiskSpill((2, 16, 8), np.complex128, sh, scratch_dir=str(tmp_path), tag="p1_6")
    try:
        # 1) put_cols_async: first 1024 B write stays below cap (no stall), second crosses 2048 B -> evicts!
        half_a = (np.arange(16 * 4, dtype=np.float64) + 1j).reshape(16, 4)
        half_b = (np.arange(16 * 4, dtype=np.float64) + 2j).reshape(16, 4)
        sp.put_cols_async(0, dev0, 0, half_a, np.arange(4), np.arange(4))
        sp._scratch.drain_all_writes()
        assert len(evicts) == 0
        assert sp._unevicted_write_bytes == 1024

        sp.put_cols_async(0, dev0, 0, half_b, np.arange(4), np.arange(4, 8))
        sp._scratch.drain_all_writes()
        assert len(kicks) >= 1 and len(evicts) >= 1
        assert sp._unevicted_write_bytes == 0

        # 2) put_subtile_batch_async partial columns (c0 + w < nc_tot) also obey dirty cap!
        kicks.clear()
        evicts.clear()
        sub = (np.arange(16 * 4, dtype=np.float64) + 3j).reshape(16, 4)
        sp.put_subtile_batch_async([(1, dev0, 0, 0, sub)])
        sp._scratch.drain_all_writes()
        assert len(evicts) == 0 and sp._unevicted_write_bytes == 1024

        sp.put_subtile_batch_async([(1, dev0, 0, 2, sub)])
        sp._scratch.drain_all_writes()
        assert len(kicks) >= 1 and len(evicts) >= 1
        assert sp._unevicted_write_bytes == 0

        # Data parity check on q=0 after eviction.
        got = sp.get_slot_host(0, agree=False)[dev0][0]
        np.testing.assert_allclose(got[:, :4], half_a, atol=0.0)
        np.testing.assert_allclose(got[:, 4:], half_b, atol=0.0)
    finally:
        sp.close(agree=False)


# ---------------------------------------------------------------------------
# P1-10: Bucketed room in _agreed_w_room_limit and hoisted room in _make_w/_w_plan
# ---------------------------------------------------------------------------

def test_p1_10_bse_stack_matvec_bucketed_room_and_no_trace_collective(monkeypatch):
    """_agreed_w_room_limit uses bucketed=True and _make_w hoists room outside tracing."""
    from bse import bse_stack_matvec as bsm
    from lxkit import memory

    seen_bucketed: list[bool] = []
    monkeypatch.setattr(memory, "run", lambda: {"budget": 16 << 30})
    monkeypatch.setattr(
        memory,
        "room_or_none",
        lambda room_bytes=None, *, bucketed=False: (seen_bucketed.append(bool(bucketed)), 8 << 30)[1],
    )
    lim = bsm._agreed_w_room_limit(16 << 30)
    assert lim > 0
    assert seen_bucketed == [True]

    # Verify make_w_term (called inside @lru_cache in tdagw) AND build_bse_stack_matvec
    # (called inside @lru_cache in absorption_haydock) issue ZERO room collectives at
    # build time and ZERO times during trace!
    seen_bucketed.clear()
    mesh = _mesh_1x1()
    w_term = bsm.make_w_term(mesh, 1, 1, 1)
    assert seen_bucketed == []

    _applier = bsm.build_bse_stack_matvec(mesh, 1, 1, 1)
    assert _applier is not None
    assert seen_bucketed == []

    # Fail if room_or_none is called during tracing!
    def _forbid_trace_room(*_a, **_k):
        raise AssertionError("memory.room_or_none called inside traced _w_plan!")

    monkeypatch.setattr(memory, "room_or_none", _forbid_trace_room)
    monkeypatch.setattr(memory, "book", lambda *_a, **_k: None)
    monkeypatch.setattr(memory, "admit", lambda *_a, **_k: None)

    X = jax.device_put(jnp.ones((1, 2, 2, 1), dtype=jnp.complex128), NamedSharding(mesh, P(None, "x", "y", None)))
    psi_c = jax.device_put(jnp.ones((1, 2, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(None, None, None, "x")))
    psi_v = jax.device_put(jnp.ones((1, 2, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(None, None, None, "y")))
    W_R = jax.device_put(jnp.ones((2, 2, 1, 1, 1), dtype=jnp.float64), NamedSharding(mesh, P("x", "y", None, None, None)))
    out = jax.jit(w_term)(X, psi_c, psi_v, W_R)
    assert out.shape == X.shape


# ---------------------------------------------------------------------------
# P1-8: Bucketed/snapped _cap_refit_r_chunk + tail r_carrier pre-pad parity
# ---------------------------------------------------------------------------

def test_p1_8_vq_interp_snapped_r_chunk_and_tail_r_pad_parity():
    """_cap_refit_r_chunk snaps power-of-2 room caps; pre-padding tail r matches post-padding."""
    from bse import vq_interp

    # 0.10 * 32e9 = 3.2e9 -> snapped down to 2^31 = 2_147_483_648;
    # 2_147_483_648 // (8000 * 60 * 32 * 16) = 8 (invariant under small room jitter!).
    r1 = vq_interp._cap_refit_r_chunk(2048, 262_144, 8000, 60, 32, 32e9)
    r2 = vq_interp._cap_refit_r_chunk(2048, 262_144, 8000, 60, 32, 33e9)
    assert r1 == r2 == 8

    # Pre-padding basis_chunk and psi_n from tail r_cur=6 to r_target=16 produces bit-equal Z!
    mesh = _mesh_1x1()
    rng = np.random.default_rng(37)
    nk, nb, ns, n_mu, rank, n_band, b_q = 2, 3, 1, 4, 5, 2, 2
    r_cur, r_tgt = 6, 16
    c_m = jnp.asarray(rng.standard_normal((b_q, nk, rank, nb)) + 1j * rng.standard_normal((b_q, nk, rank, nb)))
    basis = jnp.asarray(rng.standard_normal((rank, ns, r_cur)) + 1j * rng.standard_normal((rank, ns, r_cur)))
    psi_n = jnp.asarray(rng.standard_normal((nk, n_band, ns, r_cur)) + 1j * rng.standard_normal((nk, n_band, ns, r_cur)))
    x4 = jnp.asarray(rng.standard_normal((b_q, nk, nb, n_band, n_mu)) + 1j * rng.standard_normal((b_q, nk, nb, n_band, n_mu)))

    z_ref = vq_interp._refit_pad_z_r_fn(r_cur, r_tgt)(
        vq_interp._refit_batched_z_kernel(nk, nb, ns, n_mu, rank, n_band, r_cur, stored=False)(
            c_m, basis, psi_n, x4
        )
    )
    basis_pad = vq_interp._refit_pad_last_axis_fn(mesh, P(None, None, ("y", "x")), 3, r_cur, r_tgt)(basis)
    psi_pad = vq_interp._refit_pad_last_axis_fn(mesh, P(None, None, None, ("y", "x")), 4, r_cur, r_tgt)(psi_n)
    z_pre = vq_interp._refit_batched_z_kernel(nk, nb, ns, n_mu, rank, n_band, r_tgt, stored=False)(
        c_m, basis_pad, psi_pad, x4
    )
    assert z_pre.shape == z_ref.shape == (b_q, n_mu, r_tgt)
    np.testing.assert_allclose(np.asarray(z_pre), np.asarray(z_ref), atol=1e-13)
    np.testing.assert_array_equal(np.asarray(z_pre[:, :, r_cur:]), 0.0)


# ---------------------------------------------------------------------------
# P1-11: Free dead V_ongrid & V_q_* safely with aliasing guard
# ---------------------------------------------------------------------------

def test_p1_11_release_dead_exchange_arrays_with_aliasing_guard():
    """_release_dead_exchange_arrays deletes dead V_q_* and preserves aliased live operands."""
    from types import SimpleNamespace
    from bse.exciton_bands import _release_dead_exchange_arrays

    v_full = jnp.ones((4, 4, 2, 2, 2), dtype=jnp.complex128)
    v_irr_vals = jnp.ones((3, 4, 4), dtype=jnp.complex128)
    v_irr = SimpleNamespace(values=v_irr_vals)
    v_q0 = jnp.ones((4, 4), dtype=jnp.complex128)
    v_stack = jnp.ones((2, 4, 4), dtype=jnp.complex128)
    v_aliased = v_q0  # intentionally aliased to live data["V_q0"]

    data = {
        "V_q_full": v_full,
        "V_q_irr": v_irr,
        "V_q_coarse": v_aliased,
        "V_q0": v_q0,
    }
    n_del = _release_dead_exchange_arrays(data, v_full, keep=(v_stack,))
    assert n_del == 2
    assert "V_q_full" not in data and "V_q_irr" not in data and "V_q_coarse" not in data
    assert v_full.is_deleted()
    assert v_irr_vals.is_deleted()
    # Aliased live operands MUST survive untouched.
    assert not v_q0.is_deleted()
    assert not v_stack.is_deleted()


# ---------------------------------------------------------------------------
# P2-2: Weak-keyed & bounded _ARNOLDI_CACHE / _BLOCK_ARNOLDI_CACHE
# ---------------------------------------------------------------------------

def test_p2_2_arnoldi_caches_weak_eviction_and_lru_bound():
    """_ARNOLDI_CACHE and _BLOCK_ARNOLDI_CACHE evict on matvec GC and stay <= 16 entries."""
    from bse import bse_gmres

    assert isinstance(bse_gmres._ARNOLDI_CACHE, weakref.WeakKeyDictionary)
    assert isinstance(bse_gmres._BLOCK_ARNOLDI_CACHE, weakref.WeakKeyDictionary)

    def _mk_mv():
        def _mv(x, *_ops):
            return 2.0 * x
        return _mv

    mv1 = _mk_mv()
    seed = jnp.ones((2, 1, 2, 2, 1), dtype=jnp.complex128)
    diag = jnp.ones((2, 1, 2, 2, 1), dtype=jnp.complex128)
    fn1 = bse_gmres._get_deflation_arnoldi(mv1, seed, n_arnoldi=2)
    assert fn1 is bse_gmres._get_deflation_arnoldi(mv1, seed, n_arnoldi=2)
    # Run once to verify weakref closure traces & compiles cleanly.
    v_out, h_out = fn1(seed, diag, jnp.asarray(0.5j, dtype=jnp.complex128), ())
    assert v_out.shape[0] == 3 and h_out.shape == (3, 2)

    seeds_blk = jnp.ones((2, 2, 2, 2, 1), dtype=jnp.complex128)
    bfn1 = bse_gmres._get_block_deflation_arnoldi(mv1, seeds_blk, n_steps=1)
    assert bfn1 is bse_gmres._get_block_deflation_arnoldi(mv1, seeds_blk, n_steps=1)
    bv_out, bh_out = bfn1(seeds_blk, diag, ())
    assert bv_out.shape[0] == 4 and bh_out.shape == (4, 2)

    # Bound check: > 16 distinct n_arnoldi / n_steps entries stay capped at <= 16.
    for m in range(1, 22):
        bse_gmres._get_deflation_arnoldi(mv1, seed, n_arnoldi=m)
        bse_gmres._get_block_deflation_arnoldi(mv1, seeds_blk, n_steps=m)
    assert len(bse_gmres._ARNOLDI_CACHE[mv1]) <= 16
    assert len(bse_gmres._BLOCK_ARNOLDI_CACHE[mv1]) <= 16

    # Dropping matvec + GC MUST auto-evict from both weak caches (zero leak!).
    mv1_wref = weakref.ref(mv1)
    del fn1, bfn1, mv1
    gc.collect()
    assert mv1_wref() is None
    assert len(bse_gmres._ARNOLDI_CACHE) == 0
    assert len(bse_gmres._BLOCK_ARNOLDI_CACHE) == 0


# ---------------------------------------------------------------------------
# Fix Pass 3 (H1): QDiskSpill._flush_local_state concurrency race & Arnoldi ephemeral callables
# ---------------------------------------------------------------------------

def test_h1_qdiskspill_flush_drains_inflight_partial_writes_across_reset(tmp_path, monkeypatch):
    """_flush_local_state drains in-flight partial-column writes before clearing dirty extents."""
    import threading
    from file_io import _disk_spill as ds
    from file_io import _rank_local_scratch as rls

    kicks: list[tuple[int, int]] = []
    evicts: list[tuple[int, int]] = []
    monkeypatch.setattr(rls, "sync_file_range_kick", lambda fd, off, nb: (kicks.append((int(off), int(nb))) or True))
    monkeypatch.setattr(rls, "evict_written_range", lambda fd, off, nb: evicts.append((int(off), int(nb))))
    monkeypatch.setattr(rls, "_should_evict_page_cache", lambda **kw: False)
    monkeypatch.setattr(rls, "_UNEVICTED_DIRTY_CAP_BYTES", 1 << 20)

    mesh = _mesh_1x1()
    dev0 = mesh.local_devices[0]
    sh = NamedSharding(mesh, P(None, "x", "y"))
    sp = ds.QDiskSpill((2, 16, 8), np.complex128, sh, scratch_dir=str(tmp_path), tag="h1_race")
    try:
        entered_write = threading.Event()
        allow_finish = threading.Event()
        orig_pwrite = sp._scratch._pwrite_direct_aware
        orig_drain = sp._scratch.drain_all_writes
        drained_inside_flush: list[bool] = []

        def _gated_pwrite(*args, **kwargs):
            entered_write.set()
            assert allow_finish.wait(timeout=5.0), "in-flight write was never released by drain_all_writes"
            return orig_pwrite(*args, **kwargs)

        def _spy_drain():
            drained_inside_flush.append(True)
            allow_finish.set()
            return orig_drain()

        monkeypatch.setattr(sp._scratch, "_pwrite_direct_aware", _gated_pwrite)
        monkeypatch.setattr(sp._scratch, "drain_all_writes", _spy_drain)

        sub = (np.arange(16 * 4, dtype=np.float64) + 5j).reshape(16, 4)
        sp.put_subtile_batch_async([(0, dev0, 0, 0, sub)])
        assert entered_write.wait(timeout=5.0)
        # Worker is mid-write: neither deferred slots nor unevicted extents are populated yet!
        assert not sp._deferred_evict_slots
        assert sp._unevicted_write_extents == []

        # reset_for_reuse() calls _flush_local_state() FIRST; it must drain the in-flight write
        # BEFORE checking dirty extents so zero stale extents leak past reset_for_reuse().
        sp.reset_for_reuse((2, 16, 8), np.complex128, sh, agree=False)
        assert drained_inside_flush
        assert sp._unevicted_write_extents == []
        assert sp._unevicted_write_bytes == 0
        assert len(kicks) >= 1

        # Also verify _MAX_DIRTY_EXTENTS overflow eviction in _record_deferred_write_dirty.
        monkeypatch.setattr(rls, "_MAX_DIRTY_EXTENTS", 2)
        evicts.clear()
        fd = sp._scratch.fd
        assert fd is not None
        gap = 8 << 20  # > 4 MiB coalesce gap -> disjoint extents
        sp._record_deferred_write_dirty(fd, 0, 4096, 4096)
        sp._record_deferred_write_dirty(fd, gap, gap + 4096, 4096)
        assert len(sp._unevicted_write_extents) == 2 and evicts == []
        sp._record_deferred_write_dirty(fd, 2 * gap, 2 * gap + 4096, 4096)
        assert evicts == [(0, 4096), (gap, 4096)]
        assert sp._unevicted_write_extents == [(2 * gap, 2 * gap + 4096)]
        assert sp._unevicted_write_bytes == 4096

        # _release_io_resources clears tracked dirty extents/bytes cleanly.
        sp._release_io_resources()
        assert sp._unevicted_write_extents == []
        assert sp._unevicted_write_bytes == 0
    finally:
        sp.close(agree=False)


def test_h1_arnoldi_inline_ephemeral_bound_method_lambda_and_partial():
    """_get_deflation_arnoldi / _get_block_deflation_arnoldi work on inline bound methods, lambdas & partials."""
    from functools import partial
    from bse import bse_gmres

    class _Op:
        def __init__(self, scale: float):
            self.scale = scale

        def mv(self, x, *_ops):
            return self.scale * x

    def _scaled_mv(scale, x, *_ops):
        return scale * x

    op = _Op(2.5)
    seed = jnp.ones((2, 1, 2, 2, 1), dtype=jnp.complex128)
    seeds_blk = jnp.ones((2, 2, 2, 2, 1), dtype=jnp.complex128)
    diag = jnp.ones((2, 1, 2, 2, 1), dtype=jnp.complex128)
    z = jnp.asarray(0.5j, dtype=jnp.complex128)

    # 1. Inline bound method (ephemeral method object created on attribute lookup) — call & .lower()!
    v_bm, h_bm = bse_gmres._get_deflation_arnoldi(op.mv, seed, n_arnoldi=2)(seed, diag, z, ())
    assert v_bm.shape[0] == 3 and h_bm.shape == (3, 2)
    low_bm = bse_gmres._get_deflation_arnoldi(op.mv, seed, n_arnoldi=2).lower(seed, diag, z, ())
    assert low_bm is not None

    bv_bm, bh_bm = bse_gmres._get_block_deflation_arnoldi(op.mv, seeds_blk, n_steps=1)(seeds_blk, diag, ())
    assert bv_bm.shape[0] == 4 and bh_bm.shape == (4, 2)
    blow_bm = bse_gmres._get_block_deflation_arnoldi(op.mv, seeds_blk, n_steps=1).lower(seeds_blk, diag, ())
    assert blow_bm is not None

    # 2. Inline lambda and functools.partial — never GC-crashes before trace!
    v_lam, h_lam = bse_gmres._get_deflation_arnoldi(
        lambda x, *_ops: 3.0 * x, seed, n_arnoldi=2,
    )(seed, diag, z, ())
    assert v_lam.shape[0] == 3 and h_lam.shape == (3, 2)

    v_par, h_par = bse_gmres._get_deflation_arnoldi(
        partial(_scaled_mv, 4.0), seed, n_arnoldi=2,
    )(seed, diag, z, ())
    assert v_par.shape[0] == 3 and h_par.shape == (3, 2)

    bv_lam, bh_lam = bse_gmres._get_block_deflation_arnoldi(
        lambda x, *_ops: 3.0 * x, seeds_blk, n_steps=1,
    )(seeds_blk, diag, ())
    assert bv_lam.shape[0] == 4 and bh_lam.shape == (4, 2)

    # Ephemeral callables leave zero leaked entries in the weak caches once calls complete.
    del low_bm, blow_bm
    gc.collect()
    assert len(bse_gmres._ARNOLDI_CACHE) == 0
    assert len(bse_gmres._BLOCK_ARNOLDI_CACHE) == 0
