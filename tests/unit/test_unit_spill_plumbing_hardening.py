"""Unit regression tests for Builder S1A host spill consolidation & P0/P1 hardening.

Covers every P0 & P1 defect fixed in S1A:
- P0-1: ``staged_q_sweep`` single canonical disk flush agreement & caller-owned output lifetime.
- P0-2: ``AsyncQHostWriter`` agrees ALL registered disk spills (even on first error or closed),
        ``AsyncQStoreWriter`` eager inner init before first submit, ``_enqueue_host_copy`` drain.
- P0-3: ``QDiskSpillRowView`` delegates ``agree_io`` / ``record_io_error`` / ``worker_err`` and
        surfaces POSIX ``EIO`` instead of silently returning corrupt buffers.
- P0-4: ``_open_disk_strip_reader`` synchronously drains in-flight tokens and calls ``agree_io``
        when consumer loop raises (no GC-deferred generator finalization).
- P0-5: Agreed ``QDiskSpill`` reads across ``slice_host_spill``, ``_stream_q_slice_to_device``,
        ``restore_q_host_spill``, ``restore_q_host_spill_streaming``, and ``DiskQStore.get_device``.
- P0-7: ``DiskPoleSource`` uniform ``_inv_populated_qs`` invalidation, symmetric ``release()``,
        and ``BaseException`` handling before ``_agree_error`` / ``agree_io``.
- P0-8: ``_stream_disk_nd_slot`` single-compile cached ``dynamic_slice`` (zero raw ``sub[sl]``).
- P1-1: ``_get_host_copy_pool`` fixed-capacity singleton (never shuts down a live pool).
- P1-2: Leak-free cleanup in ``write_q_host_subtile``, ``put_local_device_shards``, and
        ``restart_q_storage._CaptureScope.__exit__``.
- P1-3: ``stream_q_host_subtile_4d`` respects ``subtile_total_bytes <= eff_cap`` when ``mesh is None``.
- P1-4: ``view_q_spill_rows`` leading-q & ``None`` guards, ``_HostSpillQView.slot_valid`` rank check,
        ``write_q_host_subtile`` partial zero-init & disk ``strip_cap // n_loc_devs``, and
        ``allocate_q_spill_output`` cross-rank agreed tier verdict.
"""
from __future__ import annotations

import concurrent.futures
import errno
import inspect
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, SingleDeviceSharding

from common import collectives as coll, host_spill as hs, q_store, q_sweep
from file_io.slab_io import QDiskSpill


def _mesh2x2() -> Mesh:
    devs = np.array(jax.devices()[:4]).reshape(2, 2)
    return Mesh(devs, ("x", "y"))


def _put_sharded(arr_np: np.ndarray, sh: NamedSharding) -> jax.Array:
    return coll.device_put_process_local(arr_np, sh)


# ---------------------------------------------------------------------------
# P0-1: staged_q_sweep single canonical flush & caller-owned output protection
# ---------------------------------------------------------------------------

def test_p0_1_staged_q_sweep_disk_single_agree_and_no_premature_caller_close(tmp_path, monkeypatch):
    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(101)
    ref = rng.standard_normal((3, 4, 4)).astype(np.float64)

    agreed: list[tuple[BaseException | None, str, str]] = []
    monkeypatch.setattr(
        coll, "agree_io_error",
        lambda err, *, path, stage: agreed.append((err, str(path), str(stage))),
    )

    # A) Owned writer, normal completion -> agree_io runs EXACTLY ONCE (no duplicate manual flush).
    with QDiskSpill((3, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p01_ok") as ds:
        agreed.clear()
        q_sweep.staged_q_sweep(
            [0, 1, 2],
            mesh_xy=mesh,
            outputs=(ds,),
            step_fn=lambda _ins, qc, _pc, _rel: _put_sharded(ref[qc[0] : qc[0] + 1], sh),
        )
        flush_calls = [ev for ev in agreed if ev[2] == "q_disk_spill.flush"]
        assert len(flush_calls) == 1, f"Expected 1 canonical flush agreement, got {flush_calls}"
        assert flush_calls[0][0] is None

    # B) Owned writer, 1-rank exception in step_fn -> agree_io runs EXACTLY ONCE with the error.
    with QDiskSpill((3, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p01_err") as ds_err:
        agreed.clear()

        def _boom(_ins, qc, _pc, _rel):
            if qc[0] == 1:
                raise RuntimeError("rank0_step_boom")
            return _put_sharded(ref[qc[0] : qc[0] + 1], sh)

        with pytest.raises(RuntimeError, match="rank0_step_boom"):
            q_sweep.staged_q_sweep(
                [0, 1, 2],
                mesh_xy=mesh,
                outputs=(ds_err,),
                step_fn=_boom,
                cleanup_outputs_on_error=False,
            )
        flush_calls = [ev for ev in agreed if ev[2] == "q_disk_spill.flush"]
        assert len(flush_calls) == 1, f"Expected 1 flush agreement on error, got {flush_calls}"
        assert isinstance(flush_calls[0][0], RuntimeError)

    # C) Caller-owned async_writer + error inside step_fn: staged_q_sweep must NOT close
    #    the caller-owned disk output before async_writer.__exit__ executes!
    with QDiskSpill((3, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p01_caller") as ds_caller:
        agreed.clear()
        closed_at_writer_exit: list[bool] = []

        class _SpyWriter(coll.AsyncQHostWriter):
            def __exit__(self, exc_type, exc, tb):
                closed_at_writer_exit.append(bool(ds_caller.closed))
                return super().__exit__(exc_type, exc, tb)

        with pytest.raises(ValueError, match="caller_step_fail"):
            with _SpyWriter() as wr:
                q_sweep.staged_q_sweep(
                    [0, 1, 2],
                    mesh_xy=mesh,
                    outputs=(ds_caller,),
                    async_writer=wr,
                    cleanup_outputs_on_error=True,
                    step_fn=lambda *_a: (_ for _ in ()).throw(ValueError("caller_step_fail")),
                )
        assert closed_at_writer_exit == [False], "Caller-owned QDiskSpill closed before async_writer.__exit__!"
        flush_calls = [ev for ev in agreed if ev[2] == "q_disk_spill.flush"]
        assert len(flush_calls) == 1
        assert isinstance(flush_calls[0][0], ValueError)


# ---------------------------------------------------------------------------
# P0-2: AsyncQHostWriter multi-spill agreement, AsyncQStoreWriter eager init,
#       and _enqueue_host_copy future drain
# ---------------------------------------------------------------------------

def test_p0_2_async_writer_agrees_all_disk_spills_even_when_first_raises_or_closed(tmp_path, monkeypatch):
    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    with (
        QDiskSpill((2, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p02_a") as ds1,
        QDiskSpill((2, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p02_b") as ds2,
    ):
        # A) Spill 1 raises RuntimeError during agree_io -> spill 2 MUST still run agree_io!
        agreed_paths: list[str] = []

        def _fake_agree(err, *, path, stage):
            agreed_paths.append(str(path))
            if str(path) == ds1._agree_path and stage == "q_disk_spill.flush":
                raise RuntimeError("peer_failed_on_ds1")

        monkeypatch.setattr(coll, "agree_io_error", _fake_agree)
        with pytest.raises(RuntimeError, match="peer_failed_on_ds1"):
            with coll.AsyncQHostWriter(disk_spills=[ds1, ds2]):
                pass
        assert agreed_paths == [ds1._agree_path, ds2._agree_path], (
            f"AsyncQHostWriter stopped early instead of agreeing all disk spills: {agreed_paths}"
        )

        # B) Spill 1 is already closed -> AsyncQHostWriter.__exit__ MUST NOT skip agree_io!
        agreed_paths.clear()
        monkeypatch.setattr(
            coll, "agree_io_error",
            lambda err, *, path, stage: agreed_paths.append(str(path)),
        )
        ds1.close(agree=False)
        assert ds1.closed is True
        with coll.AsyncQHostWriter(disk_spills=[ds1, ds2]):
            pass
        assert agreed_paths == [ds1._agree_path, ds2._agree_path]


def test_p0_2_async_q_store_writer_eager_agree_and_enqueue_host_copy_drain(tmp_path, monkeypatch):
    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    agreed: list[tuple[BaseException | None, str, str]] = []
    monkeypatch.setattr(
        coll, "agree_io_error",
        lambda err, *, path, stage: agreed.append((err, str(path), str(stage))),
    )

    with QDiskSpill((2, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p02_qs") as ds:
        store = q_store.wrap_q_store(ds)

        # A) Disk store passed in __init__, raise BEFORE first submit -> agrees!
        agreed.clear()
        with pytest.raises(ValueError, match="before_submit_init"):
            with q_store.AsyncQStoreWriter(store):
                raise ValueError("before_submit_init")
        assert len(agreed) == 1 and agreed[0][2] == "q_disk_spill.flush"

        # B) Registered inside `with` block BEFORE first submit -> eager inner init agrees!
        agreed.clear()
        with pytest.raises(ValueError, match="before_submit_reg"):
            with q_store.AsyncQStoreWriter() as wr:
                wr.register_disk_spill(store)
                assert wr._inner is not None
                raise ValueError("before_submit_reg")
        assert len(agreed) == 1 and agreed[0][2] == "q_disk_spill.flush"

    # C) Device-only AsyncQStoreWriter stays lazy (_inner is None).
    dev_store = q_store.allocate_q_store((2, 4, 4), np.float64, sh, tier="device")
    with q_store.AsyncQStoreWriter(dev_store) as wr_dev:
        assert wr_dev._inner is None
        assert wr_dev.d2h_done_on_submit is True
    dev_store.release()

    # D) _enqueue_host_copy drains remaining futures cleanly on error (Rule 3B = 0).
    wr_copy = coll.AsyncQHostWriter()
    done_ev = threading.Event()
    bad_fut: concurrent.futures.Future = concurrent.futures.Future()
    bad_fut.set_exception(RuntimeError("prior_copy_failed"))
    slow_fut: concurrent.futures.Future = concurrent.futures.Future()

    def _finish_slow():
        done_ev.set()
        slow_fut.set_result(None)

    t = threading.Timer(0.02, _finish_slow)
    t.start()
    try:
        wr_copy._copy_futs = [bad_fut, slow_fut]
        dst = np.zeros((2, 2), dtype=np.float64)
        src = np.ones((2, 2), dtype=np.float64)
        with pytest.raises(RuntimeError, match="prior_copy_failed"):
            wr_copy._enqueue_host_copy([(dst, src)], async_copy=True)
        assert slow_fut.done() and done_ev.is_set()
        assert wr_copy._copy_futs == []
    finally:
        t.cancel()
        wr_copy.close(suppress_error=True)


# ---------------------------------------------------------------------------
# P0-3: QDiskSpillRowView error delegation & EIO surfacing
# ---------------------------------------------------------------------------

def test_p0_3_qdiskspill_row_view_delegates_agree_io_and_surfaces_eio(tmp_path):
    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(303)
    ref = rng.standard_normal((3, 4, 4)).astype(np.float64)

    with QDiskSpill((3, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p03") as ds:
        coll.write_q_host_slice(ds, 0, _put_sharded(ref, sh), delete=True)
        ds.flush(agree=False)
        rv = coll.view_q_spill_rows(ds, [0, 2])
        assert isinstance(rv, coll.QDiskSpillRowView)

        # Direct delegation of record_io_error / current_io_error / worker_err / _worker_err
        eio = OSError(errno.EIO, "simulated_row_view_eio")
        rv.record_io_error(eio)
        assert ds.current_io_error() is eio
        assert rv.current_io_error() is eio
        assert rv.worker_err is eio
        assert rv._worker_err is eio

        # _open_disk_strip_reader over QDiskSpillRowView MUST surface EIO via agree_io!
        row_bytes = int(ds.local_shape[2]) * np.dtype(np.float64).itemsize
        tasks = [((0,), 0, 0, (1, 1, int(ds.local_shape[2])))]
        with pytest.raises(RuntimeError, match="simulated_row_view_eio"):
            with hs._open_disk_strip_reader(rv, tasks, stage="q_disk_spill.test_rv") as strips:
                for _meta, _bm in strips:
                    pass
        assert ds.current_io_error() is None  # cleared after agreement


# ---------------------------------------------------------------------------
# P0-4: _open_disk_strip_reader synchronous drain & agreement on loop exception
# ---------------------------------------------------------------------------

def test_p0_4_open_disk_strip_reader_synchronously_drains_and_agrees_on_loop_exception():
    assert not hasattr(hs, "_iter_disk_read_strips")
    assert not hasattr(coll, "_iter_disk_read_strips")

    events: list[tuple] = []

    class _MockDiskSpill:
        _agree_path = "/fake/p04.bin"

        def __init__(self):
            self._seq = 0
            self.submitted: list[int] = []
            self.finished: list[int] = []
            self.agreed: list[tuple[str, BaseException | None]] = []

        def submit_read_strip(self, q, off, sh, *, dontneed=True):
            tok = self._seq
            self._seq += 1
            self.submitted.append(tok)
            events.append(("submit", tok))
            return tok

        def finish_read_strip(self, tok, *, agree=False, raise_err=True, dontneed=True):
            self.finished.append(tok)
            events.append(("finish", tok))
            return {"dev0": np.zeros((1, 2, 2), dtype=np.float64)}

        def agree_io(self, stage, *, context_error=None, extra_error=None, full_stage=None):
            self.agreed.append((full_stage or stage, context_error))
            events.append(("agree", context_error))

    sp = _MockDiskSpill()
    tasks = [(i, i, 0, (1, 2, 2)) for i in range(4)]
    with pytest.raises(ValueError, match="consumer_loop_boom"):
        with hs._open_disk_strip_reader(sp, tasks, stage="q_disk_spill.p04") as strips:
            for meta, _bm in strips:
                if meta == 1:
                    raise ValueError("consumer_loop_boom")

    # Immediately on exiting `with` (zero GC needed!), every submitted token was drained
    # and agree_io ran synchronously with the consumer exception.
    assert set(sp.finished) == set(sp.submitted), f"Undrained tokens: {sp.submitted} vs {sp.finished}"
    assert len(sp.agreed) == 1
    assert sp.agreed[0][0] == "q_disk_spill.p04"
    assert isinstance(sp.agreed[0][1], ValueError)
    assert events[-1][0] == "agree"


# ---------------------------------------------------------------------------
# P0-5: Agreed QDiskSpill reads across all read/restore paths
# ---------------------------------------------------------------------------

def test_p0_5_agreed_qdiskspill_reads_on_single_rank_failure(tmp_path, monkeypatch):
    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(505)
    ref = rng.standard_normal((2, 4, 4)).astype(np.float64)

    with QDiskSpill((2, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p05") as ds:
        coll.write_q_host_slice(ds, 0, _put_sharded(ref, sh), delete=True)
        ds.flush(agree=False)

        agreed: list[tuple[BaseException | None, str]] = []
        monkeypatch.setattr(
            coll, "agree_io_error",
            lambda err, *, path, stage: agreed.append((err, str(stage))),
        )
        orig_get = ds.get_slot_host

        def _fail_get(q_idx, *, agree=True):
            raise OSError(errno.EIO, f"disk_read_boom_q{q_idx}")

        # 0) Hot-loop default slice_host_spill(ds, 0, 1) avoids per-q collective barriers on healthy reads
        agreed.clear()
        ok_arr = coll.slice_host_spill(ds, 0, 1)
        assert agreed == []
        ok_arr.delete()

        # 1) slice_host_spill (1q direct & multi-q) with explicit agree=True
        monkeypatch.setattr(ds, "get_slot_host", _fail_get)
        for q0, q1 in ((0, 1), (0, 2)):
            agreed.clear()
            with pytest.raises(OSError, match="disk_read_boom"):
                coll.slice_host_spill(ds, q0, q1, agree=True)
            assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)

        # 2) DiskQStore.get_device with explicit agree=True
        store = q_store.wrap_q_store(ds)
        agreed.clear()
        with pytest.raises(OSError, match="disk_read_boom"):
            store.get_device(0, 1, agree=True)
        assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)

        # 3) _stream_q_slice_to_device (1q direct + multi-q whole-slot) with explicit agree=True
        monkeypatch.setattr(coll, "_is_cpu_devices", lambda _d: False)
        for q0, q1 in ((0, 1), (0, 2)):
            agreed.clear()
            with pytest.raises(OSError, match="disk_read_boom"):
                coll._stream_q_slice_to_device(ds, q0, q1, agree=True)
            assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)

        # 4) restore_q_host_spill & restore_q_host_spill_streaming (consume=False -> 1 agree_io)
        agreed.clear()
        with pytest.raises(OSError, match="disk_read_boom"):
            coll.restore_q_host_spill(ds, consume=False)
        assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)

        agreed.clear()
        with pytest.raises(OSError, match="disk_read_boom"):
            coll.restore_q_host_spill_streaming(ds, consume=False)
        assert len(agreed) == 1 and isinstance(agreed[0][0], OSError)

        monkeypatch.setattr(ds, "get_slot_host", orig_get)


# ---------------------------------------------------------------------------
# P0-7: DiskPoleSource uniform invalidation, symmetric release, BaseException
# ---------------------------------------------------------------------------

def test_p0_7_disk_pole_source_uniform_inv_invalidation_release_and_baseexception(tmp_path, monkeypatch):
    from gw.mpa.poles import DiskPoleSource, DiskPoleStore, make_disk_pole_scratch_path

    mesh = _mesh2x2()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    n_p, n_q, mu = 1, 2, 4

    # All entries strictly live (> 1e-14) and valid=True so dev_dirty stays False on this rank!
    om_np = np.full((n_q, mu, mu), 2.5, dtype=np.float64)
    b_np = np.full((n_q, mu, mu), 1.0 + 0.25j, dtype=np.complex128)
    val_np = np.ones((n_q, mu, mu), dtype=np.bool_)

    path1 = make_disk_pole_scratch_path(str(tmp_path), tag="p07_inv", expected_bytes=4096)
    st1 = DiskPoleStore(
        path1, n_p=n_p, n_q=n_q, n_mu_pad=mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
    )
    st1.open_write()
    for q in range(n_q):
        st1.write_1q(
            q,
            _put_sharded(om_np[q : q + 1], sh_3d),
            _put_sharded(b_np[q : q + 1], sh_3d),
            g_q=_put_sharded(val_np[q : q + 1], sh_3d),
            delete=True,
        )
    st1.finish_writes()
    assert st1._inv_populated_qs == {0, 1}

    # A) from_ppm_disk_store(consume=True, apply_live_mask=True) MUST clear _inv_populated_qs
    #    uniformly even on a clean rank where dev_dirty == False!
    src = DiskPoleSource.from_ppm_disk_store(
        st1, keep_invalid=False, consume=True, n_mu_logical=mu,
        mesh_xy=mesh, provenance={}, apply_live_mask=True,
    )
    assert st1._inv_populated_qs == set(), (
        f"Expected uniform _inv_populated_qs invalidation on clean rank; got {st1._inv_populated_qs}"
    )

    # B) BaseException inside _read_dev_box in read_subtile_field MUST run _agree_error first!
    class _TestBaseExc(BaseException):
        pass

    agree_log: list[tuple[BaseException | None, str]] = []
    monkeypatch.setattr(
        coll, "agree_io_error",
        lambda err, *, path, stage: agree_log.append((err, str(stage))),
    )
    orig_read_box = st1._read_dev_box
    monkeypatch.setattr(st1, "_read_dev_box", lambda *a, **kw: (_ for _ in ()).throw(_TestBaseExc("subtile_sigint")))
    with pytest.raises(_TestBaseExc, match="subtile_sigint"):
        st1.read_subtile_field(None, "Omega", 0, 2, 0, 2, p_lo=0, p_hi=1)
    assert len(agree_log) == 1 and isinstance(agree_log[0][0], _TestBaseExc)
    monkeypatch.setattr(st1, "_read_dev_box", orig_read_box)

    # C) Symmetric DiskPoleSource.release(): calling release() twice MUST still run agree_io
    #    on BOTH calls (never short-circuited by `if self._released: return`)!
    agree_log.clear()
    src.release()
    src.release()
    rel_stages = [st for _, st in agree_log if st.endswith(".release")]
    assert len(rel_stages) == 2, f"Expected symmetric agree_io on both release() calls, got {agree_log}"

    # D) BaseException inside from_ppm_disk_store MUST run agree_io before propagating!
    path2 = make_disk_pole_scratch_path(str(tmp_path), tag="p07_base", expected_bytes=4096)
    st2 = DiskPoleStore(
        path2, n_p=n_p, n_q=n_q, n_mu_pad=mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=False, owned=True,
    )
    st2.open_write()
    st2.finish_writes()
    agree_log.clear()
    monkeypatch.setattr(
        st2, "iter_q_row_strips",
        lambda *a, **kw: (_ for _ in ()).throw(_TestBaseExc("from_ppm_sigint")),
    )
    with pytest.raises(_TestBaseExc, match="from_ppm_sigint"):
        DiskPoleSource.from_ppm_disk_store(
            st2, keep_invalid=True, consume=True, n_mu_logical=mu,
            mesh_xy=mesh, provenance={}, apply_live_mask=True,
        )
    assert any(isinstance(e, _TestBaseExc) and "from_ppm_disk_store" in s for e, s in agree_log), agree_log


# ---------------------------------------------------------------------------
# P0-8: _stream_disk_nd_slot single-compile dynamic_slice (zero raw sub[sl])
# ---------------------------------------------------------------------------

def test_p0_8_stream_disk_nd_slot_single_compile_and_bit_exact(tmp_path):
    src = inspect.getsource(hs._stream_disk_nd_slot)
    assert "sub[sl]" not in src, "_stream_disk_nd_slot must not raw-subscript single-device jax.Array!"

    mesh = _mesh2x2()
    rng = np.random.default_rng(808)

    # 4D non-divisible shape with outer_prod > 1 (outer axis 1 = 3, split axis 2 = 7 prime, tail = 4)
    sh_4d = NamedSharding(mesh, P(None, None, None, "x"))
    shape_4d = (2, 3, 7, 4)  # local_shape = (1, 3, 7, 2) -> axis 1 (3*7*2*8=336B), cap=120B splits axis 2!
    ref_4d = rng.standard_normal(shape_4d).astype(np.float64)
    arr_4d = _put_sharded(ref_4d, sh_4d)

    hs._DYNAMIC_SLICE_ND_CACHE.clear()
    with QDiskSpill(shape_4d, np.float64, sh_4d, scratch_dir=str(tmp_path), tag="p08_4d", max_stage_bytes=4096) as sp4:
        for q in range(shape_4d[0]):
            subs = [(s.device, hs._dynamic_slice_1q(s.data, q)) for s in arr_4d.addressable_shards]
            try:
                hs._stream_disk_nd_slot(sp4, q, subs, strip_cap=64, is_cpu=False)
            finally:
                for _, sub in subs:
                    sub.delete()
        sp4.flush(agree=True)
        # Strictly 1 cached dynamic_slice JIT across all 2*3*3 = 18 (q, outer, pos) strips!
        assert len(hs._DYNAMIC_SLICE_ND_CACHE) == 1, f"Expected 1 compile key, got {hs._DYNAMIC_SLICE_ND_CACHE.keys()}"
        got_4d = np.asarray(coll.restore_q_host_spill(sp4, consume=False))
        assert np.array_equal(got_4d, ref_4d), f"max diff={np.max(np.abs(got_4d - ref_4d))}"

    # 5D shape with 2 outer dims (outer_dims=(2, 3), split_axis=3 len=5 prime, tail=2)
    sh_5d = NamedSharding(mesh, P(None, None, None, None, "x"))
    shape_5d = (1, 2, 3, 5, 4)  # local_shape = (1, 2, 3, 5, 2)
    ref_5d = rng.standard_normal(shape_5d).astype(np.float64)
    arr_5d = _put_sharded(ref_5d, sh_5d)

    hs._DYNAMIC_SLICE_ND_CACHE.clear()
    with QDiskSpill(shape_5d, np.float64, sh_5d, scratch_dir=str(tmp_path), tag="p08_5d", max_stage_bytes=4096) as sp5:
        subs = [(s.device, s.data) for s in arr_5d.addressable_shards]
        hs._stream_disk_nd_slot(sp5, 0, subs, strip_cap=48, is_cpu=False)
        sp5.flush(agree=True)
        assert len(hs._DYNAMIC_SLICE_ND_CACHE) == 1
        got_5d = np.asarray(coll.restore_q_host_spill(sp5, consume=False))
        assert np.array_equal(got_5d, ref_5d)


# ---------------------------------------------------------------------------
# P1-1: _get_host_copy_pool fixed-capacity singleton (never shuts down live)
# ---------------------------------------------------------------------------

def test_p1_1_get_host_copy_pool_never_shuts_down_live_pool(monkeypatch):
    coll.clear_collectives_staging_cache()
    shutdown_calls: list[bool] = []
    orig_shutdown = concurrent.futures.ThreadPoolExecutor.shutdown

    def _spy_shutdown(self, wait=True, **kw):
        shutdown_calls.append(bool(wait))
        return orig_shutdown(self, wait=wait, **kw)

    monkeypatch.setattr(concurrent.futures.ThreadPoolExecutor, "shutdown", _spy_shutdown)

    p1 = coll._get_host_copy_pool(1)
    p2 = coll._get_host_copy_pool(8)
    assert p1 is p2, "_get_host_copy_pool must never replace/hot-swap a live pool"
    assert shutdown_calls == [], f"Unexpected shutdown on live pool: {shutdown_calls}"
    # Earlier handle remains valid for submission under concurrent requests.
    assert p1.submit(lambda x: x + 1, 41).result() == 42

    coll.clear_collectives_staging_cache()
    assert shutdown_calls == [True]
    assert coll._HOST_COPY_POOL is None
    assert coll._HOST_COPY_POOL_WORKERS == 0


# ---------------------------------------------------------------------------
# P1-2: Leak fixes (write_q_host_subtile, put_local_device_shards, CaptureScope)
# ---------------------------------------------------------------------------

def test_p1_2_no_leaks_on_subtile_error_device_put_failure_and_capture_scope(tmp_path, monkeypatch):
    from gw import restart_q_storage as rqs

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1202)

    # A) write_q_host_subtile(delete=True) deletes arr_sub in finally on disk write error.
    arr_sub = _put_sharded(rng.standard_normal((1, 4, 4)).astype(np.float64), sh)
    with QDiskSpill((1, 4, 4), np.float64, sh, scratch_dir=str(tmp_path), tag="p12_sub") as ds:
        monkeypatch.setattr(
            ds, "put_subtile_batch_async",
            lambda _b: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk_full")),
        )
        monkeypatch.setattr(
            ds, "put_subtile_async",
            lambda *a, **kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk_full")),
        )
        with pytest.raises(OSError, match="disk_full"):
            coll.write_q_host_subtile(ds, arr_sub, 0, 0, 2, 0, 0, 2, q0=0, delete=True)
        assert arr_sub.is_deleted(), "arr_sub leaked when write_q_host_subtile raised!"

    # B) put_local_device_shards deletes freshly placed shards on partial jax.device_put failure
    #    without deleting caller-owned jax.Array shards.
    devs = list(sh.addressable_devices)
    caller_existing = jax.device_put(np.ones((1, 2, 2), dtype=np.float64), devs[0])
    placed_fresh: list[jax.Array] = []
    orig_put = jax.device_put
    call_n = [0]

    def _flaky_put(x, device=None, *a, **kw):
        call_n[0] += 1
        if call_n[0] == 2:
            raise RuntimeError("hbm_oom_on_dev2")
        res = orig_put(x, device, *a, **kw)
        placed_fresh.append(res)
        return res

    monkeypatch.setattr(jax, "device_put", _flaky_put)
    with pytest.raises(RuntimeError, match="hbm_oom_on_dev2"):
        coll.put_local_device_shards(
            (1, 4, 4),
            sh,
            [
                (devs[0], caller_existing),
                (devs[1], np.ones((1, 2, 2), dtype=np.float64)),
                (devs[2], np.ones((1, 2, 2), dtype=np.float64)),
                (devs[3], np.ones((1, 2, 2), dtype=np.float64)),
            ],
        )
    assert not caller_existing.is_deleted(), "Caller-owned jax.Array must NOT be deleted!"
    assert len(placed_fresh) == 1 and placed_fresh[0].is_deleted(), (
        "Freshly placed shard leaked on partial put_local_device_shards failure!"
    )
    caller_existing.delete()
    monkeypatch.setattr(jax, "device_put", orig_put)

    # C) restart_q_storage._CaptureScope.__exit__ releases unconsumed OWNED
    #    PreUnfoldCapture.X_ibz (owns_payload=True) while preserving borrowed
    #    caller-owned captures (default owns_payload=False, e.g. W0_host / V_q).
    qsp_owned = coll.spill_to_q_host(_put_sharded(np.ones((2, 4, 4), dtype=np.float64), sh), delete=True)
    qsp_borrowed = coll.spill_to_q_host(_put_sharded(np.ones((2, 4, 4), dtype=np.float64), sh), delete=True)
    assert not qsp_owned.is_deleted() and not qsp_borrowed.is_deleted()
    with rqs.capture_scope():
        rqs.deposit_pre_unfold(
            "V_test_owned", qsp_owned,
            n_rmu_logical=4, q_irr_frac=np.zeros((2, 3)),
            irr_idx_q=np.arange(2), sym_idx_q=np.zeros(2, dtype=np.int32),
            sym_perm=np.zeros((1, 4), dtype=np.int32), L_table=np.zeros((1, 2, 3)),
            n_sym_spatial=1, owns_payload=True,
        )
        rqs.deposit_pre_unfold(
            "V_test_borrowed", qsp_borrowed,
            n_rmu_logical=4, q_irr_frac=np.zeros((2, 3)),
            irr_idx_q=np.arange(2), sym_idx_q=np.zeros(2, dtype=np.int32),
            sym_perm=np.zeros((1, 4), dtype=np.int32), L_table=np.zeros((1, 2, 3)),
            n_sym_spatial=1,
        )
    assert qsp_owned.is_deleted(), "Unconsumed owned PreUnfoldCapture.X_ibz leaked on capture_scope exit!"
    assert not qsp_borrowed.is_deleted(), "Borrowed PreUnfoldCapture.X_ibz must NOT be destroyed on capture_scope exit!"
    coll.release_host_spill(qsp_borrowed)


# ---------------------------------------------------------------------------
# P1-3: stream_q_host_subtile_4d respects cap when disk=True and mesh is None
# ---------------------------------------------------------------------------

def test_p1_3_stream_q_host_subtile_4d_respects_cap_when_mesh_is_none(tmp_path, monkeypatch):
    dev0 = jax.devices()[0]
    sh_3d = SingleDeviceSharding(dev0)
    sh_4d = SingleDeviceSharding(dev0)
    rng = np.random.default_rng(1303)
    ref = rng.standard_normal((2, 6, 8)).astype(np.float64)
    arr = jax.device_put(ref, sh_3d)

    with QDiskSpill((2, 6, 8), np.float64, sh_3d, scratch_dir=str(tmp_path), tag="p13") as ds:
        coll.write_q_host_slice(ds, 0, arr, delete=True)
        ds.flush(agree=True)

        # subtile_total_bytes = 2 * 6 * 8 * 8 = 768 B; cap at 256 B MUST bypass use_cpu_fast!
        monkeypatch.setattr(coll, "_pinned_burst_cap", lambda: 256)
        fast_path_called = [False]
        orig_restore = coll.restore_from_host

        def _spy_restore(*a, **kw):
            fast_path_called[0] = True
            return orig_restore(*a, **kw)

        monkeypatch.setattr(coll, "restore_from_host", _spy_restore)
        got = coll.stream_q_host_subtile_4d(ds, 1, 4, 2, 5, sh_4d, consume=False)
        assert not fast_path_called[0], "mesh=None + disk=True bypassed subtile_total_bytes <= eff_cap!"
        assert np.array_equal(np.asarray(got), ref[None, :, 1:5, 2:7])
        got.delete()


# ---------------------------------------------------------------------------
# P1-4: view_q_spill_rows, _HostSpillQView.slot_valid, partial zero-init,
#       disk strip_cap // n_loc_devs, and allocate_q_spill_output tier agreement
# ---------------------------------------------------------------------------

def test_p1_4_view_rows_slot_valid_zero_init_disk_strip_cap_and_tier_agreement(tmp_path, monkeypatch):
    mesh = _mesh2x2()
    sh_q_sharded = NamedSharding(mesh, P("x", "y"))
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))

    # A) view_q_spill_rows enforces leading-q unsharded & guards None buffers on HostSpill.
    bad_hs = coll.HostSpill(
        shape=(4, 4), sharding=sh_q_sharded,
        shards=[(d, np.zeros((2, 2), dtype=np.float64)) for d in sh_q_sharded.addressable_devices],
    )
    with pytest.raises(ValueError, match="unsharded leading q axis"):
        coll.view_q_spill_rows(bad_hs, [0, 1])

    devs_3d = list(sh_3d.addressable_devices)
    partial_none_hs = coll.HostSpill(
        shape=(2, 4, 4), sharding=sh_3d,
        shards=[(devs_3d[0], np.zeros((2, 2, 2))), (devs_3d[1], None)],
    )
    with pytest.raises(RuntimeError, match="no live shards"):
        coll.view_q_spill_rows(partial_none_hs, [0])

    # B) _HostSpillQView.slot_valid returns False when rank holds no shard covering q_idx.
    devs = list(sh_q_sharded.addressable_devices)
    # Keep only devices covering q in [0, 2) on a shape=(4, 4) spill -> q=2, 3 must be invalid!
    idx_map = sh_q_sharded.addressable_devices_indices_map((4, 4))
    low_devs = [d for d in devs if (idx_map[d][0].start or 0) == 0]
    subset_hs = coll.HostSpill(
        shape=(4, 4), sharding=sh_q_sharded,
        shards=[(d, np.ones((2, 2), dtype=np.float64)) for d in low_devs],
    )
    qview = coll._HostSpillQView(subset_hs)
    assert qview.slot_valid(0) is True
    assert qview.slot_valid(1) is True
    assert qview.slot_valid(2) is False
    assert qview.slot_valid(3) is False

    # C) write_q_host_subtile zero-initializes newly allocated partial RAM slots
    #    and divides strip_cap by n_loc_devs in disk mode.
    ram_sp = coll.allocate_q_host_spill((1, 8, 8), np.float64, sh_3d, preallocate=False)
    sub_arr = _put_sharded(np.full((1, 4, 4), 7.0, dtype=np.float64), sh_3d)
    coll.write_q_host_subtile(ram_sp, sub_arr, rs=0, rlo=0, rhi=2, cs=0, clo=0, chi=2, q0=0, delete=True)
    restored = np.asarray(coll.restore_q_host_spill(ram_sp, consume=True))
    # Every local shard wrote [0:2, 0:2] = 7.0 and left [2:4, :] / [:, 2:4] exact 0.0!
    assert np.all(restored[0, 2:4, :] == 0.0)
    assert np.all(restored[0, 6:8, :] == 0.0)
    assert np.all(restored[0, 0:2, 0:2] == 7.0)

    # Disk mode strip_cap divided by n_loc_devs (4 local devs on 2x2 mesh):
    # local shard is (1, 4, 4) float64 = 128 B; n_loc_devs=4 -> total=512 B.
    # Cap chunk_cap=256 B -> _double_buf_strip_cap(256)=128 B -> / 4 = 32 B/dev (= 1 row of 4*8B).
    monkeypatch.setattr(coll, "_is_cpu_array", lambda _a: False)
    monkeypatch.setattr(coll, "_pinned_burst_cap", lambda: 256)
    seen_strip_bytes: list[int] = []
    with QDiskSpill((1, 8, 8), np.float64, sh_3d, scratch_dir=str(tmp_path), tag="p14_cap") as ds_cap:
        orig_batch = ds_cap.put_subtile_batch_async

        def _spy_batch(batch):
            for _q, _d, _r, _c, blk in batch:
                seen_strip_bytes.append(int(blk.nbytes))
            return orig_batch(batch)

        monkeypatch.setattr(ds_cap, "put_subtile_batch_async", _spy_batch)
        full_arr = _put_sharded(np.ones((1, 8, 8), dtype=np.float64), sh_3d)
        coll.write_q_host_subtile(ds_cap, full_arr, rs=0, rlo=0, rhi=4, cs=0, clo=0, chi=4, q0=0, delete=True)
        assert seen_strip_bytes and max(seen_strip_bytes) <= 32, (
            f"Expected per-dev strip <= 32 B (strip_cap // 4), got max={max(seen_strip_bytes)}"
        )

    # D) allocate_q_spill_output agrees tier verdict across ranks via all_gather_processes!
    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)
    monkeypatch.setattr("distrib_la.mesh_is_cpu", lambda _m: False)
    monkeypatch.setattr(coll, "process_count", lambda: 2)
    monkeypatch.setattr(coll, "should_use_disk_q_spill", lambda **_kw: False)
    # Peer rank voted 1 (use disk), local rank voted 0 -> agreed verdict MUST be QDiskSpill!
    monkeypatch.setattr(coll, "all_gather_processes", lambda _v: np.asarray([0, 1], dtype=np.int8))
    out_sp = q_sweep.allocate_q_spill_output(
        (2, 4, 4), np.float64, sh_3d,
        scratch_dir=str(tmp_path), tag="p14_agreed",
    )
    try:
        assert coll.is_disk_spill(out_sp), "allocate_q_spill_output failed to agree tier verdict across ranks!"
    finally:
        coll.release_host_spill(out_sp)


# ---------------------------------------------------------------------------
# Clean-room extraction compatibility & dead-symbol removal verification
# ---------------------------------------------------------------------------

def test_host_spill_extraction_compatibility_and_dead_symbols_deleted():
    dead = (
        "is_ram_q_host_spill",
        "q_host_spill_slot",
        "init_q_host_spill_slot",
        "set_q_host_spill_shard",
        "_stream_q_host_slice_to_device",
        "_stream_q_disk_subtile_4d",
    )
    for name in dead:
        assert not hasattr(coll, name), f"Dead symbol {name} still on common.collectives"
        assert not hasattr(hs, name), f"Dead symbol {name} still on common.host_spill"
        assert name not in coll.__all__

    # Verify host_spill has zero raw jax.make_array_from_* calls.
    hs_src = inspect.getsource(hs)
    for bad in ("make_array_from_single_device_arrays", "make_array_from_callback", "make_array_from_process_local_data"):
        assert bad not in hs_src, f"Raw {bad} found in common.host_spill"
