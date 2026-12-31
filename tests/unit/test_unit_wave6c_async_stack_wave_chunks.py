"""Wave 6C unit tests: deferred device mixing via ``Stack.settle``, ``AsyncQHostWriter.submit_host_work``,
blocked multi-output host DRAM linear combine, and ``Preparation`` hardening
(prefetch priming, single-fetch ``V_q``, named closures, QStore ``fields`` slicing).
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding

jax.config.update("jax_enable_x64", True)

from common import host_spill as hs  # noqa: E402
from common.q_store import AsyncQStoreWriter, DeviceQStore, allocate_q_store, is_q_store  # noqa: E402
from gw.forces import planewaves as pw, preparation as prep_mod  # noqa: E402
from gw.forces.preparation import Joined, Preparation, Stack  # noqa: E402

_HAS_SUBMIT_HOST_WORK = hasattr(hs.AsyncQHostWriter, "submit_host_work")
_HAS_MULTI_LINCOMB = hasattr(hs, "_parallel_multi_lincomb_2d")


@pytest.fixture(scope="module")
def cpu_mesh_1x1():
    devs = np.array(jax.devices("cpu")[:1]).reshape(1, 1)
    return Mesh(devs, ("x", "y"))


def _face(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.FACE))


def _rows(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.ROWS))


def _make_prep(mesh, *, n_q: int, n_mu: int, real_mask, roomy: bool, q_weight=None, device_budget: float = 40e9):
    p = object.__new__(Preparation)
    p.mesh, p.n_q, p.n_mu = mesh, n_q, n_mu
    p.real = np.asarray(real_mask, bool).copy()
    p.q_weight = np.full(n_q, 1.0 / max(1, n_q)) if q_weight is None else np.asarray(q_weight, float)
    p.device_budget = float(device_budget)
    p.receipt, p.stacks = dict(seconds={}), set()
    p.lap = lambda *a, **kw: None
    p.roomy = lambda size=0.0: roomy
    return p


# ---------------------------------------------------------------------------
# 1. AsyncQHostWriter.submit_host_work & _enqueue_host_copy delegation (Lane R-A)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_SUBMIT_HOST_WORK, reason="requires Lane R-A host_spill.AsyncQHostWriter.submit_host_work")
def test_async_q_host_writer_submit_host_work_fifo_backpressure_and_errors():
    """submit_host_work executes strictly FIFO, enforces max_inflight, and drains on error."""
    w = hs.AsyncQHostWriter()
    order: list[int] = []
    started = threading.Event()
    release = threading.Event()
    try:
        def _slow_first(tag: int):
            started.set()
            release.wait(timeout=5.0)
            order.append(tag)

        w.submit_host_work(_slow_first, 1, max_inflight=1)
        assert started.wait(timeout=2.0)
        assert w.has_pending is True

        # Second submit with max_inflight=1 must block until first completes.
        second_submitted = threading.Event()

        def _submit_second():
            w.submit_host_work(order.append, 2, max_inflight=1)
            second_submitted.set()

        t = threading.Thread(target=_submit_second)
        t.start()
        time.sleep(0.03)
        assert not second_submitted.is_set(), "max_inflight=1 failed to apply backpressure"
        release.set()
        t.join(timeout=5.0)
        assert second_submitted.is_set()
        w.flush()
        assert order == [1, 2]
        assert w.has_pending is False

        # Background failure surfaces on flush() and drains cleanly.
        def _boom():
            raise RuntimeError("worker_boom")

        w.submit_host_work(_boom, max_inflight=1)
        with pytest.raises(RuntimeError, match="worker_boom"):
            w.flush()
        assert w.has_pending is False

        # _enqueue_host_copy works for both sync and async paths.
        dst_s = np.zeros((4, 4), dtype=np.float64)
        src_s = np.arange(16, dtype=np.float64).reshape(4, 4)
        w._enqueue_host_copy([(dst_s, src_s)], async_copy=False)
        np.testing.assert_array_equal(dst_s, src_s)

        dst_a = np.zeros((4, 4), dtype=np.float64)
        w._enqueue_host_copy([(dst_a, src_s * 2.0)], async_copy=True)
        w.flush()
        np.testing.assert_array_equal(dst_a, src_s * 2.0)
    finally:
        release.set()
        w.close(suppress_error=True)


# ---------------------------------------------------------------------------
# 2. Blocked _parallel_multi_lincomb_2d & combine_q_host_slots_to_device (Lane R-A)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_MULTI_LINCOMB, reason="requires Lane R-A host_spill._parallel_multi_lincomb_2d")
@pytest.mark.parametrize("src_dt,w_cplx,dst_dt", [
    (np.complex128, False, np.complex128),   # DGEMM real-view fast path
    (np.complex128, True, np.complex128),    # ZGEMM path
    (np.float64, False, np.float64),         # Real DGEMM path
    (np.float64, True, np.complex128),       # Real src + complex weights -> complex dst
    (np.complex128, False, np.float64),      # Complex src -> real dst projection
])
@pytest.mark.parametrize("stacked_dst", [True, False])
def test_parallel_multi_lincomb_2d_exact_parity_and_sparsity(src_dt, w_cplx, dst_dt, stacked_dst):
    """_parallel_multi_lincomb_2d matches np.einsum across all dtype combos, sparsity, and layouts."""
    rng = np.random.default_rng(601 + (1 if w_cplx else 0) + (2 if stacked_dst else 0))
    n_in, n_out = 9, 6
    shape = (1, 40, 32)
    srcs = []
    for _ in range(n_in):
        a = rng.normal(size=shape)
        if np.issubdtype(src_dt, np.complexfloating):
            a = a + 1j * rng.normal(size=shape)
        arr = np.ascontiguousarray(a, dtype=src_dt)
        arr.setflags(write=False)  # verify readonly_ok=True host slots work
        srcs.append(arr)
    W = rng.normal(size=(n_out, n_in))
    if w_cplx:
        W = W + 1j * rng.normal(size=(n_out, n_in))
    W[2, :] = 0.0
    W[:, 4] = 0.0

    ref = [np.empty(shape, dtype=dst_dt) for _ in range(n_out)]
    for r in range(n_out):
        hs._parallel_lincomb_2d(ref[r], srcs, W[r], add=False, min_bytes=0)

    if stacked_dst:
        dst_buf = np.full((n_out, *shape), 99.0, dtype=dst_dt)
        hs._parallel_multi_lincomb_2d(dst_buf, srcs, W, min_bytes=0, max_workers=4)
        got = [dst_buf[r] for r in range(n_out)]
    else:
        got = [np.full(shape, 99.0, dtype=dst_dt) for _ in range(n_out)]
        hs._parallel_multi_lincomb_2d(got, srcs, W, min_bytes=0, max_workers=4)

    for r in range(n_out):
        np.testing.assert_allclose(got[r], ref[r], atol=1e-13, rtol=1e-13)
    assert not got[2].any(), "zero weight row must produce exact zeros"


@pytest.mark.skipif(not _HAS_MULTI_LINCOMB, reason="requires Lane R-A host_spill._parallel_multi_lincomb_2d")
def test_parallel_multi_lincomb_2d_edge_cases_and_validation():
    """Handles all-zero weights, single active output, non-contiguous dst, and shape validation."""
    rng = np.random.default_rng(602)
    shape = (1, 12, 16)
    srcs = [rng.normal(size=shape) for _ in range(4)]

    dsts = [np.ones(shape, dtype=np.float64) for _ in range(3)]
    hs._parallel_multi_lincomb_2d(dsts, srcs, np.zeros((3, 4)))
    for d in dsts:
        assert not d.any()

    w_one = np.zeros((3, 4))
    w_one[1] = [0.5, -1.0, 2.0, 0.25]
    dsts_one = [np.ones(shape, dtype=np.float64) for _ in range(3)]
    hs._parallel_multi_lincomb_2d(dsts_one, srcs, w_one)
    assert not dsts_one[0].any() and not dsts_one[2].any()
    ref1 = sum(w_one[1, k] * srcs[k] for k in range(4))
    np.testing.assert_allclose(dsts_one[1], ref1, atol=1e-14)

    parent = np.zeros((2, 1, 12, 32), dtype=np.float64)
    nc_dsts = [parent[0, :, :, ::2], parent[1, :, :, ::2]]
    assert not nc_dsts[0].flags.c_contiguous
    w_nc = rng.normal(size=(2, 4))
    hs._parallel_multi_lincomb_2d(nc_dsts, srcs, w_nc)
    for r in range(2):
        np.testing.assert_allclose(nc_dsts[r], sum(w_nc[r, k] * srcs[k] for k in range(4)), atol=1e-14)

    with pytest.raises(ValueError, match="2D weight_mat"):
        hs._parallel_multi_lincomb_2d(dsts, srcs, np.ones(4))
    with pytest.raises(ValueError, match="dst count"):
        hs._parallel_multi_lincomb_2d(dsts[:2], srcs, np.ones((3, 4)))
    with pytest.raises(ValueError, match="src count"):
        hs._parallel_multi_lincomb_2d(dsts, srcs[:2], np.ones((3, 4)))


@pytest.mark.skipif(not _HAS_MULTI_LINCOMB, reason="requires Lane R-A host_spill._parallel_multi_lincomb_2d")
def test_combine_q_host_slots_to_device_blocked_and_batch_cap(cpu_mesh_2x2, monkeypatch):
    """combine_q_host_slots_to_device computes all outputs in one blocked pass & honors scratch cap."""
    mesh = cpu_mesh_2x2
    sh = NamedSharding(mesh, pw.FACE)
    rng = np.random.default_rng(603)
    nq, n_mu, n_in, n_out = 2, 8, 6, 5

    raw = rng.normal(size=(n_in, nq, n_mu, n_mu)) + 1j * rng.normal(size=(n_in, nq, n_mu, n_mu))
    spills = [hs.spill_to_q_host(_face(raw[k], mesh), delete=True, readonly_ok=True) for k in range(n_in)]
    slot_maps_by_q = [
        [spills[k].get_slot_host(iq, agree=False) if not (iq == 1 and k == 3) else None for k in range(n_in)]
        for iq in range(nq)
    ]
    w_mat = rng.normal(size=(n_out, n_in))
    w_mat[2, :] = 0.0
    w_mat[:, 1] = 0.0

    raw_eff = raw.copy()
    raw_eff[3, 1] = 0.0
    ref = np.einsum("rl,lqij->rqij", w_mat, raw_eff)

    multi_calls = []
    orig_multi = hs._parallel_multi_lincomb_2d

    def _spy_multi(*a, **kw):
        multi_calls.append(np.asarray(a[2]).shape)
        return orig_multi(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(hs, "_parallel_multi_lincomb_2d", _spy_multi)
        got = hs.combine_q_host_slots_to_device(
            slot_maps_by_q, w_mat, global_shape=(nq, n_mu, n_mu), out_dtype=np.complex128, sharding=sh,
        )
    assert len(multi_calls) == nq * len(mesh.local_devices)
    assert all(sh_w[0] == 4 for sh_w in multi_calls)
    for r in range(n_out):
        np.testing.assert_allclose(np.asarray(got[r]), ref[r], atol=1e-13, rtol=1e-13)

    per_out = nq * len(mesh.local_devices) * (n_mu // 2) * (n_mu // 2) * 16
    with monkeypatch.context() as mp:
        mp.setattr(hs, "_COMBINE_SCRATCH_CAP_BYTES", 2 * per_out)
        got_batched = hs.combine_q_host_slots_to_device(
            slot_maps_by_q, w_mat, global_shape=(nq, n_mu, n_mu), out_dtype=np.complex128, sharding=sh,
        )
    for r in range(n_out):
        np.testing.assert_allclose(np.asarray(got_batched[r]), ref[r], atol=1e-13, rtol=1e-13)

    for sp in spills:
        hs.release_host_spill(sp)


# ---------------------------------------------------------------------------
# 3. Host Stack.add, drain barriers, error propagation, and release safety
# ---------------------------------------------------------------------------

def test_stack_host_add_mixed_put_parity_and_detach(cpu_mesh_2x2):
    """Host Stack.add matches device Stack across multiple adds, Joined.mixed, put, and detach."""
    mesh, n_q, n_mu, n_rows = cpu_mesh_2x2, 2, 8, 5
    rng = np.random.default_rng(6041)

    p_host = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, False], roomy=False)
    p_dev = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, False], roomy=True)

    s_host = Stack(p_host, n_rows, readonly_ok=True)
    s_dev = Stack(p_dev, n_rows)

    raw = rng.normal(size=(3, n_q, n_mu, n_mu)) + 1j * rng.normal(size=(3, n_q, n_mu, n_mu))
    raw = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    w1 = rng.normal(size=(2, n_rows))
    w2 = rng.normal(size=(2, n_rows))
    parts_real = [_face(raw[0, 0:1].real, mesh), _face(raw[1, 0:1].real, mesh)]
    parts_cplx = [_face(raw[0, 1:2], mesh), _face(raw[1, 1:2], mesh)]

    s_host.add(w1, range(0, 1), parts_real)
    s_dev.add(w1, range(0, 1), parts_real)
    s_host.add(w2, range(0, 1), parts_real)
    s_dev.add(w2, range(0, 1), parts_real)
    s_host.add(w1, range(1, 2), parts_cplx)
    s_dev.add(w1, range(1, 2), parts_cplx)

    s_extra = Stack(p_dev, 1)
    s_extra.put(0, range(0, 2), _face(raw[2], mesh))
    w_mix = rng.normal(size=(3, n_rows + 1))
    got_mixed = Joined(s_host, s_extra).mixed(w_mix, range(0, 2))
    ref_mixed = Joined(s_dev, s_extra).mixed(w_mix, range(0, 2))
    for gm, rm in zip(got_mixed, ref_mixed):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(rm), atol=1e-13, rtol=1e-13)

    s_host.put(0, range(0, 1), _face(raw[2, 0:1], mesh))
    s_dev.put(0, range(0, 1), _face(raw[2, 0:1], mesh))
    for l_i in range(n_rows):
        np.testing.assert_allclose(np.asarray(s_host.all_q(l_i)), np.asarray(s_dev.all_q(l_i)), atol=1e-13)

    p_host.frame = s_host
    detached = p_host._detach_stack_store("frame")
    assert detached is not None and not s_host.waiting and p_host.frame is None
    detached.release()
    s_extra.release()
    s_dev.release()


def test_stack_settle_deferred_device_mixing_barriers_and_parity(cpu_mesh_2x2, monkeypatch):
    """Host Stack.add defers parts in waiting stacks and Stack.settle mixes them on devices on get/put/mixed/detach."""
    from lxkit import memory as lx_mem
    mesh, n_q, n_mu, n_rows = cpu_mesh_2x2, 2, 8, 5
    rng = np.random.default_rng(604)

    p_host = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, False], roomy=False)
    p_dev = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, False], roomy=True)

    s_host = Stack(p_host, n_rows, readonly_ok=True)
    s_dev = Stack(p_dev, n_rows)
    assert s_host.waiting == [] and s_dev.waiting == []

    raw = rng.normal(size=(3, n_q, n_mu, n_mu)) + 1j * rng.normal(size=(3, n_q, n_mu, n_mu))
    raw = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    w1 = rng.normal(size=(2, n_rows))
    w2 = rng.normal(size=(2, n_rows))
    parts_real = [_face(raw[0, 0:1].real, mesh), _face(raw[1, 0:1].real, mesh)]
    parts_cplx = [_face(raw[0, 1:2], mesh), _face(raw[1, 1:2], mesh)]

    add_now_batches: list[int] = []
    orig_add_now = s_host._add_now

    def _spy_add_now(w_np, rows, parts):
        add_now_batches.append(len(parts))
        return orig_add_now(w_np, rows, parts)

    with monkeypatch.context() as mp:
        mp.setattr(s_host, "_add_now", _spy_add_now)
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 34)

        # Two deferred adds on the same q-span wait without touching devices or deleting caller parts.
        s_host.add(w1, range(0, 1), parts_real)
        s_host.add(w2, range(0, 1), parts_real)
        assert len(s_host.waiting) == 2
        assert add_now_batches == []
        assert not s_host.written
        assert all(not p.is_deleted() for p in parts_real)
        held_stacks = [entry[2] for entry in s_host.waiting]
        assert all(h.store.tier == "host" and h in p_host.stacks for h in held_stacks)

        # Reading triggers settle(), batching all 4 parts in ONE _add_now pass and releasing held stacks.
        got_0 = s_host.get(0, range(0, 1))
        assert s_host.waiting == []
        assert add_now_batches == [4]
        assert all(h.store.is_deleted() and h not in p_host.stacks for h in held_stacks)

        # Tight room chunks settle() across multiple batches while preserving exact parity.
        add_now_batches.clear()
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: int(4 * p_host.matrix(range(1, 2))))
        s_host.add(w1, range(1, 2), parts_cplx)
        s_host.add(w2, range(1, 2), parts_cplx)
        assert len(s_host.waiting) == 2
        s_host.settle()
        assert s_host.waiting == []
        assert sum(add_now_batches) == 4 and len(add_now_batches) >= 2

    s_dev.add(w1, range(0, 1), parts_real)
    s_dev.add(w2, range(0, 1), parts_real)
    s_dev.add(w1, range(1, 2), parts_cplx)
    s_dev.add(w2, range(1, 2), parts_cplx)

    # Joined.mixed settles deferred host additions before combining.
    s_host.add(0.5 * w1, range(0, 1), parts_real)
    s_dev.add(0.5 * w1, range(0, 1), parts_real)
    assert len(s_host.waiting) == 1
    s_extra = Stack(p_dev, 1)
    s_extra.put(0, range(0, 2), _face(raw[2], mesh))
    w_mix = rng.normal(size=(3, n_rows + 1))
    got_mixed = Joined(s_host, s_extra).mixed(w_mix, range(0, 2))
    ref_mixed = Joined(s_dev, s_extra).mixed(w_mix, range(0, 2))
    assert s_host.waiting == []
    for gm, rm in zip(got_mixed, ref_mixed):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(rm), atol=1e-13, rtol=1e-13)

    # put() and _detach_stack_store() both settle pending additions cleanly.
    s_host.add(0.25 * w2, range(1, 2), parts_cplx)
    s_dev.add(0.25 * w2, range(1, 2), parts_cplx)
    s_host.put(0, range(0, 1), _face(raw[2, 0:1], mesh))
    s_dev.put(0, range(0, 1), _face(raw[2, 0:1], mesh))
    assert s_host.waiting == []
    for l_i in range(n_rows):
        np.testing.assert_allclose(np.asarray(s_host.all_q(l_i)), np.asarray(s_dev.all_q(l_i)), atol=1e-13)
    assert np.isfinite(np.asarray(got_0)).all()

    p_host.frame = s_host
    s_host.add(w2, range(1, 2), parts_cplx)
    assert len(s_host.waiting) == 1
    detached = p_host._detach_stack_store("frame")
    assert detached is not None and s_host.waiting == [] and p_host.frame is None
    detached.release()

    s_extra.release()
    s_dev.release()


def test_stack_settle_error_cleanup_and_release_before_store(cpu_mesh_2x2, monkeypatch):
    """Errors during Stack.settle release all waiting stacks cleanly, and Stack.release frees waiting before store."""
    mesh, n_q, n_mu, n_rows = cpu_mesh_2x2, 1, 8, 4
    rng = np.random.default_rng(605)
    p_host = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True], roomy=False)
    s = Stack(p_host, n_rows)

    parts = [_face(rng.normal(size=(1, n_mu, n_mu)), mesh), _face(rng.normal(size=(1, n_mu, n_mu)), mesh)]
    w = rng.normal(size=(2, n_rows))

    s.add(w, range(0, 1), parts)
    s.add(w, range(0, 1), parts)
    held_err = [entry[2] for entry in s.waiting]
    assert len(held_err) == 2

    with monkeypatch.context() as mp:
        mp.setattr(s, "_add_now", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("settle_boom")))
        with pytest.raises(RuntimeError, match="settle_boom"):
            s.settle()
    assert s.waiting == []
    assert all(h.store.is_deleted() and h not in p_host.stacks for h in held_err)

    s.add(w, range(0, 1), parts)
    held_rel = s.waiting[0][2]
    events: list[str] = []
    orig_held_rel = held_rel.release
    orig_store_rel = s.store.release
    monkeypatch.setattr(held_rel, "release", lambda: (events.append("held.release"), orig_held_rel())[1])
    monkeypatch.setattr(s.store, "release", lambda: (events.append("store.release"), orig_store_rel())[1])
    s.release()
    assert events == ["held.release", "store.release"]
    assert s.waiting == []
    assert not p_host.stacks


def test_stack_put_forwards_optional_writer(cpu_mesh_2x2, monkeypatch):
    """Stack.put forwards delete= and optional writer= to store.put_device (unpacked & packed)."""
    mesh = cpu_mesh_2x2
    p_host = _make_prep(mesh, n_q=2, n_mu=4, real_mask=[True, True], roomy=False)
    s = Stack(p_host, 2, hermitian=False)
    seen_kw: list[dict] = []
    orig_put = s.store.put_device

    def _spy_put(q0, arr, **kw):
        seen_kw.append(dict(kw))
        return orig_put(q0, arr, **kw)

    monkeypatch.setattr(s.store, "put_device", _spy_put)
    x0 = _face(np.ones((1, 4, 4), dtype=np.float64), mesh)
    x1 = _face(np.full((1, 4, 4), 2.0, dtype=np.float64), mesh)

    s.put(0, range(0, 1), x0)
    assert seen_kw[-1] == {"delete": True}

    with AsyncQStoreWriter(s.store) as writer:
        s.put(1, range(1, 2), x1, keep=True, writer=writer)
    assert seen_kw[-1] == {"delete": False, "writer": writer}
    assert not x1.is_deleted()
    np.testing.assert_allclose(np.asarray(s.get(1, range(1, 2))), 2.0, atol=1e-15)
    s.release()

    # Packed Hermitian Stack with writer + keep=True deletes only the packed temp, keeping caller x1 live!
    sp = Stack(p_host, 2, hermitian=True)
    assert sp._packed is True
    with AsyncQStoreWriter(sp.store) as writer:
        sp.put(1, range(1, 2), x1, keep=True, writer=writer)
    assert not x1.is_deleted()
    np.testing.assert_allclose(np.asarray(sp.get(1, range(1, 2))), 2.0, atol=1e-15)
    sp.release()


# ---------------------------------------------------------------------------
# 4. Preparation hardening: prefetch priming, single V_q fetch, QStore fields, named closures
# ---------------------------------------------------------------------------

def test_preparation_fields_prefetch_and_single_vq_fetch(cpu_mesh_2x2, monkeypatch):
    """_fields primes prefetch(iq+1) before closure(), avoids double V_q fetch, and supports QStore slicing."""
    mesh, n_q, n_mu, n_g = cpu_mesh_2x2, 3, 4, 9
    rng = np.random.default_rng(606)
    grid = (6, 6, 6)
    g0 = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.int64)
    g_all = np.broadcast_to(g0.T[None], (n_q, 3, n_g)).copy()
    live_all = np.ones((n_q, n_g), dtype=bool)
    q_arr = np.zeros((n_q, 3), dtype=np.float64)

    v_mats = []
    for _ in range(n_q):
        a = rng.normal(size=(n_mu, n_mu))
        v_mats.append(a @ a.T + 2.0 * np.eye(n_mu))
    v_real_arr = _face(np.stack(v_mats), mesh)
    v_cplx_arr = _face(np.stack(v_mats).astype(np.complex128), mesh)

    events: list[tuple[str, int]] = []

    class _PrefetchPotentials:
        def __init__(self):
            self.q, self.g, self.live, self.plan = q_arr, g_all, live_all, NS(fft_grid=grid)

        def fixed(self, iq):
            return True

        def prefetch(self, iq):
            events.append(("prefetch", int(iq)))

        def make(self, iq, h_inv, *, real: bool):
            events.append(("make", int(iq)))
            w = NS(partner=pw.everywhere(np.arange(n_g, dtype=np.int32), mesh))
            val = float(iq + 1)
            return _rows(np.full((1, n_mu, n_g), val, dtype=np.float64 if real else np.complex128), mesh), w, real, 0.0

        def closure(self, f, waves, paired):
            events.append(("closure", 0))
            return _face(np.ones((4, n_mu, n_mu), dtype=np.float64 if paired else np.complex128), mesh)

    # A) Multi-group float64 V_q (host store): ZERO double fetch + prefetch(iq+1) BEFORE closure!
    host_v_real = allocate_q_store((n_q, n_mu, n_mu), np.float64, NamedSharding(mesh, pw.FACE), tier="host")
    host_v_real.put_device(0, v_real_arr, delete=False)
    get_spans: list[tuple[int, int]] = []
    orig_get_real = host_v_real.get_device

    def _spy_get_real(q0, q1=None, **kw):
        get_spans.append((int(q0), int(q1)))
        return orig_get_real(q0, q1, **kw)

    monkeypatch.setattr(host_v_real, "get_device", _spy_get_real)

    prep = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[False] * n_q, roomy=False)
    prep.levels = NS(sets=[np.ones((1, 1))])
    prep.wfn = NS(nspinor=1, trs_holds=True)
    prep.trs_holds = True
    prep.potentials = _PrefetchPotentials()
    prep.__class__ = type("_PrepSingleQGroups", (Preparation,), {
        "groups": property(lambda self: [range(iq, iq + 1) for iq in range(n_q)]),
    })
    prep._fields(host_v_real)
    assert get_spans == [(0, 1), (1, 2), (2, 3)]
    assert prep.real.all() and prep.frame.real and prep.closure.real
    assert events == [
        ("make", 0), ("prefetch", 1), ("closure", 0),
        ("make", 1), ("prefetch", 2), ("closure", 0),
        ("make", 2), ("closure", 0),
    ]
    prep.release()

    # B) Wall #2 F1 QStore-backed fields: tiny device_budget triggers QStore allocation,
    #    supporting BOTH prep.fields_for(range(iq, iq+1)) AND closure.py-style prep.fields[iq:iq+1]!
    events.clear()
    prep_qs = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[False] * n_q, roomy=False, device_budget=100.0)
    prep_qs.levels = NS(sets=[np.ones((1, 1))])
    prep_qs.wfn = NS(nspinor=1, trs_holds=True)
    prep_qs.trs_holds = True
    prep_qs.potentials = _PrefetchPotentials()
    prep_qs.__class__ = type("_PrepSingleQGroupsQS", (Preparation,), {
        "groups": property(lambda self: [range(iq, iq + 1) for iq in range(n_q)]),
    })
    prep_qs._fields(host_v_real)
    assert is_q_store(prep_qs.fields)
    for iq in range(n_q):
        sl_for = prep_qs.fields_for(range(iq, iq + 1))
        sl_idx = prep_qs.fields[iq:iq + 1]
        np.testing.assert_allclose(np.asarray(sl_for), float(iq + 1), atol=1e-15)
        np.testing.assert_allclose(np.asarray(sl_idx), float(iq + 1), atol=1e-15)
    prep_qs.release()
    host_v_real.release()

    # C) fields_aside preserves DeviceQStore + __getitem__ slicing on restore!
    prep_dq = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True] * n_q, roomy=False)
    arr_dq_np = np.arange(n_q * n_mu * n_g, dtype=np.float64).reshape(n_q, n_mu, n_g)
    arr_dq = _rows(arr_dq_np, mesh)
    prep_dq.fields = prep_mod._wrap_fields_qstore(DeviceQStore(arr_dq, mesh_xy=mesh), mesh_xy=mesh)
    with prep_dq.fields_aside():
        assert prep_dq.fields is None
        assert prep_dq._fields_aside_host_bytes > 0.0
    assert isinstance(prep_dq.fields, DeviceQStore) and is_q_store(prep_dq.fields)
    np.testing.assert_allclose(np.asarray(prep_dq.fields[1:2]), arr_dq_np[1:2], atol=1e-15)
    prep_dq.release()

    # D) Multi-group complex128 host V_q when roomy=True: g_idx >= 1 cached -> STILL 1 fetch per group!
    host_v_cplx = allocate_q_store((n_q, n_mu, n_mu), np.complex128, NamedSharding(mesh, pw.FACE), tier="host")
    host_v_cplx.put_device(0, v_cplx_arr, delete=False)
    get_spans_c: list[tuple[int, int]] = []
    orig_get_cplx = host_v_cplx.get_device
    monkeypatch.setattr(
        host_v_cplx, "get_device",
        lambda q0, q1=None, **kw: (get_spans_c.append((int(q0), int(q1))), orig_get_cplx(q0, q1, **kw))[1],
    )
    events.clear()
    prep_c = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[False] * n_q, roomy=True)
    prep_c.levels = NS(sets=[np.ones((1, 1))])
    prep_c.wfn = NS(nspinor=1, trs_holds=True)
    prep_c.trs_holds = True
    prep_c.potentials = _PrefetchPotentials()
    prep_c.__class__ = type("_PrepSingleQGroupsC", (Preparation,), {
        "groups": property(lambda self: [range(iq, iq + 1) for iq in range(n_q)]),
    })
    prep_c._fields(host_v_cplx)
    assert get_spans_c == [(0, 1), (1, 2), (2, 3)]
    assert prep_c.real.all() and prep_c.frame.real and prep_c.closure.real
    prep_c.release()
    host_v_cplx.release()


def test_preparation_init_constructs_potentials_and_primes_prefetch_before_stored_moments(cpu_mesh_2x2, monkeypatch):
    """Preparation.__init__ builds Potentials and calls prefetch(0) BEFORE bt._stored_moments."""
    from gw import band_tail as bt

    mesh = cpu_mesh_2x2
    order: list[str] = []

    class _FakePot:
        def __init__(self, crystal, op, wfn, meta, config, *, zeta_source, mesh_xy, reader=None):
            self.crystal = crystal
            order.append("Potentials.__init__")

        def prefetch(self, iq):
            order.append(f"Potentials.prefetch({iq})")

        def close(self, *args):
            order.append("Potentials.close")

    class _FakeStored:
        is_resident = False

        def get_device(self, q0, q1):
            return _face(np.zeros((q1 - q0, 4, 4), dtype=np.float64), mesh)

        def release(self):
            order.append("stored.release")

    def _fake_stored_moments(*a, **kw):
        order.append("_stored_moments")
        return _FakeStored()

    def _fake_fields(self, V_q):
        order.append("_fields")
        self.real[:] = True
        self.fields = _rows(np.zeros((1, 4, 4), dtype=np.float64), mesh)

    wfn = NS(
        trs_holds=True, nspin=1, nspinor=1,
        kvecs=lambda k="full_bz": np.zeros((1, 3)),
    )
    meta = NS(
        nkx=1, nky=1, nkz=1,
        nspin_wfnfile=1, nspinor_wfnfile=1,
        mu_basis=NS(n_packed=4),
        tangential_capacity=None,
    )
    sym = NS(q_irr_full_idx=np.array([0]), nk_tot=1, trs_allowed=True)
    levels = NS(
        band_energy=np.array([[-1.0, 1.0]]),
        top_ry=0.0,
        occupation=np.array([[1.0, 0.0]]),
        n_stored=2,
        n_internal=2,
        window=None,
        sets=[np.ones((1, 1))],
    )
    v_q = _face(np.eye(4)[None], mesh)

    @dataclass
    class _FakeCrystal:
        sets: list
        atom_states: object = None

        def release(self):
            pass

    with monkeypatch.context() as mp:
        mp.setattr(bt, "_zeta_reader", lambda *a, **kw: (None, None, None, lambda *_a: None))
        mp.setattr(prep_mod, "read_levels", lambda *a, **kw: levels)
        mp.setattr(prep_mod, "build_crystal", lambda *a, **kw: _FakeCrystal(sets=[]))
        mp.setattr(bt, "Potentials", _FakePot)
        mp.setattr(bt, "_stored_moments", _fake_stored_moments)
        mp.setattr(Preparation, "_fields", _fake_fields)
        mp.setattr(Preparation, "roomy", lambda self, size=0.0: True)

        prep = Preparation(
            None, wfn, meta, NS(), sym=sym, V_q=v_q, zeta_source=None, mesh_xy=mesh,
        )
        prep.release()

    assert order.index("Potentials.__init__") < order.index("Potentials.prefetch(0)") < order.index("_stored_moments")
    assert order.index("_stored_moments") < order.index("_fields") < order.index("Potentials.close")


def test_preparation_named_closures_and_tail_group_whole_routing(cpu_mesh_2x2):
    """_spread_program/_collect_program carry descriptive HLO names and run() gates whole on n_grp."""
    mesh = cpu_mesh_2x2
    prep_mod._spread_program.cache_clear()
    prep_mod._collect_program.cache_clear()
    sp_prog = prep_mod._spread_program(mesh, 2, donate=False)
    co_prog = prep_mod._collect_program(mesh, 2, donate=False)
    x = _face(np.ones((1, 4, 4), dtype=np.float64), mesh)
    w_s = pw.everywhere(np.ones(2, dtype=np.float64), mesh)
    w_c = pw.everywhere(np.ones((2, 1), dtype=np.float64), mesh)
    assert "_stack_spread" in sp_prog.lower((x, x), w_s, x).as_text("hlo").splitlines()[0]
    assert "_stack_collect" in co_prog.lower(x, w_c, (x, x)).as_text("hlo").splitlines()[0]

    # Wave 8C tail-group whole routing: single-q operand stays whole=False even when self.n_q > 1!
    prep = _make_prep(mesh, n_q=5, n_mu=4, real_mask=[True] * 5, roomy=True)
    seen_whole = []
    orig_run_stage = prep_mod.algebra.run_stage
    try:
        prep_mod.algebra.run_stage = lambda stage, m, ops, *t, whole=False, **s: seen_whole.append(whole)
        prep.run(None, [x])
        prep.run(None, [_face(np.ones((2, 4, 4), dtype=np.float64), mesh)])
    finally:
        prep_mod.algebra.run_stage = orig_run_stage
    assert seen_whole[0] is False
