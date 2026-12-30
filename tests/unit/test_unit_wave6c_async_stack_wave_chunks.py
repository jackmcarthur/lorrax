"""Wave 6C unit tests: async ``Stack.add`` via ``AsyncQHostWriter.submit_host_work``,
blocked multi-output host DRAM linear combine, ``wave_rows.py`` 1 GiB ``wave_chunks`` cap
& ``compiled(..., name=...)``, and ``Preparation`` hardening (prefetch priming, single-fetch
``V_q``, static power-of-2 ``blocks``, named closures).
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
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common import host_spill as hs  # noqa: E402
from common.q_store import AsyncQStoreWriter, allocate_q_store  # noqa: E402
from gw import wave_rows as wr  # noqa: E402
from gw.forces import planewaves as pw, preparation as prep_mod  # noqa: E402
from gw.forces.preparation import Joined, Preparation, Stack  # noqa: E402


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
# 1. AsyncQHostWriter.submit_host_work & _enqueue_host_copy delegation
# ---------------------------------------------------------------------------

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
# 2. Blocked _parallel_multi_lincomb_2d & combine_q_host_slots_to_device
# ---------------------------------------------------------------------------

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
    # Inject sparse zero row and zero column
    W[2, :] = 0.0
    W[:, 4] = 0.0

    # Reference via _parallel_lincomb_2d per row (exact semantics for real/complex projection)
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


def test_parallel_multi_lincomb_2d_edge_cases_and_validation():
    """Handles all-zero weights, single active output, non-contiguous dst, and shape validation."""
    rng = np.random.default_rng(602)
    shape = (1, 12, 16)
    srcs = [rng.normal(size=shape) for _ in range(4)]

    # All-zero weights -> fills zeros
    dsts = [np.ones(shape, dtype=np.float64) for _ in range(3)]
    hs._parallel_multi_lincomb_2d(dsts, srcs, np.zeros((3, 4)))
    for d in dsts:
        assert not d.any()

    # Single active output row -> delegates cleanly
    w_one = np.zeros((3, 4))
    w_one[1] = [0.5, -1.0, 2.0, 0.25]
    dsts_one = [np.ones(shape, dtype=np.float64) for _ in range(3)]
    hs._parallel_multi_lincomb_2d(dsts_one, srcs, w_one)
    assert not dsts_one[0].any() and not dsts_one[2].any()
    ref1 = sum(w_one[1, k] * srcs[k] for k in range(4))
    np.testing.assert_allclose(dsts_one[1], ref1, atol=1e-14)

    # Non-contiguous dst fallback
    parent = np.zeros((2, 1, 12, 32), dtype=np.float64)
    nc_dsts = [parent[0, :, :, ::2], parent[1, :, :, ::2]]
    assert not nc_dsts[0].flags.c_contiguous
    w_nc = rng.normal(size=(2, 4))
    hs._parallel_multi_lincomb_2d(nc_dsts, srcs, w_nc)
    for r in range(2):
        np.testing.assert_allclose(nc_dsts[r], sum(w_nc[r, k] * srcs[k] for k in range(4)), atol=1e-14)

    # Validation errors
    with pytest.raises(ValueError, match="2D weight_mat"):
        hs._parallel_multi_lincomb_2d(dsts, srcs, np.ones(4))
    with pytest.raises(ValueError, match="dst count"):
        hs._parallel_multi_lincomb_2d(dsts[:2], srcs, np.ones((3, 4)))
    with pytest.raises(ValueError, match="src count"):
        hs._parallel_multi_lincomb_2d(dsts, srcs[:2], np.ones((3, 4)))


def test_combine_q_host_slots_to_device_blocked_and_batch_cap(cpu_mesh_2x2, monkeypatch):
    """combine_q_host_slots_to_device computes all outputs in one blocked pass & honors scratch cap."""
    mesh = cpu_mesh_2x2
    sh = NamedSharding(mesh, pw.FACE)
    rng = np.random.default_rng(603)
    nq, n_mu, n_in, n_out = 2, 8, 6, 5

    raw = rng.normal(size=(n_in, nq, n_mu, n_mu)) + 1j * rng.normal(size=(n_in, nq, n_mu, n_mu))
    spills = [hs.spill_to_q_host(_face(raw[k], mesh), delete=True, readonly_ok=True) for k in range(n_in)]
    # Mark input 3 at iq=1 as unwritten (None)
    slot_maps_by_q = [
        [spills[k].get_slot_host(iq, agree=False) if not (iq == 1 and k == 3) else None for k in range(n_in)]
        for iq in range(nq)
    ]
    w_mat = rng.normal(size=(n_out, n_in))
    w_mat[2, :] = 0.0  # all-zero output row
    w_mat[:, 1] = 0.0  # all-zero input col

    raw_eff = raw.copy()
    raw_eff[3, 1] = 0.0
    ref = np.einsum("rl,lqij->rqij", w_mat, raw_eff)

    # 1. Single-batch blocked pass: _parallel_multi_lincomb_2d called once per (iq, dev), NOT n_out times!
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
    # 4 active output rows (r != 2), called once per (iq, dev) -> nq * n_local_devs calls!
    assert len(multi_calls) == nq * len(mesh.local_devices)
    assert all(sh_w[0] == 4 for sh_w in multi_calls)
    for r in range(n_out):
        np.testing.assert_allclose(np.asarray(got[r]), ref[r], atol=1e-13, rtol=1e-13)

    # 2. Force tight _COMBINE_SCRATCH_CAP_BYTES so r_batch = 2 (batches of 2, 2, 1) -> exact same parity!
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
# 3. Async Stack.add, drain barriers, error propagation, and release safety
# ---------------------------------------------------------------------------

def test_stack_async_add_overlap_drain_barriers_and_parity(cpu_mesh_2x2, monkeypatch):
    """Host Stack.add overlaps via AsyncQHostWriter.submit_host_work and drains on get/put/mixed/detach/release."""
    mesh, n_q, n_mu, n_rows = cpu_mesh_2x2, 2, 8, 5
    rng = np.random.default_rng(604)

    p_host = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, False], roomy=False)
    p_dev = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, False], roomy=True)

    s_host = Stack(p_host, n_rows, readonly_ok=True)
    s_dev = Stack(p_dev, n_rows)
    assert s_host._writer is None and s_dev._writer is None

    raw = rng.normal(size=(3, n_q, n_mu, n_mu)) + 1j * rng.normal(size=(3, n_q, n_mu, n_mu))
    w1 = rng.normal(size=(2, n_rows))
    w2 = rng.normal(size=(2, n_rows))
    # Pass float64 parts into complex stack so cast_p is a temporary copy (must be freed on main thread!)
    parts_real = [_face(raw[0, 0:1].real, mesh), _face(raw[1, 0:1].real, mesh)]
    parts_cplx = [_face(raw[0, 1:2], mesh), _face(raw[1, 1:2], mesh)]

    # Spy on prefetch_small_shards_to_host_async and block worker on an Event to prove true async return + drain!
    pf_calls = []
    orig_pf = hs.prefetch_small_shards_to_host_async

    def _spy_pf(arr):
        pf_calls.append(arr.shape)
        return orig_pf(arr)

    worker_entered = threading.Event()
    allow_finish = threading.Event()
    orig_axpy = s_host.store.axpy_slot

    def _gated_axpy(*a, **kw):
        worker_entered.set()
        allow_finish.wait(timeout=5.0)
        return orig_axpy(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(hs, "prefetch_small_shards_to_host_async", _spy_pf)
        mp.setattr(s_host.store, "axpy_slot", _gated_axpy)

        # Submit batch 1: returns IMMEDIATELY on main thread while worker is still blocked!
        s_host.add(w1, range(0, 1), parts_real)
        assert s_host._writer is not None and s_host._writer.has_pending is True
        assert len(pf_calls) == 2
        assert worker_entered.wait(timeout=2.0)
        # self.written already updated deterministically on main thread; original parts untouched
        assert all((l_i, 0) in s_host.written for l_i in range(n_rows))
        assert all(not p.is_deleted() for p in parts_real)

        # Stack.get MUST block until worker finishes (release allow_finish from a short timer)
        t = threading.Timer(0.03, allow_finish.set)
        t.start()
        try:
            got_0 = s_host.get(0, range(0, 1))
        finally:
            t.cancel()
        assert allow_finish.is_set()
        assert s_host._writer.has_pending is False

    # Accumulate batch 2 (same q, existing slots) and batch 3 (q=1) and compare vs device stack!
    s_dev.add(w1, range(0, 1), parts_real)
    s_host.add(w2, range(0, 1), parts_real)
    s_dev.add(w2, range(0, 1), parts_real)
    s_host.add(w1, range(1, 2), parts_cplx)
    s_dev.add(w1, range(1, 2), parts_cplx)

    # Drain via Joined.mixed -> _host_slot_ref -> self.flush()
    s_extra = Stack(p_dev, 1)
    s_extra.put(0, range(0, 2), _face(raw[2], mesh))
    w_mix = rng.normal(size=(3, n_rows + 1))
    got_mixed = Joined(s_host, s_extra).mixed(w_mix, range(0, 2))
    ref_mixed = Joined(s_dev, s_extra).mixed(w_mix, range(0, 2))
    for gm, rm in zip(got_mixed, ref_mixed):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(rm), atol=1e-13, rtol=1e-13)
    assert s_host._writer.has_pending is False

    # Drain via Stack.put and verify exact values on all rows
    s_host.put(0, range(0, 1), _face(raw[2, 0:1], mesh))
    s_dev.put(0, range(0, 1), _face(raw[2, 0:1], mesh))
    for l_i in range(n_rows):
        np.testing.assert_allclose(np.asarray(s_host.all_q(l_i)), np.asarray(s_dev.all_q(l_i)), atol=1e-13)
    assert np.isfinite(np.asarray(got_0)).all()

    # Drain + close via Preparation._detach_stack_store
    p_host.frame = s_host
    s_host.add(w2, range(1, 2), parts_cplx)
    detached = p_host._detach_stack_store("frame")
    assert detached is not None and s_host._writer is None and p_host.frame is None
    detached.release()

    s_extra.release()
    s_dev.release()


def test_stack_async_add_error_propagation_and_release_before_store(cpu_mesh_2x2, monkeypatch):
    """Background worker errors surface cleanly, free new spills, and Stack.release closes writer first."""
    mesh, n_q, n_mu, n_rows = cpu_mesh_2x2, 1, 8, 4
    rng = np.random.default_rng(605)
    p_host = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True], roomy=False)
    s = Stack(p_host, n_rows)

    parts = [_face(rng.normal(size=(1, n_mu, n_mu)), mesh), _face(rng.normal(size=(1, n_mu, n_mu)), mesh)]
    w = rng.normal(size=(2, n_rows))

    # Inject worker failure on first add -> surfaces on second add AND frees second batch's spills!
    released_spills = []
    orig_release = hs.release_host_spill

    def _spy_release(sp):
        released_spills.append(sp)
        return orig_release(sp)

    with monkeypatch.context() as mp:
        mp.setattr(s.store, "axpy_slot", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("axpy_boom")))
        mp.setattr(hs, "release_host_spill", _spy_release)
        s.add(w, range(0, 1), parts)
        with pytest.raises(RuntimeError, match="axpy_boom"):
            s.add(w, range(0, 1), parts)
    # Both batch 1 spills (2) and batch 2 spills (2) must have been released!
    assert len(released_spills) >= 4
    assert all(sp.is_deleted() for sp in released_spills)

    # Stack.release must call writer.close(suppress_error=True) BEFORE store.release()!
    events: list[str] = []
    orig_close = s._writer.close
    orig_store_rel = s.store.release
    monkeypatch.setattr(s._writer, "close", lambda **kw: (events.append(f"close:{kw}"), orig_close(**kw))[1])
    monkeypatch.setattr(s.store, "release", lambda: (events.append("store.release"), orig_store_rel())[1])
    s.release()
    assert events == ["close:{'suppress_error': True}", "store.release"]
    assert s._writer is None


def test_stack_put_forwards_optional_writer(cpu_mesh_2x2, monkeypatch):
    """Stack.put forwards writer= to store.put_device when provided and omits it when None."""
    mesh = cpu_mesh_2x2
    p_host = _make_prep(mesh, n_q=2, n_mu=4, real_mask=[True, True], roomy=False)
    s = Stack(p_host, 2)
    seen_kw: list[dict] = []
    orig_put = s.store.put_device

    def _spy_put(q0, arr, **kw):
        seen_kw.append(dict(kw))
        return orig_put(q0, arr, **kw)

    monkeypatch.setattr(s.store, "put_device", _spy_put)
    x0 = _face(np.ones((1, 4, 4), dtype=np.float64), mesh)
    x1 = _face(np.full((1, 4, 4), 2.0, dtype=np.float64), mesh)

    s.put(0, range(0, 1), x0)
    assert seen_kw[-1] == {}

    with AsyncQStoreWriter(s.store) as writer:
        s.put(1, range(1, 2), x1, writer=writer)
    assert seen_kw[-1] == {"writer": writer}
    np.testing.assert_allclose(np.asarray(s.get(1, range(1, 2))), 2.0, atol=1e-15)
    s.release()


# ---------------------------------------------------------------------------
# 4. Preparation hardening: prefetch priming, single V_q fetch, static blocks
# ---------------------------------------------------------------------------

def test_preparation_fields_prefetch_and_single_vq_fetch(cpu_mesh_2x2, monkeypatch):
    """_fields primes prefetch(iq+1) before closure(), avoids double V_q fetch, and uses AsyncQStoreWriter."""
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
            return _rows(np.ones((1, n_mu, n_g), dtype=np.float64 if real else np.complex128), mesh), w, real, 0.0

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
    # Exactly 1 get_device per group (NO pre-scan double read for float64 V_q!)
    assert get_spans == [(0, 1), (1, 2), (2, 3)]
    assert prep.real.all() and prep.frame.real and prep.closure.real
    # prefetch(1) happens between make(0) and closure(0); prefetch(2) between make(1) and closure(1); no prefetch(3)!
    assert events == [
        ("make", 0), ("prefetch", 1), ("closure", 0),
        ("make", 1), ("prefetch", 2), ("closure", 0),
        ("make", 2), ("closure", 0),
    ]
    prep.release()
    host_v_real.release()

    # B) Multi-group complex128 host V_q when roomy=True: g_idx >= 1 cached -> STILL 1 fetch per group!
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
        def __init__(self, crystal, op, wfn, meta, config, *, zeta_source, mesh_xy):
            self.crystal = crystal
            order.append("Potentials.__init__")

        def prefetch(self, iq):
            order.append(f"Potentials.prefetch({iq})")

        def close(self):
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


def test_preparation_blocks_static_pow2_cold_warm_invariant_and_named_closures(cpu_mesh_2x2, monkeypatch):
    """prep.blocks uses memory.room(bucketed=True) (never bucketed=False) + pow2 snapping + named closures."""
    from lxkit import memory

    mesh = cpu_mesh_2x2
    prep = _make_prep(mesh, n_q=1, n_mu=4096, real_mask=[False], roomy=False, device_budget=40e9)

    room_calls: list[bool] = []
    cur_room = [40e9]

    def _spy_room(*, bucketed: bool = True):
        assert bucketed is True, "prep.blocks must query memory.room(bucketed=True), never bucketed=False"
        room_calls.append(bucketed)
        return int(cur_room[0])

    monkeypatch.setattr(memory, "room", _spy_room)

    for both in (False, True):
        for held in (1, 2, 3, 4):
            chunks = prep.blocks(16, range(0, 1), held=held, both=both)
            sz = len(chunks[0])
            assert sz >= 1 and (sz & (sz - 1)) == 0, f"non-power-of-2 block size {sz} (both={both}, held={held})"
            assert sum(len(c) for c in chunks) == 16
    assert room_calls and all(room_calls)

    # both=True produces strictly smaller or equal blocks than both=False
    b_single = prep.blocks(16, range(0, 1), held=3, both=False)
    b_both = prep.blocks(16, range(0, 1), held=3, both=True)
    assert len(b_both[0]) <= len(b_single[0])

    # Tight live residency gracefully shrinks block size down to pow2 (even down to 1 under heavy residency)
    cur_room[0] = 2.0e9
    chunks_res_tight = prep.blocks(16, range(0, 1), held=3, both=False)
    assert len(chunks_res_tight[0]) <= len(b_single[0])
    assert all(len(c) == 1 for c in chunks_res_tight) and len(chunks_res_tight) == 16

    # Tiny budget where work * matrix > device_budget clamps cleanly to size=1
    cur_room[0] = 40e9
    prep_tight = _make_prep(mesh, n_q=1, n_mu=4096, real_mask=[False], roomy=False, device_budget=1e9)
    chunks_tight = prep_tight.blocks(8, range(0, 1), held=3, both=True)
    assert all(len(c) == 1 for c in chunks_tight) and len(chunks_tight) == 8

    # Descriptive names on _spread_program and _collect_program closures & lowered HLO
    prep_mod._spread_program.cache_clear()
    prep_mod._collect_program.cache_clear()
    sp_prog = prep_mod._spread_program(mesh, 2, donate=False)
    co_prog = prep_mod._collect_program(mesh, 2, donate=False)
    x = _face(np.ones((1, 4, 4), dtype=np.float64), mesh)
    w_s = pw.everywhere(np.ones(2, dtype=np.float64), mesh)
    w_c = pw.everywhere(np.ones((2, 1), dtype=np.float64), mesh)
    assert "_stack_spread" in sp_prog.lower((x, x), w_s, x).as_text("hlo").splitlines()[0]
    assert "_stack_collect" in co_prog.lower(x, w_c, (x, x)).as_text("hlo").splitlines()[0]


# ---------------------------------------------------------------------------
# 5. wave_rows.py: 1 GiB wave_chunks cap & compiled(..., name=...)
# ---------------------------------------------------------------------------

def test_wave_chunks_uses_full_1gib_tile_bytes_and_compiled_name(cpu_mesh_1x1, monkeypatch):
    """wave_chunks caps at TILE_BYTES (1 GiB, not 256 MiB PJRT cap) and compiled(name=...) names HLO."""
    from runtime import tiles

    # 1024 waves * 1 MiB/wave = 1 GiB total: fits in 1 chunk under TILE_BYTES (1 GiB),
    # whereas old 256 MiB cap forced 4 chunks!
    width, starts = wr.wave_chunks(1024, float(1 << 20))
    assert width == 1024 and len(starts) == 1

    # Shrinking PJRT_DOUBLE_BUF_BYTES does NOT shrink pure-GPU wave_chunks
    with monkeypatch.context() as mp:
        mp.setattr(tiles, "PJRT_DOUBLE_BUF_BYTES", 1 << 20)
        width_pjrt, starts_pjrt = wr.wave_chunks(1024, float(1 << 20))
    assert width_pjrt == 1024 and len(starts_pjrt) == 1

    # Shrinking TILE_BYTES DOES chunk wave_chunks cleanly
    with monkeypatch.context() as mp:
        mp.setattr(tiles, "TILE_BYTES", 256 << 20)
        width_small, starts_small = wr.wave_chunks(1024, float(1 << 20))
    assert width_small == 256 and len(starts_small) == 4

    # compiled(..., name=...) sets HLO module name without mutating the original function
    mesh = cpu_mesh_1x1

    def orig_fn(x):
        return x * 2.0

    prog_named = wr.compiled(mesh, orig_fn, (P(),), P(), name="wave6c_test_kernel")
    prog_plain = wr.compiled(mesh, orig_fn, (P(),), P())
    assert orig_fn.__name__ == "orig_fn"

    x = jax.device_put(jnp.ones(4, dtype=jnp.float64), NamedSharding(mesh, P()))
    np.testing.assert_allclose(np.asarray(prog_named(x)), 2.0)
    np.testing.assert_allclose(np.asarray(prog_plain(x)), 2.0)
    assert "wave6c_test_kernel" in prog_named.lower(x).as_text("hlo").splitlines()[0]
    assert "orig_fn" in prog_plain.lower(x).as_text("hlo").splitlines()[0]

    # real_rows_sharded_program carries descriptive HLO name
    wr.real_rows_sharded_program.cache_clear()
    rr_prog = wr.real_rows_sharded_program(mesh, P(None, ("x", "y"), None))
    arr_c = jax.device_put(jnp.ones((1, 2, 4), dtype=jnp.complex128), NamedSharding(mesh, P(None, ("x", "y"), None)))
    assert "real_rows_sharded" in rr_prog.lower(arr_c).as_text("hlo").splitlines()[0]
