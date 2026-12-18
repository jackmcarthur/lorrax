"""Wave 33 unit tests: control-plane deadlock visibility, eager Jacobi symmetry,
compile_ahead safety, psi_G_store future draining, and tier-switching/accounting guards.

Covers:
1. ``ffi.common.broadcast.wait_for_key``: 60 s heartbeats write to ``sys.stderr``
   even when ``sys.stdout`` is redirected to ``/dev/null`` (ProductionStdout),
   tag ``[rank=... key=...]``, and survive raising ``pending()`` callbacks.
2. Diagnostic stderr routing in ``runtime.aot_memory.announce_once``,
   ``ffi.fft._demote_if_any_failed``, and ``occurrence=... rank=...`` tags in
   ``common.jax_compile_cache._check_compile_record``.
3. ``distrib_la.local_eigh._retry_nonfinite_with_jacobi``: eager GPU path
   compiles and runs symmetrically through ``_eager_jacobi_retry_program``
   (``lax.cond`` JIT) even when ``any_retry=False``, preventing 1-rank
   ``_compile_sequence`` deadlocks.
4. ``common.jax_compile_cache.compile_ahead``: synchronous compile fallback on
   the calling thread when ``compiler_ir`` returns ``None`` (never submits an
   unslotted compile to ``_pool()``).
5. ``common.psi_G_store.load_parent_psi_G``: unconditional ``try/finally``
   drain of ``compile_ahead`` futures (``finish_pending``, ``consumer_pending``,
   ``insert_pending``) when a chunk read raises.
6. Wave 33 tier-switching & accounting invariants: ``effective_linalg_resident_peak``,
   ``vacate_psi_faces_for_class2`` pressure-gated eviction, ``slice_host_spill``,
   ``select_subtile_2d_grid`` (SubTile2D), ``CapacityLedger``, and ``SynthesisTau``.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh_1x1() -> Mesh:
    dev = jax.devices("cpu")[0]
    return Mesh(np.asarray([dev]).reshape(1, 1), ("x", "y"))


def _make_hermitian(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.complexfloating):
        raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    else:
        raw = rng.normal(size=shape)
    return (0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))).astype(dtype)


# ---------------------------------------------------------------------------
# 1. Deadlock heartbeat visibility to stderr & pending() error survival
# ---------------------------------------------------------------------------


def test_w33_wait_for_key_stderr_heartbeats_and_pending_resilience(monkeypatch):
    """wait_for_key logs [host control] heartbeats to sys.stderr even with stdout=/dev/null
    and survives a raising pending() probe without aborting the wait."""
    import sys
    from ffi.common import broadcast as bc

    monkeypatch.setattr(bc, "_HEARTBEAT_MS", 5)

    class _FlakyClient:
        def __init__(self, fail_times: int, reply: bytes = b"payload", sleep_s: float = 0.0):
            self.calls = 0
            self.fail_times = fail_times
            self.reply = reply
            self.sleep_s = sleep_s

        def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
            self.calls += 1
            if self.calls <= self.fail_times:
                if self.sleep_s > 0.0:
                    time.sleep(self.sleep_s)
                raise TimeoutError("DEADLINE_EXCEEDED")
            return self.reply

    # (a) Normal pending() probe while sys.stdout is /dev/null (ProductionStdout model)
    err_buf = io.StringIO()
    client = _FlakyClient(fail_times=2, reply=b"ready")
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        monkeypatch.setattr(sys, "stdout", devnull)
        monkeypatch.setattr(sys, "stderr", err_buf)
        monkeypatch.setattr(jax, "process_index", lambda: 3)
        out = bc.wait_for_key(
            client,
            "lorrax/compile/42/complete",
            0,
            what="every rank's record (occurrence=42 rank=3)",
            pending=lambda: "missing rank(s) 7, 11",
        )
    assert out == b"ready"
    assert client.calls == 3
    err_text = err_buf.getvalue()
    assert "[host control]" in err_text
    assert "[rank=3 key=lorrax/compile/42/complete]" in err_text
    assert "still waiting for every rank's record (occurrence=42 rank=3)" in err_text
    assert "missing rank(s) 7, 11" in err_text

    # (b) pending() raises transient RPC error -> logs fallback and keeps waiting!
    err_buf2 = io.StringIO()
    client2 = _FlakyClient(fail_times=2, reply=b"ok-after-hiccup")
    probe_calls = [0]

    def _flaky_pending() -> str:
        probe_calls[0] += 1
        if probe_calls[0] == 1:
            raise RuntimeError("transient gRPC reset")
        return "missing rank(s) 1"

    with open(os.devnull, "w", encoding="utf-8") as devnull:
        monkeypatch.setattr(sys, "stdout", devnull)
        monkeypatch.setattr(sys, "stderr", err_buf2)
        monkeypatch.setattr(jax, "process_index", lambda: (_ for _ in ()).throw(RuntimeError("no dist")))
        out2 = bc.wait_for_key(
            client2,
            "lorrax/test/k2",
            0,
            what="peer sync",
            pending=_flaky_pending,
        )
    assert out2 == b"ok-after-hiccup"
    assert probe_calls[0] == 2
    err_text2 = err_buf2.getvalue()
    assert "[rank=? key=lorrax/test/k2]" in err_text2
    assert "(pending probe failed: RuntimeError: transient gRPC reset)" in err_text2
    assert "missing rank(s) 1" in err_text2

    # (c) Deadline expiry with raising pending() still raises TimeoutError cleanly
    client3 = _FlakyClient(fail_times=100, sleep_s=0.002)
    with pytest.raises(TimeoutError, match=r"pending probe failed: OSError: rpc down"):
        bc.wait_for_key(
            client3,
            "lorrax/test/deadline",
            1,
            what="deadline test",
            pending=lambda: (_ for _ in ()).throw(OSError("rpc down")),
        )


def test_w33_diagnostic_banners_route_to_stderr_and_compile_record_tags(monkeypatch):
    """aot_memory.announce_once and ffi.fft._demote_if_any_failed write to sys.stderr;
    jax_compile_cache._check_compile_record tags occurrence & rank in wait what=."""
    import sys
    from common import jax_compile_cache as jcc
    from ffi import fft as ffi_fft
    from ffi.common import broadcast as bc
    from runtime import aot_memory

    # (a) aot_memory.announce_once -> sys.stderr under stdout=/dev/null
    err_buf = io.StringIO()
    monkeypatch.setattr(aot_memory, "_announced", set())
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        monkeypatch.setattr(sys, "stdout", devnull)
        monkeypatch.setattr(sys, "stderr", err_buf)
        aot_memory.announce_once("w33-test-key", "conservative scratch figure")
        aot_memory.announce_once("w33-test-key", "should dedupe")
    lines = [ln for ln in err_buf.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 1
    assert "[memory-model]" in lines[0] and "conservative scratch figure" in lines[0]

    # (b) ffi.fft._demote_if_any_failed -> sys.stderr under stdout=/dev/null
    err_buf2 = io.StringIO()
    down_slot: list[str] = []
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    monkeypatch.setattr(
        bc, "reduce_bytes_to_all",
        lambda buf, **_kw: np.asarray([1], dtype=np.uint8),
    )
    monkeypatch.setattr(jcc, "record_demotion", lambda *_a, **_kw: None)
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        monkeypatch.setattr(sys, "stdout", devnull)
        monkeypatch.setattr(sys, "stderr", err_buf2)
        demoted = ffi_fft._demote_if_any_failed(
            lambda _m: (_ for _ in ()).throw(RuntimeError("nvrtc boom")),
            None,
            down_slot,
            "w33-test-probe",
            "peer failed",
            "fallback to XLA. ",
        )
    assert demoted is True
    assert "*** [kconv] DEMOTED: fallback to XLA.  Cause: nvrtc boom ***" in err_buf2.getvalue()

    # (c) jax_compile_cache._check_compile_record tags occurrence & rank in what=
    seen_what: list[str] = []
    orig_state = (jcc._STATE.proc_idx, jcc._STATE.n_proc, jcc._STATE._compile_client,
                  jcc._STATE.compile_agreement_timeout_s)
    payload_ok = json.dumps(
        {"rank": 0, "module": "demo_mod", "occurrence": 17, "key": "k_abc"},
        sort_keys=True,
    ).encode("utf-8")
    try:
        jcc._STATE.n_proc = 4
        jcc._STATE._compile_client = object()
        jcc._STATE.compile_agreement_timeout_s = 10.0

        def _fake_collect(_client, _prefix, _nproc, _tms, *, what):
            seen_what.append(("rank0", what))
            return [payload_ok] * 4

        def _fake_wait(_client, _key, _tms, *, what, pending=None):
            seen_what.append(("peer", what))
            return payload_ok

        monkeypatch.setattr(bc, "collect_rank_records", _fake_collect)
        monkeypatch.setattr(bc, "wait_for_key", _fake_wait)

        jcc._STATE.proc_idx = 0
        jcc._check_compile_record("demo_mod", "k_abc", 17)
        jcc._STATE.proc_idx = 2
        jcc._check_compile_record("demo_mod", "k_abc", 17)
    finally:
        (jcc._STATE.proc_idx, jcc._STATE.n_proc, jcc._STATE._compile_client,
         jcc._STATE.compile_agreement_timeout_s) = orig_state

    assert len(seen_what) == 2
    assert seen_what[0][0] == "rank0" and "occurrence=17" in seen_what[0][1] and "rank=0" in seen_what[0][1]
    assert seen_what[1][0] == "peer" and "occurrence=17" in seen_what[1][1] and "rank=2" in seen_what[1][1]


# ---------------------------------------------------------------------------
# 2. Symmetric eager Jacobi fallback in local_eigh (no 1-rank compile drift)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("leg", ["CUDA", "ROCM"])
def test_w33_local_eigh_eager_jacobi_symmetric_lax_cond_compile(monkeypatch, leg):
    """Eager _retry_nonfinite_with_jacobi compiles the same lax.cond JIT program
    when any_retry=False (healthy rank 0) and when any_retry=True (failing rank 1)."""
    from distrib_la import local_eigh as le

    jax.config.update("jax_enable_x64", True)
    le._eager_jacobi_retry_program.cache_clear()
    monkeypatch.setattr(le, "_JACOBI_FALLBACK_WARNED", set())

    real_eigh = jnp.linalg.eigh
    trace_calls = [0]
    runtime_calls: list[tuple[int, ...]] = []

    def _spy_jacobi(mat):
        trace_calls[0] += 1
        jax.debug.callback(lambda x: runtime_calls.append(tuple(x.shape)), mat)
        return real_eigh(mat)

    monkeypatch.setattr(le, "eigh_local_jacobi", _spy_jacobi)

    rng = np.random.default_rng(3301)

    # --- 2D eager case ---
    b2 = jnp.asarray(_make_hermitian(rng, (6, 6), np.complex128))
    w_ok, v_ok = real_eigh(b2)
    w_bad = jnp.full_like(w_ok, jnp.nan)
    v_bad = jnp.full_like(v_ok, jnp.nan)

    # Healthy rank (any_retry=False) MUST STILL enter & compile _eager_jacobi_retry_program!
    w0, v0 = le._retry_nonfinite_with_jacobi(b2, w_ok, v_ok, leg=leg)
    jax.block_until_ready((w0, v0))
    jax.effects_barrier()
    info_after_healthy = le._eager_jacobi_retry_program.cache_info()
    assert info_after_healthy.misses == 1, "healthy eager call must compile symmetric lax.cond JIT"
    assert trace_calls[0] == 1, "lax.cond must trace Jacobi branch symmetrically on healthy rank"
    assert runtime_calls == [], "healthy rank must execute 0 runtime Jacobi repairs"
    np.testing.assert_array_equal(np.asarray(w0), np.asarray(w_ok))
    np.testing.assert_array_equal(np.asarray(v0), np.asarray(v_ok))

    # Failing rank (any_retry=True) hits the EXACT SAME compiled JIT (0 extra traces/compiles!)
    w1, v1 = le._retry_nonfinite_with_jacobi(b2, w_bad, v_bad, leg=leg)
    jax.block_until_ready((w1, v1))
    jax.effects_barrier()
    info_after_fail = le._eager_jacobi_retry_program.cache_info()
    assert info_after_fail.misses == 1 and info_after_fail.hits >= 1
    assert trace_calls[0] == 1, "failing rank must reuse the exact same compiled program"
    assert runtime_calls == [(6, 6)]
    b2_np, w1_np, v1_np = np.asarray(b2), np.asarray(w1), np.asarray(v1)
    np.testing.assert_allclose(b2_np @ v1_np, v1_np * w1_np[None], atol=1e-13)

    # Non-finite input stays non-finite and executes 0 runtime Jacobi repairs (still 0 extra compiles).
    # Construct via jnp.asarray (matching b2) rather than b2.at[0, 0].set(jnp.nan), because
    # JAX 0.12's scatter fastpath can inherit a stale AbstractMesh from earlier mesh-sharded
    # .at[...].set(jnp.nan) calls in the same process and change b2_nan.aval.sharding.
    runtime_calls.clear()
    b2_nan_host = np.array(b2, copy=True)
    b2_nan_host[0, 0] = np.nan
    b2_nan = jnp.asarray(b2_nan_host)
    wn, vn = le._retry_nonfinite_with_jacobi(b2_nan, w_bad, v_bad, leg=leg)
    jax.block_until_ready((wn, vn))
    jax.effects_barrier()
    assert trace_calls[0] == 1
    assert runtime_calls == []
    assert not (np.isfinite(np.asarray(wn)).all() and np.isfinite(np.asarray(vn)).all())

    # --- Batched 3D eager case ---
    runtime_calls.clear()
    b3 = jnp.asarray(_make_hermitian(rng, (3, 6, 6), np.complex128))
    w3_ok, v3_ok = real_eigh(b3)
    w3_partial_host = np.array(w3_ok, copy=True)
    w3_partial_host[1] = np.nan
    v3_partial_host = np.array(v3_ok, copy=True)
    v3_partial_host[1] = np.nan
    w3_partial = jnp.asarray(w3_partial_host)
    v3_partial = jnp.asarray(v3_partial_host)

    traces_before_3d = trace_calls[0]
    w3_0, v3_0 = le._retry_nonfinite_with_jacobi(b3, w3_ok, v3_ok, leg=leg)
    jax.block_until_ready((w3_0, v3_0))
    jax.effects_barrier()
    assert trace_calls[0] == traces_before_3d + 1
    assert runtime_calls == []

    w3_1, v3_1 = le._retry_nonfinite_with_jacobi(b3, w3_partial, v3_partial, leg=leg)
    jax.block_until_ready((w3_1, v3_1))
    jax.effects_barrier()
    assert trace_calls[0] == traces_before_3d + 1, "3D failing rank must reuse 3D healthy compile"
    assert runtime_calls == [(6, 6)], "only the 1 failed slice in the 3-matrix batch runs Jacobi"
    b3_np, w3_1_np, v3_1_np = np.asarray(b3), np.asarray(w3_1), np.asarray(v3_1)
    np.testing.assert_allclose(b3_np[1] @ v3_1_np[1], v3_1_np[1] * w3_1_np[1][None], atol=1e-13)


# ---------------------------------------------------------------------------
# 3. compile_ahead synchronous fallback when module is None
# ---------------------------------------------------------------------------


def test_w33_compile_ahead_synchronous_fallback_when_module_is_none(monkeypatch):
    """When compiler_ir returns None (or is absent), compile_ahead compiles synchronously
    on the calling thread instead of submitting an unslotted compile to _pool()."""
    from common import jax_compile_cache as jcc

    main_tid = threading.get_ident()
    compile_tids: list[int] = []

    monkeypatch.setattr(
        jcc, "_pool",
        lambda: (_ for _ in ()).throw(AssertionError("_pool() must NEVER be called when module is None")),
    )

    class _LoweredNone:
        def __init__(self, *, should_fail: bool = False):
            self._should_fail = should_fail

        def compiler_ir(self, *_args):
            return None

        def compile(self):
            compile_tids.append(threading.get_ident())
            if self._should_fail:
                raise RuntimeError("sync compile boom")
            return "compiled-executable-token"

    class _Prog:
        def __init__(self, *, should_fail: bool = False):
            self._should_fail = should_fail

        def lower(self, *_args):
            return _LoweredNone(should_fail=self._should_fail)

    fut_ok = jcc.compile_ahead(_Prog(), jax.ShapeDtypeStruct((4,), np.float64))
    assert isinstance(fut_ok, Future)
    assert fut_ok.done()
    assert fut_ok.result() == "compiled-executable-token"
    assert compile_tids == [main_tid]

    fut_err = jcc.compile_ahead(_Prog(should_fail=True), jax.ShapeDtypeStruct((4,), np.float64))
    assert isinstance(fut_err, Future)
    assert fut_err.done()
    assert compile_tids == [main_tid, main_tid]
    with pytest.raises(RuntimeError, match="sync compile boom"):
        fut_err.result()


# ---------------------------------------------------------------------------
# 4. psi_G_store try/finally drains pending compile_ahead futures on exception
# ---------------------------------------------------------------------------


def test_w33_psi_g_store_drains_compile_ahead_futures_on_exception(monkeypatch):
    """load_parent_psi_G unconditionally drains finish_pending / consumer_pending /
    insert_pending compile_ahead futures via wait(...) before an exception escapes."""
    from common import jax_compile_cache as jcc, psi_G_store as pgs, wfn_transforms as wt

    mesh = _mesh_1x1()
    fft_grid = (4, 4, 4)
    nk, nb, ns, ng = 2, 4, 1, 8
    sidx = np.tile(np.arange(ng, dtype=np.int32), (nk, 1))
    kvecs = np.zeros((nk, 3), dtype=np.float64)
    cidx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32)

    submitted_futs: list[Future] = []
    finished_count = [0]
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=2) as test_pool:
        def _slow_compile_ahead(_kern, *_args):
            def _work():
                time.sleep(0.06)
                with lock:
                    finished_count[0] += 1
                return "unused-compiled"

            fut = test_pool.submit(_work)
            submitted_futs.append(fut)
            return fut

        monkeypatch.setattr(jcc, "compile_ahead", _slow_compile_ahead)

        class _FailingLoader:
            nkpts = nk
            nbands = nb
            nspinor = ns
            ngkmax = ng

            def box_index(self, k="ibz"):
                return sidx

            def kvecs(self, k="ibz"):
                return kvecs

            def load(self, bands, **_kw):
                raise RuntimeError("injected chunk read error")

        meta = SimpleNamespace(
            fft_grid=fft_grid, nspinor=ns, nk_tot=nk, b_id_4_user=nb, mu_basis=None,
        )
        wt._EXECUTABLES.clear()
        with pytest.raises(RuntimeError, match="injected chunk read error"):
            pgs.load_parent_psi_G(
                wfn=_FailingLoader(),
                mesh_xy=mesh,
                meta=meta,
                band_range=(0, nb),
                band_chunk=2,
                centroid_indices=cidx,
                centroid_lattice=fft_grid,
                placement="device",
                single_face=True,
                show_progress=False,
                print_fn=lambda *_a: None,
            )

        assert len(submitted_futs) >= 3, (
            f"expected finish_pending + consumer_pending + insert_pending futures, got {len(submitted_futs)}"
        )
        assert all(f.done() for f in submitted_futs), (
            "all compile_ahead futures must be drained in finally before exception propagates"
        )
        assert finished_count[0] == len(submitted_futs)


# ---------------------------------------------------------------------------
# 5. Wave 33 switching & accounting invariants
# ---------------------------------------------------------------------------


def test_w33_effective_linalg_resident_peak_switching():
    """effective_linalg_resident_peak avoids phantom cuSOLVERMp ctx tax under auto/local
    while respecting distributed, non-mesh, large-matrix, and budget fallbacks."""
    from gw.stage_inventory import effective_linalg_resident_peak

    gb = float(1 << 30)
    m_small = 0.05 * gb       # 50 MiB/rank; P=4 -> n2 = 200 MiB -> single_ws = 1.1 GiB
    ctx = 3.6 * gb

    # Small/medium auto: local_peak (0 ctx) beats dist_peak (3.6 GB ctx)
    p_auto = effective_linalg_resident_peak(
        psi_dev_bytes=1.0 * gb, faces_bytes=0.5 * gb,
        m_bytes=m_small, n_q=8, ranks=4, is_cuda=True,
        ctx_bytes=ctx, linalg="auto", tiles_mesh=True, budget_bytes=32.0 * gb,
    )
    p_dist = effective_linalg_resident_peak(
        psi_dev_bytes=1.0 * gb, faces_bytes=0.5 * gb,
        m_bytes=m_small, n_q=8, ranks=4, is_cuda=True,
        ctx_bytes=ctx, linalg="distributed", tiles_mesh=True, budget_bytes=32.0 * gb,
    )
    assert p_auto < p_dist
    assert p_dist - p_auto > 1.0 * gb

    # tiles_mesh=False forces distributed peak
    p_nomesh = effective_linalg_resident_peak(
        psi_dev_bytes=1.0 * gb, faces_bytes=0.5 * gb,
        m_bytes=m_small, n_q=8, ranks=4, is_cuda=True,
        ctx_bytes=ctx, linalg="auto", tiles_mesh=False, budget_bytes=32.0 * gb,
    )
    assert p_nomesh == p_dist

    # n_q < ranks with single_ws > 3 GiB falls back to distributed peak
    m_big = 0.25 * gb  # P=4 -> n2 = 1.0 GiB -> single_ws = 5.5 GiB > 3 GiB
    p_big_auto = effective_linalg_resident_peak(
        m_bytes=m_big, n_q=2, ranks=4, is_cuda=True, ctx_bytes=ctx, linalg="auto",
    )
    p_big_dist = effective_linalg_resident_peak(
        m_bytes=m_big, n_q=2, ranks=4, is_cuda=True, ctx_bytes=ctx, linalg="distributed",
    )
    assert p_big_auto == p_big_dist

    # Tight budget where local_peak exceeds budget_bytes falls back to dist_peak
    p_tight = effective_linalg_resident_peak(
        psi_dev_bytes=1.0 * gb, faces_bytes=0.5 * gb,
        m_bytes=m_small, n_q=8, ranks=4, is_cuda=True,
        ctx_bytes=ctx, linalg="auto", budget_bytes=2.0 * gb,
    )
    assert p_tight == p_dist


def test_w33_pressure_gated_eviction_vacate_psi_faces(monkeypatch):
    """vacate_psi_faces_for_class2 is a zero-tax no-op below 0.85*budget and
    unconditionally restores psi_nmu on normal exit and exception above threshold."""
    import distrib_la
    from gw.screening import vacate_psi_faces_for_class2

    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")

    mesh = _mesh_1x1()
    sh_nmu = NamedSharding(mesh, P(None, "x", None, "y"))
    rng = np.random.default_rng(3305)
    psi_orig = (rng.normal(size=(2, 4, 1, 6)) + 1j * rng.normal(size=(2, 4, 1, 6))).astype(np.complex128)
    carrier = SimpleNamespace(
        psi_nmu=jax.device_put(psi_orig, sh_nmu),
        psi_mun=None,
        layout="face",
    )
    budget = float(100 << 20)
    host_avail = float(4 << 30)

    # Below 0.85 * budget -> Tier-1 resident preserved (no eviction!)
    orig_ref = carrier.psi_nmu
    with vacate_psi_faces_for_class2(
        carrier, mesh,
        estimated_peak_with_f=0.50 * budget,
        budget_bytes=budget,
        host_avail_bytes=host_avail,
        stage_label="w33-low-pressure",
    ) as vacated:
        assert vacated is False
        assert carrier.psi_nmu is orig_ref
        assert not carrier.psi_nmu.is_deleted()

    # Above 0.85 * budget -> vacates during inner stage and restores bit-for-bit
    with vacate_psi_faces_for_class2(
        carrier, mesh,
        estimated_peak_with_f=0.95 * budget,
        budget_bytes=budget,
        host_avail_bytes=host_avail,
        stage_label="w33-high-pressure",
    ) as vacated:
        assert vacated is True
        assert carrier.psi_nmu is None
    assert carrier.psi_nmu is not None and not carrier.psi_nmu.is_deleted()
    np.testing.assert_array_equal(np.asarray(carrier.psi_nmu), psi_orig)

    # Exception inside inner stage still unconditionally restores psi_nmu!
    with pytest.raises(RuntimeError, match="inner stage boom"):
        with vacate_psi_faces_for_class2(
            carrier, mesh,
            estimated_peak_with_f=0.95 * budget,
            budget_bytes=budget,
            host_avail_bytes=host_avail,
            stage_label="w33-exception-restore",
        ) as vacated:
            assert vacated is True
            assert carrier.psi_nmu is None
            raise RuntimeError("inner stage boom")
    assert carrier.psi_nmu is not None and not carrier.psi_nmu.is_deleted()
    np.testing.assert_array_equal(np.asarray(carrier.psi_nmu), psi_orig)


def test_w33_slice_host_spill_and_subtile_2d_grid():
    """slice_host_spill matches HostSpill/QHostSpill slices bit-for-bit;
    select_subtile_2d_grid enforces headroom, min width, and SUMMA crossover."""
    from common.collectives import slice_host_spill, spill_to_host, spill_to_q_host
    from gw.subtile_stream import select_subtile_2d_grid

    mesh = _mesh_1x1()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(3306)
    arr_np = (rng.normal(size=(5, 4, 4)) + 1j * rng.normal(size=(5, 4, 4))).astype(np.complex128)

    for spill in (
        spill_to_host(jax.device_put(arr_np, sh), delete=True),
        spill_to_q_host(jax.device_put(arr_np, sh), delete=True),
    ):
        s1 = slice_host_spill(spill, 2, 3)
        np.testing.assert_array_equal(np.asarray(s1), arr_np[2:3])
        s2 = slice_host_spill(spill, 1, 4)
        np.testing.assert_array_equal(np.asarray(s2), arr_np[1:4])
        with pytest.raises(IndexError):
            slice_host_spill(spill, 3, 2)
        with pytest.raises(IndexError):
            slice_host_spill(spill, 0, 6)

    # SubTile2D grid selection: prefers smallest area, respects headroom & min width & crossover
    assert select_subtile_2d_grid(
        512, 512, need_bytes_fn=lambda r, c: r * c * 16, room_bytes=0.0,
    ) is None

    sel = select_subtile_2d_grid(
        512, 512,
        need_bytes_fn=lambda r, c: r * c * 16,
        room_bytes=2.0e6,
        safety=0.90,
        headroom_target_bytes=1.2e6,
        min_subtile_width=128,
        n_tau_eff=16,
    )
    assert sel is not None
    n_r, n_c, s_mu, s_nu = sel
    assert (n_r, n_c) != (1, 1)
    assert s_mu >= 128 and s_nu >= 128
    assert s_mu * s_nu * 16 <= 1.2e6
    assert n_r * n_c <= max(16, 2 * 16)

    # Impossible constraint under min_subtile_width returns None (triggers face SUMMA fallback)
    impossible = select_subtile_2d_grid(
        512, 512,
        need_bytes_fn=lambda r, c: r * c * 16,
        room_bytes=1024.0,
        min_subtile_width=128,
    )
    assert impossible is None


def test_w33_capacity_ledger_and_synthesis_tau_accounting(monkeypatch):
    """CapacityLedger baseline/available accounting, reserve_ephemeral deduplication,
    and SynthesisTau.fits preview integration."""
    from gw.mpa.sigma_synthesis_tau import SynthesisTau
    from gw.tangential_recipe import CapacityLedger
    from lxkit import memory as lx_mem
    from runtime import aot_memory

    mesh = _mesh_1x1()
    meta = SimpleNamespace(nk_tot=4, nspinor=1, n_rmu=16)
    ledger = CapacityLedger(
        meta, mesh_xy=mesh, device_budget_bytes=1000, baseline_bytes=300,
    )
    row_pass = ledger.preview(resident_bytes_per_rank=200, workspace_bytes_per_rank=100)
    assert row_pass["available_device_bytes_per_rank"] == 700
    assert row_pass["available_device_bytes_per_rank"] + ledger.baseline_bytes_per_rank == 1000
    assert row_pass["device_budget_status"] == "PASS"
    price_pass = ledger.price(row_pass)
    assert price_pass.bytes(1) == pytest.approx(600.0)

    # reserve_ephemeral deduplicates equal/smaller PASS rows and records peaks / FAILs
    admit_calls: list[tuple[str, float, float]] = []
    monkeypatch.setattr(
        lx_mem, "admit",
        lambda label, price, limit, **_kw: admit_calls.append((label, float(price.bytes(1)), float(limit))),
    )
    monkeypatch.setattr(lx_mem, "book", lambda *_a, **_kw: None)

    ledger.reserve_ephemeral("q_step", resident_bytes_per_rank=100, workspace_bytes_per_rank=50)
    n0 = len(ledger.entries)
    ledger.reserve_ephemeral("q_step", resident_bytes_per_rank=100, workspace_bytes_per_rank=50)
    assert len(ledger.entries) == n0, "equal ephemeral PASS must not bloat ledger.entries"
    ledger.reserve_ephemeral("q_step", resident_bytes_per_rank=500, workspace_bytes_per_rank=300)
    assert len(ledger.entries) == n0 + 1
    assert len(admit_calls) == 1
    assert admit_calls[0][1] == pytest.approx(1100.0)
    # Limit must be available (700) + baseline (300) == 1000 (not bare 700, which double-counts baseline!)
    assert admit_calls[0][2] == pytest.approx(1000.0)

    # reserve() FAIL also passes available + baseline == 1000 alongside self.price(row)
    ledger.reserve("over_stage", resident_bytes_per_rank=600, workspace_bytes_per_rank=200)
    assert len(admit_calls) == 2
    assert admit_calls[1][1] == pytest.approx(1100.0)
    assert admit_calls[1][2] == pytest.approx(1000.0)

    # SynthesisTau.fits uses peak.resident_increment (never int(peak.total) - counted)
    ledger2 = CapacityLedger(
        meta, mesh_xy=mesh, device_budget_bytes=2000, baseline_bytes=400,
    )
    ledger2.live_stages = ()
    dummy_arr = jax.device_put(np.zeros((10,), dtype=np.float64), NamedSharding(mesh, P()))
    tau = object.__new__(SynthesisTau)
    tau._meta = SimpleNamespace(tangential_capacity=ledger2)
    tau._synthesis = SimpleNamespace(resident_operands=lambda: (dummy_arr,))
    tau._native = 100

    # total=5000 would FAIL under `total - counted` (4920 > 1600), but resident_increment=300 PASSES (400 <= 1600)!
    inc_fits_peak = aot_memory.AotPeakBreakdown(
        compiled_peak=5000, cufft_scratch=0, total=5000,
        cufft_measured=True, fft_specs=(), resident_increment=300,
    )
    huge_inc_peak = aot_memory.AotPeakBreakdown(
        compiled_peak=3000, cufft_scratch=0, total=3000,
        cufft_measured=True, fft_specs=(), resident_increment=2000,
    )
    monkeypatch.setattr(aot_memory, "aot_kernel_peak_bytes", lambda _c: inc_fits_peak)
    assert tau.fits(object()) is True
    monkeypatch.setattr(aot_memory, "aot_kernel_peak_bytes", lambda _c: huge_inc_peak)
    assert tau.fits(object()) is False
