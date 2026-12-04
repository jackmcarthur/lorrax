"""Wave 7 Lane 2 unit & 4-device CPU tests.

Covers:
  1. Multi-node compile cache writer detection (shared vs node-local), non-rank-0
     cache writer patch, deferred MLIR serialization + async KV agreement on warm
     cache hits, cross-rank cache hit divergence warning, and GPU malloc_trim
     hysteresis.
  2. Startup ordering (`_enforce_required_ffi` strictly after
     `ensure_jax_compile_cache`) and content-keyed `kconv` readiness stamp
     caching/invalidation.
  3. `budget_bytes=shared_device_room(...)` forwarding on `qsgw_density`,
     `epsmat_export`, and `downfold` eigh planners.
  4. Exact numerical parity for `qsgw_density.symmetrise_density` (`lax.scan`),
     `epsmat_export._block_finish` sharded diagonal, `downfold._diag_max_of`
     sharded diagonal max, `v_q_g_flat._cached_v_head_miniBZ_fn_3d` (centrosymmetry
     + cache reuse), `_head_cols_prepare`, and `_resolve_ibz_q_list` deduplication.
  5. `gw_init._flush_zeta_files_if_disk` skipping whole-node `os.sync()` and
     no-op on in-memory `ZetaG`/`BispinorFitV`, `gw.mpa.sigma` `tau.*` fences
     respecting `timing.stage_sync()`, and C++ persistent workspace / non-blocking
     `phdf5` stream-wait contracts.
"""
from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import json
import os
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

_STACK = (runtime.initialize_communicator_stack()
          if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None)

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
MiB = 1 << 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeKvClient:
    """Thread-safe in-memory mock of JAX's distributed runtime KV client."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._kv: dict[str, bytes] = {}
        self._counters: dict[str, int] = {}

    def key_value_set_bytes(self, key: str, value: bytes) -> None:
        with self._cond:
            self._kv[str(key)] = bytes(value)
            self._cond.notify_all()

    def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
        deadline = time.monotonic() + max(0.001, timeout_ms / 1000.0)
        with self._cond:
            while key not in self._kv:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"DEADLINE_EXCEEDED waiting for {key}")
                self._cond.wait(timeout=rem)
            return self._kv[key]

    def key_value_increment(self, key: str, delta: int) -> int:
        with self._cond:
            val = self._counters.get(key, 0) + int(delta)
            self._counters[key] = val
            return val

    def key_value_dir_get_bytes(self, prefix: str) -> list[tuple[str, bytes]]:
        p = str(prefix).rstrip("/") + "/"
        with self._cond:
            return [(k, v) for k, v in self._kv.items() if k.startswith(p)]


def _square_mesh_2x2() -> Mesh:
    if _STACK is not None:
        return _STACK.mesh
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _rect_mesh_1x4() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(1, 4), ("x", "y"))


def _put(mesh: Mesh, arr, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a,
                                    NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


# ---------------------------------------------------------------------------
# 1. Multi-node compile cache writer, deferred warm-hit MLIR, divergence, GPU trim
# ---------------------------------------------------------------------------

def test_detect_cache_writer_shared_dir_elects_only_rank0(tmp_path):
    from common import jax_compile_cache as cache

    shared = tmp_path / "shared_cache"
    shared.mkdir()
    client = _FakeKvClient()
    n_proc = 8

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_proc) as pool:
        futs = [
            pool.submit(cache._detect_cache_writer, shared, r, n_proc, client)
            for r in range(n_proc)
        ]
        results = [f.result(timeout=15) for f in futs]

    assert results[0] == (True, False)
    assert all(res == (False, False) for res in results[1:])
    # Probe marker cleaned up on exit.
    assert list(shared.iterdir()) == []


def test_detect_cache_writer_node_local_elects_local_rank0_per_node(tmp_path):
    from common import jax_compile_cache as cache

    node_dirs = [tmp_path / "node0", tmp_path / "node1", tmp_path / "node2"]
    for d in node_dirs:
        d.mkdir()
    client = _FakeKvClient()
    # 3 nodes x 4 ranks/node = 12 ranks
    n_proc = 12
    dirs_by_rank = [node_dirs[r // 4] for r in range(n_proc)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_proc) as pool:
        futs = [
            pool.submit(cache._detect_cache_writer, dirs_by_rank[r], r, n_proc, client)
            for r in range(n_proc)
        ]
        results = [f.result(timeout=15) for f in futs]

    writers = [r for r, (is_w, nl) in enumerate(results) if is_w]
    assert writers == [0, 4, 8]
    assert all(nl is True for _, nl in results)
    for d in node_dirs:
        assert list(d.iterdir()) == []


def test_node_local_cache_writer_patch_allows_elected_non_zero_writer():
    from common import jax_compile_cache as cache

    written = []
    orig_calls = []

    fake_cc = types.ModuleType("jax._src.compilation_cache")
    fake_cc.put_executable_and_time = lambda key, name, exe, backend, ct: written.append(
        (key, name, exe, backend, ct)
    )

    fake_compiler = types.ModuleType("jax._src.compiler")
    fake_compiler._cache_write = lambda *args, **kwargs: orig_calls.append((args, kwargs))

    fake_config = types.ModuleType("jax._src.config")
    fake_config.persistent_cache_min_compile_time_secs = types.SimpleNamespace(value=0.0)

    fake_jax = types.ModuleType("jax")
    fake_src = types.ModuleType("jax._src")
    fake_src.compiler = fake_compiler
    fake_src.compilation_cache = fake_cc
    fake_src.config = fake_config
    fake_jax._src = fake_src

    state = cache._CacheState()
    state.node_local = True
    state.proc_idx = 4
    state.is_cache_writer = True
    with patch.object(cache, "_STATE", state), patch.dict(
        sys.modules,
        {
            "jax": fake_jax,
            "jax._src": fake_src,
            "jax._src.compiler": fake_compiler,
            "jax._src.compilation_cache": fake_cc,
            "jax._src.config": fake_config,
        },
    ):
        cache._install_node_local_cache_writer_patch()
        # Elected local rank 0 (global rank 4): writes directly via compilation_cache.
        fake_compiler._cache_write("k1", 1.5, "mod_a", "backend", "exe_a")
        assert len(written) == 1
        assert written[0] == ("k1", "mod_a", "exe_a", "backend", 1)
        assert len(orig_calls) == 0

        # Non-writer rank 5: delegates to JAX's original _cache_write (no extra write).
        state.proc_idx = 5
        state.is_cache_writer = False
        fake_compiler._cache_write("k2", 1.5, "mod_b", "backend", "exe_b")
        assert len(written) == 1
        assert len(orig_calls) == 1

        # Rank 0: delegates to JAX's native _cache_write (no duplicate write).
        state.proc_idx = 0
        state.is_cache_writer = True
        fake_compiler._cache_write("k3", 1.5, "mod_c", "backend", "exe_c")
        assert len(written) == 1
        assert len(orig_calls) == 2


def test_warm_cache_hit_skips_mlir_dump_and_publishes_async_agreement():
    from common import jax_compile_cache as cache

    client = _FakeKvClient()
    state = cache._CacheState()
    state.n_proc = 2
    state.proc_idx = 0
    state.enabled = True
    state.compile_agreement_enabled = True
    state._compile_client = client
    state._compile_run_id = "testrun"
    state.compile_agreement_timeout_s = 5.0

    fake_cc = types.ModuleType("jax._src.compilation_cache")
    fake_cc.get_executable_and_time = lambda cache_key, *args, **kwargs: (
        ("cached_exe", 0.01) if cache_key == "key_warm" else (None, None)
    )

    fake_compiler = types.ModuleType("jax._src.compiler")
    fake_compiler.backend_compile_and_load = lambda backend, module, *a, **kw: "compiled_exe"

    def _compile_or_get_cached(backend, module, *args, **kwargs):
        key = "key_warm" if module == "warm_mod" else "key_cold"
        exe, _ = fake_cc.get_executable_and_time(key)
        if exe is not None:
            return exe
        return fake_compiler.backend_compile_and_load(backend, module)

    fake_compiler.compile_or_get_cached = _compile_or_get_cached

    fake_jax = types.ModuleType("jax")
    fake_src = types.ModuleType("jax._src")
    fake_src.compiler = fake_compiler
    fake_src.compilation_cache = fake_cc
    fake_jax._src = fake_src

    with patch.object(cache, "_STATE", state), \
         patch.dict(
             sys.modules,
             {
                 "jax": fake_jax,
                 "jax._src": fake_src,
                 "jax._src.compiler": fake_compiler,
                 "jax._src.compilation_cache": fake_cc,
             },
         ), \
         patch.object(
             cache, "_compile_module_identity",
             side_effect=AssertionError("MLIR dump must NOT run on warm hit"),
         ), \
         patch.object(cache, "_cpu_compile_heap") as heap_hook:
        cache._install_compile_counter()
        cache._install_observation_patch()

        out = fake_compiler.compile_or_get_cached(types.SimpleNamespace(platform="cuda"), "warm_mod")
        assert out == "cached_exe"
        assert state.hits == 1
        assert state.compiles == 0
        heap_hook.assert_not_called()

        # Async publisher thread still emits rank 0's KV record using fast ck:<cache_key>
        # so a peer that misses never deadlocks waiting on rank 0.
        prefix = cache._compile_event_prefix(0)
        rec_bytes = client.blocking_key_value_get_bytes(f"{prefix}/rank/0", 5_000)
        rec = json.loads(rec_bytes.decode("utf-8"))
        assert rec["key"] == "ck:key_warm"
        assert rec["rank"] == 0
        if state._publish_queue is not None:
            state._publish_queue.put(None)
            state._publish_thread.join(timeout=2.0)


def test_compile_receipt_detects_cross_rank_hit_divergence():
    from common import jax_compile_cache as cache

    def _run_receipt(counts_per_rank):
        client = _FakeKvClient()
        n_proc = len(counts_per_rank)
        emitted: list[str] = []
        states = []
        for r, (c, h) in enumerate(counts_per_rank):
            st = cache._CacheState()
            st.n_proc = n_proc
            st.proc_idx = r
            st.enabled = True
            st.node_local = True
            st.is_cache_writer = (r == 0)
            st._compile_client = client
            st.compiles = c
            st.hits = h
            states.append(st)

        # Run ranks concurrently because rank 0 waits for peers' KV records.
        # Use a per-rank call directly on _check_cross_rank_hit_divergence with patched _STATE
        # sequentially for non-0 ranks (non-blocking publish) then rank 0 (collects).
        for r in range(1, n_proc):
            with patch.object(cache, "_STATE", states[r]):
                cache._check_cross_rank_hit_divergence(
                    "stage_x", states[r].compiles, states[r].hits, emit=emitted.append
                )
        with patch.object(cache, "_STATE", states[0]):
            ev = cache._check_cross_rank_hit_divergence(
                "stage_x", states[0].compiles, states[0].hits, emit=emitted.append
            )
            stats = cache.compile_cache_stats()
        return ev, emitted, stats

    # Divergent ranks (rank 0 hit, peers cold-compiled): warns & records event.
    ev, emitted, stats = _run_receipt([(0, 12), (12, 0), (12, 0), (12, 0)])
    assert ev is not None
    assert ev["hits_min"] == 0 and ev["hits_max"] == 12
    assert ev["compiles_min"] == 0 and ev["compiles_max"] == 12
    assert any("WARNING cross-rank cache hit divergence" in m for m in emitted)
    assert len(stats["hit_divergence_events"]) == 1

    # Uniform ranks: quiet, no divergence event.
    ev_ok, emitted_ok, stats_ok = _run_receipt([(0, 12)] * 4)
    assert ev_ok is None
    assert emitted_ok == []
    assert stats_ok["hit_divergence_events"] == []


def test_gpu_compile_heap_malloc_trim_hysteresis():
    from common import jax_compile_cache as cache

    GPU = types.SimpleNamespace(platform="cuda")
    state = cache._CacheState()
    runtime = types.SimpleNamespace(_MALLOC_TUNE=dict(applied=True, trim_mb=128))
    info = Mock(return_value=types.SimpleNamespace(fordblks=256 * MiB))
    trim = Mock(return_value=1)

    with patch.object(cache, "_STATE", state), \
         patch.dict(sys.modules, runtime=runtime), \
         patch.object(
             cache, "_cpu_compile_rss",
             side_effect=[500 * MiB, 800 * MiB, 520 * MiB, 520 * MiB, 560 * MiB],
         ), \
         patch.object(cache, "_cpu_malloc_functions", return_value=(info, trim)):
        # Cold GPU compile grows RSS by +300 MiB (>= 128 MiB) with 256 MiB free heap -> trims!
        cache._cpu_compile_heap(GPU)
        cache._cpu_compile_heap(GPU, after=True)
        assert trim.call_count == 1
        assert state.cpu_heap_trims == 1
        assert state.cpu_heap_trim_bytes == 280 * MiB

        # Small subsequent GPU compile (+40 MiB < 128 MiB) -> hysteresis skips mallinfo2 & trim!
        cache._cpu_compile_heap(GPU)
        cache._cpu_compile_heap(GPU, after=True)
        assert info.call_count == 1
        assert trim.call_count == 1

    # Low free heap (live memory, not fragmented) -> does not trim.
    state2 = cache._CacheState()
    trim2 = Mock(return_value=1)
    info2 = Mock(return_value=types.SimpleNamespace(fordblks=32 * MiB))
    with patch.object(cache, "_STATE", state2), \
         patch.dict(sys.modules, runtime=runtime), \
         patch.object(cache, "_cpu_compile_rss", side_effect=[100 * MiB, 400 * MiB]), \
         patch.object(cache, "_cpu_malloc_functions", return_value=(info2, trim2)):
        cache._cpu_compile_heap(GPU)
        cache._cpu_compile_heap(GPU, after=True)
    trim2.assert_not_called()

    # Allocator opt-out (`applied=False` or `trim_mb=-1`) -> never reads RSS.
    for policy in (dict(applied=False), dict(applied=True, trim_mb=-1)):
        runtime._MALLOC_TUNE = policy
        with patch.dict(sys.modules, runtime=runtime), \
             patch.object(cache, "_cpu_compile_rss", side_effect=AssertionError("unexpected RSS")):
            cache._cpu_compile_heap(GPU)
            cache._cpu_compile_heap(GPU, after=True)


# ---------------------------------------------------------------------------
# 2. Startup ordering & kconv readiness stamp
# ---------------------------------------------------------------------------

def test_runtime_enforce_required_ffi_runs_after_compile_cache():
    src = (REPO_ROOT / "src" / "runtime" / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    init_fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "initialize_communicator_stack"
    )
    cache_lines = []
    enforce_lines = []
    for node in ast.walk(init_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "ensure_jax_compile_cache":
                cache_lines.append(node.lineno)
            elif node.func.id == "_enforce_required_ffi":
                enforce_lines.append(node.lineno)
    assert cache_lines and enforce_lines
    assert min(cache_lines) < min(enforce_lines), (
        f"ensure_jax_compile_cache (L{cache_lines}) must run BEFORE "
        f"_enforce_required_ffi (L{enforce_lines})"
    )


def test_kconv_ready_stamp_skips_probe_and_invalidates_on_key_change(tmp_path):
    from ffi import fft as fft_mod

    cubin_dir = str(tmp_path / "cubin_cache")
    os.makedirs(cubin_dir, exist_ok=True)
    fake_mesh = types.SimpleNamespace(
        devices=np.array([types.SimpleNamespace(process_index=0, device_kind="NVIDIA A100")])
    )
    base_payload = {
        "schema": 1,
        "sm_arch": "8.0",
        "mathdx_version": "0.2.1|abc123",
        "nvrtc_version": "nvidia-cuda-nvrtc=12.4|runtime=12.4",
        "liblorrax_ffi_sha256": "a" * 64,
    }
    payload_box = [dict(base_payload)]

    class _FakeFuture:
        def block_until_ready(self):
            return self

    probe_mock = Mock(return_value=_FakeFuture())
    with patch.object(fft_mod, "mathdx_root", return_value="/fake/mathdx"), \
         patch.object(fft_mod, "cubin_cache_dir", return_value=cubin_dir), \
         patch.object(fft_mod, "_kconv_ready_stamp_payload", side_effect=lambda _d: payload_box[0]), \
         patch.object(fft_mod, "_probe_kconv_jit", probe_mock), \
         patch.object(jax, "default_device", lambda _d: contextlib.nullcontext()):
        # Cold run: probe executes once and writes stamp.
        fft_mod._probe_kconv_compile(fake_mesh)
        assert probe_mock.call_count == 1
        assert fft_mod._has_valid_kconv_ready_stamp(cubin_dir, base_payload)

        # Warm run with identical key: probe skipped completely.
        fft_mod._probe_kconv_compile(fake_mesh)
        assert probe_mock.call_count == 1

        # Mutate EACH of the 4 identity fields -> must invalidate stamp and re-probe.
        for field, new_val in (
            ("sm_arch", "9.0"),
            ("mathdx_version", "0.3.0|def456"),
            ("nvrtc_version", "nvidia-cuda-nvrtc=12.9|runtime=12.9"),
            ("liblorrax_ffi_sha256", "b" * 64),
        ):
            mutated = dict(base_payload)
            mutated[field] = new_val
            payload_box[0] = mutated
            before = probe_mock.call_count
            fft_mod._probe_kconv_compile(fake_mesh)
            assert probe_mock.call_count == before + 1, f"field {field!r} did not invalidate stamp"

        # Incomplete identity (payload is None) -> fail-safe, always runs probe.
        payload_box[0] = None
        before = probe_mock.call_count
        fft_mod._probe_kconv_compile(fake_mesh)
        assert probe_mock.call_count == before + 1


# ---------------------------------------------------------------------------
# 3. Eigh budget_bytes forwarding in qsgw_density, epsmat_export, downfold
# ---------------------------------------------------------------------------

def test_eigh_budget_bytes_forwarding():
    from gw import qsgw_density, epsmat_export, downfold
    from common import gpu_utils
    import distrib_la

    mesh = _square_mesh_2x2()
    fake_room = 123_456_789
    recorded: list[tuple[str, dict]] = []

    class _FakePlan:
        batch_in_sharding = None

        def batched(self, H):
            n = H.shape[-1]
            nk = H.shape[0]
            return jnp.zeros((nk, n), jnp.float64), jnp.broadcast_to(jnp.eye(n, dtype=H.dtype), H.shape)

    def _capture_plan(op, mesh_arg, **kwargs):
        recorded.append((op, dict(kwargs)))
        return _FakePlan()

    with patch.object(gpu_utils, "shared_device_room", return_value=fake_room) as room_mock, \
         patch.object(distrib_la, "plan", side_effect=_capture_plan):
        # 1) qsgw_density.distributed_eigh_bands
        H = jax.device_put(
            jnp.broadcast_to(jnp.eye(4, dtype=jnp.complex128), (2, 4, 4)),
            NamedSharding(mesh, P(None, "x", "y")),
        )
        qsgw_density.distributed_eigh_bands(H, mesh=mesh)
        assert recorded[-1][0] == "eigh"
        assert recorded[-1][1]["budget_bytes"] == fake_room

        # 2) epsmat_export.eigh_plan
        epsmat_export.eigh_plan(mesh, 16)
        assert recorded[-1][0] == "eigh"
        assert recorded[-1][1]["budget_bytes"] == fake_room

        # 3) downfold.pool_gram_spectrum
        S = jax.device_put(jnp.eye(4, dtype=jnp.complex128), NamedSharding(mesh, P("x", "y")))
        downfold.pool_gram_spectrum(S, mesh, mu_logical=4)
        assert recorded[-1][0] == "eigh"
        assert recorded[-1][1]["budget_bytes"] == fake_room

        assert room_mock.call_count == 3


# ---------------------------------------------------------------------------
# 4. Math & sharded kernel parity
# ---------------------------------------------------------------------------

def test_symmetrise_density_scan_parity():
    from gw import qsgw_density

    # Verify lax.scan is used (no materialized (n_sym, N_r) fancy index).
    src = (REPO_ROOT / "src" / "gw" / "qsgw_density.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "symmetrise_density"
    )
    fn_src = ast.get_source_segment(src, fn)
    assert "lax.scan" in fn_src

    rng = np.random.default_rng(20261204)
    shape = (6, 8, 5)
    n_r = int(np.prod(shape))
    rho = rng.normal(size=shape).astype(np.float64)

    for n_sym in (1, 8, 24, 48):
        sym_perm = np.stack([rng.permutation(n_r) for _ in range(n_sym)], axis=0).astype(np.int32)
        ref = np.mean(rho.ravel()[sym_perm], axis=0).reshape(shape)
        got = np.asarray(qsgw_density.symmetrise_density(jnp.asarray(rho), jnp.asarray(sym_perm)))
        err = float(np.max(np.abs(got - ref)))
        rel = err / float(np.max(np.abs(ref)))
        assert rel <= 1e-14, f"n_sym={n_sym}: rel={rel:.3e} > 1e-14"


def test_epsmat_block_finish_sharded_diag_parity_4dev():
    from gw import epsmat_export

    mesh = _square_mesh_2x2()
    rng = np.random.default_rng(77)
    n_pad, n_valid = 8, 6
    t1 = (rng.normal(size=(1, n_pad, n_pad)) + 1j * rng.normal(size=(1, n_pad, n_pad))).astype(np.complex128)
    v = rng.uniform(0.1, 3.0, size=(n_pad,)).astype(np.float64)
    head = np.complex128(0.42 - 0.17j)
    w0b = (rng.normal(size=(n_pad,)) + 1j * rng.normal(size=(n_pad,))).astype(np.complex128)
    wa0 = (rng.normal(size=(n_pad,)) + 1j * rng.normal(size=(n_pad,))).astype(np.complex128)

    t1_d = _put(mesh, t1, P(None, "x", "y"))
    v_d = _put(mesh, v, P())
    nv_d = _put(mesh, np.int32(n_valid), P())
    h_d = _put(mesh, head, P())
    w0b_d = _put(mesh, w0b, P())
    wa0_d = _put(mesh, wa0, P())

    a_idx = np.arange(n_pad)[:, None]
    b_idx = np.arange(n_pad)[None, :]
    for is_q0 in (False, True):
        ref_t = t1[0] * v[None, :] + ((a_idx == b_idx) & (a_idx < n_valid)).astype(np.complex128)
        if is_q0:
            ref_t = np.where((a_idx == 0) | (b_idx == 0), 0.0, ref_t)
            ref_t = np.where((a_idx == 0) & (b_idx > 0) & (b_idx < n_valid), w0b[None, :], ref_t)
            ref_t = np.where((b_idx == 0) & (a_idx > 0) & (a_idx < n_valid), wa0[:, None], ref_t)
            ref_t[0, 0] = head
        ref_blk = np.stack([ref_t.real, ref_t.imag], axis=-1)[None, None, None]
        ref_diag = np.diagonal(ref_t)

        blk, diag = epsmat_export._block_finish(mesh, n_pad, is_q0)(t1_d, v_d, nv_d, h_d, w0b_d, wa0_d)
        got_blk = _gather(blk)
        got_diag = _gather(diag)
        assert np.max(np.abs(got_blk - ref_blk)) <= 1e-14
        assert np.max(np.abs(got_diag - ref_diag)) <= 1e-14


def test_downfold_diag_max_of_sharded_parity_4dev():
    from gw import downfold

    rng = np.random.default_rng(91)
    for mesh, n in ((_square_mesh_2x2(), 8), (_rect_mesh_1x4(), 8)):
        mat = (rng.normal(size=(n, n)) - 5.0 + 1j * rng.normal(size=(n, n))).astype(np.complex128)
        ref = float(np.max(np.real(np.diagonal(mat))))
        mat_d = _put(mesh, mat, P("x", "y"))
        got = float(_gather(downfold._diag_max_of(mesh)(mat_d)))
        assert abs(got - ref) <= 1e-14


def test_v_q_g_flat_minibz_cache_parity_and_head_cols_vectorized():
    from gw import v_q_g_flat
    from vcoul import build_v_head_miniBZ_fn_3d

    # Non-cubic triclinic reciprocal lattice to catch any row/col transpose bugs.
    bvec = np.array(
        [[1.10, 0.15, -0.05],
         [0.05, 0.95, 0.20],
         [-0.10, 0.08, 1.25]],
        dtype=np.float64,
    )
    kgrid = (4, 4, 4)
    vol = 180.5

    # Small nmc draw check via monkeypatched default only for speed, OR exact default draw:
    # Default nmc=2**18 evaluates in ~0.4 s on CPU and tests exact production bits!
    v_q_g_flat._MINIBZ_DQ_HALF_CACHE.clear()
    v_q_g_flat._V_HEAD_FN_CACHE.clear()

    K_base = np.array(
        [[0.25, -0.10, 0.30],
         [0.00, 0.50, -0.25],
         [-0.35, 0.20, 0.15]],
        dtype=np.float64,
    )
    # Include negated rows (centrosymmetry check) and duplicate row (row memo check).
    K_test = np.vstack([K_base, -K_base, K_base[:1]])

    ref_fn = build_v_head_miniBZ_fn_3d(kgrid, bvec, vol)
    ref_vals = ref_fn(K_test)

    cached_fn = v_q_g_flat._cached_v_head_miniBZ_fn_3d(kgrid, bvec, vol, sys_dim=3)
    got_vals = cached_fn(K_test)

    rel_err = float(np.max(np.abs(got_vals - ref_vals) / np.abs(ref_vals)))
    assert rel_err <= 1e-13, f"miniBZ head parity drift: {rel_err:.3e}"
    # Exact 0-ULP centrosymmetry: f(K) == f(-K).
    assert np.array_equal(got_vals[:3], got_vals[3:6])
    # Exact duplicate row reuse.
    assert got_vals[6] == got_vals[0]

    # Second call with same (kgrid, bvec, vol, sys_dim) returns cached callable without
    # re-invoking build_miniBZ_dq_cart.
    with patch("vcoul.build_miniBZ_dq_cart", side_effect=AssertionError("should hit cache")):
        cached_fn2 = v_q_g_flat._cached_v_head_miniBZ_fn_3d(kgrid, bvec, vol, sys_dim=3)
        assert cached_fn2 is cached_fn
        # Different volume still reuses cached dq_half without calling build_miniBZ_dq_cart!
        cached_fn_vol2 = v_q_g_flat._cached_v_head_miniBZ_fn_3d(kgrid, bvec, vol * 2.0, sys_dim=3)
        np.testing.assert_allclose(cached_fn_vol2(K_base), got_vals[:3] * 0.5, rtol=1e-14)

    # Vectorized _head_cols_prepare parity on 2x2 mesh.
    mesh = _square_mesh_2x2()
    rng = np.random.default_rng(123)
    nq, mu_pad, k = 3, 8, 4
    gathered = (rng.normal(size=(nq, mu_pad, k)) + 1j * rng.normal(size=(nq, mu_pad, k))).astype(np.complex128)
    mask = (rng.normal(size=(nq, k)) + 1j * rng.normal(size=(nq, k))).astype(np.complex128)
    g_d = _put(mesh, gathered, P(None, ("x", "y"), None))
    m_d = _put(mesh, mask, P(None, None))
    got_prep = _gather(v_q_g_flat._head_cols_prepare(mesh)(g_d, m_d))
    ref_prep = np.transpose(gathered, (0, 2, 1)) * mask[:, :, None]
    assert np.max(np.abs(got_prep - ref_prep)) <= 1e-14


def test_v_q_g_flat_deduplicates_resolve_ibz_q_list():
    src = (REPO_ROOT / "src" / "gw" / "v_q_g_flat.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "compute_all_V_q_g_flat"
    )
    fn_src = ast.get_source_segment(src, fn)
    assert "ibz_resolution=" in fn_src
    assert "qgrid_policy=" in fn_src


# ---------------------------------------------------------------------------
# 5. I/O fences & sync guards (gw_init, mpa/sigma, C++ FFI contracts)
# ---------------------------------------------------------------------------

def test_gw_init_flush_skips_os_sync_and_in_memory_zeta(tmp_path):
    from gw import gw_init

    cfg_scalar = types.SimpleNamespace(bispinor=False)
    cfg_bispinor = types.SimpleNamespace(bispinor=True)
    in_mem_zeta = types.SimpleNamespace(contract_v=lambda *a, **kw: None)
    in_mem_bispinor = types.SimpleNamespace(tt=object(), cc=object())

    disk_zeta = tmp_path / "zeta_q.h5"
    disk_zeta.write_bytes(b"placeholder")
    disk_mu1 = tmp_path / "zeta_q_mu1.h5"
    disk_mu1.write_bytes(b"placeholder")

    sync_guard = Mock(side_effect=AssertionError("os.sync() must never be called"))
    fsync_mock = Mock()
    barrier_mock = Mock()

    with patch.object(os, "sync", sync_guard), \
         patch.object(os, "fsync", fsync_mock), \
         patch.object(gw_init, "barrier", barrier_mock):
        # In-memory ZetaG -> complete no-op (no os.sync, no os.fsync, no barrier).
        gw_init._flush_zeta_files_if_disk(in_mem_zeta, cfg_scalar)
        assert fsync_mock.call_count == 0
        assert barrier_mock.call_count == 0

        # In-memory BispinorFitV -> complete no-op.
        gw_init._flush_zeta_files_if_disk(in_mem_bispinor, cfg_bispinor)
        assert fsync_mock.call_count == 0
        assert barrier_mock.call_count == 0

        # Disk-backed scalar zeta -> targeted fsync on rank 0 + barrier, never os.sync().
        is_r0 = jax.process_index() == 0
        gw_init._flush_zeta_files_if_disk(str(disk_zeta), cfg_scalar)
        assert fsync_mock.call_count == (1 if is_r0 else 0)
        assert barrier_mock.call_count == 1

        # Disk-backed bispinor zeta -> targeted fsync on rank 0 (zeta_q.h5 + zeta_q_mu1.h5).
        gw_init._flush_zeta_files_if_disk(str(disk_zeta), cfg_bispinor)
        assert fsync_mock.call_count == (3 if is_r0 else 0)
        assert barrier_mock.call_count == 2

    sync_guard.assert_not_called()
    # Confirm no remaining os.sync() call anywhere in src/gw/gw_init.py.
    gw_init_src = (REPO_ROOT / "src" / "gw" / "gw_init.py").read_text(encoding="utf-8")
    assert "os.sync(" not in gw_init_src


def test_sigma_tau_fences_respect_stage_sync():
    from common import timing

    src = (REPO_ROOT / "src" / "gw" / "mpa" / "sigma.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    tau_fences = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_name = (
            node.func.id if isinstance(node.func, ast.Name)
            else node.func.attr if isinstance(node.func, ast.Attribute)
            else ""
        )
        if fn_name not in ("_band_fence", "fence"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        label = str(node.args[0].value)
        if not label.startswith("tau."):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        assert "sync_ranks" in kw, f"missing sync_ranks kwarg on {label}"
        sync_expr = ast.get_source_segment(src, kw["sync_ranks"])
        assert sync_expr == "timing.stage_sync()", (
            f"fence {label!r} uses sync_ranks={sync_expr!r}; want timing.stage_sync()"
        )
        tau_fences.append(label)

    expected = {
        "tau.synthesis_plan",
        "tau.factor_read",
        "tau.setup",
        "tau.window_arguments",
        "tau.initial_compile_and_probe",
        "tau.window_setup",
        "tau.finalize",
        "tau.synthesis_setup",
    }
    assert expected.issubset(set(tau_fences))
    # Default stage_sync() is False when LORRAX_STAGE_SYNC is unset.
    saved = timing._STAGE_SYNC
    try:
        timing._STAGE_SYNC = None
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LORRAX_STAGE_SYNC", None)
            assert timing.stage_sync() is False
        timing._STAGE_SYNC = None
        with patch.dict(os.environ, {"LORRAX_STAGE_SYNC": "1"}):
            assert timing.stage_sync() is True
    finally:
        timing._STAGE_SYNC = saved


def test_cpp_persistent_workspace_and_nonblocking_phdf5_contracts():
    ctx_h = (REPO_ROOT / "src" / "ffi" / "cpp" / "cusolvermp" / "ctx.h").read_text(encoding="utf-8")
    ctx_cc = (REPO_ROOT / "src" / "ffi" / "cpp" / "cusolvermp" / "context.cc").read_text(encoding="utf-8")
    assert "kMaxPersistentDeviceWorkspaceBytes" in ctx_h
    assert "try_ensure_device_workspace" in ctx_h
    assert "try_ensure_device_workspace" in ctx_cc

    for solver_tu in (
        "eigh_ffi.cc",
        "batched_solve_lu_ffi.cc",
        "batched_potrf_ffi.cc",
        "batched_potrs_ffi.cc",
    ):
        text = (REPO_ROOT / "src" / "ffi" / "cpp" / "cusolvermp" / solver_tu).read_text(encoding="utf-8")
        assert "try_ensure_device_workspace(" in text, f"{solver_tu} missing persistent workspace reuse"
        assert "scratch.Allocate(" in text, f"{solver_tu} missing ScratchAllocator fallback"

    read_ffi = (REPO_ROOT / "src" / "ffi" / "cpp" / "phdf5" / "read_ffi.cc").read_text(encoding="utf-8")
    fn_start = read_ffi.index("static void async_read_kchunk_union_worker")
    fn_end = read_ffi.index("static ffi::Future ReadKchunkUnionDispatch", fn_start)
    worker_body = read_ffi[fn_start:fn_end]
    idx_wait = worker_body.index("stream_wait_event(xla_stream, ctx->h2d_event, 0)")
    idx_avail = worker_body.rindex("promise.SetAvailable()")
    assert idx_wait < idx_avail, "xla_stream must wait on ctx->h2d_event before promise.SetAvailable()"
    # Must NOT synchronously block before SetAvailable(); PinnedBufSettler drains afterwards.
    idx_h2d = worker_body.rindex("memcpy_async(")
    between_h2d_and_avail = worker_body[idx_h2d:idx_avail]
    assert "event_synchronize" not in between_h2d_and_avail
    assert "PinnedBufSettler" in worker_body
