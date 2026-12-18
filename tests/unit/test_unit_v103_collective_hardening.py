"""v1.0.3 systemic multi-rank collective, abort-propagation, mesh-spinup & AST guard tests.

Covers all five hardening pillars:
1. ``common.collectives._host_gather``: call-site tagging (``basename:lineno``),
   cross-rank ``site_hash`` verification (``GATE host-gather-site-mismatch``)
   even on equal ``(int64, 8 B)`` payloads, and ``file:line`` heartbeat labels.
2. ``ffi.common.broadcast`` + ``runtime`` + ``common.collectives.barrier``:
   cross-rank KV abort sentinel (``lorrax/abort/v1``), 15 s abort polling with
   60 s stderr heartbeat cadence, non-root missing-rank heartbeats (including
   stalled rank 0), and best-effort abort publishing in ``_failfast``,
   ``ordered_exit._at_shutdown``, and ``barrier()``.
3. ``common.collectives.prepare_mesh``: eager lockstep pre-population of
   hardware-agreement caches (``_processes_on_this_node``, ``lxkit.memory``
   budget, ``agreed_card_bytes``, ``agreed_host_ram_bytes``) so mid-algorithm
   hardware queries fire zero surprise collectives.
4. ``runtime.launch_env`` & ``runtime`` spin-up: ``NCCL_ASYNC_ERROR_HANDLING=1``
   default on GPU, ``SLURM_KILL_BAD_EXIT`` multi-rank advisory, idempotent
   ``nccl_warmup``, and safe coordinator-address parsing.
5. ``tools/lint/test_collective_determinism_lint.py`` Rule D: permanent AST
   guard catching rank-gated collective calls across the repo.
"""
from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path
import socket
import sys
import threading
import types

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import numpy as np
import pytest
from jax.sharding import Mesh

jax.config.update("jax_enable_x64", True)

_REPO = Path(__file__).resolve().parents[2]


class _InMemoryKVClient:
    """In-memory mock of JAX's DistributedRuntimeClient with try_get + dir_get + increment."""

    def __init__(self, *, fail_gets: int = 0) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, bytes] = {}
        self._counters: dict[str, int] = {}
        self._fail_gets = int(fail_gets)
        self.blocking_get_calls: list[tuple[str, int]] = []
        self.try_get_calls: list[str] = []
        self.set_calls: list[tuple[str, bytes]] = []
        self.barrier_calls: list[tuple[str, int]] = []

    def key_value_set_bytes(self, key: str, value: bytes) -> None:
        with self._lock:
            if key in self._store:
                raise RuntimeError(f"ALREADY_EXISTS: key {key} already exists.")
            self._store[key] = bytes(value)
            self.set_calls.append((key, bytes(value)))

    def key_value_try_get_bytes(self, key: str) -> bytes:
        with self._lock:
            self.try_get_calls.append(key)
            if key not in self._store:
                raise RuntimeError(f"NOT_FOUND: Config key {key} not found.")
            return self._store[key]

    def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
        with self._lock:
            self.blocking_get_calls.append((key, int(timeout_ms)))
            if self._fail_gets > 0:
                self._fail_gets -= 1
                raise TimeoutError(f"DEADLINE_EXCEEDED: waiting for {key}")
            if key not in self._store:
                raise TimeoutError(f"DEADLINE_EXCEEDED: missing {key}")
            return self._store[key]

    def key_value_increment(self, key: str, amount: int) -> int:
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + int(amount)
            return self._counters[key]

    def key_value_dir_get_bytes(self, prefix: str) -> list[tuple[str, bytes]]:
        p = prefix.rstrip("/") + "/"
        with self._lock:
            return [(k, v) for k, v in self._store.items() if k.startswith(p)]

    def key_value_delete(self, prefix: str) -> None:
        p = prefix.rstrip("/")
        with self._lock:
            for k in [k for k in self._store if k == p or k.startswith(p + "/")]:
                del self._store[k]

    def wait_at_barrier(self, barrier_id: str, timeout_ms: int) -> None:
        self.barrier_calls.append((barrier_id, int(timeout_ms)))


# ===========================================================================
# Pillar 1: Call-site tagging & cross-rank site agreement on _host_gather
# ===========================================================================


def test_p1_host_gather_site_mismatch_same_dtype_and_nbytes(monkeypatch):
    """Equal (int64, 8 B) payloads from different file:lineno sites fail loudly with GATE host-gather-site-mismatch."""
    from common import collectives as coll
    import ffi.common.broadcast as bcast

    monkeypatch.setattr(coll, "process_count", lambda: 2)

    arr_chunk = np.asarray(128, dtype=np.int64)
    arr_card = np.asarray(40_000_000_000, dtype=np.int64)
    assert arr_chunk.dtype == arr_card.dtype and arr_chunk.nbytes == arr_card.nbytes == 8

    # Rank 1 arrived from refine_face.py:249 while Rank 0 arrived from screening.py:1120
    # (intentionally different filename lengths too — fixed header prevents generic size error!).
    rec_r1 = coll._pack_host_gather_record(arr_card, site="refine_face.py:249")

    seen_what_detail: list[str] = []

    def _fake_reduce(buf, *, key, reduce, max_bytes=4096, timeout_ms=0, what_detail="", allow_variable_sizes=False):
        del key, max_bytes, timeout_ms
        assert allow_variable_sizes is True
        seen_what_detail.append(what_detail)
        return reduce([buf.copy(), rec_r1])

    monkeypatch.setattr(bcast, "reduce_bytes_to_all", _fake_reduce)
    with pytest.raises(RuntimeError) as exc_info:
        coll._host_gather(arr_chunk, tiled=False, site="screening.py:1120")

    msg = str(exc_info.value)
    assert "GATE host-gather-site-mismatch" in msg
    assert "screening.py:1120" in msg
    assert "refine_face.py:249" in msg
    assert "rank(s) [0]" in msg and "rank(s) [1]" in msg
    assert seen_what_detail == ["screening.py:1120"]

    # Also verify cross-site mismatch with DIFFERENT payload sizes still reports site mismatch!
    arr_r1_big = np.asarray([1.0, 2.0], dtype=np.float64)
    rec_r1_big = coll._pack_host_gather_record(arr_r1_big, site="refine_probes.py:123")
    monkeypatch.setattr(
        bcast,
        "reduce_bytes_to_all",
        lambda buf, *, key, reduce, **_kw: reduce([buf.copy(), rec_r1_big]),
    )
    with pytest.raises(RuntimeError) as exc_info2:
        coll._host_gather(arr_chunk, tiled=False, site="gw_init.py:88")
    msg2 = str(exc_info2.value)
    assert "GATE host-gather-site-mismatch" in msg2
    assert "gw_init.py:88" in msg2 and "refine_probes.py:123" in msg2


def test_p1_caller_site_tag_skips_wrappers_and_truncates_safely(monkeypatch):
    """_caller_site_tag walks past collectives.py/aot_memory.py and preserves basename:lineno."""
    from common import collectives as coll
    import ffi.common.broadcast as bcast
    from runtime import aot_memory

    seen_sites: list[str] = []

    def _capture_reduce(buf, *, key, reduce, max_bytes=4096, timeout_ms=0, what_detail="", allow_variable_sizes=False):
        del key, max_bytes, timeout_ms, allow_variable_sizes
        seen_sites.append(what_detail)
        _, _, _, unpacked_site = coll._unpack_host_gather_header(buf)
        assert unpacked_site == what_detail
        return reduce([buf.copy(), buf.copy()])

    monkeypatch.setattr(coll, "process_count", lambda: 2)
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(bcast, "reduce_bytes_to_all", _capture_reduce)

    got = aot_memory.agreed_chunk(64)
    assert got == 64
    assert len(seen_sites) == 1
    assert seen_sites[0].startswith("test_unit_v103_collective_hardening.py:")
    assert "/" not in seen_sites[0]

    # Very long site name (> 68 B): hashes full string and keeps trailing :lineno valid UTF-8.
    long_site = "very_long_prefix_" * 6 + "module.py:9876"
    rec = coll._pack_host_gather_record(np.asarray(1, dtype=np.int64), site=long_site)
    assert rec.nbytes == coll._HOST_GATHER_HEADER_BYTES + 8
    _, nb, shash, label = coll._unpack_host_gather_header(rec)
    assert nb == 8
    assert shash == coll._host_gather_site_hash(long_site)
    assert label.endswith("module.py:9876")


# ===========================================================================
# Pillar 2: KV abort sentinel, 15s polling / 60s heartbeats, non-root missing ranks
# ===========================================================================


def test_p2_wait_for_key_abort_sentinel_and_heartbeat_cadence(monkeypatch):
    """wait_for_key wakes immediately on lorrax/abort/v1, avoids fast-path RPCs, and logs strictly at 60 s."""
    from ffi.common import broadcast as bc

    # 1. Fast path: zero try_get abort probes, zero stderr lines.
    kv_fast = _InMemoryKVClient()
    kv_fast.key_value_set_bytes("lorrax/k/fast", b"ok")
    err_fast = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err_fast)
    assert bc.wait_for_key(kv_fast, "lorrax/k/fast", 0, what="fast op") == b"ok"
    assert kv_fast.try_get_calls == []
    assert err_fast.getvalue() == ""

    # 2. Healthy slow wait: 4 x 15 s chunks -> 3 silent abort probes, 1 stderr heartbeat at 60 s!
    kv_slow = _InMemoryKVClient(fail_gets=4)
    kv_slow.key_value_set_bytes("lorrax/k/slow", b"done")
    err_slow = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err_slow)
    monkeypatch.setattr(bc, "_HEARTBEAT_MS", 60_000)
    monkeypatch.setattr(bc, "_ABORT_POLL_MS", 15_000)
    monkeypatch.setattr(jax, "process_index", lambda: 2)
    out = bc.wait_for_key(
        kv_slow,
        "lorrax/k/slow",
        0,
        what="host reduction for lorrax/host-gather/v1/8 (refine_face.py:249)",
        pending=lambda: "missing rank(s) 0",
    )
    assert out == b"done"
    assert [ms for _, ms in kv_slow.blocking_get_calls] == [15_000] * 5
    assert kv_slow.try_get_calls == [bc.ABORT_SENTINEL_KEY] * 4
    hb_lines = [ln for ln in err_slow.getvalue().splitlines() if ln.strip()]
    assert len(hb_lines) == 1, hb_lines
    assert "refine_face.py:249" in hb_lines[0]
    assert "missing rank(s) 0" in hb_lines[0]

    # 3. Peer publishes abort sentinel -> wait_for_key aborts immediately on wake 1 with zero heartbeat spam!
    kv_abort = _InMemoryKVClient(fail_gets=10)
    assert bc.publish_abort_sentinel("ValueError: rank 3 exploded", client=kv_abort, rank=3) is True
    # Second publisher is a silent no-op (first crashing rank wins!).
    assert bc.publish_abort_sentinel("RuntimeError: secondary crash", client=kv_abort, rank=1) is False
    err_abort = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err_abort)
    with pytest.raises(RuntimeError) as exc_info:
        bc.wait_for_key(kv_abort, "lorrax/k/never", 0, what="host gather (demo.py:55)")
    msg = str(exc_info.value)
    assert "GATE peer_rank_aborted" in msg
    assert "rank=3" in msg and "ValueError: rank 3 exploded" in msg
    assert "demo.py:55" in msg
    assert len(kv_abort.blocking_get_calls) == 1
    assert err_abort.getvalue() == ""


def test_p2_non_root_reduce_bytes_to_all_reports_missing_rank0(monkeypatch):
    """Non-root ranks waiting in reduce_bytes_to_all report missing rank 0 (and stalled root) on heartbeat."""
    import jax._src.distributed as jax_dist
    from ffi.common import broadcast as bc

    # Case A: Rank 0 never published its record -> non-root prints `missing rank(s) 0` and caller site.
    kv = _InMemoryKVClient()
    kv.key_value_set_bytes("lorrax/test/r0_stall/rank/1", b"\x01")
    kv.key_value_set_bytes("lorrax/test/r0_stall/rank/2", b"\x02")
    kv.key_value_set_bytes("lorrax/test/r0_stall/rank/3", b"\x03")

    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    monkeypatch.setattr(jax_dist, "global_state", types.SimpleNamespace(client=kv))
    monkeypatch.setattr(bc, "_HEARTBEAT_MS", 5)
    monkeypatch.setattr(bc, "_ABORT_POLL_MS", 5)

    orig_wait = bc.wait_for_key
    calls = [0]

    def _wait_then_deliver(client, key, timeout_ms, *, what, pending=None):
        def _once_fail(k, ms):
            calls[0] += 1
            if calls[0] == 1:
                raise TimeoutError("DEADLINE_EXCEEDED")
            return b"\x00\x09"

        monkeypatch.setattr(client, "blocking_key_value_get_bytes", _once_fail)
        return orig_wait(client, key, timeout_ms, what=what, pending=pending)

    monkeypatch.setattr(bc, "wait_for_key", _wait_then_deliver)
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)

    # Clear rank/1 so publish_rank_record sets it cleanly.
    kv.key_value_delete("lorrax/test/r0_stall/rank/1")
    out = bc.reduce_bytes_to_all(
        np.asarray([1], dtype=np.uint8),
        key="lorrax/test/r0_stall",
        reduce=lambda recs: recs[0],
        what_detail="screening.py:777",
    )
    assert out.tolist() == [9]
    err_txt = err.getvalue()
    assert "screening.py:777" in err_txt
    assert "missing rank(s) 0" in err_txt

    # Case B: All ranks published, rank 0 stalled before result -> `_missing_ranks_text` names rank 0!
    assert "waiting on rank 0" in bc._missing_ranks_text([b"a", b"b", b"c", b"d"])


def test_p2_barrier_abort_check_and_publish(monkeypatch):
    """_coordination_barrier fails immediately if lorrax/abort/v1 is set; barrier() publishes on failure."""
    import jax._src.distributed as jax_dist
    from common import collectives as coll
    from ffi.common import broadcast as bc

    kv = _InMemoryKVClient()
    bc.publish_abort_sentinel("OOM on rank 2", client=kv, rank=2)

    monkeypatch.setattr(coll, "process_count", lambda: 4)
    monkeypatch.setattr(coll, "process_rank", lambda: 0)
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    monkeypatch.setattr(jax_dist, "global_state", types.SimpleNamespace(client=kv))

    # 1. Pre-existing abort sentinel prevents entering wait_at_barrier altogether.
    printed: list[str] = []
    with pytest.raises(RuntimeError, match=r"GATE peer_rank_aborted.*OOM on rank 2"):
        coll.barrier("pre_aborted_step", print_fn=printed.append)
    assert kv.barrier_calls == []

    # 2. Fresh barrier failure publishes lorrax/abort/v1 best-effort before re-raising.
    kv2 = _InMemoryKVClient()
    monkeypatch.setattr(jax_dist, "global_state", types.SimpleNamespace(client=kv2))
    monkeypatch.setattr(
        kv2,
        "wait_at_barrier",
        lambda _bid, _ms: (_ for _ in ()).throw(RuntimeError("DEADLINE_EXCEEDED in barrier")),
    )
    with pytest.raises(RuntimeError, match="DEADLINE_EXCEEDED in barrier"):
        coll.barrier("broken_step", print_fn=lambda *_a, **_k: None)
    assert bc.check_abort_sentinel(kv2) is not None
    assert "broken_step" in (bc.check_abort_sentinel(kv2) or "")


def test_p2_failfast_and_ordered_exit_publish_abort_sentinel(monkeypatch):
    """_failfast and ordered_exit._at_shutdown(rc != 0) publish lorrax/abort/v1 before os._exit."""
    import runtime
    from runtime import ordered_exit
    from ffi.common import broadcast as bc

    published: list[tuple[str, int | None]] = []

    def _spy_publish(reason: str, *, client=None, rank=None) -> bool:
        del client
        published.append((reason, rank))
        return True

    monkeypatch.setattr(bc, "publish_abort_sentinel", _spy_publish)

    # 1. _failfast excepthook
    exit_codes: list[int] = []
    monkeypatch.setattr(runtime, "_resolve_proc_count", lambda: 4)
    monkeypatch.setattr(runtime, "_resolve_proc_id", lambda: 2)
    monkeypatch.setattr(os, "_exit", lambda rc: exit_codes.append(int(rc)))
    saved_hook = sys.excepthook
    saved_flag = getattr(sys, "_lorrax_failfast_installed", False)
    try:
        sys._lorrax_failfast_installed = False
        runtime.install_failfast_excepthook()
        hook = sys.excepthook
        # Redirect stderr/stdout via failure_output_streams monkeypatch so test output stays clean.
        sink = io.StringIO()
        monkeypatch.setattr(
            "runtime.production_stream.failure_output_streams",
            lambda: (sink,),
        )
        try:
            raise ValueError("synthetic rank-2 failfast")
        except ValueError:
            hook(*sys.exc_info())
    finally:
        sys.excepthook = saved_hook
        sys._lorrax_failfast_installed = saved_flag

    assert exit_codes == [1]
    assert len(published) == 1
    assert "ValueError: synthetic rank-2 failfast" in published[0][0]
    assert published[0][1] == 2

    # 2. ordered_exit._at_shutdown with nonzero rc publishes abort sentinel; rc == 0 does NOT.
    published.clear()
    exit_codes.clear()
    saved_state = dict(ordered_exit._state)
    try:
        ordered_exit._state.update(
            ran=False,
            exit_exc=SystemExit("bad deck on rank 3"),
            finalize=lambda _rc: pytest.fail("finalize must not run on rc != 0"),
        )
        ordered_exit._at_shutdown()
        assert exit_codes == [1]
        assert len(published) == 1
        assert "nonzero exit rc=1" in published[0][0]
        assert "bad deck on rank 3" in published[0][0]

        # Clean exit rc == 0 -> calls finalize(0) and publishes ZERO abort sentinel.
        published.clear()
        exit_codes.clear()
        fin_calls: list[int] = []
        ordered_exit._state.update(
            ran=False,
            exit_exc=SystemExit(0),
            finalize=lambda rc: fin_calls.append(int(rc)),
        )
        ordered_exit._at_shutdown()
        assert fin_calls == [0]
        assert exit_codes == [0]
        assert published == []
    finally:
        ordered_exit._state.clear()
        ordered_exit._state.update(saved_state)


def test_p2_live_jax_kv_abort_sentinel_roundtrip():
    """Live single-process JAX DistributedRuntimeClient round-trips publish_abort_sentinel + check_abort_sentinel.

    Runs in an isolated child process so ``jax.distributed.initialize()`` executes
    before any prior pytest test initializes the JAX backend.
    """
    import subprocess

    script = """
import socket
import jax
from jax._src import distributed as jax_dist
from ffi.common import broadcast as bc

sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
sock.close()

jax.distributed.initialize(
    coordinator_address=f"127.0.0.1:{port}",
    num_processes=1,
    process_id=0,
)
try:
    client = jax_dist.global_state.client
    assert client is not None
    assert bc.check_abort_sentinel(client) is None
    assert bc.publish_abort_sentinel("live kv test boom", client=client, rank=0) is True
    got = bc.check_abort_sentinel(client)
    assert got is not None and "live kv test boom" in got and "rank=0" in got
    assert bc.publish_abort_sentinel("second boom", client=client, rank=0) is False
    assert "live kv test boom" in (bc.check_abort_sentinel(client) or "")
finally:
    jax.distributed.shutdown()
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# ===========================================================================
# Pillar 3: Eager mesh-spinup caching of hardware / memory limits
# ===========================================================================


def test_p3_prepare_mesh_eagerly_caches_hardware_limits_zero_later_collectives(monkeypatch):
    """prepare_mesh pre-populates node count, memory budget, card_bytes, host_ram_bytes so later queries do 0 collectives."""
    from common import collectives as coll
    from common import gpu_utils
    from lxkit import memory
    import runtime

    devs = jax.devices()[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    mesh = Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))

    saved_run = dict(memory._RUN)
    saved_hook = dict(memory._HOOK)
    saved_node_cache = dict(gpu_utils._NODE_PROCESS_COUNT_CACHE)
    saved_hw_cache = dict(coll._AGREED_HARDWARE_CACHE)
    try:
        memory.reset(run=True)
        gpu_utils._NODE_PROCESS_COUNT_CACHE.clear()
        coll._clear_hardware_agreement_cache()

        gather_calls: list[tuple[tuple[int, ...], str]] = []

        def _fake_all_gather(x, *, tiled: bool = False, site=None):
            del tiled, site
            arr = np.asarray(x)
            gather_calls.append((arr.shape, str(arr.dtype)))
            return np.stack([arr, arr], axis=0)

        monkeypatch.setattr(coll, "process_count", lambda: 2)
        monkeypatch.setattr(coll, "all_gather_processes", _fake_all_gather)
        monkeypatch.setattr(coll, "warm_mesh_cliques", lambda _m, print_fn=print: 0.0)
        monkeypatch.setattr(runtime, "nccl_warmup", lambda _m: None)

        out_mesh = coll.prepare_mesh(mesh)
        assert out_mesh is mesh
        # Eager spin-up performed the one-time hardware agreements in lockstep.
        n_spinup_gathers = len(gather_calls)
        assert n_spinup_gathers >= 1
        assert "budget" in memory.run()
        assert gpu_utils._NODE_PROCESS_COUNT_CACHE

        # Now forbid ALL further collectives: every subsequent hardware query & repeat prepare_mesh MUST hit cache!
        monkeypatch.setattr(
            coll,
            "all_gather_processes",
            lambda *_a, **_k: pytest.fail("unexpected mid-algorithm collective after prepare_mesh!"),
        )
        assert coll.agreed_card_bytes(mesh) > 0.0
        assert coll.agreed_card_bytes(mesh, limit=40e9) == 40e9
        assert coll.agreed_card_bytes(mesh, limit=None) > 0.0
        assert coll.agreed_host_ram_bytes(mesh) > 0.0
        assert gpu_utils._processes_on_this_node() >= 1
        assert gpu_utils.device_budget_bytes() > 0.0
        assert coll.prepare_mesh(mesh) is mesh
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        memory._HOOK.clear()
        memory._HOOK.update(saved_hook)
        gpu_utils._NODE_PROCESS_COUNT_CACHE.clear()
        gpu_utils._NODE_PROCESS_COUNT_CACHE.update(saved_node_cache)
        coll._AGREED_HARDWARE_CACHE.clear()
        coll._AGREED_HARDWARE_CACHE.update(saved_hw_cache)


# ===========================================================================
# Pillar 4: Launch env (NCCL_ASYNC_ERROR_HANDLING, SLURM_KILL_BAD_EXIT) & spin-up
# ===========================================================================


def test_p4_launch_env_nccl_async_and_slurm_kill_advisory(tmp_path, monkeypatch):
    """launch_env defaults NCCL_ASYNC_ERROR_HANDLING=1 on GPU and detects missing SLURM_KILL_BAD_EXIT."""
    import runtime
    from runtime import launch_env

    # 1. GPU (CUDA & ROCm) sets NCCL_ASYNC_ERROR_HANDLING=1; caller override wins; CPU skips.
    env_cuda = {"SLURM_LOCALID": "0", "CUDA_VISIBLE_DEVICES": "0,1,2,3", "SCRATCH": str(tmp_path)}
    res_cuda = launch_env.prepare_launch_environment(env=env_cuda, has_kfd=False, has_nvidiactl=True)
    assert env_cuda["NCCL_ASYNC_ERROR_HANDLING"] == "1"
    assert res_cuda["nccl_async_error_handling"] == "1"

    env_rocm = {"SLURM_LOCALID": "0", "ROCR_VISIBLE_DEVICES": "0,1,2,3"}
    res_rocm = launch_env.prepare_launch_environment(env=env_rocm, has_kfd=True, has_nvidiactl=False)
    assert env_rocm["NCCL_ASYNC_ERROR_HANDLING"] == "1"
    assert res_rocm["nccl_async_error_handling"] == "1"

    env_override = {"NCCL_ASYNC_ERROR_HANDLING": "0", "SCRATCH": str(tmp_path)}
    res_override = launch_env.prepare_launch_environment(env=env_override, has_kfd=False, has_nvidiactl=True)
    assert env_override["NCCL_ASYNC_ERROR_HANDLING"] == "0"
    assert res_override["nccl_async_action"] == "already 0"

    env_cpu = {"SCRATCH": str(tmp_path)}
    res_cpu = launch_env.prepare_launch_environment(platform="cpu", env=env_cpu, has_kfd=False, has_nvidiactl=False)
    assert "NCCL_ASYNC_ERROR_HANDLING" not in env_cpu
    assert res_cpu["nccl_async_action"] == "skipped (cpu)"

    # 2. Multi-rank Slurm step without SLURM_KILL_BAD_EXIT=1 produces advisory; with =1 or 1-rank returns None.
    env_bare_srun = {"SLURM_STEP_ID": "0", "SLURM_NTASKS": "4", "SCRATCH": str(tmp_path)}
    res_bare = launch_env.prepare_launch_environment(env=env_bare_srun, has_kfd=False, has_nvidiactl=True)
    assert res_bare["slurm_kill_bad_exit_warning"] is not None
    assert "--kill-on-bad-exit=1" in str(res_bare["slurm_kill_bad_exit_warning"])
    assert "lorrax/abort/v1" in str(res_bare["slurm_kill_bad_exit_warning"])

    env_safe_srun = {
        "SLURM_STEP_ID": "0",
        "SLURM_NTASKS": "4",
        "SLURM_KILL_BAD_EXIT": "1",
        "SCRATCH": str(tmp_path),
    }
    res_safe = launch_env.prepare_launch_environment(env=env_safe_srun, has_kfd=False, has_nvidiactl=True)
    assert res_safe["slurm_kill_bad_exit_warning"] is None

    env_1rank = {"SLURM_STEP_ID": "0", "SLURM_NTASKS": "1", "SCRATCH": str(tmp_path)}
    res_1rank = launch_env.prepare_launch_environment(env=env_1rank, has_kfd=False, has_nvidiactl=True)
    assert res_1rank["slurm_kill_bad_exit_warning"] is None

    # 3. _resolve_coordinator_address handles degenerate empty nodelist without IndexError.
    monkeypatch.delenv("JAX_COORDINATOR_ADDRESS", raising=False)
    monkeypatch.setenv("SLURM_STEP_NODELIST", "   ")
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    assert runtime._resolve_coordinator_address() is None
    monkeypatch.setenv("SLURM_STEP_NODELIST", ",,,")
    assert runtime._resolve_coordinator_address() is None


def test_p4_nccl_warmup_idempotent_per_mesh(monkeypatch):
    """nccl_warmup caches warmed mesh keys so repeat calls on the same mesh do zero extra dispatches."""
    import runtime

    devs = jax.devices()[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    mesh = Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))

    saved = set(runtime._NCCL_WARMED_MESHES)
    jit_calls = [0]
    orig_jit = jax.jit

    def _spy_jit(fn, *a, **kw):
        jit_calls[0] += 1
        return orig_jit(fn, *a, **kw)

    try:
        runtime._NCCL_WARMED_MESHES.clear()
        monkeypatch.setattr(jax, "process_count", lambda: 2)
        monkeypatch.setattr(jax, "jit", _spy_jit)
        monkeypatch.setattr(
            "common.collectives.device_put_process_local",
            lambda arr, _sh: jax.device_put(arr),
        )
        # Skip actual multi-process shard_map execution by returning a trivial callable from jit.
        monkeypatch.setattr(jax, "jit", lambda fn, *a, **kw: (jit_calls.__setitem__(0, jit_calls[0] + 1) or (lambda x: x)))
        runtime.nccl_warmup(mesh)
        assert jit_calls[0] == 1
        runtime.nccl_warmup(mesh)
        assert jit_calls[0] == 1, "second nccl_warmup on same mesh must be a no-op"
    finally:
        runtime._NCCL_WARMED_MESHES.clear()
        runtime._NCCL_WARMED_MESHES.update(saved)


# ===========================================================================
# Pillar 5: Permanent AST lint guard for rank-gated collectives (Rule D)
# ===========================================================================


def _load_lint_module():
    path = _REPO / "tools" / "lint" / "test_collective_determinism_lint.py"
    spec = importlib.util.spec_from_file_location("test_collective_determinism_lint", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p5_ast_guard_catches_rank_gated_collectives_and_passes_repo():
    """Rule D catches synthetic rank-gated collectives and passes cleanly across the full repo."""
    lint = _load_lint_module()

    bad_src = (
        "import jax\n"
        "def bad(x, rank):\n"
        "    if rank == 0:\n"
        "        return all_gather_processes(x)\n"
        "    if jax.process_index() != 0:\n"
        "        barrier('diverged')\n"
        "    if process_rank() == 1:\n"
        "        agreed_chunk(8)\n"
        "    return x\n"
    )
    hits = lint.scan_rank_gated_collectives(bad_src, "src/gw/synthetic_bad.py")
    assert [(ln, cn) for ln, cn, *_ in hits] == [
        (4, "all_gather_processes"),
        (6, "barrier"),
        (8, "agreed_chunk"),
    ], hits

    # Positive control + repo-wide gate must pass cleanly!
    lint.test_control_rank_gated_collectives()
    lint.test_no_rank_gated_collectives()
