"""JAX's persistent compile cache, armed once per process by the runtime.

JAX 0.12 does the caching: ``jax_compilation_cache_dir`` names the store,
the key hashes the module, the compile options, XLA flags, jaxlib and the
backend version, process 0 is the only writer, and on GPU the key is the
same on every rank (the device assignment is stripped). What this file adds
is only what that cannot see or say:

* the same rank-invariant key on CPU at P > 1
  (:func:`_install_rank_invariant_cpu_key`), without which ranks 1..P-1
  never hit;
* the location: ``$SCRATCH/.cache/lorrax/jax_compile/<namespace>/np{P}``
  (:func:`default_cache_dir`), where the namespace names jax, jaxlib, the
  native FFI bundle and this file's key schema, never the LORRAX source (a
  commit reaches a program only through its HLO, which the key hashes);
  rank 0 touches the entries it uses and retires the unused after a week
  (:func:`_prune_namespaces`). ``ISDF_JAX_CACHE_DIR`` overrides, ``""``
  opts out (``docs/reference/env_vars.md``);
* a threshold of 0 s (JAX's 1 s default kept 2 of 666 MoS2 executables), and
  JAX's own per-fusion XLA caches off at P > 1 (they are rank-asymmetric,
  UPDATE on process 0 and READ on its peers);
* the cross-rank compile agreement (:func:`install_compile_agreement`): a
  rank that lowers a different program than its peers is refused by name
  before the backend compile instead of hanging in its next collective
  (INVARIANTS 21), with the compile counter the receipt reads;
* GATE xla_rematerialization (:func:`_install_device_fit_gate`): a module
  larger than the device is refused before its first execution;
* CPU glibc compiler-heap reclamation after real compiles: RSS growth and
  free heap must both exceed the runtime malloc trim threshold; the existing
  allocator opt-out wins, and GPU/cache-hit paths are untouched;
* :func:`compile_ahead`: a program whose avals a stage owner knows before its
  first call is lowered on the calling thread (program order, so every rank
  lowers the same module at the same request number) and compiled on a
  helper thread, while the main thread goes on tracing, lowering and running.
  XLA's backend compile releases the GIL and scales with threads (sandbox
  claims 4178, 4180); the agreement slot is taken on the calling thread, so
  INVARIANTS 25's race (helper compiles reordering the requests across
  ranks) cannot arise; whichever of the helper and the live call reaches
  the compile first compiles under that slot, and the other waits for it.

What this file no longer does, and why. Until 2026-10-05 it froze an
all-rank agreed entry set at startup and vetoed every other lookup,
canonicalized ``jit__multi_slice``, wrote entries atomically and prefetched
them: all against XLA:GPU's collective autotuner, which hung when one rank
hit the cache and skipped the exchange (7648fd417, jax 0.7.0). The runtime
has run at ``xla_gpu_autotune_level=0`` since 969d56431, so a divergent
hit/miss pattern now costs the missing rank one compile and nothing waits.
Measured at P4 (runs/DEV/771, agreement off on a warm namespace):
completes, eqp bitwise, hits on every rank.

DRIVERS MUST NOT CALL :func:`ensure_jax_compile_cache`: ``runtime.
initialize_communicator_stack`` step 7 owns it, above every jit in the
process. The two non-driver callers (``gw.w_isdf`` and ``gw.ppm_tau_kernel``
kernels imported standalone by tests) are idempotent re-entries.
"""
from __future__ import annotations

import atexit
import functools
import hashlib
import json
import os
import queue
import re
import socket
import sys
import threading
import time
import uuid
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

_COMPILATION_CACHE_READY = False

# jax/_src/lru_cache.py
_CACHE_SUFFIX = "-cache"

# The compile agreement's control-plane namespace: every compile request
# publishes this rank's module fingerprint under its request number there, and
# a real compile reads the other ranks' records before XLA starts, so a
# rank-divergent module is refused before it can wait in a collective.
_COMPILE_KV_NS = "lorrax/compile_agreement/v2"
# Bounded default (600 s) so a peer that crashes inside native C++/HIP without
# srun --kill-on-bad-exit=1 cannot wedge remaining ranks until job walltime.
# Override via LORRAX_COMPILE_AGREEMENT_TIMEOUT_S (0 = unbounded wait with
# 60 s missing-rank heartbeats; positive float = deadline in seconds).
_COMPILE_AGREEMENT_TIMEOUT_ENV = "LORRAX_COMPILE_AGREEMENT_TIMEOUT_S"
_COMPILE_AGREEMENT_TIMEOUT_DEFAULT_S = 600.0
_COMPILE_AGREEMENT_WARM_PUBLISH_ENV = "LORRAX_COMPILE_AGREEMENT_WARM_PUBLISH"
SHARDED_AHEAD_WRITERS_MAX = 4
_SHARDED_AHEAD_WRITERS_MAX_ENV = "LORRAX_SHARDED_AHEAD_WRITERS_MAX"


def _resolve_warm_publish_mode() -> str:
    """Resolve ``LORRAX_COMPILE_AGREEMENT_WARM_PUBLISH`` (``auto`` | ``0`` | ``1``, default ``auto``)."""
    raw = os.environ.get(_COMPILE_AGREEMENT_WARM_PUBLISH_ENV)
    if raw is None or not raw.strip():
        return "auto"
    tok = raw.strip().lower()
    if tok == "auto":
        return "auto"
    if tok in ("0", "off", "false", "no"):
        return "0"
    if tok in ("1", "on", "true", "yes"):
        return "1"
    raise ValueError(
        f"{_COMPILE_AGREEMENT_WARM_PUBLISH_ENV}={raw!r} is invalid; "
        "expected 'auto', '0', or '1'."
    )


def _peer_warm_skip_policy_active(state=None) -> bool:
    """True when the cluster-level peer warm-hit KV skip policy is enabled for this run."""
    s = _STATE if state is None else state
    if s.node_local or float(s.compile_agreement_timeout_s) <= 0.0:
        return False
    mode = _resolve_warm_publish_mode()
    if mode == "1":
        return False
    if mode == "0":
        return True
    return int(s.n_proc) >= 16


def _warm_publish_anchor_ranks(state=None) -> frozenset[int]:
    """Ranks that ALWAYS publish on warm hits: Rank 0, Node-0 sharded writers, and cross-node peer ``n_proc - 1``."""
    s = _STATE if state is None else state
    n_proc = max(1, int(getattr(s, "n_proc", 1) or 1))
    anchors = {0}
    cap = _resolve_sharded_ahead_writers_max()
    n0 = tuple(int(r) for r in (getattr(s, "node0_ranks", ()) or ()))
    for r in n0[:cap]:
        if 0 <= r < n_proc:
            anchors.add(r)
    if n_proc >= 2:
        anchors.add(n_proc - 1)
    return frozenset(anchors)


def _should_skip_peer_warm_publish(state=None) -> bool:
    """4-guard check allowing non-anchor peer ranks to skip warm-hit KV publishes.

    Anchor ranks (Rank 0, all Node-0 sharded ``compile_ahead`` writers, and at
    least one peer rank when ``n_proc >= 2``) ALWAYS publish on warm hit so
    sharded-writer followers and Rank-0 asymmetric misses never block for the
    compile-agreement timeout.  Non-anchor peer ranks skip ONLY when:
    1. ``proc_idx not in _warm_publish_anchor_ranks(s)``
    2. ``not s.node_local`` (shared FS so Rank 0's dentry-refreshed re-probe sees warm entries)
    3. ``s.compile_agreement_timeout_s > 0`` (bounded deadline prevents infinite hang on divergence)
    4. policy is ``'0'``, or policy is ``'auto'`` with ``s.n_proc >= 16``.
    Watermark-aligned rolling SHA-256 ``s._warm_digest`` over
    ``(occurrence, module_name, f"ck:{cache_key}")`` is verified at every receipt
    boundary in :func:`_check_cross_rank_hit_divergence`.
    """
    s = _STATE if state is None else state
    if int(s.proc_idx) in _warm_publish_anchor_ranks(s):
        return False
    return _peer_warm_skip_policy_active(s)


def _resolve_sharded_ahead_writers_max() -> int:
    """Maximum Node-0 ranks participating in round-robin ``compile_ahead`` writing."""
    raw = os.environ.get(_SHARDED_AHEAD_WRITERS_MAX_ENV)
    if raw is None or not raw.strip():
        return int(SHARDED_AHEAD_WRITERS_MAX)
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"{_SHARDED_AHEAD_WRITERS_MAX_ENV}={raw!r} must be a positive integer."
        ) from exc
    if val < 1:
        raise ValueError(
            f"{_SHARDED_AHEAD_WRITERS_MAX_ENV}={raw!r} must be >= 1."
        )
    return val


def _record_warm_hit_digest(state, occurrence: int, module_name: str, key: str) -> None:
    """Fold ``(occurrence, module_name, key)`` into order-independent rolling SHA-256 ``_warm_digest``."""
    occ = int(occurrence)
    entry_int = int.from_bytes(
        hashlib.sha256(f"{occ}\0{module_name}\0{key}".encode("utf-8")).digest(),
        "big",
    )
    with state._compile_event_lock:
        if occ not in state._warm_digest_entries:
            state._warm_digest_entries[occ] = entry_int
            state._warm_digest_acc = (
                int(state._warm_digest_acc) + entry_int
            ) & ((1 << 256) - 1)
            state._warm_digest = hashlib.sha256(
                state._warm_digest_acc.to_bytes(32, "big")
            ).hexdigest()


def _warm_digest_up_to(state, watermark: int) -> str:
    """Compute the rolling warm-hit digest scoped strictly to occurrences ``<= watermark``."""
    entries = getattr(state, "_warm_digest_entries", None)
    if not entries:
        return str(state._warm_digest)
    wm = int(watermark)
    acc = int(state._warm_digest_acc)
    for occ, entry_int in entries.items():
        if occ > wm:
            acc = (acc - entry_int) & ((1 << 256) - 1)
    return "" if acc == 0 else hashlib.sha256(acc.to_bytes(32, "big")).hexdigest()


def _resolve_compile_agreement_timeout_s() -> float:
    """Resolve the compile-agreement KV wait deadline in seconds (0 = unbounded)."""
    raw = os.environ.get(_COMPILE_AGREEMENT_TIMEOUT_ENV)
    if raw is None or not raw.strip():
        return float(_COMPILE_AGREEMENT_TIMEOUT_DEFAULT_S)
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"{_COMPILE_AGREEMENT_TIMEOUT_ENV}={raw!r} must be a non-negative "
            "number of seconds (0 = unbounded wait)."
        ) from exc
    if not (val >= 0.0) or val == float("inf"):
        raise ValueError(
            f"{_COMPILE_AGREEMENT_TIMEOUT_ENV}={raw!r} must be a finite "
            "non-negative number of seconds (0 = unbounded wait)."
        )
    return float(val)


def _deadline_text(timeout_s: float) -> str:
    return (f"a {timeout_s:g}-second deadline" if timeout_s > 0
            else "no deadline (rank 0 names a missing rank every 60 s)")


def _timeout_ms(timeout_s: float) -> int:
    """A deadline in seconds as the control plane's milliseconds (0 = none)."""
    return max(1, int(round(timeout_s * 1000))) if timeout_s > 0 else 0


class _CacheState:
    """Per-process counters: the receipt (:func:`compile_cache_stats`)."""

    def __init__(self) -> None:
        self._compile_event_lock = threading.RLock()
        # Per thread: ``current`` = (module, key, request number) of the request
        # this thread is compiling.
        self._compile_local = threading.local()
        self._ahead: dict = {}         # id(module) -> _Ahead, until its Compiled exists
        self._ahead_once: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._pool = None              # compile_ahead's helper threads
        self.enabled = False
        self.dir = ""
        self.n_proc = 1
        self.proc_idx = 0
        self.is_cache_writer = True
        self.node_local = False
        self.node_has_writer = False
        self.node_writer_rank = -1
        self.node0_ranks: tuple[int, ...] = (0,)
        self.sharded_ahead_writers = False
        self.sharded_writes = 0
        self._sharded_writes_mark = 0
        self.probes = 0        # persistent-cache lookups JAX asked for
        self.hits = 0          # lookups served from disk
        self.compiles = 0      # actual XLA compiles (backend_compile_and_load)
        self.compile_secs = 0.0
        self.fg_compile_secs = 0.0
        self.window_miss_modules: dict[str, list] = {}  # module_name -> [count, secs]
        self.cpu_heap_rss = None  # RSS after the last compile heap release
        self.cpu_heap_trims = 0
        self.cpu_heap_trim_bytes = 0
        self.cpu_heap_trim_secs = 0.0
        self.receipt_mark = (0, 0.0, 0)   # compile_receipt's last window edge
        self._receipt_seq = 0
        self.hit_divergence_events: list[dict] = []
        self.read_secs = 0.0   # time spent loading executables from disk
        self.fg_read_secs = 0.0
        self.namespace = ""    # default-policy namespace ("" when explicit/off)
        self.vendor_caches: list = []   # runtime_kernel_caches variables this process set
        self.compile_agreement_configured = False
        self.compile_agreement_enabled = False
        self.compile_agreement_reason = "not installed"
        self.compile_agreement_timeout_s = 0.0
        self.compile_agreement_checks = 0
        self.compile_fingerprint_secs = 0.0
        self.compile_agreement_secs = 0.0
        self._compile_client = None
        self._compile_sequence = 0
        self._inflight_occs: set[int] = set()
        self._pending_pub_occs: set[int] = set()
        self._last_gc_occ: int = -1
        self._warm_digest_entries: dict[int, int] = {}
        self._warm_digest_acc: int = 0
        self._warm_digest: str = ""
        self._publish_queue = None
        self._publish_thread = None
        self.publish_errors: list[dict] = []
        self.probe_keys: set[str] = set()
        # Routes demoted at startup, name -> why: they change which programs
        # this run compiles, so the receipts and the startup facts carry them.
        self.demotions: dict[str, str] = {}


_STATE = _CacheState()


def record_demotion(name: str, why: str) -> None:
    """Record that route ``name`` runs its slower fallback, and why."""
    _STATE.demotions[str(name)] = str(why)


class UnsafeCachePolicy(RuntimeError):
    """A requested disk-cache lifecycle would violate the cache contract."""


class CompileAgreementError(RuntimeError):
    """The ranks did not present the same module to the compile boundary."""


def _cache_size_policy(n_proc: int, max_size: int) -> bool:
    """Whether the persistent cache may run under JAX's size policy.

    JAX's ``0`` is an explicit cache-off request. A positive limit enables
    JAX's live LRU eviction, whose ``get`` rewrites an atime file under a
    file lock on every hit on every rank: at P64 and a thousand programs
    that is a Lustre metadata storm, so it is refused at P > 1 (rank 0's
    age pruner, :func:`_prune_namespaces`, bounds the default location).
    Returns ``False`` only for the standard cache-off spelling.
    """
    n_proc = int(n_proc)
    max_size = int(max_size)
    if max_size < -1:
        raise UnsafeCachePolicy(
            "JAX_COMPILATION_CACHE_MAX_SIZE must be -1 (unlimited), 0 "
            f"(off), or a positive byte count; got {max_size}.")
    if max_size == 0:
        return False
    if n_proc > 1 and max_size > 0:
        raise UnsafeCachePolicy(
            "JAX_COMPILATION_CACHE_MAX_SIZE enables JAX's live LRU eviction, "
            f"which rewrites an atime file on every hit on every rank: unsafe "
            f"on a shared filesystem at P={n_proc}. Leave it unset (the "
            "default location is pruned by age) or use ISDF_JAX_CACHE_DIR=\"\" "
            "for a one-shot run.")
    return True

def _say(msg: str) -> None:
    # stderr: a driver's production stdout sinks incidental prints, and these
    # lines are the ones meant to stay loud in production.
    print(f"  [compile-cache] {msg}", file=sys.stderr, flush=True)


def _debug_say(msg: str) -> None:
    """Healthy cache telemetry follows the driver's one debug switch."""
    try:
        from runtime import debug_print_enabled
        enabled = debug_print_enabled()
    except Exception:                                      # noqa: BLE001
        enabled = False
    if enabled:
        _say(msg)


class _JaxSurfaceUnsupported(RuntimeError):
    """No shim covers this ``jax._src`` — named so a caller can report it."""


def _jax_generation() -> str:
    """``x.y.z`` from ``__version_info__``, NEVER the display string.

    Every NVIDIA container JAX is a source build that re-stamps
    ``__version__`` with the date it was PROBED: all ten images on the shelf
    print ``.dev20260806`` today, including the ones actually built from the
    0.5.3 line.  ``jax.version.__version_info__`` is the tuple that survives
    that, so it is what these announcements quote.
    """
    try:
        import jax.version as _jv

        vi = tuple(getattr(_jv, "__version_info__", ()))[:3]
        kind = "release" if getattr(_jv, "_release_version", None) else "dev build"
        return f"{'.'.join(str(x) for x in vi)} {kind}" if vi else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


# the shard-slice patch: one ``jit__multi_slice`` program for every rank
# ---------------------------------------------------------------------------
# The cross-rank compile agreement refuses a program that differs between
# ranks. JAX's own ``ArrayImpl._multi_slice`` is one: ``shard_device_array``
# bakes THIS rank's shard offsets into a ``jit(static_argnums=...)``
# signature (507e16eda). This makes it one program on every rank: shard
# sizes static, offsets dynamic.
_CANON_SLICE_JIT = None


def _canon_slice_jit():
    """The rank-invariant slicer: shard SIZES static, shard OFFSETS dynamic.

    Built once, lazily, because importing jax at this module's import time is
    something the rest of the file is careful not to do.
    """
    global _CANON_SLICE_JIT
    if _CANON_SLICE_JIT is not None:
        return _CANON_SLICE_JIT

    import jax

    # NAMED, not `_body`: the jit's name becomes the XLA module name and the
    # cache-key prefix, and `jit__multi_slice` being distinctive is the only
    # reason this defect was ever findable in an explain log.  A module called
    # `jit__body` would hide the next one.
    def _lorrax_canonical_shard_slice(self, sizes, removed_dims, starts):
        out = []
        for sz, rm, st in zip(sizes, removed_dims, starts):
            sliced = jax.lax.dynamic_slice(self, st, sz)
            if rm:
                sliced = jax.lax.squeeze(sliced, rm)
            out.append(sliced)
        return out

    _CANON_SLICE_JIT = jax.jit(_lorrax_canonical_shard_slice,
                               static_argnums=(1, 2))
    return _CANON_SLICE_JIT


def _slice_index_dtype(shape):
    """Index dtype for the dynamic offsets — chosen from the GLOBAL shape.

    It has to be picked from something every rank agrees on.  ``shape`` is the
    global array's shape and is identical on every rank; the OFFSETS are not,
    so sizing the dtype to ``max(local offsets)`` would put the rank back in
    the signature through the back door.
    """
    import numpy as np

    return np.int64 if (shape and max(shape) >= 2 ** 31) else np.int32


def _install_shard_slice_patch() -> None:
    """Make JAX's device-array resharding compile ONE program on every rank.

    THE DEFECT.  When a **single-device, fully addressable** ``jax.Array`` is
    handed to a consumer with a multi-device sharding — a jit with
    ``in_shardings``, or a bare ``jax.device_put(arr, NamedSharding(...))`` —
    ``jax/_src/array.py::_array_shard_arg`` takes its resharding path::

        indices = sharding.addressable_devices_indices_map(x.shape).values()
        if dispatch.is_single_device_sharding(x.sharding):
          results.append(shard_device_array(x, devices, indices, sharding))

    and ``shard_device_array`` turns those indices into slice bounds and
    passes them to ``ArrayImpl._multi_slice``, which is::

        @api.jit(static_argnums=(1,2,3))
        def _multi_slice(self, start_indices, limit_indices, removed_dims):

    ``addressable_devices_indices_map`` is ADDRESSABLE — on the production
    one-GPU-per-process launch it is this rank's single shard.  So the shard
    OFFSETS are baked into the jit signature as static arguments, rank r
    compiles ``slice(x, [r*n/P, 0], [(r+1)*n/P, m])``, and the four ranks of a
    P=4 run compile four DIFFERENT modules and therefore hold four different
    persistent-cache keys.  Writes are process-0-only
    (``jax/_src/compiler.py::_cache_write``), so on a warm run rank 0 HITS its
    own key while ranks 1..P-1 MISS and compile.

    That divergent hit/miss pattern is the scorecard-AG deadlock condition
    this whole file exists to prevent, arriving by a route the agreement layer
    structurally cannot see: the agreement makes hit/miss identical for a
    GIVEN key, and here the ranks are asking about genuinely different
    programs.  MEASURED warm at P=4 (``FIX_warmcache.md`` §1.2): rank 0
    ``xla_compiles=1 hits=36`` against ranks 1,2,3 ``xla_compiles=2 hits=35``,
    with three distinct ``jit__multi_slice-*`` keys in the explain log.

    THE CANONICALIZATION.  Rebind ``ArrayImpl._multi_slice`` to a form that
    keeps the shard SIZES static — they are what the output shapes are made
    of, and they are equal on every rank whenever the mesh axis divides the
    array evenly — and passes the shard OFFSETS as ordinary dynamic operands
    to ``lax.dynamic_slice``.  One program, one key, every rank.

    Bit-identity: ``lax.dynamic_slice`` with in-bounds start indices and unit
    strides is exactly ``lax.slice`` — both are a copy, neither does
    arithmetic on the values — and the offsets are in bounds by construction
    (they came from a sharding's own index map).  The ``lax.squeeze`` of
    ``removed_dims`` is unchanged.

    RESIDUAL, stated rather than hidden: what is left in the signature is the
    tuple of shard SHAPES.  On a ragged sharding (a mesh axis that does not
    divide the array evenly) those still differ across ranks and the keys
    still diverge — strictly no worse than before this patch, but not fixed
    by it.  No single program can serve differently-shaped outputs; that case
    needs padding at the call site, not a patch here.

    Not applied at P == 1, where there is nothing to make invariant — which is
    also why this cannot perturb a single-process run.
    """
    from jax._src.array import ArrayImpl

    if getattr(ArrayImpl, "_lorrax_shard_slice_installed", False):
        return

    orig = ArrayImpl.__dict__.get("_multi_slice")
    if orig is None:
        _say("shard-slice-absent: " f"jax {_jax_generation()} has no ArrayImpl._multi_slice; the "
                f"rank-dependent shard-slice key cannot arise here and the "
                f"patch is not installed.")
        return

    def _canonical_multi_slice(self, start_indices, limit_indices,
                               removed_dims):
        import numpy as np

        try:
            sizes = tuple(
                tuple(int(hi) - int(lo) for lo, hi in zip(st, li))
                for st, li in zip(start_indices, limit_indices))
            removed = tuple(tuple(int(d) for d in rm) for rm in removed_dims)
            idx_dtype = _slice_index_dtype(tuple(self.shape))
            starts = tuple(
                tuple(np.array(int(v), idx_dtype) for v in st)
                for st in start_indices)
            return _canon_slice_jit()(self, sizes, removed, starts)
        except Exception as exc:                                # noqa: BLE001
            # Correctness first: any shape we did not anticipate goes back to
            # JAX's own slicer, which is right and merely rank-dependent.  It
            # ANNOUNCES, because a compatibility path nobody can see in the
            # log is indistinguishable from the bug it replaced.
            _say("shard-slice-fallback: " f"the canonical shard slicer declined "
                    f"({type(exc).__name__}: {exc}); falling back to JAX's "
                    f"rank-dependent ArrayImpl._multi_slice.  Expect one "
                    f"jit__multi_slice cache key PER RANK.")
            return orig(self, start_indices, limit_indices, removed_dims)

    ArrayImpl._multi_slice = _canonical_multi_slice
    ArrayImpl._lorrax_shard_slice_orig = orig
    ArrayImpl._lorrax_shard_slice_installed = True


# ---------------------------------------------------------------------------
# the one jax._src lookup this file observes (counts only; JAX decides)
# ---------------------------------------------------------------------------
def _compile_lock_path(cache_dir: str, cache_key: str) -> Path | None:
    """User-private node-local flock path for intra-node writer-first compile dedup."""
    if not sys.platform.startswith("linux") or not hasattr(os, "getuid") or not cache_dir:
        return None
    try:
        uid = os.getuid()
        root = Path(f"/tmp/lorrax-{uid}")
        if root.is_symlink():
            return None
        if not root.exists():
            root.mkdir(mode=0o700, exist_ok=True)
        st = root.lstat()
        if st.st_uid != uid or not os.path.isdir(root):
            return None
        lock_dir = root / "jax-compile-locks"
        if not lock_dir.exists():
            lock_dir.mkdir(mode=0o700, exist_ok=True)
        digest = hashlib.sha256(f"{cache_dir}|{cache_key}".encode("utf-8")).hexdigest()[:24]
        return lock_dir / f"{digest}.lock"
    except OSError:
        return None


def _release_writer_lock(req) -> None:
    """Release and close any held writer-first compile ``flock`` (100% exception-safe)."""
    if req is None:
        return
    fh = getattr(req, "writer_lock_fh", None)
    if fh is None:
        return
    req.writer_lock_fh = None
    try:
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_UN)
    except Exception:                                      # noqa: BLE001
        pass
    try:
        fh.close()
    except OSError:
        pass


def _publish_kv_cache_ready(req, succeeded: bool) -> None:
    """Publish Rank-0 shared-FS cache-write completion (or ``ERR`` tombstone on failure)."""
    if req is None:
        return
    kv_key = getattr(req, "kv_ready_key", None)
    if not kv_key:
        return
    req.kv_ready_key = None
    client = _STATE._compile_client
    if client is None:
        return
    try:
        client.key_value_set_bytes(kv_key, b"1" if succeeded else b"ERR")
    except Exception:                                      # noqa: BLE001
        pass


def _await_writer_agreement_record(
    req, cache_key: str, *, writer_rank: int | None = None,
) -> tuple[bool, dict | None]:
    """Wait for the target writer's compile-agreement record and check key/module match.

    Honors ``_STATE.compile_agreement_timeout_s`` (``0`` = wait without bound,
    matching :func:`_check_compile_record`).  Returns ``(False, None)`` on finite
    timeout or transport error, and ``(False, rec)`` on genuine compile divergence
    so callers skip waiting and let :func:`_check_compile_record` refuse cleanly.
    """
    s = _STATE
    target = s.node_writer_rank if writer_rank is None else int(writer_rank)
    if not (s.compile_agreement_enabled and s._compile_client is not None
            and req is not None and target >= 0):
        return True, None
    try:
        from ffi.common.broadcast import wait_for_key
        prefix = _compile_event_prefix(req.occurrence)
        wait_ms = _timeout_ms(s.compile_agreement_timeout_s)
        payload = wait_for_key(
            s._compile_client,
            f"{prefix}/rank/{target}",
            wait_ms,
            what=f"cache writer rank {target} compile key for {req.module_name}",
        )
        rec = _decode_compile_record(payload, target)
        matched = (
            rec.get("key") == f"ck:{cache_key}"
            and rec.get("module") == req.module_name
        )
        return matched, rec
    except Exception:                                      # noqa: BLE001
        return False, None


def _await_writer_agreement_key(
    req, cache_key: str, *, writer_rank: int | None = None,
) -> bool:
    """True iff the writer published the same ``(cache_key, module_name)``."""
    matched, _rec = _await_writer_agreement_record(req, cache_key, writer_rank=writer_rank)
    return matched


def _install_atomic_lru_cache_put_patch() -> None:
    """Patch ``jax._src.lru_cache.LRUCache.put`` for atomic POSIX writes.

    Stock ``LRUCache.put`` writes directly to ``<key>-cache`` via
    ``Path.write_bytes``, exposing 0-byte or partially written entries on shared
    filesystems (Lustre / ``$PSCRATCH`` / NFS) to peer ranks probing concurrently.
    Writing to a unique sibling ``.<name>.tmp.<host>.<pid>.<tid>`` and
    publishing with ``os.replace`` eliminates torn reads completely.
    """
    from runtime.jax_support import probe_lru_cache_internals

    ok, reason = probe_lru_cache_internals()
    if not ok:
        _debug_say(
            f"atomic LRUCache.put patch skipped ({reason}); using stock LRUCache.put."
        )
        return
    try:
        from jax._src import lru_cache as _lru
    except ImportError:
        return
    cls = getattr(_lru, "LRUCache", None)
    if cls is None or getattr(cls, "_lorrax_atomic_put_installed", False):
        return
    orig_put = getattr(cls, "put", None)
    if orig_put is None:
        return
    cache_suffix = getattr(_lru, "_CACHE_SUFFIX", _CACHE_SUFFIX)
    atime_suffix = getattr(_lru, "_ATIME_SUFFIX", "-atime")
    host = socket.gethostname().replace("/", "_").replace(os.sep, "_")

    def _write_atomic(dst_path, data: bytes) -> None:
        tmp_path = dst_path.with_name(
            f".{dst_path.name}.tmp.{host}.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_bytes(data)
            os.replace(os.fspath(tmp_path), os.fspath(dst_path))
        except BaseException:
            try:
                os.unlink(os.fspath(tmp_path))
            except OSError:
                pass
            raise

    @functools.wraps(orig_put)
    def _atomic_put(self, key: str, value: bytes | None = None, *, val: bytes | None = None) -> None:
        if value is not None and val is not None:
            raise TypeError("LRUCache.put() received both 'value' and 'val'")
        if value is None:
            value = val
        if value is None:
            raise TypeError("LRUCache.put() missing required bytes argument 'value'/'val'")
        if (
            not getattr(self, "_is_local", True)
            or not hasattr(self, "path")
            or not hasattr(self, "eviction_enabled")
            or not callable(getattr(self, "_evict_if_needed", None))
        ):
            return orig_put(self, key, value)
        if self.eviction_enabled and not (
            hasattr(self, "max_size")
            and hasattr(self, "lock")
            and hasattr(self, "lock_timeout_secs")
        ):
            return orig_put(self, key, value)
        if not key:
            raise ValueError("key cannot be empty")
        if self.eviction_enabled and len(value) > self.max_size:
            import warnings
            warnings.warn(
                f"Cache value for key {key!r} of size {len(value)} bytes exceeds "
                f"the maximum cache size of {self.max_size} bytes"
            )
            return
        cache_path = self.path / f"{key}{cache_suffix}"
        if self.eviction_enabled:
            self.lock.acquire(timeout=self.lock_timeout_secs)
        try:
            if cache_path.exists():
                return
            self._evict_if_needed(additional_size=len(value))
            _write_atomic(cache_path, value)
            if self.eviction_enabled:
                timestamp = time.time_ns().to_bytes(8, "little")
                atime_path = self.path / f"{key}{atime_suffix}"
                _write_atomic(atime_path, timestamp)
        finally:
            if self.eviction_enabled:
                self.lock.release()

    cls.put = _atomic_put
    cls._lorrax_atomic_put_orig = orig_put
    cls._lorrax_atomic_put_installed = True


def _install_observation_patch() -> None:
    """Count persistent-cache probes/hits and run writer-first compile dedup.

    ``get_executable_and_time`` is ``(cache_key, compile_options, backend,
    executable_devices, host_callbacks)`` on the supported 0.12 wheel (``runtime.jax_support``
    asserts the arity at startup). ``*passthrough`` forwards the rest
    untouched; ``wraps`` keeps ``__wrapped__`` for that startup check.

    On a cold miss when ``n_proc > 1``:
    - On a shared filesystem (``not node_local``) with compile agreement active,
      Rank 0 publishes ``writing=1`` in its agreement record, compiles once,
      persists atomically via patched ``LRUCache.put``, and signals
      ``lorrax/compile_cache/written/v1/<occurrence>`` in ``_requested``'s
      ``finally:`` (or ``b"ERR"`` on error).  Peers on BOTH Node 0 and Nodes
      1..N-1 publish their agreement record first (zero AB-BA deadlock), await
      Rank 0's ready-bit, and re-probe for a ~2 ms disk hit.
    - On a node-local filesystem (``node_local=True``) or when compile agreement
      is off, each node's writer acquires a non-blocking ``flock(LOCK_EX|LOCK_NB)``
      (avoiding intra-process thread deadlocks across ``_check_compile_record``)
      and local followers await ``flock(LOCK_SH)`` before re-probing.
    """
    from jax._src import compilation_cache as _cc

    if getattr(_cc, "_lorrax_observer_installed", False):
        return
    _orig_get = _cc.get_executable_and_time

    def _probe_once(cache_key, passthrough):
        t0 = time.monotonic()
        try:
            return _orig_get(cache_key, *passthrough)
        finally:
            dt = time.monotonic() - t0
            is_main = threading.current_thread() is threading.main_thread()
            with _STATE._compile_event_lock:
                _STATE.read_secs += dt
                if is_main:
                    _STATE.fg_read_secs += dt

    def _refresh_dir_dentry(cache_dir: str, cache_key: str | None = None) -> None:
        if not cache_dir:
            return
        target = os.path.join(cache_dir, str(cache_key)) if cache_key else cache_dir
        try:
            os.stat(target)
        except OSError:
            pass

    @functools.wraps(_orig_get)
    def _observed_get(cache_key, *passthrough):
        s = _STATE
        with s._compile_event_lock:
            s.probes += 1
            s.probe_keys.add(cache_key)
        req = getattr(s._compile_local, "current", None)
        if req is not None:
            req.cache_key = cache_key
        executable, compile_time = _probe_once(cache_key, passthrough)
        # Guard for 4-guard peer warm-hit KV skip: Rank 0 refreshes the Lustre
        # dentry and re-probes BEFORE declaring a miss so a stale negative dentry
        # never triggers a full all-rank KV wait while peers hit and skipped publish.
        if (
            executable is None
            and s.enabled
            and s.n_proc > 1
            and not s.node_local
            and s.proc_idx == 0
        ):
            _refresh_dir_dentry(s.dir, f"{cache_key}{_CACHE_SUFFIX}")
            executable, compile_time = _probe_once(cache_key, passthrough)

        # Writer-first compile dedup on miss (0 overhead on warm hit).
        if executable is None and s.enabled and s.n_proc > 1 and req is not None:
            use_kv_shared_dedup = (
                not s.node_local
                and s.compile_agreement_enabled
                and s._compile_client is not None
            )
            if use_kv_shared_dedup:
                ready_key = f"lorrax/compile_cache/written/v1/{req.occurrence}"
                owner_rank = _shared_kv_writer_rank(req, s)
                if s.proc_idx == owner_rank:
                    req.kv_ready_key = ready_key
                    if owner_rank != 0:
                        req.is_sharded_writer = True
                    if not req.published:
                        _publish_compile_record(
                            req.module_name,
                            f"ck:{cache_key}",
                            req.occurrence,
                            extra={"writing": 1, "writer_rank": owner_rank},
                        )
                        req.published = True
                else:
                    if not req.published:
                        _publish_compile_record(
                            req.module_name, f"ck:{cache_key}", req.occurrence)
                        req.published = True
                    matched, writer_rec = _await_writer_agreement_record(
                        req, str(cache_key), writer_rank=owner_rank)
                    if matched:
                        if writer_rec is not None and writer_rec.get("writing"):
                            try:
                                from ffi.common.broadcast import wait_for_key
                                ready = wait_for_key(
                                    s._compile_client,
                                    ready_key,
                                    _timeout_ms(s.compile_agreement_timeout_s),
                                    what=f"rank {owner_rank} cache write for {req.module_name}",
                                )
                            except Exception:              # noqa: BLE001
                                ready = b"ERR"
                            if ready == b"1":
                                executable, compile_time = _probe_once(cache_key, passthrough)
                                if executable is None:
                                    _refresh_dir_dentry(s.dir, f"{cache_key}{_CACHE_SUFFIX}")
                                    executable, compile_time = _probe_once(cache_key, passthrough)
                        else:
                            _refresh_dir_dentry(s.dir, f"{cache_key}{_CACHE_SUFFIX}")
                            executable, compile_time = _probe_once(cache_key, passthrough)
            elif s.node_has_writer:
                lock_path = _compile_lock_path(s.dir, str(cache_key))
                if lock_path is not None:
                    try:
                        import fcntl
                    except ImportError:
                        lock_path = None
                if lock_path is not None:
                    if s.is_cache_writer:
                        fh = None
                        try:
                            fh = open(lock_path, "a", encoding="utf-8")
                            # Non-blocking LOCK_EX avoids intra-process deadlocks if a
                            # sibling compile_ahead thread holds LOCK_EX on the same key.
                            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            req.writer_lock_fh = fh
                            fh = None
                        except BlockingIOError:
                            if fh is not None:
                                try:
                                    fh.close()
                                except OSError:
                                    pass
                            if s.compile_agreement_enabled and not req.published:
                                _publish_compile_record(
                                    req.module_name, f"ck:{cache_key}", req.occurrence)
                                req.published = True
                        except OSError:
                            if fh is not None:
                                try:
                                    fh.close()
                                except OSError:
                                    pass
                        else:
                            # Re-probe once under LOCK_EX in case a sibling thread just wrote it.
                            executable, compile_time = _probe_once(cache_key, passthrough)
                            if executable is not None:
                                _release_writer_lock(req)
                            elif s.compile_agreement_enabled and not req.published:
                                # Publish WHILE holding LOCK_EX so followers waiting for writer's
                                # record are guaranteed LOCK_EX is already held before LOCK_SH.
                                _publish_compile_record(
                                    req.module_name, f"ck:{cache_key}", req.occurrence)
                                req.published = True
                    else:
                        # Publish follower's compile-agreement record BEFORE blocking on LOCK_SH
                        # so rank 0's _check_compile_record never waits on a locked follower.
                        if s.compile_agreement_enabled and not req.published:
                            _publish_compile_record(
                                req.module_name, f"ck:{cache_key}", req.occurrence)
                            req.published = True
                        if _await_writer_agreement_key(req, str(cache_key)):
                            fh = None
                            try:
                                fh = open(lock_path, "a", encoding="utf-8")
                                fcntl.flock(fh, fcntl.LOCK_SH)
                            except OSError:
                                pass
                            finally:
                                if fh is not None:
                                    try:
                                        fcntl.flock(fh, fcntl.LOCK_UN)
                                    except OSError:
                                        pass
                                    try:
                                        fh.close()
                                    except OSError:
                                        pass
                            executable, compile_time = _probe_once(cache_key, passthrough)

        if executable is not None:
            with s._compile_event_lock:
                s.hits += 1
            if req is not None and not req.digest_recorded:
                req.digest_recorded = True
                _record_warm_hit_digest(
                    s, req.occurrence, req.module_name, f"ck:{cache_key}")
            if (s.compile_agreement_enabled and req is not None
                    and not req.published):
                req.published = True
                if not _should_skip_peer_warm_publish(s):
                    _enqueue_compile_record(
                        req.module_name, f"ck:{cache_key}", req.occurrence,
                        extra={"hit": 1},
                    )
        return executable, compile_time

    _cc.get_executable_and_time = _observed_get
    _cc._lorrax_observer_installed = True


def _install_node_local_cache_writer_patch() -> None:
    """Allow an elected node-local writer (``_STATE.is_cache_writer``) to persist entries.

    JAX's ``compiler._cache_write`` hard-gates on ``distributed.global_state.process_id == 0``.
    When ``cache_path`` is node-local (e.g., ``/tmp`` on multi-node runs), Nodes 1..N-1
    otherwise never write and cold-compile every module on every warm run.
    """
    from runtime.jax_support import probe_cache_write_signature

    ok, reason = probe_cache_write_signature()
    if not ok:
        _debug_say(
            f"node-local cache writer patch skipped ({reason}); using process-0-only writes."
        )
        return
    from jax._src import compilation_cache as _cc
    from jax._src import compiler as _compiler
    from jax._src import config as _jax_config

    if getattr(_compiler, "_lorrax_node_local_writer_installed", False):
        return
    orig_write = getattr(_compiler, "_cache_write", None)
    if orig_write is None:
        return

    @functools.wraps(orig_write)
    def _node_local_cache_write(cache_key, compile_time_secs, module_name,
                                backend, executable, *extra, **kwargs):
        req = getattr(_STATE._compile_local, "current", None)
        can_write = (
            _STATE.is_cache_writer
            or bool(getattr(req, "is_sharded_writer", False))
        )
        if _STATE.proc_idx == 0 or not can_write:
            return orig_write(cache_key, compile_time_secs, module_name,
                              backend, executable, *extra, **kwargs)
        # JAX 0.9.1 passes ``host_callbacks`` as a 6th parameter and skips caching when non-empty.
        host_callbacks = extra[0] if extra else kwargs.get("host_callbacks")
        if host_callbacks:
            return
        min_compile_time = _jax_config.persistent_cache_min_compile_time_secs.value
        if compile_time_secs < min_compile_time:
            return
        try:
            _cc.put_executable_and_time(
                cache_key, module_name, executable, backend,
                int(compile_time_secs))
        except Exception as exc:                           # noqa: BLE001
            should_raise = getattr(
                _compiler, "_should_raise_persistent_cache_error", None)
            if callable(should_raise) and should_raise(exc):
                raise
            import warnings
            warnings.warn(
                f"Error writing persistent compilation cache entry for "
                f"'{module_name}': {type(exc).__name__}: {exc}")

    _compiler._cache_write = _node_local_cache_write
    _compiler._lorrax_node_local_writer_orig = orig_write
    _compiler._lorrax_node_local_writer_installed = True


_CACHE_SCOPE_KV = "lorrax/compile_cache/scope/v1"
_CACHE_ARM_KV = "lorrax/compile_cache/arm_ok/v1"


def _agree_cache_arm_ok(local_ok: bool, proc_idx: int, n_proc: int,
                        client, *, kv_prefix: str = _CACHE_ARM_KV,
                        timeout_ms: int | None = None) -> bool:
    """Exchange a 1-byte arming verdict across ranks before early return or probe.

    If ANY single rank failed to resolve/mkdir its cache directory, EVERY rank
    disarms uniformly so ``_STATE.enabled``, ``_detect_cache_writer``, and
    compile-agreement key prefixes never diverge.
    """
    if n_proc <= 1 or client is None:
        return bool(local_ok)
    from ffi.common.broadcast import (
        collect_rank_records, publish_rank_record, wait_for_key,
    )
    wait_ms = (
        _timeout_ms(_STATE.compile_agreement_timeout_s)
        if timeout_ms is None else int(timeout_ms)
    )
    try:
        publish_rank_record(
            client, kv_prefix, proc_idx, n_proc,
            b"1" if local_ok else b"0",
        )
        verdict_key = f"{kv_prefix}/all_ok"
        if proc_idx == 0:
            recs = collect_rank_records(
                client, kv_prefix, n_proc, wait_ms,
                what="compile-cache local arming status",
            )
            all_ok = all(r == b"1" for r in recs)
            client.key_value_set_bytes(verdict_key, b"1" if all_ok else b"0")
            return all_ok
        return wait_for_key(
            client, verdict_key, wait_ms,
            what="compile-cache arming agreement verdict",
        ) == b"1"
    except TimeoutError as exc:
        raise CompileAgreementError(
            f"GATE cross_rank_compile_agreement: rank {proc_idx} timed out "
            f"waiting for persistent compile-cache arming agreement ({exc}); "
            "refusing to disarm asymmetrically while peers may still arm."
        ) from exc
    except Exception:                                      # noqa: BLE001
        return False


def _is_single_node_job(n_proc: int) -> bool:
    """True when launcher env proves all ``n_proc`` processes share one node."""
    step_nodes = os.environ.get("SLURM_STEP_NUM_NODES", "").strip()
    job_nodes = os.environ.get("SLURM_NNODES", "").strip()
    if (step_nodes or job_nodes) == "1":
        ntasks = (os.environ.get("SLURM_STEP_NUM_TASKS", "").strip()
                  or os.environ.get("SLURM_NTASKS", "").strip()
                  or os.environ.get("SLURM_NPROCS", "").strip())
        if ntasks.isdigit() and int(ntasks) == int(n_proc):
            return True
    for local_var, world_var in (
            ("OMPI_COMM_WORLD_LOCAL_SIZE", "OMPI_COMM_WORLD_SIZE"),
            ("PMI_LOCAL_SIZE", "PMI_SIZE")):
        loc = os.environ.get(local_var, "").strip()
        wld = os.environ.get(world_var, "").strip()
        if loc.isdigit() and wld.isdigit() and int(loc) == int(wld) == int(n_proc):
            return True
    return False


def _detect_cache_writer_info(cache_path: Path, proc_idx: int, n_proc: int,
                              client, *,
                              timeout_ms: int | None = None) -> tuple[bool, bool, int]:
    """Detect whether ``cache_path`` is shared across nodes or node-local in ONE KV exchange.

    Returns ``(is_cache_writer, is_node_local, node_writer_rank)`` where
    ``node_writer_rank`` is the global rank of the cache writer on THIS host
    (or ``-1`` if no writer resides on this host, e.g. Nodes 1..N-1 on a shared FS).

    Uses 1 KV barrier, 0 peer marker files, and 0 ``os.scandir`` calls:
    rank 0 creates one unique probe file and publishes its nonce; every rank
    checks ``os.stat(probe_file)`` and publishes ``(rank, host, dir_id, sees_rank0)``
    in a single arrival exchange.  All ranks compute identical writer election
    locally from that one table, and rank 0 removes its probe file in ``finally:``.
    """
    if n_proc <= 1 or client is None or _is_single_node_job(n_proc):
        _STATE.node0_ranks = tuple(range(max(1, int(n_proc))))
        return (proc_idx == 0), False, 0
    from ffi.common.broadcast import (
        collect_rank_records, publish_rank_record, wait_for_key,
    )
    wait_ms = (
        _timeout_ms(_STATE.compile_agreement_timeout_s)
        if timeout_ms is None else int(timeout_ms)
    )
    probe_file = None
    vis_dir: str | None = None
    peers_acked_summary = False
    try:
        if proc_idx == 0:
            nonce = uuid.uuid4().hex[:16]
            probe_file = cache_path / f".lorrax_cache_probe_{nonce}"
            try:
                fd = os.open(
                    str(probe_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                try:
                    os.write(fd, b"0\n")
                finally:
                    os.close(fd)
            except OSError:
                try:
                    client.key_value_set_bytes(f"{_CACHE_SCOPE_KV}/nonce", b"ERR")
                except Exception:                          # noqa: BLE001
                    pass
                raise
            client.key_value_set_bytes(
                f"{_CACHE_SCOPE_KV}/nonce", nonce.encode("ascii"))
        else:
            nonce_bytes = wait_for_key(
                client, f"{_CACHE_SCOPE_KV}/nonce", wait_ms,
                what="compile-cache visibility probe nonce")
            if nonce_bytes == b"ERR":
                return False, False, -1
            nonce = nonce_bytes.decode("ascii")
            probe_file = cache_path / f".lorrax_cache_probe_{nonce}"

        if proc_idx == 0:
            sees_rank0 = True
        else:
            # Targeted os.stat on the fresh UUID probe path directly (never
            # os.listdir(cache_path), which triggers a P-rank Lustre dir-lock
            # storm; a fresh UUID nonce never had a negative dentry).
            try:
                os.stat(probe_file)
                sees_rank0 = True
            except OSError:
                sees_rank0 = False
        host = socket.gethostname()
        try:
            st = os.stat(cache_path)
            dir_id = f"{host}:{st.st_dev}:{st.st_ino}"
        except OSError:
            dir_id = f"{host}:{cache_path}"
        dir_hash = hashlib.blake2b(
            dir_id.encode("utf-8", errors="replace"), digest_size=8,
        ).hexdigest()

        local_rec = {"r": int(proc_idx), "h": host, "dh": dir_hash, "s": int(sees_rank0)}

        def _summarize(parsed_recs: list[dict]) -> dict:
            nl = any(not item["s"] for item in parsed_recs)
            r0_h = next((item["h"] for item in parsed_recs if int(item["r"]) == 0), "")
            if not nl:
                n0 = sorted(int(item["r"]) for item in parsed_recs if item["h"] == r0_h)
                return {"nl": 0, "r0h": r0_h, "n0": n0 or [0]}
            wd: dict[str, int] = {}
            for item in parsed_recs:
                if not item["s"]:
                    dh = str(item["dh"])
                    rk = int(item["r"])
                    if dh not in wd or rk < wd[dh]:
                        wd[dh] = rk
            return {"nl": 1, "r0h": r0_h, "wd": wd}

        mpi_comm = None
        if n_proc >= 64:
            try:
                from common.collectives import _host_mpi_comm
                mpi_comm = _host_mpi_comm(n_proc, proc_idx)
            except Exception:                              # noqa: BLE001
                mpi_comm = None

        if mpi_comm is not None:
            gathered = mpi_comm.gather(local_rec, root=0)
            summary = _summarize(gathered) if proc_idx == 0 else None
            summary = mpi_comm.bcast(summary, root=0)
            peers_acked_summary = True
        else:
            vis_dir = f"{_CACHE_SCOPE_KV}/{nonce}/vis"
            rec_bytes = json.dumps(local_rec, separators=(",", ":")).encode("utf-8")
            publish_rank_record(client, vis_dir, proc_idx, n_proc, rec_bytes)
            summary_key = f"{vis_dir}/summary"
            if proc_idx == 0:
                raw_recs = collect_rank_records(
                    client, vis_dir, n_proc, wait_ms,
                    what="compile-cache visibility probe arrivals")
                parsed = [json.loads(r.decode("utf-8")) for r in raw_recs]
                summary = _summarize(parsed)
                client.key_value_set_bytes(
                    summary_key,
                    json.dumps(summary, separators=(",", ":")).encode("utf-8"),
                )
                wait_for_key(
                    client, f"{vis_dir}/read/complete", wait_ms,
                    what="compile-cache visibility summary acks")
                peers_acked_summary = True
            else:
                summary_bytes = wait_for_key(
                    client, summary_key, wait_ms,
                    what="compile-cache visibility summary")
                if client.key_value_increment(f"{vis_dir}/read/arrived", 1) == (n_proc - 1):
                    client.key_value_set_bytes(f"{vis_dir}/read/complete", b"1")
                summary = json.loads(summary_bytes.decode("utf-8"))

        node_local = bool(summary.get("nl", 0))
        if not node_local:
            is_writer = (proc_idx == 0)
            r0_host = str(summary.get("r0h", ""))
            node_writer_rank = 0 if host == r0_host else -1
            node0 = [int(r) for r in summary.get("n0", (0,))]
            _STATE.node0_ranks = tuple(node0) if node0 else (0,)
        elif sees_rank0:
            is_writer = (proc_idx == 0)
            node_writer_rank = 0
            _STATE.node0_ranks = (0,)
        else:
            wd_map = summary.get("wd", {})
            node_writer_rank = int(wd_map.get(dir_hash, proc_idx))
            is_writer = (int(proc_idx) == node_writer_rank)
            _STATE.node0_ranks = (0,)
        return is_writer, node_local, node_writer_rank
    except Exception as exc:                               # noqa: BLE001
        if proc_idx == 0:
            _say(f"cache-scope probe failed ({type(exc).__name__}: {exc}); "
                 f"falling back to process-0-only writes.")
        _STATE.node0_ranks = (0,)
        return (proc_idx == 0), False, (0 if proc_idx == 0 else -1)
    finally:
        if proc_idx == 0 and probe_file is not None:
            try:
                probe_file.unlink(missing_ok=True)
            except OSError:
                pass
        if proc_idx == 0 and peers_acked_summary:
            kv_delete = getattr(client, "key_value_delete", None)
            if callable(kv_delete):
                for _k in (vis_dir, f"{_CACHE_SCOPE_KV}/nonce"):
                    if _k:
                        try:
                            kv_delete(_k)
                        except Exception:                  # noqa: BLE001
                            pass


def _detect_cache_writer(cache_path: Path, proc_idx: int, n_proc: int,
                         client) -> tuple[bool, bool]:
    """Detect whether ``cache_path`` is shared across nodes or node-local.

    Returns ``(is_cache_writer, is_node_local)``.
    """
    is_writer, node_local, _writer_rank = _detect_cache_writer_info(
        cache_path, proc_idx, n_proc, client)
    return is_writer, node_local


def _install_rank_invariant_cpu_key() -> None:
    """Give an XLA:CPU program the rank-invariant cache key JAX gives a GPU one.

    ``jax._src.cache_key`` hashes two process-local things into a CPU key: the
    device assignment, which it strips on GPU only, and the client's serialized
    topology, which on CPU starts with this process's own devices. At P4 no key
    of ranks 1-3 matched rank 0's, the only writer, so the peers compiled every
    program on every run. The patch strips the assignment on every platform (a
    no-op on GPU) and hashes the CPU topology from its target machine on, the
    triple, CPU and features that decide whether an executable loads here. A
    peer binds an entry to its own devices (``get_executable_and_time``'s
    ``executable_devices``), as on GPU. A GPU topology is hashed as before.
    """
    from jax._src import cache_key as _ck
    from jax._src.lib import xla_client

    if getattr(_ck, "_lorrax_cpu_key_installed", False):
        return
    hash_options = _ck._hash_serialized_compile_options
    hash_accelerators = _ck._hash_accelerator_config

    def _options(hash_obj, compile_options, strip_device_assignment=False):
        return hash_options(hash_obj, compile_options, strip_device_assignment=True)

    def _accelerators(hash_obj, devices):
        if devices.flat[0].platform != "cpu":
            return hash_accelerators(hash_obj, devices)
        hash_obj.update(_cpu_target_machine(
            xla_client.get_topology_for_devices(list(devices.flat)).serialize()))

    _ck._hash_serialized_compile_options = _options
    _ck._hash_accelerator_config = _accelerators
    _ck._lorrax_cpu_key_installed = True


def _cpu_target_machine(topology: bytes) -> bytes:
    """CPU target bytes without process-local device records.

    XLA 0.12 wraps CpuTopologyProto in PjRtTopologyDescriptionProto field 9
    (Any, value field 2). Authenticate its CPU name and type URL before
    removing CpuTopologyProto field 1; preserve every other field verbatim.
    Source: XLA d8679698, xla/pjrt/proto/topology_description.proto and
    xla/pjrt/plugin/xla_cpu/cpu_topology{,_description}.{proto,cc}.
    Legacy raw CPU protos remain supported. Unknown/malformed bytes retain
    JAX's original key rather than guessing a shared executable identity.
    """
    def varint(data, i):
        value = 0
        for shift in range(0, 70, 7):
            b, i = data[i], i + 1
            if shift == 63 and b > 1:
                raise ValueError('invalid protobuf varint')
            value |= (b & 0x7f) << shift
            if not b & 0x80:
                return value, i
        raise ValueError('invalid protobuf varint')

    def fields(data):
        out, i = [], 0
        while i < len(data):
            start = i
            key, i = varint(data, i)
            tag, wire, key_end = key >> 3, key & 7, i
            if not tag:
                raise ValueError('invalid protobuf field')
            payload = None
            if wire == 2:
                size, i = varint(data, i)
                end, payload = i + size, data[i:i + size]
            elif wire == 0:
                _, end = varint(data, i)
            elif wire in (1, 5):
                end = i + (8 if wire == 1 else 4)
            else:
                raise ValueError('unsupported protobuf wire type')
            if end > len(data):
                raise ValueError('truncated protobuf field')
            out.append((tag, wire, start, key_end, end, payload))
            i = end
        return out

    def one(rows, tag):
        found = [r for r in rows if r[0] == tag]
        if len(found) != 1 or found[0][1] != 2:
            raise ValueError('missing/duplicate protobuf message')
        return found[0]

    def replace(data, row, payload):
        size, encoded = len(payload), bytearray()
        while size > 0x7f:
            encoded.append((size & 0x7f) | 0x80)
            size >>= 7
        encoded.append(size)
        return data[:row[3]] + bytes(encoded) + payload + data[row[4]:]

    def target(data):
        rows = fields(data)
        fields(one(rows, 5)[5])       # CPU TargetMachineOptionsProto
        if any(r[1] != 2 for r in rows if r[0] == 1):
            raise ValueError('invalid CPU device record')
        for row in rows:
            if row[0] == 1:
                fields(row[5])
        return b''.join(data[r[2]:r[4]] for r in rows if r[0] != 1)

    try:
        if topology[:1] == b'\x0a':     # legacy raw CpuTopologyProto
            return target(topology)
        outer = fields(topology)
        if one(outer, 2)[5] != b'cpu':
            return topology
        packed = one(outer, 9)
        inner = fields(packed[5])
        if one(inner, 1)[5] != b'type.googleapis.com/xla.CpuTopologyProto':
            return topology
        value = one(inner, 2)
        return replace(topology, packed,
                       replace(packed[5], value, target(value[5])))
    except (IndexError, ValueError):
        return topology


_COMPILE_ENTRY_POINT = "backend_compile_and_load"
#: The ``jax._src.compiler`` entry point every compile request goes through,
#: before the persistent-cache lookup.
_COMPILE_REQUEST_POINT = "compile_or_get_cached"


def _module_sym_name(module) -> str:
    """Cheaply read a StableHLO module's ``sym_name`` without serializing MLIR."""
    operation = getattr(module, "operation", None)
    if operation is not None:
        try:
            attr = operation.attributes["sym_name"]
            return str(getattr(attr, "value", attr)).strip('"')
        except Exception:                                  # noqa: BLE001
            pass
    return "<unnamed-module>"


class _CompileRequest:
    """Per-thread state of one in-flight ``compile_or_get_cached`` call."""

    __slots__ = (
        "module", "module_name", "occurrence", "cache_key",
        "published", "digest_recorded", "writer_lock_fh", "kv_ready_key",
        "is_ahead", "is_sharded_writer",
    )

    def __init__(self, module, module_name: str, occurrence: int,
                 *, is_ahead: bool = False) -> None:
        self.module = module
        self.module_name = module_name
        self.occurrence = occurrence
        self.cache_key: str | None = None
        self.published = False
        self.digest_recorded = False
        self.writer_lock_fh = None
        self.kv_ready_key: str | None = None
        self.is_ahead = bool(is_ahead)
        self.is_sharded_writer = False


def _shared_kv_writer_rank(req, state=None) -> int:
    """Deterministic cache-writer owner for a shared-FS KV dedup miss.

    Synchronous live compiles always route to rank 0. ``compile_ahead`` batches
    submitted in uniform program order across ranks shard ownership round-robin
    across up to ``SHARDED_AHEAD_WRITERS_MAX`` Node-0 local ranks
    (``node0_ranks[:cap][occurrence % len(ranks)]``) when both atomic
    ``LRUCache.put`` and multi-rank ``_cache_write`` patches are active,
    preventing duplicate compiles without oversubscribing Node 0 at high P.
    """
    s = _STATE if state is None else state
    if (
        req is not None
        and getattr(req, "is_ahead", False)
        and getattr(s, "sharded_ahead_writers", False)
        and len(getattr(s, "node0_ranks", ())) > 1
    ):
        cap = _resolve_sharded_ahead_writers_max()
        ranks = tuple(s.node0_ranks)[:cap]
        if len(ranks) > 1:
            return int(ranks[int(req.occurrence) % len(ranks)])
    return 0


def _compile_module_identity(module) -> tuple[str, str, float]:
    """Return ``(module_name, stable_mlir_sha256, fingerprint_seconds)``.

    This hashes the MLIR handed to the backend when JAX's binary persistent
    cache key is unavailable (cache disabled or pre-cache warmup).  Debug
    locations are excluded so source-path metadata cannot make otherwise
    identical rank programs disagree.
    """
    t0 = time.monotonic()
    operation = getattr(module, "operation", None)
    name = _module_sym_name(module)
    try:
        mlir = operation.get_asm(binary=False, enable_debug_info=False)
    except Exception as exc:                               # noqa: BLE001
        raise CompileAgreementError(
            "GATE cross_rank_compile_agreement: REFUSED before compiling "
            f"module {name!r}: its stable MLIR fingerprint could not be "
            f"computed ({type(exc).__name__}: {exc}).") from exc
    if isinstance(mlir, str):
        mlir = mlir.encode("utf-8")
    digest = hashlib.sha256(canonical_compile_text(bytes(mlir))).hexdigest()
    return name, digest, time.monotonic() - t0


#: Process-local integer attributes that a rank-symmetric program may carry
#: verbatim in its MLIR: the cuBLASMp/cuSolverMp context pointer is emitted as
#: ``ctx_handle = 93965789305168 : i64`` on the distributed GEMM custom call,
#: and it differs on every rank by construction.  Measured 2026-09-04 (claim
#: 704): the Na metal chi0 route lowered the identical GEMM plan on four ranks
#: with four different handles, and the exact-bytes agreement refused it.
#: Replacing only the handle made all four SHA-256 digests identical.
_HANDLE_ATTR_RE = re.compile(rb"\b([A-Za-z_]*handle)\s*=\s*-?\d+")


def canonical_compile_text(mlir: bytes) -> bytes:
    """Return ``mlir`` with process-local handle literals replaced.

    Only attributes whose name ends in ``handle`` are touched, and only
    their integer literal; shapes, layouts, constants and every other
    attribute stay byte-exact, so a genuinely rank-divergent program still
    disagrees.  Pure so the test can pin it without a device.
    """
    return _HANDLE_ATTR_RE.sub(rb"\1=<process-local>", mlir)


def _compile_event_prefix(occurrence: int) -> str:
    """Name one all-rank compile slot by global order, not module name.

    Keying by each module name's local occurrence permits two concurrently
    lowered modules to be approved in opposite orders on different ranks.
    Their later collective executions can then deadlock even though each
    individual fingerprint agreed.  A single global slot turns that ordering
    difference into the same bounded, rank-by-rank refusal as a shape change.
    """
    return f"{_COMPILE_KV_NS}/{int(occurrence)}"


def _decode_compile_record(payload: bytes, rank: int) -> dict:
    try:
        record = json.loads(payload.decode("utf-8"))
    except Exception as exc:                               # noqa: BLE001
        raise CompileAgreementError(
            f"rank {rank} published a malformed compile-agreement record "
            f"({type(exc).__name__}: {exc})") from exc
    if not isinstance(record, dict) or "key" not in record:
        raise CompileAgreementError(
            f"rank {rank} published an incomplete compile-agreement record: "
            f"{record!r}")
    return record


def _format_compile_refusal(module_name, occurrence, reason, records) -> str:
    rank_lines = []
    for rank, record in enumerate(records):
        if record is None:
            rank_lines.append(f"rank {rank}: <not-arrived>")
        else:
            r_id = record.get("rank", rank)
            rank_lines.append(
                f"rank {r_id}: key={record.get('key', '<missing>')} "
                f"module={record.get('module', '<missing>')!r}")
    return (
        "GATE cross_rank_compile_agreement: REFUSED before XLA compilation.\n"
        f"  got: {reason}; module {module_name!r}, compile request "
        f"{occurrence}.\n"
        f"  rank keys: {'; '.join(rank_lines)}.\n"
        "  want: every rank to present the same stable MLIR/HLO key for the "
        "same compile request.\n"
        "  why: a rank-divergent program hangs silently in its next "
        "collective (INVARIANTS 21).\n"
        "  fix: remove rank-conditional shapes/jits or make the emitted "
        "module identical.")


def _publish_compile_record(module_name: str, key: str, occurrence: int,
                            *, state=None, extra: dict | None = None) -> None:
    """Publish this rank's compile-agreement fingerprint under ``occurrence``."""
    from ffi.common.broadcast import publish_rank_record
    s = _STATE if state is None else state
    record = {"rank": s.proc_idx, "module": module_name,
              "occurrence": occurrence, "key": key}
    if extra:
        record.update(extra)
    publish_rank_record(s._compile_client, _compile_event_prefix(occurrence),
                        s.proc_idx, s.n_proc,
                        json.dumps(record, sort_keys=True).encode("utf-8"))


def _publisher_worker(q: "queue.Queue") -> None:
    """Background daemon that publishes warm-hit records without stalling the main thread."""
    while True:
        item = q.get()
        if item is None:
            return
        state, module_name, key, occurrence, extra = item
        try:
            _publish_compile_record(
                module_name, key, occurrence, state=state, extra=extra,
            )
        except Exception as exc:                           # noqa: BLE001
            _say(
                f"ERROR: rank {state.proc_idx}/{state.n_proc}: failed to publish "
                f"compile-agreement record for {module_name!r} "
                f"(occurrence={occurrence}): {type(exc).__name__}: {exc}"
            )
            with state._compile_event_lock:
                state.publish_errors.append({
                    "rank": state.proc_idx,
                    "module": module_name,
                    "occurrence": occurrence,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            # Best-effort error tombstone so a compiling peer refuses immediately
            # instead of blocking forever waiting for this rank's key.
            try:
                _publish_compile_record(
                    module_name,
                    f"publish-error:{type(exc).__name__}:{exc}",
                    occurrence,
                    state=state,
                )
            except Exception as exc2:                      # noqa: BLE001
                _say(
                    f"ERROR: rank {state.proc_idx}/{state.n_proc}: failed to publish "
                    f"error tombstone for {module_name!r} "
                    f"(occurrence={occurrence}): {type(exc2).__name__}: {exc2}"
                )
        finally:
            with state._compile_event_lock:
                state._pending_pub_occs.discard(int(occurrence))


def _enqueue_compile_record(module_name: str, key: str, occurrence: int,
                            *, extra: dict | None = None) -> None:
    """Non-blocking background KV publish for warm cache hits.

    Avoids synchronous gRPC latency on the main thread when all ranks hit,
    while still populating the coordination key so any peer that misses on
    ``occurrence`` never deadlocks waiting for this rank's record.
    """
    s = _STATE
    with s._compile_event_lock:
        if s._publish_queue is None:
            q: queue.Queue = queue.Queue()
            t = threading.Thread(
                target=_publisher_worker, args=(q,),
                name="lorrax-compile-publish", daemon=True)
            t.start()
            s._publish_queue = q
            s._publish_thread = t
        s._pending_pub_occs.add(int(occurrence))
        s._publish_queue.put_nowait((s, module_name, key, occurrence, extra))


def _check_compile_record(module_name: str, key: str, occurrence: int) -> None:
    """A rank about to compile: refuse by name if any rank's record differs.

    Rank 0 reads every rank's record for this request (they all publish on miss;
    when peer warm-hit skip is active, Rank 0 first checks a non-0 anchor rank
    so an asymmetric Rank-0 miss verifies match immediately without hanging on
    peers that hit and skipped publish, and key divergence fails fast instead of
    timing out).  A peer reads rank 0's record.
    """
    from ffi.common.broadcast import collect_rank_records, wait_for_key
    s = _STATE
    prefix = _compile_event_prefix(occurrence)
    timeout_s = s.compile_agreement_timeout_s
    t0 = time.monotonic()
    reason = ""
    try:
        if s.proc_idx == 0:
            skip_active = _peer_warm_skip_policy_active(s)
            peer_anchors = sorted(r for r in _warm_publish_anchor_ranks(s) if r != 0)
            if skip_active and peer_anchors:
                anchor_recs: list[dict] = []
                any_diverged = False
                any_hit = False
                for peer_rank in peer_anchors:
                    peer_payload = wait_for_key(
                        s._compile_client, f"{prefix}/rank/{peer_rank}", _timeout_ms(timeout_s),
                        what=f"anchor rank {peer_rank}'s record of the {module_name} compile request "
                             f"(occurrence={occurrence} rank={s.proc_idx})",
                    )
                    peer_rec = _decode_compile_record(peer_payload, peer_rank)
                    anchor_recs.append(peer_rec)
                    if peer_rec.get("key") != key or peer_rec.get("module") != module_name:
                        any_diverged = True
                        break
                    if peer_rec.get("hit"):
                        any_hit = True
                if any_diverged or any_hit:
                    # Either an anchor diverged (fail fast immediately) or at least
                    # one anchor warm-hit the exact same (module, key) so non-anchor
                    # peers may have skipped KV publish (warm_digest checks all ranks
                    # at compile_receipt).
                    records = anchor_recs
                else:
                    # Every anchor missed (true cold compile across the job): every
                    # rank published its miss record, so verify all P ranks.
                    payloads = collect_rank_records(
                        s._compile_client, prefix, s.n_proc, _timeout_ms(timeout_s),
                        what=f"every rank's record of the {module_name} compile request "
                             f"(occurrence={occurrence} rank={s.proc_idx})")
                    records = [_decode_compile_record(payload, rank)
                               for rank, payload in enumerate(payloads)]
            else:
                payloads = collect_rank_records(
                    s._compile_client, prefix, s.n_proc, _timeout_ms(timeout_s),
                    what=f"every rank's record of the {module_name} compile request "
                         f"(occurrence={occurrence} rank={s.proc_idx})")
                records = [_decode_compile_record(payload, rank)
                           for rank, payload in enumerate(payloads)]
        else:
            # An early peer may wait nearly a whole deadline for rank 0, so a
            # finite deadline is doubled with a handoff allowance.
            peer_wait_s = 2.0 * timeout_s + min(2.0, max(0.1, timeout_s * 0.1)) if timeout_s > 0 else 0.0
            payload = wait_for_key(
                s._compile_client, f"{prefix}/rank/0", _timeout_ms(peer_wait_s),
                what=f"rank 0's record of the {module_name} compile request "
                     f"(occurrence={occurrence} rank={s.proc_idx})")
            records = [_decode_compile_record(payload, 0)]
    except CompileAgreementError:
        raise
    except Exception as exc:                               # noqa: BLE001
        records, reason = [], (f"a rank's record did not arrive within the "
                               f"deadline ({type(exc).__name__}: {exc})")
    s.compile_agreement_checks += 1
    s.compile_agreement_secs += time.monotonic() - t0
    if not reason and any(r.get("key") != key or r.get("module") != module_name
                          for r in records):
        reason = "ranks published different stable MLIR/HLO keys"
    if reason:
        raise CompileAgreementError(
            _format_compile_refusal(module_name, occurrence, reason, records))


def _configure_compile_agreement() -> None:
    """Resolve the default-on agreement once, after JAX coordination setup."""
    s = _STATE
    if s.compile_agreement_configured:
        return
    s.compile_agreement_configured = True
    try:
        import jax
        s.n_proc = int(jax.process_count())
        s.proc_idx = int(jax.process_index())
    except Exception:                                      # noqa: BLE001
        s.n_proc = 1
        s.proc_idx = 0

    if s.n_proc <= 1:
        s.compile_agreement_reason = "no-op: process_count=1"
        if s.proc_idx == 0:
            _say("cross-rank compile agreement no-op: process_count=1.")
        return


    # One ``jit__multi_slice`` program on every rank before the mesh warm-up
    # compiles it; otherwise the agreement below refuses JAX's own slicer.
    _install_shard_slice_patch()
    from jax._src import distributed as _dist
    client = _dist.global_state.client
    if client is None:
        s.compile_agreement_reason = (
            "no-op: jax.distributed coordination client is not initialized")
        if s.proc_idx == 0:
            _say("cross-rank compile agreement no-op: jax.distributed "
                 "coordination client is not initialized.")
        return

    timeout_s = _resolve_compile_agreement_timeout_s()
    s._compile_client = client
    s.compile_agreement_timeout_s = timeout_s
    s.compile_agreement_enabled = True
    s.compile_agreement_reason = "enabled"
    if s.proc_idx == 0:
        _debug_say(
            "cross-rank compile agreement enabled before backend compile "
            f"with {_deadline_text(timeout_s)}.")


def install_compile_agreement() -> None:
    """Install the compile counter and default-on all-rank module refusal.

    The runtime calls this after ``jax.distributed.initialize`` and before
    mesh warmup.  Direct library/test paths are safe: P=1 or an absent
    coordination client makes agreement an announced no-op, while the
    compile counter remains useful.
    """
    _configure_compile_agreement()
    _install_compile_counter()
    _install_device_fit_gate()


def _install_device_fit_gate() -> None:
    """Refuse a module larger than the device before its first execution.

    GATE xla_rematerialization (``runtime.aot_memory.refuse_over_device``).
    XLA's rematerialization pass is off (``runtime.disable_xla_rematerialization``),
    so nothing shrinks a module that does not fit; it would fail at its first
    allocation.  The check runs when jax builds the module's executor
    (``pxla.ExecuteReplicated``), which it does lazily on the first call of a
    compiled module, on every path (jit dispatch and AOT ``Compiled``), before
    any of the module's buffers exist.  It does not run at compile: planners
    compile larger candidates on purpose to read their figures and then
    shrink (``runtime.aot_memory.check_chunk``), and a candidate that never
    runs must not refuse.

    The wrap is signature-checked at install, like the other ``jax._src``
    patches here: when ``ExecuteReplicated`` is absent or its ``__init__`` does
    not start ``(self, xla_executable, name, backend)``, the install refuses at
    P > 1 (:class:`_JaxSurfaceUnsupported`) and is skipped with one stderr
    notice at P = 1.  A check that cannot read a module's figures lets it run,
    with the same notice; only :class:`ModuleDoesNotFit` propagates.
    """
    import inspect
    from jax._src.interpreters import pxla
    from runtime.aot_memory import ModuleDoesNotFit, refuse_over_device

    if getattr(pxla, "_lorrax_device_fit_gate_installed", False):
        return
    cls = getattr(pxla, "ExecuteReplicated", None)
    head = ("self", "xla_executable", "name", "backend")
    try:
        params = tuple(inspect.signature(cls.__init__).parameters)[:4]
    except Exception:                                      # noqa: BLE001
        params = None
    if cls is None or params != head:
        # A changed private surface is never mis-wrapped.
        msg = (f"jax {_jax_generation()}: pxla.ExecuteReplicated.__init__ is "
               f"{'absent' if cls is None else f'{params!r}'}, not {head!r}; "
               f"GATE xla_rematerialization is NOT armed (a module larger than "
               f"the device fails at allocation instead).")
        if _STATE.n_proc > 1:
            raise _JaxSurfaceUnsupported(msg)
        _fit_gate_notice(msg)
        return
    _orig_init = cls.__init__

    @functools.wraps(_orig_init)
    def _gated_init(self, xla_executable, name, backend, *args, **kwargs):
        try:
            refuse_over_device(xla_executable, str(name),
                               str(getattr(backend, "platform", "")))
        except ModuleDoesNotFit:
            raise
        except Exception as exc:                           # noqa: BLE001
            _fit_gate_notice(
                f"the device-fit check could not read module {name!r} "
                f"({type(exc).__name__}: {exc}); it runs unchecked.")
        _orig_init(self, xla_executable, name, backend, *args, **kwargs)

    cls.__init__ = _gated_init
    pxla._lorrax_device_fit_gate_installed = True


_FIT_GATE_SAID = False


def _fit_gate_notice(msg: str) -> None:
    """One stderr line per process, rank 0 only, when the fit gate stands down."""
    global _FIT_GATE_SAID
    if _FIT_GATE_SAID:
        return
    _FIT_GATE_SAID = True
    if _STATE.proc_idx == 0:
        print(f"  [compile-cache] jax-compat: {msg}", file=sys.stderr,
              flush=True)


@functools.lru_cache(maxsize=1)
def _cpu_malloc_functions():
    """The glibc free-heap census and page release, or None on another libc."""
    import ctypes
    libc = ctypes.CDLL(None)
    if not hasattr(libc, "gnu_get_libc_version"):
        return None

    class Mallinfo2(ctypes.Structure):
        # glibc malloc.h: size_t fields, including free bytes inside arenas.
        _fields_ = [(name, ctypes.c_size_t) for name in (
            "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks",
            "fsmblks", "uordblks", "fordblks", "keepcost")]

    info, trim = libc.mallinfo2, libc.malloc_trim
    info.argtypes, info.restype = [], Mallinfo2
    trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
    return info, trim


def _cpu_compile_rss() -> int:
    """Resident host bytes, sampled only at real CPU compile boundaries."""
    with open("/proc/self/statm") as stream:
        return int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _cpu_compile_heap(backend, *, after=False) -> None:
    """Release large freed XLA compiler heaps (CPU & GPU); retain live executables.

    At P121 a cold 1 MiB all-to-all compile left 139 MiB of free glibc
    arena pages per rank; on GPU cold runs XLA:GPU / LLVM / PTX compilation
    leaves 2.5-3.5 GB/rank of fragmented glibc arena pages.  Trimming with
    executables/inputs live releases those pages back to the OS with exact
    output and unchanged warm latency.  Reuse the runtime's allocator opt-out
    and trim threshold (128 MiB).  Both RSS growth and free heap must reach
    that threshold.  The RSS watermark spans compiles, so smaller cold
    compiles can accumulate, while a tiny compile after an earlier trim does
    not repeatedly scan the heap.  This hook runs ONLY around real XLA
    compiles (``backend_compile_and_load``), never on persistent cache hits.
    """
    del backend
    import runtime
    policy = runtime._MALLOC_TUNE
    if not policy.get("applied"):
        return
    try:
        trim_mb = int(policy["trim_mb"])
        if trim_mb < 0:  # a caller-disabled automatic trim threshold
            return
        threshold = trim_mb * 1024 * 1024
        with _STATE._compile_event_lock:
            resident = _cpu_compile_rss()
            if not after:
                _STATE.cpu_heap_rss = (resident if _STATE.cpu_heap_rss is None
                                      else min(_STATE.cpu_heap_rss, resident))
                return
            if (_STATE.cpu_heap_rss is None
                    or resident - _STATE.cpu_heap_rss < threshold):
                return
            functions = _cpu_malloc_functions()
            if functions is None or functions[0]().fordblks < threshold:
                return
            started = time.monotonic()
            functions[1](0)
            remaining = _cpu_compile_rss()
            _STATE.cpu_heap_rss = remaining
            _STATE.cpu_heap_trims += 1
            _STATE.cpu_heap_trim_bytes += max(0, resident - remaining)
            _STATE.cpu_heap_trim_secs += time.monotonic() - started
    except (AttributeError, OSError, TypeError, ValueError):
        # Optional glibc/Linux reclamation must not change compile semantics.
        return


def _install_compile_counter() -> None:
    """Count real XLA compiles and run the compile agreement around them.

    ``compile_or_get_cached`` is every compile request (the persistent-cache
    lookup included) and ``backend_compile_and_load`` every real compile;
    both are module attributes of ``jax._src.compiler`` on the supported
    0.12 wheel. A request publishes this rank's fingerprint under its
    global request number; a real compile checks the other ranks' records
    (:func:`_check_compile_record`). The request number is taken under one
    lock in request order on the main thread, or is the slot
    :func:`compile_ahead` reserved there for a helper thread, so request
    numbers agree across ranks that request the same programs in the same
    order (INVARIANTS 21, 25). The lock does not cover the backend compile:
    helper threads compile beside the main thread. A :func:`compile_ahead`
    program is compiled by whichever thread requests it first, its helper or
    its live call, under the number reserved at the ahead call; JAX's compile
    memo (``pxla._cached_compilation``) holds the other until it is done.
    Which thread wins depends on timing, but the count of numbers does not,
    so the numbers stay rank-symmetric.

    Raises :class:`_JaxSurfaceUnsupported` when an entry point is absent, so
    the caller reports the storm telemetry OFF instead of a confident 0.
    """
    from jax._src import compiler as _compiler

    if getattr(_compiler, "_lorrax_compile_counter_installed", False):
        return
    for name in (_COMPILE_ENTRY_POINT, _COMPILE_REQUEST_POINT):
        if getattr(_compiler, name, None) is None:
            raise _JaxSurfaceUnsupported(
                f"jax._src.compiler has no {name} on this jax "
                f"({_jax_generation()}): no entry point to count real XLA "
                f"compiles at (jax 0.5.3 spelled it backend_compile; that "
                f"line was dropped with the move to jax 0.7.0).")
    _orig = getattr(_compiler, _COMPILE_ENTRY_POINT)
    _orig_request = getattr(_compiler, _COMPILE_REQUEST_POINT)

    @functools.wraps(_orig_request)
    def _requested(*args, **kwargs):
        s = _STATE
        if not (s.compile_agreement_enabled or s._pool is not None
                or (s.enabled and s.n_proc > 1)):
            return _orig_request(*args, **kwargs)
        module = args[1] if len(args) > 1 else kwargs.get("computation")
        with s._compile_event_lock:
            ahead = s._ahead.get(id(module))
            if ahead is not None and ahead.module is not module:
                ahead = None
            taken = ahead is not None and ahead.claimed
            if ahead is not None:
                ahead.claimed = True
        if taken:
            # Another thread is compiling this compile_ahead program under its
            # reserved number; JAX's compile memo normally holds this caller
            # before it gets here.
            return ahead.executable.result()
        module_name = _module_sym_name(module)
        if s.compile_agreement_enabled:
            from common.collectives import in_rank_local_io
            if in_rank_local_io():
                raise CompileAgreementError(
                    f"GATE rank_local_io_jax_compile: rank {s.proc_idx} attempted "
                    f"JAX compilation ({module_name}) inside a rank-0-only I/O "
                    "callback (rank0_read / rank0_transaction). Peer ranks do not "
                    "enter the callback, so compiling here deadlocks against "
                    "cross-rank compile agreement (or shifts _compile_sequence). "
                    "Fix: keep rank0_read / rank0_transaction callbacks pure "
                    "host/NumPy and convert to JAX arrays collectively after it "
                    "returns."
                )
        with s._compile_event_lock:
            if ahead is None:
                occurrence = s._compile_sequence
                s._compile_sequence += 1
                s._inflight_occs.add(int(occurrence))
            else:
                # A compile_ahead program, compiled by its helper or by its live
                # call if that came first: either way the number reserved at
                # the ahead call on every rank, never a new one, so the count
                # does not depend on which thread won.
                occurrence = ahead.slot
        req = _CompileRequest(module, module_name, occurrence, is_ahead=(ahead is not None))
        local = s._compile_local
        local.current = req
        succeeded = False
        try:
            executable = _orig_request(*args, **kwargs)
            succeeded = True
        except BaseException as exc:
            if ahead is not None:
                ahead.executable.set_exception(exc)
            raise
        finally:
            _release_writer_lock(req)
            _publish_kv_cache_ready(req, succeeded)
            if succeeded and not req.digest_recorded and req.cache_key is not None:
                req.digest_recorded = True
                _record_warm_hit_digest(
                    s, req.occurrence, req.module_name, f"ck:{req.cache_key}")
            if (s.compile_agreement_enabled and not req.published
                    and req.cache_key is not None):
                req.published = True
                if not _should_skip_peer_warm_publish(s):
                    _enqueue_compile_record(
                        req.module_name, f"ck:{req.cache_key}", req.occurrence)
            if ahead is None:
                with s._compile_event_lock:
                    s._inflight_occs.discard(int(occurrence))
            local.current = None
        if ahead is not None:
            ahead.executable.set_result(executable)
        return executable

    @functools.wraps(_orig)
    def _counting(*args, **kwargs):
        req = getattr(_STATE._compile_local, "current", None)
        if _STATE.compile_agreement_enabled and req is not None:
            if req.cache_key is not None:
                key = f"ck:{req.cache_key}"
            else:
                name, key, fingerprint_secs = _compile_module_identity(req.module)
                req.module_name = name
                with _STATE._compile_event_lock:
                    _STATE.compile_fingerprint_secs += fingerprint_secs
            if not req.published:
                _publish_compile_record(req.module_name, key, req.occurrence)
                req.published = True
            _check_compile_record(req.module_name, key, req.occurrence)
        backend = args[0] if args else kwargs.get("backend")
        _cpu_compile_heap(backend)
        t0 = time.monotonic()
        try:
            return _orig(*args, **kwargs)
        finally:
            _cpu_compile_heap(backend, after=True)
            dt = time.monotonic() - t0
            mod_name = (
                req.module_name
                if req is not None
                else (_module_sym_name(args[1]) if len(args) > 1 else "<unnamed-module>")
            )
            with _STATE._compile_event_lock:
                _STATE.compiles += 1
                _STATE.compile_secs += dt
                if req is not None and getattr(req, "is_sharded_writer", False):
                    _STATE.sharded_writes += 1
                if threading.current_thread() is threading.main_thread():
                    _STATE.fg_compile_secs += dt
                entry = _STATE.window_miss_modules.get(mod_name)
                if entry is None:
                    _STATE.window_miss_modules[mod_name] = [1, dt]
                else:
                    entry[0] += 1
                    entry[1] += dt

    setattr(_compiler, _COMPILE_REQUEST_POINT, _requested)
    setattr(_compiler, _COMPILE_ENTRY_POINT, _counting)
    _compiler._lorrax_compile_counter_installed = True


#: Helper threads per process for :func:`compile_ahead`, at most.  Capped at 4
#: and further divided by the local rank count per node so a 4-rank GPU node
#: stays within <= 16 concurrent LLVM compiles (<= 4/rank) instead of launching
#: 32 simultaneous compiles and blowing host RSS to 4.3-5.7 GB/rank.
COMPILE_THREADS_MAX = 4

#: Helper threads when this process is the sole shared-FS cache writer at P > 1
#: with KV compile-agreement dedup active. Capped at 4 (and ``cores - 1``) so
#: helper threads plus the main thread never oversubscribe LLVM on 7-core
#: Frontier ranks (``min(4, max(1, cores - 1))``).
COMPILE_THREADS_SOLE_WRITER_MAX = 4

_LOCAL_RANK_ENV_VARS = (
    "SLURM_NTASKS_PER_NODE",
    "SLURM_TASKS_PER_NODE",
    "OMPI_COMM_WORLD_LOCAL_SIZE",
    "PMI_LOCAL_SIZE",
    "MPI_LOCALNRANKS",
    "PALS_LOCAL_SIZE",
)


def _parse_positive_leading_int(raw: str | None) -> int | None:
    if not raw:
        return None
    m = re.match(r"^\s*(\d+)", str(raw))
    if not m:
        return None
    val = int(m.group(1))
    return val if val >= 1 else None


def _local_ranks_for_compile_pool(cores: int) -> int:
    """Best-effort local rank count sharing this node for compile-pool sizing."""
    for key in _LOCAL_RANK_ENV_VARS:
        val = _parse_positive_leading_int(os.environ.get(key))
        if val is not None:
            return val
    n_proc = max(1, int(_STATE.n_proc))
    if n_proc <= 1:
        return 1
    if _is_single_node_job(n_proc):
        return n_proc
    try:
        aff = len(os.sched_getaffinity(0))
        total = os.cpu_count() or 0
        if aff > 0 and total > aff:
            return max(1, min(n_proc, total // aff))
    except Exception:                                      # noqa: BLE001
        pass
    return max(1, min(n_proc, max(1, int(cores))))


def _affinity_is_unbound_for_local_ranks(local_ranks: int) -> bool:
    """True when ``sched_getaffinity(0)`` overlaps across sibling local ranks.

    Under Slurm per-rank CPU binding (e.g. Frontier ``-c 7`` on a 64-core /
    128-HT node), ``_physical_cores_in_affinity()`` is already per-rank (7), so
    dividing again by ``local_ranks`` (8) would collapse to ``7 // 8 == 0 -> 1``.
    Divide only when ``len(sched_getaffinity(0)) * local_ranks > os.cpu_count()``,
    mirroring ``minimax.uniform_rule.physical_blas_threads``.
    """
    if int(local_ranks) <= 1:
        return False
    try:
        log_aff = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return True
    node_log = max(log_aff, int(os.cpu_count() or 1))
    return (log_aff * int(local_ranks)) > node_log


def _compile_pool_workers() -> int:
    """Bounded per-process helper thread count for :func:`compile_ahead`.

    * On an unbound node-wide affinity mask, divides physical cores by
      ``local_ranks`` before capping at ``COMPILE_THREADS_MAX`` (4).
    * On a Slurm per-rank-bound mask (e.g. Frontier ``-c 7``), uses the rank's
      dedicated cores directly without double-dividing by ``local_ranks``.
    * For a shared-FS KV sole writer at ``P > 1``, caps at
      ``min(COMPILE_THREADS_SOLE_WRITER_MAX, max(1, cores - 1))`` so helpers
      plus the main thread never thrash LLVM across pinned cores.
    """
    try:
        from runtime import _physical_cores_in_affinity
        cores = _physical_cores_in_affinity() or 1
    except Exception:                                      # noqa: BLE001
        try:
            cores = max(1, len(os.sched_getaffinity(0)) // 2)
        except Exception:                                  # noqa: BLE001
            cores = max(1, (os.cpu_count() or 2) // 2)
    s = _STATE
    is_shared_kv_active = (
        s.enabled
        and int(s.n_proc) > 1
        and not s.node_local
        and s.compile_agreement_enabled
        and s._compile_client is not None
    )
    active_sharded_writers: tuple[int, ...] = ()
    if (
        is_shared_kv_active
        and getattr(s, "sharded_ahead_writers", False)
        and len(getattr(s, "node0_ranks", ())) > 1
    ):
        active_sharded_writers = tuple(s.node0_ranks)[:_resolve_sharded_ahead_writers_max()]
    is_sharded_writer_rank = (
        len(active_sharded_writers) > 1
        and int(s.proc_idx) in active_sharded_writers
    )
    if is_shared_kv_active and (s.is_cache_writer or is_sharded_writer_rank):
        base_cap = int(COMPILE_THREADS_SOLE_WRITER_MAX)
        if is_sharded_writer_rank and int(s.n_proc) >= 256:
            base_cap = min(base_cap, 2)
        return max(1, min(base_cap, max(1, int(cores) - 1)))
    local_ranks = _local_ranks_for_compile_pool(cores)
    if _affinity_is_unbound_for_local_ranks(local_ranks):
        per_rank_cores = max(1, int(cores) // int(local_ranks))
    else:
        per_rank_cores = int(cores)
    return max(1, min(int(COMPILE_THREADS_MAX), per_rank_cores))


def _pool() -> ThreadPoolExecutor:
    s = _STATE
    if s._pool is None:
        s._pool = ThreadPoolExecutor(max_workers=_compile_pool_workers(),
                                     thread_name_prefix="lorrax-compile")
    return s._pool


class _Ahead:
    """One :func:`compile_ahead` program: its module, the request number
    reserved for it, whether a thread has claimed its compile, and the Future
    of the executable that compile returns."""

    __slots__ = ("module", "slot", "claimed", "executable")

    def __init__(self, module, slot):
        self.module, self.slot, self.claimed, self.executable = module, slot, False, Future()


class _LazyContextCompiledProxy:
    """Thin proxy around a JAX ``Compiled`` executable that lazily ensures recorded
    ``distrib_la`` provider contexts ONCE on first ``__call__``.

    Transparently forwards ``.memory_analysis()`` and every other attribute to
    the underlying ``Compiled`` without instantiating cuSOLVERMp contexts until
    the executable actually runs.
    """

    __slots__ = ("_compiled", "_contexts", "_ensured", "_lock")

    def __init__(self, compiled, contexts: tuple) -> None:
        self._compiled = compiled
        self._contexts = tuple(contexts)
        self._ensured = False
        self._lock = threading.Lock()

    def _ensure_once(self) -> None:
        if self._ensured:
            return
        with self._lock:
            if self._ensured:
                return
            import distrib_la as _dla
            ensure_fn = getattr(_dla, "ensure_traced_contexts", None)
            if callable(ensure_fn):
                ensure_fn(self._contexts)
            self._ensured = True

    def __call__(self, *args, **kwargs):
        self._ensure_once()
        return self._compiled(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._compiled, name)

    def __repr__(self) -> str:
        return f"_LazyContextCompiledProxy({self._compiled!r}, contexts={len(self._contexts)})"


def _compile_in_slot(lowered, entry, recorded_contexts: tuple = ()):
    s = _STATE
    try:
        compiled = lowered.compile()
        if recorded_contexts:
            return _LazyContextCompiledProxy(compiled, recorded_contexts)
        return compiled
    finally:
        # The lowering now holds the executable for every later live call.
        with s._compile_event_lock:
            if s._ahead.get(id(entry.module)) is entry:
                del s._ahead[id(entry.module)]
            s._inflight_occs.discard(int(entry.slot))
        if not entry.executable.done():
            # Nobody claimed it: the lowering already held an executable (on
            # every rank alike), so no request was made and nobody waits.
            entry.executable.set_exception(RuntimeError("compiled before its ahead call"))


def compile_ahead(program, *args) -> Future:
    """Compile ``program.lower(*args)`` on a helper thread; return the Future of its ``Compiled``.

    For a stage owner that knows a program's avals before its first call
    (``program`` a ``jax.jit``, ``args`` arrays or ``jax.ShapeDtypeStruct``
    with the live call's shardings). The lowering runs HERE, on the calling
    thread in program order, so every rank lowers the same module at the same
    request number, and that number is reserved now for the helper (INVARIANTS
    21, 25); only XLA's backend compile, which releases the GIL, leaves the
    thread. The live call, through the Future or through the jit, finds the
    executable on its lowering (``MeshComputation.compile`` memoizes it) or
    waits in JAX's compile memo for the helper's compile; if it reaches the
    compile first it compiles under the reserved number and the helper takes
    its executable (:func:`_install_compile_counter`). Either way the program
    compiles once and takes one request number on every rank. If the
    lowered module differs from the live call's, the live call compiles it
    again: an ahead call must pass the live call's avals and shardings. A
    refusal raised by the compile (the agreement, a module over the device)
    surfaces at ``.result()`` or at the live call, on the calling thread.
    Helper threads never dispatch an executable.
    """
    from common.collectives import in_rank_local_io
    s = _STATE
    if in_rank_local_io():
        raise CompileAgreementError(
            f"GATE rank_local_io_jax_compile: rank {s.proc_idx} attempted "
            "compile_ahead inside a rank-0-only I/O callback "
            "(rank0_read / rank0_transaction). Peer ranks do not enter the "
            "callback, so reserving a compile slot or spawning a compile "
            "helper thread here deadlocks against cross-rank compile "
            "agreement (or shifts _compile_sequence). Fix: keep rank0_read / "
            "rank0_transaction callbacks pure host/NumPy and call "
            "compile_ahead collectively after it returns."
        )
    recorded_contexts: tuple = ()
    try:
        import distrib_la as _dla
        rec = getattr(_dla, "record_traced_contexts", None)
    except Exception:                                      # noqa: BLE001
        rec = None
    if callable(rec):
        with rec() as _recorded:
            lowered = program.lower(*args)
        if _recorded:
            recorded_contexts = tuple(_recorded)
    else:
        lowered = program.lower(*args)
    compiler_ir = getattr(lowered, "compiler_ir", None)
    module = None
    if callable(compiler_ir):
        try:
            module = compiler_ir("stablehlo")       # the object JAX compiles
        except (TypeError, ValueError):
            module = compiler_ir()
    if module is None:
        fut: Future = Future()
        try:
            compiled = lowered.compile()
            if recorded_contexts:
                compiled = _LazyContextCompiledProxy(compiled, recorded_contexts)
            fut.set_result(compiled)
        except Exception as exc:                           # noqa: BLE001
            fut.set_exception(exc)
        return fut
    with s._compile_event_lock:
        # A number is reserved on every call, so the count does not depend on
        # whether an earlier ahead compile of this module has finished.
        entry = _Ahead(module, s._compile_sequence)
        s._compile_sequence += 1
        s._inflight_occs.add(int(entry.slot))
        if s._ahead.get(id(module)) is None:
            s._ahead[id(module)] = entry
    return _pool().submit(_compile_in_slot, lowered, entry, recorded_contexts)


def _ahead_arg_key(arg):
    """Hashable structural signature of a ``compile_ahead_once`` argument."""
    shape = getattr(arg, "shape", None)
    dtype = getattr(arg, "dtype", None)
    if shape is not None and dtype is not None:
        return (tuple(int(d) for d in shape), str(dtype), getattr(arg, "sharding", None))
    return (type(arg), arg)


def clear_compile_ahead_once() -> None:
    """Clear cached :func:`compile_ahead_once` futures (e.g. between driver stages)."""
    with _STATE._compile_event_lock:
        _STATE._ahead_once.clear()


def compile_ahead_once(program, *args) -> Future:
    """Idempotent :func:`compile_ahead` deduplicated per ``(program, arg_signatures)``.

    Keyed through a :class:`weakref.WeakKeyDictionary` on ``program`` so a
    garbage-collected program's ``id()`` can never alias a newly allocated
    callable.
    """
    try:
        arg_sig = tuple(_ahead_arg_key(a) for a in args)
        hash(arg_sig)
        weakref.ref(program)
    except TypeError:
        return compile_ahead(program, *args)
    s = _STATE
    with s._compile_event_lock:
        try:
            per_prog = s._ahead_once.get(program)
        except TypeError:
            per_prog = None
            can_cache = False
        else:
            can_cache = True
        if per_prog is not None:
            fut = per_prog.get(arg_sig)
            if fut is not None and not (fut.done() and fut.exception() is not None):
                return fut
    fut = compile_ahead(program, *args)
    if can_cache:
        with s._compile_event_lock:
            try:
                per_prog = s._ahead_once.get(program)
                if per_prog is None:
                    per_prog = {}
                    s._ahead_once[program] = per_prog
                per_prog[arg_sig] = fut
            except TypeError:
                pass
    return fut


def compile_threads() -> int:
    """Helper threads :func:`compile_ahead` uses in this process (0 until its first call)."""
    pool = _STATE._pool
    return 0 if pool is None else int(pool._max_workers)



def _check_cross_rank_hit_divergence(
    label: str, delta_compiles: int, delta_hits: int, emit=None,
    *, delta_sharded_writes: int = 0,
) -> dict | None:
    """Detect and announce cross-rank/cross-node cache hit divergence (best-effort)."""
    s = _STATE
    if s.n_proc <= 1 or not s.enabled or s._compile_client is None:
        return None
    from ffi.common.broadcast import collect_rank_records, publish_rank_record
    s._receipt_seq += 1
    prefix = f"lorrax/compile_receipt/v1/{s._receipt_seq}"
    with s._compile_event_lock:
        active_occs = s._inflight_occs | s._pending_pub_occs
        watermark = (min(active_occs) - 1) if active_occs else (int(s._compile_sequence) - 1)
        warm_digest = _warm_digest_up_to(s, watermark)
    payload = json.dumps({
        "rank": s.proc_idx,
        "compiles": int(delta_compiles),
        "hits": int(delta_hits),
        "writer": int(bool(s.is_cache_writer)),
        "sharded_writes": int(delta_sharded_writes),
        "watermark": int(watermark),
        "warm_digest": warm_digest,
    }, sort_keys=True).encode("utf-8")
    receipt_timeout_ms = max(5_000, min(60_000, 5_000 + 15 * int(s.n_proc)))
    kv_delete = getattr(s._compile_client, "key_value_delete", None)
    recs = None
    try:
        publish_rank_record(s._compile_client, prefix, s.proc_idx, s.n_proc, payload)
        if s.proc_idx != 0:
            return None
        raw = collect_rank_records(
            s._compile_client, prefix, s.n_proc, receipt_timeout_ms,
            what=f"compile-cache receipt stats for {label}")
        recs = [json.loads(r.decode("utf-8")) for r in raw]
    except Exception:                                      # noqa: BLE001
        return None
    finally:
        if s.proc_idx == 0 and callable(kv_delete):
            try:
                kv_delete(prefix)
            except Exception:                              # noqa: BLE001
                pass
    watermarks = [
        int(r["watermark"]) for r in recs
        if "watermark" in r and r["watermark"] is not None
    ]
    if callable(kv_delete):
        if len(watermarks) == len(recs) and watermarks:
            safe_gc_occ = min(watermarks)
            with s._compile_event_lock:
                start_occ = int(s._last_gc_occ) + 1
                if safe_gc_occ >= start_occ:
                    s._last_gc_occ = safe_gc_occ
                for done_occ in [o for o in s._warm_digest_entries if o <= safe_gc_occ]:
                    s._warm_digest_entries.pop(done_occ, None)
            if safe_gc_occ >= start_occ:
                for occ in range(start_occ, safe_gc_occ + 1):
                    try:
                        kv_delete(_compile_event_prefix(occ))
                    except Exception:                      # noqa: BLE001
                        pass
                    try:
                        kv_delete(f"lorrax/compile_cache/written/v1/{occ}")
                    except Exception:                      # noqa: BLE001
                        pass
    hits_list = [int(r["hits"]) for r in recs]
    comp_list = [int(r["compiles"]) for r in recs]
    totals = [h + c for h, c in zip(hits_list, comp_list)]
    request_divergence = len(set(totals)) > 1
    writer_hits = [int(r["hits"]) for r in recs if r.get("writer")]
    follower_eff_hits = [
        int(r["hits"]) + int(r.get("sharded_writes", 0))
        for r in recs if not r.get("writer")
    ]
    warm_digests = [
        r["warm_digest"] for r in recs
        if "warm_digest" in r and r["warm_digest"] is not None
    ]
    # Compare rolling warm digests only when all ranks share the exact same
    # occurrence watermark (zero false positives when compile_ahead threads are
    # still in flight on some ranks at compile_receipt()).
    same_watermark = (len(watermarks) == len(recs) and len(set(watermarks)) == 1)
    digest_divergence = (
        same_watermark and len(warm_digests) == len(recs) and len(set(warm_digests)) > 1
    )
    # Cross-node writer skew (different nodes' cache writers saw different hit counts)
    # or broken peer cache visibility (followers missed what a writer hit) or rolling
    # warm-hit digest divergence across ranks.  Do NOT warn when intra-node followers
    # legitimately hit entries their local writer just wrote, or when a Node-0 rank
    # compiled an entry as the elected sharded ahead writer.
    writer_skew = len(set(writer_hits)) > 1
    follower_underhit = bool(
        writer_hits and follower_eff_hits and min(follower_eff_hits) < max(writer_hits)
    )
    if not (request_divergence or writer_skew or follower_underhit or digest_divergence):
        return None
    n_writers = sum(int(r.get("writer", 0)) for r in recs)
    event = {
        "label": str(label),
        "hits_min": min(hits_list), "hits_max": max(hits_list),
        "compiles_min": min(comp_list), "compiles_max": max(comp_list),
        "node_local": bool(s.node_local),
        "writers": n_writers, "n_proc": int(s.n_proc),
        "warm_digest_mismatch": bool(digest_divergence),
    }
    s.hit_divergence_events.append(event)
    digest_note = ", warm_digest_mismatch=True" if digest_divergence else ""
    (emit or _say)(
        f"WARNING cross-rank cache hit divergence in {label}: "
        f"hits min={event['hits_min']} max={event['hits_max']}, "
        f"real compiles min={event['compiles_min']} max={event['compiles_max']} "
        f"(node_local={s.node_local}, writers={n_writers}/{s.n_proc}{digest_note}).")
    return event


def compile_receipt(label: str, emit=None) -> str:
    """Print this window's compile receipt on rank 0 and start the next window.

    ``<label> compile: real R (S s), cache hits H``: XLA compiles, their
    seconds and persistent-cache hits since the previous receipt.  The SC loop
    prints one per map and each driver one at its end, so a run that is killed
    still reports every finished map.  A map past the second with R > 0
    recompiled something it already had.  (Through JAX 0.9 the line also
    counted host-callback modules, which JAX's cache refused to store; from
    0.12 ``compiler._cache_write`` stores them like any other module.)
    ``emit`` writes the line (the SC map's record), else :func:`_say`.
    """
    s = _STATE
    with s._compile_event_lock:
        compiles, secs, hits = s.receipt_mark
        cur_compiles = s.compiles
        cur_secs = s.compile_secs
        cur_hits = s.hits
        cur_sharded = s.sharded_writes
        delta_sharded = cur_sharded - s._sharded_writes_mark
        demotions = sorted(s.demotions)
        miss_mods = {k: (v[0], v[1]) for k, v in s.window_miss_modules.items()}
        s.window_miss_modules.clear()
        s.receipt_mark = (cur_compiles, cur_secs, cur_hits)
        s._sharded_writes_mark = cur_sharded
    delta_compiles = cur_compiles - compiles
    delta_hits = cur_hits - hits
    line = (f"{label} compile: real {delta_compiles} ({cur_secs - secs:.1f} s), "
            f"cache hits {delta_hits}"
            + (f", demoted {', '.join(demotions)}" if demotions else ""))
    if s.proc_idx == 0:
        (emit or _say)(line)
        if delta_compiles > 0 and miss_mods:
            top5 = sorted(
                miss_mods.items(),
                key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]),
            )[:5]
            detail = ", ".join(f"{name}({cnt}, {sec:.2f}s)" for name, (cnt, sec) in top5)
            kind = "warm-miss" if delta_hits > 0 else "cold-compile"
            (emit or _say)(f"{label} {kind} top-{len(top5)}: {detail}")
    _check_cross_rank_hit_divergence(
        label, delta_compiles, delta_hits, emit=emit,
        delta_sharded_writes=delta_sharded,
    )
    return line


def _report() -> None:
    try:
        _report_impl()
    except Exception:                                      # noqa: BLE001
        pass


def _report_impl() -> None:
    s = _STATE
    _debug_say(f"rank {s.proc_idx}/{s.n_proc} summary: "
               f"xla_compiles={s.compiles} ({s.compile_secs:.2f}s)  "
               f"compile_agreement={s.compile_agreement_checks} "
               f"({s.compile_fingerprint_secs:.3f}s fingerprint + "
               f"{s.compile_agreement_secs:.3f}s exchange; "
               f"{s.compile_agreement_reason})  "
               f"cache_probes={s.probes} hits={s.hits} ({s.read_secs:.2f}s)  "
               f"enabled={s.enabled} dir={s.dir}")


def compile_cache_stats() -> dict:
    """Snapshot this rank's cache counters."""
    s = _STATE
    with s._compile_event_lock:
        return {
            "enabled": s.enabled, "dir": s.dir, "n_proc": s.n_proc,
            "proc_idx": s.proc_idx, "probes": s.probes, "hits": s.hits,
            "compiles": s.compiles, "compile_secs": s.compile_secs,
            "fg_compile_secs": s.fg_compile_secs, "fg_read_secs": s.fg_read_secs,
            "cpu_heap_trims": s.cpu_heap_trims,
            "cpu_heap_trim_bytes": s.cpu_heap_trim_bytes,
            "cpu_heap_trim_secs": s.cpu_heap_trim_secs,
            "compile_agreement_configured": s.compile_agreement_configured,
            "compile_agreement_enabled": s.compile_agreement_enabled,
            "compile_agreement_reason": s.compile_agreement_reason,
            "compile_agreement_timeout_s": s.compile_agreement_timeout_s,
            "compile_agreement_checks": s.compile_agreement_checks,
            "compile_fingerprint_secs": s.compile_fingerprint_secs,
            "compile_agreement_secs": s.compile_agreement_secs,
            "compile_threads": compile_threads(),
            "read_secs": s.read_secs, "namespace": s.namespace,
            "is_cache_writer": s.is_cache_writer,
            "node_local_cache": s.node_local,
            "node0_ranks": list(s.node0_ranks),
            "sharded_ahead_writers": bool(s.sharded_ahead_writers),
            "sharded_writes": int(s.sharded_writes),
            "write_scope": (
                "node-local; one elected writer per node-local cache directory"
                if s.node_local else (
                    f"shared; round-robin compile_ahead across "
                    f"{min(len(s.node0_ranks), _resolve_sharded_ahead_writers_max())} Node-0 ranks"
                    if s.sharded_ahead_writers else
                    "process-local; JAX writes on process 0 only"
                )
            ),
            "hit_divergence_events": list(s.hit_divergence_events),
            "publish_errors": list(s.publish_errors),
            "keys": sorted(s.probe_keys),
            "demotions": dict(s.demotions),
            "vendor_caches": {k: os.environ.get(k) for k in s.vendor_caches},
        }


# the default location: one namespace per jax/jaxlib/FFI bundle, pruned by rank 0
# ---------------------------------------------------------------------------
#: Retention.  Nothing used in the last five days is removed: the longest job
#: wall on either machine is 120 h (Frontera's long queue; Perlmutter's is
#: 48 h), so a live job's entries stay in place until the job exits and
#: its peers can still read them.  Rank 0
#: touches what it uses, so an mtime is a last use.  An entry goes after a week
#: unused; another namespace too, or earlier, least recently used first, while
#: the tree exceeds either cap.  Measured (P4, 3697ea6e): MoS2 bispinor 606
#: entries / 4.0 MB, Fe 4^3 bispinor 1261 / 18 MB.
_NS_LIVE_S = 5 * 86400
_NS_TTL_S = 7 * 86400
_NS_MAX_BYTES = 2 << 30
_NS_MAX_FILES = 200_000
_NS_PRUNE_EVERY_S = 6 * 3600
_NS_STAMP = ".last_used"
_NS_PRUNE_STAMP = ".last_prune"
#: Bump when an entry's meaning changes without jax, jaxlib or the FFI bundle
#: changing (a LORRAX patch to how JAX keys or stores an entry).  ``k2``: the
#: FFI component became the enforced native closure identity (every library the
#: legs map, not the leg file alone); every ``k1`` namespace is retired by the
#: age pruner.  ``k3``: that identity is location-free (content hashes, not
#: install paths), so a module candidate and its published copy of one bundle
#: share a namespace and acceptance warms the published module's cache.
_KEY_SCHEMA = "k3"


def default_cache_root() -> Path:
    """``$SCRATCH/.cache/lorrax/jax_compile`` (``~`` where there is no SCRATCH).

    Beside the k-convolution cubin cache (``ffi.fft.cubin_cache_dir``): on
    scratch, never home, and one tree per user.
    """
    from lxkit import user_cache_dir
    return user_cache_dir("jax_compile")


_FFI_IDENTITY_CACHE: dict[tuple, str] = {}


def _target_ffi_platform(platform: str | None = None) -> str:
    """Deterministic target FFI leg key (``'CUDA'``, ``'ROCM'``, or ``'cpu'``).

    Never branches on ``'jax' in sys.modules`` or on which ``.so`` files have
    already been dlopened, so pre-JAX callers, Steps 6/7b/8, and post-SlabIO
    ``native_cache_tag()`` queries always resolve the exact same target leg.
    """
    from lxkit import LEGS, leg_for_jax_platform, process_accelerator_leg

    if platform is not None:
        key = str(platform).strip()
        if key in LEGS:
            return key
        if key.upper() in LEGS:
            return key.upper()
        leg = leg_for_jax_platform(key)
        return leg.key if leg is not None else "cpu"
    if os.environ.get("JAX_PLATFORM_NAME", "").strip().lower() == "cpu":
        return "cpu"
    accel = process_accelerator_leg()
    return accel.key if accel is not None else "cpu"


def _ffi_identity(platform: str | None = None) -> str:
    """``ffi-<12 hex>``: the location-free native closure identity of this run's
    target FFI leg (:func:`lxkit.native_provider.native_closure_content_identity_or_expected`).
    Every library the leg maps -- MPI, HDF5, LibSci, the GPU math/collective
    libraries, the engine-private providers -- is in it by content hash, so a
    different library set is a different namespace and can never reuse an entry,
    while the same sealed bundle installed at two paths (an acceptance candidate
    and its published release) is one namespace.  ``noffi`` where no leg exists.

    Target-leg selection is strictly static (:func:`_target_ffi_platform`): it
    never inspects ``'jax' in sys.modules`` or whether ``liblorrax_ffi_host.so``
    has been loaded yet, so ``scripts/perf_check.py``, Steps 6/7b/8, and
    post-SlabIO ``native_cache_tag()`` always compute the exact same SHA-256.
    """
    try:
        from ffi.common import ffi_loader
    except Exception:                                      # noqa: BLE001
        return "noffi"
    from lxkit import LEGS
    from lxkit import native_provider as _np

    target_plat = _target_ffi_platform(platform)
    loaded = ffi_loader.loaded_lib_path(target_plat)
    enforced_leg = _np._PLATFORM_LEG.get(target_plat)
    enforced_obj = _np._ENFORCED.get(enforced_leg) if enforced_leg is not None else None
    if loaded:
        cands = [Path(loaded)]
    elif enforced_obj is not None:
        cands = [Path(enforced_leg)]
    else:
        cands = []
        for cand in ffi_loader._candidate_paths(target_plat):
            if cand.is_file():
                cands = [cand]
                break

    def _state_key() -> tuple:
        return (
            target_plat,
            loaded,
            tuple(str(c) for c in cands),
            os.environ.get(LEGS[target_plat].so_env),
            id(_np._ENFORCED.get(_np._PLATFORM_LEG.get(target_plat))),
            bool(_np._REVERIFIED[0]),
        )

    pre_key = _state_key()
    cached = _FFI_IDENTITY_CACHE.get(pre_key)
    if cached is not None:
        return cached

    ids = []
    try:
        ids.append(
            f"{target_plat}:{_np.native_closure_content_identity_or_expected(target_plat, cands)}"
        )
    except _np.ClosureNotEnforced:
        pass                                               # no such leg here
    except OSError as exc:                                 # a leg that cannot load
        ids.append(f"{target_plat}:unrecorded:{type(exc).__name__}")
    result = "noffi" if not ids else "ffi-" + hashlib.sha256("|".join(ids).encode()).hexdigest()[:12]
    if len(_FFI_IDENTITY_CACHE) >= 16:
        _FFI_IDENTITY_CACHE.clear()
    _FFI_IDENTITY_CACHE[_state_key()] = result
    return result


def native_cache_tag(platform: str | None = None) -> str:
    """The native closure component of any persistent cache's key (the same
    value the compile-cache namespace carries): see :func:`_ffi_identity`."""
    return _ffi_identity(platform=platform)


def cache_namespace() -> str:
    """``jax<v>-jaxlib<v>_<ffi>_<schema>``: what JAX's own key cannot see.

    JAX keys an entry on the module, the compile options, the jaxlib version
    and the backend.  It does not see the native libraries behind a custom-call
    name (a handler's traits, e.g. command-buffer compatibility, are read at
    compile time), so the namespace carries the enforced native closure
    identity (:func:`_ffi_identity`).  The LORRAX source is deliberately absent: a commit reaches
    a compiled program only through its HLO, which the key already hashes.
    """
    import jax
    from jax._src.lib import version_str as jaxlib_version
    raw = (f"jax{jax.__version__}-jaxlib{jaxlib_version}_{_ffi_identity()}"
           f"_{_KEY_SCHEMA}")
    return re.sub(r"[^A-Za-z0-9._+-]", "-", raw)


def default_cache_dir() -> Path:
    """The default-policy base: :func:`default_cache_root` / namespace."""
    return default_cache_root() / cache_namespace()


def _prune_namespaces(root: Path, current: str, *,
                      now: float | None = None) -> list[str]:
    """Retire stale entries and namespaces under ``root``; return what went.

    In ``current``, an entry untouched for :data:`_NS_TTL_S` goes.  Another namespace is kept, newest-used first, while used within
    :data:`_NS_LIVE_S`, or both younger than :data:`_NS_TTL_S` and inside the
    caps counted so far.  Removal is a rename into ``root/.trash`` (atomic, so
    no run lists a half-deleted one) and then a best-effort delete.
    """
    import shutil

    now = time.time() if now is None else float(now)
    trash = root / ".trash"
    usage, stale = [], []
    for entry in os.scandir(root):
        if entry.name.startswith(".") or not entry.is_dir(follow_symlinks=False):
            continue
        try:
            used = os.stat(os.path.join(entry.path, _NS_STAMP)).st_mtime
        except OSError:
            used = entry.stat(follow_symlinks=False).st_mtime
        nbytes = nfiles = 0
        for dirpath, _dirs, files in os.walk(entry.path):
            nfiles += len(files)
            for name in files:
                try:
                    st = os.stat(os.path.join(dirpath, name))
                except OSError:
                    continue
                nbytes += st.st_size
                if (entry.name == current and name.endswith(_CACHE_SUFFIX)
                        and now - st.st_mtime > _NS_TTL_S):
                    stale.append(os.path.join(dirpath, name))
        usage.append((used, entry.name, nbytes, nfiles))
    usage.sort(reverse=True)
    removed: list[str] = []
    total_bytes = total_files = 0
    for used, name, nbytes, nfiles in usage:
        total_bytes += nbytes
        total_files += nfiles
        age = now - used
        if name == current or age < _NS_LIVE_S:
            continue
        if (age > _NS_TTL_S or total_bytes > _NS_MAX_BYTES
                or total_files > _NS_MAX_FILES):
            try:
                trash.mkdir(exist_ok=True)
                os.rename(root / name, trash / f"{name}.{uuid.uuid4().hex[:8]}")
            except OSError:
                continue
            removed.append(name)
            total_bytes -= nbytes
            total_files -= nfiles
    gone = 0
    for path in stale:
        try:
            trash.mkdir(exist_ok=True)
            os.rename(path, trash / f"entry.{uuid.uuid4().hex}")
            gone += 1
        except OSError:
            pass
    if gone:
        removed.append(f"{gone} entries of {current}")
    shutil.rmtree(trash, ignore_errors=True)
    return removed


def _touch(keys) -> None:
    """Mark these entries of the bound directory used now (rank 0 only)."""
    for key in keys:
        try:
            os.utime(os.path.join(_STATE.dir, key + _CACHE_SUFFIX))
        except OSError:
            pass


def _start_namespace_prune(root: Path, current: str) -> None:
    """Rank 0, in a daemon thread: prune at most every :data:`_NS_PRUNE_EVERY_S`,
    off the startup path (the walk stats every file).  A process that exits
    mid-walk leaves only atomic renames; the next prune finishes the delete.
    """
    def _run() -> None:
        try:
            stamp = root / _NS_PRUNE_STAMP
            if (stamp.exists() and time.time() - stamp.stat().st_mtime
                    < _NS_PRUNE_EVERY_S):
                return
            stamp.touch()
            removed = _prune_namespaces(root, current)
            if removed:
                _debug_say(f"pruned under {root}: {', '.join(removed)}")
        except Exception as exc:                           # noqa: BLE001
            _say(f"namespace prune under {root} failed "
                 f"({type(exc).__name__}: {exc}); nothing is lost but space.")

    threading.Thread(target=_run, name="lorrax-jax-cache-prune",
                     daemon=True).start()


def _resolve_cache_base_dir() -> tuple[str, str]:
    """Resolve the one persistent-cache owner: ``(base, source)``.

    A nonempty ``ISDF_JAX_CACHE_DIR`` is the base (``"explicit"``), split by
    the native closure identity (``<dir>/ffi-<12 hex>``); an empty or
    whitespace one is the explicit opt-out.  Unset, the runtime
    default is :func:`default_cache_dir` (``"runtime default"``).  No other
    variable (``LORRAX_RUN_DIR``, ``XDG_CACHE_HOME``, JAX's own
    ``JAX_COMPILATION_CACHE_DIR``) selects a location.
    """
    explicit = os.environ.get("ISDF_JAX_CACHE_DIR")
    if explicit is not None:
        if not explicit.strip():
            return "", "explicit"
        # An explicit base is still split by the native closure, so two library
        # sets pointed at one directory never share an entry.
        return str(Path(explicit.strip()).expanduser() / _ffi_identity()), "explicit"
    return str(default_cache_dir()), "runtime default"


def _disarm_persistent_cache(_jax) -> None:
    """Leave JAX with no persistent cache on an OFF path.

    JAX reads ``JAX_COMPILATION_CACHE_DIR`` into ``jax_compilation_cache_dir``
    itself, and binds its cache object at the first compile that consults it
    (the mesh warm-up, before this step), so a caller's exported directory
    would stay live while the log says OFF; the reset unbinds it.
    """
    try:
        _jax.config.update("jax_compilation_cache_dir", None)
        from jax._src import compilation_cache as _cc
        _cc.reset_cache()
    except Exception as exc:                               # noqa: BLE001
        _say(f"could not clear jax_compilation_cache_dir ({type(exc).__name__}: "
             f"{exc}); a caller's JAX_COMPILATION_CACHE_DIR may stay live.")


# ---------------------------------------------------------------------------


def _arm_runtime_kernel_caches(cache_base: Path, proc_idx: int) -> list:
    """Point the leg's run-time kernel caches beside the compile cache; return what was set.

    Some vendor libraries compile device kernels at run time and keep them
    across processes only where a variable points
    (``PlatformLeg.runtime_kernel_caches``; on ROCM AMD comgr's code objects).
    Content-keyed kernel stores that outlive this namespace (rocFFT's) are
    ``runtime_kernel_stores``, armed by :mod:`runtime.vendor_kernels`.  A ``"process-file"`` cache is
    one file per process index under ``<cache>/np<P>/vendor/`` (several
    writers on one rocFFT SQLite file on Lustre spin without progress, hsuite
    P4, Frontier); a ``"shared-dir"`` one is a directory there.  A variable
    the caller exported wins.  Runs before the first FFT, which is when
    rocFFT reads its variable.  Never raises: a cache that cannot be placed
    is named once and the library compiles again, as without it.
    """
    try:
        import jax as _jax
        from lxkit import device_vendor, leg_for_vendor
        leg = leg_for_vendor(device_vendor(_jax.local_devices()[0]))
    except Exception:                                      # noqa: BLE001
        return []
    nvme_dir: Path | None = None
    try:
        from common.gpu_utils import node_local_nvme_dir
        raw_nvme = node_local_nvme_dir()
        if raw_nvme:
            nvme_dir = Path(raw_nvme)
    except Exception:                                      # noqa: BLE001
        nvme_dir = None

    armed = []
    for env, name, scope in (leg.runtime_kernel_caches if leg is not None else ()):
        if os.environ.get(env):
            continue
        base = cache_base / "vendor"
        if scope == "process-file":
            candidates = [(base / f"{name}.p{proc_idx}.db", base)]
        elif nvme_dir is not None:
            # Prefer verified node-local NVMe (e.g. Frontier -C nvme) over a
            # flat shared Lustre directory contended by up to 4,096 ranks.
            # Namespace by uid so shared-local TMPDIR clusters never collide across users.
            nvme_sub = nvme_dir / "lorrax" / f"u{os.getuid()}" / name
            candidates = [(nvme_sub, nvme_sub), (base / name, base / name)]
        else:
            candidates = [(base / name, base / name)]
        placed: Path | None = None
        last_exc: OSError | None = None
        for cand_path, mk_dir in candidates:
            try:
                mk_dir.mkdir(parents=True, exist_ok=True)
                placed = cand_path
                break
            except OSError as exc:
                last_exc = exc
        if placed is None:
            if proc_idx == 0:
                _say(f"{env} not set: cannot create {candidates[-1][0]} ({last_exc}); {leg.key} "
                     f"run-time kernels compile again in every process.")
            continue
        os.environ[env] = str(placed)
        armed.append(env)
    _STATE.vendor_caches = armed
    return armed


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def ensure_jax_compile_cache() -> None:
    """Arm JAX's persistent compile cache once per process (see the module docstring).

    ONE caller owns this: ``runtime.initialize_communicator_stack`` step 7.
    Idempotent, so a stray re-entry through an import order is harmless
    rather than a second, differently configured cache.
    """
    global _COMPILATION_CACHE_READY
    if _COMPILATION_CACHE_READY:
        return
    _COMPILATION_CACHE_READY = True

    import jax as _jax
    try:
        n_proc = _jax.process_count()
        proc_idx = _jax.process_index()
    except Exception:                                      # noqa: BLE001
        n_proc, proc_idx = 1, 0
    _STATE.n_proc, _STATE.proc_idx = n_proc, proc_idx
    _STATE.is_cache_writer = (proc_idx == 0)
    _STATE.node_local = False

    # The compile counter goes in on EVERY path, cache-off included, so
    # "compiles with the cache" and "compiles without it" are one measurement.
    try:
        install_compile_agreement()
        atexit.register(_report)
    except Exception as exc:                               # noqa: BLE001
        if n_proc > 1:
            raise RuntimeError(
                f"GATE compile-agreement: got the compile agreement or the "
                f"device-fit gate not installed at P={n_proc} "
                f"({type(exc).__name__}: {exc}); want both armed, because "
                f"without them a rank-divergent compile hangs the mesh with "
                f"no message; fix: the certified JAX 0.12 environment "
                f"(runtime.jax_support).") from exc
        if proc_idx == 0:
            _say(f"compile-storm telemetry OFF: the XLA compile counter did "
                 f"not install ({type(exc).__name__}: {exc}); xla_compiles "
                 f"will read 0 whatever this run compiles.")

    local_ok = True
    local_reason = ""
    cache_path: Path | None = None
    try:
        cache_dir, cache_source = _resolve_cache_base_dir()
    except Exception as exc:                               # noqa: BLE001
        cache_dir, cache_source = "", (
            f"the runtime-default namespace could not be resolved "
            f"({type(exc).__name__}: {exc})")
    if n_proc > 1 or not cache_dir:
        # JAX would otherwise auto-enable XLA's per-fusion caches, UPDATE on
        # process 0 and READ on its peers, with no real base directory.
        _jax.config.update("jax_persistent_cache_enable_xla_caches", "")
    if not cache_dir:
        local_ok = False
        local_reason = ("ISDF_JAX_CACHE_DIR=\"\" opt-out"
                        if cache_source == "explicit" else cache_source)
    if local_ok:
        from jax._src import config as _jax_config
        if not _cache_size_policy(n_proc, int(_jax_config.compilation_cache_max_size.value)):
            local_ok = False
            local_reason = "JAX_COMPILATION_CACHE_MAX_SIZE=0"
    if local_ok:
        # ONE directory per world size: entries are compiled for P devices.
        cache_path = Path(cache_dir).expanduser() / f"np{n_proc}"
        _STATE.dir = str(cache_path)
        try:
            cache_path.mkdir(parents=True, exist_ok=True)
            _jax.config.update("jax_compilation_cache_dir", str(cache_path))
            # Threshold 0 unless exported: JAX's 1 s default persisted 2 of 666
            # executables on the MoS2 bispinor deck.
            if os.environ.get("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS") is None:
                _jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
            # Persist small executables (slicers, padders, micro-JITs) unconditionally
            # instead of letting JAX's default 0-byte threshold skip tiny entries.
            if os.environ.get("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES") is None:
                _jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
            # JAX binds its cache object at the first compile that consults it
            # (the mesh warm-up runs before this step) and a later config update
            # does not rebind it; the reset makes the next compile read this dir.
            from jax._src import compilation_cache as _cc
            _cc.reset_cache()
        except Exception as exc:                           # noqa: BLE001
            local_ok = False
            local_reason = f"cannot arm {cache_path} ({exc})"
    if not _agree_cache_arm_ok(local_ok, proc_idx, n_proc, _STATE._compile_client):
        _disarm_persistent_cache(_jax)
        _STATE.dir = ""
        _STATE.enabled = False
        if proc_idx == 0:
            reason = (local_reason if local_reason
                      else "a peer process could not arm the persistent compile cache")
            _say(f"persistent compile cache OFF ({reason}). JAX's in-process "
                 f"executable cache remains active.")
        return
    _install_atomic_lru_cache_put_patch()
    _install_observation_patch()
    if n_proc > 1:
        _install_rank_invariant_cpu_key()
    is_writer, node_local, node_writer_rank = _detect_cache_writer_info(
        cache_path, proc_idx, n_proc, _STATE._compile_client)
    _STATE.is_cache_writer = is_writer
    _STATE.node_local = node_local
    _STATE.node_writer_rank = node_writer_rank
    _STATE.node_has_writer = (node_writer_rank >= 0)
    _STATE.sharded_ahead_writers = False
    need_writer_patch = (
        (node_local and is_writer and proc_idx != 0)
        or (
            not node_local
            and n_proc > 1
            and len(_STATE.node0_ranks) > 1
            and _STATE.compile_agreement_enabled
            and _STATE._compile_client is not None
        )
    )
    if need_writer_patch:
        _install_node_local_cache_writer_patch()
    if (
        not node_local
        and n_proc > 1
        and len(_STATE.node0_ranks) > 1
        and _STATE.compile_agreement_enabled
        and _STATE._compile_client is not None
    ):
        try:
            from jax._src import compiler as _compiler
            from jax._src import lru_cache as _lru
            _atomic_ok = getattr(getattr(_lru, "LRUCache", None), "_lorrax_atomic_put_installed", False)
            _writer_ok = getattr(_compiler, "_lorrax_node_local_writer_installed", False)
            _STATE.sharded_ahead_writers = bool(_atomic_ok and _writer_ok)
        except Exception:                                  # noqa: BLE001
            _STATE.sharded_ahead_writers = False
    _STATE.enabled = True
    # The vendor kernels do not depend on P: one store per namespace, beside np<P>.
    _arm_runtime_kernel_caches(Path(cache_dir).expanduser(), proc_idx)
    if cache_source != "explicit":
        _STATE.namespace = Path(cache_dir).name
        if _STATE.is_cache_writer:
            try:
                (Path(cache_dir) / _NS_STAMP).touch()
            except OSError as exc:
                _say(f"cannot stamp {cache_dir} ({exc}); it may be pruned early.")
            _start_namespace_prune(Path(cache_dir).parent, _STATE.namespace)
    if proc_idx == 0:
        scope_note = "node-local (per-node writers)" if node_local else "shared"
        _debug_say(f"ARMED at {n_proc} processes, {cache_path} "
                   f"({cache_source}, {scope_note}; ISDF_JAX_CACHE_DIR overrides, \"\" opts out).")
