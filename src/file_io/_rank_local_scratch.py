"""Shared rank-local async POSIX scratch primitive and process-wide I/O pools.

THIS MODULE IS STRICTLY INTERNAL TO ``src/file_io/`` (L3 substrate).
Owns ONE canonical implementation of all 7 rank-local scratch survival invariants
consumed by :class:`QDiskSpill`, :class:`ZDiskSpill`, :class:`StreamedBank`,
:class:`SlabPrefetcher`, :class:`AsyncContiguousH5RowPrefetcher`, and
:class:`_ContigMultiDatasetWriter`:

1. Lustre striping + tmpfs (``> 256 MiB``) / DVS (``> DVS_COLLECTIVE_LIMIT``) guards.
2. Crash-proof cleanup: ``unlink_on_open=True`` default + ``weakref.finalize`` on
   plain state list (never ``self``) + fallback ``atexit`` only when not unlinked.
3. Linux page-cache eviction: 2-slot trailing ``sync_file_range`` + ``DONTNEED``,
   bounded ``WILLNEED <= min(max_stage_bytes, 512 MiB)``, in-place ``O_DIRECT`` fallback.
4. Exact POSIX loops (``pread_exact`` / ``pwrite_exact``) + parallel striping +
   shared ``detach_host_array``.
5. Sticky error agreement & deadlock immunity (deterministic ``agree_key``).
6. Process-wide bounded I/O pools + per-file FIFO :class:`SerialLane`.
7. Range-tracked ``_pending_writes`` and ``_pending_reads`` with overlap draining.
"""
from __future__ import annotations

import atexit
import ctypes
import errno
import fcntl
import hashlib
import itertools
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Callable, Sequence

import numpy as np

from runtime.tiles import (
    IO_STRIPE_BYTES,
    PJRT_DOUBLE_BUF_BYTES,
    PJRT_H2D_CHUNK_BYTES,
)

from .commit_state import prestripe_new_file, rank_local_stripe_policy
from .paths import DVS_COLLECTIVE_LIMIT, _mount_table, _rank0_fs_read, _under, dvs_reason

_POSIX_IO_CHUNK_BYTES = IO_STRIPE_BYTES       # 64 MiB per syscall (1 syscall per 49-64 MiB piece)
_DEFAULT_STRIPE_BYTES = IO_STRIPE_BYTES       # 64 MiB per parallel POSIX stripe
_DEFAULT_STAGE_BYTES = PJRT_H2D_CHUNK_BYTES   # 512 MiB host staging & WILLNEED ceiling
_TMPFS_REFUSE_BYTES = PJRT_DOUBLE_BUF_BYTES   # > 256 MiB on tmpfs/ramfs refused; <= 64 MiB unit tests ok
_ALIGN_BYTES = 4096

# Pressure-gated page-cache retention (Wave 33): skip blocking sync_file_range + DONTNEED
# in "auto" mode when MemAvailable > max(16 GiB, 0.25 * MemTotal).
_SCRATCH_EVICT_ENV = "LORRAX_SCRATCH_EVICT"
_PAGE_CACHE_PRESSURE_MIN_BYTES = 16 * (1 << 30)
_PAGE_CACHE_PRESSURE_FRAC = 0.25
_PAGE_CACHE_PRESSURE_TTL_S = 0.1
_UNEVICTED_DIRTY_CAP_BYTES = PJRT_DOUBLE_BUF_BYTES  # 256 MiB/rank dirty page-cache ceiling
_PRESSURE_LOCK = threading.Lock()
_PRESSURE_CACHE: tuple[float, bool] = (0.0, True)

# Linux <fcntl.h> sync_file_range(2) flags
_SYNC_FILE_RANGE_WAIT_BEFORE = 1
_SYNC_FILE_RANGE_WRITE = 2
_SYNC_FILE_RANGE_WAIT_AFTER = 4


def scratch_evict_policy() -> str:
    """Return ``'auto'`` (default), ``'always'``, or ``'never'`` from ``LORRAX_SCRATCH_EVICT``."""
    raw = os.environ.get(_SCRATCH_EVICT_ENV, "auto").strip().lower()
    if raw in ("always", "1", "on", "true", "yes"):
        return "always"
    if raw in ("never", "0", "off", "false", "no"):
        return "never"
    return "auto"


def _under_page_cache_pressure(*, ttl_s: float = _PAGE_CACHE_PRESSURE_TTL_S) -> bool:
    """Cheap cached rank-local check: True when ``MemAvailable <= max(16 GiB, 0.25 * MemTotal)``."""
    global _PRESSURE_CACHE
    now, ttl = time.monotonic(), max(0.0, float(ttl_s))
    if ttl > 0.0:
        with _PRESSURE_LOCK:
            ts, cached_val = _PRESSURE_CACHE
            if ts > 0.0 and (now - ts) < ttl:
                return cached_val
    try:
        from common.gpu_utils import _meminfo_gb

        avail_gb, total_gb = _meminfo_gb("MemAvailable"), _meminfo_gb("MemTotal")
    except Exception:  # noqa: BLE001
        avail_gb = total_gb = None
    if avail_gb is None or total_gb is None or float(total_gb) <= 0.0:
        under = True
    else:
        watermark = max(float(_PAGE_CACHE_PRESSURE_MIN_BYTES), _PAGE_CACHE_PRESSURE_FRAC * float(total_gb) * 1e9)
        under = not (float(avail_gb) * 1e9 > watermark)
    with _PRESSURE_LOCK:
        _PRESSURE_CACHE = (now, under)
    return under


def _should_evict_page_cache(*, force_evict: bool = False) -> bool:
    """Policy gate for ephemeral scratch eviction (honors ``LORRAX_SCRATCH_EVICT``)."""
    if force_evict:
        return True
    pol = scratch_evict_policy()
    return True if pol == "always" else (False if pol == "never" else _under_page_cache_pressure())


def _is_native_byteorder(dtype) -> bool:
    bo = np.dtype(dtype).byteorder
    return bo in ("=", "|") or bo == ("<" if sys.byteorder == "little" else ">")


def align_bytes(nbytes: int, align: int = _ALIGN_BYTES) -> int:
    """Round ``nbytes`` up to a multiple of ``align`` (``0`` stays ``0``)."""
    n = max(0, int(nbytes))
    if n == 0:
        return 0
    a = max(1, int(align))
    return ((n + a - 1) // a) * a


# ---------------------------------------------------------------------------
# Process-wide bounded executors (zero per-instance / per-tile pool churn)
# ---------------------------------------------------------------------------

_POOL_LOCK = threading.Lock()
_SHARED_STRIPE_POOL: ThreadPoolExecutor | None = None
_SHARED_STRIPE_POOL_WORKERS: int = 0
_SHARED_NVME_STRIPE_POOL: ThreadPoolExecutor | None = None
_SHARED_NVME_STRIPE_POOL_WORKERS: int = 0
_SHARED_IO_POOL: ThreadPoolExecutor | None = None
_SHARED_IO_POOL_WORKERS: int = 0
_SHARED_HINT_EXEC: ThreadPoolExecutor | None = None
_RETIRED_POOLS: list[ThreadPoolExecutor] = []
_STAGE_HOOK_REGISTERED = False

_SCRATCH_LOCK = threading.Lock()
_SCRATCH_SEQ = itertools.count(1)
_ATEXIT_UNLINK_PATHS: set[str] = set()
_ATEXIT_SHARD_BUCKETS: set[str] = set()
_ACTIVE_SCRATCH_COUNT = 0
_STRIPE_POOL_REFS = 0
_IO_POOL_REFS = 0
_ACTIVE_IO_LANE_JOBS = 0

# Process-wide I/O health telemetry (fallbacks + scratch byte volume).
_IO_HEALTH_LOCK = threading.Lock()
_IO_HEALTH_KEYS: tuple[str, ...] = (
    "o_direct_open_fallbacks",
    "o_direct_einval_fallbacks",
    "sync_file_range_fallbacks",
    "contig_read_fallbacks",
    "bytes_written",
    "bytes_read",
)
_IO_HEALTH: dict[str, int] = {k: 0 for k in _IO_HEALTH_KEYS}


def record_io_health(key: str, delta: int = 1) -> None:
    """Thread-safely increment a process-wide I/O health counter."""
    d = int(delta)
    if d == 0:
        return
    k = str(key)
    with _IO_HEALTH_LOCK:
        _IO_HEALTH[k] = int(_IO_HEALTH.get(k, 0)) + d


def io_health_stats() -> dict[str, int]:
    """Return a shallow snapshot of process-wide I/O health counters."""
    with _IO_HEALTH_LOCK:
        return dict(_IO_HEALTH)


def reset_io_health_stats() -> None:
    """Reset all process-wide I/O health counters to zero."""
    with _IO_HEALTH_LOCK:
        _IO_HEALTH.clear()
        for k in _IO_HEALTH_KEYS:
            _IO_HEALTH[k] = 0


def gather_io_health_stats() -> dict[str, int]:
    """Gather cross-rank I/O health telemetry (max fallbacks, sum R/W bytes) via KV store.

    Zero-overhead local snapshot when ``jax`` is unloaded or ``process_count() <= 1``;
    never imports ``jax`` and never spawns an NCCL clique (uses
    :func:`common.collectives.all_gather_processes`).
    """
    local = io_health_stats()
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return local
    try:
        world = int(jax_mod.process_count())
    except Exception:  # noqa: BLE001
        return local
    if world <= 1:
        return local
    try:
        from common.collectives import all_gather_processes

        vec = np.asarray([int(local.get(k, 0)) for k in _IO_HEALTH_KEYS], dtype=np.int64)
        gathered = np.asarray(all_gather_processes(vec), dtype=np.int64).reshape(-1, len(_IO_HEALTH_KEYS))
        if gathered.size == 0:
            return local
        return {
            "o_direct_open_fallbacks": int(gathered[:, 0].max()),
            "o_direct_einval_fallbacks": int(gathered[:, 1].max()),
            "sync_file_range_fallbacks": int(gathered[:, 2].max()),
            "contig_read_fallbacks": int(gathered[:, 3].max()),
            "bytes_written": int(gathered[:, 4].sum()),
            "bytes_read": int(gathered[:, 5].sum()),
        }
    except Exception:  # noqa: BLE001 — observability never kills a run
        return local

#: Process-wide ledger of unreserved (sparse) bytes promised across BOTH
#: :class:`RankLocalScratchFile` and :class:`file_io._slab_io_rank.StreamedBank`.
_PROMISE_LOCK = threading.Lock()
_PROMISED = [0]
#: Per-filesystem (``os.stat().st_dev``) sparse-byte promise ledger.
_PROMISED_BY_DEV: dict[int, int] = {}
#: Process-wide ledger of live bytes promised on RAM-backed ``tmpfs``/``ramfs``.
_PROMISED_TMPFS = [0]

_SHARED_FS_TYPES = frozenset({
    "lustre", "gpfs", "nfs", "nfs4", "beegfs", "ceph", "panfs", "cifs", "dvs",
})


def _maybe_register_stage_hook() -> None:
    global _STAGE_HOOK_REGISTERED
    if _STAGE_HOOK_REGISTERED:
        return
    rt = sys.modules.get("runtime")
    if rt is not None and hasattr(rt, "register_stage_cache_hook"):
        try:
            rt.register_stage_cache_hook("file_io.rank_local_scratch_pools", _release_idle_shared_executors)
            _STAGE_HOOK_REGISTERED = True
        except (RuntimeError, TypeError, ValueError):
            pass


def _ensure_pool_locked(attr: str, max_workers: int, prefix: str) -> ThreadPoolExecutor:
    """Return or lazily create module-global pool ``attr``; caller MUST hold ``_POOL_LOCK``."""
    g = globals()
    pool = g[attr]
    if pool is None:
        pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=prefix)
        g[attr] = pool
        _maybe_register_stage_hook()
    return pool


def _ensure_capped_pool_locked(
    attr: str, workers_attr: str, prefix: str, *, want: int | None = None,
) -> ThreadPoolExecutor:
    """Return module-global pool ``attr`` sized to ``want`` (default ``capped_stripe_workers(4)``); caller holds ``_POOL_LOCK``.

    When ``want`` changes across world-size or node-size transitions, the
    superseded executor is moved to ``_RETIRED_POOLS`` rather than shut down
    synchronously so active borrowers holding refcounts or ``SerialLane`` workers
    never crash or self-join deadlock; retired pools are drained only when idle
    in ``_release_idle_shared_executors()`` / ``_shutdown_shared_executors()``.
    """
    g = globals()
    want_i = capped_stripe_workers(4) if want is None else max(1, int(want))
    pool = g[attr]
    if pool is not None and int(g[workers_attr]) != want_i:
        _RETIRED_POOLS.append(pool)
        pool = None
        g[attr] = None
        g[workers_attr] = 0
    if pool is None:
        pool = ThreadPoolExecutor(max_workers=want_i, thread_name_prefix=prefix)
        g[attr] = pool
        g[workers_attr] = want_i
        _maybe_register_stage_hook()
    return pool


def _get_shared_stripe_pool() -> ThreadPoolExecutor:
    with _POOL_LOCK:
        return _ensure_capped_pool_locked(
            "_SHARED_STRIPE_POOL", "_SHARED_STRIPE_POOL_WORKERS", "lorrax-io-stripe",
        )


def _nvme_stripe_pool_workers(path=None, *, mounts=None) -> int:
    if path is not None:
        return capped_stripe_workers(2, path=path, mounts=mounts)
    rpn = max(1, int(_local_ranks_per_node()))
    return max(1, min(2, _NVME_MAX_NODE_THREADS // rpn))


def _get_shared_nvme_stripe_pool(path=None, *, mounts=None) -> ThreadPoolExecutor:
    want = _nvme_stripe_pool_workers(path=path, mounts=mounts)
    with _POOL_LOCK:
        return _ensure_capped_pool_locked(
            "_SHARED_NVME_STRIPE_POOL", "_SHARED_NVME_STRIPE_POOL_WORKERS",
            "lorrax-nvme-stripe", want=want,
        )


def _get_shared_io_pool() -> ThreadPoolExecutor:
    with _POOL_LOCK:
        return _ensure_pool_locked("_SHARED_IO_POOL", 4, "lorrax-io-lane")

_ORIG_GET_SHARED_IO_POOL = _get_shared_io_pool

def _get_shared_hint_exec() -> ThreadPoolExecutor:
    with _POOL_LOCK:
        return _ensure_pool_locked("_SHARED_HINT_EXEC", 1, "lorrax-io-hint")

def _shutdown_pools(pools: tuple[ThreadPoolExecutor | None, ...]) -> None:
    for pool in pools:
        if pool is not None:
            try:
                pool.shutdown(wait=True)
            except (OSError, RuntimeError):
                pass

def _detach_pools_locked() -> tuple[ThreadPoolExecutor | None, ...]:
    global _SHARED_STRIPE_POOL, _SHARED_NVME_STRIPE_POOL, _SHARED_IO_POOL, _SHARED_HINT_EXEC
    global _SHARED_STRIPE_POOL_WORKERS, _SHARED_NVME_STRIPE_POOL_WORKERS, _SHARED_IO_POOL_WORKERS
    retired = tuple(_RETIRED_POOLS)
    _RETIRED_POOLS.clear()
    pools = (_SHARED_IO_POOL, _SHARED_STRIPE_POOL, _SHARED_NVME_STRIPE_POOL, _SHARED_HINT_EXEC, *retired)
    _SHARED_IO_POOL = _SHARED_STRIPE_POOL = _SHARED_NVME_STRIPE_POOL = _SHARED_HINT_EXEC = None
    _SHARED_STRIPE_POOL_WORKERS = _SHARED_NVME_STRIPE_POOL_WORKERS = _SHARED_IO_POOL_WORKERS = 0
    return pools

def _shutdown_shared_executors() -> None:
    with _POOL_LOCK:
        pools = _detach_pools_locked()
    _shutdown_pools(pools)

def _acquire_pool_ref(ref_attr: str, getter: Callable[[], ThreadPoolExecutor]) -> ThreadPoolExecutor:
    g = globals()
    with _SCRATCH_LOCK:
        g[ref_attr] += 1
    try:
        return getter()
    except BaseException:
        with _SCRATCH_LOCK:
            g[ref_attr] = max(0, g[ref_attr] - 1)
        raise

def _release_pool_ref(ref_attr: str) -> None:
    g = globals()
    with _SCRATCH_LOCK:
        g[ref_attr] = max(0, g[ref_attr] - 1)

def acquire_shared_stripe_pool() -> ThreadPoolExecutor:
    return _acquire_pool_ref("_STRIPE_POOL_REFS", _get_shared_stripe_pool)

def acquire_shared_nvme_stripe_pool(path=None, *, mounts=None) -> ThreadPoolExecutor:
    return _acquire_pool_ref(
        "_STRIPE_POOL_REFS",
        lambda: _get_shared_nvme_stripe_pool(path=path, mounts=mounts),
    )

def release_shared_stripe_pool() -> None:
    _release_pool_ref("_STRIPE_POOL_REFS")

def acquire_shared_io_pool_ref() -> ThreadPoolExecutor:
    return _acquire_pool_ref("_IO_POOL_REFS", _get_shared_io_pool)

def release_shared_io_pool_ref() -> None:
    _release_pool_ref("_IO_POOL_REFS")


def _release_idle_shared_executors() -> None:
    """Stage-boundary hook: recycle shared pools only when no scratch file, pool ref, or lane job is active."""
    with _SCRATCH_LOCK:
        if _ACTIVE_SCRATCH_COUNT > 0 or _STRIPE_POOL_REFS > 0 or _IO_POOL_REFS > 0:
            return
        with _POOL_LOCK:
            if _ACTIVE_IO_LANE_JOBS > 0:
                return
            pools = _detach_pools_locked()
    _shutdown_pools(pools)


def _atexit_cleanup_scratch() -> None:
    """Last-resort teardown at process exit: drain pools, unlink paths, prune empty shard buckets."""
    _shutdown_shared_executors()
    with _SCRATCH_LOCK:
        paths = list(_ATEXIT_UNLINK_PATHS)
        _ATEXIT_UNLINK_PATHS.clear()
        buckets = list(_ATEXIT_SHARD_BUCKETS)
        _ATEXIT_SHARD_BUCKETS.clear()
    for p in paths:
        try:
            if os.path.lexists(p):
                os.unlink(p)
        except OSError:
            pass
    for bdir in buckets:
        _try_prune_empty_shard_bucket(bdir)


atexit.register(_atexit_cleanup_scratch)


class SerialLane:
    """Per-file FIFO serializer running on a shared bounded :class:`ThreadPoolExecutor`."""

    def __init__(self, pool_getter: Callable[[], ThreadPoolExecutor] = _get_shared_io_pool) -> None:
        self._pool_getter = pool_getter
        self._lock = threading.Lock()
        self._queue: deque[tuple[Future, Callable, tuple, dict]] = deque()
        self._running = False
        self._last_fut: Future | None = None

    def submit(self, fn: Callable, *args, **kwargs) -> Future:
        fut: Future = Future()
        with self._lock:
            self._queue.append((fut, fn, args, kwargs))
            self._last_fut = fut
            start = not self._running
            if start:
                self._running = True
        if start:
            use_shared = (
                self._pool_getter is _ORIG_GET_SHARED_IO_POOL
                and _get_shared_io_pool is _ORIG_GET_SHARED_IO_POOL
            )
            try:
                if use_shared:
                    global _ACTIVE_IO_LANE_JOBS
                    with _POOL_LOCK:
                        pool = _ensure_pool_locked(
                            "_SHARED_IO_POOL", 4, "lorrax-io-lane",
                        )
                        _ACTIVE_IO_LANE_JOBS += 1
                        try:
                            pool.submit(self._pump, True)
                        except BaseException:
                            _ACTIVE_IO_LANE_JOBS = max(0, _ACTIVE_IO_LANE_JOBS - 1)
                            raise
                else:
                    self._pool_getter().submit(self._pump, False)
            except BaseException as exc:  # noqa: BLE001
                with self._lock:
                    self._running = False
                    items = list(self._queue)
                    self._queue.clear()
                for f, _, _, _ in items:
                    if not f.done():
                        f.set_exception(exc)
                raise
        return fut

    def _pump(self, tracked_shared: bool = False) -> None:
        try:
            while True:
                with self._lock:
                    if not self._queue:
                        self._running = False
                        return
                    fut, fn, args, kwargs = self._queue.popleft()
                if fut.set_running_or_notify_cancel():
                    try:
                        res = fn(*args, **kwargs)
                    except BaseException as exc:  # noqa: BLE001
                        fut.set_exception(exc)
                    else:
                        fut.set_result(res)
        finally:
            if tracked_shared:
                global _ACTIVE_IO_LANE_JOBS
                with _POOL_LOCK:
                    _ACTIVE_IO_LANE_JOBS = max(0, _ACTIVE_IO_LANE_JOBS - 1)

    def shutdown(self, wait: bool = True) -> None:
        """Drain any in-flight/queued futures on this lane (shared underlying pool stays alive)."""
        if not wait:
            return
        with self._lock:
            last = self._last_fut
        if last is not None and not last.done():
            from concurrent.futures import wait as _wait
            _wait([last])


# ---------------------------------------------------------------------------
# Linux libc helpers: sync_file_range(2), fallocate(2), posix_fadvise(2)
# ---------------------------------------------------------------------------

_LIBC_INIT = False
_LIBC_SYNC_FILE_RANGE = None
_LIBC_FALLOCATE = None
_LIBC_LOCK = threading.Lock()


def _init_libc_funcs() -> None:
    global _LIBC_INIT, _LIBC_SYNC_FILE_RANGE, _LIBC_FALLOCATE
    if _LIBC_INIT:
        return
    with _LIBC_LOCK:
        if _LIBC_INIT:
            return
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            sfr = getattr(libc, "sync_file_range", None)
            if sfr is not None:
                sfr.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_uint]
                sfr.restype = ctypes.c_int
                _LIBC_SYNC_FILE_RANGE = sfr
            falloc = getattr(libc, "fallocate", None)
            if falloc is not None:
                falloc.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]
                falloc.restype = ctypes.c_int
                _LIBC_FALLOCATE = falloc
        except (OSError, AttributeError, ValueError):
            pass
        _LIBC_INIT = True


def fallocate_fd(fd: int, nbytes: int) -> bool:
    """Reserve ``nbytes`` via Linux ``fallocate(2)`` (never emulated by writing).

    Returns ``True`` when space was reserved, ``False`` when unsupported
    (``EOPNOTSUPP`` / ``ENOSYS`` / ``EINVAL``), and raises ``OSError`` on real
    failures such as ``ENOSPC``.
    """
    n = max(0, int(nbytes))
    if n <= 0:
        return True
    _init_libc_funcs()
    fn = _LIBC_FALLOCATE
    if fn is None:
        return False
    ctypes.set_errno(0)
    if fn(int(fd), 0, 0, n) != 0:
        err = ctypes.get_errno()
        if err in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
            return False
        raise OSError(err, f"GATE streamed_bank_capacity: cannot reserve {n} bytes: {os.strerror(err)}")
    return True


def sync_file_range_kick(fd: int, offset: int, nbytes: int) -> bool:
    """Kick asynchronous kernel writeback for ``[offset, offset + nbytes)`` (non-blocking)."""
    if int(nbytes) <= 0:
        return False
    _init_libc_funcs()
    fn = _LIBC_SYNC_FILE_RANGE
    if fn is None:
        return False
    try:
        return fn(int(fd), int(offset), int(nbytes), _SYNC_FILE_RANGE_WRITE) == 0
    except (OSError, ValueError):
        return False


def sync_file_range_flush(fd: int, offset: int, nbytes: int) -> None:
    """Flush dirty pages in ``[offset, offset + nbytes)`` to storage without evicting cache.

    Checks ``sync_file_range(2)`` return code & errno so writeback failures
    (``ENOSPC`` / ``EDQUOT`` / ``EIO``) are never silently dropped, falling back
    to ``os.fdatasync`` / ``os.fsync`` when ``sync_file_range`` is unavailable or
    unsupported.
    """
    nb = int(nbytes)
    if nb <= 0:
        return
    _init_libc_funcs()
    fn = _LIBC_SYNC_FILE_RANGE
    if fn is not None:
        ctypes.set_errno(0)
        try:
            rc = fn(
                int(fd), int(offset), nb,
                _SYNC_FILE_RANGE_WAIT_BEFORE | _SYNC_FILE_RANGE_WRITE | _SYNC_FILE_RANGE_WAIT_AFTER,
            )
        except OSError as exc:
            if exc.errno not in (None, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
            err = exc.errno or 0
        except ValueError:
            err = 0
        else:
            if rc == 0:
                return
            err = ctypes.get_errno()
        if err not in (0, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
            raise OSError(
                err,
                f"sync_file_range writeback failed on fd={int(fd)} "
                f"[{int(offset)}+{nb}): {os.strerror(err)}",
            )
    record_io_health("sync_file_range_fallbacks")
    fdatasync = getattr(os, "fdatasync", None)
    if fdatasync is not None:
        fdatasync(int(fd))
    else:
        os.fsync(int(fd))


def _posix_fadvise(fd: int, offset: int, nbytes: int, flag_name: str) -> None:
    if int(nbytes) <= 0:
        return
    adv, flag = getattr(os, "posix_fadvise", None), getattr(os, flag_name, None)
    if adv is not None and flag is not None:
        try:
            adv(int(fd), int(offset), int(nbytes), int(flag))
        except OSError:
            pass


def fadvise_willneed(fd: int, offset: int, nbytes: int) -> None:
    """Best-effort Linux ``posix_fadvise(POSIX_FADV_WILLNEED)`` readahead hint."""
    _posix_fadvise(fd, offset, nbytes, "POSIX_FADV_WILLNEED")


def fadvise_dontneed(fd: int, offset: int, nbytes: int) -> None:
    """Best-effort Linux ``posix_fadvise(POSIX_FADV_DONTNEED)`` page-cache eviction."""
    _posix_fadvise(fd, offset, nbytes, "POSIX_FADV_DONTNEED")


_DISPATCH_GUARD = threading.local()
_SPILL_HOOK_MODULES = ("file_io._disk_spill", "file_io._slab_io_contig")
_EXACT_HOOK_MODULES = ("file_io._disk_spill", "file_io._slab_io_contig", "file_io.restart_bundle")


def _find_patched_hook(mod_names: tuple[str, ...], attr: str, originals: tuple):
    for mod_name in mod_names:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            fn = getattr(mod, attr, None)
            if fn is not None and all(fn is not orig for orig in originals):
                return fn
    return None


def _make_hook_dispatcher(
    name: str,
    guard_attr: str,
    mod_names: tuple[str, ...],
    hook_attr: str,
    originals: tuple,
    fallback_name: str,
    *,
    exclude_self: bool = False,
):
    """Build a recursion-guarded dispatcher honoring test spies on downstream modules and ``rls``."""
    g = globals()

    def _dispatch(*args, **kwargs):
        if not getattr(_DISPATCH_GUARD, guard_attr, False):
            origs = (*originals, _dispatch) if exclude_self else originals
            fn = _find_patched_hook(mod_names, hook_attr, origs)
            if fn is not None:
                setattr(_DISPATCH_GUARD, guard_attr, True)
                try:
                    return fn(*args, **kwargs)
                finally:
                    setattr(_DISPATCH_GUARD, guard_attr, False)
        return g[fallback_name](*args, **kwargs)

    _dispatch.__name__ = name
    return _dispatch


_ORIG_FADVISE_WILLNEED = fadvise_willneed
_ORIG_FADVISE_DONTNEED = fadvise_dontneed

_dispatch_fadvise_willneed = _make_hook_dispatcher(
    "_dispatch_fadvise_willneed", "in_willneed", _SPILL_HOOK_MODULES,
    "_qspill_fadvise_willneed", (_ORIG_FADVISE_WILLNEED,), "fadvise_willneed",
)
_dispatch_fadvise_dontneed = _make_hook_dispatcher(
    "_dispatch_fadvise_dontneed", "in_dontneed", _SPILL_HOOK_MODULES,
    "_qspill_fadvise_dontneed", (_ORIG_FADVISE_DONTNEED,), "fadvise_dontneed",
)


def evict_written_range(fd: int, offset: int, nbytes: int) -> None:
    """Drain dirty pages via ``sync_file_range`` (with ``fdatasync`` fallback) then evict via ``DONTNEED``."""
    nb = int(nbytes)
    if nb <= 0:
        return
    sync_file_range_flush(fd, int(offset), nb)
    _dispatch_fadvise_dontneed(fd, int(offset), nb)


def _hint_ranges_worker(dispatch_name: str, fd: int, ranges: tuple[tuple[int, int], ...]) -> None:
    fn = globals()[dispatch_name]
    for off, nb in ranges:
        fn(fd, off, nb)


def advise_willneed_bounded(
    fd: int,
    ranges: Sequence[tuple[int, int]],
    *,
    max_bytes: int = _DEFAULT_STAGE_BYTES,
) -> Future | None:
    """Submit bounded ``WILLNEED`` hints (total ``<= min(max_bytes, 512 MiB)``) on shared hint exec."""
    clean = [(int(o), int(n)) for o, n in ranges if int(n) > 0 and int(o) >= 0]
    if not clean:
        return None
    cap = max(4096, min(int(max_bytes), _DEFAULT_STAGE_BYTES))
    per_range = max(4096, cap // len(clean))
    budget = cap
    bounded: list[tuple[int, int]] = []
    for off, nb in clean:
        if budget <= 0:
            break
        take = min(nb, per_range, budget)
        if take > 0:
            bounded.append((off, take))
            budget -= take
    if not bounded:
        return None
    return _get_shared_hint_exec().submit(_hint_ranges_worker, "_dispatch_fadvise_willneed", int(fd), tuple(bounded))


def advise_dontneed_ranges(fd: int, ranges: Sequence[tuple[int, int]]) -> Future | None:
    """Submit asynchronous ``DONTNEED`` eviction hints on the shared hint executor."""
    clean = tuple((int(o), int(n)) for o, n in ranges if int(n) > 0 and int(o) >= 0)
    if not clean:
        return None
    return _get_shared_hint_exec().submit(_hint_ranges_worker, "_dispatch_fadvise_dontneed", int(fd), clean)


# ---------------------------------------------------------------------------
# Exact POSIX I/O loops, parallel striping, and shared host detachment
# ---------------------------------------------------------------------------


def pread_exact(fd: int, dst_arr, file_offset: int, nbytes: int) -> None:
    """Read exactly ``nbytes`` bytes from ``fd`` at ``file_offset`` into ``dst_arr`` (zero-copy)."""
    if nbytes <= 0:
        return
    mv = memoryview(dst_arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"pread_exact: buffer too small ({mv.nbytes} < {nbytes})")
    use_preadv = hasattr(os, "preadv")
    pos = 0
    while pos < nbytes:
        want = min(_POSIX_IO_CHUNK_BYTES, nbytes - pos)
        if use_preadv:
            got = os.preadv(fd, [mv[pos : pos + want]], file_offset + pos)
            if got <= 0:
                raise OSError(errno.EIO, f"Short POSIX preadv at offset {file_offset + pos} (read {pos}/{nbytes} bytes)")
            pos += got
        else:
            chunk = os.pread(fd, want, file_offset + pos)
            if not chunk:
                raise OSError(errno.EIO, f"Short POSIX pread at offset {file_offset + pos} (read {pos}/{nbytes} bytes)")
            mv[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
    record_io_health("bytes_read", int(pos))


def pwrite_exact(fd: int, src_arr, file_offset: int, nbytes: int) -> None:
    """Write exactly ``nbytes`` bytes from ``src_arr`` to ``fd`` at ``file_offset`` (zero-copy)."""
    if nbytes <= 0:
        return
    mv = memoryview(src_arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"pwrite_exact: buffer too small ({mv.nbytes} < {nbytes})")
    pos = 0
    while pos < nbytes:
        want = min(_POSIX_IO_CHUNK_BYTES, nbytes - pos)
        put = os.pwrite(fd, mv[pos : pos + want], file_offset + pos)
        if put <= 0:
            raise OSError(errno.EIO, f"Short POSIX pwrite at offset {file_offset + pos} (wrote {pos}/{nbytes} bytes)")
        pos += put
    record_io_health("bytes_written", int(pos))


_ORIG_PREAD_EXACT = pread_exact
_ORIG_PWRITE_EXACT = pwrite_exact
_ORIG_PRESTRIPE = prestripe_new_file

_base_pread_exact = _make_hook_dispatcher(
    "_base_pread_exact", "in_pread_fn", _EXACT_HOOK_MODULES,
    "_pread_exact", (_ORIG_PREAD_EXACT,), "pread_exact",
)
_base_pwrite_exact = _make_hook_dispatcher(
    "_base_pwrite_exact", "in_pwrite_fn", _EXACT_HOOK_MODULES,
    "_pwrite_exact", (_ORIG_PWRITE_EXACT,), "pwrite_exact",
)
_ORIG_BASE_PREAD_EXACT = _base_pread_exact
_ORIG_BASE_PWRITE_EXACT = _base_pwrite_exact

_dispatch_pread_exact = _make_hook_dispatcher(
    "_dispatch_pread_exact", "in_pread_disp", _SPILL_HOOK_MODULES,
    "_dispatch_pread_exact", (_ORIG_BASE_PREAD_EXACT,), "_base_pread_exact", exclude_self=True,
)
_dispatch_pwrite_exact = _make_hook_dispatcher(
    "_dispatch_pwrite_exact", "in_pwrite_disp", _SPILL_HOOK_MODULES,
    "_dispatch_pwrite_exact", (_ORIG_BASE_PWRITE_EXACT,), "_base_pwrite_exact", exclude_self=True,
)
_dispatch_prestripe = _make_hook_dispatcher(
    "_dispatch_prestripe", "in_prestripe", _SPILL_HOOK_MODULES,
    "prestripe_new_file", (_ORIG_PRESTRIPE,), "prestripe_new_file",
)


def _parallel_stripe_io(
    op_name: str,
    dispatch_name: str,
    fd: int,
    arr,
    file_offset: int,
    nbytes: int,
    stripe_pool: ThreadPoolExecutor | None,
    stripe_bytes: int,
) -> None:
    if nbytes <= 0:
        return
    dispatch_fn = globals()[dispatch_name]
    if stripe_pool is None or nbytes <= int(stripe_bytes):
        dispatch_fn(fd, arr, file_offset, nbytes)
        return
    mv = memoryview(arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"{op_name}: buffer too small ({mv.nbytes} < {nbytes})")
    step = max(_ALIGN_BYTES, int(stripe_bytes))
    futs: list[Future] = []
    try:
        for pos in range(0, nbytes, step):
            cnt = min(step, nbytes - pos)
            sub = np.frombuffer(mv[pos : pos + cnt], dtype=np.uint8)
            futs.append(stripe_pool.submit(dispatch_fn, fd, sub, file_offset + pos, cnt))
        first_err = None
        for fut in futs:
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
    finally:
        if futs:
            wait(futs)


def pread_parallel(
    fd: int, dst_arr, file_offset: int, nbytes: int, *,
    stripe_pool: ThreadPoolExecutor | None = None, stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
) -> None:
    """Read ``nbytes`` via parallel stripe ``pread_exact`` when large, draining all futures on error."""
    _parallel_stripe_io("pread_parallel", "_dispatch_pread_exact", fd, dst_arr, file_offset, nbytes, stripe_pool, stripe_bytes)


def pwrite_parallel(
    fd: int, src_arr, file_offset: int, nbytes: int, *,
    stripe_pool: ThreadPoolExecutor | None = None, stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
) -> None:
    """Write ``nbytes`` via parallel stripe ``pwrite_exact`` when large, draining all futures on error."""
    _parallel_stripe_io("pwrite_parallel", "_dispatch_pwrite_exact", fd, src_arr, file_offset, nbytes, stripe_pool, stripe_bytes)


_ORIG_PREAD_PARALLEL = pread_parallel
_ORIG_PWRITE_PARALLEL = pwrite_parallel

_dispatch_pwrite_parallel = _make_hook_dispatcher(
    "_dispatch_pwrite_parallel", "in_pwrite_par", _SPILL_HOOK_MODULES,
    "_pwrite_parallel", (_ORIG_PWRITE_PARALLEL,), "pwrite_parallel",
)
_dispatch_pread_parallel = _make_hook_dispatcher(
    "_dispatch_pread_parallel", "in_pread_par", _SPILL_HOOK_MODULES,
    "_pread_parallel", (_ORIG_PREAD_PARALLEL,), "pread_parallel",
)


def detach_host_array(shard_data, dtype=None, *, is_cpu: bool = False) -> np.ndarray:
    """Detach a JAX shard or NumPy buffer into a standalone C-contiguous host ``np.ndarray``."""
    from common.collectives import _parallel_copy_2d

    raw = np.asarray(shard_data)
    dt = raw.dtype if dtype is None else np.dtype(dtype)
    if (not is_cpu) and raw.flags.c_contiguous and raw.dtype == dt:
        return raw
    dst = np.empty(raw.shape, dtype=dt, order="C")
    if raw.size > 0:
        if raw.dtype == dt:
            _parallel_copy_2d(dst, raw)
        else:
            np.copyto(dst, raw)
    return dst


# ---------------------------------------------------------------------------
# Filesystem guards (tmpfs/ramfs + DVS)
# ---------------------------------------------------------------------------


def _existing_dir(path) -> str:
    """Return ``path`` or its nearest existing ancestor directory."""
    probe = os.path.abspath(os.fspath(path))
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return probe


def fstype_of_path(path, *, mounts=None) -> str | None:
    """Return the mount fstype (e.g. ``'lustre'``, ``'tmpfs'``, ``'ext4'``) holding ``path``."""
    real = os.path.realpath(_existing_dir(path))
    rows = _mount_table() if mounts is None else tuple(mounts)
    holding = [m for m in rows if _under(real, m[0])]
    if not holding:
        return None
    return str(max(holding, key=lambda m: len(m[0].rstrip("/")))[1])


def statvfs_free_bytes(directory) -> int | None:
    """Return available non-root bytes under ``directory``, delegated to :mod:`common.gpu_utils`."""
    from common.gpu_utils import statvfs_free_bytes as _gpu_statvfs_free_bytes
    return _gpu_statvfs_free_bytes(directory)


def _read_mem_available_bytes() -> int | None:
    """Return this node's rank-local ``MemAvailable`` in bytes via :mod:`common.gpu_utils` (zero collectives)."""
    from common.gpu_utils import get_host_memory_available_bytes
    return get_host_memory_available_bytes()


def _jax_proc_int(attr: str, default: int) -> int:
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        try:
            return int(getattr(jax_mod, attr)())
        except (RuntimeError, ValueError, TypeError):
            return default
    return default


def _world_size() -> int:
    return max(1, _jax_proc_int("process_count", 1))


_LUSTRE_MAX_TOTAL_OST_THREADS = 256
_NVME_MAX_NODE_THREADS = 12
_LUSTRE_SHARD_MIN_RANKS = 64
_LUSTRE_SHARD_BUCKET_SIZE = 64
_SHARD_BUCKET_RE = re.compile(r"^b\d{2,}$")
_DIRTY_EXTENT_GAP_BYTES = 4 << 20   # Coalesce only adjacent/nearby dirty extents (gap <= 4 MiB)
_MAX_DIRTY_EXTENTS = 256            # Hard upper bound on tracked disjoint dirty extents


def _try_prune_empty_shard_bucket(directory: str | None) -> bool:
    """Best-effort atomic ``os.rmdir`` on an empty 2-level shard bucket (``b00/..``) at process exit."""
    if not directory:
        return False
    norm = os.path.normpath(os.fspath(directory))
    if not _SHARD_BUCKET_RE.match(os.path.basename(norm)):
        return False
    try:
        os.rmdir(norm)
        return True
    except OSError:
        return False


def _register_shard_bucket_for_atexit(directory: str | None) -> None:
    """Record a 2-level shard bucket (``b00/..``) for safe process-exit pruning (zero mid-run TOCTOU)."""
    if not directory:
        return
    norm = os.path.normpath(os.fspath(directory))
    if _SHARD_BUCKET_RE.match(os.path.basename(norm)):
        with _SCRATCH_LOCK:
            _ATEXIT_SHARD_BUCKETS.add(norm)


def capped_stripe_workers(
    requested: int,
    *,
    n_ranks: int | None = None,
    path=None,
    mounts=None,
) -> int:
    """Cap per-rank parallel I/O stripe workers for Lustre OSTs (<= 256/P) or node-local NVMe (<= 12/local_ranks).

    When ``path`` resides on a non-shared filesystem (``fstype not in _SHARED_FS_TYPES``),
    caps against per-node NVMe concurrency ``12 // _local_ranks_per_node()`` (e.g. ``1``
    per rank = 8 total/node on Frontier 8-GCD nodes, ``3`` per rank = 12 total/node on
    4-GPU nodes). Otherwise caps aggregate shared-FS OST concurrency to ``<= 256 // P``
    (``4`` for ``P <= 64``, ``2`` at ``P = 128``, ``1`` at ``P >= 256``).
    """
    if path is not None:
        fs_t = fstype_of_path(path, mounts=mounts)
        if fs_t is not None and fs_t not in _SHARED_FS_TYPES:
            rpn = max(1, int(_local_ranks_per_node()))
            per_rank_nvme = max(1, _NVME_MAX_NODE_THREADS // rpn)
            return max(1, min(int(requested), per_rank_nvme))
    nr = _world_size() if n_ranks is None else int(n_ranks)
    per_rank_cap = max(1, _LUSTRE_MAX_TOTAL_OST_THREADS // max(1, nr))
    return max(1, min(int(requested), per_rank_cap))


def _coalesce_dirty_extents(
    extents: Sequence[tuple[int, int]],
    *,
    gap_bytes: int = _DIRTY_EXTENT_GAP_BYTES,
) -> list[tuple[int, int]]:
    """Merge overlapping or nearby (gap <= ``gap_bytes``) ``(lo, hi)`` dirty byte extents."""
    if not extents:
        return []
    ordered = sorted((int(lo), int(hi)) for lo, hi in extents if int(hi) > int(lo))
    if not ordered:
        return []
    gap = max(0, int(gap_bytes))
    merged: list[tuple[int, int]] = [ordered[0]]
    for lo, hi in ordered[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + gap:
            if hi > prev_hi:
                merged[-1] = (prev_lo, hi)
        else:
            merged.append((lo, hi))
    return merged


def _append_dirty_extent(
    extents: list[tuple[int, int]],
    lo: int,
    hi: int,
    *,
    gap_bytes: int = _DIRTY_EXTENT_GAP_BYTES,
) -> list[tuple[int, int]]:
    """Insert ``(lo, hi)`` into sorted coalesced dirty extents, merging only gaps <= ``gap_bytes``."""
    lo_i, hi_i = int(lo), int(hi)
    if hi_i <= lo_i:
        return list(extents)
    gap = max(0, int(gap_bytes))
    if extents:
        last_lo, last_hi = extents[-1]
        if lo_i >= last_lo and lo_i <= last_hi + gap:
            out = list(extents)
            if hi_i > last_hi:
                out[-1] = (last_lo, hi_i)
            return out
        if lo_i > last_hi + gap:
            out = list(extents)
            out.append((lo_i, hi_i))
            return out
    return _coalesce_dirty_extents([*extents, (lo_i, hi_i)], gap_bytes=gap)


def _current_rank() -> int:
    return _jax_proc_int("process_index", 0)


def _fallback_local_ranks_env() -> int | None:
    from common.gpu_utils import _parse_slurm_int, parse_slurm_tasks_per_node

    val = parse_slurm_tasks_per_node(os.environ.get("SLURM_TASKS_PER_NODE"))
    if val is not None:
        return val
    return _parse_slurm_int(os.environ.get("MV2_COMM_WORLD_LOCAL_SIZE"))


def _local_ranks_per_node() -> int:
    """Return number of MPI/JAX processes sharing this node (``1`` in single-process runs)."""
    world = _world_size()
    if world <= 1:
        return 1
    from common.gpu_utils import local_ranks_per_node
    from lxkit import detect_node_devices, startup_gpu_leg

    return min(
        world,
        max(1, int(local_ranks_per_node() or _fallback_local_ranks_env() or detect_node_devices(startup_gpu_leg()))),
    )


def _shared_scratch_fallback_dir() -> str | None:
    """Return a writable shared scratch root (``PSCRATCH``/``SCRATCH``/``MEMBERWORK``) if present."""
    for env_key in ("PSCRATCH", "SCRATCH"):
        raw = os.environ.get(env_key, "").strip()
        if raw and os.path.isdir(raw) and os.access(raw, os.W_OK | os.X_OK):
            return os.path.abspath(raw)
    mw = os.environ.get("MEMBERWORK", "").strip()
    if mw:
        acct = os.environ.get("SLURM_JOB_ACCOUNT", "").strip()
        cand = os.path.join(mw, acct) if acct else mw
        if os.path.isdir(cand) and os.access(cand, os.W_OK | os.X_OK):
            return os.path.abspath(cand)
        if acct and os.path.isdir(mw) and os.access(mw, os.W_OK | os.X_OK):
            return os.path.abspath(mw)
    return None


def _default_scratch_dir() -> str:
    """Default scratch dir when caller passes ``scratch_dir=None``: verified NVMe, shared scratch, else tempdir."""
    from common.gpu_utils import node_local_nvme_dir

    nvme = node_local_nvme_dir()
    if nvme:
        return nvme
    shared = _shared_scratch_fallback_dir()
    if shared:
        return shared
    return os.path.abspath(tempfile.gettempdir())


def stable_host_id(hostname: str | None = None) -> int:
    """Return a deterministic 62-bit non-negative host hash via BLAKE2b (zero 32-bit CRC32 collisions)."""
    name = socket.gethostname() if hostname is None else str(hostname)
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 62) - 1)


def sharded_scratch_subdir(
    base_dir: str,
    *,
    rank: int | None = None,
    world: int | None = None,
    is_shared: bool | None = None,
    mounts=None,
) -> str:
    """Shard shared-Lustre rank-local scratch into 2-level ``b{rank // 64:02d}`` buckets at ``P >= 64``."""
    base_abs = os.path.abspath(os.fspath(base_dir))
    w = _world_size() if world is None else max(1, int(world))
    if w < _LUSTRE_SHARD_MIN_RANKS:
        return base_abs
    shared = (
        bool(fstype_of_path(base_abs, mounts=mounts) in _SHARED_FS_TYPES)
        if is_shared is None else bool(is_shared)
    )
    if not shared:
        return base_abs
    r = _current_rank() if rank is None else max(0, int(rank))
    bucket = f"b{r // _LUSTRE_SHARD_BUCKET_SIZE:02d}"
    if os.path.basename(base_abs) == bucket:
        return base_abs
    return os.path.join(base_abs, bucket)


def _nvme_nodes_fit(
    agreed: np.ndarray,
    *,
    has_col: int,
    free_col: int,
    promised_col: int,
    host_col: int,
    need_col: int | None = None,
    per_dev_bytes: int = 0,
    devs_col: int | None = None,
) -> bool:
    """Return True iff every rank has NVMe and every node's NVMe holds ``promised + new`` bytes."""
    rows = np.asarray(agreed, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[0] == 0 or not bool(rows[:, has_col].all()):
        return False
    by_host: dict[int, list] = {}
    for row in rows:
        by_host.setdefault(int(row[host_col]), []).append(row)
    for host_rows in by_host.values():
        node_frees = [int(r[free_col]) for r in host_rows if int(r[free_col]) >= 0]
        node_free = min(node_frees) if node_frees else -1
        node_promised = sum(int(r[promised_col]) for r in host_rows)
        if need_col is not None:
            node_need = sum(int(r[need_col]) for r in host_rows)
        elif devs_col is not None:
            node_need = int(per_dev_bytes) * sum(int(r[devs_col]) for r in host_rows)
        else:
            node_need = int(per_dev_bytes) * len(host_rows)
        if node_free < 0 or (node_need + node_promised > node_free):
            return False
    return True


def choose_rank_local_scratch_dir(
    requested_dir: str | None,
    required_bytes: int,
    *,
    mesh=None,
    allow_nvme: bool = True,
    mounts=None,
    free_bytes_fn: Callable[[str], int | None] | None = None,
    shard_shared: bool = True,
    tmp_dir: str | None = None,
) -> str:
    """Capacity-checked symmetric NVMe->Lustre routing with 2-level Lustre sharding at ``P >= 64``.

    Shared by :class:`QDiskSpill`, :class:`ZDiskSpill`, and :class:`DiskPoleStore`.
    Probes verified node-local NVMe on every rank, agrees per-node free/promised/required
    bytes via a single 5-column ``all_gather_processes`` round-trip when NVMe routing is
    active or ``world > 1``, falls back symmetrically to shared Lustre if any node lacks
    NVMe space, and shards shared-FS fallback directories into ``b{rank // 64:02d}/`` at
    ``P >= 64`` so 4,096 files never land in one flat Lustre directory.
    """
    from common.collectives import all_gather_processes, mesh_is_emulated
    from common.gpu_utils import node_local_nvme_dir
    from common.host_spill import _prefer_verified_local_nvme

    eff_req = requested_dir if requested_dir else tmp_dir
    req_abs = os.path.abspath(os.fspath(eff_req)) if eff_req else _default_scratch_dir()
    need = max(0, int(required_bytes))
    probe_free = statvfs_free_bytes if free_bytes_fn is None else free_bytes_fn

    nvme_abs = req_abs
    fallback_abs = req_abs
    has_nvme = False
    if allow_nvme:
        nvme_cand = os.path.abspath(_prefer_verified_local_nvme(req_abs))
        if nvme_cand != req_abs:
            nvme_abs = nvme_cand
            fallback_abs = req_abs
            has_nvme = True
        else:
            cfg_nvme = node_local_nvme_dir()
            if cfg_nvme and os.path.abspath(cfg_nvme) == req_abs:
                shared_fb = _shared_scratch_fallback_dir()
                if shared_fb and os.path.abspath(shared_fb) != req_abs:
                    nvme_abs = req_abs
                    fallback_abs = os.path.abspath(shared_fb)
                    has_nvme = True

    world = _world_size()
    emulated = bool(mesh is not None and mesh_is_emulated(mesh))
    do_gather = (world > 1 and not emulated) or has_nvme
    chosen = req_abs
    world_eff = world

    if do_gather:
        if has_nvme:
            nvme_free_raw = probe_free(nvme_abs)
            nvme_free_local = -1 if nvme_free_raw is None else int(nvme_free_raw)
            nvme_promised_local = int(promised_scratch_bytes(nvme_abs))
        else:
            nvme_free_local = -1
            nvme_promised_local = 0
        host_id = stable_host_id()
        probe = np.asarray(
            (1 if has_nvme else 0, nvme_free_local, nvme_promised_local, host_id, need),
            dtype=np.int64,
        )
        agreed = np.asarray(all_gather_processes(probe), dtype=np.int64).reshape(-1, 5)
        world_eff = max(world, int(agreed.shape[0]))
        if _nvme_nodes_fit(
            agreed, has_col=0, free_col=1, promised_col=2, host_col=3, need_col=4,
        ):
            chosen = nvme_abs
        else:
            chosen = fallback_abs

    if shard_shared:
        return sharded_scratch_subdir(chosen, world=world_eff, mounts=mounts)
    return chosen


def _dev_of_path(path) -> int | None:
    """Return ``os.stat().st_dev`` of ``path`` or its nearest existing ancestor."""
    try:
        return int(os.stat(_existing_dir(path)).st_dev)
    except OSError:
        return None


def _adjust_dev_promised_locked(st_dev: int | None, delta: int) -> None:
    """Update ``_PROMISED_BY_DEV[st_dev]`` under ``_PROMISE_LOCK``."""
    if st_dev is None or not delta:
        return
    nxt = max(0, int(_PROMISED_BY_DEV.get(st_dev, 0)) + int(delta))
    if nxt == 0:
        _PROMISED_BY_DEV.pop(st_dev, None)
    else:
        _PROMISED_BY_DEV[st_dev] = nxt


def promised_scratch_bytes(path=None) -> int:
    """Return sparse bytes currently promised by live scratch stores (total or on ``path``'s FS)."""
    with _PROMISE_LOCK:
        if path is not None:
            st_dev = _dev_of_path(path)
            if st_dev is not None:
                return int(_PROMISED_BY_DEV.get(st_dev, 0))
        return int(_PROMISED[0])


def promised_tmpfs_bytes() -> int:
    """Return total bytes currently promised on ``tmpfs``/``ramfs`` in this process."""
    with _PROMISE_LOCK:
        return int(_PROMISED_TMPFS[0])


_LFS_QUOTA_LOCK = threading.Lock()
_LFS_QUOTA_CACHE: dict[
    tuple[int, int],
    tuple[float, tuple[int | None, int | None, int | None, int | None]],
] = {}
_LFS_QUOTA_TTL_S = 30.0


def _cached_lfs_quota_info(
    directory,
    fs_id: int,
    *,
    timeout_s: float = 60.0,
) -> tuple[int | None, int | None, int | None, int | None]:
    """Return cached ``(room_bytes, used_bytes, soft_limit_bytes, hard_limit_bytes)`` (TTL 30 s)."""
    uid = int(os.getuid()) if hasattr(os, "getuid") else 0
    key = (int(fs_id), uid)
    now = time.monotonic()
    with _LFS_QUOTA_LOCK:
        cached = _LFS_QUOTA_CACHE.get(key)
        if cached is not None and (now - cached[0]) < _LFS_QUOTA_TTL_S:
            return cached[1]
    info: tuple[int | None, int | None, int | None, int | None] = (None, None, None, None)
    try:
        fields = subprocess.run(
            ["lfs", "quota", "-q", "-u", str(uid), str(directory)],
            capture_output=True, text=True, timeout=float(timeout_s),
        ).stdout.split()
        used, soft, hard = (1024 * int(v.rstrip("*")) for v in fields[1:4])
        room = max(0, int((hard or soft) - used)) if (soft or hard) else None
        info = (room, used, soft, hard)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        info = (None, None, None, None)
    with _LFS_QUOTA_LOCK:
        _LFS_QUOTA_CACHE[key] = (now, info)
    return info


def _cached_lfs_quota_room(directory, fs_id: int) -> int | None:
    """Return cached Lustre user quota room in bytes per ``(fs_id, uid)`` (TTL 30 s)."""
    return _cached_lfs_quota_info(directory, fs_id)[0]


def _lustre_quota_info_for_dir(
    directory, *, mounts=None, timeout_s: float = 60.0,
) -> tuple[int | None, int | None, int | None, int | None]:
    """Return cached Lustre quota tuple when ``directory`` is on Lustre with ``lfs``."""
    if float(timeout_s) <= 0.0 or not shutil.which("lfs"):
        return (None, None, None, None)
    existing = _existing_dir(directory)
    fs_t = fstype_of_path(existing, mounts=mounts)
    if fs_t is not None and fs_t != "lustre":
        return (None, None, None, None)
    fs_id = int(_dev_of_path(existing) or 0)
    return _cached_lfs_quota_info(existing, fs_id, timeout_s=timeout_s)


def _lustre_quota_room_for_dir(directory, *, mounts=None) -> int | None:
    """Return cached Lustre quota room in bytes when ``directory`` is on Lustre with ``lfs``.

    At ``P > 1``, peer ranks (``rank != 0``) read ``_LFS_QUOTA_CACHE`` only (seeded from
    Rank 0's startup broadcast in :func:`preflight_storage_dir`) and NEVER fork ``lfs quota``,
    preventing a ``P``-rank MDS fork storm during lazy scratch open.
    """
    if not shutil.which("lfs"):
        return None
    existing = _existing_dir(directory)
    fs_t = fstype_of_path(existing, mounts=mounts)
    if fs_t is not None and fs_t != "lustre":
        return None
    fs_id = int(_dev_of_path(existing) or 0)
    if _world_size() > 1 and _current_rank() != 0:
        uid = int(os.getuid()) if hasattr(os, "getuid") else 0
        now = time.monotonic()
        with _LFS_QUOTA_LOCK:
            cached = _LFS_QUOTA_CACHE.get((int(fs_id), uid))
        if cached is not None and (now - cached[0]) < _LFS_QUOTA_TTL_S:
            return cached[1][0]
        return None
    return _cached_lfs_quota_room(existing, fs_id)


def check_scratch_free_space(
    scratch_dir: str,
    needed_bytes: int,
    *,
    existing_promise_bytes: int = 0,
    mounts=None,
    free_bytes_override: int | None = None,
) -> None:
    """Preflight ``os.statvfs(scratch_dir)`` and Lustre quota room against same-FS promised + new bytes."""
    need = max(0, int(needed_bytes))
    if need <= 0:
        return
    source_lbl = "statvfs"
    if free_bytes_override is None:
        free = statvfs_free_bytes(scratch_dir)
        quota_room = _lustre_quota_room_for_dir(scratch_dir, mounts=mounts)
        if quota_room is not None and (free is None or quota_room < free):
            free = quota_room
            source_lbl = "Lustre quota"
    else:
        free = int(free_bytes_override)
    if free is None or free < 0:
        return
    st_dev = _dev_of_path(scratch_dir)
    with _PROMISE_LOCK:
        base_promised = int(_PROMISED_BY_DEV.get(st_dev, 0)) if st_dev is not None else int(_PROMISED[0])
        promised_other = max(0, base_promised - max(0, int(existing_promise_bytes)))
    world = _world_size()
    if world <= 1:
        scale = 1
    else:
        scale = world if fstype_of_path(scratch_dir, mounts=mounts) in _SHARED_FS_TYPES else _local_ranks_per_node()
    projected = (promised_other + need) * scale
    if projected > free:
        raise OSError(
            errno.ENOSPC,
            f"GATE rank_local_scratch_space: scratch_dir={scratch_dir!r} has "
            f"{free / (1 << 20):.1f} MiB free ({source_lbl}), insufficient for "
            f"{need / (1 << 20):.1f} MiB spill + {promised_other / (1 << 20):.1f} MiB promised "
            f"(x{scale} rank(s) = {projected / (1 << 20):.1f} MiB); fix: free scratch space "
            f"or move scratch_dir to a larger filesystem (Perlmutter: $PSCRATCH; Frontier: /mnt/bb/$USER or $MEMBERWORK/$SLURM_JOB_ACCOUNT).",
        )


def validate_scratch_dir(
    scratch_dir: str | None,
    expected_bytes: int,
    *,
    mounts=None,
    site=None,
    tmp_dir: str | None = None,
    mem_available_bytes: int | None = None,
    existing_tmpfs_bytes: int = 0,
) -> str:
    """Resolve and guard ``scratch_dir`` against RAM-backed ``tmpfs``/``ramfs`` and DVS spills."""
    base_dir = os.path.abspath(str(scratch_dir)) if scratch_dir else _default_scratch_dir()
    nbytes = max(0, int(expected_bytes))
    fstype = fstype_of_path(base_dir, mounts=mounts)
    if fstype in ("tmpfs", "ramfs"):
        if tmp_dir:
            tmp_abs = os.path.abspath(str(tmp_dir))
            tmp_fs = fstype_of_path(tmp_abs, mounts=mounts)
            if tmp_fs not in ("tmpfs", "ramfs"):
                raise RuntimeError(
                    f"GATE rank_local_scratch_on_tmpfs: refusing silent fallback to "
                    f"RAM-backed filesystem {fstype!r} at {base_dir!r} when non-tmpfs "
                    f"tmp_dir={tmp_abs!r} ({tmp_fs!r}) is available; fix: propagate "
                    f"scratch_dir explicitly instead of falling back to /tmp."
                )
        if nbytes > _TMPFS_REFUSE_BYTES:
            raise RuntimeError(
                f"GATE rank_local_scratch_on_tmpfs: scratch_dir={base_dir!r} resolves to "
                f"RAM-backed filesystem {fstype!r} for {nbytes / (1 << 20):.1f} MiB spill "
                f"(cap {_TMPFS_REFUSE_BYTES // (1 << 20)} MiB on tmpfs/ramfs); spilling into "
                f"/tmp RAM silently OOM-kills compute nodes; fix: set scratch_dir to striped "
                f"disk scratch (Perlmutter: $PSCRATCH; Frontier: /mnt/bb/$USER or $MEMBERWORK/$SLURM_JOB_ACCOUNT)."
            )
        if nbytes > 0:
            mem_avail = _read_mem_available_bytes() if mem_available_bytes is None else int(mem_available_bytes)
            if mem_avail is not None and mem_avail > 0:
                ranks_local = _local_ranks_per_node()
                with _PROMISE_LOCK:
                    promised_tmpfs_other = max(0, int(_PROMISED_TMPFS[0]) - max(0, int(existing_tmpfs_bytes)))
                projected_node = (promised_tmpfs_other + nbytes) * ranks_local
                if projected_node > int(0.50 * mem_avail):
                    raise RuntimeError(
                        f"GATE rank_local_scratch_on_tmpfs: scratch_dir={base_dir!r} resolves to "
                        f"RAM-backed filesystem {fstype!r} and node-aggregate projected tmpfs "
                        f"scratch {projected_node / (1 << 20):.1f} MiB ({ranks_local} local rank(s) "
                        f"x ({promised_tmpfs_other / (1 << 20):.1f} promised + "
                        f"{nbytes / (1 << 20):.1f} new) MiB) exceeds 50% of MemAvailable "
                        f"({mem_avail / (1 << 20):.1f} MiB); fix: set scratch_dir to striped "
                        f"disk scratch (Perlmutter: $PSCRATCH; Frontier: /mnt/bb/$USER or $MEMBERWORK/$SLURM_JOB_ACCOUNT)."
                    )
    if nbytes > DVS_COLLECTIVE_LIMIT:
        dvs = dvs_reason(base_dir, mounts=mounts, site=site)
        if dvs is not None:
            raise RuntimeError(
                f"GATE rank_local_scratch_on_dvs: scratch_dir={base_dir!r} is on DVS ({dvs}) "
                f"for {nbytes / 1e9:.2f} GB rank-local scratch (limit "
                f"{DVS_COLLECTIVE_LIMIT / 1e9:.1f} GB); fix: put scratch_dir on striped "
                f"scratch (Perlmutter: $PSCRATCH; Frontier: /mnt/bb/$USER or $MEMBERWORK/$SLURM_JOB_ACCOUNT)."
            )
    return base_dir


def _fmt_storage_bytes(nbytes: int) -> str:
    nb = max(0, int(nbytes))
    if nb >= (1 << 40):
        return f"{nb / (1 << 40):.2f} TiB"
    if nb >= (1 << 30):
        return f"{nb / (1 << 30):.2f} GiB"
    if nb >= (1 << 20):
        return f"{nb / (1 << 20):.1f} MiB"
    return f"{nb} B"


def _preflight_storage_dir_local(
    raw_path: str,
    *,
    estimated_bytes: int,
    per_rank_bytes: int | None = None,
    world_size: int | None = None,
    check_scratch: bool,
    lfs_timeout_s: float,
    mounts=None,
    site=None,
    tmp_dir: str | None = None,
) -> list:
    """Rank-0-only storage writability, free-space, quota, and scratch probe."""
    probe = os.path.abspath(raw_path)
    while not os.path.lexists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    fs_type_probe = fstype_of_path(probe, mounts=mounts)
    is_shared_probe = bool(fs_type_probe in _SHARED_FS_TYPES)
    empty_info = {
        "path": probe,
        "free_bytes": None,
        "quota_room": None,
        "quota_used": None,
        "quota_soft": None,
        "quota_hard": None,
        "is_shared": is_shared_probe,
        "warnings": [],
    }
    if os.path.lexists(probe) and not os.path.isdir(probe):
        err = (
            f"GATE storage_unwritable: path {probe!r} (for {raw_path!r}) is not a directory; "
            f"fix: remove or rename the conflicting file or specify a writable directory."
        )
        return [err, [], empty_info]
    if not os.path.isdir(probe):
        err = (
            f"GATE storage_unwritable: storage path {raw_path!r} has no existing parent directory "
            f"(probed {probe!r}); fix: create or specify a writable directory."
        )
        return [err, [], empty_info]

    # Fast (<0.5 ms) atomic writability check via O_CREAT | O_EXCL temp file open/close/unlink.
    probe_name = f".lorrax_preflight_{os.getpid()}_{threading.get_ident()}_{time.monotonic_ns()}.tmp"
    probe_file = os.path.join(probe, probe_name)
    try:
        fd = os.open(probe_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.close(fd)
        finally:
            try:
                os.unlink(probe_file)
            except OSError:
                pass
    except OSError as exc:
        err = (
            f"GATE storage_unwritable: cannot write to {probe!r} (for {raw_path!r}): "
            f"{exc.strerror or exc}; fix: check directory permissions or move run/tmp directory."
        )
        return [err, [], empty_info]

    free_bytes = statvfs_free_bytes(probe)
    q_room, q_used, q_soft, q_hard = _lustre_quota_info_for_dir(
        probe, mounts=mounts, timeout_s=float(lfs_timeout_s),
    )
    effective_free = free_bytes
    if q_room is not None and (effective_free is None or q_room < effective_free):
        effective_free = q_room

    warnings_list: list[str] = []
    err_msg: str | None = None

    # Perlmutter $PSCRATCH routinely sits at 100-105% of soft quota while having
    # ~10 TiB free under hard quota: WARN on >= 90% soft/hard, HARD REFUSE only
    # at >= 98% hard quota, exhausted soft-only quota (room == 0), or 0 free bytes.
    if q_hard is not None and q_hard > 0 and q_used is not None and q_used >= 0.98 * q_hard:
        pct = 100.0 * q_used / q_hard
        err_msg = (
            f"GATE storage_quota_full: Lustre hard quota at {pct:.1f}% "
            f"({_fmt_storage_bytes(q_used)}/{_fmt_storage_bytes(q_hard)}) on {probe!r}; "
            f"fix: free space or move scratch/output directory."
        )
    elif (
        (q_hard is None or q_hard == 0)
        and q_soft is not None
        and q_soft > 0
        and q_used is not None
        and q_used >= 0.98 * q_soft
        and q_room == 0
    ):
        pct = 100.0 * q_used / q_soft
        err_msg = (
            f"GATE storage_quota_full: Lustre quota exhausted at {pct:.1f}% "
            f"({_fmt_storage_bytes(q_used)}/{_fmt_storage_bytes(q_soft)}, 0 B remaining) on {probe!r}; "
            f"fix: free space or move scratch/output directory."
        )
    elif free_bytes is not None and free_bytes <= 0:
        err_msg = (
            f"GATE storage_quota_full: filesystem {probe!r} has 0 bytes free; "
            f"fix: free space or move scratch/output directory."
        )

    if err_msg is None:
        if q_hard is not None and q_hard > 0 and q_used is not None and q_used >= 0.90 * q_hard:
            pct = 100.0 * q_used / q_hard
            warnings_list.append(
                f"storage hard quota at {pct:.1f}% ({_fmt_storage_bytes(q_used)}/"
                f"{_fmt_storage_bytes(q_hard)}) on {probe}"
            )
        elif q_soft is not None and q_soft > 0 and q_used is not None and q_used >= 0.90 * q_soft:
            pct = 100.0 * q_used / q_soft
            hard_tail = (
                f"; hard limit {_fmt_storage_bytes(q_hard)}, {_fmt_storage_bytes(q_room)} remaining"
                if (q_hard is not None and q_hard > 0 and q_room is not None)
                else ""
            )
            warnings_list.append(
                f"storage soft quota at {pct:.1f}% ({_fmt_storage_bytes(q_used)}/"
                f"{_fmt_storage_bytes(q_soft)}{hard_tail}) on {probe}"
            )

    world = max(1, int(world_size) if world_size is not None else _world_size())
    total_need = max(0, int(estimated_bytes or 0))
    if per_rank_bytes is not None:
        need_per_rank = max(0, int(per_rank_bytes))
        if total_need == 0 and need_per_rank > 0:
            total_need = need_per_rank * world
    else:
        need_per_rank = ((total_need + world - 1) // world) if total_need > 0 else 0

    fs_type = fstype_of_path(probe, mounts=mounts)
    if fs_type in _SHARED_FS_TYPES:
        need_for_fs = total_need
    else:
        ranks_local = min(world, _local_ranks_per_node()) if world > 1 else 1
        need_for_fs = need_per_rank * ranks_local

    if err_msg is None and need_for_fs > 0 and effective_free is not None and need_for_fs > effective_free:
        src = "Lustre quota" if (q_room is not None and effective_free == q_room) else "filesystem"
        err_msg = (
            f"GATE storage_insufficient_space: {probe!r} has {_fmt_storage_bytes(effective_free)} "
            f"free ({src}), insufficient for estimated {_fmt_storage_bytes(need_for_fs)} required; "
            f"fix: free space or move scratch/output directory."
        )

    if err_msg is None and check_scratch:
        try:
            validate_scratch_dir(probe, need_per_rank, mounts=mounts, site=site, tmp_dir=tmp_dir)
        except (RuntimeError, OSError) as exc:
            err_msg = str(exc)

    info_dict = {
        "path": probe,
        "free_bytes": effective_free,
        "quota_room": q_room,
        "quota_used": q_used,
        "quota_soft": q_soft,
        "quota_hard": q_hard,
        "is_shared": bool(fs_type in _SHARED_FS_TYPES),
        "warnings": warnings_list,
    }
    return [err_msg, warnings_list, info_dict]


def _is_node_preflight_probe_rank() -> bool:
    """Elect 1 probe rank per node when a local-rank env var is set, else all ranks."""
    for env_key in ("SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "PMI_LOCAL_RANK"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                return int(raw) == 0
            except ValueError:
                continue
    return True


def preflight_storage_dir(
    path,
    *,
    estimated_bytes: int = 0,
    per_rank_bytes: int | None = None,
    world_size: int | None = None,
    check_scratch: bool = False,
    stage: str = "startup.storage_preflight",
    lfs_timeout_s: float = 3.0,
    mounts=None,
    site=None,
    tmp_dir: str | None = None,
) -> dict:
    """Fast (<5 ms) rank-0-broadcast startup storage, quota, and scratch preflight.

    Runs on rank 0 when distributed (via :func:`file_io.paths._rank0_fs_read`,
    zero JAX import when JAX is not loaded), seeds ``_LFS_QUOTA_CACHE`` on all
    ranks from rank 0's broadcast payload, verifies node-local filesystems once
    per node via ``agree_io_error`` when ``not is_shared`` and ``P > 1``, and
    raises ``RuntimeError`` symmetrically on all ranks for
    ``GATE storage_unwritable``, ``GATE storage_quota_full``,
    ``GATE storage_insufficient_space``, or tmpfs/DVS scratch refusals.

    ``estimated_bytes`` is the P-rank aggregate estimate; ``per_rank_bytes`` (when
    given) supplies the per-rank spill size passed to :func:`validate_scratch_dir`
    and scaled by local ranks per node on node-local filesystems.
    """
    empty = {
        "path": "",
        "free_bytes": None,
        "quota_used": None,
        "quota_soft": None,
        "quota_hard": None,
        "warnings": [],
    }
    if path is None:
        return empty
    try:
        raw = os.fspath(path)
    except TypeError:
        return empty
    if not isinstance(raw, str):
        return empty
    stripped = raw.strip()
    if (
        not stripped
        or stripped in ("-", "NUL")
        or (stripped.startswith("<") and stripped.endswith(">"))
        or os.path.normpath(stripped) == os.path.normpath(os.devnull)
    ):
        return empty

    def _probe():
        return _preflight_storage_dir_local(
            stripped,
            estimated_bytes=int(estimated_bytes or 0),
            per_rank_bytes=(None if per_rank_bytes is None else int(per_rank_bytes)),
            world_size=(None if world_size is None else int(world_size)),
            check_scratch=bool(check_scratch),
            lfs_timeout_s=float(lfs_timeout_s),
            mounts=mounts,
            site=site,
            tmp_dir=tmp_dir,
        )

    err_msg, warnings_list, info_dict = _rank0_fs_read(stripped, stage=str(stage), read=_probe)
    if err_msg is not None:
        raise RuntimeError(str(err_msg))
    info_dict = dict(info_dict)
    info_dict["warnings"] = list(warnings_list or ())

    # Seed per-rank _LFS_QUOTA_CACHE from Rank 0's broadcast payload so peer ranks
    # never fork `lfs quota` during later lazy scratch opens.
    q_tuple = (
        info_dict.get("quota_room"),
        info_dict.get("quota_used"),
        info_dict.get("quota_soft"),
        info_dict.get("quota_hard"),
    )
    if any(v is not None for v in q_tuple):
        local_fs_id = int(_dev_of_path(_existing_dir(stripped)) or 0)
        uid = int(os.getuid()) if hasattr(os, "getuid") else 0
        with _LFS_QUOTA_LOCK:
            _LFS_QUOTA_CACHE[(local_fs_id, uid)] = (
                time.monotonic(),
                tuple(None if v is None else int(v) for v in q_tuple),
            )

    # For node-local filesystems (e.g. Frontier /mnt/bb/$USER) at P > 1, verify
    # every compute node (1 probe rank per node) and agree symmetrically across all ranks.
    is_shared = bool(info_dict.get("is_shared", True))
    if (not is_shared) and _world_size() > 1:
        local_err: BaseException | None = None
        if _current_rank() != 0 and _is_node_preflight_probe_rank():
            try:
                loc_err_msg, _loc_warns, _loc_info = _preflight_storage_dir_local(
                    stripped,
                    estimated_bytes=int(estimated_bytes or 0),
                    per_rank_bytes=(None if per_rank_bytes is None else int(per_rank_bytes)),
                    world_size=(None if world_size is None else int(world_size)),
                    check_scratch=bool(check_scratch),
                    lfs_timeout_s=0.0,
                    mounts=mounts,
                    site=site,
                    tmp_dir=tmp_dir,
                )
                if loc_err_msg is not None:
                    local_err = RuntimeError(str(loc_err_msg))
            except BaseException as exc:  # noqa: BLE001
                local_err = exc
        from common.collectives import agree_io_error

        agree_io_error(local_err, path=stripped, stage=f"{stage}.node_local")

    return info_dict


# ---------------------------------------------------------------------------
# RankLocalScratchFile: single battle-tested rank-local scratch primitive
# ---------------------------------------------------------------------------


def _release_promised_state(state: list) -> None:
    """Decrement shared ``_PROMISED`` / ``_PROMISED_BY_DEV`` / ``_PROMISED_TMPFS`` ledgers."""
    p_bytes = int(state[4]) if len(state) > 4 else 0
    p_tmpfs = int(state[5]) if len(state) > 5 else 0
    st_dev = state[6] if len(state) > 6 else None
    if p_bytes or p_tmpfs:
        with _PROMISE_LOCK:
            if p_bytes:
                _PROMISED[0] = max(0, _PROMISED[0] - p_bytes)
                _adjust_dev_promised_locked(st_dev, -p_bytes)
                state[4] = 0
            if p_tmpfs:
                _PROMISED_TMPFS[0] = max(0, _PROMISED_TMPFS[0] - p_tmpfs)
                state[5] = 0


def _close_fd_state(state: list) -> None:
    """GC finalizer holding ONLY ``[fd, path, unlinked, counted, promised, promised_tmpfs, st_dev, created_file]`` (never ``self``)."""
    fd, state[0] = state[0], None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
    path = state[1]
    created_file = bool(state[7]) if len(state) > 7 else True
    if path is not None:
        with _SCRATCH_LOCK:
            _ATEXIT_UNLINK_PATHS.discard(path)
        if created_file and not state[2]:
            try:
                if os.path.lexists(path):
                    os.unlink(path)
            except OSError:
                pass
            state[2] = True
    if state[3]:
        state[3] = False
        global _ACTIVE_SCRATCH_COUNT
        with _SCRATCH_LOCK:
            _ACTIVE_SCRATCH_COUNT = max(0, _ACTIVE_SCRATCH_COUNT - 1)
    if len(state) > 8 and state[8]:
        state[8] = False
        release_shared_stripe_pool()
    _release_promised_state(state)


class CollectiveIOGuard:
    """Single transferable lifecycle contract for collective async/deferred I/O.

    Enforces: (1) sticky error latch in ``_io_err`` under ``_io_lock``,
    (2) unconditional symmetric ``agree_io`` on all ranks (preserving failing
    rank's original ``context_error`` traceback), (3) leak-free idempotent
    ``close()`` draining workers and releasing resources once before unconditional
    collective agreement, and (4) canonical ``__exit__`` forwarding ``context_error=exc``.
    """

    _collective_close: bool = True

    def _init_io_guard(
        self, *, io_path: str, io_stage_prefix: str, collective_close: bool = True,
    ) -> None:
        from common.collectives import exception_mark
        self._exception_at_open = exception_mark()
        self._io_lock = threading.Lock()
        self._io_err: BaseException | None = None
        self._io_closed: bool = False
        self._io_agreed_close: bool = False
        self._io_path: str = str(io_path)
        self._io_stage_prefix: str = str(io_stage_prefix)
        self._collective_close: bool = bool(collective_close)

    def record_io_error(self, exc: BaseException) -> None:
        with self._io_lock:
            if self._io_err is None:
                self._io_err = exc

    def current_io_error(self) -> BaseException | None:
        with self._io_lock:
            return self._io_err

    def _closing_because_of(self, context_error):
        """``context_error``, or the exception a close in a ``finally`` runs in and was not told of."""
        if context_error is not None:
            return context_error
        from common.collectives import exception_since
        return exception_since(getattr(self, "_exception_at_open", None))

    def clear_io_error(self, expected: BaseException | None = None) -> None:
        """Clear latched ``_io_err`` once agreed across ranks (only if matching ``expected`` when given)."""
        with self._io_lock:
            if expected is None or self._io_err is expected:
                self._io_err = None

    def _drain_io_workers(self) -> None:
        """Subclass hook: wait/cancel in-flight futures; record failures via record_io_error()."""

    def _release_io_resources(self) -> None:
        """Subclass hook: close fds, munmap, clear host buffers (must be idempotent)."""

    def agree_io(
        self,
        stage: str,
        *,
        context_error: BaseException | None = None,
        extra_error: BaseException | None = None,
        full_stage: str | None = None,
    ) -> None:
        from common.collectives import agree_io_error, leave_io_agreement, process_count

        err = self.current_io_error() or extra_error or context_error
        stage_name = full_stage if full_stage is not None else (
            stage if "." in stage else f"{self._io_stage_prefix}.{stage}"
        )
        try:
            if (context_error is not None and context_error is sys.exc_info()[1]
                    and process_count() > 1):
                leave_io_agreement(err, path=self._io_path, stage=stage_name)
            else:
                agree_io_error(err, path=self._io_path, stage=stage_name)
        except RuntimeError:
            if context_error is None:
                raise
        finally:
            if err is not None:
                with self._io_lock:
                    if self._io_err is err:
                        self._io_err = None

    def close(
        self,
        *,
        context_error: BaseException | None = None,
        agree: bool | None = None,
        suppress_error: bool = False,
        stage: str = "close",
    ) -> None:
        context_error = self._closing_because_of(context_error)
        do_agree = self._collective_close if agree is None else bool(agree)
        if not self._io_closed:
            try:
                self._drain_io_workers()
            except BaseException as exc:  # noqa: BLE001
                self.record_io_error(exc)
            finally:
                try:
                    self._release_io_resources()
                except BaseException as exc:  # noqa: BLE001
                    self.record_io_error(exc)
                self._io_closed = True
        if suppress_error:
            return
        if do_agree:
            try:
                self.agree_io(stage, context_error=context_error)
            finally:
                self._io_agreed_close = True
        elif context_error is None:
            err = self.current_io_error()
            if err is not None:
                raise err

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._io_agreed_close:
            return
        self.close(context_error=exc)


class RankLocalScratchFile(CollectiveIOGuard):
    """Rank-local binary scratch file enforcing all 7 LORRAX survival invariants."""

    def __init__(
        self, *, scratch_dir: str | None = None, tag: str = "scratch",
        agree_prefix: str = "rank_local_scratch", agree_key: str | None = None,
        filename_prefix: str | None = None, explicit_path: str | None = None,
        total_bytes: int = 0, max_stage_bytes: int = _DEFAULT_STAGE_BYTES,
        stripe_workers: int = 4, stripe_count: int | None = None,
        unlink_on_open: bool = True, direct: bool = False, use_fallocate: bool = False,
        mounts=None, site=None, tmp_dir: str | None = None,
        track_promised: bool = True, check_free_space: bool = True, collective_close: bool = True,
        agree: bool | None = None,
    ) -> None:
        self._total_bytes = max(0, int(total_bytes))
        self.max_stage_bytes = max(_ALIGN_BYTES, int(max_stage_bytes))
        self._stripe_count_explicit = None if stripe_count is None else max(1, int(stripe_count))
        if self._stripe_count_explicit is not None:
            sc_eff = self._stripe_count_explicit
        else:
            try:
                sc_eff = max(1, int(rank_local_stripe_policy()[0]))
            except Exception:  # noqa: BLE001
                sc_eff = 4
        self._stripe_count = sc_eff
        self._stripe_workers_req = int(stripe_workers)
        # Initial conservative cap; refined with scratch_dir fstype once validated below.
        self._stripe_workers = capped_stripe_workers(min(self._stripe_workers_req, min(4, sc_eff)))
        self._is_nvme_local_fs = False
        self._unlink_on_open = bool(unlink_on_open)
        self._want_direct = bool(direct)
        self._direct = False
        self._use_fallocate = bool(use_fallocate)
        self.reserved = False
        self._mounts, self._site, self._tmp_dir = mounts, site, tmp_dir
        self._track_promised = bool(track_promised)
        self._check_free_space = bool(check_free_space)

        rank = _current_rank()
        pid = int(os.getpid())
        uid = int(os.getuid()) if hasattr(os, "getuid") else 0
        with _SCRATCH_LOCK:
            seq = next(_SCRATCH_SEQ)
        safe_tag = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(tag or "scratch"))[:32]
        if explicit_path is not None:
            self.path = os.path.abspath(os.fspath(explicit_path))
            dir_arg = os.path.dirname(self.path) or "."
        else:
            dir_arg = scratch_dir
        resolved_agree_key = (
            str(agree_key) if (agree_key is not None and str(agree_key)) else f"{agree_prefix}:{safe_tag}:logical"
        )
        self._init_io_guard(
            io_path=resolved_agree_key, io_stage_prefix=str(agree_prefix), collective_close=bool(collective_close),
        )
        do_agree_init = (
            bool(agree)
            if agree is not None
            else (bool(collective_close) and _world_size() > 1)
        )
        val_err: BaseException | None = None
        validated_dir: str | None = None
        try:
            validated_dir = validate_scratch_dir(
                dir_arg, self._total_bytes, mounts=mounts, site=site, tmp_dir=tmp_dir,
            )
        except BaseException as exc:  # noqa: BLE001
            val_err = exc
        if do_agree_init:
            self.agree_io("init", context_error=val_err)
        if val_err is not None:
            raise val_err
        assert validated_dir is not None
        self._scratch_dir = validated_dir
        fs_t = fstype_of_path(self._scratch_dir, mounts=self._mounts)
        self._is_nvme_local_fs = bool(fs_t is not None and fs_t not in _SHARED_FS_TYPES)
        self._stripe_workers = capped_stripe_workers(
            min(self._stripe_workers_req, 4 if self._is_nvme_local_fs else min(4, self._stripe_count)),
            path=self._scratch_dir,
            mounts=self._mounts,
        )
        if explicit_path is None:
            fname_pfx = filename_prefix or f".lorrax_{safe_tag}"
            self.path = os.path.join(self._scratch_dir, f"{fname_pfx}_r{rank}_{pid}_{uid}_{seq}.bin")
        self._lock = self._io_lock
        self._fd_lock = threading.Lock()
        self._fd: int | None = None
        self._unlinked = False

        # Per-file FIFO lanes on shared bounded pools (ZERO per-instance threads).
        self._write_lane = SerialLane(_get_shared_io_pool)
        self._read_lane = SerialLane(_get_shared_io_pool)
        self._pending_writes: list[tuple[int, int, int, Future]] = []
        self._in_flight_write_bytes: int = 0
        self._pending_reads: list[tuple[int, int, Future]] = []
        self._hint_fut: Future | None = None
        self._trailing_lock = threading.Lock()
        self._dirty_extents: list[tuple[int, int]] = []
        self._unevicted_bytes: int = 0

        # [fd, path, unlinked, counted, promised_bytes, promised_tmpfs_bytes, st_dev, created_file, stripe_pool_held]
        # — NEVER holds a reference to self.
        self._fd_state: list = [None, self.path, False, False, 0, 0, _dev_of_path(self._scratch_dir), False, False]
        self._finalizer = weakref.finalize(self, _close_fd_state, self._fd_state)

    def _set_io_err(self, value: BaseException | None) -> None:
        with self._io_lock:
            self._io_err = value

    created_file = property(lambda self: bool(self._fd_state[7]))
    scratch_dir = property(lambda self: self._scratch_dir)
    fd = property(lambda self: self._fd)
    direct = property(lambda self: self._direct, lambda self, v: setattr(self, "_direct", bool(v)))
    unlinked = property(lambda self: self._unlinked)
    agree_key = property(lambda self: self._io_path, lambda self, v: setattr(self, "_io_path", str(v)))
    _closed = property(lambda self: self._io_closed, lambda self, v: setattr(self, "_io_closed", bool(v)))
    closed = property(lambda self: self._io_closed)

    @property
    def _dirty_span(self) -> tuple[int, int] | None:
        """Bounding span of tracked ``_dirty_extents`` (or ``None`` when empty)."""
        with self._trailing_lock:
            extents = self._dirty_extents
            if not extents:
                return None
            return (extents[0][0], extents[-1][1])
    total_bytes = property(lambda self: self._total_bytes)
    in_flight_write_bytes = property(lambda self: int(self._in_flight_write_bytes))
    worker_err = property(lambda self: self.current_io_error(), _set_io_err)
    _worker_err = worker_err
    record_err = CollectiveIOGuard.record_io_error

    def stripe_pool(self, op_bytes: int = 0) -> ThreadPoolExecutor | None:
        if self._stripe_workers <= 1 or (op_bytes > 0 and int(op_bytes) <= _DEFAULT_STRIPE_BYTES):
            return None
        use_nvme = bool(self._is_nvme_local_fs)
        with self._fd_lock:
            if self._closed:
                return None
            already_held = bool(self._fd_state[8])
        if already_held:
            return (
                _get_shared_nvme_stripe_pool(path=self._scratch_dir, mounts=self._mounts)
                if use_nvme else _get_shared_stripe_pool()
            )
        # Acquire shared stripe pool OUTSIDE self._fd_lock to avoid AB-BA lock
        # inversion with worker threads calling _switch_to_buffered(fd).
        pool = (
            acquire_shared_nvme_stripe_pool(path=self._scratch_dir, mounts=self._mounts)
            if use_nvme else acquire_shared_stripe_pool()
        )
        release_extra = False
        with self._fd_lock:
            if self._closed:
                release_extra = True
                pool = None
            elif self._fd_state[8]:
                release_extra = True
            else:
                self._fd_state[8] = True
        if release_extra:
            release_shared_stripe_pool()
        return pool

    def _validate_and_check_space(
        self, nbytes: int, *, existing_promise_bytes: int = 0, existing_tmpfs_bytes: int = 0,
    ) -> None:
        validate_scratch_dir(
            self._scratch_dir, nbytes,
            mounts=self._mounts, site=self._site, tmp_dir=self._tmp_dir,
            existing_tmpfs_bytes=existing_tmpfs_bytes,
        )
        if self._check_free_space and nbytes > 0:
            check_scratch_free_space(
                self._scratch_dir, nbytes,
                existing_promise_bytes=existing_promise_bytes, mounts=self._mounts,
            )

    def _reserve_or_truncate(self, fd: int, nbytes: int) -> bool:
        if nbytes <= 0:
            return False
        if self._use_fallocate:
            reserved = fallocate_fd(fd, nbytes)
            if not reserved:
                os.ftruncate(fd, nbytes)
            return reserved
        os.ftruncate(fd, nbytes)
        return False

    def _reserve_or_truncate_and_promise(self, fd: int, nbytes: int, *, reserve: bool = True) -> bool:
        reserved = self._reserve_or_truncate(fd, nbytes) if reserve else self.reserved
        if self._track_promised:
            new_p = 0 if (reserved or nbytes <= 0) else int(nbytes)
            is_tmpfs = nbytes > 0 and fstype_of_path(self._scratch_dir, mounts=self._mounts) in ("tmpfs", "ramfs")
            new_tmpfs = int(nbytes) if is_tmpfs else 0
            old_p, old_tmpfs = int(self._fd_state[4]), int(self._fd_state[5])
            if new_p or new_tmpfs or old_p or old_tmpfs:
                st_dev = self._fd_state[6] if (old_p and self._fd_state[6] is not None) else _dev_of_path(self._scratch_dir)
                with _PROMISE_LOCK:
                    _PROMISED[0] = max(0, _PROMISED[0] - old_p) + new_p
                    _adjust_dev_promised_locked(st_dev, new_p - old_p)
                    _PROMISED_TMPFS[0] = max(0, _PROMISED_TMPFS[0] - old_tmpfs) + new_tmpfs
                    self._fd_state[4], self._fd_state[5], self._fd_state[6] = new_p, new_tmpfs, st_dev
        return reserved

    def ensure_open(self, *, record_err: bool = False) -> int | None:
        """Lazily create, prestripe, reserve/truncate, and optionally unlink the scratch file."""
        if self._closed:
            raise RuntimeError(f"RankLocalScratchFile({self.path!r}) is already closed")
        if self._fd is not None:
            return self._fd
        with self._fd_lock:
            if self._closed:
                raise RuntimeError(f"RankLocalScratchFile({self.path!r}) is already closed")
            if self._fd is not None:
                return self._fd
            try:
                self._validate_and_check_space(self._total_bytes)
                flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
                direct_ok = False
                fd = -1
                existed_before = False
                for attempt in range(3):
                    os.makedirs(self._scratch_dir, exist_ok=True)
                    _register_shard_bucket_for_atexit(self._scratch_dir)
                    existed_before = os.path.lexists(self.path)
                    if self._total_bytes > 0:
                        try:
                            sc, ss = rank_local_stripe_policy()
                            if self._stripe_count_explicit is None:
                                self._stripe_count = max(1, int(sc))
                                if not self._is_nvme_local_fs:
                                    self._stripe_workers = capped_stripe_workers(
                                        min(self._stripe_workers, min(4, self._stripe_count)),
                                        path=self._scratch_dir,
                                        mounts=self._mounts,
                                    )
                            _dispatch_prestripe(self.path, stripe_count=sc, stripe_size=ss)
                        except (OSError, RuntimeError, ValueError):
                            pass
                    try:
                        if self._want_direct and hasattr(os, "O_DIRECT"):
                            try:
                                fd, direct_ok = os.open(self.path, flags | os.O_DIRECT, 0o600), True
                            except OSError as o_exc:
                                if o_exc.errno == errno.ENOENT and attempt < 2:
                                    raise
                                record_io_health("o_direct_open_fallbacks")
                                fd, direct_ok = os.open(self.path, flags, 0o600), False
                        else:
                            fd, direct_ok = os.open(self.path, flags, 0o600), False
                        break
                    except OSError as open_exc:
                        if open_exc.errno == errno.ENOENT and attempt < 2:
                            continue
                        if not existed_before and os.path.lexists(self.path):
                            try:
                                os.unlink(self.path)
                            except OSError:
                                pass
                        raise
                    except BaseException:
                        if not existed_before and os.path.lexists(self.path):
                            try:
                                os.unlink(self.path)
                            except OSError:
                                pass
                        raise
                unlinked = False
                try:
                    reserved = self._reserve_or_truncate(fd, self._total_bytes)
                    if self._unlink_on_open:
                        try:
                            os.unlink(self.path)
                            unlinked = True
                        except OSError:
                            unlinked = False
                except BaseException:
                    for cleanup in (lambda: os.close(fd), lambda: os.unlink(self.path) if os.path.lexists(self.path) else None):
                        try:
                            cleanup()
                        except OSError:
                            pass
                    raise
            except (OSError, RuntimeError) as exc:
                if record_err:
                    self.record_err(exc)
                    return None
                raise

            self._fd, self._direct, self.reserved, self._unlinked = fd, direct_ok, reserved, unlinked
            self._fd_state[0], self._fd_state[2], self._fd_state[7] = fd, unlinked, True
            global _ACTIVE_SCRATCH_COUNT
            with _SCRATCH_LOCK:
                if not self._fd_state[3]:
                    self._fd_state[3] = True
                    _ACTIVE_SCRATCH_COUNT += 1
                if not unlinked:
                    _ATEXIT_UNLINK_PATHS.add(self.path)
            self._reserve_or_truncate_and_promise(fd, self._total_bytes, reserve=False)
            return fd

    def _switch_to_buffered(self, fd: int) -> None:
        """Clear ``O_DIRECT`` in place via ``fcntl(F_SETFL)`` (zero ``/proc/self/fd`` reopen)."""
        switched = False
        with self._fd_lock:
            if self._direct and fd == self._fd:
                o_direct = getattr(os, "O_DIRECT", 0)
                if o_direct:
                    try:
                        fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) & ~o_direct)
                    except OSError:
                        pass
                self._direct = False
                switched = True
        if switched:
            record_io_health("o_direct_einval_fallbacks")

    def _trailing_evict_after_write(
        self, fd: int, off: int, nbytes: int, *, force_evict: bool = False,
    ) -> None:
        """2-slot trailing window with bounded dirty-page-cache ceiling (<= 256 MiB/rank).

        Always kicks non-blocking OST writeback unconditionally. Tracks a bounded list of
        coalesced contiguous dirty extents ``_dirty_extents`` (merging only gaps <= 4 MiB)
        and ``_unevicted_bytes`` so disjoint writes never span unrelated interior ranges
        while entering pressure or reaching the 256 MiB ceiling never orphans prior writes.
        """
        nb = int(nbytes)
        if self._direct or nb <= 0:
            return
        lo_i = int(off)
        hi_i = lo_i + nb
        sync_file_range_kick(fd, lo_i, nb)
        do_evict = _should_evict_page_cache(force_evict=force_evict)
        cap = int(_UNEVICTED_DIRTY_CAP_BYTES)
        evict_list: list[tuple[int, int]] = []
        with self._trailing_lock:
            prev_extents = self._dirty_extents
            prev_bytes = self._unevicted_bytes
            new_bytes = prev_bytes + nb
            if do_evict and nb < cap:
                # 2-slot trailing overlap under pressure: evict full accumulated prior
                # extents (zero orphans) while the just-kicked range sits in the trailing slot.
                evict_list = prev_extents
                self._dirty_extents = [(lo_i, hi_i)]
                self._unevicted_bytes = nb
            elif do_evict or new_bytes >= cap:
                # Reached 256 MiB dirty cap (or single write >= cap): evict coalesced extents & reset.
                evict_list = _append_dirty_extent(prev_extents, lo_i, hi_i)
                self._dirty_extents = []
                self._unevicted_bytes = 0
            else:
                next_extents = _append_dirty_extent(prev_extents, lo_i, hi_i)
                if len(next_extents) > _MAX_DIRTY_EXTENTS:
                    # Keep extent list strictly bounded without spanning large gaps.
                    evict_list = prev_extents
                    self._dirty_extents = [(lo_i, hi_i)]
                    self._unevicted_bytes = nb
                else:
                    self._dirty_extents = next_extents
                    self._unevicted_bytes = new_bytes
        for ev_lo, ev_hi in evict_list:
            if ev_hi > ev_lo:
                evict_written_range(fd, ev_lo, ev_hi - ev_lo)

    def record_deferred_dirty(self, fd: int, lo: int, hi: int, nbytes: int) -> None:
        """Track deferred (subtile/column/diag) writes into the unified <= 256 MiB dirty ledger."""
        nb = int(nbytes)
        lo_i, hi_i = int(lo), int(hi)
        if self._direct or nb <= 0 or hi_i <= lo_i:
            return
        sync_file_range_kick(fd, lo_i, hi_i - lo_i)
        cap = int(_UNEVICTED_DIRTY_CAP_BYTES)
        evict_extents: list[tuple[int, int]] = []
        with self._trailing_lock:
            prev_extents = self._dirty_extents
            next_extents = _append_dirty_extent(prev_extents, lo_i, hi_i)
            next_bytes = self._unevicted_bytes + nb
            if next_bytes >= cap:
                evict_extents = next_extents
                self._dirty_extents = []
                self._unevicted_bytes = 0
            elif len(next_extents) > _MAX_DIRTY_EXTENTS:
                evict_extents = prev_extents
                self._dirty_extents = [(lo_i, hi_i)]
                self._unevicted_bytes = nb
            else:
                self._dirty_extents = next_extents
                self._unevicted_bytes = next_bytes
        if evict_extents:
            for ev_lo, ev_hi in evict_extents:
                if ev_hi > ev_lo:
                    sync_file_range_kick(fd, ev_lo, ev_hi - ev_lo)
            for ev_lo, ev_hi in evict_extents:
                if ev_hi > ev_lo:
                    evict_written_range(fd, ev_lo, ev_hi - ev_lo)

    def flush_trailing_eviction(self, *, force_evict: bool = False) -> None:
        """Drain and evict all trailing dirty extents (if any)."""
        fd = self._fd
        do_evict = _should_evict_page_cache(force_evict=force_evict)
        cap = int(_UNEVICTED_DIRTY_CAP_BYTES)
        with self._trailing_lock:
            prev_extents = self._dirty_extents
            prev_bytes = self._unevicted_bytes
            if prev_extents and (do_evict or prev_bytes >= cap):
                self._dirty_extents = []
                self._unevicted_bytes = 0
            else:
                prev_extents = []
        if prev_extents and fd is not None and not self._direct:
            for ev_lo, ev_hi in prev_extents:
                if ev_hi > ev_lo:
                    evict_written_range(fd, ev_lo, ev_hi - ev_lo)

    def _direct_aware_io(
        self, dispatch_name: str, fd: int, arr, file_offset: int, nbytes: int,
        stripe_pool: ThreadPoolExecutor | None,
    ) -> None:
        dispatch_fn = globals()[dispatch_name]
        was_direct = self._direct
        try:
            dispatch_fn(fd, arr, file_offset, nbytes, stripe_pool=stripe_pool)
        except OSError as exc:
            if exc.errno != errno.EINVAL or not was_direct:
                raise
            self._switch_to_buffered(fd)
            dispatch_fn(fd, arr, file_offset, nbytes, stripe_pool=stripe_pool)

    def _pwrite_direct_aware(
        self, fd: int, src_arr, file_offset: int, nbytes: int, *,
        stripe_pool: ThreadPoolExecutor | None = None, evict: bool = True,
    ) -> None:
        self._direct_aware_io("_dispatch_pwrite_parallel", fd, src_arr, file_offset, nbytes, stripe_pool)
        if evict and not self._direct:
            self._trailing_evict_after_write(fd, file_offset, nbytes)

    def _pread_direct_aware(
        self, fd: int, dst_arr, file_offset: int, nbytes: int, *,
        stripe_pool: ThreadPoolExecutor | None = None,
    ) -> None:
        self._direct_aware_io("_dispatch_pread_parallel", fd, dst_arr, file_offset, nbytes, stripe_pool)

    # ------------------------------------------------------------------
    # Range-tracked pending writes & pending reads (Invariant 7)
    # ------------------------------------------------------------------

    def _drain_futures(self, futs: list[Future]) -> None:
        if not futs:
            return
        try:
            for fut in futs:
                try:
                    fut.result()
                except BaseException as exc:  # noqa: BLE001
                    self.record_err(exc)
        finally:
            wait(futs)

    @staticmethod
    def _split_overlapping(entries: list, lo: int, hi: int) -> tuple[list, list]:
        lo_i, hi_i = int(lo), int(hi)
        keep: list = []
        match: list = []
        for entry in entries:
            (match if (entry[0] < hi_i and lo_i < entry[1]) else keep).append(entry)
        return keep, match

    def track_write(self, lo: int, hi: int, nbytes: int, fut: Future) -> None:
        nb = max(0, int(nbytes))
        self._pending_writes.append((int(lo), int(hi), nb, fut))
        self._in_flight_write_bytes += nb

    def track_read(self, lo: int, hi: int, fut: Future) -> None:
        self._pending_reads.append((int(lo), int(hi), fut))

    def untrack_read(self, fut: Future) -> None:
        if self._pending_reads:
            self._pending_reads = [e for e in self._pending_reads if e[2] is not fut]

    def wait_writes_overlapping(self, lo: int, hi: int) -> None:
        """Drain ONLY pending writes whose byte span overlaps ``[lo, hi)``."""
        if not self._pending_writes:
            return
        self._pending_writes, match = self._split_overlapping(self._pending_writes, lo, hi)
        for entry in match:
            self._in_flight_write_bytes = max(0, self._in_flight_write_bytes - entry[2])
        self._drain_futures([e[3] for e in match])

    def wait_reads_overlapping(self, lo: int, hi: int) -> None:
        """Drain ONLY pending reads whose byte span overlaps ``[lo, hi)``."""
        if not self._pending_reads:
            return
        self._pending_reads, match = self._split_overlapping(self._pending_reads, lo, hi)
        self._drain_futures([e[2] for e in match])

    def drain_writes_until_budget(self, incoming_bytes: int, cap: int | None = None) -> None:
        """Drain oldest writes until ``in_flight_write_bytes + incoming_bytes <= cap``."""
        need = max(0, int(incoming_bytes))
        limit = max(need, int(self.max_stage_bytes if cap is None else cap))
        popped: list[Future] = []
        while self._pending_writes and (self._in_flight_write_bytes + need > limit):
            entry = self._pending_writes.pop(0)
            self._in_flight_write_bytes = max(0, self._in_flight_write_bytes - entry[2])
            popped.append(entry[3])
        self._drain_futures(popped)

    def drain_all_writes(self) -> None:
        entries, self._pending_writes, self._in_flight_write_bytes = self._pending_writes, [], 0
        self._drain_futures([e[3] for e in entries])

    def drain_all_reads(self) -> None:
        entries, self._pending_reads = self._pending_reads, []
        self._drain_futures([e[2] for e in entries])

    def drain_hints(self) -> None:
        fut, self._hint_fut = self._hint_fut, None
        if fut is None:
            return
        try:
            try:
                fut.result()
            except (OSError, RuntimeError):
                pass
        finally:
            wait([fut])

    def advise_willneed(self, ranges: Sequence[tuple[int, int]], *, max_bytes: int | None = None) -> None:
        if self._closed or self._fd is None:
            return
        self.drain_hints()
        self._hint_fut = advise_willneed_bounded(
            self._fd, ranges, max_bytes=self.max_stage_bytes if max_bytes is None else int(max_bytes),
        )

    def advise_dontneed(self, ranges: Sequence[tuple[int, int]], *, force_evict: bool = False) -> None:
        if self._closed or self._fd is None or not _should_evict_page_cache(force_evict=force_evict):
            return
        self.drain_hints()
        self._hint_fut = advise_dontneed_ranges(self._fd, ranges)

    # ------------------------------------------------------------------
    # High-level read/write submission with automatic range safety
    # ------------------------------------------------------------------

    def submit_write_segments(
        self, segments: Sequence[tuple[int, np.ndarray, int]], *,
        evict: bool = True, budget_cap: int | None = None,
    ) -> Future | None:
        """Serialize one or more contiguous ``(file_off, arr_c, nbytes)`` writes on ``_write_lane``."""
        segs = tuple((int(o), a, int(nb)) for o, a, nb in segments if int(nb) > 0)
        if not segs:
            return None
        lo, hi = min(o for o, _, _ in segs), max(o + nb for o, _, nb in segs)
        total_nb = sum(nb for _, _, nb in segs)
        sp = self.stripe_pool(max(nb for _, _, nb in segs))

        def _do_write(fd: int) -> None:
            for off, arr_c, nb in segs:
                self._pwrite_direct_aware(fd, arr_c, off, nb, stripe_pool=sp, evict=evict)

        return self.submit_write_fn(lo, hi, total_nb, _do_write, budget_cap=budget_cap)

    def submit_write_fn(
        self, lo: int, hi: int, nbytes: int, fn: Callable[[int], None], *, budget_cap: int | None = None,
    ) -> Future | None:
        """Serialize a custom write worker ``fn(fd)`` operating on ``[lo, hi)`` on ``_write_lane``."""
        fd = self.ensure_open(record_err=True)
        if fd is None:
            return None
        self.wait_reads_overlapping(lo, hi)
        self.drain_writes_until_budget(nbytes, budget_cap)
        fut = self._write_lane.submit(fn, fd)
        self.track_write(lo, hi, nbytes, fut)
        return fut

    def write_sync(self, src_arr, file_offset: int, nbytes: int | None = None, *, evict: bool = True) -> None:
        """Synchronously write ``src_arr`` at ``file_offset`` (draining overlapping reads/writes)."""
        nb = int(memoryview(src_arr).cast("B").nbytes) if nbytes is None else int(nbytes)
        if nb <= 0:
            return
        fd = self.ensure_open(record_err=False)
        assert fd is not None
        off = int(file_offset)
        self.wait_reads_overlapping(off, off + nb)
        self.wait_writes_overlapping(off, off + nb)
        self._pwrite_direct_aware(fd, src_arr, off, nb, stripe_pool=self.stripe_pool(nb), evict=evict)

    def submit_read_segments(
        self,
        segments: Sequence[tuple[int, np.ndarray, int]],
        *,
        willneed_range: tuple[int, int] | None = None,
    ) -> Future | None:
        """Submit range-tracked async reads on ``_read_lane`` after draining overlapping writes."""
        segs = tuple((int(o), a, int(nb)) for o, a, nb in segments if int(nb) > 0)
        if not segs:
            return None
        lo, hi = min(o for o, _, _ in segs), max(o + nb for o, _, nb in segs)
        self.wait_writes_overlapping(lo, hi)
        fd = self.ensure_open(record_err=True)
        if fd is None:
            return None
        sp = self.stripe_pool(max(nb for _, _, nb in segs))
        wn = None
        if willneed_range is not None:
            wn_nb = min(int(willneed_range[1]), self.max_stage_bytes, _DEFAULT_STAGE_BYTES)
            if wn_nb > 0:
                wn = (int(willneed_range[0]), wn_nb)

        def _do_read() -> None:
            if wn is not None:
                _dispatch_fadvise_willneed(fd, wn[0], wn[1])
            for off, dst, nb in segs:
                self._pread_direct_aware(fd, dst, off, nb, stripe_pool=sp)

        fut = self._read_lane.submit(_do_read)
        self.track_read(lo, hi, fut)
        return fut

    def finish_read_future(
        self,
        fut: Future | None,
        *,
        dontneed_ranges: Sequence[tuple[int, int]] | None = None,
        agree: bool = False,
        raise_err: bool = True,
        stage: str = "rank_local_scratch.read",
    ) -> None:
        """Await a tracked read future, optionally advise ``DONTNEED``, and check sticky errors."""
        if fut is not None:
            self.untrack_read(fut)
            self._drain_futures([fut])
        if dontneed_ranges and self._fd is not None and not self._direct:
            self.advise_dontneed(dontneed_ranges)
        if agree or raise_err:
            self.check_errors(agree=agree, stage=stage)

    def read_sync(
        self,
        dst_arr,
        file_offset: int,
        nbytes: int | None = None,
        *,
        dontneed: bool = False,
        agree: bool = False,
        raise_err: bool = True,
        stage: str = "rank_local_scratch.read",
    ) -> None:
        """Synchronously read ``nbytes`` after draining overlapping writes and checking sticky errors."""
        nb = int(memoryview(dst_arr).cast("B").nbytes) if nbytes is None else int(nbytes)
        if nb > 0:
            off = int(file_offset)
            self.wait_writes_overlapping(off, off + nb)
            fd = self.ensure_open(record_err=True)
            if fd is not None and self.worker_err is None:
                try:
                    self._pread_direct_aware(fd, dst_arr, off, nb, stripe_pool=self.stripe_pool(nb))
                    if dontneed and not self._direct:
                        self.advise_dontneed(((off, nb),))
                except BaseException as exc:  # noqa: BLE001
                    self.record_err(exc)
        if agree or raise_err:
            self.check_errors(agree=agree, stage=stage)

    # ------------------------------------------------------------------
    # Error agreement, flush, reset, and crash-proof teardown
    # ------------------------------------------------------------------

    def check_errors(self, *, agree: bool = True, stage: str = "rank_local_scratch") -> None:
        """Raise sticky background/open POSIX error (agreed across ranks when ``agree=True``)."""
        if agree:
            self.agree_io(stage, full_stage=stage)
        else:
            err = self.current_io_error()
            if err is not None:
                raise err

    def _drain_local_io(self, *, evict_trailing: bool = True) -> None:
        self.drain_all_writes()
        self.drain_all_reads()
        if evict_trailing:
            try:
                self.flush_trailing_eviction()
            except BaseException as exc:  # noqa: BLE001
                self.record_err(exc)
        else:
            with self._trailing_lock:
                self._dirty_extents = []
                self._unevicted_bytes = 0
        self.drain_hints()

    def flush(self, *, agree: bool = False, stage: str = "rank_local_scratch.flush") -> None:
        """Drain all pending writes, reads, trailing evictions, and hints, then check errors."""
        self._drain_local_io(evict_trailing=True)
        self.check_errors(agree=agree, stage=stage)

    def reset(
        self, new_total_bytes: int, *, agree: bool = True, stage: str = "rank_local_scratch.reset",
    ) -> None:
        """Drain all I/O, truncate the same open fd/inode to ``new_total_bytes``, and agree errors once."""
        if self._closed:
            raise RuntimeError(f"RankLocalScratchFile({self.path!r}) cannot reset after close()")
        # Drain workers and drop dirty tracking WITHOUT blocking OST writeback right before ftruncate(0).
        self._drain_local_io(evict_trailing=False)
        new_nb = max(0, int(new_total_bytes))
        if self.worker_err is None:
            try:
                self._validate_and_check_space(
                    new_nb,
                    existing_promise_bytes=self._fd_state[4],
                    existing_tmpfs_bytes=self._fd_state[5],
                )
            except BaseException as exc:  # noqa: BLE001
                self.record_err(exc)
        if self.worker_err is None:
            self._total_bytes = new_nb
            if self._fd is not None:
                try:
                    os.ftruncate(self._fd, 0)
                    with self._trailing_lock:
                        self._dirty_extents = []
                        self._unevicted_bytes = 0
                    self.reserved = self._reserve_or_truncate_and_promise(self._fd, new_nb, reserve=True)
                except OSError as exc:
                    self.record_err(exc)
            else:
                self.reserved = False
        self.check_errors(agree=agree, stage=stage)

    def _drain_io_workers(self) -> None:
        self._drain_local_io(evict_trailing=False)

    def _release_io_resources(self) -> None:
        if self._fd is not None and self._fd_state[0] is None:
            self._fd_state[0] = self._fd
        if self._unlinked:
            self._fd_state[2] = True
        self._fd = None
        _close_fd_state(self._fd_state)
        self._unlinked = bool(self._fd_state[2])
        if self._finalizer is not None:
            self._finalizer.detach()


def _scratch_prop(attr: str, *, writable: bool = False, cast=None):
    """Build a property delegating ``self.<attr>`` to ``self._scratch.<attr>``."""
    if not writable:
        return property(lambda self: getattr(self._scratch, attr))
    if cast is None:
        return property(
            lambda self: getattr(self._scratch, attr),
            lambda self, v: setattr(self._scratch, attr, v),
        )
    return property(
        lambda self: getattr(self._scratch, attr),
        lambda self, v: setattr(self._scratch, attr, cast(v)),
    )


class RankLocalScratchMixin(CollectiveIOGuard):
    """Shared delegation mixin for stores backed by ``self._scratch: RankLocalScratchFile``."""

    _scratch: RankLocalScratchFile
    _scratch_stage_prefix: str = "rank_local_scratch"

    scratch_dir = _scratch_dir = _scratch_prop("scratch_dir")
    closed = _scratch_prop("closed")
    _fd = _scratch_prop("fd")
    _unlinked = _scratch_prop("unlinked")
    worker_err = _worker_err = _scratch_prop("worker_err", writable=True)
    _collective_close = _scratch_prop("_collective_close", writable=True, cast=bool)
    _io_agreed_close = property(
        lambda self: bool(getattr(self._scratch, "_io_agreed_close", False)),
        lambda self, v: setattr(self._scratch, "_io_agreed_close", bool(v)),
    )

    @property
    def _io_closed(self) -> bool:
        return self._scratch._io_closed

    @_io_closed.setter
    def _io_closed(self, value: bool) -> None:
        if value and not self._scratch._io_closed:
            self._scratch.close(suppress_error=True, agree=False)
        else:
            self._scratch._io_closed = bool(value)

    @property
    def nbytes_disk(self) -> int:
        return int(self._scratch.total_bytes) if (self._scratch.fd is not None and not self._scratch.closed) else 0

    def record_io_error(self, exc: BaseException) -> None:
        self._scratch.record_io_error(exc)

    _record_err = record_io_error

    def current_io_error(self) -> BaseException | None:
        return self._scratch.current_io_error()

    def clear_io_error(self, expected: BaseException | None = None) -> None:
        self._scratch.clear_io_error(expected)

    def _drain_io_workers(self) -> None:
        self._scratch._drain_io_workers()

    def agree_io(
        self,
        stage: str,
        *,
        context_error: BaseException | None = None,
        extra_error: BaseException | None = None,
        full_stage: str | None = None,
    ) -> None:
        st = full_stage if full_stage is not None else (
            stage if "." in stage else f"{self._scratch_stage_prefix}.{stage}"
        )
        self._scratch.agree_io(stage, context_error=context_error, extra_error=extra_error, full_stage=st)

    def _ensure_open(self, *, record_err: bool = True) -> int | None:
        return self._scratch.ensure_open(record_err=record_err)

    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None:
        self._scratch.check_errors(agree=agree, stage=self._scratch_stage_prefix if stage is None else stage)

    def flush(self, *, agree: bool = False) -> None:
        self._scratch.flush(agree=agree, stage=f"{self._scratch_stage_prefix}.flush")


__all__ = [
    "CollectiveIOGuard", "RankLocalScratchFile", "RankLocalScratchMixin", "SerialLane",
    "_ALIGN_BYTES", "_DEFAULT_STAGE_BYTES", "_DEFAULT_STRIPE_BYTES", "_IO_HEALTH",
    "_IO_HEALTH_KEYS", "_IO_HEALTH_LOCK", "_LFS_QUOTA_CACHE",
    "_LFS_QUOTA_LOCK", "_LFS_QUOTA_TTL_S", "_LUSTRE_SHARD_BUCKET_SIZE", "_LUSTRE_SHARD_MIN_RANKS",
    "_NVME_MAX_NODE_THREADS", "_POSIX_IO_CHUNK_BYTES",
    "_PROMISED", "_PROMISED_BY_DEV", "_PROMISED_TMPFS", "_PROMISE_LOCK", "_SHARED_FS_TYPES",
    "_TMPFS_REFUSE_BYTES", "_UNEVICTED_DIRTY_CAP_BYTES", "_adjust_dev_promised_locked", "_base_pread_exact", "_base_pwrite_exact",
    "_cached_lfs_quota_info", "_cached_lfs_quota_room", "_dev_of_path", "_dispatch_fadvise_dontneed", "_dispatch_fadvise_willneed",
    "_dispatch_pread_exact", "_dispatch_pread_parallel", "_dispatch_prestripe",
    "_dispatch_pwrite_exact", "_dispatch_pwrite_parallel", "_get_shared_hint_exec",
    "_get_shared_io_pool", "_get_shared_nvme_stripe_pool", "_get_shared_stripe_pool", "_is_native_byteorder",
    "_nvme_nodes_fit", "_register_shard_bucket_for_atexit", "_should_evict_page_cache", "_try_prune_empty_shard_bucket", "_under_page_cache_pressure", "acquire_shared_io_pool_ref",
    "acquire_shared_nvme_stripe_pool", "acquire_shared_stripe_pool", "advise_dontneed_ranges", "advise_willneed_bounded",
    "align_bytes", "capped_stripe_workers", "check_scratch_free_space", "choose_rank_local_scratch_dir",
    "detach_host_array", "evict_written_range",
    "fadvise_dontneed", "fadvise_willneed", "fallocate_fd", "fstype_of_path",
    "gather_io_health_stats", "io_health_stats", "pread_exact", "pread_parallel", "preflight_storage_dir",
    "promised_scratch_bytes", "promised_tmpfs_bytes",
    "pwrite_exact", "pwrite_parallel", "record_io_health", "release_shared_io_pool_ref", "release_shared_stripe_pool",
    "reset_io_health_stats", "scratch_evict_policy", "sharded_scratch_subdir", "stable_host_id",
    "statvfs_free_bytes", "sync_file_range_flush", "sync_file_range_kick", "validate_scratch_dir",
]
