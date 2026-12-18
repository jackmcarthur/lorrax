"""Shared rank-local async POSIX scratch primitive and process-wide I/O pools.

THIS MODULE IS STRICTLY INTERNAL TO ``src/file_io/`` (L3 substrate).

Owns ONE canonical implementation of all 7 rank-local scratch survival invariants
consumed by :class:`QDiskSpill`, :class:`ZDiskSpill`, and :class:`StreamedBank`
(plus the shared process-wide bounded I/O pools and exact POSIX loops consumed by
:class:`SlabPrefetcher`, :class:`AsyncContiguousH5RowPrefetcher`, and
:class:`_ContigMultiDatasetWriter`):

1. **Lustre striping + tmpfs/DVS guard**: refuses large spills (``> 256 MiB``)
   onto RAM-backed ``tmpfs``/``ramfs`` (``GATE rank_local_scratch_on_tmpfs``) and
   ``> DVS_COLLECTIVE_LIMIT`` spills onto Cray DVS, while allowing small
   ``<= 256 MiB`` unit tests on ``/tmp``; applies
   :func:`file_io.commit_state.rank_local_stripe_policy` via ``prestripe_new_file``.
2. **Crash-proof cleanup (``unlink_on_open=True`` default)**: prestripes, opens,
   truncates/fallocates, and unlinks immediately so SIGKILL / Linux OOM-kill leaves
   zero scratch orphans; attaches ONE ``weakref.finalize`` holding only
   ``[fd, path, unlinked]`` (never ``self``) and registers in fallback ``atexit``
   ONLY when ``not unlinked``.
3. **Real Linux page-cache eviction**: 2-slot trailing ``sync_file_range`` writeback
   kick + wait + ``posix_fadvise(POSIX_FADV_DONTNEED)`` (fixing Linux's dirty-page
   ``DONTNEED`` 0-byte no-op), strictly bounded ``WILLNEED <= min(max_stage_bytes, 512 MiB)``,
   post-read ``DONTNEED``, and in-place ``fcntl(F_SETFL, fl & ~O_DIRECT)`` fallback
   on ``EINVAL`` activating buffered eviction (zero ``/proc/self/fd`` reopen).
4. **Exact POSIX loops + shared ``detach_host_array``**: ONE ``pread_exact`` and
   ONE ``pwrite_exact`` (both checking ``<= 0`` -> ``OSError``), parallel striping on
   the shared pool, and zero-copy GPU / multi-threaded ``_parallel_copy_2d`` CPU host
   detachment.
5. **Sticky error agreement & deadlock immunity**: rank/PID-independent ``agree_key``,
   capturing ``OSError`` in ``ensure_open``, ``reset``, and sync/async I/O into
   sticky ``worker_err`` so ``agree_io_error`` runs uniformly without peer hangs.
6. **Zero per-instance / per-tile ``ThreadPoolExecutor`` churn**: per-file FIFO
   :class:`SerialLane` backed by ONE bounded process-wide I/O pool, ONE bounded
   4-worker stripe pool, and ONE 1-worker hint executor.
7. **Range-tracked ``_pending_writes`` AND ``_pending_reads``**: drains overlapping
   reads before write/reset/ftruncate, drains overlapping writes before read, and
   always checks sticky ``worker_err`` after waiting for writes before returning read data.
"""
from __future__ import annotations

import atexit
import ctypes
import errno
import fcntl
import itertools
import os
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
    CPU_SCAN_CHUNK_BYTES,
    IO_STRIPE_BYTES,
    PJRT_DOUBLE_BUF_BYTES,
    PJRT_H2D_CHUNK_BYTES,
)

from .commit_state import prestripe_new_file, rank_local_stripe_policy
from .paths import DVS_COLLECTIVE_LIMIT, _mount_table, _under, dvs_reason

_POSIX_IO_CHUNK_BYTES = CPU_SCAN_CHUNK_BYTES  # 16 MiB per syscall (16x Lustre 1 MiB stripe)
_DEFAULT_STRIPE_BYTES = IO_STRIPE_BYTES       # 64 MiB per parallel POSIX stripe
_DEFAULT_STAGE_BYTES = PJRT_H2D_CHUNK_BYTES   # 512 MiB host staging & WILLNEED ceiling
_TMPFS_REFUSE_BYTES = PJRT_DOUBLE_BUF_BYTES   # > 256 MiB on tmpfs/ramfs refused; <= 64 MiB unit tests ok
_ALIGN_BYTES = 4096

# Pressure-gated page-cache retention (Wave 33):
# In default "auto" mode, skip blocking sync_file_range + POSIX_FADV_DONTNEED when
# MemAvailable > max(16 GiB, 0.25 * MemTotal) so ephemeral scratch stays hot in RAM.
_SCRATCH_EVICT_ENV = "LORRAX_SCRATCH_EVICT"
_PAGE_CACHE_PRESSURE_MIN_BYTES = 16 * (1 << 30)  # 16 GiB floor
_PAGE_CACHE_PRESSURE_FRAC = 0.25                  # 25% of MemTotal
_PAGE_CACHE_PRESSURE_TTL_S = 0.5                  # cached rank-local poll interval
_PRESSURE_LOCK = threading.Lock()
_PRESSURE_CACHE: tuple[float, bool] = (0.0, True)  # (monotonic_ts, under_pressure)


def scratch_evict_policy() -> str:
    """Return ``'auto'`` (default), ``'always'``, or ``'never'`` from ``LORRAX_SCRATCH_EVICT``."""
    raw = os.environ.get(_SCRATCH_EVICT_ENV, "auto").strip().lower()
    if raw in ("always", "1", "on", "true", "yes"):
        return "always"
    if raw in ("never", "0", "off", "false", "no"):
        return "never"
    return "auto"


def _under_page_cache_pressure(*, ttl_s: float = _PAGE_CACHE_PRESSURE_TTL_S) -> bool:
    """Cheap cached rank-local check: True when ``MemAvailable <= max(16 GiB, 0.25 * MemTotal)``.

    100% rank-local (delegates to :func:`common.gpu_utils._meminfo_gb` so cgroup/SLURM caps
    are respected via the single host-memory probe owner); never alters collective participation,
    shapes, or error agreement — only gates local kernel page-cache eviction hints.
    """
    global _PRESSURE_CACHE
    now = time.monotonic()
    ttl = max(0.0, float(ttl_s))
    if ttl > 0.0:
        with _PRESSURE_LOCK:
            ts, cached_val = _PRESSURE_CACHE
            if ts > 0.0 and (now - ts) < ttl:
                return cached_val
    try:
        from common.gpu_utils import _meminfo_gb

        avail_gb = _meminfo_gb("MemAvailable")
        total_gb = _meminfo_gb("MemTotal")
    except Exception:  # noqa: BLE001
        avail_gb = None
        total_gb = None
    if avail_gb is None or total_gb is None or float(total_gb) <= 0.0:
        under = True
    else:
        avail_bytes = float(avail_gb) * 1e9
        total_bytes = float(total_gb) * 1e9
        watermark = max(
            float(_PAGE_CACHE_PRESSURE_MIN_BYTES),
            _PAGE_CACHE_PRESSURE_FRAC * total_bytes,
        )
        under = not (avail_bytes > watermark)
    with _PRESSURE_LOCK:
        _PRESSURE_CACHE = (now, under)
    return under


def _should_evict_page_cache(*, force_evict: bool = False) -> bool:
    """Policy gate for ephemeral scratch eviction (honors ``LORRAX_SCRATCH_EVICT``)."""
    if force_evict:
        return True
    pol = scratch_evict_policy()
    if pol == "always":
        return True
    if pol == "never":
        return False
    return _under_page_cache_pressure()

# Linux <fcntl.h> sync_file_range(2) flags
_SYNC_FILE_RANGE_WAIT_BEFORE = 1
_SYNC_FILE_RANGE_WRITE = 2
_SYNC_FILE_RANGE_WAIT_AFTER = 4


def _is_native_byteorder(dtype) -> bool:
    bo = np.dtype(dtype).byteorder
    if bo in ("=", "|"):
        return True
    return bo == ("<" if sys.byteorder == "little" else ">")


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
_SHARED_IO_POOL: ThreadPoolExecutor | None = None
_SHARED_HINT_EXEC: ThreadPoolExecutor | None = None
_STAGE_HOOK_REGISTERED = False

_SCRATCH_LOCK = threading.Lock()
_SCRATCH_SEQ = itertools.count(1)
_ATEXIT_UNLINK_PATHS: set[str] = set()
_ACTIVE_SCRATCH_COUNT = 0
_STRIPE_POOL_REFS = 0
_IO_POOL_REFS = 0
_ACTIVE_IO_LANE_JOBS = 0

#: Process-wide ledger of unreserved (sparse) bytes promised across BOTH
#: :class:`RankLocalScratchFile` (QDiskSpill/ZDiskSpill/DiskPoleStore) and
#: :class:`file_io._slab_io_rank.StreamedBank`.
_PROMISE_LOCK = threading.Lock()
_PROMISED = [0]
#: Per-filesystem (``os.stat().st_dev``) sparse-byte promise ledger so a large
#: spill on ``$PSCRATCH`` never triggers a false ``ENOSPC`` on ``/tmp``.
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
            rt.register_stage_cache_hook(
                "file_io.rank_local_scratch_pools",
                _release_idle_shared_executors,
            )
            _STAGE_HOOK_REGISTERED = True
        except (RuntimeError, TypeError, ValueError):
            pass


def _get_shared_stripe_pool() -> ThreadPoolExecutor:
    """Return the process-wide bounded 4-worker pool for leaf parallel POSIX stripes."""
    global _SHARED_STRIPE_POOL
    with _POOL_LOCK:
        if _SHARED_STRIPE_POOL is None:
            _SHARED_STRIPE_POOL = ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="lorrax-io-stripe",
            )
            _maybe_register_stage_hook()
        return _SHARED_STRIPE_POOL


def _get_shared_io_pool_locked() -> ThreadPoolExecutor:
    """Return (or lazily create) the shared I/O lane pool; caller MUST hold ``_POOL_LOCK``."""
    global _SHARED_IO_POOL
    if _SHARED_IO_POOL is None:
        _SHARED_IO_POOL = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="lorrax-io-lane",
        )
        _maybe_register_stage_hook()
    return _SHARED_IO_POOL


def _get_shared_io_pool() -> ThreadPoolExecutor:
    """Return the process-wide bounded 4-worker pool driving per-file :class:`SerialLane` tasks."""
    with _POOL_LOCK:
        return _get_shared_io_pool_locked()


_ORIG_GET_SHARED_IO_POOL = _get_shared_io_pool


def _get_shared_hint_exec() -> ThreadPoolExecutor:
    """Return the process-wide bounded 1-worker executor for non-blocking ``fadvise`` hints."""
    global _SHARED_HINT_EXEC
    with _POOL_LOCK:
        if _SHARED_HINT_EXEC is None:
            _SHARED_HINT_EXEC = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-io-hint",
            )
            _maybe_register_stage_hook()
        return _SHARED_HINT_EXEC


def _shutdown_shared_executors() -> None:
    """Shut down all process-wide shared I/O pools cleanly at process exit."""
    global _SHARED_STRIPE_POOL, _SHARED_IO_POOL, _SHARED_HINT_EXEC
    with _POOL_LOCK:
        pools = (_SHARED_IO_POOL, _SHARED_STRIPE_POOL, _SHARED_HINT_EXEC)
        _SHARED_IO_POOL = None
        _SHARED_STRIPE_POOL = None
        _SHARED_HINT_EXEC = None
    for pool in pools:
        if pool is not None:
            try:
                pool.shutdown(wait=True)
            except (OSError, RuntimeError):
                pass


def acquire_shared_stripe_pool() -> ThreadPoolExecutor:
    """Acquire a refcounted hold on the shared I/O stripe pool (blocks idle teardown)."""
    global _STRIPE_POOL_REFS
    with _SCRATCH_LOCK:
        _STRIPE_POOL_REFS += 1
    try:
        return _get_shared_stripe_pool()
    except BaseException:
        with _SCRATCH_LOCK:
            _STRIPE_POOL_REFS = max(0, _STRIPE_POOL_REFS - 1)
        raise


def release_shared_stripe_pool() -> None:
    """Release a refcounted hold acquired via :func:`acquire_shared_stripe_pool`."""
    global _STRIPE_POOL_REFS
    with _SCRATCH_LOCK:
        _STRIPE_POOL_REFS = max(0, _STRIPE_POOL_REFS - 1)


def acquire_shared_io_pool_ref() -> ThreadPoolExecutor:
    """Acquire a refcounted hold on the shared I/O lane pool (blocks idle teardown)."""
    global _IO_POOL_REFS
    with _SCRATCH_LOCK:
        _IO_POOL_REFS += 1
    try:
        return _get_shared_io_pool()
    except BaseException:
        with _SCRATCH_LOCK:
            _IO_POOL_REFS = max(0, _IO_POOL_REFS - 1)
        raise


def release_shared_io_pool_ref() -> None:
    """Release a refcounted hold acquired via :func:`acquire_shared_io_pool_ref`."""
    global _IO_POOL_REFS
    with _SCRATCH_LOCK:
        _IO_POOL_REFS = max(0, _IO_POOL_REFS - 1)


def _release_idle_shared_executors() -> None:
    """Stage-boundary hook: recycle shared pools only when no scratch file, pool ref, or lane job is active."""
    global _SHARED_STRIPE_POOL, _SHARED_IO_POOL, _SHARED_HINT_EXEC
    with _SCRATCH_LOCK:
        if _ACTIVE_SCRATCH_COUNT > 0 or _STRIPE_POOL_REFS > 0 or _IO_POOL_REFS > 0:
            return
        with _POOL_LOCK:
            if _ACTIVE_IO_LANE_JOBS > 0:
                return
            pools = (_SHARED_IO_POOL, _SHARED_STRIPE_POOL, _SHARED_HINT_EXEC)
            _SHARED_IO_POOL = None
            _SHARED_STRIPE_POOL = None
            _SHARED_HINT_EXEC = None
    for pool in pools:
        if pool is not None:
            try:
                pool.shutdown(wait=True)
            except (OSError, RuntimeError):
                pass


def _atexit_cleanup_scratch() -> None:
    """Last-resort teardown at process exit: drain pools and unlink non-unlinked paths."""
    _shutdown_shared_executors()
    with _SCRATCH_LOCK:
        paths = list(_ATEXIT_UNLINK_PATHS)
        _ATEXIT_UNLINK_PATHS.clear()
    for p in paths:
        try:
            if os.path.lexists(p):
                os.unlink(p)
        except OSError:
            pass


atexit.register(_atexit_cleanup_scratch)


class SerialLane:
    """Per-file FIFO serializer running on a shared bounded :class:`ThreadPoolExecutor`.

    Guarantees strict submission-order execution per file without spawning any
    per-instance threads.
    """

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
                        pool = _get_shared_io_pool_locked()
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
                sfr.argtypes = [
                    ctypes.c_int,
                    ctypes.c_longlong,
                    ctypes.c_longlong,
                    ctypes.c_uint,
                ]
                sfr.restype = ctypes.c_int
                _LIBC_SYNC_FILE_RANGE = sfr
            falloc = getattr(libc, "fallocate", None)
            if falloc is not None:
                falloc.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_longlong,
                    ctypes.c_longlong,
                ]
                falloc.restype = ctypes.c_int
                _LIBC_FALLOCATE = falloc
        except (OSError, AttributeError, ValueError):
            pass
        _LIBC_INIT = True


def fallocate_fd(fd: int, nbytes: int) -> bool:
    """Reserve ``nbytes`` via Linux ``fallocate(2)`` (never emulated by writing).

    Returns ``True`` when space was reserved, ``False`` when unsupported
    (``EOPNOTSUPP`` / ``ENOSYS``), and raises ``OSError`` on real failures
    such as ``ENOSPC``.
    """
    n = max(0, int(nbytes))
    if n <= 0:
        return True
    _init_libc_funcs()
    fn = _LIBC_FALLOCATE
    if fn is None:
        return False
    ctypes.set_errno(0)
    rc = fn(int(fd), 0, 0, n)
    if rc != 0:
        err = ctypes.get_errno()
        if err in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
            return False
        raise OSError(
            err,
            f"GATE streamed_bank_capacity: cannot reserve {n} bytes: {os.strerror(err)}",
        )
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
        rc = fn(int(fd), int(offset), int(nbytes), _SYNC_FILE_RANGE_WRITE)
        return rc == 0
    except (OSError, ValueError):
        return False


def fadvise_willneed(fd: int, offset: int, nbytes: int) -> None:
    """Best-effort Linux ``posix_fadvise(POSIX_FADV_WILLNEED)`` readahead hint."""
    if int(nbytes) <= 0:
        return
    adv = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_WILLNEED", None)
    if adv is None or flag is None:
        return
    try:
        adv(int(fd), int(offset), int(nbytes), int(flag))
    except OSError:
        pass


def fadvise_dontneed(fd: int, offset: int, nbytes: int) -> None:
    """Best-effort Linux ``posix_fadvise(POSIX_FADV_DONTNEED)`` page-cache eviction."""
    if int(nbytes) <= 0:
        return
    adv = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if adv is None or flag is None:
        return
    try:
        adv(int(fd), int(offset), int(nbytes), int(flag))
    except OSError:
        pass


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


_ORIG_FADVISE_WILLNEED = fadvise_willneed
_ORIG_FADVISE_DONTNEED = fadvise_dontneed


def _dispatch_fadvise_willneed(fd: int, offset: int, nbytes: int) -> None:
    """Invoke ``fadvise_willneed``, honoring test spies on ``_disk_spill`` / ``_slab_io_contig``."""
    if not getattr(_DISPATCH_GUARD, "in_willneed", False):
        fn = _find_patched_hook(_SPILL_HOOK_MODULES, "_qspill_fadvise_willneed", (_ORIG_FADVISE_WILLNEED,))
        if fn is not None:
            _DISPATCH_GUARD.in_willneed = True
            try:
                fn(fd, offset, nbytes)
                return
            finally:
                _DISPATCH_GUARD.in_willneed = False
    fadvise_willneed(fd, offset, nbytes)


def _dispatch_fadvise_dontneed(fd: int, offset: int, nbytes: int) -> None:
    """Invoke ``fadvise_dontneed``, honoring test spies on ``_disk_spill`` / ``_slab_io_contig``."""
    if not getattr(_DISPATCH_GUARD, "in_dontneed", False):
        fn = _find_patched_hook(_SPILL_HOOK_MODULES, "_qspill_fadvise_dontneed", (_ORIG_FADVISE_DONTNEED,))
        if fn is not None:
            _DISPATCH_GUARD.in_dontneed = True
            try:
                fn(fd, offset, nbytes)
                return
            finally:
                _DISPATCH_GUARD.in_dontneed = False
    fadvise_dontneed(fd, offset, nbytes)


def evict_written_range(fd: int, offset: int, nbytes: int) -> None:
    """Drain dirty pages via ``sync_file_range`` then evict cleanly via ``POSIX_FADV_DONTNEED``."""
    nb = int(nbytes)
    if nb <= 0:
        return
    _init_libc_funcs()
    fn = _LIBC_SYNC_FILE_RANGE
    if fn is not None:
        try:
            fn(
                int(fd),
                int(offset),
                nb,
                _SYNC_FILE_RANGE_WAIT_BEFORE | _SYNC_FILE_RANGE_WRITE | _SYNC_FILE_RANGE_WAIT_AFTER,
            )
        except (OSError, ValueError):
            pass
    _dispatch_fadvise_dontneed(fd, int(offset), nb)


def _hint_willneed_worker(fd: int, ranges: tuple[tuple[int, int], ...]) -> None:
    for off, nb in ranges:
        _dispatch_fadvise_willneed(fd, off, nb)


def _hint_dontneed_worker(fd: int, ranges: tuple[tuple[int, int], ...]) -> None:
    for off, nb in ranges:
        _dispatch_fadvise_dontneed(fd, off, nb)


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
    return _get_shared_hint_exec().submit(_hint_willneed_worker, int(fd), tuple(bounded))


def advise_dontneed_ranges(
    fd: int,
    ranges: Sequence[tuple[int, int]],
) -> Future | None:
    """Submit asynchronous ``DONTNEED`` eviction hints on the shared hint executor."""
    clean = tuple((int(o), int(n)) for o, n in ranges if int(n) > 0 and int(o) >= 0)
    if not clean:
        return None
    return _get_shared_hint_exec().submit(_hint_dontneed_worker, int(fd), clean)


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
                raise OSError(
                    errno.EIO,
                    f"Short POSIX preadv at offset {file_offset + pos} "
                    f"(read {pos}/{nbytes} bytes)",
                )
            pos += got
        else:
            chunk = os.pread(fd, want, file_offset + pos)
            if not chunk or len(chunk) <= 0:
                raise OSError(
                    errno.EIO,
                    f"Short POSIX pread at offset {file_offset + pos} "
                    f"(read {pos}/{nbytes} bytes)",
                )
            mv[pos : pos + len(chunk)] = chunk
            pos += len(chunk)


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
            raise OSError(
                errno.EIO,
                f"Short POSIX pwrite at offset {file_offset + pos} "
                f"(wrote {pos}/{nbytes} bytes)",
            )
        pos += put


_ORIG_PREAD_EXACT = pread_exact
_ORIG_PWRITE_EXACT = pwrite_exact
_ORIG_PRESTRIPE = prestripe_new_file


def _base_pread_exact(fd: int, dst_arr, file_offset: int, nbytes: int) -> None:
    """Invoke ``pread_exact``, honoring ``_pread_exact`` monkeypatches (never re-checking ``_dispatch_pread_exact``)."""
    if not getattr(_DISPATCH_GUARD, "in_pread_fn", False):
        patched_fn = _find_patched_hook(_EXACT_HOOK_MODULES, "_pread_exact", (_ORIG_PREAD_EXACT,))
        if patched_fn is not None:
            _DISPATCH_GUARD.in_pread_fn = True
            try:
                patched_fn(fd, dst_arr, file_offset, nbytes)
                return
            finally:
                _DISPATCH_GUARD.in_pread_fn = False
    pread_exact(fd, dst_arr, file_offset, nbytes)


def _base_pwrite_exact(fd: int, src_arr, file_offset: int, nbytes: int) -> None:
    """Invoke ``pwrite_exact``, honoring ``_pwrite_exact`` monkeypatches (never re-checking ``_dispatch_pwrite_exact``)."""
    if not getattr(_DISPATCH_GUARD, "in_pwrite_fn", False):
        patched_fn = _find_patched_hook(_EXACT_HOOK_MODULES, "_pwrite_exact", (_ORIG_PWRITE_EXACT,))
        if patched_fn is not None:
            _DISPATCH_GUARD.in_pwrite_fn = True
            try:
                patched_fn(fd, src_arr, file_offset, nbytes)
                return
            finally:
                _DISPATCH_GUARD.in_pwrite_fn = False
    pwrite_exact(fd, src_arr, file_offset, nbytes)


_ORIG_BASE_PREAD_EXACT = _base_pread_exact
_ORIG_BASE_PWRITE_EXACT = _base_pwrite_exact


def _dispatch_pread_exact(fd: int, dst_arr, file_offset: int, nbytes: int) -> None:
    """Invoke ``pread_exact``, honoring test monkeypatches on ``_disk_spill`` / ``_slab_io_contig`` / ``restart_bundle``."""
    if not getattr(_DISPATCH_GUARD, "in_pread_disp", False):
        patched_disp = _find_patched_hook(
            _SPILL_HOOK_MODULES,
            "_dispatch_pread_exact",
            (_dispatch_pread_exact, _ORIG_BASE_PREAD_EXACT),
        )
        if patched_disp is not None:
            _DISPATCH_GUARD.in_pread_disp = True
            try:
                patched_disp(fd, dst_arr, file_offset, nbytes)
                return
            finally:
                _DISPATCH_GUARD.in_pread_disp = False
    _base_pread_exact(fd, dst_arr, file_offset, nbytes)


def _dispatch_pwrite_exact(fd: int, src_arr, file_offset: int, nbytes: int) -> None:
    """Invoke ``pwrite_exact``, honoring test monkeypatches on ``_disk_spill`` / ``_slab_io_contig`` / ``restart_bundle``."""
    if not getattr(_DISPATCH_GUARD, "in_pwrite_disp", False):
        patched_disp = _find_patched_hook(
            _SPILL_HOOK_MODULES,
            "_dispatch_pwrite_exact",
            (_dispatch_pwrite_exact, _ORIG_BASE_PWRITE_EXACT),
        )
        if patched_disp is not None:
            _DISPATCH_GUARD.in_pwrite_disp = True
            try:
                patched_disp(fd, src_arr, file_offset, nbytes)
                return
            finally:
                _DISPATCH_GUARD.in_pwrite_disp = False
    _base_pwrite_exact(fd, src_arr, file_offset, nbytes)


def _dispatch_prestripe(path: str, *, stripe_count: int, stripe_size: int):
    """Invoke ``prestripe_new_file``, honoring test monkeypatches on ``_disk_spill`` / ``_slab_io_contig``."""
    if not getattr(_DISPATCH_GUARD, "in_prestripe", False):
        patched = _find_patched_hook(_SPILL_HOOK_MODULES, "prestripe_new_file", (_ORIG_PRESTRIPE,))
        if patched is not None:
            _DISPATCH_GUARD.in_prestripe = True
            try:
                return patched(path, stripe_count=stripe_count, stripe_size=stripe_size)
            finally:
                _DISPATCH_GUARD.in_prestripe = False
    return prestripe_new_file(path, stripe_count=stripe_count, stripe_size=stripe_size)


def pread_parallel(
    fd: int,
    dst_arr,
    file_offset: int,
    nbytes: int,
    *,
    stripe_pool: ThreadPoolExecutor | None = None,
    stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
) -> None:
    """Read ``nbytes`` via parallel stripe ``pread_exact`` when large, draining all futures on error."""
    if nbytes <= 0:
        return
    if stripe_pool is None or nbytes <= int(stripe_bytes):
        _dispatch_pread_exact(fd, dst_arr, file_offset, nbytes)
        return
    mv = memoryview(dst_arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"pread_parallel: buffer too small ({mv.nbytes} < {nbytes})")
    step = max(_ALIGN_BYTES, int(stripe_bytes))
    futs: list[Future] = []
    try:
        for pos in range(0, nbytes, step):
            cnt = min(step, nbytes - pos)
            sub = np.frombuffer(mv[pos : pos + cnt], dtype=np.uint8)
            futs.append(stripe_pool.submit(_dispatch_pread_exact, fd, sub, file_offset + pos, cnt))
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


def pwrite_parallel(
    fd: int,
    src_arr,
    file_offset: int,
    nbytes: int,
    *,
    stripe_pool: ThreadPoolExecutor | None = None,
    stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
) -> None:
    """Write ``nbytes`` via parallel stripe ``pwrite_exact`` when large, draining all futures on error."""
    if nbytes <= 0:
        return
    if stripe_pool is None or nbytes <= int(stripe_bytes):
        _dispatch_pwrite_exact(fd, src_arr, file_offset, nbytes)
        return
    mv = memoryview(src_arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"pwrite_parallel: buffer too small ({mv.nbytes} < {nbytes})")
    step = max(_ALIGN_BYTES, int(stripe_bytes))
    futs: list[Future] = []
    try:
        for pos in range(0, nbytes, step):
            cnt = min(step, nbytes - pos)
            sub = np.frombuffer(mv[pos : pos + cnt], dtype=np.uint8)
            futs.append(stripe_pool.submit(_dispatch_pwrite_exact, fd, sub, file_offset + pos, cnt))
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


_ORIG_PREAD_PARALLEL = pread_parallel
_ORIG_PWRITE_PARALLEL = pwrite_parallel


def _dispatch_pwrite_parallel(
    fd: int,
    src_arr,
    file_offset: int,
    nbytes: int,
    *,
    stripe_pool: ThreadPoolExecutor | None = None,
    stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
) -> None:
    """Invoke ``pwrite_parallel``, honoring test monkeypatches on ``_disk_spill`` / ``_slab_io_contig``."""
    if not getattr(_DISPATCH_GUARD, "in_pwrite_par", False):
        patched = _find_patched_hook(_SPILL_HOOK_MODULES, "_pwrite_parallel", (_ORIG_PWRITE_PARALLEL,))
        if patched is not None:
            _DISPATCH_GUARD.in_pwrite_par = True
            try:
                patched(
                    fd, src_arr, file_offset, nbytes,
                    stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
                )
                return
            finally:
                _DISPATCH_GUARD.in_pwrite_par = False
    pwrite_parallel(
        fd, src_arr, file_offset, nbytes,
        stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
    )


def _dispatch_pread_parallel(
    fd: int,
    dst_arr,
    file_offset: int,
    nbytes: int,
    *,
    stripe_pool: ThreadPoolExecutor | None = None,
    stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
) -> None:
    """Invoke ``pread_parallel``, honoring test monkeypatches on ``_disk_spill`` / ``_slab_io_contig``."""
    if not getattr(_DISPATCH_GUARD, "in_pread_par", False):
        patched = _find_patched_hook(_SPILL_HOOK_MODULES, "_pread_parallel", (_ORIG_PREAD_PARALLEL,))
        if patched is not None:
            _DISPATCH_GUARD.in_pread_par = True
            try:
                patched(
                    fd, dst_arr, file_offset, nbytes,
                    stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
                )
                return
            finally:
                _DISPATCH_GUARD.in_pread_par = False
    pread_parallel(
        fd, dst_arr, file_offset, nbytes,
        stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
    )


def detach_host_array(shard_data, dtype=None, *, is_cpu: bool = False) -> np.ndarray:
    """Detach a JAX shard or NumPy buffer into a standalone C-contiguous host ``np.ndarray``.

    - On accelerators (``is_cpu=False``): zero-copy when ``np.asarray(shard_data)`` is
      already C-contiguous with matching ``dtype`` (PJRT's D2H transfer owns an independent
      host buffer unrelated to GPU HBM, so deleting the GPU ``jax.Array`` never aliases it).
    - On CPU (``is_cpu=True``) or non-contiguous / dtype-converted views: allocates a fresh
      C-contiguous array and copies via GIL-free multi-threaded
      :func:`common.collectives._parallel_copy_2d` (preventing CPU ``delete=True`` UAF).
    """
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


def fstype_of_path(path, *, mounts=None) -> str | None:
    """Return the mount fstype (e.g. ``'lustre'``, ``'tmpfs'``, ``'ext4'``) holding ``path``."""
    target = os.path.abspath(os.fspath(path))
    probe = target
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    real = os.path.realpath(probe)
    rows = _mount_table() if mounts is None else tuple(mounts)
    holding = [m for m in rows if _under(real, m[0])]
    if not holding:
        return None
    _point, fstype = max(holding, key=lambda m: len(m[0].rstrip("/")))
    return str(fstype)


def _existing_dir(path) -> str:
    """Return ``path`` or its nearest existing ancestor directory."""
    probe = os.path.abspath(os.fspath(path))
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return probe


def statvfs_free_bytes(directory) -> int | None:
    """Return available non-root bytes under ``directory``, delegated to :mod:`common.gpu_utils`."""
    from common.gpu_utils import statvfs_free_bytes as _gpu_statvfs_free_bytes
    return _gpu_statvfs_free_bytes(directory)


def _read_mem_available_bytes() -> int | None:
    """Return this node's rank-local ``MemAvailable`` in bytes via :func:`common.gpu_utils.get_host_memory_available_gb`.

    Strictly rank-local (zero cross-rank collectives) so lazy ``validate_scratch_dir()`` /
    ``ensure_open()`` under ``_fd_lock`` can never deadlock waiting on peer ranks.
    """
    from common.gpu_utils import get_host_memory_available_gb

    avail_gb = get_host_memory_available_gb()
    if avail_gb is None:
        return None
    avail_bytes = int(float(avail_gb) * 1e9)
    if avail_bytes <= 0:
        return None
    return avail_bytes


def _world_size() -> int:
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        try:
            return max(1, int(jax_mod.process_count()))
        except (RuntimeError, ValueError, TypeError):
            return 1
    return 1


def _local_ranks_per_node() -> int:
    """Return number of MPI/JAX processes sharing this node (``1`` in single-process runs)."""
    world = _world_size()
    if world <= 1:
        return 1
    for var in ("SLURM_NTASKS_PER_NODE", "PMI_LOCAL_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE"):
        raw = os.environ.get(var, "").strip()
        if raw:
            try:
                val = int(raw.split("(")[0].split(",")[0])
                if val >= 1:
                    return min(world, val)
            except ValueError:
                pass
    raw_tasks = os.environ.get("SLURM_TASKS_PER_NODE", "").strip()
    if raw_tasks:
        try:
            val = int(raw_tasks.split("(")[0].split(",")[0])
            if val >= 1:
                return min(world, val)
        except ValueError:
            pass
    return min(world, 4)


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


def check_scratch_free_space(
    scratch_dir: str,
    needed_bytes: int,
    *,
    existing_promise_bytes: int = 0,
    mounts=None,
    free_bytes_override: int | None = None,
) -> None:
    """Preflight ``os.statvfs(scratch_dir)`` available space against same-FS promised + new bytes."""
    need = max(0, int(needed_bytes))
    if need <= 0:
        return
    free = statvfs_free_bytes(scratch_dir) if free_bytes_override is None else int(free_bytes_override)
    if free is None or free < 0:
        return
    st_dev = _dev_of_path(scratch_dir)
    with _PROMISE_LOCK:
        base_promised = (
            int(_PROMISED_BY_DEV.get(st_dev, 0)) if st_dev is not None else int(_PROMISED[0])
        )
        promised_other = max(0, base_promised - max(0, int(existing_promise_bytes)))
    world = _world_size()
    if world <= 1:
        scale = 1
    else:
        fstype = fstype_of_path(scratch_dir, mounts=mounts)
        scale = world if fstype in _SHARED_FS_TYPES else _local_ranks_per_node()
    projected = (promised_other + need) * scale
    if projected > free:
        raise OSError(
            errno.ENOSPC,
            f"GATE rank_local_scratch_space: scratch_dir={scratch_dir!r} has "
            f"{free / (1 << 20):.1f} MiB free (statvfs), insufficient for "
            f"{need / (1 << 20):.1f} MiB spill + {promised_other / (1 << 20):.1f} MiB promised "
            f"(x{scale} rank(s) = {projected / (1 << 20):.1f} MiB); fix: free scratch space "
            f"or move scratch_dir to a larger filesystem (Perlmutter: $PSCRATCH).",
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
    """Resolve and guard ``scratch_dir`` against RAM-backed ``tmpfs``/``ramfs`` and DVS spills.

    - Refuses silent fallback to ``tmpfs``/``ramfs`` whenever a non-tmpfs ``tmp_dir`` is provided.
    - Small spills (``<= 256 MiB``, including ``<= 64 MiB`` unit tests on ``/tmp``) are permitted
      when no non-tmpfs ``tmp_dir`` overrides them AND node-aggregate promised ``tmpfs`` bytes
      stay within 50% of available host memory (``common.gpu_utils.get_host_memory_available_gb``).
    - Large spills (``> 256 MiB``) landing on ``tmpfs`` / ``ramfs`` are refused with
      ``GATE rank_local_scratch_on_tmpfs`` so compute nodes never silently OOM into ``/tmp`` RAM.
    - Spills ``> DVS_COLLECTIVE_LIMIT`` (1 GiB) on Cray DVS are refused with
      ``GATE rank_local_scratch_on_dvs``.
    """
    base_dir = (
        os.path.abspath(str(scratch_dir))
        if scratch_dir
        else os.path.abspath(tempfile.gettempdir())
    )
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
                f"disk scratch (Perlmutter: $PSCRATCH)."
            )
        if nbytes > 0:
            mem_avail = (
                _read_mem_available_bytes()
                if mem_available_bytes is None
                else int(mem_available_bytes)
            )
            if mem_avail is not None and mem_avail > 0:
                ranks_local = _local_ranks_per_node()
                with _PROMISE_LOCK:
                    promised_tmpfs_other = max(
                        0, int(_PROMISED_TMPFS[0]) - max(0, int(existing_tmpfs_bytes)),
                    )
                projected_node = (promised_tmpfs_other + nbytes) * ranks_local
                mem_cap = int(0.50 * mem_avail)
                if projected_node > mem_cap:
                    raise RuntimeError(
                        f"GATE rank_local_scratch_on_tmpfs: scratch_dir={base_dir!r} resolves to "
                        f"RAM-backed filesystem {fstype!r} and node-aggregate projected tmpfs "
                        f"scratch {projected_node / (1 << 20):.1f} MiB ({ranks_local} local rank(s) "
                        f"x ({promised_tmpfs_other / (1 << 20):.1f} promised + "
                        f"{nbytes / (1 << 20):.1f} new) MiB) exceeds 50% of MemAvailable "
                        f"({mem_avail / (1 << 20):.1f} MiB); fix: set scratch_dir to striped "
                        f"disk scratch (Perlmutter: $PSCRATCH)."
                    )
    if nbytes > DVS_COLLECTIVE_LIMIT:
        dvs = dvs_reason(base_dir, mounts=mounts, site=site)
        if dvs is not None:
            raise RuntimeError(
                f"GATE rank_local_scratch_on_dvs: scratch_dir={base_dir!r} is on DVS ({dvs}) "
                f"for {nbytes / 1e9:.2f} GB rank-local scratch (limit "
                f"{DVS_COLLECTIVE_LIMIT / 1e9:.1f} GB); fix: put scratch_dir on striped "
                f"scratch (Perlmutter: $PSCRATCH)."
            )
    return base_dir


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
    fd = state[0]
    state[0] = None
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
    _release_promised_state(state)


def _current_rank() -> int:
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        try:
            return int(jax_mod.process_index())
        except (RuntimeError, ValueError, TypeError):
            return 0
    return 0


class CollectiveIOGuard:
    """Single transferable lifecycle contract for collective async/deferred I/O.

    Invariants (enforced by construction):
      1. Sticky error latch: first worker or local error is retained in ``_io_err``
         under ``_io_lock`` and NEVER overwritten or dropped by drain/retire.
      2. Unconditional symmetric agreement: ``agree_io(stage, context_error=exc)``
         ALWAYS executes ``agree_io_error`` on ALL ranks regardless of local flags,
         previous local reads, or whether THIS rank raised ``context_error``.
         When ``context_error is not None``, peer ranks receive the agreed error
         while the failing rank suppresses the duplicate agreed ``RuntimeError`` so
         Python preserves its original exception traceback.
      3. Leak-free idempotent close: ``close(context_error=None, agree=None)``
         drains workers -> releases fds/mmaps/buffers inside ``try/finally`` ONCE
         (guarded by ``_io_closed``), then unconditionally runs ``agree_io`` when
         ``do_agree=True`` (never skipping collective agreement on ``_io_closed`` or
         rank-local flags!).
      4. Canonical context manager: ``__exit__(exc_type, exc, tb)`` ALWAYS calls
         ``self.close(context_error=exc)`` — NEVER ``agree=(exc_type is None)`` or
         ``suppress_error=(exc_type is not None)``.
    """

    _collective_close: bool = True

    def _init_io_guard(
        self,
        *,
        io_path: str,
        io_stage_prefix: str,
        collective_close: bool = True,
    ) -> None:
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
        from common.collectives import agree_io_error

        err = self.current_io_error() or extra_error or context_error
        if full_stage is not None:
            stage_name = full_stage
        elif "." in stage:
            stage_name = stage
        else:
            stage_name = f"{self._io_stage_prefix}.{stage}"
        try:
            agree_io_error(err, path=self._io_path, stage=stage_name)
        except RuntimeError:
            if context_error is None:
                raise
            # context_error already propagating on this rank; peers have been notified.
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
    """Rank-local binary scratch file enforcing all 7 LORRAX survival invariants.

    Used by :class:`QDiskSpill`, :class:`ZDiskSpill`, and :class:`_Store` /
    :class:`StreamedBank`.
    """

    def __init__(
        self,
        *,
        scratch_dir: str | None = None,
        tag: str = "scratch",
        agree_prefix: str = "rank_local_scratch",
        agree_key: str | None = None,
        filename_prefix: str | None = None,
        explicit_path: str | None = None,
        total_bytes: int = 0,
        max_stage_bytes: int = _DEFAULT_STAGE_BYTES,
        stripe_workers: int = 4,
        stripe_count: int | None = None,
        unlink_on_open: bool = True,
        direct: bool = False,
        use_fallocate: bool = False,
        mounts=None,
        site=None,
        tmp_dir: str | None = None,
        track_promised: bool = True,
        check_free_space: bool = True,
        collective_close: bool = True,
    ) -> None:
        self._total_bytes = max(0, int(total_bytes))
        self.max_stage_bytes = max(_ALIGN_BYTES, int(max_stage_bytes))
        self._stripe_count_explicit = None if stripe_count is None else max(1, int(stripe_count))
        if self._stripe_count_explicit is not None:
            sc_eff = self._stripe_count_explicit
        else:
            try:
                sc_eff = max(1, int(rank_local_stripe_policy()[0]))
            except Exception:
                sc_eff = 4
        self._stripe_count = sc_eff
        # Cap stripe workers by stripe_count so single-OST (sc=1 at P>=256) files
        # never spawn 4 threads contending on one Lustre LDLM extent lock.
        self._stripe_workers = max(1, min(int(stripe_workers), min(4, sc_eff)))
        self._unlink_on_open = bool(unlink_on_open)
        self._want_direct = bool(direct)
        self._direct = False
        self._use_fallocate = bool(use_fallocate)
        self.reserved = False
        self._mounts = mounts
        self._site = site
        self._tmp_dir = tmp_dir
        self._track_promised = bool(track_promised)
        self._check_free_space = bool(check_free_space)

        rank = _current_rank()
        pid = int(os.getpid())
        uid = int(os.getuid()) if hasattr(os, "getuid") else 0
        with _SCRATCH_LOCK:
            seq = next(_SCRATCH_SEQ)
        safe_tag = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_"
            for ch in str(tag or "scratch")
        )[:32]
        if explicit_path is not None:
            self.path = os.path.abspath(os.fspath(explicit_path))
            self._scratch_dir = validate_scratch_dir(
                os.path.dirname(self.path) or ".",
                self._total_bytes,
                mounts=mounts,
                site=site,
                tmp_dir=tmp_dir,
            )
        else:
            self._scratch_dir = validate_scratch_dir(
                scratch_dir,
                self._total_bytes,
                mounts=mounts,
                site=site,
                tmp_dir=tmp_dir,
            )
            fname_pfx = filename_prefix or f".lorrax_{safe_tag}"
            self.path = os.path.join(
                self._scratch_dir, f"{fname_pfx}_r{rank}_{pid}_{uid}_{seq}.bin",
            )
        # Rank/PID/seq-independent deterministic logical key for collective agree_io_error().
        resolved_agree_key = (
            str(agree_key)
            if (agree_key is not None and str(agree_key))
            else f"{agree_prefix}:{safe_tag}:logical"
        )
        self._init_io_guard(
            io_path=resolved_agree_key,
            io_stage_prefix=str(agree_prefix),
            collective_close=bool(collective_close),
        )
        self._lock = self._io_lock
        self._fd_lock = threading.Lock()
        self._fd: int | None = None
        self._unlinked = False

        # Per-file FIFO lanes on shared bounded pools (ZERO per-instance threads).
        self._write_lane = SerialLane(_get_shared_io_pool)
        self._read_lane = SerialLane(_get_shared_io_pool)
        # Range-tracked pending writes: (lo, hi, nbytes, future)
        self._pending_writes: list[tuple[int, int, int, Future]] = []
        self._in_flight_write_bytes: int = 0
        # Range-tracked pending reads: (lo, hi, future)
        self._pending_reads: list[tuple[int, int, Future]] = []
        # Last async hint future (WILLNEED / DONTNEED)
        self._hint_fut: Future | None = None
        # 2-slot trailing writeback eviction window: previous written (off, nbytes)
        self._trailing_lock = threading.Lock()
        self._trailing_dirty: tuple[int, int] | None = None

        # [fd, path, unlinked, counted, promised_bytes, promised_tmpfs_bytes, st_dev, created_file]
        # — NEVER holds a reference to self.
        self._fd_state: list = [
            None, self.path, False, False, 0, 0, _dev_of_path(self._scratch_dir), False,
        ]
        self._finalizer = weakref.finalize(self, _close_fd_state, self._fd_state)

    @property
    def created_file(self) -> bool:
        return bool(self._fd_state[7])

    @property
    def scratch_dir(self) -> str:
        return self._scratch_dir

    @property
    def fd(self) -> int | None:
        return self._fd

    @property
    def direct(self) -> bool:
        return self._direct

    @direct.setter
    def direct(self, val: bool) -> None:
        self._direct = bool(val)

    @property
    def unlinked(self) -> bool:
        return self._unlinked

    @property
    def agree_key(self) -> str:
        return self._io_path

    @agree_key.setter
    def agree_key(self, value: str) -> None:
        self._io_path = str(value)

    @property
    def _closed(self) -> bool:
        return self._io_closed

    @_closed.setter
    def _closed(self, value: bool) -> None:
        self._io_closed = bool(value)

    @property
    def closed(self) -> bool:
        return self._io_closed

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def in_flight_write_bytes(self) -> int:
        return int(self._in_flight_write_bytes)

    @property
    def _worker_err(self) -> BaseException | None:
        return self.current_io_error()

    @_worker_err.setter
    def _worker_err(self, value: BaseException | None) -> None:
        with self._io_lock:
            self._io_err = value

    @property
    def worker_err(self) -> BaseException | None:
        return self.current_io_error()

    @worker_err.setter
    def worker_err(self, value: BaseException | None) -> None:
        with self._io_lock:
            self._io_err = value

    def record_err(self, exc: BaseException) -> None:
        self.record_io_error(exc)

    def stripe_pool(self, op_bytes: int = 0) -> ThreadPoolExecutor | None:
        if self._stripe_workers <= 1:
            return None
        if op_bytes > 0 and int(op_bytes) <= _DEFAULT_STRIPE_BYTES:
            return None
        return _get_shared_stripe_pool()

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
                validate_scratch_dir(
                    self._scratch_dir,
                    self._total_bytes,
                    mounts=self._mounts,
                    site=self._site,
                    tmp_dir=self._tmp_dir,
                )
                if self._check_free_space and self._total_bytes > 0:
                    check_scratch_free_space(
                        self._scratch_dir,
                        self._total_bytes,
                        mounts=self._mounts,
                    )
                os.makedirs(self._scratch_dir, exist_ok=True)
                if self._total_bytes > 0:
                    try:
                        sc, ss = rank_local_stripe_policy()
                        if self._stripe_count_explicit is None:
                            self._stripe_count = max(1, int(sc))
                            self._stripe_workers = max(1, min(self._stripe_workers, min(4, self._stripe_count)))
                        _dispatch_prestripe(self.path, stripe_count=sc, stripe_size=ss)
                    except (OSError, RuntimeError, ValueError):
                        pass
                flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
                direct_ok = False
                if self._want_direct and hasattr(os, "O_DIRECT"):
                    try:
                        fd = os.open(self.path, flags | os.O_DIRECT, 0o600)
                        direct_ok = True
                    except OSError:
                        fd = os.open(self.path, flags, 0o600)
                else:
                    fd = os.open(self.path, flags, 0o600)
                unlinked = False
                reserved = False
                try:
                    if self._total_bytes > 0:
                        if self._use_fallocate:
                            reserved = fallocate_fd(fd, self._total_bytes)
                            if not reserved:
                                os.ftruncate(fd, self._total_bytes)
                        else:
                            os.ftruncate(fd, self._total_bytes)
                    if self._unlink_on_open:
                        try:
                            os.unlink(self.path)
                            unlinked = True
                        except OSError:
                            unlinked = False
                except BaseException:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    try:
                        if os.path.lexists(self.path):
                            os.unlink(self.path)
                    except OSError:
                        pass
                    raise
            except (OSError, RuntimeError) as exc:
                if record_err:
                    self.record_err(exc)
                    return None
                raise

            self._fd = fd
            self._direct = direct_ok
            self.reserved = reserved
            self._unlinked = unlinked
            self._fd_state[0] = fd
            self._fd_state[2] = unlinked
            self._fd_state[7] = True
            global _ACTIVE_SCRATCH_COUNT
            with _SCRATCH_LOCK:
                if not self._fd_state[3]:
                    self._fd_state[3] = True
                    _ACTIVE_SCRATCH_COUNT += 1
                if not unlinked:
                    _ATEXIT_UNLINK_PATHS.add(self.path)
            if self._track_promised and self._total_bytes > 0:
                p_bytes = 0 if reserved else int(self._total_bytes)
                is_tmpfs = fstype_of_path(self._scratch_dir, mounts=self._mounts) in ("tmpfs", "ramfs")
                p_tmpfs = int(self._total_bytes) if is_tmpfs else 0
                if p_bytes or p_tmpfs:
                    st_dev = _dev_of_path(self._scratch_dir)
                    with _PROMISE_LOCK:
                        _PROMISED[0] += p_bytes
                        _adjust_dev_promised_locked(st_dev, p_bytes)
                        _PROMISED_TMPFS[0] += p_tmpfs
                        self._fd_state[4] = p_bytes
                        self._fd_state[5] = p_tmpfs
                        self._fd_state[6] = st_dev
            return fd

    def _switch_to_buffered(self, fd: int) -> None:
        """Clear ``O_DIRECT`` in place via ``fcntl(F_SETFL)`` (zero ``/proc/self/fd`` reopen)."""
        with self._fd_lock:
            if self._direct and fd == self._fd:
                o_direct = getattr(os, "O_DIRECT", 0)
                if o_direct:
                    try:
                        fl = fcntl.fcntl(fd, fcntl.F_GETFL)
                        fcntl.fcntl(fd, fcntl.F_SETFL, fl & ~o_direct)
                    except OSError:
                        pass
                self._direct = False

    def _trailing_evict_after_write(
        self, fd: int, off: int, nbytes: int, *, force_evict: bool = False,
    ) -> None:
        """2-slot trailing window: kick writeback for current range, wait+evict previous range."""
        if self._direct or int(nbytes) <= 0:
            return
        if not _should_evict_page_cache(force_evict=force_evict):
            return
        sync_file_range_kick(fd, off, nbytes)
        with self._trailing_lock:
            prev = self._trailing_dirty
            self._trailing_dirty = (int(off), int(nbytes))
        if prev is not None:
            evict_written_range(fd, prev[0], prev[1])

    def flush_trailing_eviction(self, *, force_evict: bool = False) -> None:
        """Drain and evict the final trailing dirty range (if any)."""
        fd = self._fd
        with self._trailing_lock:
            prev = self._trailing_dirty
            self._trailing_dirty = None
        if prev is not None and fd is not None and not self._direct:
            if _should_evict_page_cache(force_evict=force_evict):
                evict_written_range(fd, prev[0], prev[1])

    def _pwrite_direct_aware(
        self,
        fd: int,
        src_arr,
        file_offset: int,
        nbytes: int,
        *,
        stripe_pool: ThreadPoolExecutor | None = None,
        evict: bool = True,
    ) -> None:
        was_direct = self._direct
        try:
            _dispatch_pwrite_parallel(
                fd, src_arr, file_offset, nbytes, stripe_pool=stripe_pool,
            )
        except OSError as exc:
            if exc.errno != errno.EINVAL or not was_direct:
                raise
            self._switch_to_buffered(fd)
            _dispatch_pwrite_parallel(
                fd, src_arr, file_offset, nbytes, stripe_pool=stripe_pool,
            )
        if evict and not self._direct:
            self._trailing_evict_after_write(fd, file_offset, nbytes)

    def _pread_direct_aware(
        self,
        fd: int,
        dst_arr,
        file_offset: int,
        nbytes: int,
        *,
        stripe_pool: ThreadPoolExecutor | None = None,
    ) -> None:
        was_direct = self._direct
        try:
            _dispatch_pread_parallel(
                fd, dst_arr, file_offset, nbytes, stripe_pool=stripe_pool,
            )
        except OSError as exc:
            if exc.errno != errno.EINVAL or not was_direct:
                raise
            self._switch_to_buffered(fd)
            _dispatch_pread_parallel(
                fd, dst_arr, file_offset, nbytes, stripe_pool=stripe_pool,
            )

    # ------------------------------------------------------------------
    # Range-tracked pending writes & pending reads (Invariant g)
    # ------------------------------------------------------------------

    def _drain_write_entries(self, entries: list[tuple[int, int, int, Future]]) -> None:
        if not entries:
            return
        futs = [e[3] for e in entries]
        try:
            for fut in futs:
                try:
                    fut.result()
                except BaseException as exc:  # noqa: BLE001
                    self.record_err(exc)
        finally:
            if futs:
                wait(futs)

    def _drain_read_entries(self, entries: list[tuple[int, int, Future]]) -> None:
        if not entries:
            return
        futs = [e[2] for e in entries]
        try:
            for fut in futs:
                try:
                    fut.result()
                except BaseException as exc:  # noqa: BLE001
                    self.record_err(exc)
        finally:
            if futs:
                wait(futs)

    def track_write(self, lo: int, hi: int, nbytes: int, fut: Future) -> None:
        nb = max(0, int(nbytes))
        self._pending_writes.append((int(lo), int(hi), nb, fut))
        self._in_flight_write_bytes += nb

    def track_read(self, lo: int, hi: int, fut: Future) -> None:
        self._pending_reads.append((int(lo), int(hi), fut))

    def untrack_read(self, fut: Future) -> None:
        if not self._pending_reads:
            return
        self._pending_reads = [e for e in self._pending_reads if e[2] is not fut]

    def wait_writes_overlapping(self, lo: int, hi: int) -> None:
        """Drain ONLY pending writes whose byte span overlaps ``[lo, hi)``."""
        if not self._pending_writes:
            return
        lo_i, hi_i = int(lo), int(hi)
        keep: list[tuple[int, int, int, Future]] = []
        match: list[tuple[int, int, int, Future]] = []
        for entry in self._pending_writes:
            w_lo, w_hi, nb, _ = entry
            if w_lo < hi_i and lo_i < w_hi:
                match.append(entry)
                self._in_flight_write_bytes = max(0, self._in_flight_write_bytes - nb)
            else:
                keep.append(entry)
        self._pending_writes = keep
        self._drain_write_entries(match)

    def wait_reads_overlapping(self, lo: int, hi: int) -> None:
        """Drain ONLY pending reads whose byte span overlaps ``[lo, hi)``."""
        if not self._pending_reads:
            return
        lo_i, hi_i = int(lo), int(hi)
        keep: list[tuple[int, int, Future]] = []
        match: list[tuple[int, int, Future]] = []
        for entry in self._pending_reads:
            r_lo, r_hi, _ = entry
            if r_lo < hi_i and lo_i < r_hi:
                match.append(entry)
            else:
                keep.append(entry)
        self._pending_reads = keep
        self._drain_read_entries(match)

    def drain_writes_until_budget(self, incoming_bytes: int, cap: int | None = None) -> None:
        """Drain oldest writes until ``in_flight_write_bytes + incoming_bytes <= cap``."""
        need = max(0, int(incoming_bytes))
        limit = max(need, int(self.max_stage_bytes if cap is None else cap))
        popped: list[tuple[int, int, int, Future]] = []
        while self._pending_writes and (self._in_flight_write_bytes + need > limit):
            entry = self._pending_writes.pop(0)
            self._in_flight_write_bytes = max(0, self._in_flight_write_bytes - entry[2])
            popped.append(entry)
        self._drain_write_entries(popped)

    def drain_all_writes(self) -> None:
        entries = self._pending_writes
        self._pending_writes = []
        self._in_flight_write_bytes = 0
        self._drain_write_entries(entries)

    def drain_all_reads(self) -> None:
        entries = self._pending_reads
        self._pending_reads = []
        self._drain_read_entries(entries)

    def drain_hints(self) -> None:
        fut = self._hint_fut
        if fut is None:
            return
        self._hint_fut = None
        try:
            try:
                fut.result()
            except (OSError, RuntimeError):
                pass
        finally:
            wait([fut])

    def advise_willneed(
        self,
        ranges: Sequence[tuple[int, int]],
        *,
        max_bytes: int | None = None,
    ) -> None:
        if self._closed or self._fd is None:
            return
        self.drain_hints()
        cap = self.max_stage_bytes if max_bytes is None else int(max_bytes)
        self._hint_fut = advise_willneed_bounded(self._fd, ranges, max_bytes=cap)

    def advise_dontneed(
        self, ranges: Sequence[tuple[int, int]], *, force_evict: bool = False,
    ) -> None:
        if self._closed or self._fd is None:
            return
        if not _should_evict_page_cache(force_evict=force_evict):
            return
        self.drain_hints()
        self._hint_fut = advise_dontneed_ranges(self._fd, ranges)

    # ------------------------------------------------------------------
    # High-level read/write submission with automatic range safety
    # ------------------------------------------------------------------

    def submit_write_segments(
        self,
        segments: Sequence[tuple[int, np.ndarray, int]],
        *,
        evict: bool = True,
        budget_cap: int | None = None,
    ) -> Future | None:
        """Serialize one or more contiguous ``(file_off, arr_c, nbytes)`` writes on ``_write_lane``."""
        segs = tuple((int(o), a, int(nb)) for o, a, nb in segments if int(nb) > 0)
        if not segs:
            return None
        fd = self.ensure_open(record_err=True)
        if fd is None:
            return None
        lo = min(o for o, _, _ in segs)
        hi = max(o + nb for o, _, nb in segs)
        total_nb = sum(nb for _, _, nb in segs)
        self.wait_reads_overlapping(lo, hi)
        self.drain_writes_until_budget(total_nb, budget_cap)
        sp = self.stripe_pool(max(nb for _, _, nb in segs))

        def _do_write() -> None:
            for off, arr_c, nb in segs:
                self._pwrite_direct_aware(fd, arr_c, off, nb, stripe_pool=sp, evict=evict)

        fut = self._write_lane.submit(_do_write)
        self.track_write(lo, hi, total_nb, fut)
        return fut

    def submit_write_fn(
        self,
        lo: int,
        hi: int,
        nbytes: int,
        fn: Callable[[int], None],
        *,
        budget_cap: int | None = None,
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
        lo = min(o for o, _, _ in segs)
        hi = max(o + nb for o, _, nb in segs)
        self.wait_writes_overlapping(lo, hi)
        fd = self.ensure_open(record_err=True)
        if fd is None:
            return None
        sp = self.stripe_pool(max(nb for _, _, nb in segs))
        wn = None
        if willneed_range is not None:
            wn_off, wn_nb = int(willneed_range[0]), min(
                int(willneed_range[1]), self.max_stage_bytes, _DEFAULT_STAGE_BYTES,
            )
            if wn_nb > 0:
                wn = (wn_off, wn_nb)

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
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                self.record_err(exc)
            finally:
                wait([fut])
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
        if nb <= 0:
            if agree or raise_err:
                self.check_errors(agree=agree, stage=stage)
            return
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

    def flush(self, *, agree: bool = False, stage: str = "rank_local_scratch.flush") -> None:
        """Drain all pending writes, reads, trailing evictions, and hints, then check errors."""
        self.drain_all_writes()
        self.drain_all_reads()
        self.flush_trailing_eviction()
        self.drain_hints()
        self.check_errors(agree=agree, stage=stage)

    def reset(
        self,
        new_total_bytes: int,
        *,
        agree: bool = True,
        stage: str = "rank_local_scratch.reset",
    ) -> None:
        """Drain all I/O, truncate the same open fd/inode to ``new_total_bytes``, and agree errors."""
        if self._closed:
            raise RuntimeError(f"RankLocalScratchFile({self.path!r}) cannot reset after close()")
        self.flush(agree=agree, stage=f"{stage}.flush")
        new_nb = max(0, int(new_total_bytes))
        try:
            validate_scratch_dir(
                self._scratch_dir,
                new_nb,
                mounts=self._mounts,
                site=self._site,
                tmp_dir=self._tmp_dir,
                existing_tmpfs_bytes=self._fd_state[5],
            )
            if self._check_free_space and new_nb > 0:
                check_scratch_free_space(
                    self._scratch_dir,
                    new_nb,
                    existing_promise_bytes=self._fd_state[4],
                    mounts=self._mounts,
                )
        except BaseException as exc:  # noqa: BLE001
            self.record_err(exc)
            if agree:
                self.check_errors(agree=True, stage=stage)
            raise
        self._total_bytes = new_nb
        if self._fd is not None:
            try:
                os.ftruncate(self._fd, 0)
                if new_nb > 0:
                    if self._use_fallocate:
                        reserved = fallocate_fd(self._fd, new_nb)
                        if not reserved:
                            os.ftruncate(self._fd, new_nb)
                        self.reserved = reserved
                    else:
                        os.ftruncate(self._fd, new_nb)
                        self.reserved = False
                else:
                    self.reserved = False
                if self._track_promised:
                    new_p = 0 if (self.reserved or new_nb <= 0) else int(new_nb)
                    is_tmpfs = fstype_of_path(self._scratch_dir, mounts=self._mounts) in ("tmpfs", "ramfs")
                    new_tmpfs = int(new_nb) if (is_tmpfs and new_nb > 0) else 0
                    st_dev = self._fd_state[6] if len(self._fd_state) > 6 else _dev_of_path(self._scratch_dir)
                    with _PROMISE_LOCK:
                        old_p = int(self._fd_state[4])
                        _PROMISED[0] = max(0, _PROMISED[0] - old_p) + new_p
                        _adjust_dev_promised_locked(st_dev, new_p - old_p)
                        _PROMISED_TMPFS[0] = max(0, _PROMISED_TMPFS[0] - int(self._fd_state[5])) + new_tmpfs
                        self._fd_state[4] = new_p
                        self._fd_state[5] = new_tmpfs
                        if len(self._fd_state) > 6:
                            self._fd_state[6] = st_dev
            except OSError as exc:
                self.record_err(exc)
        else:
            self.reserved = False
        if agree:
            self.check_errors(agree=True, stage=stage)
        elif self.worker_err is not None:
            self.check_errors(agree=False, stage=stage)

    def _drain_io_workers(self) -> None:
        self.drain_all_writes()
        self.drain_all_reads()
        self.drain_hints()
        with self._trailing_lock:
            self._trailing_dirty = None

    def _release_io_resources(self) -> None:
        fd = self._fd
        self._fd = None
        self._fd_state[0] = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        with _SCRATCH_LOCK:
            _ATEXIT_UNLINK_PATHS.discard(self.path)
        created_file = bool(self._fd_state[7]) if len(self._fd_state) > 7 else True
        if created_file and not self._unlinked:
            try:
                if os.path.lexists(self.path):
                    os.unlink(self.path)
            except OSError:
                pass
            self._unlinked = True
            self._fd_state[2] = True
        if self._fd_state[3]:
            self._fd_state[3] = False
            global _ACTIVE_SCRATCH_COUNT
            with _SCRATCH_LOCK:
                _ACTIVE_SCRATCH_COUNT = max(0, _ACTIVE_SCRATCH_COUNT - 1)
        _release_promised_state(self._fd_state)
        if self._finalizer is not None:
            self._finalizer.detach()


class RankLocalScratchMixin(CollectiveIOGuard):
    """Shared delegation mixin for stores backed by ``self._scratch: RankLocalScratchFile``."""

    _scratch: RankLocalScratchFile
    _scratch_stage_prefix: str = "rank_local_scratch"

    @property
    def scratch_dir(self) -> str:
        return self._scratch.scratch_dir

    @property
    def _scratch_dir(self) -> str:
        return self._scratch.scratch_dir

    @property
    def closed(self) -> bool:
        return self._scratch.closed

    @property
    def _fd(self) -> int | None:
        return self._scratch.fd

    @property
    def _unlinked(self) -> bool:
        return self._scratch.unlinked

    @property
    def _worker_err(self) -> BaseException | None:
        return self._scratch.worker_err

    @_worker_err.setter
    def _worker_err(self, value: BaseException | None) -> None:
        self._scratch.worker_err = value

    @property
    def worker_err(self) -> BaseException | None:
        return self._scratch.worker_err

    @worker_err.setter
    def worker_err(self, value: BaseException | None) -> None:
        self._scratch.worker_err = value

    def _record_err(self, exc: BaseException) -> None:
        self._scratch.record_err(exc)

    def record_io_error(self, exc: BaseException) -> None:
        self._scratch.record_io_error(exc)

    def current_io_error(self) -> BaseException | None:
        return self._scratch.current_io_error()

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
        self._scratch.agree_io(
            stage,
            context_error=context_error,
            extra_error=extra_error,
            full_stage=st,
        )

    @property
    def nbytes_disk(self) -> int:
        return (
            int(self._scratch.total_bytes)
            if (self._scratch.fd is not None and not self._scratch.closed)
            else 0
        )

    def _ensure_open(self, *, record_err: bool = True) -> int | None:
        return self._scratch.ensure_open(record_err=record_err)

    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None:
        self._scratch.check_errors(
            agree=agree, stage=self._scratch_stage_prefix if stage is None else stage,
        )

    def flush(self, *, agree: bool = False) -> None:
        self._scratch.flush(agree=agree, stage=f"{self._scratch_stage_prefix}.flush")

    @property
    def _io_agreed_close(self) -> bool:
        return bool(getattr(self._scratch, "_io_agreed_close", False))

    @_io_agreed_close.setter
    def _io_agreed_close(self, value: bool) -> None:
        self._scratch._io_agreed_close = bool(value)

    def close(
        self,
        *,
        context_error: BaseException | None = None,
        agree: bool | None = None,
        suppress_error: bool = False,
        stage: str = "close",
    ) -> None:
        do_agree = self._scratch._collective_close if agree is None else bool(agree)
        if not self._scratch._io_closed:
            try:
                self._drain_io_workers()
            except BaseException as exc:  # noqa: BLE001
                self._scratch.record_io_error(exc)
            finally:
                try:
                    self._release_io_resources()
                except BaseException as exc:  # noqa: BLE001
                    self._scratch.record_io_error(exc)
                self._scratch.close(suppress_error=True, agree=False)
        if suppress_error:
            return
        if do_agree:
            try:
                self.agree_io(stage, context_error=context_error)
            finally:
                self._io_agreed_close = True
        elif context_error is None:
            err = self._scratch.current_io_error()
            if err is not None:
                raise err


__all__ = [
    "CollectiveIOGuard",
    "RankLocalScratchFile",
    "RankLocalScratchMixin",
    "SerialLane",
    "_ALIGN_BYTES",
    "_DEFAULT_STAGE_BYTES",
    "_DEFAULT_STRIPE_BYTES",
    "_POSIX_IO_CHUNK_BYTES",
    "_PROMISED",
    "_PROMISED_BY_DEV",
    "_PROMISED_TMPFS",
    "_SHARED_FS_TYPES",
    "_adjust_dev_promised_locked",
    "_dev_of_path",
    "_PROMISE_LOCK",
    "_TMPFS_REFUSE_BYTES",
    "_base_pread_exact",
    "_base_pwrite_exact",
    "_dispatch_fadvise_dontneed",
    "_dispatch_fadvise_willneed",
    "_dispatch_pread_exact",
    "_dispatch_pread_parallel",
    "_dispatch_prestripe",
    "_dispatch_pwrite_exact",
    "_dispatch_pwrite_parallel",
    "_get_shared_hint_exec",
    "_get_shared_io_pool",
    "_get_shared_stripe_pool",
    "_is_native_byteorder",
    "_should_evict_page_cache",
    "_under_page_cache_pressure",
    "acquire_shared_io_pool_ref",
    "acquire_shared_stripe_pool",
    "advise_dontneed_ranges",
    "advise_willneed_bounded",
    "align_bytes",
    "check_scratch_free_space",
    "detach_host_array",
    "evict_written_range",
    "fadvise_dontneed",
    "fadvise_willneed",
    "fallocate_fd",
    "fstype_of_path",
    "pread_exact",
    "pread_parallel",
    "promised_scratch_bytes",
    "promised_tmpfs_bytes",
    "pwrite_exact",
    "pwrite_parallel",
    "release_shared_io_pool_ref",
    "release_shared_stripe_pool",
    "scratch_evict_policy",
    "statvfs_free_bytes",
    "sync_file_range_kick",
    "validate_scratch_dir",
]
