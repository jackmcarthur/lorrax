"""Host & rank-local disk spill plumbing (L3, zero cross-process collectives).

Single canonical owner for moving already-sharded ``jax.Array`` tensors off
accelerator HBM into bounded host RAM (:class:`HostSpill`, :class:`QHostSpill`)
or rank-local scratch files (:class:`QDiskSpill`, :class:`QDiskSpillRowView`),
and streaming them back in bounded ``<= PINNED_BURST_FLUSH_BYTES`` (512 MiB)
double-buffered strips.  All public symbols are re-exported from
:mod:`common.collectives`; global array assembly delegates to
:func:`common.collectives.put_local_device_shards` (zero raw
``jax.make_array_from_*`` calls here).
"""
from __future__ import annotations

import abc
import atexit
from collections import OrderedDict
import concurrent.futures
import contextlib
import functools
import itertools
import math
import os
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

from runtime.blas_env import blas_thread_pool as _blas_thread_pool
from runtime.tiles import IO_STRIPE_BYTES, PJRT_DOUBLE_BUF_BYTES, PJRT_H2D_CHUNK_BYTES

# ---------------------------------------------------------------------------
# Live monkeypatch bridge & shared collective/lifecycle helpers
# ---------------------------------------------------------------------------

_MISSING = object()
_ORIG_EXPORTS: dict[str, Any] = {}


def _coll_attr(name: str, default: Any):
    """Resolve ``name`` honoring live monkeypatches on ``common.collectives``."""
    coll = sys.modules.get("common.collectives")
    if coll is None:
        return default
    val = coll.__dict__.get(name, _MISSING)
    if val is _MISSING:
        return default
    orig = _ORIG_EXPORTS.get(name, _MISSING)
    if orig is _MISSING:
        return val
    return (val if val != orig else default) if isinstance(orig, (int, float, bool, str)) else (val if val is not orig else default)


def _coll_fn(name: str):
    if (fn := _coll_attr(name, None)) is None:
        import common.collectives as _coll
        fn = getattr(_coll, name)
    return fn


def _put_local_device_shards(shape: tuple[int, ...], sharding, local_shards): return _coll_fn("put_local_device_shards")(shape, sharding, local_shards)
def _process_count() -> int: return int(_coll_fn("process_count")())
def _device_put_cached(arr, sharding): return _coll_fn("device_put_process_local_cached")(arr, sharding)


def safe_delete(*arrs) -> None:
    """Delete any live, non-tracer ``jax.Array`` in ``arrs`` (ignores ``None``, deleted arrays, NumPy, tracers)."""
    if not arrs or "jax" not in sys.modules:
        return
    import jax
    for obj in arrs:
        if isinstance(obj, jax.Array) and not isinstance(obj, jax.core.Tracer) and not obj.is_deleted():
            obj.delete()


def safe_delete_owned(arr, *borrowed) -> None:
    """Delete ``arr`` if it is a live, non-tracer ``jax.Array`` not aliased to any ``borrowed`` object."""
    if not any(arr is b for b in borrowed):
        safe_delete(arr)


def _safe_delete(*objs) -> None:
    """Delete any live device arrays in ``objs`` (delegates to :func:`safe_delete`)."""
    safe_delete(*objs)


def _delete_subs(subs) -> None:
    for _, sub in subs:
        _safe_delete(sub)


def _detach_host(buf, dtype, *, is_cpu: bool):
    from file_io.slab_io import detach_host_array
    return detach_host_array(buf, dtype, is_cpu=is_cpu)


def _axis_slice(ndim: int, axis: int, start: int, stop: int) -> tuple[slice, ...]:
    return tuple(slice(start, stop) if ax == axis else slice(None) for ax in range(ndim))


def _is_writable_c_buf(buf, shape: tuple[int, ...], dtype) -> bool:
    import numpy as np
    return isinstance(buf, np.ndarray) and buf.flags.writeable and buf.flags.c_contiguous and buf.shape == shape and buf.dtype == dtype


def _alloc_host_buf(shape: tuple[int, ...], dtype, *, zero: bool = False):
    import numpy as np
    buf = (np.zeros if zero else np.empty)(shape, dtype=dtype, order="C")
    _advise_hugepage(buf)
    return buf


def _agree_disk_spill_io(
    spill, stage: str, *, context_error: BaseException | None = None,
    extra_error: BaseException | None = None, full_stage: str | None = None,
) -> None:
    """Execute one unconditional collective I/O agreement on a ``QDiskSpill`` or row view."""
    if hasattr(spill, "agree_io"):
        spill.agree_io(stage, context_error=context_error, extra_error=extra_error, full_stage=full_stage or stage)
        return
    err = extra_error or getattr(spill, "worker_err", None) or getattr(spill, "_worker_err", None) or context_error
    try:
        _coll_fn("agree_io_error")(err, path=getattr(spill, "_agree_path", ""), stage=full_stage or stage)
    except RuntimeError:
        if context_error is None:
            raise


def _close_disk_spill(spill, *, context_error: BaseException | None = None, suppress_error: bool = False, agree: bool = True) -> None:
    try:
        spill.close(context_error=context_error, suppress_error=suppress_error, agree=agree)
    except TypeError:
        spill.close(suppress_error=suppress_error, agree=agree)


def _drop_disk_prefetch(spill) -> None:
    if callable(drop_fn := getattr(spill, "_drop_prefetch", None)):
        try:
            drop_fn()
        except BaseException as exc:  # noqa: BLE001
            if callable(rec := getattr(spill, "record_io_error", None)):
                rec(exc)


def _run_disk_read_boundary(spill, stage: str, full_stage: str, body_fn: Callable[[], Any], *, consume: bool = False):
    """Run one ``QDiskSpill`` read under a single symmetric collective error-agreement boundary."""
    out, err, non_exc = None, None, False
    try:
        out = body_fn()
    except Exception as exc:  # noqa: BLE001
        err = exc
        _safe_delete(out)
        out = None
        _drop_disk_prefetch(spill)
        if callable(clr := getattr(spill, "clear_row_slab_cache", None)):
            clr()
    except BaseException as exc:  # noqa: BLE001
        non_exc = True
        _safe_delete(out)
        out = None
        _drop_disk_prefetch(spill)
        if callable(clr := getattr(spill, "clear_row_slab_cache", None)):
            clr()
        try:
            if consume and not isinstance(spill, QDiskSpillRowView):
                _close_disk_spill(spill, context_error=exc, suppress_error=False, agree=True)
            else:
                _agree_disk_spill_io(spill, stage, context_error=exc, full_stage=full_stage)
        except BaseException:
            _drop_disk_prefetch(spill)
            raise
        raise
    # Outside any except block: sys.exc_info()[1] is None so ALL ranks enter
    # agree_io_error() in lockstep (both MPI Allreduce fast path and KV store).
    if not non_exc:
        try:
            if consume and not isinstance(spill, QDiskSpillRowView):
                _close_disk_spill(spill, context_error=err, suppress_error=False, agree=True)
            else:
                _agree_disk_spill_io(spill, stage, context_error=err, full_stage=full_stage)
        except BaseException:
            _drop_disk_prefetch(spill)
            if callable(clr := getattr(spill, "clear_row_slab_cache", None)):
                clr()
            _safe_delete(out)
            raise
        if err is not None:
            raise err
    return out


def _run_agreed_disk_read(spill, stage: str, full_stage: str, body_fn: Callable[[], Any]):
    return _run_disk_read_boundary(spill, stage, full_stage, body_fn, consume=False)


# ---------------------------------------------------------------------------
# Bounded LRU cache, HostSpill, pinned-burst caps, hugepages, staging & pool
# ---------------------------------------------------------------------------

class _BoundedCache(OrderedDict):
    """Bounded LRU dict for JIT-compiled slice/update/zeros kernels."""

    def __init__(self, maxsize: int = 128) -> None:
        super().__init__()
        self.maxsize = max(1, int(maxsize))

    def get(self, key, default=None):
        if key in self:
            self.move_to_end(key)
            return self[key]
        return default

    def __setitem__(self, key, value) -> None:
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self.maxsize:
            self.popitem(last=False)


def _cached(cache: _BoundedCache, key, factory: Callable[[], Any]):
    if (fn := cache.get(key)) is None:
        fn = cache[key] = factory()
    return fn


class HostSpill(NamedTuple):
    """A ``jax.Array``'s LOCAL shards moved to host RAM by :func:`spill_to_host`."""

    shape: tuple[int, ...]
    sharding: Any
    shards: list

    ndim = property(lambda self: len(self.shape))
    size = property(lambda self: int(math.prod(int(s) for s in self.shape)))
    def is_deleted(self) -> bool: return (not bool(self.shards)) or all(buf is None for _, buf in self.shards)
    def delete(self) -> None: _coll_attr("release_host_spill", release_host_spill)(self)

    def release(self) -> None:
        if isinstance(self.shards, list):
            self.shards.clear()


def _is_cpu_array(arr) -> bool:
    shards = getattr(arr, "addressable_shards", None)
    return bool(shards) and all(getattr(s.device, "platform", "") == "cpu" for s in shards)


def _is_cpu_devices(devices) -> bool:
    devs = tuple(devices)
    return bool(devs) and all(getattr(d, "platform", "cpu") == "cpu" for d in devs)


_H2D_CHUNK_BYTES = PJRT_H2D_CHUNK_BYTES
PINNED_BURST_FLUSH_BYTES = int(_H2D_CHUNK_BYTES)
_REUSABLE_STAGE_MAX_BYTES = PJRT_H2D_CHUNK_BYTES
_REUSABLE_STAGE_BUF: dict[int, Any] = {}
_REUSABLE_STAGE_CHECKED_OUT: dict[int, int] = {}
_REUSABLE_STAGE_EPOCH = 0
_REUSABLE_STAGE_LOCK = threading.Lock()
_REUSABLE_STAGE_HOOK_REGISTERED = False

_LIBC_MADVISE: Any = None
_LIBC_MADVISE_INIT = False
_LIBC_MADVISE_LOCK = threading.Lock()
_MADV_HUGEPAGE = 14
_HUGEPAGE_MIN_BYTES = IO_STRIPE_BYTES

_HOST_COPY_POOL_LOCK = threading.Lock()
_HOST_COPY_POOL: ThreadPoolExecutor | None = None
_HOST_COPY_POOL_WORKERS: int = 0

# Process-local ledger of uncommitted host-RAM bytes reserved by lazy host spills /
# unpopulated anonymous host mmaps (not yet reflected in /proc/meminfo MemAvailable).
_HOST_PROMISE_LOCK = threading.Lock()
_HOST_PROMISED: list[int] = [0]


def adjust_host_promised(delta_bytes: int) -> int:
    """Thread-safely adjust the process-local uncommitted host-RAM promise ledger (clamped >= 0)."""
    delta = int(delta_bytes)
    with _HOST_PROMISE_LOCK:
        if delta:
            _HOST_PROMISED[0] = max(0, _HOST_PROMISED[0] + delta)
        return int(_HOST_PROMISED[0])


def promised_host_bytes() -> int:
    """Return uncommitted host-RAM bytes promised by live lazy host spills/banks in this process."""
    with _HOST_PROMISE_LOCK:
        return int(_HOST_PROMISED[0])


def _release_host_promise_state(state: list[int]) -> None:
    """Idempotent GC/close release for a ``[remaining_bytes]`` host-promise state cell."""
    with _HOST_PROMISE_LOCK:
        rem = int(state[0])
        if rem > 0:
            state[0] = 0
            _HOST_PROMISED[0] = max(0, _HOST_PROMISED[0] - rem)


def effective_host_bytes_per_process(fraction: float = 0.9) -> float:
    """Live agreed per-process host RAM headroom minus agreed uncommitted ``_HOST_PROMISED`` bytes."""
    from common.gpu_utils import host_bytes_per_process

    raw_bytes = float(host_bytes_per_process(float(fraction)))
    local_prom = float(promised_host_bytes())
    if _process_count() > 1:
        import numpy as np
        gathered = np.asarray(
            _coll_fn("all_gather_processes")(np.asarray(local_prom, dtype=np.float64)),
            dtype=np.float64,
        )
        agreed_prom = float(np.max(gathered)) if gathered.size else local_prom
    else:
        agreed_prom = local_prom
    return max(0.0, raw_bytes - agreed_prom)

_DYNAMIC_SLICE_1Q_FN: Any = None
_DYNAMIC_SLICE_SUBTILE_CACHE: _BoundedCache = _BoundedCache(128)
_DYNAMIC_SLICE_DIM_CACHE: _BoundedCache = _BoundedCache(128)
_DYNAMIC_SLICE_ND_CACHE: _BoundedCache = _BoundedCache(128)
_DYNAMIC_UPDATE_DIM_CACHE: _BoundedCache = _BoundedCache(64)
_SINGLE_DEV_ZEROS_CACHE: _BoundedCache = _BoundedCache(128)
_STREAM_RESTORE_ZEROS_CACHE: _BoundedCache = _BoundedCache(128)
_STREAM_RESTORE_UPDATE_CACHE: _BoundedCache = _BoundedCache(64)
_STREAM_RESTORE_STRIP_CACHE: _BoundedCache = _BoundedCache(128)


def _pinned_burst_cap() -> int: return max(1, min(int(_coll_attr("_H2D_CHUNK_BYTES", _H2D_CHUNK_BYTES)), int(_coll_attr("PINNED_BURST_FLUSH_BYTES", PINNED_BURST_FLUSH_BYTES))))
def _live_pinned_burst_cap() -> int: return int(_coll_attr("_pinned_burst_cap", _pinned_burst_cap)())
def _double_buf_strip_cap(cap: int | None = None) -> int: return max(1, min((_live_pinned_burst_cap() if cap is None else max(1, int(cap))) // 2, PJRT_DOUBLE_BUF_BYTES))


def prefetch_small_shards_to_host_async(arr) -> bool:
    """Kick off non-blocking PJRT D2H on ``arr`` only when local shards fit ``<= 512 MiB``."""
    shards = getattr(arr, "addressable_shards", None)
    if not shards or any(getattr(sh, "data", None) is None for sh in shards):
        return False
    total = sum(int(getattr(sh.data, "nbytes", 0)) for sh in shards)
    if not (0 < total <= _live_pinned_burst_cap()):
        return False
    started = False
    for sh in shards:
        if hasattr(sh.data, "copy_to_host_async"):
            sh.data.copy_to_host_async()
            started = True
    return started


def _advise_hugepage(arr) -> bool:
    """Best-effort Linux ``madvise(MADV_HUGEPAGE)`` on a large host ``np.ndarray``."""
    global _LIBC_MADVISE, _LIBC_MADVISE_INIT
    if sys.platform != "linux" or os.environ.get("LORRAX_HOST_HUGEPAGE", "").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        nbytes = int(arr.nbytes)
        if not arr.flags.c_contiguous or nbytes < int(_coll_attr("_HUGEPAGE_MIN_BYTES", _HUGEPAGE_MIN_BYTES)):
            return False
        import ctypes
        c_dict = getattr(sys.modules.get("common.collectives"), "__dict__", {})
        c_init, c_fn = c_dict.get("_LIBC_MADVISE_INIT", _MISSING), c_dict.get("_LIBC_MADVISE", _MISSING)
        if not _LIBC_MADVISE_INIT:
            with _LIBC_MADVISE_LOCK:
                if not _LIBC_MADVISE_INIT:
                    try:
                        mfn = ctypes.CDLL(None).madvise
                        mfn.argtypes, mfn.restype = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], ctypes.c_int
                        _LIBC_MADVISE = mfn
                    except (OSError, AttributeError):
                        _LIBC_MADVISE = None
                    _LIBC_MADVISE_INIT = True
        fn = c_fn if ((c_fn is not _MISSING and c_fn is not None) or (c_init is True and c_fn is not _MISSING)) else _LIBC_MADVISE
        if fn is None:
            return False
        try:
            page = int(os.sysconf("SC_PAGE_SIZE")) or 4096
        except (AttributeError, OSError, ValueError):
            page = 4096
        addr = int(arr.ctypes.data)
        start, end = (addr + page - 1) & ~(page - 1), (addr + nbytes) & ~(page - 1)
        return end > start and int(fn(ctypes.c_void_p(start), ctypes.c_size_t(end - start), ctypes.c_int(_MADV_HUGEPAGE))) == 0
    except (OSError, AttributeError, ValueError, TypeError):
        return False


def _shutdown_host_copy_pool() -> None:
    global _HOST_COPY_POOL, _HOST_COPY_POOL_WORKERS
    with _HOST_COPY_POOL_LOCK:
        pool, _HOST_COPY_POOL, _HOST_COPY_POOL_WORKERS = _HOST_COPY_POOL, None, 0
    if pool is not None:
        pool.shutdown(wait=True)


atexit.register(_shutdown_host_copy_pool)


def clear_collectives_staging_cache() -> None:
    """Release reusable host staging buffers and shut down the shared host-copy pool."""
    global _REUSABLE_STAGE_EPOCH
    with _REUSABLE_STAGE_LOCK:
        _REUSABLE_STAGE_EPOCH += 1
        _REUSABLE_STAGE_BUF.clear()
    _shutdown_host_copy_pool()


def _ensure_staging_cache_hook_registered() -> None:
    global _REUSABLE_STAGE_HOOK_REGISTERED
    if not _REUSABLE_STAGE_HOOK_REGISTERED and hasattr(rt := sys.modules.get("runtime"), "register_stage_cache_hook"):
        try:
            rt.register_stage_cache_hook("common.collectives.clear_collectives_staging_cache", clear_collectives_staging_cache)
            _REUSABLE_STAGE_HOOK_REGISTERED = True
        except Exception:  # noqa: BLE001
            pass


@contextlib.contextmanager
def _checkout_reusable_stage_buf(shape: tuple[int, ...], dtype, *, slot: int = 0):
    """Lease a writable C-contiguous host ``np.ndarray`` from the reusable staging cache."""
    import numpy as np

    _ensure_staging_cache_hook_registered()
    dt, shape_t = np.dtype(dtype), tuple(int(s) for s in shape)
    nbytes = int(math.prod(shape_t)) * int(dt.itemsize)
    if not (0 < nbytes <= _REUSABLE_STAGE_MAX_BYTES):
        arr = np.empty(shape_t, dtype=dt, order="C")
        if nbytes > _REUSABLE_STAGE_MAX_BYTES:
            _advise_hugepage(arr)
        yield arr
        return

    slot_i, raw, leased, need_c128 = int(slot), None, False, 0
    with _REUSABLE_STAGE_LOCK:
        epoch = _REUSABLE_STAGE_EPOCH
        if slot_i not in _REUSABLE_STAGE_CHECKED_OUT:
            cand = _REUSABLE_STAGE_BUF.pop(slot_i, None)
            if cand is not None and int(cand.nbytes) >= nbytes:
                raw, leased, _REUSABLE_STAGE_CHECKED_OUT[slot_i] = cand, True, int(cand.nbytes)
            else:
                n_c128, out_b = (nbytes + 15) // 16, sum(_REUSABLE_STAGE_CHECKED_OUT.values())
                alloc_b = int(n_c128) * 16
                if sum(int(b.nbytes) for b in _REUSABLE_STAGE_BUF.values()) + out_b + alloc_b > _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_BUF.clear()
                if out_b + alloc_b <= _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_CHECKED_OUT[slot_i], leased, need_c128 = alloc_b, True, n_c128
    if not leased:
        yield _alloc_host_buf(shape_t, dt)
        return
    try:
        if raw is None:
            raw = _alloc_host_buf((need_c128,), np.complex128).view(np.uint8)
        yield raw[:nbytes].view(dt).reshape(shape_t)
    finally:
        with _REUSABLE_STAGE_LOCK:
            _REUSABLE_STAGE_CHECKED_OUT.pop(slot_i, None)
            if raw is not None and _REUSABLE_STAGE_EPOCH == epoch:
                if sum(int(b.nbytes) for b in _REUSABLE_STAGE_BUF.values()) + sum(_REUSABLE_STAGE_CHECKED_OUT.values()) + int(raw.nbytes) <= _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_BUF[slot_i] = raw


def _host_copy_workers(max_workers: int | None = None) -> int:
    if max_workers is not None:
        return max(1, int(max_workers))
    n_cpu = os.cpu_count() or 1
    try:
        if (aff := len(os.sched_getaffinity(0))) > 0:
            n_cpu = min(n_cpu, aff)
    except (AttributeError, OSError):
        pass
    n_loc = 1
    if "jax" in sys.modules:
        try:
            import jax
            n_loc = max(1, int(jax.local_device_count()))
        except Exception:  # noqa: BLE001
            n_loc = 1
    return min(8, max(1, n_cpu // n_loc))


def _get_host_copy_pool(workers: int | None = None) -> ThreadPoolExecutor:
    """Return the shared host-copy pool (created once at fixed capacity; never hot-swapped)."""
    global _HOST_COPY_POOL, _HOST_COPY_POOL_WORKERS
    del workers
    with _HOST_COPY_POOL_LOCK:
        if _HOST_COPY_POOL is None:
            cap = max(1, min(8, _host_copy_workers()))
            _HOST_COPY_POOL = ThreadPoolExecutor(max_workers=cap, thread_name_prefix="lorrax_hcopy")
            _HOST_COPY_POOL_WORKERS = cap
        return _HOST_COPY_POOL


def _host_pool_map(fn, items, *, workers: int | None = None):
    """Map ``fn`` over ``items`` using the shared host-copy pool with guaranteed future drain."""
    seq = list(items)
    nw = _host_copy_workers() if workers is None else int(workers)
    if nw <= 1 or len(seq) <= 1:
        return [fn(item) for item in seq]
    pool, futs = _get_host_copy_pool(min(nw, len(seq))), []
    try:
        futs = [pool.submit(fn, item) for item in seq]
        return [f.result() for f in futs]
    finally:
        for f in futs:
            f.cancel()
        if futs:
            concurrent.futures.wait(futs)


def _row_ranges(n: int, parts: int) -> list[tuple[int, int]]:
    import numpy as np
    edges = np.linspace(0, int(n), int(parts) + 1, dtype=np.int64)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(int(parts)) if int(edges[i + 1]) > int(edges[i])]


def _contiguous_col_runs(src_cols, dst_cols) -> list[tuple[int, int, int, int]]:
    """Decompose ``(src_cols, dst_cols)`` index pairs into maximal contiguous ``+1`` runs."""
    import numpy as np
    sc, dc = np.asarray(src_cols, dtype=np.int64), np.asarray(dst_cols, dtype=np.int64)
    n = int(sc.size)
    if n <= 1:
        return [] if n == 0 else [(int(sc[0]), int(sc[0]) + 1, int(dc[0]), int(dc[0]) + 1)]
    edges = np.concatenate(([0], np.flatnonzero((np.diff(sc) != 1) | (np.diff(dc) != 1)) + 1, [n]))
    return [(int(sc[int(edges[i])]), int(sc[int(edges[i])]) + int(edges[i + 1] - edges[i]),
             int(dc[int(edges[i])]), int(dc[int(edges[i])]) + int(edges[i + 1] - edges[i])) for i in range(edges.size - 1)]


def _normalize_col_idx(idx, lim: int, name: str):
    import numpy as np
    arr = np.arange(lim, dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return arr
    if (arr < 0).any():
        if int(arr.min()) < -lim:
            raise IndexError(f"_parallel_copy_2d {name} {int(arr.min())} out of bounds for {lim}")
        arr = np.where(arr < 0, arr + lim, arr)
    if int(arr.max()) >= lim:
        raise IndexError(f"_parallel_copy_2d {name} {int(arr.max())} out of bounds for {lim}")
    return arr


def _parallel_copy_2d(
    dst, src, *, conj: bool = False, src_cols=None, dst_cols=None,
    min_bytes: int = 16 * 1024 * 1024, max_workers: int | None = None,
) -> None:
    """Multi-threaded GIL-free NumPy copy / conjugate / 2D column scatter for large host arrays."""
    import numpy as np

    if dst.size == 0 or src.size == 0:
        return
    workers = _host_copy_workers(max_workers)
    copy_op = (lambda d_v, s_v: np.conjugate(s_v, out=d_v)) if conj else (lambda d_v, s_v: np.copyto(d_v, s_v))

    if src_cols is not None or dst_cols is not None:
        if dst.ndim != 2 or src.ndim != 2:
            raise ValueError(f"_parallel_copy_2d column scatter requires 2D arrays; got {dst.shape} and {src.shape}")
        nrows = int(dst.shape[0])
        sc, dc = _normalize_col_idx(src_cols, int(src.shape[1]), "src_cols"), _normalize_col_idx(dst_cols, int(dst.shape[1]), "dst_cols")
        if sc.size == 0 or dc.size == 0:
            return
        if sc.size != dc.size:
            raise ValueError(f"_parallel_copy_2d column count mismatch: {sc.size} != {dc.size}")
        runs = _contiguous_col_runs(sc, dc)
        use_runs = len(runs) <= max(64, int(sc.size) // 4)
        s_sl = slice(int(sc[0]), int(sc[0]) + int(sc.size)) if (sc.size <= 1 or ((int(sc[-1]) - int(sc[0])) == int(sc.size) - 1 and bool(np.all(np.diff(sc) == 1)))) else None

        def _scatter(ab: tuple[int, int]) -> None:
            r0, r1 = ab
            if use_runs:
                for s0, s1, d0, d1 in runs:
                    copy_op(dst[r0:r1, d0:d1], src[r0:r1, s0:s1])
            else:
                for rb0 in range(r0, r1, max(1, min(64, r1 - r0))):
                    rb1 = min(r1, rb0 + 64)
                    blk = src[rb0:rb1, s_sl] if s_sl is not None else src[rb0:rb1, sc]
                    dst[rb0:rb1, dc] = np.conjugate(blk) if conj else blk

        if workers <= 1 or nrows * int(sc.size) * int(dst.dtype.itemsize) < int(min_bytes) or nrows < 2:
            _scatter((0, nrows))
        else:
            _host_pool_map(_scatter, _row_ranges(nrows, min(workers, nrows)), workers=min(workers, nrows))
        return

    if workers <= 1 or max(int(dst.nbytes), int(src.nbytes)) < int(min_bytes) or tuple(dst.shape) != tuple(src.shape):
        copy_op(dst, src)
        return
    n0 = int(dst.shape[0])
    if n0 >= workers:
        tasks = [(dst[a:b], src[a:b]) for a, b in _row_ranges(n0, workers)]
    elif dst.ndim >= 2 and int(dst.shape[1]) >= 2:
        per_i = max(1, min(int(dst.shape[1]), (workers + n0 - 1) // max(1, n0)))
        tasks = [(dst[i0, a:b], src[i0, a:b]) for i0 in range(n0) for a, b in _row_ranges(int(dst.shape[1]), per_i)]
    elif n0 >= 2:
        tasks = [(dst[i0:i0 + 1], src[i0:i0 + 1]) for i0 in range(n0)]
    else:
        copy_op(dst, src)
        return
    _host_pool_map(lambda ab: copy_op(ab[0], ab[1]), tasks, workers=workers)


def _parallel_add_2d(dst, src, *, min_bytes: int = 32 * 1024 * 1024, max_workers: int | None = None) -> None:
    """Multi-threaded GIL-free in-place ``dst += src`` for large host arrays."""
    import numpy as np
    if dst.size == 0 or src.size == 0:
        return
    if dst.shape != src.shape:
        raise ValueError(f"_parallel_add_2d shape mismatch: {dst.shape} != {src.shape}")
    workers, nrows = _host_copy_workers(max_workers), (int(dst.shape[0]) if dst.ndim >= 1 else 0)
    if workers <= 1 or int(dst.nbytes) < int(min_bytes) or nrows < 4 or len(ranges := _row_ranges(nrows, min(workers, nrows))) <= 1:
        dst += src
    else:
        _host_pool_map(lambda ab: np.add(dst[ab[0]:ab[1]], src[ab[0]:ab[1]], out=dst[ab[0]:ab[1]]), ranges, workers=workers)


def _parallel_lincomb_2d(
    dst, srcs: Sequence[Any], weights: Sequence[Any], *, add: bool = False,
    min_bytes: int = 8 * 1024 * 1024, max_workers: int | None = None,
) -> None:
    """Multi-threaded GIL-free host linear combination ``dst = (+= if add) sum_k weights[k] * srcs[k]``.

    Pure NumPy (zero JAX calls off the main thread); tiles each worker stripe to ``<= 4 MiB``
    so per-thread scratch stays cache-resident and never spikes host RAM.
    """
    import numpy as np

    if dst.size == 0:
        return
    dst_cplx = bool(np.iscomplexobj(dst))
    terms: list[tuple[Any, Any]] = []
    for src, w in zip(srcs, weights):
        if src.shape != dst.shape:
            raise ValueError(f"_parallel_lincomb_2d shape mismatch: src {src.shape} != dst {dst.shape}")
        if dst_cplx:
            wc = complex(w) if np.iscomplexobj(w) else float(w)
            if wc != 0.0:
                terms.append((wc, src))
        else:
            wr = float(np.real(w))
            if wr != 0.0:
                terms.append((wr, src.real if np.iscomplexobj(src) else src))
    if not terms:
        if not add:
            dst.fill(0)
        return

    if dst.ndim == 3 and int(dst.shape[0]) == 1:
        d_view, s_views = dst[0], [(w, s[0]) for w, s in terms]
    else:
        d_view, s_views = dst, terms
    nrows = int(d_view.shape[0]) if d_view.ndim >= 1 else 0
    if nrows == 0:
        return
    row_bytes = max(1, int(d_view.nbytes) // nrows)
    stripe_rows = max(1, (4 * 1024 * 1024) // row_bytes)
    need_tmp = bool(add or len(s_views) > 1)
    dt = d_view.dtype

    def _run_rows(ab: tuple[int, int]) -> None:
        r0, r1 = ab
        step = min(stripe_rows, r1 - r0)
        tmp = np.empty((step, *d_view.shape[1:]), dtype=dt, order="C") if need_tmp else None
        for rr in range(r0, r1, step):
            rr1 = min(r1, rr + step)
            d_blk = d_view[rr:rr1]
            t_blk = tmp[: rr1 - rr] if tmp is not None else None
            start_idx = 0
            if not add:
                w0, s0 = s_views[0]
                s0_blk = s0[rr:rr1]
                if w0 == 1.0:
                    np.copyto(d_blk, s0_blk)
                else:
                    np.multiply(s0_blk, w0, out=d_blk)
                start_idx = 1
            for wk, sk in s_views[start_idx:]:
                sk_blk = sk[rr:rr1]
                if wk == 1.0:
                    np.add(d_blk, sk_blk, out=d_blk)
                elif wk == -1.0:
                    np.subtract(d_blk, sk_blk, out=d_blk)
                else:
                    np.multiply(sk_blk, wk, out=t_blk)
                    np.add(d_blk, t_blk, out=d_blk)

    workers = _host_copy_workers(max_workers)
    work_bytes = int(dst.nbytes) * (len(s_views) + (1 if add else 0))
    if workers <= 1 or work_bytes < int(min_bytes) or nrows < 4:
        _run_rows((0, nrows))
        return
    ranges = _row_ranges(nrows, min(workers, nrows))
    if len(ranges) <= 1:
        _run_rows((0, nrows))
    else:
        _host_pool_map(_run_rows, ranges, workers=len(ranges))


_COMBINE_SCRATCH_CAP_BYTES = 4 << 30


def _parallel_multi_lincomb_2d(
    dst_list, src_list: Sequence[Any], weight_mat, *,
    min_bytes: int = 8 * 1024 * 1024, max_workers: int | None = None,
) -> None:
    """Multi-threaded L2/L3-blocked multi-output linear combine ``dst[r] = sum_k W[r, k] * src[k]``.

    Pure NumPy/BLAS (zero JAX calls off the main thread); tiles flat element stripes so each
    worker's active working set across inputs and outputs stays ``<= 4 MiB`` and scans each
    input slot from CPU DRAM at most once for all outputs.  Accepts either a stacked
    C-contiguous ``(n_out, *shape)`` destination ndarray (direct strided BLAS output with zero
    unpack copy) or a sequence of ``n_out`` destination ndarrays of identical shape and dtype.

    Notes
    -----
    When the destination dtype is real (``not np.issubdtype(dst.dtype, np.complexfloating)``),
    imaginary parts of ``weight_mat`` and ``src_list`` are dropped before forming the real GEMM
    (``Re(W) @ Re(src)``) rather than computing ``Re(W @ src)`` with full complex arithmetic;
    real destinations therefore assume real weights (or real sources).  Complex destinations
    accumulate exact complex products (using the 2x-faster real-view GEMM when ``weight_mat``
    has zero imaginary part).
    """
    import numpy as np

    w_raw = np.asarray(weight_mat)
    if w_raw.ndim != 2:
        raise ValueError(f"_parallel_multi_lincomb_2d requires 2D weight_mat, got shape {w_raw.shape}")
    n_out, n_in = int(w_raw.shape[0]), int(w_raw.shape[1])
    if isinstance(dst_list, np.ndarray):
        if dst_list.ndim < 2 or int(dst_list.shape[0]) != n_out:
            raise ValueError(f"_parallel_multi_lincomb_2d dst stack shape {dst_list.shape} mismatch for n_out={n_out}")
        dst_stacked = dst_list if dst_list.flags.c_contiguous else None
        dsts = [dst_list[r] for r in range(n_out)]
    else:
        dst_stacked = None
        dsts = list(dst_list)
    if len(dsts) != n_out:
        raise ValueError(f"_parallel_multi_lincomb_2d dst count {len(dsts)} != weight rows {n_out}")
    if len(src_list) != n_in:
        raise ValueError(f"_parallel_multi_lincomb_2d src count {len(src_list)} != weight cols {n_in}")
    if n_out == 0:
        return
    elem_shape, dst_dt = dsts[0].shape, dsts[0].dtype
    for r, d in enumerate(dsts):
        if d.shape != elem_shape or d.dtype != dst_dt:
            raise ValueError(
                f"_parallel_multi_lincomb_2d dst[{r}] ({d.shape}, {d.dtype}) != dst[0] ({elem_shape}, {dst_dt})"
            )
    for k, s in enumerate(src_list):
        if s.shape != elem_shape:
            raise ValueError(f"_parallel_multi_lincomb_2d src[{k}] shape {s.shape} != dst shape {elem_shape}")
    if dsts[0].size == 0:
        return

    dst_cplx = bool(np.issubdtype(dst_dt, np.complexfloating))
    w_norm = w_raw if dst_cplx else np.real(w_raw)
    active_k = [k for k in range(n_in) if bool(np.any(w_norm[:, k] != 0))]
    active_r = [r for r in range(n_out) if active_k and bool(np.any(w_norm[r, active_k] != 0))]
    active_r_set = set(active_r)
    for r in range(n_out):
        if r not in active_r_set:
            dsts[r].fill(0)
    if not active_r or not active_k:
        return
    if len(active_r) == 1:
        r0 = active_r[0]
        _parallel_lincomb_2d(
            dsts[r0], [src_list[k] for k in active_k], w_norm[r0, active_k],
            add=False, min_bytes=min_bytes, max_workers=max_workers,
        )
        return
    if not all(dsts[r].flags.c_contiguous for r in active_r):
        a_srcs = [src_list[k] for k in active_k]
        for r in active_r:
            _parallel_lincomb_2d(
                dsts[r], a_srcs, w_norm[r, active_k],
                add=False, min_bytes=min_bytes, max_workers=max_workers,
            )
        return

    a_srcs = [src_list[k] for k in active_k]
    w_sub = w_norm[np.ix_(active_r, active_k)]
    n_a_out, n_a_in = len(active_r), len(active_k)
    direct_out = dst_stacked is not None and n_a_out == n_out
    real_weights = (not np.iscomplexobj(w_sub)) or (not bool(np.any(w_sub.imag)))

    if dst_cplx and real_weights and all(s.dtype == dst_dt and s.flags.c_contiguous for s in a_srcs):
        # View contiguous complex arrays as real (2x elements) so BLAS runs real GEMM (2x fewer FLOPs).
        comp_dt = np.empty((), dtype=dst_dt).real.dtype
        s_flat = [s.reshape(-1).view(comp_dt) for s in a_srcs]
        w_mat = np.ascontiguousarray(np.real(w_sub), dtype=comp_dt)
        d_direct_2d = dst_stacked.reshape(n_out, -1).view(comp_dt) if direct_out else None
        d_flat = None if direct_out else [dsts[r].reshape(-1).view(comp_dt) for r in active_r]
    else:
        comp_dt = dst_dt
        w_mat = np.ascontiguousarray(w_sub if dst_cplx else np.real(w_sub), dtype=comp_dt)
        s_flat = []
        for s in a_srcs:
            flat_s = np.ravel(s)
            s_flat.append(flat_s.real if (not dst_cplx and np.iscomplexobj(flat_s)) else flat_s)
        d_direct_2d = dst_stacked.reshape(n_out, -1) if direct_out else None
        d_flat = None if direct_out else [dsts[r].reshape(-1) for r in active_r]

    n_el = int(s_flat[0].size)
    itemsize = max(1, int(np.dtype(comp_dt).itemsize))
    block_el = max(64, (4 * 1024 * 1024) // max(1, (n_a_in + n_a_out) * itemsize))

    if d_direct_2d is not None:
        def _run_stripe(ab: tuple[int, int]) -> None:
            e0, e1 = ab
            step = min(block_el, e1 - e0)
            x_buf = np.empty((n_a_in, step), dtype=comp_dt, order="C")
            for ee in range(e0, e1, step):
                ee1 = min(e1, ee + step)
                m = ee1 - ee
                xb = x_buf if m == step else np.empty((n_a_in, m), dtype=comp_dt, order="C")
                for k in range(n_a_in):
                    xb[k] = s_flat[k][ee:ee1]
                np.matmul(w_mat, xb, out=d_direct_2d[:, ee:ee1])
    else:
        assert d_flat is not None

        def _run_stripe(ab: tuple[int, int]) -> None:
            e0, e1 = ab
            step = min(block_el, e1 - e0)
            x_buf = np.empty((n_a_in, step), dtype=comp_dt, order="C")
            y_buf = np.empty((n_a_out, step), dtype=comp_dt, order="C")
            for ee in range(e0, e1, step):
                ee1 = min(e1, ee + step)
                m = ee1 - ee
                xb = x_buf if m == step else np.empty((n_a_in, m), dtype=comp_dt, order="C")
                yb = y_buf if m == step else np.empty((n_a_out, m), dtype=comp_dt, order="C")
                for k in range(n_a_in):
                    xb[k] = s_flat[k][ee:ee1]
                np.matmul(w_mat, xb, out=yb)
                for r in range(n_a_out):
                    d_flat[r][ee:ee1] = yb[r]

    workers = _host_copy_workers(max_workers)
    work_bytes = int(dsts[0].nbytes) * (n_a_in + n_a_out)
    if workers <= 1 or work_bytes < int(min_bytes) or n_el < 256:
        _run_stripe((0, n_el))
        return
    n_parts = min(workers, max(1, n_el // 64))
    raw_ranges = _row_ranges(n_el, n_parts)
    if len(raw_ranges) <= 1:
        _run_stripe((0, n_el))
        return
    # Align interior split boundaries to 64-byte cache lines to avoid thread false sharing.
    align = max(1, 64 // itemsize)
    edges = [0] + [min(n_el, max(0, (b // align) * align)) for _, b in raw_ranges[:-1]] + [n_el]
    ranges = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]
    if len(ranges) <= 1:
        _run_stripe((0, n_el))
    elif (
        threading.current_thread() is threading.main_thread()
        and os.environ.get("OPENBLAS_NUM_THREADS", "").strip() != "1"
    ):
        with _blas_thread_pool(1):
            _host_pool_map(_run_stripe, ranges, workers=len(ranges))
    else:
        _host_pool_map(_run_stripe, ranges, workers=len(ranges))


# ---------------------------------------------------------------------------
# Unified Strip-D2H / Strip-H2D Planning & Bounded Cached Slice/Update Kernels
# ---------------------------------------------------------------------------

def _choose_strip_axis(local_shape: tuple[int, ...], itemsize: int, strip_cap: int, *, min_axis: int = 0) -> tuple[int, int] | None:
    """Select ``(split_axis, strip_len)`` keeping each strip ``<= strip_cap`` bytes."""
    ndim = len(local_shape)
    total_bytes = int(math.prod(int(s) for s in local_shape)) * max(1, int(itemsize)) if ndim else 0
    if min_axis >= ndim or total_bytes <= 0:
        return None
    cap, axes = max(1, int(strip_cap)), list(range(min_axis, max(min_axis + 1, ndim - 1))) + ([] if ndim - 1 < min_axis + 1 else [ndim - 1])
    for ax in axes:
        if (ax_len := int(local_shape[ax])) > 1 and (slice_bytes := max(1, total_bytes // ax_len)) <= cap:
            if (strip_len := max(1, min(ax_len, cap // slice_bytes))) < ax_len:
                return ax, strip_len
    best_ax = max(range(min_axis, ndim), key=lambda a: int(local_shape[a]))
    return (best_ax, 1) if int(local_shape[best_ax]) > 1 else None


def _strip_schedule(axis_len: int, strip_len: int) -> list[tuple[int, int, int]]:
    """Return ``[(src_start, keep_from, dst_start), ...]`` of fixed width ``strip_len``."""
    n, w, sched, pos = int(axis_len), max(1, min(int(strip_len), int(axis_len))), [], 0
    while pos < n:
        rem = n - pos
        if rem >= w:
            sched.append((pos, 0, pos))
            pos += w
        else:
            sched.append((n - w, w - rem, pos))
            break
    return sched


def _plan_d2h_strips(local_shape: tuple[int, ...], itemsize: int, strip_cap: int, *, min_axis: int = 0) -> tuple[int, int, list[tuple[int, int, int]]] | None:
    choice = _choose_strip_axis(local_shape, itemsize, strip_cap, min_axis=min_axis)
    return None if choice is None else (choice[0], choice[1], _strip_schedule(int(local_shape[choice[0]]), choice[1]))


def _plan_2d_subtile_strips(nr: int, nc: int, itemsize: int, strip_cap: int) -> tuple[int, int]:
    row_bytes = max(1, int(nc) * max(1, int(itemsize)))
    return (max(1, min(int(nr), strip_cap // row_bytes)), int(nc)) if row_bytes <= strip_cap else (1, max(1, min(int(nc), strip_cap // max(1, int(itemsize)))))


def _plan_3d_subtile_tasks(nq_sub: int, rlo: int, nr: int, clo: int, nc: int, dst_r0: int, dst_c0: int, itemsize: int, strip_cap: int) -> list[tuple[int, int, int, int, int, int, int]]:
    sr, sc = _plan_2d_subtile_strips(nr, nc, itemsize, strip_cap)
    return [(iq, rlo + ro, min(sr, nr - ro), clo + co, min(sc, nc - co), dst_r0 + ro, dst_c0 + co)
            for iq in range(nq_sub) for ro in range(0, nr, sr) for co in range(0, nc, sc)]


def _run_double_buf_d2h(
    tasks: Sequence[Any], launch_fn: Callable[[Any], Any], drain_fn: Callable[[Any], None],
    cleanup_fn: Callable[[Any], None], *, single_buffered: bool = False, keep_last: bool = False,
):
    """Unified 2-strip double-buffered D2H loop with guaranteed cleanup on exception."""
    if not tasks:
        return None
    cur_pkg = nxt_pkg = None
    try:
        cur_pkg = launch_fn(tasks[0])
        for idx in range(len(tasks) - 1):
            if single_buffered:
                drain_fn(cur_pkg)
                cur_pkg = launch_fn(tasks[idx + 1])
            else:
                nxt_pkg = launch_fn(tasks[idx + 1])
                drain_fn(cur_pkg)
                cur_pkg, nxt_pkg = nxt_pkg, None
        if keep_last:
            last, cur_pkg = cur_pkg, None
            return last
        drain_fn(cur_pkg)
        cur_pkg = None
        return None
    finally:
        for pkg in (cur_pkg, nxt_pkg):
            if pkg is not None:
                cleanup_fn(pkg)


def _launch_shard_strips(shards, slice_fn: Callable[[Any], Any] | None = None, *, async_prefetch: bool = True) -> list[tuple[Any, Any]]:
    """Slice (or reuse when ``slice_fn is None``) local shards, issue async D2H, and clean up owned slices on error."""
    subs: list[tuple[Any, Any]] = []
    try:
        for sh in shards:
            sub = sh.data if slice_fn is None else slice_fn(sh.data)
            if async_prefetch and hasattr(sub, "copy_to_host_async"):
                sub.copy_to_host_async()
            subs.append((sh.device, sub))
    except BaseException:
        if slice_fn is not None:
            _delete_subs(subs)
        raise
    return subs


def _dynamic_slice_dim(arr, axis: int, start: int, length: int):
    import jax
    import numpy as np
    ax_i, len_i = int(axis), int(length)
    if not isinstance(arr, jax.Array):
        return arr[_axis_slice(int(arr.ndim), ax_i, int(start), int(start) + len_i)]

    def _build():
        def _host_spill_slice_dim(a, idx):
            return jax.lax.dynamic_slice_in_dim(a, idx, len_i, axis=ax_i)

        return jax.jit(_host_spill_slice_dim)

    return _cached(_DYNAMIC_SLICE_DIM_CACHE, (ax_i, len_i), _build)(arr, np.int32(start))


def _slice_d2h_strip(data, split_axis: int, start: int, strip_len: int, *, async_prefetch: bool = True):
    sub = _coll_attr("_dynamic_slice_dim", _dynamic_slice_dim)(data, split_axis, start, strip_len)
    if async_prefetch and hasattr(sub, "copy_to_host_async"):
        sub.copy_to_host_async()
    return sub


def _dynamic_slice_1q(arr, q_idx: int): return _dynamic_slice_dim(arr, 0, q_idx, 1)


def _dynamic_slice_subtile_3d(arr, q_idx: int, r0: int, h: int, c0: int, w: int):
    import jax
    import numpy as np
    h_i, w_i = int(h), int(w)
    if not isinstance(arr, jax.Array):
        return arr[int(q_idx):int(q_idx) + 1, int(r0):int(r0) + h_i, int(c0):int(c0) + w_i]

    def _build():
        def _host_spill_slice_subtile_3d(a, qi, ri, ci):
            return jax.lax.dynamic_slice(a, (qi, ri, ci), (1, h_i, w_i))

        return jax.jit(_host_spill_slice_subtile_3d)

    return _cached(_DYNAMIC_SLICE_SUBTILE_CACHE, (h_i, w_i), _build)(arr, np.int32(q_idx), np.int32(r0), np.int32(c0))


def _dynamic_slice_nd_strip(arr, split_axis: int, strip_len: int, outer_idx: tuple[int, ...], pos: int):
    """Single-compile cached ``dynamic_slice`` extracting ``(1, 1.., strip_len, *tail)``."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    ndim, ax_i, w_i = int(arr.ndim), int(split_axis), int(strip_len)
    if not isinstance(arr, jax.Array):
        return arr[(slice(0, 1), *(slice(int(ix), int(ix) + 1) for ix in outer_idx),
                    slice(int(pos), int(pos) + w_i), *(slice(None) for _ in range(ndim - ax_i - 1)))]
    tail_shape = tuple(int(s) for s in arr.shape[ax_i + 1:])
    slice_sizes, n_tail = (1, *(1 for _ in range(ax_i - 1)), w_i, *tail_shape), len(tail_shape)

    def _build():
        def _host_spill_slice_nd_strip(a, *ds):
            return jax.lax.dynamic_slice(a, (jnp.int32(0), *ds, *(jnp.int32(0) for _ in range(n_tail))), slice_sizes)

        return jax.jit(_host_spill_slice_nd_strip)

    fn = _cached(_DYNAMIC_SLICE_ND_CACHE, (ndim, ax_i, w_i, tail_shape), _build)
    return fn(arr, *(np.int32(ix) for ix in outer_idx), np.int32(pos))


def _get_single_dev_update_dim_fn(axis: int):
    import jax
    ax_i = int(axis)

    def _build():
        def _host_spill_update_dim(dst, strip, idx):
            return jax.lax.dynamic_update_slice_in_dim(dst, strip, idx, axis=ax_i)

        return jax.jit(_host_spill_update_dim, donate_argnums=(0,))

    return _cached(_DYNAMIC_UPDATE_DIM_CACHE, ax_i, _build)


def _alloc_single_dev_zeros(dev, shape: tuple[int, ...], dtype):
    import jax
    import jax.numpy as jnp
    from jax.sharding import SingleDeviceSharding
    j_dt, sh_t = jnp.dtype(dtype), tuple(int(s) for s in shape)

    def _build():
        def _host_spill_single_dev_zeros():
            return jnp.zeros(sh_t, dtype=j_dt)

        return jax.jit(_host_spill_single_dev_zeros, out_shardings=SingleDeviceSharding(dev))

    return _cached(_SINGLE_DEV_ZEROS_CACHE, (dev, sh_t, str(j_dt)), _build)()


def _spill_shard_strip_chunked(data, *, strip_cap: int, min_axis: int = 0, dst=None):
    """D2H-copy one local shard in 2-strip double-buffered chunks ``<= strip_cap``."""
    import numpy as np
    local_shape, dt = tuple(int(s) for s in data.shape), np.dtype(data.dtype)
    host_arr = dst if _is_writable_c_buf(dst, local_shape, dt) else _alloc_host_buf(local_shape, dt)
    if (plan := _plan_d2h_strips(local_shape, int(dt.itemsize), strip_cap, min_axis=min_axis)) is None:
        _parallel_copy_2d(host_arr, np.asarray(data))
        return host_arr
    split_axis, strip_len, sched = plan
    ndim = len(local_shape)

    def _drain(pkg):
        sub, kf, ds = pkg
        try:
            raw = np.asarray(sub)
            _parallel_copy_2d(host_arr[_axis_slice(ndim, split_axis, ds, ds + strip_len - kf)], raw[_axis_slice(ndim, split_axis, kf, strip_len)] if kf > 0 else raw)
        finally:
            _safe_delete(sub)

    _run_double_buf_d2h(sched, lambda t: (_slice_d2h_strip(data, split_axis, t[0], strip_len), t[1], t[2]), _drain, lambda pkg: _safe_delete(pkg[0]))
    return host_arr


def _restore_shard_strip_chunked(dev, buf_np, *, strip_cap: int):
    """H2D-copy one host ``np.ndarray`` shard onto ``dev`` in 2-strip chunks ``<= strip_cap``."""
    import jax
    import numpy as np
    local_shape, dt = tuple(int(s) for s in buf_np.shape), np.dtype(buf_np.dtype)
    if (plan := _plan_d2h_strips(local_shape, int(dt.itemsize), strip_cap, min_axis=0)) is None:
        return jax.device_put(buf_np if buf_np.flags.c_contiguous else np.ascontiguousarray(buf_np), dev)
    split_axis, strip_len, sched = plan
    ndim, upd_fn = len(local_shape), _get_single_dev_update_dim_fn(split_axis)
    with _DoubleBufferedH2DPipeline(_alloc_single_dev_zeros(dev, local_shape, dt), pipeline=True) as pipe:
        for step, (s0, _kf, _ds) in enumerate(sched):
            view, st_stack = buf_np[_axis_slice(ndim, split_axis, s0, s0 + strip_len)], contextlib.ExitStack()
            try:
                if view.flags.c_contiguous:
                    stage = view
                else:
                    stage = st_stack.enter_context(_checkout_reusable_stage_buf(view.shape, dt, slot=(step & 1)))
                    _parallel_copy_2d(stage, view)
                strip_dev, idx_dev = jax.device_put(stage, dev), jax.device_put(np.int32(s0), dev)
            except BaseException:
                st_stack.close()
                raise
            pipe.submit(strip_dev, lambda dst, _s=strip_dev, _i=idx_dev: upd_fn(dst, _s, _i), stage_stack=st_stack)
        return pipe.out


def _spec_axis_factor(mesh, spec, axis: int) -> int:
    if spec is None or axis >= len(spec) or spec[axis] is None:
        return 1
    entry = spec[axis]
    return int(math.prod(int(mesh.shape[n]) for n in entry if n is not None)) if isinstance(entry, tuple) else int(mesh.shape[entry])


def _batch_transfer_cap(cap: int) -> int:
    """Bounded per-batch staging cap ``<= min(cap, PJRT_DOUBLE_BUF_BYTES)`` (<= 256 MiB)."""
    return max(1, min(int(cap), int(PJRT_DOUBLE_BUF_BYTES)))


def _spill_gpu_shards_batched(items: Sequence[tuple[Any, list[Any]]], *, cap: int, strip_cap: int) -> dict[Any, list[tuple[Any, Any]]]:
    """Pull local GPU shards for ``items`` in bounded ``<= 256 MiB`` batches via ``jax.device_get``."""
    import jax
    import numpy as np

    batch_cap = _batch_transfer_cap(cap)
    results: dict[Any, list[tuple[Any, Any] | None]] = {
        key: [None] * len(shards) for key, shards in items
    }
    batch_meta: list[tuple[Any, int, Any]] = []
    batch_data: list[Any] = []
    batch_bytes = 0

    def _flush() -> None:
        nonlocal batch_bytes
        if not batch_data:
            return
        fetched = jax.device_get(tuple(batch_data)) if len(batch_data) > 1 else (jax.device_get(batch_data[0]),)
        for (key, s_idx, dev), host_val in zip(batch_meta, fetched):
            results[key][s_idx] = (dev, np.asarray(host_val))
        batch_meta.clear()
        batch_data.clear()
        batch_bytes = 0

    for key, shards in items:
        for s_idx, s in enumerate(shards):
            nbytes = int(s.data.nbytes)
            if nbytes > cap:
                _flush()
                results[key][s_idx] = (s.device, _spill_shard_strip_chunked(s.data, strip_cap=strip_cap, min_axis=0))
            else:
                if batch_data and batch_bytes + nbytes > batch_cap:
                    _flush()
                batch_meta.append((key, s_idx, s.device))
                batch_data.append(s.data)
                batch_bytes += nbytes
                if batch_bytes >= batch_cap:
                    _flush()
    _flush()
    return results  # type: ignore[return-value]


def _restore_spills_batched(spills: Sequence[tuple[Any, HostSpill]], *, consume: bool, cap: int, strip_cap: int) -> dict[Any, Any]:
    """Restore ``HostSpill`` items in bounded ``<= 256 MiB`` H2D batches with 1 sync per batch."""
    import jax
    import numpy as np

    batch_cap = _batch_transfer_cap(cap)
    placed_by_key: dict[Any, list[tuple[Any, Any] | None]] = {
        key: [None] * len(sp.shards) for key, sp in spills
    }
    fresh_devs: list[Any] = []
    batch_devs: list[Any] = []
    batch_clear: list[tuple[HostSpill, int, Any]] = []
    batch_bytes = 0

    def _sync_and_clear() -> None:
        nonlocal batch_bytes
        if not batch_devs:
            return
        jax.block_until_ready(batch_devs)
        for sp_obj, s_idx, dev in batch_clear:
            if isinstance(sp_obj.shards, list) and s_idx < len(sp_obj.shards):
                sp_obj.shards[s_idx] = (dev, None)
        batch_devs.clear()
        batch_clear.clear()
        batch_bytes = 0

    try:
        for key, sp in spills:
            for s_idx, (device, buf) in enumerate(sp.shards):
                if isinstance(buf, jax.Array):
                    from lxkit import device_copy
                    dev_arr = buf if consume else device_copy(buf)
                    if not consume:
                        fresh_devs.append(dev_arr)
                    placed_by_key[key][s_idx] = (device, dev_arr)
                else:
                    buf_np = np.asarray(buf)
                    nbytes = int(buf_np.nbytes)
                    if nbytes > cap:
                        _sync_and_clear()
                        dev_arr = _restore_shard_strip_chunked(device, buf_np, strip_cap=strip_cap)
                        fresh_devs.append(dev_arr)
                        if consume and isinstance(sp.shards, list):
                            jax.block_until_ready(dev_arr)
                            sp.shards[s_idx] = (device, None)
                        placed_by_key[key][s_idx] = (device, dev_arr)
                    else:
                        if batch_devs and batch_bytes + nbytes > batch_cap:
                            _sync_and_clear()
                        c_buf = buf_np if buf_np.flags.c_contiguous else np.ascontiguousarray(buf_np)
                        dev_arr = jax.device_put(c_buf, device)
                        fresh_devs.append(dev_arr)
                        placed_by_key[key][s_idx] = (device, dev_arr)
                        batch_devs.append(dev_arr)
                        if consume and isinstance(sp.shards, list):
                            batch_clear.append((sp, s_idx, device))
                        batch_bytes += nbytes
                        if batch_bytes >= batch_cap:
                            _sync_and_clear()
        if consume and batch_devs:
            _sync_and_clear()
        out: dict[Any, Any] = {}
        for key, sp in spills:
            out[key] = _put_local_device_shards(sp.shape, sp.sharding, placed_by_key[key])
    except BaseException:
        _safe_delete(*fresh_devs)
        raise
    if consume:
        for _, sp in spills:
            if isinstance(sp.shards, list):
                sp.shards.clear()
    return out


def spill_to_host(arr, *, delete: bool = True) -> HostSpill:
    """Pull every LOCAL shard of ``arr`` to host RAM and optionally DELETE ``arr``."""
    import jax
    import numpy as np
    if _coll_attr("_is_cpu_array", _is_cpu_array)(arr):
        return HostSpill(tuple(int(s) for s in arr.shape), arr.sharding, [(s.device, s.data) for s in arr.addressable_shards])
    cap, strip_cap = _live_pinned_burst_cap(), _double_buf_strip_cap()
    addr_shards = list(arr.addressable_shards)
    if len(addr_shards) > 1:
        shards = _spill_gpu_shards_batched([(0, addr_shards)], cap=cap, strip_cap=strip_cap)[0]
    else:
        shards = [(s.device, _spill_shard_strip_chunked(s.data, strip_cap=strip_cap, min_axis=0) if int(s.data.nbytes) > cap else np.asarray(jax.device_get(s.data))) for s in addr_shards]
    if delete:
        _safe_delete(arr)
    return HostSpill(tuple(int(s) for s in arr.shape), arr.sharding, shards)


def restore_from_host(spill: HostSpill, *, consume: bool = False):
    """Reconstruct the ``jax.Array`` :func:`spill_to_host` took apart (zero collectives)."""
    cap, strip_cap = _live_pinned_burst_cap(), _double_buf_strip_cap()
    return _restore_spills_batched([(0, spill)], consume=consume, cap=cap, strip_cap=strip_cap)[0]


def spill_tree_to_host(tree, *, is_leaf=None):
    """Two-phase alias-safe spill-then-delete over a pytree of ``jax.Array`` leaves."""
    import jax

    is_spill_fn = _coll_attr("is_host_spill", is_host_spill)
    spill_fn = _coll_attr("spill_to_host", spill_to_host)
    leaf_pred = is_spill_fn if is_leaf is None else (lambda x: is_spill_fn(x) or bool(is_leaf(x)))
    spilled: dict[int, Any] = {}
    to_delete: list[Any] = []

    if spill_fn is not _ORIG_EXPORTS.get("spill_to_host", spill_to_host):
        def _one_custom(leaf):
            if isinstance(leaf, jax.Array) and not isinstance(leaf, jax.core.Tracer) and not leaf.is_deleted():
                key = id(leaf)
                if key not in spilled:
                    res = spill_fn(leaf, delete=False)
                    spilled[key] = res
                    if not any(isinstance(buf, jax.Array) for _, buf in getattr(res, "shards", ())):
                        to_delete.append(leaf)
                return spilled[key]
            return leaf

        out = jax.tree.map(_one_custom, tree, is_leaf=leaf_pred)
        safe_delete(*to_delete)
        return out

    is_cpu_fn = _coll_attr("_is_cpu_array", _is_cpu_array)
    leaves, treedef = jax.tree.flatten(tree, is_leaf=leaf_pred)
    gpu_items: list[tuple[int, list[Any]]] = []
    gpu_leaves: dict[int, Any] = {}
    for leaf in leaves:
        if isinstance(leaf, jax.Array) and not isinstance(leaf, jax.core.Tracer) and not leaf.is_deleted():
            key = id(leaf)
            if key not in spilled and key not in gpu_leaves:
                if is_cpu_fn(leaf):
                    spilled[key] = HostSpill(
                        tuple(int(s) for s in leaf.shape), leaf.sharding,
                        [(s.device, s.data) for s in leaf.addressable_shards],
                    )
                else:
                    gpu_leaves[key] = leaf
                    gpu_items.append((key, list(leaf.addressable_shards)))
    if gpu_items:
        cap, strip_cap = _live_pinned_burst_cap(), _double_buf_strip_cap()
        batched = _spill_gpu_shards_batched(gpu_items, cap=cap, strip_cap=strip_cap)
        for key, _ in gpu_items:
            leaf = gpu_leaves[key]
            shards = batched[key]
            spilled[key] = HostSpill(tuple(int(s) for s in leaf.shape), leaf.sharding, shards)
            if not any(isinstance(buf, jax.Array) for _, buf in shards):
                to_delete.append(leaf)
    new_leaves = [
        spilled[id(leaf)] if (isinstance(leaf, jax.Array) and id(leaf) in spilled) else leaf
        for leaf in leaves
    ]
    out = jax.tree.unflatten(treedef, new_leaves)
    safe_delete(*to_delete)
    return out


def restore_tree_from_host(tree, *, consume: bool = True, is_leaf=None):
    """Restore every :class:`HostSpill` leaf in ``tree``, deduplicating aliased leaves by ``id``."""
    import jax

    is_spill_fn = _coll_attr("is_host_spill", is_host_spill)
    restore_fn = _coll_attr("restore_from_host", restore_from_host)
    leaf_pred = is_spill_fn if is_leaf is None else (lambda x: is_spill_fn(x) or bool(is_leaf(x)))
    custom_spill = is_spill_fn is not _ORIG_EXPORTS.get("is_host_spill", is_host_spill)
    restored: dict[int, Any] = {}

    if restore_fn is not _ORIG_EXPORTS.get("restore_from_host", restore_from_host) or custom_spill:
        def _one_custom(leaf):
            if isinstance(leaf, HostSpill) or (custom_spill and bool(is_spill_fn(leaf))):
                key = id(leaf)
                if key not in restored:
                    restored[key] = restore_fn(leaf, consume=consume)
                return restored[key]
            return leaf

        return jax.tree.map(_one_custom, tree, is_leaf=leaf_pred)

    leaves, treedef = jax.tree.flatten(tree, is_leaf=leaf_pred)
    unique_spills: list[tuple[int, HostSpill]] = []
    seen_ids: set[int] = set()
    for leaf in leaves:
        if isinstance(leaf, HostSpill):
            key = id(leaf)
            if key not in seen_ids:
                seen_ids.add(key)
                unique_spills.append((key, leaf))
    if unique_spills:
        cap, strip_cap = _live_pinned_burst_cap(), _double_buf_strip_cap()
        restored = _restore_spills_batched(unique_spills, consume=consume, cap=cap, strip_cap=strip_cap)
    new_leaves = [
        restored[id(leaf)] if (isinstance(leaf, HostSpill) and id(leaf) in restored) else leaf
        for leaf in leaves
    ]
    return jax.tree.unflatten(treedef, new_leaves)


# ---------------------------------------------------------------------------
# Policies, scratch-dir resolution & per-q spill containers
# ---------------------------------------------------------------------------

def _assert_leading_q_unsharded(sharding) -> None:
    spec = getattr(sharding, "spec", None)
    if spec is not None and len(spec) > 0 and spec[0] is not None:
        raise ValueError(f"QHostSpill requires an unsharded leading q axis (spec[0] is None), got PartitionSpec {spec!r}")


_ENV_DISK_Q_SPILL, _ENV_TIER_PIN = "LORRAX_DISK_Q_SPILL", "LORRAX_TIER_PIN"


def _warn_invalid_env_once(env_key: str, raw: str, accepted: str, print_fn) -> None:
    from runtime.env_flags import ANNOUNCED as _ENV_ANNOUNCED
    if (env_key, raw) not in _ENV_ANNOUNCED:
        _ENV_ANNOUNCED.add((env_key, raw))
        print_fn(f"  *** LORRAX SANITY: {env_key}={raw!r} is not recognised.  Accepted: {accepted}.  Treating it as 'auto'. ***")


def disk_q_spill_policy(*, print_fn=print) -> str:
    from runtime.env_flags import ENV_FALSE, ENV_TRUE
    raw = os.environ.get(_ENV_DISK_Q_SPILL)
    tok = (raw or "").strip().lower()
    if not tok or tok == "auto":
        return "auto"
    if tok in ENV_TRUE:
        return "on"
    if tok in ENV_FALSE:
        return "off"
    _warn_invalid_env_once(_ENV_DISK_Q_SPILL, raw or "", f"auto, {'/'.join(ENV_TRUE)} (on), {'/'.join(ENV_FALSE)} (off)", print_fn)
    return "auto"


def tier_pin_policy(*, print_fn=print) -> str:
    raw = os.environ.get(_ENV_TIER_PIN)
    tok = (raw or "").strip().lower()
    if not tok or tok in ("auto", "gpu", "host"):
        return tok or "auto"
    _warn_invalid_env_once(_ENV_TIER_PIN, raw or "", "auto, gpu, host", print_fn)
    return "auto"


def should_use_disk_q_spill(
    *, qm_bytes: float, host_budget_bytes: float | None, live_host_bytes: float = 0.0, is_cpu: bool = False, force: bool | None = None,
) -> bool:
    if force is not None:
        return bool(force)
    if (pol := disk_q_spill_policy()) != "auto":
        return pol == "on"
    if is_cpu or tier_pin_policy() in ("gpu", "host") or host_budget_bytes is None or float(qm_bytes) <= 0.0:
        return False
    return bool(float(live_host_bytes) + float(qm_bytes) > float(host_budget_bytes))


def is_disk_spill(obj) -> bool: return bool(getattr(obj, "is_disk_spill", False))
def is_q_spill(obj) -> bool: return isinstance(obj, QSpillBase) or _coll_attr("is_disk_spill", is_disk_spill)(obj)
def is_host_spill(obj) -> bool: return isinstance(obj, (HostSpill, QSpillBase)) or _coll_attr("is_disk_spill", is_disk_spill)(obj)


def allocate_q_disk_spill(
    shape: tuple[int, ...], dtype, sharding, *, scratch_dir: str | None = None, tag: str = "qspill",
    max_stage_bytes: int | None = None, unlink_on_open: bool = True,
):
    from file_io.slab_io import QDiskSpill
    _assert_leading_q_unsharded(sharding)
    kw: dict[str, Any] = dict(scratch_dir=scratch_dir, tag=tag, unlink_on_open=bool(unlink_on_open))
    if max_stage_bytes is not None:
        kw["max_stage_bytes"] = int(max_stage_bytes)
    return QDiskSpill(shape, dtype, sharding, **kw)


def spill_to_q_disk(
    arr, *, delete: bool = True, scratch_dir: str | None = None, tag: str = "qspill",
    max_stage_bytes: int | None = None, unlink_on_open: bool = True,
):
    import numpy as np
    _assert_leading_q_unsharded(arr.sharding)
    spill = allocate_q_disk_spill(tuple(int(s) for s in arr.shape), np.dtype(arr.dtype), arr.sharding,
                                  scratch_dir=scratch_dir, tag=tag, max_stage_bytes=max_stage_bytes, unlink_on_open=unlink_on_open)
    try:
        write_q_host_slice(spill, 0, arr, delete=delete)
    except BaseException:
        _close_disk_spill(spill, suppress_error=True, agree=False)
        raise
    return spill


class QSpillBase(abc.ABC):
    """Abstract base for per-q spill containers (``QHostSpill``, ``QDiskSpill``, ``QDiskSpillRowView``)."""

    shape: tuple[int, ...]
    dtype: Any
    sharding: Any
    is_disk_spill: bool = False

    scratch_dir = property(lambda self: None)
    ndim = property(lambda self: len(self.shape))
    size = property(lambda self: int(math.prod(int(s) for s in self.shape)))
    n_q = property(lambda self: int(self.shape[0]) if self.shape else 0)
    q_shape = property(lambda self: tuple(int(s) for s in self.shape[1:]))

    def slot_valid(self, q_idx: int) -> bool: return 0 <= int(q_idx) < self.n_q and not self.is_deleted()
    def prefetch(self, q_idx: int) -> None: del q_idx
    def flush(self, *, agree: bool = False) -> None: del agree
    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None: del agree, stage

    @abc.abstractmethod
    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]: ...
    @abc.abstractmethod
    def put_slot_host(self, q_idx: int, slot_map) -> None: ...
    @abc.abstractmethod
    def release_slot(self, q_idx: int) -> None: ...
    @abc.abstractmethod
    def is_deleted(self) -> bool: ...
    @abc.abstractmethod
    def delete(self) -> None: ...

    def read_diag_sum(self, q_idx: int, dev, r_idx, c_idx, *, agree: bool = False) -> float:
        vals = self.get_slot_host(q_idx, agree=agree)[dev][0, r_idx, c_idx]
        return float(vals.real.sum()) if vals.size else 0.0

    def add_diag_elements(self, q_idx: int, dev, r_idx, c_idx, delta, *, agree: bool = False) -> None:
        import numpy as np
        slot = self.get_slot_host(q_idx, agree=agree)
        buf = slot[dev]
        if not buf.flags.writeable:
            c_buf = np.empty(buf.shape, dtype=buf.dtype, order="C")
            _parallel_copy_2d(c_buf, buf)
            slot[dev] = buf = c_buf
        buf[0, r_idx, c_idx] += np.dtype(buf.dtype).type(delta)
        self.put_slot_host(q_idx, slot)

    @classmethod
    def __subclasshook__(cls, subclass: type) -> Any:
        return True if (cls is QSpillBase and bool(getattr(subclass, "is_disk_spill", False))) else NotImplemented


@dataclass
class QHostSpill(QSpillBase):
    """Per-q host-staged shards of a leading-q unsharded array."""

    shape: tuple[int, ...]
    dtype: Any
    sharding: Any
    q_shards: list[dict[Any, Any] | None]
    readonly_ok: bool = False

    def slot_valid(self, q_idx: int) -> bool: return 0 <= int(q_idx) < len(self.q_shards) and self.q_shards[int(q_idx)] is not None

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]:
        del agree
        q_i = int(q_idx)
        if (slot := self.q_shards[q_i]) is None:
            raise RuntimeError(f"QHostSpill slot q={q_i} is unallocated or was already released")
        return slot

    def _commit_host_promise_slot(self, q_idx: int) -> None:
        flags = getattr(self, "_host_promise_uncommitted", None)
        if flags is None:
            return
        q_i = int(q_idx)
        sb = int(getattr(self, "_host_promise_slot_bytes", 0))
        state = getattr(self, "_host_promise_state", None)
        with _HOST_PROMISE_LOCK:
            if 0 <= q_i < len(flags) and flags[q_i]:
                flags[q_i] = False
                if state is not None and sb > 0:
                    dec = min(sb, int(state[0]))
                    if dec > 0:
                        state[0] -= dec
                        _HOST_PROMISED[0] = max(0, _HOST_PROMISED[0] - dec)

    def _release_host_promise(self) -> None:
        flags = getattr(self, "_host_promise_uncommitted", None)
        state = getattr(self, "_host_promise_state", None)
        with _HOST_PROMISE_LOCK:
            if flags is not None:
                for i in range(len(flags)):
                    flags[i] = False
            if state is not None:
                rem = int(state[0])
                if rem > 0:
                    state[0] = 0
                    _HOST_PROMISED[0] = max(0, _HOST_PROMISED[0] - rem)
        fin = getattr(self, "_host_promise_finalizer", None)
        if fin is not None:
            fin.detach()

    def put_slot_host(self, q_idx: int, slot_map) -> None:
        q_i = int(q_idx)
        self.q_shards[q_i] = slot_map if isinstance(slot_map, dict) else dict(slot_map)
        self._commit_host_promise_slot(q_i)

    def release_slot(self, q_idx: int) -> None: _coll_attr("release_q_slice", release_q_slice)(self, int(q_idx), int(q_idx) + 1)
    def is_deleted(self) -> bool: return (not self.q_shards) or all(slot is None for slot in self.q_shards)
    def delete(self) -> None: _coll_attr("release_host_spill", release_host_spill)(self)


class _HostSpillQView(QSpillBase):
    """Lightweight :class:`QSpillBase` adapter over a legacy :class:`HostSpill`."""

    def __init__(self, host_spill: HostSpill) -> None:
        import numpy as np
        self._host_spill, self.shape, self.sharding = host_spill, tuple(int(s) for s in host_spill.shape), host_spill.sharding
        self.dtype = np.dtype(host_spill.shards[0][1].dtype) if (host_spill.shards and host_spill.shards[0][1] is not None) else np.dtype(np.complex128)
        idx_map = None
        if hasattr(self.sharding, "addressable_devices_indices_map"):
            try:
                idx_map = self.sharding.addressable_devices_indices_map(self.shape)
            except Exception:  # noqa: BLE001
                idx_map = None
        self._q_ranges = [
            (sh_i, (0 if idx_map[dev][0].start is None else int(idx_map[dev][0].start)),
             (int(self.shape[0]) if idx_map[dev][0].stop is None else int(idx_map[dev][0].stop)), dev)
            if (idx_map is not None and dev in idx_map) else (sh_i, 0, int(buf.shape[0]), dev)
            for sh_i, (dev, buf) in enumerate(host_spill.shards) if buf is not None
        ]

    def _covering(self, q_i: int):
        shards = self._host_spill.shards
        for sh_i, q0, q1, dev in self._q_ranges:
            if q0 <= q_i < q1 and sh_i < len(shards) and shards[sh_i][1] is not None:
                yield sh_i, q_i - q0, dev, shards[sh_i][1]

    def slot_valid(self, q_idx: int) -> bool:
        return (not self.is_deleted()) and 0 <= int(q_idx) < self.n_q and any(True for _ in self._covering(int(q_idx)))

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]:
        import numpy as np
        del agree
        q_i = int(q_idx)
        if not (0 <= q_i < self.n_q):
            raise IndexError(f"_HostSpillQView q={q_i} out of bounds for n_q={self.n_q}")
        return {dev: np.asarray(buf)[loc_q : loc_q + 1] for _, loc_q, dev, buf in self._covering(q_i)}

    def put_slot_host(self, q_idx: int, slot_map) -> None:
        import numpy as np
        smap = slot_map if isinstance(slot_map, dict) else dict(slot_map)
        for sh_i, loc_q, dev, buf in self._covering(int(q_idx)):
            if dev not in smap:
                continue
            new_row = np.asarray(smap[dev])
            if isinstance(buf, np.ndarray) and buf.flags.writeable:
                if not np.shares_memory(new_row, dst := buf[loc_q : loc_q + 1]):
                    _parallel_copy_2d(dst, new_row)
            else:
                w_buf = np.array(np.asarray(buf), copy=True, order="C")
                self._host_spill.shards[sh_i] = (dev, w_buf)
                _parallel_copy_2d(w_buf[loc_q : loc_q + 1], new_row)

    def release_slot(self, q_idx: int) -> None: del q_idx
    def is_deleted(self) -> bool: return self._host_spill.is_deleted()
    def delete(self) -> None: self._host_spill.delete()


def as_q_spill_view(spill) -> QSpillBase:
    if is_q_spill(spill):
        return spill
    if isinstance(spill, HostSpill):
        return _HostSpillQView(spill)
    raise TypeError(f"as_q_spill_view expects QSpillBase or HostSpill; got {type(spill).__name__}")


def _verified_local_nvme_dir() -> str | None:
    from common.gpu_utils import node_local_nvme_dir
    return node_local_nvme_dir()


def _prefer_verified_local_nvme(chosen: str) -> str:
    if not (nvme := _verified_local_nvme_dir()):
        return chosen
    from file_io._rank_local_scratch import _SHARED_FS_TYPES, fstype_of_path
    chosen_abs = os.path.abspath(chosen)
    shared_roots = []
    for env_key in ("PSCRATCH", "SCRATCH", "MEMBERWORK"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            shared_roots.append(os.path.abspath(raw).rstrip("/") or "/")
    under_shared_env = any(
        chosen_abs == root or chosen_abs.startswith(root + "/")
        for root in shared_roots
    )
    fs_c = str(fstype_of_path(chosen_abs) or "").strip().lower()
    return nvme if (under_shared_env or (fs_c and fs_c in _SHARED_FS_TYPES)) else chosen


def resolve_scratch_dir(*objs, fallback=None, prefer_non_dvs: bool = False) -> str | None:
    """Resolve an explicit scratch directory from spill/store objects or path candidates."""
    candidates: list[str] = []
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, (str, os.PathLike)):
            if os.fspath(obj):
                candidates.append(str(os.fspath(obj)))
        else:
            sc = getattr(obj, "_scratch", None)
            if (sdir := getattr(obj, "scratch_dir", None) or getattr(obj, "_scratch_dir", None) or getattr(sc, "scratch_dir", None) or getattr(sc, "_scratch_dir", None)):
                candidates.append(str(sdir))
            elif getattr(obj, "path", None):
                candidates.append(os.path.dirname(os.path.abspath(os.fspath(obj.path))))
    if candidates:
        chosen = candidates[0]
        if prefer_non_dvs and len(candidates) > 1:
            from file_io.paths import dvs_reason
            chosen = next((c for c in candidates if dvs_reason(c) is None), chosen)
        return _prefer_verified_local_nvme(chosen)
    if fallback is None:
        return None
    if isinstance(fallback, (str, os.PathLike)):
        return _prefer_verified_local_nvme(str(os.fspath(fallback))) if os.fspath(fallback) else None
    return resolve_scratch_dir(fallback, prefer_non_dvs=prefer_non_dvs)


def can_stream_host_disjoint(spills, mesh_xy, *, required_spec=None, require_mesh_match: bool = False) -> bool:
    import jax
    live = [s for s in spills if s is not None]
    if not live or mesh_xy is None or not all(is_q_spill(s) for s in live):
        return False
    sh0 = getattr(live[0], "sharding", None)
    mesh0, spec0 = getattr(sh0, "mesh", None), getattr(sh0, "spec", None)
    if sh0 is None or mesh0 is None or spec0 is None or len(spec0) < 3:
        return False
    if (require_mesh_match and mesh0 != mesh_xy) or (required_spec is not None and tuple(spec0) != tuple(required_spec)) or any(getattr(s, "sharding", None) != sh0 for s in live[1:]):
        return False
    sharded_axes = {a for d in spec0 for a in (d if isinstance(d, tuple) else (d,)) if isinstance(a, str)}
    return sharded_axes == set(mesh0.axis_names) and bool((int(mesh0.devices.size) == int(jax.device_count()) == int(mesh_xy.devices.size)) or _process_count() <= 1)


def _iter_prefetched_slots(
    items: Sequence[Any], *, q_indices=None, flush_in: bool = True, agree: bool = True, skip_missing: bool = False,
    get_fn: Callable[[Any, int, bool], Any], valid_fn: Callable[[Any, int], bool] | None = None, names: tuple[str, ...] | None = None,
):
    """Shared 1-slot-lookahead iterator powering ``iter_q_spill_slots`` and ``iter_q_store_slots``."""
    unique_live = list({id(it): it for it in items if it is not None}.values())
    if not unique_live:
        return
    if flush_in:
        for it in unique_live:
            it.flush(agree=True)
    if not (q_seq := (list(range(int(unique_live[0].shape[0]))) if q_indices is None else [int(q) for q in q_indices])):
        return

    def _pf(qv: int) -> None:
        for it in unique_live:
            if (not skip_missing) or valid_fn is None or valid_fn(it, qv):
                it.prefetch(qv)

    _pf(q_seq[0])
    for idx, q in enumerate(q_seq):
        slots = []
        for idx_s, it in enumerate(items):
            if it is None or (skip_missing and valid_fn is not None and not valid_fn(it, q)):
                slots.append(None)
                continue
            try:
                slots.append(get_fn(it, q, agree))
            except RuntimeError as exc:
                if names is not None and idx_s < len(names) and names[idx_s] and names[idx_s] not in str(exc):
                    raise RuntimeError(f"{names[idx_s]} {exc}") from exc
                raise
        if idx + 1 < len(q_seq):
            _pf(q_seq[idx + 1])
        yield q, tuple(slots)


def iter_q_spill_slots(*spills, q_indices=None, flush_in: bool = True, agree: bool = True, skip_missing: bool = False):
    """Yield ``(q, (slot_0, ...))`` across any mix of ``QSpillBase`` / ``HostSpill`` / ``None``."""
    return _iter_prefetched_slots(
        tuple(None if sp is None else as_q_spill_view(sp) for sp in spills),
        q_indices=q_indices, flush_in=flush_in, agree=agree, skip_missing=skip_missing,
        get_fn=lambda sp, q, ag: sp.get_slot_host(q, agree=ag), valid_fn=lambda sp, q: sp.slot_valid(q),
    )


def _back_prop(attr: str, default=None, cast=None):
    return property(lambda self: cast(getattr(self._backing, attr, default)) if cast else getattr(self._backing, attr, default))


def _ro_view_stub(op: str):
    def _refuse(self, *a, **kw) -> None:
        del self, a, kw
        raise TypeError(f"QDiskSpillRowView is a read-only view; {op}() is not permitted")
    return _refuse


class QDiskSpillRowView(QSpillBase):
    """Zero-copy read-only logical row-subset view over a :class:`QDiskSpill`."""

    is_disk_spill: bool = True

    def __init__(self, backing, rows: list[int] | tuple[int, ...]) -> None:
        import numpy as np
        self._backing, self._rows = backing, tuple(int(r) for r in rows)
        n_backing = int(backing.shape[0]) if getattr(backing, "shape", ()) else 0
        for r in self._rows:
            if not (0 <= r < n_backing):
                raise IndexError(f"QDiskSpillRowView row index {r} out of bounds for backing n_q={n_backing}")
        self.shape, self.dtype, self.sharding = (len(self._rows), *tuple(int(s) for s in backing.shape[1:])), np.dtype(backing.dtype), backing.sharding
        self.local_devices, self.local_shape, self.dev_slot_bytes, self.max_stage_bytes = backing.local_devices, backing.local_shape, backing.dev_slot_bytes, backing.max_stage_bytes
        self.dev_stride_bytes = getattr(backing, "dev_stride_bytes", backing.dev_slot_bytes)
        self.slot_stride_bytes = getattr(backing, "slot_stride_bytes", int(self.dev_stride_bytes) * max(1, len(self.local_devices)))
        self._io_agreed_close: bool = False

    closed, nbytes_host, nbytes_disk = _back_prop("closed", False, bool), _back_prop("nbytes_host", 0, int), _back_prop("nbytes_disk", 0, int)
    path, _agree_path = _back_prop("path"), _back_prop("_agree_path")
    scratch_dir = _scratch_dir = property(lambda self: getattr(self._backing, "scratch_dir", None) or getattr(self._backing, "_scratch_dir", None))
    worker_err = property(lambda self: err if (err := getattr(self._backing, "worker_err", None)) is not None else getattr(self._backing, "_worker_err", None))
    _worker_err = property(lambda self: getattr(self._backing, "_worker_err", None),
                           lambda self, v: setattr(self._backing, "_worker_err", v) if hasattr(self._backing, "_worker_err") else None)

    def record_io_error(self, exc: BaseException) -> None:
        if callable(fn := getattr(self._backing, "record_io_error", None)):
            fn(exc)

    def current_io_error(self) -> BaseException | None: return fn() if callable(fn := getattr(self._backing, "current_io_error", None)) else self.worker_err
    def clear_io_error(self, expected: BaseException | None = None) -> None:
        if callable(fn := getattr(self._backing, "clear_io_error", None)):
            fn(expected)
    def agree_io(self, stage: str, *, context_error: BaseException | None = None, extra_error: BaseException | None = None, full_stage: str | None = None) -> None:
        _agree_disk_spill_io(self._backing, stage, context_error=context_error, extra_error=extra_error, full_stage=full_stage)
    def _drop_prefetch(self) -> None: _drop_disk_prefetch(self._backing)

    def _map_q(self, q_idx: int) -> int:
        if not (0 <= (q_i := int(q_idx)) < len(self._rows)):
            raise IndexError(f"QDiskSpillRowView q={q_i} out of bounds for n_q={len(self._rows)}")
        return self._rows[q_i]

    def slot_valid(self, q_idx: int) -> bool:
        mapped = self._map_q(q_idx)
        if callable(fn := getattr(self._backing, "slot_valid", None)):
            return bool(fn(mapped))
        return bool(slots[mapped]) if (slots := getattr(self._backing, "_slot_valid", None)) is not None else (not self.is_deleted())

    def is_deleted(self) -> bool:
        if self.closed or not self._rows:
            return True
        if (slots := getattr(self._backing, "_slot_valid", None)) is not None:
            return not any(bool(slots[r]) for r in self._rows)
        return bool(fn()) if callable(fn := getattr(self._backing, "is_deleted", None)) else False

    (put_async, put_slot_host, put_strip_async, put_subtile_async,
     put_subtile_batch_async, put_cols_async, add_diag_elements, reset_for_reuse) = (
        _ro_view_stub(n) for n in ("put_async", "put_slot_host", "put_strip_async", "put_subtile_async",
                                   "put_subtile_batch_async", "put_cols_async", "add_diag_elements", "reset_for_reuse")
    )

    def get_slot_host(self, q_idx: int, *, agree: bool = True): return self._backing.get_slot_host(self._map_q(q_idx), agree=agree)
    def get_row_strip_sync(self, q_idx: int, r0: int, r1: int, *, dontneed: bool = True, agree: bool = False): return self._backing.get_row_strip_sync(self._map_q(q_idx), r0, r1, dontneed=dontneed, agree=agree)
    def clear_row_slab_cache(self) -> None:
        if callable(clr := getattr(self._backing, "clear_row_slab_cache", None)):
            clr()
    def prefetch(self, q_idx: int) -> None: self._backing.prefetch(self._map_q(q_idx))
    def submit_read_strip(self, q_idx: int, byte_off: int, shape: tuple[int, ...], *, dontneed: bool = True): return self._backing.submit_read_strip(self._map_q(q_idx), byte_off, shape, dontneed=dontneed)
    def finish_read_strip(self, tok, *, agree: bool = False, raise_err: bool = True, dontneed: bool = True): return self._backing.finish_read_strip(tok, agree=agree, raise_err=raise_err, dontneed=dontneed)
    def read_diag_sum(self, q_idx: int, dev, r_idx, c_idx, *, agree: bool = False) -> float: return float(self._backing.read_diag_sum(self._map_q(q_idx), dev, r_idx, c_idx, agree=agree))
    def check_errors(self, *, agree: bool = True, stage: str = "q_disk_spill") -> None: self._backing.check_errors(agree=agree, stage=stage)
    def flush(self, *, agree: bool = False) -> None: self._backing.flush(agree=agree)
    def release_slot(self, q_idx: int) -> None: del q_idx
    def close(
        self,
        *,
        context_error: BaseException | None = None,
        suppress_error: bool = False,
        agree: bool | None = None,
        stage: str = "close",
    ) -> None:
        # Never close self._backing (peer rows remain live), but ALWAYS agree/check
        # sticky errors on self._backing unless explicitly suppressed.
        if context_error is not None:
            self._drop_prefetch()
        if suppress_error:
            return
        do_agree = True if agree is None else bool(agree)
        if do_agree:
            if self._io_agreed_close:
                return
            try:
                self.agree_io(stage, context_error=context_error)
            finally:
                self._io_agreed_close = True
        elif context_error is None:
            err = self.current_io_error()
            if err is not None:
                raise err

    def delete(self) -> None: return None
    release = delete
    def __enter__(self) -> "QDiskSpillRowView": return self
    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, tb
        if self._io_agreed_close:
            return
        self.close(context_error=exc, agree=True, stage="close")


def view_q_spill_rows(qspill, row_indices):
    """Zero-copy row-subset view of a ``QHostSpill``, ``QDiskSpill``, ``QDiskSpillRowView``, or ``HostSpill``."""
    import numpy as np
    disk_fn = _coll_attr("is_disk_spill", is_disk_spill)
    rows = [int(r) for r in np.asarray(row_indices).reshape(-1)]
    if isinstance(qspill, (QSpillBase, HostSpill)) or disk_fn(qspill):
        _assert_leading_q_unsharded(getattr(qspill, "sharding", None))
        n_q_avail = int(qspill.shape[0]) if getattr(qspill, "shape", ()) else 0
        for r in rows:
            if not (0 <= r < n_q_avail):
                raise IndexError(f"view_q_spill_rows: row index {r} out of bounds for n_q={n_q_avail}")
    if isinstance(qspill, QDiskSpillRowView):
        return QDiskSpillRowView(qspill._backing, [qspill._rows[r] for r in rows])
    if disk_fn(qspill):
        return QDiskSpillRowView(qspill, rows)
    tail = tuple(int(s) for s in qspill.shape[1:]) if hasattr(qspill, "shape") else ()
    if isinstance(qspill, QHostSpill):
        return QHostSpill((len(rows), *tail), qspill.dtype, qspill.sharding, [None if qspill.q_shards[r] is None else dict(qspill.q_shards[r]) for r in rows], readonly_ok=qspill.readonly_ok)
    if isinstance(qspill, HostSpill):
        if not qspill.shards or any(buf is None for _, buf in qspill.shards):
            raise RuntimeError("view_q_spill_rows: HostSpill has no live shards (already released)")
        return QHostSpill((len(rows), *tail), np.dtype(qspill.shards[0][1].dtype), qspill.sharding, [{dev: buf[r : r + 1] for dev, buf in qspill.shards} for r in rows])
    if isinstance(qspill, QSpillBase):
        return QHostSpill((len(rows), *tail), np.dtype(qspill.dtype), qspill.sharding, [dict(qspill.get_slot_host(r, agree=False)) if qspill.slot_valid(r) else None for r in rows])
    raise TypeError(f"view_q_spill_rows expects QHostSpill, QDiskSpill, QDiskSpillRowView, or HostSpill; got {type(qspill).__name__}")


# ---------------------------------------------------------------------------
# Unified Per-q D2H Writing & AsyncQHostWriter
# ---------------------------------------------------------------------------

def _ensure_writable_ram_slot(spill: QHostSpill, q_idx: int, dev_shapes: Sequence[tuple[Any, tuple[int, ...]]], dt, *, zero_init: bool = False) -> dict[Any, Any]:
    """Ensure ``spill.q_shards[q_idx][dev]`` holds a writable C-contiguous buffer matching ``shape``."""
    import numpy as np
    if (slot := spill.q_shards[q_idx]) is None:
        slot = spill.q_shards[q_idx] = {}
    for dev, want_shape in dev_shapes:
        existing = slot.get(dev)
        if _is_writable_c_buf(existing, want_shape, dt):
            continue
        if isinstance(existing, np.ndarray) and existing.shape == want_shape and existing.dtype == dt:
            buf = _alloc_host_buf(want_shape, dt)
            _parallel_copy_2d(buf, existing)
        else:
            buf = _alloc_host_buf(want_shape, dt, zero=zero_init)
        slot[dev] = buf
    spill._commit_host_promise_slot(q_idx)
    return slot


def _store_writable_q_shard(spill: QHostSpill, q_idx: int, dev, buf, *, is_cpu: bool) -> None:
    import numpy as np
    if (slot := spill.q_shards[q_idx]) is None:
        slot = spill.q_shards[q_idx] = {}
    src_np, existing = np.asarray(buf), slot.get(dev)
    if _is_writable_c_buf(existing, src_np.shape, src_np.dtype):
        _parallel_copy_2d(existing, src_np)
    elif (not is_cpu) and src_np.flags.c_contiguous and (src_np.flags.writeable or getattr(spill, "readonly_ok", False)):
        slot[dev] = src_np
    else:
        dst = _alloc_host_buf(src_np.shape, src_np.dtype)
        _parallel_copy_2d(dst, src_np)
        slot[dev] = dst
    spill._commit_host_promise_slot(q_idx)


def combine_q_host_slots_to_device(
    slot_maps_by_q: Sequence[Sequence[dict[Any, Any] | None]],
    weights_matrix,
    *,
    global_shape: tuple[int, ...],
    out_dtype,
    sharding,
    max_workers: int | None = None,
) -> list:
    """Compute host-RAM linear combinations ``out[r, q] = sum_l w[r, l] * slot[q][l]`` and restore once."""
    import numpy as np

    w_arr = np.asarray(weights_matrix)
    n_out, n_in = int(w_arr.shape[0]), int(w_arr.shape[1])
    if n_out == 0:
        return []
    shape_t, dt = tuple(int(s) for s in global_shape), np.dtype(out_dtype)
    nq_grp = int(shape_t[0])
    local_devices = _ordered_local_devices(sharding, list(getattr(sharding, "addressable_devices", ())))
    slot_shape = (1, *_local_shape_for_sharding(shape_t, sharding)[1:])
    per_out_bytes = max(1, nq_grp * max(1, len(local_devices)) * int(math.prod(slot_shape)) * int(dt.itemsize))
    r_batch = max(1, min(n_out, _COMBINE_SCRATCH_CAP_BYTES // per_out_bytes))
    results: list[Any] = []
    try:
        for r0 in range(0, n_out, r_batch):
            r1 = min(n_out, r0 + r_batch)
            batch_n = r1 - r0
            w_batch = w_arr[r0:r1]
            q_slots_by_r: list[list[dict[Any, Any]]] = [[{} for _ in range(nq_grp)] for _ in range(batch_n)]
            try:
                for iq in range(nq_grp):
                    row_slots = slot_maps_by_q[iq]
                    active_in = [
                        l_idx for l_idx in range(n_in)
                        if row_slots[l_idx] is not None and bool(np.any(w_batch[:, l_idx] != 0))
                    ]
                    if not active_in:
                        for br in range(batch_n):
                            for dev in local_devices:
                                q_slots_by_r[br][iq][dev] = _alloc_host_buf(slot_shape, dt, zero=True)
                        continue
                    w_iq = w_batch[:, active_in]
                    active_br = [br for br in range(batch_n) if bool(np.any(w_iq[br] != 0))]
                    active_br_set = set(active_br)
                    for br in range(batch_n):
                        if br not in active_br_set:
                            for dev in local_devices:
                                q_slots_by_r[br][iq][dev] = _alloc_host_buf(slot_shape, dt, zero=True)
                    if not active_br:
                        continue
                    in_slots = [row_slots[l_idx] for l_idx in active_in]
                    w_sub = w_iq[active_br]
                    for dev in local_devices:
                        src_dev = [s[dev] for s in in_slots]
                        if len(active_br) == 1:
                            buf = _alloc_host_buf(slot_shape, dt, zero=False)
                            _parallel_lincomb_2d(buf, src_dev, w_sub[0], add=False, max_workers=max_workers)
                            q_slots_by_r[active_br[0]][iq][dev] = buf
                        else:
                            slab = _alloc_host_buf((len(active_br), *slot_shape), dt, zero=False)
                            _parallel_multi_lincomb_2d(slab, src_dev, w_sub, max_workers=max_workers)
                            for idx_r, br in enumerate(active_br):
                                q_slots_by_r[br][iq][dev] = slab[idx_r]
                            del slab
                for br in range(batch_n):
                    tmp = QHostSpill(shape_t, dt, sharding, q_slots_by_r[br])
                    q_slots_by_r[br] = []
                    try:
                        results.append(restore_any_host_spill(tmp, consume=True))
                    except BaseException:
                        release_host_spill(tmp)
                        raise
            finally:
                q_slots_by_r.clear()
        return results
    except BaseException:
        _safe_delete(*results)
        raise


def _write_slot_pairs(spill, q_idx: int, pairs, *, disk: bool, is_cpu: bool) -> None:
    if disk:
        spill.put_async(q_idx, {dev: _detach_host(buf, spill.dtype, is_cpu=is_cpu) for dev, buf in pairs})
    else:
        for dev, buf in pairs:
            _store_writable_q_shard(spill, q_idx, dev, buf, is_cpu=is_cpu)


def _validate_q_host_write(spill: QHostSpill, q0: int, arr) -> tuple[int, int]:
    import numpy as np
    w, q0_i = int(arr.shape[0]), int(q0)
    if q0_i < 0 or q0_i + w > spill.shape[0]:
        raise IndexError(f"write_q_host_slice [{q0_i}:{q0_i + w}) out of bounds for nq={spill.shape[0]}")
    if tuple(int(s) for s in arr.shape[1:]) != spill.shape[1:]:
        raise ValueError(f"write_q_host_slice tail shape {tuple(arr.shape[1:])} != {spill.shape[1:]}")
    if np.dtype(arr.dtype) != np.dtype(spill.dtype):
        raise ValueError(f"write_q_host_slice dtype {np.dtype(arr.dtype)} != {np.dtype(spill.dtype)}")
    # On a 1x1 mesh one layout has two spellings (P() and P(None, 'x', 'y')).
    if arr.sharding != spill.sharding and not (
        hasattr(arr.sharding, "is_equivalent_to")
        and arr.sharding.is_equivalent_to(spill.sharding, arr.ndim)
    ):
        raise ValueError(f"write_q_host_slice sharding {arr.sharding!r} != {spill.sharding!r}")
    return q0_i, w


def _local_shape_for_sharding(shape_t: tuple[int, ...], sharding) -> tuple[int, ...]:
    if hasattr(sharding, "shard_shape"):
        return tuple(int(s) for s in sharding.shard_shape(shape_t))
    mesh, spec = getattr(sharding, "mesh", None), getattr(sharding, "spec", None)
    return tuple(int(shape_t[ax]) // (_spec_axis_factor(mesh, spec, ax) if mesh is not None else 1) for ax in range(len(shape_t)))


def allocate_q_host_spill(
    shape: tuple[int, ...], dtype, sharding, *, preallocate: bool = False, readonly_ok: bool = False,
) -> QHostSpill:
    import numpy as np
    _assert_leading_q_unsharded(sharding)
    shape_t = tuple(int(s) for s in shape)
    if len(shape_t) < 1:
        raise ValueError(f"QHostSpill requires rank >= 1, got shape {shape_t!r}")
    dt = np.dtype(dtype)
    spill = QHostSpill(shape_t, dt, sharding, [None] * shape_t[0], readonly_ok=bool(readonly_ok))
    local_devices = list(getattr(sharding, "addressable_devices", ()))
    if preallocate and local_devices:
        dev_shapes = [(dev, (1, *_local_shape_for_sharding(shape_t, sharding)[1:])) for dev in local_devices]
        for q in range(shape_t[0]):
            _ensure_writable_ram_slot(spill, q, dev_shapes, dt)
    elif (not preallocate) and shape_t[0] > 0:
        n_loc = max(1, len(local_devices))
        slot_shape = (1, *_local_shape_for_sharding(shape_t, sharding)[1:])
        slot_bytes = int(math.prod(int(s) for s in slot_shape)) * int(dt.itemsize) * n_loc
        total_promised = shape_t[0] * slot_bytes
        if total_promised > 0:
            state = [total_promised]
            adjust_host_promised(total_promised)
            spill._host_promise_state = state
            spill._host_promise_slot_bytes = slot_bytes
            spill._host_promise_uncommitted = [True] * shape_t[0]
            spill._host_promise_finalizer = weakref.finalize(spill, _release_host_promise_state, state)
    return spill


def spill_to_q_host(arr, *, delete: bool = True, readonly_ok: bool = False) -> QHostSpill:
    import numpy as np
    _assert_leading_q_unsharded(arr.sharding)
    alloc_fn = _coll_attr("allocate_q_host_spill", allocate_q_host_spill)
    if readonly_ok:
        spill = alloc_fn(tuple(int(s) for s in arr.shape), np.dtype(arr.dtype), arr.sharding, preallocate=False, readonly_ok=True)
    else:
        spill = alloc_fn(tuple(int(s) for s in arr.shape), np.dtype(arr.dtype), arr.sharding, preallocate=False)
    write_q_host_slice(spill, 0, arr, delete=delete)
    return spill


def _stream_disk_nd_slot(spill, q_idx: int, subs: list[tuple[Any, Any]], *, strip_cap: int, is_cpu: bool) -> None:
    """Stream a non-3D slot into ``QDiskSpill`` with strictly 1 XLA compile (fixed-width dynamic_slice)."""
    import numpy as np
    dt, local_shape = np.dtype(spill.dtype), tuple(int(s) for s in spill.local_shape)
    itemsize, ndim = int(dt.itemsize), len(local_shape)
    eff_cap = max(itemsize, min(int(strip_cap), 512 * 1024 * 1024))
    if (plan := _plan_d2h_strips(local_shape, itemsize, eff_cap, min_axis=1)) is not None:
        split_axis, strip_len, sched = plan
    else:
        split_axis = next((d for d in range(1, ndim) if local_shape[d] > 1), ndim - 1)
        strip_len = max(1, min(local_shape[split_axis], eff_cap // max(itemsize, int(math.prod(local_shape[split_axis + 1:])) * itemsize)))
        sched = _strip_schedule(int(local_shape[split_axis]), strip_len)

    inner_stride = int(math.prod(local_shape[split_axis + 1:])) * itemsize
    outer_dims, w_strip = local_shape[1:split_axis], max(1, min(int(strip_len), int(local_shape[split_axis])))
    outer_strides, acc = [0] * len(outer_dims), int(local_shape[split_axis]) * inner_stride
    for k in range(len(outer_dims) - 1, -1, -1):
        outer_strides[k], acc = acc, acc * int(outer_dims[k])

    for outer_idx in (itertools.product(*(range(d) for d in outer_dims)) if outer_dims else ((),)):
        outer_off = sum(int(outer_idx[k]) * outer_strides[k] for k in range(len(outer_dims)))
        for s0, keep_from, dst_start in sched:
            byte_off, trim_sl = outer_off + int(dst_start) * inner_stride, (_axis_slice(ndim, split_axis, keep_from, w_strip) if keep_from > 0 else None)
            for dev, sub in subs:
                st_sub = _dynamic_slice_nd_strip(sub, split_axis, w_strip, outer_idx, s0)
                try:
                    st_np = _detach_host(st_sub, dt, is_cpu=is_cpu)
                finally:
                    _safe_delete(st_sub)
                spill.put_strip_async(q_idx, dev, byte_off, np.ascontiguousarray(st_np[trim_sl]) if trim_sl is not None else st_np)


def write_q_host_slice(spill: QHostSpill, q0: int, arr, *, delete: bool = True) -> None:
    """Write ``arr`` of shape ``(w, *tail)`` into writable ``spill`` slots ``[q0:q0 + w]``."""
    import numpy as np
    q0_i, w = _validate_q_host_write(spill, q0, arr)
    disk, is_cpu, shards = _coll_attr("is_disk_spill", is_disk_spill)(spill), _coll_attr("_is_cpu_array", _is_cpu_array)(arr), arr.addressable_shards
    cap, n_loc = _live_pinned_burst_cap(), max(1, len(shards))
    eff_cap = min(cap, int(spill.max_stage_bytes)) if disk else cap
    per_q_bytes = (int(shards[0].data.nbytes) // max(1, w)) if shards else 0
    slice_1q = _coll_attr("_dynamic_slice_1q", _dynamic_slice_1q)

    if shards and ((per_q_bytes * n_loc) if disk else per_q_bytes) > eff_cap:
        if len(spill.shape) == 3:
            _coll_attr("write_q_host_subtile", write_q_host_subtile)(
                spill, arr, rs=0, rlo=0, rhi=int(shards[0].data.shape[1]), cs=0, clo=0, chi=int(shards[0].data.shape[2]), q0=q0_i, delete=delete,
            )
            return
        strip_cap = max(int(np.dtype(spill.dtype).itemsize), _double_buf_strip_cap(eff_cap) // n_loc) if disk else _double_buf_strip_cap(cap)
        try:
            for i in range(w):
                q_idx, subs = q0_i + i, []
                try:
                    subs = [(sh.device, sh.data if w == 1 else slice_1q(sh.data, i)) for sh in shards]
                    if disk:
                        _stream_disk_nd_slot(spill, q_idx, subs, strip_cap=strip_cap, is_cpu=is_cpu)
                    else:
                        if (slot := spill.q_shards[q_idx]) is None:
                            slot = spill.q_shards[q_idx] = {}
                        for dev, sub in subs:
                            slot[dev] = _spill_shard_strip_chunked(sub, strip_cap=strip_cap, min_axis=1, dst=slot.get(dev))
                        spill._commit_host_promise_slot(q_idx)
                finally:
                    if w > 1:
                        _delete_subs(subs)
        finally:
            if delete:
                _safe_delete(arr)
        return

    try:
        if is_cpu:
            raw_by_dev = [(sh.device, np.asarray(sh.data)) for sh in shards]
            for i in range(w):
                _write_slot_pairs(spill, q0_i + i, [(dev, raw[i:i + 1]) for dev, raw in raw_by_dev], disk=disk, is_cpu=True)
        elif w == 1:
            _write_slot_pairs(spill, q0_i, _launch_shard_strips(shards), disk=disk, is_cpu=False)
        else:
            for i in range(w):
                subs = _launch_shard_strips(shards, lambda d, _i=i: slice_1q(d, _i))
                try:
                    _write_slot_pairs(spill, q0_i + i, subs, disk=disk, is_cpu=False)
                finally:
                    _delete_subs(subs)
    finally:
        if delete:
            _safe_delete(arr)


def _submit_disk_subtile_batch(spill, batch: list[tuple[int, Any, int, int, Any]]) -> None:
    if not batch:
        return
    if callable(batch_fn := getattr(spill, "put_subtile_batch_async", None)):
        batch_fn(batch)
    else:
        for q_i, dev_i, r_i, c_i, blk_i in batch:
            spill.put_subtile_async(q_i, dev_i, r_i, c_i, blk_i)


def write_q_host_subtile(
    spill: QHostSpill, arr_sub, rs: int, rlo: int, rhi: int, cs: int, clo: int, chi: int, *, q0: int = 0, delete: bool = False,
) -> None:
    """Copy live ``[rlo:rhi, clo:chi]`` of a 3D sub-tile into writable ``spill`` in bounded strips."""
    import numpy as np
    _assert_leading_q_unsharded(spill.sharding)
    _assert_leading_q_unsharded(arr_sub.sharding)
    if len(spill.shape) != 3 or int(arr_sub.ndim) != 3:
        raise ValueError(f"write_q_host_subtile requires 3D spill and arr_sub; got {spill.shape} and {arr_sub.shape}")
    q0_i, nq_sub = int(q0), int(arr_sub.shape[0])
    if q0_i < 0 or q0_i + nq_sub > int(spill.shape[0]):
        raise IndexError(f"write_q_host_subtile q=[{q0_i}:{q0_i + nq_sub}) out of bounds for nq={spill.shape[0]}")
    if np.dtype(arr_sub.dtype) != np.dtype(spill.dtype):
        raise ValueError(f"write_q_host_subtile dtype {np.dtype(arr_sub.dtype)} != {np.dtype(spill.dtype)}")
    if not (shards := arr_sub.addressable_shards):
        if delete:
            _safe_delete(arr_sub)
        return

    _, mu_loc, nu_loc = _local_shape_for_sharding(tuple(int(s) for s in spill.shape), spill.sharding)
    s_mu, s_nu = int(shards[0].data.shape[1]), int(shards[0].data.shape[2])
    rs_i, rlo_i, rhi_i, cs_i, clo_i, chi_i = int(rs), int(rlo), int(rhi), int(cs), int(clo), int(chi)
    dst_r0, dst_r1, dst_c0, dst_c1 = rs_i + rlo_i, rs_i + rhi_i, cs_i + clo_i, cs_i + chi_i
    for lbl, a, b, lim in (("row live", rlo_i, rhi_i, s_mu), ("col live", clo_i, chi_i, s_nu), ("dest rows", dst_r0, dst_r1, mu_loc), ("dest cols", dst_c0, dst_c1, nu_loc)):
        if not (0 <= a <= b <= lim):
            raise IndexError(f"write_q_host_subtile {lbl} [{a}:{b}) out of bounds for {lim}")

    try:
        dt, disk_mode, nr, nc = np.dtype(spill.dtype), _coll_attr("is_disk_spill", is_disk_spill)(spill), rhi_i - rlo_i, chi_i - clo_i
        if not disk_mode:
            partial, dev_shapes = (nr < mu_loc or nc < nu_loc or dst_r0 > 0 or dst_c0 > 0), [(sh.device, (1, mu_loc, nu_loc)) for sh in shards]
            for iq in range(nq_sub):
                _ensure_writable_ram_slot(spill, q0_i + iq, dev_shapes, dt, zero_init=partial)
        if nq_sub == 0 or nr == 0 or nc == 0:
            return

        is_cpu, itemsize, n_loc_devs, cap = _coll_attr("_is_cpu_array", _is_cpu_array)(arr_sub), int(dt.itemsize), max(1, len(shards)), _live_pinned_burst_cap()
        chunk_cap = min(cap, int(spill.max_stage_bytes)) if disk_mode else cap
        disk_batch, disk_bytes = [], [0]

        def _push_disk(q_i: int, dev_i, r_i: int, c_i: int, arr_2d) -> None:
            blk_c = _detach_host(arr_2d, dt, is_cpu=is_cpu)
            if disk_batch and disk_bytes[0] + int(blk_c.nbytes) > chunk_cap:
                _submit_disk_subtile_batch(spill, disk_batch)
                disk_batch.clear()
                disk_bytes[0] = 0
            disk_batch.append((q_i, dev_i, r_i, c_i, blk_c))
            disk_bytes[0] += int(blk_c.nbytes)

        if is_cpu and (nq_sub * nr * nc * itemsize * (n_loc_devs if disk_mode else 1)) <= chunk_cap:
            for sh in shards:
                dev, raw = sh.device, np.asarray(sh.data)
                for iq in range(nq_sub):
                    blk = raw[iq, rlo_i:rhi_i, clo_i:chi_i]
                    _push_disk(q0_i + iq, dev, dst_r0, dst_c0, blk) if disk_mode else _parallel_copy_2d(spill.q_shards[q0_i + iq][dev][0, dst_r0:dst_r1, dst_c0:dst_c1], blk)
        else:
            strip_cap = max(itemsize, _double_buf_strip_cap(chunk_cap) // n_loc_devs) if disk_mode else _double_buf_strip_cap(chunk_cap)
            tasks = _plan_3d_subtile_tasks(nq_sub, rlo_i, nr, clo_i, nc, dst_r0, dst_c0, itemsize, strip_cap)
            sub3d_fn = _coll_attr("_dynamic_slice_subtile_3d", _dynamic_slice_subtile_3d)

            def _drain(pkg):
                iq_c, tr0, tr1, tc0, tc1, subs_c = pkg
                try:
                    for dev, sub in subs_c:
                        _push_disk(q0_i + iq_c, dev, tr0, tc0, np.asarray(sub)[0]) if disk_mode else _parallel_copy_2d(spill.q_shards[q0_i + iq_c][dev][0, tr0:tr1, tc0:tc1], np.asarray(sub)[0])
                finally:
                    _delete_subs(subs_c)

            _run_double_buf_d2h(
                tasks,
                lambda t: (t[0], t[5], t[5] + t[2], t[6], t[6] + t[4], _launch_shard_strips(shards, lambda d, _t=t: sub3d_fn(d, _t[0], _t[1], _t[2], _t[3], _t[4]))),
                _drain, lambda pkg: _delete_subs(pkg[5]),
            )
        if disk_mode and disk_batch:
            _submit_disk_subtile_batch(spill, disk_batch)
    finally:
        if delete:
            _safe_delete(arr_sub)


def _drain_queue_with_cleanup(items: list, body_fn: Callable[[Any], None], cleanup_fn: Callable[[Any], None]) -> None:
    for idx, item in enumerate(items):
        try:
            body_fn(item)
        except BaseException:
            for rem in items[idx + 1:]:
                cleanup_fn(rem)
            raise


class AsyncQHostWriter:
    """Asynchronous pipelined D2H writer into :class:`QHostSpill` / :class:`QDiskSpill` containers."""

    d2h_done_on_submit: bool = False
    supports_strip_overlap: bool = True

    def __init__(self, *, disk_spills: Sequence[Any] | None = None) -> None:
        self._pending: list[tuple[Any, int, Any, list[tuple[Any, Any]], bool]] = []
        self._pending_strips: list[tuple[Any, int, int, tuple, list[tuple[Any, Any]]]] = []
        self._copy_futs: list[Any] = []
        self._copy_exec = None
        self._disk_spills: list[Any] = []
        for sp in (disk_spills or ()):
            self.register_disk_spill(sp)

    def register_disk_spill(self, spill: Any) -> None:
        if spill is not None and _coll_attr("is_disk_spill", is_disk_spill)(spill) and not any(s is spill for s in self._disk_spills):
            self._disk_spills.append(spill)

    has_pending = property(lambda self: bool(self._pending or self._pending_strips or self._copy_futs))

    def _pending_per_dev_bytes(self) -> int:
        return sum(int(ps[0][1].nbytes) for _, _, _, ps, _ in self._pending if ps) + sum(int(sb) for _, _, sb, _, _ in self._pending_strips)

    def submit_host_work(self, fn: Callable, *args, max_inflight: int = 2) -> None:
        """Submit pure-host work onto the writer's serialized lane with bounded in-flight backpressure."""
        if self._copy_exec is None:
            from file_io._rank_local_scratch import SerialLane, _get_shared_io_pool
            self._copy_exec = SerialLane(_get_shared_io_pool)
        limit = max(1, int(max_inflight))
        try:
            while len(self._copy_futs) >= limit:
                self._copy_futs.pop(0).result()
            self._copy_futs.append(self._copy_exec.submit(fn, *args))
        except BaseException:
            if self._copy_futs:
                concurrent.futures.wait(self._copy_futs)
                self._copy_futs.clear()
            raise

    def _enqueue_host_copy(self, copy_pairs: list[tuple[Any, Any]], *, async_copy: bool) -> None:
        if not copy_pairs:
            return
        if not async_copy:
            for d_v, s_v in copy_pairs:
                _parallel_copy_2d(d_v, s_v)
            return
        self.submit_host_work(lambda ps: [_parallel_copy_2d(d, s) for d, s in ps], copy_pairs, max_inflight=2)

    def _drain_copy_futs(self, *, suppress_err: bool = False) -> None:
        futs, self._copy_futs, first_err = self._copy_futs, [], None
        for fut in futs:
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                first_err = first_err or exc
        if first_err is not None and not suppress_err:
            raise first_err

    def _drain_strip_pkg(self, pkg, *, async_copy: bool) -> None:
        import numpy as np
        spill, q0_i, _sb, desc, subs = pkg
        disk, is_cpu_fn, kind = _coll_attr("is_disk_spill", is_disk_spill)(spill), _coll_attr("_is_cpu_array", _is_cpu_array), desc[0]
        extracted: list[tuple[Any, Any]] = []
        try:
            src_sl = _axis_slice(desc[5], desc[1], desc[2], desc[4]) if (kind != "3d" and desc[2] > 0) else None
            for dev, sub in subs:
                raw = np.asarray(sub)[0] if kind == "3d" else np.asarray(sub)
                val = raw[src_sl] if src_sl is not None else raw
                extracted.append((dev, _detach_host(val, spill.dtype, is_cpu=is_cpu_fn(sub)) if disk else val))
        finally:
            _delete_subs(subs)
        if disk:
            if kind == "3d":
                for dev, raw_c in extracted:
                    spill.put_subtile_async(q0_i, dev, desc[1], desc[3], raw_c)
            else:
                byte_off = int(desc[3]) * int(math.prod(int(s) for s in spill.local_shape[desc[1] + 1:])) * int(np.dtype(spill.dtype).itemsize)
                for dev, raw_c in extracted:
                    spill.put_strip_async(q0_i, dev, byte_off, raw_c)
            return
        slot = spill.q_shards[q0_i]
        dst_sl = (0, slice(desc[1], desc[2]), slice(desc[3], desc[4])) if kind == "3d" else _axis_slice(desc[5], desc[1], desc[3], desc[3] + desc[4] - desc[2])
        self._enqueue_host_copy([(slot[dev][dst_sl], v) for dev, v in extracted], async_copy=async_copy)

    def _flush_gpu_pending(self, *, async_strip_copy: bool = False) -> None:
        disk_fn, is_cpu_fn = _coll_attr("is_disk_spill", is_disk_spill), _coll_attr("_is_cpu_array", _is_cpu_array)
        if self._pending:
            items, self._pending = self._pending, []

            def _do_item(item):
                spill, q0_i, arr, pending_shards, delete = item
                try:
                    if disk_fn(spill):
                        slot_map = {dev: _detach_host(buf, spill.dtype, is_cpu=is_cpu_fn(arr)) for dev, buf in pending_shards}
                        if delete:
                            _safe_delete(arr)
                        spill.put_async(q0_i, slot_map)
                    else:
                        _write_slot_pairs(spill, q0_i, pending_shards, disk=False, is_cpu=False)
                        if delete:
                            _safe_delete(arr)
                except BaseException:
                    if delete:
                        _safe_delete(arr)
                    raise

            _drain_queue_with_cleanup(items, _do_item, lambda it: _safe_delete(it[2]) if it[4] else None)
        if self._pending_strips:
            strips, self._pending_strips = self._pending_strips, []
            _drain_queue_with_cleanup(strips, lambda p: self._drain_strip_pkg(p, async_copy=async_strip_copy), lambda p: _delete_subs(p[4]))

    def _submit_strip_chunked(self, spill, q0_i: int, arr, shards, *, cap: int, delete: bool, overlap: bool) -> None:
        import numpy as np
        disk, dt = _coll_attr("is_disk_spill", is_disk_spill)(spill), np.dtype(spill.dtype)
        n_loc = max(1, len(shards))
        dev_scale = n_loc if disk else 1
        itemsize, local_shape = int(dt.itemsize), tuple(int(s) for s in shards[0].data.shape)
        strip_cap = max(itemsize, _double_buf_strip_cap(cap) // n_loc) if disk else _double_buf_strip_cap(cap)
        ndim = len(local_shape)

        def _mk_pkg(desc, slice_fn):
            subs = _launch_shard_strips(shards, slice_fn)
            return (spill, q0_i, int(subs[0][1].nbytes) if subs else 0, desc, subs)

        if ndim == 3:
            if not (tasks := _plan_3d_subtile_tasks(1, 0, local_shape[1], 0, local_shape[2], 0, 0, itemsize, strip_cap)):
                if delete:
                    _safe_delete(arr)
                return
            first_bytes, sub3d_fn = tasks[0][2] * tasks[0][4] * itemsize, _coll_attr("_dynamic_slice_subtile_3d", _dynamic_slice_subtile_3d)
            launch_t = lambda t: _mk_pkg(("3d", t[5], t[5] + t[2], t[6], t[6] + t[4]), lambda d: sub3d_fn(d, 0, t[1], t[2], t[3], t[4]))
        else:
            plan = _plan_d2h_strips(local_shape, itemsize, strip_cap, min_axis=1)
            if plan is None or (disk and plan[0] > 1 and int(math.prod(local_shape[1:plan[0]])) != 1):
                if self.has_pending:
                    self.flush()
                _coll_attr("write_q_host_slice", write_q_host_slice)(spill, q0_i, arr, delete=delete)
                return
            split_axis, strip_len, tasks = plan
            first_bytes, dim_fn = max(1, (int(shards[0].data.nbytes) // max(1, local_shape[split_axis])) * strip_len), _coll_attr("_dynamic_slice_dim", _dynamic_slice_dim)
            launch_t = lambda t: _mk_pkg(("nd", split_axis, t[1], t[2], strip_len, ndim), lambda d: dim_fn(d, split_axis, t[0], strip_len))

        if not disk:
            _ensure_writable_ram_slot(spill, q0_i, [(sh.device, tuple(int(s) for s in sh.data.shape)) for sh in shards], dt)
        if (self._pending or self._pending_strips) and ((self._pending_per_dev_bytes() + first_bytes) * dev_scale) > cap:
            self._flush_gpu_pending(async_strip_copy=overlap)

        first = [True]

        def _launch_and_overlap(t):
            pkg = launch_t(t)
            if first[0]:
                first[0] = False
                if self._pending or self._pending_strips:
                    self._flush_gpu_pending(async_strip_copy=overlap)
            return pkg

        try:
            last_pkg = _run_double_buf_d2h(tasks, _launch_and_overlap, lambda p: self._drain_strip_pkg(p, async_copy=overlap),
                                           lambda p: _delete_subs(p[4]), single_buffered=(first_bytes > strip_cap), keep_last=True)
        finally:
            if delete:
                _safe_delete(arr)
        if last_pkg is not None:
            if overlap and (last_pkg[2] * dev_scale) <= cap:
                self._pending_strips.append(last_pkg)
            else:
                self._drain_strip_pkg(last_pkg, async_copy=False)
                self._drain_copy_futs()

    def submit(self, spill: QHostSpill, q0: int, arr, *, delete: bool = True, overlap: bool = True, flush_prior: bool = True) -> None:
        q0_i, w = _validate_q_host_write(spill, q0, arr)
        if (disk := _coll_attr("is_disk_spill", is_disk_spill)(spill)):
            self.register_disk_spill(spill)
        if flush_prior and self.has_pending:
            self.flush()
        shards, cap = arr.addressable_shards, (min(_live_pinned_burst_cap(), int(spill.max_stage_bytes)) if disk else _live_pinned_burst_cap())
        n_loc = max(1, len(shards))
        dev_scale = n_loc if disk else 1
        shard_bytes = int(shards[0].data.nbytes) if shards else 0
        eff_shard_bytes = shard_bytes * dev_scale
        if (not overlap) or w != 1 or _coll_attr("_is_cpu_array", _is_cpu_array)(arr):
            if self.has_pending and (eff_shard_bytes > cap or (self._pending_per_dev_bytes() * dev_scale + eff_shard_bytes) > cap):
                self.flush()
            _coll_attr("write_q_host_slice", write_q_host_slice)(spill, q0_i, arr, delete=delete)
            return
        if eff_shard_bytes > cap:
            self._submit_strip_chunked(spill, q0_i, arr, shards, cap=cap, delete=delete, overlap=True)
            return
        if self.has_pending and (self._pending_per_dev_bytes() * dev_scale + eff_shard_bytes) > cap:
            self.flush()
        self._pending.append((spill, q0_i, arr, _launch_shard_strips(shards), bool(delete)))

    def flush(self) -> None:
        if self.has_pending:
            try:
                self._flush_gpu_pending(async_strip_copy=False)
            finally:
                self._drain_copy_futs()

    def discard(self) -> None:
        items, self._pending, strips, self._pending_strips = self._pending, [], self._pending_strips, []
        for _, _, arr, _, delete in items:
            if delete:
                _safe_delete(arr)
        for pkg in strips:
            _delete_subs(pkg[4])
        self._drain_copy_futs(suppress_err=True)

    def _shutdown_exec(self) -> None:
        if (ex := self._copy_exec) is not None:
            self._copy_exec = None
            ex.shutdown(wait=True)

    def close(self, *, suppress_error: bool = False) -> None:
        try:
            self.discard() if suppress_error else self.flush()
        finally:
            self._disk_spills.clear()
            self._shutdown_exec()

    def __enter__(self) -> "AsyncQHostWriter": return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        disk_spills, self._disk_spills, flush_err, first_agreed_err = list(self._disk_spills), [], None, None
        try:
            if exc_type is None:
                try:
                    self.flush()
                except BaseException as f_exc:  # noqa: BLE001
                    flush_err = f_exc
                    self.discard()
            else:
                self.discard()
            active_err = exc if exc_type is not None else flush_err
            for ds in disk_spills:
                local_err = None
                if not getattr(ds, "closed", False):
                    try:
                        ds.flush(agree=False)
                    except BaseException as io_exc:  # noqa: BLE001
                        local_err = io_exc
                try:
                    _agree_disk_spill_io(ds, "flush", context_error=active_err, extra_error=local_err, full_stage="q_disk_spill.flush")
                except BaseException as agreed_exc:  # noqa: BLE001
                    first_agreed_err = first_agreed_err or agreed_exc
            if exc_type is None and (err_out := (flush_err or first_agreed_err)) is not None:
                raise err_out
        finally:
            self._shutdown_exec()
        return False


# ---------------------------------------------------------------------------
# Host heap trimming & spill release / accounting
# ---------------------------------------------------------------------------

_LIBC_MALLOC_INIT, _LIBC_MALLINFO2, _LIBC_MALLOC_TRIM, _HOST_HEAP_TRIM_MIN_BYTES = False, None, None, 128 * 1024 * 1024


def _glibc_malloc_hooks():
    global _LIBC_MALLOC_INIT, _LIBC_MALLINFO2, _LIBC_MALLOC_TRIM
    if _LIBC_MALLOC_INIT:
        return (_LIBC_MALLINFO2, _LIBC_MALLOC_TRIM) if (_LIBC_MALLINFO2 and _LIBC_MALLOC_TRIM) else None
    _LIBC_MALLOC_INIT = True
    try:
        import ctypes, ctypes.util
        if not sys.platform.startswith("linux"):
            return None
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")

        class _Mallinfo2(ctypes.Structure):
            _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]

        info, trim = libc.mallinfo2, libc.malloc_trim
        info.argtypes, info.restype, trim.argtypes, trim.restype = [], _Mallinfo2, [ctypes.c_size_t], ctypes.c_int
        _LIBC_MALLINFO2, _LIBC_MALLOC_TRIM = info, trim
        return info, trim
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _maybe_trim_host_heap(freed_bytes: int) -> bool:
    threshold = _HOST_HEAP_TRIM_MIN_BYTES
    try:
        import runtime
        if isinstance(policy := getattr(runtime, "_MALLOC_TUNE", None), dict):
            if policy.get("applied") is False or (policy.get("trim_mb") is not None and int(policy["trim_mb"]) < 0):
                return False
            if policy.get("trim_mb") is not None:
                threshold = max(_HOST_HEAP_TRIM_MIN_BYTES, int(policy["trim_mb"]) * 1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    if int(freed_bytes) < threshold or (hooks := _coll_attr("_glibc_malloc_hooks", _glibc_malloc_hooks)()) is None:
        return False
    try:
        if int(hooks[0]().fordblks) < threshold:
            return False
        hooks[1](0)
        return True
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def release_q_slice(spill: QHostSpill, q0: int, q1: int) -> None:
    if _coll_attr("is_disk_spill", is_disk_spill)(spill) or not isinstance(spill, QHostSpill):
        for q in range(max(0, int(q0)), min(int(spill.shape[0]), int(q1))):
            spill.release_slot(q)
        return
    freed = 0
    for q in range(max(0, int(q0)), min(len(spill.q_shards), int(q1))):
        spill._commit_host_promise_slot(q)
        if (slot := spill.q_shards[q]) is not None:
            freed += sum(int(getattr(b, "nbytes", 0)) for b in slot.values())
            spill.q_shards[q] = None
    if freed >= _HOST_HEAP_TRIM_MIN_BYTES:
        _maybe_trim_host_heap(freed)


def q_host_spill_nbytes(spill: QHostSpill) -> int:
    if _coll_attr("is_disk_spill", is_disk_spill)(spill):
        return int(spill.nbytes_host)
    if isinstance(spill, QHostSpill):
        return sum(int(b.nbytes) for slot in spill.q_shards if slot is not None for b in slot.values() if b is not None)
    return sum(int(b.nbytes) for q in range(int(spill.shape[0])) if spill.slot_valid(q) for b in spill.get_slot_host(q, agree=False).values() if b is not None)


def _is_q_store_duck(obj) -> bool:
    """Duck-type check for ``common.q_store.QStoreBase`` without importing ``q_store``."""
    return callable(getattr(obj, "host_resident_bytes", None)) and callable(getattr(obj, "release", None))


def _is_spill_tree_leaf(obj) -> bool:
    """True for spill containers (``HostSpill``, ``QSpillBase``, ``QStore``) that must stay pytree leaves."""
    return bool(_coll_attr("is_host_spill", is_host_spill)(obj) or _is_q_store_duck(obj))


def release_spill_tree(tree, *, is_leaf=None) -> None:
    """Safely release every ``HostSpill``, ``QSpillBase``, ``QStore``, and live ``jax.Array`` in ``tree``.

    Deduplicates aliased leaves by ``id()`` so shared objects are released once,
    and ignores ``None``, NumPy arrays, already-deleted arrays, tracers, and scalars.
    """
    import jax

    leaf_pred = _is_spill_tree_leaf if is_leaf is None else (lambda x: _is_spill_tree_leaf(x) or bool(is_leaf(x)))
    is_spill_fn = _coll_attr("is_host_spill", is_host_spill)
    release_fn = _coll_attr("release_host_spill", release_host_spill)
    seen: set[int] = set()
    for leaf in jax.tree.leaves(tree, is_leaf=leaf_pred):
        lid = id(leaf)
        if lid in seen:
            continue
        seen.add(lid)
        if _is_q_store_duck(leaf):
            leaf.release()
        elif is_spill_fn(leaf):
            release_fn(leaf)
        else:
            safe_delete(leaf)


def spill_tree_host_bytes(tree, *, include_numpy: bool = True, is_leaf=None) -> int:
    """Total host-resident bytes held by spill containers (and optionally ``np.ndarray``) in ``tree``.

    Deduplicates aliased leaves by ``id()`` and guards ``buf is not None`` on every
    shard entry.  Live device ``jax.Array`` leaves contribute ``0`` host bytes.
    """
    import jax
    import numpy as np

    leaf_pred = _is_spill_tree_leaf if is_leaf is None else (lambda x: _is_spill_tree_leaf(x) or bool(is_leaf(x)))
    is_q_fn = _coll_attr("is_q_spill", is_q_spill)
    q_nbytes_fn = _coll_attr("q_host_spill_nbytes", q_host_spill_nbytes)
    total = 0
    seen: set[int] = set()
    for leaf in jax.tree.leaves(tree, is_leaf=leaf_pred):
        lid = id(leaf)
        if lid in seen:
            continue
        seen.add(lid)
        if _is_q_store_duck(leaf):
            total += int(leaf.host_resident_bytes())
        elif isinstance(leaf, HostSpill):
            shards = leaf.shards.values() if isinstance(leaf.shards, dict) else (b for _, b in leaf.shards)
            total += sum(int(getattr(buf, "nbytes", 0)) for buf in shards if buf is not None)
        elif is_q_fn(leaf):
            total += int(q_nbytes_fn(leaf))
        elif include_numpy and isinstance(leaf, np.ndarray):
            total += int(leaf.nbytes)
    return int(total)


def _ordered_local_devices(sh, fallback_keys: list) -> list:
    if (assign := getattr(sh, "_addressable_device_assignment", None)) is not None:
        sh_devs = list(assign)
    else:
        mesh = getattr(sh, "mesh", None)
        sh_devs = list(mesh.local_devices) if (mesh is not None and hasattr(mesh, "local_devices")) else list(fallback_keys)
    return sh_devs if set(sh_devs) == set(fallback_keys) else list(fallback_keys)


# ---------------------------------------------------------------------------
# Unified Strip-H2D Engine (_DoubleBufferedH2DPipeline + _open_disk_strip_reader)
# ---------------------------------------------------------------------------

class _DoubleBufferedH2DPipeline:
    """Bounded 2-strip ping-pong H2D pipeline with reusable host staging & exception-safe teardown."""

    def __init__(self, out, *, pipeline: bool = True, on_done: Callable[[Any], None] | None = None, delete_out_on_error: bool = True) -> None:
        self.out, self.pipeline, self._on_done, self._delete_out_on_error = out, bool(pipeline), on_done, bool(delete_out_on_error)
        self._prev_devs: tuple = ()
        self._prev_stack: contextlib.ExitStack | None = None
        self._prev_done_tok: Any = None
        self.step: int = 0

    ping = property(lambda self: self.step & 1)

    def stage_contiguous_shards(
        self, local_devices: list, view_fn: Callable[[Any], Any], dtype, *,
        add_leading_axis: bool = False, stage_cache: dict | None = None, cache_tag: int = 0,
    ) -> tuple[list[tuple[Any, Any]], contextlib.ExitStack]:
        import numpy as np
        dt, stack, ping_base, local_pairs = np.dtype(dtype), contextlib.ExitStack(), self.ping * len(local_devices), []
        try:
            for dev_idx, dev in enumerate(local_devices):
                view = view_fn(dev)
                if view.flags.c_contiguous and view.dtype == dt:
                    stage = view
                else:
                    if stage_cache is not None:
                        key = (self.ping, dev, int(cache_tag), dt)
                        entry = stage_cache.get(key)
                        flat_buf = entry[0] if (entry is not None and entry[0].size >= view.size) else np.empty((int(view.size),), dtype=dt, order="C")
                        stage_cache[key] = (flat_buf,)
                        stage = flat_buf[:view.size].reshape(view.shape)
                    else:
                        stage = stack.enter_context(_checkout_reusable_stage_buf(view.shape, dt, slot=ping_base + dev_idx))
                    if view.size > 0:
                        if view.dtype == dt:
                            _parallel_copy_2d(stage[0], view[0]) if (view.ndim == 3 and view.shape[0] == 1) else _parallel_copy_2d(stage, view)
                        else:
                            np.copyto(stage, view)
                local_pairs.append((dev, stage[None, ...] if add_leading_axis else stage))
        except BaseException:
            stack.close()
            raise
        return local_pairs, stack

    def _retire_prev(self, *, sync: bool = True, run_done: bool = True) -> None:
        import jax
        if self._prev_devs:
            if sync and self.out is not None:
                jax.block_until_ready(self.out)
            _safe_delete(*self._prev_devs)
            self._prev_devs = ()
        if self._prev_stack is not None:
            self._prev_stack.close()
            self._prev_stack = None
        tok, self._prev_done_tok = self._prev_done_tok, None
        if run_done and tok is not None and self._on_done is not None:
            self._on_done(tok)

    def submit(self, dev_arrays, update_fn: Callable, *, stage_stack: contextlib.ExitStack | None = None, done_token: Any = None):
        import jax
        devs = (dev_arrays,) if (isinstance(dev_arrays, jax.Array) or not isinstance(dev_arrays, (tuple, list))) else tuple(dev_arrays)
        try:
            if self.pipeline:
                self._retire_prev(sync=True)
            self.out = update_fn(self.out)
            self._prev_devs, self._prev_stack, self._prev_done_tok, devs, stage_stack = devs, stage_stack, done_token, (), None
            if not self.pipeline:
                self._retire_prev(sync=True)
            self.step += 1
            return self.out
        except BaseException:
            _safe_delete(*devs)
            if stage_stack is not None:
                stage_stack.close()
            raise

    def stage_and_submit(
        self, local_devices: list, view_fn: Callable[[Any], Any], dtype, global_shape: tuple[int, ...], sharding,
        update_fn: Callable, *, add_leading_axis: bool = False, done_token: Any = None, stage_cache: dict | None = None, cache_tag: int = 0,
    ):
        local_pairs, st_stack = self.stage_contiguous_shards(
            local_devices, view_fn, dtype, add_leading_axis=add_leading_axis, stage_cache=stage_cache, cache_tag=cache_tag,
        )
        try:
            strip_dev = _put_local_device_shards(global_shape, sharding, local_pairs)
        except BaseException:
            st_stack.close()
            raise
        return self.submit(strip_dev, lambda dst: update_fn(dst, strip_dev), stage_stack=st_stack, done_token=done_token)

    def abort(self) -> None:
        self._retire_prev(sync=False, run_done=False)
        if self._delete_out_on_error:
            _safe_delete(self.out)

    def __enter__(self) -> "_DoubleBufferedH2DPipeline": return self
    def __exit__(self, exc_type, exc, tb) -> None: self.abort() if exc_type is not None else self._retire_prev(sync=True)


@contextlib.contextmanager
def _open_disk_strip_reader(spill, tasks, *, stage: str, dontneed: bool = True, agree: bool = True):
    """Synchronous double-buffered async POSIX strip reader with guaranteed drain & optional agreement."""
    kw, state, ctx_err = ({} if dontneed else {"dontneed": False}), [None, None], None

    def _iter_strips():
        if not tasks:
            return
        state[0] = spill.submit_read_strip(*tasks[0][1:], **kw)
        for idx, (meta, *_rest) in enumerate(tasks):
            state[1] = spill.submit_read_strip(*tasks[idx + 1][1:], **kw) if idx + 1 < len(tasks) else None
            buf_map = spill.finish_read_strip(state[0], agree=False, raise_err=False, **kw)
            state[0], state[1] = state[1], None
            yield meta, buf_map
            del buf_map

    try:
        yield _iter_strips()
    except BaseException as exc:  # noqa: BLE001
        ctx_err = exc
        raise
    finally:
        for i in (0, 1):
            tok, state[i] = state[i], None
            if tok is not None:
                try:
                    spill.finish_read_strip(tok, agree=False, raise_err=False, **kw)
                except BaseException as fin_exc:  # noqa: BLE001
                    if callable(rec := getattr(spill, "record_io_error", None)):
                        rec(fin_exc)
        if agree:
            if ctx_err is not None:
                _drop_disk_prefetch(spill)
            _agree_disk_spill_io(spill, stage, context_error=ctx_err, full_stage=stage)
        else:
            if ctx_err is not None or getattr(spill, "_prefetch_from_full_used", False):
                _drop_disk_prefetch(spill)
            if ctx_err is None:
                if callable(chk := getattr(spill, "check_errors", None)):
                    chk(agree=False, stage=stage)
                elif (err := (getattr(spill, "worker_err", None) or getattr(spill, "_worker_err", None))) is not None:
                    raise err


def _stream_mesh_key(mesh) -> tuple:
    return (tuple(mesh.axis_names), tuple(int(v) for v in mesh.devices.shape), tuple(int(d.id) for d in mesh.devices.flat))


def _get_stream_restore_zeros_fn(mesh, shape_t: tuple[int, ...], j_dtype, sh):
    import jax, jax.numpy as jnp

    def _build():
        def _host_spill_stream_zeros():
            return jnp.zeros(shape_t, dtype=j_dtype)

        return jax.jit(_host_spill_stream_zeros, out_shardings=sh)

    return _cached(_STREAM_RESTORE_ZEROS_CACHE, (_stream_mesh_key(mesh), shape_t, str(j_dtype), sh.spec), _build)


def _get_stream_restore_q_fn(mesh, sh):
    import jax

    def _build():
        def _host_spill_stream_update_q(dst, sl, qi):
            return jax.lax.dynamic_update_slice_in_dim(dst, sl, qi, axis=0)

        return jax.jit(_host_spill_stream_update_q, donate_argnums=(0,), out_shardings=sh)

    return _cached(_STREAM_RESTORE_UPDATE_CACHE, (_stream_mesh_key(mesh), sh.spec), _build)


def _get_stream_restore_axes_fn(mesh, sh, *, ndim: int, axes: tuple[int, ...]):
    import jax, jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as _P
    spec_raw, nd, ax_t = tuple(sh.spec), int(ndim), tuple(int(a) for a in axes)
    spec_full, ax_pos = _P(*(spec_raw + (None,) * max(0, nd - len(spec_raw)))), {a: i for i, a in enumerate(ax_t)}

    def _build():
        def _host_spill_stream_update_axes(dst, st, *offs):
            starts = tuple(offs[ax_pos[a]] if a in ax_pos else jnp.int32(0) for a in range(nd))
            return jax.lax.dynamic_update_slice(dst, st, starts)

        return jax.jit(
            shard_map(
                _host_spill_stream_update_axes,
                mesh=mesh, in_specs=(spec_full, spec_full, *(_P() for _ in ax_t)),
                out_specs=spec_full, check_vma=False,
            ),
            donate_argnums=(0,), out_shardings=sh,
        )

    return _cached(_STREAM_RESTORE_STRIP_CACHE, (_stream_mesh_key(mesh), spec_raw, nd, ax_t), _build)


def _get_stream_restore_strip_fn(mesh, sh, *, ndim: int, q_axis: int, row_axis: int): return _get_stream_restore_axes_fn(mesh, sh, ndim=ndim, axes=(int(q_axis), int(row_axis)))
def _get_stream_restore_2d_strip_fn(mesh, sh, *, ndim: int, q_axis: int, row_axis: int, col_axis: int): return _get_stream_restore_axes_fn(mesh, sh, ndim=ndim, axes=(int(q_axis), int(row_axis), int(col_axis)))


class _QSpillMeta(NamedTuple):
    disk: bool
    local_devices: list
    local_shape: tuple[int, ...]
    dtype: Any
    eff_cap: int
    shard_1q_bytes: int
    burst_1q_bytes: int


def _inspect_q_spill_meta(
    spill, q_sample: int = 0, *, validate_range: tuple[int, int] | None = None,
    sharding_for_devs=None, local_devices: list | None = None, require_3d_label: str | None = None,
) -> _QSpillMeta:
    """Inspect uniform host/disk per-q spill geometry, devices, dtype, and effective burst cap."""
    import numpy as np
    disk, sh, cap = _coll_attr("is_disk_spill", is_disk_spill)(spill), spill.sharding, _live_pinned_burst_cap()
    dev_sh = sharding_for_devs if sharding_for_devs is not None else sh
    if disk:
        if require_3d_label is not None and (int(spill.shape[0]) == 0 or spill.closed or len(spill.local_shape) != 3):
            raise RuntimeError(f"{require_3d_label}: QDiskSpill is empty, closed, or non-3D")
        devs = list(spill.local_devices) if local_devices is None else list(local_devices)
        if sharding_for_devs is not None:
            devs = _ordered_local_devices(dev_sh, devs)
        sb = int(spill.dev_slot_bytes)
        return _QSpillMeta(True, devs, tuple(int(s) for s in spill.local_shape), np.dtype(spill.dtype), min(cap, int(spill.max_stage_bytes)), sb, sb * max(1, len(devs)))
    if require_3d_label is not None and (int(spill.shape[0]) == 0 or not spill.slot_valid(0)):
        raise RuntimeError(f"{require_3d_label}: QHostSpill is empty or released")
    if validate_range is not None:
        for q in range(*validate_range):
            if not spill.slot_valid(q):
                raise RuntimeError(f"{require_3d_label}: q={q} was already released from QHostSpill" if require_3d_label else f"QHostSpill slot q={q} is unallocated or was already released")
    q_slot = spill.get_slot_host(q_sample, agree=False)
    devs = _ordered_local_devices(dev_sh, list(q_slot.keys())) if local_devices is None else list(local_devices)
    sample = q_slot[devs[0]]
    return _QSpillMeta(False, devs, tuple(int(s) for s in sample.shape), np.dtype(sample.dtype), cap, int(sample.nbytes), int(sample.nbytes))


def _build_h2d_strip_specs(plan, local_shape: tuple[int, ...], shape_t: tuple[int, ...], mesh, sh, q0_i: int, q1_i: int, shard_1q_bytes: int):
    """Build unified 1D or 2D strip-H2D descriptors from an :class:`NDStripPlan`."""
    ndim, ax1, ax2, s_len = len(shape_t), plan.split_ax1, plan.split_ax2, int(plan.strip_len)
    is_2d = ax2 is not None
    in_ax = ax2 if is_2d else ax1
    o_len, i_len = (int(local_shape[ax1]) if is_2d else 1), int(local_shape[in_ax])
    o_b = max(1, shard_1q_bytes // int(local_shape[ax1]))
    i_b = max(1, o_b // i_len) if is_2d else o_b
    af1, af_in = _spec_axis_factor(mesh, sh.spec, ax1), _spec_axis_factor(mesh, sh.spec, in_ax)
    return [
        (
            ((dst_q, o0, r0) if is_2d else (dst_q, r0)),
            tuple(1 if a == 0 else (af_in * min(s_len, i_len - r0) if a == in_ax else (af1 if (is_2d and a == ax1) else shape_t[a])) for a in range(ndim)),
            tuple(slice(r0, min(i_len, r0 + s_len)) if a == in_ax else (slice(o0, o0 + 1) if (is_2d and a == ax1) else slice(None)) for a in range(ndim)),
            src_q, (o0 * o_b if is_2d else 0) + r0 * i_b,
            tuple(min(s_len, i_len - r0) if a == in_ax else (1 if (is_2d and a == ax1) else local_shape[a]) for a in range(ndim)),
            src_q if (o0 + 1 >= o_len and r0 + min(s_len, i_len - r0) >= i_len) else None,
        )
        for dst_q, src_q in enumerate(range(q0_i, q1_i)) for o0 in range(o_len) for r0 in range(0, i_len, s_len)
    ]


def _stream_q_slice_to_device(spill, q0_i: int, q1_i: int, *, local_devices: list | None = None, consume: bool = False, agree: bool = False):
    """Unified strip-H2D engine streaming ``[q0_i:q1_i)`` onto device in bounded double-buffered strips."""
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P
    from file_io._disk_spill import plan_nd_strip_shape

    sh, mesh = spill.sharding, spill.sharding.mesh
    meta = _inspect_q_spill_meta(spill, q0_i, local_devices=local_devices)
    nq_out, n_loc = int(q1_i) - int(q0_i), max(1, len(meta.local_devices))
    shape_t = (nq_out, *tuple(int(s) for s in spill.shape[1:]))
    ndim = len(shape_t)
    strip_cap = max(int(meta.dtype.itemsize), _double_buf_strip_cap(meta.eff_cap) // n_loc) if meta.disk else _double_buf_strip_cap(meta.eff_cap)
    plan = plan_nd_strip_shape(meta.local_shape, int(meta.dtype.itemsize), meta.eff_cap,
                               n_devs=(n_loc if meta.disk else 1), strip_cap=strip_cap, contiguous_only=meta.disk)

    def _run_body():
        if plan.split_ax1 is None and nq_out == 1:
            slot = spill.get_slot_host(q0_i, agree=False)
            res = _put_local_device_shards(shape_t, sh, [(dev, slot[dev]) for dev in meta.local_devices])
            if consume:
                jax.block_until_ready(res)
                spill.release_slot(q0_i)
            return res

        out, rep, on_done = _get_stream_restore_zeros_fn(mesh, shape_t, jnp.dtype(meta.dtype), sh)(), NamedSharding(mesh, _P()), (spill.release_slot if consume else None)
        if plan.split_ax1 is not None:
            upd_fn = (_get_stream_restore_strip_fn(mesh, sh, ndim=ndim, q_axis=0, row_axis=plan.split_ax1) if plan.split_ax2 is None
                      else _get_stream_restore_2d_strip_fn(mesh, sh, ndim=ndim, q_axis=0, row_axis=plan.split_ax1, col_axis=plan.split_ax2))
            strip_specs = _build_h2d_strip_specs(plan, meta.local_shape, shape_t, mesh, sh, q0_i, q1_i, meta.shard_1q_bytes)
            with _DoubleBufferedH2DPipeline(out, pipeline=plan.pipeline, on_done=on_done) as pipe:
                if meta.disk:
                    tasks = [((offs, gshape, done_tok), src_q, boff, lshape) for offs, gshape, _sl, src_q, boff, lshape, done_tok in strip_specs]
                    with _open_disk_strip_reader(spill, tasks, stage="q_disk_spill.stream_h2d", agree=False) as strips:
                        for (offs, gshape, done_tok), buf_map in strips:
                            o_devs = tuple(_device_put_cached(np.int32(v), rep) for v in offs)
                            s_dev = _put_local_device_shards(gshape, sh, [(dev, buf_map[dev]) for dev in meta.local_devices])
                            pipe.submit(s_dev, lambda dst, _s=s_dev, _o=o_devs: upd_fn(dst, _s, *_o), done_token=done_tok)
                else:
                    slot_cache: dict[int, Any] = {}
                    for offs, gshape, sl_tup, src_q, _boff, _lshape, done_tok in strip_specs:
                        if src_q not in slot_cache:
                            slot_cache = {src_q: spill.get_slot_host(src_q, agree=False)}
                        slot, o_devs = slot_cache[src_q], tuple(_device_put_cached(np.int32(v), rep) for v in offs)
                        pipe.stage_and_submit(meta.local_devices, lambda dev, _s=slot, _sl=sl_tup: _s[dev][_sl], meta.dtype, gshape, sh,
                                              lambda dst, st, _o=o_devs: upd_fn(dst, st, *_o), done_token=done_tok)
                return pipe.out

        upd_fn, q1_shape = _get_stream_restore_q_fn(mesh, sh), (1, *shape_t[1:])
        with _DoubleBufferedH2DPipeline(out, pipeline=(not meta.disk) and plan.pipeline, on_done=on_done) as pipe:
            for dst_q, (src_q, (slot,)) in enumerate(iter_q_spill_slots(spill, q_indices=range(q0_i, q1_i), flush_in=False, agree=False)):
                q_dev, sl = _device_put_cached(np.int32(dst_q), rep), _put_local_device_shards(q1_shape, sh, [(dev, slot[dev]) for dev in meta.local_devices])
                del slot
                pipe.submit(sl, lambda dst, _s=sl, _q=q_dev: upd_fn(dst, _s, _q), done_token=src_q)
            return pipe.out

    return _run_agreed_disk_read(spill, "stream_h2d", "q_disk_spill.stream_h2d", _run_body) if (meta.disk and agree) else _run_body()


def _stream_q_disk_slice_to_device(spill, q0_i: int, q1_i: int, *, consume: bool = False): return _stream_q_slice_to_device(spill, q0_i, q1_i, consume=consume)


def _concat_q_slots(spill, q0: int, q1: int, local_devices: list, local_tail: tuple[int, ...], dt, *, consume: bool = False):
    import numpy as np
    cats = {dev: np.empty((q1 - q0, *local_tail), dtype=dt, order="C") for dev in local_devices}
    for idx_q, (src_q, (slot,)) in enumerate(iter_q_spill_slots(spill, q_indices=range(q0, q1), flush_in=False, agree=False)):
        for dev in local_devices:
            _parallel_copy_2d(cats[dev][idx_q:idx_q + 1], slot[dev])
        if consume:
            spill.release_slot(src_q)
    return [(dev, cats[dev]) for dev in local_devices]


def slice_host_spill(spill: "HostSpill | QHostSpill", q0: int, q1: int, *, agree: bool = False):
    """Restore only ``[q0:q1]`` along axis 0 onto ``spill.sharding`` (zero per-q collectives unless ``agree=True``)."""
    import jax, numpy as np
    _assert_leading_q_unsharded(spill.sharding)
    q0_i, q1_i = int(q0), int(q1)
    if q0_i < 0 or q1_i <= q0_i or q1_i > spill.shape[0]:
        raise IndexError(f"slice_host_spill [{q0_i}:{q1_i}) invalid for nq={spill.shape[0]}")
    out_shape, is_cpu_devs, cap = (q1_i - q0_i, *spill.shape[1:]), _coll_attr("_is_cpu_devices", _is_cpu_devices), _live_pinned_burst_cap()

    if is_q_spill(spill):
        sh, mesh = spill.sharding, getattr(spill.sharding, "mesh", None)
        meta = _inspect_q_spill_meta(spill, q0_i, validate_range=(q0_i, q1_i))
        if mesh is not None and not is_cpu_devs(meta.local_devices) and (q1_i - q0_i) * meta.burst_1q_bytes > meta.eff_cap and ((q1_i - q0_i) > 1 or len(out_shape) >= 2):
            return _stream_q_slice_to_device(spill, q0_i, q1_i, local_devices=meta.local_devices, consume=False, agree=agree)

        def _load_slice():
            pairs = ([(dev, spill.get_slot_host(q0_i, agree=False)[dev]) for dev in meta.local_devices] if q1_i - q0_i == 1
                     else _concat_q_slots(spill, q0_i, q1_i, meta.local_devices, meta.local_shape[1:], meta.dtype))
            return _put_local_device_shards(out_shape, sh, pairs)

        return _run_agreed_disk_read(spill, "slice", "q_disk_spill.slice", _load_slice) if (meta.disk and agree) else _load_slice()

    if isinstance(spill, HostSpill):
        if spill.shards and all(not isinstance(buf, jax.Array) for _, buf in spill.shards):
            sh, mesh, shard_by_dev = spill.sharding, getattr(spill.sharding, "mesh", None), dict(spill.shards)
            local_devices = _ordered_local_devices(sh, [d for d, _ in spill.shards])
            if mesh is not None and not is_cpu_devs(local_devices):
                sample_1q = np.asarray(shard_by_dev[local_devices[0]][q0_i:q0_i + 1])
                if (q1_i - q0_i) * int(sample_1q.nbytes) > cap and ((q1_i - q0_i) > 1 or len(out_shape) >= 2):
                    tmp = QHostSpill(out_shape, np.dtype(sample_1q.dtype), sh, [{d: np.asarray(shard_by_dev[d])[q:q + 1] for d in local_devices} for q in range(q0_i, q1_i)])
                    return _stream_q_slice_to_device(tmp, 0, q1_i - q0_i, local_devices=local_devices, consume=False)
        local_pairs, fresh_devs = [], []
        try:
            from lxkit import device_copy
            for dev, buf in spill.shards:
                piece = (device_copy(buf) if (q0_i == 0 and q1_i == int(buf.shape[0])) else buf[q0_i:q1_i]) if isinstance(buf, jax.Array) else buf[q0_i:q1_i]
                if isinstance(buf, jax.Array):
                    fresh_devs.append(piece)
                local_pairs.append((dev, piece))
            return _put_local_device_shards(out_shape, spill.sharding, local_pairs)
        except BaseException:
            _safe_delete(*fresh_devs)
            raise
    raise TypeError(f"Expected HostSpill or QHostSpill, got {type(spill).__name__}")


def _restore_q_host_spill_direct(spill: QHostSpill, *, consume: bool = False):
    import jax
    nq, q0_slot = int(spill.shape[0]), spill.get_slot_host(0, agree=False)
    local_devices = _ordered_local_devices(spill.sharding, list(q0_slot.keys()))
    s0 = q0_slot[local_devices[0]]
    pairs = ([(dev, q0_slot[dev]) for dev in local_devices] if nq == 1
             else _concat_q_slots(spill, 0, nq, local_devices, tuple(int(s) for s in s0.shape[1:]), s0.dtype, consume=consume))
    out = _put_local_device_shards(spill.shape, spill.sharding, pairs)
    if not _coll_attr("_is_cpu_devices", _is_cpu_devices)(local_devices):
        jax.block_until_ready(out)
    if consume and nq == 1:
        spill.release_slot(0)
    return out


def _restore_q_region_to_device(spill, *, streaming: bool, consume: bool):
    """Unified restore engine for ``restore_q_host_spill`` & ``restore_q_host_spill_streaming``."""
    import jax
    _assert_leading_q_unsharded(spill.sharding)
    if (nq := int(spill.shape[0])) == 0:
        raise ValueError("Cannot restore an empty QHostSpill (nq == 0)")
    mesh, meta = getattr(spill.sharding, "mesh", None), _inspect_q_spill_meta(spill, 0, validate_range=(0, nq))
    is_cpu = _coll_attr("_is_cpu_devices", _is_cpu_devices)(meta.local_devices)

    if (not streaming) and mesh is not None and not is_cpu and (nq > 1 or meta.burst_1q_bytes > meta.eff_cap):
        return _coll_attr("restore_q_host_spill_streaming", restore_q_host_spill_streaming)(spill, consume=consume)

    if meta.disk:
        def _disk_body():
            if streaming and mesh is not None and not is_cpu:
                return _stream_q_slice_to_device(spill, 0, nq, local_devices=meta.local_devices, consume=consume, agree=False)
            res = _coll_attr("slice_host_spill", slice_host_spill)(spill, 0, nq)
            if not is_cpu:
                jax.block_until_ready(res)
            return res

        return _run_disk_read_boundary(spill, "restore", "q_disk_spill.restore", _disk_body, consume=consume)

    if (not streaming) or mesh is None or is_cpu:
        return _restore_q_host_spill_direct(spill, consume=consume)
    if nq == 1 and meta.burst_1q_bytes <= meta.eff_cap:
        out = _coll_attr("slice_host_spill", slice_host_spill)(spill, 0, 1)
        jax.block_until_ready(out)
        if consume:
            _coll_attr("release_q_slice", release_q_slice)(spill, 0, 1)
        return out
    return _stream_q_slice_to_device(spill, 0, nq, local_devices=meta.local_devices, consume=consume)


def restore_q_host_spill(spill: QHostSpill, *, consume: bool = False): return _restore_q_region_to_device(spill, streaming=False, consume=consume)
def restore_q_host_spill_streaming(spill: QHostSpill, *, consume: bool = False): return _restore_q_region_to_device(spill, streaming=True, consume=consume)


def ensure_q_host_spill(obj, *, consume: bool = True) -> QHostSpill:
    if isinstance(obj, QHostSpill) or _coll_attr("is_disk_spill", is_disk_spill)(obj):
        return obj
    if isinstance(obj, HostSpill):
        import numpy as np
        _assert_leading_q_unsharded(obj.sharding)
        shape_t = tuple(int(s) for s in obj.shape)
        if len(shape_t) < 1:
            raise ValueError(f"QHostSpill requires rank >= 1, got shape {shape_t!r}")
        if not obj.shards or any(buf is None for _, buf in obj.shards):
            raise RuntimeError("HostSpill has no shards (already consumed or released)")
        nq, dt = shape_t[0], np.dtype(obj.shards[0][1].dtype)
        q_shards: list[dict[Any, Any] | None] = [{} for _ in range(nq)]
        for dev, buf in obj.shards:
            raw = np.asarray(buf)
            for q in range(nq):
                dst_q = np.empty(raw[q:q + 1].shape, dtype=dt, order="C")
                _parallel_copy_2d(dst_q, raw[q:q + 1])
                q_shards[q][dev] = dst_q
        if consume:
            obj.release()
        return QHostSpill(shape_t, dt, obj.sharding, q_shards)
    return _coll_attr("spill_to_q_host", spill_to_q_host)(obj, delete=bool(consume))


def restore_any_host_spill(obj, *, consume: bool = False):
    if is_q_spill(obj):
        local_devices = (list(obj.local_devices) if _coll_attr("is_disk_spill", is_disk_spill)(obj)
                         else (list(obj.get_slot_host(0, agree=False).keys()) if (int(obj.shape[0]) > 0 and obj.slot_valid(0)) else list(getattr(obj.sharding, "addressable_devices", ()))))
        fn_name = "restore_q_host_spill_streaming" if (local_devices and not _coll_attr("_is_cpu_devices", _is_cpu_devices)(local_devices)) else "restore_q_host_spill"
        return _coll_attr(fn_name, globals()[fn_name])(obj, consume=consume)
    return _coll_attr("restore_from_host", restore_from_host)(obj, consume=consume) if isinstance(obj, HostSpill) else obj


def release_host_spill(obj) -> None:
    if obj is None:
        return
    if _coll_attr("is_disk_spill", is_disk_spill)(obj):
        _close_disk_spill(obj, suppress_error=True, agree=False)
    elif isinstance(obj, QHostSpill):
        obj._release_host_promise()
        _coll_attr("release_q_slice", release_q_slice)(obj, 0, int(obj.shape[0]))
    elif isinstance(obj, QSpillBase):
        obj.delete()
    elif isinstance(obj, HostSpill):
        freed = sum(int(getattr(b, "nbytes", 0)) for b in (obj.shards.values() if isinstance(obj.shards, dict) else (b for _, b in obj.shards)))
        obj.release()
        if freed >= _HOST_HEAP_TRIM_MIN_BYTES:
            _maybe_trim_host_heap(freed)
    else:
        safe_delete(obj)


# ---------------------------------------------------------------------------
# 4D Subtile Streaming (H2D)
# ---------------------------------------------------------------------------

def stream_q_host_row_slab_4d(spill: QHostSpill, slab_start: int, slab_rows: int, sharding_4d, *, consume: bool = False):
    meta = _inspect_q_spill_meta(spill, 0, require_3d_label="MemoryPoleSource.read_row_slab")
    return stream_q_host_subtile_4d(spill, int(slab_start), int(slab_rows), 0, int(meta.local_shape[2]), sharding_4d, consume=bool(consume))


@functools.lru_cache(maxsize=32)
def _get_unmeshed_stream_zeros_fn(global_shape: tuple[int, ...], j_dtype, sharding_4d):
    import jax, jax.numpy as jnp

    def _host_spill_unmeshed_zeros():
        return jnp.zeros(global_shape, dtype=j_dtype)

    return jax.jit(_host_spill_unmeshed_zeros, out_shardings=sharding_4d)


@functools.lru_cache(maxsize=32)
def _get_unmeshed_stream_upd_4d_fn(sharding_4d):
    import jax, jax.numpy as jnp

    def _host_spill_unmeshed_update_4d(dst, st, qi, ri, ci):
        return jax.lax.dynamic_update_slice(dst, st, (jnp.int32(0), qi, ri, ci))

    return jax.jit(_host_spill_unmeshed_update_4d, donate_argnums=(0,), out_shardings=sharding_4d)


def stream_q_host_subtile_4d(spill: QHostSpill, rs: int, S_mu: int, cs: int, S_nu: int, sharding_4d, *, consume: bool = False):
    """Stream local 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from a 3D spill into 4D."""
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    _assert_leading_q_unsharded(spill.sharding)
    nq = int(spill.shape[0])
    meta = _inspect_q_spill_meta(spill, 0, validate_range=(0, nq), sharding_for_devs=sharding_4d, require_3d_label="stream_q_host_subtile_4d")
    rows_tot, cols_tot, dt = int(meta.local_shape[1]), int(meta.local_shape[2]), meta.dtype
    r0, sm, c0, sn = int(rs), int(S_mu), int(cs), int(S_nu)
    r1, c1 = r0 + sm, c0 + sn
    if r0 < 0 or sm < 0 or r1 > rows_tot:
        raise IndexError(f"stream_q_host_subtile_4d rows [{r0}:{r1}) out of bounds for local_rows={rows_tot}")
    if c0 < 0 or sn < 0 or c1 > cols_tot:
        raise IndexError(f"stream_q_host_subtile_4d cols [{c0}:{c1}) out of bounds for local_cols={cols_tot}")

    mesh = getattr(sharding_4d, "mesh", None)
    px, py = (_spec_axis_factor(mesh, sharding_4d.spec, 2), _spec_axis_factor(mesh, sharding_4d.spec, 3)) if mesh is not None else (1, 1)
    global_shape, itemsize, n_loc = (1, nq, px * sm, py * sn), int(dt.itemsize), max(1, len(meta.local_devices))
    use_cpu_fast = (mesh is None or _coll_attr("_is_cpu_devices", _is_cpu_devices)(meta.local_devices)) and (nq * sm * sn * itemsize * (n_loc if meta.disk else 1)) <= meta.eff_cap

    def _body():
        if sm == 0 or sn == 0:
            if mesh is not None:
                res = _get_stream_restore_zeros_fn(mesh, global_shape, jnp.dtype(dt), sharding_4d)()
                jax.block_until_ready(res)
            else:
                res = _coll_attr("restore_from_host", restore_from_host)(HostSpill(global_shape, sharding_4d, [(d, np.empty((1, nq, sm, sn), dtype=dt, order="C")) for d in meta.local_devices]))
            if (not meta.disk) and consume:
                _coll_attr("release_q_slice", release_q_slice)(spill, 0, nq)
            return res

        full_cols = bool(c0 == 0 and c1 == cols_tot)
        backing = spill._backing if isinstance(spill, QDiskSpillRowView) else spill
        has_row_cache = bool(meta.disk and hasattr(backing, "_row_slab_cache"))
        if meta.disk:
            full_row_b, dev_strip_cap = max(1, cols_tot * itemsize), max(itemsize, _double_buf_strip_cap(meta.eff_cap) // n_loc)
            read_rows, strip_dontneed = max(1, min(sm, dev_strip_cap // full_row_b)), full_cols
            disk_tasks = [((q, rr, min(read_rows, sm - rr)), q, (r0 + rr) * full_row_b, (1, min(read_rows, sm - rr), cols_tot)) for q in range(nq) for rr in range(0, sm, read_rows)]

            # Bounded 1-row-slab cache across inner column slabs [c0:c1) (matching DiskPoleStore)
            # eliminates n_col_slabs x disk read amplification when the row slab fits <= eff_cap.
            slab_bytes = n_loc * nq * sm * cols_tot * itemsize
            slab_cache_cap = min(meta.eff_cap, int(getattr(spill, "max_stage_bytes", meta.eff_cap)))
            if has_row_cache and (not full_cols) and 0 < slab_bytes <= slab_cache_cap:
                cache_key = (tuple(spill._rows) if isinstance(spill, QDiskSpillRowView) else None, r0, sm)
                cached = backing._row_slab_cache
                if cached is not None and cached[0] == cache_key:
                    dev_slabs = cached[1]
                else:
                    if callable(clr := getattr(backing, "clear_row_slab_cache", None)):
                        clr()
                    dev_slabs = {dev: np.empty((1, nq, sm, cols_tot), dtype=dt, order="C") for dev in meta.local_devices}
                    with _open_disk_strip_reader(spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=True, agree=False) as strips:
                        for (q, rr, h), buf_map in strips:
                            for dev in meta.local_devices:
                                _parallel_copy_2d(dev_slabs[dev][0, q, rr : rr + h, :], buf_map[dev][0])
                    if (not consume) and c1 < cols_tot:
                        backing._row_slab_cache = (cache_key, dev_slabs, slab_bytes)
                        backing._row_slab_cache_bytes = slab_bytes
                try:
                    if use_cpu_fast:
                        pairs = [(dev, np.ascontiguousarray(dev_slabs[dev][:, :, :, c0:c1])) for dev in meta.local_devices]
                        res = _coll_attr("restore_from_host", restore_from_host)(HostSpill(global_shape, sharding_4d, pairs))
                    else:
                        j_dtype = jnp.dtype(dt)
                        if mesh is not None:
                            out0_c = _get_stream_restore_zeros_fn(mesh, global_shape, j_dtype, sharding_4d)()
                            upd_4d_c = _get_stream_restore_2d_strip_fn(mesh, sharding_4d, ndim=4, q_axis=1, row_axis=2, col_axis=3)
                            rep_c = NamedSharding(mesh, _P())
                            _put_idx_c = lambda v: _device_put_cached(np.int32(v), rep_c)
                        else:
                            out0_c = _get_unmeshed_stream_zeros_fn(global_shape, j_dtype, sharding_4d)()
                            upd_4d_c = _get_unmeshed_stream_upd_4d_fn(sharding_4d)
                            _idx_dev_c = meta.local_devices[0]
                            _put_idx_c = lambda v: jax.device_put(np.int32(v), _idx_dev_c)
                        s_rows_c, s_cols_c = _plan_2d_subtile_strips(sm, sn, itemsize, _double_buf_strip_cap(meta.eff_cap))
                        with _DoubleBufferedH2DPipeline(out0_c, pipeline=True) as pipe_c:
                            for q in range(nq):
                                q_dev = _put_idx_c(q)
                                for rr in range(0, sm, s_rows_c):
                                    h = min(s_rows_c, sm - rr)
                                    r_dev = _put_idx_c(rr)
                                    for cr in range(0, sn, s_cols_c):
                                        w = min(s_cols_c, sn - cr)
                                        c_dev = _put_idx_c(cr)
                                        pipe_c.stage_and_submit(
                                            meta.local_devices,
                                            lambda d, _sl=dev_slabs, _q=q, _rr=rr, _h=h, _a=c0 + cr, _b=c0 + cr + w: _sl[d][:, _q, _rr : _rr + _h, _a:_b],
                                            dt, (1, 1, px * h, py * w), sharding_4d,
                                            lambda dst, st, _q=q_dev, _r=r_dev, _c=c_dev: upd_4d_c(dst, st, _q, _r, _c),
                                            add_leading_axis=True,
                                        )
                            res = pipe_c.out
                finally:
                    if c1 >= cols_tot or consume:
                        if callable(clr := getattr(backing, "clear_row_slab_cache", None)):
                            clr()
                return res
            if has_row_cache and backing._row_slab_cache is not None:
                if callable(clr := getattr(backing, "clear_row_slab_cache", None)):
                    clr()

        if use_cpu_fast:
            cats = {dev: np.empty((1, nq, sm, sn), dtype=dt, order="C") for dev in meta.local_devices}
            if meta.disk:
                with _open_disk_strip_reader(spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=strip_dontneed, agree=False) as strips:
                    for (q, rr, h), buf_map in strips:
                        for dev in meta.local_devices:
                            _parallel_copy_2d(cats[dev][0, q, rr : rr + h, :], buf_map[dev][0, :, c0:c1])
                        if consume and (rr + h) >= sm:
                            spill.release_slot(q)
            else:
                if nq > 1 and consume and len(meta.local_devices) == 1:
                    _advise_hugepage(cats[meta.local_devices[0]])
                for q in range(nq):
                    slot = spill.get_slot_host(q, agree=False)
                    for dev in meta.local_devices:
                        _parallel_copy_2d(cats[dev][0, q], slot[dev][0, r0:r1, c0:c1])
                    if consume:
                        spill.release_slot(q)
            return _coll_attr("restore_from_host", restore_from_host)(HostSpill(global_shape, sharding_4d, [(dev, cats[dev]) for dev in meta.local_devices]))

        j_dtype = jnp.dtype(dt)
        if mesh is not None:
            out0, upd_4d_fn, rep = _get_stream_restore_zeros_fn(mesh, global_shape, j_dtype, sharding_4d)(), _get_stream_restore_2d_strip_fn(mesh, sharding_4d, ndim=4, q_axis=1, row_axis=2, col_axis=3), NamedSharding(mesh, _P())
            _put_idx = lambda v: _device_put_cached(np.int32(v), rep)
        else:
            out0, upd_4d_fn, _idx_dev = _get_unmeshed_stream_zeros_fn(global_shape, j_dtype, sharding_4d)(), _get_unmeshed_stream_upd_4d_fn(sharding_4d), meta.local_devices[0]
            _put_idx = lambda v: jax.device_put(np.int32(v), _idx_dev)

        def _submit_row_strip(pipe, q: int, rr: int, h: int, buf_map, r_sl, strip_cols: int) -> None:
            q_dev, r_dev, is_last_r = _put_idx(q), _put_idx(rr), (rr + h >= sm)
            for cr in range(0, sn, strip_cols):
                w = min(strip_cols, sn - cr)
                c_dev = _put_idx(cr)
                pipe.stage_and_submit(
                    meta.local_devices, lambda d, _bm=buf_map, _rs=r_sl, _a=c0 + cr, _b=c0 + cr + w: _bm[d][:, _rs, _a:_b],
                    dt, (1, 1, px * h, py * w), sharding_4d, lambda dst, st, _q=q_dev, _r=r_dev, _c=c_dev: upd_4d_fn(dst, st, _q, _r, _c),
                    add_leading_axis=True, done_token=(q if (is_last_r and cr + w >= sn) else None),
                )

        with _DoubleBufferedH2DPipeline(out0, pipeline=True, on_done=(spill.release_slot if consume else None)) as pipe:
            if meta.disk:
                col_chunk = max(1, min(sn, dev_strip_cap // max(1, itemsize)))
                with _open_disk_strip_reader(spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=strip_dontneed, agree=False) as strips:
                    for (q, rr, h), buf_map in strips:
                        _submit_row_strip(pipe, q, rr, h, buf_map, slice(None), sn if (h * sn * itemsize <= dev_strip_cap) else col_chunk)
            else:
                s_rows, s_cols = _plan_2d_subtile_strips(sm, sn, itemsize, _double_buf_strip_cap(meta.eff_cap))
                for q in range(nq):
                    slot = spill.get_slot_host(q, agree=False)
                    for rr in range(0, sm, s_rows):
                        h = min(s_rows, sm - rr)
                        _submit_row_strip(pipe, q, rr, h, slot, slice(r0 + rr, r0 + rr + h), s_cols)
            return pipe.out

    return _run_disk_read_boundary(spill, "subtile_4d", "q_disk_spill.subtile_4d", _body, consume=bool(consume)) if meta.disk else _body()


_EXPORTED_NAMES = (
    "HostSpill", "QSpillBase", "QHostSpill", "_HostSpillQView", "QDiskSpillRowView", "AsyncQHostWriter",
    "_DoubleBufferedH2DPipeline", "_H2D_CHUNK_BYTES", "PINNED_BURST_FLUSH_BYTES", "_HUGEPAGE_MIN_BYTES",
    "_REUSABLE_STAGE_BUF", "_REUSABLE_STAGE_CHECKED_OUT", "_HOST_PROMISED", "_HOST_PROMISE_LOCK",
    "adjust_host_promised", "promised_host_bytes", "effective_host_bytes_per_process",
    "_is_cpu_array", "_is_cpu_devices", "_pinned_burst_cap",
    "_double_buf_strip_cap", "prefetch_small_shards_to_host_async", "_advise_hugepage", "_shutdown_host_copy_pool",
    "clear_collectives_staging_cache", "_checkout_reusable_stage_buf", "_host_copy_workers", "_get_host_copy_pool",
    "_host_pool_map", "_contiguous_col_runs", "_parallel_copy_2d", "_parallel_add_2d", "_parallel_lincomb_2d", "_parallel_multi_lincomb_2d", "_choose_strip_axis",
    "_strip_schedule", "_plan_d2h_strips", "_plan_2d_subtile_strips", "_slice_d2h_strip", "_dynamic_slice_dim",
    "_dynamic_slice_1q", "_dynamic_slice_subtile_3d", "_dynamic_slice_nd_strip", "_get_single_dev_update_dim_fn",
    "_alloc_single_dev_zeros", "_spill_shard_strip_chunked", "_restore_shard_strip_chunked", "_spec_axis_factor",
    "_assert_leading_q_unsharded", "_ordered_local_devices", "safe_delete", "safe_delete_owned",
    "spill_to_host", "restore_from_host", "spill_tree_to_host", "restore_tree_from_host",
    "disk_q_spill_policy", "tier_pin_policy", "should_use_disk_q_spill", "is_disk_spill", "is_q_spill",
    "is_host_spill", "allocate_q_disk_spill", "spill_to_q_disk", "as_q_spill_view", "view_q_spill_rows",
    "_verified_local_nvme_dir", "_prefer_verified_local_nvme", "resolve_scratch_dir", "can_stream_host_disjoint",
    "iter_q_spill_slots", "_store_writable_q_shard", "combine_q_host_slots_to_device", "_validate_q_host_write", "allocate_q_host_spill",
    "spill_to_q_host", "_stream_disk_nd_slot", "write_q_host_slice", "write_q_host_subtile", "_glibc_malloc_hooks",
    "_maybe_trim_host_heap", "release_q_slice", "q_host_spill_nbytes", "release_host_spill",
    "release_spill_tree", "spill_tree_host_bytes",
    "_open_disk_strip_reader", "_stream_mesh_key", "_get_stream_restore_zeros_fn", "_get_stream_restore_q_fn",
    "_get_stream_restore_axes_fn", "_get_stream_restore_strip_fn", "_get_stream_restore_2d_strip_fn",
    "_get_unmeshed_stream_zeros_fn", "_get_unmeshed_stream_upd_4d_fn", "_stream_q_slice_to_device",
    "_stream_q_disk_slice_to_device", "slice_host_spill", "_restore_q_host_spill_direct",
    "_restore_q_region_to_device", "restore_q_host_spill", "restore_q_host_spill_streaming", "ensure_q_host_spill",
    "restore_any_host_spill", "stream_q_host_row_slab_4d", "stream_q_host_subtile_4d",
)
for _nm in _EXPORTED_NAMES:
    _ORIG_EXPORTS[_nm] = globals()[_nm]
