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
import concurrent.futures
import contextlib
import functools
import itertools
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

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


def _put_local_device_shards(shape: tuple[int, ...], sharding, local_shards):
    fn = _coll_attr("put_local_device_shards", None)
    if fn is None:
        from common.collectives import put_local_device_shards as fn
    return fn(shape, sharding, local_shards)


def _process_count() -> int:
    fn = _coll_attr("process_count", None)
    if fn is None:
        from common.collectives import process_count as fn
    return int(fn())


def _device_put_cached(arr, sharding):
    fn = _coll_attr("device_put_process_local_cached", None)
    if fn is None:
        from common.collectives import device_put_process_local_cached as fn
    return fn(arr, sharding)


def _safe_delete(*objs) -> None:
    """Delete any live device arrays in ``objs`` (idempotent, ignores None/deleted)."""
    for obj in objs:
        if obj is not None and hasattr(obj, "delete") and not obj.is_deleted():
            obj.delete()


def _delete_subs(subs) -> None:
    for _, sub in subs:
        _safe_delete(sub)


def _agree_disk_spill_io(
    spill,
    stage: str,
    *,
    context_error: BaseException | None = None,
    extra_error: BaseException | None = None,
    full_stage: str | None = None,
) -> None:
    """Execute one unconditional collective I/O agreement on a ``QDiskSpill`` or row view."""
    if hasattr(spill, "agree_io"):
        spill.agree_io(
            stage,
            context_error=context_error,
            extra_error=extra_error,
            full_stage=full_stage or stage,
        )
        return
    err = (
        extra_error
        or getattr(spill, "worker_err", None)
        or getattr(spill, "_worker_err", None)
        or context_error
    )
    agree_fn = _coll_attr("agree_io_error", None)
    if agree_fn is None:
        from common.collectives import agree_io_error as agree_fn
    try:
        agree_fn(err, path=getattr(spill, "_agree_path", ""), stage=full_stage or stage)
    except RuntimeError:
        if context_error is None:
            raise


def _close_disk_spill(
    spill,
    *,
    context_error: BaseException | None = None,
    suppress_error: bool = False,
    agree: bool = True,
) -> None:
    try:
        spill.close(context_error=context_error, suppress_error=suppress_error, agree=agree)
    except TypeError:
        spill.close(suppress_error=suppress_error, agree=agree)


def _drop_disk_prefetch(spill) -> None:
    drop_fn = getattr(spill, "_drop_prefetch", None)
    if callable(drop_fn):
        try:
            drop_fn()
        except BaseException as exc:  # noqa: BLE001
            rec = getattr(spill, "record_io_error", None)
            if callable(rec):
                rec(exc)


def _run_agreed_disk_read(spill, stage: str, full_stage: str, body_fn: Callable[[], Any]):
    """Run one ``QDiskSpill`` read under a single ``try/except/finally`` collective boundary."""
    out = None
    read_err: BaseException | None = None
    try:
        out = body_fn()
    except BaseException as exc:  # noqa: BLE001
        read_err = exc
        _safe_delete(out)
        raise
    finally:
        if read_err is not None:
            _drop_disk_prefetch(spill)
        try:
            _agree_disk_spill_io(spill, stage, context_error=read_err, full_stage=full_stage)
        except BaseException:
            _drop_disk_prefetch(spill)
            _safe_delete(out)
            raise
    return out


# ---------------------------------------------------------------------------
# HostSpill, pinned-burst caps, hugepages, reusable staging & copy pool
# ---------------------------------------------------------------------------

class HostSpill(NamedTuple):
    """A ``jax.Array``'s LOCAL shards moved to host RAM by :func:`spill_to_host`."""

    shape: tuple[int, ...]
    sharding: Any
    shards: list

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(math.prod(int(s) for s in self.shape))

    def is_deleted(self) -> bool:
        return (not bool(self.shards)) or all(buf is None for _, buf in self.shards)

    def delete(self) -> None:
        _coll_attr("release_host_spill", release_host_spill)(self)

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

_DYNAMIC_SLICE_1Q_FN: Any = None
_DYNAMIC_SLICE_SUBTILE_CACHE: dict[tuple[int, int], Any] = {}
_DYNAMIC_SLICE_DIM_CACHE: dict[tuple[int, int], Any] = {}
_DYNAMIC_SLICE_ND_CACHE: dict[tuple, Any] = {}
_DYNAMIC_UPDATE_DIM_CACHE: dict[int, Any] = {}
_SINGLE_DEV_ZEROS_CACHE: dict[tuple, Any] = {}


def _pinned_burst_cap() -> int:
    h2d = int(_coll_attr("_H2D_CHUNK_BYTES", _H2D_CHUNK_BYTES))
    pbf = int(_coll_attr("PINNED_BURST_FLUSH_BYTES", PINNED_BURST_FLUSH_BYTES))
    return max(1, min(h2d, pbf))


def _live_pinned_burst_cap() -> int:
    return int(_coll_attr("_pinned_burst_cap", _pinned_burst_cap)())


def _double_buf_strip_cap(cap: int | None = None) -> int:
    eff = _live_pinned_burst_cap() if cap is None else max(1, int(cap))
    return max(1, min(eff // 2, PJRT_DOUBLE_BUF_BYTES))


def prefetch_small_shards_to_host_async(arr) -> bool:
    """Kick off non-blocking PJRT D2H on ``arr`` only when local shards fit ``<= 512 MiB``."""
    shards = getattr(arr, "addressable_shards", None)
    if not shards:
        return False
    total = 0
    for sh in shards:
        data = getattr(sh, "data", None)
        if data is None:
            return False
        total += int(getattr(data, "nbytes", 0))
    if total <= 0 or total > _live_pinned_burst_cap():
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
    if sys.platform != "linux":
        return False
    if os.environ.get("LORRAX_HOST_HUGEPAGE", "").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        if not arr.flags.c_contiguous:
            return False
        nbytes = int(arr.nbytes)
        if nbytes < int(_coll_attr("_HUGEPAGE_MIN_BYTES", _HUGEPAGE_MIN_BYTES)):
            return False
        coll = sys.modules.get("common.collectives")
        c_dict = coll.__dict__ if coll is not None else {}
        c_init = c_dict.get("_LIBC_MADVISE_INIT", _MISSING)
        c_fn = c_dict.get("_LIBC_MADVISE", _MISSING)
        if not _LIBC_MADVISE_INIT:
            with _LIBC_MADVISE_LOCK:
                if not _LIBC_MADVISE_INIT:
                    import ctypes
                    try:
                        mfn = ctypes.CDLL(None).madvise
                        mfn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                        mfn.restype = ctypes.c_int
                        _LIBC_MADVISE = mfn
                    except (OSError, AttributeError):
                        _LIBC_MADVISE = None
                    _LIBC_MADVISE_INIT = True
        fn = _LIBC_MADVISE
        if (c_fn is not _MISSING and c_fn is not None) or (c_init is True and c_fn is not _MISSING):
            fn = c_fn
        if fn is None:
            return False
        import ctypes
        try:
            page = int(os.sysconf("SC_PAGE_SIZE")) or 4096
        except (AttributeError, OSError, ValueError):
            page = 4096
        addr = int(arr.ctypes.data)
        start, end = (addr + page - 1) & ~(page - 1), (addr + nbytes) & ~(page - 1)
        if end <= start:
            return False
        return int(fn(ctypes.c_void_p(start), ctypes.c_size_t(end - start), ctypes.c_int(_MADV_HUGEPAGE))) == 0
    except (OSError, AttributeError, ValueError, TypeError):
        return False


def _shutdown_host_copy_pool() -> None:
    global _HOST_COPY_POOL, _HOST_COPY_POOL_WORKERS
    with _HOST_COPY_POOL_LOCK:
        pool = _HOST_COPY_POOL
        _HOST_COPY_POOL = None
        _HOST_COPY_POOL_WORKERS = 0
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
    if _REUSABLE_STAGE_HOOK_REGISTERED:
        return
    rt = sys.modules.get("runtime")
    if rt is not None and hasattr(rt, "register_stage_cache_hook"):
        try:
            rt.register_stage_cache_hook(
                "common.collectives.clear_collectives_staging_cache",
                clear_collectives_staging_cache,
            )
            _REUSABLE_STAGE_HOOK_REGISTERED = True
        except Exception:  # noqa: BLE001
            pass


@contextlib.contextmanager
def _checkout_reusable_stage_buf(shape: tuple[int, ...], dtype, *, slot: int = 0):
    """Lease a writable C-contiguous host ``np.ndarray`` from the reusable staging cache."""
    import numpy as np

    _ensure_staging_cache_hook_registered()
    dt = np.dtype(dtype)
    shape_t = tuple(int(s) for s in shape)
    nbytes = int(math.prod(shape_t)) * int(dt.itemsize)
    if nbytes <= 0 or nbytes > _REUSABLE_STAGE_MAX_BYTES:
        arr = np.empty(shape_t, dtype=dt, order="C")
        if nbytes > _REUSABLE_STAGE_MAX_BYTES:
            _advise_hugepage(arr)
        yield arr
        return

    slot_i = int(slot)
    raw = None
    leased = False
    need_alloc_c128 = 0
    with _REUSABLE_STAGE_LOCK:
        epoch = _REUSABLE_STAGE_EPOCH
        if slot_i not in _REUSABLE_STAGE_CHECKED_OUT:
            cand = _REUSABLE_STAGE_BUF.pop(slot_i, None)
            if cand is not None and int(cand.nbytes) >= nbytes:
                raw = cand
                _REUSABLE_STAGE_CHECKED_OUT[slot_i] = int(raw.nbytes)
                leased = True
            else:
                n_c128 = (nbytes + 15) // 16
                alloc_bytes = int(n_c128) * 16
                idle_b = sum(int(b.nbytes) for b in _REUSABLE_STAGE_BUF.values())
                out_b = sum(_REUSABLE_STAGE_CHECKED_OUT.values())
                if idle_b + out_b + alloc_bytes > _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_BUF.clear()
                if out_b + alloc_bytes <= _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_CHECKED_OUT[slot_i] = alloc_bytes
                    leased = True
                    need_alloc_c128 = n_c128

    if not leased:
        arr = np.empty(shape_t, dtype=dt, order="C")
        _advise_hugepage(arr)
        yield arr
        return

    try:
        if raw is None:
            aligned = np.empty((need_alloc_c128,), dtype=np.complex128)
            _advise_hugepage(aligned)
            raw = aligned.view(np.uint8)
        yield raw[:nbytes].view(dt).reshape(shape_t)
    finally:
        with _REUSABLE_STAGE_LOCK:
            _REUSABLE_STAGE_CHECKED_OUT.pop(slot_i, None)
            if raw is not None and _REUSABLE_STAGE_EPOCH == epoch:
                cached_b = sum(int(b.nbytes) for b in _REUSABLE_STAGE_BUF.values())
                out_b = sum(_REUSABLE_STAGE_CHECKED_OUT.values())
                if cached_b + out_b + int(raw.nbytes) <= _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_BUF[slot_i] = raw


def _host_copy_workers(max_workers: int | None = None) -> int:
    if max_workers is not None:
        return max(1, int(max_workers))
    n_cpu = os.cpu_count() or 1
    try:
        aff = len(os.sched_getaffinity(0))
        if aff > 0:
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
    if not seq:
        return []
    nw = _host_copy_workers() if workers is None else int(workers)
    if nw <= 1 or len(seq) <= 1:
        return [fn(item) for item in seq]
    pool = _get_host_copy_pool(min(nw, len(seq)))
    futs = []
    try:
        for item in seq:
            futs.append(pool.submit(fn, item))
        return [f.result() for f in futs]
    finally:
        for f in futs:
            f.cancel()
        if futs:
            concurrent.futures.wait(futs)


def _submit_pool_chunks(fn, tasks: Sequence[tuple], workers: int) -> None:
    pool = _get_host_copy_pool(min(workers, len(tasks)))
    futs = [pool.submit(fn, *t) for t in tasks]
    try:
        for f in futs:
            f.result()
    except BaseException:
        concurrent.futures.wait(futs)
        raise


def _contiguous_col_runs(src_cols, dst_cols) -> list[tuple[int, int, int, int]]:
    """Decompose ``(src_cols, dst_cols)`` index pairs into maximal contiguous ``+1`` runs."""
    import numpy as np

    sc = np.asarray(src_cols, dtype=np.int64)
    dc = np.asarray(dst_cols, dtype=np.int64)
    n = int(sc.size)
    if n == 0:
        return []
    if n == 1:
        s0, d0 = int(sc[0]), int(dc[0])
        return [(s0, s0 + 1, d0, d0 + 1)]
    breaks = np.flatnonzero((np.diff(sc) != 1) | (np.diff(dc) != 1)) + 1
    edges = np.concatenate(([0], breaks, [n]))
    return [
        (int(sc[int(edges[i])]), int(sc[int(edges[i])]) + int(edges[i + 1] - edges[i]),
         int(dc[int(edges[i])]), int(dc[int(edges[i])]) + int(edges[i + 1] - edges[i]))
        for i in range(edges.size - 1)
    ]


def _parallel_copy_2d(
    dst,
    src,
    *,
    conj: bool = False,
    src_cols=None,
    dst_cols=None,
    min_bytes: int = 16 * 1024 * 1024,
    max_workers: int | None = None,
) -> None:
    """Multi-threaded GIL-free NumPy copy / conjugate / 2D column scatter for large host arrays."""
    import numpy as np

    if dst.size == 0 or src.size == 0:
        return
    workers = _host_copy_workers(max_workers)

    if src_cols is not None or dst_cols is not None:
        if dst.ndim != 2 or src.ndim != 2:
            raise ValueError(f"_parallel_copy_2d column scatter requires 2D arrays; got {dst.shape} and {src.shape}")
        nrows, n_sc, n_dc = int(dst.shape[0]), int(src.shape[1]), int(dst.shape[1])
        sc = np.arange(n_sc, dtype=np.int64) if src_cols is None else np.asarray(src_cols, dtype=np.int64).reshape(-1)
        dc = np.arange(n_dc, dtype=np.int64) if dst_cols is None else np.asarray(dst_cols, dtype=np.int64).reshape(-1)
        if sc.size == 0 or dc.size == 0:
            return
        if sc.size != dc.size:
            raise ValueError(f"_parallel_copy_2d column count mismatch: {sc.size} != {dc.size}")
        for name, idx_arr, lim in (("src_cols", sc, n_sc), ("dst_cols", dc, n_dc)):
            if (idx_arr < 0).any():
                if int(idx_arr.min()) < -lim:
                    raise IndexError(f"_parallel_copy_2d {name} {int(idx_arr.min())} out of bounds for {lim}")
                idx_arr = np.where(idx_arr < 0, idx_arr + lim, idx_arr)
                if name == "src_cols":
                    sc = idx_arr
                else:
                    dc = idx_arr
            if int(idx_arr.max()) >= lim:
                raise IndexError(f"_parallel_copy_2d {name} {int(idx_arr.max())} out of bounds for {lim}")
        nbytes = nrows * int(sc.size) * int(dst.dtype.itemsize)
        runs = _contiguous_col_runs(sc, dc)
        use_runs = len(runs) <= max(64, int(sc.size) // 4)
        src_contig = ((int(sc[-1]) - int(sc[0])) == (int(sc.size) - 1) and bool(np.all(np.diff(sc) == 1))) if sc.size > 1 else True
        s_contig_sl = slice(int(sc[0]), int(sc[0]) + int(sc.size)) if src_contig else None

        def _scatter_rows(r0: int, r1: int) -> None:
            if use_runs:
                for s0, s1, d0, d1 in runs:
                    if conj:
                        np.conjugate(src[r0:r1, s0:s1], out=dst[r0:r1, d0:d1])
                    else:
                        np.copyto(dst[r0:r1, d0:d1], src[r0:r1, s0:s1])
            else:
                step_r = max(1, min(64, r1 - r0))
                for rb0 in range(r0, r1, step_r):
                    rb1 = min(r1, rb0 + step_r)
                    blk = src[rb0:rb1, s_contig_sl] if s_contig_sl is not None else src[rb0:rb1, sc]
                    dst[rb0:rb1, dc] = np.conjugate(blk) if conj else blk

        if workers <= 1 or nbytes < int(min_bytes) or nrows < 2:
            _scatter_rows(0, nrows)
            return
        n_tasks = min(workers, nrows)
        edges = np.linspace(0, nrows, n_tasks + 1, dtype=np.int64)
        _submit_pool_chunks(
            _scatter_rows,
            [(int(edges[i]), int(edges[i + 1])) for i in range(n_tasks) if int(edges[i + 1]) > int(edges[i])],
            n_tasks,
        )
        return

    nbytes = max(int(dst.nbytes), int(src.nbytes))
    if workers <= 1 or nbytes < int(min_bytes) or tuple(dst.shape) != tuple(src.shape):
        np.conjugate(src, out=dst) if conj else np.copyto(dst, src)
        return

    n0 = int(dst.shape[0])
    tasks: list[tuple[Any, Any]] = []
    if n0 >= workers:
        edges = np.linspace(0, n0, workers + 1, dtype=np.int64)
        tasks = [(dst[int(edges[i]):int(edges[i + 1])], src[int(edges[i]):int(edges[i + 1])])
                 for i in range(workers) if int(edges[i + 1]) > int(edges[i])]
    elif dst.ndim >= 2 and int(dst.shape[1]) >= 2:
        n1 = int(dst.shape[1])
        per_i = max(1, min(n1, (workers + n0 - 1) // max(1, n0)))
        edges1 = np.linspace(0, n1, per_i + 1, dtype=np.int64)
        tasks = [(dst[i0, int(edges1[j]):int(edges1[j + 1])], src[i0, int(edges1[j]):int(edges1[j + 1])])
                 for i0 in range(n0) for j in range(per_i) if int(edges1[j + 1]) > int(edges1[j])]
    elif n0 >= 2:
        tasks = [(dst[i0:i0 + 1], src[i0:i0 + 1]) for i0 in range(n0)]
    else:
        np.conjugate(src, out=dst) if conj else np.copyto(dst, src)
        return

    _submit_pool_chunks(
        lambda d_v, s_v: (np.conjugate(s_v, out=d_v) if conj else np.copyto(d_v, s_v)),
        tasks,
        workers,
    )


def _parallel_add_2d(dst, src, *, min_bytes: int = 32 * 1024 * 1024, max_workers: int | None = None) -> None:
    """Multi-threaded GIL-free in-place ``dst += src`` for large host arrays."""
    import numpy as np

    if dst.size == 0 or src.size == 0:
        return
    if dst.shape != src.shape:
        raise ValueError(f"_parallel_add_2d shape mismatch: {dst.shape} != {src.shape}")
    workers = _host_copy_workers(max_workers)
    nrows = int(dst.shape[0]) if dst.ndim >= 1 else 0
    if workers <= 1 or int(dst.nbytes) < int(min_bytes) or nrows < 4:
        dst += src
        return
    n_tasks = min(workers, nrows)
    edges = np.linspace(0, nrows, n_tasks + 1, dtype=np.int64)
    tasks = [(dst[int(edges[i]):int(edges[i + 1])], src[int(edges[i]):int(edges[i + 1])])
             for i in range(n_tasks) if int(edges[i + 1]) > int(edges[i])]
    if len(tasks) <= 1:
        dst += src
        return
    _submit_pool_chunks(lambda d_v, s_v: np.add(d_v, s_v, out=d_v), tasks, workers)


# ---------------------------------------------------------------------------
# Unified Strip-D2H / Strip-H2D Planning & Single-Device Slice Kernels
# ---------------------------------------------------------------------------

def _choose_strip_axis(
    local_shape: tuple[int, ...],
    itemsize: int,
    strip_cap: int,
    *,
    min_axis: int = 0,
) -> tuple[int, int] | None:
    """Select ``(split_axis, strip_len)`` keeping each strip ``<= strip_cap`` bytes."""
    ndim = len(local_shape)
    if ndim == 0 or min_axis >= ndim:
        return None
    total_bytes = int(math.prod(int(s) for s in local_shape)) * max(1, int(itemsize))
    if total_bytes <= 0:
        return None
    cap = max(1, int(strip_cap))
    # Prefer outermost non-trailing axis, then trailing axis, then widest axis at width 1.
    axes = list(range(min_axis, max(min_axis + 1, ndim - 1)))
    if ndim - 1 not in axes:
        axes.append(ndim - 1)
    for ax in axes:
        ax_len = int(local_shape[ax])
        if ax_len <= 1:
            continue
        slice_bytes = max(1, total_bytes // ax_len)
        if slice_bytes <= cap:
            strip_len = max(1, min(ax_len, cap // slice_bytes))
            if strip_len < ax_len:
                return ax, strip_len
    best_ax = max(range(min_axis, ndim), key=lambda a: int(local_shape[a]))
    return (best_ax, 1) if int(local_shape[best_ax]) > 1 else None


def _strip_schedule(axis_len: int, strip_len: int) -> list[tuple[int, int, int]]:
    """Return ``[(src_start, keep_from, dst_start), ...]`` of fixed width ``strip_len``."""
    n = int(axis_len)
    w = max(1, min(int(strip_len), n))
    sched: list[tuple[int, int, int]] = []
    pos = 0
    while pos < n:
        rem = n - pos
        if rem >= w:
            sched.append((pos, 0, pos))
            pos += w
        else:
            sched.append((n - w, w - rem, pos))
            break
    return sched


def _plan_d2h_strips(
    local_shape: tuple[int, ...], itemsize: int, strip_cap: int, *, min_axis: int = 0,
) -> tuple[int, int, list[tuple[int, int, int]]] | None:
    choice = _choose_strip_axis(local_shape, itemsize, strip_cap, min_axis=min_axis)
    if choice is None:
        return None
    ax, w = choice
    return ax, w, _strip_schedule(int(local_shape[ax]), w)


def _plan_2d_subtile_strips(nr: int, nc: int, itemsize: int, strip_cap: int) -> tuple[int, int]:
    row_bytes = max(1, int(nc) * max(1, int(itemsize)))
    if row_bytes <= strip_cap:
        return max(1, min(int(nr), strip_cap // row_bytes)), int(nc)
    return 1, max(1, min(int(nc), strip_cap // max(1, int(itemsize))))


def _run_double_buf_d2h(
    tasks: Sequence[Any],
    launch_fn: Callable[[Any], Any],
    drain_fn: Callable[[Any], None],
    cleanup_fn: Callable[[Any], None],
    *,
    single_buffered: bool = False,
    keep_last: bool = False,
):
    """Unified 2-strip double-buffered D2H loop with guaranteed cleanup on exception."""
    if not tasks:
        return None
    cur_pkg = None
    nxt_pkg = None
    try:
        cur_pkg = launch_fn(tasks[0])
        n = len(tasks)
        for idx in range(n - 1):
            if single_buffered:
                drain_fn(cur_pkg)
                cur_pkg = launch_fn(tasks[idx + 1])
            else:
                nxt_pkg = launch_fn(tasks[idx + 1])
                drain_fn(cur_pkg)
                cur_pkg = nxt_pkg
                nxt_pkg = None
        if keep_last:
            last = cur_pkg
            cur_pkg = None
            return last
        drain_fn(cur_pkg)
        cur_pkg = None
        return None
    finally:
        for pkg in (cur_pkg, nxt_pkg):
            if pkg is not None:
                cleanup_fn(pkg)


def _dynamic_slice_dim(arr, axis: int, start: int, length: int):
    import jax
    import numpy as np

    ax_i, len_i = int(axis), int(length)
    if not isinstance(arr, jax.Array):
        sl = [slice(None)] * int(arr.ndim)
        sl[ax_i] = slice(int(start), int(start) + len_i)
        return arr[tuple(sl)]
    key = (ax_i, len_i)
    fn = _DYNAMIC_SLICE_DIM_CACHE.get(key)
    if fn is None:
        @jax.jit
        def _slice_dim(a, idx):
            return jax.lax.dynamic_slice_in_dim(a, idx, len_i, axis=ax_i)
        fn = _DYNAMIC_SLICE_DIM_CACHE[key] = _slice_dim
    return fn(arr, np.int32(start))


def _slice_d2h_strip(data, split_axis: int, start: int, strip_len: int, *, async_prefetch: bool = True):
    sub = _coll_attr("_dynamic_slice_dim", _dynamic_slice_dim)(data, split_axis, start, strip_len)
    if async_prefetch and hasattr(sub, "copy_to_host_async"):
        sub.copy_to_host_async()
    return sub


def _dynamic_slice_1q(arr, q_idx: int):
    import jax
    import numpy as np

    global _DYNAMIC_SLICE_1Q_FN
    if not isinstance(arr, jax.Array):
        return arr[int(q_idx):int(q_idx) + 1]
    if _DYNAMIC_SLICE_1Q_FN is None:
        @jax.jit
        def _slice_1q(a, idx):
            return jax.lax.dynamic_slice_in_dim(a, idx, 1, axis=0)
        _DYNAMIC_SLICE_1Q_FN = _slice_1q
    return _DYNAMIC_SLICE_1Q_FN(arr, np.int32(q_idx))


def _dynamic_slice_subtile_3d(arr, q_idx: int, r0: int, h: int, c0: int, w: int):
    import jax
    import numpy as np

    if not isinstance(arr, jax.Array):
        return arr[int(q_idx):int(q_idx) + 1, int(r0):int(r0) + int(h), int(c0):int(c0) + int(w)]
    key = (int(h), int(w))
    fn = _DYNAMIC_SLICE_SUBTILE_CACHE.get(key)
    if fn is None:
        h_i, w_i = key

        @jax.jit
        def _slice_3d(a, qi, ri, ci):
            return jax.lax.dynamic_slice(a, (qi, ri, ci), (1, h_i, w_i))
        fn = _DYNAMIC_SLICE_SUBTILE_CACHE[key] = _slice_3d
    return fn(arr, np.int32(q_idx), np.int32(r0), np.int32(c0))


def _dynamic_slice_nd_strip(arr, split_axis: int, strip_len: int, outer_idx: tuple[int, ...], pos: int):
    """Single-compile cached ``dynamic_slice`` extracting ``(1, 1.., strip_len, *tail)``."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    ndim, ax_i, w_i = int(arr.ndim), int(split_axis), int(strip_len)
    if not isinstance(arr, jax.Array):
        sl = (slice(0, 1), *(slice(int(ix), int(ix) + 1) for ix in outer_idx),
              slice(int(pos), int(pos) + w_i), *(slice(None) for _ in range(ndim - ax_i - 1)))
        return arr[sl]
    tail_shape = tuple(int(s) for s in arr.shape[ax_i + 1:])
    key = (ndim, ax_i, w_i, tail_shape)
    fn = _DYNAMIC_SLICE_ND_CACHE.get(key)
    if fn is None:
        slice_sizes = (1, *(1 for _ in range(ax_i - 1)), w_i, *tail_shape)
        n_tail = len(tail_shape)

        @jax.jit
        def _slice_nd(a, *dyn_starts):
            z = jnp.int32(0)
            return jax.lax.dynamic_slice(a, (z, *dyn_starts, *(z for _ in range(n_tail))), slice_sizes)
        fn = _DYNAMIC_SLICE_ND_CACHE[key] = _slice_nd
    return fn(arr, *(np.int32(ix) for ix in outer_idx), np.int32(pos))


def _get_single_dev_update_dim_fn(axis: int):
    from functools import partial
    import jax

    ax_i = int(axis)
    fn = _DYNAMIC_UPDATE_DIM_CACHE.get(ax_i)
    if fn is None:
        @partial(jax.jit, donate_argnums=(0,))
        def _upd_dim(dst, strip, idx):
            return jax.lax.dynamic_update_slice_in_dim(dst, strip, idx, axis=ax_i)
        fn = _DYNAMIC_UPDATE_DIM_CACHE[ax_i] = _upd_dim
    return fn


def _alloc_single_dev_zeros(dev, shape: tuple[int, ...], dtype):
    import jax
    import jax.numpy as jnp
    from jax.sharding import SingleDeviceSharding

    j_dt, sh_t = jnp.dtype(dtype), tuple(int(s) for s in shape)
    key = (id(dev), sh_t, str(j_dt))
    fn = _SINGLE_DEV_ZEROS_CACHE.get(key)
    if fn is None:
        sds = SingleDeviceSharding(dev)
        fn = jax.jit(lambda: jnp.zeros(sh_t, dtype=j_dt), out_shardings=sds)
        _SINGLE_DEV_ZEROS_CACHE[key] = fn
    return fn()


def _spill_shard_strip_chunked(data, *, strip_cap: int, min_axis: int = 0, dst=None):
    """D2H-copy one local shard in 2-strip double-buffered chunks ``<= strip_cap``."""
    import numpy as np

    local_shape, dt = tuple(int(s) for s in data.shape), np.dtype(data.dtype)
    if (dst is not None and isinstance(dst, np.ndarray) and dst.flags.writeable
            and dst.flags.c_contiguous and dst.shape == local_shape and dst.dtype == dt):
        host_arr = dst
    else:
        host_arr = np.empty(local_shape, dtype=dt, order="C")
        _advise_hugepage(host_arr)

    plan = _plan_d2h_strips(local_shape, int(dt.itemsize), strip_cap, min_axis=min_axis)
    if plan is None:
        _parallel_copy_2d(host_arr, np.asarray(data))
        return host_arr

    split_axis, strip_len, sched = plan
    ndim = len(local_shape)

    def _drain(pkg):
        sub, keep_from, dst_start = pkg
        try:
            raw = np.asarray(sub)
            src_view = raw[tuple(slice(keep_from, strip_len) if ax == split_axis else slice(None) for ax in range(ndim))] if keep_from > 0 else raw
            dst_sl = tuple(slice(dst_start, dst_start + (strip_len - keep_from)) if ax == split_axis else slice(None) for ax in range(ndim))
            _parallel_copy_2d(host_arr[dst_sl], src_view)
        finally:
            _safe_delete(sub)

    _run_double_buf_d2h(
        sched,
        lambda t: (_slice_d2h_strip(data, split_axis, t[0], strip_len), t[1], t[2]),
        _drain,
        lambda pkg: _safe_delete(pkg[0]),
    )
    return host_arr


def _restore_shard_strip_chunked(dev, buf_np, *, strip_cap: int):
    """H2D-copy one host ``np.ndarray`` shard onto ``dev`` in 2-strip chunks ``<= strip_cap``."""
    import jax
    import numpy as np

    local_shape, dt = tuple(int(s) for s in buf_np.shape), np.dtype(buf_np.dtype)
    plan = _plan_d2h_strips(local_shape, int(dt.itemsize), strip_cap, min_axis=0)
    if plan is None:
        return jax.device_put(buf_np if buf_np.flags.c_contiguous else np.ascontiguousarray(buf_np), dev)

    split_axis, strip_len, sched = plan
    ndim = len(local_shape)
    dev_arr = _alloc_single_dev_zeros(dev, local_shape, dt)
    upd_fn = _get_single_dev_update_dim_fn(split_axis)
    with _DoubleBufferedH2DPipeline(dev_arr, pipeline=True) as pipe:
        for step, (s0, _kf, _ds) in enumerate(sched):
            view = buf_np[tuple(slice(s0, s0 + strip_len) if ax == split_axis else slice(None) for ax in range(ndim))]
            st_stack = contextlib.ExitStack()
            try:
                if view.flags.c_contiguous:
                    stage = view
                else:
                    stage = st_stack.enter_context(_checkout_reusable_stage_buf(view.shape, dt, slot=(step & 1)))
                    _parallel_copy_2d(stage, view)
                strip_dev = jax.device_put(stage, dev)
                idx_dev = jax.device_put(np.int32(s0), dev)
            except BaseException:
                st_stack.close()
                raise
            pipe.submit(strip_dev, lambda dst, _s=strip_dev, _i=idx_dev: upd_fn(dst, _s, _i), stage_stack=st_stack)
        return pipe.out


def _spec_axis_factor(mesh, spec, axis: int) -> int:
    if spec is None or axis >= len(spec) or spec[axis] is None:
        return 1
    entry = spec[axis]
    if isinstance(entry, tuple):
        return int(math.prod(int(mesh.shape[n]) for n in entry if n is not None))
    return int(mesh.shape[entry])


def spill_to_host(arr, *, delete: bool = True) -> HostSpill:
    """Pull every LOCAL shard of ``arr`` to host RAM and optionally DELETE ``arr``."""
    import jax
    import numpy as np

    if _coll_attr("_is_cpu_array", _is_cpu_array)(arr):
        return HostSpill(tuple(int(s) for s in arr.shape), arr.sharding, [(s.device, s.data) for s in arr.addressable_shards])
    cap = _live_pinned_burst_cap()
    strip_cap = _double_buf_strip_cap(cap)
    shards = [
        (s.device, _spill_shard_strip_chunked(s.data, strip_cap=strip_cap, min_axis=0)
         if int(s.data.nbytes) > cap else np.asarray(jax.device_get(s.data)))
        for s in arr.addressable_shards
    ]
    if delete:
        _safe_delete(arr)
    return HostSpill(tuple(int(s) for s in arr.shape), arr.sharding, shards)


def restore_from_host(spill: HostSpill, *, consume: bool = False):
    """Reconstruct the ``jax.Array`` :func:`spill_to_host` took apart (zero collectives)."""
    import jax
    import numpy as np

    cap = _live_pinned_burst_cap()
    strip_cap = _double_buf_strip_cap(cap)
    placed_pairs: list[tuple[Any, Any]] = []
    fresh_devs: list[Any] = []
    try:
        for idx, (device, buf) in enumerate(spill.shards):
            if isinstance(buf, jax.Array):
                dev_arr = buf if consume else buf.copy()
                if not consume:
                    fresh_devs.append(dev_arr)
                placed_pairs.append((device, dev_arr))
                continue
            buf_np = np.asarray(buf)
            dev_arr = (
                _restore_shard_strip_chunked(device, buf_np, strip_cap=strip_cap)
                if int(buf_np.nbytes) > cap
                else jax.device_put(buf_np if buf_np.flags.c_contiguous else np.ascontiguousarray(buf_np), device)
            )
            fresh_devs.append(dev_arr)
            placed_pairs.append((device, dev_arr))
            if consume and isinstance(spill.shards, list):
                jax.block_until_ready(dev_arr)
                spill.shards[idx] = (device, None)
        out = _put_local_device_shards(spill.shape, spill.sharding, placed_pairs)
    except BaseException:
        _safe_delete(*fresh_devs)
        raise
    if consume and isinstance(spill.shards, list):
        spill.shards.clear()
    return out


# ---------------------------------------------------------------------------
# Policies, scratch-dir resolution & per-q spill containers
# ---------------------------------------------------------------------------

def _assert_leading_q_unsharded(sharding) -> None:
    spec = getattr(sharding, "spec", None)
    if spec is not None and len(spec) > 0 and spec[0] is not None:
        raise ValueError(f"QHostSpill requires an unsharded leading q axis (spec[0] is None), got PartitionSpec {spec!r}")


_ENV_DISK_Q_SPILL = "LORRAX_DISK_Q_SPILL"
_ENV_TIER_PIN = "LORRAX_TIER_PIN"


def _warn_invalid_env_once(env_key: str, raw: str, accepted: str, print_fn) -> None:
    from runtime.env_flags import ANNOUNCED as _ENV_ANNOUNCED

    key = (env_key, raw)
    if key not in _ENV_ANNOUNCED:
        _ENV_ANNOUNCED.add(key)
        print_fn(f"  *** LORRAX SANITY: {env_key}={raw!r} is not recognised.  Accepted: {accepted}.  Treating it as 'auto'. ***")


def disk_q_spill_policy(*, print_fn=print) -> str:
    from runtime.env_flags import ENV_FALSE, ENV_TRUE

    raw = os.environ.get(_ENV_DISK_Q_SPILL)
    if raw is None or not raw.strip():
        return "auto"
    tok = raw.strip().lower()
    if tok == "auto":
        return "auto"
    if tok in ENV_TRUE:
        return "on"
    if tok in ENV_FALSE:
        return "off"
    _warn_invalid_env_once(_ENV_DISK_Q_SPILL, raw, f"auto, {'/'.join(ENV_TRUE)} (on), {'/'.join(ENV_FALSE)} (off)", print_fn)
    return "auto"


def tier_pin_policy(*, print_fn=print) -> str:
    raw = os.environ.get(_ENV_TIER_PIN)
    if raw is None or not raw.strip():
        return "auto"
    tok = raw.strip().lower()
    if tok in ("auto", "gpu", "host"):
        return tok
    _warn_invalid_env_once(_ENV_TIER_PIN, raw, "auto, gpu, host", print_fn)
    return "auto"


def should_use_disk_q_spill(
    *, qm_bytes: float, host_budget_bytes: float | None, live_host_bytes: float = 0.0, is_cpu: bool = False, force: bool | None = None,
) -> bool:
    if force is not None:
        return bool(force)
    pol = disk_q_spill_policy()
    if pol != "auto":
        return pol == "on"
    if is_cpu or tier_pin_policy() in ("gpu", "host") or host_budget_bytes is None or float(qm_bytes) <= 0.0:
        return False
    return bool(float(live_host_bytes) + float(qm_bytes) > float(host_budget_bytes))


def is_disk_spill(obj) -> bool:
    return bool(getattr(obj, "is_disk_spill", False))


def is_q_spill(obj) -> bool:
    return isinstance(obj, QSpillBase) or _coll_attr("is_disk_spill", is_disk_spill)(obj)


def is_host_spill(obj) -> bool:
    return isinstance(obj, (HostSpill, QSpillBase)) or _coll_attr("is_disk_spill", is_disk_spill)(obj)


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
    spill = allocate_q_disk_spill(
        tuple(int(s) for s in arr.shape), np.dtype(arr.dtype), arr.sharding,
        scratch_dir=scratch_dir, tag=tag, max_stage_bytes=max_stage_bytes, unlink_on_open=unlink_on_open,
    )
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

    @property
    def scratch_dir(self) -> str | None:
        return None

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(math.prod(int(s) for s in self.shape))

    @property
    def n_q(self) -> int:
        return int(self.shape[0]) if self.shape else 0

    @property
    def q_shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.shape[1:])

    def slot_valid(self, q_idx: int) -> bool:
        return 0 <= int(q_idx) < self.n_q and not self.is_deleted()

    def prefetch(self, q_idx: int) -> None:
        del q_idx

    def flush(self, *, agree: bool = False) -> None:
        del agree

    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None:
        del agree, stage

    @abc.abstractmethod
    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]: ...

    @abc.abstractmethod
    def put_slot_host(self, q_idx: int, slot_map) -> None: ...

    @abc.abstractmethod
    def release_slot(self, q_idx: int) -> None: ...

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

    @abc.abstractmethod
    def is_deleted(self) -> bool: ...

    @abc.abstractmethod
    def delete(self) -> None: ...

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

    def slot_valid(self, q_idx: int) -> bool:
        q_i = int(q_idx)
        return 0 <= q_i < len(self.q_shards) and self.q_shards[q_i] is not None

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]:
        del agree
        q_i = int(q_idx)
        slot = self.q_shards[q_i]
        if slot is None:
            raise RuntimeError(f"QHostSpill slot q={q_i} is unallocated or was already released")
        return slot

    def put_slot_host(self, q_idx: int, slot_map) -> None:
        self.q_shards[int(q_idx)] = slot_map if isinstance(slot_map, dict) else dict(slot_map)

    def release_slot(self, q_idx: int) -> None:
        q_i = int(q_idx)
        _coll_attr("release_q_slice", release_q_slice)(self, q_i, q_i + 1)

    def is_deleted(self) -> bool:
        return (not self.q_shards) or all(slot is None for slot in self.q_shards)

    def delete(self) -> None:
        _coll_attr("release_host_spill", release_host_spill)(self)


class _HostSpillQView(QSpillBase):
    """Lightweight :class:`QSpillBase` adapter over a legacy :class:`HostSpill`."""

    def __init__(self, host_spill: HostSpill) -> None:
        import numpy as np

        self._host_spill = host_spill
        self.shape = tuple(int(s) for s in host_spill.shape)
        self.sharding = host_spill.sharding
        self.dtype = (
            np.dtype(host_spill.shards[0][1].dtype)
            if host_spill.shards and host_spill.shards[0][1] is not None
            else np.dtype(np.complex128)
        )
        self._q_ranges: list[tuple[int, int, int, Any]] = []
        idx_map = None
        if self.sharding is not None and hasattr(self.sharding, "addressable_devices_indices_map"):
            try:
                idx_map = self.sharding.addressable_devices_indices_map(self.shape)
            except Exception:  # noqa: BLE001
                idx_map = None
        for sh_i, (dev, buf) in enumerate(host_spill.shards):
            if buf is None:
                continue
            if idx_map is not None and dev in idx_map:
                sl = idx_map[dev][0]
                q0, q1 = (0 if sl.start is None else int(sl.start)), (int(self.shape[0]) if sl.stop is None else int(sl.stop))
            else:
                q0, q1 = 0, int(buf.shape[0])
            self._q_ranges.append((sh_i, q0, q1, dev))

    def slot_valid(self, q_idx: int) -> bool:
        q_i = int(q_idx)
        if self.is_deleted() or not (0 <= q_i < self.n_q):
            return False
        shards = self._host_spill.shards
        return any(
            q0 <= q_i < q1 and sh_i < len(shards) and shards[sh_i][1] is not None
            for sh_i, q0, q1, _ in self._q_ranges
        )

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]:
        import numpy as np

        del agree
        q_i = int(q_idx)
        if q_i < 0 or q_i >= self.n_q:
            raise IndexError(f"_HostSpillQView q={q_i} out of bounds for n_q={self.n_q}")
        out: dict[Any, Any] = {}
        for sh_i, q0, q1, dev in self._q_ranges:
            if q0 <= q_i < q1 and sh_i < len(self._host_spill.shards):
                _, buf = self._host_spill.shards[sh_i]
                if buf is not None:
                    out[dev] = np.asarray(buf)[q_i - q0 : q_i - q0 + 1]
        return out

    def put_slot_host(self, q_idx: int, slot_map) -> None:
        import numpy as np

        q_i = int(q_idx)
        smap = slot_map if isinstance(slot_map, dict) else dict(slot_map)
        for sh_i, q0, q1, dev in self._q_ranges:
            if q0 <= q_i < q1 and dev in smap and sh_i < len(self._host_spill.shards):
                _, buf = self._host_spill.shards[sh_i]
                if buf is None:
                    continue
                new_row, loc_q = np.asarray(smap[dev]), q_i - q0
                if isinstance(buf, np.ndarray) and buf.flags.writeable:
                    dst = buf[loc_q : loc_q + 1]
                    if not np.shares_memory(new_row, dst):
                        _parallel_copy_2d(dst, new_row)
                else:
                    w_buf = np.array(np.asarray(buf), copy=True, order="C")
                    self._host_spill.shards[sh_i] = (dev, w_buf)
                    _parallel_copy_2d(w_buf[loc_q : loc_q + 1], new_row)

    def release_slot(self, q_idx: int) -> None:
        del q_idx

    def is_deleted(self) -> bool:
        return self._host_spill.is_deleted()

    def delete(self) -> None:
        self._host_spill.delete()


def as_q_spill_view(spill) -> QSpillBase:
    if is_q_spill(spill):
        return spill
    if isinstance(spill, HostSpill):
        return _HostSpillQView(spill)
    raise TypeError(f"as_q_spill_view expects QSpillBase or HostSpill; got {type(spill).__name__}")


def _verified_local_nvme_dir() -> str | None:
    from file_io._rank_local_scratch import _SHARED_FS_TYPES, fstype_of_path

    for env_key in ("BBPATH", "SLURM_TMPDIR"):
        raw = os.environ.get(env_key, "").strip()
        if not raw or not os.path.isdir(raw) or not os.access(raw, os.W_OK | os.X_OK):
            continue
        fs = fstype_of_path(raw)
        if fs and str(fs).strip().lower() not in ("tmpfs", "ramfs") and str(fs).strip().lower() not in _SHARED_FS_TYPES:
            return os.path.abspath(raw)
    return None


def _prefer_verified_local_nvme(chosen: str) -> str:
    nvme = _verified_local_nvme_dir()
    if not nvme:
        return chosen
    from file_io._rank_local_scratch import _SHARED_FS_TYPES, fstype_of_path

    chosen_abs = os.path.abspath(chosen)
    pscratch = os.environ.get("PSCRATCH", "").strip()
    under_ps = False
    if pscratch:
        ps_abs = os.path.abspath(pscratch).rstrip("/") or "/"
        under_ps = (chosen_abs == ps_abs or chosen_abs.startswith(ps_abs + "/"))
    fs_c = fstype_of_path(chosen_abs)
    return nvme if (under_ps or (fs_c and str(fs_c).strip().lower() in _SHARED_FS_TYPES)) else chosen


def resolve_scratch_dir(*objs, fallback=None, prefer_non_dvs: bool = False) -> str | None:
    """Resolve an explicit scratch directory from spill/store objects or path candidates."""
    candidates: list[str] = []
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, (str, os.PathLike)):
            s = os.fspath(obj)
            if s:
                candidates.append(str(s))
            continue
        sdir = (
            getattr(obj, "scratch_dir", None)
            or getattr(obj, "_scratch_dir", None)
            or getattr(getattr(obj, "_scratch", None), "scratch_dir", None)
            or getattr(getattr(obj, "_scratch", None), "_scratch_dir", None)
        )
        if sdir:
            candidates.append(str(sdir))
        elif getattr(obj, "path", None):
            candidates.append(os.path.dirname(os.path.abspath(os.fspath(obj.path))))
    if candidates:
        chosen = candidates[0]
        if prefer_non_dvs and len(candidates) > 1:
            from file_io.paths import dvs_reason

            chosen = next((c for c in candidates if dvs_reason(c) is None), chosen)
        return _prefer_verified_local_nvme(chosen)
    if fallback is not None:
        if isinstance(fallback, (str, os.PathLike)):
            fb = os.fspath(fallback)
            return _prefer_verified_local_nvme(str(fb)) if fb else None
        return resolve_scratch_dir(fallback, prefer_non_dvs=prefer_non_dvs)
    return None


def can_stream_host_disjoint(spills, mesh_xy, *, required_spec=None, require_mesh_match: bool = False) -> bool:
    import jax

    live = [s for s in spills if s is not None]
    if not live or mesh_xy is None or not all(is_q_spill(s) for s in live):
        return False
    sh0 = getattr(live[0], "sharding", None)
    mesh0, spec0 = getattr(sh0, "mesh", None), getattr(sh0, "spec", None)
    if sh0 is None or mesh0 is None or spec0 is None or len(spec0) < 3:
        return False
    if (require_mesh_match and mesh0 != mesh_xy) or (required_spec is not None and tuple(spec0) != tuple(required_spec)):
        return False
    if any(getattr(s, "sharding", None) != sh0 for s in live[1:]):
        return False
    sharded_axes = {a for d in spec0 for a in (d if isinstance(d, tuple) else (d,)) if isinstance(a, str)}
    if sharded_axes != set(mesh0.axis_names):
        return False
    return bool(
        (int(mesh0.devices.size) == int(jax.device_count()) and int(mesh_xy.devices.size) == int(jax.device_count()))
        or _process_count() <= 1
    )


def iter_q_spill_slots(*spills, q_indices=None, flush_in: bool = True, agree: bool = True, skip_missing: bool = False):
    """Yield ``(q, (slot_0, ...))`` across any mix of ``QSpillBase`` / ``HostSpill`` / ``None``."""
    adapted = tuple(None if sp is None else as_q_spill_view(sp) for sp in spills)
    unique_live: list[QSpillBase] = []
    seen: set[int] = set()
    for sp in adapted:
        if sp is not None and id(sp) not in seen:
            seen.add(id(sp))
            unique_live.append(sp)
    if not unique_live:
        return
    if flush_in:
        for sp in unique_live:
            sp.flush(agree=True)
    q_seq = list(range(int(unique_live[0].shape[0]))) if q_indices is None else [int(q) for q in q_indices]
    if not q_seq:
        return
    for sp in unique_live:
        if (not skip_missing) or sp.slot_valid(q_seq[0]):
            sp.prefetch(q_seq[0])
    n_seq = len(q_seq)
    for idx, q in enumerate(q_seq):
        slots = tuple(
            None if (sp is None or (skip_missing and not sp.slot_valid(q))) else sp.get_slot_host(q, agree=agree)
            for sp in adapted
        )
        if idx + 1 < n_seq:
            q_nxt = q_seq[idx + 1]
            for sp in unique_live:
                if (not skip_missing) or sp.slot_valid(q_nxt):
                    sp.prefetch(q_nxt)
        yield q, slots


class QDiskSpillRowView(QSpillBase):
    """Zero-copy read-only logical row-subset view over a :class:`QDiskSpill`."""

    is_disk_spill: bool = True

    def __init__(self, backing, rows: list[int] | tuple[int, ...]) -> None:
        import numpy as np

        self._backing = backing
        self._rows = tuple(int(r) for r in rows)
        n_backing = int(backing.shape[0]) if getattr(backing, "shape", ()) else 0
        for r in self._rows:
            if r < 0 or r >= n_backing:
                raise IndexError(f"QDiskSpillRowView row index {r} out of bounds for backing n_q={n_backing}")
        self.shape = (len(self._rows), *tuple(int(s) for s in backing.shape[1:]))
        self.dtype = np.dtype(backing.dtype)
        self.sharding = backing.sharding
        self.local_devices = backing.local_devices
        self.local_shape = backing.local_shape
        self.dev_slot_bytes = backing.dev_slot_bytes
        self.dev_stride_bytes = getattr(backing, "dev_stride_bytes", backing.dev_slot_bytes)
        self.slot_stride_bytes = getattr(backing, "slot_stride_bytes", int(self.dev_stride_bytes) * max(1, len(self.local_devices)))
        self.max_stage_bytes = backing.max_stage_bytes

    @property
    def closed(self) -> bool: return bool(getattr(self._backing, "closed", False))
    @property
    def nbytes_host(self) -> int: return int(getattr(self._backing, "nbytes_host", 0))
    @property
    def nbytes_disk(self) -> int: return int(getattr(self._backing, "nbytes_disk", 0))
    @property
    def path(self): return getattr(self._backing, "path", None)
    @property
    def _agree_path(self): return getattr(self._backing, "_agree_path", None)
    @property
    def scratch_dir(self) -> str | None:
        return getattr(self._backing, "scratch_dir", None) or getattr(self._backing, "_scratch_dir", None)
    @property
    def _scratch_dir(self): return self.scratch_dir
    @property
    def _worker_err(self): return getattr(self._backing, "_worker_err", None)
    @_worker_err.setter
    def _worker_err(self, value) -> None:
        if hasattr(self._backing, "_worker_err"):
            self._backing._worker_err = value
    @property
    def worker_err(self):
        err = getattr(self._backing, "worker_err", None)
        return err if err is not None else getattr(self._backing, "_worker_err", None)

    def record_io_error(self, exc: BaseException) -> None:
        fn = getattr(self._backing, "record_io_error", None)
        if callable(fn):
            fn(exc)

    def current_io_error(self) -> BaseException | None:
        fn = getattr(self._backing, "current_io_error", None)
        return fn() if callable(fn) else self.worker_err

    def agree_io(self, stage: str, *, context_error: BaseException | None = None,
                 extra_error: BaseException | None = None, full_stage: str | None = None) -> None:
        _agree_disk_spill_io(self._backing, stage, context_error=context_error, extra_error=extra_error, full_stage=full_stage)

    def _drop_prefetch(self) -> None: _drop_disk_prefetch(self._backing)

    def _map_q(self, q_idx: int) -> int:
        q_i = int(q_idx)
        if q_i < 0 or q_i >= len(self._rows):
            raise IndexError(f"QDiskSpillRowView q={q_i} out of bounds for n_q={len(self._rows)}")
        return self._rows[q_i]

    def slot_valid(self, q_idx: int) -> bool:
        mapped = self._map_q(q_idx)
        fn = getattr(self._backing, "slot_valid", None)
        if callable(fn):
            return bool(fn(mapped))
        slots = getattr(self._backing, "_slot_valid", None)
        return bool(slots[mapped]) if slots is not None else (not self.is_deleted())

    def is_deleted(self) -> bool:
        if bool(getattr(self._backing, "closed", False)) or not self._rows:
            return True
        slots = getattr(self._backing, "_slot_valid", None)
        if slots is not None:
            return not any(bool(slots[r]) for r in self._rows)
        fn = getattr(self._backing, "is_deleted", None)
        return bool(fn()) if callable(fn) else False

    def _refuse_write(self, op: str) -> None:
        raise TypeError(f"QDiskSpillRowView is a read-only view; {op}() is not permitted")

    def put_async(self, *a, **kw) -> None: self._refuse_write("put_async")
    def put_slot_host(self, *a, **kw) -> None: self._refuse_write("put_slot_host")
    def put_strip_async(self, *a, **kw) -> None: self._refuse_write("put_strip_async")
    def put_subtile_async(self, *a, **kw) -> None: self._refuse_write("put_subtile_async")
    def put_subtile_batch_async(self, *a, **kw) -> None: self._refuse_write("put_subtile_batch_async")
    def put_cols_async(self, *a, **kw) -> None: self._refuse_write("put_cols_async")
    def add_diag_elements(self, *a, **kw) -> None: self._refuse_write("add_diag_elements")
    def reset_for_reuse(self, *a, **kw) -> None: self._refuse_write("reset_for_reuse")

    def get_slot_host(self, q_idx: int, *, agree: bool = True):
        return self._backing.get_slot_host(self._map_q(q_idx), agree=agree)
    def prefetch(self, q_idx: int) -> None: self._backing.prefetch(self._map_q(q_idx))
    def submit_read_strip(self, q_idx: int, byte_off: int, shape: tuple[int, ...], *, dontneed: bool = True):
        return self._backing.submit_read_strip(self._map_q(q_idx), byte_off, shape, dontneed=dontneed)
    def finish_read_strip(self, tok, *, agree: bool = False, raise_err: bool = True, dontneed: bool = True):
        return self._backing.finish_read_strip(tok, agree=agree, raise_err=raise_err, dontneed=dontneed)
    def read_diag_sum(self, q_idx: int, dev, r_idx, c_idx, *, agree: bool = False) -> float:
        return float(self._backing.read_diag_sum(self._map_q(q_idx), dev, r_idx, c_idx, agree=agree))
    def check_errors(self, *, agree: bool = True, stage: str = "q_disk_spill") -> None:
        self._backing.check_errors(agree=agree, stage=stage)
    def flush(self, *, agree: bool = False) -> None: self._backing.flush(agree=agree)
    def release_slot(self, q_idx: int) -> None: del q_idx
    def close(self, *, context_error: BaseException | None = None, suppress_error: bool = False,
              agree: bool | None = None, stage: str = "close") -> None:
        del context_error, suppress_error, agree, stage
    def delete(self) -> None: return None
    def release(self) -> None: return None
    def __enter__(self) -> "QDiskSpillRowView": return self
    def __exit__(self, exc_type, exc, tb) -> None: del exc_type, exc, tb


def view_q_spill_rows(qspill, row_indices):
    """Zero-copy row-subset view of a ``QHostSpill``, ``QDiskSpill``, ``QDiskSpillRowView``, or ``HostSpill``."""
    import numpy as np

    disk_fn = _coll_attr("is_disk_spill", is_disk_spill)
    rows = [int(r) for r in np.asarray(row_indices).reshape(-1)]
    if isinstance(qspill, (QSpillBase, HostSpill)) or disk_fn(qspill):
        _assert_leading_q_unsharded(getattr(qspill, "sharding", None))
        n_q_avail = int(qspill.shape[0]) if getattr(qspill, "shape", ()) else 0
        for r in rows:
            if r < 0 or r >= n_q_avail:
                raise IndexError(f"view_q_spill_rows: row index {r} out of bounds for n_q={n_q_avail}")
    if isinstance(qspill, QHostSpill):
        return QHostSpill(
            (len(rows), *qspill.shape[1:]), qspill.dtype, qspill.sharding,
            [None if qspill.q_shards[r] is None else dict(qspill.q_shards[r]) for r in rows],
        )
    if isinstance(qspill, QDiskSpillRowView):
        return QDiskSpillRowView(qspill._backing, [qspill._rows[r] for r in rows])
    if disk_fn(qspill):
        return QDiskSpillRowView(qspill, rows)
    if isinstance(qspill, HostSpill):
        if not qspill.shards or any(buf is None for _, buf in qspill.shards):
            raise RuntimeError("view_q_spill_rows: HostSpill has no live shards (already released)")
        dt = np.dtype(qspill.shards[0][1].dtype)
        return QHostSpill(
            (len(rows), *tuple(int(s) for s in qspill.shape[1:])), dt, qspill.sharding,
            [{dev: buf[r : r + 1] for dev, buf in qspill.shards} for r in rows],
        )
    if isinstance(qspill, QSpillBase):
        return QHostSpill(
            (len(rows), *tuple(int(s) for s in qspill.shape[1:])), np.dtype(qspill.dtype), qspill.sharding,
            [dict(qspill.get_slot_host(r, agree=False)) if qspill.slot_valid(r) else None for r in rows],
        )
    raise TypeError(f"view_q_spill_rows expects QHostSpill, QDiskSpill, QDiskSpillRowView, or HostSpill; got {type(qspill).__name__}")


# ---------------------------------------------------------------------------
# Unified Per-q D2H Writing & AsyncQHostWriter
# ---------------------------------------------------------------------------

def _ensure_writable_ram_slot(
    spill: QHostSpill, q_idx: int, dev_shapes: Sequence[tuple[Any, tuple[int, ...]]], dt, *, zero_init: bool = False,
) -> dict[Any, Any]:
    """Ensure ``spill.q_shards[q_idx][dev]`` holds a writable C-contiguous buffer matching ``shape``."""
    import numpy as np

    alloc_fn = np.zeros if zero_init else np.empty
    slot = spill.q_shards[q_idx]
    if slot is None:
        slot = spill.q_shards[q_idx] = {}
    for dev, want_shape in dev_shapes:
        existing = slot.get(dev)
        if (existing is not None and isinstance(existing, np.ndarray) and existing.flags.writeable
                and existing.flags.c_contiguous and existing.shape == want_shape and existing.dtype == dt):
            continue
        if existing is not None and isinstance(existing, np.ndarray) and existing.shape == want_shape and existing.dtype == dt:
            buf = np.empty(want_shape, dtype=dt, order="C")
            _advise_hugepage(buf)
            _parallel_copy_2d(buf, existing)
        else:
            buf = alloc_fn(want_shape, dtype=dt, order="C")
            _advise_hugepage(buf)
        slot[dev] = buf
    return slot


def _store_writable_q_shard(spill: QHostSpill, q_idx: int, dev, buf, *, is_cpu: bool) -> None:
    import numpy as np

    slot = spill.q_shards[q_idx]
    if slot is None:
        slot = spill.q_shards[q_idx] = {}
    src_np = np.asarray(buf)
    existing = slot.get(dev)
    if (existing is not None and isinstance(existing, np.ndarray) and existing.flags.writeable
            and existing.flags.c_contiguous and existing.shape == src_np.shape and existing.dtype == src_np.dtype):
        _parallel_copy_2d(existing, src_np)
        return
    if (not is_cpu) and src_np.flags.writeable and src_np.flags.c_contiguous:
        slot[dev] = src_np
        return
    dst = np.empty(src_np.shape, dtype=src_np.dtype, order="C")
    _advise_hugepage(dst)
    _parallel_copy_2d(dst, src_np)
    slot[dev] = dst


def _validate_q_host_write(spill: QHostSpill, q0: int, arr) -> tuple[int, int]:
    import numpy as np

    w, q0_i = int(arr.shape[0]), int(q0)
    if q0_i < 0 or q0_i + w > spill.shape[0]:
        raise IndexError(f"write_q_host_slice [{q0_i}:{q0_i + w}) out of bounds for nq={spill.shape[0]}")
    if tuple(int(s) for s in arr.shape[1:]) != spill.shape[1:]:
        raise ValueError(f"write_q_host_slice tail shape {tuple(arr.shape[1:])} != {spill.shape[1:]}")
    if np.dtype(arr.dtype) != np.dtype(spill.dtype):
        raise ValueError(f"write_q_host_slice dtype {np.dtype(arr.dtype)} != {np.dtype(spill.dtype)}")
    if arr.sharding != spill.sharding:
        raise ValueError(f"write_q_host_slice sharding {arr.sharding!r} != {spill.sharding!r}")
    return q0_i, w


def _local_shape_for_sharding(shape_t: tuple[int, ...], sharding) -> tuple[int, ...]:
    if hasattr(sharding, "shard_shape"):
        return tuple(int(s) for s in sharding.shard_shape(shape_t))
    mesh, spec = getattr(sharding, "mesh", None), getattr(sharding, "spec", None)
    return tuple(int(shape_t[ax]) // (_spec_axis_factor(mesh, spec, ax) if mesh is not None else 1) for ax in range(len(shape_t)))


def allocate_q_host_spill(shape: tuple[int, ...], dtype, sharding, *, preallocate: bool = False) -> QHostSpill:
    import numpy as np

    _assert_leading_q_unsharded(sharding)
    shape_t = tuple(int(s) for s in shape)
    if len(shape_t) < 1:
        raise ValueError(f"QHostSpill requires rank >= 1, got shape {shape_t!r}")
    dt = np.dtype(dtype)
    spill = QHostSpill(shape_t, dt, sharding, [None] * shape_t[0])
    if preallocate:
        local_devices = list(getattr(sharding, "addressable_devices", ()))
        if local_devices:
            buf_shape = (1, *_local_shape_for_sharding(shape_t, sharding)[1:])
            dev_shapes = [(dev, buf_shape) for dev in local_devices]
            for q in range(shape_t[0]):
                _ensure_writable_ram_slot(spill, q, dev_shapes, dt)
    return spill


def spill_to_q_host(arr, *, delete: bool = True) -> QHostSpill:
    import numpy as np

    _assert_leading_q_unsharded(arr.sharding)
    spill = _coll_attr("allocate_q_host_spill", allocate_q_host_spill)(
        tuple(int(s) for s in arr.shape), np.dtype(arr.dtype), arr.sharding, preallocate=False,
    )
    write_q_host_slice(spill, 0, arr, delete=delete)
    return spill


def _stream_disk_nd_slot(spill, q_idx: int, subs: list[tuple[Any, Any]], *, strip_cap: int, is_cpu: bool) -> None:
    """Stream a non-3D slot into ``QDiskSpill`` with strictly 1 XLA compile (fixed-width dynamic_slice)."""
    import numpy as np
    from file_io.slab_io import detach_host_array

    dt = np.dtype(spill.dtype)
    itemsize = int(dt.itemsize)
    local_shape = tuple(int(s) for s in spill.local_shape)
    ndim = len(local_shape)
    eff_cap = max(itemsize, min(int(strip_cap), 512 * 1024 * 1024))
    plan = _plan_d2h_strips(local_shape, itemsize, eff_cap, min_axis=1)
    if plan is not None:
        split_axis, strip_len, sched = plan
    else:
        split_axis = next((d for d in range(1, ndim) if local_shape[d] > 1), ndim - 1)
        inner_b = max(itemsize, int(math.prod(local_shape[split_axis + 1:])) * itemsize)
        strip_len = max(1, min(local_shape[split_axis], eff_cap // inner_b))
        sched = _strip_schedule(int(local_shape[split_axis]), strip_len)

    inner_stride = int(math.prod(local_shape[split_axis + 1:])) * itemsize
    outer_dims = local_shape[1:split_axis]
    axis_len = int(local_shape[split_axis])
    w_strip = max(1, min(int(strip_len), axis_len))
    outer_strides = [0] * len(outer_dims)
    acc = axis_len * inner_stride
    for k in range(len(outer_dims) - 1, -1, -1):
        outer_strides[k] = acc
        acc *= int(outer_dims[k])

    for outer_idx in (itertools.product(*(range(d) for d in outer_dims)) if outer_dims else ((),)):
        outer_off = sum(int(outer_idx[k]) * outer_strides[k] for k in range(len(outer_dims)))
        for s0, keep_from, dst_start in sched:
            byte_off = outer_off + int(dst_start) * inner_stride
            trim_sl = tuple(slice(keep_from, w_strip) if ax == split_axis else slice(None) for ax in range(ndim)) if keep_from > 0 else None
            for dev, sub in subs:
                st_sub = _dynamic_slice_nd_strip(sub, split_axis, w_strip, outer_idx, s0)
                try:
                    st_np = detach_host_array(st_sub, dt, is_cpu=is_cpu)
                finally:
                    _safe_delete(st_sub)
                if trim_sl is not None:
                    st_np = np.ascontiguousarray(st_np[trim_sl])
                spill.put_strip_async(q_idx, dev, byte_off, st_np)


def write_q_host_slice(spill: QHostSpill, q0: int, arr, *, delete: bool = True) -> None:
    """Write ``arr`` of shape ``(w, *tail)`` into writable ``spill`` slots ``[q0:q0 + w]``."""
    import numpy as np
    from file_io.slab_io import detach_host_array

    q0_i, w = _validate_q_host_write(spill, q0, arr)
    disk = _coll_attr("is_disk_spill", is_disk_spill)(spill)
    is_cpu = _coll_attr("_is_cpu_array", _is_cpu_array)(arr)
    shards = arr.addressable_shards
    cap = _live_pinned_burst_cap()
    eff_cap = min(cap, int(spill.max_stage_bytes)) if disk else cap
    n_loc = max(1, len(shards))
    per_q_bytes = (int(shards[0].data.nbytes) // max(1, w)) if shards else 0
    if shards and ((per_q_bytes * n_loc) if disk else per_q_bytes) > eff_cap:
        if len(spill.shape) == 3:
            _coll_attr("write_q_host_subtile", write_q_host_subtile)(
                spill, arr, rs=0, rlo=0, rhi=int(shards[0].data.shape[1]),
                cs=0, clo=0, chi=int(shards[0].data.shape[2]), q0=q0_i, delete=delete,
            )
            return
        strip_cap = max(int(np.dtype(spill.dtype).itemsize), _double_buf_strip_cap(eff_cap) // n_loc) if disk else _double_buf_strip_cap(cap)
        slice_1q = _coll_attr("_dynamic_slice_1q", _dynamic_slice_1q)
        try:
            for i in range(w):
                q_idx, subs = q0_i + i, []
                try:
                    subs = [(sh.device, sh.data if w == 1 else slice_1q(sh.data, i)) for sh in shards]
                    if disk:
                        _stream_disk_nd_slot(spill, q_idx, subs, strip_cap=strip_cap, is_cpu=is_cpu)
                    else:
                        slot = spill.q_shards[q_idx]
                        if slot is None:
                            slot = spill.q_shards[q_idx] = {}
                        for dev, sub in subs:
                            slot[dev] = _spill_shard_strip_chunked(sub, strip_cap=strip_cap, min_axis=1, dst=slot.get(dev))
                finally:
                    if w > 1:
                        _delete_subs(subs)
        finally:
            if delete:
                _safe_delete(arr)
        return

    def _put_slot(q_idx: int, pairs, *, cpu_flag: bool) -> None:
        if disk:
            spill.put_async(q_idx, {dev: detach_host_array(buf, spill.dtype, is_cpu=cpu_flag) for dev, buf in pairs})
        else:
            if spill.q_shards[q_idx] is None:
                spill.q_shards[q_idx] = {}
            for dev, buf in pairs:
                _store_writable_q_shard(spill, q_idx, dev, buf, is_cpu=cpu_flag)

    slice_1q = _coll_attr("_dynamic_slice_1q", _dynamic_slice_1q)
    try:
        if is_cpu:
            raw_by_dev = [(sh.device, np.asarray(sh.data)) for sh in shards]
            for i in range(w):
                _put_slot(q0_i + i, [(dev, raw[i:i + 1]) for dev, raw in raw_by_dev], cpu_flag=True)
        elif w == 1:
            for sh in shards:
                if hasattr(sh.data, "copy_to_host_async"):
                    sh.data.copy_to_host_async()
            _put_slot(q0_i, [(sh.device, sh.data) for sh in shards], cpu_flag=False)
        else:
            for i in range(w):
                subs = []
                try:
                    for sh in shards:
                        sub = slice_1q(sh.data, i)
                        if hasattr(sub, "copy_to_host_async"):
                            sub.copy_to_host_async()
                        subs.append((sh.device, sub))
                    _put_slot(q0_i + i, subs, cpu_flag=False)
                finally:
                    _delete_subs(subs)
    finally:
        if delete:
            _safe_delete(arr)


def _submit_disk_subtile_batch(spill, batch: list[tuple[int, Any, int, int, Any]]) -> None:
    if not batch:
        return
    batch_fn = getattr(spill, "put_subtile_batch_async", None)
    if callable(batch_fn):
        batch_fn(batch)
    else:
        for q_i, dev_i, r_i, c_i, blk_i in batch:
            spill.put_subtile_async(q_i, dev_i, r_i, c_i, blk_i)


def write_q_host_subtile(
    spill: QHostSpill, arr_sub, rs: int, rlo: int, rhi: int, cs: int, clo: int, chi: int,
    *, q0: int = 0, delete: bool = False,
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
    shards = arr_sub.addressable_shards
    if not shards:
        if delete:
            _safe_delete(arr_sub)
        return

    _, mu_loc, nu_loc = _local_shape_for_sharding(tuple(int(s) for s in spill.shape), spill.sharding)
    s_mu, s_nu = int(shards[0].data.shape[1]), int(shards[0].data.shape[2])
    rs_i, rlo_i, rhi_i, cs_i, clo_i, chi_i = int(rs), int(rlo), int(rhi), int(cs), int(clo), int(chi)
    dst_r0, dst_r1, dst_c0, dst_c1 = rs_i + rlo_i, rs_i + rhi_i, cs_i + clo_i, cs_i + chi_i
    for lbl, a, b, lim in (("row live", rlo_i, rhi_i, s_mu), ("col live", clo_i, chi_i, s_nu),
                           ("dest rows", dst_r0, dst_r1, mu_loc), ("dest cols", dst_c0, dst_c1, nu_loc)):
        if not (0 <= a <= b <= lim):
            raise IndexError(f"write_q_host_subtile {lbl} [{a}:{b}) out of bounds for {lim}")

    try:
        dt = np.dtype(spill.dtype)
        disk_mode = _coll_attr("is_disk_spill", is_disk_spill)(spill)
        nr, nc = rhi_i - rlo_i, chi_i - clo_i
        if not disk_mode:
            partial = nr < mu_loc or nc < nu_loc or dst_r0 > 0 or dst_c0 > 0
            dev_shapes = [(sh.device, (1, mu_loc, nu_loc)) for sh in shards]
            for iq in range(nq_sub):
                _ensure_writable_ram_slot(spill, q0_i + iq, dev_shapes, dt, zero_init=partial)
        if nq_sub == 0 or nr == 0 or nc == 0:
            return

        is_cpu = _coll_attr("_is_cpu_array", _is_cpu_array)(arr_sub)
        itemsize, n_loc_devs = int(dt.itemsize), max(1, len(shards))
        cap = _live_pinned_burst_cap()
        chunk_cap = min(cap, int(spill.max_stage_bytes)) if disk_mode else cap
        disk_batch: list[tuple[int, Any, int, int, Any]] = []
        disk_bytes = [0]

        def _push_disk(q_i: int, dev_i, r_i: int, c_i: int, arr_2d) -> None:
            from file_io.slab_io import detach_host_array

            blk_c = detach_host_array(arr_2d, dt, is_cpu=is_cpu)
            blk_b = int(blk_c.nbytes)
            if disk_batch and disk_bytes[0] + blk_b > chunk_cap:
                _submit_disk_subtile_batch(spill, disk_batch)
                disk_batch.clear()
                disk_bytes[0] = 0
            disk_batch.append((q_i, dev_i, r_i, c_i, blk_c))
            disk_bytes[0] += blk_b

        if is_cpu and (nq_sub * nr * nc * itemsize * (n_loc_devs if disk_mode else 1)) <= chunk_cap:
            for sh in shards:
                dev, raw = sh.device, np.asarray(sh.data)
                for iq in range(nq_sub):
                    blk = raw[iq, rlo_i:rhi_i, clo_i:chi_i]
                    if disk_mode:
                        _push_disk(q0_i + iq, dev, dst_r0, dst_c0, blk)
                    else:
                        _parallel_copy_2d(spill.q_shards[q0_i + iq][dev][0, dst_r0:dst_r1, dst_c0:dst_c1], blk)
            if disk_mode and disk_batch:
                _submit_disk_subtile_batch(spill, disk_batch)
            return

        strip_cap = max(itemsize, _double_buf_strip_cap(chunk_cap) // n_loc_devs) if disk_mode else _double_buf_strip_cap(chunk_cap)
        strip_rows, strip_cols = _plan_2d_subtile_strips(nr, nc, itemsize, strip_cap)
        tasks = [
            (iq, rlo_i + ro, min(strip_rows, nr - ro), clo_i + co, min(strip_cols, nc - co), dst_r0 + ro, dst_c0 + co)
            for iq in range(nq_sub) for ro in range(0, nr, strip_rows) for co in range(0, nc, strip_cols)
        ]
        sub3d_fn = _coll_attr("_dynamic_slice_subtile_3d", _dynamic_slice_subtile_3d)

        def _launch(t):
            iq_t, sr, h, sc, w, tr0, tc0 = t
            subs_t = []
            try:
                for sh in shards:
                    sub = sub3d_fn(sh.data, iq_t, sr, h, sc, w)
                    if hasattr(sub, "copy_to_host_async"):
                        sub.copy_to_host_async()
                    subs_t.append((sh.device, sub))
            except BaseException:
                _delete_subs(subs_t)
                raise
            return (iq_t, tr0, tr0 + h, tc0, tc0 + w, subs_t)

        def _drain(pkg):
            iq_c, tr0, tr1, tc0, tc1, subs_c = pkg
            try:
                if disk_mode:
                    for dev, sub in subs_c:
                        _push_disk(q0_i + iq_c, dev, tr0, tc0, np.asarray(sub)[0])
                else:
                    slot = spill.q_shards[q0_i + iq_c]
                    for dev, sub in subs_c:
                        _parallel_copy_2d(slot[dev][0, tr0:tr1, tc0:tc1], np.asarray(sub)[0])
            finally:
                _delete_subs(subs_c)

        _run_double_buf_d2h(tasks, _launch, _drain, lambda pkg: _delete_subs(pkg[5]))
        if disk_mode and disk_batch:
            _submit_disk_subtile_batch(spill, disk_batch)
    finally:
        if delete:
            _safe_delete(arr_sub)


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
        if disk_spills is not None:
            for sp in disk_spills:
                self.register_disk_spill(sp)

    def register_disk_spill(self, spill: Any) -> None:
        if (spill is not None and _coll_attr("is_disk_spill", is_disk_spill)(spill)
                and not any(s is spill for s in self._disk_spills)):
            self._disk_spills.append(spill)

    @property
    def has_pending(self) -> bool:
        return bool(self._pending or self._pending_strips or self._copy_futs)

    def _pending_per_dev_bytes(self) -> int:
        return (sum(int(ps[0][1].nbytes) for _, _, _, ps, _ in self._pending if ps)
                + sum(int(sb) for _, _, sb, _, _ in self._pending_strips))

    def _enqueue_host_copy(self, copy_pairs: list[tuple[Any, Any]], *, async_copy: bool) -> None:
        if not copy_pairs:
            return
        if not async_copy:
            for d_v, s_v in copy_pairs:
                _parallel_copy_2d(d_v, s_v)
            return
        if self._copy_exec is None:
            from file_io._rank_local_scratch import SerialLane, _get_shared_io_pool

            self._copy_exec = SerialLane(_get_shared_io_pool)

        def _do_copy(pairs):
            for d_v, s_v in pairs:
                _parallel_copy_2d(d_v, s_v)

        try:
            while len(self._copy_futs) >= 2:
                self._copy_futs.pop(0).result()
            self._copy_futs.append(self._copy_exec.submit(_do_copy, copy_pairs))
        except BaseException:
            if self._copy_futs:
                concurrent.futures.wait(self._copy_futs)
                self._copy_futs.clear()
            raise

    def _drain_copy_futs(self, *, suppress_err: bool = False) -> None:
        futs, self._copy_futs = self._copy_futs, []
        first_err = None
        for fut in futs:
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None and not suppress_err:
            raise first_err

    def _drain_strip_pkg(self, pkg, *, async_copy: bool) -> None:
        import numpy as np

        spill, q0_i, _sb, desc, subs = pkg
        disk = _coll_attr("is_disk_spill", is_disk_spill)(spill)
        is_cpu_fn = _coll_attr("_is_cpu_array", _is_cpu_array)
        kind = desc[0]
        extracted: list[tuple[Any, Any, bool]] = []
        try:
            if kind == "3d":
                extracted = [(dev, np.asarray(sub)[0], is_cpu_fn(sub)) for dev, sub in subs]
            else:
                _, ax, kf, _ds, sl_len, ndim = desc
                src_sl = tuple(slice(kf, sl_len) if a == ax else slice(None) for a in range(ndim)) if kf > 0 else None
                for dev, sub in subs:
                    raw = np.asarray(sub)
                    extracted.append((dev, raw[src_sl] if src_sl is not None else raw, is_cpu_fn(sub)))
            if disk:
                from file_io.slab_io import detach_host_array
                extracted = [(dev, detach_host_array(v, spill.dtype, is_cpu=c), c) for dev, v, c in extracted]
        finally:
            _delete_subs(subs)

        if disk:
            if kind == "3d":
                _, tr0, _tr1, tc0, _tc1 = desc
                for dev, raw_c, _ in extracted:
                    spill.put_subtile_async(q0_i, dev, tr0, tc0, raw_c)
            else:
                _, ax, _kf, dst_start, _sl, _nd = desc
                byte_off = int(dst_start) * int(math.prod(int(s) for s in spill.local_shape[ax + 1:])) * int(np.dtype(spill.dtype).itemsize)
                for dev, raw_c, _ in extracted:
                    spill.put_strip_async(q0_i, dev, byte_off, raw_c)
            return

        slot = spill.q_shards[q0_i]
        if kind == "3d":
            _, tr0, tr1, tc0, tc1 = desc
            pairs = [(slot[dev][0, tr0:tr1, tc0:tc1], v) for dev, v, _ in extracted]
        else:
            _, ax, kf, ds, sl_len, ndim = desc
            dst_sl = tuple(slice(ds, ds + (sl_len - kf)) if a == ax else slice(None) for a in range(ndim))
            pairs = [(slot[dev][dst_sl], v) for dev, v, _ in extracted]
        self._enqueue_host_copy(pairs, async_copy=async_copy)

    def _flush_gpu_pending(self, *, async_strip_copy: bool = False) -> None:
        disk_fn = _coll_attr("is_disk_spill", is_disk_spill)
        is_cpu_fn = _coll_attr("_is_cpu_array", _is_cpu_array)
        if self._pending:
            from file_io.slab_io import detach_host_array
            items, self._pending = self._pending, []
            for idx, (spill, q0_i, arr, pending_shards, delete) in enumerate(items):
                try:
                    if disk_fn(spill):
                        c_flag = is_cpu_fn(arr)
                        slot_map = {dev: detach_host_array(buf, spill.dtype, is_cpu=c_flag) for dev, buf in pending_shards}
                        if delete:
                            _safe_delete(arr)
                        spill.put_async(q0_i, slot_map)
                        continue
                    if spill.q_shards[q0_i] is None:
                        spill.q_shards[q0_i] = {}
                    for dev, buf in pending_shards:
                        _store_writable_q_shard(spill, q0_i, dev, buf, is_cpu=False)
                except BaseException:
                    if delete:
                        _safe_delete(arr)
                    for _, _, rem_arr, _, rem_del in items[idx + 1:]:
                        if rem_del:
                            _safe_delete(rem_arr)
                    raise
                if delete:
                    _safe_delete(arr)
        if self._pending_strips:
            strips, self._pending_strips = self._pending_strips, []
            for idx, pkg in enumerate(strips):
                try:
                    self._drain_strip_pkg(pkg, async_copy=async_strip_copy)
                except BaseException:
                    for rem_pkg in strips[idx + 1:]:
                        _delete_subs(rem_pkg[4])
                    raise

    def _submit_strip_chunked(self, spill, q0_i: int, arr, shards, *, cap: int, delete: bool, overlap: bool) -> None:
        import numpy as np

        disk = _coll_attr("is_disk_spill", is_disk_spill)(spill)
        strip_cap = _double_buf_strip_cap(cap)
        dt = np.dtype(spill.dtype)
        itemsize, local_shape = int(dt.itemsize), tuple(int(s) for s in shards[0].data.shape)
        ndim = len(local_shape)

        def _launch_subs(desc, slice_fn):
            subs_t = []
            try:
                for sh in shards:
                    sub = slice_fn(sh.data)
                    if hasattr(sub, "copy_to_host_async"):
                        sub.copy_to_host_async()
                    subs_t.append((sh.device, sub))
            except BaseException:
                _delete_subs(subs_t)
                raise
            return (spill, q0_i, int(subs_t[0][1].nbytes) if subs_t else 0, desc, subs_t)

        if ndim == 3:
            nr, nc = local_shape[1], local_shape[2]
            sr, sc = _plan_2d_subtile_strips(nr, nc, itemsize, strip_cap)
            tasks: list = [(ro, min(sr, nr - ro), co, min(sc, nc - co)) for ro in range(0, nr, sr) for co in range(0, nc, sc)]
            if not tasks:
                if delete:
                    _safe_delete(arr)
                return
            if not disk:
                _ensure_writable_ram_slot(spill, q0_i, [(sh.device, tuple(int(s) for s in sh.data.shape)) for sh in shards], dt)
            first_bytes = tasks[0][1] * tasks[0][3] * itemsize
            sub3d_fn = _coll_attr("_dynamic_slice_subtile_3d", _dynamic_slice_subtile_3d)
            launch_t = lambda t: _launch_subs(("3d", t[0], t[0] + t[1], t[2], t[2] + t[3]),
                                              lambda d: sub3d_fn(d, 0, t[0], t[1], t[2], t[3]))
        else:
            plan = _plan_d2h_strips(local_shape, itemsize, strip_cap, min_axis=1)
            disk_outer = int(math.prod(local_shape[1:plan[0]])) if (plan is not None and plan[0] > 1) else 1
            if plan is None or (disk and disk_outer != 1):
                if self.has_pending:
                    self.flush()
                _coll_attr("write_q_host_slice", write_q_host_slice)(spill, q0_i, arr, delete=delete)
                return
            split_axis, strip_len, tasks = plan
            if not disk:
                _ensure_writable_ram_slot(spill, q0_i, [(sh.device, tuple(int(s) for s in sh.data.shape)) for sh in shards], dt)
            first_bytes = max(1, (int(shards[0].data.nbytes) // max(1, local_shape[split_axis])) * strip_len)
            dim_fn = _coll_attr("_dynamic_slice_dim", _dynamic_slice_dim)
            launch_t = lambda t: _launch_subs(("nd", split_axis, t[1], t[2], strip_len, ndim),
                                              lambda d: dim_fn(d, split_axis, t[0], strip_len))

        if (self._pending or self._pending_strips) and (self._pending_per_dev_bytes() + first_bytes) > cap:
            self._flush_gpu_pending(async_strip_copy=overlap)

        first_launched = [False]

        def _launch_and_overlap(t):
            pkg = launch_t(t)
            if not first_launched[0]:
                first_launched[0] = True
                if self._pending or self._pending_strips:
                    self._flush_gpu_pending(async_strip_copy=overlap)
            return pkg

        try:
            last_pkg = _run_double_buf_d2h(
                tasks, _launch_and_overlap,
                lambda p: self._drain_strip_pkg(p, async_copy=overlap),
                lambda p: _delete_subs(p[4]),
                single_buffered=(first_bytes > strip_cap),
                keep_last=True,
            )
        finally:
            if delete:
                _safe_delete(arr)

        if last_pkg is not None:
            if overlap and last_pkg[2] <= cap:
                self._pending_strips.append(last_pkg)
            else:
                self._drain_strip_pkg(last_pkg, async_copy=False)
                self._drain_copy_futs()

    def submit(self, spill: QHostSpill, q0: int, arr, *, delete: bool = True, overlap: bool = True, flush_prior: bool = True) -> None:
        q0_i, w = _validate_q_host_write(spill, q0, arr)
        disk = _coll_attr("is_disk_spill", is_disk_spill)(spill)
        if disk:
            self.register_disk_spill(spill)
        if flush_prior and self.has_pending:
            self.flush()
        shards = arr.addressable_shards
        cap = min(_live_pinned_burst_cap(), int(spill.max_stage_bytes)) if disk else _live_pinned_burst_cap()
        shard_bytes = int(shards[0].data.nbytes) if shards else 0
        if (not overlap) or w != 1 or _coll_attr("_is_cpu_array", _is_cpu_array)(arr):
            if self.has_pending and (shard_bytes > cap or (self._pending_per_dev_bytes() + shard_bytes) > cap):
                self.flush()
            _coll_attr("write_q_host_slice", write_q_host_slice)(spill, q0_i, arr, delete=delete)
            return
        if shard_bytes > cap:
            self._submit_strip_chunked(spill, q0_i, arr, shards, cap=cap, delete=delete, overlap=True)
            return
        if self.has_pending and (self._pending_per_dev_bytes() + shard_bytes) > cap:
            self.flush()
        pending_shards = []
        for sh in shards:
            if hasattr(sh.data, "copy_to_host_async"):
                sh.data.copy_to_host_async()
            pending_shards.append((sh.device, sh.data))
        self._pending.append((spill, q0_i, arr, pending_shards, bool(delete)))

    def flush(self) -> None:
        if not self.has_pending:
            return
        try:
            self._flush_gpu_pending(async_strip_copy=False)
        finally:
            self._drain_copy_futs()

    def discard(self) -> None:
        items, self._pending = self._pending, []
        for _, _, arr, _, delete in items:
            if delete:
                _safe_delete(arr)
        strips, self._pending_strips = self._pending_strips, []
        for pkg in strips:
            _delete_subs(pkg[4])
        self._drain_copy_futs(suppress_err=True)

    def _shutdown_exec(self) -> None:
        ex, self._copy_exec = self._copy_exec, None
        if ex is not None:
            ex.shutdown(wait=True)

    def close(self, *, suppress_error: bool = False) -> None:
        try:
            self.discard() if suppress_error else self.flush()
        finally:
            self._disk_spills.clear()
            self._shutdown_exec()

    def __enter__(self) -> "AsyncQHostWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        disk_spills = list(self._disk_spills)
        self._disk_spills.clear()
        flush_err: BaseException | None = None
        first_agreed_err: BaseException | None = None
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
                local_err: BaseException | None = None
                if not getattr(ds, "closed", False):
                    try:
                        ds.flush(agree=False)
                    except BaseException as io_exc:  # noqa: BLE001
                        local_err = io_exc
                try:
                    _agree_disk_spill_io(
                        ds, "flush", context_error=active_err, extra_error=local_err, full_stage="q_disk_spill.flush",
                    )
                except BaseException as agreed_exc:  # noqa: BLE001
                    if first_agreed_err is None:
                        first_agreed_err = agreed_exc
            if exc_type is None:
                if flush_err is not None:
                    raise flush_err
                if first_agreed_err is not None:
                    raise first_agreed_err
        finally:
            self._shutdown_exec()
        return False


# ---------------------------------------------------------------------------
# Host heap trimming & spill release / accounting
# ---------------------------------------------------------------------------

_LIBC_MALLOC_INIT = False
_LIBC_MALLINFO2 = None
_LIBC_MALLOC_TRIM = None
_HOST_HEAP_TRIM_MIN_BYTES = 128 * 1024 * 1024


def _glibc_malloc_hooks():
    global _LIBC_MALLOC_INIT, _LIBC_MALLINFO2, _LIBC_MALLOC_TRIM
    if _LIBC_MALLOC_INIT:
        return (_LIBC_MALLINFO2, _LIBC_MALLOC_TRIM) if (_LIBC_MALLINFO2 and _LIBC_MALLOC_TRIM) else None
    _LIBC_MALLOC_INIT = True
    try:
        import ctypes
        import ctypes.util

        if not sys.platform.startswith("linux"):
            return None
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")

        class _Mallinfo2(ctypes.Structure):
            _fields_ = [(n, ctypes.c_size_t) for n in (
                "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]

        info, trim = libc.mallinfo2, libc.malloc_trim
        info.argtypes, info.restype = [], _Mallinfo2
        trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
        _LIBC_MALLINFO2, _LIBC_MALLOC_TRIM = info, trim
        return info, trim
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _maybe_trim_host_heap(freed_bytes: int) -> bool:
    threshold = _HOST_HEAP_TRIM_MIN_BYTES
    try:
        import runtime
        policy = getattr(runtime, "_MALLOC_TUNE", None)
        if isinstance(policy, dict):
            if policy.get("applied") is False:
                return False
            trim_mb = policy.get("trim_mb")
            if trim_mb is not None:
                if int(trim_mb) < 0:
                    return False
                threshold = max(_HOST_HEAP_TRIM_MIN_BYTES, int(trim_mb) * 1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    if int(freed_bytes) < threshold:
        return False
    hooks = _coll_attr("_glibc_malloc_hooks", _glibc_malloc_hooks)()
    if hooks is None:
        return False
    try:
        info, trim = hooks
        if int(info().fordblks) < threshold:
            return False
        trim(0)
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
        slot = spill.q_shards[q]
        if slot is not None:
            freed += sum(int(getattr(b, "nbytes", 0)) for b in slot.values())
            spill.q_shards[q] = None
    if freed >= _HOST_HEAP_TRIM_MIN_BYTES:
        _maybe_trim_host_heap(freed)


def q_host_spill_nbytes(spill: QHostSpill) -> int:
    if _coll_attr("is_disk_spill", is_disk_spill)(spill):
        return int(spill.nbytes_host)
    if not isinstance(spill, QHostSpill):
        return sum(
            int(b.nbytes)
            for q in range(int(spill.shape[0])) if spill.slot_valid(q)
            for b in spill.get_slot_host(q, agree=False).values()
        )
    return sum(int(b.nbytes) for slot in spill.q_shards if slot is not None for b in slot.values())


def _ordered_local_devices(sh, fallback_keys: list) -> list:
    assign = getattr(sh, "_addressable_device_assignment", None)
    if assign is not None:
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
        self.out = out
        self.pipeline = bool(pipeline)
        self._on_done = on_done
        self._delete_out_on_error = bool(delete_out_on_error)
        self._prev_devs: tuple = ()
        self._prev_stack: contextlib.ExitStack | None = None
        self._prev_done_tok: Any = None
        self.step: int = 0

    @property
    def ping(self) -> int:
        return self.step & 1

    def stage_contiguous_shards(
        self, local_devices: list, view_fn: Callable[[Any], Any], dtype, *,
        add_leading_axis: bool = False, stage_cache: dict | None = None, cache_tag: int = 0,
    ) -> tuple[list[tuple[Any, Any]], contextlib.ExitStack]:
        import numpy as np

        dt, stack, ping_base = np.dtype(dtype), contextlib.ExitStack(), self.ping * len(local_devices)
        local_pairs: list[tuple[Any, Any]] = []
        try:
            for dev_idx, dev in enumerate(local_devices):
                view = view_fn(dev)
                if view.flags.c_contiguous and view.dtype == dt:
                    stage = view[None, ...] if add_leading_axis else view
                else:
                    if stage_cache is not None:
                        key = (self.ping, dev, int(cache_tag), dt)
                        entry = stage_cache.get(key)
                        flat_buf = entry[0] if (entry is not None and entry[0].size >= view.size) else np.empty((int(view.size),), dtype=dt, order="C")
                        stage_cache[key] = (flat_buf,)
                        buf = flat_buf[:view.size].reshape(view.shape)
                    else:
                        buf = stack.enter_context(_checkout_reusable_stage_buf(view.shape, dt, slot=ping_base + dev_idx))
                    if view.size > 0:
                        if view.dtype == dt:
                            _parallel_copy_2d(buf[0], view[0]) if (view.ndim == 3 and view.shape[0] == 1) else _parallel_copy_2d(buf, view)
                        else:
                            np.copyto(buf, view)
                    stage = buf[None, ...] if add_leading_axis else buf
                local_pairs.append((dev, stage))
        except BaseException:
            stack.close()
            raise
        return local_pairs, stack

    def _retire_prev(self, *, sync: bool = True) -> None:
        import jax

        if self._prev_devs:
            if sync and self.out is not None:
                jax.block_until_ready(self.out)
            _safe_delete(*self._prev_devs)
            self._prev_devs = ()
        if self._prev_stack is not None:
            self._prev_stack.close()
            self._prev_stack = None
        if self._prev_done_tok is not None:
            tok, self._prev_done_tok = self._prev_done_tok, None
            if self._on_done is not None:
                self._on_done(tok)

    def submit(self, dev_arrays, update_fn: Callable, *, stage_stack: contextlib.ExitStack | None = None, done_token: Any = None):
        import jax

        devs = (dev_arrays,) if (isinstance(dev_arrays, jax.Array) or not isinstance(dev_arrays, (tuple, list))) else tuple(dev_arrays)
        try:
            if self.pipeline:
                self._retire_prev(sync=True)
                self.out = update_fn(self.out)
                self._prev_devs, self._prev_stack, self._prev_done_tok = devs, stage_stack, done_token
                devs, stage_stack = (), None
            else:
                self.out = update_fn(self.out)
                jax.block_until_ready(self.out)
                _safe_delete(*devs)
                devs = ()
                if stage_stack is not None:
                    stage_stack.close()
                    stage_stack = None
                if done_token is not None and self._on_done is not None:
                    self._on_done(done_token)
            self.step += 1
            return self.out
        except BaseException:
            _safe_delete(*devs)
            if stage_stack is not None:
                stage_stack.close()
            raise

    def stage_and_submit(
        self, local_devices: list, view_fn: Callable[[Any], Any], dtype, global_shape: tuple[int, ...], sharding,
        update_fn: Callable, *, add_leading_axis: bool = False, done_token: Any = None,
        stage_cache: dict | None = None, cache_tag: int = 0,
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
        _safe_delete(*self._prev_devs)
        self._prev_devs = ()
        if self._prev_stack is not None:
            self._prev_stack.close()
            self._prev_stack = None
        self._prev_done_tok = None
        if self._delete_out_on_error:
            _safe_delete(self.out)

    def __enter__(self) -> "_DoubleBufferedH2DPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.abort() if exc_type is not None else self._retire_prev(sync=True)


@contextlib.contextmanager
def _open_disk_strip_reader(spill, tasks, *, stage: str, dontneed: bool = True):
    """Synchronous double-buffered async POSIX strip reader with guaranteed drain & agreement."""
    kw = {} if dontneed else {"dontneed": False}
    state: list[Any] = [None, None]
    ctx_err: BaseException | None = None

    def _iter_strips():
        if not tasks:
            return
        _, q0, off0, sh0 = tasks[0]
        state[0] = spill.submit_read_strip(q0, off0, sh0, **kw)
        for idx, (meta, _q, _off, _sh) in enumerate(tasks):
            if idx + 1 < len(tasks):
                _, qn, offn, shn = tasks[idx + 1]
                state[1] = spill.submit_read_strip(qn, offn, shn, **kw)
            else:
                state[1] = None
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
                    rec = getattr(spill, "record_io_error", None)
                    if callable(rec):
                        rec(fin_exc)
        _agree_disk_spill_io(spill, stage, context_error=ctx_err, full_stage=stage)


_STREAM_RESTORE_ZEROS_CACHE: dict[tuple, Any] = {}
_STREAM_RESTORE_UPDATE_CACHE: dict[tuple, Any] = {}
_STREAM_RESTORE_STRIP_CACHE: dict[tuple, Any] = {}


def _stream_mesh_key(mesh) -> tuple:
    return (tuple(mesh.axis_names), tuple(int(v) for v in mesh.devices.shape), tuple(int(d.id) for d in mesh.devices.flat))


def _get_stream_restore_zeros_fn(mesh, shape_t: tuple[int, ...], j_dtype, sh):
    import jax
    import jax.numpy as jnp

    z_key = (_stream_mesh_key(mesh), shape_t, str(j_dtype), sh.spec)
    fn = _STREAM_RESTORE_ZEROS_CACHE.get(z_key)
    if fn is None:
        fn = jax.jit(lambda: jnp.zeros(shape_t, dtype=j_dtype), out_shardings=sh)
        _STREAM_RESTORE_ZEROS_CACHE[z_key] = fn
    return fn


def _get_stream_restore_q_fn(mesh, sh):
    import jax

    u_key = (_stream_mesh_key(mesh), sh.spec)
    fn = _STREAM_RESTORE_UPDATE_CACHE.get(u_key)
    if fn is None:
        fn = jax.jit(lambda dst, sl, qi: jax.lax.dynamic_update_slice_in_dim(dst, sl, qi, axis=0), donate_argnums=(0,), out_shardings=sh)
        _STREAM_RESTORE_UPDATE_CACHE[u_key] = fn
    return fn


def _get_stream_restore_axes_fn(mesh, sh, *, ndim: int, axes: tuple[int, ...]):
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as _P

    spec_raw, nd, ax_t = tuple(sh.spec), int(ndim), tuple(int(a) for a in axes)
    spec_full = _P(*(spec_raw + (None,) * max(0, nd - len(spec_raw))))
    key = (_stream_mesh_key(mesh), spec_raw, nd, ax_t)
    fn = _STREAM_RESTORE_STRIP_CACHE.get(key)
    if fn is None:
        ax_pos = {a: i for i, a in enumerate(ax_t)}

        @partial(shard_map, mesh=mesh, in_specs=(spec_full, spec_full, *(_P() for _ in ax_t)), out_specs=spec_full, check_vma=False)
        def _upd_strip(local_dst, local_strip, *offs):
            z = jnp.int32(0)
            return jax.lax.dynamic_update_slice(local_dst, local_strip, tuple(offs[ax_pos[a]] if a in ax_pos else z for a in range(nd)))

        fn = jax.jit(_upd_strip, donate_argnums=(0,), out_shardings=sh)
        _STREAM_RESTORE_STRIP_CACHE[key] = fn
    return fn


def _get_stream_restore_strip_fn(mesh, sh, *, ndim: int, q_axis: int, row_axis: int):
    return _get_stream_restore_axes_fn(mesh, sh, ndim=ndim, axes=(int(q_axis), int(row_axis)))


def _get_stream_restore_2d_strip_fn(mesh, sh, *, ndim: int, q_axis: int, row_axis: int, col_axis: int):
    return _get_stream_restore_axes_fn(mesh, sh, ndim=ndim, axes=(int(q_axis), int(row_axis), int(col_axis)))


def _stream_q_slice_to_device(
    spill, q0_i: int, q1_i: int, *, local_devices: list | None = None, consume: bool = False, agree: bool = False,
):
    """Unified strip-H2D engine streaming ``[q0_i:q1_i)`` onto device in bounded double-buffered strips."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    disk = _coll_attr("is_disk_spill", is_disk_spill)(spill)
    sh, mesh = spill.sharding, spill.sharding.mesh
    q0_slot = None if disk else spill.get_slot_host(q0_i, agree=False)
    if local_devices is None:
        local_devices = list(spill.local_devices) if disk else _ordered_local_devices(sh, list(q0_slot.keys()))
    nq_out = int(q1_i) - int(q0_i)
    shape_t = (nq_out, *tuple(int(s) for s in spill.shape[1:]))
    ndim, n_loc = len(shape_t), max(1, len(local_devices))
    chunk_cap = _live_pinned_burst_cap()
    if disk:
        local_shape, dt = tuple(int(s) for s in spill.local_shape), np.dtype(spill.dtype)
        eff_cap = min(chunk_cap, int(spill.max_stage_bytes))
        strip_cap = max(int(dt.itemsize), _double_buf_strip_cap(eff_cap) // n_loc)
        shard_1q_bytes, burst_1q_bytes = int(spill.dev_slot_bytes), int(spill.dev_slot_bytes) * n_loc
    else:
        sample = q0_slot[local_devices[0]]
        local_shape, dt = tuple(int(s) for s in sample.shape), np.dtype(sample.dtype)
        eff_cap, strip_cap = chunk_cap, _double_buf_strip_cap(chunk_cap)
        shard_1q_bytes = burst_1q_bytes = int(sample.nbytes)

    split_ax1: int | None = None
    split_ax2: int | None = None
    split_rows, split_pipe = 0, True
    if burst_1q_bytes > eff_cap and ndim >= 2:
        ax1 = next((a for a in range(1, ndim) if int(local_shape[a]) > 1), None)
        if ax1 is not None:
            loc_len, row_b = int(local_shape[ax1]), max(1, shard_1q_bytes // int(local_shape[ax1]))
            split_ax1 = ax1
            if disk:
                if row_b > eff_cap:
                    split_ax2 = next((a for a in range(ax1 + 1, ndim) if int(local_shape[a]) > 1), None)
                split_rows = max(1, min(loc_len, strip_cap // row_b))
            elif row_b <= strip_cap:
                split_rows, split_pipe = max(1, min(loc_len, strip_cap // row_b)), True
            elif row_b <= eff_cap:
                split_rows, split_pipe = max(1, min(loc_len, eff_cap // row_b)), False
            else:
                split_ax2 = (
                    next((a for a in range(ax1 + 1, ndim) if int(local_shape[a]) > 1 and max(1, row_b // int(local_shape[a])) <= eff_cap), None)
                    or next((a for a in range(ax1 + 1, ndim) if int(local_shape[a]) > 1), None)
                )
                split_rows, split_pipe = 1, False

    if split_ax1 is None and nq_out == 1:
        def _load_1q():
            slot = spill.get_slot_host(q0_i, agree=False)
            res = _put_local_device_shards(shape_t, sh, [(dev, slot[dev]) for dev in local_devices])
            if consume:
                jax.block_until_ready(res)
                spill.release_slot(q0_i)
            return res
        return _run_agreed_disk_read(spill, "stream_h2d", "q_disk_spill.stream_h2d", _load_1q) if (disk and agree) else _load_1q()

    out = _get_stream_restore_zeros_fn(mesh, shape_t, jnp.dtype(dt), sh)()
    rep = NamedSharding(mesh, _P())
    on_done = spill.release_slot if consume else None

    if split_ax1 is not None:
        if split_ax2 is None:
            ax_len = int(local_shape[split_ax1])
            af1 = _spec_axis_factor(mesh, sh.spec, split_ax1)
            row_b = max(1, shard_1q_bytes // ax_len)
            upd_fn = _get_stream_restore_strip_fn(mesh, sh, ndim=ndim, q_axis=0, row_axis=split_ax1)
            use_pipe = split_pipe
            strip_specs = [
                (
                    (dst_q, r0),
                    tuple(1 if a == 0 else (af1 * min(split_rows, ax_len - r0) if a == split_ax1 else shape_t[a]) for a in range(ndim)),
                    tuple(slice(r0, min(ax_len, r0 + split_rows)) if a == split_ax1 else slice(None) for a in range(ndim)),
                    src_q, r0 * row_b,
                    (*local_shape[:split_ax1], min(split_rows, ax_len - r0), *local_shape[split_ax1 + 1:]),
                    src_q if r0 + min(split_rows, ax_len - r0) >= ax_len else None,
                )
                for dst_q, src_q in enumerate(range(q0_i, q1_i))
                for r0 in range(0, ax_len, split_rows)
            ]
        else:
            o_len, i_len = int(local_shape[split_ax1]), int(local_shape[split_ax2])
            o_b = max(1, shard_1q_bytes // o_len)
            i_b = max(1, o_b // i_len)
            s_rows = max(1, min(i_len, strip_cap // i_b))
            use_pipe = (s_rows * i_b) <= strip_cap
            af1, af2 = _spec_axis_factor(mesh, sh.spec, split_ax1), _spec_axis_factor(mesh, sh.spec, split_ax2)
            upd_fn = _get_stream_restore_2d_strip_fn(mesh, sh, ndim=ndim, q_axis=0, row_axis=split_ax1, col_axis=split_ax2)
            strip_specs = [
                (
                    (dst_q, o0, r0),
                    tuple(1 if a == 0 else (af1 if a == split_ax1 else (af2 * min(s_rows, i_len - r0) if a == split_ax2 else shape_t[a])) for a in range(ndim)),
                    tuple(slice(o0, o0 + 1) if a == split_ax1 else (slice(r0, min(i_len, r0 + s_rows)) if a == split_ax2 else slice(None)) for a in range(ndim)),
                    src_q, o0 * o_b + r0 * i_b,
                    tuple(1 if a == split_ax1 else (min(s_rows, i_len - r0) if a == split_ax2 else local_shape[a]) for a in range(ndim)),
                    src_q if (o0 + 1 >= o_len and r0 + min(s_rows, i_len - r0) >= i_len) else None,
                )
                for dst_q, src_q in enumerate(range(q0_i, q1_i))
                for o0 in range(o_len)
                for r0 in range(0, i_len, s_rows)
            ]

        with _DoubleBufferedH2DPipeline(out, pipeline=use_pipe, on_done=on_done) as pipe:
            if disk:
                tasks = [((offs, gshape, done_tok), src_q, boff, lshape) for offs, gshape, _sl, src_q, boff, lshape, done_tok in strip_specs]
                with _open_disk_strip_reader(spill, tasks, stage="q_disk_spill.stream_h2d") as strips:
                    for (offs, gshape, done_tok), buf_map in strips:
                        o_devs = tuple(_device_put_cached(np.int32(v), rep) for v in offs)
                        s_dev = _put_local_device_shards(gshape, sh, [(dev, buf_map[dev]) for dev in local_devices])
                        pipe.submit(s_dev, lambda dst, _s=s_dev, _o=o_devs: upd_fn(dst, _s, *_o), done_token=done_tok)
            else:
                slot_cache: dict[int, Any] = {}
                for offs, gshape, sl_tup, src_q, _boff, _lshape, done_tok in strip_specs:
                    if src_q not in slot_cache:
                        slot_cache = {src_q: spill.get_slot_host(src_q, agree=False)}
                    slot = slot_cache[src_q]
                    o_devs = tuple(_device_put_cached(np.int32(v), rep) for v in offs)
                    pipe.stage_and_submit(
                        local_devices, lambda dev, _s=slot, _sl=sl_tup: _s[dev][_sl], dt, gshape, sh,
                        lambda dst, st, _o=o_devs: upd_fn(dst, st, *_o), done_token=done_tok,
                    )
            return pipe.out

    upd_fn = _get_stream_restore_q_fn(mesh, sh)
    q1_shape = (1, *shape_t[1:])
    whole_pipe = (not disk) and (shard_1q_bytes <= strip_cap)
    with _DoubleBufferedH2DPipeline(out, pipeline=whole_pipe, on_done=on_done) as pipe:
        def _loop_whole():
            for dst_q, (src_q, (slot,)) in enumerate(
                iter_q_spill_slots(spill, q_indices=range(q0_i, q1_i), flush_in=False, agree=False)
            ):
                q_dev = _device_put_cached(np.int32(dst_q), rep)
                sl = _put_local_device_shards(q1_shape, sh, [(dev, slot[dev]) for dev in local_devices])
                del slot
                pipe.submit(sl, lambda dst, _s=sl, _q=q_dev: upd_fn(dst, _s, _q), done_token=src_q)
        if disk and agree:
            _run_agreed_disk_read(spill, "stream_h2d", "q_disk_spill.stream_h2d", _loop_whole)
        else:
            _loop_whole()
        return pipe.out


def _stream_q_disk_slice_to_device(spill, q0_i: int, q1_i: int, *, consume: bool = False):
    return _stream_q_slice_to_device(spill, q0_i, q1_i, consume=consume)


def _concat_q_slots(spill, q0: int, q1: int, local_devices: list, local_tail: tuple[int, ...], dt, *, consume: bool = False):
    import numpy as np

    cats = {dev: np.empty((q1 - q0, *local_tail), dtype=dt, order="C") for dev in local_devices}
    for idx_q, (src_q, (slot,)) in enumerate(
        iter_q_spill_slots(spill, q_indices=range(q0, q1), flush_in=False, agree=False)
    ):
        for dev in local_devices:
            _parallel_copy_2d(cats[dev][idx_q:idx_q + 1], slot[dev])
        if consume:
            spill.release_slot(src_q)
    return [(dev, cats[dev]) for dev in local_devices]


def slice_host_spill(spill: "HostSpill | QHostSpill", q0: int, q1: int, *, agree: bool = False):
    """Restore only ``[q0:q1]`` along axis 0 onto ``spill.sharding`` (zero per-q collectives unless ``agree=True``)."""
    import jax
    import numpy as np

    _assert_leading_q_unsharded(spill.sharding)
    q0_i, q1_i = int(q0), int(q1)
    if q0_i < 0 or q1_i <= q0_i or q1_i > spill.shape[0]:
        raise IndexError(f"slice_host_spill [{q0_i}:{q1_i}) invalid for nq={spill.shape[0]}")
    out_shape = (q1_i - q0_i, *spill.shape[1:])
    is_cpu_devs, cap = _coll_attr("_is_cpu_devices", _is_cpu_devices), _live_pinned_burst_cap()

    if is_q_spill(spill):
        disk, sh = _coll_attr("is_disk_spill", is_disk_spill)(spill), spill.sharding
        if not disk:
            for q in range(q0_i, q1_i):
                if not spill.slot_valid(q):
                    raise RuntimeError(f"QHostSpill slot q={q} is unallocated or was already released")
            q0_slot = spill.get_slot_host(q0_i, agree=False)
            local_devices = _ordered_local_devices(sh, list(q0_slot.keys()))
            sample = q0_slot[local_devices[0]]
            local_tail, dt, eff_cap = tuple(int(s) for s in sample.shape[1:]), sample.dtype, cap
            total_bytes = (q1_i - q0_i) * int(sample.nbytes)
        else:
            local_devices = list(spill.local_devices)
            local_tail, dt = tuple(int(s) for s in spill.local_shape[1:]), spill.dtype
            eff_cap = min(cap, int(spill.max_stage_bytes))
            total_bytes = (q1_i - q0_i) * int(spill.dev_slot_bytes) * max(1, len(local_devices))
        mesh = getattr(sh, "mesh", None)
        if mesh is not None and not is_cpu_devs(local_devices) and total_bytes > eff_cap and ((q1_i - q0_i) > 1 or len(out_shape) >= 2):
            return _stream_q_slice_to_device(spill, q0_i, q1_i, local_devices=local_devices, consume=False, agree=agree)

        def _load_slice():
            pairs = (
                [(dev, spill.get_slot_host(q0_i, agree=False)[dev]) for dev in local_devices]
                if q1_i - q0_i == 1
                else _concat_q_slots(spill, q0_i, q1_i, local_devices, local_tail, dt)
            )
            return _put_local_device_shards(out_shape, sh, pairs)

        return _run_agreed_disk_read(spill, "slice", "q_disk_spill.slice", _load_slice) if (disk and agree) else _load_slice()

    if isinstance(spill, HostSpill):
        if spill.shards and all(not isinstance(buf, jax.Array) for _, buf in spill.shards):
            sh, mesh = spill.sharding, getattr(spill.sharding, "mesh", None)
            shard_by_dev = dict(spill.shards)
            local_devices = _ordered_local_devices(sh, [d for d, _ in spill.shards])
            if mesh is not None and not is_cpu_devs(local_devices):
                sample_1q = np.asarray(shard_by_dev[local_devices[0]][q0_i:q0_i + 1])
                if (q1_i - q0_i) * int(sample_1q.nbytes) > cap and ((q1_i - q0_i) > 1 or len(out_shape) >= 2):
                    tmp = QHostSpill(
                        out_shape, np.dtype(sample_1q.dtype), sh,
                        [{d: np.asarray(shard_by_dev[d])[q:q + 1] for d in local_devices} for q in range(q0_i, q1_i)],
                    )
                    return _stream_q_slice_to_device(tmp, 0, q1_i - q0_i, local_devices=local_devices, consume=False)
        local_pairs, fresh_devs = [], []
        try:
            for dev, buf in spill.shards:
                if isinstance(buf, jax.Array):
                    piece = buf.copy() if (q0_i == 0 and q1_i == int(buf.shape[0])) else buf[q0_i:q1_i]
                    fresh_devs.append(piece)
                    local_pairs.append((dev, piece))
                else:
                    local_pairs.append((dev, buf[q0_i:q1_i]))
            return _put_local_device_shards(out_shape, spill.sharding, local_pairs)
        except BaseException:
            _safe_delete(*fresh_devs)
            raise

    raise TypeError(f"Expected HostSpill or QHostSpill, got {type(spill).__name__}")


def _restore_q_host_spill_direct(spill: QHostSpill, *, consume: bool = False):
    import jax

    nq = int(spill.shape[0])
    q0_slot = spill.get_slot_host(0, agree=False)
    local_devices = _ordered_local_devices(spill.sharding, list(q0_slot.keys()))
    is_cpu = _coll_attr("_is_cpu_devices", _is_cpu_devices)(local_devices)
    pairs = (
        [(dev, q0_slot[dev]) for dev in local_devices]
        if nq == 1
        else _concat_q_slots(spill, 0, nq, local_devices, tuple(int(s) for s in q0_slot[local_devices[0]].shape[1:]),
                             q0_slot[local_devices[0]].dtype, consume=consume)
    )
    out = _put_local_device_shards(spill.shape, spill.sharding, pairs)
    if not is_cpu:
        jax.block_until_ready(out)
    if consume and nq == 1:
        spill.release_slot(0)
    return out


def _restore_q_region_to_device(spill, *, streaming: bool, consume: bool):
    """Unified restore engine for ``restore_q_host_spill`` & ``restore_q_host_spill_streaming``."""
    import jax

    _assert_leading_q_unsharded(spill.sharding)
    nq = int(spill.shape[0])
    if nq == 0:
        raise ValueError("Cannot restore an empty QHostSpill (nq == 0)")
    disk = _coll_attr("is_disk_spill", is_disk_spill)(spill)
    mesh = getattr(spill.sharding, "mesh", None)
    is_cpu_devs, cap = _coll_attr("_is_cpu_devices", _is_cpu_devices), _live_pinned_burst_cap()

    if disk:
        local_devices = list(spill.local_devices)
        is_cpu = is_cpu_devs(local_devices)
        eff_cap = min(cap, int(spill.max_stage_bytes))
        use_stream = streaming or (mesh is not None and not is_cpu and (nq > 1 or int(spill.dev_slot_bytes) * max(1, len(local_devices)) > eff_cap))
        if (not streaming) and use_stream:
            return _coll_attr("restore_q_host_spill_streaming", restore_q_host_spill_streaming)(spill, consume=consume)
        out, err = None, None
        used_stream = bool(streaming and mesh is not None and not is_cpu)
        try:
            if used_stream:
                out = _stream_q_slice_to_device(
                    spill, 0, nq, local_devices=local_devices, consume=consume, agree=(not consume),
                )
            else:
                out = _coll_attr("slice_host_spill", slice_host_spill)(spill, 0, nq)
                if not is_cpu:
                    jax.block_until_ready(out)
        except BaseException as exc:  # noqa: BLE001
            err = exc
            _safe_delete(out)
            raise
        finally:
            if consume:
                try:
                    _close_disk_spill(spill, context_error=err, suppress_error=False, agree=True)
                except BaseException:
                    _safe_delete(out)
                    raise
            elif not used_stream:
                try:
                    _agree_disk_spill_io(spill, "restore", context_error=err, full_stage="q_disk_spill.restore")
                except BaseException:
                    _safe_delete(out)
                    raise
        return out

    for q in range(nq):
        if not spill.slot_valid(q):
            raise RuntimeError(f"QHostSpill slot q={q} is unallocated or was already released")
    q0_slot = spill.get_slot_host(0, agree=False)
    local_devices = _ordered_local_devices(spill.sharding, list(q0_slot.keys()))
    is_cpu = is_cpu_devs(local_devices)
    burst_1q = int(q0_slot[local_devices[0]].nbytes)
    if not streaming:
        if mesh is not None and not is_cpu and (nq > 1 or burst_1q > cap):
            return _coll_attr("restore_q_host_spill_streaming", restore_q_host_spill_streaming)(spill, consume=consume)
        return _restore_q_host_spill_direct(spill, consume=consume)
    if mesh is None or is_cpu:
        return _restore_q_host_spill_direct(spill, consume=consume)
    if nq == 1 and burst_1q <= cap:
        out = _coll_attr("slice_host_spill", slice_host_spill)(spill, 0, 1)
        jax.block_until_ready(out)
        if consume:
            _coll_attr("release_q_slice", release_q_slice)(spill, 0, 1)
        return out
    return _stream_q_slice_to_device(spill, 0, nq, local_devices=local_devices, consume=consume)


def restore_q_host_spill(spill: QHostSpill, *, consume: bool = False):
    return _restore_q_region_to_device(spill, streaming=False, consume=consume)


def restore_q_host_spill_streaming(spill: QHostSpill, *, consume: bool = False):
    return _restore_q_region_to_device(spill, streaming=True, consume=consume)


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
        if _coll_attr("is_disk_spill", is_disk_spill)(obj):
            local_devices = list(obj.local_devices)
        else:
            local_devices = (
                list(obj.get_slot_host(0, agree=False).keys())
                if (int(obj.shape[0]) > 0 and obj.slot_valid(0))
                else list(getattr(obj.sharding, "addressable_devices", ()))
            )
        if local_devices and not _coll_attr("_is_cpu_devices", _is_cpu_devices)(local_devices):
            return _coll_attr("restore_q_host_spill_streaming", restore_q_host_spill_streaming)(obj, consume=consume)
        return _coll_attr("restore_q_host_spill", restore_q_host_spill)(obj, consume=consume)
    if isinstance(obj, HostSpill):
        return _coll_attr("restore_from_host", restore_from_host)(obj, consume=consume)
    return obj


def release_host_spill(obj) -> None:
    if obj is None:
        return
    if _coll_attr("is_disk_spill", is_disk_spill)(obj):
        _close_disk_spill(obj, suppress_error=True, agree=False)
        return
    if isinstance(obj, QHostSpill):
        _coll_attr("release_q_slice", release_q_slice)(obj, 0, int(obj.shape[0]))
        return
    if isinstance(obj, QSpillBase):
        obj.delete()
        return
    if isinstance(obj, HostSpill):
        freed = sum(int(getattr(b, "nbytes", 0)) for b in (obj.shards.values() if isinstance(obj.shards, dict) else (b for _, b in obj.shards)))
        obj.release()
        if freed >= _HOST_HEAP_TRIM_MIN_BYTES:
            _maybe_trim_host_heap(freed)
        return
    import jax
    if isinstance(obj, jax.Array) and not isinstance(obj, jax.core.Tracer) and not obj.is_deleted():
        obj.delete()


# ---------------------------------------------------------------------------
# 4D Subtile Streaming (H2D)
# ---------------------------------------------------------------------------

def stream_q_host_row_slab_4d(spill: QHostSpill, slab_start: int, slab_rows: int, sharding_4d, *, consume: bool = False):
    nq = int(spill.shape[0])
    if _coll_attr("is_disk_spill", is_disk_spill)(spill):
        if nq == 0 or spill.closed or len(spill.local_shape) != 3:
            raise RuntimeError("MemoryPoleSource.read_row_slab: QDiskSpill is empty, closed, or non-3D")
        local_cols = int(spill.local_shape[2])
    else:
        if nq == 0 or not spill.slot_valid(0):
            raise RuntimeError("MemoryPoleSource.read_row_slab: QHostSpill is empty or released")
        local_cols = int(next(iter(spill.get_slot_host(0, agree=False).values())).shape[2])
    return stream_q_host_subtile_4d(spill, int(slab_start), int(slab_rows), 0, local_cols, sharding_4d, consume=bool(consume))


@functools.lru_cache(maxsize=32)
def _get_unmeshed_stream_zeros_fn(global_shape: tuple[int, ...], j_dtype, sharding_4d):
    import jax
    import jax.numpy as jnp

    return jax.jit(lambda: jnp.zeros(global_shape, dtype=j_dtype), out_shardings=sharding_4d)


@functools.lru_cache(maxsize=32)
def _get_unmeshed_stream_upd_4d_fn(sharding_4d):
    import jax
    import jax.numpy as jnp

    return jax.jit(
        lambda dst, st, qi, ri, ci: jax.lax.dynamic_update_slice(dst, st, (jnp.int32(0), qi, ri, ci)),
        donate_argnums=(0,), out_shardings=sharding_4d,
    )


def stream_q_host_subtile_4d(spill: QHostSpill, rs: int, S_mu: int, cs: int, S_nu: int, sharding_4d, *, consume: bool = False):
    """Stream local 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from a 3D spill into 4D."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    _assert_leading_q_unsharded(spill.sharding)
    disk = _coll_attr("is_disk_spill", is_disk_spill)(spill)
    is_cpu_devs = _coll_attr("_is_cpu_devices", _is_cpu_devices)
    nq = int(spill.shape[0])
    if disk:
        if nq == 0 or spill.closed or len(spill.local_shape) != 3:
            raise RuntimeError("stream_q_host_subtile_4d: QDiskSpill is empty, closed, or non-3D")
        local_devices = _ordered_local_devices(sharding_4d, list(spill.local_devices))
        rows_tot, cols_tot, dt = int(spill.local_shape[1]), int(spill.local_shape[2]), np.dtype(spill.dtype)
    else:
        if nq == 0 or not spill.slot_valid(0):
            raise RuntimeError("stream_q_host_subtile_4d: QHostSpill is empty or released")
        for q in range(nq):
            if not spill.slot_valid(q):
                raise RuntimeError(f"stream_q_host_subtile_4d: q={q} was already released from QHostSpill")
        q0_slot = spill.get_slot_host(0, agree=False)
        local_devices = _ordered_local_devices(sharding_4d, list(q0_slot.keys()))
        s0 = q0_slot[local_devices[0]]
        rows_tot, cols_tot, dt = int(s0.shape[1]), int(s0.shape[2]), np.dtype(s0.dtype)

    r0, sm, c0, sn = int(rs), int(S_mu), int(cs), int(S_nu)
    r1, c1 = r0 + sm, c0 + sn
    if r0 < 0 or sm < 0 or r1 > rows_tot:
        raise IndexError(f"stream_q_host_subtile_4d rows [{r0}:{r1}) out of bounds for local_rows={rows_tot}")
    if c0 < 0 or sn < 0 or c1 > cols_tot:
        raise IndexError(f"stream_q_host_subtile_4d cols [{c0}:{c1}) out of bounds for local_cols={cols_tot}")

    mesh = getattr(sharding_4d, "mesh", None)
    px = _spec_axis_factor(mesh, sharding_4d.spec, 2) if mesh is not None else 1
    py = _spec_axis_factor(mesh, sharding_4d.spec, 3) if mesh is not None else 1
    global_shape = (1, nq, px * sm, py * sn)
    itemsize, n_loc = int(dt.itemsize), max(1, len(local_devices))
    chunk_cap = _live_pinned_burst_cap()
    eff_cap = min(chunk_cap, int(spill.max_stage_bytes)) if disk else chunk_cap
    subtile_total_bytes = nq * sm * sn * itemsize * (n_loc if disk else 1)

    if sm == 0 or sn == 0:
        if mesh is not None:
            out = _get_stream_restore_zeros_fn(mesh, global_shape, jnp.dtype(dt), sharding_4d)()
            jax.block_until_ready(out)
        else:
            out = _coll_attr("restore_from_host", restore_from_host)(
                HostSpill(global_shape, sharding_4d, [(d, np.empty((1, nq, sm, sn), dtype=dt, order="C")) for d in local_devices])
            )
        if disk:
            _agree_disk_spill_io(spill, "subtile_4d", full_stage="q_disk_spill.subtile_4d")
            if consume:
                _close_disk_spill(spill, suppress_error=False, agree=True)
        elif consume:
            _coll_attr("release_q_slice", release_q_slice)(spill, 0, nq)
        return out

    if disk:
        full_row_b = max(1, cols_tot * itemsize)
        dev_strip_cap = max(itemsize, _double_buf_strip_cap(eff_cap) // n_loc)
        read_rows = max(1, min(max(1, sm), dev_strip_cap // full_row_b))
        strip_dontneed = bool(c0 == 0 and c1 == cols_tot)
        disk_tasks = [
            ((q, rr, min(read_rows, sm - rr)), q, (r0 + rr) * full_row_b, (1, min(read_rows, sm - rr), cols_tot))
            for q in range(nq) for rr in range(0, sm, read_rows)
        ]

    # Respect subtile_total_bytes <= eff_cap for BOTH disk=True and disk=False even when mesh is None.
    use_cpu_fast = (mesh is None or is_cpu_devs(local_devices)) and subtile_total_bytes <= eff_cap
    out, disk_err = None, None
    try:
        if use_cpu_fast:
            cats = {dev: np.empty((1, nq, sm, sn), dtype=dt, order="C") for dev in local_devices}
            if disk:
                with _open_disk_strip_reader(spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=strip_dontneed) as strips:
                    for (q, rr, h), buf_map in strips:
                        for dev in local_devices:
                            _parallel_copy_2d(cats[dev][0, q, rr : rr + h, :], buf_map[dev][0, :, c0:c1])
                        if consume and (rr + h) >= sm:
                            spill.release_slot(q)
            else:
                if nq > 1 and consume and len(local_devices) == 1:
                    _advise_hugepage(cats[local_devices[0]])
                for q in range(nq):
                    slot = spill.get_slot_host(q, agree=False)
                    for dev in local_devices:
                        _parallel_copy_2d(cats[dev][0, q], slot[dev][0, r0:r1, c0:c1])
                    if consume:
                        spill.release_slot(q)
            out = _coll_attr("restore_from_host", restore_from_host)(
                HostSpill(global_shape, sharding_4d, [(dev, cats[dev]) for dev in local_devices])
            )
            return out

        j_dtype = jnp.dtype(dt)
        if mesh is not None:
            out = _get_stream_restore_zeros_fn(mesh, global_shape, j_dtype, sharding_4d)()
            upd_4d_fn = _get_stream_restore_2d_strip_fn(mesh, sharding_4d, ndim=4, q_axis=1, row_axis=2, col_axis=3)
            rep = NamedSharding(mesh, _P())
            _put_idx = lambda v: _device_put_cached(np.int32(v), rep)
        else:
            out = _get_unmeshed_stream_zeros_fn(global_shape, j_dtype, sharding_4d)()
            upd_4d_fn = _get_unmeshed_stream_upd_4d_fn(sharding_4d)
            _idx_dev = local_devices[0]
            _put_idx = lambda v: jax.device_put(np.int32(v), _idx_dev)

        def _submit_row_strip(pipe, q: int, rr: int, h: int, buf_map, r_sl, strip_cols: int) -> None:
            q_dev, r_dev, is_last_r = _put_idx(q), _put_idx(rr), (rr + h >= sm)
            for cr in range(0, sn, strip_cols):
                w = min(strip_cols, sn - cr)
                c_dev = _put_idx(cr)
                pipe.stage_and_submit(
                    local_devices, lambda d, _bm=buf_map, _rs=r_sl, _a=c0 + cr, _b=c0 + cr + w: _bm[d][:, _rs, _a:_b],
                    dt, (1, 1, px * h, py * w), sharding_4d,
                    lambda dst, st, _q=q_dev, _r=r_dev, _c=c_dev: upd_4d_fn(dst, st, _q, _r, _c),
                    add_leading_axis=True, done_token=(q if (is_last_r and cr + w >= sn) else None),
                )

        on_done = spill.release_slot if consume else None
        with _DoubleBufferedH2DPipeline(out, pipeline=True, on_done=on_done) as pipe:
            if disk:
                col_chunk = max(1, min(sn, dev_strip_cap // max(1, itemsize)))
                with _open_disk_strip_reader(spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=strip_dontneed) as strips:
                    for (q, rr, h), buf_map in strips:
                        _submit_row_strip(pipe, q, rr, h, buf_map, slice(None), sn if (h * sn * itemsize <= dev_strip_cap) else col_chunk)
            else:
                s_rows, s_cols = _plan_2d_subtile_strips(sm, sn, itemsize, _double_buf_strip_cap(chunk_cap))
                for q in range(nq):
                    slot = spill.get_slot_host(q, agree=False)
                    for rr in range(0, sm, s_rows):
                        h = min(s_rows, sm - rr)
                        _submit_row_strip(pipe, q, rr, h, slot, slice(r0 + rr, r0 + rr + h), s_cols)
            out = pipe.out
        return out
    except BaseException as exc:  # noqa: BLE001
        disk_err = exc
        _safe_delete(out)
        raise
    finally:
        if disk and consume:
            try:
                _close_disk_spill(spill, context_error=disk_err, suppress_error=False, agree=True)
            except BaseException:
                _safe_delete(out)
                raise


_EXPORTED_NAMES = (
    "HostSpill", "QSpillBase", "QHostSpill", "_HostSpillQView", "QDiskSpillRowView", "AsyncQHostWriter",
    "_DoubleBufferedH2DPipeline", "_H2D_CHUNK_BYTES", "PINNED_BURST_FLUSH_BYTES", "_HUGEPAGE_MIN_BYTES",
    "_REUSABLE_STAGE_BUF", "_REUSABLE_STAGE_CHECKED_OUT", "_is_cpu_array", "_is_cpu_devices", "_pinned_burst_cap",
    "_double_buf_strip_cap", "prefetch_small_shards_to_host_async", "_advise_hugepage", "_shutdown_host_copy_pool",
    "clear_collectives_staging_cache", "_checkout_reusable_stage_buf", "_host_copy_workers", "_get_host_copy_pool",
    "_host_pool_map", "_contiguous_col_runs", "_parallel_copy_2d", "_parallel_add_2d", "_choose_strip_axis",
    "_strip_schedule", "_plan_d2h_strips", "_plan_2d_subtile_strips", "_slice_d2h_strip", "_dynamic_slice_dim",
    "_dynamic_slice_1q", "_dynamic_slice_subtile_3d", "_dynamic_slice_nd_strip", "_get_single_dev_update_dim_fn",
    "_alloc_single_dev_zeros", "_spill_shard_strip_chunked", "_restore_shard_strip_chunked", "_spec_axis_factor",
    "_assert_leading_q_unsharded", "_ordered_local_devices", "spill_to_host", "restore_from_host",
    "disk_q_spill_policy", "tier_pin_policy", "should_use_disk_q_spill", "is_disk_spill", "is_q_spill",
    "is_host_spill", "allocate_q_disk_spill", "spill_to_q_disk", "as_q_spill_view", "view_q_spill_rows",
    "_verified_local_nvme_dir", "_prefer_verified_local_nvme", "resolve_scratch_dir", "can_stream_host_disjoint",
    "iter_q_spill_slots", "_store_writable_q_shard", "_validate_q_host_write", "allocate_q_host_spill",
    "spill_to_q_host", "_stream_disk_nd_slot", "write_q_host_slice", "write_q_host_subtile", "_glibc_malloc_hooks",
    "_maybe_trim_host_heap", "release_q_slice", "q_host_spill_nbytes", "release_host_spill",
    "_open_disk_strip_reader", "_stream_mesh_key", "_get_stream_restore_zeros_fn", "_get_stream_restore_q_fn",
    "_get_stream_restore_axes_fn", "_get_stream_restore_strip_fn", "_get_stream_restore_2d_strip_fn",
    "_get_unmeshed_stream_zeros_fn", "_get_unmeshed_stream_upd_4d_fn", "_stream_q_slice_to_device",
    "_stream_q_disk_slice_to_device", "slice_host_spill", "_restore_q_host_spill_direct",
    "_restore_q_region_to_device", "restore_q_host_spill", "restore_q_host_spill_streaming", "ensure_q_host_spill",
    "restore_any_host_spill", "stream_q_host_row_slab_4d", "stream_q_host_subtile_4d",
)
for _nm in _EXPORTED_NAMES:
    _ORIG_EXPORTS[_nm] = globals()[_nm]
