"""Rank-local async POSIX disk spill containers (:class:`QDiskSpill` and :class:`ZDiskSpill`).

THIS MODULE IS STRICTLY INTERNAL TO ``src/file_io/`` (L3 substrate). Drivers and
services access :class:`QDiskSpill` and :class:`ZDiskSpill` through
:mod:`file_io.slab_io` or :mod:`common.collectives` / :mod:`common.q_store`.

Both containers are built directly on :class:`file_io._rank_local_scratch.RankLocalScratchFile`
and :class:`RankLocalScratchMixin`, inheriting all 7 rank-local survival invariants
(Lustre striping + tmpfs/DVS guards, ``unlink_on_open=True`` default + GC finalizer,
trailing ``sync_file_range + DONTNEED`` page-cache eviction, bounded ``WILLNEED``,
shared bounded I/O pools, range-tracked reads & writes, and sticky ``agree_io_error``).
"""
from __future__ import annotations

import math
import sys
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Sequence

import jax
import numpy as np

from . import _rank_local_scratch as _rls
from ._rank_local_scratch import (
    CollectiveIOGuard,
    RankLocalScratchFile,
    RankLocalScratchMixin,
    SerialLane,
    _ALIGN_BYTES as _QSPILL_ALIGN_BYTES,
    _DEFAULT_STAGE_BYTES as _DEFAULT_QSPILL_STAGE_BYTES,
    _DEFAULT_STRIPE_BYTES,
    _ORIG_BASE_PREAD_EXACT as _dispatch_pread_exact,
    _ORIG_BASE_PWRITE_EXACT as _dispatch_pwrite_exact,
    _ORIG_PREAD_EXACT as _pread_exact,
    _ORIG_PREAD_PARALLEL as _pread_parallel,
    _ORIG_PWRITE_EXACT as _pwrite_exact,
    _ORIG_PWRITE_PARALLEL as _pwrite_parallel,
    _get_shared_stripe_pool,
    _is_native_byteorder,
    align_bytes as _qspill_align,
    fadvise_dontneed as _qspill_fadvise_dontneed,
    fadvise_willneed as _qspill_fadvise_willneed,
)
from .commit_state import prestripe_new_file

# ---------------------------------------------------------------------------
# QDiskSpill constants, helpers, and pure-POSIX workers
# ---------------------------------------------------------------------------

_DEFAULT_QSPILL_STRIP_BYTES = 256 * 1024 * 1024  # 256 MiB double-buffered strip
_QSPILL_RMW_STRIP_BYTES = 64 * 1024 * 1024       # 64 MiB contiguous strip cap for scattered/box RMW
_DIAG_CLUSTER_GAP_BYTES = 256 * 1024             # 256 KiB sparse gap threshold for diag clustering
_DIAG_CLUSTER_MAX_BYTES = 16 * 1024 * 1024       # 16 MiB max contiguous cluster for sparse diag I/O

_DEFAULT_ZSPILL_COALESCE_BYTES = 256 * 1024 * 1024  # 256 MiB base 1-q k_gt coalesce cap
_MAX_ZSPILL_COALESCE_BYTES = 1024 * 1024 * 1024     # 1 GiB max 1-q k_gt coalesce cap
_ZSPILL_SUBSTRIPE_ATOM_BYTES = 8 * 1024 * 1024      # 8 MiB sub-stripe atom threshold

_ORIG_DEFAULT_STRIPE_BYTES = int(_DEFAULT_STRIPE_BYTES)
_ORIG_DEFAULT_ZSPILL_COALESCE_BYTES = int(_DEFAULT_ZSPILL_COALESCE_BYTES)
_ORIG_MAX_ZSPILL_COALESCE_BYTES = int(_MAX_ZSPILL_COALESCE_BYTES)
_ORIG_ZSPILL_SUBSTRIPE_ATOM_BYTES = int(_ZSPILL_SUBSTRIPE_ATOM_BYTES)


def _effective_int_const(name: str, local_val: int, orig_val: int) -> int:
    """Resolve an integer tuning constant, honoring monkeypatches on ``_disk_spill`` or ``_slab_io_contig``."""
    lv = int(local_val)
    if lv != orig_val:
        return lv
    sic = sys.modules.get("file_io._slab_io_contig")
    if sic is not None:
        sv = getattr(sic, name, None)
        if sv is not None and int(sv) != orig_val:
            return int(sv)
    return lv


def _scratch_pwrite_par(
    fd: int,
    buf,
    off: int,
    nb: int,
    pool: ThreadPoolExecutor | None,
    scratch: RankLocalScratchFile | None,
) -> None:
    if scratch is not None:
        scratch._pwrite_direct_aware(fd, buf, off, nb, stripe_pool=pool, evict=False)
    else:
        _rls._dispatch_pwrite_parallel(fd, buf, off, nb, stripe_pool=pool)


def _scratch_pread_par(
    fd: int,
    buf,
    off: int,
    nb: int,
    pool: ThreadPoolExecutor | None,
    scratch: RankLocalScratchFile | None,
) -> None:
    if scratch is not None:
        scratch._pread_direct_aware(fd, buf, off, nb, stripe_pool=pool)
    else:
        _rls._dispatch_pread_parallel(fd, buf, off, nb, stripe_pool=pool)


def _qspill_write_box_worker(
    fd: int,
    base_off: int,
    arr_2d: np.ndarray,
    nr_tot: int,
    nc_tot: int,
    r0: int,
    c0: int,
    itemsize: int,
    stripe_pool: ThreadPoolExecutor | None,
    *,
    scratch: RankLocalScratchFile | None = None,
) -> None:
    """Pure-POSIX worker writing a 2D ``(h, w)`` sub-block inside a ``(nr_tot, nc_tot)`` slot."""
    h, w = int(arr_2d.shape[0]), int(arr_2d.shape[1])
    if h <= 0 or w <= 0:
        return
    if c0 == 0 and w == nc_tot:
        arr_c = arr_2d if arr_2d.flags.c_contiguous else np.ascontiguousarray(arr_2d)
        off = int(base_off) + int(r0) * int(nc_tot) * int(itemsize)
        _scratch_pwrite_par(fd, arr_c, off, h * w * int(itemsize), stripe_pool, scratch)
        return
    row_stride = int(nc_tot) * int(itemsize)
    col_off = int(c0) * int(itemsize)
    row_bytes = w * int(itemsize)
    if h > 16 and row_bytes < 1024 * 1024 and row_stride <= _QSPILL_RMW_STRIP_BYTES:
        s_rows = max(1, min(h, _QSPILL_RMW_STRIP_BYTES // max(1, row_stride)))
        buf = np.empty((s_rows, int(nc_tot)), dtype=arr_2d.dtype, order="C")
        c0_i = int(c0)
        c1_i = c0_i + w
        for i0 in range(0, h, s_rows):
            i1 = min(h, i0 + s_rows)
            strip = buf[: i1 - i0]
            strip_off = int(base_off) + (int(r0) + i0) * row_stride
            strip_nb = int(strip.nbytes)
            _scratch_pread_par(fd, strip, strip_off, strip_nb, stripe_pool, scratch)
            strip[:, c0_i:c1_i] = arr_2d[i0:i1]
            _scratch_pwrite_par(fd, strip, strip_off, strip_nb, stripe_pool, scratch)
        return
    for i in range(h):
        row_arr = arr_2d[i]
        if not row_arr.flags.c_contiguous:
            row_arr = np.ascontiguousarray(row_arr)
        row_off = int(base_off) + (int(r0) + i) * row_stride + col_off
        if scratch is not None:
            scratch._pwrite_direct_aware(fd, row_arr, row_off, row_bytes, stripe_pool=None, evict=False)
        else:
            _rls._dispatch_pwrite_exact(fd, row_arr, row_off, row_bytes)


def _qspill_write_cols_worker(
    fd: int,
    base_off: int,
    arr_2d: np.ndarray,
    nc_tot: int,
    r0: int,
    col_runs: tuple[tuple[int, int, int, int], ...],
    itemsize: int,
    stripe_pool: ThreadPoolExecutor | None = None,
    *,
    scratch: RankLocalScratchFile | None = None,
) -> None:
    """Pure-POSIX worker writing column runs ``(s0, s1, d0, d1)`` for rows ``[r0, r0+h)``."""
    h = int(arr_2d.shape[0])
    if h <= 0 or not col_runs:
        return
    row_stride = int(nc_tot) * int(itemsize)
    if len(col_runs) == 1:
        s0, s1, d0, d1 = col_runs[0]
        if d0 == 0 and d1 == int(nc_tot) and s0 == 0 and s1 == int(arr_2d.shape[1]):
            arr_c = arr_2d if arr_2d.flags.c_contiguous else np.ascontiguousarray(arr_2d)
            off = int(base_off) + int(r0) * row_stride
            _scratch_pwrite_par(fd, arr_c, off, h * row_stride, stripe_pool, scratch)
            return
    total_run_cols = sum(int(d1) - int(d0) for _, _, d0, d1 in col_runs)
    mean_run_bytes = (total_run_cols * int(itemsize)) / max(1, len(col_runs))
    if (
        h * len(col_runs) > 16
        and mean_run_bytes < 1024 * 1024
        and row_stride <= _QSPILL_RMW_STRIP_BYTES
    ):
        s_rows = max(1, min(h, _QSPILL_RMW_STRIP_BYTES // max(1, row_stride)))
        buf = np.empty((s_rows, int(nc_tot)), dtype=arr_2d.dtype, order="C")
        use_fancy = len(col_runs) > 16
        if use_fancy:
            src_idx = np.concatenate([
                np.arange(int(s0), int(s1), dtype=np.intp) for s0, s1, _, _ in col_runs
            ])
            dst_idx = np.concatenate([
                np.arange(int(d0), int(d1), dtype=np.intp) for _, _, d0, d1 in col_runs
            ])
        for i0 in range(0, h, s_rows):
            i1 = min(h, i0 + s_rows)
            strip = buf[: i1 - i0]
            strip_off = int(base_off) + (int(r0) + i0) * row_stride
            strip_nb = int(strip.nbytes)
            _scratch_pread_par(fd, strip, strip_off, strip_nb, stripe_pool, scratch)
            if use_fancy:
                strip[:, dst_idx] = arr_2d[i0:i1, src_idx]
            else:
                src_strip = arr_2d[i0:i1]
                for s0, s1, d0, d1 in col_runs:
                    strip[:, int(d0):int(d1)] = src_strip[:, int(s0):int(s1)]
            _scratch_pwrite_par(fd, strip, strip_off, strip_nb, stripe_pool, scratch)
        return
    for i in range(h):
        row_off = int(base_off) + (int(r0) + i) * row_stride
        row_view = arr_2d[i]
        for s0, s1, d0, d1 in col_runs:
            seg = row_view[s0:s1]
            if not seg.flags.c_contiguous:
                seg = np.ascontiguousarray(seg)
            seg_off = row_off + int(d0) * int(itemsize)
            seg_nb = (int(d1) - int(d0)) * int(itemsize)
            if scratch is not None:
                scratch._pwrite_direct_aware(fd, seg, seg_off, seg_nb, stripe_pool=None, evict=False)
            else:
                _rls._dispatch_pwrite_exact(fd, seg, seg_off, seg_nb)


def _diag_byte_clusters(
    offs: np.ndarray,
    itemsize: int,
    *,
    gap_bytes: int = _DIAG_CLUSTER_GAP_BYTES,
    max_cluster_bytes: int = _DIAG_CLUSTER_MAX_BYTES,
) -> list[tuple[int, int, int, int]]:
    """Group sorted element byte offsets into tight ``(idx0, idx1, c_start, c_end)`` clusters.

    Never reads/rewrites huge untouched spans between sparse diagonal rows while
    coalescing tight diagonal blocks into 1-4 contiguous POSIX I/Os.
    """
    n = int(offs.size)
    if n == 0:
        return []
    clusters: list[tuple[int, int, int, int]] = []
    i0 = 0
    c_start = int(offs[0])
    c_end = c_start + int(itemsize)
    for idx in range(1, n):
        o = int(offs[idx])
        o_end = o + int(itemsize)
        if (o - c_end) <= int(gap_bytes) and (o_end - c_start) <= int(max_cluster_bytes):
            if o_end > c_end:
                c_end = o_end
        else:
            clusters.append((i0, idx, c_start, c_end))
            i0 = idx
            c_start = o
            c_end = o_end
    clusters.append((i0, n, c_start, c_end))
    return clusters


def _qspill_resolve_local_shape(shape: tuple[int, ...], sharding) -> tuple[int, ...]:
    if hasattr(sharding, "shard_shape"):
        full_local = tuple(int(s) for s in sharding.shard_shape(shape))
    else:
        mesh = getattr(sharding, "mesh", None)
        spec = getattr(sharding, "spec", None)
        dims = []
        for ax, ext in enumerate(shape):
            fac = 1
            if mesh is not None and spec is not None and ax < len(spec):
                entry = spec[ax]
                if isinstance(entry, tuple):
                    for nm in entry:
                        if nm is not None:
                            fac *= int(mesh.shape[nm])
                elif entry is not None:
                    fac = int(mesh.shape[entry])
            dims.append(int(ext) // max(1, fac))
        full_local = tuple(dims)
    return (1, *full_local[1:])


def _qspill_ordered_local_devices(sharding) -> list:
    assign = getattr(sharding, "_addressable_device_assignment", None)
    if assign is not None:
        return list(assign)
    devs = list(getattr(sharding, "addressable_devices", ()))
    if devs:
        return devs
    mesh = getattr(sharding, "mesh", None)
    if mesh is not None and hasattr(mesh, "local_devices"):
        return list(mesh.local_devices)
    return list(jax.local_devices()[:1])


def _validate_qspill_layout_args(shape: tuple[int, ...], dtype, sharding) -> tuple[tuple[int, ...], np.dtype]:
    spec = getattr(sharding, "spec", None)
    if spec is not None and len(spec) > 0 and spec[0] is not None:
        raise ValueError(
            f"QDiskSpill requires an unsharded leading q axis (spec[0] is None), "
            f"got PartitionSpec {spec!r}"
        )
    shape_t = tuple(int(s) for s in shape)
    if len(shape_t) < 1:
        raise ValueError(f"QDiskSpill requires rank >= 1, got shape {shape_t!r}")
    dt = np.dtype(dtype)
    if not _is_native_byteorder(dt):
        raise ValueError(f"QDiskSpill requires native-endian dtype, got {dt}")
    return shape_t, dt


class QDiskSpill(RankLocalScratchMixin):
    """Single reusable rank-local async POSIX scratch spill backed by :class:`RankLocalScratchFile`.

    Duck-type compatible with :class:`common.collectives.QHostSpill`, inheriting all 7
    rank-local survival invariants (Lustre striping + tmpfs/DVS guard, ``unlink_on_open=True``
    default + ``weakref.finalize``, trailing ``sync_file_range + DONTNEED`` page-cache eviction,
    bounded ``WILLNEED <= min(max_stage_bytes, 512 MiB)``, shared bounded I/O pools,
    range-tracked reads & writes, and sticky ``agree_io_error``).
    """

    is_disk_spill: bool = True
    _scratch_stage_prefix: str = "q_disk_spill"

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype,
        sharding,
        *,
        scratch_dir: str | None = None,
        tag: str = "qspill",
        max_stage_bytes: int = _DEFAULT_QSPILL_STAGE_BYTES,
        stripe_workers: int = 4,
        unlink_on_open: bool = True,
    ) -> None:
        shape_t, dt = _validate_qspill_layout_args(shape, dtype, sharding)
        self._configure_layout(shape_t, dt, sharding)
        safe_tag = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_"
            for ch in str(tag or "qspill")
        )[:24]
        self._scratch = RankLocalScratchFile(
            scratch_dir=scratch_dir,
            tag=safe_tag,
            agree_prefix="q_disk_spill",
            filename_prefix=f".lorrax_{safe_tag}",
            total_bytes=self._total_file_bytes,
            max_stage_bytes=max_stage_bytes,
            stripe_workers=stripe_workers,
            unlink_on_open=unlink_on_open,
        )
        self.path = self._scratch.path
        self._agree_path = self._scratch.agree_key
        self.max_stage_bytes = self._scratch.max_stage_bytes
        self._stripe_workers = self._scratch._stripe_workers
        # At most ONE prefetched slot (full or strip-0):
        # None | ("full", q_idx, future, {dev: arr}) | ("strip", q_idx, byte_off, shape, future, {dev: arr})
        self._prefetch_state: tuple | None = None
        self._prefetch_from_full_used: bool = False
        self._deferred_evict_slots: set[int] = set()

    def _configure_layout(self, shape_t: tuple[int, ...], dt: np.dtype, sharding) -> None:
        self.shape = shape_t
        self.dtype = dt
        self.sharding = sharding
        self.local_devices = _qspill_ordered_local_devices(sharding)
        if not self.local_devices:
            raise ValueError("QDiskSpill requires at least one addressable local device")
        self._dev_to_idx = {dev: idx for idx, dev in enumerate(self.local_devices)}
        self.local_shape = _qspill_resolve_local_shape(shape_t, sharding)
        self.dev_slot_bytes = int(math.prod(int(s) for s in self.local_shape)) * int(dt.itemsize)
        self.dev_stride_bytes = _qspill_align(self.dev_slot_bytes)
        self.slot_stride_bytes = max(
            _QSPILL_ALIGN_BYTES, self.dev_stride_bytes * len(self.local_devices),
        )
        self._slot_valid: list[bool] = [False] * int(shape_t[0])
        self._total_file_bytes = int(shape_t[0]) * self.slot_stride_bytes

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(math.prod(int(s) for s in self.shape))

    @property
    def n_q(self) -> int:
        return int(self.shape[0])

    @property
    def _in_flight_write_bytes(self) -> int:
        return self._scratch.in_flight_write_bytes

    @property
    def nbytes_host(self) -> int:
        total = self._scratch.in_flight_write_bytes
        pf = self._prefetch_state
        if pf is not None:
            for arr in pf[-1].values():
                total += int(getattr(arr, "nbytes", 0))
        return total

    def slot_valid(self, q_idx: int) -> bool:
        q_i = int(q_idx)
        return (not self._scratch.closed) and 0 <= q_i < len(self._slot_valid) and bool(self._slot_valid[q_i])

    def is_deleted(self) -> bool:
        return self._scratch.closed or (not any(self._slot_valid))

    def _validate_q_idx(self, q_idx: int, op: str) -> int:
        q_i = int(q_idx)
        if q_i < 0 or q_i >= int(self.shape[0]):
            raise IndexError(f"QDiskSpill.{op} q={q_i} out of bounds for nq={self.shape[0]}")
        return q_i

    def _resolve_dev_idx(self, dev, op: str) -> int:
        dev_idx = int(dev) if isinstance(dev, (int, np.integer)) else self._dev_to_idx[dev]
        if dev_idx < 0 or dev_idx >= len(self.local_devices):
            raise IndexError(
                f"QDiskSpill.{op} dev_idx={dev_idx} out of bounds for "
                f"n_local_devices={len(self.local_devices)}"
            )
        return dev_idx

    def _slot_dev_offset(self, q_idx: int, dev_idx: int) -> int:
        return int(q_idx) * self.slot_stride_bytes + int(dev_idx) * self.dev_stride_bytes

    def _slot_byte_range(self, q_idx: int) -> tuple[int, int]:
        lo = int(q_idx) * self.slot_stride_bytes
        return lo, lo + self.slot_stride_bytes

    def _wait_slot_writes(self, q_idx: int) -> None:
        lo, hi = self._slot_byte_range(q_idx)
        self._scratch.wait_writes_overlapping(lo, hi)

    def _drop_prefetch(self, *, only_q: int | None = None) -> None:
        pf = self._prefetch_state
        if pf is None:
            return
        if only_q is not None and int(pf[1]) != int(only_q):
            return
        self._prefetch_state = None
        self._prefetch_from_full_used = False
        fut = pf[2] if pf[0] == "full" else pf[4]
        self._scratch.finish_read_future(fut, agree=False, raise_err=False)

    def clear_prefetch(self, *, only_q: int | None = None) -> None:
        """Explicitly release any retained prefetched host buffer (all slots or ``only_q``)."""
        self._drop_prefetch(only_q=only_q)

    def agree_io(
        self,
        stage: str,
        *,
        context_error: BaseException | None = None,
        extra_error: BaseException | None = None,
        full_stage: str | None = None,
    ) -> None:
        # Evict any partially consumed full-slot prefetch at the end of a read session
        # (e.g., partial subtile streams that never reach dev_slot_bytes).
        if self._prefetch_from_full_used:
            self._drop_prefetch()
        super().agree_io(
            stage,
            context_error=context_error,
            extra_error=extra_error,
            full_stage=full_stage,
        )

    def flush(self, *, agree: bool = False) -> None:
        """Wait for all pending background POSIX writes and prefetches, then check errors."""
        self._drop_prefetch()
        deferred = self._deferred_evict_slots
        if deferred:
            slots = sorted(deferred)
            deferred.clear()
            self._scratch.drain_all_writes()
            fd = self._scratch.fd
            if fd is not None and not self._scratch.direct:
                for q_i in slots:
                    lo, hi = self._slot_byte_range(q_i)
                    if hi > lo:
                        self._scratch._trailing_evict_after_write(fd, lo, hi - lo)
        super().flush(agree=agree)

    def reset_for_reuse(self, shape: tuple[int, ...], dtype, sharding) -> None:
        """Reuse the EXACT SAME rank-local scratch file for a new stage (e.g. ``chi0_static -> chi0_probe``)."""
        if self._scratch.closed:
            raise RuntimeError(f"QDiskSpill({self.path!r}) cannot reset after close()")
        self.flush(agree=True)
        shape_t, dt = _validate_qspill_layout_args(shape, dtype, sharding)
        self._configure_layout(shape_t, dt, sharding)
        self._scratch.reset(self._total_file_bytes, agree=True, stage="q_disk_spill.reset")

    def _normalize_slot_host_map(self, host_data) -> dict:
        if isinstance(host_data, dict):
            return host_data
        if isinstance(host_data, (list, tuple)) and host_data and isinstance(host_data[0], tuple):
            return dict(host_data)
        if len(self.local_devices) != 1:
            raise ValueError(
                f"QDiskSpill.put_async requires a dict[Device, ndarray] when "
                f"len(local_devices)={len(self.local_devices)} > 1"
            )
        return {self.local_devices[0]: np.asarray(host_data)}

    def put_async(self, q_idx: int, host_data) -> None:
        """Asynchronously write full host slot ``q_idx`` to disk (overlaps next GPU compute)."""
        q_i = self._validate_q_idx(q_idx, "put_async")
        self._drop_prefetch(only_q=q_i)
        self._wait_slot_writes(q_i)
        slot_map = self._normalize_slot_host_map(host_data)
        writes: list[tuple[int, np.ndarray, int]] = []
        total_bytes = 0
        for dev_idx, dev in enumerate(self.local_devices):
            if dev not in slot_map:
                raise KeyError(f"QDiskSpill.put_async missing device {dev!r} for q={q_i}")
            arr = np.asarray(slot_map[dev], dtype=self.dtype)
            if tuple(int(s) for s in arr.shape) != self.local_shape:
                raise ValueError(
                    f"QDiskSpill.put_async shape {tuple(arr.shape)} != expected {self.local_shape}"
                )
            arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
            off = self._slot_dev_offset(q_i, dev_idx)
            nb = int(arr_c.nbytes)
            writes.append((off, arr_c, nb))
            total_bytes += nb
        fut = self._scratch.submit_write_segments(
            writes,
            evict=True,
            budget_cap=max(self.max_stage_bytes, total_bytes),
        )
        if fut is not None or (total_bytes == 0 and self._ensure_open(record_err=True) is not None):
            self._slot_valid[q_i] = True

    put_slot_host = put_async

    def put_strip_async(
        self,
        q_idx: int,
        dev,
        byte_offset_in_dev: int,
        host_strip: np.ndarray,
    ) -> None:
        """Asynchronously write a contiguous byte strip into slot ``q_idx`` (bounded staging)."""
        q_i = self._validate_q_idx(q_idx, "put_strip_async")
        dev_idx = self._resolve_dev_idx(dev, "put_strip_async")
        self._drop_prefetch(only_q=q_i)
        arr = np.asarray(host_strip, dtype=self.dtype)
        arr_c = np.array(arr, copy=True, order="C") if not arr.flags.c_contiguous else arr
        nb = int(arr_c.nbytes)
        if int(byte_offset_in_dev) < 0 or int(byte_offset_in_dev) + nb > self.dev_slot_bytes:
            raise IndexError(
                f"QDiskSpill.put_strip_async [{byte_offset_in_dev}:{byte_offset_in_dev + nb}) "
                f"out of bounds for dev_slot_bytes={self.dev_slot_bytes}"
            )
        off = self._slot_dev_offset(q_i, dev_idx) + int(byte_offset_in_dev)
        fut = self._scratch.submit_write_segments(
            ((off, arr_c, nb),),
            evict=True,
            budget_cap=self.max_stage_bytes,
        )
        if fut is not None:
            self._slot_valid[q_i] = True

    def put_subtile_async(
        self,
        q_idx: int,
        dev,
        r0: int,
        c0: int,
        host_2d: np.ndarray,
    ) -> None:
        """Asynchronously write a 2D ``(h, w)`` sub-block at ``(r0, c0)`` into a 3D slot."""
        if len(self.local_shape) != 3:
            raise ValueError(f"QDiskSpill.put_subtile_async requires 3D spill, got {self.local_shape}")
        q_i = self._validate_q_idx(q_idx, "put_subtile_async")
        dev_idx = self._resolve_dev_idx(dev, "put_subtile_async")
        arr = np.asarray(host_2d, dtype=self.dtype)
        if arr.ndim != 2:
            raise ValueError(
                f"QDiskSpill.put_subtile_async requires 2D host_2d, got ndim={arr.ndim} shape={arr.shape}"
            )
        nr_tot, nc_tot = int(self.local_shape[1]), int(self.local_shape[2])
        r0_i, c0_i = int(r0), int(c0)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if r0_i < 0 or r0_i + h > nr_tot:
            raise IndexError(
                f"QDiskSpill.put_subtile_async rows [{r0_i}:{r0_i + h}) out of bounds for nr_tot={nr_tot}"
            )
        if c0_i < 0 or c0_i + w > nc_tot:
            raise IndexError(
                f"QDiskSpill.put_subtile_async cols [{c0_i}:{c0_i + w}) out of bounds for nc_tot={nc_tot}"
            )
        self._drop_prefetch(only_q=q_i)
        arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        nb = int(arr_c.nbytes)
        base_off = self._slot_dev_offset(q_i, dev_idx)
        itemsize = int(self.dtype.itemsize)
        lo = base_off + r0_i * nc_tot * itemsize
        hi = lo + max(0, h) * nc_tot * itemsize
        sp = self._scratch.stripe_pool(nb)
        scratch = self._scratch

        def _worker(fd: int) -> None:
            _qspill_write_box_worker(
                fd, base_off, arr_c, nr_tot, nc_tot, r0_i, c0_i, itemsize, sp,
                scratch=scratch,
            )
            if hi > lo and c0_i + w >= nc_tot:
                scratch._trailing_evict_after_write(fd, lo, hi - lo)

        fut = self._scratch.submit_write_fn(lo, hi, nb, _worker, budget_cap=self.max_stage_bytes)
        if fut is not None:
            self._slot_valid[q_i] = True

    def put_subtile_batch_async(
        self,
        items: Sequence[tuple[int, object, int, int, np.ndarray]],
    ) -> None:
        """Asynchronously write a batch of 2D ``(q_idx, dev, r0, c0, host_2d)`` sub-blocks in ONE lane task."""
        if not items:
            return
        if len(self.local_shape) != 3:
            raise ValueError(
                f"QDiskSpill.put_subtile_batch_async requires 3D spill, got {self.local_shape}"
            )
        nr_tot, nc_tot = int(self.local_shape[1]), int(self.local_shape[2])
        itemsize = int(self.dtype.itemsize)
        prepared: list[tuple[int, int, int, int, int, int, np.ndarray]] = []
        lo_all: int | None = None
        hi_all = 0
        total_nb = 0
        max_item_nb = 0
        seen_qs: set[int] = set()
        for q_idx, dev, r0, c0, host_2d in items:
            q_i = self._validate_q_idx(q_idx, "put_subtile_batch_async")
            dev_idx = self._resolve_dev_idx(dev, "put_subtile_batch_async")
            arr = np.asarray(host_2d, dtype=self.dtype)
            if arr.ndim != 2:
                raise ValueError(
                    f"QDiskSpill.put_subtile_batch_async requires 2D host_2d, got ndim={arr.ndim} shape={arr.shape}"
                )
            r0_i, c0_i = int(r0), int(c0)
            h, w = int(arr.shape[0]), int(arr.shape[1])
            if r0_i < 0 or r0_i + h > nr_tot:
                raise IndexError(
                    f"QDiskSpill.put_subtile_batch_async rows [{r0_i}:{r0_i + h}) out of bounds for nr_tot={nr_tot}"
                )
            if c0_i < 0 or c0_i + w > nc_tot:
                raise IndexError(
                    f"QDiskSpill.put_subtile_batch_async cols [{c0_i}:{c0_i + w}) out of bounds for nc_tot={nc_tot}"
                )
            arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
            nb = int(arr_c.nbytes)
            base_off = self._slot_dev_offset(q_i, dev_idx)
            lo = base_off + r0_i * nc_tot * itemsize
            hi = lo + max(0, h) * nc_tot * itemsize
            if lo_all is None or lo < lo_all:
                lo_all = lo
            if hi > hi_all:
                hi_all = hi
            total_nb += nb
            if nb > max_item_nb:
                max_item_nb = nb
            seen_qs.add(q_i)
            prepared.append((base_off, r0_i, c0_i, w, lo, hi, arr_c))
        for q_i in seen_qs:
            self._drop_prefetch(only_q=q_i)
        sp = self._scratch.stripe_pool(max_item_nb)
        scratch = self._scratch

        def _worker(fd: int) -> None:
            for base_off, r0_i, c0_i, w, lo, hi, arr_c in prepared:
                _qspill_write_box_worker(
                    fd, base_off, arr_c, nr_tot, nc_tot, r0_i, c0_i, itemsize, sp,
                    scratch=scratch,
                )
                if hi > lo and c0_i + w >= nc_tot:
                    scratch._trailing_evict_after_write(fd, lo, hi - lo)

        assert lo_all is not None
        fut = self._scratch.submit_write_fn(lo_all, hi_all, total_nb, _worker, budget_cap=self.max_stage_bytes)
        if fut is not None:
            for q_i in seen_qs:
                self._slot_valid[q_i] = True

    def put_cols_async(
        self,
        q_idx: int,
        dev,
        r0: int,
        host_2d: np.ndarray,
        src_cols: np.ndarray,
        dst_cols: np.ndarray,
    ) -> None:
        """Asynchronously scatter column runs from ``host_2d`` into rows ``[r0, r0+h)`` of a 3D slot."""
        from common.collectives import _contiguous_col_runs

        if len(self.local_shape) != 3:
            raise ValueError(f"QDiskSpill.put_cols_async requires 3D spill, got {self.local_shape}")
        q_i = self._validate_q_idx(q_idx, "put_cols_async")
        dev_idx = self._resolve_dev_idx(dev, "put_cols_async")
        arr = np.asarray(host_2d, dtype=self.dtype)
        if arr.ndim != 2:
            raise ValueError(
                f"QDiskSpill.put_cols_async requires 2D host_2d, got ndim={arr.ndim} shape={arr.shape}"
            )
        nr_tot, nc_tot = int(self.local_shape[1]), int(self.local_shape[2])
        r0_i = int(r0)
        h, w_src = int(arr.shape[0]), int(arr.shape[1])
        if r0_i < 0 or r0_i + h > nr_tot:
            raise IndexError(
                f"QDiskSpill.put_cols_async rows [{r0_i}:{r0_i + h}) out of bounds for nr_tot={nr_tot}"
            )
        sc_arr = np.asarray(src_cols, dtype=np.int64).reshape(-1)
        dc_arr = np.asarray(dst_cols, dtype=np.int64).reshape(-1)
        if sc_arr.size != dc_arr.size:
            raise ValueError(
                f"QDiskSpill.put_cols_async column count mismatch: {sc_arr.size} != {dc_arr.size}"
            )
        if sc_arr.size == 0:
            return
        if int(sc_arr.min()) < 0 or int(sc_arr.max()) >= w_src:
            raise IndexError(
                f"QDiskSpill.put_cols_async src_cols [{int(sc_arr.min())}..{int(sc_arr.max())}] "
                f"out of bounds for src width={w_src}"
            )
        if int(dc_arr.min()) < 0 or int(dc_arr.max()) >= nc_tot:
            raise IndexError(
                f"QDiskSpill.put_cols_async dst_cols [{int(dc_arr.min())}..{int(dc_arr.max())}] "
                f"out of bounds for nc_tot={nc_tot}"
            )
        runs = tuple(_contiguous_col_runs(sc_arr, dc_arr))
        if not runs:
            return
        self._drop_prefetch(only_q=q_i)
        arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        nb = int(arr_c.nbytes)
        base_off = self._slot_dev_offset(q_i, dev_idx)
        itemsize = int(self.dtype.itemsize)
        lo = base_off + r0_i * nc_tot * itemsize
        hi = lo + max(0, h) * nc_tot * itemsize
        sp = self._scratch.stripe_pool(nb)
        scratch = self._scratch

        def _worker(fd: int) -> None:
            # Never trigger mid-CCT eviction on orbit-scattered column tiles (defer to flush()).
            _qspill_write_cols_worker(
                fd, base_off, arr_c, nc_tot, r0_i, runs, itemsize, sp,
                scratch=scratch,
            )

        fut = self._scratch.submit_write_fn(lo, hi, nb, _worker, budget_cap=self.max_stage_bytes)
        if fut is not None:
            self._deferred_evict_slots.add(q_i)
            self._slot_valid[q_i] = True

    def _prefetch_strip_shape(self, full_prefetch_cap: int) -> tuple[int, ...]:
        """Compute bounded strip-0 shape matching ``_stream_q_slice_to_device`` across any N-D layout."""
        n_devs = max(1, len(self.local_devices))
        strip_cap = max(
            int(self.dtype.itemsize),
            min(_DEFAULT_QSPILL_STRIP_BYTES, full_prefetch_cap // 2) // n_devs,
        )
        first_ax = next(
            (ax for ax in range(1, len(self.local_shape)) if int(self.local_shape[ax]) > 1),
            None,
        )
        if first_ax is None:
            return self.local_shape
        row_bytes = max(1, self.dev_slot_bytes // int(self.local_shape[first_ax]))
        if row_bytes * n_devs > full_prefetch_cap:
            split_ax2 = next(
                (ax for ax in range(first_ax + 1, len(self.local_shape)) if int(self.local_shape[ax]) > 1),
                None,
            )
            if split_ax2 is not None:
                inner_len = int(self.local_shape[split_ax2])
                inner_bytes = max(1, row_bytes // inner_len)
                s_inner = max(1, min(inner_len, strip_cap // inner_bytes))
                return tuple(
                    1 if ax == first_ax else (
                        s_inner if ax == split_ax2 else int(self.local_shape[ax])
                    )
                    for ax in range(len(self.local_shape))
                )
            return (*self.local_shape[:first_ax], 1, *self.local_shape[first_ax + 1:])
        s_rows = max(1, min(int(self.local_shape[first_ax]), strip_cap // row_bytes))
        return (*self.local_shape[:first_ax], s_rows, *self.local_shape[first_ax + 1:])

    def prefetch(self, q_idx: int) -> None:
        """Asynchronously prefetch slot ``q_idx`` (or strip 0 + bounded ``WILLNEED`` if ``> max_stage_bytes``)."""
        if self._scratch.closed or self._scratch.fd is None:
            return
        q_i = int(q_idx)
        if q_i < 0 or q_i >= int(self.shape[0]) or not self._slot_valid[q_i]:
            return
        pf = self._prefetch_state
        if pf is not None and int(pf[1]) == q_i:
            return
        self._drop_prefetch()
        self._wait_slot_writes(q_i)
        from common.collectives import _pinned_burst_cap

        slot_bytes_total = self.dev_slot_bytes * len(self.local_devices)
        full_prefetch_cap = min(self.max_stage_bytes, int(_pinned_burst_cap()))
        if slot_bytes_total <= full_prefetch_cap:
            try:
                buf_map: dict = {}
                reads: list[tuple[int, np.ndarray, int]] = []
                for dev_idx, dev in enumerate(self.local_devices):
                    buf = np.empty(self.local_shape, dtype=self.dtype, order="C")
                    buf_map[dev] = buf
                    reads.append((self._slot_dev_offset(q_i, dev_idx), buf, self.dev_slot_bytes))
                fut = self._scratch.submit_read_segments(reads)
                if fut is not None:
                    self._prefetch_state = ("full", q_i, fut, buf_map)
                    self._prefetch_from_full_used = False
            except BaseException as exc:  # noqa: BLE001
                self._scratch.record_err(exc)
        else:
            st_shape = self._prefetch_strip_shape(full_prefetch_cap)
            st_bytes = int(math.prod(st_shape)) * int(self.dtype.itemsize)
            try:
                buf_map = {}
                reads = []
                for dev_idx, dev in enumerate(self.local_devices):
                    buf = np.empty(st_shape, dtype=self.dtype, order="C")
                    buf_map[dev] = buf
                    reads.append((self._slot_dev_offset(q_i, dev_idx), buf, st_bytes))
                slot_off = int(q_i) * self.slot_stride_bytes
                willneed_bytes = min(self.slot_stride_bytes, self.max_stage_bytes, _DEFAULT_QSPILL_STAGE_BYTES)
                fut = self._scratch.submit_read_segments(
                    reads, willneed_range=(slot_off, willneed_bytes),
                )
                if fut is not None:
                    self._prefetch_state = ("strip", q_i, 0, st_shape, fut, buf_map)
                    self._prefetch_from_full_used = False
            except BaseException as exc:  # noqa: BLE001
                self._scratch.record_err(exc)

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict:
        """Read full slot ``q_idx`` into ``{dev: np.ndarray}``, consuming any pending prefetch."""
        q_i = self._validate_q_idx(q_idx, "get_slot_host")
        if self._scratch.closed:
            raise RuntimeError(f"QDiskSpill slot q={q_i} is already closed")
        if (not self._slot_valid[q_i]) and self._scratch.worker_err is None:
            raise RuntimeError(f"QDiskSpill slot q={q_i} is unallocated or was already released")
        self._wait_slot_writes(q_i)
        pf = self._prefetch_state
        if pf is not None and pf[0] == "full" and int(pf[1]) == q_i:
            self._prefetch_state = None
            self._prefetch_from_full_used = False
            _, _, fut, buf_map = pf
            dn_ranges = tuple(
                (self._slot_dev_offset(q_i, dev_idx), self.dev_slot_bytes)
                for dev_idx in range(len(self.local_devices))
            )
            self._scratch.finish_read_future(
                fut,
                dontneed_ranges=dn_ranges,
                agree=agree,
                raise_err=True,
                stage="q_disk_spill.read",
            )
            return buf_map
        if pf is not None:
            self._drop_prefetch()
        buf_map = {}
        fd = self._ensure_open(record_err=True)
        if fd is not None and self._scratch.worker_err is None:
            sp = self._scratch.stripe_pool(self.dev_slot_bytes)
            dn_ranges = []
            try:
                for dev_idx, dev in enumerate(self.local_devices):
                    buf = np.empty(self.local_shape, dtype=self.dtype, order="C")
                    off = self._slot_dev_offset(q_i, dev_idx)
                    self._scratch._pread_direct_aware(fd, buf, off, self.dev_slot_bytes, stripe_pool=sp)
                    buf_map[dev] = buf
                    dn_ranges.append((off, self.dev_slot_bytes))
                if dn_ranges:
                    self._scratch.advise_dontneed(dn_ranges)
            except BaseException as exc:  # noqa: BLE001
                self._scratch.record_err(exc)
        self.check_errors(agree=agree, stage="q_disk_spill.read")
        return buf_map

    def submit_read_strip(
        self,
        q_idx: int,
        byte_offset_in_dev: int,
        strip_shape: tuple[int, ...],
        *,
        dontneed: bool = True,
    ) -> tuple:
        """Submit a range-tracked async POSIX strip read for all local devices at ``byte_offset_in_dev``."""
        q_i = self._validate_q_idx(q_idx, "submit_read_strip")
        off_i = int(byte_offset_in_dev)
        sh_t = tuple(int(s) for s in strip_shape)
        if self._scratch.closed:
            raise RuntimeError(f"QDiskSpill slot q={q_i} is already closed")
        if (not self._slot_valid[q_i]) and self._scratch.worker_err is None:
            raise RuntimeError(f"QDiskSpill slot q={q_i} is unallocated or was already released")
        st_bytes = int(math.prod(sh_t)) * int(self.dtype.itemsize)
        for dev_idx in range(len(self.local_devices)):
            lo = self._slot_dev_offset(q_i, dev_idx) + off_i
            self._scratch.wait_writes_overlapping(lo, lo + st_bytes)
        pf = self._prefetch_state
        if pf is not None and pf[0] == "strip" and int(pf[1]) == q_i and int(pf[2]) == off_i and pf[3] == sh_t:
            self._prefetch_state = None
            self._prefetch_from_full_used = False
            dn = (
                tuple(
                    (self._slot_dev_offset(q_i, dev_idx) + off_i, st_bytes)
                    for dev_idx in range(len(self.local_devices))
                )
                if dontneed
                else None
            )
            return (pf[4], pf[5], dn)
        if pf is not None and pf[0] == "full" and int(pf[1]) == q_i:
            self._prefetch_from_full_used = True
            return ("from_full", q_i, off_i, sh_t, pf[2], pf[3])
        if pf is not None:
            # Moving to a new slot or non-matching strip: evict stale prefetch buffer immediately.
            self._drop_prefetch()
        buf_map: dict = {}
        reads: list[tuple[int, np.ndarray, int]] = []
        dn_ranges: list[tuple[int, int]] = []
        try:
            for dev_idx, dev in enumerate(self.local_devices):
                buf = np.empty(sh_t, dtype=self.dtype, order="C")
                buf_map[dev] = buf
                off = self._slot_dev_offset(q_i, dev_idx) + off_i
                reads.append((off, buf, st_bytes))
                if dontneed:
                    dn_ranges.append((off, st_bytes))
            fut = self._scratch.submit_read_segments(reads)
            return (fut, buf_map, tuple(dn_ranges) if dn_ranges else None)
        except BaseException as exc:  # noqa: BLE001
            self._scratch.record_err(exc)
            return (None, buf_map, None)

    def finish_read_strip(
        self,
        token: tuple,
        *,
        agree: bool = False,
        raise_err: bool = True,
        dontneed: bool = True,
    ) -> dict:
        """Complete a :meth:`submit_read_strip` token and return ``{dev: np.ndarray}``."""
        if token and token[0] == "from_full":
            _, q_i, off_i, sh_t, fut, full_map = token
            st_bytes = int(math.prod(sh_t)) * int(self.dtype.itemsize)
            is_last = (int(off_i) + st_bytes) >= self.dev_slot_bytes
            dn = (
                tuple(
                    (self._slot_dev_offset(int(q_i), dev_idx), self.dev_slot_bytes)
                    for dev_idx in range(len(self.local_devices))
                )
                if (dontneed and is_last)
                else None
            )
            self._scratch.finish_read_future(
                fut,
                dontneed_ranges=dn,
                agree=agree,
                raise_err=raise_err,
                stage="q_disk_spill.read_strip",
            )
            pf = self._prefetch_state
            if pf is not None and pf[0] == "full" and int(pf[1]) == int(q_i) and is_last:
                self._prefetch_state = None
                self._prefetch_from_full_used = False
            out: dict = {}
            for dev, arr in full_map.items():
                mv = memoryview(arr).cast("B")[off_i : off_i + st_bytes]
                # Zero-copy view into prefetched slot buffer (eliminating redundant .copy()).
                out[dev] = np.frombuffer(mv, dtype=self.dtype).reshape(sh_t)
            return out
        if len(token) == 3:
            fut, buf_map, dn_ranges = token
        else:
            fut, buf_map = token
            dn_ranges = None
        self._scratch.finish_read_future(
            fut,
            dontneed_ranges=(dn_ranges if dontneed else None),
            agree=agree,
            raise_err=raise_err,
            stage="q_disk_spill.read_strip",
        )
        return buf_map

    def _validate_diag_args(
        self,
        q_idx: int,
        dev,
        r_idx: np.ndarray,
        c_idx: np.ndarray,
        op: str,
    ) -> tuple[int, int, np.ndarray, np.ndarray]:
        if len(self.local_shape) != 3:
            raise ValueError(f"QDiskSpill.{op} requires 3D spill, got {self.local_shape}")
        q_i = self._validate_q_idx(q_idx, op)
        dev_idx = self._resolve_dev_idx(dev, op)
        rows = np.asarray(r_idx, dtype=np.int64).reshape(-1)
        cols = np.asarray(c_idx, dtype=np.int64).reshape(-1)
        if rows.size != cols.size:
            raise ValueError(f"QDiskSpill.{op} index length mismatch: {rows.size} != {cols.size}")
        if rows.size > 0:
            nr_tot, nc_tot = int(self.local_shape[1]), int(self.local_shape[2])
            r_min, r_max = int(rows.min()), int(rows.max())
            c_min, c_max = int(cols.min()), int(cols.max())
            if r_min < 0 or r_max >= nr_tot:
                raise IndexError(
                    f"QDiskSpill.{op} r_idx [{r_min}..{r_max}] out of bounds for nr_tot={nr_tot}"
                )
            if c_min < 0 or c_max >= nc_tot:
                raise IndexError(
                    f"QDiskSpill.{op} c_idx [{c_min}..{c_max}] out of bounds for nc_tot={nc_tot}"
                )
        return q_i, dev_idx, rows, cols

    def read_diag_sum(
        self,
        q_idx: int,
        dev,
        r_idx: np.ndarray,
        c_idx: np.ndarray,
        *,
        agree: bool = False,
    ) -> float:
        """Sum real diagonal entries ``(r_idx, c_idx)`` via sparse clustered byte-span reads."""
        q_i, dev_idx, rows, cols = self._validate_diag_args(q_idx, dev, r_idx, c_idx, "read_diag_sum")
        n_el = int(rows.size)
        total = 0.0
        if n_el > 0:
            self._wait_slot_writes(q_i)
            fd = self._scratch.fd
            if self._scratch.worker_err is None and fd is not None and self._slot_valid[q_i]:
                nc_tot = int(self.local_shape[2])
                itemsize = int(self.dtype.itemsize)
                base_off = self._slot_dev_offset(q_i, dev_idx)
                offs = (rows * nc_tot + cols) * itemsize
                if n_el > 1 and not bool(np.all(offs[:-1] <= offs[1:])):
                    offs = np.sort(offs, kind="mergesort")
                clusters = _diag_byte_clusters(offs, itemsize)
                try:
                    buf1 = np.empty((1,), dtype=self.dtype)
                    for i0, i1, c_start, c_end in clusters:
                        c_bytes = c_end - c_start
                        if c_bytes == itemsize:
                            self._scratch._pread_direct_aware(
                                fd, buf1, base_off + c_start, itemsize, stripe_pool=None,
                            )
                            total += float(np.real(buf1[0])) * float(i1 - i0)
                        else:
                            c_elems = c_bytes // itemsize
                            buf = np.empty((c_elems,), dtype=self.dtype, order="C")
                            self._scratch._pread_direct_aware(
                                fd, buf, base_off + c_start, c_bytes,
                                stripe_pool=self._scratch.stripe_pool(c_bytes),
                            )
                            rel = (offs[i0:i1] - c_start) // itemsize
                            total += float(np.sum(np.real(buf[rel])))
                except BaseException as exc:  # noqa: BLE001
                    self._scratch.record_err(exc)
        self.check_errors(agree=agree, stage="q_disk_spill.read_diag")
        return total

    def add_diag_elements(
        self,
        q_idx: int,
        dev,
        r_idx: np.ndarray,
        c_idx: np.ndarray,
        delta,
        *,
        agree: bool = False,
    ) -> None:
        """Add ``delta`` to diagonal entries ``(r_idx, c_idx)`` via sparse clustered byte-span RMW."""
        q_i, dev_idx, rows, cols = self._validate_diag_args(q_idx, dev, r_idx, c_idx, "add_diag_elements")
        n_el = int(rows.size)
        if n_el > 0:
            self._drop_prefetch(only_q=q_i)
            lo_slot, hi_slot = self._slot_byte_range(q_i)
            self._scratch.wait_reads_overlapping(lo_slot, hi_slot)
            self._wait_slot_writes(q_i)
            fd = self._ensure_open(record_err=True) if self._scratch.worker_err is None else None
            if self._scratch.worker_err is None and fd is not None:
                nc_tot = int(self.local_shape[2])
                itemsize = int(self.dtype.itemsize)
                base_off = self._slot_dev_offset(q_i, dev_idx)
                d_val = self.dtype.type(delta)
                offs = (rows * nc_tot + cols) * itemsize
                if n_el > 1 and not bool(np.all(offs[:-1] <= offs[1:])):
                    offs = np.sort(offs, kind="mergesort")
                clusters = _diag_byte_clusters(offs, itemsize)
                try:
                    buf1 = np.empty((1,), dtype=self.dtype)
                    for i0, i1, c_start, c_end in clusters:
                        c_bytes = c_end - c_start
                        abs_off = base_off + c_start
                        if c_bytes == itemsize:
                            self._scratch._pread_direct_aware(
                                fd, buf1, abs_off, itemsize, stripe_pool=None,
                            )
                            buf1[0] = buf1[0] + d_val * (i1 - i0)
                            self._scratch._pwrite_direct_aware(
                                fd, buf1, abs_off, itemsize, stripe_pool=None, evict=False,
                            )
                        else:
                            c_elems = c_bytes // itemsize
                            buf = np.empty((c_elems,), dtype=self.dtype, order="C")
                            sp = self._scratch.stripe_pool(c_bytes)
                            self._scratch._pread_direct_aware(
                                fd, buf, abs_off, c_bytes, stripe_pool=sp,
                            )
                            rel = (offs[i0:i1] - c_start) // itemsize
                            np.add.at(buf, rel, d_val)
                            self._scratch._pwrite_direct_aware(
                                fd, buf, abs_off, c_bytes, stripe_pool=sp, evict=False,
                            )
                            if c_bytes >= _QSPILL_ALIGN_BYTES:
                                self._scratch._trailing_evict_after_write(fd, abs_off, c_bytes)
                except BaseException as exc:  # noqa: BLE001
                    self._scratch.record_err(exc)
            if self._scratch.worker_err is None and fd is not None:
                self._slot_valid[q_i] = True
        self.check_errors(agree=agree, stage="q_disk_spill.add_diag")

    def release_slot(self, q_idx: int) -> None:
        """Invalidate slot ``q_idx`` while keeping the single scratch file open for in-place reuse."""
        q_i = int(q_idx)
        if q_i < 0 or q_i >= len(self._slot_valid):
            return
        self._drop_prefetch(only_q=q_i)
        lo, hi = self._slot_byte_range(q_i)
        self._scratch.wait_reads_overlapping(lo, hi)
        self._wait_slot_writes(q_i)
        self._slot_valid[q_i] = False

    def _drain_io_workers(self) -> None:
        self._drop_prefetch()

    def _release_io_resources(self) -> None:
        self._deferred_evict_slots.clear()
        for i in range(len(self._slot_valid)):
            self._slot_valid[i] = False

    def delete(self) -> None:
        self.close(suppress_error=True, agree=False)

    def release(self) -> None:
        self.close(suppress_error=True, agree=False)


# ---------------------------------------------------------------------------
# ZDiskSpill: rank-local contiguous async POSIX scratch store for ZStore(disk)
# ---------------------------------------------------------------------------


def _resolve_zspill_coalesce_bytes(
    coalesce_bytes: int,
    *,
    atom_bytes: int,
    host_avail_bytes: float | None = None,
) -> int:
    """Decouple ``ZDiskSpill`` coalescer cap from the 256 MiB per-tile ``g_disk_cap``.

    Respects explicit sub-256 MiB overrides verbatim. Otherwise, when per-batch
    ``atom_bytes < 8 MiB`` (sub-stripe seeks), scales the coalescer cap up to
    ``min(1 GiB, max(256 MiB, int(0.10 * host_avail)))`` so ``k_gt > 1`` coalesces
    adjacent G-tiles while keeping host RAM strictly bounded.
    """
    default_cap = _effective_int_const(
        "_DEFAULT_ZSPILL_COALESCE_BYTES",
        _DEFAULT_ZSPILL_COALESCE_BYTES,
        _ORIG_DEFAULT_ZSPILL_COALESCE_BYTES,
    )
    max_cap = _effective_int_const(
        "_MAX_ZSPILL_COALESCE_BYTES",
        _MAX_ZSPILL_COALESCE_BYTES,
        _ORIG_MAX_ZSPILL_COALESCE_BYTES,
    )
    substripe_atom = _effective_int_const(
        "_ZSPILL_SUBSTRIPE_ATOM_BYTES",
        _ZSPILL_SUBSTRIPE_ATOM_BYTES,
        _ORIG_ZSPILL_SUBSTRIPE_ATOM_BYTES,
    )
    base = max(1, int(coalesce_bytes))
    if base < default_cap or int(atom_bytes) >= substripe_atom:
        return base
    avail: float | None = host_avail_bytes
    if avail is None:
        try:
            from common.gpu_utils import host_bytes_per_process

            avail = float(host_bytes_per_process(1.0))
        except Exception:  # noqa: BLE001
            avail = None
    if avail is None or not math.isfinite(float(avail)) or float(avail) <= 0.0:
        return base
    scaled = min(max_cap, max(default_cap, int(0.10 * float(avail))))
    return max(base, scaled)


def _zspill_read_1q_window_chunk_worker(
    fd: int,
    batch_stride_bytes: int,
    dev_batch_stride_bytes: int,
    q_slab_bytes: int,
    atom_bytes: int,
    q_i: int,
    t0: int,
    k_gt: int,
    beta_lo: int,
    beta_hi: int,
    batch_written: tuple[bool, ...],
    dev_bufs: tuple[tuple[int, np.ndarray], ...],
) -> None:
    """Pure-POSIX worker reading Layout-C contiguous ``k_gt`` tiles ``[t0, t0+k_gt)`` for fixed ``q_i``."""
    qt_off = int(q_i) * int(q_slab_bytes) + int(t0) * int(atom_bytes)
    win_bytes = int(k_gt) * int(atom_bytes)
    for beta in range(int(beta_lo), int(beta_hi)):
        if not batch_written[beta]:
            for _, dst in dev_bufs:
                dst[beta].fill(0)
            continue
        b_base = beta * int(batch_stride_bytes)
        for dev_idx, dst in dev_bufs:
            off = b_base + dev_idx * int(dev_batch_stride_bytes) + qt_off
            _rls._dispatch_pread_exact(fd, dst[beta], off, win_bytes)


def _zspill_read_multiq_tile_chunk_worker(
    fd: int,
    batch_stride_bytes: int,
    dev_batch_stride_bytes: int,
    q_slab_bytes: int,
    atom_bytes: int,
    Q: int,
    n_Gt: int,
    t_i: int,
    beta_lo: int,
    beta_hi: int,
    batch_written: tuple[bool, ...],
    dev_bufs: tuple[tuple[int, np.ndarray], ...],
    dtype: np.dtype,
    c: int,
    g_tile: int,
) -> None:
    """Pure-POSIX worker reading Layout-C tile ``t_i`` across all ``Q`` for batches ``[beta_lo, beta_hi)``."""
    t_off = int(t_i) * int(atom_bytes)
    if int(Q) == 1:
        for beta in range(int(beta_lo), int(beta_hi)):
            if not batch_written[beta]:
                for _, dst in dev_bufs:
                    dst[0, beta].fill(0)
                continue
            b_base = beta * int(batch_stride_bytes)
            for dev_idx, dst in dev_bufs:
                off = b_base + dev_idx * int(dev_batch_stride_bytes) + t_off
                _rls._dispatch_pread_exact(fd, dst[0, beta], off, int(atom_bytes))
        return
    use_coalesce = (int(n_Gt) == 1) and (int(Q) * int(atom_bytes) <= 32 * 1024 * 1024)
    tmp = (
        np.empty((int(Q), int(c), int(g_tile)), dtype=dtype, order="C")
        if use_coalesce
        else None
    )
    q_tot_bytes = int(Q) * int(atom_bytes)
    for beta in range(int(beta_lo), int(beta_hi)):
        if not batch_written[beta]:
            for _, dst in dev_bufs:
                dst[:, beta].fill(0)
            continue
        b_base = beta * int(batch_stride_bytes)
        for dev_idx, dst in dev_bufs:
            dev_base = b_base + dev_idx * int(dev_batch_stride_bytes)
            if tmp is not None:
                _rls._dispatch_pread_exact(fd, tmp, dev_base, q_tot_bytes)
                for iq in range(int(Q)):
                    np.copyto(dst[iq, beta], tmp[iq])
            else:
                for iq in range(int(Q)):
                    off = dev_base + iq * int(q_slab_bytes) + t_off
                    _rls._dispatch_pread_exact(fd, dst[iq, beta], off, int(atom_bytes))


class _ZDiskSpillTilePrefetcher(CollectiveIOGuard):
    """Scoped handle for double-buffered async (``k_gt``-coalesced) tile reads from :class:`ZDiskSpill`."""

    def __init__(self, spill: "ZDiskSpill") -> None:
        self._spill = spill
        self._init_io_guard(
            io_path=spill._scratch.agree_key,
            io_stage_prefix="z_disk_spill",
            collective_close=True,
        )

    @property
    def _fd(self) -> int | None:
        return self._spill._fd

    @property
    def tiles_served_from_prefetch(self) -> int:
        return self._spill.tiles_served_from_prefetch

    @property
    def coalesced_windows_read(self) -> int:
        return self._spill.coalesced_windows_read

    @property
    def last_k_gt(self) -> int:
        return self._spill.last_k_gt

    def submit_tile(self, t: int, *, q_idx: int | None = None) -> tuple:
        return self._spill.submit_tile(t, q_idx=q_idx)

    def get_tile(self, token: tuple, *, agree: bool = True) -> dict:
        return self._spill.get_tile(token, agree=agree)

    def close(
        self,
        *,
        context_error: BaseException | None = None,
        agree: bool | None = None,
        suppress_error: bool = False,
        stage: str = "close_tile_pf",
    ) -> None:
        del stage
        do_agree = self._collective_close if agree is None else bool(agree)
        self._spill.close_tile_prefetcher(
            context_error=context_error,
            agree=do_agree,
            suppress_error=suppress_error,
        )


class ZDiskSpill(RankLocalScratchMixin):
    """Rank-local contiguous async POSIX scratch store for ``ZStore(placement='disk')``.

    Backed by :class:`RankLocalScratchFile` and process-wide shared bounded I/O pools
    (zero per-instance / per-tile ``ThreadPoolExecutor`` churn).

    **Layout C** per local device ``dev_idx``:
    ``(n_batch, Q, n_Gt, c, g_tile)`` (``complex128``, C-contiguous) with every
    batch slot 4 KiB-aligned (``batch_stride_bytes``).
    """

    _scratch_stage_prefix: str = "z_disk_spill"

    def __init__(
        self,
        *,
        n_batch: int,
        n_Gt: int,
        Q: int,
        c: int,
        g_tile: int,
        local_devices,
        scratch_dir: str | None = None,
        tag: str = "zstore",
        dtype=np.complex128,
        max_stage_bytes: int = _DEFAULT_QSPILL_STAGE_BYTES,
        stripe_workers: int = 4,
        async_write: bool = True,
        unlink_on_open: bool = True,
    ) -> None:
        self.n_batch = int(n_batch)
        self.n_Gt = int(n_Gt)
        self.Q = int(Q)
        self.c = int(c)
        self.g_tile = int(g_tile)
        if min(self.n_batch, self.n_Gt, self.Q, self.c, self.g_tile) <= 0:
            raise ValueError(
                f"ZDiskSpill dimensions must be > 0, got "
                f"(n_batch={self.n_batch}, n_Gt={self.n_Gt}, Q={self.Q}, "
                f"c={self.c}, g_tile={self.g_tile})"
            )
        dt = np.dtype(dtype)
        if not _is_native_byteorder(dt):
            raise ValueError(f"ZDiskSpill requires native-endian dtype, got {dt}")
        self.dtype = dt
        self.itemsize = int(dt.itemsize)
        self.local_devices = list(local_devices)
        if not self.local_devices:
            raise ValueError("ZDiskSpill requires at least one addressable local device")
        self._dev_to_idx = {dev: idx for idx, dev in enumerate(self.local_devices)}

        # Layout C: (n_batch, Q, n_Gt, c, g_tile)
        self.atom_bytes = self.c * self.g_tile * self.itemsize
        self.q_slab_bytes = self.n_Gt * self.atom_bytes
        self.batch_bytes = self.Q * self.q_slab_bytes
        self.dev_batch_stride_bytes = _qspill_align(self.batch_bytes)
        self.batch_stride_bytes = max(
            _QSPILL_ALIGN_BYTES, self.dev_batch_stride_bytes * len(self.local_devices),
        )
        self._total_file_bytes = self.n_batch * self.batch_stride_bytes

        safe_tag = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_"
            for ch in str(tag or "zstore")
        )[:32]
        self._scratch = RankLocalScratchFile(
            scratch_dir=scratch_dir,
            tag=safe_tag,
            agree_prefix="z_disk_spill",
            filename_prefix=f".lorrax_zstore_{safe_tag}",
            total_bytes=self._total_file_bytes,
            max_stage_bytes=max_stage_bytes,
            stripe_workers=stripe_workers,
            unlink_on_open=unlink_on_open,
        )
        self.path = self._scratch.path
        self._agree_path = self._scratch.agree_key
        self.max_stage_bytes = self._scratch.max_stage_bytes
        self._stripe_workers = self._scratch._stripe_workers
        self._async_write = bool(async_write)
        self._unlink_on_open = bool(unlink_on_open)

        self._batch_written: list[bool] = [False] * self.n_batch
        self.batches_prefetched: int = 0

        # Tile prefetcher state (runs on _get_shared_stripe_pool(), zero per-instance threads)
        self._tile_pf_open: bool = False
        self._tile_pf_max_inflight: int = 2
        self._tile_pf_io_threads: int = 4
        self._tile_pf_coalesce_bytes: int = _DEFAULT_ZSPILL_COALESCE_BYTES
        self._tile_pf_seq: int = 0
        self._tile_pf_pending: dict[int, tuple[list[Future], dict, int]] = {}
        # Active 1-q coalesced windows: (q_i, t0, k_gt) -> [futs, buf_map, remaining_set, drained_bool]
        self._tile_pf_windows: dict[tuple[int, int, int], list] = {}
        self._tiles_served_from_prefetch: int = 0
        self._coalesced_windows_read: int = 0
        self._last_k_gt: int = 1

    @property
    def nbytes_host(self) -> int:
        total = self._scratch.in_flight_write_bytes
        for _, buf_map, _ in self._tile_pf_pending.values():
            for arr in buf_map.values():
                total += int(getattr(arr, "nbytes", 0))
        for entry in self._tile_pf_windows.values():
            for arr in entry[1].values():
                total += int(getattr(arr, "nbytes", 0))
        return total

    @property
    def tiles_served_from_prefetch(self) -> int:
        return int(self._tiles_served_from_prefetch)

    @property
    def coalesced_windows_read(self) -> int:
        return int(self._coalesced_windows_read)

    @property
    def last_k_gt(self) -> int:
        return int(self._last_k_gt)

    def _resolve_dev_idx(self, dev) -> int:
        if isinstance(dev, (int, np.integer)):
            idx = int(dev)
            if idx < 0 or idx >= len(self.local_devices):
                raise IndexError(
                    f"ZDiskSpill dev_idx={idx} out of range [0, {len(self.local_devices)})"
                )
            return idx
        return self._dev_to_idx[dev]

    def _batch_dev_offset(self, beta: int, dev_idx: int) -> int:
        return int(beta) * self.batch_stride_bytes + int(dev_idx) * self.dev_batch_stride_bytes

    def _ensure_write_exec(self) -> SerialLane:
        """Return the per-file FIFO :class:`SerialLane` backed by the shared bounded I/O pool."""
        return self._scratch._write_lane

    def put_batch_strip_async(
        self,
        beta: int,
        dev,
        byte_offset_in_batch: int,
        host_strip: np.ndarray,
    ) -> None:
        """Asynchronously (or synchronously) write a contiguous byte strip into batch ``beta``."""
        beta_i = int(beta)
        if beta_i < 0 or beta_i >= self.n_batch:
            raise IndexError(
                f"ZDiskSpill.put_batch_strip_async beta={beta_i} out of bounds [0, {self.n_batch})"
            )
        dev_idx = self._resolve_dev_idx(dev)
        arr = np.asarray(host_strip, dtype=self.dtype)
        arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        nb = int(arr_c.nbytes)
        off_b = int(byte_offset_in_batch)
        if off_b < 0 or off_b + nb > self.batch_bytes:
            raise IndexError(
                f"ZDiskSpill.put_batch_strip_async [{off_b}:{off_b + nb}) "
                f"out of bounds for batch_bytes={self.batch_bytes}"
            )
        if nb == 0:
            return
        file_off = self._batch_dev_offset(beta_i, dev_idx) + off_b
        if not self._async_write:
            fd = self._ensure_open(record_err=True)
            if fd is None:
                return
            self._scratch.wait_reads_overlapping(file_off, file_off + nb)
            self._scratch.wait_writes_overlapping(file_off, file_off + nb)
            try:
                self._scratch._pwrite_direct_aware(
                    fd,
                    arr_c,
                    file_off,
                    nb,
                    stripe_pool=self._scratch.stripe_pool(nb),
                    evict=True,
                )
            except OSError as exc:
                # Sticky capture so sync writes agree across ranks in flush(agree=True) without deadlock.
                self._scratch.record_err(exc)
                return
            self._batch_written[beta_i] = True
            return
        fut = self._scratch.submit_write_segments(
            ((file_off, arr_c, nb),),
            evict=True,
            budget_cap=self.max_stage_bytes,
        )
        if fut is not None:
            self._batch_written[beta_i] = True

    def prefetch_batch(
        self,
        beta: int,
        *,
        max_bytes: int = _DEFAULT_QSPILL_STAGE_BYTES,
    ) -> None:
        """Issue bounded (``<= 512 MiB``) non-blocking readahead for the head of batch ``beta``."""
        beta_i = int(beta)
        if beta_i < 0 or beta_i >= self.n_batch:
            raise IndexError(
                f"ZDiskSpill.prefetch_batch beta={beta_i} out of bounds [0, {self.n_batch})"
            )
        if self._scratch.closed or self._scratch.fd is None:
            return
        ranges = tuple(
            (self._batch_dev_offset(beta_i, dev_idx), self.batch_bytes)
            for dev_idx in range(len(self.local_devices))
        )
        self._scratch.advise_willneed(ranges, max_bytes=max_bytes)
        self.batches_prefetched += 1

    def advise_batch_strip_willneed(
        self,
        beta: int,
        byte_offset_in_batch: int,
        nbytes: int,
    ) -> None:
        """Issue rolling bounded ``POSIX_FADV_WILLNEED`` for a future Pass-2 strip."""
        if self._scratch.closed or self._scratch.fd is None or int(nbytes) <= 0:
            return
        beta_i = int(beta)
        off_b = int(byte_offset_in_batch)
        nb = min(int(nbytes), self.batch_bytes - off_b, _DEFAULT_QSPILL_STAGE_BYTES)
        if nb <= 0 or off_b < 0:
            return
        ranges = tuple(
            (self._batch_dev_offset(beta_i, dev_idx) + off_b, nb)
            for dev_idx in range(len(self.local_devices))
        )
        self._scratch.advise_willneed(
            ranges,
            max_bytes=min(_DEFAULT_QSPILL_STAGE_BYTES, nb * max(1, len(self.local_devices))),
        )

    def submit_read_batch_strip(
        self,
        beta: int,
        dev,
        byte_offset_in_batch: int,
        shape: tuple[int, ...],
    ) -> tuple:
        """Submit a range-tracked async POSIX strip read for batch ``beta``."""
        beta_i = int(beta)
        if beta_i < 0 or beta_i >= self.n_batch:
            raise IndexError(
                f"ZDiskSpill.submit_read_batch_strip beta={beta_i} out of bounds [0, {self.n_batch})"
            )
        if self._scratch.closed:
            raise RuntimeError(f"ZDiskSpill({self.path!r}) is already closed")
        off_i = int(byte_offset_in_batch)
        sh_t = tuple(int(s) for s in shape)
        st_bytes = int(math.prod(sh_t)) * self.itemsize
        if off_i < 0 or off_i + st_bytes > self.batch_bytes:
            raise IndexError(
                f"ZDiskSpill.submit_read_batch_strip [{off_i}:{off_i + st_bytes}) "
                f"out of bounds for batch_bytes={self.batch_bytes}"
            )
        single_dev = dev is not None
        if single_dev:
            dev_idx = self._resolve_dev_idx(dev)
            targets = [(dev_idx, self.local_devices[dev_idx])]
        else:
            targets = list(enumerate(self.local_devices))

        for dev_idx, _ in targets:
            lo = self._batch_dev_offset(beta_i, dev_idx) + off_i
            self._scratch.wait_writes_overlapping(lo, lo + st_bytes)

        if self._scratch.fd is None or (not self._batch_written[beta_i]) or st_bytes == 0:
            if single_dev:
                return (None, np.zeros(sh_t, dtype=self.dtype, order="C"))
            return (
                None,
                {d: np.zeros(sh_t, dtype=self.dtype, order="C") for _, d in targets},
            )

        reads: list[tuple[int, np.ndarray, int]] = []
        if single_dev:
            dev_idx, _ = targets[0]
            buf = np.empty(sh_t, dtype=self.dtype, order="C")
            reads.append((self._batch_dev_offset(beta_i, dev_idx) + off_i, buf, st_bytes))
            fut = self._scratch.submit_read_segments(reads)
            return (fut, buf)
        buf_map: dict = {}
        for dev_idx, d_obj in targets:
            buf = np.empty(sh_t, dtype=self.dtype, order="C")
            buf_map[d_obj] = buf
            reads.append((self._batch_dev_offset(beta_i, dev_idx) + off_i, buf, st_bytes))
        fut = self._scratch.submit_read_segments(reads)
        return (fut, buf_map)

    def finish_read_batch_strip(
        self,
        token: tuple,
        *,
        agree: bool = False,
        raise_err: bool = True,
    ):
        """Complete a :meth:`submit_read_batch_strip` token (returns ``ndarray`` or ``{dev: ndarray}``)."""
        fut, result = token
        self._scratch.finish_read_future(
            fut,
            agree=agree,
            raise_err=raise_err,
            stage="z_disk_spill.read_strip",
        )
        return result

    def _tile_chunks(self, io_threads: int) -> list[tuple[int, int]]:
        n_tasks = max(1, min(int(io_threads), self.n_batch))
        edges = np.linspace(0, self.n_batch, n_tasks + 1, dtype=np.int64)
        return [
            (int(edges[i]), int(edges[i + 1]))
            for i in range(n_tasks)
            if int(edges[i + 1]) > int(edges[i])
        ]

    def _validate_tile_args(self, t: int, q_idx: int | None) -> tuple[int, int | None, int]:
        t_i = int(t)
        if t_i < 0 or t_i >= self.n_Gt:
            raise IndexError(f"ZDiskSpill tile t={t_i} out of bounds [0, {self.n_Gt})")
        if q_idx is not None:
            q_i = int(q_idx)
            if q_i < 0 or q_i >= self.Q:
                raise IndexError(f"ZDiskSpill q_idx={q_i} out of bounds [0, {self.Q})")
            return t_i, q_i, 1
        return t_i, None, self.Q

    def _evict_1q_window_dontneed(self, q_i: int, t0: int, k_gt: int) -> None:
        if self._scratch.closed or self._scratch.fd is None:
            return
        qt_off = int(q_i) * self.q_slab_bytes + int(t0) * self.atom_bytes
        win_bytes = int(k_gt) * self.atom_bytes
        ranges = tuple(
            (self._batch_dev_offset(beta, dev_idx) + qt_off, win_bytes)
            for beta in range(self.n_batch)
            if self._batch_written[beta]
            for dev_idx in range(len(self.local_devices))
        )
        if ranges:
            self._scratch.advise_dontneed(ranges)

    def _evict_multiq_tile_dontneed(self, t_i: int) -> None:
        if self._scratch.closed or self._scratch.fd is None:
            return
        t_off = int(t_i) * self.atom_bytes
        if self.n_Gt == 1:
            ranges = tuple(
                (self._batch_dev_offset(beta, dev_idx), self.batch_bytes)
                for beta in range(self.n_batch)
                if self._batch_written[beta]
                for dev_idx in range(len(self.local_devices))
            )
        else:
            ranges = tuple(
                (self._batch_dev_offset(beta, dev_idx) + iq * self.q_slab_bytes + t_off, self.atom_bytes)
                for beta in range(self.n_batch)
                if self._batch_written[beta]
                for dev_idx in range(len(self.local_devices))
                for iq in range(self.Q)
            )
        if ranges:
            self._scratch.advise_dontneed(ranges)

    def _extract_tile_from_window(self, win_buf_map: dict, k_gt: int, rel: int) -> dict:
        if int(k_gt) == 1:
            return {
                dev: arr.reshape(1, self.n_batch, self.c, self.g_tile)
                for dev, arr in win_buf_map.items()
            }
        from common.collectives import _parallel_copy_2d

        out: dict = {}
        rel_i = int(rel)
        for dev, arr in win_buf_map.items():
            tile = np.empty((1, self.n_batch, self.c, self.g_tile), dtype=self.dtype, order="C")
            src_view = arr[:, rel_i, :, :]
            if tile.nbytes >= (16 << 20):
                _parallel_copy_2d(tile[0], src_view)
            else:
                np.copyto(tile[0], src_view)
            out[dev] = tile
        return out

    def _submit_1q_window_tasks(
        self,
        fd: int,
        q_i: int,
        t0: int,
        k_gt: int,
        written_snap: tuple[bool, ...],
        dev_bufs: tuple[tuple[int, np.ndarray], ...],
        io_threads: int,
    ) -> list[Future]:
        """Submit leaf 1-q window read tasks onto the shared stripe pool (parallelizing both n_batch>1 and large n_batch==1)."""
        pool = _get_shared_stripe_pool()
        stripe_bytes = _effective_int_const(
            "_DEFAULT_STRIPE_BYTES", _DEFAULT_STRIPE_BYTES, _ORIG_DEFAULT_STRIPE_BYTES,
        )
        win_bytes = int(k_gt) * self.atom_bytes
        futs: list[Future] = []
        try:
            if self.n_batch == 1 and written_snap[0] and int(io_threads) > 1 and win_bytes > stripe_bytes:
                qt_off = int(q_i) * self.q_slab_bytes + int(t0) * self.atom_bytes
                step = max(1, stripe_bytes)
                for dev_idx, dst in dev_bufs:
                    mv = memoryview(dst[0]).cast("B")
                    base_off = dev_idx * self.dev_batch_stride_bytes + qt_off
                    for pos in range(0, win_bytes, step):
                        cnt = min(step, win_bytes - pos)
                        sub = np.frombuffer(mv[pos : pos + cnt], dtype=np.uint8)
                        futs.append(pool.submit(_rls._dispatch_pread_exact, fd, sub, base_off + pos, cnt))
            else:
                for b0, b1 in self._tile_chunks(max(1, int(io_threads))):
                    futs.append(
                        pool.submit(
                            _zspill_read_1q_window_chunk_worker,
                            fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                            self.q_slab_bytes, self.atom_bytes, q_i, t0, k_gt,
                            b0, b1, written_snap, dev_bufs,
                        )
                    )
        except BaseException:
            for f in futs:
                f.cancel()
            if futs:
                wait(futs)
            raise
        return futs

    def _drain_tile_futures(self, futs: list[Future], *, skip_cancelled: bool = False) -> None:
        if not futs:
            return
        try:
            for fut in futs:
                if skip_cancelled and fut.cancelled():
                    continue
                try:
                    fut.result()
                except BaseException as exc:  # noqa: BLE001
                    self._scratch.record_err(exc)
        finally:
            wait(futs)

    def _submit_multiq_tile_tasks(
        self,
        fd: int,
        t_i: int,
        written_snap: tuple[bool, ...],
        dev_bufs: tuple[tuple[int, np.ndarray], ...],
        io_threads: int,
    ) -> list[Future]:
        pool = _get_shared_stripe_pool()
        futs: list[Future] = []
        try:
            for b0, b1 in self._tile_chunks(max(1, int(io_threads))):
                futs.append(
                    pool.submit(
                        _zspill_read_multiq_tile_chunk_worker,
                        fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                        self.q_slab_bytes, self.atom_bytes, self.Q, self.n_Gt, t_i,
                        b0, b1, written_snap, dev_bufs, self.dtype, self.c, self.g_tile,
                    )
                )
        except BaseException:
            for f in futs:
                f.cancel()
            if futs:
                wait(futs)
            raise
        return futs

    def read_tile_host(
        self,
        t: int,
        q_idx: int | None = None,
        *,
        io_threads: int = 4,
        agree: bool = True,
    ) -> dict:
        """Read G-tile ``t`` (all ``Q`` or single ``q_idx``) across all ``n_batch`` batches via shared pool."""
        if self._scratch.closed:
            raise RuntimeError(f"ZDiskSpill({self.path!r}) is already closed")
        t_i, q_i, q_count = self._validate_tile_args(t, q_idx)
        self._scratch.drain_all_writes()
        self._scratch.drain_hints()

        tile_shape = (q_count, self.n_batch, self.c, self.g_tile)
        fd = self._scratch.fd
        if fd is None or (not any(self._batch_written)):
            buf_map = {
                dev: np.zeros(tile_shape, dtype=self.dtype, order="C")
                for dev in self.local_devices
            }
            self.check_errors(agree=agree, stage="z_disk_spill.read_tile")
            return buf_map

        written_snap = tuple(self._batch_written)
        threads = max(1, int(io_threads))
        per_batch_bytes = self.atom_bytes if q_i is not None else (self.Q * self.atom_bytes)
        total_bytes = self.n_batch * per_batch_bytes * len(self.local_devices)
        eff_threads = self._tile_pf_io_threads if self._tile_pf_open else threads
        stripe_bytes = _effective_int_const(
            "_DEFAULT_STRIPE_BYTES", _DEFAULT_STRIPE_BYTES, _ORIG_DEFAULT_STRIPE_BYTES,
        )

        if q_i is not None:
            win_map: dict = {}
            try:
                win_map = {
                    dev: np.empty((self.n_batch, 1, self.c, self.g_tile), dtype=self.dtype, order="C")
                    for dev in self.local_devices
                }
                dev_bufs = tuple((idx, win_map[dev]) for idx, dev in enumerate(self.local_devices))
                use_pool = (
                    (self._tile_pf_open and self.n_batch > 1)
                    or (threads > 1 and self.n_batch > 1 and total_bytes >= (1 << 20))
                    or (threads > 1 and self.n_batch == 1 and self.atom_bytes > stripe_bytes)
                )
                if use_pool:
                    futs = self._submit_1q_window_tasks(
                        fd, q_i, t_i, 1, written_snap, dev_bufs, eff_threads,
                    )
                    self._drain_tile_futures(futs)
                else:
                    _zspill_read_1q_window_chunk_worker(
                        fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                        self.q_slab_bytes, self.atom_bytes, q_i, t_i, 1,
                        0, self.n_batch, written_snap, dev_bufs,
                    )
            except BaseException as exc:  # noqa: BLE001
                self._scratch.record_err(exc)
            self._evict_1q_window_dontneed(q_i, t_i, 1)
            self.check_errors(agree=agree, stage="z_disk_spill.read_tile")
            return {
                dev: arr.reshape(1, self.n_batch, self.c, self.g_tile)
                for dev, arr in win_map.items()
            }

        buf_map = {}
        try:
            buf_map = {
                dev: np.empty(tile_shape, dtype=self.dtype, order="C")
                for dev in self.local_devices
            }
            dev_bufs = tuple((idx, buf_map[dev]) for idx, dev in enumerate(self.local_devices))
            use_pool = (
                (self._tile_pf_open and self.n_batch > 1)
                or (threads > 1 and self.n_batch > 1 and total_bytes >= (1 << 20))
            )
            if use_pool:
                futs = self._submit_multiq_tile_tasks(
                    fd, t_i, written_snap, dev_bufs, eff_threads,
                )
                self._drain_tile_futures(futs)
            else:
                _zspill_read_multiq_tile_chunk_worker(
                    fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                    self.q_slab_bytes, self.atom_bytes, self.Q, self.n_Gt, t_i,
                    0, self.n_batch, written_snap, dev_bufs, self.dtype, self.c, self.g_tile,
                )
        except BaseException as exc:  # noqa: BLE001
            self._scratch.record_err(exc)
        self._evict_multiq_tile_dontneed(t_i)
        self.check_errors(agree=agree, stage="z_disk_spill.read_tile")
        return buf_map

    def open_tile_prefetcher(
        self,
        *,
        max_inflight: int = 2,
        io_threads: int = 4,
        coalesce_bytes: int = _DEFAULT_ZSPILL_COALESCE_BYTES,
        host_avail_bytes: float | None = None,
        agree: bool = True,
    ) -> _ZDiskSpillTilePrefetcher:
        """Open the parallel async tile prefetcher (using shared bounded stripe pool)."""
        if self._scratch.closed:
            raise RuntimeError(f"ZDiskSpill({self.path!r}) is already closed")
        self.close_tile_prefetcher(suppress_error=True)
        self.flush(agree=bool(agree))
        self._tile_pf_max_inflight = max(1, int(max_inflight))
        self._tile_pf_io_threads = max(1, min(int(io_threads), int(self._stripe_workers)))
        self._tile_pf_coalesce_bytes = _resolve_zspill_coalesce_bytes(
            coalesce_bytes,
            atom_bytes=self.atom_bytes,
            host_avail_bytes=host_avail_bytes,
        )
        self._tiles_served_from_prefetch = 0
        self._coalesced_windows_read = 0
        self._last_k_gt = 1
        self._tile_pf_open = True
        return _ZDiskSpillTilePrefetcher(self)

    def _find_live_1q_window(self, q_i: int, t_i: int) -> tuple[int, int, int] | None:
        for wkey in self._tile_pf_windows:
            wq, wt0, wk = wkey
            if wq == q_i and wt0 <= t_i < (wt0 + wk):
                return wkey
        return None

    def submit_tile(self, t: int, q_idx: int | None = None) -> tuple:
        """Schedule async background read for G-tile ``(t, q_idx)`` (with ``k_gt`` coalescing for 1-``q``)."""
        if self._scratch.closed:
            raise RuntimeError(f"ZDiskSpill({self.path!r}) is already closed")
        t_i, q_i, q_count = self._validate_tile_args(t, q_idx)
        self._tile_pf_seq += 1
        seq = self._tile_pf_seq
        if not self._tile_pf_open:
            return ("deferred", seq, t_i, q_i)

        fd = self._scratch.fd
        if q_i is not None:
            existing = self._find_live_1q_window(q_i, t_i)
            if existing is not None:
                return ("window", existing, t_i, q_i)
            active_slots = len(self._tile_pf_windows) + len(self._tile_pf_pending)
            if active_slots >= self._tile_pf_max_inflight:
                return ("deferred", seq, t_i, q_i)
            one_tile_bytes = max(1, len(self.local_devices) * self.n_batch * self.atom_bytes)
            coalesce_cap = max(1, int(self._tile_pf_coalesce_bytes))
            k_gt = min(self.n_Gt - t_i, max(1, int(coalesce_cap // one_tile_bytes)))
            self._last_k_gt = k_gt
            wkey = (q_i, t_i, k_gt)
            win_shape = (self.n_batch, k_gt, self.c, self.g_tile)
            if fd is None or (not any(self._batch_written)):
                buf_map = {
                    dev: np.zeros(win_shape, dtype=self.dtype, order="C")
                    for dev in self.local_devices
                }
                self._tile_pf_windows[wkey] = [[], buf_map, set(range(t_i, t_i + k_gt)), False]
                return ("window", wkey, t_i, q_i)
            try:
                buf_map = {
                    dev: np.empty(win_shape, dtype=self.dtype, order="C")
                    for dev in self.local_devices
                }
                dev_bufs = tuple((idx, buf_map[dev]) for idx, dev in enumerate(self.local_devices))
                written_snap = tuple(self._batch_written)
                futs = self._submit_1q_window_tasks(
                    fd, q_i, t_i, k_gt, written_snap, dev_bufs, self._tile_pf_io_threads,
                )
                self._tile_pf_windows[wkey] = [futs, buf_map, set(range(t_i, t_i + k_gt)), False]
                return ("window", wkey, t_i, q_i)
            except BaseException as exc:  # noqa: BLE001
                self._scratch.record_err(exc)
                return ("deferred", seq, t_i, q_i)

        # Multi-q (q_idx is None)
        active_slots = len(self._tile_pf_windows) + len(self._tile_pf_pending)
        if active_slots >= self._tile_pf_max_inflight:
            return ("deferred", seq, t_i, q_i)
        tile_shape = (q_count, self.n_batch, self.c, self.g_tile)
        if fd is None or (not any(self._batch_written)):
            buf_map = {
                dev: np.zeros(tile_shape, dtype=self.dtype, order="C")
                for dev in self.local_devices
            }
            self._tile_pf_pending[seq] = ([], buf_map, t_i)
            return ("prefetched", seq, t_i, q_i)
        try:
            buf_map = {
                dev: np.empty(tile_shape, dtype=self.dtype, order="C")
                for dev in self.local_devices
            }
            dev_bufs = tuple((idx, buf_map[dev]) for idx, dev in enumerate(self.local_devices))
            futs = self._submit_multiq_tile_tasks(
                fd, t_i, tuple(self._batch_written), dev_bufs, self._tile_pf_io_threads,
            )
            self._tile_pf_pending[seq] = (futs, buf_map, t_i)
            return ("prefetched", seq, t_i, q_i)
        except BaseException as exc:  # noqa: BLE001
            self._scratch.record_err(exc)
            return ("deferred", seq, t_i, q_i)

    def get_tile(self, token: tuple, *, agree: bool = True) -> dict:
        """Complete a :meth:`submit_tile` token and return ``{dev: np.ndarray}``."""
        kind, key_or_seq, t_i, q_i = token
        if kind == "window":
            wkey = key_or_seq
            entry = self._tile_pf_windows.get(wkey)
            if entry is not None:
                futs, win_buf_map, remaining, drained = entry
                if not drained:
                    self._drain_tile_futures(futs)
                    entry[0] = []
                    entry[3] = True
                    self._coalesced_windows_read += 1
                self.check_errors(agree=agree, stage="z_disk_spill.read_tile")
                wq, wt0, wk = wkey
                out = self._extract_tile_from_window(win_buf_map, wk, t_i - wt0)
                remaining.discard(t_i)
                if not remaining:
                    self._tile_pf_windows.pop(wkey, None)
                    self._evict_1q_window_dontneed(wq, wt0, wk)
                self._tiles_served_from_prefetch += 1
                return out
        elif kind == "prefetched":
            entry_p = self._tile_pf_pending.pop(key_or_seq, None)
            if entry_p is not None:
                futs, buf_map, tile_idx = entry_p
                self._drain_tile_futures(futs)
                self._evict_multiq_tile_dontneed(tile_idx)
                self.check_errors(agree=agree, stage="z_disk_spill.read_tile")
                self._tiles_served_from_prefetch += 1
                return buf_map
        return self.read_tile_host(
            t_i, q_idx=q_i, io_threads=self._tile_pf_io_threads, agree=agree,
        )

    def close_tile_prefetcher(
        self,
        *,
        context_error: BaseException | None = None,
        suppress_error: bool = False,
        agree: bool = True,
    ) -> None:
        """Drain all pending tile prefetcher futures (shared pool stays live)."""
        self._tile_pf_open = False
        pending = list(self._tile_pf_pending.values())
        self._tile_pf_pending.clear()
        windows = list(self._tile_pf_windows.values())
        self._tile_pf_windows.clear()
        all_futs: list[Future] = []
        for futs, _, _ in pending:
            for f in futs:
                f.cancel()
            all_futs.extend(futs)
        for entry in windows:
            for f in entry[0]:
                f.cancel()
            all_futs.extend(entry[0])
        self._drain_tile_futures(all_futs, skip_cancelled=True)
        self._scratch.drain_hints()
        if suppress_error:
            return
        if agree:
            self.agree_io("close_tile_pf", context_error=context_error)
        elif context_error is None:
            err = self.current_io_error()
            if err is not None:
                raise err

    def _drain_io_workers(self) -> None:
        self.close_tile_prefetcher(suppress_error=True, agree=False)

    def _release_io_resources(self) -> None:
        for i in range(len(self._batch_written)):
            self._batch_written[i] = False


__all__ = [
    "QDiskSpill",
    "ZDiskSpill",
    "_DEFAULT_QSPILL_STAGE_BYTES",
    "_DEFAULT_QSPILL_STRIP_BYTES",
    "_DEFAULT_STRIPE_BYTES",
    "_DEFAULT_ZSPILL_COALESCE_BYTES",
    "_DIAG_CLUSTER_GAP_BYTES",
    "_DIAG_CLUSTER_MAX_BYTES",
    "_MAX_ZSPILL_COALESCE_BYTES",
    "_QSPILL_ALIGN_BYTES",
    "_QSPILL_RMW_STRIP_BYTES",
    "_ZSPILL_SUBSTRIPE_ATOM_BYTES",
    "_ZDiskSpillTilePrefetcher",
    "_diag_byte_clusters",
    "_dispatch_pread_exact",
    "_dispatch_pwrite_exact",
    "_is_native_byteorder",
    "_pread_exact",
    "_pread_parallel",
    "_pwrite_exact",
    "_pwrite_parallel",
    "_qspill_align",
    "_qspill_fadvise_dontneed",
    "_qspill_fadvise_willneed",
    "_qspill_ordered_local_devices",
    "_qspill_resolve_local_shape",
    "_qspill_write_box_worker",
    "_qspill_write_cols_worker",
    "_resolve_zspill_coalesce_bytes",
    "_zspill_read_1q_window_chunk_worker",
    "_zspill_read_multiq_tile_chunk_worker",
    "prestripe_new_file",
]
