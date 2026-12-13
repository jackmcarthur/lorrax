"""Disk-backed GN/HL-PPM & MPA pole store and reader over shared ``SlabIO``.

Eliminates multi-tens-of-GB per-rank Host RAM retention for fitted screening
poles (``Omega``, ``B``, optional ``B_odd``, and bit-packed ``valid_mask``) on
large-centroid runs (e.g. ``-59.0 GB/rank = -236 GB/node`` on 80 Ry 86.9k
``P=16``) while preserving bit-exact (``0.0 eV``) parity with in-memory
:class:`gw.mpa.sigma.MemoryPoleSource`.

On-disk layout
--------------
Every dataset is stored in rank-local contiguous layout:

* ``Omega``: ``(n_p, n_q, P, ml, nl)`` (``float64`` or ``complex128``)
* ``B``: ``(n_p, n_q, P, ml, nl)`` (``complex128``)
* ``B_odd`` (optional): ``(n_p, n_q, P, ml, nl)`` (``complex128``)
* ``valid_mask_bits`` (optional): ``(n_q, P, ml, ceil(nl / 32))`` (``int32``)

sharded at ``P(None, None, ('x', 'y'), None, None)`` (3-D ``valid_mask_bits``
at ``P(None, ('x', 'y'), None, None)``), where ``ml = mu_pad // px``,
``nl = mu_pad // py``, and ``P = px * py``.  Every dtype belongs strictly to
the native ``phdf5`` FFI table (``f32/f64/s32/s64/c64/c128``, zero C++ diffs).
Converting between ``P(None, 'x', 'y')`` / ``P(None, None, 'x', 'y')`` and
rank-local slabs is a zero-communication metadata reshape inside ``shard_map``.
Writes stream in ``<= 64 MiB/rank`` contiguous row strips and reads stream in
``<= 256 MiB/rank`` bounded strips via :class:`file_io.slab_io.SlabIO` with
``expected_bytes=`` Lustre prestriping and DVS protection.
"""
from __future__ import annotations

import atexit
import itertools
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import collectives as _coll
from common.log import get_logger
from runtime.env_flags import ANNOUNCED as _ENV_ANNOUNCED, ENV_FALSE, ENV_TRUE

log = get_logger(__name__)

_ENV_DISK_POLES = "LORRAX_DISK_POLES"
_WRITE_STRIP_CAP_BYTES = 64 * 1024 * 1024
_READ_STRIP_CAP_BYTES = 256 * 1024 * 1024
_CONTIG_MIN_RUN_BYTES = 2 * 1024 * 1024
_CPU_SCAN_CHUNK_BYTES = 16 * 1024 * 1024

_SEQ_LOCK = threading.Lock()
_SCRATCH_SEQ = itertools.count(1)
_OWNED_SCRATCH_PATHS: set[str] = set()


def _atexit_unlink_scratch() -> None:
    """Best-effort cleanup of owned scratch pole files on abrupt process exit."""
    with _SEQ_LOCK:
        paths = list(_OWNED_SCRATCH_PATHS)
        _OWNED_SCRATCH_PATHS.clear()
    for p in paths:
        try:
            if os.path.lexists(p):
                os.unlink(p)
        except OSError:
            pass


atexit.register(_atexit_unlink_scratch)


def _register_scratch_path(path: str) -> None:
    with _SEQ_LOCK:
        _OWNED_SCRATCH_PATHS.add(os.path.abspath(str(path)))


def _unregister_and_unlink(path: str | None, *, owned: bool) -> None:
    if not path:
        return
    abs_p = os.path.abspath(str(path))
    with _SEQ_LOCK:
        _OWNED_SCRATCH_PATHS.discard(abs_p)
    if not owned:
        return
    # SlabIO.close() already completes collective MPI-IO close across all ranks,
    # so rank 0 can unlink without entering a new collective.
    try:
        is_r0 = int(jax.process_index()) == 0
    except Exception:  # noqa: BLE001
        is_r0 = True
    if is_r0:
        try:
            if os.path.lexists(abs_p):
                os.unlink(abs_p)
        except OSError:
            pass


def disk_poles_policy(*, print_fn=print) -> str:
    """Resolve ``LORRAX_DISK_POLES`` tri-state override: ``'auto'``, ``'on'``, or ``'off'``."""
    raw = os.environ.get(_ENV_DISK_POLES)
    if raw is None or not raw.strip():
        return "auto"
    tok = raw.strip().lower()
    if tok == "auto":
        return "auto"
    if tok in ENV_TRUE:
        return "on"
    if tok in ENV_FALSE:
        return "off"
    key = (_ENV_DISK_POLES, raw)
    if key not in _ENV_ANNOUNCED:
        _ENV_ANNOUNCED.add(key)
        print_fn(
            f"  *** LORRAX SANITY: {_ENV_DISK_POLES}={raw!r} is not recognised.  "
            f"Accepted: auto, {'/'.join(ENV_TRUE)} (on), {'/'.join(ENV_FALSE)} (off).  "
            "Treating it as 'auto'. ***"
        )
    return "auto"


def make_disk_pole_scratch_path(
    tmp_dir: str,
    *,
    tag: str = "gn_ppm",
    expected_bytes: int = 0,
) -> str:
    """Allocate a deterministic, rank-identical scratch HDF5 path under ``tmp_dir``."""
    from file_io.paths import DVS_COLLECTIVE_LIMIT, dvs_reason

    base_dir = os.path.abspath(str(tmp_dir))
    os.makedirs(base_dir, exist_ok=True)
    with _SEQ_LOCK:
        seq = next(_SCRATCH_SEQ)
    safe_tag = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(tag))
    job_raw = os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID") or ""
    job_tag = "".join(ch for ch in job_raw if ch.isalnum() or ch in ("_", "-"))
    prefix = f"disk_poles_{safe_tag}_{job_tag}_{seq}" if job_tag else f"disk_poles_{safe_tag}_{seq}"
    path = os.path.join(base_dir, f"{prefix}.scratch.h5")
    reason = dvs_reason(path)
    if reason is not None and int(expected_bytes) > DVS_COLLECTIVE_LIMIT:
        raise RuntimeError(
            f"GATE disk_poles_on_dvs: DiskPoleStore scratch file {path} requires "
            f"{int(expected_bytes) / 1e9:.1f} GB and {reason}; DVS serves collective "
            f"writes at stripe width 1 (limit {DVS_COLLECTIVE_LIMIT / 1e9:.1f} GB); "
            "fix: place tmp/ on striped scratch (Perlmutter: $PSCRATCH)."
        )
    return path


# ---------------------------------------------------------------------------
# Bit-packing for valid_mask (bool <-> int32, natively supported by phdf5 kS32)
# ---------------------------------------------------------------------------

_BIT_SHIFTS_U32 = np.arange(32, dtype=np.uint32)
_BIT_MASKS_U32 = (np.uint32(1) << _BIT_SHIFTS_U32)


def n_bitpack_words(nl: int) -> int:
    """Number of 32-bit words needed to bit-pack ``nl`` booleans."""
    return max(1, (int(nl) + 31) // 32)


def pack_bool_mask_bits_np(mask_bool: np.ndarray) -> np.ndarray:
    """Bit-pack boolean array ``(..., nl)`` into ``(..., ceil(nl / 32))`` ``int32``."""
    arr = np.asarray(mask_bool, dtype=np.bool_)
    nl = int(arr.shape[-1])
    n_words = n_bitpack_words(nl)
    pad = n_words * 32 - nl
    if pad:
        pad_width = [(0, 0)] * (arr.ndim - 1) + [(0, pad)]
        arr = np.pad(arr, pad_width, mode="constant", constant_values=False)
    grouped = arr.reshape(arr.shape[:-1] + (n_words, 32))
    packed_u32 = np.bitwise_or.reduce(
        grouped.astype(np.uint32) << _BIT_SHIFTS_U32, axis=-1
    )
    return np.ascontiguousarray(packed_u32.view(np.int32))


def unpack_bool_mask_bits_np(
    words_i32: np.ndarray,
    *,
    col_start: int = 0,
    n_cols: int,
    word_start: int = 0,
) -> np.ndarray:
    """Unpack ``int32`` bitwords covering ``[word_start, ...)`` into bool ``(..., n_cols)``."""
    w = np.asarray(words_i32, dtype=np.int32).view(np.uint32)
    bits = ((w[..., None] >> _BIT_SHIFTS_U32) & np.uint32(1)).astype(np.bool_)
    flat = bits.reshape(w.shape[:-1] + (w.shape[-1] * 32,))
    bit_off = int(col_start) - int(word_start) * 32
    return np.ascontiguousarray(flat[..., bit_off : bit_off + int(n_cols)])


@lru_cache(maxsize=32)
def _pack_bool_strip_program(mesh_xy: Mesh, strip_rows: int, nl: int):
    """Cached ``shard_map`` slicing ``[r0:r0+strip_rows]`` from 1-q bool face -> ``int32`` words."""
    sr = int(strip_rows)
    n_c = int(nl)
    n_words = n_bitpack_words(n_c)
    pad = n_words * 32 - n_c
    shifts = jnp.arange(32, dtype=jnp.uint32)

    def _local(mask_1q, r0):
        sl = jax.lax.dynamic_slice_in_dim(mask_1q, r0, sr, axis=1)  # (1, sr, nl)
        if pad:
            sl = jnp.pad(sl, ((0, 0), (0, 0), (0, pad)), constant_values=False)
        grouped = sl.reshape((1, sr, n_words, 32)).astype(jnp.uint32)
        packed = jnp.sum(grouped << shifts, axis=-1, dtype=jnp.uint32)
        words_i32 = jax.lax.bitcast_convert_type(packed, jnp.int32)
        return words_i32[:, None, :, :]  # (1, 1, sr, n_words)

    sm = jax.shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, ("x", "y"), None, None),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)))


@lru_cache(maxsize=32)
def _unpack_bool_strip_program(mesh_xy: Mesh, n_cols: int, bit_off: int):
    """Cached ``shard_map`` unpacking ``(1, 1, sr, w_cnt)`` ``int32`` words -> ``(1, sr, n_cols)`` bool."""
    nc = int(n_cols)
    bo = int(bit_off)
    shifts = jnp.arange(32, dtype=jnp.uint32)

    def _local(words_4d):
        w = jax.lax.bitcast_convert_type(words_4d[:, 0, :, :], jnp.uint32)  # (1, sr, w_cnt)
        bits = ((w[..., None] >> shifts) & jnp.uint32(1)).astype(jnp.bool_)
        flat = bits.reshape((w.shape[0], w.shape[1], w.shape[2] * 32))
        return jax.lax.dynamic_slice_in_dim(flat, bo, nc, axis=2)

    sm = jax.shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=P(None, ("x", "y"), None, None),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))


# ---------------------------------------------------------------------------
# Zero-comm shard_map converters between face P(..., 'x', 'y') and rank slabs
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _face_1q_strip_to_rank_slab_program(mesh_xy: Mesh, strip_rows: int):
    """Extract local rows ``[r0:r0+strip_rows]`` from ``(1, mu, nu)`` -> ``(1, 1, P, sr, nl)``."""
    sr = int(strip_rows)

    def _local(arr_1q, r0):
        sl = jax.lax.dynamic_slice_in_dim(arr_1q, r0, sr, axis=1)  # (1, sr, nl)
        return sl[None, :, None, :, :]  # (1, 1, 1, sr, nl)

    sm = jax.shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, None, ("x", "y"), None, None),
        check_vma=False,
    )
    return jax.jit(
        sm,
        out_shardings=NamedSharding(mesh_xy, P(None, None, ("x", "y"), None, None)),
    )


@lru_cache(maxsize=64)
def _face_4d_strip_to_rank_slab_program(mesh_xy: Mesh, strip_rows: int):
    """Extract local ``[p, q, r0:r0+sr, :]`` from 4D ``(n_p, n_q, mu, nu)`` -> ``(1, 1, P, sr, nl)``."""
    sr = int(strip_rows)

    def _local(arr_4d, p_idx, q_idx, r0):
        pq = jax.lax.dynamic_slice(
            arr_4d, (p_idx, q_idx, r0, jnp.int32(0)), (1, 1, sr, arr_4d.shape[3])
        )  # (1, 1, sr, nl)
        return pq[:, :, None, :, :]  # (1, 1, 1, sr, nl)

    sm = jax.shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, None, "x", "y"), P(), P(), P()),
        out_specs=P(None, None, ("x", "y"), None, None),
        check_vma=False,
    )
    return jax.jit(
        sm,
        out_shardings=NamedSharding(mesh_xy, P(None, None, ("x", "y"), None, None)),
    )


@lru_cache(maxsize=32)
def _sharded_zeros_4d_program(mesh_xy: Mesh, shape_4d: tuple[int, int, int, int], dtype):
    """Allocate a zero-filled 4D ``P(None, None, 'x', 'y')`` array directly on devices."""
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    n_p, n_q, mu_s, nu_s = (int(v) for v in shape_4d)
    loc = (n_p, n_q, mu_s // px, nu_s // py)
    jdt = jnp.dtype(dtype)
    sh_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def _zeros():
        return jnp.zeros(loc, dtype=jdt)

    sm = jax.shard_map(_zeros, mesh=mesh_xy, in_specs=(), out_specs=P(None, None, "x", "y"), check_vma=False)
    return jax.jit(sm, out_shardings=sh_4d)


@lru_cache(maxsize=64)
def _rank_slab_insert_4d_program(mesh_xy: Mesh, col_slice_width: int | None = None):
    """Insert ``(np_s, nq_s, P, h, w_in)`` rank slab into donated ``(n_p, n_q, px*S_mu, py*S_nu)``."""
    cw = None if col_slice_width is None else int(col_slice_width)
    sh_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def _local(dst, slab, p0, q0, r_rel, col_off):
        src = slab[:, :, 0, :, :]  # (np_s, nq_s, h, w_in)
        if cw is not None:
            src = jax.lax.dynamic_slice_in_dim(src, col_off, cw, axis=3)
        return jax.lax.dynamic_update_slice(dst, src, (p0, q0, r_rel, jnp.int32(0)))

    sm = jax.shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(
            P(None, None, "x", "y"),
            P(None, None, ("x", "y"), None, None),
            P(), P(), P(), P(),
        ),
        out_specs=P(None, None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, donate_argnums=(0,), out_shardings=sh_4d)


@lru_cache(maxsize=32)
def _rank_slab_to_face_3d_program(mesh_xy: Mesh, col_slice_width: int | None = None):
    """Convert ``(1, 1, P, h, w_in)`` rank slab -> ``(1, px*h, py*w_out)`` at ``P(None, 'x', 'y')``."""
    cw = None if col_slice_width is None else int(col_slice_width)
    sh_3d = NamedSharding(mesh_xy, P(None, "x", "y"))

    def _local(slab, col_off):
        src = slab[0, :, 0, :, :]  # (1, h, w_in)
        if cw is not None:
            src = jax.lax.dynamic_slice_in_dim(src, col_off, cw, axis=2)
        return src

    sm = jax.shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, None, ("x", "y"), None, None), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=sh_3d)


def _adaptive_strip_rows(
    *,
    op: str,
    ml: int,
    nl: int,
    itemsize: int,
    nranks: int,
    hard_cap: int,
) -> int:
    """Compute deterministic per-rank strip height (rows) bounded by ``adaptive_chunk_bytes``."""
    from file_io.slab_io import adaptive_chunk_bytes

    row_bytes = max(1, int(nl) * int(itemsize))
    local_total = max(1, int(ml) * row_bytes)
    dec = adaptive_chunk_bytes(
        op=op,
        local_bytes=local_total,
        row_bytes=row_bytes,
        nranks=max(1, int(nranks)),
        hard_cap=int(hard_cap),
        is_1d_sharded=True,
    )
    budget = max(row_bytes, min(int(dec.chunk_bytes), int(hard_cap)))
    return max(1, min(int(ml), budget // row_bytes))


def _local_shards_as_numpy(arr: jax.Array, *, squeeze_4d_to_2d: bool = True) -> dict:
    """Extract THIS process's local shards as NumPy arrays (zero all-gather; strip-bounded)."""
    out: dict = {}
    for sh in arr.addressable_shards:
        buf = np.asarray(sh.data)
        if squeeze_4d_to_2d:
            # (1, 1, 1, h, w) -> (h, w) or (1, 1, h, w) -> (h, w)
            buf = buf.reshape(buf.shape[-2], buf.shape[-1])
        out[sh.device] = buf
    return out


def _delete_array(arr) -> None:
    if isinstance(arr, jax.Array) and not arr.is_deleted():
        arr.delete()


@dataclass(frozen=True)
class _DiskFieldDescriptor:
    """Zero-byte metadata shim exposing ``.shape``, ``.dtype``, ``.ndim`` for ``DiskPoleSource``."""

    shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)


# ---------------------------------------------------------------------------
# DiskPoleStore — writable/mutable POSIX/SlabIO pole scratch store (screening -> PPM)
# ---------------------------------------------------------------------------


class _PosixPoleIO:
    """Lightweight rank-local POSIX fd handle for contiguous ``DiskPoleStore`` datasets."""

    def __init__(self, fd: int, mode: str, offsets: dict[str, int]) -> None:
        self.fd: int | None = int(fd)
        self.mode = str(mode)
        self.offsets = dict(offsets)

    def fsync(self) -> None:
        if self.fd is not None and self.mode != "r":
            os.fsync(self.fd)

    def close(self) -> None:
        fd = self.fd
        self.fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


class DiskPoleStore:
    """Scratch POSIX / ``SlabIO`` store holding raw/finalized GN/HL-PPM or MPA poles on disk.

    Datasets (all rank-local contiguous, native ``phdf5`` dtypes only):
      * ``Omega``: ``(n_p, n_q, P, ml, nl)`` (``float64`` or ``complex128``)
      * ``B``: ``(n_p, n_q, P, ml, nl)`` (``complex128``)
      * ``B_odd`` (if ``ordered``): ``(n_p, n_q, P, ml, nl)`` (``complex128``)
      * ``valid_mask_bits`` (if ``has_valid``): ``(n_q, P, ml, ceil(nl/32))`` (``int32``)

    When ``use_posix`` is enabled (default ``None`` = auto when native byteorder
    and host headroom suffices), pre-allocates contiguous HDF5 datasets on rank 0
    with ``ALLOC_TIME_EARLY`` + ``FILL_TIME_NEVER`` and writes each rank's
    disjoint byte block asynchronously on a ``max_workers=1`` background thread
    using pure POSIX ``os.pwritev``/``os.pwrite`` (ZERO MPI / HDF5 / JAX / NCCL
    on the worker thread), overlapping ``q`` writes behind ``q + 1`` probe Dyson
    while keeping the file 100% standard contiguous HDF5 readable by both POSIX
    ``os.preadv`` and ``SlabIO``.  Automatically falls back to ``SlabIO`` when
    ``use_posix=False``, host RAM headroom is tight, or datasets are non-contiguous.
    """

    def __init__(
        self,
        path: str,
        *,
        n_p: int,
        n_q: int,
        n_mu_pad: int,
        mesh_xy: Mesh,
        omega_dtype=np.float64,
        ordered: bool = False,
        has_valid: bool = True,
        owned: bool = True,
        write_strip_cap_bytes: int = _WRITE_STRIP_CAP_BYTES,
        read_strip_cap_bytes: int = _READ_STRIP_CAP_BYTES,
        use_posix: bool | None = None,
        host_avail_bytes: float | None = None,
    ) -> None:
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        if int(n_mu_pad) % px != 0 or int(n_mu_pad) % py != 0:
            raise ValueError(
                f"DiskPoleStore: n_mu_pad={n_mu_pad} must be divisible by mesh ({px}, {py})"
            )
        self.path = os.path.abspath(str(path))
        self.n_p = int(n_p)
        self.n_q = int(n_q)
        self.n_mu_pad = int(n_mu_pad)
        self.mesh_xy = mesh_xy
        self.px = px
        self.py = py
        self.world = px * py
        self.ml = self.n_mu_pad // px
        self.nl = self.n_mu_pad // py
        self.n_words = n_bitpack_words(self.nl)
        self.omega_dtype = np.dtype(omega_dtype)
        self.b_dtype = np.dtype(np.complex128)
        self.ordered = bool(ordered)
        self.has_valid = bool(has_valid)
        self.owned = bool(owned)
        self.write_strip_cap_bytes = max(4096, int(write_strip_cap_bytes))
        self.read_strip_cap_bytes = max(4096, int(read_strip_cap_bytes))
        self.sharding_3d = NamedSharding(mesh_xy, P(None, "x", "y"))
        self.sharding_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        self.sharding_rank_5d = NamedSharding(mesh_xy, P(None, None, ("x", "y"), None, None))
        self.sharding_rank_4d = NamedSharding(mesh_xy, P(None, ("x", "y"), None, None))
        self._use_posix: bool | None = None if use_posix is None else bool(use_posix)
        self._host_avail_bytes: float | None = (
            None if host_avail_bytes is None else float(host_avail_bytes)
        )
        idx_map = self.sharding_rank_5d.addressable_devices_indices_map(
            (1, 1, self.world, self.ml, self.nl)
        )
        ordered_devs = _coll._ordered_local_devices(self.sharding_rank_5d, list(idx_map.keys()))
        self._local_dev_ranks: list[tuple[object, int]] = [
            (dev, int(idx_map[dev][2].start or 0)) for dev in ordered_devs
        ]
        per_dev_1q = (
            self.ml * self.nl * (
                int(self.omega_dtype.itemsize)
                + int(self.b_dtype.itemsize) * (2 if self.ordered else 1)
            )
            + (self.ml * self.n_words * 4 if self.has_valid else 0)
        )
        self._stage_1q_bytes: int = len(self._local_dev_ranks) * per_dev_1q
        self._io = None
        self._io_mode: str | None = None
        self._posix_offsets: dict[str, int] | None = None
        self._posix_fd: int | None = None
        self._posix_executor: ThreadPoolExecutor | None = None
        self._posix_pending_fut = None
        self._posix_bufs: dict[str, dict] | None = None
        self._posix_write_active: bool = False
        self._released = False
        if self.owned:
            _register_scratch_path(self.path)

    @property
    def posix_write_active(self) -> bool:
        """True while the pure-POSIX async background writer is open."""
        return bool(self._posix_write_active)

    @property
    def posix_offsets(self) -> dict[str, int] | None:
        """Cached contiguous HDF5 dataset byte offsets when POSIX I/O is active."""
        return None if self._posix_offsets is None else dict(self._posix_offsets)

    def _dataset_specs(self) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
        ds_shape = (self.n_p, self.n_q, self.world, self.ml, self.nl)
        specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {
            "Omega": (ds_shape, self.omega_dtype),
            "B": (ds_shape, self.b_dtype),
        }
        if self.ordered:
            specs["B_odd"] = (ds_shape, self.b_dtype)
        if self.has_valid:
            specs["valid_mask_bits"] = (
                (self.n_q, self.world, self.ml, self.n_words),
                np.dtype(np.int32),
            )
        return specs

    def _posix_row_offset(
        self,
        offsets: dict[str, int],
        name: str,
        *,
        p_idx: int,
        q_idx: int,
        rank_idx: int,
        r0: int = 0,
    ) -> int:
        if name == "valid_mask_bits":
            row_bytes = self.n_words * 4
            tile_bytes = self.ml * row_bytes
            return (
                int(offsets[name])
                + (int(q_idx) * self.world + int(rank_idx)) * tile_bytes
                + int(r0) * row_bytes
            )
        dt = self.omega_dtype if name == "Omega" else self.b_dtype
        row_bytes = self.nl * int(dt.itemsize)
        tile_bytes = self.ml * row_bytes
        return (
            int(offsets[name])
            + (((int(p_idx) * self.n_q) + int(q_idx)) * self.world + int(rank_idx)) * tile_bytes
            + int(r0) * row_bytes
        )

    def _can_use_posix_write(self) -> bool:
        from file_io.restart_bundle import _is_native_byteorder

        if self._use_posix is False:
            return False
        if not (_is_native_byteorder(self.omega_dtype) and _is_native_byteorder(self.b_dtype)):
            return False
        if self._use_posix is True:
            return True
        if self._host_avail_bytes is None:
            return True
        min_avail = float(
            np.min(
                _coll.all_gather_processes(
                    np.asarray([float(self._host_avail_bytes)], dtype=np.float64)
                )
            )
        )
        stage_f = float(self._stage_1q_bytes)
        need_host = max(1.25 * stage_f, stage_f + min(stage_f, 256.0 * 1024 * 1024))
        return min_avail >= need_host

    def _ensure_posix_1q_bufs(self) -> dict[str, dict]:
        if self._posix_bufs is not None:
            return self._posix_bufs
        bufs: dict[str, dict] = {"Omega": {}, "B": {}}
        if self.has_valid:
            bufs["valid_mask_bits"] = {}
        if self.ordered:
            bufs["B_odd"] = {}
        for dev, _ in self._local_dev_ranks:
            om_b = np.empty((1, self.ml, self.nl), dtype=self.omega_dtype, order="C")
            _coll._advise_hugepage(om_b)
            bufs["Omega"][dev] = om_b
            b_b = np.empty((1, self.ml, self.nl), dtype=self.b_dtype, order="C")
            _coll._advise_hugepage(b_b)
            bufs["B"][dev] = b_b
            if self.has_valid:
                vm_b = np.empty((self.ml, self.n_words), dtype=np.int32, order="C")
                bufs["valid_mask_bits"][dev] = vm_b
            if self.ordered:
                od_b = np.empty((1, self.ml, self.nl), dtype=self.b_dtype, order="C")
                _coll._advise_hugepage(od_b)
                bufs["B_odd"][dev] = od_b
        self._posix_bufs = bufs
        return bufs

    def _flush_posix_write(self) -> None:
        fut = self._posix_pending_fut
        self._posix_pending_fut = None
        if fut is not None:
            fut.result()

    def _teardown_posix_write(self, *, fsync_and_commit: bool, suppress_worker_err: bool) -> None:
        from file_io.restart_bundle import commit_posix_h5_file

        worker_err = None
        if self._posix_pending_fut is not None:
            fut = self._posix_pending_fut
            self._posix_pending_fut = None
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                worker_err = exc
        if self._posix_executor is not None:
            ex = self._posix_executor
            self._posix_executor = None
            ex.shutdown(wait=True)
        if self._posix_fd is not None:
            fd = self._posix_fd
            self._posix_fd = None
            try:
                if fsync_and_commit and worker_err is None:
                    os.fsync(fd)
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._posix_bufs = None
        was_active = self._posix_write_active
        self._posix_write_active = False
        if worker_err is not None and not suppress_worker_err:
            raise worker_err
        if fsync_and_commit and was_active and worker_err is None:
            commit_posix_h5_file(self.path, stage="disk_poles.posix_commit")

    def _pwrite_1q_posix_worker(
        self,
        p_idx: int,
        q_idx: int,
        write_valid: bool,
        write_odd: bool,
    ) -> None:
        """Pure-host POSIX worker thread: ZERO MPI / HDF5 / JAX / NCCL calls."""
        from file_io.restart_bundle import _pwrite_exact

        fd = self._posix_fd
        offsets = self._posix_offsets
        bufs = self._posix_bufs
        if fd is None or offsets is None or bufs is None:
            raise RuntimeError("DiskPoleStore POSIX writer is closed")
        for dev, rank_idx in self._local_dev_ranks:
            om_buf = bufs["Omega"][dev]
            _pwrite_exact(
                fd,
                om_buf,
                self._posix_row_offset(offsets, "Omega", p_idx=p_idx, q_idx=q_idx, rank_idx=rank_idx),
                int(om_buf.nbytes),
            )
            b_buf = bufs["B"][dev]
            _pwrite_exact(
                fd,
                b_buf,
                self._posix_row_offset(offsets, "B", p_idx=p_idx, q_idx=q_idx, rank_idx=rank_idx),
                int(b_buf.nbytes),
            )
            if write_valid:
                vm_buf = bufs["valid_mask_bits"][dev]
                _pwrite_exact(
                    fd,
                    vm_buf,
                    self._posix_row_offset(
                        offsets, "valid_mask_bits", p_idx=0, q_idx=q_idx, rank_idx=rank_idx
                    ),
                    int(vm_buf.nbytes),
                )
            if write_odd:
                od_buf = bufs["B_odd"][dev]
                _pwrite_exact(
                    fd,
                    od_buf,
                    self._posix_row_offset(offsets, "B_odd", p_idx=p_idx, q_idx=q_idx, rank_idx=rank_idx),
                    int(od_buf.nbytes),
                )

    def _stage_1q_field_to_bufs(self, name: str, arr_1q: jax.Array, bufs: dict[str, dict]) -> None:
        """Stage a 1-q ``P(None, 'x', 'y')`` GPU array into reusable host buffers in ``<= 256 MiB`` strips."""
        cap = _coll._pinned_burst_cap()
        strip_cap = _coll._double_buf_strip_cap(cap)
        dst_map = bufs[name]
        for sh in arr_1q.addressable_shards:
            dst = dst_map[sh.device]
            if int(sh.data.nbytes) > cap:
                _coll._spill_shard_strip_chunked(
                    sh.data, strip_cap=strip_cap, min_axis=1, dst=dst,
                )
            else:
                _coll._parallel_copy_2d(dst, np.asarray(sh.data))

    def _stage_1q_valid_mask_to_bufs(self, mask_1q: jax.Array, bufs: dict[str, dict]) -> None:
        """Strip-stage 1-q bool ``P(None, 'x', 'y')`` mask and bit-pack into ``int32`` host buffers."""
        dst_map = bufs["valid_mask_bits"]
        strip_cap = min(64 * 1024 * 1024, _coll._double_buf_strip_cap(_coll._pinned_burst_cap()))
        for sh in mask_1q.addressable_shards:
            vm_buf = dst_map[sh.device]
            data = sh.data
            if int(data.nbytes) <= strip_cap:
                raw_2d = np.asarray(data, dtype=np.bool_)[0]
                vm_buf[:, :] = pack_bool_mask_bits_np(raw_2d)
            else:
                row_bytes = max(1, self.nl)
                sr = max(1, min(self.ml, strip_cap // row_bytes))
                sched = _coll._strip_schedule(self.ml, sr)
                for s0, keep_from, dst_start in sched:
                    sub = _coll._dynamic_slice_dim(data, 1, s0, sr)
                    try:
                        raw = np.asarray(sub, dtype=np.bool_)[0]
                    finally:
                        _delete_array(sub)
                    if keep_from > 0:
                        raw = raw[keep_from:]
                    out_h = sr - keep_from
                    vm_buf[dst_start : dst_start + out_h, :] = pack_bool_mask_bits_np(raw)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Logical 3-D ``(n_q, n_mu_pad, n_mu_pad)`` shape (matching ``QHostSpill``)."""
        return (self.n_q, self.n_mu_pad, self.n_mu_pad)

    @property
    def shape_4d(self) -> tuple[int, int, int, int]:
        return (self.n_p, self.n_q, self.n_mu_pad, self.n_mu_pad)

    @property
    def expected_bytes(self) -> int:
        """Total file payload bytes across all datasets (for Lustre prestriping)."""
        elems = int(self.n_p) * int(self.n_q) * int(self.n_mu_pad) * int(self.n_mu_pad)
        bpe = int(self.omega_dtype.itemsize) + int(self.b_dtype.itemsize) * (2 if self.ordered else 1)
        valid_b = (
            int(self.n_q) * int(self.world) * int(self.ml) * int(self.n_words) * 4
            if self.has_valid else 0
        )
        return elems * bpe + valid_b

    def open_write(self) -> "DiskPoleStore":
        """Open the backing POSIX early-alloc writer (or ``SlabIO(mode='w')`` fallback) and create datasets."""
        if self._released:
            raise RuntimeError("DiskPoleStore: cannot open after release()")
        if self._io is not None:
            self.close_io()
        if self._posix_write_active:
            self._teardown_posix_write(fsync_and_commit=False, suppress_worker_err=True)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        if self._can_use_posix_write():
            from file_io.restart_bundle import create_contiguous_datasets_early_alloc

            offsets = create_contiguous_datasets_early_alloc(
                self.path,
                self._dataset_specs(),
                mesh=self.mesh_xy,
                expected_bytes=self.expected_bytes,
                mode="w",
            )
            fd = os.open(self.path, os.O_RDWR)
            try:
                ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lorrax-pole-pwrite")
            except BaseException:
                os.close(fd)
                raise
            self._posix_offsets = offsets
            self._posix_fd = fd
            self._posix_executor = ex
            self._posix_pending_fut = None
            self._posix_bufs = None
            self._posix_write_active = True
            return self

        from file_io.slab_io import SlabIO

        io = SlabIO(
            self.path,
            mode="w",
            mesh=self.mesh_xy,
            expected_bytes=self.expected_bytes,
        )
        try:
            ds_shape = (self.n_p, self.n_q, self.world, self.ml, self.nl)
            io.create_dataset("Omega", shape=ds_shape, dtype=self.omega_dtype)
            io.create_dataset("B", shape=ds_shape, dtype=self.b_dtype)
            if self.ordered:
                io.create_dataset("B_odd", shape=ds_shape, dtype=self.b_dtype)
            if self.has_valid:
                io.create_dataset(
                    "valid_mask_bits",
                    shape=(self.n_q, self.world, self.ml, self.n_words),
                    dtype=np.int32,
                )
        except BaseException:
            io.close()
            raise
        self._io = io
        self._io_mode = "w"
        return self

    def open_posix_io(self, mode: str = "r") -> _PosixPoleIO | None:
        """Open a rank-local POSIX fd over contiguous datasets (``None`` triggers ``SlabIO`` fallback)."""
        if self._released:
            raise RuntimeError("DiskPoleStore: store was already released")
        if self._use_posix is False:
            return None
        if self._posix_offsets is None:
            from file_io.restart_bundle import probe_contiguous_nd_datasets

            offsets = probe_contiguous_nd_datasets(
                self.path,
                self._dataset_specs(),
                mesh=self.mesh_xy,
                require_committed=False,
            )
            if offsets is None:
                return None
            self._posix_offsets = offsets
        flags = os.O_RDONLY if mode == "r" else os.O_RDWR
        fd = os.open(self.path, flags)
        return _PosixPoleIO(fd=fd, mode=mode, offsets=self._posix_offsets)

    def open_io(self, mode: str = "r"):
        """Open (or reuse) a ``SlabIO`` handle in ``'r'`` or ``'a'`` mode."""
        from file_io.slab_io import SlabIO

        if self._released:
            raise RuntimeError("DiskPoleStore: store was already released")
        if self._io is not None:
            if self._io_mode == mode:
                return self._io
            self.close_io()
        self._io = SlabIO(self.path, mode=mode, mesh=self.mesh_xy)
        self._io_mode = mode
        return self._io

    def close_io(self) -> None:
        """Close the active ``SlabIO`` handle without unlinking the file."""
        io = self._io
        self._io = None
        self._io_mode = None
        if io is not None:
            io.close()

    def finish_writes(self) -> None:
        """Drain, fsync, barrier, and commit writes so the scratch file is readable globally."""
        if self._posix_write_active:
            self._teardown_posix_write(fsync_and_commit=True, suppress_worker_err=False)
            return
        if self._io is not None and self._io_mode in ("w", "a"):
            self._io.sync_writes()
        self.close_io()

    def release(self, *, unlink: bool | None = None) -> None:
        """Close any open POSIX/``SlabIO`` handles and unlink the scratch file if owned."""
        do_unlink = self.owned if unlink is None else bool(unlink)
        try:
            if self._posix_write_active or self._posix_fd is not None or self._posix_executor is not None:
                self._teardown_posix_write(fsync_and_commit=False, suppress_worker_err=True)
            self.close_io()
        finally:
            self._released = True
            _unregister_and_unlink(self.path, owned=do_unlink)

    def _write_1q_field(self, name: str, arr_1q: jax.Array, *, p_idx: int, q_idx: int) -> None:
        """Stream 1-q ``P(None, 'x', 'y')`` GPU array into ``name`` in ``<= 64 MiB`` strips."""
        io = self._io
        if io is None or self._io_mode not in ("w", "a"):
            raise RuntimeError(f"DiskPoleStore._write_1q_field({name!r}): store not open for write")
        dt = np.dtype(arr_1q.dtype)
        sr = _adaptive_strip_rows(
            op="write",
            ml=self.ml,
            nl=self.nl,
            itemsize=dt.itemsize,
            nranks=self.world,
            hard_cap=self.write_strip_cap_bytes,
        )
        rep0 = NamedSharding(self.mesh_xy, P())
        for r0 in range(0, self.ml, sr):
            h = min(sr, self.ml - r0)
            prog = _face_1q_strip_to_rank_slab_program(self.mesh_xy, h)
            r0_d = _coll.device_put_process_local_cached(np.int32(r0), rep0)
            slab = prog(arr_1q, r0_d)
            try:
                io.write_slab(name, slab, offset=(int(p_idx), int(q_idx), 0, int(r0), 0))
                io.sync_writes()
            finally:
                _delete_array(slab)

    def _write_1q_valid_mask(self, mask_1q: jax.Array, *, q_idx: int) -> None:
        """Bit-pack and stream 1-q bool ``P(None, 'x', 'y')`` mask into ``valid_mask_bits``."""
        io = self._io
        if io is None or self._io_mode not in ("w", "a"):
            raise RuntimeError("DiskPoleStore._write_1q_valid_mask: store not open for write")
        sr = _adaptive_strip_rows(
            op="write",
            ml=self.ml,
            nl=self.n_words,
            itemsize=4,
            nranks=self.world,
            hard_cap=self.write_strip_cap_bytes,
        )
        rep0 = NamedSharding(self.mesh_xy, P())
        for r0 in range(0, self.ml, sr):
            h = min(sr, self.ml - r0)
            prog = _pack_bool_strip_program(self.mesh_xy, h, self.nl)
            r0_d = _coll.device_put_process_local_cached(np.int32(r0), rep0)
            words = prog(mask_1q, r0_d)
            try:
                io.write_slab("valid_mask_bits", words, offset=(int(q_idx), 0, int(r0), 0))
                io.sync_writes()
            finally:
                _delete_array(words)

    def write_1q(
        self,
        q_idx: int,
        o_q: jax.Array,
        b_q: jax.Array,
        g_q: jax.Array | None = None,
        anti_q: jax.Array | None = None,
        *,
        p_idx: int = 0,
        delete: bool = True,
        overlap: bool = True,
    ) -> None:
        """Write one ``q`` of ``(o_q, b_q[, g_q][, anti_q])`` via async POSIX pwrite or ``SlabIO``."""
        if self._posix_write_active:
            try:
                self._flush_posix_write()
                bufs = self._ensure_posix_1q_bufs()
                self._stage_1q_field_to_bufs("Omega", o_q, bufs)
                if delete:
                    _delete_array(o_q)
                self._stage_1q_field_to_bufs("B", b_q, bufs)
                if delete:
                    _delete_array(b_q)
                write_valid = bool(self.has_valid and g_q is not None)
                if write_valid:
                    self._stage_1q_valid_mask_to_bufs(g_q, bufs)
                    if delete:
                        _delete_array(g_q)
                write_odd = bool(self.ordered and anti_q is not None)
                if write_odd:
                    self._stage_1q_field_to_bufs("B_odd", anti_q, bufs)
                    if delete:
                        _delete_array(anti_q)
                if self._posix_executor is None:
                    raise RuntimeError("DiskPoleStore.write_1q: POSIX executor closed")
                self._posix_pending_fut = self._posix_executor.submit(
                    self._pwrite_1q_posix_worker,
                    int(p_idx),
                    int(q_idx),
                    write_valid,
                    write_odd,
                )
                if not overlap:
                    self._flush_posix_write()
            finally:
                if delete:
                    for arr in (o_q, b_q, g_q, anti_q):
                        _delete_array(arr)
            return

        try:
            self._write_1q_field("Omega", o_q, p_idx=p_idx, q_idx=q_idx)
            if delete:
                _delete_array(o_q)
            self._write_1q_field("B", b_q, p_idx=p_idx, q_idx=q_idx)
            if delete:
                _delete_array(b_q)
            if self.has_valid and g_q is not None:
                self._write_1q_valid_mask(g_q, q_idx=q_idx)
                if delete:
                    _delete_array(g_q)
            if self.ordered and anti_q is not None:
                self._write_1q_field("B_odd", anti_q, p_idx=p_idx, q_idx=q_idx)
                if delete:
                    _delete_array(anti_q)
        finally:
            if delete:
                for arr in (o_q, b_q, g_q, anti_q):
                    _delete_array(arr)

    def write_4d_arrays(
        self,
        Omega_p: jax.Array,
        B_p: jax.Array,
        B_odd_p: jax.Array | None = None,
        *,
        delete: bool = False,
    ) -> None:
        """Stream full 4D ``(n_p, n_q, mu_pad, mu_pad)`` GPU arrays in bounded strips."""
        if self._posix_write_active:
            from file_io.restart_bundle import _pwrite_exact

            self._flush_posix_write()
            fd = self._posix_fd
            offsets = self._posix_offsets
            if fd is None or offsets is None:
                raise RuntimeError("DiskPoleStore.write_4d_arrays: POSIX writer not open")
            dev_to_rank = dict(self._local_dev_ranks)
            rep0 = NamedSharding(self.mesh_xy, P())
            pairs = [("Omega", Omega_p), ("B", B_p)]
            if self.ordered and B_odd_p is not None:
                pairs.append(("B_odd", B_odd_p))
            try:
                for name, arr in pairs:
                    dt = np.dtype(arr.dtype)
                    sr = max(
                        1,
                        min(
                            self.ml,
                            self.write_strip_cap_bytes // max(1, self.nl * int(dt.itemsize)),
                        ),
                    )
                    for p_i in range(self.n_p):
                        p_d = _coll.device_put_process_local_cached(np.int32(p_i), rep0)
                        for q_i in range(self.n_q):
                            q_d = _coll.device_put_process_local_cached(np.int32(q_i), rep0)
                            for r0 in range(0, self.ml, sr):
                                h = min(sr, self.ml - r0)
                                prog = _face_4d_strip_to_rank_slab_program(self.mesh_xy, h)
                                r0_d = _coll.device_put_process_local_cached(np.int32(r0), rep0)
                                slab = prog(arr, p_d, q_d, r0_d)
                                try:
                                    for sh in slab.addressable_shards:
                                        buf = np.ascontiguousarray(
                                            np.asarray(sh.data, dtype=dt).reshape(h, self.nl)
                                        )
                                        off = self._posix_row_offset(
                                            offsets,
                                            name,
                                            p_idx=p_i,
                                            q_idx=q_i,
                                            rank_idx=dev_to_rank[sh.device],
                                            r0=r0,
                                        )
                                        _pwrite_exact(fd, buf, off, int(buf.nbytes))
                                finally:
                                    _delete_array(slab)
                    if delete:
                        _delete_array(arr)
            finally:
                if delete:
                    for arr in (Omega_p, B_p, B_odd_p):
                        _delete_array(arr)
            return

        io = self._io
        if io is None or self._io_mode not in ("w", "a"):
            raise RuntimeError("DiskPoleStore.write_4d_arrays: store not open for write")
        rep0 = NamedSharding(self.mesh_xy, P())
        pairs = [("Omega", Omega_p), ("B", B_p)]
        if self.ordered and B_odd_p is not None:
            pairs.append(("B_odd", B_odd_p))
        try:
            for name, arr in pairs:
                dt = np.dtype(arr.dtype)
                sr = _adaptive_strip_rows(
                    op="write",
                    ml=self.ml,
                    nl=self.nl,
                    itemsize=dt.itemsize,
                    nranks=self.world,
                    hard_cap=self.write_strip_cap_bytes,
                )
                for p_i in range(self.n_p):
                    p_d = _coll.device_put_process_local_cached(np.int32(p_i), rep0)
                    for q_i in range(self.n_q):
                        q_d = _coll.device_put_process_local_cached(np.int32(q_i), rep0)
                        for r0 in range(0, self.ml, sr):
                            h = min(sr, self.ml - r0)
                            prog = _face_4d_strip_to_rank_slab_program(self.mesh_xy, h)
                            r0_d = _coll.device_put_process_local_cached(np.int32(r0), rep0)
                            slab = prog(arr, p_d, q_d, r0_d)
                            try:
                                io.write_slab(name, slab, offset=(p_i, q_i, 0, r0, 0))
                                io.sync_writes()
                            finally:
                                _delete_array(slab)
                if delete:
                    _delete_array(arr)
        finally:
            if delete:
                for arr in (Omega_p, B_p, B_odd_p):
                    _delete_array(arr)

    def read_q_row_strip_posix(
        self,
        posix_io: _PosixPoleIO,
        q_idx: int,
        r0: int,
        r1: int,
        *,
        fields: Sequence[str] = ("Omega",),
        p_idx: int = 0,
        devices: Sequence | None = None,
    ) -> dict[str, dict | None]:
        """Read ``[r0:r1, :]`` local NumPy strips directly via pure POSIX ``os.preadv`` (0 GPU bounce)."""
        from file_io.restart_bundle import _pread_exact

        h = int(r1) - int(r0)
        fd = posix_io.fd
        offsets = posix_io.offsets
        if fd is None:
            raise RuntimeError("DiskPoleStore.read_q_row_strip_posix: handle closed")
        dev_ranks = (
            self._local_dev_ranks
            if devices is None
            else [(d, r) for d, r in self._local_dev_ranks if d in devices]
        )
        out: dict[str, dict | None] = {}
        for f in fields:
            if f == "valid_mask":
                if not self.has_valid:
                    out[f] = None
                    continue
                dmap: dict = {}
                for dev, rank_idx in dev_ranks:
                    w_buf = np.empty((h, self.n_words), dtype=np.int32, order="C")
                    off = self._posix_row_offset(
                        offsets, "valid_mask_bits", p_idx=0, q_idx=q_idx, rank_idx=rank_idx, r0=r0
                    )
                    _pread_exact(fd, w_buf, off, int(w_buf.nbytes))
                    dmap[dev] = unpack_bool_mask_bits_np(w_buf, col_start=0, n_cols=self.nl)
                out[f] = dmap
            else:
                dt = self.omega_dtype if f == "Omega" else self.b_dtype
                dmap = {}
                for dev, rank_idx in dev_ranks:
                    buf = np.empty((h, self.nl), dtype=dt, order="C")
                    off = self._posix_row_offset(
                        offsets, f, p_idx=p_idx, q_idx=q_idx, rank_idx=rank_idx, r0=r0
                    )
                    _pread_exact(fd, buf, off, int(buf.nbytes))
                    dmap[dev] = buf
                out[f] = dmap
        return out

    def iter_q_row_strips(
        self,
        q_idx: int,
        *,
        fields: Sequence[str] = ("Omega",),
        p_idx: int = 0,
        strip_bytes: int | None = None,
        io=None,
    ):
        """Yield ``(r0, r1, field_to_dev_map)`` of local NumPy strips ``(h, nl)`` (0 all-gather).

        Uses pure POSIX ``os.preadv`` when ``io`` is a :class:`_PosixPoleIO` (or when
        ``io is None`` and contiguous offsets are available), falling back seamlessly to
        ``SlabIO`` otherwise.
        """
        own_io = io is None
        own_posix = False
        if own_io:
            h_io = self.open_posix_io("r")
            if h_io is not None:
                own_posix = True
            else:
                h_io = self.open_io("r")
        else:
            h_io = io
        field_tuple = tuple(fields)
        bpe = 0
        for f in field_tuple:
            if f == "Omega":
                bpe += int(self.omega_dtype.itemsize)
            elif f in ("B", "B_odd"):
                bpe += int(self.b_dtype.itemsize)
            elif f == "valid_mask":
                bpe += 1
            else:
                raise ValueError(f"DiskPoleStore.iter_q_row_strips: unknown field {f!r}")
        cap = int(self.write_strip_cap_bytes if strip_bytes is None else strip_bytes)
        sr = max(1, min(self.ml, cap // max(1, self.nl * max(1, bpe))))
        try:
            if isinstance(h_io, _PosixPoleIO):
                for r0 in range(0, self.ml, sr):
                    h = min(sr, self.ml - r0)
                    r1 = r0 + h
                    yield r0, r1, self.read_q_row_strip_posix(
                        h_io, q_idx, r0, r1, fields=field_tuple, p_idx=p_idx
                    )
                return
            for r0 in range(0, self.ml, sr):
                h = min(sr, self.ml - r0)
                r1 = r0 + h
                out: dict[str, dict] = {}
                for f in field_tuple:
                    if f == "valid_mask":
                        if not self.has_valid:
                            out[f] = None
                            continue
                        w_arr = h_io.read_slab(
                            "valid_mask_bits",
                            shape=(1, self.world, h, self.n_words),
                            offset=(int(q_idx), 0, r0, 0),
                            dtype=np.int32,
                            mesh=self.mesh_xy,
                            partition_spec=P(None, ("x", "y"), None, None),
                        )
                        try:
                            w_map = _local_shards_as_numpy(w_arr, squeeze_4d_to_2d=True)
                            out[f] = {
                                dev: unpack_bool_mask_bits_np(buf, col_start=0, n_cols=self.nl)
                                for dev, buf in w_map.items()
                            }
                        finally:
                            _delete_array(w_arr)
                    else:
                        dt = self.omega_dtype if f == "Omega" else self.b_dtype
                        s_arr = h_io.read_slab(
                            f,
                            shape=(1, 1, self.world, h, self.nl),
                            offset=(int(p_idx), int(q_idx), 0, r0, 0),
                            dtype=dt,
                            mesh=self.mesh_xy,
                            partition_spec=P(None, None, ("x", "y"), None, None),
                        )
                        try:
                            out[f] = _local_shards_as_numpy(s_arr, squeeze_4d_to_2d=True)
                        finally:
                            _delete_array(s_arr)
                yield r0, r1, out
        finally:
            if own_posix:
                h_io.close()
            elif own_io:
                self.close_io()

    def write_q_row_strip_np(
        self,
        io,
        q_idx: int,
        r0: int,
        r1: int,
        *,
        p_idx: int = 0,
        field_maps: dict[str, dict],
    ) -> None:
        """Write local NumPy ``{dev: (h, nl)}`` strips back via POSIX ``os.pwritev`` or ``SlabIO``."""
        h = int(r1) - int(r0)
        if h <= 0:
            return
        if isinstance(io, _PosixPoleIO) or (io is None and self._posix_write_active):
            from file_io.restart_bundle import _pwrite_exact

            if isinstance(io, _PosixPoleIO):
                fd = io.fd
                offsets = io.offsets
            else:
                self._flush_posix_write()
                fd = self._posix_fd
                offsets = self._posix_offsets
            if fd is None or offsets is None:
                raise RuntimeError("DiskPoleStore.write_q_row_strip_np: POSIX handle closed")
            dev_to_rank = dict(self._local_dev_ranks)
            for name, dev_map in field_maps.items():
                if not dev_map:
                    continue
                dt = self.omega_dtype if name == "Omega" else self.b_dtype
                for dev, arr in dev_map.items():
                    buf = np.ascontiguousarray(arr, dtype=dt)
                    off = self._posix_row_offset(
                        offsets,
                        name,
                        p_idx=p_idx,
                        q_idx=q_idx,
                        rank_idx=dev_to_rank[dev],
                        r0=r0,
                    )
                    _pwrite_exact(fd, buf, off, int(buf.nbytes))
            return

        local_devs = _coll._ordered_local_devices(
            self.sharding_rank_5d,
            list(next(iter(field_maps.values())).keys()),
        )
        for name, dev_map in field_maps.items():
            if dev_map is None:
                continue
            dt = self.omega_dtype if name == "Omega" else self.b_dtype
            pairs = [
                (d, np.ascontiguousarray(dev_map[d], dtype=dt).reshape(1, 1, 1, h, self.nl))
                for d in local_devs
            ]
            slab = _coll.put_local_device_shards(
                (1, 1, self.world, h, self.nl), self.sharding_rank_5d, pairs
            )
            try:
                io.write_slab(name, slab, offset=(int(p_idx), int(q_idx), 0, int(r0), 0))
                io.sync_writes()
            finally:
                _delete_array(slab)

    def read_subtile_field(
        self,
        io,
        name: str,
        rs: int,
        S_mu: int,
        cs: int,
        S_nu: int,
        *,
        p_lo: int = 0,
        p_hi: int | None = None,
        q_indices: Sequence[int] | None = None,
    ) -> jax.Array:
        """Read ``[p_lo:p_hi, q_indices, rs:rs+S_mu, cs:cs+S_nu]`` into ``P(None, None, 'x', 'y')``.

        Streams in bounded ``<= read_strip_cap_bytes`` (default 256 MiB/rank) strips.
        When ``cs == 0 and S_nu == nl`` (full local columns) OR when ``S_nu * itemsize``
        is below ``2 MiB`` with ``nl / S_nu <= 2``, reads full contiguous rows so
        ``SlabIO`` always hits the zero-collective ``"as-is"`` independent Lustre path
        and slices columns on device during the donated insert.
        """
        p0 = int(p_lo)
        p1 = self.n_p if p_hi is None else int(p_hi)
        np_out = p1 - p0
        qs = list(range(self.n_q)) if q_indices is None else [int(q) for q in q_indices]
        nq_out = len(qs)
        dt = self.omega_dtype if name == "Omega" else self.b_dtype
        sm, sn = int(S_mu), int(S_nu)
        rs_i, cs_i = int(rs), int(cs)
        dst_shape = (np_out, nq_out, self.px * sm, self.py * sn)
        dst = _sharded_zeros_4d_program(self.mesh_xy, dst_shape, dt)()
        rep0 = NamedSharding(self.mesh_xy, P())

        full_cols = (cs_i == 0 and sn == self.nl)
        use_full_row_read = full_cols or (
            sn * int(dt.itemsize) < _CONTIG_MIN_RUN_BYTES
            and self.nl <= 2 * max(1, sn)
        )
        read_cols = self.nl if use_full_row_read else sn
        read_cs = 0 if use_full_row_read else cs_i
        col_off_dev = _coll.device_put_process_local_cached(
            np.int32(cs_i if use_full_row_read else 0), rep0
        )
        insert_prog = _rank_slab_insert_4d_program(
            self.mesh_xy, None if full_cols or (not use_full_row_read) else sn
        )
        sr = _adaptive_strip_rows(
            op="read",
            ml=sm,
            nl=read_cols,
            itemsize=int(dt.itemsize),
            nranks=self.world,
            hard_cap=self.read_strip_cap_bytes,
        )
        try:
            for p_rel, p_src in enumerate(range(p0, p1)):
                p_d = _coll.device_put_process_local_cached(np.int32(p_rel), rep0)
                for q_rel, q_src in enumerate(qs):
                    q_d = _coll.device_put_process_local_cached(np.int32(q_rel), rep0)
                    for r_rel in range(0, sm, sr):
                        h = min(sr, sm - r_rel)
                        slab = io.read_slab(
                            name,
                            shape=(1, 1, self.world, h, read_cols),
                            offset=(p_src, q_src, 0, rs_i + r_rel, read_cs),
                            dtype=dt,
                            mesh=self.mesh_xy,
                            partition_spec=P(None, None, ("x", "y"), None, None),
                        )
                        try:
                            r_d = _coll.device_put_process_local_cached(np.int32(r_rel), rep0)
                            dst = insert_prog(dst, slab, p_d, q_d, r_d, col_off_dev)
                        finally:
                            _delete_array(slab)
            return dst
        except BaseException:
            _delete_array(dst)
            raise

    def read_1q_field(self, io, name: str, q_idx: int, *, p_idx: int = 0) -> jax.Array:
        """Read one ``(1, n_mu_pad, n_mu_pad)`` ``P(None, 'x', 'y')`` slice."""
        arr_4d = self.read_subtile_field(
            io, name, 0, self.ml, 0, self.nl,
            p_lo=p_idx, p_hi=p_idx + 1, q_indices=(int(q_idx),),
        )
        out = arr_4d[0]
        _delete_array(arr_4d)
        return out

    def read_strip_3d_for_invalid_static(
        self,
        io,
        q_idx: int,
        r0: int,
        h: int,
        c0: int,
        w: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Read one bounded ``(1, px*h, py*w)`` GPU strip of ``(Omega, B, valid_mask)``."""
        rep0 = NamedSharding(self.mesh_xy, P())
        z0 = _coll.device_put_process_local_cached(np.int32(0), rep0)
        to_3d = _rank_slab_to_face_3d_program(self.mesh_xy, None)
        om_s = b_s = val_s = None
        try:
            om_raw = io.read_slab(
                "Omega",
                shape=(1, 1, self.world, int(h), int(w)),
                offset=(0, int(q_idx), 0, int(r0), int(c0)),
                dtype=self.omega_dtype,
                mesh=self.mesh_xy,
                partition_spec=P(None, None, ("x", "y"), None, None),
            )
            try:
                om_s = to_3d(om_raw, z0)
            finally:
                _delete_array(om_raw)

            b_raw = io.read_slab(
                "B",
                shape=(1, 1, self.world, int(h), int(w)),
                offset=(0, int(q_idx), 0, int(r0), int(c0)),
                dtype=self.b_dtype,
                mesh=self.mesh_xy,
                partition_spec=P(None, None, ("x", "y"), None, None),
            )
            try:
                b_s = to_3d(b_raw, z0)
            finally:
                _delete_array(b_raw)

            if self.has_valid:
                w0 = int(c0) // 32
                w1 = (int(c0) + int(w) + 31) // 32
                w_cnt = max(1, w1 - w0)
                v_raw = io.read_slab(
                    "valid_mask_bits",
                    shape=(1, self.world, int(h), w_cnt),
                    offset=(int(q_idx), 0, int(r0), w0),
                    dtype=np.int32,
                    mesh=self.mesh_xy,
                    partition_spec=P(None, ("x", "y"), None, None),
                )
                try:
                    bit_off = int(c0) - w0 * 32
                    val_s = _unpack_bool_strip_program(self.mesh_xy, int(w), bit_off)(v_raw)
                finally:
                    _delete_array(v_raw)
            else:
                val_s = jnp.ones_like(om_s, dtype=bool)
            return om_s, b_s, val_s
        except BaseException:
            for arr in (val_s, b_s, om_s):
                _delete_array(arr)
            raise

    def count_invalid(self) -> tuple[np.ndarray, np.ndarray]:
        """Stream-count ``(n_total_q, n_invalid_q)`` globally across all ranks (0 B retained RAM)."""
        from gw.ppm_sigma import _count_invalid_qhost_chunk

        n_total_q = np.zeros(self.n_q, dtype=np.int64)
        n_invalid_q = np.zeros(self.n_q, dtype=np.int64)
        fields = ("Omega", "valid_mask") if self.has_valid else ("Omega",)
        p_io = self.open_posix_io("r")
        io = p_io if p_io is not None else self.open_io("r")
        try:
            for q in range(self.n_q):
                for _r0, _r1, strip in self.iter_q_row_strips(q, fields=fields, p_idx=0, io=io):
                    om_map = strip["Omega"]
                    val_map = strip.get("valid_mask")
                    for dev, om_buf in om_map.items():
                        val_buf = None if val_map is None else val_map[dev]
                        nt_c, ni_c = _count_invalid_qhost_chunk(om_buf, val_buf)
                        n_total_q[q] += nt_c
                        n_invalid_q[q] += ni_c
        finally:
            if p_io is not None:
                p_io.close()
            else:
                self.close_io()
        counts_all = _coll.all_gather_processes(np.stack([n_total_q, n_invalid_q], axis=0))
        counts_sum = np.sum(counts_all, axis=0, dtype=np.int64)
        return counts_sum[0], counts_sum[1]


# ---------------------------------------------------------------------------
# DiskPoleSource — Sigma_c drop-in twin of MemoryPoleSource(host_staged=True)
# ---------------------------------------------------------------------------

class DiskPoleSource:
    """Disk-backed pole source for ``Sigma_c`` matching :class:`MemoryPoleSource`'s interface.

    Keeps ``0 B`` of pole arrays in Host RAM while serving:
      * :meth:`summarize_host_staged` (streaming CPU pole census)
      * :meth:`read_subtile_2d` (bounded ``<= 256 MiB`` strip reads into 4D ``P(None, None, 'x', 'y')``)
      * :meth:`read_row_slab`
      * :meth:`read` (full-tile slice read for small runs / MPA compatibility)
      * :meth:`release` (closes ``SlabIO`` handle and unlinks owned scratch file)
    """

    def __init__(
        self,
        store: DiskPoleStore,
        *,
        n_mu_logical: int,
        provenance: dict,
        q_wedge=None,
        axis=None,
        already_packed: bool = False,
        owns_store: bool = True,
    ) -> None:
        self._store = store
        self._owns_store = bool(owns_store)
        self.host_staged = True
        self.disk_backed = True
        self.mesh_xy = store.mesh_xy
        self.already_packed = bool(already_packed)
        self._sharding_4d = store.sharding_4d
        self.n_poles = int(store.n_p)
        self.n_q = int(store.n_q)
        self.q_wedge = q_wedge
        self._ml = int(store.ml)
        self._nl = int(store.nl)
        self._released = False
        self._ctx_depth = 0

        # Zero-byte descriptors so callers checking reader.Omega.dtype / .shape / reader.B_odd
        # match MemoryPoleSource without allocating any host arrays.
        self.Omega = _DiskFieldDescriptor(
            shape=(store.n_q, store.n_mu_pad, store.n_mu_pad) if store.n_p == 1 else store.shape_4d,
            dtype=store.omega_dtype,
        )
        self.B = _DiskFieldDescriptor(
            shape=(store.n_q, store.n_mu_pad, store.n_mu_pad) if store.n_p == 1 else store.shape_4d,
            dtype=store.b_dtype,
        )
        self.B_odd = (
            _DiskFieldDescriptor(
                shape=(store.n_q, store.n_mu_pad, store.n_mu_pad) if store.n_p == 1 else store.shape_4d,
                dtype=store.b_dtype,
            )
            if store.ordered else None
        )
        self.ledger = {
            "n_p": int(store.n_p),
            "n_q": int(store.n_q),
            "n_mu": int(n_mu_logical),
            "ordered_residues": bool(store.ordered),
            "q_storage": "full" if q_wedge is None and axis is None else "ibz",
            "energy_unit": "Ry",
            "provenance": dict(provenance),
        }

    @property
    def path(self) -> str:
        return self._store.path

    @classmethod
    def from_ppm_disk_store(
        cls,
        store: DiskPoleStore,
        *,
        keep_invalid: bool,
        consume: bool,
        n_mu_logical: int | None = None,
        mesh_xy: Mesh,
        provenance: dict,
        q_wedge=None,
        axis=None,
        already_packed: bool = False,
        active_mask=None,
        apply_live_mask: bool = True,
    ) -> "DiskPoleSource":
        """Fused 1-pass live-pole mask + logical-centroid mask + finite/half-plane validation.

        When ``consume=True``, updates ``store`` in place via ``SlabIO(mode='a')``
        (zero extra disk space, zero pole host RAM).  When ``consume=False``,
        writes masked poles to a fresh owned scratch file beside ``store.path``
        so the caller's ``store`` remains unmodified.
        """
        from gw.mpa.sigma import _cpu_pool_workers, _validate_pole_chunk
        from runtime.padding import padded_mu_extent

        n_mu = int(axis.logical if n_mu_logical is None else n_mu_logical)
        n_mu_pad = int(store.n_mu_pad)
        if already_packed and active_mask is not None:
            mask_np = np.asarray(active_mask, dtype=bool)
            if mask_np.ndim != 1 or (n_mu_pad, n_mu_pad) != (mask_np.size, mask_np.size):
                raise ValueError(
                    f"DiskPoleSource: packed mu extent {(n_mu_pad, n_mu_pad)} does not match "
                    f"active_mask length {mask_np.size}"
                )
            if int(np.count_nonzero(mask_np)) != n_mu:
                raise ValueError(
                    f"DiskPoleSource: active_mask has {int(np.count_nonzero(mask_np))} "
                    f"active slots; expected n_mu = {n_mu}"
                )
            mask_1d = mask_np
        else:
            n_pad = int(padded_mu_extent(n_mu, mesh_xy) if axis is None else axis.carrier)
            if (n_mu_pad, n_mu_pad) != (n_pad, n_pad):
                raise ValueError(
                    f"DiskPoleSource: mu extent {(n_mu_pad, n_mu_pad)} is not the store's "
                    f"read extent ({n_pad}, {n_pad}) for n_mu = {n_mu}"
                )
            mask_1d = np.arange(n_pad) < n_mu

        idx_map = store.sharding_3d.addressable_devices_indices_map(store.shape)
        dev_masks = {}
        for dev, slices in idx_map.items():
            rm = mask_1d[slices[1]]
            cm = mask_1d[slices[2]]
            dev_masks[dev] = (rm, cm, bool(np.all(rm)), bool(np.all(cm)))

        if consume:
            dst_store = store
            owns_dst = bool(store.owned)
            # Transfer scratch ownership to DiskPoleSource so release() cleans up.
            store.owned = False
        else:
            dst_path = make_disk_pole_scratch_path(
                os.path.dirname(store.path) or ".",
                tag="masked",
                expected_bytes=store.expected_bytes,
            )
            dst_store = DiskPoleStore(
                dst_path,
                n_p=store.n_p,
                n_q=store.n_q,
                n_mu_pad=store.n_mu_pad,
                mesh_xy=mesh_xy,
                omega_dtype=store.omega_dtype,
                ordered=store.ordered,
                has_valid=False,
                owned=True,
                write_strip_cap_bytes=store.write_strip_cap_bytes,
                read_strip_cap_bytes=store.read_strip_cap_bytes,
            )
            owns_dst = True

        fields = ["Omega", "B"]
        if store.ordered:
            fields.append("B_odd")
        if store.has_valid and not keep_invalid:
            fields.append("valid_mask")

        local_counts = np.zeros((store.n_q, 2), dtype=np.int64)
        src_io = None
        dst_io = None
        try:
            if consume:
                dst_io = dst_store.open_io("a")
                src_io = dst_io
            else:
                src_io = store.open_io("r")
                dst_store.open_write()
                dst_io = dst_store._io

            for p_i in range(store.n_p):
                for q in range(store.n_q):
                    for r0, r1, strip in store.iter_q_row_strips(
                        q, fields=fields, p_idx=p_i, io=src_io
                    ):
                        om_map = strip["Omega"]
                        b_map = strip["B"]
                        d_map = strip.get("B_odd")
                        val_map = strip.get("valid_mask")
                        out_om = {}
                        out_b = {}
                        out_d = {} if store.ordered else None
                        dirty_any = not consume
                        val_tasks = []
                        total_bytes = 0

                        for dev, om_raw in om_map.items():
                            om_arr = np.array(om_raw, dtype=store.omega_dtype, copy=True, order="C")
                            b_arr = np.array(b_map[dev], dtype=store.b_dtype, copy=True, order="C")
                            d_arr = (
                                None if d_map is None else
                                np.array(d_map[dev], dtype=store.b_dtype, copy=True, order="C")
                            )
                            val_arr = None if val_map is None else val_map[dev]

                            # 1. Live-pole mask (matching ppm_sigma._mask_live_chunk_inplace_or_probe)
                            if apply_live_mask:
                                om_real = om_arr.real if np.iscomplexobj(om_arr) else om_arr
                                if val_arr is not None and not keep_invalid:
                                    live = (om_real > 1.0e-14) & val_arr
                                else:
                                    live = om_real > 1.0e-14
                                if not bool(live.all()):
                                    not_live = ~live
                                    om_arr[not_live] = 0.0
                                    b_arr[not_live] = 0.0 + 0.0j
                                    if d_arr is not None:
                                        d_arr[not_live] = 0.0 + 0.0j
                                    dirty_any = True

                            # 2. Logical / active centroid mask (matching MemoryPoleSource.__init__)
                            rm_full, cm_full, all_r, all_c = dev_masks[dev]
                            rm = rm_full[r0:r1]
                            if not all_r and not bool(np.all(rm)):
                                om_arr[~rm, :] = 0.0
                                b_arr[~rm, :] = 0.0 + 0.0j
                                if d_arr is not None:
                                    d_arr[~rm, :] = 0.0 + 0.0j
                                dirty_any = True
                            if not all_c:
                                om_arr[:, ~cm_full] = 0.0
                                b_arr[:, ~cm_full] = 0.0 + 0.0j
                                if d_arr is not None:
                                    d_arr[:, ~cm_full] = 0.0 + 0.0j
                                dirty_any = True

                            out_om[dev] = om_arr
                            out_b[dev] = b_arr
                            if out_d is not None and d_arr is not None:
                                out_d[dev] = d_arr

                            # 3. Chunked finite + half-plane validation
                            h_loc, w_loc = om_arr.shape
                            chunk_r = max(1, _CPU_SCAN_CHUNK_BYTES // max(1, w_loc * 16))
                            total_bytes += (
                                int(om_arr.nbytes) + int(b_arr.nbytes)
                                + (0 if d_arr is None else int(d_arr.nbytes))
                            )
                            for rr0 in range(0, h_loc, chunk_r):
                                rr1 = min(h_loc, rr0 + chunk_r)
                                val_tasks.append((
                                    om_arr[rr0:rr1, :],
                                    b_arr[rr0:rr1, :],
                                    None if d_arr is None else d_arr[rr0:rr1, :],
                                ))

                        n_w = _cpu_pool_workers(len(val_tasks), total_bytes)
                        if n_w > 1:
                            with ThreadPoolExecutor(max_workers=n_w) as pool:
                                v_res = list(
                                    pool.map(lambda t: _validate_pole_chunk(t[0], t[1], t[2]), val_tasks)
                                )
                        else:
                            v_res = [_validate_pole_chunk(t[0], t[1], t[2]) for t in val_tasks]
                        for nf_c, bc_c in v_res:
                            local_counts[q, 0] += nf_c
                            local_counts[q, 1] += bc_c

                        any_dirty = (
                            True if not consume else bool(
                                np.any(_coll.all_gather_processes(
                                    np.asarray(int(dirty_any), dtype=np.int64)
                                ))
                            )
                        )
                        if any_dirty:
                            w_maps = {"Omega": out_om, "B": out_b}
                            if out_d is not None:
                                w_maps["B_odd"] = out_d
                            dst_store.write_q_row_strip_np(
                                dst_io, q, r0, r1, p_idx=p_i, field_maps=w_maps
                            )
            dst_store.finish_writes()
            if not consume:
                store.close_io()
        except BaseException:
            if not consume:
                store.close_io()
                dst_store.release(unlink=True)
            else:
                dst_store.close_io()
                if owns_dst:
                    dst_store.release(unlink=True)
            raise

        local_totals = np.asarray(
            [int(local_counts[:, 0].sum()), int(local_counts[:, 1].sum())],
            dtype=np.int64,
        )
        global_totals = np.sum(
            _coll.all_gather_processes(local_totals), axis=0, dtype=np.int64
        )
        if int(global_totals[0]) or int(global_totals[1]):
            global_counts = np.sum(
                _coll.all_gather_processes(local_counts), axis=0, dtype=np.int64
            )
            dst_store.release(unlink=owns_dst)
            for q in range(store.n_q):
                where = f"DiskPoleSource[q={q}]"
                n_nf = int(global_counts[q, 0])
                n_bc = int(global_counts[q, 1])
                if n_nf:
                    raise ValueError(
                        f"{where} refuses {n_nf} non-finite pole/residue elements"
                    )
                if n_bc:
                    raise ValueError(
                        f"{where} refuses {n_bc} live poles with Re Omega <= 0 "
                        "or Im Omega > 0"
                    )

        dst_store.owned = owns_dst
        return cls(
            dst_store,
            n_mu_logical=n_mu,
            provenance=provenance,
            q_wedge=q_wedge,
            axis=axis,
            already_packed=already_packed,
            owns_store=owns_dst,
        )

    @classmethod
    def from_arrays(
        cls,
        Omega_p: jax.Array,
        B_p: jax.Array,
        B_odd_p: jax.Array | None = None,
        *,
        scratch_path: str,
        n_mu_logical: int | None = None,
        mesh_xy: Mesh,
        provenance: dict,
        q_wedge=None,
        axis=None,
        consume: bool = False,
        already_packed: bool = False,
        active_mask=None,
        write_strip_cap_bytes: int = _WRITE_STRIP_CAP_BYTES,
        read_strip_cap_bytes: int = _READ_STRIP_CAP_BYTES,
    ) -> "DiskPoleSource":
        """Build a :class:`DiskPoleSource` from 4D ``(n_p, n_q, mu_pad, mu_pad)`` sharded arrays.

        Supports both single-pole GN/HL-PPM (``n_p=1``) and multi-pole MPA
        (``n_p >= 1``), applying exact logical/active masking and validation.
        """
        shape = tuple(int(s) for s in Omega_p.shape)
        if len(shape) != 4 or tuple(int(s) for s in B_p.shape) != shape or (
            B_odd_p is not None and tuple(int(s) for s in B_odd_p.shape) != shape
        ):
            raise ValueError(
                f"DiskPoleSource.from_arrays: Omega/B/B_odd must share one (n_p, n_q, mu, nu) "
                f"shape; got {shape}, {tuple(B_p.shape)}, "
                f"{None if B_odd_p is None else tuple(B_odd_p.shape)}"
            )
        n_p, n_q, mu_pad, nu_pad = shape
        if mu_pad != nu_pad:
            raise ValueError(
                f"DiskPoleSource.from_arrays: square (mu, mu) required; got {(mu_pad, nu_pad)}"
            )
        store = DiskPoleStore(
            scratch_path,
            n_p=n_p,
            n_q=n_q,
            n_mu_pad=mu_pad,
            mesh_xy=mesh_xy,
            omega_dtype=Omega_p.dtype,
            ordered=(B_odd_p is not None),
            has_valid=False,
            owned=True,
            write_strip_cap_bytes=write_strip_cap_bytes,
            read_strip_cap_bytes=read_strip_cap_bytes,
        )
        try:
            store.open_write()
            store.write_4d_arrays(Omega_p, B_p, B_odd_p, delete=bool(consume))
            store.finish_writes()
            return cls.from_ppm_disk_store(
                store,
                keep_invalid=True,
                consume=True,
                n_mu_logical=n_mu_logical,
                mesh_xy=mesh_xy,
                provenance=provenance,
                q_wedge=q_wedge,
                axis=axis,
                already_packed=already_packed,
                active_mask=active_mask,
                apply_live_mask=False,
            )
        except BaseException:
            store.release(unlink=True)
            raise

    def __enter__(self) -> "DiskPoleSource":
        if self._released:
            raise RuntimeError("DiskPoleSource: already released")
        self._ctx_depth += 1
        if self._ctx_depth == 1:
            self._store.open_io("r")
        return self

    def __exit__(self, *_exc) -> bool:
        if self._ctx_depth > 0:
            self._ctx_depth -= 1
            if self._ctx_depth == 0:
                self._store.close_io()
        return False

    def _get_read_io(self):
        if self._released:
            raise RuntimeError("DiskPoleSource: poles were already released")
        if self._ctx_depth > 0 and self._store._io is not None:
            return self._store._io, False
        return self._store.open_io("r"), True

    def summarize_host_staged(
        self,
        branches,
        *,
        regularization_width_ry,
        edge_factor,
        extra_edges=None,
    ):
        """Exact streaming pole census over ``DiskPoleSource`` (0 B retained pole RAM)."""
        from gw.mpa.sigma import _census_pole_chunk, _cpu_pool_workers, pole_edge_selectors
        from gw.mpa.sigma_windows import _geometry

        _omega_max, _eta, _edges, selectors = _geometry(
            branches, regularization_width_ry, edge_factor
        )
        if extra_edges:
            for edge in extra_edges:
                for key, sel_b in pole_edge_selectors(edge):
                    selectors[key] = sel_b
        sel_names = tuple(selectors.keys())
        sel_bounds = tuple(np.asarray(selectors[k], dtype=np.float64) for k in sel_names)
        real_g_ok = tuple(
            bool(0.0 >= bnd[2] and 0.0 > bnd[3] and 0.0 < bnd[4] and 0.0 <= bnd[5])
            for bnd in sel_bounds
        )
        n_sel = len(sel_names)
        fields = ("Omega", "B", "B_odd") if self._store.ordered else ("Omega", "B")

        io, close_after = self._get_read_io()
        out_summaries = []
        try:
            for p_i in range(self.n_poles):
                nf_om = nf_b = nf_d = nf_bres = n_bad = 0
                has_sel = np.zeros(n_sel, dtype=bool)
                a_min = np.full(n_sel, np.inf, dtype=np.float64)
                a_max = np.full(n_sel, -np.inf, dtype=np.float64)
                g_min = np.full(n_sel, np.inf, dtype=np.float64)
                g_max = np.full(n_sel, -np.inf, dtype=np.float64)

                for q in range(self.n_q):
                    for _r0, _r1, strip in self._store.iter_q_row_strips(
                        q,
                        fields=fields,
                        p_idx=p_i,
                        strip_bytes=min(self._store.read_strip_cap_bytes, 128 * 1024 * 1024),
                        io=io,
                    ):
                        om_map = strip["Omega"]
                        b_map = strip["B"]
                        d_map = strip.get("B_odd")
                        tasks = []
                        total_bytes = 0
                        for dev, om_arr in om_map.items():
                            b_arr = b_map[dev]
                            d_arr = None if d_map is None else d_map[dev]
                            h_loc, w_loc = om_arr.shape
                            chunk_r = max(1, _CPU_SCAN_CHUNK_BYTES // max(1, w_loc * 16))
                            total_bytes += (
                                int(om_arr.nbytes) + int(b_arr.nbytes)
                                + (0 if d_arr is None else int(d_arr.nbytes))
                            )
                            for rr0 in range(0, h_loc, chunk_r):
                                rr1 = min(h_loc, rr0 + chunk_r)
                                tasks.append((
                                    om_arr[rr0:rr1, :],
                                    b_arr[rr0:rr1, :],
                                    None if d_arr is None else d_arr[rr0:rr1, :],
                                ))
                        n_w = _cpu_pool_workers(len(tasks), total_bytes)
                        if n_w > 1:
                            with ThreadPoolExecutor(max_workers=n_w) as pool:
                                c_res = list(pool.map(
                                    lambda t: _census_pole_chunk(
                                        t[0], t[1], t[2], sel_bounds, real_g_ok
                                    ),
                                    tasks,
                                ))
                        else:
                            c_res = [
                                _census_pole_chunk(t[0], t[1], t[2], sel_bounds, real_g_ok)
                                for t in tasks
                            ]
                        for (
                            c_nf_om, c_nf_b, c_nf_d, c_nf_bres, c_n_bad,
                            c_has, c_amin, c_amax, c_gmin, c_gmax,
                        ) in c_res:
                            nf_om += c_nf_om
                            nf_b += c_nf_b
                            nf_d += c_nf_d
                            nf_bres += c_nf_bres
                            n_bad += c_n_bad
                            if n_sel and bool(np.any(c_has)):
                                has_sel |= c_has
                                np.minimum(a_min, c_amin, out=a_min)
                                np.maximum(a_max, c_amax, out=a_max)
                                np.minimum(g_min, c_gmin, out=g_min)
                                np.maximum(g_max, c_gmax, out=g_max)

                payload_local = np.empty((n_sel + 1, 5), dtype=np.float64)
                payload_local[0] = (nf_om, nf_b, nf_d, nf_bres, n_bad)
                if n_sel:
                    payload_local[1:, 0] = has_sel.astype(np.float64)
                    payload_local[1:, 1] = a_min
                    payload_local[1:, 2] = a_max
                    payload_local[1:, 3] = g_min
                    payload_local[1:, 4] = g_max
                all_payload = _coll.all_gather_processes(payload_local)
                counts_glob = np.sum(all_payload[:, 0, :], axis=0, dtype=np.float64)
                bad_ds = []
                if int(counts_glob[0]):
                    bad_ds.append("Omega_p")
                if int(counts_glob[1]):
                    bad_ds.append("B_p")
                if self._store.ordered and int(counts_glob[2]):
                    bad_ds.append("B_odd_p")
                if bad_ds:
                    raise ValueError(
                        "MPA streamed pole slab contains non-finite payload before window "
                        f"planning/execution: pole_range=[{p_i},{p_i + 1}), datasets={bad_ds}"
                    )
                if int(counts_glob[3]):
                    raise ValueError(f"MPA fit contains {int(counts_glob[3])} nonfinite residues")
                if int(counts_glob[4]):
                    raise ValueError(
                        f"MPA fit contains {int(counts_glob[4])} unsupported live poles with "
                        "Re Omega <= 0 or Im Omega > 0"
                    )
                all_stats = all_payload[:, 1:, :]
                merged: dict = {}
                for s_idx, name in enumerate(sel_names):
                    if not bool(np.any(all_stats[:, s_idx, 0] > 0.5)):
                        merged[name] = None
                    else:
                        merged[name] = (
                            float(np.min(all_stats[:, s_idx, 1])),
                            float(np.max(all_stats[:, s_idx, 2])),
                            float(np.min(all_stats[:, s_idx, 3])),
                            float(np.max(all_stats[:, s_idx, 4])),
                        )
                out_summaries.append((p_i, merged))
        finally:
            if close_after:
                self._store.close_io()
        return tuple(out_summaries)

    def read_subtile_2d(
        self,
        rs: int,
        S_mu: int,
        cs: int,
        S_nu: int,
        *,
        include_odd: bool = True,
        consume: bool = False,
        pole_slice=None,
    ):
        """Stream one 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from ``SlabIO`` to devices."""
        from file_io.mpa_store import _pole_range

        del consume  # DiskPoleSource uses 0 B host RAM; cleanup happens on release().
        lo, hi = _pole_range(self.ledger, pole_slice, "DiskPoleSource.read_subtile_2d")
        io, close_after = self._get_read_io()
        om_s = b_s = d_s = None
        try:
            om_s = self._store.read_subtile_field(
                io, "Omega", rs, S_mu, cs, S_nu, p_lo=lo, p_hi=hi
            )
            b_s = self._store.read_subtile_field(
                io, "B", rs, S_mu, cs, S_nu, p_lo=lo, p_hi=hi
            )
            d_s = (
                self._store.read_subtile_field(
                    io, "B_odd", rs, S_mu, cs, S_nu, p_lo=lo, p_hi=hi
                )
                if (include_odd and self._store.ordered) else None
            )
            return om_s, b_s, d_s
        except BaseException:
            for arr in (d_s, b_s, om_s):
                _delete_array(arr)
            raise
        finally:
            if close_after:
                self._store.close_io()

    def read_row_slab(
        self,
        slab_start: int,
        slab_rows: int,
        *,
        include_odd: bool = True,
        consume: bool = False,
        pole_slice=None,
    ):
        """Stream local rows ``[slab_start, slab_start + slab_rows)`` from ``SlabIO`` to devices."""
        return self.read_subtile_2d(
            int(slab_start),
            int(slab_rows),
            0,
            self._nl,
            include_odd=include_odd,
            consume=consume,
            pole_slice=pole_slice,
        )

    def read_1q(self, q_idx: int, *, field: str, p_idx: int = 0) -> jax.Array:
        """Read one ``(1, n_mu_pad, n_mu_pad)`` ``P(None, 'x', 'y')`` slice for ``field``."""
        io, close_after = self._get_read_io()
        try:
            return self._store.read_1q_field(io, field, int(q_idx), p_idx=int(p_idx))
        finally:
            if close_after:
                self._store.close_io()

    def read(
        self,
        pole_slice=None,
        *,
        unfold: bool = False,
        return_sharded: bool = False,
        to_unit=None,
        include_odd: bool = False,
        consume: bool = False,
    ):
        """Read full ``(hi - lo, n_q, mu_pad, mu_pad)`` sharded Ry arrays from ``SlabIO``."""
        from file_io.mpa_store import _pole_range

        if not return_sharded or to_unit not in (None, "Ry"):
            raise ValueError(
                "DiskPoleSource serves sharded Ry batches only; got "
                f"return_sharded={return_sharded}, to_unit={to_unit!r}"
            )
        if unfold and self.q_wedge is not None:
            raise ValueError(
                "DiskPoleSource: the fields are on the q wedge; the Sigma "
                "executor reads them there (unfold=False) and unfolds on load"
            )
        _pole_range(self.ledger, pole_slice, "DiskPoleSource.read")
        om, b, d = self.read_subtile_2d(
            0, self._ml, 0, self._nl,
            include_odd=bool(include_odd),
            consume=False,
            pole_slice=pole_slice,
        )
        if consume:
            self.release()
        return om, b, d

    def pack_to_disk(self, mu_basis, *, consume: bool = False) -> "DiskPoleSource":
        """Stream-pack ALL poles ``p_idx in range(n_poles)`` 1-q at a time into a packed :class:`DiskPoleSource`.

        Keeps Host RAM strictly ``O(1)`` (0 B pole spills) and GPU RAM bounded to 1-q
        while preserving every pole (single-pole PPM and multi-pole MPA ``n_p >= 1``)
        and unlinking the scratch file cleanly on release or error.
        """
        if mu_basis is None or getattr(mu_basis, "is_identity", False) or self.already_packed:
            return self
        n_p = int(self.n_poles)
        n_q = int(self.n_q)
        n_pk = int(mu_basis.n_packed)
        mu_can = int(mu_basis.n_canonical)
        if int(self._store.n_mu_pad) != mu_can:
            raise ValueError(
                f"DiskPoleSource.pack_to_disk: store mu extent {int(self._store.n_mu_pad)} "
                f"!= canonical basis extent {mu_can}"
            )
        elem_b = int(self._store.omega_dtype.itemsize) + (
            2 if self._store.ordered else 1
        ) * int(self._store.b_dtype.itemsize)
        expected_b = n_p * n_q * n_pk * n_pk * elem_b
        scratch_dir = os.path.dirname(os.path.abspath(self._store.path)) or "."
        packed_path = make_disk_pole_scratch_path(
            scratch_dir, tag="packed", expected_bytes=expected_b,
        )
        dst_store = DiskPoleStore(
            packed_path,
            n_p=n_p,
            n_q=n_q,
            n_mu_pad=n_pk,
            mesh_xy=self.mesh_xy,
            omega_dtype=self._store.omega_dtype,
            ordered=self._store.ordered,
            has_valid=False,
            owned=True,
            write_strip_cap_bytes=self._store.write_strip_cap_bytes,
            read_strip_cap_bytes=self._store.read_strip_cap_bytes,
        )
        src_io, close_src = self._get_read_io()
        try:
            dst_store.open_write()
            for p_idx in range(n_p):
                for q in range(n_q):
                    o_sl = b_sl = d_sl = None
                    o_pk = b_pk = d_pk = None
                    try:
                        o_sl = self._store.read_1q_field(src_io, "Omega", q, p_idx=p_idx)
                        b_sl = self._store.read_1q_field(src_io, "B", q, p_idx=p_idx)
                        if self._store.ordered:
                            d_sl = self._store.read_1q_field(src_io, "B_odd", q, p_idx=p_idx)
                        o_pk = mu_basis.pack_operator(o_sl, consume=True)
                        if o_pk is not o_sl:
                            _delete_array(o_sl)
                        o_sl = None
                        b_pk = mu_basis.pack_operator(b_sl, consume=True)
                        if b_pk is not b_sl:
                            _delete_array(b_sl)
                        b_sl = None
                        if d_sl is not None:
                            d_pk = mu_basis.pack_operator(d_sl, consume=True)
                            if d_pk is not d_sl:
                                _delete_array(d_sl)
                            d_sl = None
                        dst_store.write_1q(
                            q, o_pk, b_pk, None, d_pk, p_idx=p_idx, delete=True,
                        )
                        o_pk = b_pk = d_pk = None
                    finally:
                        for _a in (o_sl, b_sl, d_sl, o_pk, b_pk, d_pk):
                            _delete_array(_a)
            dst_store.finish_writes()
        except BaseException:
            dst_store.release(unlink=True)
            raise
        finally:
            if close_src:
                self._store.close_io()
        if consume:
            self.release()
        return DiskPoleSource(
            dst_store,
            n_mu_logical=int(self.ledger["n_mu"]),
            provenance=dict(self.ledger.get("provenance", {})),
            q_wedge=self.q_wedge,
            axis=(
                True
                if (self.q_wedge is None and self.ledger.get("q_storage") == "ibz")
                else None
            ),
            already_packed=True,
            owns_store=True,
        )

    def release(self) -> None:
        """Close ``SlabIO`` handle and unlink the owned scratch file (idempotent)."""
        if self._released:
            return
        self._released = True
        self._ctx_depth = 0
        self._store.release(unlink=self._owns_store)


# ---------------------------------------------------------------------------
# Streaming exact radix tail selection & finalize on DiskPoleStore
# ---------------------------------------------------------------------------

_F64_MAX_FINITE_I64 = 0x7FEFFFFFFFFFFFFF


def _disk_radix_tail_boundaries(
    store: DiskPoleStore,
    star_np: np.ndarray,
    *,
    tail_divisor: int,
    workers: int,
    chunk_bytes: int,
    extract_limit: int = 4_000_000,
    hist16_loc: np.ndarray | None = None,
    min_key_global: int | None = None,
    max_key_global: int | None = None,
) -> dict:
    """Bit-exact order-statistic tail boundaries over ``DiskPoleStore`` in <= 1-2 POSIX/SlabIO passes.

    When ``hist16_loc`` (precomputed on GPU inside ``_gn_ppm_fit_1q_from_w``) is
    provided, Pass 1 (reading the entire ``Omega`` + ``valid_mask`` dataset) is
    SKIPPED completely; Pass 2 then reads via pure POSIX ``os.preadv`` (falling
    back seamlessly to ``SlabIO`` if non-contiguous) using exact closed ``int64``
    interval checks without copying ``om_c[elig]``.
    """
    del workers, chunk_bytes
    nq = int(store.n_q)
    i64_max = int(np.iinfo(np.int64).max)
    fields = ("Omega", "valid_mask") if store.has_valid else ("Omega",)
    p_io = store.open_posix_io("r")
    io = p_io if p_io is not None else store.open_io("r")
    try:
        def _scan_min_max_keys() -> tuple[int, int]:
            mn_l = i64_max
            mx_l = 0
            for q in range(nq):
                for _r0, _r1, strip in store.iter_q_row_strips(q, fields=fields, p_idx=0, io=io):
                    om_map = strip["Omega"]
                    val_map = strip.get("valid_mask")
                    for dev, om_buf in om_map.items():
                        om_c = np.ascontiguousarray(om_buf, dtype=np.float64)
                        val_c = None if val_map is None else val_map[dev]
                        k_view = om_c.view(np.int64)
                        elig = (k_view >= 1) & (k_view <= _F64_MAX_FINITE_I64)
                        if val_c is not None:
                            elig &= val_c
                        if np.any(elig):
                            mn = int(k_view.min(initial=i64_max, where=elig))
                            mx = int(k_view.max(initial=0, where=elig))
                            if mn < mn_l:
                                mn_l = mn
                            if mx > mx_l:
                                mx_l = mx
            g_mm = _coll.all_gather_processes(np.asarray([mn_l, mx_l], dtype=np.int64))
            return int(np.min(g_mm[:, 0])), int(np.max(g_mm[:, 1]))

        if hist16_loc is not None:
            h16_loc = np.asarray(hist16_loc, dtype=np.int64).reshape(65536)
            all_h16 = _coll.all_gather_processes(h16_loc)
            hist16_glob = np.sum(all_h16, axis=0, dtype=np.int64)
            n_valid_global = int(np.sum(hist16_glob, dtype=np.int64))
            budget = n_valid_global // int(tail_divisor)
            if n_valid_global <= 0 or budget <= 0:
                if n_valid_global > 0:
                    if min_key_global is None or max_key_global is None:
                        min_key, max_key = _scan_min_max_keys()
                    else:
                        min_key, max_key = int(min_key_global), int(max_key_global)
                else:
                    min_key = max_key = 0
                return dict(
                    n_valid_global=n_valid_global,
                    budget=budget,
                    lower_key=0,
                    upper_key=0,
                    use_le=False,
                    use_ge=False,
                    min_key=min_key,
                    max_key=max_key,
                )
            min_key = int(min_key_global) if min_key_global is not None else 0
            max_key = int(max_key_global) if max_key_global is not None else 0
        else:
            # Fallback Pass 1: 16-bit top prefix (bits 48..63) + n_valid + min_key + max_key.
            is_le_host = sys.byteorder == "little"
            n_valid_loc = 0
            min_key_loc = i64_max
            max_key_loc = 0
            h16_loc = np.zeros(65536, dtype=np.int64)
            for q in range(nq):
                w_q = int(star_np[q])
                for _r0, _r1, strip in store.iter_q_row_strips(q, fields=fields, p_idx=0, io=io):
                    om_map = strip["Omega"]
                    val_map = strip.get("valid_mask")
                    for dev, om_buf in om_map.items():
                        om_c = np.asarray(om_buf, dtype=np.float64)
                        if not om_c.flags.c_contiguous:
                            om_c = np.ascontiguousarray(om_c)
                        val_c = None if val_map is None else val_map[dev]
                        k_view = om_c.view(np.int64)
                        elig = (k_view >= 1) & (k_view <= _F64_MAX_FINITE_I64)
                        if val_c is not None:
                            elig &= val_c
                        cnt_raw = int(np.count_nonzero(elig))
                        if cnt_raw == 0:
                            continue
                        n_valid_loc += cnt_raw * w_q
                        mn = int(k_view.min(initial=i64_max, where=elig))
                        mx = int(k_view.max(initial=0, where=elig))
                        if mn < min_key_loc:
                            min_key_loc = mn
                        if mx > max_key_loc:
                            max_key_loc = mx
                        if is_le_host and om_c.dtype.byteorder in ("=", "<", "|"):
                            top16_el = om_c.view(np.uint16)[:, 3::4][elig]
                        else:
                            top16_el = k_view[elig] >> 48
                        h16_loc += (
                            np.bincount(top16_el, minlength=65536).astype(np.int64, copy=False) * w_q
                        )

            g_meta = _coll.all_gather_processes(
                np.asarray([n_valid_loc, min_key_loc, max_key_loc], dtype=np.int64)
            )
            n_valid_global = int(np.sum(g_meta[:, 0]))
            min_key = int(np.min(g_meta[:, 1])) if n_valid_global > 0 else 0
            max_key = int(np.max(g_meta[:, 2])) if n_valid_global > 0 else 0
            budget = n_valid_global // int(tail_divisor)

            if n_valid_global <= 0 or budget <= 0:
                return dict(
                    n_valid_global=n_valid_global,
                    budget=budget,
                    lower_key=0,
                    upper_key=0,
                    use_le=False,
                    use_ge=False,
                    min_key=min_key,
                    max_key=max_key,
                )

            all_h16 = _coll.all_gather_processes(h16_loc)
            hist16_glob = np.sum(all_h16, axis=0, dtype=np.int64)

        csum16 = np.cumsum(hist16_glob)
        target0 = budget
        target1 = n_valid_global - budget + 1

        b0 = int(np.searchsorted(csum16, target0, side="left"))
        lt0 = int(csum16[b0 - 1]) if b0 > 0 else 0
        rem0 = target0 - lt0
        pref0 = b0
        # Use global max across ranks so EVERY rank agrees identically on do_ext0/do_ext1
        # and enters collective SlabIO.read_slab in lockstep (no multi-rank deadlock).
        loc_cnt0 = int(np.max(all_h16[:, b0]))
        last_h0_b0 = int(hist16_glob[b0])

        b1 = int(np.searchsorted(csum16, target1, side="left"))
        lt1 = int(csum16[b1 - 1]) if b1 > 0 else 0
        rem1 = target1 - lt1
        pref1 = b1
        loc_cnt1 = int(np.max(all_h16[:, b1]))

        ext0: list[tuple[np.ndarray, int]] | None = None
        ext1: list[tuple[np.ndarray, int]] | None = None

        for shift in (40, 32, 24, 16, 8, 0):
            parent_shift = shift + 8
            do_ext0 = (ext0 is None) and (loc_cnt0 <= int(extract_limit)) and (shift > 0)
            do_ext1 = (ext1 is None) and (loc_cnt1 <= int(extract_limit)) and (shift > 0)

            h0_loc = np.zeros(256, dtype=np.int64)
            h1_loc = np.zeros(256, dtype=np.int64)
            cand_ext0: list[tuple[np.ndarray, int]] = []
            cand_ext1: list[tuple[np.ndarray, int]] = []

            need_scan0 = ext0 is None
            need_scan1 = ext1 is None
            if need_scan0 or need_scan1:
                same_pref = need_scan0 and need_scan1 and (pref0 == pref1)
                lo0 = max(1, pref0 << parent_shift)
                hi0 = min(_F64_MAX_FINITE_I64, ((pref0 + 1) << parent_shift) - 1)
                lo1 = max(1, pref1 << parent_shift)
                hi1 = min(_F64_MAX_FINITE_I64, ((pref1 + 1) << parent_shift) - 1)
                for q in range(nq):
                    w_q = int(star_np[q])
                    for _r0, _r1, strip in store.iter_q_row_strips(q, fields=fields, p_idx=0, io=io):
                        om_map = strip["Omega"]
                        val_map = strip.get("valid_mask")
                        for dev, om_buf in om_map.items():
                            om_c = np.asarray(om_buf, dtype=np.float64)
                            if not om_c.flags.c_contiguous:
                                om_c = np.ascontiguousarray(om_c)
                            val_c = None if val_map is None else val_map[dev]
                            k_view = om_c.view(np.int64)
                            if need_scan0:
                                m0 = (k_view >= lo0) & (k_view <= hi0)
                                if np.any(m0):
                                    if val_c is not None:
                                        m0 &= val_c
                                    if np.any(m0):
                                        km0 = k_view[m0]
                                        lh0 = (
                                            np.bincount((km0 >> shift) & 0xFF, minlength=256)
                                            .astype(np.int64, copy=False) * w_q
                                        )
                                        h0_loc += lh0
                                        if do_ext0:
                                            cand_ext0.append((km0, w_q))
                                        if same_pref:
                                            h1_loc += lh0
                                            if do_ext1:
                                                cand_ext1.append((km0, w_q))
                            if need_scan1 and not same_pref:
                                m1 = (k_view >= lo1) & (k_view <= hi1)
                                if np.any(m1):
                                    if val_c is not None:
                                        m1 &= val_c
                                    if np.any(m1):
                                        km1 = k_view[m1]
                                        h1_loc += (
                                            np.bincount((km1 >> shift) & 0xFF, minlength=256)
                                            .astype(np.int64, copy=False) * w_q
                                        )
                                        if do_ext1:
                                            cand_ext1.append((km1, w_q))

            if not need_scan0:
                for km0, w_q in ext0:
                    if km0.size:
                        h0_loc += (
                            np.bincount((km0 >> shift) & 0xFF, minlength=256)
                            .astype(np.int64, copy=False) * w_q
                        )
            if not need_scan1:
                for km1, w_q in ext1:
                    if km1.size:
                        h1_loc += (
                            np.bincount((km1 >> shift) & 0xFF, minlength=256)
                            .astype(np.int64, copy=False) * w_q
                        )

            g_both = _coll.all_gather_processes(np.concatenate((h0_loc, h1_loc)))
            h0 = np.sum(g_both[:, :256], axis=0, dtype=np.int64)
            h1 = np.sum(g_both[:, 256:], axis=0, dtype=np.int64)

            cs0 = np.cumsum(h0)
            b0 = int(np.searchsorted(cs0, rem0, side="left"))
            add_lt0 = int(cs0[b0 - 1]) if b0 > 0 else 0
            lt0 += add_lt0
            rem0 -= add_lt0
            pref0 = (pref0 << 8) | b0
            loc_cnt0 = int(np.max(g_both[:, b0]))
            last_h0_b0 = int(h0[b0])

            cs1 = np.cumsum(h1)
            b1 = int(np.searchsorted(cs1, rem1, side="left"))
            add_lt1 = int(cs1[b1 - 1]) if b1 > 0 else 0
            lt1 += add_lt1
            rem1 -= add_lt1
            pref1 = (pref1 << 8) | b1
            loc_cnt1 = int(np.max(g_both[:, 256 + b1]))

            if not need_scan0:
                ext0 = [
                    (f, w_q) for km0, w_q in ext0
                    if (f := km0[((km0 >> shift) & 0xFF) == b0]).size
                ]
            elif do_ext0:
                ext0 = [
                    (f, w_q) for km0, w_q in cand_ext0
                    if (f := km0[((km0 >> shift) & 0xFF) == b0]).size
                ]
            if not need_scan1:
                ext1 = [
                    (f, w_q) for km1, w_q in ext1
                    if (f := km1[((km1 >> shift) & 0xFF) == b1]).size
                ]
            elif do_ext1:
                ext1 = [
                    (f, w_q) for km1, w_q in cand_ext1
                    if (f := km1[((km1 >> shift) & 0xFF) == b1]).size
                ]

        n_lower_le = lt0 + last_h0_b0
        n_upper_ge = n_valid_global - lt1
        return dict(
            n_valid_global=n_valid_global,
            budget=budget,
            lower_key=int(pref0),
            upper_key=int(pref1),
            use_le=(n_lower_le <= budget),
            use_ge=(n_upper_ge <= budget),
            min_key=min_key,
            max_key=max_key,
        )
    finally:
        if p_io is not None:
            p_io.close()
        else:
            store.close_io()


def finalize_disk_gn_ppm_fit(
    store: DiskPoleStore,
    *,
    z_probe: complex,
    fallback_omega: float,
    n_valid: int,
    omega_min_raw: float,
    omega_max_raw: float,
    coarsen_extreme_tails: bool,
    ordered: bool,
    q_neg_index=None,
    q_star=None,
    q_partner=None,
    q_partner_table=None,
    xy_mesh=None,
    hist16_loc: np.ndarray | None = None,
    _chunk_bytes: int = _CPU_SCAN_CHUNK_BYTES,
) -> tuple[DiskPoleStore, dict]:
    """Exact global tail coarsening + streaming in-place ``B_odd`` on :class:`DiskPoleStore`.

    Bit-identical to :func:`gw.minimax_screening.finalize_host_staged_gn_ppm_fit`
    with ``0 B`` full-pole Host RAM retention, pure-POSIX ``os.preadv``/``os.pwritev``
    (automatic ``SlabIO`` fallback), precomputed 16-bit GPU histogram pass-skipping,
    fused single-pass flag/retained-range extraction, and dirty-strip-only rewrites.
    """
    import math as _math
    from common import timing
    from gw.minimax_screening import (
        GN_PPM_EXTREME_TAIL_DIVISOR,
        _host_cpu_workers,
        _orbit_interior_1q_host_or_stream,
        _orbit_interior_bool_full,
    )

    nq = int(store.n_q)
    n_mu = int(store.n_mu_pad)
    star_np = (
        np.ones(nq, dtype=np.int64) if q_star is None
        else np.asarray(q_star, dtype=np.int64).reshape(-1)
    )
    workers = _host_cpu_workers()

    n_tail_low = 0
    n_tail_high = 0
    omega_min_after = float(omega_min_raw)
    omega_max_after = float(omega_max_raw)
    tail_anchor = float("nan")
    odd_even_residue_ratio = None

    if coarsen_extreme_tails:
        if q_partner_table is not None:
            p_rows = np.asarray(q_partner_table[0], dtype=np.int32).reshape(-1)
            p_perm = (
                None if q_partner_table[1] is None
                else np.ascontiguousarray(q_partner_table[1], dtype=np.int32)
            )
            if p_rows.shape != (nq,):
                raise ValueError(
                    f"finalize_disk_gn_ppm_fit: q_partner_table rows length {p_rows.shape} != ({nq},)."
                )
        elif q_partner is None:
            if q_neg_index is None:
                raise ValueError(
                    "finalize_disk_gn_ppm_fit: coarsen_extreme_tails=True requires "
                    "q_neg_index (full BZ) or q_partner (q wedge)."
                )
            p_rows = np.asarray(q_neg_index, dtype=np.int32).reshape(-1)
            if p_rows.shape != (nq,):
                raise ValueError(
                    f"GN tail policy q_neg_index extent must equal flat q extent; got {p_rows.shape}."
                )
            p_perm = None
        else:
            p_rows = None
            p_perm = None

        tail_records: list[dict] = [{} for _ in range(nq)]
        with timing.section("gn_ppm.fit.tail_mask"):
            binfo = _disk_radix_tail_boundaries(
                store,
                star_np,
                tail_divisor=GN_PPM_EXTREME_TAIL_DIVISOR,
                workers=workers,
                chunk_bytes=_chunk_bytes,
                hist16_loc=hist16_loc,
            )
            n_valid_global = int(binfo["n_valid_global"])
            budget_global = int(binfo["budget"])
            lower_key = int(binfo["lower_key"])
            upper_key = int(binfo["upper_key"])
            use_le = bool(binfo["use_le"])
            use_ge = bool(binfo["use_ge"])
            fb_f64 = float(fallback_omega)

            if n_valid_global <= 0 or budget_global <= 0:
                n_tail_low = 0
                n_tail_high = 0
                tail_anchor = float("nan")
                if n_valid and n_valid_global > 0:
                    omega_min_after = float(
                        np.array([binfo["min_key"]], dtype=np.int64).view(np.float64)[0]
                    )
                    omega_max_after = float(
                        np.array([binfo["max_key"]], dtype=np.int64).view(np.float64)[0]
                    )
            else:
                fields_om = ("Omega", "valid_mask") if store.has_valid else ("Omega",)
                i64_max = int(np.iinfo(np.int64).max)
                lo_hi = lower_key if use_le else (lower_key - 1)
                hi_lo = upper_key if use_ge else (upper_key + 1)
                empty_i64 = np.empty(0, dtype=np.int64)
                empty_f64 = np.empty(0, dtype=np.float64)
                r_posix = store.open_posix_io("r")
                r_io = r_posix if r_posix is not None else store.open_io("r")
                try:
                    def _build_flags_1q(q_idx: int) -> tuple[dict, dict]:
                        """Single disk pass per q: candidate flags + central min/max + sparse candidates."""
                        out_f: dict = {}
                        cent_state: dict = {}
                        idx_parts: dict[object, list[np.ndarray]] = {}
                        om_parts: dict[object, list[np.ndarray]] = {}
                        for r0, r1, strip in store.iter_q_row_strips(
                            q_idx, fields=fields_om, p_idx=0, io=r_io
                        ):
                            om_map = strip["Omega"]
                            val_map = strip.get("valid_mask")
                            for dev, om_buf in om_map.items():
                                if dev not in out_f:
                                    out_f[dev] = np.zeros(
                                        (1, store.ml, store.nl), dtype=np.uint8, order="C"
                                    )
                                    cent_state[dev] = [False, i64_max, 0]
                                    idx_parts[dev] = []
                                    om_parts[dev] = []
                                om_c = np.asarray(om_buf, dtype=np.float64)
                                if not om_c.flags.c_contiguous:
                                    om_c = np.ascontiguousarray(om_c)
                                val_c = None if val_map is None else val_map[dev]
                                k_view = om_c.view(np.int64)
                                elig = (k_view >= 1) & (k_view <= _F64_MAX_FINITE_I64)
                                if val_c is not None:
                                    elig &= val_c
                                if not np.any(elig):
                                    continue
                                lo_m = (elig & (k_view <= lo_hi)) if lo_hi >= 1 else None
                                hi_m = (elig & (k_view >= hi_lo)) if hi_lo <= _F64_MAX_FINITE_I64 else None
                                has_lo = (lo_m is not None) and bool(np.any(lo_m))
                                has_hi = (hi_m is not None) and bool(np.any(hi_m))
                                fl_c = out_f[dev][0, r0:r1, :]
                                if has_lo:
                                    fl_c[lo_m] = 1
                                if has_hi:
                                    fl_c[hi_m] |= 2
                                if has_lo and has_hi:
                                    cand_m = lo_m | hi_m
                                elif has_lo:
                                    cand_m = lo_m
                                elif has_hi:
                                    cand_m = hi_m
                                else:
                                    cand_m = None
                                if cand_m is not None:
                                    cent_m = elig & (~cand_m)
                                    c_idx = (
                                        np.flatnonzero(cand_m).astype(np.int64, copy=False)
                                        + np.int64(r0 * store.nl)
                                    )
                                    idx_parts[dev].append(c_idx)
                                    om_parts[dev].append(om_c[cand_m])
                                else:
                                    cent_m = elig
                                if np.any(cent_m):
                                    st = cent_state[dev]
                                    st[0] = True
                                    c_mn = int(k_view.min(initial=i64_max, where=cent_m))
                                    c_mx = int(k_view.max(initial=0, where=cent_m))
                                    if c_mn < st[1]:
                                        st[1] = c_mn
                                    if c_mx > st[2]:
                                        st[2] = c_mx
                        out_info: dict = {}
                        for dev in out_f:
                            c_any, c_mn, c_mx = cent_state[dev]
                            ip = idx_parts[dev]
                            op = om_parts[dev]
                            cand_idx = (
                                np.concatenate(ip) if len(ip) > 1
                                else (ip[0] if ip else empty_i64)
                            )
                            cand_om = (
                                np.concatenate(op) if len(op) > 1
                                else (op[0] if op else empty_f64)
                            )
                            out_info[dev] = (c_any, c_mn, c_mx, cand_idx, cand_om)
                        return out_f, out_info

                    n_low_loc = 0
                    n_high_loc = 0
                    any_retained_loc = False
                    any_tail_loc = False
                    retained_min_loc = float("inf")
                    retained_max_loc = float("-inf")

                    def _absorb_q(q_idx: int, inter_slot: dict, q_info: dict) -> None:
                        """Fold orbit-closed tail counts & retained min/max with ZERO disk re-reads."""
                        nonlocal n_low_loc, n_high_loc, any_retained_loc, any_tail_loc
                        nonlocal retained_min_loc, retained_max_loc
                        w_q = int(star_np[q_idx])
                        for dev, inter_3d in inter_slot.items():
                            c_any, c_mn_k, c_mx_k, cand_idx, cand_om = q_info[dev]
                            if c_any:
                                any_retained_loc = True
                                r_mn = float(np.array([c_mn_k], dtype=np.int64).view(np.float64)[0])
                                r_mx = float(np.array([c_mx_k], dtype=np.int64).view(np.float64)[0])
                                if r_mn < retained_min_loc:
                                    retained_min_loc = r_mn
                                if r_mx > retained_max_loc:
                                    retained_max_loc = r_mx
                            if cand_idx.size:
                                iv = inter_3d.reshape(-1)[cand_idx]
                                n_low_loc += w_q * int(np.count_nonzero(iv & 1))
                                n_high_loc += w_q * int(np.count_nonzero(iv & 2))
                                tail_sel = iv != 0
                                if np.any(tail_sel):
                                    any_tail_loc = True
                                    nz = cand_idx[tail_sel]
                                    if nz.size * 8 <= inter_3d.nbytes:
                                        tail_records[q_idx][dev] = nz
                                    else:
                                        tail_records[q_idx][dev] = np.ascontiguousarray(
                                            inter_3d != 0, dtype=bool
                                        )
                                rescued = ~tail_sel
                                if np.any(rescued):
                                    any_retained_loc = True
                                    om_res = cand_om[rescued]
                                    r_mn = float(om_res.min())
                                    r_mx = float(om_res.max())
                                    if r_mn < retained_min_loc:
                                        retained_min_loc = r_mn
                                    if r_mx > retained_max_loc:
                                        retained_max_loc = r_mx

                    if p_rows is not None:
                        is_involution = (
                            p_perm is None
                            and bool(np.array_equal(p_rows[p_rows], np.arange(nq, dtype=np.int32)))
                        )
                        if is_involution:
                            for q in range(nq):
                                mq = int(p_rows[q])
                                if mq < q:
                                    continue
                                fq, info_q = _build_flags_1q(q)
                                if mq == q:
                                    fmq, info_mq = fq, info_q
                                else:
                                    fmq, info_mq = _build_flags_1q(mq)
                                inter = _orbit_interior_1q_host_or_stream(
                                    fq, fmq, is_self=(mq == q), perm=None,
                                    xy_mesh=xy_mesh, sharding_3d=store.sharding_3d, n_mu=n_mu,
                                )
                                _absorb_q(q, inter, info_q)
                                if mq != q:
                                    _absorb_q(mq, inter, info_mq)
                                del fq, fmq, info_q, info_mq, inter
                        else:
                            for q in range(nq):
                                mq = int(p_rows[q])
                                perm_q = None if p_perm is None else p_perm[q]
                                fq, info_q = _build_flags_1q(q)
                                if mq == q:
                                    fmq = fq
                                else:
                                    fmq, _ = _build_flags_1q(mq)
                                inter = _orbit_interior_1q_host_or_stream(
                                    fq, fmq, is_self=(mq == q), perm=perm_q,
                                    xy_mesh=xy_mesh, sharding_3d=store.sharding_3d, n_mu=n_mu,
                                )
                                _absorb_q(q, inter, info_q)
                                del fq, fmq, info_q, inter
                    else:
                        sh_3d = store.sharding_3d
                        built_all = [_build_flags_1q(q) for q in range(nq)]
                        cand_all = [b[0] for b in built_all]
                        info_all = [b[1] for b in built_all]
                        del built_all

                        def _run_bit_mask(bit_val: int):
                            sp_b = _coll.allocate_q_host_spill(store.shape, bool, sh_3d)
                            for q in range(nq):
                                sp_b.q_shards[q] = {
                                    d: np.ascontiguousarray((a & bit_val) != 0, dtype=bool)
                                    for d, a in cand_all[q].items()
                                }
                            m_dev = _coll.restore_q_host_spill_streaming(sp_b, consume=True)
                            inter_dev = None
                            try:
                                inter_dev = _orbit_interior_bool_full(
                                    m_dev, xy_mesh=xy_mesh, q_partner=q_partner,
                                )
                                sp_out = _coll.spill_to_q_host(inter_dev, delete=True)
                                inter_dev = None
                                return sp_out
                            finally:
                                for _a in (inter_dev, m_dev):
                                    _delete_array(_a)

                        lo_spill = _run_bit_mask(1)
                        hi_spill = _run_bit_mask(2)
                        del cand_all
                        for q in range(nq):
                            inter_q = {
                                d: (
                                    lo_spill.q_shards[q][d].astype(np.uint8)
                                    | (hi_spill.q_shards[q][d].astype(np.uint8) << 1)
                                )
                                for d in lo_spill.q_shards[q]
                            }
                            _absorb_q(q, inter_q, info_all[q])
                            info_all[q] = None
                            _coll.release_q_slice(lo_spill, q, q + 1)
                            _coll.release_q_slice(hi_spill, q, q + 1)
                finally:
                    if r_posix is not None:
                        r_posix.close()
                    else:
                        store.close_io()

                g_i = _coll.all_gather_processes(
                    np.asarray(
                        [n_low_loc, n_high_loc, int(any_retained_loc), int(any_tail_loc)],
                        dtype=np.int64,
                    )
                )
                g_f = _coll.all_gather_processes(
                    np.asarray([retained_min_loc, retained_max_loc], dtype=np.float64)
                )
                n_tail_low = int(np.sum(g_i[:, 0]))
                n_tail_high = int(np.sum(g_i[:, 1]))
                any_retained = bool(np.any(g_i[:, 2] != 0))
                any_tail = bool(np.any(g_i[:, 3] != 0))
                retained_min = float(np.min(g_f[:, 0]))
                retained_max = float(np.max(g_f[:, 1]))

                anchor_raw = (
                    float(np.clip(fb_f64, retained_min, retained_max))
                    if any_retained else fb_f64
                )
                if n_valid:
                    omega_min_after = (
                        min(retained_min, anchor_raw) if any_tail else retained_min
                    )
                    omega_max_after = (
                        max(retained_max, anchor_raw) if any_tail else retained_max
                    )
                tail_anchor = anchor_raw

            budget = int(n_valid) // GN_PPM_EXTREME_TAIL_DIVISOR
            if n_tail_low > budget or n_tail_high > budget:
                raise RuntimeError(
                    "GATE gn_ppm_extreme_tail_budget: "
                    f"gn_ppm_extreme_tail_counts got: low={n_tail_low}, "
                    f"high={n_tail_high}; want: each count <= budget={budget}."
                )
            if n_valid and (
                omega_min_after < float(omega_min_raw)
                or omega_max_after > float(omega_max_raw)
            ):
                raise RuntimeError(
                    "GATE gn_ppm_extreme_tail_range: omega_support got: "
                    f"before=[{omega_min_raw}, {omega_max_raw}], "
                    f"after=[{omega_min_after}, {omega_max_after}]."
                )

        # Apply sparse tail coarsening + optional B_odd in ONE streaming pass over DiskPoleStore!
        need_tail = (n_tail_low > 0 or n_tail_high > 0)
    else:
        tail_records = [{} for _ in range(nq)]
        need_tail = False

    if need_tail or (ordered and store.ordered):
        omega_p = float(abs(complex(z_probe).imag)) if ordered else 0.0
        wp2 = omega_p * omega_p
        two_wp = 2.0 * omega_p
        b_max_loc = 0.0
        d_max_loc = 0.0
        anchor_f64 = np.float64(tail_anchor)
        fields_upd = ("Omega", "B", "B_odd") if (ordered and store.ordered) else ("Omega", "B")

        p_rw = store.open_posix_io("r+")
        if p_rw is not None:
            try:
                with timing.section("gn_ppm.fit.tail_cpu_apply"):
                    bpe_upd = int(store.omega_dtype.itemsize) + int(store.b_dtype.itemsize) * (
                        2 if (ordered and store.ordered) else 1
                    )
                    sr_upd = max(
                        1,
                        min(store.ml, store.write_strip_cap_bytes // max(1, store.nl * bpe_upd)),
                    )
                    for q in range(nq):
                        rec = tail_records[q]
                        if not (ordered and store.ordered) and not rec:
                            continue
                        dev_nz: dict = {}
                        for dev, sel in rec.items():
                            nz = (
                                np.flatnonzero(sel)
                                if sel.dtype == bool
                                else np.asarray(sel, dtype=np.int64)
                            )
                            if nz.size:
                                dev_nz[dev] = nz
                        if not (ordered and store.ordered):
                            if not dev_nz:
                                continue
                            # Pure POSIX rank-local sparse strip update: ONLY read/write dirty strips!
                            for r0 in range(0, store.ml, sr_upd):
                                r1 = min(store.ml, r0 + sr_upd)
                                lo_flat = int(r0) * int(store.nl)
                                hi_flat = int(r1) * int(store.nl)
                                dirty_hits: dict = {}
                                for dev, nz in dev_nz.items():
                                    hit = nz[(nz >= lo_flat) & (nz < hi_flat)] - lo_flat
                                    if hit.size:
                                        dirty_hits[dev] = hit
                                if not dirty_hits:
                                    continue
                                strip = store.read_q_row_strip_posix(
                                    p_rw, q, r0, r1, fields=("Omega", "B"), p_idx=0,
                                    devices=tuple(dirty_hits.keys()),
                                )
                                out_om = {}
                                out_b = {}
                                for dev, hit in dirty_hits.items():
                                    om_arr = strip["Omega"][dev]
                                    b_arr = strip["B"][dev]
                                    om_f = om_arr.reshape(-1)
                                    b_f = b_arr.reshape(-1)
                                    scale = anchor_f64 / om_f[hit]
                                    b_f[hit] *= scale
                                    om_f[hit] = anchor_f64
                                    out_om[dev] = om_arr
                                    out_b[dev] = b_arr
                                store.write_q_row_strip_np(
                                    p_rw, q, r0, r1, p_idx=0,
                                    field_maps={"Omega": out_om, "B": out_b},
                                )
                        else:
                            for r0, r1, strip in store.iter_q_row_strips(
                                q, fields=fields_upd, p_idx=0, io=p_rw
                            ):
                                lo_flat = int(r0) * int(store.nl)
                                hi_flat = int(r1) * int(store.nl)
                                om_map = strip["Omega"]
                                b_map = strip["B"]
                                d_map = strip["B_odd"]
                                out_om = {}
                                out_b = {}
                                out_d = {}
                                for dev, om_arr in om_map.items():
                                    b_arr = b_map[dev]
                                    nz = dev_nz.get(dev)
                                    dev_mod = False
                                    if need_tail and nz is not None and nz.size:
                                        hit = nz[(nz >= lo_flat) & (nz < hi_flat)] - lo_flat
                                        if hit.size:
                                            om_f = om_arr.reshape(-1)
                                            b_f = b_arr.reshape(-1)
                                            scale = anchor_f64 / om_f[hit]
                                            b_f[hit] *= scale
                                            om_f[hit] = anchor_f64
                                            dev_mod = True
                                    b_sq = np.square(b_arr.real) + np.square(b_arr.imag)
                                    idx_b = int(np.argmax(b_sq))
                                    b_sq_m = float(b_sq.reshape(-1)[idx_b])
                                    if (not _math.isfinite(b_sq_m)) or (b_sq_m == 0.0 and np.any(b_arr != 0)):
                                        b_max_c = float(np.max(np.abs(b_arr)))
                                    else:
                                        b_max_c = float(np.abs(b_arr.reshape(-1)[idx_b]))
                                    if b_max_c > b_max_loc:
                                        b_max_loc = b_max_c

                                    d_arr = np.array(d_map[dev], dtype=np.complex128, copy=True, order="C")
                                    pos = om_arr > 0.0
                                    scale_d = np.square(om_arr)
                                    scale_d += wp2
                                    scale_d /= two_wp
                                    d_re = d_arr.real
                                    d_im = d_arr.imag
                                    new_im = np.multiply(d_re, scale_d)
                                    new_im[~pos] = 0.0
                                    np.multiply(d_im, scale_d, out=d_re)
                                    np.negative(d_re, out=d_re)
                                    d_re[~pos] = 0.0
                                    d_im[:] = new_im

                                    d_sq = np.square(d_arr.real) + np.square(d_arr.imag)
                                    idx_d = int(np.argmax(d_sq))
                                    d_sq_m = float(d_sq.reshape(-1)[idx_d])
                                    if (not _math.isfinite(d_sq_m)) or (d_sq_m == 0.0 and np.any(d_arr != 0)):
                                        d_max_c = float(np.max(np.abs(d_arr)))
                                    else:
                                        d_max_c = float(np.abs(d_arr.reshape(-1)[idx_d]))
                                    if d_max_c > d_max_loc:
                                        d_max_loc = d_max_c
                                    out_d[dev] = d_arr
                                    if dev_mod:
                                        out_om[dev] = om_arr
                                        out_b[dev] = b_arr
                                w_maps: dict[str, dict] = {"B_odd": out_d}
                                if out_om:
                                    w_maps["Omega"] = out_om
                                    w_maps["B"] = out_b
                                store.write_q_row_strip_np(
                                    p_rw, q, r0, r1, p_idx=0, field_maps=w_maps
                                )
                    p_rw.fsync()
            finally:
                p_rw.close()
            _coll.barrier("disk_poles.posix_finalize_update")
        else:
            a_io = store.open_io("a")
            try:
                with timing.section("gn_ppm.fit.tail_cpu_apply"):
                    for q in range(nq):
                        rec = tail_records[q]
                        # Collective safety: ALL ranks must enter the same SlabIO reads/writes
                        # for a q whenever ANY rank has tail records (or when ordered=True).
                        has_local_rec = bool(rec)
                        if not (ordered and store.ordered):
                            any_rec_q = bool(
                                np.any(_coll.all_gather_processes(np.asarray(int(has_local_rec), dtype=np.int64)))
                            )
                            if not any_rec_q:
                                continue
                        # Pre-extract per-device sorted flat indices for fast strip intersection.
                        dev_nz = {}
                        for dev, sel in rec.items():
                            nz = np.flatnonzero(sel) if sel.dtype == bool else np.asarray(sel, dtype=np.int64)
                            dev_nz[dev] = nz
                        for r0, r1, strip in store.iter_q_row_strips(
                            q, fields=fields_upd, p_idx=0, io=a_io
                        ):
                            lo_flat = int(r0) * int(store.nl)
                            hi_flat = int(r1) * int(store.nl)
                            om_map = strip["Omega"]
                            b_map = strip["B"]
                            d_map = strip.get("B_odd")
                            out_om = {}
                            out_b = {}
                            out_d = {} if (ordered and store.ordered) else None
                            strip_modified_local = False

                            for dev, om_raw in om_map.items():
                                om_arr = np.array(om_raw, dtype=np.float64, copy=True, order="C")
                                b_arr = np.array(b_map[dev], dtype=np.complex128, copy=True, order="C")
                                nz = dev_nz.get(dev)
                                if need_tail and nz is not None and nz.size:
                                    hit = nz[(nz >= lo_flat) & (nz < hi_flat)] - lo_flat
                                    if hit.size:
                                        om_f = om_arr.reshape(-1)
                                        b_f = b_arr.reshape(-1)
                                        scale = anchor_f64 / om_f[hit]
                                        b_f[hit] *= scale
                                        om_f[hit] = anchor_f64
                                        strip_modified_local = True
                                if ordered and store.ordered and d_map is not None:
                                    # Exact match to _inplace_b_odd_cpu_host:
                                    b_sq = np.square(b_arr.real) + np.square(b_arr.imag)
                                    idx_b = int(np.argmax(b_sq))
                                    b_sq_m = float(b_sq.reshape(-1)[idx_b])
                                    if (not _math.isfinite(b_sq_m)) or (b_sq_m == 0.0 and np.any(b_arr != 0)):
                                        b_max_c = float(np.max(np.abs(b_arr)))
                                    else:
                                        b_max_c = float(np.abs(b_arr.reshape(-1)[idx_b]))
                                    if b_max_c > b_max_loc:
                                        b_max_loc = b_max_c

                                    d_arr = np.array(d_map[dev], dtype=np.complex128, copy=True, order="C")
                                    pos = om_arr > 0.0
                                    scale_d = np.square(om_arr)
                                    scale_d += wp2
                                    scale_d /= two_wp
                                    d_re = d_arr.real
                                    d_im = d_arr.imag
                                    new_im = np.multiply(d_re, scale_d)
                                    new_im[~pos] = 0.0
                                    np.multiply(d_im, scale_d, out=d_re)
                                    np.negative(d_re, out=d_re)
                                    d_re[~pos] = 0.0
                                    d_im[:] = new_im

                                    d_sq = np.square(d_arr.real) + np.square(d_arr.imag)
                                    idx_d = int(np.argmax(d_sq))
                                    d_sq_m = float(d_sq.reshape(-1)[idx_d])
                                    if (not _math.isfinite(d_sq_m)) or (d_sq_m == 0.0 and np.any(d_arr != 0)):
                                        d_max_c = float(np.max(np.abs(d_arr)))
                                    else:
                                        d_max_c = float(np.abs(d_arr.reshape(-1)[idx_d]))
                                    if d_max_c > d_max_loc:
                                        d_max_loc = d_max_c
                                    out_d[dev] = d_arr
                                out_om[dev] = om_arr
                                out_b[dev] = b_arr

                            if ordered and store.ordered:
                                any_tail_strip = bool(
                                    np.any(_coll.all_gather_processes(
                                        np.asarray(int(strip_modified_local), dtype=np.int64)
                                    ))
                                )
                                w_maps = {"B_odd": out_d}
                                if any_tail_strip:
                                    w_maps["Omega"] = out_om
                                    w_maps["B"] = out_b
                                store.write_q_row_strip_np(a_io, q, r0, r1, p_idx=0, field_maps=w_maps)
                            else:
                                any_strip = bool(
                                    np.any(_coll.all_gather_processes(
                                        np.asarray(int(strip_modified_local), dtype=np.int64)
                                    ))
                                )
                                if any_strip:
                                    store.write_q_row_strip_np(
                                        a_io, q, r0, r1, p_idx=0,
                                        field_maps={"Omega": out_om, "B": out_b},
                                    )
                store.finish_writes()
            finally:
                store.close_io()

        if ordered and store.ordered:
            gathered = _coll.all_gather_processes(
                np.asarray([b_max_loc, d_max_loc], dtype=np.float64)
            )
            b_max = float(np.max(gathered[:, 0]))
            d_max = float(np.max(gathered[:, 1]))
            odd_even_residue_ratio = d_max / b_max if b_max > 0.0 else d_max

    stats = dict(
        n_tail_low=n_tail_low,
        n_tail_high=n_tail_high,
        omega_min_after=omega_min_after,
        omega_max_after=omega_max_after,
        tail_anchor_omega=tail_anchor,
        odd_even_residue_ratio=odd_even_residue_ratio,
    )
    return store, stats


__all__ = [
    "DiskPoleSource",
    "DiskPoleStore",
    "disk_poles_policy",
    "finalize_disk_gn_ppm_fit",
    "make_disk_pole_scratch_path",
    "n_bitpack_words",
    "pack_bool_mask_bits_np",
    "unpack_bool_mask_bits_np",
]
