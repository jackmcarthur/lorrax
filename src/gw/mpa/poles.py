"""Rank-local POSIX disk-backed GN/HL-PPM & MPA pole store and reader.

Eliminates multi-tens-of-GB per-rank Host RAM retention for fitted screening
poles (``Omega``, ``B``, optional ``B_odd``, and bit-packed ``valid_mask``) on
large-centroid runs while preserving bit-exact (``0.0 eV``) parity with
:class:`gw.mpa.sigma.MemoryPoleSource`.

Every process stores ONLY its own local device shards in one unlinked-on-open
rank-local binary scratch file managed by
:class:`file_io._rank_local_scratch.RankLocalScratchFile` (inheriting Lustre
striping, ``tmpfs``/DVS refusal guards, crash-proof ``unlink_on_open``, 2-slot
trailing ``sync_file_range + POSIX_FADV_DONTNEED`` write eviction, post-read
``DONTNEED``, bounded ``WILLNEED``, process-wide shared I/O pools,
range-tracked read/write serialization, and sticky ``agree_io_error``):

* ``Omega``: ``(n_p, n_q, n_loc_dev, ml, nl)`` (``float64`` or ``complex128``)
* ``B``: ``(n_p, n_q, n_loc_dev, ml, nl)`` (``complex128``)
* ``B_odd`` (optional): ``(n_p, n_q, n_loc_dev, ml, nl)`` (``complex128``)
* ``valid_mask_bits`` (optional): ``(n_q, n_loc_dev, ml, ceil(nl / 32))`` (``int32``)
"""
from __future__ import annotations

import itertools
import math as _math
import os
import sys
import threading
from concurrent.futures import wait
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import collectives as _coll
from common.log import get_logger
from file_io._rank_local_scratch import (
    RankLocalScratchFile,
    RankLocalScratchMixin,
    align_bytes,
    detach_host_array,
)
from runtime.env_flags import ANNOUNCED as _ENV_ANNOUNCED, ENV_FALSE, ENV_TRUE

log = get_logger(__name__)

_ENV_DISK_POLES = "LORRAX_DISK_POLES"
_WRITE_STRIP_CAP_BYTES = 64 * 1024 * 1024
_READ_STRIP_CAP_BYTES = 256 * 1024 * 1024
_MAX_STAGE_CAP_BYTES = 256 * 1024 * 1024
_CPU_SCAN_CHUNK_BYTES = 16 * 1024 * 1024
_F64_MAX_FINITE_I64 = 0x7FEFFFFFFFFFFFFF

_SEQ_LOCK = threading.Lock()
_SCRATCH_SEQ = itertools.count(1)
_BIT_SHIFTS_U32 = np.arange(32, dtype=np.uint32)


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
    """Allocate a deterministic logical scratch path stem under ``tmp_dir`` with DVS guard."""
    from file_io.paths import DVS_COLLECTIVE_LIMIT, dvs_reason

    base_dir = os.path.abspath(str(tmp_dir))
    os.makedirs(base_dir, exist_ok=True)
    with _SEQ_LOCK:
        seq = next(_SCRATCH_SEQ)
    safe_tag = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(tag))
    job_raw = os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID") or ""
    job_tag = "".join(ch for ch in job_raw if ch.isalnum() or ch in ("_", "-"))
    prefix = f"disk_poles_{safe_tag}_{job_tag}_{seq}" if job_tag else f"disk_poles_{safe_tag}_{seq}"
    path = os.path.join(base_dir, f"{prefix}.scratch.bin")
    reason = dvs_reason(path)
    if reason is not None and int(expected_bytes) > DVS_COLLECTIVE_LIMIT:
        raise RuntimeError(
            f"GATE disk_poles_on_dvs: DiskPoleStore scratch file {path} requires "
            f"{int(expected_bytes) / 1e9:.1f} GB and {reason}; DVS serves collective "
            f"writes at stripe width 1 (limit {DVS_COLLECTIVE_LIMIT / 1e9:.1f} GB); "
            "fix: place tmp/ on striped scratch (Perlmutter: $PSCRATCH)."
        )
    return path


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
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, pad)], mode="constant", constant_values=False)
    grouped = arr.reshape(arr.shape[:-1] + (n_words, 32))
    packed_u32 = np.bitwise_or.reduce(grouped.astype(np.uint32) << _BIT_SHIFTS_U32, axis=-1)
    return np.ascontiguousarray(packed_u32.view(np.int32))


def unpack_bool_mask_bits_np(
    words_i32: np.ndarray, *, col_start: int = 0, n_cols: int, word_start: int = 0,
) -> np.ndarray:
    """Unpack ``int32`` bitwords covering ``[word_start, ...)`` into bool ``(..., n_cols)``."""
    w = np.asarray(words_i32, dtype=np.int32).view(np.uint32)
    bits = ((w[..., None] >> _BIT_SHIFTS_U32) & np.uint32(1)).astype(np.bool_)
    flat = bits.reshape(w.shape[:-1] + (w.shape[-1] * 32,))
    bit_off = int(col_start) - int(word_start) * 32
    return np.ascontiguousarray(flat[..., bit_off : bit_off + int(n_cols)])


# ---------------------------------------------------------------------------
# Shared host-pool runner, numeric micro-helpers & minimal cached JAX kernels
# ---------------------------------------------------------------------------


def _run_host_pool_tasks(fn, tasks: Sequence, n_workers: int) -> list:
    """Run CPU chunk tasks on the shared host copy pool with guaranteed drain."""
    if int(n_workers) <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    pool = _coll._get_host_copy_pool(int(n_workers))
    futs = []
    try:
        for task in tasks:
            futs.append(pool.submit(fn, task))
        return [fut.result() for fut in futs]
    finally:
        if futs:
            wait(futs)


def _build_pole_chunk_tasks(om_map: dict, b_map: dict, d_map: dict | None) -> tuple[list, int]:
    """Slice per-device ``(h, w)`` pole arrays into ``<= _CPU_SCAN_CHUNK_BYTES`` CPU tasks."""
    tasks: list = []
    total_bytes = 0
    for dev, om_arr in om_map.items():
        b_arr = b_map[dev]
        d_arr = None if d_map is None else d_map[dev]
        h_loc, w_loc = om_arr.shape
        chunk_r = max(1, _CPU_SCAN_CHUNK_BYTES // max(1, w_loc * 16))
        total_bytes += int(om_arr.nbytes) + int(b_arr.nbytes) + (0 if d_arr is None else int(d_arr.nbytes))
        for rr0 in range(0, h_loc, chunk_r):
            rr1 = min(h_loc, rr0 + chunk_r)
            tasks.append((
                om_arr[rr0:rr1, :],
                b_arr[rr0:rr1, :],
                None if d_arr is None else d_arr[rr0:rr1, :],
            ))
    return tasks, total_bytes


def _elig_keys(om_buf: np.ndarray, val_buf: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return contiguous ``float64`` omega, ``int64`` IEEE-754 key view, and valid/positive mask."""
    om_c = np.ascontiguousarray(om_buf, dtype=np.float64)
    k_view = om_c.view(np.int64)
    elig = (k_view >= 1) & (k_view <= _F64_MAX_FINITE_I64)
    if val_buf is not None:
        elig &= val_buf
    return om_c, k_view, elig


def _max_abs_c128(arr: np.ndarray) -> float:
    """Overflow/underflow-safe ``max(|arr|)`` matching ``_inplace_b_odd_cpu_host``."""
    sq = np.square(arr.real) + np.square(arr.imag)
    idx = int(np.argmax(sq))
    sq_m = float(sq.reshape(-1)[idx])
    if (not _math.isfinite(sq_m)) or (sq_m == 0.0 and np.any(arr != 0)):
        return float(np.max(np.abs(arr)))
    return float(np.abs(arr.reshape(-1)[idx]))


def _apply_b_odd_inplace(om_arr: np.ndarray, d_arr: np.ndarray, wp2: float, two_wp: float) -> np.ndarray:
    """Transform anti-Hermitian probe residue into ``B_odd`` in place (exact CPU match)."""
    d_c = np.ascontiguousarray(d_arr, dtype=np.complex128)
    pos = om_arr > 0.0
    scale_d = np.square(om_arr)
    scale_d += wp2
    scale_d /= two_wp
    d_re, d_im = d_c.real, d_c.imag
    new_im = np.multiply(d_re, scale_d)
    new_im[~pos] = 0.0
    np.multiply(d_im, scale_d, out=d_re)
    np.negative(d_re, out=d_re)
    d_re[~pos] = 0.0
    d_im[:] = new_im
    return d_c


def _delete_array(arr) -> None:
    if isinstance(arr, jax.Array) and not arr.is_deleted():
        arr.delete()


@lru_cache(maxsize=32)
def _slice_4d_strip_fn(strip_rows: int):
    sr = int(strip_rows)

    @jax.jit
    def _fn(arr_4d, p_idx, q_idx, r0):
        return jax.lax.dynamic_slice(arr_4d, (p_idx, q_idx, r0, jnp.int32(0)), (1, 1, sr, arr_4d.shape[3]))

    return _fn


@lru_cache(maxsize=32)
def _sharded_zeros_program(mesh_xy: Mesh, shape: tuple[int, ...], dtype):
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    spec = P(None, None, "x", "y") if len(shape) == 4 else P(None, "x", "y")
    loc = shape[:-2] + (shape[-2] // px, shape[-1] // py)
    jdt = jnp.dtype(dtype)
    sm = jax.shard_map(lambda: jnp.zeros(loc, dtype=jdt), mesh=mesh_xy, in_specs=(), out_specs=spec, check_vma=False)
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, spec))


@lru_cache(maxsize=32)
def _insert_4d_strip_program(mesh_xy: Mesh):
    spec = P(None, None, "x", "y")
    sm = jax.shard_map(
        lambda dst, s, p, q, r: jax.lax.dynamic_update_slice(dst, s, (p, q, r, jnp.int32(0))),
        mesh=mesh_xy, in_specs=(spec, spec, P(), P(), P()), out_specs=spec, check_vma=False,
    )
    return jax.jit(sm, donate_argnums=(0,), out_shardings=NamedSharding(mesh_xy, spec))


@lru_cache(maxsize=32)
def _insert_3d_q_program(mesh_xy: Mesh):
    spec = P(None, "x", "y")
    sm = jax.shard_map(
        lambda dst, q_sl, q: jax.lax.dynamic_update_slice(dst, q_sl, (q, jnp.int32(0), jnp.int32(0))),
        mesh=mesh_xy, in_specs=(spec, spec, P()), out_specs=spec, check_vma=False,
    )
    return jax.jit(sm, donate_argnums=(0,), out_shardings=NamedSharding(mesh_xy, spec))


@lru_cache(maxsize=32)
def _insert_3d_row_strip_program(mesh_xy: Mesh):
    spec = P(None, "x", "y")
    sm = jax.shard_map(
        lambda dst, s, r: jax.lax.dynamic_update_slice(dst, s, (jnp.int32(0), r, jnp.int32(0))),
        mesh=mesh_xy, in_specs=(spec, spec, P()), out_specs=spec, check_vma=False,
    )
    return jax.jit(sm, donate_argnums=(0,), out_shardings=NamedSharding(mesh_xy, spec))


@lru_cache(maxsize=8)
def _count_invalid_1q_shard_program(has_valid: bool):
    def _count(om_sh, val_sh):
        om_r = jnp.real(om_sh) if jnp.iscomplexobj(om_sh) else om_sh
        om_f64 = om_r.astype(jnp.float64)
        raw = om_f64 > 1.0e-14
        nt = jnp.sum(raw, dtype=jnp.int64)
        if has_valid:
            val_b = val_sh.astype(jnp.bool_)
            ni = jnp.sum(raw & (~val_b), dtype=jnp.int64)
        else:
            ni = jnp.int64(0)
        return jnp.stack([nt, ni])

    return jax.jit(_count)


@dataclass(frozen=True)
class _DiskFieldDescriptor:
    """Zero-byte metadata shim exposing ``.shape``, ``.dtype``, ``.ndim`` for ``DiskPoleSource``."""

    shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)


class _ScratchBorrowView:
    """Non-closing handle returned by ``open_io`` / ``open_posix_io`` (fd lives until ``release()``)."""

    def __init__(self, store: "DiskPoleStore", mode: str = "r") -> None:
        self._store = store
        self.mode = str(mode)

    @property
    def offsets(self) -> dict[str, int]:
        return self._store.posix_offsets

    def fsync(self) -> None:
        self._store._scratch.flush(agree=False, stage="disk_poles.borrow.fsync")

    def close(self) -> None:
        if not self._store._released:
            self._store._scratch.drain_hints()

    def __enter__(self) -> "_ScratchBorrowView":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False


# ---------------------------------------------------------------------------
# DiskPoleStore — rank-local POSIX scratch pole store (RankLocalScratchFile)
# ---------------------------------------------------------------------------


class DiskPoleStore(RankLocalScratchMixin):
    """Rank-local binary POSIX scratch store holding GN/HL-PPM or MPA poles on disk."""

    _scratch_stage_prefix: str = "disk_poles"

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
        unlink_on_open: bool = True,
    ) -> None:
        del use_posix  # Unified rank-local POSIX via RankLocalScratchFile.
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        if int(n_mu_pad) % px != 0 or int(n_mu_pad) % py != 0:
            raise ValueError(
                f"DiskPoleStore: n_mu_pad={n_mu_pad} must be divisible by mesh ({px}, {py})"
            )
        self.n_p, self.n_q, self.n_mu_pad = int(n_p), int(n_q), int(n_mu_pad)
        self.mesh_xy, self.px, self.py, self.world = mesh_xy, px, py, px * py
        self.ml, self.nl = self.n_mu_pad // px, self.n_mu_pad // py
        self.n_words = n_bitpack_words(self.nl)
        self.omega_dtype = np.dtype(omega_dtype)
        self.b_dtype = np.dtype(np.complex128)
        self.ordered, self.has_valid, self.owned = bool(ordered), bool(has_valid), bool(owned)
        self.write_strip_cap_bytes = max(4096, int(write_strip_cap_bytes))
        self.read_strip_cap_bytes = max(4096, int(read_strip_cap_bytes))
        self.sharding_3d = NamedSharding(mesh_xy, P(None, "x", "y"))
        self.sharding_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        self.sharding_rank_5d = NamedSharding(mesh_xy, P(None, None, ("x", "y"), None, None))
        self._host_avail_bytes = None if host_avail_bytes is None else float(host_avail_bytes)

        idx_map = self.sharding_rank_5d.addressable_devices_indices_map((1, 1, self.world, self.ml, self.nl))
        ordered_devs = _coll._ordered_local_devices(self.sharding_rank_5d, list(idx_map.keys()))
        self._local_devs: tuple = tuple(ordered_devs)
        self._dev_to_idx: dict = {dev: i for i, dev in enumerate(self._local_devs)}
        self._local_dev_ranks = [(dev, int(idx_map[dev][2].start or 0)) for dev in ordered_devs]
        self._is_cpu = any(getattr(d, "platform", "") == "cpu" for d in self._local_devs)

        # Rank-local 4 KiB-aligned binary layout: field -> p -> q -> dev -> (ml, cols).
        self._field_dtypes: dict[str, np.dtype] = {"Omega": self.omega_dtype, "B": self.b_dtype}
        if self.ordered:
            self._field_dtypes["B_odd"] = self.b_dtype
        if self.has_valid:
            self._field_dtypes["valid_mask_bits"] = np.dtype(np.int32)

        self._row_bytes: dict[str, int] = {}
        self._dev_stride: dict[str, int] = {}
        self._q_stride: dict[str, int] = {}
        self._p_stride: dict[str, int] = {}
        self._field_base: dict[str, int] = {}
        cursor = 0
        n_loc = len(self._local_devs)
        for name, dt in self._field_dtypes.items():
            cols = self.n_words if name == "valid_mask_bits" else self.nl
            rb = int(cols) * int(dt.itemsize)
            ds = align_bytes(self.ml * rb)
            qs = ds * n_loc
            ps = 0 if name == "valid_mask_bits" else qs * self.n_q
            self._row_bytes[name], self._dev_stride[name], self._q_stride[name], self._p_stride[name] = rb, ds, qs, ps
            self._field_base[name] = cursor
            cursor += align_bytes((qs * self.n_q) if name == "valid_mask_bits" else (ps * self.n_p))
        self._total_local_bytes = int(cursor)

        # Strict O(1) Host RAM staging ceiling <= 256 MiB regardless of n_mu or host_avail_bytes.
        stage_cap = min(_MAX_STAGE_CAP_BYTES, max(4 * self.write_strip_cap_bytes, 64 * 1024 * 1024))
        if self._host_avail_bytes is not None:
            avail_cap = max(4096, int(0.15 * max(0.0, self._host_avail_bytes)))
            stage_cap = min(stage_cap, avail_cap)
        self._max_stage_bytes = max(4096, int(stage_cap))
        # Collectively min-reduce across MPI ranks so strip_cap and sr in
        # read_subtile_field are bit-identical across all ranks.
        if int(_coll.process_count()) > 1 and not (
            isinstance(mesh_xy, Mesh) and _coll.mesh_is_emulated(mesh_xy)
        ):
            gathered = _coll.all_gather_processes(
                np.asarray(self._max_stage_bytes, dtype=np.int64),
            )
            self._max_stage_bytes = max(4096, int(np.min(np.asarray(gathered, dtype=np.int64))))
        self._write_strip_cap = min(self.write_strip_cap_bytes, self._max_stage_bytes)
        self._read_strip_cap = min(self.read_strip_cap_bytes, self._max_stage_bytes)
        self.read_strip_cap_bytes = self._read_strip_cap

        from file_io._rank_local_scratch import choose_rank_local_scratch_dir

        logical_path = os.path.abspath(str(path))
        base_name = os.path.basename(logical_path)
        stem = base_name.split(".", 1)[0] or "disk_poles"
        safe_stem = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in stem)[:32]
        resolved_dir = choose_rank_local_scratch_dir(
            os.path.dirname(logical_path) or ".",
            self._total_local_bytes,
            mesh=mesh_xy,
        )
        self._scratch = RankLocalScratchFile(
            scratch_dir=resolved_dir,
            tag=safe_stem,
            agree_prefix="disk_poles",
            filename_prefix=f".{safe_stem}",
            total_bytes=self._total_local_bytes,
            max_stage_bytes=self._max_stage_bytes,
            stripe_workers=4,
            unlink_on_open=bool(unlink_on_open and self.owned),
        )
        # Rank/PID-independent key shared identically across all MPI ranks.
        self._scratch.agree_key = f"disk_poles:{base_name}"
        self.path = self._scratch.path
        self._open_for_write = False
        self._released = False
        # Bounded row-slab cache eliminating N_nu x read amplification across inner S_nu loops.
        self._row_slab_cache: dict[str, tuple[tuple, list[np.ndarray], int]] = {}
        self._row_slab_cache_bytes: int = 0
        # Write-pass accumulated count_invalid metadata (avoids redundant cold disk scan).
        self._inv_total_q = np.zeros(self.n_q, dtype=np.int64)
        self._inv_bad_q = np.zeros(self.n_q, dtype=np.int64)
        self._inv_populated_qs: set[int] = set()
        self._in_write_1q: bool = False

    def _clear_row_slab_cache(self) -> None:
        if self._row_slab_cache:
            self._row_slab_cache.clear()
        self._row_slab_cache_bytes = 0

    def _slot_offset(self, name: str, *, p_idx: int = 0, q_idx: int = 0, dev_idx: int = 0, r0: int = 0) -> int:
        base = self._field_base[name] + int(q_idx) * self._q_stride[name] + int(dev_idx) * self._dev_stride[name] + int(r0) * self._row_bytes[name]
        return base if name == "valid_mask_bits" else base + int(p_idx) * self._p_stride[name]

    def _agree_error(
        self,
        err: BaseException | None,
        *,
        stage: str,
        context_error: BaseException | None = None,
    ) -> None:
        if err is not None:
            self._scratch.record_err(err)
        self._scratch.agree_io(
            stage,
            context_error=context_error,
            extra_error=err,
            full_stage=stage,
        )

    def _handle_read_error(
        self,
        err: BaseException | None,
        *,
        stage: str,
        agree: bool,
        context_error: BaseException | None = None,
    ) -> None:
        if err is not None:
            self._scratch.record_err(err)
        if agree:
            self._scratch.agree_io(
                stage,
                context_error=context_error,
                extra_error=err,
                full_stage=stage,
            )

    def agree_reads(self, stage: str = "disk_poles.read") -> None:
        """Collectively agree any latched deferred read error across all ranks."""
        self._scratch.agree_io(stage, full_stage=stage)

    def _is_io_err(self, exc: BaseException) -> bool:
        return isinstance(exc, (OSError, MemoryError)) or exc is self._scratch.worker_err

    @property
    def posix_write_active(self) -> bool:
        return bool(self._open_for_write and not self._released and self._scratch.fd is not None and not self._scratch.closed)

    @property
    def posix_offsets(self) -> dict[str, int]:
        return dict(self._field_base)

    @property
    def _posix_fd(self) -> int | None:
        return self._scratch.fd

    @property
    def _posix_executor(self):
        return None

    @property
    def unlinked(self) -> bool:
        return self._scratch.unlinked

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n_q, self.n_mu_pad, self.n_mu_pad)

    @property
    def shape_4d(self) -> tuple[int, int, int, int]:
        return (self.n_p, self.n_q, self.n_mu_pad, self.n_mu_pad)

    @property
    def expected_bytes(self) -> int:
        elems = int(self.n_p) * int(self.n_q) * int(self.n_mu_pad) * int(self.n_mu_pad)
        bpe = int(self.omega_dtype.itemsize) + int(self.b_dtype.itemsize) * (2 if self.ordered else 1)
        valid_b = int(self.n_q) * int(self.world) * int(self.ml) * int(self.n_words) * 4 if self.has_valid else 0
        return elems * bpe + valid_b

    @property
    def local_bytes(self) -> int:
        return self._total_local_bytes

    def open_write(self) -> "DiskPoleStore":
        if self._released:
            raise RuntimeError("DiskPoleStore: cannot open after release()")
        self._scratch.ensure_open(record_err=True)
        self._scratch.check_errors(agree=True, stage="disk_poles.open_write")
        self._open_for_write = True
        return self

    def open_posix_io(self, mode: str = "r") -> _ScratchBorrowView:
        if self._released or self._scratch.closed:
            raise RuntimeError("DiskPoleStore: store was already released")
        if self._scratch.fd is None:
            self._scratch.ensure_open(record_err=False)
        return _ScratchBorrowView(self, mode=mode)

    def open_io(self, mode: str = "r") -> _ScratchBorrowView:
        return self.open_posix_io(mode=mode)

    def close_io(self) -> None:
        self._clear_row_slab_cache()
        if not self._released and not self._scratch.closed:
            self._scratch.drain_hints()

    def finish_writes(self) -> None:
        if self._released:
            return
        self._open_for_write = False
        self._scratch.flush(agree=True, stage="disk_poles.finish_writes")

    def _release_io_resources(self) -> None:
        self._clear_row_slab_cache()
        self._open_for_write = False
        self._released = True

    def release(
        self,
        *,
        unlink: bool | None = None,
        context_error: BaseException | None = None,
        agree: bool | None = None,
        suppress_error: bool = False,
    ) -> None:
        if unlink is False:
            # P1-1: Honor unlink=False so borrowed stores are never closed/destroyed.
            self.close_io()
            return
        self.close(
            context_error=context_error,
            agree=agree,
            suppress_error=suppress_error,
            stage="release",
        )

    def _submit_field_buf(self, target: str, buf: np.ndarray, *, p_idx: int, q_idx: int, dev_idx: int, r0: int) -> None:
        off = self._slot_offset(target, p_idx=p_idx, q_idx=q_idx, dev_idx=dev_idx, r0=r0)
        self._scratch.submit_write_segments([(off, buf, buf.nbytes)], evict=True, budget_cap=self._max_stage_bytes)

    def write_1q_field(
        self,
        name: str,
        arr_1q: jax.Array,
        *,
        p_idx: int = 0,
        q_idx: int,
        delete: bool = False,
        overlap: bool = True,
    ) -> None:
        """Stream one 1-q ``P(None, 'x', 'y')`` array into ``name`` in ``<= 64 MiB`` strips."""
        if self._released or not self._open_for_write:
            if delete:
                _delete_array(arr_1q)
            raise RuntimeError(f"DiskPoleStore.write_1q_field({name!r}): store not open for write")
        p_i, q_i = int(p_idx), int(q_idx)
        self._clear_row_slab_cache()
        strip_cap = max(4096, min(self._write_strip_cap, int(_coll._double_buf_strip_cap(_coll._pinned_burst_cap()))))
        is_valid = name in ("valid_mask", "valid_mask_bits")
        target = "valid_mask_bits" if is_valid else name
        dt = self._field_dtypes[target]
        row_b = max(1, self.nl if is_valid else self._row_bytes[target])
        track_om_only = (target == "Omega" and p_i == 0 and not self.has_valid)
        if not self._in_write_1q and (
            (target == "Omega" and p_i == 0 and self.has_valid) or is_valid
        ):
            self._inv_populated_qs.discard(q_i)
        nt_om_acc = 0
        try:
            for sh in arr_1q.addressable_shards:
                dev_idx = self._dev_to_idx[sh.device]
                data = sh.data  # (1, ml, nl)
                if int(data.nbytes) <= strip_cap:
                    buf = (
                        pack_bool_mask_bits_np(np.asarray(data, dtype=np.bool_).reshape(self.ml, self.nl))
                        if is_valid
                        else detach_host_array(data, dtype=dt, is_cpu=self._is_cpu).reshape(self.ml, self.nl)
                    )
                    if track_om_only:
                        om_r = buf.real if np.iscomplexobj(buf) else buf
                        nt_om_acc += int(np.count_nonzero(np.asarray(om_r, dtype=np.float64) > 1.0e-14))
                    self._submit_field_buf(target, buf, p_idx=p_i, q_idx=q_i, dev_idx=dev_idx, r0=0)
                else:
                    sr = max(1, min(self.ml, strip_cap // row_b))
                    for s0, keep_from, dst_start in _coll._strip_schedule(self.ml, sr):
                        sub = _coll._dynamic_slice_dim(data, 1, s0, sr)
                        try:
                            raw = (
                                np.asarray(sub, dtype=np.bool_).reshape(sr, self.nl)
                                if is_valid
                                else detach_host_array(sub, dtype=dt, is_cpu=self._is_cpu).reshape(sr, self.nl)
                            )
                        finally:
                            _delete_array(sub)
                        if keep_from > 0:
                            raw = np.ascontiguousarray(raw[keep_from:])
                        if track_om_only:
                            om_r = raw.real if np.iscomplexobj(raw) else raw
                            nt_om_acc += int(np.count_nonzero(np.asarray(om_r, dtype=np.float64) > 1.0e-14))
                        buf = pack_bool_mask_bits_np(raw) if is_valid else raw
                        self._submit_field_buf(target, buf, p_idx=p_i, q_idx=q_i, dev_idx=dev_idx, r0=dst_start)
            if track_om_only:
                self._inv_total_q[q_i] = int(nt_om_acc)
                self._inv_bad_q[q_i] = 0
                self._inv_populated_qs.add(q_i)
        finally:
            if delete:
                _delete_array(arr_1q)
        if not overlap:
            self._scratch.drain_all_writes()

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
        """Stream one ``q`` of ``(o_q, b_q[, g_q][, anti_q])`` asynchronously at ``O(1)`` RAM."""
        p_i, q_i = int(p_idx), int(q_idx)
        counted_pair: tuple[int, int] | None = None
        if p_i == 0 and self.has_valid and g_q is not None and not self._released and self._open_for_write:
            nt_q = 0
            ni_q = 0
            if self._is_cpu:
                from gw.ppm_sigma import _count_invalid_qhost_chunk

                for sh_o, sh_g in zip(o_q.addressable_shards, g_q.addressable_shards):
                    nt_c, ni_c = _count_invalid_qhost_chunk(np.asarray(sh_o.data), np.asarray(sh_g.data))
                    nt_q += nt_c
                    ni_q += ni_c
            else:
                cnt_fn = _count_invalid_1q_shard_program(True)
                for sh_o, sh_g in zip(o_q.addressable_shards, g_q.addressable_shards):
                    pair_vals = np.asarray(cnt_fn(sh_o.data, sh_g.data), dtype=np.int64)
                    nt_q += int(pair_vals[0])
                    ni_q += int(pair_vals[1])
            counted_pair = (nt_q, ni_q)

        prev_in = self._in_write_1q
        self._in_write_1q = True
        try:
            self.write_1q_field("Omega", o_q, p_idx=p_i, q_idx=q_i, delete=delete, overlap=True)
            self.write_1q_field("B", b_q, p_idx=p_i, q_idx=q_i, delete=delete, overlap=True)
            if self.has_valid and g_q is not None:
                self.write_1q_field("valid_mask_bits", g_q, p_idx=0, q_idx=q_i, delete=delete, overlap=True)
            if self.ordered and anti_q is not None:
                self.write_1q_field("B_odd", anti_q, p_idx=p_i, q_idx=q_i, delete=delete, overlap=True)
            if counted_pair is not None:
                self._inv_total_q[q_i] = int(counted_pair[0])
                self._inv_bad_q[q_i] = int(counted_pair[1])
                self._inv_populated_qs.add(q_i)
            elif p_i == 0 and self.has_valid:
                self._inv_populated_qs.discard(q_i)
            if not overlap:
                self._scratch.drain_all_writes()
        finally:
            self._in_write_1q = prev_in
            if delete:
                for arr in (o_q, b_q, g_q, anti_q):
                    _delete_array(arr)

    def write_4d_arrays(
        self, Omega_p: jax.Array, B_p: jax.Array, B_odd_p: jax.Array | None = None, *, delete: bool = False,
    ) -> None:
        """Stream full 4D ``(n_p, n_q, mu_pad, mu_pad)`` GPU arrays in bounded ``<= 64 MiB`` strips."""
        if self._released or not self._open_for_write:
            if delete:
                for arr in (Omega_p, B_p, B_odd_p):
                    _delete_array(arr)
            raise RuntimeError("DiskPoleStore.write_4d_arrays: store not open for write")
        self._clear_row_slab_cache()
        self._inv_populated_qs.clear()
        track_om_only = not self.has_valid
        om_totals = np.zeros(self.n_q, dtype=np.int64) if track_om_only else None
        strip_cap = max(4096, min(self._write_strip_cap, int(_coll._double_buf_strip_cap(_coll._pinned_burst_cap()))))
        pairs: list[tuple[str, jax.Array]] = [("Omega", Omega_p), ("B", B_p)]
        if self.ordered and B_odd_p is not None:
            pairs.append(("B_odd", B_odd_p))
        try:
            for name, arr in pairs:
                dt = self._field_dtypes[name]
                sr = max(1, min(self.ml, strip_cap // max(1, self._row_bytes[name])))
                sched = _coll._strip_schedule(self.ml, sr)
                slice_fn = _slice_4d_strip_fn(sr)
                for sh in arr.addressable_shards:
                    dev_idx, data = self._dev_to_idx[sh.device], sh.data
                    if int(data.nbytes) <= strip_cap:
                        host_4d = detach_host_array(data, dtype=dt, is_cpu=self._is_cpu).reshape(
                            self.n_p, self.n_q, self.ml, self.nl
                        )
                        for p_i in range(self.n_p):
                            for q_i in range(self.n_q):
                                blk = np.ascontiguousarray(host_4d[p_i, q_i])
                                if om_totals is not None and name == "Omega" and p_i == 0:
                                    om_r = blk.real if np.iscomplexobj(blk) else blk
                                    om_totals[q_i] += int(np.count_nonzero(np.asarray(om_r, dtype=np.float64) > 1.0e-14))
                                self._submit_field_buf(
                                    name, blk,
                                    p_idx=p_i, q_idx=q_i, dev_idx=dev_idx, r0=0,
                                )
                    else:
                        for p_i in range(self.n_p):
                            for q_i in range(self.n_q):
                                for s0, keep_from, dst_start in sched:
                                    sub = slice_fn(data, np.int32(p_i), np.int32(q_i), np.int32(s0))
                                    try:
                                        raw = detach_host_array(sub, dtype=dt, is_cpu=self._is_cpu).reshape(sr, self.nl)
                                    finally:
                                        _delete_array(sub)
                                    if keep_from > 0:
                                        raw = np.ascontiguousarray(raw[keep_from:])
                                    if om_totals is not None and name == "Omega" and p_i == 0:
                                        om_r = raw.real if np.iscomplexobj(raw) else raw
                                        om_totals[q_i] += int(np.count_nonzero(np.asarray(om_r, dtype=np.float64) > 1.0e-14))
                                    self._submit_field_buf(name, raw, p_idx=p_i, q_idx=q_i, dev_idx=dev_idx, r0=dst_start)
                if delete:
                    _delete_array(arr)
            if om_totals is not None:
                self._inv_total_q[:] = om_totals
                self._inv_bad_q[:] = 0
                self._inv_populated_qs = set(range(self.n_q))
        finally:
            if delete:
                for arr in (Omega_p, B_p, B_odd_p):
                    _delete_array(arr)

    def _read_dev_box(
        self,
        name: str,
        *,
        p_idx: int,
        q_idx: int,
        dev_idx: int,
        r0: int,
        h: int,
        c0: int,
        w: int,
        dst: np.ndarray,
        row_scratch: np.ndarray | None = None,
        dontneed: bool = True,
    ) -> None:
        """Coalesced rank-local POSIX read of ``[r0:r0+h, c0:c0+w]`` into ``dst`` ``(h, w)``."""
        rb = self._row_bytes[name]
        if c0 == 0 and w == self.nl:
            off = self._slot_offset(name, p_idx=p_idx, q_idx=q_idx, dev_idx=dev_idx, r0=r0)
            self._scratch.read_sync(dst, off, h * rb, dontneed=dontneed, agree=False, raise_err=True)
            return
        # Never evict full row strips when extracting a partial column slice [c0:c0+w).
        sr = h if row_scratch is None else min(h, int(row_scratch.shape[0]))
        scratch = np.empty((sr, self.nl), dtype=self._field_dtypes[name], order="C") if row_scratch is None else row_scratch
        for rel in range(0, h, sr):
            bh = min(sr, h - rel)
            tmp = scratch[:bh]
            off = self._slot_offset(name, p_idx=p_idx, q_idx=q_idx, dev_idx=dev_idx, r0=r0 + rel)
            self._scratch.read_sync(tmp, off, bh * rb, dontneed=False, agree=False, raise_err=True)
            _coll._parallel_copy_2d(dst[rel : rel + bh, :], tmp[:, c0 : c0 + w])

    def read_q_row_strip_posix(
        self,
        posix_io,
        q_idx: int,
        r0: int,
        r1: int,
        *,
        fields: Sequence[str] = ("Omega",),
        p_idx: int = 0,
        devices: Sequence | None = None,
        dontneed: bool = True,
    ) -> dict[str, dict | None]:
        """Read ``[r0:r1, :]`` local NumPy strips from ``RankLocalScratchFile`` (0 GPU bounce)."""
        del posix_io
        if self._released or self._scratch.closed:
            raise RuntimeError("DiskPoleStore: store was already released")
        h, p_i, q_i, r0_i = int(r1) - int(r0), int(p_idx), int(q_idx), int(r0)
        devs = self._local_devs if devices is None else tuple(d for d in self._local_devs if d in devices)
        out: dict[str, dict | None] = {}
        for f in fields:
            if f == "valid_mask":
                if not self.has_valid:
                    out[f] = None
                    continue
                dmap: dict = {}
                nb = h * self._row_bytes["valid_mask_bits"]
                for dev in devs:
                    w_buf = np.empty((h, self.n_words), dtype=np.int32, order="C")
                    off = self._slot_offset("valid_mask_bits", q_idx=q_i, dev_idx=self._dev_to_idx[dev], r0=r0_i)
                    self._scratch.read_sync(w_buf, off, nb, dontneed=dontneed, agree=False, raise_err=True)
                    dmap[dev] = unpack_bool_mask_bits_np(w_buf, col_start=0, n_cols=self.nl)
                out[f] = dmap
            else:
                if f not in self._field_dtypes:
                    raise ValueError(f"DiskPoleStore.read_q_row_strip_posix: unknown field {f!r}")
                dt = self._field_dtypes[f]
                dmap = {}
                for dev in devs:
                    buf = np.empty((h, self.nl), dtype=dt, order="C")
                    self._read_dev_box(
                        f, p_idx=p_i, q_idx=q_i, dev_idx=self._dev_to_idx[dev],
                        r0=r0_i, h=h, c0=0, w=self.nl, dst=buf, dontneed=dontneed,
                    )
                    dmap[dev] = buf
                out[f] = dmap
        return out

    def iter_q_row_strips(
        self, q_idx: int, *, fields: Sequence[str] = ("Omega",), p_idx: int = 0, strip_bytes: int | None = None, io=None,
    ):
        """Yield ``(r0, r1, field_to_dev_map)`` of local NumPy strips ``(h, nl)`` (0 GPU bounce)."""
        del io
        if self._released or self._scratch.closed:
            raise RuntimeError("DiskPoleStore: store was already released")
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
        cap = max(
            4096,
            min(
                self._max_stage_bytes,
                int(self._write_strip_cap if strip_bytes is None else strip_bytes),
            ),
        )
        sr = max(1, min(self.ml, cap // max(1, max(1, len(self._local_devs)) * self.nl * max(1, bpe))))
        p_i, q_i = int(p_idx), int(q_idx)
        for r0 in range(0, self.ml, sr):
            r1 = min(self.ml, r0 + sr)
            if r1 < self.ml:
                h_next = min(self.ml, r1 + sr) - r1
                wn_ranges = [
                    (self._slot_offset(tgt, p_idx=p_i, q_idx=q_i, dev_idx=di, r0=r1), h_next * self._row_bytes[tgt])
                    for f in field_tuple
                    for tgt in ("valid_mask_bits" if f == "valid_mask" else f,)
                    if tgt in self._field_base
                    for di in range(len(self._local_devs))
                ]
                if wn_ranges:
                    self._scratch.advise_willneed(wn_ranges, max_bytes=self._max_stage_bytes)
            yield r0, r1, self.read_q_row_strip_posix(None, q_i, r0, r1, fields=field_tuple, p_idx=p_i, dontneed=True)

    def write_q_row_strip_np(
        self,
        io,
        q_idx: int,
        r0: int,
        r1: int,
        *,
        p_idx: int = 0,
        field_maps: dict[str, dict],
        overlap: bool = False,
        preserve_invalid_counts: bool = False,
    ) -> None:
        """Write local NumPy ``{dev: (h, nl)}`` strips directly to ``RankLocalScratchFile``."""
        del io
        if self._released or self._scratch.closed:
            raise RuntimeError("DiskPoleStore: store was already released")
        h = int(r1) - int(r0)
        if h <= 0:
            return
        p_i, q_i, r0_i = int(p_idx), int(q_idx), int(r0)
        self._clear_row_slab_cache()
        if not preserve_invalid_counts:
            if (p_i == 0 and field_maps.get("Omega")) or field_maps.get("valid_mask_bits"):
                self._inv_populated_qs.discard(q_i)
        segs = [
            (
                self._slot_offset(name, p_idx=p_i, q_idx=q_i, dev_idx=self._dev_to_idx[dev], r0=r0_i),
                np.ascontiguousarray(arr, dtype=self._field_dtypes[name]),
                h * self._row_bytes[name],
            )
            for name, dev_map in field_maps.items()
            if dev_map
            for dev, arr in dev_map.items()
        ]
        if not segs:
            return
        if overlap:
            # P2-1: Submit per-(field, dev) narrow byte intervals instead of one giant
            # [min(Omega), max(B_odd)] span so next-strip reads overlap asynchronously.
            for off, arr_c, nb in segs:
                self._scratch.submit_write_segments(
                    [(off, arr_c, nb)], evict=True, budget_cap=self._max_stage_bytes,
                )
        else:
            for off, arr_c, nb in segs:
                self._scratch.write_sync(arr_c, off, nb, evict=True)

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
        agree: bool = True,
    ) -> jax.Array:
        """Coalesced rank-local POSIX read of ``[p_lo:p_hi, q_indices, rs:rs+S_mu, cs:cs+S_nu]``."""
        del io
        if self._released or self._scratch.closed:
            raise RuntimeError("DiskPoleStore: store was already released")
        p0, p1 = int(p_lo), self.n_p if p_hi is None else int(p_hi)
        np_out = p1 - p0
        qs = list(range(self.n_q)) if q_indices is None else [int(q) for q in q_indices]
        nq_out = len(qs)
        dt = self._field_dtypes[name]
        sm, sn, rs_i, cs_i = int(S_mu), int(S_nu), int(rs), int(cs)
        dst_shape = (np_out, nq_out, self.px * sm, self.py * sn)
        n_loc = max(1, len(self._local_devs))
        strip_cap = max(
            4096,
            min(int(self.read_strip_cap_bytes), int(self._max_stage_bytes), int(_coll._pinned_burst_cap())),
        )
        full_cols = (cs_i == 0 and sn == self.nl)
        use_dontneed = bool(full_cols)
        if not full_cols:
            # Row-slab cache: read [rs:rs+S_mu, 0:nl] once per field and slice across inner S_nu tiles.
            slab_bytes = n_loc * np_out * nq_out * sm * self.nl * int(dt.itemsize)
            slab_cache_cap = strip_cap
            if slab_bytes > 0 and slab_bytes <= slab_cache_cap:
                cache_key = (p0, p1, tuple(qs), rs_i, sm)
                cached = self._row_slab_cache.get(name)
                if cached is not None and cached[0] == cache_key:
                    dev_slabs = cached[1]
                    self._handle_read_error(None, stage=f"disk_poles.read_subtile.{name}", agree=agree)
                    pairs = [
                        (dev, np.ascontiguousarray(dev_slabs[dev_idx][:, :, :, cs_i : cs_i + sn]))
                        for dev_idx, dev in enumerate(self._local_devs)
                    ]
                    if cs_i + sn >= self.nl:
                        popped = self._row_slab_cache.pop(name, None)
                        if popped is not None:
                            self._row_slab_cache_bytes = max(0, self._row_slab_cache_bytes - popped[2])
                    return _coll.put_local_device_shards(dst_shape, self.sharding_4d, pairs)

                # Evict old entry for this field and any stale entries to stay strictly <= _max_stage_bytes.
                old = self._row_slab_cache.pop(name, None)
                if old is not None:
                    self._row_slab_cache_bytes = max(0, self._row_slab_cache_bytes - old[2])
                while self._row_slab_cache and (self._row_slab_cache_bytes + slab_bytes > self._max_stage_bytes):
                    oldest_k = next(iter(self._row_slab_cache))
                    evicted = self._row_slab_cache.pop(oldest_k)
                    self._row_slab_cache_bytes = max(0, self._row_slab_cache_bytes - evicted[2])

                read_err: BaseException | None = None
                dev_slabs: list[np.ndarray] = []
                try:
                    for dev_idx in range(len(self._local_devs)):
                        slab = np.empty((np_out, nq_out, sm, self.nl), dtype=dt, order="C")
                        for p_rel, p_src in enumerate(range(p0, p1)):
                            for q_rel, q_src in enumerate(qs):
                                self._read_dev_box(
                                    name, p_idx=p_src, q_idx=q_src, dev_idx=dev_idx,
                                    r0=rs_i, h=sm, c0=0, w=self.nl, dst=slab[p_rel, q_rel],
                                    row_scratch=None, dontneed=True,
                                )
                        dev_slabs.append(slab)
                except BaseException as exc:  # noqa: BLE001
                    read_err = exc
                non_io = read_err is not None and not self._is_io_err(read_err)
                self._handle_read_error(
                    read_err,
                    stage=f"disk_poles.read_subtile.{name}",
                    agree=agree,
                    context_error=(read_err if non_io else None),
                )
                if non_io and agree:
                    raise read_err
                if read_err is not None:
                    pairs = [
                        (dev, np.zeros((np_out, nq_out, sm, sn), dtype=dt, order="C"))
                        for dev in self._local_devs
                    ]
                    return _coll.put_local_device_shards(dst_shape, self.sharding_4d, pairs)
                pairs = [
                    (dev, np.ascontiguousarray(dev_slabs[dev_idx][:, :, :, cs_i : cs_i + sn]))
                    for dev_idx, dev in enumerate(self._local_devs)
                ]
                if cs_i + sn < self.nl:
                    self._row_slab_cache[name] = (cache_key, dev_slabs, slab_bytes)
                    self._row_slab_cache_bytes += slab_bytes
                return _coll.put_local_device_shards(dst_shape, self.sharding_4d, pairs)

        if full_cols:
            row_scratch = None
            scratch_bytes = 0
        else:
            # P1-1: Bound row_scratch + output buf(s) together <= strip_cap (<= 256 MiB).
            scratch_cap = max(int(self._row_bytes[name]), strip_cap // 2)
            sr_row = max(1, min(sm, scratch_cap // max(1, self._row_bytes[name])))
            alloc_err: BaseException | None = None
            row_scratch = None
            try:
                row_scratch = np.empty((sr_row, self.nl), dtype=dt, order="C")
            except BaseException as exc:  # noqa: BLE001
                alloc_err = exc
            non_io_alloc = alloc_err is not None and not self._is_io_err(alloc_err)
            self._handle_read_error(
                alloc_err,
                stage=f"disk_poles.read_subtile.{name}",
                agree=agree,
                context_error=(alloc_err if non_io_alloc else None),
            )
            if non_io_alloc and agree:
                raise alloc_err
            if row_scratch is None:
                pairs = [
                    (dev, np.zeros((np_out, nq_out, sm, sn), dtype=dt, order="C"))
                    for dev in self._local_devs
                ]
                return _coll.put_local_device_shards(dst_shape, self.sharding_4d, pairs)
            scratch_bytes = int(row_scratch.nbytes)
        buf_cap = max(4096, strip_cap - scratch_bytes)

        if n_loc * np_out * nq_out * sm * sn * int(dt.itemsize) <= buf_cap:
            read_err = None
            pairs: list[tuple[object, np.ndarray]] = []
            try:
                for dev_idx, dev in enumerate(self._local_devs):
                    buf = np.empty((np_out, nq_out, sm, sn), dtype=dt, order="C")
                    for p_rel, p_src in enumerate(range(p0, p1)):
                        for q_rel, q_src in enumerate(qs):
                            self._read_dev_box(
                                name, p_idx=p_src, q_idx=q_src, dev_idx=dev_idx,
                                r0=rs_i, h=sm, c0=cs_i, w=sn, dst=buf[p_rel, q_rel],
                                row_scratch=row_scratch, dontneed=use_dontneed,
                            )
                    pairs.append((dev, buf))
            except BaseException as exc:  # noqa: BLE001
                read_err = exc
            non_io_direct = read_err is not None and not self._is_io_err(read_err)
            self._handle_read_error(
                read_err,
                stage=f"disk_poles.read_subtile.{name}",
                agree=agree,
                context_error=(read_err if non_io_direct else None),
            )
            if non_io_direct and agree:
                raise read_err
            if read_err is not None:
                pairs = [
                    (dev, np.zeros((np_out, nq_out, sm, sn), dtype=dt, order="C"))
                    for dev in self._local_devs
                ]
            return _coll.put_local_device_shards(dst_shape, self.sharding_4d, pairs)

        dst = _sharded_zeros_program(self.mesh_xy, dst_shape, dt)()
        rep0 = NamedSharding(self.mesh_xy, P())
        insert_prog = _insert_4d_strip_program(self.mesh_xy)
        sr_probe = max(1, min(sm, buf_cap // max(1, n_loc * sn * int(dt.itemsize))))
        n_strips_probe = np_out * nq_out * ((sm + sr_probe - 1) // sr_probe)
        use_prefetch = (n_strips_probe > 1)
        if use_prefetch:
            eff_buf_cap = max(4096, buf_cap // 2)
            sr = max(1, min(sm, eff_buf_cap // max(1, n_loc * sn * int(dt.itemsize))))
        else:
            sr = sr_probe
        specs: list[tuple[int, int, int, int, int, int]] = [
            (p_rel, p_src, q_rel, q_src, r_rel, min(sr, sm - r_rel))
            for p_rel, p_src in enumerate(range(p0, p1))
            for q_rel, q_src in enumerate(qs)
            for r_rel in range(0, sm, sr)
        ]
        first_err: BaseException | None = None
        if full_cols or row_scratch is None:
            row_scratches: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
        elif use_prefetch:
            if row_scratch.shape[0] >= 2:
                half_r = row_scratch.shape[0] // 2
                row_scratches = (row_scratch[:half_r], row_scratch[half_r : 2 * half_r])
            else:
                try:
                    row_scratch_b = np.empty((1, self.nl), dtype=dt, order="C")
                    row_scratches = (row_scratch, row_scratch_b)
                except BaseException as exc:  # noqa: BLE001
                    first_err = exc
                    row_scratches = (row_scratch, row_scratch)
        else:
            row_scratches = (row_scratch, row_scratch)

        def _read_strip_host(
            p_src_i: int, q_src_i: int, r_rel_i: int, h_i: int, rscratch: np.ndarray | None,
        ) -> list[tuple[object, np.ndarray]]:
            pairs_loc: list[tuple[object, np.ndarray]] = []
            for dev_idx, dev in enumerate(self._local_devs):
                s_buf = np.empty((1, 1, h_i, sn), dtype=dt, order="C")
                self._read_dev_box(
                    name, p_idx=p_src_i, q_idx=q_src_i, dev_idx=dev_idx,
                    r0=rs_i + r_rel_i, h=h_i, c0=cs_i, w=sn, dst=s_buf[0, 0],
                    row_scratch=rscratch, dontneed=use_dontneed,
                )
                pairs_loc.append((dev, s_buf))
            return pairs_loc

        next_fut = None
        try:
            if use_prefetch and first_err is None:
                try:
                    self._scratch.drain_all_writes()
                except BaseException as exc:  # noqa: BLE001
                    first_err = exc
            try:
                p_dev_cache: dict[int, object] = {}
                q_dev_cache: dict[int, object] = {}
                for idx, (p_rel, p_src, q_rel, q_src, r_rel, h) in enumerate(specs):
                    pairs_strip: list[tuple[object, np.ndarray]] | None = None
                    if next_fut is not None:
                        fut_cur, next_fut = next_fut, None
                        try:
                            pairs_strip = fut_cur.result()
                        except BaseException as exc:  # noqa: BLE001
                            if first_err is None:
                                first_err = exc
                    elif first_err is None:
                        try:
                            pairs_strip = _read_strip_host(p_src, q_src, r_rel, h, row_scratches[idx & 1])
                        except BaseException as exc:  # noqa: BLE001
                            first_err = exc

                    if use_prefetch and first_err is None and (idx + 1) < len(specs):
                        _, np_src, _, nq_src, nr_rel, nh = specs[idx + 1]
                        try:
                            next_fut = self._scratch._read_lane.submit(
                                _read_strip_host, np_src, nq_src, nr_rel, nh, row_scratches[(idx + 1) & 1],
                            )
                        except BaseException as exc:  # noqa: BLE001
                            first_err = exc

                    if first_err is not None or pairs_strip is None:
                        pairs_strip = [
                            (dev, np.zeros((1, 1, h, sn), dtype=dt, order="C"))
                            for dev in self._local_devs
                        ]
                    p_d = p_dev_cache.get(p_rel)
                    if p_d is None:
                        p_d = _coll.device_put_process_local_cached(np.int32(p_rel), rep0)
                        p_dev_cache[p_rel] = p_d
                    q_d = q_dev_cache.get(q_rel)
                    if q_d is None:
                        q_d = _coll.device_put_process_local_cached(np.int32(q_rel), rep0)
                        q_dev_cache[q_rel] = q_d
                    strip_dev = _coll.put_local_device_shards(
                        (1, 1, self.px * h, self.py * sn), self.sharding_4d, pairs_strip,
                    )
                    try:
                        dst = insert_prog(
                            dst, strip_dev, p_d, q_d,
                            _coll.device_put_process_local_cached(np.int32(r_rel), rep0),
                        )
                    finally:
                        _delete_array(strip_dev)
            finally:
                if next_fut is not None:
                    try:
                        next_fut.result()
                    except BaseException as drain_exc:  # noqa: BLE001
                        log.debug("DiskPoleStore prefetch drain suppressed %r", drain_exc)
                    next_fut = None
            non_io_strip = first_err is not None and not self._is_io_err(first_err)
            self._handle_read_error(
                first_err,
                stage=f"disk_poles.read_subtile.{name}",
                agree=agree,
                context_error=(first_err if non_io_strip else None),
            )
            if non_io_strip and agree:
                raise first_err
            return dst
        except BaseException:
            _delete_array(dst)
            raise

    def read_1q_field(
        self, io, name: str, q_idx: int, *, p_idx: int = 0, agree: bool = True,
    ) -> jax.Array:
        """Read one ``(1, n_mu_pad, n_mu_pad)`` ``P(None, 'x', 'y')`` slice."""
        arr_4d = self.read_subtile_field(
            io, name, 0, self.ml, 0, self.nl, p_lo=p_idx, p_hi=p_idx + 1,
            q_indices=(int(q_idx),), agree=agree,
        )
        try:
            return arr_4d[0]
        finally:
            _delete_array(arr_4d)

    def read_strip_3d_for_invalid_static(
        self, io, q_idx: int, r0: int, h: int, c0: int, w: int, *, agree: bool = True,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Read one bounded ``(1, px*h, py*w)`` GPU strip of ``(Omega, B, valid_mask)``."""
        del io
        if self._released or self._scratch.closed:
            raise RuntimeError("DiskPoleStore: store was already released")
        q_i, r0_i, h_i, c0_i, w_i = int(q_idx), int(r0), int(h), int(c0), int(w)
        full_cols = (c0_i == 0 and w_i == self.nl)
        shape_3d = (1, self.px * h_i, self.py * w_i)
        n_loc = max(1, len(self._local_devs))
        strip_cap = max(
            4096,
            min(int(self.read_strip_cap_bytes), int(self._max_stage_bytes), int(_coll._pinned_burst_cap())),
        )
        out_row_b = n_loc * w_i * (int(self.omega_dtype.itemsize) + int(self.b_dtype.itemsize) + 1)
        v_row_b = int(self._row_bytes["valid_mask_bits"]) if self.has_valid else 0
        tmp_row_b = v_row_b + (0 if full_cols else (self._row_bytes["Omega"] + self._row_bytes["B"]))

        def _read_chunk_pairs(r_start: int, bh: int):
            om_pairs_c, b_pairs_c, v_pairs_c = [], [], []
            sr_tmp = bh if tmp_row_b <= 0 else max(1, min(bh, max(tmp_row_b, strip_cap // 2) // tmp_row_b))
            om_tmp = None if full_cols else np.empty((sr_tmp, self.nl), dtype=self.omega_dtype, order="C")
            b_tmp = None if full_cols else np.empty((sr_tmp, self.nl), dtype=self.b_dtype, order="C")
            v_tmp = np.empty((sr_tmp, self.n_words), dtype=np.int32, order="C") if self.has_valid else None
            for dev_idx, dev in enumerate(self._local_devs):
                om_buf = np.empty((1, bh, w_i), dtype=self.omega_dtype, order="C")
                b_buf = np.empty((1, bh, w_i), dtype=self.b_dtype, order="C")
                self._read_dev_box(
                    "Omega", p_idx=0, q_idx=q_i, dev_idx=dev_idx, r0=r_start, h=bh, c0=c0_i, w=w_i,
                    dst=om_buf[0], row_scratch=om_tmp, dontneed=full_cols,
                )
                self._read_dev_box(
                    "B", p_idx=0, q_idx=q_i, dev_idx=dev_idx, r0=r_start, h=bh, c0=c0_i, w=w_i,
                    dst=b_buf[0], row_scratch=b_tmp, dontneed=full_cols,
                )
                om_pairs_c.append((dev, om_buf))
                b_pairs_c.append((dev, b_buf))
                if self.has_valid:
                    v_buf = np.empty((1, bh, w_i), dtype=np.bool_, order="C")
                    for vr in range(0, bh, sr_tmp):
                        vh = min(sr_tmp, bh - vr)
                        v_off = self._slot_offset("valid_mask_bits", q_idx=q_i, dev_idx=dev_idx, r0=r_start + vr)
                        self._scratch.read_sync(
                            v_tmp[:vh], v_off, vh * self._row_bytes["valid_mask_bits"],
                            dontneed=full_cols, agree=False, raise_err=True,
                        )
                        v_buf[0, vr : vr + vh, :] = unpack_bool_mask_bits_np(
                            v_tmp[:vh], col_start=c0_i, n_cols=w_i,
                        )
                else:
                    v_buf = np.ones((1, bh, w_i), dtype=np.bool_)
                v_pairs_c.append((dev, v_buf))
            return om_pairs_c, b_pairs_c, v_pairs_c

        if h_i * out_row_b + min(h_i, max(1, strip_cap // max(1, 2 * max(1, tmp_row_b)))) * tmp_row_b <= strip_cap:
            om_pairs, b_pairs, v_pairs = [], [], []
            read_err: BaseException | None = None
            try:
                om_pairs, b_pairs, v_pairs = _read_chunk_pairs(r0_i, h_i)
            except Exception as exc:  # noqa: BLE001
                if self._is_io_err(exc):
                    read_err = exc
                else:
                    raise
            self._handle_read_error(
                read_err, stage="disk_poles.read_strip_invalid_static", agree=agree,
            )
            if read_err is not None:
                om_pairs = [(dev, np.zeros((1, h_i, w_i), dtype=self.omega_dtype, order="C")) for dev in self._local_devs]
                b_pairs = [(dev, np.zeros((1, h_i, w_i), dtype=self.b_dtype, order="C")) for dev in self._local_devs]
                v_pairs = [(dev, np.zeros((1, h_i, w_i), dtype=np.bool_, order="C")) for dev in self._local_devs]
            om_s = b_s = val_s = None
            try:
                om_s = _coll.put_local_device_shards(shape_3d, self.sharding_3d, om_pairs)
                b_s = _coll.put_local_device_shards(shape_3d, self.sharding_3d, b_pairs)
                val_s = _coll.put_local_device_shards(shape_3d, self.sharding_3d, v_pairs)
                return om_s, b_s, val_s
            except BaseException:
                for arr in (val_s, b_s, om_s):
                    _delete_array(arr)
                raise

        # P1-1: Chunk along rows strictly under _max_stage_bytes when strip exceeds strip_cap.
        sr = max(1, min(h_i, strip_cap // max(1, out_row_b + tmp_row_b)))
        om_s = b_s = val_s = None
        rep0 = NamedSharding(self.mesh_xy, P())
        insert_prog = _insert_3d_row_strip_program(self.mesh_xy)
        first_err: BaseException | None = None
        try:
            om_s = _sharded_zeros_program(self.mesh_xy, shape_3d, self.omega_dtype)()
            b_s = _sharded_zeros_program(self.mesh_xy, shape_3d, self.b_dtype)()
            val_s = _sharded_zeros_program(self.mesh_xy, shape_3d, np.bool_)()
            for r_rel in range(0, h_i, sr):
                bh = min(sr, h_i - r_rel)
                om_p = b_p = v_p = None
                if first_err is None:
                    try:
                        om_p, b_p, v_p = _read_chunk_pairs(r0_i + r_rel, bh)
                    except BaseException as exc:  # noqa: BLE001
                        first_err = exc
                if first_err is not None or om_p is None:
                    om_p = [(dev, np.zeros((1, bh, w_i), dtype=self.omega_dtype, order="C")) for dev in self._local_devs]
                    b_p = [(dev, np.zeros((1, bh, w_i), dtype=self.b_dtype, order="C")) for dev in self._local_devs]
                    v_p = [(dev, np.zeros((1, bh, w_i), dtype=np.bool_, order="C")) for dev in self._local_devs]
                sh_c = (1, self.px * bh, self.py * w_i)
                r_d = _coll.device_put_process_local_cached(np.int32(r_rel), rep0)
                om_c = b_c = v_c = None
                try:
                    om_c = _coll.put_local_device_shards(sh_c, self.sharding_3d, om_p)
                    om_s = insert_prog(om_s, om_c, r_d)
                    _delete_array(om_c)
                    om_c = None
                    b_c = _coll.put_local_device_shards(sh_c, self.sharding_3d, b_p)
                    b_s = insert_prog(b_s, b_c, r_d)
                    _delete_array(b_c)
                    b_c = None
                    v_c = _coll.put_local_device_shards(sh_c, self.sharding_3d, v_p)
                    val_s = insert_prog(val_s, v_c, r_d)
                    _delete_array(v_c)
                    v_c = None
                finally:
                    for arr in (v_c, b_c, om_c):
                        _delete_array(arr)
            non_io = first_err is not None and not self._is_io_err(first_err)
            self._handle_read_error(
                first_err,
                stage="disk_poles.read_strip_invalid_static",
                agree=agree,
                context_error=(first_err if non_io else None),
            )
            if non_io:
                raise first_err
            return om_s, b_s, val_s
        except BaseException:
            for arr in (val_s, b_s, om_s):
                _delete_array(arr)
            raise

    def count_invalid(self, *, force_scan: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(n_total_q, n_invalid_q)`` globally across all ranks (0 B retained RAM).

        Uses write-pass accumulated metadata when all ``n_q`` slots were populated
        without invalidation (eliminating a redundant cold disk scan), falling back
        to a bounded streaming POSIX scan otherwise or when ``force_scan=True``.
        """
        if (not force_scan) and len(self._inv_populated_qs) == self.n_q:
            self._agree_error(None, stage="disk_poles.count_invalid")
            counts_sum = np.sum(
                _coll.all_gather_processes(np.stack([self._inv_total_q, self._inv_bad_q], axis=0)),
                axis=0,
                dtype=np.int64,
            )
            return counts_sum[0], counts_sum[1]

        from gw.ppm_sigma import _count_invalid_qhost_chunk

        n_total_q = np.zeros(self.n_q, dtype=np.int64)
        n_invalid_q = np.zeros(self.n_q, dtype=np.int64)
        fields = ("Omega", "valid_mask") if self.has_valid else ("Omega",)
        read_err: BaseException | None = None
        try:
            for q in range(self.n_q):
                for _r0, _r1, strip in self.iter_q_row_strips(q, fields=fields, p_idx=0):
                    val_map = strip.get("valid_mask")
                    for dev, om_buf in strip["Omega"].items():
                        nt_c, ni_c = _count_invalid_qhost_chunk(om_buf, None if val_map is None else val_map[dev])
                        n_total_q[q] += nt_c
                        n_invalid_q[q] += ni_c
        except Exception as exc:  # noqa: BLE001
            if self._is_io_err(exc):
                read_err = exc
            else:
                raise
        self._agree_error(read_err, stage="disk_poles.count_invalid")
        counts_sum = np.sum(_coll.all_gather_processes(np.stack([n_total_q, n_invalid_q], axis=0)), axis=0, dtype=np.int64)
        return counts_sum[0], counts_sum[1]


# ---------------------------------------------------------------------------
# DiskPoleSource — Sigma_c drop-in twin of MemoryPoleSource(host_staged=True)
# ---------------------------------------------------------------------------


def _pole_range(ledger, pole_slice, where):
    """Normalise ``pole_slice`` against the ledger's pole count."""
    if pole_slice is None:
        lo, hi = 0, ledger["n_p"]
    elif isinstance(pole_slice, (int, np.integer)):
        lo, hi = int(pole_slice), int(pole_slice) + 1
    else:
        lo, hi, step = pole_slice.indices(ledger["n_p"])
        if step != 1:
            raise ValueError(f"{where} requires a contiguous pole slice")
    if not (0 <= lo < hi <= ledger["n_p"]):
        raise IndexError(
            f"{where}: pole range [{lo},{hi}) is outside "
            f"[0,{ledger['n_p']})")
    return int(lo), int(hi)


class DiskPoleSource:
    """Disk-backed pole source for ``Sigma_c`` matching :class:`MemoryPoleSource`'s interface."""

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
        self.n_poles, self.n_q, self.q_wedge = int(store.n_p), int(store.n_q), q_wedge
        self._ml, self._nl = int(store.ml), int(store.nl)
        self._released, self._ctx_depth = False, 0

        f_shape = (store.n_q, store.n_mu_pad, store.n_mu_pad) if store.n_p == 1 else store.shape_4d
        self.Omega = _DiskFieldDescriptor(shape=f_shape, dtype=store.omega_dtype)
        self.B = _DiskFieldDescriptor(shape=f_shape, dtype=store.b_dtype)
        self.B_odd = _DiskFieldDescriptor(shape=f_shape, dtype=store.b_dtype) if store.ordered else None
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
        """Fused 1-pass live-pole + logical-centroid mask + finite/half-plane validation."""
        from gw.mpa.sigma import _cpu_pool_workers, _validate_pole_chunk
        from gw.mpa.sigma_pole_source import _resolve_logical_mu_mask

        n_mu = int(axis.logical if n_mu_logical is None else n_mu_logical)
        n_mu_pad = int(store.n_mu_pad)
        mask_1d, _ = _resolve_logical_mu_mask(
            (n_mu_pad, n_mu_pad), n_mu, mesh_xy,
            already_packed=already_packed, active_mask=active_mask, axis=axis,
            label="DiskPoleSource",
        )

        idx_map = store.sharding_3d.addressable_devices_indices_map(store.shape)
        dev_masks = {
            dev: (rm := mask_1d[sl[1]], cm := mask_1d[sl[2]], bool(np.all(rm)), bool(np.all(cm)))
            for dev, sl in idx_map.items()
        }

        if consume:
            dst_store, owns_dst = store, bool(store.owned)
            store.owned = False
        else:
            dst_path = make_disk_pole_scratch_path(
                os.path.dirname(store.path) or ".", tag="masked", expected_bytes=store.expected_bytes,
            )
            dst_store = DiskPoleStore(
                dst_path,
                n_p=store.n_p, n_q=store.n_q, n_mu_pad=store.n_mu_pad, mesh_xy=mesh_xy,
                omega_dtype=store.omega_dtype, ordered=store.ordered, has_valid=False, owned=True,
                write_strip_cap_bytes=store.write_strip_cap_bytes,
                read_strip_cap_bytes=store.read_strip_cap_bytes,
                host_avail_bytes=store._host_avail_bytes,
            )
            owns_dst = True

        fields = ["Omega", "B"]
        if store.ordered:
            fields.append("B_odd")
        if store.has_valid and not keep_invalid:
            fields.append("valid_mask")

        def _cleanup_on_err() -> None:
            if not consume:
                store.close_io()
                dst_store.release(unlink=True, suppress_error=True)
            elif owns_dst:
                dst_store.release(unlink=True, suppress_error=True)
            else:
                store.close_io()

        local_counts = np.zeros((store.n_q, 2), dtype=np.int64)
        io_err: BaseException | None = None
        try:
            if not consume:
                dst_store.open_write()
            for p_i in range(store.n_p):
                for q in range(store.n_q):
                    for r0, r1, strip in store.iter_q_row_strips(q, fields=fields, p_idx=p_i):
                        om_map, b_map = strip["Omega"], strip["B"]
                        d_map, val_map = strip.get("B_odd"), strip.get("valid_mask")
                        out_om, out_b = {}, {}
                        out_d = {} if store.ordered else None
                        for dev, om_arr in om_map.items():
                            b_arr = b_map[dev]
                            d_arr = None if d_map is None else d_map[dev]
                            val_arr = None if val_map is None else val_map[dev]
                            dev_dirty = not consume

                            if apply_live_mask:
                                om_real = om_arr.real if np.iscomplexobj(om_arr) else om_arr
                                live = ((om_real > 1.0e-14) & val_arr) if (val_arr is not None and not keep_invalid) else (om_real > 1.0e-14)
                                if not bool(live.all()):
                                    nl_m = ~live
                                    om_arr[nl_m] = 0.0
                                    b_arr[nl_m] = 0.0 + 0.0j
                                    if d_arr is not None:
                                        d_arr[nl_m] = 0.0 + 0.0j
                                    dev_dirty = True

                            rm_full, cm_full, all_r, all_c = dev_masks[dev]
                            rm = rm_full[r0:r1]
                            if not all_r and not bool(np.all(rm)):
                                om_arr[~rm, :] = 0.0
                                b_arr[~rm, :] = 0.0 + 0.0j
                                if d_arr is not None:
                                    d_arr[~rm, :] = 0.0 + 0.0j
                                dev_dirty = True
                            if not all_c:
                                om_arr[:, ~cm_full] = 0.0
                                b_arr[:, ~cm_full] = 0.0 + 0.0j
                                if d_arr is not None:
                                    d_arr[:, ~cm_full] = 0.0 + 0.0j
                                dev_dirty = True

                            if dev_dirty:
                                out_om[dev], out_b[dev] = om_arr, b_arr
                                if out_d is not None and d_arr is not None:
                                    out_d[dev] = d_arr

                        val_tasks, total_bytes = _build_pole_chunk_tasks(om_map, b_map, d_map)
                        for nf_c, bc_c in _run_host_pool_tasks(
                            lambda t: _validate_pole_chunk(t[0], t[1], t[2]),
                            val_tasks,
                            _cpu_pool_workers(len(val_tasks), total_bytes),
                        ):
                            local_counts[q, 0] += nf_c
                            local_counts[q, 1] += bc_c

                        if out_om:
                            w_maps = {"Omega": out_om, "B": out_b}
                            if out_d is not None:
                                w_maps["B_odd"] = out_d
                            dst_store.write_q_row_strip_np(
                                None, q, r0, r1, p_idx=p_i, field_maps=w_maps, overlap=(not consume),
                            )
            if consume and (apply_live_mask or not bool(np.all(mask_1d))):
                # Rank-uniform invalidation: never leave clean ranks with stale _inv_populated_qs
                # while dirty ranks cleared it in write_q_row_strip_np (deadlock in count_invalid).
                dst_store._inv_populated_qs.clear()
            dst_store._open_for_write = False
            dst_store._scratch.flush(agree=False, stage="disk_poles.from_ppm_disk_store")
            if not consume:
                store.close_io()
        except BaseException as exc:  # noqa: BLE001
            io_err = exc

        non_std_exc = io_err is not None and not isinstance(io_err, Exception)
        if io_err is None:
            io_err = store._scratch.worker_err or dst_store._scratch.worker_err
        try:
            dst_store._scratch.agree_io(
                "from_ppm_disk_store",
                context_error=(io_err if non_std_exc else None),
                extra_error=io_err,
                full_stage="disk_poles.from_ppm_disk_store",
            )
            if non_std_exc:
                _cleanup_on_err()
                raise io_err
        except BaseException:
            if io_err is not None and store is not dst_store:
                with store._scratch._io_lock:
                    if store._scratch._io_err is io_err:
                        store._scratch._io_err = None
            _cleanup_on_err()
            raise

        local_totals = np.asarray([int(local_counts[:, 0].sum()), int(local_counts[:, 1].sum())], dtype=np.int64)
        global_totals = np.sum(_coll.all_gather_processes(local_totals), axis=0, dtype=np.int64)
        if int(global_totals[0]) or int(global_totals[1]):
            global_counts = np.sum(_coll.all_gather_processes(local_counts), axis=0, dtype=np.int64)
            if owns_dst:
                dst_store.release(unlink=True)
            else:
                dst_store.close_io()
            for q in range(store.n_q):
                where = f"DiskPoleSource[q={q}]"
                if int(global_counts[q, 0]):
                    raise ValueError(f"{where} refuses {int(global_counts[q, 0])} non-finite pole/residue elements")
                if int(global_counts[q, 1]):
                    raise ValueError(f"{where} refuses {int(global_counts[q, 1])} live poles with Re Omega <= 0 or Im Omega > 0")

        dst_store.owned = owns_dst
        return cls(
            dst_store, n_mu_logical=n_mu, provenance=provenance, q_wedge=q_wedge,
            axis=axis, already_packed=already_packed, owns_store=owns_dst,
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
        """Build a :class:`DiskPoleSource` from 4D ``(n_p, n_q, mu_pad, mu_pad)`` sharded arrays."""
        shape = tuple(int(s) for s in Omega_p.shape)
        if len(shape) != 4 or tuple(int(s) for s in B_p.shape) != shape or (
            B_odd_p is not None and tuple(int(s) for s in B_odd_p.shape) != shape
        ):
            raise ValueError(
                f"DiskPoleSource.from_arrays: Omega/B/B_odd must share one (n_p, n_q, mu, nu) "
                f"shape; got {shape}, {tuple(B_p.shape)}, {None if B_odd_p is None else tuple(B_odd_p.shape)}"
            )
        n_p, n_q, mu_pad, nu_pad = shape
        if mu_pad != nu_pad:
            raise ValueError(f"DiskPoleSource.from_arrays: square (mu, mu) required; got {(mu_pad, nu_pad)}")
        store = DiskPoleStore(
            scratch_path, n_p=n_p, n_q=n_q, n_mu_pad=mu_pad, mesh_xy=mesh_xy,
            omega_dtype=Omega_p.dtype, ordered=(B_odd_p is not None), has_valid=False, owned=True,
            write_strip_cap_bytes=write_strip_cap_bytes, read_strip_cap_bytes=read_strip_cap_bytes,
        )
        try:
            store.open_write()
            store.write_4d_arrays(Omega_p, B_p, B_odd_p, delete=bool(consume))
            store.finish_writes()
            return cls.from_ppm_disk_store(
                store, keep_invalid=True, consume=True, n_mu_logical=n_mu_logical,
                mesh_xy=mesh_xy, provenance=provenance, q_wedge=q_wedge, axis=axis,
                already_packed=already_packed, active_mask=active_mask, apply_live_mask=False,
            )
        except BaseException as exc:
            store.release(unlink=True, context_error=exc)
            raise

    def __enter__(self) -> "DiskPoleSource":
        if self._released:
            raise RuntimeError("DiskPoleSource: already released")
        self._ctx_depth += 1
        return self

    def __exit__(self, *_exc) -> bool:
        if self._ctx_depth > 0:
            self._ctx_depth -= 1
            if self._ctx_depth == 0:
                self._store.close_io()
        return False

    def summarize_host_staged(
        self, branches, *, regularization_width_ry, edge_factor, extra_edges=None,
    ):
        """Exact streaming pole census over ``DiskPoleSource`` (0 B retained pole RAM)."""
        from gw.mpa.sigma_pole_source import _run_pole_census_reduction

        if self._released:
            raise RuntimeError("DiskPoleSource: poles were already released")
        fields = ("Omega", "B", "B_odd") if self._store.ordered else ("Omega", "B")
        strip_cap = min(self._store.read_strip_cap_bytes, 128 * 1024 * 1024)

        out_summaries = []
        for p_i in range(self.n_poles):
            def _iter_strips(_p: int = p_i):
                for q in range(self.n_q):
                    for _r0, _r1, strip in self._store.iter_q_row_strips(
                        q, fields=fields, p_idx=_p, strip_bytes=strip_cap,
                    ):
                        yield _build_pole_chunk_tasks(
                            strip["Omega"], strip["B"], strip.get("B_odd"),
                        )

            merged = _run_pole_census_reduction(
                _iter_strips(),
                branches,
                regularization_width_ry=regularization_width_ry,
                edge_factor=edge_factor,
                extra_edges=extra_edges,
                has_odd=self._store.ordered,
                pole_idx=p_i,
                io_err_guard=(
                    self._store._is_io_err,
                    lambda err, _p=p_i: self._store._agree_error(err, stage=f"disk_poles.summarize.p{_p}"),
                ),
            )
            out_summaries.append((p_i, merged))
        return tuple(out_summaries)

    def agree_reads(self, stage: str = "disk_poles.read") -> None:
        """Collectively agree any latched deferred read error across all ranks."""
        self._store.agree_reads(stage=stage)

    def read_subtile_2d(
        self, rs: int, S_mu: int, cs: int, S_nu: int, *, include_odd: bool = True,
        consume: bool = False, pole_slice=None, agree: bool = True,
    ):
        """Stream one 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from rank-local POSIX to devices."""
        del consume
        if self._released:
            raise RuntimeError("DiskPoleSource: poles were already released")
        lo, hi = _pole_range(self.ledger, pole_slice, "DiskPoleSource.read_subtile_2d")
        om_s = b_s = d_s = None
        try:
            om_s = self._store.read_subtile_field(
                None, "Omega", rs, S_mu, cs, S_nu, p_lo=lo, p_hi=hi, agree=False,
            )
            b_s = self._store.read_subtile_field(
                None, "B", rs, S_mu, cs, S_nu, p_lo=lo, p_hi=hi, agree=False,
            )
            d_s = (
                self._store.read_subtile_field(
                    None, "B_odd", rs, S_mu, cs, S_nu, p_lo=lo, p_hi=hi, agree=False,
                )
                if (include_odd and self._store.ordered) else None
            )
            if agree:
                self._store.agree_reads(stage="disk_poles.read_subtile")
            return om_s, b_s, d_s
        except BaseException:
            for arr in (d_s, b_s, om_s):
                _delete_array(arr)
            raise

    def read_row_slab(
        self, slab_start: int, slab_rows: int, *, include_odd: bool = True,
        consume: bool = False, pole_slice=None, agree: bool = True,
    ):
        return self.read_subtile_2d(
            int(slab_start), int(slab_rows), 0, self._nl,
            include_odd=include_odd, consume=consume, pole_slice=pole_slice, agree=agree,
        )

    def read_1q(self, q_idx: int, *, field: str, p_idx: int = 0, agree: bool = True) -> jax.Array:
        if self._released:
            raise RuntimeError("DiskPoleSource: poles were already released")
        return self._store.read_1q_field(None, field, int(q_idx), p_idx=int(p_idx), agree=agree)

    def read(
        self, pole_slice=None, *, unfold: bool = False, return_sharded: bool = False,
        to_unit=None, include_odd: bool = False, consume: bool = False,
    ):
        if not return_sharded or to_unit not in (None, "Ry"):
            raise ValueError(
                f"DiskPoleSource serves sharded Ry batches only; got return_sharded={return_sharded}, to_unit={to_unit!r}"
            )
        if unfold and self.q_wedge is not None:
            raise ValueError(
                "DiskPoleSource: the fields are on the q wedge; the Sigma executor reads them there (unfold=False) and unfolds on load"
            )
        lo, hi = _pole_range(self.ledger, pole_slice, "DiskPoleSource.read")
        om, b, d = self.read_subtile_2d(
            0, self._ml, 0, self._nl, include_odd=bool(include_odd), consume=False, pole_slice=pole_slice,
        )
        if consume and (pole_slice is None or int(hi) >= int(self.n_poles)):
            self.release()
        return om, b, d

    def pack_to_disk(self, mu_basis, *, consume: bool = False) -> "DiskPoleSource":
        """Stream-pack ALL poles sequentially ONE field at a time (``O(1)`` GPU HBM & Host RAM)."""
        if mu_basis is None or getattr(mu_basis, "is_identity", False) or self.already_packed:
            return self
        if self._released:
            raise RuntimeError("DiskPoleSource: poles were already released")
        n_p, n_q = int(self.n_poles), int(self.n_q)
        n_pk, mu_can = int(mu_basis.n_packed), int(mu_basis.n_canonical)
        if int(self._store.n_mu_pad) != mu_can:
            raise ValueError(f"DiskPoleSource.pack_to_disk: store mu extent {int(self._store.n_mu_pad)} != canonical basis extent {mu_can}")
        elem_b = int(self._store.omega_dtype.itemsize) + (2 if self._store.ordered else 1) * int(self._store.b_dtype.itemsize)
        packed_path = make_disk_pole_scratch_path(
            os.path.dirname(os.path.abspath(self._store.path)) or ".",
            tag="packed", expected_bytes=n_p * n_q * n_pk * n_pk * elem_b,
        )
        dst_store = DiskPoleStore(
            packed_path, n_p=n_p, n_q=n_q, n_mu_pad=n_pk, mesh_xy=self.mesh_xy,
            omega_dtype=self._store.omega_dtype, ordered=self._store.ordered, has_valid=False, owned=True,
            write_strip_cap_bytes=self._store.write_strip_cap_bytes,
            read_strip_cap_bytes=self._store.read_strip_cap_bytes,
            host_avail_bytes=self._store._host_avail_bytes,
        )
        fields_to_pack = ("Omega", "B", "B_odd") if self._store.ordered else ("Omega", "B")
        try:
            dst_store.open_write()
            for p_idx in range(n_p):
                for q in range(n_q):
                    for fname in fields_to_pack:
                        sl = pk = None
                        try:
                            sl = self._store.read_1q_field(None, fname, q, p_idx=p_idx, agree=False)
                            pk = mu_basis.pack_operator(sl, consume=True)
                            if pk is not sl:
                                _delete_array(sl)
                            sl = None
                            dst_store.write_1q_field(fname, pk, p_idx=p_idx, q_idx=q, delete=True, overlap=True)
                            pk = None
                        finally:
                            if pk is not None and pk is not sl:
                                _delete_array(pk)
                            if sl is not None:
                                _delete_array(sl)
            self._store.agree_reads(stage="disk_poles.pack_read")
            dst_store.finish_writes()
        except BaseException as exc:
            dst_store.release(unlink=True, context_error=exc)
            raise
        if consume:
            self.release()
        return DiskPoleSource(
            dst_store,
            n_mu_logical=int(self.ledger["n_mu"]),
            provenance=dict(self.ledger.get("provenance", {})),
            q_wedge=self.q_wedge,
            axis=(True if (self.q_wedge is None and self.ledger.get("q_storage") == "ibz") else None),
            already_packed=True,
            owns_store=True,
        )

    def release(
        self,
        *,
        context_error: BaseException | None = None,
        agree: bool | None = None,
        suppress_error: bool = False,
    ) -> None:
        if not self._released:
            self._released = True
            self._ctx_depth = 0
        if self._owns_store:
            # Never gate collective release agreement on self._released;
            # CollectiveIOGuard.close drains/unlinks once and agrees symmetrically.
            self._store.release(
                unlink=True,
                context_error=context_error,
                agree=agree,
                suppress_error=suppress_error,
            )
        else:
            self._store.close_io()


# ---------------------------------------------------------------------------
# Streaming exact radix tail selection & finalize on DiskPoleStore
# ---------------------------------------------------------------------------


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
    """Bit-exact order-statistic tail boundaries over ``DiskPoleStore`` with error agreement."""
    del workers, chunk_bytes
    nq = int(store.n_q)
    i64_max = int(np.iinfo(np.int64).max)
    fields = ("Omega", "valid_mask") if store.has_valid else ("Omega",)

    def _scan_min_max_keys() -> tuple[int, int]:
        mn_l, mx_l, read_err = i64_max, 0, None
        try:
            for q in range(nq):
                for _r0, _r1, strip in store.iter_q_row_strips(q, fields=fields, p_idx=0):
                    val_map = strip.get("valid_mask")
                    for dev, om_buf in strip["Omega"].items():
                        _, k_view, elig = _elig_keys(om_buf, None if val_map is None else val_map[dev])
                        if np.any(elig):
                            mn_l = min(mn_l, int(k_view.min(initial=i64_max, where=elig)))
                            mx_l = max(mx_l, int(k_view.max(initial=0, where=elig)))
        except Exception as exc:  # noqa: BLE001
            if store._is_io_err(exc):
                read_err = exc
            else:
                raise
        store._agree_error(read_err, stage="disk_poles.radix.minmax")
        g_mm = _coll.all_gather_processes(np.asarray([mn_l, mx_l], dtype=np.int64))
        return int(np.min(g_mm[:, 0])), int(np.max(g_mm[:, 1]))

    def _allreduce_sum_h16(arr: np.ndarray) -> np.ndarray:
        """Allreduce-SUM the 512 KiB 16-bit histogram without O(P) all-gather."""
        h_loc = np.ascontiguousarray(np.asarray(arr, dtype=np.int64).reshape(65536))
        world = int(_coll.process_count())
        if world <= 1:
            return h_loc
        if (getattr(store, "mesh_xy", None) is not None
                and int(jax.local_device_count()) == 1
                and int(store.mesh_xy.devices.size) == world):
            return np.asarray(_coll.psum_replicate(h_loc, store.mesh_xy), dtype=np.int64)
        return np.sum(_coll.all_gather_processes(h_loc), axis=0, dtype=np.int64)

    if hist16_loc is not None:
        h16_local = np.ascontiguousarray(np.asarray(hist16_loc, dtype=np.int64).reshape(65536))
        hist16_glob = _allreduce_sum_h16(h16_local)
        n_valid_global = int(np.sum(hist16_glob, dtype=np.int64))
        budget = n_valid_global // int(tail_divisor)
        if n_valid_global <= 0 or budget <= 0:
            min_key, max_key = (
                (0, 0) if n_valid_global <= 0 else (
                    _scan_min_max_keys() if (min_key_global is None or max_key_global is None)
                    else (int(min_key_global), int(max_key_global))
                )
            )
            return dict(n_valid_global=n_valid_global, budget=budget, lower_key=0, upper_key=0,
                        use_le=False, use_ge=False, min_key=min_key, max_key=max_key)
        min_key = int(min_key_global) if min_key_global is not None else 0
        max_key = int(max_key_global) if max_key_global is not None else 0
    else:
        is_le_host = sys.byteorder == "little"
        n_valid_loc, min_key_loc, max_key_loc = 0, i64_max, 0
        h16_loc = np.zeros(65536, dtype=np.int64)
        read_err = None
        try:
            for q in range(nq):
                w_q = int(star_np[q])
                for _r0, _r1, strip in store.iter_q_row_strips(q, fields=fields, p_idx=0):
                    val_map = strip.get("valid_mask")
                    for dev, om_buf in strip["Omega"].items():
                        om_c, k_view, elig = _elig_keys(om_buf, None if val_map is None else val_map[dev])
                        cnt_raw = int(np.count_nonzero(elig))
                        if cnt_raw == 0:
                            continue
                        n_valid_loc += cnt_raw * w_q
                        min_key_loc = min(min_key_loc, int(k_view.min(initial=i64_max, where=elig)))
                        max_key_loc = max(max_key_loc, int(k_view.max(initial=0, where=elig)))
                        top16_el = (
                            om_c.view(np.uint16)[:, 3::4][elig]
                            if (is_le_host and om_c.dtype.byteorder in ("=", "<", "|"))
                            else (k_view[elig] >> 48)
                        )
                        h16_loc += np.bincount(top16_el, minlength=65536).astype(np.int64, copy=False) * w_q
        except Exception as exc:  # noqa: BLE001
            if store._is_io_err(exc):
                read_err = exc
            else:
                raise
        store._agree_error(read_err, stage="disk_poles.radix.pass1")

        g_meta = _coll.all_gather_processes(np.asarray([n_valid_loc, min_key_loc, max_key_loc], dtype=np.int64))
        n_valid_global = int(np.sum(g_meta[:, 0]))
        min_key = int(np.min(g_meta[:, 1])) if n_valid_global > 0 else 0
        max_key = int(np.max(g_meta[:, 2])) if n_valid_global > 0 else 0
        budget = n_valid_global // int(tail_divisor)
        if n_valid_global <= 0 or budget <= 0:
            return dict(n_valid_global=n_valid_global, budget=budget, lower_key=0, upper_key=0,
                        use_le=False, use_ge=False, min_key=min_key, max_key=max_key)
        h16_local = h16_loc
        hist16_glob = _allreduce_sum_h16(h16_local)

    csum16 = np.cumsum(hist16_glob)
    b0 = int(np.searchsorted(csum16, budget, side="left"))
    lt0 = int(csum16[b0 - 1]) if b0 > 0 else 0
    target1 = n_valid_global - budget + 1
    b1 = int(np.searchsorted(csum16, target1, side="left"))
    lt1 = int(csum16[b1 - 1]) if b1 > 0 else 0
    # 2-scalar bucket max over processes (16 B/rank vs 512 KiB/rank * P all-gather).
    b_max = _coll.all_gather_processes(
        np.asarray([int(h16_local[b0]), int(h16_local[b1])], dtype=np.int64)
    )
    rem0, pref0, loc_cnt0, last_h0_b0 = budget - lt0, b0, int(np.max(b_max[:, 0])), int(hist16_glob[b0])
    rem1, pref1, loc_cnt1 = target1 - lt1, b1, int(np.max(b_max[:, 1]))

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
        need_scan0, need_scan1 = ext0 is None, ext1 is None

        if need_scan0 or need_scan1:
            same_pref = need_scan0 and need_scan1 and (pref0 == pref1)
            lo0, hi0 = max(1, pref0 << parent_shift), min(_F64_MAX_FINITE_I64, ((pref0 + 1) << parent_shift) - 1)
            lo1, hi1 = max(1, pref1 << parent_shift), min(_F64_MAX_FINITE_I64, ((pref1 + 1) << parent_shift) - 1)
            read_err = None
            try:
                for q in range(nq):
                    w_q = int(star_np[q])
                    for _r0, _r1, strip in store.iter_q_row_strips(q, fields=fields, p_idx=0):
                        val_map = strip.get("valid_mask")
                        for dev, om_buf in strip["Omega"].items():
                            om_c = np.ascontiguousarray(om_buf, dtype=np.float64)
                            val_c = None if val_map is None else val_map[dev]
                            k_view = om_c.view(np.int64)
                            if need_scan0:
                                m0 = (k_view >= lo0) & (k_view <= hi0)
                                if np.any(m0):
                                    if val_c is not None:
                                        m0 &= val_c
                                    if np.any(m0):
                                        km0 = k_view[m0]
                                        lh0 = np.bincount((km0 >> shift) & 0xFF, minlength=256).astype(np.int64, copy=False) * w_q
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
                                        h1_loc += np.bincount((km1 >> shift) & 0xFF, minlength=256).astype(np.int64, copy=False) * w_q
                                        if do_ext1:
                                            cand_ext1.append((km1, w_q))
            except Exception as exc:  # noqa: BLE001
                if store._is_io_err(exc):
                    read_err = exc
                else:
                    raise
            store._agree_error(read_err, stage=f"disk_poles.radix.shift{shift}")

        for h_loc, ext_list in ((h0_loc, None if need_scan0 else ext0), (h1_loc, None if need_scan1 else ext1)):
            if ext_list is not None:
                for km, w_q in ext_list:
                    if km.size:
                        h_loc += np.bincount((km >> shift) & 0xFF, minlength=256).astype(np.int64, copy=False) * w_q

        g_both = _coll.all_gather_processes(np.concatenate((h0_loc, h1_loc)))
        h0, h1 = np.sum(g_both[:, :256], axis=0, dtype=np.int64), np.sum(g_both[:, 256:], axis=0, dtype=np.int64)

        cs0 = np.cumsum(h0)
        b0 = int(np.searchsorted(cs0, rem0, side="left"))
        add_lt0 = int(cs0[b0 - 1]) if b0 > 0 else 0
        lt0, rem0, pref0, loc_cnt0, last_h0_b0 = lt0 + add_lt0, rem0 - add_lt0, (pref0 << 8) | b0, int(np.max(g_both[:, b0])), int(h0[b0])

        cs1 = np.cumsum(h1)
        b1 = int(np.searchsorted(cs1, rem1, side="left"))
        add_lt1 = int(cs1[b1 - 1]) if b1 > 0 else 0
        lt1, rem1, pref1, loc_cnt1 = lt1 + add_lt1, rem1 - add_lt1, (pref1 << 8) | b1, int(np.max(g_both[:, 256 + b1]))

        if not need_scan0 or do_ext0:
            src0 = ext0 if not need_scan0 else cand_ext0
            ext0 = [(f, w_q) for km, w_q in src0 if (f := km[((km >> shift) & 0xFF) == b0]).size]
        if not need_scan1 or do_ext1:
            src1 = ext1 if not need_scan1 else cand_ext1
            ext1 = [(f, w_q) for km, w_q in src1 if (f := km[((km >> shift) & 0xFF) == b1]).size]

    return dict(
        n_valid_global=n_valid_global, budget=budget, lower_key=int(pref0), upper_key=int(pref1),
        use_le=(lt0 + last_h0_b0 <= budget), use_ge=(n_valid_global - lt1 <= budget),
        min_key=min_key, max_key=max_key,
    )


def _q_partner_fallback(
    store: DiskPoleStore,
    *,
    nq: int,
    n_mu: int,
    xy_mesh,
    q_partner,
    build_flags_1q,
    absorb_sparse_iv,
    orbit_interior_bool_full,
) -> None:
    """1-q streamed opaque ``q_partner`` fallback with zero ``O(N_q)`` host flags and ``try/finally``."""
    sh_3d = store.sharding_3d
    rep0 = NamedSharding(store.mesh_xy, P())
    insert_3d_q = _insert_3d_q_program(store.mesh_xy)
    info_all: list[dict | None] = [None] * nq
    iv_all: list[dict] = [{} for _ in range(nq)]
    d2h_cap = max(4096, min(int(store.read_strip_cap_bytes), int(_coll._pinned_burst_cap())))

    for bit_val in (1, 2):
        m_dev = inter_dev = None
        read_err: BaseException | None = None
        try:
            m_dev = _sharded_zeros_program(store.mesh_xy, store.shape, np.bool_)()
            for q in range(nq):
                if read_err is not None:
                    break
                try:
                    fq, info_q = build_flags_1q(q)
                except Exception as exc:  # noqa: BLE001
                    if store._is_io_err(exc):
                        read_err = exc
                        break
                    raise
                if bit_val == 1:
                    info_all[q] = info_q
                    iv_all[q] = {d: np.zeros(info_q[d][3].size, dtype=np.uint8) for d in info_q}
                pairs = [(d, np.ascontiguousarray((fq[d] & bit_val) != 0, dtype=np.bool_)) for d in store._local_devs]
                del fq, info_q
                q_dev = _coll.put_local_device_shards((1, n_mu, n_mu), sh_3d, pairs)
                try:
                    m_dev = insert_3d_q(m_dev, q_dev, _coll.device_put_process_local_cached(np.int32(q), rep0))
                finally:
                    _delete_array(q_dev)
            store._agree_error(read_err, stage=f"disk_poles.finalize.qpartner_b{bit_val}")
            inter_dev = orbit_interior_bool_full(m_dev, xy_mesh=xy_mesh, q_partner=q_partner)
            _delete_array(m_dev)
            m_dev = None
            for q in range(nq):
                q_info = info_all[q]
                if not any(q_info[d][3].size for d in q_info):
                    continue
                for sh in inter_dev.addressable_shards:
                    dev = sh.device
                    cand_idx = q_info[dev][3]
                    if not cand_idx.size:
                        continue
                    q_sl = _coll._dynamic_slice_dim(sh.data, 0, q, 1)
                    try:
                        if int(q_sl.nbytes) <= d2h_cap:
                            arr_1d = np.asarray(q_sl, dtype=np.bool_).reshape(-1)
                            iv_all[q][dev][arr_1d[cand_idx]] |= np.uint8(bit_val)
                        else:
                            sr = max(1, min(store.ml, d2h_cap // max(1, store.nl)))
                            for s0, keep_from, dst_start in _coll._strip_schedule(store.ml, sr):
                                sub = _coll._dynamic_slice_dim(q_sl, 1, s0, sr)
                                try:
                                    raw = np.asarray(sub, dtype=np.bool_).reshape(sr, store.nl)
                                finally:
                                    _delete_array(sub)
                                if keep_from > 0:
                                    raw = raw[keep_from:]
                                lo_f = dst_start * store.nl
                                hi_f = (dst_start + sr - keep_from) * store.nl
                                in_strip = (cand_idx >= lo_f) & (cand_idx < hi_f)
                                if np.any(in_strip):
                                    hit_pos = np.flatnonzero(in_strip)
                                    vals = raw.reshape(-1)[cand_idx[hit_pos] - lo_f]
                                    iv_all[q][dev][hit_pos[vals]] |= np.uint8(bit_val)
                    finally:
                        _delete_array(q_sl)
        finally:
            for _a in (inter_dev, m_dev):
                _delete_array(_a)

    for q in range(nq):
        absorb_sparse_iv(q, iv_all[q], info_all[q])
        iv_all[q] = {}
        info_all[q] = None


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
    """Exact global tail coarsening + streaming in-place ``B_odd`` on :class:`DiskPoleStore`."""
    from common import timing
    from gw.minimax_screening import (
        GN_PPM_EXTREME_TAIL_DIVISOR,
        _host_cpu_workers,
        _orbit_interior_1q_host_or_stream,
        _orbit_interior_bool_full,
    )

    nq, n_mu = int(store.n_q), int(store.n_mu_pad)
    star_np = np.ones(nq, dtype=np.int64) if q_star is None else np.asarray(q_star, dtype=np.int64).reshape(-1)
    n_tail_low = n_tail_high = 0
    omega_min_after, omega_max_after = float(omega_min_raw), float(omega_max_raw)
    tail_anchor, odd_even_residue_ratio = float("nan"), None
    tail_records: list[dict] = [{} for _ in range(nq)]
    need_tail = False

    if coarsen_extreme_tails:
        if q_partner_table is not None:
            p_rows = np.asarray(q_partner_table[0], dtype=np.int32).reshape(-1)
            p_perm = None if q_partner_table[1] is None else np.ascontiguousarray(q_partner_table[1], dtype=np.int32)
            if p_rows.shape != (nq,):
                raise ValueError(f"finalize_disk_gn_ppm_fit: q_partner_table rows length {p_rows.shape} != ({nq},).")
        elif q_partner is None:
            if q_neg_index is None:
                raise ValueError("finalize_disk_gn_ppm_fit: coarsen_extreme_tails=True requires q_neg_index (full BZ) or q_partner (q wedge).")
            p_rows = np.asarray(q_neg_index, dtype=np.int32).reshape(-1)
            if p_rows.shape != (nq,):
                raise ValueError(f"GN tail policy q_neg_index extent must equal flat q extent; got {p_rows.shape}.")
            p_perm = None
        else:
            p_rows = p_perm = None

        with timing.section("gn_ppm.fit.tail_mask"):
            binfo = _disk_radix_tail_boundaries(
                store, star_np, tail_divisor=GN_PPM_EXTREME_TAIL_DIVISOR,
                workers=_host_cpu_workers(), chunk_bytes=_chunk_bytes, hist16_loc=hist16_loc,
            )
            n_valid_global, budget_global = int(binfo["n_valid_global"]), int(binfo["budget"])
            fb_f64 = float(fallback_omega)

            if n_valid_global <= 0 or budget_global <= 0:
                if n_valid and n_valid_global > 0:
                    omega_min_after = float(np.array([binfo["min_key"]], dtype=np.int64).view(np.float64)[0])
                    omega_max_after = float(np.array([binfo["max_key"]], dtype=np.int64).view(np.float64)[0])
            else:
                fields_om = ("Omega", "valid_mask") if store.has_valid else ("Omega",)
                i64_max = int(np.iinfo(np.int64).max)
                lo_hi = int(binfo["lower_key"]) if binfo["use_le"] else (int(binfo["lower_key"]) - 1)
                hi_lo = int(binfo["upper_key"]) if binfo["use_ge"] else (int(binfo["upper_key"]) + 1)
                empty_i64, empty_f64 = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

                def _build_flags_1q(q_idx: int) -> tuple[dict, dict]:
                    out_f, cent_state, idx_parts, om_parts = {}, {}, {}, {}
                    for r0, r1, strip in store.iter_q_row_strips(q_idx, fields=fields_om, p_idx=0):
                        val_map = strip.get("valid_mask")
                        for dev, om_buf in strip["Omega"].items():
                            if dev not in out_f:
                                out_f[dev] = np.zeros((1, store.ml, store.nl), dtype=np.uint8, order="C")
                                cent_state[dev] = [False, i64_max, 0]
                                idx_parts[dev], om_parts[dev] = [], []
                            om_c, k_view, elig = _elig_keys(om_buf, None if val_map is None else val_map[dev])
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
                            cand_m = (lo_m | hi_m) if (has_lo and has_hi) else (lo_m if has_lo else (hi_m if has_hi else None))
                            if cand_m is not None:
                                cent_m = elig & (~cand_m)
                                idx_parts[dev].append(np.flatnonzero(cand_m).astype(np.int64, copy=False) + np.int64(r0 * store.nl))
                                om_parts[dev].append(om_c[cand_m])
                            else:
                                cent_m = elig
                            if np.any(cent_m):
                                st = cent_state[dev]
                                st[0] = True
                                st[1] = min(st[1], int(k_view.min(initial=i64_max, where=cent_m)))
                                st[2] = max(st[2], int(k_view.max(initial=0, where=cent_m)))
                    out_info = {
                        dev: (
                            cent_state[dev][0], cent_state[dev][1], cent_state[dev][2],
                            np.concatenate(idx_parts[dev]) if len(idx_parts[dev]) > 1 else (idx_parts[dev][0] if idx_parts[dev] else empty_i64),
                            np.concatenate(om_parts[dev]) if len(om_parts[dev]) > 1 else (om_parts[dev][0] if om_parts[dev] else empty_f64),
                        )
                        for dev in out_f
                    }
                    return out_f, out_info

                n_low_loc = n_high_loc = 0
                any_retained_loc = any_tail_loc = False
                retained_min_loc, retained_max_loc = float("inf"), float("-inf")

                def _absorb_sparse_iv(q_idx: int, iv_by_dev: dict, q_info: dict) -> None:
                    nonlocal n_low_loc, n_high_loc, any_retained_loc, any_tail_loc, retained_min_loc, retained_max_loc
                    w_q = int(star_np[q_idx])
                    for dev, (c_any, c_mn_k, c_mx_k, cand_idx, cand_om) in q_info.items():
                        if c_any:
                            any_retained_loc = True
                            retained_min_loc = min(retained_min_loc, float(np.array([c_mn_k], dtype=np.int64).view(np.float64)[0]))
                            retained_max_loc = max(retained_max_loc, float(np.array([c_mx_k], dtype=np.int64).view(np.float64)[0]))
                        if cand_idx.size:
                            iv = iv_by_dev[dev]
                            n_low_loc += w_q * int(np.count_nonzero(iv & 1))
                            n_high_loc += w_q * int(np.count_nonzero(iv & 2))
                            tail_sel = iv != 0
                            if np.any(tail_sel):
                                any_tail_loc = True
                                tail_records[q_idx][dev] = cand_idx[tail_sel]
                            rescued = ~tail_sel
                            if np.any(rescued):
                                any_retained_loc = True
                                om_res = cand_om[rescued]
                                retained_min_loc = min(retained_min_loc, float(om_res.min()))
                                retained_max_loc = max(retained_max_loc, float(om_res.max()))

                def _absorb_q(q_idx: int, inter_slot: dict, q_info: dict) -> None:
                    _absorb_sparse_iv(
                        q_idx,
                        {dev: inter_slot[dev].reshape(-1)[q_info[dev][3]] for dev in q_info if q_info[dev][3].size},
                        q_info,
                    )

                if p_rows is not None:
                    is_involution = p_perm is None and bool(np.array_equal(p_rows[p_rows], np.arange(nq, dtype=np.int32)))

                    def _zero_flags_1q():
                        zf = {
                            dev: np.zeros((1, store.ml, store.nl), dtype=np.uint8, order="C")
                            for dev in store._local_devs
                        }
                        zi = {
                            dev: (False, i64_max, 0, empty_i64, empty_f64)
                            for dev in store._local_devs
                        }
                        return zf, zi

                    for q in range(nq):
                        mq = int(p_rows[q])
                        if is_involution and mq < q:
                            continue
                        perm_q = None if p_perm is None else p_perm[q]
                        fq = fmq = info_q = info_mq = None
                        try:
                            fq, info_q = _build_flags_1q(q)
                            fmq, info_mq = (fq, info_q) if mq == q else _build_flags_1q(mq)
                        except Exception as exc:  # noqa: BLE001
                            if store._is_io_err(exc):
                                store._scratch.record_err(exc)
                                fq, info_q = _zero_flags_1q()
                                fmq, info_mq = (fq, info_q) if mq == q else _zero_flags_1q()
                            else:
                                raise
                        inter = _orbit_interior_1q_host_or_stream(
                            fq, fmq, is_self=(mq == q), perm=perm_q,
                            xy_mesh=xy_mesh, sharding_3d=store.sharding_3d, n_mu=n_mu,
                        )
                        _absorb_q(q, inter, info_q)
                        if is_involution and mq != q:
                            _absorb_q(mq, inter, info_mq)
                        del fq, fmq, info_q, info_mq, inter
                    store.agree_reads(stage="disk_poles.finalize.flags")
                else:
                    _q_partner_fallback(
                        store, nq=nq, n_mu=n_mu, xy_mesh=xy_mesh, q_partner=q_partner,
                        build_flags_1q=_build_flags_1q, absorb_sparse_iv=_absorb_sparse_iv,
                        orbit_interior_bool_full=_orbit_interior_bool_full,
                    )

                g_i = _coll.all_gather_processes(np.asarray([n_low_loc, n_high_loc, int(any_retained_loc), int(any_tail_loc)], dtype=np.int64))
                g_f = _coll.all_gather_processes(np.asarray([retained_min_loc, retained_max_loc], dtype=np.float64))
                n_tail_low, n_tail_high = int(np.sum(g_i[:, 0])), int(np.sum(g_i[:, 1]))
                any_retained, any_tail = bool(np.any(g_i[:, 2] != 0)), bool(np.any(g_i[:, 3] != 0))
                retained_min, retained_max = float(np.min(g_f[:, 0])), float(np.max(g_f[:, 1]))
                anchor_raw = float(np.clip(fb_f64, retained_min, retained_max)) if any_retained else fb_f64
                if n_valid:
                    omega_min_after = min(retained_min, anchor_raw) if any_tail else retained_min
                    omega_max_after = max(retained_max, anchor_raw) if any_tail else retained_max
                tail_anchor = anchor_raw

            budget = int(n_valid) // GN_PPM_EXTREME_TAIL_DIVISOR
            if n_tail_low > budget or n_tail_high > budget:
                raise RuntimeError(
                    f"GATE gn_ppm_extreme_tail_budget: gn_ppm_extreme_tail_counts got: low={n_tail_low}, "
                    f"high={n_tail_high}; want: each count <= budget={budget}."
                )
            if n_valid and (omega_min_after < float(omega_min_raw) or omega_max_after > float(omega_max_raw)):
                raise RuntimeError(
                    f"GATE gn_ppm_extreme_tail_range: omega_support got: before=[{omega_min_raw}, {omega_max_raw}], "
                    f"after=[{omega_min_after}, {omega_max_after}]."
                )
        need_tail = (n_tail_low > 0 or n_tail_high > 0)

    if need_tail or (ordered and store.ordered):
        omega_p = float(abs(complex(z_probe).imag)) if ordered else 0.0
        wp2, two_wp = omega_p * omega_p, 2.0 * omega_p
        b_max_loc = d_max_loc = 0.0
        anchor_f64 = np.float64(tail_anchor)
        fields_upd = ("Omega", "B", "B_odd") if (ordered and store.ordered) else ("Omega", "B")
        upd_err: BaseException | None = None
        try:
            with timing.section("gn_ppm.fit.tail_cpu_apply"):
                bpe_upd = int(store.omega_dtype.itemsize) + int(store.b_dtype.itemsize) * (2 if (ordered and store.ordered) else 1)
                n_loc_upd = max(1, len(store._local_devs))
                sr_upd = max(1, min(store.ml, store._write_strip_cap // max(1, n_loc_upd * store.nl * bpe_upd)))
                for q in range(nq):
                    rec = tail_records[q]
                    if not (ordered and store.ordered) and not rec:
                        continue
                    dev_nz = {
                        dev: nz
                        for dev, sel in rec.items()
                        if (nz := (np.flatnonzero(sel) if sel.dtype == bool else np.asarray(sel, dtype=np.int64))).size
                    }
                    if not (ordered and store.ordered):
                        if not dev_nz:
                            continue
                        for r0 in range(0, store.ml, sr_upd):
                            r1 = min(store.ml, r0 + sr_upd)
                            lo_f, hi_f = int(r0) * int(store.nl), int(r1) * int(store.nl)
                            dirty_hits = {dev: hit for dev, nz in dev_nz.items() if (hit := nz[(nz >= lo_f) & (nz < hi_f)] - lo_f).size}
                            if not dirty_hits:
                                continue
                            strip = store.read_q_row_strip_posix(
                                None, q, r0, r1, fields=("Omega", "B"), p_idx=0,
                                devices=tuple(dirty_hits.keys()), dontneed=True,
                            )
                            out_om, out_b = {}, {}
                            for dev, hit in dirty_hits.items():
                                om_arr, b_arr = strip["Omega"][dev], strip["B"][dev]
                                om_f, b_f = om_arr.reshape(-1), b_arr.reshape(-1)
                                b_f[hit] *= anchor_f64 / om_f[hit]
                                om_f[hit] = anchor_f64
                                out_om[dev], out_b[dev] = om_arr, b_arr
                            store.write_q_row_strip_np(
                                None, q, r0, r1, p_idx=0, field_maps={"Omega": out_om, "B": out_b},
                                overlap=False, preserve_invalid_counts=(float(anchor_f64) > 1.0e-14),
                            )
                    else:
                        for r0, r1, strip in store.iter_q_row_strips(q, fields=fields_upd, p_idx=0):
                            lo_f, hi_f = int(r0) * int(store.nl), int(r1) * int(store.nl)
                            out_om, out_b, out_d = {}, {}, {}
                            for dev, om_arr in strip["Omega"].items():
                                b_arr = strip["B"][dev]
                                nz = dev_nz.get(dev)
                                if need_tail and nz is not None and nz.size:
                                    hit = nz[(nz >= lo_f) & (nz < hi_f)] - lo_f
                                    if hit.size:
                                        om_f, b_f = om_arr.reshape(-1), b_arr.reshape(-1)
                                        b_f[hit] *= anchor_f64 / om_f[hit]
                                        om_f[hit] = anchor_f64
                                        out_om[dev], out_b[dev] = om_arr, b_arr
                                b_max_loc = max(b_max_loc, _max_abs_c128(b_arr))
                                d_arr = _apply_b_odd_inplace(om_arr, strip["B_odd"][dev], wp2, two_wp)
                                d_max_loc = max(d_max_loc, _max_abs_c128(d_arr))
                                out_d[dev] = d_arr
                            w_maps: dict[str, dict] = {"B_odd": out_d}
                            if out_om:
                                w_maps["Omega"], w_maps["B"] = out_om, out_b
                            store.write_q_row_strip_np(
                                None, q, r0, r1, p_idx=0, field_maps=w_maps,
                                overlap=True, preserve_invalid_counts=(float(anchor_f64) > 1.0e-14),
                            )
                store._scratch.flush(agree=False, stage="disk_poles.finalize.update")
        except Exception as exc:  # noqa: BLE001
            if store._is_io_err(exc):
                upd_err = exc
            else:
                raise
        store._agree_error(upd_err, stage="disk_poles.finalize.update")

        if ordered and store.ordered:
            gathered = _coll.all_gather_processes(np.asarray([b_max_loc, d_max_loc], dtype=np.float64))
            b_max, d_max = float(np.max(gathered[:, 0])), float(np.max(gathered[:, 1]))
            odd_even_residue_ratio = d_max / b_max if b_max > 0.0 else d_max

    return store, dict(
        n_tail_low=n_tail_low,
        n_tail_high=n_tail_high,
        omega_min_after=omega_min_after,
        omega_max_after=omega_max_after,
        tail_anchor_omega=tail_anchor,
        odd_even_residue_ratio=odd_even_residue_ratio,
    )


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
