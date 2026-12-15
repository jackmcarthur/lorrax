"""Parallel-HDF5 (MPI-IO) FFI service: file lifecycle and sharded slab/union calls.

Each rank reads/writes its local shard directly to a hyperslab of the shared
HDF5 file via MPI-IO (no gather through rank 0).  Public driver entry point:
:mod:`file_io.slab_io`.
"""
from __future__ import annotations

import atexit
import functools
import sys
import threading
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .common import ffi_loader
from .common.ffi_loader import get_lib

__all__ = [
    "open_file", "close_file", "platform_for_handle", "validate_mesh_2d",
    "staging_totals",
    "handle_vector",
    "ffi_read_call", "ffi_read_multi_call", "ffi_read_kchunk_union_call",
    "read_kchunk_union_sharded",
    "ffi_write_call",
]

# =========================================================================
#  Lifecycle
# =========================================================================
_LOCK = threading.RLock()


@dataclass
class _FileContext:
    ctx: int
    platform: str
    mode: str
    mesh_shape: tuple[int, int]
    owners: int = 1


# path -> native context + owning platform (every lifecycle call on a handle
# routes to the library that allocated it so dual-platform processes never mix
# PhdfCtx* across CUDA/ROCm and host .so heaps).
_FILE_CTXS: Dict[str, _FileContext] = {}
_HANDLE_PLATFORMS: Dict[int, str] = {}
_DS_ID_MEMO: Dict[Tuple[int, str, Mesh], int] = {}
_MODE_FLAGS = {"w": 0, "a": 1, "r": 2}


def assert_writable_open_available(path: str) -> None:
    """Refuse a second writer before SlabIO replaces or mutates the inode."""
    with _LOCK:
        if path in _FILE_CTXS:
            raise RuntimeError(
                f"phdf5 writable open({path!r}): this path already has a "
                "live context; close its SlabIO/handle first")


def staging_totals(platform: Optional[str] = None):
    """Return ``(live_ctxs, staging_bytes)`` held by phdf5 contexts, or None."""
    return ffi_loader.phdf5_staging_totals(platform=platform)


def validate_mesh_2d(mesh: Mesh) -> tuple[int, int]:
    if "x" not in mesh.axis_names or "y" not in mesh.axis_names:
        raise ValueError(f"mesh must have axes ('x','y'); got {mesh.axis_names}")
    return int(mesh.shape["x"]), int(mesh.shape["y"])


def _platform_for_mesh(mesh: Mesh) -> str:
    """Return the FFI leg key ('CUDA', 'ROCM', 'cpu') owning ``mesh``."""
    from ffi.gate import mesh_ffi_platform
    return mesh_ffi_platform(mesh)


def open_file(path: str, *, mesh: Mesh, mode: str) -> int:
    """Collective open/create of a parallel-HDF5 file; returns int64 PhdfCtx*."""
    if mode not in _MODE_FLAGS:
        raise ValueError(f"mode must be w/a/r; got {mode!r}")
    platform = _platform_for_mesh(mesh)
    ffi_loader.get_lib(platform)
    p, q = validate_mesh_2d(mesh)
    if p * q != jax.process_count():
        raise ValueError(
            f"mesh {p}×{q}={p*q} != jax.process_count()={jax.process_count()}")

    with _LOCK:
        if path in _FILE_CTXS:
            entry = _FILE_CTXS[path]
            if mode != "r" or entry.mode != "r":
                raise RuntimeError(
                    f"phdf5 open_file({path!r}, mode={mode!r}): this path is "
                    f"already open with mode={entry.mode!r} "
                    f"(handle {entry.ctx}); close the existing SlabIO/handle first")
            if entry.platform != platform or entry.mesh_shape != (p, q):
                raise RuntimeError(
                    f"phdf5 open_file({path!r}): cached context uses "
                    f"platform={entry.platform!r}, mesh={entry.mesh_shape}, "
                    f"but this reader requested platform={platform!r}, mesh={(p, q)}")
            entry.owners += 1
            return entry.ctx
        ctx = ffi_loader.phdf5_open(
            path, p, q,
            int(jax.process_index()), int(jax.process_count()),
            _MODE_FLAGS[mode], platform=platform,
        )
        _FILE_CTXS[path] = _FileContext(ctx, platform, mode, (p, q))
        _HANDLE_PLATFORMS[int(ctx)] = platform
        return ctx


def platform_for_handle(ctx_handle: int) -> Optional[str]:
    """Return the leg key ('CUDA'/'ROCM'/'cpu') that allocated ``ctx_handle``."""
    h = int(ctx_handle)
    with _LOCK:
        plat = _HANDLE_PLATFORMS.get(h)
        if plat is not None:
            return plat
        for entry in _FILE_CTXS.values():
            if entry.ctx == h:
                return entry.platform
    return ffi_loader.phdf5_handle_platform(h)


def close_file(path_or_handle, *, timing: bool = False,
               platform: Optional[str] = None):
    """Release one owner by path or handle; final release closes collectively."""
    with _LOCK:
        resolved_platform = platform
        if isinstance(path_or_handle, str):
            path = path_or_handle
            entry = _FILE_CTXS.get(path)
            ctx = entry.ctx if entry is not None else None
        else:
            ctx = int(path_or_handle)
            path = next((k for k, v in _FILE_CTXS.items() if v.ctx == ctx), None)
            entry = _FILE_CTXS.get(path) if path is not None else None
        if entry is not None:
            entry.owners -= 1
            if entry.owners:
                return None
            _FILE_CTXS.pop(path)
            _HANDLE_PLATFORMS.pop(int(ctx), None)
            resolved_platform = entry.platform
        elif ctx is not None and ctx != 0:
            tracked = _HANDLE_PLATFORMS.pop(int(ctx), None)
            if resolved_platform is None:
                resolved_platform = tracked or ffi_loader.phdf5_handle_platform(int(ctx))
            if resolved_platform is None:
                loaded = ffi_loader.loaded_platforms_in_order()
                if len(loaded) == 1:
                    resolved_platform = loaded[0]
                elif len(loaded) > 1:
                    raise RuntimeError(
                        f"phdf5 close_file({ctx}): raw handle is not tracked in "
                        f"_FILE_CTXS and multiple FFI platforms are loaded ({loaded}); "
                        "pass platform=... explicitly.")
        if ctx is not None and ctx != 0:
            _forget_datasets_for_ctx(int(ctx))
            return ffi_loader.phdf5_close(int(ctx), platform=resolved_platform, timing=timing)


_ABNORMAL_EXIT = False
_PRIOR_EXCEPTHOOK = sys.excepthook


def _mark_abnormal_exit(exc_type, exc_value, exc_tb) -> None:
    global _ABNORMAL_EXIT
    _ABNORMAL_EXIT = True
    if _PRIOR_EXCEPTHOOK is not None:
        _PRIOR_EXCEPTHOOK(exc_type, exc_value, exc_tb)


sys.excepthook = _mark_abnormal_exit


def _atexit_close_all() -> None:
    if _ABNORMAL_EXIT:
        # Skip collective H5Fclose / MPI-IO teardown when exiting on an
        # unhandled exception so srun --kill-on-bad-exit=1 terminates
        # immediately and the OS reclaims open handles.
        return
    with _LOCK:
        for entry in list(_FILE_CTXS.values()):
            try:
                _forget_datasets_for_ctx(int(entry.ctx))
                ffi_loader.phdf5_close(int(entry.ctx), platform=entry.platform)
            except Exception:
                pass
        _FILE_CTXS.clear()
        _HANDLE_PLATFORMS.clear()
        _DS_ID_MEMO.clear()


atexit.register(_atexit_close_all)


# =========================================================================
#  Low-level FFI call wrappers (Handler ABI >= 7 posted-control contract)
# =========================================================================
_TARGET_READ = "lorrax_phdf5_read"
_TARGET_READ_MULTI = "lorrax_phdf5_read_multi"
_TARGET_READ_KCHUNK_UNION = "lorrax_phdf5_read_kchunk_union"
_FFI_TARGET = "lorrax_phdf5_write"
_FFI_TARGET_INDEPENDENT = "lorrax_phdf5_write_independent"
_CONTROL_DTYPE = jnp.int64


def _shard_attrs(
    mesh_shape: Sequence[int],
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
) -> dict[str, np.ndarray]:
    """Pack the three sharding-encoding FFI attrs as int64 arrays."""
    return {
        "mesh_shape": np.asarray(mesh_shape, dtype=np.int64),
        "axis_count_per_dim": np.asarray(axis_count_per_dim, dtype=np.int64),
        "axis_flat": np.asarray(axis_flat, dtype=np.int64),
    }


def _encode_sharding_axes(
    mesh: Mesh, file_partition_spec: P, ndim_file: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    from file_io._slab_io_ffi import _sharding_to_axis_info
    return _sharding_to_axis_info(NamedSharding(mesh, file_partition_spec), ndim_file)


def _insert_at(seq: Sequence, axis: int, value) -> tuple:
    items = list(seq)
    items.insert(axis, value)
    return tuple(items)


def _register_and_open_dataset(fh: int, ds_name: str, mesh: Mesh | None = None) -> int:
    platform = _platform_for_mesh(mesh) if mesh is not None else None
    get_lib(platform)
    return ffi_loader.phdf5_open_dataset_ro(fh, ds_name, platform=platform)


def require_control_i64(what: str, arr, *, ndim: int | None = None,
                        length: int | None = None):
    """Refuse a phdf5 control operand that is not int64 (catches x64-off truncation)."""
    dtype = jnp.dtype(getattr(arr, "dtype", None))
    if dtype != jnp.dtype(_CONTROL_DTYPE):
        raise TypeError(
            f"phdf5 {what}: control operand must be int64, got {dtype} "
            "(ensure jax_enable_x64 is enabled before opening a SlabIO handle).")
    shape = tuple(getattr(arr, "shape", ()))
    if ndim is not None and len(shape) != int(ndim):
        raise ValueError(
            f"phdf5 {what}: control operand must be {ndim}-D, got shape {shape}")
    if length is not None and (not shape or int(shape[0]) != int(length)):
        raise ValueError(
            f"phdf5 {what}: control operand must have leading extent {length}, "
            f"got shape {shape}")
    return arr


def handle_vector(ctx_handle: int, ds_id: int, mesh=None) -> jax.Array:
    """Build the replicated ``(2,)`` int64 ``[ctx_handle, ds_id]`` vector."""
    del mesh
    if int(ctx_handle) == 0:
        raise ValueError("phdf5 handle_vector: ctx_handle is 0 (closed or unopened).")
    out = jnp.asarray([int(ctx_handle), int(ds_id)], dtype=jnp.int64)
    return require_control_i64("handle_vector", out, ndim=1, length=2)


def ffi_read_call(
    dst: jax.Array,
    *,
    mesh_shape: Sequence[int],
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
) -> jax.Array:
    """Single-hyperslab read into aliased ``dst`` (control posted under dst addr)."""
    return jax.ffi.ffi_call(_TARGET_READ, jax.ShapeDtypeStruct(dst.shape, dst.dtype),
                            input_output_aliases={0: 0}, has_side_effect=True)(
        dst, **_shard_attrs(mesh_shape, axis_count_per_dim, axis_flat))


def ffi_read_multi_call(
    dsts: Sequence[jax.Array],
    *,
    mesh_shape: Sequence[int],
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
) -> list:
    """N hyperslabs of N datasets via one ``H5Dread_multi`` into aliased ``dsts``."""
    dsts = list(dsts)
    return jax.ffi.ffi_call(
        _TARGET_READ_MULTI, [jax.ShapeDtypeStruct(d.shape, d.dtype) for d in dsts],
        input_output_aliases={i: i for i in range(len(dsts))},
        has_side_effect=True)(
        *dsts, **_shard_attrs(mesh_shape, axis_count_per_dim, axis_flat))


def ffi_read_kchunk_union_call(
    dst: jax.Array,
    *,
    mesh_shape: Sequence[int],
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
    n_kchunk: int,
    kchunk_axis: int,
) -> jax.Array:
    """Compound-hyperslab (``H5S_SELECT_OR``) read of ``n_kchunk`` disjoint windows."""
    return jax.ffi.ffi_call(_TARGET_READ_KCHUNK_UNION,
                            jax.ShapeDtypeStruct(dst.shape, dst.dtype),
                            input_output_aliases={0: 0}, has_side_effect=True)(
        dst, **_shard_attrs(mesh_shape, axis_count_per_dim, axis_flat),
        n_kchunk=int(n_kchunk), kchunk_axis=int(kchunk_axis))


def ffi_write_call(
    A_local: jax.Array,
    *,
    mesh_shape: Sequence[int],
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
    independent: bool,
) -> jax.Array:
    """Low-level async write of one rank's local shard inside ``shard_map``."""
    target = _FFI_TARGET_INDEPENDENT if independent else _FFI_TARGET
    return jax.ffi.ffi_call(target, jax.ShapeDtypeStruct((1,), jnp.int32),
                            has_side_effect=True)(
        A_local, **_shard_attrs(mesh_shape, axis_count_per_dim, axis_flat))


# =========================================================================
#  High-level union reader (geometry-keyed jitted shard_map closure)
# =========================================================================
def _forget_datasets_for_ctx(ctx: int) -> None:
    """Drop memoised ``ds_id`` entries when ``ctx`` closes (guards heap reuse)."""
    with _LOCK:
        for key in [k for k in _DS_ID_MEMO if k[0] == int(ctx)]:
            _DS_ID_MEMO.pop(key, None)


def _open_dataset_memo(fh: int, ds_name: str, mesh: Mesh) -> int:
    """Memoised collective ``H5Dopen`` keyed to a live ``(fh, ds_name, mesh)``."""
    key = (int(fh), str(ds_name), mesh)
    with _LOCK:
        got = _DS_ID_MEMO.get(key)
        if got is not None:
            return got
        ds_id = int(_register_and_open_dataset(fh, ds_name, mesh))
        _DS_ID_MEMO[key] = ds_id
        return ds_id


def read_kchunk_union_sharded(
    fh: int,
    ds_name: str,
    *,
    n_kchunk: int,
    kchunk_axis: int,
    file_global_shape: Sequence[int],
    per_rank_file_shape: Sequence[int],
    dtype,
    mesh: Mesh,
    file_partition_spec: P,
) -> Callable:
    """Return ``reader(dst, offsets, counts_local) -> (array, done)`` for a
    disjoint ascending-order union read via ``H5S_SELECT_OR``.
    """
    n, ndim = int(n_kchunk), len(per_rank_file_shape)
    if len(file_global_shape) != ndim:
        raise ValueError(
            f"file_global_shape ndim {len(file_global_shape)} != "
            f"per_rank_file_shape ndim {ndim}")
    del dtype
    ds_id = _open_dataset_memo(int(fh), str(ds_name), mesh)
    inner = _read_kchunk_union_sharded_cached(
        n_kchunk=n, kchunk_axis=int(kchunk_axis),
        per_rank_file_shape=tuple(int(s) for s in per_rank_file_shape),
        mesh=mesh, file_partition_spec=file_partition_spec,
    )
    platform = _platform_for_mesh(mesh)

    def _reader(dst: jax.Array, offsets, counts_local):
        off = np.asarray(offsets, dtype=np.int64)
        cnt = np.asarray(counts_local, dtype=np.int64)
        if off.shape != (n, ndim) or cnt.shape != (n, ndim):
            raise ValueError(
                f"read_kchunk_union: offsets {off.shape} / counts {cnt.shape}; "
                f"want ({n}, {ndim}) each (this rank's own counts)")
        shards = dst.addressable_shards
        if len(shards) != 1:
            raise ValueError(
                f"GATE phdf5_posted_control: got: {len(shards)} addressable shards; "
                "want: one device per process (posted control keys on one buffer address)")
        address = int(shards[0].data.unsafe_buffer_pointer())
        control = (int(fh), int(ds_id), n, ndim,
                   *(int(v) for v in off.ravel()), *(int(v) for v in cnt.ravel()))
        ffi_loader.phdf5_post_control(address, "read_kchunk_union", control,
                                      platform=platform)
        try:
            return inner(dst)
        except BaseException:
            ffi_loader.phdf5_retract_control(address, "read_kchunk_union",
                                             platform=platform)
            raise

    return _reader


@functools.lru_cache(maxsize=None)
def _read_kchunk_union_sharded_cached(
    *,
    n_kchunk: int,
    kchunk_axis: int,
    per_rank_file_shape: tuple,
    mesh: Mesh,
    file_partition_spec: P,
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    ndim_file = len(per_rank_file_shape)
    if not (0 <= kchunk_axis <= ndim_file):
        raise ValueError(f"kchunk_axis {kchunk_axis} must be in [0, {ndim_file}]")
    p, q = int(mesh.shape["x"]), int(mesh.shape["y"])
    axis_count_per_dim, axis_flat = _encode_sharding_axes(
        mesh, file_partition_spec, ndim_file)
    out_partition_spec = P(*_insert_at(list(file_partition_spec), kchunk_axis, None))

    def _per_rank(dst_local):
        out = ffi_read_kchunk_union_call(
            dst_local, mesh_shape=(p, q),
            axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
            n_kchunk=int(n_kchunk), kchunk_axis=int(kchunk_axis))
        return out, out.reshape(-1)[:1]

    return jax.jit(shard_map(
        _per_rank, mesh=mesh,
        in_specs=(out_partition_spec,),
        out_specs=(out_partition_spec, P(tuple(mesh.axis_names))),
        check_vma=False,
    ), donate_argnums=(0,))
