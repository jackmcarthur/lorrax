"""Private contiguous async POSIX I/O engine owned strictly by :mod:`file_io.slab_io`.

THIS MODULE IS STRICTLY INTERNAL TO ``src/file_io/``. Drivers and services must
never import it directly; every public capability is exposed on
:class:`file_io.slab_io.SlabIO` (``create_dataset(..., early_alloc=True)``,
``open_prefetch(...)``, ``write_slab(..., async_contig=True)``,
``write_contig_batch(...)``, ``open_contig_local(...)``, ``probe_contiguous(...)``).

Invariants enforced here:
1. **Pure POSIX worker threads**: background threads execute ONLY ``os.pread`` /
   ``os.preadv`` / ``os.pwrite`` / ``os.pwritev`` on a private file descriptor
   plus GIL-free host copies (:func:`common.collectives._parallel_copy_2d`).
   ZERO MPI, ZERO HDF5, ZERO JAX / NCCL calls ever touch a worker thread.
2. **Deadlock-free cross-rank error agreement**: writers keep a sticky
   ``_worker_err`` (never raising mid-loop before collectives) and agree via
   :func:`common.collectives.agree_io_error` BEFORE any ``barrier`` or
   ``rank0_transaction``; readers agree via ``agree_io_error`` BEFORE any
   ``scatter`` (NCCL ``all_to_all``) or device transfer.
3. **Complete short-read/write loops** and bounded ``<= 256 MiB`` GPU H2D/D2H
   strip transfers (never blowing PJRT's 512 MiB pinned-pool cap).
4. **In-place dataset reuse**: ``create_early_alloc_dataset_on_h5`` reuses any
   existing matching raw contiguous dataset at the same byte offset (no 2x bloat).
"""
from __future__ import annotations

import errno
import functools
import hashlib
import itertools
import math
import mmap
import os
import queue
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Sequence

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, SingleDeviceSharding

from ._rank_local_scratch import (
    CollectiveIOGuard,
    SerialLane,
    _ALIGN_BYTES as _QSPILL_ALIGN_BYTES,
    _DEFAULT_STAGE_BYTES as _DEFAULT_QSPILL_STAGE_BYTES,
    _DEFAULT_STRIPE_BYTES,
    _POSIX_IO_CHUNK_BYTES,
    _UNEVICTED_DIRTY_CAP_BYTES,
    _ORIG_BASE_PREAD_EXACT as _dispatch_pread_exact,
    _ORIG_BASE_PWRITE_EXACT as _dispatch_pwrite_exact,
    _ORIG_PREAD_EXACT as _pread_exact,
    _ORIG_PREAD_PARALLEL as _pread_parallel,
    _ORIG_PWRITE_EXACT as _pwrite_exact,
    _ORIG_PWRITE_PARALLEL as _pwrite_parallel,
    _dispatch_fadvise_dontneed,
    _dispatch_pread_parallel,
    _dispatch_pwrite_parallel,
    _get_shared_io_pool,
    _is_native_byteorder,
    _should_evict_page_cache,
    acquire_shared_stripe_pool,
    align_bytes as _qspill_align,
    capped_stripe_workers,
    detach_host_array,
    evict_written_range,
    fadvise_dontneed as _qspill_fadvise_dontneed,
    fadvise_willneed as _qspill_fadvise_willneed,
    record_io_health,
    release_shared_stripe_pool,
    sync_file_range_flush,
    sync_file_range_kick,
)
from .commit_state import (
    assert_committed,
    open_h5_settled,
    prestripe_new_file,
    rank0_read_payload,
    rank_local_stripe_policy as _rank_local_stripe_policy,
    set_commit_state,
)

from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, PJRT_H2D_CHUNK_BYTES

_DEFAULT_STRIP_BYTES = PJRT_DOUBLE_BUF_BYTES    # 256 MiB GPU H2D/D2H strip cap
_MAX_CONTIG_STRIP_BYTES = PJRT_H2D_CHUNK_BYTES  # 512 MiB hard staging strip ceiling
_SHARED_FS_DIRECT_POSIX_WRITE_MAX_RANKS = 256


def direct_posix_contig_write_allowed(
    path: str | os.PathLike,
    *,
    mesh=None,
    world_size: int | None = None,
    mounts=None,
    agree: bool = False,
) -> bool:
    """Return False when unaggregated direct-POSIX contiguous writes would thrash shared Lustre locks.

    At ``P >= 256`` on a shared parallel filesystem (Lustre/GPFS/BeeGFS/etc.),
    routing contiguous HDF5 writes through collective PHDF5/ROMIO aggregation
    avoids 4,096-way OST LDLM extent-lock ping-pong.

    Pass ``agree=True`` from collective SPMD entry points so every rank agrees
    via ``all_gather_processes`` when ``world >= 256`` (preventing any node-local
    mount-table discrepancy from splitting POSIX vs PHDF5 across ranks).
    """
    from ._rank_local_scratch import _SHARED_FS_TYPES, _world_size, fstype_of_path

    if world_size is None:
        world = int(_world_size())
        if mesh is not None and hasattr(mesh, "devices"):
            try:
                world = max(world, int(mesh.devices.size))
            except (TypeError, ValueError):
                world = int(_world_size())
    else:
        world = int(world_size)
    if world < _SHARED_FS_DIRECT_POSIX_WRITE_MAX_RANKS:
        return True
    local_ok = not (fstype_of_path(path, mounts=mounts) in _SHARED_FS_TYPES)
    if agree and world_size is None and mounts is None:
        from common.collectives import all_gather_processes, mesh_is_emulated, process_count

        if process_count() > 1 and (mesh is None or not mesh_is_emulated(mesh)):
            gathered = all_gather_processes(np.asarray([1 if local_ok else 0], dtype=np.int32))
            return bool(np.all(np.asarray(gathered, dtype=np.int32) != 0))
    return local_ok


def _agree_host_avail_bytes(host_avail_bytes: float | None, mesh) -> float | None:
    """Collectively agree ``min(host_avail_bytes)`` across processes so ranks never split tiers."""
    if host_avail_bytes is None:
        return None
    val = float(host_avail_bytes)
    from common.collectives import all_gather_processes, mesh_is_emulated, process_count

    if process_count() > 1 and (mesh is None or not mesh_is_emulated(mesh)):
        gathered = all_gather_processes(np.asarray([val], dtype=np.float64))
        return float(np.min(np.asarray(gathered, dtype=np.float64)))
    return val


def _open_fd_agreed(path: str, flags: int, *, stage: str) -> int:
    """Open ``path`` via ``os.open`` and collectively agree on any open failure without leaking fds."""
    from common.collectives import agree_io_error

    fd: int | None = None
    open_err: BaseException | None = None
    try:
        fd = os.open(path, flags)
    except BaseException as exc:  # noqa: BLE001
        open_err = exc
    try:
        agree_io_error(open_err, path=path, stage=stage)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    assert fd is not None
    return fd


def file_chunk_sha256_rows(
    path: str,
    size: int,
    rank: int,
    world: int,
    chunk_bytes: int,
) -> np.ndarray:
    """Compute this process's round-robin SHA256 chunk rows via pure POSIX ``os.pread``."""
    chunk_sz = max(1, int(chunk_bytes))
    total_sz = max(0, int(size))
    n_rows = max(1, -(-total_sz // chunk_sz)) if total_sz > 0 else 1
    rows = np.zeros((n_rows, 32), dtype=np.uint8)
    fd = os.open(os.fspath(path), os.O_RDONLY)
    try:
        for c in range(int(rank), n_rows, max(1, int(world))):
            off = c * chunk_sz
            want = max(0, min(chunk_sz, total_sz - off))
            hasher = hashlib.sha256()
            pos = 0
            while pos < want:
                step = min(_POSIX_IO_CHUNK_BYTES, want - pos)
                data = os.pread(fd, step, off + pos)
                if not data:
                    raise OSError(
                        f"file_chunk_sha256_rows({path!r}): premature EOF at offset "
                        f"{off + pos} (expected {want} bytes for chunk {c}, got {pos})"
                    )
                hasher.update(data)
                pos += len(data)
            rows[c] = np.frombuffer(hasher.digest(), dtype=np.uint8)
    finally:
        os.close(fd)
    return rows


# ---------------------------------------------------------------------------
# HDF5 contiguous dataset probe & early-allocation (ALLOC_TIME_EARLY)
# ---------------------------------------------------------------------------


def create_early_alloc_dataset_on_h5(
    f: h5py.File,
    dataset_name: str,
    *,
    shape: Sequence[int],
    dtype,
    attrs: dict | None = None,
    reuse_matching: bool = True,
    overwrite_mismatch: bool = False,
) -> int:
    """Create (or reuse in place) a raw contiguous native-endian dataset with ``ALLOC_TIME_EARLY``.

    Returns the dataset's raw byte offset inside the HDF5 file (``>= 0``), or ``-1`` when
    an existing dataset matches ``shape``/``dtype`` but uses chunked/filtered/non-contiguous
    storage and ``overwrite_mismatch`` is ``False`` (preserving existing data intact so callers
    can fall back to PHDF5).  Raises ``ValueError`` when an existing dataset has mismatched
    shape or dtype and ``overwrite_mismatch`` is ``False``.
    """
    sh = tuple(int(s) for s in shape)
    dt = np.dtype(dtype)
    if not _is_native_byteorder(dt):
        raise ValueError(
            f"create_early_alloc_dataset_on_h5({dataset_name!r}): non-native dtype {dt}"
        )
    attrs_dict = dict(attrs or {})
    if dataset_name in f:
        existing = f[dataset_name]
        if not isinstance(existing, h5py.Dataset):
            if not overwrite_mismatch:
                raise ValueError(
                    f"create_early_alloc_dataset_on_h5({dataset_name!r}): existing HDF5 object "
                    f"is {type(existing).__name__}, not a Dataset (refusing to delete)"
                )
            del f[dataset_name]
        else:
            ed_sh = tuple(int(s) for s in existing.shape)
            ed_dt = np.dtype(existing.dtype)
            if ed_sh != sh or ed_dt != dt:
                if not overwrite_mismatch:
                    raise ValueError(
                        f"create_early_alloc_dataset_on_h5({dataset_name!r}): existing dataset has "
                        f"shape/dtype {ed_sh}/{ed_dt.name}, asked for {sh}/{dt.name} "
                        f"(refusing to delete existing data)"
                    )
                del f[dataset_name]
            else:
                reused_off = -1
                is_empty_late_contig = False
                try:
                    ed_dcpl = existing.id.get_create_plist()
                    ed_layout = ed_dcpl.get_layout()
                    ed_nfilters = ed_dcpl.get_nfilters()
                    raw_ed_off = existing.id.get_offset()
                    ed_off = -1 if raw_ed_off is None else int(raw_ed_off)
                    is_raw_contig = (
                        ed_layout == h5py.h5d.CONTIGUOUS
                        and ed_nfilters == 0
                        and getattr(existing, "external", None) is None
                        and _is_native_byteorder(ed_dt)
                    )
                    if is_raw_contig and ed_off >= 0:
                        reused_off = ed_off
                    elif (
                        is_raw_contig
                        and ed_off < 0
                        and int(existing.id.get_storage_size()) == 0
                        and math.prod(sh) > 0
                    ):
                        is_empty_late_contig = True
                except Exception:  # noqa: BLE001
                    reused_off = -1
                    is_empty_late_contig = False
                if reused_off >= 0:
                    if reuse_matching:
                        from ._slab_io_ffi import _host_attr_value

                        for k, v in attrs_dict.items():
                            existing.attrs[k] = _host_attr_value(v)
                        f.flush()
                        return reused_off
                    if not overwrite_mismatch:
                        raise ValueError(
                            f"create_early_alloc_dataset_on_h5({dataset_name!r}): dataset already "
                            f"exists with reuse_matching=False and overwrite_mismatch=False"
                        )
                    del f[dataset_name]
                elif is_empty_late_contig or overwrite_mismatch:
                    del f[dataset_name]
                else:
                    # Matching shape/dtype but chunked/filtered/non-contiguous storage:
                    # preserve existing data and signal caller to fall back to PHDF5.
                    from ._slab_io_ffi import _host_attr_value

                    for k, v in attrs_dict.items():
                        existing.attrs[k] = _host_attr_value(v)
                    f.flush()
                    return -1

    # Ensure parent HDF5 groups exist when dataset_name is nested (e.g. 'grp/ds').
    if "/" in dataset_name:
        parent = dataset_name.rsplit("/", 1)[0].strip("/")
        if parent:
            f.require_group(parent)

    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    space = h5py.h5s.create_simple(sh)
    tid = h5py.h5t.py_create(dt)
    dset_id = h5py.h5d.create(f.id, dataset_name.encode("utf-8"), tid, space, dcpl=dcpl)
    try:
        raw_off = dset_id.get_offset()
    finally:
        dset_id.close()
    if raw_off is None or int(raw_off) < 0:
        raise RuntimeError(
            f"create_early_alloc_dataset_on_h5({dataset_name!r}): "
            f"dataset offset is undefined ({raw_off!r})"
        )
    off = int(raw_off)
    ds = f[dataset_name]
    if attrs_dict:
        from ._slab_io_ffi import _host_attr_value

        for k, v in attrs_dict.items():
            ds.attrs[k] = _host_attr_value(v)
    f.flush()
    return off


@functools.lru_cache(maxsize=64)
def _dynamic_slice_strip_fn(sizes: tuple[int, ...]):
    """Rank-invariant single-device ``dynamic_slice`` of fixed ``sizes``.

    Compiles at most ONE XLA program per ``(shard_shape, sizes)`` across all
    chunks, tail remainders, and ranks (avoiding per-slice ``sdata[sl]``
    compile storms and rank-divergent ``vcnt``/``rows_n`` deadlocks).
    """
    sizes_t = tuple(int(s) for s in sizes)
    ndim = len(sizes_t)

    @jax.jit
    def _slice_strip(arr, starts_1d):
        return jax.lax.dynamic_slice(arr, tuple(starts_1d[d] for d in range(ndim)), sizes_t)

    return _slice_strip


def iter_device_shard_strips(
    sdata,
    *,
    strip_cap_bytes: int,
    dtype=None,
    is_cpu: bool = False,
    chunk_filter=None,
):
    """Yield ``(c_idx, n_chunks, pos_t, sub_cnt, host_arr)`` strips of one local shard.

    Rank-invariance contract:
    - Both the fast-path decision (``full_bytes <= cap``) and every strip shape
      ``sizes_t`` are computed strictly from the global uniform shard shape
      ``sdata.shape`` — NEVER from rank-local valid extents (``vcnt``/``rows_n``).
    - When ``full_bytes <= cap`` (or ``sdata`` is already host NumPy), detaches
      in ONE transfer with ZERO XLA compiles.
    - When ``full_bytes > cap``, streams fixed-shape ``jax.lax.dynamic_slice``
      strips (clamping tail start indices in bounds and trimming the detached
      host buffer), so every rank compiles at most ONE identical XLA program.
    - Optional ``chunk_filter(pos_t, sub_cnt) -> bool`` skips unselected strips
      BEFORE slicing on device and D2H transfer (single-device non-collective).
    """
    full_shape = tuple(int(s) for s in sdata.shape)
    ndim = len(full_shape)
    dt = np.dtype(sdata.dtype if dtype is None else dtype)
    itemsize = int(sdata.dtype.itemsize)
    cap = max(itemsize, int(strip_cap_bytes))
    full_bytes = int(math.prod(full_shape)) * itemsize if ndim else itemsize

    if full_bytes <= cap or not isinstance(sdata, jax.Array):
        host_arr = detach_host_array(sdata, dt, is_cpu=is_cpu)
        yield 0, 1, (0,) * ndim, full_shape, host_arr
        return

    chunk_steps = list(full_shape)
    rem_bytes = full_bytes
    for d in range(ndim):
        if rem_bytes <= cap:
            break
        if chunk_steps[d] <= 1:
            continue
        sub_unit = max(itemsize, rem_bytes // chunk_steps[d])
        if sub_unit <= cap:
            chunk_steps[d] = max(1, min(chunk_steps[d], cap // sub_unit))
            rem_bytes = chunk_steps[d] * sub_unit
        else:
            chunk_steps[d] = 1
            rem_bytes = sub_unit

    sizes_t = tuple(chunk_steps)
    slice_fn = _dynamic_slice_strip_fn(sizes_t)
    ranges = [range(0, full_shape[d], sizes_t[d]) for d in range(ndim)]
    n_chunks = int(math.prod(len(r) for r in ranges))
    # Place the rank-1 starts by device, never with ``sdata.sharding``: on a one-device mesh
    # ``shard.data`` of a jitted result is the global array itself, and the mesh's
    # ``NamedSharding`` it still carries only fits values of the data's rank.
    from common.collectives import device_put_process_local as _dppl
    (device,) = sdata.devices()
    starts_sharding = SingleDeviceSharding(device, memory_kind=sdata.sharding.memory_kind)
    for c_idx, pos_t in enumerate(itertools.product(*ranges)):
        sub_cnt = tuple(min(sizes_t[d], full_shape[d] - pos_t[d]) for d in range(ndim))
        if chunk_filter is not None and not chunk_filter(pos_t, sub_cnt):
            continue
        clamped = tuple(min(pos_t[d], full_shape[d] - sizes_t[d]) for d in range(ndim))
        inner_off = tuple(pos_t[d] - clamped[d] for d in range(ndim))
        starts_dev = _dppl(np.asarray(clamped, dtype=np.int32), starts_sharding)
        sub_dev = slice_fn(sdata, starts_dev)
        try:
            host_buf = detach_host_array(sub_dev, dt, is_cpu=is_cpu)
        finally:
            if (
                isinstance(sub_dev, jax.Array)
                and sub_dev is not sdata
                and not sub_dev.is_deleted()
            ):
                sub_dev.delete()
        if any(inner_off[d] != 0 or sub_cnt[d] != sizes_t[d] for d in range(ndim)):
            inner_sl = tuple(slice(inner_off[d], inner_off[d] + sub_cnt[d]) for d in range(ndim))
            host_chunk = np.ascontiguousarray(host_buf[inner_sl])
            del host_buf
        else:
            host_chunk = host_buf
        yield c_idx, n_chunks, pos_t, sub_cnt, host_chunk


def _inspect_contiguous_dataset_on_h5(
    f: h5py.File,
    fsize: int,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: Sequence[int] | None = None,
    expected_dtype=None,
    check_size: bool = True,
) -> dict | None:
    """Inspect one dataset on an open HDF5 handle; return metadata dict or ``None``."""
    if name not in f:
        return None
    ds = f[name]
    if not isinstance(ds, h5py.Dataset):
        return None
    sh = tuple(int(s) for s in ds.shape)
    if expected_ndim is not None and len(sh) != int(expected_ndim):
        return None
    if expected_shape is not None and sh != tuple(int(s) for s in expected_shape):
        return None
    try:
        dcpl = ds.id.get_create_plist()
        if dcpl.get_layout() != h5py.h5d.CONTIGUOUS or dcpl.get_nfilters() != 0:
            return None
    except Exception:  # noqa: BLE001
        return None
    if getattr(ds, "external", None) is not None:
        return None
    if (
        ds.chunks is not None
        or ds.compression is not None
        or bool(ds.fletcher32)
        or bool(ds.shuffle)
        or ds.scaleoffset is not None
    ):
        return None
    dt = np.dtype(ds.dtype)
    if not _is_native_byteorder(dt):
        return None
    if expected_dtype is not None and dt != np.dtype(expected_dtype):
        return None
    off = ds.id.get_offset()
    if off is None or int(off) < 0:
        return None
    if check_size:
        need = int(off) + math.prod(sh) * int(dt.itemsize)
        if int(fsize) < need:
            return None
    return {
        "offset": int(off),
        "shape": sh,
        "dtype": dt.str,
    }


def probe_contiguous_dataset(
    path: str,
    dataset_name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: Sequence[int] | None = None,
    expected_dtype=None,
    mesh=None,
    require_committed: bool = True,
) -> dict | None:
    """Collectively probe whether ``dataset_name`` in ``path`` is raw contiguous native-endian.

    Performs ONE rank-0 ``open_h5_settled`` read and broadcasts metadata via
    :func:`file_io.commit_state.rank0_read_payload`.
    """
    path_s = os.fspath(path)

    def _read():
        if not os.path.exists(path_s):
            return None
        try:
            fsize = int(os.stat(path_s).st_size)
            with open_h5_settled(path_s, "r") as f:
                if require_committed:
                    assert_committed(f, path=path_s)
                return _inspect_contiguous_dataset_on_h5(
                    f,
                    fsize,
                    dataset_name,
                    expected_ndim=expected_ndim,
                    expected_shape=expected_shape,
                    expected_dtype=expected_dtype,
                    check_size=True,
                )
        except Exception:  # noqa: BLE001
            return None

    return rank0_read_payload(
        path_s, stage=f"slab_io.contig_probe.{dataset_name}", read=_read, mesh=mesh,
    )


def probe_contiguous_3d_dataset(
    path: str,
    dataset_name: str,
    *,
    expected_dtype=None,
    mesh=None,
    require_committed: bool = True,
) -> dict | None:
    """Collectively probe a raw contiguous 3D dataset."""
    return probe_contiguous_dataset(
        path,
        dataset_name,
        expected_ndim=3,
        expected_dtype=expected_dtype,
        mesh=mesh,
        require_committed=require_committed,
    )


def probe_contiguous_nd_datasets(
    path: str,
    specs: dict[str, tuple[tuple[int, ...] | None, object | None]],
    *,
    mesh=None,
    require_committed: bool = False,
) -> dict[str, dict] | None:
    """Collectively verify multiple contiguous N-D HDF5 datasets in ONE rank-0 open.

    Returns ``{name: {'offset': int, 'shape': tuple, 'dtype': str}}`` or ``None``.
    """
    path_s = os.fspath(path)
    norm_specs = [
        (
            str(name),
            None if shape is None else tuple(int(s) for s in shape),
            None if dtype is None else np.dtype(dtype),
        )
        for name, (shape, dtype) in specs.items()
    ]

    def _read() -> dict[str, dict] | None:
        if not os.path.exists(path_s):
            return None
        try:
            fsize = int(os.stat(path_s).st_size)
            infos: dict[str, dict] = {}
            with open_h5_settled(path_s, "r") as f:
                if require_committed:
                    assert_committed(f, path=path_s)
                for name, exp_sh, exp_dt in norm_specs:
                    info = _inspect_contiguous_dataset_on_h5(
                        f,
                        fsize,
                        name,
                        expected_shape=exp_sh,
                        expected_dtype=exp_dt,
                        check_size=True,
                    )
                    if info is None:
                        return None
                    infos[name] = info
            return infos
        except Exception:  # noqa: BLE001
            return None

    return rank0_read_payload(
        path_s, stage="slab_io.contig_probe.multi", read=_read, mesh=mesh,
    )


def probe_contiguous_nd_offsets(
    path: str,
    specs: dict[str, tuple[tuple[int, ...], object]],
    *,
    mesh=None,
    require_committed: bool = False,
) -> dict[str, int] | None:
    """Compatibility helper returning ``{name: offset}`` or ``None``."""
    infos = probe_contiguous_nd_datasets(
        path, specs, mesh=mesh, require_committed=require_committed,
    )
    if infos is None:
        return None
    return {name: int(info["offset"]) for name, info in infos.items()}


def create_contiguous_datasets_early_alloc(
    path: str,
    specs: dict[str, tuple[tuple[int, ...], object]],
    *,
    attrs_by_name: dict[str, dict] | None = None,
    mesh=None,
    expected_bytes: int = 0,
    mode: str = "w",
    reuse_matching: bool = True,
    require_committed: bool = True,
    overwrite_mismatch: bool = False,
    allow_non_contig: bool = False,
) -> dict[str, int]:
    """Rank-0 pre-allocate (or reuse in place) contiguous N-D HDF5 datasets with ``ALLOC_TIME_EARLY``."""
    from ._slab_io_ffi import _host_attr_value
    from .hdf5_owner import STACK_H5PY, open_scope

    path_s = os.fspath(path)
    # Materialize any device/mutable attrs collectively across all ranks BEFORE
    # rank0_read_payload invokes _create() on rank 0 only.
    attrs_map = (
        {
            str(nm): {k: _host_attr_value(v) for k, v in (d or {}).items()}
            for nm, d in attrs_by_name.items()
        }
        if attrs_by_name
        else {}
    )
    norm_specs: list[tuple[str, tuple[int, ...], np.dtype]] = []
    for name, (shape, dtype) in specs.items():
        sh = tuple(int(s) for s in shape)
        dt = np.dtype(dtype)
        if not _is_native_byteorder(dt):
            raise ValueError(
                f"create_contiguous_datasets_early_alloc({name!r}): non-native dtype {dt}"
            )
        norm_specs.append((str(name), sh, dt))

    def _create() -> dict[str, int]:
        if allow_non_contig and not direct_posix_contig_write_allowed(path_s, mesh=mesh):
            return {name: -1 for name, _, _ in norm_specs}
        os.makedirs(os.path.dirname(path_s) or ".", exist_ok=True)
        existed_before = os.path.lexists(path_s)
        eff_expected = (
            int(expected_bytes)
            if int(expected_bytes) > 0
            else sum(math.prod(sh) * int(dt.itemsize) for _, sh, dt in norm_specs)
        )
        if mode == "w":
            if existed_before:
                try:
                    os.unlink(path_s)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    if exc.errno != errno.ENOENT:
                        raise OSError(
                            exc.errno,
                            f"SlabIO contig mode='w': could not unlink existing file {path_s!r} "
                            f"before prestriping ({exc.strerror or exc}); refusing to reuse old inode.",
                        ) from exc
            if eff_expected > 0:
                try:
                    prestripe_new_file(path_s, expected_bytes=eff_expected)
                except (OSError, RuntimeError, ValueError):
                    pass
        elif mode == "a" and not existed_before and eff_expected > 0:
            try:
                prestripe_new_file(path_s, expected_bytes=eff_expected)
            except (OSError, RuntimeError, ValueError):
                pass
        offsets: dict[str, int] = {}
        with open_scope(path_s, STACK_H5PY, mode, where="slab_io.contig_prealloc"), \
                open_h5_settled(path_s, mode) as f:
            if mode == "a" and existed_before and require_committed:
                assert_committed(f, path=path_s)
            set_commit_state(f, False)
            for name, sh, dt in norm_specs:
                offsets[name] = create_early_alloc_dataset_on_h5(
                    f,
                    name,
                    shape=sh,
                    dtype=dt,
                    attrs=attrs_map.get(name),
                    reuse_matching=(reuse_matching and mode != "w"),
                    overwrite_mismatch=overwrite_mismatch,
                )
            f.flush()
        return offsets

    result = dict(rank0_read_payload(
        path_s, stage="slab_io.contig_prealloc.multi", read=_create, mesh=mesh,
    ))
    if not allow_non_contig:
        non_contig = [nm for nm, off in result.items() if int(off) < 0]
        if non_contig:
            raise ValueError(
                f"create_contiguous_datasets_early_alloc({non_contig!r}): existing dataset(s) "
                f"use non-contiguous/filtered storage; refusing to delete existing data"
            )
    return result


def create_contiguous_3d_dataset_early_alloc(
    path: str,
    dataset_name: str,
    *,
    shape: tuple[int, int, int],
    dtype,
    attrs: dict | None = None,
    mesh=None,
) -> int:
    """Rank-0 pre-allocate (or reuse in place) a contiguous 3D dataset with ``ALLOC_TIME_EARLY``."""
    offsets = create_contiguous_datasets_early_alloc(
        path,
        {str(dataset_name): (tuple(int(s) for s in shape), dtype)},
        attrs_by_name={str(dataset_name): dict(attrs or {})},
        mesh=mesh,
        mode="a",
        reuse_matching=True,
    )
    return int(offsets[str(dataset_name)])


def commit_posix_h5_file(path: str, *, stage: str = "posix_commit") -> None:
    """Barrier across all ranks and mark ``lorrax_io_committed = 1`` on rank 0."""
    from common.collectives import barrier, rank0_transaction
    from .hdf5_owner import STACK_H5PY, open_scope

    path_s = os.fspath(path)
    barrier(stage)

    def _commit_receipt():
        with open_scope(path_s, STACK_H5PY, "a", where=stage), \
                open_h5_settled(path_s, "a") as f:
            set_commit_state(f, True)

    rank0_transaction(path_s, stage=stage, write=_commit_receipt)


# ---------------------------------------------------------------------------
# 3D (Q, mu, nu) face-sharded strip kernels & row layout
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=32)
def _face_zeros_1q_program_cached(mesh_xy: Mesh, mu_pad: int, dtype_str: str):
    """Cached zero-allocator for a 1-q ``(1, mu_pad, mu_pad)`` face tile on ``P(None, 'x', 'y')``."""
    sh = NamedSharding(mesh_xy, P(None, "x", "y"))
    j_dt = jnp.dtype(np.dtype(dtype_str))
    mu_i = int(mu_pad)

    @functools.partial(jax.jit, out_shardings=sh)
    def _zeros():
        return jnp.zeros((1, mu_i, mu_i), dtype=j_dt)

    return _zeros


def _face_zeros_1q_program(mesh_xy: Mesh, mu_pad: int, dtype):
    """Canonical cached zero-allocator for a 1-q ``(1, mu_pad, mu_pad)`` face tile."""
    return _face_zeros_1q_program_cached(mesh_xy, int(mu_pad), np.dtype(dtype).str)


def _device_row_blocks(mesh_xy: Mesh, mu_p: int) -> tuple[int, list[tuple[object, int, int, int]]] | None:
    """Return ``(r_loc, [(dev, ix, iy, row_start), ...])`` for ``P(None, ('x', 'y'), None)``."""
    px = int(mesh_xy.shape["x"])
    py = int(mesh_xy.shape["y"])
    world = px * py
    if world <= 0 or int(mu_p) % world != 0:
        return None
    ml = int(mu_p) // px
    r_loc = ml // py
    if r_loc < 1:
        return None
    devs = mesh_xy.devices
    coord_map: dict = {}
    for ix in range(px):
        for iy in range(py):
            coord_map[devs[ix, iy]] = (ix, iy)
    blocks = []
    for dev in mesh_xy.local_devices:
        ix, iy = coord_map[dev]
        blocks.append((dev, ix, iy, ix * ml + iy * r_loc))
    return r_loc, blocks


@functools.lru_cache(maxsize=64)
def _contig_strip_scatter_y_program(mesh_xy: Mesh, s_chunk: int, r_loc: int):
    """Scatter one ``P(None, ('x', 'y'), None)`` strip into ``P(None, 'x', 'y')`` via ``'y'`` only."""
    import lxkit
    from jax import shard_map

    py = int(mesh_xy.shape["y"])
    sc = int(s_chunk)
    rl = int(r_loc)

    def _local(dst, strip, step_eff):
        if py > 1:
            y_tile = lxkit.all_to_all(strip, "y", split_axis=2, concat_axis=1, tiled=True)
            for k in range(py):
                sub = jax.lax.dynamic_slice_in_dim(y_tile, k * sc, sc, axis=1)
                dst = jax.lax.dynamic_update_slice_in_dim(dst, sub, k * rl + step_eff, axis=1)
            return dst
        return jax.lax.dynamic_update_slice_in_dim(dst, strip, step_eff, axis=1)

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(None, ("x", "y"), None), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(
        sm,
        donate_argnums=(0,),
        out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")),
    )


@functools.lru_cache(maxsize=64)
def _contig_strip_gather_y_program(mesh_xy: Mesh, s_chunk: int, r_loc: int):
    """Gather one ``P(None, ('x', 'y'), None)`` strip from ``P(None, 'x', 'y')`` via ``'y'`` only."""
    import lxkit
    from jax import shard_map

    py = int(mesh_xy.shape["y"])
    sc = int(s_chunk)
    rl = int(r_loc)

    def _local(face, step_eff):
        if py > 1:
            parts = [
                jax.lax.dynamic_slice_in_dim(face, k * rl + step_eff, sc, axis=1)
                for k in range(py)
            ]
            y_tile = jax.lax.concatenate(parts, dimension=1)
            return lxkit.all_to_all(y_tile, "y", split_axis=1, concat_axis=2, tiled=True)
        return jax.lax.dynamic_slice_in_dim(face, step_eff, sc, axis=1)

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, ("x", "y"), None),
        check_vma=False,
    )
    return jax.jit(
        sm,
        out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None)),
    )


# ---------------------------------------------------------------------------
# 4D (k, b, s, mu) P(None, 'x', None, 'y') face-sharded strip kernels (psi_parent_y)
# ---------------------------------------------------------------------------


def _device_4d_band_blocks(
    mesh_xy: Mesh, nb_p: int,
) -> tuple[int, int, list[tuple[object, int, int, int, int, int]]] | None:
    """Return ``(b_loc, r_loc, [(dev, ix, iy, loc_b0, glob_b0, loc_take), ...])`` for 4D face."""
    px = int(mesh_xy.shape["x"])
    py = int(mesh_xy.shape["y"])
    if px <= 0 or py <= 0 or int(nb_p) <= 0 or int(nb_p) % px != 0:
        return None
    b_loc = int(nb_p) // px
    if b_loc < 1:
        return None
    r_loc = (b_loc + py - 1) // py
    devs = mesh_xy.devices
    coord_map: dict = {}
    for ix in range(px):
        for iy in range(py):
            coord_map[devs[ix, iy]] = (ix, iy)
    blocks = []
    for dev in mesh_xy.local_devices:
        ix, iy = coord_map[dev]
        loc_b0 = iy * r_loc
        loc_b1 = min(b_loc, loc_b0 + r_loc)
        loc_take = max(0, loc_b1 - loc_b0)
        blocks.append((dev, ix, iy, loc_b0, ix * b_loc + loc_b0, loc_take))
    return b_loc, r_loc, blocks


@functools.lru_cache(maxsize=32)
def _slice_1k_4d_program(mesh_xy: Mesh):
    """Cached 1-k slice ``arr[k:k+1]`` on ``P(None, 'x', None, 'y')`` (zero recompile)."""
    sh = NamedSharding(mesh_xy, P(None, "x", None, "y"))

    @functools.partial(jax.jit, out_shardings=sh)
    def _slice_k(arr, k_idx):
        return jax.lax.dynamic_slice_in_dim(arr, k_idx, 1, axis=0)

    return _slice_k


@functools.lru_cache(maxsize=64)
def _contig_strip_gather_y_4d_program(mesh_xy: Mesh, s_chunk: int, r_loc: int, b_loc: int):
    """Gather one ``P(None, ('x', 'y'), None, None)`` strip from 4D ``P(None, 'x', None, 'y')`` via ``'y'`` only."""
    import lxkit
    from jax import shard_map

    py = int(mesh_xy.shape["y"])
    sc = int(s_chunk)
    rl = int(r_loc)
    bl = int(b_loc)
    pad_b = max(0, py * rl - bl)

    def _local(face_1k, step_eff):
        if py > 1:
            src = (
                jnp.pad(face_1k, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
                if pad_b > 0 else face_1k
            )
            parts = [
                jax.lax.dynamic_slice_in_dim(src, k * rl + step_eff, sc, axis=1)
                for k in range(py)
            ]
            y_tile = jax.lax.concatenate(parts, dimension=1)
            return lxkit.all_to_all(y_tile, "y", split_axis=1, concat_axis=3, tiled=True)
        return jax.lax.dynamic_slice_in_dim(face_1k, step_eff, sc, axis=1)

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, "x", None, "y"), P()),
        out_specs=P(None, ("x", "y"), None, None),
        check_vma=False,
    )
    return jax.jit(
        sm,
        out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)),
    )


@functools.lru_cache(maxsize=32)
def _face4d_zeros_program(mesh_xy: Mesh, nk: int, nb_pad_global: int, ns: int, mu_pad: int, dtype_str: str):
    """Cached zero-allocator for a 4D ``(nk, nb_pad_global, ns, mu_pad)`` ``P(None, 'x', None, 'y')`` array."""
    sh = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    j_dt = jnp.dtype(np.dtype(dtype_str))

    @functools.partial(jax.jit, out_shardings=sh)
    def _zeros():
        return jnp.zeros((int(nk), int(nb_pad_global), int(ns), int(mu_pad)), j_dt)

    return _zeros


@functools.lru_cache(maxsize=64)
def _contig_strip_scatter_y_4d_program(mesh_xy: Mesh, s_chunk: int, r_loc: int):
    """Scatter one 4D ``P(None, ('x', 'y'), None, None)`` strip into ``P(None, 'x', None, 'y')`` via ``'y'`` only."""
    import lxkit
    from jax import shard_map

    py = int(mesh_xy.shape["y"])
    sc = int(s_chunk)
    rl = int(r_loc)

    def _local(dst, strip, k_eff, step_eff):
        if py > 1:
            y_tile = lxkit.all_to_all(strip, "y", split_axis=3, concat_axis=1, tiled=True)
            for idx_y in range(py):
                sub = jax.lax.dynamic_slice_in_dim(y_tile, idx_y * sc, sc, axis=1)
                dst = jax.lax.dynamic_update_slice(
                    dst, sub, (k_eff, idx_y * rl + step_eff, jnp.int32(0), jnp.int32(0)),
                )
            return dst
        return jax.lax.dynamic_update_slice(
            dst, strip, (k_eff, step_eff, jnp.int32(0), jnp.int32(0)),
        )

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, "x", None, "y"), P(None, ("x", "y"), None, None), P(), P()),
        out_specs=P(None, "x", None, "y"),
        check_vma=False,
    )
    return jax.jit(
        sm,
        donate_argnums=(0,),
        out_shardings=NamedSharding(mesh_xy, P(None, "x", None, "y")),
    )


@functools.lru_cache(maxsize=32)
def _trim_4d_band_axis_program(mesh_xy: Mesh, b_loc: int):
    """Trim padded local band axis ``py * r_loc -> b_loc`` inside ``shard_map`` (zero collectives)."""
    from jax import shard_map

    bl = int(b_loc)

    def _local(x):
        return x[:, :bl, :, :]

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, "x", None, "y"),),
        out_specs=P(None, "x", None, "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, "x", None, "y")))


# ---------------------------------------------------------------------------
# 3D Row-Sharded Async Contiguous Reader & Writer (Deadlock-Free + Threaded Copy)
# ---------------------------------------------------------------------------


class AsyncContiguousH5RowPrefetcher(CollectiveIOGuard):
    """Strictly 1-q bounded POSIX ``os.pread`` background prefetcher for contiguous 3D HDF5 tensors.

    Zero MPI, zero HDF5, and zero JAX/NCCL calls execute on background threads.
    Multi-rank read errors are agreed via :func:`common.collectives.agree_io_error`
    BEFORE entering ``'y'``-axis NCCL ``all_to_all`` scatter (eliminating P0 deadlock).
    Padded host unpack (``mu_pad > mu_logical``) uses ``collectives._parallel_copy_2d``.
    Uses the process-wide shared bounded I/O pools (zero per-instance thread churn).
    """

    def __init__(
        self,
        path: str,
        dataset_name: str,
        *,
        file_offset: int,
        nq_disk: int,
        mu_logical: int,
        mu_pad: int,
        dtype,
        mesh_xy: Mesh,
        r_loc: int,
        dev_blocks: list[tuple[object, int, int, int]],
        strip_bytes: int = _DEFAULT_STRIP_BYTES,
        io_threads: int = 4,
        stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
    ) -> None:
        self._path = os.fspath(path)
        self._dataset_name = str(dataset_name)
        self._init_io_guard(
            io_path=self._path,
            io_stage_prefix=f"slab_io.contig_prefetch.{self._dataset_name}",
            collective_close=True,
        )
        self._file_offset = int(file_offset)
        self._nq_disk = int(nq_disk)
        self._mu_l = int(mu_logical)
        self._mu_p = int(mu_pad)
        self._dtype = np.dtype(dtype)
        self._itemsize = int(self._dtype.itemsize)
        self._mesh = mesh_xy
        self._r_loc = int(r_loc)
        self._dev_blocks = list(dev_blocks)
        self._strip_bytes = int(strip_bytes)
        self._io_threads = capped_stripe_workers(io_threads)
        self._stripe_bytes = max(4096, int(stripe_bytes))
        self._fd: int | None = None
        self._lane: SerialLane | None = None
        self._stripe_pool: ThreadPoolExecutor | None = None
        self._pool_ref_held: bool = False
        self._bufs: list[tuple[object, np.ndarray]] | None = None
        self._scratch: np.ndarray | None = None
        self._pending_q: int | None = None
        self._pending_fut: Future | None = None

    @classmethod
    def try_open(
        cls,
        path: str,
        dataset_name: str,
        *,
        mu_logical: int,
        mu_pad: int,
        mesh_xy: Mesh,
        dtype=np.complex128,
        strip_bytes: int = _DEFAULT_STRIP_BYTES,
        host_avail_bytes: float | None = None,
        min_face_bytes: int = 0,
        io_threads: int = 4,
        stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
        require_committed: bool = True,
        preprobed_info: dict | None = None,
    ) -> "AsyncContiguousH5RowPrefetcher | None":
        """Probe eligibility collectively and return an unopened prefetcher, or ``None``."""
        dt = np.dtype(dtype)
        mu_l = int(mu_logical)
        mu_p = int(mu_pad)
        world = max(1, int(mesh_xy.size))
        if mu_p < mu_l or not _is_native_byteorder(dt):
            return None
        one_q_bytes = float(mu_p * mu_p * dt.itemsize) / float(world)
        if int(min_face_bytes) > 0 and one_q_bytes <= float(min_face_bytes):
            return None
        layout = _device_row_blocks(mesh_xy, mu_p)
        if layout is None:
            return None
        r_loc, blocks = layout
        agreed_avail = _agree_host_avail_bytes(host_avail_bytes, mesh_xy)
        if agreed_avail is not None and agreed_avail < 1.5 * one_q_bytes:
            return None
        info = (
            preprobed_info
            if preprobed_info is not None
            else probe_contiguous_3d_dataset(
                path,
                dataset_name,
                expected_dtype=dt,
                mesh=mesh_xy,
                require_committed=require_committed,
            )
        )
        if info is None:
            return None
        sh = info["shape"]
        if len(sh) != 3 or int(sh[1]) != mu_l or int(sh[2]) != mu_l:
            return None
        return cls(
            path,
            dataset_name,
            file_offset=int(info["offset"]),
            nq_disk=int(sh[0]),
            mu_logical=mu_l,
            mu_pad=mu_p,
            dtype=dt,
            mesh_xy=mesh_xy,
            r_loc=r_loc,
            dev_blocks=blocks,
            strip_bytes=strip_bytes,
            io_threads=io_threads,
            stripe_bytes=stripe_bytes,
        )

    def __enter__(self) -> "AsyncContiguousH5RowPrefetcher":
        self._fd = _open_fd_agreed(
            self._path, os.O_RDONLY, stage=f"slab_io.row_prefetch_open.{self._dataset_name}",
        )
        open_err: BaseException | None = None
        try:
            self._bufs = [
                (dev, np.zeros((self._r_loc, self._mu_p), dtype=self._dtype))
                for dev, _, _, _ in self._dev_blocks
            ]
            if self._mu_p > self._mu_l:
                row_bytes = max(1, self._mu_l * self._itemsize)
                chunk_rows = max(1, min(self._r_loc, _DEFAULT_STRIPE_BYTES // row_bytes))
                self._scratch = np.empty((chunk_rows, self._mu_l), dtype=self._dtype)
            self._lane = SerialLane(_get_shared_io_pool)
            pool = acquire_shared_stripe_pool()
            self._pool_ref_held = True
            self._stripe_pool = pool if self._io_threads > 1 else None
        except BaseException as exc:  # noqa: BLE001
            open_err = exc
            self.record_io_error(exc)
        try:
            self.agree_io("open", extra_error=open_err)
        except BaseException:
            self._release_io_resources()
            raise
        return self

    def _read_q_into_bufs(self, q_row: int) -> None:
        from common.collectives import _parallel_copy_2d

        fd = self._fd
        bufs = self._bufs
        if fd is None or bufs is None:
            raise RuntimeError("AsyncContiguousH5RowPrefetcher is closed")
        q_i = int(q_row)
        if q_i < 0 or q_i >= self._nq_disk:
            raise IndexError(
                f"AsyncContiguousH5RowPrefetcher({self._dataset_name!r}): "
                f"q_row={q_i} out of range [0, {self._nq_disk})"
            )
        row_disk_bytes = self._mu_l * self._itemsize
        q_base_off = self._file_offset + q_i * self._mu_l * row_disk_bytes
        for (_, _, _, row_start), (_, buf) in zip(self._dev_blocks, bufs):
            valid_end = min(row_start + self._r_loc, self._mu_l)
            n_valid = max(0, valid_end - row_start)
            if n_valid == 0:
                buf.fill(0)
                continue
            off = q_base_off + row_start * row_disk_bytes
            nbytes = n_valid * row_disk_bytes
            if self._mu_p == self._mu_l:
                _dispatch_pread_parallel(
                    fd,
                    buf[:n_valid],
                    off,
                    nbytes,
                    stripe_pool=self._stripe_pool,
                    stripe_bytes=self._stripe_bytes,
                )
                if n_valid < self._r_loc:
                    buf[n_valid:, :] = 0
            else:
                scratch = self._scratch
                cr = int(scratch.shape[0])
                r_done = 0
                while r_done < n_valid:
                    nr = min(cr, n_valid - r_done)
                    _dispatch_pread_parallel(
                        fd,
                        scratch[:nr],
                        off + r_done * row_disk_bytes,
                        nr * row_disk_bytes,
                        stripe_pool=self._stripe_pool,
                        stripe_bytes=self._stripe_bytes,
                    )
                    _parallel_copy_2d(buf[r_done : r_done + nr, : self._mu_l], scratch[:nr])
                    r_done += nr
                buf[:n_valid, self._mu_l :] = 0
                if n_valid < self._r_loc:
                    buf[n_valid:, :] = 0
            # Evict clean pages after read to keep Linux page cache bounded across q = 0..nq-1.
            _dispatch_fadvise_dontneed(fd, off, nbytes)

    def _drain_pending(self, *, suppress_error: bool = False) -> BaseException | None:
        fut = self._pending_fut
        self._pending_fut = None
        self._pending_q = None
        if fut is not None:
            try:
                fut.result()
            except BaseException as exc:
                if not suppress_error:
                    return exc
            finally:
                wait([fut])
        return None

    def prefetch(self, q_row: int) -> None:
        """Schedule asynchronous POSIX read of ``q_row`` on the background lane."""
        q_i = int(q_row)
        if self._pending_fut is not None:
            if self._pending_q == q_i:
                return
            self._drain_pending(suppress_error=True)
        if self._lane is None or self._fd is None:
            raise RuntimeError("AsyncContiguousH5RowPrefetcher.prefetch called outside context")
        self._pending_q = q_i
        self._pending_fut = self._lane.submit(self._read_q_into_bufs, q_i)

    def take_to_device(self, q_row: int) -> jax.Array:
        """Await (or read) ``q_row``, agree on any I/O error, and scatter to ``P(None, 'x', 'y')``."""
        from common.collectives import (
            HostSpill,
            agree_io_error,
            device_put_process_local_cached,
            restore_from_host,
        )

        q_i = int(q_row)
        read_err: BaseException | None = None
        try:
            if self._pending_fut is not None and self._pending_q == q_i:
                read_err = self._drain_pending(suppress_error=False)
            else:
                self._drain_pending(suppress_error=True)
                self._read_q_into_bufs(q_i)
        except BaseException as exc:
            read_err = exc

        # P0 Deadlock Fix: agree across ALL ranks BEFORE entering 'y'-axis NCCL scatter!
        agree_io_error(
            read_err,
            path=self._path,
            stage=f"slab_io.contig_pread.{self._dataset_name}",
        )

        bufs = self._bufs
        if bufs is None:
            raise RuntimeError("AsyncContiguousH5RowPrefetcher is closed")
        world = int(self._mesh.size)
        row_pad_bytes = max(1, self._mu_p * self._itemsize)
        s_chunk = max(1, min(self._r_loc, self._strip_bytes // row_pad_bytes))
        strip_sh = NamedSharding(self._mesh, P(None, ("x", "y"), None))
        rep_sh = NamedSharding(self._mesh, P())
        dst = _face_zeros_1q_program(self._mesh, self._mu_p, jnp.dtype(self._dtype))()
        scatter = _contig_strip_scatter_y_program(self._mesh, s_chunk, self._r_loc)
        step = 0
        try:
            while step < self._r_loc:
                step_eff = min(step, self._r_loc - s_chunk)
                strip_shards = [
                    (dev, buf[step_eff : step_eff + s_chunk][None, :, :])
                    for dev, buf in bufs
                ]
                strip = restore_from_host(HostSpill(
                    shape=(1, world * s_chunk, self._mu_p),
                    sharding=strip_sh,
                    shards=strip_shards,
                ))
                try:
                    step_dev = device_put_process_local_cached(np.int32(step_eff), rep_sh)
                    dst = scatter(dst, strip, step_dev)
                finally:
                    if isinstance(strip, jax.Array) and not strip.is_deleted():
                        strip.delete()
                if step_eff + s_chunk >= self._r_loc:
                    break
                step = step_eff + s_chunk
            jax.block_until_ready(dst)
        except BaseException:
            if isinstance(dst, jax.Array) and not dst.is_deleted():
                dst.delete()
            raise
        return dst

    def _drain_io_workers(self) -> None:
        err = self._drain_pending(suppress_error=False)
        if err is not None:
            self.record_io_error(err)

    def _release_io_resources(self) -> None:
        self._lane = None
        self._stripe_pool = None
        if getattr(self, "_pool_ref_held", False):
            self._pool_ref_held = False
            release_shared_stripe_pool()
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                os.close(fd)
            except OSError:
                pass
        self._bufs = None
        self._scratch = None


# ---------------------------------------------------------------------------
# General N-D Contiguous Byte-Range Math + Prefetcher + Multi-Dataset Writer
# ---------------------------------------------------------------------------


def _slice_bounds(sl, extent: int) -> tuple[int, int]:
    if isinstance(sl, slice):
        start, stop, step = sl.indices(int(extent))
        if step != 1:
            raise ValueError(f"SlabIO contig requires slice step=1, got {sl!r}")
        return int(start), int(stop)
    idx = int(sl)
    return idx, idx + 1


def _nd_byte_strides(ds_shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    strides = [0] * len(ds_shape)
    acc = int(itemsize)
    for d in range(len(ds_shape) - 1, -1, -1):
        strides[d] = acc
        acc *= int(ds_shape[d])
    return tuple(strides)


def _read_nd_local_box(
    fd: int,
    buf: np.ndarray,
    *,
    file_offset: int,
    ds_shape: tuple[int, ...],
    byte_strides: tuple[int, ...],
    itemsize: int,
    box_offset: tuple[int, ...],
    valid_cnt: tuple[int, ...],
    stripe_pool: ThreadPoolExecutor | None = None,
    stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
    dontneed: bool = False,
) -> None:
    """Read an arbitrary N-D contiguous/strided hyperslab box into ``buf`` and zero pad tail."""
    ndim = len(ds_shape)
    buf_shape = tuple(int(s) for s in buf.shape)
    if any(c <= 0 for c in valid_cnt):
        buf.fill(0)
        return

    # Find the longest contiguous suffix where both disk and buffer layouts match flat memory.
    contig_from = ndim - 1
    while contig_from > 0:
        d = contig_from
        if (
            valid_cnt[d] == ds_shape[d]
            and valid_cnt[d] == buf_shape[d]
            and box_offset[d] == 0
        ):
            contig_from -= 1
        else:
            break

    full_tail = all(
        valid_cnt[d] == buf_shape[d] and valid_cnt[d] == ds_shape[d] and box_offset[d] == 0
        for d in range(contig_from + 1, ndim)
    )
    if not full_tail:
        contig_from = ndim - 1

    tail_elems = valid_cnt[contig_from] * math.prod(ds_shape[contig_from + 1 :])
    run_bytes = int(tail_elems) * int(itemsize)
    base_off = int(file_offset) + sum(
        int(box_offset[d]) * int(byte_strides[d]) for d in range(ndim)
    )

    if contig_from == 0:
        if valid_cnt[0] == buf_shape[0]:
            _dispatch_pread_parallel(
                fd, buf, base_off, run_bytes,
                stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
            )
        else:
            _dispatch_pread_parallel(
                fd, buf[: valid_cnt[0]], base_off, run_bytes,
                stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
            )
        if dontneed:
            _dispatch_fadvise_dontneed(fd, base_off, run_bytes)
    else:
        _coalesce_cap = 16 * 1024 * 1024
        if (
            contig_from == ndim - 1
            and ndim >= 2
            and valid_cnt[-2] > 1
            and run_bytes < (1 << 20)
            and int(byte_strides[-2]) <= _coalesce_cap
            and int(valid_cnt[-1]) * 8 >= int(ds_shape[-1])
        ):
            row_stride_b = int(byte_strides[-2])
            ds_cols = int(ds_shape[-1])
            c0_i = int(box_offset[-1])
            c1_i = c0_i + int(valid_cnt[-1])
            r_cnt = int(valid_cnt[-2])
            s_rows = max(1, min(r_cnt, _coalesce_cap // max(1, row_stride_b)))
            strip_buf = np.empty((s_rows, ds_cols), dtype=buf.dtype, order="C")
            outer_dims = ndim - 2
            row_base_off = (
                int(file_offset)
                + sum(int(box_offset[d]) * int(byte_strides[d]) for d in range(outer_dims))
                + int(box_offset[-2]) * row_stride_b
            )
            outer_iter = (
                itertools.product(*(range(valid_cnt[d]) for d in range(outer_dims)))
                if outer_dims > 0
                else ((),)
            )
            for outer_idx in outer_iter:
                o_off = row_base_off + sum(
                    int(outer_idx[d]) * int(byte_strides[d]) for d in range(outer_dims)
                )
                sub_2d = buf[outer_idx] if outer_dims > 0 else buf
                for i0 in range(0, r_cnt, s_rows):
                    bh = min(s_rows, r_cnt - i0)
                    st = strip_buf[:bh]
                    st_off = o_off + i0 * row_stride_b
                    st_nb = bh * row_stride_b
                    _dispatch_pread_parallel(
                        fd, st, st_off, st_nb,
                        stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
                    )
                    sub_2d[i0 : i0 + bh, : valid_cnt[-1]] = st[:, c0_i:c1_i]
                    if dontneed and c0_i == 0 and c1_i == ds_cols:
                        _dispatch_fadvise_dontneed(fd, st_off, st_nb)
        else:
            for idx in itertools.product(*(range(valid_cnt[d]) for d in range(contig_from))):
                off = base_off + sum(int(idx[d]) * int(byte_strides[d]) for d in range(contig_from))
                sub = buf[idx]
                if valid_cnt[contig_from] < buf_shape[contig_from]:
                    sub = sub[: valid_cnt[contig_from]]
                _dispatch_pread_parallel(
                    fd, sub, off, run_bytes,
                    stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
                )
                if dontneed:
                    _dispatch_fadvise_dontneed(fd, off, run_bytes)

    # Zero any padded elements outside valid_cnt.
    if any(valid_cnt[d] < buf_shape[d] for d in range(ndim)):
        for d in range(ndim):
            if valid_cnt[d] < buf_shape[d]:
                sl = [slice(None)] * ndim
                sl[d] = slice(valid_cnt[d], buf_shape[d])
                buf[tuple(sl)] = 0


def _write_nd_local_box(
    fd: int,
    buf: np.ndarray,
    *,
    file_offset: int,
    ds_shape: tuple[int, ...],
    byte_strides: tuple[int, ...],
    itemsize: int,
    box_offset: tuple[int, ...],
    valid_cnt: tuple[int, ...],
    stripe_pool: ThreadPoolExecutor | None = None,
    stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
    out_extents: list[tuple[int, int]] | None = None,
) -> tuple[int, int]:
    """Write an arbitrary N-D contiguous/strided hyperslab box from ``buf`` to disk.

    Returns ``(min_off, total_span_bytes)`` covering the written byte range.
    When ``out_extents`` is provided, appends each exact written ``(lo, hi)`` byte run
    so callers never collapse strided writes into a cross-rank bounding box.
    """
    ndim = len(ds_shape)
    buf_shape = tuple(int(s) for s in buf.shape)
    if any(c <= 0 for c in valid_cnt):
        return (0, 0)

    contig_from = ndim - 1
    while contig_from > 0:
        d = contig_from
        if (
            valid_cnt[d] == ds_shape[d]
            and valid_cnt[d] == buf_shape[d]
            and box_offset[d] == 0
        ):
            contig_from -= 1
        else:
            break

    full_tail = all(
        valid_cnt[d] == buf_shape[d] and valid_cnt[d] == ds_shape[d] and box_offset[d] == 0
        for d in range(contig_from + 1, ndim)
    )
    if not full_tail:
        contig_from = ndim - 1

    tail_elems = valid_cnt[contig_from] * math.prod(ds_shape[contig_from + 1 :])
    run_bytes = int(tail_elems) * int(itemsize)
    base_off = int(file_offset) + sum(
        int(box_offset[d]) * int(byte_strides[d]) for d in range(ndim)
    )

    if contig_from == 0:
        src = buf if valid_cnt[0] == buf_shape[0] else np.ascontiguousarray(buf[: valid_cnt[0]])
        _dispatch_pwrite_parallel(
            fd, src, base_off, run_bytes,
            stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
        )
        if out_extents is not None and run_bytes > 0:
            out_extents.append((base_off, base_off + run_bytes))
        return (base_off, run_bytes)
    last_end = base_off
    for idx in itertools.product(*(range(valid_cnt[d]) for d in range(contig_from))):
        off = base_off + sum(int(idx[d]) * int(byte_strides[d]) for d in range(contig_from))
        sub = buf[idx]
        if valid_cnt[contig_from] < buf_shape[contig_from]:
            sub = sub[: valid_cnt[contig_from]]
        if not sub.flags.c_contiguous:
            sub = np.ascontiguousarray(sub)
        _dispatch_pwrite_parallel(
            fd, sub, off, run_bytes,
            stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
        )
        end = off + run_bytes
        if out_extents is not None and run_bytes > 0:
            out_extents.append((off, end))
        if end > last_end:
            last_end = end
    return (base_off, max(0, last_end - base_off))


@dataclass(frozen=True)
class PrefetchToken:
    """Opaque handle returned by :meth:`SlabPrefetcher.submit` and consumed by :meth:`get`."""

    seq: int
    offset: tuple[int, ...]
    shape: tuple[int, ...]
    valid_shape: tuple[int, ...] | None


class SlabPrefetcher(CollectiveIOGuard):
    """Double-buffered async contiguous reader with transparent ``SlabIO.read_slab`` fallback.

    Created via :meth:`file_io.slab_io.SlabIO.open_prefetch`.
    Supports:
    - 3D ``(Q, mu, nu)`` ``P(None, 'x', 'y')`` face slabs (via ``'y'``-only strip
      scatter + threaded ``_parallel_copy_2d`` unpack for ``mu_pad > mu_logical``);
    - 4D ``(K, B, S, mu)`` ``P(None, 'x', None, 'y')`` face slabs (via ``'y'``-only
      strip scatter + ``_parallel_copy_2d`` unpack, e.g. ``psi_parent_y``);
    - General N-D rank-disjoint contiguous slabs (4D ``ZStore`` tiles & Pass-2
      batches, 5D ``DiskPoleStore`` strips/subtiles, etc.);
    - Transparent ``SlabIO.read_slab`` fallback whenever the dataset is chunked,
      compressed, filtered, non-native endian, non-contiguous, or host RAM is tight.
    Uses the process-wide shared bounded I/O pools (zero per-instance thread churn).
    """

    def __init__(
        self,
        slab_io,
        name: str,
        *,
        partition_spec: P | None = None,
        shard_shape: Sequence[int] | None = None,
        dtype=None,
        max_inflight: int = 2,
        io_threads: int = 4,
        strip_bytes: int = _DEFAULT_STRIP_BYTES,
        stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
        as_numpy: bool = False,
        host_avail_bytes: float | None = None,
        min_face_bytes: int = 0,
        allow_contig: bool = True,
        require_committed: bool = True,
        preprobed_info: dict | None = None,
        read_name: str | None = None,
    ) -> None:
        self._slab_io = slab_io
        self._path = slab_io.path
        self._mesh = slab_io.mesh
        self._name = str(name)
        self._read_name = self._name if read_name is None else str(read_name)
        self._init_io_guard(
            io_path=self._path,
            io_stage_prefix=f"slab_io.prefetch.{self._name}",
            collective_close=True,
        )
        self._partition_spec = partition_spec
        self._shard_shape = None if shard_shape is None else tuple(int(s) for s in shard_shape)
        self._req_dtype = None if dtype is None else np.dtype(dtype)
        self._max_inflight = max(1, min(2, int(max_inflight)))
        self._io_threads = capped_stripe_workers(io_threads)
        self._strip_bytes = int(strip_bytes)
        self._stripe_bytes = max(4096, int(stripe_bytes))
        self._as_numpy = bool(as_numpy)
        self._is_cpu = any(getattr(d, "platform", "cpu") == "cpu" for d in self._mesh.local_devices)

        self._mode: str = "fallback"  # "row3d" | "face4d" | "nd" | "fallback"
        self._allow_contig: bool = bool(allow_contig)
        self._size_skipped_contig: bool = False
        self._fallback_recorded: bool = False
        self._row3d_pf: AsyncContiguousH5RowPrefetcher | None = None
        self._face4d_cfg: tuple | None = None
        self._face4d_bufs: list[tuple[object, np.ndarray]] | None = None
        self._face4d_scratch: np.ndarray | None = None
        self._face4d_pending_k: int | None = None
        self._face4d_pending_fut: Future | None = None
        self._info: dict | None = None
        self._ds_shape: tuple[int, ...] = ()
        self._ds_dtype: np.dtype | None = None
        self._byte_strides: tuple[int, ...] = ()
        self._fd: int | None = None
        self._lane: SerialLane | None = None
        self._stripe_pool: ThreadPoolExecutor | None = None
        self._pool_ref_held: bool = False
        self._buf_slots: list[list[tuple[object, np.ndarray]]] | None = None
        self._slot_shape: tuple[int, ...] | None = None
        self._active_slot: int = 0
        self._pending: dict[int, tuple[int, object, tuple[int, ...], NamedSharding | None, list]] = {}
        self._fallback_reqs: dict[int, PrefetchToken] = {}
        self._seq: int = 0
        self._opened: bool = False
        self.prefetched_count: int = 0
        self.served_from_prefetch: int = 0

        if allow_contig:
            self._probe_and_select(
                host_avail_bytes=host_avail_bytes,
                min_face_bytes=min_face_bytes,
                require_committed=require_committed,
                preprobed_info=preprobed_info,
            )
            if self._mode == "fallback" and not self._size_skipped_contig:
                self._fallback_recorded = True
                record_io_health("contig_read_fallbacks")

    @property
    def _closed(self) -> bool:
        return self._io_closed

    @_closed.setter
    def _closed(self, value: bool) -> None:
        self._io_closed = bool(value)

    @property
    def is_contig(self) -> bool:
        """True when pure-POSIX contiguous async prefetch is active (False on PHDF5 fallback)."""
        return self._mode in ("row3d", "face4d", "nd")

    @property
    def _fd_live(self) -> int | None:
        if self._row3d_pf is not None:
            return self._row3d_pf._fd
        return self._fd

    @property
    def tiles_served_from_prefetch(self) -> int:
        return self.served_from_prefetch

    @property
    def batches_served_from_prefetch(self) -> int:
        return self.served_from_prefetch

    def _probe_and_select(
        self,
        *,
        host_avail_bytes: float | None,
        min_face_bytes: int,
        require_committed: bool,
        preprobed_info: dict | None,
    ) -> None:
        # Collectively agree host_avail_bytes ONCE up front so ranks can NEVER split POSIX vs PHDF5.
        agreed_avail = _agree_host_avail_bytes(host_avail_bytes, self._mesh)
        info = (
            preprobed_info
            if preprobed_info is not None
            else probe_contiguous_dataset(
                self._path,
                self._name,
                expected_dtype=self._req_dtype,
                mesh=self._mesh,
                require_committed=require_committed,
            )
        )
        if info is None:
            return
        ds_shape = tuple(int(s) for s in info["shape"])
        ds_dtype = np.dtype(info["dtype"])
        if not _is_native_byteorder(ds_dtype):
            return
        if self._req_dtype is not None and self._req_dtype != ds_dtype:
            return

        # Case 1: 3D (Q, mu, nu) P(None, 'x', 'y') face-sharded tensor (V_qmunu / W0_qmunu)
        spec_tuple = tuple(self._partition_spec) if self._partition_spec is not None else ()
        if (
            not self._as_numpy
            and len(ds_shape) == 3
            and ds_shape[1] == ds_shape[2]
            and spec_tuple == (None, "x", "y")
        ):
            mu_l = int(ds_shape[1])
            mu_p = (
                int(self._shard_shape[1])
                if (self._shard_shape is not None and len(self._shard_shape) == 3)
                else mu_l
            )
            pf3 = AsyncContiguousH5RowPrefetcher.try_open(
                self._path,
                self._name,
                mu_logical=mu_l,
                mu_pad=mu_p,
                mesh_xy=self._mesh,
                dtype=ds_dtype,
                strip_bytes=self._strip_bytes,
                host_avail_bytes=agreed_avail,
                min_face_bytes=min_face_bytes,
                io_threads=self._io_threads,
                stripe_bytes=self._stripe_bytes,
                require_committed=require_committed,
                preprobed_info=info,
            )
            if pf3 is not None:
                self._row3d_pf = pf3
                self._info = info
                self._ds_shape = ds_shape
                self._ds_dtype = ds_dtype
                self._mode = "row3d"
                return
            if int(min_face_bytes) > 0:
                one_q_bytes = float(mu_p * mu_p * int(ds_dtype.itemsize)) / float(max(1, int(self._mesh.size)))
                if one_q_bytes <= float(min_face_bytes):
                    self._size_skipped_contig = True
            return

        # Case 1b: 4D (K, B, S, mu) P(None, 'x', None, 'y') face-sharded tensor (e.g. psi_parent_y)
        if (
            not self._as_numpy
            and len(ds_shape) == 4
            and spec_tuple == (None, "x", None, "y")
            and self._shard_shape is not None
            and len(self._shard_shape) == 4
            and int(self._shard_shape[0]) == 1
        ):
            b_l, s_l, mu_l = int(ds_shape[1]), int(ds_shape[2]), int(ds_shape[3])
            b_p, s_p, mu_p = (
                int(self._shard_shape[1]),
                int(self._shard_shape[2]),
                int(self._shard_shape[3]),
            )
            py = int(self._mesh.shape["y"])
            world = max(1, int(self._mesh.size))
            layout4 = _device_4d_band_blocks(self._mesh, b_p)
            if (
                layout4 is not None
                and s_p == s_l
                and b_p >= b_l
                and mu_p >= mu_l
                and py > 0
                and mu_p % py == 0
            ):
                one_k_bytes = float(b_p * s_l * mu_p * int(ds_dtype.itemsize)) / float(world)
                if int(min_face_bytes) > 0 and one_k_bytes <= float(min_face_bytes):
                    self._size_skipped_contig = True
                elif agreed_avail is None or agreed_avail >= 1.5 * one_k_bytes:
                    b_loc, r_loc, dev_blocks = layout4
                    self._face4d_cfg = (b_loc, r_loc, dev_blocks, b_p, s_l, mu_l, mu_p)
                    self._info = info
                    self._ds_shape = ds_shape
                    self._ds_dtype = ds_dtype
                    self._byte_strides = _nd_byte_strides(ds_shape, int(ds_dtype.itemsize))
                    self._mode = "face4d"
                    return
            return

        # Case 2: General N-D rank-disjoint contiguous slab (ZStore 4D, DiskPoleStore 5D, etc.)
        if self._shard_shape is not None and len(self._shard_shape) == len(ds_shape):
            sharding = NamedSharding(
                self._mesh,
                P() if self._partition_spec is None else self._partition_spec,
            )
            try:
                idx_map = sharding.devices_indices_map(self._shard_shape)
                per_proc_bytes = 0
                for dev in self._mesh.local_devices:
                    sl = idx_map[dev]
                    loc_sh = tuple(
                        _slice_bounds(sl[d], self._shard_shape[d])[1]
                        - _slice_bounds(sl[d], self._shard_shape[d])[0]
                        for d in range(len(ds_shape))
                    )
                    per_proc_bytes += math.prod(loc_sh) * int(ds_dtype.itemsize)
            except (ValueError, TypeError, KeyError, IndexError):
                return
            if per_proc_bytes <= 0:
                return
            if agreed_avail is not None:
                need_mult = 2.5 if self._max_inflight >= 2 else 1.5
                if agreed_avail < need_mult * float(per_proc_bytes):
                    return
            self._info = info
            self._ds_shape = ds_shape
            self._ds_dtype = ds_dtype
            self._byte_strides = _nd_byte_strides(ds_shape, int(ds_dtype.itemsize))
            self._mode = "nd"
            return

        # General N-D without fixed shard_shape (allocates on first submit)
        if agreed_avail is None or agreed_avail > 0.0:
            self._info = info
            self._ds_shape = ds_shape
            self._ds_dtype = ds_dtype
            self._byte_strides = _nd_byte_strides(ds_shape, int(ds_dtype.itemsize))
            self._mode = "nd"

    def detach_slab_io(self) -> None:
        """Detach a pure-POSIX read-only prefetcher from its parent ``SlabIO``.

        Allows callers (e.g. ``DiskVStaticSource.open_session``) to close the
        idle collective read-only PHDF5 handle immediately once pure-POSIX
        prefetch is confirmed, without ``SlabIO.close()`` tearing down this
        prefetcher's POSIX engine or forcing a fallback onto the closed handle.
        """
        if self._closed:
            raise RuntimeError(
                f"SlabPrefetcher({self._path!r}, {self._name!r}): cannot detach closed prefetcher"
            )
        if not self.is_contig:
            raise RuntimeError(
                f"SlabPrefetcher({self._path!r}, {self._name!r}): "
                "detach_slab_io requires contiguous POSIX mode"
            )
        sio = self._slab_io
        if sio is not None:
            if getattr(sio, "mode", "r") != "r":
                raise RuntimeError(
                    f"SlabPrefetcher({self._path!r}, {self._name!r}): "
                    "detach_slab_io is only valid for mode='r'"
                )
            reg = getattr(sio, "_contig_prefetchers", None)
            if reg is not None:
                reg.discard(self)
            self._slab_io = None

    def __enter__(self) -> "SlabPrefetcher":
        if self._closed:
            raise RuntimeError(
                f"SlabPrefetcher({self._path!r}, {self._name!r}): cannot enter closed prefetcher"
            )
        if self._opened:
            return self
        self._opened = True
        if self._mode == "row3d" and self._row3d_pf is not None:
            try:
                self._row3d_pf.__enter__()
            except BaseException:
                self._opened = False
                raise
            return self
        if self._mode == "face4d" and self._face4d_cfg is not None:
            b_loc, r_loc, dev_blocks, _b_p, s_l, mu_l, mu_p = self._face4d_cfg
            try:
                self._fd = _open_fd_agreed(
                    self._path, os.O_RDONLY, stage=f"slab_io.prefetch_open.{self._name}",
                )
            except BaseException:
                self._opened = False
                raise
            open_err: BaseException | None = None
            try:
                self._face4d_bufs = [
                    (dev, np.zeros((r_loc, s_l, mu_p), dtype=self._ds_dtype, order="C"))
                    for dev, _, _, _, _, _ in dev_blocks
                ]
                if mu_p > mu_l:
                    band_bytes = max(1, s_l * mu_l * int(self._ds_dtype.itemsize))
                    chunk_b = max(1, min(r_loc, _DEFAULT_STRIPE_BYTES // band_bytes))
                    self._face4d_scratch = np.empty(
                        (chunk_b, s_l, mu_l), dtype=self._ds_dtype, order="C",
                    )
                self._lane = SerialLane(_get_shared_io_pool)
                pool = acquire_shared_stripe_pool()
                self._pool_ref_held = True
                self._stripe_pool = pool if self._io_threads > 1 else None
            except BaseException as exc:  # noqa: BLE001
                open_err = exc
                self.record_io_error(exc)
            try:
                self.agree_io("open", extra_error=open_err)
            except BaseException:
                self._opened = False
                self._release_io_resources()
                raise
            return self
        if self._mode == "nd":
            try:
                self._fd = _open_fd_agreed(
                    self._path, os.O_RDONLY, stage=f"slab_io.prefetch_open.{self._name}",
                )
            except BaseException:
                self._opened = False
                raise
            open_err_nd: BaseException | None = None
            try:
                self._lane = SerialLane(_get_shared_io_pool)
                pool = acquire_shared_stripe_pool()
                self._pool_ref_held = True
                self._stripe_pool = pool if self._io_threads > 1 else None
            except BaseException as exc:  # noqa: BLE001
                open_err_nd = exc
                self.record_io_error(exc)
            try:
                self.agree_io("open", extra_error=open_err_nd)
            except BaseException:
                self._opened = False
                self._release_io_resources()
                raise
        return self

    def _read_k_4d_into_bufs(self, k_idx: int) -> None:
        from common.collectives import _parallel_copy_2d

        fd = self._fd
        bufs = self._face4d_bufs
        cfg = self._face4d_cfg
        if fd is None or bufs is None or cfg is None or self._info is None or self._ds_dtype is None:
            raise RuntimeError("SlabPrefetcher(face4d) is closed")
        k_i = int(k_idx)
        nk_disk = int(self._ds_shape[0])
        if k_i < 0 or k_i >= nk_disk:
            raise IndexError(f"SlabPrefetcher({self._name!r}): k={k_i} out of range [0, {nk_disk})")
        _, r_loc, dev_blocks, _, s_l, mu_l, mu_p = cfg
        b_l = int(self._ds_shape[1])
        itemsize = int(self._ds_dtype.itemsize)
        band_disk_bytes = s_l * mu_l * itemsize
        k_base_off = int(self._info["offset"]) + k_i * int(self._byte_strides[0])
        for (_, _, _, _, glob_b0, loc_take), (_, buf) in zip(dev_blocks, bufs):
            valid_end = min(glob_b0 + loc_take, b_l)
            n_valid = max(0, valid_end - glob_b0)
            if n_valid == 0:
                buf.fill(0)
                continue
            off = k_base_off + glob_b0 * band_disk_bytes
            nbytes = n_valid * band_disk_bytes
            if mu_p == mu_l:
                _dispatch_pread_parallel(
                    fd,
                    buf[:n_valid],
                    off,
                    nbytes,
                    stripe_pool=self._stripe_pool,
                    stripe_bytes=self._stripe_bytes,
                )
                if n_valid < r_loc:
                    buf[n_valid:] = 0
            else:
                scratch = self._face4d_scratch
                cb = int(scratch.shape[0])
                b_done = 0
                while b_done < n_valid:
                    nb = min(cb, n_valid - b_done)
                    _dispatch_pread_parallel(
                        fd,
                        scratch[:nb],
                        off + b_done * band_disk_bytes,
                        nb * band_disk_bytes,
                        stripe_pool=self._stripe_pool,
                        stripe_bytes=self._stripe_bytes,
                    )
                    _parallel_copy_2d(
                        buf[b_done : b_done + nb, :, :mu_l].reshape(nb * s_l, mu_l),
                        scratch[:nb].reshape(nb * s_l, mu_l),
                    )
                    b_done += nb
                buf[:n_valid, :, mu_l:] = 0
                if n_valid < r_loc:
                    buf[n_valid:] = 0
            _dispatch_fadvise_dontneed(fd, off, nbytes)

    def _drain_face4d_pending(self, *, suppress_error: bool = False) -> BaseException | None:
        fut = self._face4d_pending_fut
        self._face4d_pending_fut = None
        self._face4d_pending_k = None
        if fut is not None:
            try:
                fut.result()
            except BaseException as exc:
                if not suppress_error:
                    return exc
            finally:
                wait([fut])
        return None

    def _take_4d_to_device(self, k_idx: int) -> jax.Array:
        from common.collectives import (
            HostSpill,
            agree_io_error,
            device_put_process_local_cached,
            restore_from_host,
        )

        k_i = int(k_idx)
        read_err: BaseException | None = None
        try:
            if self._face4d_pending_fut is not None and self._face4d_pending_k == k_i:
                read_err = self._drain_face4d_pending(suppress_error=False)
            else:
                self._drain_face4d_pending(suppress_error=True)
                self._read_k_4d_into_bufs(k_i)
        except BaseException as exc:
            read_err = exc

        agree_io_error(
            read_err,
            path=self._path,
            stage=f"slab_io.contig_pread4d.{self._name}",
        )

        bufs = self._face4d_bufs
        cfg = self._face4d_cfg
        if bufs is None or cfg is None or self._ds_dtype is None:
            raise RuntimeError("SlabPrefetcher(face4d) is closed")
        b_loc, r_loc, _, _, s_l, _, mu_p = cfg
        px = int(self._mesh.shape["x"])
        py = int(self._mesh.shape["y"])
        world = int(self._mesh.size)
        band_pad_bytes = max(1, s_l * mu_p * int(self._ds_dtype.itemsize))
        s_chunk = max(1, min(r_loc, self._strip_bytes // band_pad_bytes))
        strip_sh = NamedSharding(self._mesh, P(None, ("x", "y"), None, None))
        rep_sh = NamedSharding(self._mesh, P())
        nb_pad_alloc = px * py * r_loc
        dst = _face4d_zeros_program(
            self._mesh, 1, nb_pad_alloc, s_l, mu_p, self._ds_dtype.str,
        )()
        scatter = _contig_strip_scatter_y_4d_program(self._mesh, s_chunk, r_loc)
        k_zero = device_put_process_local_cached(np.int32(0), rep_sh)
        step = 0
        try:
            while step < r_loc:
                step_eff = min(step, r_loc - s_chunk)
                strip_shards = [
                    (dev, buf[step_eff : step_eff + s_chunk][None, :, :, :])
                    for dev, buf in bufs
                ]
                strip = restore_from_host(HostSpill(
                    shape=(1, world * s_chunk, s_l, mu_p),
                    sharding=strip_sh,
                    shards=strip_shards,
                ))
                try:
                    step_dev = device_put_process_local_cached(np.int32(step_eff), rep_sh)
                    dst = scatter(dst, strip, k_zero, step_dev)
                finally:
                    if isinstance(strip, jax.Array) and not strip.is_deleted():
                        strip.delete()
                if step_eff + s_chunk >= r_loc:
                    break
                step = step_eff + s_chunk
            if py * r_loc > b_loc:
                trimmed = _trim_4d_band_axis_program(self._mesh, b_loc)(dst)
                if isinstance(dst, jax.Array) and not dst.is_deleted():
                    dst.delete()
                dst = trimmed
            jax.block_until_ready(dst)
        except BaseException:
            if isinstance(dst, jax.Array) and not dst.is_deleted():
                dst.delete()
            raise
        return dst

    def _nd_dev_plans(
        self,
        shape: tuple[int, ...],
        sharding: NamedSharding,
    ) -> list[tuple[object, tuple[tuple[int, int], ...], tuple[int, ...]]]:
        idx_map = sharding.devices_indices_map(shape)
        dev_plans = []
        for dev in self._mesh.local_devices:
            sl = idx_map[dev]
            bounds = tuple(_slice_bounds(sl[d], shape[d]) for d in range(len(shape)))
            loc_sh = tuple(hi - lo for lo, hi in bounds)
            dev_plans.append((dev, bounds, loc_sh))
        return dev_plans

    def _ensure_nd_slots(
        self,
        shape: tuple[int, ...],
        sharding: NamedSharding,
    ) -> tuple[list[tuple[object, tuple[tuple[int, int], ...], tuple[int, ...]]], list[list[tuple[object, np.ndarray]]]]:
        dev_plans = self._nd_dev_plans(shape, sharding)
        if self._buf_slots is None or self._slot_shape != shape:
            if self._pending:
                wait([old_fut for _, old_fut, _, _, _ in list(self._pending.values())])
            n_slots = self._max_inflight
            self._buf_slots = [
                [(dev, np.empty(loc_sh, dtype=self._ds_dtype, order="C")) for dev, _, loc_sh in dev_plans]
                for _ in range(n_slots)
            ]
            self._slot_shape = shape
        return dev_plans, self._buf_slots

    def _nd_read_into_slot(
        self,
        slot_bufs: list[tuple[object, np.ndarray]],
        dev_plans,
        offset: tuple[int, ...],
        shape: tuple[int, ...],
        valid_shape: tuple[int, ...] | None,
    ) -> None:
        fd = self._fd
        if fd is None or self._info is None or self._ds_dtype is None:
            raise RuntimeError("SlabPrefetcher is closed")
        bufs = slot_bufs
        vshape = shape if valid_shape is None else valid_shape
        file_off = int(self._info["offset"])
        itemsize = int(self._ds_dtype.itemsize)
        for (_, bounds, _), (_, buf) in zip(dev_plans, bufs):
            box_off = tuple(int(offset[d]) + int(bounds[d][0]) for d in range(len(self._ds_shape)))
            vcnt = tuple(
                max(
                    0,
                    min(
                        int(bounds[d][1]),
                        int(vshape[d]),
                        int(self._ds_shape[d]) - int(offset[d]),
                    )
                    - int(bounds[d][0]),
                )
                for d in range(len(self._ds_shape))
            )
            _read_nd_local_box(
                fd,
                buf,
                file_offset=file_off,
                ds_shape=self._ds_shape,
                byte_strides=self._byte_strides,
                itemsize=itemsize,
                box_offset=box_off,
                valid_cnt=vcnt,
                stripe_pool=self._stripe_pool,
                stripe_bytes=self._stripe_bytes,
                dontneed=True,
            )

    def submit(
        self,
        offset: Sequence[int],
        shape: Sequence[int] | None = None,
        *,
        valid_shape: Sequence[int] | None = None,
    ) -> PrefetchToken:
        """Schedule asynchronous prefetch of the slab at ``(offset, shape)``."""
        if self._closed:
            raise RuntimeError("SlabPrefetcher.submit called on closed prefetcher")
        if not self._opened:
            self.__enter__()
        off_t = tuple(int(x) for x in offset)
        if shape is None:
            if self._shard_shape is None:
                raise ValueError("SlabPrefetcher.submit requires shape when shard_shape was not set")
            sh_t = self._shard_shape
        else:
            sh_t = tuple(int(x) for x in shape)
        v_t = None if valid_shape is None else tuple(int(x) for x in valid_shape)
        self._seq += 1
        tok = PrefetchToken(seq=self._seq, offset=off_t, shape=sh_t, valid_shape=v_t)

        if self._mode == "row3d" and self._row3d_pf is not None:
            self._row3d_pf.prefetch(int(off_t[0]))
            self.prefetched_count += 1
            return tok

        if self._mode == "face4d":
            if self._lane is None or self._fd is None:
                raise RuntimeError("SlabPrefetcher(face4d) lane closed")
            k_i = int(off_t[0])
            if self._face4d_pending_fut is not None:
                if self._face4d_pending_k == k_i:
                    return tok
                self._drain_face4d_pending(suppress_error=True)
            self._face4d_pending_k = k_i
            self._face4d_pending_fut = self._lane.submit(self._read_k_4d_into_bufs, k_i)
            self.prefetched_count += 1
            return tok

        if self._mode == "nd":
            if self._lane is None or self._fd is None:
                raise RuntimeError("SlabPrefetcher lane closed")
            while len(self._pending) >= self._max_inflight:
                oldest_seq = next(iter(self._pending))
                _, old_fut, _, _, _ = self._pending.pop(oldest_seq)
                try:
                    old_fut.result()
                except BaseException:
                    pass
                finally:
                    wait([old_fut])
            spec = P() if self._partition_spec is None else self._partition_spec
            sharding = NamedSharding(self._mesh, spec)
            dev_plans, buf_slots = self._ensure_nd_slots(sh_t, sharding)
            used_slots = {s for s, _, _, _, _ in self._pending.values()}
            slot_idx = (1 - self._active_slot) if self._max_inflight >= 2 else 0
            if slot_idx in used_slots:
                for cand in range(self._max_inflight):
                    if cand not in used_slots:
                        slot_idx = cand
                        break
            slot_bufs = buf_slots[slot_idx]
            fut = self._lane.submit(
                self._nd_read_into_slot, slot_bufs, dev_plans, off_t, sh_t, v_t,
            )
            self._pending[tok.seq] = (slot_idx, fut, sh_t, sharding, slot_bufs)
            self.prefetched_count += 1
            return tok

        # Fallback mode: record request; executed cleanly in get() via SlabIO.read_slab.
        self._fallback_reqs[tok.seq] = tok
        return tok

    def get(self, token: PrefetchToken):
        """Return the prefetched slab for ``token`` (blocking only for ``token``)."""
        from common.collectives import HostSpill, agree_io_error, restore_from_host

        if self._mode == "row3d" and self._row3d_pf is not None:
            out = self._row3d_pf.take_to_device(int(token.offset[0]))
            self.served_from_prefetch += 1
            return out

        if self._mode == "face4d":
            out = self._take_4d_to_device(int(token.offset[0]))
            self.served_from_prefetch += 1
            return out

        if self._mode == "nd":
            pending = self._pending.pop(token.seq, None)
            read_err: BaseException | None = None
            slot_bufs = None
            sh_t = token.shape
            spec = P() if self._partition_spec is None else self._partition_spec
            sharding = NamedSharding(self._mesh, spec)
            try:
                if pending is not None:
                    slot_idx, fut, sh_t, sharding, slot_bufs = pending
                    try:
                        fut.result()
                    finally:
                        wait([fut])
                    self._active_slot = slot_idx
                    self.served_from_prefetch += 1
                else:
                    dev_plans = self._nd_dev_plans(sh_t, sharding)
                    if self._fd is None or self._info is None or self._ds_dtype is None:
                        raise RuntimeError("SlabPrefetcher is closed")
                    miss_bufs = [
                        (dev, np.empty(loc_sh, dtype=self._ds_dtype, order="C"))
                        for dev, _, loc_sh in dev_plans
                    ]
                    vshape = sh_t if token.valid_shape is None else token.valid_shape
                    file_off = int(self._info["offset"])
                    itemsize = int(self._ds_dtype.itemsize)
                    for (_, bounds, _), (_, buf) in zip(dev_plans, miss_bufs):
                        box_off = tuple(int(token.offset[d]) + int(bounds[d][0]) for d in range(len(self._ds_shape)))
                        vcnt = tuple(
                            max(
                                0,
                                min(
                                    int(bounds[d][1]),
                                    int(vshape[d]),
                                    int(self._ds_shape[d]) - int(token.offset[d]),
                                )
                                - int(bounds[d][0]),
                            )
                            for d in range(len(self._ds_shape))
                        )
                        _read_nd_local_box(
                            self._fd,
                            buf,
                            file_offset=file_off,
                            ds_shape=self._ds_shape,
                            byte_strides=self._byte_strides,
                            itemsize=itemsize,
                            box_offset=box_off,
                            valid_cnt=vcnt,
                            stripe_pool=self._stripe_pool,
                            stripe_bytes=self._stripe_bytes,
                            dontneed=True,
                        )
                    slot_bufs = miss_bufs
            except BaseException as exc:
                read_err = exc

            agree_io_error(
                read_err,
                path=self._path,
                stage=f"slab_io.contig_read.{self._name}",
            )
            if slot_bufs is None:
                raise RuntimeError("SlabPrefetcher is closed")
            if self._as_numpy:
                if len(slot_bufs) == 1:
                    return slot_bufs[0][1].copy()
                return {dev: buf.copy() for dev, buf in slot_bufs}
            if self._is_cpu:
                shards = [(dev, buf.copy()) for dev, buf in slot_bufs]
            else:
                shards = list(slot_bufs)
            return restore_from_host(
                HostSpill(shape=sh_t, sharding=sharding, shards=shards),
                consume=True,
            )

        # Transparent SlabIO.read_slab fallback (chunked / compressed / tight RAM).
        if (
            getattr(self, "_allow_contig", False)
            and not getattr(self, "_size_skipped_contig", False)
            and not getattr(self, "_fallback_recorded", False)
        ):
            self._fallback_recorded = True
            record_io_health("contig_read_fallbacks")
        req = self._fallback_reqs.pop(token.seq, token)
        spec_t = tuple(self._partition_spec) if self._partition_spec is not None else ()
        if (
            not self._as_numpy
            and len(req.shape) == 3
            and int(req.shape[0]) == 1
            and int(req.shape[1]) == int(req.shape[2])
            and spec_t == (None, "x", "y")
        ):
            mu_p = int(req.shape[1])
            mu_l = int(req.valid_shape[1]) if (req.valid_shape is not None and len(req.valid_shape) == 3) else mu_p
            dt = self._req_dtype if self._req_dtype is not None else np.complex128
            return _read_1q_face_strip_fallback(
                self._slab_io,
                self._read_name,
                int(req.offset[0]),
                mu_l,
                mu_p,
                self._mesh,
                dtype=dt,
                strip_bytes=self._strip_bytes,
            )
        return self._slab_io.read_slab(
            self._read_name,
            shape=req.shape,
            dtype=self._req_dtype,
            offset=req.offset,
            valid_shape=req.valid_shape,
            mesh=self._mesh,
            partition_spec=self._partition_spec,
            as_numpy=self._as_numpy,
        )

    def _drain_io_workers(self) -> None:
        if self._row3d_pf is not None:
            pf3 = self._row3d_pf
            self._row3d_pf = None
            try:
                pf3.close(agree=False)
            except BaseException as exc:  # noqa: BLE001
                self.record_io_error(exc)
        f4_err = self._drain_face4d_pending(suppress_error=False)
        if f4_err is not None:
            self.record_io_error(f4_err)
        pending = list(self._pending.values())
        self._pending.clear()
        for _, fut, _, _, _ in pending:
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                self.record_io_error(exc)
            finally:
                wait([fut])

    def _release_io_resources(self) -> None:
        reg = getattr(self._slab_io, "_contig_prefetchers", None)
        if reg is not None:
            reg.discard(self)
        if self._row3d_pf is not None:
            pf3 = self._row3d_pf
            self._row3d_pf = None
            pf3.close(suppress_error=True, agree=False)
        self._fallback_reqs.clear()
        self._lane = None
        self._stripe_pool = None
        if getattr(self, "_pool_ref_held", False):
            self._pool_ref_held = False
            release_shared_stripe_pool()
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                os.close(fd)
            except OSError:
                pass
        self._buf_slots = None
        self._face4d_bufs = None
        self._face4d_scratch = None


class SlabContigHandle(CollectiveIOGuard):
    """Rank-local contiguous N-D POSIX handle for zero-GPU-bounce NumPy block reads/writes.

    Owned and created exclusively by :meth:`file_io.slab_io.SlabIO.open_contig_local`.
    Inherits :class:`CollectiveIOGuard` for explicit trailing page-cache eviction /
    ``dontneed`` hygiene, dirty-extent flushing before rank-0 ``fsync()``, and
    deadlock-free collective ``agree_io_error`` on ``close()``.
    """

    def __init__(
        self,
        path: str,
        *,
        mode: str,
        dataset_infos: dict[str, dict],
        mesh: Mesh,
        group: str = "",
    ) -> None:
        self.path = os.fspath(path)
        self.mode = str(mode)
        self.mesh = mesh
        self._group = str(group or "").strip("/")
        self._init_io_guard(
            io_path=self.path,
            io_stage_prefix="slab_io.contig_handle",
            collective_close=True,
        )
        self._infos: dict[str, tuple[int, tuple[int, ...], np.dtype, tuple[int, ...]]] = {}
        for name, info in dataset_infos.items():
            sh = tuple(int(s) for s in info["shape"])
            dt = np.dtype(info["dtype"])
            self._infos[str(name)] = (
                int(info["offset"]),
                sh,
                dt,
                _nd_byte_strides(sh, int(dt.itemsize)),
            )
        self._trailing_lock = threading.Lock()
        self._unevicted_extents: list[tuple[int, int]] = []
        self._unevicted_bytes: int = 0
        self._unflushed_extents: list[tuple[int, int]] = []
        flags = os.O_RDONLY if self.mode == "r" else os.O_RDWR
        self._fd: int | None = _open_fd_agreed(
            self.path, flags, stage="slab_io.contig_handle_open",
        )

    @property
    def offsets(self) -> dict[str, int]:
        return {k: v[0] for k, v in self._infos.items()}

    def _resolve_name(self, name: str) -> str:
        s = str(name)
        if s in self._infos or not self._group:
            return s
        clean = s.strip("/")
        cand = f"{self._group}/{clean}" if clean else self._group
        return cand if cand in self._infos else s

    def _record_written_extent(self, fd: int, off: int, nbytes: int, *, evict: bool = True) -> None:
        nb = int(nbytes)
        if nb <= 0:
            return
        lo_i = int(off)
        hi_i = lo_i + nb
        sync_file_range_kick(fd, lo_i, nb)
        do_evict = bool(evict) and _should_evict_page_cache()
        cap = int(_UNEVICTED_DIRTY_CAP_BYTES)
        evict_list: list[tuple[int, int]] = []
        flush_only_list: list[tuple[int, int]] = []
        with self._trailing_lock:
            if not evict:
                next_unflushed = _append_extent(self._unflushed_extents, lo_i, hi_i)
                if len(next_unflushed) > _MAX_TRACKED_EXTENTS:
                    cut_f = len(next_unflushed) - _MAX_TRACKED_EXTENTS + (_MAX_TRACKED_EXTENTS // 2)
                    flush_only_list = next_unflushed[:cut_f]
                    self._unflushed_extents = next_unflushed[cut_f:]
                else:
                    self._unflushed_extents = next_unflushed
            else:
                prev_extents = self._unevicted_extents
                new_bytes = self._unevicted_bytes + nb
                if do_evict and nb < cap:
                    evict_list = prev_extents
                    self._unevicted_extents = [(lo_i, hi_i)]
                    self._unevicted_bytes = nb
                    rem_unflushed = (
                        [
                            (u_lo, u_hi)
                            for u_lo, u_hi in self._unflushed_extents
                            if not any(e_lo <= u_lo and u_hi <= e_hi for e_lo, e_hi in evict_list)
                        ]
                        if evict_list else list(self._unflushed_extents)
                    )
                    next_unflushed = _append_extent(rem_unflushed, lo_i, hi_i)
                elif do_evict or new_bytes >= cap:
                    evict_list = _append_extent(prev_extents, lo_i, hi_i)
                    self._unevicted_extents = []
                    self._unevicted_bytes = 0
                    next_unflushed = [
                        (u_lo, u_hi)
                        for u_lo, u_hi in self._unflushed_extents
                        if not any(e_lo <= u_lo and u_hi <= e_hi for e_lo, e_hi in evict_list)
                    ]
                else:
                    next_unevicted = _append_extent(prev_extents, lo_i, hi_i)
                    if len(next_unevicted) > _MAX_TRACKED_EXTENTS:
                        cut = len(next_unevicted) - _MAX_TRACKED_EXTENTS + (_MAX_TRACKED_EXTENTS // 2)
                        evict_list = next_unevicted[:cut]
                        self._unevicted_extents = next_unevicted[cut:]
                        self._unevicted_bytes = sum(h - l for l, h in self._unevicted_extents)
                    else:
                        self._unevicted_extents = next_unevicted
                        self._unevicted_bytes = new_bytes
                    next_unflushed = _append_extent(self._unflushed_extents, lo_i, hi_i)
                    if evict_list:
                        next_unflushed = [
                            (u_lo, u_hi)
                            for u_lo, u_hi in next_unflushed
                            if not any(e_lo <= u_lo and u_hi <= e_hi for e_lo, e_hi in evict_list)
                        ]
                if len(next_unflushed) > _MAX_TRACKED_EXTENTS:
                    cut_f = len(next_unflushed) - _MAX_TRACKED_EXTENTS + (_MAX_TRACKED_EXTENTS // 2)
                    flush_only_list = next_unflushed[:cut_f]
                    self._unflushed_extents = next_unflushed[cut_f:]
                else:
                    self._unflushed_extents = next_unflushed
        for ev_lo, ev_hi in evict_list:
            if ev_hi > ev_lo:
                evict_written_range(fd, ev_lo, ev_hi - ev_lo)
        for fl_lo, fl_hi in flush_only_list:
            if fl_hi > fl_lo:
                sync_file_range_flush(fd, fl_lo, fl_hi - fl_lo)

    def _record_written_extents(
        self, fd: int, extents: Sequence[tuple[int, int]], *, evict: bool = True,
    ) -> None:
        for lo_i, hi_i in _coalesce_extents(list(extents)):
            if hi_i > lo_i:
                self._record_written_extent(fd, lo_i, hi_i - lo_i, evict=evict)

    def read_block(
        self,
        name: str,
        offset: Sequence[int],
        shape: Sequence[int],
        *,
        stripe_pool: ThreadPoolExecutor | None = None,
        dontneed: bool = False,
    ) -> np.ndarray:
        """Read a contiguous/strided N-D block at ``offset`` of ``shape`` as a C-contiguous ndarray."""
        if self._fd is None:
            raise RuntimeError("SlabContigHandle is closed")
        file_off, ds_sh, dt, strides = self._infos[self._resolve_name(name)]
        req_sh = tuple(int(s) for s in shape)
        off_t = tuple(int(o) for o in offset)
        ndim = len(ds_sh)
        if len(req_sh) < ndim:
            full_sh = (1,) * (ndim - len(req_sh)) + req_sh
        else:
            full_sh = req_sh
        out = np.empty(full_sh, dtype=dt, order="C")
        _read_nd_local_box(
            self._fd,
            out,
            file_offset=file_off,
            ds_shape=ds_sh,
            byte_strides=strides,
            itemsize=int(dt.itemsize),
            box_offset=off_t,
            valid_cnt=full_sh,
            stripe_pool=stripe_pool,
            dontneed=bool(dontneed),
        )
        return out if len(req_sh) == ndim else out.reshape(req_sh)

    def write_block(
        self, name: str, offset: Sequence[int], arr: np.ndarray, *, evict: bool = True,
    ) -> None:
        """Write a host NumPy array to ``name`` at ``offset`` via pure POSIX ``os.pwrite``."""
        if self._fd is None:
            raise RuntimeError("SlabContigHandle is closed")
        if self.mode == "r":
            raise RuntimeError("SlabContigHandle opened read-only")
        file_off, ds_sh, dt, strides = self._infos[self._resolve_name(name)]
        buf = np.ascontiguousarray(arr, dtype=dt)
        off_t = tuple(int(o) for o in offset)
        ndim = len(ds_sh)
        if buf.ndim < ndim:
            buf = buf.reshape((1,) * (ndim - buf.ndim) + buf.shape)
        sh_t = tuple(int(s) for s in buf.shape)
        written_extents: list[tuple[int, int]] = []
        _write_nd_local_box(
            self._fd,
            buf,
            file_offset=file_off,
            ds_shape=ds_sh,
            byte_strides=strides,
            itemsize=int(dt.itemsize),
            box_offset=off_t,
            valid_cnt=sh_t,
            out_extents=written_extents,
        )
        if written_extents:
            self._record_written_extents(self._fd, written_extents, evict=bool(evict))

    def flush_writes(self, *, evict: bool = False) -> None:
        """Flush all rank-local dirty extents to storage (and optionally evict page cache)."""
        fd = self._fd
        if fd is None or self.mode == "r":
            return
        do_evict = bool(evict or _should_evict_page_cache())
        cap = int(_UNEVICTED_DIRTY_CAP_BYTES)
        with self._trailing_lock:
            unevicted = list(self._unevicted_extents)
            unflushed = list(self._unflushed_extents)
            should_evict = bool(do_evict or self._unevicted_bytes >= cap)
            self._unflushed_extents.clear()
            if should_evict:
                self._unevicted_extents.clear()
                self._unevicted_bytes = 0
        for lo_i, hi_i in _coalesce_extents(unflushed + (unevicted if should_evict else [])):
            if hi_i > lo_i:
                sync_file_range_flush(fd, lo_i, hi_i - lo_i)
                if should_evict:
                    _dispatch_fadvise_dontneed(fd, lo_i, hi_i - lo_i)

    def fsync(self) -> None:
        if self._fd is not None and self.mode != "r":
            self.flush_writes(evict=False)
            os.fsync(self._fd)

    def _release_io_resources(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(
        self,
        *,
        context_error: BaseException | None = None,
        agree: bool | None = None,
        suppress_error: bool = False,
        stage: str = "close",
    ) -> None:
        context_error = self._closing_because_of(context_error)
        if not self._io_closed and self.mode != "r":
            if context_error is None and not suppress_error and self.current_io_error() is None:
                try:
                    self.flush_writes(evict=False)
                except BaseException as exc:  # noqa: BLE001
                    self.record_io_error(exc)
            else:
                with self._trailing_lock:
                    self._unevicted_extents.clear()
                    self._unevicted_bytes = 0
                    self._unflushed_extents.clear()
        super().close(
            context_error=context_error,
            agree=agree,
            suppress_error=suppress_error,
            stage=stage,
        )


_MAX_TRACKED_EXTENTS = 1024
_COALESCE_MAX_GAP_BYTES = 4 << 20  # Never bridge disjoint gaps > 4 MiB across ranks/datasets


def _coalesce_extents(
    extents: list[tuple[int, int]],
    *,
    max_extents: int = _MAX_TRACKED_EXTENTS,
    max_gap_bytes: int = _COALESCE_MAX_GAP_BYTES,
) -> list[tuple[int, int]]:
    """Merge overlapping/adjacent ``(lo, hi)`` byte extents without bridging gaps > ``max_gap_bytes``."""
    if not extents:
        return []
    ordered = sorted((int(lo), int(hi)) for lo, hi in extents if int(hi) > int(lo))
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for lo, hi in ordered[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            if hi > prev_hi:
                merged[-1] = (prev_lo, hi)
        else:
            merged.append((lo, hi))
    gap_lim = max(0, int(max_gap_bytes))
    while len(merged) > max_extents:
        best_idx = min(
            range(len(merged) - 1),
            key=lambda i: merged[i + 1][0] - merged[i][1],
        )
        if (merged[best_idx + 1][0] - merged[best_idx][1]) > gap_lim:
            # Never bridge wide disjoint gaps (e.g. across ranks or datasets);
            # callers flush oldest extents instead of collapsing into a giant bounding box.
            break
        merged[best_idx] = (merged[best_idx][0], merged[best_idx + 1][1])
        del merged[best_idx + 1]
    return merged


def _append_extent(
    extents: list[tuple[int, int]], lo: int, hi: int,
) -> list[tuple[int, int]]:
    if hi <= lo:
        return extents
    if extents:
        last_lo, last_hi = extents[-1]
        if lo <= last_hi and hi >= last_lo:
            extents[-1] = (min(last_lo, lo), max(last_hi, hi))
            return extents
        if lo > last_hi and len(extents) < _MAX_TRACKED_EXTENTS:
            extents.append((lo, hi))
            return extents
    extents.append((lo, hi))
    return _coalesce_extents(extents)


class _ContigMultiDatasetWriter(CollectiveIOGuard):
    """Multi-dataset async pure-POSIX writer owned internally by :class:`SlabIO`.

    Supports:
    - 3D ``(Q, mu, nu)`` ``P(None, 'x', 'y')`` face writes (strip-gathered via
      ``'y'``-only ``all_to_all`` + ``_parallel_copy_2d`` into reusable 1-q buffers);
    - 4D ``(K, B, S, mu)`` ``P(None, 'x', None, 'y')`` face writes (strip-gathered
      via ``'y'``-only ``all_to_all`` at ``<= 256 MiB`` strips, e.g. ``psi_parent_y``);
    - Arbitrary N-D rank-disjoint writes (bounded ``<= 512 MiB`` strips, CPU-safe
      ``detach_host_array``) and multi-dataset atomic batches.

    Uses process-wide shared bounded I/O pools, 2-slot trailing
    ``sync_file_range + DONTNEED`` page-cache eviction, rank-0-only ``os.fsync``
    after barrier, and deadlock-free collective ``agree_io_error`` even on 1-rank
    exceptions.
    """

    d2h_done_on_submit: bool = True

    def __init__(
        self,
        path: str,
        *,
        mesh: Mesh,
        dataset_infos: dict[str, tuple[int, tuple[int, ...], np.dtype]],
        strip_bytes: int = _DEFAULT_STRIP_BYTES,
        io_threads: int = 4,
        stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
        group: str = "",
    ) -> None:
        self._path = os.fspath(path)
        self._init_io_guard(
            io_path=self._path,
            io_stage_prefix="slab_io.contig",
            collective_close=True,
        )
        self._mesh = mesh
        self._group = str(group or "").strip("/")
        self._strip_bytes = int(strip_bytes)
        self._io_threads = capped_stripe_workers(io_threads)
        self._stripe_bytes = max(4096, int(stripe_bytes))
        self._is_cpu = any(getattr(d, "platform", "cpu") == "cpu" for d in self._mesh.local_devices)
        self._infos: dict[str, tuple[int, tuple[int, ...], np.dtype, tuple[int, ...]]] = {}
        for name, (off, sh, dt) in dataset_infos.items():
            sh_t = tuple(int(s) for s in sh)
            dt_n = np.dtype(dt)
            self._infos[str(name)] = (
                int(off),
                sh_t,
                dt_n,
                _nd_byte_strides(sh_t, int(dt_n.itemsize)),
            )
        self._pool_ref_held: bool = False
        self._lane: SerialLane | None = None
        self._stripe_pool: ThreadPoolExecutor | None = None
        self._fd: int | None = _open_fd_agreed(
            self._path, os.O_RDWR, stage="slab_io.contig_writer_open",
        )
        init_err: BaseException | None = None
        try:
            self._lane = SerialLane(_get_shared_io_pool)
            pool = acquire_shared_stripe_pool()
            self._pool_ref_held = True
            self._stripe_pool = pool if self._io_threads > 1 else None
        except BaseException as exc:  # noqa: BLE001
            init_err = exc
            self.record_io_error(exc)
        try:
            self.agree_io("open", extra_error=init_err)
        except BaseException:
            self._lane = None
            self._stripe_pool = None
            if self._pool_ref_held:
                self._pool_ref_held = False
                release_shared_stripe_pool()
            fd_fail = self._fd
            self._fd = None
            if fd_fail is not None:
                try:
                    os.close(fd_fail)
                except OSError:
                    pass
            raise
        self._pending_fut: Future | None = None
        self._trailing_lock = threading.Lock()
        self._unevicted_extents: list[tuple[int, int]] = []
        self._unevicted_bytes: int = 0
        self._total_written_bytes: int = 0
        self._unflushed_extents: list[tuple[int, int]] = []
        # Single shared reusable host staging buffer across datasets (serial FIFO lane
        # drains prior async pwrite before reuse/switch, eliminating multi-dataset leaks).
        # 3D (Q, mu, nu) face buffer keyed by geometry (mu_l, mu_p, dt_str).
        self._face3d_bufs: dict[tuple[int, int, str], tuple[int, list[tuple[object, int, int, np.ndarray]]]] = {}
        # 4D (K, B, S, mu) face buffer keyed by geometry (nb_p, valid_b, s_sz, mu_l, dt_str).
        self._face4d_bufs: dict[
            tuple[int, int, int, int, str],
            tuple[int, int, list[tuple[object, int, int, np.ndarray]]],
        ] = {}

    @property
    def _closed(self) -> bool:
        return self._io_closed

    @_closed.setter
    def _closed(self, value: bool) -> None:
        self._io_closed = bool(value)

    @property
    def _worker_err(self) -> BaseException | None:
        return self.current_io_error()

    @_worker_err.setter
    def _worker_err(self, value: BaseException | None) -> None:
        with self._io_lock:
            self._io_err = value

    @property
    def offsets(self) -> dict[str, int]:
        return {k: v[0] for k, v in self._infos.items()}

    def _resolve_name(self, name: str) -> str:
        s = str(name)
        if s in self._infos or not self._group:
            return s
        clean = s.strip("/")
        cand = f"{self._group}/{clean}" if clean else self._group
        return cand if cand in self._infos else s

    def has_dataset(self, name: str) -> bool:
        return self._resolve_name(name) in self._infos

    def _trailing_evict_range(self, fd: int, off: int, nbytes: int) -> None:
        nb = int(nbytes)
        if nb <= 0:
            return
        lo_i = int(off)
        hi_i = lo_i + nb
        # Always overlap non-blocking OST writeback and track rank-local written extents
        # for bounded page-cache eviction (<= 256 MiB/rank) and multi-node commit flush.
        sync_file_range_kick(fd, lo_i, nb)
        do_evict = _should_evict_page_cache()
        cap = int(_UNEVICTED_DIRTY_CAP_BYTES)
        evict_list: list[tuple[int, int]] = []
        flush_only_list: list[tuple[int, int]] = []
        with self._trailing_lock:
            self._total_written_bytes += nb
            prev_extents = self._unevicted_extents
            prev_bytes = self._unevicted_bytes
            new_bytes = prev_bytes + nb
            if do_evict and nb < cap:
                # 2-slot trailing window under pressure: evict full accumulated prior
                # extents (zero orphans on False->True transition) while current write
                # overlaps writeback in the trailing slot.
                evict_list = prev_extents
                self._unevicted_extents = [(lo_i, hi_i)]
                self._unevicted_bytes = nb
                self._unflushed_extents = [(lo_i, hi_i)]
            elif do_evict or new_bytes >= cap:
                # Reached 256 MiB dirty ceiling (or single write >= cap): evict all
                # accumulated extents including current write and reset to 0.
                evict_list = _append_extent(prev_extents, lo_i, hi_i)
                self._unevicted_extents = []
                self._unevicted_bytes = 0
                self._unflushed_extents = []
            else:
                next_unevicted = _append_extent(prev_extents, lo_i, hi_i)
                if len(next_unevicted) > _MAX_TRACKED_EXTENTS:
                    # Flush/evict oldest disjoint extents rather than bridging > 4 MiB gaps.
                    cut = len(next_unevicted) - _MAX_TRACKED_EXTENTS + (_MAX_TRACKED_EXTENTS // 2)
                    evict_list = next_unevicted[:cut]
                    self._unevicted_extents = next_unevicted[cut:]
                    self._unevicted_bytes = sum(h - l for l, h in self._unevicted_extents)
                else:
                    self._unevicted_extents = next_unevicted
                    self._unevicted_bytes = new_bytes
                evict_set = set(evict_list)
                next_unflushed = [
                    e for e in _append_extent(self._unflushed_extents, lo_i, hi_i)
                    if e not in evict_set
                ]
                if len(next_unflushed) > _MAX_TRACKED_EXTENTS:
                    cut_f = len(next_unflushed) - _MAX_TRACKED_EXTENTS + (_MAX_TRACKED_EXTENTS // 2)
                    flush_only_list = next_unflushed[:cut_f]
                    self._unflushed_extents = next_unflushed[cut_f:]
                else:
                    self._unflushed_extents = next_unflushed
        for ev_lo, ev_hi in evict_list:
            if ev_hi > ev_lo:
                evict_written_range(fd, ev_lo, ev_hi - ev_lo)
        for fl_lo, fl_hi in flush_only_list:
            if fl_hi > fl_lo:
                sync_file_range_flush(fd, fl_lo, fl_hi - fl_lo)

    def _trailing_evict_extents(self, fd: int, extents: Sequence[tuple[int, int]]) -> None:
        """Apply trailing eviction per disjoint coalesced extent (never cross-rank bounding box)."""
        for lo_i, hi_i in _coalesce_extents(list(extents)):
            if hi_i > lo_i:
                self._trailing_evict_range(fd, lo_i, hi_i - lo_i)

    def _flush_trailing_eviction(self, *, flush_dirty_for_commit: bool = False) -> None:
        fd = self._fd
        do_evict = _should_evict_page_cache()
        cap = int(_UNEVICTED_DIRTY_CAP_BYTES)
        with self._trailing_lock:
            unevicted = list(self._unevicted_extents)
            unevicted_bytes = self._unevicted_bytes
            total_written = self._total_written_bytes
            should_evict = bool(do_evict or unevicted_bytes >= cap or total_written >= cap)
            if should_evict:
                self._unevicted_extents.clear()
                self._unevicted_bytes = 0
            else:
                unevicted = []
            if flush_dirty_for_commit:
                unflushed = list(self._unflushed_extents)
                self._unflushed_extents.clear()
            else:
                unflushed = []
        if fd is None:
            return
        if flush_dirty_for_commit:
            to_flush = _coalesce_extents(unflushed + unevicted)
            for lo_i, hi_i in to_flush:
                if hi_i > lo_i:
                    sync_file_range_flush(fd, lo_i, hi_i - lo_i)
                    if should_evict:
                        _dispatch_fadvise_dontneed(fd, lo_i, hi_i - lo_i)
        elif should_evict:
            for lo_i, hi_i in unevicted:
                if hi_i > lo_i:
                    evict_written_range(fd, lo_i, hi_i - lo_i)

    def _drain_pending_sticky(self) -> None:
        fut = self._pending_fut
        self._pending_fut = None
        if fut is not None:
            try:
                fut.result()
            except BaseException as exc:
                self.record_io_error(exc)
            finally:
                wait([fut])

    def _drain_io_workers(self) -> None:
        self._drain_pending_sticky()

    def _close_fd_now(self) -> None:
        fd_loc = self._fd
        self._fd = None
        if fd_loc is not None:
            try:
                os.close(fd_loc)
            except OSError:
                pass

    def _release_io_resources(self) -> None:
        self._lane = None
        self._stripe_pool = None
        if getattr(self, "_pool_ref_held", False):
            self._pool_ref_held = False
            release_shared_stripe_pool()
        self._face3d_bufs.clear()
        self._face4d_bufs.clear()
        self._close_fd_now()

    def flush(self) -> None:
        """Drain the single in-flight write task (sticky error held for sync/close)."""
        self._drain_pending_sticky()

    def sync_writes(self, *, stage: str = "slab_io.contig_sync") -> None:
        """Drain in-flight writes, agree on worker errors, barrier, and rank-0-only fsync."""
        from common.collectives import agree_io_error, barrier, process_count, process_rank

        self._drain_pending_sticky()
        if self._worker_err is None:
            try:
                self._flush_trailing_eviction(flush_dirty_for_commit=(process_count() > 1))
            except BaseException as exc:
                self.record_io_error(exc)
        agree_io_error(
            self._worker_err,
            path=self._path,
            stage=stage,
        )
        barrier(stage)
        fsync_err: BaseException | None = None
        if self._fd is not None and process_rank() == 0:
            try:
                os.fsync(self._fd)
            except BaseException as exc:
                fsync_err = exc
                if self._worker_err is None:
                    self._worker_err = exc
        if process_count() > 1 or fsync_err is not None:
            agree_io_error(fsync_err, path=self._path, stage=f"{stage}.fsync")

    def can_write_3d_face(
        self,
        name: str,
        arr,
        *,
        offset: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
    ) -> bool:
        info = self._infos.get(str(name))
        if info is None or not isinstance(arr, jax.Array):
            return False
        _, ds_sh, ds_dt, _ = info
        if len(ds_sh) != 3 or arr.ndim != 3 or int(arr.shape[0]) != 1:
            return False
        if ds_sh[1] != ds_sh[2] or int(arr.shape[1]) != int(arr.shape[2]):
            return False
        if int(arr.shape[1]) < int(ds_sh[1]) or np.dtype(arr.dtype) != ds_dt:
            return False
        sh = getattr(arr, "sharding", None)
        if not isinstance(sh, NamedSharding) or sh.mesh is not self._mesh:
            return False
        if tuple(sh.spec) != (None, "x", "y"):
            return False
        if offset is not None:
            off_t = tuple(int(o) for o in offset)
            if len(off_t) != 3 or off_t[1] != 0 or off_t[2] != 0:
                return False
            if off_t[0] < 0 or off_t[0] >= int(ds_sh[0]):
                return False
        if valid_shape is not None:
            v_t = tuple(int(s) for s in valid_shape)
            if len(v_t) != 3 or v_t[0] != 1 or v_t[1] < int(ds_sh[1]) or v_t[2] < int(ds_sh[2]):
                return False
        return _device_row_blocks(self._mesh, int(arr.shape[1])) is not None

    def can_write_4d_face(
        self,
        name: str,
        arr,
        *,
        offset: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        zero_pad_axis3: bool = False,
    ) -> bool:
        """True when ``arr`` is a 4D ``(k, b, s, mu)`` ``P(None, 'x', None, 'y')`` face writable via 'y'-only strips."""
        info = self._infos.get(str(name))
        if info is None or not isinstance(arr, jax.Array):
            return False
        _, ds_sh, ds_dt, _ = info
        if len(ds_sh) != 4 or arr.ndim != 4 or np.dtype(arr.dtype) != ds_dt:
            return False
        if int(arr.shape[0]) <= 0 or int(arr.shape[2]) != int(ds_sh[2]):
            return False
        if (not zero_pad_axis3) and int(arr.shape[3]) < int(ds_sh[3]):
            return False
        py = int(self._mesh.shape["y"])
        if py <= 0 or int(arr.shape[3]) % py != 0:
            return False
        sh = getattr(arr, "sharding", None)
        if not isinstance(sh, NamedSharding) or sh.mesh is not self._mesh:
            return False
        if tuple(sh.spec) != (None, "x", None, "y"):
            return False
        if offset is not None:
            off_t = tuple(int(o) for o in offset)
            if len(off_t) != 4 or off_t[2] != 0 or off_t[3] != 0:
                return False
        if valid_shape is not None:
            v_t = tuple(int(s) for s in valid_shape)
            if (
                len(v_t) != 4
                or v_t[2] != int(ds_sh[2])
                or ((not zero_pad_axis3) and v_t[3] != int(ds_sh[3]))
            ):
                return False
        return _device_4d_band_blocks(self._mesh, int(arr.shape[1])) is not None

    def write_3d_face_1q(
        self,
        name: str,
        slab_1q: jax.Array,
        *,
        q_row: int,
        delete: bool = False,
        overlap: bool = True,
    ) -> None:
        """Stage a 1-q ``P(None, 'x', 'y')`` face slab to reusable host buffers & pwrite async."""
        from common.collectives import _parallel_copy_2d, device_put_process_local_cached

        self._drain_pending_sticky()
        if self._fd is None or self._lane is None:
            raise RuntimeError("SlabIO contig writer is closed")
        file_off, ds_sh, dt, _ = self._infos[str(name)]
        mu_l = int(ds_sh[1])
        mu_p = int(slab_1q.shape[1])
        itemsize = int(dt.itemsize)
        key = (mu_l, mu_p, dt.str)
        if self._face4d_bufs:
            self._face4d_bufs.clear()
        cached = self._face3d_bufs.get(key)
        if cached is None:
            self._face3d_bufs.clear()
            layout = _device_row_blocks(self._mesh, mu_p)
            if layout is None:
                raise ValueError(f"SlabIO contig writer: mu_pad={mu_p} not divisible by P={self._mesh.size}")
            r_loc, dev_blocks = layout
            bufs = []
            for dev, _, _, row_start in dev_blocks:
                valid_end = min(row_start + r_loc, mu_l)
                n_valid = max(0, valid_end - row_start)
                bufs.append((dev, row_start, n_valid, np.empty((n_valid, mu_l), dtype=dt)))
            cached = (r_loc, bufs)
            self._face3d_bufs[key] = cached
        r_loc, bufs = cached

        row_pad_bytes = max(1, mu_p * itemsize)
        s_chunk = max(1, min(r_loc, min(self._strip_bytes, _MAX_CONTIG_STRIP_BYTES) // row_pad_bytes))
        gather = _contig_strip_gather_y_program(self._mesh, s_chunk, r_loc)
        rep_sh = NamedSharding(self._mesh, P())
        dev_to_buf = {dev: (n_valid, buf) for dev, _, n_valid, buf in bufs}
        step = 0
        try:
            while step < r_loc:
                step_eff = min(step, r_loc - s_chunk)
                step_dev = device_put_process_local_cached(np.int32(step_eff), rep_sh)
                strip = gather(slab_1q, step_dev)
                try:
                    if self._worker_err is None:
                        for sh in strip.addressable_shards:
                            n_valid, buf = dev_to_buf[sh.device]
                            if step_eff >= n_valid:
                                continue
                            take = min(s_chunk, n_valid - step_eff)
                            host_sl = np.asarray(sh.data)
                            _parallel_copy_2d(
                                buf[step_eff : step_eff + take, :],
                                host_sl[0, :take, :mu_l],
                            )
                finally:
                    if isinstance(strip, jax.Array) and not strip.is_deleted():
                        strip.delete()
                if step_eff + s_chunk >= r_loc:
                    break
                step = step_eff + s_chunk
        finally:
            if delete and isinstance(slab_1q, jax.Array) and not slab_1q.is_deleted():
                slab_1q.delete()

        if self._worker_err is None:
            q_i = int(q_row)
            row_disk_bytes = mu_l * itemsize
            q_base_off = file_off + q_i * mu_l * row_disk_bytes

            def _do_pwrite():
                fd = self._fd
                if fd is None:
                    raise RuntimeError("SlabIO contig writer is closed")
                written_extents: list[tuple[int, int]] = []
                for _, row_start, n_valid, buf in bufs:
                    if n_valid <= 0:
                        continue
                    off = q_base_off + row_start * row_disk_bytes
                    nb = n_valid * row_disk_bytes
                    _dispatch_pwrite_parallel(
                        fd,
                        buf,
                        off,
                        nb,
                        stripe_pool=self._stripe_pool,
                        stripe_bytes=self._stripe_bytes,
                    )
                    written_extents.append((off, off + nb))
                if written_extents:
                    self._trailing_evict_extents(fd, written_extents)

            self._pending_fut = self._lane.submit(_do_pwrite)
            if not overlap:
                self._drain_pending_sticky()

    def write_4d_face(
        self,
        name: str,
        arr: jax.Array,
        *,
        offset: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        delete: bool = False,
        overlap: bool = True,
        zero_pad_axis3: bool = False,
        on_host_buffer=None,
    ) -> None:
        """Stage a 4D ``(k, b, s, mu)`` ``P(None, 'x', None, 'y')`` face via ``'y'``-only strips & pwrite async.

        When ``zero_pad_axis3=True`` and ``arr.shape[3] < ds_sh[3]``, trailing columns
        ``[copy_cols, ds_sh[3])`` are zero-filled directly in the staged host buffer so
        the entire row width writes in one contiguous ``os.pwrite`` per ``k`` slice.
        When ``on_host_buffer`` is supplied, it is invoked once per ``k`` slice with
        ``(ik, [(glob_b0, n_valid, buf), ...])`` immediately after submitting the read-only
        async ``os.pwrite`` so host digest hashing overlaps with disk I/O without a second
        collective gather or D2H transfer.
        """
        from common.collectives import _parallel_copy_2d, device_put_process_local_cached

        if self._fd is None or self._lane is None:
            raise RuntimeError("SlabIO contig writer is closed")
        file_off, ds_sh, dt, strides = self._infos[str(name)]
        off_t = (0, 0, 0, 0) if offset is None else tuple(int(o) for o in offset)
        vshape = tuple(int(s) for s in arr.shape) if valid_shape is None else tuple(int(s) for s in valid_shape)
        k0, b0 = int(off_t[0]), int(off_t[1])
        k_valid = max(0, min(int(arr.shape[0]), int(vshape[0]), int(ds_sh[0]) - k0))
        b_valid_lim = max(0, min(int(arr.shape[1]), int(vshape[1]), int(ds_sh[1]) - b0))
        s_sz = int(ds_sh[2])
        mu_l = int(ds_sh[3])
        nb_p = int(arr.shape[1])
        mu_p = int(arr.shape[3])
        copy_cols = max(0, min(mu_p, int(vshape[3]), mu_l)) if zero_pad_axis3 else mu_l
        itemsize = int(dt.itemsize)

        key = (nb_p, b_valid_lim, s_sz, mu_l, dt.str)
        cached = self._face4d_bufs.get(key)
        if cached is None or self._face3d_bufs:
            self._drain_pending_sticky()
            self._face3d_bufs.clear()
        if cached is None:
            self._face4d_bufs.clear()
            layout = _device_4d_band_blocks(self._mesh, nb_p)
            if layout is None:
                raise ValueError(f"SlabIO contig writer: nb_pad={nb_p} not divisible by px={self._mesh.shape['x']}")
            b_loc, r_loc, dev_blocks = layout
            bufs = []
            for dev, _, _, _, glob_b0, loc_take in dev_blocks:
                n_valid = max(0, min(glob_b0 + loc_take, b_valid_lim) - glob_b0)
                bufs.append((
                    dev,
                    glob_b0,
                    n_valid,
                    np.empty((n_valid, s_sz, mu_l), dtype=dt, order="C"),
                ))
            cached = (b_loc, r_loc, bufs)
            self._face4d_bufs[key] = cached
        b_loc, r_loc, bufs = cached

        if copy_cols < mu_l:
            self._drain_pending_sticky()
            if self._worker_err is None:
                for _, _, n_valid, buf in bufs:
                    if n_valid > 0:
                        buf[:, :, copy_cols:].fill(0)

        if copy_cols > 0:
            band_pad_bytes = max(1, s_sz * mu_p * itemsize)
            strip_cap = min(self._strip_bytes, _DEFAULT_STRIP_BYTES)
            s_chunk = max(1, min(r_loc, strip_cap // band_pad_bytes))
            gather = _contig_strip_gather_y_4d_program(self._mesh, s_chunk, r_loc, b_loc)
            slice_1k = _slice_1k_4d_program(self._mesh) if int(arr.shape[0]) > 1 else None
            rep_sh = NamedSharding(self._mesh, P())
            dev_to_buf = {dev: (n_valid, buf) for dev, _, n_valid, buf in bufs}
        else:
            s_chunk = 0
            gather = None
            slice_1k = None
            rep_sh = None
            dev_to_buf = {}
        band_disk_bytes = int(strides[1])

        try:
            for ik in range(k_valid):
                self._drain_pending_sticky()
                if copy_cols > 0:
                    if slice_1k is not None:
                        ik_dev = device_put_process_local_cached(np.int32(ik), rep_sh)
                        slab_1k = slice_1k(arr, ik_dev)
                    else:
                        slab_1k = arr
                    try:
                        step = 0
                        while step < r_loc:
                            step_eff = min(step, r_loc - s_chunk)
                            step_dev = device_put_process_local_cached(np.int32(step_eff), rep_sh)
                            strip = gather(slab_1k, step_dev)
                            try:
                                if self._worker_err is None:
                                    for sh in strip.addressable_shards:
                                        n_valid, buf = dev_to_buf[sh.device]
                                        if step_eff >= n_valid:
                                            continue
                                        take = min(s_chunk, n_valid - step_eff)
                                        host_sl = np.asarray(sh.data)
                                        src_sl = host_sl[0, :take]
                                        if not src_sl.flags.c_contiguous:
                                            src_sl = np.ascontiguousarray(src_sl)
                                        if copy_cols == mu_l and mu_p == mu_l:
                                            _parallel_copy_2d(
                                                buf[step_eff : step_eff + take].reshape(take * s_sz, mu_l),
                                                src_sl.reshape(take * s_sz, mu_l),
                                            )
                                        else:
                                            _parallel_copy_2d(
                                                buf[step_eff : step_eff + take].reshape(take * s_sz, mu_l)[:, :copy_cols],
                                                src_sl.reshape(take * s_sz, mu_p)[:, :copy_cols],
                                            )
                            finally:
                                if isinstance(strip, jax.Array) and not strip.is_deleted():
                                    strip.delete()
                            if step_eff + s_chunk >= r_loc:
                                break
                            step = step_eff + s_chunk
                    finally:
                        if slice_1k is not None and isinstance(slab_1k, jax.Array) and not slab_1k.is_deleted():
                            slab_1k.delete()

                if self._worker_err is None:
                    k_base_off = file_off + (k0 + ik) * int(strides[0])

                    def _do_pwrite_4d(k_off=k_base_off, b_off=b0):
                        fd = self._fd
                        if fd is None:
                            raise RuntimeError("SlabIO contig writer is closed")
                        written_extents: list[tuple[int, int]] = []
                        for _, glob_b0, n_valid, buf in bufs:
                            if n_valid <= 0:
                                continue
                            off = k_off + (b_off + glob_b0) * band_disk_bytes
                            nb = n_valid * band_disk_bytes
                            _dispatch_pwrite_parallel(
                                fd,
                                buf,
                                off,
                                nb,
                                stripe_pool=self._stripe_pool,
                                stripe_bytes=self._stripe_bytes,
                            )
                            written_extents.append((off, off + nb))
                        if written_extents:
                            self._trailing_evict_extents(fd, written_extents)

                    self._pending_fut = self._lane.submit(_do_pwrite_4d)
                    if on_host_buffer is not None:
                        try:
                            on_host_buffer(
                                ik,
                                [(glob_b0, n_valid, buf) for _, glob_b0, n_valid, buf in bufs],
                            )
                        except BaseException:
                            self._drain_pending_sticky()
                            raise
                    if (not overlap) and (ik == k_valid - 1):
                        self._drain_pending_sticky()
        finally:
            if delete and isinstance(arr, jax.Array) and not arr.is_deleted():
                arr.delete()

    def write_nd_sharded(
        self,
        name: str,
        arr,
        *,
        offset: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        delete: bool = False,
        overlap: bool = True,
    ) -> bool:
        """Stage a rank-disjoint N-D sharded ``jax.Array`` to host & pwrite async (<= 512 MiB strips).

        Returns ``False`` (without mutating anything) if ``arr`` is not rank-disjoint
        or does not match the pre-allocated contiguous dataset geometry.
        """
        info = self._infos.get(str(name))
        if info is None or not isinstance(arr, jax.Array):
            return False
        file_off, ds_sh, ds_dt, strides = info
        if arr.ndim != len(ds_sh) or np.dtype(arr.dtype) != ds_dt:
            return False
        sh = getattr(arr, "sharding", None)
        if not isinstance(sh, NamedSharding) or sh.mesh is not self._mesh:
            return False
        spec = tuple(sh.spec)
        mesh_axes_used: set[str] = set()
        for entry in spec:
            if entry is None:
                continue
            if isinstance(entry, tuple):
                mesh_axes_used.update(entry)
            else:
                mesh_axes_used.add(entry)
        if set(self._mesh.axis_names) != mesh_axes_used and int(self._mesh.size) > 1:
            return False

        self._drain_pending_sticky()
        if self._fd is None or self._lane is None:
            raise RuntimeError("SlabIO contig writer is closed")

        off_t = (0,) * len(ds_sh) if offset is None else tuple(int(o) for o in offset)
        vshape = tuple(int(s) for s in arr.shape) if valid_shape is None else tuple(int(s) for s in valid_shape)
        itemsize = int(ds_dt.itemsize)
        strip_cap = max(itemsize, min(self._strip_bytes, _MAX_CONTIG_STRIP_BYTES))

        def _submit_items(batch_items: list[tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]], *, drain_now: bool) -> None:
            if not batch_items:
                return
            # Always drain any prior pending future BEFORE overwriting self._pending_fut
            # so a failed previous shard's future can never be dropped.
            self._drain_pending_sticky()
            if self._worker_err is not None:
                return
            items_snap = list(batch_items)

            def _do_pwrite():
                fd = self._fd
                if fd is None:
                    raise RuntimeError("SlabIO contig writer is closed")
                written_extents: list[tuple[int, int]] = []
                for host_arr, box_off, vcnt in items_snap:
                    _write_nd_local_box(
                        fd,
                        host_arr,
                        file_offset=file_off,
                        ds_shape=ds_sh,
                        byte_strides=strides,
                        itemsize=itemsize,
                        box_offset=box_off,
                        valid_cnt=vcnt,
                        stripe_pool=self._stripe_pool,
                        stripe_bytes=self._stripe_bytes,
                        out_extents=written_extents,
                    )
                if written_extents:
                    self._trailing_evict_extents(fd, written_extents)

            self._pending_fut = self._lane.submit(_do_pwrite)
            if drain_now:
                self._drain_pending_sticky()

        items: list[tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]] = []
        staged_bytes = 0
        seen_starts: set[tuple[int, ...]] = set()
        try:
            for shard in arr.addressable_shards:
                bounds = tuple(_slice_bounds(shard.index[d], arr.shape[d]) for d in range(len(ds_sh)))
                starts = tuple(lo for lo, _ in bounds)
                if starts in seen_starts:
                    continue
                seen_starts.add(starts)
                box_off = tuple(off_t[d] + bounds[d][0] for d in range(len(ds_sh)))
                vcnt = tuple(
                    max(0, min(bounds[d][1], vshape[d], ds_sh[d] - off_t[d]) - bounds[d][0])
                    for d in range(len(ds_sh))
                )
                sdata = shard.data
                full_bytes = int(math.prod(int(s) for s in sdata.shape)) * itemsize if sdata.ndim else itemsize
                has_valid = (self._worker_err is None) and all(c > 0 for c in vcnt)
                if full_bytes <= strip_cap or not isinstance(sdata, jax.Array):
                    if not has_valid:
                        continue
                    valid_bytes = int(math.prod(vcnt)) * itemsize
                    if items and (staged_bytes + valid_bytes) > strip_cap:
                        _submit_items(items, drain_now=True)
                        items.clear()
                        staged_bytes = 0
                    host_arr = detach_host_array(sdata, ds_dt, is_cpu=self._is_cpu)
                    items.append((host_arr, box_off, vcnt))
                    staged_bytes += int(host_arr.nbytes)
                else:
                    # Large shard > strip_cap: flush any pending items, then stream strips
                    # using global sdata.shape so every rank compiles the identical single
                    # dynamic_slice program (even when trailing ranks have smaller or zero vcnt).
                    if items:
                        _submit_items(items, drain_now=True)
                        items.clear()
                        staged_bytes = 0
                    for c_idx, n_chunks, pos_t, sub_cnt, host_chunk in iter_device_shard_strips(
                        sdata, strip_cap_bytes=strip_cap, dtype=ds_dt, is_cpu=self._is_cpu
                    ):
                        if not has_valid or self._worker_err is not None:
                            del host_chunk
                            continue
                        sub_valid = tuple(
                            max(0, min(sub_cnt[d], vcnt[d] - pos_t[d]))
                            for d in range(len(ds_sh))
                        )
                        if any(c <= 0 for c in sub_valid):
                            del host_chunk
                            continue
                        sub_off = tuple(box_off[d] + pos_t[d] for d in range(len(ds_sh)))
                        is_last_chunk = (c_idx + 1) >= n_chunks
                        _submit_items(
                            [(host_chunk, sub_off, sub_valid)],
                            drain_now=(not is_last_chunk) or (not overlap),
                        )
            if items:
                _submit_items(items, drain_now=(not overlap))
        finally:
            if delete and isinstance(arr, jax.Array) and not arr.is_deleted():
                arr.delete()
        return True

    def submit_host_blocks(
        self,
        blocks: Sequence[tuple[str, Sequence[int], np.ndarray]],
        *,
        overlap: bool = True,
    ) -> None:
        """Submit pre-staged host ``(dataset_name, offset, ndarray)`` blocks as ONE async task."""
        self._drain_pending_sticky()
        if self._fd is None or self._lane is None:
            raise RuntimeError("SlabIO contig writer is closed")
        if self._worker_err is not None:
            return

        work: list[tuple[int, tuple[int, ...], tuple[int, ...], int, tuple[int, ...], np.ndarray]] = []
        for name, off, arr in blocks:
            file_off, ds_sh, dt, strides = self._infos[self._resolve_name(name)]
            buf = np.ascontiguousarray(arr, dtype=dt)
            if buf.ndim < len(ds_sh):
                buf = buf.reshape((1,) * (len(ds_sh) - buf.ndim) + buf.shape)
            off_t = tuple(int(o) for o in off)
            work.append((file_off, ds_sh, strides, int(dt.itemsize), off_t, buf))

        def _do_batch():
            fd = self._fd
            if fd is None:
                raise RuntimeError("SlabIO contig writer is closed")
            written_extents: list[tuple[int, int]] = []
            for file_off, ds_sh, strides, itemsize, off_t, buf in work:
                _write_nd_local_box(
                    fd,
                    buf,
                    file_offset=file_off,
                    ds_shape=ds_sh,
                    byte_strides=strides,
                    itemsize=itemsize,
                    box_offset=off_t,
                    valid_cnt=tuple(int(s) for s in buf.shape),
                    stripe_pool=self._stripe_pool,
                    stripe_bytes=self._stripe_bytes,
                    out_extents=written_extents,
                )
            if written_extents:
                self._trailing_evict_extents(fd, written_extents)

        self._pending_fut = self._lane.submit(_do_batch)
        if not overlap:
            self._drain_pending_sticky()

    @property
    def contig_offsets(self) -> dict[str, int]:
        return {k: v[0] for k, v in self._infos.items()}

    def flush_contig(self) -> None:
        self.flush()

    def write_contig_batch(
        self,
        blocks: Sequence[tuple[str, Sequence[int], np.ndarray]],
        *,
        overlap: bool = True,
    ) -> None:
        self.submit_host_blocks(blocks, overlap=overlap)

    def write_slab(
        self,
        name: str,
        value,
        *,
        offset=None,
        global_shape=None,
        valid_shape=None,
        require_finite: bool = False,
        async_contig: bool = True,
        overlap: bool = True,
        delete: bool = False,
        zero_pad_axis3: bool = False,
        on_host_buffer=None,
    ) -> None:
        del global_shape, async_contig
        rname = self._resolve_name(name)
        if rname not in self._infos:
            raise KeyError(f"SlabContigWriter: unknown dataset {name!r}")
        if require_finite and isinstance(value, jax.Array) and np.issubdtype(np.dtype(value.dtype), np.inexact):
            if not bool(jax.device_get(jnp.all(jnp.isfinite(value)))):
                if delete and not value.is_deleted():
                    value.delete()
                raise ValueError(
                    f"GATE slab_io_write_finite: got: a non-finite value in {name!r}; "
                    "want: every value finite (write_slab require_finite=True); "
                    "nothing written"
                )
        if self.can_write_3d_face(rname, value, offset=offset, valid_shape=valid_shape):
            q_row = 0 if offset is None else int(offset[0])
            self.write_3d_face_1q(rname, value, q_row=q_row, delete=delete, overlap=overlap)
            return
        if self.can_write_4d_face(
            rname, value, offset=offset, valid_shape=valid_shape, zero_pad_axis3=zero_pad_axis3,
        ):
            self.write_4d_face(
                rname,
                value,
                offset=offset,
                valid_shape=valid_shape,
                delete=delete,
                overlap=overlap,
                zero_pad_axis3=zero_pad_axis3,
                on_host_buffer=on_host_buffer,
            )
            return
        ok = self.write_nd_sharded(
            rname,
            value,
            offset=offset,
            valid_shape=valid_shape,
            delete=delete,
            overlap=overlap,
        )
        if not ok:
            raise ValueError(
                f"SlabContigWriter.write_slab({name!r}): unsupported array shape/sharding"
            )

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._context_error = exc
        self.close(
            fsync=(exc_type is None),
            agree_errors=True,
            commit=(exc_type is None and bool(getattr(self, "_commit_on_close", False))),
            context_error=exc,
        )
        return False

    def close(
        self,
        *,
        fsync: bool = True,
        agree_errors: bool = True,
        commit: bool | None = None,
        context_error: BaseException | None = None,
        suppress_error: bool = False,
        stage: str = "slab_io.contig_close",
    ) -> BaseException | None:
        """Drain background writer, agree on errors (deadlock-free), rank-0 fsync, close fd, and commit."""
        from common.collectives import barrier, process_count, process_rank

        ctx_err = context_error if context_error is not None else getattr(self, "_context_error", None)
        ctx_err = self._closing_because_of(ctx_err)
        first_close = not self._io_closed
        if first_close:
            self._drain_pending_sticky()
            _flush_multi = bool(fsync and process_count() > 1)
            if ctx_err is None and self.current_io_error() is None:
                try:
                    self._flush_trailing_eviction(flush_dirty_for_commit=_flush_multi)
                except BaseException as exc:
                    self.record_io_error(exc)
            else:
                with self._trailing_lock:
                    self._unevicted_extents.clear()
                    self._unevicted_bytes = 0
                    self._unflushed_extents.clear()
            self._lane = None
            self._stripe_pool = None
            if getattr(self, "_pool_ref_held", False):
                self._pool_ref_held = False
                release_shared_stripe_pool()
            self._face3d_bufs.clear()
            self._face4d_bufs.clear()
            self._io_closed = True

        if suppress_error:
            self._close_fd_now()
            return self.current_io_error()

        do_commit = (
            False
            if (ctx_err is not None or not first_close)
            else (bool(getattr(self, "_commit_on_close", False)) if commit is None else bool(commit))
        )
        local_err = self.current_io_error() or ctx_err
        do_fsync = bool(first_close and fsync and ctx_err is None and local_err is None)

        if agree_errors:
            try:
                self.agree_io(stage, context_error=ctx_err, full_stage=stage)
            except BaseException:
                self._close_fd_now()
                raise

        if local_err is not None:
            self._close_fd_now()
            return local_err

        fsync_err: BaseException | None = None
        if do_fsync:
            if agree_errors:
                barrier(f"{stage}.fsync")
            if process_rank() == 0 and self._fd is not None:
                try:
                    os.fsync(self._fd)
                except BaseException as exc:
                    fsync_err = exc
                    self.record_io_error(exc)
            self._close_fd_now()
            if agree_errors and (process_count() > 1 or fsync_err is not None):
                self.agree_io(f"{stage}.fsync", extra_error=fsync_err, full_stage=f"{stage}.fsync")
            elif fsync_err is not None:
                raise fsync_err
        else:
            self._close_fd_now()

        if do_commit and self.current_io_error() is None:
            commit_stage = (
                "slab_io.contig_commit"
                if stage == "slab_io.contig_close"
                else stage
            )
            commit_posix_h5_file(self._path, stage=commit_stage)
        return self.current_io_error()


_ROW_DIRECT_MIN_BYTES = 1 << 20        # below this a call goes through the page cache


class _RowJob:
    """One :meth:`SlabRowStream.submit`: ``done`` once all its pieces are moved."""

    def __init__(self, n_pieces: int) -> None:
        self.left, self.done = int(n_pieces), threading.Event()
        if self.left == 0:
            self.done.set()


class SlabRowStream(CollectiveIOGuard):
    """This process's rows of one contiguous dataset, moved in the background by a few threads.

    Created by :meth:`file_io.slab_io.SlabIO.open_row_stream`.  :meth:`submit` takes ``runs``
    ``[(tag, first file row, rows)]``, blocks of consecutive file rows (the leading axes
    flattened) this process owns, and ``copy(tag, r0, r1, rows)``, the caller's half of the move,
    NumPy only and called on the threads: writing, it fills ``rows`` ``(r1 - r0, n_col)`` with the
    block's rows ``r0..r1``; reading, it takes them.  :meth:`wait` and :meth:`close` are collective
    (errors are agreed across ranks); closing after a write commits the file.

    Direct I/O in calls of 64 MiB, each thread from its own page-aligned buffer: buffered writes
    of one file wait for each other at its inode lock, so a node writes one stream however many
    ranks and threads it has, and a collective ``H5Dwrite`` has one aggregator per node (0.35 to
    0.69 GB/s per node in 50 runs of December 2026).  Bytes outside whole pages, at the ends of
    a block, and short pieces go through the page cache.
    """

    def __init__(self, path: str, name: str, *, offset: int, n_col: int, dtype,
                 write: bool) -> None:
        self._path = os.fspath(path)
        self._init_io_guard(io_path=self._path, io_stage_prefix=f"slab_io.rows.{name}",
                            collective_close=True)
        self._offset, self._write, self._dtype = int(offset), bool(write), np.dtype(dtype)
        self._n_col, self._row_bytes = int(n_col), int(n_col) * int(self._dtype.itemsize)
        self._io_threads = capped_stripe_workers(4)
        flags = os.O_RDWR if self._write else os.O_RDONLY
        self._fd: int | None = _open_fd_agreed(self._path, flags, stage=f"slab_io.rows_open.{name}")
        self._fd_direct: int | None = None
        try:
            self._fd_direct = os.open(self._path, flags | getattr(os, "O_DIRECT", 0))
        except OSError:                           # a file system without direct I/O
            pass
        self._fds = [fd for fd in (self._fd, self._fd_direct) if fd is not None]
        self._size = int(os.fstat(self._fd).st_size)
        self._pieces: queue.SimpleQueue = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        self._lock, self._stop = threading.Lock(), False
        self.nbytes, self._t0, self._t1 = 0, None, None

    @property
    def seconds(self) -> float:
        """Wall time from the first request to the last piece moved."""
        return 0.0 if self._t0 is None or self._t1 is None else self._t1 - self._t0

    def submit(self, runs, copy) -> _RowJob:
        """Queue the rows of ``runs`` and return at once."""
        if self._io_closed:
            raise RuntimeError(f"SlabRowStream({self._path!r}) is closed")
        pieces = []
        for tag, row0, n_rows in runs:
            base = self._offset + int(row0) * self._row_bytes
            pieces += [(tag, base, *cut) for cut in self._cut(base, int(n_rows))]
        job = _RowJob(len(pieces))
        self._t0 = time.perf_counter() if self._t0 is None else self._t0
        self.nbytes += sum(hi - lo for *_, lo, hi in pieces)
        for piece in pieces:
            self._pieces.put((job, copy, *piece))
        while len(self._threads) < min(self._io_threads, len(pieces)):
            self._threads.append(threading.Thread(
                target=self._work, name=f"lorrax-rows-{len(self._threads)}", daemon=True))
            self._threads[-1].start()
        return job

    def wait(self, job: _RowJob) -> None:
        """The rows of ``job`` are moved on every rank, or every rank raises (collective)."""
        job.done.wait()
        self.agree_io("move")

    def _cut(self, base: int, n_rows: int):
        """``(r0, r1, lo, hi)`` per piece: file bytes ``[lo, hi)`` and the block's rows they touch."""
        rb, end = self._row_bytes, base + n_rows * self._row_bytes
        if not self._write:                       # whole rows; two reads may share a page
            step = max(1, _DEFAULT_STRIPE_BYTES // max(1, rb))
            return [(r, min(r + step, n_rows), base + r * rb, base + min(r + step, n_rows) * rb)
                    for r in range(0, n_rows, step)]
        cuts, lo = [], base                       # whole stripes; two direct writes share no page
        while lo < end:
            hi = min(end, (lo // _DEFAULT_STRIPE_BYTES + 1) * _DEFAULT_STRIPE_BYTES)
            cuts.append(((lo - base) // rb, -(-(hi - base) // rb), lo, hi))
            lo = hi
        return cuts

    def _work(self) -> None:
        raw = np.empty(0, np.uint8)
        for job, copy, tag, base, r0, r1, lo, hi in iter(self._pieces.get, None):
            try:
                if not self._stop and self.current_io_error() is None:
                    need = (r1 - r0) * self._row_bytes + 2 * _QSPILL_ALIGN_BYTES
                    if raw.size < need:
                        raw = np.frombuffer(mmap.mmap(
                            -1, need, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS), np.uint8)
                    move = self._write_piece if self._write else self._read_piece
                    move(raw, copy, tag, base, r0, r1, lo, hi)
            except BaseException as exc:  # noqa: BLE001
                self.record_io_error(exc)
            with self._lock:
                job.left -= 1
                if job.left == 0:
                    self._t1 = time.perf_counter()
                    job.done.set()

    def _write_piece(self, raw, copy, tag, base, r0, r1, lo, hi) -> None:
        start = base + r0 * self._row_bytes
        shift = start % _QSPILL_ALIGN_BYTES       # buffer and file agree modulo the page
        rows = raw[shift:shift + (r1 - r0) * self._row_bytes].view(self._dtype)
        copy(tag, r0, r1, rows.reshape(r1 - r0, self._n_col))
        src = raw[shift + lo - start:shift + hi - start]
        a, b = _qspill_align(lo), hi // _QSPILL_ALIGN_BYTES * _QSPILL_ALIGN_BYTES
        cached = [(lo, hi)]
        if self._direct(_dispatch_pwrite_exact, src[a - lo:max(a, b) - lo], a):
            cached = [(lo, a), (b, hi)]
        for e0, e1 in cached:
            if e1 > e0:
                _dispatch_pwrite_exact(self._fd, src[e0 - lo:e1 - lo], e0, e1 - e0)
                if e1 - e0 >= _ROW_DIRECT_MIN_BYTES:
                    evict_written_range(self._fd, e0, e1 - e0)

    def _read_piece(self, raw, copy, tag, base, r0, r1, lo, hi) -> None:
        a, b = lo // _QSPILL_ALIGN_BYTES * _QSPILL_ALIGN_BYTES, _qspill_align(hi)
        if b > self._size or not self._direct(_dispatch_pread_exact, raw[:b - a], a):
            _dispatch_pread_exact(self._fd, raw[lo - a:hi - a], lo, hi - lo)
            _dispatch_fadvise_dontneed(self._fd, lo, hi - lo)
        rows = raw[lo - a:hi - a].view(self._dtype)
        copy(tag, r0, r1, rows.reshape(r1 - r0, self._n_col))

    def _direct(self, move, view, off: int) -> bool:
        """``move`` whole pages with direct I/O; False where they are few or the file system refuses."""
        fd = self._fd_direct
        if fd is None or view.nbytes < _ROW_DIRECT_MIN_BYTES:
            return False
        try:
            move(fd, view, off, view.nbytes)
            return True
        except OSError as exc:
            if exc.errno != errno.EINVAL:
                raise
            self._fd_direct = None                # not closed here: another thread may be in a call
            record_io_health("o_direct_einval_fallbacks")
            return False

    def _drain_io_workers(self) -> None:
        for _ in self._threads:
            self._pieces.put(None)
        for th in self._threads:
            th.join()
        if self._write and not self._stop and self._fd is not None and self._t0 is not None:
            sync_file_range_flush(self._fd, 0, self._size)     # the cached ends of this node's blocks

    def _release_io_resources(self) -> None:
        self._fd = self._fd_direct = None
        while self._fds:
            try:
                os.close(self._fds.pop())
            except OSError:
                pass

    def close(self, *, context_error: BaseException | None = None, agree: bool | None = None,
              suppress_error: bool = False, stage: str = "close") -> None:
        context_error = self._closing_because_of(context_error)
        first = not self._io_closed
        self._stop = self._stop or context_error is not None
        super().close(context_error=context_error, agree=agree, suppress_error=suppress_error,
                      stage=stage)
        if first and self._write and context_error is None and not suppress_error:
            _fsync_and_commit(self._path)


def _fsync_and_commit(path: str) -> None:
    """After every rank's bytes are out: rank 0 syncs the file and marks it committed."""
    from common.collectives import barrier, rank0_transaction
    from .hdf5_owner import STACK_H5PY, open_scope

    def _write():
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        with open_scope(path, STACK_H5PY, "a", where="slab_io.rows_commit"), \
                open_h5_settled(path, "a") as f:
            set_commit_state(f, True)

    barrier("slab_io.rows_commit")
    rank0_transaction(path, stage="slab_io.rows_commit", write=_write)


@functools.lru_cache(maxsize=16)
def _face_1q_update_rows_fn(mesh: Mesh):
    """Cached donated row-strip scatter into a 1-q ``P(None, 'x', 'y')`` face."""
    sh_face = NamedSharding(mesh, P(None, "x", "y"))

    @functools.partial(jax.jit, donate_argnums=(0,), out_shardings=sh_face)
    def _update(dst, strip, r0):
        return jax.lax.dynamic_update_slice_in_dim(dst, strip, r0, axis=1)

    return _update


def _read_1q_face_strip_fallback(
    slab_io,
    name: str,
    q_slot: int,
    mu_logical: int,
    mu_pad: int,
    mesh: Mesh,
    *,
    dtype=np.complex128,
    strip_bytes: int = _DEFAULT_STRIP_BYTES,
) -> jax.Array:
    """L3-native strip-chunked 1-q 3D face ``read_slab`` fallback (<= ``strip_bytes``/rank)."""
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    dt = np.dtype(dtype)
    q_i = int(q_slot)
    mu_l = int(mu_logical)
    mu_p = int(mu_pad)
    ml = mu_p // px
    nl = mu_p // py
    local_bytes = ml * nl * int(dt.itemsize)
    if local_bytes <= int(strip_bytes):
        return slab_io.read_slab(
            name,
            shape=(1, mu_p, mu_p),
            valid_shape=(1, mu_l, mu_l),
            offset=(q_i, 0, 0),
            dtype=dt,
            mesh=mesh,
            partition_spec=P(None, "x", "y"),
        )
    row_bytes_per_rank = max(1, nl * int(dt.itemsize))
    rows_per_rank = max(1, int(strip_bytes) // row_bytes_per_rank)
    rows_global = max(px, (rows_per_rank * px // px) * px)
    if rows_global >= mu_p:
        return slab_io.read_slab(
            name,
            shape=(1, mu_p, mu_p),
            valid_shape=(1, mu_l, mu_l),
            offset=(q_i, 0, 0),
            dtype=dt,
            mesh=mesh,
            partition_spec=P(None, "x", "y"),
        )
    # Chunk along axis 1 in px-divisible strips and scatter into a preallocated
    # face via cached donated dynamic_update_slice (deleting each strip immediately).
    from common.collectives import device_put_process_local_cached

    rep = NamedSharding(mesh, P())
    upd_fn = _face_1q_update_rows_fn(mesh)
    out = _face_zeros_1q_program(mesh, mu_p, dt)()
    try:
        for r0 in range(0, mu_p, rows_global):
            r_cnt = min(rows_global, mu_p - r0)
            r_valid = max(0, min(r_cnt, mu_l - r0))
            st = slab_io.read_slab(
                name,
                shape=(1, r_cnt, mu_p),
                valid_shape=(1, r_valid, mu_l),
                offset=(q_i, r0, 0),
                dtype=dt,
                mesh=mesh,
                partition_spec=P(None, "x", "y"),
            )
            try:
                r0_dev = device_put_process_local_cached(np.int32(r0), rep)
                out = upd_fn(out, st, r0_dev)
                out.block_until_ready()
            finally:
                if isinstance(st, jax.Array) and not st.is_deleted():
                    st.delete()
        return out
    except BaseException:
        if isinstance(out, jax.Array) and not out.is_deleted():
            out.delete()
        raise


# ---------------------------------------------------------------------------
# Re-exports of rank-local disk spill containers (owned by file_io._disk_spill)
# ---------------------------------------------------------------------------

from ._disk_spill import (  # noqa: E402, F401
    QDiskSpill,
    ZDiskSpill,
    _DEFAULT_QSPILL_STRIP_BYTES,
    _DEFAULT_ZSPILL_COALESCE_BYTES,
    _DIAG_CLUSTER_GAP_BYTES,
    _DIAG_CLUSTER_MAX_BYTES,
    _MAX_ZSPILL_COALESCE_BYTES,
    _QSPILL_RMW_STRIP_BYTES,
    _ZSPILL_SUBSTRIPE_ATOM_BYTES,
    _ZDiskSpillTilePrefetcher,
    _diag_byte_clusters,
    _qspill_ordered_local_devices,
    _qspill_resolve_local_shape,
    _qspill_write_box_worker,
    _qspill_write_cols_worker,
    _resolve_zspill_coalesce_bytes,
    _zspill_read_1q_window_chunk_worker,
    _zspill_read_multiq_tile_chunk_worker,
)

__all__ = [
    "AsyncContiguousH5RowPrefetcher",
    "PrefetchToken",
    "QDiskSpill",
    "SlabContigHandle",
    "SlabPrefetcher",
    "SlabRowStream",
    "ZDiskSpill",
    "_ContigMultiDatasetWriter",
    "_DEFAULT_QSPILL_STAGE_BYTES",
    "_DEFAULT_QSPILL_STRIP_BYTES",
    "_DEFAULT_STRIPE_BYTES",
    "_DEFAULT_STRIP_BYTES",
    "_DEFAULT_ZSPILL_COALESCE_BYTES",
    "_MAX_CONTIG_STRIP_BYTES",
    "_QSPILL_ALIGN_BYTES",
    "_agree_host_avail_bytes",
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
    "_rank_local_stripe_policy",
    "commit_posix_h5_file",
    "create_contiguous_3d_dataset_early_alloc",
    "create_contiguous_datasets_early_alloc",
    "create_early_alloc_dataset_on_h5",
    "file_chunk_sha256_rows",
    "probe_contiguous_3d_dataset",
    "probe_contiguous_dataset",
    "probe_contiguous_nd_datasets",
]


