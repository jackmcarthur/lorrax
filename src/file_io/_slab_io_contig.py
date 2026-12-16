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

import functools
import hashlib
import itertools
import math
import os
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Sequence

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from ._rank_local_scratch import (
    CollectiveIOGuard,
    RankLocalScratchFile,
    RankLocalScratchMixin,
    SerialLane,
    _ALIGN_BYTES as _QSPILL_ALIGN_BYTES,
    _DEFAULT_STAGE_BYTES as _DEFAULT_QSPILL_STAGE_BYTES,
    _DEFAULT_STRIPE_BYTES,
    _POSIX_IO_CHUNK_BYTES,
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
    _get_shared_stripe_pool,
    acquire_shared_stripe_pool,
    align_bytes as _qspill_align,
    detach_host_array,
    evict_written_range,
    fadvise_dontneed as _qspill_fadvise_dontneed,
    fadvise_willneed as _qspill_fadvise_willneed,
    release_shared_stripe_pool,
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


def _is_native_byteorder(dtype) -> bool:
    bo = np.dtype(dtype).byteorder
    if bo in ("=", "|"):
        return True
    return bo == ("<" if sys.byteorder == "little" else ">")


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
                        for k, v in attrs_dict.items():
                            existing.attrs[k] = np.asarray(v) if isinstance(v, (tuple, list)) else v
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
                    for k, v in attrs_dict.items():
                        existing.attrs[k] = np.asarray(v) if isinstance(v, (tuple, list)) else v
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
    for k, v in attrs_dict.items():
        ds.attrs[k] = np.asarray(v) if isinstance(v, (tuple, list)) else v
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
    s_sharding = getattr(sdata, "sharding", None)
    for c_idx, pos_t in enumerate(itertools.product(*ranges)):
        sub_cnt = tuple(min(sizes_t[d], full_shape[d] - pos_t[d]) for d in range(ndim))
        clamped = tuple(min(pos_t[d], full_shape[d] - sizes_t[d]) for d in range(ndim))
        inner_off = tuple(pos_t[d] - clamped[d] for d in range(ndim))
        starts_np = np.asarray(clamped, dtype=np.int32)
        if s_sharding is not None:
            from common.collectives import device_put_process_local as _dppl
            starts_dev = _dppl(starts_np, s_sharding)
        else:
            starts_dev = starts_np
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
    from .hdf5_owner import STACK_H5PY, open_scope

    path_s = os.fspath(path)
    attrs_map = dict(attrs_by_name or {})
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
                except OSError:
                    pass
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
    from jax import shard_map

    py = int(mesh_xy.shape["y"])
    sc = int(s_chunk)
    rl = int(r_loc)

    def _local(dst, strip, step_eff):
        if py > 1:
            y_tile = jax.lax.all_to_all(strip, "y", split_axis=2, concat_axis=1, tiled=True)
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
            return jax.lax.all_to_all(y_tile, "y", split_axis=1, concat_axis=2, tiled=True)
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
            return jax.lax.all_to_all(y_tile, "y", split_axis=1, concat_axis=3, tiled=True)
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
    from jax import shard_map

    py = int(mesh_xy.shape["y"])
    sc = int(s_chunk)
    rl = int(r_loc)

    def _local(dst, strip, k_eff, step_eff):
        if py > 1:
            y_tile = jax.lax.all_to_all(strip, "y", split_axis=3, concat_axis=1, tiled=True)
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
        self._io_threads = max(1, int(io_threads))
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
) -> tuple[int, int]:
    """Write an arbitrary N-D contiguous/strided hyperslab box from ``buf`` to disk.

    Returns ``(min_off, total_span_bytes)`` covering the written byte range.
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
        self._io_threads = max(1, int(io_threads))
        self._strip_bytes = int(strip_bytes)
        self._stripe_bytes = max(4096, int(stripe_bytes))
        self._as_numpy = bool(as_numpy)
        self._is_cpu = any(getattr(d, "platform", "cpu") == "cpu" for d in self._mesh.local_devices)

        self._mode: str = "fallback"  # "row3d" | "face4d" | "nd" | "fallback"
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
                if (int(min_face_bytes) <= 0 or one_k_bytes > float(min_face_bytes)) and (
                    agreed_avail is None or agreed_avail >= 1.5 * one_k_bytes
                ):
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


class SlabContigHandle:
    """Rank-local contiguous N-D POSIX handle for zero-GPU-bounce NumPy block reads/writes.

    Owned and created exclusively by :meth:`file_io.slab_io.SlabIO.open_contig_local`.
    Used by ``DiskPoleStore`` for zero-bounce strip scans and dirty-strip-only rewrites.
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

    def read_block(
        self,
        name: str,
        offset: Sequence[int],
        shape: Sequence[int],
        *,
        stripe_pool: ThreadPoolExecutor | None = None,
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
        )
        return out if len(req_sh) == ndim else out.reshape(req_sh)

    def write_block(self, name: str, offset: Sequence[int], arr: np.ndarray) -> None:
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
        _write_nd_local_box(
            self._fd,
            buf,
            file_offset=file_off,
            ds_shape=ds_sh,
            byte_strides=strides,
            itemsize=int(dt.itemsize),
            box_offset=off_t,
            valid_cnt=sh_t,
        )

    def fsync(self) -> None:
        if self._fd is not None and self.mode != "r":
            os.fsync(self._fd)

    def close(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "SlabContigHandle":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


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
        self._io_threads = max(1, int(io_threads))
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
        self._fd: int | None = _open_fd_agreed(
            self._path, os.O_RDWR, stage="slab_io.contig_writer_open",
        )
        try:
            self._lane: SerialLane | None = SerialLane(_get_shared_io_pool)
            pool = acquire_shared_stripe_pool()
            self._pool_ref_held = True
            self._stripe_pool: ThreadPoolExecutor | None = (
                pool if self._io_threads > 1 else None
            )
        except BaseException:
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
        self._trailing_dirty: tuple[int, int] | None = None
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
        if int(nbytes) <= 0:
            return
        sync_file_range_kick(fd, off, nbytes)
        with self._trailing_lock:
            prev = self._trailing_dirty
            self._trailing_dirty = (int(off), int(nbytes))
        if prev is not None:
            evict_written_range(fd, prev[0], prev[1])

    def _flush_trailing_eviction(self) -> None:
        fd = self._fd
        with self._trailing_lock:
            prev = self._trailing_dirty
            self._trailing_dirty = None
        if prev is not None and fd is not None:
            evict_written_range(fd, prev[0], prev[1])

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
            self._flush_trailing_eviction()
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
        if int(arr.shape[3]) < int(ds_sh[3]):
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
            if len(v_t) != 4 or v_t[2] != int(ds_sh[2]) or v_t[3] != int(ds_sh[3]):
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
                lo = None
                hi = 0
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
                    lo = off if lo is None else min(lo, off)
                    hi = max(hi, off + nb)
                if lo is not None and hi > lo:
                    self._trailing_evict_range(fd, lo, hi - lo)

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
    ) -> None:
        """Stage a 4D ``(k, b, s, mu)`` ``P(None, 'x', None, 'y')`` face via ``'y'``-only strips & pwrite async."""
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

        band_pad_bytes = max(1, s_sz * mu_p * itemsize)
        strip_cap = min(self._strip_bytes, _DEFAULT_STRIP_BYTES)
        s_chunk = max(1, min(r_loc, strip_cap // band_pad_bytes))
        gather = _contig_strip_gather_y_4d_program(self._mesh, s_chunk, r_loc, b_loc)
        slice_1k = _slice_1k_4d_program(self._mesh) if int(arr.shape[0]) > 1 else None
        rep_sh = NamedSharding(self._mesh, P())
        dev_to_buf = {dev: (n_valid, buf) for dev, _, n_valid, buf in bufs}
        band_disk_bytes = int(strides[1])

        try:
            for ik in range(k_valid):
                self._drain_pending_sticky()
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
                                    _parallel_copy_2d(
                                        buf[step_eff : step_eff + take].reshape(take * s_sz, mu_l),
                                        host_sl[0, :take, :, :mu_l].reshape(take * s_sz, mu_l),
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
                        lo = None
                        hi = 0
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
                            lo = off if lo is None else min(lo, off)
                            hi = max(hi, off + nb)
                        if lo is not None and hi > lo:
                            self._trailing_evict_range(fd, lo, hi - lo)

                    self._pending_fut = self._lane.submit(_do_pwrite_4d)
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
                lo = None
                hi = 0
                for host_arr, box_off, vcnt in items_snap:
                    r_lo, r_nb = _write_nd_local_box(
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
                    )
                    if r_nb > 0:
                        lo = r_lo if lo is None else min(lo, r_lo)
                        hi = max(hi, r_lo + r_nb)
                if lo is not None and hi > lo:
                    self._trailing_evict_range(fd, lo, hi - lo)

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
            lo = None
            hi = 0
            for file_off, ds_sh, strides, itemsize, off_t, buf in work:
                r_lo, r_nb = _write_nd_local_box(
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
                )
                if r_nb > 0:
                    lo = r_lo if lo is None else min(lo, r_lo)
                    hi = max(hi, r_lo + r_nb)
            if lo is not None and hi > lo:
                self._trailing_evict_range(fd, lo, hi - lo)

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
        if self.can_write_4d_face(rname, value, offset=offset, valid_shape=valid_shape):
            self.write_4d_face(
                rname,
                value,
                offset=offset,
                valid_shape=valid_shape,
                delete=delete,
                overlap=overlap,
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
        first_close = not self._io_closed
        if first_close:
            self._drain_pending_sticky()
            if ctx_err is None and self.current_io_error() is None:
                self._flush_trailing_eviction()
            else:
                with self._trailing_lock:
                    self._trailing_dirty = None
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
# QDiskSpill: single reusable rank-local async POSIX scratch spill
# ---------------------------------------------------------------------------

_DEFAULT_QSPILL_STRIP_BYTES = 256 * 1024 * 1024  # 256 MiB double-buffered strip
_QSPILL_RMW_STRIP_BYTES = 64 * 1024 * 1024       # 64 MiB contiguous strip cap for scattered/box RMW
_DIAG_CLUSTER_GAP_BYTES = 256 * 1024             # 256 KiB sparse gap threshold for diag clustering
_DIAG_CLUSTER_MAX_BYTES = 16 * 1024 * 1024       # 16 MiB max contiguous cluster for sparse diag I/O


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

    def _pwrite_par(buf, off, nb, pool):
        if scratch is not None:
            scratch._pwrite_direct_aware(fd, buf, off, nb, stripe_pool=pool, evict=False)
        else:
            _dispatch_pwrite_parallel(fd, buf, off, nb, stripe_pool=pool)

    def _pread_par(buf, off, nb, pool):
        if scratch is not None:
            scratch._pread_direct_aware(fd, buf, off, nb, stripe_pool=pool)
        else:
            _dispatch_pread_parallel(fd, buf, off, nb, stripe_pool=pool)

    if c0 == 0 and w == nc_tot:
        arr_c = arr_2d if arr_2d.flags.c_contiguous else np.ascontiguousarray(arr_2d)
        off = int(base_off) + int(r0) * int(nc_tot) * int(itemsize)
        _pwrite_par(arr_c, off, h * w * int(itemsize), stripe_pool)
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
            _pread_par(strip, strip_off, strip_nb, stripe_pool)
            strip[:, c0_i:c1_i] = arr_2d[i0:i1]
            _pwrite_par(strip, strip_off, strip_nb, stripe_pool)
        return
    for i in range(h):
        row_arr = arr_2d[i]
        if not row_arr.flags.c_contiguous:
            row_arr = np.ascontiguousarray(row_arr)
        row_off = int(base_off) + (int(r0) + i) * row_stride + col_off
        if scratch is not None:
            scratch._pwrite_direct_aware(fd, row_arr, row_off, row_bytes, stripe_pool=None, evict=False)
        else:
            _dispatch_pwrite_exact(fd, row_arr, row_off, row_bytes)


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

    def _pwrite_par(buf, off, nb, pool):
        if scratch is not None:
            scratch._pwrite_direct_aware(fd, buf, off, nb, stripe_pool=pool, evict=False)
        else:
            _dispatch_pwrite_parallel(fd, buf, off, nb, stripe_pool=pool)

    def _pread_par(buf, off, nb, pool):
        if scratch is not None:
            scratch._pread_direct_aware(fd, buf, off, nb, stripe_pool=pool)
        else:
            _dispatch_pread_parallel(fd, buf, off, nb, stripe_pool=pool)

    row_stride = int(nc_tot) * int(itemsize)
    if len(col_runs) == 1:
        s0, s1, d0, d1 = col_runs[0]
        if d0 == 0 and d1 == int(nc_tot) and s0 == 0 and s1 == int(arr_2d.shape[1]):
            arr_c = arr_2d if arr_2d.flags.c_contiguous else np.ascontiguousarray(arr_2d)
            off = int(base_off) + int(r0) * row_stride
            _pwrite_par(arr_c, off, h * row_stride, stripe_pool)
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
            _pread_par(strip, strip_off, strip_nb, stripe_pool)
            if use_fancy:
                strip[:, dst_idx] = arr_2d[i0:i1, src_idx]
            else:
                src_strip = arr_2d[i0:i1]
                for s0, s1, d0, d1 in col_runs:
                    strip[:, int(d0):int(d1)] = src_strip[:, int(s0):int(s1)]
            _pwrite_par(strip, strip_off, strip_nb, stripe_pool)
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
                _dispatch_pwrite_exact(fd, seg, seg_off, seg_nb)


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
        n_elem = 1
        for s in self.local_shape:
            n_elem *= int(s)
        self.dev_slot_bytes = int(n_elem) * int(dt.itemsize)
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
    def _in_flight_write_bytes(self) -> int:
        return self._scratch.in_flight_write_bytes

    @property
    def nbytes_host(self) -> int:
        total = self._scratch.in_flight_write_bytes
        pf = self._prefetch_state
        if pf is not None:
            buf_map = pf[-1]
            for arr in buf_map.values():
                total += int(getattr(arr, "nbytes", 0))
        return total

    def slot_valid(self, q_idx: int) -> bool:
        q_i = int(q_idx)
        return (not self._scratch.closed) and 0 <= q_i < len(self._slot_valid) and bool(self._slot_valid[q_i])

    def is_deleted(self) -> bool:
        return self._scratch.closed or (not any(self._slot_valid))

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
        fut = pf[2] if pf[0] == "full" else pf[4]
        self._scratch.finish_read_future(fut, agree=False, raise_err=False)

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
        spec = getattr(sharding, "spec", None)
        if spec is not None and len(spec) > 0 and spec[0] is not None:
            raise ValueError(
                f"QDiskSpill requires an unsharded leading q axis (spec[0] is None), "
                f"got PartitionSpec {spec!r}"
            )
        shape_t = tuple(int(s) for s in shape)
        dt = np.dtype(dtype)
        if not _is_native_byteorder(dt):
            raise ValueError(f"QDiskSpill requires native-endian dtype, got {dt}")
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
        q_i = int(q_idx)
        if q_i < 0 or q_i >= int(self.shape[0]):
            raise IndexError(f"QDiskSpill.put_async q={q_i} out of bounds for nq={self.shape[0]}")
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
        self._scratch.submit_write_segments(
            writes,
            evict=True,
            budget_cap=max(self.max_stage_bytes, total_bytes),
        )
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
        q_i = int(q_idx)
        if q_i < 0 or q_i >= int(self.shape[0]):
            raise IndexError(f"QDiskSpill.put_strip_async q={q_i} out of bounds for nq={self.shape[0]}")
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        if dev_idx < 0 or dev_idx >= len(self.local_devices):
            raise IndexError(
                f"QDiskSpill.put_strip_async dev_idx={dev_idx} out of bounds for "
                f"n_local_devices={len(self.local_devices)}"
            )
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
        self._scratch.submit_write_segments(
            ((off, arr_c, nb),),
            evict=True,
            budget_cap=self.max_stage_bytes,
        )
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
        q_i = int(q_idx)
        if q_i < 0 or q_i >= int(self.shape[0]):
            raise IndexError(f"QDiskSpill.put_subtile_async q={q_i} out of bounds for nq={self.shape[0]}")
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        if dev_idx < 0 or dev_idx >= len(self.local_devices):
            raise IndexError(
                f"QDiskSpill.put_subtile_async dev_idx={dev_idx} out of bounds for "
                f"n_local_devices={len(self.local_devices)}"
            )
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

        self._scratch.submit_write_fn(lo, hi, nb, _worker, budget_cap=self.max_stage_bytes)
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
        nq_max = int(self.shape[0])
        n_devs = len(self.local_devices)
        prepared: list[tuple[int, int, int, int, int, int, np.ndarray]] = []
        lo_all: int | None = None
        hi_all = 0
        total_nb = 0
        max_item_nb = 0
        seen_qs: set[int] = set()
        for q_idx, dev, r0, c0, host_2d in items:
            q_i = int(q_idx)
            if q_i < 0 or q_i >= nq_max:
                raise IndexError(
                    f"QDiskSpill.put_subtile_batch_async q={q_i} out of bounds for nq={nq_max}"
                )
            dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
            if dev_idx < 0 or dev_idx >= n_devs:
                raise IndexError(
                    f"QDiskSpill.put_subtile_batch_async dev_idx={dev_idx} out of bounds for "
                    f"n_local_devices={n_devs}"
                )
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
        self._scratch.submit_write_fn(lo_all, hi_all, total_nb, _worker, budget_cap=self.max_stage_bytes)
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
        q_i = int(q_idx)
        if q_i < 0 or q_i >= int(self.shape[0]):
            raise IndexError(f"QDiskSpill.put_cols_async q={q_i} out of bounds for nq={self.shape[0]}")
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        if dev_idx < 0 or dev_idx >= len(self.local_devices):
            raise IndexError(
                f"QDiskSpill.put_cols_async dev_idx={dev_idx} out of bounds for "
                f"n_local_devices={len(self.local_devices)}"
            )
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

        self._scratch.submit_write_fn(lo, hi, nb, _worker, budget_cap=self.max_stage_bytes)
        self._deferred_evict_slots.add(q_i)
        self._slot_valid[q_i] = True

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
            except BaseException as exc:  # noqa: BLE001
                self._scratch.record_err(exc)
        else:
            strip_cap = max(
                int(self.dtype.itemsize),
                min(_DEFAULT_QSPILL_STRIP_BYTES, self.max_stage_bytes // 2) // max(1, len(self.local_devices)),
            )
            if len(self.local_shape) >= 2 and int(self.local_shape[1]) > 1:
                row_bytes = max(1, self.dev_slot_bytes // int(self.local_shape[1]))
                s_rows = max(1, min(int(self.local_shape[1]), strip_cap // row_bytes))
                st_shape = (1, s_rows, *self.local_shape[2:])
            else:
                st_shape = self.local_shape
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
            except BaseException as exc:  # noqa: BLE001
                self._scratch.record_err(exc)

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict:
        """Read full slot ``q_idx`` into ``{dev: np.ndarray}``, consuming any pending prefetch."""
        q_i = int(q_idx)
        if q_i < 0 or q_i >= int(self.shape[0]):
            raise IndexError(f"QDiskSpill.get_slot_host q={q_i} out of bounds for nq={self.shape[0]}")
        if self._scratch.closed:
            raise RuntimeError(f"QDiskSpill slot q={q_i} is already closed")
        if (not self._slot_valid[q_i]) and self._scratch.worker_err is None:
            raise RuntimeError(f"QDiskSpill slot q={q_i} is unallocated or was already released")
        self._wait_slot_writes(q_i)
        pf = self._prefetch_state
        if pf is not None and pf[0] == "full" and int(pf[1]) == q_i:
            self._prefetch_state = None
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
        q_i = int(q_idx)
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
            return ("from_full", q_i, off_i, sh_t, pf[2], pf[3])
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
        q_i = int(q_idx)
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        self._wait_slot_writes(q_i)
        fd = self._scratch.fd
        rows = np.asarray(r_idx, dtype=np.int64).reshape(-1)
        cols = np.asarray(c_idx, dtype=np.int64).reshape(-1)
        n_el = int(rows.size)
        total = 0.0
        if self._scratch.worker_err is None and fd is not None and self._slot_valid[q_i] and n_el > 0:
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
        q_i = int(q_idx)
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        self._drop_prefetch(only_q=q_i)
        lo_slot, hi_slot = self._slot_byte_range(q_i)
        self._scratch.wait_reads_overlapping(lo_slot, hi_slot)
        self._wait_slot_writes(q_i)
        fd = self._ensure_open(record_err=True) if self._scratch.worker_err is None else None
        rows = np.asarray(r_idx, dtype=np.int64).reshape(-1)
        cols = np.asarray(c_idx, dtype=np.int64).reshape(-1)
        n_el = int(rows.size)
        if self._scratch.worker_err is None and fd is not None and n_el > 0:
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

_DEFAULT_ZSPILL_COALESCE_BYTES = 256 * 1024 * 1024  # 256 MiB base 1-q k_gt coalesce cap
_MAX_ZSPILL_COALESCE_BYTES = 1024 * 1024 * 1024     # 1 GiB max 1-q k_gt coalesce cap
_ZSPILL_SUBSTRIPE_ATOM_BYTES = 8 * 1024 * 1024      # 8 MiB sub-stripe atom threshold


def _resolve_zspill_coalesce_bytes(
    coalesce_bytes: int,
    *,
    atom_bytes: int,
    host_avail_bytes: float | None = None,
) -> int:
    """Decouple ``ZDiskSpill`` coalescer cap from the 256 MiB per-tile ``g_disk_cap``.

    Respects explicit sub-256 MiB overrides verbatim.  Otherwise, when per-batch
    ``atom_bytes < 8 MiB`` (sub-stripe seeks), scales the coalescer cap up to
    ``min(1 GiB, max(256 MiB, int(0.10 * host_avail)))`` so ``k_gt > 1`` coalesces
    adjacent G-tiles while keeping host RAM strictly bounded.
    """
    base = max(1, int(coalesce_bytes))
    if base < _DEFAULT_ZSPILL_COALESCE_BYTES or int(atom_bytes) >= _ZSPILL_SUBSTRIPE_ATOM_BYTES:
        return base
    avail: float | None = host_avail_bytes
    if avail is None:
        try:
            from common.gpu_utils import host_bytes_per_process
            avail = float(host_bytes_per_process(1.0))
        except Exception:
            avail = None
    if avail is None or not math.isfinite(float(avail)) or float(avail) <= 0.0:
        return base
    scaled = min(_MAX_ZSPILL_COALESCE_BYTES, max(_DEFAULT_ZSPILL_COALESCE_BYTES, int(0.10 * float(avail))))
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
    """Pure-POSIX worker reading Layout-C contiguous ``k_gt`` tiles ``[t0, t0+k_gt)`` for fixed ``q_i``.

    Each ``dst`` has shape ``(n_batch, k_gt, c, g_tile)`` C-contiguous, so
    ``dst[beta]`` is one contiguous ``k_gt * atom_bytes`` buffer matching the
    exact on-disk slice ``(beta, q_i, t0:t0+k_gt, :, :)`` (1 pread per batch).
    """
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
            _dispatch_pread_exact(fd, dst[beta], off, win_bytes)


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
                _dispatch_pread_exact(fd, dst[0, beta], off, int(atom_bytes))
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
                _dispatch_pread_exact(fd, tmp, dev_base, q_tot_bytes)
                for iq in range(int(Q)):
                    np.copyto(dst[iq, beta], tmp[iq])
            else:
                for iq in range(int(Q)):
                    off = dev_base + iq * int(q_slab_bytes) + t_off
                    _dispatch_pread_exact(fd, dst[iq, beta], off, int(atom_bytes))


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
    batch slot 4 KiB-aligned (``batch_stride_bytes``):
    - Pass-1 write & Pass-2..M RMW stream through ONE contiguous sequential
      region per batch (``batch_bytes = Q * n_Gt * c * g_tile * 16``).
    - 1-``q`` ``V_q`` reads (``for q: for t:``) see all ``t = 0..n_Gt-1`` for a
      given ``(beta, q)`` contiguously, enabling ``k_gt``-tile coalesced
      ``<= 256 MiB`` reads (parallelized across batches when ``n_batch > 1`` AND
      across 64 MiB byte-stripes on the shared stripe pool when ``n_batch == 1``).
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
            self._batch_written[beta_i] = True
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
        self._scratch.submit_write_segments(
            ((file_off, arr_c, nb),),
            evict=True,
            budget_cap=self.max_stage_bytes,
        )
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
        win_bytes = int(k_gt) * self.atom_bytes
        futs: list[Future] = []
        try:
            if self.n_batch == 1 and written_snap[0] and int(io_threads) > 1 and win_bytes > _DEFAULT_STRIPE_BYTES:
                # Parallelize large single-batch 1-q windows by byte-striping directly onto shared pool.
                qt_off = int(q_i) * self.q_slab_bytes + int(t0) * self.atom_bytes
                step = _DEFAULT_STRIPE_BYTES
                for dev_idx, dst in dev_bufs:
                    mv = memoryview(dst[0]).cast("B")
                    base_off = dev_idx * self.dev_batch_stride_bytes + qt_off
                    for pos in range(0, win_bytes, step):
                        cnt = min(step, win_bytes - pos)
                        sub = np.frombuffer(mv[pos : pos + cnt], dtype=np.uint8)
                        futs.append(pool.submit(_dispatch_pread_exact, fd, sub, base_off + pos, cnt))
            else:
                chunks = self._tile_chunks(max(1, int(io_threads)))
                for b0, b1 in chunks:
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
                    or (threads > 1 and self.n_batch == 1 and self.atom_bytes > _DEFAULT_STRIPE_BYTES)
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

        buf_map: dict = {}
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
    "AsyncContiguousH5RowPrefetcher",
    "PrefetchToken",
    "QDiskSpill",
    "SlabContigHandle",
    "SlabPrefetcher",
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


