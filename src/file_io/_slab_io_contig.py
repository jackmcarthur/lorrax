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

import atexit
import functools
import hashlib
import itertools
import math
import os
import sys
import tempfile
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Sequence

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .commit_state import (
    assert_committed,
    open_h5_settled,
    prestripe_new_file,
    rank0_read_payload,
    set_commit_state,
)

_POSIX_IO_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB per syscall (16x Lustre 1 MiB stripe)
_DEFAULT_STRIPE_BYTES = 64 * 1024 * 1024  # 64 MiB per parallel POSIX stripe
_DEFAULT_STRIP_BYTES = 256 * 1024 * 1024  # 256 MiB GPU H2D/D2H strip cap


def _is_native_byteorder(dtype) -> bool:
    bo = np.dtype(dtype).byteorder
    if bo in ("=", "|"):
        return True
    return bo == ("<" if sys.byteorder == "little" else ">")


def _pread_exact(fd: int, dst_arr: np.ndarray, file_offset: int, nbytes: int) -> None:
    """Read exactly ``nbytes`` bytes from ``fd`` at ``file_offset`` into ``dst_arr`` (zero-copy)."""
    if nbytes <= 0:
        return
    mv = memoryview(dst_arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"_pread_exact: buffer too small ({mv.nbytes} < {nbytes})")
    use_preadv = hasattr(os, "preadv")
    pos = 0
    while pos < nbytes:
        want = min(_POSIX_IO_CHUNK_BYTES, nbytes - pos)
        if use_preadv:
            got = os.preadv(fd, [mv[pos : pos + want]], file_offset + pos)
            if got <= 0:
                raise EOFError(
                    f"Short POSIX preadv at offset {file_offset + pos} "
                    f"(read {pos}/{nbytes} bytes)"
                )
            pos += got
        else:
            chunk = os.pread(fd, want, file_offset + pos)
            if not chunk:
                raise EOFError(
                    f"Short POSIX pread at offset {file_offset + pos} "
                    f"(read {pos}/{nbytes} bytes)"
                )
            mv[pos : pos + len(chunk)] = chunk
            pos += len(chunk)


def _pwrite_exact(fd: int, src_arr: np.ndarray, file_offset: int, nbytes: int) -> None:
    """Write exactly ``nbytes`` bytes from ``src_arr`` to ``fd`` at ``file_offset`` (zero-copy)."""
    if nbytes <= 0:
        return
    mv = memoryview(src_arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"_pwrite_exact: buffer too small ({mv.nbytes} < {nbytes})")
    use_pwritev = hasattr(os, "pwritev")
    pos = 0
    while pos < nbytes:
        want = min(_POSIX_IO_CHUNK_BYTES, nbytes - pos)
        if use_pwritev:
            put = os.pwritev(fd, [mv[pos : pos + want]], file_offset + pos)
        else:
            put = os.pwrite(fd, mv[pos : pos + want], file_offset + pos)
        if put <= 0:
            raise OSError(
                f"Short POSIX pwrite at offset {file_offset + pos} "
                f"(wrote {pos}/{nbytes} bytes)"
            )
        pos += put


_ORIG_PREAD_EXACT = _pread_exact
_ORIG_PWRITE_EXACT = _pwrite_exact


def _dispatch_pread_exact(fd: int, dst_arr: np.ndarray, file_offset: int, nbytes: int) -> None:
    """Invoke ``_pread_exact``, honoring monkeypatches on either ``_slab_io_contig`` or ``restart_bundle``."""
    if _pread_exact is not _ORIG_PREAD_EXACT:
        return _pread_exact(fd, dst_arr, file_offset, nbytes)
    rb = sys.modules["file_io.restart_bundle"] if "file_io.restart_bundle" in sys.modules else None
    patched_pread = getattr(rb, "_pread_exact", None) if rb is not None else None
    if patched_pread is not None and patched_pread is not _ORIG_PREAD_EXACT:
        return patched_pread(fd, dst_arr, file_offset, nbytes)
    return _ORIG_PREAD_EXACT(fd, dst_arr, file_offset, nbytes)


def _dispatch_pwrite_exact(fd: int, src_arr: np.ndarray, file_offset: int, nbytes: int) -> None:
    """Invoke ``_pwrite_exact``, honoring monkeypatches on either ``_slab_io_contig`` or ``restart_bundle``."""
    if _pwrite_exact is not _ORIG_PWRITE_EXACT:
        return _pwrite_exact(fd, src_arr, file_offset, nbytes)
    rb = sys.modules["file_io.restart_bundle"] if "file_io.restart_bundle" in sys.modules else None
    patched_pwrite = getattr(rb, "_pwrite_exact", None) if rb is not None else None
    if patched_pwrite is not None and patched_pwrite is not _ORIG_PWRITE_EXACT:
        return patched_pwrite(fd, src_arr, file_offset, nbytes)
    return _ORIG_PWRITE_EXACT(fd, src_arr, file_offset, nbytes)


def _pread_parallel(
    fd: int,
    dst_arr: np.ndarray,
    file_offset: int,
    nbytes: int,
    *,
    stripe_pool: ThreadPoolExecutor | None = None,
    stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
) -> None:
    """Read ``nbytes`` using parallel stripe ``os.pread`` when large, draining all futures on error."""
    if nbytes <= 0:
        return
    if stripe_pool is None or nbytes <= int(stripe_bytes):
        _dispatch_pread_exact(fd, dst_arr, file_offset, nbytes)
        return
    mv = memoryview(dst_arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"_pread_parallel: buffer too small ({mv.nbytes} < {nbytes})")
    step = max(4096, int(stripe_bytes))
    futs = []
    try:
        for pos in range(0, nbytes, step):
            cnt = min(step, nbytes - pos)
            sub = np.frombuffer(mv[pos : pos + cnt], dtype=np.uint8)
            futs.append(stripe_pool.submit(_dispatch_pread_exact, fd, sub, file_offset + pos, cnt))
        first_err = None
        for fut in futs:
            try:
                fut.result()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
    finally:
        if futs:
            wait(futs)


def _pwrite_parallel(
    fd: int,
    src_arr: np.ndarray,
    file_offset: int,
    nbytes: int,
    *,
    stripe_pool: ThreadPoolExecutor | None = None,
    stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
) -> None:
    """Write ``nbytes`` using parallel stripe ``os.pwrite`` when large, draining all futures on error."""
    if nbytes <= 0:
        return
    if stripe_pool is None or nbytes <= int(stripe_bytes):
        _dispatch_pwrite_exact(fd, src_arr, file_offset, nbytes)
        return
    mv = memoryview(src_arr).cast("B")
    if mv.nbytes < nbytes:
        raise ValueError(f"_pwrite_parallel: buffer too small ({mv.nbytes} < {nbytes})")
    step = max(4096, int(stripe_bytes))
    futs = []
    try:
        for pos in range(0, nbytes, step):
            cnt = min(step, nbytes - pos)
            sub = np.frombuffer(mv[pos : pos + cnt], dtype=np.uint8)
            futs.append(stripe_pool.submit(_dispatch_pwrite_exact, fd, sub, file_offset + pos, cnt))
        first_err = None
        for fut in futs:
            try:
                fut.result()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
    finally:
        if futs:
            wait(futs)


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
                    break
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
) -> int:
    """Create (or reuse in place) a raw contiguous native-endian dataset with ``ALLOC_TIME_EARLY``.

    Returns the dataset's raw byte offset inside the HDF5 file (``>= 0``).
    Preserves P2-1 anti-bloat by reusing an already-allocated raw contiguous
    dataset with identical shape/dtype instead of deleting and re-appending.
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
        reused_off = -1
        if reuse_matching and isinstance(existing, h5py.Dataset):
            try:
                ed_dcpl = existing.id.get_create_plist()
                ed_layout = ed_dcpl.get_layout()
                ed_nfilters = ed_dcpl.get_nfilters()
                ed_dt = np.dtype(existing.dtype)
                ed_sh = tuple(int(s) for s in existing.shape)
                ed_off = int(existing.id.get_offset())
                if (
                    ed_layout == h5py.h5d.CONTIGUOUS
                    and ed_nfilters == 0
                    and _is_native_byteorder(ed_dt)
                    and ed_dt == dt
                    and ed_sh == sh
                    and ed_off >= 0
                ):
                    reused_off = ed_off
            except Exception:  # noqa: BLE001
                reused_off = -1
        if reused_off >= 0:
            for k, v in attrs_dict.items():
                existing.attrs[k] = np.asarray(v) if isinstance(v, (tuple, list)) else v
            f.flush()
            return reused_off
        del f[dataset_name]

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
        off = int(dset_id.get_offset())
    finally:
        dset_id.close()
    if off < 0:
        raise RuntimeError(
            f"create_early_alloc_dataset_on_h5({dataset_name!r}): "
            f"dataset offset is undefined ({off})"
        )
    ds = f[dataset_name]
    for k, v in attrs_dict.items():
        ds.attrs[k] = np.asarray(v) if isinstance(v, (tuple, list)) else v
    f.flush()
    return off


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
        if mode == "w":
            if os.path.lexists(path_s):
                try:
                    os.unlink(path_s)
                except OSError:
                    pass
            if int(expected_bytes) > 0:
                try:
                    prestripe_new_file(path_s, expected_bytes=int(expected_bytes))
                except Exception:  # noqa: BLE001
                    pass
        offsets: dict[str, int] = {}
        with open_scope(path_s, STACK_H5PY, mode, where="slab_io.contig_prealloc"), \
                open_h5_settled(path_s, mode) as f:
            set_commit_state(f, False)
            for name, sh, dt in norm_specs:
                offsets[name] = create_early_alloc_dataset_on_h5(
                    f,
                    name,
                    shape=sh,
                    dtype=dt,
                    attrs=attrs_map.get(name),
                    reuse_matching=(reuse_matching and mode != "w"),
                )
            f.flush()
        return offsets

    return dict(rank0_read_payload(
        path_s, stage="slab_io.contig_prealloc.multi", read=_create, mesh=mesh,
    ))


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
def _face_zeros_1q_program(mesh_xy: Mesh, mu_pad: int, dtype):
    """Cached zero-allocator for a 1-q ``(1, mu_pad, mu_pad)`` face tile."""
    sh = NamedSharding(mesh_xy, P(None, "x", "y"))

    @functools.partial(jax.jit, out_shardings=sh)
    def _zeros():
        return jnp.zeros((1, int(mu_pad), int(mu_pad)), dtype)

    return _zeros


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
# 3D Row-Sharded Async Contiguous Reader & Writer (Deadlock-Free + Threaded Copy)
# ---------------------------------------------------------------------------


class AsyncContiguousH5RowPrefetcher:
    """Strictly 1-q bounded POSIX ``os.pread`` background prefetcher for contiguous 3D HDF5 tensors.

    Zero MPI, zero HDF5, and zero JAX/NCCL calls execute on background threads.
    Multi-rank read errors are agreed via :func:`common.collectives.agree_io_error`
    BEFORE entering ``'y'``-axis NCCL ``all_to_all`` scatter (eliminating P0 deadlock).
    Padded host unpack (``mu_pad > mu_logical``) uses ``collectives._parallel_copy_2d``.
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
        self._executor: ThreadPoolExecutor | None = None
        self._stripe_pool: ThreadPoolExecutor | None = None
        self._bufs: list[tuple[object, np.ndarray]] | None = None
        self._scratch: np.ndarray | None = None
        self._pending_q: int | None = None
        self._pending_fut = None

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
        if host_avail_bytes is not None:
            if float(host_avail_bytes) < 1.5 * one_q_bytes:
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
        self._fd = os.open(self._path, os.O_RDONLY)
        try:
            self._bufs = [
                (dev, np.zeros((self._r_loc, self._mu_p), dtype=self._dtype))
                for dev, _, _, _ in self._dev_blocks
            ]
            if self._mu_p > self._mu_l:
                row_bytes = max(1, self._mu_l * self._itemsize)
                chunk_rows = max(1, min(self._r_loc, _DEFAULT_STRIPE_BYTES // row_bytes))
                self._scratch = np.empty((chunk_rows, self._mu_l), dtype=self._dtype)
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-h5-pread",
            )
            if self._io_threads > 1:
                self._stripe_pool = ThreadPoolExecutor(
                    max_workers=self._io_threads, thread_name_prefix="lorrax-h5-pread-s",
                )
        except BaseException:
            self.close()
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
            if self._mu_p == self._mu_l:
                _pread_parallel(
                    fd,
                    buf[:n_valid],
                    off,
                    n_valid * row_disk_bytes,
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
                    _pread_parallel(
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
        return None

    def prefetch(self, q_row: int) -> None:
        """Schedule asynchronous POSIX read of ``q_row`` on the background thread."""
        q_i = int(q_row)
        if self._pending_fut is not None:
            if self._pending_q == q_i:
                return
            self._drain_pending(suppress_error=True)
        if self._executor is None:
            raise RuntimeError("AsyncContiguousH5RowPrefetcher.prefetch called outside context")
        self._pending_q = q_i
        self._pending_fut = self._executor.submit(self._read_q_into_bufs, q_i)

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

    def close(self, *, suppress_error: bool = False) -> None:
        first_err = self._drain_pending(suppress_error=suppress_error)
        if self._executor is not None:
            ex = self._executor
            self._executor = None
            ex.shutdown(wait=True)
        if self._stripe_pool is not None:
            sp = self._stripe_pool
            self._stripe_pool = None
            sp.shutdown(wait=True)
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                os.close(fd)
            except OSError:
                pass
        self._bufs = None
        self._scratch = None
        if first_err is not None and not suppress_error:
            raise first_err

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close(suppress_error=(exc_type is not None))
        return False


class ContiguousH5RowAsyncWriter:
    """Strictly 1-q bounded POSIX ``os.pwrite`` background writer for contiguous 3D HDF5 tensors.

    P0 Deadlock Fix: keeps a sticky ``self._worker_err`` (NEVER raises mid-loop
    before collective ``gather`` / ``barrier`` / ``rank0_transaction``) and calls
    :func:`common.collectives.agree_io_error` BEFORE ``barrier`` / commit!
    Bomb #7 Fix: uses :func:`common.collectives._parallel_copy_2d` when staging
    ``mu_pad >= mu_logical`` strips into host buffers.
    """

    d2h_done_on_submit: bool = True

    def __init__(
        self,
        path: str,
        dataset_name: str,
        *,
        nq: int,
        mu_logical: int,
        mu_pad: int,
        dtype,
        mesh_xy: Mesh,
        attrs: dict | None = None,
        strip_bytes: int = _DEFAULT_STRIP_BYTES,
        io_threads: int = 4,
        stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
        preallocated_offset: int | None = None,
        commit_on_exit: bool = True,
    ) -> None:
        dt = np.dtype(dtype)
        layout = _device_row_blocks(mesh_xy, int(mu_pad))
        if layout is None or not _is_native_byteorder(dt):
            raise ValueError(
                f"ContiguousH5RowAsyncWriter({dataset_name!r}): "
                f"mu_pad={mu_pad} must be divisible by P={int(mesh_xy.size)} with native dtype"
            )
        self._path = os.fspath(path)
        self._dataset_name = str(dataset_name)
        self._nq = int(nq)
        self._mu_l = int(mu_logical)
        self._mu_p = int(mu_pad)
        self._dtype = dt
        self._itemsize = int(dt.itemsize)
        self._mesh = mesh_xy
        self._attrs = dict(attrs or {})
        self._strip_bytes = int(strip_bytes)
        self._io_threads = max(1, int(io_threads))
        self._stripe_bytes = max(4096, int(stripe_bytes))
        self._preallocated_offset = (
            None if preallocated_offset is None else int(preallocated_offset)
        )
        self._commit_on_exit = bool(commit_on_exit)
        self._r_loc, self._dev_blocks = layout
        self._file_offset: int | None = None
        self._fd: int | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._stripe_pool: ThreadPoolExecutor | None = None
        self._bufs: list[tuple[object, int, int, np.ndarray]] | None = None
        self._pending_fut = None
        self._worker_err: BaseException | None = None

    def __enter__(self) -> "ContiguousH5RowAsyncWriter":
        if self._preallocated_offset is not None:
            self._file_offset = int(self._preallocated_offset)
        else:
            self._file_offset = create_contiguous_3d_dataset_early_alloc(
                self._path,
                self._dataset_name,
                shape=(self._nq, self._mu_l, self._mu_l),
                dtype=self._dtype,
                attrs=self._attrs,
                mesh=self._mesh,
            )
        self._fd = os.open(self._path, os.O_RDWR)
        try:
            bufs = []
            for dev, _, _, row_start in self._dev_blocks:
                valid_end = min(row_start + self._r_loc, self._mu_l)
                n_valid = max(0, valid_end - row_start)
                buf = np.empty((n_valid, self._mu_l), dtype=self._dtype)
                bufs.append((dev, row_start, n_valid, buf))
            self._bufs = bufs
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-h5-pwrite",
            )
            if self._io_threads > 1:
                self._stripe_pool = ThreadPoolExecutor(
                    max_workers=self._io_threads, thread_name_prefix="lorrax-h5-pwrite-s",
                )
        except BaseException:
            self._cleanup(commit=False, suppress_worker_err=True)
            raise
        return self

    def _pwrite_q_from_bufs(self, q_row: int) -> None:
        fd = self._fd
        bufs = self._bufs
        if fd is None or bufs is None or self._file_offset is None:
            raise RuntimeError("ContiguousH5RowAsyncWriter is closed")
        q_i = int(q_row)
        row_disk_bytes = self._mu_l * self._itemsize
        q_base_off = self._file_offset + q_i * self._mu_l * row_disk_bytes
        for _, row_start, n_valid, buf in bufs:
            if n_valid <= 0:
                continue
            _pwrite_parallel(
                fd,
                buf,
                q_base_off + row_start * row_disk_bytes,
                n_valid * row_disk_bytes,
                stripe_pool=self._stripe_pool,
                stripe_bytes=self._stripe_bytes,
            )

    def _drain_pending_sticky(self) -> None:
        """Wait for the in-flight worker future, recording any exception into ``self._worker_err``."""
        fut = self._pending_fut
        self._pending_fut = None
        if fut is not None:
            try:
                fut.result()
            except BaseException as exc:
                if self._worker_err is None:
                    self._worker_err = exc

    def flush(self) -> None:
        """Wait for any in-flight write without raising mid-loop (sticky error agreed at sync/close)."""
        self._drain_pending_sticky()

    def sync_writes(self) -> None:
        """Collectively drain in-flight writes, fsync, agree on errors, and barrier."""
        from common.collectives import agree_io_error, barrier

        self._drain_pending_sticky()
        if self._fd is not None and self._worker_err is None:
            try:
                os.fsync(self._fd)
            except BaseException as exc:
                self._worker_err = exc
        agree_io_error(
            self._worker_err,
            path=self._path,
            stage=f"posix_pwrite_sync.{self._dataset_name}",
        )
        barrier(f"posix_pwrite_sync.{self._dataset_name}")

    def submit(
        self,
        q_row: int,
        slab_1q: jax.Array,
        *,
        delete: bool = True,
        overlap: bool = True,
    ) -> None:
        """Stage ``slab_1q`` into host buffer (freeing GPU) and pwrite asynchronously."""
        from common.collectives import _parallel_copy_2d, device_put_process_local_cached

        # Sticky drain: NEVER raise locally before collective gather(slab_1q, ...)!
        self._drain_pending_sticky()
        bufs = self._bufs
        if bufs is None or self._executor is None:
            raise RuntimeError("ContiguousH5RowAsyncWriter.submit called outside context")
        row_pad_bytes = max(1, self._mu_p * self._itemsize)
        s_chunk = max(1, min(self._r_loc, self._strip_bytes // row_pad_bytes))
        gather = _contig_strip_gather_y_program(self._mesh, s_chunk, self._r_loc)
        rep_sh = NamedSharding(self._mesh, P())
        dev_to_buf = {dev: (n_valid, buf) for dev, _, n_valid, buf in bufs}
        step = 0
        try:
            while step < self._r_loc:
                step_eff = min(step, self._r_loc - s_chunk)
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
                                host_sl[0, :take, : self._mu_l],
                            )
                finally:
                    if isinstance(strip, jax.Array) and not strip.is_deleted():
                        strip.delete()
                if step_eff + s_chunk >= self._r_loc:
                    break
                step = step_eff + s_chunk
        finally:
            if delete and isinstance(slab_1q, jax.Array) and not slab_1q.is_deleted():
                slab_1q.delete()

        if self._worker_err is None:
            self._pending_fut = self._executor.submit(self._pwrite_q_from_bufs, int(q_row))
            if not overlap:
                self._drain_pending_sticky()

    def _cleanup(self, *, commit: bool, suppress_worker_err: bool) -> None:
        from common.collectives import agree_io_error, barrier, rank0_transaction
        from .hdf5_owner import STACK_H5PY, open_scope

        self._drain_pending_sticky()
        if self._executor is not None:
            ex = self._executor
            self._executor = None
            ex.shutdown(wait=True)
        if self._stripe_pool is not None:
            sp = self._stripe_pool
            self._stripe_pool = None
            sp.shutdown(wait=True)
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                if commit and self._worker_err is None:
                    os.fsync(fd)
            except BaseException as exc:
                if self._worker_err is None:
                    self._worker_err = exc
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._bufs = None
        if not suppress_worker_err:
            # P0 Deadlock Fix: agree across ALL ranks BEFORE barrier & rank0_transaction!
            agree_io_error(
                self._worker_err,
                path=self._path,
                stage=f"posix_pwrite_commit.{self._dataset_name}",
            )
        if commit and self._commit_on_exit and self._worker_err is None:
            barrier(f"posix_pwrite_commit.{self._dataset_name}")

            def _commit_receipt():
                with open_scope(
                    self._path, STACK_H5PY, "a",
                    where=f"posix_pwrite_commit({self._dataset_name})",
                ), open_h5_settled(self._path, "a") as f:
                    set_commit_state(f, True)

            rank0_transaction(
                self._path,
                stage=f"posix_pwrite_commit.{self._dataset_name}",
                write=_commit_receipt,
            )

    def close(self, *, commit: bool | None = None, suppress_worker_err: bool = False) -> None:
        do_commit = self._commit_on_exit if commit is None else bool(commit)
        self._cleanup(commit=do_commit, suppress_worker_err=suppress_worker_err)

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self._cleanup(commit=False, suppress_worker_err=True)
        else:
            self._cleanup(commit=self._commit_on_exit, suppress_worker_err=False)
        return False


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

    # If the innermost contiguous axis itself is partial wrt buf_shape, fall back one level
    # only if there are outer axes; the inner run itself is still contiguous in memory when
    # contig_from == ndim - 1!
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
            _pread_parallel(
                fd, buf, base_off, run_bytes,
                stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
            )
        else:
            _pread_parallel(
                fd, buf[: valid_cnt[0]], base_off, run_bytes,
                stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
            )
    else:
        for idx in itertools.product(*(range(valid_cnt[d]) for d in range(contig_from))):
            off = base_off + sum(int(idx[d]) * int(byte_strides[d]) for d in range(contig_from))
            sub = buf[idx]
            if valid_cnt[contig_from] < buf_shape[contig_from]:
                sub = sub[: valid_cnt[contig_from]]
            _pread_parallel(
                fd, sub, off, run_bytes,
                stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
            )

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
) -> None:
    """Write an arbitrary N-D contiguous/strided hyperslab box from ``buf`` to disk."""
    ndim = len(ds_shape)
    buf_shape = tuple(int(s) for s in buf.shape)
    if any(c <= 0 for c in valid_cnt):
        return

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
        _pwrite_parallel(
            fd, src, base_off, run_bytes,
            stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
        )
    else:
        for idx in itertools.product(*(range(valid_cnt[d]) for d in range(contig_from))):
            off = base_off + sum(int(idx[d]) * int(byte_strides[d]) for d in range(contig_from))
            sub = buf[idx]
            if valid_cnt[contig_from] < buf_shape[contig_from]:
                sub = sub[: valid_cnt[contig_from]]
            if not sub.flags.c_contiguous:
                sub = np.ascontiguousarray(sub)
            _pwrite_parallel(
                fd, sub, off, run_bytes,
                stripe_pool=stripe_pool, stripe_bytes=stripe_bytes,
            )


@dataclass(frozen=True)
class PrefetchToken:
    """Opaque handle returned by :meth:`SlabPrefetcher.submit` and consumed by :meth:`get`."""

    seq: int
    offset: tuple[int, ...]
    shape: tuple[int, ...]
    valid_shape: tuple[int, ...] | None


class SlabPrefetcher:
    """Double-buffered async contiguous reader with transparent ``SlabIO.read_slab`` fallback.

    Created via :meth:`file_io.slab_io.SlabIO.open_prefetch`.
    Supports:
    - 3D ``(Q, mu, nu)`` ``P(None, 'x', 'y')`` face slabs (via ``'y'``-only strip
      scatter + threaded ``_parallel_copy_2d`` unpack for ``mu_pad > mu_logical``);
    - General N-D rank-disjoint contiguous slabs (4D ``ZStore`` tiles & Pass-2
      batches, 5D ``DiskPoleStore`` strips/subtiles, etc.);
    - Transparent ``SlabIO.read_slab`` fallback whenever the dataset is chunked,
      compressed, filtered, non-native endian, non-contiguous, or host RAM is tight.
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
    ) -> None:
        self._slab_io = slab_io
        self._path = slab_io.path
        self._mesh = slab_io.mesh
        self._name = str(name)
        self._partition_spec = partition_spec
        self._shard_shape = None if shard_shape is None else tuple(int(s) for s in shard_shape)
        self._req_dtype = None if dtype is None else np.dtype(dtype)
        self._max_inflight = max(1, min(2, int(max_inflight)))
        self._io_threads = max(1, int(io_threads))
        self._strip_bytes = int(strip_bytes)
        self._stripe_bytes = max(4096, int(stripe_bytes))
        self._as_numpy = bool(as_numpy)
        self._is_cpu = any(getattr(d, "platform", "cpu") == "cpu" for d in self._mesh.local_devices)

        self._mode: str = "fallback"  # "row3d" | "nd" | "fallback"
        self._row3d_pf: AsyncContiguousH5RowPrefetcher | None = None
        self._info: dict | None = None
        self._ds_shape: tuple[int, ...] = ()
        self._ds_dtype: np.dtype | None = None
        self._byte_strides: tuple[int, ...] = ()
        self._fd: int | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._stripe_pool: ThreadPoolExecutor | None = None
        self._buf_slots: list[list[tuple[object, np.ndarray]]] | None = None
        self._slot_shape: tuple[int, ...] | None = None
        self._active_slot: int = 0
        self._pending: dict[int, tuple[int, object, tuple[int, ...], NamedSharding | None]] = {}
        self._fallback_reqs: dict[int, PrefetchToken] = {}
        self._seq: int = 0
        self._closed: bool = False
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
    def is_contig(self) -> bool:
        """True when pure-POSIX contiguous async prefetch is active (False on PHDF5 fallback)."""
        return self._mode in ("row3d", "nd")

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
            mu_p = int(self._shard_shape[1]) if (self._shard_shape is not None and len(self._shard_shape) == 3) else mu_l
            pf3 = AsyncContiguousH5RowPrefetcher.try_open(
                self._path,
                self._name,
                mu_logical=mu_l,
                mu_pad=mu_p,
                mesh_xy=self._mesh,
                dtype=ds_dtype,
                strip_bytes=self._strip_bytes,
                host_avail_bytes=host_avail_bytes,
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
                    loc_sh = tuple(_slice_bounds(sl[d], self._shard_shape[d])[1] - _slice_bounds(sl[d], self._shard_shape[d])[0] for d in range(len(ds_shape)))
                    per_proc_bytes += math.prod(loc_sh) * int(ds_dtype.itemsize)
            except Exception:  # noqa: BLE001
                return
            if per_proc_bytes <= 0:
                return
            if host_avail_bytes is not None:
                need_mult = 2.5 if self._max_inflight >= 2 else 1.5
                if float(host_avail_bytes) < need_mult * float(per_proc_bytes):
                    return
            self._info = info
            self._ds_shape = ds_shape
            self._ds_dtype = ds_dtype
            self._byte_strides = _nd_byte_strides(ds_shape, int(ds_dtype.itemsize))
            self._mode = "nd"
            return

        # General N-D without fixed shard_shape (allocates on first submit)
        if host_avail_bytes is None or float(host_avail_bytes) > 0.0:
            self._info = info
            self._ds_shape = ds_shape
            self._ds_dtype = ds_dtype
            self._byte_strides = _nd_byte_strides(ds_shape, int(ds_dtype.itemsize))
            self._mode = "nd"

    def __enter__(self) -> "SlabPrefetcher":
        if self._opened:
            return self
        self._opened = True
        self._closed = False
        if self._mode == "row3d" and self._row3d_pf is not None:
            self._row3d_pf.__enter__()
            return self
        if self._mode == "nd":
            self._fd = os.open(self._path, os.O_RDONLY)
            try:
                self._executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="slabio-pread",
                )
                if self._io_threads > 1:
                    self._stripe_pool = ThreadPoolExecutor(
                        max_workers=self._io_threads, thread_name_prefix="slabio-pread-s",
                    )
            except BaseException:
                self.close(suppress_error=True)
                raise
        return self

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
            # Drain all in-flight futures before replacing self._buf_slots so no
            # worker thread can race with a tail-tile shape change.  Pending
            # entries keep direct references to their own concrete slot_bufs.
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

        if self._mode == "nd":
            if self._executor is None:
                raise RuntimeError("SlabPrefetcher executor closed")
            # Keep strictly bounded slots in flight.
            while len(self._pending) >= self._max_inflight:
                oldest_seq = next(iter(self._pending))
                _, old_fut, _, _, _ = self._pending.pop(oldest_seq)
                try:
                    old_fut.result()
                except BaseException:
                    pass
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
            fut = self._executor.submit(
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
                    fut.result()
                    self._active_slot = slot_idx
                    self.served_from_prefetch += 1
                else:
                    # Cache miss (e.g. caller submitted > max_inflight tokens or called get
                    # out-of-order): read into a fresh per-miss host buffer so we NEVER race
                    # with an in-flight worker writing into a shared double-buffer slot!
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
                self._name,
                int(req.offset[0]),
                mu_l,
                mu_p,
                self._mesh,
                dtype=dt,
                strip_bytes=self._strip_bytes,
            )
        return self._slab_io.read_slab(
            self._name,
            shape=req.shape,
            dtype=self._req_dtype,
            offset=req.offset,
            valid_shape=req.valid_shape,
            mesh=self._mesh,
            partition_spec=self._partition_spec,
            as_numpy=self._as_numpy,
        )

    def close(self, *, suppress_error: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        first_err: BaseException | None = None
        if self._row3d_pf is not None:
            pf3 = self._row3d_pf
            self._row3d_pf = None
            try:
                pf3.close(suppress_error=suppress_error)
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        pending = list(self._pending.values())
        self._pending.clear()
        self._fallback_reqs.clear()
        for _, fut, _, _, _ in pending:
            try:
                fut.result()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if self._executor is not None:
            ex = self._executor
            self._executor = None
            ex.shutdown(wait=True)
        if self._stripe_pool is not None:
            sp = self._stripe_pool
            self._stripe_pool = None
            sp.shutdown(wait=True)
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                os.close(fd)
            except OSError:
                pass
        self._buf_slots = None
        if first_err is not None and not suppress_error:
            raise first_err

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close(suppress_error=(exc_type is not None))
        return False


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
    ) -> None:
        self.path = os.fspath(path)
        self.mode = str(mode)
        self.mesh = mesh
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
        self._fd: int | None = os.open(self.path, flags)

    @property
    def offsets(self) -> dict[str, int]:
        return {k: v[0] for k, v in self._infos.items()}

    def read_block(self, name: str, offset: Sequence[int], shape: Sequence[int]) -> np.ndarray:
        """Read a contiguous/strided N-D block at ``offset`` of ``shape`` as a C-contiguous ndarray."""
        if self._fd is None:
            raise RuntimeError("SlabContigHandle is closed")
        file_off, ds_sh, dt, strides = self._infos[str(name)]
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
        )
        return out if len(req_sh) == ndim else out.reshape(req_sh)

    def write_block(self, name: str, offset: Sequence[int], arr: np.ndarray) -> None:
        """Write a host NumPy array to ``name`` at ``offset`` via pure POSIX ``os.pwrite``."""
        if self._fd is None:
            raise RuntimeError("SlabContigHandle is closed")
        if self.mode == "r":
            raise RuntimeError("SlabContigHandle opened read-only")
        file_off, ds_sh, dt, strides = self._infos[str(name)]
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


class _ContigMultiDatasetWriter:
    """Multi-dataset async pure-POSIX writer owned internally by :class:`SlabIO`.

    Supports BOTH:
    - 3D ``(Q, mu, nu)`` ``P(None, 'x', 'y')`` face writes (strip-gathered via
      ``'y'``-only ``all_to_all`` + ``_parallel_copy_2d`` into reusable 1-q buffers);
    - Arbitrary N-D rank-disjoint writes and multi-dataset atomic batches
      (e.g. ``DiskPoleStore.write_1q`` writing ``Omega`` + ``B`` + ``valid_mask_bits``
      + ``B_odd`` in ONE background worker task overlapping ``q + 1`` compute).

    Sticky ``_worker_err`` guarantees zero multi-rank deadlocks before collectives;
    ``agree_io_error`` runs BEFORE ``barrier`` and metadata publication.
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
    ) -> None:
        self._path = os.fspath(path)
        self._mesh = mesh
        self._strip_bytes = int(strip_bytes)
        self._io_threads = max(1, int(io_threads))
        self._stripe_bytes = max(4096, int(stripe_bytes))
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
        self._fd: int | None = os.open(self._path, os.O_RDWR)
        try:
            self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="slabio-pwrite",
            )
            self._stripe_pool: ThreadPoolExecutor | None = (
                ThreadPoolExecutor(max_workers=self._io_threads, thread_name_prefix="slabio-pwrite-s")
                if self._io_threads > 1 else None
            )
        except BaseException:
            self.close(fsync=False, agree_errors=False)
            raise
        self._pending_fut = None
        self._worker_err: BaseException | None = None
        # Reusable 1-q buffers for 3D (Q, mu, nu) face writes keyed by (name, mu_pad).
        self._face3d_bufs: dict[tuple[str, int], tuple[int, list[tuple[object, int, int, np.ndarray]]]] = {}

    @property
    def offsets(self) -> dict[str, int]:
        return {k: v[0] for k, v in self._infos.items()}

    def has_dataset(self, name: str) -> bool:
        return str(name) in self._infos

    def _drain_pending_sticky(self) -> None:
        fut = self._pending_fut
        self._pending_fut = None
        if fut is not None:
            try:
                fut.result()
            except BaseException as exc:
                if self._worker_err is None:
                    self._worker_err = exc

    def flush(self) -> None:
        """Drain the single in-flight write task (sticky error held for sync/close)."""
        self._drain_pending_sticky()

    def sync_writes(self) -> None:
        """Drain in-flight writes, fsync, agree on any worker errors, and barrier."""
        from common.collectives import agree_io_error, barrier

        self._drain_pending_sticky()
        if self._fd is not None and self._worker_err is None:
            try:
                os.fsync(self._fd)
            except BaseException as exc:
                self._worker_err = exc
        agree_io_error(
            self._worker_err,
            path=self._path,
            stage="slab_io.contig_sync",
        )
        barrier("slab_io.contig_sync")

    def can_write_3d_face(self, name: str, arr) -> bool:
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
        return _device_row_blocks(self._mesh, int(arr.shape[1])) is not None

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
        if self._fd is None or self._executor is None:
            raise RuntimeError("SlabIO contig writer is closed")
        file_off, ds_sh, dt, _ = self._infos[str(name)]
        mu_l = int(ds_sh[1])
        mu_p = int(slab_1q.shape[1])
        itemsize = int(dt.itemsize)
        key = (str(name), mu_p)
        cached = self._face3d_bufs.get(key)
        if cached is None:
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
        s_chunk = max(1, min(r_loc, self._strip_bytes // row_pad_bytes))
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
                for _, row_start, n_valid, buf in bufs:
                    if n_valid <= 0:
                        continue
                    _pwrite_parallel(
                        fd,
                        buf,
                        q_base_off + row_start * row_disk_bytes,
                        n_valid * row_disk_bytes,
                        stripe_pool=self._stripe_pool,
                        stripe_bytes=self._stripe_bytes,
                    )

            self._pending_fut = self._executor.submit(_do_pwrite)
            if not overlap:
                self._drain_pending_sticky()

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
        """Stage a rank-disjoint N-D sharded ``jax.Array`` to host & pwrite async.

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
        # Require rank-disjoint shards (no replicated non-trivial overlap across processes).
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
        if self._fd is None or self._executor is None:
            raise RuntimeError("SlabIO contig writer is closed")

        off_t = (0,) * len(ds_sh) if offset is None else tuple(int(o) for o in offset)
        vshape = tuple(int(s) for s in arr.shape) if valid_shape is None else tuple(int(s) for s in valid_shape)

        items: list[tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]] = []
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
                if any(c <= 0 for c in vcnt):
                    continue
                if self._worker_err is None:
                    host_arr = np.ascontiguousarray(np.asarray(shard.data, dtype=ds_dt))
                    items.append((host_arr, box_off, vcnt))
        finally:
            if delete and isinstance(arr, jax.Array) and not arr.is_deleted():
                arr.delete()

        if self._worker_err is None and items:
            itemsize = int(ds_dt.itemsize)

            def _do_pwrite():
                fd = self._fd
                if fd is None:
                    raise RuntimeError("SlabIO contig writer is closed")
                for host_arr, box_off, vcnt in items:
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
                    )

            self._pending_fut = self._executor.submit(_do_pwrite)
            if not overlap:
                self._drain_pending_sticky()
        return True

    def submit_host_blocks(
        self,
        blocks: Sequence[tuple[str, Sequence[int], np.ndarray]],
        *,
        overlap: bool = True,
    ) -> None:
        """Submit pre-staged host ``(dataset_name, offset, ndarray)`` blocks as ONE async task.

        The caller MUST ensure any reusable host buffers passed in ``blocks`` are
        not overwritten until the next ``flush()`` / ``submit_host_blocks()`` call
        (matching ``DiskPoleStore.write_1q``'s reusable 1-q staging protocol).
        """
        self._drain_pending_sticky()
        if self._fd is None or self._executor is None:
            raise RuntimeError("SlabIO contig writer is closed")
        if self._worker_err is not None:
            return

        work: list[tuple[int, tuple[int, ...], tuple[int, ...], int, tuple[int, ...], np.ndarray]] = []
        for name, off, arr in blocks:
            file_off, ds_sh, dt, strides = self._infos[str(name)]
            buf = np.ascontiguousarray(arr, dtype=dt)
            if buf.ndim < len(ds_sh):
                buf = buf.reshape((1,) * (len(ds_sh) - buf.ndim) + buf.shape)
            off_t = tuple(int(o) for o in off)
            work.append((file_off, ds_sh, strides, int(dt.itemsize), off_t, buf))

        def _do_batch():
            fd = self._fd
            if fd is None:
                raise RuntimeError("SlabIO contig writer is closed")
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
                )

        self._pending_fut = self._executor.submit(_do_batch)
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
        async_contig: bool = True,
        overlap: bool = True,
        delete: bool = False,
    ) -> None:
        del global_shape, async_contig
        info = self._infos.get(str(name))
        if info is None:
            raise KeyError(f"SlabContigWriter: unknown dataset {name!r}")
        _, ds_sh, _, _ = info
        if (
            isinstance(value, jax.Array)
            and value.ndim == 3
            and len(ds_sh) == 3
            and int(value.shape[0]) == 1
            and int(value.shape[1]) == int(value.shape[2])
            and ds_sh[1] == ds_sh[2]
        ):
            q_row = 0 if offset is None else int(offset[0])
            self.write_3d_face_1q(name, value, q_row=q_row, delete=delete, overlap=overlap)
            return
        ok = self.write_nd_sharded(
            name,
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

    def __enter__(self) -> "_ContigMultiDatasetWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._context_error = exc
        self.close(
            fsync=(exc_type is None),
            agree_errors=(exc_type is None),
            commit=(exc_type is None and bool(getattr(self, "_commit_on_close", False))),
        )
        return False

    def close(
        self,
        *,
        fsync: bool = True,
        agree_errors: bool = True,
        commit: bool | None = None,
    ) -> BaseException | None:
        """Drain background writer, fsync & close fd, and optionally agree + commit."""
        from common.collectives import agree_io_error

        ctx_err = getattr(self, "_context_error", None)
        if ctx_err is not None:
            fsync = False
            agree_errors = False
            do_commit = False
        else:
            do_commit = bool(getattr(self, "_commit_on_close", False)) if commit is None else bool(commit)

        self._drain_pending_sticky()
        if self._executor is not None:
            ex = self._executor
            self._executor = None
            ex.shutdown(wait=True)
        if self._stripe_pool is not None:
            sp = self._stripe_pool
            self._stripe_pool = None
            sp.shutdown(wait=True)
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                if fsync and self._worker_err is None:
                    os.fsync(fd)
            except BaseException as exc:
                if self._worker_err is None:
                    self._worker_err = exc
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._face3d_bufs.clear()
        err = self._worker_err
        if agree_errors:
            agree_io_error(err, path=self._path, stage="slab_io.contig_close")
        if do_commit and err is None:
            commit_posix_h5_file(self._path, stage="slab_io.contig_commit")
        return err


@functools.lru_cache(maxsize=32)
def _face_1q_zeros_fn(mesh: Mesh, mu_p: int, dtype_str: str):
    """Cached zero-allocator for a 1-q ``(1, mu_p, mu_p)`` face on ``P(None, 'x', 'y')``."""
    sh_face = NamedSharding(mesh, P(None, "x", "y"))
    j_dt = jnp.dtype(np.dtype(dtype_str))
    mu_i = int(mu_p)

    @functools.partial(jax.jit, out_shardings=sh_face)
    def _zeros():
        return jnp.zeros((1, mu_i, mu_i), dtype=j_dt)

    return _zeros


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
    out = _face_1q_zeros_fn(mesh, mu_p, dt.str)()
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

_QSPILL_LOCK = threading.Lock()
_QSPILL_SEQ = itertools.count(1)
_ACTIVE_QSPILL_PATHS: set[str] = set()
_QSPILL_ALIGN_BYTES = 4096
_DEFAULT_QSPILL_STAGE_BYTES = 512 * 1024 * 1024  # 512 MiB staging ceiling
_DEFAULT_QSPILL_STRIP_BYTES = 256 * 1024 * 1024  # 256 MiB double-buffered strip


def _atexit_cleanup_qspill_paths() -> None:
    """Last-resort unlink of any rank-local ``QDiskSpill`` scratch file on abrupt exit."""
    with _QSPILL_LOCK:
        paths = list(_ACTIVE_QSPILL_PATHS)
        _ACTIVE_QSPILL_PATHS.clear()
    for p in paths:
        try:
            if os.path.lexists(p):
                os.unlink(p)
        except OSError:
            pass


atexit.register(_atexit_cleanup_qspill_paths)


def _qspill_align(nbytes: int) -> int:
    n = max(0, int(nbytes))
    if n == 0:
        return 0
    return ((n + _QSPILL_ALIGN_BYTES - 1) // _QSPILL_ALIGN_BYTES) * _QSPILL_ALIGN_BYTES


def _rank_local_stripe_policy(nranks: int | None = None) -> tuple[int, int]:
    """Return ``(stripe_count, stripe_size)`` for rank-local Lustre scratch files.

    Caps aggregate OST objects across all MPI ranks at ``<= 256`` so Lustre
    MDS/OSS never collapses under rank-local scratch striping:
    ``P <= 64 -> (4, 4 MiB)``, ``P == 128 -> (2, 4 MiB)``, ``P >= 256 -> (1, 4 MiB)``.
    """
    if nranks is None:
        try:
            n = int(jax.process_count())
        except Exception:  # noqa: BLE001
            n = 1
    else:
        n = int(nranks)
    n = max(1, n)
    sc = max(1, min(4, 256 // n))
    return sc, 4 << 20


def _qspill_fadvise_willneed(fd: int, offset: int, nbytes: int) -> None:
    """Best-effort Linux ``posix_fadvise(POSIX_FADV_WILLNEED)`` readahead hint."""
    if nbytes <= 0:
        return
    adv = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_WILLNEED", None)
    if adv is None or flag is None:
        return
    try:
        adv(int(fd), int(offset), int(nbytes), int(flag))
    except OSError:
        pass


def _qspill_fadvise_dontneed(fd: int, offset: int, nbytes: int) -> None:
    """Best-effort Linux ``posix_fadvise(POSIX_FADV_DONTNEED)`` page-cache eviction."""
    if nbytes <= 0:
        return
    adv = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if adv is None or flag is None:
        return
    try:
        adv(int(fd), int(offset), int(nbytes), int(flag))
    except OSError:
        pass


def _qspill_write_slot_worker(
    fd: int,
    writes: tuple[tuple[int, np.ndarray, int], ...],
    stripe_pool: ThreadPoolExecutor | None,
) -> None:
    """Pure-POSIX worker writing one or more contiguous device buffers."""
    for file_off, arr_c, nbytes in writes:
        _pwrite_parallel(
            fd, arr_c, file_off, nbytes, stripe_pool=stripe_pool,
        )


_QSPILL_RMW_STRIP_BYTES = 64 * 1024 * 1024  # 64 MiB contiguous strip cap for scattered/box RMW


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
) -> None:
    """Pure-POSIX worker writing a 2D ``(h, w)`` sub-block inside a ``(nr_tot, nc_tot)`` slot."""
    h, w = int(arr_2d.shape[0]), int(arr_2d.shape[1])
    if h <= 0 or w <= 0:
        return
    if c0 == 0 and w == nc_tot:
        arr_c = arr_2d if arr_2d.flags.c_contiguous else np.ascontiguousarray(arr_2d)
        off = int(base_off) + int(r0) * int(nc_tot) * int(itemsize)
        _pwrite_parallel(fd, arr_c, off, h * w * int(itemsize), stripe_pool=stripe_pool)
        return
    row_stride = int(nc_tot) * int(itemsize)
    col_off = int(c0) * int(itemsize)
    row_bytes = w * int(itemsize)
    # Coalesce many small per-row pwrites (< 1 MiB/row across > 16 rows) into <= 64 MiB
    # contiguous row-strip read-modify-writes (safe: QDiskSpill write executor is FIFO max_workers=1
    # and the file is pre-truncated to full size on open / reset_for_reuse).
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
            _pread_parallel(fd, strip, strip_off, strip_nb, stripe_pool=stripe_pool)
            strip[:, c0_i:c1_i] = arr_2d[i0:i1]
            _pwrite_parallel(fd, strip, strip_off, strip_nb, stripe_pool=stripe_pool)
        return
    for i in range(h):
        row_arr = arr_2d[i]
        if not row_arr.flags.c_contiguous:
            row_arr = np.ascontiguousarray(row_arr)
        _dispatch_pwrite_exact(
            fd, row_arr, int(base_off) + (int(r0) + i) * row_stride + col_off, row_bytes,
        )


def _qspill_write_cols_worker(
    fd: int,
    base_off: int,
    arr_2d: np.ndarray,
    nc_tot: int,
    r0: int,
    col_runs: tuple[tuple[int, int, int, int], ...],
    itemsize: int,
    stripe_pool: ThreadPoolExecutor | None = None,
) -> None:
    """Pure-POSIX worker writing column runs ``(s0, s1, d0, d1)`` for rows ``[r0, r0+h)``."""
    h = int(arr_2d.shape[0])
    if h <= 0 or not col_runs:
        return
    row_stride = int(nc_tot) * int(itemsize)
    # Fast path: single full-row contiguous write (zero pread).
    if len(col_runs) == 1:
        s0, s1, d0, d1 = col_runs[0]
        if d0 == 0 and d1 == int(nc_tot) and s0 == 0 and s1 == int(arr_2d.shape[1]):
            arr_c = arr_2d if arr_2d.flags.c_contiguous else np.ascontiguousarray(arr_2d)
            off = int(base_off) + int(r0) * row_stride
            _pwrite_parallel(fd, arr_c, off, h * row_stride, stripe_pool=stripe_pool)
            return
    total_run_cols = sum(int(d1) - int(d0) for _, _, d0, d1 in col_runs)
    mean_run_bytes = (total_run_cols * int(itemsize)) / max(1, len(col_runs))
    # Coalesce scattered/orbit-interleaved column writes (e.g. CCT 16-byte runs) into
    # <= 64 MiB contiguous row-strip read-modify-writes (turns 159M 16B syscalls into ~40 I/Os).
    if (h * len(col_runs) > 16 and mean_run_bytes < 1024 * 1024
            and row_stride <= _QSPILL_RMW_STRIP_BYTES):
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
            _pread_parallel(fd, strip, strip_off, strip_nb, stripe_pool=stripe_pool)
            if use_fancy:
                strip[:, dst_idx] = arr_2d[i0:i1, src_idx]
            else:
                src_strip = arr_2d[i0:i1]
                for s0, s1, d0, d1 in col_runs:
                    strip[:, int(d0):int(d1)] = src_strip[:, int(s0):int(s1)]
            _pwrite_parallel(fd, strip, strip_off, strip_nb, stripe_pool=stripe_pool)
        return
    for i in range(h):
        row_off = int(base_off) + (int(r0) + i) * row_stride
        row_view = arr_2d[i]
        for s0, s1, d0, d1 in col_runs:
            seg = row_view[s0:s1]
            if not seg.flags.c_contiguous:
                seg = np.ascontiguousarray(seg)
            _dispatch_pwrite_exact(
                fd, seg, row_off + int(d0) * int(itemsize), (int(d1) - int(d0)) * int(itemsize),
            )


def _qspill_read_slot_worker(
    fd: int,
    reads: tuple[tuple[int, np.ndarray, int], ...],
    stripe_pool: ThreadPoolExecutor | None,
) -> None:
    """Pure-POSIX worker reading one or more contiguous device buffers."""
    for file_off, dst, nbytes in reads:
        _pread_parallel(
            fd, dst, file_off, nbytes, stripe_pool=stripe_pool,
        )


def _qspill_prefetch_strip_worker(
    fd: int,
    slot_off: int,
    slot_bytes: int,
    reads: tuple[tuple[int, np.ndarray, int], ...],
    stripe_pool: ThreadPoolExecutor | None,
) -> None:
    """Pure-POSIX worker issuing OS readahead + pre-reading strip 0 of a large slot."""
    _qspill_fadvise_willneed(fd, slot_off, slot_bytes)
    for file_off, dst, nbytes in reads:
        _pread_parallel(
            fd, dst, file_off, nbytes, stripe_pool=stripe_pool,
        )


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


class QDiskSpill:
    """Single reusable rank-local async POSIX scratch spill for leading-q unsharded arrays.

    Duck-type compatible with :class:`common.collectives.QHostSpill`, backed by ONE
    rank-local raw binary POSIX scratch file (created lazily on first write, reused
    in-place across ``C_q -> B_q`` and ``chi0_static -> chi0_probe`` via slot overwrite
    or :meth:`reset_for_reuse`, and unlinked immediately in :meth:`close` / ``__exit__``).

    Invariants:
    - Background worker threads execute pure POSIX ``os.pread`` / ``os.pwrite`` and
      NumPy slicing ONLY (zero JAX, zero MPI, zero HDF5).
    - Staging buffers are strictly bounded (``<= max_stage_bytes``, default 512 MiB).
    - Sticky worker exceptions are checked on the main thread and optionally agreed
      across ranks via :func:`common.collectives.agree_io_error` before collectives.
    """

    is_disk_spill: bool = True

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

        try:
            rank = int(jax.process_index())
        except Exception:  # noqa: BLE001
            rank = 0
        pid = int(os.getpid())
        uid = int(os.getuid()) if hasattr(os, "getuid") else 0
        with _QSPILL_LOCK:
            seq = next(_QSPILL_SEQ)
        safe_tag = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_"
            for ch in str(tag or "qspill")
        )[:24]
        base_dir = (
            os.path.abspath(str(scratch_dir))
            if scratch_dir
            else os.path.abspath(tempfile.gettempdir())
        )
        self._scratch_dir = base_dir
        self.path = os.path.join(
            base_dir, f".lorrax_{safe_tag}_r{rank}_{pid}_{uid}_{seq}.bin",
        )
        # Rank-identical logical path for collective agree_io_error() hashing
        # (self.path includes rank/pid and must never be hashed across ranks).
        self._agree_path = f"q_disk_spill:{safe_tag}:{seq}"
        self.max_stage_bytes = max(4096, int(max_stage_bytes))
        self._stripe_workers = max(1, int(stripe_workers))
        self._lock = threading.Lock()
        self._fd: int | None = None
        self._closed = False
        self._worker_err: BaseException | None = None
        self._write_exec: ThreadPoolExecutor | None = None
        self._read_exec: ThreadPoolExecutor | None = None
        self._stripe_pool: ThreadPoolExecutor | None = None
        # Pending write futures: list of (q_idx, nbytes, future)
        self._write_futs: list[tuple[int, int, object]] = []
        self._in_flight_write_bytes: int = 0
        # At most ONE prefetched slot (full or strip-0):
        # None | ("full", q_idx, future, {dev: arr}) | ("strip", q_idx, byte_off, shape, future, {dev: arr})
        self._prefetch_state: tuple | None = None

        self._configure_layout(shape_t, dt, sharding)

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
    def closed(self) -> bool:
        return bool(self._closed)

    @property
    def nbytes_host(self) -> int:
        total = int(self._in_flight_write_bytes)
        pf = self._prefetch_state
        if pf is not None:
            buf_map = pf[-1]
            for arr in buf_map.values():
                total += int(getattr(arr, "nbytes", 0))
        return total

    @property
    def nbytes_disk(self) -> int:
        return int(self._total_file_bytes) if (self._fd is not None and not self._closed) else 0

    def is_deleted(self) -> bool:
        return bool(self._closed) or (not any(self._slot_valid))

    def _slot_dev_offset(self, q_idx: int, dev_idx: int) -> int:
        return int(q_idx) * self.slot_stride_bytes + int(dev_idx) * self.dev_stride_bytes

    def _ensure_open(self) -> int:
        if self._closed:
            raise RuntimeError(f"QDiskSpill({self.path!r}) is already closed")
        if self._fd is not None:
            return self._fd
        os.makedirs(self._scratch_dir, exist_ok=True)
        if self._total_file_bytes > 0:
            try:
                sc, ss = _rank_local_stripe_policy()
                prestripe_new_file(self.path, stripe_count=sc, stripe_size=ss)
            except (OSError, RuntimeError, ValueError):
                pass
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
        fd = os.open(self.path, flags, 0o600)
        try:
            if self._total_file_bytes > 0:
                os.ftruncate(fd, self._total_file_bytes)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(self.path)
            except OSError:
                pass
            raise
        self._fd = fd
        with _QSPILL_LOCK:
            _ACTIVE_QSPILL_PATHS.add(self.path)
        return fd

    def _ensure_write_exec(self) -> ThreadPoolExecutor:
        if self._write_exec is None:
            self._write_exec = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-qspill-wr",
            )
        return self._write_exec

    def _ensure_read_exec(self) -> ThreadPoolExecutor:
        if self._read_exec is None:
            self._read_exec = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-qspill-rd",
            )
        return self._read_exec

    def _ensure_stripe_pool(self) -> ThreadPoolExecutor | None:
        if self._stripe_workers <= 1 or self.dev_slot_bytes <= _DEFAULT_STRIPE_BYTES:
            return None
        if self._stripe_pool is None:
            self._stripe_pool = ThreadPoolExecutor(
                max_workers=self._stripe_workers, thread_name_prefix="lorrax-qspill-st",
            )
        return self._stripe_pool

    def _record_err(self, exc: BaseException) -> None:
        with self._lock:
            if self._worker_err is None:
                self._worker_err = exc

    def _drain_write_entries(self, entries: list[tuple[int, int, object]]) -> None:
        if not entries:
            return
        futs = [e[2] for e in entries]
        try:
            for fut in futs:
                try:
                    fut.result()
                except BaseException as exc:  # noqa: BLE001
                    self._record_err(exc)
        finally:
            if futs:
                wait(futs)

    def _wait_slot_writes(self, q_idx: int) -> None:
        q_i = int(q_idx)
        keep: list[tuple[int, int, object]] = []
        match: list[tuple[int, int, object]] = []
        for entry in self._write_futs:
            if entry[0] == q_i:
                match.append(entry)
                self._in_flight_write_bytes = max(0, self._in_flight_write_bytes - entry[1])
            else:
                keep.append(entry)
        self._write_futs = keep
        self._drain_write_entries(match)

    def _drain_writes_until_budget(self, incoming_bytes: int, cap: int) -> None:
        need = max(0, int(incoming_bytes))
        limit = max(need, int(cap))
        popped: list[tuple[int, int, object]] = []
        while self._write_futs and (self._in_flight_write_bytes + need > limit):
            entry = self._write_futs.pop(0)
            self._in_flight_write_bytes = max(0, self._in_flight_write_bytes - entry[1])
            popped.append(entry)
        self._drain_write_entries(popped)

    def _drop_prefetch(self, *, only_q: int | None = None) -> None:
        pf = self._prefetch_state
        if pf is None:
            return
        if only_q is not None and int(pf[1]) != int(only_q):
            return
        self._prefetch_state = None
        fut = pf[2] if pf[0] == "full" else pf[4]
        try:
            fut.result()
        except BaseException as exc:  # noqa: BLE001
            self._record_err(exc)
        finally:
            wait([fut])

    def check_errors(self, *, agree: bool = True, stage: str = "q_disk_spill") -> None:
        """Raise any sticky background POSIX error (agreed across ranks when ``agree=True``)."""
        with self._lock:
            err = self._worker_err
        if agree:
            from common.collectives import agree_io_error
            agree_io_error(err, path=self._agree_path, stage=stage)
        elif err is not None:
            raise err

    def flush(self, *, agree: bool = False) -> None:
        """Wait for all pending background POSIX writes and prefetches, then check errors."""
        entries = self._write_futs
        self._write_futs = []
        self._in_flight_write_bytes = 0
        self._drain_write_entries(entries)
        self._drop_prefetch()
        self.check_errors(agree=agree)

    def reset_for_reuse(self, shape: tuple[int, ...], dtype, sharding) -> None:
        """Reuse the EXACT SAME rank-local scratch file for a new stage (e.g. ``chi0_static -> chi0_probe``)."""
        if self._closed:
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
        if self._fd is not None:
            # Truncate to 0 then new size so prior stage's data is cleanly zero-filled
            # while keeping the exact same open fd, inode, and file path.
            os.ftruncate(self._fd, 0)
            if self._total_file_bytes > 0:
                os.ftruncate(self._fd, self._total_file_bytes)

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
        fd = self._ensure_open()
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
        # Keep in-flight host buffers bounded: at most max(max_stage_bytes, 1 slot).
        self._drain_writes_until_budget(total_bytes, max(self.max_stage_bytes, total_bytes))
        ex = self._ensure_write_exec()
        sp = self._ensure_stripe_pool()
        fut = ex.submit(_qspill_write_slot_worker, fd, tuple(writes), sp)
        self._write_futs.append((q_i, total_bytes, fut))
        self._in_flight_write_bytes += total_bytes
        self._slot_valid[q_i] = True

    def put_strip_async(
        self,
        q_idx: int,
        dev,
        byte_offset_in_dev: int,
        host_strip: np.ndarray,
    ) -> None:
        """Asynchronously write a contiguous byte strip into slot ``q_idx`` (bounded staging)."""
        q_i = int(q_idx)
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        fd = self._ensure_open()
        self._drop_prefetch(only_q=q_i)
        arr = np.asarray(host_strip, dtype=self.dtype)
        arr_c = np.array(arr, copy=True, order="C") if not arr.flags.c_contiguous else arr
        nb = int(arr_c.nbytes)
        if int(byte_offset_in_dev) < 0 or int(byte_offset_in_dev) + nb > self.dev_slot_bytes:
            raise IndexError(
                f"QDiskSpill.put_strip_async [{byte_offset_in_dev}:{byte_offset_in_dev + nb}) "
                f"out of bounds for dev_slot_bytes={self.dev_slot_bytes}"
            )
        self._drain_writes_until_budget(nb, self.max_stage_bytes)
        off = self._slot_dev_offset(q_i, dev_idx) + int(byte_offset_in_dev)
        ex = self._ensure_write_exec()
        sp = self._ensure_stripe_pool()
        fut = ex.submit(_qspill_write_slot_worker, fd, ((off, arr_c, nb),), sp)
        self._write_futs.append((q_i, nb, fut))
        self._in_flight_write_bytes += nb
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
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        fd = self._ensure_open()
        self._drop_prefetch(only_q=q_i)
        arr = np.asarray(host_2d, dtype=self.dtype)
        arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        nb = int(arr_c.nbytes)
        self._drain_writes_until_budget(nb, self.max_stage_bytes)
        base_off = self._slot_dev_offset(q_i, dev_idx)
        nr_tot, nc_tot = int(self.local_shape[1]), int(self.local_shape[2])
        ex = self._ensure_write_exec()
        sp = self._ensure_stripe_pool()
        fut = ex.submit(
            _qspill_write_box_worker,
            fd, base_off, arr_c, nr_tot, nc_tot, int(r0), int(c0), int(self.dtype.itemsize), sp,
        )
        self._write_futs.append((q_i, nb, fut))
        self._in_flight_write_bytes += nb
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
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        runs = tuple(_contiguous_col_runs(src_cols, dst_cols))
        if not runs:
            return
        fd = self._ensure_open()
        self._drop_prefetch(only_q=q_i)
        arr = np.asarray(host_2d, dtype=self.dtype)
        arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        nb = int(arr_c.nbytes)
        self._drain_writes_until_budget(nb, self.max_stage_bytes)
        base_off = self._slot_dev_offset(q_i, dev_idx)
        nc_tot = int(self.local_shape[2])
        ex = self._ensure_write_exec()
        sp = self._ensure_stripe_pool()
        fut = ex.submit(
            _qspill_write_cols_worker,
            fd, base_off, arr_c, nc_tot, int(r0), runs, int(self.dtype.itemsize), sp,
        )
        self._write_futs.append((q_i, nb, fut))
        self._in_flight_write_bytes += nb
        self._slot_valid[q_i] = True

    def prefetch(self, q_idx: int) -> None:
        """Asynchronously prefetch slot ``q_idx`` (or strip 0 + readahead if ``> max_stage_bytes``)."""
        if self._closed or self._fd is None:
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
        ex = self._ensure_read_exec()
        sp = self._ensure_stripe_pool()
        full_prefetch_cap = min(self.max_stage_bytes, int(_pinned_burst_cap()))
        if slot_bytes_total <= full_prefetch_cap:
            buf_map: dict = {}
            reads: list[tuple[int, np.ndarray, int]] = []
            for dev_idx, dev in enumerate(self.local_devices):
                buf = np.empty(self.local_shape, dtype=self.dtype, order="C")
                buf_map[dev] = buf
                reads.append((self._slot_dev_offset(q_i, dev_idx), buf, self.dev_slot_bytes))
            fut = ex.submit(_qspill_read_slot_worker, self._fd, tuple(reads), sp)
            self._prefetch_state = ("full", q_i, fut, buf_map)
        else:
            # Large slot (> max_stage_bytes): advise kernel readahead + pre-read strip 0
            # along leading local axis 1 (<= min(256 MiB, max_stage_bytes // 2)) so userspace
            # host staging stays strictly bounded <= max_stage_bytes.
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
            buf_map = {}
            reads = []
            for dev_idx, dev in enumerate(self.local_devices):
                buf = np.empty(st_shape, dtype=self.dtype, order="C")
                buf_map[dev] = buf
                reads.append((self._slot_dev_offset(q_i, dev_idx), buf, st_bytes))
            slot_off = int(q_i) * self.slot_stride_bytes
            fut = ex.submit(
                _qspill_prefetch_strip_worker,
                self._fd, slot_off, self.slot_stride_bytes, tuple(reads), sp,
            )
            self._prefetch_state = ("strip", q_i, 0, st_shape, fut, buf_map)

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict:
        """Read full slot ``q_idx`` into ``{dev: np.ndarray}``, consuming any pending prefetch."""
        q_i = int(q_idx)
        if q_i < 0 or q_i >= int(self.shape[0]):
            raise IndexError(f"QDiskSpill.get_slot_host q={q_i} out of bounds for nq={self.shape[0]}")
        if self._closed or not self._slot_valid[q_i]:
            raise RuntimeError(f"QDiskSpill slot q={q_i} is unallocated or was already released")
        self._wait_slot_writes(q_i)
        pf = self._prefetch_state
        if pf is not None and pf[0] == "full" and int(pf[1]) == q_i:
            self._prefetch_state = None
            _, _, fut, buf_map = pf
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                self._record_err(exc)
            finally:
                wait([fut])
            self.check_errors(agree=agree, stage="q_disk_spill.read")
            return buf_map
        fd = self._ensure_open()
        sp = self._ensure_stripe_pool()
        buf_map = {}
        try:
            for dev_idx, dev in enumerate(self.local_devices):
                buf = np.empty(self.local_shape, dtype=self.dtype, order="C")
                _pread_parallel(
                    fd, buf, self._slot_dev_offset(q_i, dev_idx), self.dev_slot_bytes,
                    stripe_pool=sp,
                )
                buf_map[dev] = buf
        except BaseException as exc:  # noqa: BLE001
            self._record_err(exc)
        self.check_errors(agree=agree, stage="q_disk_spill.read")
        return buf_map

    def submit_read_strip(
        self,
        q_idx: int,
        byte_offset_in_dev: int,
        strip_shape: tuple[int, ...],
    ) -> tuple:
        """Submit an async POSIX strip read for all local devices at ``byte_offset_in_dev``."""
        q_i = int(q_idx)
        off_i = int(byte_offset_in_dev)
        sh_t = tuple(int(s) for s in strip_shape)
        if self._closed or not self._slot_valid[q_i]:
            raise RuntimeError(f"QDiskSpill slot q={q_i} is unallocated or was already released")
        self._wait_slot_writes(q_i)
        pf = self._prefetch_state
        if pf is not None and pf[0] == "strip" and int(pf[1]) == q_i and int(pf[2]) == off_i and pf[3] == sh_t:
            self._prefetch_state = None
            return (pf[4], pf[5])
        if pf is not None and pf[0] == "full" and int(pf[1]) == q_i:
            # Full slot was already prefetched; retain (fut, buf_map) across
            # strips 0..K-1 so strips 1..K-1 slice in-memory without re-reading.
            return ("from_full", q_i, off_i, sh_t, pf[2], pf[3])
        fd = self._ensure_open()
        sp = self._ensure_stripe_pool()
        ex = self._ensure_read_exec()
        st_bytes = int(math.prod(sh_t)) * int(self.dtype.itemsize)
        buf_map: dict = {}
        reads: list[tuple[int, np.ndarray, int]] = []
        for dev_idx, dev in enumerate(self.local_devices):
            buf = np.empty(sh_t, dtype=self.dtype, order="C")
            buf_map[dev] = buf
            reads.append((self._slot_dev_offset(q_i, dev_idx) + off_i, buf, st_bytes))
        fut = ex.submit(_qspill_read_slot_worker, fd, tuple(reads), sp)
        return (fut, buf_map)

    def finish_read_strip(
        self,
        token: tuple,
        *,
        agree: bool = False,
        raise_err: bool = True,
    ) -> dict:
        """Complete a :meth:`submit_read_strip` token and return ``{dev: np.ndarray}``.

        When ``raise_err=False`` (and ``agree=False``), background POSIX errors
        are recorded into ``self._worker_err`` without raising mid-loop so a
        caller can execute a single collective ``check_errors(agree=True)``
        after every rank exits the strip loop uniformly.
        """
        if token and token[0] == "from_full":
            _, q_i, off_i, sh_t, fut, full_map = token
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                self._record_err(exc)
            finally:
                wait([fut])
            st_bytes = int(math.prod(sh_t)) * int(self.dtype.itemsize)
            pf = self._prefetch_state
            if (
                pf is not None
                and pf[0] == "full"
                and int(pf[1]) == int(q_i)
                and (int(off_i) + st_bytes) >= self.dev_slot_bytes
            ):
                self._prefetch_state = None
            if agree or raise_err:
                self.check_errors(agree=agree, stage="q_disk_spill.read_strip")
            out: dict = {}
            for dev, arr in full_map.items():
                mv = memoryview(arr).cast("B")[off_i : off_i + st_bytes]
                out[dev] = np.frombuffer(mv, dtype=self.dtype).reshape(sh_t).copy()
            return out
        fut, buf_map = token
        try:
            fut.result()
        except BaseException as exc:  # noqa: BLE001
            self._record_err(exc)
        finally:
            wait([fut])
        if agree or raise_err:
            self.check_errors(agree=agree, stage="q_disk_spill.read_strip")
        return buf_map

    def read_diag_sum(
        self, q_idx: int, dev, r_idx: np.ndarray, c_idx: np.ndarray,
    ) -> float:
        """Sum real diagonal entries ``(r_idx, c_idx)`` via coalesced row-strip reads."""
        q_i = int(q_idx)
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        self._wait_slot_writes(q_i)
        if self._fd is None or not self._slot_valid[q_i]:
            return 0.0
        rows = np.asarray(r_idx, dtype=np.int64).reshape(-1)
        cols = np.asarray(c_idx, dtype=np.int64).reshape(-1)
        n_el = int(rows.size)
        if n_el == 0:
            return 0.0
        nc_tot = int(self.local_shape[2])
        itemsize = int(self.dtype.itemsize)
        base_off = self._slot_dev_offset(q_i, dev_idx)
        row_stride = nc_tot * itemsize
        if n_el > 16 and row_stride <= _QSPILL_RMW_STRIP_BYTES:
            if not bool(np.all(rows[:-1] <= rows[1:])):
                order = np.argsort(rows, kind="mergesort")
                rows = rows[order]
                cols = cols[order]
            r_max = int(rows[-1])
            s_rows = max(1, min(r_max - int(rows[0]) + 1, _QSPILL_RMW_STRIP_BYTES // max(1, row_stride)))
            buf = np.empty((s_rows, nc_tot), dtype=self.dtype, order="C")
            sp = self._ensure_stripe_pool()
            total = 0.0
            idx = 0
            while idx < n_el:
                r_cur = int(rows[idx])
                r_lim = min(r_max + 1, r_cur + s_rows)
                idx_end = int(np.searchsorted(rows, r_lim, side="left"))
                r_hi = int(rows[idx_end - 1]) + 1
                strip = buf[: r_hi - r_cur]
                strip_off = base_off + r_cur * row_stride
                _pread_parallel(self._fd, strip, strip_off, int(strip.nbytes), stripe_pool=sp)
                vals = strip[rows[idx:idx_end] - r_cur, cols[idx:idx_end]]
                total += float(np.sum(np.real(vals)))
                idx = idx_end
            return total
        buf1 = np.empty((1,), dtype=self.dtype)
        total = 0.0
        for r, c in zip(rows, cols):
            off = base_off + (int(r) * nc_tot + int(c)) * itemsize
            _dispatch_pread_exact(self._fd, buf1, off, itemsize)
            total += float(np.real(buf1[0]))
        return total

    def add_diag_elements(
        self, q_idx: int, dev, r_idx: np.ndarray, c_idx: np.ndarray, delta,
    ) -> None:
        """Add ``delta`` to diagonal entries ``(r_idx, c_idx)`` via coalesced row-strip RMW."""
        q_i = int(q_idx)
        dev_idx = self._dev_to_idx[dev] if not isinstance(dev, int) else int(dev)
        self._drop_prefetch(only_q=q_i)
        self._wait_slot_writes(q_i)
        fd = self._ensure_open()
        rows = np.asarray(r_idx, dtype=np.int64).reshape(-1)
        cols = np.asarray(c_idx, dtype=np.int64).reshape(-1)
        n_el = int(rows.size)
        if n_el == 0:
            self._slot_valid[q_i] = True
            return
        nc_tot = int(self.local_shape[2])
        itemsize = int(self.dtype.itemsize)
        base_off = self._slot_dev_offset(q_i, dev_idx)
        d_val = self.dtype.type(delta)
        row_stride = nc_tot * itemsize
        if n_el > 16 and row_stride <= _QSPILL_RMW_STRIP_BYTES:
            if not bool(np.all(rows[:-1] <= rows[1:])):
                order = np.argsort(rows, kind="mergesort")
                rows = rows[order]
                cols = cols[order]
            r_max = int(rows[-1])
            s_rows = max(1, min(r_max - int(rows[0]) + 1, _QSPILL_RMW_STRIP_BYTES // max(1, row_stride)))
            buf = np.empty((s_rows, nc_tot), dtype=self.dtype, order="C")
            sp = self._ensure_stripe_pool()
            idx = 0
            while idx < n_el:
                r_cur = int(rows[idx])
                r_lim = min(r_max + 1, r_cur + s_rows)
                idx_end = int(np.searchsorted(rows, r_lim, side="left"))
                r_hi = int(rows[idx_end - 1]) + 1
                strip = buf[: r_hi - r_cur]
                strip_off = base_off + r_cur * row_stride
                strip_nb = int(strip.nbytes)
                _pread_parallel(fd, strip, strip_off, strip_nb, stripe_pool=sp)
                np.add.at(strip, (rows[idx:idx_end] - r_cur, cols[idx:idx_end]), d_val)
                _pwrite_parallel(fd, strip, strip_off, strip_nb, stripe_pool=sp)
                idx = idx_end
            self._slot_valid[q_i] = True
            return
        buf1 = np.empty((1,), dtype=self.dtype)
        for r, c in zip(rows, cols):
            off = base_off + (int(r) * nc_tot + int(c)) * itemsize
            _dispatch_pread_exact(fd, buf1, off, itemsize)
            buf1[0] = buf1[0] + d_val
            _dispatch_pwrite_exact(fd, buf1, off, itemsize)
        self._slot_valid[q_i] = True

    def release_slot(self, q_idx: int) -> None:
        """Invalidate slot ``q_idx`` while keeping the single scratch file open for in-place reuse."""
        q_i = int(q_idx)
        if q_i < 0 or q_i >= len(self._slot_valid):
            return
        self._drop_prefetch(only_q=q_i)
        self._wait_slot_writes(q_i)
        self._slot_valid[q_i] = False

    def close(self, *, suppress_error: bool = False, agree: bool = False) -> None:
        """Drain all background threads, close fd, and immediately unlink the scratch file."""
        entries = self._write_futs
        self._write_futs = []
        self._in_flight_write_bytes = 0
        self._drain_write_entries(entries)
        self._drop_prefetch()
        if self._write_exec is not None:
            ex = self._write_exec
            self._write_exec = None
            ex.shutdown(wait=True)
        if self._read_exec is not None:
            ex = self._read_exec
            self._read_exec = None
            ex.shutdown(wait=True)
        if self._stripe_pool is not None:
            sp = self._stripe_pool
            self._stripe_pool = None
            sp.shutdown(wait=True)
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                os.close(fd)
            except OSError:
                pass
        with _QSPILL_LOCK:
            _ACTIVE_QSPILL_PATHS.discard(self.path)
        try:
            if os.path.lexists(self.path):
                os.unlink(self.path)
        except OSError:
            pass
        self._closed = True
        for i in range(len(self._slot_valid)):
            self._slot_valid[i] = False
        if not suppress_error:
            self.check_errors(agree=agree, stage="q_disk_spill.close")

    def delete(self) -> None:
        self.close(suppress_error=True, agree=False)

    def release(self) -> None:
        self.close(suppress_error=True, agree=False)

    def __enter__(self) -> "QDiskSpill":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(suppress_error=(exc_type is not None), agree=False)


# ---------------------------------------------------------------------------
# ZDiskSpill: rank-local contiguous async POSIX scratch store for ZStore(disk)
# ---------------------------------------------------------------------------

_ZSPILL_SEQ = itertools.count(1)
_DEFAULT_ZSPILL_COALESCE_BYTES = 256 * 1024 * 1024  # 256 MiB 1-q k_gt coalesce cap


def _zspill_write_strip_worker(
    fd: int,
    writes: tuple[tuple[int, np.ndarray, int], ...],
    stripe_pool: ThreadPoolExecutor | None,
) -> None:
    """Pure-POSIX worker writing strips and advising ``POSIX_FADV_DONTNEED``."""
    for file_off, arr_c, nbytes in writes:
        _pwrite_parallel(fd, arr_c, file_off, nbytes, stripe_pool=stripe_pool)
        _qspill_fadvise_dontneed(fd, file_off, nbytes)


def _zspill_fadvise_willneed_worker(
    fd: int,
    ranges: tuple[tuple[int, int], ...],
) -> None:
    """Pure-POSIX worker issuing bounded ``POSIX_FADV_WILLNEED`` readahead hints."""
    for offset, nbytes in ranges:
        _qspill_fadvise_willneed(fd, offset, nbytes)


def _zspill_fadvise_dontneed_worker(
    fd: int,
    ranges: tuple[tuple[int, int], ...],
) -> None:
    """Pure-POSIX worker issuing ``POSIX_FADV_DONTNEED`` page-cache eviction hints."""
    for offset, nbytes in ranges:
        _qspill_fadvise_dontneed(fd, offset, nbytes)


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
    # When n_Gt == 1, all Q rows (Q, c, g_tile) are contiguous on disk!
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


def _zspill_finalizer_cleanup(state: list) -> None:
    """Best-effort resource teardown if a ``ZDiskSpill`` is GC'd without ``close()``."""
    # state = [fd, path, unlinked, write_exec, read_exec, hint_exec, stripe_pool, tile_pf_pool]
    for idx in (7, 3, 4, 5, 6):
        ex = state[idx]
        state[idx] = None
        if ex is not None:
            try:
                ex.shutdown(wait=True)
            except (OSError, RuntimeError):
                pass
    fd = state[0]
    state[0] = None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
    path = state[1]
    if path is not None:
        with _QSPILL_LOCK:
            _ACTIVE_QSPILL_PATHS.discard(path)
        if not state[2]:
            try:
                if os.path.lexists(path):
                    os.unlink(path)
            except OSError:
                pass


class _ZDiskSpillTilePrefetcher:
    """Scoped handle for double-buffered async (``k_gt``-coalesced) tile reads from :class:`ZDiskSpill`."""

    def __init__(self, spill: "ZDiskSpill") -> None:
        self._spill = spill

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

    def close(self, *, suppress_error: bool = False) -> None:
        self._spill.close_tile_prefetcher(suppress_error=suppress_error)

    def __enter__(self) -> "_ZDiskSpillTilePrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(suppress_error=(exc_type is not None))


class ZDiskSpill:
    """Rank-local contiguous async POSIX scratch store for ``ZStore(placement='disk')``.

    Each MPI rank owns ONE private binary scratch file in ``scratch_dir``:
    ``.lorrax_zstore_<tag>_r<rank>_<pid>_<seq>.bin``, prestriped with the
    rank-local Lustre policy (``<= 256`` aggregate OST objects across all ranks),
    unlinked immediately upon open when ``unlink_on_open=True`` (instant kernel /
    Lustre reclamation even on ``SIGKILL`` or Linux OOM-kill), and backed by
    ``close()`` + ``weakref.finalize`` + ``atexit`` defense-in-depth.

    **Layout C** per local device ``dev_idx``:
    ``(n_batch, Q, n_Gt, c, g_tile)`` (``complex128``, C-contiguous) with every
    batch slot 4 KiB-aligned (``batch_stride_bytes``):
    - Pass-1 write & Pass-2..M RMW stream through ONE contiguous sequential
      region per batch (``batch_bytes = Q * n_Gt * c * g_tile * 16``).
    - 1-``q`` ``V_q`` reads (``for q: for t:``) see all ``t = 0..n_Gt-1`` for a
      given ``(beta, q)`` contiguously, enabling ``k_gt``-tile coalesced
      ``<= 256 MiB`` reads (one contiguous ``pread`` per ``beta`` across ``k_gt``
      consecutive tiles).

    Invariants:
    - Background worker threads execute pure POSIX ``os.pread`` / ``os.pwrite`` /
      ``posix_fadvise`` and NumPy copies ONLY (zero JAX, zero MPI, zero HDF5).
    - Pending write staging stays bounded ``<= max_stage_bytes``; page cache is
      bounded via rolling ``<= 512 MiB`` ``WILLNEED`` hints (never blocking
      ``_read_exec``) and ``DONTNEED`` after finished writes & consumed tiles.
    - Sticky worker errors are agreed across ranks via ``agree_io_error`` using
      the rank/PID-independent ``self._agree_path``.
    """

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

        try:
            rank = int(jax.process_index())
        except Exception:  # noqa: BLE001
            rank = 0
        pid = int(os.getpid())
        with _QSPILL_LOCK:
            seq = next(_ZSPILL_SEQ)
        safe_tag = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_"
            for ch in str(tag or "zstore")
        )[:32]
        base_dir = (
            os.path.abspath(str(scratch_dir))
            if scratch_dir
            else os.path.abspath(tempfile.gettempdir())
        )
        self._scratch_dir = base_dir
        self.path = os.path.join(
            base_dir, f".lorrax_zstore_{safe_tag}_r{rank}_{pid}_{seq}.bin",
        )
        # Rank- and PID-independent logical key for collective agree_io_error().
        self._agree_path = f"z_disk_spill:{safe_tag}:{seq}"
        self.max_stage_bytes = max(4096, int(max_stage_bytes))
        self._stripe_workers = max(1, int(stripe_workers))
        self._async_write = bool(async_write)
        self._unlink_on_open = bool(unlink_on_open)
        self._unlinked = False

        self._lock = threading.Lock()
        self._fd: int | None = None
        self._closed = False
        self._worker_err: BaseException | None = None
        self._err_surfaced = False
        self._write_exec: ThreadPoolExecutor | None = None
        self._read_exec: ThreadPoolExecutor | None = None
        self._hint_exec: ThreadPoolExecutor | None = None
        self._stripe_pool: ThreadPoolExecutor | None = None
        # Pending write futures: (beta_i, dev_idx, w_lo, w_hi, nbytes, future)
        self._write_futs: list[tuple[int, int, int, int, int, object]] = []
        self._in_flight_write_bytes: int = 0
        self._fadvise_fut: object | None = None
        self._batch_written: list[bool] = [False] * self.n_batch
        self.batches_prefetched: int = 0

        # Tile prefetcher state (1-q k_gt-coalesced windows + multi-q tiles)
        self._tile_pf_pool: ThreadPoolExecutor | None = None
        self._tile_pf_max_inflight: int = 2
        self._tile_pf_io_threads: int = 4
        self._tile_pf_coalesce_bytes: int = _DEFAULT_ZSPILL_COALESCE_BYTES
        self._tile_pf_seq: int = 0
        self._tile_pf_pending: dict[int, tuple[list[object], dict, int]] = {}
        # Active 1-q coalesced windows: (q_i, t0, k_gt) -> [futs, buf_map, remaining_set, drained_bool]
        self._tile_pf_windows: dict[tuple[int, int, int], list] = {}
        self._tiles_served_from_prefetch: int = 0
        self._coalesced_windows_read: int = 0
        self._last_k_gt: int = 1

        # Defense-in-depth GC finalizer (holds no reference to self; always wait=True).
        # [fd, path, unlinked, write_exec, read_exec, hint_exec, stripe_pool, tile_pf_pool]
        self._cleanup_state: list = [None, self.path, False, None, None, None, None, None]
        self._finalizer = weakref.finalize(
            self, _zspill_finalizer_cleanup, self._cleanup_state,
        )

    @property
    def closed(self) -> bool:
        return bool(self._closed)

    @property
    def nbytes_host(self) -> int:
        total = int(self._in_flight_write_bytes)
        for _, buf_map, _ in self._tile_pf_pending.values():
            for arr in buf_map.values():
                total += int(getattr(arr, "nbytes", 0))
        for entry in self._tile_pf_windows.values():
            for arr in entry[1].values():
                total += int(getattr(arr, "nbytes", 0))
        return total

    @property
    def nbytes_disk(self) -> int:
        return int(self._total_file_bytes) if (self._fd is not None and not self._closed) else 0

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

    def _ensure_open(self) -> int:
        if self._closed:
            raise RuntimeError(f"ZDiskSpill({self.path!r}) is already closed")
        if self._fd is not None:
            return self._fd
        os.makedirs(self._scratch_dir, exist_ok=True)
        if self._total_file_bytes > 0:
            try:
                sc, ss = _rank_local_stripe_policy()
                prestripe_new_file(self.path, stripe_count=sc, stripe_size=ss)
            except (OSError, RuntimeError, ValueError):
                pass
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
        fd = os.open(self.path, flags, 0o600)
        try:
            if self._total_file_bytes > 0:
                os.ftruncate(fd, self._total_file_bytes)
            if self._unlink_on_open:
                try:
                    os.unlink(self.path)
                    self._unlinked = True
                except OSError:
                    self._unlinked = False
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
        self._fd = fd
        self._cleanup_state[0] = fd
        self._cleanup_state[2] = self._unlinked
        if not self._unlinked:
            with _QSPILL_LOCK:
                _ACTIVE_QSPILL_PATHS.add(self.path)
        return fd

    def _ensure_write_exec(self) -> ThreadPoolExecutor:
        if self._write_exec is None:
            self._write_exec = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-zspill-wr",
            )
            self._cleanup_state[3] = self._write_exec
        return self._write_exec

    def _ensure_read_exec(self) -> ThreadPoolExecutor:
        if self._read_exec is None:
            self._read_exec = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-zspill-rd",
            )
            self._cleanup_state[4] = self._read_exec
        return self._read_exec

    def _ensure_hint_exec(self) -> ThreadPoolExecutor:
        if self._hint_exec is None:
            self._hint_exec = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-zspill-hint",
            )
            self._cleanup_state[5] = self._hint_exec
        return self._hint_exec

    def _ensure_stripe_pool(self) -> ThreadPoolExecutor | None:
        if self._stripe_workers <= 1 or self.batch_bytes <= _DEFAULT_STRIPE_BYTES:
            return None
        if self._stripe_pool is None:
            self._stripe_pool = ThreadPoolExecutor(
                max_workers=self._stripe_workers, thread_name_prefix="lorrax-zspill-st",
            )
            self._cleanup_state[6] = self._stripe_pool
        return self._stripe_pool

    def _record_err(self, exc: BaseException) -> None:
        with self._lock:
            if self._worker_err is None:
                self._worker_err = exc

    def _drain_write_entries(
        self, entries: list[tuple[int, int, int, int, int, object]],
    ) -> None:
        if not entries:
            return
        futs = [e[5] for e in entries]
        try:
            for fut in futs:
                try:
                    fut.result()
                except BaseException as exc:  # noqa: BLE001
                    self._record_err(exc)
        finally:
            if futs:
                wait(futs)

    def _drain_fadvise(self) -> None:
        fut = self._fadvise_fut
        if fut is None:
            return
        self._fadvise_fut = None
        try:
            try:
                fut.result()
            except (OSError, RuntimeError):
                pass
        finally:
            wait([fut])

    def _submit_hint(self, fn, *args) -> None:
        if self._closed or self._fd is None:
            return
        self._drain_fadvise()
        ex = self._ensure_hint_exec()
        self._fadvise_fut = ex.submit(fn, *args)

    def _wait_batch_range_writes(
        self,
        beta: int,
        dev_idx: int | None = None,
        r_lo: int | None = None,
        r_hi: int | None = None,
    ) -> None:
        """Wait ONLY for in-flight writes overlapping ``(beta, dev_idx, [r_lo, r_hi))``."""
        if not self._write_futs:
            return
        beta_i = int(beta)
        keep: list[tuple[int, int, int, int, int, object]] = []
        match: list[tuple[int, int, int, int, int, object]] = []
        for entry in self._write_futs:
            e_beta, e_dev, w_lo, w_hi, nb, _ = entry
            same_batch = (e_beta == beta_i)
            same_dev = (dev_idx is None) or (e_dev == int(dev_idx))
            overlaps = (r_lo is None) or (w_lo < int(r_hi) and int(r_lo) < w_hi)
            if same_batch and same_dev and overlaps:
                match.append(entry)
                self._in_flight_write_bytes = max(0, self._in_flight_write_bytes - nb)
            else:
                keep.append(entry)
        self._write_futs = keep
        self._drain_write_entries(match)

    def _drain_writes_until_budget(self, incoming_bytes: int, cap: int) -> None:
        need = max(0, int(incoming_bytes))
        limit = max(need, int(cap))
        popped: list[tuple[int, int, int, int, int, object]] = []
        while self._write_futs and (self._in_flight_write_bytes + need > limit):
            entry = self._write_futs.pop(0)
            self._in_flight_write_bytes = max(0, self._in_flight_write_bytes - entry[4])
            popped.append(entry)
        self._drain_write_entries(popped)

    def check_errors(self, *, agree: bool = True, stage: str = "z_disk_spill") -> None:
        """Raise any sticky background POSIX error (agreed across ranks when ``agree=True``)."""
        with self._lock:
            err = self._worker_err
        if agree:
            from common.collectives import agree_io_error
            try:
                agree_io_error(err, path=self._agree_path, stage=stage)
            except BaseException:
                self._err_surfaced = True
                raise
        elif err is not None:
            self._err_surfaced = True
            raise err

    def flush(self, *, agree: bool = False) -> None:
        """Wait for all pending background POSIX writes and hints, then check errors."""
        entries = self._write_futs
        self._write_futs = []
        self._in_flight_write_bytes = 0
        self._drain_write_entries(entries)
        self._drain_fadvise()
        self.check_errors(agree=agree, stage="z_disk_spill.flush")

    def put_batch_strip_async(
        self,
        beta: int,
        dev,
        byte_offset_in_batch: int,
        host_strip: np.ndarray,
    ) -> None:
        """Asynchronously write a contiguous byte strip into batch ``beta`` (bounded staging)."""
        beta_i = int(beta)
        if beta_i < 0 or beta_i >= self.n_batch:
            raise IndexError(
                f"ZDiskSpill.put_batch_strip_async beta={beta_i} out of bounds [0, {self.n_batch})"
            )
        dev_idx = self._resolve_dev_idx(dev)
        fd = self._ensure_open()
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
        sp = self._ensure_stripe_pool()
        if not self._async_write:
            self._wait_batch_range_writes(beta_i, dev_idx, off_b, off_b + nb)
            try:
                _pwrite_parallel(fd, arr_c, file_off, nb, stripe_pool=sp)
                _qspill_fadvise_dontneed(fd, file_off, nb)
            except BaseException as exc:  # noqa: BLE001
                self._record_err(exc)
                raise
            self._batch_written[beta_i] = True
            return
        self._drain_writes_until_budget(nb, self.max_stage_bytes)
        ex = self._ensure_write_exec()
        fut = ex.submit(_zspill_write_strip_worker, fd, ((file_off, arr_c, nb),), sp)
        self._write_futs.append((beta_i, dev_idx, off_b, off_b + nb, nb, fut))
        self._in_flight_write_bytes += nb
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
        if self._closed or self._fd is None:
            return
        cap = max(4096, min(int(max_bytes), _DEFAULT_QSPILL_STAGE_BYTES))
        per_dev = max(4096, min(self.batch_bytes, cap // max(1, len(self.local_devices))))
        ranges = tuple(
            (self._batch_dev_offset(beta_i, dev_idx), per_dev)
            for dev_idx in range(len(self.local_devices))
        )
        self._submit_hint(_zspill_fadvise_willneed_worker, self._fd, ranges)
        self.batches_prefetched += 1

    def advise_batch_strip_willneed(
        self,
        beta: int,
        byte_offset_in_batch: int,
        nbytes: int,
    ) -> None:
        """Issue rolling bounded ``POSIX_FADV_WILLNEED`` for a future Pass-2 strip (never blocks ``_read_exec``)."""
        if self._closed or self._fd is None or int(nbytes) <= 0:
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
        self._submit_hint(_zspill_fadvise_willneed_worker, self._fd, ranges)

    def submit_read_batch_strip(
        self,
        beta: int,
        dev,
        byte_offset_in_batch: int,
        shape: tuple[int, ...],
    ) -> tuple:
        """Submit an async POSIX strip read for batch ``beta`` (single ``dev`` or all local devices when ``dev is None``)."""
        beta_i = int(beta)
        if beta_i < 0 or beta_i >= self.n_batch:
            raise IndexError(
                f"ZDiskSpill.submit_read_batch_strip beta={beta_i} out of bounds [0, {self.n_batch})"
            )
        if self._closed:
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
            self._wait_batch_range_writes(beta_i, dev_idx, off_i, off_i + st_bytes)

        if self._fd is None or (not self._batch_written[beta_i]) or st_bytes == 0:
            if single_dev:
                return (None, np.zeros(sh_t, dtype=self.dtype, order="C"))
            return (
                None,
                {d: np.zeros(sh_t, dtype=self.dtype, order="C") for _, d in targets},
            )

        sp = self._ensure_stripe_pool()
        ex = self._ensure_read_exec()
        reads: list[tuple[int, np.ndarray, int]] = []
        if single_dev:
            dev_idx, _ = targets[0]
            buf = np.empty(sh_t, dtype=self.dtype, order="C")
            reads.append((self._batch_dev_offset(beta_i, dev_idx) + off_i, buf, st_bytes))
            fut = ex.submit(_qspill_read_slot_worker, self._fd, tuple(reads), sp)
            return (fut, buf)
        buf_map: dict = {}
        for dev_idx, d_obj in targets:
            buf = np.empty(sh_t, dtype=self.dtype, order="C")
            buf_map[d_obj] = buf
            reads.append((self._batch_dev_offset(beta_i, dev_idx) + off_i, buf, st_bytes))
        fut = ex.submit(_qspill_read_slot_worker, self._fd, tuple(reads), sp)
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
        if fut is not None:
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                self._record_err(exc)
            finally:
                wait([fut])
        if agree or raise_err:
            self.check_errors(agree=agree, stage="z_disk_spill.read_strip")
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
        if self._closed or self._fd is None:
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
            self._submit_hint(_zspill_fadvise_dontneed_worker, self._fd, ranges)

    def _evict_multiq_tile_dontneed(self, t_i: int) -> None:
        if self._closed or self._fd is None:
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
            self._submit_hint(_zspill_fadvise_dontneed_worker, self._fd, ranges)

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

    def read_tile_host(
        self,
        t: int,
        q_idx: int | None = None,
        *,
        io_threads: int = 4,
        agree: bool = True,
    ) -> dict:
        """Read G-tile ``t`` (all ``Q`` or single ``q_idx``) across all ``n_batch`` batches into host buffers."""
        if self._closed:
            raise RuntimeError(f"ZDiskSpill({self.path!r}) is already closed")
        t_i, q_i, q_count = self._validate_tile_args(t, q_idx)
        entries = self._write_futs
        self._write_futs = []
        self._in_flight_write_bytes = 0
        self._drain_write_entries(entries)
        self._drain_fadvise()

        tile_shape = (q_count, self.n_batch, self.c, self.g_tile)
        if self._fd is None or (not any(self._batch_written)):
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

        if q_i is not None:
            win_map = {
                dev: np.empty((self.n_batch, 1, self.c, self.g_tile), dtype=self.dtype, order="C")
                for dev in self.local_devices
            }
            dev_bufs = tuple((idx, win_map[dev]) for idx, dev in enumerate(self.local_devices))
            if self._tile_pf_pool is not None and self.n_batch > 1:
                chunks = self._tile_chunks(self._tile_pf_io_threads)
                futs: list[object] = []
                try:
                    for b0, b1 in chunks:
                        futs.append(
                            self._tile_pf_pool.submit(
                                _zspill_read_1q_window_chunk_worker,
                                self._fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                                self.q_slab_bytes, self.atom_bytes, q_i, t_i, 1,
                                b0, b1, written_snap, dev_bufs,
                            )
                        )
                    for fut in futs:
                        try:
                            fut.result()
                        except BaseException as exc:  # noqa: BLE001
                            self._record_err(exc)
                except BaseException as exc:  # noqa: BLE001
                    self._record_err(exc)
                finally:
                    if futs:
                        wait(futs)
            elif threads > 1 and self.n_batch > 1 and total_bytes >= (1 << 20):
                chunks = self._tile_chunks(threads)
                try:
                    with ThreadPoolExecutor(
                        max_workers=len(chunks), thread_name_prefix="lorrax-zspill-trd",
                    ) as pool:
                        futs = [
                            pool.submit(
                                _zspill_read_1q_window_chunk_worker,
                                self._fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                                self.q_slab_bytes, self.atom_bytes, q_i, t_i, 1,
                                b0, b1, written_snap, dev_bufs,
                            )
                            for b0, b1 in chunks
                        ]
                        for fut in futs:
                            try:
                                fut.result()
                            except BaseException as exc:  # noqa: BLE001
                                self._record_err(exc)
                except BaseException as exc:  # noqa: BLE001
                    self._record_err(exc)
            else:
                try:
                    _zspill_read_1q_window_chunk_worker(
                        self._fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                        self.q_slab_bytes, self.atom_bytes, q_i, t_i, 1,
                        0, self.n_batch, written_snap, dev_bufs,
                    )
                except BaseException as exc:  # noqa: BLE001
                    self._record_err(exc)
            self._evict_1q_window_dontneed(q_i, t_i, 1)
            self.check_errors(agree=agree, stage="z_disk_spill.read_tile")
            return {
                dev: arr.reshape(1, self.n_batch, self.c, self.g_tile)
                for dev, arr in win_map.items()
            }

        buf_map = {
            dev: np.empty(tile_shape, dtype=self.dtype, order="C")
            for dev in self.local_devices
        }
        dev_bufs = tuple((idx, buf_map[dev]) for idx, dev in enumerate(self.local_devices))
        if self._tile_pf_pool is not None and self.n_batch > 1:
            chunks = self._tile_chunks(self._tile_pf_io_threads)
            futs = []
            try:
                for b0, b1 in chunks:
                    futs.append(
                        self._tile_pf_pool.submit(
                            _zspill_read_multiq_tile_chunk_worker,
                            self._fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                            self.q_slab_bytes, self.atom_bytes, self.Q, self.n_Gt, t_i,
                            b0, b1, written_snap, dev_bufs, self.dtype, self.c, self.g_tile,
                        )
                    )
                for fut in futs:
                    try:
                        fut.result()
                    except BaseException as exc:  # noqa: BLE001
                        self._record_err(exc)
            except BaseException as exc:  # noqa: BLE001
                self._record_err(exc)
            finally:
                if futs:
                    wait(futs)
        elif threads > 1 and self.n_batch > 1 and total_bytes >= (1 << 20):
            chunks = self._tile_chunks(threads)
            try:
                with ThreadPoolExecutor(
                    max_workers=len(chunks), thread_name_prefix="lorrax-zspill-trd",
                ) as pool:
                    futs = [
                        pool.submit(
                            _zspill_read_multiq_tile_chunk_worker,
                            self._fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                            self.q_slab_bytes, self.atom_bytes, self.Q, self.n_Gt, t_i,
                            b0, b1, written_snap, dev_bufs, self.dtype, self.c, self.g_tile,
                        )
                        for b0, b1 in chunks
                    ]
                    for fut in futs:
                        try:
                            fut.result()
                        except BaseException as exc:  # noqa: BLE001
                            self._record_err(exc)
            except BaseException as exc:  # noqa: BLE001
                self._record_err(exc)
        else:
            try:
                _zspill_read_multiq_tile_chunk_worker(
                    self._fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                    self.q_slab_bytes, self.atom_bytes, self.Q, self.n_Gt, t_i,
                    0, self.n_batch, written_snap, dev_bufs, self.dtype, self.c, self.g_tile,
                )
            except BaseException as exc:  # noqa: BLE001
                self._record_err(exc)
        self._evict_multiq_tile_dontneed(t_i)
        self.check_errors(agree=agree, stage="z_disk_spill.read_tile")
        return buf_map

    def open_tile_prefetcher(
        self,
        *,
        max_inflight: int = 2,
        io_threads: int = 4,
        coalesce_bytes: int = _DEFAULT_ZSPILL_COALESCE_BYTES,
    ) -> _ZDiskSpillTilePrefetcher:
        """Open the parallel async tile prefetcher (with Layout-C ``k_gt`` coalescing for 1-``q``)."""
        if self._closed:
            raise RuntimeError(f"ZDiskSpill({self.path!r}) is already closed")
        self.close_tile_prefetcher(suppress_error=True)
        self.flush(agree=False)
        self._tile_pf_max_inflight = max(1, int(max_inflight))
        self._tile_pf_io_threads = max(1, int(io_threads))
        self._tile_pf_coalesce_bytes = max(1, int(coalesce_bytes))
        self._tiles_served_from_prefetch = 0
        self._coalesced_windows_read = 0
        self._last_k_gt = 1
        self._tile_pf_pool = ThreadPoolExecutor(
            max_workers=self._tile_pf_io_threads,
            thread_name_prefix="lorrax-zspill-tpf",
        )
        self._cleanup_state[7] = self._tile_pf_pool
        return _ZDiskSpillTilePrefetcher(self)

    def _find_live_1q_window(self, q_i: int, t_i: int) -> tuple[int, int, int] | None:
        for wkey in self._tile_pf_windows:
            wq, wt0, wk = wkey
            if wq == q_i and wt0 <= t_i < (wt0 + wk):
                return wkey
        return None

    def submit_tile(self, t: int, q_idx: int | None = None) -> tuple:
        """Schedule async background read for G-tile ``(t, q_idx)`` (with ``k_gt`` coalescing for 1-``q``)."""
        if self._closed:
            raise RuntimeError(f"ZDiskSpill({self.path!r}) is already closed")
        t_i, q_i, q_count = self._validate_tile_args(t, q_idx)
        self._tile_pf_seq += 1
        seq = self._tile_pf_seq
        if self._tile_pf_pool is None:
            return ("deferred", seq, t_i, q_i)

        if q_i is not None:
            existing = self._find_live_1q_window(q_i, t_i)
            if existing is not None:
                return ("window", existing, t_i, q_i)
            active_slots = len(self._tile_pf_windows) + len(self._tile_pf_pending)
            if active_slots >= self._tile_pf_max_inflight:
                return ("deferred", seq, t_i, q_i)
            one_tile_bytes = max(1, len(self.local_devices) * self.n_batch * self.atom_bytes)
            k_gt = max(1, min(self.n_Gt - t_i, int(self._tile_pf_coalesce_bytes // one_tile_bytes)))
            self._last_k_gt = k_gt
            wkey = (q_i, t_i, k_gt)
            win_shape = (self.n_batch, k_gt, self.c, self.g_tile)
            if self._fd is None or (not any(self._batch_written)):
                buf_map = {
                    dev: np.zeros(win_shape, dtype=self.dtype, order="C")
                    for dev in self.local_devices
                }
                self._tile_pf_windows[wkey] = [[], buf_map, set(range(t_i, t_i + k_gt)), False]
                return ("window", wkey, t_i, q_i)
            buf_map = {
                dev: np.empty(win_shape, dtype=self.dtype, order="C")
                for dev in self.local_devices
            }
            dev_bufs = tuple((idx, buf_map[dev]) for idx, dev in enumerate(self.local_devices))
            written_snap = tuple(self._batch_written)
            chunks = self._tile_chunks(self._tile_pf_io_threads)
            futs: list[object] = []
            try:
                for b0, b1 in chunks:
                    futs.append(
                        self._tile_pf_pool.submit(
                            _zspill_read_1q_window_chunk_worker,
                            self._fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
                            self.q_slab_bytes, self.atom_bytes, q_i, t_i, k_gt,
                            b0, b1, written_snap, dev_bufs,
                        )
                    )
            except BaseException:
                for f in futs:
                    f.cancel()
                if futs:
                    wait(futs)
                raise
            self._tile_pf_windows[wkey] = [futs, buf_map, set(range(t_i, t_i + k_gt)), False]
            return ("window", wkey, t_i, q_i)

        # Multi-q (q_idx is None)
        active_slots = len(self._tile_pf_windows) + len(self._tile_pf_pending)
        if active_slots >= self._tile_pf_max_inflight:
            return ("deferred", seq, t_i, q_i)
        tile_shape = (q_count, self.n_batch, self.c, self.g_tile)
        if self._fd is None or (not any(self._batch_written)):
            buf_map = {
                dev: np.zeros(tile_shape, dtype=self.dtype, order="C")
                for dev in self.local_devices
            }
            self._tile_pf_pending[seq] = ([], buf_map, t_i)
            return ("prefetched", seq, t_i, q_i)
        buf_map = {
            dev: np.empty(tile_shape, dtype=self.dtype, order="C")
            for dev in self.local_devices
        }
        dev_bufs = tuple((idx, buf_map[dev]) for idx, dev in enumerate(self.local_devices))
        written_snap = tuple(self._batch_written)
        chunks = self._tile_chunks(self._tile_pf_io_threads)
        futs = []
        try:
            for b0, b1 in chunks:
                futs.append(
                    self._tile_pf_pool.submit(
                        _zspill_read_multiq_tile_chunk_worker,
                        self._fd, self.batch_stride_bytes, self.dev_batch_stride_bytes,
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
        self._tile_pf_pending[seq] = (futs, buf_map, t_i)
        return ("prefetched", seq, t_i, q_i)

    def get_tile(self, token: tuple, *, agree: bool = True) -> dict:
        """Complete a :meth:`submit_tile` token and return ``{dev: np.ndarray}``."""
        kind, key_or_seq, t_i, q_i = token
        if kind == "window":
            wkey = key_or_seq
            entry = self._tile_pf_windows.get(wkey)
            if entry is not None:
                futs, win_buf_map, remaining, drained = entry
                if not drained:
                    try:
                        for fut in futs:
                            try:
                                fut.result()
                            except BaseException as exc:  # noqa: BLE001
                                self._record_err(exc)
                    finally:
                        if futs:
                            wait(futs)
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
                try:
                    for fut in futs:
                        try:
                            fut.result()
                        except BaseException as exc:  # noqa: BLE001
                            self._record_err(exc)
                finally:
                    if futs:
                        wait(futs)
                self._evict_multiq_tile_dontneed(tile_idx)
                self.check_errors(agree=agree, stage="z_disk_spill.read_tile")
                self._tiles_served_from_prefetch += 1
                return buf_map
        return self.read_tile_host(
            t_i, q_idx=q_i, io_threads=self._tile_pf_io_threads, agree=agree,
        )

    def close_tile_prefetcher(self, *, suppress_error: bool = False) -> None:
        """Drain & close the tile prefetcher pool."""
        pending = list(self._tile_pf_pending.values())
        self._tile_pf_pending.clear()
        windows = list(self._tile_pf_windows.values())
        self._tile_pf_windows.clear()
        all_futs: list[object] = []
        for futs, _, _ in pending:
            for f in futs:
                f.cancel()
            all_futs.extend(futs)
        for entry in windows:
            for f in entry[0]:
                f.cancel()
            all_futs.extend(entry[0])
        if all_futs:
            try:
                for fut in all_futs:
                    if not fut.cancelled():
                        try:
                            fut.result()
                        except BaseException as exc:  # noqa: BLE001
                            self._record_err(exc)
            finally:
                wait(all_futs)
        if self._tile_pf_pool is not None:
            pool = self._tile_pf_pool
            self._tile_pf_pool = None
            self._cleanup_state[7] = None
            pool.shutdown(wait=True)
        if not suppress_error:
            self.check_errors(agree=False, stage="z_disk_spill.close_tile_pf")

    def close(self, *, suppress_error: bool = False, agree: bool = False) -> None:
        """Drain all executors, close fd, and unlink the rank-local scratch file."""
        self.close_tile_prefetcher(suppress_error=True)
        entries = self._write_futs
        self._write_futs = []
        self._in_flight_write_bytes = 0
        self._drain_write_entries(entries)
        self._drain_fadvise()
        if self._write_exec is not None:
            ex = self._write_exec
            self._write_exec = None
            self._cleanup_state[3] = None
            ex.shutdown(wait=True)
        if self._read_exec is not None:
            ex = self._read_exec
            self._read_exec = None
            self._cleanup_state[4] = None
            ex.shutdown(wait=True)
        if self._hint_exec is not None:
            ex = self._hint_exec
            self._hint_exec = None
            self._cleanup_state[5] = None
            ex.shutdown(wait=True)
        if self._stripe_pool is not None:
            sp = self._stripe_pool
            self._stripe_pool = None
            self._cleanup_state[6] = None
            sp.shutdown(wait=True)
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            self._cleanup_state[0] = None
            try:
                os.close(fd)
            except OSError:
                pass
        with _QSPILL_LOCK:
            _ACTIVE_QSPILL_PATHS.discard(self.path)
        if not self._unlinked:
            try:
                if os.path.lexists(self.path):
                    os.unlink(self.path)
            except OSError:
                pass
        self._unlinked = True
        self._cleanup_state[2] = True
        if self._finalizer is not None:
            self._finalizer.detach()
        self._closed = True
        for i in range(len(self._batch_written)):
            self._batch_written[i] = False
        if not suppress_error and not self._err_surfaced:
            self.check_errors(agree=agree, stage="z_disk_spill.close")

    def __enter__(self) -> "ZDiskSpill":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(suppress_error=(exc_type is not None), agree=False)


