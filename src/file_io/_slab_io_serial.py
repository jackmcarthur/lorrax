"""Serial SlabIO backend — the single-process emulated-CPU-mesh tier.

Selected by :class:`file_io.slab_io.SlabIO` exclusively when
``common.collectives.mesh_is_emulated(mesh)`` holds on CPU (``process_count() == 1``,
multi-device host mesh). Refuses ``process_count() > 1``, non-emulated meshes,
and non-CPU platforms at construction. Moves one shard at a time over ``h5py``
and declares its open to :mod:`file_io.hdf5_owner` under ``STACK_H5PY``.
"""
from __future__ import annotations

import os
from typing import Sequence

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import mesh_is_emulated, process_count
from common.log import get_logger

from . import h5_journal as _journal
from ._slab_io_ffi import (
    _DatasetGeometry,
    _publish_metadata,
    _replace_inode_for_write,
    _shard_divisors,
    _snapshot_deferred_attrs,
)
from .commit_state import open_h5_settled
from .hdf5_owner import STACK_H5PY

log = get_logger(__name__)

_ANNOUNCED: set = set()


def announce_tier(mesh) -> None:
    """Emit one debug log line per ``(devices, processes)`` on first emulated open."""
    key = (int(mesh.devices.size), int(process_count()))
    if key in _ANNOUNCED:
        return
    _ANNOUNCED.add(key)
    log.debug(f"  [SlabIO] transport = serial (auto, {key[1]} process, "
              f"{key[0]} devices) — an emulated mesh has no per-process MPI "
              f"world for the phdf5 hyperslab (ffi.io.open_file refuses "
              f"p*q != process_count); host h5py moves one shard at a time, "
              f"and every shard is this process's own.")


def _index_bounds(index, shape: Sequence[int]) -> tuple[tuple[int, ...],
                                                        tuple[int, ...]]:
    """Return ``(starts, stops)`` per dim for a shard slice tuple (replicated dims full)."""
    starts, stops = [], []
    for d, sl in enumerate(index):
        lo = 0 if sl.start is None else int(sl.start)
        hi = int(shape[d]) if sl.stop is None else int(sl.stop)
        starts.append(lo)
        stops.append(hi)
    return tuple(starts), tuple(stops)


class _SerialBackend(_DatasetGeometry):
    """Single-process h5py SlabIO backend for emulated CPU meshes."""

    journal_stack = STACK_H5PY
    retained_previous_write_inputs = 0

    def write_device_scratch(self, _name, _value):
        """Synchronous host writes retain no device input or native device work."""
        return 0

    def __init__(self, path: str, mesh: Mesh, *, mode: str,
                 skip_commit_check: bool = False) -> None:
        if int(process_count()) > 1:
            raise RuntimeError(
                "SlabIO serial tier refusal\n"
                f"  file  : {path}\n"
                f"  got   : jax.process_count() = {int(process_count())} with "
                f"a {'x'.join(str(int(mesh.shape[a])) for a in mesh.axis_names)}"
                f" mesh.\n"
                "  want  : the serial tier is the EMULATED-mesh tier and is "
                "selectable only at process_count() == 1, where every mesh "
                "cell is this process's own device.  Above one process it "
                "would have each rank overwrite its peers' hyperslabs "
                "through separate h5py handles, with no error anywhere.\n"
                "  fix   : build the mesh from the process count and let the "
                "phdf5 FFI transport serve it (that is the production path "
                "at P > 1), or run single-process with "
                "--xla_force_host_platform_device_count for the emulated "
                "geometry.\n"
                "  doc   : docs/architecture/slab_io.md")
        if not mesh_is_emulated(mesh):
            raise RuntimeError(
                "SlabIO serial tier refusal\n"
                f"  file  : {path}\n"
                f"  got   : mesh.devices.size = {int(mesh.devices.size)} at "
                f"process_count() = {int(process_count())}, which is not an "
                f"emulated mesh.\n"
                "  want  : common.collectives.mesh_is_emulated(mesh).  A "
                "1x1 mesh at one process is served by the phdf5 FFI "
                "transport like every other non-emulated geometry; there is "
                "no second path for it and this tier must not become one.\n"
                "  fix   : construct SlabIO normally — file_io.slab_io picks "
                "the transport from the same predicate.\n"
                "  doc   : docs/architecture/slab_io.md")
        from ffi.gate import mesh_ffi_platform
        plat = mesh_ffi_platform(mesh)
        if plat != "cpu":
            raise RuntimeError(
                "SlabIO serial tier refusal\n"
                f"  file  : {path}\n"
                f"  got   : an emulated mesh of {int(mesh.devices.size)} "
                f"{plat!r} devices in one process.\n"
                "  want  : the serial tier is the CPU-emulation tier.  A "
                "single-process multi-GPU mesh is not an emulation, it is "
                "the geometry deleted with the cuSOLVERMg backend "
                "(docs/architecture/slab_io.md), and phdf5 refuses it at "
                "src/ffi/io.py:120.  Serving it here would turn that "
                "refusal into a silent serial-h5py downgrade.\n"
                "  fix   : launch one process per GPU and let the phdf5 FFI "
                "transport serve the mesh (the production path), or build "
                "the mesh from jax.devices('cpu') with "
                "--xla_force_host_platform_device_count for the emulated "
                "geometry this tier exists for.\n"
                "  doc   : docs/architecture/slab_io.md")
        if mode not in ("w", "a", "r"):
            raise ValueError(
                "SlabIO serial tier refusal\n"
                f"  file  : {path}\n"
                f"  got   : mode={mode!r}.\n"
                "  want  : mode must be w/a/r, the same three the phdf5 "
                "transport accepts (src/ffi/io.py:115) — 'w' truncate+create "
                "(replacing the inode), 'a' append-or-create, 'r' read-only. "
                "h5py accepts 'r+', 'x' and 'w-' as well; SlabIO does not, "
                "and a tier that took them would mean mode has a different "
                "vocabulary depending on the device geometry.\n"
                "  fix   : pass one of 'w', 'a', 'r'.\n"
                "  doc   : docs/architecture/slab_io.md")
        announce_tier(mesh)

        self.path = str(path)
        self.mesh = mesh
        self.mode = mode
        if mode == "w":
            _replace_inode_for_write(self.path)

        from .hdf5_owner import note_close, note_open
        self._owner_token: int | None = note_open(
            self.path, STACK_H5PY, mode,
            where=f"SlabIO/_SerialBackend({os.path.basename(self.path)}, "
                  f"mode={mode!r})")
        try:
            with _journal.op_scope("open", self.path, stack=STACK_H5PY,
                                   mode=mode):
                self._h5 = open_h5_settled(self.path, mode)
                from .commit_state import assert_committed, set_commit_state
                if mode in ('a', 'r') and not skip_commit_check:
                    assert_committed(self._h5, path=self.path)
                if mode != 'r':
                    set_commit_state(self._h5, False)
        except BaseException:
            try:
                if getattr(self, '_h5', None) is not None:
                    self._h5.close()
            finally:
                note_close(self.path, self._owner_token)
                self._owner_token = None
            raise
        self.fh = 0
        self._geom_init()
        self._deferred_attrs: list[tuple[str, object]] = []
        self._deferred_ds_attrs: list[tuple] = []
        self._closed = False

    def _drain_pending(self) -> int:
        """Synchronous backend: zero bytes in flight."""
        return 0

    def stamp_dataset_attrs(
        self,
        name: str,
        attrs: dict,
        *,
        create_group: bool = False,
    ) -> None:
        """Queue HDF5 attributes on ``name`` (auto-creating a group when requested)."""
        snapped = _snapshot_deferred_attrs(attrs)
        if create_group:
            self._deferred_ds_attrs.append((str(name), snapped, True))
        else:
            self._deferred_ds_attrs.append((str(name), snapped))

    def _dataset_geom(self, name: str) -> tuple[tuple[int, ...], "np.dtype"]:
        got = self._ds_geom.get(str(name))
        if got is not None:
            return got
        if name not in self._h5:
            raise KeyError(
                f"SlabIO({os.path.basename(self.path)}): no dataset "
                f"{name!r} in the file")
        ds = self._h5[name]
        shape, dtype = tuple(int(s) for s in ds.shape), np.dtype(ds.dtype)
        self._remember_geom(name, shape, dtype)
        return shape, dtype

    def create_dataset(
        self,
        name: str,
        *,
        shape: Sequence[int],
        dtype,
        attrs: dict | None = None,
        early_alloc: bool = False,
    ) -> None:
        """Pre-create at logical shape; reuse on exact match, refuse on clash."""
        want_shape = tuple(int(s) for s in shape)
        want_dtype = np.dtype(dtype)
        with _journal.op_scope("create", self.path, stack=STACK_H5PY, ds=name,
                               cnt=want_shape, mode=self.mode):
            if early_alloc:
                from ._slab_io_contig import create_early_alloc_dataset_on_h5
                if name in self._h5:
                    ds = self._h5[name]
                    got_shape = tuple(int(s) for s in ds.shape)
                    got_dtype = np.dtype(ds.dtype)
                    if got_shape != want_shape or got_dtype != want_dtype:
                        raise ValueError(
                            f"SlabIO.create_dataset({name!r}) on "
                            f"{os.path.basename(self.path)}: the dataset exists "
                            f"as {got_shape}/{got_dtype.name} and you asked for "
                            f"{want_shape}/{want_dtype.name}.  SlabIO neither "
                            f"deletes-and-recreates (data loss) nor writes into "
                            f"the previous geometry (wrong extent, no symptom); "
                            f"pick one shape.")
                create_early_alloc_dataset_on_h5(
                    self._h5, name, shape=want_shape, dtype=want_dtype,
                    reuse_matching=True,
                )
            elif name in self._h5:
                ds = self._h5[name]
                got_shape = tuple(int(s) for s in ds.shape)
                got_dtype = np.dtype(ds.dtype)
                if got_shape != want_shape or got_dtype != want_dtype:
                    raise ValueError(
                        f"SlabIO.create_dataset({name!r}) on "
                        f"{os.path.basename(self.path)}: the dataset exists "
                        f"as {got_shape}/{got_dtype.name} and you asked for "
                        f"{want_shape}/{want_dtype.name}.  SlabIO neither "
                        f"deletes-and-recreates (data loss) nor writes into "
                        f"the previous geometry (wrong extent, no symptom); "
                        f"pick one shape.")
            else:
                self._h5.create_dataset(name, shape=want_shape,
                                        dtype=want_dtype)
        self._remember_geom(name, want_shape, want_dtype)
        if attrs:
            self._deferred_ds_attrs.append((name, _snapshot_deferred_attrs(attrs)))

    def write_slab(
        self,
        name: str,
        A,
        *,
        offset: Sequence[int] | None = None,
        global_shape: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        dtype=None,
        require_finite: bool = False,
    ) -> None:
        """Write ``A``'s distinct shards into ``name``, one shard at a time."""
        host = not isinstance(A, jax.Array)
        if host:
            A = np.asarray(A)
        sharding = (A.sharding
                    if (not host and isinstance(A.sharding, NamedSharding)
                        and A.sharding.mesh is self.mesh)
                    else None)
        off, slab_shape, _ds_shape, vshape, _mesh_shape = self._resolve_write_geometry(
            name, slab_shape=A.shape, offset=offset, global_shape=global_shape,
            valid_shape=valid_shape, sharding=sharding,
            create_fn=lambda g: self.create_dataset(
                name, shape=g,
                dtype=np.dtype(dtype) if dtype is not None else np.dtype(A.dtype)))

        ds = self._h5[name]
        if host:
            blocks = [((0,) * len(slab_shape), np.asarray(A))]
        else:
            blocks, seen = [], set()
            for shard in A.addressable_shards:
                starts, _stops = _index_bounds(shard.index, slab_shape)
                if starts in seen:
                    continue
                seen.add(starts)
                blocks.append((starts, np.asarray(shard.data)))
        if require_finite:
            for starts, block in blocks:
                if (np.issubdtype(block.dtype, np.inexact)
                        and not np.isfinite(block).all()):
                    raise ValueError(
                        f"GATE slab_io_write_finite: got: a non-finite value in the "
                        f"block of {name!r} at slab start {tuple(starts)}; want: every "
                        f"value finite (write_slab require_finite=True); nothing written")
        try:
            for starts, block in blocks:
                self._write_block(ds, block, starts, off, vshape)
        except BaseException as exc:
            self._write_error = exc
            raise

    @staticmethod
    def _write_block(ds, block: np.ndarray, starts: Sequence[int],
                     offset: Sequence[int], vshape: Sequence[int]) -> None:
        """Write the slice of one shard that lies within ``vshape``."""
        src, dst = [], []
        for d, n in enumerate(block.shape):
            lo = int(starts[d])
            hi = min(lo + int(n), int(vshape[d]))
            if hi <= lo:
                return
            src.append(slice(0, hi - lo))
            dst.append(slice(int(offset[d]) + lo, int(offset[d]) + hi))
        ds[tuple(dst)] = block[tuple(src)]

    def read_whole(self, name: str, *, dtype=None):
        """Read a small dataset (including scalars) as a host ``np.ndarray``."""
        arr = np.asarray(self._h5[name][()])
        return arr.astype(np.dtype(dtype), copy=False) if dtype is not None else arr

    def read_slab(
        self,
        name: str,
        *,
        shape: Sequence[int] | None = None,
        dtype=None,
        offset: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        mesh: Mesh | None = None,
        partition_spec: P | None = None,
        as_numpy: bool = False,
    ) -> jax.Array:
        """Read one hyperslab sharded by ``partition_spec``, one shard at a time."""
        mesh = mesh or self.mesh
        (_ds_shape, dtype, off, read_shape, vshape, _spec, sharding,
         axis_count_per_dim, axis_flat, mesh_shape) = self._prepare_read_slab(
            name, shape=shape, dtype=dtype, offset=offset,
            valid_shape=valid_shape, mesh=mesh, partition_spec=partition_spec)

        ds = self._h5[name]
        want = np.dtype(dtype)
        if as_numpy:
            out = np.zeros(tuple(int(s) for s in read_shape), dtype=want)
            src, dst = [], []
            empty = False
            for d in range(len(read_shape)):
                hi = min(int(read_shape[d]), int(vshape[d]))
                if hi <= 0:
                    empty = True
                    break
                dst.append(slice(0, hi))
                src.append(slice(int(off[d]), int(off[d]) + hi))
            if not empty:
                out[tuple(dst)] = np.asarray(ds[tuple(src)], dtype=want)
            return out
        divs = _shard_divisors(
            axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
            mesh_shape=mesh_shape, ndim=len(read_shape))
        n_distinct = int(np.prod(divs)) if len(divs) else 1
        cache: dict | None = {} if n_distinct < int(mesh.devices.size) else None

        def _block(index):
            starts, stops = _index_bounds(index, read_shape)
            if cache is not None and starts in cache:
                return cache[starts]
            out = np.zeros(tuple(hi - lo for lo, hi in zip(starts, stops)),
                           dtype=want)
            src, dst = [], []
            empty = False
            for d in range(len(read_shape)):
                lo, hi = starts[d], min(stops[d], int(vshape[d]))
                if hi <= lo:
                    empty = True
                    break
                dst.append(slice(0, hi - lo))
                src.append(slice(int(off[d]) + lo, int(off[d]) + hi))
            if not empty:
                out[tuple(dst)] = np.asarray(ds[tuple(src)], dtype=want)
            if cache is not None:
                cache[starts] = out
            return out

        return jax.make_array_from_callback(
            tuple(int(s) for s in read_shape), sharding, _block)

    def read_multi(self, requests, *, partition_spec, mesh: Mesh | None = None) -> list:
        """Serve N read_slab requests sequentially on the emulated single-process tier."""
        return [self.read_slab(r["name"], shape=r["shape"], dtype=r.get("dtype"),
                               offset=r.get("offset"), valid_shape=r.get("valid_shape"),
                               mesh=mesh, partition_spec=partition_spec)
                for r in requests]

    def read_slabs(
        self,
        name: str,
        *,
        shape: Sequence[int],
        offsets,
        valid_shapes,
        partition_spec: P,
        window_axis: int,
        dtype=None,
        mesh: Mesh | None = None,
    ) -> jax.Array:
        """Read n windows of one slab shape, packed along ``window_axis``."""
        mesh = mesh or self.mesh
        (_ds_shape, dtype, slab_shape, offsets_t, valid_t,
         _ac, _af, _ms, divs, per_rank_shape) = self._prepare_read_slabs(
            name, shape=shape, offsets=offsets, valid_shapes=valid_shapes,
            partition_spec=partition_spec, dtype=dtype, mesh=mesh)
        want = np.dtype(dtype)
        n_win = int(offsets_t.shape[0])
        out_shape = slab_shape[:window_axis] + (n_win,) + slab_shape[window_axis:]
        out_spec = P(*(tuple(partition_spec[:window_axis]) + (None,)
                       + tuple(partition_spec[window_axis:])))
        out_sharding = NamedSharding(mesh, out_spec)
        ds = self._h5[name]
        n_distinct = int(np.prod(divs)) if len(divs) else 1
        cache: dict | None = {} if n_distinct < int(mesh.devices.size) else None

        def _block(index):
            file_index = tuple(index[:window_axis]) + tuple(index[window_axis + 1:])
            starts, _stops = _index_bounds(file_index, slab_shape)
            if cache is not None and starts in cache:
                return cache[starts]
            blk = np.zeros((n_win,) + per_rank_shape, dtype=want)
            for w in range(n_win):
                src, dst, empty = [], [], False
                for d in range(len(slab_shape)):
                    cnt = min(int(per_rank_shape[d]),
                              int(valid_t[w, d]) - int(starts[d]))
                    if cnt <= 0:
                        empty = True
                        break
                    o = int(offsets_t[w, d]) + int(starts[d])
                    dst.append(slice(0, cnt))
                    src.append(slice(o, o + cnt))
                if not empty:
                    blk[w][tuple(dst)] = np.asarray(ds[tuple(src)], dtype=want)
            packed = np.moveaxis(blk, 0, window_axis)
            if cache is not None:
                cache[starts] = packed
            return packed

        return jax.make_array_from_callback(out_shape, out_sharding, _block)

    def close(self, *, publish_metadata: bool = True, commit: bool = True) -> None:
        """Close the h5py handle, release ownership claim, and publish deferred metadata."""
        if self._closed:
            return
        self._closed = True
        from .hdf5_owner import note_close
        attrs, ds_attrs = self._deferred_attrs, self._deferred_ds_attrs
        self._deferred_attrs, self._deferred_ds_attrs = [], []
        try:
            with _journal.op_scope("close", self.path, stack=STACK_H5PY,
                                   mode=self.mode):
                self._h5.close()
        finally:
            if self._owner_token is not None:
                note_close(self.path, self._owner_token)
                self._owner_token = None
        if self.mode == 'r':
            if attrs or ds_attrs:
                raise RuntimeError("SlabIO mode='r' acquired deferred write metadata")
            return
        error = getattr(self, '_context_error', None) or getattr(self, '_write_error', None)
        if error is not None:
            raise error
        if publish_metadata and (commit or attrs or ds_attrs):
            _publish_metadata(self.path, attrs, ds_attrs, commit=commit)
