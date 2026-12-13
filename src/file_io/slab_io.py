"""SlabIO — sharded-slab HDF5 I/O over collective phdf5 FFI (and emulated-CPU serial tier).

Each rank reads and writes its own hyperslab directly from/to the sharded
``jax.Array``; nothing larger than one rank's tile is materialized.
Emulated single-process multi-CPU meshes automatically use ``_SerialBackend``
(moving one shard at a time via ``h5py``). Callers state logical shapes:
``write_slab`` clips padded buffers to dataset extents, and ``read_slab``
rounds up to mesh-divisible shapes with zero fill when ``shape`` is omitted.
"""
from __future__ import annotations

from typing import Sequence

import jax
import numpy as np

from common.collectives import mesh_is_emulated

from . import h5_journal as _journal
from .io_timing import DISABLED, SlabIOTiming, enabled as _timing_enabled, timed
from ._slab_io_ffi import (
    AdaptiveChunkDecision,
    _FfiBackend,
    _with_expected_bytes,
    adaptive_chunk_bytes,
    assert_available,
    descend_inner_axis_plan,
    mesh_divisible_shape,
    probe_availability,
    probe_read_availability,
    quiesce_pending_io,
)
from ._slab_io_rank import StreamedBank, remove_stale_streamed_banks

__all__ = [
    "AdaptiveChunkDecision",
    "SlabIO",
    "StreamedBank",
    "adaptive_chunk_bytes",
    "descend_inner_axis_plan",
    "remove_stale_streamed_banks",
    "assert_available",
    "mesh_divisible_shape",
    "probe_availability",
    "probe_read_availability",
    "quiesce_pending_io",
]


class SlabIO:
    """Collective sharded-slab HDF5 file handle (use as a context manager).

    ``mode`` must be ``'w'`` (replaces inode so Lustre stripe hints take
    effect), ``'a'``, or ``'r'``. Ownership is enforced by
    :mod:`file_io.hdf5_owner`: close any writable ``h5py`` handle on ``path``
    before opening ``SlabIO``.
    """

    def __init__(
        self,
        path,
        *,
        mode: str,
        mesh=None,
        expected_bytes: int | None = None,
    ) -> None:
        self.path = str(path) if not isinstance(path, str) else path
        self.mode = mode
        self.expected_bytes = (
            None if expected_bytes is None else max(0, int(expected_bytes))
        )
        if mesh is None:
            raise ValueError(
                "SlabIO(mesh=...) is required: every slab read and write is "
                "collective over the device mesh the slabs are sharded on.  "
                "Pass the run's mesh (drivers hold it as `mesh_xy`).")
        self.mesh = mesh
        self._timing = (SlabIOTiming(self.path, mode)
                        if _timing_enabled() else DISABLED)
        if mesh_is_emulated(mesh):
            from ._slab_io_serial import _SerialBackend
            backend_cls = _SerialBackend
        else:
            backend_cls = _FfiBackend
        self._stack = backend_cls.journal_stack
        self._dvs = None
        if mode != "r" and backend_cls is _FfiBackend:
            from .paths import dvs_reason
            self._dvs = dvs_reason(self.path)
        try:
            with self._timing.measure("open"), _with_expected_bytes(
                self.expected_bytes if mode == "w" else None
            ):
                if backend_cls is _FfiBackend:
                    self._backend = backend_cls(
                        self.path, mesh=mesh, mode=mode,
                        expected_bytes=self.expected_bytes,
                    )
                else:
                    self._backend = backend_cls(self.path, mesh=mesh, mode=mode)
        except BaseException as exc:
            _journal.fail("open", self.path, exc, stack=self._stack, mode=mode)
            self._timing.finish()
            raise
        _journal.record("open", self.path, stack=self._stack, mode=mode,
                        handle=self._handle())

    def _handle(self):
        """Return live native handle int, or ``None`` once closed / on serial tier."""
        return getattr(getattr(self, "_backend", None), "fh", None) or None

    def __enter__(self) -> "SlabIO":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._backend._context_error = exc
        self.close()

    def close(self) -> None:
        """Collectively drain async writes, close HDF5, and publish deferred metadata."""
        native = None
        try:
            with self._timing.measure("close"):
                with _journal.op_scope("close", self.path, stack=self._stack,
                                       mode=self.mode, handle=self._handle()):
                    native = self._backend.close()
        finally:
            self._timing.finish(native)

    @timed("create_including_prior_write_wait")
    def create_dataset(
        self,
        name: str,
        *,
        shape: Sequence[int],
        dtype,
        attrs: dict | None = None,
    ) -> None:
        """Collectively pre-create a contiguous dataset at logical ``shape`` and ``dtype``.

        Idempotent on matching existing shape/dtype; refuses on mismatch.
        ``attrs`` are stamped on the dataset during rank-0 metadata commit at ``close()``.
        """
        dvs = getattr(self, "_dvs", None)
        if dvs is not None:
            from .paths import DVS_COLLECTIVE_LIMIT
            nbytes = int(np.prod([int(s) for s in shape])) * np.dtype(dtype).itemsize
            if nbytes > DVS_COLLECTIVE_LIMIT:
                raise RuntimeError(
                    f"GATE collective_write_on_dvs: {name!r} in {self.path} is "
                    f"{nbytes / 1e9:.1f} GB, a collective MPI-IO write, and {dvs}; DVS "
                    f"serves it at stripe width 1 (job 61163888: 440 GB at about 70 MB/s); "
                    f"want at most {DVS_COLLECTIVE_LIMIT / 1e9:.1f} GB there; fix: put the "
                    f"file on striped scratch (Perlmutter: $PSCRATCH), e.g. the run "
                    f"directory or a tmp/ symlink there")
        with _journal.op_scope("create", self.path, stack=self._stack, ds=name,
                               cnt=tuple(int(s) for s in shape),
                               mode=self.mode, handle=self._handle()):
            self._backend.create_dataset(
                name, shape=shape, dtype=dtype, attrs=attrs)

    @timed("attr_enqueue")
    def write_attr(self, name: str, value) -> None:
        """Queue a small replicated dataset for rank-0 publication at ``close()``."""
        with _journal.op_scope("attr_w", self.path, stack=self._stack, ds=name,
                               mode=self.mode, handle=self._handle()):
            self._backend.write_attr(name, value)

    @timed("attr_stamp_enqueue")
    def stamp_dataset_attrs(self, name: str, attrs: dict) -> None:
        """Queue HDF5 attributes on ``name`` for the rank-0 metadata commit at ``close()``."""
        _journal.record("attr_w", self.path, stack=self._stack, ds=name,
                        cnt=len(attrs), mode=self.mode,
                        handle=self._handle())
        self._backend._deferred_ds_attrs.append((str(name), dict(attrs)))

    @timed("write_wait")
    def sync_writes(self) -> None:
        """Collectively wait for queued async writes without closing the handle."""
        self._backend._drain_pending()

    @timed("write_enqueue")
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
        """Collectively enqueue a hyperslab write of sharded ``A`` (clips to dataset extent)."""
        with _journal.op_scope("write", self.path, stack=self._stack, ds=name,
                               off=offset, cnt=tuple(A.shape) if hasattr(
                                   A, "shape") else None,
                               mode=self.mode, handle=self._handle()):
            self._backend.write_slab(
                name, A,
                offset=offset, global_shape=global_shape,
                valid_shape=valid_shape,
                dtype=dtype,
                require_finite=require_finite,
            )

    @property
    def retained_previous_write_inputs(self) -> int:
        """Maximum queued/processing device operands; the producer is separate."""
        return self._backend.retained_previous_write_inputs

    def write_device_scratch(self, name, value) -> int:
        """Quote per-rank device scratch bytes for ``write_slab(name, value)`` without dispatch."""
        return self._backend.write_device_scratch(name, value)

    @timed("read_slab_sync")
    def read_slab(
        self,
        name: str,
        *,
        shape: Sequence[int] | None = None,
        dtype=None,
        offset: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        mesh=None,
        partition_spec=None,
        as_numpy: bool = False,
    ) -> jax.Array:
        """Collectively read a hyperslab sharded by ``partition_spec`` (zero-filled past dataset)."""
        mesh = mesh or self.mesh
        if shape is None and partition_spec is not None:
            shape = self._backend.padded_shape_for(
                name, mesh=mesh, partition_spec=partition_spec)
        with _journal.op_scope("read", self.path, stack=self._stack, ds=name,
                               off=offset,
                               cnt=None if shape is None else tuple(
                                   int(s) for s in shape),
                               mode=self.mode, handle=self._handle()):
            arr = self._backend.read_slab(
                name, shape=shape, dtype=dtype, offset=offset,
                valid_shape=valid_shape,
                mesh=mesh, partition_spec=partition_spec, as_numpy=as_numpy)
        if as_numpy and not isinstance(arr, np.ndarray):
            arr = np.asarray(jax.device_get(arr))
        return arr

    @timed("read_small_sync")
    def read_small(self, name: str, *, dtype=None) -> np.ndarray:
        """Collectively read a small replicated dataset (including rank-0 scalars) as host ndarray."""
        with _journal.op_scope("read", self.path, stack=self._stack, ds=name,
                               mode=self.mode, handle=self._handle()):
            return self._backend.read_whole(name, dtype=dtype)

    @timed("read_multi_dispatch")
    def read_multi(self, requests, *, partition_spec, mesh=None) -> list:
        """Collectively read N hyperslabs across datasets in one ``H5Dread_multi`` batch."""
        requests = list(requests)
        first = requests[0]["name"] if requests else "-"
        with _journal.op_scope("read", self.path, stack=self._stack,
                               ds=f"{first}+{max(len(requests) - 1, 0)}",
                               off=f"multi{len(requests)}", mode=self.mode,
                               handle=self._handle()):
            return self._backend.read_multi(
                requests, partition_spec=partition_spec, mesh=mesh or self.mesh)

    @timed("read_union_dispatch")
    def read_slabs(
        self,
        name: str,
        *,
        shape: Sequence[int],
        offsets,
        valid_shapes,
        partition_spec,
        window_axis: int,
        dtype=None,
        mesh=None,
    ) -> jax.Array:
        """Collectively read n disjoint ascending windows of ``shape`` via one union ``H5Dread``."""
        with _journal.op_scope("read", self.path, stack=self._stack, ds=name,
                               off=f"nwin{len(offsets)}",
                               cnt=tuple(int(s) for s in shape),
                               mode=self.mode, handle=self._handle()):
            return self._backend.read_slabs(
                name, shape=shape, offsets=offsets, valid_shapes=valid_shapes,
                partition_spec=partition_spec, window_axis=window_axis,
                dtype=dtype, mesh=mesh or self.mesh)
