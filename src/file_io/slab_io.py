"""SlabIO — sharded-slab HDF5 I/O over collective phdf5 FFI, emulated serial, and async POSIX contiguous tiers.

Each rank reads and writes its own hyperslab directly from/to the sharded
``jax.Array``; nothing larger than one rank's tile is materialized.
Emulated single-process multi-CPU meshes automatically use ``_SerialBackend``
(moving one shard at a time via ``h5py``). Callers state logical shapes:
``write_slab`` clips padded buffers to dataset extents, and ``read_slab``
rounds up to mesh-divisible shapes with zero fill when ``shape`` is omitted.

Contiguous async POSIX I/O (``create_dataset(..., early_alloc=True)``,
``open_prefetch(...)``, ``write_slab(..., async_contig=True)``,
``write_contig_batch(...)``, ``open_contig_local(...)``) is owned strictly
inside ``file_io._slab_io_contig`` and managed here with same-file safety,
sticky cross-rank error agreement, and transparent PHDF5 fallback.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Sequence

import jax
import numpy as np

from common.collectives import agree_io_error as _agree_io_error, barrier as _barrier, mesh_is_emulated

from . import h5_journal as _journal
from .io_timing import DISABLED, SlabIOTiming, enabled as _timing_enabled, timed
from ._disk_spill import QDiskSpill, ZDiskSpill
from ._rank_local_scratch import detach_host_array
from ._slab_io_contig import (
    PrefetchToken,
    SlabContigHandle,
    SlabPrefetcher,
    _ContigMultiDatasetWriter,
    _DEFAULT_STRIPE_BYTES,
    _DEFAULT_STRIP_BYTES,
    _agree_host_avail_bytes,
    _is_native_byteorder,
    create_contiguous_datasets_early_alloc as _create_contig_early_alloc,
    iter_device_shard_strips,
    probe_contiguous_dataset as _probe_contig_one,
    probe_contiguous_nd_datasets as _probe_contig_nd,
)
from ._slab_io_ffi import (
    AdaptiveChunkDecision,
    _FfiBackend,
    _assert_shared_directory,
    _normalize_window_tables,
    _publish_metadata,
    _validate_disjoint_ascending_windows,
    _with_expected_bytes,
    adaptive_chunk_bytes,
    assert_available,
    descend_inner_axis_plan,
    mesh_divisible_shape,
    prechecked_ro_open,
    probe_availability,
    probe_read_availability,
    quiesce_pending_io,
)
from ._slab_io_rank import StreamedBank, remove_stale_streamed_banks

__all__ = [
    "AdaptiveChunkDecision",
    "PrefetchToken",
    "QDiskSpill",
    "SlabContigHandle",
    "SlabIO",
    "SlabPrefetcher",
    "StreamedBank",
    "ZDiskSpill",
    "adaptive_chunk_bytes",
    "assert_available",
    "descend_inner_axis_plan",
    "detach_host_array",
    "iter_device_shard_strips",
    "mesh_divisible_shape",
    "prechecked_ro_open",
    "probe_availability",
    "probe_read_availability",
    "quiesce_pending_io",
    "remove_stale_streamed_banks",
]


@dataclass
class _BackendStateSnapshot:
    """Preserves PHDF5/serial backend geometry & deferred queues across contig transitions."""

    ds_geom: dict[str, tuple[tuple[int, ...], np.dtype]] = field(default_factory=dict)
    deferred_attrs: list[tuple[str, object]] = field(default_factory=list)
    deferred_ds_attrs: list[tuple] = field(default_factory=list)
    deferred_slab_writes: list = field(default_factory=list)
    phdf5_written_names: set[str] = field(default_factory=set)
    expected_bytes: int | None = None
    stripe_layout: tuple[int, int] | None = None

    def capture(self, backend) -> None:
        """Merge live backend state into this snapshot and clear backend deferred queues."""
        self.ds_geom.update(getattr(backend, "_ds_geom", {}))
        self.deferred_attrs.extend(getattr(backend, "_deferred_attrs", ()))
        self.deferred_ds_attrs.extend(getattr(backend, "_deferred_ds_attrs", ()))
        self.deferred_slab_writes.extend(getattr(backend, "_deferred_slab_writes", ()))
        self.phdf5_written_names.update(getattr(backend, "_phdf5_written_names", ()))
        exp_b = getattr(backend, "_expected_bytes", None)
        if exp_b is not None:
            self.expected_bytes = exp_b
        slay = getattr(backend, "_stripe_layout", None)
        if slay is not None:
            self.stripe_layout = slay
        backend._deferred_attrs = []
        backend._deferred_ds_attrs = []
        if hasattr(backend, "_deferred_slab_writes"):
            backend._deferred_slab_writes = []
            backend._deferred_slab_bytes = 0
        if hasattr(backend, "_deferred_slab_names"):
            backend._deferred_slab_names.clear()

    def restore(
        self,
        backend,
        *,
        extra_specs: Sequence[dict[str, tuple[tuple[int, ...], np.dtype]]] = (),
        extra_written_names: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        """Restore captured geometry, written-name guards, and deferred queues onto ``backend``."""
        if hasattr(backend, "_remember_geom"):
            for spec_map in (self.ds_geom, *extra_specs):
                for nm, (sh, dt) in spec_map.items():
                    backend._remember_geom(nm, sh, dt)
        if hasattr(backend, "_phdf5_written_names"):
            backend._phdf5_written_names.update(self.phdf5_written_names)
            backend._phdf5_written_names.update(extra_written_names)
        if self.expected_bytes is not None and hasattr(backend, "_expected_bytes"):
            backend._expected_bytes = self.expected_bytes
        if self.stripe_layout is not None and hasattr(backend, "_stripe_layout"):
            backend._stripe_layout = self.stripe_layout
        backend._deferred_attrs = list(self.deferred_attrs)
        backend._deferred_ds_attrs = list(self.deferred_ds_attrs)
        if hasattr(backend, "_deferred_slab_writes"):
            backend._deferred_slab_writes = list(self.deferred_slab_writes)
            backend._deferred_slab_names = {
                str(entry[0]) for entry in self.deferred_slab_writes
            }
            backend._deferred_slab_bytes = sum(
                int(getattr(entry[3], "nbytes", 0))
                for entry in self.deferred_slab_writes
            )
        self.deferred_attrs.clear()
        self.deferred_ds_attrs.clear()
        self.deferred_slab_writes.clear()

    def has_deferred_slab(self, names: set[str]) -> bool:
        return any(str(entry[0]) in names for entry in self.deferred_slab_writes)

    def take_deferred(self) -> tuple[list[tuple[str, object]], list[tuple], list]:
        """Pop and return ``(attrs, ds_attrs, slab_writes)`` for rank-0 publication at close."""
        attrs = list(self.deferred_attrs)
        ds_attrs = list(self.deferred_ds_attrs)
        slabs = list(self.deferred_slab_writes)
        self.deferred_attrs.clear()
        self.deferred_ds_attrs.clear()
        self.deferred_slab_writes.clear()
        return attrs, ds_attrs, slabs


def _norm_group(group: str | None) -> str:
    """Normalize an HDF5 group prefix (``""`` for root, no leading/trailing slashes)."""
    if not group:
        return ""
    return str(group).strip("/")


_CLOSE_WRITE_HOOKS: list = []


def register_close_write_hook(fn) -> None:
    """Register a callback ``fn(path: str)`` invoked when a writable ``SlabIO`` closes."""
    if fn not in _CLOSE_WRITE_HOOKS:
        _CLOSE_WRITE_HOOKS.append(fn)


def _qualify_h5_path(group: str, name: str) -> str:
    """Prefix ``name`` with ``group`` when non-empty; verbatim when ``group == ''``."""
    g = _norm_group(group)
    if not g:
        return str(name)
    clean = str(name).strip("/")
    return f"{g}/{clean}" if clean else g


class _OneShotPrefetch:
    """Single-shot prefetch token returned by :meth:`SlabIO.prefetch_slab`."""

    def __init__(self, pf: SlabPrefetcher, token: PrefetchToken) -> None:
        self._pf = pf
        self._token = token
        self._done = False

    def get(self):
        if self._done:
            raise RuntimeError("SlabIO.prefetch_slab token already consumed")
        self._done = True
        try:
            return self._pf.get(self._token)
        finally:
            self._pf.close(suppress_error=True)

    def close(self) -> None:
        self._done = True
        self._pf.close(suppress_error=True)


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
        group: str = "",
    ) -> None:
        self.path = str(path) if not isinstance(path, str) else path
        self.mode = mode
        self._group: str = _norm_group(group)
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
        self._backend_cls = backend_cls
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
        self._backend_open: bool = True
        self._closed: bool = False
        self._context_error: BaseException | None = None
        self._created_specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
        self._early_alloc_specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
        self._contig_writer: _ContigMultiDatasetWriter | None = None
        self._contig_prefetchers: set = set()
        self._contig_written_names: set[str] = set()
        self._backend_snapshot = _BackendStateSnapshot()
        self._has_phdf5_prefetch: bool = False
        _journal.record("open", self.path, stack=self._stack, mode=mode,
                        handle=self._handle())

    _group: str = ""

    @property
    def group(self) -> str:
        """Normalized HDF5 group prefix (``""`` for file root)."""
        return getattr(self, "_group", "")

    def _qual(self, name: str) -> str:
        """Qualify dataset/attr path ``name`` under :attr:`group`."""
        return _qualify_h5_path(getattr(self, "_group", ""), name)

    def scoped(self, group: str) -> "_ScopedSlabIO":
        """Return a thin proxy sharing this open handle with HDF5 group prefix ``group``."""
        return _ScopedSlabIO(self, group)

    def root_scoped(self, group: str = "") -> "_ScopedSlabIO":
        """Return a thin proxy anchored at file root ``/group`` regardless of ``self.group``."""
        return _ScopedSlabIO(self, group, _absolute=True)

    def _handle(self):
        """Return live native handle int, or ``None`` once closed / on serial or contig tier."""
        if not getattr(self, "_backend_open", False):
            return None
        return getattr(getattr(self, "_backend", None), "fh", None) or None

    def __enter__(self) -> "SlabIO":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._context_error = exc
        if self._backend_open:
            self._backend._context_error = exc
        self.close()

    # ------------------------------------------------------------------
    # Contiguous async POSIX mode transitions (same-file safety)
    # ------------------------------------------------------------------

    def _flush_deferred_slab_names(self, names: Sequence[str]) -> None:
        """Flush pending deferred slab writes for ``names`` before POSIX contig access."""
        want = {str(n) for n in names}
        if not want:
            return
        if self._backend_open:
            pending = getattr(self._backend, "_deferred_slab_names", ())
            flush_fn = getattr(self._backend, "_flush_deferred_for", None)
            if flush_fn is not None:
                for nm in sorted(want):
                    if nm in pending:
                        flush_fn(nm)
            return
        if self._backend_snapshot.has_deferred_slab(want):
            self._ensure_backend_open(op=f"flush_deferred({sorted(want)!r})")
            pending = getattr(self._backend, "_deferred_slab_names", ())
            flush_fn = getattr(self._backend, "_flush_deferred_for", None)
            if flush_fn is not None:
                for nm in sorted(want):
                    if nm in pending:
                        flush_fn(nm)

    def _suspend_backend_for_contig(
        self,
        *,
        flush_names: Sequence[str] | None = None,
    ) -> None:
        """Flush colliding deferred slabs & close the HDF5 handle cleanly, snapshotting metadata."""
        if flush_names:
            self._flush_deferred_slab_names(flush_names)
        if not self._backend_open:
            return
        self._backend_snapshot.capture(self._backend)
        self._backend.close(publish_metadata=False)
        self._backend_open = False

    def _ensure_backend_open(self, *, op: str = "phdf5") -> None:
        """Ensure the HDF5 backend is open, refusing closed handles or active contig prefetchers."""
        if getattr(self, "_closed", False):
            raise RuntimeError(
                f"SlabIO({self.path}): cannot reopen closed SlabIO handle for {op}"
            )
        if getattr(self, "_backend_open", True):
            return
        active_pfs = getattr(self, "_contig_prefetchers", None)
        if active_pfs:
            raise RuntimeError(
                f"GATE slab_io_active_contig_prefetcher: cannot reopen PHDF5 backend on "
                f"{self.path!r} for {op} while {len(active_pfs)} contiguous POSIX "
                f"prefetcher(s) remain open; close active SlabPrefetcher(s) first to prevent "
                f"concurrent POSIX pread + PHDF5 H5Dwrite races."
            )
        self._resume_backend_from_contig()

    def _resume_backend_from_contig(self) -> None:
        """Drain/close any active POSIX contig writer and reopen the HDF5 backend."""
        if getattr(self, "_closed", False):
            raise RuntimeError(
                f"SlabIO({self.path}): cannot reopen closed SlabIO handle"
            )
        if self._backend_open:
            return
        if self._contig_writer is not None:
            w = self._contig_writer
            self._contig_writer = None
            w.close(fsync=True, agree_errors=True)
            _barrier("slab_io.contig_resume_backend")
        reopen_mode = "r" if self.mode == "r" else "a"
        self._backend = self._backend_cls(
            self.path, mesh=self.mesh, mode=reopen_mode,
            skip_commit_check=True,
        )
        self._backend_snapshot.restore(
            self._backend,
            extra_specs=(self._created_specs, self._early_alloc_specs),
            extra_written_names=self._contig_written_names,
        )
        self._backend_open = True

    def prepare_contig_write(
        self,
        names: Sequence[str] | None = None,
        *,
        host_avail_bytes: float | None = None,
        strip_bytes: int = _DEFAULT_STRIP_BYTES,
        io_threads: int = 4,
        stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
    ) -> bool:
        """Transition this writable ``SlabIO`` into pure-POSIX async contiguous write mode.

        Returns ``True`` when pure-POSIX async contiguous writes are active (so
        :attr:`d2h_done_on_submit` is ``True``), or ``False`` when PHDF5 fallback
        remains active (non-native dtype, read-only mode, active PHDF5 prefetch,
        or tight host RAM).
        """
        if names is None:
            pool = self._early_alloc_specs.keys() or self._created_specs.keys()
            if self._group:
                pfx = f"{self._group}/"
                target_names = tuple(nm for nm in pool if nm.startswith(pfx))
            else:
                target_names = tuple(pool)
        else:
            target_names = tuple(self._qual(str(n)) for n in names)
        return self._prepare_contig_write_qualified(
            target_names,
            host_avail_bytes=host_avail_bytes,
            strip_bytes=strip_bytes,
            io_threads=io_threads,
            stripe_bytes=stripe_bytes,
        )

    def _prepare_contig_write_qualified(
        self,
        target_names: Sequence[str],
        *,
        host_avail_bytes: float | None = None,
        strip_bytes: int = _DEFAULT_STRIP_BYTES,
        io_threads: int = 4,
        stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
    ) -> bool:
        if getattr(self, "_closed", False):
            raise RuntimeError(
                f"SlabIO({self.path}): cannot prepare_contig_write on closed SlabIO handle"
            )
        if self.mode == "r" or self._has_phdf5_prefetch:
            return False
        target_names = tuple(str(n) for n in target_names)
        if not target_names:
            return False
        target_specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
        for nm in target_names:
            spec = self._early_alloc_specs.get(nm) or self._created_specs.get(nm)
            if spec is None:
                return False
            sh, dt = spec
            if not _is_native_byteorder(dt):
                return False
            target_specs[nm] = (sh, dt)

        active_pfs = getattr(self, "_contig_prefetchers", None)
        if active_pfs:
            pf_names = {str(getattr(pf, "_name", "")) for pf in active_pfs}
            colliding = [nm for nm in target_specs if nm in pf_names]
            if colliding:
                raise RuntimeError(
                    f"GATE slab_io_active_contig_prefetcher: cannot prepare_contig_write for "
                    f"{colliding!r} on {self.path!r} while an active contiguous prefetcher is "
                    f"reading the same dataset; close active SlabPrefetcher(s) first."
                )

        if self._contig_writer is not None and all(
            self._contig_writer.has_dataset(nm) for nm in target_specs
        ):
            return True

        # Collective host-RAM check (min across processes so ranks never split POSIX vs PHDF5).
        agreed_avail = _agree_host_avail_bytes(host_avail_bytes, self.mesh)
        if agreed_avail is not None:
            world = max(1, int(self.mesh.size))
            n_loc = max(1, len(self.mesh.local_devices))
            stage_need = 0.0
            for sh, dt in target_specs.values():
                if len(sh) == 3 and sh[1] == sh[2]:
                    stage_need = max(
                        stage_need,
                        float(sh[1] * sh[2] * int(dt.itemsize)) / float(world) * float(n_loc),
                    )
                elif len(sh) == 4:
                    stage_need = max(
                        stage_need,
                        float(sh[1] * sh[2] * sh[3] * int(dt.itemsize)) / float(world) * float(n_loc),
                    )
            if stage_need > 0.0 and agreed_avail < 1.25 * stage_need:
                return False

        if self._contig_writer is not None:
            prev = self._contig_writer
            self._contig_writer = None
            prev.close(fsync=True, agree_errors=True)
            _barrier("slab_io.contig_reprepare")
            for nm, (off, sh, dt, _) in prev._infos.items():
                if nm not in target_specs:
                    target_specs[nm] = (sh, dt)

        was_open = self._backend_open
        self._suspend_backend_for_contig(flush_names=tuple(target_specs.keys()))
        suspended_here = was_open and not self._backend_open
        offsets = _create_contig_early_alloc(
            self.path,
            target_specs,
            mesh=self.mesh,
            mode="a",
            reuse_matching=True,
            require_committed=False,
            allow_non_contig=True,
        )
        if any(int(off) < 0 for off in offsets.values()):
            if suspended_here and not getattr(self, "_contig_prefetchers", None):
                self._resume_backend_from_contig()
            return False
        ds_infos = {
            nm: (int(offsets[nm]), sh, dt)
            for nm, (sh, dt) in target_specs.items()
        }
        self._contig_writer = _ContigMultiDatasetWriter(
            self.path,
            mesh=self.mesh,
            dataset_infos=ds_infos,
            strip_bytes=strip_bytes,
            io_threads=io_threads,
            stripe_bytes=stripe_bytes,
        )
        return True

    @property
    def d2h_done_on_submit(self) -> bool:
        """True when ``write_slab`` / ``write_contig_batch`` completes D2H before returning."""
        return self._contig_writer is not None

    @property
    def contig_offsets(self) -> dict[str, int] | None:
        """Byte offsets of active contiguous write datasets, or ``None`` if on PHDF5."""
        return None if self._contig_writer is None else self._contig_writer.offsets

    def close(self) -> None:
        """Collectively drain async writes, close HDF5/POSIX handles, and publish deferred metadata."""
        if self._closed:
            return
        self._closed = True
        native = None
        exc = (
            self._context_error
            if self._context_error is not None
            else getattr(getattr(self, "_backend", None), "_context_error", None)
        )
        try:
            with self._timing.measure("close"):
                for pf in list(self._contig_prefetchers):
                    try:
                        pf.close(suppress_error=True)
                    except (OSError, RuntimeError):
                        pass
                self._contig_prefetchers.clear()

                if self._contig_writer is not None:
                    w = self._contig_writer
                    self._contig_writer = None
                    has_err = exc is not None
                    try:
                        agreed_err = w.close(
                            fsync=(not has_err),
                            agree_errors=True,
                            commit=False,
                            context_error=exc,
                        )
                    finally:
                        attrs, ds_attrs, slabs = self._backend_snapshot.take_deferred()
                    if not has_err and agreed_err is None and self.mode != "r":
                        _barrier("slab_io.contig_commit")
                        _publish_metadata(self.path, attrs, ds_attrs, slabs)
                elif self._backend_open:
                    self._backend_open = False
                    self._backend._context_error = exc
                    with _journal.op_scope("close", self.path, stack=self._stack,
                                           mode=self.mode, handle=self._handle()):
                        native = self._backend.close()
                elif self.mode != "r":
                    attrs, ds_attrs, slabs = self._backend_snapshot.take_deferred()
                    # Always agree on 1-rank errors across ranks before barrier/metadata publish.
                    try:
                        _agree_io_error(exc, path=self.path, stage="slab_io.contig_close")
                    except BaseException:
                        if exc is not None:
                            return
                        raise
                    if exc is None:
                        _barrier("slab_io.contig_commit")
                        _publish_metadata(self.path, attrs, ds_attrs, slabs)
        finally:
            if self.mode != "r":
                for _hook in tuple(_CLOSE_WRITE_HOOKS):
                    try:
                        _hook(self.path)
                    except (OSError, RuntimeError, ValueError):
                        pass
            self._timing.finish(native)

    @timed("create_including_prior_write_wait")
    def create_dataset(
        self,
        name: str,
        *,
        shape: Sequence[int],
        dtype,
        attrs: dict | None = None,
        early_alloc: bool = False,
    ) -> None:
        """Collectively pre-create a contiguous dataset at logical ``shape`` and ``dtype``.

        Idempotent on matching existing shape/dtype; refuses on mismatch.
        ``early_alloc=True`` ensures ``H5D_ALLOC_TIME_EARLY`` storage (reusing
        matching contiguous datasets in place) so ``write_slab(..., async_contig=True)``
        can write disjoint byte ranges directly.
        ``attrs`` are stamped on the dataset during rank-0 metadata commit at ``close()``.
        """
        qname = self._qual(name)
        dvs = getattr(self, "_dvs", None)
        if dvs is not None:
            from .paths import DVS_COLLECTIVE_LIMIT
            nbytes = int(np.prod([int(s) for s in shape])) * np.dtype(dtype).itemsize
            if nbytes > DVS_COLLECTIVE_LIMIT:
                raise RuntimeError(
                    f"GATE collective_write_on_dvs: {qname!r} in {self.path} is "
                    f"{nbytes / 1e9:.1f} GB, a collective MPI-IO write, and {dvs}; DVS "
                    f"serves it at stripe width 1 (job 61163888: 440 GB at about 70 MB/s); "
                    f"want at most {DVS_COLLECTIVE_LIMIT / 1e9:.1f} GB there; fix: put the "
                    f"file on striped scratch (Perlmutter: $PSCRATCH), e.g. the run "
                    f"directory or a tmp/ symlink there")
        want_shape = tuple(int(s) for s in shape)
        want_dtype = np.dtype(dtype)
        if not getattr(self, "_backend_open", True):
            active_pfs = getattr(self, "_contig_prefetchers", None)
            if active_pfs and early_alloc and _is_native_byteorder(want_dtype):
                pf_names = {getattr(pf, "_name", None) for pf in active_pfs}
                if qname in pf_names:
                    raise RuntimeError(
                        f"GATE slab_io_active_contig_prefetcher: cannot create dataset {qname!r} "
                        f"on {self.path!r} while an active contiguous prefetcher is reading it."
                    )
                offs = _create_contig_early_alloc(
                    self.path,
                    {qname: (want_shape, want_dtype)},
                    attrs_by_name={qname: dict(attrs)} if attrs else None,
                    mesh=self.mesh,
                    mode="a",
                    reuse_matching=True,
                    require_committed=False,
                    allow_non_contig=True,
                )
                if hasattr(self, "_created_specs"):
                    self._created_specs[qname] = (want_shape, want_dtype)
                if hasattr(self, "_early_alloc_specs") and int(offs.get(qname, -1)) >= 0:
                    self._early_alloc_specs[qname] = (want_shape, want_dtype)
                return
            self._ensure_backend_open(op=f"create_dataset({qname!r})")
        with _journal.op_scope("create", self.path, stack=self._stack, ds=qname,
                               cnt=want_shape, mode=self.mode, handle=self._handle()):
            if getattr(self, "_backend_cls", _FfiBackend) is _FfiBackend:
                self._backend.create_dataset(
                    qname, shape=want_shape, dtype=want_dtype, attrs=attrs)
            else:
                self._backend.create_dataset(
                    qname, shape=want_shape, dtype=want_dtype, attrs=attrs,
                    early_alloc=bool(early_alloc))
        if hasattr(self, "_created_specs"):
            self._created_specs[qname] = (want_shape, want_dtype)
        if early_alloc and hasattr(self, "_early_alloc_specs"):
            self._early_alloc_specs[qname] = (want_shape, want_dtype)

    @timed("attr_enqueue")
    def write_attr(self, name: str, value) -> None:
        """Queue a small replicated dataset for rank-0 publication at ``close()``."""
        qname = self._qual(name)
        with _journal.op_scope("attr_w", self.path, stack=self._stack, ds=qname,
                               mode=self.mode, handle=self._handle()):
            if self._backend_open:
                self._backend.write_attr(qname, value)
            else:
                self._backend_snapshot.deferred_attrs.append((qname, value))

    @timed("attr_stamp_enqueue")
    def stamp_dataset_attrs(
        self,
        name: str,
        attrs: dict,
        *,
        create_group: bool = False,
    ) -> None:
        """Queue HDF5 attributes on ``name`` for the rank-0 metadata commit at ``close()``."""
        qname = self._qual(name)
        auto_group = bool(create_group) or (bool(self._group) and str(name).strip("/") == "")
        entry = (qname, dict(attrs), True) if auto_group else (qname, dict(attrs))
        _journal.record("attr_w", self.path, stack=self._stack, ds=qname,
                        cnt=len(attrs), mode=self.mode,
                        handle=self._handle())
        if self._backend_open:
            self._backend._deferred_ds_attrs.append(entry)
        else:
            self._backend_snapshot.deferred_ds_attrs.append(entry)

    def flush_contig(self) -> None:
        """Wait for the single in-flight contig write without raising mid-loop."""
        if self._contig_writer is not None:
            self._contig_writer.flush()

    @timed("write_wait")
    def sync_writes(self) -> None:
        """Collectively wait for queued async writes (both PHDF5 and contig) without closing."""
        if self._contig_writer is not None:
            self._contig_writer.sync_writes()
        if self._backend_open:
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
        async_contig: bool = False,
        overlap: bool = True,
        delete: bool = False,
    ) -> None:
        """Collectively enqueue a hyperslab write of sharded ``A`` (clips to dataset extent).

        When ``async_contig=True`` and ``name`` is a pre-allocated contiguous native-endian
        dataset with rank-disjoint shard layout, stages ``A`` to host in ``<= 256 MiB``
        strips (using ``_parallel_copy_2d``, freeing GPU immediately if ``delete=True``)
        and dispatches pure-POSIX ``os.pwrite`` on a background thread; transparently
        falls back to collective PHDF5 / serial ``write_slab`` otherwise.
        """
        qname = self._qual(name)
        if async_contig and not self._has_phdf5_prefetch:
            nm = qname
            if self._contig_writer is None or not self._contig_writer.has_dataset(nm):
                if nm not in self._created_specs and global_shape is not None:
                    dt_eff = np.dtype(dtype) if dtype is not None else np.dtype(A.dtype)
                    self._created_specs[nm] = (tuple(int(s) for s in global_shape), dt_eff)
                spec = self._early_alloc_specs.get(nm) or self._created_specs.get(nm)
                if spec is not None and _is_native_byteorder(spec[1]) and isinstance(A, jax.Array):
                    self._prepare_contig_write_qualified((nm,))
            if self._contig_writer is not None and self._contig_writer.has_dataset(nm):
                if require_finite and isinstance(A, jax.Array) and np.issubdtype(np.dtype(A.dtype), np.inexact):
                    import jax.numpy as jnp
                    if not bool(jax.device_get(jnp.all(jnp.isfinite(A)))):
                        if delete and not A.is_deleted():
                            A.delete()
                        raise ValueError(
                            f"GATE slab_io_write_finite: got: a non-finite value in {qname!r}; "
                            "want: every value finite (write_slab require_finite=True); "
                            "nothing written"
                        )
                if self._contig_writer.can_write_3d_face(
                    nm, A, offset=offset, valid_shape=valid_shape,
                ):
                    q_row = 0 if offset is None else int(offset[0])
                    self._contig_writer.write_3d_face_1q(
                        nm, A, q_row=q_row, delete=bool(delete), overlap=bool(overlap),
                    )
                    self._contig_written_names.add(nm)
                    return
                if self._contig_writer.can_write_4d_face(
                    nm, A, offset=offset, valid_shape=valid_shape,
                ):
                    self._contig_writer.write_4d_face(
                        nm,
                        A,
                        offset=offset,
                        valid_shape=valid_shape,
                        delete=bool(delete),
                        overlap=bool(overlap),
                    )
                    self._contig_written_names.add(nm)
                    return
                if self._contig_writer.write_nd_sharded(
                    nm, A, offset=offset, valid_shape=valid_shape,
                    delete=bool(delete), overlap=bool(overlap),
                ):
                    self._contig_written_names.add(nm)
                    return

        self._ensure_backend_open(op=f"write_slab({qname!r})")
        eff_global_shape = global_shape
        if eff_global_shape is None:
            spec = self._created_specs.get(qname) or self._early_alloc_specs.get(qname)
            if spec is not None:
                eff_global_shape = spec[0]
        with _journal.op_scope("write", self.path, stack=self._stack, ds=qname,
                               off=offset, cnt=tuple(A.shape) if hasattr(
                                   A, "shape") else None,
                               mode=self.mode, handle=self._handle()):
            self._backend.write_slab(
                qname, A,
                offset=offset, global_shape=eff_global_shape,
                valid_shape=valid_shape,
                dtype=dtype,
                require_finite=require_finite,
            )
        if delete and isinstance(A, jax.Array) and not A.is_deleted():
            if not overlap or self.retained_previous_write_inputs > 0:
                self._backend._drain_pending()
            A.delete()

    def write_contig_batch(
        self,
        blocks: Sequence[tuple[str, Sequence[int], np.ndarray]],
        *,
        overlap: bool = True,
    ) -> None:
        """Submit pre-staged host ``(dataset_name, offset, ndarray)`` blocks as ONE async POSIX write."""
        if self._contig_writer is None:
            raise RuntimeError("SlabIO.write_contig_batch requires active prepare_contig_write()")
        qblocks = (
            [(self._qual(nm), off, arr) for nm, off, arr in blocks]
            if self._group else blocks
        )
        self._contig_writer.submit_host_blocks(qblocks, overlap=bool(overlap))
        for blk in qblocks:
            self._contig_written_names.add(str(blk[0]))

    @property
    def retained_previous_write_inputs(self) -> int:
        """Maximum queued/processing device operands; the producer is separate."""
        if self._contig_writer is not None:
            return 0
        if not self._backend_open:
            return 0
        return self._backend.retained_previous_write_inputs

    def write_device_scratch(self, name, value) -> int:
        """Quote per-rank device scratch bytes for ``write_slab(name, value)`` without dispatch."""
        if not self._backend_open:
            return 0
        return self._backend.write_device_scratch(self._qual(name), value)

    def _open_prefetch_qualified(
        self,
        qname: str,
        *,
        read_name: str,
        partition_spec=None,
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
    ) -> SlabPrefetcher:
        if getattr(self, "_closed", False):
            raise RuntimeError(
                f"SlabIO({self.path}): cannot open_prefetch on closed SlabIO handle"
            )
        require_committed = self.mode == "r"
        suspended_here = False
        if self.mode != "r":
            if self._contig_writer is not None and self._contig_writer.has_dataset(qname):
                self._contig_writer.sync_writes()
            if allow_contig:
                was_open = self._backend_open
                self._suspend_backend_for_contig(flush_names=(qname,))
                suspended_here = was_open and not self._backend_open
        pf = SlabPrefetcher(
            self,
            qname,
            partition_spec=partition_spec,
            shard_shape=shard_shape,
            dtype=dtype,
            max_inflight=max_inflight,
            io_threads=io_threads,
            strip_bytes=strip_bytes,
            stripe_bytes=stripe_bytes,
            as_numpy=as_numpy,
            host_avail_bytes=host_avail_bytes,
            min_face_bytes=min_face_bytes,
            allow_contig=allow_contig,
            require_committed=require_committed,
            read_name=str(read_name),
        )
        if pf.is_contig:
            self._contig_prefetchers.add(pf)
        elif self.mode != "r":
            if suspended_here or not self._backend_open:
                try:
                    self._ensure_backend_open(op=f"open_prefetch({qname!r})")
                except BaseException:
                    pf.close(suppress_error=True)
                    raise
            self._has_phdf5_prefetch = True
        return pf

    def open_prefetch(
        self,
        name: str,
        *,
        partition_spec=None,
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
    ) -> SlabPrefetcher:
        """Open a double-buffered async contiguous prefetcher with transparent ``read_slab`` fallback.

        Safe on both read-only (``mode='r'``) and writable (``mode='a'``) handles:
        on a writable handle, cleanly suspends the HDF5 handle before probing so
        disjoint datasets (e.g. ``V_qmunu`` read + ``W0_qmunu`` async write on the
        same restart file) never collide in :mod:`file_io.hdf5_owner`.
        """
        return self._open_prefetch_qualified(
            self._qual(name),
            read_name=str(name),
            partition_spec=partition_spec,
            shard_shape=shard_shape,
            dtype=dtype,
            max_inflight=max_inflight,
            io_threads=io_threads,
            strip_bytes=strip_bytes,
            stripe_bytes=stripe_bytes,
            as_numpy=as_numpy,
            host_avail_bytes=host_avail_bytes,
            min_face_bytes=min_face_bytes,
            allow_contig=allow_contig,
        )

    def prefetch_slab(
        self,
        name: str,
        *,
        offset: Sequence[int],
        shape: Sequence[int],
        valid_shape: Sequence[int] | None = None,
        partition_spec=None,
        dtype=None,
        as_numpy: bool = False,
        io_threads: int = 4,
    ) -> _OneShotPrefetch:
        """Single-shot convenience prefetch returning a token with ``.get()``."""
        pf = self.open_prefetch(
            name,
            partition_spec=partition_spec,
            shard_shape=shape,
            dtype=dtype,
            max_inflight=1,
            io_threads=io_threads,
            as_numpy=as_numpy,
        )
        pf.__enter__()
        try:
            tok = pf.submit(offset, shape, valid_shape=valid_shape)
        except BaseException:
            pf.close(suppress_error=True)
            raise
        return _OneShotPrefetch(pf, tok)

    @classmethod
    def probe_contiguous(
        cls,
        path,
        names,
        *,
        expected_shape: Sequence[int] | None = None,
        expected_dtype=None,
        specs: dict[str, tuple[tuple[int, ...] | None, object | None]] | None = None,
        mesh=None,
        require_committed: bool = True,
        group: str = "",
    ) -> dict | None:
        """Collectively probe whether contiguous native-endian HDF5 dataset(s) exist in ``path``."""
        g = _norm_group(group)
        if isinstance(names, str) and specs is None:
            return _probe_contig_one(
                os.fspath(path),
                _qualify_h5_path(g, names),
                expected_shape=expected_shape,
                expected_dtype=expected_dtype,
                mesh=mesh,
                require_committed=require_committed,
            )
        if specs is None:
            qspecs = {_qualify_h5_path(g, str(nm)): (None, None) for nm in names}
        else:
            qspecs = {_qualify_h5_path(g, str(nm)): sp for nm, sp in specs.items()}
        return _probe_contig_nd(
            os.fspath(path),
            qspecs,
            mesh=mesh,
            require_committed=require_committed,
        )

    @classmethod
    def open_contig_local(
        cls,
        path,
        specs: dict[str, tuple[tuple[int, ...] | None, object | None]],
        *,
        mode: str = "r",
        mesh,
        require_committed: bool = False,
        cached_infos: dict[str, dict] | None = None,
        group: str = "",
    ) -> SlabContigHandle | None:
        """Open a rank-local pure-POSIX :class:`SlabContigHandle` for zero-bounce NumPy I/O.

        Returns ``None`` when any dataset in ``specs`` is chunked, compressed,
        filtered, non-native endian, or short so callers fall back to ``SlabIO``.
        """
        g = _norm_group(group)
        qspecs = (
            {_qualify_h5_path(g, str(nm)): sp for nm, sp in specs.items()}
            if g else specs
        )
        infos = (
            cached_infos
            if cached_infos is not None
            else _probe_contig_nd(
                os.fspath(path),
                qspecs,
                mesh=mesh,
                require_committed=require_committed,
            )
        )
        if infos is None:
            return None
        return SlabContigHandle(
            os.fspath(path),
            mode=mode,
            dataset_infos=infos,
            mesh=mesh,
            group=g,
        )

    @classmethod
    def open_contig_writer(
        cls,
        path,
        specs: dict[str, tuple[tuple[int, ...], object]],
        *,
        mesh,
        mode: str = "a",
        expected_bytes: int | None = None,
        attrs_by_name: dict[str, dict] | None = None,
        strip_bytes: int = _DEFAULT_STRIP_BYTES,
        io_threads: int = 4,
        stripe_bytes: int = _DEFAULT_STRIPE_BYTES,
        reuse_matching: bool = True,
        commit_on_close: bool = True,
        require_committed: bool = True,
        group: str = "",
    ) -> _ContigMultiDatasetWriter:
        """Create/reuse early-alloc contiguous dataset(s) and return a standalone async POSIX writer.

        Avoids an unnecessary PHDF5 open/suspend cycle when the entire session
        writes exclusively to pre-allocated contiguous datasets (e.g.
        ``DirectW0SlabWriter(slab_io=None)`` or ``DiskPoleStore.open_write()``).
        """
        path_s = os.fspath(path)
        g = _norm_group(group)
        norm_specs = {
            _qualify_h5_path(g, str(nm)): (tuple(int(s) for s in sh), np.dtype(dt))
            for nm, (sh, dt) in specs.items()
        }
        if mode != "r":
            from .paths import DVS_COLLECTIVE_LIMIT, dvs_reason

            dvs = dvs_reason(path_s)
            if dvs is not None:
                total_spec_bytes = sum(
                    math.prod(int(s) for s in sh) * int(dt.itemsize)
                    for sh, dt in norm_specs.values()
                )
                eff_bytes = max(
                    total_spec_bytes,
                    0 if expected_bytes is None else max(0, int(expected_bytes)),
                )
                if eff_bytes > DVS_COLLECTIVE_LIMIT:
                    raise RuntimeError(
                        f"GATE collective_write_on_dvs: {path_s!r} is "
                        f"{eff_bytes / 1e9:.1f} GB, a collective contiguous write, and {dvs}; "
                        f"DVS serves it at stripe width 1; want at most "
                        f"{DVS_COLLECTIVE_LIMIT / 1e9:.1f} GB there; fix: put the file on "
                        f"striped scratch (Perlmutter: $PSCRATCH), e.g. the run directory "
                        f"or a tmp/ symlink there"
                    )
            if not mesh_is_emulated(mesh):
                parent_dir = os.path.dirname(path_s) or "."
                from common.collectives import rank0_transaction

                rank0_transaction(
                    parent_dir,
                    stage="SlabIO.open_contig_writer/mkdir",
                    write=lambda: os.makedirs(parent_dir, exist_ok=True),
                )
                _assert_shared_directory(path_s)
        q_attrs = (
            {_qualify_h5_path(g, str(nm)): dict(v) for nm, v in attrs_by_name.items()}
            if attrs_by_name is not None else None
        )
        offsets = _create_contig_early_alloc(
            path_s,
            norm_specs,
            attrs_by_name=q_attrs,
            mesh=mesh,
            expected_bytes=0 if expected_bytes is None else max(0, int(expected_bytes)),
            mode=mode,
            reuse_matching=reuse_matching,
            require_committed=require_committed,
        )
        ds_infos = {
            nm: (int(offsets[nm]), sh, dt)
            for nm, (sh, dt) in norm_specs.items()
        }
        writer = _ContigMultiDatasetWriter(
            path_s,
            mesh=mesh,
            dataset_infos=ds_infos,
            strip_bytes=strip_bytes,
            io_threads=io_threads,
            stripe_bytes=stripe_bytes,
            group=g,
        )
        writer._commit_on_close = bool(commit_on_close)
        writer._context_error = None
        return writer

    def _read_slab_qualified(
        self,
        qname: str,
        *,
        shape: Sequence[int] | None = None,
        dtype=None,
        offset: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        mesh=None,
        partition_spec=None,
        as_numpy: bool = False,
    ) -> jax.Array:
        self._ensure_backend_open(op=f"read_slab({qname!r})")
        mesh = mesh or self.mesh
        if shape is None and partition_spec is not None:
            shape = self._backend.padded_shape_for(
                qname, mesh=mesh, partition_spec=partition_spec)
        with _journal.op_scope("read", self.path, stack=self._stack, ds=qname,
                               off=offset,
                               cnt=None if shape is None else tuple(
                                   int(s) for s in shape),
                               mode=self.mode, handle=self._handle()):
            arr = self._backend.read_slab(
                qname, shape=shape, dtype=dtype, offset=offset,
                valid_shape=valid_shape,
                mesh=mesh, partition_spec=partition_spec, as_numpy=as_numpy)
        if as_numpy and not isinstance(arr, np.ndarray):
            arr = np.asarray(jax.device_get(arr))
        return arr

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
        return self._read_slab_qualified(
            self._qual(name),
            shape=shape,
            dtype=dtype,
            offset=offset,
            valid_shape=valid_shape,
            mesh=mesh,
            partition_spec=partition_spec,
            as_numpy=as_numpy,
        )

    def _read_small_qualified(self, qname: str, *, dtype=None) -> np.ndarray:
        self._ensure_backend_open(op=f"read_small({qname!r})")
        with _journal.op_scope("read", self.path, stack=self._stack, ds=qname,
                               mode=self.mode, handle=self._handle()):
            return self._backend.read_whole(qname, dtype=dtype)

    @timed("read_small_sync")
    def read_small(self, name: str, *, dtype=None) -> np.ndarray:
        """Collectively read a small replicated dataset (including rank-0 scalars) as host ndarray."""
        return self._read_small_qualified(self._qual(name), dtype=dtype)

    def _read_multi_qualified(self, requests, *, partition_spec, mesh=None) -> list:
        self._ensure_backend_open(op="read_multi")
        reqs = [dict(r) for r in requests]
        first = reqs[0]["name"] if reqs else "-"
        with _journal.op_scope("read", self.path, stack=self._stack,
                               ds=f"{first}+{max(len(reqs) - 1, 0)}",
                               off=f"multi{len(reqs)}", mode=self.mode,
                               handle=self._handle()):
            return self._backend.read_multi(
                reqs, partition_spec=partition_spec, mesh=mesh or self.mesh)

    @timed("read_multi_dispatch")
    def read_multi(self, requests, *, partition_spec, mesh=None) -> list:
        """Collectively read N hyperslabs across datasets in one ``H5Dread_multi`` batch."""
        qreqs = [
            {**r, "name": self._qual(r["name"])} if self._group else dict(r)
            for r in requests
        ]
        return self._read_multi_qualified(qreqs, partition_spec=partition_spec, mesh=mesh)

    def _read_slabs_qualified(
        self,
        qname: str,
        *,
        shape: Sequence[int],
        offsets,
        valid_shapes,
        partition_spec,
        window_axis: int,
        dtype=None,
        mesh=None,
    ) -> jax.Array:
        self._ensure_backend_open(op=f"read_slabs({qname!r})")
        off_t, val_t = _normalize_window_tables(
            name=qname, offsets=offsets, valid_shapes=valid_shapes,
            ndim=len(tuple(shape)))
        _validate_disjoint_ascending_windows(
            name=qname, offsets=off_t, valid_shapes=val_t,
            window_axis=int(window_axis))
        with _journal.op_scope("read", self.path, stack=self._stack, ds=qname,
                               off=f"nwin{len(offsets)}",
                               cnt=tuple(int(s) for s in shape),
                               mode=self.mode, handle=self._handle()):
            return self._backend.read_slabs(
                qname, shape=shape, offsets=offsets, valid_shapes=valid_shapes,
                partition_spec=partition_spec, window_axis=window_axis,
                dtype=dtype, mesh=mesh or self.mesh)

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
        return self._read_slabs_qualified(
            self._qual(name),
            shape=shape,
            offsets=offsets,
            valid_shapes=valid_shapes,
            partition_spec=partition_spec,
            window_axis=window_axis,
            dtype=dtype,
            mesh=mesh,
        )


class _ScopedSlabIO:
    """Thin group-scoped proxy over an open :class:`SlabIO` handle.

    Shares the parent's open handle, timing, contiguous writer, and commit state
    while prefixing dataset and attribute paths under ``group``. Exiting or
    closing a scoped proxy is a no-op; the owning :class:`SlabIO` controls file
    close and commit.
    """

    def __init__(self, parent: "SlabIO | _ScopedSlabIO", group: str, *, _absolute: bool = False) -> None:
        sub = _norm_group(group)
        if _absolute:
            root = parent._parent if isinstance(parent, _ScopedSlabIO) else parent
            self._parent: SlabIO = root
            self._rel: str = sub
            self._group: str = sub
            self._absolute: bool = True
        elif isinstance(parent, _ScopedSlabIO):
            self._parent = parent._parent
            self._rel = _qualify_h5_path(parent._rel, sub) if sub else parent._rel
            self._group = _qualify_h5_path(parent._group, sub) if sub else parent._group
            self._absolute = bool(parent._absolute)
        else:
            self._parent = parent
            self._rel = sub
            self._group = _qualify_h5_path(self._parent.group, self._rel) if self._rel else self._parent.group
            self._absolute = False

    @property
    def path(self) -> str:
        return self._parent.path

    @property
    def mode(self) -> str:
        return self._parent.mode

    @property
    def mesh(self):
        return self._parent.mesh

    @property
    def group(self) -> str:
        return self._group

    @property
    def d2h_done_on_submit(self) -> bool:
        return self._parent.d2h_done_on_submit

    @property
    def contig_offsets(self) -> dict[str, int] | None:
        return self._parent.contig_offsets

    @property
    def retained_previous_write_inputs(self) -> int:
        return self._parent.retained_previous_write_inputs

    @property
    def _backend(self):
        return self._parent._backend

    @property
    def _backend_open(self) -> bool:
        return self._parent._backend_open

    @property
    def _closed(self) -> bool:
        return self._parent._closed

    @property
    def _context_error(self):
        return self._parent._context_error

    @_context_error.setter
    def _context_error(self, value) -> None:
        self._parent._context_error = value

    def _to_parent(self, name: str) -> str:
        return _qualify_h5_path(self._rel, name)

    def _qual(self, name: str) -> str:
        return _qualify_h5_path(self._group, name)

    def scoped(self, group: str) -> "_ScopedSlabIO":
        return _ScopedSlabIO(self, group)

    def root_scoped(self, group: str = "") -> "_ScopedSlabIO":
        return _ScopedSlabIO(self, group, _absolute=True)

    def __enter__(self) -> "_ScopedSlabIO":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def close(self) -> None:
        """No-op: the parent :class:`SlabIO` owns file close and commit."""
        return None

    def _require_writable_scope(self, op: str) -> None:
        if self._absolute and self._parent.group:
            raise NotImplementedError(
                f"SlabIO.root_scoped({self._group!r}).{op} is read-only when parent "
                f"SlabIO is scoped to {self._parent.group!r}; open SlabIO(group='') to write across sibling groups"
            )

    def create_dataset(self, name: str, *, shape: Sequence[int], dtype,
                       attrs: dict | None = None, early_alloc: bool = False) -> None:
        self._require_writable_scope("create_dataset")
        self._parent.create_dataset(
            self._to_parent(name), shape=shape, dtype=dtype,
            attrs=attrs, early_alloc=early_alloc,
        )

    def write_slab(self, name: str, A, **kwargs) -> None:
        self._require_writable_scope("write_slab")
        self._parent.write_slab(self._to_parent(name), A, **kwargs)

    def write_attr(self, name: str, value) -> None:
        self._require_writable_scope("write_attr")
        self._parent.write_attr(self._to_parent(name), value)

    def stamp_dataset_attrs(
        self,
        name: str,
        attrs: dict,
        *,
        create_group: bool = False,
    ) -> None:
        self._require_writable_scope("stamp_dataset_attrs")
        auto_group = bool(create_group) or (bool(self._group) and str(name).strip("/") == "")
        self._parent.stamp_dataset_attrs(
            self._to_parent(name), attrs, create_group=auto_group,
        )

    def read_slab(self, name: str, **kwargs):
        if self._absolute:
            with self._parent._timing.measure("read_slab_sync"):
                return self._parent._read_slab_qualified(self._qual(name), **kwargs)
        return self._parent.read_slab(self._to_parent(name), **kwargs)

    def read_slabs(self, name: str, **kwargs):
        if self._absolute:
            with self._parent._timing.measure("read_union_dispatch"):
                return self._parent._read_slabs_qualified(self._qual(name), **kwargs)
        return self._parent.read_slabs(self._to_parent(name), **kwargs)

    def read_small(self, name: str, *, dtype=None) -> np.ndarray:
        if self._absolute:
            with self._parent._timing.measure("read_small_sync"):
                return self._parent._read_small_qualified(self._qual(name), dtype=dtype)
        return self._parent.read_small(self._to_parent(name), dtype=dtype)

    def read_multi(self, requests, *, partition_spec, mesh=None) -> list:
        if self._absolute:
            qreqs = [{**r, "name": self._qual(r["name"])} for r in requests]
            with self._parent._timing.measure("read_multi_dispatch"):
                return self._parent._read_multi_qualified(
                    qreqs, partition_spec=partition_spec, mesh=mesh,
                )
        qreqs = [{**r, "name": self._to_parent(r["name"])} for r in requests]
        return self._parent.read_multi(qreqs, partition_spec=partition_spec, mesh=mesh)

    def open_prefetch(self, name: str, **kwargs) -> SlabPrefetcher:
        if self._absolute:
            return self._parent._open_prefetch_qualified(
                self._qual(name), read_name=self._qual(name), **kwargs,
            )
        return self._parent.open_prefetch(self._to_parent(name), **kwargs)

    def prefetch_slab(self, name: str, **kwargs) -> _OneShotPrefetch:
        if self._absolute:
            offset = kwargs.pop("offset")
            shape = kwargs.pop("shape")
            valid_shape = kwargs.pop("valid_shape", None)
            pf = self.open_prefetch(
                name,
                partition_spec=kwargs.get("partition_spec"),
                shard_shape=shape,
                dtype=kwargs.get("dtype"),
                max_inflight=1,
                io_threads=kwargs.get("io_threads", 4),
                as_numpy=kwargs.get("as_numpy", False),
            )
            pf.__enter__()
            try:
                tok = pf.submit(offset, shape, valid_shape=valid_shape)
            except BaseException:
                pf.close(suppress_error=True)
                raise
            return _OneShotPrefetch(pf, tok)
        return self._parent.prefetch_slab(self._to_parent(name), **kwargs)

    def prepare_contig_write(self, names: Sequence[str] | None = None, **kwargs) -> bool:
        self._require_writable_scope("prepare_contig_write")
        if names is None:
            pool = self._parent._early_alloc_specs.keys() or self._parent._created_specs.keys()
            if self._group:
                pfx = f"{self._group}/"
                qnames = tuple(nm for nm in pool if nm.startswith(pfx))
            else:
                qnames = tuple(pool)
            return self._parent._prepare_contig_write_qualified(qnames, **kwargs)
        qnames = tuple(self._qual(str(n)) for n in names)
        return self._parent._prepare_contig_write_qualified(qnames, **kwargs)

    def write_contig_batch(self, blocks: Sequence[tuple[str, Sequence[int], np.ndarray]],
                           *, overlap: bool = True) -> None:
        self._require_writable_scope("write_contig_batch")
        qblocks = [(self._to_parent(nm), off, arr) for nm, off, arr in blocks]
        self._parent.write_contig_batch(qblocks, overlap=overlap)

    def flush_contig(self) -> None:
        self._parent.flush_contig()

    def sync_writes(self) -> None:
        self._parent.sync_writes()

    def write_device_scratch(self, name, value) -> int:
        self._require_writable_scope("write_device_scratch")
        return self._parent.write_device_scratch(self._to_parent(name), value)

    def probe_contiguous(self, path, names, **kwargs):
        sub_g = kwargs.pop("group", "")
        eff_g = _qualify_h5_path(self._group, sub_g) if sub_g else self._group
        return SlabIO.probe_contiguous(path, names, group=eff_g, **kwargs)

    def open_contig_local(self, path, specs, **kwargs):
        sub_g = kwargs.pop("group", "")
        eff_g = _qualify_h5_path(self._group, sub_g) if sub_g else self._group
        return SlabIO.open_contig_local(path, specs, group=eff_g, **kwargs)

    def open_contig_writer(self, path, specs, **kwargs):
        sub_g = kwargs.pop("group", "")
        eff_g = _qualify_h5_path(self._group, sub_g) if sub_g else self._group
        return SlabIO.open_contig_writer(path, specs, group=eff_g, **kwargs)
