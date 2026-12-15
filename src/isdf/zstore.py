"""ZStore: write-once centroid batches, streamed G tiles, and phase/mesh primitives.

L1 leaf module of the route-G μ-batch ζ-fit stack (see
``docs/architecture/zeta_fit_mubatch.md``).  Holds the host/disk ``ZStore``
transport, POSIX tile prefetcher, tile/row packing kernels, and the shared
mesh/phase compilation primitives used by :mod:`isdf.route_g` and
:mod:`isdf.zeta_mubatch`.
"""
from __future__ import annotations

import contextlib
import math
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.log import get_logger
from runtime.padding import pad_to_axis, padded_axis

log = get_logger(__name__)

_XY = ('x', 'y')
_kernel_cache: dict = {}


def _mesh_size(mesh: Mesh) -> int:
    return int(mesh.shape['x']) * int(mesh.shape['y'])


def _mesh_id(mesh: Mesh) -> tuple:
    return (tuple(mesh.axis_names), tuple(int(v) for v in mesh.devices.shape),
            tuple(int(d.id) for d in mesh.devices.flat))



def _is_x_local_pfs(pfs: np.ndarray, px: int, slots: int) -> bool:
    """True when every active centroid in x-shard ``rx`` reads from x-shard ``rx``."""
    px = int(px)
    if px <= 1:
        return True
    mu_pad = int(pfs.shape[0])
    if mu_pad % px != 0 or int(slots) % px != 0:
        return False
    mu_x = mu_pad // px
    slots_x = int(slots) // px
    if slots_x <= 0:
        return False
    arr = np.asarray(pfs, dtype=np.int64).reshape(px, mu_x)
    live = arr >= 0
    if not np.any(live):
        return True
    owners = arr // slots_x
    want = np.arange(px, dtype=np.int64)[:, None]
    return bool(np.all(np.where(live, (arr < int(slots)) & (owners == want), True)))



# ---------------------------------------------------------------------------
# The Z store: write-once batches, streamed G tiles
# ---------------------------------------------------------------------------

def _reorder_rank_major(x, P_: int, n_batch: int, c: int, mu_pad: int, axis: int):
    """μ axis in (rank, batch, j) order → packed (batch, rank, j), cut to ``mu_pad``."""
    sh = x.shape
    x = x.reshape(*sh[:axis], P_, n_batch, c, *sh[axis + 1:])
    x = jnp.swapaxes(x, axis, axis + 1)
    x = x.reshape(*sh[:axis], P_ * n_batch * c, *sh[axis + 1:])
    return jax.lax.slice_in_dim(x, 0, mu_pad, axis=axis)


def _local_bytes(values):
    """Bytes of the actual per-device carriers, including every padded slot."""
    return sum(math.prod(v.sharding.shard_shape(v.shape)) * np.dtype(v.dtype).itemsize
               for v in jax.tree.leaves(values))


_phase_futures: dict = {}


def _compile_phase(fn, *args, ahead: bool = False):
    """Compile a phase and retain its output geometry without allocating its arrays."""
    key = ('compiled_phase', fn, tuple((tuple(a.shape), str(a.dtype), a.sharding,
                                       bool(getattr(a, 'weak_type', False)))
                                      for a in jax.tree.leaves(args)))
    if ahead:
        if key not in _kernel_cache and key not in _phase_futures:
            from common.jax_compile_cache import compile_ahead
            _phase_futures[key] = compile_ahead(fn, *args)
        return _phase_futures.get(key)
    if key not in _kernel_cache:
        fut = _phase_futures.pop(key, None)
        executable = fut.result() if fut is not None else fn.lower(*args).compile()
        shapes = jax.tree.map(
            lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s),
            jax.eval_shape(fn, *args), executable.output_shardings)
        _kernel_cache[key] = executable, shapes
    return _kernel_cache[key]


#: Per-rank local byte ceiling below which carry zero buffers allocate via
#: ``device_put_process_tiles`` (0 XLA compiles).
_ZERO_TILE_BYTES = 16 << 20


class _LocalZeros:
    """Zero-compile carry allocator matching ``_zero_program``'s call & pricing API."""

    def __init__(self, shapes):
        self._shapes = shapes
        self._local_bytes = int(_local_bytes(shapes))
        self._local_bytes_exact = self._local_bytes

    def memory_analysis(self):
        from types import SimpleNamespace
        return SimpleNamespace(
            output_size_in_bytes=self._local_bytes,
            temp_size_in_bytes=0,
            argument_size_in_bytes=0,
            alias_size_in_bytes=0,
            generated_code_size_in_bytes=0,
        )

    def as_text(self):
        return ""

    def __call__(self):
        from common.collectives import device_put_process_tiles

        def _alloc(a):
            if a is None:
                return None
            ls = tuple(int(s) for s in a.sharding.shard_shape(a.shape))
            buf = np.zeros(ls, dtype=np.dtype(a.dtype))
            return device_put_process_tiles(a.shape, a.sharding, lambda _idx: buf)

        return jax.tree.map(_alloc, self._shapes, is_leaf=lambda x: x is None)


class _BoundPhase:
    """Executable paired with constant placed trailing operands (e.g., basis maps)."""

    def __init__(self, executable, extra):
        self._executable = executable
        self._extra = tuple(extra)

    def memory_analysis(self):
        return self._executable.memory_analysis()

    def as_text(self):
        return self._executable.as_text()

    def __call__(self, *args):
        return self._executable(*args, *self._extra)


class _IdentityPhase:
    """No-op finalize phase (zero compiles, zero new bytes)."""

    _local_bytes_exact = 0

    def memory_analysis(self):
        from types import SimpleNamespace
        return SimpleNamespace(
            output_size_in_bytes=0,
            temp_size_in_bytes=0,
            argument_size_in_bytes=0,
            alias_size_in_bytes=0,
            generated_code_size_in_bytes=0,
        )

    def as_text(self):
        return ""

    def __call__(self, x):
        return x


_IDENTITY_PHASE = _IdentityPhase()


def _new_bytes(executable):
    exact = getattr(executable, "_local_bytes_exact", None)
    if exact is not None:
        return int(exact)
    inner = getattr(executable, "_executable", None)
    if inner is not None:
        executable = inner
    from runtime.aot_memory import compiled_new_bytes
    return compiled_new_bytes(executable)


def _admit_finalize(mesh, carries, peak, label):
    """One pass-boundary admission before its new carries or first read exist.

    ``peak`` is the largest sequential phase above these carries: its actual
    executable increment plus the inputs/outputs held by the surrounding loop.
    Factors and other pre-existing arrays remain in the allocator's live floor.
    The store's immutable G tile is not silently resized when this is over room.
    Returns the rank-agreed admitted peak bytes ``max_rank(_local_bytes(carries) + peak)``.
    """
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk
    device_budget_bytes()
    got = -agreed_chunk(-int(_local_bytes(carries) + peak))
    price = memory.priced(got, label + " (compiled phases and retained carriers)", increment=True)
    memory.admit(label, price, memory.room(bucketed=False))
    memory.book(price)
    return int(got)



def _zero_program(shapes, *, ahead: bool = False):
    """The admitted carry allocation, using zero-compile host tiles when small."""
    if _local_bytes(shapes) <= _ZERO_TILE_BYTES:
        return None if ahead else _LocalZeros(shapes)
    key = ('zero_program', jax.tree.structure(shapes),
           tuple((a.shape, str(a.dtype), a.sharding) for a in jax.tree.leaves(shapes)))
    if ahead:
        if key not in _kernel_cache and key not in _phase_futures:
            from common.jax_compile_cache import compile_ahead
            fn = jax.jit(
                lambda: jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shapes),
                out_shardings=jax.tree.map(lambda a: a.sharding, shapes))
            _phase_futures[key] = compile_ahead(fn)
        return _phase_futures.get(key)
    if key not in _kernel_cache:
        fut = _phase_futures.pop(key, None)
        if fut is not None:
            _kernel_cache[key] = fut.result()
        else:
            _kernel_cache[key] = jax.jit(
                lambda: jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shapes),
                out_shardings=jax.tree.map(lambda a: a.sharding, shapes)).lower().compile()
    return _kernel_cache[key]


def _shape(mesh, spec, shape):
    return jax.ShapeDtypeStruct(shape, jnp.complex128, sharding=NamedSharding(mesh, spec))


def _read_programs(st, *, single_q: bool = False):
    """The store read's executed device phases and full allocated-slot peak.

    Host placement first uploads its mu-owned tile; disk placement reads a
    slab.  Both preserve ``n_batch*b`` slots until the final packed gather.
    When ``st._read_layout == 'face'`` (used by face-factor channels so
    ``Q < P`` such as Gamma-only ``Q = 1, P = 64`` never funnels all ``P``
    ranks' rows onto rank 0), the tile stays strictly ``O(1/P)`` per rank
    through the read and lands directly at ``P(None, 'x', 'y')``.
    With ``single_q=True``, the tile holds one leading ``q`` row (used by the
    1-q ``QHostSpill`` path in :meth:`ZetaG._contract_v_face`).
    """
    slots = st.n_batch * st.b
    layout = getattr(st, '_read_layout', 'q')
    single_q = bool(single_q)
    q_eff = 1 if single_q else st.Q
    q_ax_eff = (padded_axis(1, st.P, name="ZStore single-q")
                if single_q else st.q_axis)
    q_pad_eff = int(q_ax_eff.carrier)
    use_rank_local = bool(getattr(st, '_uses_rank_local_slots', st.placement == 'host'))
    x_local = False
    if layout == 'face':
        src_pfs = st._face_host_pfs if use_rank_local else st._pfs
        x_local = _is_x_local_pfs(src_pfs, int(st.mesh.shape['x']), slots)
    key = ('store_read', _mesh_id(st.mesh), 'host' if use_rank_local else 'disk', layout, q_eff, q_pad_eff,
           slots, st.mu_pad, st.g_tile, x_local, single_q)
    if key not in _kernel_cache:
        pfs = jax.ShapeDtypeStruct((st.mu_pad,), jnp.int32,
                                   sharding=NamedSharding(st.mesh, P()))
        if layout == 'face':
            if use_rank_local:
                raw = _shape(st.mesh, P(None, _XY, None), (q_eff, slots, st.g_tile))
                move = _rows_to_face_slots(st.mesh, q_eff, slots, st.g_tile, from_disk=False)
            else:
                raw = _shape(st.mesh, P(None, None, _XY, None), (1, q_eff, slots, st.g_tile))
                move = _rows_to_face_slots(st.mesh, q_eff, slots, st.g_tile, from_disk=True)
            first, moved = _compile_phase(move, raw)
            second, tile = _compile_phase(
                _face_slots_to_packed(st.mesh, q_eff, slots, st.mu_pad, st.g_tile,
                                      x_local=x_local),
                moved, pfs)
        else:
            if use_rank_local:
                raw = _shape(st.mesh, P(None, _XY, None), (q_eff, slots, st.g_tile))
                move = _rows_to_q_local(st.mesh, st.P, st.n_batch, st.c, slots, q_ax_eff)
            else:
                raw = _shape(st.mesh, P(None, _XY, None, None), (1, q_pad_eff, slots, st.g_tile))
                move = _disk_tile(st.mesh, slots)
            first, moved = _compile_phase(move, raw)
            second, tile = _compile_phase(_slots_to_packed(st.mesh), moved, pfs)
        peak = max(_local_bytes(raw) + _new_bytes(first),
                   _local_bytes(raw) + _local_bytes(moved) + _local_bytes(pfs) + _new_bytes(second))
        _kernel_cache[key] = first, second, tile, peak
    return _kernel_cache[key]



_DEFAULT_ZSTORE_ASYNC_STAGE_BYTES = 256 << 20
_MAX_ZSTORE_ASYNC_STAGE_BYTES = 512 << 20


def _probe_contiguous_zstore_dataset(
    path: str,
    expected_shape: tuple[int, int, int, int],
    *,
    expected_dtype=np.complex128,
    mesh: Mesh | None = None,
) -> dict | None:
    """Thin public ``SlabIO.probe_contiguous`` adapter for ``ZStore`` dataset ``'Z'``."""
    from file_io.slab_io import SlabIO

    return SlabIO.probe_contiguous(
        path,
        "Z",
        expected_shape=tuple(int(s) for s in expected_shape),
        expected_dtype=np.dtype(expected_dtype),
        mesh=mesh,
        require_committed=True,
    )


class _ZStorePosixTilePrefetcher:
    """Thin compatibility adapter delegating contiguous ``Z`` reads to ``SlabIO.open_contig_local``.

    Production ``ZStore`` prefetching routes directly through :meth:`SlabIO.open_prefetch`;
    this adapter exists solely to preserve unit-test contracts exercising per-rank offset plans
    without any raw POSIX calls in ``zeta_mubatch.py``.
    """

    def __init__(
        self,
        path: str,
        *,
        file_offset: int,
        n_Gt: int,
        Q: int,
        Q_pad: int,
        slots: int,
        g_tile: int,
        P_: int,
        mesh: Mesh,
        face_layout: bool,
        single_q: bool,
        global_shape: tuple[int, int, int, int],
        sharding: NamedSharding,
        dev_plans: list[tuple[object, int, int, int, int, tuple[int, int, int, int]]],
        dtype=np.complex128,
    ) -> None:
        del file_offset, P_, global_shape, sharding
        self._path = os.fspath(path)
        self._n_Gt = int(n_Gt)
        self._Q = int(Q)
        self._Q_pad = int(Q_pad)
        self._slots = int(slots)
        self._g_tile = int(g_tile)
        self._mesh = mesh
        self._face_layout = bool(face_layout)
        self._single_q = bool(single_q)
        self._dev_plans = list(dev_plans)
        self._dtype = np.dtype(dtype)
        self._handle = None
        self._buf_slots: tuple[list[tuple[object, np.ndarray]], list[tuple[object, np.ndarray]]] | None = None

    def __enter__(self) -> "_ZStorePosixTilePrefetcher":
        from file_io.slab_io import SlabIO

        self._handle = SlabIO.open_contig_local(
            self._path,
            {"Z": ((self._n_Gt, self._Q, self._slots, self._g_tile), self._dtype)},
            mode="r",
            mesh=self._mesh,
            require_committed=False,
        )
        if self._handle is None:
            raise RuntimeError(f"_ZStorePosixTilePrefetcher: {self._path} is not contiguous")
        slot0 = [(dev, np.empty(sh, dtype=self._dtype, order="C"))
                 for dev, _, _, _, _, sh in self._dev_plans]
        slot1 = [(dev, np.empty(sh, dtype=self._dtype, order="C"))
                 for dev, _, _, _, _, sh in self._dev_plans]
        self._buf_slots = (slot0, slot1)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _read_into_slot(self, slot_idx: int, t: int, q_idx: int | None) -> None:
        h = self._handle
        slots_pair = self._buf_slots
        if h is None or slots_pair is None:
            raise RuntimeError("_ZStorePosixTilePrefetcher is closed")
        bufs = slots_pair[slot_idx]
        t_i = int(t)
        for (_, q_lo, q_hi, mu_lo, mu_hi, _), (_, buf) in zip(self._dev_plans, bufs):
            if self._face_layout:
                if self._single_q:
                    arr = h.read_block("Z", (t_i, int(q_idx), mu_lo, 0), (1, 1, mu_hi - mu_lo, self._g_tile))
                else:
                    arr = h.read_block("Z", (t_i, 0, mu_lo, 0), (1, self._Q, mu_hi - mu_lo, self._g_tile))
                np.copyto(buf, arr)
            elif self._single_q:
                if q_lo == 0:
                    arr = h.read_block("Z", (t_i, int(q_idx), 0, 0), (1, 1, self._slots, self._g_tile))
                    np.copyto(buf, arr)
                else:
                    buf.fill(0)
            else:
                valid_q = max(0, min(q_hi, self._Q) - q_lo)
                if valid_q > 0:
                    arr = h.read_block("Z", (t_i, q_lo, 0, 0), (1, valid_q, self._slots, self._g_tile))
                    np.copyto(buf[0, :valid_q], arr[0])
                if valid_q < (q_hi - q_lo):
                    buf[0, valid_q:] = 0

    def close(self) -> None:
        h = self._handle
        self._handle = None
        if h is not None:
            h.close()
        self._buf_slots = None


def _safe_delete_array(arr) -> None:
    """Release a device ``jax.Array`` if it is still live."""
    if isinstance(arr, jax.Array) and hasattr(arr, "delete") and not arr.is_deleted():
        arr.delete()


class ZStore:
    """Write-once ``Z_q(μ, G)``; the GPU holds only the batch being written.

    Tile-major: G is cut into ``n_Gt`` tiles of ``G_tile`` slots, so a batch
    write and a G-tile read are both a few large contiguous blocks (the
    owner's ``(q_tile, μ_batch, G_tile)`` chunking; SlabIO datasets are
    contiguous, so the tiling lives in the dataset shape).  One resource,
    placed by the memory planner:

    * ``'disk'``: a slab_io scratch dataset ``(n_Gt, Q, n_batch·b, G_tile)``
      in packed μ order.  A batch is one hyperslab at μ offset ``β·b``; a
      G tile is one hyperslab.
    * ``'host'``: one exact-bytes numpy block ``(n_Gt, Q, n_batch, c,
      G_tile)`` per local device: each rank keeps the rows it computed, and
      a G tile is one contiguous read.

    Rows are μ-owned (rank p owns batch slots ``p·c + [0, c)``, ``c = b/P``),
    as route G produces them.

    ponytail: the store never lives on the device (owner simplification,
    2026-09-23).  A small deck whose whole store would fit beside the batch
    (CrI3 8x8 P16: 1.1 GB/rank) pays one host round trip, ~1 s; the
    upgrade path is a device placement here, priced by the planner.

    :meth:`read_tile` returns ``Z[:, :, tile]`` q-local,
    ``(Q_pad, μ_pad, G_tile)`` at ``P(('x','y'), None, None)``; the host
    tier reaches that layout with one all-to-all per tile.
    """

    def __init__(self, *, mesh: Mesh, q_axis, mu_pad: int, g_axis, b: int,
                 placement: str, scratch_path: str | None = None,
                 packed_from_slot=None, n_batch: int | None = None,
                 async_write: bool | None = None,
                 async_stage_bytes: int = _DEFAULT_ZSTORE_ASYNC_STAGE_BYTES,
                 disk_backend: str = "rank_local",
                 unlink_on_open: bool = True):
        """``q_axis``: stored q rows (carrier a multiple of P); ``g_axis``: the
        ζ sphere cut into whole G tiles (divisor = ``G_tile``).  Both are
        ``runtime.padding.PaddedAxis`` records the kernel and the finalize share.

        ``disk_backend`` selects the backing storage when ``placement == 'disk'``:
        ``'rank_local'`` (default) uses :class:`file_io.slab_io.ZDiskSpill`
        (one rank-local contiguous binary file per MPI rank with batch-major
        layout and async Pass-2 host strip RMW), while ``'phdf5'`` preserves
        the shared collective HDF5 :class:`file_io.slab_io.SlabIO` backend.

        ``async_write`` defaults to ``(placement == 'disk')``: disk-backed
        stores run bounded async background writing, while host-placed stores
        skip the extra thread pool and staging memcpy so drivers retain
        GPU/D2H batch lookahead overlap.
        """
        self.mesh = mesh
        self.P = _mesh_size(mesh)
        self.q_axis, self.g_axis = q_axis, g_axis
        if q_axis.divisor != self.P:
            raise ValueError(f"ZStore: {q_axis} must divide over P={self.P}")
        self.Q, self.mu_pad, self.n_G = q_axis.logical, int(mu_pad), g_axis.carrier
        self.b, self.c = int(b), int(b) // self.P
        if self.b % self.P:
            raise ValueError(f"ZStore: batch {b} must be a multiple of P={self.P} "
                             "(each rank owns b/P of its rows)")
        stage_req = int(async_stage_bytes)
        if stage_req <= 0:
            raise ValueError(f"ZStore: async_stage_bytes must be > 0, got {async_stage_bytes}")
        self._stage_cap = min(stage_req, _MAX_ZSTORE_ASYNC_STAGE_BYTES)
        self._disk_backend = str(disk_backend)
        if self._disk_backend not in ("rank_local", "phdf5"):
            raise ValueError(
                f"ZStore: unknown disk_backend {disk_backend!r} "
                "(expected 'rank_local' or 'phdf5')"
            )
        self._async_write = (str(placement) == "disk") if async_write is None else bool(async_write)
        self._pending_future = None
        self._prev_ffi_tiled: jax.Array | None = None
        self._stage_buf: np.ndarray | None = None
        self._closed = False
        self.g_tile = g_axis.divisor
        self.n_Gt = g_axis.carrier // g_axis.divisor
        self.n_batch = (-(-self.mu_pad // self.b) if n_batch is None
                        else int(n_batch))
        self.Q_pad = q_axis.carrier
        self.placement = str(placement)
        self._is_rank_local_disk = (
            self.placement == 'disk' and self._disk_backend == 'rank_local'
        )
        self._zspill = None
        # The store's μ axis is batch-slot order (β·b + j); readers gather the
        # packed carrier from it.  Contiguous batches make this a prefix.
        pfs = (np.arange(self.mu_pad, dtype=np.int32) if packed_from_slot is None
               else np.asarray(packed_from_slot, dtype=np.int32))
        if pfs.shape != (self.mu_pad,):
            raise ValueError(f"ZStore: packed_from_slot has shape {pfs.shape}")
        self._pfs = pfs
        # Rank-major source index for direct O(1/P) host->face reads without q-local funnel.
        nc = self.n_batch * self.c
        self._face_host_pfs = np.where(
            pfs >= 0,
            ((pfs // self.c) % self.P) * nc + (pfs // self.b) * self.c + (pfs % self.c),
            -1).astype(np.int32)
        self._read_layout = 'q'
        self.bytes_written = 0
        self.bytes_read = 0
        self.t_write = 0.0
        self.t_read = 0.0
        self._is_ffi_disk = False
        self._io = None
        self._tile_prefetcher = None
        self._tile_pf_io = None
        self._tile_pf_mode_key: tuple[bool, bool] | None = None
        self._tile_pf_tokens: dict[tuple[int, int | None], object] = {}
        self._tile_prefetcher_probed: tuple[bool, bool] | None = None
        self._batch_prefetcher = None
        self._batch_pf_tokens: dict[int, object] = {}
        self._posix_tiles_read: int = 0
        self._slabio_tiles_read: int = 0
        self._writer_exec: ThreadPoolExecutor | None = None
        self._exec_finalizer = None
        if self.placement == 'host':
            if self._async_write:
                self._writer_exec = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="zstore-write",
                )
                self._exec_finalizer = weakref.finalize(
                    self, self._writer_exec.shutdown, wait=True,
                )
            # One tile-major numpy block per addressable device, exact bytes
            # (Q·n_batch·c·N_G·16 per rank): a G tile's rows for every batch
            # are one contiguous (Q, n_batch·c, G_tile) read.  ponytail:
            # pageable, not the pinned HostTileStore -- VI3 12x12 P16 (33.4
            # GB/rank of Z) was host-OOM-killed on it (p4v_vi3_p16_whole); the
            # pinned tier returns when the planner can price its overhead.
            # np.zeros commits pages on first write, so a batch never
            # written (a truncated debug fit) costs nothing and reads zero.
            self._host = {dev.id: np.zeros(
                (self.n_Gt, self.Q, self.n_batch, self.c, self.g_tile), np.complex128)
                for dev in mesh.local_devices}
        elif self.placement == 'disk':
            if scratch_path is None:
                raise ValueError("ZStore(disk) needs scratch_path")
            self.path = str(scratch_path)
            if self._is_rank_local_disk:
                from file_io.slab_io import ZDiskSpill
                scratch_dir = os.path.dirname(os.path.abspath(self.path)) or "."
                tag = os.path.basename(self.path) or "zstore"
                spill_stage = min(
                    _MAX_ZSTORE_ASYNC_STAGE_BYTES,
                    max(4096, 2 * self._stage_cap),
                )
                self._zspill = ZDiskSpill(
                    n_batch=self.n_batch,
                    n_Gt=self.n_Gt,
                    Q=self.Q,
                    c=self.c,
                    g_tile=self.g_tile,
                    local_devices=list(mesh.local_devices),
                    scratch_dir=scratch_dir,
                    tag=tag,
                    dtype=np.complex128,
                    max_stage_bytes=spill_stage,
                    async_write=self._async_write,
                    unlink_on_open=bool(unlink_on_open),
                )
                if self._async_write:
                    self._writer_exec = self._zspill._ensure_write_exec()
            else:
                from file_io.slab_io import SlabIO
                if self._async_write:
                    self._writer_exec = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="zstore-write",
                    )
                    self._exec_finalizer = weakref.finalize(
                        self, self._writer_exec.shutdown, wait=True,
                    )
                expected_bytes = (
                    int(self.n_Gt) * int(self.Q) * int(self.n_batch) * int(self.b)
                    * int(self.g_tile) * 16
                )
                self._io = SlabIO(
                    self.path, mode='w', mesh=mesh, expected_bytes=expected_bytes
                )
                try:
                    self._is_ffi_disk = int(getattr(self._io, "retained_previous_write_inputs", 0)) > 0
                    self._io.create_dataset(
                        'Z', shape=(self.n_Gt, self.Q, self.n_batch * self.b,
                                    self.g_tile), dtype=np.complex128)
                except BaseException as exc:
                    io = self._io
                    self._io = None
                    if io is not None:
                        io._context_error = exc
                        if getattr(io, "_backend", None) is not None:
                            io._backend._context_error = exc
                        try:
                            io.close()
                        except BaseException as _close_exc:
                            log.debug("ZStore.__init__ unwind io.close() failed: %s", _close_exc)
                    if self._exec_finalizer is not None:
                        self._exec_finalizer.detach()
                        self._exec_finalizer = None
                    if self._writer_exec is not None:
                        self._writer_exec.shutdown(wait=True)
                        self._writer_exec = None
                    raise
        else:
            raise ValueError(f"ZStore: unknown placement {placement!r}")

    @property
    def _uses_rank_local_slots(self) -> bool:
        """True when each rank stores its own ``(n_batch, c)`` rows directly (host or rank-local disk)."""
        return (self.placement == 'host') or self._is_rank_local_disk

    @property
    def async_write_enabled(self) -> bool:
        """True when strictly bounded 1-batch async writing is active."""
        return bool(self._async_write and self._writer_exec is not None)

    @property
    def async_stage_bytes(self) -> int:
        """Configured upper bound (bytes) on the single reusable host staging buffer."""
        return int(self._stage_cap)

    @property
    def stage_buffer_bytes(self) -> int:
        """Allocated bytes of the single reusable host staging buffer (always ``<= async_stage_bytes``)."""
        return 0 if self._stage_buf is None else int(self._stage_buf.nbytes)

    def _ensure_stage_buf(self, n_elem: int) -> np.ndarray:
        """Return a view of the single reusable complex128 staging buffer (strictly ``<= _stage_cap``)."""
        max_elems = max(1, self._stage_cap // 16)
        need = min(max(1, int(n_elem)), max_elems)
        if self._stage_buf is None or self._stage_buf.size < need:
            self._stage_buf = np.empty((need,), dtype=np.complex128)
        return self._stage_buf[:need]

    def _wait_async(
        self, *, suppress_error: bool = False, agree: bool = False, drain_zspill: bool = True,
    ) -> None:
        """Drain the single in-flight async write (future, FFI backend, or ZDiskSpill)."""
        fut = self._pending_future
        if fut is not None:
            self._pending_future = None
            t0 = time.perf_counter()
            try:
                fut.result()
            except BaseException:
                if not suppress_error:
                    raise
            finally:
                self.t_write += time.perf_counter() - t0
        prev_tiled = self._prev_ffi_tiled
        if prev_tiled is not None:
            self._prev_ffi_tiled = None
            t0 = time.perf_counter()
            try:
                if self._io is not None:
                    self._io.sync_writes()
            except BaseException:
                if not suppress_error:
                    raise
            finally:
                _safe_delete_array(prev_tiled)
                self.t_write += time.perf_counter() - t0
        if drain_zspill and self._is_rank_local_disk and self._zspill is not None:
            t0 = time.perf_counter()
            try:
                self._zspill.flush(agree=bool(agree))
            except BaseException:
                if not suppress_error:
                    raise
            finally:
                self.t_write += time.perf_counter() - t0

    def _commit_host_stream_shard_tiled(self, dev_id: int, tiled_gt_q_c_g,
                                        beta_i: int, accumulate: bool) -> None:
        """Stream an already GPU-transposed shard ``(n_Gt, Q, c, g_tile)`` into ``self._host``.

        Each strip is extracted via a single cached ``jax.lax.dynamic_slice``
        kernel (constant strip width via ``_strip_schedule`` -> 1 XLA compile
        regardless of offsets or non-divisible tails) and converted via
        ``np.asarray(...)`` at ``<= self._stage_cap`` (``<= 512 MiB``) directly
        into ``self._host`` with ZERO CPU 4-D transpose and ZERO ``_stage_buf``
        double-copy.
        """
        from common.collectives import _strip_schedule

        dst = self._host[dev_id]
        is_jax = isinstance(tiled_gt_q_c_g, jax.Array)
        i0_zero = np.int32(0)
        max_elems = max(1, self._stage_cap // 16)
        gt_elems = self.Q * self.c * self.g_tile
        if gt_elems <= max_elems:
            gt_step = max(1, min(self.n_Gt, max_elems // max(1, gt_elems)))
            slice_fn = _zstore_slice_4d_fn(gt_step, self.Q, self.c, self.g_tile) if is_jax else None
            for src_gt0, keep_from, dst_gt0 in _strip_schedule(self.n_Gt, gt_step):
                gn = gt_step - keep_from
                if is_jax:
                    sub = slice_fn(tiled_gt_q_c_g, np.int32(src_gt0), i0_zero, i0_zero, i0_zero)
                    try:
                        arr = np.asarray(sub)
                    finally:
                        _safe_delete_array(sub)
                else:
                    arr = np.asarray(tiled_gt_q_c_g[src_gt0:src_gt0 + gt_step])
                if keep_from > 0:
                    arr = arr[keep_from:]
                if accumulate:
                    dst[dst_gt0:dst_gt0 + gn, :, beta_i] += arr
                else:
                    dst[dst_gt0:dst_gt0 + gn, :, beta_i] = arr
            return
        cg_elems = self.c * self.g_tile
        if cg_elems <= max_elems:
            q_step = max(1, min(self.Q, max_elems // max(1, cg_elems)))
            q_sched = _strip_schedule(self.Q, q_step)
            slice_fn = _zstore_slice_4d_fn(1, q_step, self.c, self.g_tile) if is_jax else None
            for gt0 in range(self.n_Gt):
                gt0_i32 = np.int32(gt0)
                for src_q0, keep_from, dst_q0 in q_sched:
                    qn = q_step - keep_from
                    if is_jax:
                        sub = slice_fn(tiled_gt_q_c_g, gt0_i32, np.int32(src_q0), i0_zero, i0_zero)
                        try:
                            arr = np.asarray(sub)[0]
                        finally:
                            _safe_delete_array(sub)
                    else:
                        arr = np.asarray(tiled_gt_q_c_g[gt0, src_q0:src_q0 + q_step])
                    if keep_from > 0:
                        arr = arr[keep_from:]
                    if accumulate:
                        dst[gt0, dst_q0:dst_q0 + qn, beta_i] += arr
                    else:
                        dst[gt0, dst_q0:dst_q0 + qn, beta_i] = arr
            return
        g_step = max(1, min(self.g_tile, max_elems))
        c_step = max(1, min(self.c, max_elems // max(1, g_step)))
        c_sched = _strip_schedule(self.c, c_step)
        g_sched = _strip_schedule(self.g_tile, g_step)
        slice_fn = _zstore_slice_4d_fn(1, 1, c_step, g_step) if is_jax else None
        for gt0 in range(self.n_Gt):
            gt0_i32 = np.int32(gt0)
            for q0 in range(self.Q):
                q0_i32 = np.int32(q0)
                for src_c0, keep_c, dst_c0 in c_sched:
                    cn = c_step - keep_c
                    c0_i32 = np.int32(src_c0)
                    for src_g0, keep_g, dst_g0 in g_sched:
                        gn_g = g_step - keep_g
                        if is_jax:
                            sub = slice_fn(tiled_gt_q_c_g, gt0_i32, q0_i32, c0_i32, np.int32(src_g0))
                            try:
                                arr = np.asarray(sub)[0, 0]
                            finally:
                                _safe_delete_array(sub)
                        else:
                            arr = np.asarray(
                                tiled_gt_q_c_g[gt0, q0, src_c0:src_c0 + c_step, src_g0:src_g0 + g_step]
                            )
                        if keep_c > 0 or keep_g > 0:
                            arr = arr[keep_c:, keep_g:]
                        if accumulate:
                            dst[gt0, q0, beta_i, dst_c0:dst_c0 + cn, dst_g0:dst_g0 + gn_g] += arr
                        else:
                            dst[gt0, q0, beta_i, dst_c0:dst_c0 + cn, dst_g0:dst_g0 + gn_g] = arr

    def _commit_serial_disk_shard(self, mu0: int, tiled_gt_q_c_g, beta_i: int) -> None:
        """Stream an already GPU-transposed shard ``(n_Gt, Q, c, g_tile)`` to serial ``SlabIO``."""
        from common.collectives import _strip_schedule

        base_mu = beta_i * self.b + int(mu0)
        is_jax = isinstance(tiled_gt_q_c_g, jax.Array)
        i0_zero = np.int32(0)
        max_elems = max(1, self._stage_cap // 16)
        gt_elems = self.Q * self.c * self.g_tile
        if gt_elems <= max_elems:
            gt_step = max(1, min(self.n_Gt, max_elems // max(1, gt_elems)))
            slice_fn = _zstore_slice_4d_fn(gt_step, self.Q, self.c, self.g_tile) if is_jax else None
            for src_gt0, keep_from, dst_gt0 in _strip_schedule(self.n_Gt, gt_step):
                gn = gt_step - keep_from
                if is_jax:
                    sub = slice_fn(tiled_gt_q_c_g, np.int32(src_gt0), i0_zero, i0_zero, i0_zero)
                    try:
                        arr = np.asarray(sub)
                    finally:
                        _safe_delete_array(sub)
                else:
                    arr = np.asarray(tiled_gt_q_c_g[src_gt0:src_gt0 + gt_step])
                if keep_from > 0:
                    arr = arr[keep_from:]
                buf = self._ensure_stage_buf(gn * gt_elems).reshape(gn, self.Q, self.c, self.g_tile)
                np.copyto(buf, arr)
                self._io.write_slab('Z', buf, offset=(dst_gt0, 0, base_mu, 0))
            return
        cg_elems = self.c * self.g_tile
        if cg_elems <= max_elems:
            q_step = max(1, min(self.Q, max_elems // max(1, cg_elems)))
            q_sched = _strip_schedule(self.Q, q_step)
            slice_fn = _zstore_slice_4d_fn(1, q_step, self.c, self.g_tile) if is_jax else None
            for gt0 in range(self.n_Gt):
                gt0_i32 = np.int32(gt0)
                for src_q0, keep_from, dst_q0 in q_sched:
                    qn = q_step - keep_from
                    if is_jax:
                        sub = slice_fn(tiled_gt_q_c_g, gt0_i32, np.int32(src_q0), i0_zero, i0_zero)
                        try:
                            arr = np.asarray(sub)[0]
                        finally:
                            _safe_delete_array(sub)
                    else:
                        arr = np.asarray(tiled_gt_q_c_g[gt0, src_q0:src_q0 + q_step])
                    if keep_from > 0:
                        arr = arr[keep_from:]
                    buf = self._ensure_stage_buf(qn * cg_elems).reshape(1, qn, self.c, self.g_tile)
                    np.copyto(buf[0], arr)
                    self._io.write_slab('Z', buf, offset=(gt0, dst_q0, base_mu, 0))
            return
        g_step = max(1, min(self.g_tile, max_elems))
        c_step = max(1, min(self.c, max_elems // max(1, g_step)))
        c_sched = _strip_schedule(self.c, c_step)
        g_sched = _strip_schedule(self.g_tile, g_step)
        slice_fn = _zstore_slice_4d_fn(1, 1, c_step, g_step) if is_jax else None
        for gt0 in range(self.n_Gt):
            gt0_i32 = np.int32(gt0)
            for q0 in range(self.Q):
                q0_i32 = np.int32(q0)
                for src_c0, keep_c, dst_c0 in c_sched:
                    cn = c_step - keep_c
                    c0_i32 = np.int32(src_c0)
                    for src_g0, keep_g, dst_g0 in g_sched:
                        gn_g = g_step - keep_g
                        if is_jax:
                            sub = slice_fn(tiled_gt_q_c_g, gt0_i32, q0_i32, c0_i32, np.int32(src_g0))
                            try:
                                arr = np.asarray(sub)[0, 0]
                            finally:
                                _safe_delete_array(sub)
                        else:
                            arr = np.asarray(
                                tiled_gt_q_c_g[gt0, q0, src_c0:src_c0 + c_step, src_g0:src_g0 + g_step]
                            )
                        if keep_c > 0 or keep_g > 0:
                            arr = arr[keep_c:, keep_g:]
                        buf = self._ensure_stage_buf(cn * gn_g).reshape(1, 1, cn, gn_g)
                        np.copyto(buf[0, 0], arr)
                        self._io.write_slab('Z', buf, offset=(gt0, q0, base_mu + dst_c0, dst_g0))

    def _ensure_io(self, mode: str) -> None:
        """Ensure disk ``self._io`` is open in a compatible mode ('r' or 'a')."""
        if self.placement != 'disk':
            return
        from file_io.slab_io import SlabIO
        if self._io is not None:
            if mode == 'r' or getattr(self._io, 'mode', 'w') != 'r':
                return
            self._io.close()
            self._io = None
        self._io = SlabIO(self.path, mode=mode, mesh=self.mesh)
        self._is_ffi_disk = int(getattr(self._io, "retained_previous_write_inputs", 0)) > 0
        if mode != 'r':
            self._io.create_dataset(
                'Z',
                shape=(self.n_Gt, self.Q, self.n_batch * self.b, self.g_tile),
                dtype=np.complex128,
            )

    def _seal_disk_for_posix_probe(self) -> None:
        """Flush and close any writable ``SlabIO`` handle so rank-0 HDF5 probe sees committed data."""
        self._wait_async()
        if self.placement == 'disk' and self._io is not None:
            self._io.sync_writes()
            if getattr(self._io, 'mode', 'w') != 'r':
                self._io.close()
                self._io = None

    def _tile_slab_geom(
        self, t: int, q_idx: int | None, *, face_layout: bool, single_q: bool,
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
        """Return ``(offset, shape, valid_shape)`` for ``SlabPrefetcher`` tile read."""
        t_i = int(t)
        if not (0 <= t_i < self.n_Gt):
            raise IndexError(f"ZStore tile t={t_i} out of range [0, {self.n_Gt})")
        slots = int(self.n_batch) * int(self.b)
        if single_q:
            if q_idx is None:
                raise ValueError("ZStore single-q prefetch requires q_idx")
            q_i = int(q_idx)
            if not (0 <= q_i < self.Q):
                raise IndexError(f"ZStore q_idx={q_i} out of range [0, {self.Q})")
        elif q_idx is not None:
            raise ValueError("ZStore multi-q prefetch cannot take q_idx")
        if face_layout:
            if single_q:
                return (t_i, int(q_idx), 0, 0), (1, 1, slots, self.g_tile), (1, 1, slots, self.g_tile)
            return (t_i, 0, 0, 0), (1, self.Q, slots, self.g_tile), (1, self.Q, slots, self.g_tile)
        if single_q:
            return (t_i, int(q_idx), 0, 0), (1, self.P, slots, self.g_tile), (1, 1, slots, self.g_tile)
        return (t_i, 0, 0, 0), (1, self.Q_pad, slots, self.g_tile), (1, self.Q, slots, self.g_tile)

    def open_read_prefetcher(
        self,
        *,
        single_q: bool = False,
        host_avail_bytes: float | None = None,
    ) -> bool:
        """Collectively probe & open double-buffered tile prefetcher.

        Returns ``True`` if contiguous async POSIX prefetch is active, ``False`` if
        synchronous fallback will be used (non-contiguous/filtered PHDF5 dataset,
        tight host RAM, or host-placed store).
        """
        if self.placement != 'disk' or self._closed:
            return False
        face_layout = getattr(self, '_read_layout', 'q') == 'face'
        single_q_b = bool(single_q)
        mode_key = (bool(face_layout), single_q_b)
        if self._tile_prefetcher is not None:
            if self._tile_pf_mode_key == mode_key:
                return True
            self.close_read_prefetcher()
        self.close_batch_prefetcher()
        if self._is_rank_local_disk:
            self._wait_async(agree=True)
            if host_avail_bytes is None:
                from common.gpu_utils import host_bytes_per_process
                avail = float(host_bytes_per_process(0.9))
            else:
                avail = float(host_avail_bytes)
            q_cnt = 1 if single_q_b else int(self.Q)
            n_loc = max(1, len(self.mesh.local_devices))
            tile_bytes = float(n_loc * q_cnt * self.n_batch * self.c * self.g_tile * 16)
            self._tile_prefetcher_probed = mode_key
            if 2.0 * tile_bytes > avail:
                return False
            coalesce_cap = min(256 * 1024 * 1024, max(1, int(avail // 2)))
            pf = self._zspill.open_tile_prefetcher(
                max_inflight=2, io_threads=4, coalesce_bytes=coalesce_cap,
            )
            self._tile_prefetcher = pf
            self._tile_pf_io = None
            self._tile_pf_mode_key = mode_key
            self._tile_pf_tokens = {}
            return True

        from file_io.slab_io import SlabIO
        self._seal_disk_for_posix_probe()
        if host_avail_bytes is None:
            from common.gpu_utils import host_bytes_per_process
            avail = float(host_bytes_per_process(0.9))
        else:
            avail = float(host_avail_bytes)
        slots = int(self.n_batch) * int(self.b)
        if face_layout:
            shard_shape = (1, 1 if single_q_b else int(self.Q), slots, int(self.g_tile))
            spec = P(None, None, _XY, None)
        else:
            shard_shape = (1, int(self.P) if single_q_b else int(self.Q_pad), slots, int(self.g_tile))
            spec = P(None, _XY, None, None)
        sio = SlabIO(self.path, mode='r', mesh=self.mesh)
        pf = sio.open_prefetch(
            'Z',
            partition_spec=spec,
            shard_shape=shard_shape,
            dtype=np.complex128,
            max_inflight=2,
            io_threads=4,
            host_avail_bytes=avail,
        )
        self._tile_prefetcher_probed = mode_key
        if not pf.is_contig:
            pf.close(suppress_error=True)
            sio.close()
            return False
        try:
            pf.__enter__()
        except BaseException:
            sio.close()
            raise
        self._tile_prefetcher = pf
        self._tile_pf_io = sio
        self._tile_pf_mode_key = mode_key
        self._tile_pf_tokens = {}
        return True

    def close_read_prefetcher(self, *, suppress_error: bool = False) -> None:
        """Drain & close the active ``SlabPrefetcher`` tile reader."""
        pf = self._tile_prefetcher
        sio = self._tile_pf_io
        self._tile_prefetcher = None
        self._tile_pf_io = None
        self._tile_pf_mode_key = None
        self._tile_pf_tokens.clear()
        self._tile_prefetcher_probed = None
        try:
            if pf is not None:
                pf.close(suppress_error=suppress_error)
        finally:
            if sio is not None:
                sio.close()

    @contextlib.contextmanager
    def read_prefetch_session(
        self,
        *,
        single_q: bool = False,
        host_avail_bytes: float | None = None,
    ):
        """Scoped ``SlabIO.open_prefetch`` double-buffered tile prefetcher with guaranteed cleanup."""
        active = self.open_read_prefetcher(
            single_q=single_q, host_avail_bytes=host_avail_bytes,
        )
        exc_seen = False
        try:
            yield active
        except BaseException:
            exc_seen = True
            raise
        finally:
            self.close_read_prefetcher(suppress_error=exc_seen)

    def prefetch_tile(self, t: int, *, q_idx: int | None = None) -> bool:
        """Schedule background read of tile ``(t, q_idx)`` via ``SlabPrefetcher``."""
        if self.placement != 'disk' or self._closed:
            return False
        single_q = q_idx is not None
        face_layout = getattr(self, '_read_layout', 'q') == 'face'
        mode_key = (bool(face_layout), bool(single_q))
        if self._tile_prefetcher is None:
            if self._tile_prefetcher_probed == mode_key:
                return False
            if not self.open_read_prefetcher(single_q=single_q):
                return False
        elif self._tile_pf_mode_key != mode_key:
            if not self.open_read_prefetcher(single_q=single_q):
                return False
        key = (int(t), None if q_idx is None else int(q_idx))
        if key in self._tile_pf_tokens:
            return True
        if self._is_rank_local_disk:
            self._tile_pf_tokens[key] = self._tile_prefetcher.submit_tile(
                key[0], q_idx=key[1],
            )
            return True
        off, sh, vsh = self._tile_slab_geom(
            key[0], key[1], face_layout=face_layout, single_q=single_q,
        )
        self._tile_pf_tokens[key] = self._tile_prefetcher.submit(off, sh, valid_shape=vsh)
        return True

    def open_batch_prefetcher(self, *, host_avail_bytes: float | None = None) -> bool:
        """Collectively prepare batch prefetching for Pass-2 ``accumulate=True``."""
        if self.placement != 'disk' or self._closed:
            return False
        if self._batch_prefetcher is not None:
            return True
        self.close_read_prefetcher()
        if self._is_rank_local_disk:
            self._wait_async(agree=True)
            self._batch_prefetcher = self._zspill
            self._batch_pf_tokens = {}
            return True
        from file_io.slab_io import SlabIO
        self._seal_disk_for_posix_probe()
        if host_avail_bytes is None:
            from common.gpu_utils import host_bytes_per_process
            avail = float(host_bytes_per_process(0.9))
        else:
            avail = float(host_avail_bytes)
        sio_r = SlabIO(self.path, mode='r', mesh=self.mesh)
        try:
            pf = sio_r.open_prefetch(
                'Z',
                partition_spec=P(None, None, _XY, None),
                shard_shape=(int(self.n_Gt), int(self.Q), int(self.b), int(self.g_tile)),
                dtype=np.complex128,
                max_inflight=1,
                io_threads=4,
                host_avail_bytes=avail,
            )
            if pf.is_contig:
                pf.detach_slab_io()
        finally:
            # Close read-only HDF5 handle BEFORE reopening SlabIO('a') so hdf5_owner
            # never sees concurrent read/write HDF5 handles; contig SlabPrefetcher uses
            # ONLY its own pure-POSIX O_RDONLY fd!
            sio_r.close()
        self._ensure_io('a')
        if not pf.is_contig:
            pf.close(suppress_error=True)
            return False
        pf.__enter__()
        self._batch_prefetcher = pf
        self._batch_pf_tokens = {}
        return True

    def close_batch_prefetcher(self, *, suppress_error: bool = False) -> None:
        """Drain & close the Pass-2 batch prefetcher."""
        pf = self._batch_prefetcher
        self._batch_prefetcher = None
        self._batch_pf_tokens.clear()
        if pf is not None and not self._is_rank_local_disk:
            pf.close(suppress_error=suppress_error)

    @contextlib.contextmanager
    def batch_prefetch_session(self, *, host_avail_bytes: float | None = None):
        """Scoped Pass-2 ``accumulate=True`` batch prefetcher with guaranteed cleanup."""
        active = self.open_batch_prefetcher(host_avail_bytes=host_avail_bytes)
        exc_seen = False
        try:
            yield active
        except BaseException:
            exc_seen = True
            raise
        finally:
            self.close_batch_prefetcher(suppress_error=exc_seen)

    def prefetch_batch(self, beta: int) -> bool:
        """Schedule background contiguous read/readahead of Pass-2 prior batch ``beta``."""
        if self.placement != 'disk' or self._batch_prefetcher is None or self._closed:
            return False
        beta_i = int(beta)
        if not (0 <= beta_i < self.n_batch):
            raise IndexError(f"ZStore batch beta={beta_i} out of range [0, {self.n_batch})")
        if self._is_rank_local_disk:
            self._zspill.prefetch_batch(beta_i)
            return True
        if beta_i in self._batch_pf_tokens:
            return True
        self._batch_pf_tokens[beta_i] = self._batch_prefetcher.submit(
            (0, 0, beta_i * self.b, 0),
            (self.n_Gt, self.Q, self.b, self.g_tile),
        )
        return True

    # -- write ------------------------------------------------------------
    def prepare_rows(self, rows: jax.Array, *, consume: bool = True):
        """GPU-tile ``(Q, b, n_Gt·g_tile)`` ahead of next-batch launch.

        - Host placement produces ``(n_Gt, Q, b, g_tile)`` (or pre-split strips).
        - Rank-local disk placement (Layout C) produces ``(Q, n_Gt, b, g_tile)``
          via a single 1<->2 swap (or ``<= 256 MiB`` pre-split strips along ``Q``
          or ``(Q, n_Gt)``) so both Pass 1/2 writes and 1-``q`` ``V_q`` reads are
          100% contiguous.

        Running this immediately after ``launch(beta)`` (with ``donate=consume``
        so peak HBM does not rise) queues the lightweight GPU transpose BEFORE
        ``launch(beta + 1)``, allowing ``write_batch(beta, tiled)`` to stream D2H
        with zero GPU kernels while ``launch(beta + 1)`` runs concurrently.
        """
        if (not self._uses_rank_local_slots) or getattr(rows, "ndim", 0) != 3:
            return rows
        from common.collectives import _double_buf_strip_cap, _pinned_burst_cap
        shard_elems = self.Q * self.c * self.n_Gt * self.g_tile
        shard_bytes = shard_elems * 16
        n_loc = max(1, len(self.mesh.local_devices))
        proc_cap_per_dev = max(16, _double_buf_strip_cap(_pinned_burst_cap()) // n_loc)
        strip_cap = max(16, min(self._stage_cap, proc_cap_per_dev))
        if self._is_rank_local_disk:
            if shard_bytes > strip_cap:
                max_elems = max(1, strip_cap // 16)
                q_elems = self.n_Gt * self.c * self.g_tile
                if q_elems <= max_elems and self.Q > 1:
                    q_step = max(1, min(self.Q, max_elems // max(1, q_elems)))
                    q_bounds = tuple(
                        (q0, min(self.Q, q0 + q_step))
                        for q0 in range(0, self.Q, q_step)
                    )
                    if 1 < len(q_bounds) <= 128:
                        return _tile_rows_qmajor_split_q(
                            self.mesh, self.Q, self.b, self.n_Gt, self.g_tile,
                            q_bounds, donate=bool(consume),
                        )(rows)
                atom_elems = self.c * self.g_tile
                if atom_elems <= max_elems and (self.Q * self.n_Gt) > 1:
                    gt_step = max(1, min(self.n_Gt, max_elems // max(1, atom_elems)))
                    gt_bounds = tuple(
                        (gt0, min(self.n_Gt, gt0 + gt_step))
                        for gt0 in range(0, self.n_Gt, gt_step)
                    )
                    if 1 < (self.Q * len(gt_bounds)) <= 128:
                        return _tile_rows_qmajor_split_gt(
                            self.mesh, self.Q, self.b, self.n_Gt, self.g_tile,
                            gt_bounds, donate=bool(consume),
                        )(rows)
            return _tile_rows_qmajor(
                self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=bool(consume),
            )(rows)
        if shard_bytes > strip_cap:
            max_elems = max(1, strip_cap // 16)
            gt_elems = self.Q * self.c * self.g_tile
            if gt_elems <= max_elems and self.n_Gt > 1:
                gt_step = max(1, min(self.n_Gt, max_elems // max(1, gt_elems)))
                bounds = tuple(
                    (gt0, min(self.n_Gt, gt0 + gt_step))
                    for gt0 in range(0, self.n_Gt, gt_step)
                )
                if 1 < len(bounds) <= 64:
                    return _tile_rows_split_gt(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile,
                        bounds, donate=bool(consume),
                    )(rows)
            cg_elems = self.c * self.g_tile
            if cg_elems <= max_elems and (self.n_Gt * self.Q) > 1:
                q_step = max(1, min(self.Q, max_elems // max(1, cg_elems)))
                q_bounds = tuple(
                    (q0, min(self.Q, q0 + q_step))
                    for q0 in range(0, self.Q, q_step)
                )
                if 1 < (self.n_Gt * len(q_bounds)) <= 64:
                    return _tile_rows_split_q(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile,
                        q_bounds, donate=bool(consume),
                    )(rows)
        return _tile_rows(
            self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=bool(consume),
        )(rows)

    def _write_rank_local_disk_strips(
        self,
        beta_i: int,
        strips_spec: list[tuple[jax.Array, int, tuple[int, ...]]],
        *,
        accumulate: bool,
        owned_strips: bool,
    ) -> None:
        """Double-buffered strip D2H (+ async POSIX pread/add for Pass 2) -> ``ZDiskSpill``."""
        from common.collectives import (
            _parallel_add_2d,
            _parallel_copy_2d,
            prefetch_small_shards_to_host_async,
        )

        zspill = self._zspill
        tok_cur = None
        try:
            if not accumulate:
                if strips_spec:
                    prefetch_small_shards_to_host_async(strips_spec[0][0])
                for idx_s, (st_arr, off_b, _sh) in enumerate(strips_spec):
                    if idx_s + 1 < len(strips_spec):
                        prefetch_small_shards_to_host_async(strips_spec[idx_s + 1][0])
                    for shard in st_arr.addressable_shards:
                        src_h = np.asarray(shard.data)
                        if (
                            getattr(shard.device, "platform", "cpu") != "cpu"
                            and src_h.dtype == np.complex128
                            and src_h.flags.c_contiguous
                            and src_h.flags.owndata
                        ):
                            dst_h = src_h
                        else:
                            dst_h = np.empty(src_h.shape, dtype=np.complex128, order="C")
                            if dst_h.size > 0:
                                _parallel_copy_2d(
                                    dst_h.reshape(-1, self.g_tile),
                                    src_h.reshape(-1, self.g_tile),
                                )
                        zspill.put_batch_strip_async(beta_i, shard.device, off_b, dst_h)
                    if owned_strips:
                        _safe_delete_array(st_arr)
                return

            # Pass 2 (accumulate=True): double-buffer pread(strip i+1) & D2H(strip i+1)
            # + rolling WILLNEED(strip i+2, <= 512 MiB) behind host _parallel_add_2d(i)
            # + async pwrite(i) (0 B extra GPU HBM).
            if strips_spec:
                prefetch_small_shards_to_host_async(strips_spec[0][0])
                tok_cur = zspill.submit_read_batch_strip(
                    beta_i, None, strips_spec[0][1], strips_spec[0][2],
                )
                if len(strips_spec) > 1:
                    s1_nb = int(math.prod(strips_spec[1][2])) * zspill.itemsize
                    zspill.advise_batch_strip_willneed(beta_i, strips_spec[1][1], s1_nb)
            for idx_s, (st_arr, off_b, _sh) in enumerate(strips_spec):
                if getattr(zspill, "_worker_err", None) is not None:
                    break
                tok_nxt = None
                if idx_s + 1 < len(strips_spec):
                    prefetch_small_shards_to_host_async(strips_spec[idx_s + 1][0])
                    tok_nxt = zspill.submit_read_batch_strip(
                        beta_i, None, strips_spec[idx_s + 1][1], strips_spec[idx_s + 1][2],
                    )
                if idx_s + 2 < len(strips_spec):
                    s2_nb = int(math.prod(strips_spec[idx_s + 2][2])) * zspill.itemsize
                    zspill.advise_batch_strip_willneed(beta_i, strips_spec[idx_s + 2][1], s2_nb)
                prev_map = zspill.finish_read_batch_strip(
                    tok_cur, agree=False, raise_err=False,
                )
                tok_cur = tok_nxt
                if getattr(zspill, "_worker_err", None) is not None:
                    # Abort cleanly without adding/writing uninitialized prev_buf garbage;
                    # sticky _worker_err is surfaced collectively via agree_io_error at sync().
                    break
                for shard in st_arr.addressable_shards:
                    inc_h = np.asarray(shard.data)
                    prev_buf = prev_map[shard.device]
                    if prev_buf.size > 0:
                        _parallel_add_2d(
                            prev_buf.reshape(-1, self.g_tile),
                            inc_h.reshape(-1, self.g_tile),
                        )
                    zspill.put_batch_strip_async(beta_i, shard.device, off_b, prev_buf)
                if owned_strips:
                    _safe_delete_array(st_arr)
        finally:
            if tok_cur is not None:
                zspill.finish_read_batch_strip(tok_cur, agree=False, raise_err=False)
            if owned_strips:
                for st_arr, _, _ in strips_spec:
                    _safe_delete_array(st_arr)

    def _write_rank_local_disk_stream_4d(
        self,
        beta_i: int,
        tiled_4d: jax.Array,
        *,
        accumulate: bool,
    ) -> None:
        """Bounded strip fallback for an un-split Layout-C 4D ``(Q, n_Gt, b, g_tile)`` array -> ``ZDiskSpill``."""
        from common.collectives import _parallel_add_2d, _strip_schedule

        zspill = self._zspill
        strip_cap = max(16, min(self._stage_cap, _DEFAULT_ZSTORE_ASYNC_STAGE_BYTES))
        max_elems = max(1, strip_cap // 16)
        q_elems = self.n_Gt * self.c * self.g_tile
        atom_elems = self.c * self.g_tile
        i0_zero = np.int32(0)

        def _commit_one(dev, off_b: int, arr: np.ndarray) -> None:
            if not accumulate:
                if (
                    getattr(dev, "platform", "cpu") != "cpu"
                    and arr.dtype == np.complex128
                    and arr.flags.c_contiguous
                    and arr.flags.owndata
                ):
                    zspill.put_batch_strip_async(beta_i, dev, off_b, arr)
                else:
                    zspill.put_batch_strip_async(
                        beta_i, dev, off_b, np.array(arr, dtype=np.complex128, copy=True, order="C"),
                    )
                return
            if getattr(zspill, "_worker_err", None) is not None:
                return
            tok = zspill.submit_read_batch_strip(beta_i, dev, off_b, arr.shape)
            prev = zspill.finish_read_batch_strip(tok, agree=False, raise_err=False)
            if getattr(zspill, "_worker_err", None) is not None:
                return
            if prev.size > 0:
                if prev.ndim >= 2:
                    _parallel_add_2d(prev.reshape(-1, prev.shape[-1]), arr.reshape(-1, arr.shape[-1]))
                else:
                    prev += arr
            zspill.put_batch_strip_async(beta_i, dev, off_b, prev)

        for shard in tiled_4d.addressable_shards:
            dev = shard.device
            data = shard.data
            is_jax = isinstance(data, jax.Array)
            if q_elems <= max_elems:
                q_step = max(1, min(self.Q, max_elems // max(1, q_elems)))
                slice_fn = _zstore_slice_4d_fn(q_step, self.n_Gt, self.c, self.g_tile) if is_jax else None
                for src_q0, keep_from, dst_q0 in _strip_schedule(self.Q, q_step):
                    if is_jax:
                        sub = slice_fn(data, np.int32(src_q0), i0_zero, i0_zero, i0_zero)
                        try:
                            arr = np.asarray(sub)
                        finally:
                            _safe_delete_array(sub)
                    else:
                        arr = np.asarray(data)[src_q0:src_q0 + q_step]
                    if keep_from > 0:
                        arr = arr[keep_from:]
                    _commit_one(dev, dst_q0 * zspill.q_slab_bytes, arr)
                continue
            if atom_elems <= max_elems:
                gt_step = max(1, min(self.n_Gt, max_elems // max(1, atom_elems)))
                gt_sched = _strip_schedule(self.n_Gt, gt_step)
                slice_fn = _zstore_slice_4d_fn(1, gt_step, self.c, self.g_tile) if is_jax else None
                for q0 in range(self.Q):
                    q0_i32 = np.int32(q0)
                    q_base = q0 * zspill.q_slab_bytes
                    for src_gt0, keep_from, dst_gt0 in gt_sched:
                        if is_jax:
                            sub = slice_fn(data, q0_i32, np.int32(src_gt0), i0_zero, i0_zero)
                            try:
                                arr = np.asarray(sub)[0]
                            finally:
                                _safe_delete_array(sub)
                        else:
                            arr = np.asarray(data)[q0, src_gt0:src_gt0 + gt_step]
                        if keep_from > 0:
                            arr = arr[keep_from:]
                        _commit_one(dev, q_base + dst_gt0 * zspill.atom_bytes, arr)
                continue
            g_step = max(1, min(self.g_tile, max_elems))
            c_step = max(1, min(self.c, max_elems // max(1, g_step)))
            c_sched = _strip_schedule(self.c, c_step)
            g_sched = _strip_schedule(self.g_tile, g_step)
            slice_fn = _zstore_slice_4d_fn(1, 1, c_step, g_step) if is_jax else None
            for q0 in range(self.Q):
                q0_i32 = np.int32(q0)
                q_base = q0 * zspill.q_slab_bytes
                for gt0 in range(self.n_Gt):
                    gt0_i32 = np.int32(gt0)
                    atom_base = q_base + gt0 * zspill.atom_bytes
                    for src_c0, keep_c, dst_c0 in c_sched:
                        c0_i32 = np.int32(src_c0)
                        for src_g0, keep_g, dst_g0 in g_sched:
                            if is_jax:
                                sub = slice_fn(data, q0_i32, gt0_i32, c0_i32, np.int32(src_g0))
                                try:
                                    arr = np.asarray(sub)[0, 0]
                                finally:
                                    _safe_delete_array(sub)
                            else:
                                arr = np.asarray(data)[
                                    q0, gt0, src_c0:src_c0 + c_step, src_g0:src_g0 + g_step
                                ]
                            if keep_c > 0 or keep_g > 0:
                                arr = arr[keep_c:, keep_g:]
                            cn, gn_g = int(arr.shape[0]), int(arr.shape[1])
                            if gn_g == self.g_tile and dst_g0 == 0:
                                off_b = atom_base + dst_c0 * self.g_tile * 16
                                _commit_one(dev, off_b, arr)
                            else:
                                for ic in range(cn):
                                    off_b = atom_base + ((dst_c0 + ic) * self.g_tile + dst_g0) * 16
                                    _commit_one(dev, off_b, arr[ic])

    def _write_batch_rank_local_disk(
        self,
        beta_i: int,
        rows,
        *,
        accumulate: bool,
        consume_rows: bool,
    ) -> None:
        """Write or accumulate one μ-batch into rank-local contiguous Layout-C :class:`ZDiskSpill`."""
        zspill = self._zspill
        prepared = rows
        created_here = False
        try:
            if not isinstance(rows, tuple) and getattr(rows, "ndim", 0) == 3:
                prepared = self.prepare_rows(rows, consume=consume_rows)
                created_here = True
            owned = bool(created_here or consume_rows)

            if isinstance(prepared, tuple):
                strips_spec: list[tuple[jax.Array, int, tuple[int, ...]]] = []
                if (
                    prepared
                    and sum(int(s.shape[0]) for s in prepared) == self.Q
                    and all(int(s.shape[1]) == self.n_Gt for s in prepared)
                ):
                    q0 = 0
                    for st_arr in prepared:
                        qn = int(st_arr.shape[0])
                        strips_spec.append(
                            (st_arr, q0 * zspill.q_slab_bytes, (qn, self.n_Gt, self.c, self.g_tile))
                        )
                        q0 += qn
                else:
                    q0 = 0
                    gt0 = 0
                    for st_arr in prepared:
                        gn = int(st_arr.shape[1])
                        off_b = q0 * zspill.q_slab_bytes + gt0 * zspill.atom_bytes
                        strips_spec.append(
                            (st_arr, off_b, (1, gn, self.c, self.g_tile))
                        )
                        gt0 += gn
                        if gt0 >= self.n_Gt:
                            gt0 = 0
                            q0 += 1
                self._write_rank_local_disk_strips(
                    beta_i, strips_spec, accumulate=accumulate, owned_strips=owned,
                )
            else:
                shard_elems = self.Q * self.n_Gt * self.c * self.g_tile
                n_loc = max(1, len(self.mesh.local_devices))
                strip_cap = max(16, min(self._stage_cap, _DEFAULT_ZSTORE_ASYNC_STAGE_BYTES))
                if n_loc * shard_elems * 16 <= strip_cap:
                    self._write_rank_local_disk_strips(
                        beta_i,
                        [(prepared, 0, (self.Q, self.n_Gt, self.c, self.g_tile))],
                        accumulate=accumulate,
                        owned_strips=owned,
                    )
                else:
                    self._write_rank_local_disk_stream_4d(
                        beta_i, prepared, accumulate=accumulate,
                    )
                    if owned:
                        _safe_delete_array(prepared)
        finally:
            if created_here or consume_rows:
                if isinstance(prepared, tuple):
                    for st_arr in prepared:
                        _safe_delete_array(st_arr)
                else:
                    _safe_delete_array(prepared)
            if consume_rows and prepared is not rows:
                if isinstance(rows, tuple):
                    for st_arr in rows:
                        _safe_delete_array(st_arr)
                else:
                    _safe_delete_array(rows)
        if accumulate:
            self.bytes_read += self.Q * self.b * self.n_Gt * self.g_tile * 16

    def write_batch(self, beta: int, rows: jax.Array, *,
                    accumulate: bool = False, consume_rows: bool = False) -> None:
        """``rows (Q, b, n_Gt·G_tile)`` (or pre-tiled ``(n_Gt, Q, b, G_tile)`` / strips) for batch ``beta``.

        When ``accumulate=True`` (Tier-3 multi-pass streaming), adds ``rows``
        into the existing batch slab in place (host ``+=`` or disk
        ``sync_writes -> read_slab/SlabPrefetcher -> add -> write_slab``).

        With ``async_write=True``, at most ONE batch is ever in flight on the
        dedicated writer thread, reusing ONE host staging buffer capped at
        ``<= async_stage_bytes <= 512 MiB``.  When ``consume_rows=True``,
        releases ``rows`` as soon as it is staged or committed.
        """
        self._wait_async(drain_zspill=False)
        t0 = time.perf_counter()
        beta_i = int(beta)
        acc_b = bool(accumulate)
        consume_b = bool(consume_rows)
        if self.placement == 'disk':
            self.close_read_prefetcher()
            if not acc_b:
                self.close_batch_prefetcher()
            if self._is_rank_local_disk:
                self._write_batch_rank_local_disk(
                    beta_i, rows, accumulate=acc_b, consume_rows=consume_b,
                )
                self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
                self.t_write += time.perf_counter() - t0
                return
            self._ensure_io('a')
        if self.placement == 'host':
            # Bomb #8 fix: transpose (Q, b, n_Gt*g_tile) -> (n_Gt, Q, b, g_tile) ON GPU
            # BEFORE D2H so host staging receives contiguous (n_Gt, Q, c, g_tile) blocks
            # with ZERO cache-thrashing CPU 4-D transpose!  Accept pre-tiled 4D arrays or
            # pre-split <=512 MiB strip tuples from prepare_rows() so lookahead loops
            # enqueue zero GPU kernels behind beta+1.
            if isinstance(rows, tuple):
                from common.collectives import (
                    _parallel_copy_2d,
                    prefetch_small_shards_to_host_async,
                )
                strips = rows
                try:
                    if strips:
                        prefetch_small_shards_to_host_async(strips[0])
                    if (
                        strips
                        and sum(int(s.shape[0]) for s in strips) == self.n_Gt
                        and all(int(s.shape[1]) == self.Q for s in strips)
                    ):
                        gt0 = 0
                        for idx_s, st_arr in enumerate(strips):
                            if idx_s + 1 < len(strips):
                                prefetch_small_shards_to_host_async(strips[idx_s + 1])
                            gn = int(st_arr.shape[0])
                            for shard in st_arr.addressable_shards:
                                arr = np.asarray(shard.data)
                                dst = self._host[shard.device.id]
                                if acc_b:
                                    dst[gt0:gt0 + gn, :, beta_i] += arr
                                elif arr.nbytes >= 32 * 1024 * 1024 and self.c > 1:
                                    for ig in range(gn):
                                        for iq in range(self.Q):
                                            _parallel_copy_2d(
                                                dst[gt0 + ig, iq, beta_i], arr[ig, iq]
                                            )
                                else:
                                    dst[gt0:gt0 + gn, :, beta_i] = arr
                            if consume_b:
                                _safe_delete_array(st_arr)
                            gt0 += gn
                    else:
                        gt0 = 0
                        q0 = 0
                        for idx_s, st_arr in enumerate(strips):
                            if idx_s + 1 < len(strips):
                                prefetch_small_shards_to_host_async(strips[idx_s + 1])
                            qn = int(st_arr.shape[1])
                            for shard in st_arr.addressable_shards:
                                arr = np.asarray(shard.data)[0]
                                dst = self._host[shard.device.id]
                                if acc_b:
                                    dst[gt0, q0:q0 + qn, beta_i] += arr
                                elif arr.nbytes >= 32 * 1024 * 1024 and self.c > 1:
                                    for iq in range(qn):
                                        _parallel_copy_2d(
                                            dst[gt0, q0 + iq, beta_i], arr[iq]
                                        )
                                else:
                                    dst[gt0, q0:q0 + qn, beta_i] = arr
                            if consume_b:
                                _safe_delete_array(st_arr)
                            q0 += qn
                            if q0 >= self.Q:
                                q0 = 0
                                gt0 += 1
                finally:
                    if consume_b:
                        for st_arr in strips:
                            _safe_delete_array(st_arr)
                self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
                self.t_write += time.perf_counter() - t0
                return
            from common.collectives import _parallel_copy_2d

            pre_tiled = getattr(rows, "ndim", 0) == 4
            tiled = None
            try:
                if pre_tiled:
                    tiled = rows
                else:
                    tiled = _tile_rows(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=consume_b,
                    )(rows)
                shards = list(tiled.addressable_shards)
                shard_elems = self.Q * self.c * self.n_Gt * self.g_tile
                total_local_bytes = len(shards) * shard_elems * 16
                if (not self.async_write_enabled) or not shards:
                    if total_local_bytes > self._stage_cap and shards:
                        for shard in shards:
                            self._commit_host_stream_shard_tiled(
                                shard.device.id, shard.data, beta_i, acc_b
                            )
                    else:
                        for shard in shards:
                            d = np.asarray(shard.data)
                            if acc_b:
                                self._host[shard.device.id][:, :, beta_i] += d
                            else:
                                self._host[shard.device.id][:, :, beta_i] = d
                elif total_local_bytes <= self._stage_cap:
                    buf = self._ensure_stage_buf(len(shards) * shard_elems).reshape(
                        len(shards), self.n_Gt, self.Q, self.c, self.g_tile
                    )
                    dev_ids = tuple(shard.device.id for shard in shards)
                    n_rows_2d = self.n_Gt * self.Q
                    for i_sh, shard in enumerate(shards):
                        _parallel_copy_2d(
                            buf[i_sh].reshape(n_rows_2d, -1),
                            np.asarray(shard.data).reshape(n_rows_2d, -1),
                        )
                    if not pre_tiled or consume_b:
                        _safe_delete_array(tiled)
                    tiled = None

                    def _host_staged_worker(_buf=buf, _dev_ids=dev_ids, _beta=beta_i, _acc=acc_b):
                        for i_sh, dev_id in enumerate(_dev_ids):
                            if _acc:
                                self._host[dev_id][:, :, _beta] += _buf[i_sh]
                            else:
                                self._host[dev_id][:, :, _beta] = _buf[i_sh]

                    self._pending_future = self._writer_exec.submit(_host_staged_worker)
                else:
                    # Batch exceeds _stage_cap (512 MiB): stream GPU-transposed strips on the
                    # calling thread so zstore-write never executes JAX ops concurrently.
                    for shard in shards:
                        self._commit_host_stream_shard_tiled(
                            shard.device.id, shard.data, beta_i, acc_b
                        )
            finally:
                if tiled is not None and (not pre_tiled or consume_b):
                    _safe_delete_array(tiled)
                if consume_b and not pre_tiled:
                    _safe_delete_array(rows)
        else:
            if acc_b:
                prev = None
                tiled = None
                try:
                    self._io.sync_writes()
                    if self._batch_prefetcher is not None:
                        tok = self._batch_pf_tokens.pop(beta_i, None)
                        if tok is None:
                            tok = self._batch_prefetcher.submit(
                                (0, 0, beta_i * self.b, 0),
                                (self.n_Gt, self.Q, self.b, self.g_tile),
                            )
                        prev = self._batch_prefetcher.get(tok)
                    else:
                        prev = self._io.read_slab(
                            'Z',
                            shape=(self.n_Gt, self.Q, self.b, self.g_tile),
                            offset=(0, 0, beta_i * self.b, 0),
                            mesh=self.mesh,
                            partition_spec=P(None, None, _XY, None),
                        )
                    tiled = _tile_rows_add(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile)(prev, rows)
                    prev = None  # donated to _tile_rows_add
                    self.bytes_read += self.Q * self.b * self.n_Gt * self.g_tile * 16
                    self._io.write_slab('Z', tiled, offset=(0, 0, beta_i * self.b, 0))
                    jax.block_until_ready(tiled)
                    if self._batch_prefetcher is not None:
                        # Flush main-thread MPI-IO write before caller schedules next POSIX batch read.
                        self._io.sync_writes()
                finally:
                    _safe_delete_array(prev)
                    _safe_delete_array(tiled)
                    if consume_b:
                        _safe_delete_array(rows)
            elif self._is_ffi_disk:
                # _FfiBackend owns its own async _dispatcher thread: run _tile_rows and
                # write_slab on the calling thread in deterministic cross-rank order to
                # eliminate AB-BA NCCL/MPI-IO races, keeping tiled alive until _wait_async.
                tiled = None
                try:
                    tiled = _tile_rows(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=consume_b,
                    )(rows)
                    if consume_b and tiled is not rows and not rows.is_deleted():
                        jax.block_until_ready(tiled)
                        _safe_delete_array(rows)
                    self._io.write_slab('Z', tiled, offset=(0, 0, beta_i * self.b, 0))
                    if not self.async_write_enabled:
                        self._io.sync_writes()
                        _safe_delete_array(tiled)
                        tiled = None
                    else:
                        self._prev_ffi_tiled = tiled
                        tiled = None
                finally:
                    if tiled is not None:
                        _safe_delete_array(tiled)
                    if consume_b:
                        _safe_delete_array(rows)
            else:
                # Serial CPU SlabIO fallback: ALWAYS write synchronously on the main thread
                # (ZERO off-thread SlabIO.write_slab calls!).
                tiled = None
                try:
                    tiled = _tile_rows(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=consume_b,
                    )(rows)
                    if consume_b and tiled is not rows and not rows.is_deleted():
                        jax.block_until_ready(tiled)
                        _safe_delete_array(rows)
                    if not self.async_write_enabled:
                        self._io.write_slab('Z', tiled, offset=(0, 0, beta_i * self.b, 0))
                        jax.block_until_ready(tiled)
                    else:
                        uniq_shards = []
                        seen_mu = set()
                        for shard in tiled.addressable_shards:
                            mu0 = int(shard.index[2].start or 0)
                            if mu0 in seen_mu:
                                continue
                            seen_mu.add(mu0)
                            uniq_shards.append((mu0, shard))
                        shard_elems = self.Q * self.c * self.n_Gt * self.g_tile
                        total_local_bytes = len(uniq_shards) * shard_elems * 16
                        if not uniq_shards:
                            pass
                        elif total_local_bytes <= self._stage_cap:
                            base_off = beta_i * self.b
                            for mu0, shard in uniq_shards:
                                self._io.write_slab(
                                    'Z', np.asarray(shard.data),
                                    offset=(0, 0, base_off + mu0, 0),
                                )
                        else:
                            for mu0, shard in uniq_shards:
                                self._commit_serial_disk_shard(mu0, shard.data, beta_i)
                finally:
                    if tiled is not None:
                        _safe_delete_array(tiled)
                    if consume_b:
                        _safe_delete_array(rows)
        self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
        self.t_write += time.perf_counter() - t0

    def sync(self) -> None:
        """Drain this store's queued (asynchronous) writes.

        Two PHDF5 stores writing at once put two SlabIO worker threads'
        collective MPI-IO on the wire together, in an order no rank agrees on;
        a multi-channel fit drains each store before the next one writes.
        """
        self._wait_async(agree=True)
        if (not self._is_rank_local_disk) and self.placement == 'disk' and self._io is not None:
            self._io.sync_writes()

    # -- read -------------------------------------------------------------
    def read_tile(self, t: int, *, q_idx: int | None = None) -> jax.Array:
        """G tile ``t``, q-local or directly on the face (``self._read_layout``).

        When ``q_idx`` is provided, reads only the single ``q`` row
        ``q_idx`` (shape ``(1, mu_pad, g_tile)`` in face layout or
        ``(P, mu_pad, g_tile)`` in q-local layout).
        """
        self._wait_async(drain_zspill=False)
        t0 = time.perf_counter()
        t = int(t)
        single_q = q_idx is not None
        if single_q:
            q_i = int(q_idx)
            if not (0 <= q_i < self.Q):
                raise IndexError(f"ZStore.read_tile: q_idx={q_i} out of range [0, {self.Q})")
        move, pack, _tile, _peak = _read_programs(self, single_q=single_q)
        face_layout = getattr(self, '_read_layout', 'q') == 'face'
        q_count = 1 if single_q else self.Q
        if self._is_rank_local_disk:
            nc = self.n_batch * self.c
            pf = self._tile_prefetcher
            if pf is not None and self._tile_pf_mode_key == (face_layout, single_q):
                key = (t, q_i if single_q else None)
                tok = self._tile_pf_tokens.pop(key, None)
                if tok is None:
                    tok = pf.submit_tile(key[0], q_idx=key[1])
                tiles_raw = pf.get_tile(tok, agree=True)
                self._posix_tiles_read += 1
            else:
                tiles_raw = self._zspill.read_tile_host(
                    t, q_idx=(q_i if single_q else None), agree=True,
                )
                self._slabio_tiles_read += 1
            tiles_loc = {
                dev: tiles_raw[dev].reshape(q_count, nc, self.g_tile)
                for dev in self.mesh.local_devices
            }
            local = _host_tile_to_device(
                self.mesh, P(None, _XY, None), (q_count, self.P * nc, self.g_tile),
                tiles_loc)
            out = move(local)
            del local
        elif self.placement == 'disk':
            pf = self._tile_prefetcher
            if pf is not None and self._tile_pf_mode_key == (face_layout, single_q):
                key = (t, q_i if single_q else None)
                tok = self._tile_pf_tokens.pop(key, None)
                if tok is None:
                    off, sh, vsh = self._tile_slab_geom(
                        key[0], key[1], face_layout=face_layout, single_q=single_q,
                    )
                    tok = pf.submit(off, sh, valid_shape=vsh)
                raw = pf.get(tok)
                self._posix_tiles_read += 1
            else:
                self._ensure_io('r')
                self._io.sync_writes()
                if face_layout:
                    raw = self._io.read_slab(
                        'Z', shape=(1, q_count, self.n_batch * self.b, self.g_tile),
                        offset=(t, q_i if single_q else 0, 0, 0), mesh=self.mesh,
                        partition_spec=P(None, None, _XY, None))
                elif single_q:
                    raw = self._io.read_slab(
                        'Z', shape=(1, self.P, self.n_batch * self.b, self.g_tile),
                        offset=(t, q_i, 0, 0),
                        valid_shape=(1, 1, self.n_batch * self.b, self.g_tile),
                        mesh=self.mesh,
                        partition_spec=P(None, _XY, None, None))
                else:
                    raw = self._io.read_slab(
                        'Z', shape=(1, self.Q_pad, self.n_batch * self.b, self.g_tile),
                        offset=(t, 0, 0, 0), mesh=self.mesh,
                        partition_spec=P(None, _XY, None, None))
                self._slabio_tiles_read += 1
            out = move(raw)
            del raw
        else:
            nc = self.n_batch * self.c
            if single_q:
                tiles_loc = {
                    dev: self._host[dev.id][t, q_i:q_i + 1].reshape(1, nc, self.g_tile)
                    for dev in self.mesh.local_devices
                }
            else:
                tiles_loc = {
                    dev: self._host[dev.id][t].reshape(self.Q, nc, self.g_tile)
                    for dev in self.mesh.local_devices
                }
            local = _host_tile_to_device(
                self.mesh, P(None, _XY, None), (q_count, self.P * nc, self.g_tile),
                tiles_loc)
            out = move(local)
            del local
        # Store slot order → packed centroid order (a prefix for contiguous
        # batches, a gather for orbit batches).
        from common.collectives import device_put_process_local_cached
        src_pfs = (self._face_host_pfs if (face_layout and self._uses_rank_local_slots)
                   else self._pfs)
        pfs = device_put_process_local_cached(src_pfs, NamedSharding(self.mesh, P()))
        out = pack(out, pfs)
        # Not blocked: the caller prefetches tile t+1 behind tile t's work.
        self.bytes_read += q_count * self.mu_pad * self.g_tile * 16
        self.t_read += time.perf_counter() - t0
        return out

    def close(self, *, collective: bool = True, suppress_error: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        write_err = None
        try:
            self._wait_async(drain_zspill=False)
        except BaseException as exc:
            write_err = exc
        finally:
            try:
                self.close_read_prefetcher(suppress_error=True)
            finally:
                self.close_batch_prefetcher(suppress_error=True)
            if self._exec_finalizer is not None:
                self._exec_finalizer.detach()
                self._exec_finalizer = None
            if self._is_rank_local_disk:
                zspill = self._zspill
                self._zspill = None
                # ZDiskSpill owns the write lane and shuts it down in zspill.close().
                self._writer_exec = None
                try:
                    if zspill is not None:
                        already_agreed = bool(
                            getattr(zspill, "_agreed_err_surfaced", False)
                            or getattr(zspill, "_err_surfaced", False)
                        )
                        if write_err is not None and not already_agreed:
                            zspill._scratch.record_err(write_err)
                        use_agree = bool(collective and not suppress_error and not already_agreed)
                        zspill.close(
                            suppress_error=bool(
                                suppress_error or already_agreed or (write_err is not None and not use_agree)
                            ),
                            agree=use_agree,
                        )
                except BaseException as exc:
                    if write_err is None:
                        write_err = exc
                finally:
                    self._stage_buf = None
            else:
                if self._writer_exec is not None:
                    self._writer_exec.shutdown(wait=True)
                    self._writer_exec = None
                self._stage_buf = None
                if self.placement == 'host':
                    self._host.clear()
                else:
                    if self._io is not None:
                        io = self._io
                        self._io = None
                        abort_err = write_err
                        if abort_err is None and (suppress_error or not collective):
                            abort_err = RuntimeError("ZStore aborted before close")
                        if abort_err is not None:
                            io._context_error = abort_err
                            if getattr(io, "_backend", None) is not None:
                                io._backend._context_error = abort_err
                        try:
                            io.close()
                        except BaseException as exc:
                            if write_err is None:
                                write_err = exc
                    elif collective:
                        from common.collectives import agree_io_error, barrier

                        try:
                            agree_io_error(
                                write_err,
                                path=str(self.path or "zstore"),
                                stage="zstore.close",
                            )
                        except BaseException as exc:  # noqa: BLE001
                            if write_err is None:
                                write_err = exc
                        else:
                            barrier("zstore_posix_close_unlink")
                    if jax.process_index() == 0:
                        try:
                            os.unlink(self.path)
                        except OSError:
                            pass
        if write_err is not None and not suppress_error:
            raise write_err

    def receipt(self) -> str:
        pl = (f"{self.placement}({self._disk_backend})"
              if self.placement == 'disk' else self.placement)
        return (f"  Z store: placement={pl}, μ-owned rows, "
                f"(Q={self.Q}, μ={self.mu_pad}, "
                f"N_G={self.n_G}) as {self.n_Gt} tiles x {self.g_tile}, "
                f"{self.n_batch} batches of {self.b}; written "
                f"{self.bytes_written / 1e9:.2f} GB in {self.t_write:.2f} s, "
                f"read {self.bytes_read / 1e9:.2f} GB in {self.t_read:.2f} s "
                f"(global volumes)")


@lru_cache(maxsize=64)
def _zstore_slice_4d_fn(s0: int, s1: int, s2: int, s3: int):
    """Cached 4-D ``jax.lax.dynamic_slice`` kernel (1 compile per constant strip shape)."""
    sizes = (int(s0), int(s1), int(s2), int(s3))

    @jax.jit
    def _fn(arr, i0, i1, i2, i3):
        return jax.lax.dynamic_slice(arr, (i0, i1, i2, i3), sizes)

    return _fn


def _tile_rows_program(
    mesh, Q, b, n_Gt, g_tile, *, q_major: bool,
    split_axis0=None, split_axis1=None, donate: bool = False,
):
    """Unified cached transpose (+ optional axis-0/axis-1 strip split) kernel for ZStore."""
    q_maj = bool(q_major)
    donate_b = bool(donate)
    b0_t = None if split_axis0 is None else tuple((int(s0), int(s1)) for s0, s1 in split_axis0)
    b1_t = None if split_axis1 is None else tuple((int(s0), int(s1)) for s0, s1 in split_axis1)
    key = ('tile_rows_prog', _mesh_id(mesh), int(Q), int(b), int(n_Gt), int(g_tile),
           q_maj, b0_t, b1_t, donate_b)
    fn = _kernel_cache.get(key)
    if fn is None:
        perm = (0, 2, 1, 3) if q_maj else (2, 0, 1, 3)
        outer_n = int(Q) if q_maj else int(n_Gt)
        strip_spec = P(None, None, _XY, None)
        if b0_t is not None:
            out_specs = tuple(strip_spec for _ in b0_t)
        elif b1_t is not None:
            out_specs = tuple(strip_spec for _ in range(outer_n * len(b1_t)))
        else:
            out_specs = strip_spec

        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=out_specs, check_vma=False)
        def _f(r):
            q, c, _ = r.shape
            tiled = jnp.transpose(r.reshape(q, c, n_Gt, g_tile), perm)
            if b0_t is not None:
                return tuple(tiled[s0:s1] for s0, s1 in b0_t)
            if b1_t is not None:
                return tuple(
                    tiled[i0:i0 + 1, s0:s1]
                    for i0 in range(outer_n)
                    for s0, s1 in b1_t
                )
            return tiled

        fn = jax.jit(_f, donate_argnums=(0,)) if donate_b else jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _tile_rows_split_gt(mesh, Q, b, n_Gt, g_tile, bounds, *, donate: bool = False):
    """Fused GPU transpose + split along ``n_Gt`` into ``<= 512 MiB`` strips (donating ``rows``)."""
    return _tile_rows_program(
        mesh, Q, b, n_Gt, g_tile, q_major=False, split_axis0=bounds, donate=donate)


def _tile_rows_split_q(mesh, Q, b, n_Gt, g_tile, q_bounds, *, donate: bool = False):
    """Fused GPU transpose + split along ``(n_Gt, Q)`` into ``<= 512 MiB`` strips (donating ``rows``)."""
    return _tile_rows_program(
        mesh, Q, b, n_Gt, g_tile, q_major=False, split_axis1=q_bounds, donate=donate)


def _tile_rows_qmajor(mesh, Q, b, n_Gt, g_tile, *, donate: bool = False):
    """Layout-C 1<->2 swap: ``(Q, b, n_Gt·G_tile)`` μ-sharded → ``(Q, n_Gt, b, G_tile)``."""
    return _tile_rows_program(mesh, Q, b, n_Gt, g_tile, q_major=True, donate=donate)


def _tile_rows_qmajor_split_q(mesh, Q, b, n_Gt, g_tile, q_bounds, *, donate: bool = False):
    """Fused Layout-C GPU 1<->2 swap + split along ``Q`` into ``<= 256 MiB`` strips."""
    return _tile_rows_program(
        mesh, Q, b, n_Gt, g_tile, q_major=True, split_axis0=q_bounds, donate=donate)


def _tile_rows_qmajor_split_gt(mesh, Q, b, n_Gt, g_tile, gt_bounds, *, donate: bool = False):
    """Fused Layout-C GPU 1<->2 swap + split along ``(Q, n_Gt)`` into ``<= 256 MiB`` strips."""
    return _tile_rows_program(
        mesh, Q, b, n_Gt, g_tile, q_major=True, split_axis1=gt_bounds, donate=donate)


def _tile_rows(mesh, Q, b, n_Gt, g_tile, *, donate: bool = False):
    """``(Q, b, n_Gt·G_tile)`` μ-sharded → ``(n_Gt, Q, b, G_tile)`` μ-sharded (local)."""
    return _tile_rows_program(mesh, Q, b, n_Gt, g_tile, q_major=False, donate=donate)


def _tile_rows_add(mesh, Q, b, n_Gt, g_tile):
    """Add ``rows (Q, b, n_Gt·G_tile)`` into ``prev (n_Gt, Q, b, G_tile)`` in place (donated)."""
    key = ('tile_rows_add', _mesh_id(mesh), Q, b, n_Gt, g_tile)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh,
                 in_specs=(P(None, None, _XY, None), P(None, _XY, None)),
                 out_specs=P(None, None, _XY, None), check_vma=False)
        def _f(prev, r):
            q, c, _ = r.shape
            return prev + jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (2, 0, 1, 3))
        fn = jax.jit(_f, donate_argnums=(0,))
        _kernel_cache[key] = fn
    return fn


def _concat_q_mush(mesh, Q):
    """Concatenate ``Q`` single-q ``(1, mu, n)`` shell tiles at ``P(None, ('x','y'), None)``."""
    key = ('concat_q_mush', _mesh_id(mesh), int(Q))
    fn = _kernel_cache.get(key)
    if fn is None:
        sh = NamedSharding(mesh, P(None, _XY, None))

        @partial(jax.jit, out_shardings=sh)
        def _cat(xs):
            return jnp.concatenate(xs, axis=0)

        fn = _cat
        _kernel_cache[key] = fn
    return fn


def _rows_to_q_local(mesh, P_, n_batch, c, mu_pad, q_axis):
    """Rank-local rows ``(Q, P·n_batch·c, g)`` (μ in rank-major order) → q-local."""
    key = ('rows_to_q_local', _mesh_id(mesh), P_, n_batch, c, mu_pad, q_axis)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=P(_XY, None, None), check_vma=False)
        def _f(x):                                        # (Q, n_batch·c, g)
            x = pad_to_axis(x, q_axis, axis=0)
            x = jax.lax.all_to_all(x, _XY, split_axis=0, concat_axis=1,
                                   tiled=True)            # (Q_pad/P, P·n_b·c, g)
            return _reorder_rank_major(x, P_, n_batch, c, mu_pad, axis=1)
        fn = jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _disk_tile(mesh, mu_pad):
    key = ('disk_tile', _mesh_id(mesh), mu_pad)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None, None),),
                 out_specs=P(_XY, None, None), check_vma=False)
        def _f(raw):
            return jax.lax.slice_in_dim(raw[0], 0, mu_pad, axis=1)
        fn = jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _rows_to_face_slots(mesh, Q, slots, g_tile, *, from_disk: bool):
    """μ-sharded ``(Q, slots, g_tile)`` at ``P(None, _XY, None)`` → ``P(None, 'x', 'y')``
    in ONE ``'y'`` all-to-all (strictly ``O(1/P)`` per rank for every ``Q`` including ``Q = 1``)."""
    key = ('rows_to_face_slots', _mesh_id(mesh), int(Q), int(slots), int(g_tile), bool(from_disk))
    fn = _kernel_cache.get(key)
    if fn is None:
        py = int(mesh.shape['y'])
        in_spec = P(None, None, _XY, None) if from_disk else P(None, _XY, None)

        @partial(shard_map, mesh=mesh, in_specs=(in_spec,),
                 out_specs=P(None, 'x', 'y'), check_vma=False)
        def _f(x):
            if from_disk:
                x = x[0]                                    # (Q, slots/P, g_tile)
            if py == 1:
                return x
            return jax.lax.all_to_all(x, 'y', split_axis=2, concat_axis=1, tiled=True)
        fn = jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _face_slots_to_packed(mesh, Q, slots, mu_pad, g_tile, *, x_local: bool = False):
    """Permute/crop ``(Q, slots, g_tile)`` → ``(Q, mu_pad, g_tile)`` on ``P(None, 'x', 'y')``.

    When ``x_local=True`` (the standard case for x-aligned host ``ZStore``
    orbit batches), every active centroid in x-shard ``rx`` already sits in
    that x-shard's local slot range, so the gather is 100% rank-local with
    zero ``'x'`` all-to-alls.  Otherwise falls back to the general ``O(1/P)``
    two-``'x'``-all-to-all permute.
    """
    x_local = bool(x_local)
    key = ('face_slots_to_packed', _mesh_id(mesh), int(Q), int(slots), int(mu_pad),
           int(g_tile), x_local)
    fn = _kernel_cache.get(key)
    if fn is None:
        px, py = int(mesh.shape['x']), int(mesh.shape['y'])
        m_y = int(g_tile) // py
        M = int(Q) * m_y
        M_pad = -(-M // px) * px
        slots_x = int(slots) // px
        mu_x = int(mu_pad) // px
        spec = P(None, 'x', 'y')

        @partial(shard_map, mesh=mesh, in_specs=(spec, P()),
                 out_specs=spec, check_vma=False)
        def _g(x, pfs):                                     # x: (Q, slots/px, g_tile/py)
            if px == 1:
                y = jnp.take(x, jnp.clip(pfs, 0, None), axis=1)
                return jnp.where((pfs >= 0)[None, :, None], y, 0)
            if x_local:
                rx = jax.lax.axis_index('x')
                loc_pfs = jax.lax.dynamic_slice_in_dim(pfs, rx * mu_x, mu_x, axis=0)
                loc_idx = loc_pfs - rx * slots_x
                y = jnp.take(x, jnp.clip(loc_idx, 0, slots_x - 1), axis=1)
                return jnp.where((loc_pfs >= 0)[None, :, None], y, 0)
            flat = jnp.moveaxis(x, 1, 0).reshape(slots_x, M)
            if M_pad > M:
                flat = jnp.pad(flat, ((0, 0), (0, M_pad - M)))
            flat = jax.lax.all_to_all(flat, 'x', split_axis=1, concat_axis=0, tiled=True)
            gathered = jnp.take(flat, jnp.clip(pfs, 0, None), axis=0)
            gathered = jnp.where((pfs >= 0)[:, None], gathered, 0)
            out = jax.lax.all_to_all(gathered, 'x', split_axis=0, concat_axis=1, tiled=True)
            if M_pad > M:
                out = out[:, :M]
            return jnp.moveaxis(out.reshape(mu_x, int(Q), m_y), 0, 1)
        fn = jax.jit(_g)
        _kernel_cache[key] = fn
    return fn



def _host_tile_to_device(mesh, spec, shape, local_tiles):
    """This process's host tiles → one sharded array, through the collectives service.

    ``common.collectives.restore_from_host`` is the one place this process
    places host shards on its own devices (no cross-process traffic).
    """
    from common.collectives import HostSpill, restore_from_host
    return restore_from_host(HostSpill(
        shape=tuple(int(v) for v in shape),
        sharding=NamedSharding(mesh, spec),
        shards=[(dev, np.ascontiguousarray(a)) for dev, a in local_tiles.items()]))


def _slots_to_packed(mesh):
    """Store slot order → packed centroid order on the (unsharded) μ axis."""
    key = ('slots_to_packed', _mesh_id(mesh))
    fn = _kernel_cache.get(key)
    if fn is None:
        spec = P(_XY, None, None)

        @partial(shard_map, mesh=mesh, in_specs=(spec, P()), out_specs=spec,
                 check_vma=False)
        def _g(x, pfs):
            # -1: a layout pad centroid, in no batch; its Z row is exactly zero.
            y = jnp.take(x, jnp.clip(pfs, 0, None), axis=1)
            live = (pfs >= 0)[None, :, None]
            return jnp.where(live, y, 0)
        fn = jax.jit(_g)
        _kernel_cache[key] = fn
    return fn
