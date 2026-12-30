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
from functools import lru_cache, partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.log import get_logger
from file_io._collective_io_guard import CollectiveIOGuard
from file_io._rank_local_scratch import SerialLane, _get_shared_io_pool
from runtime.padding import pad_to_axis, padded_axis
from runtime.tiles import (
    CPU_SCAN_CHUNK_BYTES,
    PJRT_DOUBLE_BUF_BYTES,
    PJRT_H2D_CHUNK_BYTES,
)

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
_ZERO_TILE_BYTES = CPU_SCAN_CHUNK_BYTES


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

    Both host and rank-local disk placements upload rank-local μ-owned tiles
    preserving ``n_batch*b`` slots until the final packed gather.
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
    x_local = False
    if layout == 'face':
        x_local = _is_x_local_pfs(st._face_host_pfs, int(st.mesh.shape['x']), slots)
    key = ('store_read', _mesh_id(st.mesh), layout, q_eff, q_pad_eff,
           slots, st.mu_pad, st.g_tile, x_local, single_q)
    if key not in _kernel_cache:
        pfs = jax.ShapeDtypeStruct((st.mu_pad,), jnp.int32,
                                   sharding=NamedSharding(st.mesh, P()))
        raw = _shape(st.mesh, P(None, _XY, None), (q_eff, slots, st.g_tile))
        if layout == 'face':
            move = _rows_to_face_slots(st.mesh, q_eff, slots, st.g_tile)
            first, moved = _compile_phase(move, raw)
            second, tile = _compile_phase(
                _face_slots_to_packed(st.mesh, q_eff, slots, st.mu_pad, st.g_tile,
                                      x_local=x_local),
                moved, pfs)
        else:
            move = _rows_to_q_local(st.mesh, st.P, st.n_batch, st.c, slots, q_ax_eff)
            first, moved = _compile_phase(move, raw)
            second, tile = _compile_phase(_slots_to_packed(st.mesh), moved, pfs)
        peak = max(_local_bytes(raw) + _new_bytes(first),
                   _local_bytes(raw) + _local_bytes(moved) + _local_bytes(pfs) + _new_bytes(second))
        _kernel_cache[key] = first, second, tile, peak
    return _kernel_cache[key]



_DEFAULT_ZSTORE_ASYNC_STAGE_BYTES = PJRT_DOUBLE_BUF_BYTES
_MAX_ZSTORE_ASYNC_STAGE_BYTES = PJRT_H2D_CHUNK_BYTES


def _safe_delete_array(arr) -> None:
    """Release a device ``jax.Array`` if it is still live."""
    if isinstance(arr, jax.Array) and hasattr(arr, "delete") and not arr.is_deleted():
        arr.delete()


class ZStore(CollectiveIOGuard):
    """Write-once ``Z_q(μ, G)``; the GPU holds only the batch being written.

    Tile-major: G is cut into ``n_Gt`` tiles of ``G_tile`` slots, so a batch
    write and a G-tile read are both a few large contiguous blocks (the
    owner's ``(q_tile, μ_batch, G_tile)`` chunking; SlabIO datasets are
    contiguous, so the tiling lives in the dataset shape).  One resource,
    placed by the memory planner:

    * ``'disk'``: rank-local contiguous binary spill (:class:`file_io.slab_io.ZDiskSpill`,
      one file per local device in Layout-C ``(n_batch, Q, n_Gt, c, G_tile)`` order).
    * ``'host'``: one exact-bytes numpy block ``(n_Gt, Q, n_batch, c,
      G_tile)`` per local device: each rank keeps the rows it computed, and
      a G tile is one contiguous read.

    Rows are μ-owned (rank p owns batch slots ``p·c + [0, c)``, ``c = b/P``),
    as route G produces them.

    After the V pass a host store holds the solved ζ in place of Z
    (:class:`TileSink`, :meth:`hold_packed_rows`): the file is written from it
    and later stages read it.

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
        only ``'rank_local'`` (default, :class:`file_io.slab_io.ZDiskSpill`:
        one rank-local contiguous binary file per MPI rank with batch-major
        layout and async Pass-2 host strip RMW) is supported.  The legacy
        ``'phdf5'`` backend has been removed and raises :class:`ValueError`.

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
        if self._disk_backend != "rank_local":
            if self._disk_backend == "phdf5":
                raise ValueError(
                    "ZStore: disk_backend='phdf5' has been removed; "
                    "use disk_backend='rank_local' (the default)"
                )
            raise ValueError(
                f"ZStore: unknown disk_backend {disk_backend!r} "
                "(expected 'rank_local')"
            )
        self._async_write = (str(placement) == "disk") if async_write is None else bool(async_write)
        self._pending_future = None
        self._stage_buf: np.ndarray | None = None
        self._init_io_guard(
            io_path=str(scratch_path or "zstore"),
            io_stage_prefix="zstore",
            collective_close=True,
        )
        self.g_tile = g_axis.divisor
        self.n_Gt = g_axis.carrier // g_axis.divisor
        self.n_batch = (-(-self.mu_pad // self.b) if n_batch is None
                        else int(n_batch))
        self.Q_pad = q_axis.carrier
        self.placement = str(placement)
        self._is_rank_local_disk = (self.placement == 'disk')
        self._zspill = None
        self._set_slots(np.arange(self.mu_pad, dtype=np.int32) if packed_from_slot is None
                        else packed_from_slot)
        self._read_layout = 'q'
        self.bytes_written = 0
        self.bytes_read = 0
        self.t_write = 0.0
        self.t_read = 0.0
        self._io = None
        self._tile_prefetcher = None
        self._tile_pf_mode_key: tuple[bool, bool] | None = None
        self._tile_pf_tokens: dict[tuple[int, int | None], object] = {}
        self._tile_prefetcher_probed: tuple[bool, bool] | None = None
        self._batch_prefetcher = None
        self._posix_tiles_read: int = 0
        self._slabio_tiles_read: int = 0
        self._writer_exec: SerialLane | None = None
        if self.placement == 'host':
            if self._async_write:
                self._writer_exec = SerialLane(_get_shared_io_pool)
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
            self._io_path = self.path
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
                mesh=mesh,
            )
            self._io_path = self._zspill._scratch.agree_key
            if self._async_write:
                self._writer_exec = self._zspill._ensure_write_exec()
        else:
            raise ValueError(f"ZStore: unknown placement {placement!r}")

    def _set_slots(self, packed_from_slot) -> None:
        """The store's μ axis is batch-slot order (β·b + j); readers gather the packed carrier
        from it (contiguous batches make this a prefix; -1: a pad centroid, read as zero)."""
        pfs = np.asarray(packed_from_slot, dtype=np.int32)
        if pfs.shape != (self.mu_pad,):
            raise ValueError(f"ZStore: packed_from_slot has shape {pfs.shape}")
        self._pfs = pfs
        # Rank-major source index for direct O(1/P) host->face reads without q-local funnel.
        nc = self.n_batch * self.c
        self._face_host_pfs = np.where(
            pfs >= 0,
            ((pfs // self.c) % self.P) * nc + (pfs // self.b) * self.c + (pfs % self.c),
            -1).astype(np.int32)

    # -- the solved tiles (host placement) ----------------------------------
    def hold_packed_rows(self) -> None:
        """The tiles now hold rows in the packed order, device p the centroids ``[p·m, (p+1)·m)``,
        ``m = μ/P`` (:class:`TileSink` put them there); readers find them by this table."""
        i, m = np.arange(self.mu_pad, dtype=np.int64), self.mu_pad // self.P
        j = i % m
        self._set_slots((j // self.c) * self.b + (i // m) * self.c + j % self.c)

    def rows_copy(self, *, into_store: bool):
        """``copy((device id, q, j), r0, r1, rows)``: whole rows ``(r1 - r0, n_g)`` against the G tiles
        for that device's rows ``j + r0 .. j + r1``; NumPy only, safe on any thread."""
        def copy(tag, r0, r1, rows):
            dev_id, q, j = tag
            for t in range(-(-int(rows.shape[1]) // self.g_tile)):
                part = rows[:, t * self.g_tile:(t + 1) * self.g_tile]
                tile = self._host[dev_id][t, q].reshape(-1, self.g_tile)[j + r0:j + r1, :part.shape[1]]
                if into_store:
                    tile[...] = part
                else:
                    part[...] = tile
        return copy

    def rows_fetch(self, q: int):
        """The ``fetch`` of :func:`read_rows` for one q of the solved store."""
        from common.host_spill import _host_copy_workers, _host_pool_map, _row_ranges
        copy = self.rows_copy(into_store=False)

        def fetch(first, m, bufs):
            return lambda: _host_pool_map(
                lambda it: copy((it[0], int(q), first), *it[1], bufs[it[0]][slice(*it[1])]),
                [(dev_id, ab) for dev_id in bufs for ab in _row_ranges(m, _host_copy_workers())])
        return fetch

    def random_row(self, q: int) -> np.ndarray:
        """One combination with random signs of the rows of ``q`` this process holds, ``(n_G,)``."""
        from common.host_spill import _host_pool_map
        self._wait_async(drain_zspill=False)
        nc, out = self.n_batch * self.c, np.zeros((self.n_Gt, self.g_tile), np.complex128)
        owner = NamedSharding(self.mesh, P(_XY)).devices_indices_map((self.P,))
        for dev in self.mesh.local_devices:
            tiles, p = self._host[dev.id], int(owner[dev][0].start or 0)
            mine = self._face_host_pfs[self._face_host_pfs // nc == p] % nc     # rows a centroid has
            signs = np.zeros(nc)
            signs[mine] = np.random.default_rng(17 + p).choice([-1.0, 1.0], size=mine.size)

            def add(t):
                rows = tiles[t, int(q)].reshape(nc, self.g_tile)
                out[t] += (signs @ rows.view(np.float64)).view(np.complex128)
            _host_pool_map(add, range(self.n_Gt))
        return out.reshape(-1)

    def host_bytes(self) -> int:
        """Host memory this process holds for the tiles."""
        return sum(int(a.nbytes) for a in self._host.values()) if self.placement == 'host' else 0

    @property
    def _closed(self) -> bool:
        return self._io_closed

    @_closed.setter
    def _closed(self, value: bool) -> None:
        self._io_closed = bool(value)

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
        """Drain the single in-flight async write (host future or ZDiskSpill)."""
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

    def open_read_prefetcher(
        self,
        *,
        single_q: bool = False,
        host_avail_bytes: float | None = None,
    ) -> bool:
        """Collectively probe & open double-buffered tile prefetcher for rank-local disk.

        Returns ``True`` if contiguous async POSIX prefetch is active, ``False`` if
        synchronous fallback will be used (tight host RAM or host-placed store).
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
        coalesce_cap = min(PJRT_DOUBLE_BUF_BYTES, max(1, int(avail // 2)))
        pf = self._zspill.open_tile_prefetcher(
            max_inflight=2, io_threads=4, coalesce_bytes=coalesce_cap,
            host_avail_bytes=avail, agree=False,
        )
        self._tile_prefetcher = pf
        self._tile_pf_mode_key = mode_key
        self._tile_pf_tokens = {}
        return True

    def close_read_prefetcher(
        self,
        *,
        suppress_error: bool = False,
        context_error: BaseException | None = None,
    ) -> None:
        """Drain & close the active tile prefetcher."""
        pf = self._tile_prefetcher
        self._tile_prefetcher = None
        self._tile_pf_mode_key = None
        self._tile_pf_tokens.clear()
        self._tile_prefetcher_probed = None
        if pf is not None:
            pf.close(context_error=context_error, suppress_error=suppress_error)

    @contextlib.contextmanager
    def read_prefetch_session(
        self,
        *,
        single_q: bool = False,
        host_avail_bytes: float | None = None,
    ):
        """Scoped double-buffered tile prefetcher with guaranteed cleanup."""
        active = self.open_read_prefetcher(
            single_q=single_q, host_avail_bytes=host_avail_bytes,
        )
        ctx_err: BaseException | None = None
        try:
            yield active
        except BaseException as exc:
            ctx_err = exc
            raise
        finally:
            self.close_read_prefetcher(context_error=ctx_err)

    def prefetch_tile(self, t: int, *, q_idx: int | None = None) -> bool:
        """Schedule background read of tile ``(t, q_idx)``."""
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
        self._tile_pf_tokens[key] = self._tile_prefetcher.submit_tile(
            key[0], q_idx=key[1],
        )
        return True

    def open_batch_prefetcher(self, *, host_avail_bytes: float | None = None) -> bool:
        """Collectively prepare batch prefetching for Pass-2 ``accumulate=True``."""
        del host_avail_bytes
        if self.placement != 'disk' or self._closed:
            return False
        if self._batch_prefetcher is not None:
            return True
        self.close_read_prefetcher()
        self._wait_async(agree=True)
        self._batch_prefetcher = self._zspill
        return True

    def close_batch_prefetcher(
        self,
        *,
        suppress_error: bool = False,
        context_error: BaseException | None = None,
    ) -> None:
        """Drain & close the Pass-2 batch prefetcher."""
        del suppress_error, context_error
        self._batch_prefetcher = None

    @contextlib.contextmanager
    def batch_prefetch_session(self, *, host_avail_bytes: float | None = None):
        """Scoped Pass-2 ``accumulate=True`` batch prefetcher with guaranteed cleanup."""
        active = self.open_batch_prefetcher(host_avail_bytes=host_avail_bytes)
        ctx_err: BaseException | None = None
        try:
            yield active
        except BaseException as exc:
            ctx_err = exc
            raise
        finally:
            self.close_batch_prefetcher(context_error=ctx_err)

    def prefetch_batch(self, beta: int) -> bool:
        """Schedule background contiguous read/readahead of Pass-2 prior batch ``beta``."""
        if self.placement != 'disk' or self._batch_prefetcher is None or self._closed:
            return False
        beta_i = int(beta)
        if not (0 <= beta_i < self.n_batch):
            raise IndexError(f"ZStore batch beta={beta_i} out of range [0, {self.n_batch})")
        self._zspill.prefetch_batch(beta_i)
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
            self._write_batch_rank_local_disk(
                beta_i, rows, accumulate=acc_b, consume_rows=consume_b,
            )
            self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
            self.t_write += time.perf_counter() - t0
            return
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
        self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
        self.t_write += time.perf_counter() - t0

    def sync(self) -> None:
        """Drain this store's queued (asynchronous) writes."""
        self._wait_async(agree=True)

    def agree_reads(self, stage: str = "zstore.read") -> None:
        """Collectively agree any latched deferred read error across all ranks."""
        if self._is_rank_local_disk and self._zspill is not None:
            z_err = self._zspill.current_io_error()
            if z_err is not None:
                self.record_io_error(z_err)
            try:
                self._zspill.check_errors(agree=True, stage=stage)
            finally:
                with self._io_lock:
                    if self._io_err is z_err:
                        self._io_err = None
        else:
            self.agree_io(stage)

    # -- read -------------------------------------------------------------
    def read_tile(self, t: int, *, q_idx: int | None = None, agree: bool = True) -> jax.Array:
        """G tile ``t``, q-local or directly on the face (``self._read_layout``).

        When ``q_idx`` is provided, reads only the single ``q`` row
        ``q_idx`` (shape ``(1, mu_pad, g_tile)`` in face layout or
        ``(P, mu_pad, g_tile)`` in q-local layout).

        Pass ``agree=False`` inside tight tile loops to defer per-tile KV error
        agreement and call :meth:`agree_reads` once per pass (or rely on
        :meth:`close` / ``close_read_prefetcher``).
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
        nc = self.n_batch * self.c
        if self._is_rank_local_disk:
            pf = self._tile_prefetcher
            if pf is not None and self._tile_pf_mode_key == (face_layout, single_q):
                key = (t, q_i if single_q else None)
                tok = self._tile_pf_tokens.pop(key, None)
                if tok is None:
                    tok = pf.submit_tile(key[0], q_idx=key[1])
                tiles_raw = pf.get_tile(tok, agree=bool(agree), raise_err=bool(agree))
                self._posix_tiles_read += 1
            else:
                tiles_raw = self._zspill.read_tile_host(
                    t, q_idx=(q_i if single_q else None), agree=bool(agree), raise_err=bool(agree),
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
        else:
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
        src_pfs = self._face_host_pfs if face_layout else self._pfs
        pfs = device_put_process_local_cached(src_pfs, NamedSharding(self.mesh, P()))
        out = pack(out, pfs)
        # Not blocked: the caller prefetches tile t+1 behind tile t's work.
        self.bytes_read += q_count * self.mu_pad * self.g_tile * 16
        self.t_read += time.perf_counter() - t0
        return out

    def _drain_io_workers(self) -> None:
        try:
            self._wait_async(drain_zspill=False)
        except BaseException as exc:  # noqa: BLE001
            self.record_io_error(exc)
        try:
            self.close_read_prefetcher(suppress_error=True)
        except BaseException as exc:  # noqa: BLE001
            self.record_io_error(exc)
        try:
            self.close_batch_prefetcher(suppress_error=True)
        except BaseException as exc:  # noqa: BLE001
            self.record_io_error(exc)
        if self._is_rank_local_disk:
            zspill = self._zspill
            if zspill is not None:
                try:
                    zspill._drain_io_workers()
                    zspill._scratch.drain_all_writes()
                    zspill._scratch.drain_all_reads()
                except BaseException as exc:  # noqa: BLE001
                    self.record_io_error(exc)
                z_err = zspill.current_io_error()
                if z_err is not None:
                    self.record_io_error(z_err)
        elif self._writer_exec is not None:
            try:
                self._writer_exec.shutdown(wait=True)
            except BaseException as exc:  # noqa: BLE001
                self.record_io_error(exc)

    def _release_io_resources(self) -> None:
        self._writer_exec = None
        self._stage_buf = None
        if self._is_rank_local_disk:
            zspill = self._zspill
            self._zspill = None
            if zspill is not None:
                zspill.close(suppress_error=True, agree=False)
        elif self.placement == 'host':
            self._host.clear()

    def close(
        self,
        *,
        collective: bool = True,
        suppress_error: bool = False,
        context_error: BaseException | None = None,
        agree: bool | None = None,
        stage: str = "close",
    ) -> None:
        do_agree = bool(collective) if agree is None else bool(agree)
        super().close(
            context_error=context_error,
            agree=do_agree,
            suppress_error=suppress_error,
            stage=stage,
        )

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


class TileSink:
    """Takes ζ tiles where a file would (``zeta_io`` of :meth:`isdf.zeta_mubatch.ZetaG.contract_v`)
    and puts them over the Z tiles of the host store they were solved from: no second copy of
    that size exists.  One tile behind the device: a tile's bytes are fetched while the next one
    is solved.  Strips of at most 256 MiB, two in flight (the pinned-pool rule of
    docs/architecture/host_device_sync.md#placement-cache).
    """

    packed_rows = True                            # no conversion to the file's centroid order
    retained_previous_write_inputs = 1            # the strips of the tile before

    def __init__(self, store: ZStore):
        self._store, self._strips = store, []

    def write_device_scratch(self, _name, value) -> int:
        return _local_bytes(value)

    def write_slab(self, _name, rows: jax.Array, *, offset) -> None:
        """``rows (q, μ, G_tile)`` at ``P(None, ('x','y'), None)``, packed order."""
        from common.collectives import prefetch_small_shards_to_host_async
        from common.host_spill import (_axis_slice, _double_buf_strip_cap, _dynamic_slice_dim,
                                       _plan_d2h_strips)
        self.sync_writes()
        st, (q0, _, g0) = self._store, offset
        cap = _double_buf_strip_cap()
        for shard in rows.addressable_shards:
            shape = tuple(int(n) for n in shard.data.shape)
            tile = st._host[shard.device.id][int(g0) // st.g_tile].reshape(st.Q, -1, st.g_tile)
            dst = tile[int(q0):int(q0) + shape[0], :shape[1]]
            if int(shard.data.nbytes) <= cap:
                self._strips.append((shard.data, dst, None))
                continue
            axis, width, sched = _plan_d2h_strips(shape, int(shard.data.dtype.itemsize), cap,
                                                  min_axis=1)
            for start, keep, to in sched:     # cut on the device now, ahead of the next tile's solve
                self._strips.append((_dynamic_slice_dim(shard.data, axis, start, width),
                                     dst[_axis_slice(3, axis, to, to + width - keep)],
                                     _axis_slice(3, axis, keep, width)))
        for sub, _, _ in self._strips[:2]:
            prefetch_small_shards_to_host_async(sub)

    def sync_writes(self) -> None:
        """The last tile's bytes are in the store when this returns."""
        from common.collectives import prefetch_small_shards_to_host_async
        from common.host_spill import _parallel_copy_2d
        strips, self._strips = self._strips, []
        for i, (sub, dst, cut) in enumerate(strips):
            for ahead, _, _ in strips[i + 2:i + 3]:
                prefetch_small_shards_to_host_async(ahead)
            raw = np.asarray(sub)
            _parallel_copy_2d(dst, raw if cut is None else raw[cut])
            if cut is not None:
                _safe_delete_array(sub)


def zeta_file_runs(mesh, mu_basis, mu_pad: int, n_rmu: int, qs, *, first: int = 0,
                   n_rows: int | None = None) -> list:
    """Where this process's rows ``first .. first + n_rows`` of each device are in a ζ dataset
    ``(Q, n_rmu, n_G)``: ``[((device id, q, j), first flat file row, rows)]``, the ``runs`` of
    :meth:`file_io.slab_io.SlabRowStream.submit`.  Files are in the centroid file's order, the
    memory in the packed one; pad centroids are in no run.
    """
    if mu_basis is None or mu_basis.is_identity:
        file_row = np.arange(int(mu_pad), dtype=np.int64)
    else:
        file_row = np.full(int(mu_pad), -1, dtype=np.int64)
        file_row[np.asarray(mu_basis.layout.axis.canonical_to_packed)] = np.arange(mu_basis.n_logical)
    where = NamedSharding(mesh, P(_XY)).devices_indices_map((int(mu_pad),))
    runs = []
    for dev in mesh.local_devices:
        lo, hi, _ = where[dev][0].indices(int(mu_pad))
        lo, hi = lo + int(first), hi if n_rows is None else min(hi, lo + int(first) + int(n_rows))
        mine = file_row[lo:hi]
        live = np.flatnonzero((mine >= 0) & (mine < int(n_rmu)))
        cuts = np.flatnonzero((np.diff(live) != 1) | (np.diff(mine[live]) != 1)) + 1
        for j in np.split(live, cuts) if live.size else ():
            runs += [((dev.id, int(q), int(first) + int(j[0])),
                      int(q) * int(n_rmu) + int(mine[j[0]]), int(j.size)) for q in qs]
    return runs


def zeta_file_fetch(stream, mesh, mu_basis, mu_pad: int, n_rmu: int, q: int):
    """The ``fetch`` of :func:`read_rows` for one q of a ζ file (``stream`` reads ``zeta_q_G``)."""
    def fetch(first, m, bufs):
        runs = zeta_file_runs(mesh, mu_basis, mu_pad, n_rmu, (q,), first=first, n_rows=m)
        if sum(n for _, _, n in runs) < m * len(bufs):
            for buf in bufs.values():             # pad centroids are in no run
                buf[...] = 0

        def copy(tag, r0, r1, rows):
            dev_id, _, j = tag
            bufs[dev_id][j - first + r0:j - first + r1] = rows
        job = stream.submit(runs, copy)
        return lambda: stream.wait(job)
    return fetch


def read_rows(mesh, mu_pad: int, n_g: int, fetch, take=None, *, rows: int | None = None):
    """One q of ζ, ``(1, μ, n_g)`` at ``P(None, ('x','y'), None)`` in the packed order.

    With ``take``, in parts instead: ``take(part, first)`` gets every device's own rows
    ``first .. first + m`` as ``(1, m·P, n_g)``, in ascending order, and owns them; no whole ζ is ever
    on the device.  ``m`` follows from the shapes alone (``rows``, or 512 MiB per device) and
    is the same for every part: where it does not divide the rows, the last part repeats
    some of the one before.

    ``fetch(first, m, buffers)`` starts filling ``buffers`` ``{device id: (m, n_g)}`` and returns the
    call that waits for it, so a file is read one part ahead of the device.
    """
    from common.collectives import HostSpill, device_put_process_local_cached, restore_from_host
    from runtime.tiles import tile_units
    P_, devs = _mesh_size(mesh), list(mesh.local_devices)
    n_loc, sharding = int(mu_pad) // P_, NamedSharding(mesh, P(None, _XY, None))
    whole = None
    if take is None:
        whole = _zero_program(_shape(mesh, P(None, _XY, None), (1, int(mu_pad), int(n_g))))()

        def take(part, first):
            nonlocal whole
            at = device_put_process_local_cached(np.int32(first), NamedSharding(mesh, P()))
            whole = _insert_rows_program(mesh)(whole, part, at)
            _safe_delete_array(part)
    m = min(n_loc, int(rows)) if rows else tile_units(
        16 * int(n_g), n_loc, cap_bytes=PJRT_H2D_CHUNK_BYTES, balanced=True)
    firsts = [min(j, n_loc - m) for j in range(0, n_loc, m)]
    new = lambda: {dev.id: np.empty((m, int(n_g)), np.complex128) for dev in devs}
    # A CPU device may use the host array itself: there every part has buffers of its own.
    reuse = all(getattr(dev, 'platform', 'cpu') != 'cpu' for dev in devs)
    pool = [new() for _ in range(min(2, len(firsts)))] if reuse else None

    def start(k):
        bufs = pool[k % 2] if reuse else new()
        return bufs, fetch(firsts[k], m, bufs)
    ahead = start(0)
    for k, first in enumerate(firsts):
        bufs, ready = ahead
        ahead = start(k + 1) if k + 1 < len(firsts) else None
        ready()
        part = restore_from_host(HostSpill(
            shape=(1, m * P_, int(n_g)), sharding=sharding,
            shards=[(dev, bufs[dev.id][None]) for dev in devs]))
        jax.block_until_ready(part)               # its buffer is filled again next
        take(part, first)
    return whole


@lru_cache(maxsize=16)
def _insert_rows_program(mesh):
    """``(ζ, part, first)`` → ζ with the part's rows in place, device by device."""
    spec = P(None, _XY, None)

    @partial(shard_map, mesh=mesh, in_specs=(spec, spec, P()), out_specs=spec, check_vma=False)
    def insert(whole, part, first):
        return jax.lax.dynamic_update_slice_in_dim(whole, part, first, axis=1)
    return jax.jit(insert, donate_argnums=(0,), out_shardings=NamedSharding(mesh, spec))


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
    import lxkit
    key = ('rows_to_q_local', _mesh_id(mesh), P_, n_batch, c, mu_pad, q_axis)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=P(_XY, None, None), check_vma=False)
        def _f(x):                                        # (Q, n_batch·c, g)
            x = pad_to_axis(x, q_axis, axis=0)
            x = lxkit.all_to_all(x, _XY, split_axis=0, concat_axis=1,
                                   tiled=True)            # (Q_pad/P, P·n_b·c, g)
            return _reorder_rank_major(x, P_, n_batch, c, mu_pad, axis=1)
        fn = jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _rows_to_face_slots(mesh, Q, slots, g_tile):
    """μ-sharded ``(Q, slots, g_tile)`` at ``P(None, _XY, None)`` → ``P(None, 'x', 'y')``
    in ONE ``'y'`` all-to-all (strictly ``O(1/P)`` per rank for every ``Q`` including ``Q = 1``)."""
    import lxkit
    key = ('rows_to_face_slots', _mesh_id(mesh), int(Q), int(slots), int(g_tile))
    fn = _kernel_cache.get(key)
    if fn is None:
        py = int(mesh.shape['y'])

        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=P(None, 'x', 'y'), check_vma=False)
        def _f(x):
            if py == 1:
                return x
            return lxkit.all_to_all(x, 'y', split_axis=2, concat_axis=1, tiled=True)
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
    import lxkit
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
            flat = lxkit.all_to_all(flat, 'x', split_axis=1, concat_axis=0, tiled=True)
            gathered = jnp.take(flat, jnp.clip(pfs, 0, None), axis=0)
            gathered = jnp.where((pfs >= 0)[:, None], gathered, 0)
            out = lxkit.all_to_all(gathered, 'x', split_axis=0, concat_axis=1, tiled=True)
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
