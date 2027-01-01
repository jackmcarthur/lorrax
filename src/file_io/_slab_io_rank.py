"""SlabIO's per-rank streamed tier: a sharded operator written segment by segment, read back by output.

Each device keeps its own (μ_X, ν_Y) tile in one private store: a file
(``kind="file"``) or a host buffer (``kind="host"``).  No rank reads
another's, so the tier issues no collective; create, commit, read and
release end in :func:`common.collectives.agree_io_error`, which every rank
calls at the same point (INVARIANTS 21).

Layout per device: a record is segment ``s``'s ``[q, rows_s, cols_s]`` tile
of output ``o``, padded to the page size, at ``o·S + start_s`` (``S = Σ_s
padded_s``), so outputs ``[o0, o1)`` are one contiguous run.  On read, each
segment's rectangles go back to their places in the local tile.

Write: the calling (main) thread stages a finished segment's records off the
device synchronously in bounded strips (64 MiB pieces for ``kind="file"``, or
bounded direct host copies for ``kind="host"``; ``_drain = None`` — zero
off-thread JAX/PJRT activity, Law 1), and shared background I/O workers execute
pure-host POSIX ``os.pwrite`` on staged buffers (at most :data:`PIECES_IN_FLIGHT`
staged per rank).  Read: one run ahead of the consumer.  Every record carries a
digest taken on the device at write and checked on the device at read.

The service chooses, once per file and with no setting: O_DIRECT where the
platform and filesystem accept it (aligned pieces; else plain buffered I/O),
a 4 x 4 MiB stripe layout where ``lfs`` exists, a reservation of every byte
where ``fallocate`` works, and a capacity check against the filesystem's free
space and, where ``lfs`` exists, the room under the user's Lustre quota (Lustre
here has no fallocate), less the bytes live sparse stores have promised; a bank the
disk or quota cannot hold is refused on every rank before any compute
(:attr:`StreamedBank.fits`).
"""
from __future__ import annotations

import errno
import mmap
import os
import shutil
import sys
import threading
import time
import traceback
import weakref
from collections import deque
from concurrent.futures import wait as _futures_wait
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import _parallel_copy_2d, agree_io_error, all_gather_processes
from common.host_spill import (
    _HOST_PROMISED,
    _HOST_PROMISE_LOCK,
    _release_host_promise_state,
    adjust_host_promised,
    safe_delete,
)
from common.log import get_logger
from runtime.tiles import IO_STRIPE_BYTES
from ._rank_local_scratch import (
    _PROMISED,
    _PROMISED_BY_DEV,
    _PROMISE_LOCK,
    _SHARED_FS_TYPES,
    _UNEVICTED_DIRTY_CAP_BYTES,
    CollectiveIOGuard,
    RankLocalScratchFile,
    _adjust_dev_promised_locked,
    _cached_lfs_quota_room,
    _dev_of_path,
    _nvme_nodes_fit,
    _register_shard_bucket_for_atexit,
    _should_evict_page_cache,
    acquire_shared_nvme_stripe_pool,
    acquire_shared_stripe_pool,
    capped_stripe_workers,
    detach_host_array,
    fadvise_dontneed,
    fstype_of_path,
    release_shared_stripe_pool,
    sharded_scratch_subdir,
    stable_host_id,
)

log = get_logger(__name__)

# PIECE and IO_THREADS were measured on Perlmutter Lustre (4 x 4 MiB stripes):
# 64 MiB calls from four threads reach 13-14 GB/s per rank; unpacked ~53 MB calls
# from one thread drop to about 3 GB/s.
PIECE = 64 << 20        # bytes per write/read call
IO_THREADS = 4
IN_FLIGHT = 2           # segment carries alive (one computing, one draining)
PIECES_IN_FLIGHT = 8    # pieces staged per rank before the next is moved
# Single-buffered D2H cap for kind="host" direct transfers (128 MiB; avoids 64 MiB _piece storms
# while strictly bounding temporary host RAM peak per rank to <= 128 MiB).
_HOST_DIRECT_CAP_BYTES = 128 << 20
# Match common.host_spill._HUGEPAGE_MIN_BYTES (64 MiB) plus 2 MiB record floor so small
# progressively-released line panels don't inflate sparse RSS or trigger deferred splits.
_HUGEPAGE_MIN_BYTES = IO_STRIPE_BYTES
_HUGEPAGE_MIN_RECORD_BYTES = 2 << 20


def padded(nbytes: int, align: int) -> int:
    return -(-int(nbytes) // int(align)) * int(align)


def _digest(flat):
    """Σ_i bits_i·(2i+1) mod 2⁶⁴ over each row of a complex128 ``[..., m]``."""
    bits = jax.lax.bitcast_convert_type(jnp.stack([flat.real, flat.imag], axis=-1), jnp.uint64)
    bits = bits.reshape(flat.shape[:-1] + (-1,))
    return jnp.sum(bits * (2 * jnp.arange(bits.shape[-1], dtype=jnp.uint64) + 1), axis=-1,
                   dtype=jnp.uint64)


@lru_cache(maxsize=None)
def _record_digests(mesh, shape):
    """Carry ``[n_out, q, rows, cols]`` at ``P(None, None, 'x', 'y')`` → one digest per
    (output, q row) ``(px, py, n_out, q)``, so a read of a q span is checked too."""
    def _local_digest(c):
        return _digest(c.reshape(c.shape[0], c.shape[1], -1))[None, None]
    return jax.jit(jax.shard_map(_local_digest,
                                 mesh=mesh, in_specs=P(None, None, "x", "y"),
                                 out_specs=P("x", "y", None, None), check_vma=False))


@lru_cache(maxsize=None)
def _piece(mesh, shape, length16, padded16):
    """``(carry, o, a)`` → each rank's local record ``o`` elements ``[a, a + length16)``,
    zero-padded to ``padded16``, as ``(px, py, padded16)`` on the devices."""
    def local(carry, o, a):
        piece = jax.lax.dynamic_slice(carry.reshape(carry.shape[0], -1), (o, a), (1, length16))[0]
        return jnp.pad(piece, (0, padded16 - length16))[None, None]
    body = jax.shard_map(local, mesh=mesh, in_specs=(P(None, None, "x", "y"), P(), P()),
                         out_specs=P("x", "y", None), check_vma=False)
    return jax.jit(body, out_shardings=NamedSharding(mesh, P("x", "y", None)))


@lru_cache(maxsize=None)
def _record_run(mesh, shape, rows, padded16):
    """``(carry, r)`` → carry rows ``[r, r + rows)``, each zero-padded to ``padded16``, as one
    contiguous ``(px, py, rows·padded16)`` run on the devices (consecutive small records)."""
    def local(carry, r):
        flat = carry.reshape(carry.shape[0], -1)
        run = jax.lax.dynamic_slice_in_dim(flat, r, rows, axis=0)
        return jnp.pad(run, ((0, 0), (0, padded16 - run.shape[1]))).reshape(-1)[None, None]
    body = jax.shard_map(local, mesh=mesh, in_specs=(P(None, None, "x", "y"), P()),
                         out_specs=P("x", "y", None), check_vma=False)
    return jax.jit(body, out_shardings=NamedSharding(mesh, P("x", "y", None)))


_COMPILED: dict = {}


def remove_stale_streamed_banks(paths):
    """Remove streamed-bank directories ``paths`` an earlier process left (a store
    unlinks its file at creation, so only a release before that, or older code, leaves
    one).  The caller runs it once, on one rank, before this process creates any store."""
    removed = []
    for path in map(Path, paths):
        if path.name == "streamed_bank" and path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
            removed.append(str(path))
    return removed


def _compiled_program(builder, mesh, shape, sharding, n_scalars, *static):
    """``builder(mesh, shape, *static)`` lowered and compiled for a carry of ``shape`` at
    ``sharding`` and ``n_scalars`` int64 scalars, once per process (on the calling thread)."""
    key = (builder, mesh, shape, sharding, static)
    if key not in _COMPILED:
        carry = jax.ShapeDtypeStruct(shape, jnp.complex128, sharding=sharding)
        scalars = (jax.ShapeDtypeStruct((), jnp.int64),) * n_scalars
        _COMPILED[key] = builder(mesh, shape, *static).lower(carry, *scalars).compile()
    return _COMPILED[key]


@lru_cache(maxsize=None)
def _unpack(mesh, n_out, q, shapes, rects, tile, records16):
    """Records ``(px, py, n_out·S/16)`` → the tile ``[n_out, q, px·tile_r, py·tile_c]``
    (zeros outside every rectangle) and the digests ``(px, py, n_out, n_segment, q)``."""
    starts = np.concatenate([[0], np.cumsum(records16)[:-1]]).astype(int)

    def local(flat):
        flat = flat.reshape(n_out, int(sum(records16)))
        out, digests = jnp.zeros((n_out, q) + tuple(tile), flat.dtype), []
        for start, (rows, cols), places in zip(starts, shapes, rects):
            record = flat[:, start:start + q * rows * cols].reshape(n_out, q, rows * cols)
            digests.append(_digest(record))
            record = record.reshape(n_out, q, rows, cols)
            for r0, c0, R0, C0, nr, nc in places:
                out = out.at[:, :, R0:R0 + nr, C0:C0 + nc].set(record[:, :, r0:r0 + nr, c0:c0 + nc])
        return out, jnp.stack(digests, axis=1)[None, None]
    return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=P("x", "y", None),
                                 out_specs=(P(None, None, "x", "y"), P("x", "y", None, None, None)),
                                 check_vma=False))


def _aligned(nbytes, *, populate: bool = True):
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    if populate:
        flags |= getattr(mmap, "MAP_POPULATE", 0)
    return mmap.mmap(-1, max(int(nbytes), mmap.PAGESIZE), flags=flags)


# Shared process-wide sparse-byte promise ledger (_PROMISED, _PROMISE_LOCK) is
# imported from ._rank_local_scratch so StreamedBank and RankLocalScratchFile
# (QDiskSpill / ZDiskSpill / DiskPoleStore) account into one ledger.


def _existing(directory):
    """``directory`` or its nearest existing parent (a store's directory is made later)."""
    path = Path(directory)
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _free_bytes(directory):
    """Bytes the user may still write under ``directory``: the filesystem's free space
    and, where ``lfs`` exists on Lustre, the cached room under the Lustre user quota
    (hard limit, else soft: Lustre writes past the soft limit in its grace period);
    ``-1`` when neither is known. Lustre here has no fallocate, so this is the
    capacity probe."""
    free, directory = None, _existing(directory)
    fs_id = 0
    try:
        stat = os.statvfs(directory)
        free = int(stat.f_bavail) * int(stat.f_frsize)
        fs_id = int(getattr(stat, "f_fsid", 0) or 0)
    except OSError:
        pass
    if fs_id == 0:
        fs_id = int(_dev_of_path(directory) or 0)
    if shutil.which("lfs"):
        fs_t = fstype_of_path(directory)
        if fs_t is None or fs_t == "lustre":
            room = _cached_lfs_quota_room(directory, fs_id)
            if room is not None:
                free = room if free is None else min(free, room)
    return -1 if free is None else int(free)


class _Store:
    """One device's records: a :class:`RankLocalScratchFile` (O_DIRECT where accepted) or host mmap.

    A direct-I/O call the filesystem rejects (``EINVAL``) clears ``O_DIRECT`` in place via
    ``fcntl(F_SETFL)`` (zero ``/proc/self/fd`` reopen) and activates buffered trailing eviction;
    the bytes and offsets are unchanged.
    """

    def __init__(
        self, path, nbytes, kind, *, record_bytes: int | None = None, shared_fs: bool | None = None,
        tmp_dir: str | None = None,
    ):
        self.path, self.host, self.view = Path(path), None, None
        self._scratch: RankLocalScratchFile | None = None
        self.hugepage_advised = False
        if kind == "host":
            self.host = _aligned(nbytes, populate=False)
            eff_rec = int(nbytes) if record_bytes is None else int(record_bytes)
            self.hugepage_advised = self._advise_hugepage(int(nbytes), eff_rec)
            self.view = np.frombuffer(self.host, dtype=np.uint8)
            self.reserved = False
            return
        is_shared = (
            bool(fstype_of_path(self.path) in _SHARED_FS_TYPES)
            if shared_fs is None else bool(shared_fs)
        )
        if is_shared:
            use_direct = bool(int(nbytes) >= int(_UNEVICTED_DIRTY_CAP_BYTES) or _should_evict_page_cache())
            use_fallocate = True
        else:
            # Node-local NVMe (XFS/ext4): never run fallocate(2) (eliminates O_DIRECT
            # unwritten-extent journal conversion stalls; capacity was already verified
            # via statvfs + ftruncate), and stay buffered with zero-copy detach +
            # non-blocking sync_file_range_kick unless host RAM is under pressure or
            # LORRAX_SCRATCH_EVICT=always requests O_DIRECT.
            use_fallocate = False
            use_direct = bool(_should_evict_page_cache())
        self._scratch = RankLocalScratchFile(
            explicit_path=str(self.path),
            tag=self.path.name,
            agree_prefix="streamed_bank",
            total_bytes=int(nbytes),
            stripe_workers=1,
            unlink_on_open=True,
            direct=use_direct,
            use_fallocate=use_fallocate,
            tmp_dir=tmp_dir,
            track_promised=False,
            check_free_space=False,
            collective_close=False,
        )
        try:
            self._scratch.ensure_open(record_err=False)
        except BaseException:
            self._scratch.close(suppress_error=True, agree=False)
            self._scratch = None
            raise
        self.reserved = bool(self._scratch.reserved)

    @property
    def scratch_dir(self) -> str | None:
        return None if self._scratch is None else self._scratch.scratch_dir

    @property
    def fd(self) -> int | None:
        return None if self._scratch is None else self._scratch.fd

    @property
    def direct(self) -> bool:
        return False if self._scratch is None else self._scratch.direct

    @direct.setter
    def direct(self, value: bool) -> None:
        if self._scratch is not None:
            self._scratch.direct = bool(value)

    def write(self, source, offset):
        if self.host is not None:
            _parallel_copy_2d(
                self.view[offset:offset + len(source)],
                np.frombuffer(source, np.uint8),
            )
            return
        sc = self._scratch
        if sc is None or sc.fd is None:
            raise OSError(errno.EBADF, f"GATE streamed_bank: store {self.path} is closed")
        sc._pwrite_direct_aware(sc.fd, source, int(offset), len(source), stripe_pool=None, evict=True)

    def read(self, target, offset):
        sc = self._scratch
        if sc is None or sc.fd is None:
            raise OSError(errno.EBADF, f"GATE streamed_bank: store {self.path} is closed")
        sc._pread_direct_aware(sc.fd, target, int(offset), len(target), stripe_pool=None)
        if not sc.direct and (int(sc.total_bytes) >= int(_UNEVICTED_DIRTY_CAP_BYTES) or _should_evict_page_cache()):
            fadvise_dontneed(sc.fd, int(offset), len(target))

    def flush_eviction(self) -> None:
        if self._scratch is not None:
            self._scratch.flush_trailing_eviction()

    def _advise_hugepage(self, nbytes: int, record_bytes: int) -> bool:
        """Advise Linux THP (``MADV_HUGEPAGE``) on large anonymous host mmaps (best-effort)."""
        if (
            self.host is None
            or sys.platform != "linux"
            or not hasattr(mmap, "MADV_HUGEPAGE")
            or os.environ.get("LORRAX_HOST_HUGEPAGE", "").strip().lower() in ("0", "off", "false", "no")
        ):
            return False
        if int(nbytes) < int(_HUGEPAGE_MIN_BYTES) or int(record_bytes) < int(_HUGEPAGE_MIN_RECORD_BYTES):
            return False
        madv = getattr(self.host, "madvise", None)
        if madv is None:
            return False
        try:
            madv(mmap.MADV_HUGEPAGE)
            return True
        except (OSError, ValueError):
            return False

    def advise_dontneed(self, offset: int, length: int) -> int:
        """Release page-aligned interior of ``[offset, offset + length)`` on host mmaps."""
        if self.host is None or int(length) <= 0:
            return 0
        madv = getattr(self.host, "madvise", None)
        flag = getattr(mmap, "MADV_DONTNEED", None)
        if madv is None or flag is None:
            return 0
        page = int(mmap.PAGESIZE)
        start = -(-int(offset) // page) * page
        end = (int(offset) + int(length)) // page * page
        if end <= start:
            return 0
        try:
            madv(flag, start, end - start)
            return int(end - start)
        except (OSError, ValueError):
            return 0

    def close(self):
        sc = self._scratch
        self._scratch = None
        if sc is not None:
            sc.close(suppress_error=True, agree=False)
        if self.host is not None:
            self.view = None
            self.host.close()
            self.host = None


class StreamedBank(CollectiveIOGuard):
    """``n_out`` outputs of a ``[q, tile_r, tile_c]``-per-device operator, one store per device.

    ``segments`` ``((rows, cols, rects), ...)``: each segment's local shape and the
    rectangles ``(r0, c0, R0, C0, nr, nc)`` placing it in the local ``tile``
    (``gw.subtile_stream.segment_blocks``).  :meth:`put` takes one segment's carry,
    :meth:`commit` makes the puts durable, :meth:`reader` gives outputs back as
    ``[o1-o0, q, px·tile_r, py·tile_c]`` arrays.  Every rank calls every method in
    the same order.  ``fits`` is False (on every rank) when a store could not be
    created or reserved; nothing is then held.
    """

    in_flight = IN_FLIGHT
    _drain = None  # Zero off-thread JAX drain executor (retained as None for contract checks).

    def __init__(self, mesh, *, root, label, kind, n_out, q, segments, tile, unwritten_zero=False):
        self.mesh, self.kind, self.n_out, self.q = mesh, kind, int(n_out), int(q)
        self.shapes = tuple((int(r), int(c)) for r, c, _ in segments)
        self.rects = tuple(tuple(tuple(int(v) for v in r) for r in places) for _, _, places in segments)
        self.tile = tuple(int(v) for v in tile)
        self.dir, self.label = Path(root or ".") / "streamed_bank", str(label)
        self._init_io_guard(
            io_path=str(self.dir),
            io_stage_prefix="streamed_bank",
            collective_close=True,
        )
        # A store that is read before every record is written (the W bank) reads
        # unwritten records as the zeros the reservation holds (digest 0).
        self.unwritten_zero = bool(unwritten_zero)
        # Records are page-aligned, the direct-I/O alignment; never the filesystem
        # block (16 MiB on GPFS would pad every record to it), and a filesystem that
        # wants more takes the buffered fallback (_Store._call).  One all-gather
        # agrees the alignment (the largest page on any rank), free bytes (rank 0
        # on shared FS to avoid MDS storms, per-node on node-local FS), and every
        # process's promised bytes, so record offsets and capacity verdicts match
        # identically on every rank without multi-node local-disk overcounting.
        cells = NamedSharding(mesh, P("x", "y")).addressable_devices_indices_map(
            (int(mesh.shape["x"]), int(mesh.shape["y"])))
        self.devices = tuple(cells)
        self._cell = {(i[0].start or 0, i[1].start or 0): d for d, i in cells.items()}
        root_str = str(root or ".")
        root_abs = os.path.abspath(root_str)
        self._promised_dev = _dev_of_path(root) if kind == "file" else None
        with _PROMISE_LOCK:
            promised_local = (
                int(_PROMISED_BY_DEV.get(self._promised_dev, 0))
                if self._promised_dev is not None else int(_PROMISED[0])
            )
        is_shared_local = (
            bool(fstype_of_path(root) in _SHARED_FS_TYPES)
            if kind == "file" else False
        )
        host_id = stable_host_id()
        local_free = (
            _free_bytes(root)
            if (kind == "file" and ((not is_shared_local) or jax.process_index() == 0))
            else 0
        )
        nvme_cand = root_str
        nvme_dev = None
        has_nvme = False
        nvme_free_local = -1
        nvme_promised_local = 0
        if kind == "file":
            from common.host_spill import _prefer_verified_local_nvme

            nvme_cand = _prefer_verified_local_nvme(root_str)
            if os.path.abspath(nvme_cand) != root_abs:
                has_nvme = True
                nvme_dev = _dev_of_path(nvme_cand)
                with _PROMISE_LOCK:
                    nvme_promised_local = (
                        int(_PROMISED_BY_DEV.get(nvme_dev, 0))
                        if nvme_dev is not None else int(_PROMISED[0])
                    )
                nvme_free_local = _free_bytes(nvme_cand)
        probe = (
            mmap.PAGESIZE,
            local_free,
            promised_local,
            1 if is_shared_local else 0,
            host_id,
            len(self.devices),
            1 if has_nvme else 0,
            nvme_free_local,
            nvme_promised_local,
        )
        agreed = np.asarray(all_gather_processes(np.asarray(probe, np.int64))).reshape(-1, 9)
        self.align = int(agreed[:, 0].max())
        shared_fs = bool(agreed[:, 3].any())
        self.piece = padded(PIECE, self.align)
        self.records = tuple(padded(16 * self.q * r * c, self.align) for r, c in self.shapes)
        self.starts = tuple(int(s) for s in np.cumsum((0,) + self.records[:-1]))
        self.S = int(sum(self.records))
        self.nbytes = self.n_out * self.S
        use_nvme = (
            kind == "file"
            and _nvme_nodes_fit(
                agreed,
                has_col=6,
                free_col=7,
                promised_col=8,
                host_col=4,
                per_dev_bytes=self.nbytes,
                devs_col=5,
            )
        )
        if use_nvme:
            self.dir = Path(nvme_cand) / "streamed_bank"
            self._io_path = str(self.dir)
            self._promised_dev = nvme_dev
            shared_fs = False
        self._shared_fs = bool(shared_fs)
        world_eff = max(int(mesh.devices.size), int(agreed.shape[0]))
        self._store_dir = (
            Path(sharded_scratch_subdir(str(self.dir), world=world_eff, is_shared=shared_fs))
            if kind == "file" else self.dir
        )
        self.seconds, self.bounced, self.rereads = dict(write=0., read=0., wait=0.), 0, 0
        self._ahead, self._free, self._checks, self._read_error = {}, [], [], None
        self.digests = {d: np.zeros((self.n_out, len(self.shapes), self.q), np.uint64) for d in self.devices}
        self.written = np.zeros((self.n_out, len(self.shapes)), bool)
        self._host_promise_committed = np.zeros((self.n_out, len(self.shapes)), bool)
        self.stores, self._inflight = {}, deque()
        self._write_bufs = []
        self._row_scratch_lock = threading.Lock()
        self._row_scratch_pool: list[mmap.mmap] = []
        self._pool = None
        self._pool_acquired = False
        self._io_threads = capped_stripe_workers(IO_THREADS, path=(self._store_dir if kind == "file" else None))
        error = None
        try:
            if kind == "file":
                if not use_nvme:
                    if shared_fs:
                        free, promised = int(agreed[0, 1]), int(agreed[:, 2].sum())
                        need = self.nbytes * int(mesh.devices.size)
                        if free >= 0 and need + promised > free:
                            raise OSError(
                                errno.ENOSPC,
                                f"GATE streamed_bank_capacity: {need} bytes over every "
                                f"rank, {free} free less {promised} promised",
                            )
                    else:
                        by_host: dict[int, list] = {}
                        for row in agreed:
                            by_host.setdefault(int(row[4]), []).append(row)
                        for host_rows in by_host.values():
                            node_frees = [int(r[1]) for r in host_rows if int(r[1]) >= 0]
                            node_free = min(node_frees) if node_frees else -1
                            node_promised = sum(int(r[2]) for r in host_rows)
                            node_devs = sum(int(r[5]) for r in host_rows)
                            node_need = self.nbytes * node_devs
                            if node_free >= 0 and node_need + node_promised > node_free:
                                raise OSError(
                                    errno.ENOSPC,
                                    f"GATE streamed_bank_capacity: {node_need} bytes on node "
                                    f"({node_devs} local device(s)), {node_free} free less "
                                    f"{node_promised} promised",
                                )
                os.makedirs(self._store_dir, exist_ok=True)
                _register_shard_bucket_for_atexit(str(self._store_dir))
            for d in self.devices:
                self.stores[d] = _Store(
                    self._store_dir / f"{label}.{d.id:05d}",
                    self.nbytes,
                    kind,
                    record_bytes=self.S,
                    shared_fs=shared_fs,
                    tmp_dir=(root_str if root else None),
                )
        except BaseException as exc:
            error = exc
        try:
            agree_io_error(error, path=self.dir, stage="streamed_bank.create")
            self.fits = True
        except RuntimeError as exc:
            self._refused = str(exc)
            self._close_stores()
            self.fits = False
        if self.fits:
            pool_err: BaseException | None = None
            try:
                use_nvme_pool = (kind == "file") and (not shared_fs)
                self._pool = (
                    acquire_shared_nvme_stripe_pool(path=self._store_dir)
                    if use_nvme_pool
                    else acquire_shared_stripe_pool()
                )
                self._pool_acquired = True
            except BaseException as exc:
                pool_err = exc
            try:
                agree_io_error(pool_err, path=self.dir, stage="streamed_bank.pool")
            except BaseException:
                if self._pool_acquired:
                    self._pool_acquired = False
                    self._pool = None
                    release_shared_stripe_pool()
                self._close_stores()
                raise
        with _PROMISE_LOCK:
            self.promised = (self.nbytes * sum(not s.reserved for s in self.stores.values())
                             if kind == "file" else 0)
            _PROMISED[0] += self.promised
            _adjust_dev_promised_locked(self._promised_dev, self.promised)
        self._host_promise_state: list[int] | None = None
        self._host_promise_finalizer = None
        if self.fits and kind == "host" and self.nbytes > 0 and self.stores:
            host_total = int(self.nbytes) * len(self.stores)
            self._host_promise_state = [host_total]
            adjust_host_promised(host_total)
            self._host_promise_finalizer = weakref.finalize(
                self, _release_host_promise_state, self._host_promise_state,
            )

    @property
    def _error(self) -> BaseException | None:
        return self.current_io_error()

    @_error.setter
    def _error(self, value: BaseException | None) -> None:
        with self._io_lock:
            self._io_err = value

    @property
    def _released(self) -> bool:
        return self._io_closed

    @_released.setter
    def _released(self, value: bool) -> None:
        self._io_closed = bool(value)

    def __exit__(self, exc_type, exc, tb):
        self.release(context_error=exc)
        return False

    def receipt(self):
        return dict(tier=self.kind, bytes_per_rank=self.nbytes, outputs=self.n_out,
                    segments=len(self.shapes), record_bytes=list(self.records),
                    direct_io=all(s.direct for s in self.stores.values()))

    def put(self, p, carry, outputs):
        """Store segment ``p``: carry row ``r`` as output ``o`` for each ``(r, o)``.

        All JAX/PJRT dispatches and D2H staging run strictly on the calling
        (main) thread; ``bank-io`` worker threads execute ONLY pure-host
        ``os.pwrite`` (or host buffer copies) on staged buffers so XLA/PJRT
        is never touched from a background thread.  Any I/O worker failure is
        captured into sticky ``self._error`` and agreed across ranks in
        :meth:`commit`.
        """
        # Writes invalidate anything read ahead.
        self._drop_ahead()
        if not self.fits:
            # Agreed on every rank at creation, so every rank refuses here alike.
            raise RuntimeError(f"GATE streamed_bank_capacity: store {self.label} was refused at "
                               f"creation and cannot be written: {self._refused}")
        started = time.monotonic()
        outputs = tuple((int(r), int(o)) for r, o in outputs)
        digest = _record_digests(self.mesh, tuple(carry.shape))(carry)
        if self.kind == "host":
            self._put_host_direct(p, carry, digest, outputs)
        else:
            work = self._pieces(p, carry, outputs)
            self._stage_and_submit_segment(p, carry, digest, outputs, work)
        self.seconds["write"] += time.monotonic() - started

    def _put_host_direct(self, p, carry, digest, outputs) -> None:
        """Direct D2H into anonymous host mmap for ``kind='host'`` (zero 64 MiB ``_piece`` storms).

        Moves each addressable shard in one D2H transfer when ``<= _HOST_DIRECT_CAP_BYTES``
        (zero XLA slice/pad compiles and zero extra device temporary), or in bounded
        ``<= _HOST_DIRECT_CAP_BYTES`` strips via :func:`iter_device_shard_strips` when larger,
        copying directly into ``store.view`` via multi-threaded :func:`_parallel_copy_2d`.
        """
        from ._slab_io_contig import iter_device_shard_strips

        rows_p, cols_p = self.shapes[p]
        raw_bytes = 16 * self.q * rows_p * cols_p
        rec_bytes = self.records[p]
        start_p = self.starts[p]
        n_rows_carry = int(carry.shape[0])

        contig_runs: list[tuple[int, int, int]] | None = None
        if len(self.shapes) == 1 and raw_bytes == rec_bytes and outputs:
            contig_runs = []
            i = 0
            while i < len(outputs):
                j = i + 1
                while (
                    j < len(outputs)
                    and outputs[j][0] == outputs[j - 1][0] + 1
                    and outputs[j][1] == outputs[j - 1][1] + 1
                ):
                    j += 1
                contig_runs.append((outputs[i][0], outputs[i][1], j - i))
                i = j

        wrote_ok = self.current_io_error() is None
        try:
            if wrote_ok and raw_bytes > 0 and outputs:
                cap = int(_HOST_DIRECT_CAP_BYTES)
                strip_cap = min(64 << 20, cap)
                for shard in carry.addressable_shards:
                    store = self.stores[shard.device]
                    if store.view is None:
                        raise OSError(errno.EBADF, f"GATE streamed_bank: host store {store.path} is closed")
                    sdata = shard.data
                    shard_bytes = n_rows_carry * raw_bytes
                    if shard_bytes <= cap:
                        raw = np.asarray(sdata)
                        if raw.dtype != np.complex128 or not raw.flags.c_contiguous:
                            raw = np.ascontiguousarray(raw, dtype=np.complex128)
                        src_u8 = raw.view(np.uint8).reshape(n_rows_carry, raw_bytes)
                        if contig_runs is not None:
                            for r0, o0, count in contig_runs:
                                off = o0 * self.S
                                _parallel_copy_2d(
                                    store.view[off : off + count * self.S],
                                    src_u8[r0 : r0 + count].ravel(),
                                )
                        else:
                            for row, o in outputs:
                                off = o * self.S + start_p
                                _parallel_copy_2d(
                                    store.view[off : off + raw_bytes],
                                    src_u8[row],
                                )
                                if rec_bytes > raw_bytes:
                                    store.view[off + raw_bytes : off + rec_bytes] = 0
                        del src_u8, raw
                    else:
                        is_cpu_dev = getattr(shard.device, "platform", "cpu") == "cpu"
                        active_rows = frozenset(int(r) for r, _ in outputs)
                        row_filter = lambda pos_t, sub_cnt: any(
                            r in active_rows
                            for r in range(int(pos_t[0]), int(pos_t[0]) + int(sub_cnt[0]))
                        )
                        for _c_idx, _n_chunks, pos_t, sub_cnt, host_chunk in iter_device_shard_strips(
                            sdata,
                            strip_cap_bytes=strip_cap,
                            dtype=np.complex128,
                            is_cpu=is_cpu_dev,
                            chunk_filter=row_filter,
                        ):
                            r0, q0, i0, j0 = (int(v) for v in pos_t)
                            dr, dq, di, dj = (int(v) for v in sub_cnt)
                            matched = [(row, o) for row, o in outputs if r0 <= row < r0 + dr]
                            if not matched:
                                del host_chunk
                                continue
                            whole_record = (
                                q0 == 0 and i0 == 0 and j0 == 0
                                and dq == self.q and di == rows_p and dj == cols_p
                            )
                            if whole_record:
                                chunk_c = (
                                    host_chunk
                                    if (host_chunk.dtype == np.complex128 and host_chunk.flags.c_contiguous)
                                    else np.ascontiguousarray(host_chunk, dtype=np.complex128)
                                )
                                chunk_u8 = chunk_c.view(np.uint8).reshape(dr, raw_bytes)
                                for row, o in matched:
                                    off = o * self.S + start_p
                                    _parallel_copy_2d(
                                        store.view[off : off + raw_bytes],
                                        chunk_u8[row - r0],
                                    )
                                del chunk_u8, chunk_c
                            else:
                                for row, o in matched:
                                    off = o * self.S + start_p
                                    dst_3d = (
                                        store.view[off : off + raw_bytes]
                                        .view(np.complex128)
                                        .reshape(self.q, rows_p, cols_p)
                                    )
                                    _parallel_copy_2d(
                                        dst_3d[q0 : q0 + dq, i0 : i0 + di, j0 : j0 + dj],
                                        host_chunk[row - r0, :dq, :di, :dj],
                                    )
                            del host_chunk
                        if rec_bytes > raw_bytes:
                            for _, o in outputs:
                                off = o * self.S + start_p
                                store.view[off + raw_bytes : off + rec_bytes] = 0
        except (OSError, MemoryError) as exc:
            wrote_ok = False
            self.record_io_error(exc)

        if wrote_ok and self.current_io_error() is None:
            digests = {s.device: np.asarray(s.data)[0, 0] for s in digest.addressable_shards}
            for d in self.devices:
                for row, o in outputs:
                    self.digests[d][o, p] = digests[d][row]
            unique_os = {o for _, o in outputs}
            newly_committed = [o for o in unique_os if not self._host_promise_committed[o, p]]
            for o in unique_os:
                self.written[o, p] = True
                self._host_promise_committed[o, p] = True
            if newly_committed and self._host_promise_state is not None:
                committed_b = len(newly_committed) * int(self.records[p]) * len(self.devices)
                with _HOST_PROMISE_LOCK:
                    dec = min(committed_b, int(self._host_promise_state[0]))
                    if dec > 0:
                        self._host_promise_state[0] -= dec
                        _HOST_PROMISED[0] = max(0, _HOST_PROMISED[0] - dec)

    def _pieces(self, p, carry, outputs):
        """``[(compiled, row, o, a), ...]``: every piece of segment ``p`` and its program."""
        length16 = self.q * self.shapes[p][0] * self.shapes[p][1]
        step16, record16, work = self.piece // 16, self.records[p] // 16, []
        shape, sharding = tuple(carry.shape), carry.sharding
        rec_bytes = 16 * record16
        run_cap = max(int(self.piece), 256 << 20)
        has_contig = any(
            outputs[k][0] == outputs[k - 1][0] + 1 and outputs[k][1] == outputs[k - 1][1] + 1
            for k in range(1, len(outputs))
        )
        if len(self.shapes) == 1 and rec_bytes > 0 and (
            rec_bytes <= self.piece // 2
            or (has_contig and rec_bytes <= run_cap // 2)
        ):
            # Coalesce contiguous records of a one-segment store up to 256 MiB
            # (e.g. eight 49-52 MB Wc/dWc_ds records -> two balanced 4-record runs).
            per = max(1, run_cap // rec_bytes)
            i = 0
            while i < len(outputs):
                run_end = i + 1
                while (
                    run_end < len(outputs)
                    and outputs[run_end][0] == outputs[run_end - 1][0] + 1
                    and outputs[run_end][1] == outputs[run_end - 1][1] + 1
                ):
                    run_end += 1
                run_len = run_end - i
                n_chunks = -(-run_len // per)
                step_rows = -(-run_len // n_chunks)
                pos = i
                while pos < run_end:
                    cnt = min(step_rows, run_end - pos)
                    work.append((
                        _compiled_program(_record_run, self.mesh, shape, sharding, 1, cnt, record16),
                        outputs[pos][0], outputs[pos][1], None,
                    ))
                    pos += cnt
                i = run_end
            return work
        for row, o in outputs:
            for a in range(0, length16, step16):
                n16 = min(step16, length16 - a)
                work.append((_compiled_program(_piece, self.mesh, shape, sharding, 2, n16,
                                               padded(16 * n16, self.align) // 16), row, o, a))
        return work

    def _borrow_aligned_write_buf(self, nbytes: int) -> mmap.mmap:
        for i, buf in enumerate(self._write_bufs):
            if len(buf) >= nbytes:
                return self._write_bufs.pop(i)
        return _aligned(nbytes)

    def _land_host_piece(self, entries) -> None:
        """Pure-host I/O task executed on ``bank-io`` worker threads (ZERO JAX/PJRT)."""
        for store, view, offset, nbytes in entries:
            store.write(view, offset)
            # Written bytes are in the quota's used count now: they leave the promise
            # (else a later store's probe counts them twice, Ni 20³ P64 map 1).
            with _PROMISE_LOCK:
                done = min(nbytes, self.promised)
                self.promised -= done
                _PROMISED[0] -= done
                _adjust_dev_promised_locked(self._promised_dev, -done)

    def _stage_and_submit_segment(self, p, carry, digest, outputs, work) -> None:
        """Stage every piece on the main thread and submit pure-host writes to ``_pool``."""
        stage_ok = self.current_io_error() is None
        try:
            piece_cap = max(1, int(self.piece))
            if len(self.shapes) == 1 and work and work[0][3] is None:
                piece_cap = max(piece_cap, min(256 << 20, max(1, len(outputs)) * self.S))
            max_inflight = max(2, min(int(PIECES_IN_FLIGHT), max(2, (512 << 20) // piece_cap)))
            for program, row, o, a in work:
                # Bound staged host RAM and concurrent OST writes per rank.
                while len(self._inflight) >= max_inflight:
                    self._retire()
                # Main-thread JAX dispatch + synchronous D2H copy (never off-thread!).
                host = (program(carry, np.int64(row)) if a is None
                        else program(carry, np.int64(row), np.int64(a)))
                if self.current_io_error() is not None:
                    del host
                    continue
                a_off = 0 if a is None else int(a)
                file_offset = int(o) * self.S + self.starts[p] + 16 * a_off
                entries = []
                held_mmaps = []
                stage_failed = False
                try:
                    for shard in host.addressable_shards:
                        store = self.stores[shard.device]
                        is_cpu_dev = getattr(shard.device, "platform", "cpu") == "cpu"
                        if store.direct:
                            source = np.asarray(shard.data).reshape(-1).view(np.uint8)
                            nbytes = int(len(source))
                            buf = self._borrow_aligned_write_buf(nbytes)
                            held_mmaps.append(buf)
                            _parallel_copy_2d(np.frombuffer(buf, np.uint8, count=nbytes), source)
                            view = memoryview(buf)[:nbytes]
                        else:
                            # Zero-copy on GPU when C-contiguous; threaded _parallel_copy_2d on CPU
                            # so ``host`` can be freed immediately without aliasing live XLA buffers.
                            owned = detach_host_array(shard.data, is_cpu=is_cpu_dev).reshape(-1).view(np.uint8)
                            nbytes = int(len(owned))
                            view = memoryview(owned)
                        entries.append((store, view, file_offset, nbytes))
                except (OSError, MemoryError) as exc:
                    for buf in held_mmaps:
                        self._write_bufs.append(buf)
                    self.record_io_error(exc)
                    stage_failed = True
                    stage_ok = False
                except BaseException:
                    for buf in held_mmaps:
                        self._write_bufs.append(buf)
                    raise
                finally:
                    del host
                if stage_failed:
                    continue
                try:
                    fut = self._pool.submit(self._land_host_piece, entries)
                except (OSError, MemoryError) as exc:
                    for buf in held_mmaps:
                        self._write_bufs.append(buf)
                    self.record_io_error(exc)
                    stage_ok = False
                    continue
                except BaseException:
                    for buf in held_mmaps:
                        self._write_bufs.append(buf)
                    raise
                self._inflight.append((fut, held_mmaps))
            if stage_ok and self.current_io_error() is None:
                digests = {s.device: np.asarray(s.data)[0, 0] for s in digest.addressable_shards}
                for d in self.devices:
                    for row, o in outputs:
                        self.digests[d][o, p] = digests[d][row]
                for _, o in outputs:
                    self.written[o, p] = True
        except BaseException:
            # Drain all already-submitted bank-io futures before unwinding so no
            # worker touches stores or pooled mmaps concurrently with teardown.
            if self._inflight:
                _futures_wait([f for f, _ in self._inflight])
                while self._inflight:
                    self._retire()
            raise

    def _retire(self):
        started = time.monotonic()
        fut, held_mmaps = self._inflight.popleft()
        try:
            fut.result()
        except BaseException as exc:
            # The agreed refusal carries the message and the innermost frame (stdout
            # may be routed away on a production rank).
            frame = traceback.extract_tb(exc.__traceback__)[-1] if exc.__traceback__ else None
            where = f" [{Path(frame.filename).name}:{frame.lineno} in {frame.name}]" if frame else ""
            self.record_io_error(RuntimeError(f"{type(exc).__name__}: {exc}{where}"))
        finally:
            for buf in held_mmaps:
                self._write_bufs.append(buf)
        self.seconds["wait"] += time.monotonic() - started

    def reset_group(self) -> None:
        """Reset per-group write tracking (``written`` bitmask, digests, checks, and read-ahead) for multi-group reuse."""
        while self._inflight:
            self._retire()
        self._drop_ahead()
        checks, self._checks = self._checks, []
        for _, _, dig in checks:
            safe_delete(dig)
        self.written[:] = False
        for arr in self.digests.values():
            arr.fill(0)

    def commit(self):
        while self._inflight:
            self._retire()
        extra_err: BaseException | None = None
        try:
            for store in self.stores.values():
                store.flush_eviction()
        except BaseException as exc:
            extra_err = exc
            self.record_io_error(exc)
        self.agree_io("commit", extra_error=extra_err)

    def agree_reads(self, stage: str = "read") -> None:
        """Collectively agree any latched deferred read error across all ranks."""
        err = self.check_reads()
        if err is not None:
            self.record_io_error(err)
        self.agree_io(stage)

    def reader(self, spans, run=None, *, agree: bool = True):
        """Each ``(o0, o1)`` or ``(o0, o1, (qa, qb))`` of ``spans`` in turn as one device array
        ``[o1-o0, q, ...]`` (``q = qb - qa`` for a q span), verified and agreed on every rank.

        Agrees read errors across all ranks BEFORE yielding every span so a single-rank read
        fault can never yield silent rank-divergent zeros into downstream collective steps.
        When ``agree=True`` (default), performs one agreed retry on transient read failure
        before refusing. ``run(program, *args)``, if given, runs each span's unpack program."""
        spans = [(((int(s[0]), int(s[1])),), None if len(s) < 3 or s[2] is None
                  else (int(s[2][0]), int(s[2][1]))) for s in spans]
        n_spans = len(spans)
        try:
            for i, (runs, q_span) in enumerate(spans):
                started = time.monotonic()
                value = self.read_runs(runs, q_span, then=spans[i + 1] if i + 1 < n_spans else None, run=run)
                try:
                    if agree:
                        try:
                            agree_io_error(self.check_reads(), path=self.dir, stage="streamed_bank.read")
                        except RuntimeError:
                            # One agreed re-read, with no read-ahead, before refusing: a stale or
                            # transient read recovers; bytes that never landed refuse again.
                            self.rereads += 1
                            self._drop_ahead()
                            safe_delete(value)
                            value = None
                            value = self.read_runs(runs, q_span, run=run)
                            agree_io_error(self.check_reads(), path=self.dir, stage="streamed_bank.reread")
                    else:
                        local_err = self.check_reads()
                        if local_err is not None:
                            self.record_io_error(local_err)
                        batch_err = self.current_io_error()
                        try:
                            agree_io_error(batch_err, path=self.dir, stage="streamed_bank.read")
                        finally:
                            if batch_err is not None:
                                self.clear_io_error(batch_err)
                except BaseException:
                    safe_delete(value)
                    raise
                self.seconds["read"] += time.monotonic() - started
                # Handed over, not kept: a suspended frame holding ``value`` kept each span
                # alive beside the caller's next phase (3.6 GB/rank of moments at N_mu 30k).
                held = [value]
                del value
                yield held.pop()
        finally:
            self._drop_ahead()

    def read_runs(self, runs, q_span=None, then=None, run=None):
        """Outputs of every run ``[(o0, o1), ...]`` as one device array ``[Σ(o1-o0), q, ...]``,
        or only rows ``q_span = (qa, qb)`` of each record (``q = qb - qa``). Every run's preads
        are in flight together on the I/O threads, then one placement and one unpack.
        ``then = (runs, q_span)`` names the caller's next read; its preads start now (at most
        two guesses held). Failures and digest checks wait for :meth:`check_reads`, which the
        caller agrees across ranks before it uses the value."""
        runs = tuple((int(a), int(b)) for a, b in runs)
        q_span = None if q_span is None or tuple(q_span) == (0, self.q) else tuple(int(v) for v in q_span)
        key, started = (runs, q_span), time.monotonic()
        start_err: BaseException | None = None
        cached = self._ahead.pop(key, None)
        if cached is not None:
            local, futures = cached
        else:
            try:
                local, futures = self._start(*key)
            except BaseException as exc:  # noqa: BLE001
                local, futures = {}, ()
                start_err = exc
                self._read_error = self._read_error or exc
        for future in futures:
            try:
                future.result()
            except BaseException as exc:
                self._read_error = self._read_error or OSError(
                    f"GATE streamed_bank: {self.label} outputs {list(runs)} rows {q_span} unread: {exc!r}")
        self.seconds["wait"] += time.monotonic() - started
        if start_err is None and then is not None and self.kind != "host":
            ahead = (tuple((int(a), int(b)) for a, b in then[0]),
                     None if then[1] is None or tuple(then[1]) == (0, self.q) else tuple(int(v) for v in then[1]))
            if ahead not in self._ahead:
                while len(self._ahead) >= 2:
                    self._settle(self._ahead.pop(next(iter(self._ahead))))
                try:
                    self._ahead[ahead] = self._start(*ahead)
                except BaseException as exc:  # noqa: BLE001
                    start_err = exc
                    self._read_error = self._read_error or exc
        qa, qb = (0, self.q) if q_span is None else q_span
        records16 = tuple((qb - qa) * r * c for r, c in self.shapes)
        n_out = sum(b - a for a, b in runs)
        count = n_out * sum(records16) if q_span is not None else n_out * self.S // 16
        if start_err is None and any(d not in local for d in self.devices):
            self._settle((local, ()))
            start_err = self._read_error or OSError(
                f"GATE streamed_bank: {self.label} outputs {list(runs)} rows {q_span} start failed"
            )
            local = {}
        elif start_err is not None and local:
            self._settle((local, ()))
            local = {}
        # Deadlock-free single-agreement path: on any rank-local _start() failure,
        # latch into _read_error and feed exact-shape zeros into _unpack so ALL ranks
        # compile and execute _unpack in lockstep, then agree once in reader()'s
        # `streamed_bank.read` (preserving retry recovery while cutting KV rounds 50%).
        if start_err is not None:
            self._read_error = self._read_error or start_err
            zeros_local = np.zeros((1, 1, count), dtype=np.complex128)
            flat = jax.make_array_from_callback(
                (int(self.mesh.shape["x"]), int(self.mesh.shape["y"]), count),
                NamedSharding(self.mesh, P("x", "y", None)),
                lambda _i: zeros_local,
            )
            flat.block_until_ready()
        else:
            flat = jax.make_array_from_callback(
                (int(self.mesh.shape["x"]), int(self.mesh.shape["y"]), count),
                NamedSharding(self.mesh, P("x", "y", None)),
                lambda i: self._own(np.frombuffer(local[self._cell[(i[0].start or 0, i[1].start or 0)]],
                                                  np.complex128, count))[None, None])
            flat.block_until_ready()        # the staging buffer is reused after this
            self._settle((local, ()))
        unpack = _unpack(self.mesh, n_out, qb - qa, self.shapes, self.rects, self.tile,
                         records16 if q_span is not None else tuple(r // 16 for r in self.records))
        value, digest = unpack(flat) if run is None else run(unpack, flat)
        self._checks.append((runs, (qa, qb), digest))
        return value

    def check_reads(self):
        """This rank's first failure among the reads since the last call, else ``None``
        (not agreed: the caller agrees once for every store it read)."""
        error, self._read_error = self._read_error, None
        checks, self._checks = self._checks, []
        try:
            for runs, (qa, qb), digest in checks:
                where = f"{self.label} outputs {list(runs)} rows [{qa}, {qb})"
                if not self.unwritten_zero and not all(self.written[a:b].all() for a, b in runs):
                    raise OSError(f"GATE streamed_bank: {where} were not all written")
                for shard in digest.addressable_shards:
                    expected = np.concatenate([self.digests[shard.device][a:b, :, qa:qb] for a, b in runs])
                    if not np.array_equal(np.asarray(shard.data)[0, 0], expected):
                        raise OSError(f"GATE streamed_bank: {where} do not match their write digests")
        except BaseException as exc:
            error = error or exc
        return error

    def _start(self, runs, q_span=None):
        """Start the preads of ``runs`` (rows ``q_span`` of each record, else whole records):
        ``({device: staging bytes}, futures)``."""
        if q_span is None:
            jobs = [(o0 * self.S + k, min(self.piece, (o1 - o0) * self.S - k))
                    for o0, o1 in runs for k in range(0, (o1 - o0) * self.S, self.piece)]
        else:
            # One aligned superset read per record segment, its rows copied out on the host.
            qa, qb = q_span
            jobs = [(o * self.S + self.starts[s] + qa * r * c * 16, (qb - qa) * r * c * 16)
                    for o0, o1 in runs for o in range(o0, o1) for s, (r, c) in enumerate(self.shapes)]
        n, local, futures = sum(length for _, length in jobs), {}, []
        tasks: list[tuple] = []
        try:
            for d in self.devices:
                store = self.stores[d]
                if store.host is not None:
                    if not jobs:
                        local[d] = store.view[0:0]
                    elif len(jobs) == 1:
                        first, length = jobs[0]
                        local[d] = store.view[first:first + length]
                    elif all(jobs[i][0] + jobs[i][1] == jobs[i + 1][0] for i in range(len(jobs) - 1)):
                        first = jobs[0][0]
                        local[d] = store.view[first:first + n]
                    else:
                        local[d] = np.concatenate([store.view[first:first + length] for first, length in jobs])
                    continue
                fit = [i for i, buf in enumerate(self._free) if len(buf) >= n]
                buf = self._free.pop(fit[0]) if fit else _aligned(n)
                local[d], target, at = buf, memoryview(buf), 0
                for first, length in jobs:
                    if q_span is None:
                        tasks.append((store.read, (target[at:at + length], first)))
                    else:
                        tasks.append((self._read_rows, (store, target[at:at + length], first)))
                    at += length
            max_workers = max(1, int(self._io_threads))
            if len(tasks) <= max_workers:
                work_items = list(tasks)
            else:
                def _run_read_bucket(items):
                    for fn, fn_args in items:
                        fn(*fn_args)

                buckets: list[list[tuple]] = [[] for _ in range(max_workers)]
                for idx, task in enumerate(tasks):
                    buckets[idx % max_workers].append(task)
                work_items = [
                    bucket[0] if len(bucket) == 1 else (_run_read_bucket, (bucket,))
                    for bucket in buckets if bucket
                ]
            for fn, fn_args in work_items:
                futures.append(self._pool.submit(fn, *fn_args))
        except BaseException as exc:
            self._read_error = self._read_error or exc
            if futures:
                _futures_wait(futures)
                futures = []
            self._free.extend(buf for buf in local.values() if isinstance(buf, mmap.mmap))
            local = {}
        return local, futures

    def _borrow_row_scratch(self, nbytes: int) -> mmap.mmap:
        """Borrow a tracked aligned mmap of at least ``nbytes`` bytes (closed on ``release()``)."""
        with self._row_scratch_lock:
            for i, buf in enumerate(self._row_scratch_pool):
                if not buf.closed and len(buf) >= nbytes:
                    return self._row_scratch_pool.pop(i)
            if self._row_scratch_pool:
                old = self._row_scratch_pool.pop()
                if not old.closed:
                    old.close()
        return _aligned(nbytes)

    def _return_row_scratch(self, buf: mmap.mmap) -> None:
        with self._row_scratch_lock:
            if self._released:
                if not buf.closed:
                    buf.close()
            else:
                self._row_scratch_pool.append(buf)

    def _read_rows(self, store, target, first):
        """Bytes ``[first, first + len(target))`` of ``store``, read directly when buffered
        or through a tracked per-bank aligned superset mmap when ``O_DIRECT`` is active."""
        if not store.direct:
            store.read(target, first)
            return
        lo, hi = first // self.align * self.align, padded(first + len(target), self.align)
        run = self._borrow_row_scratch(hi - lo)
        try:
            store.read(memoryview(run)[:hi - lo], lo)
            target[:] = memoryview(run)[first - lo:first - lo + len(target)]
        finally:
            self._return_row_scratch(run)

    def _own(self, rows):
        # A CPU device may alias host memory; the staging buffer is reused.
        return rows.copy() if self.devices[0].platform == "cpu" else rows

    def _drop_ahead(self):
        while self._ahead:
            self._settle(self._ahead.popitem()[1])

    def _settle(self, entry):
        """Wait out an entry's preads and keep its staging buffers for reuse."""
        local, futures = entry
        for future in futures:
            try:
                future.result()
            except BaseException:
                pass                    # a guess nobody read
        self._free += [buf for buf in local.values() if isinstance(buf, mmap.mmap)]

    def release_slab(self, q_span=None, *, runs=None) -> int:
        """Advise the OS (``MADV_DONTNEED``) to reclaim physical RAM for consumed host slabs.

        Accepts either ``runs=[(o0, o1), ...]`` (output-index ranges, e.g.
        ``ResidentBankPayload``'s ``lead * nq + q`` layout) or ``q_span=(qa, qb)``
        (row spans across all outputs of a multi-q ``StreamedBank``).  No-op on
        file-backed or released stores.
        """
        if self._released or self.kind != "host":
            return 0
        self._drop_ahead()
        if runs is not None:
            ranges = [
                (int(o0) * self.S, (int(o1) - int(o0)) * self.S)
                for o0, o1 in runs if int(o1) > int(o0)
            ]
        elif q_span is not None:
            qa, qb = max(0, int(q_span[0])), min(self.q, int(q_span[1]))
            if qb <= qa:
                return 0
            if qa == 0 and qb == self.q:
                ranges = [(0, self.nbytes)]
            else:
                ranges = [
                    (o * self.S + self.starts[s] + qa * r * c * 16, (qb - qa) * r * c * 16)
                    for o in range(self.n_out)
                    for s, (r, c) in enumerate(self.shapes)
                ]
        else:
            return 0
        freed = 0
        for store in self.stores.values():
            for off, length in ranges:
                freed += store.advise_dontneed(off, length)
        return freed

    def _drain_io_workers(self) -> None:
        while self._inflight:
            self._retire()
        self._drop_ahead()
        if self._read_error is not None:
            self.record_io_error(self._read_error)

    def _release_io_resources(self) -> None:
        self._pool = None
        if getattr(self, "_pool_acquired", False):
            self._pool_acquired = False
            release_shared_stripe_pool()
        write_bufs, self._write_bufs = self._write_bufs, []
        for buf in write_bufs:
            if isinstance(buf, mmap.mmap) and not buf.closed:
                buf.close()
        free, self._free = self._free, []
        for buf in free:
            if isinstance(buf, mmap.mmap) and not buf.closed:
                buf.close()
        with self._row_scratch_lock:
            row_bufs, self._row_scratch_pool = self._row_scratch_pool, []
        for buf in row_bufs:
            if isinstance(buf, mmap.mmap) and not buf.closed:
                buf.close()
        self._close_stores()

    def release(
        self,
        *,
        suppress_error: bool = False,
        context_error: BaseException | None = None,
        agree: bool | None = None,
    ):
        self.close(
            context_error=context_error,
            agree=agree,
            suppress_error=suppress_error,
            stage="release",
        )

    def _close_stores(self):
        with _PROMISE_LOCK:
            rem = getattr(self, "promised", 0)
            _PROMISED[0] = max(0, _PROMISED[0] - rem)
            _adjust_dev_promised_locked(getattr(self, "_promised_dev", None), -rem)
            self.promised = 0
        hp_state = getattr(self, "_host_promise_state", None)
        if hp_state is not None:
            _release_host_promise_state(hp_state)
        hp_fin = getattr(self, "_host_promise_finalizer", None)
        if hp_fin is not None:
            hp_fin.detach()
        stores, self.stores = self.stores, {}
        for store in stores.values():
            store.close()


