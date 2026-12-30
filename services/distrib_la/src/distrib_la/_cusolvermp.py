"""cuSOLVERMp FFI backend — CUDA distributed dense linear algebra.

Ported from LORRAX ``src/ffi/cusolvermp/{context,eigh,batched}.py`` at
96a6399 and merged into ONE backend module, which is the shape
:mod:`._scalapack` already had (wave-2,
``ffi_layout.md`` §3/§6).  Nothing is renamed; the FFI target strings and
the C++ handler symbols are FROZEN (invariant 1).

**NOT a deletion candidate.**  ``ffi_layout.md`` §5 once listed cuSOLVERMp
for removal; the phase charter overturned that ruling and the premises are
measurably false — zero ``src/`` vendor imports, and the preconditions the old ruling named were never met.

Section docstrings from the merged modules follow inline.
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import ctypes
import logging
import math
import sys
import threading
from dataclasses import dataclass
from functools import partial
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from distrib_la import loader
from distrib_la._collectives import broadcast_bytes
from distrib_la._cyclic import cyclic_to_block, largest_divisor, pad_with_sentinels
from jax import shard_map
from distrib_la.resolve import mesh_key, mesh_platform

#: ``distrib_la`` is independently installable: it logs on the ``lorrax.`` namespace directly.
_LOG = logging.getLogger("lorrax.distrib_la")

__all__ = [
    "CusolverMpBatchedLowerL",
    "batched_distributed_cholesky",
    "batched_distributed_eigh",
    "batched_distributed_potrs",
    "batched_distributed_solve_lu",
    "cholesky_handle_to_natural_L",
    "cholesky_handle_to_relabeled_L",
    "potrf_effective_block",
    "potrf_relabel_block",
    "potrf_padded_tile",
    "potrs_padded_rhs",
    "distributed_eigh",
    "context_key",
    "ensure_traced_contexts",
    "get_or_init_context",
    "has_context",
    "is_pricing_only",
    "pricing_only",
    "record_traced_contexts",
    "release_cusolvermp_workspace",
]

# =========================================================================
#  Context lifecycle  (merged from cusolvermp/context.py)
# =========================================================================
"""Per-process singleton context for cuSOLVERMp.

A cuSOLVERMp session bundles (NCCL comm, CUDA stream, handle, grid,
workspace).  We lazily build one per (mesh shape, layout) key and cache
it for the life of the process.  Torn down by ``atexit``.

Cross-process bootstrap
-----------------------
cuSOLVERMp needs its own NCCL communicator.  We build it via:

    rank 0 :  ncclGetUniqueId     -> 128 raw bytes
    all    :  broadcast_bytes     -> the jax distributed KV store
    each   :  ncclCommInitRank

which re-uses the KV store ``jax.distributed.initialize()`` already put in
place.  ``broadcast_bytes`` and not ``multihost_utils.broadcast_one_to_all``
because the latter promotes ``uint8`` to ``uint64`` under x64 and scrambles
the payload (see :mod:`distrib_la._collectives`).
"""

# (p, q, layout) is the unique identity of a grid.  Reusing the same
# context across calls with matching (p, q) is fine; cusolverMp grids are
# reusable.
MeshKey = Tuple[int, int, bool]

_CTX_LOCK = threading.Lock()
_CTX_CACHE: Dict[MeshKey, int] = {}
#: (p, q, layout) -> the context's FFI ``ctx_key`` (loader.context_key).
_CTX_KEYS: Dict[MeshKey, int] = {}
_PRICING_TLS = threading.local()


@contextmanager
def pricing_only():
    """Suppress live NCCL/cuSOLVERMp context creation while compiling for pricing only."""
    prev = getattr(_PRICING_TLS, "depth", 0)
    _PRICING_TLS.depth = prev + 1
    try:
        yield
    finally:
        _PRICING_TLS.depth = prev


def is_pricing_only() -> bool:
    """True when the current thread is inside :func:`pricing_only`."""
    return getattr(_PRICING_TLS, "depth", 0) > 0


def is_recording_traced_contexts() -> bool:
    """True when the current thread is inside :func:`record_traced_contexts`."""
    return bool(getattr(_PRICING_TLS, "recorders", None))


@contextmanager
def record_traced_contexts():
    """Record distributed contexts referenced during tracing/lowering without opening them.

    Nesting-safe and thread-local.  Yields a ``list[tuple[Mesh, bool]]`` populated
    with ``(mesh, col_major)`` pairs for cuSOLVERMp contexts (and ``(mesh, None)``
    entries for ScaLAPACK/ELPA mesh contexts) referenced while active.  Suppresses
    live ``get_or_init_context`` bootstrap during ``.lower()`` / ``.compile()`` and
    returns the pure deterministic FFI ``ctx_key``; pass the recorded list to
    :func:`ensure_traced_contexts` right before actual device execution.
    """
    stack = getattr(_PRICING_TLS, "recorders", None)
    if stack is None:
        stack = []
        _PRICING_TLS.recorders = stack
    recorded: list[tuple[Mesh, bool]] = []
    stack.append(recorded)
    try:
        yield recorded
    finally:
        stack.pop()


def _record_mesh_context(mesh: Mesh) -> bool:
    """Append a ``_mesh_ctx`` reference to every active recorder; True when recording."""
    recorders = getattr(_PRICING_TLS, "recorders", None)
    if not recorders:
        return False
    entry = (mesh, None)
    for rec in recorders:
        rec.append(entry)
    return True


def ensure_traced_contexts(contexts) -> None:
    """Idempotently open every distributed context recorded by :func:`record_traced_contexts`."""
    if not contexts:
        return
    seen: set[tuple] = set()
    for mesh, col_major in contexts:
        if col_major is None:
            from distrib_la import _mesh_ctx
            dedup = ("mesh", mesh_platform(mesh), int(mesh.shape["x"]), int(mesh.shape["y"]))
            if dedup in seen:
                continue
            seen.add(dedup)
            _mesh_ctx.get_or_init_context(mesh)
        else:
            cm = bool(col_major)
            dedup = ("cusolvermp", int(mesh.shape["x"]), int(mesh.shape["y"]), cm)
            if dedup in seen:
                continue
            seen.add(dedup)
            get_or_init_context(mesh, col_major=cm)


def has_context(mesh: Mesh, *, col_major: bool = False) -> bool:
    """True when this mesh's cuSOLVERMp context is already open in this process."""
    if hasattr(mesh, "axis_names"):
        key = _ctx_key(mesh, col_major)
    elif hasattr(mesh, "shape") and "x" in mesh.shape and "y" in mesh.shape:
        key = (int(mesh.shape["x"]), int(mesh.shape["y"]), bool(col_major))
    else:
        return False
    return key in _CTX_CACHE


def _ctx_config(key: MeshKey) -> str:
    """The canonical configuration string of a cuSOLVERMp/cuBLASMp context."""
    p, q, col_major = key
    return f"lorrax-ctx/v1|cusolvermp|{p}x{q}|{'col' if col_major else 'row'}"


def _ctx_key(mesh: Mesh, col_major: bool) -> MeshKey:
    """Extract (p, q, layout) from a 2-axis Mesh labelled ('x', 'y')."""
    if "x" not in mesh.axis_names or "y" not in mesh.axis_names:
        raise ValueError(
            f"Mesh must have axes ('x', 'y'); got {mesh.axis_names}")
    return (int(mesh.shape["x"]), int(mesh.shape["y"]), bool(col_major))


def _make_ctx(mesh: Mesh, col_major: bool) -> int:
    loader.get_lib("CUDA")
    rank = int(jax.process_index())
    world = int(jax.process_count())
    p, q, _ = _ctx_key(mesh, col_major)
    if p * q != world:
        raise ValueError(
            f"mesh.shape['x']*mesh.shape['y'] = {p*q} does not match "
            f"jax.process_count() = {world}.  cuSOLVERMp needs one rank "
            f"per grid cell in this scaffolding.")

    uid_nbytes = loader.nccl_unique_id_bytes()
    buf = np.zeros(uid_nbytes, dtype=np.uint8)
    if rank == 0:
        loader.fill_nccl_unique_id(int(buf.ctypes.data))
    # The key namespace must be unique per (p, q, layout) so multiple
    # cuSOLVERMp contexts can coexist in one process.
    uid = broadcast_bytes(buf, key=(
        f"lorrax_ffi/cusolvermp/nccl_unique_id/v0"
        f"/{p}x{q}/{'col' if col_major else 'row'}"))

    return int(loader.create_cusolvermp_context(
        rank=rank, world_size=world,
        nccl_unique_id_addr=int(uid.ctypes.data),
        nccl_unique_id_nbytes=uid_nbytes,
        p=p, q=q, grid_layout_col_major=col_major))


def get_or_init_context(mesh: Mesh, *, col_major: bool = False) -> int:
    """The opaque int handle for the cuSOLVERMp context of this mesh.

    Thread-safe.  On first call for a given (p, q, layout), bootstraps a
    new NCCL communicator + cusolverMp handle + grid via a collective
    across all JAX processes.  Defaults to row-major (``col_major=False``)
    so eigh, LU, Cholesky and subspace ops share ONE process-lifetime context.
    """
    key = _ctx_key(mesh, col_major)
    h = _CTX_CACHE.get(key)
    if h is not None:
        return h
    with _CTX_LOCK:
        h = _CTX_CACHE.get(key)
        if h is not None:
            return h
        h = _make_ctx(mesh, col_major)
        _CTX_KEYS[key] = loader.bind_context("CUDA", _ctx_config(key), h)
        _CTX_CACHE[key] = h
        from lxkit import memory
        memory.note_distributed_context_open()
        return h


def context_key(mesh: Mesh, *, col_major: bool = False) -> int:
    """The FFI ``ctx_key`` attribute of this mesh's cuSOLVERMp context.

    A pure function of (p, q, layout), identical on every rank and in every
    run, so a module that carries it stays cacheable; the native handler
    resolves it to the live context this call ensured and bound.  Inside
    :func:`record_traced_contexts` or :func:`pricing_only` (tracing/lowering
    before execution or abstract pricing), returns the deterministic key
    without bootstrapping NCCL/cuSOLVERMp; every active recorder receives
    ``(mesh, col_major)`` so :func:`ensure_traced_contexts` opens the context
    right before actual GPU execution.
    """
    key = _ctx_key(mesh, col_major)
    recorders = getattr(_PRICING_TLS, "recorders", None)
    if recorders:
        entry = (mesh, bool(col_major))
        for rec in recorders:
            rec.append(entry)
        return loader.context_key(_ctx_config(key))
    if getattr(_PRICING_TLS, "depth", 0) > 0:
        return loader.context_key(_ctx_config(key))
    get_or_init_context(mesh, col_major=col_major)
    return _CTX_KEYS[key]


def release_cusolvermp_workspace() -> bool:
    """Release persistent cuSOLVERMp device workspaces across cached contexts.

    Synchronizes each live context stream and frees its cached ``d_workspace``
    (up to 2 GiB/rank outside XLA's pool) so subsequent stages (e.g. Sigma/BSE)
    reclaim HBM.  Returns ``False`` without loading CUDA when no context is open
    or the loaded library predates ``lrx_cusolvermp_release_workspace``.
    """
    if not _CTX_CACHE and loader.loaded_lib_path("CUDA") is None:
        return False
    try:
        lib = loader.get_lib("CUDA")
    except Exception:                                          # noqa: BLE001
        return False
    fn = getattr(lib, "lrx_cusolvermp_release_workspace", None)
    if fn is None:
        return False
    fn.argtypes = []
    fn.restype = None
    fn()
    return True


_ABNORMAL_EXIT = False
_PRIOR_EXCEPTHOOK = sys.excepthook


def _mark_abnormal_exit(exc_type, exc_value, exc_tb) -> None:
    global _ABNORMAL_EXIT
    _ABNORMAL_EXIT = True
    if _PRIOR_EXCEPTHOOK is not None:
        _PRIOR_EXCEPTHOOK(exc_type, exc_value, exc_tb)


sys.excepthook = _mark_abnormal_exit


def _atexit_teardown() -> None:
    # Best-effort.  On abnormal exits (unhandled exceptions, signals, segfaults)
    # skip collective NCCL/cuSOLVERMp teardown so srun --kill-on-bad-exit=1
    # terminates immediately; the OS reclaims GPU memory when the process dies.
    # No context, nothing to destroy: loading the CUDA library at exit on a host
    # without one (a login node) crashes the process.
    if _ABNORMAL_EXIT or not _CTX_CACHE:
        return
    try:
        loader.get_lib("CUDA")
    except Exception:                                          # noqa: BLE001
        return
    for k, h in list(_CTX_CACHE.items()):
        try:
            loader.unbind_context("CUDA", _CTX_KEYS.pop(k, 0))
            loader.destroy_cusolvermp_context(int(h))
        except Exception as exc:                               # noqa: BLE001
            _LOG.debug("cusolvermp context destroy ignored during teardown: %s", exc)
    _CTX_CACHE.clear()


atexit.register(_atexit_teardown)


# =========================================================================
#  eigh  (merged from cusolvermp/eigh.py)
# =========================================================================
"""``distributed_eigh`` — JAX FFI wrapper around ``cusolverMpSyevd``.

Layout note
-----------
cuSOLVERMp interprets the input buffer as a column-major ScaLAPACK tile.
JAX stores arrays row-major.  For a Hermitian matrix A = A^H, passing the
row-major local shard to cuSOLVERMp is equivalent to handing it A^T; since
the eigenvalues of A^T equal those of A (and of conj(A) for Hermitian),
the returned eigenvalues are correct.

The eigenVECTORS inherit the same untransposed layout: the returned ``Q``
raw buffer satisfies ``Q.conj().T[:, i] = i-th eigenvector`` (for F64,
``Q.T[:, i]``) — verified on 1x1 and 2x2 meshes, pinned by this service's
own ``tests/test_distrib_la_contract.py`` (the pin migrated here with the
backend; it was ``tests/test_ffi_linalg_contract.py`` in LORRAX).  Callers
that need conventional
column eigenvectors must conj-transpose; :func:`distrib_la.plan._eigh_columns`
is the ONE place that knows it.  (The ELPA and ScaLAPACK eighs return TRUE
column eigenvectors — the wrappers share shapes but NOT the Q convention.)

Mesh restriction: ``cusolverMpSyevd`` requires square ScaLAPACK blocks
(mb == nb).  On a non-square mesh the natural one-tile-per-rank blocks
are rectangular and syevd DEADLOCKS inside a collective instead of
returning an error status (observed 4x1/1x4, 2026-07-10) — so this
wrapper rejects p != q up front.
"""

_EIGH_TARGET = "lorrax_cusolvermp_eigh"
_BATCHED_EIGH_TARGET = "lorrax_cusolvermp_batched_eigh"
_BATCHED_EIGH_DONATED_TARGET = "lorrax_cusolvermp_batched_eigh_donated"
_POTRF_TARGET = "lorrax_cusolvermp_batched_potrf"
_POTRS_TARGET = "lorrax_cusolvermp_batched_potrs"
_SOLVE_LU_TARGET = "lorrax_cusolvermp_batched_solve_lu_factors"
_SOLVE_LU_RM_TARGET = "lorrax_cusolvermp_batched_solve_lu_rm"
_SOLVE_LU_RM_DONATED_TARGET = "lorrax_cusolvermp_batched_solve_lu_rm_donated"

# jit(shard_map(...)) cache per signature: eager shard_map re-traces per
# call; wrapping in jax.jit once amortises it.
_JIT_CACHE: dict = {}
_OPTIONAL_TARGETS_REGISTERED: set[tuple[str | None, str]] = set()


def _has_optional_target(target_name: str, cpp_symbol: str) -> bool:
    """True when optional ABI-15 CUDA target ``target_name`` is available."""
    if loader.has_target(target_name, "CUDA"):
        return True
    lib_path = loader.loaded_lib_path("CUDA")
    if lib_path is not None and (lib_path, target_name) in _OPTIONAL_TARGETS_REGISTERED:
        return True
    try:
        lib = loader.get_lib("CUDA")
    except Exception:                                          # noqa: BLE001
        return False
    fn = getattr(lib, cpp_symbol, None)
    if fn is None:
        return False
    try:
        jax.ffi.register_ffi_target(
            target_name, jax.ffi.pycapsule(fn), platform="CUDA")
    except Exception as exc:                                   # noqa: BLE001
        if "already registered" not in str(exc).lower():
            return False
    _OPTIONAL_TARGETS_REGISTERED.add((loader.loaded_lib_path("CUDA"), target_name))
    return True


#: The package's ONE mesh cache key (:func:`distrib_la.mesh_key`).
#:
#: This module used to carry a WEAKER one -- axis names and extents only,
#: no platform and no device ids -- so two 1x1 meshes over different
#: devices in one process (the CPU/GPU pair a mixed test session builds)
#: hashed equal and the second took the first's compiled kernel.  A stale
#: HIT, which is the one failure mode a cache key must not have.  Using the
#: package key can only cost an extra compile, never a wrong one.
_mesh_key = mesh_key


# Block-cyclic eigh by relabeling (the helpers live in distrib_la._cyclic,
# shared with the ELPA eigh).  A P('x','y') operand is one (n/p, n/p)
# tile per rank.  Handing cuSOLVERMp the SAME local buffers with a smaller
# square block mb (mb | n/p) makes it read them as Pi A Pi^T, Pi sending rank
# r's local block c to global block c*p + r.  Rows and columns get the same
# Pi (square grid), so the eigenvalues are A's and the eigenvector components
# read back in A's order with no data movement.  The eigenvalue index is laid
# out the same way, so cyclic_to_block puts Q's eigenvalue index back in
# ascending order (one all_to_all over 'y', n^2/P per rank).  The tridiagonalization
# then keeps every rank busy as the trailing matrix shrinks.  Measured (c128,
# median s, one tile per rank -> mb 250, the un-permute included):
#   P16  n 16000: 17.50 -> 10.59   8000: 4.46 -> 3.56   4000: 1.43 -> 1.38
#   P64  n 16000: 20.05 -> 15.65   8000: 7.13 -> 6.47   4000: 2.91 -> 2.80
# mb 125 matches 250 at P16; 500 is slower at P64; n/p <= 256 is unchanged.
# A tile whose largest divisor up to 256 is small (n/p prime or a small
# multiple of one: 3954 = 2*3*659 gives block 6) is padded instead, to the
# smallest tile with a divisor in [128, 256] (solve_layout): blocks 1-8 ran
# 5-34x slower than one tile per rank (P4 bench, KNOWN_LORRAX_ISSUES).
# LU and Cholesky keep one tile per rank: there block-cyclic getrs/potrs are
# 2-3x slower and getrf gains nothing (same bench).
_BLOCK_MAX = 256
_BLOCK_MIN = 128

#: Relabeled block-cyclic bounds for ``solve_lu`` (decoupled from ``syevd``'s
#: ``_BLOCK_MAX = 256``).  Empirical 4xA100-80GB sweep (cuSOLVERMp 0.9.1,
#: N=21,728 and N=43,456) measured a sharp internal getrs workspace cliff at
#: ``mb == 1024`` (minimum chunked workspace jumps 7x, 1.88 GB at mb=1023 ->
#: 12.94 GB at mb=1024), while ``mb ~ 988`` (< 1024) achieves 12.98 TF/s/GPU
#: (vs 5.31 TF/s at mb=224, within 0.8% of mb=1552's 13.09 TF/s) while keeping
#: minimum chunked workspace <= 1.88 GB (< GETRS_DEFAULT_ROOM = 2 GiB).
#: Keeping at least ``_LU_MIN_BLOCKS_PER_RANK = 8`` preserves full 2D
#: load-balancing across ``Px x Py`` grids for moderate tiles.
_LU_BLOCK_MAX = 1020
_LU_BLOCK_MIN = 128
_LU_MIN_BLOCKS_PER_RANK = 8

#: LU runs block-cyclic BY RELABELING too (square meshes) where one tile per rank
#: does not fit its room (lu_one_tile): the same local buffers read with a square
#: block <= _LU_BLOCK_MAX, so cuSOLVERMp factors Pi A Pi^T and solves for Pi B, and X
#: comes back in A's row order with no data movement (Pi' = Pi).  At one tile per
#: rank the getrf/getrs workspaces grow with n times the tile: A100-80GB P4 f64
#: nrhs=n peaked at 53.0 GB/rank at n=30720 and 83.5 GB at 40960, complex128
#: nrhs=n ran out of device memory from n=30720 (dlascale pmA/pmB), and N_mu
#: 60012 on 6x6 (tile 10002) asked 83.5 GB/rank.  Relabeled below the 1024 cliff,
#: the minimum chunked workspace stays <= 1.88 GB even at tile 21736 while getrs
#: runs at ~13 TF/s/GPU (2.5-5x faster than mb=224).  The former fixed bound
#: (one tile up to tile 8192 on 2x2 and 3x3) was a cliff: tile 8191 asked
#: 20.7 GB/rank on 2x2 and 27.2 on 3x3, tile 8198 1.8 and 0.3 (distrib_la shape
#: audit 2026-11-11).  A relabeled tile is padded at its end (lu_layout), never
#: left at one tile.


def _padded_tile(local: int) -> int:
    """The smallest tile edge ``>= local`` with a divisor in [:data:`_BLOCK_MIN`,
    :data:`_BLOCK_MAX`]; at most ``_BLOCK_MIN - 1`` more (a multiple of 128 is one)."""
    return next(m for m in range(local, local + _BLOCK_MIN)
                if _largest_block(m) >= _BLOCK_MIN)


def _lu_relabeled_tile_block(local: int) -> tuple[int, int]:
    """``(tile, block)`` for a relabeled ``solve_lu`` tile edge ``local > _BLOCK_MAX``.

    Decoupled from ``syevd``'s ``_BLOCK_MAX = 256``: scales ``block`` up to
    :data:`_LU_BLOCK_MAX` (``1020 < 1024``, strictly below cuSOLVERMp 0.9.1's
    internal 1024 getrs workspace cliff) while keeping at least
    :data:`_LU_MIN_BLOCKS_PER_RANK` blocks per rank and padding strictly
    ``< _LU_BLOCK_MIN`` rows per rank.
    """
    local = int(local)
    if local < 1:
        raise ValueError(f"_lu_relabeled_tile_block: local must be >= 1; got {local}")
    if local <= _BLOCK_MAX:
        return local, local
    raw_upper = min(_LU_BLOCK_MAX, max(_BLOCK_MAX, local // _LU_MIN_BLOCKS_PER_RANK))
    upper = (raw_upper // 4) * 4
    if upper <= _BLOCK_MAX:
        tile = _padded_tile(local)
        return tile, _largest_block(tile)
    k = (local + upper - 1) // upper
    b = (local + k - 1) // k
    b4 = ((b + 3) // 4) * 4
    if b4 <= upper and (k * b4 - local) < _LU_BLOCK_MIN:
        return k * b4, b4
    if b <= upper and (k * b - local) < _LU_BLOCK_MIN:
        return k * b, b
    # Astronomical local (> 130,000): scan [local, local + 128) for largest divisor <= upper.
    best_m = None
    best_d = 0
    for m in range(local, local + _LU_BLOCK_MIN):
        d = largest_divisor(m, upper)
        if d >= _LU_BLOCK_MIN and (best_m is None or d > best_d):
            best_m, best_d = m, d
            if d >= (3 * upper) // 4:
                return m, d
    if best_m is not None:
        return best_m, best_d
    tile = _padded_tile(local)
    return tile, _largest_block(tile)


def lu_one_tile(n: int, Px: int, Py: int, room=None) -> bool:
    """Whether a cuSOLVERMp solve_lu of an ``n x n`` operand keeps one tile per rank.

    Always at 1-D (``Px == 1``) and for tiles up to :data:`_BLOCK_MAX`; never on a square
    mesh from 4x4 (there getrf/getrs ran in serialized tile-wide panel steps across nodes and
    the RHS could not be chunked, SMs idle: n 30000 on 4x4, run30k, 2026-10-19).  On 2x2,
    3x3 and a non-square mesh: where its priced bytes per rank
    (:func:`distrib_la.workspace.lu_one_tile_bytes`, the workspace beside its A and B tiles)
    fit ``room`` (the solve plan's room per rank beside its other operands; None: the 2 GiB
    getrs room the handler takes with none posted).  A square mesh relabels otherwise; a
    non-square one cannot (relabeling needs mb == nb on a square grid) and is refused
    (ValueError), as eigh and Cholesky refuse one, naming the square meshes that run it."""
    from distrib_la.workspace import GETRS_DEFAULT_ROOM, lu_one_tile_bytes
    n, Px, Py = int(n), int(Px), int(Py)
    if n < 1 or Px < 1 or Py < 1:
        raise ValueError(f"lu_one_tile: n, Px, Py must be >= 1; got n={n}, mesh=({Px}, {Py})")
    if Px == 1 or n // Px <= _BLOCK_MAX:
        return True
    if Px == Py and Px >= 4:
        return False
    room = GETRS_DEFAULT_ROOM if room is None else int(room)
    need = lu_one_tile_bytes(n, Px, Py)
    if need <= room:
        return True
    if Px == Py:
        return False
    k = math.isqrt(Px * Py)
    squares = " or ".join(f"{s}x{s} ({s * s} ranks)" for s in sorted({max(2, k), k + 1}))
    raise ValueError(
        f"distributed solve_lu: mesh {Px}x{Py} is not square, and one tile per rank (the only "
        f"cuSOLVERMp layout there) of n = {n} at tile {n // Px}x{n // Py} needs {need / 1e9:.2f} "
        f"GB/rank (getrf/getrs workspace + its A and B tiles) over the room {room / 1e9:.2f} "
        f"GB/rank.  Use a square mesh, e.g. {squares}, or a native solve_lu backend "
        "(w_dyson_solver = local).")


def _shares_buffer(a, b) -> bool:
    """True when concrete operands ``a`` and ``b`` alias the same device buffer."""
    if a is b:
        return True
    if isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer):
        return False
    try:
        sa = a.addressable_shards
        sb = b.addressable_shards
        if sa and len(sa) == len(sb):
            ptrs_a = {int(s.data.unsafe_buffer_pointer()) for s in sa}
            ptrs_b = {int(s.data.unsafe_buffer_pointer()) for s in sb}
            return bool(ptrs_a & ptrs_b)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOG.debug("_arrays_share_buffer fallback check failed: %s", exc)
    return False


def lu_layout(n: int, Px: int, Py: int, room=None, *, one_tile: bool | None = None) -> tuple[int, int, int]:
    """``(side, mb, nb)`` of the LU descriptors for an ``n x n`` operand.

    One tile per rank (``side = n``) where :func:`lu_one_tile` keeps it in ``room``
    (``one_tile``: that decision, already taken; a non-square mesh it does not fit is refused
    there).  Otherwise a square relabeled block from :func:`_lu_relabeled_tile_block`
    (``<= _LU_BLOCK_MAX = 1020``, decoupled from ``syevd``'s 256 cap and strictly below
    cuSOLVERMp 0.9.1's 1024 workspace cliff; padding strictly ``< 128`` rows per rank).
    Each rank pads its own tile at its end (:func:`_pad_tile`), so the solve sees
    ``Pi (A + I_pad) Pi^T``: no data movement, X's live rows in place."""
    n, Px, Py = int(n), int(Px), int(Py)
    if n < 1:
        raise ValueError(f"lu_layout: n must be >= 1; got n={n}")
    if Px < 1 or Py < 1:
        raise ValueError(f"lu_layout: mesh extents must be >= 1; got ({Px}, {Py})")
    local = n // Px
    if (lu_one_tile(n, Px, Py, room) if one_tile is None else one_tile):
        if local < 1 or n // Py < 1:
            raise ValueError(
                f"lu_layout: n={n} is smaller than mesh extent ({Px}, {Py}) "
                "(would produce zero-width descriptor blocks)")
        return n, local, n // Py
    if Px == Py:
        tile, block = _lu_relabeled_tile_block(-(-n // Px))
        return Px * tile, block, block
    lcm = math.lcm(Px, Py)
    k_min = -(-n // lcm)
    k, block = _lu_relabeled_tile_block(k_min)
    return lcm * k, block, block


def rhs_layout(nrhs: int, Py: int, relabeled: bool) -> tuple[int, int]:
    """``(cols, nb_b)``: the RHS width the solve runs at and its column block.  One block
    per process column at one tile per rank; relabeled, uses :func:`_lu_relabeled_tile_block`
    so ``nb_b == mb_a`` for square solves (``nrhs == n``, ``Px == Py``) and the handler can
    still solve the RHS in chunks fitting the posted getrs room without tripping the 1024
    workspace cliff (cpp/cusolvermp/batched_solve_lu_ffi.cc, getrs_chunking).
    Columns are independent; padded columns are zero and dropped."""
    nrhs, Py = int(nrhs), int(Py)
    if nrhs < 1:
        raise ValueError(f"rhs_layout: nrhs must be >= 1; got nrhs={nrhs}")
    if Py < 1:
        raise ValueError(f"rhs_layout: Py must be >= 1; got Py={Py}")
    local = nrhs // Py
    if local < 1:
        raise ValueError(f"rhs_layout: nrhs={nrhs} < Py={Py} (would produce nb_b=0)")
    if not relabeled or local <= _BLOCK_MAX:
        return nrhs, local
    tile, block = _lu_relabeled_tile_block(local)
    return Py * tile, block


def _pad_tile(local, rows: int, cols: int, *, eye: bool):
    """Inside a shard_map: the local ``(..., a, b)`` tile zero-padded at its end to
    ``(..., rows, cols)``; with ``eye``, ones on the padded diagonal of the ranks on
    the mesh diagonal (``x == y``), the ranks that hold A's diagonal."""
    a, b = int(local.shape[-2]), int(local.shape[-1])
    if (a, b) == (rows, cols):
        return local
    out = jnp.pad(local, [(0, 0)] * (local.ndim - 2) + [(0, rows - a), (0, cols - b)])
    if eye:
        r = jax.lax.broadcasted_iota(jnp.int32, (rows, cols), 0)
        c = jax.lax.broadcasted_iota(jnp.int32, (rows, cols), 1)
        on = jax.lax.axis_index("x") == jax.lax.axis_index("y")
        out = out + jnp.where((r == c) & (r >= a) & on, 1, 0).astype(out.dtype)
    return out


def _announce_lu(kind, mesh, nq, n, side, nrhs, mb_a, nb_a, mb_b=None, nb_b=None, cols=None):
    """One rank-0 line per distributed LU program built: its descriptors, so a run's log shows
    the layout it solved at (run30k 2026-10-19: a stalled Dyson LU printed none).  One tile per
    rank runs only where it fits its room (:func:`lu_one_tile`; a non-square mesh it does not
    fit is refused there)."""
    if int(jax.process_index()) != 0:
        return
    Px, Py = (int(v) for v in _validate_mesh(mesh))
    rhs = ("" if nb_b is None else
           f"; B {n}x{nrhs} at {side}x{cols}, mb_b {mb_b} nb_b {nb_b}, {(cols // Py) // max(1, nb_b)} "
           "RHS block(s) per rank (getrs chunks them within the room posted for the solve, else 2 GiB)")
    one = (mb_a, nb_a) == (side // Px, side // Py)
    pad = f", tiles padded {n // Px} -> {side // Px}" if side != n else ""
    _LOG.debug(f"  [distrib_la.cusolvermp] {kind} {nq} x {n}^2 on the {Px}x{Py} mesh: A mb {mb_a} nb {nb_a} "
               f"({'one tile per rank' if one else 'relabeled block-cyclic'}{pad}){rhs}.")


_POSTED_GETRS_ROOMS_LOCK = threading.Lock()
_POSTED_GETRS_ROOMS: dict[tuple[int, int], int] = {}


def current_getrs_room(side: int, cols: int) -> int | None:
    """Last room posted via :func:`post_getrs_room` for padded ``(side, cols)``, or ``None``."""
    with _POSTED_GETRS_ROOMS_LOCK:
        return _POSTED_GETRS_ROOMS.get((int(side), int(cols)))


def post_getrs_room(n: int, nrhs: int, nbytes, *, mesh: Mesh, room=None) -> bool:
    """Post ``nbytes`` per rank (``None`` withdraws it) as the room the getrs chunks of a fused
    ``n x nrhs`` solve on ``mesh`` may take beside everything else its program holds: the handler
    solves in the widest chunks whose workspace fits the ranks' smallest figure, 2 GiB without one
    (cpp/cusolvermp/batched_solve_lu_ffi.cc, getrs_chunk).  Posted at the padded shape the
    handler sees (:func:`lu_layout` in the solve plan's ``room``).  Run-time state read by the
    next solve of that shape, never an attribute, so the compiled program does not carry the
    room.  False where the loaded library predates the entry (it keeps 2 GiB)."""
    fn = getattr(loader.get_lib("CUDA"), "lrx_lu_getrs_room", None)
    if fn is None:
        return False
    Px, Py = int(mesh.shape["x"]), int(mesh.shape["y"])
    side, mb, _ = lu_layout(int(n), Px, Py, room)
    cols, _ = rhs_layout(int(nrhs), Py, mb != side // Px)
    fn.argtypes, fn.restype = (ctypes.c_int64,) * 3, ctypes.c_int
    val = -1 if nbytes is None else max(0, int(nbytes))
    ok = fn(side, cols, val) == 0
    if ok:
        with _POSTED_GETRS_ROOMS_LOCK:
            if val < 0:
                _POSTED_GETRS_ROOMS.pop((int(side), int(cols)), None)
            else:
                _POSTED_GETRS_ROOMS[(int(side), int(cols))] = val
    return ok


def _largest_block(local: int) -> int:
    """The largest divisor of a tile edge ``local`` that is at most :data:`_BLOCK_MAX`."""
    return largest_divisor(local, _BLOCK_MAX)


def _block_size(n: int, p: int) -> int:
    """The eigh block edge for an ``n x n`` operand on a ``p x p`` grid, unpadded.

    The largest divisor of ``n/p`` that is at most :data:`_BLOCK_MAX`, so
    every rank keeps its ``(n/p, n/p)`` buffer; ``n/p`` itself when it is
    that small. :func:`solve_layout` decides whether the solve pads instead.
    """
    return _largest_block(n // p)


def solve_layout(n: int, p: int) -> tuple[int, int]:
    """``(N, mb)``: the side an ``n x n`` eigh solves at on a ``p x p`` grid, and its block.

    ``(n, _block_size(n, p))`` when that block is at least :data:`_BLOCK_MIN`
    or ``n/p`` is at most :data:`_BLOCK_MAX`. Otherwise each rank's tile is
    padded to the smallest edge with a divisor in [128, 256] (at most 127
    rows per rank; 3954 -> 3956, block 172), and the padded rows carry
    sentinel eigenvalues below the spectrum (:func:`distributed_eigh`).
    """
    n, p = int(n), int(p)
    if n < 1 or p < 1:
        raise ValueError(f"solve_layout: n and p must be >= 1; got n={n}, p={p}")
    if n % p != 0:
        raise ValueError(f"solve_layout: n={n} must be divisible by p={p}")
    local = n // p
    block = _largest_block(local)
    if local <= _BLOCK_MAX or block >= _BLOCK_MIN:
        return n, block
    padded = _padded_tile(local)
    return p * padded, _largest_block(padded)


def drop_sentinels(W, Q, n: int):
    """The ``n`` live eigenpairs of a :func:`pad_with_sentinels` solve, raw layout.

    The sentinels are the ``side - n`` lowest eigenvalues; ``Q``'s rows are
    the eigenvalue index (cuSOLVERMp's raw buffer), its columns the operand's
    rows, of which the first ``n`` are ``a``'s.
    """
    side = int(W.shape[-1])
    return W[side - n:], Q[side - n:, :n]


#: Minimum block edge for a layout retry on tiles with ``block > 64`` (smaller blocks
#: degrade syevd into latency-bound BLAS-2 updates at large ``n``).
_RETRY_BLOCK_MIN = 64


def retry_block(n: int, p: int) -> int | None:
    """A smaller block for the same solve side, or None: the retry layout.

    The largest divisor of the solve tile (:func:`solve_layout`) in ``[64, block // 2]``
    when ``block > 64`` (or ``[8, block // 2]`` for tiny test tiles with ``block <= 64``).
    Never drops below 64 on large tiles and strictly preserves ``(side // p) % rb == 0``.
    The checked eigh solves there again when the default layout's result fails its check;
    when no valid divisor exists in range, returning ``None`` skips straight to the
    shifted retry at the fast default block.
    """
    side, block = solve_layout(n, p)
    local = side // p
    floor = _RETRY_BLOCK_MIN if block > _RETRY_BLOCK_MIN else 8
    return next((d for d in range(block // 2, floor - 1, -1) if local % d == 0), None)


def _validate_mesh(mesh: Mesh):
    if "x" not in mesh.axis_names or "y" not in mesh.axis_names:
        raise ValueError(
            f"mesh must have axes ('x','y'); got {mesh.axis_names}")
    plat = mesh_platform(mesh)
    if plat != "CUDA":
        raise ValueError(
            f"cuSOLVERMp requires a CUDA mesh; got platform {plat!r} "
            "(use ScaLAPACK on CPU, ELPA/local-batch on ROCm).")
    Px = int(mesh.shape["x"])
    Py = int(mesh.shape["y"])
    if Px * Py != jax.process_count():
        raise ValueError(
            f"mesh {Px}x{Py} != jax.process_count() = {jax.process_count()}")
    return Px, Py


def _validate_eigh_args(A: jax.Array, mesh: Mesh, *, ndim: int,
                        compute_evecs: bool, who: str) -> Tuple[int, int, int]:
    # compute_evecs=False FIRST, before anything expensive (bug L-3).
    if not compute_evecs:
        raise RuntimeError(
            f"cuSOLVERMp {who}: compute_evecs=False is REJECTED "
            "(bug L-3).  cuSOLVERMp 0.7.2 returns cusolverMpSyevd "
            "status=7 (CUSOLVER_STATUS_INTERNAL_ERROR) for jobz='N' at "
            "every n measured — 64/256/1024/4096 on a real 4-process 2x2 "
            "CUDA mesh, jobid 56447670, _reports/perf_gpu2x2_decomp.json. "
            "bufferSize succeeds and eigh_ffi.cc only forwards the flag, "
            "so the defect is the library's.  Pass compute_evecs=True "
            "(the default) and ignore Q, or use jnp.linalg.eigvalsh.")
    if A.ndim != ndim or A.shape[-2] != A.shape[-1]:
        want = "a square matrix" if ndim == 2 else "(Nq, N, N)"
        raise ValueError(f"{who}: expected {want}, got {A.shape}")
    p, q = _validate_mesh(mesh)
    if p != q:
        raise ValueError(
            f"{who}: mesh {p}x{q} is not square — "
            f"cusolverMpSyevd requires mb == nb and DEADLOCKS (no error "
            f"status) on the rectangular one-tile-per-rank blocks a "
            f"non-square mesh produces.  Use a square mesh.")
    n = int(A.shape[-1])
    if n < 1:
        raise ValueError(f"{who}: matrix extent n must be >= 1; got n={n} (shape {A.shape})")
    if n % p != 0 or n % q != 0:
        raise ValueError(f"n={n} must be divisible by mesh shape ({p},{q}).")
    return p, q, n


def _resolve_eigh_block(n: int, p: int, side: int | None, block: int | None, who: str) -> Tuple[int, int]:
    if side is None:
        side, default = solve_layout(n, p)
    else:
        side, default = int(side), _block_size(int(side), p)
    mb = default if block is None else int(block)
    if side < n or side % p or (side // p) % mb:
        raise ValueError(f"{who}: block {mb} does not divide the solve tile {side // p}")
    return side, mb


def _jit_add_batch(mesh: Mesh):
    """Cached zero-copy donating 2D -> 3D rank-expand on ``P('x', 'y') -> P(None, 'x', 'y')``."""
    key = ("_add_batch", _mesh_key(mesh))
    fn = _JIT_CACHE.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=P("x", "y"), out_specs=P(None, "x", "y"), check_vma=False)
        def _expand(local_a):
            return local_a.reshape((1,) + local_a.shape)

        fn = jax.jit(_expand, donate_argnums=(0,))
        _JIT_CACHE[key] = fn
    return fn


def _jit_drop_batch(mesh: Mesh):
    """Cached zero-copy donating 3D -> 2D rank-squeeze on ``(P(), P(None, 'x', 'y'))``."""
    key = ("_drop_batch", _mesh_key(mesh))
    fn = _JIT_CACHE.get(key)
    if fn is None:
        @partial(
            shard_map, mesh=mesh,
            in_specs=(P(), P(None, "x", "y")),
            out_specs=(P(), P("x", "y")),
            check_vma=False,
        )
        def _squeeze(local_w, local_q):
            return local_w.reshape(local_w.shape[1:]), local_q.reshape(local_q.shape[1:])

        fn = jax.jit(_squeeze, donate_argnums=(0, 1))
        _JIT_CACHE[key] = fn
    return fn


def distributed_eigh(
    A: jax.Array,
    *,
    mesh: Mesh,
    compute_evecs: bool = True,
    block: int | None = None,
    side: int | None = None,
    _columns: bool = False,
    donate: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Distributed Hermitian eigendecomposition via cuSOLVERMp.

    Parameters
    ----------
    A
        Square ``(n, n)`` array, dtype ``float64`` (symmetric) or
        ``complex128`` (Hermitian), sharded ``P('x','y')`` on ``mesh``.
    mesh
        2-D ``Mesh`` labelled ``('x','y')``.  ``mesh.shape['x'] *
        mesh.shape['y']`` must equal ``jax.process_count()``, and ``n``
        must be divisible by both axis sizes.
    compute_evecs
        Must be True.  ``False`` (jobz='N') is REFUSED — see the guard
        in :func:`_validate_eigh_args` and ``resolve.resolve_backend`` guard 2c (bug L-3).
    block
        The square block edge, a divisor of the solve tile; default
        :func:`solve_layout`'s block. :func:`retry_block` is the smaller
        block the checked eigh retries at.
    side
        The solve side ``N >= n``, a multiple of the mesh; default
        :func:`solve_layout`'s (``side=n`` with ``block=_block_size(n, p)``
        is the unpadded layout, for benches).

    The solve runs block-cyclic on the operand's own tiles (the relabeling
    note above :data:`_BLOCK_MAX`). Where the tile has no divisor in
    [128, 256] it runs on a padded side ``N`` (:func:`solve_layout`): the
    padded rows and columns are zero except their diagonal, which holds
    distinct sentinels ``-2 b (1 + j/N)`` below the Gershgorin bound ``b`` of
    ``A``, so they are decoupled, come out as the ``N - n`` lowest
    eigenpairs, and are dropped. The result is ``A``'s ``n`` eigenpairs.

    Returns
    -------
    W
        ``(n,)`` ``float64`` eigenvalues, ascending, replicated.
    Q
        ``(n, n)`` raw eigenvector buffer, same dtype as A, sharded
        ``P('x','y')``.  ``Q.conj().T`` holds the eigenvectors as
        columns (see the section Layout note).
    """
    p, q, n = _validate_eigh_args(
        A, mesh, ndim=2, compute_evecs=compute_evecs, who="distributed_eigh")

    # Prefer the batched async-info handler when exported so single-matrix eigh
    # also drops cudaStreamSynchronize and agrees on both info < 0 and info > 0.
    if loader.has_target(_BATCHED_EIGH_TARGET, "CUDA"):
        is_traced = isinstance(A, jax.core.Tracer)
        if donate and not is_traced:
            A_3d = _jit_add_batch(mesh)(A)
            W, Q = batched_distributed_eigh(
                A_3d, mesh=mesh, compute_evecs=compute_evecs,
                block=block, side=side, _columns=_columns, donate=True,
            )
            return _jit_drop_batch(mesh)(W, Q)
        W, Q = batched_distributed_eigh(
            A[None], mesh=mesh, compute_evecs=compute_evecs,
            block=block, side=side, _columns=_columns, donate=donate,
        )
        return W[0], Q[0]

    # --- one-time setup per process (lazy, cached) ------------------------
    loader.get_lib("CUDA")                  # load the .so, register targets
    # Unified row-major grid: shares the single process-lifetime cuSOLVERMp
    # context with LU, Cholesky and subspace ops (saves ~1.65 GB/rank HBM).
    ctx_key = context_key(mesh, col_major=False)
    side, mb = _resolve_eigh_block(n, p, side, block, "distributed_eigh")
    nb = mb

    key = ("eigh", _mesh_key(mesh), A.dtype, n, side, mb, nb,
           bool(compute_evecs), bool(_columns), int(ctx_key))
    jit_eigh = _JIT_CACHE.get(key)
    if jit_eigh is None:
        W_local = jax.ShapeDtypeStruct((side,), jnp.float64)    # replicated
        Q_local = jax.ShapeDtypeStruct((side // p, side // q), A.dtype)
        attrs = dict(n=side, mb=mb, nb=nb,
                     ctx_key=int(ctx_key),
                     compute_evecs=bool(compute_evecs))
        across = tuple((r * p + c, c * p + r) for r in range(p) for c in range(p))

        @partial(shard_map,
                 mesh=mesh,
                 in_specs=P("x", "y"),
                 out_specs=(P(), P("x", "y")),
                 check_vma=False)
        def _call(local_A):
            # Local transpose converts row-major tile A_{ix,iy} to col-major
            # for the unified row-major grid (rank (ix,iy) -> grid (ix,iy)).
            local_A_T = jnp.transpose(local_A, (1, 0))
            W, Q, _destroyed = jax.ffi.ffi_call(
                _EIGH_TARGET, (W_local, Q_local, Q_local),
                input_output_aliases={0: 2})(local_A_T, **attrs)
            # Row-major view of col-major V: Q[v, u] = V[ix*L + u, iy*L + v].
            # Axis 0 is the eigenvalue index (cyclic along 'y'); restore order.
            if mb != side // p:
                Q = cyclic_to_block(Q, n=side, p=p, mb=mb, axis="y")
            if _columns:
                # True column eigenvectors V at P('x','y'): local transpose only,
                # zero cross-diagonal matrix transpose.
                return W, jnp.transpose(Q, (1, 0))
            # Direct-caller raw layout (Q.conj().T == V): Q is V^T at P('y','x').
            Q = jnp.conj(Q)
            if p > 1:
                Q = jax.lax.ppermute(Q, ("x", "y"), perm=across)
            return W, Q

        face = NamedSharding(mesh, P("x", "y"))

        def _padded(a):
            whole = jax.lax.with_sharding_constraint(pad_with_sentinels(a, side), face)
            W, Q = _call(whole)
            if _columns:
                W, Q = W[side - n:], Q[:n, side - n:]
            else:
                W, Q = drop_sentinels(W, Q, n)
            return W, jax.lax.with_sharding_constraint(Q, face)

        jit_eigh = jax.jit(_call if side == n else _padded)
        _JIT_CACHE[key] = jit_eigh

    return jit_eigh(A)


def batched_distributed_eigh(
    A: jax.Array,
    *,
    mesh: Mesh,
    compute_evecs: bool = True,
    block: int | None = None,
    side: int | None = None,
    _columns: bool = False,
    donate: bool = False,
    last: int | None = None,
) -> Tuple[jax.Array, jax.Array]:
    """Batched distributed Hermitian eigendecomposition via cuSOLVERMp.

    Runs the entire ``(Nq, N, N)`` stack in ONE ``shard_map`` and ONE FFI call
    with async device ``infos[nq]`` (zero ``cudaStreamSynchronize``).  Failed
    slices (``info != 0`` on any rank, positive or negative, including
    ``INT32_MIN``) are agreed via ``jax.lax.pmax((infos != 0).astype(int32),
    ("x", "y"))`` and NaN-poisoned in BOTH ``W`` and ``Q``, automatically
    tripping ``_checked_eigh`` retry / ``GATE distrib_la_result_check``.
    When ``donate=True`` and the CUDA library exports
    ``CusolverMpBatchedEighDonatedFfi``, ``A`` is donated and transposed
    in-place (eliminating ``d_A_col`` scratch).  An eager donated call runs in
    programs of its own (:func:`_donated_eigh`), which is also where ``last``
    applies: the eigenvectors of at least the ``last`` largest eigenvalues
    only.  Falls back to ``lax.scan`` over :func:`distributed_eigh` on older
    libraries lacking ``lorrax_cusolvermp_batched_eigh``.
    """
    p, q, n = _validate_eigh_args(
        A, mesh, ndim=3, compute_evecs=compute_evecs, who="batched_distributed_eigh")
    nq = int(A.shape[0])

    if not loader.has_target(_BATCHED_EIGH_TARGET, "CUDA"):
        def _one(carry, a):
            return carry, distributed_eigh(
                a, mesh=mesh, compute_evecs=compute_evecs,
                block=block, side=side, _columns=_columns,
            )
        _, (W, Q) = jax.lax.scan(_one, None, A, unroll=1)
        return W, Q

    loader.get_lib("CUDA")
    ctx_key = context_key(mesh, col_major=False)
    side, mb = _resolve_eigh_block(n, p, side, block, "batched_distributed_eigh")
    nb = mb

    use_donated = bool(donate) and _has_optional_target(
        _BATCHED_EIGH_DONATED_TARGET, "CusolverMpBatchedEighDonatedFfi")
    transpose_q_in_ffi = (
        use_donated and bool(compute_evecs) and bool(_columns) and (mb == side // p)
    )
    is_traced = isinstance(A, jax.core.Tracer)
    if use_donated and not is_traced:
        return _donated_eigh(A, mesh=mesh, n=n, side=side, mb=mb, ctx_key=int(ctx_key),
                             columns=bool(_columns), last=last)

    def _build_call_and_padded():
        W_local = jax.ShapeDtypeStruct((nq, side), jnp.float64)
        Q_local = jax.ShapeDtypeStruct((nq, side // p, side // q), A.dtype)
        infos_local = jax.ShapeDtypeStruct((nq,), jnp.int32)
        attrs = dict(nq=nq, n=side, mb=mb, nb=nb,
                     ctx_key=int(ctx_key),
                     compute_evecs=bool(compute_evecs))
        across = tuple((r * p + c, c * p + r) for r in range(p) for c in range(p))

        @partial(shard_map,
                 mesh=mesh,
                 in_specs=P(None, "x", "y"),
                 out_specs=(P(), P(None, "x", "y")),
                 check_vma=False)
        def _call(local_A):
            if use_donated:
                # Donated A aliases Ret 3 (discarded, strictly distinct from Q):
                # handler transposes A in-place (zero d_A_col scratch) and XLA
                # recycles A's buffer for post-processed Q.
                W, Q, infos, _destroyed = jax.ffi.ffi_call(
                    _BATCHED_EIGH_DONATED_TARGET,
                    (W_local, Q_local, infos_local, Q_local),
                    input_output_aliases={0: 3},
                )(local_A, **attrs, transpose_q=transpose_q_in_ffi)
            else:
                # Handler transposes one (llda, llda) tile per q into scratch (A stays read-only).
                W, Q, infos = jax.ffi.ffi_call(
                    _BATCHED_EIGH_TARGET, (W_local, Q_local, infos_local),
                )(local_A, **attrs)
            # Zero-sync collective info check immune to INT32_MIN abs() overflow;
            # poison BOTH W and Q when any rank reports info != 0.
            bad = jax.lax.pmax((infos != 0).astype(jnp.int32), ("x", "y")) != 0
            W = jnp.where(bad[:, None], jnp.nan, W)
            q_nan = jnp.asarray(jnp.nan, dtype=Q.dtype)

            def _postprocess_slice(q_tile):
                if mb != side // p:
                    q_tile = cyclic_to_block(q_tile, n=side, p=p, mb=mb, axis="y")
                if _columns:
                    return q_tile if transpose_q_in_ffi else jnp.swapaxes(q_tile, -1, -2)
                q_tile = jnp.conj(q_tile)
                if p > 1:
                    q_tile = jax.lax.ppermute(q_tile, ("x", "y"), perm=across)
                return q_tile

            # Convert one q slice at a time in-place so cyclic->block and transpose/ppermute
            # use O(1 * tile) scratch instead of O(nq * tile) across the whole batch.
            if nq == 1:
                Q = jnp.where(bad[:, None, None], q_nan, _postprocess_slice(Q[0])[None])
            else:
                def _step(q_buf, qi):
                    sl = jax.lax.dynamic_index_in_dim(q_buf, qi, axis=0, keepdims=False)
                    out = jnp.where(bad[qi], q_nan, _postprocess_slice(sl))
                    return jax.lax.dynamic_update_slice_in_dim(q_buf, out[None], qi, axis=0), None

                Q, _ = jax.lax.scan(_step, Q, jnp.arange(nq, dtype=jnp.int32), unroll=1)
            return W, Q

        face = NamedSharding(mesh, P(None, "x", "y"))

        def _padded(a):
            whole = jax.lax.with_sharding_constraint(
                jax.vmap(lambda m: pad_with_sentinels(m, side))(a), face)
            W, Q = _call(whole)
            if _columns:
                W, Q = W[:, side - n:], Q[:, :n, side - n:]
            else:
                W, Q = W[:, side - n:], Q[:, side - n:, :n]
            return W, jax.lax.with_sharding_constraint(Q, face)

        return _call, _padded, face

    if is_traced:
        # Trace-safe: invoke shard_map body directly with ZERO inner jax.jit or
        # nested donate_argnums; enclosing jax.jit owns donation and aliases {0: 3}.
        _call, _padded, _ = _build_call_and_padded()
        return _call(A) if side == n else _padded(A)

    key = ("batched_eigh", _mesh_key(mesh), A.dtype, nq, n, side, mb, nb,
           bool(compute_evecs), bool(_columns), int(ctx_key))
    cached = _JIT_CACHE.get(key)
    if cached is None:
        _call, _padded, _ = _build_call_and_padded()
        cached = _JIT_CACHE[key] = jax.jit(_call if side == n else _padded)
    return cached(A)


def solves_in_place() -> bool:
    """Whether the loaded library has the eigh that works in its operand's tiles."""
    return loader.has_target(_BATCHED_EIGH_TARGET, "CUDA") and _has_optional_target(
        _BATCHED_EIGH_DONATED_TARGET, "CusolverMpBatchedEighDonatedFfi")


def kept_eigenvectors(last: int | None, side: int, p: int, mb: int) -> int:
    """Eigenvectors a donated solve returns for a caller that reads the ``last`` largest eigenvalues.

    ``last`` rounded up to whole rounds of blocks (``p * mb`` indices): those lie in the same local
    rows on every rank, so the cut needs no exchange. All ``side`` without ``last``.
    """
    if last is None:
        return int(side)
    whole = int(p) * int(mb)
    return min(int(side), max(1, -(-int(last) // whole)) * whole)


def _donated_eigh(A, *, mesh: Mesh, n: int, side: int, mb: int, ctx_key: int, columns: bool,
                  last: int | None):
    """The eager in-place eigh of :func:`batched_distributed_eigh`: pad, solve, order, each its own program.

    cusolverMpSyevd's workspace is allocated while the program that calls it runs, beside everything
    that program has reserved. So the solve holds the operand and the raw vectors only, and the
    block-cyclic order of the eigenvalue index, which takes two further tiles, is undone once the
    operand and the workspace are gone. With ``last`` the order program keeps the rows of the
    :func:`kept_eigenvectors` largest eigenvalues and exchanges only those. ``A`` is deleted.
    """
    nq, p = int(A.shape[0]), int(mesh.shape["x"])
    tile, dtype = side // p, A.dtype
    keep = min(kept_eigenvectors(last, side, p, mb), side)
    in_ffi = columns and mb == tile          # one block per rank: the handler turns the vectors in place
    face, rep = P(None, "x", "y"), P()
    key = ("donated_eigh", _mesh_key(mesh), dtype, nq, n, side, mb, columns, keep, ctx_key)
    programs = _JIT_CACHE.get(key)
    if programs is None:
        tiles = jax.ShapeDtypeStruct((nq, tile, tile), dtype)
        attrs = dict(nq=nq, n=side, mb=mb, nb=mb, ctx_key=ctx_key, compute_evecs=True, transpose_q=in_ffi)
        across = tuple((r * p + c, c * p + r) for r in range(p) for c in range(p))

        @partial(shard_map, mesh=mesh, in_specs=face, out_specs=(face, rep, face, rep), check_vma=False)
        def _solve(local_A):
            # The destroyed operand comes first, so the donated input is matched to it, not to Q.
            W, Q, infos, used = jax.ffi.ffi_call(
                _BATCHED_EIGH_DONATED_TARGET,
                (jax.ShapeDtypeStruct((nq, side), jnp.float64), tiles,
                 jax.ShapeDtypeStruct((nq,), jnp.int32), tiles),
                input_output_aliases={0: 3})(local_A, **attrs)
            bad = jax.lax.pmax((infos != 0).astype(jnp.int32), ("x", "y")) != 0
            return used, jnp.where(bad[:, None], jnp.nan, W), Q, bad

        def _one(q, bad):
            # Raw rows are the eigenvalue index, cyclic over 'y'; the largest are the last local rows.
            if not in_ffi:
                q = q[(side - keep) // p:]
                if mb != tile:
                    q = cyclic_to_block(q, n=keep, p=p, mb=mb, axis="y")
                if columns:
                    q = jnp.swapaxes(q, -1, -2)
                else:
                    q = jnp.conj(q)
                    q = jax.lax.ppermute(q, ("x", "y"), perm=across) if p > 1 else q
            return jnp.where(bad, jnp.asarray(jnp.nan, dtype=dtype), q)

        @partial(shard_map, mesh=mesh, in_specs=(face, rep), out_specs=face, check_vma=False)
        def _order(Q, bad):
            if nq == 1:
                return _one(Q[0], bad[0])[None]
            if keep < side:
                return jax.lax.map(lambda x: _one(*x), (Q, bad))

            def step(buf, i):        # one slice at a time in place: two tiles of scratch whatever nq
                out = _one(jax.lax.dynamic_index_in_dim(buf, i, axis=0, keepdims=False), bad[i])
                return jax.lax.dynamic_update_slice_in_dim(buf, out[None], i, axis=0), None
            return jax.lax.scan(step, Q, jnp.arange(nq, dtype=jnp.int32), unroll=1)[0]

        named = NamedSharding(mesh, face)

        def _pad_only(a):
            return jax.lax.with_sharding_constraint(jax.vmap(lambda m: pad_with_sentinels(m, side))(a), named)

        def _unpad_only(Q):
            # Sentinels are the side - n lowest eigenvalues and the last rows of the vectors.
            lo = max(0, keep - n)
            return jax.lax.with_sharding_constraint(Q[:, :n, lo:] if columns else Q[:, lo:, :n], named)

        programs = _JIT_CACHE[key] = (
            None if side == n else jax.jit(_pad_only), jax.jit(_solve, donate_argnums=(0,)),
            jax.jit(_order, donate_argnums=(0,) if keep == side else ()),
            None if side == n else jax.jit(_unpad_only))
    pad, solve, order, unpad = programs
    held = []            # whatever a failing program would leave on the device

    def drop():
        for a in held:
            if not a.is_deleted():
                a.delete()
        held.clear()
    try:
        if pad is not None:
            held.append(pad(A))
            A.delete()
            A = held[0]
        used, W, Q, bad = solve(A)
        held.extend((used, Q))
        # The operand's tile is free for the order program only once the solve has ended.
        jax.block_until_ready(bad)
        used.delete()
        out = order(Q, bad)
        drop()
        if unpad is None:
            return W, out
        held.append(out)
        return W[:, side - n:], unpad(out)
    finally:
        drop()


# =========================================================================
#  batched potrf / potrs / solve_lu  (merged from cusolvermp/batched.py)
# =========================================================================
"""Per-q cuSOLVERMp potrf + potrs on the full (Px, Py) process mesh.

Use case: a stack of ``Nq`` independent Hermitian PD matrices ``A_q`` of
shape ``(N, N)``, each 2D-sharded across the full device mesh; ``A_q``
is too big to fit on one GPU even alone, so the distribution buys
memory scalability.  Right-hand sides ``B_q`` have shape ``(N, Mrhs)``
(``Mrhs`` can be much larger than ``N``) and share the same column
sharding.

Sharding contract (``distributed_eigh``'s P('x','y') layout, extended to
the batch dim)::

    A : (Nq, N, N)       P(None, 'x', 'y')   # per-rank (Nq, N/Px, N/Py)
    B : (Nq, N, Mrhs)    P(None, 'x', 'y')   # per-rank (Nq, N/Px, Mrhs/Py)
    L : (Nq, N, N)       P(None, 'x', 'y')   # same as A
    X : (Nq, N, Mrhs)    P(None, 'x', 'y')   # same as B

No reshards in or out — the caller feeds and consumes the natural
``P(None, 'x', 'y')`` layout used throughout the ISDF / zeta pipeline.
The FFI handler loops over q and issues one ``cusolverMpPotrf`` /
``cusolverMpPotrs`` call per matrix on the world-wide (Px, Py) grid.

Why not batch across 'x' (per-X-row sub-comm) for batch parallelism?
The earlier sub-comm variant is faster per matrix (2 ranks each,
simpler NCCL) but forces the caller to reshard to ``P('x', None, 'y')``
and complicates the downstream layout.  For the ISDF workflow the net
wall-clock is similar (measured), so the simpler full-mesh layout
wins on readability + zero reshard cost.

Restrictions: mesh is 2-D ('x','y'); dtypes F64 / C128; the world-wide
context is created with ``col_major=False`` so tile-(i, j) → rank
``i*Py + j`` matches JAX's row-major mesh reshape.
"""


@dataclass(frozen=True)
class CusolverMpBatchedLowerL:
    """Opaque handle wrapping the batched Cholesky factor.

    Attributes
    ----------
    raw : jax.Array
        Shape ``(Nq, N, N)``, sharded ``P(None, 'y', 'x')``.  Bytes are
        cuSOLVERMp's col-major L tiles per slice (from the inner-dim
        transpose that translates JAX row-major to cuSOLVERMp col-major).
        Pass this back to :func:`batched_distributed_potrs`; don't read the
        inner (N, N) directly — use :func:`cholesky_handle_to_natural_L` if
        you need a conventional row-major lower-triangular L.
    mesh : Mesh
    n : int
    mb : int           # row block of A's descriptor (N/Px in the default)
    nb : int           # col block of A's descriptor (N/Py in the default)
    nbatch : int       # Nq
    """
    raw: jax.Array
    mesh: Mesh
    n: int
    mb: int
    nb: int
    nbatch: int


def batched_distributed_cholesky(
    A: jax.Array,
    *,
    mesh: Mesh,
    transposed: bool = False,
    donate: bool = False,
) -> CusolverMpBatchedLowerL:
    """Factor each ``A[q]`` = ``L[q] L[q]^H`` via ``cusolverMpPotrf``.

    Input sharding: ``P(None, 'x', 'y')`` when ``transposed=False`` (the default),
    or already column-major per-slice ``P(None, 'y', 'x')`` with local shape
    ``(Nq, N/Py, N/Px)`` when ``transposed=True`` (skips the inner-dim transpose
    temporary, saving one full face tile of HBM).  ``A`` is preserved by default
    (``donate=False``); pass ``donate=True`` to donate ``A`` in place.
    """
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError(
            f"batched_distributed_cholesky: expected (Nq, N, N); "
            f"got {A.shape}")
    Px, Py = _validate_mesh(mesh)
    nq = int(A.shape[0])
    n = int(A.shape[1])
    if n < 1:
        raise ValueError(
            f"batched_distributed_cholesky: N must be >= 1; got N={n} (shape {A.shape})")
    if n % Px != 0:
        raise ValueError(f"N={n} must be divisible by Px={Px}.")
    if n % Py != 0:
        raise ValueError(f"N={n} must be divisible by Py={Py}.")
    if Px != Py:
        # cusolverMpPotrf requires square ScaLAPACK blocks (mb == nb);
        # our one-tile-per-rank descriptors give mb = N/Px, nb = N/Py, so
        # a non-square mesh always violates it — bufferSize fails with
        # CUSOLVER_STATUS_INVALID_VALUE (=3) at every size (verified 4x1
        # and 1x4, 2026-07-10).  The facade's guard 5 refuses 1-D meshes
        # before this; the guard here turns the residual direct-call path
        # into a clear error.
        raise ValueError(
            f"batched_distributed_cholesky: mesh {Px}x{Py} is not square "
            f"— cusolverMpPotrf needs mb == nb (square block-cyclic).  "
            f"Use a square mesh or a native cholesky backend.")

    loader.get_lib("CUDA")
    # Row-major grid → tile (i, j) on rank i*Py + j = JAX rank ordering.
    ctx_key = context_key(mesh, col_major=False)

    mb = n // Px          # A's row block (per-rank local row count)
    nb = n // Py          # A's col block (per-rank local col count)
    is_trans = bool(transposed)
    do_donate = bool(donate)
    is_traced = isinstance(A, jax.core.Tracer)

    def _build_potrf():
        # Inner-dim transpose per slice: (Nq, N/Px, N/Py) row-major →
        # (Nq, N/Py, N/Px) row-major ≡ (N/Px, N/Py) col-major per slice.
        L_local_T = jax.ShapeDtypeStruct((nq, n // Py, n // Px), A.dtype)
        attrs = dict(nq=nq, n=n, mb=mb, nb=nb, ctx_key=int(ctx_key))

        @partial(shard_map, mesh=mesh,
                 in_specs=P(None, "y", "x") if is_trans else P(None, "x", "y"),
                 out_specs=P(None, "y", "x"),
                 check_vma=False)
        def _potrf(local_A):
            local_A_T = local_A if is_trans else jnp.transpose(local_A, (0, 2, 1))
            # Alias local_A_T → L: factor in place, skip the D2D memcpy in the
            # handler.  When donate=False XLA preserves caller's A intact.
            return jax.ffi.ffi_call(
                _POTRF_TARGET, L_local_T,
                input_output_aliases={0: 0},
            )(local_A_T, **attrs)

        return _potrf

    if is_traced:
        L_raw_T = _build_potrf()(A)
    else:
        key = ("potrf", _mesh_key(mesh), A.dtype, nq, n, mb, nb, int(ctx_key), is_trans, do_donate)
        jit_potrf = _JIT_CACHE.get(key)
        if jit_potrf is None:
            jit_potrf = jax.jit(_build_potrf(), donate_argnums=(0,) if do_donate else ())
            _JIT_CACHE[key] = jit_potrf
        L_raw_T = jit_potrf(A)
    return CusolverMpBatchedLowerL(
        raw=L_raw_T, mesh=mesh, n=n, mb=mb, nb=nb, nbatch=nq)


def batched_distributed_potrs(
    L: CusolverMpBatchedLowerL,
    B: jax.Array,
    *,
    mesh: Mesh,
    donate: bool = False,
) -> jax.Array:
    """Solve ``A[q] X[q] = B[q]`` using :func:`batched_distributed_cholesky`'s
    factor.

    Input sharding: ``B`` in ``P(None, 'x', 'y')``.  Output has the same
    sharding.  No reshard — the caller's Z_col layout flows straight
    through.  ``B`` is preserved by default (``donate=False``); pass
    ``donate=True`` to donate ``B`` in place.

    ***cuSOLVERMp 0.6.0 bug on 2D grids***: this FFI returns wrong
    answers (quiet, no error) when ``NRHS ≤ N`` on a 2D process grid
    (Px>1 AND Py>1).  ``NRHS ≥ N + Py`` works correctly to machine
    precision.  Callers whose natural ``NRHS`` is small relative to N
    must pad with zero columns and slice the result.  The zeta-fit
    chunked path escapes the bug because its ``NRHS = n_rchunk`` is
    typically ≫ N.  (Not an issue on 0.7+, which the W distributed
    plan's ``solve_lu`` route requires anyway.)
    """
    Px, Py = _validate_mesh(mesh)
    if mesh.axis_names != L.mesh.axis_names:
        raise ValueError("potrs mesh axis names don't match the handle's mesh.")
    if B.ndim != 3:
        raise ValueError(
            f"batched_distributed_potrs: expected 3D B; got {B.shape}")
    nq = L.nbatch
    n = L.n
    if int(B.shape[0]) != nq:
        raise ValueError(f"B.shape[0]={B.shape[0]} != Nq={nq}")
    if int(B.shape[1]) != n:
        raise ValueError(f"B.shape[1]={B.shape[1]} != N={n}")
    mrhs = int(B.shape[2])
    if mrhs < 1:
        raise ValueError(
            f"batched_distributed_potrs: Mrhs must be >= 1; got Mrhs={mrhs} (B.shape={B.shape})")
    if mrhs % Py != 0:
        raise ValueError(f"Mrhs={mrhs} must be divisible by Py={Py}.")
    if L.raw.dtype != B.dtype:
        raise ValueError(f"L.dtype {L.raw.dtype} != B.dtype {B.dtype}")

    loader.get_lib("CUDA")
    ctx_key = context_key(mesh, col_major=False)

    # descA : mb=L.mb (rows block = N/Px), nb=L.nb (cols block = N/Py)
    # descB : mb_B = L.mb   (row block must equal A's row block — each rank's
    #                         local row count lld = N/Px)
    #         nb_B = b_local_pad (one col-tile per rank; zero-padded on rough
    #                         B_local_cols > 256 so C++ relabel_block(B_local_cols)
    #                         never collapses nb_b_eff to 1..3!)
    b_local = mrhs // Py
    mrhs_pad, b_local_pad, _ = potrs_padded_rhs(mrhs, Py)
    pad_cols = b_local_pad - b_local
    mb_a, nb_a = L.mb, L.nb
    mb_b, nb_b = L.mb, b_local_pad
    do_donate = bool(donate)
    is_traced = isinstance(L.raw, jax.core.Tracer) or isinstance(B, jax.core.Tracer)

    def _build_potrs():
        X_local_T = jax.ShapeDtypeStruct((nq, b_local_pad, n // Px), B.dtype)
        attrs = dict(nq=nq, n=n, mrhs=mrhs_pad,
                     mb_a=mb_a, nb_a=nb_a, mb_b=mb_b, nb_b=nb_b,
                     ctx_key=int(ctx_key))

        @partial(shard_map, mesh=mesh,
                 in_specs=(P(None, "y", "x"), P(None, "x", "y")),
                 out_specs=P(None, "x", "y"),
                 check_vma=False)
        def _potrs(local_L, local_B):
            # B row-major (Nq, N/Px, b_local) -> optional zero-pad cols -> inner transpose ->
            # (Nq, b_local_pad, N/Px) row-major = (N/Px, b_local_pad) col-major per slice.
            if pad_cols > 0:
                local_B = jnp.pad(local_B, ((0, 0), (0, 0), (0, pad_cols)))
            local_B_T = jnp.transpose(local_B, (0, 2, 1))
            # Alias local_B_T → X_T: in-place solve, skip D2D memcpy in the
            # handler.  When donate=False XLA preserves caller's B intact.
            X_T = jax.ffi.ffi_call(
                _POTRS_TARGET, X_local_T,
                input_output_aliases={1: 0},
            )(local_L, local_B_T, **attrs)
            # Untranspose inside the shard_map → output is the natural
            # row-major (Nq, N/Px, b_local) matching P(None, 'x', 'y').
            X_loc = jnp.transpose(X_T, (0, 2, 1))
            return X_loc[:, :, :b_local] if pad_cols > 0 else X_loc

        return _potrs

    if is_traced:
        return _build_potrs()(L.raw, B)

    key = ("potrs", _mesh_key(mesh), B.dtype,
           nq, n, mrhs, mrhs_pad, mb_a, nb_a, mb_b, nb_b, int(ctx_key), do_donate)
    jit_potrs = _JIT_CACHE.get(key)
    if jit_potrs is None:
        jit_potrs = jax.jit(_build_potrs(), donate_argnums=(1,) if do_donate else ())
        _JIT_CACHE[key] = jit_potrs

    return jit_potrs(L.raw, B)


#: Exact mirrors of ``cusolvermp::kPotrfBlockMax/Min/ForceRelabelAbove`` in
#: ``src/ffi/cpp/cusolvermp/mp_plan_cache.h`` so Python callers know whether
#: ``batched_potrf_ffi.cc`` block-cyclically relabeled a square Cholesky handle.
_POTRF_BLOCK_MAX = 256
_POTRF_BLOCK_MIN = 32
_POTRF_FORCE_RELABEL_ABOVE = 2048


def potrf_relabel_block(local: int) -> int:
    """Exact Python mirror of ``cusolvermp::relabel_block`` (``mp_plan_cache.h``)."""
    local_i = int(local)
    if local_i <= _POTRF_BLOCK_MAX:
        return local_i
    best = 1
    for b in range(_POTRF_BLOCK_MAX, 0, -1):
        if local_i % b == 0:
            best = b
            break
    return best if (best >= _POTRF_BLOCK_MIN or local_i > _POTRF_FORCE_RELABEL_ABOVE) else local_i


def potrf_effective_block(n: int, mb: int, nb: int, px: int, py: int) -> int:
    """Return the effective block edge ``mb_eff`` used by ``batched_potrf_ffi.cc``."""
    n_i, mb_i, nb_i, px_i, py_i = int(n), int(mb), int(nb), int(px), int(py)
    if px_i == py_i and px_i > 1 and n_i % px_i == 0:
        local = n_i // px_i
        if mb_i == local and nb_i == local and local > _POTRF_BLOCK_MAX:
            return potrf_relabel_block(local)
    return mb_i


def potrf_padded_tile(local: int, multiple: int = 1, *, min_block: int = 128) -> int:
    """Smallest ``t >= local`` divisible by ``multiple`` whose ``potrf_relabel_block(t) >= min_block``.

    Prevents ``batched_potrf_ffi.cc`` / ``batched_potrs_ffi.cc`` from collapsing to
    ``mb = 1..7`` when ``local = n / Px > 2048`` is prime or rough (zero FFI change).
    """
    m = max(1, int(multiple))
    t = -(-max(1, int(local)) // m) * m
    if t <= _POTRF_BLOCK_MAX:
        return t
    if potrf_relabel_block(t) >= min_block:
        return t
    # Choose the smallest t_cand >= t divisible by lcm(m, b) for any b in [min_block, 256]
    # preferring larger blocks (closest to 256) on ties.
    best_t = None
    best_b = 0
    for b in range(_POTRF_BLOCK_MAX, min_block - 1, -1):
        step = m * b // math.gcd(m, b)
        cand = -(-t // step) * step
        if best_t is None or cand < best_t or (cand == best_t and b > best_b):
            best_t, best_b = cand, b
    return int(best_t) if best_t is not None else t


def potrs_padded_rhs(mrhs: int, py: int, *, min_block: int = 128) -> tuple[int, int, int]:
    """Return ``(mrhs_pad, b_local_pad, nb_b_eff)`` so C++ ``relabel_block`` never collapses on rough RHS.

    When ``b_local = mrhs // py > _POTRF_BLOCK_MAX`` has ``potrf_relabel_block(b_local) < min_block``
    (in particular prime/rough ``b_local > 2048`` such as ``2053`` or ``21729`` where C++ forces
    ``relabel_block`` down to ``1..3``), pads ``b_local`` via :func:`potrf_padded_tile` on the Python
    side so ``nb_b_eff >= min_block`` with zero FFI/C++ changes.
    """
    py_i = max(1, int(py))
    mrhs_i = int(mrhs)
    b_local = mrhs_i // py_i
    if b_local <= _POTRF_BLOCK_MAX:
        return mrhs_i, b_local, b_local
    eff = potrf_relabel_block(b_local)
    if eff >= int(min_block):
        return mrhs_i, b_local, eff
    b_local_pad = potrf_padded_tile(b_local, multiple=1, min_block=int(min_block))
    return b_local_pad * py_i, b_local_pad, potrf_relabel_block(b_local_pad)


def cholesky_handle_to_natural_L(
    L_handle: CusolverMpBatchedLowerL,
    *,
    allow_pivoted: bool = False,
) -> jax.Array:
    """Materialize the opaque Cholesky handle into a regular ``jax.Array``.

    The handle wraps ``L_raw_T`` sharded ``P(None, 'y', 'x')`` whose bytes
    are cuSOLVERMp's col-major ``L`` tiles per slice.  Reinterpreted as
    row-major these bytes are exactly ``L^T``.  Transposing the inner two
    dims (a materialized XLA transpose) gives back ``L`` in row-major
    natural layout with sharding ``P(None, 'x', 'y')``.  We then apply a
    per-rank ``tril`` mask to zero the garbage upper-triangle that
    cuSOLVERMp leaves untouched (it's whatever was in A's upper when A
    was donated).

    When ``batched_potrf_ffi.cc`` block-cyclically relabeled a square grid
    (``mb_eff = potrf_effective_block(...) != L_handle.mb``), the handle holds
    ``L_rel`` satisfying ``L_rel L_rel^H = Pi A Pi^T`` rather than the natural
    lower-triangular Cholesky factor of ``A``.  With the default
    ``allow_pivoted=False`` this function raises ``ValueError`` rather than
    silently returning a non-triangular or corrupted matrix; pass
    ``allow_pivoted=True`` to extract the exact pivoted factor
    ``F = Pi^T L_rel Pi`` (satisfying ``F F^H = A`` with zero data movement,
    NOT lower-triangular), or call :func:`cholesky_handle_to_relabeled_L` for
    a strictly lower-triangular ``L_rel``.

    Returns
    -------
    L : jax.Array
        Shape ``(Nq, N, N)``, sharded ``P(None, 'x', 'y')``; ``L[q]`` is
        the lower-triangular Cholesky factor of the original ``A[q]`` when
        not relabeled, or the exact pivoted factor ``Pi^T L_rel Pi`` when
        ``allow_pivoted=True``.
    """
    mesh = L_handle.mesh
    Px = int(mesh.shape["x"])
    Py = int(mesh.shape["y"])
    mb = L_handle.mb   # N/Px
    nb = L_handle.nb   # N/Py
    mb_eff = potrf_effective_block(L_handle.n, mb, nb, Px, Py)
    relabeled = (mb_eff != mb)
    if relabeled and not allow_pivoted:
        raise ValueError(
            f"cholesky_handle_to_natural_L: handle (n={L_handle.n}, mesh={Px}x{Py}) "
            f"was block-cyclically relabeled by batched_potrf (mb_eff={mb_eff} != local={mb}), "
            "so its bytes hold L_rel satisfying L_rel L_rel^H = Pi A Pi^T rather than the "
            "natural lower-triangular Cholesky factor of A. Use batched_distributed_potrs(L_handle, B) "
            "to solve A X = B directly, cholesky_handle_to_relabeled_L(L_handle) for a strictly "
            "lower-triangular L_rel with explicit Pi/Pi^T permutation around triangular solves, "
            "or pass allow_pivoted=True for the exact non-triangular factor F = Pi^T L_rel Pi (F F^H = A)."
        )
    key = ("to_natural", _mesh_key(mesh), L_handle.raw.dtype, L_handle.nbatch, mb, nb, mb_eff)
    jit_fn = _JIT_CACHE.get(key)
    if jit_fn is None:
        @partial(shard_map, mesh=mesh,
                 in_specs=P(None, "y", "x"),
                 out_specs=P(None, "x", "y"),
                 check_vma=False)
        def _to_natural(L_raw_T):
            L = jnp.transpose(L_raw_T, (0, 2, 1))
            rx = jax.lax.axis_index("x")
            ry = jax.lax.axis_index("y")
            if relabeled:
                i = jnp.arange(mb)
                j = jnp.arange(nb)
                rows = ((i // mb_eff) * Px + rx) * mb_eff + (i % mb_eff)
                cols = ((j // mb_eff) * Py + ry) * mb_eff + (j % mb_eff)
            else:
                rows = jnp.arange(mb) + rx * mb
                cols = jnp.arange(nb) + ry * nb
            tril = (rows[:, None] >= cols[None, :]).astype(L.dtype)
            return L * tril[None, :, :]

        jit_fn = _JIT_CACHE[key] = jax.jit(_to_natural)

    return jit_fn(L_handle.raw)


def cholesky_handle_to_relabeled_L(
    L_handle: CusolverMpBatchedLowerL,
) -> Tuple[jax.Array, int]:
    """Materialize a strictly lower-triangular ``L_rel`` and its block edge ``mb_eff``.

    Returns ``(L_rel, mb_eff)`` where ``L_rel`` has shape ``(Nq, N, N)`` in
    ``P(None, 'x', 'y')``, has its strict upper triangle zeroed, and satisfies
    ``L_rel L_rel^H = Pi A Pi^T`` for the block-cyclic permutation ``Pi`` of
    block edge ``mb_eff`` (with ``Pi = I`` when ``mb_eff == L_handle.mb``).
    For any right-hand side ``r``, ``A^{-1} r = Pi^T L_rel^{-H} L_rel^{-1} Pi r``.
    """
    mesh = L_handle.mesh
    Px = int(mesh.shape["x"])
    Py = int(mesh.shape["y"])
    n = L_handle.n
    mb = L_handle.mb
    nb = L_handle.nb
    nq = L_handle.nbatch
    mb_eff = potrf_effective_block(n, mb, nb, Px, Py)
    if mb_eff == mb:
        return cholesky_handle_to_natural_L(L_handle), mb_eff

    key = ("to_relabeled", _mesh_key(mesh), L_handle.raw.dtype, nq, n, mb, nb, mb_eff)
    jit_fn = _JIT_CACHE.get(key)
    if jit_fn is None:
        @partial(shard_map, mesh=mesh,
                 in_specs=P(None, "y", "x"),
                 out_specs=P(None, "x", "y"),
                 check_vma=False)
        def _to_relabeled(L_raw_T):
            L = jnp.transpose(L_raw_T, (0, 2, 1))
            rx = jax.lax.axis_index("x")
            ry = jax.lax.axis_index("y")
            i = jnp.arange(mb)
            j = jnp.arange(nb)
            rows = ((i // mb_eff) * Px + rx) * mb_eff + (i % mb_eff)
            cols = ((j // mb_eff) * Py + ry) * mb_eff + (j % mb_eff)
            tril = (rows[:, None] >= cols[None, :]).astype(L.dtype)
            L = L * tril[None, :, :]
            # Un-permute block-cyclic rows (axis 1 over 'x') and cols (axis 2 over 'y')
            # into contiguous relabeled order so L_rel is strictly lower-triangular.
            L_r = jnp.transpose(L, (1, 0, 2)).reshape(mb, nq * nb)
            L_r = cyclic_to_block(L_r, n=n, p=Px, mb=mb_eff, axis="x")
            L = jnp.transpose(L_r.reshape(mb, nq, nb), (1, 0, 2))
            L_c = jnp.transpose(L, (2, 0, 1)).reshape(nb, nq * mb)
            L_c = cyclic_to_block(L_c, n=n, p=Py, mb=mb_eff, axis="y")
            return jnp.transpose(L_c.reshape(nb, nq, mb), (1, 2, 0))

        jit_fn = _JIT_CACHE[key] = jax.jit(_to_relabeled)

    return jit_fn(L_handle.raw), mb_eff


def batched_distributed_solve_lu(
    A: jax.Array,
    B: jax.Array,
    *,
    mesh: Mesh,
    one_tile: bool | None = None,
    donate: bool = False,
) -> jax.Array:
    """Solve ``A[q] X[q] = B[q]`` via per-q cuSOLVERMp ``getrf`` + ``getrs``.

    Validated on cuSOLVERMp 0.7.2 across 2×2 / 1×4 / 4×1 meshes for
    indefinite Hermitian and general A; residuals 10⁻¹³–10⁻¹⁵ for C128
    at N up to 512.  cuSOLVERMp 0.6.0 returned garbage on Px>1 AND Py>1
    (info=0 but wrong X); 0.7+ fixes it — which is why the LD_LIBRARY_PATH
    order that selects between the two stages is load-bearing.

    Used by the ζ-fit transverse channels (indefinite CCT^μ) and — via the
    plan facade on CUDA meshes — by the W Dyson's distributed plan
    (``linalg = distributed``) for the general (non-Hermitian) ``I - V χ`` system.
    This fused entry remains for one-shot callers.  Repeated-RHS consumers
    use :func:`batched_distributed_getrf` plus
    :func:`batched_distributed_getrs` through the opaque top-level
    :func:`distrib_la.factor` / :func:`distrib_la.solve` token surface.

    Input sharding: both ``A`` and ``B`` in ``P(None, 'x', 'y')``.  Output
    has the same shape and sharding as ``B``.  When ``donate=False`` (safe
    default), both ``A`` and ``B`` remain valid after the call.  When
    ``donate=True`` and ``CusolverMpBatchedSolveLuRowMajorDonatedFfi`` is
    exported, both ``A`` and ``B`` are donated and square local tiles transpose
    in-place with zero C++ tile scratch and zero XLA copies (``-2*M`` GPU HBM).

    ``one_tile``: :func:`lu_one_tile` in the plan's room (``Plan`` passes it, so the
    program caches key on the decision, never the room); None decides it in the 2 GiB
    getrs room.

    Restrictions: A (Nq, N, N), B (Nq, N, NRHS) with N % Px == 0,
    N % Py == 0, NRHS % Py == 0 — square N on both sides because
    cuSOLVERMp's descB must have the same row-block as descA (mb_b = N/Px).
    Dtypes F64 / C128.

    """
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError(
            f"batched_distributed_solve_lu: expected A of shape (Nq, N, N); "
            f"got {A.shape}")
    if (B.ndim != 3 or int(B.shape[0]) != int(A.shape[0])
            or int(B.shape[1]) != int(A.shape[1])):
        raise ValueError(
            f"batched_distributed_solve_lu: B must be (Nq, N, NRHS) with "
            f"Nq, N matching A; got A={A.shape}, B={B.shape}")
    if A.dtype != B.dtype:
        raise ValueError(f"A.dtype {A.dtype} != B.dtype {B.dtype}")
    Px, Py = _validate_mesh(mesh)
    nq = int(A.shape[0])
    n = int(A.shape[1])
    nrhs = int(B.shape[2])
    if n < 1:
        raise ValueError(
            f"batched_distributed_solve_lu: N must be >= 1; got N={n} (A.shape={A.shape})")
    if nrhs < 1:
        raise ValueError(
            f"batched_distributed_solve_lu: NRHS must be >= 1; got NRHS={nrhs} (B.shape={B.shape})")
    if n % Px != 0:
        raise ValueError(f"N={n} must be divisible by Px={Px}.")
    if n % Py != 0:
        raise ValueError(f"N={n} must be divisible by Py={Py}.")
    if nrhs % Py != 0:
        raise ValueError(f"NRHS={nrhs} must be divisible by Py={Py}.")

    loader.get_lib("CUDA")
    ctx_key = context_key(mesh, col_major=False)

    side, mb_a, nb_a = lu_layout(n, Px, Py, one_tile=one_tile)
    cols, nb_b = rhs_layout(nrhs, Py, mb_a != side // Px)
    mb_b = mb_a

    use_rm_donated = bool(donate) and nq >= 1 and _has_optional_target(
        _SOLVE_LU_RM_DONATED_TARGET, "CusolverMpBatchedSolveLuRowMajorDonatedFfi")
    use_rm = nq >= 1 and (use_rm_donated or loader.has_target(_SOLVE_LU_RM_TARGET, "CUDA"))
    live = (n // Px, nrhs // Py)
    padded_shape = (side // Px, cols // Py)
    needs_pad = (live != padded_shape) or (n != side)
    is_traced = isinstance(A, jax.core.Tracer) or isinstance(B, jax.core.Tracer)
    staged_pad = use_rm_donated and needs_pad and not is_traced

    if is_traced:
        # Trace-safe: invoke shard_map body directly with ZERO inner jax.jit or
        # nested donate_argnums; the enclosing jax.jit owns donation cleanly.
        attrs = dict(nq=nq, n=side, nrhs=cols,
                     mb_a=mb_a, nb_a=nb_a, mb_b=mb_b, nb_b=nb_b,
                     ctx_key=int(ctx_key))
        if use_rm_donated:
            A_local = jax.ShapeDtypeStruct((nq, side // Px, side // Py), A.dtype)
            X_local = jax.ShapeDtypeStruct((nq, side // Px, cols // Py), B.dtype)

            @partial(shard_map, mesh=mesh,
                     in_specs=(P(None, "x", "y"), P(None, "x", "y")),
                     out_specs=P(None, "x", "y"),
                     check_vma=False)
            def _solve_rm_donated_traced(local_A, local_B):
                local_A_p = _pad_tile(local_A, side // Px, side // Py, eye=True)
                local_B_p = _pad_tile(local_B, side // Px, cols // Py, eye=False)
                X, _a_dead = jax.ffi.ffi_call(
                    _SOLVE_LU_RM_DONATED_TARGET, (X_local, A_local),
                    input_output_aliases={0: 1, 1: 0},
                )(local_A_p, local_B_p, **attrs)
                if live == padded_shape:
                    return X
                return X[:, :live[0], :live[1]]

            return _solve_rm_donated_traced(A, B)
        if use_rm:
            X_local = jax.ShapeDtypeStruct((nq, side // Px, cols // Py), B.dtype)

            @partial(shard_map, mesh=mesh,
                     in_specs=(P(None, "x", "y"), P(None, "x", "y")),
                     out_specs=P(None, "x", "y"),
                     check_vma=False)
            def _solve_rm_traced(local_A, local_B):
                local_A_p = _pad_tile(local_A, side // Px, side // Py, eye=True)
                local_B_p = _pad_tile(local_B, side // Px, cols // Py, eye=False)
                X = jax.ffi.ffi_call(
                    _SOLVE_LU_RM_TARGET, X_local,
                    input_output_aliases={1: 0},
                )(local_A_p, local_B_p, **attrs)
                if live == padded_shape:
                    return X
                return X[:, :live[0], :live[1]]

            return _solve_rm_traced(A, B)

        X_local_T = jax.ShapeDtypeStruct((nq, cols // Py, side // Px), B.dtype)
        LU_local_T = jax.ShapeDtypeStruct((nq, side // Py, side // Px), A.dtype)

        @partial(shard_map, mesh=mesh,
                 in_specs=(P(None, "x", "y"), P(None, "x", "y")),
                 out_specs=P(None, "x", "y"),
                 check_vma=False)
        def _solve_traced(local_A, local_B):
            local_A_T = _pad_tile(jnp.transpose(local_A, (0, 2, 1)),
                                  side // Py, side // Px, eye=True)
            local_B_T = _pad_tile(jnp.transpose(local_B, (0, 2, 1)),
                                  cols // Py, side // Px, eye=False)
            X_T, _ = jax.ffi.ffi_call(
                _SOLVE_LU_TARGET, (X_local_T, LU_local_T),
                input_output_aliases={0: 1, 1: 0},
            )(local_A_T, local_B_T, **attrs)
            return jnp.transpose(X_T, (0, 2, 1))[:, :live[0], :live[1]]

        return _solve_traced(A, B)

    base_key = ("solve_lu", _mesh_key(mesh), A.dtype,
                nq, n, side, nrhs, cols, mb_a, nb_a, mb_b, nb_b, int(ctx_key), use_rm)
    key = base_key if not donate else (*base_key, "donate", use_rm_donated, is_traced)
    cached = _JIT_CACHE.get(key)
    if cached is None:
        _announce_lu("solve_lu", mesh, nq, n, side, nrhs, mb_a, nb_a, mb_b, nb_b, cols)
        attrs = dict(nq=nq, n=side, nrhs=cols,
                     mb_a=mb_a, nb_a=nb_a, mb_b=mb_b, nb_b=nb_b,
                     ctx_key=int(ctx_key))

        if use_rm_donated:
            A_local = jax.ShapeDtypeStruct((nq, side // Px, side // Py), A.dtype)
            X_local = jax.ShapeDtypeStruct((nq, side // Px, cols // Py), B.dtype)

            # Returning (A_dead, X) aligns XLA's input_output_alias {0:0, 1:1}
            # with ffi_call's {0:1, 1:0} so XLA emits ZERO copies and 0 temp;
            # the eager wrapper immediately calls A_dead.delete().
            @partial(shard_map, mesh=mesh,
                     in_specs=(P(None, "x", "y"), P(None, "x", "y")),
                     out_specs=(P(None, "x", "y"), P(None, "x", "y")),
                     check_vma=False)
            def _solve_rm_donated_core(local_A, local_B):
                X, A_dead = jax.ffi.ffi_call(
                    _SOLVE_LU_RM_DONATED_TARGET, (X_local, A_local),
                    input_output_aliases={0: 1, 1: 0},
                )(local_A, local_B, **attrs)
                return A_dead, X

            jit_core = jax.jit(_solve_rm_donated_core, donate_argnums=(0, 1))
            if staged_pad:
                @partial(shard_map, mesh=mesh,
                         in_specs=P(None, "x", "y"),
                         out_specs=P(None, "x", "y"),
                         check_vma=False)
                def _pad_a(local_A):
                    return _pad_tile(local_A, side // Px, side // Py, eye=True)

                @partial(shard_map, mesh=mesh,
                         in_specs=P(None, "x", "y"),
                         out_specs=P(None, "x", "y"),
                         check_vma=False)
                def _pad_b(local_B):
                    return _pad_tile(local_B, side // Px, cols // Py, eye=False)

                @partial(shard_map, mesh=mesh,
                         in_specs=P(None, "x", "y"),
                         out_specs=P(None, "x", "y"),
                         check_vma=False)
                def _unpad_x(local_X):
                    return local_X[:, :live[0], :live[1]]

                cached = (
                    jax.jit(_pad_a) if n != side else None,
                    jax.jit(_pad_b) if live != padded_shape else None,
                    jit_core,
                    jax.jit(_unpad_x) if live != padded_shape else None,
                )
            else:
                cached = jit_core
        elif use_rm:
            # Per-q row-major C++ solve: square B transposes in-place in X_out,
            # while non-donated A stays read-only via one reusable d_A_col scratch tile.
            X_local = jax.ShapeDtypeStruct((nq, side // Px, cols // Py), B.dtype)

            @partial(shard_map, mesh=mesh,
                     in_specs=(P(None, "x", "y"), P(None, "x", "y")),
                     out_specs=P(None, "x", "y"),
                     check_vma=False)
            def _solve_rm(local_A, local_B):
                local_A_p = _pad_tile(local_A, side // Px, side // Py, eye=True)
                local_B_p = _pad_tile(local_B, side // Px, cols // Py, eye=False)
                X = jax.ffi.ffi_call(
                    _SOLVE_LU_RM_TARGET, X_local,
                    input_output_aliases={1: 0},
                )(local_A_p, local_B_p, **attrs)
                if live == padded_shape:
                    return X
                return X[:, :live[0], :live[1]]

            cached = jax.jit(_solve_rm, donate_argnums=(1,) if donate else ())
        else:
            X_local_T = jax.ShapeDtypeStruct((nq, cols // Py, side // Px), B.dtype)
            LU_local_T = jax.ShapeDtypeStruct((nq, side // Py, side // Px), A.dtype)

            @partial(shard_map, mesh=mesh,
                     in_specs=(P(None, "x", "y"), P(None, "x", "y")),
                     out_specs=P(None, "x", "y"),
                     check_vma=False)
            def _solve(local_A, local_B):
                # A padded tile carries the identity on its padded diagonal and B
                # zero rows and columns there (lu_layout), so X's live block is
                # A's solution and its padded rows are zero.
                local_A_T = _pad_tile(jnp.transpose(local_A, (0, 2, 1)),
                                      side // Py, side // Px, eye=True)
                local_B_T = _pad_tile(jnp.transpose(local_B, (0, 2, 1)),
                                      cols // Py, side // Px, eye=False)
                # getrf and getrs work in place: the factors overwrite A and X
                # overwrites B, both declared, so XLA copies an operand only
                # while something still reads it.
                X_T, _ = jax.ffi.ffi_call(
                    _SOLVE_LU_TARGET, (X_local_T, LU_local_T),
                    input_output_aliases={0: 1, 1: 0},
                )(local_A_T, local_B_T, **attrs)
                return jnp.transpose(X_T, (0, 2, 1))[:, :live[0], :live[1]]

            cached = jax.jit(_solve, donate_argnums=(0, 1) if donate else ())
        _JIT_CACHE[key] = cached

    if donate and _shares_buffer(A, B):
        from lxkit import device_copy
        B = device_copy(B)

    if use_rm_donated:
        if staged_pad:
            jit_pad_a, jit_pad_b, jit_core, jit_unpad_x = cached
            A_p = B_p = X = a_dead = None
            try:
                if jit_pad_a is not None:
                    A_p = jit_pad_a(A)
                    if not A.is_deleted():
                        A.delete()
                    A_run = A_p
                else:
                    A_run = A
                if jit_pad_b is not None:
                    B_p = jit_pad_b(B)
                    if not B.is_deleted():
                        B.delete()
                    B_run = B_p
                else:
                    B_run = B
                a_dead, X = jit_core(A_run, B_run)
                if not isinstance(a_dead, jax.core.Tracer) and not a_dead.is_deleted():
                    a_dead.delete()
                if jit_unpad_x is not None:
                    X_out = jit_unpad_x(X)
                    if not X.is_deleted():
                        X.delete()
                    return X_out
                res = X
                X = None
                return res
            except BaseException:
                for buf in (a_dead, X, B_p, A_p):
                    if buf is not None and not isinstance(buf, jax.core.Tracer) and not buf.is_deleted():
                        buf.delete()
                raise
        a_dead = None
        try:
            a_dead, X = cached(A, B)
        finally:
            if a_dead is not None and not isinstance(a_dead, jax.core.Tracer) and not a_dead.is_deleted():
                a_dead.delete()
        return X
    return cached(A, B)
