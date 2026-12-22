"""``distributed_eigh`` on ELPA -- the ROCM leg's distributed Hermitian eigensolver.

ELPA 2026.02.001 on the AMD GPU (``config/frontier/build_elpa_hip.sh``, bound by
``cpp/elpa/eigh_ffi.cc``).  The ONLY solver is ELPA's ONE-stage path: GPU
tridiagonalization, GPU divide-and-conquer, GPU back-transformation.  Measured on MI250X
(ELPA_ROCM_REPORT.md), P=4 (2x2), cold wall, sampled residual/orthogonality <= 1.9e-14:

    n       complex128: 1-stage  2-stage  former lib   float64: 1-stage  2-stage  former lib
    20480               23.1     71.5     121.8                  15.3     34.5     84.4
    30720               56.5     186.6    aborts                 33.7     88.2     213.6

ELPA's two-stage path is NOT reachable: it is slower on this hardware at every size measured
and returns wrong eigenvectors (sampled residual and orthogonality ~0.1) on the 4x4 grid
at n >= 47104 (ELPA 2026.02.001; ELPA_TWO_STAGE_UPSTREAM_REPORT.md).  The handler pins
ELPA_SOLVER_1STAGE and refuses ``ELPA_FORCE_*`` environment overrides.

The operand contract (that of the eigh this backend replaced): each rank's
``(N/p, N/p)`` block, locally transposed to column-major bytes, read as ELPA's block-cyclic
local array at tile ``nb | N/p`` on the square ``p x p`` grid, so ELPA solves
``Pi A Pi^T``; the eigenvector rows come back in ``A``'s order and only Q's columns are
permuted back (:mod:`distrib_la._cyclic`).  The handler runs on the per-mesh MPI
context (:mod:`distrib_la._mesh_ctx`), as ScaLAPACK does.

Tile: ELPA's GPU kernels need ``nb`` a power of two (any other value silently moves work
to the host).  1-stage: nb 64 and 128 measured equal (20480, both dtypes: 23.1 vs 23.0 s
complex128, 15.3 vs 15.5 s float64), so 64, which divides more local edges.  A local edge with
no such divisor is padded to the next multiple of the tile, with sentinel eigenvalues below
the spectrum (:func:`pad_with_sentinels`).

Device memory, all of it XLA's (inside the arena) during the solve:

* ELPA overwrites its input: the transposed operand (an XLA temporary, never the caller's
  ``A``) is aliased to a scratch output (``input_output_aliases``), so there is no copy;
* ELPA's own device buffers come from the workspace's pool through the patched library's
  ``lorrax_elpa_set_device_allocator``; the pool is the lower envelope of ELPA's measured
  live high-water (:func:`pool_bytes`); a larger need falls back to a device malloc outside
  the arena, counted (``LORRAX_DEBUG_PRINT=1`` prints it);
* every rocBLAS handle ELPA created gets a user-owned workspace from the workspace's tail
  (``rocblas_set_workspace``; :func:`rocblas_bytes`), detached after the call, so rocBLAS
  and rocSOLVER (``stedc``) hold no device memory between calls.  A too-small rocBLAS
  workspace makes the call fail without computing: the patched ELPA counts every failed
  rocBLAS/rocSOLVER status and the handler refuses the solve (no silent result).
"""
from __future__ import annotations

from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from distrib_la import _mesh_ctx, loader
from distrib_la._cyclic import cyclic_to_block, pad_with_sentinels
from distrib_la.resolve import mesh_key

__all__ = ["batched_distributed_eigh", "distributed_eigh", "eigh_layout",
           "workspace_bytes", "pool_bytes", "rocblas_bytes"]

_EIGH_FFI_TARGET = "lorrax_elpa_eigh"
_BATCHED_EIGH_FFI_TARGET = "lorrax_elpa_batched_eigh"
_ALIGN = 256

#: Preferred tile per dtype (measured, module docstring) and the smallest tile used before
#: padding instead.
_TILE = {"complex128": 64, "float64": 64}
_TILE_MIN = 64

#: ELPA's live device high-water through the allocator hook, per rank:
#: ``POOL_PER_LOCAL2[dtype] * (N/p)^2 + POOL_PER_LOCAL * (N/p)`` bytes, the lower envelope
#: of the measured points, MI250X, P = 4 and 16 (ELPA_ROCM_REPORT.md, table "pool";
#: tests/test_distrib_la_elpa_gate.py carries them): 1.5 complex128 / 2 float64 local
#: matrices.
POOL_PER_LOCAL2 = {"complex128": 24.0, "float64": 16.0}
POOL_PER_LOCAL = 2048.0

#: rocBLAS workspace per ELPA rocBLAS handle: rocBLAS's managed high-water per handle,
#: MI250X, ROCm 7.14.1, ELPA 2026.02.001, 2x2, L = side/p = 10240 and 25600 (job 5700309,
#: ELPA_ROCM_REPORT.md addendum), fitted through both points and scaled by
#: :data:`_RB_MARGIN`; never below rocBLAS's 32 MiB default:
#:   solver handle 0 (rocsolver_dstedc in ELPA's solve_tridi, both dtypes): 0.454 / 2.657 GB
#:     -> 3.8707 L^2 + 4700 L (ELPA's sub-problems are L/2 at p = 2, smaller at p >= 4);
#:   BLAS handle 0 (back-transformation): c128 0.203 / 0.454, f64 0.118 / 0.244 GB
#:     -> 1024 * itemsize * L + 34 MB;
#:   every other handle: never above the 32 MiB default.
#: (Job 5700309 counted 15 rocBLAS handles in the process: ELPA's 14 plus the bench driver's.)
_RB_STEDC = (3.8707, 4700.0)
_RB_BACK = (1024.0, 34.0e6)
_RB_OTHER = 32 << 20
_RB_MARGIN = 1.25

_JIT_CACHE: dict = {}


def _pow2_floor(x: int) -> int:
    return 1 << (max(1, int(x)).bit_length() - 1)


def eigh_layout(n: int, p: int, dtype) -> Tuple[int, int]:
    """``(N, nb)``: the side ELPA solves an ``n x n`` eigh at on a ``p x p`` grid, and its tile.

    ``nb`` is the preferred power-of-two tile when it divides ``n/p``, else the largest
    power of two in ``[_TILE_MIN, preferred]`` that does; otherwise the local edge is padded
    to the next multiple of the preferred tile (fewer than ``nb`` rows per rank).  A local
    edge below the tile uses the largest power of two not above it (the one-device route
    serves such sizes by default).
    """
    pref = _TILE[jnp.dtype(dtype).name]
    local = n // p
    if local < pref:
        nb = _pow2_floor(local)
        return (n, nb) if local % nb == 0 else (p * (-(-local // nb) * nb), nb)
    nb = pref
    while nb >= _TILE_MIN:
        if local % nb == 0:
            return n, nb
        nb //= 2
    return p * (-(-local // pref) * pref), pref


def _align(b: float) -> int:
    return -(-int(b) // _ALIGN) * _ALIGN


_AGREED_ELPA_THREADS: int | None = None


def _elpa_uses_openmp() -> bool:
    """True unless the loaded ROCm FFI library reports ELPA built with --disable-openmp.

    Defaults to ``True`` when the ROCm ``.so`` is not loaded or predates
    ``lrx_elpa_has_openmp`` so CPU unit tests and legacy builds stay conservative.
    """
    import ctypes
    lib = loader._LIBS.get("ROCM")
    if lib is None:
        return True
    fn = getattr(lib, "lrx_elpa_has_openmp", None)
    if fn is None:
        return True
    try:
        if isinstance(fn, ctypes._CFuncPtr):
            fn.argtypes = []
            fn.restype = ctypes.c_int
        return bool(int(fn()))
    except Exception:
        return True


def _local_elpa_threads() -> int:
    if not _elpa_uses_openmp():
        return 1
    import os
    try:
        aff = max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        aff = None
    v = (os.environ.get("OMP_NUM_THREADS") or "").split(",")[0].strip()
    if v.isdigit() and int(v) > 0:
        omp_max = int(v)
        return max(1, min(omp_max, aff)) if aff is not None else max(1, omp_max)
    if aff is not None:
        return aff
    return max(1, int(os.cpu_count() or 1))


def elpa_threads() -> int:
    """ELPA's OpenMP thread count in this process, aligned with C++ ``affinity_threads()``.

    Returns ``1`` directly (skipping the startup KV collective) when the loaded
    ROCm FFI library reports ELPA was built with ``--disable-openmp`` (saving
    384 MiB/rank of unused rocBLAS handle workspaces at ``T = 7``).  Otherwise
    takes ``OMP_NUM_THREADS``'s first positive value when set, capped by the
    process's CPU affinity count (falling back to affinity count or
    ``os.cpu_count()`` when unset, minimum 1).  When ``jax.process_count() > 1``,
    agrees the minimum across all ranks once via host coordination and caches it
    so differing ``sched_getaffinity`` across nodes never yields rank-divergent
    XLA workspace shapes.  ELPA creates ``2*T + 1`` rocBLAS/rocSOLVER handles
    per object.
    """
    global _AGREED_ELPA_THREADS
    if not _elpa_uses_openmp():
        return 1
    if int(jax.process_count()) <= 1:
        return _local_elpa_threads()
    if _AGREED_ELPA_THREADS is not None:
        return _AGREED_ELPA_THREADS
    local = _local_elpa_threads()
    from distrib_la.plan import _exchange
    rows = _exchange("elpa_threads", {"v": int(local)})
    agreed = max(1, min(int(r["v"]) for r in rows))
    _AGREED_ELPA_THREADS = agreed
    return agreed


def rocblas_regions(side: int, p: int, dtype) -> Tuple[int, int, int]:
    """``(back, stedc, other)``: rocBLAS workspace bytes for BLAS handle 0, solver handle 0
    and each other handle (module constants)."""
    local = side // p
    item = jnp.dtype(dtype).itemsize
    a, b = _RB_STEDC
    stedc = max(_RB_OTHER, _RB_MARGIN * (a * local * local + b * local))
    c, d = _RB_BACK
    back = max(_RB_OTHER, _RB_MARGIN * (c * item * local + d))
    return _align(back), _align(stedc), _align(_RB_OTHER)


def rocblas_bytes(side: int, p: int, dtype, threads: int | None = None) -> int:
    """The rocBLAS tail of the workspace: one region per ELPA rocBLAS handle, 2 T + 1 for
    T :func:`elpa_threads` (matching ``src/ffi/cpp/elpa/eigh_ffi.cc``: BLAS handle 0,
    solver handle 0, plus ``2 * max(1, T) - 1`` other handles)."""
    back, stedc, other = rocblas_regions(side, p, dtype)
    t = elpa_threads() if threads is None else int(threads)
    return back + stedc + (2 * max(1, t) - 1) * other


def pool_bytes(side: int, p: int, dtype) -> int:
    """ELPA's device pool for a side-``side`` solve on a ``p x p`` grid (module constants)."""
    local = side // p
    b = POOL_PER_LOCAL2[jnp.dtype(dtype).name] * local * local + POOL_PER_LOCAL * local
    return -(-int(b) // _ALIGN) * _ALIGN


def workspace_bytes(side: int, p: int, dtype, threads: int | None = None) -> int:
    """The handler's workspace: ELPA's pool, then the rocBLAS regions."""
    return pool_bytes(side, p, dtype) + rocblas_bytes(side, p, dtype, threads)


def _last_row_coupled(solve, *, mesh=None, compute_evecs: bool = True):
    """``solve`` (an eigh returning ``(W, Q)``, Q's rows the operand's) with the operand's last row coupled.

    Rank-agnostic over ``(..., side, side)`` so batched solves run ONE batched
    check across the entire stack.  When ``mesh`` is supplied, the coupled-row
    predicate runs strictly INSIDE ``shard_map`` on each rank's local tile
    (reduces only a replicated ``int32`` max-row index via ``pmax``, NEVER
    materializing a global ``(side, side)`` predicate array).  ELPA
    (2026.02.001, 1-stage, AMD GPU) returns wrong pairs when the LAST row is
    decoupled (a zero-row or sentinel block at the global tail); swap the last
    row/column with the last coupled one (O(n) movement) and, when
    ``compute_evecs=True``, the vectors' rows back.
    """
    def run(a):
        side = int(a.shape[-1])
        use_sharded = (
            mesh is not None
            and a.ndim in (2, 3)
            and side % int(mesh.shape["x"]) == 0
            and side % int(mesh.shape["y"]) == 0
        )
        if use_sharded:
            px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
            r_loc, c_loc = side // px, side // py
            spec = P(*((None,) * (a.ndim - 2)), "x", "y")

            @partial(shard_map, mesh=mesh, in_specs=spec, out_specs=P(), check_vma=False)
            def _find_last_coupled(a_loc):
                ix = jax.lax.axis_index("x")
                iy = jax.lax.axis_index("y")
                row_idx = ix * r_loc + jnp.arange(r_loc, dtype=jnp.int32)
                col_idx = iy * c_loc + jnp.arange(c_loc, dtype=jnp.int32)
                off_diag = row_idx[:, None] != col_idx[None, :]
                row_coupled = jnp.any((a_loc != 0) & off_diag, axis=-1)
                max_row_loc = jnp.max(
                    jnp.where(row_coupled, row_idx, jnp.int32(-1)), axis=-1
                )
                max_row = (
                    max_row_loc
                    if px * py == 1
                    else jax.lax.pmax(max_row_loc, ("x", "y"))
                )
                return jnp.where(max_row >= 0, max_row, jnp.int32(side - 1))

            j = _find_last_coupled(a)
        else:
            i = jnp.arange(side, dtype=jnp.int32)
            coupled = jnp.any((a != 0) & (i[:, None] != i[None, :]), axis=-1)
            j = jnp.where(
                jnp.any(coupled, axis=-1),
                jnp.int32(side - 1) - jnp.argmax(coupled[..., ::-1], axis=-1).astype(jnp.int32),
                jnp.int32(side - 1),
            )
        no_swap = jnp.all(j == side - 1)
        a_in = jax.lax.cond(
            no_swap,
            lambda x: x,
            lambda x: _swap(_swap(x, j, -2, mesh=mesh), j, -1, mesh=mesh),
            a,
        )
        W, Q = solve(a_in)
        if not compute_evecs:
            return W, Q
        Q_out = jax.lax.cond(
            no_swap,
            lambda q: q,
            lambda q: _swap(q, j, -2, mesh=mesh),
            Q,
        )
        return W, Q_out
    return run


def _swap(a, j, axis, *, mesh=None):
    """``a`` ``(..., side, side)`` with index ``j`` and the last index exchanged along ``axis``
    (rows ``-2``/``0`` or columns ``-1``/``1``).

    On a 2D face mesh, runs strictly INSIDE ``shard_map`` transporting ONLY the
    two local line slices via ``lax.all_gather`` (zero global ``(side, side)``
    masks and zero floating-point ``all-reduce``).
    """
    ax = axis if axis >= 0 else a.ndim + axis
    n = int(a.shape[ax])
    if (
        mesh is not None
        and a.ndim in (2, 3)
        and ax in (a.ndim - 2, a.ndim - 1)
        and int(a.shape[-2]) % int(mesh.shape["x"]) == 0
        and int(a.shape[-1]) % int(mesh.shape["y"]) == 0
    ):
        spec = P(*((None,) * (a.ndim - 2)), "x", "y")
        is_row = ax == a.ndim - 2
        mesh_ax = "x" if is_row else "y"
        p_ax = int(mesh.shape[mesh_ax])
        loc_dim = n // p_ax
        nd = a.ndim

        @partial(shard_map, mesh=mesh, in_specs=(spec, P()), out_specs=spec, check_vma=False)
        def _swap_sharded(a_loc, j_in):
            rank_ax = jax.lax.axis_index(mesh_ax)
            g_start = rank_ax * loc_dim
            j_arr = jnp.asarray(j_in, dtype=jnp.int32)
            last_idx = jnp.int32(n - 1)
            j_rel = jnp.clip(j_arr - g_start, 0, loc_dim - 1)
            last_rel = jnp.int32(loc_dim - 1)
            owner_j = j_arr // loc_dim

            if nd == 2:
                cand_j = a_loc[j_rel, :] if is_row else a_loc[:, j_rel]
                cand_last = a_loc[last_rel, :] if is_row else a_loc[:, last_rel]
                if p_ax == 1:
                    line_j, line_last = cand_j, cand_last
                else:
                    pair = jnp.stack((cand_j, cand_last), axis=0)
                    gathered = jax.lax.all_gather(pair, mesh_ax, axis=0)
                    line_j = gathered[owner_j, 0]
                    line_last = gathered[p_ax - 1, 1]
                loc_i = g_start + jnp.arange(loc_dim, dtype=jnp.int32)
                if is_row:
                    at_j = (loc_i == j_arr)[:, None]
                    at_last = (loc_i == last_idx)[:, None]
                    return jnp.where(at_j, line_last[None, :], jnp.where(at_last, line_j[None, :], a_loc))
                at_j = (loc_i == j_arr)[None, :]
                at_last = (loc_i == last_idx)[None, :]
                return jnp.where(at_j, line_last[:, None], jnp.where(at_last, line_j[:, None], a_loc))

            nq_loc = int(a_loc.shape[0])
            q_idx = jnp.arange(nq_loc, dtype=jnp.int32)
            j_vec = jnp.broadcast_to(j_arr, (nq_loc,))
            j_rel_v = jnp.clip(j_vec - g_start, 0, loc_dim - 1)
            owner_j_v = j_vec // loc_dim
            cand_j = a_loc[q_idx, j_rel_v, :] if is_row else a_loc[q_idx, :, j_rel_v]
            cand_last = a_loc[:, last_rel, :] if is_row else a_loc[:, :, last_rel]
            if p_ax == 1:
                line_j, line_last = cand_j, cand_last
            else:
                pair = jnp.stack((cand_j, cand_last), axis=0)  # (2, nq, other)
                gathered = jax.lax.all_gather(pair, mesh_ax, axis=0)  # (p_ax, 2, nq, other)
                line_j = gathered[owner_j_v, 0, q_idx, :]
                line_last = gathered[p_ax - 1, 1, :, :]
            loc_i = g_start + jnp.arange(loc_dim, dtype=jnp.int32)
            if is_row:
                at_j = loc_i[None, :, None] == j_vec[:, None, None]
                at_last = (loc_i == last_idx)[None, :, None]
                return jnp.where(at_j, line_last[:, None, :], jnp.where(at_last, line_j[:, None, :], a_loc))
            at_j = loc_i[None, None, :] == j_vec[:, None, None]
            at_last = (loc_i == last_idx)[None, None, :]
            return jnp.where(at_j, line_last[:, :, None], jnp.where(at_last, line_j[:, :, None], a_loc))

        return _swap_sharded(a, jnp.asarray(j, dtype=jnp.int32))

    i = jnp.arange(n).reshape((1,) * ax + (n,) + (1,) * (a.ndim - ax - 1))
    at = lambda k: i == jnp.asarray(k)[..., None, None]
    def line(k):
        selected = jnp.where(at(k), a, jnp.zeros((), a.dtype))
        return jnp.sum(selected, axis=ax, keepdims=True)
    return jnp.where(at(j), line(n - 1), jnp.where(at(n - 1), line(j), a))


def _validate_eigh_args(A: jax.Array, mesh: Mesh, *, ndim: int,
                        block_size: int | None, side: int | None, who: str):
    if A.ndim != ndim or A.shape[-2] != A.shape[-1]:
        want = "a square matrix" if ndim == 2 else "(Nq, N, N)"
        raise ValueError(f"elpa {who}: expected {want}, got {A.shape}")
    if A.dtype not in (jnp.complex128, jnp.float64):
        raise ValueError(f"elpa {who}: dtype {A.dtype} (supported: complex128, float64)")
    p, q = _mesh_ctx.validate_mesh(mesh, require_square=True)
    n = int(A.shape[-1])
    if n % p:
        raise ValueError(f"elpa {who}: n={n} must be divisible by mesh axis size {p}.")
    if side is None:
        side, nb = eigh_layout(n, p, A.dtype)
    else:
        side = int(side)
        nb = eigh_layout(side, p, A.dtype)[1]
    if block_size is not None:
        nb = int(block_size)
    local = side // p
    if side < n or side % p or nb < 1 or nb & (nb - 1) or local % nb:
        raise ValueError(f"elpa {who}: tile {nb} must be a power of two dividing "
                         f"the solve tile {local} (side {side}, {p}x{q} mesh).")
    return p, q, n, side, nb, local


def distributed_eigh(A: jax.Array, *, mesh: Mesh, compute_evecs: bool = True,
                     block_size: int | None = None,
                     side: int | None = None) -> Tuple[jax.Array, jax.Array]:
    """Distributed Hermitian eigendecomposition on ELPA (ROCM leg).

    The module's operand contract: ``A`` square, float64 or
    complex128, sharded ``P('x','y')`` on a square ``('x','y')`` mesh; returns ``W``
    ``(n,)`` ascending, replicated, and ``Q`` ``(n, n)`` with the eigenvectors as columns,
    ``P('x','y')``.  ``block_size`` must be a power of two dividing ``side/p``; ``side``
    defaults to :func:`eigh_layout`'s.  ELPA's one-stage solver only (module docstring).
    """
    p, q, n, side, nb, local = _validate_eigh_args(
        A, mesh, ndim=2, block_size=block_size, side=side, who="distributed_eigh")
    _mesh_ctx.ensure_registered(mesh, _EIGH_FFI_TARGET)
    ctx_key = _mesh_ctx.context_key(mesh)
    key = ("eigh", mesh_key(mesh), A.dtype, n, side, nb, bool(compute_evecs), int(ctx_key),
           elpa_threads())
    fn = _JIT_CACHE.get(key)
    if fn is None:
        threads = elpa_threads()
        back, stedc, other = rocblas_regions(side, p, A.dtype)
        results = (jax.ShapeDtypeStruct((side,), jnp.float64),
                   jax.ShapeDtypeStruct((local, local), A.dtype),
                   jax.ShapeDtypeStruct((workspace_bytes(side, p, A.dtype, threads),), jnp.uint8),
                   jax.ShapeDtypeStruct((local, local), A.dtype))     # ELPA's destroyed input
        attrs = dict(n=side, nb=nb, ctx_key=int(ctx_key), compute_evecs=bool(compute_evecs),
                     pool_bytes=pool_bytes(side, p, A.dtype), rb_back_bytes=back,
                     rb_stedc_bytes=stedc, rb_other_bytes=other)

        @partial(shard_map, mesh=mesh, in_specs=P("x", "y"), out_specs=(P(), P("x", "y")),
                 check_vma=False)
        def _call(local_A):
            # Col-major bytes of the rank's block (ELPA's local array); see the module note.
            # Operand 0 (the transposed block, an XLA temporary) IS result 3: ELPA works in place.
            W, Q_T = jax.ffi.ffi_call(_EIGH_FFI_TARGET, results, input_output_aliases={0: 3})(
                jnp.transpose(local_A, (1, 0)), **attrs)[:2]
            # Q_T's rows are Q's columns (the eigenvalue index, over 'y'), block-cyclic at
            # nb < N/p: into W's ascending order, then untranspose (Q at P('x','y')).
            if not compute_evecs:
                return W, Q_T
            if nb != local:
                Q_T = cyclic_to_block(Q_T, n=side, p=q, mb=nb, axis="y")
            return W, jnp.transpose(Q_T, (1, 0))

        face = NamedSharding(mesh, P("x", "y"))
        _call = _last_row_coupled(_call, mesh=mesh, compute_evecs=bool(compute_evecs))  # the padded side's sentinel tail included

        def _padded(a):
            whole = jax.lax.with_sharding_constraint(pad_with_sentinels(a, side), face)
            W, Q = _call(whole)
            W, Q = W[side - n:], Q[:n, side - n:]
            return W, jax.lax.with_sharding_constraint(Q, face)

        # No donation: plan.DONATES declares eigh as donating nothing.
        fn = jax.jit(_call if side == n else _padded)
        _JIT_CACHE[key] = fn
    return fn(A)


def batched_distributed_eigh(
    A: jax.Array, *, mesh: Mesh, compute_evecs: bool = True,
    block_size: int | None = None,
    side: int | None = None,
) -> Tuple[jax.Array, jax.Array]:
    """Batched distributed Hermitian eigendecomposition on ELPA (ROCM leg).

    Solves an ``(Nq, N, N)`` stack at ``P(None, 'x', 'y')`` in ONE FFI call with an
    O(1) single-matrix workspace (``WS_out``), amortizing handle lookup, rocBLAS
    workspace binding, allocator hook setup, and stream sync once per batch.  Falls
    back to ``lax.scan`` over :func:`distributed_eigh` when the loaded ROCM library
    does not export ``lorrax_elpa_batched_eigh``.
    """
    p, q, n, side, nb, local = _validate_eigh_args(
        A, mesh, ndim=3, block_size=block_size, side=side, who="batched_distributed_eigh")
    nq = int(A.shape[0])
    if not loader.has_target(_BATCHED_EIGH_FFI_TARGET, "ROCM"):
        def _one(carry, a):
            return carry, distributed_eigh(
                a, mesh=mesh, compute_evecs=compute_evecs,
                block_size=nb, side=side,
            )
        _, (W, Q) = jax.lax.scan(_one, None, A, unroll=1)
        return W, Q
    _mesh_ctx.ensure_registered(mesh, _BATCHED_EIGH_FFI_TARGET)
    ctx_key = _mesh_ctx.context_key(mesh)
    threads = elpa_threads()
    key = ("batched_eigh", mesh_key(mesh), A.dtype, nq, n, side, nb,
           bool(compute_evecs), int(ctx_key), threads)
    fn = _JIT_CACHE.get(key)
    if fn is None:
        back, stedc, other = rocblas_regions(side, p, A.dtype)
        results = (jax.ShapeDtypeStruct((nq, side), jnp.float64),
                   jax.ShapeDtypeStruct((nq, local, local), A.dtype),
                   jax.ShapeDtypeStruct((workspace_bytes(side, p, A.dtype, threads),), jnp.uint8),
                   jax.ShapeDtypeStruct((nq, local, local), A.dtype))
        attrs = dict(nq=nq, n=side, nb=nb, ctx_key=int(ctx_key),
                     compute_evecs=bool(compute_evecs),
                     pool_bytes=pool_bytes(side, p, A.dtype), rb_back_bytes=back,
                     rb_stedc_bytes=stedc, rb_other_bytes=other)

        @partial(shard_map, mesh=mesh, in_specs=P(None, "x", "y"),
                 out_specs=(P(), P(None, "x", "y")), check_vma=False)
        def _call(local_A):
            W, Q_T = jax.ffi.ffi_call(_BATCHED_EIGH_FFI_TARGET, results,
                                      input_output_aliases={0: 3})(
                jnp.transpose(local_A, (0, 2, 1)), **attrs)[:2]

            if not compute_evecs:
                return W, Q_T

            def _postprocess_slice(q_tile):
                if nb != local:
                    q_tile = cyclic_to_block(q_tile, n=side, p=q, mb=nb, axis="y")
                return jnp.transpose(q_tile, (1, 0))

            # Convert one q slice at a time in-place so cyclic->block and transpose
            # use O(1 * tile) scratch instead of O(nq * tile) across the whole batch.
            if nq == 1:
                Q = _postprocess_slice(Q_T[0])[None]
            else:
                def _step(q_buf, qi):
                    sl = jax.lax.dynamic_index_in_dim(q_buf, qi, axis=0, keepdims=False)
                    out = _postprocess_slice(sl)
                    return jax.lax.dynamic_update_slice_in_dim(q_buf, out[None], qi, axis=0), None

                Q, _ = jax.lax.scan(_step, Q_T, jnp.arange(nq, dtype=jnp.int32), unroll=1)
            return W, Q

        face = NamedSharding(mesh, P(None, "x", "y"))
        _call = _last_row_coupled(_call, mesh=mesh, compute_evecs=bool(compute_evecs))

        def _padded(a):
            whole = jax.lax.with_sharding_constraint(
                jax.vmap(lambda m: pad_with_sentinels(m, side))(a), face)
            W, Q = _call(whole)
            W, Q = W[:, side - n:], Q[:, :n, side - n:]
            return W, jax.lax.with_sharding_constraint(Q, face)

        fn = jax.jit(_call if side == n else _padded)
        _JIT_CACHE[key] = fn
    return fn(A)
