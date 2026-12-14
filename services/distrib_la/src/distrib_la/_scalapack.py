"""ScaLAPACK FFI backend — host-platform distributed linear algebra.

Ported verbatim from LORRAX ``src/ffi/linalg/_scalapack.py`` at 96a6399
(itself the wave-2 merge of the former ``ffi.scalapack`` package:
``eigh.py`` — ``pXheevd``, the permanent CPU backend for distributed eigh —
and ``solve_lu.py`` — ``pXgetrf``/``pXgetrs``, the distributed LU).
Nothing is renamed; the only edits are the import lines.

**ScaLAPACK is a published API, not a product.**  Which implementation is
linked (MKL / LibSci / netlib / AOCL) is decided in
``src/ffi/cpp/CMakeLists.txt`` and nothing here can observe it — do not
write a vendor name into this family's code as if it were a fact about the
build.  Both ops need a SQUARE or 1-D ``('x','y')`` mesh (square descriptor
blocks, one tile per rank).

The mesh-context lifecycle (``ensure_registered`` / ``get_or_init_context`` /
``validate_mesh``) is :mod:`._mesh_ctx`'s: the BLACS grid is built on that
context's rank-remapped MPI comm.

Section docstrings from the merged modules follow inline.
"""
from __future__ import annotations

from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from jax import shard_map
from distrib_la._cyclic import cyclic_to_block, largest_divisor, pad_with_sentinels
from distrib_la._mesh_ctx import ensure_registered, context_key, validate_mesh
from distrib_la.resolve import mesh_key as _mesh_key

__all__ = [
    "batched_distributed_eigh",
    "distributed_eigh",
    "eigh_layout",
    "validate_eigh_mesh",
    "batched_distributed_solve_lu",
]

# =========================================================================
#  eigh  (merged from scalapack/eigh.py; original docstring below)
# =========================================================================
"""``batched_distributed_eigh`` — ScaLAPACK ``pzheevd`` / ``pdsyevd``.

The **permanent CPU backend for distributed Hermitian eigendecomposition**
(``distrib_la.resolve_backend('eigh', 'distributed', <cpu mesh>)``).  The former
alternative's host ``heev`` SIGSEGVed deterministically on this stack — bug L-2, reproduced
down to a 1×1 mesh, single rank — while ScaLAPACK's routines on the SAME
library and MPI context are clean.

Layout contract
---------------
::

    A : (Nq, N, N)  P(None, 'x', 'y')     Hermitian (lower triangle read)
    W : (Nq, N)     REPLICATED float64    ascending eigenvalues
    Z : (Nq, N, N)  P(None, 'x', 'y')     eigenvectors as COLUMNS,
                                          A[q] @ Z[q] == Z[q] @ diag(W[q])

``A`` is not donated (``pXheevd`` destroys its input, so the handler stages
each q into a scratch block).

Mesh restriction: ``pXheevd`` requires SQUARE descriptor blocks
(``MB_A == NB_A``), so with the one-tile-per-rank layout only **square and
1-D** meshes are layout-consistent (block ``g = N / max(Px, Py)``) — the
same geometry class as :func:`batched_distributed_solve_lu`; ``1×q`` is
allowed too.  Host-only:
on a GPU mesh use the cuSOLVERMp backend.

GAUGE WARNING for callers: eigenVECTORS are not mesh-invariant.  Any
degenerate (or numerically near-degenerate) eigenvalue leaves an arbitrary
unitary rotation inside its subspace, and the block-cyclic reduction picks
a different representative on a different process grid.  Compare
gauge-INVARIANT combinations (``W``, ``Z f(W) Zᴴ``, a projector, a
pseudo-inverse) across meshes — never ``Z`` itself.
"""

_EIGH_TARGET = "lorrax_scalapack_eigh"

# Block-cyclic relabeling (Pi A Pi^T) on square grids via distrib_la._cyclic:
# keeps ScaLAPACK panels in [64, 128] with zero input movement, eliminating
# trailing-panel load imbalance and MKL's O(N^2/P) lwork blowup / LP64 overflow.
_BLOCK_MIN = 64
_BLOCK_MAX = 128

# jit(shard_map) cache per signature — eager shard_map re-traces per call.
_JIT_CACHE: dict = {}


def eigh_layout(n: int, p: int) -> tuple[int, int]:
    """``(side, nb)``: solve side and square block for ScaLAPACK eigh on a ``p x p`` grid.

    On ``1 x 1``, ``nb = min(n, _BLOCK_MIN)`` with no padding (``Pi = I``).
    On ``p x p`` (``p > 1``), tiles up to ``_BLOCK_MAX`` stay one tile per rank;
    larger tiles use the largest divisor in ``[_BLOCK_MIN, _BLOCK_MAX]``, padding
    at most ``_BLOCK_MIN - 1`` rows per rank with sentinel eigenvalues when none exists.
    """
    local = n // p
    if p == 1:
        return n, min(local, _BLOCK_MIN)
    if local <= _BLOCK_MAX:
        return n, local
    block = largest_divisor(local, _BLOCK_MAX)
    if block >= _BLOCK_MIN:
        return n, block
    padded = next(m for m in range(local, local + _BLOCK_MIN)
                  if largest_divisor(m, _BLOCK_MAX) >= _BLOCK_MIN)
    return p * padded, largest_divisor(padded, _BLOCK_MAX)


def validate_eigh_mesh(mesh: Mesh) -> tuple[int, int]:
    """``(Px, Py)`` for a mesh this backend can run on; raises otherwise.

    THE call-time geometry guard, mirrored by
    ``distrib_la.resolve._check_geometry`` so a resolved ``'scalapack'``
    is a promise the call keeps (the lesson of bug L-1).
    """
    Px, Py = validate_mesh(mesh)
    if Px > 1 and Py > 1 and Px != Py:
        raise ValueError(
            f"scalapack eigh: mesh {Px}x{Py} unsupported — pXheevd needs "
            f"square descriptor blocks (MB == NB), which the "
            f"one-tile-per-rank layout only gives on square or 1-D meshes.")
    return Px, Py


def batched_distributed_eigh(
    A: jax.Array, *, mesh: Mesh, block_size: int | None = None,
) -> Tuple[jax.Array, jax.Array]:
    """Eigendecompose every ``A[q]`` with ScaLAPACK's divide & conquer.

    One FFI call for the whole stack (the handler loops q internally,
    reusing one descriptor and one pooled workspace), so ``Nq`` matrices cost
    one collective-serialisation round, not ``Nq``.  On square grids, applies
    zero-movement block-cyclic relabeling (``Pi A Pi^T``, :func:`eigh_layout`)
    and un-permutes eigenvectors via :func:`distrib_la._cyclic.cyclic_to_block`.

    See the module docstring for the sharding contract and the gauge
    warning.
    """
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError(
            f"scalapack eigh: expected A of shape (Nq, N, N); got {A.shape}")

    plat = mesh.devices.flat[0].platform
    if plat != "cpu":
        raise ValueError(
            f"scalapack eigh is host-only but the mesh devices are {plat!r}; "
            f"use the cusolvermp backend on GPU meshes.")

    Px, Py = validate_eigh_mesh(mesh)
    nq = int(A.shape[0])
    n = int(A.shape[1])
    gmax = max(Px, Py)
    if n % gmax != 0:
        raise ValueError(f"N={n} must be divisible by max(Px,Py)={gmax}.")

    if Px == Py:
        if block_size is not None:
            side, g = n, int(block_size)
            if g < 1 or g > side or (Px > 1 and (side // Px) % g != 0):
                raise ValueError(
                    f"scalapack eigh: block_size={g} invalid for tile {side // Px} "
                    f"on {Px}x{Py} mesh.")
        else:
            side, g = eigh_layout(n, Px)
    else:
        if block_size is not None:
            raise ValueError(
                f"scalapack eigh: explicit block_size={block_size} requires a square mesh, "
                f"got {Px}x{Py}.")
        side, g = n, n // gmax

    ensure_registered(mesh)
    ctx_key = context_key(mesh)

    key = ("scalapack_eigh", _mesh_key(mesh), A.dtype, nq, n, side, g,
           int(ctx_key))
    jit_eigh = _JIT_CACHE.get(key)
    if jit_eigh is None:
        W_out = jax.ShapeDtypeStruct((nq, side), jnp.float64)
        # Z comes back as ScaLAPACK col-major local blocks = row-major
        # bytes of the per-rank block of Zᵀ; un-permute cyclic eigenvalue
        # columns along 'y' (when relabeled on a square grid) then untranspose.
        Z_local_T = jax.ShapeDtypeStruct((nq, side // Py, side // Px), A.dtype)
        attrs = dict(nq=nq, n=side, g=g, ctx_key=int(ctx_key))
        relabel_cyclic = Px == Py and Py > 1 and g != side // Py

        @partial(shard_map, mesh=mesh,
                 in_specs=P(None, "x", "y"),
                 out_specs=(P(), P(None, "x", "y")),
                 check_vma=False)
        def _call(local_A):
            local_A_T = jnp.transpose(local_A, (0, 2, 1))
            W, Z_T = jax.ffi.ffi_call(
                _EIGH_TARGET, (W_out, Z_local_T))(local_A_T, **attrs)
            if relabel_cyclic:
                Z_T = jax.vmap(
                    lambda z: cyclic_to_block(z, n=side, p=Py, mb=g, axis="y")
                )(Z_T)
            return W, jnp.transpose(Z_T, (0, 2, 1))

        if side == n:
            jit_eigh = jax.jit(_call)
        else:
            face = NamedSharding(mesh, P(None, "x", "y"))

            def _padded(a):
                whole = jax.lax.with_sharding_constraint(
                    jax.vmap(lambda m: pad_with_sentinels(m, side))(a), face)
                W, Z = _call(whole)
                W, Z = W[:, side - n:], Z[:, :n, side - n:]
                return W, jax.lax.with_sharding_constraint(Z, face)

            jit_eigh = jax.jit(_padded)
        _JIT_CACHE[key] = jit_eigh

    return jit_eigh(A)


def distributed_eigh(
    A: jax.Array, *, mesh: Mesh, block_size: int | None = None,
) -> Tuple[jax.Array, jax.Array]:
    """Single-matrix form of :func:`batched_distributed_eigh`.

    ``A`` is ``(N, N)`` at ``P('x','y')``; returns ``(W, Z)`` with ``W``
    ``(N,)`` replicated and ``Z`` ``(N, N)`` at ``P('x','y')``.  This is the
    shape :meth:`distrib_la.plan.Plan.__call__` uses (one tile spread over
    the mesh); the batched entry point is what the ζ-fit uses.
    """
    if A.ndim != 2:
        raise ValueError(
            f"scalapack distributed_eigh: expected a square matrix, "
            f"got {A.shape}")
    W, Z = batched_distributed_eigh(A[None], mesh=mesh, block_size=block_size)
    return W[0], Z[0]


# =========================================================================
#  solve_lu  (merged from scalapack/solve_lu.py; the split getrf/getrs
#  pair — hoisted transverse ζ factor stage — merged from the
#  zeta-transverse-hoist branch, 2026-08)
# =========================================================================
"""``batched_distributed_solve_lu`` — per-q ScaLAPACK ``pXgetrf`` + ``pXgetrs``.

Host-platform (JAX CPU backend) twin of the cuSOLVERMp batched solve — the
portable backend for the ``distributed_lu`` axis.  Identical call contract:

    A : (Nq, N, N)     P(None, 'x', 'y')   (preserved unless donate=True)
    B : (Nq, N, NRHS)  P(None, 'x', 'y')   (preserved unless donate=True)
    X : same shape/sharding as B

The BLACS grid is built on the mesh context's rank-remapped MPI comm ("C"
grid order lands JAX shard (mx, my) at grid (mx, my)); the wrapper reuses
:mod:`._mesh_ctx` for mesh validation, registration, and the per-(p, q) ctx
cache.

Mesh restriction: ``pXgetrf`` requires SQUARE descriptor blocks
(MB_A == NB_A), so with the one-tile-per-rank layout only square and 1-D
meshes are layout-consistent (block g = N / max(Px, Py)); 1×q is fine.  Host-only: on a GPU mesh use ``distributed_lu =
cusolvermp`` instead.
"""

_SOLVE_LU_TARGET = "lorrax_scalapack_batched_solve_lu_factors"


def _validate_lu_geometry(A, mesh: Mesh, *, what: str):
    """Shared guard ladder for the LU family:
    host platform, registered square/1-D mesh, divisibility.  Returns
    ``(Px, Py, nq, n, g)``."""
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError(
            f"scalapack {what}: expected A of shape (Nq, N, N); got {A.shape}")
    plat = mesh.devices.flat[0].platform
    if plat != "cpu":
        raise ValueError(
            f"scalapack {what} is host-only but the mesh devices are "
            f"{plat!r}; on a CUDA mesh linalg = distributed resolves to "
            f"cuSOLVERMp.")
    Px, Py = validate_mesh(mesh)
    if Px > 1 and Py > 1 and Px != Py:
        raise ValueError(
            f"scalapack {what}: mesh {Px}x{Py} unsupported — pXgetrf "
            f"needs square blocks (MB == NB), which the one-tile-per-rank "
            f"layout only gives on square or 1-D meshes.")
    nq = int(A.shape[0])
    n = int(A.shape[1])
    gmax = max(Px, Py)
    if n % gmax != 0:
        raise ValueError(f"N={n} must be divisible by max(Px,Py)={gmax}.")
    return Px, Py, nq, n, n // gmax


def batched_distributed_solve_lu(
    A: jax.Array,
    B: jax.Array,
    *,
    mesh: Mesh,
    donate: bool = False,
) -> jax.Array:
    """Solve ``A[q] X[q] = B[q]`` via per-q ScaLAPACK ``getrf`` + ``getrs``.

    See the module docstring for the sharding contract.  When ``donate=False``
    (default), ``A`` and ``B`` remain live and valid after the call; when
    ``donate=True``, both are donated on eager calls.  Inside an outer trace
    (``jax.jit`` / ``shard_map``), invokes the ``shard_map`` body directly with
    zero nested ``donate_argnums``.
    """
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError(
            f"scalapack solve_lu: expected A of shape (Nq, N, N); got {A.shape}")
    if (B.ndim != 3 or int(B.shape[0]) != int(A.shape[0])
            or int(B.shape[1]) != int(A.shape[1])):
        raise ValueError(
            f"scalapack solve_lu: B must be (Nq, N, NRHS) with Nq, N "
            f"matching A; got A={A.shape}, B={B.shape}")
    if A.dtype != B.dtype:
        raise ValueError(f"A.dtype {A.dtype} != B.dtype {B.dtype}")

    plat = mesh.devices.flat[0].platform
    if plat != "cpu":
        raise ValueError(
            f"scalapack solve_lu is host-only but the mesh devices are "
            f"{plat!r}; on a CUDA mesh linalg = distributed resolves to "
            f"cuSOLVERMp.")

    Px, Py = validate_mesh(mesh)
    if Px > 1 and Py > 1 and Px != Py:
        raise ValueError(
            f"scalapack solve_lu: mesh {Px}x{Py} unsupported — pXgetrf "
            f"needs square blocks (MB == NB), which the one-tile-per-rank "
            f"layout only gives on square or 1-D meshes.")

    nq = int(A.shape[0])
    n = int(A.shape[1])
    nrhs = int(B.shape[2])
    gmax = max(Px, Py)
    if n % gmax != 0:
        raise ValueError(f"N={n} must be divisible by max(Px,Py)={gmax}.")
    if nrhs % Py != 0:
        raise ValueError(f"NRHS={nrhs} must be divisible by Py={Py}.")

    ensure_registered(mesh)
    ctx_key = context_key(mesh)

    if Px == Py:
        local = n // Px
        if Px == 1:
            g = min(local, _BLOCK_MIN)
        elif local > _BLOCK_MAX:
            d = largest_divisor(local, _BLOCK_MAX)
            g = d if d >= _BLOCK_MIN else local
        else:
            g = local
    else:
        g = n // gmax                      # square block (MB_A == NB_A)
    nb_b = nrhs // Py if Py > 1 else nrhs

    is_traced = isinstance(A, jax.core.Tracer) or isinstance(B, jax.core.Tracer)
    do_donate = bool(donate)

    def _build_solve(*, return_dead: bool = False):
        X_local_T = jax.ShapeDtypeStruct((nq, nrhs // Py, n // Px), B.dtype)
        LU_local_T = jax.ShapeDtypeStruct((nq, n // Py, n // Px), A.dtype)
        attrs = dict(nq=nq, n=n, nrhs=nrhs, g=g, nb_b=nb_b,
                     ctx_key=int(ctx_key))

        @partial(shard_map, mesh=mesh,
                 in_specs=(P(None, "x", "y"), P(None, "x", "y")),
                 out_specs=((P(None, "x", "y"), P(None, "x", "y"))
                            if return_dead else P(None, "x", "y")),
                 check_vma=False)
        def _solve(local_A, local_B):
            # Inner transpose: row-major shard → col-major local block
            # (same convention as every FFI wrapper).
            local_A_T = jnp.transpose(local_A, (0, 2, 1))
            local_B_T = jnp.transpose(local_B, (0, 2, 1))
            # The factors overwrite A_T and X overwrites B_T, both declared.
            X_T, LU_T = jax.ffi.ffi_call(
                _SOLVE_LU_TARGET, (X_local_T, LU_local_T),
                input_output_aliases={0: 1, 1: 0},
            )(local_A_T, local_B_T, **attrs)
            X = jnp.transpose(X_T, (0, 2, 1))
            if return_dead:
                # Zero-copy reshape keeps LU_T at A's exact local shape so XLA
                # can alias BOTH donated inputs (B -> X, A -> lu_dead) without
                # an extra transpose; caller deletes lu_dead immediately.
                return X, jax.lax.reshape(LU_T, local_A.shape)
            return X

        return _solve

    if is_traced:
        return _build_solve()(A, B)

    key = ("scalapack_lu", _mesh_key(mesh), A.dtype,
           nq, n, nrhs, g, nb_b, int(ctx_key), do_donate)
    jit_solve = _JIT_CACHE.get(key)
    if jit_solve is None:
        jit_solve = jax.jit(
            _build_solve(return_dead=do_donate),
            donate_argnums=(0, 1) if do_donate else (),
        )
        _JIT_CACHE[key] = jit_solve

    if do_donate:
        from distrib_la._cusolvermp import _shares_buffer
        if _shares_buffer(A, B):
            B = B.copy()
        lu_dead = None
        try:
            X, lu_dead = jit_solve(A, B)
        finally:
            if lu_dead is not None and not lu_dead.is_deleted():
                lu_dead.delete()
        return X
    return jit_solve(A, B)
