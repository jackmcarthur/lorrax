"""``one_device`` — thin size-route facade over :mod:`distrib_la._batch_reshard`.

Serves matrices within ``ONE_DEVICE_MAX_N`` / room bounds via route (c)'s
``reshard_rounds_call`` while preserving the distributed face layout contract.
"""
from __future__ import annotations

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from distrib_la._batch_reshard import (reshard_program, reshard_rounds_call,
                                       validate_batch_reshard_operands)
from distrib_la.resolve import (ONE_DEVICE, mesh_key, mesh_platform, one_device_max_n,
                                one_device_round_n)

__all__ = ["distributed_eigh", "batched_distributed_eigh",
           "batched_distributed_solve_lu", "rounds_for", "held_per_rank",
           "one_device_bytes", "ONE_DEVICE_LU_TILES"]

ONE_DEVICE_LU_TILES = 5
_JIT_CACHE: dict = {}


def one_device_bytes(op: str, n: int, itemsize: int = 16) -> int:
    """Per-rank device bytes of one whole matrix (delegates to ``plan.analytic_op_bytes``)."""
    if op not in ("eigh", "solve_lu"):
        raise ValueError(f"one_device_bytes: no one_device route for {op!r}")
    from distrib_la.plan import analytic_op_bytes
    return analytic_op_bytes(op, int(n), itemsize=int(itemsize))


def _bound(op: str, mesh: Mesh, n: int, max_n: int | None) -> int:
    """The leg's bound (or caller's override for gates on a CPU mesh)."""
    bound = one_device_max_n(op, mesh_platform(mesh)) if max_n is None else int(max_n)
    if bound is None:
        raise ValueError(
            f"GATE one_device: {op} '{ONE_DEVICE}' has no size row on platform "
            f"{mesh_platform(mesh)!r} (distrib_la.resolve.ONE_DEVICE_MAX_N).")
    if n > bound:
        raise ValueError(
            f"GATE one_device: {op} '{ONE_DEVICE}' at n={n} exceeds the bound {bound} "
            f"(distrib_la.resolve.ONE_DEVICE_MAX_N); 'distributed' resolves the "
            f"library there.")
    return bound


def held_per_rank(nb: int, n: int, ranks: int, bound: int, width: int | None = None) -> int:
    """Whole matrices a rank holds per round within ``bound^2`` elements (at least one)."""
    width = n if width is None else max(n, int(width))
    return max(1, min(-(-nb // ranks), (bound * bound) // (n * width)))


def rounds_for(nb: int, n: int, ranks: int, bound: int, width: int | None = None) -> int:
    """Rounds of a ``(B, n, n)`` stack: ``ceil(ceil(B/P) / held_per_rank)``."""
    return -(-(-(-nb // ranks)) // held_per_rank(nb, n, ranks, bound, width))


def _ranks(mesh: Mesh) -> int:
    return int(mesh.shape["x"]) * int(mesh.shape["y"])


def _resolve_rounds(op: str, mesh: Mesh, nb: int, n: int, max_n: int | None,
                    rounds: int | None, width: int | None = None) -> int:
    bound = _bound(op, mesh, n, max_n)
    if rounds is not None:
        return int(rounds)
    return rounds_for(nb, n, _ranks(mesh),
                      one_device_round_n(op, mesh_platform(mesh), bound), width=width)


def batched_distributed_eigh(A, *, mesh: Mesh, compute_evecs: bool = True,
                             block_size=None, side=None, max_n: int | None = None,
                             rounds: int | None = None):
    """Eigh of a face stack ``(B, n, n)`` at ``P(None,'x','y')``, each matrix on one device."""
    del compute_evecs, block_size, side
    r = _resolve_rounds("eigh", mesh, int(A.shape[0]), int(A.shape[-1]), max_n, rounds)
    return reshard_rounds_call("eigh", mesh, A, rounds=r)


def distributed_eigh(A, *, mesh: Mesh, compute_evecs: bool = True,
                     block_size=None, side=None, max_n: int | None = None):
    """Eigh of ONE matrix ``(n, n)`` at ``P('x','y')``: a stack of one (rank 0 solves)."""
    del compute_evecs, block_size, side
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"one_device eigh: expected a square matrix, got {A.shape}")
    n = int(A.shape[-1])
    _bound("eigh", mesh, n, max_n)
    key = ("eigh1", mesh_key(mesh), n, str(A.dtype))
    fn = _JIT_CACHE.get(key)
    if fn is None:
        validate_batch_reshard_operands("eigh", mesh, (jax.ShapeDtypeStruct((1, n, n), A.dtype),))
        program = reshard_program("eigh", mesh, (((1, n, n), str(A.dtype)),))
        face = NamedSharding(mesh, P("x", "y"))

        def one(a):
            w, z = program(a[None])
            return w[0], jax.lax.with_sharding_constraint(z[0], face)
        fn = _JIT_CACHE[key] = jax.jit(one)
    return fn(A)


def batched_distributed_solve_lu(A, B, *, mesh: Mesh, max_n: int | None = None,
                                 rounds: int | None = None):
    """Solve ``A[q] X[q] = B[q]`` with each matrix on one device (``reshard_rounds_call``)."""
    validate_batch_reshard_operands("solve_lu", mesh, (A, B))
    r = _resolve_rounds("solve_lu", mesh, int(A.shape[0]), int(A.shape[-1]),
                        max_n, rounds, width=int(B.shape[-1]))
    return reshard_rounds_call("solve_lu", mesh, A, B, rounds=r)
