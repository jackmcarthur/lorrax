"""The contour accumulator: ``A[o,q,m,n] += p[o] · c[q,m,n]``, in XLA.

The response bank's Laplace/KMS streams (``gw.w_isdf``) accumulate one shared
contour correlation into many outputs on each device's tile, and the streamed
row passes (``gw.subtile_stream``) add a block of it at a row offset.  Both are
elementwise products and sums in XLA; the block form adds one term per loop
step in place, which holds the deleted CUDA kernel's peak at 1.4-1.5x its time
on that stage (``docs/architecture/decisions.md#xla-reference``).
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

__all__ = ["contour_accumulator", "contour_block_accumulate_local"]


def contour_accumulator(mesh):
    """``fn(accumulator, contribution, projection) -> accumulator``.

    ``accumulator`` ``[output, q, m, n]`` at ``P(None, None, 'x', 'y')``,
    ``contribution`` ``[q, m, n]`` at ``P(None, 'x', 'y')`` and the replicated
    weights ``projection`` ``[output]``, complex128.  The weights carry the
    contour owner's units (time quadrature and value or d/d(z_Ry**2)
    projection); the caller forms the Keldysh difference -i(A - conj(A)) once,
    before any output loop.  No collectives.
    """
    @partial(jax.shard_map, mesh=mesh,
             in_specs=(P(None, None, 'x', 'y'), P(None, 'x', 'y'), P()),
             out_specs=P(None, None, 'x', 'y'), check_vma=False)
    def accumulate(accumulator, contribution, projection):
        if any(a.dtype != jnp.complex128 for a in (accumulator, contribution, projection)):
            raise TypeError("contour accumulator requires complex128 operands")
        if (accumulator.ndim != 4 or contribution.ndim != 3 or projection.ndim != 1
                or accumulator.shape != (projection.shape[0], *contribution.shape)
                or any(n < 1 for n in accumulator.shape)):
            raise ValueError("contour accumulator shape mismatch")
        return accumulator + projection[:, None, None, None] * contribution[None]

    return accumulate


# Default output rows per accumulator pass: each block runs a single cuBLAS
# ZGEMM ``projection[live, o0:o0+B].T @ contribution[live, :]`` over the live
# output prefix, bounded by ``_TILE_TARGET_BYTES`` so transient HBM stays small
# even on large tiles (dropping cleanly down to 2 rows when a single tile slice
# exceeds half the target).
OUT_BLOCK = 8
_TILE_TARGET_BYTES = 320 << 20


def contour_block_accumulate_local(accumulator, contribution, projection, valid, *, m0, n0,
                                   sets=1, terms=None, outputs=None, out_block=None):
    """One device tile: ``A[o, q, m0+m, n0+n] += sum_s projection[s,o] contribution[s,q,m,n]``.

    For code already inside ``shard_map``.  ``accumulator`` ``[output,q,M,N]``,
    ``contribution`` ``[terms,q,bm,bn]``, ``projection`` ``[terms,output]``
    complex128, ``valid`` ``[2]`` int32: the block's rows and columns that are
    not padding (the rest are not touched).  ``m0``/``n0`` are Python ints or
    traced ints (a scanned pass's row offset).

    Each pass updates ``B`` output rows at a time via a single matrix product
    ``projection_live[:, o0:o0+B].T @ contribution.reshape(n_terms, -1)``,
    avoiding repeated HBM read-modify-writes of ``accumulator`` across terms
    while keeping transient storage bounded to ``[B, q, bm, bn]``.

    ``terms`` (traced int, default all): only the first ``terms`` terms are
    added; ``outputs`` (traced int, default all): only outputs ``[0, outputs)``
    are read or written.  The caller guarantees the skipped terms and outputs
    carry zero weights, so skipping them is the exact zeros they would add
    (the bank's padded member slots and a chunk's nodes past the live count).
    """
    if any(a.dtype != jnp.complex128 for a in (accumulator, contribution, projection)):
        raise TypeError("contour block accumulator requires complex128 operands")
    n_terms, q, bm, bn = (int(v) for v in contribution.shape)
    n_out = int(accumulator.shape[0])
    sets = int(sets)
    if sets < 1 or n_terms % sets or projection.shape != (n_terms, n_out):
        raise ValueError("contour block accumulator: terms must be whole groups of sets "
                         "and projection [terms, output]")
    if out_block is None:
        slice_bytes = max(1, q * bm * bn * 16)
        B = min(OUT_BLOCK, max(2, _TILE_TARGET_BYTES // slice_bytes), n_out)
    else:
        B = min(int(out_block), n_out)
    i32 = lambda v: jnp.asarray(v, jnp.int32)
    groups = i32(n_terms // sets if terms is None else (i32(terms) + sets - 1) // sets)
    live_terms = groups * i32(sets)
    live_out = i32(n_out if outputs is None else jnp.clip(i32(outputs), 0, n_out))
    n_blocks = (live_out + B - 1) // B
    # One index dtype: a traced int32 offset beside x64 Python ints is a TypeError.
    m0, n0 = i32(m0), i32(n0)
    live = (jnp.arange(bm)[:, None] < valid[0]) & (jnp.arange(bn)[None, :] < valid[1])
    # Mask weights of inactive terms (past ``live_terms``) once before the output-block loop.
    proj_live = jnp.where(jnp.arange(n_terms, dtype=jnp.int32)[:, None] < live_terms,
                          projection, jnp.zeros((), dtype=jnp.complex128))
    c_flat = contribution.reshape(n_terms, q * bm * bn)

    def block_step(b, acc):
        first = b * B
        o0 = jnp.minimum(first, n_out - B)
        start = (o0, i32(0), m0, n0)
        rows = o0 + jnp.arange(B, dtype=jnp.int32)
        keep = ((rows >= first) & (rows < live_out))[:, None, None, None] & live[None, None]
        p = jax.lax.dynamic_slice(proj_live, (i32(0), o0), (n_terms, B))
        delta = jnp.matmul(p.T, c_flat, precision=jax.lax.Precision.HIGHEST).reshape(B, q, bm, bn)
        block = jax.lax.dynamic_slice(acc, start, (B, q, bm, bn))
        return jax.lax.dynamic_update_slice(acc, jnp.where(keep, block + delta, block), start)
    return jax.lax.fori_loop(i32(0), n_blocks, block_step, accumulator)
