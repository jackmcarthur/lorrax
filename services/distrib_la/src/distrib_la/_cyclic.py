"""Block-cyclic relabeling of a ``P('x','y')`` face operand.

Shared by the distributed-eigh FFI wrappers (cuSOLVERMp and ELPA); the
block POLICY (which block edge, when to pad) stays with each wrapper, since it
was measured per library.  Moved here unchanged from ``_cusolvermp`` (the
helpers had one caller there); the only generalisation is the mesh axis of
:func:`cyclic_to_block` (cuSOLVERMp un-permutes rows over ``'x'``, ELPA the
columns of its true-column Q, which run over ``'y'``).

The relabeling: a ``P('x','y')`` operand is one ``(n/p, n/p)`` tile per rank.
Handing a block-cyclic library the SAME local buffers with a smaller square
block ``mb`` (``mb | n/p``) makes it read them as ``Pi A Pi^T``, ``Pi``
sending rank ``r``'s local block ``c`` to global block ``c*p + r``.  Rows and
columns get the same ``Pi`` (square grid), so the eigenvalues are ``A``'s and
the eigenvector components read back in ``A``'s order with no data movement.
Only the eigenvalue index comes back block-cyclic; one ``all_to_all``
(:func:`cyclic_to_block`, ``n^2/P`` per rank) puts it in ascending order.
"""
from __future__ import annotations
import lxkit

import math

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["largest_divisor", "pad_with_sentinels", "cyclic_to_block"]


def largest_divisor(local: int, cap: int) -> int:
    """The largest divisor of a tile edge ``local`` that is at most ``cap``."""
    return max(d for d in range(1, min(local, cap) + 1) if local % d == 0)


def pad_with_sentinels(a, side: int):
    """``a`` (n x n) padded to ``side``, the padded diagonal below its spectrum.

    The padded rows and columns are zero except their diagonal, which holds
    distinct sentinels ``-2 b (1 + j/side)``, ``b`` the Gershgorin bound of
    ``a``: decoupled eigenpairs below every eigenvalue of ``a``.
    """
    n = int(a.shape[-1])
    bound = jnp.max(jnp.sum(jnp.abs(a), axis=-1))
    bound = jnp.where(bound > 0, bound, 1).astype(jnp.float64)
    idx = jnp.arange(n, side, dtype=jnp.int32)
    sentinel = (-2 * bound * (1 + (idx - n).astype(jnp.float64) / side)).astype(a.dtype)
    return jnp.pad(a, ((0, side - n), (0, side - n))).at[idx, idx].set(sentinel)


def cyclic_to_block(Q, *, n: int, p: int, mb: int, axis: str = "x"):
    """Inside a shard_map: put rows held block-cyclically over ``axis`` in order.

    Local row ``c*mb + t`` of ``axis`` rank ``a`` is global row
    ``(c*p + a)*mb + t``; it moves to rank ``g // C``, slot ``g % C`` of
    the contiguous layout (``g = c*p + a``, ``C = n/(p*mb)``).

    Zero-padding hybrid exchange: splits ``C = q_full * p + rem``:
    - the first ``q_full * p`` destination slots of every rank receive exactly
      ``q_full`` blocks from every source rank, moved in one unpadded ``all_to_all``;
    - the remaining ``rem < p`` slots form a ``rem``-regular bipartite multigraph
      decomposed in closed form via ``d = gcd(rem, p)`` into ``rem`` disjoint
      ``ppermute`` rounds (eliminating the ``O(p/C)`` padding blowup when ``C < p``).
    """
    C = n // (p * mb)
    if p <= 1 or C <= 1:
        return Q
    a = jax.lax.axis_index(axis)
    blocks = Q.reshape(C, mb, Q.shape[-1])
    q_full, rem = divmod(C, p)
    parts = []
    if q_full > 0:
        bulk_n = q_full * p
        send = np.empty((p, bulk_n), np.int32)
        recv = np.empty((p, bulk_n), np.int32)
        counts = np.zeros((p, p), np.int32)
        for t in range(p):
            for s in range(bulk_n):
                c, src = divmod(t * C + s, p)
                j = counts[src, t]
                counts[src, t] = j + 1
                send[src, t * q_full + j] = c
                recv[t, s] = src * q_full + j
        bulk = jnp.take(blocks, jnp.asarray(send)[a], axis=0)
        bulk = lxkit.all_to_all(bulk, axis, 0, 0, tiled=True)
        parts.append(jnp.take(bulk, jnp.asarray(recv)[a], axis=0))
    if rem > 0:
        d = math.gcd(rem, p)
        p_prime = p // d
        inv_recv = np.empty((p, rem), np.int32)
        moved = []
        for k in range(rem):
            u, v = divmod(k, d)
            send_c = np.empty(p, np.int32)
            perm = []
            for t in range(p):
                sr = u * d + (v + t // p_prime) % d
                c, src = divmod(t * C + q_full * p + sr, p)
                send_c[src] = c
                inv_recv[t, sr] = k
                perm.append((src, t))
            moved.append(jax.lax.ppermute(blocks[jnp.asarray(send_c)[a]], axis, perm=perm))
        tail = jnp.stack(moved, axis=0)
        if d > 1:
            tail = jnp.take(tail, jnp.asarray(inv_recv)[a], axis=0)
        parts.append(tail)
    out = jnp.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    return out.reshape(Q.shape)
