"""Matrix algebra for a positive spectral tail known only through four moments.

Let ``dmu(x)`` be a positive Hermitian matrix measure on ``x >= edge`` and

    M_k = int x**k dmu(x),    k = 0, 1, 2, 3.

Nothing else about the measure is known.  This module turns the moments into

* :func:`shifted_sum`, the Rayleigh-Ritz value of ``A(X) = int dmu(x) / (x + X)``.
  It keeps the four moments exactly and never exceeds the true ``A(X)`` for
  ``X >= 0``;
* :func:`confine_zeroth`, which moves ``M_0`` into the interval that ``M_1..M_3``
  and the edge allow.  ``M_0`` is the moment that carries the error of whatever
  was subtracted from it (small-``x`` weight counts most there);
* :func:`common_pole_residues`, which writes a function that decays like the tail
  as a few poles at COMMON energies with matrix residues.  The energies and the
  sample points are universal in units of the edge.

Everything acts on stacks ``(b, n, n)``.  The dense operations come from the
caller (:class:`DenseOps`), so the same formulas run on one device and on
``P(None, 'x', 'y')`` faces without ever replicating a matrix.  Energies are in units of the edge: the caller passes
``M_k / edge**k``, for which the edge is 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp
import numpy as np

#: Pole energies and imaginary-axis sample points in units of the edge.  They
#: minimize the error of ``sum_k D_k g_k / (2 (X + g_k))`` for one tail transition at
#: any ``x`` in [1, 9] next to a low pole, for ``-0.25 <= X <= 1.3``: worst 0.6 %, rms
#: 0.16 % of the tail's own contribution (docs/theory/band-tail.md).
COMMON_POLES = (1.09, 2.465, 6.939)
COMMON_NODES = (0.0, 0.62, 2.675)


@dataclass(frozen=True)
class DenseOps:
    """The dense operations on ``(b, n, n)`` stacks.

    ``mm(a, b)``; ``solve(a, b)`` with ``a x = b`` for general ``a`` (operands stay
    valid); ``eigh(a) -> (w, v)``, ascending, vectors as columns; ``dagger(a)``;
    ``shift(a, c)`` = ``a + c * 1``.
    """

    mm: Callable
    solve: Callable
    eigh: Callable
    dagger: Callable
    shift: Callable


def local_ops() -> DenseOps:
    """Single-device operations (tests, and stacks that fit on one device)."""
    from distrib_la import eigh_local, solve_local
    return DenseOps(
        mm=jnp.matmul, solve=solve_local, eigh=eigh_local,
        dagger=lambda a: jnp.conj(jnp.swapaxes(a, -1, -2)),
        shift=lambda a, c: a + c * jnp.eye(a.shape[-1], dtype=a.dtype)[None])


def hermitian(ops: DenseOps, a):
    """``(a + a^dagger) / 2``."""
    return 0.5 * (a + ops.dagger(a))


def shifted_sum(ops: DenseOps, moments, shift, *, floor: float = 1.0e-11):
    """Rayleigh-Ritz value of ``int dmu(x) / (x + shift)`` from ``M_0..M_3``.

    The trial space is ``{1, x}`` for every direction.  With ``K_pq = M_{p+q+1} +
    shift * M_{p+q}`` and ``B = (M_0, M_1)`` the value is ``B K^-1 B^T`` (block
    notation; all blocks are Hermitian).  ``shift`` may be complex.  ``floor`` is a
    relative ridge: it keeps empty directions (padding, truncated Coulomb roots)
    solvable and can only lower the value.
    """
    m0, m1, m2, m3 = moments
    x = jnp.asarray(shift, dtype=m0.dtype)
    k11 = ops.shift(m1 + x * m0, floor)
    k12 = m2 + x * m1
    # Eliminate the first block, then the Schur complement of the second.
    y0 = ops.solve(k11, m0)
    y1 = ops.solve(k11, k12)
    schur = ops.shift(m3 + x * m2 - ops.mm(k12, y1), floor)
    z = ops.solve(schur, m1 - ops.mm(k12, y0))
    out = ops.mm(m0, y0) + ops.mm(m1 - ops.mm(m0, y1), z)
    return out if jnp.iscomplexobj(shift) else hermitian(ops, out)


def _psd_inverse_sqrt(ops: DenseOps, a, floor: float):
    """``v w^-1/2`` of a Hermitian matrix; eigenvalues below ``floor * max`` give 0."""
    w, v = ops.eigh(a)
    top = jnp.max(w, axis=-1, keepdims=True)
    keep = w > floor * jnp.maximum(top, jnp.finfo(w.dtype).tiny)
    return v * jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, w, 1.0)), 0.0)[:, None, :]


def confine_zeroth(ops: DenseOps, moments, *, floor: float = 1.0e-10):
    """Move ``M_0`` into the interval ``L <= M_0 <= U`` set by ``M_1..M_3`` and the edge 1.

    Truncated Stieltjes problem in matrix form::

        L = M_1 M_2^-1 M_1
        U = M_1 - (M_2 - M_1) (M_3 - M_2)^-1 (M_2 - M_1)

    Exact data lie inside and are returned unchanged up to round-off.  Returns the
    new ``M_0`` and the number of directions that moved from below and from above.
    """
    m0, m1, m2, m3 = moments
    r = _psd_inverse_sqrt(ops, m2, floor)
    lo = ops.mm(m1, r)
    lo = ops.mm(lo, ops.dagger(lo))
    r = _psd_inverse_sqrt(ops, m3 - m2, floor)
    up = ops.mm(m2 - m1, r)
    up = m1 - ops.mm(up, ops.dagger(up))
    # Clip in the frame where U - L is the unit matrix.
    w, v = ops.eigh(hermitian(ops, up - lo))
    w = jnp.maximum(w, floor * jnp.maximum(jnp.max(w, axis=-1, keepdims=True),
                                           jnp.finfo(w.dtype).tiny))
    to_unit = v / jnp.sqrt(w)[:, None, :]
    from_unit = v * jnp.sqrt(w)[:, None, :]
    inner = ops.mm(ops.mm(ops.dagger(to_unit), m0 - lo), to_unit)
    t, u = ops.eigh(hermitian(ops, inner))
    g = ops.mm(from_unit, u)
    new = lo + ops.mm(g * jnp.clip(t, 0.0, 1.0)[:, None, :], ops.dagger(g))
    moved = (jnp.sum(t < -1.0e-6, axis=-1), jnp.sum(t > 1.0 + 1.0e-6, axis=-1))
    return hermitian(ops, new), moved


def common_pole_weights(poles=COMMON_POLES, nodes=COMMON_NODES) -> np.ndarray:
    """``R^-1`` with ``R[s, k] = g_k^2 / (g_k^2 + nu_s^2)``: residues from samples."""
    g, nu = np.asarray(poles, float), np.asarray(nodes, float)
    if g.shape != nu.shape:
        raise ValueError("common_pole_weights: as many sample points as poles")
    return np.linalg.inv(g[None, :] ** 2 / (g[None, :] ** 2 + nu[:, None] ** 2))


def common_pole_residues(samples, *, poles=COMMON_POLES, nodes=COMMON_NODES):
    """Residues ``D_k`` of ``T(i nu) = sum_k D_k g_k^2 / (g_k^2 + nu^2)``.

    ``samples[s]`` is ``T`` at ``nodes[s]``.  The residues are Hermitian but not
    positive (they interpolate), so they must not be stored as ``b b^dagger``.
    """
    c = common_pole_weights(poles, nodes)
    return [sum(float(c[k, s]) * samples[s] for s in range(len(samples)))
            for k in range(len(samples))]
