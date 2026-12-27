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
* :func:`stationary_moments`, which reuses the Ritz vectors as trial functions for
  other measures (one external state each) of which only traces are known;
* :func:`common_pole_residues`, which writes a function that decays like the tail
  as a few poles at COMMON energies with matrix residues.  The energies and the
  sample points are universal in units of the edge.

Everything acts on stacks ``(b, n, n)``.  The dense operations come from the
caller (:class:`DenseOps`), so the same formulas run on one device and on
``P(None, 'x', 'y')`` faces without ever replicating a matrix, and none of them is an
eigenproblem.  Energies are in units of the edge: the caller passes ``M_k / edge**k``,
for which the edge is 1.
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
    valid); ``dagger(a)``; ``shift(a, c)`` = ``a + c * 1``.
    """

    mm: Callable
    solve: Callable
    dagger: Callable
    shift: Callable


def local_ops() -> DenseOps:
    """Single-device operations (tests, and stacks that fit on one device)."""
    from distrib_la import solve_local
    return DenseOps(
        mm=jnp.matmul, solve=solve_local,
        dagger=lambda a: jnp.conj(jnp.swapaxes(a, -1, -2)),
        shift=lambda a, c: a + c * jnp.eye(a.shape[-1], dtype=a.dtype)[None])


def hermitian(ops: DenseOps, a):
    """``(a + a^dagger) / 2``."""
    return 0.5 * (a + ops.dagger(a))


def ritz_vectors(ops: DenseOps, moments, shift, *, floor: float = 1.0e-11):
    """``(T_0, T_1)``: the Rayleigh-Ritz solution ``u = v T_0 + x v T_1`` of ``(x + shift) u = v``.

    With ``K_pq = M_{p+q+1} + shift * M_{p+q}`` it solves ``K (T_0; T_1) = (M_0; M_1)``
    (block notation; all blocks are Hermitian).  ``shift`` may be complex.  ``floor``
    is a relative ridge: it keeps empty directions (padding, truncated Coulomb roots)
    solvable.
    """
    m0, m1, m2, m3 = moments
    x = jnp.asarray(shift, dtype=m0.dtype)
    k11 = ops.shift(m1 + x * m0, floor)
    k12 = m2 + x * m1
    # Eliminate the first block, then the Schur complement of the second.
    y0 = ops.solve(k11, m0)
    y1 = ops.solve(k11, k12)
    schur = ops.shift(m3 + x * m2 - ops.mm(k12, y1), floor)
    t1 = ops.solve(schur, m1 - ops.mm(k12, y0))
    return y0 - ops.mm(y1, t1), t1


def shifted_sum(ops: DenseOps, moments, shift, *, floor: float = 1.0e-11):
    """Rayleigh-Ritz value of ``int dmu(x) / (x + shift)`` from ``M_0..M_3``.

    The trial space is ``{1, x}`` for every direction (:func:`ritz_vectors`).
    """
    t0, t1 = ritz_vectors(ops, moments, shift, floor=floor)
    out = ops.mm(moments[0], t0) + ops.mm(moments[1], t1)
    return out if jnp.iscomplexobj(shift) else hermitian(ops, out)


def _norm(a):
    return jnp.sqrt(jnp.sum(jnp.abs(a) ** 2, axis=(-2, -1)))


def _absolute(ops: DenseOps, a, one, steps: int):
    """``|a| = a sign(a)`` of a matrix with real spectrum, by scaled Newton steps.

    Eigenvalues too close to zero to converge contribute an error below their own size.
    """
    s = ops.shift(a, 1.0e-9)
    for _ in range(steps):
        inverse = ops.solve(s, one)
        scale = jnp.sqrt(_norm(inverse) / _norm(s))[:, None, None]
        s = 0.5 * (scale * s + inverse / scale)
    return ops.mm(a, s)


def confine_zeroth(ops: DenseOps, moments, *, floor: float = 1.0e-11, steps: int = 5):
    """Move ``M_0`` into the interval ``L <= M_0 <= U`` set by ``M_1..M_3`` and the edge 1.

    Truncated Stieltjes problem in matrix form::

        L = M_1 M_2^-1 M_1
        U = M_1 - (M_2 - M_1) (M_3 - M_2)^-1 (M_2 - M_1)

    ``M_0 = L + t (U - L)`` defines ``t``; its eigenvalues are clipped to [0, 1] with
    ``(1 + |t| - |t - 1|) / 2``.  Linear solves only, no eigenproblem.  Exact data lie
    inside and are returned unchanged up to round-off.  Returns the new ``M_0`` and the
    relative size of the change.
    """
    m0, m1, m2, m3 = moments
    one = ops.shift(0.0 * m0, 1.0)
    lo = hermitian(ops, ops.mm(m1, ops.solve(ops.shift(m2, floor), m1)))
    d = m2 - m1
    up = hermitian(ops, m1 - ops.mm(d, ops.solve(ops.shift(m3 - m2, floor), d)))
    width = ops.shift(up - lo, floor)
    t = ops.dagger(ops.solve(width, m0 - lo))
    clipped = 0.5 * (one + _absolute(ops, t, one, steps)
                     - _absolute(ops, ops.shift(t, -1.0), one, steps))
    new = hermitian(ops, lo + ops.mm(clipped, width))
    return new, _norm(new - m0) / _norm(m0)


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


# ---------------------------------------------------------------------------
# One pole interaction acting on many measures
# ---------------------------------------------------------------------------

def _interpolation(nodes, energies):
    """Lagrange weights in ``w / (1 + w)``: ``(n_nodes, *energies.shape)``."""
    u, un = energies / (1.0 + energies), [g / (1.0 + g) for g in nodes]
    return jnp.stack([
        jnp.prod(jnp.stack([(u - b) / (a - b) for j, b in enumerate(un) if j != i]), axis=0)
        for i, a in enumerate(un)])


def stationary_moments(ops: DenseOps, trials, nodes, *, vectors, energies, residues):
    """Four matrices ``S_l`` that evaluate a pole interaction on ANY measure from its moments.

    For a positive measure ``dnu(x)`` with moments ``N_0..N_3`` (energies over the edge)

        sum_l Tr[S_l N_l]  ~  int Tr[dnu(x) B(x)],
        B(x) = sum_p v_p v_p^+ / (2 w_p (x + w_p)) + sum_k D_k g_k / (2 (x + g_k)),

    ``B`` being the frequency integral of a line of energy ``x`` with the interaction
    ``sum_p v_p v_p^+ / (w_p^2 + nu^2) + sum_k D_k g_k^2 / (g_k^2 + nu^2)``.  Each
    resolvent is replaced by its stationary functional

        v (x + w)^-1 v  >=  2 u v - u (x + w) u,      u = (T_0 + x T_1) v,

    whose error is second order in that of ``u``.  ``trials[k] = (T_0, T_1)`` are the
    :func:`ritz_vectors` of a representative measure at ``nodes[k]``, which are also the
    energies ``g_k`` of the ``residues`` ``D_k``; between the nodes the trial is
    interpolated.  ``vectors`` ``(b, n, m)``, ``energies`` ``(b, m)`` (0: empty column).
    """
    live = energies > 0.0
    w = jnp.where(live, energies, 1.0)
    weight = jnp.where(live, 0.5 / w, 0.0)[:, None, :]
    lag = _interpolation(nodes, w)[:, :, None, :]
    w = w[:, None, :]
    u0 = sum(ops.mm(t0, vectors) * lag[k] for k, (t0, _) in enumerate(trials))
    u1 = sum(ops.mm(t1, vectors) * lag[k] for k, (_, t1) in enumerate(trials))

    def plus(a):
        return a + ops.dagger(a)
    s0 = plus(ops.mm(u0 * weight, ops.dagger(vectors - 0.5 * w * u0)))
    s1 = (plus(ops.mm(u1 * weight, ops.dagger(vectors - w * u0)))
          - ops.mm(u0 * weight, ops.dagger(u0)))
    s2 = -plus(ops.mm(u1 * weight, ops.dagger(u0 + 0.5 * w * u1)))
    s3 = -ops.mm(u1 * weight, ops.dagger(u1))
    for (t0, t1), g, d in zip(trials, nodes, residues):
        a0, a1 = ops.mm(t0, d), ops.mm(t1, d)
        b00 = ops.mm(a0, ops.dagger(t0))
        b10 = plus(ops.mm(a1, ops.dagger(t0)))
        b11 = ops.mm(a1, ops.dagger(t1))
        s0 = s0 + 0.5 * g * (plus(a0) - g * b00)
        s1 = s1 + 0.5 * g * (plus(a1) - b00 - g * b10)
        s2 = s2 - 0.5 * g * (b10 + g * b11)
        s3 = s3 - 0.5 * g * b11
    return [hermitian(ops, s) for s in (s0, s1, s2, s3)]
