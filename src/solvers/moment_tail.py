"""Matrix algebra for a positive spectral tail known only through four moments.

Let ``dmu(x)`` be a positive Hermitian matrix measure on ``x >= edge`` and

    M_k = int x**k dmu(x),    k = 0, 1, 2, 3.

Nothing else about the measure is known.  This module turns the moments into

* :func:`shifted_sum`, the Rayleigh-Ritz value of ``A(X) = int dmu(x) / (x + X)``.
  It keeps the four moments exactly and never exceeds the true ``A(X)`` for
  ``X >= 0``; :func:`dynamic_sum`, the same at an imaginary frequency;
* :func:`consistent_third` and :func:`confine_zeroth`, which move ``M_3`` and ``M_0`` to
  where a positive measure with that edge can have them.  ``M_0`` is the moment that
  carries the error of whatever was subtracted from it (small-``x`` weight counts most
  there);
* :func:`stationary_moments`, which reuses the Ritz vectors as trial functions for
  other measures (one external state each) of which only traces are known;
* :func:`common_pole_residues`, which writes a function that decays like the tail
  as a few poles at COMMON energies with matrix residues.  The energies and the
  sample points are universal in units of the edge.

Everything acts on stacks ``(b, n, n)``.  The dense operations come from the
caller (:class:`DenseOps`), so the same formulas run on whole matrices and on
``P(None, 'x', 'y')`` faces.  They are matrix products and inverses of positive definite
matrices; there is no eigenproblem and no pivoted factorization.  Real moments (a q
point equal to its opposite) stay real.  Energies are in units of the edge: the caller
passes ``M_k / edge**k``, for which the edge is 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

#: Pole energies and imaginary-axis sample points in units of the edge, chosen for a small
#: error of ``sum_k D_k g_k / (2 (X + g_k))`` for one tail transition at ``x`` next to a low
#: pole, ``-0.25 <= X <= 1.3``: at most 0.7 % of the tail's own contribution for ``x <= 3``
#: and 1.2 % up to 9, rms 0.2 and 0.3 % (docs/theory/band-tail.md).
COMMON_POLES = (1.09, 2.465, 6.939)
COMMON_NODES = (0.0, 0.62, 2.675)


@dataclass(frozen=True)
class DenseOps:
    """The dense operations on ``(b, n, n)`` stacks, real or complex.

    ``mm(a, b, ta=, tb=, c=, alpha=)`` = ``alpha op(a) op(b) + c`` with ``op`` 'N' or 'C'
    (``c`` is consumed); ``inv(a, hermitian=True)``, positive definite or ``|1 - a| < 1``;
    ``cholesky(a)`` = ``(l, l^-1)`` with ``l l^dagger = a``;
    ``lin((x, a), (y, b), ..., one=z)`` = ``x a + y b + ... + z 1``; ``mix(w, arrays)`` =
    ``[sum_p w[c, p] a_p for every c]``, None for a row of zeros, in one product: it keeps a compiled
    stage small.  It is None where operations run one by one.  ``lift(a, x)`` =
    ``a + x (largest diagonal element of a) 1``; ``herm(a)`` = ``(a + a^dagger) / 2``;
    ``first_sound(f, values, like=None, x=)``, matrix by matrix, is ``f(value)`` for the first
    value that gives finite results and, with ``like``, a first result whose largest diagonal
    element is at most ``x`` times that of ``like``; else for the last value.
    """

    mm: Callable
    inv: Callable
    cholesky: Callable
    lin: Callable
    mix: Callable | None
    lift: Callable
    herm: Callable
    first_sound: Callable


def _dagger(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _local_mm(a, b, *, ta="N", tb="N", c=None, alpha=1.0):
    out = jnp.matmul(_dagger(a) if ta == "C" else a, _dagger(b) if tb == "C" else b)
    out = out if isinstance(alpha, float) and alpha == 1.0 else alpha * out
    return out if c is None else c + out


def _local_lin(*terms, one=0.0):
    out = sum(x * a for x, a in terms)
    n = out.shape[-1]
    return out if isinstance(one, float) and one == 0.0 else out + one * jnp.eye(n, dtype=out.dtype)


def _local_mix(weights, arrays):
    weights = np.asarray(weights, np.float64)
    rows, used = (np.flatnonzero(weights.any(axis=i)) for i in (1, 0))
    out = [None] * len(weights)
    if len(rows):
        mixed = jnp.tensordot(weights[np.ix_(rows, used)],
                              jnp.stack([arrays[p] for p in used]), axes=1)
        for k, c in enumerate(rows):
            out[c] = mixed[k]
    return out


def _local_top(a):
    return jnp.max(jnp.real(jnp.diagonal(a, axis1=-2, axis2=-1)), axis=-1)


def _local_lift(a, x):
    return a + x * _local_top(a)[:, None, None] * jnp.eye(a.shape[-1], dtype=a.dtype)


def _local_cholesky(a):
    from distrib_la import tri_solve_local
    low = jnp.linalg.cholesky(0.5 * (a + _dagger(a)))
    return low, tri_solve_local(low, jnp.broadcast_to(jnp.eye(a.shape[-1], dtype=a.dtype), a.shape))


def _local_first_sound(f, values, like=None, x=1.0):
    table, most = jnp.asarray(values), jnp.inf if like is None else x * _local_top(like)

    def step(state):
        i, done, kept = state
        out = f(table[i])
        leaves = jax.tree.leaves(out)
        sound = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a), axis=(1, 2)) for a in leaves]), axis=0)
        kept = jax.tree.map(lambda new, old: jnp.where(done[:, None, None], old, new), out, kept)
        return i + 1, done | (sound & (_local_top(leaves[0]) <= most)), kept
    empty = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(f, table[0]))
    done = jnp.zeros(jax.tree.leaves(empty)[0].shape[0], bool)
    return lax.while_loop(lambda s: ~jnp.all(s[1]) & (s[0] < len(values)), step,
                          (jnp.zeros((), jnp.int32), done, empty))[2]


def local_ops() -> DenseOps:
    """Whole matrices on one device: tests, and the kernels of ``distrib_la.local_batch``."""
    from distrib_la import block_inverse_local
    return DenseOps(mm=_local_mm, inv=block_inverse_local, cholesky=_local_cholesky,
                    lin=_local_lin, mix=_local_mix, lift=_local_lift, herm=lambda a: 0.5 * (a + _dagger(a)),
                    first_sound=_local_first_sound)


#: Every matrix is lifted by this fraction of its largest diagonal element before it is
#: inverted.  It serves the directions that carry nothing at all: padding, and centroids in
#: excess of the plane waves of the Coulomb potential.  The inverses do not pivot; they fail
#: when the smallest eigenvalue is 1e-9 of the largest.  A lift ``d`` changes ``int dmu / x``
#: by at most about ``d``; silicon: 2e-7 of a tail of 1e-2 (docs/theory/band-tail.md).
FLOOR = 1.0e-6


def _definite(ops: DenseOps, *terms):
    return ops.inv(ops.lift(ops.lin(*terms), FLOOR))


def _reduced(ops: DenseOps, k11, k12, k22, g0, g1):
    """What ``K^-1 (g0; g1)`` needs with the second block eliminated.

    ``K = [[k11, k12], [k12, k22]]``, blocks Hermitian.  Returns ``y = k22^-1 k12``,
    ``phi = k22^-1 g1``, the reduced right side ``r`` and ``t0``.
    """
    r22 = _definite(ops, (1.0, k22))
    y, phi = ops.mm(r22, k12), ops.mm(r22, g1)
    del r22
    r = ops.mm(k12, phi, c=ops.lin((1.0, g0)), alpha=-1.0)
    schur = ops.mm(k12, y, c=ops.lin((1.0, k11)), alpha=-1.0)
    return y, phi, r, ops.mm(_definite(ops, (1.0, ops.herm(schur))), r)


def _ritz_value(ops: DenseOps, k11, k12, k22, g0, g1):
    """``(g0; g1)^dagger K^-1 (g0; g1)``."""
    _, phi, r, t0 = _reduced(ops, k11, k12, k22, g0, g1)
    return ops.herm(ops.mm(r, t0, ta="C", c=ops.mm(g1, phi)))


def ritz_vectors(ops: DenseOps, moments, shift: float):
    """``(T_0, T_1)``: the Rayleigh-Ritz solution ``u = v T_0 + x v T_1`` of ``(x + shift) u = v``.

    With ``K_pq = M_{p+q+1} + shift * M_{p+q}`` it solves ``K (T_0; T_1) = (M_0; M_1)``
    (block notation; all blocks are Hermitian), ``shift >= 0``.
    """
    m0, m1, m2, m3 = moments
    x = float(shift)
    y, phi, _, t0 = _reduced(ops, ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
                             ops.lin((1.0, m3), (x, m2)), m0, m1)
    return t0, ops.mm(y, t0, c=phi, alpha=-1.0)


def shifted_sum(ops: DenseOps, moments, shift: float = 0.0):
    """Rayleigh-Ritz value of ``int dmu(x) / (x + shift)`` from ``M_0..M_3``, ``shift >= 0``."""
    m0, m1, m2, m3 = moments
    x = float(shift)
    return _ritz_value(ops, ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
                       ops.lin((1.0, m3), (x, m2)), m0, m1)


def dynamic_vectors(ops: DenseOps, moments, static, nu: float):
    """``(T_0, T_1)`` with :func:`dynamic_sum` ``= M_0 T_0 + M_1 T_1``.

    They are the real part (the part even in ``nu``) of the Ritz vectors at the shift ``i nu``;
    the odd part is ``-nu (R_0 T_0 + T_1, R_1 T_0)`` with ``R = ritz_vectors(ops, moments, 0)``.
    """
    m0, m1, m2, m3 = moments
    x = float(nu) ** 2
    y, phi, _, t0 = _reduced(ops, ops.lin((1.0, m1), (x, static)), ops.lin((1.0, m2), (x, m0)),
                             ops.lin((1.0, m3), (x, m1)), m0, m1)
    return t0, ops.mm(y, t0, c=phi, alpha=-1.0)


def dynamic_sum(ops: DenseOps, moments, static, nu: float):
    """The same for ``int dmu(x) x / (x^2 + nu^2)``; ``static`` is :func:`shifted_sum` at 0.

    ``x / (x^2 + nu^2) = 1 / (x + nu^2 / x)`` is a resolvent of a positive operator.  Its
    matrix between ``1`` and ``x`` needs one moment more, ``int dmu / x``, and with
    ``static`` for it the value is exactly ``Re A(i nu)`` of the two-point quadrature
    behind :func:`shifted_sum`.  So everything stays Hermitian, and real where the
    moments are real.
    """
    m0, m1, m2, m3 = moments
    x = float(nu) ** 2
    return _ritz_value(ops, ops.lin((1.0, m1), (x, static)), ops.lin((1.0, m2), (x, m0)),
                       ops.lin((1.0, m3), (x, m1)), m0, m1)


#: :func:`consistent_third`: ``(c, a)``, tried in turn: how negative ``t`` may be and the size of
#: what is added there.  ``t + a c (c / (c + t))^8`` is positive for all ``t > -c`` if ``a > 0.0433``.
#: The first takes out what is within an error of zero.  The others are for single directions
#: far below, and touch the rest of the matrix as little as possible.
_REPAIRS = ((0.05, 0.5), (0.15, 0.0866), (0.4, 0.0866), (1.0, 0.0866), (3.0, 0.0866))


def consistent_third(ops: DenseOps, moments):
    """``M_3`` raised where ``M_1, M_2, M_3`` belong to no positive measure.

    They do if ``t = 1 - M_3^-1 M_2 M_1^-1 M_2 >= 0``, the relative spread of the energies.  An
    orbital that is far from an eigenstate (an unconverged d shell) violates it by several
    per cent in single directions, and there :func:`shifted_sum` would even have the wrong
    sign.  ``M_3 t`` gets ``a c M_3 (c / (c + t))^8`` added, for ``c = 0.05`` 0.01 % of ``M_3`` at
    ``t = c``, 2.5 % at ``t = 0`` and six times ``M_3`` at ``t = -c / 2``.  That takes the second
    trial function out, and the sum falls back to ``M_0 M_1^-1 M_0``, a lower bound for any
    measure.
    """
    _, m1, m2, m3 = moments
    rest = ops.herm(ops.mm(m2, ops.mm(_definite(ops, (1.0, m1)), m2), c=ops.lin((1.0, m3)),
                           alpha=-1.0))

    def raised(repair):
        c, a = repair[0], repair[1]
        z = ops.mm(_definite(ops, (1.0, rest), (c, m3)), m3, alpha=c)
        z = ops.mm(z, z)
        z = ops.mm(z, z)
        return ops.herm(ops.mm(ops.mm(m3, z), z, alpha=a * c, c=ops.lin((1.0, m3))))
    return ops.first_sound(raised, _REPAIRS, m3, 30.0)


#: ``p(s_1)`` with ``s_1 = s / (1 + eta s^2)`` over its largest value: equal to ``s`` within
#: 0.003 for ``|s| <= 0.9`` and never beyond 1 for any ``s`` (a linear program).
_CLIP_ETA = 0.24
_CLIP_COEFFICIENTS = (0.99556, 0.85275, -3.83353, 9.75413, -7.76892)
#: Room above the upper bound, in units of ``M_1``: that bound only sharpens ``M_0``, and
#: the errors of ``M_1..M_3`` may put it below the lower one.  Then the result is NaN, and
#: the next value is tried.
_CLIP_ROOMS = (0.02, 0.1, 0.5)


def confine_zeroth(ops: DenseOps, moments):
    """``M_0`` moved into the interval ``L <= M_0 <= U`` that ``M_1..M_3`` and the edge 1 allow.

    Truncated Stieltjes problem in matrix form::

        L = M_1 M_2^-1 M_1
        U = M_1 - (M_2 - M_1) (M_3 - M_2)^-1 (M_2 - M_1) + room M_1

    With ``W = U - L`` and ``E = 2 M_0 - L - U`` the distance from the centre is
    ``s = E W^-1``, and ``M_0`` becomes ``(L + U + f(s) W) / 2``: ``f(s) = s`` inside,
    bounded by 1 outside.  ``f`` is one positive definite inverse,
    ``s / (1 + eta s^2) = E (W + eta E W^-1 E)^-1``, and an odd polynomial of it.
    """
    m0, m1, m2, m3 = moments
    d = ops.lin((1.0, m2), (-1.0, m1))
    low = ops.herm(ops.mm(m1, ops.mm(_definite(ops, (1.0, m2)), m1)))
    top = ops.herm(ops.mm(d, ops.mm(_definite(ops, (1.0, m3), (-1.0, m2)), d),
                          c=ops.lin((1.0, m1)), alpha=-1.0))
    largest = 0.5 / float(np.sqrt(_CLIP_ETA))
    a0, a1, a2, a3, a4 = _CLIP_COEFFICIENTS

    def confined(room):
        up = ops.lin((1.0, top), (room, m1))
        width = ops.lift(ops.lin((1.0, up), (-1.0, low)), FLOOR)
        e = ops.lin((2.0, m0), (-1.0, low), (-1.0, up))
        z = ops.herm(ops.mm(ops.mm(e, ops.inv(width)), e))
        s1 = ops.lin((1.0 / largest,
                      ops.mm(e, _definite(ops, (1.0, width), (_CLIP_ETA, z)))))
        s2 = ops.mm(s1, s1)
        s4 = ops.mm(s2, s2)
        inner = ops.mm(s4, ops.lin((a3, s2), (a4, s4), one=a2), c=ops.lin((a1, s2), one=a0))
        return ops.herm(ops.mm(ops.mm(s1, inner), width, alpha=0.5,
                               c=ops.lin((0.5, low), (0.5, up))))
    return ops.first_sound(confined, _CLIP_ROOMS, m1, 2.0)


def common_pole_weights(poles=COMMON_POLES, nodes=COMMON_NODES) -> np.ndarray:
    """``R^-1`` with ``R[s, k] = g_k^2 / (g_k^2 + nu_s^2)``: residues from samples."""
    g, nu = np.asarray(poles, float), np.asarray(nodes, float)
    if g.shape != nu.shape:
        raise ValueError("common_pole_weights: as many sample points as poles")
    return np.linalg.inv(g[None, :] ** 2 / (g[None, :] ** 2 + nu[:, None] ** 2))


def common_pole_residues(ops: DenseOps, samples, *, poles=COMMON_POLES, nodes=COMMON_NODES):
    """Residues ``D_k`` of ``T(i nu) = sum_k D_k g_k^2 / (g_k^2 + nu^2)``.

    ``samples[s]`` is ``T`` at ``nodes[s]``.  The residues are Hermitian but not
    positive (they interpolate), so they must not be stored as ``b b^dagger``.
    """
    return [ops.lin(*zip(map(float, row), samples)) for row in common_pole_weights(poles, nodes)]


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
    u0 = u1 = None
    for k, (t0, t1) in enumerate(trials):
        v = vectors * lag[k]
        u0, u1 = ops.mm(t0, v, c=u0), ops.mm(t1, v, c=u1)
    # Half of every S_l; the Hermitian conjugate is added at the end.
    s0 = ops.mm(u0 * weight, vectors - 0.5 * w * u0, tb="C")
    s1 = ops.mm(u1 * weight, vectors - w * u0, tb="C",
                c=ops.mm(u0 * weight, u0, tb="C", alpha=-0.5))
    s2 = ops.mm(u1 * weight, u0 + 0.5 * w * u1, tb="C", alpha=-1.0)
    s3 = ops.mm(u1 * weight, u1, tb="C", alpha=-0.5)
    for (t0, t1), g, d in zip(trials, nodes, residues):
        a0, a1 = ops.mm(t0, d), ops.mm(t1, d)
        b00, b10, b11 = ops.mm(a0, t0, tb="C"), ops.mm(a1, t0, tb="C"), ops.mm(a1, t1, tb="C")
        h = 0.5 * g
        s0 = ops.lin((1.0, s0), (h, a0), (-0.5 * h * g, b00))
        s1 = ops.lin((1.0, s1), (h, a1), (-0.5 * h, b00), (-h * g, b10))
        s2 = ops.lin((1.0, s2), (-h, b10), (-0.5 * h * g, b11))
        s3 = ops.lin((1.0, s3), (-0.5 * h, b11))
    return [ops.lin((2.0, ops.herm(s))) for s in (s0, s1, s2, s3)]
