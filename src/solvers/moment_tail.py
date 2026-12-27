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
#: Trial-vector shift nodes covering ``[0, 6.939]`` so low-energy poles interpolate instead of
#: extrapolating past ``COMMON_POLES[0]``.
TRIAL_NODES = (0.0, *COMMON_POLES)
COMMON_NODES = (0.0, 0.62, 2.675)


@dataclass(frozen=True)
class DenseOps:
    """The dense operations on ``(b, n, n)`` stacks, real or complex.

    ``mm(a, b, ta=, tb=, c=, alpha=)`` = ``alpha op(a) op(b) + c`` with ``op`` 'N' or 'C'
    (``c`` is consumed); ``inv(a, hermitian=True)``, positive definite or ``|1 - a| < 1``;
    ``cholesky(a)`` = ``(l, l^-1)`` with ``l l^dagger = a``;
    ``lin((x, a), (y, b), ..., one=z)`` = ``x a + y b + ... + z 1`` (weights and ``one`` may
    be scalars or per-batch ``(b,)`` vectors); ``lift(a, x)`` =
    ``a + x (largest diagonal element of a) 1``; ``herm(a)`` = ``(a + a^dagger) / 2``;
    ``first_sound(f, values, like=None, x=)``, matrix by matrix, is ``f(value)`` for the first
    value that gives finite results and, with ``like``, a first result whose largest diagonal
    element is at most ``x`` times that of ``like``; else for the last value.
    Optional face-friendly helpers: ``top(a)`` (``(b,)`` max real diagonal), ``norm_bound(a)``
    (``(b,)`` ``||a||_inf >= ||a||_2``), ``col_scale(a, vec)`` (``a * vec[:, None, :]``), and
    ``conj_mul_add(a0, b0, a1, b1)`` (``conj(a0) * b0 + conj(a1) * b1``).
    """

    mm: Callable
    inv: Callable
    cholesky: Callable
    lin: Callable
    lift: Callable
    herm: Callable
    first_sound: Callable
    top: Callable | None = None
    norm_bound: Callable | None = None
    col_scale: Callable | None = None
    conj_mul_add: Callable | None = None
    eigh: Callable | None = None
    all_finite: Callable | None = None


def _dagger(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _local_mm(a, b, *, ta="N", tb="N", c=None, alpha=1.0):
    out = jnp.matmul(_dagger(a) if ta == "C" else a, _dagger(b) if tb == "C" else b)
    out = out if isinstance(alpha, float) and alpha == 1.0 else alpha * out
    return out if c is None else c + out


def _scale_term(x, a):
    if isinstance(x, float) and x == 1.0:
        return a
    if jnp.ndim(x) == 1:
        return x[:, None, None] * a
    return x * a


def _local_lin(*terms, one=0.0):
    out = sum(_scale_term(x, a) for x, a in terms)
    if isinstance(one, float) and one == 0.0:
        return out
    eye = jnp.eye(out.shape[-1], dtype=out.dtype)
    return out + (one[:, None, None] * eye if jnp.ndim(one) == 1 else one * eye)


def _local_top(a):
    return jnp.max(jnp.real(jnp.diagonal(a, axis1=-2, axis2=-1)), axis=-1)


def _local_norm_bound(a):
    if int(a.shape[-1]) == 0 or int(a.shape[-2]) == 0:
        return jnp.zeros(a.shape[0], dtype=jnp.float64)
    return jnp.max(jnp.sum(jnp.abs(a), axis=-1), axis=-1)


def _local_col_scale(a, vec):
    return a * vec[:, None, :]


def _local_conj_mul_add(a0, b0, a1, b1):
    return jnp.conj(a0) * b0 + jnp.conj(a1) * b1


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
    from distrib_la import block_inverse_local, eigh_local
    return DenseOps(mm=_local_mm, inv=block_inverse_local, cholesky=_local_cholesky,
                    lin=_local_lin, lift=_local_lift, herm=lambda a: 0.5 * (a + _dagger(a)),
                    first_sound=_local_first_sound, top=_local_top, norm_bound=_local_norm_bound,
                    col_scale=_local_col_scale, conj_mul_add=_local_conj_mul_add,
                    eigh=eigh_local)


def _ops_norm_bound(ops: DenseOps, a):
    return _local_norm_bound(a) if ops.norm_bound is None else ops.norm_bound(a)


def _ops_col_scale(ops: DenseOps, a, vec):
    return _local_col_scale(a, vec) if ops.col_scale is None else ops.col_scale(a, vec)


#: Every matrix is lifted by this fraction of its largest diagonal element before it is
#: inverted.  It serves the directions that carry nothing at all: padding, and centroids in
#: excess of the plane waves of the Coulomb potential.  The inverses do not pivot; they fail
#: when the smallest eigenvalue is 1e-9 of the largest.  A lift ``d`` changes ``int dmu / x``
#: by at most about ``d``; silicon: 2e-7 of a tail of 1e-2 (docs/theory/band-tail.md).
FLOOR = 1.0e-6


def _definite(ops: DenseOps, *terms):
    return ops.inv(ops.lift(ops.lin(*terms), FLOOR))


# ---------------------------------------------------------------------------
# QDWH inverse square root, positive part, and PSD interval projection (no eigh)
# ---------------------------------------------------------------------------

def _qdwh_step_coeffs(l):
    """Optimal QDWH rational parameters ``(a, b, c, l_next)`` for singular values in ``[l, 1]``."""
    if isinstance(l, (float, int)):
        if float(l) >= 1.0 - 1.0e-14:
            return 3.0, 1.0, 3.0, 1.0
        ls = max(float(l), 1.0e-7)
        l2 = ls * ls
        dd = float(np.cbrt(4.0 * (1.0 - l2) / (l2 * l2)))
        sqd = float(np.sqrt(1.0 + dd))
        a = sqd + 0.5 * float(np.sqrt(max(0.0, 8.0 - 4.0 * dd + 8.0 * (2.0 - l2) / (l2 * sqd))))
        b = 0.25 * (a - 1.0) ** 2
        c = a + b - 1.0
        return a, b, c, min(1.0, ls * (a + b * l2) / (1.0 + c * l2))
    near_one = l >= 1.0 - 1.0e-14
    ls = jnp.where(near_one, 0.5, jnp.maximum(l, 1.0e-7))
    l2 = ls * ls
    dd = jnp.cbrt(4.0 * (1.0 - l2) / (l2 * l2))
    sqd = jnp.sqrt(1.0 + dd)
    inner = jnp.maximum(0.0, 8.0 - 4.0 * dd + 8.0 * (2.0 - l2) / (l2 * sqd))
    a = jnp.where(near_one, 3.0, sqd + 0.5 * jnp.sqrt(inner))
    b = 0.25 * (a - 1.0) ** 2
    c = a + b - 1.0
    l_next = jnp.minimum(1.0, l * (a + b * l * l) / (1.0 + c * l * l))
    return a, b, c, l_next


def _bounded_qdwh_steps(l0: float = 1.0e-13, c_max: float = 1.0e4) -> tuple:
    """Bounded-``c`` QDWH schedule for ``sign(X)`` on ``[-1, 1]`` with ``kappa(I + c X^2) <= c_max``."""
    a_max = 2.0 * float(np.sqrt(c_max + 1.0)) - 1.0
    l, steps = float(l0), []
    for _ in range(20):
        if l >= 1.0 - 1.0e-15:
            break
        dd = float(np.cbrt(4.0 * (1.0 - l * l) / (l ** 4)))
        sqd = float(np.sqrt(1.0 + dd))
        inner = max(0.0, 8.0 - 4.0 * dd + 8.0 * (2.0 - l * l) / (l * l * sqd))
        a = min(sqd + 0.5 * float(np.sqrt(inner)), a_max)
        b = 0.25 * (a - 1.0) ** 2
        c = a + b - 1.0
        steps.append((float(a), float(b), float(c)))
        l = l * (a + b * l * l) / (1.0 + c * l * l)
    return tuple(steps)


#: Nine bounded-``c`` QDWH steps for Hermitian ``sign(X)`` down to ``1e-13`` (``c_k <= 1e4``).
_POLAR_SIGN_STEPS = _bounded_qdwh_steps(1.0e-13, 1.0e4)


def _inv_sqrt_hpd(ops: DenseOps, a, *, lo: float = 1.0, hi=None, steps: int = 5):
    """``A^(-1/2)`` for HPD ``A`` with eigenvalues in ``[lo, hi]``, using only HPD inverses.

    Each step inverts ``I + c_k B_k >= I`` (never needs a diagonal lift).  Propagates
    ``B_{k+1} = G_k B_k G_k`` so ill-conditioned ``A`` is never re-multiplied.
    """
    if hi is None:
        hi = jnp.maximum(float(lo), _ops_norm_bound(ops, a))
    is_scalar = isinstance(hi, (float, int))
    if is_scalar:
        hi_f = max(float(lo), float(hi))
        inv_hi = 1.0 / hi_f
        inv_sqrt_hi = 1.0 / float(np.sqrt(hi_f))
        l = float(np.sqrt(float(lo) / hi_f))
        b_k = a if hi_f == 1.0 else ops.lin((inv_hi, a))
    else:
        inv_hi = 1.0 / hi
        inv_sqrt_hi = 1.0 / jnp.sqrt(hi)
        l = jnp.sqrt(jnp.minimum(1.0, float(lo) * inv_hi))
        b_k = ops.lin((inv_hi, a))
    p_k = None
    for k in range(steps):
        ak, bk, ck, l = _qdwh_step_coeffs(l)
        m_k = ops.inv(ops.lin((ck, b_k), one=1.0))
        g_k = ops.herm(ops.lin((ak - bk / ck, m_k), one=bk / ck))
        del m_k
        if p_k is None:
            p_k = g_k if (is_scalar and hi_f == 1.0) else ops.lin((inv_sqrt_hi, g_k))
        else:
            p_k = ops.herm(ops.mm(p_k, g_k))
        if k + 1 < steps:
            b_k = ops.herm(ops.mm(g_k, ops.mm(b_k, g_k)))
        del g_k
    return p_k


def _polar_sign(ops: DenseOps, a):
    """Hermitian polar sign ``sign(A)`` via bounded-``c`` QDWH (``kappa(I + c_k X^2) <= 1e4``)."""
    alpha = _ops_norm_bound(ops, a)
    live = alpha > float(np.finfo(np.float64).tiny)
    inv_alpha = jnp.where(live, 1.0 / jnp.where(live, alpha, 1.0), 0.0)
    x = ops.herm(ops.lin((inv_alpha, a)))
    if isinstance(x, jax.core.Tracer):
        def _step(xk, coeff):
            ak, bk, ck = coeff[0], coeff[1], coeff[2]
            x2 = ops.herm(ops.mm(xk, xk))
            inv = ops.inv(ops.lin((ck, x2), one=1.0))
            return ops.herm(ops.lin((bk / ck, xk), (ak - bk / ck, ops.mm(xk, inv)))), None
        x, _ = lax.scan(_step, x, lax.optimization_barrier(jnp.asarray(_POLAR_SIGN_STEPS)))
        return x
    for ak, bk, ck in _POLAR_SIGN_STEPS:
        x2 = ops.herm(ops.mm(x, x))
        inv = ops.inv(ops.lin((ck, x2), one=1.0))
        del x2
        x = ops.herm(ops.lin((bk / ck, x), (ak - bk / ck, ops.mm(x, inv))))
        del inv
    return x


def _free_device(*arrs):
    for a in arrs:
        if isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer) and not a.is_deleted():
            a.delete()


def _eigh_spectral_map(ops: DenseOps, a, fn):
    """Apply scalar spectral map ``fn(w)`` to Hermitian stack ``a`` via ``ops.eigh``, NaN-safe."""
    h = ops.herm(a)
    finite = jnp.all(jnp.isfinite(h), axis=(-2, -1))
    safe = jnp.where(finite[:, None, None], h, 0.0)
    w, v = ops.eigh(safe)
    mapped = fn(jnp.real(w))
    out = ops.herm(ops.mm(_ops_col_scale(ops, v, mapped), v, tb="C"))
    return jnp.where(finite[:, None, None], out, jnp.nan)


def positive_part(ops: DenseOps, a):
    """Positive semidefinite part ``(A)_+`` of a Hermitian stack.

    On local whole matrices (:attr:`DenseOps.eigh`), projects directly via
    ``distrib_la.eigh_local`` (NaN-safe).  On distributed 2D faces, checks a fast Cholesky
    PSD certificate first (zero QDWH iterations when already PSD) and falls back to bounded-``c``
    QDWH polar-sign congruence ``Q_+ A Q_+`` so negative modes are quadratically suppressed
    to ``O(eps^2)`` and ``0 -> 0`` identically.
    """
    if ops.eigh is not None:
        return _eigh_spectral_map(ops, a, lambda w: jnp.maximum(w, 0.0))
    if ops.all_finite is not None and not isinstance(a, jax.core.Tracer):
        alpha = _ops_norm_bound(ops, a)
        eps = jnp.maximum(1.0e-13 * alpha, 1.0e-30)
        l_chk, linv_chk = ops.cholesky(ops.lin((1.0, a), one=eps))
        ok = bool(np.all(np.asarray(ops.all_finite(l_chk))))
        _free_device(l_chk, linv_chk)
        if ok:
            return ops.herm(a)
    s = _polar_sign(ops, a)
    q_pos = ops.lin((0.5, s), one=0.5)
    del s
    return ops.herm(ops.mm(ops.mm(q_pos, a), q_pos))


def cap_psd(ops: DenseOps, bound, target):
    """Project Hermitian ``target`` into ``0 <= out <= bound`` for PSD ``bound``.

    Whitens by ``L L^dagger = bound + delta I`` with ``H = bound L^-dagger`` and nullspace-safe
    ``H_inv = Herm(L^-1 H) L^-1`` so ``H H^dagger <= bound`` identically and nullspace noise
    cannot blow up ``W_t = H_inv target H_inv^dagger``.  Clips ``W_t`` to ``[0, I]`` via
    ``ops.eigh`` on local whole matrices, or on distributed 2D faces via a fast two-Cholesky
    passivity/monotonicity certificate falling back to bounded-``c`` QDWH polar signs
    ``W_clip = Herm(Q_01 W_t Q_01 + Q_1 (I + Q_01))``.  Guarantees ``0 <= out <= bound`` even
    when ``bound`` and ``target`` do not commute.
    """
    alpha = _ops_norm_bound(ops, bound)
    t_scale = _ops_norm_bound(ops, target)
    if ops.eigh is None and ops.all_finite is not None and not isinstance(bound, jax.core.Tracer):
        eps = jnp.maximum(1.0e-12 * jnp.maximum(alpha, t_scale), 1.0e-30)
        l1, linv1 = ops.cholesky(ops.lin((1.0, target), one=eps))
        ok1 = bool(np.all(np.asarray(ops.all_finite(l1))))
        _free_device(l1, linv1)
        if ok1:
            l2, linv2 = ops.cholesky(ops.lin((1.0, bound), (-1.0, target), one=eps))
            ok2 = bool(np.all(np.asarray(ops.all_finite(l2))))
            _free_device(l2, linv2)
            if ok2:
                return ops.herm(target)
    live = alpha > 1.0e-14 * jnp.maximum(t_scale, 1.0)
    mask = jnp.where(live, 1.0, 0.0)
    b_live = ops.lin((mask, bound))
    t_live = ops.lin((mask, target))
    delta = jnp.where(live, 1.0e-10 * alpha, 1.0)
    _, l_inv = ops.cholesky(ops.lin((1.0, b_live), one=delta))
    h = ops.mm(b_live, l_inv, tb="C")
    del b_live
    p_proj = ops.herm(ops.mm(l_inv, h))
    h_inv = ops.mm(p_proj, l_inv)
    del p_proj, l_inv
    w_t = ops.herm(ops.mm(ops.mm(h_inv, t_live), h_inv, tb="C"))
    del h_inv, t_live
    if ops.eigh is not None:
        w_clip = _eigh_spectral_map(ops, w_t, lambda w: jnp.clip(w, 0.0, 1.0))
        del w_t
    else:
        s0 = _polar_sign(ops, w_t)
        s1 = _polar_sign(ops, ops.lin((1.0, w_t), one=-1.0))
        q01 = ops.lin((0.5, s0), (-0.5, s1))
        q1 = ops.lin((0.5, s1), one=0.5)
        del s0, s1
        w_clip = ops.herm(ops.mm(ops.mm(q01, w_t), q01, c=ops.mm(q1, ops.lin((1.0, q01), one=1.0))))
        del w_t, q01, q1
    out = ops.herm(ops.mm(ops.mm(h, w_clip), h, tb="C"))
    del h, w_clip
    return ops.lin((mask, out))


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


def _ritz_value_and_vectors(ops: DenseOps, k11, k12, k22, g0, g1):
    """``(value, (T_0, T_1))`` from a single Schur reduction (zero extra inversions)."""
    y, phi, r, t0 = _reduced(ops, k11, k12, k22, g0, g1)
    value = ops.herm(ops.mm(r, t0, ta="C", c=ops.mm(g1, phi)))
    t1 = ops.mm(y, t0, c=phi, alpha=-1.0)
    return value, (t0, t1)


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


def ritz_value_and_vectors(ops: DenseOps, moments, shift: float = 0.0):
    """``(A(shift), (T_0, T_1))`` for ``int dmu(x) / (x + shift)`` with zero extra inversions."""
    m0, m1, m2, m3 = moments
    x = float(shift)
    return _ritz_value_and_vectors(ops, ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
                                   ops.lin((1.0, m3), (x, m2)), m0, m1)


def shifted_sum(ops: DenseOps, moments, shift: float = 0.0):
    """Rayleigh-Ritz value of ``int dmu(x) / (x + shift)`` from ``M_0..M_3``, ``shift >= 0``."""
    m0, m1, m2, m3 = moments
    x = float(shift)
    return _ritz_value(ops, ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
                       ops.lin((1.0, m3), (x, m2)), m0, m1)


def dynamic_value_and_vectors(ops: DenseOps, moments, static, nu: float):
    """``(Re A(i nu), (T_0, T_1))`` for ``int dmu(x) x / (x^2 + nu^2)`` with zero extra inversions."""
    m0, m1, m2, m3 = moments
    x = float(nu) ** 2
    return _ritz_value_and_vectors(ops, ops.lin((1.0, m1), (x, static)), ops.lin((1.0, m2), (x, m0)),
                                   ops.lin((1.0, m3), (x, m1)), m0, m1)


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


#: ``(room above U in units of M_1, lower support edge e_0)`` tried in turn by
#: :func:`confine_zeroth`.  Exact measures on ``x >= 1`` succeed on ``(0.0, 1.0)``; noisy
#: moments where ``U < L`` or smearing tails slightly below edge 1 fall through cleanly
#: to the relaxed edge bounds without producing an unconditional NaN.
_CLIP_ROOMS = ((0.0, 1.0), (0.02, 1.0), (0.10, 0.9), (0.50, 0.5))


def _clip_unit(ops: DenseOps, e):
    """Monotone spectral clip ``clip_{[-1, 1]}(E)`` via ``ops.eigh`` or bounded-``c`` QDWH.

    On distributed 2D faces (``ops.eigh is None``), evaluates
    ``Herm(Q_mid E Q_mid + Q_diff (I + Q_mid))`` from ``S_+/- = sign(E +/- I)`` with
    ``Q_mid = (S_+ - S_-) / 2`` and ``Q_diff = (S_+ + S_-) / 2``.  Exact on ``[-1, 1]``
    including both endpoints ``+/- 1``, strictly monotone with zero fold-back, and free of
    large-minus-large cancellation even next to ``10^7`` outliers.
    """
    if ops.eigh is not None:
        return _eigh_spectral_map(ops, e, lambda w: jnp.clip(w, -1.0, 1.0))
    sp = _polar_sign(ops, ops.lin((1.0, e), one=1.0))
    sm = _polar_sign(ops, ops.lin((1.0, e), one=-1.0))
    qmid = ops.lin((0.5, sp), (-0.5, sm))
    qdiff = ops.lin((0.5, sp), (0.5, sm))
    del sp, sm
    return ops.herm(ops.mm(ops.mm(qmid, e), qmid, c=ops.mm(qdiff, ops.lin((1.0, qmid), one=1.0))))


def confine_zeroth(ops: DenseOps, moments):
    """``M_0`` moved into the interval ``L <= M_0 <= U`` that ``M_1..M_3`` and the edge allow.

    Truncated Stieltjes problem in matrix form for support ``x >= e_0``::

        L = M_1 M_2^-1 M_1
        U = (M_1 - (M_2 - e_0 M_1) (M_3 - e_0 M_2)^-1 (M_2 - e_0 M_1)) / e_0 + room M_1

    Whitens ``W = U - L = R R^dagger`` by Cholesky, forms
    ``E~ = Herm(R^-1 (2 M_0 - L - U) R^-dagger)``, applies the monotone spectral clip
    ``clip_{[-1, 1]}(E~)``, and maps back ``M_0 = (L + U + R clip(E~) R^dagger) / 2``.
    """
    m0, m1, m2, m3 = moments
    low = ops.herm(ops.mm(m1, ops.mm(_definite(ops, (1.0, m2)), m1)))

    def confined(choice):
        room, e0 = choice[0], choice[1]
        d = ops.lin((1.0, m2), (-e0, m1))
        top = ops.herm(ops.lin((1.0 / e0, ops.mm(
            d, ops.mm(_definite(ops, (1.0, m3), (-e0, m2)), d),
            c=ops.lin((1.0, m1)), alpha=-1.0))))
        up = ops.lin((1.0, top), (room, m1))
        width = ops.lift(ops.lin((1.0, up), (-1.0, low)), FLOOR)
        r_chol, r_inv = ops.cholesky(width)
        if ops.all_finite is not None and not isinstance(m0, jax.core.Tracer):
            if not bool(np.any(np.asarray(ops.all_finite(r_chol)))):
                _free_device(r_inv)
                return r_chol
        e = ops.lin((2.0, m0), (-1.0, low), (-1.0, up))
        e_tilde = ops.herm(ops.mm(r_inv, ops.mm(e, r_inv, tb="C")))
        del r_inv, e
        if (ops.eigh is None and ops.all_finite is not None
                and not isinstance(e_tilde, jax.core.Tracer)):
            lp, lip = ops.cholesky(ops.lin((1.0, e_tilde), one=1.0 + 1.0e-12))
            ok_p = bool(np.all(np.asarray(ops.all_finite(lp))))
            _free_device(lp, lip)
            if ok_p:
                lm, lim = ops.cholesky(ops.lin((-1.0, e_tilde), one=1.0 + 1.0e-12))
                ok_m = bool(np.all(np.asarray(ops.all_finite(lm))))
                _free_device(lm, lim)
                if ok_m:
                    _free_device(e_tilde, r_chol)
                    return ops.herm(m0)
        clipped = _clip_unit(ops, e_tilde)
        del e_tilde
        return ops.herm(ops.mm(ops.mm(r_chol, clipped), r_chol, tb="C",
                               alpha=0.5, c=ops.lin((0.5, low), (0.5, up))))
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


def _match_residue_trials(ops: DenseOps, trials, nodes, residue_nodes):
    """Trial pair ``(T_0, T_1)`` for each ``g`` in ``residue_nodes`` (exact match when present)."""
    node_list = [float(x) for x in nodes]
    un = [x / (1.0 + x) for x in node_list]
    out = []
    for g in residue_nodes:
        gf = float(g)
        hit = next((i for i, x in enumerate(node_list) if abs(x - gf) <= 1.0e-12), None)
        if hit is not None:
            out.append(trials[hit])
        else:
            u = gf / (1.0 + gf)
            w = [float(np.prod([(u - b) / (a - b) for j, b in enumerate(un) if j != i]))
                 for i, a in enumerate(un)]
            out.append((ops.lin(*((c, t[0]) for c, t in zip(w, trials))),
                        ops.lin(*((c, t[1]) for c, t in zip(w, trials)))))
    return out


def stationary_moments(ops: DenseOps, trials, nodes, *, vectors, energies, residues,
                       residue_nodes=None):
    """Four matrices ``S_l`` that evaluate a pole interaction on ANY measure from its moments.

    For a positive measure ``dnu(x)`` with moments ``N_0..N_3`` (energies over the edge)

        sum_l Tr[S_l N_l]  ~  int Tr[dnu(x) B(x)],
        B(x) = sum_p v_p v_p^+ / (2 w_p (x + w_p)) + sum_k D_k g_k / (2 (x + g_k)),

    ``B`` being the frequency integral of a line of energy ``x`` with the interaction
    ``sum_p v_p v_p^+ / (w_p^2 + nu^2) + sum_k D_k g_k^2 / (g_k^2 + nu^2)``.  Each
    resolvent is replaced by its stationary functional

        v (x + w)^-1 v  >=  2 u v - u (x + w) u,      u = (T_0 + x T_1) v,

    whose error is second order in that of ``u``.  ``trials[k] = (T_0, T_1)`` are the
    :func:`ritz_vectors` of a representative measure at ``nodes[k]``; between the nodes
    the trial is interpolated in ``w / (1 + w)``.  ``residue_nodes`` (default: the trailing
    ``len(residues)`` entries of ``nodes``, matching :data:`TRIAL_NODES` -> :data:`COMMON_POLES`)
    gives the energies ``g_k`` of ``residues`` ``D_k``.  ``vectors`` ``(b, n, m)``,
    ``energies`` ``(b, m)`` (0: empty column).
    """
    live = energies > 0.0
    w = jnp.where(live, energies, 1.0)
    weight = jnp.where(live, 0.5 / w, 0.0)
    lag = _interpolation(nodes, w)
    u0 = u1 = None
    for k, (t0, t1) in enumerate(trials):
        v = _ops_col_scale(ops, vectors, lag[k])
        u0, u1 = ops.mm(t0, v, c=u0), ops.mm(t1, v, c=u1)
    u0w = _ops_col_scale(ops, u0, weight)
    u1w = _ops_col_scale(ops, u1, weight)
    wu0 = _ops_col_scale(ops, u0, w)
    wu1 = _ops_col_scale(ops, u1, w)
    # Half of every S_l; the Hermitian conjugate is added at the end.
    s0 = ops.mm(u0w, ops.lin((1.0, vectors), (-0.5, wu0)), tb="C")
    s1 = ops.mm(u1w, ops.lin((1.0, vectors), (-1.0, wu0)), tb="C",
                c=ops.mm(u0w, u0, tb="C", alpha=-0.5))
    s2 = ops.mm(u1w, ops.lin((1.0, u0), (0.5, wu1)), tb="C", alpha=-1.0)
    s3 = ops.mm(u1w, u1, tb="C", alpha=-0.5)
    del u0, u1, u0w, u1w, wu0, wu1
    res_nodes = tuple(nodes[-len(residues):]) if residue_nodes is None else tuple(residue_nodes)
    res_trials = _match_residue_trials(ops, trials, nodes, res_nodes)
    for (t0, t1), g, d in zip(res_trials, res_nodes, residues):
        a0, a1 = ops.mm(t0, d), ops.mm(t1, d)
        b00, b10, b11 = ops.mm(a0, t0, tb="C"), ops.mm(a1, t0, tb="C"), ops.mm(a1, t1, tb="C")
        h = 0.5 * g
        s0 = ops.lin((1.0, s0), (h, a0), (-0.5 * h * g, b00))
        s1 = ops.lin((1.0, s1), (h, a1), (-0.5 * h, b00), (-h * g, b10))
        s2 = ops.lin((1.0, s2), (-h, b10), (-0.5 * h * g, b11))
        s3 = ops.lin((1.0, s3), (-0.5 * h, b11))
    return [ops.lin((2.0, ops.herm(s))) for s in (s0, s1, s2, s3)]
