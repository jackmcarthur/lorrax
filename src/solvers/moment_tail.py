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
``P(None, 'x', 'y')`` faces.  They are matrix products and Cholesky factorizations/solves of
positive definite matrices; there is no distributed eigenproblem and no pivoted factorization.
Real moments (a q point equal to its opposite) stay real.  Energies are in units of the edge:
the caller passes ``M_k / edge**k``, for which the edge is 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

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
    ``a + x top(a) 1``; ``herm(a)`` = ``(a + a^dagger) / 2``;
    ``first_sound(f, values, like=None, x=)``, matrix by matrix, is ``f(value)`` for the first
    value that gives finite results and, with ``like``, a first result whose ``top`` scale
    is at most ``x`` times that of ``like``; else for the last value.
    Optional face-friendly helpers: ``top(a)`` (``(b,)`` unitarily- and pad-invariant Rayleigh
    spectral scale ``Tr(a^2)/Tr(a)`` capped at ``||a||_F``), ``norm_bound(a)``
    (``(b,)`` Frobenius norm ``||a||_F >= ||a||_2``), ``col_scale(a, vec)`` (``a * vec[:, None, :]``),
    ``conj_mul_add(a0, b0, a1, b1)`` (``conj(a0) * b0 + conj(a1) * b1``), ``eigh(a)``,
    ``all_finite(a)``, ``cho_factor(a)`` (``L`` only), ``tri_solve(l, b, *, trans='N'|'C')``,
    ``cho_solve(a, b, *, assume_hermitian=False, return_logdet=False)`` (``a^-1 b`` via Cholesky),
    ``cho_solve_fwd(a, b, *, return_factor=False, assume_hermitian=False)`` (fused Cholesky +
    1- or 2-RHS forward TRSM ``L Y = B``), ``hpd_check(a, *, assume_hermitian=False)`` (``(b,)``
    bool HPD certificate without forming ``L^-1``), ``adj(a)`` (``a^dagger``), and zero-comm
    rank-local column concatenation/split ``hcat(a, b)`` / ``hsplit(x)``.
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
    cho_factor: Callable | None = None
    tri_solve: Callable | None = None
    cho_solve: Callable | None = None
    cho_solve_fwd: Callable | None = None
    hpd_check: Callable | None = None
    adj: Callable | None = None
    hcat: Callable | None = None
    hsplit: Callable | None = None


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


def _local_lin(*terms, one=0.0, donate_first: bool = False):
    del donate_first
    out = sum(_scale_term(x, a) for x, a in terms)
    if isinstance(one, float) and one == 0.0:
        return out
    eye = jnp.eye(out.shape[-1], dtype=out.dtype)
    return out + (one[:, None, None] * eye if jnp.ndim(one) == 1 else one * eye)


def _local_top(a):
    if int(a.shape[-1]) == 0 or int(a.shape[-2]) == 0:
        return jnp.zeros(a.shape[0], dtype=jnp.float64)
    tr = jnp.sum(jnp.real(jnp.diagonal(a, axis1=-2, axis2=-1)), axis=-1)
    tr2 = jnp.sum(jnp.real(a * jnp.conj(a)), axis=(-2, -1))
    frob = jnp.sqrt(jnp.maximum(tr2, 0.0))
    use_rayleigh = tr > frob
    return jnp.where(use_rayleigh, tr2 / jnp.where(use_rayleigh, tr, 1.0), frob)


def _local_norm_bound(a):
    if int(a.shape[-1]) == 0 or int(a.shape[-2]) == 0:
        return jnp.zeros(a.shape[0], dtype=jnp.float64)
    scale = jnp.max(jnp.abs(a), axis=(-2, -1))
    pos = (scale > 0.0) & jnp.isfinite(scale)
    safe = jnp.where(pos, scale, 1.0)
    scaled = a / safe[:, None, None]
    norm = safe * jnp.sqrt(
        jnp.maximum(jnp.sum(jnp.real(scaled * jnp.conj(scaled)), axis=(-2, -1)), 0.0))
    return jnp.where(pos, norm, scale)


def _local_col_scale(a, vec):
    return a * vec[:, None, :]


def _local_conj_mul_add(a0, b0, a1, b1):
    return jnp.conj(a0) * b0 + jnp.conj(a1) * b1


def _local_lift(a, x):
    return a + x * _local_top(a)[:, None, None] * jnp.eye(a.shape[-1], dtype=a.dtype)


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


def _local_hcat(a, b):
    return jnp.concatenate([a, b], axis=2)


def _local_hsplit(x):
    half = int(x.shape[2]) // 2
    return x[:, :, :half], x[:, :, half:]


def local_ops() -> DenseOps:
    """Whole matrices on one device: tests, and the kernels of ``distrib_la.local_batch``."""
    from distrib_la import (
        block_cholesky_factor_local, block_cholesky_local, block_cho_solve_fwd_local,
        block_cho_solve_local, block_hpd_check_local, block_inverse_local,
        block_tri_solve_local, eigh_local,
    )
    return DenseOps(
        mm=_local_mm, inv=block_inverse_local, cholesky=block_cholesky_local,
        lin=_local_lin, lift=_local_lift, herm=lambda a: 0.5 * (a + _dagger(a)),
        first_sound=_local_first_sound, top=_local_top, norm_bound=_local_norm_bound,
        col_scale=_local_col_scale, conj_mul_add=_local_conj_mul_add, eigh=eigh_local,
        cho_factor=block_cholesky_factor_local, tri_solve=block_tri_solve_local,
        cho_solve=block_cho_solve_local, cho_solve_fwd=block_cho_solve_fwd_local,
        hpd_check=block_hpd_check_local, adj=_dagger,
        hcat=_local_hcat, hsplit=_local_hsplit,
    )


def norm_bound(ops: DenseOps, a):
    """Overflow-safe Frobenius norm bound ``||a||_F >= ||a||_2`` via ``ops.norm_bound`` or local fallback."""
    return _local_norm_bound(a) if ops.norm_bound is None else ops.norm_bound(a)


_ops_norm_bound = norm_bound


def _ops_col_scale(ops: DenseOps, a, vec):
    return _local_col_scale(a, vec) if ops.col_scale is None else ops.col_scale(a, vec)


def _ops_cho_solve(ops: DenseOps, a, b, *, assume_hermitian: bool = False):
    if ops.cho_solve is not None:
        if assume_hermitian:
            try:
                return ops.cho_solve(a, b, assume_hermitian=True)
            except TypeError:
                pass
        return ops.cho_solve(a, b)
    if ops.cho_factor is not None and ops.tri_solve is not None:
        if assume_hermitian:
            try:
                low = ops.cho_factor(a, assume_hermitian=True)
            except TypeError:
                low = ops.cho_factor(a)
        else:
            low = ops.cho_factor(a)
        y = ops.tri_solve(low, b, trans="N")
        out = ops.tri_solve(low, y, trans="C")
        del low, y
        return out
    return ops.mm(ops.inv(a), b)


def cho_solve_fwd(ops: DenseOps, a, b, *, return_factor: bool = False, assume_hermitian: bool = False):
    """Cholesky + 1- or 2-RHS forward triangular solve ``L Y = B`` via ``ops``."""
    if ops.cho_solve_fwd is not None:
        if assume_hermitian:
            try:
                return ops.cho_solve_fwd(a, b, return_factor=return_factor, assume_hermitian=True)
            except TypeError:
                pass
        return ops.cho_solve_fwd(a, b, return_factor=return_factor)
    if ops.cho_factor is not None and ops.tri_solve is not None:
        if assume_hermitian:
            try:
                low = ops.cho_factor(a, assume_hermitian=True)
            except TypeError:
                low = ops.cho_factor(a)
        else:
            low = ops.cho_factor(a)
        if isinstance(b, tuple):
            ys = tuple(ops.tri_solve(low, bi, trans="N") for bi in b)
            return (low, *ys) if return_factor else ys
        y = ops.tri_solve(low, b, trans="N")
        return (low, y) if return_factor else y
    if assume_hermitian:
        try:
            low, low_inv = ops.cholesky(a, assume_hermitian=True)
        except TypeError:
            low, low_inv = ops.cholesky(a)
    else:
        low, low_inv = ops.cholesky(a)
    if isinstance(b, tuple):
        ys = tuple(ops.mm(low_inv, bi) for bi in b)
        return (low, *ys) if return_factor else ys
    y = ops.mm(low_inv, b)
    return (low, y) if return_factor else y


_ops_cho_solve_fwd = cho_solve_fwd


def _ops_hpd_ok(ops: DenseOps, a, *, assume_hermitian: bool = False) -> bool | None:
    """Eager host bool: True iff every matrix in ``a`` is HPD, or ``None`` if unavailable/traced."""
    if isinstance(a, jax.core.Tracer):
        return None
    if ops.hpd_check is not None:
        if assume_hermitian:
            try:
                res = ops.hpd_check(a, assume_hermitian=True)
            except TypeError:
                res = ops.hpd_check(a)
        else:
            res = ops.hpd_check(a)
        if isinstance(res, jax.core.Tracer):
            return None
        return bool(np.all(np.asarray(res)))
    if ops.all_finite is not None:
        if assume_hermitian:
            try:
                l_chk, linv_chk = ops.cholesky(a, assume_hermitian=True)
            except TypeError:
                l_chk, linv_chk = ops.cholesky(a)
        else:
            l_chk, linv_chk = ops.cholesky(a)
        if isinstance(l_chk, jax.core.Tracer):
            return None
        ok = bool(np.all(np.asarray(ops.all_finite(l_chk))))
        _free_device(l_chk, linv_chk)
        return ok
    return None


#: Every matrix is lifted by this fraction of its Rayleigh spectral scale before it is
#: inverted.  It serves the directions that carry nothing at all: padding, and centroids in
#: excess of the plane waves of the Coulomb potential.  The inverses do not pivot; they fail
#: when the smallest eigenvalue is 1e-9 of the largest.  A lift ``d`` changes ``int dmu / x``
#: by at most about ``d``; silicon: 2e-7 of a tail of 1e-2 (docs/theory/band-tail.md).
FLOOR = 1.0e-6


def _definite(ops: DenseOps, *terms):
    return ops.inv(ops.lift(ops.lin(*terms), FLOOR))


# ---------------------------------------------------------------------------
# QDWH polar sign, positive part, and PSD interval projection (no eigh)
# ---------------------------------------------------------------------------

def _bounded_qdwh_steps(l0: float = 1.0e-12, c_max: float = 1.0e6) -> tuple:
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


#: Six bounded-``c`` QDWH steps for Hermitian ``sign(X)`` paired with the ``(Tr(A^4))^(1/4)``
#: step-0 scale (``c_0 = 1.8e9``): 4 ``cho_solve`` steps + 2 Newton-Schulz steps (early-exiting
#: before the 2nd NS step whenever ``||x_next - x||_F <= 3e-6``, guaranteeing ``|1 - x| <= 1.4e-11``).
_POLAR_SIGN_STEPS = _bounded_qdwh_steps(1.8e-12, 1.8e9)
_POLAR_SIGN_NS_CUTOFF = 3.015
_POLAR_SIGN_CHO_STEPS = tuple(s for s in _POLAR_SIGN_STEPS if s[2] > _POLAR_SIGN_NS_CUTOFF)
_POLAR_SIGN_NS_COUNT = len(_POLAR_SIGN_STEPS) - len(_POLAR_SIGN_CHO_STEPS)


def _polar_sign(ops: DenseOps, a):
    """Hermitian polar sign ``sign(A)`` via bounded-``c`` QDWH (``c_k <= 1.8e9``) + Newton-Schulz.

    Scales step 0 by the zero-extra-GEMM, unitarily- and pad-invariant strict spectral upper bound
    ``alpha_4 = (Tr(A^4))^(1/4) = s2 * sqrt(||(A/s2)^2||_F) >= ||A||_2`` (reusing ``(A/s2)^2``
    directly as step 0's ``X^2``), then runs 4 ``cho_solve(I + c_k X^2, X)`` steps and pure
    Newton-Schulz ``0.5 X (3 I - X^2)`` once ``c_k <= 3.015`` with a provably safe quadratic-NS
    early-exit check before the final NS polish.
    """
    tiny = float(np.finfo(np.float64).tiny)
    s2 = norm_bound(ops, a)
    fin = jnp.isfinite(s2)
    live = (s2 > tiny) & fin
    inv_s2 = jnp.where(fin, jnp.where(live, 1.0 / jnp.where(live, s2, 1.0), 0.0), jnp.nan)
    u = ops.herm(ops.lin((inv_s2, a)))
    if not isinstance(u, jax.core.Tracer) and bool(np.all(np.asarray(fin))) and not bool(np.any(np.asarray(live))):
        return u
    u2 = ops.herm(ops.mm(u, u))
    r2 = norm_bound(ops, u2)
    r_live = r2 > tiny
    inv_r = jnp.where(r_live, 1.0 / jnp.sqrt(jnp.where(r_live, r2, 1.0)), 1.0)
    inv_r2 = jnp.where(r_live, 1.0 / jnp.where(r_live, r2, 1.0), 1.0)
    x = ops.lin((inv_r, u))
    x2 = ops.lin((inv_r2, u2))
    del u, u2
    if isinstance(x, jax.core.Tracer):
        a0, b0, c0 = _POLAR_SIGN_CHO_STEPS[0]
        mat0 = ops.lin((c0, x2), one=1.0)
        del x2
        z0 = _ops_cho_solve(ops, mat0, x, assume_hermitian=True)
        del mat0
        x = ops.herm(ops.lin((b0 / c0, x), (a0 - b0 / c0, z0)))
        del z0

        def _step(xk, coeff):
            ak, bk, ck = coeff[0], coeff[1], coeff[2]
            x2k = ops.herm(ops.mm(xk, xk))
            matk = ops.lin((ck, x2k), one=1.0)
            del x2k
            z = _ops_cho_solve(ops, matk, xk, assume_hermitian=True)
            del matk
            return ops.herm(ops.lin((bk / ck, xk), (ak - bk / ck, z))), None
        x, _ = lax.scan(
            _step, x, lax.optimization_barrier(jnp.asarray(_POLAR_SIGN_CHO_STEPS[1:])))
        for _ in range(_POLAR_SIGN_NS_COUNT):
            x2k = ops.herm(ops.mm(x, x))
            matk = ops.lin((-0.5, x2k), one=1.5)
            del x2k
            x = ops.herm(ops.mm(x, matk))
            del matk
        return x
    n_steps = len(_POLAR_SIGN_STEPS)
    for idx, (ak, bk, ck) in enumerate(_POLAR_SIGN_STEPS):
        if idx > 0:
            x2 = ops.herm(ops.mm(x, x))
        if ck <= _POLAR_SIGN_NS_CUTOFF:
            mat = ops.lin((-0.5, x2), one=1.5)
            del x2
            x_next = ops.herm(ops.mm(x, mat))
            del mat
        else:
            mat = ops.lin((ck, x2), one=1.0)
            del x2
            z = _ops_cho_solve(ops, mat, x, assume_hermitian=True)
            del mat
            x_next = ops.herm(ops.lin((bk / ck, x), (ak - bk / ck, z)))
            del z
        if idx + 1 < n_steps and ck <= 3.05 and ops.norm_bound is not None:
            # All modes >= l0 are already in [0.996, 1.0]; quadratic NS gives
            # 1 - |x_next| <= 1.55 * ||x_next - x||_F^2 <= 1.4e-11 when diff <= 3e-6.
            diff = ops.lin((1.0, x_next), (-1.0, x))
            done = bool(np.all(np.asarray(ops.norm_bound(diff)) <= 3.0e-6))
            _free_device(diff)
            x = x_next
            if done:
                break
            continue
        x = x_next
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


def _bypass_if_hpd(ops: DenseOps, x, check_fns, fallback, *, eager: bool = True):
    """Return ``ops.herm(x)`` if all HPD checks pass, else ``fallback()``."""
    if ops.eigh is not None:
        if ops.hpd_check is None:
            return fallback()
        ok = jnp.bool_(True)
        for mk in check_fns:
            ok = ok & jnp.all(ops.hpd_check(mk()))
        return lax.cond(ok, lambda _: ops.herm(x), lambda _: fallback(), operand=None)
    if eager and not isinstance(x, jax.core.Tracer):
        if all(bool(_ops_hpd_ok(ops, mk())) for mk in check_fns):
            return ops.herm(x)
    return fallback()


def _qdwh_clip_interval(ops: DenseOps, x, *, lo_ok: bool, hi_ok: bool, lo_bound: float):
    """Monotone QDWH spectral clip onto ``[lo_bound, 1.0]`` (0, 1, or 2 ``_polar_sign`` calls).

    Exact on ``[lo_bound, 1.0]`` including both endpoints, strictly monotone with zero
    fold-back, and free of large-minus-large cancellation next to ``10^7`` outliers.
    """
    if lo_ok and hi_ok:
        return x
    a = float(lo_bound)
    if lo_ok:
        shifted = ops.lin((1.0, x), one=-1.0)
        sm = _polar_sign(ops, shifted)
        del shifted
        qmid = ops.lin((-0.5, sm), one=0.5)
        qdiff = ops.lin((0.5, sm), one=0.5)
        del sm
    elif hi_ok:
        if a == 0.0:
            sp = _polar_sign(ops, x)
        else:
            shifted = ops.lin((1.0, x), one=-a)
            sp = _polar_sign(ops, shifted)
            del shifted
        qmid = ops.lin((0.5, sp), one=0.5)
        qdiff = None if a == 0.0 else ops.lin((-0.5 * a, sp), one=0.5 * a)
        del sp
    else:
        if a == 0.0:
            sp = _polar_sign(ops, x)
        else:
            shifted_lo = ops.lin((1.0, x), one=-a)
            sp = _polar_sign(ops, shifted_lo)
            del shifted_lo
        shifted_hi = ops.lin((1.0, x), one=-1.0)
        sm = _polar_sign(ops, shifted_hi)
        del shifted_hi
        qmid = ops.lin((0.5, sp), (-0.5, sm))
        qdiff = (ops.lin((0.5, sm), one=0.5) if a == 0.0
                 else ops.lin((-0.5 * a, sp), (0.5, sm), one=0.5 * (1.0 + a)))
        del sp, sm
    if qdiff is None:
        qx = ops.mm(qmid, x)
        out = ops.mm(qx, qmid)
        del qx, qmid
        return ops.herm(out)
    one_plus_qmid = ops.lin((1.0, qmid), one=1.0)
    acc = ops.mm(qdiff, one_plus_qmid)
    del qdiff, one_plus_qmid
    qx = ops.mm(qmid, x)
    out = ops.mm(qx, qmid, c=acc)
    del qx, qmid, acc
    return ops.herm(out)


def positive_part(ops: DenseOps, a):
    """Positive semidefinite part ``(A)_+`` of a Hermitian stack.

    Tests a fast Cholesky PSD certificate first (traceable ``lax.cond`` on local whole matrices
    and zero-inverse ``hpd_check`` on distributed 2D faces).  Falls back to ``ops.eigh`` locally
    or bounded-``c`` QDWH polar-sign congruence ``Q_+ A Q_+`` on distributed faces.
    """
    def _check():
        alpha = norm_bound(ops, a)
        # Absorbs O(1e-13) float64 nullspace noise at large N while staying strictly < 1e-12 passivity margin.
        eps = jnp.maximum(5.0e-13 * jnp.minimum(alpha, 1.0), 1.0e-30)
        return ops.lin((1.0, a), one=eps)

    def _fallback():
        if ops.eigh is not None:
            return _eigh_spectral_map(ops, a, lambda w: jnp.maximum(w, 0.0))
        s = _polar_sign(ops, a)
        q_pos = ops.lin((0.5, s), one=0.5)
        del s
        qa = ops.mm(q_pos, a)
        out = ops.mm(qa, q_pos)
        del qa, q_pos
        return ops.herm(out)

    return _bypass_if_hpd(ops, a, (_check,), _fallback)


def _whiten_cap(ops: DenseOps, bound, target, alpha, t_scale):
    """Whiten ``target`` in the range of PSD ``bound`` without explicit ``L^-1``."""
    live = alpha > 1.0e-14 * jnp.maximum(t_scale, 1.0)
    mask = jnp.where(live, 1.0, 0.0)
    b_live = ops.lin((mask, bound))
    t_live = ops.lin((mask, target))
    delta = jnp.where(live, 1.0e-10 * alpha, 1.0)
    if ((ops.cho_solve_fwd is not None or ops.cho_factor is not None)
            and ops.tri_solve is not None and ops.adj is not None):
        b_shifted = ops.lin((1.0, b_live), one=delta)
        l_fac, h_dag = cho_solve_fwd(ops, b_shifted, b_live, return_factor=True)
        del b_shifted, b_live
        h = ops.adj(h_dag)
        del h_dag
        p_proj = ops.herm(ops.tri_solve(l_fac, h, trans="N"))
        h_inv_dag = ops.tri_solve(l_fac, p_proj, trans="C")
        del p_proj, l_fac
        th = ops.mm(t_live, h_inv_dag)
        del t_live
        w_t = ops.herm(ops.mm(h_inv_dag, th, ta="C"))
        del h_inv_dag, th
        return mask, h, w_t
    _, l_inv = ops.cholesky(ops.lin((1.0, b_live), one=delta))
    h = ops.mm(b_live, l_inv, tb="C")
    del b_live
    p_proj = ops.herm(ops.mm(l_inv, h))
    h_inv = ops.mm(p_proj, l_inv)
    del p_proj, l_inv
    ht = ops.mm(h_inv, t_live)
    del t_live
    w_t = ops.herm(ops.mm(ht, h_inv, tb="C"))
    del h_inv, ht
    return mask, h, w_t


def cap_psd(ops: DenseOps, bound, target):
    """Project Hermitian ``target`` into ``0 <= out <= bound`` for PSD ``bound``.

    Tests a fast two-Cholesky passivity/monotonicity certificate before whitening (traceable
    ``lax.cond`` on local whole matrices; direct zero-inverse ``hpd_check`` on distributed 2D
    faces, with 1-sided QDWH fallback whenever only one bound is violated).  Guarantees
    ``0 <= out <= bound`` even when ``bound`` and ``target`` do not commute.
    """
    alpha = norm_bound(ops, bound)
    # Keep pre-whitening bypass tolerance strictly below 1e-12 passivity margin and >= 10x below
    # common_pole_samples's 1e-11 lift while absorbing O(1e-13) float64 nullspace noise at large N.
    eps = jnp.maximum(5.0e-13 * jnp.minimum(alpha, 1.0), 1.0e-30)
    eager = not (isinstance(bound, jax.core.Tracer) or isinstance(target, jax.core.Tracer))

    def _fallback():
        t_scale = norm_bound(ops, target)
        mask, h, w_t = _whiten_cap(ops, bound, target, alpha, t_scale)
        if ops.eigh is not None:
            w_clip = _eigh_spectral_map(ops, w_t, lambda w: jnp.clip(w, 0.0, 1.0))
        else:
            if eager:
                # Guarantee ||H (w_t - clip(w_t)) H^H||_2 <= tol_w * ||bound||_2 <= 5e-13 < 1e-12
                # using alpha = ||bound||_F >= ||bound||_2 (upper bound, immune to spiky+bulk underestimation).
                tol_w = 5.0e-13 / jnp.maximum(alpha, 1.0)
                ok1_w = bool(_ops_hpd_ok(ops, ops.lin((1.0, w_t), one=tol_w), assume_hermitian=True))
                ok2_w = bool(_ops_hpd_ok(ops, ops.lin((-1.0, w_t), one=1.0 + tol_w), assume_hermitian=True))
            else:
                ok1_w = ok2_w = False
            w_clip = _qdwh_clip_interval(ops, w_t, lo_ok=ok1_w, hi_ok=ok2_w, lo_bound=0.0)
        del w_t
        hw = ops.mm(h, w_clip)
        del w_clip
        out = ops.herm(ops.mm(hw, h, tb="C"))
        del h, hw
        return ops.lin((mask, out))

    return _bypass_if_hpd(
        ops, target,
        (lambda: ops.lin((1.0, target), one=eps),
         lambda: ops.lin((1.0, bound), (-1.0, target), one=eps)),
        _fallback, eager=eager,
    )


def _reduced(ops: DenseOps, k11, k12, k22, g0, g1):
    """Fallback Schur reduction using explicit ``ops.inv`` for custom ``DenseOps``."""
    r22 = _definite(ops, (1.0, k22))
    y, phi = ops.mm(r22, k12), ops.mm(r22, g1)
    del r22
    r = ops.mm(k12, phi, c=ops.lin((1.0, g0)), alpha=-1.0)
    schur = ops.mm(k12, y, c=ops.lin((1.0, k11)), alpha=-1.0)
    return y, phi, r, ops.mm(_definite(ops, (1.0, ops.herm(schur))), r)


def _schur_cholesky(ops: DenseOps, k11, k12, k22, g0, g1, *, need_value: bool, need_vectors: bool,
                    assume_hermitian: bool = False):
    """Cholesky-Schur elimination for Hermitian ``K = [[k11, k12], [k12, k22]]`` (zero inverses).

    Factors ``L_22 L_22^H = lift(k22)`` and ``L_s L_s^H = lift(k11 - U_12^H U_12)`` with
    ``U_12 = L_22^-1 k12``, ``U_g1 = L_22^-1 g1``, ``v_r = L_s^-1 (g0 - U_12^H U_g1)``.
    Value-only skips both backward triangular solves; vector-only skips the value Grams.
    When ``assume_hermitian=True``, callers guarantee ``k22`` is already strictly Hermitian
    (skipping the entry ``hermitian_part`` on ``k22_lifted``); ``schur_l`` is always strictly
    Hermitian because it passes through ``ops.herm(schur)`` locally.
    """
    if ops.tri_solve is None or (ops.cho_solve_fwd is None and ops.cho_factor is None):
        y, phi, r, t0 = _reduced(ops, k11, k12, k22, g0, g1)
        val = ops.herm(ops.mm(r, t0, ta="C", c=ops.mm(g1, phi))) if need_value else None
        vecs = (t0, ops.mm(y, t0, c=phi, alpha=-1.0)) if need_vectors else None
        return val, vecs
    if not need_value and not need_vectors:
        return None, None

    k22_lifted = ops.lift(k22, FLOOR)
    del k22
    if need_vectors:
        l22, u12, ug1 = cho_solve_fwd(
            ops, k22_lifted, (k12, g1), return_factor=True, assume_hermitian=assume_hermitian)
    else:
        l22 = None
        u12, ug1 = cho_solve_fwd(
            ops, k22_lifted, (k12, g1), return_factor=False, assume_hermitian=assume_hermitian)
    del k22_lifted, k12
    if (
        ops.hcat is not None
        and ops.hsplit is not None
        and u12.shape == ug1.shape
        and k11.shape == g0.shape
        and u12.dtype == ug1.dtype
        and k11.dtype == g0.dtype
    ):
        rhs_cat = ops.hcat(u12, ug1)
        c_cat = ops.hcat(k11, g0)
        del k11
        rem_cat = ops.mm(u12, rhs_cat, ta="C", c=c_cat, alpha=-1.0)
        del rhs_cat, c_cat
        schur, r = ops.hsplit(rem_cat)
        del rem_cat
    else:
        r = ops.mm(u12, ug1, ta="C", c=ops.lin((1.0, g0)), alpha=-1.0)
        schur = ops.mm(u12, u12, ta="C", c=ops.lin((1.0, k11)), alpha=-1.0)
        del k11
    schur_l = ops.lift(ops.herm(schur), FLOOR)
    del schur
    if not need_value:
        t0 = _ops_cho_solve(ops, schur_l, r, assume_hermitian=True)
        del schur_l, r
        rhs_t1 = ops.mm(u12, t0, c=ug1, alpha=-1.0)
        del u12, ug1
        t1 = ops.tri_solve(l22, rhs_t1, trans="C")
        del l22, rhs_t1
        return None, (t0, t1)

    if not need_vectors:
        del u12
        vr = cho_solve_fwd(ops, schur_l, r, return_factor=False, assume_hermitian=True)
        del schur_l, r
        g_ug1 = ops.mm(ug1, ug1, ta="C")
        del ug1
        val = ops.herm(ops.mm(vr, vr, ta="C", c=g_ug1))
        del vr, g_ug1
        return val, None

    ls, vr = cho_solve_fwd(ops, schur_l, r, return_factor=True, assume_hermitian=True)
    del schur_l, r
    g_ug1 = ops.mm(ug1, ug1, ta="C")
    val = ops.herm(ops.mm(vr, vr, ta="C", c=g_ug1))
    del g_ug1
    t0 = ops.tri_solve(ls, vr, trans="C")
    del ls, vr
    rhs_t1 = ops.mm(u12, t0, c=ug1, alpha=-1.0)
    del u12, ug1
    t1 = ops.tri_solve(l22, rhs_t1, trans="C")
    del l22, rhs_t1
    return val, (t0, t1)


def _ritz_value(ops: DenseOps, k11, k12, k22, g0, g1, *, assume_hermitian: bool = False):
    """``(g0; g1)^dagger K^-1 (g0; g1)``."""
    return _schur_cholesky(
        ops, k11, k12, k22, g0, g1, need_value=True, need_vectors=False,
        assume_hermitian=assume_hermitian,
    )[0]


def _ritz_value_and_vectors(ops: DenseOps, k11, k12, k22, g0, g1, *, assume_hermitian: bool = False):
    """``(value, (T_0, T_1))`` from a single Cholesky-Schur reduction (zero explicit inverses)."""
    return _schur_cholesky(
        ops, k11, k12, k22, g0, g1, need_value=True, need_vectors=True,
        assume_hermitian=assume_hermitian,
    )


def ritz_vectors(ops: DenseOps, moments, shift: float, *, assume_hermitian: bool = False):
    """``(T_0, T_1)``: the Rayleigh-Ritz solution ``u = v T_0 + x v T_1`` of ``(x + shift) u = v``.

    With ``K_pq = M_{p+q+1} + shift * M_{p+q}`` it solves ``K (T_0; T_1) = (M_0; M_1)``
    (block notation; all blocks are Hermitian), ``shift >= 0``.
    """
    m0, m1, m2, m3 = moments
    x = float(shift)
    return _schur_cholesky(
        ops, ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
        ops.lin((1.0, m3), (x, m2)), m0, m1, need_value=False, need_vectors=True,
        assume_hermitian=assume_hermitian,
    )[1]


def ritz_value_and_vectors(ops: DenseOps, moments, shift: float = 0.0, *, assume_hermitian: bool = False):
    """``(A(shift), (T_0, T_1))`` for ``int dmu(x) / (x + shift)`` with zero extra factorizations."""
    m0, m1, m2, m3 = moments
    x = float(shift)
    return _ritz_value_and_vectors(
        ops, ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
        ops.lin((1.0, m3), (x, m2)), m0, m1, assume_hermitian=assume_hermitian)


def shifted_sum(ops: DenseOps, moments, shift: float = 0.0, *, assume_hermitian: bool = False):
    """Rayleigh-Ritz value of ``int dmu(x) / (x + shift)`` from ``M_0..M_3``, ``shift >= 0``."""
    m0, m1, m2, m3 = moments
    x = float(shift)
    return _ritz_value(
        ops, ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
        ops.lin((1.0, m3), (x, m2)), m0, m1, assume_hermitian=assume_hermitian)


def dynamic_value_and_vectors(ops: DenseOps, moments, static, nu: float, *, need_value: bool = True,
                              assume_hermitian: bool = False):
    """``(Re A(i nu), (T_0, T_1))`` for ``int dmu(x) x / (x^2 + nu^2)`` with zero extra factorizations.

    Without ``need_value`` the value is None and its two matrix products are saved.
    """
    m0, m1, m2, m3 = moments
    x = nu * nu
    return _schur_cholesky(
        ops, ops.lin((1.0, m1), (x, static)), ops.lin((1.0, m2), (x, m0)),
        ops.lin((1.0, m3), (x, m1)), m0, m1, need_value=need_value, need_vectors=True,
        assume_hermitian=assume_hermitian)


def functional(ops: DenseOps, m, t, nu2=0.0, static=None, *, t_dag=None):
    """``F[m; t]`` at ``nu^2`` (over the edge squared); ``static`` is ``F[m; t_0]`` at ``nu = 0``."""
    (m0, m1, m2, m3), (a, b) = m[:4], t
    a_dag, b_dag = (None, None) if t_dag is None else t_dag
    b00 = m1 if static is None else ops.lin((1.0, m1), (nu2, static))
    b01 = m2 if static is None else ops.lin((1.0, m2), (nu2, m0))
    b11 = m3 if static is None else ops.lin((1.0, m3), (nu2, m1))
    # Since b01 is Hermitian, herm(a^H b01 b + b^H b01 a) = herm(2 a^H b01 b),
    # eliminating ops.mm(b01, a) (5 N^3 GEMMs instead of 6).
    r0 = ops.mm(b00, a, c=ops.lin((2.0, ops.mm(b01, b))))
    r1 = ops.mm(b11, b)
    rhs0 = ops.lin((2.0, m0), (-1.0, r0))
    rhs1 = ops.lin((2.0, m1), (-1.0, r1))
    half = ops.mm(a_dag, rhs0) if a_dag is not None else ops.mm(a, rhs0, ta="C")
    return ops.herm(ops.mm(b_dag, rhs1, c=half) if b_dag is not None else ops.mm(b, rhs1, ta="C", c=half))


_FACE = P(None, "x", "y")
_ROW_X = P(None, "x", None)
_REP = P()


def _outer_conj(left, right):
    """Batched outer product ``left @ right^H`` for ``(b, m, k)`` and ``(b, n, k)``."""
    return jnp.matmul(left, jnp.conj(jnp.swapaxes(right, 1, 2)))


def _assemble_sym_low_rank_pull(
    s_r, s_c, a_r, a_c, b_r, b_c, g_mat, coeff, *, is_shift: bool,
) -> tuple:
    """Assemble ``pull(ops, S G S^H, (A, B), ...)`` for Hermitian ``G`` via fused rank-<=3r outer products."""
    c = coeff[:, None, None] if jnp.ndim(coeff) == 1 else coeff
    s_g, a_g, b_g = jnp.matmul(s_r, g_mat), jnp.matmul(a_r, g_mat), jnp.matmul(b_r, g_mat)
    if is_shift:
        p0 = _outer_conj(
            jnp.concatenate([a_g, s_g - c * a_g], axis=2),
            jnp.concatenate([s_c, a_c], axis=2),
        )
        p1 = _outer_conj(
            jnp.concatenate([b_g, s_g - c * a_g, -(a_g + c * b_g)], axis=2),
            jnp.concatenate([s_c, b_c, a_c], axis=2),
        )
        p2 = -_outer_conj(
            jnp.concatenate([a_g + c * b_g, b_g], axis=2),
            jnp.concatenate([b_c, a_c], axis=2),
        )
        p3 = -_outer_conj(b_g, b_c)
        return (p0, p1, p2, p3)
    p0 = _outer_conj(
        jnp.concatenate([a_g, s_g - c * b_g], axis=2),
        jnp.concatenate([s_c - c * b_c, a_c], axis=2),
    )
    p1 = _outer_conj(
        jnp.concatenate([b_g, s_g - c * b_g, -a_g], axis=2),
        jnp.concatenate([s_c, b_c, a_c], axis=2),
    )
    p2 = -_outer_conj(
        jnp.concatenate([a_g, b_g], axis=2),
        jnp.concatenate([b_c, a_c], axis=2),
    )
    p3 = -_outer_conj(b_g, b_c)
    p_static = (-c) * _outer_conj(a_g, a_c)
    return (p0, p1, p2, p3, p_static)


@lru_cache(maxsize=16)
def _pull_low_rank_program(mesh, is_shift: bool, s_sharded_x: bool):
    """Distributed 2D ``FACE`` low-rank :func:`pull` for ``W = alpha * S G S^H`` in ``O(r N^2 / P)``."""
    from lxkit import ordered_psum, to_transpose_partner
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    square = px == py
    n_out = 4 if is_shift else 5
    in_specs = (_FACE, _FACE, _ROW_X if s_sharded_x else _REP, _REP, _REP, _REP)
    out_specs = (_FACE,) * n_out
    out_sh = (NamedSharding(mesh, _FACE),) * n_out

    def _pull_low_rank_local(a, b, s_in, g_in, coeff, alpha):
        dtype = jnp.result_type(a.dtype, b.dtype, s_in.dtype, g_in.dtype)
        a_c, b_c, s_cast = a.astype(dtype), b.astype(dtype), s_in.astype(dtype)
        m_loc, n_loc, r = int(a.shape[1]), int(a.shape[2]), int(s_in.shape[2])
        a_scale = alpha[:, None, None] if jnp.ndim(alpha) == 1 else alpha
        g_herm = (0.5 * a_scale * (g_in + jnp.conj(jnp.swapaxes(g_in, 1, 2)))).astype(dtype)
        if s_sharded_x:
            s_r = s_cast
            if square:
                s_c = to_transpose_partner(s_r, px)
            else:
                s_full = jnp.moveaxis(lax.all_gather(jnp.moveaxis(s_r, 1, 0), "x", axis=0, tiled=True), 0, 1)
                s_c = lax.dynamic_slice_in_dim(s_full, lax.axis_index("y") * n_loc, n_loc, axis=1)
        else:
            s_r = lax.dynamic_slice_in_dim(s_cast, lax.axis_index("x") * m_loc, m_loc, axis=1)
            s_c = lax.dynamic_slice_in_dim(s_cast, lax.axis_index("y") * n_loc, n_loc, axis=1)
        ab_r = ordered_psum(
            jnp.concatenate([jnp.matmul(a_c, s_c), jnp.matmul(b_c, s_c)], axis=2), "y",
        )
        if square:
            ab_c = to_transpose_partner(ab_r, px)
        else:
            ab_full = jnp.moveaxis(lax.all_gather(jnp.moveaxis(ab_r, 1, 0), "x", axis=0, tiled=True), 0, 1)
            ab_c = lax.dynamic_slice_in_dim(ab_full, lax.axis_index("y") * n_loc, n_loc, axis=1)
        return _assemble_sym_low_rank_pull(
            s_r, s_c, ab_r[:, :, :r], ab_c[:, :, :r], ab_r[:, :, r:], ab_c[:, :, r:],
            g_herm, coeff, is_shift=is_shift,
        )

    return jax.jit(
        shard_map(_pull_low_rank_local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
        out_shardings=out_sh,
    )


def pull_low_rank(ops: DenseOps, s, g, t, nu2=0.0, *, shift=None, alpha=1.0) -> list:
    """``pull(ops, alpha * s @ herm(g) @ s^H, t, nu2, shift=shift)`` in ``O(r N^2)`` time and memory.

    ``s`` has global shape ``(b, n, r)`` (local/replicated ``P()`` or row-sharded
    ``P(None, 'x', None)`` when ``t = (a, b)`` are 2D ``P(None, 'x', 'y')`` faces); ``g``
    has shape ``(b, r, r)`` (Hermitian core); ``alpha`` is a real scalar or ``(b,)`` vector.
    On square meshes exchanges only ``(b, m_loc, r)`` / ``(b, m_loc, 2r)`` via
    ``to_transpose_partner`` with zero ``all_gather`` and zero ``N^3`` GEMMs.
    """
    del ops
    a, b = t
    is_shift = shift is not None
    coeff = shift if is_shift else nu2
    sh = None if isinstance(a, jax.core.Tracer) else getattr(a, "sharding", None)
    if isinstance(sh, NamedSharding) and sh.spec == _FACE:
        from lxkit import device_put_process_local, device_put_process_local_cached
        mesh = sh.mesh
        rep = NamedSharding(mesh, _REP)

        def _prep_s(x):
            x_sh = None if isinstance(x, jax.core.Tracer) else getattr(x, "sharding", None)
            if isinstance(x_sh, NamedSharding) and x_sh.mesh == mesh:
                if x_sh.spec == _ROW_X:
                    return x, True
                if x_sh.spec == _REP:
                    return x, False
            return device_put_process_local(np.asarray(x), rep), False

        def _prep_rep(val, *, to_f64: bool = False):
            if isinstance(val, jax.Array):
                v_sh = getattr(val, "sharding", None)
                arr = (
                    val
                    if isinstance(v_sh, NamedSharding) and v_sh.mesh == mesh and v_sh.spec == _REP
                    else device_put_process_local(val, rep)
                )
                return arr.astype(jnp.float64) if (to_f64 and arr.dtype != jnp.float64) else arr
            arr_np = np.asarray(val, dtype=np.float64) if to_f64 else np.asarray(val)
            return device_put_process_local_cached(arr_np, rep) if to_f64 else device_put_process_local(arr_np, rep)

        s_dev, s_x = _prep_s(s)
        return list(_pull_low_rank_program(mesh, is_shift, s_x)(
            a, b, s_dev, _prep_rep(g), _prep_rep(coeff, to_f64=True), _prep_rep(alpha, to_f64=True),
        ))

    dtype = jnp.result_type(a.dtype, b.dtype, s.dtype, g.dtype)
    a_c, b_c, s_c = a.astype(dtype), b.astype(dtype), s.astype(dtype)
    a_scale = alpha[:, None, None] if jnp.ndim(alpha) == 1 else alpha
    g_herm = (0.5 * a_scale * (g + jnp.conj(jnp.swapaxes(g, 1, 2)))).astype(dtype)
    a_s, b_s = jnp.matmul(a_c, s_c), jnp.matmul(b_c, s_c)
    return list(_assemble_sym_low_rank_pull(
        s_c, s_c, a_s, a_s, b_s, b_s, g_herm, coeff, is_shift=is_shift,
    ))


def pull(ops: DenseOps, w, t, nu2=0.0, *, shift=None, t_dag=None, symmetrize: bool = True) -> list:
    """``[p0, p1, p2, p3, p_static]`` with ``Tr[w dF] = sum_k Tr[p_k dm_k] + Tr[p_static dstatic]``.

    With ``shift`` (the shifted resolvent ``B = x + shift``), returns ``[p0, p1, p2, p3]``.
    When ``symmetrize=False``, omits all five ``ops.herm(...)`` calls so linear frequency sums
    can apply ``ops.herm`` once in :func:`gw.forces.matrices.closing_stage` or at the end of
    :func:`stationary_moments`.
    """
    a, b = t
    a_dag, b_dag = (None, None) if t_dag is None else t_dag
    w_a = ops.mm(a, w)
    aa_raw = ops.mm(w_a, a_dag) if a_dag is not None else ops.mm(w_a, a, tb="C")
    ba_raw = ops.mm(w_a, b_dag) if b_dag is not None else ops.mm(w_a, b, tb="C")
    if symmetrize:
        aa = ops.herm(aa_raw)
        ba = ops.herm(ba_raw)
        wa_use = ops.herm(w_a)
    else:
        aa, ba, wa_use = aa_raw, ba_raw, w_a
    del aa_raw, ba_raw
    p0 = (ops.lin((2.0, wa_use), (-shift, aa)) if shift is not None
          else ops.lin((2.0, wa_use), (-2.0 * nu2, ba)))
    del w_a, wa_use
    w_b = ops.mm(b, w)
    bb_raw = ops.mm(w_b, b_dag) if b_dag is not None else ops.mm(w_b, b, tb="C")
    if symmetrize:
        bb = ops.herm(bb_raw)
        wb_use = ops.herm(w_b)
    else:
        bb, wb_use = bb_raw, w_b
    del bb_raw
    if shift is not None:
        p1 = ops.lin((2.0, wb_use), (-1.0, aa), (-2.0 * shift, ba))
        del w_b, wb_use
        return [p0, p1, ops.lin((-2.0, ba), (-shift, bb)), ops.lin((-1.0, bb))]
    p1 = ops.lin((2.0, wb_use), (-1.0, aa), (-nu2, bb))
    del w_b, wb_use
    return [p0, p1, ops.lin((-2.0, ba)), ops.lin((-1.0, bb)), ops.lin((-nu2, aa))]


def dynamic_sum(ops: DenseOps, moments, static, nu: float, *, assume_hermitian: bool = False):
    """The same for ``int dmu(x) x / (x^2 + nu^2)``; ``static`` is :func:`shifted_sum` at 0.

    ``x / (x^2 + nu^2) = 1 / (x + nu^2 / x)`` is a resolvent of a positive operator.  Its
    matrix between ``1`` and ``x`` needs one moment more, ``int dmu / x``, and with
    ``static`` for it the value is exactly ``Re A(i nu)`` of the two-point quadrature
    behind :func:`shifted_sum`.  So everything stays Hermitian, and real where the
    moments are real.
    """
    m0, m1, m2, m3 = moments
    x = float(nu) ** 2
    return _ritz_value(
        ops, ops.lin((1.0, m1), (x, static)), ops.lin((1.0, m2), (x, m0)),
        ops.lin((1.0, m3), (x, m1)), m0, m1, assume_hermitian=assume_hermitian)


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
    if ops.cho_solve_fwd is not None or (ops.cho_factor is not None and ops.tri_solve is not None):
        x1 = cho_solve_fwd(ops, ops.lift(m1, FLOOR), m2, return_factor=False, assume_hermitian=True)
        rest = ops.herm(ops.mm(x1, x1, ta="C", c=ops.lin((1.0, m3)), alpha=-1.0))
        del x1
    else:
        rest = ops.herm(ops.mm(m2, ops.mm(_definite(ops, (1.0, m1)), m2), c=ops.lin((1.0, m3)),
                               alpha=-1.0))

    def raised(repair):
        c, a = repair[0], repair[1]
        lhs = ops.lift(ops.lin((1.0, rest), (c, m3)), FLOOR)
        rhs = ops.lin((c, m3))
        z = _ops_cho_solve(ops, lhs, rhs, assume_hermitian=True)
        del lhs, rhs
        if ops.all_finite is not None and not isinstance(z, jax.core.Tracer):
            if not bool(np.any(np.asarray(ops.all_finite(z)))):
                return z
        z = ops.mm(z, z)
        z = ops.mm(z, z)
        m3z = ops.mm(m3, z)
        out = ops.herm(ops.mm(m3z, z, alpha=a * c, c=ops.lin((1.0, m3))))
        del m3z, z
        return out
    return ops.first_sound(raised, _REPAIRS, m3, 30.0)


#: ``(room above U in units of M_1, lower support edge e_0)`` tried in turn by
#: :func:`confine_zeroth`.  Exact measures on ``x >= 1`` succeed on ``(0.0, 1.0)``; noisy
#: moments where ``U < L`` or smearing tails slightly below edge 1 fall through cleanly
#: to the relaxed edge bounds without producing an unconditional NaN.
_CLIP_ROOMS = ((0.0, 1.0), (0.02, 1.0), (0.10, 0.9), (0.50, 0.5))


def _clip_unit(ops: DenseOps, e):
    """Monotone spectral clip ``clip_{[-1, 1]}(E)`` via ``ops.eigh`` or bounded-``c`` QDWH."""
    if ops.eigh is not None:
        return _eigh_spectral_map(ops, e, lambda w: jnp.clip(w, -1.0, 1.0))
    return _qdwh_clip_interval(ops, e, lo_ok=False, hi_ok=False, lo_bound=-1.0)


def confine_zeroth(ops: DenseOps, moments):
    """``M_0`` moved into the interval ``L <= M_0 <= U`` that ``M_1..M_3`` and the edge allow.

    Truncated Stieltjes problem in matrix form for support ``x >= e_0``::

        L = M_1 M_2^-1 M_1
        U = (M_1 - (M_2 - e_0 M_1) (M_3 - e_0 M_2)^-1 (M_2 - e_0 M_1)) / e_0 + room M_1

    Tests a direct Sylvester HPD certificate ``L <= M_0 <= U`` before whitening ``W = U - L``
    (traceable ``lax.cond`` on local whole matrices; direct zero-inverse ``hpd_check`` and
    1-sided QDWH fallback on distributed 2D faces).
    """
    m0, m1, m2, m3 = moments
    if ops.cho_solve_fwd is not None or (ops.cho_factor is not None and ops.tri_solve is not None):
        x2 = cho_solve_fwd(ops, ops.lift(m2, FLOOR), m1, return_factor=False, assume_hermitian=True)
        low = ops.herm(ops.mm(x2, x2, ta="C"))
        del x2
    else:
        low = ops.herm(ops.mm(m1, ops.mm(_definite(ops, (1.0, m2)), m1)))
    m0_scale = norm_bound(ops, m0)
    eps_m = jnp.maximum(5.0e-13 * m0_scale, 1.0e-30)
    last_top: list[tuple[float, object]] = []

    def _whiten_and_clip(m0_in, low_in, up_in):
        width = ops.lift(ops.lin((1.0, up_in), (-1.0, low_in)), FLOOR)
        if ((ops.cho_solve_fwd is not None or ops.cho_factor is not None)
                and ops.tri_solve is not None and ops.adj is not None):
            e = ops.lin((2.0, m0_in), (-1.0, low_in), (-1.0, up_in))
            r_chol, y_e = cho_solve_fwd(ops, width, e, return_factor=True, assume_hermitian=True)
            del width, e
            if ops.all_finite is not None and not isinstance(r_chol, jax.core.Tracer):
                if not bool(np.any(np.asarray(ops.all_finite(r_chol)))):
                    _free_device(y_e)
                    return r_chol
            y_e_adj = ops.adj(y_e)
            del y_e
            e_tilde = ops.herm(ops.tri_solve(r_chol, y_e_adj, trans="N"))
            del y_e_adj
        else:
            r_chol, r_inv = ops.cholesky(width)
            del width
            if ops.all_finite is not None and not isinstance(r_chol, jax.core.Tracer):
                if not bool(np.any(np.asarray(ops.all_finite(r_chol)))):
                    _free_device(r_inv)
                    return r_chol
            e = ops.lin((2.0, m0_in), (-1.0, low_in), (-1.0, up_in))
            er = ops.mm(e, r_inv, tb="C")
            del e
            e_tilde = ops.herm(ops.mm(r_inv, er))
            del r_inv, er

        if ops.eigh is None and not isinstance(e_tilde, jax.core.Tracer):
            ok_p = bool(_ops_hpd_ok(ops, ops.lin((1.0, e_tilde), one=1.0 + 5.0e-13), assume_hermitian=True))
            ok_m = bool(_ops_hpd_ok(ops, ops.lin((-1.0, e_tilde), one=1.0 + 5.0e-13), assume_hermitian=True))
            if ok_p and ok_m:
                _free_device(e_tilde, r_chol)
                return ops.herm(m0_in)
            clipped = _qdwh_clip_interval(ops, e_tilde, lo_ok=ok_p, hi_ok=ok_m, lo_bound=-1.0)
        else:
            clipped = _clip_unit(ops, e_tilde)
        del e_tilde
        rc = ops.mm(r_chol, clipped)
        del clipped
        mid = ops.lin((0.5, low_in), (0.5, up_in))
        out = ops.herm(ops.mm(rc, r_chol, tb="C", alpha=0.5, c=mid))
        del rc, r_chol, mid
        return out

    def confined(choice):
        room, e0 = choice[0], choice[1]
        cache_key = (None if (isinstance(m0, jax.core.Tracer) or isinstance(e0, jax.core.Tracer))
                     else float(e0))
        if cache_key is not None and last_top and last_top[0][0] == cache_key:
            top = last_top[0][1]
        else:
            if cache_key is not None and last_top:
                _free_device(last_top.pop()[1])
            d = ops.lin((1.0, m2), (-e0, m1))
            if (ops.cho_solve_fwd is not None
                    or (ops.cho_factor is not None and ops.tri_solve is not None)):
                m3_shift = ops.lift(ops.lin((1.0, m3), (-e0, m2)), FLOOR)
                y3 = cho_solve_fwd(ops, m3_shift, d, return_factor=False, assume_hermitian=True)
                del m3_shift, d
                top = ops.herm(ops.lin((1.0 / e0, ops.mm(
                    y3, y3, ta="C", c=ops.lin((1.0, m1)), alpha=-1.0))))
                del y3
            else:
                top = ops.herm(ops.lin((1.0 / e0, ops.mm(
                    d, ops.mm(_definite(ops, (1.0, m3), (-e0, m2)), d),
                    c=ops.lin((1.0, m1)), alpha=-1.0))))
                del d
            if cache_key is not None and not isinstance(top, jax.core.Tracer):
                last_top.append((cache_key, top))
        up = ops.lin((1.0, top), (room, m1))
        return _bypass_if_hpd(
            ops, m0,
            (lambda: ops.lin((1.0, m0), (-1.0, low), one=eps_m),
             lambda: ops.lin((1.0, up), (-1.0, m0), one=eps_m)),
            lambda: _whiten_and_clip(m0, low, up),
            eager=not (isinstance(up, jax.core.Tracer) or isinstance(m0, jax.core.Tracer)),
        )

    try:
        return ops.first_sound(confined, _CLIP_ROOMS, m1, 2.0)
    finally:
        if last_top:
            _free_device(last_top.pop()[1])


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


def _lin_acc(ops: DenseOps, *terms):
    """In-place donating linear update for an owned accumulator when ``ops.lin`` supports it."""
    try:
        return ops.lin(*terms, donate_first=True)
    except TypeError:
        return ops.lin(*terms)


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
        del v
    u0w = _ops_col_scale(ops, u0, weight)
    wu0 = _ops_col_scale(ops, u0, w)
    # Half of every S_l; the Hermitian conjugate is added at the end.
    rhs0 = ops.lin((1.0, vectors), (-0.5, wu0))
    s0 = ops.mm(u0w, rhs0, tb="C")
    del rhs0
    u1w = _ops_col_scale(ops, u1, weight)
    rhs1 = ops.lin((1.0, vectors), (-1.0, wu0))
    del wu0
    c1 = ops.mm(u0w, u0, tb="C", alpha=-0.5)
    del u0w
    s1 = ops.mm(u1w, rhs1, tb="C", c=c1)
    del rhs1, c1
    wu1 = _ops_col_scale(ops, u1, w)
    rhs2 = ops.lin((1.0, u0), (0.5, wu1))
    del u0, wu1
    s2 = ops.mm(u1w, rhs2, tb="C", alpha=-1.0)
    del rhs2
    s3 = ops.mm(u1w, u1, tb="C", alpha=-0.5)
    del u1, u1w
    res_nodes = tuple(nodes[-len(residues):]) if residue_nodes is None else tuple(residue_nodes)
    res_trials = _match_residue_trials(ops, trials, nodes, res_nodes)
    s_list = [s0, s1, s2, s3]
    del s0, s1, s2, s3
    out = [_lin_acc(ops, (2.0, s_list.pop(0))) for _ in range(4)]
    for (t0, t1), g, d in zip(res_trials, res_nodes, residues):
        h = 0.5 * g
        dp = pull(ops, d, (t0, t1), shift=g, symmetrize=False)
        for k in range(4):
            out[k] = _lin_acc(ops, (1.0, out[k]), (h, dp.pop(0)))
    del res_trials
    return [ops.herm(x) for x in out]
