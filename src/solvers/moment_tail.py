"""Matrix algebra for a positive spectral tail known only through four moments.

Let ``dmu(x)`` be a positive Hermitian matrix measure on ``x >= edge`` and

    M_k = int x**k dmu(x),    k = 0, 1, 2, 3.

Nothing else about the measure is known.  This module turns the moments into

* :func:`ritz_value_and_vectors`, the Rayleigh-Ritz value and trial vectors of
  ``A(X) = int dmu(x) / (x + X)`` (keeps the four moments exact and never exceeds the
  true ``A(X)`` for ``X >= 0``); :func:`dynamic_value_and_vectors`, the same at an
  imaginary frequency;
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
#: The same with one more pole, for five moments.  Chosen for the smallest error of the quasiparticle energies in
#: SiC, Si, C and MgO with omitted bands from 21 to 63 eV on: 0.08 meV rms (three poles 4.2).  With few bands both
#: partners of an omitted pair reach 5 to 15 edges, where three poles are off by +5 to -28 %; four stay within 1 %.
WIDE_POLES = (1.116, 2.117, 4.442, 10.049)
WIDE_NODES = (0.0, 0.733, 2.509, 12.321)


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
    Required helpers: ``top(a)`` (``(b,)`` unitarily- and pad-invariant Rayleigh spectral
    scale ``Tr(a^2)/Tr(a)`` capped at ``||a||_F``), ``norm_bound(a)`` (``(b,)`` Frobenius
    norm ``||a||_F >= ||a||_2``), ``col_scale(a, vec)`` (``a * vec[:, None, :]``),
    ``conj_mul_add(a0, b0, a1, b1)`` (``conj(a0) * b0 + conj(a1) * b1``),
    ``tri_solve(l, b, *, trans='N'|'C')``, ``cho_solve(a, b, *, assume_hermitian=False,
    return_logdet=False)``, ``cho_solve_fwd(a, b, *, return_factor=False,
    assume_hermitian=False)``, ``hpd_check(a, *, assume_hermitian=False)``, and
    ``adj(a)`` (``a^dagger``).
    Optional helpers: ``eigh(a)``, ``all_finite(a)``, ``cho_factor(a)``, and zero-comm
    rank-local concatenation/split ``hcat``/``hsplit`` (axis 2) and ``vcat``/``vsplit``
    (axis 1).
    """

    mm: Callable
    inv: Callable
    cholesky: Callable
    lin: Callable
    lift: Callable
    herm: Callable
    first_sound: Callable
    top: Callable
    norm_bound: Callable
    col_scale: Callable
    conj_mul_add: Callable
    tri_solve: Callable
    cho_solve: Callable
    cho_solve_fwd: Callable
    hpd_check: Callable
    adj: Callable
    eigh: Callable | None = None
    all_finite: Callable | None = None
    cho_factor: Callable | None = None
    hcat: Callable | None = None
    hsplit: Callable | None = None
    vcat: Callable | None = None
    vsplit: Callable | None = None


def _dagger(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def take(a):
    """The matrix itself, or the one a caller hands over in a list: then nobody else holds it, and ``del`` frees it."""
    return a.pop() if isinstance(a, list) else a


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


def _ops_col_scale(ops: DenseOps, a, vec):
    """Scale columns of ``a`` by ``vec`` through ``ops.col_scale`` (compat helper)."""
    return ops.col_scale(a, vec)


def _local_conj_mul_add(a0, b0, a1, b1):
    return jnp.conj(a0) * b0 + jnp.conj(a1) * b1


def _local_lift(a, x):
    return a + x * _local_top(a)[:, None, None] * jnp.eye(a.shape[-1], dtype=a.dtype)


def _local_first_sound(f, values, like=None, x=1.0, *, return_index: bool = False):
    table = jnp.asarray(values)
    most = None if like is None else x * _local_top(like)

    def step(state):
        i, done, kept, picked = state
        out = f(table[i])
        leaves = jax.tree.leaves(out)
        sound = jnp.all(jnp.stack([
            jnp.all(jnp.isfinite(a), axis=tuple(range(1, a.ndim))) for a in leaves
        ]), axis=0)
        sound_ok = sound if most is None else (sound & (_local_top(leaves[0]) <= most))
        kept = jax.tree.map(
            lambda new, old: jnp.where(done.reshape((-1,) + (1,) * (new.ndim - 1)), old, new),
            out, kept,
        )
        picked = jnp.where((~done) & sound_ok, i, picked)
        return i + 1, done | sound_ok, kept, picked

    empty = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(f, table[0]))
    n_q = int(jax.tree.leaves(empty)[0].shape[0])
    done = jnp.zeros(n_q, bool)
    picked0 = jnp.full((n_q,), -1, dtype=jnp.int32)
    _, done, kept, picked = lax.while_loop(
        lambda s: ~jnp.all(s[1]) & (s[0] < len(values)), step,
        (jnp.zeros((), jnp.int32), done, empty, picked0),
    )
    kept = jax.tree.map(
        lambda a: (jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, jnp.asarray(jnp.nan, dtype=a.dtype))
                   if jnp.issubdtype(a.dtype, jnp.inexact) else a),
        kept,
    )
    return (kept, picked) if return_index else kept


def _local_hcat(a, b):
    return jnp.concatenate([a, b], axis=2)


def _local_hsplit(x):
    half = int(x.shape[2]) // 2
    return x[:, :, :half], x[:, :, half:]


def _local_vcat(a, b):
    return jnp.concatenate([a, b], axis=1)


def _local_vsplit(x):
    half = int(x.shape[1]) // 2
    return x[:, :half, :], x[:, half:, :]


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
        vcat=_local_vcat, vsplit=_local_vsplit,
    )


def _ops_cho_solve(ops: DenseOps, a, b, *, assume_hermitian: bool = False):
    if assume_hermitian:
        try:
            return ops.cho_solve(a, b, assume_hermitian=True)
        except TypeError:
            pass
    return ops.cho_solve(a, b)


def _ops_cho_factor(ops: DenseOps, a, *, assume_hermitian: bool = False):
    if ops.cho_factor is not None:
        if assume_hermitian:
            try:
                return ops.cho_factor(a, assume_hermitian=True)
            except TypeError:
                pass
        return ops.cho_factor(a)
    l_fac, l_inv = ops.cholesky(a)
    _free_device(l_inv)
    return l_fac


def cho_solve_fwd(ops: DenseOps, a, b, *, return_factor: bool = False, assume_hermitian: bool = False):
    """Cholesky + 1- or 2-RHS forward triangular solve ``L Y = B`` via ``ops``."""
    if assume_hermitian:
        try:
            return ops.cho_solve_fwd(a, b, return_factor=return_factor, assume_hermitian=True)
        except TypeError:
            pass
    return ops.cho_solve_fwd(a, b, return_factor=return_factor)


def _ops_hpd_ok(ops: DenseOps, a, *, assume_hermitian: bool = False) -> bool | None:
    """Eager host bool: True iff every matrix in ``a`` is HPD, or ``None`` if traced."""
    if isinstance(a, jax.core.Tracer):
        return None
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


#: Every matrix is lifted by this fraction of its Rayleigh spectral scale before it is
#: inverted.  It serves the directions that carry nothing at all: padding, and centroids in
#: excess of the plane waves of the Coulomb potential.  The inverses do not pivot; they fail
#: when the smallest eigenvalue is 1e-9 of the largest.  A lift ``d`` changes ``int dmu / x``
#: by at most about ``d``; silicon: 2e-7 of a tail of 1e-2 (docs/theory/band-tail.md).
FLOOR = 1.0e-6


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
    early-exit check before the final NS polish.  A one-element list hands ``a`` over: it is freed
    as soon as its scaled copy is made.
    """
    a = take(a)
    tiny = float(np.finfo(np.float64).tiny)
    s2 = ops.norm_bound(a)
    fin = jnp.isfinite(s2)
    live = (s2 > tiny) & fin
    inv_s2 = jnp.where(fin, jnp.where(live, 1.0 / jnp.where(live, s2, 1.0), 0.0), jnp.nan)
    u = ops.herm(ops.lin((inv_s2, a)))
    del a
    if not isinstance(u, jax.core.Tracer) and bool(np.all(np.asarray(fin))) and not bool(np.any(np.asarray(live))):
        return u
    u2 = ops.herm(ops.mm(u, u))
    r2 = ops.norm_bound(u2)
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
        if idx + 1 < n_steps and ck <= 3.05:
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
    out = ops.herm(ops.mm(ops.col_scale(v, mapped), v, tb="C"))
    return jnp.where(finite[:, None, None], out, jnp.nan)


def _bypass_if_hpd(ops: DenseOps, x, check_fns, fallback, *, eager: bool = True):
    """Return ``ops.herm(x)`` if all HPD checks pass, else ``fallback()``."""
    if ops.eigh is not None:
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
        sm = _polar_sign(ops, [ops.lin((1.0, x), one=-1.0)])
        qmid = ops.lin((-0.5, sm), one=0.5)
        qdiff = ops.lin((0.5, sm), one=0.5)
        del sm
    elif hi_ok:
        if a == 0.0:
            sp = _polar_sign(ops, x)
        else:
            sp = _polar_sign(ops, [ops.lin((1.0, x), one=-a)])
        qmid = ops.lin((0.5, sp), one=0.5)
        qdiff = None if a == 0.0 else ops.lin((-0.5 * a, sp), one=0.5 * a)
        del sp
    else:
        if a == 0.0:
            sp = _polar_sign(ops, x)
        else:
            sp = _polar_sign(ops, [ops.lin((1.0, x), one=-a)])
        sm = _polar_sign(ops, [ops.lin((1.0, x), one=-1.0)])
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
        alpha = ops.norm_bound(a)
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


def cap_psd(ops: DenseOps, bound, target):
    """Project Hermitian ``target`` into ``0 <= out <= bound`` for PSD ``bound``.

    Tests a fast two-Cholesky passivity/monotonicity certificate before whitening (traceable
    ``lax.cond`` on local whole matrices; direct zero-inverse ``hpd_check`` on distributed 2D
    faces, with 1-sided QDWH fallback whenever only one bound is violated).  Guarantees
    ``0 <= out <= bound`` even when ``bound`` and ``target`` do not commute.
    """
    alpha = ops.norm_bound(bound)
    # Keep pre-whitening bypass tolerance strictly below 1e-12 passivity margin and >= 10x below
    # common_pole_samples's 1e-11 lift while absorbing O(1e-13) float64 nullspace noise at large N.
    eps = jnp.maximum(5.0e-13 * jnp.minimum(alpha, 1.0), 1.0e-30)
    eager = not (isinstance(bound, jax.core.Tracer) or isinstance(target, jax.core.Tracer))

    def _fallback():
        t_scale = ops.norm_bound(target)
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


def _schur_cholesky(ops: DenseOps, blocks: list, g0, g1, *, need_value: bool, need_vectors: bool,
                    assume_hermitian: bool = False, return_factors: bool = False):
    """Cholesky-Schur elimination for Hermitian ``K = [[k11, k12], [k12, k22]]`` (zero inverses).

    ``blocks`` = ``[k11, k12, k22]`` are used up.

    Factors ``L_22 L_22^H = lift(k22)`` and ``L_s L_s^H = lift(k11 - U_12^H U_12)`` with
    ``U_12 = L_22^-1 k12``, ``U_g1 = L_22^-1 g1``, ``v_r = L_s^-1 (g0 - U_12^H U_g1)``.
    Value-only skips both backward triangular solves; vector-only skips the value Grams.
    When ``assume_hermitian=True``, callers guarantee ``k22`` is already strictly Hermitian
    (skipping the entry ``hermitian_part`` on ``k22_lifted``); ``schur_l`` is always strictly
    Hermitian because it passes through ``ops.herm(schur)`` locally.  When ``return_factors=True``,
    appends the 3-tuple ``(l22, u12, ls)`` (or ``(r22, u12, schur_inv)`` when ``ops.tri_solve``
    is ``None``) for zero-factorization adjoint solves via :func:`schur_cholesky_solve`.
    """
    k11, k12, k22 = blocks
    blocks.clear()
    if not need_value and not need_vectors and not return_factors:
        return None, None

    k22_lifted = ops.lift(k22, FLOOR)
    del k22
    if ops.tri_solve is None:
        l22_unused, r22 = ops.cholesky(k22_lifted)
        _free_device(k22_lifted, l22_unused)
        u12 = ops.mm(r22, k12)
        del k12
        if not need_value and not need_vectors:
            schur = ops.mm(u12, u12, ta="C", c=ops.lin((1.0, k11)), alpha=-1.0)
            del k11
            schur_l = ops.lift(ops.herm(schur), FLOOR)
            _free_device(schur)
            schur_inv = ops.inv(schur_l)
            _free_device(schur_l)
            return None, None, (r22, u12, schur_inv)
        ug1 = ops.mm(r22, g1)
        r = ops.mm(u12, ug1, ta="C", c=ops.lin((1.0, g0)), alpha=-1.0)
        schur = ops.mm(u12, u12, ta="C", c=ops.lin((1.0, k11)), alpha=-1.0)
        del k11
        schur_l = ops.lift(ops.herm(schur), FLOOR)
        _free_device(schur)
        schur_inv = ops.inv(schur_l)
        _free_device(schur_l)
        t0 = ops.mm(schur_inv, r)
        val = None
        if need_value:
            g_ug1 = ops.mm(ug1, ug1, ta="C")
            val = ops.herm(ops.mm(r, t0, ta="C", c=g_ug1))
            _free_device(g_ug1)
        _free_device(r)
        vecs = None
        if need_vectors:
            rhs_t1 = ops.mm(u12, t0, c=ug1, alpha=-1.0)
            _free_if_distinct(rhs_t1, ug1)
            t1 = ops.mm(r22, rhs_t1, ta="C")
            _free_device(rhs_t1)
            vecs = (t0, t1)
        else:
            _free_device(t0, ug1)
        if return_factors:
            return val, vecs, (r22, u12, schur_inv)
        _free_device(r22, u12, schur_inv)
        return val, vecs

    if not need_value and not need_vectors:
        l22, u12 = cho_solve_fwd(
            ops, k22_lifted, k12, return_factor=True, assume_hermitian=assume_hermitian)
        _free_device(k22_lifted)
        del k12
        schur = ops.mm(u12, u12, ta="C", c=ops.lin((1.0, k11)), alpha=-1.0)
        del k11
        schur_h = ops.herm(schur)
        _free_if_distinct(schur_h, schur)
        schur_l = ops.lift(schur_h, FLOOR)
        _free_if_distinct(schur_l, schur_h)
        ls = _ops_cho_factor(ops, schur_l, assume_hermitian=True)
        _free_device(schur_l)
        return None, None, (l22, u12, ls)

    if need_vectors or return_factors:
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
        if return_factors:
            ls, vr = cho_solve_fwd(ops, schur_l, r, return_factor=True, assume_hermitian=True)
            _free_device(schur_l, r)
            t0 = ops.tri_solve(ls, vr, trans="C")
            _free_device(vr)
            rhs_t1 = ops.mm(u12, t0, c=ug1, alpha=-1.0)
            _free_if_distinct(rhs_t1, ug1)
            t1 = ops.tri_solve(l22, rhs_t1, trans="C")
            _free_device(rhs_t1)
            return None, (t0, t1), (l22, u12, ls)
        t0 = _ops_cho_solve(ops, schur_l, r, assume_hermitian=True)
        del schur_l, r
        rhs_t1 = ops.mm(u12, t0, c=ug1, alpha=-1.0)
        del u12, ug1
        t1 = ops.tri_solve(l22, rhs_t1, trans="C")
        del l22, rhs_t1
        return None, (t0, t1)

    if not need_vectors:
        if return_factors:
            ls, vr = cho_solve_fwd(ops, schur_l, r, return_factor=True, assume_hermitian=True)
            _free_device(schur_l, r)
            g_ug1 = ops.mm(ug1, ug1, ta="C")
            _free_device(ug1)
            val = ops.herm(ops.mm(vr, vr, ta="C", c=g_ug1))
            _free_device(vr, g_ug1)
            return val, None, (l22, u12, ls)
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
    del vr
    rhs_t1 = ops.mm(u12, t0, c=ug1, alpha=-1.0)
    del ug1
    t1 = ops.tri_solve(l22, rhs_t1, trans="C")
    del rhs_t1
    if return_factors:
        return val, (t0, t1), (l22, u12, ls)
    del l22, u12, ls
    return val, (t0, t1)


def schur_cholesky_factor(ops: DenseOps, blocks, *, assume_hermitian: bool = False):
    """Factor Hermitian ``K_hat = [[k11, k12], [k12, k22]]`` into ``(l22, u12, ls)`` without solving an RHS."""
    return _schur_cholesky(
        ops, list(blocks), None, None, need_value=False, need_vectors=False,
        assume_hermitian=assume_hermitian, return_factors=True,
    )[2]


def schur_cholesky_solve(ops: DenseOps, factors, rhs0, rhs1) -> tuple:
    """Solve ``K_hat (g0_bar; g1_bar) = (rhs0; rhs1)`` reusing factors from :func:`_schur_cholesky`.

    Zero extra Cholesky factorizations (4 TRSMs + 2 GEMMs on standard ``DenseOps``;
    uses ``(r22, u12, schur_inv)`` when ``ops.tri_solve`` is ``None``).
    """
    if ops.tri_solve is None:
        r22, u12, schur_inv = factors
        y1 = ops.mm(r22, rhs1)
        rhs0_copy = ops.lin((1.0, rhs0))
        r_bar = ops.mm(u12, y1, ta="C", c=rhs0_copy, alpha=-1.0)
        if rhs0_copy is not rhs0:
            _free_if_distinct(r_bar, rhs0_copy)
        g0_bar = ops.mm(schur_inv, r_bar)
        _free_device(r_bar)
        rhs_g1 = ops.mm(u12, g0_bar, c=y1, alpha=-1.0)
        _free_if_distinct(rhs_g1, y1)
        g1_bar = ops.mm(r22, rhs_g1, ta="C")
        _free_device(rhs_g1)
        return g0_bar, g1_bar
    l22, u12, ls = factors
    y1 = ops.tri_solve(l22, rhs1, trans="N")
    rhs0_copy = ops.lin((1.0, rhs0))
    r_bar = ops.mm(u12, y1, ta="C", c=rhs0_copy, alpha=-1.0)
    if rhs0_copy is not rhs0:
        _free_if_distinct(r_bar, rhs0_copy)
    z0 = ops.tri_solve(ls, r_bar, trans="N")
    _free_device(r_bar)
    g0_bar = ops.tri_solve(ls, z0, trans="C")
    _free_device(z0)
    rhs_g1 = ops.mm(u12, g0_bar, c=y1, alpha=-1.0)
    _free_if_distinct(rhs_g1, y1)
    g1_bar = ops.tri_solve(l22, rhs_g1, trans="C")
    _free_device(rhs_g1)
    return g0_bar, g1_bar


def _ritz_value_and_vectors(ops: DenseOps, blocks: list, g0, g1, *, assume_hermitian: bool = False,
                            return_factors: bool = False):
    """``(value, (T_0, T_1)[, factors])`` from a single Cholesky-Schur reduction (zero explicit inverses)."""
    return _schur_cholesky(
        ops, blocks, g0, g1, need_value=True, need_vectors=True,
        assume_hermitian=assume_hermitian, return_factors=return_factors,
    )


def ritz_vectors(ops: DenseOps, moments, shift: float, *, assume_hermitian: bool = False,
                 return_factors: bool = False):
    """``(T_0, T_1)``: the Rayleigh-Ritz solution ``u = v T_0 + x v T_1`` of ``(x + shift) u = v``.

    With ``K_pq = M_{p+q+1} + shift * M_{p+q}`` it solves ``K (T_0; T_1) = (M_0; M_1)``
    (block notation; all blocks are Hermitian), ``shift >= 0``.
    """
    m0, m1, m2, m3 = moments
    x = float(shift)
    res = _schur_cholesky(
        ops, [ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
              ops.lin((1.0, m3), (x, m2))], m0, m1, need_value=False, need_vectors=True,
        assume_hermitian=assume_hermitian, return_factors=return_factors,
    )
    return (res[1], res[2]) if return_factors else res[1]


def ritz_value_and_vectors(ops: DenseOps, moments, shift: float = 0.0, *, assume_hermitian: bool = False,
                           return_factors: bool = False):
    """``(A(shift), (T_0, T_1)[, factors])`` for ``int dmu(x) / (x + shift)`` with zero extra factorizations."""
    m0, m1, m2, m3 = moments
    x = float(shift)
    return _ritz_value_and_vectors(
        ops, [ops.lin((1.0, m1), (x, m0)), ops.lin((1.0, m2), (x, m1)),
              ops.lin((1.0, m3), (x, m2))], m0, m1, assume_hermitian=assume_hermitian,
        return_factors=return_factors)


def dynamic_value_and_vectors(ops: DenseOps, moments, static, nu: float, *, need_value: bool = True,
                              consume: bool = False, assume_hermitian: bool = False,
                              return_factors: bool = False):
    """``(Re A(i nu), (T_0, T_1)[, factors])`` for ``int dmu(x) x / (x^2 + nu^2)`` with zero extra factorizations.

    Without ``need_value`` the value is None and its two matrix products are saved.  With ``consume`` the
    list ``moments`` is emptied, and ``static`` may be handed over in a list (:func:`take`).
    """
    (m0, m1, m2, m3), static = moments, take(static)
    if consume:
        moments.clear()
    x = nu * nu
    blocks = [ops.lin((1.0, m1), (x, static)), ops.lin((1.0, m2), (x, m0)), ops.lin((1.0, m3), (x, m1))]
    del m2, m3, static
    return _schur_cholesky(
        ops, blocks, m0, m1, need_value=need_value, need_vectors=True,
        assume_hermitian=assume_hermitian, return_factors=return_factors)


#: Minimum free room floor (6 GiB) and per-matrix multipliers for packed ``panel_matmul``:
#: 6 * M_eff for single-output ``functional``/``pull``, 14 * M_eff for 2x2-packed ``pull_dual``
#: (``[a; b] @ [w1 | w2]`` holds ~12 * M_eff live across inputs, 4x output, and splits).
_PACK_MM_MIN_ROOM_BYTES = 6 << 30
_PACK_MM_MIN_MATRICES = 6.0
_PACK_MM_DUAL_MIN_MATRICES = 14.0


def _can_pack_mm(
    ops: DenseOps, sample, *, pack_mm: bool | float | int | None = None,
    need_vcat: bool = True, need_hcat: bool = False,
    min_matrices: float = _PACK_MM_MIN_MATRICES,
) -> bool:
    """Budget-gated permission for rank-local packed ``panel_matmul`` (zero cross-rank resharding).

    ``pack_mm`` accepts:
    * ``bool``: explicit override (``True`` forces packing on, ``False`` off);
    * numeric (``float``/``int``, non-bool): cached per-rank free room in bytes, checked against
      ``max(min_matrices * m_eff, _PACK_MM_MIN_ROOM_BYTES)`` so 1x2 (``6 * m_eff``) and 2x2
      (``14 * m_eff``) guards are each strictly enforced without re-querying the allocator;
    * ``None``: query :func:`lxkit.memory.room_or_none` live.
    """
    if need_vcat and (ops.vcat is None or ops.vsplit is None):
        return False
    if need_hcat and (ops.hcat is None or ops.hsplit is None):
        return False
    if isinstance(sample, jax.core.Tracer):
        return False
    if sample.ndim != 3 or int(sample.shape[1]) == 0 or int(sample.shape[2]) == 0:
        return False
    if isinstance(pack_mm, bool):
        return pack_mm
    if pack_mm is not None:
        room = float(pack_mm)
    else:
        from lxkit import memory

        room = memory.room_or_none(bucketed=True)
        if room is None:
            return False
    sh = getattr(sample, "sharding", None)
    ranks = int(sh.mesh.size) if isinstance(sh, NamedSharding) else 1
    m_eff = float(sample.nbytes) / max(1, ranks)
    return float(room) >= max(float(min_matrices) * m_eff, float(_PACK_MM_MIN_ROOM_BYTES))


def functional(ops: DenseOps, m, t, nu2=0.0, static=None, *, t_dag=None, pack_mm: bool | None = None,
               return_residual: bool = False):
    """``F[m; t]`` at ``nu^2`` (over the edge squared); ``static`` is ``F[m; t_0]`` at ``nu = 0``.

    When ``return_residual=True``, returns ``(F, (r0, r1))`` with ``r = g(m) - B(m, static; nu2) t``
    using only 1 extra GEMM (``b01 @ a``).
    """
    (m0, m1, m2, m3), (a, b) = m[:4], t
    a_dag, b_dag = (None, None) if t_dag is None else t_dag
    own_b = static is not None
    b00 = ops.lin((1.0, m1), (nu2, static)) if own_b else m1
    b01 = ops.lin((1.0, m2), (nu2, m0)) if own_b else m2
    b11 = ops.lin((1.0, m3), (nu2, m1)) if own_b else m3
    if return_residual:
        b00_a = ops.mm(b00, a)
        if own_b:
            _free_device(b00)
        b11_b = ops.mm(b11, b)
        if own_b:
            _free_device(b11)
        if (
            _can_pack_mm(ops, a, pack_mm=pack_mm, need_vcat=False, need_hcat=True)
            and a.shape == b.shape
            and a.dtype == b.dtype == b01.dtype
        ):
            ab = ops.hcat(a, b)
            b01_ab = ops.mm(b01, ab)
            _free_device(ab)
            if own_b:
                _free_device(b01)
            b01_a, b01_b = ops.hsplit(b01_ab)
            _free_device(b01_ab)
        else:
            b01_a = ops.mm(b01, a)
            b01_b = ops.mm(b01, b)
            if own_b:
                _free_device(b01)
        r0 = _lin_acc(ops, (-1.0, b00_a), (-1.0, b01_b), (1.0, m0))
        _free_if_distinct(r0, b00_a)
        _free_device(b01_b)
        r1 = _lin_acc(ops, (-1.0, b11_b), (-1.0, b01_a), (1.0, m1))
        _free_if_distinct(r1, b11_b)
        _free_device(b01_a)
        rhs0 = ops.lin((1.0, m0), (1.0, r0))
        rhs1 = ops.lin((1.0, m1), (1.0, r1))
        half = ops.mm(a_dag, rhs0) if a_dag is not None else ops.mm(a, rhs0, ta="C")
        _free_device(rhs0)
        raw = ops.mm(b_dag, rhs1, c=half) if b_dag is not None else ops.mm(b, rhs1, ta="C", c=half)
        _free_device(rhs1)
        out = ops.herm(raw)
        if out is not raw:
            _free_device(raw)
        return out, (r0, r1)
    # Since b01 is Hermitian, herm(a^H b01 b + b^H b01 a) = herm(2 a^H b01 b),
    # eliminating ops.mm(b01, a) (5 N^3 GEMMs instead of 6, or 4 with packed [b01; b11] @ b).
    if (
        _can_pack_mm(ops, b, pack_mm=pack_mm, need_vcat=True, need_hcat=False)
        and b01.shape == b11.shape
        and b01.dtype == b11.dtype == b.dtype
    ):
        b01_b11 = ops.vcat(b01, b11)
        if own_b:
            _free_device(b01, b11)
        prod_b = ops.mm(b01_b11, b)
        _free_device(b01_b11)
        b01_b, r1 = ops.vsplit(prod_b)
        _free_device(prod_b)
        two_b01_b = _lin_acc(ops, (2.0, b01_b))
        r0 = ops.mm(b00, a, c=two_b01_b)
        if own_b:
            _free_device(b00)
    else:
        b01_b = ops.mm(b01, b)
        if own_b:
            _free_device(b01)
        two_b01_b = _lin_acc(ops, (2.0, b01_b))
        r0 = ops.mm(b00, a, c=two_b01_b)
        if own_b:
            _free_device(b00)
        r1 = ops.mm(b11, b)
        if own_b:
            _free_device(b11)
    rhs0 = _lin_acc(ops, (-1.0, r0), (2.0, m0))
    rhs1 = _lin_acc(ops, (-1.0, r1), (2.0, m1))
    half = ops.mm(a_dag, rhs0) if a_dag is not None else ops.mm(a, rhs0, ta="C")
    _free_device(rhs0)
    raw = ops.mm(b_dag, rhs1, c=half) if b_dag is not None else ops.mm(b, rhs1, ta="C", c=half)
    _free_device(rhs1)
    out = ops.herm(raw)
    if out is not raw:
        _free_device(raw)
    return out


def residual(ops: DenseOps, m, t, nu2=0.0, static=None, *, pack_mm: bool | None = None) -> tuple:
    """Residual ``(r0, r1) = g(m) - B(m, static; nu2) t`` without evaluating ``F``."""
    (m0, m1, m2, m3), (a, b) = m[:4], t
    own_b = static is not None
    b00 = ops.lin((1.0, m1), (nu2, static)) if own_b else m1
    b01 = ops.lin((1.0, m2), (nu2, m0)) if own_b else m2
    b11 = ops.lin((1.0, m3), (nu2, m1)) if own_b else m3
    b00_a = ops.mm(b00, a)
    if own_b:
        _free_device(b00)
    b11_b = ops.mm(b11, b)
    if own_b:
        _free_device(b11)
    if (
        _can_pack_mm(ops, a, pack_mm=pack_mm, need_vcat=False, need_hcat=True)
        and a.shape == b.shape
        and a.dtype == b.dtype == b01.dtype
    ):
        ab = ops.hcat(a, b)
        b01_ab = ops.mm(b01, ab)
        _free_device(ab)
        if own_b:
            _free_device(b01)
        b01_a, b01_b = ops.hsplit(b01_ab)
        _free_device(b01_ab)
    else:
        b01_a = ops.mm(b01, a)
        b01_b = ops.mm(b01, b)
        if own_b:
            _free_device(b01)
    r0 = _lin_acc(ops, (-1.0, b00_a), (-1.0, b01_b), (1.0, m0))
    _free_if_distinct(r0, b00_a)
    _free_device(b01_b)
    r1 = _lin_acc(ops, (-1.0, b11_b), (-1.0, b01_a), (1.0, m1))
    _free_if_distinct(r1, b11_b)
    _free_device(b01_a)
    return r0, r1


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


def _free_if_distinct(out, *inps):
    for a in inps:
        if a is not out:
            _free_device(a)


def _assemble_pull(ops: DenseOps, w_a, w_b, aa_raw, ba_raw, bb_raw, nu2, *, shift, symmetrize: bool) -> list:
    """Assemble ``[p0..p3(, p_static)]`` donating ``ba, bb, aa`` in place (0 extra HBM)."""
    if symmetrize:
        aa, ba, wa_use = ops.herm(aa_raw), ops.herm(ba_raw), ops.herm(w_a)
        _free_if_distinct(aa, aa_raw)
        _free_if_distinct(ba, ba_raw)
        _free_if_distinct(wa_use, w_a)
        bb, wb_use = ops.herm(bb_raw), ops.herm(w_b)
        _free_if_distinct(bb, bb_raw)
        _free_if_distinct(wb_use, w_b)
    else:
        aa, ba, wa_use, bb, wb_use = aa_raw, ba_raw, w_a, bb_raw, w_b
    p0 = (ops.lin((2.0, wa_use), (-shift, aa)) if shift is not None
          else ops.lin((2.0, wa_use), (-2.0 * nu2, ba)))
    _free_device(wa_use)
    if shift is not None:
        p1 = ops.lin((2.0, wb_use), (-1.0, aa), (-2.0 * shift, ba))
        _free_device(wb_use, aa)
        p2 = _lin_acc(ops, (-2.0, ba), (-shift, bb))
        p3 = _lin_acc(ops, (-1.0, bb))
        return [p0, p1, p2, p3]
    p1 = ops.lin((2.0, wb_use), (-1.0, aa), (-nu2, bb))
    _free_device(wb_use)
    p2 = _lin_acc(ops, (-2.0, ba))
    p3 = _lin_acc(ops, (-1.0, bb))
    p4 = _lin_acc(ops, (-nu2, aa))
    return [p0, p1, p2, p3, p4]


def pull(ops: DenseOps, w, t, nu2=0.0, *, shift=None, t_dag=None, symmetrize: bool = True,
         pack_mm: bool | None = None) -> list:
    """``[p0, p1, p2, p3, p_static]`` with ``Tr[w dF] = sum_k Tr[p_k dm_k] + Tr[p_static dstatic]``.

    With ``shift`` (the shifted resolvent ``B = x + shift``), returns ``[p0, p1, p2, p3]``.
    When ``symmetrize=False``, omits all five ``ops.herm(...)`` calls so linear frequency sums
    can apply ``ops.herm`` once in :func:`gw.forces.matrices.closing_stage` or at the end of
    :func:`stationary_moments`.  When budget allows (``room >= max(6 * M_eff, 6 GiB)``), packs
    ``[a; b] @ w`` and ``w_a @ [a_dag | b_dag]`` via rank-local ``vcat``/``hcat`` (3 GEMMs vs 5).
    """
    a, b = t
    a_dag, b_dag = (None, None) if t_dag is None else t_dag
    if (
        _can_pack_mm(ops, w, pack_mm=pack_mm, need_vcat=True, need_hcat=True)
        and a.shape == b.shape == w.shape
        and a.dtype == b.dtype == w.dtype
    ):
        own_ad = a_dag is None
        own_bd = b_dag is None
        a_d = ops.adj(a) if own_ad else a_dag
        b_d = ops.adj(b) if own_bd else b_dag
        ab = ops.vcat(a, b)
        wab = ops.mm(ab, w)
        _free_device(ab)
        w_a, w_b = ops.vsplit(wab)
        _free_device(wab)
        ab_d = ops.hcat(a_d, b_d)
        if own_ad:
            _free_device(a_d)
        aaba = ops.mm(w_a, ab_d)
        _free_device(ab_d)
        aa_raw, ba_raw = ops.hsplit(aaba)
        _free_device(aaba)
        bb_raw = ops.mm(w_b, b_d)
        if own_bd:
            _free_device(b_d)
        return _assemble_pull(ops, w_a, w_b, aa_raw, ba_raw, bb_raw, nu2, shift=shift, symmetrize=symmetrize)
    w_a = ops.mm(a, w)
    aa_raw = ops.mm(w_a, a_dag) if a_dag is not None else ops.mm(w_a, a, tb="C")
    ba_raw = ops.mm(w_a, b_dag) if b_dag is not None else ops.mm(w_a, b, tb="C")
    if symmetrize:
        aa, ba, wa_use = ops.herm(aa_raw), ops.herm(ba_raw), ops.herm(w_a)
        _free_if_distinct(aa, aa_raw)
        _free_if_distinct(ba, ba_raw)
        _free_if_distinct(wa_use, w_a)
    else:
        aa, ba, wa_use = aa_raw, ba_raw, w_a
    p0 = (ops.lin((2.0, wa_use), (-shift, aa)) if shift is not None
          else ops.lin((2.0, wa_use), (-2.0 * nu2, ba)))
    _free_device(wa_use)
    w_b = ops.mm(b, w)
    bb_raw = ops.mm(w_b, b_dag) if b_dag is not None else ops.mm(w_b, b, tb="C")
    if symmetrize:
        bb, wb_use = ops.herm(bb_raw), ops.herm(w_b)
        _free_if_distinct(bb, bb_raw)
        _free_if_distinct(wb_use, w_b)
    else:
        bb, wb_use = bb_raw, w_b
    if shift is not None:
        p1 = ops.lin((2.0, wb_use), (-1.0, aa), (-2.0 * shift, ba))
        _free_device(wb_use, aa)
        return [p0, p1, _lin_acc(ops, (-2.0, ba), (-shift, bb)), _lin_acc(ops, (-1.0, bb))]
    p1 = ops.lin((2.0, wb_use), (-1.0, aa), (-nu2, bb))
    _free_device(wb_use)
    return [p0, p1, _lin_acc(ops, (-2.0, ba)), _lin_acc(ops, (-1.0, bb)), _lin_acc(ops, (-nu2, aa))]


def pull_dual(ops: DenseOps, w1, w2, t, nu2=0.0, *, t_dag=None, symmetrize: bool = True,
              pack_mm: bool | None = None) -> tuple[list, list]:
    """Simultaneous ``(pull(w1), pull(w2))`` at shared ``t = (a, b)`` using 3 packed GEMMs when roomy.

    Packs ``[a; b] @ [w1 | w2]``, ``[w1_a; w2_a] @ [a_dag | b_dag]``, and ``[w1_b; w2_b] @ b_dag``
    via rank-local ``vcat``/``hcat`` (3 ``panel_matmul`` calls instead of 10, cutting NCCL comm 45%)
    only when ``room >= max(14 * M_eff, 6 GiB)``; otherwise falls back cleanly to two sequential
    unpacked :func:`pull` calls.
    """
    a, b = t
    a_dag, b_dag = (None, None) if t_dag is None else t_dag
    if (
        _can_pack_mm(
            ops, w1, pack_mm=pack_mm, need_vcat=True, need_hcat=True,
            min_matrices=_PACK_MM_DUAL_MIN_MATRICES,
        )
        and a.shape == b.shape == w1.shape == w2.shape
        and a.dtype == b.dtype == w1.dtype == w2.dtype
    ):
        own_ad = a_dag is None
        own_bd = b_dag is None
        a_d = ops.adj(a) if own_ad else a_dag
        b_d = ops.adj(b) if own_bd else b_dag
        ab = ops.vcat(a, b)
        w12 = ops.hcat(w1, w2)
        prod_ab = ops.mm(ab, w12)
        _free_device(ab, w12)
        top_w, bot_w = ops.vsplit(prod_ab)
        _free_device(prod_ab)
        w1_a, w2_a = ops.hsplit(top_w)
        _free_device(top_w)
        w1_b, w2_b = ops.hsplit(bot_w)
        _free_device(bot_w)
        wa12 = ops.vcat(w1_a, w2_a)
        ab_d = ops.hcat(a_d, b_d)
        if own_ad:
            _free_device(a_d)
        prod_a = ops.mm(wa12, ab_d)
        _free_device(wa12, ab_d)
        a_top, a_bot = ops.vsplit(prod_a)
        _free_device(prod_a)
        aa1, ba1 = ops.hsplit(a_top)
        _free_device(a_top)
        aa2, ba2 = ops.hsplit(a_bot)
        _free_device(a_bot)
        wb12 = ops.vcat(w1_b, w2_b)
        prod_bb = ops.mm(wb12, b_d)
        _free_device(wb12)
        if own_bd:
            _free_device(b_d)
        bb1, bb2 = ops.vsplit(prod_bb)
        _free_device(prod_bb)
        p1 = _assemble_pull(ops, w1_a, w1_b, aa1, ba1, bb1, nu2, shift=None, symmetrize=symmetrize)
        p2 = _assemble_pull(ops, w2_a, w2_b, aa2, ba2, bb2, nu2, shift=None, symmetrize=symmetrize)
        return p1, p2
    return (
        pull(ops, w1, t, nu2, t_dag=t_dag, symmetrize=symmetrize, pack_mm=False),
        pull(ops, w2, t, nu2, t_dag=t_dag, symmetrize=symmetrize, pack_mm=False),
    )


def pull_trial(ops: DenseOps, g_bar, t, nu2=0.0, *, t_dag=None, symmetrize: bool = True,
               pack_mm: bool | None = None) -> list:
    """``[tp0, tp1, tp2, tp3, tp_m1]`` with ``2 Re Tr[g_bar^H (dg_tilde - dK_tilde t)] = sum Tr[tp_k dm_tilde_k]``.

    Given ``g_bar = (g0_bar, g1_bar)`` solving ``K_hat g_bar = t_bar`` and trial vectors
    ``t = (t0, t1)`` at dimensionless ``nu2 = (nu / edge)^2``, computes the exact Hermitian
    (or deferred-Hermitian when ``symmetrize=False``) cotangents on ``(m_tilde_0..3, m_tilde_-1)``.
    Packs ``[g0_bar; g1_bar] @ [t0^H | t1^H]`` into 1 GEMM when memory permits.
    """
    g0_bar, g1_bar = g_bar
    t0, t1 = t
    t0_dag, t1_dag = (None, None) if t_dag is None else t_dag
    if (
        _can_pack_mm(
            ops, g0_bar, pack_mm=pack_mm, need_vcat=True, need_hcat=True,
            min_matrices=_PACK_MM_DUAL_MIN_MATRICES,
        )
        and g0_bar.shape == g1_bar.shape == t0.shape == t1.shape
        and g0_bar.dtype == g1_bar.dtype == t0.dtype == t1.dtype
    ):
        own_0d = t0_dag is None
        own_1d = t1_dag is None
        t0_d = ops.adj(t0) if own_0d else t0_dag
        t1_d = ops.adj(t1) if own_1d else t1_dag
        g01 = ops.vcat(g0_bar, g1_bar)
        t01_d = ops.hcat(t0_d, t1_d)
        if own_0d:
            _free_device(t0_d)
        if own_1d:
            _free_device(t1_d)
        prod = ops.mm(g01, t01_d)
        _free_device(g01, t01_d)
        top, bot = ops.vsplit(prod)
        _free_device(prod)
        m00, m01 = ops.hsplit(top)
        _free_device(top)
        m10, m11 = ops.hsplit(bot)
        _free_device(bot)
    else:
        m00 = ops.mm(g0_bar, t0_dag) if t0_dag is not None else ops.mm(g0_bar, t0, tb="C")
        m01 = ops.mm(g0_bar, t1_dag) if t1_dag is not None else ops.mm(g0_bar, t1, tb="C")
        m10 = ops.mm(g1_bar, t0_dag) if t0_dag is not None else ops.mm(g1_bar, t0, tb="C")
        m11 = ops.mm(g1_bar, t1_dag) if t1_dag is not None else ops.mm(g1_bar, t1, tb="C")
    a00_raw = _lin_acc(ops, (2.0, m00))
    _free_if_distinct(a00_raw, m00)
    a01_raw = _lin_acc(ops, (2.0, m01), (2.0, m10))
    _free_if_distinct(a01_raw, m01)
    _free_device(m10)
    a11_raw = _lin_acc(ops, (2.0, m11))
    _free_if_distinct(a11_raw, m11)
    if symmetrize:
        a00 = ops.herm(a00_raw)
        _free_if_distinct(a00, a00_raw)
        a01 = ops.herm(a01_raw)
        _free_if_distinct(a01, a01_raw)
        a11 = ops.herm(a11_raw)
        _free_if_distinct(a11, a11_raw)
        g0_u = ops.herm(g0_bar)
        g1_u = ops.herm(g1_bar)
    else:
        a00, a01, a11 = a00_raw, a01_raw, a11_raw
        g0_u, g1_u = g0_bar, g1_bar
    tp0 = ops.lin((2.0, g0_u), (-nu2, a01))
    if g0_u is not g0_bar:
        _free_device(g0_u)
    tp1 = ops.lin((2.0, g1_u), (-1.0, a00), (-nu2, a11))
    if g1_u is not g1_bar:
        _free_device(g1_u)
    tp2 = _lin_acc(ops, (-1.0, a01))
    _free_if_distinct(tp2, a01)
    tp3 = _lin_acc(ops, (-1.0, a11))
    _free_if_distinct(tp3, a11)
    tp4 = _lin_acc(ops, (-nu2, a00))
    _free_if_distinct(tp4, a00)
    return [tp0, tp1, tp2, tp3, tp4]


#: :func:`consistent_third`: what lies within ``c`` of ``t = 0`` is raised, by ``a c`` at ``t = 0``.
_REPAIR = (0.05, 0.5)


def consistent_third(ops: DenseOps, moments):
    """``M_3`` raised where ``M_1, M_2, M_3`` belong to no positive measure.

    They do if ``t = 1 - M_3^-1 S >= 0``, ``S = M_2 M_1^-1 M_2``, the relative spread of the
    energies.  An orbital that is far from an eigenstate (an unconverged d shell) violates it by
    several per cent in single directions.  Where a subtraction leaves little, its error violates
    it by any amount.  There :func:`ritz_value_and_vectors` would even have the wrong sign.  ``M_3 t`` gets
    ``a c M_3 (c / (c + t))^8`` added, for ``c = 0.05`` 0.01 % of ``M_3`` at ``t = c``, 2.5 % at
    ``t = 0`` and six times ``M_3`` at ``t = -c / 2``.  That takes the second trial function out,
    and the sum falls back to ``M_0 M_1^-1 M_0``, a lower bound for any measure.

    A direction below ``-c / 2`` counts as if it were there, each for itself: however far off it
    is, the others stay as they are, and the result is a continuous function of the moments.
    """
    _, m1, m2, m3 = moments
    c, a = _REPAIR
    x1 = cho_solve_fwd(ops, ops.lift(m1, FLOOR), m2, return_factor=False, assume_hermitian=True)
    single = ops.herm(ops.mm(x1, x1, ta="C"))
    del x1
    rest = ops.lin((1.0, m3), (-1.0, single))                       # M_3 t
    if ops.all_finite is not None and not isinstance(rest, jax.core.Tracer):
        if not bool(np.any(np.asarray(ops.all_finite(rest)))):
            return rest
    rest = _not_below(ops, rest, single, -c / (2.0 + c))            # t = -c / 2 in units of S
    m3 = ops.lin((1.0, single), (1.0, rest))
    del single
    z = _ops_cho_solve(ops, ops.lift(ops.lin((1.0, rest), (c, m3)), FLOOR), ops.lin((c, m3)), assume_hermitian=True)
    del rest
    z = ops.mm(z, z)
    z = ops.mm(z, z)
    m3z = ops.mm(m3, z)
    return ops.herm(ops.mm(m3z, z, alpha=a * c, c=m3))


def _not_below(ops: DenseOps, a, metric, least: float):
    """``a`` with its eigenvalues in the positive ``metric`` raised to ``least`` where they are lower."""
    def raised():
        low, low_inv = ops.cholesky(ops.lift(metric, FLOOR))
        t = ops.herm(ops.mm(low_inv, ops.mm(a, low_inv, tb="C")))
        del low_inv
        t = positive_part(ops, ops.lin((1.0, t), one=-least))
        return ops.herm(ops.mm(low, ops.mm(ops.lin((1.0, t), one=least), low, tb="C")))
    return _bypass_if_hpd(ops, a, (lambda: ops.lift(ops.lin((1.0, a), (-least, metric)), FLOOR),), raised)


#: ``(room above U in units of M_1, lower support edge e_0)`` tried by :func:`confine_zeroth`.
#: Strict exact-support confinement on ``x >= 1``: refuse via NaN when ``U < L`` or
#: ``top(M_0) > 2 * top(M_1)`` rather than silently relaxing the support edge.
_CLIP_ROOMS = ((0.0, 1.0),)


def _clip_unit(ops: DenseOps, e):
    """Monotone spectral clip ``clip_{[-1, 1]}(E)`` via ``ops.eigh`` or bounded-``c`` QDWH."""
    if ops.eigh is not None:
        return _eigh_spectral_map(ops, e, lambda w: jnp.clip(w, -1.0, 1.0))
    return _qdwh_clip_interval(ops, e, lo_ok=False, hi_ok=False, lo_bound=-1.0)


def confine_zeroth(ops: DenseOps, moments, *, return_index: bool = False):
    """``M_0`` moved into the interval ``L <= M_0 <= U`` that ``M_1..M_3`` and the edge allow.

    Truncated Stieltjes problem in matrix form for support ``x >= e_0``::

        L = M_1 M_2^-1 M_1
        U = (M_1 - (M_2 - e_0 M_1) (M_3 - e_0 M_2)^-1 (M_2 - e_0 M_1)) / e_0 + room M_1

    Tests a direct Sylvester HPD certificate ``L <= M_0 <= U`` before whitening ``W = U - L``
    (traceable ``lax.cond`` on local whole matrices; direct zero-inverse ``hpd_check`` and
    1-sided QDWH fallback on distributed 2D faces).
    """
    m0, m1, m2, m3 = moments

    def lower():
        x2 = cho_solve_fwd(ops, ops.lift(m2, FLOOR), m1, return_factor=False, assume_hermitian=True)
        return ops.herm(ops.mm(x2, x2, ta="C"))

    lows = [lower()]
    m0_scale = ops.norm_bound(m0)
    eps_m = jnp.maximum(5.0e-13 * m0_scale, 1.0e-30)
    last_top: list[tuple[float, object]] = []

    def _whiten_and_clip(m0_in, bounds):
        low_in, up_in = bounds
        mid = ops.lin((0.5, low_in), (0.5, up_in))
        width = ops.lift(ops.lin((1.0, up_in), (-1.0, low_in)), FLOOR)
        e = ops.lin((2.0, m0_in), (-1.0, low_in), (-1.0, up_in))
        del low_in, up_in
        bounds.clear()
        if not isinstance(mid, jax.core.Tracer):                # the sign functions need the room; a next try makes them anew
            lows.clear()
            last_top.clear()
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

        if ops.eigh is None and not isinstance(e_tilde, jax.core.Tracer):
            ok_p = bool(_ops_hpd_ok(ops, ops.lin((1.0, e_tilde), one=1.0 + 5.0e-13), assume_hermitian=True))
            ok_m = bool(_ops_hpd_ok(ops, ops.lin((-1.0, e_tilde), one=1.0 + 5.0e-13), assume_hermitian=True))
            if ok_p and ok_m:
                _free_device(e_tilde, r_chol, mid)
                return ops.herm(m0_in)
            clipped = _qdwh_clip_interval(ops, e_tilde, lo_ok=ok_p, hi_ok=ok_m, lo_bound=-1.0)
        else:
            clipped = _clip_unit(ops, e_tilde)
        del e_tilde
        rc = ops.mm(r_chol, clipped)
        del clipped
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
            m3_shift = ops.lift(ops.lin((1.0, m3), (-e0, m2)), FLOOR)
            y3 = cho_solve_fwd(ops, m3_shift, d, return_factor=False, assume_hermitian=True)
            del m3_shift, d
            top = ops.herm(ops.lin((1.0 / e0, ops.mm(
                y3, y3, ta="C", c=ops.lin((1.0, m1)), alpha=-1.0))))
            del y3
            if cache_key is not None and not isinstance(top, jax.core.Tracer):
                last_top.append((cache_key, top))
        if not lows:
            lows.append(lower())
        bounds = [lows[0], ops.lin((1.0, top), (room, m1))]
        del top
        return _bypass_if_hpd(
            ops, m0,
            (lambda: ops.lin((1.0, m0), (-1.0, bounds[0]), one=eps_m),
             lambda: ops.lin((1.0, bounds[1]), (-1.0, m0), one=eps_m)),
            lambda: _whiten_and_clip(m0, bounds),
            eager=not isinstance(bounds[1], jax.core.Tracer) and not isinstance(m0, jax.core.Tracer),
        )

    try:
        return (
            ops.first_sound(confined, _CLIP_ROOMS, m1, 2.0, return_index=True)
            if return_index else ops.first_sound(confined, _CLIP_ROOMS, m1, 2.0)
        )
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
                       residue_nodes=None, vector_trials: int | None = None,
                       pack_mm: bool | None = None):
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
    ``energies`` ``(b, m)`` (0: empty column); ``vectors = None``: an interaction of the ``D_k`` alone.
    ``vector_trials``: the trial of a vector is interpolated between the first so many nodes only.  With
    many nodes up to high energies, which all lie close to 1 in ``w / (1 + w)``, the polynomial through all
    of them oscillates for vectors of low energy.
    """
    res_nodes = tuple(nodes[-len(residues):]) if residue_nodes is None else tuple(residue_nodes)
    if vectors is None:
        out = None
        for (t0, t1), g, d in zip(_match_residue_trials(ops, trials, nodes, res_nodes), res_nodes, residues):
            dp = pull(ops, d, (t0, t1), shift=g, symmetrize=False)
            out = ([ops.lin((0.5 * g, x)) for x in dp] if out is None
                   else [_lin_acc(ops, (1.0, x), (0.5 * g, y)) for x, y in zip(out, dp)])
            del dp
        return [ops.herm(x) for x in out]
    live = energies > 0.0
    w = jnp.where(live, energies, 1.0)
    weight = jnp.where(live, 0.5 / w, 0.0)
    few = len(nodes) if vector_trials is None else min(int(vector_trials), len(nodes))
    lag = _interpolation(tuple(nodes)[:few], w)
    t0_0 = trials[0][0]
    sample = (vectors if (not isinstance(vectors, jax.core.Tracer) and not isinstance(t0_0, jax.core.Tracer)
                          and vectors.nbytes > t0_0.nbytes) else t0_0)
    can_pack = (
        int(vectors.shape[2]) > 0
        and _can_pack_mm(ops, sample, pack_mm=pack_mm, need_vcat=True)
        and all(t0.shape == t1.shape == t0_0.shape and t0.dtype == t1.dtype == vectors.dtype
                for t0, t1 in trials[:few])
    )
    if can_pack:
        u01 = None
        for k, (t0, t1) in enumerate(trials[:few]):
            v = ops.col_scale(vectors, lag[k])
            t01 = ops.vcat(t0, t1)
            u01_next = ops.mm(t01, v, c=u01)
            _free_device(t01, v)
            if u01 is not None:
                _free_if_distinct(u01_next, u01)
            u01 = u01_next
        u0, u1 = ops.vsplit(u01)
        _free_device(u01)
    else:
        u0 = u1 = None
        for k, (t0, t1) in enumerate(trials[:few]):
            v = ops.col_scale(vectors, lag[k])
            u0, u1 = ops.mm(t0, v, c=u0), ops.mm(t1, v, c=u1)
            del v
    u0w = ops.col_scale(u0, weight)
    wu0 = ops.col_scale(u0, w)
    # Half of every S_l; the Hermitian conjugate is added at the end.
    rhs0 = ops.lin((1.0, vectors), (-0.5, wu0))
    s0 = ops.mm(u0w, rhs0, tb="C")
    del rhs0
    u1w = ops.col_scale(u1, weight)
    rhs1 = ops.lin((1.0, vectors), (-1.0, wu0))
    del wu0
    c1 = ops.mm(u0w, u0, tb="C", alpha=-0.5)
    del u0w
    s1 = ops.mm(u1w, rhs1, tb="C", c=c1)
    del rhs1, c1
    wu1 = ops.col_scale(u1, w)
    rhs2 = ops.lin((1.0, u0), (0.5, wu1))
    del u0, wu1
    s2 = ops.mm(u1w, rhs2, tb="C", alpha=-1.0)
    del rhs2
    s3 = ops.mm(u1w, u1, tb="C", alpha=-0.5)
    del u1, u1w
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
