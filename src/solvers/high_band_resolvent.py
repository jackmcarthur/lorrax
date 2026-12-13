"""solvers/high_band_resolvent.py — resolvent and exponential actions of a Hermitian
operator on its high spectral interval: Chebyshev planners, one shared forward
recurrence, and Krylov solvers that report their own convergence.

Physics-free.  The operator is a caller-supplied callable ``apply_H(X) -> H X``
on arrays of any shape; nothing here imports ``psp`` or ``gw``.  The caller
owns the spectral interval ``[a, b]`` (a certified enclosure of the spectrum
the polynomial acts on) and the projection that makes that enclosure true.

Contents
--------
``resolvent_chebyshev_coefficients(a, b, shift)``
    Chebyshev coefficients of ``f(λ) = 1/(λ − shift)`` on ``[a, b]`` (shift
    outside ``[a, b]``, complex allowed) with the analytic uniform tail bound
    (rectangular GN-PPM handoff §7, boxed formulas):

        c = (a+b)/2,  s = (b−a)/2,  t = (shift − c)/s,
        h = sqrt(t−1)·sqrt(t+1)  (branch with |w| < 1),  w = 1/(t+h),
        c_ℓ = −(2 − δ_ℓ0) w^ℓ / (s h),
        E_p ≤ 2|w|^{p+1} / (s|h|(1−|w|)).

``paired_resolvent_chebyshev_coefficients(a, b, e, z)``
    Coefficients of ``1/(λ−e−z) + 1/(λ−e+z)`` (the time-reversal-paired
    kernel; for ``z = iu`` it is ``2(λ−e)/((λ−e)² + u²)``, real coefficients).
``exponential_chebyshev_coefficients(a, b, tau, e0)``
    Coefficients of ``exp(−τ(λ − e0))`` on ``[a, b]`` by scaled Bessel
    functions (THEORY_ADDENDUM §2.3):
    ``c_ℓ = (2 − δ_ℓ0)(−1)^ℓ exp(−τ(a − e0)) ive(ℓ, τ s)``.
``chebyshev_apply(apply_H, X, a, b, coef)``
    Jittable forward three-term recurrence ``T_ℓ(Ĥ) X``, ``Ĥ = (H − c)/s``,
    accumulating several coefficient rows (per source vector, per frequency,
    per Laplace node) on ONE shared recurrence.
``chebyshev_moments(apply_H, S, a, b, n_moments, consume=…)``
    Streamed moments ``⟨s_j|T_ℓ(Ĥ)|s_j⟩`` (diagonal) or ``S^† T_ℓ(Ĥ) S``
    (Gram) with the doubling identity: ``⌊n/2⌋`` H-applications for ``n``
    moments, each moment handed to a ``consume`` hook as it is formed
    (THEORY_ADDENDUM §5 E5).  ``chebyshev_moment_sum`` contracts them with
    coefficient rows (``⟨s|f(H)|s⟩`` / ``S^† f(H) S``).
``projected_pcg(apply_op, b, precond)``
    Preconditioned CG for Hermitian positive-definite operators, per-column
    convergence, returns residual norms, iteration counts and a converged flag.
``shifted_solve(apply_op, b, shift, precond)``
    Right-preconditioned BiCGStab for ``(A + shift) x = b`` with complex
    ``shift`` (``A`` Hermitian): the ``(Δ ± iu)`` systems.  Same status report.
``multishift_cg(apply_op, b, shifts)``
    Unpreconditioned shifted CG (Lanczos/FOM; Jegerlehner hep-lat/9612014):
    ``(A + σ_j) x_j = b`` for every ``σ_j`` from ONE Krylov space of the
    Hermitian positive-definite ``A`` — the static and both ``±iu`` solutions
    for the price of the static solve.  Same status report.

Why a module beside ``solvers/chebyshev.py``: that module computes scalar
KPM moments ``⟨x|T_ℓ|x⟩`` of one stochastic vector for a pre-rescaled
operator; this one accumulates VECTORS ``Σ_ℓ c_ℓ T_ℓ(Ĥ) X`` with
per-source coefficient rows and per-source intervals, and owns the coefficient
planners and the Krylov alternatives benchmarked against the polynomial.

Conventions
-----------
Arrays are ``(*columns, *vector)``: the leading ``ncol_axes`` axes index
independent right-hand sides, the remaining axes are one vector (inner
products sum over them).  Coefficient arrays carry a leading accumulator axis
and a trailing degree axis: ``coef[(n_acc, *B, p+1)]`` with ``B`` a prefix of
``X.shape`` (broadcast).  Energies are in the operator's units.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax


# ═══════════════════════════════════════════════════════════════════════
#  Coefficient planners (host NumPy; shapes are planned before compiling)
# ═══════════════════════════════════════════════════════════════════════

def _interval(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.any(b < a):
        raise ValueError(f"spectral interval needs b >= a; got a={a}, b={b}")
    return a, b


def _zero_width(a, b):
    return (b - a) <= 1e-14 * np.maximum(1.0, np.abs(a))


def resolvent_chebyshev_coefficients(a, b, shift, *, atol=None, rtol=None,
                                     degree_limit: int = 10000):
    """Chebyshev coefficients of ``f(λ) = 1/(λ − shift)`` on ``[a, b]``.

    Handoff §7: with ``c = (a+b)/2``, ``s = (b−a)/2``, ``t = (shift−c)/s``,
    ``h = sqrt(t−1) sqrt(t+1)`` on the branch where ``w = 1/(t+h)`` has
    ``|w| < 1``,

        f(λ) = Σ_ℓ c_ℓ T_ℓ((λ − c)/s),   c_ℓ = −(2 − δ_ℓ0) w^ℓ / (s h),

    truncated at the smallest degree ``p`` whose uniform tail bound
    ``E_p = 2|w|^{p+1} / (s|h|(1 − |w|))`` is ``≤ atol``.  A zero-width
    interval (``b == a``) returns the constant ``1/(a − shift)``, tail 0.

    Parameters
    ----------
    a, b : float or array, broadcastable with ``shift``
        The enclosure of the operator's spectrum (same units as ``shift``).
    shift : complex or array
        Pole(s); must lie outside ``[a, b]`` (refuses otherwise).
    atol : float, optional
        Absolute uniform error target on ``[a, b]``.
    rtol : float, optional
        Relative target: ``atol_eff = rtol · min_{[a,b]} |f|
        = rtol / max(|a − shift|, |b − shift|)``.  With both given the
        smaller target wins; with neither, ``rtol = 1e-12``.
    degree_limit : int
        Refuses (never silently lowers) when the required degree exceeds it.

    Returns
    -------
    coef : complex128 array ``(*shape, p+1)``
        Rows padded with zeros to the common (maximum) degree ``p``.
    tail : float64 array ``shape``
        The analytic uniform truncation bound of each row (floating-point
        roundoff of the recurrence is not included).
    """
    a, b = _interval(a, b)
    shift = np.asarray(shift, dtype=np.complex128)
    if atol is None and rtol is None:
        rtol = 1e-12
    atol_arr = np.asarray(np.inf if atol is None else atol, dtype=np.float64)
    a, b, shift, atol_arr = np.broadcast_arrays(a, b, shift, atol_arr)
    shape = shift.shape
    a, b, shift, atol_arr = a.ravel(), b.ravel(), shift.ravel(), atol_arr.ravel()
    far = np.maximum(np.abs(a - shift), np.abs(b - shift))
    target = atol_arr.copy()
    if rtol is not None:
        target = np.minimum(target, float(rtol) / far)
    rows, tails = [], []
    for ai, bi, zi, ti in zip(a, b, shift, target):
        if _zero_width(ai, bi):
            if abs(ai - zi) == 0.0:
                raise ValueError(f"pole {zi} on the zero-width interval {ai}")
            rows.append(np.array([1.0 / (ai - zi)], dtype=np.complex128))
            tails.append(0.0)
            continue
        center, scale = 0.5 * (ai + bi), 0.5 * (bi - ai)
        t = complex((zi - center) / scale)
        h = np.sqrt(t - 1 + 0j) * np.sqrt(t + 1 + 0j)
        w = 1.0 / (t + h)
        if not abs(w) < 1.0:
            h = -h
            w = 1.0 / (t + h)
        q = float(abs(w))
        if not 0.0 <= q < 1.0 - 1e-15:
            raise ValueError(
                f"pole {zi} lies in (or on) the interval [{ai}, {bi}]: no "
                f"contracting Chebyshev resolvent branch (|w| = {q})")
        prefactor = 2.0 / (scale * abs(h) * (1.0 - q))
        if q == 0.0 or prefactor <= ti:
            p = 0
        else:
            p = max(0, int(math.ceil(math.log(ti / prefactor) / math.log(q) - 1.0)))
        if p > degree_limit:
            raise ValueError(
                f"resolvent degree {p} exceeds degree_limit={degree_limit} "
                f"(interval [{ai:.6g}, {bi:.6g}], pole {zi:.6g}, target {ti:.3g})")
        ell = np.arange(p + 1)
        rows.append(-(2.0 - (ell == 0)) * w ** ell / (scale * h))
        tails.append(prefactor * q ** (p + 1))
    p_max = max(len(r) for r in rows) - 1
    coef = np.zeros((len(rows), p_max + 1), dtype=np.complex128)
    for i, r in enumerate(rows):
        coef[i, :len(r)] = r
    return coef.reshape(shape + (p_max + 1,)), np.asarray(tails).reshape(shape)


def paired_resolvent_chebyshev_coefficients(a, b, e, z, *, atol=None, rtol=None,
                                            degree_limit: int = 10000):
    """Coefficients of the time-reversal-paired kernel on ``[a, b]``:

        g(λ) = 1/(λ − e − z) + 1/(λ − e + z)
             = 2(λ−e) / ((λ−e)² − z²),

    i.e. ``(Δ − z)^{-1} + (Δ + z)^{-1}`` with ``Δ = λ − e``.  For ``z = iu``
    the coefficients are real, ``2 Re c_ℓ(e + iu)``; for ``z = 0`` they are
    ``2 c_ℓ(e)``.  ``rtol`` is relative to ``min(|g(a)|, |g(b)|)``, the
    minimum of ``|g|`` on the interval for imaginary ``z`` and for real
    ``|z| < a − e`` (``g`` is unimodal resp. monotone there) — the handoff's
    conservative positivity certificate.

    Parameters
    ----------
    a, b : float or array — enclosure of the (lifted) high spectrum.
    e : float or array — source energies ε_v (must satisfy e ± z outside [a, b]).
    z : complex scalar — the probe frequency (0 or iu in practice).
    atol, rtol, degree_limit : as in :func:`resolvent_chebyshev_coefficients`;
        ``atol`` is shared between the two primitives (each gets half).

    Returns
    -------
    coef : ``(*shape, p+1)`` real float64 when ``Re z == 0``, else complex128.
    tail : ``shape`` — sum of the two primitives' tail bounds.
    """
    a, b = _interval(a, b)
    e = np.asarray(e, dtype=np.float64)
    z = complex(z)
    a, b, e = np.broadcast_arrays(a, b, e)
    if atol is None and rtol is None:
        rtol = 1e-12
    target = np.full(e.shape, np.inf)
    if atol is not None:
        target = np.minimum(target, float(atol))
    if rtol is not None:
        g_ends = np.minimum(np.abs(_paired(a - e, z)), np.abs(_paired(b - e, z)))
        target = np.minimum(target, float(rtol) * g_ends)
    if z == 0:
        c, t = resolvent_chebyshev_coefficients(
            a, b, e, atol=0.5 * target, degree_limit=degree_limit)
        return 2.0 * c.real, 2.0 * t
    cp, tp = resolvent_chebyshev_coefficients(
        a, b, e + z, atol=0.5 * target, degree_limit=degree_limit)
    if z.real == 0.0:
        # 1/(λ−e+iu) = conj(1/(λ−e−iu)) on real λ, and T_ℓ is real.
        return 2.0 * cp.real, 2.0 * tp
    cm, tm = resolvent_chebyshev_coefficients(
        a, b, e - z, atol=0.5 * target, degree_limit=degree_limit)
    n = max(cp.shape[-1], cm.shape[-1])
    pad = lambda c: np.concatenate(
        [c, np.zeros(c.shape[:-1] + (n - c.shape[-1],), c.dtype)], axis=-1)
    return pad(cp) + pad(cm), tp + tm


def _paired(d, z):
    return 1.0 / (d - z) + 1.0 / (d + z)


def _log_bessel_tail_bound(beta: float, L: int) -> float:
    """log of Σ_{ℓ>L} (β/2)^ℓ/ℓ!  ≥  Σ_{ℓ>L} ive(ℓ, β) (needs β/2 < L+2)."""
    if beta <= 0.0:
        return -np.inf
    r = beta / (2.0 * (L + 2))
    if r >= 1.0:
        return np.inf
    return ((L + 1) * math.log(beta / 2.0) - math.lgamma(L + 2) - math.log1p(-r))


def exponential_chebyshev_coefficients(a, b, tau, e0, *, atol=None, rtol=None,
                                       degree_limit: int = 10000):
    """Chebyshev coefficients of ``f(λ) = exp(−τ(λ − e0))`` on ``[a, b]``.

    With ``s = (b−a)/2`` and the generating function
    ``e^{−βx} = I_0(β) + 2 Σ_{ℓ≥1} (−1)^ℓ I_ℓ(β) T_ℓ(x)`` (β = τs) and the
    exponentially scaled Bessel ``ive(ℓ,β) = e^{−β} I_ℓ(β)``
    (THEORY_ADDENDUM §2.3),

        c_ℓ = (2 − δ_ℓ0) (−1)^ℓ exp(−τ(a − e0)) ive(ℓ, τ s).

    The truncation tail ``2 e^{−τ(a−e0)} Σ_{ℓ>p} ive(ℓ, τs)`` is evaluated
    from the computed terms plus the rigorous remainder
    ``ive(ℓ,β) ≤ (β/2)^ℓ/ℓ!`` beyond the evaluated range.

    Parameters
    ----------
    a, b : float — the spectral enclosure.
    tau : float or 1-D array ``(n_tau,)`` — non-negative imaginary times.
    e0 : float — energy reference.
    atol : float, optional — absolute uniform target on ``[a, b]``.
    rtol : float, optional — relative to ``max_{[a,b]} f = exp(−τ(a − e0))``.
        With neither, ``rtol = 1e-12``.
    degree_limit : int — refuses beyond it.

    Returns
    -------
    coef : float64 ``(n_tau, p+1)`` (``(p+1,)`` for scalar ``tau``), zero-padded
        to the common degree.
    tail : float64 ``(n_tau,)`` (scalar for scalar ``tau``).
    """
    from scipy.special import ive

    a, b = _interval(a, b)
    a, b = float(a), float(b)
    scalar = np.ndim(tau) == 0
    taus = np.atleast_1d(np.asarray(tau, dtype=np.float64))
    if np.any(taus < 0):
        raise ValueError("exponential_chebyshev_coefficients needs tau >= 0")
    if atol is None and rtol is None:
        rtol = 1e-12
    scale = 0.5 * (b - a)
    rows, tails = [], []
    for t in taus:
        pref = math.exp(-t * (a - float(e0)))
        target = np.inf
        if atol is not None:
            target = min(target, float(atol))
        if rtol is not None:
            target = min(target, float(rtol) * pref)
        beta = t * scale
        if _zero_width(a, b) or beta == 0.0:
            rows.append(np.array([pref]))
            tails.append(0.0)
            continue
        L = int(math.ceil(beta + 12.0 * math.sqrt(beta) + 60.0))
        L = min(L, degree_limit + 64)
        ell = np.arange(L + 1)
        terms = ive(ell, beta)                          # (L+1,)
        rem = 2.0 * pref * math.exp(_log_bessel_tail_bound(beta, L))
        # tail[p] = 2 pref Σ_{ℓ=p+1}^{L} ive + rem
        suffix = np.concatenate([np.cumsum(terms[::-1])[::-1][1:], [0.0]])
        tail_p = 2.0 * pref * suffix + rem
        ok = np.nonzero(tail_p <= target)[0]
        if ok.size == 0:
            raise ValueError(
                f"exponential degree exceeds {L} (degree_limit={degree_limit}) "
                f"for tau={t:.6g}, interval [{a:.6g}, {b:.6g}], target {target:.3g}")
        p = int(ok[0])
        if p > degree_limit:
            raise ValueError(f"exponential degree {p} exceeds degree_limit={degree_limit}")
        sign = (-1.0) ** ell[:p + 1]
        rows.append((2.0 - (ell[:p + 1] == 0)) * sign * pref * terms[:p + 1])
        tails.append(float(tail_p[p]))
    p_max = max(len(r) for r in rows) - 1
    coef = np.zeros((len(rows), p_max + 1))
    for i, r in enumerate(rows):
        coef[i, :len(r)] = r
    tails = np.asarray(tails)
    return (coef[0], float(tails[0])) if scalar else (coef, tails)


# ═══════════════════════════════════════════════════════════════════════
#  The shared forward recurrence (jittable)
# ═══════════════════════════════════════════════════════════════════════

def _lead(x, ndim):
    """Reshape a prefix-shaped array to broadcast against an ``ndim`` array."""
    return jnp.reshape(x, jnp.shape(x) + (1,) * (ndim - jnp.ndim(x)))


def _scaled_operator(apply_H, a, b, nd):
    """``x -> Ĥ x = (H x − c x)/s`` with per-source ``c = (a+b)/2``, ``s = (b−a)/2``
    (``a``, ``b`` prefix-shaped; zero-width rows map to 0)."""
    a = jnp.asarray(a, dtype=jnp.float64)
    b = jnp.asarray(b, dtype=jnp.float64)
    center = _lead(0.5 * (a + b), nd)
    half = 0.5 * (b - a)
    inv_half = _lead(jnp.where(half > 0, 1.0 / jnp.where(half > 0, half, 1.0), 0.0), nd)

    def scaled(x):
        return (apply_H(x) - center * x) * inv_half
    return scaled


def chebyshev_apply(apply_H: Callable, X, a, b, coef):
    """Accumulate ``Y_j = Σ_ℓ coef[j, …, ℓ] T_ℓ(Ĥ) X`` on one shared recurrence.

    ``Ĥ = (H − c)/s`` with ``c = (a+b)/2``, ``s = (b−a)/2`` (handoff §7,
    "Recurrence"):  ``T_0 = X``, ``T_1 = Ĥ X``, ``T_{ℓ+1} = 2 Ĥ T_ℓ − T_{ℓ−1}``.
    The spectrum of ``H`` on the span of ``X`` must lie in ``[a, b]`` (use a
    lifted/projected operator); outside it the recurrence grows.

    Parameters
    ----------
    apply_H : callable ``X -> H X`` (same shape/dtype), jittable.
    X : array ``(*B_X, *vector)`` complex — source vectors.
    a, b : scalar or array of shape ``B`` (a prefix of ``X.shape``) — per-source
        interval (e.g. per target k).  ``b == a`` rows use only ``coef[..., 0]``.
    coef : array ``(n_acc, *B, p+1)`` — ``B`` a prefix of ``X.shape``
        (broadcast; ``B = ()`` shares one row across all sources).  The degree
        ``p`` is static (from the shape).

    Returns
    -------
    Y : ``(n_acc, *X.shape)`` — dtype promoted from ``X`` and ``coef``.

    Cost: ``p`` applications of ``H`` to the whole of ``X``; memory: ``3 + n_acc``
    source-shaped arrays.  Call inside the caller's ``jax.jit`` (a
    ``lax.fori_loop`` carries the recurrence).
    """
    coef = jnp.asarray(coef)
    n_acc, p1 = coef.shape[0], coef.shape[-1]
    nd = X.ndim
    dtype = jnp.result_type(X.dtype, coef.dtype)
    X = X.astype(dtype)
    scaled = _scaled_operator(apply_H, a, b, nd)

    def c_at(ell):
        c = lax.dynamic_index_in_dim(coef, ell, axis=coef.ndim - 1, keepdims=False)
        return c.reshape(c.shape + (1,) * (nd + 1 - c.ndim)).astype(dtype)

    acc = c_at(0) * X[None]
    if p1 == 1:
        return acc
    t1 = scaled(X)
    acc = acc + c_at(1) * t1[None]
    if p1 == 2:
        return acc

    def body(ell, carry):
        t0, t1, acc = carry
        t2 = 2.0 * scaled(t1) - t0
        return t1, t2, acc + c_at(ell) * t2[None]

    _, _, acc = lax.fori_loop(2, p1, body, (X, t1, acc))
    return acc


# ═══════════════════════════════════════════════════════════════════════
#  Streamed Chebyshev moments (doubling identity)
# ═══════════════════════════════════════════════════════════════════════

def _moment_inner(gram, vec_ndim):
    if gram:
        def ip(x, y):
            x2 = x.reshape(x.shape[:x.ndim - vec_ndim] + (-1,))
            y2 = y.reshape(y.shape[:y.ndim - vec_ndim] + (-1,))      # ket may be gathered
            return jnp.einsum("...ig,...jg->...ij", jnp.conj(x2), y2)
    else:
        def ip(x, y):
            return jnp.sum(jnp.conj(x) * y, axis=tuple(range(x.ndim - vec_ndim, x.ndim)))
    return ip


def chebyshev_moments(apply_H: Callable, S, a, b, n_moments: int, *, gram: bool = False,
                      vec_ndim: int = 1, consume: Callable | None = None, init=None,
                      ket_gather: Callable | None = None, stop: Callable | None = None):
    """Streamed Chebyshev moments ``μ_ℓ = S^† T_ℓ(Ĥ) S``, ``ℓ = 0 … n_moments−1``.

    ``Ĥ = (H − c)/s`` on ``[a, b]`` as in :func:`chebyshev_apply`; ``H``
    Hermitian.  With the doubling identities (``T_{2ℓ} = 2T_ℓ² − T_0``,
    ``T_{2ℓ+1} = 2T_{ℓ+1}T_ℓ − T_1``)

        μ_{2ℓ}   = 2 ⟨v_ℓ | v_ℓ⟩     − μ_0,
        μ_{2ℓ+1} = 2 ⟨v_{ℓ+1} | v_ℓ⟩ − μ_1,      v_ℓ = T_ℓ(Ĥ) S,

    so ``n_moments`` moments cost ``⌊n_moments/2⌋`` applications of ``H`` to
    ``S`` (half of the accumulator recurrence), with three source blocks live.
    Each moment is handed to ``consume`` as soon as it is formed, in
    ascending ``ℓ``; nothing of size ``n_moments × …`` is stored unless the
    default collector is used.

    Parameters
    ----------
    apply_H : callable ``X -> H X`` (same shape), jittable, Hermitian on the
        span of ``S`` with spectrum inside ``[a, b]`` (lifted/projected).
    S : ``(*B, n_src, *V)`` complex — sources; ``V`` = the last ``vec_ndim``
        axes (one vector).  For ``gram=False`` any leading layout works.
    a, b : scalar or prefix-shaped (e.g. ``(nk,)`` for per-k intervals).
    n_moments : int (static) — ``p + 1`` for a degree-``p`` expansion.
    gram : False → diagonal moments ``μ_ℓ[…, j] = ⟨s_j|T_ℓ|s_j⟩``, shape
        ``S.shape[:-vec_ndim]``; True → Gram moments
        ``M_ℓ[…, β, γ] = ⟨s_β|T_ℓ|s_γ⟩``, shape ``(*B, n_src, n_src)``.
    consume : ``(carry, ℓ, μ_ℓ) -> carry`` or None.  ``ℓ`` is a Python int
        for ``ℓ ∈ {0, 1, n_moments−1}`` and a traced int32 inside the loop:
        index coefficient tables with ``lax.dynamic_index_in_dim`` or
        ``table[..., ℓ]``.  None stacks every moment (tests; memory
        ``n_moments × |μ|``).
    init : initial carry for ``consume``, or a callable ``init(μ_0)`` returning it
        (when the moment shape is only known once ``μ_0`` exists).
    stop : ``(carry, ℓ) -> bool`` or None — an a-posteriori exit, evaluated
        after the moments ``2ℓ`` and ``2ℓ+1`` are consumed (``ℓ`` traced);
        True ends the recurrence there (``lax.while_loop``; the moments above
        ``2ℓ+1`` are never formed, nor their H-applications).  None: the
        fixed-degree ``lax.fori_loop``.
    ket_gather : Gram only — ``v -> v_all``: the KET side of every inner
        product is ``ket_gather(v)`` (e.g. a ``lax.all_gather`` of the source
        axis inside ``shard_map``), so ``S`` may hold a source shard and the
        moments are the ``(n_src_local, n_src_all)`` panel.  One gather per
        recurrence step (``v_ℓ``; both doubling formulas reuse it).

    Returns
    -------
    The final carry (or the stacked ``(n_moments, *μ.shape)`` moments).
    Moments are complex; for Hermitian ``H`` diagonal moments are real up
    to rounding.

    Call inside the caller's ``jax.jit`` (a ``lax.fori_loop`` carries the
    recurrence; ``consume`` is traced once).
    """
    n = int(n_moments)
    if n < 1:
        raise ValueError(f"n_moments must be >= 1, got {n}")
    vec_ndim = int(vec_ndim)
    if vec_ndim < 1 or S.ndim < vec_ndim + (1 if gram else 0):
        raise ValueError(f"S of shape {S.shape} has no source axis before {vec_ndim} "
                         "vector axes")
    ip = _moment_inner(gram, vec_ndim)
    if gram and ket_gather is not None:
        ket = ket_gather
    else:
        ket = lambda v: v
    scaled = _scaled_operator(apply_H, a, b, S.ndim)
    S_k = ket(S)
    mu0 = ip(S, S_k)
    if consume is None:
        init = jnp.zeros((n,) + mu0.shape, mu0.dtype)

        def consume(acc, ell, mu):
            return lax.dynamic_update_index_in_dim(acc, mu.astype(acc.dtype), ell, 0)
    elif callable(init):
        init = init(mu0)
    carry = consume(init, 0, mu0)
    if n == 1:
        return carry
    v1 = scaled(S)
    mu1 = ip(v1, S_k)
    carry = consume(carry, 1, mu1)
    n_full = (n - 2) // 2

    def body(ell, st):
        vm, vl, c = st
        vp = 2.0 * scaled(vl) - vm
        vl_k = ket(vl)
        c = consume(c, 2 * ell, 2.0 * ip(vl, vl_k) - mu0)
        c = consume(c, 2 * ell + 1, 2.0 * ip(vp, vl_k) - mu1)
        return vl, vp, c

    if stop is None:
        _, vl, carry = lax.fori_loop(1, n_full + 1, body, (S, v1, carry))
        if n % 2 == 1:
            carry = consume(carry, n - 1, 2.0 * ip(vl, ket(vl)) - mu0)
        return carry

    def w_cond(st):
        return (st[0] <= n_full) & jnp.logical_not(st[4])

    def w_body(st):
        ell, vm, vl, c, _ = st
        vm, vl, c = body(ell, (vm, vl, c))
        return ell + 1, vm, vl, c, stop(c, ell)

    _, _, vl, carry, done = lax.while_loop(
        w_cond, w_body, (jnp.int32(1), S, v1, carry, jnp.asarray(False)))
    if n % 2 == 1:
        carry = lax.cond(done, lambda c: c,
                         lambda c: consume(c, n - 1, 2.0 * ip(vl, ket(vl)) - mu0), carry)
    return carry


def chebyshev_moment_sum(apply_H: Callable, S, a, b, coef, *, gram: bool = False,
                         vec_ndim: int = 1, ket_gather: Callable | None = None,
                         adaptive: int = 0, on_stop: Callable | None = None):
    """``Σ_ℓ coef[j, …, ℓ] μ_ℓ`` from streamed moments (:func:`chebyshev_moments`).

    The scalar/matrix analogue of :func:`chebyshev_apply`: with resolvent or
    exponential coefficients it returns ``⟨s|f(H)|s⟩`` (diagonal) or
    ``S^† f(H) S`` (Gram) for every accumulator row ``j`` at
    ``⌊(p+1)/2⌋`` H-applications instead of ``p``.

    ``coef`` : ``(n_acc, *C, p+1)`` with ``C`` a prefix of the moment shape
    (``S.shape[:-vec_ndim]`` diagonal; ``(*B, n_src, n_src)`` Gram — e.g.
    per-element coefficients at ``z = E − Ω_βγ``).  Returns
    ``(n_acc, *moment_shape)``.  Memory: ``n_acc × |μ|`` plus three source
    blocks.

    ``adaptive`` = W > 0 (deck ``high_band_cheb_adaptive``): an a-posteriori
    stop.  The a-priori degree p assumes every moment as large as μ_0
    (``|T_ℓ| ≤ 1``).  Per row r of the moment shape's first axis (one k′) the
    measured ``ν_ℓ(r) = ‖μ_ℓ(r)‖_F / ‖μ_0(r)‖_F`` replaces that bound: the
    recurrence ends after the moments 2ℓ, 2ℓ+1 once, for every accumulator j
    and row r,

        Σ_{l > 2ℓ+1} |c_{j,r,l}| · max(ν over the last W moments of row r) ≤ τ_j,

    with ``τ_j = max_r |c_{j,r,p_j(r)}|`` (``p_j(r)`` the row's last nonzero
    coefficient): the truncation level the planner accepted for accumulator j.
    The envelope starts at 1 (the a-priori bound), so nothing stops before W
    measured moments; the rows of one call stop together.  ``on_stop(ℓ_last,
    n)`` is a host callback with the last moment index formed.
    """
    coef = jnp.asarray(coef)
    n = int(coef.shape[-1])
    lead = S.shape[:S.ndim - vec_ndim]
    mshape = (lead[:-1] + (lead[-1], lead[-1])) if gram else lead
    nd = 1 + len(mshape)
    dtype = jnp.result_type(S.dtype, coef.dtype)

    def consume(acc, ell, mu):
        c = lax.dynamic_index_in_dim(coef, ell, axis=coef.ndim - 1, keepdims=False)
        return acc + _lead(c, nd).astype(dtype) * mu[None]

    if gram and ket_gather is not None:
        init = lambda mu0: jnp.zeros((coef.shape[0],) + mu0.shape, dtype)
    else:
        init = jnp.zeros((coef.shape[0],) + mshape, dtype)
    if not adaptive or int(adaptive) <= 0:
        return chebyshev_moments(apply_H, S, a, b, n, gram=gram, vec_ndim=vec_ndim,
                                 consume=consume, init=init, ket_gather=ket_gather)
    W, rows, n_acc = int(adaptive), int(mshape[0]), int(coef.shape[0])
    ca = jnp.abs(coef)
    csum = jnp.cumsum(ca[..., ::-1], axis=-1)[..., ::-1]                  # Σ_{l' >= l}
    suf = jnp.concatenate([csum[..., 1:], jnp.zeros_like(csum[..., :1])], axis=-1)
    nz = ca > 0
    last = (n - 1) - jnp.argmax(nz[..., ::-1], axis=-1)                   # (n_acc, *C)
    c_last = jnp.where(jnp.any(nz, axis=-1),
                       jnp.take_along_axis(ca, last[..., None], axis=-1)[..., 0], 0.0)
    tau = jnp.max(c_last.reshape(n_acc, -1), axis=1)                       # (n_acc,)
    if coef.ndim == 2:                                                     # shared rows
        suf_r = jnp.broadcast_to(suf[:, None, :], (n_acc, rows, n))
    else:                                                                  # C = (rows, ...)
        suf_r = jnp.max(suf.reshape(n_acc, rows, -1, n), axis=2)

    def consume_a(carry, ell, mu):
        acc, ring, nrm0, lmax = carry
        am = jnp.abs(mu)
        f = jnp.sqrt(jnp.sum((am * am).reshape(rows, -1), axis=1))
        ell_a = jnp.asarray(ell, jnp.int32)
        nrm0 = jnp.where(ell_a == 0, f, nrm0)
        ring = lax.dynamic_update_index_in_dim(
            ring, f / jnp.where(nrm0 > 0, nrm0, 1.0), ell_a % W, 0)
        return consume(acc, ell, mu), ring, nrm0, jnp.maximum(lmax, ell_a)

    def stop(carry, ell):
        _, ring, nrm0, _ = carry
        s_l = lax.dynamic_index_in_dim(suf_r, jnp.minimum(2 * ell + 1, n - 1), axis=2,
                                       keepdims=False)                     # (n_acc, rows)
        ok = (s_l * jnp.max(ring, axis=0)[None, :] <= tau[:, None]) | (nrm0 <= 0)[None, :]
        return jnp.all(ok)

    extra = (jnp.ones((W, rows), jnp.float64), jnp.zeros((rows,), jnp.float64), jnp.int32(0))
    init_a = ((lambda mu0: (init(mu0),) + extra) if callable(init) else (init,) + extra)
    acc, _, _, lmax = chebyshev_moments(apply_H, S, a, b, n, gram=gram, vec_ndim=vec_ndim,
                                        consume=consume_a, init=init_a,
                                        ket_gather=ket_gather, stop=stop)
    if on_stop is not None:
        jax.debug.callback(on_stop, lmax, n)
    return acc


# ═══════════════════════════════════════════════════════════════════════
#  Krylov solvers with a status report
# ═══════════════════════════════════════════════════════════════════════

def _cdot(x, y, ncol):
    """Per-column ⟨x, y⟩ = Σ conj(x) y over the vector axes."""
    return jnp.sum(jnp.conj(x) * y, axis=tuple(range(ncol, x.ndim)))


def _cnorm(x, ncol):
    return jnp.sqrt(jnp.sum(jnp.abs(x) ** 2, axis=tuple(range(ncol, x.ndim))))


def _status(apply_A, x, b, bnorm, iters, ncol, tol):
    """True residual ``‖b − A x‖`` (one extra application) and the report."""
    res = _cnorm(b - apply_A(x), ncol)
    rel = res / jnp.where(bnorm > 0, bnorm, 1.0)
    return {"residual": res, "relative_residual": rel, "iterations": iters,
            "converged": rel <= tol}


def projected_pcg(apply_op: Callable, b, precond: Callable | None = None, *,
                  tol: float = 1e-10, maxiter: int = 500, x0=None,
                  ncol_axes: int = 1):
    """Preconditioned CG for ``A x = b``, ``A`` Hermitian positive definite.

    Every column (the leading ``ncol_axes`` axes of ``b``) converges on its
    own: a column freezes once its recurrence residual satisfies
    ``‖r‖ ≤ tol ‖b‖``; the loop ends when all columns have frozen or at
    ``maxiter``.  "Projected" is the caller's: pass ``apply_op`` = the lifted
    or projected operator and ``b`` in its range; this routine adds no
    projection (a lifted operator that is HPD on the whole space keeps the
    exact solution in ``range(Q)`` without one).

    Parameters
    ----------
    apply_op : callable ``x -> A x``, jittable, shape-preserving.
    b : array ``(*cols, *vector)``.
    precond : callable ``r -> M r`` (``M`` Hermitian positive definite), or None.
    tol : relative residual target per column.
    maxiter : iteration cap (one ``apply_op`` per iteration).
    x0 : optional initial guess.
    ncol_axes : number of leading column axes.

    Returns
    -------
    x : solution, shape of ``b``.
    info : dict of ``cols``-shaped arrays — ``residual`` (true ``‖b − A x‖``,
        recomputed at exit), ``relative_residual``, ``iterations`` (int32,
        per column), ``converged`` (bool, the TRUE relative residual ≤ tol).
    """
    M = precond if precond is not None else (lambda r: r)
    n = ncol_axes
    bnorm = _cnorm(b, n)
    x = jnp.zeros_like(b) if x0 is None else x0.astype(b.dtype)
    r = b - apply_op(x) if x0 is not None else b
    z = M(r)
    rz = jnp.real(_cdot(r, z, n))
    thresh = tol * bnorm
    active = (_cnorm(r, n) > thresh) & (bnorm > 0)
    iters = jnp.zeros(bnorm.shape, jnp.int32)

    def cond(state):
        _, _, _, _, active, _, it = state
        return jnp.any(active) & (it < maxiter)

    def body(state):
        x, r, p, rz, active, iters, it = state
        Ap = apply_op(p)
        pAp = jnp.real(_cdot(p, Ap, n))
        alpha = jnp.where(active & (pAp > 0), rz / jnp.where(pAp > 0, pAp, 1.0), 0.0)
        x = x + _lead(alpha, x.ndim) * p
        r = r - _lead(alpha, r.ndim) * Ap
        z = M(r)
        rz_new = jnp.real(_cdot(r, z, n))
        beta = jnp.where(active & (rz > 0), rz_new / jnp.where(rz > 0, rz, 1.0), 0.0)
        p = z + _lead(beta, p.ndim) * p
        iters = iters + active.astype(jnp.int32)
        active = active & (_cnorm(r, n) > thresh)
        rz = jnp.where(active, rz_new, rz)
        return x, r, p, rz, active, iters, it + 1

    x, r, p, rz, active, iters, _ = lax.while_loop(
        cond, body, (x, r, z, rz, active, iters, jnp.int32(0)))
    return x, _status(apply_op, x, b, bnorm, iters, n, tol)


def shifted_solve(apply_op: Callable, b, shift, precond: Callable | None = None, *,
                  tol: float = 1e-10, maxiter: int = 500, ncol_axes: int = 1):
    """Right-preconditioned BiCGStab for ``(A + shift·I) x = b``.

    ``A`` Hermitian (``Δ`` on the high space), ``shift`` complex (``±iu``),
    scalar or ``cols``-shaped.  ``A + iu`` is normal but not Hermitian and,
    for complex ``A``, not complex-symmetric, so neither CG nor COCG applies;
    BiCGStab needs two operator and two preconditioner applications per
    iteration.  Per-column freezing as in :func:`projected_pcg`; a column whose
    intermediate residual ``s`` already converges takes the half step.

    Parameters
    ----------
    apply_op : callable ``x -> A x``.
    b : array ``(*cols, *vector)``.
    shift : complex scalar or array of shape ``cols``.
    precond : callable ``r -> M r`` approximating ``(A + shift)^{-1}``, or None.
    tol, maxiter, ncol_axes : as in :func:`projected_pcg` (``maxiter`` counts
        BiCGStab iterations, two ``apply_op`` each).

    Returns
    -------
    x, info : as in :func:`projected_pcg` (``info['iterations']`` are BiCGStab
        iterations; operator applications are twice that).
    """
    M = precond if precond is not None else (lambda r: r)
    n = ncol_axes
    shift = jnp.asarray(shift, dtype=jnp.complex128)
    sh = lambda v: _lead(shift, v.ndim) if shift.ndim else shift

    def A(v):
        return apply_op(v) + sh(v) * v

    bnorm = _cnorm(b, n)
    thresh = tol * bnorm
    x = jnp.zeros_like(b)
    r = b
    rhat = b
    one = jnp.ones(bnorm.shape, jnp.complex128)
    rho, alpha, omega = one, one, one
    v = jnp.zeros_like(b)
    p = jnp.zeros_like(b)
    active = (bnorm > 0) & (bnorm > thresh)
    iters = jnp.zeros(bnorm.shape, jnp.int32)
    safe = lambda d: jnp.where(jnp.abs(d) > 0, d, 1.0)

    def cond(state):
        return jnp.any(state[8]) & (state[10] < maxiter)

    def body(state):
        x, r, p, v, rho, alpha, omega, _, active, iters, it = state
        L = lambda c, ref: _lead(c, ref.ndim)
        rho_new = _cdot(rhat, r, n)
        beta = (rho_new / safe(rho)) * (alpha / safe(omega))
        p = r + L(beta, p) * (p - L(omega, p) * v)
        phat = M(p)
        v = A(phat)
        alpha_new = jnp.where(active, rho_new / safe(_cdot(rhat, v, n)), 0.0)
        s = r - L(alpha_new, r) * v
        s_conv = _cnorm(s, n) <= thresh
        shat = M(s)
        t = A(shat)
        tt = jnp.real(_cdot(t, t, n))
        omega_new = jnp.where(active & ~s_conv & (tt > 0),
                              _cdot(t, s, n) / jnp.where(tt > 0, tt, 1.0), 0.0)
        x = x + L(alpha_new, x) * phat + L(omega_new, x) * shat
        r = s - L(omega_new, s) * t
        iters = iters + active.astype(jnp.int32)
        new_active = active & (_cnorm(r, n) > thresh)
        rho = jnp.where(active, rho_new, rho)
        alpha = jnp.where(active, alpha_new, alpha)
        omega = jnp.where(active, omega_new, omega)
        return x, r, p, v, rho, alpha, omega, s, new_active, iters, it + 1

    state = (x, r, p, v, rho, alpha, omega, r, active, iters, jnp.int32(0))
    x, *_rest = lax.while_loop(cond, body, state)
    iters = _rest[8]
    return x, _status(A, x, b, bnorm, iters, n, tol)


def multishift_cg(apply_op: Callable, b, shifts, *, tol: float = 1e-10,
                  maxiter: int = 500, ncol_axes: int = 1):
    """Unpreconditioned multi-shift CG: ``(A + σ_j) x_j = b`` for all ``σ_j``.

    ``A`` Hermitian positive definite; ``σ_j`` complex with ``A + σ_j``
    nonsingular on the Krylov space (``σ = ±iu``, or real ``σ > −λ_min``).
    Base CG on ``A``; every shifted residual is collinear with the base one,
    ``r^σ_k = ζ^σ_k r_k`` (shift invariance of ``K_k(A, b)``), with
    (Jegerlehner, hep-lat/9612014, for ``A + σ``)

        ζ_{k+1} = ζ_k ζ_{k−1} α_{k−1} /
                  [α_{k−1} ζ_{k−1}(1 + α_k σ) + α_k β_{k−1}(ζ_{k−1} − ζ_k)],
        α^σ_k = α_k ζ_{k+1}/ζ_k,   β^σ_k = β_k (ζ_{k+1}/ζ_k)²,
        x^σ_{k+1} = x^σ_k + α^σ_k p^σ_k,   p^σ_{k+1} = ζ_{k+1} r_{k+1} + β^σ_k p^σ_k,

    (α_{−1} = 1, ζ_{−1} = ζ_0 = 1, β_{−1} = 0).  For complex σ this is FOM on
    the Lanczos basis (``T_k + σ`` nonsingular because ``T_k`` is Hermitian).
    One operator application per iteration serves every shift; no
    preconditioner (it would break the shift invariance).  A column stops when
    every shift's residual ``|ζ^σ_k| ‖r_k‖ ≤ tol ‖b‖``.

    Parameters
    ----------
    apply_op : callable ``x -> A x``.
    b : array ``(*cols, *vector)``.
    shifts : sequence of complex scalars ``(n_shift,)``.
    tol, maxiter, ncol_axes : as in :func:`projected_pcg`.

    Returns
    -------
    xs : ``(n_shift, *b.shape)`` complex.
    info : dict with ``(n_shift, *cols)`` ``residual``/``relative_residual``/
        ``converged`` (true residuals, recomputed: ``n_shift`` extra
        applications) and ``(*cols)`` ``iterations``.
    """
    n = ncol_axes
    sig = jnp.asarray(np.asarray(shifts, dtype=np.complex128))
    ns_ = sig.shape[0]
    cols = b.shape[:n]
    Ls = lambda c, ref: c.reshape(c.shape + (1,) * (ref.ndim - c.ndim))
    bnorm = _cnorm(b, n)
    thresh = tol * bnorm
    x = jnp.zeros_like(b)
    r = b
    p = b
    xs = jnp.zeros((ns_,) + b.shape, jnp.complex128)
    ps = jnp.broadcast_to(b[None], (ns_,) + b.shape).astype(jnp.complex128)
    rr = jnp.real(_cdot(r, r, n))
    one_c = jnp.ones((ns_,) + cols, jnp.complex128)
    zeta, zeta_old = one_c, one_c
    alpha_old = jnp.ones(cols, jnp.float64)
    beta_old = jnp.zeros(cols, jnp.float64)
    active = (bnorm > 0)
    iters = jnp.zeros(cols, jnp.int32)
    sigb = sig.reshape((ns_,) + (1,) * len(cols))

    def cond(state):
        return jnp.any(state[10]) & (state[12] < maxiter)

    def body(state):
        (x, r, p, xs, ps, rr, zeta, zeta_old, alpha_old, beta_old,
         active, iters, it) = state
        Ap = apply_op(p)
        pAp = jnp.real(_cdot(p, Ap, n))
        alpha = jnp.where(active & (pAp > 0), rr / jnp.where(pAp > 0, pAp, 1.0), 0.0)
        den = (alpha_old * zeta_old * (1.0 + alpha * sigb)
               + alpha * beta_old * (zeta_old - zeta))
        zeta_new = jnp.where(active, zeta * zeta_old * alpha_old
                             / jnp.where(jnp.abs(den) > 0, den, 1.0), zeta)
        nz = jnp.abs(zeta) > 0
        ratio = jnp.where(nz, zeta_new / jnp.where(nz, zeta, 1.0), 0.0)
        alpha_s = jnp.where(active, alpha * ratio, 0.0)
        xs = xs + Ls(alpha_s, xs) * ps
        x = x + Ls(alpha, x) * p
        r = r - Ls(alpha, r) * Ap
        rr_new = jnp.real(_cdot(r, r, n))
        beta = jnp.where(active & (rr > 0), rr_new / jnp.where(rr > 0, rr, 1.0), 0.0)
        beta_s = beta * ratio ** 2
        act_s = jnp.broadcast_to(active, (ns_,) + cols)
        ps = jnp.where(Ls(act_s, ps), Ls(zeta_new, ps) * r[None] + Ls(beta_s, ps) * ps, ps)
        p = jnp.where(Ls(active, p), r + Ls(beta, p) * p, p)
        iters = iters + active.astype(jnp.int32)
        rnorm = jnp.sqrt(jnp.maximum(rr_new, 0.0))
        shift_res = jnp.abs(zeta_new) * rnorm[None]
        new_active = active & jnp.any(shift_res > thresh[None], axis=0)
        zeta_old = jnp.where(active, zeta, zeta_old)
        alpha_old = jnp.where(active, alpha, alpha_old)
        beta_old = jnp.where(active, beta, beta_old)
        rr = jnp.where(active, rr_new, rr)
        return (x, r, p, xs, ps, rr, zeta_new, zeta_old, alpha_old, beta_old,
                new_active, iters, it + 1)

    state = (x, r, p, xs, ps, rr, zeta, zeta_old, alpha_old, beta_old,
             active, iters, jnp.int32(0))
    out = lax.while_loop(cond, body, state)
    xs, iters = out[3], out[11]
    res = jnp.stack([_cnorm(b - apply_op(xs[j]) - sig[j] * xs[j], n) for j in range(ns_)])
    rel = res / jnp.where(bnorm > 0, bnorm, 1.0)[None]
    return xs, {"residual": res, "relative_residual": rel, "iterations": iters,
                "converged": rel <= tol}


__all__ = [
    "resolvent_chebyshev_coefficients",
    "paired_resolvent_chebyshev_coefficients",
    "exponential_chebyshev_coefficients",
    "chebyshev_apply",
    "chebyshev_moments",
    "chebyshev_moment_sum",
    "projected_pcg",
    "shifted_solve",
    "multishift_cg",
]
