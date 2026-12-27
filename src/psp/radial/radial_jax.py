"""psp/radial_jax.py — Shared JAX radial transforms and uniform tables.

This module is the single backend for UPF radial data used to build:

- nonlocal projector form factors F_l(q)
- local ionic short-range transforms V_loc^SR(q)
- NLCC/core-charge transforms rho_core(G)

The representation is intentionally simple:

- radial functions are tabulated on a uniform q-grid
- host-side consumers use ``RadialTable.__call__`` / ``derivative()``
- JAX consumers use ``interp_uniform_jax`` directly

This avoids parallel SciPy spline and JAX table codepaths.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools

import jax
import jax.numpy as jnp
import numpy as np
from psp.radial_tables import erf_np, spherical_jn_np


@dataclass(frozen=True)
class RadialTable:
    """Uniformly tabulated 1-D radial function with zero exterior."""

    q0: float
    dq: float
    values: np.ndarray

    def __call__(self, q) -> np.ndarray:
        return interp_uniform_np(q, self.q0, self.dq, self.values)

    def derivative(self, order: int = 1) -> "RadialTable":
        if order != 1:
            raise NotImplementedError("Only first derivatives are supported")
        return RadialTable(
            q0=self.q0,
            dq=self.dq,
            values=differentiate_uniform_table(self.values, self.dq),
        )


def make_uniform_q_grid(q_max: float, n_q: int) -> np.ndarray:
    """Uniform q-grid including both endpoints."""
    return np.linspace(0.0, max(float(q_max), 1e-8), int(n_q))


def radial_weights(
    r: np.ndarray,
    rab: np.ndarray | None,
    *,
    scheme: str,
) -> np.ndarray:
    """Integration weights for radial transforms.

    Parameters
    ----------
    r : (n_r,)
    rab : (n_r,) or None
        QE radial integration measure when available.
    scheme : ``"rab"`` or ``"simpson_rab"`` or ``"trapz"``
    """
    r = np.asarray(r, dtype=float)
    if scheme == "rab":
        if rab is not None:
            return np.asarray(rab, dtype=float)
        scheme = "trapz"

    if scheme == "simpson_rab":
        if rab is None:
            raise ValueError("simpson_rab requires rab")
        n_r = len(r)
        w = np.ones(n_r, dtype=np.float64)
        w[0] = 1.0 / 3.0
        for i in range(1, n_r - 1, 2):
            w[i] = 4.0 / 3.0
        for i in range(2, n_r - 1, 2):
            w[i] = 2.0 / 3.0
        w[n_r - 1] = 1.0 / 3.0
        return w * np.asarray(rab, dtype=np.float64)

    if scheme == "trapz":
        dr = float(r[1] - r[0]) if len(r) > 1 else 1.0
        w = np.ones_like(r, dtype=np.float64)
        if len(r) > 0:
            w[0] = 0.5
            w[-1] = 0.5
        return w * dr

    raise ValueError(f"Unknown radial integration scheme: {scheme}")


def differentiate_uniform_table(values: np.ndarray, dq: float) -> np.ndarray:
    """Second-order finite-difference derivative on a uniform grid."""
    values = np.asarray(values, dtype=np.float64)
    deriv = np.empty_like(values)
    deriv[1:-1] = (values[2:] - values[:-2]) / (2.0 * dq)
    deriv[0] = (values[1] - values[0]) / dq
    deriv[-1] = (values[-1] - values[-2]) / dq
    return deriv


def interp_uniform_np(
    q,
    q0: float,
    dq: float,
    values: np.ndarray,
) -> np.ndarray:
    """Linear interpolation with zero outside the tabulated interval."""
    q_np = np.asarray(q, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    n_q = vals.shape[-1]
    q_max = q0 + dq * (n_q - 1)

    idx_f = (q_np - q0) / dq
    idx = np.floor(idx_f).astype(np.int64)
    idx = np.clip(idx, 0, n_q - 2)
    t = np.clip(idx_f - idx, 0.0, 1.0)

    left = np.take(vals, idx, axis=-1)
    right = np.take(vals, idx + 1, axis=-1)
    out = (1.0 - t) * left + t * right
    mask = (q_np >= q0) & (q_np <= q_max)
    return np.where(mask, out, 0.0)


def _linear_interp_uniform_jax(
    q: jax.Array,
    q0: float,
    dq: float,
    table: jax.Array,
    *,
    zero_exterior: bool,
) -> jax.Array:
    n_q = int(table.shape[-1])
    idx_f = (q / dq) if (isinstance(q0, (int, float)) and q0 == 0.0) else ((q - q0) / dq)
    idx = jnp.clip(jnp.floor(idx_f).astype(jnp.int32), 0, max(n_q - 2, 0))
    idx1 = jnp.minimum(idx + 1, max(n_q - 1, 0))
    t = jnp.clip(idx_f - idx.astype(q.dtype), 0.0, 1.0)
    out = (1.0 - t) * jnp.take(table, idx, axis=-1) + t * jnp.take(table, idx1, axis=-1)
    if zero_exterior:
        q_max = q0 + dq * (n_q - 1)
        out = jnp.where((q >= q0) & (q <= q_max), out, 0.0)
    return out


@jax.jit
def interp_uniform_jax(
    q: jax.Array,
    q0: float,
    dq: float,
    table: jax.Array,
) -> jax.Array:
    """Linear interpolation with zero outside the tabulated interval.

    Parameters
    ----------
    q : (...,)
    table : (...table_axes, n_q)
    """
    return _linear_interp_uniform_jax(q, q0, dq, table, zero_exterior=True)


def cubic_stencil_uniform_jax(
    q: jax.Array,
    q0: float,
    dq: float,
    n_q: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None:
    """Centered 4-point cubic Lagrange stencil ``(i0, w0, w1, w2, w3)`` on a uniform grid.

    Returns ``None`` for degenerate tables with ``n_q < 4`` so callers fall back
    to linear interpolation.
    """
    n_q = int(n_q)
    if n_q < 4:
        return None
    x = (q / dq) if (isinstance(q0, (int, float)) and q0 == 0.0) else ((q - q0) / dq)
    i0 = jnp.clip(jnp.floor(x).astype(jnp.int32) - 1, 0, n_q - 4)
    u = jnp.clip(x - i0.astype(q.dtype), 0.0, 3.0)
    um1 = 1.0 - u
    um2 = 2.0 - u
    um3 = 3.0 - u
    w0 = (um1 * um2 * um3) / 6.0
    w1 = (u * um2 * um3) / 2.0
    w2 = (-u * um1 * um3) / 2.0
    w3 = (u * um1 * um2) / 6.0
    return i0, w0, w1, w2, w3


def _apply_cubic_stencil_jax(table: jax.Array, stencil) -> jax.Array:
    i0, w0, w1, w2, w3 = stencil
    return (
        w0 * jnp.take(table, i0, axis=-1)
        + w1 * jnp.take(table, i0 + 1, axis=-1)
        + w2 * jnp.take(table, i0 + 2, axis=-1)
        + w3 * jnp.take(table, i0 + 3, axis=-1)
    )


def interp_uniform_cubic_jax(
    q: jax.Array,
    q0: float,
    dq: float,
    table: jax.Array,
    *,
    zero_exterior: bool = True,
) -> jax.Array:
    """4-point cubic Lagrange interpolation on a uniform q-grid (linear if ``n_q < 4``).

    Parameters
    ----------
    q : (...,)
    q0, dq : table origin and spacing
    table : (...table_axes, n_q)
    zero_exterior : bool
        When True (default), zero outputs outside ``[q0, q0 + dq * (n_q - 1)]``;
        when False, clamp to table endpoints.
    """
    n_q = int(table.shape[-1])
    stencil = cubic_stencil_uniform_jax(q, q0, dq, n_q)
    if stencil is None:
        return _linear_interp_uniform_jax(q, q0, dq, table, zero_exterior=zero_exterior)
    val = _apply_cubic_stencil_jax(table, stencil)
    if zero_exterior:
        q_max = q0 + dq * (n_q - 1)
        val = jnp.where((q >= q0) & (q <= q_max), val, 0.0)
    return val


def interp_uniform_cubic_pair_jax(
    q: jax.Array,
    q0: float,
    dq: float,
    table_a: jax.Array,
    table_b: jax.Array,
    *,
    zero_exterior: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate two uniform radial tables at ``q`` sharing ONE cubic stencil."""
    n_q = int(table_a.shape[-1])
    stencil = cubic_stencil_uniform_jax(q, q0, dq, n_q)
    if stencil is not None:
        a = _apply_cubic_stencil_jax(table_a, stencil)
        b = _apply_cubic_stencil_jax(table_b, stencil)
        if zero_exterior:
            q_max = q0 + dq * (n_q - 1)
            mask = (q >= q0) & (q <= q_max)
            a = jnp.where(mask, a, 0.0)
            b = jnp.where(mask, b, 0.0)
        return a, b
    return (
        _linear_interp_uniform_jax(q, q0, dq, table_a, zero_exterior=zero_exterior),
        _linear_interp_uniform_jax(q, q0, dq, table_b, zero_exterior=zero_exterior),
    )


def eigts_1d_tables(
    tau_crys,
    axes: tuple,
    *,
    xp=jnp,
) -> tuple:
    """Separable 1-D atomic phase tables ``exp(-2πi τ_d · g_d)`` for ``d = 0, 1, 2``.

    Integer lattice shifts leave ``exp(-2πi τ · G)`` invariant for integer Miller
    indices ``G``; wrapping ``tau_crys`` to ``[0, 1)`` avoids sin/cos argument-
    reduction precision loss on large supercells or shifted coordinates.
    """
    tau = xp.asarray(tau_crys, dtype=xp.float64)
    tau_frac = tau - xp.floor(tau)
    phase = -2j * xp.pi
    return tuple(
        xp.exp(phase * (tau_frac[:, d : d + 1] * xp.asarray(axes[d], dtype=xp.float64)[None, :]))
        for d in range(3)
    )


_BESSEL_SMALL_THRESH = (0.2, 0.4, 0.8, 1.3, 1.8, 2.3)


def _spherical_jn_taylor(l: int, x: jax.Array, x2: jax.Array, n_terms: int = 12) -> jax.Array:
    """Small-x Horner Taylor series for spherical Bessel j_l(x), accurate to <1e-15."""
    double_fact = 1.0
    for k in range(1, 2 * l + 2, 2):
        double_fact *= float(k)
    acc = jnp.ones_like(x)
    for k in range(n_terms, 0, -1):
        denom = float(2 * k * (2 * l + 2 * k + 1))
        acc = 1.0 - acc * (x2 / denom)
    if l == 0:
        xl = jnp.ones_like(x)
    elif l == 1:
        xl = x
    elif l == 2:
        xl = x2
    elif l == 3:
        xl = x * x2
    elif l == 4:
        xl = x2 * x2
    elif l == 5:
        xl = x * (x2 * x2)
    else:
        xl = x ** l
    return (xl / double_fact) * acc


def _spherical_jn_closed_from_sincos(
    l: int,
    x: jax.Array,
    x2: jax.Array,
    sinx: jax.Array,
    cosx: jax.Array,
    inv: jax.Array,
    inv2: jax.Array,
) -> jax.Array:
    """Closed-form spherical Bessel j_l(x) for l = 0..5 sharing precomputed sin/cos/inv.

    Assumes ``inv = 1 / where(|x| < 0.2, 1.0, x)`` and ``inv2 = inv * inv``.
    Matches ``scipy.special.spherical_jn`` to <= 4e-15 across all real x.
    """
    thresh = _BESSEL_SMALL_THRESH[l]
    small = jnp.abs(x) < thresh
    if l == 0:
        large = sinx * inv
        n_terms = 6
    elif l == 1:
        large = (sinx * inv - cosx) * inv
        n_terms = 7
    elif l == 2:
        large = ((3.0 * inv2 - 1.0) * sinx - 3.0 * inv * cosx) * inv
        n_terms = 9
    elif l == 3:
        large = ((15.0 * inv2 - 6.0) * inv * sinx - (15.0 * inv2 - 1.0) * cosx) * inv
        n_terms = 10
    elif l == 4:
        inv4 = inv2 * inv2
        large = (
            (105.0 * inv4 - 45.0 * inv2 + 1.0) * sinx
            - (105.0 * inv2 - 10.0) * inv * cosx
        ) * inv
        n_terms = 11
    elif l == 5:
        inv4 = inv2 * inv2
        large = (
            (945.0 * inv4 - 420.0 * inv2 + 15.0) * inv * sinx
            - (945.0 * inv4 - 105.0 * inv2 + 1.0) * cosx
        ) * inv
        n_terms = 12
    else:
        raise ValueError(f"closed-form spherical_jn only defined for 0 <= l <= 5, got {l}")
    jl_small = _spherical_jn_taylor(l, x, x2, n_terms=n_terms)
    return jnp.where(small, jl_small, large)


def spherical_jn_jax(l: int, x: jax.Array) -> jax.Array:
    """Spherical Bessel j_l(x): closed-form + small-x Taylor for l <= 5, Miller fallback for l >= 6.

    Closed-form Rayleigh formulas for l = 0..5 share one ``sin(x)``/``cos(x)``
    pair and avoid the 80-iteration Miller ``fori_loop``, matching
    ``scipy.special.spherical_jn`` to <= 4e-15 across all real x.
    """
    if 0 <= l <= 5:
        sx = jnp.where(jnp.abs(x) < _BESSEL_SMALL_THRESH[0], 1.0, x)
        inv = 1.0 / sx
        inv2 = inv * inv
        sinx = jnp.sin(sx)
        cosx = jnp.cos(sx)
        return _spherical_jn_closed_from_sincos(l, x, x * x, sinx, cosx, inv, inv2)

    # Miller's backward recurrence fallback for l >= 6.
    small = jnp.abs(x) < 0.1
    sx = jnp.where(small, 1.0, x)
    sinx = jnp.sin(sx)
    j0_exact = sinx / sx

    l_start = max(l + 30, 80)

    def _miller_body(step, carry):
        jn_lo, jn_hi, jl_unnorm = carry
        n = l_start - step
        jn_prev = (2 * n + 1) / sx * jn_lo - jn_hi
        jl_unnorm = jnp.where(n - 1 == l, jn_prev, jl_unnorm)
        return (jn_prev, jn_lo, jl_unnorm)

    init = (jnp.ones_like(sx), jnp.zeros_like(sx), jnp.zeros_like(sx))
    jn_lo, _, jl_unnorm = jax.lax.fori_loop(0, l_start, _miller_body, init)

    scale = j0_exact / jn_lo
    jl_large = jl_unnorm * scale
    jl_small = _spherical_jn_taylor(l, x, x * x, n_terms=8)
    return jnp.where(small, jl_small, jl_large)


def spherical_jn_deriv_jax(l: int, x: jax.Array) -> jax.Array:
    """Derivative j'_l(x), stable near x=0."""
    if l == 0:
        return -spherical_jn_jax(1, x)
    jl = spherical_jn_jax(l, x)
    jlm1 = spherical_jn_jax(l - 1, x)
    safe_x = jnp.where(jnp.abs(x) < 1e-30, 1e-30, x)
    return jlm1 - (l + 1) / safe_x * jl


@functools.partial(jax.jit, static_argnames=("l",))
def spherical_hankel_table_jax(
    l: int,
    r: jax.Array,
    f_r: jax.Array,
    q: jax.Array,
    weights: jax.Array,
) -> jax.Array:
    """Tabulate ∫ dr r² f(r) j_l(qr) for one radial function."""
    qr = q[:, None] * r[None, :]
    j_l = spherical_jn_jax(l, qr)
    return j_l @ (r * r * f_r * weights)


@functools.partial(jax.jit, static_argnames=("l",))
def spherical_hankel_table_batch_jax(
    l: int,
    r: jax.Array,
    f_br: jax.Array,
    q: jax.Array,
    weights: jax.Array,
) -> jax.Array:
    """Batch version for multiple radial functions with the same l.

    Parameters
    ----------
    f_br : (n_f, n_r)
    Returns
    -------
    (n_f, n_q)
    """
    qr = q[:, None] * r[None, :]
    j_l = spherical_jn_jax(l, qr)
    weighted_f = f_br * (r * r * weights)[None, :]
    return weighted_f @ j_l.T


@functools.partial(jax.jit, static_argnames=("orders",))
def spherical_hankel_table_multi_l_jax(
    orders: tuple[int, ...],
    r: jax.Array,
    f_groups: tuple[jax.Array, ...],
    q: jax.Array,
    weights: jax.Array,
) -> tuple[jax.Array, ...]:
    """Batched multi-order Hankel transforms sharing ONE ``qr``, ``sin(qr)``, ``cos(qr)``.

    Parameters
    ----------
    orders   : static tuple of Bessel orders (e.g. ``(0, 1, 2, 3)``)
    r        : (n_r,) radial grid
    f_groups : tuple of ``(n_f_k, n_r)`` radial inputs, one per order
    q        : (n_q,) momentum grid
    weights  : (n_r,) radial quadrature weights (including ``rab``)

    Returns
    -------
    tuple of ``(n_f_k, n_q)`` transformed tables matching ``f_groups``.
    """
    qr = q[:, None] * r[None, :]
    r2w = (r * r * weights)[None, :]
    use_shared_sincos = any(0 <= l <= 5 for l in orders)
    if use_shared_sincos:
        qr2 = qr * qr
        sx = jnp.where(jnp.abs(qr) < _BESSEL_SMALL_THRESH[0], 1.0, qr)
        inv = 1.0 / sx
        inv2 = inv * inv
        sinx = jnp.sin(sx)
        cosx = jnp.cos(sx)
    out = []
    for l_val, f_br in zip(orders, f_groups):
        if 0 <= l_val <= 5:
            j_l = _spherical_jn_closed_from_sincos(
                l_val, qr, qr2, sinx, cosx, inv, inv2)
        else:
            j_l = spherical_jn_jax(l_val, qr)
        out.append((f_br * r2w) @ j_l.T)
    return tuple(out)


def _spherical_hankel_table_np(
    l: int,
    r: np.ndarray,
    f_r: np.ndarray,
    q: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """CPU-only Hankel transform: ∫ dr r² f(r) j_l(qr) w(r) (pure NumPy, no JIT/SciPy)."""
    r = np.asarray(r, dtype=np.float64)
    f_r = np.asarray(f_r, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    qr = q[:, None] * r[None, :]                         # (n_q, n_r)
    j_l = spherical_jn_np(l, qr)                         # (n_q, n_r)
    integrand = j_l * (r * r * f_r)[None, :] * weights[None, :]
    return np.sum(integrand, axis=1)                      # (n_q,)


def make_projector_table(
    l: int,
    r: np.ndarray,
    beta_r: np.ndarray,
    q_grid: np.ndarray,
    weights: np.ndarray,
) -> RadialTable:
    """F_l(q) table for one beta projector."""
    values = _spherical_hankel_table_np(l, r, beta_r, q_grid, weights)
    return RadialTable(q0=float(q_grid[0]), dq=float(q_grid[1] - q_grid[0]), values=values)


def make_local_sr_table(
    r: np.ndarray,
    vloc_r: np.ndarray,
    z_valence: float,
    q_grid: np.ndarray,
    weights: np.ndarray,
) -> RadialTable:
    """QE short-range local-potential transform table."""
    r_np = np.asarray(r, dtype=np.float64)
    v_np = np.asarray(vloc_r, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = v_np + z_valence * 2.0 * np.where(
            r_np > 0.0,
            erf_np(r_np) / r_np,
            2.0 / np.sqrt(np.pi),
        )
    values = _spherical_hankel_table_np(0, r_np, sr, np.asarray(q_grid), weights)
    return RadialTable(q0=float(q_grid[0]), dq=float(q_grid[1] - q_grid[0]), values=values)


def make_core_charge_table(
    r: np.ndarray,
    rho_core_r: np.ndarray,
    q_grid: np.ndarray,
    weights: np.ndarray,
) -> RadialTable:
    """NLCC/core-charge l=0 transform table."""
    values = _spherical_hankel_table_np(0, r, rho_core_r, np.asarray(q_grid), weights)
    return RadialTable(q0=float(q_grid[0]), dq=float(q_grid[1] - q_grid[0]), values=values)


__all__ = [
    "RadialTable",
    "_spherical_hankel_table_np",
    "cubic_stencil_uniform_jax",
    "differentiate_uniform_table",
    "eigts_1d_tables",
    "interp_uniform_cubic_jax",
    "interp_uniform_cubic_pair_jax",
    "interp_uniform_jax",
    "interp_uniform_np",
    "make_core_charge_table",
    "make_local_sr_table",
    "make_projector_table",
    "make_uniform_q_grid",
    "radial_weights",
    "spherical_hankel_table_batch_jax",
    "spherical_hankel_table_jax",
    "spherical_hankel_table_multi_l_jax",
    "erf_np",
    "spherical_jn_deriv_jax",
    "spherical_jn_jax",
    "spherical_jn_np",
]
