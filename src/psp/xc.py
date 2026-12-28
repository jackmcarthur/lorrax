"""psp/xc.py — Exchange-correlation potentials via autodiff.

Computes V_xc on the real-space grid for any functional that maps
density quantities → energy per electron.  The functional is a callable:

  LDA:       eps_xc(rho)             → ε_xc  (energy/electron, Ry)
  GGA:       eps_xc(rho, sigma)      → ε_xc
  meta-GGA:  eps_xc(rho, sigma, tau) → ε_xc

V_xc is obtained by autodiff of E_xc = Σ ρ · ε_xc w.r.t. each input,
plus the GGA divergence correction for gradient-dependent terms.
All functionals go through one code path.

Usage
-----
    from psp.xc import compute_V_xc, pbe_functional
    V_xc = compute_V_xc(rho_total, rho_G_total, G_cart, pbe_functional)
"""
from __future__ import annotations

from enum import Enum
import math
from typing import Callable

import jax
import jax.numpy as jnp

from common.fft_helpers import SphereBoxPlan


# ═══════════════════════════════════════════════════════════════════════
#  Exact LibXC / PBE96 unpolarized constants (Hartree internal; ×2 → Ry)
# ═══════════════════════════════════════════════════════════════════════

_PBE_KAPPA = 0.804
_PBE_MU = 0.2195149727645171
_PBE_CX = -0.75 * (3.0 / math.pi) ** (1.0 / 3.0)
_PBE_CS = 4.0 * (3.0 * math.pi ** 2) ** (2.0 / 3.0)

_PW92_A = 0.0310907
_PW92_ALPHA1 = 0.21370
_PW92_B1 = 7.5957
_PW92_B2 = 3.5876
_PW92_B3 = 1.6382
_PW92_B4 = 0.49294

_PBE_GAMMA = (1.0 - math.log(2.0)) / (math.pi ** 2)
_PBE_BETA = 0.06672455060314922
_PBE_BETA_OVER_GAMMA = _PBE_BETA / _PBE_GAMMA
_PBE_CT = (16.0 / math.pi) * (3.0 * math.pi ** 2) ** (1.0 / 3.0)
_PBE_RS_PREF = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
_PBE_DENS_THRESH = 2.0e-15


# ═══════════════════════════════════════════════════════════════════════
#  Functional registry
# ═══════════════════════════════════════════════════════════════════════

class XCLevel(Enum):
    """What input quantities the functional depends on."""
    LDA = "lda"           # ε(ρ)
    GGA = "gga"           # ε(ρ, σ)         σ = |∇ρ|²
    MGGA = "mgga"         # ε(ρ, σ, τ)      τ = ½Σ|∇ψ_i|²


def _pbe_unpol_eps_and_derivs(
    rho: jax.Array,
    sigma: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Vectorized pure-JAX unpolarized PBE96 energy & analytic derivatives (Ry).

    Matches LibXC / ``jax_xc`` ``gga_x_pbe`` + ``gga_c_pbe`` (PW92 LDA core +
    PBE96 gradient enhancement) with zero ``jax_xc`` import, zero ``jax.vmap``,
    zero ``jax.grad``, and zero ``lax.cond``.  Overflow-free for all
    ``rho > 0`` and ``sigma >= 0``.

    Returns
    -------
    (eps_xc_ry, df_drho_lda_ry, df_drho_ry, df_dsigma_ry)
        Energy per electron ``ε_xc`` and partial derivatives of
        ``f(ρ, σ) = ρ · ε_xc(ρ, σ)`` in Ry.
    """
    rho, sigma = jnp.broadcast_arrays(
        jnp.asarray(rho, dtype=jnp.float64),
        jnp.asarray(sigma, dtype=jnp.float64),
    )
    active = rho > _PBE_DENS_THRESH
    r = jnp.where(active, rho, 1.0)
    sig = jnp.where(sigma >= 0.0, sigma, 0.0)

    r13 = jnp.cbrt(r)
    r43 = r * r13
    inv_r43 = 1.0 / r43
    r73 = r * r43
    r83 = r43 * r43

    # ── PBE96 exchange (Hartree) ──
    ex_lda = _PBE_CX * r13
    dfx_lda = (4.0 / 3.0) * ex_lda
    s2 = sig / (_PBE_CS * r83)
    mu_s2 = _PBE_MU * s2
    dx = _PBE_KAPPA + mu_s2
    fx = 1.0 + (_PBE_KAPPA * mu_s2) / dx
    ex = ex_lda * fx
    k_over_dx = _PBE_KAPPA / dx
    fx_p = _PBE_MU * (k_over_dx * k_over_dx)
    dfx_drho = dfx_lda * (fx - 2.0 * s2 * fx_p)
    dfx_dsigma = (_PBE_CX / _PBE_CS) * inv_r43 * fx_p

    # ── PW92 unpolarized LDA correlation (Hartree) ──
    rs = _PBE_RS_PREF / r13
    x = jnp.sqrt(rs)
    q0 = -2.0 * _PW92_A * (1.0 + _PW92_ALPHA1 * rs)
    q1 = 2.0 * _PW92_A * (
        x * (_PW92_B1 + x * (_PW92_B2 + x * (_PW92_B3 + x * _PW92_B4)))
    )
    log_term = jnp.log1p(1.0 / q1)
    ec_lda = q0 * log_term
    q1_p = _PW92_A * (
        _PW92_B1 / x + 2.0 * _PW92_B2 + x * (3.0 * _PW92_B3 + 4.0 * _PW92_B4 * x)
    )
    dec_drs = -2.0 * _PW92_A * _PW92_ALPHA1 * log_term - q0 * q1_p / (q1 * (q1 + 1.0))
    dfc_lda = ec_lda - (rs / 3.0) * dec_drs

    # ── PBE96 gradient correlation H (Hartree, overflow-free in y = A·t²) ──
    t2 = sig / (_PBE_CT * r73)
    w = jnp.expm1(-ec_lda / _PBE_GAMMA)
    A = _PBE_BETA_OVER_GAMMA / w
    y = A * t2
    q = y / (1.0 + y)
    denom_g = 1.0 + y * q
    g = t2 / denom_g
    bg = _PBE_BETA_OVER_GAMMA * g
    H = _PBE_GAMMA * jnp.log1p(bg)
    ec = ec_lda + H

    B_denom = 1.0 + bg
    dg_dt2 = ((1.0 + q) / (1.0 + y)) / denom_g / denom_g
    dH_dt2 = (_PBE_BETA / B_denom) * dg_dt2
    t2_dH_dt2 = (_PBE_BETA / B_denom) * (g / (1.0 + y)) * ((1.0 + q) / denom_g)
    Ag = y / denom_g
    dH_dec = -(q * (2.0 - q) * (Ag * Ag) * (1.0 + w)) / B_denom

    dfc_drho = ec - (rs / 3.0) * dec_drs * (1.0 + dH_dec) - (7.0 / 3.0) * t2_dH_dt2
    dfc_dsigma = (inv_r43 / _PBE_CT) * dH_dt2

    zero = jnp.zeros_like(r)
    return (
        jnp.where(active, 2.0 * (ex + ec), zero),
        jnp.where(active, 2.0 * (dfx_lda + dfc_lda), zero),
        jnp.where(active, 2.0 * (dfx_drho + dfc_drho), zero),
        jnp.where(active, 2.0 * (dfx_dsigma + dfc_dsigma), zero),
    )


def _pbe_unpol_derivs(
    rho: jax.Array,
    sigma: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Analytic ``(df_drho_lda, df_drho, df_dsigma)`` in Ry for unpolarized PBE96."""
    _, df_drho_lda, df_drho, df_dsigma = _pbe_unpol_eps_and_derivs(rho, sigma)
    return df_drho_lda, df_drho, df_dsigma


def _pbe_unpol_eps(rho: jax.Array, sigma: jax.Array) -> jax.Array:
    """Vectorized pure-JAX unpolarized PBE96 ``ε_xc(ρ, σ)`` in Ry per electron."""
    rho, sigma = jnp.broadcast_arrays(
        jnp.asarray(rho, dtype=jnp.float64),
        jnp.asarray(sigma, dtype=jnp.float64),
    )
    active = rho > _PBE_DENS_THRESH
    r = jnp.where(active, rho, 1.0)
    sig = jnp.where(sigma >= 0.0, sigma, 0.0)

    r13 = jnp.cbrt(r)
    r43 = r * r13
    r73 = r * r43
    r83 = r43 * r43

    ex_lda = _PBE_CX * r13
    mu_s2 = _PBE_MU * (sig / (_PBE_CS * r83))
    fx = 1.0 + (_PBE_KAPPA * mu_s2) / (_PBE_KAPPA + mu_s2)
    ex = ex_lda * fx

    rs = _PBE_RS_PREF / r13
    x = jnp.sqrt(rs)
    q0 = -2.0 * _PW92_A * (1.0 + _PW92_ALPHA1 * rs)
    q1 = 2.0 * _PW92_A * (
        x * (_PW92_B1 + x * (_PW92_B2 + x * (_PW92_B3 + x * _PW92_B4)))
    )
    ec_lda = q0 * jnp.log1p(1.0 / q1)

    t2 = sig / (_PBE_CT * r73)
    A = _PBE_BETA_OVER_GAMMA / jnp.expm1(-ec_lda / _PBE_GAMMA)
    y = A * t2
    g = t2 / (1.0 + y * (y / (1.0 + y)))
    H = _PBE_GAMMA * jnp.log1p(_PBE_BETA_OVER_GAMMA * g)
    return jnp.where(active, 2.0 * (ex + ec_lda + H), 0.0)


_pbe_unpol_eps._analytic_gga_derivs = _pbe_unpol_derivs


def pbe_functional():
    """Native pure-JAX unpolarized PBE96 GGA functional.

    Returns ``(eps_xc_fn, XCLevel.GGA)`` where ``eps_xc_fn(rho, sigma)`` gives
    energy per electron in Ry and carries ``_analytic_gga_derivs`` so
    :func:`_vxc_gga` computes analytic derivatives directly without tracing
    ``jax.grad`` or importing ``jax_xc``.
    """
    return _pbe_unpol_eps, XCLevel.GGA


def pbe_functional_polarized():
    """Spin-polarized PBE.  Returns ``eps_xc(rho_up, rho_dn, s_uu, s_ud, s_dd)``
    in Ry per electron, ``s_ab = ∇ρ_a·∇ρ_b`` (libxc's σ ordering)."""
    from jax_xc.impl import gga_x_pbe, gga_c_pbe
    from jax_xc.utils import get_p

    exchange = get_p("gga_x_pbe", True)
    correlation = get_p("gga_c_pbe", True)

    def scalar_eps(ru, rd, suu, sud, sdd):
        r, sig = (ru, rd), (suu, sud, sdd)
        return 2.0 * (gga_x_pbe.pol(exchange, r, sig)
                      + gga_c_pbe.pol(correlation, r, sig))

    def eps_xc(ru, rd, suu, sud, sdd):
        args = jnp.broadcast_arrays(ru, rd, suu, sud, sdd)
        flat = [a.reshape(-1) for a in args]
        return jax.vmap(scalar_eps)(*flat).reshape(args[0].shape)

    return eps_xc


# ═══════════════════════════════════════════════════════════════════════
#  Compute input quantities from density
# ═══════════════════════════════════════════════════════════════════════

def _compute_grad_array(rho_G_total, G_cart):
    """Batched 3-component ``grad rho`` ``(3, nx, ny, nz)`` via ONE batched SphereBoxPlan IFFT."""
    full = SphereBoxPlan.full(tuple(int(s) for s in rho_G_total.shape))
    grad_G = 1j * jnp.moveaxis(G_cart, -1, 0) * rho_G_total[None, ...]
    return jnp.real(full.compact_to_rbox(grad_G.astype(jnp.complex128), norm="backward"))


def _compute_sigma(rho_G_total, G_cart):
    """σ = |∇ρ|² via G-space derivatives."""
    grad_rho = _compute_grad_array(rho_G_total, G_cart)
    return jnp.maximum(jnp.sum(grad_rho * grad_rho, axis=0), 0.0)


def _compute_grad_components(rho_G_total, G_cart):
    """∂ρ/∂r_i for each Cartesian direction.  Returns list of 3 arrays."""
    grad_rho = _compute_grad_array(rho_G_total, G_cart)
    return [grad_rho[0], grad_rho[1], grad_rho[2]]


# ═══════════════════════════════════════════════════════════════════════
#  V_xc via autodiff — one function for all levels
# ═══════════════════════════════════════════════════════════════════════

def compute_V_xc(
    rho_total: jax.Array,
    rho_G_total: jax.Array,
    G_cart: jax.Array,
    xc_fn: Callable,
    level: XCLevel = XCLevel.GGA,
) -> jax.Array:
    """Compute V_xc(r) on the FFT grid via autodiff.

    Parameters
    ----------
    rho_total : (nx, ny, nz) total electron density (valence + core)
    rho_G_total : (nx, ny, nz) complex — G-space density (with precise core)
    G_cart : (nx, ny, nz, 3) Cartesian G-vectors
    xc_fn : callable matching the level:
        LDA:  xc_fn(rho) → eps_xc
        GGA:  xc_fn(rho, sigma) → eps_xc
        MGGA: xc_fn(rho, sigma, tau) → eps_xc
    level : XCLevel enum

    Returns
    -------
    V_xc : (nx, ny, nz) in Ry
    """
    rho = jnp.maximum(rho_total, 1e-10)

    if level == XCLevel.LDA:
        return _vxc_lda(rho, xc_fn)
    elif level == XCLevel.GGA:
        grad_rho = _compute_grad_array(rho_G_total, G_cart)
        sigma = jnp.maximum(jnp.sum(grad_rho * grad_rho, axis=0), 0.0)
        return _vxc_gga(rho, rho_total, sigma, grad_rho, G_cart, xc_fn)
    elif level == XCLevel.MGGA:
        grad_rho = _compute_grad_array(rho_G_total, G_cart)
        sigma = jnp.maximum(jnp.sum(grad_rho * grad_rho, axis=0), 0.0)
        # tau placeholder — needs wavefunctions, not yet wired
        tau = jnp.zeros_like(rho)
        return _vxc_mgga(rho, rho_total, sigma, tau, grad_rho, G_cart, xc_fn)
    else:
        raise ValueError(f"Unknown XC level: {level}")


# ═══════════════════════════════════════════════════════════════════════
#  Level-specific V_xc implementations
# ═══════════════════════════════════════════════════════════════════════

def _vxc_lda(rho, xc_fn):
    """V_xc = d(ρ·ε)/dρ for LDA."""
    def E_xc(r):
        return jnp.sum(r * xc_fn(r))
    return jax.grad(E_xc)(rho)


def _gga_divergence(df_dsigma, grad_rho, G_cart):
    """``div(df_dsigma * grad_rho)`` via 1 batched-3 FFT + 1 single IFFT by linearity."""
    full = SphereBoxPlan.full(tuple(int(s) for s in df_dsigma.shape))
    h_r = (df_dsigma[None, ...] * grad_rho).astype(jnp.complex128)      # (3, nx, ny, nz)
    h_G = full.rbox_to_compact(h_r, norm="backward")                    # (3, nx, ny, nz)
    div_G = jnp.sum(1j * jnp.moveaxis(G_cart, -1, 0) * h_G, axis=0)     # (nx, ny, nz)
    return jnp.real(full.compact_to_rbox(div_G, norm="backward"))


def _vxc_gga(rho, rho_raw, sigma, grad_rho, G_cart, xc_fn):
    """V_xc = d(ρ·ε)/dρ − 2∇·(d(ρ·ε)/dσ · ∇ρ) for GGA."""
    analytic_derivs = getattr(xc_fn, "_analytic_gga_derivs", None)
    if analytic_derivs is not None:
        df_drho_lda, df_drho_full, df_dsigma = analytic_derivs(rho, sigma)
    else:
        def E_xc(r, s):
            return jnp.sum(r * xc_fn(r, s))

        # LDA part (σ=0 baseline for masking)
        def E_lda(r):
            return jnp.sum(r * xc_fn(r, jnp.zeros_like(r)))

        df_drho_lda = jax.grad(E_lda)(rho)
        df_drho_full, df_dsigma = jax.grad(E_xc, argnums=(0, 1))(rho, sigma)

    # Mask: fall back to LDA where density/gradient is negligible
    mask = (rho_raw > 1e-6) & (sigma > 1e-10)
    df_drho = df_drho_lda + jnp.where(mask, df_drho_full - df_drho_lda, 0.0)
    df_dsigma = jnp.where(mask, df_dsigma, 0.0)

    # GGA divergence: −2 ∇·(df/dσ · ∇ρ) reusing grad_rho (1 batched-3 FFT + 1 IFFT)
    div = _gga_divergence(df_dsigma, grad_rho, G_cart)
    return df_drho - 2.0 * div


def _vxc_mgga(rho, rho_raw, sigma, tau, grad_rho, G_cart, xc_fn):
    """V_xc for meta-GGA: adds dE/dτ term (placeholder)."""
    def E_xc(r, s, t):
        return jnp.sum(r * xc_fn(r, s, t))

    df_drho, df_dsigma, df_dtau = jax.grad(E_xc, argnums=(0, 1, 2))(rho, sigma, tau)

    # GGA divergence (same as GGA)
    div = _gga_divergence(df_dsigma, grad_rho, G_cart)

    # meta-GGA: V_xc += dE/dτ (applied to KE density, needs −½∇² on ψ)
    # For now this is the potential part; the τ-dependent Hamiltonian
    # contribution (non-multiplicative) would need to be wired separately.
    return df_drho - 2.0 * div + df_dtau


# ═══════════════════════════════════════════════════════════════════════
#  Noncollinear magnetic V_xc: v δ_αβ + B·σ_αβ (QE's general branch)
# ═══════════════════════════════════════════════════════════════════════

def compute_V_xc_noncollinear(rho_total, rho_G_total, mag, G_cart, xc_fn,
                              ecutrho):
    """V_xc^{αβ}(r) = v(r) δ_αβ + B(r)·σ_αβ from ρ and m for a spin-polarized GGA.

    The local-frame construction QE uses with ``lsign = .false.`` (the general
    branch; ``skills/build_inputs`` magnetic recipe): at each r the
    functional is evaluated on

        ρ_↑,↓ = (ρ ± |m|)/2,        ∇ρ_↑,↓ = (∇ρ ± ∇|m|)/2,

    with ρ = ρ_val + ρ_core (the core enters ρ only) and ∇ taken on the FFT
    grid, ∇ρ from ``rho_G_total`` (analytic core) and ∇|m| from the FFT of
    the |m| field.  With f = ρ ε_xc and the GGA divergence as in
    :func:`_vxc_gga`,

        v_σ = ∂f/∂ρ_σ − ∇·(2 ∂f/∂σ_σσ ∇ρ_σ + ∂f/∂σ_↑↓ ∇ρ_σ̄),
        v = (v_↑ + v_↓)/2,     B = (v_↑ − v_↓)/2 · m/|m|,

    i.e. B_i = δE_xc/δm_i, exact because E depends on m only through the
    field |m|.  Gradient terms are dropped where ρ ≤ 1e-6 or |∇ρ|² ≤ 1e-10
    (the scalar route's QE thresholds); B = 0 where |m| ≤ 1e-20.

    Every gradient and divergence keeps only the density sphere
    |G|² ≤ ``ecutrho`` (QE's ``fft_gradient_g2r``/``fft_graddot`` act on the
    ngm G-vectors).  It matters here: |m| has a cusp where m changes sign
    (37 % of the bcc Fe grid has m_z < 0), so its box FFT carries weight
    outside the sphere that QE never sees.

    Parameters: ``rho_total`` (nx,ny,nz), ``rho_G_total`` its complex FFT,
    ``mag`` (3,nx,ny,nz) m in the same density units, ``G_cart``
    (nx,ny,nz,3), ``xc_fn`` from :func:`pbe_functional_polarized`.
    Returns ``(v, B)`` in Ry, shapes (nx,ny,nz) and (3,nx,ny,nz).
    """
    fft_grid = tuple(int(s) for s in rho_total.shape)
    full = SphereBoxPlan.full(fft_grid)
    rho = jnp.maximum(rho_total, 1e-10)
    sphere = jnp.sum(G_cart ** 2, axis=-1) <= ecutrho
    amag = jnp.sqrt(jnp.sum(mag ** 2, axis=0))
    amag_G = jnp.where(
        sphere, full.rbox_to_compact(amag.astype(jnp.complex128), norm="backward"), 0.0)
    rho_G_sph = jnp.where(sphere, rho_G_total, 0.0)
    ig_cart = 1j * jnp.moveaxis(G_cart, -1, 0)                          # (3, nx, ny, nz)
    # Batch both grad_rho and grad_amag into ONE batched-6 IFFT.
    both_grad_G = jnp.stack([rho_G_sph, amag_G], axis=0)[:, None, ...] * ig_cart[None, ...]
    both_grad = jnp.real(full.compact_to_rbox(both_grad_G.astype(jnp.complex128), norm="backward"))
    grad_rho = both_grad[0]                                             # (3, nx, ny, nz)
    grad_amag = both_grad[1]                                            # (3, nx, ny, nz)
    ru = 0.5 * (rho + amag)
    rd = jnp.maximum(0.5 * (rho - amag), 1e-12)
    gu = 0.5 * (grad_rho + grad_amag)
    gd = 0.5 * (grad_rho - grad_amag)
    suu = jnp.sum(gu * gu, axis=0)
    sud = jnp.sum(gu * gd, axis=0)
    sdd = jnp.sum(gd * gd, axis=0)

    def energy(ru_, rd_, suu_, sud_, sdd_):
        return jnp.sum((ru_ + rd_) * xc_fn(ru_, rd_, suu_, sud_, sdd_))

    zero = jnp.zeros_like(rho)
    lda_u, lda_d = jax.grad(energy, argnums=(0, 1))(ru, rd, zero, zero, zero)
    f_u, f_d, f_uu, f_ud, f_dd = jax.grad(energy, argnums=(0, 1, 2, 3, 4))(
        ru, rd, suu, sud, sdd)
    sigma = jnp.sum(grad_rho * grad_rho, axis=0)
    active = (rho_total > 1e-6) & (sigma > 1e-10)
    f_u = jnp.where(active, f_u, lda_u)
    f_d = jnp.where(active, f_d, lda_d)
    f_uu, f_ud, f_dd = (jnp.where(active, x, 0.0) for x in (f_uu, f_ud, f_dd))

    # Batch both spin divergences into 1 batched-6 FFT + 1 batched-2 IFFT.
    field_u = 2.0 * f_uu[None] * gu + f_ud[None] * gd
    field_d = 2.0 * f_dd[None] * gd + f_ud[None] * gu
    fields = jnp.stack([field_u, field_d], axis=0).astype(jnp.complex128)  # (2, 3, nx, ny, nz)
    h_G = jnp.where(sphere[None, None], full.rbox_to_compact(fields, norm="backward"), 0.0)
    div_G = jnp.sum(ig_cart[None] * h_G, axis=1)                        # (2, nx, ny, nz)
    divs = jnp.real(full.compact_to_rbox(div_G, norm="backward"))       # (2, nx, ny, nz)

    v_u = f_u - divs[0]
    v_d = f_d - divs[1]
    unit = jnp.where(amag > 1e-20, mag / jnp.maximum(amag, 1e-300), 0.0)
    return 0.5 * (v_u + v_d), 0.5 * (v_u - v_d) * unit
