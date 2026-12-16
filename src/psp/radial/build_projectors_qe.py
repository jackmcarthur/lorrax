"""
Spin–orbit (fully relativistic) projector algebra, mirroring the QE appendix
and Dal Corso & Mosca Conte (PRB 87, 115112 (2013)) real-harmonics setup.

This module builds, for each ℓ and j=ℓ±1/2:
  - U^ℓ: (2ℓ+1)x(2ℓ+1) complex←real spherical-harmonics rotation
  - α^{σ,ℓ,j}: length-(2j+1) Clebsch–Gordan vectors (σ∈{↑,↓})
  - U^{σ,ℓ,j}: (2j+1)x(2ℓ+1) row-pickers from U^ℓ according to Eqs. (3)-(6)
  - f^{σσ'}_{ℓ j m m'}: (2,2,2ℓ+1,2ℓ+1) spin blocks from α and U^{σ,ℓ,j}
  - E^{I,σσ'}_{ℓ m m'}: (2,2,2ℓ+1,2ℓ+1) assembled from channel strengths per (ℓ,j)

All arrays are dense with deterministic axes; indices m and m' are ordered as
[-ℓ..+ℓ] mapped to [0..2ℓ] via m_to_idx. Spin index order is (0→↑, 1→↓).

These builders let you reconstruct the VKB-style nonlocal operator blocks
  V_NL^{σ,σ'} = Σ_I Σ_{ℓ,j} Σ_{m,m'} E^{I,σ,σ'}_{ℓ m m'} |β^I_{ℓ j} Y'_{ℓ m}><β^I_{ℓ j} Y'_{ℓ m'}|
with Y' the real spherical harmonics used in QE radial-channel separation.
"""

from __future__ import annotations

import os
import numpy as np
from typing import Dict, Tuple, List, Sequence, Mapping

import jax
import jax.numpy as jnp

from common.fft_helpers import local_fftn3, local_ifftn3  # 3-D fields: all three axes

from .radial_jax import (
    make_local_sr_table,
    make_uniform_q_grid,
)
# The QE radial quadrature schemes have ONE owner: psp.radial_tables.
# (No cycle: radial_tables imports psp.species + psp.radial.radial_jax only.)
from psp.radial_tables import (
    qe_vloc_radial_scheme as _qe_vloc_radial_scheme,
)

# Self-contained: provide local implementations of helpers previously imported


# --------------------------
# Indexing helpers
# --------------------------

def m_to_idx(m: int, l: int) -> int:
    """Row index for complex harmonic with magnetic quantum number m (−ℓ..ℓ)."""
    return int(m) + int(l)


def mj_grid(j: float) -> np.ndarray:
    """Return array of m_j from -j..+j (step 1) as float values.

    j may be half-integer; we represent values exactly as floats such that
    2*j is an integer. The length is 2j+1.
    """
    two_j = int(round(2 * j))
    # Values from -j to +j inclusive with step 1
    return (np.arange(two_j + 1, dtype=float) - j)


# --------------------------
# U^ℓ: complex <- real spherical-harmonics rotation
# --------------------------

def U_complex_from_real(l: int) -> np.ndarray:
    """Build QE-style unitary U^ℓ such that
    Y_{ℓ,m} = Σ_{m'=-ℓ}^{ℓ} U^ℓ[m,m'] Y'_{ℓ,m'}.

    Conventions follow the appendix definitions:
      Y'_{ℓ,|m|,cos} = (Y_{ℓ,|m|} + (-1)^{|m|} Y_{ℓ,-|m|}) / √2  (stored at column m'=+|m|)
      Y'_{ℓ,|m|,sin} = -i (Y_{ℓ,|m|} - (-1)^{|m|} Y_{ℓ,-|m|}) / √2 (stored at column m'=-|m|)
      Y'_{ℓ,0} ≡ Y_{ℓ,0}

    We store columns in order m'=-ℓ..+ℓ; for |m|>0 we assign the sin
    real harmonic to column m'=-|m| and the cos to column m'=+|m|.
    Rows are m=-ℓ..+ℓ.
    """
    n = 2 * l + 1
    U = np.zeros((n, n), dtype=np.complex128)

    # Column ordering follows QE/uspp real-harmonics convention:
    #   0 -> Y'_{ℓ,0}
    #   1 -> cos component for m=+1, 2 -> sin component for m=+1,
    #   3 -> cos for m=+2, 4 -> sin for m=+2, etc.

    U[m_to_idx(0, l), 0] = 1.0

    for m in range(1, l + 1):
        s = (-1) ** m
        col_cos = 2 * m - 1
        col_sin = 2 * m

        row_p = m_to_idx(+m, l)
        row_m = m_to_idx(-m, l)

        U[row_p, col_cos] = 1.0 / np.sqrt(2)
        U[row_p, col_sin] = 1j / np.sqrt(2)
        U[row_m, col_cos] = s / np.sqrt(2)
        U[row_m, col_sin] = -s * 1j / np.sqrt(2)

    return U


def _fourier_transform_vloc_qe(
    r: np.ndarray,
    rab: np.ndarray | None,
    vloc_r: np.ndarray,
    q_grid: np.ndarray,
    z_valence: float,
    cell_volume: float,
) -> np.ndarray:
    """QE-style Fourier transform of the local pseudopotential (Ry).

    Matches upflib/vloc_mod by tabulating the short-range part with an
    erf-subtracted integrand and re-adding the analytic tail in G space,
    integrating with QE's own radial scheme (r <= 10 bohr, odd-point
    Simpson — see :func:`_qe_vloc_radial_scheme`).
    """
    r = np.asarray(r, dtype=float)
    msh, weights = _qe_vloc_radial_scheme(r, rab)
    return make_local_sr_table(
        r[:msh],
        np.asarray(vloc_r, dtype=float)[:msh],
        float(z_valence),
        np.asarray(q_grid, dtype=float),
        weights,
    ).values


def _cubic_eval_uniform_q(values: np.ndarray, dq: float, q: np.ndarray) -> np.ndarray:
    """4-point cubic-Lagrange evaluation of a uniform q₀=0 table.

    Forward-window stencil (nodes i0..i0+3, query offset px measured from
    node i0) — the same scheme QE uses to consume its dq=0.01 tables
    (upflib/vloc_mod.f90 interp_vloc / beta_mod.f90 interp_beta).  The
    polynomial identity holds for any px, so clamping i0 to the last full
    window makes the top of the table a one-sided (still exact-at-nodes)
    evaluation instead of an out-of-range gather.

    Error is O(dq⁴) against linear's O(dq²): measured on the 2026-08-28
    atom sweep, |cubic−exact| ≤ 1e-9 Ry on every element's V_loc SR table
    at the production node density, vs up to 1.7e-6 Ry (Zn) for linear —
    which was the dominant term of the Fe/Zn KIH excess vs QE.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    if n < 4:
        # degenerate table — fall back to nearest-node
        idx = np.clip(np.rint(np.asarray(q) / dq).astype(int), 0, n - 1)
        return values[idx]
    x = np.asarray(q, dtype=np.float64) / float(dq)
    i0 = np.clip(np.floor(x).astype(np.int64), 0, n - 4)
    px = x - i0
    ux, vx, wx = 1.0 - px, 2.0 - px, 3.0 - px
    return (values[i0] * ux * vx * wx / 6.0
            + values[i0 + 1] * px * vx * wx / 2.0
            - values[i0 + 2] * px * ux * wx / 2.0
            + values[i0 + 3] * px * ux * vx / 6.0)


# Removed: build_species_rows_qe (not used by production pipeline)


# --------------------------
# Local ionic potential helper
# --------------------------

def build_local_ionic_potential_on_G_total(
    assignments: Sequence[Mapping[str, object]],
    species_groups: Sequence[tuple[object, np.ndarray]],
    fft_grid: Tuple[int, int, int],
    bdot: np.ndarray,
    cell_volume: float,
    bvec: np.ndarray | None = None,
    blat: float | None = None,
    truncation_2d: bool = False,
) -> jax.Array:
    """Simplified builder: return total V_loc(r) on the provided FFT grid (Ry).

    - Builds SR in G with QE's SR integrand (adds Z e2 erf(r)/r) and alpha‑Z at G=0.
    - Adds LR Coulomb tail from ρ_ion(G) with Gaussian damping; G=0 set to 0.
    - Maps with phases exp(-2π i τ·G) on the FFT grid and IFFT (orthonormal) to real.
    
    If truncation_2d=True, applies 2D slab truncation factor to the LR part:
        cutoff_2D = 1 - exp(-|G_xy| * lz) * cos(G_z * lz)
    where lz = π / b_z and b_z is the z-component of the reciprocal lattice.
    This matches QE's Coul_cut_2D module for assume_isolated='2D'.
    """
    nx, ny, nz = (int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2]))

    fx = np.fft.fftfreq(nx) * nx
    fy = np.fft.fftfreq(ny) * ny
    fz = np.fft.fftfreq(nz) * nz
    ix = fx[:, None, None]
    iy = fy[None, :, None]
    iz = fz[None, None, :]

    M = np.asarray(bdot, dtype=float)
    G2 = (
        M[0, 0] * ix * ix + M[1, 1] * iy * iy + M[2, 2] * iz * iz
        + 2.0 * M[0, 1] * ix * iy + 2.0 * M[0, 2] * ix * iz + 2.0 * M[1, 2] * iy * iz
    )
    q_flat = np.sqrt(np.maximum(0.0, G2)).ravel()
    sqrtN = np.sqrt(float(nx * ny * nz))
    inv_omega = 1.0 / float(cell_volume)

    # ρ_ion(G) on grid
    taus, zvals = [], []
    for entry in assignments:
        pseudo = entry.get("pseudo")
        taus.append(np.asarray(entry.get("position"), dtype=float).reshape(3))
        zvals.append(float(getattr(getattr(pseudo, 'pp_header', None), 'z_valence', 0.0)) if pseudo is not None else 0.0)
    rho_ion_G = -_structure_factor(taus, fx, fy, fz, weights=zvals)

    # SR from UPF
    Vloc_G_sr = np.zeros((nx, ny, nz), dtype=np.complex128)
    for pseudo, positions in species_groups:
        if pseudo is None:
            continue
        positions = np.asarray(positions, dtype=float)
        if positions.size == 0:
            continue
        ppmesh = getattr(pseudo, 'pp_mesh', None)
        vloc = getattr(getattr(pseudo, 'pp_local', None), 'value', None)
        if ppmesh is None or vloc is None:
            continue
        r = np.asarray(ppmesh.pp_r.value, dtype=float)
        try:
            rab = np.asarray(ppmesh.pp_rab.value, dtype=float)
        except Exception:
            rab = None
        v_r = np.asarray(vloc, dtype=float)
        Zval = float(getattr(pseudo.pp_header, 'z_valence', 0.0))

        # 8x-per-mesh-point q resolution, consumed through 4-point CUBIC
        # Lagrange (O(dq⁴)) rather than linear (O(dq²)).  The node count
        # spans the FULL FFT-box corner |G|, so dq GROWS with ecutrho and
        # box shape while the table stays "8x": on the 2026-08-28 atom
        # sweep the linear consumption at the resulting dq ≈ 3.1e-3
        # bohr⁻¹ (80 Ry, 12-bohr box, Zn) put a measured −0.055 meV on
        # the 3s KIH diagonal vs QE — the entire Fe/Zn arm-D excess.
        # Densifying linear to that floor needs dq ≈ 4e-4 (~8×, priced
        # 7.7–9.5 s/species vs 0.45 s); cubic at the EXISTING nodes is
        # ~1e-10 Ry (≪ 1e-4 meV) at zero extra build cost.  This is a
        # host-side numpy setup path — no autodiff flows through it —
        # so no custom-JVP structure is touched.
        q_points = max(8192, 8 * len(r))
        q_grid = make_uniform_q_grid(float(np.max(q_flat)), q_points)
        V_q_sr = _fourier_transform_vloc_qe(r, rab, v_r, q_grid, Zval, cell_volume)
        V_sr_on_flat = (sqrtN * (4.0 * np.pi) * inv_omega) * _cubic_eval_uniform_q(
            V_q_sr, float(q_grid[1] - q_grid[0]), q_flat)
        V_sr_on_grid = V_sr_on_flat.reshape((nx, ny, nz))

        # Alpha‑Z at G=0
        # For 2D (modified_coulomb), QE uses tab_vloc(0) = tab_vloc(1), meaning the G=0
        # value is set to the q→0 limit of the main formula (NOT the alpha_Z integral).
        # This effectively means using the interpolated value at q→0.
        # For 3D, we use the full alpha_Z integral.
        try:
            e2 = 2.0
            if truncation_2d:
                # 2D: V_sr at G=0 already has the q→0 limit from interpolation (spl(0))
                # We don't need to override it - the spline already handles this.
                # Just ensure it's properly scaled.
                pass  # V_sr_on_grid[0,0,0] is already set by spl(0) * prefactor
            else:
                # 3D: alpha_Z integral with QE's exact radial scheme
                # (upflib/vloc_mod.f90 init_tab_vloc G=0 branch: simpson
                # over msh points of r*(r*vloc + Z*e2)).  See
                # _qe_vloc_radial_scheme for why bare-rab rectangle
                # weights put a -0.08 meV constant on every KIH diagonal.
                if len(r) > 1:
                    msh, w_qe = _qe_vloc_radial_scheme(r, rab)
                    integrand = r[:msh] * (r[:msh] * v_r[:msh] + Zval * e2)
                    alphaZ = (4.0 * np.pi) * np.sum(integrand * w_qe) * inv_omega
                else:
                    alphaZ = 0.0
                V_sr_on_grid[0, 0, 0] = sqrtN * alphaZ
        except Exception as exc:
            raise RuntimeError(f"GATE vloc_alphaz_failed: {exc}") from exc

        Vloc_G_sr += V_sr_on_grid * _structure_factor(positions, fx, fy, fz)

    # LR with Gaussian damping
    e2 = 2.0
    zero_mask = (ix == 0) & (iy == 0) & (iz == 0)
    G2_safe = np.where(zero_mask, 1.0, G2)
    Vloc_G_lr = (sqrtN * 4.0 * np.pi * e2) * inv_omega * (rho_ion_G / G2_safe) * np.exp(-0.25 * G2)
    
    # Apply 2D truncation if requested (matches QE's cutoff_lr_Vloc)
    if truncation_2d and bvec is not None and blat is not None:
        # Compute G vectors in Cartesian coordinates
        B = np.asarray(bvec, dtype=float) * float(blat)  # (3,3) reciprocal lattice in bohr^-1
        # G_cart = G_crys @ B^T
        Gx_cart = ix * B[0, 0] + iy * B[1, 0] + iz * B[2, 0]
        Gy_cart = ix * B[0, 1] + iy * B[1, 1] + iz * B[2, 1]
        Gz_cart = ix * B[0, 2] + iy * B[1, 2] + iz * B[2, 2]
        
        # 2D cutoff: lz = π / b_z, cutoff = 1 - exp(-|G_xy| * lz) * cos(G_z * lz)
        lz = np.pi / B[2, 2]
        Gxy = np.sqrt(Gx_cart * Gx_cart + Gy_cart * Gy_cart)
        cutoff_2d = 1.0 - np.exp(-Gxy * lz) * np.cos(Gz_cart * lz)
        cutoff_2d = np.where(zero_mask, 0.0, cutoff_2d)
        
        Vloc_G_lr = Vloc_G_lr * cutoff_2d
    
    Vloc_G_lr[0, 0, 0] = 0.0

    # Total to real
    V_tot = Vloc_G_sr + Vloc_G_lr
    return _real_ifftn(V_tot)


def _structure_factor(positions, fx, fy, fz, weights=None) -> np.ndarray:
    """``Σ_a w_a exp(-2πi τ_a·G)`` on the (nx, ny, nz) FFT grid.

    The phase separates per crystal axis, so the sum is a (nx·ny × A)
    by (A × nz) product of 1-D phase tables, not A full-grid complex
    exponentials (148 atoms on a 128×128×250 grid: ~40 s of host ``exp``).
    """
    nx, ny, nz = len(fx), len(fy), len(fz)
    tau = np.asarray(positions, dtype=float).reshape(-1, 3)
    if tau.shape[0] == 0:
        return np.zeros((nx, ny, nz), dtype=np.complex128)
    w = (np.ones(tau.shape[0]) if weights is None
         else np.asarray(weights, dtype=float).reshape(-1))
    ex = w[:, None] * np.exp(-2j * np.pi * np.outer(tau[:, 0], fx))
    ey = np.exp(-2j * np.pi * np.outer(tau[:, 1], fy))
    ez = np.exp(-2j * np.pi * np.outer(tau[:, 2], fz))
    exy = (ex[:, :, None] * ey[:, None, :]).reshape(tau.shape[0], nx * ny)
    return (exy.T @ ez).reshape(nx, ny, nz)


@jax.jit
def _real_ifftn(v):
    """The real part of the orthonormal 3-D inverse FFT: one program per grid."""
    return jnp.real(local_ifftn3(v, norm='ortho'))

# --------------------------
# α^{σ,ℓ,j} (Clebsch–Gordan) and U^{σ,ℓ,j}
# --------------------------

def alpha_sigma_lj(l: int, j: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha_up, alpha_dn) vectors of length (2j+1).

    For j = ℓ+1/2 with m = m_j - 1/2:
      α^↑ = sqrt((ℓ+m+1)/(2ℓ+1));  α^↓ = sqrt((ℓ-m)/(2ℓ+1))
    For j = ℓ-1/2 with m = m_j + 1/2:
      α^↑ = sqrt((ℓ-m+1)/(2ℓ+1)); α^↓ = -sqrt((ℓ+m)/(2ℓ+1))
    """
    mj = mj_grid(j)  # (2j+1,)
    denom = float(2 * l + 1)
    if abs(j - (l + 0.5)) < 1e-12:
        m = mj - 0.5
        alpha_up = np.sqrt(np.maximum(0.0, (l + m + 1.0)) / denom)
        alpha_dn = np.sqrt(np.maximum(0.0, (l - m)) / denom)
    elif abs(j - (l - 0.5)) < 1e-12:
        m = mj + 0.5
        alpha_up = np.sqrt(np.maximum(0.0, (l - m + 1.0)) / denom)
        alpha_dn = -np.sqrt(np.maximum(0.0, (l + m)) / denom)
    else:
        raise ValueError("j must be l±1/2")
    return alpha_up, alpha_dn


def U_sigma_lj(l: int, j: float, U_l: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build (U^{↑,ℓ,j}, U^{↓,ℓ,j}) with shape ((2j+1), (2ℓ+1)).

    For j=ℓ+1/2 (m=m_j-1/2):
      U^↑ row r ← U^ℓ[m,:]     if m∈[-ℓ..ℓ] and integer
      U^↓ row r ← U^ℓ[m+1,:]   if m+1∈[-ℓ..ℓ]
    For j=ℓ-1/2 (m=m_j+1/2):
      U^↑ row r ← U^ℓ[m-1,:]   if m-1∈[-ℓ..ℓ]
      U^↓ row r ← U^ℓ[m,:]     if m∈[-ℓ..ℓ]

    Out-of-range rows are zeroed.
    """
    nrow = int(round(2 * j)) + 1
    ncol = 2 * l + 1
    U_up = np.zeros((nrow, ncol), dtype=np.complex128)
    U_dn = np.zeros((nrow, ncol), dtype=np.complex128)
    mj = mj_grid(j)

    if abs(j - (l + 0.5)) < 1e-12:
        m = mj - 0.5
        m_up = m
        m_dn = m + 1.0
    elif abs(j - (l - 0.5)) < 1e-12:
        m = mj + 0.5
        m_up = m - 1.0
        m_dn = m
    else:
        raise ValueError("j must be l±1/2")

    # Vectorized gather for rows that map to valid integer m in [-l, l]
    def fill_rows(target: np.ndarray, m_vals: np.ndarray) -> None:
        valid = (m_vals >= -l) & (m_vals <= l) & (np.isclose(m_vals, np.round(m_vals)))
        if not np.any(valid):
            return
        row_idx = np.nonzero(valid)[0]
        src_idx = (m_vals[valid].astype(int) + l)
        target[row_idx, :] = U_l[src_idx, :]

    fill_rows(U_up, m_up)
    fill_rows(U_dn, m_dn)

    return U_up, U_dn


# --------------------------
# f^{σσ'}_{ℓ j m m'} tensor
# --------------------------

def f_blocks_lj(l: int, j: float, U_l: np.ndarray) -> np.ndarray:
    """Compute f^{σσ'}_{ℓ j m m'} as (2,2,2ℓ+1,2ℓ+1) with spin leading dims.

    f^{σσ'}_{m m'} = Σ_{m_j} α^{σ}_{m_j} U^{σ}_{m_j,m} · (α^{σ'}_{m_j} U^{σ'}_{m_j,m'})^*
    with σ=0→↑, 1→↓, m and m' ordered as -ℓ..+ℓ.
    """
    alpha_up, alpha_dn = alpha_sigma_lj(l, j)
    U_up, U_dn = U_sigma_lj(l, j, U_l)  # (2j+1, 2ℓ+1)

    A_up = alpha_up[:, None] * U_up
    A_dn = alpha_dn[:, None] * U_dn

    f_uu = np.einsum("am,an->mn", A_up, np.conjugate(A_up), optimize=True)
    f_ud = np.einsum("am,an->mn", A_up, np.conjugate(A_dn), optimize=True)
    f_du = np.einsum("am,an->mn", A_dn, np.conjugate(A_up), optimize=True)
    f_dd = np.einsum("am,an->mn", A_dn, np.conjugate(A_dn), optimize=True)

    f = np.stack([[f_uu, f_ud], [f_du, f_dd]], axis=0)
    return f  # (2,2,2ℓ+1,2ℓ+1)


# ---------------------------------------------------------------------------
# j-RESOLVED vs j-AVERAGED — WHICH PROJECTORS GET BUILT
# ---------------------------------------------------------------------------
#
# A fully-relativistic (FR) UPF carries a SEPARATE radial β for each
# j = ℓ ± 1/2, with a SEPARATE D coefficient.  Two DIFFERENT operators can be
# built from it, and they are not small perturbations of each other:
#
#   j-RESOLVED (``soc=True``)  —  V_NL = Σ_{ℓ j} D_{ℓj} |β_{ℓj}⟩ f^{σσ'}_{ℓj} ⟨β_{ℓj}|
#       Carries spin-orbit.  This is what QE builds when ``lspinorb=.true.``.
#
#   j-AVERAGED (``soc=False``) —  the two j channels of each (ℓ, radial index)
#       are collapsed into ONE scalar-relativistic channel, spin-diagonal, and
#       V_NL becomes  V^scalar ⊗ 1_{2×2}.  Carries NO spin-orbit.  This is what
#       QE builds when ``noncolin=.true., lspinorb=.false.`` — see
#       ``PW/src/average_pp.f90``, which this function reproduces exactly.
#
# ``noncolin`` (⇒ nspinor=2) DOES NOT IMPLY ``lspinorb``.  A QE run with
# ``noncolin=.true., lspinorb=.false.`` writes 2-component spinor wavefunctions
# whose eigenvalues carry NO spin-orbit splitting, because ``average_pp`` ran
# first.  Feeding those wavefunctions a j-resolved V_NL produces an operator
# that splits degeneracies the wavefunctions' own Hamiltonian did not have.
#
# MEASURED, si_cohsex_debug fixture (WFN.h5 ≡ QE run 06_si_4x4x4_nosoc,
# ``<spinorbit>false</spinorbit>``, ``el`` matches to max|Δ| = 0.0 eV over all
# 496 (k,band)):  at Γ the Γ25' manifold is 6-fold degenerate in ``el`` to
# 1e-9 eV AND in QE's own ``kih.dat`` to 0.0000 meV, while LORRAX's
# ``kin_ion`` splits it 2+4 by 47.91 meV — silicon's Δ₀.  That is the
# j-resolved operator acting on j-averaged wavefunctions.
#
# THE ALGEBRA OF THE AVERAGE.  QE's ``average_pp`` collapses the pair
# (β_-, β_+) ≡ (β_{ℓ,ℓ-1/2}, β_{ℓ,ℓ+1/2}) into a single β_avg:
#
#     D_avg  = [ (ℓ+1)·D_+ + ℓ·D_- ] / (2ℓ+1)
#     β_avg  = [ (ℓ+1)·√(D_+/D_avg)·β_+ + ℓ·√(D_-/D_avg)·β_- ] / (2ℓ+1)
#
# so the operator it builds is  |β_avg⟩ D_avg ⟨β_avg| ⊗ 1_spin.  We do NOT
# rebuild the radial tables to form β_avg: keeping BOTH β_± in the basis and
# replacing the (2×2) D sub-block by the RANK-1 matrix
#
#     D'_{rc} = D_avg · u_r u_c ,   u_- = ℓ·√(D_-/D_avg)/(2ℓ+1)
#                                   u_+ = (ℓ+1)·√(D_+/D_avg)/(2ℓ+1)
#
# reproduces  |β_avg⟩ D_avg ⟨β_avg|  IDENTICALLY, because β_avg is by
# construction the linear combination u_-β_- + u_+β_+ scaled by 1.  Nothing
# downstream changes: same radial tables, same projector rows, same
# contraction.  ONLY the E block differs — which is the point: the choice of
# projectors is upstream of the contraction and does not touch it.
#
# ℓ=0 has a single j=1/2 channel and ``f_blocks_lj(0, 0.5)`` is ALREADY the
# spin identity, so the two paths agree there exactly (verified numerically:
# max|E^{↑↓}| = 0 and max|E^{↑↑}−E^{↓↓}| = 0 for ℓ=0 either way).

def pseudo_has_j_channels(pseudo) -> bool:
    """True when this UPF actually resolves j = ℓ±1/2 (fully relativistic).

    Reads the file, not a caller's belief.  Positive only when a β with ℓ>0
    carries an explicit ``jjj`` — that is the ONLY thing that makes a
    j-resolved operator constructible.  ``has_so`` / ``relativistic="full"``
    in PP_HEADER are cross-checked but not trusted alone: the ℓ>0 ``jjj``
    values are what ``build_E_blocks_full`` consumes, so they are what decides.

    Returns FALSE for: a scalar-relativistic UPF, a non-relativistic UPF, and
    an FR UPF with only ℓ=0 projectors (where j resolution is vacuous — the
    j=1/2 block is already the spin identity).
    """
    ppnl = getattr(pseudo, 'pp_nonlocal', None)
    if ppnl is None:
        return False
    for beta in getattr(ppnl, 'pp_beta', []) or []:
        l = int(getattr(beta, 'lll', getattr(beta, 'angular_momentum', 0)))
        if l > 0 and getattr(beta, 'jjj', None) is not None:
            return True
    return False


def pseudo_soc_strength_ry(pseudo) -> float:
    """max over ℓ>0 of |D(ℓ, j=ℓ+1/2) − D(ℓ, j=ℓ−1/2)| in Ry.

    The spin-orbit strength the FR pseudopotential would inject if built
    j-resolved.  Zero means the two j channels are degenerate and the
    j-resolved and j-averaged operators coincide, so the choice cannot matter;
    non-zero is the amount at stake.  Used only for reporting.
    """
    ppnl = getattr(pseudo, 'pp_nonlocal', None)
    if ppnl is None:
        return 0.0
    betas = list(getattr(ppnl, 'pp_beta', []) or [])
    if not betas:
        return 0.0
    try:
        nproj = int(getattr(pseudo.pp_header, 'number_of_proj', len(betas)))
        D = np.asarray(ppnl.pp_dij.value, dtype=np.float64).reshape(nproj, nproj)
    except Exception:
        return 0.0
    groups: Dict[tuple, List[int]] = {}
    for i, beta in enumerate(betas):
        l = int(getattr(beta, 'lll', getattr(beta, 'angular_momentum', 0)))
        j = getattr(beta, 'jjj', None)
        if l > 0 and j is not None:
            groups.setdefault((l, float(j)), []).append(i)
    worst = 0.0
    for (l, j), idx in groups.items():
        partner = groups.get((l, 2 * l - j))  # j ↔ 2ℓ − j maps ℓ±1/2 to ℓ∓1/2
        if partner is None or len(partner) != len(idx):
            continue
        for a, b in zip(idx, partner):
            worst = max(worst, abs(float(D[a, a]) - float(D[b, b])))
    return worst


def _spin_identity(msize: int) -> np.ndarray:
    """δ_{σσ'} ⊗ 1_{msize}, shaped (2, 2, msize, msize)."""
    ident = np.zeros((2, 2, msize, msize), dtype=np.complex128)
    ident[0, 0] = np.eye(msize)
    ident[1, 1] = np.eye(msize)
    return ident


def _pair_j_channels(l: int, entries: List[tuple[int, object]]) -> List[tuple]:
    """Pair the β of an ℓ>0 shell into (idx_minus, idx_plus) j = ℓ∓1/2 pairs.

    Mirrors ``average_pp.f90``'s consecutive-index walk, including its two
    ``errore('average_pp','wrong beta functions')`` refusals: an FR UPF must
    present the two j channels of each radial index adjacently.  Raises rather
    than guessing — a UPF that does not pair is one whose scalar-relativistic
    reduction we cannot define, and silently picking one is the failure mode
    this whole module exists to remove.
    """
    pairs: List[tuple] = []
    i = 0
    n = len(entries)
    while i < n:
        gi, bi = entries[i]
        ji = float(getattr(bi, 'jjj', l + 0.5))
        if i + 1 >= n:
            raise RuntimeError(
                f"j-average: ℓ={l} has an ODD number of β functions "
                f"({n}); a fully-relativistic UPF must supply both "
                f"j = ℓ±1/2 for every radial index.")
        gj, bj = entries[i + 1]
        jj = float(getattr(bj, 'jjj', l + 0.5))
        if abs(ji - (l - 0.5)) < 1e-7 and abs(jj - (l + 0.5)) < 1e-7:
            pairs.append((gi, gj))
        elif abs(ji - (l + 0.5)) < 1e-7 and abs(jj - (l - 0.5)) < 1e-7:
            pairs.append((gj, gi))
        else:
            raise RuntimeError(
                f"j-average: β pair ({i}, {i+1}) of ℓ={l} has "
                f"j = ({ji}, {jj}); expected {{{l-0.5}, {l+0.5}}}.  "
                f"This is average_pp.f90's 'wrong beta functions'.")
        i += 2
    return pairs


def build_E_blocks_full(pseudo, *, soc: bool = True) -> Dict[int, np.ndarray]:
    """Assemble full E^{σσ'} blocks per ℓ retaining all radial projectors.

    Parameters
    ----------
    pseudo : parsed UPF object.
    soc : bool, default True
        ``True``  — j-RESOLVED projectors: the operator carries spin-orbit.
                    Use for wavefunctions from ``lspinorb=.true.``.
        ``False`` — j-AVERAGED projectors: scalar-relativistic V_NL ⊗ 1_spin,
                    reproducing QE ``average_pp``.  Use for wavefunctions from
                    ``noncolin=.true., lspinorb=.false.``.

        The default preserves the historical behaviour EXACTLY for FR UPFs.
        It is a default, not a detection: the caller
        (``vnl_ops.build_vnl_setup``) is responsible for establishing which
        one the wavefunctions actually want and for announcing when it cannot.
    """
    ppnl = getattr(pseudo, 'pp_nonlocal', None)
    if ppnl is None:
        return {}
    betas = list(getattr(ppnl, 'pp_beta', []))
    if not betas:
        return {}

    try:
        D_mat = np.asarray(ppnl.pp_dij.value, dtype=np.complex128)
        nproj = int(getattr(pseudo.pp_header, 'number_of_proj', len(betas)))
        D_mat = D_mat.reshape(nproj, nproj)
    except Exception as exc:  # pragma: no cover - propagate meaningful error
        raise RuntimeError("Pseudopotential missing PP_DIJ matrix") from exc

    has_j = pseudo_has_j_channels(pseudo)

    per_l: Dict[int, List[tuple[int, object]]] = {}
    for idx, beta in enumerate(betas, start=1):
        l = int(getattr(beta, 'lll', getattr(beta, 'angular_momentum', 0)))
        per_l.setdefault(l, []).append((idx - 1, beta))

    U_cache: Dict[int, np.ndarray] = {}
    result: Dict[int, np.ndarray] = {}

    for l, entries in per_l.items():
        msize = 2 * l + 1
        n_beta_l = len(entries)
        size = n_beta_l * msize
        E = np.zeros((2, 2, size, size), dtype=np.complex128)

        order_map = {global_idx: pos for pos, (global_idx, _) in enumerate(entries)}

        # ── NO j information in the UPF (scalar-relativistic pseudo) ──
        # The historical code fell through to ``getattr(beta,'jjj', l+0.5)``,
        # i.e. it built a PURE j=ℓ+1/2 channel: spin-mixing, m-dependent, and
        # carrying only (2j+1)/(2(2ℓ+1)) of the channel's trace for ℓ>0.  The
        # correct operator for a pseudo with no j resolution is the spin
        # identity, and that is what is built here regardless of ``soc`` —
        # there are no j channels to resolve.
        if not has_j:
            ident = _spin_identity(msize)
            for g_r in (g for g, _ in entries):
                pos_r = order_map[g_r]
                slice_r = slice(pos_r * msize, (pos_r + 1) * msize)
                for g_c in (g for g, _ in entries):
                    pos_c = order_map[g_c]
                    slice_c = slice(pos_c * msize, (pos_c + 1) * msize)
                    E[:, :, slice_r, slice_c] += D_mat[g_r, g_c] * ident
            result[l] = E
            continue

        # ── j-AVERAGED: QE average_pp, expressed as a rank-1 D sub-block ──
        if not soc:
            ident = _spin_identity(msize)
            if l == 0:
                # single j=1/2 channel; f_blocks_lj(0, 0.5) IS the identity,
                # so nothing to average — keep D as it stands.
                for g_r in (g for g, _ in entries):
                    pos_r = order_map[g_r]
                    slice_r = slice(pos_r * msize, (pos_r + 1) * msize)
                    for g_c in (g for g, _ in entries):
                        pos_c = order_map[g_c]
                        slice_c = slice(pos_c * msize, (pos_c + 1) * msize)
                        E[:, :, slice_r, slice_c] += D_mat[g_r, g_c] * ident
            else:
                for g_minus, g_plus in _pair_j_channels(l, entries):
                    d_m = complex(D_mat[g_minus, g_minus]).real
                    d_p = complex(D_mat[g_plus, g_plus]).real
                    d_avg = ((l + 1.0) * d_p + l * d_m) / (2.0 * l + 1.0)
                    if d_avg == 0.0:
                        raise RuntimeError(
                            f"j-average: ℓ={l} channel has D_avg = 0; "
                            f"average_pp's √(D/D_avg) is undefined.")
                    # QE's √(D_j / D_avg) is well-defined only when both j
                    # channels share the sign of their weighted mean (true
                    # for e.g. the negative-D ℓ=2 channels of ONCV FR Si/Mo).
                    # It is FALSE for the first ℓ=1 shell of the PseudoDojo
                    # FR 5d pseudos (Au/Hf/Hg/Ir/Os/Re: D_jj of opposite
                    # sign, Au −0.4798/+2.5893 Ry) — np.sqrt(negative)
                    # returned silent NaN here until 2026-08-28.  QE's own
                    # average_pp.f90:71-80 carries the same sqrt, so such a
                    # pseudo is not j-averageable in QE either: refuse.
                    if d_m / d_avg < 0.0 or d_p / d_avg < 0.0:
                        raise ValueError(
                            f"j-average: ℓ={l} channel pair has opposite-sign "
                            f"D_jj (D_j- = {d_m:.6f}, D_j+ = {d_p:.6f} Ry, "
                            f"D_avg = {d_avg:.6f}); average_pp's √(D/D_avg) "
                            f"is imaginary, so this fully-relativistic "
                            f"pseudopotential cannot be j-averaged (QE's "
                            f"average_pp would NaN identically).  got: the "
                            f"j-averaged operator required for a "
                            f"non-averageable FR pseudo; "
                            f"want: an nspinor=2 WFN (the j-resolved "
                            f"operator), or a scalar-relativistic (nc-sr) "
                            f"pseudopotential for this element.")
                    u = {g_minus: l * np.sqrt(d_m / d_avg) / (2.0 * l + 1.0),
                         g_plus: (l + 1.0) * np.sqrt(d_p / d_avg) / (2.0 * l + 1.0)}
                    for g_r in (g_minus, g_plus):
                        pos_r = order_map[g_r]
                        slice_r = slice(pos_r * msize, (pos_r + 1) * msize)
                        for g_c in (g_minus, g_plus):
                            pos_c = order_map[g_c]
                            slice_c = slice(pos_c * msize, (pos_c + 1) * msize)
                            E[:, :, slice_r, slice_c] += (
                                d_avg * u[g_r] * u[g_c]) * ident
            result[l] = E
            continue

        # ── j-RESOLVED (historical default, bit-identical) ──
        j_groups: Dict[float, List[int]] = {}
        for global_idx, beta in entries:
            j_val = float(getattr(beta, 'jjj', l + 0.5))
            j_groups.setdefault(j_val, []).append(global_idx)

        U_l = U_cache.setdefault(l, U_complex_from_real(l))

        for j_val, global_indices in j_groups.items():
            f = f_blocks_lj(l, j_val, U_l)
            idxs = np.asarray(global_indices, dtype=int)
            D_sub = D_mat[np.ix_(idxs, idxs)]
            for r_local, g_r in enumerate(global_indices):
                pos_r = order_map[g_r]
                slice_r = slice(pos_r * msize, (pos_r + 1) * msize)
                for c_local, g_c in enumerate(global_indices):
                    pos_c = order_map[g_c]
                    slice_c = slice(pos_c * msize, (pos_c + 1) * msize)
                    E[:, :, slice_r, slice_c] += D_sub[r_local, c_local] * f

        result[l] = E

    return result


__all__ = [
    "m_to_idx",
    "mj_grid",
    "U_complex_from_real",
    "alpha_sigma_lj",
    "U_sigma_lj",
    "f_blocks_lj",
    "build_E_blocks_full",
    "pseudo_has_j_channels",
    "pseudo_soc_strength_ry",
    "build_local_ionic_potential_on_G_total",
]
