"""Scalar DFT matrix-element normalization, kinetic diagonal, spin degeneracy,
and Hartree potential construction.

Extracted from the retired standalone ``psp.get_DFT_mtxels`` CLI driver so
library modules (``common.mtxel_sweep``, ``gw.efermi``, ``gw.gw_init``,
``gw.sc_iteration``) consume these four shared definitions directly without
importing a CLI driver or UPF/XML parsers.
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import NamedTuple
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from common.fft_helpers import local_fftn3
from common.log import get_logger
from psp.dft_operators import poisson_potential_from_rhoG

log = get_logger(__name__)

RHO_SYM_WARN = 1.0e-3


def spin_degeneracy_factor(wfn) -> float:
    """Electrons per occupied band for this WFN's spin treatment.

    Spin-restricted scalar calculations (``nspin == 1``, ``nspinor == 1``)
    carry 2 electrons per occupied band; spinor (``nspinor == 2``) and
    collinear spin-polarized (``nspin == 2``) calculations carry 1.
    """
    return float(wfn.occupation_state_capacity)


class LocalPotentialScalars(NamedTuple):
    """The four normalization constants of a ``<m|V(r)|n>`` FFT round trip."""
    scale: jax.Array
    deltaV: jax.Array
    fft_norm: jax.Array
    post: jax.Array


def local_potential_scalars(volume, ngrid) -> LocalPotentialScalars:
    """Single source of truth for local-potential FFT matrix-element scaling."""
    ngrid_f = jnp.asarray(ngrid, dtype=jnp.float64)
    volume_f = jnp.asarray(volume, dtype=jnp.float64)
    return LocalPotentialScalars(
        scale=jnp.sqrt(ngrid_f / volume_f),
        deltaV=volume_f / ngrid_f,
        fft_norm=jnp.sqrt(ngrid_f),
        post=jnp.sqrt(1.0 / volume_f),
    )


def kinetic_diagonal(G_float, kpoint_crys, bdot, g_mask=None):
    """``T_G = |k + G|^2`` in Ry, optionally masked to zero on pad columns."""
    K_crys = (
        jnp.asarray(G_float, dtype=jnp.float64)
        + jnp.asarray(kpoint_crys, dtype=jnp.float64)[None, :]
    )
    T_G = jnp.einsum(
        "gi,ij,gj->g",
        K_crys,
        jnp.asarray(bdot, dtype=jnp.float64),
        K_crys,
        optimize=True,
    )
    if g_mask is not None:
        T_G = T_G * jnp.asarray(g_mask, dtype=jnp.float64)
    return T_G


def _wfn_sym_view(wfn):
    """Build a lightweight symmetry view and op count for ``symmetrize_scalar_fft_field``."""
    if wfn is None:
        return None, 0
    mats = getattr(wfn, "sym_matrices", None)
    taus = getattr(wfn, "translations", None)
    if mats is None or taus is None:
        return None, 0
    ntran = getattr(wfn, "ntran", None)
    if ntran is not None:
        nt = int(ntran or 0)
        if nt <= 1:
            return None, 0
        view = SimpleNamespace(
            sym_matrices=np.asarray(mats)[:nt],
            translations=np.asarray(taus, dtype=np.float64)[:nt],
            active_symmetry_rows=np.arange(nt, dtype=np.int32),
        )
        return view, nt
    n_sp = int(np.asarray(mats).shape[0])
    active = getattr(wfn, "active_symmetry_rows", None)
    n_ops = int(len(active)) if active is not None else n_sp
    if n_ops <= 1:
        return None, 0
    return wfn, n_ops


@jax.jit
def _density_movement_stats(rho, rho_sym):
    """``(max|rho|, max|rho_sym - rho|)`` in one compiled reduction."""
    return jnp.max(jnp.abs(rho)), jnp.max(jnp.abs(rho_sym - rho))


def symmetrize_valence_density(
    rho_r,
    wfn,
    *,
    warn_tol: float = RHO_SYM_WARN,
    print_fn=None,
):
    """Project ``rho(r)`` onto the WFN space group's invariant subspace (zero-table affine)."""
    sym_view, n_ops = _wfn_sym_view(wfn)
    if sym_view is None:
        return rho_r

    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import symmetrize_scalar_fft_field

    grid = tuple(int(s) for s in np.shape(rho_r))
    rho_in = (
        rho_r
        if (isinstance(rho_r, jax.Array) and rho_r.dtype == jnp.float64)
        else jnp.asarray(rho_r, dtype=jnp.float64)
    )
    try:
        rho_sym = symmetrize_scalar_fft_field(rho_in, sym_view)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"rho symmetrisation is UNAVAILABLE on the {grid} "
            f"grid: {exc!r}.  The density is left as accumulated, so V_H "
            f"keeps whatever symmetry residual it carries and is only as "
            f"star-invariant as the density that generated it.",
            RuntimeWarning,
        )
        return rho_r

    scale, moved = _density_movement_stats(rho_in, rho_sym)
    scale_f, moved_f = (float(v) for v in jax.device_get((scale, moved)))
    moved_rel = moved_f / (scale_f or 1.0)
    if print_fn is not None:
        print_fn(
            f"    rho symmetrisation: {n_ops} space-group "
            f"operations, max|Δρ|/max|ρ| = {moved_rel:.3e}"
        )
    if moved_rel > float(warn_tol):
        warnings.warn(
            f"the density moved by {moved_rel:.3e} (relative) under the "
            f"space-group average, far more than an accumulation residual. "
            f"Expected when rho was built from a REDUCED k-set (the "
            f"projection is then what makes it the crystal's density at "
            f"all); otherwise the file's symmetry block does not describe "
            f"these wavefunctions, and "
            f"symmetry_maps.check_density_symmetries will have said so at "
            f"load time.",
            RuntimeWarning,
        )
    return rho_sym


def compute_hartree_potential_real(
    rho_valence_padded: jnp.ndarray,
    bdot: jnp.ndarray,
    bvec: jnp.ndarray | None = None,
    blat: float | None = None,
    truncation_2d: bool = False,
) -> jnp.ndarray:
    """Compute real-space Hartree potential ``V_H(r)`` (Ry) via FFT Poisson solve."""
    rho_G = local_fftn3(rho_valence_padded, axes=(-3, -2, -1), norm="ortho")
    return poisson_potential_from_rhoG(rho_G, bdot, bvec, blat, truncation_2d)


@partial(jax.jit, static_argnames=("blat", "truncation_2d"))
def _hartree_potential_and_sums(rho_r, bdot, bvec, *, blat, truncation_2d):
    """``(V_H(r), sum(rho), sum(rho * V_H))`` in one compiled executable."""
    V_H_r = compute_hartree_potential_real(
        rho_r, bdot, bvec=bvec, blat=blat, truncation_2d=truncation_2d
    )
    return V_H_r, jnp.sum(rho_r), jnp.sum(rho_r * V_H_r)


def build_hartree_potential(
    rho_r: jnp.ndarray,
    wfn,
    *,
    truncation_2d: bool,
    expected_electrons: float | None = None,
    charge_tol: float = 1.0e-3,
    already_symmetrized: bool = False,
    print_fn=None,
) -> jnp.ndarray:
    """``rho(r) -> V_H(r)`` (Ry) with space-group projection and charge check."""
    say = print_fn if print_fn is not None else log.info
    if not already_symmetrized:
        rho_r = symmetrize_valence_density(rho_r, wfn, print_fn=say)
    volume = float(wfn.cell_volume)
    ngrid = int(np.prod(rho_r.shape))
    V_H_r, rho_sum, rho_v_sum = _hartree_potential_and_sums(
        rho_r,
        jnp.asarray(wfn.bdot, dtype=jnp.float64),
        jnp.asarray(wfn.bvec, dtype=jnp.float64),
        blat=float(wfn.blat),
        truncation_2d=bool(truncation_2d),
    )
    charge = float(rho_sum) * volume / ngrid
    if expected_electrons is not None:
        rel = abs(charge - expected_electrons) / max(1.0, abs(expected_electrons))
        say(
            f"    rho normalisation: ∫ρ d³r = {charge:.6f} e "
            f"(expected {expected_electrons:.6f}, rel err {rel:.2e})"
        )
        if rel > charge_tol:
            raise ValueError(
                f"Valence density normalisation is off: ∫ρ d³r = {charge:.6f} "
                f"but {expected_electrons:.6f} electrons were expected "
                f"(rel err {rel:.2e} > {charge_tol:.1e}).  V_H is a ~500 eV "
                "term in H0 — refusing to fold in a mis-normalised density."
            )
    else:
        say(f"    rho normalisation: ∫ρ d³r = {charge:.6f} e")
    say(
        f"    Hartree Coulomb: {'2D slab-truncated (Ismail-Beigi)' if truncation_2d else '3D periodic'}"
    )
    hartree_energy = 0.5 * float(rho_v_sum) * volume / ngrid
    say(f"    Hartree energy (½∫ρV_H) = {hartree_energy:.6f} Ry")
    return V_H_r


__all__ = [
    "LocalPotentialScalars",
    "RHO_SYM_WARN",
    "build_hartree_potential",
    "compute_hartree_potential_real",
    "kinetic_diagonal",
    "local_potential_scalars",
    "spin_degeneracy_factor",
    "symmetrize_valence_density",
]
