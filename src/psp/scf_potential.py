"""psp/scf_potential.py — Build the DFT self-consistent potential V_scf.

Two public entry points, one helper:

- ``build_dft_potentials(mf, pseudos, rho_val, *, truncation_2d, verbose)``:
    Assemble (V_scf, V_loc, vnl_setup) from a duck-typed mean-field
    information object ``mf`` (either ``CrystalData`` or ``WFNReader`` —
    both expose ``bvec``, ``bdot``, ``blat``, ``fft_grid``, ``nspinor``,
    ``ecutwfc``, ``atom_types``, ``atom_positions``, ``cell_volume``)
    plus an explicit real-space valence density.

    V_scf = V_loc + V_H[ρ_val + ρ_core] + V_xc[ρ_val + ρ_core]

- ``build_rho_val_from_wfn(wfn, sym, meta, n_occ)``:
    Build ρ_val(r) on the FFT grid by streaming over the **star wedge**
    (``k_ir`` with star weights) and symmetrizing once via
    ``symmetry_maps.symmetrize_scalar_fft_field`` (matching ``gw.hartree``
    with ``r_k×`` fewer 3D IFFTs and WFN reads).

Lifted from ``psp/run_nscf._build_potentials`` so both the NSCF driver and
the Sternheimer driver can share the pipeline without CrystalData
coupling in the Sternheimer path.
"""
from __future__ import annotations

import functools
import time

import jax
import jax.numpy as jnp
import numpy as np

from psp.ionic_gspace import build_ionic_and_core
from psp.dft_operators import (
    compute_V_scf_from_V_loc,
    compute_V_scf_from_V_loc_noncollinear,
)
import psp.vnl_ops as vnl_ops
from common.fft_helpers import SphereBoxPlan
from common.log import get_logger

log = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  V_scf builder (lift-out of run_nscf._build_potentials)
# ═══════════════════════════════════════════════════════════════════════

def build_dft_potentials(
    mf,
    pseudos: dict,
    rho_val: jax.Array,
    *,
    truncation_2d: bool,
    magnetization: jax.Array | None = None,
    build_vnl: bool = True,
    verbose: bool = True,
    species_list=None,
    G_cart: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, vnl_ops.VNLSetup | None]:
    """Build (V_scf, V_loc, vnl_setup) on the FFT grid.

    Parameters
    ----------
    mf : WFNReader or CrystalData (duck-typed)
        Source of structural data: ``fft_grid``, ``nspinor``, ``bvec``,
        ``bdot``, ``blat``, ``ecutwfc``, ``atom_types``, ``atom_positions``,
        ``cell_volume``.
    pseudos : dict
        ``{symbol: Pseudopotential}`` from ``psp.pseudos.load_pseudopotentials``.
    rho_val : (nx, ny, nz) float64
        Real-space valence charge density in e/bohr³.
    truncation_2d : bool
        Apply 2D Coulomb truncation in V_H (slab geometries).
    magnetization : (3, nx, ny, nz) float64, optional
        m(r) of a noncollinear magnetic run; V_scf is then the spin matrix
        (2, 2, nx, ny, nz) v δ + B_xc·σ (QE's general noncollinear GGA branch).
    build_vnl : bool
        When False, skip building ``VNLSetup`` and return ``(V_scf, V_loc, None)``.
    verbose : bool
        Print timing.
    species_list : list[SpeciesData], optional
        Pre-extracted species list from ``psp.species.extract_species(pseudos)``;
        computed once and shared across ionic and VNL builders when omitted.
    G_cart : (nx, ny, nz, 3) float64, optional
        Precomputed Cartesian G-vectors on device; constructed inside the fused
        V_scf JIT when ``None``.

    Returns
    -------
    V_scf : (nx, ny, nz) float64, or (2, 2, nx, ny, nz) complex128 when magnetic
        Combined local potential V_loc + V_H + V_xc (+ B_xc·σ).
    V_loc : (nx, ny, nz) float64
        Ionic local potential alone (kept separately for h_diag).
    vnl_setup : vnl_ops.VNLSetup or None
        Nonlocal-projector setup (radial tables + channel data), or ``None``
        when ``build_vnl=False``.
    """
    fft_grid = mf.fft_grid
    nspinor = int(mf.nspinor)
    t0 = time.perf_counter()

    from psp.species import extract_species
    if species_list is None:
        species_list = extract_species(pseudos)
    has_nlcc = any(sp.has_nlcc for sp in species_list)
    V_loc, rho_core, rho_core_G = build_ionic_and_core(
        mf, pseudos, fft_grid, truncation_2d=truncation_2d, need_core=has_nlcc,
        species_list=species_list)
    rho_val = jnp.asarray(rho_val, dtype=jnp.float64)
    bdot_dev = jnp.asarray(mf.bdot, dtype=jnp.float64)
    bvec_dev = jnp.asarray(mf.bvec, dtype=jnp.float64)
    blat_dev = jnp.asarray(float(mf.blat), dtype=jnp.float64)
    G_cart_dev = (None if G_cart is None
                  else jnp.asarray(G_cart, dtype=jnp.float64))
    if magnetization is None:
        V_scf = compute_V_scf_from_V_loc(
            V_loc, rho_val, rho_core, rho_core_G, G_cart_dev,
            bdot_dev, bvec_dev, blat_dev,
            truncation_2d=truncation_2d)
    else:
        V_scf = compute_V_scf_from_V_loc_noncollinear(
            V_loc, rho_val, rho_core, rho_core_G,
            jnp.asarray(magnetization, dtype=jnp.float64), G_cart_dev,
            bdot_dev, bvec_dev, blat_dev,
            ecutrho=jnp.asarray(float(mf.ecutrho), dtype=jnp.float64),
            truncation_2d=truncation_2d)
    # j-resolved vs j-averaged V_NL is read inside build_vnl_setup from
    # ``mf.spinorbit`` (QE <spinorbit>, from the .save or the schema that
    # authenticates the WFN).
    if build_vnl:
        vnl_setup = vnl_ops.build_vnl_setup(
            mf, pseudos=pseudos, nspinor=nspinor,
            q_max=float(np.sqrt(float(mf.ecutwfc))) * 1.01,
            species_list=species_list)
    else:
        vnl_setup = None

    if verbose:
        log.debug(f"  Potentials: {time.perf_counter()-t0:.2f}s")

    return V_scf, V_loc, vnl_setup


# ═══════════════════════════════════════════════════════════════════════
#  ρ_val from WFN.h5 (star-wedge sum + scalar FFT-field symmetrisation)
# ═══════════════════════════════════════════════════════════════════════

@functools.partial(jax.jit, static_argnames=("plan",))
def _density_from_psi_g_jit(
    psi: jax.Array,
    bidx: jax.Array,
    *,
    plan: SphereBoxPlan,
) -> jax.Array:
    """Single-k ``sum_{n,s} |IFFT_ortho(psi)|^2`` routed through ``SphereBoxPlan.to_rbox``."""
    psi_r = plan.to_rbox(psi, bidx, norm="ortho")[0]
    return jnp.sum(jnp.abs(psi_r) ** 2, axis=(0, 1))


def build_rho_val_from_wfn(wfn, sym, meta, n_occ: int, *, verbose: bool = True) -> jax.Array:
    """Build ρ_val(r) from a WFN.h5 via star-wedge sum and scalar symmetrisation.

        ρ_ir(r) = (spin_factor / N_k) · (N_grid / Ω) · Σ_{k̄∈star} w_{k̄} Σ_{v<n_occ} Σ_s |ψ_{v,k̄,s}(r)|²
        ρ_val(r) = symmetrize_scalar_fft_field(ρ_ir, sym)

    spin_factor = 2 for nspinor=1 (scalar), 1 for nspinor=2 (FR).  Evaluating
    only on the star wedge reduces WFN loads and 3D IFFTs by ``r_k×`` while
    reproducing the full-BZ sum to machine precision via the orbit-stabilizer
    identity on the occupied subspace.

    Parameters
    ----------
    wfn : file_io.WFNReader
    sym : symmetry_maps.SymMaps
    meta : common.Meta
    n_occ : int
        Number of occupied bands per k (insulator).  For FR/nspinor=2 this
        is ``wfn.nelec``; for scalar/nspinor=1 this is ``wfn.nelec // 2``.
    verbose : bool
        Print density integral (should equal total electron count within
        FFT-grid discretisation error).

    Returns
    -------
    rho_r : (nx, ny, nz) float64 — ρ_val in e/bohr³.
    """
    nx, ny, nz = (int(v) for v in meta.fft_grid)
    grid = (nx, ny, nz)
    N_grid = nx * ny * nz
    vol = float(wfn.cell_volume)
    nk_full = int(sym.nk_tot)
    nspinor = int(meta.nspinor)
    spin_factor = 2 if nspinor == 1 else 1

    t0 = time.perf_counter()
    from common.wfn_transforms import _refuse_spinor_zero_fill
    if getattr(sym, "parent_k_domain", "ibz") == "full_bz":
        bidx_all = wfn.box_index(k="full_bz")
        plan = SphereBoxPlan.from_box_index(bidx_all, grid) or SphereBoxPlan.full(grid)
        rho_r = jnp.zeros(grid, dtype=jnp.float64)
        for ik in range(nk_full):
            psi = wfn.load_process_local(bands=(0, int(n_occ)), k=[int(ik)])
            ns_have = int(psi.shape[2])
            if nspinor > ns_have:
                _refuse_spinor_zero_fill(
                    nspinor, ns_have, origin="scf_potential.build_rho_val_from_wfn")
            rho_r = rho_r + _density_from_psi_g_jit(
                psi, jnp.asarray(bidx_all[ik:ik + 1], dtype=jnp.int32), plan=plan)
        rho_r = rho_r * (spin_factor / nk_full) * (N_grid / vol)
    else:
        from symmetry_maps import star_wedge_rows, symmetrize_scalar_fft_field
        from wfn_loader import IBZRows

        wedge_labels, irr_take = star_wedge_rows(sym)
        star_weights = np.bincount(
            np.asarray(irr_take, dtype=np.int64),
            minlength=int(wedge_labels.size),
        ).astype(np.float64)
        k_wedge = IBZRows(tuple(int(ik_ibz) for ik_ibz in wedge_labels))
        bidx_wedge = wfn.box_index(k=k_wedge)
        plan = SphereBoxPlan.from_box_index(bidx_wedge, grid) or SphereBoxPlan.full(grid)
        rho_ir = jnp.zeros(grid, dtype=jnp.float64)
        for i_orb, ik_ibz in enumerate(wedge_labels):
            k_spec = IBZRows((int(ik_ibz),))
            psi = wfn.load_process_local(bands=(0, int(n_occ)), k=k_spec)
            ns_have = int(psi.shape[2])
            if nspinor > ns_have:
                _refuse_spinor_zero_fill(
                    nspinor, ns_have, origin="scf_potential.build_rho_val_from_wfn")
            rho_ir = rho_ir + float(star_weights[i_orb]) * _density_from_psi_g_jit(
                psi, jnp.asarray(bidx_wedge[i_orb:i_orb + 1], dtype=jnp.int32), plan=plan)
        rho_ir = rho_ir * (spin_factor / nk_full) * (N_grid / vol)
        rho_r = symmetrize_scalar_fft_field(rho_ir, sym)

    # This reduction can synchronize a distributed JAX value.  Execute it
    # on every rank even though only a verbose rank prints the result.
    integral = float(jnp.sum(rho_r)) * vol / N_grid
    if verbose:
        dt = time.perf_counter() - t0
        log.info(f"  ρ_val integral: {integral:.4f} e  "
                 f"(expected {spin_factor * n_occ}, {dt:.2f}s)")

    return rho_r


__all__ = ["build_dft_potentials", "build_rho_val_from_wfn"]
