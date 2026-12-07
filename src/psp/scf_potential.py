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

import time

import jax
import jax.numpy as jnp
import numpy as np

from psp.ionic_gspace import build_ionic_and_core
from psp.dft_operators import (build_G_cart, build_V_scf, compute_V_H_and_V_xc,
                               compute_V_H_and_V_xc_noncollinear)
import psp.vnl_ops as vnl_ops
from common.fft_helpers import local_ifftn3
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
    verbose: bool = True,
) -> tuple[jax.Array, jax.Array, vnl_ops.VNLSetup]:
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
    verbose : bool
        Print timing.

    Returns
    -------
    V_scf : (nx, ny, nz) float64, or (2, 2, nx, ny, nz) complex128 when magnetic
        Combined local potential V_loc + V_H + V_xc (+ B_xc·σ).
    V_loc : (nx, ny, nz) float64
        Ionic local potential alone (kept separately for h_diag).
    vnl_setup : vnl_ops.VNLSetup
        Nonlocal-projector setup (radial tables + channel data).
    """
    fft_grid = mf.fft_grid
    nspinor = int(mf.nspinor)
    t0 = time.perf_counter()

    V_loc, rho_core, rho_core_G = build_ionic_and_core(
        mf, pseudos, fft_grid, truncation_2d=truncation_2d)
    rho_val = jnp.asarray(rho_val, dtype=jnp.float64)
    nx, ny, nz = int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2])
    G_cart = build_G_cart(nx, ny, nz,
                          float(mf.blat) * np.asarray(mf.bvec, dtype=float))
    if magnetization is None:
        V_H, V_xc = compute_V_H_and_V_xc(
            rho_val, rho_core, rho_core_G, G_cart,
            jnp.asarray(mf.bdot, dtype=jnp.float64),
            jnp.asarray(mf.bvec, dtype=jnp.float64), mf.blat,
            truncation_2d=truncation_2d)
        V_scf = build_V_scf(V_loc, V_H, V_xc)
    else:
        V_H, V_xc, B_xc = compute_V_H_and_V_xc_noncollinear(
            rho_val, rho_core, rho_core_G,
            jnp.asarray(magnetization, dtype=jnp.float64), G_cart,
            jnp.asarray(mf.bdot, dtype=jnp.float64),
            jnp.asarray(mf.bvec, dtype=jnp.float64), mf.blat,
            ecutrho=float(mf.ecutrho), truncation_2d=truncation_2d)
        V_scf = build_V_scf(V_loc, V_H, V_xc, B_xc)
    # j-resolved vs j-averaged V_NL is read inside build_vnl_setup from
    # ``mf.spinorbit`` (QE <spinorbit>, from the .save or the schema that
    # authenticates the WFN).
    vnl_setup = vnl_ops.build_vnl_setup(
        mf, pseudos=pseudos, nspinor=nspinor,
        q_max=float(np.sqrt(float(mf.ecutwfc))) * 1.01)

    if verbose:
        log.debug(f"  Potentials: {time.perf_counter()-t0:.2f}s")

    return V_scf, V_loc, vnl_setup


# ═══════════════════════════════════════════════════════════════════════
#  ρ_val from WFN.h5 (star-wedge sum + scalar FFT-field symmetrisation)
# ═══════════════════════════════════════════════════════════════════════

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
    if getattr(sym, "parent_k_domain", "ibz") == "full_bz":
        from common.wfn_transforms import load_kpoint_fftbox
        rho_r = jnp.zeros(grid, dtype=jnp.float64)
        for ik in range(nk_full):
            psi_box = load_kpoint_fftbox(wfn, sym, meta, ik, n_occ)
            psi_r = local_ifftn3(psi_box, axes=(-3, -2, -1), norm='ortho')
            rho_r = rho_r + jnp.sum(jnp.abs(psi_r) ** 2, axis=(0, 1))
        rho_r = rho_r * (spin_factor / nk_full) * (N_grid / vol)
    else:
        from common.wfn_transforms import process_local_mesh, to_box
        from symmetry_maps import star_wedge_rows, symmetrize_scalar_fft_field
        from wfn_loader import IBZRows

        wedge_labels, irr_take = star_wedge_rows(sym)
        star_weights = np.bincount(
            np.asarray(irr_take, dtype=np.int64),
            minlength=int(wedge_labels.size),
        ).astype(np.float64)
        local_mesh = process_local_mesh()
        rho_ir = jnp.zeros(grid, dtype=jnp.float64)
        for i_orb, ik_ibz in enumerate(wedge_labels):
            k_spec = IBZRows((int(ik_ibz),))
            psi = wfn.load_process_local(bands=(0, int(n_occ)), k=k_spec)
            psi_box = to_box(psi, wfn.box_index(k=k_spec), grid, mesh=local_mesh)[0]
            psi_r = local_ifftn3(psi_box, axes=(-3, -2, -1), norm='ortho')
            rho_ir = rho_ir + float(star_weights[i_orb]) * jnp.sum(
                jnp.abs(psi_r) ** 2, axis=(0, 1))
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
