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
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from psp.ionic_gspace import build_ionic_and_core, _fft_box_max_q, _ionic_gspace_impl
from psp.dft_operators import (
    _compute_V_H_and_V_xc_impl,
    compute_V_scf_from_V_loc,
    compute_V_scf_from_V_loc_noncollinear,
)
import psp.vnl_ops as vnl_ops
from common.fft_helpers import SphereBoxPlan
from common.log import get_logger
from vcoul import fft_box_g_cart

log = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  V_scf builder (lift-out of run_nscf._build_potentials)
# ═══════════════════════════════════════════════════════════════════════

@functools.partial(
    jax.jit,
    static_argnames=("max_atoms", "nx", "ny", "nz", "truncation_2d", "compute_core"),
)
def _build_v_scf_and_v_loc_jit(
    r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
    species_tau, species_natoms, vloc_q0_in, species_meta,
    B_cart, bdot, bvec, blat, scalars, rho_val, G_cart_in,
    *, max_atoms, nx, ny, nz, truncation_2d, compute_core,
):
    """Single-JIT fused ``l=0`` Hankel tables + ``V_loc`` + ``V_H`` + ``V_xc`` -> ``(V_scf, V_loc)``.

    Replaces 3 separate JITs (``_l0_vloc_hankel`` + ``_ionic_gspace_jit`` +
    ``compute_V_scf_from_V_loc``) with one executable sharing ``G_cart`` and ``G^2`` once.
    """
    from psp.radial.radial_jax import spherical_jn_jax
    from psp.radial_tables import _TWO_OVER_SQRT_PI

    n_sp = int(r_pad.shape[0])

    def _one_l0(r0, vlr, rcr, ze2, w0):
        safe_r = jnp.where(r0 > 0.0, r0, 1.0)
        erf_over_r = jnp.where(r0 > 0.0, jax.lax.erf(r0) / safe_r, _TWO_OVER_SQRT_PI)
        v_sr = vlr + ze2 * erf_over_r
        rows = jnp.stack([v_sr, rcr], axis=0) if compute_core else v_sr[None, :]
        qr = q_grid[:, None] * r0[None, :]
        j0 = spherical_jn_jax(0, qr)
        return (rows * (r0 * r0 * w0)[None, :]) @ j0.T

    if n_sp == 1:
        l0 = _one_l0(r_pad[0], vloc_r_pad[0], rho_c_pad[0], z_e2[0], w0_pad[0])[None]
    else:
        l0 = jax.vmap(_one_l0)(r_pad, vloc_r_pad, rho_c_pad, z_e2, w0_pad)
    tables_vloc = l0[:, 0, :]
    tables_nlcc = l0[:, 1, :] if compute_core else None
    vloc_q0 = tables_vloc[:, 0] if truncation_2d else vloc_q0_in

    G_cart_last = (fft_box_g_cart((nx, ny, nz), B_cart, device=True, layout="channels_last")
                   if G_cart_in is None else G_cart_in)
    V_loc_r, rho_core_r, rho_core_G_scaled, geom = _ionic_gspace_impl(
        species_tau, species_natoms,
        tables_nlcc, tables_vloc, vloc_q0, species_meta,
        B_cart, scalars,
        max_atoms=max_atoms, nx=nx, ny=ny, nz=nz,
        truncation_2d=truncation_2d, compute_core=compute_core,
        G_cart_last=G_cart_last,
    )
    G_cart_use, G2_safe_3d, zero_mask_3d, f2d_3d = geom
    V_H_r, V_xc_r = _compute_V_H_and_V_xc_impl(
        rho_val, rho_core_r, rho_core_G_scaled, G_cart_use, bdot, bvec, blat,
        truncation_2d=truncation_2d,
        _geometry=(G2_safe_3d, zero_mask_3d, None, f2d_3d),
    )
    return V_loc_r + V_H_r + V_xc_r, V_loc_r


def _build_scalar_v_scf_fused(
    mf,
    species_list,
    rho_val: jax.Array,
    *,
    truncation_2d: bool,
    G_cart: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run the fused 1-JIT scalar ``(V_scf, V_loc)`` path (fallback for empty-atom cells)."""
    from psp.radial_tables import alpha_z, qe_vloc_radial_scheme
    from psp.species import build_atom_species_map

    nx, ny, nz = (int(v) for v in mf.fft_grid)
    vol = float(mf.cell_volume)
    B_cart = float(mf.blat) * np.asarray(mf.bvec, dtype=np.float64)
    all_natoms, all_tau, _ = build_atom_species_map(mf, species_list)
    live_idx = [i for i in range(len(species_list)) if int(all_natoms[i]) > 0]
    rho_dev = jnp.asarray(rho_val, dtype=jnp.float64)
    bdot_dev = jnp.asarray(mf.bdot, dtype=jnp.float64)
    bvec_dev = jnp.asarray(mf.bvec, dtype=jnp.float64)
    blat_dev = jnp.asarray(float(mf.blat), dtype=jnp.float64)
    G_cart_dev = None if G_cart is None else jnp.asarray(G_cart, dtype=jnp.float64)
    if not live_idx:
        V_loc = jnp.zeros((nx, ny, nz), dtype=jnp.float64)
        V_scf = compute_V_scf_from_V_loc(
            V_loc, rho_dev, None, None, G_cart_dev,
            bdot_dev, bvec_dev, blat_dev, truncation_2d=truncation_2d)
        return V_scf, V_loc

    live_species = [species_list[i] for i in live_idx]
    species_natoms = all_natoms[live_idx]
    max_atoms = int(np.max(species_natoms))
    species_tau = all_tau[live_idx, :max_atoms]

    max_g = _fft_box_max_q((nx, ny, nz), B_cart)
    q_max = max(max_g * 1.01, max_g + 1.0e-2)
    n_q = max(400, int(np.ceil(q_max / 5.0e-3)) + 1)
    q_np = np.linspace(0.0, max(q_max, 1.0e-8), n_q)
    dq = float(q_np[1] - q_np[0]) if n_q > 1 else 1.0

    schemes = [qe_vloc_radial_scheme(sp.r, sp.rab) for sp in live_species]
    max_msh = max(m for m, _ in schemes)
    n_sp = len(live_species)
    r_pad = np.zeros((n_sp, max_msh), dtype=np.float64)
    vloc_r_pad = np.zeros((n_sp, max_msh), dtype=np.float64)
    rho_c_pad = np.zeros((n_sp, max_msh), dtype=np.float64)
    w0_pad = np.zeros((n_sp, max_msh), dtype=np.float64)
    has_nlcc_live = np.zeros(n_sp, dtype=bool)
    for i, (sp, (msh, w0_np)) in enumerate(zip(live_species, schemes)):
        r_pad[i, :msh] = sp.r[:msh]
        vloc_r_pad[i, :msh] = sp.vloc_r[:msh]
        w0_pad[i, :msh] = w0_np
        if sp.has_nlcc:
            rho_c_pad[i, :msh] = sp.rho_core_r[:msh]
            has_nlcc_live[i] = True
    compute_core = bool(np.any(has_nlcc_live))
    z_e2 = np.asarray([float(sp.z_valence) * 2.0 for sp in live_species], dtype=np.float64)
    if truncation_2d:
        vloc_q0_np = np.zeros(n_sp, dtype=np.float64)
    else:
        vloc_q0_np = np.asarray(
            [alpha_z(sp, vol) * vol / (4.0 * np.pi) for sp in live_species],
            dtype=np.float64,
        )
    sqrtN = math.sqrt(float(nx * ny * nz))
    species_meta = np.stack([
        np.where(has_nlcc_live, 4.0 * np.pi / vol, 0.0),
        np.full(n_sp, sqrtN * 4.0 * np.pi / vol, dtype=np.float64),
        np.asarray([sp.z_valence for sp in live_species], dtype=np.float64),
    ], axis=0)
    scalars = np.asarray((dq, vol), dtype=np.float64)
    return _build_v_scf_and_v_loc_jit(
        jnp.asarray(r_pad), jnp.asarray(vloc_r_pad), jnp.asarray(rho_c_pad),
        jnp.asarray(w0_pad), jnp.asarray(z_e2), jnp.asarray(q_np),
        jnp.asarray(species_tau, dtype=jnp.float64), jnp.asarray(species_natoms, dtype=jnp.int32),
        jnp.asarray(vloc_q0_np), jnp.asarray(species_meta),
        jnp.asarray(B_cart, dtype=jnp.float64), bdot_dev, bvec_dev, blat_dev,
        jnp.asarray(scalars), rho_dev, G_cart_dev,
        max_atoms=max_atoms, nx=nx, ny=ny, nz=nz,
        truncation_2d=bool(truncation_2d), compute_core=compute_core,
    )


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
    if magnetization is None:
        V_scf, V_loc = _build_scalar_v_scf_fused(
            mf, list(species_list), rho_val,
            truncation_2d=bool(truncation_2d), G_cart=G_cart,
        )
    else:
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
