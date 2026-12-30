"""psp/scf_potential.py — Build the DFT self-consistent potential V_scf.

Public entry points:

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

- ``ionic_potential(mf, pseudos, fft_grid, *, rho_val)``:
    V_loc of the one-body matrix ``kin_ion``, on request with the xc of the core charge.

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

from psp.ionic_gspace import _ionic_from_radial_impl, _prepare_ionic_inputs
from psp.dft_operators import (
    _compute_V_H_and_V_xc_core,
    build_V_scf,
    compute_V_H_and_V_xc,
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
    static_argnames=(
        "max_atoms", "nx", "ny", "nz", "truncation_2d", "compute_core", "has_mag", "return_core",
    ),
)
def _build_v_scf_and_v_loc_jit(
    r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
    species_tau, species_natoms, vloc_q0_in, species_meta,
    B_cart, bdot, bvec, blat, scalars, rho_val, mag, ecutrho, G_cart_in,
    *, max_atoms, nx, ny, nz, truncation_2d, compute_core, has_mag, return_core=False,
):
    """Single-JIT fused ``l=0`` Hankel tables + ``V_loc`` + ``V_H`` + ``V_xc`` -> ``(V_scf, V_loc[, core, core_g])``.

    Handles BOTH scalar (``has_mag=False``) and noncollinear magnetic
    (``has_mag=True``) paths in one compiled executable sharing ``G_cart`` and ``G^2``.
    """
    G_cart_last = (fft_box_g_cart((nx, ny, nz), B_cart, device=True, layout="channels_last")
                   if G_cart_in is None else G_cart_in)
    V_loc_r, rho_core_r, rho_core_G_scaled, geom = _ionic_from_radial_impl(
        r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
        species_tau, species_natoms, vloc_q0_in, species_meta,
        B_cart, scalars,
        max_atoms=max_atoms, nx=nx, ny=ny, nz=nz,
        truncation_2d=truncation_2d, compute_core=compute_core,
        G_cart_last=G_cart_last,
    )
    G_cart_use, G2_safe_3d, zero_mask_3d, f2d_3d = geom
    geometry = (G2_safe_3d, zero_mask_3d, None, f2d_3d)
    if has_mag:
        V_H_r, v_xc_r, B_xc_r = _compute_V_H_and_V_xc_core(
            rho_val, rho_core_r, rho_core_G_scaled, G_cart_use, bdot, bvec, blat,
            truncation_2d=truncation_2d, mag=mag, ecutrho=ecutrho,
            _geometry=geometry,
        )
        V_scf = build_V_scf(V_loc_r, V_H_r, v_xc_r, B_xc_r)
        if return_core:
            return V_scf, V_loc_r, rho_core_r, rho_core_G_scaled
        return V_scf, V_loc_r
    V_H_r, V_xc_r = _compute_V_H_and_V_xc_core(
        rho_val, rho_core_r, rho_core_G_scaled, G_cart_use, bdot, bvec, blat,
        truncation_2d=truncation_2d, _geometry=geometry,
    )
    V_scf = build_V_scf(V_loc_r, V_H_r, V_xc_r)
    if return_core:
        return V_scf, V_loc_r, rho_core_r, rho_core_G_scaled
    return V_scf, V_loc_r


def _build_v_scf_fused(
    mf,
    species_list,
    rho_val: jax.Array,
    *,
    truncation_2d: bool,
    magnetization: jax.Array | None = None,
    G_cart: jax.Array | None = None,
    return_core: bool = False,
):
    """Run the fused 1-JIT scalar or noncollinear magnetic ``(V_scf, V_loc[, core, core_g])`` path."""
    nx, ny, nz = (int(v) for v in mf.fft_grid)
    has_mag = magnetization is not None
    rho_dev = jnp.asarray(rho_val, dtype=jnp.float64)
    bdot_dev = jnp.asarray(mf.bdot, dtype=jnp.float64)
    bvec_dev = jnp.asarray(mf.bvec, dtype=jnp.float64)
    blat_dev = jnp.asarray(float(mf.blat), dtype=jnp.float64)
    G_cart_dev = None if G_cart is None else jnp.asarray(G_cart, dtype=jnp.float64)
    mag_dev = jnp.asarray(magnetization, dtype=jnp.float64) if has_mag else None
    ecutrho_dev = (
        jnp.asarray(float(mf.ecutrho), dtype=jnp.float64) if has_mag else None
    )

    prep = _prepare_ionic_inputs(
        mf, species_list, (nx, ny, nz),
        truncation_2d=bool(truncation_2d), need_core=True,
    )
    if prep is None:
        V_loc = jnp.zeros((nx, ny, nz), dtype=jnp.float64)
        if has_mag:
            V_scf = compute_V_scf_from_V_loc_noncollinear(
                V_loc, rho_dev, None, None, mag_dev, G_cart_dev,
                bdot_dev, bvec_dev, blat_dev,
                ecutrho=ecutrho_dev, truncation_2d=bool(truncation_2d))
        else:
            V_scf = compute_V_scf_from_V_loc(
                V_loc, rho_dev, None, None, G_cart_dev,
                bdot_dev, bvec_dev, blat_dev, truncation_2d=bool(truncation_2d))
        if return_core:
            return V_scf, V_loc, None, None
        return V_scf, V_loc

    return _build_v_scf_and_v_loc_jit(
        prep["r_pad"], prep["vloc_r_pad"], prep["rho_c_pad"],
        prep["w0_pad"], prep["z_e2"], prep["q_grid"],
        prep["species_tau"], prep["species_natoms"],
        prep["vloc_q0"], prep["species_meta"],
        prep["B_cart"], bdot_dev, bvec_dev, blat_dev,
        prep["scalars"], rho_dev, mag_dev, ecutrho_dev, G_cart_dev,
        max_atoms=prep["max_atoms"], nx=nx, ny=ny, nz=nz,
        truncation_2d=bool(truncation_2d),
        compute_core=prep["compute_core"],
        has_mag=has_mag,
        return_core=bool(return_core),
    )


def build_dft_potentials(
    mf,
    pseudos: dict,
    rho_val: jax.Array,
    *,
    truncation_2d: bool,
    magnetization: jax.Array | None = None,
    build_vnl: bool = True,
    vnl_derivatives: bool = False,
    verbose: bool = True,
    species_list=None,
    G_cart: jax.Array | None = None,
    return_core: bool = False,
):
    """Build (V_scf, V_loc, vnl_setup) — or (V_scf, V_loc, vnl_setup, core, core_g) — on the FFT grid.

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
    vnl_derivatives : bool
        Whether to build ``Gp_table`` (``H_{l+1}`` derivative Hankel table) on
        ``vnl_setup``.  Default ``False`` (saves the ``l+1`` radial pass for
        ``run_nscf`` / ``run_dense_h``); pass ``True`` when differentiating
        ``V_NL`` w.r.t. ``k`` (``run_sternheimer``).
    verbose : bool
        Print timing.
    species_list : list[SpeciesData], optional
        Pre-extracted species list from ``psp.species.extract_species(pseudos)``;
        computed once and shared across ionic and VNL builders when omitted.
    G_cart : (nx, ny, nz, 3) float64, optional
        Precomputed Cartesian G-vectors on device; constructed inside the fused
        V_scf JIT when ``None``.
    return_core : bool
        When True, also return ``(rho_core_r, rho_core_G_scaled)`` (both ``None``
        when no live species has NLCC) as a 5-tuple ``(V_scf, V_loc, vnl_setup,
        core, core_g)`` so downstream consumers (e.g. ``MeanField``) avoid a
        redundant ``build_ionic_and_core`` pass.

    Returns
    -------
    V_scf : (nx, ny, nz) float64, or (2, 2, nx, ny, nz) complex128 when magnetic
        Combined local potential V_loc + V_H + V_xc (+ B_xc·σ).
    V_loc : (nx, ny, nz) float64
        Ionic local potential alone (kept separately for h_diag).
    vnl_setup : vnl_ops.VNLSetup or None
        Nonlocal-projector setup (radial tables + channel data), or ``None``
        when ``build_vnl=False``.
    core, core_g : jax.Array or None (only when ``return_core=True``)
        NLCC real-space core density ``(nx, ny, nz)`` float64 and scaled
        reciprocal-space core density ``(nx, ny, nz)`` complex128, or ``None``
        when no live species has NLCC.
    """
    nspinor = int(mf.nspinor)
    t0 = time.perf_counter()

    from psp.species import extract_species
    if species_list is None:
        species_list = extract_species(pseudos)
    fused_res = _build_v_scf_fused(
        mf, list(species_list), rho_val,
        truncation_2d=bool(truncation_2d),
        magnetization=magnetization,
        G_cart=G_cart,
        return_core=bool(return_core),
    )
    if return_core:
        V_scf, V_loc, core, core_g = fused_res
    else:
        V_scf, V_loc = fused_res
        core = core_g = None
    # j-resolved vs j-averaged V_NL is read inside build_vnl_setup from
    # ``mf.spinorbit`` (QE <spinorbit>, from the .save or the schema that
    # authenticates the WFN).
    if build_vnl:
        vnl_setup = vnl_ops.build_vnl_setup(
            mf, pseudos=pseudos, nspinor=nspinor,
            q_max=float(np.sqrt(float(mf.ecutwfc))) * 1.01,
            derivatives=bool(vnl_derivatives),
            species_list=species_list)
    else:
        vnl_setup = None

    if verbose:
        log.debug(f"  Potentials: {time.perf_counter()-t0:.2f}s")

    if return_core:
        return V_scf, V_loc, vnl_setup, core, core_g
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


def _of_the_cell(wfn, pseudos: dict) -> dict:
    """The pseudopotentials of elements that the cell contains; the folder can hold more."""
    from psp.pseudos import symbol_to_Z
    present = {int(z) for z in np.asarray(wfn.atom_types).ravel()}
    return {element: p for element, p in pseudos.items() if symbol_to_Z(element) in present}


def core_charge_elements(wfn, pseudos: dict) -> list[str]:
    """Elements of the cell whose pseudopotential has a core charge."""
    from psp.species import extract_species
    return sorted(sp.element for sp in extract_species(_of_the_cell(wfn, pseudos)) if sp.has_nlcc)


def core_xc_state(wfn, pseudos: dict, *, nlcc: bool, named: bool, mesh=None) -> str:
    """What ``kin_ion`` holds of the xc of the core charge: one of ``file_io.kin_ion.CORE_XC_*``.

    The term is rebuilt for nonmagnetic PBE only.  Another run goes on without it and says so, but
    refuses if its deck names the key (``named``).
    """
    from file_io.kin_ion import CORE_XC_INCLUDED, CORE_XC_NO_CHARGE, CORE_XC_NOT_AVAILABLE, CORE_XC_OFF
    from psp.operator_checks import validate_pbe_hamiltonian_inputs
    elements = core_charge_elements(wfn, pseudos)
    if not elements:
        return CORE_XC_NO_CHARGE
    if not nlcc:
        return CORE_XC_OFF
    try:
        validate_pbe_hamiltonian_inputs(wfn, _of_the_cell(wfn, pseudos), require_nonmagnetic=True, mesh=mesh,
                                        gate="nlcc", fix="set nlcc = false")
    except ValueError as reason:
        if named:
            raise
        log.warning(f"nlcc: the energies leave out the xc between the valence electrons and the core charge of "
                    f"{', '.join(elements)}, which is rebuilt for nonmagnetic PBE only ({reason})")
        return CORE_XC_NOT_AVAILABLE
    return CORE_XC_INCLUDED


def ionic_potential(mf, pseudos: dict, fft_grid, *, truncation_2d: bool, species_list=None,
                    rho_val: jax.Array | None = None) -> jax.Array:
    """``V_loc(r)`` (Ry) of the one-body Hamiltonian that GW builds on.

    With ``rho_val`` (deck key ``nlcc``) it also holds ``V_xc[rho_val + rho_core] - V_xc[rho_val]``, the
    xc between the valence electrons and the core charge of the pseudopotentials.  A pseudopotential
    with a core charge does not contain that interaction, and Sigma sums valence bands only, so without
    this term it is nowhere.  BerkeleyGW has it with ``vxc.dat`` (``pw2bgw`` leaves the core charge out
    of the ``V_xc`` that Sigma replaces), but not with ``kih.dat``.
    """
    from psp.ionic_gspace import build_ionic_and_core
    v_loc, core, core_g = build_ionic_and_core(
        mf, pseudos, fft_grid, truncation_2d=bool(truncation_2d), need_core=rho_val is not None,
        species_list=species_list)
    if rho_val is None or core is None or not bool(jnp.any(core)):
        return v_loc
    if isinstance(rho_val, jax.Array):
        if not getattr(rho_val.sharding, "is_fully_replicated", True):
            raise ValueError(
                f"GATE scf_potential_sharding: got: non-replicated rho_val with sharding {rho_val.sharding!r}; "
                "want: a fully replicated jax.Array or host numpy.ndarray; "
                "why: ionic_potential reads shard 0 to compute V_xc[rho_val + rho_core] - V_xc[rho_val]; "
                "fix: pass a fully replicated rho_val array."
            )
        rho_local = jnp.asarray(np.asarray(rho_val.addressable_data(0)), dtype=jnp.float64)
    else:
        rho_local = jnp.asarray(rho_val, dtype=jnp.float64)
    cell = [jnp.asarray(np.asarray(x, dtype=np.float64)) for x in (mf.bdot, mf.bvec, mf.blat)]
    with_core, without = (
        compute_V_H_and_V_xc(rho_local, *charge, None, *cell, truncation_2d=bool(truncation_2d))[1]
        for charge in ((core, core_g), (None, None)))
    return v_loc + with_core - without


__all__ = ["build_dft_potentials", "build_rho_val_from_wfn", "core_charge_elements", "core_xc_state",
           "ionic_potential"]
