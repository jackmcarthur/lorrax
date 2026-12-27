"""psp/ionic_gspace.py — Unified G-space setup for ionic potentials and core charge.

Provides jittable primitives that are lax.scan-composable:

1. species_structure_factor  — S_s(G) = Σ_{a∈s} e^{-2πi G·τ_a}
2. accumulate_species_on_G   — Σ_s pf_s · f_s(|G|) · S_s(G)  via lax.scan

These replace the Python loops over atoms/species in build_core_density
and build_local_ionic_potential_on_G_total.  The same interp_uniform_jax
primitive is reused by vnl_ops for per-k projector evaluation.

QE reference: setlocal.f90 (vloc accumulation), struct_fact.f90 (species
structure factors), set_rhoc.f90 (NLCC), init_us_2.f90 (VNL projectors).
All four use the same tabulate-on-q-grid → interpolate → structure-factor
→ accumulate → IFFT pipeline.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from common.fft_helpers import local_ifftn3  # 3-D fields: all three axes
import numpy as np

from psp.radial.radial_jax import interp_uniform_jax
from common.log import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Primitive 1: species structure factors via lax.scan over atoms
# ---------------------------------------------------------------------------

@functools.partial(jax.jit, static_argnames=("max_atoms",))
def species_structure_factors(
    species_tau: jax.Array,
    species_natoms: jax.Array,
    G_crys_flat: jax.Array,
    max_atoms: int,
) -> jax.Array:
    """Compute S_s(G) = Σ_{a∈s} e^{-2πi G·τ_a} for each species.

    Uses nested lax.scan: outer over species, inner over atoms.
    Memory: O(N) per step, never materializes (n_sp × max_at × N).

    Parameters
    ----------
    species_tau : (n_species, max_atoms, 3) — padded crystal coords
    species_natoms : (n_species,) int — actual atom count per species
    G_crys_flat : (N, 3) float — integer Miller indices, flattened FFT grid
    max_atoms : static int — padding dimension

    Returns
    -------
    S : (n_species, N) complex128
    """
    N = G_crys_flat.shape[0]

    def _one_species(_, inputs):
        tau_padded, natoms = inputs   # (max_atoms, 3), scalar

        @jax.checkpoint
        def _one_atom(S, i):
            def add_atom(current):
                phase = jnp.exp(-2j * jnp.pi * (G_crys_flat @ tau_padded[i]))
                return current + phase
            return jax.lax.cond(i < natoms, add_atom, lambda current: current, S), None

        # Guard the expensive phase, preserving scan's reverse-mode support; backwards the
        # phases are made again instead of being kept for all atoms.
        S_sp, _ = jax.lax.scan(_one_atom, jnp.zeros(N, jnp.complex128),
                             jnp.arange(max_atoms), unroll=1)
        return None, S_sp

    _, S_all = jax.lax.scan(_one_species, None,
                             (species_tau, species_natoms), unroll=1)
    return S_all   # (n_species, N)


# ---------------------------------------------------------------------------
# Primitive 2: accumulate form-factors × structure-factors via lax.scan
# ---------------------------------------------------------------------------

def _interp_uniform_cubic_1d(
    q: jax.Array,
    q0: float,
    dq: float,
    table: jax.Array,
) -> jax.Array:
    """4-point cubic Lagrange interpolation on a uniform q-grid (linear if n_q < 4).

    Matches ``psp.vnl_ops._cubic_stencil`` with zero exterior outside ``[q0, q_max]``.
    """
    n_q = int(table.shape[-1])
    if n_q < 4:
        return interp_uniform_jax(q, q0, dq, table)
    q_max = q0 + dq * (n_q - 1)
    x = (q - q0) / dq
    i0 = jnp.clip(jnp.floor(x).astype(jnp.int32) - 1, 0, n_q - 4)
    u = jnp.clip(x - i0.astype(x.dtype), 0.0, 3.0)
    um1 = 1.0 - u
    um2 = 2.0 - u
    um3 = 3.0 - u
    w0 = (um1 * um2 * um3) / 6.0
    w1 = (u * um2 * um3) / 2.0
    w2 = (-u * um1 * um3) / 2.0
    w3 = (u * um1 * um2) / 6.0
    val = (
        w0 * jnp.take(table, i0, axis=-1)
        + w1 * jnp.take(table, i0 + 1, axis=-1)
        + w2 * jnp.take(table, i0 + 2, axis=-1)
        + w3 * jnp.take(table, i0 + 3, axis=-1)
    )
    mask = (q >= q0) & (q <= q_max)
    return jnp.where(mask, val, 0.0)


@jax.jit
def accumulate_species_on_G(
    tables: jax.Array,
    prefactors: jax.Array,
    S_species: jax.Array,
    G_norm_flat: jax.Array,
    q0: float,
    dq: float,
) -> jax.Array:
    """Σ_s pf_s · interp_cubic(table_s, |G|) · S_s(G), accumulated via lax.scan.

    Parameters
    ----------
    tables : (n_species, n_q) — Hankel-transform tables on uniform q-grid
    prefactors : (n_species,) real — per-species scaling (e.g. 4π/Ω)
    S_species : (n_species, N) complex — species structure factors
    G_norm_flat : (N,) — |G| on FFT grid
    q0, dq : table grid origin and spacing

    Returns
    -------
    total_G : (N,) complex128
    """
    def _one(total, inputs):
        table, pf, S = inputs
        f_G = _interp_uniform_cubic_1d(G_norm_flat, q0, dq, table)
        return total + pf * f_G * S, None

    total, _ = jax.lax.scan(
        _one,
        jnp.zeros(G_norm_flat.shape[0], dtype=jnp.complex128),
        (tables, prefactors, S_species),
        unroll=1,
    )
    return total


# ---------------------------------------------------------------------------
# G-grid setup (host-side, called once)
# ---------------------------------------------------------------------------

def build_fft_G_data(fft_grid, bvec, blat):
    """Compute |G| and integer Miller indices on the FFT grid.

    Returns
    -------
    G_crys_flat : (N, 3) int — Miller indices, row-major flattened
    G_norm_flat : (N,) float64 — |G| in Cartesian (bohr⁻¹)
    """
    nx, ny, nz = int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2])
    gx = np.fft.fftfreq(nx, d=1.0 / nx).astype(int)
    gy = np.fft.fftfreq(ny, d=1.0 / ny).astype(int)
    gz = np.fft.fftfreq(nz, d=1.0 / nz).astype(int)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    G_crys_flat = np.stack([Gx.ravel(), Gy.ravel(), Gz.ravel()], axis=-1).astype(np.float64)

    B = float(blat) * np.asarray(bvec, dtype=np.float64)             # (3,3) rows = b_i
    G_cart_flat = G_crys_flat @ B                                     # (N, 3)
    G_norm_flat = np.sqrt(np.sum(G_cart_flat ** 2, axis=-1))          # (N,)
    return G_crys_flat, G_norm_flat


def _ionic_inputs(wfn, pseudos: dict, fft_grid, *, truncation_2d: bool, n_q: int | None) -> tuple:
    """``(arrays, static sizes, atoms with a core density)`` of :func:`_ionic_gspace_jit`."""
    from psp.species import extract_species, build_atom_species_map
    from psp.radial_tables import build_all_tables, alpha_z

    nx, ny, nz = int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2])
    N = nx * ny * nz
    vol = float(wfn.cell_volume)
    bvec = np.asarray(wfn.bvec, dtype=np.float64)
    blat = float(wfn.blat)

    # ── G-grid ──
    G_crys_flat, G_norm_flat = build_fft_G_data(fft_grid, bvec, blat)
    # Pad q_max by 1% (matching vnl_ops.build_vnl_setup) so |G| == max|G|
    # never misses the upper boundary by 1 ULP and keeps a centered cubic stencil.
    q_max = max(float(np.max(G_norm_flat)) * 1.01, float(np.max(G_norm_flat)) + 1.0e-2)

    if n_q is None:
        # 4-point cubic Lagrange at dq ≈ 5e-3 bohr⁻¹ (matching build_vnl_setup).
        n_q = max(400, int(np.ceil(q_max / 5.0e-3)) + 1)

    # ── Species data + radial tables (all CPU, one pass) ──
    # projectors=False: this lane consumes ONLY the l=0 rows (vloc +
    # nlcc); the projector/deriv rows belong to build_vnl_setup's own
    # build_all_tables call and at this n_q would cost ~8.3 s/species-set
    # of discarded work (measured 2026-08-28).
    species_list = extract_species(pseudos)
    tables = build_all_tables(species_list, q_max, n_q, projectors=False)
    species_natoms, species_tau, max_atoms = build_atom_species_map(wfn, species_list)
    q0, dq = 0.0, tables["dq"]

    # Alpha-Z: keep tables["vloc"][:, 0] smooth for 4-point cubic interpolation
    # at small |G| > 0, and apply the QE-compatible G=0 alpha-Z value explicitly
    # at G = 0 inside _ionic_gspace_jit.
    vloc_q0_np = tables["vloc"][:, 0].copy()
    if not truncation_2d:
        for i, sp in enumerate(species_list):
            az = alpha_z(sp, vol)
            vloc_q0_np[i] = az * vol / (4.0 * np.pi)

    # ── Ship to GPU and run the full G-space build inside ONE jit ──
    sqrtN = float(np.sqrt(float(N)))
    nlcc_pf_np = np.where(tables["has_nlcc"], 4.0 * np.pi / vol, 0.0)
    vloc_pf_np = np.where(tables["has_vloc"], sqrtN * 4.0 * np.pi / vol, 0.0)
    z_vals_np = np.asarray([sp.z_valence for sp in species_list], dtype=np.float64)
    B_cart = blat * bvec

    arrays = (
        jnp.asarray(G_crys_flat, dtype=jnp.float64),
        jnp.asarray(G_norm_flat, dtype=jnp.float64),
        jnp.asarray(species_tau, dtype=jnp.float64),
        jnp.asarray(species_natoms, dtype=jnp.int32),
        jnp.asarray(tables["nlcc"], dtype=jnp.float64),
        jnp.asarray(tables["vloc"], dtype=jnp.float64),
        jnp.asarray(vloc_q0_np, dtype=jnp.float64),
        jnp.asarray(nlcc_pf_np, dtype=jnp.float64),
        jnp.asarray(vloc_pf_np, dtype=jnp.float64),
        jnp.asarray(z_vals_np, dtype=jnp.float64),
        jnp.asarray(B_cart, dtype=jnp.float64),
        jnp.asarray(float(q0), dtype=jnp.float64),
        jnp.asarray(float(dq), dtype=jnp.float64),
        jnp.asarray(float(vol), dtype=jnp.float64),
        jnp.asarray(sqrtN, dtype=jnp.float64),
        jnp.asarray(float(N), dtype=jnp.float64),
    )
    return (arrays, dict(max_atoms=int(max_atoms), nx=nx, ny=ny, nz=nz,
                         truncation_2d=bool(truncation_2d)),
            int(np.sum(species_natoms[tables["has_nlcc"]])))


def ionic_gradient(wfn, pseudos: dict, fft_grid, potential_bar, core_bar, *,
                   truncation_2d: bool = False, n_q: int | None = None) -> np.ndarray:
    """``dE/dR`` ``(n_at, 3)`` in WFN atom order, per bohr, from the ionic potential on the grid.

    ``dE = sum_r potential_bar dV_loc + core_bar drho_core`` with plain sums over the grid points.
    """
    from psp.species import extract_species
    args, sizes, _ = _ionic_inputs(wfn, pseudos, fft_grid, truncation_2d=truncation_2d, n_q=n_q)

    def pairing(tau):
        v, core, _ = _ionic_gspace_jit(*args[:2], tau, *args[3:], **sizes, need_core=True)
        return jnp.sum(v * potential_bar) + jnp.sum(core * core_bar)
    crystal = np.asarray(jax.grad(pairing)(args[2]))
    z_to_species = {int(sp.z_atomic): i for i, sp in enumerate(extract_species(pseudos))}
    out, seen = np.zeros((len(wfn.atom_types), 3)), {}
    for a, z in enumerate(np.asarray(wfn.atom_types, int)):
        species = z_to_species.get(int(z))
        if species is not None:
            seen[species] = seen.get(species, -1) + 1
            out[a] = crystal[species, seen[species]]
    # tau = R @ inv(lattice), and the reciprocal vectors are 2 pi inv(lattice)^T.
    return out @ (float(wfn.blat) * np.asarray(wfn.bvec, float)) / (2.0 * np.pi)


# ---------------------------------------------------------------------------
# High-level builder: V_loc(r) and ρ_core(r) in one pass
# ---------------------------------------------------------------------------

def build_ionic_and_core(
    wfn,
    pseudos: dict,
    fft_grid,
    *,
    truncation_2d: bool = False,
    n_q: int | None = None,
    need_core: bool = True,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Build V_loc(r) and optionally ρ_core(r) from pseudopotentials on the FFT grid.

    Returns ``(V_loc_r, rho_core_r, rho_core_G_scaled)`` (with the last two
    ``None`` when ``need_core=False``, skipping NLCC accumulation, its 3D IFFT,
    and the ``float(jnp.sum(rho_core_r))`` host sync).

    n_q : int, optional — radial-table node count.  ``None`` (default)
        scales it with ``q_max`` for 4-point cubic Lagrange interpolation at
        ecut-independent spacing ``dq ≈ 5e-3 bohr⁻¹`` (floor 400 nodes,
        matching ``psp.vnl_ops.build_vnl_setup``), achieving ``<= 1e-12``
        accuracy while shrinking the Hankel-table HBM footprint by ~10x.
        Pass an explicit ``n_q`` to override.
    """
    args, sizes, n_nlcc_atoms = _ionic_inputs(
        wfn, pseudos, fft_grid, truncation_2d=truncation_2d, n_q=n_q)
    V_loc_r, rho_core_r, rho_core_G_scaled = _ionic_gspace_jit(
        *args, **sizes, need_core=bool(need_core))

    if need_core:
        vol, N = float(wfn.cell_volume), int(np.prod(fft_grid))
        log.info(f"  Core density integral: {float(jnp.sum(rho_core_r)) * vol / N:.4f} e "
                 f"(from NLCC, {n_nlcc_atoms} atoms)")

    return V_loc_r, rho_core_r, rho_core_G_scaled


@functools.partial(jax.jit,
    static_argnames=('max_atoms', 'nx', 'ny', 'nz', 'truncation_2d', 'need_core'))
def _ionic_gspace_jit(
    G_crys, G_norm, species_tau, species_natoms,
    tables_nlcc, tables_vloc, vloc_q0, nlcc_pf, vloc_pf, z_vals,
    B_cart, q0, dq, vol, sqrtN, N,
    *, max_atoms, nx, ny, nz, truncation_2d, need_core,
):
    """One-shot G-space ionic + optional NLCC build: structure factors → species
    accumulations → V_loc long-range Coulomb tail (with optional 2-D truncation)
    → real-space output via ortho FFT(s).  Single XLA compile."""
    S_species = species_structure_factors(
        species_tau, species_natoms, G_crys, max_atoms)

    # NLCC core density (skipped when need_core=False)
    if need_core:
        rho_core_G_flat = accumulate_species_on_G(
            tables_nlcc, nlcc_pf, S_species, G_norm, q0, dq)
        rho_core_G = rho_core_G_flat.reshape(nx, ny, nz)
        rho_core_r = jnp.real(local_ifftn3(rho_core_G)) * N
        rho_core_G_scaled = rho_core_G * N
    else:
        rho_core_r = None
        rho_core_G_scaled = None

    # V_loc short-range (smooth cubic table + exact G=0 alpha-Z value)
    Vloc_sr_G_flat = accumulate_species_on_G(
        tables_vloc, vloc_pf, S_species, G_norm, q0, dq)
    vloc_sr_g0 = jnp.sum(vloc_pf * vloc_q0 * S_species[:, 0])
    Vloc_sr_G_flat = Vloc_sr_G_flat.at[0].set(vloc_sr_g0)

    # V_loc long-range Coulomb tail
    G2_flat = G_norm ** 2
    G2_safe = jnp.where(G2_flat == 0.0, 1.0, G2_flat)
    rho_ion_G = -jnp.sum(z_vals[:, None] * S_species, axis=0)
    Vloc_lr_G_flat = (sqrtN * 4.0 * jnp.pi * 2.0 / vol) * (
        rho_ion_G / G2_safe * jnp.exp(-0.25 * G2_flat))

    if truncation_2d:
        G_cart_flat = G_crys @ B_cart
        Gxy = jnp.sqrt(G_cart_flat[:, 0] ** 2 + G_cart_flat[:, 1] ** 2)
        lz = jnp.pi / B_cart[2, 2]
        cutoff = 1.0 - jnp.exp(-Gxy * lz) * jnp.cos(G_cart_flat[:, 2] * lz)
        Vloc_lr_G_flat = Vloc_lr_G_flat * jnp.where(G2_flat == 0.0, 0.0, cutoff)

    Vloc_lr_G_flat = Vloc_lr_G_flat.at[0].set(0.0)
    V_tot_G = (Vloc_sr_G_flat + Vloc_lr_G_flat).reshape(nx, ny, nz)
    V_loc_r = jnp.real(local_ifftn3(V_tot_G, norm="ortho"))

    return V_loc_r, rho_core_r, rho_core_G_scaled


__all__ = [
    "accumulate_species_on_G",
    "build_fft_G_data",
    "build_ionic_and_core",
    "ionic_gradient",
    "species_structure_factors",
]
