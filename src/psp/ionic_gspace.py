"""psp/ionic_gspace.py — Unified G-space setup for ionic potentials and core charge.

Provides jittable primitives that are lax.scan-composable:

1. species_structure_factor  — S_s(G) = Σ_{a∈s} e^{-2πi G·τ_a}
2. accumulate_species_on_G   — Σ_s pf_s · f_s(|G|) · S_s(G)  via lax.scan

These replace legacy Python loops over atoms/species.  The same cubic
interpolation primitive is reused by vnl_ops for per-k projector evaluation.

QE reference: setlocal.f90 (vloc accumulation), struct_fact.f90 (species
structure factors), set_rhoc.f90 (NLCC), init_us_2.f90 (VNL projectors).
All four use the same tabulate-on-q-grid → interpolate → structure-factor
→ accumulate → IFFT pipeline.
"""
from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from common.fft_helpers import SphereBoxPlan
import numpy as np

from ffi import _services
_services.ensure_on_path()
from vcoul import (
    fft_box_axes,
    fft_box_g2,
    fft_box_g_cart,
    fft_box_miller,
    slab_2d_truncation_factor,
)
from psp.radial.radial_jax import eigts_1d_tables, interp_uniform_cubic_jax
from common.log import get_logger

log = get_logger(__name__)

#: Atom-chunk size for 1D separable ``eigts`` ZGEMM structure factors (keeps peak <= 64 MiB).
_STRUCT_ATOM_CHUNK = 64


def _fft_box_max_q(fft_grid, B_cart: np.ndarray) -> float:
    """Exact ``max |G_cart|`` over the FFT box via its 8 extreme vertices (O(1) time)."""
    bounds = [(-(int(n) // 2), (int(n) - 1) // 2) for n in fft_grid]
    corners = np.array(
        [[gx, gy, gz] for gx in bounds[0] for gy in bounds[1] for gz in bounds[2]],
        dtype=np.float64,
    )
    g_cart = corners @ np.asarray(B_cart, dtype=np.float64)
    return float(np.sqrt(np.max(np.sum(g_cart * g_cart, axis=-1))))


def _species_structure_factors_grid(
    species_tau: jax.Array,
    species_natoms: jax.Array,
    fx: jax.Array,
    fy: jax.Array,
    fz: jax.Array,
    max_atoms: int,
) -> jax.Array:
    """Compute ``S_s(G) = sum_{a in s} exp(-2pi i G.tau_a)`` via 1D separable ``eigts`` ZGEMM.

    Memory is strictly bounded by chunking atoms in blocks of :data:`_STRUCT_ATOM_CHUNK`
    (never materializes ``(max_atoms, nx, ny, nz)``).  Returns ``(n_species, nx * ny * nz)``.
    """
    nx, ny, nz = int(fx.shape[0]), int(fy.shape[0]), int(fz.shape[0])
    n_tot = nx * ny * nz
    if max_atoms == 0:
        return jnp.zeros((species_tau.shape[0], n_tot), dtype=jnp.complex128)

    chunk = min(max_atoms, _STRUCT_ATOM_CHUNK)
    n_chunks = -(-max_atoms // chunk)
    padded_atoms = n_chunks * chunk
    pad = padded_atoms - max_atoms

    def _one_species_body(tau_padded, natoms):
        if pad > 0:
            tau_p = jnp.pad(tau_padded, ((0, pad), (0, 0)))
        else:
            tau_p = tau_padded
        idx = jnp.arange(padded_atoms, dtype=jnp.int32)
        mask = idx < natoms
        tau_c = tau_p.reshape(n_chunks, chunk, 3)
        mask_c = mask.reshape(n_chunks, chunk)

        def _acc_chunk(s_acc, ch):
            t_ch, m_ch = ch                                             # (chunk, 3), (chunk,)
            ex, ey, ez = eigts_1d_tables(t_ch, (fx, fy, fz), xp=jnp)
            ex = jnp.where(m_ch[:, None], ex, 0.0)
            exy = (ex[:, :, None] * ey[:, None, :]).reshape(chunk, nx * ny)
            # (nx * ny, chunk) @ (chunk, nz) -> (nx * ny, nz) via single ZGEMM.
            return s_acc + jnp.matmul(exy.T, ez).reshape(n_tot), None

        if n_chunks == 1:
            s_sp, _ = _acc_chunk(jnp.zeros(n_tot, dtype=jnp.complex128), (tau_c[0], mask_c[0]))
        else:
            s_sp, _ = jax.lax.scan(
                _acc_chunk, jnp.zeros(n_tot, dtype=jnp.complex128), (tau_c, mask_c), unroll=1)
        return s_sp

    if int(species_tau.shape[0]) == 1:
        return _one_species_body(species_tau[0], species_natoms[0])[None, :]

    _, s_all = jax.lax.scan(
        lambda _, inputs: (None, _one_species_body(*inputs)),
        None, (species_tau, species_natoms), unroll=1)
    return s_all                                                        # (n_species, N)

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

        def _one_atom(S, i):
            def add_atom(current):
                phase = jnp.exp(-2j * jnp.pi * (G_crys_flat @ tau_padded[i]))
                return current + phase
            return jax.lax.cond(i < natoms, add_atom, lambda current: current, S), None

        # Guard the expensive phase, preserving scan's reverse-mode support.
        S_sp, _ = jax.lax.scan(_one_atom, jnp.zeros(N, jnp.complex128),
                             jnp.arange(max_atoms), unroll=1)
        return None, S_sp

    _, S_all = jax.lax.scan(_one_species, None,
                             (species_tau, species_natoms), unroll=1)
    return S_all   # (n_species, N)


# ---------------------------------------------------------------------------
# Primitive 2: accumulate form-factors × structure-factors via lax.scan
# ---------------------------------------------------------------------------

# Backward-compatible alias for tests importing the former private helper.
_interp_uniform_cubic_1d = interp_uniform_cubic_jax


def _accumulate_species_on_G_impl(
    tables: jax.Array,
    prefactors: jax.Array,
    S_species: jax.Array,
    G_norm_flat: jax.Array,
    q0: float,
    dq: float,
) -> jax.Array:
    """Unwrapped ``Σ_s pf_s · interp_cubic(table_s, |G|) · S_s(G)`` (scan-free for 1 species)."""
    if int(tables.shape[0]) == 1:
        f_G = interp_uniform_cubic_jax(G_norm_flat, q0, dq, tables[0])
        return prefactors[0] * f_G * S_species[0]

    def _one(total, inputs):
        table, pf, S = inputs
        f_G = interp_uniform_cubic_jax(G_norm_flat, q0, dq, table)
        return total + pf * f_G * S, None

    total, _ = jax.lax.scan(
        _one,
        jnp.zeros(G_norm_flat.shape[0], dtype=jnp.complex128),
        (tables, prefactors, S_species),
        unroll=1,
    )
    return total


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
    return _accumulate_species_on_G_impl(tables, prefactors, S_species, G_norm_flat, q0, dq)


# ---------------------------------------------------------------------------
# G-grid setup (host-side, called once)
# ---------------------------------------------------------------------------

def build_fft_G_data(fft_grid, bvec, blat):
    """Compute |G| and integer Miller indices on the FFT grid.

    Returns
    -------
    G_crys_flat : (N, 3) float64 — Miller indices, row-major flattened
    G_norm_flat : (N,) float64 — |G| in Cartesian (bohr⁻¹)
    """
    B = float(blat) * np.asarray(bvec, dtype=np.float64)                # (3, 3) rows = b_i
    G_crys_flat, _ = fft_box_miller(fft_grid)
    G_norm_flat = np.sqrt(fft_box_g2(fft_grid, bvec=B, device=False)).ravel()
    return G_crys_flat, G_norm_flat


# ---------------------------------------------------------------------------
# High-level builder: V_loc(r) and ρ_core(r) in one pass
# ---------------------------------------------------------------------------

def _prepare_ionic_inputs(
    mf,
    species_list,
    fft_grid,
    *,
    truncation_2d: bool,
    need_core: bool,
    n_q: int | None = None,
) -> dict | None:
    """Shared host preparation for fused ionic + optional NLCC builds.

    Used by both :func:`build_ionic_and_core` and
    :func:`psp.scf_potential.build_dft_potentials` so both paths share ONE
    species filtering, q-grid sizing, radial packing, ``alpha_z`` G=0 value,
    and ``has_vloc``/``has_nlcc`` prefactor guard.

    Returns ``None`` when no species has atoms in the cell (empty-atom cell).
    """
    from psp.species import build_atom_species_map
    from psp.radial_tables import _pack_l0_vloc_radial_arrays, alpha_z

    nx, ny, nz = int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2])
    N = nx * ny * nz
    vol = float(mf.cell_volume)
    B_cart = float(mf.blat) * np.asarray(mf.bvec, dtype=np.float64)

    all_natoms, all_tau, _ = build_atom_species_map(mf, species_list)
    live_idx = [i for i in range(len(species_list)) if int(all_natoms[i]) > 0]
    if not live_idx:
        return None

    live_species = [species_list[i] for i in live_idx]
    species_natoms = all_natoms[live_idx]
    max_atoms = int(np.max(species_natoms))
    species_tau = all_tau[live_idx, :max_atoms]

    # Exact max |G| from the 8 FFT-box corners (0.01 ms, zero CPU meshgrid).
    max_g = _fft_box_max_q((nx, ny, nz), B_cart)
    q_max = max(max_g * 1.01, max_g + 1.0e-2)
    if n_q is None:
        # 4-point cubic Lagrange at dq ≈ 5e-3 bohr⁻¹ (matching build_vnl_setup).
        n_q = max(400, int(np.ceil(q_max / 5.0e-3)) + 1)
    q_np = np.linspace(0.0, max(q_max, 1.0e-8), int(n_q))
    dq = float(q_np[1] - q_np[0]) if int(n_q) > 1 else 1.0

    (r_pad, vloc_r_pad, rho_c_pad, w0_pad,
     z_e2, has_vloc_live, has_nlcc_live) = _pack_l0_vloc_radial_arrays(
        live_species, include_nlcc=bool(need_core))
    compute_core = bool(need_core and np.any(has_nlcc_live))

    # Alpha-Z: keep tables_vloc[:, 0] smooth for 4-point cubic interpolation
    # at small |G| > 0, and apply the QE-compatible G=0 alpha-Z value explicitly
    # at G = 0 inside _ionic_gspace_impl.
    if truncation_2d:
        vloc_q0_np = np.zeros(len(live_species), dtype=np.float64)
    else:
        try:
            vloc_q0_np = np.asarray(
                [alpha_z(sp, vol) * vol / (4.0 * np.pi) if hv else 0.0
                 for sp, hv in zip(live_species, has_vloc_live)],
                dtype=np.float64,
            )
        except Exception as exc:
            raise RuntimeError(f"GATE vloc_alphaz_failed: {exc}") from exc

    sqrtN = math.sqrt(float(N))
    species_meta = np.stack([
        np.where(has_nlcc_live, 4.0 * np.pi / vol, 0.0),
        np.where(has_vloc_live, sqrtN * 4.0 * np.pi / vol, 0.0),
        np.asarray([sp.z_valence for sp in live_species], dtype=np.float64),
    ], axis=0)
    scalars = np.asarray((dq, vol), dtype=np.float64)

    return dict(
        r_pad=jnp.asarray(r_pad, dtype=jnp.float64),
        vloc_r_pad=jnp.asarray(vloc_r_pad, dtype=jnp.float64),
        rho_c_pad=jnp.asarray(rho_c_pad, dtype=jnp.float64),
        w0_pad=jnp.asarray(w0_pad, dtype=jnp.float64),
        z_e2=jnp.asarray(z_e2, dtype=jnp.float64),
        q_grid=jnp.asarray(q_np, dtype=jnp.float64),
        species_tau=jnp.asarray(species_tau, dtype=jnp.float64),
        species_natoms=jnp.asarray(species_natoms, dtype=jnp.int32),
        vloc_q0=jnp.asarray(vloc_q0_np, dtype=jnp.float64),
        species_meta=jnp.asarray(species_meta, dtype=jnp.float64),
        B_cart=jnp.asarray(B_cart, dtype=jnp.float64),
        scalars=jnp.asarray(scalars, dtype=jnp.float64),
        max_atoms=max_atoms,
        nx=nx, ny=ny, nz=nz,
        vol=vol,
        compute_core=compute_core,
        has_nlcc_live=has_nlcc_live,
        has_vloc_live=has_vloc_live,
        species_natoms_np=species_natoms,
    )


def build_ionic_and_core(
    wfn,
    pseudos: dict,
    fft_grid,
    *,
    truncation_2d: bool = False,
    n_q: int | None = None,
    need_core: bool = True,
    species_list=None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Build V_loc(r) and optionally ρ_core(r) from pseudopotentials on the FFT grid.

    Runs a single fused JIT combining ``_l0_vloc_hankel_impl`` and
    ``_ionic_gspace_impl``.  Returns ``(V_loc_r, rho_core_r, rho_core_G_scaled)``
    (with the last two ``None`` when ``need_core=False``, skipping NLCC
    accumulation, its 3D IFFT, and the ``float(jnp.sum(rho_core_r))`` host
    sync).  When ``need_core=True`` but no live species carries NLCC, returns
    exact zero arrays without running the NLCC FFT or a blocking host sync.

    Parameters
    ----------
    n_q : int, optional — radial-table node count.  ``None`` (default)
        scales it with ``q_max`` for 4-point cubic Lagrange interpolation at
        ecut-independent spacing ``dq ≈ 5e-3 bohr⁻¹`` (floor 400 nodes,
        matching ``psp.vnl_ops.build_vnl_setup``), achieving ``<= 1e-12``
        accuracy while shrinking the Hankel-table HBM footprint by ~10x.
        Pass an explicit ``n_q`` to override.
    species_list : list[SpeciesData], optional — pre-extracted species list
        from ``psp.species.extract_species(pseudos)`` to avoid re-extraction.
    """
    from psp.species import extract_species

    nx, ny, nz = int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2])
    N = nx * ny * nz
    all_species = extract_species(pseudos) if species_list is None else list(species_list)
    prep = _prepare_ionic_inputs(
        wfn, all_species, (nx, ny, nz),
        truncation_2d=bool(truncation_2d), need_core=bool(need_core), n_q=n_q,
    )
    if prep is None:
        zero_r = jnp.zeros((nx, ny, nz), dtype=jnp.float64)
        if not need_core:
            return zero_r, None, None
        return zero_r, zero_r, jnp.zeros((nx, ny, nz), dtype=jnp.complex128)

    compute_core = prep["compute_core"]
    V_loc_r, rho_core_r, rho_core_G_scaled = _ionic_gspace_jit(
        prep["r_pad"], prep["vloc_r_pad"], prep["rho_c_pad"],
        prep["w0_pad"], prep["z_e2"], prep["q_grid"],
        prep["species_tau"], prep["species_natoms"],
        prep["vloc_q0"], prep["species_meta"],
        prep["B_cart"], prep["scalars"],
        max_atoms=prep["max_atoms"],
        nx=nx, ny=ny, nz=nz,
        truncation_2d=bool(truncation_2d),
        compute_core=compute_core,
    )

    if need_core:
        if compute_core:
            n_nlcc_atoms = int(np.sum(prep["species_natoms_np"][prep["has_nlcc_live"]]))
            log.info(
                f"  Core density integral: {float(jnp.sum(rho_core_r)) * prep['vol'] / N:.4f} e "
                f"(from NLCC, {n_nlcc_atoms} atoms)")
        else:
            rho_core_r = jnp.zeros((nx, ny, nz), dtype=jnp.float64)
            rho_core_G_scaled = jnp.zeros((nx, ny, nz), dtype=jnp.complex128)
            log.info("  Core density integral: 0.0000 e (from NLCC, 0 atoms)")

    return V_loc_r, rho_core_r, rho_core_G_scaled


def _ionic_from_radial_impl(
    r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
    species_tau, species_natoms, vloc_q0_in, species_meta,
    B_cart, scalars,
    *, max_atoms, nx, ny, nz, truncation_2d, compute_core,
    G_cart_last=None,
):
    """Unwrapped fused l=0 Hankel + ionic G-space build shared by ``build_ionic_and_core``
    and ``psp.scf_potential.build_dft_potentials``."""
    from psp.radial_tables import _l0_vloc_hankel_impl

    tables_vloc, tables_nlcc = _l0_vloc_hankel_impl(
        r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
        compute_core=compute_core,
    )
    vloc_q0 = tables_vloc[:, 0] if truncation_2d else vloc_q0_in
    return _ionic_gspace_impl(
        species_tau, species_natoms,
        tables_nlcc, tables_vloc, vloc_q0, species_meta,
        B_cart, scalars,
        max_atoms=max_atoms, nx=nx, ny=ny, nz=nz,
        truncation_2d=truncation_2d, compute_core=compute_core,
        G_cart_last=G_cart_last,
    )


def _ionic_gspace_impl(
    species_tau, species_natoms,
    tables_nlcc, tables_vloc, vloc_q0, species_meta,
    B_cart, scalars,
    *, max_atoms, nx, ny, nz, truncation_2d, compute_core,
    G_cart_last=None,
):
    """Unwrapped G-space ionic + optional NLCC build shared by ``_ionic_gspace_jit`` and
    the fused ``build_dft_potentials`` JIT.

    Returns ``(V_loc_r, rho_core_r, rho_core_G_scaled, geom_tuple)`` where
    ``geom_tuple = (G_cart_last, G2_safe_3d, zero_mask_3d, f2d_3d)`` can be reused
    directly by :func:`psp.dft_operators._compute_V_H_and_V_xc_impl`.
    """
    nlcc_pf = species_meta[0]
    vloc_pf = species_meta[1]
    z_vals = species_meta[2]
    dq = scalars[0]
    vol = scalars[1]
    N_f = float(nx * ny * nz)
    sqrtN = math.sqrt(N_f)

    full = SphereBoxPlan.full((nx, ny, nz))
    fx, fy, fz = fft_box_axes((nx, ny, nz), xp=jnp)
    if G_cart_last is not None:
        G2_3d = jnp.sum(G_cart_last * G_cart_last, axis=-1)
    elif truncation_2d:
        G_cart_last = fft_box_g_cart((nx, ny, nz), B_cart, device=True, layout="channels_last")
        G2_3d = jnp.sum(G_cart_last * G_cart_last, axis=-1)
    else:
        G2_3d = fft_box_g2((nx, ny, nz), bvec=B_cart, device=True)
    G2_flat = G2_3d.reshape(-1)
    G_norm = jnp.sqrt(G2_flat)

    S_species = _species_structure_factors_grid(
        species_tau, species_natoms, fx, fy, fz, max_atoms)

    # NLCC core density (skipped when compute_core=False)
    if compute_core:
        rho_core_G_flat = _accumulate_species_on_G_impl(
            tables_nlcc, nlcc_pf, S_species, G_norm, 0.0, dq)
        rho_core_G = rho_core_G_flat.reshape(nx, ny, nz)
        rho_core_r = jnp.real(full.compact_to_rbox(rho_core_G, norm="forward"))
        rho_core_G_scaled = rho_core_G * N_f
    else:
        rho_core_r = None
        rho_core_G_scaled = None

    # V_loc short-range (smooth cubic table + exact G=0 alpha-Z value)
    Vloc_sr_G_flat = _accumulate_species_on_G_impl(
        tables_vloc, vloc_pf, S_species, G_norm, 0.0, dq)
    vloc_sr_g0 = jnp.sum(vloc_pf * vloc_q0 * S_species[:, 0])

    # V_loc long-range Coulomb tail (scatter-free G=0 assignment via G2 == 0 mask)
    g0_mask = G2_flat == 0.0
    G2_safe = jnp.where(g0_mask, 1.0, G2_flat)
    rho_ion_G = -jnp.sum(z_vals[:, None] * S_species, axis=0)
    Vloc_lr_G_flat = (sqrtN * 4.0 * jnp.pi * 2.0 / vol) * (
        rho_ion_G / G2_safe * jnp.exp(-0.25 * G2_flat))

    f2d_3d = None
    if truncation_2d:
        G_flat = G_cart_last.reshape(-1, 3)
        Gxy = jnp.sqrt(G_flat[:, 0] ** 2 + G_flat[:, 1] ** 2)
        lz = jnp.pi / B_cart[2, 2]
        cutoff = slab_2d_truncation_factor(Gxy, G_flat[:, 2], lz)
        Vloc_lr_G_flat = Vloc_lr_G_flat * jnp.where(g0_mask, 0.0, cutoff)
        f2d_3d = cutoff.reshape(nx, ny, nz)

    V_tot_G = jnp.where(g0_mask, vloc_sr_g0, Vloc_sr_G_flat + Vloc_lr_G_flat).reshape(nx, ny, nz)
    V_loc_r = jnp.real(full.compact_to_rbox(V_tot_G, norm="ortho"))
    geom = (G_cart_last, G2_safe.reshape(nx, ny, nz), g0_mask.reshape(nx, ny, nz), f2d_3d)
    return V_loc_r, rho_core_r, rho_core_G_scaled, geom


@functools.partial(jax.jit,
    static_argnames=('max_atoms', 'nx', 'ny', 'nz', 'truncation_2d', 'compute_core'))
def _ionic_gspace_jit(
    r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
    species_tau, species_natoms, vloc_q0_in, species_meta,
    B_cart, scalars,
    *, max_atoms, nx, ny, nz, truncation_2d, compute_core,
):
    """One-shot GPU l=0 Hankel + ionic + optional NLCC build: fused radial Hankel
    tables → 1D G_cart → separable eigts structure factors → species accumulations
    → V_loc long-range Coulomb tail (with optional 2-D truncation) → real-space
    output via SphereBoxPlan.  Single XLA compile."""
    V_loc_r, rho_core_r, rho_core_G_scaled, _ = _ionic_from_radial_impl(
        r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
        species_tau, species_natoms, vloc_q0_in, species_meta,
        B_cart, scalars,
        max_atoms=max_atoms, nx=nx, ny=ny, nz=nz,
        truncation_2d=truncation_2d, compute_core=compute_core,
    )
    return V_loc_r, rho_core_r, rho_core_G_scaled


@functools.lru_cache(maxsize=4)
def _ionic_gradient_program(
    max_atoms: int, nx: int, ny: int, nz: int, truncation_2d: bool, compute_core: bool,
):
    """Cached jitted reverse-mode gradient of ``_ionic_from_radial_impl`` w.r.t. ``species_tau``."""
    def _energy(
        species_tau, r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
        species_natoms, vloc_q0, species_meta, B_cart, scalars, v_bar, core_bar,
    ):
        v, core, _, _ = _ionic_from_radial_impl(
            r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
            species_tau, species_natoms, vloc_q0, species_meta,
            B_cart, scalars,
            max_atoms=max_atoms, nx=nx, ny=ny, nz=nz,
            truncation_2d=truncation_2d, compute_core=compute_core,
        )
        return jnp.sum(v * v_bar) + (jnp.sum(core * core_bar) if compute_core else 0.0)

    return jax.jit(jax.grad(_energy, argnums=0))


def ionic_gradient(mf, species_list, fft_grid, v_bar, core_bar, *, truncation_2d: bool = False) -> np.ndarray:
    """``dE/dR`` ``(n_at, 3)`` per bohr, atoms as in ``mf``, of the potential and core charge built above.

    ``dE = sum_r v_bar dV_loc + core_bar drho_core`` with plain sums over the grid points: the reverse-mode
    derivative of :func:`_ionic_gspace_jit` in the positions, one pass for all atoms.
    """
    nx, ny, nz = (int(n) for n in fft_grid)
    prep = _prepare_ionic_inputs(mf, species_list, (nx, ny, nz), truncation_2d=bool(truncation_2d),
                                 need_core=True)
    if prep is None:
        return np.zeros((len(mf.atom_types), 3))
    compute_core = bool(prep["compute_core"]) and (core_bar is not None)
    grad_fn = _ionic_gradient_program(
        int(prep["max_atoms"]), nx, ny, nz, bool(truncation_2d), compute_core,
    )
    v_bar_arr = jnp.asarray(v_bar, dtype=jnp.float64)
    core_bar_arr = (
        jnp.zeros((), dtype=jnp.float64)
        if core_bar is None else jnp.asarray(core_bar, dtype=jnp.float64)
    )
    crystal = np.asarray(grad_fn(
        prep["species_tau"], prep["r_pad"], prep["vloc_r_pad"], prep["rho_c_pad"],
        prep["w0_pad"], prep["z_e2"], prep["q_grid"], prep["species_natoms"],
        prep["vloc_q0"], prep["species_meta"], prep["B_cart"], prep["scalars"],
        v_bar_arr, core_bar_arr,
    ))
    kinds, out = np.asarray(mf.atom_types, dtype=int), np.zeros((len(mf.atom_types), 3))
    live = [sp for sp in species_list if np.any(kinds == int(sp.z_atomic))]
    for of_species, sp in zip(crystal, live):
        on = np.flatnonzero(kinds == int(sp.z_atomic))
        out[on] = of_species[:len(on)]
    # tau = R @ inv(lattice), and the rows of B are 2 pi inv(lattice)^T.
    return out @ np.asarray(prep["B_cart"]) / (2.0 * np.pi)


__all__ = [
    "accumulate_species_on_G",
    "build_fft_G_data",
    "build_ionic_and_core",
    "ionic_gradient",
    "species_structure_factors",
]
