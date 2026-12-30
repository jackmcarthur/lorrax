"""The mean field behind the band tail: levels, Kohn-Sham Hamiltonian, orbital tables.

Nothing here depends on q.  Both the orbitals of the full k grid
(:mod:`gw.band_tail_orbitals`) and the atoms are split over the ranks: rank ``r`` owns a
contiguous share of the atoms and builds their projectors and kernels.  What the fields
need of an atom, a small basis on its sphere and small matrices, is then given to all.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import timing
from common.log import get_logger, message
from common.units import RYD_TO_EV

from . import band_tail_fields as btf, band_tail_moments as btm
from .band_tail_fields import (
    S2ZetaDeviceTables, S2ZetaGrid, ShardedAtoms,
    build_orbital_sets_g, build_sharded_atoms, choose_plane_blocks,
    is_alias_free_wfn_grid,
)
from .band_tail_orbitals import (
    OrbitalBlocks, ShardedProjectors, load_orbital_blocks, process_world,
    sharded_projectors_from_own,
)
from .wave_rows import pad_leading_to_mesh

log = get_logger(__name__)

#: Occupations below this do not define the edge (smearing tails).
_EDGE_OCCUPATION = 1.0e-3
#: Minimum separation (eV) from the external trial window to the first omitted Sigma band.
_SIGMA_WINDOW_MIN_GAP_EV = 5.0
#: Minimum separation (eV) from the occupied top to the first omitted band.
_EDGE_MIN_EV = 15.0
#: Largest mean ``<H - eps>`` per occupied state the rebuilt Hamiltonian may show, in units of
#: the edge.  The potential is that of the WFN's own k grid, which may be coarser than the one
#: of the SCF run (Si, SCF on 8^3: 0.0005 Ry on 6^3, 0.004 on 4^3, 0.024 on 2^3).  A local
#: potential commutes with the fields; an error of it enters only M_3, relative to the edge.
_HAMILTONIAN_TOL = 0.01
#: Mean ``|<H - eps>|`` per occupied state (Ry) from which on the user is told that the orbitals do not
#: belong to the density behind their energies: GW takes its Hartree potential from the orbitals.
_START_TOL_RY = 2.0e-3
#: Relative weight the per-atom bases of the nonlocal kernels may drop.
_KERNEL_TOL = 1.0e-3
#: External states within this distance of the gap shape the trial functions.
TRIAL_WINDOW_EV = 10.0
#: The projectors are switched off smoothly between this fraction of the density cutoff
#: radius and the cutoff itself.  0.5 is the wavefunction cutoff: the orbitals see the
#: same projectors as in the DFT run, and the fade-out is as wide as it can be, which
#: keeps the projectors short in real space.  Their spheres reach this many wavelengths
#: of the density cutoff beyond the pseudopotential's radius (Si at 25 Ry: 3.6 bohr).  What
#: lies outside breaks the rule that a constant potential does nothing, first in M_3.
_PROJECTOR_TAPER = 0.5
_SPHERE_MARGIN = 8.0 / 3.0
#: Complex grid functions one orbital needs in :func:`gw.band_tail_orbitals._table_program`.
_FUNCTIONS_PER_ORBITAL = 40
#: Inter-atomic normalized projector overlap above which cross-atom V_a V_b terms warrant a warning.
_ATOM_OVERLAP_WARN = 1.0e-2


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Levels:
    """Energies (Ry) and occupations of the full k grid, and the edges of the tail."""

    band_energy: np.ndarray             # (n_k, logical bands)
    energy: np.ndarray                  # (n_k, n): the lowest orbitals the tables need
    occupation: np.ndarray              # (n_k, n), as in the W model and in Sigma
    scf_occupation: np.ndarray          # (n_k, n), as in the DFT run: those of its density
    window: np.ndarray | None           # (n_k, n) weights of the external states
    top_ry: float                       # highest occupied level (f > _EDGE_OCCUPATION)
    edge_ry: float
    n_stored: int
    n_internal: int                     # bands in the sum over G (number_bands_sigma)
    first_ry: float                     # lowest energy from the window to an omitted band

    @property
    def sets(self) -> list:
        return [self.occupation] + ([] if self.window is None else [self.window])


def read_levels(wfns, wfn, meta, *, n_external: int) -> Levels:
    """The occupied levels, plus the first ``n_external`` bands when single states are needed."""
    from ._bank_quadrature import response_weights
    from .degen_average import TOL_DEGENERACY_RY, average_within_degenerate_sets
    from .efermi import band_in_occupation_window
    from .start_levels import dft_energies
    energy, f, _, _, census = response_weights(wfns, meta)
    energy = dft_energies(wfn, energy)
    if int(census["band_start"]) != 0:
        raise ValueError(
            f"GATE w_band_tail_bands: got: first band {census['band_start']}; want: 0; why: "
            "every band left out below would be counted as part of the tail; fix: include all "
            "occupied bands of the WFN.")
    # Gate strictly against logical (non-mesh-padded) WFN bands so carrier padding never bleeds in.
    n_logical = int(energy.shape[1])
    slices = getattr(wfns, "slices", None)
    if slices is not None and getattr(slices, "b4_logical", None) is not None:
        n_logical = min(n_logical, int(slices.b4_logical))
    wfn_nbands = getattr(wfn, "nbands", None)
    if wfn_nbands is not None:
        n_logical = min(n_logical, int(wfn_nbands))
    count = int(census["band_stop"])
    if count < 1 or count > n_logical:
        raise ValueError(
            f"GATE w_band_tail_bands: got: band_stop {count} outside {n_logical} logical WFN "
            f"bands; want: 1 <= band_stop <= {n_logical}; why: mesh-padded carrier bands are not "
            "physical states; fix: lower number_bands or rebuild the WFN.")
    e_phys = np.asarray(energy[:, :n_logical], float)
    f_phys = np.asarray(f[:, :n_logical], float)
    # Include both positive tails and negative Methfessel-Paxton (MP1) smearing lobes above E_F.
    occ_mask = (np.abs(f_phys) > 1.0e-10) | np.asarray(band_in_occupation_window(f_phys), dtype=bool)
    occ_cols = np.flatnonzero(occ_mask.any(axis=0))
    edge_mask = f_phys > _EDGE_OCCUPATION
    if occ_cols.size == 0 or not bool(edge_mask.any()):
        raise ValueError(
            "GATE w_band_tail_bands: got: no occupied bands above the occupation floor; "
            f"want: at least one state with occupation > {_EDGE_OCCUPATION:g}; why: the closure "
            "needs occupied states to define the tail edge; fix: check WFN occupations or set "
            "w_band_tail = false.")
    n_occ = int(occ_cols.max()) + 1
    top = float(e_phys[edge_mask].max())
    kept_top = float(e_phys[occ_mask].max())
    # Bound edge against the highest kept occupied state (including smearing tails & MP1 lobes)
    # while keeping top_ry at the physical Fermi/VBM level (f > 1e-3).
    edge = float(e_phys[:, count - 1].min()) - max(top, kept_top)
    if n_occ >= count or not edge * RYD_TO_EV >= _EDGE_MIN_EV:
        raise ValueError(
            f"GATE w_band_tail_edge: got: {count} stored bands reaching {edge * RYD_TO_EV:.1f} eV "
            f"above the occupied states; want: at least {_EDGE_MIN_EV:g} eV (about 40 eV for 1 % "
            "accuracy); why: the tail is treated as fast; fix: raise number_bands.")
    scf = np.asarray(wfn.physical_density_occupations(k="full_bz"), float)
    n = max(n_occ, int(n_external), scf.shape[1])
    if n > n_logical:
        raise ValueError(
            f"GATE w_band_tail_bands: got: {n_logical} stored bands for {n} bands with "
            "electrons in the DFT run; want: all of them; why: its density fixes the potential; "
            "fix: raise number_bands.")
    # The sum over G may stop at another band than chi0.
    n_internal = int(meta.b_id_4_sigma_user)
    if n_internal < 1 or n_internal > n_logical:
        gate = "sigma_band_tail_edge" if n_external else "w_band_tail_bands"
        raise ValueError(
            f"GATE {gate}: got: number_bands_sigma = {n_internal} outside {n_logical} logical WFN "
            f"bands; want: 1 <= number_bands_sigma <= {n_logical}; why: mesh-padded carrier bands "
            "are not physical states; fix: lower number_bands_sigma or raise WFN bands.")
    sigma_edge_top = float(e_phys[:, n_internal - 1].min()) - top
    window, first = None, sigma_edge_top
    if n_external:
        if not sigma_edge_top * RYD_TO_EV >= _EDGE_MIN_EV:
            raise ValueError(
                f"GATE sigma_band_tail_edge: got: {n_internal} internal bands reaching "
                f"{sigma_edge_top * RYD_TO_EV:.1f} eV above the occupied states; want: at least "
                f"{_EDGE_MIN_EV:g} eV; why: omitted internal-electron bands are treated as fast; "
                "fix: raise number_bands_sigma or set sigma_band_tail = false.")
        # The trial functions of the internal electrons are averages over the states
        # whose Sigma is wanted: those within 10 eV of the gap (or of the Fermi level),
        # closed over degenerate multiplets.
        e, empty = e_phys[:, :n_external], f_phys[:, :n_external] < 0.5
        bottom = float(e[empty].min()) if empty.any() else top
        reach = TRIAL_WINDOW_EV / RYD_TO_EV
        near = (e >= top - reach) & (e <= bottom + reach)
        near = average_within_degenerate_sets(near.astype(np.float64), e, TOL_DEGENERACY_RY) > 0.0
        if not bool(near.any()):
            raise ValueError(
                f"GATE sigma_band_tail_edge: got: 0 external states within {TRIAL_WINDOW_EV:g} eV "
                "of the gap/Fermi level; want: at least one state in the external trial window; "
                "why: averaged trial functions require states near the gap; fix: widen the "
                "external Sigma band window around the gap or set sigma_band_tail = false.")
        sigma_edge_kept = float(e_phys[:, n_internal - 1].min()) - max(top, kept_top)
        far = (e - top > 0.5 * sigma_edge_kept).any(axis=0)
        if far.any():
            log.warning(
                "states with Sigma lie close to the first band left out of the sum over G",
                extra=message(
                    "sigma_band_tail_high_states",
                    found=("bands", f"{int(np.flatnonzero(far)[0]) + 1} to {n_external}, up to "
                           f"{(e.max() - top) * RYD_TO_EV:.0f} eV above the occupied states"),
                    needs=f"at most half the way to that band, {0.5 * sigma_edge_kept * RYD_TO_EV:.0f} eV; "
                          "above, what the omitted bands add is off by tens of meV and more",
                    fix="raise number_bands_sigma, or do not use these bands"))
        window = np.pad(near.astype(float), ((0, 0), (0, n - n_external)))
        window *= e_phys.shape[0] / window.sum()
        first = float(e_phys[:, n_internal - 1].min()) - float(e_phys[:, :n][window > 0.0].max())
        if not first * RYD_TO_EV >= _SIGMA_WINDOW_MIN_GAP_EV:
            raise ValueError(
                f"GATE sigma_band_tail_edge: got: lowest gap from the external trial window to "
                f"band {n_internal} is {first * RYD_TO_EV:.1f} eV; want: at least "
                f"{_SIGMA_WINDOW_MIN_GAP_EV:g} eV; why: the shifted resolvent requires a positive "
                "separation between the external window and omitted bands; fix: raise "
                "number_bands_sigma, narrow the external band window, or set sigma_band_tail = false.")
    return Levels(np.asarray(e_phys, float), np.asarray(e_phys[:, :n], float),
                  np.asarray(f_phys[:, :n], float), np.pad(scf, ((0, 0), (0, n - scf.shape[1]))),
                  window, top, edge, count, n_internal, first)


# ---------------------------------------------------------------------------
# The crystal
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BandTailKStar:
    """IBZ k-star symmetry state for band-tail tables, spheres, and electron closure."""

    sym: object
    wfn_rows: np.ndarray                # (n_k_star,) int32 — rows in wfn.kpoints (IBZ)
    irr_idx_wedge: np.ndarray           # (n_k_full,) int32 — full-BZ k -> star row [0..n_k_star)
    rep_full_k: np.ndarray              # (n_k_star,) int32 — canonical full-BZ k per star row
    star_counts: np.ndarray             # (n_k_star,) float64 — star multiplicity (sum == nk_full)
    nk_full: int
    needs_spatial_sym: bool
    orbits: object = None               # symmetry_maps.WyckoffAtomOrbits | None
    sym_spheres: object = None          # symmetry_maps.SymmetrizedSpheres | None


@lru_cache(maxsize=4)
def _expand_wyckoff_basis_program(mesh):
    """Reconstruct sharded ``(n_at_pad, n_s, r)`` basis from tiny ``(n_reps, n_s, r)`` Wyckoff reps."""
    from jax import shard_map

    def _expand_wyckoff_basis(b_reps, rep_idx_own, perm_own, live_own):
        out = jax.vmap(lambda ri, pm: b_reps[ri, pm, :])(rep_idx_own, perm_own)
        return jnp.where(live_own[:, None, None], out, 0.0)

    return jax.jit(shard_map(
        _expand_wyckoff_basis, mesh=mesh,
        in_specs=(P(), P(("x", "y"),), P(("x", "y"), None), P(("x", "y"),)),
        out_specs=P(("x", "y"), None, None), check_vma=False,
    ))


def _reconstruct_wyckoff_basis_sharded(
    basis_reps_host: np.ndarray, orbits, sym_spheres, *, n_atoms: int, mesh,
) -> jax.Array:
    """Rebuild ``O(N_at/P)`` sharded ``atoms.basis`` directly on device from ``basis_reps_host``."""
    from common.collectives import device_put_process_local

    p_sz, n_at = int(mesh.size), int(n_atoms)
    rep_map = {int(a0): ri for ri, a0 in enumerate(orbits.reps)}
    rep_idx_live = np.array([rep_map[int(orbits.rep_of_atom[a])] for a in range(n_at)], dtype=np.int32)
    op_arr = np.asarray(orbits.op_from_rep[:n_at], dtype=np.int32)
    perm_live = np.asarray(sym_spheres.perm[op_arr, np.arange(n_at)], dtype=np.int32)
    live = np.ones(n_at, dtype=bool)
    sh1, sh2 = NamedSharding(mesh, P(("x", "y"),)), NamedSharding(mesh, P(("x", "y"), None))
    return _expand_wyckoff_basis_program(mesh)(
        device_put_process_local(np.ascontiguousarray(basis_reps_host, dtype=np.float64), NamedSharding(mesh, P())),
        device_put_process_local(pad_leading_to_mesh(rep_idx_live, p_sz, 0), sh1),
        device_put_process_local(pad_leading_to_mesh(perm_live, p_sz, 0), sh2),
        device_put_process_local(pad_leading_to_mesh(live, p_sz, False), sh1),
    )


@lru_cache(maxsize=4)
def _gather_wyckoff_reps_program(mesh):
    """Gather ONLY the ``n_reps`` Wyckoff representative basis rows from sharded ``(n_at_pad, n_s, r)``."""
    from jax import lax, shard_map
    from lxkit import ordered_psum

    def _gather_wyckoff_reps(basis_own, rep_atoms):
        n_own = int(basis_own.shape[0])
        p_y = int(mesh.shape["y"])
        r_idx = lax.axis_index("x") * p_y + lax.axis_index("y")
        lo = r_idx * n_own
        loc_a = rep_atoms - lo
        mine = (loc_a >= 0) & (loc_a < n_own)
        safe = jnp.where(mine, loc_a, jnp.int32(0))
        part = jnp.where(mine[:, None, None], basis_own[safe], 0.0)
        return ordered_psum(part, ("x", "y"))

    return jax.jit(shard_map(
        _gather_wyckoff_reps, mesh=mesh,
        in_specs=(P(("x", "y"), None, None), P()),
        out_specs=P(), check_vma=False,
    ))


@dataclass
class ForceGroundCache:
    """Host-parked ground-state artifacts built once in :func:`build_crystal` for ``MeanField`` and ``Closure``.

    Populated ONLY when ``build_crystal(..., keep_ground_cache=True)`` is passed by
    :class:`gw.forces.preparation.Preparation` (GW-only ``build_band_tail`` retains 0 bytes).
    All large arrays are parked as host NumPy arrays so ZERO extra GPU HBM is held across
    ``Preparation._fields``; :meth:`release` drops every reference once ``Closure.__init__`` finishes.
    """

    species_list: list | None = None
    slab: bool = False
    rho_host: np.ndarray | None = None
    v_loc_host: np.ndarray | None = None
    core_host: np.ndarray | None = None
    core_g_host: np.ndarray | None = None
    has_core: bool = False
    setup: object = None
    rows: object = None
    share: object = None
    indices_own: np.ndarray | None = None
    counts_own: np.ndarray | None = None
    couplings_own: list | None = None
    z_own_host: np.ndarray | None = None
    b_own_host: np.ndarray | None = None
    c_own_host: np.ndarray | None = None
    own_atoms: object = None
    index_host: np.ndarray | None = None
    pos_host: np.ndarray | None = None
    counts_all: np.ndarray | None = None
    alias_free: bool = False

    def release(self) -> None:
        """Drop all host buffers and cached references cleanly."""
        self.species_list = None
        self.rho_host = None
        self.v_loc_host = None
        self.core_host = None
        self.core_g_host = None
        self.has_core = False
        self.setup = None
        self.rows = None
        self.share = None
        self.indices_own = None
        self.counts_own = None
        self.couplings_own = None
        self.z_own_host = None
        self.b_own_host = None
        self.c_own_host = None
        self.own_atoms = None
        self.index_host = None
        self.pos_host = None
        self.counts_all = None
        self.alias_free = False


@dataclass
class Crystal:
    """What the closure moments need that does not depend on q.

    Arch P-G layout: G-sharded :class:`OrbitalSetG` (``O(N_{2z}/P)``), sharded
    :class:`ShardedAtoms` (``O(N_at/P)``), sharded :class:`ShardedProjectors` (``O(N_at/P)``),
    and :class:`OrbitalBlocks` holding **0 host orbital bytes**.
    """

    grid: tuple
    levels: Levels
    blocks: OrbitalBlocks
    hamiltonian: btm.Hamiltonian | None
    atoms: ShardedAtoms | None
    sets: list
    atom_states: btm.AtomStates | None
    #: Up to this momentum the sum rule for a constant potential is enforced: half the cutoff momentum.
    long_waves: float
    #: Optional IBZ k-star symmetry metadata when orbitals/tables/spheres were built on the star wedge.
    k_star: BandTailKStar | None = None
    #: Canonical S_{2 zeta} G-space grid and device tables.
    g_grid: S2ZetaGrid | None = None
    g_tables: S2ZetaDeviceTables | None = None
    #: Host copy of atom sphere positions ``(n_at, n_s, 3)`` for :func:`btf.make_waves`.
    _atom_positions_host: np.ndarray | None = field(default=None, repr=False)
    #: Compact Wyckoff representative basis ``(n_reps, n_s, r)`` parked instead of full ``atoms.basis``.
    _wyckoff_basis_reps: np.ndarray | None = field(default=None, repr=False)
    #: Cached host reciprocal lattice ``(3, 3)`` for regenerating dropped ``hamiltonian.g_cart`` on ``to_device``.
    _cart_host: np.ndarray | None = field(default=None, repr=False)

    def atom_positions_for_waves(self) -> np.ndarray | None:
        """Return host ``(n_at, n_s, 3)`` sphere positions for :func:`btf.make_waves`, or ``None``."""
        if self.atoms is None:
            return None
        if self._atom_positions_host is not None:
            return None if int(self._atom_positions_host.shape[0]) == 0 else self._atom_positions_host
        if (isinstance(self.hamiltonian, btm.Hamiltonian)
                and isinstance(self.hamiltonian.projectors, ShardedProjectors)):
            from common.collectives import gather_to_host
            n_at = int(self.hamiltonian.projectors.n_atoms)
            if n_at == 0:
                return None
            self._atom_positions_host = np.asarray(
                gather_to_host(self.hamiltonian.projectors.position), dtype=np.float64)[:n_at]
            return self._atom_positions_host
        return None

    def park_host_bytes(self, mesh_xy) -> float:
        """Exact per-local-device host bytes that :meth:`to_host` will park for Stage 2."""
        from common.collectives import is_host_spill
        from common.host_spill import spill_tree_host_bytes

        n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
        p_sz = max(1, int(mesh_xy.size)) if mesh_xy is not None else 1
        ham_tree = (
            (self.hamiltonian.cart, self.hamiltonian.v_scf, self.hamiltonian.projectors)
            if isinstance(self.hamiltonian, btm.Hamiltonian) else self.hamiltonian
        )
        atoms_tree = (
            ((self.atoms.index, self.atoms.counts) if self._wyckoff_basis_reps is not None
             else (self.atoms.index, self.atoms.basis, self.atoms.counts))
            if isinstance(self.atoms, ShardedAtoms) else None
        )
        ast_tree = None if self.atom_states is None else (
            self.atom_states.g, self.atom_states.fold, self.atom_states.c,
        )
        seen: set[int] = set()
        total = 0.0
        for leaf in jax.tree.leaves((ham_tree, atoms_tree, ast_tree), is_leaf=is_host_spill):
            if leaf is None or id(leaf) in seen:
                continue
            seen.add(id(leaf))
            if isinstance(leaf, jax.Array):
                if not leaf.is_deleted():
                    sh = getattr(leaf, "sharding", None)
                    total += (
                        float(int(np.prod(sh.shard_shape(leaf.shape))) * np.dtype(leaf.dtype).itemsize)
                        if (sh is not None and hasattr(sh, "shard_shape"))
                        else float(leaf.nbytes) / float(p_sz)
                    )
            elif is_host_spill(leaf):
                total += float(spill_tree_host_bytes(leaf, is_leaf=is_host_spill)) / float(n_loc)
            elif isinstance(leaf, np.ndarray):
                total += float(leaf.nbytes) / float(n_loc)
        if self._wyckoff_basis_reps is not None:
            total += float(np.asarray(self._wyckoff_basis_reps).nbytes) / float(n_loc)
        if self.atom_states is not None:
            total += float(np.asarray(self.atom_states.shift).nbytes) / float(n_loc)
        return total

    def release(self) -> None:
        """Delete all GPU arrays (and any spilled host buffers) without a D2H copy."""
        from common.collectives import is_host_spill
        from common.host_spill import release_spill_tree

        ast_tree = None if self.atom_states is None else (
            self.atom_states.g, self.atom_states.fold, self.atom_states.c,
        )
        release_spill_tree((self.sets, self.hamiltonian, self.atoms, self.g_tables, ast_tree),
                           is_leaf=is_host_spill)
        self.sets = []
        self.hamiltonian = self.atoms = self.atom_states = self.k_star = None
        self.g_grid = self.g_tables = self._atom_positions_host = self._wyckoff_basis_reps = self._cart_host = None
        if self.blocks is not None and hasattr(self.blocks, "release_device_cache"):
            self.blocks.release_device_cache()

    def to_host(self) -> int:
        """Free the devices for the W model via slim strip-chunked spill; return total host bytes."""
        from common.collectives import is_host_spill
        from common.host_spill import safe_delete, spill_tree_host_bytes, spill_tree_to_host

        sets_to_free, self.sets = self.sets, []
        g_tables_to_free, self.g_tables = self.g_tables, None
        if self.blocks is not None and hasattr(self.blocks, "release_device_cache"):
            self.blocks.release_device_cache()

        dropped_devs: list[jax.Array] = []
        ham_for_spill = self.hamiltonian
        if isinstance(self.hamiltonian, btm.Hamiltonian):
            if self._cart_host is None and self.hamiltonian.cart is not None:
                self._cart_host = np.asarray(here(self.hamiltonian.cart), dtype=np.float64)
            if self.hamiltonian.g_cart is not None:
                if isinstance(self.hamiltonian.g_cart, jax.Array):
                    dropped_devs.append(self.hamiltonian.g_cart)
                ham_for_spill = btm.Hamiltonian(
                    None, self.hamiltonian.cart, self.hamiltonian.v_scf, self.hamiltonian.projectors)

        atoms_for_spill = self.atoms
        if isinstance(self.atoms, ShardedAtoms):
            dropped_devs.extend(jax.tree.leaves((self.atoms.cover_sharded, self.atoms.slabs)))
            keep_basis = self.atoms.basis
            if self._wyckoff_basis_reps is not None and keep_basis is not None:
                if isinstance(keep_basis, jax.Array):
                    dropped_devs.append(keep_basis)
                keep_basis = None
            atoms_for_spill = replace(
                self.atoms, basis=keep_basis, cover_sharded=None, slabs=None, n_r_pad=0, m_cov_full=0,
            )

        ast_in = None if self.atom_states is None else (
            self.atom_states.g, self.atom_states.fold, self.atom_states.c,
        )
        (self.hamiltonian, self.atoms), ast_sp = spill_tree_to_host(
            ((ham_for_spill, atoms_for_spill), ast_in), is_leaf=is_host_spill,
        )
        if self.atom_states is not None:
            self.atom_states = btm.AtomStates(
                self.atom_states.own, *ast_sp, self.atom_states.shift, self.atom_states.n_r,
            )
        safe_delete(*jax.tree.leaves((sets_to_free, g_tables_to_free)), *dropped_devs)

        parked = spill_tree_host_bytes((self.hamiltonian, self.atoms, ast_sp), is_leaf=is_host_spill)
        if self._wyckoff_basis_reps is not None:
            parked += int(np.asarray(self._wyckoff_basis_reps).nbytes)
        if self.atom_states is not None:
            parked += int(np.asarray(self.atom_states.shift).nbytes)
        return parked

    def to_device(self, mesh) -> None:
        """Restore ``hamiltonian``, ``atoms``, ``atom_states``, and rebuild ``g_cart``/``g_tables``."""
        from common.collectives import is_host_spill
        from common.host_spill import restore_tree_from_host

        ast_sp = None if self.atom_states is None else (
            self.atom_states.g, self.atom_states.fold, self.atom_states.c,
        )
        (ham, atoms), ast_d = restore_tree_from_host(
            ((self.hamiltonian, self.atoms), ast_sp), consume=True, is_leaf=is_host_spill,
        )
        if isinstance(ham, btm.Hamiltonian) and ham.g_cart is None:
            cart_np = (self._cart_host if self._cart_host is not None
                       else np.asarray(here(ham.cart), dtype=np.float64))
            ham = btm.Hamiltonian(btm.box_momenta_device(self.grid, cart_np), ham.cart, ham.v_scf, ham.projectors)
        if (isinstance(atoms, ShardedAtoms) and atoms.basis is None
                and self._wyckoff_basis_reps is not None and self.k_star is not None
                and self.k_star.orbits is not None and self.k_star.sym_spheres is not None):
            rebuilt_basis = _reconstruct_wyckoff_basis_sharded(
                self._wyckoff_basis_reps, self.k_star.orbits, self.k_star.sym_spheres,
                n_atoms=atoms.n_atoms, mesh=mesh,
            )
            atoms = replace(atoms, basis=rebuilt_basis)
        self.hamiltonian, self.atoms = ham, atoms
        if self.g_grid is not None:
            self.g_tables = self.g_grid.device_tables(mesh)
        if self.atom_states is not None:
            self.atom_states = btm.AtomStates(
                self.atom_states.own, *ast_d, self.atom_states.shift, self.atom_states.n_r,
            )


def here(a):
    """This rank's copy of a replicated array."""
    return a.addressable_data(0) if isinstance(a, jax.Array) else jnp.asarray(a)


def everywhere(a, mesh):
    """An array every rank computed alike, as one replicated array of the mesh."""
    from common.collectives import device_put_process_local, put_local_device_shards
    replicated = NamedSharding(mesh, P())
    if isinstance(a, jax.Array) and len(mesh.local_devices) == 1:       # no copy
        return put_local_device_shards(a.shape, replicated, [(mesh.local_devices[0], a)])
    return device_put_process_local(np.asarray(a), replicated)


def _shortest_lattice_vector(avec: np.ndarray) -> float:
    """Exact shortest nonzero lattice vector length ``min_{n != 0} ||n @ avec||`` (bohr)."""
    b = np.asarray(avec, dtype=np.float64).copy()
    # Unimodular greedy size-reduction keeps the exact lattice while shrinking search bounds.
    for _ in range(64):
        order = np.argsort(np.einsum("ij,ij->i", b, b))
        b = b[order]
        changed = False
        for i in range(1, 3):
            for j in range(i):
                denom = float(np.dot(b[j], b[j]))
                if denom > 0.0:
                    mu = round(float(np.dot(b[i], b[j])) / denom)
                    if mu != 0:
                        b[i] = b[i] - mu * b[j]
                        changed = True
        if not changed:
            break
    d0 = float(np.min(np.linalg.norm(b, axis=1)))
    bound = np.ceil(d0 * np.linalg.norm(np.linalg.inv(b), axis=0) + 1.0e-9).astype(int)
    axes = [np.arange(-int(k), int(k) + 1) for k in bound]
    shifts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    shifts = shifts[np.any(shifts != 0, axis=1)]
    return float(np.min(np.linalg.norm(shifts @ b, axis=1)))


def _sphere_radii(wfn, pseudos, tau, avec, *, warn: bool = True, species_list=None,
                  atom_z=None) -> np.ndarray:
    """Radius (bohr) of each atom's projector sphere.

    The projectors end at the cutoff radius of the pseudopotential.  On the FFT grid
    they are band limited at the density cutoff ``2 sqrt(E_cut)``, which adds a few
    wavelengths of that cutoff.
    """
    from psp.species import extract_species, projector_reach
    if species_list is None:
        species_list = extract_species(pseudos)
    reach_by_z = {int(sp.z_atomic): float(projector_reach(sp)) for sp in species_list}
    if atom_z is not None:
        kind = np.asarray(atom_z, dtype=int)
    else:
        kind = np.asarray(wfn.atom_types, dtype=int)
        if int(kind.size) != int(np.asarray(tau).shape[0]):
            raise ValueError(
                f"_sphere_radii: atom_z is required when len(tau)={len(tau)} "
                f"differs from len(wfn.atom_types)={int(kind.size)}")
    atom_reach = np.array([reach_by_z[int(z)] for z in kind], dtype=np.float64)
    margin = _SPHERE_MARGIN * np.pi / np.sqrt(float(wfn.ecutwfc))
    wanted = atom_reach + margin
    # A sphere must not meet its own periodic image, nor clip inside a projector core.
    d_min = _shortest_lattice_vector(avec)
    limit = 0.5 * d_min - 1.0e-6
    max_reach = float(atom_reach.max(initial=0.0))
    if limit <= max_reach:
        raise ValueError(
            f"GATE band_tail_sphere: got: projector cutoff radius {max_reach:.2f} bohr >= half "
            f"the shortest lattice vector {0.5 * d_min:.2f} bohr; want: projector spheres strictly "
            "inside one unit cell (r_cut < 0.5 d_min); why: cutting a nonlocal projector inside "
            "its core corrupts the closure moments; fix: use a larger supercell or harder "
            "pseudopotentials, or set w_band_tail = false.")
    radii = np.minimum(wanted, limit)
    if warn and bool((radii < wanted - 1.0e-9).any()):
        log.warning(
            "projector sphere radius was clamped to fit half the shortest lattice vector",
            extra=message(
                "w_band_tail_sphere_clamped",
                found=("clamped sphere radius", f"{float(radii.max()):.2f} bohr "
                       f"(wanted {float(wanted.max()):.2f} bohr, core {max_reach:.2f} bohr)"),
                needs=f"cell shortest vector > {2.0 * float(wanted.max()):.2f} bohr for full "
                      "density-cutoff margin",
                fix="none if accuracy is acceptable; else use a larger supercell"))
    return radii


@dataclass(frozen=True)
class _ProjectorRows:
    """The rows of a ``VNLSetup`` sorted by atom, delegating layout & assembly to ``psp.vnl_ops``."""

    setup: object
    owner: np.ndarray                   # atom of each row
    block: np.ndarray                   # (channel, first row) of the coupling block of each row
    n_beta: int                         # most rows of one atom
    g: np.ndarray                       # (n_G, 3) density sphere
    ramp: np.ndarray                    # (n_G,) the taper
    couplings_all: np.ndarray | None = None

    @classmethod
    def of(cls, setup, grid, cart, e_max: float) -> "_ProjectorRows":
        from psp.vnl_ops import atom_projector_layout
        from vcoul import fft_box_axes, fft_box_g2
        owner, block, n_beta, couplings_all = atom_projector_layout(setup)
        grid_arr = np.asarray(grid, dtype=int)
        grid_t = (int(grid_arr[0]), int(grid_arr[1]), int(grid_arr[2]))
        gx, gy, gz = (np.rint(a).astype(np.int32) for a in fft_box_axes(grid_t))
        c_mat = np.asarray(cart, dtype=np.float64)
        # Cap e_max at the FFT box inscribed sphere and drop unpaired Nyquist planes on even axes
        # so inversion symmetry holds and odd-l projectors stay strictly real on tight boxes.
        inv_norms = np.linalg.norm(np.linalg.inv(c_mat), axis=0)
        e_box = float(np.min((0.5 * grid_arr / inv_norms) ** 2))
        e_eff = min(float(e_max), e_box)
        size3 = fft_box_g2(grid_t, bvec=c_mat, device=False) / e_eff
        nyq = ((2 * np.abs(gx) == grid_t[0])[:, None, None]
               | (2 * np.abs(gy) == grid_t[1])[None, :, None]
               | (2 * np.abs(gz) == grid_t[2])[None, None, :])
        keep3 = (~nyq) & (size3 <= 1.0)
        ix, iy, iz = np.nonzero(keep3)
        g = np.stack([gx[ix], gy[iy], gz[iz]], axis=-1)
        size = np.sqrt(size3[ix, iy, iz])
        fade = np.clip((size - _PROJECTOR_TAPER) / (1.0 - _PROJECTOR_TAPER), 0.0, 1.0)
        return cls(setup, owner, block, n_beta, g, np.cos(0.5 * np.pi * fade) ** 2, couplings_all)

    def _resolved_couplings(self) -> np.ndarray:
        if self.couplings_all is not None:
            return self.couplings_all
        from psp.vnl_ops import atom_projector_layout
        return atom_projector_layout(self.setup)[3]

    def atom(self, a: int | None):
        """``(beta (n_beta, n_G), coupling (ns, ns, n_beta, n_beta))``, zero padded."""
        z_batch, couplings = self.atoms_batch([a])
        return z_batch[0], couplings[0]

    def atoms_batch(self, atom_list: list[int | None], *, partner: np.ndarray | None = None):
        """Batched ``(z_batch (n_own, n_beta, n_G), couplings[, inv_err_dev])`` via ``psp.vnl_ops``."""
        from psp.vnl_ops import assemble_atom_projectors_g
        n_own = len(atom_list)
        if n_own == 0:
            z0 = jnp.zeros((0, self.n_beta, self.g.shape[0]), jnp.complex128)
            if partner is not None:
                return z0, [], jnp.asarray(0.0, dtype=jnp.float64)
            return z0, []
        ns = int(self.setup.nspinor)
        all_c = self._resolved_couplings()
        zero_c = np.zeros((ns, ns, self.n_beta, self.n_beta), dtype=np.complex128)
        couplings = [
            zero_c.copy() if (a is None or int(a) < 0) else all_c[int(a)]
            for a in atom_list
        ]
        layout = (self.owner, self.block, self.n_beta, all_c)
        out = assemble_atom_projectors_g(
            self.setup, self.g, atom_list,
            radial_taper=self.ramp, partner=partner, layout=layout,
        )
        if partner is not None:
            z_batch, inv_err = out
            return z_batch, couplings, inv_err
        return out, couplings

    def all_couplings(self, n_atoms: int) -> np.ndarray:
        """Local ``(n_atoms, ns, ns, n_beta, n_beta)`` coupling blocks for all atoms (0 collectives)."""
        return np.asarray(self._resolved_couplings()[:int(n_atoms)], dtype=np.complex128)


@dataclass(frozen=True)
class _Share:
    """This rank's contiguous part of the atoms; every rank has equally many places."""

    n_atoms: int
    places: range                       # of n_padded

    @classmethod
    def of(cls, n_atoms: int, mesh) -> "_Share":
        from common.collectives import process_rank
        ranks = process_world(mesh)
        size = -(-n_atoms // ranks)
        r = 0 if ranks == 1 else int(process_rank())
        return cls(n_atoms, range(r * size, (r + 1) * size))

    @property
    def own(self) -> list:
        """The atoms, None for a place behind the last one."""
        return [a if a < self.n_atoms else None for a in self.places]

    def gather(self, values, _numbers=None):
        """One block per atom from all ranks: ``(n_atoms, ...)``."""
        from common.collectives import gather_indexed_blocks
        rows = np.asarray(self.places)
        return np.asarray(gather_indexed_blocks(
            np.stack(values), np.where(rows < self.n_atoms, rows, -1), self.n_atoms))

    def gather_device(self, local_dev: jax.Array, mesh) -> jax.Array:
        """Gather ``(n_own, ...)`` directly on device across ranks into ``(n_atoms, ...)``."""
        from common.collectives import all_gather_leading_device
        return all_gather_leading_device(local_dev, self.n_atoms, mesh)


def _lattice_bohr_for(wfn, cart: np.ndarray) -> np.ndarray:
    """Real-space lattice (3, 3) in bohr via ``common.ws_images.lattice_bohr``."""
    if hasattr(wfn, "avec") and hasattr(wfn, "alat"):
        from common.ws_images import lattice_bohr
        return lattice_bohr(wfn)
    return 2.0 * np.pi * np.linalg.inv(cart).T


def _is_kgrid_inversion_closed(kpts: np.ndarray, *, tol: float = 1.0e-5) -> bool:
    """True iff every ``k`` in ``kpts`` has ``-k (mod 1)`` present in ``kpts``."""
    from common.kpoint_utils import match_kpoints_periodic

    k = np.asarray(kpts, dtype=np.float64)
    if k.ndim != 2 or k.shape[1] != 3 or k.shape[0] == 0:
        return False
    _, max_err = match_kpoints_periodic(k, k, sign=+1, tol=None, require_bijection=False)
    return bool(max_err <= tol)


def _resolve_band_tail_k_star(
    wfn, levels: Levels, grid: tuple[int, int, int], sym,
) -> tuple[BandTailKStar | None, object, str]:
    """Resolve whether band-tail can run on the IBZ k-star wedge; return ``(k_star, k_spec, reason)``."""
    if sym is None:
        return None, "full_bz", "sym is None"
    if getattr(sym, "parent_k_domain", None) == "full_bz":
        return None, "full_bz", "sym.parent_k_domain is 'full_bz'"
    # Fail closed on missing or broken time-reversal symmetry on the WFN.
    if not bool(getattr(wfn, "trs_holds", False)):
        return None, "full_bz", "wfn.trs_holds is False or unset"

    from symmetry_maps import can_symmetrize_band_tail_k, star_wedge_rows
    from .hartree import star_wedge_kspec

    nk_full = int(levels.energy.shape[0])
    k_spec, kvecs_wedge, nk_star = star_wedge_kspec(wfn, sym)
    wfn_rows, irr_idx_wedge = star_wedge_rows(sym)
    wfn_rows = np.asarray(wfn_rows, dtype=np.int32)
    irr_idx_wedge = np.asarray(irr_idx_wedge, dtype=np.int32)
    if int(irr_idx_wedge.size) != nk_full:
        return None, "full_bz", (
            f"irr_idx_wedge length {int(irr_idx_wedge.size)} != nk_full {nk_full}")
    if int(nk_star) >= nk_full:
        return None, "full_bz", f"no k-star reduction (nk_star={int(nk_star)} == nk_full={nk_full})"

    sym_ok, sym_reason = can_symmetrize_band_tail_k(sym, grid, wfn=wfn)
    if sym_ok:
        needs_spatial_sym = True
    else:
        spatial_raw = np.asarray(getattr(sym, "sym_matrices", np.empty((0, 3, 3))))
        trs_allowed = bool(getattr(sym, "trs_allowed", False))
        t0 = np.asarray(getattr(sym, "translations", np.zeros((1, 3)))[0], dtype=np.float64)
        unfolded = np.asarray(getattr(sym, "unfolded_kpts", np.empty((0, 3))), dtype=np.float64)
        pure_trs = (
            spatial_raw.shape == (1, 3, 3)
            and np.array_equal(spatial_raw[0], np.eye(3, dtype=spatial_raw.dtype))
            and not np.any(np.abs(t0) > 1.0e-12)
            and trs_allowed
            and int(unfolded.shape[0]) == nk_full
            and _is_kgrid_inversion_closed(unfolded)
        )
        if not pure_trs:
            return None, "full_bz", sym_reason
        needs_spatial_sym = False

    from common.kpoint_utils import match_kpoints_periodic

    unfolded = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    kvecs_w = np.asarray(kvecs_wedge, dtype=np.float64)
    rep_full_k = np.empty(int(nk_star), dtype=np.int32)
    for r_idx in range(int(nk_star)):
        members = np.flatnonzero(irr_idx_wedge == r_idx)
        if members.size == 0:
            return None, "full_bz", f"empty k-star {r_idx}"
        best_idx, _ = match_kpoints_periodic(
            kvecs_w[r_idx:r_idx + 1], unfolded[members], sign=-1, tol=None, require_bijection=False,
        )
        rep_full_k[r_idx] = int(members[int(best_idx[0])])

    for name, arr, tol_s in (
        ("energy", levels.energy, 1.0e-6),
        ("occupation", levels.occupation, 1.0e-8),
        ("scf_occupation", levels.scf_occupation, 1.0e-8),
        ("window", levels.window, 1.0e-8),
    ):
        if arr is None:
            continue
        ref = arr[rep_full_k][irr_idx_wedge]
        if float(np.max(np.abs(arr - ref))) > tol_s:
            return None, "full_bz", f"levels.{name} is not star-invariant"

    from .degen_average import TOL_DEGENERACY_RY, average_within_degenerate_sets
    e_np = np.asarray(levels.energy, dtype=np.float64)
    for name, arr in (
        ("occupation", levels.occupation),
        ("scf_occupation", levels.scf_occupation),
        ("window", levels.window),
    ):
        if arr is None:
            continue
        arr_np = np.asarray(arr, dtype=np.float64)
        arr_avg = average_within_degenerate_sets(arr_np, e_np, TOL_DEGENERACY_RY)
        arr_scale = max(float(np.max(np.abs(arr_np))), 1.0)
        if float(np.max(np.abs(arr_np - arr_avg))) > 1.0e-8 * arr_scale:
            return None, "full_bz", f"levels.{name} is not constant across degenerate multiplets"

    star_counts = np.bincount(irr_idx_wedge, minlength=int(nk_star)).astype(np.float64)
    return (
        BandTailKStar(
            sym=sym,
            wfn_rows=wfn_rows,
            irr_idx_wedge=irr_idx_wedge,
            rep_full_k=rep_full_k,
            star_counts=star_counts,
            nk_full=nk_full,
            needs_spatial_sym=needs_spatial_sym,
        ),
        k_spec,
        "",
    )


def _compute_own_atoms(
    setup, share: _Share, v0, *, grid, cart, g_cart_dev,
    indices_own_arr, pos_own_arr, counts_own_arr, ecutwfc: float, mesh,
    rows: _ProjectorRows | None = None,
    keep_cache: bool = False,
):
    """Build this rank's batched nonlocal powers ``(b_own, c_own)`` and :class:`btm.OwnAtoms`."""
    if rows is None:
        rows = _ProjectorRows.of(setup, grid, cart, 4.0 * float(ecutwfc))
    cells = np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid)
    t_dev = jnp.sum(g_cart_dev * g_cart_dev, axis=0).reshape(grid)
    partner = btm._inversion_partner(cells, grid)
    if partner is not None:
        z_batch, couplings, inv_err_dev = rows.atoms_batch(share.own, partner=partner)
        inv_err = float(btm._process_reduce_device(inv_err_dev, mesh, "max"))
    else:
        z_batch, couplings = rows.atoms_batch(share.own)
        inv_err = 1.0
    b_own_dev, c_own_dev = btm.nonlocal_powers_batch(
        z_batch, cells, couplings, v0, cart=cart,
        indices=indices_own_arr, counts=counts_own_arr, t=t_dev,
        z_is_real=(inv_err <= 1.0e-10),
    )
    own = btm.OwnAtoms(tuple(share.own), indices_own_arr, pos_own_arr, b_own_dev, c_own_dev)
    if not keep_cache:
        return rows, own
    from . import band_tail_electrons as bte
    live_own = np.array([a is not None for a in share.own], dtype=bool)
    b_host = np.asarray(b_own_dev.real if jnp.iscomplexobj(b_own_dev) else b_own_dev, dtype=np.float64)
    c_host = np.stack(
        [np.asarray(bte.real_coupling(c_own_dev[i]), dtype=np.float64) for i in range(len(share.own))],
        axis=0,
    )
    if not live_own.all():
        b_host = np.where(live_own[:, None, None], b_host, 0.0)
        c_host = np.where(live_own[:, None, None, None, None, None], c_host, 0.0)
    cache_parts = dict(
        rows=rows,
        share=share,
        indices_own=np.array(indices_own_arr, dtype=np.int32, copy=True),
        counts_own=np.array(counts_own_arr, dtype=np.int32, copy=True),
        couplings_own=[np.array(c, dtype=np.complex128, copy=True) for c in couplings],
        z_own_host=np.asarray(z_batch, dtype=np.complex128),
        b_own_host=b_host,
        c_own_host=c_host,
    )
    return rows, own, cache_parts


def _build_projectors(wfn, pseudos, setup, share: _Share, v0, *, grid, cart,
                      g_cart_dev, mesh, species_list=None, k_star: BandTailKStar | None = None,
                      keep_cache: bool = False):
    """Build sharded ``O(N_at/P)`` projectors on spheres and this rank's atoms for ``sphere_kernels``."""
    from common.collectives import all_gather_processes
    n_r, avec = int(np.prod(grid)), _lattice_bohr_for(wfn, cart)
    tau = np.asarray(setup.atom_tau, dtype=np.float64)
    atom_z = getattr(setup, "atom_z", None)
    radii = _sphere_radii(wfn, pseudos, tau, avec, species_list=species_list, atom_z=atom_z)
    rows = _ProjectorRows.of(setup, grid, cart, 4.0 * float(wfn.ecutwfc))

    orbits = sym_spheres = index_host = pos_host = counts_all = None
    if k_star is not None and k_star.needs_spatial_sym:
        if atom_z is None:
            raise ValueError(
                "GATE w_band_tail_orbitals: got: nonlocal VNLSetup without atom_z while "
                "k-star spatial symmetrization is active; want: atom_z populated on VNLSetup; "
                "why: local tables cannot be symmetrized without Wyckoff-symmetrizing nonlocal "
                "spheres; fix: build VNLSetup via psp.vnl_ops.build_vnl_setup or disable k-star."
            )
        from symmetry_maps import build_wyckoff_atom_orbits, symmetrized_sphere_points
        orbits = build_wyckoff_atom_orbits(k_star.sym, tau, atom_z, grid)
        sym_spheres = symmetrized_sphere_points(orbits, tau, avec, radii, grid)
        n_s = int(sym_spheres.index.shape[1])
        index_host = np.ascontiguousarray(sym_spheres.index, dtype=np.int32)
        pos_host = np.ascontiguousarray(sym_spheres.position, dtype=np.float64)
        counts_all = np.asarray(sym_spheres.counts, dtype=int)
        own_arr = np.array([a if a is not None else -1 for a in share.own], dtype=np.int32)
        valid, safe = own_arr >= 0, np.maximum(own_arr, 0)
        indices_own_arr = np.where(valid[:, None], index_host[safe], np.int32(0))
        pos_own_arr = np.where(valid[:, None, None], pos_host[safe], 0.0)
        counts_own_arr = np.where(valid, counts_all[safe], 0).astype(np.int32)
    else:
        # Agree any per-atom sphere_points refusal and max sphere size in ONE KV-store collective.
        points, sphere_err = [], None
        for a in share.own:
            try:
                points.append(btm.sphere_points(tau[a or 0], radii[a or 0], grid, avec))
            except ValueError as exc:
                sphere_err = sphere_err or str(exc)
                points.append((np.empty(0, np.int32), np.empty((0, 3), np.float64)))
        sphere_info = np.asarray(all_gather_processes(np.array(
            [1 if sphere_err is not None else 0, max((len(p[0]) for p in points), default=0)], dtype=np.int64)))
        if bool(np.any(sphere_info[:, 0] != 0)):
            raise ValueError(
                sphere_err or (
                    f"GATE band_tail_sphere: got: projector sphere of {float(radii.max()):.2f} bohr "
                    "overlaps its own periodic image on a peer rank; want: a sphere inside one cell; "
                    "why: the nonlocal kernel is built per atom; fix: use a larger cell, or set "
                    "w_band_tail = false."))
        n_s = int(np.max(sphere_info[:, 1]))
        indices_own_arr = np.stack([np.pad(idx, (0, n_s - len(idx))) for idx, _ in points]).astype(np.int32, copy=False)
        pos_own_arr = np.stack([np.pad(pos, ((0, n_s - len(pos)), (0, 0))) for _, pos in points]).astype(np.float64, copy=False)
        counts_own_arr = np.array([0 if a is None else len(idx) for a, (idx, _) in zip(share.own, points)], dtype=np.int32)

    if keep_cache:
        rows, own, cache_parts = _compute_own_atoms(
            setup, share, v0, grid=grid, cart=cart, g_cart_dev=g_cart_dev,
            indices_own_arr=indices_own_arr, pos_own_arr=pos_own_arr,
            counts_own_arr=counts_own_arr, ecutwfc=float(wfn.ecutwfc), mesh=mesh,
            rows=rows, keep_cache=True,
        )
    else:
        cache_parts = None
        rows, own = _compute_own_atoms(
            setup, share, v0, grid=grid, cart=cart, g_cart_dev=g_cart_dev,
            indices_own_arr=indices_own_arr, pos_own_arr=pos_own_arr,
            counts_own_arr=counts_own_arr, ecutwfc=float(wfn.ecutwfc), mesh=mesh, rows=rows,
        )
    b_own_dev = own.b

    if index_host is None:
        # Pack (index, pos, counts) into ONE rank-ordered all-gather instead of 4 separate collectives.
        n_own, cols = len(share.own), 4 * n_s + 1
        packed_own = np.empty((n_own, cols), dtype=np.float64)
        packed_own[:, :n_s] = indices_own_arr
        packed_own[:, n_s:4 * n_s] = pos_own_arr.reshape(n_own, 3 * n_s)
        packed_own[:, 4 * n_s] = counts_own_arr
        ranks_w = process_world(mesh)
        if ranks_w <= 1:
            packed_all = packed_own[:share.n_atoms]
        else:
            from runtime.tiles import IO_STRIPE_BYTES
            col_chunk = max(1, int(IO_STRIPE_BYTES) // max(1, ranks_w * n_own * 8))
            packed_all = np.empty((share.n_atoms, cols), dtype=np.float64)
            for c0 in range(0, cols, col_chunk):
                c1 = min(c0 + col_chunk, cols)
                g_sl = np.asarray(all_gather_processes(np.ascontiguousarray(packed_own[:, c0:c1])), dtype=np.float64)
                packed_all[:, c0:c1] = g_sl.reshape(ranks_w * n_own, c1 - c0)[:share.n_atoms]
        index_host = np.ascontiguousarray(np.rint(packed_all[:, :n_s]).astype(np.int32))
        pos_host = np.ascontiguousarray(packed_all[:, n_s:4 * n_s].reshape(share.n_atoms, n_s, 3))
        counts_all = np.rint(packed_all[:, 4 * n_s]).astype(int)
    couplings_host = rows.all_couplings(share.n_atoms)
    beta_own_dev = b_own_dev[:, :rows.n_beta]
    if jnp.iscomplexobj(beta_own_dev):
        beta_own_dev = beta_own_dev.real
    c_max = float(np.max(np.abs(couplings_host))) if couplings_host.size else 0.0
    couplings_is_real = c_max == 0.0 or float(np.max(np.abs(couplings_host.imag))) <= 1.0e-12 * c_max

    coup_own = np.stack([couplings_host[a] if a is not None else np.zeros_like(couplings_host[0]) for a in share.own])
    projectors = sharded_projectors_from_own(
        indices_own_arr, pos_own_arr, beta_own_dev, coup_own, counts_own_arr,
        n_atoms=share.n_atoms, mesh=mesh, couplings_is_real=couplings_is_real,
    )
    max_overlap = _max_atom_projector_overlap_sharded(projectors, index_host, counts_all, n_r, mesh)
    if max_overlap > _ATOM_OVERLAP_WARN:
        log.warning(
            "nonlocal projector spheres of neighboring atoms overlap; cross-atom V_a V_b "
            "terms in M_2 and M_3 are omitted",
            extra=message(
                "w_band_tail_atom_overlap",
                found=("max inter-atomic projector overlap", f"{max_overlap:.3g}"),
                needs=f"below {_ATOM_OVERLAP_WARN:g} for negligible cross-atom nonlocal terms",
                fix="verify accuracy on short covalent bonds, or use harder pseudopotentials"))
    res = (
        projectors, own,
        dict(sphere_points=n_s, sphere_radius_bohr=float(radii.max()), max_atom_overlap=max_overlap),
        orbits, sym_spheres, index_host, pos_host, counts_all,
    )
    return (*res, cache_parts) if keep_cache else res


@lru_cache(maxsize=4)
def _sharded_unit_beta_overlap_program(mesh):
    """Stream normalized ``beta_own`` in atom chunks to compute max inter-atomic overlap on device."""
    from jax import shard_map

    def _unit_beta_overlap(beta_own):
        norms = jnp.linalg.norm(beta_own, axis=2, keepdims=True)
        return jnp.where(norms > 1.0e-14, beta_own / jnp.where(norms > 1.0e-14, norms, 1.0), 0.0)

    return jax.jit(shard_map(
        _unit_beta_overlap, mesh=mesh,
        in_specs=(P(("x", "y"), None, None),),
        out_specs=P(("x", "y"), None, None), check_vma=False,
    ))


def _max_atom_projector_overlap_sharded(
    proj: ShardedProjectors,
    index_host: np.ndarray,
    counts_all: np.ndarray,
    n_r: int,
    mesh,
) -> float:
    """Exact ``max_{a < b} ||<beta_a|beta_b>||_2`` via vectorized cover pairs without fake proxies."""
    from common.collectives import all_gather_leading_device, gather_to_host
    from common.host_spill import safe_delete

    n_at = int(proj.n_atoms)
    n_beta = int(proj.beta.shape[1]) if getattr(proj.beta, "ndim", 0) >= 3 else 0
    if n_at < 2 or n_beta == 0:
        return 0.0
    n_s = int(index_host.shape[1])
    cov_h = btm.cover_table(index_host[:n_at], counts_all[:n_at], n_r)
    if cov_h.ndim != 2 or cov_h.shape[1] < 2:
        return 0.0
    sentinel = n_at * n_s
    rows = cov_h[cov_h[:, 1] < sentinel]
    if rows.shape[0] == 0:
        return 0.0

    # Vectorized extraction of unique overlapping (a < b) pairs and their flat sphere offsets.
    ncols = int(rows.shape[1])
    key_dtype = np.int32 if n_at * n_at < (1 << 31) else np.int64
    valid_cols = [rows[:, c] < sentinel for c in range(ncols)]
    lo_ss, hi_ss, keys_list = [], [], []
    for i in range(ncols - 1):
        for j in range(i + 1, ncols):
            valid = valid_cols[j] if i == 0 else (valid_cols[i] & valid_cols[j])
            if not bool(valid.any()):
                continue
            s1, s2 = rows[valid, i], rows[valid, j]
            a1, a2 = s1 // n_s, s2 // n_s
            diff = a1 != a2
            if not bool(diff.any()):
                continue
            s1, s2, a1, a2 = s1[diff], s2[diff], a1[diff], a2[diff]
            swap = a1 > a2
            lo_ss.append(np.where(swap, s2, s1))
            hi_ss.append(np.where(swap, s1, s2))
            keys_list.append(
                np.minimum(a1, a2).astype(key_dtype) * n_at + np.maximum(a1, a2).astype(key_dtype)
            )
    if not lo_ss:
        return 0.0
    pair_keys = np.concatenate(keys_list)
    order = np.argsort(pair_keys, kind="quicksort")
    keys_s = pair_keys[order]
    lo_s_s = np.concatenate(lo_ss)[order]
    hi_s_s = np.concatenate(hi_ss)[order]
    breaks = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [keys_s.size]))

    # On non-CPU devices with small total beta (<= 64 MiB), evaluate directly on device (no proxy).
    if int(proj.beta.nbytes) <= (64 << 20) and isinstance(proj.beta, jax.Array):
        from lxkit import device_vendor
        devs = proj.beta.devices()
        if devs and device_vendor(next(iter(devs))) != "cpu":
            if int(mesh.size) == 1:
                beta_tmp, owns = proj.beta[:n_at], False
            elif len(mesh.local_devices) == 1:
                beta_tmp = all_gather_leading_device(proj.beta.addressable_data(0), n_at, mesh)
                owns = True
            else:
                beta_tmp = jnp.asarray(np.asarray(gather_to_host(proj.beta))[:n_at])
                owns = True
            try:
                return float(btm._max_atom_projector_overlap_device(
                    beta_tmp, lo_s_s, hi_s_s, starts, ends, sentinel,
                ))
            finally:
                if owns:
                    safe_delete(beta_tmp)

    # Sharded device unit-normalization -> host SVD over unique overlapping neighbor pairs only.
    unit_sh = _sharded_unit_beta_overlap_program(mesh)(proj.beta)
    try:
        unit_h = np.asarray(gather_to_host(unit_sh), dtype=np.float64)[:n_at]
    finally:
        safe_delete(unit_sh)
    best = 0.0
    for s_idx, e_idx in zip(starts, ends):
        ai = int(lo_s_s[s_idx] // n_s)
        aj = int(hi_s_s[s_idx] // n_s)
        sa = lo_s_s[s_idx:e_idx] - ai * n_s
        sb = hi_s_s[s_idx:e_idx] - aj * n_s
        gram = unit_h[ai][:, sa] @ unit_h[aj][:, sb].T
        val = float(np.linalg.svd(gram, compute_uv=False)[0])
        if val > best:
            best = val
    return best


@lru_cache(maxsize=4)
def _crystal_nonlocal_energy_g_program(mesh):
    """Single-sync scalar evaluation of nonlocal energy ``sum_a 1^T B_a K_a B_a^T 1`` on sharded atoms."""
    from jax import shard_map
    from lxkit import ordered_psum

    def _nonlocal_energy_g(b_own, k_own):
        one_own = jnp.sum(b_own, axis=1)                                # (n_own, r)
        nl_loc = jnp.einsum("ar,ars,as->", one_own, k_own[:, 0, 0], one_own)
        return ordered_psum(nl_loc, ("x", "y"))

    return jax.jit(shard_map(
        _nonlocal_energy_g, mesh=mesh,
        in_specs=(P(("x", "y"), None, None), P(("x", "y"), None, None, None, None)),
        out_specs=P(), check_vma=False,
    ))


def _compute_density_via_qsgw(
    blocks: OrbitalBlocks, scf_occ: np.ndarray, kweights: np.ndarray, *,
    wfn, mesh_xy, grid: tuple[int, int, int], spin_deg: float,
    k_star: BandTailKStar | None, k_chunk: int,
):
    """Compute ``rho(r)`` via :func:`gw.qsgw_density.rho_from_wfns` (resident or k-chunked streaming)."""
    from common.host_spill import safe_delete
    from .qsgw_density import reduce_local_density, rho_from_wfns, rho_from_wfns_local

    n_k = int(blocks.k_crys.shape[0])
    sym_rho = k_star.sym if (k_star is not None and k_star.needs_spatial_sym) else None
    box_dev_fn = getattr(wfn, "box_index_dev", None)
    box_idx_dev = box_dev_fn(k=blocks.k_spec, mesh=mesh_xy) if callable(box_dev_fn) else None
    common = dict(mesh=mesh_xy, fft_grid=grid, cell_volume=float(wfn.cell_volume),
                  spin_degeneracy=spin_deg, sphere_tx=blocks.plan)

    if k_chunk >= n_k:
        psi_g, _ = blocks.acquire_resident_psi_g(blocks.n_bands, keep_cached=True)
        if k_star is not None and not k_star.needs_spatial_sym:
            # Pure-TRS has non-uniform star kweights without spatial symmetrization.
            partial = rho_from_wfns_local(psi_g, scf_occ, kweights, box_index=blocks.index,
                                          box_index_dev=box_idx_dev, **common)
            rho = reduce_local_density(partial, mesh=mesh_xy, sym=None)
            safe_delete(partial)
            return rho
        return rho_from_wfns(psi_g, scf_occ, kweights, box_index=blocks.index,
                             box_index_dev=box_idx_dev, sym=sym_rho, **common)

    rho_partial = None
    for k0, k1, psi_sub in blocks.iter_psi_g_chunks(blocks.n_bands, k_chunk=k_chunk, keep_resident=False):
        part = rho_from_wfns_local(
            psi_sub, scf_occ[k0:k1], kweights[k0:k1], box_index=blocks.index[k0:k1],
            box_index_dev=(None if box_idx_dev is None else box_idx_dev[k0:k1]), **common,
        )
        if rho_partial is None:
            rho_partial = part
        else:
            prev, rho_partial = rho_partial, rho_partial + part
            safe_delete(prev, part)
    rho = reduce_local_density(rho_partial, mesh=mesh_xy, sym=sym_rho)
    safe_delete(rho_partial)
    return rho


def _resolve_ecut_zeta_ry(config, wfn) -> float:
    """Resolve the bare-Coulomb / zeta sphere cutoff (Ry) for ``S_{2 zeta}``."""
    ecut = float(wfn.ecutwfc)
    if getattr(config, "head", None) is not None:
        from .gw_init_vcoul import _vcoul_bvec_and_cutoff
        _, bare_cut = _vcoul_bvec_and_cutoff(config, wfn)
        if bare_cut is not None and float(bare_cut) > 0.0:
            ecut = float(bare_cut)
        scr_cut = getattr(config.head, "screened_coulomb_cutoff", None)
        if scr_cut is not None and float(scr_cut) > ecut:
            ecut = float(scr_cut)
    return ecut


def shard_atoms_and_sphere_kernels(
    *,
    orbitals,
    own,
    share: _Share,
    n_r: int,
    e_ref: float,
    weights,
    unit: float,
    tol: float,
    band_of,
    index_host,
    pos_host,
    counts_all,
    grid: tuple[int, int, int],
    n_sets: int,
    g_axis: int,
    mesh_xy,
    k_star: BandTailKStar | None = None,
    gather_wyckoff_reps: bool = True,
):
    """Run :func:`btm.sphere_kernels` keeping atom bases & kernels ``O(N_at/P)`` sharded on ``mesh_xy``.

    Returns ``(atoms_sh, k_sh, atom_states, left_out, wyckoff_basis_reps)``.
    """
    from common.collectives import device_put_process_local, put_local_device_shards
    from common.host_spill import safe_delete

    p_sz = int(mesh_xy.size)
    local_devs = list(mesh_xy.local_devices)
    sharded_captured: dict[str, jax.Array] = {}

    def _shard_atoms_np(arr) -> jax.Array:
        a_pad = pad_leading_to_mesh(np.asarray(arr, dtype=np.float64)[:share.n_atoms], p_sz, 0.0)
        return device_put_process_local(
            a_pad, NamedSharding(mesh_xy, P(("x", "y"), *(None,) * (a_pad.ndim - 1))))

    def _keep_sharded_atoms(own_dev: jax.Array) -> jax.Array:
        if len(local_devs) == 1:
            spec = P(("x", "y"), *(None,) * (own_dev.ndim - 1))
            wrapped = put_local_device_shards(
                (int(own_dev.shape[0]) * p_sz, *own_dev.shape[1:]),
                NamedSharding(mesh_xy, spec), [(local_devs[0], own_dev)],
            )
        else:
            wrapped = _shard_atoms_np(own_dev)
        if own_dev.ndim in (3, 5):
            sharded_captured["basis" if own_dev.ndim == 3 else "kernel"] = wrapped
        return wrapped

    basis, kernels_unused, atom_states, left_out = btm.sphere_kernels(
        orbitals, own, n_atoms=share.n_atoms, n_r=n_r, e_ref=e_ref,
        n_s=int(own.index.shape[1]),
        weights=weights,
        unit=unit, tol=float(tol),
        gather=share.gather, gather_device=_keep_sharded_atoms,
        band_of=band_of, gathered_index_pos=(index_host, pos_host), mesh=mesh_xy,
        sym_spheres=(None if k_star is None else k_star.sym_spheres),
        orbits=(None if k_star is None else k_star.orbits))
    if "basis" in sharded_captured and "kernel" in sharded_captured:
        basis_sh, k_sh = sharded_captured["basis"], sharded_captured["kernel"]
        if kernels_unused is not k_sh:
            safe_delete(kernels_unused)
    else:
        # Fused Wyckoff path returns small-cell (n_atoms, ...) directly -> shard immediately.
        basis_sh = _shard_atoms_np(basis.basis)
        k_sh = _shard_atoms_np(np.moveaxis(np.asarray(kernels_unused, dtype=np.float64), 2, 0))
        safe_delete(basis.basis, kernels_unused)
    ax_pg, n_pg_est, n_blk_est = choose_plane_blocks(grid, int(n_sets), axis=g_axis)
    atoms_sh = build_sharded_atoms(
        index_host, basis_sh, counts_all, mesh_xy,
        grid=grid, n_atoms=share.n_atoms, axis=ax_pg,
        n_blk=n_blk_est, n_pg=n_pg_est, basis_is_sharded=True,
    )
    wyckoff_basis_reps = None
    if gather_wyckoff_reps and k_star is not None and k_star.orbits is not None and len(k_star.orbits.reps) > 0:
        reps_dev = device_put_process_local(
            np.asarray(k_star.orbits.reps, dtype=np.int32), NamedSharding(mesh_xy, P()))
        wyckoff_basis_reps = np.asarray(
            _gather_wyckoff_reps_program(mesh_xy)(basis_sh, reps_dev), dtype=np.float64)
        safe_delete(reps_dev)
    return atoms_sh, k_sh, atom_states, left_out, wyckoff_basis_reps


def _release_handoff_base(base_crystal: Crystal, keep: Crystal | None = None) -> None:
    """Release arrays on ``base_crystal`` that were not transferred onto ``keep``."""
    from common.collectives import is_host_spill
    from common.host_spill import release_spill_tree, safe_delete

    if keep is None:
        if callable(getattr(base_crystal, "release", None)):
            base_crystal.release()
        return
    if base_crystal.sets:
        safe_delete(*(a for s in base_crystal.sets for a in (s.theta, s.constant, s.kernel)))
        base_crystal.sets = []
    if base_crystal.atoms is not None and base_crystal.atoms is not keep.atoms:
        release_spill_tree(base_crystal.atoms, is_leaf=is_host_spill)
    base_crystal.atoms = None
    if base_crystal.atom_states is not None and base_crystal.atom_states is not keep.atom_states:
        ast_b = base_crystal.atom_states
        release_spill_tree((ast_b.g, ast_b.fold, ast_b.c), is_leaf=is_host_spill)
    base_crystal.atom_states = None
    ham_b, ham_k = base_crystal.hamiltonian, keep.hamiltonian
    if isinstance(ham_b, btm.Hamiltonian):
        if ham_k is None or ham_b.v_scf is not ham_k.v_scf:
            safe_delete(ham_b.v_scf)
        if ham_b.projectors is not None and (ham_k is None or ham_b.projectors is not ham_k.projectors):
            release_spill_tree(ham_b.projectors, is_leaf=is_host_spill)
        if ham_b.g_cart is not None and (ham_k is None or ham_b.g_cart is not ham_k.g_cart):
            safe_delete(ham_b.g_cart)
    base_crystal.hamiltonian = None
    if base_crystal.g_tables is not None and base_crystal.g_tables is not keep.g_tables:
        release_spill_tree(base_crystal.g_tables, is_leaf=is_host_spill)
    base_crystal.g_tables = None
    if base_crystal.blocks is not None and hasattr(base_crystal.blocks, "release_device_cache"):
        base_crystal.blocks.release_device_cache()


def build_crystal(wfn, meta, config, levels: Levels, *, mesh_xy, receipt, sym=None,
                  kernel_tol: float = _KERNEL_TOL,
                  handoff_base: Crystal | None = None,
                  keep_ground_cache: bool = False,
                  vnl_derivatives: bool = False,
                  keep_own_atoms: bool = False):
    """Potential of the WFN's own density, projectors, G-sharded tables; and the test of all three.

    When ``handoff_base`` is supplied, takes ownership of it and builds set-1 (``levels.window``)
    tables, sphere kernels, and ``AtomStates`` reusing its ``v_scf`` (and ``projectors`` /
    ``g_grid`` / ``g_tables`` when symmetry permits) without recomputing density or DFT potential.
    ``kernel_tol``: relative orbital weight the atomic bases may drop.  Moments are off by about as
    much, their derivatives by its square root.

    When ``keep_ground_cache=True`` (used by :class:`gw.forces.preparation.Preparation`), returns
    ``(crystal, ForceGroundCache)`` parking host-side ground-state artifacts for ``MeanField`` and
    ``Closure`` with zero extra GPU HBM while keeping :class:`Crystal` itself unchanged.
    """
    from common.collectives import gather_to_host, is_host_spill
    from common.host_spill import release_spill_tree, safe_delete
    from psp.pseudos import load_pseudopotentials_agreed
    from psp.species import extract_species
    from psp.vnl_ops import build_vnl_setup

    ranks, p_sz = process_world(mesh_xy), int(mesh_xy.size)
    n_k, ns = int(levels.energy.shape[0]), int(wfn.nspinor)
    base_dir = getattr(config, "input_dir", None) or "."
    is_handoff = handoff_base is not None

    ham_base = handoff_base.hamiltonian if is_handoff else None
    v_scf_base = ham_base.v_scf if is_handoff else None
    proj_base = ham_base.projectors if is_handoff else None
    g_cart_base = ham_base.g_cart if is_handoff else None
    g_tables_base = handoff_base.g_tables if is_handoff else None

    v_scf = v_scf_base
    projectors = proj_base
    g_cart_dev = g_cart_base
    g_grid = handoff_base.g_grid if is_handoff else None
    g_tables = g_tables_base
    table = k_sh = atoms_sh = atom_states = wyckoff_basis_reps = blocks = None
    ground_cache: ForceGroundCache | None = None
    try:
        if is_handoff:
            if levels.window is None:
                raise ValueError("build_crystal(handoff_base=...) requires levels.window")
            grid = tuple(int(v) for v in handoff_base.grid)
            n_r = int(np.prod(grid))
            cart = (
                np.asarray(handoff_base._cart_host, dtype=np.float64)
                if handoff_base._cart_host is not None
                else np.asarray(here(ham_base.cart), dtype=np.float64)
            )
            g_cart_dev = g_cart_base if g_cart_base is not None else btm.box_momenta_device(grid, cart)
            long_waves = float(handoff_base.long_waves)
            has_nonlocal = proj_base is not None
            n_at_total = int(proj_base.n_atoms) if isinstance(proj_base, ShardedProjectors) else (
                int(proj_base.index.shape[0]) if has_nonlocal else 0
            )
            n_s_est = int(proj_base.index.shape[1]) if has_nonlocal else 0
            n_at_pad_est = (-(-n_at_total // ranks) * ranks) if has_nonlocal else 0
            pseudos = species_list = slab = laps = None
        else:
            from file_io.qe_save_reader import dft_sys_dim
            from psp.dft_scalars import spin_degeneracy_factor
            from psp.operator_checks import validate_operator_inputs, validate_pbe_hamiltonian_inputs
            from psp.scf_potential import build_dft_potentials
            from vcoul import CoulombGeometry

            laps = [time.monotonic()]
            pseudos, _ = load_pseudopotentials_agreed(
                getattr(config, "_pseudo_dir", None) or base_dir, base_dir, mesh=mesh_xy)
            dft_dim = int(dft_sys_dim(wfn, fallback=int(meta.sys_dim)))
            validate_pbe_hamiltonian_inputs(
                wfn, pseudos, dft_dim=dft_dim, require_nonmagnetic=True, mesh=mesh_xy,
                gate="w_band_tail_hamiltonian", fix="set w_band_tail = false",
            )
            slab = validate_operator_inputs(pseudos, wfn, dft_dim, caller="band tail").truncation_2d
            grid = tuple(int(n) for n in meta.fft_grid)
            n_r = int(np.prod(grid))
            cart = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)
            long_waves = 0.5 * float(np.sqrt(wfn.ecutwfc))
            species_list = extract_species(pseudos)
            has_nonlocal = any(int(sp.n_proj) > 0 for sp in species_list)
            n_at_total = int(len(wfn.atom_types))
            if has_nonlocal and n_at_total > 0:
                avec = _lattice_bohr_for(wfn, cart)
                radii_est = _sphere_radii(
                    wfn, pseudos, np.asarray(wfn.atom_crys, float), avec,
                    warn=False, species_list=species_list, atom_z=wfn.atom_types)
                n_at_pad_est = -(-n_at_total // ranks) * ranks
                n_s_est = min(n_r, max(1, int(np.ceil(
                    (4.0 / 3.0) * np.pi * float(radii_est.max()) ** 3
                    / max(float(wfn.cell_volume), 1.0e-12) * n_r))))
            else:
                n_at_pad_est, n_s_est = 0, 0
        per_orbital_bytes = 16.0 * (_FUNCTIONS_PER_ORBITAL * n_r + 2 * n_at_pad_est * n_s_est) * ns

        k_star, k_spec, k_star_reason = _resolve_band_tail_k_star(wfn, levels, grid, sym)
        receipt.update(
            k_star_used=bool(k_star is not None),
            nk_star=(int(k_star.wfn_rows.size) if k_star is not None else n_k),
            nk_full=n_k,
        )
        if k_star is None and k_star_reason:
            receipt["k_star_fallback_reason"] = k_star_reason
        need_spatial_sym = bool(k_star is not None and k_star.needs_spatial_sym)

        energy_use = levels.energy[k_star.rep_full_k] if k_star is not None else levels.energy
        blocks = load_orbital_blocks(
            wfn, energy_use, mesh=mesh_xy, grid=grid, per_orbital_bytes=per_orbital_bytes,
            k_spec=k_spec)
        k_chunk = blocks.k_chunk_size(blocks.n_bands)

        share = own = index_host = pos_host = counts_all = None
        if not is_handoff:
            laps.append(time.monotonic())
            spin_deg = spin_degeneracy_factor(wfn)
            if k_star is not None:
                scf_occ = levels.scf_occupation[k_star.rep_full_k]
                kweights = np.asarray(k_star.star_counts, dtype=np.float64) / float(k_star.nk_full)
            else:
                scf_occ = levels.scf_occupation
                kweights = np.full(n_k, 1.0 / float(n_k), dtype=np.float64)
            rho = _compute_density_via_qsgw(
                blocks, scf_occ, kweights, wfn=wfn, mesh_xy=mesh_xy, grid=grid,
                spin_deg=spin_deg, k_star=k_star, k_chunk=k_chunk,
            )
            rho_host = np.asarray(here(rho), dtype=np.float64) if keep_ground_cache else None
            g_cart_dev = btm.box_momenta_device(grid, cart)
            dft_kw = dict(
                truncation_2d=slab, build_vnl=False,
                species_list=species_list,
                G_cart=jnp.moveaxis(g_cart_dev.reshape(3, *grid), 0, -1),
            )
            if keep_ground_cache:
                dft_kw["return_core"] = True
            dft_res = build_dft_potentials(wfn, pseudos, here(rho), **dft_kw)
            safe_delete(rho)
            keep_v_loc = bool(
                keep_ground_cache
                and str(getattr(getattr(config, "forces", None), "energy_pseudos", "") or "").strip()
            )
            if keep_ground_cache and len(dft_res) >= 5:
                v_scf, v_loc_dev, _, core_dev, core_g_dev = dft_res
                has_core = True
                v_loc_host = np.asarray(v_loc_dev, dtype=np.float64) if keep_v_loc else None
                core_host = None if core_dev is None else np.asarray(core_dev, dtype=np.float64)
                core_g_host = None if core_g_dev is None else np.asarray(core_g_dev, dtype=np.complex128)
                safe_delete(v_loc_dev, core_dev, core_g_dev)
            else:
                v_scf = dft_res[0]
                v_loc_dev = dft_res[1] if len(dft_res) > 1 else None
                v_loc_host = (
                    np.asarray(v_loc_dev, dtype=np.float64)
                    if (keep_v_loc and v_loc_dev is not None)
                    else None
                )
                safe_delete(v_loc_dev)
                has_core = False
                core_host = core_g_host = None
            if need_spatial_sym:
                from symmetry_maps import symmetrize_scalar_fft_field
                # Project out even-box Nyquist-plane asymmetry in V_loc/V_xc so H = p^2 + V_scf + V_NL
                # and nonlocal powers h_0^{1,2} beta are strictly space-group invariant.
                v_scf = symmetrize_scalar_fft_field(v_scf, k_star.sym)
            timing.stage_wait(v_scf)
            laps.append(time.monotonic())

            setup = build_vnl_setup(
                wfn, pseudos=pseudos, nspinor=ns,
                derivatives=bool(vnl_derivatives),
                build_compact=bool(keep_ground_cache),
                species_list=species_list, q_max=1.02 * np.sqrt(4.0 * float(wfn.ecutwfc)))
            proj_cache = None
            if int(setup.total_R) > 0:
                share = _Share.of(int(setup.atom_tau.shape[0]), mesh_xy)
                proj_res = _build_projectors(
                    wfn, pseudos, setup, share, v_scf - levels.top_ry, grid=grid, cart=cart,
                    g_cart_dev=g_cart_dev, mesh=mesh_xy, species_list=species_list, k_star=k_star,
                    keep_cache=bool(keep_ground_cache))
                if keep_ground_cache:
                    (projectors, own, found, orbits, sym_spheres,
                     index_host, pos_host, counts_all, proj_cache) = proj_res
                else:
                    (projectors, own, found, orbits, sym_spheres,
                     index_host, pos_host, counts_all) = proj_res
                if k_star is not None and orbits is not None:
                    k_star = replace(k_star, orbits=orbits, sym_spheres=sym_spheres)
                receipt.update(found)
            if keep_ground_cache:
                if keep_own_atoms and own is not None:
                    b_host_own = (
                        proj_cache["b_own_host"]
                        if (proj_cache and "b_own_host" in proj_cache and not jnp.iscomplexobj(own.b))
                        else np.asarray(own.b)
                    )
                    c_host_own = (
                        proj_cache["c_own_host"]
                        if (
                            proj_cache
                            and "c_own_host" in proj_cache
                            and tuple(proj_cache["c_own_host"].shape) == tuple(own.c.shape)
                            and int(own.c.shape[2]) == 1
                        )
                        else np.asarray(own.c)
                    )
                    own_host = btm.OwnAtoms(
                        own.numbers,
                        np.array(own.index, dtype=np.int32, copy=True),
                        np.array(own.position, dtype=np.float64, copy=True),
                        b_host_own,
                        c_host_own,
                    )
                else:
                    own_host = None
                ground_cache = ForceGroundCache(
                    species_list=list(species_list),
                    slab=bool(slab),
                    rho_host=rho_host,
                    v_loc_host=v_loc_host,
                    core_host=core_host,
                    core_g_host=core_g_host,
                    has_core=has_core,
                    setup=setup,
                    own_atoms=own_host,
                    index_host=(np.array(index_host, dtype=np.int32, copy=True) if (keep_own_atoms and index_host is not None) else None),
                    pos_host=(np.array(pos_host, dtype=np.float64, copy=True) if (keep_own_atoms and pos_host is not None) else None),
                    counts_all=(np.array(counts_all, dtype=np.int32, copy=True) if (keep_own_atoms and counts_all is not None) else None),
                    **(proj_cache or {}),
                )
            ham = btm.Hamiltonian(g_cart_dev, jnp.asarray(cart), v_scf, projectors)
            laps.append(time.monotonic())
        else:
            if need_spatial_sym:
                from symmetry_maps import symmetrize_scalar_fft_field
                v_scf = symmetrize_scalar_fft_field(v_scf_base, k_star.sym)
            if has_nonlocal:
                pseudos, _ = load_pseudopotentials_agreed(
                    getattr(config, "_pseudo_dir", None) or base_dir, base_dir, mesh=mesh_xy)
                species_list = extract_species(pseudos)
                setup = build_vnl_setup(
                    wfn, pseudos=pseudos, nspinor=ns, derivatives=False, build_compact=False,
                    species_list=species_list, q_max=1.02 * np.sqrt(4.0 * float(wfn.ecutwfc)))
                share = _Share.of(int(setup.atom_tau.shape[0]), mesh_xy)
                if need_spatial_sym or not isinstance(proj_base, ShardedProjectors):
                    (projectors, own, found, orbits, sym_spheres,
                     index_host, pos_host, counts_all) = _build_projectors(
                        wfn, pseudos, setup, share, v_scf - levels.top_ry, grid=grid, cart=cart,
                        g_cart_dev=g_cart_dev, mesh=mesh_xy, species_list=species_list, k_star=k_star)
                    if k_star is not None and orbits is not None:
                        k_star = replace(k_star, orbits=orbits, sym_spheres=sym_spheres)
                    receipt.update(found)
                else:
                    n_at = int(proj_base.n_atoms)
                    index_host = np.asarray(gather_to_host(proj_base.index), dtype=np.int32)[:n_at]
                    pos_cand = handoff_base.atom_positions_for_waves()
                    pos_host = (
                        np.asarray(gather_to_host(proj_base.position), dtype=np.float64)[:n_at]
                        if pos_cand is None else np.asarray(pos_cand, dtype=np.float64)[:n_at]
                    )
                    counts_all = np.asarray(gather_to_host(proj_base.counts), dtype=np.int32)[:n_at]
                    own_arr = np.array([a if a is not None else -1 for a in share.own], dtype=np.int32)
                    valid, safe = own_arr >= 0, np.maximum(own_arr, 0)
                    _, own = _compute_own_atoms(
                        setup, share, v_scf - levels.top_ry, grid=grid, cart=cart,
                        g_cart_dev=g_cart_dev,
                        indices_own_arr=np.where(valid[:, None], index_host[safe], np.int32(0)),
                        pos_own_arr=np.where(valid[:, None, None], pos_host[safe], 0.0),
                        counts_own_arr=np.where(valid, counts_all[safe], 0).astype(np.int32),
                        ecutwfc=float(wfn.ecutwfc), mesh=mesh_xy,
                    )
            ham = btm.Hamiltonian(g_cart_dev, ham_base.cart, v_scf, projectors)

        # Build canonical S_{2 zeta} G-space grid and alias-free flag before tables() so every run
        # reduces/streams directly into compressed O(N_{2z}/P) sharded theta_G (42 or 65 ch)!
        alias_free = is_alias_free_wfn_grid(
            blocks.index, grid, sym=(k_star.sym if need_spatial_sym else None))
        if ground_cache is not None and keep_own_atoms:
            ground_cache.alias_free = bool(alias_free)
        if (not is_handoff) or need_spatial_sym or g_grid is None or g_tables is None:
            g_grid = S2ZetaGrid.from_cutoff(
                grid, cart, _resolve_ecut_zeta_ry(config, wfn), p_sz, long_waves=long_waves,
                sym=(k_star.sym if need_spatial_sym else None))
            g_tables = g_grid.device_tables(mesh_xy)

        n_padded = None if share is None else len(share.places) * ranks
        sets_raw = [levels.window] if is_handoff else levels.sets
        sets_use = ([s[k_star.rep_full_k] * k_star.star_counts[:, None] for s in sets_raw]
                    if k_star is not None else sets_raw)
        nk_norm = k_star.nk_full if k_star is not None else n_k

        if is_handoff:
            table, _, u = blocks.tables(
                sets_use, ham, n_at_padded=n_padded, return_diag=False, u_on_device=True,
                nk_norm=nk_norm, g_grid=g_grid, g_tables=g_tables, alias_free=alias_free,
                k_chunk=k_chunk)
        else:
            table, spill, u, diag_abs, diag_sq, local_res_arr = blocks.tables(
                sets_use, ham, n_at_padded=n_padded, return_diag=True, return_local_res=True,
                u_on_device=True, nk_norm=nk_norm, g_grid=g_grid, g_tables=g_tables,
                alias_free=alias_free, k_chunk=k_chunk)
        if need_spatial_sym:
            from symmetry_maps import symmetrize_band_tail_theta_g
            table_sym = symmetrize_band_tail_theta_g(
                table, k_star.sym, grid, g_tables.g_int, g_tables.partner_loc,
                valid=g_tables.valid, mesh=mesh_xy, n_2z_pad=g_grid.n_2z_pad)
            if table_sym is not table:
                safe_delete(table)
            table = table_sym
        # Release resident psi_G right after tables() finishes so HBM is freed for sphere_kernels & W!
        blocks.release_device_cache()
        if not is_handoff:
            timing.stage_wait(table)
            laps.append(time.monotonic())

        if share is not None:
            orbitals = (blocks.k_crys, blocks.k_of, blocks.per_slot(energy_use), u)
            atoms_sh, k_sh, atom_states, left_out, wyckoff_basis_reps = shard_atoms_and_sphere_kernels(
                orbitals=orbitals, own=own, share=share, n_r=n_r, e_ref=levels.top_ry,
                weights=blocks.per_slot(np.stack(sets_use)) / nk_norm,
                unit=levels.edge_ry, tol=float(kernel_tol), band_of=blocks.band_of,
                index_host=index_host, pos_host=pos_host, counts_all=counts_all,
                grid=grid, n_sets=len(sets_raw), g_axis=g_grid.axis,
                mesh_xy=mesh_xy, k_star=k_star, gather_wyckoff_reps=True,
            )
            del u, orbitals
            receipt.update(sphere_rank=int(atoms_sh.rank), orbital_weight_left_out=left_out)
            if not left_out <= 10.0 * float(kernel_tol):
                raise ValueError(
                    f"GATE w_band_tail_orbitals: got: {left_out:.1e} of the orbital weight on a "
                    f"projector sphere left out; want: below {10.0 * float(kernel_tol):g}; why: the local "
                    "basis is too small for these orbitals; fix: add a larger set to "
                    "band_tail_moments._SIZES.")
        if not is_handoff:
            laps.append(time.monotonic())
            # <psi | H - eps | psi> = 0 state by state; its sum and per-band RMS must vanish.
            electrons = max(float(levels.occupation.sum()) / n_k, 1.0e-12)
            local_res = float(local_res_arr[0])
            nonlocal_ = (
                0.0 if atoms_sh is None
                else float(np.asarray(_crystal_nonlocal_energy_g_program(mesh_xy)(atoms_sh.basis, k_sh)))
            )
            residual = (local_res + nonlocal_) / electrons
            abs_residual = max(float(diag_abs[0]), 0.0) / electrons
            rms_residual = float(np.sqrt(max(float(diag_sq[0]), 0.0) / electrons))
            receipt["seconds"].update(zip(
                ("  read orbitals", "  potential", "  projectors", "  tables", "  atom kernels"), np.diff(laps)))
            receipt.update(
                hamiltonian_residual_ry=residual, hamiltonian_residual_abs_ry=abs_residual,
                hamiltonian_residual_rms_ry=rms_residual, nonlocal_energy_ry=nonlocal_ / electrons,
                orbital_remainder_ry=float(np.sqrt(max(float(spill[0]), 0.0) / electrons)))
            tol_ry = _HAMILTONIAN_TOL * levels.edge_ry
            if not abs(residual) <= tol_ry or not rms_residual <= 2.0 * tol_ry:
                raise ValueError(
                    f"GATE w_band_tail_hamiltonian: got: mean <H - eps> = {residual:.2e} Ry, RMS = "
                    f"{rms_residual:.2e} Ry per occupied band; want: mean below {tol_ry:.2g} and RMS "
                    f"below {2.0 * tol_ry:.2g}; why: the rebuilt DFT Hamiltonian is not the one of the "
                    "WFN: a k grid much coarser than that of the SCF run, another pseudopotential, or +U; "
                    "fix: a denser k grid, the pseudopotentials of the DFT run, or w_band_tail = false.")
            if abs_residual > _START_TOL_RY:
                log.warning(
                    "the orbitals of the WFN do not belong to the density behind their energies",
                    extra=message(
                        "w_band_tail_start",
                        found=("mean |<H - eps>|, RMS",
                               f"{abs_residual:.2e}, {rms_residual:.2e} Ry (signed mean {residual:.2e} Ry)"),
                        needs=f"mean |<H - eps>| <= {_START_TOL_RY:.0e} Ry",
                        fix="iterate the DFT run to self-consistency with this filling and k grid; GW takes its "
                            "Hartree potential from the orbitals, so single levels can be wrong by far more"))

        sets = build_orbital_sets_g(
            table, k_sh, atoms_sh, g_grid, g_tables,
            mesh=mesh_xy, long_waves=long_waves, alias_free=alias_free,
            theta_is_g=True, kernels_sharded=(atoms_sh is not None),
        )
        safe_delete(table)
        table = None
        receipt.update(
            theta_g_channels=(btf.THETA_COMPRESSED_42 if alias_free else btf.THETA_COMPRESSED_65),
            theta_g_n_modes=int(g_grid.n_2z), theta_g_alias_free=bool(alias_free),
        )
        out_crystal = Crystal(
            grid=grid, levels=levels, blocks=blocks, hamiltonian=ham, atoms=atoms_sh, sets=sets,
            atom_states=atom_states, long_waves=long_waves, k_star=k_star, g_grid=g_grid,
            g_tables=g_tables, _atom_positions_host=pos_host, _wyckoff_basis_reps=wyckoff_basis_reps,
            _cart_host=cart.copy(),
        )
    except BaseException:
        if ground_cache is not None:
            ground_cache.release()
        if is_handoff:
            safe_delete(table, k_sh)
            if v_scf is not v_scf_base:
                safe_delete(v_scf)
            if g_cart_dev is not g_cart_base:
                safe_delete(g_cart_dev)
            if projectors is not proj_base:
                release_spill_tree(projectors, is_leaf=is_host_spill)
            if g_tables is not g_tables_base:
                release_spill_tree(g_tables, is_leaf=is_host_spill)
            if atoms_sh is not None:
                release_spill_tree(atoms_sh, is_leaf=is_host_spill)
            if atom_states is not None:
                release_spill_tree((atom_states.g, atom_states.fold, atom_states.c), is_leaf=is_host_spill)
            if blocks is not None and hasattr(blocks, "release_device_cache"):
                blocks.release_device_cache()
            _release_handoff_base(handoff_base)
        raise

    if is_handoff:
        _release_handoff_base(handoff_base, keep=out_crystal)
    if keep_ground_cache:
        return out_crystal, ground_cache
    return out_crystal
