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
    Atoms, S2ZetaDeviceTables, S2ZetaGrid, ShardedAtoms,
    build_orbital_sets_g, build_sharded_atoms, choose_plane_blocks,
    is_alias_free_wfn_grid,
)
from .band_tail_orbitals import (
    OrbitalBlocks, ShardedProjectors, load_orbital_blocks, process_world,
    sharded_projectors_from_own,
)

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
    energy, f, _, _, census = response_weights(wfns, meta)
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

    def local(b_reps, rep_idx_own, perm_own, live_own):
        out = jax.vmap(lambda ri, pm: b_reps[ri, pm, :])(rep_idx_own, perm_own)
        return jnp.where(live_own[:, None, None], out, 0.0)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(), P(("x", "y"),), P(("x", "y"), None), P(("x", "y"),)),
        out_specs=P(("x", "y"), None, None), check_vma=False,
    ))


def _reconstruct_wyckoff_basis_sharded(
    basis_reps_host: np.ndarray,
    orbits,
    sym_spheres,
    *,
    n_atoms: int,
    mesh,
) -> jax.Array:
    """Rebuild ``O(N_at/P)`` sharded ``atoms.basis`` directly on device from ``basis_reps_host``."""
    from common.collectives import device_put_process_local

    p_sz = int(mesh.size)
    n_at = int(n_atoms)
    n_at_pad = max(p_sz, -(-n_at // p_sz) * p_sz)
    n_s = int(basis_reps_host.shape[1])
    rep_map = {int(a0): ri for ri, a0 in enumerate(orbits.reps)}
    rep_idx_np = np.zeros(n_at_pad, dtype=np.int32)
    perm_np = np.zeros((n_at_pad, n_s), dtype=np.int32)
    live_np = np.zeros(n_at_pad, dtype=bool)
    for a in range(n_at):
        a0 = int(orbits.rep_of_atom[a])
        t_op = int(orbits.op_from_rep[a])
        rep_idx_np[a] = rep_map[a0]
        perm_np[a] = sym_spheres.perm[t_op, a, :]
        live_np[a] = True
    b_reps_dev = device_put_process_local(
        np.ascontiguousarray(basis_reps_host, dtype=np.float64), NamedSharding(mesh, P()))
    ri_dev = device_put_process_local(rep_idx_np, NamedSharding(mesh, P(("x", "y"),)))
    pm_dev = device_put_process_local(perm_np, NamedSharding(mesh, P(("x", "y"), None)))
    lv_dev = device_put_process_local(live_np, NamedSharding(mesh, P(("x", "y"),)))
    return _expand_wyckoff_basis_program(mesh)(b_reps_dev, ri_dev, pm_dev, lv_dev)


@lru_cache(maxsize=4)
def _gather_wyckoff_reps_program(mesh):
    """Gather ONLY the ``n_reps`` Wyckoff representative basis rows from sharded ``(n_at_pad, n_s, r)``."""
    from jax import lax, shard_map
    from lxkit import ordered_psum

    def local(basis_own, rep_atoms):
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
        local, mesh=mesh,
        in_specs=(P(("x", "y"), None, None), P()),
        out_specs=P(), check_vma=False,
    ))


@dataclass
class Crystal:
    """What the closure moments need that does not depend on q.

    In Arch P-G, ``sets`` are G-sharded :class:`OrbitalSetG` (``O(N_{2z}/P)``), ``atoms`` are
    sharded :class:`ShardedAtoms` (``O(N_at/P)``), ``hamiltonian.projectors`` are sharded
    :class:`ShardedProjectors` (``O(N_at/P)``), and ``blocks`` hold **0 host orbital bytes**.
    Legacy replicated :class:`Atoms` / :class:`OrbitalSet` / :class:`btm.Projectors` remain
    supported seamlessly for backward-compatible unit tests.
    """

    grid: tuple
    levels: Levels
    blocks: OrbitalBlocks
    hamiltonian: btm.Hamiltonian | None
    atoms: Atoms | ShardedAtoms | None
    sets: list
    atom_states: btm.AtomStates | None
    #: Up to this momentum the sum rule for a constant potential is enforced: half the
    #: cutoff momentum.  Products of an orbital with what lies beyond the cutoff are
    #: shorter waves than that.
    long_waves: float
    #: Optional read-only host copies of immutable host-originated arrays keyed by id(dev_arr),
    #: allowing ``to_host()`` to skip redundant D2H copies while preserving two-phase deletion.
    _host_cache: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    #: Optional IBZ k-star symmetry metadata when orbitals/tables/spheres were built on the star wedge.
    k_star: BandTailKStar | None = None
    #: Arch P-G canonical S_{2 zeta} G-space grid and device tables (None for legacy R-space crystals).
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
        if isinstance(self.atoms, Atoms) and self.atoms.position is not None:
            pos = np.asarray(here(self.atoms.position), dtype=np.float64)
            return None if int(pos.shape[0]) == 0 else pos
        if (isinstance(self.hamiltonian, btm.Hamiltonian)
                and isinstance(self.hamiltonian.projectors, ShardedProjectors)):
            from common.collectives import gather_to_host
            n_at = int(self.hamiltonian.projectors.n_atoms)
            if n_at == 0:
                return None
            pos = np.asarray(gather_to_host(self.hamiltonian.projectors.position), dtype=np.float64)[:n_at]
            self._atom_positions_host = pos
            return pos
        return None

    def park_host_bytes(self, mesh_xy) -> float:
        """Exact per-local-device host bytes that :meth:`to_host` will park for Stage 2."""
        from common.collectives import is_host_spill
        from common.host_spill import spill_tree_host_bytes

        n_loc = max(1, len(mesh_xy.local_devices)) if mesh_xy is not None else 1
        p_sz = max(1, int(mesh_xy.size)) if mesh_xy is not None else 1

        def _leaf_bytes(leaf, *, seen: set[int]) -> float:
            if leaf is None or id(leaf) in seen:
                return 0.0
            seen.add(id(leaf))
            if isinstance(leaf, jax.Array):
                if leaf.is_deleted():
                    return 0.0
                sh = getattr(leaf, "sharding", None)
                if sh is not None and hasattr(sh, "shard_shape"):
                    return float(int(np.prod(sh.shard_shape(leaf.shape))) * np.dtype(leaf.dtype).itemsize)
                return float(leaf.nbytes) / float(p_sz)
            if is_host_spill(leaf):
                return float(spill_tree_host_bytes(leaf, is_leaf=is_host_spill)) / float(n_loc)
            if isinstance(leaf, np.ndarray):
                return float(leaf.nbytes) / float(n_loc)
            return 0.0

        seen: set[int] = set()
        total = 0.0
        if isinstance(self.hamiltonian, btm.Hamiltonian):
            # g_cart is dropped on to_host() and recomputed on to_device().
            for leaf in jax.tree.leaves((self.hamiltonian.cart, self.hamiltonian.v_scf, self.hamiltonian.projectors),
                                        is_leaf=is_host_spill):
                total += _leaf_bytes(leaf, seen=seen)
        elif self.hamiltonian is not None:
            for leaf in jax.tree.leaves(self.hamiltonian, is_leaf=is_host_spill):
                total += _leaf_bytes(leaf, seen=seen)
        if isinstance(self.atoms, ShardedAtoms):
            # slabs and cover_sharded are dropped on to_host(); Wyckoff drops basis in favor of basis_reps.
            keep_atoms = (
                (self.atoms.index, self.atoms.counts)
                if self._wyckoff_basis_reps is not None
                else (self.atoms.index, self.atoms.basis, self.atoms.counts)
            )
            for leaf in jax.tree.leaves(keep_atoms, is_leaf=is_host_spill):
                total += _leaf_bytes(leaf, seen=seen)
            if self._wyckoff_basis_reps is not None:
                total += float(np.asarray(self._wyckoff_basis_reps).nbytes) / float(n_loc)
        elif self.atoms is not None:
            for leaf in jax.tree.leaves(self.atoms, is_leaf=is_host_spill):
                total += _leaf_bytes(leaf, seen=seen)
        if self.atom_states is not None:
            for leaf in jax.tree.leaves((self.atom_states.g, self.atom_states.fold, self.atom_states.c),
                                        is_leaf=is_host_spill):
                total += _leaf_bytes(leaf, seen=seen)
            total += float(np.asarray(self.atom_states.shift).nbytes) / float(n_loc)
        if self.blocks is not None and self.blocks.own:
            total += sum(float(np.asarray(c).nbytes) for _, c in self.blocks.own) / float(n_loc)
        return total

    def release(self) -> None:
        """Delete all GPU arrays (and any spilled host buffers) without a D2H copy."""
        from common.collectives import is_host_spill
        from common.host_spill import release_spill_tree

        release_spill_tree(
            (self.sets, self.hamiltonian, self.atoms, self.g_tables),
            is_leaf=is_host_spill,
        )
        if self.atom_states is not None:
            release_spill_tree(
                (self.atom_states.g, self.atom_states.fold, self.atom_states.c),
                is_leaf=is_host_spill,
            )
        self.sets = []
        self.hamiltonian = None
        self.atoms = None
        self.atom_states = None
        self.k_star = None
        self.g_grid = None
        self.g_tables = None
        self._atom_positions_host = None
        self._wyckoff_basis_reps = None
        self._cart_host = None
        self._host_cache.clear()
        if self.blocks is not None:
            if hasattr(self.blocks, "release_device_cache"):
                self.blocks.release_device_cache()
            self.blocks.own = []

    def to_host(self) -> int:
        """Free the devices for the W model via slim strip-chunked spill; return total host bytes.

        Drops ``sets``, ``g_tables``, ``hamiltonian.g_cart`` (recomputed on ``to_device``),
        ``atoms.slabs``/``cover_sharded``, and (under Wyckoff) ``atoms.basis`` in favor of tiny
        ``_wyckoff_basis_reps``.  Parks **0 bytes** for ``blocks`` in production.
        """
        from common.collectives import is_host_spill
        from common.host_spill import safe_delete, spill_tree_host_bytes, spill_tree_to_host

        sets_to_free = self.sets
        self.sets = []
        g_tables_to_free = self.g_tables
        self.g_tables = None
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
            if self.atoms.cover_sharded is not None:
                dropped_devs.extend(jax.tree.leaves(self.atoms.cover_sharded))
            if self.atoms.slabs is not None:
                dropped_devs.extend(jax.tree.leaves(self.atoms.slabs))
            keep_basis = self.atoms.basis
            if self._wyckoff_basis_reps is not None and self.atoms.basis is not None:
                if isinstance(self.atoms.basis, jax.Array):
                    dropped_devs.append(self.atoms.basis)
                keep_basis = None
            atoms_for_spill = ShardedAtoms(
                index=self.atoms.index,
                basis=keep_basis,
                counts=self.atoms.counts,
                cover_sharded=None,
                slabs=None,
                n_atoms=self.atoms.n_atoms,
                n_s=self.atoms.n_s,
                rank=self.atoms.rank,
                grid=self.atoms.grid,
                axis=self.atoms.axis,
                n_r_pad=0,
                m_cov_full=0,
            )

        # Substitute read-only host-cached leaves BEFORE one two-phase spill_tree_to_host across
        # (hamiltonian, atoms, atom_states), deferring all deletes (including sets, dropped leaves,
        # and cached wrappers sharing 1-local-device PJRT buffers) until every uncached leaf has spilled.
        host_cache = self._host_cache
        cached_devs: list[jax.Array] = []
        seen_cached: set[int] = set()

        def _sub_cached(leaf):
            if isinstance(leaf, jax.Array):
                cached = host_cache.get(id(leaf))
                if cached is not None:
                    if id(leaf) not in seen_cached:
                        seen_cached.add(id(leaf))
                        cached_devs.append(leaf)
                    return cached
            return leaf

        tree_sub = (jax.tree.map(_sub_cached, (ham_for_spill, atoms_for_spill), is_leaf=is_host_spill)
                    if host_cache else (ham_for_spill, atoms_for_spill))
        if self.atom_states is not None:
            (self.hamiltonian, self.atoms), (g_sp, fold_sp, c_sp) = spill_tree_to_host(
                (tree_sub, (self.atom_states.g, self.atom_states.fold, self.atom_states.c)),
                is_leaf=is_host_spill,
            )
            self.atom_states = btm.AtomStates(
                self.atom_states.own, g_sp, fold_sp, c_sp,
                self.atom_states.shift, self.atom_states.n_r,
            )
        else:
            self.hamiltonian, self.atoms = spill_tree_to_host(tree_sub, is_leaf=is_host_spill)
        self._host_cache.clear()
        safe_delete(
            *jax.tree.leaves(sets_to_free),
            *jax.tree.leaves(g_tables_to_free),
            *dropped_devs,
            *cached_devs,
        )

        parked = spill_tree_host_bytes((self.hamiltonian, self.atoms), is_leaf=is_host_spill)
        if self._wyckoff_basis_reps is not None:
            parked += int(np.asarray(self._wyckoff_basis_reps).nbytes)
        if self.blocks is not None and self.blocks.own:
            parked += sum(int(np.asarray(c).nbytes) for _, c in self.blocks.own)
        if self.atom_states is not None:
            parked += int(np.asarray(self.atom_states.shift).nbytes)
            parked += spill_tree_host_bytes(
                (self.atom_states.g, self.atom_states.fold, self.atom_states.c),
                is_leaf=is_host_spill,
            )
        return parked

    def to_device(self, mesh) -> None:
        """Restore ``hamiltonian``, ``atoms``, ``atom_states``, and rebuild ``g_cart``/``g_tables``."""
        from common.collectives import is_host_spill
        from common.host_spill import restore_tree_from_host

        ham, atoms = restore_tree_from_host(
            (self.hamiltonian, self.atoms), consume=True, is_leaf=is_host_spill)
        new_cache: dict[int, np.ndarray] = {}
        ham_seen: dict[int, jax.Array] = {}
        single_local = len(mesh.local_devices) == 1

        def _place_ham(leaf):
            if isinstance(leaf, np.ndarray):
                key = id(leaf)
                if key not in ham_seen:
                    arr = jnp.asarray(leaf)
                    ham_seen[key] = arr
                    new_cache[id(arr)] = leaf
                return ham_seen[key]
            return leaf

        atoms_seen: dict[int, jax.Array] = {}

        def _place_atoms(leaf):
            if isinstance(leaf, np.ndarray):
                key = id(leaf)
                if key not in atoms_seen:
                    # On 1-local-device ranks, wrap ham's device buffer zero-copy instead of duplicating H2D.
                    src = ham_seen[key] if (single_local and key in ham_seen) else leaf
                    arr = everywhere(src, mesh)
                    atoms_seen[key] = arr
                    new_cache[id(arr)] = leaf
                return atoms_seen[key]
            return leaf

        ham_restored = jax.tree.map(_place_ham, ham)
        if isinstance(ham_restored, btm.Hamiltonian) and ham_restored.g_cart is None:
            cart_np = (self._cart_host if self._cart_host is not None
                       else np.asarray(here(ham_restored.cart), dtype=np.float64))
            g_cart_new = btm.box_momenta_device(self.grid, cart_np)
            ham_restored = btm.Hamiltonian(
                g_cart_new, ham_restored.cart, ham_restored.v_scf, ham_restored.projectors)
        self.hamiltonian = ham_restored

        if isinstance(atoms, ShardedAtoms):
            # ShardedAtoms leaves were already restored with their exact P(("x","y"), ...) shardings.
            if (atoms.basis is None and self._wyckoff_basis_reps is not None
                    and self.k_star is not None and self.k_star.orbits is not None
                    and self.k_star.sym_spheres is not None):
                rebuilt_basis = _reconstruct_wyckoff_basis_sharded(
                    self._wyckoff_basis_reps, self.k_star.orbits, self.k_star.sym_spheres,
                    n_atoms=atoms.n_atoms, mesh=mesh,
                )
                atoms = ShardedAtoms(
                    index=atoms.index, basis=rebuilt_basis, counts=atoms.counts,
                    cover_sharded=atoms.cover_sharded, slabs=atoms.slabs,
                    n_atoms=atoms.n_atoms, n_s=atoms.n_s, rank=atoms.rank,
                    grid=atoms.grid, axis=atoms.axis,
                    n_r_pad=atoms.n_r_pad, m_cov_full=atoms.m_cov_full,
                )
            self.atoms = atoms
        else:
            self.atoms = jax.tree.map(_place_atoms, atoms)

        if self.g_grid is not None:
            self.g_tables = self.g_grid.device_tables(mesh)

        if self.atom_states is not None:
            g_d, fold_d, c_d = restore_tree_from_host(
                (self.atom_states.g, self.atom_states.fold, self.atom_states.c),
                consume=True, is_leaf=is_host_spill,
            )
            self.atom_states = btm.AtomStates(
                self.atom_states.own, g_d, fold_d, c_d,
                self.atom_states.shift, self.atom_states.n_r,
            )
        self._host_cache = new_cache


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
    k = np.asarray(kpts, dtype=np.float64)
    if k.ndim != 2 or k.shape[1] != 3 or k.shape[0] == 0:
        return False
    neg = np.mod(-k, 1.0)
    pos = np.mod(k, 1.0)
    diff = neg[:, None, :] - pos[None, :, :]
    diff -= np.rint(diff)
    return bool(np.all(np.min(np.max(np.abs(diff), axis=2), axis=1) <= tol))


def _resolve_band_tail_k_star(
    wfn, levels: Levels, grid: tuple[int, int, int], sym,
) -> tuple[BandTailKStar | None, object, str]:
    """Resolve whether band-tail can run on the IBZ k-star wedge; return ``(k_star, k_spec, reason)``."""
    if sym is None:
        return None, "full_bz", "sym is None"
    if getattr(sym, "parent_k_domain", None) == "full_bz":
        return None, "full_bz", "sym.parent_k_domain is 'full_bz'"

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

    unfolded = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    kvecs_w = np.asarray(kvecs_wedge, dtype=np.float64)
    rep_full_k = np.empty(int(nk_star), dtype=np.int32)
    for r_idx in range(int(nk_star)):
        members = np.flatnonzero(irr_idx_wedge == r_idx)
        if members.size == 0:
            return None, "full_bz", f"empty k-star {r_idx}"
        diffs = unfolded[members] - kvecs_w[r_idx][None, :]
        diffs -= np.rint(diffs)
        best = int(np.argmin(np.max(np.abs(diffs), axis=1)))
        rep_full_k[r_idx] = int(members[best])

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


def _build_projectors(wfn, pseudos, setup, share: _Share, v0, *, grid, cart,
                      g_cart_dev=None, mesh=None, species_list=None,
                      k_star: BandTailKStar | None = None):
    """All projectors on their spheres, and this rank's atoms for :func:`btm.sphere_kernels`."""
    from common.collectives import all_gather_processes, process_rank_world, reduce_scalar_processes
    n_r, avec = int(np.prod(grid)), _lattice_bohr_for(wfn, cart)
    tau = np.asarray(setup.atom_tau, dtype=np.float64)
    atom_z = getattr(setup, "atom_z", None)
    radii = _sphere_radii(wfn, pseudos, tau, avec, species_list=species_list, atom_z=atom_z)
    rows = _ProjectorRows.of(setup, grid, cart, 4.0 * float(wfn.ecutwfc))
    cells = np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid)

    orbits = None
    sym_spheres = None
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
        indices_own_arr = np.stack([
            index_host[a] if a is not None else np.zeros(n_s, dtype=np.int32)
            for a in share.own
        ], axis=0)
        pos_own_arr = np.stack([
            pos_host[a] if a is not None else np.zeros((n_s, 3), dtype=np.float64)
            for a in share.own
        ], axis=0)
        counts_own_arr = np.array([
            int(counts_all[a]) if a is not None else 0
            for a in share.own
        ], dtype=np.int32)
    else:
        # Agree any per-atom sphere_points refusal and max sphere size in ONE KV-store collective.
        points, sphere_err = [], None
        for a in share.own:
            try:
                points.append(btm.sphere_points(tau[a or 0], radii[a or 0], grid, avec))
            except ValueError as exc:
                if sphere_err is None:
                    sphere_err = str(exc)
                points.append((np.empty(0, np.int32), np.empty((0, 3), np.float64)))
        local_max_len = max((len(p[0]) for p in points), default=0)
        sphere_info = np.asarray(all_gather_processes(
            np.array([1 if sphere_err is not None else 0, local_max_len], dtype=np.int64)))
        if bool(np.any(sphere_info[:, 0] != 0)):
            raise ValueError(
                sphere_err or (
                    f"GATE band_tail_sphere: got: projector sphere of {float(radii.max()):.2f} bohr "
                    "overlaps its own periodic image on a peer rank; want: a sphere inside one cell; "
                    "why: the nonlocal kernel is built per atom; fix: use a larger cell, or set "
                    "w_band_tail = false."))
        n_s = int(np.max(sphere_info[:, 1]))
        indices_own, pos_own, counts_own = [], [], []
        for a, (idx, pos) in zip(share.own, points):
            pad, count = n_s - len(idx), 0 if a is None else len(idx)
            indices_own.append(np.pad(idx, (0, pad)))
            pos_own.append(np.pad(pos, ((0, pad), (0, 0))))
            counts_own.append(count)
        indices_own_arr = np.stack(indices_own, axis=0).astype(np.int32, copy=False)
        pos_own_arr = np.stack(pos_own, axis=0).astype(np.float64, copy=False)
        counts_own_arr = np.asarray(counts_own, dtype=np.int32)
        index_host = pos_host = counts_all = None

    if g_cart_dev is None:
        from vcoul import fft_box_g2
        t_dev = fft_box_g2(grid, bvec=cart, device=True)
    else:
        t_dev = jnp.sum(g_cart_dev * g_cart_dev, axis=0).reshape(grid)
    partner = btm._inversion_partner(cells, grid)
    if partner is not None:
        z_batch, couplings, inv_err_dev = rows.atoms_batch(share.own, partner=partner)
        if mesh is not None:
            inv_err = float(btm._process_reduce_device(inv_err_dev, mesh, "max"))
        else:
            inv_err = reduce_scalar_processes(float(inv_err_dev), op="max")
    else:
        z_batch, couplings = rows.atoms_batch(share.own)
        inv_err = 1.0
    # Agree inversion reality across ranks before pairing projectors (never disarms reality gate).
    z_is_real = inv_err <= 1.0e-10
    b_own_dev, c_own_dev = btm.nonlocal_powers_batch(
        z_batch, cells, couplings, v0, cart=cart,
        indices=indices_own_arr,
        counts=counts_own_arr,
        t=t_dev, z_is_real=z_is_real,
    )
    own = btm.OwnAtoms(tuple(share.own), indices_own_arr, pos_own_arr, b_own_dev, c_own_dev)

    if index_host is None:
        # Gather (index, pos, counts) in ONE packed rank-ordered all-gather instead of 4 separate
        # share.gather collectives (8 all_gather_processes / 5 XLA compiles), and assemble the tiny
        # couplings_host locally from rows (0 collectives).
        n_own = len(share.own)
        cols = 4 * n_s + 1
        packed_own = np.empty((n_own, cols), dtype=np.float64)
        packed_own[:, :n_s] = indices_own_arr
        packed_own[:, n_s:4 * n_s] = pos_own_arr.reshape(n_own, 3 * n_s)
        packed_own[:, 4 * n_s] = counts_own_arr
        ranks_w = process_world(mesh) if mesh is not None else int(process_rank_world()[1])
        if ranks_w <= 1:
            packed_all = packed_own[:share.n_atoms]
        else:
            from runtime.tiles import IO_STRIPE_BYTES
            col_chunk = max(1, int(IO_STRIPE_BYTES) // max(1, ranks_w * n_own * 8))
            if col_chunk >= cols:
                gathered = np.asarray(all_gather_processes(packed_own), dtype=np.float64)
                packed_all = gathered.reshape(ranks_w * n_own, cols)[:share.n_atoms]
            else:
                packed_all = np.empty((share.n_atoms, cols), dtype=np.float64)
                for c0 in range(0, cols, col_chunk):
                    c1 = min(c0 + col_chunk, cols)
                    g_sl = np.asarray(
                        all_gather_processes(np.ascontiguousarray(packed_own[:, c0:c1])),
                        dtype=np.float64,
                    )
                    packed_all[:, c0:c1] = g_sl.reshape(ranks_w * n_own, c1 - c0)[:share.n_atoms]
        index_host = np.ascontiguousarray(np.rint(packed_all[:, :n_s]).astype(np.int32))
        pos_host = np.ascontiguousarray(packed_all[:, n_s:4 * n_s].reshape(share.n_atoms, n_s, 3))
        counts_all = np.rint(packed_all[:, 4 * n_s]).astype(int)
    couplings_host = rows.all_couplings(share.n_atoms)
    beta_own_dev = b_own_dev[:, :rows.n_beta]
    if jnp.iscomplexobj(beta_own_dev):
        beta_own_dev = beta_own_dev.real
    c_max = float(np.max(np.abs(couplings_host))) if couplings_host.size else 0.0
    couplings_is_real = (
        c_max == 0.0 or float(np.max(np.abs(couplings_host.imag))) <= 1.0e-12 * c_max
    )

    if mesh is not None:
        # Build O(N_at / P) sharded projectors directly from each rank's own atoms (0 beta replication!).
        coup_own = np.stack([
            couplings_host[a] if a is not None else np.zeros_like(couplings_host[0])
            for a in share.own
        ], axis=0)
        projectors = sharded_projectors_from_own(
            indices_own_arr, pos_own_arr, beta_own_dev, coup_own, counts_own_arr,
            n_atoms=share.n_atoms, mesh=mesh, couplings_is_real=couplings_is_real,
        )
        max_overlap = _max_atom_projector_overlap_sharded(
            projectors, index_host, counts_all, n_r, mesh)
        host_refs: dict[int, np.ndarray] = {}
    else:
        cover_host = btm.cover_table(index_host, counts_all, n_r)
        beta_dev = jnp.asarray(share.gather([np.asarray(beta_own_dev[i]) for i in range(len(share.own))]))
        index_dev = jnp.asarray(index_host)
        pos_dev = jnp.asarray(pos_host)
        couplings_dev = jnp.asarray(couplings_host)
        cover_dev = jnp.asarray(cover_host)
        projectors = btm.Projectors(
            index_dev, pos_dev, beta_dev, couplings_dev, cover_dev,
            couplings_is_real=couplings_is_real,
        )
        host_refs = {
            id(index_dev): index_host,
            id(pos_dev): pos_host,
            id(couplings_dev): couplings_host,
            id(cover_dev): cover_host,
        }
        max_overlap = btm.max_atom_projector_overlap(projectors, cover_host=cover_host)

    if max_overlap > _ATOM_OVERLAP_WARN:
        log.warning(
            "nonlocal projector spheres of neighboring atoms overlap; cross-atom V_a V_b "
            "terms in M_2 and M_3 are omitted",
            extra=message(
                "w_band_tail_atom_overlap",
                found=("max inter-atomic projector overlap", f"{max_overlap:.3g}"),
                needs=f"below {_ATOM_OVERLAP_WARN:g} for negligible cross-atom nonlocal terms",
                fix="verify accuracy on short covalent bonds, or use harder pseudopotentials"))
    return (
        projectors, own,
        dict(sphere_points=n_s, sphere_radius_bohr=float(radii.max()), max_atom_overlap=max_overlap),
        host_refs, orbits, sym_spheres, index_host, pos_host, counts_all,
    )


@lru_cache(maxsize=4)
def _sharded_unit_beta_overlap_program(mesh):
    """Stream normalized ``beta_own`` in atom chunks to compute max inter-atomic overlap on device."""
    from jax import shard_map

    def local(beta_own):
        norms = jnp.linalg.norm(beta_own, axis=2, keepdims=True)
        return jnp.where(norms > 1.0e-14, beta_own / jnp.where(norms > 1.0e-14, norms, 1.0), 0.0)

    return jax.jit(shard_map(
        local, mesh=mesh,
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
    """Exact ``max_{a < b} ||<beta_a|beta_b>||_2`` without persistent ``beta`` replication."""
    from common.collectives import all_gather_leading_device, gather_to_host
    from common.host_spill import safe_delete

    n_at = int(proj.n_atoms)
    if n_at < 2:
        return 0.0
    n_s = int(index_host.shape[1])
    live = np.arange(n_s)[None] < np.asarray(counts_all, dtype=np.int32)[:n_at, None]
    a_ids, s_ids = np.nonzero(live)
    if a_ids.size < 2:
        return 0.0
    pts = index_host[a_ids, s_ids]
    order = np.argsort(pts, kind="stable")
    pts_s, a_s, s_s = pts[order], a_ids[order], s_ids[order]
    # Quick check: if every covered grid point is unique, zero spheres overlap -> 0.0!
    if not bool(np.any(pts_s[1:] == pts_s[:-1])):
        return 0.0

    # When total beta fits <= 64 MiB, temporarily gather beta once and delegate to btm's exact routine.
    total_beta_bytes = int(proj.beta.nbytes)
    if total_beta_bytes <= (64 << 20):
        cov_h = btm.cover_table(index_host[:n_at], counts_all[:n_at], n_r)
        if int(mesh.size) == 1:
            beta_tmp = proj.beta[:n_at]
            owns = False
        elif len(mesh.local_devices) == 1:
            beta_tmp = all_gather_leading_device(proj.beta.addressable_data(0), n_at, mesh)
            owns = True
        else:
            beta_tmp = jnp.asarray(np.asarray(proj.beta)[:n_at])
            owns = True
        try:
            proxy = btm.Projectors(
                None, None, beta_tmp, None, None, couplings_is_real=proj.couplings_is_real)
            return float(btm.max_atom_projector_overlap(proxy, cover_host=cov_h))
        finally:
            if owns:
                safe_delete(beta_tmp)

    # Large-system streaming overlap (never materializes full (N_at, n_beta, n_s) on device!).
    unit_sh = _sharded_unit_beta_overlap_program(mesh)(proj.beta)
    try:
        # Build overlapping pair slot lists without allocating an n_r-sized cover table.
        run_starts = np.concatenate(([0], np.flatnonzero(pts_s[1:] != pts_s[:-1]) + 1))
        run_ends = np.concatenate((run_starts[1:], [pts_s.size]))
        multi = np.flatnonzero((run_ends - run_starts) >= 2)
        pair_map: dict[tuple[int, int], tuple[list[int], list[int]]] = {}
        for idx_r in multi:
            r0, r1 = int(run_starts[idx_r]), int(run_ends[idx_r])
            aa = a_s[r0:r1]
            ss = s_s[r0:r1]
            for i in range(aa.size):
                for j in range(i + 1, aa.size):
                    ai, aj = int(aa[i]), int(aa[j])
                    si, sj = int(ss[i]), int(ss[j])
                    if ai > aj:
                        ai, aj, si, sj = aj, ai, sj, si
                    if ai != aj:
                        entry = pair_map.get((ai, aj))
                        if entry is None:
                            pair_map[(ai, aj)] = ([si], [sj])
                        else:
                            entry[0].append(si)
                            entry[1].append(sj)
        if not pair_map:
            return 0.0
        unit_h = np.asarray(gather_to_host(unit_sh), dtype=np.float64)[:n_at]
    finally:
        safe_delete(unit_sh)
    best = 0.0
    for (ai, aj), (sa_l, sb_l) in pair_map.items():
        mat = unit_h[ai][:, sa_l] @ unit_h[aj][:, sb_l].T
        sv = float(np.linalg.svd(mat, compute_uv=False).max())
        if sv > best:
            best = sv
    return best


@lru_cache(maxsize=4)
def _crystal_residual_scalars_g_program(mesh, theta_is_g: bool, has_atoms: bool):
    """Fused 1-sync scalar evaluation of ``(local_residual, nonlocal_energy)`` on sharded Arch P-G."""
    from jax import lax, shard_map
    from lxkit import ordered_psum

    p_y = int(mesh.shape["y"])

    def local(th_in, b_own, k_own):
        if theta_is_g:
            r_idx = lax.axis_index("x") * p_y + lax.axis_index("y")
            # Slot 0 on rank 0 is always G = (0, 0, 0), whose real_row equals mean_r(f).
            loc_r0 = jnp.where(
                r_idx == 0,
                2.0 * th_in[0, 0, 0, 15] - th_in[0, 0, 0, 1],
                jnp.asarray(0.0, dtype=jnp.float64),
            )
            local_res = ordered_psum(loc_r0, ("x", "y"))
        else:
            local_res = jnp.mean(2.0 * th_in[0, 0, 15] - th_in[0, 0, 1])
        if has_atoms:
            one_own = jnp.sum(b_own, axis=1)                            # (n_own, r)
            nl_loc = jnp.einsum("ar,ars,as->", one_own, k_own[:, 0, 0], one_own)
            nonlocal_e = ordered_psum(nl_loc, ("x", "y"))
        else:
            nonlocal_e = jnp.asarray(0.0, dtype=jnp.float64)
        return jnp.stack([local_res, nonlocal_e])

    th_spec = P(("x", "y"), None, None, None) if theta_is_g else P()
    b_spec = P(("x", "y"), None, None) if has_atoms else P()
    k_spec = P(("x", "y"), None, None, None, None) if has_atoms else P()
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(th_spec, b_spec, k_spec),
        out_specs=P(), check_vma=False,
    ))


def _compute_density_via_qsgw(
    blocks: OrbitalBlocks,
    scf_occ: np.ndarray,
    kweights: np.ndarray,
    *,
    wfn,
    mesh_xy,
    grid: tuple[int, int, int],
    spin_deg: float,
    k_star: BandTailKStar | None,
    k_chunk: int,
):
    """Compute ``rho(r)`` via :func:`gw.qsgw_density.rho_from_wfns` (resident or k-chunked streaming)."""
    from common.host_spill import safe_delete
    from .qsgw_density import reduce_local_density, rho_from_wfns, rho_from_wfns_local

    n_k = int(blocks.k_crys.shape[0])
    sym_rho = k_star.sym if (k_star is not None and k_star.needs_spatial_sym) else None
    box_dev_fn = getattr(wfn, "box_index_dev", None)
    box_idx_dev = box_dev_fn(k=blocks.k_spec, mesh=mesh_xy) if callable(box_dev_fn) else None

    if k_chunk >= n_k:
        # Path A/B: acquire resident psi_G once and keep cached on blocks for blocks.tables()!
        psi_g, _ = blocks.acquire_resident_psi_g(blocks.n_bands, keep_cached=True)
        if k_star is not None and not k_star.needs_spatial_sym:
            # Pure-TRS has non-uniform star kweights without spatial symmetrization.
            partial = rho_from_wfns_local(
                psi_g, scf_occ, kweights, mesh=mesh_xy,
                box_index=blocks.index, box_index_dev=box_idx_dev,
                fft_grid=grid, cell_volume=float(wfn.cell_volume),
                spin_degeneracy=spin_deg, sphere_tx=blocks.plan,
            )
            rho = reduce_local_density(partial, mesh=mesh_xy, sym=None)
            safe_delete(partial)
            return rho
        return rho_from_wfns(
            psi_g, scf_occ, kweights, mesh=mesh_xy,
            box_index=blocks.index, box_index_dev=box_idx_dev,
            fft_grid=grid, cell_volume=float(wfn.cell_volume),
            spin_degeneracy=spin_deg, sym=sym_rho, sphere_tx=blocks.plan,
        )

    # Path C: k-chunked streaming via rho_from_wfns_local + 1 final reduce_local_density.
    rho_partial = None
    for k0, k1, psi_sub in blocks.iter_psi_g_chunks(blocks.n_bands, k_chunk=k_chunk, keep_resident=False):
        idx_sub_dev = None if box_idx_dev is None else box_idx_dev[k0:k1]
        part = rho_from_wfns_local(
            psi_sub, scf_occ[k0:k1], kweights[k0:k1], mesh=mesh_xy,
            box_index=blocks.index[k0:k1], box_index_dev=idx_sub_dev,
            fft_grid=grid, cell_volume=float(wfn.cell_volume),
            spin_degeneracy=spin_deg, sphere_tx=blocks.plan,
        )
        if rho_partial is None:
            rho_partial = part
        else:
            prev = rho_partial
            rho_partial = prev + part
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


def build_crystal(wfn, meta, config, levels: Levels, *, mesh_xy, receipt, sym=None,
                  kernel_tol: float = _KERNEL_TOL) -> Crystal:
    """Potential of the WFN's own density, projectors, G-sharded tables; and the test of all three.

    ``kernel_tol``: relative orbital weight the atomic bases may drop.  Moments are off by about as
    much, their derivatives by its square root.
    """
    from common.collectives import device_put_process_local, put_local_device_shards
    from common.host_spill import safe_delete
    from file_io.qe_save_reader import dft_sys_dim
    from psp.dft_scalars import spin_degeneracy_factor
    from psp.operator_checks import validate_operator_inputs, validate_pbe_hamiltonian_inputs
    from psp.pseudos import load_pseudopotentials_agreed
    from psp.scf_potential import build_dft_potentials
    from psp.species import extract_species
    from psp.vnl_ops import build_vnl_setup
    from vcoul import CoulombGeometry

    laps = [time.monotonic()]
    base = getattr(config, "input_dir", None) or "."
    pseudos, _ = load_pseudopotentials_agreed(
        getattr(config, "_pseudo_dir", None) or base, base, mesh=mesh_xy)
    dft_dim = int(dft_sys_dim(wfn, fallback=int(meta.sys_dim)))
    validate_pbe_hamiltonian_inputs(
        wfn, pseudos, dft_dim=dft_dim, require_nonmagnetic=True, mesh=mesh_xy,
        gate="w_band_tail_hamiltonian", fix="set w_band_tail = false",
    )
    slab = validate_operator_inputs(pseudos, wfn, dft_dim, caller="band tail").truncation_2d
    grid = tuple(int(n) for n in meta.fft_grid)
    n_r, n_k, ns = int(np.prod(grid)), len(levels.energy), int(wfn.nspinor)
    cart = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)
    ranks = process_world(mesh_xy)
    p_sz = int(mesh_xy.size)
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

    energy_use = levels.energy[k_star.rep_full_k] if k_star is not None else levels.energy
    blocks = load_orbital_blocks(
        wfn, energy_use, mesh=mesh_xy, grid=grid, per_orbital_bytes=per_orbital_bytes,
        k_spec=k_spec)
    k_chunk = blocks.k_chunk_size(blocks.n_bands)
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
    g_cart_dev = btm.box_momenta_device(grid, cart)
    v_scf, _, _ = build_dft_potentials(
        wfn, pseudos, here(rho), truncation_2d=slab, build_vnl=False,
        species_list=species_list,
        G_cart=jnp.moveaxis(g_cart_dev.reshape(3, *grid), 0, -1))
    safe_delete(rho)
    if k_star is not None and k_star.needs_spatial_sym:
        from symmetry_maps import symmetrize_scalar_fft_field
        # Project out even-box Nyquist-plane asymmetry in V_loc/V_xc so H = p^2 + V_scf + V_NL
        # and nonlocal powers h_0^{1,2} beta are strictly space-group invariant.
        v_scf = symmetrize_scalar_fft_field(v_scf, k_star.sym)
    timing.stage_wait(v_scf)
    laps.append(time.monotonic())

    # The table of projectors must reach the density sphere, not the wavefunction sphere:
    # F psi has components beyond the latter.
    setup = build_vnl_setup(
        wfn, pseudos=pseudos, nspinor=ns, derivatives=False, build_compact=False,
        species_list=species_list, q_max=1.02 * np.sqrt(4.0 * float(wfn.ecutwfc)))
    projectors, own, share = None, None, None
    index_host = pos_host = counts_all = None
    host_cache: dict[int, np.ndarray] = {}
    if int(setup.total_R) > 0:
        share = _Share.of(int(setup.atom_tau.shape[0]), mesh_xy)
        (projectors, own, found, proj_host_refs, orbits, sym_spheres,
         index_host, pos_host, counts_all) = _build_projectors(
            wfn, pseudos, setup, share, v_scf - levels.top_ry, grid=grid, cart=cart,
            g_cart_dev=g_cart_dev, mesh=mesh_xy, species_list=species_list, k_star=k_star)
        if k_star is not None and orbits is not None:
            k_star = replace(k_star, orbits=orbits, sym_spheres=sym_spheres)
        host_cache.update(proj_host_refs)
        receipt.update(found)
    ham = btm.Hamiltonian(g_cart_dev, jnp.asarray(cart), v_scf, projectors)
    laps.append(time.monotonic())

    # Build canonical S_{2 zeta} G-space grid before tables() so non-symmetrized runs reduce
    # directly into O(N_{2z}/P) sharded theta_G with ZERO full-grid ordered_psum!
    long_waves = 0.5 * float(np.sqrt(wfn.ecutwfc))
    ecut_zeta_ry = _resolve_ecut_zeta_ry(config, wfn)
    g_grid = S2ZetaGrid.from_cutoff(grid, cart, ecut_zeta_ry, p_sz, long_waves=long_waves)
    g_tables = g_grid.device_tables(mesh_xy)
    need_spatial_sym = bool(k_star is not None and k_star.needs_spatial_sym)

    n_padded = None if share is None else len(share.places) * ranks
    if k_star is not None:
        sets_use = [s[k_star.rep_full_k] * k_star.star_counts[:, None] for s in levels.sets]
        nk_norm = k_star.nk_full
    else:
        sets_use = levels.sets
        nk_norm = n_k

    if need_spatial_sym:
        theta, spill, u, diag_abs, diag_sq = blocks.tables(
            sets_use, ham, n_at_padded=n_padded, return_diag=True, u_on_device=True,
            nk_norm=nk_norm, k_chunk=k_chunk)
        from symmetry_maps import symmetrize_band_tail_theta
        table_raw = here(theta)
        table = symmetrize_band_tail_theta(table_raw, k_star.sym, grid)
        if table is not table_raw:
            safe_delete(theta)
            del theta, table_raw
        theta_is_g = False
    else:
        table, spill, u, diag_abs, diag_sq = blocks.tables(
            sets_use, ham, n_at_padded=n_padded, return_diag=True, u_on_device=True,
            nk_norm=nk_norm, g_grid=g_grid, g_tables=g_tables, k_chunk=k_chunk)
        theta_is_g = True
    # Release resident psi_G right after tables() finishes so HBM is freed for sphere_kernels & W!
    blocks.release_device_cache()
    timing.stage_wait(table)
    laps.append(time.monotonic())

    atoms_sh = None
    k_sh = None
    atom_states = None
    wyckoff_basis_reps = None
    if share is not None:
        orbitals = (blocks.k_crys, blocks.k_of, blocks.per_slot(energy_use), u)
        gathered_idx_pos = (index_host, pos_host)
        sharded_captured: dict[str, jax.Array] = {}
        local_devs = list(mesh_xy.local_devices)

        def _keep_sharded_atoms(own_dev: jax.Array) -> jax.Array:
            # Keep basis (n_own, n_s, r) and kernel (n_own, n_sets, 3, r, r) natively sharded
            # P(("x", "y"), ...) across ranks with ZERO full all_gather replication!
            spec = P(("x", "y"), *(None,) * (own_dev.ndim - 1))
            if len(local_devs) == 1:
                g_shape = (int(own_dev.shape[0]) * p_sz, *own_dev.shape[1:])
                wrapped = put_local_device_shards(g_shape, NamedSharding(mesh_xy, spec), [(local_devs[0], own_dev)])
            else:
                arr_np = np.asarray(own_dev)[:share.n_atoms]
                n_pad = max(p_sz, -(-share.n_atoms // p_sz) * p_sz)
                if n_pad > share.n_atoms:
                    arr_np = np.pad(arr_np, [(0, n_pad - share.n_atoms)] + [(0, 0)] * (arr_np.ndim - 1))
                wrapped = device_put_process_local(np.ascontiguousarray(arr_np), NamedSharding(mesh_xy, spec))
            if own_dev.ndim == 3:
                sharded_captured["basis"] = wrapped
            elif own_dev.ndim == 5:
                sharded_captured["kernel"] = wrapped
            return wrapped

        basis, kernels_unused, atom_states, left_out = btm.sphere_kernels(
            orbitals, own, n_atoms=share.n_atoms, n_r=n_r, e_ref=levels.top_ry,
            n_s=int(own.index.shape[1]),
            weights=blocks.per_slot(np.stack(sets_use)) / nk_norm,
            unit=levels.edge_ry, tol=kernel_tol,
            gather=share.gather,
            gather_device=_keep_sharded_atoms,
            band_of=blocks.band_of,
            gathered_index_pos=gathered_idx_pos,
            mesh=mesh_xy,
            sym_spheres=(None if k_star is None else k_star.sym_spheres),
            orbits=(None if k_star is None else k_star.orbits))
        del u
        if "basis" in sharded_captured and "kernel" in sharded_captured:
            basis_sh = sharded_captured["basis"]                        # (n_at_pad, n_s, r) P(("x","y"), ...)
            k_sh = sharded_captured["kernel"]                           # (n_at_pad, n_sets, 3, r, r) P(("x","y"), ...)
            if kernels_unused is not k_sh:
                safe_delete(kernels_unused)
        else:
            # Fused Wyckoff sphere_kernels path returns small-cell (n_atoms, ...) without calling
            # gather_device: shard O(N_at/P) across mesh_xy immediately and drop the full copies!
            n_pad_a = max(p_sz, -(-share.n_atoms // p_sz) * p_sz)
            b_np = np.asarray(basis.basis, dtype=np.float64)[:share.n_atoms]
            if n_pad_a > share.n_atoms:
                b_np = np.pad(b_np, ((0, n_pad_a - share.n_atoms), (0, 0), (0, 0)))
            basis_sh = device_put_process_local(
                np.ascontiguousarray(b_np), NamedSharding(mesh_xy, P(("x", "y"), None, None)))
            k_np = np.ascontiguousarray(
                np.moveaxis(np.asarray(kernels_unused, dtype=np.float64), 2, 0))[:share.n_atoms]
            if n_pad_a > share.n_atoms:
                k_np = np.pad(k_np, ((0, n_pad_a - share.n_atoms), (0, 0), (0, 0), (0, 0), (0, 0)))
            k_sh = device_put_process_local(
                np.ascontiguousarray(k_np), NamedSharding(mesh_xy, P(("x", "y"), None, None, None, None)))
            safe_delete(basis.basis, kernels_unused)
        ax_pg, n_pg_est, n_blk_est = choose_plane_blocks(grid, len(levels.sets), axis=g_grid.axis)
        atoms_sh = build_sharded_atoms(
            index_host, basis_sh, counts_all, mesh_xy,
            grid=grid, n_atoms=share.n_atoms, axis=ax_pg,
            n_blk=n_blk_est, n_pg=n_pg_est, basis_is_sharded=True,
        )
        if k_star is not None and k_star.orbits is not None and len(k_star.orbits.reps) > 0:
            reps_dev = device_put_process_local(
                np.asarray(k_star.orbits.reps, dtype=np.int32), NamedSharding(mesh_xy, P()))
            wyckoff_basis_reps = np.asarray(
                _gather_wyckoff_reps_program(mesh_xy)(basis_sh, reps_dev), dtype=np.float64)
            safe_delete(reps_dev)
        receipt.update(sphere_rank=int(atoms_sh.rank), orbital_weight_left_out=left_out)
        if not left_out <= 10.0 * kernel_tol:
            raise ValueError(
                f"GATE w_band_tail_orbitals: got: {left_out:.1e} of the orbital weight on a "
                f"projector sphere left out; want: below {10.0 * kernel_tol:g}; why: the local "
                "basis is too small for these orbitals; fix: add a larger set to "
                "band_tail_moments._SIZES.")
    laps.append(time.monotonic())

    # <psi | H - eps | psi> = 0 state by state; its sum and per-band RMS must vanish.
    electrons = max(float(levels.occupation.sum()) / n_k, 1.0e-12)
    if theta_is_g:
        table_res_in = table
    else:
        table_res_in = everywhere(table, mesh_xy)
    res_pair = np.asarray(_crystal_residual_scalars_g_program(
        mesh_xy, theta_is_g, atoms_sh is not None)(
            table_res_in,
            None if atoms_sh is None else atoms_sh.basis,
            k_sh,
        ))
    local_res, nonlocal_ = float(res_pair[0]), float(res_pair[1])
    residual = (local_res + nonlocal_) / electrons
    abs_residual = max(float(diag_abs[0]), 0.0) / electrons
    rms_residual = float(np.sqrt(max(float(diag_sq[0]), 0.0) / electrons))
    receipt["seconds"].update(zip(
        ("  read orbitals", "  potential", "  projectors", "  tables", "  atom kernels"),
        np.diff(laps)))
    receipt.update(
        hamiltonian_residual_ry=residual,
        hamiltonian_residual_abs_ry=abs_residual,
        hamiltonian_residual_rms_ry=rms_residual,
        nonlocal_energy_ry=nonlocal_ / electrons,
        orbital_remainder_ry=float(np.sqrt(max(float(spill[0]), 0.0) / electrons)))
    tol_ry = _HAMILTONIAN_TOL * levels.edge_ry
    if not abs(residual) <= tol_ry or not rms_residual <= 2.0 * tol_ry:
        raise ValueError(
            f"GATE w_band_tail_hamiltonian: got: mean <H - eps> = {residual:.2e} Ry, RMS = "
            f"{rms_residual:.2e} Ry per occupied band; want: mean below {tol_ry:.2g} and RMS "
            f"below {2.0 * tol_ry:.2g}; why: the rebuilt DFT Hamiltonian is not the one of the "
            "WFN: a k grid much coarser than that of the SCF run, another pseudopotential, or +U; "
            "fix: a denser k grid, the pseudopotentials of the DFT run, or w_band_tail = false.")
    if abs_residual > tol_ry:
        log.warning(
            "per-band <H - eps> residuals exceed tolerance despite small signed mean (cancellation)",
            extra=message(
                "w_band_tail_hamiltonian_cancellation",
                found=("mean |<H - eps>| / RMS",
                       f"{abs_residual:.2e} / {rms_residual:.2e} Ry (mean {residual:.2e} Ry)"),
                needs=f"mean |<H - eps>| <= {tol_ry:.2g} Ry",
                fix="check that the WFN k-grid, pseudopotentials, and PBE functional match the SCF"))

    alias_free = is_alias_free_wfn_grid(
        blocks.index, grid, sym=(k_star.sym if need_spatial_sym else None))
    sets = build_orbital_sets_g(
        table_res_in, k_sh, atoms_sh, g_grid, g_tables,
        mesh=mesh_xy, long_waves=long_waves, alias_free=alias_free,
        theta_is_g=theta_is_g, kernels_sharded=(atoms_sh is not None),
    )
    # Free temporary uncompressed theta immediately (only O(N_{2z}/P) 42/65-ch theta_G persists!).
    safe_delete(table)
    if table_res_in is not table:
        safe_delete(table_res_in)
    receipt.update(
        theta_g_channels=(btf.THETA_COMPRESSED_42 if alias_free else btf.THETA_COMPRESSED_65),
        theta_g_n_modes=int(g_grid.n_2z),
        theta_g_alias_free=bool(alias_free),
    )
    return Crystal(
        grid=grid,
        levels=levels,
        blocks=blocks,
        hamiltonian=ham,
        atoms=atoms_sh,
        sets=sets,
        atom_states=atom_states,
        long_waves=long_waves,
        _host_cache=host_cache,
        k_star=k_star,
        g_grid=g_grid,
        g_tables=g_tables,
        _atom_positions_host=pos_host,
        _wyckoff_basis_reps=wyckoff_basis_reps,
        _cart_host=cart.copy(),
    )
