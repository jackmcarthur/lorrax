"""The mean field behind the band tail: levels, Kohn-Sham Hamiltonian, orbital tables.

Nothing here depends on q.  Both the orbitals of the full k grid
(:mod:`gw.band_tail_orbitals`) and the atoms are split over the ranks: rank ``r`` owns a
contiguous share of the atoms and builds their projectors and kernels.  What the fields
need of an atom, a small basis on its sphere and small matrices, is then given to all.
"""
from __future__ import annotations

from dataclasses import dataclass
import dataclasses
from importlib.util import find_spec
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.log import get_logger, message
from common.units import RYD_TO_EV

from . import band_tail_moments as btm
from .band_tail_fields import Atoms, OrbitalSet, constant_field_rows
from .band_tail_orbitals import OrbitalBlocks, load_orbital_blocks

log = get_logger(__name__)

#: Occupations below this do not define the edge (smearing tails).
_EDGE_OCCUPATION = 1.0e-3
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
#: Complex grid functions one orbital needs in :func:`gw.band_tail_orbitals._table_step`.
_FUNCTIONS_PER_ORBITAL = 40


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Levels:
    """Energies (Ry) and occupations of the full k grid, and the edges of the tail."""

    band_energy: np.ndarray             # (n_k, stored bands)
    energy: np.ndarray                  # (n_k, n): the lowest orbitals the tables need
    occupation: np.ndarray              # (n_k, n), as in the W model and in Sigma
    scf_occupation: np.ndarray          # (n_k, n), as in the DFT run: those of its density
    window: np.ndarray | None           # (n_k, n) weights of the external states
    top_ry: float                       # highest occupied level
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
    energy, f, _, _, census = response_weights(wfns, meta)
    if int(census["band_start"]) != 0:
        raise ValueError(
            f"GATE w_band_tail_bands: got: first band {census['band_start']}; want: 0; why: "
            "every band left out below would be counted as part of the tail; fix: include all "
            "occupied bands of the WFN.")
    count = int(census["band_stop"])
    n_occ = int(np.flatnonzero((f > 1.0e-10).any(axis=0)).max()) + 1
    top = float(energy[f > _EDGE_OCCUPATION].max())
    edge = float(energy[:, count - 1].min()) - top
    if n_occ >= count or not edge * RYD_TO_EV >= 15.0:
        raise ValueError(
            f"GATE w_band_tail_edge: got: {count} stored bands reaching {edge * RYD_TO_EV:.1f} eV "
            "above the occupied states; want: at least 15 eV (about 40 eV for 1 % accuracy); "
            "why: the tail is treated as fast; fix: raise number_bands.")
    scf = np.asarray(wfn.physical_density_occupations(k="full_bz"), float)
    n = max(n_occ, int(n_external), scf.shape[1])
    if n > energy.shape[1]:
        raise ValueError(
            f"GATE w_band_tail_bands: got: {energy.shape[1]} stored bands for {n} bands with "
            "electrons in the DFT run; want: all of them; why: its density fixes the potential; "
            "fix: raise number_bands.")
    # The sum over G may stop at another band than chi0.
    n_internal = int(meta.b_id_4_sigma_user)
    window, first = None, float(energy[:, n_internal - 1].min()) - top
    if n_external:
        # The trial functions of the internal electrons are averages over the states
        # whose Sigma is wanted: those within 10 eV of the gap (or of the Fermi level).
        e, empty = energy[:, :n_external], f[:, :n_external] < 0.5
        bottom = float(e[empty].min()) if empty.any() else top
        reach = TRIAL_WINDOW_EV / RYD_TO_EV
        near = (e >= top - reach) & (e <= bottom + reach)
        far = (e - top > 0.5 * first).any(axis=0)
        if far.any():
            log.warning(
                "states with Sigma lie close to the first band left out of the sum over G",
                extra=message(
                    "sigma_band_tail_high_states",
                    found=("bands", f"{int(np.flatnonzero(far)[0]) + 1} to {n_external}, up to "
                           f"{(e.max() - top) * RYD_TO_EV:.0f} eV above the occupied states"),
                    needs=f"at most half the way to that band, {0.5 * first * RYD_TO_EV:.0f} eV; "
                          "above, what the omitted bands add is off by tens of meV and more",
                    fix="raise number_bands_sigma, or do not use these bands"))
        window = np.pad(near.astype(float), ((0, 0), (0, n - n_external)))
        window *= energy.shape[0] / window.sum()
        first -= float(energy[:, :n][window > 0.0].max() - top)
    return Levels(np.asarray(energy, float), np.asarray(energy[:, :n], float),
                  np.asarray(f[:, :n], float), np.pad(scf, ((0, 0), (0, n - scf.shape[1]))),
                  window, top, edge, count, n_internal, first)


# ---------------------------------------------------------------------------
# The crystal
# ---------------------------------------------------------------------------

@dataclass
class Crystal:
    """What the closure moments need that does not depend on q.

    ``hamiltonian`` and ``atom_states`` belong to this rank; ``atoms`` and ``sets`` (the
    occupied states and, with internal electrons, the external window) are on all devices.
    """

    grid: tuple
    levels: Levels
    blocks: OrbitalBlocks
    hamiltonian: btm.Hamiltonian
    atoms: Atoms | None
    sets: list
    atom_states: btm.AtomStates | None
    #: Up to this momentum the sum rule for a constant potential is enforced: half the
    #: cutoff momentum.  Products of an orbital with what lies beyond the cutoff are
    #: shorter waves than that.
    long_waves: float
    #: What derivatives go back to: ``(_Share, _ProjectorRows, own atoms)`` as the kernels were built
    #: from them, and ``(density on the grid, pseudopotentials, slab truncation)`` of the potential.
    projector_source: tuple | None = None
    mean_field: tuple | None = None
    #: Positions of the atoms in the order of the WFN and in that of the projectors (by species).
    positions: tuple | None = None

    def in_wfn_order(self, vectors) -> np.ndarray:
        """One vector per atom with projectors, as ``(n_at, 3)`` in the atom order of the WFN."""
        wanted, given = (np.asarray(x, float) for x in self.positions)
        d = given[:, None] - wanted[None]
        out = np.zeros_like(wanted)
        out[np.abs(d - np.rint(d)).max(axis=2).argmin(axis=1)] = vectors
        return out

    def to_host(self) -> int:
        """Free the devices for the W model; the tables are not needed again.  Bytes parked."""
        self.sets = []
        self.hamiltonian, self.atoms = jax.tree.map(
            lambda a: np.asarray(here(a)), (self.hamiltonian, self.atoms))
        return sum(a.nbytes for a in jax.tree.leaves((self.hamiltonian, self.atoms)))

    def to_device(self, mesh) -> None:
        self.hamiltonian = jax.tree.map(jnp.asarray, self.hamiltonian)
        self.atoms = jax.tree.map(lambda a: everywhere(a, mesh), self.atoms)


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


def _largest(value) -> float:
    """The largest of the ranks' numbers."""
    from common.collectives import all_gather_processes
    return float(np.max(np.asarray(all_gather_processes(np.asarray([float(value)])))))


def _sphere_radii(wfn, pseudos, tau, avec) -> np.ndarray:
    """Radius (bohr) of each atom's projector sphere.

    The projectors end at the cutoff radius of the pseudopotential.  On the FFT grid
    they are band limited at the density cutoff ``2 sqrt(E_cut)``, which adds a few
    wavelengths of that cutoff.
    """
    from psp.species import extract_species
    reach = {int(sp.z_atomic): float(sp.r[(int(sp.kkbeta) or len(sp.r)) - 1])
             for sp in extract_species(pseudos)}
    d = np.asarray(tau)[:, None] - np.asarray(wfn.atom_crys, float)[None]
    d -= np.rint(d)
    kind = np.asarray(wfn.atom_types, int)[np.argmin((d**2).sum(-1), axis=1)]
    radii = (np.array([reach[int(z)] for z in kind])
             + _SPHERE_MARGIN * np.pi / np.sqrt(float(wfn.ecutwfc)))
    # A sphere must not meet its own periodic image.
    shifts = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    images = np.linalg.norm(shifts[np.any(shifts != 0, axis=1)] @ avec, axis=1)
    return np.minimum(radii, 0.5 * images.min() - 1.0e-6)


@dataclass(frozen=True)
class _ProjectorRows:
    """The rows of a ``VNLSetup`` sorted by atom, one atom at a time on the G sphere."""

    setup: object
    owner: np.ndarray                   # atom of each row
    block: np.ndarray                   # (channel, first row) of the coupling block of each row
    n_beta: int                         # most rows of one atom
    g: np.ndarray                       # (n_G, 3) density sphere
    ramp: np.ndarray                    # (n_G,) the taper

    @classmethod
    def of(cls, setup, grid, cart, e_max: float) -> "_ProjectorRows":
        owner, block, row = np.asarray(setup.row_atom_idx), [], 0
        for c, channel in enumerate(setup.channels):
            for _ in range(int(channel.natoms)):
                block += [(c, row)] * int(channel.R)
                row += int(channel.R)
        axes = [np.fft.fftfreq(n, 1.0 / n).astype(int) for n in grid]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        size = ((g @ cart) ** 2).sum(1) / e_max
        g, size = g[size <= 1.0], np.sqrt(size[size <= 1.0])
        fade = np.clip((size - _PROJECTOR_TAPER) / (1.0 - _PROJECTOR_TAPER), 0.0, 1.0)
        return cls(setup, owner, np.asarray(block).reshape(-1, 2),
                   int(np.bincount(owner).max()), g, np.cos(0.5 * np.pi * fade) ** 2)

    def atom(self, a: int | None):
        """``(beta (n_beta, n_G), coupling (ns, ns, n_beta, n_beta))``, zero padded.

        The ranks work on different atoms at the same time and must run the same programs,
        so every atom gets the same shapes; None is an atom without projectors.
        """
        from psp.vnl_ops import build_vnl_kdata_from_kvec
        s, ns, first = self.setup, int(self.setup.nspinor), a or 0
        rows = np.flatnonzero(self.owner == first)
        live = np.arange(self.n_beta) < (0 if a is None else len(rows))
        at = np.pad(rows, (0, self.n_beta - len(rows)), mode="edge")
        one = dataclasses.replace(
            s, total_R=self.n_beta, row_beta_idx=s.row_beta_idx[at], row_l=s.row_l[at],
            row_m=s.row_m[at], row_cil=s.row_cil[at] * live, row_atom_idx=jnp.zeros_like(at),
            atom_tau=s.atom_tau[first:first + 1], eigts_x=s.eigts_x[first:first + 1],
            eigts_y=s.eigts_y[first:first + 1], eigts_z=s.eigts_z[first:first + 1])
        coupling = np.zeros((ns, ns, self.n_beta, self.n_beta), np.complex128)
        if a is not None:
            for c, start in np.unique(self.block[rows], axis=0):
                on = np.flatnonzero((self.block[rows] == (c, start)).all(axis=1))
                coupling[:, :, on[:, None], on[None]] = np.asarray(s.channels[c].E)[:ns, :ns]
        z = build_vnl_kdata_from_kvec(np.zeros(3), self.g, one).Z
        return z * jnp.asarray(self.ramp), coupling


@dataclass(frozen=True)
class _Share:
    """This rank's contiguous part of the atoms; every rank has equally many places."""

    n_atoms: int
    places: range                       # of n_padded

    @classmethod
    def of(cls, n_atoms: int, mesh) -> "_Share":
        from common.collectives import process_rank
        size, r = -(-n_atoms // int(mesh.size)), int(process_rank())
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


def _build_projectors(wfn, pseudos, setup, share: _Share, v0, *, grid, cart):
    """All projectors on their spheres, and this rank's atoms for :func:`btm.sphere_kernels`."""
    n_r, avec = int(np.prod(grid)), 2.0 * np.pi * np.linalg.inv(cart).T
    tau = np.asarray(setup.atom_tau)
    radii = _sphere_radii(wfn, pseudos, tau, avec)
    rows = _ProjectorRows.of(setup, grid, cart, 4.0 * float(wfn.ecutwfc))
    points = [btm.sphere_points(tau[a or 0], radii[a or 0], grid, avec) for a in share.own]
    n_s = int(_largest(max(len(p[0]) for p in points)))
    cells = np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid)
    own, couplings, counts = [], [], []
    for a, (index, position) in zip(share.own, points):
        pad, count = n_s - len(index), 0 if a is None else len(index)
        index = np.pad(index, (0, pad))
        z, e = rows.atom(a)
        b, c = btm.nonlocal_powers(z, cells, e, v0, cart=cart, index=index)
        b[:, count:] = 0.0
        own.append((a, index, np.pad(position, ((0, pad), (0, 0))), b, c))
        couplings.append(e)
        counts.append(np.asarray(float(count)))
    index = np.rint(share.gather([x[1].astype(float) for x in own])).astype(np.int32)
    cover = btm.cover_table(index, np.rint(share.gather(counts)).astype(int), n_r)
    projectors = btm.Projectors(*(jnp.asarray(x) for x in (
        index, share.gather([x[2] for x in own]),
        share.gather([x[3][: rows.n_beta].real for x in own]), share.gather(couplings), cover)))
    return projectors, own, rows, dict(sphere_points=n_s, sphere_radius_bohr=float(radii.max()))


def build_crystal(wfn, meta, config, levels: Levels, *, mesh_xy, receipt) -> Crystal:
    """Potential of the WFN's own density, projectors, tables; and the test of all three."""
    from file_io.qe_save_reader import dft_sys_dim
    from psp.operator_checks import DENSE_H_FUNCTIONALS, validate_operator_inputs
    from psp.pseudos import load_pseudopotentials_agreed
    from psp.scf_potential import build_dft_potentials
    from psp.vnl_ops import build_vnl_setup
    from vcoul import CoulombGeometry

    if find_spec("jax_xc") is None:
        raise ValueError(
            "GATE w_band_tail_xc: got: no jax_xc package; want: the patched jax_xc 0.0.11; why: "
            "the moments need the Kohn-Sham potential of the WFN; fix: install it with "
            "config/<site>/install_deps.sh --with-xc, or set w_band_tail = false.")
    laps = [time.monotonic()]
    base = getattr(config, "input_dir", None) or "."
    pseudos, _ = load_pseudopotentials_agreed(
        getattr(config, "_pseudo_dir", None) or base, base, mesh=mesh_xy)
    slab = validate_operator_inputs(
        pseudos, wfn, int(dft_sys_dim(wfn, fallback=int(meta.sys_dim))),
        caller="band tail").truncation_2d
    start = wfn.hybrid_metadata
    if start.is_hybrid or start.dft_functional not in ("", *DENSE_H_FUNCTIONALS):
        raise ValueError(
            f"GATE w_band_tail_hamiltonian: got: a {start.dft_functional or 'hybrid'} start; want: "
            f"{', '.join(DENSE_H_FUNCTIONALS)}; why: the moments need the Kohn-Sham potential of "
            "the WFN, and no other is rebuilt; fix: set w_band_tail = false.")
    grid = tuple(int(n) for n in meta.fft_grid)
    n_r, n_k, ns = int(np.prod(grid)), len(levels.energy), int(wfn.nspinor)
    cart = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)
    blocks = load_orbital_blocks(
        wfn, levels.energy, mesh=mesh_xy, grid=grid,
        per_orbital_bytes=16.0 * _FUNCTIONS_PER_ORBITAL * n_r * ns)
    laps.append(time.monotonic())
    rho = blocks.density(levels.scf_occupation, float(wfn.cell_volume), 2.0 if ns == 1 else 1.0)
    v_scf, _, _ = build_dft_potentials(wfn, pseudos, jnp.asarray(rho), truncation_2d=slab)
    jax.block_until_ready(v_scf)
    laps.append(time.monotonic())

    # The table of projectors must reach the density sphere, not the wavefunction sphere:
    # F psi has components beyond the latter.
    setup = build_vnl_setup(wfn, pseudos=pseudos, nspinor=ns, derivatives=False,
                            q_max=1.02 * np.sqrt(4.0 * float(wfn.ecutwfc)))
    projectors, own, share, source = None, [], None, None
    if int(setup.total_R) > 0:
        share = _Share.of(int(setup.atom_tau.shape[0]), mesh_xy)
        projectors, own, rows, found = _build_projectors(
            wfn, pseudos, setup, share, v_scf - levels.top_ry, grid=grid, cart=cart)
        receipt.update(found)
        source = (share, rows, own)
    ham = btm.Hamiltonian(jnp.asarray(btm.box_momenta(grid, cart)), jnp.asarray(cart), v_scf,
                          projectors)
    laps.append(time.monotonic())
    n_padded = None if share is None else len(share.places) * int(mesh_xy.size)
    theta, spill, u = blocks.tables(levels.sets, ham, n_at_padded=n_padded)
    jax.block_until_ready(theta)
    laps.append(time.monotonic())
    atoms, kernels, atom_states, nonlocal_ = None, [None] * len(theta), None, 0.0
    if share is not None:
        orbitals = (blocks.k_crys, blocks.k_of, blocks.per_slot(levels.energy), u)
        basis, kernels, atom_states, left_out = btm.sphere_kernels(
            orbitals, own, n_atoms=share.n_atoms, n_r=n_r, e_ref=levels.top_ry,
            n_s=len(own[0][1]), weights=blocks.per_slot(np.stack(levels.sets)) / n_k,
            unit=levels.edge_ry, tol=_KERNEL_TOL, reduce=lambda x, _op: _largest(x),
            gather=share.gather)
        del u
        atoms = Atoms(*(jnp.asarray(x) for x in (basis.index, basis.position, basis.basis)),
                      projectors.cover)
        one = basis.basis.sum(axis=1)                                   # F = 1 on every sphere
        nonlocal_ = float(np.einsum("ar,ars,as->", one, kernels[0][0], one))
        receipt.update(sphere_rank=int(basis.basis.shape[2]), orbital_weight_left_out=left_out)
        if not left_out <= 10.0 * _KERNEL_TOL:
            raise ValueError(
                f"GATE w_band_tail_orbitals: got: {left_out:.1e} of the orbital weight on a "
                f"projector sphere left out; want: below {10.0 * _KERNEL_TOL:g}; why: the local "
                "basis is too small for these orbitals; fix: add a larger set to "
                "band_tail_moments._SIZES.")
    laps.append(time.monotonic())

    # <psi | H - eps | psi> = 0 state by state; its sum must vanish.  This catches a
    # potential that is not the one the orbitals belong to.
    table = here(theta)
    electrons = max(float(levels.occupation.sum()) / n_k, 1.0e-12)
    residual = (float(jnp.mean(2.0 * table[0, 0, 15] - table[0, 0, 1])) + nonlocal_) / electrons
    receipt["seconds"].update(zip(
        ("  read orbitals", "  potential", "  projectors", "  tables", "  atom kernels"),
        np.diff(laps)))
    receipt.update(hamiltonian_residual_ry=residual, nonlocal_energy_ry=nonlocal_ / electrons,
                   orbital_remainder_ry=float(np.sqrt(spill[0] / electrons)))
    if not abs(residual) <= _HAMILTONIAN_TOL * levels.edge_ry:
        raise ValueError(
            f"GATE w_band_tail_hamiltonian: got: mean <H - eps> = {residual:.2e} Ry per occupied "
            f"band; want: below {_HAMILTONIAN_TOL * levels.edge_ry:.2g}; why: the rebuilt DFT "
            "Hamiltonian is not the one of the WFN: a k grid much coarser than that of the SCF "
            "run, another pseudopotential, or +U; fix: a denser k grid, the pseudopotentials of "
            "the DFT run, or w_band_tail = false.")
    long_waves, sets = 0.5 * float(np.sqrt(wfn.ecutwfc)), []
    for t, k in zip(table, kernels):
        k = None if k is None else jnp.asarray(k)
        sets.append(OrbitalSet(*jax.tree.map(lambda x: everywhere(x, mesh_xy), (
            t, constant_field_rows(t, k, atoms, ham.g_cart, grid=grid, long_waves=long_waves),
            k))))
    return Crystal(grid, levels, blocks, ham,
                   jax.tree.map(lambda x: everywhere(x, mesh_xy), atoms), sets, atom_states,
                   long_waves, source, (np.asarray(rho), pseudos, slab),
                   None if source is None else (np.asarray(wfn.atom_crys),
                                                np.asarray(setup.atom_tau)))
