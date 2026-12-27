"""Bands above ``number_bands`` in the screened interaction ("the tail").

chi0 is summed over the stored bands ``a <= P``.  The transitions into the other bands
start at the edge ``Delta = eps_P - eps_VBM`` (tens of eV), so they respond almost
statically.  They are added here without empty states, without a second ISDF fit and
without new poles in the W model.  Theory: docs/theory/band-tail.md.

1.  Closure moments ``M_kappa`` (kappa = 0..3) of ALL transitions between the Coulomb
    potentials of the interpolation vectors (:mod:`gw.band_tail_moments`), minus the
    stored bands (:func:`gw._bank_moments.stored_band_moments`).
2.  Four moments give the static response of the tail ``K_t(0)`` and its value on the
    imaginary axis (:mod:`solvers.moment_tail`).
3.  The static part goes into the Coulomb matrix the W model is built with,
    ``V~ = H [1 + K_t(0)]^-1 H`` with ``V = H H``.  Nothing else in that stage changes.
4.  What is left, ``W - V - (W_A - V~)``, decays on the scale of the edge.  One Dyson
    solve at each of two imaginary frequencies fixes it as three poles at universal
    energies with matrix residues.  They are Hermitian, not positive, and enter Sigma_c
    as a :class:`gw.mpa.sigma_pole_source.SharedPoleSource` in a second, short sweep.

Scope: one-shot scalar charge RPA with ``compute_mode = tangential``, time-reversal
symmetry, a nonmagnetic semilocal DFT start.  Everything else refuses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
from importlib.util import find_spec
import dataclasses
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import timing
from common.log import get_logger
from common.units import RYD_TO_EV
from solvers.moment_tail import (
    COMMON_NODES, COMMON_POLES, DenseOps, common_pole_residues, confine_zeroth,
    hermitian, ritz_vectors, shifted_sum)

from . import band_tail_moments as btm

log = get_logger(__name__)

_FACE = P(None, "x", "y")
_BY_MU = P(None, ("x", "y"), None)
#: Occupations below this do not define the edge (smearing tails).
_EDGE_OCCUPATION = 1.0e-3
#: Largest mean ``<H - eps>`` per occupied electron the rebuilt Hamiltonian may show.
_HAMILTONIAN_TOL_RY = 5.0e-3
#: Relative weight the per-atom bases of the nonlocal kernels may drop.
_KERNEL_TOL = 1.0e-3
#: External states within this distance of the gap shape the trial functions.
_TRIAL_WINDOW_EV = 10.0
#: Regular part (:func:`_regularized`): this fraction of the weight that was subtracted, at
#: these energies (over the edge) and shares.
_REGULAR_WEIGHT = 0.01
_REGULAR_ENERGIES, _REGULAR_SHARES = (1.0, 7.0), (0.85, 0.15)
#: The projectors are switched off smoothly between this fraction of the density cutoff
#: radius and the cutoff itself.  0.5 is the wavefunction cutoff: the orbitals see the
#: same projectors as in the DFT run, and the fade-out is as wide as it can be, which
#: keeps the projectors short in real space.  Their spheres reach this many wavelengths
#: of the density cutoff beyond the pseudopotential's radius.  A constant potential must
#: give M_3 = 0; on Si at 25 Ry (3.6 bohr) the occupied states give -0.05 Ry^3 per electron,
#: against +1.1 with a fade-out from 0.7 and 3.0 bohr.
_PROJECTOR_TAPER = 0.5
_SPHERE_MARGIN = 8.0 / 3.0


def band_tail_enabled(config) -> bool:
    """Whether the deck asks for the tail (``w_band_tail = true``)."""
    return bool(getattr(getattr(config, "screening", None), "w_band_tail", False))


def internal_electrons_enabled(config) -> bool:
    """Whether the band sum of G is closed as well (``sigma_band_tail = true``)."""
    return bool(getattr(getattr(config, "sigma", None), "band_tail", False))


def validate_band_tail(config, meta, sym, mode, *, self_consistent: bool) -> None:
    """Refuse every route the closure is not derived for."""
    from .gw_config import ComputeMode, ScreeningDiagrams, uses_full_bispinor_tangential

    def refuse(got, want, why):
        raise ValueError(f"GATE w_band_tail_scope: got: {got}; want: {want}; why: {why}; "
                         "fix: set w_band_tail = false.")
    if mode is not ComputeMode.TANGENTIAL or uses_full_bispinor_tangential(config):
        refuse(f"compute_mode = {mode.value}", "the scalar charge tangential route",
               "the tail enters through that route's Coulomb matrix and pole sweep")
    if self_consistent:
        refuse("qp_solver = self_consistent", "a one-shot run",
               "the stored bands are subtracted as eigenstates of the DFT Hamiltonian")
    if config.screening.diagrams is not ScreeningDiagrams.W_RPA:
        refuse(f"screening_diagrams = {config.screening.diagrams.value}", "w_rpa",
               "the moments are those of the RPA bubble")
    if not bool(sym.trs_allowed):
        refuse("a crystal without time-reversal symmetry", "time reversal",
               "the closure tables average k and -k")
    if int(meta.nspinor) > 2 or int(getattr(meta, "nspin", 1)) != 1:
        refuse(f"nspinor = {meta.nspinor}, nspin = {getattr(meta, 'nspin', 1)}",
               "scalar or two-component orbitals, one spin channel",
               "the occupied tables are built for these")


@dataclass
class BandTail:
    """The tail of one run, between the screening stage and Sigma_c."""

    edge_ry: float
    v_screen: object                    # V~ in the container of V
    wedge: object                       # that container without values
    #: Matrices ``(nq, mu, mu)`` the second stage needs: ``root`` = H = V^(1/2) (packed),
    #: ``root_inv``, ``weak`` = C = [1 + K_t(0)]^-1 in the frame of H, ``change`` =
    #: K_t(i nu_s) - K_t(0) for s = 1, 2, and the ``trials`` of the internal electrons.
    held: dict = field(default_factory=dict)
    residues: jax.Array | None = None   # B_k (3, nq, mu, mu) Ry: W ~ 2 B g / (z^2 - g^2)
    fields: object = None               # kept open for the internal electrons
    electrons: object = None            # their Sigma_c (band_tail_electrons.ElectronTail)
    n_external: int = 0
    receipt: dict = field(default_factory=dict)

    @property
    def poles_ry(self) -> np.ndarray:
        return self.edge_ry * np.asarray(COMMON_POLES)

    def to_host(self) -> None:
        """Hand the device memory back to the W model."""
        self.held = jax.tree.map(_HostFace.of, self.held)

    def from_host(self) -> dict:
        held, self.held = self.held, {}
        return jax.tree.map(lambda x: x.device(), held, is_leaf=lambda x: isinstance(x, _HostFace))

    def release_work(self) -> None:
        self.held = {}
        if self.fields is not None:
            self.fields.close()
            self.fields = None


@dataclass
class _HostFace:
    """The local tiles of a mesh array, in host memory."""

    shape: tuple
    sharding: object
    tiles: list

    @classmethod
    def of(cls, a, *, consume: bool = True) -> "_HostFace":
        """The host copy; ``consume`` frees the device array."""
        out = cls(a.shape, a.sharding, [(s.device, np.asarray(s.data)) for s in a.addressable_shards])
        if consume:
            a.delete()
        return out

    def device(self):
        from common.collectives import put_local_device_shards
        return put_local_device_shards(self.shape, self.sharding, self.tiles)


# ---------------------------------------------------------------------------
# Dense algebra on the mesh
# ---------------------------------------------------------------------------

def face_ops(mesh_xy, n: int, *, local: bool) -> DenseOps:
    """:class:`solvers.moment_tail.DenseOps` on ``P(None, 'x', 'y')`` stacks.

    ``local`` runs whole matrices per rank (many small q), else the distributed
    providers; no operation replicates a matrix.
    """
    import distrib_la
    from common.collectives import transpose_xy
    route = "batch_reshard" if local else "auto"
    lu = distrib_la.plan("solve_lu", mesh_xy, n=int(n), batched_route=route,
                         backend="auto" if local else "distributed",
                         cpu_absent_fallback=not local)

    def shift(a, c):
        ones = jnp.full((a.shape[0], a.shape[-1]), float(c), dtype=jnp.float64)
        return a + distrib_la.diagonal_like(ones, a)
    return DenseOps(
        mm=partial(distrib_la.matmul, mesh=mesh_xy, batched_route=route),
        solve=lambda a, b: lu.batched(a, b),
        dagger=lambda a: jnp.conj(transpose_xy(a, mesh_xy)),
        shift=shift)


# ---------------------------------------------------------------------------
# The crystal: occupied orbitals, potential, projectors
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Orbitals:
    """The lowest orbitals of the full k grid in G space, and the edge of the tail."""

    states: list                        # (k_crys, g_int, coeff, f, eps) per k
    window: np.ndarray | None           # (n_k, n) weights of the external states
    edge_ry: float
    top_ry: float                       # highest occupied level
    n_stored: int
    n_internal: int                     # bands in the sum over G (number_bands_sigma)
    internal_edge_ry: float             # its edge
    first_ry: float                     # lowest energy from the window to an omitted band

    def weighted(self, weights) -> list:
        return [(k, g, c, w, e) for (k, g, c, _, e), w in zip(self.states, weights)]


def _orbitals(wfns, wfn, meta, *, n_external: int) -> _Orbitals:
    """Occupied orbitals, plus the first ``n_external`` bands when single states are needed."""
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
    if n_occ >= count or edge * RYD_TO_EV < 15.0:
        raise ValueError(
            f"GATE w_band_tail_edge: got: {count} stored bands reaching {edge * RYD_TO_EV:.1f} eV "
            "above the occupied states; want: at least 15 eV (about 40 eV for 1 % accuracy); "
            "why: the tail is treated as fast; fix: raise number_bands.")
    n = max(n_occ, int(n_external))
    # The sum over G may stop at another band than chi0.
    n_internal = int(meta.b_id_4_sigma_user)
    internal_edge = float(energy[:, n_internal - 1].min()) - top
    window, first = None, internal_edge
    if n_external:
        # The trial functions of the internal electrons are averages over the states
        # whose Sigma is wanted: those within 10 eV of the gap (or of the Fermi level).
        e, empty = energy[:, :n_external], f[:, :n_external] < 0.5
        bottom = float(e[empty].min()) if empty.any() else top
        reach = _TRIAL_WINDOW_EV / RYD_TO_EV
        near = (e >= top - reach) & (e <= bottom + reach)
        window = np.pad(near.astype(float), ((0, 0), (0, n - n_external)))
        window *= energy.shape[0] / window.sum()
        first = internal_edge - float(energy[:, :n][window > 0.0].max() - top)
    g_all = np.asarray(wfn.gvecs(k="full_bz"))
    ngk = np.asarray(wfn.ngk_valid(k="full_bz"))
    k_all = np.asarray(wfn.kvecs(k="full_bz"))
    states = []
    for ik in range(int(k_all.shape[0])):
        c = np.asarray(wfn.load_process_local(bands=(0, n), k=[ik]))[0]
        n_g = int(ngk[ik])
        states.append((k_all[ik], g_all[ik, :n_g], c[..., :n_g], f[ik, :n], energy[ik, :n]))
    return _Orbitals(states, window, edge, top, count, n_internal, internal_edge, first)


@dataclass(frozen=True)
class _Crystal:
    """Everything the closure moments need that does not depend on q.

    ``tables`` and ``spheres`` have one entry per orbital set: the occupied states and,
    with internal electrons, the average over the external window.
    """

    grid: tuple
    cart: np.ndarray                    # crystal -> Cartesian momentum (1/bohr)
    tables: list
    spheres: list                       # empty without projectors
    potential: np.ndarray               # local Kohn-Sham potential on the grid, Ry
    orbitals: _Orbitals
    projectors: btm.Projectors | None
    atom_states: btm.AtomStates | None
    #: Up to this momentum the sum rule for a constant potential is enforced: half the
    #: cutoff momentum.  Products of an orbital with what lies beyond the cutoff are
    #: shorter waves than that.
    long_waves: float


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


def _rank_reduce(mesh_xy):
    """``reduce(array, 'sum' | 'max')`` over the processes, for :func:`btm.sphere_kernels`."""
    from common.collectives import all_gather_processes, process_count, psum_replicate
    if process_count() == 1:
        return None

    def reduce(a, op):
        if op == "max":
            return np.max(np.asarray(all_gather_processes(np.atleast_1d(a))), axis=0).reshape(
                np.shape(a))
        return np.asarray(psum_replicate(np.ascontiguousarray(a, np.float64), mesh_xy))
    return reduce


def _own_atoms(n_atoms: int) -> list:
    """``(atom, counted)`` for this rank; every rank gets the same number.

    Ranks that ran different numbers of programs, or programs of different shapes, would
    wait for each other's compilations forever; a rank short of atoms repeats one.
    """
    from common.collectives import process_count, process_rank
    p, r = process_count(), process_rank()
    share = -(-n_atoms // p)
    mine = [(a, True) for a in range(r, n_atoms, p)]
    return mine + [(0, False)] * (share - len(mine))


def _atom_projectors(owner: np.ndarray, coupling: np.ndarray, atom: int, n_beta: int) -> tuple:
    """Projector rows of one atom and their coupling, filled up to ``n_beta``.

    The ranks work on different atoms at the same time, and all ranks must run the same
    programs, so every species gets the same shapes: missing projectors point to the row
    of zeros behind the last projector and have no coupling.
    """
    rows = np.flatnonzero(owner == atom)
    pad = n_beta - len(rows)
    e = np.pad(coupling[:, :, rows][:, :, :, rows], ((0, 0), (0, 0), (0, pad), (0, pad)))
    return np.pad(rows, (0, pad), constant_values=len(owner)), e


def _all_projectors(atoms, couplings, n_atoms: int, reduce) -> btm.Projectors:
    """The projectors of all atoms on their spheres, collected from the ranks."""
    reduce = reduce or (lambda a, op: a)
    n_s, n_beta = len(atoms[0][1]), atoms[0][3].shape[0] // 3
    index, position = np.zeros((n_atoms, n_s)), np.zeros((n_atoms, n_s, 3))
    beta = np.zeros((n_atoms, n_beta, n_s))
    coupling = np.zeros((2, n_atoms, *couplings[0].shape))
    for (a, idx, pos, b, _), e in zip(atoms, couplings):
        if a is not None:
            index[a], position[a], beta[a] = idx, pos, b[:n_beta].real
            coupling[0, a], coupling[1, a] = np.real(e), np.imag(e)
    index, position, beta, coupling = (reduce(x, "sum") for x in (index, position, beta, coupling))
    return btm.Projectors(*(jnp.asarray(x) for x in (
        np.rint(index).astype(np.int32), position, beta, coupling[0] + 1j * coupling[1])))


def _crystal(wfn, sym, meta, config, orb: _Orbitals, *, mesh_xy, receipt) -> _Crystal:
    from common.fft_helpers import SphereBoxPlan
    from file_io.qe_save_reader import dft_sys_dim
    from psp.pseudos import load_pseudopotentials_agreed
    from psp.scf_potential import build_dft_potentials, build_rho_val_from_wfn
    from psp.vnl_ops import build_dense_E_super, build_vnl_kdata_from_kvec, build_vnl_setup
    from vcoul import CoulombGeometry

    if find_spec("jax_xc") is None:
        raise ValueError(
            "GATE w_band_tail_xc: got: no jax_xc package; want: the patched jax_xc 0.0.11; why: the "
            "moments need the Kohn-Sham potential of the WFN; fix: install it with "
            "config/<site>/install_deps.sh --with-xc, or set w_band_tail = false.")
    base = getattr(config, "input_dir", None) or "."
    pseudos, _ = load_pseudopotentials_agreed(
        getattr(config, "_pseudo_dir", None) or base, base, mesh=mesh_xy)
    laps = [time.monotonic()]
    rho = build_rho_val_from_wfn(wfn, sym, meta, int(wfn.nelec))
    v_scf, _, _ = build_dft_potentials(
        wfn, pseudos, rho,
        truncation_2d=int(dft_sys_dim(wfn, fallback=int(meta.sys_dim))) == 2)
    if v_scf.ndim != 3:
        raise ValueError(
            "GATE w_band_tail_magnetic: got: a spin-dependent Kohn-Sham potential; want: a scalar "
            "one; why: the tables assume a nonmagnetic start; fix: set w_band_tail = false.")
    jax.block_until_ready(v_scf)
    laps.append(time.monotonic())
    grid = tuple(int(n) for n in v_scf.shape)
    n_r, n_k = int(np.prod(grid)), len(orb.states)
    cart = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)
    avec = 2.0 * np.pi * np.linalg.inv(cart).T
    occupations = np.stack([s[3] for s in orb.states])
    sets = [occupations] + ([] if orb.window is None else [orb.window])

    # Projectors on the FFT grid.  Their table must reach the density sphere, not the
    # wavefunction sphere: F psi has components beyond the latter.
    full = SphereBoxPlan.full(grid)
    e_max = 4.0 * float(wfn.ecutwfc)
    setup = build_vnl_setup(wfn, pseudos=pseudos, nspinor=int(wfn.nspinor),
                            q_max=1.02 * np.sqrt(e_max), derivatives=False)
    projectors, atoms, reduce = None, [], _rank_reduce(mesh_xy)
    if int(setup.total_R) > 0:
        axes = [np.fft.fftfreq(n, 1.0 / n).astype(int) for n in grid]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        g = g[((g @ cart) ** 2).sum(1) <= e_max]
        z = build_vnl_kdata_from_kvec(np.zeros(3), g, setup).Z
        reach = np.sqrt(((g @ cart) ** 2).sum(1) / e_max)
        ramp = np.clip((reach - _PROJECTOR_TAPER) / max(1.0 - _PROJECTOR_TAPER, 1.0e-9), 0.0, 1.0)
        z = z * jnp.asarray(np.cos(0.5 * np.pi * ramp) ** 2)[None]
        z = jnp.concatenate([z, jnp.zeros_like(z[:1])])                 # the row of zeros
        coupling = np.asarray(build_dense_E_super(setup))
        owner = np.asarray(setup.row_atom_idx)
        tau = np.asarray(setup.atom_tau)
        n_atoms = int(tau.shape[0])
        radii = _sphere_radii(wfn, pseudos, tau, avec)
        points = [btm.sphere_points(tau[a], radii[a], grid, avec) for a in range(n_atoms)]
        n_s = max(len(p[0]) for p in points)
        n_beta = int(np.bincount(owner, minlength=n_atoms).max())
        v0 = v_scf - orb.top_ry
        own, couplings = _own_atoms(n_atoms), []
        index = np.stack([np.pad(points[a][0], (0, n_s - len(points[a][0]))) for a, _ in own])
        for (a, counted), idx in zip(own, index):
            rows, e = _atom_projectors(owner, coupling, a, n_beta)
            couplings.append(e)
            beta = full.compact_to_rbox(
                full.scatter_gvecs(z[rows], g[:, 0], g[:, 1], g[:, 2]), norm="forward")
            b, c = btm.nonlocal_powers(beta, e, v0, cart=cart, index=idx)
            b[:, len(points[a][0]):] = 0.0
            pos = np.pad(points[a][1], ((0, n_s - len(points[a][0])), (0, 0)))
            atoms.append((a if counted else None, idx, pos, b, c))
        projectors = _all_projectors(atoms, couplings, n_atoms, reduce)
        receipt.update(sphere_points=n_s, sphere_radius_bohr=float(max(radii)))
    laps.append(time.monotonic())
    tables, spill = zip(*(btm.orbital_tables(
        orb.weighted(w), v_scf, cart=cart, n_k=n_k, projectors=projectors) for w in sets))
    tables = list(tables)
    laps.append(time.monotonic())
    spheres, atom_states, nonlocal_ = [], None, 0.0
    if atoms:
        n = int(occupations.shape[1])
        orbitals = (np.stack([s[0] for s in orb.states]), np.repeat(np.arange(n_k), n),
                    np.concatenate([s[4] for s in orb.states]),
                    btm.states_at_points(orb.states, v_scf, index, cart=cart,
                                         projectors=projectors))
        spheres, atom_states, left_out = btm.sphere_kernels(
            orbitals, atoms, n_atoms=n_atoms, n_r=n_r, e_ref=orb.top_ry, n_s=n_s,
            weights=np.stack([w.reshape(-1) for w in sets]) / n_k, unit=orb.edge_ry,
            tol=_KERNEL_TOL,
            reduce=reduce)
        on_b = np.sum(spheres[0].basis, axis=1)                         # F = 1 on every sphere
        nonlocal_ = float(np.einsum("ar,ars,as->", on_b, spheres[0].kernel[0], on_b))
        receipt.update(sphere_rank=int(spheres[0].basis.shape[2]), orbital_weight_left_out=left_out)
        if left_out > 10.0 * _KERNEL_TOL:
            raise ValueError(
                f"GATE w_band_tail_orbitals: got: {left_out:.1e} of the orbital weight on a "
                f"projector sphere left out; want: below {10.0 * _KERNEL_TOL:g}; why: the local basis is "
                "too small for these orbitals; fix: add a larger set to band_tail_moments._SIZES.")

    # <psi | H - eps | psi> = 0 state by state; its sum must vanish.  This catches a
    # potential that is not the one the orbitals belong to.
    local = float(np.asarray(jnp.mean(2.0 * tables[0][0, 15] - tables[0][0, 1])))
    electrons = float(occupations.sum()) / n_k
    residual = (local + nonlocal_) / max(electrons, 1.0e-12)
    laps.append(time.monotonic())
    names = ("  potential", "  projectors", "  tables", "  atom kernels")
    receipt["seconds"].update(zip(names, np.diff(laps)))
    receipt.update(hamiltonian_residual_ry=residual,
                   nonlocal_energy_ry=nonlocal_ / max(electrons, 1.0e-12),
                   orbital_remainder_ry=float(np.sqrt(spill[0] / max(electrons, 1.0e-12))))
    if abs(residual) > _HAMILTONIAN_TOL_RY:
        raise ValueError(
            f"GATE w_band_tail_hamiltonian: got: mean <H - eps> = {residual:.2e} Ry per occupied "
            f"band; want: below {_HAMILTONIAN_TOL_RY:g}; why: the rebuilt DFT Hamiltonian is not "
            "the one of the WFN (functional, pseudopotential, +U or hybrid exchange); fix: "
            "w_band_tail = false.")
    return _Crystal(grid, cart, tables, spheres, v_scf, orb, projectors, atom_states,
                    long_waves=0.5 * float(np.sqrt(wfn.ecutwfc)))


def _zeta_reader(zeta_source, meta, mesh_xy):
    """``read(iq) -> zeta (1, mu_packed, n_G)`` at ``P(None, ('x','y'), None)``, and its G lists."""
    if hasattr(zeta_source, "materialize_1q_zeta"):
        return (zeta_source.materialize_1q_zeta, np.asarray(zeta_source.gvec_components),
                np.asarray(zeta_source.ngk_per_q), lambda: None)
    from file_io.isdf_header import off_box_lattice
    from file_io.restart_bundle import open_zeta
    loader = open_zeta(str(zeta_source), mesh=mesh_xy,
                       centroid_lattice=off_box_lattice(meta.mu_basis.lattice, meta.fft_grid))
    loader.__enter__()

    def read(iq):
        z = loader.read_zeta_G_slab(q_offset=int(iq), q_count=1, mu_offset=0,
                                    mu_count=int(meta.mu_basis.n_canonical))
        return meta.mu_basis.pack_axis(z, 1, spec=_BY_MU, consume=True)
    return (read, np.asarray(loader.gvec_components), np.asarray(loader.ngk_per_q),
            lambda: loader.__exit__(None, None, None))


# ---------------------------------------------------------------------------
# The potentials of the interpolation vectors against the orbital tables
# ---------------------------------------------------------------------------
#
# The programs below hold one row ``zeta_q`` (N_mu/P, N_G) and small blocks.  Each rank
# transforms its own fields, ``block`` at a time.  The products over mu are formed for
# ``per`` such blocks together, with one all-gather (forward) or one reduce-scatter
# (transpose), so that they are wide enough to run at matrix-product speed.

_AXES = ("x", "y")


@lru_cache(maxsize=4)
def _normalize_program(mesh_xy, panel: int):
    """``sum_mu zeta_mu (H^-1)_(mu nu)``: Coulomb-orthonormal interpolation vectors."""
    def local(zeta, r):                                 # r (nu local, mu) = (H^-1)^T
        z = zeta[0]
        return jnp.concatenate([
            r @ jax.lax.all_gather(z[:, lo:lo + panel], _AXES, axis=0, tiled=True)
            for lo in range(0, z.shape[1], panel)], axis=1)[None]
    return jax.jit(jax.shard_map(local, mesh=mesh_xy, in_specs=(_BY_MU, P(_AXES, None)),
                                 out_specs=_BY_MU, check_vma=False))


@lru_cache(maxsize=4)
def _transposed_rows(mesh_xy):
    return jax.jit(lambda a: a.T, out_shardings=NamedSharding(mesh_xy, P(_AXES, None)))


def _split_blocks(z, block: int, per: int):
    """``(groups, per, block, G)`` with zero fields as padding."""
    n = z.shape[0]
    n_p = -(-n // (block * per))
    return jnp.pad(z, ((0, n_p * per * block - n), (0, 0))).reshape(n_p, per, block, -1), n_p


def _fields_on_atoms(groups, v, g, q, sphere, n, kw):
    """The nonlocal columns of ``left`` for all local fields, ``(n, n_at * r)``."""
    n_g = groups.shape[-1]
    return jax.lax.map(
        lambda x: btm.closure_left(x * v, g, q, sphere=sphere, **kw)[:, n_g:],
        groups.reshape(-1, *groups.shape[2:])).reshape(
            groups.shape[0] * groups.shape[1] * groups.shape[2], -1)[:n]


@lru_cache(maxsize=8)
def _moment_program(mesh_xy, grid, plan, block: int, per: int, n_sets: int, with_sphere: bool):
    """``M_kappa[mu, nu]`` of every orbital set, as rows ``(set, kappa, mu_local, nu)``."""
    n_k = n_sets * btm.N_MOMENTS

    def local(zeta, v, g, mask, q, tables, constants, spheres, cart):
        z = zeta[0]
        n, n_g = z.shape
        kw = dict(grid=grid, plan=plan, mask=mask)
        groups, _ = _split_blocks(z, block, per)
        on_b = _fields_on_atoms(groups, v, g, q, spheres[0] if with_sphere else None, n, kw)

        def rights(x):
            r = btm.closure_rows(x * v, g, q, cart=cart, sets=[
                (tables[s], spheres[s] if with_sphere else None, constants[s])
                for s in range(n_sets)], **kw)[1]
            return r.reshape(n_k, *r.shape[2:])                          # (set kappa, block, x)

        def one(xs):
            r = jnp.moveaxis(jax.lax.map(rights, xs), 1, 0).reshape(n_k, per * block, -1)
            out = []
            for a in r:
                a = jax.lax.all_gather(a, _AXES, axis=0, tiled=True)     # (P * per * block, x)
                # left = (v zeta, on_b); v goes with the right factor.
                m = jnp.conj(z) @ (a[:, :n_g] * v).T + jnp.conj(on_b) @ a[:, n_g:].T
                out.append(m.reshape(n, -1, per * block))
            return jnp.stack(out)                                        # (sk, n, P, panel)
        m = jnp.moveaxis(jax.lax.map(one, groups), 0, 3)                 # (sk, n, P, groups, panel)
        m = m.reshape(n_k, n, m.shape[2], -1)[..., :n]
        return m.reshape(n_sets, btm.N_MOMENTS, 1, n, -1)
    rep = P()
    return jax.jit(jax.shard_map(
        local, mesh=mesh_xy, in_specs=(_BY_MU, rep, rep, rep, rep, rep, rep, rep, rep),
        out_specs=P(None, None, None, _AXES, None), check_vma=False))


@lru_cache(maxsize=8)
def _pull_program(mesh_xy, grid, plan, block: int, per: int, with_sphere: bool):
    """The transpose: tables that turn ``sum_kappa Tr[S_kappa M_kappa]`` into orbital sums."""
    from lxkit import ordered_psum, ordered_psum_scatter

    def local(zeta, s_rows, v, g, mask, q, sphere, cart):
        z = zeta[0]
        n, n_g = z.shape
        kw = dict(grid=grid, plan=plan, mask=mask)
        groups, n_p = _split_blocks(z, block, per)
        sphere = sphere if with_sphere else None
        on_b = _fields_on_atoms(groups, v, g, q, sphere, n, kw)
        ranks, panel = s_rows.shape[-1] // n, per * block
        # (groups, kappa, n, P, panel): S[mu local, nu] with nu cut like the fields.
        s = jnp.pad(s_rows.reshape(btm.N_MOMENTS, n, ranks, n),
                    ((0, 0), (0, 0), (0, 0), (0, n_p * panel - n)))
        s = jnp.moveaxis(s.reshape(btm.N_MOMENTS, n, ranks, n_p, panel), 3, 0)

        def fft_block(carry, args):
            x, y = args
            # Value: S_m with M_m.  Slope d/dx of sum_l x^l S_l: (m + 1) S_(m+1) with M_m.
            slope = jnp.stack([(m + 1.0) * y[m + 1] if m + 1 < btm.N_MOMENTS
                               else jnp.zeros_like(y[0]) for m in range(btm.N_MOMENTS)])
            out = btm.closure_pull(jnp.stack([y, slope]), x * v, g, q, cart=cart,
                                   sphere=sphere, **kw)
            return jax.tree.map(jnp.add, carry, out[:len(carry)]), None

        def one(carry, args):
            xs, s_b = args
            y = []
            for a in s_b:
                a = a.reshape(n, -1).T                                   # (P * panel, mu)
                part = jnp.concatenate([(a @ z) * v, a @ on_b], axis=-1)
                y.append(ordered_psum_scatter(part, _AXES, scatter_dimension=0, tiled=True))
            y = jnp.moveaxis(jnp.stack(y).reshape(btm.N_MOMENTS, per, block, -1), 1, 0)
            return jax.lax.scan(fft_block, carry, (xs, y))[0], None
        n_r = int(np.prod(grid))
        zero = (jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros((2, 3, n_r)))
        if with_sphere:
            r = sphere[2].shape[2]
            zero += (jnp.zeros((2, 3, sphere[0].shape[0], r, r)),)
        total, _ = jax.lax.scan(one, zero, (groups, s))
        return ordered_psum(total, _AXES)
    rep = P()
    return jax.jit(jax.shard_map(
        local, mesh=mesh_xy,
        in_specs=(_BY_MU, P(None, _AXES, None), rep, rep, rep, rep, rep, rep),
        out_specs=rep, check_vma=False))


class _Fields:
    """``F_nu = sum_mu v zeta_mu (H^-1)_(mu nu)`` for every row of V, and what is made of them.

    ``root_inv`` = H^-1 = V^(-1/2) as ``(nq, mu, mu)`` faces is passed to each call.
    """

    def __init__(self, crystal: _Crystal, op, wfn, meta, config, *, zeta_source, mesh_xy):
        from common.collectives import device_put_process_local, device_put_process_local_cached
        from common.fft_helpers import SphereBoxPlan
        from vcoul import CoulombGeometry
        from .compute_vcoul import compute_v_q_per_G
        from .v_q_g_flat import v_head_fn_in_V
        self.crystal, self.mesh, self.n_q = crystal, mesh_xy, int(op.values.shape[0])
        self._read, g_all, ngk, self._close = _zeta_reader(zeta_source, meta, mesh_xy)
        if int(g_all.shape[0]) != self.n_q:
            raise ValueError(
                f"GATE w_band_tail_zeta_rows: got: {g_all.shape[0]} zeta rows for {self.n_q} rows "
                "of V; want: one per q; why: fields and Coulomb matrix must share q; fix: rebuild "
                "zeta.")
        self.q = _wedge_q(op, meta)
        geometry = CoulombGeometry.from_wfn(wfn)
        bare = config.head.bare_coulomb_cutoff
        self.v = np.asarray(compute_v_q_per_G(
            self.q, g_all, bvec=geometry.bvec, cell_volume=float(meta.cell_volume),
            sys_dim=int(meta.sys_dim),
            vcoul_cutoff_ry=float(wfn.ecutwfc if bare is None else bare),
            bdot=np.asarray(wfn.bdot, float) if int(meta.sys_dim) == 0 else None,
            fft_grid=np.asarray(meta.fft_grid, np.int32),
            v_head_fn=v_head_fn_in_V(
                mc_average_vcoul_body=bool(getattr(config.head, "mc_average_vcoul_body", False)),
                sys_dim=int(meta.sys_dim), kgrid=tuple(int(n) for n in meta.kgrid),
                bvec=geometry.bvec, cell_volume=float(meta.cell_volume))), dtype=np.float64)
        self.live = np.arange(int(g_all.shape[-1]))[None] < ngk[:, None]
        self.g = np.where(self.live[:, None, :], g_all, 0)
        self.plan = SphereBoxPlan.from_gvecs(self.g[:, 0], self.g[:, 1], self.g[:, 2],
                                             crystal.grid, mask=self.live)
        rep = NamedSharding(mesh_xy, P())
        self._put = partial(device_put_process_local_cached, sharding=rep)
        self._put_large = partial(device_put_process_local, sharding=rep)
        n_x = int(g_all.shape[-1]) + (crystal.spheres[0].rows if crystal.spheres else 0)
        # At most about 1 GiB of the 27 complex fields per interpolation vector, and of
        # the eight right factors of one panel.
        ranks = int(mesh_xy.size)
        self.block = int(np.clip(2**30 // (27 * 16 * int(np.prod(crystal.grid))), 1, 32))
        panel = min(max(256 // ranks, 32), max(1, 2**30 // (8 * 16 * n_x)))
        self.per = max(1, panel // self.block)

    def close(self):
        self._close()

    def _row(self, iq: int):
        return (self._put(self.v[iq]), self._put(self.g[iq].T.astype(np.int32)),
                self._put(self.live[iq]), self._put(self.q[iq]))

    def _normalized(self, iq: int, root_inv):
        return _normalize_program(self.mesh, 2048)(
            self._read(iq), _transposed_rows(self.mesh)(root_inv[iq]))

    def _sphere(self, s):
        return tuple(self._put_large(np.asarray(x)) for x in (
            s.index, s.position, s.basis, s.kernel))

    def moments(self, root_inv):
        """``out[set][kappa]``: ``(nq, mu, mu)`` faces of the closure moments, Ry units."""
        c = self.crystal
        spheres = tuple(self._sphere(s) for s in c.spheres)
        program = _moment_program(self.mesh, c.grid, self.plan, self.block, self.per,
                                  len(c.tables), bool(spheres))
        cart, parts = self._put(c.cart), []
        # What a constant potential would give, set by set, on this rank's device.
        constants = tuple(self._put_large(np.asarray(btm.constant_field_rows(
            t, None if not c.spheres else tuple(jnp.asarray(x) for x in (
                c.spheres[k].index, c.spheres[k].position, c.spheres[k].basis,
                c.spheres[k].kernel)), c.grid, c.cart, c.long_waves)))
            for k, t in enumerate(c.tables))
        tables = tuple(self._put_large(np.asarray(t)) for t in c.tables)
        c.tables.clear()                                    # not needed again
        for iq in range(self.n_q):
            rows = program(self._normalized(iq, root_inv), *self._row(iq), tables, constants,
                           spheres, cart)
            parts.append(_rows_to_faces(self.mesh)(rows))
            del rows
        n_sets = len(parts[0])
        return [[_stack_q([p[s, k] for p in parts], self.mesh) for k in range(btm.N_MOMENTS)]
                for s in range(n_sets)]

    def pull(self, s_kappa, weights, root_inv):
        """Tables of ``sum_q weights[q] sum_kappa Tr[S_kappa M_kappa]`` and of its slope.

        ``(table, kernel)`` for :func:`btm.state_values` and :func:`btm.atom_state_values`.
        """
        c = self.crystal
        sphere = self._sphere(c.spheres[0]) if c.spheres else ()
        program = _pull_program(self.mesh, c.grid, self.plan, self.block, self.per, bool(sphere))
        cart, total = self._put(c.cart), None
        for iq in range(self.n_q):
            s = _faces_to_rows(self.mesh)([x[iq] for x in s_kappa], float(weights[iq]))
            part = program(self._normalized(iq, root_inv), s, *self._row(iq), sphere, cart)
            total = part if total is None else jax.tree.map(jnp.add, total, part)
            jax.block_until_ready(total)
        # Replicated arrays: from here on each rank works with its own copy.
        table, constant, *kernel = [jnp.asarray(np.asarray(x)) for x in total]
        local = None if not c.spheres else tuple(jnp.asarray(x) for x in (
            c.spheres[0].index, c.spheres[0].position, c.spheres[0].basis))
        return btm.fold_constant(table, constant, kernel[0] if kernel else None, sphere=local,
                                 grid=c.grid, cart=c.cart, long_waves=c.long_waves)


@lru_cache(maxsize=4)
def _rows_to_faces(mesh_xy):
    return jax.jit(lambda a: a, out_shardings=NamedSharding(mesh_xy, P(None, None, None, "x", "y")),
                   donate_argnums=0)


@lru_cache(maxsize=4)
def _faces_to_rows(mesh_xy):
    return jax.jit(lambda parts, w: w * jnp.stack(parts),
                   out_shardings=NamedSharding(mesh_xy, P(None, _AXES, None)))


def _wedge_q(op, meta) -> np.ndarray:
    """Crystal q of V's rows, in the convention of the zeta sphere."""
    if op.is_whole_zone():
        kg = np.asarray(meta.kgrid, int)
        q = np.stack(np.unravel_index(np.arange(int(op.values.shape[0])), kg), -1) / kg
        return np.where(q > 0.5 + 1e-9, q - 1.0, q)
    return np.asarray(op.q_irr_frac, dtype=np.float64)


@lru_cache(maxsize=8)
def _concat_program(sharding):
    return jax.jit(lambda parts: jnp.concatenate(parts, axis=0), out_shardings=sharding)


def _stack_q(parts, mesh_xy):
    return parts[0] if len(parts) == 1 else _concat_program(NamedSharding(mesh_xy, _FACE))(parts)


# ---------------------------------------------------------------------------
# The two stages around the W model
# ---------------------------------------------------------------------------

def _project_symmetry(x, op, meta, sym):
    """Real (time-reversal even) matrices at q = -q, as V itself is stored."""
    from .v_q_g_flat import q_wedge
    if op.is_whole_zone():
        return x
    _, policy = q_wedge(sym=sym, centroid_indices=meta.mu_basis.canonical_indices, meta=meta,
                        context="band_tail")
    out, _ = policy.project_fixed_q(x, np.asarray(op.full_rows), measure=False)
    return out


def tail_kernels(ops: DenseOps, moments, g_s: float, edge: float, regular=None):
    """``C = [1 + K_t(0)]^-1`` and ``K_t(i nu_s) - K_t(0)`` from scaled tail moments.

    ``moments[kappa]`` is ``M_kappa / edge**kappa`` between Coulomb-orthonormal fields;
    ``K_t(z) = 2 g_s int dmu x / (x^2 - z^2)``.  ``regular`` is the ``(weight, energies,
    shares)`` of a known part of the measure that is not the tail's (:func:`_regularized`):
    its exact resolvent sum is taken out again.
    """
    def value(shift):
        a = shifted_sum(ops, moments, shift)
        if regular is None:
            return a
        weight, energies, shares = regular
        return a - sum(c / (x + shift) for x, c in zip(energies, shares)) * weight
    a0 = value(0.0)
    k0 = (2.0 * g_s / edge) * a0
    one = ops.shift(0.0 * k0, 1.0)
    weak = hermitian(ops, ops.solve(k0 + one, one))
    change = []
    for nu in COMMON_NODES[1:]:
        a = value(1j * nu)
        change.append((g_s / edge) * (a + ops.dagger(a)) - k0)
    return weak, tuple(change)


def common_pole_samples(ops: DenseOps, weak, kernel_change, stored):
    """``T(i nu_s) = (V - V~) - (W - W_A)(i nu_s)`` at the common sample points, frame of H.

    ``stored[s-1]`` is ``C - W_A(i nu_s)``, the pole sum of the W model at ``nu_s``,
    s = 1, 2.  One general solve per point: ``W = (1 + W_A dK)^-1 W_A`` with
    ``dK = K_t(i nu) - K_t(0)``.
    """
    one = ops.shift(0.0 * weak, 1.0)
    samples = [one - weak]
    for change, s_a in zip(kernel_change, stored):
        w_a = weak - s_a
        w = ops.solve(ops.mm(w_a, change) + one, w_a)
        samples.append(hermitian(ops, one - weak - (w - w_a)))
    return samples


def _tail_moments(ops: DenseOps, closure, stored, root, unit: float) -> tuple:
    """Closure minus stored bands, energies over ``unit``; and the stored ``M_0``."""
    low = [ops.mm(ops.mm(root, x), root) for x in stored]
    return [hermitian(ops, m - x) / unit**kappa
            for kappa, (m, x) in enumerate(zip(closure, low))], hermitian(ops, low[0])


def _regularized(ops: DenseOps, moments, subtracted) -> tuple:
    """Moments that can be solved with, and the regular part that was added to them.

    Where the omitted bands carry almost no weight (long waves), closure minus stored
    bands is mostly error, and a resolvent built from it alone is arbitrary.  A small
    part of what was subtracted, spread over energies like the tail of a long wave,
    makes every direction definite.  :func:`tail_kernels` takes its contribution out
    again; as a trial (:func:`ritz_vectors`) it enters to second order only.
    ``M_0``, which also carries the error of the pairs with zero energy, is confined to
    the interval the other three allow (docs/theory/band-tail.md).
    """
    weight = _REGULAR_WEIGHT * subtracted
    out = [m + sum(c * x**kappa for x, c in zip(_REGULAR_ENERGIES, _REGULAR_SHARES)) * weight
           for kappa, m in enumerate(moments)]
    out[0], _ = confine_zeroth(ops, out)
    return out, (weight, _REGULAR_ENERGIES, _REGULAR_SHARES)


def _check_trial(ops: DenseOps, moments, trial, lowest: float, mesh_xy) -> tuple:
    """Refuse trial functions that no positive measure could give.

    For a positive measure on ``x >= x_0`` every diagonal element of its resolvent sum
    ``A = M_0 T_0 + M_1 T_1`` at shift ``w`` lies between 0 and ``M_0 / (x_0 + w)``.
    Returns the extreme ratios to that bound.
    """
    a = _diagonal(ops.mm(moments[0], trial[0]) + ops.mm(moments[1], trial[1]), mesh_xy)
    m0 = _diagonal(moments[0], mesh_xy)
    ratio = np.asarray(jnp.where(m0 > 1.0e-8 * jnp.max(m0), a * lowest / m0, 0.5))
    lo, hi = float(ratio.min()), float(ratio.max())
    if lo < -0.05 or hi > 1.05:
        raise ValueError(
            f"GATE sigma_band_tail_trial: got: averaged moments whose resolvent is {lo:.2f} to "
            f"{hi:.2f} of its bound; want: 0 to 1; why: the omitted bands of the external window "
            "are a small difference that is lost in the error of the subtraction, and Sigma_c of "
            "single states would be arbitrary; fix: raise number_bands or the centroid count, or "
            "set sigma_band_tail = false.")
    return round(lo, 4), round(hi, 4)


def build_band_tail(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy) -> BandTail:
    """Stage 1, before the W model: moments, static response, ``V~``."""
    from symmetry_maps import QirrOperator
    from ._bank_moments import stored_band_moments
    from .response_bank import _bank_execution, dense_layout
    from . import band_tail_electrons  # noqa: F401  (loaded now: a run uses one version)
    from .tangential_screening import _coulomb_resource
    from .w_dyson import response_coulomb_powers

    if zeta_source is None:
        raise ValueError(
            "GATE w_band_tail_zeta: got: no interpolation vectors in G space; want: the live zeta or "
            "zeta_q.h5; why: the moments are integrals over their potentials; fix: do not restart "
            "without the zeta file, or set write_zeta_file = true.")
    line = internal_electrons_enabled(config)
    started = time.monotonic()
    receipt: dict = dict(seconds={})
    walls = receipt["seconds"]

    def lap(name, since):
        walls[name] = time.monotonic() - since
        return time.monotonic()
    op = QirrOperator.of(V_q)
    qids = np.asarray(sym.q_irr_full_idx, np.int64)
    if int(op.values.shape[0]) != qids.size:
        raise ValueError(
            f"GATE w_band_tail_wedge: got: V on {op.values.shape[0]} q rows, screening on {qids.size}; "
            "want: the same irreducible rows; why: the tail is built once per row of V; fix: use an "
            "orbit-closed centroid set.")
    with timing.section("band_tail.orbitals", announce=True, label="band tail: orbital tables"):
        orb = _orbitals(wfns, wfn, meta,
                        n_external=int(wfns.slices.nb_sigma) if line else 0)
        crystal = _crystal(wfn, sym, meta, config, orb, mesh_xy=mesh_xy, receipt=receipt)
        t = lap("orbital tables", started)
    meta.tangential_capacity.live_stages = ()
    with timing.section("band_tail.closure", announce=True, label="band tail: closure moments"):
        bank = dict(coulomb=_coulomb_resource(V_q, meta, sym, mesh_xy),
                    identity=dict(purpose="band_tail"))
        root, root_inv, _ = response_coulomb_powers(
            meta, config, mesh_xy=mesh_xy, bank_io=bank, q_span=(0, int(qids.size)))
        fields = _Fields(crystal, op, wfn, meta, config, zeta_source=zeta_source, mesh_xy=mesh_xy)
        full = fields.moments(root_inv)
        jax.block_until_ready(full)
        t = lap("closure moments", t)
    bank_receipt = dict(seconds={}, memory=[], compiled=[])
    with timing.section("band_tail.stored", announce=True, label="band tail: stored bands"):
        sets = [{}] + ([dict(left=orb.window, n_final=orb.n_internal)] if line else [])
        stored = [stored_band_moments(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(int(q) for q in qids),
            execute=_bank_execution(meta, mesh_xy, bank_receipt, config), **kw) for kw in sets]
        jax.block_until_ready(stored)
        t = lap("stored bands", t)
    with timing.section("band_tail.algebra", announce=True, label="band tail: static response"):
        n = int(meta.mu_basis.n_packed)
        ops = face_ops(mesh_xy, n, local=dense_layout(meta, config, mesh_xy, n) == "local")
        edge = orb.edge_ry
        moments, regular = _regularized(ops, *_tail_moments(ops, full[0], stored[0], root, edge))
        g_s = 2.0 / max(1, int(meta.nspinor_wfnfile))
        weak, change = tail_kernels(ops, moments, g_s, edge, regular)
        v_screen = _project_symmetry(
            hermitian(ops, ops.mm(ops.mm(root, weak), root)), op, meta, sym)
        jax.block_until_ready(v_screen)
        receipt["weakest"] = float(jnp.min(_diagonal(weak, mesh_xy)))
        t = lap("static response", t)
    tail = BandTail(
        edge_ry=edge, v_screen=op.with_values(v_screen), wedge=op, receipt=receipt,
        n_external=int(wfns.slices.nb_sigma) if line else 0,
        held=dict(root=root, root_inv=root_inv, weak=weak, change=tuple(change)))
    if line:
        with timing.section("band_tail.trial", announce=True, label="band tail: trial functions"):
            # The average external state; its lowest excitation is the edge here.
            window, _ = _regularized(ops, *_tail_moments(ops, full[1], stored[1], root,
                                                         orb.first_ry))
            window = [m * (orb.first_ry / edge) ** kappa for kappa, m in enumerate(window)]
            del full, stored, moments, regular
            tail.held["trials"] = [ritz_vectors(ops, window, g) for g in COMMON_POLES]
            receipt["trial_range"] = _check_trial(
                ops, window, tail.held["trials"][0], orb.first_ry / edge + COMMON_POLES[0], mesh_xy)
            tail.fields = fields
            jax.block_until_ready(tail.held["trials"])
            t = lap("trial functions", t)
    else:
        fields.close()
    tail.to_host()
    receipt.update(edge_ev=edge * RYD_TO_EV, n_stored=orb.n_stored, n_mu=n, n_q=int(qids.size))
    walls["total before W"] = time.monotonic() - started
    log.info(
        f"  W above band {orb.n_stored}: edge {edge * RYD_TO_EV:.1f} eV; Coulomb matrix weakened to "
        f">= {receipt['weakest']:.3f}; (H - e) psi beyond the cutoff "
        f"{receipt['orbital_remainder_ry']:.2f} Ry; {walls['total before W']:.1f} s")
    return tail


@lru_cache(maxsize=4)
def _diagonal_program(mesh_xy):
    from .ppm_sigma import band_diagonal_slots
    slots = band_diagonal_slots(mesh_xy, 3)
    return jax.jit(lambda a: jnp.sum(jnp.real(slots(a)), axis=-1),
                   out_shardings=NamedSharding(mesh_xy, P()))


def _diagonal(a, mesh_xy):
    return _diagonal_program(mesh_xy)(a)


def finish_band_tail(tail: BandTail, handle, wfns, meta, config, *, sym, mesh_xy) -> None:
    """Stage 2, after the W model: two Dyson solves fix the residues of the common poles.

    With internal electrons the same data give ``Sigma_c`` from the bands above
    ``number_bands`` in the sum over G (:mod:`gw.band_tail_electrons`).
    """
    from file_io.tangential_store import (
        open_tangential_model, read_tangential_matrix, validate_tangential_model)
    from .response_bank import dense_layout
    started = time.monotonic()
    walls = tail.receipt["seconds"]
    with timing.section("band_tail.common_poles", announce=True, label="band tail: common poles"):
        held = tail.from_host()
        root, root_inv, weak = held["root"], held["root_inv"], held["weak"]
        header = validate_tangential_model(
            handle["path"], expected_identity=handle["identity"], mesh_xy=mesh_xy,
            capacity=meta.tangential_capacity)
        n_q, n = int(root.shape[0]), int(root.shape[1])
        with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as io:
            b, poles2, _ = read_tangential_matrix(io, (0, n_q), meta=meta, header=header)
        ops = face_ops(mesh_xy, n, local=dense_layout(meta, config, mesh_xy, n) == "local")
        hb = ops.mm(root_inv, b)
        # The poles just built give W_A on the imaginary axis.
        stored = [ops.mm(hb * (1.0 / (poles2 + (nu * tail.edge_ry) ** 2))[:, None, :],
                         ops.dagger(hb)) for nu in COMMON_NODES[1:]]
        parts = [hermitian(ops, d) for d in common_pole_residues(
            common_pole_samples(ops, weak, held["change"], stored))]
        del stored
        residues = []
        for d, g in zip(parts, tail.poles_ry):
            r = hermitian(ops, ops.mm(ops.mm(root, d), root)) * (0.5 * g)
            residues.append(_project_symmetry(r, tail.wedge, meta, sym))
        spec = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        tail.residues = _stack_program(spec)(residues)
        jax.block_until_ready(tail.residues)
        del residues
    walls["common poles"] = time.monotonic() - started
    if tail.fields is not None:
        from .band_tail_electrons import internal_electron_sigma
        tail.electrons = internal_electron_sigma(
            tail, ops, wfns, meta, mesh_xy, root=root, root_inv=root_inv, trials=held["trials"],
            vectors=hb / tail.edge_ry, residues=parts,
            energies=jnp.sqrt(jnp.maximum(poles2, 0.0)) / tail.edge_ry, sym=sym)
    tail.release_work()


@lru_cache(maxsize=4)
def _stack_program(sharding):
    return jax.jit(lambda parts: jnp.stack(parts), out_shardings=sharding)


def add_band_tail_sigma(body, tail: BandTail, wfns, meta, mesh_xy, *, config, options: dict,
                        efermi_ry: float):
    """``Sigma_c`` of the common poles, evaluated and laid out exactly like ``body``.

    With internal electrons their band-diagonal term is added too.
    """
    from .mpa.sigma import compute_sigma_c_mpa_omega_grid
    from .mpa.sigma_pole_source import SharedPoleSource
    from .ppm_sigma import OnShellSigma
    if tail.residues is None:
        raise ValueError("band tail: finish_band_tail was not run before Sigma_c")
    started = time.monotonic()
    diagrams = config.screening.diagrams
    basis = meta.mu_basis
    source = SharedPoleSource(
        tail.poles_ry, tail.residues, n_mu_logical=int(meta.n_rmu), mesh_xy=mesh_xy,
        provenance=dict(pole_model="band_tail_common_poles",
                        screening_diagrams=str(getattr(diagrams, "value", diagrams))),
        q_wedge=None if tail.wedge.is_whole_zone() else tail.wedge,
        already_packed=True, active_mask=basis.active_mask)
    with timing.section("band_tail.sigma", announce=True, label="band tail: Sigma_c"):
        extra = compute_sigma_c_mpa_omega_grid(
            wfns, source, meta, mesh_xy, sigma_w_model="mpa", odd_reference=False,
            **dict(options, fixed_quadrature_session=None))
        total = body.sigma_c_kij + extra.sigma_c_kij
        if tail.electrons is not None:
            if not isinstance(total, OnShellSigma):
                raise ValueError(
                    f"GATE sigma_band_tail_shell: got: Sigma_c as {type(total).__name__}; want: the "
                    "on-shell pair of one band count; why: the term is known at each state's own "
                    "energy; fix: use_band_extrapolation = false, sigma_omega_grid_debug = false.")
            total = total.with_head(tail.electrons.relative_to(efermi_ry))
        jax.block_until_ready(jax.tree.leaves(
            getattr(total, "matrices", None) or getattr(total, "pair", total)))
    tail.receipt["seconds"]["Sigma_c"] = time.monotonic() - started
    r = tail.receipt
    log.info("  band tail: " + ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                                         for k, v in r.items() if k != "seconds"))
    log.info("  band tail seconds: " + ", ".join(
        f"{k.strip()} {v:.1f}" for k, v in r["seconds"].items()))
    return dataclasses.replace(body, sigma_c_kij=total)
