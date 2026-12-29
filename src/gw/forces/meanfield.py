"""From the slope of an energy to forces: response of the DFT ground state and the ionic potential.

Every energy here changes with the geometry by a :class:`Slope`,

    dE = sum_n 2 Re <n|dH|chi_n> + sum_i 2 Re <di|rhs_i> + sum_r [ local dV_KS + xc dV_xc + core drho_core ]
         + projector . dR ,

``dH`` and ``dV_KS`` the change of the whole Kohn-Sham Hamiltonian and of its local potential.  They hold the
Hartree and xc feedback of the occupied orbitals ``di``.  One linear problem replaces the ``di`` of all
displacements by one set of orbitals ``z_i`` in the empty space,

    (H - e_i) z_i + P_e K[n_z] psi_i = -P_e (rhs_i + K[n] psi_i) ,

``K`` the Hartree and xc kernel, ``n_z = 2 Re sum psi_i^* z_i``, ``n`` the density that ``chi`` and ``local`` form.
Then the ionic potential is differentiated once, for all atoms.  The operator is symmetric, and positive if
the DFT ground state is stable, so conjugate gradients serve.

The physics is LorraX's: ``H`` is :func:`psp.dft_operators.apply_H_k_batched`, ``K`` the directional derivative of
:func:`psp.dft_operators.compute_V_H_and_V_xc`, the local ionic force the gradient of the ionic potential
(:func:`psp.ionic_gspace.ionic_gradient`), the nonlocal one that of its projector tables.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from common.fft_helpers import SphereBoxPlan

from ..band_tail_crystal import _compute_density_via_qsgw, everywhere, here
from .planewaves import REP, ROWS, Orbitals, _compiled, combine, overlaps


def head_wanted(config) -> bool:
    """Whether the deck counts the cell around Gamma (``head_correction = full``), see :mod:`gw.forces.head`."""
    from ..gw_config import HeadCorrection
    return config.head.correction is HeadCorrection.FULL


@dataclass
class Slope:
    """How an energy changes, see above.  Functions of the grid are weights of a plain sum over points."""

    pairs: list = field(default_factory=list)       # (Orbitals, chi rows)
    rhs: jax.Array | None = None                    # rows of the occupied orbitals
    local: np.ndarray | float = 0.0                 # (n_r,)
    xc: np.ndarray | float = 0.0
    core: np.ndarray | float = 0.0
    projector: np.ndarray | float = 0.0             # (atoms with projectors, 3)
    start: np.ndarray | float = 0.0                 # weight of V_loc[energy] - V_loc[start], see MeanField.other


# ---------------------------------------------------------------------------
# Programs on rows
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _hamiltonian_program(mesh, plan):
    from psp.dft_operators import apply_H_k_batched

    def local(rows, kinetic, v, g, z, coupling, live):
        def one(args):
            c, t, g, z, live = args
            return apply_H_k_batched(c.reshape(len(c), -1, len(g)), t, v, *g.T, z, coupling, live,
                                     sphere_tx=plan).reshape(c.shape)
        return lax.map(one, (rows, kinetic, g, z, live))
    return _compiled(mesh, local, (ROWS, *([REP] * 6)), ROWS)


@lru_cache(maxsize=2)
def _grid_programs(mesh, plan):
    """``to_grid(rows)``, ``times(psi, v)`` = ``v psi`` as rows and ``density(psi, rows)`` ``(n_r,)``.

    On the grid, too, the components of an orbital stand one after the other.
    """
    from lxkit import ordered_psum
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(plan.fft_grid))

    def grid_of(c, index):
        return plan.to_rbox(c.reshape(-1, len(index)), index, norm="ortho", compact_index=True).reshape(len(c), -1)

    def to_grid(rows, index):
        return lax.map(lambda x: grid_of(*x), (rows, index))

    def times(psi, v, index):
        return lax.map(lambda x: plan.from_rbox(
            (v * x[0].reshape(-1, n_r)).reshape(-1, *plan.fft_grid), x[1], norm="ortho",
            compact_index=True).reshape(len(x[0]), -1), (psi, index))

    def density(left, right, index):
        """``w`` with ``sum_n 2 Re <left_n|V|right_n> = sum_r w V``; rows, or values on the grid."""
        n, spins = right.shape[1], right.shape[2] // index.shape[1]
        few = tile_units(16.0 * 4 * spins * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.1))

        def cut(a):
            a = jnp.pad(a, ((0, 0), (0, -n % few), (0, 0)))
            return a.reshape(-1, few, a.shape[2])

        def add(total, args):
            a, b, ix = args
            a, b = (x if x.shape[1] == spins * n_r else grid_of(x, ix) for x in (a, b))
            return total + jnp.sum((a.real * b.real + a.imag * b.imag).reshape(-1, n_r), axis=0), None
        total, _ = lax.scan(add, jnp.zeros(n_r), (
            cut(left), cut(right), jnp.repeat(index, -(-n // few), axis=0)), unroll=1)
        return 2.0 * ordered_psum(total, ("x", "y"))
    return (_compiled(mesh, to_grid, (ROWS, REP), ROWS), _compiled(mesh, times, (ROWS, REP, REP), ROWS),
            _compiled(mesh, density, (ROWS, ROWS, REP), REP))


@lru_cache(maxsize=2)
def _projector_program(mesh, n_atoms: int):
    """``dE/dR`` ``(n_atoms, 3)`` of ``sum_n 2 Re <left_n|z_l> D <z_r|right_n>``: ``z(G) -> z(G) exp(-i (k+G) dR)``.

    The same table on both sides is ``V_NL``.
    """
    from lxkit import ordered_psum
    from psp.vnl_ops import apply_projector_coupling_rns

    def local(left, right, z_left, z_right, momentum, coupling, atom):
        def one_k(total, args):
            a, b, z_a, z_b, k = args

            def coefficients(x, z):                                 # (4, R, n, spin): with 1 and i (k + G)
                x = x.reshape(len(x), -1, len(k))
                moved = jnp.stack([x] + [1.0j * k[:, i] * x for i in range(3)])
                return jnp.einsum("rg,cnsg->crns", jnp.conj(z), moved)
            a, b = coefficients(a, z_a), coefficients(b, z_b)
            b = apply_projector_coupling_rns(b, coupling)
            per_row = 2.0 * jnp.sum(jnp.conj(a[1:]) * b[0] + jnp.conj(a[0]) * b[1:], axis=(2, 3)).real
            return total + jax.ops.segment_sum(per_row.T, atom, n_atoms), None
        total, _ = lax.scan(one_k, jnp.zeros((n_atoms, 3)), (left, right, z_left, z_right, momentum), unroll=1)
        return ordered_psum(total, ("x", "y"))
    return _compiled(mesh, local, (ROWS, ROWS, *([REP] * 5)), REP)


@lru_cache(maxsize=2)
def _inverse_program(mesh):
    """LorraX's preconditioner of every orbital as rows, from its own kinetic energy."""
    from solvers.sternheimer_precond import compute_per_band_kinetic, tpa_preconditioner_diag

    def local(rows, kinetic, live):
        def one(args):
            c, t, live = args
            c = c.reshape(len(c), -1, len(t))
            inverse = tpa_preconditioner_diag(t, compute_per_band_kinetic(c, t)) * live
            return jnp.broadcast_to(inverse, c.shape).reshape(len(c), -1)
        return lax.map(one, (rows, kinetic, live))
    return _compiled(mesh, local, (ROWS, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _dots_program(mesh):
    """``Re <a|b>`` of several pairs of rows with one collective and one transfer."""
    from lxkit import ordered_psum

    def local(left, right):
        return ordered_psum(jnp.stack([jnp.sum(a.real * b.real + a.imag * b.imag)
                                       for a, b in zip(left, right)]), ("x", "y"))
    return _compiled(mesh, local, (ROWS, ROWS), REP)


def dots(mesh, *pairs) -> np.ndarray:
    return np.asarray(here(_dots_program(mesh)(*map(tuple, zip(*pairs)))))


def conjugate_gradients(apply, rhs, precondition, mesh, *, what: str, tol: float = 1.0e-6,
                        max_steps: int = 200) -> tuple:
    """``x`` with ``apply(x) = rhs`` for a symmetric positive operator, and the number of steps."""
    x, r = jnp.zeros_like(rhs), rhs
    y = p = precondition(r)
    old, first = dots(mesh, (r, y), (r, r))
    size, steps = first, 0
    while size > tol**2 * first and steps < max_steps:
        q = apply(p)
        curvature, = dots(mesh, (p, q))
        if not curvature > 0.0:
            raise ValueError(
                f"GATE forces_response: got: a direction of curvature {curvature:.1e} in the {what}; want: a "
                "positive operator; why: the DFT ground state must be a minimum; fix: converge the SCF run "
                "on the k grid of the WFN, or raise number_bands.")
        x, r = x + (old / curvature) * p, r - (old / curvature) * q
        y = precondition(r)
        new, size = dots(mesh, (r, y), (r, r))
        p, old, steps = y + (new / old) * p, new, steps + 1
    if not size <= tol**2 * first:
        raise ValueError(
            f"GATE forces_response: got: a residual of {np.sqrt(size / first):.1e} after {steps} steps in the "
            f"{what}; want: {tol:.0e}; why: every force component uses it; fix: check the gap of the DFT run.")
    return x, steps


# ---------------------------------------------------------------------------
# The ground state
# ---------------------------------------------------------------------------

class MeanField:
    """The Kohn-Sham Hamiltonian of the ground state, its response and its derivatives."""

    def __init__(self, prep, stored):
        from file_io.qe_save_reader import dft_sys_dim
        from psp.dft_operators import build_G_cart
        from psp.dft_scalars import kinetic_diagonal, spin_degeneracy_factor
        from psp.ionic_gspace import build_ionic_and_core
        from psp.pseudos import load_pseudopotentials_agreed
        from psp.species import extract_species
        from psp.vnl_ops import build_vnl_kdata_traced, build_vnl_setup, preferred_coupling
        self.prep, self.mesh, self.stored = prep, prep.mesh, stored
        wfn, config, crystal, spheres = prep.wfn, prep.config, prep.crystal, stored.spheres
        self.occupied, self.grid = stored.occupied, crystal.grid
        put = self.put = partial(everywhere, mesh=prep.mesh)
        base = getattr(config, "input_dir", None) or "."
        pseudos, _ = load_pseudopotentials_agreed(
            getattr(config, "_pseudo_dir", None) or base, base, mesh=prep.mesh)
        self.species = extract_species(pseudos)
        self.slab = int(dft_sys_dim(wfn, fallback=int(prep.meta.sys_dim))) == 2
        # Up to the density cutoff: the closure needs the projectors there.
        self.setup = build_vnl_setup(wfn, pseudos=pseudos, nspinor=spheres.spins, derivatives=head_wanted(config),
                                     species_list=self.species, q_max=1.02 * np.sqrt(4.0 * float(wfn.ecutwfc)))
        if int(self.setup.total_R) == 0:
            raise ValueError(
                "GATE forces_projectors: got: no nonlocal projectors; want: pseudopotentials that have them; "
                "why: nothing was tested without; fix: use norm-conserving pseudopotentials with projectors.")
        # H on the spheres of the WFN, in its order of plane waves.
        g, k = spheres.g, spheres.k_crys
        kinetic = [kinetic_diagonal(g_k, k_c, wfn.bdot, live)
                   for g_k, k_c, live in zip(g, k, spheres.live)]
        self._z, self._z_host = None, np.stack([
            np.asarray(build_vnl_kdata_traced(jnp.asarray(k_c), jnp.asarray(g_k, jnp.int32), self.setup).Z
                       * live) for g_k, k_c, live in zip(g, k, spheres.live)])
        self.kinetic, self.live = put(jnp.stack(kinetic)), put(spheres.live)
        #: Close to ``(H - e)^-1`` for short waves, and never large; for rows of any orbitals.
        self.short_waves = put(np.tile(np.where(spheres.live, 1.0 / (np.stack(kinetic) + 1.0), 0.0),
                                       (1, spheres.spins))[:, None])
        self.g, self.coupling = put(g.astype(np.int32)), jax.tree.map(put, preferred_coupling(self.setup))
        self.momentum = put((g + k[:, None]) @ np.asarray(self.setup.B))
        self.plan = SphereBoxPlan.from_gvecs_3d(g, self.grid, mask=spheres.live)
        flat = np.ravel_multi_index(tuple(np.moveaxis(g % np.asarray(self.grid), -1, 0)), self.grid)
        self.index = put(self.plan.compact_box_index_np(np.where(
            spheres.live, flat, int(np.prod(self.grid)) + np.arange(g.shape[1]))))
        self.to_grid, self.times, self._density = _grid_programs(prep.mesh, self.plan)
        # Its density and potential, all local quantities on the FFT grid.
        rho = here(_compute_density_via_qsgw(
            crystal.blocks, prep.levels.scf_occupation, np.full(len(k), 1.0 / len(k)), wfn=wfn, mesh_xy=prep.mesh,
            grid=self.grid, spin_deg=spin_degeneracy_factor(wfn), k_star=None, k_chunk=crystal.blocks.k_chunk_size()))
        crystal.blocks.release_device_cache()
        v_loc, core, core_g = build_ionic_and_core(wfn, pseudos, self.grid, truncation_2d=self.slab,
                                                   species_list=self.species)
        #: A DFT start whose local potentials are not those of the energy: the species of the energy, and
        #: V_loc[energy] - V_loc[start].  The orbitals follow the start; the energy has its own potential.
        self.other, self.missing = None, 0.0
        if config.forces.energy_pseudos:
            found, _ = load_pseudopotentials_agreed(
                str(Path(base) / config.forces.energy_pseudos), base, mesh=prep.mesh)
            self.other = extract_species(found)
            v_energy = build_ionic_and_core(wfn, found, self.grid, truncation_2d=self.slab, need_core=False,
                                            species_list=self.other)[0]
            self.missing = np.asarray(v_energy - v_loc).reshape(-1)
        b_cart = float(wfn.blat) * np.asarray(wfn.bvec, float)
        self.ground = (rho, core, core_g, build_G_cart(*self.grid, b_cart),
                       jnp.asarray(np.asarray(wfn.bdot, float)), jnp.asarray(np.asarray(wfn.bvec, float)),
                       jnp.asarray(float(wfn.blat)))
        self.v_ks = put(np.asarray(here(crystal.hamiltonian.v_scf)))
        n_k, n_r = len(k), int(np.prod(self.grid))
        #: A weight ``w`` of a plain sum over points as a density: ``dn = scale w`` for one orbital per k.
        self.scale = prep.g_s * n_r / (n_k * float(wfn.cell_volume))
        self.volume_element = float(wfn.cell_volume) / n_r
        self.psi = self.to_grid(self.occupied.rows, self.index)
        self.inverse = _inverse_program(prep.mesh)(self.occupied.rows, self.kinetic, self.live)

    @property
    def z(self):
        """Projectors on the spheres, atoms x plane waves on every rank: on the devices until :meth:`rest`."""
        if self._z is None:
            self._z = self.put(self._z_host)
        return self._z

    def rest(self) -> None:
        self._z = None

    # -- LorraX's operators ---------------------------------------------------

    def hamiltonian(self, rows):
        """``H`` on rows, energies as in the WFN."""
        return _hamiltonian_program(self.mesh, self.plan)(
            rows, self.kinetic, self.v_ks, self.g, self.z, self.coupling, self.live)

    def shifted(self, rows, orbitals: Orbitals):
        """``(H - e_n)`` on row ``n``."""
        energy = orbitals.energy + self.prep.levels.top_ry
        return self.hamiltonian(rows) - rows * jnp.asarray(energy)[..., None]

    def density(self, orbitals: Orbitals, chi) -> np.ndarray:
        left = self.psi if orbitals is self.occupied else orbitals.rows
        return np.asarray(here(self._density(left, chi, self.index)))

    def kernel(self, weight) -> tuple:
        """First-order Hartree and xc potential (Ry) of ``weight`` taken as a density: ``(hartree, xc)``.

        Symmetric: ``sum_r a K[b] = sum_r b K[a]``.
        """
        return _kernel_program()(jnp.asarray(weight).reshape(self.grid), *self.ground, slab=self.slab)

    def replaced(self) -> np.ndarray:
        """The part of the potential of the start that is not in the energy: xc, and what its ions have too much."""
        return self.v_xc() - self.missing

    def v_xc(self) -> np.ndarray:
        from psp.dft_operators import compute_V_H_and_V_xc
        return np.asarray(compute_V_H_and_V_xc(*self.ground, truncation_2d=self.slab)[1]).reshape(-1)

    def on(self, v, orbitals: Orbitals):
        """``v psi_n`` as rows for one function ``v`` ``(n_r,)`` of the grid."""
        psi = self.psi if orbitals is self.occupied else self.to_grid(orbitals.rows, self.index)
        return self.times(psi, self.put(np.asarray(v).reshape(-1)), self.index)

    # -- The response -----------------------------------------------------------

    def empty(self, x):
        """The part of rows outside the occupied states."""
        rows = self.occupied.rows
        return x - combine(overlaps(x, rows, self.mesh), rows, self.mesh, conj=True)

    def relax(self, rhs, local, xc) -> jax.Array:
        """The orbitals ``z_i`` that carry the response of the occupied ones."""
        def feedback(weight, extra=0.0):
            hartree, exchange = self.kernel(weight)
            more = self.kernel(extra)[1] if np.any(extra) else 0.0
            return self.on(self.scale * (hartree + exchange + more), self.occupied)

        def apply(x):
            return self.empty(self.shifted(x, self.occupied) + feedback(self.density(self.occupied, x)))
        source = feedback(local, xc)
        z, steps = conjugate_gradients(
            apply, -1.0 * self.empty(source if rhs is None else rhs + source),
            lambda r: self.empty(r * self.inverse), self.mesh, what="response of the occupied orbitals")
        self.prep.receipt.setdefault("response_steps", []).append(steps)
        return z

    def force(self, slope: Slope) -> np.ndarray:
        """``dE/dR`` ``(n_at, 3)`` in Ry / bohr, atoms as in the WFN."""
        from psp.ionic_gspace import ionic_gradient
        wfn, n_r = self.prep.wfn, int(np.prod(self.grid))
        local = np.zeros(n_r) + slope.local
        for orbitals, chi in slope.pairs:
            local = local + self.density(orbitals, chi)
        z = self.relax(slope.rhs, local, np.zeros(n_r) + slope.xc)
        local, pairs = local + self.density(self.occupied, z), [*slope.pairs, (self.occupied, z)]
        # The core charge moves with the atoms too and is seen through the xc potential.
        core = np.asarray(self.kernel(local + slope.xc)[1]).reshape(-1) + slope.core
        out = ionic_gradient(wfn, self.species, self.grid, local.reshape(self.grid), core.reshape(self.grid),
                             truncation_2d=self.slab)
        if self.other is not None:
            none = np.zeros(self.grid)
            weight = none + np.reshape(slope.start, (*self.grid,) if np.ndim(slope.start) else ())
            for species, sign in ((self.other, 1.0), (self.species, -1.0)):
                out += sign * ionic_gradient(wfn, species, self.grid, weight, none, truncation_2d=self.slab)
        atom = self.put(np.asarray(self.setup.row_atom_idx))
        n_atoms = int(self.setup.atom_tau.shape[0])
        nonlocal_ = np.zeros((n_atoms, 3)) + slope.projector
        for orbitals, chi in pairs:
            nonlocal_ = nonlocal_ + np.asarray(here(_projector_program(self.mesh, n_atoms)(
                orbitals.rows, chi, self.z, self.z, self.momentum, self.coupling, atom)))
        # Projector tables run by species, inside a species as the WFN.
        kinds, types = np.asarray(self.setup.atom_z), np.asarray(wfn.atom_types, int)
        for kind in np.unique(kinds):
            out[types == kind] += nonlocal_[kinds == kind]
        return symmetrized(out, wfn, self.prep.sym, self.grid)


@lru_cache(maxsize=1)
def _kernel_program():
    from psp.dft_operators import compute_V_H_and_V_xc

    def kernel(change, rho, core, core_g, g_cart, bdot, bvec, blat, *, slab):
        return jax.jvp(lambda n: compute_V_H_and_V_xc(n, core, core_g, g_cart, bdot, bvec, blat,
                                                      truncation_2d=slab), (rho,), (change,))[1]
    return jax.jit(kernel, static_argnames=("slab",))


def symmetrized(vectors, wfn, sym, grid) -> np.ndarray:
    """Mean over the space group of one polar vector per atom, ``(n_at, 3)`` Cartesian."""
    if int(wfn.ntran) == 1:
        return vectors
    from symmetry_maps import build_wyckoff_atom_orbits
    image = build_wyckoff_atom_orbits(sym, wfn.atom_crys, wfn.atom_types, grid).atom_map
    turn = sym.cartesian_action(np.arange(len(image)), axial=False, time_odd=False)
    out = np.zeros_like(vectors)
    for to, r in zip(image, turn):
        out[to] += vectors @ r.T
    return out / len(image)
