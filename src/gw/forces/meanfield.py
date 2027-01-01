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

The physics is LorraX's: ``H`` is :func:`psp.dft_operators.apply_H_k_streamed`, ``K`` the directional derivative of
:func:`psp.dft_operators.compute_V_H_and_V_xc`, the local ionic force the gradient of the ionic potential
(:func:`psp.ionic_gspace.ionic_gradient`), the nonlocal one that of its streamed projector pack.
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
from ..wave_rows import pack_real_pairs, pair_real_rows, real_part_rows, unpack_real_pairs, unpair_rows
from .planewaves import (
    REP, ROWS, Orbitals, _compiled, _equal_parts, _slice_rows_local_program, complex_rows, project_out_rows)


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

def _rows_in_parts(mesh, *arrays):
    """The same rows of all ``arrays``, a part at a time for programs that work on ten arrays of their size."""
    from runtime.tiles import static_cap_bytes, tile_units
    n = int(arrays[0].shape[1]) // int(mesh.size)
    few = tile_units(160.0 * arrays[0].shape[0] * arrays[0].shape[2], n, balanced=True, cap_bytes=static_cap_bytes(0.1))
    for first in range(0, n, few):
        some = min(few, n - first)
        yield arrays if some == n else tuple(
            _slice_rows_local_program(mesh, some)(x, everywhere(np.int32(first), mesh)) for x in arrays)


@lru_cache(maxsize=4)
def _hamiltonian_program(mesh, plan, cap_bytes: int = 128 << 20):
    from psp.dft_operators import apply_H_k_streamed

    def local(rows, kinetic, v, g, k_crys, live, pack):
        psi = rows.reshape(rows.shape[0], rows.shape[1], -1, g.shape[1])
        return apply_H_k_streamed(
            psi, g, k_crys, live, v, pack, plan, T_diag=kinetic, cap_bytes=cap_bytes,
        ).reshape(rows.shape)
    return _compiled(mesh, local, (ROWS, *([REP] * 6)), ROWS)


@lru_cache(maxsize=2)
def _hamiltonian_dense_program(mesh, plan):
    """Dense-``Z`` Hamiltonian hoisting ``V_NL`` ONCE outside the ``vector_batch=32`` FFT loop."""
    from psp.dft_operators import _apply_H_k_dense_body

    def local(rows, kinetic, v, g, live, z_dense, pack):
        psi = rows.reshape(rows.shape[0], rows.shape[1], -1, g.shape[1])
        return _apply_H_k_dense_body(
            psi, g, live, v, z_dense, pack, kinetic, sphere_tx=plan,
        ).reshape(rows.shape)
    return _compiled(mesh, local, (ROWS, *([REP] * 6)), ROWS)


@lru_cache(maxsize=2)
def _real_projectors_program(mesh):
    from psp.vnl_ops import assemble_real_z_from_pack
    return _compiled(mesh, lambda g, live, pack: assemble_real_z_from_pack(g[0], live[0], pack), (REP, REP, REP), REP)


@lru_cache(maxsize=2)
def _real_programs(mesh, plan):
    """The programs of real functions at Gamma, given by real rows ``(1, n, n_G)`` (:func:`gw.wave_rows.real_rows`).

    ``hamiltonian(rows, kinetic, v, index, partner, projectors, pack)``, ``times(psi, v, index, partner)`` = ``v psi`` as
    rows and ``density(psi, rows, index, partner)`` = ``2 sum_n psi_n row_n``; ``psi`` ``(1, n, n_r)`` on the grid.  Two
    functions share a transform.
    """
    from lxkit import ordered_psum
    from psp.vnl_ops import _apply_pack_coupling_rns
    n_r = int(np.prod(plan.fft_grid))

    def in_pairs(n: int):
        pairs = _equal_parts(-(-n // 2), 16.0 * 6 * n_r, 0.05)
        return lambda a: jnp.pad(a, ((0, n % 2), (0, 0))).reshape(-1, 2 * pairs, a.shape[1])

    def on_grid(x, index, partner):
        return plan.to_rbox(pair_real_rows(x, partner), index, norm="ortho", compact_index=True)

    def as_rows(z, index, partner):
        return unpair_rows(plan.from_rbox(z, index, norm="ortho", compact_index=True), partner)

    def hamiltonian(rows, kinetic, v, index, partner, projectors, pack):
        x, ix, back = rows[0], index[0], partner[0]
        local_part = lax.map(lambda a: as_rows(on_grid(a, ix, back) * v, ix, back), in_pairs(len(x))(x))
        on = _apply_pack_coupling_rns((projectors @ x.T)[..., None], pack)[..., 0].real
        return (x * kinetic[0] + local_part.reshape(-1, x.shape[1])[:len(x)] + on.T @ projectors)[None]

    def times(psi, v, index, partner):
        x, n = psi[0], int(psi.shape[1])

        def one(a):
            z = lax.complex(a[0::2], a[1::2]).reshape(-1, *plan.fft_grid)
            return as_rows(z * v.reshape(plan.fft_grid), index[0], partner[0])
        return lax.map(one, in_pairs(n)(x)).reshape(-1, index.shape[1])[None, :n]

    def density(psi, rows, index, partner):
        cut = in_pairs(int(rows.shape[1]))

        def add(total, args):
            a, x = args
            z = on_grid(x, index[0], partner[0]).reshape(-1, n_r)
            return total + jnp.sum(a[0::2] * z.real + a[1::2] * z.imag, axis=0), None
        return 2.0 * ordered_psum(lax.scan(add, jnp.zeros(n_r), (cut(psi[0]), cut(rows[0])))[0], ("x", "y"))
    return (_compiled(mesh, hamiltonian, (ROWS, *([REP] * 6)), ROWS), _compiled(mesh, times, (ROWS, *([REP] * 3)), ROWS),
            _compiled(mesh, density, (ROWS, ROWS, REP, REP), REP))


def _merge_ket_pairs(pairs, occupied=None) -> list[tuple]:
    """Group ``(orbitals, chi)`` pairs sharing the exact same ``orbitals.rows`` by summing ``chi``.

    Returns ``[(rep_orbitals, chi_or_sum, owned), ...]`` in first-seen order without mutating
    caller arrays.  ``owned=True`` flags newly created sums for deterministic cleanup.
    """
    from common.host_spill import safe_delete
    order: list[tuple[int, tuple]] = []
    groups: dict[tuple[int, tuple], list] = {}
    for orb, chi in pairs:
        key = (id(orb.rows), tuple(int(s) for s in np.shape(chi)))
        if key not in groups:
            order.append(key)
            groups[key] = [orb, chi, False]
        else:
            entry = groups[key]
            if orb is occupied:
                entry[0] = orb
            prev, prev_owned = entry[1], entry[2]
            entry[1] = prev + chi
            entry[2] = True
            if prev_owned:
                safe_delete(prev)
    return [tuple(groups[k]) for k in order]


@lru_cache(maxsize=2)
def _grid_programs(mesh, plan):
    """``to_grid(rows)``, ``times(psi, v)`` = ``v psi`` as rows and ``density(psi, rows)`` ``(n_r,)``.

    On the grid, too, the components of an orbital stand one after the other.
    """
    from lxkit import ordered_psum
    n_r = int(np.prod(plan.fft_grid))

    def grid_of(c, index):
        return plan.to_rbox(c.reshape(-1, len(index)), index, norm="ortho", compact_index=True).reshape(len(c), -1)

    def to_grid(rows, index):
        return lax.map(lambda x: grid_of(*x), (rows, index))

    def times(psi, v, index):
        def _one(x):
            vp = (v * x[0].reshape(-1, n_r)).reshape(-1, *plan.fft_grid)
            if not jnp.iscomplexobj(vp):
                vp = vp.astype(jnp.complex128)
            return plan.from_rbox(vp, x[1], norm="ortho", compact_index=True).reshape(len(x[0]), -1)
        return lax.map(_one, (psi, index))

    def density(left, right, index):
        """``w`` with ``sum_n 2 Re <left_n|V|right_n> = sum_r w V``; rows, or values on the grid."""
        n, spins = right.shape[1], right.shape[2] // index.shape[1]
        few = _equal_parts(n, 16.0 * 4 * spins * n_r, 0.1)

        def cut(a):
            return a.reshape(-1, few, a.shape[2])

        def add(total, args):
            a, b, ix = args
            a, b = (x if x.shape[1] == spins * n_r else grid_of(x, ix) for x in (a, b))
            prod = (a * b.real) if (not jnp.iscomplexobj(a)) else (a.real * b.real + a.imag * b.imag)
            return total + jnp.sum(prod.reshape(-1, n_r), axis=0), None
        total, _ = lax.scan(add, jnp.zeros(n_r), (
            cut(left), cut(right), jnp.repeat(index, n // few, axis=0)), unroll=1)
        return 2.0 * ordered_psum(total, ("x", "y"))
    return (_compiled(mesh, to_grid, (ROWS, REP), ROWS), _compiled(mesh, times, (ROWS, REP, REP), ROWS),
            _compiled(mesh, density, (ROWS, ROWS, REP), REP))


@lru_cache(maxsize=2)
def _real_part_program(mesh):
    def local(x, partner):
        return jax.vmap(real_part_rows)(x, partner) if partner.ndim == 2 else real_part_rows(x, partner)
    return _compiled(mesh, local, (ROWS, REP), ROWS)


@lru_cache(maxsize=2)
def _to_grid_real_gamma_program(mesh, plan):
    """Transform real-gauge Gamma scalar rows to real ``float64`` grid values (2-for-1 IFFTs)."""
    n_r = int(np.prod(plan.fft_grid))

    def local(rows, index):
        c, ix = rows[0], index[0]
        pairs, _ = pack_real_pairs(c)
        r = plan.to_rbox(pairs, ix, norm="ortho", compact_index=True).reshape(len(pairs), n_r)
        return unpack_real_pairs(r, int(c.shape[0]))[None]

    return _compiled(mesh, local, (ROWS, REP), ROWS)


@lru_cache(maxsize=2)
def _times_real_gamma_program(mesh, plan):
    """``v * psi_n`` back to complex G-sphere rows for real ``float64`` ``psi`` and real ``v`` (2-for-1 FFTs)."""
    def local(psi, v, index, partner):
        p, ix, part = psi[0], index[0], partner[0]
        n = int(p.shape[0])
        pairs, n_even = pack_real_pairs(p * v[None, :])
        z_g = plan.from_rbox(pairs.reshape(n_even // 2, *plan.fft_grid), ix, norm="ortho", compact_index=True)
        z_neg = jnp.conj(jnp.take(z_g, part, axis=-1))
        even = 0.5 * (z_g + z_neg)
        odd = -0.5j * (z_g - z_neg)
        return jnp.stack([even, odd], axis=1).reshape(n_even, -1)[:n][None]

    return _compiled(mesh, local, (ROWS, REP, REP, REP), ROWS)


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
    if not (np.isfinite(first) and np.isfinite(old)):
        raise ValueError(
            f"GATE forces_response: got: a non-finite initial residual ({first:.1e}) in the {what}; want: a "
            "finite right-hand side; why: every force component uses it; fix: check the DFT ground state "
            "and input weights.")
    size, steps = first, 0
    while np.isfinite(size) and np.isfinite(old) and old > 0.0 and size > tol**2 * first and steps < max_steps:
        q = apply(p)
        curvature, = dots(mesh, (p, q))
        if not (np.isfinite(curvature) and curvature > 0.0):
            raise ValueError(
                f"GATE forces_response: got: a direction of curvature {curvature:.1e} in the {what}; want: a "
                "positive operator; why: the DFT ground state must be a minimum; fix: converge the SCF run "
                "on the k grid of the WFN, or raise number_bands.")
        alpha = float(old / curvature)
        x, r = x + alpha * p, r - alpha * q
        y = precondition(r)
        new, size = dots(mesh, (r, y), (r, r))
        if not (np.isfinite(new) and np.isfinite(size)):
            raise ValueError(
                f"GATE forces_response: got: a non-finite residual ({size:.1e}) after {steps + 1} steps in the "
                f"{what}; want: {tol:.0e}; why: every force component uses it; fix: check the gap of the DFT run.")
        beta = float(new / old)
        p, old, steps = y + beta * p, new, steps + 1
    if not (np.isfinite(size) and size <= tol**2 * first):
        rel = np.sqrt(size / first) if (np.isfinite(size) and first > 0.0) else np.nan
        raise ValueError(
            f"GATE forces_response: got: a residual of {rel:.1e} after {steps} steps in the "
            f"{what}; want: {tol:.0e}; why: every force component uses it; fix: check the gap of the DFT run.")
    return x, steps


# ---------------------------------------------------------------------------
# The ground state
# ---------------------------------------------------------------------------

class MeanField:
    """The Kohn-Sham Hamiltonian of the ground state, its response and its derivatives."""

    #: A DFT start whose local potentials are not those of the energy: the species of the energy, and
    #: V_loc[energy] - V_loc[start].  The orbitals follow the start; the energy has its own potential.
    other, missing = None, 0.0

    #: The xc of the core charge stays in the energy (deck key ``nlcc``): Sigma replaces that of the valence
    #: electrons, at ``replaced_density``.
    nlcc = False

    def __init__(self, prep, stored):
        from file_io.qe_save_reader import dft_sys_dim
        from psp.dft_operators import build_G_cart
        from psp.dft_scalars import kinetic_diagonal, spin_degeneracy_factor
        from psp.ionic_gspace import build_ionic_and_core
        from psp.pseudos import load_pseudopotentials_agreed
        from psp.species import extract_species
        from psp.vnl_ops import build_vnl_setup, build_vnl_streaming_pack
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
        grid_max = tuple(int(m) for m in np.max(np.abs(g), axis=(0, 1))) if g.size else (0, 0, 0)
        self.vnl_pack = build_vnl_streaming_pack(self.setup, mesh=self.prep.mesh, grid_max=grid_max, g_int=g)
        self._z_dense_cache = None
        self._dense_z_cap_bytes: int | None = None
        self.kinetic, self.live = put(jnp.stack(kinetic)), put(spheres.live)
        #: Close to ``(H - e)^-1`` for short waves, and never large; for rows of any orbitals.
        self.short_waves = put(np.tile(np.where(spheres.live, 1.0 / (np.stack(kinetic) + 1.0), 0.0),
                                       (1, spheres.spins))[:, None])
        self.g = put(g.astype(np.int32))
        self.k_crys = put(np.asarray(k, np.float64))
        self.plan, index = SphereBoxPlan.from_gvecs_with_index(g, self.grid, spheres.live)
        self.index = put(index)
        self.to_grid, self.times, self._density = _grid_programs(prep.mesh, self.plan)
        # Its density and potential, all local quantities on the FFT grid.
        rho = here(_compute_density_via_qsgw(
            crystal.blocks, prep.levels.scf_occupation, np.full(len(k), 1.0 / len(k)), wfn=wfn, mesh_xy=prep.mesh,
            grid=self.grid, spin_deg=spin_degeneracy_factor(wfn), k_star=None, k_chunk=crystal.blocks.k_chunk_size()))
        crystal.blocks.release_device_cache()
        v_loc, core, core_g = build_ionic_and_core(wfn, pseudos, self.grid, truncation_2d=self.slab,
                                                   species_list=self.species)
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
        self.nlcc = bool(getattr(config, "nlcc", False))
        self.replaced_density = (rho, None, None, *self.ground[3:]) if self.nlcc else self.ground
        self.v_ks = put(np.asarray(here(crystal.hamiltonian.v_scf)))
        n_k, n_r = len(k), int(np.prod(self.grid))
        #: A weight ``w`` of a plain sum over points as a density: ``dn = scale w`` for one orbital per k.
        self.scale = prep.g_s * n_r / (n_k * float(wfn.cell_volume))
        self.volume_element = float(wfn.cell_volume) / n_r
        self._real_gamma = bool(getattr(self.occupied, "real_gamma", False) and spheres.partner is not None)
        self._partner = put(spheres.partner) if self._real_gamma else None
        self._psi = None
        self.inverse = _inverse_program(prep.mesh)(self.occupied.rows, self.kinetic, self.live)
        self._projectors = None

    @property
    def psi(self):
        """The occupied orbitals on the grid, until :meth:`rest`: 11 GB per device in a cell of 368 atoms on four."""
        if self._psi is None:
            to_grid = _to_grid_real_gamma_program(self.mesh, self.plan) if self._real_gamma else self.to_grid
            self._psi = to_grid(self.occupied.rows, self.index)
        return self._psi

    # -- Rows of real functions ------------------------------------------------

    def real(self, rows):
        """Where the orbitals are real functions of r: the real part of ``rows`` as real rows, half the memory and a quarter
        of the work in a product.

        Only that part of an adjoint meets the orbitals and ``dH``.  Terms with complex times leave an imaginary one as well,
        because they come as one of two conjugate halves (:meth:`gw.forces.bands.StoredBands.halves`).
        """
        return _real_part_program(self.mesh)(rows, self._partner) if self._real_gamma else rows

    def as_complex(self, rows):
        return rows if jnp.iscomplexobj(rows) else complex_rows(rows, self._partner, self.mesh)

    def real_projectors(self):
        """All projectors as real rows on every device, or None where they would take more than a quarter of the room."""
        from lxkit import memory
        if self._projectors is None:
            size = 8.0 * int(self.vnl_pack.total_R) * int(self.g.shape[1])
            room = memory.room_or_none(bucketed=True)
            if size > 0.25 * float(self.prep.device_budget if room is None else room):
                return None
            self._projectors = _real_projectors_program(self.mesh)(self.g, self.live, self.vnl_pack)
        return self._projectors

    def _resolve_vnl_stage_plan(self) -> tuple[bool, int]:
        """Latch dense-Z eligibility and streaming cap once per stage burst (cleared by ``rest()``).

        Avoids calling ``memory.room_or_none(bucketed=True)`` (BFC stats + cross-rank collective)
        on every CG iteration when dense ``Z`` does not fit, and prevents mid-CG cap flips.
        """
        from lxkit import memory
        from psp.vnl_ops import VNLStreamingPack, _quantize_vnl_stream_cap_bytes

        override = getattr(self, "_dense_z_cap_bytes", None)
        latched = getattr(self, "_vnl_stage_plan", None)
        if latched is not None and latched[0] == override:
            return latched[1], latched[2]

        pack = getattr(self, "vnl_pack", None)
        g_arr = getattr(self, "g", None)
        has_pack = (
            self.mesh is not None
            and isinstance(pack, VNLStreamingPack)
            and int(pack.total_R) > 0
            and g_arr is not None
            and getattr(g_arr, "ndim", 0) >= 2
        )
        avail = memory.room_or_none(bucketed=True)
        if avail is None:
            avail = getattr(self.prep, "device_budget", None)
        if not has_pack:
            can_dense = False
        else:
            z_bytes = int(g_arr.shape[0]) * int(pack.total_R) * int(g_arr.shape[1]) * 16
            if override is not None:
                can_dense = z_bytes <= int(override)
            elif avail is None:
                can_dense = z_bytes <= (256 << 20)
            elif float(avail) <= 0.0:
                can_dense = False
            else:
                can_dense = z_bytes <= min(int(0.08 * float(avail)), 4 << 30)
        cap = _quantize_vnl_stream_cap_bytes(
            room_bytes=avail,
            budget_bytes=getattr(self.prep, "device_budget", None),
        )
        self._vnl_stage_plan = (override, can_dense, cap)
        return can_dense, cap

    def _can_cache_dense_z(self) -> bool:
        """True when all-k device-only dense ``Z`` fits comfortably within budget (0 B host RAM)."""
        can_dense, _ = self._resolve_vnl_stage_plan()
        return can_dense

    def _get_dense_z(self):
        """Lazily build device-only dense ``Z`` on GPU when within budget (0 B host RAM), else ``None``."""
        cached = getattr(self, "_z_dense_cache", None)
        if cached is not None and not cached.is_deleted():
            return cached
        if not self._can_cache_dense_z():
            return None
        from psp.vnl_ops import build_vnl_dense_z_from_pack
        z_dev = build_vnl_dense_z_from_pack(
            self.g, self.k_crys, self.live, self.vnl_pack, mesh=self.mesh)
        self._z_dense_cache = z_dev
        return z_dev

    def rest(self) -> None:
        """Delete what is made again when it is needed: the dense ``Z``, the occupied orbitals on the grid; ``vnl_pack`` stays."""
        from common.host_spill import safe_delete
        z_dev, self._z_dense_cache = getattr(self, "_z_dense_cache", None), None
        z_real, self._projectors = getattr(self, "_projectors", None), None
        self._vnl_stage_plan = None
        psi, self._psi = getattr(self, "_psi", None), None
        safe_delete(z_dev, z_real, psi)

    def release(self) -> None:
        """Release transient dense ``Z`` and ``vnl_pack`` device leaves cleanly."""
        from common.host_spill import safe_delete
        self.rest()
        pack, self.vnl_pack = self.vnl_pack, None
        if pack is None:
            return
        # G_table / Gp_table may share PJRT buffers with self.setup via zero-copy placement;
        # eagerly free only pack-owned leaves and let GC drop references to shared tables.
        safe_delete(pack.B, pack.dq, pack.prefactor_sq, *jax.tree_util.tree_leaves(pack.species))

    # -- LorraX's operators ---------------------------------------------------

    def hamiltonian(self, rows):
        """``H`` on rows, energies as in the WFN."""
        if not jnp.iscomplexobj(rows):
            projectors = self.real_projectors()
            if projectors is None:
                return self.real(self.hamiltonian(self.as_complex(rows)))
            return _real_programs(self.mesh, self.plan)[0](
                rows, self.kinetic, self.v_ks, self.index, self._partner, projectors, self.vnl_pack)
        z_dense = self._get_dense_z()
        if z_dense is not None:
            return _hamiltonian_dense_program(self.mesh, self.plan)(
                rows, self.kinetic, self.v_ks, self.g, self.live, z_dense, self.vnl_pack)
        _, cap = self._resolve_vnl_stage_plan()
        return _hamiltonian_program(self.mesh, self.plan, cap)(
            rows, self.kinetic, self.v_ks, self.g, self.k_crys, self.live, self.vnl_pack)

    def shifted(self, rows, orbitals: Orbitals):
        """``(H - e_n)`` on row ``n``."""
        from jax.sharding import NamedSharding
        from common.collectives import device_put_process_local_cached
        energy = np.asarray(orbitals.energy, float) + self.prep.levels.top_ry
        e_dev = device_put_process_local_cached(energy[..., None], NamedSharding(self.mesh, REP))
        return self.hamiltonian(rows) - rows * e_dev

    def density(self, orbitals: Orbitals, chi) -> np.ndarray:
        if orbitals is self.occupied and not jnp.iscomplexobj(chi):
            return np.asarray(here(_real_programs(self.mesh, self.plan)[2](self.psi, chi, self.index, self._partner)))
        left = self.psi if orbitals is self.occupied else orbitals.rows
        return np.asarray(here(self._density(left, chi, self.index)))

    def kernel(self, weight, ground=None) -> tuple:
        """First-order Hartree and xc potential (Ry) of ``weight`` taken as a density: ``(hartree, xc)``.

        Symmetric: ``sum_r a K[b] = sum_r b K[a]``.  ``ground``: at another density than that of the start.
        """
        from psp.dft_operators import compute_V_H_and_V_xc_jvp
        return compute_V_H_and_V_xc_jvp(jnp.asarray(weight).reshape(self.grid), *(ground or self.ground),
                                        truncation_2d=self.slab)

    def replaced(self) -> np.ndarray:
        """The part of the potential of the start that is not in the energy: xc, and what its ions have too much."""
        return self.v_xc() - self.missing

    def v_xc(self) -> np.ndarray:
        """The xc potential that Sigma replaces."""
        from psp.dft_operators import compute_V_H_and_V_xc
        return np.asarray(compute_V_H_and_V_xc(*self.replaced_density, truncation_2d=self.slab)[1]).reshape(-1)

    def e_xc(self) -> float:
        """The xc energy (Ry per cell) that E_x and E_c replace: with ``nlcc`` that of the valence density alone."""
        from psp.dft_operators import compute_E_xc
        return float(compute_E_xc(*self.replaced_density, truncation_2d=self.slab)) * self.volume_element

    def on(self, v, orbitals: Orbitals):
        """``v psi_n`` as rows for one function ``v`` ``(n_r,)`` of the grid."""
        v_arr = np.asarray(v).reshape(-1)
        use_rg = bool(
            getattr(self, "_partner", None) is not None
            and getattr(orbitals, "real_gamma", False)
            and not np.iscomplexobj(v_arr)
        )
        if use_rg:
            psi = (
                self.psi
                if orbitals is self.occupied
                else _to_grid_real_gamma_program(self.mesh, self.plan)(orbitals.rows, self.index)
            )
            return _times_real_gamma_program(self.mesh, self.plan)(
                psi, self.put(np.asarray(v_arr, dtype=np.float64)), self.index, self._partner,
            )
        psi = self.psi if orbitals is self.occupied else self.to_grid(orbitals.rows, self.index)
        return self.times(psi, self.put(v_arr), self.index)

    # -- The response -----------------------------------------------------------

    def relax(self, rhs, local, xc) -> jax.Array:
        """The orbitals ``z_i`` that carry the response of the occupied ones."""
        from common.host_spill import safe_delete
        from lxkit import memory
        from .bands import _maybe_mirror_rows

        def feedback(weight, extra=0.0):
            hartree, exchange = self.kernel(weight)
            more = self.kernel(extra, self.replaced_density)[1] if np.any(extra) else 0.0
            v = self.scale * (hartree + exchange + more)
            if not self._real_gamma:
                return self.on(v, self.occupied)
            v = self.put(np.asarray(v, dtype=np.float64).reshape(-1))
            return _real_programs(self.mesh, self.plan)[1](self.psi, v, self.index, self._partner)

        room = memory.room_or_none(bucketed=True)
        if room is None:
            room = getattr(self.prep, "device_budget", None)
        basis = self.real(self.occupied.rows)
        mir_occ = _maybe_mirror_rows(basis, self.mesh, room)
        empty = partial(project_out_rows, basis=basis, mesh=self.mesh, mirrored_basis=mir_occ)
        try:
            source = feedback(local, xc)
            z, steps = conjugate_gradients(
                lambda x: empty(self.shifted(x, self.occupied) + feedback(self.density(self.occupied, x))),
                -1.0 * empty(source if rhs is None else self.real(rhs) + source),
                lambda r: empty(r * self.inverse), self.mesh, what="response of the occupied orbitals")
            z = self.as_complex(z)
        finally:
            if mir_occ is not None:
                safe_delete(mir_occ)
        self.prep.receipt.setdefault("response_steps", []).append(steps)
        return z

    def force(self, slope: Slope, *, symmetrize: bool = True) -> np.ndarray:
        """``dE/dR`` ``(n_at, 3)`` in Ry / bohr, atoms as in the WFN."""
        from common.host_spill import safe_delete
        from psp.ionic_gspace import ionic_gradient
        wfn, n_r = self.prep.wfn, int(np.prod(self.grid))
        local = np.zeros(n_r) + slope.local
        merged_slope = _merge_ket_pairs(slope.pairs, occupied=self.occupied)
        owned_temps: list = [chi for _, chi, owned in merged_slope if owned]
        z = None
        try:
            for orbitals, chi, _ in merged_slope:
                local = local + self.density(orbitals, chi)
            z = self.relax(slope.rhs, local, np.zeros(n_r) + slope.xc)
            local = local + self.density(self.occupied, z)
            merged_all = _merge_ket_pairs(
                [(orb, chi) for orb, chi, _ in merged_slope] + [(self.occupied, z)],
                occupied=self.occupied,
            )
            for _, chi, owned in merged_all:
                if owned:
                    owned_temps.append(chi)
            # The core charge moves with the atoms too and is seen through the xc potential: that of the
            # start, and that taken out of the energy unless it is the valence electrons' own.
            seen = local if self.nlcc else local + slope.xc
            core = np.asarray(self.kernel(seen)[1]).reshape(-1) + slope.core
            out = ionic_gradient(wfn, self.species, self.grid, local.reshape(self.grid), core.reshape(self.grid),
                                 truncation_2d=self.slab)
            if self.other is not None:
                weight = np.zeros(self.grid) + np.reshape(slope.start, self.grid if np.ndim(slope.start) else ())
                for species, sign in ((self.other, 1.0), (self.species, -1.0)):
                    out += sign * ionic_gradient(wfn, species, self.grid, weight, None, truncation_2d=self.slab)
            n_atoms = int(self.setup.atom_tau.shape[0])
            nonlocal_ = np.zeros((n_atoms, 3)) + slope.projector
            z_dense = self._get_dense_z()
            if z_dense is not None:
                from psp.vnl_ops import vnl_projector_gradient_dense_pack_program
                grad_dense = vnl_projector_gradient_dense_pack_program(self.mesh)
                for orbitals, chi, _ in merged_all:
                    nonlocal_ = nonlocal_ + np.asarray(here(grad_dense(
                        orbitals.rows, chi, z_dense, self.g, self.k_crys, self.vnl_pack)))
            else:
                from psp.vnl_ops import vnl_projector_gradient_streamed_program
                _, cap = self._resolve_vnl_stage_plan()
                grad_vnl = vnl_projector_gradient_streamed_program(self.mesh, mode="vnl", cap_bytes=cap)
                for orbitals, chi, _ in merged_all:
                    for left, right in _rows_in_parts(self.mesh, orbitals.rows, chi):
                        nonlocal_ = nonlocal_ + np.asarray(here(grad_vnl(
                            left, right, self.g, self.k_crys, self.live, self.vnl_pack)))
            # Projector tables run by species, inside a species as the WFN.
            kinds, types = np.asarray(self.setup.atom_z), np.asarray(wfn.atom_types, int)
            for kind in np.unique(kinds):
                out[types == kind] += nonlocal_[kinds == kind]
            if symmetrize and int(wfn.ntran) > 1:
                return symmetrized(out, wfn, self.prep.sym, self.grid)
            return out
        finally:
            safe_delete(*owned_temps)
            self.rest()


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
