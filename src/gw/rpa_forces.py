"""Gradient of the RPA energy for all atoms: one backward pass for the correlation, one response
for exact exchange in place of the xc energy of the DFT run."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from common.log import get_logger
from common.units import RYD_TO_EV

from .rpa_closure import ClosureStates, closure_response
from .rpa_relaxation import Relaxation, moved_projectors
from .rpa_rows import combine
from .rpa_stored import Contraction, Inner, load_states, response_terms

log = get_logger(__name__)


def rpa_gradient(energy) -> tuple:
    """``dE_c/dR`` ``(n_at, 3)`` in Ry / bohr, and its parts by name.

    ``energy`` is a :class:`gw.rpa_energy.RpaEnergy` made with ``derivative = True``.  With a WFN
    that uses crystal symmetry the parts belong to its q points; their sum is symmetrized.
    """
    prep, families = energy.preparation, energy.families
    lap, mesh = prep.lap, prep.mesh
    states = load_states(prep)
    lap("orbitals")
    sums = Contraction(states)
    sums.add(families, response_terms(states, prep.rule),
             Inner(states.occupied, states.top_ry, mesh), respond=True)
    chi_bands, chi_occupied, rhs = sums.result()
    lap("stored bands", chi_bands, rhs)
    closure = closure_response(prep, families["pull"], occupied_closure(prep, states),
                               states.spheres)
    lap("closure")
    problem = Relaxation(prep.crystal, states, prep.wfn, mesh)
    moved = None if prep.crystal.atoms is None else moved_projectors(prep.crystal, mesh)
    n_bands, g_bands = problem.pairs(states.bands.rows, chi_bands, moved)
    n_occupied, g_occupied = problem.pairs(
        states.occupied.rows, chi_occupied + closure.rotation(states.occupied.rows, mesh), moved)
    explicit = n_bands + n_occupied + closure.potential
    lap("explicit terms")
    z, n_z, (steps, residual) = problem.solve(rhs + closure.rhs, explicit)
    lap("occupied response")
    n_relaxed, g_relaxed = problem.pairs(states.occupied.rows, z, moved)
    parts = dict(local=problem.local_gradient(explicit + n_relaxed), bands=g_bands,
                 occupied=g_occupied, relaxation=g_relaxed)
    if closure.projector.size:
        parts["closure projectors"] = closure.projector
    gradient = symmetrize(sum(x for x in parts.values() if x.size), prep.wfn)
    lap("ionic contraction")
    prep.receipt.update(relaxation_steps=steps, relaxation_residual=residual,
                        net_mev=float(np.abs(gradient.sum(axis=0)).max() * RYD_TO_EV * 1000))
    log.info(f"  RPA correlation forces: response of the occupied states in {steps} steps; largest "
             f"component {np.abs(gradient).max() * RYD_TO_EV * 1000:.2f} meV/bohr, net "
             f"{prep.receipt['net_mev']:.3f}")
    return gradient, parts


def occupied_exchange(preparation, states):
    """``Sigma_x |psi_i>`` of the occupied orbitals, for all plane waves of their spheres.

    The varied orbital is on the FFT grid, the other three stand at the interpolation points.  The
    ``q + G = 0`` term is not in the fields: it multiplies ``psi_i`` by a number.
    """
    prep, mesh, occupied = preparation, states.mesh, states.occupied
    weight = jnp.asarray(-np.asarray(prep.q_weight))[:, None, None]
    fields = combine(prep.h.materialize_device(consume=False) * weight, states.fields, mesh,
                     conj=True)
    inner = Inner(occupied, states.top_ry, mesh)
    pairs = combine(inner.matrix(np.ones_like), inner.rows, mesh, conj=True)
    return combine(occupied.points, states.run(fields, pairs, pairs)[1], mesh)


def exchange_gradient(preparation) -> tuple:
    """``d(E_x - E_xc)/dR`` ``(n_at, 3)`` in Ry / bohr, its parts, and ``E_x`` in Ry per cell.

    ``E_x`` is the exact exchange of the occupied orbitals, ``E_xc`` what the DFT run has in its
    place.  Added to the correlation part and to the forces of that run, this is the gradient of
    the whole RPA energy.  The orbitals make neither energy stationary,

        dE = sum_i 2 Re <dpsi_i|R_i> - int V_xc drho_core,   R_i = (2 / N_k) (Sigma_x - V_xc) psi_i :

    both legs of ``E_x`` are the same orbitals, so one of them counts twice.  ``E_x`` comes without
    its ``q + G = 0`` term, a constant for full bands.
    """
    prep, mesh = preparation, preparation.mesh
    states = load_states(prep)
    problem = Relaxation(prep.crystal, states, prep.wfn, mesh)
    moved = None if prep.crystal.atoms is None else moved_projectors(prep.crystal, mesh)
    exchange, v_xc = occupied_exchange(prep, states), problem.xc()
    per_k, n_r = prep.g_s / states.n_k, v_xc.size
    value = 0.5 * per_k * problem.dot(states.occupied.rows, exchange)
    prep.lap("exact exchange", exchange)
    z, n_z, (steps, residual) = problem.solve(per_k * (exchange - problem.local(v_xc)),
                                              np.zeros(n_r))
    density, relaxation = problem.pairs(states.occupied.rows, z, moved)
    core = -v_xc * float(prep.wfn.cell_volume) / n_r
    parts = dict(local=problem.local_gradient(density, core=core), relaxation=relaxation)
    gradient = symmetrize(sum(x for x in parts.values() if x.size), prep.wfn)
    prep.lap("exchange response")
    prep.receipt.update(exchange_steps=steps, exchange_residual=residual)
    return gradient, parts, value


def symmetrize(vectors, wfn, tol: float = 1.0e-5) -> np.ndarray:
    """Mean over the space group of one polar vector per atom, ``(n_at, 3)`` Cartesian."""
    n = int(wfn.ntran)
    x, kind = np.asarray(wfn.atom_crys, float), np.asarray(wfn.atom_types)
    turn = np.rint(np.linalg.inv(np.asarray(wfn.sym_matrices[:n], float)))
    shift = np.asarray(wfn.translations[:n], float) / (2.0 * np.pi)
    cell = np.asarray(wfn.avec, float).T                            # columns: lattice vectors
    out = np.zeros_like(vectors)
    for r, t in zip(turn, shift):
        d = (x @ r.T + t)[:, None] - x[None]
        d = np.abs(d - np.rint(d)).max(axis=2) + (kind[:, None] != kind[None])
        image = d.argmin(axis=1)
        if d.min(axis=1).max() > tol or len(set(image)) != len(x):
            raise ValueError(
                f"GATE rpa_forces_symmetry: got: an atom {d.min(axis=1).max():.1e} from the image of "
                f"another one; want: below {tol:g} in crystal units; why: forces are averaged over "
                "the symmetry operations of the WFN; fix: symmetrize the positions of the DFT run.")
        out[image] += vectors @ (cell @ r @ np.linalg.inv(cell)).T
    return out / n


def occupied_closure(preparation, states) -> ClosureStates:
    """The occupied orbitals as chi0's closure counts them."""
    levels, occupied = preparation.levels, states.occupied
    weight = np.zeros(occupied.energy.shape)
    n = min(weight.shape[1], levels.occupation.shape[1])
    weight[:, :n] = levels.occupation[:, :n] / len(weight)
    return ClosureStates(occupied.rows, occupied.energy, weight * occupied.live,
                         preparation.crystal.atoms)
