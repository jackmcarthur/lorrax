"""Gradient of the RPA correlation energy for all atoms from one backward pass."""
from __future__ import annotations

import numpy as np

from common.log import get_logger
from common.units import RYD_TO_EV

from .rpa_closure import ClosureStates, closure_response
from .rpa_relaxation import Relaxation, moved_projectors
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
