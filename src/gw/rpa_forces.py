"""Gradient of the RPA correlation energy for all atoms from one backward pass."""
from __future__ import annotations

import numpy as np

from common.log import get_logger
from common.units import RYD_TO_EV

from . import band_tail as bt
from .rpa_closure import closure_response
from .rpa_relaxation import Relaxation, moved_projectors
from .rpa_stored import stored_response

log = get_logger(__name__)


def rpa_gradient(energy, wfn, meta, mesh_xy) -> tuple:
    """``dE_c/dR`` ``(n_at, 3)`` in Ry / bohr, and its parts by name.

    ``energy`` is a :class:`gw.rpa_energy.RpaEnergy` made with ``derivative = True``.
    """
    lap = bt.Laps(energy.receipt["seconds"])
    stored = stored_response(energy, wfn, meta, mesh_xy, lap=lap)
    closure = closure_response(energy, stored.occupied, stored.spheres, mesh_xy, lap=lap)
    problem = Relaxation(energy.crystal, stored.occupied, stored.spheres, wfn, mesh_xy)
    moved = None if energy.crystal.atoms is None else moved_projectors(energy.crystal, mesh_xy)
    chi_occupied = stored.chi_occupied + closure.chi
    n_bands, g_bands = problem.pairs(stored.bands.rows, stored.chi, moved)
    n_occupied, g_occupied = problem.pairs(stored.occupied.rows, chi_occupied, moved)
    explicit = n_bands + n_occupied + closure.potential
    lap("explicit terms")
    z, n_z, (steps, residual) = problem.solve(stored.rhs + closure.rhs, explicit)
    lap("occupied response")
    n_relaxed, g_relaxed = problem.pairs(stored.occupied.rows, z, moved)
    parts = dict(local=problem.local_gradient(explicit + n_relaxed), bands=g_bands,
                 occupied=g_occupied, relaxation=g_relaxed)
    if closure.projector.size:
        parts["closure projectors"] = closure.projector
    gradient = sum(x for x in parts.values() if x.size)
    lap("ionic contraction")
    energy.receipt.update(relaxation_steps=steps, relaxation_residual=residual,
                          net_mev=float(np.abs(gradient.sum(axis=0)).max() * RYD_TO_EV * 1000))
    log.info(f"  RPA correlation forces: response of the occupied states in {steps} steps; largest "
             f"component {np.abs(gradient).max() * RYD_TO_EV * 1000:.2f} meV/bohr, net "
             f"{energy.receipt['net_mev']:.3f}")
    return gradient, parts
