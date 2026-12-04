"""The Coulomb refinement stage of the centroid selection: what it requires of the wavefunction file.

The stage itself (``refine_selection``: probes, objective, descent, closure verdict) is not ported yet; this module
holds its refusals, which depend on nothing else.
"""
from __future__ import annotations

import numpy as np


def _refuse(name: str, got: str, want: str, why: str, fix: str):
    raise ValueError(f"GATE {name}: got: {got}; want: {want}; why: {why}; fix: {fix}")


def grid_kpoints(kpts_stored, kgrid, shift) -> np.ndarray:
    """The exact nodes ``(i + shift) / kgrid`` of the uniform grid that the stored k list is, in the stored order.

    ``kpts_stored (n_k, 3)`` crystal coordinates as the file has them (often rounded to nine digits); ``kgrid (3,)``
    ints; ``shift (3,)`` in grid steps.  Returns ``(n_k, 3) float64``.  A stored k is IDENTIFIED with its nearest
    node, in the same reciprocal-lattice image as stored (the wavefunction loader pairs every k with its own G list,
    so wrapping k into [0, 1) here would shift its Miller indices); the list is accepted iff that map, taken modulo
    the grid, is a bijection onto the whole grid (an integer test).  With exact nodes
    ``k + q - k[kq]`` is an exact integer vector, which the probe projection and the Fourier series of the probe
    couplings need.  Refuses ``GATE refine_wfn_kgrid`` otherwise.
    """
    k = np.asarray(kpts_stored, dtype=np.float64).reshape(-1, 3)
    n = np.asarray(kgrid, dtype=np.int64)
    s = np.asarray(shift, dtype=np.float64)
    node = np.rint(k * n - s).astype(np.int64)          # NOT wrapped: the loader pairs each k with its own G list
    idx = node % n
    keys, counts = np.unique(np.ravel_multi_index(tuple(idx.T), tuple(n)), return_counts=True)
    if len(k) != int(n.prod()) or keys.size != len(k):
        twice = np.unravel_index(keys[counts > 1][:1], tuple(n)) if np.any(counts > 1) else None
        got = (f"{len(k)} k-points on {keys.size} distinct nodes"
               + (f" (node {[int(v[0]) for v in twice]} is stored more than once)" if twice else ""))
        _refuse("refine_wfn_kgrid", got, f"each of the {int(n.prod())} nodes of the {n.tolist()} grid with shift "
                f"{s.tolist()} exactly once", "pair densities couple k to k + q, and both must be nodes of one "
                "uniform grid", "write the wavefunctions on the full uniform grid, or use --refine none")
    return (node + s) / n


def occupied_count(occupations) -> int:
    """Number of occupied bands, the same at every k: the projector ``D`` of the exchange term ``J_x``.

    ``occupations (..., n_k, n_band)`` as the file stores them.  Refuses ``GATE refine_occupations`` unless every
    entry is 0 or 1 and every k (and spin) fills the same lowest bands: with smeared or k-dependent filling
    ``D`` is not a projector on a band window and ``J_x`` as defined is not the exchange residual.
    """
    occ = np.asarray(occupations, dtype=np.float64)
    occ = occ.reshape(-1, occ.shape[-1])
    count = int(round(float(occ[0].sum())))
    want = np.arange(occ.shape[-1]) < count
    bad = np.flatnonzero(np.any(occ != want[None, :], axis=1))
    if bad.size:
        _refuse("refine_occupations", f"k-point {int(bad[0])} with occupations {occ[bad[0]].tolist()}",
                f"the lowest {count} bands filled (occupation exactly 1) at every k, as at the first",
                "J_x is the exchange residual of an occupied band window", "use --refine none for a metal or a "
                "smeared calculation")
    return count


def require_charge_channel(density_mode: str) -> None:
    """Refuse ``GATE refine_density_mode`` for the transverse (current) set: the objective is the Coulomb energy of
    the fit residual of CHARGE pair densities."""
    if density_mode != "scalar":
        _refuse("refine_density_mode", f"--density-mode {density_mode}", "--density-mode scalar",
                "the Coulomb objective is defined for charge pair densities; the transverse set has another kernel",
                "use --refine none for the transverse set")
