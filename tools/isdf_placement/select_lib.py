"""Point selection for the off-grid lane: the production pipeline with and without the FFT-grid snap.

Both arms share LORRAX's own weighted orbit Lloyd loop (same weight, same seed, same representatives).

* ``on-grid``  : LORRAX's ``_snap_and_unfold`` (snap representatives to the FFT grid, unfold on the grid,
                 refill the pool with the highest-weight free grid orbits), i.e. production.
* ``off-grid`` : representatives stay where Lloyd left them; a representative within ``tol`` of a symmetry
                 element is projected onto it; every orbit is generated exactly in continuous coordinates.

Then the same orbit-blocked greedy prune on the dense q = 0 pair Gram of the pool (the rule LORRAX applies
through a sketch) keeps ``n_keep`` points.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh

import offgrid_lib as og

_MESH = None


def mesh():
    global _MESH
    if _MESH is None:
        _MESH = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    return _MESH


def kmeans_weight(ctx, power=5.0 / 6.0, symmetrize=True, sym=None):
    """LORRAX's k-means weight: (q = 0 pair-Gram diagonal)^(5/6) on the FFT grid, symmetrised when the grid
    is invariant under the operations."""
    d = np.asarray(ctx.weight0).reshape(ctx.grid)
    if symmetrize and sym is not None:
        from centroid.charge_density import symmetrize_on_grid
        d = np.asarray(symmetrize_on_grid(d, sym[0], sym[2]))
    return np.maximum(d, 0.0) ** power


def lloyd_reps(wfn, weight, n_rep, seed, sym):
    """Orbit representatives from LORRAX's weighted Lloyd loop (continuous fractional coordinates)."""
    from centroid import kmeans_isdf as km
    R, Rinv, tau = sym
    n_rtot = int(np.prod(weight.shape))
    init, _ = km._decide_init_method(int(n_rep), n_rtot)
    _, cent, steps, _ = km.weighted_kmeans_jax(
        wfn.avec * og.BOHR_ANG, weight, N_c=int(n_rep), seed=int(seed), mesh=mesh(), mesh_axis=("x", "y"),
        init_method=init, R=jnp.asarray(R), Rinv=jnp.asarray(Rinv), tau=jnp.asarray(tau), return_labels=False)
    return np.asarray(cent), int(steps)


def pool_ongrid(reps, wfn, weight, sym, m_cand):
    """Production pool: FFT-grid points in complete orbits. Returns (fractional points, orbit ids)."""
    # The orbit-aware branch of centroid.kmeans_cli._snap_and_unfold, statement for statement (that module
    # starts the LORRAX runtime on import, so it cannot be imported as a library here).
    from centroid.kmeans_isdf import snap_centroids_to_grid, _restore_orbit_pool
    from symmetry_maps import unfold_orbit_unique_with_id
    R, Rinv, tau = sym
    fft_grid = wfn.fft_grid
    _, reps_snapped, _ = snap_centroids_to_grid(reps, fft_grid, deduplicate=False)
    unfolded, orbit_id = unfold_orbit_unique_with_id(reps_snapped, np.asarray(Rinv), np.asarray(tau))
    idx, snapped, _ = snap_centroids_to_grid(unfolded, fft_grid, deduplicate=False)
    before = len(idx)
    idx = _restore_orbit_pool(idx, fft_grid, weight, Rinv, tau, int(m_cand))
    if len(idx) > before:
        snapped = idx.astype(float) / np.asarray(fft_grid)
        unfolded, orbit_id = unfold_orbit_unique_with_id(snapped, np.asarray(Rinv), np.asarray(tau))
        idx, snapped, _ = snap_centroids_to_grid(unfolded, fft_grid, deduplicate=False)
    pts = np.asarray(idx, float) / np.asarray(wfn.fft_grid)
    assert len(np.unique(np.asarray(idx), axis=0)) == len(idx), "duplicate grid points in the on-grid pool"
    return pts, np.asarray(orbit_id)


def pool_offgrid(reps, wfn, sym, tol_bohr):
    R, Rinv, tau = sym
    return og.unfold_continuous(reps, Rinv, tau, wfn.avec, tol_bohr)


def grid_spacing(wfn):
    """Largest distance between adjacent FFT-grid planes' points along the lattice vectors (bohr)."""
    return float(max(np.linalg.norm(wfn.avec[a]) / wfn.fft_grid[a] for a in range(3)))


def gram_q0(ctx, pts):
    x = ctx.psi_points(pts)
    g = 0.0
    for ik in range(x.shape[0]):
        g = g + og._pair_kernel(x[ik, :ctx.nl], x[ik, :ctx.nl], x[ik], x[ik])
    return np.asarray(g)


def prune(ctx, pts, orbit_id, n_keep):
    keep, rank = og.prune_orbit_blocked(gram_q0(ctx, pts), orbit_id, n_keep)
    return pts[keep], np.asarray(orbit_id)[keep], rank
