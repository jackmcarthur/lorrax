"""Scalar-grid symmetrization for the centroid driver.

:func:`symmetrize_on_grid` averages a real field on the FFT grid over the
crystal's spatial Seitz operations through the symmetry service.
"""

from __future__ import annotations

import numpy as np

from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                                 # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

import symmetry_maps                                            # noqa: E402


def _symmetrize_via_canonical(f: np.ndarray, canonical: np.ndarray) -> np.ndarray:
    """Exact O(N_grid) Orbit-Stabilizer average using precomputed orbit canonical indices."""
    flat = f.ravel()
    if canonical.size != flat.size:
        raise ValueError(
            "canonical orbit table has wrong size: "
            f"{canonical.size} != {flat.size}")
    sums = np.bincount(canonical, weights=flat, minlength=flat.size)
    counts = np.bincount(canonical, minlength=flat.size)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return means[canonical].reshape(f.shape)


def symmetrize_on_grid(
    field: np.ndarray,
    sym_ops: np.ndarray,
    translations_frac: np.ndarray | None = None,
    *,
    canonical: np.ndarray | None = None,
    Rinv: np.ndarray | None = None,
) -> np.ndarray:
    """Average ``field`` over spatial Seitz operations on the FFT grid.

    With no translations, ``sym_ops`` are direct integer r-actions (the
    historical symmorphic API).  With ``translations_frac``, ``sym_ops`` are
    BGW reciprocal-space ``mtrx`` rows and the service builds the exact
    nonsymmorphic real-space pullback.  The latter is the centroid driver's
    atom-derived space-group path, evaluated in ``O(N_grid)`` via the
    Orbit-Stabilizer theorem over the shared :func:`grid_orbit_canonical`
    orbit partition (or directly using caller-supplied ``canonical``).
    """
    f = np.asarray(field, dtype=np.float64)
    if canonical is not None:
        return _symmetrize_via_canonical(f, np.asarray(canonical, dtype=np.int64).ravel())
    N = np.asarray(f.shape, dtype=np.int64)
    ops = np.asarray(sym_ops, dtype=np.int64).reshape(-1, 3, 3)
    if translations_frac is None:
        if ops.shape[0] <= 1:
            return f
        _, _, ok = symmetry_maps.lattice_integer_action(
            N, ops, np.zeros((ops.shape[0], 3), dtype=np.float64))
        ops = ops[ok]
        if ops.shape[0] == 0:
            return f
        if ops.shape[0] == 1 and np.array_equal(ops[0], np.eye(3, dtype=np.int64)):
            return f
        flat = f.ravel()
        acc = np.zeros_like(flat)
        for M in ops:
            acc += flat[symmetry_maps.grid_point_image_perm(N, M)]
        return (acc / ops.shape[0]).reshape(f.shape)

    tau = np.asarray(translations_frac, dtype=np.float64).reshape(-1, 3)
    if tau.shape[0] != ops.shape[0]:
        raise ValueError(
            "translations_frac must have one row per symmetry; "
            f"got {tau.shape[0]} for {ops.shape[0]} operations")
    if Rinv is not None:
        rinv_arr = np.asarray(Rinv, dtype=np.int64).reshape(-1, 3, 3)
        if rinv_arr.shape != ops.shape:
            rinv_arr = np.rint(np.linalg.inv(ops.astype(np.float64))).astype(np.int64)
    else:
        rinv_arr = np.rint(np.linalg.inv(ops.astype(np.float64))).astype(np.int64)
    ops, Rinv_f, tau_f, _ = symmetry_maps.filter_lattice_invariant_group(N, ops, rinv_arr, tau)
    if (ops.shape[0] <= 1
            and np.array_equal(ops[0], np.eye(3, dtype=np.int64))
            and float(np.max(np.abs(tau_f[0]))) <= 1.0e-12):
        return f
    from .kmeans_isdf import grid_orbit_canonical

    canon = grid_orbit_canonical(f.shape, Rinv_f, tau_f, R=ops, validate=False)
    return _symmetrize_via_canonical(f, canon)
