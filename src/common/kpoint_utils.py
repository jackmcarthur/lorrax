"""Periodic fractional k-point matching helpers shared across GW, forces, and BSE.

Pure-NumPy/SciPy L1 physics utility: matches two sets of crystal-coordinate
k-points modulo integer reciprocal lattice vectors (``mod 1``) with optional
sign flip for time-reversal / inversion partners (``k`` vs ``-k``), optional
bijection enforcement, and optional integer umklapp shift return.
"""
from __future__ import annotations

import numpy as np

__all__ = ["match_kpoints_periodic"]

#: Pairwise product threshold above which ``match_kpoints_periodic`` switches
#: from O(n_dst * n_src) broadcasting to O(n log n) periodic ``cKDTree`` lookup.
_KDTREE_PAIR_THRESHOLD = 65_536


def _wrap_unit(arr: np.ndarray) -> np.ndarray:
    """Wrap fractional coordinates into ``[0, 1)`` (safe for IEEE-754 ``-1e-17 % 1 == 1``)."""
    w = np.mod(arr, 1.0)
    return np.where(w >= 1.0, 0.0, w)


def match_kpoints_periodic(
    k_dst,
    k_src,
    *,
    sign: int = -1,
    tol: float | None = 1.0e-6,
    require_bijection: bool = True,
    return_umklapp: bool = False,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, np.ndarray, float]:
    """Match each fractional k-point in ``k_dst`` to ``k_src`` modulo reciprocal lattice vectors.

    Computes ``d[i, j] = k_dst[i] + sign * k_src[j]`` wrapped to ``[-0.5, 0.5]``
    and chooses ``idx[i] = argmin_j max_c |d[i, j, c] - rint(d[i, j, c])|``:

    * ``sign = -1`` (default): matches ``k_dst[i] == +k_src[idx[i]] (mod 1)``.
    * ``sign = +1``: matches ``k_dst[i] == -k_src[idx[i]] (mod 1)`` (inversion partner).

    Parameters
    ----------
    k_dst, k_src : array-like of shape ``(n_dst, d)`` and ``(n_src, d)``
        Fractional k-point coordinates.
    sign : ``-1`` or ``+1``, default ``-1``
        Sign applied to ``k_src`` in ``k_dst + sign * k_src``.
    tol : float or None, default ``1e-6``
        Maximum allowed periodic residual (strictly ``max_err < tol``). Pass
        ``None`` to disable the residual refusal and inspect ``max_err`` directly.
    require_bijection : bool, default ``True``
        When True, requires ``len(k_dst) == len(k_src)`` and every source point
        to be matched exactly once.
    return_umklapp : bool, default ``False``
        When True, also return the integer reciprocal-lattice shift
        ``g0 = rint(k_dst + sign * k_src[idx])`` of shape ``(n_dst, d)``,
        dtype ``int32`` (i.e. ``k_dst[i] + sign * k_src[idx[i]] == g0[i]``).

    Returns
    -------
    idx : np.ndarray of shape ``(n_dst,)``, dtype ``int32``
        Best-matching source index for each row of ``k_dst``.
    g0 : np.ndarray of shape ``(n_dst, d)``, dtype ``int32``
        Only returned when ``return_umklapp=True``.
    max_err : float
        Worst L-infinity wrapped periodic distance across all matched rows.
    """
    if sign not in (-1, 1):
        raise ValueError(f"match_kpoints_periodic: sign must be -1 or +1, got {sign!r}")
    dst = np.asarray(k_dst, dtype=np.float64)
    src = np.asarray(k_src, dtype=np.float64)
    if dst.ndim != 2 or src.ndim != 2 or dst.shape[1] != src.shape[1]:
        raise ValueError(
            f"match_kpoints_periodic: expected 2D arrays with equal trailing dimension, "
            f"got {dst.shape} and {src.shape}"
        )
    n_dst, n_src = int(dst.shape[0]), int(src.shape[0])
    dim = int(dst.shape[1])
    if n_dst == 0:
        if require_bijection and n_src != 0:
            raise ValueError(
                f"k-point bijection failed: got {n_dst} destination points for {n_src} source points"
            )
        empty_idx = np.zeros((0,), dtype=np.int32)
        if return_umklapp:
            return empty_idx, np.zeros((0, dim), dtype=np.int32), 0.0
        return empty_idx, 0.0
    if n_src == 0:
        raise ValueError(
            f"k-point match failed: cannot match {n_dst} destination points against empty source set"
        )
    if require_bijection and n_dst != n_src:
        raise ValueError(
            f"k-point bijection failed: got {n_dst} destination points for {n_src} source points"
        )
    if not (np.all(np.isfinite(dst)) and np.all(np.isfinite(src))):
        raise ValueError("k-point match failed: non-finite k-point coordinates")

    if n_dst * n_src > _KDTREE_PAIR_THRESHOLD:
        from scipy.spatial import cKDTree

        # Minimize |(dst + sign * src) mod 1| == periodic distance(dst, -sign * src).
        src_ref = _wrap_unit(-float(sign) * src)
        dst_ref = _wrap_unit(dst)
        tree = cKDTree(src_ref, boxsize=1.0)
        _, idx_raw = tree.query(dst_ref, k=1, p=np.inf)
        idx = np.asarray(idx_raw, dtype=np.int32)
        diff_m = dst + float(sign) * src[idx]
        g0_f = np.rint(diff_m)
        max_err = float(np.abs(diff_m - g0_f).max())
    else:
        diff = dst[:, None, :] + float(sign) * src[None, :, :]
        err = np.abs(diff - np.rint(diff)).max(axis=2)
        idx = err.argmin(axis=1).astype(np.int32)
        row_idx = np.arange(n_dst)
        max_err = float(err[row_idx, idx].max())
        g0_f = np.rint(diff[row_idx, idx]) if return_umklapp else None

    n_unique = int(np.unique(idx).size)
    if tol is not None and not (max_err < float(tol)):
        raise ValueError(
            f"k-point match error {max_err:.2e} >= {float(tol):.2e} "
            f"({n_unique}/{n_dst} unique matches, sign={sign:+d})"
        )
    if require_bijection and n_unique != n_dst:
        raise ValueError(
            f"k-point bijection failed: {n_unique}/{n_dst} unique matches "
            f"(max_err={max_err:.2e}, sign={sign:+d})"
        )
    if return_umklapp:
        return idx, g0_f.astype(np.int32), max_err
    return idx, max_err
