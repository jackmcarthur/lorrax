"""Periodic fractional k-point matching helpers shared across GW, forces, and BSE.

Pure-NumPy L1 physics utility: matches two sets of crystal-coordinate k-points
modulo integer reciprocal lattice vectors (``mod 1``) with optional sign flip
for time-reversal / inversion partners (``k`` vs ``-k``) and optional bijection
enforcement.
"""
from __future__ import annotations

import numpy as np

__all__ = ["match_kpoints_periodic"]


def match_kpoints_periodic(
    k_dst,
    k_src,
    *,
    sign: int = -1,
    tol: float | None = 1.0e-6,
    require_bijection: bool = True,
) -> tuple[np.ndarray, float]:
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

    Returns
    -------
    idx : np.ndarray of shape ``(n_dst,)``, dtype ``int32``
        Best-matching source index for each row of ``k_dst``.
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
    if n_dst == 0:
        if require_bijection and n_src != 0:
            raise ValueError(
                f"k-point bijection failed: got {n_dst} destination points for {n_src} source points"
            )
        return np.zeros((0,), dtype=np.int32), 0.0
    if n_src == 0:
        raise ValueError(
            f"k-point match failed: cannot match {n_dst} destination points against empty source set"
        )
    if require_bijection and n_dst != n_src:
        raise ValueError(
            f"k-point bijection failed: got {n_dst} destination points for {n_src} source points"
        )
    diff = dst[:, None, :] + float(sign) * src[None, :, :]
    err = np.abs(diff - np.rint(diff)).max(axis=2)
    idx = err.argmin(axis=1).astype(np.int32)
    max_err = float(err[np.arange(n_dst), idx].max())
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
    return idx, max_err
