"""psp/gvec_utils.py — G-vector bookkeeping for plane-wave calculations.

Master G-vector list, per-k selection, ngkmax computation,
and Davidson→QE reordering.
"""
from __future__ import annotations

import numpy as np


def build_master_gvec_list(crystal) -> tuple[np.ndarray, np.ndarray]:
    """Master G-vector list in QE convention (ecutrho-filtered).

    Ordering: primary |G|² (discretised for shell grouping), secondary
    lexicographic (g1, g2, g3).  Range per axis: [-N//2+1, N//2].

    Returns (G_master, G2_master): (ng, 3) int32 and (ng,) float64.
    """
    nx, ny, nz = int(crystal.fft_grid[0]), int(crystal.fft_grid[1]), int(crystal.fft_grid[2])
    gx = np.arange(-nx // 2 + 1, nx // 2 + 1)
    gy = np.arange(-ny // 2 + 1, ny // 2 + 1)
    gz = np.arange(-nz // 2 + 1, nz // 2 + 1)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    G_all = np.stack([Gx.ravel(), Gy.ravel(), Gz.ravel()], axis=-1).astype(np.int32)
    bdot = np.asarray(crystal.bdot, dtype=float)
    G2 = np.einsum("gi,ij,gj->g", G_all.astype(float), bdot, G_all.astype(float))

    mask = G2 <= float(crystal.ecutrho)
    G_f, G2_f = G_all[mask], G2[mask]

    G2_int = np.round(G2_f * 1e8).astype(np.int64)
    order = np.lexsort((G_f[:, 2], G_f[:, 1], G_f[:, 0], G2_int))
    return G_f[order], G2_f[order]


def select_gvecs_for_k(kvec, G_master, bdot, ecutwfc):
    """G-vectors for one k-point from the master list.

    Returns (Gk, mask_master): Gk is (ngk, 3) int, mask is (ng_master,) bool.
    """
    kvec = np.asarray(kvec, dtype=float)
    bdot = np.asarray(bdot, dtype=float)
    KG = G_master.astype(float) + kvec[None, :]
    KG2 = np.einsum("gi,ij,gj->g", KG, bdot, KG)
    mask = KG2 <= ecutwfc
    return G_master[mask], mask


def compute_ngkmax(kpoints, bdot, ecutwfc, fft_grid) -> int:
    """Max G-vector count across all k-points (for uniform JIT shapes)."""
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import fft_box_axes

    kpoints = np.asarray(kpoints, dtype=np.float64).reshape(-1, 3)
    bdot = np.asarray(bdot, dtype=np.float64)
    gx, gy, gz = fft_box_axes(fft_grid, xp=np)
    m00, m11, m22 = float(bdot[0, 0]), float(bdot[1, 1]), float(bdot[2, 2])
    m01 = float(bdot[0, 1] + bdot[1, 0])
    m02 = float(bdot[0, 2] + bdot[2, 0])
    m12 = float(bdot[1, 2] + bdot[2, 1])
    cutoff = float(ecutwfc)

    ngk_max = 0
    for kp in kpoints:
        ux = gx + kp[0]
        uy = gy + kp[1]
        uz = gz + kp[2]
        xy = (
            (m00 * ux * ux)[:, None]
            + (m11 * uy * uy)[None, :]
            + m01 * (ux[:, None] * uy[None, :])
        )
        kg_sq = (
            xy[:, :, None]
            + (m22 * uz * uz)[None, None, :]
            + (m02 * (ux[:, None] * uz[None, :]))[:, None, :]
            + (m12 * (uy[:, None] * uz[None, :]))[None, :, :]
        )
        ngk_max = max(ngk_max, int(np.count_nonzero(kg_sq <= cutoff)))
    return ngk_max


def reorder_to_qe(evecs_np, H_k, Gk_qe):
    """Reorder Davidson eigenvectors from |k+G|²-sorted to QE master order.

    Parameters
    ----------
    evecs_np : (nbnd, nspinor, ngkmax) — Davidson eigenvectors
    H_k : HamiltonianK — has .Gx, .Gy, .Gz, .mask
    Gk_qe : (ngk, 3) int — G-vectors in QE ordering for this k

    Returns
    -------
    coeffs_k : (nbnd, nspinor, ngk) — reordered coefficients
    """
    mask_dav = np.asarray(H_k.mask)
    nG_actual = int(mask_dav.sum())
    Gx_dav = np.asarray(H_k.Gx)[:nG_actual]
    Gy_dav = np.asarray(H_k.Gy)[:nG_actual]
    Gz_dav = np.asarray(H_k.Gz)[:nG_actual]

    dav_gvecs = np.stack([Gx_dav, Gy_dav, Gz_dav], axis=-1)
    dav_map = {tuple(dav_gvecs[i]): i for i in range(nG_actual)}

    ngk = Gk_qe.shape[0]
    reorder = np.array([dav_map[tuple(Gk_qe[ig])] for ig in range(ngk)])
    return evecs_np[:, :, reorder]
