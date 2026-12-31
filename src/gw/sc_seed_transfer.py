"""Distributed cross-geometry QSGW Hamiltonian transfer via exact plane-wave overlaps.

Projects a converged or intermediate QP Hamiltonian ``H_old = U diag(E_QP) U^H``
from a source mean-field ``WFN.h5`` onto a target ionic geometry's ``WFN.h5``
sharing the same Bravais lattice and k-grid (even when ionic displacement
breaks point-group symmetry and changes IBZ count/ordering):

    dH_old(k) = U_old(k) diag(E_QP^old(k)) U_old(k)^H - diag(E_DFT^old(k))
    S(k)_{m,n} = <psi_m^old(k_old) | psi_n^new(k_new)>
    dH_new(k) = S(k)^H dH_old(k) S(k)
    H_new(k)  = diag(E_DFT^new(k)) + dH_new(k)

Every O(N_b^2) matrix stays 2-D sharded on ``P(None, 'x', 'y')`` via
``distrib_la.panel_matmul``, ``distrib_la.adjoint_face``, cached ``shard_map``
kernels, ``SlabIO`` streaming of ``U_mnk``, and the canonical ``_sc_eigh_bands``
eigensolver.  No monolithic ``(nk, N_b, N_b)`` tensor is ever materialized on
host or replicated across ranks.
"""
from __future__ import annotations

import functools
import os
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.log import get_logger
from common.units import RYD_TO_EV

log = get_logger("gw.sc_seed_transfer")

#: Relative Cartesian lattice mismatch tolerance.
LATTICE_REL_TOL = 1.0e-6

#: Fractional full-BZ k-point matching tolerance.
KPOINT_MATCH_TOL = 1.0e-6

#: G-sphere overlap fraction below which a warning is emitted.
GVEC_OVERLAP_WARN_FRACTION = 0.90

#: Minimum accepted singular value of S(k) (refusal threshold).
OVERLAP_SMIN_REFUSE = 0.1

#: Minimum singular value of S(k) below which a warning is emitted.
OVERLAP_SMIN_WARN = 0.7

#: Maximum accepted singular value of S(k) (guards non-orthonormal WFNs).
OVERLAP_SMAX_REFUSE = 1.0 + 1.0e-4

#: Negative Gram eigenvalue tolerance (numerical noise floor).
OVERLAP_GRAM_NEG_TOL = -1.0e-6

#: Hermitian asymmetry tolerance on projected H_new(k), in Ry.
HERMITICITY_TOL_RY = 1.0e-10

#: Maximum shifted Miller-index span safe against int64 overflow (span^3 < 2^63).
_MAX_MILLER_SPAN = 1_600_000

#: Number of k-points per chunk when fetching G-vectors for overlap matching.
_GVEC_MATCH_K_CHUNK = 64


def _safe_delete(*arrays) -> None:
    """Release device arrays without double-deleting aliases."""
    seen: set[int] = set()
    for arr in arrays:
        if arr is None or not isinstance(arr, jax.Array):
            continue
        if isinstance(arr, jax.core.Tracer):
            continue
        obj_id = id(arr)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if not arr.is_deleted():
            arr.delete()


# ---------------------------------------------------------------------------
# Exact full-BZ k-point bijection and umklapp Miller-index matching
# ---------------------------------------------------------------------------


def match_kpoints_full_bz(
    old_kpts: np.ndarray,
    new_kpts: np.ndarray,
    *,
    tol: float = KPOINT_MATCH_TOL,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the unique full-BZ bijection ``kf_new -> (kf_old, G0)`` modulo Z^3.

    Matches ``new_kpts[kf_new] - old_kpts[kf_old] == G0`` (with ``G0 in Z^3``)
    within ``tol`` in periodic crystal coordinates, handling symmetry breaking
    across ionic steps (different IBZ sizes and arbitrary full-BZ ordering).

    Returns ``(kf_old_for_new, g0_umklapp)`` with shapes ``(nk,)`` int64 and
    ``(nk, 3)`` int32.
    """
    from scipy.spatial import cKDTree

    old_arr = np.asarray(old_kpts, dtype=np.float64)
    new_arr = np.asarray(new_kpts, dtype=np.float64)
    if (old_arr.ndim != 2 or old_arr.shape[1] != 3
            or new_arr.ndim != 2 or new_arr.shape[1] != 3):
        raise ValueError(
            "GATE sc_seed_transfer_mismatch: full-BZ k-point tables must have "
            "shape (nk, 3).\n"
            f"  got:  old={old_arr.shape}, new={new_arr.shape}\n"
            "  want: matching (nk, 3) crystal k-point tables\n"
            "  why:  cross-geometry seeding maps every target k-point to its "
            "exact counterpart on the source geometry's full BZ.\n"
            "  fix:  regenerate both WFN.h5 files on the same k-grid.")
    if old_arr.shape[0] != new_arr.shape[0] or old_arr.shape[0] == 0:
        raise ValueError(
            "GATE sc_seed_transfer_mismatch: full-BZ k-point counts differ.\n"
            f"  got:  nk_old={old_arr.shape[0]}, nk_new={new_arr.shape[0]}\n"
            "  want: equal non-empty full-BZ k-point counts\n"
            "  why:  cross-geometry transfer requires a 1-to-1 full-BZ k-point "
            "bijection.\n"
            "  fix:  use matching k-grids for both geometries.")
    if not (np.all(np.isfinite(old_arr)) and np.all(np.isfinite(new_arr))):
        raise ValueError(
            "GATE sc_seed_transfer_mismatch: non-finite k-point coordinates.\n"
            "  got:  NaN or Inf in k-point table\n"
            "  want: finite crystal k-point coordinates\n"
            "  why:  umklapp matching requires finite crystal coordinates.\n"
            "  fix:  verify both WFN.h5 headers are valid.")

    nk = int(new_arr.shape[0])
    tol_f = float(tol)

    def _wrap_unit(arr: np.ndarray) -> np.ndarray:
        w = np.mod(arr, 1.0)
        # IEEE-754: np.mod(-1e-17, 1.0) can round to 1.0; cKDTree requires [0, 1).
        return np.where(w >= 1.0, 0.0, w)

    old_mod = _wrap_unit(old_arr)
    new_mod = _wrap_unit(new_arr)
    tree = cKDTree(old_mod, boxsize=1.0)
    cand_lists = tree.query_ball_point(new_mod, r=tol_f + 1.0e-12, p=np.inf)

    kf_old_for_new = np.full(nk, -1, dtype=np.int64)
    g0_umklapp = np.zeros((nk, 3), dtype=np.int32)
    used_old = np.zeros(nk, dtype=bool)

    for kf_new in range(nk):
        valid: list[tuple[int, np.ndarray]] = []
        for cand in cand_lists[kf_new]:
            diff = new_arr[kf_new] - old_arr[cand]
            g0 = np.rint(diff)
            if float(np.max(np.abs(diff - g0))) <= tol_f:
                valid.append((int(cand), g0.astype(np.int32)))
        if len(valid) != 1:
            raise ValueError(
                "GATE sc_seed_transfer_mismatch: full-BZ k-point lacks a "
                "unique match in the source WFN.\n"
                f"  got:  kf_new={kf_new} ({new_arr[kf_new].tolist()}) "
                f"matched {len(valid)} source k-point(s) within tol={tol_f:.1e}\n"
                "  want: exactly 1 matching source k-point modulo Z^3 for every "
                "target k-point\n"
                "  why:  plane-wave overlap S(k) is defined only between "
                "identical crystal k-points (up to a reciprocal-lattice vector).\n"
                "  fix:  use matching k-grid and k-shift in both SCF/NSCF runs.")
        kf_old, g0_vec = valid[0]
        if used_old[kf_old]:
            raise ValueError(
                "GATE sc_seed_transfer_mismatch: full-BZ k-point mapping is "
                "not bijective.\n"
                f"  got:  source k-point kf_old={kf_old} matched multiple "
                f"target k-points (including kf_new={kf_new})\n"
                "  want: 1-to-1 bijection between source and target full-BZ k-points\n"
                "  why:  duplicate k-point matches indicate distinct k-shifts or "
                "corrupted k-tables.\n"
                "  fix:  verify both WFN.h5 files share the same k-grid and k-shift.")
        used_old[kf_old] = True
        kf_old_for_new[kf_new] = kf_old
        g0_umklapp[kf_new] = g0_vec

    return kf_old_for_new, g0_umklapp


def match_gvecs_umklapp(
    g_old: np.ndarray,
    g_new: np.ndarray,
    g0_shift: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Match logical Miller indices ``g_old == g_new + g0_shift`` exactly.

    Uses shifted base-``span`` int64 packing (overflow-safe up to
    ``span <= 1.6e6``) and returns ``(idx_old, idx_new)`` int32 index arrays
    for the common plane-wave basis at one k-point.
    """
    go = np.asarray(g_old, dtype=np.int64)
    gn = np.asarray(g_new, dtype=np.int64)
    g0 = np.asarray(g0_shift, dtype=np.int64).reshape(3)
    if go.ndim != 2 or go.shape[1] != 3 or gn.ndim != 2 or gn.shape[1] != 3:
        raise ValueError(
            "GATE sc_seed_transfer_gvecs: G-vector tables must have shape (ng, 3).\n"
            f"  got:  g_old={go.shape}, g_new={gn.shape}\n"
            "  want: (ng_old, 3) and (ng_new, 3) integer Miller tables\n"
            "  why:  exact plane-wave overlap requires valid integer Miller indices.\n"
            "  fix:  verify both WFN.h5 files carry valid wfns/gvecs tables.")
    if go.shape[0] == 0 or gn.shape[0] == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    gn_shifted = gn + g0[None, :]
    off = max(int(np.max(np.abs(go))), int(np.max(np.abs(gn_shifted))))
    span = 2 * off + 1
    if span > _MAX_MILLER_SPAN:
        raise ValueError(
            "GATE sc_seed_transfer_gvecs: Miller-index span exceeds int64 "
            "packing ceiling.\n"
            f"  got:  span={span} (max |G|={off})\n"
            f"  want: span <= {_MAX_MILLER_SPAN}\n"
            "  why:  unmasked FFT-box sentinel or corrupted G-vectors overflow "
            "base-span int64 packing.\n"
            "  fix:  slice gvecs to ngk_valid before matching and verify WFN.h5.")

    k_old = ((go[:, 0] + off) * span + (go[:, 1] + off)) * span + (go[:, 2] + off)
    k_new = (
        ((gn_shifted[:, 0] + off) * span + (gn_shifted[:, 1] + off)) * span
        + (gn_shifted[:, 2] + off)
    )
    if np.unique(k_old).size != k_old.size or np.unique(k_new).size != k_new.size:
        raise ValueError(
            "GATE sc_seed_transfer_gvecs: duplicate Miller indices inside a "
            "WFN G-sphere.\n"
            f"  got:  old_unique={np.unique(k_old).size}/{k_old.size}, "
            f"new_unique={np.unique(k_new).size}/{k_new.size}\n"
            "  want: strictly unique Miller indices within each k-point sphere\n"
            "  why:  duplicate G-vectors corrupt plane-wave inner products.\n"
            "  fix:  verify both WFN.h5 files and slice by ngk_valid.")

    _, idx_old, idx_new = np.intersect1d(
        k_old, k_new, assume_unique=True, return_indices=True,
    )
    return idx_old.astype(np.int32), idx_new.astype(np.int32)


# ---------------------------------------------------------------------------
# Cached 2-D sharded kernels (zero replication, zero per-k recompilation)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _gather_and_alltoall_2d_kernel(
    mesh: Mesh,
    ng_pad: int,
    nspinor: int,
    do_conj: bool,
):
    """Gather common G-vectors locally and transpose to ``P(None, 'x', 'y')``.

    Transforms ``(1, nb_pad, ns, ngkmax)`` at ``P(None, ('x', 'y'), None, None)``
    into ``(1, nb_pad, ns * ng_pad)`` at ``P(None, 'x', 'y')`` with ``-1`` pad
    slots mapped to exact zeros and optional conjugation folded in-register.
    """
    py = int(mesh.shape["y"])
    ng_p = int(ng_pad)
    ns = int(nspinor)
    ng_sub = ng_p // py
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local(psi_loc, idx_pad):
        m_loc = int(psi_loc.shape[1])
        ng_oob = jnp.int32(psi_loc.shape[3])
        idx_safe = jnp.where(idx_pad >= 0, idx_pad, ng_oob)
        gathered = jnp.take(
            psi_loc, idx_safe, axis=3, mode="fill", fill_value=0,
        ).astype(jnp.complex128)
        if do_conj:
            gathered = jnp.conj(gathered)
        if py == 1:
            return gathered.reshape((1, m_loc, ns * ng_p))
        x = gathered.reshape((1, m_loc, ns, py, ng_sub))
        if ns > 1:
            x = jnp.transpose(x, (0, 1, 3, 2, 4))
        x = x.reshape((1, m_loc, py * ns * ng_sub))
        from lxkit import all_to_all as lx_all_to_all
        return lx_all_to_all(
            x, axis_name="y", split_axis=2, concat_axis=1, tiled=True,
        )

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, ("x", "y"), None, None), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh)


@lru_cache(maxsize=32)
def _zero_2d_face_kernel(mesh: Mesh, nk: int, m_pad: int, n_pad: int):
    """Allocate a zero ``(nk, m_pad, n_pad)`` complex128 array on ``P(None, 'x', 'y')``."""
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    ml = int(m_pad) // px
    nl = int(n_pad) // py
    nk_i = int(nk)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local():
        return jnp.zeros((nk_i, ml, nl), dtype=jnp.complex128)

    sm = shard_map(
        _local, mesh=mesh, in_specs=(), out_specs=P(None, "x", "y"), check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh)


@lru_cache(maxsize=32)
def _scatter_tile_2d_kernel(mesh: Mesh):
    """Insert a 2-D sharded tile ``(1, bm_pad, bn_pad)`` at global ``(m0, n0)`` via ring ppermute.

    Keeps ``out_loc`` donated in-place on ``P(None, 'x', 'y')`` with zero
    ``all_gather`` and zero replication even when a tile straddles rank
    boundaries across ``'x'`` or ``'y'``.
    """
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    perm_x = [(i, (i + 1) % px) for i in range(px)]
    perm_y = [(i, (i + 1) % py) for i in range(py)]
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local(out_loc, tile_loc, m0_glob, n0_glob):
        if px == 1 and py == 1:
            return jax.lax.dynamic_update_slice(
                out_loc, tile_loc, (jnp.int32(0), m0_glob, n0_glob),
            )
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        ml = int(out_loc.shape[1])
        nl = int(out_loc.shape[2])
        tm = int(tile_loc.shape[1])
        tn = int(tile_loc.shape[2])
        bm = px * tm
        r_out = ix * ml + jnp.arange(ml, dtype=jnp.int32)
        c_out = iy * nl + jnp.arange(nl, dtype=jnp.int32)

        # Pass 1: route tile rows along 'x' into local row span [ix*ml, (ix+1)*ml).
        acc_x0 = jnp.zeros((1, ml, tn), dtype=out_loc.dtype)

        def _body_x(step, carry):
            acc_x, cur = carry
            src_ix = (ix - step) % px
            r_start = m0_glob + src_ix * tm
            idx_r = r_out - r_start
            in_r = (idx_r >= 0) & (idx_r < tm)
            picked = jnp.take(
                cur, jnp.where(in_r, idx_r, tm), axis=1, mode="fill", fill_value=0,
            )
            acc_x = jnp.where(in_r[None, :, None], picked, acc_x)
            cur = jax.lax.ppermute(cur, "x", perm_x)
            return acc_x, cur

        acc_x, _ = jax.lax.fori_loop(0, px, _body_x, (acc_x0, tile_loc))

        # Pass 2: route tile columns along 'y' into local col span [iy*nl, (iy+1)*nl).
        row_hit = (r_out >= m0_glob) & (r_out < m0_glob + bm)

        def _body_y(step, carry):
            acc_out, cur = carry
            src_iy = (iy - step) % py
            c_start = n0_glob + src_iy * tn
            idx_c = c_out - c_start
            in_c = (idx_c >= 0) & (idx_c < tn)
            picked = jnp.take(
                cur, jnp.where(in_c, idx_c, tn), axis=2, mode="fill", fill_value=0,
            )
            hit = row_hit[None, :, None] & in_c[None, None, :]
            acc_out = jnp.where(hit, picked, acc_out)
            cur = jax.lax.ppermute(cur, "y", perm_y)
            return acc_out, cur

        acc_out, _ = jax.lax.fori_loop(0, py, _body_y, (out_loc, acc_x))
        return acc_out

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", "y"), P(None, "x", "y"), P(), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh, donate_argnums=(0,))


@lru_cache(maxsize=32)
def _set_k_slice_2d_kernel(mesh: Mesh):
    """Write ``one_loc[0]`` into ``stack_loc[ik]`` in-place on ``P(None, 'x', 'y')``."""
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local(stack_loc, one_loc, ik_idx):
        return stack_loc.at[ik_idx].set(one_loc[0])

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", "y"), P(None, "x", "y"), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh, donate_argnums=(0,))


@lru_cache(maxsize=32)
def _get_k_slice_2d_kernel(mesh: Mesh):
    """Read ``stack_loc[ik:ik+1]`` on ``P(None, 'x', 'y')`` without replication."""
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local(stack_loc, ik_idx):
        return jax.lax.dynamic_slice_in_dim(stack_loc, ik_idx, 1, axis=0)

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh)


@lru_cache(maxsize=32)
def _all_finite_2d_kernel(mesh: Mesh):
    """Global finiteness reduction on a 2-D sharded array -> scalar bool on ``P()``."""
    rep_sh = NamedSharding(mesh, P())

    def _local(arr_loc):
        ok = jnp.all(jnp.isfinite(arr_loc)).astype(jnp.int32)
        return jax.lax.pmin(ok, ("x", "y")) != 0

    sm = shard_map(
        _local, mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False,
    )
    return jax.jit(sm, out_shardings=rep_sh)


@lru_cache(maxsize=32)
def _mask_rect_2d_kernel(
    mesh: Mesh,
    m_logical: int,
    n_logical: int,
    m_pad: int,
    n_pad: int,
):
    """Zero pad rows ``>= m_logical`` and pad columns ``>= n_logical`` on ``P(None, 'x', 'y')``."""
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    ml = int(m_pad) // px
    nl = int(n_pad) // py
    m_log = int(m_logical)
    n_log = int(n_logical)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local(mat_loc):
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        rows = ix * ml + jnp.arange(ml, dtype=jnp.int32)[:, None]
        cols = iy * nl + jnp.arange(nl, dtype=jnp.int32)[None, :]
        keep = (rows < m_log) & (cols < n_log)
        return jnp.where(keep[None, :, :], mat_loc, jnp.zeros((), dtype=mat_loc.dtype))

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", "y"),),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh)


@lru_cache(maxsize=32)
def _scale_cols_and_mask_2d_kernel(mesh: Mesh, nb_logical: int, nb_pad: int):
    """Compute ``U[:, :nb, :nb] * diag(e)`` with pad zeroed locally on ``P(None, 'x', 'y')``."""
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    ml = int(nb_pad) // px
    nl = int(nb_pad) // py
    nb_l = int(nb_logical)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local(u_loc, e_row):
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        rows = ix * ml + jnp.arange(ml, dtype=jnp.int32)[:, None]
        cols = iy * nl + jnp.arange(nl, dtype=jnp.int32)[None, :]
        in_log = (rows < nb_l) & (cols < nb_l)
        e_loc = jax.lax.dynamic_slice_in_dim(e_row, iy * nl, nl, axis=1)
        scaled = u_loc * e_loc[:, None, :].astype(u_loc.dtype)
        return jnp.where(in_log[None, :, :], scaled, jnp.zeros((), dtype=u_loc.dtype))

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", "y"), P(None, None)),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh)


@lru_cache(maxsize=32)
def _add_diag_and_zero_pad_2d_kernel(mesh: Mesh, nb_logical: int, nb_pad: int):
    """Add ``diag(diag_row)`` on logical bands ``[0, nb_logical)`` and zero pad slots."""
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    ml = int(nb_pad) // px
    nl = int(nb_pad) // py
    nb_l = int(nb_logical)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _local(mat_loc, diag_row):
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        rows = ix * ml + jnp.arange(ml, dtype=jnp.int32)[:, None]
        cols = iy * nl + jnp.arange(nl, dtype=jnp.int32)[None, :]
        in_log = (rows < nb_l) & (cols < nb_l)
        is_diag = (rows == cols) & (rows < nb_l)
        d_loc = jax.lax.dynamic_slice_in_dim(diag_row, ix * ml, ml, axis=1)
        masked = jnp.where(in_log[None, :, :], mat_loc, jnp.zeros((), dtype=mat_loc.dtype))
        return jnp.where(
            is_diag[None, :, :],
            masked + d_loc[:, :, None].astype(mat_loc.dtype),
            masked,
        )

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", "y"), P(None, None)),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=face_sh)


@lru_cache(maxsize=32)
def _max_abs_diff_2d_kernel(mesh: Mesh):
    """Return ``(all_finite, max|a - b|)`` on ``P(None, 'x', 'y')`` -> ``(P(), P())``."""
    rep_sh = NamedSharding(mesh, P())

    def _local(a_loc, b_loc):
        ok = (jnp.all(jnp.isfinite(a_loc)) & jnp.all(jnp.isfinite(b_loc))).astype(jnp.int32)
        fin = jax.lax.pmin(ok, ("x", "y")) != 0
        diff = jnp.max(jnp.abs(a_loc - b_loc))
        return fin, jax.lax.pmax(diff, ("x", "y"))

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, "x", "y"), P(None, "x", "y")),
        out_specs=(P(), P()),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=(rep_sh, rep_sh))


@lru_cache(maxsize=32)
def _conj_2d_kernel(mesh: Mesh):
    """Elementwise conjugation on ``P(None, 'x', 'y')``."""
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    @functools.partial(jax.jit, out_shardings=face_sh)
    def _fn(arr):
        return jnp.conj(arr)

    return _fn


@lru_cache(maxsize=32)
def _add_2d_kernel(mesh: Mesh):
    """Elementwise addition on ``P(None, 'x', 'y')`` with in-place donation of arg 0."""
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    @functools.partial(jax.jit, out_shardings=face_sh, donate_argnums=(0,))
    def _fn(acc, term):
        return acc + term

    return _fn


@lru_cache(maxsize=32)
def _scale_real_2d_kernel(mesh: Mesh):
    """Real scalar multiplication on ``P(None, 'x', 'y')``."""
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    @functools.partial(jax.jit, out_shardings=face_sh)
    def _fn(arr, scale):
        return arr * scale

    return _fn


@lru_cache(maxsize=32)
def _slice_carry_2d_kernel(mesh: Mesh, nb: int, out_sh: NamedSharding):
    """2-pass ring ``lax.ppermute`` slice from ``nb_pad`` to ``nb`` on ``P(None, 'x', 'y')``."""
    nb_i = int(nb)
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    if nb_i % px != 0 or nb_i % py != 0:
        raise ValueError(
            f"_slice_carry_kernel: nb={nb_i} must be divisible by "
            f"(px, py)=({px}, {py}) for P(None, 'x', 'y') carry layout."
        )
    ml_out = nb_i // px
    nl_out = nb_i // py
    perm_x = [(i, (i + 1) % px) for i in range(px)]
    perm_y = [(i, (i + 1) % py) for i in range(py)]

    def _local(arr_loc):
        nk_l = int(arr_loc.shape[0])
        ml_in = int(arr_loc.shape[1])
        nl_in = int(arr_loc.shape[2])
        if ml_in == ml_out and nl_in == nl_out:
            return arr_loc
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        r_out = ix * ml_out + jnp.arange(ml_out, dtype=jnp.int32)
        c_out = iy * nl_out + jnp.arange(nl_out, dtype=jnp.int32)

        # Pass 1: route rows along 'x' from input stride ml_in to output stride ml_out.
        acc_x0 = jnp.zeros((nk_l, ml_out, nl_in), dtype=arr_loc.dtype)

        def _body_x(step, carry):
            acc_x, cur = carry
            src_ix = (ix - step + px) % px
            r_start = src_ix * ml_in
            idx_r = r_out - r_start
            in_r = (idx_r >= 0) & (idx_r < ml_in)
            picked = jnp.take(
                cur, jnp.where(in_r, idx_r, ml_in),
                axis=1, mode="fill", fill_value=0,
            )
            acc_x = jnp.where(in_r[None, :, None], picked, acc_x)
            cur = jax.lax.ppermute(cur, "x", perm_x)
            return acc_x, cur

        acc_x, _ = jax.lax.fori_loop(0, px, _body_x, (acc_x0, arr_loc))

        # Pass 2: route cols along 'y' from input stride nl_in to output stride nl_out.
        acc_y0 = jnp.zeros((nk_l, ml_out, nl_out), dtype=arr_loc.dtype)

        def _body_y(step, carry):
            acc_y, cur = carry
            src_iy = (iy - step + py) % py
            c_start = src_iy * nl_in
            idx_c = c_out - c_start
            in_c = (idx_c >= 0) & (idx_c < nl_in)
            picked = jnp.take(
                cur, jnp.where(in_c, idx_c, nl_in),
                axis=2, mode="fill", fill_value=0,
            )
            acc_y = jnp.where(in_c[None, None, :], picked, acc_y)
            cur = jax.lax.ppermute(cur, "y", perm_y)
            return acc_y, cur

        acc_y, _ = jax.lax.fori_loop(0, py, _body_y, (acc_y0, acc_x))
        return acc_y

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=P(None, "x", "y"),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=out_sh)


@lru_cache(maxsize=32)
def _slice_carry_kernel(mesh: Mesh, nb: int, out_sh: NamedSharding):
    """Slice padded ``(nk, nb_pad, nb_pad)`` to logical ``(nk, nb, nb)`` carry layout.

    When ``out_sh`` is 2-D sharded ``P(None, 'x', 'y')`` on a multi-device mesh,
    delegates to :func:`_slice_carry_2d_kernel` (2-pass ring ``lax.ppermute``
    inside ``shard_map``) so resharding emits ZERO ``all_gather`` and uses O(1/P)
    memory per rank.
    """
    nb_i = int(nb)
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    if tuple(out_sh.spec) == (None, "x", "y") and (px > 1 or py > 1):
        return _slice_carry_2d_kernel(mesh, nb_i, out_sh)

    @functools.partial(jax.jit, out_shardings=out_sh)
    def _fn(arr):
        return arr[:, :nb_i, :nb_i]

    return _fn


# ---------------------------------------------------------------------------
# Distributed overlap computation & singular-value validation
# ---------------------------------------------------------------------------


def _pad_index_array(idx: np.ndarray, ng_pad: int) -> np.ndarray:
    """Pad 1-D G-index vector with ``-1`` sentinels to ``ng_pad``."""
    arr = np.asarray(idx, dtype=np.int32).reshape(-1)
    if arr.size > int(ng_pad):
        raise ValueError(
            f"G-index length {arr.size} exceeds padded extent ng_pad={ng_pad}.")
    if arr.size == int(ng_pad):
        return np.ascontiguousarray(arr, dtype=np.int32)
    out = np.full(int(ng_pad), -1, dtype=np.int32)
    out[:arr.size] = arr
    return out


def compute_band_overlap_2d(
    old_wfn,
    new_wfn,
    *,
    kf_old: int,
    kf_new: int,
    idx_old: np.ndarray,
    idx_new: np.ndarray,
    ng_pad: int,
    nb_old: int,
    nb_new: int,
    mesh: Mesh,
    panel_bytes: int,
    _max_band_block: int | None = None,
) -> jax.Array:
    """Compute ``S_k[0, m, n] = <psi_m^old(kf_old) | psi_n^new(kf_new)>`` on ``P(None, 'x', 'y')``.

    Loads wavefunctions sharded across ``('x', 'y')``, gathers matched G-vectors
    locally inside a cached ``shard_map``, transposes via ``lax.all_to_all`` to
    ``P(None, 'x', 'y')``, and contracts via ``distrib_la.panel_matmul``.  Tiles
    outer band blocks in multiples of ``P`` only when the whole active window
    would exceed admitted headroom (obeying the default ``chunk = 1`` doctrine).

    Returns ``(1, nb_old_pad, nb_new_pad)`` complex128 on ``P(None, 'x', 'y')``
    with zeros outside ``[:nb_old, :nb_new]``.
    """
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import panel_matmul
    from common.collectives import (
        device_put_process_local,
        device_put_process_local_cached,
    )
    from runtime.padding import padded_axis
    from runtime.tiles import tile_units

    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    if px != py:
        raise ValueError(
            f"compute_band_overlap_2d requires a square 2D mesh, got {px}x{py}.")
    p_dev = px * py
    ns = int(old_wfn.nspinor)
    ng_p = int(ng_pad)
    if ng_p <= 0 or ng_p % py != 0:
        raise ValueError(
            f"compute_band_overlap_2d: ng_pad={ng_p} must be a positive multiple of py={py}.")

    nb_old_i = int(nb_old)
    nb_new_i = int(nb_new)
    nb_old_pad = int(padded_axis(nb_old_i, p_dev, name="sc_seed_transfer.nb_old").carrier)
    nb_new_pad = int(padded_axis(nb_new_i, p_dev, name="sc_seed_transfer.nb_new").carrier)

    old_wfn.adopt_mesh(mesh)
    new_wfn.adopt_mesh(mesh)

    rep_sh = NamedSharding(mesh, P())
    gather_old = _gather_and_alltoall_2d_kernel(mesh, ng_p, ns, True)
    gather_new = _gather_and_alltoall_2d_kernel(mesh, ng_p, ns, False)
    wfn_spec = P(None, ("x", "y"), None, None)

    # Admit single-pass vs band-tiled execution via runtime.tiles.tile_units.
    # Each group of p_dev bands holds 1 band per rank of width ns * max_ng (2x for gather+input).
    max_ng = max(int(old_wfn.ngkmax), int(new_wfn.ngkmax), ng_p)
    bytes_per_group_per_rank = float(2 * ns * max_ng * 16)
    n_groups_old = nb_old_pad // p_dev
    n_groups_new = nb_new_pad // p_dev
    total_groups = n_groups_old + n_groups_new

    if _max_band_block is not None:
        blk = max(p_dev, (int(_max_band_block) // p_dev) * p_dev)
        use_tiled = (nb_old_pad > blk) or (nb_new_pad > blk)
        bm = min(nb_old_pad, blk)
        bn = min(nb_new_pad, blk)
    else:
        fit_groups = tile_units(bytes_per_group_per_rank, total_groups, floor=2)
        if fit_groups >= total_groups:
            use_tiled = False
            bm, bn = nb_old_pad, nb_new_pad
        else:
            use_tiled = True
            half_groups = max(1, fit_groups // 2)
            bm = min(nb_old_pad, half_groups * p_dev)
            bn = min(nb_new_pad, half_groups * p_dev)

    idx_old_dev = idx_new_dev = None
    psi_old = a_2d = psi_new = b_2d = tile_1k = out_face = None
    try:
        idx_old_dev = device_put_process_local(_pad_index_array(idx_old, ng_p), rep_sh)
        idx_new_dev = device_put_process_local(_pad_index_array(idx_new, ng_p), rep_sh)

        if not use_tiled:
            psi_old = old_wfn.load(
                bands=(0, nb_old_i), k=[int(kf_old)], sharding=wfn_spec, bispinor=False,
            )
            a_2d = gather_old(psi_old, idx_old_dev)
            _safe_delete(psi_old)
            psi_old = None

            psi_new = new_wfn.load(
                bands=(0, nb_new_i), k=[int(kf_new)], sharding=wfn_spec, bispinor=False,
            )
            b_2d = gather_new(psi_new, idx_new_dev)
            _safe_delete(psi_new)
            psi_new = None

            s_1k = panel_matmul(
                a_2d, b_2d, mesh=mesh, panel_bytes=int(panel_bytes),
                transa="N", transb="T",
            )
            _safe_delete(a_2d, b_2d)
            a_2d = b_2d = None
            return s_1k

        # Scale-out tiled path: outer band blocks in multiples of P, zero replication.
        out_face = _zero_2d_face_kernel(mesh, 1, nb_old_pad, nb_new_pad)()
        scatter_fn = _scatter_tile_2d_kernel(mesh)
        for m0 in range(0, nb_old_i, bm):
            m1 = min(nb_old_i, m0 + bm)
            psi_old = old_wfn.load(
                bands=(m0, m1), k=[int(kf_old)], sharding=wfn_spec, bispinor=False,
            )
            a_2d = gather_old(psi_old, idx_old_dev)
            _safe_delete(psi_old)
            psi_old = None
            m0_dev = device_put_process_local_cached(np.int32(m0), rep_sh)
            for n0 in range(0, nb_new_i, bn):
                n1 = min(nb_new_i, n0 + bn)
                psi_new = new_wfn.load(
                    bands=(n0, n1), k=[int(kf_new)], sharding=wfn_spec, bispinor=False,
                )
                b_2d = gather_new(psi_new, idx_new_dev)
                _safe_delete(psi_new)
                psi_new = None
                tile_1k = panel_matmul(
                    a_2d, b_2d, mesh=mesh, panel_bytes=int(panel_bytes),
                    transa="N", transb="T",
                )
                _safe_delete(b_2d)
                b_2d = None
                n0_dev = device_put_process_local_cached(np.int32(n0), rep_sh)
                out_face = scatter_fn(out_face, tile_1k, m0_dev, n0_dev)
                _safe_delete(tile_1k)
                tile_1k = None
            _safe_delete(a_2d)
            a_2d = None
        result = out_face
        out_face = None
        return result
    except BaseException:
        _safe_delete(psi_old, a_2d, psi_new, b_2d, tile_1k, out_face)
        raise
    finally:
        _safe_delete(idx_old_dev, idx_new_dev)


def validate_overlap_singular_values(
    S_1k: jax.Array,
    *,
    nb_old: int,
    nb_new: int,
    mesh: Mesh,
    config,
    panel_bytes: int,
    print_fn=None,
    eigh_kind: str | None = None,
) -> tuple[float, float]:
    """Validate finiteness and singular values of ``S_1k`` on ``P(None, 'x', 'y')``.

    Forms the smaller Gram matrix (``S^H S`` when ``nb_new <= nb_old``, else
    ``S S^H``) via ``panel_matmul`` and computes its eigenvalues through the
    canonical SC eigensolver (``_resolve_sc_eigh`` + ``_sc_eigh_bands(..., eigenvalues_only=True)``).

    Refuses with ``GATE sc_seed_transfer_overlap`` on non-finite values,
    negative Gram eigenvalues (< -1e-6), ``sigma_max > 1 + 1e-4``, or
    ``sigma_min < 0.1``.  Returns ``(sigma_min, sigma_max)``.
    """
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import panel_matmul
    from .qsgw_density import _eigh_pad_sentinel_kernel, _hermitise_on_band_grid
    from .sc_iteration import _resolve_sc_eigh, _sc_eigh_bands

    nb_old_i = int(nb_old)
    nb_new_i = int(nb_new)
    r = min(nb_old_i, nb_new_i)
    if r <= 0:
        raise ValueError(
            "GATE sc_seed_transfer_overlap: empty active band overlap.\n"
            f"  got:  nb_old={nb_old_i}, nb_new={nb_new_i}\n"
            "  want: nb_old > 0 and nb_new > 0\n"
            "  why:  cannot transfer a QP Hamiltonian across an empty subspace.\n"
            "  fix:  verify band_range in both the seed and target deck.")

    fin_dev = s_clean = gram_raw = gram_h = gram_eigh = evals_dev = None
    try:
        fin_dev = _all_finite_2d_kernel(mesh)(S_1k)
        is_fin = bool(jax.device_get(fin_dev))
        _safe_delete(fin_dev)
        fin_dev = None
        if not is_fin:
            raise ValueError(
                "GATE sc_seed_transfer_overlap: non-finite entries in band overlap S(k).\n"
                "  got:  NaN or Inf in S(k)\n"
                "  want: all finite overlap elements\n"
                "  why:  corrupted WFN coefficients invalidate Hamiltonian projection.\n"
                "  fix:  inspect both WFN.h5 files for non-finite wavefunctions.")

        m_pad = int(S_1k.shape[1])
        n_pad = int(S_1k.shape[2])
        if m_pad != nb_old_i or n_pad != nb_new_i:
            s_clean = _mask_rect_2d_kernel(
                mesh, nb_old_i, nb_new_i, m_pad, n_pad,
            )(S_1k)
            s_arg = s_clean
        else:
            s_arg = S_1k

        if nb_new_i <= nb_old_i:
            gram_raw = panel_matmul(
                s_arg, s_arg, mesh=mesh, panel_bytes=int(panel_bytes),
                transa="C", transb="N",
            )
            r_pad = n_pad
        else:
            gram_raw = panel_matmul(
                s_arg, s_arg, mesh=mesh, panel_bytes=int(panel_bytes),
                transa="N", transb="C",
            )
            r_pad = m_pad
        _safe_delete(s_clean)
        s_clean = None

        gram_h = _hermitise_on_band_grid(gram_raw, mesh)
        if gram_h is not gram_raw:
            _safe_delete(gram_raw)
        gram_raw = None

        # Stamp Gershgorin upper-bound sentinels on pad diagonals [r:r_pad] so
        # zero-padded rows/cols never masquerade as zero singular values and the
        # matrix stays on P(None, 'x', 'y') without slicing to an indivisible r.
        if r < r_pad:
            gram_eigh = _eigh_pad_sentinel_kernel(mesh, r, donate=True)(gram_h)
            gram_h = None
        else:
            gram_eigh = gram_h
            gram_h = None

        if eigh_kind is None:
            say = print_fn if print_fn is not None else (lambda *_a, **_k: None)
            eigh_kind = _resolve_sc_eigh(r_pad, mesh, config, print_fn=say, nk=1)
        evals_dev, _ = _sc_eigh_bands(
            gram_eigh, kind=eigh_kind, mesh_xy=mesh, config=config,
            eigenvalues_only=True,
        )
        _safe_delete(gram_eigh)
        gram_eigh = None

        lam = np.asarray(jax.device_get(evals_dev), dtype=np.float64)[0, :r]
        _safe_delete(evals_dev)
        evals_dev = None
    finally:
        _safe_delete(fin_dev, s_clean, gram_raw, gram_h, gram_eigh, evals_dev)

    if not np.all(np.isfinite(lam)):
        raise ValueError(
            "GATE sc_seed_transfer_overlap: non-finite Gram eigenvalues for S(k).\n"
            "  got:  NaN or Inf eigenvalue of S^H S\n"
            "  want: finite singular values in [0.1, 1.0 + 1e-4]\n"
            "  why:  overlap eigensolve failed numerically.\n"
            "  fix:  inspect both WFN.h5 files and retry.")

    lam_min = float(np.min(lam))
    lam_max = float(np.max(lam))
    if lam_min < OVERLAP_GRAM_NEG_TOL:
        raise ValueError(
            "GATE sc_seed_transfer_overlap: overlap Gram matrix is not positive "
            "semidefinite.\n"
            f"  got:  min eig(S^H S) = {lam_min:.3e}\n"
            f"  want: min eig(S^H S) >= {OVERLAP_GRAM_NEG_TOL:.1e}\n"
            "  why:  a significantly negative Gram eigenvalue indicates numerical "
            "corruption in S(k) or the eigensolve.\n"
            "  fix:  verify both WFN.h5 files.")

    sigma_min = float(np.sqrt(max(lam_min, 0.0)))
    sigma_max = float(np.sqrt(max(lam_max, 0.0)))
    if sigma_max > OVERLAP_SMAX_REFUSE:
        raise ValueError(
            "GATE sc_seed_transfer_overlap: overlap singular value exceeds 1 "
            "(non-orthonormal WFN or pseudobands).\n"
            f"  got:  sigma_max(S) = {sigma_max:.6f}\n"
            f"  want: sigma_max(S) <= {OVERLAP_SMAX_REFUSE:.6f}\n"
            "  why:  for orthonormal plane-wave orbitals in matching lattices, "
            "every singular value of S(k) must satisfy sigma_i <= 1.\n"
            "  fix:  supply orthonormal DFT wavefunctions (exact PW basis, no "
            "stochastic pseudobands) for both geometries.")
    if sigma_min < OVERLAP_SMIN_REFUSE:
        raise ValueError(
            "GATE sc_seed_transfer_overlap: source and target active subspaces "
            "have insufficient overlap for safe QSGW transfer.\n"
            f"  got:  sigma_min(S) = {sigma_min:.6f} (sigma_max = {sigma_max:.6f})\n"
            f"  want: sigma_min(S) >= {OVERLAP_SMIN_REFUSE:.2f}\n"
            "  why:  an ionic displacement or basis mismatch so large that a "
            "band loses >99% weight makes S^H dH_old S unreliable as a seed.\n"
            "  fix:  use a closer reference geometry, enlarge the active band "
            "window, or start this geometry from a cold DFT seed.")

    return sigma_min, sigma_max


# ---------------------------------------------------------------------------
# Distributed little-group symmetrization on the new geometry
# ---------------------------------------------------------------------------


def _project_stack_on_little_groups_2d(
    new_wfn,
    new_sym,
    H_pad_stack: jax.Array,
    ks,
    *,
    band_start: int,
    band_stop: int,
    nb_pad: int,
    mesh: Mesh,
    panel_bytes: int,
) -> tuple[jax.Array, float]:
    """Symmetrize ``H_pad_stack`` over each kept k-point's little group on ``P(None, 'x', 'y')``.

    Always derives spatial-operation count, IBZ parents, and antiunitary frame
    flags from ``new_wfn.symmetry()`` rather than ``new_sym``, because
    ``inputs.sym`` may be a ``SymMaps.trivial_view()`` when ISDF centroids are
    not orbit-closed.

    Skips immediately (zero reads, ``moved = 0.0``) when every kept k-point has
    a trivial little group (typical for symmetry-broken displaced geometries).
    """
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import panel_matmul
    from common.collectives import (
        device_put_process_local,
        device_put_process_local_cached,
    )
    from file_io.qp_wfn import (
        ORPHAN_GAUGE_UNITARITY_TOL,
        _fill_unitary_pad_diag_kernel,
        _unitarity_check_2d_kernel,
    )
    from runtime.padding import padded_axis
    from wfn_loader import IBZRows
    from .qsgw_density import _hermitise_on_band_grid

    nk_loop = int(H_pad_stack.shape[0])
    nb_new = int(band_stop) - int(band_start)
    file_sym = new_wfn.symmetry()
    n_spatial = int(np.asarray(file_sym.sym_matrices).shape[0])
    rows = (
        np.asarray(ks.rows, dtype=np.int32)
        if (ks is not None and not ks.is_identity)
        else np.arange(nk_loop, dtype=np.int32)
    )
    parents = np.asarray(file_sym.irr_idx_k, dtype=np.int32)[rows]
    frame = np.asarray(file_sym.sym_idx_k, dtype=np.int32)[rows] >= n_spatial

    unique_parents = list(dict.fromkeys(int(p) for p in parents.tolist()))
    groups = {p: [int(r) for r in new_wfn.little_group_rows(p)] for p in unique_parents}
    nontrivial_parents = [p for p in unique_parents if len(groups[p]) > 1]
    if not nontrivial_parents:
        return H_pad_stack, 0.0

    parent_to_iks: dict[int, list[int]] = {p: [] for p in nontrivial_parents}
    for ik, p in enumerate(parents.tolist()):
        if p in parent_to_iks:
            parent_to_iks[p].append(ik)

    py = int(mesh.shape["y"])
    ns = int(new_wfn.nspinor)
    ngk_by_parent = {
        p: int(new_wfn.ngk_valid(k=IBZRows((p,)), cache=False)[0])
        for p in nontrivial_parents
    }
    max_ng_lg = max(ngk_by_parent.values())
    ng_lg_pad = int(padded_axis(max_ng_lg, py, name="sc_seed_transfer.lg_ng").carrier)

    rep_sh = NamedSharding(mesh, P())
    wfn_spec = P(None, ("x", "y"), None, None)
    gather_conj = _gather_and_alltoall_2d_kernel(mesh, ng_lg_pad, ns, True)
    gather_plain = _gather_and_alltoall_2d_kernel(mesh, ng_lg_pad, ns, False)
    fill_pad = _fill_unitary_pad_diag_kernel(mesh, nb_new, int(nb_pad))
    check_u = _unitarity_check_2d_kernel(mesh, int(nb_pad), int(panel_bytes))
    get_k = _get_k_slice_2d_kernel(mesh)
    set_k = _set_k_slice_2d_kernel(mesh)
    zero_1k = _zero_2d_face_kernel(mesh, 1, int(nb_pad), int(nb_pad))
    add_2d = _add_2d_kernel(mesh)
    conj_2d = _conj_2d_kernel(mesh)
    scale_2d = _scale_real_2d_kernel(mesh)
    diff_2d = _max_abs_diff_2d_kernel(mesh)
    zero_g0 = np.zeros(3, dtype=np.int32)

    worst_moved = 0.0
    out_stack = H_pad_stack
    psi_p = child = idx_p_dev = idx_c_dev = a_2d = b_2d = None
    d_raw = d_1k = d_fin = d_err = d_conj = hd = term = None
    inv_size = proj_raw = proj_h = moved_fin = moved_k = None
    h_orig_by_ik: dict[int, jax.Array | None] = {}
    acc_by_ik: dict[int, jax.Array | None] = {}

    try:
        for p in nontrivial_parents:
            ngk_p = ngk_by_parent[p]
            g_parent = np.asarray(
                new_wfn.gvecs(k=IBZRows((p,)), cache=False)[0, :ngk_p], dtype=np.int32,
            )
            psi_p = new_wfn.load(
                bands=(int(band_start), int(band_stop)),
                k=IBZRows((p,)),
                sharding=wfn_spec,
                bispinor=False,
            )
            iks = parent_to_iks[p]
            h_orig_by_ik = {
                ik: get_k(
                    out_stack,
                    device_put_process_local_cached(np.int32(ik), rep_sh),
                )
                for ik in iks
            }
            acc_by_ik = {ik: zero_1k() for ik in iks}
            group_rows = groups[p]

            for row in group_rows:
                child, g_child = new_wfn.unfold_parent_by_row(psi_p, parent=p, row=row)
                idx_p, idx_c = match_gvecs_umklapp(
                    g_parent, np.asarray(g_child[:ngk_p], dtype=np.int32), zero_g0,
                )
                if int(idx_p.size) != ngk_p:
                    raise ValueError(
                        f"GATE qp_wfn_orphan_gauge: stored k row {p} and its "
                        f"unfolded little-group row {row} carry different G spheres."
                    )
                idx_p_dev = device_put_process_local(
                    _pad_index_array(idx_p, ng_lg_pad), rep_sh,
                )
                idx_c_dev = device_put_process_local(
                    _pad_index_array(idx_c, ng_lg_pad), rep_sh,
                )
                a_2d = gather_conj(psi_p, idx_p_dev)
                b_2d = gather_plain(child, idx_c_dev)
                _safe_delete(idx_p_dev, idx_c_dev, child)
                idx_p_dev = idx_c_dev = child = None

                d_raw = panel_matmul(
                    a_2d, b_2d, mesh=mesh, panel_bytes=int(panel_bytes),
                    transa="N", transb="T",
                )
                _safe_delete(a_2d, b_2d)
                a_2d = b_2d = None

                d_1k = fill_pad(d_raw)
                if d_1k is not d_raw:
                    _safe_delete(d_raw)
                d_raw = None

                d_fin, d_err = check_u(d_1k)
                fin_ok = bool(jax.device_get(d_fin))
                err_val = float(jax.device_get(d_err))
                _safe_delete(d_fin, d_err)
                d_fin = d_err = None
                if not (fin_ok and err_val <= ORPHAN_GAUGE_UNITARITY_TOL):
                    raise ValueError(
                        "GATE little_group_band_representation: parent "
                        f"{p}, operation row {row}: the overlap of bands "
                        f"[{band_start},{band_stop}) with their image is not unitary "
                        f"(max|DᴴD − 1| = {err_val:.2e} > {ORPHAN_GAUGE_UNITARITY_TOL:.0e}): "
                        "the band window cuts a multiplet."
                    )

                antiunitary = int(row) >= n_spatial
                d_conj = None
                for ik in iks:
                    if bool(frame[ik]):
                        if d_conj is None:
                            d_conj = conj_2d(d_1k)
                        d_use = d_conj
                    else:
                        d_use = d_1k
                    hd = panel_matmul(
                        h_orig_by_ik[ik], d_use, mesh=mesh, panel_bytes=int(panel_bytes),
                    )
                    term = panel_matmul(
                        d_use, hd, mesh=mesh, panel_bytes=int(panel_bytes), transa="C",
                    )
                    _safe_delete(hd)
                    hd = None
                    if antiunitary:
                        term_c = conj_2d(term)
                        _safe_delete(term)
                        term = term_c
                    acc_by_ik[ik] = add_2d(acc_by_ik[ik], term)
                    _safe_delete(term)
                    term = None
                _safe_delete(d_conj, d_1k)
                d_conj = d_1k = None

            _safe_delete(psi_p)
            psi_p = None
            inv_size = device_put_process_local(
                np.float64(1.0 / float(len(group_rows))), rep_sh,
            )
            for ik in iks:
                proj_raw = scale_2d(acc_by_ik[ik], inv_size)
                _safe_delete(acc_by_ik[ik])
                acc_by_ik[ik] = None
                proj_h = _hermitise_on_band_grid(proj_raw, mesh)
                if proj_h is not proj_raw:
                    _safe_delete(proj_raw)
                proj_raw = None
                moved_fin, moved_k = diff_2d(proj_h, h_orig_by_ik[ik])
                worst_moved = max(worst_moved, float(jax.device_get(moved_k)))
                _safe_delete(moved_fin, moved_k, h_orig_by_ik[ik])
                moved_fin = moved_k = None
                h_orig_by_ik[ik] = None
                out_stack = set_k(
                    out_stack,
                    proj_h,
                    device_put_process_local_cached(np.int32(ik), rep_sh),
                )
                _safe_delete(proj_h)
                proj_h = None
            _safe_delete(inv_size)
            inv_size = None
            h_orig_by_ik.clear()
            acc_by_ik.clear()
    except BaseException:
        _safe_delete(
            psi_p, child, idx_p_dev, idx_c_dev, a_2d, b_2d,
            d_raw, d_1k, d_fin, d_err, d_conj, hd, term,
            inv_size, proj_raw, proj_h, moved_fin, moved_k,
            *h_orig_by_ik.values(), *acc_by_ik.values(),
        )
        if out_stack is not H_pad_stack:
            _safe_delete(out_stack)
        raise

    return out_stack, worst_moved


# ---------------------------------------------------------------------------
# End-to-end cross-geometry QSGW Hamiltonian transfer
# ---------------------------------------------------------------------------


def _resolve_seed_wfn_path(input_dir: str, old_wfn_path: str, *, mesh: Mesh) -> str:
    """Resolve relative ``old_wfn_path`` against ``input_dir`` on rank 0."""
    from file_io.commit_state import rank0_read_payload

    def _resolve_r0() -> str:
        cand = os.fspath(old_wfn_path)
        if not os.path.isabs(cand):
            cand = os.path.abspath(os.path.join(os.fspath(input_dir), cand))
        return cand

    return str(rank0_read_payload(
        input_dir, stage="sc.resolve_seed_wfn_path", read=_resolve_r0, mesh=mesh,
    ))


def _transfer_qp_hamiltonian_with_role(
    inputs,
    artifact_path: str,
    old_wfn_path: str,
):
    """Build initial ``SCState`` and resolved ``initial_state_role`` for cross-geometry seeding."""
    from contextlib import ExitStack
    from dataclasses import replace as _replace
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import adjoint_face, panel_matmul
    import symmetry_maps
    from wfn_loader import WfnLoader
    from common.collectives import (
        device_put_process_local,
        device_put_process_local_cached,
    )
    from common.parallel_transport import (
        fingerprint_from_binding,
        wfn_fingerprint_collective,
    )
    from common.wfn_transforms import get_enk_bandrange
    from file_io.commit_state import agreed_path_exists
    from file_io.qp_wfn import (
        QP_WFN_UNITARITY_TOL,
        QPRotationsSlabSource,
        _admit_qp_rotation_panel_bytes,
        _fill_unitary_pad_diag_kernel,
        _unitarity_check_2d_kernel,
        authenticate_qp_rotations_source_wfn,
        read_qp_rotations_header_with_provenance,
    )
    from file_io.slab_io import SlabIO
    from runtime.padding import padded_axis
    from . import sc_report
    from .qsgw_density import _eigh_pad_sentinel_kernel, _hermitise_on_band_grid
    from .sc_iteration import (
        SCState,
        _carry_sharding,
        _classify_sc_partition,
        _midgap_efermi,
        _record_sc,
        _resolve_sc_eigh,
        _sc_eigh_bands,
        _solve_head_occupations,
        make_initial_state_from_qp_rotations,
    )

    mesh = inputs.mesh_xy
    new_wfn = inputs.wfn
    new_sym = inputs.sym
    resolved_old_wfn = _resolve_seed_wfn_path(inputs.input_dir, old_wfn_path, mesh=mesh)

    if not agreed_path_exists(resolved_old_wfn, is_file=True, mesh=mesh):
        raise ValueError(
            "GATE sc_seed_wfn_missing: sc_initial_qp_wfn_file does not exist "
            "or is not a regular file.\n"
            f"  got:  {resolved_old_wfn!r}\n"
            "  want: existing mean-field WFN.h5 corresponding to "
            "sc_initial_qp_rotations_file\n"
            "  why:  cross-geometry QSGW seeding authenticates U_mnk against the "
            "source WFN and computes plane-wave overlaps S(k).\n"
            "  fix:  provide a valid path to the source geometry's WFN.h5, or "
            "unset sc_initial_qp_wfn_file.")

    header = read_qp_rotations_header_with_provenance(artifact_path, mesh=mesh)

    H_pad_stack = None
    s_1k = u_raw = u_1k = u_fin = u_err = None
    e_qp_dev = ue_1k = h_old_1k = e_dft_old_dev = dh_old_1k = None
    tmp_1k = dh_new_1k = e_dft_new_dev = h_new_1k = h_new_dag = None
    h_fin = h_asym = h_new_herm = None
    h_for_eigh = e_pad_dev = u_pad_dev = H_carry = None

    try:
        with ExitStack() as wfn_stack:
            old_wfn = wfn_stack.enter_context(WfnLoader(resolved_old_wfn, mesh=mesh))
            old_fp = authenticate_qp_rotations_source_wfn(
                header, old_wfn, artifact_path=artifact_path, mesh=mesh,
            )
            new_fp = (
                fingerprint_from_binding(inputs.wfn_fingerprint_binding, new_wfn)
                if inputs.wfn_fingerprint_binding is not None
                else wfn_fingerprint_collective(new_wfn, mesh=mesh)
            )
            if str(old_fp) == str(new_fp):
                # Close old_wfn BEFORE same-geometry import opens/reads the same file.
                wfn_stack.close()
                log.info(
                    "  SC seed transfer: sc_initial_qp_wfn_file matches current WFN "
                    f"fingerprint ({str(new_fp)[:12]}); dispatching to same-geometry "
                    "QP seed import (zero overlap cost)."
                )
                same_inputs = _replace(inputs, initial_state_role="external_qp_seed")
                return (
                    make_initial_state_from_qp_rotations(same_inputs, artifact_path),
                    "external_qp_seed",
                )

            # ---- Pre-flight compatibility gates (before any coefficient read) ----
            old_nspin = int(old_wfn.nspin)
            new_nspin = int(new_wfn.nspin)
            if old_nspin != new_nspin or old_nspin != 1:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: spin channel count mismatch.\n"
                    f"  got:  old_wfn.nspin={old_nspin}, new_wfn.nspin={new_nspin}\n"
                    "  want: old_wfn.nspin == new_wfn.nspin == 1\n"
                    "  why:  cross-geometry QP transfer requires matching single-spin "
                    "WFN layout.\n"
                    "  fix:  ensure both geometries use nspin=1 WFNs.")

            old_nspinor = int(old_wfn.nspinor)
            new_nspinor = int(new_wfn.nspinor)
            if old_nspinor != new_nspinor:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: spinor component count mismatch.\n"
                    f"  got:  old_wfn.nspinor={old_nspinor}, new_wfn.nspinor={new_nspinor}\n"
                    "  want: old_wfn.nspinor == new_wfn.nspinor\n"
                    "  why:  scalar (nspinor=1) and spinor (nspinor=2) wavefunctions "
                    "cannot form an inner product.\n"
                    "  fix:  use matching scalar/SOC WFN.h5 files for both geometries.")

            art_nspinor = header.get("nspinor")
            if art_nspinor is not None and int(art_nspinor) != old_nspinor:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: rotations artifact nspinor "
                    "provenance disagrees with source WFN.\n"
                    f"  got:  artifact.nspinor={int(art_nspinor)}, "
                    f"old_wfn.nspinor={old_nspinor}\n"
                    "  want: matching nspinor provenance\n"
                    "  why:  spinor provenance mismatch indicates incompatible artifacts.\n"
                    "  fix:  pair the rotations file with the exact WFN.h5 that created it.")

            cfg_bispinor = bool(getattr(inputs.config, "bispinor", False))
            if cfg_bispinor and old_nspinor != 2:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: bispinor run requires 2-spinor "
                    "source WFN.\n"
                    f"  got:  config.bispinor=True, old_wfn.nspinor={old_nspinor}\n"
                    "  want: old_wfn.nspinor == 2\n"
                    "  why:  4-component bispinor runs operate on 2-component Pauli WFNs.\n"
                    "  fix:  supply a 2-spinor source WFN and rotations artifact.")

            art_bispinor = header.get("bispinor")
            if art_bispinor is not None and bool(art_bispinor) != cfg_bispinor:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: bispinor mode differs between "
                    "seed artifact and target run.\n"
                    f"  got:  artifact.bispinor={bool(art_bispinor)}, "
                    f"config.bispinor={cfg_bispinor}\n"
                    "  want: matching bispinor setting\n"
                    "  why:  4-component bispinor and 2-component/scalar QSGW "
                    "Hamiltonians represent different physical theories.\n"
                    "  fix:  match the relativity / bispinor setting across geometries.")

            a_old = float(old_wfn.alat) * np.asarray(old_wfn.avec, dtype=np.float64)
            a_new = float(new_wfn.alat) * np.asarray(new_wfn.avec, dtype=np.float64)
            lat_scale = max(1.0, float(np.max(np.abs(a_new))))
            lat_rel = float(np.max(np.abs(a_old - a_new))) / lat_scale
            if not np.isfinite(lat_rel) or lat_rel > LATTICE_REL_TOL:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: Cartesian Bravais lattice "
                    "vectors differ between source and target WFNs.\n"
                    f"  got:  max|A_old - A_new| / max(1, max|A_new|) = {lat_rel:.3e}\n"
                    f"  want: relative difference <= {LATTICE_REL_TOL:.1e}\n"
                    "  why:  exact plane-wave overlap <G_old | G_new> = delta(G_old, G_new) "
                    "holds only when reciprocal lattices coincide.\n"
                    "  fix:  use cross-geometry seeding only for fixed-cell ionic "
                    "displacements, or start from a cold DFT seed after cell changes.")

            old_kgrid = tuple(int(x) for x in old_wfn.kgrid)
            new_kgrid = tuple(int(x) for x in new_wfn.kgrid)
            art_kgrid = tuple(int(x) for x in header["kgrid"].tolist())
            if old_kgrid != new_kgrid or art_kgrid != old_kgrid:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: k-grid mismatch.\n"
                    f"  got:  old_wfn={old_kgrid}, new_wfn={new_kgrid}, "
                    f"artifact={art_kgrid}\n"
                    "  want: identical (nkx, nky, nkz) across source WFN, artifact, "
                    "and target WFN\n"
                    "  why:  cross-geometry projection maps each full-BZ k-point onto "
                    "its exact counterpart.\n"
                    "  fix:  match the k-grid across both geometries.")

            old_sym = old_wfn.symmetry()
            old_kpts_full = np.asarray(old_sym.unfolded_kpts, dtype=np.float64)
            new_kpts_full = np.asarray(new_sym.unfolded_kpts, dtype=np.float64)
            art_kpts_full = np.asarray(header["kpoints_crys"], dtype=np.float64)
            if art_kpts_full.shape != old_kpts_full.shape:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: artifact kpoints_crys shape "
                    "disagrees with source WFN full BZ.\n"
                    f"  got:  artifact={art_kpts_full.shape}, "
                    f"old_wfn={old_kpts_full.shape}\n"
                    "  want: matching full-BZ k-point tables\n"
                    "  why:  U_mnk rows must align with the source WFN symmetry frame.\n"
                    "  fix:  pair the artifact with the WFN.h5 that generated it.")
            dk_art = art_kpts_full - old_kpts_full
            dk_art -= np.rint(dk_art)
            if dk_art.size and (
                    not np.all(np.isfinite(dk_art))
                    or float(np.max(np.abs(dk_art))) > KPOINT_MATCH_TOL):
                dk_fin = bool(np.all(np.isfinite(dk_art)))
                dk_max = float(np.max(np.abs(dk_art))) if dk_fin else float("nan")
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: artifact kpoints_crys disagree "
                    "with source WFN symmetry unfolding.\n"
                    f"  got:  max periodic |dk| = {dk_max:.3e} (finite={dk_fin})\n"
                    f"  want: finite kpoints_crys with max periodic |dk| <= {KPOINT_MATCH_TOL:.1e}\n"
                    "  why:  U_mnk k-indexing must match old_wfn's full-BZ table.\n"
                    "  fix:  regenerate the rotations artifact from old_wfn.")

            art_star = header.get("star_tables")
            if art_star is not None:
                exp_irr, exp_sidx, exp_nsp = symmetry_maps.star_tables_of(old_sym)
                try:
                    art_irr_raw, art_sidx_raw, art_nsp_raw = art_star
                    art_irr = np.asarray(art_irr_raw, dtype=np.int32)
                    art_sidx = np.asarray(art_sidx_raw, dtype=np.int32)
                    art_nsp = int(art_nsp_raw)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "GATE sc_seed_transfer_mismatch: malformed star_tables in "
                        "rotations artifact.\n"
                        f"  got:  {exc}\n"
                        "  want: valid (irr_idx_k, sym_idx_k, n_sym_spatial) matching old_wfn\n"
                        "  why:  IBZ-stored U_mnk relies on star_tables to unfold to the full BZ.\n"
                        "  fix:  regenerate sc_initial_qp_rotations_file from old_wfn."
                    ) from exc
                if (art_nsp != int(exp_nsp)
                        or art_irr.shape != exp_irr.shape
                        or art_sidx.shape != exp_sidx.shape
                        or not np.array_equal(art_irr, exp_irr)
                        or not np.array_equal(art_sidx, exp_sidx)):
                    raise ValueError(
                        "GATE sc_seed_transfer_mismatch: artifact star_tables disagree "
                        "with source WFN symmetry tables.\n"
                        f"  got:  n_sym_spatial={art_nsp}, irr_shape={art_irr.shape}, "
                        f"sym_shape={art_sidx.shape}\n"
                        f"  want: n_sym_spatial={int(exp_nsp)}, irr_shape={exp_irr.shape}, "
                        f"sym_shape={exp_sidx.shape} matching old_wfn.symmetry()\n"
                        "  why:  IBZ-stored U_mnk unfolding (row mapping and TRS conjugation) "
                        "must match the source WFN's exact symmetry frame.\n"
                        "  fix:  regenerate sc_initial_qp_rotations_file from old_wfn.")

            kf_old_for_new, g0_for_new = match_kpoints_full_bz(
                old_kpts_full, new_kpts_full, tol=KPOINT_MATCH_TOL,
            )

            b0_old, b1_old = (int(x) for x in header["band_range"].tolist())
            b0_new, b1_new = (int(x) for x in inputs.band_slices.sigma_range)
            if b0_old != 0 or b0_new != 0:
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: cross-geometry QSGW seeding "
                    "requires band_start == 0 on both source and target.\n"
                    f"  got:  old_band_range=({b0_old}, {b1_old}), "
                    f"new_band_range=({b0_new}, {b1_new})\n"
                    "  want: b0_old == 0 and b0_new == 0\n"
                    "  why:  QSGW occupation and core invariants anchor the active "
                    "window at band 0.\n"
                    "  fix:  run QSGW with the active window starting at band 0.")
            if (b1_old <= b0_old or b1_new <= b0_new
                    or b1_old > int(old_wfn.nbands) or b1_new > int(new_wfn.nbands)):
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: invalid active band window.\n"
                    f"  got:  old=({b0_old}, {b1_old}) vs old_wfn.nbands={old_wfn.nbands}; "
                    f"new=({b0_new}, {b1_new}) vs new_wfn.nbands={new_wfn.nbands}\n"
                    "  want: 0 < b1_old <= old_wfn.nbands and 0 < b1_new <= new_wfn.nbands\n"
                    "  why:  wavefunction coefficients must exist for every active band.\n"
                    "  fix:  adjust ncond / number_bands_protected to fit within WFN.h5.")

            nb_old = b1_old - b0_old
            nb_new = b1_new - b0_new
            if tuple(int(s) for s in header["U_shape"][1:]) != (nb_old, nb_old):
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: stored U_mnk band shape "
                    "disagrees with artifact band_range.\n"
                    f"  got:  U_shape={header['U_shape']}, band_range=({b0_old}, {b1_old})\n"
                    f"  want: trailing shape ({nb_old}, {nb_old})\n"
                    "  why:  corrupted rotations artifact cannot be projected safely.\n"
                    "  fix:  regenerate sc_initial_qp_rotations_file.")

            e_old_qp_full = np.asarray(header["E_qp_nk_rydberg"], dtype=np.float64)
            if (e_old_qp_full.shape != (old_kpts_full.shape[0], nb_old)
                    or not np.all(np.isfinite(e_old_qp_full))):
                raise ValueError(
                    "GATE sc_seed_transfer_mismatch: invalid or non-finite "
                    "E_qp_nk_rydberg in seed artifact.\n"
                    f"  got:  shape={e_old_qp_full.shape}, "
                    f"finite={bool(np.all(np.isfinite(e_old_qp_full)))}\n"
                    f"  want: finite array of shape ({old_kpts_full.shape[0]}, {nb_old})\n"
                    "  why:  non-finite seed eigenvalues would poison H_new.\n"
                    "  fix:  regenerate sc_initial_qp_rotations_file.")

            seed_policy = header.get("sc_seed_policy")
            if seed_policy is not None and (
                    seed_policy["active_scissor"] is not None
                    or not np.all(seed_policy["protected_mask"])
                    or not np.all(seed_policy["in_range_mask"])):
                raise ValueError(
                    f"SC QP seed {artifact_path} carries an active-window scissor or "
                    "a partial band partition. Both were retired: every QP-window "
                    "identity keeps its full Sigma (owner rule 2026-09-22) and "
                    "nothing reads a seeded law. Seed from a run written after that "
                    "rule.")

            # ---- Kept loop k-points & batched/chunked padded G-index matching ----
            ks = getattr(inputs, "kstar", None)
            if ks is not None and not ks.is_identity:
                kf_new_rows = np.asarray(ks.rows, dtype=np.int64)
            else:
                kf_new_rows = np.arange(new_kpts_full.shape[0], dtype=np.int64)
            nk_loop = int(kf_new_rows.shape[0])
            kf_old_rows = np.asarray(
                [int(kf_old_for_new[int(kf_n)]) for kf_n in kf_new_rows.tolist()],
                dtype=np.int64,
            )

            old_wfn.adopt_mesh(mesh)
            new_wfn.adopt_mesh(mesh)

            ng_old_all = np.asarray(
                old_wfn.ngk_valid(k=kf_old_rows.tolist(), cache=False), dtype=np.int32,
            )
            ng_new_all = np.asarray(
                new_wfn.ngk_valid(k=kf_new_rows.tolist(), cache=False), dtype=np.int32,
            )

            g_matches: list[tuple[np.ndarray, np.ndarray]] = []
            min_g_frac = 1.0
            for c0 in range(0, nk_loop, _GVEC_MATCH_K_CHUNK):
                c1 = min(nk_loop, c0 + _GVEC_MATCH_K_CHUNK)
                chunk_o = kf_old_rows[c0:c1].tolist()
                chunk_n = kf_new_rows[c0:c1].tolist()
                g_o_chunk = np.asarray(
                    old_wfn.gvecs(k=chunk_o, cache=False), dtype=np.int32,
                )
                g_n_chunk = np.asarray(
                    new_wfn.gvecs(k=chunk_n, cache=False), dtype=np.int32,
                )
                for j in range(c1 - c0):
                    ik = c0 + j
                    kf_o = int(kf_old_rows[ik])
                    kf_n = int(kf_new_rows[ik])
                    g0_k = g0_for_new[kf_n]
                    ng_o = int(ng_old_all[ik])
                    ng_n = int(ng_new_all[ik])
                    g_o = g_o_chunk[j, :ng_o]
                    g_n = g_n_chunk[j, :ng_n]
                    idx_o, idx_n = match_gvecs_umklapp(g_o, g_n, g0_k)
                    n_common = int(idx_o.size)
                    if n_common == 0:
                        raise ValueError(
                            "GATE sc_seed_transfer_gvecs: zero common G-vectors between "
                            "source and target WFN spheres.\n"
                            f"  got:  ik={ik} (kf_old={kf_o}, kf_new={kf_n}, "
                            f"G0={g0_k.tolist()}), ng_old={ng_o}, ng_new={ng_n}, n_common=0\n"
                            "  want: n_common > 0 matching plane-wave components\n"
                            "  why:  disjoint G-spheres yield a zero overlap matrix S(k).\n"
                            "  fix:  verify matching lattice, k-shift, and ecutwfc in both WFNs.")
                    frac = float(n_common) / float(max(1, ng_o, ng_n))
                    min_g_frac = min(min_g_frac, frac)
                    if frac < GVEC_OVERLAP_WARN_FRACTION:
                        log.warning(
                            f"  SC seed transfer: k-point ik={ik} (kf_old={kf_o}, kf_new={kf_n}) "
                            f"shares only {100.0 * frac:.1f}% of G-vectors "
                            f"({n_common}/{max(ng_o, ng_n)} < 90%)."
                        )
                    g_matches.append((idx_o, idx_n))

            px = int(mesh.shape["x"])
            py = int(mesh.shape["y"])
            p_dev = px * py
            max_n_common = max(int(io.size) for io, _ in g_matches)
            ng_pad = int(padded_axis(max_n_common, py, name="sc_seed_transfer.ng_pad").carrier)
            nb_old_pad = int(padded_axis(nb_old, p_dev, name="sc_seed_transfer.nb_old").carrier)
            nb_new_pad = int(padded_axis(nb_new, p_dev, name="sc_seed_transfer.nb_new").carrier)

            # Admit panel_bytes and resolve overlap eigh solver ONCE outside loops (Bug Class 4 & 8).
            max_nb_pad = max(nb_old_pad, nb_new_pad)
            pb = _admit_qp_rotation_panel_bytes(
                mesh,
                u_bytes_per_rank=float(max_nb_pad * max_nb_pad * 16) / float(max(1, p_dev)),
                slab_bytes_per_rank=min(
                    float(256 << 20),
                    float(max_nb_pad * old_nspinor * ng_pad * 16) / float(max(1, p_dev)),
                ),
            )
            r_pad_ov = nb_new_pad if nb_new <= nb_old else nb_old_pad
            say_ov = inputs.print_fn if inputs.print_fn is not None else (lambda *_a, **_k: None)
            eigh_kind_ov = _resolve_sc_eigh(
                r_pad_ov, mesh, inputs.config, print_fn=say_ov, nk=1,
            )

            # Header-only DFT energy tables on full BZ (tiny, zero coefficient load).
            e_old_dft_full, _ = get_enk_bandrange(
                old_wfn, old_sym, (b0_old, b1_old), (b0_old, b1_old), nspinor=old_nspinor,
            )
            e_new_dft_full, _ = get_enk_bandrange(
                new_wfn, new_sym, (b0_new, b1_new), (b0_new, b1_new), nspinor=new_nspinor,
            )
            e_old_dft_full = np.asarray(e_old_dft_full, dtype=np.float64)
            e_new_dft_full = np.asarray(e_new_dft_full, dtype=np.float64)

            # ---- Stream U_old_1k via QPRotationsSlabSource + SlabIO & project ----
            u_src = QPRotationsSlabSource(
                artifact_path, header=header, kirr_to_kfull=kf_old_rows,
            )
            fill_u_pad = _fill_unitary_pad_diag_kernel(mesh, nb_old, nb_old_pad)
            check_u = _unitarity_check_2d_kernel(mesh, nb_old_pad, pb)
            scale_u_cols = _scale_cols_and_mask_2d_kernel(mesh, nb_old, nb_old_pad)
            sub_old_dft = _add_diag_and_zero_pad_2d_kernel(mesh, nb_old, nb_old_pad)
            add_new_dft = _add_diag_and_zero_pad_2d_kernel(mesh, nb_new, nb_new_pad)
            diff_2d = _max_abs_diff_2d_kernel(mesh)
            conj_2d = _conj_2d_kernel(mesh)
            set_k = _set_k_slice_2d_kernel(mesh)
            rep_sh = NamedSharding(mesh, P())
            rep2_sh = NamedSharding(mesh, P(None, None))

            H_pad_stack = _zero_2d_face_kernel(mesh, nk_loop, nb_new_pad, nb_new_pad)()
            worst_smin = float("inf")
            worst_smax = 0.0

            with SlabIO(u_src.rot_file, mode="r", mesh=mesh, group=u_src.group) as rot_io:
                for ik in range(nk_loop):
                    kf_o = int(kf_old_rows[ik])
                    kf_n = int(kf_new_rows[ik])
                    idx_o, idx_n = g_matches[ik]

                    s_1k = compute_band_overlap_2d(
                        old_wfn, new_wfn,
                        kf_old=kf_o, kf_new=kf_n,
                        idx_old=idx_o, idx_new=idx_n,
                        ng_pad=ng_pad, nb_old=nb_old, nb_new=nb_new,
                        mesh=mesh, panel_bytes=pb,
                    )
                    smin_k, smax_k = validate_overlap_singular_values(
                        s_1k, nb_old=nb_old, nb_new=nb_new,
                        mesh=mesh, config=inputs.config, panel_bytes=pb,
                        print_fn=inputs.print_fn, eigh_kind=eigh_kind_ov,
                    )
                    worst_smin = min(worst_smin, smin_k)
                    worst_smax = max(worst_smax, smax_k)

                    u_raw = rot_io.read_slab(
                        "U_mnk",
                        shape=(1, nb_old_pad, nb_old_pad),
                        offset=(int(u_src.src_rows[ik]), 0, 0),
                        valid_shape=(1, nb_old, nb_old),
                        partition_spec=P(None, "x", "y"),
                        dtype=np.complex128,
                    )
                    if bool(u_src.conj_flags[ik]):
                        u_c = conj_2d(u_raw)
                        _safe_delete(u_raw)
                        u_raw = u_c
                    u_1k = fill_u_pad(u_raw)
                    if u_1k is not u_raw:
                        _safe_delete(u_raw)
                    u_raw = None

                    u_fin, u_err = check_u(u_1k)
                    u_fin_ok = bool(jax.device_get(u_fin))
                    err_val = float(jax.device_get(u_err))
                    _safe_delete(u_fin, u_err)
                    u_fin = u_err = None
                    if not (u_fin_ok and err_val <= QP_WFN_UNITARITY_TOL):
                        raise ValueError(
                            "GATE sc_seed_transfer_mismatch: seed U_mnk is non-finite "
                            "or not unitary.\n"
                            f"  got:  ik={ik} (kf_old={kf_o}), finite={u_fin_ok}, "
                            f"max|U^H U - I| = {err_val:.3e}\n"
                            f"  want: finite U_mnk with max|U^H U - I| <= {QP_WFN_UNITARITY_TOL:.1e}\n"
                            "  why:  non-unitary seed eigenvectors corrupt H_old = U diag(E) U^H.\n"
                            "  fix:  regenerate sc_initial_qp_rotations_file.")

                    # H_old = U_old diag(E_old_QP) U_old^H; dH_old = H_old - diag(E_old_DFT)
                    e_qp_pad_h = np.zeros((1, nb_old_pad), dtype=np.float64)
                    e_qp_pad_h[0, :nb_old] = e_old_qp_full[kf_o]
                    e_dft_old_pad_h = np.zeros((1, nb_old_pad), dtype=np.float64)
                    e_dft_old_pad_h[0, :nb_old] = -e_old_dft_full[kf_o]

                    e_qp_dev = device_put_process_local(e_qp_pad_h, rep2_sh)
                    ue_1k = scale_u_cols(u_1k, e_qp_dev)
                    _safe_delete(e_qp_dev)
                    e_qp_dev = None

                    h_old_1k = panel_matmul(
                        ue_1k, u_1k, mesh=mesh, panel_bytes=pb, transa="N", transb="C",
                    )
                    _safe_delete(ue_1k, u_1k)
                    ue_1k = u_1k = None

                    e_dft_old_dev = device_put_process_local(e_dft_old_pad_h, rep2_sh)
                    dh_old_1k = sub_old_dft(h_old_1k, e_dft_old_dev)
                    _safe_delete(h_old_1k, e_dft_old_dev)
                    h_old_1k = e_dft_old_dev = None

                    # Project dH_new = S^H dH_old S
                    tmp_1k = panel_matmul(
                        dh_old_1k, s_1k, mesh=mesh, panel_bytes=pb, transa="N", transb="N",
                    )
                    _safe_delete(dh_old_1k)
                    dh_old_1k = None
                    dh_new_1k = panel_matmul(
                        s_1k, tmp_1k, mesh=mesh, panel_bytes=pb, transa="C", transb="N",
                    )
                    _safe_delete(s_1k, tmp_1k)
                    s_1k = tmp_1k = None

                    # H_new = diag(E_new_DFT) + dH_new
                    e_dft_new_pad_h = np.zeros((1, nb_new_pad), dtype=np.float64)
                    e_dft_new_pad_h[0, :nb_new] = e_new_dft_full[kf_n]
                    e_dft_new_dev = device_put_process_local(e_dft_new_pad_h, rep2_sh)
                    h_new_1k = add_new_dft(dh_new_1k, e_dft_new_dev)
                    _safe_delete(dh_new_1k, e_dft_new_dev)
                    dh_new_1k = e_dft_new_dev = None

                    # Verify Hermiticity on device via distrib_la.adjoint_face, then enforce exact.
                    h_new_dag = adjoint_face(h_new_1k, mesh=mesh)
                    h_fin, h_asym = diff_2d(h_new_1k, h_new_dag)
                    _safe_delete(h_new_dag)
                    h_new_dag = None
                    fin_ok = bool(jax.device_get(h_fin))
                    asym_ry = float(jax.device_get(h_asym))
                    _safe_delete(h_fin, h_asym)
                    h_fin = h_asym = None
                    if not fin_ok or asym_ry > HERMITICITY_TOL_RY:
                        raise ValueError(
                            "GATE sc_seed_transfer_hermiticity: projected H_new(k) "
                            "failed Hermiticity check.\n"
                            f"  got:  ik={ik} (kf_new={kf_n}), finite={fin_ok}, "
                            f"max|H - H^H| = {asym_ry:.3e} Ry\n"
                            f"  want: finite H_new with max|H - H^H| <= {HERMITICITY_TOL_RY:.1e} Ry\n"
                            "  why:  a non-Hermitian projected Hamiltonian indicates "
                            "numerical instability or corrupted inputs.\n"
                            "  fix:  inspect both WFN.h5 files and the rotations artifact.")

                    h_new_herm = _hermitise_on_band_grid(h_new_1k, mesh)
                    if h_new_herm is not h_new_1k:
                        _safe_delete(h_new_1k)
                    h_new_1k = None
                    H_pad_stack = set_k(
                        H_pad_stack,
                        h_new_herm,
                        device_put_process_local_cached(np.int32(ik), rep_sh),
                    )
                    _safe_delete(h_new_herm)
                    h_new_herm = None

        # Warn if worst singular value falls in the caution band [0.1, 0.7).
        if worst_smin < OVERLAP_SMIN_WARN:
            msg = (
                f"SC seed transfer: minimum overlap singular value sigma_min={worst_smin:.4f} "
                f"< {OVERLAP_SMIN_WARN:.1f} (sigma_max={worst_smax:.4f}, "
                f"min G-sphere overlap {100.0 * min_g_frac:.1f}%); large ionic displacement "
                "or band-subspace drift may slow initial QSGW convergence."
            )
            log.warning(f"  {msg}")
            sc_report.emit_row(
                "SC seed transfer warning",
                f"sigma_min={worst_smin:.4f} < {OVERLAP_SMIN_WARN:.1f} "
                f"(sigma_max={worst_smax:.4f})",
            )

        # Symmetrize over the NEW geometry's little groups on P(None, 'x', 'y').
        H_pad_stack, moved = _project_stack_on_little_groups_2d(
            new_wfn, new_sym, H_pad_stack, ks,
            band_start=b0_new, band_stop=b1_new, nb_pad=nb_new_pad,
            mesh=mesh, panel_bytes=pb,
        )

        # Diagonalize on P(None, 'x', 'y') through the canonical SC eigensolver.
        if nb_new < nb_new_pad:
            h_for_eigh = _eigh_pad_sentinel_kernel(
                mesh, nb_new, donate=False,
            )(H_pad_stack)
            h_eigh_arg = h_for_eigh
        else:
            h_eigh_arg = H_pad_stack
        eigh_kind = _resolve_sc_eigh(
            nb_new_pad, mesh, inputs.config, print_fn=inputs.print_fn, nk=nk_loop,
        )
        e_pad_dev, u_pad_dev = _sc_eigh_bands(
            h_eigh_arg, kind=eigh_kind, mesh_xy=mesh, config=inputs.config,
        )
        _safe_delete(h_for_eigh)
        h_for_eigh = None

        E_loop = np.asarray(jax.device_get(e_pad_dev), dtype=np.float64)[:, :nb_new]
        _safe_delete(e_pad_dev)
        e_pad_dev = None
        E_full = (
            E_loop if (ks is None or ks.is_identity)
            else np.asarray(ks.broadcast(E_loop), dtype=np.float64)
        )

        # Solve initial occupations and classify partition (keeping u_pad_dev sharded!).
        seed_enk = jnp.asarray(inputs.wfns_dft.enk).at[
            :, inputs.band_slices.sigma].set(
                jnp.asarray(E_full, dtype=inputs.wfns_dft.enk.dtype))
        occ_state, head_surface_weight_kn = _solve_head_occupations(inputs, seed_enk)
        seed_mu_ry = (
            float(occ_state.mu_ry) if occ_state is not None
            else float(_midgap_efermi(jnp.asarray(E_full), int(inputs.meta.nelec)))
        )
        transfer_inputs = _replace(
            inputs, initial_state_role="external_qp_geometry_transfer",
        )
        partition, _, _, _ = _classify_sc_partition(
            E_loop, u_pad_dev, occ_state, previous_partition=None, iteration=0,
            inputs=transfer_inputs, current_mu_ry=seed_mu_ry,
        )
        _safe_delete(u_pad_dev)
        u_pad_dev = None

        # Slice to logical (nk_loop, nb_new, nb_new) at _carry_sharding(nb_new, mesh).
        carry_sh = _carry_sharding(nb_new, mesh)
        if nb_new == nb_new_pad:
            H_carry = H_pad_stack
            H_pad_stack = None
        else:
            H_carry = _slice_carry_kernel(mesh, nb_new, carry_sh)(H_pad_stack)
            _safe_delete(H_pad_stack)
            H_pad_stack = None

        _record_sc(
            transfer_inputs,
            "  SC initial Hamiltonian: cross-geometry QP transfer from "
            f"{artifact_path} (source WFN {resolved_old_wfn}); "
            f"bands {nb_old}->{nb_new}, overlap sigma in [{worst_smin:.4f}, {worst_smax:.4f}], "
            f"min G-sphere overlap {100.0 * min_g_frac:.1f}%, "
            f"little-group sym max |ΔH| {moved * RYD_TO_EV:.3e} eV. "
            "Fresh Anderson trajectory (any sibling sc_checkpoint.h5 is skipped).")
        sc_report.emit_row(
            "SC seed transfer",
            f"{os.path.basename(str(artifact_path))} via {os.path.basename(resolved_old_wfn)} "
            f"(bands {nb_old}->{nb_new}, sigma_min={worst_smin:.4f}, sigma_max={worst_smax:.4f}, "
            f"G-overlap {100.0 * min_g_frac:.1f}%, sym max |dH| {moved * RYD_TO_EV:.3e} eV)",
        )
        state = SCState(
            H_qp_dft=H_carry,
            iteration=0,
            partition=partition,
            occupation_state=occ_state,
            head_surface_weight_kn=head_surface_weight_kn,
        )
        H_carry = None
        return state, "external_qp_geometry_transfer"
    except BaseException:
        _safe_delete(
            H_pad_stack, s_1k, u_raw, u_1k, u_fin, u_err,
            e_qp_dev, ue_1k, h_old_1k, e_dft_old_dev, dh_old_1k,
            tmp_1k, dh_new_1k, e_dft_new_dev, h_new_1k, h_new_dag,
            h_fin, h_asym, h_new_herm, h_for_eigh, e_pad_dev, u_pad_dev, H_carry,
        )
        raise


def transfer_qp_hamiltonian_from_wfn(
    inputs,
    artifact_path: str,
    old_wfn_path: str,
):
    """Transfer an authenticated QP Hamiltonian from ``old_wfn_path`` onto ``inputs.wfn``.

    Returns an initialized :class:`gw.sc_iteration.SCState` on the target
    geometry's DFT band basis, or dispatches to same-geometry import when
    ``wfn_fingerprint(old_wfn) == wfn_fingerprint(inputs.wfn)``.
    """
    state, _ = _transfer_qp_hamiltonian_with_role(inputs, artifact_path, old_wfn_path)
    return state
