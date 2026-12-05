"""place_fast: the Coulomb-weighted placement objective of place_lib as ONE compiled program on a device mesh
(speed campaign, lane K, 2026-12-03; Wave 7 IBZ + ES-NUFFT + k-streaming upgrade, 2026-12-04).

Same value and gradient as place_nio.QObjective and place_mem.StagedObjective (check: t20_place_fast.py,
tests/test_kmeans_bfgs_opt.py, tests/test_w7_bfgs_ibz_nufft.py); conventions and notation of place_lib.

Algorithmic upgrades (Wave 7):
  1. Exact IBZ symmetry reduction of Steps 1 & 2 (X, A^L, A^R, A^occ):
     When wavefunctions satisfy crystal symmetry (verified exactly via plane-wave overlaps across all 3
     disjoint band slabs [0, e1), [e1, e2), [e2, B)) and points are orbit-closed, X and A are evaluated
     ONLY on irreducible k-parents:
       A^W[S k_0]_{mu, nu} = exp(2 pi i k_0 . (L_{S,mu} - L_{S,nu})) D_S A^W[k_0]_{pi_S(mu), pi_S(nu)} D_S^+,
       A^W[-k_0]           = T conj(A^W[k_0]) T^+   (TRS, T = 1 for ns=1 or -i sigma_y for ns=2),
     cutting Step 1 & Step 2 FLOPs and HBM by 4-12x with automatic exact fallback to full BZ when symmetry
     or orbit closure is absent.
  2. Nested-window slab decomposition (N_occ <= L <= B): disjoint band slabs [0, e1), [e1, e2), [e2, B)
     with zero double-counted band GEMMs.
  3. Byte-driven k-streamed G_q: automatically streams A^L, A^R, A^occ per k when holding the full
     (nk_eff, 3, ns*M, ns*M) Gram stack would exceed the rank HBM budget (32 GB -> ~3 GB at 4224 NiO pts).
  4. Native Barnett ES Type-2 NUFFT (es_nufft.py) for Step 1 (X_k) automatically when the oversampled
     grid fits the byte budget and beats direct DFT FLOPs (zero external deps, 100% CUDA/ROCm/CPU).

Convention of every adjoint ("bar") array here: dS = Re sum conj(bar) d(array).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec
try:
    from jax.experimental.layout import Layout as _Layout, with_layout_constraint as _with_layout_constraint
except ImportError:
    _Layout = None
    _with_layout_constraint = None

from lxkit import device_put_process_local      # jax.device_put without the hidden all-gather on a multi-rank mesh

import es_nufft as en
import offgrid_lib as og
import place_lib as pl


def q_star_weights(qs, rot, time_reversal=False):
    """Stars of a q list under the point operations.

    Parameters
    ----------
    qs : (n_q, 3) fractional reciprocal coordinates.
    rot : (n_sym, 3, 3) integer rotations of ``Wfn.space_group()[0]`` (the image of q is ``q @ rot[s]``).
    time_reversal : also identify q with -q.  Only sound when time reversal (possibly with a rotation that is
        already in ``rot``) is a symmetry of the Hamiltonian: off by default, never assumed.

    Returns
    -------
    star : (n_q,) index of the first member of the star of every q.
    """
    from scipy.spatial import cKDTree

    qs = np.asarray(qs, float)
    nq = len(qs)
    star = -np.ones(nq, int)
    if nq == 0:
        return star
    rot_f = np.asarray(rot, float)
    qs_w = np.mod(qs, 1.0)
    qs_w[qs_w >= 1.0] = 0.0
    tree = cKDTree(qs_w, boxsize=1.0)
    for i in range(nq):
        if star[i] >= 0:
            continue
        img = qs[i] @ rot_f
        if time_reversal:
            img = np.concatenate([img, -img])
        img_w = np.mod(img, 1.0)
        img_w[img_w >= 1.0] = 0.0
        nbr_lists = tree.query_ball_point(img_w, r=1e-6 + 1e-12, p=np.inf)
        cands = set()
        for nl_i in nbr_lists:
            cands.update(nl_i)
        if cands:
            cand_arr = np.fromiter((j for j in cands if star[j] < 0), dtype=np.int64)
            if cand_arr.size:
                d = img[:, None, :] - qs[None, cand_arr, :]
                hit = np.abs(d - np.rint(d)).max(axis=2).min(axis=0) < 1e-6
                star[cand_arr[hit]] = i
    return star


# ─────────────────────────────────────────────────────────────────────────────
# Exact IBZ k-point symmetry table (verified against plane-wave overlaps)
# ─────────────────────────────────────────────────────────────────────────────
def _spinor_su2_from_rot(r_inv_frac, avec):
    """Proper SU(2) spin-1/2 rotation matrix D^(1/2)(R_+) for active real-space op u' = R_inv u."""
    at = np.asarray(avec, float).T
    r_act = at @ np.asarray(r_inv_frac, float) @ np.linalg.inv(at)
    det = float(np.linalg.det(r_act))
    r_prop = r_act * (1.0 if det >= 0.0 else -1.0)
    # Robust Shepperd quaternion extraction from SO(3) matrix r_prop
    tr = float(np.trace(r_prop))
    if tr > 0.0:
        s = 2.0 * np.sqrt(max(tr + 1.0, 0.0))
        qw = 0.25 * s
        qx = (r_prop[2, 1] - r_prop[1, 2]) / s
        qy = (r_prop[0, 2] - r_prop[2, 0]) / s
        qz = (r_prop[1, 0] - r_prop[0, 1]) / s
    elif r_prop[0, 0] > r_prop[1, 1] and r_prop[0, 0] > r_prop[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + r_prop[0, 0] - r_prop[1, 1] - r_prop[2, 2], 0.0))
        qw = (r_prop[2, 1] - r_prop[1, 2]) / s
        qx = 0.25 * s
        qy = (r_prop[0, 1] + r_prop[1, 0]) / s
        qz = (r_prop[0, 2] + r_prop[2, 0]) / s
    elif r_prop[1, 1] > r_prop[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + r_prop[1, 1] - r_prop[0, 0] - r_prop[2, 2], 0.0))
        qw = (r_prop[0, 2] - r_prop[2, 0]) / s
        qx = (r_prop[0, 1] + r_prop[1, 0]) / s
        qy = 0.25 * s
        qz = (r_prop[1, 2] + r_prop[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1.0 + r_prop[2, 2] - r_prop[0, 0] - r_prop[1, 1], 0.0))
        qw = (r_prop[1, 0] - r_prop[0, 1]) / s
        qx = (r_prop[0, 2] + r_prop[2, 0]) / s
        qy = (r_prop[1, 2] + r_prop[2, 1]) / s
        qz = 0.25 * s
    # D^(1/2) = qw * I - i * (qx * sx + qy * sy + qz * sz)
    return np.array([
        [qw - 1j * qz, -qy - 1j * qx],
        [qy - 1j * qx, qw + 1j * qz],
    ], dtype=np.complex128)


_G_PACK_OFF = np.int64(1 << 20)


def _pack_g_int64(g_arr):
    """Pack integer 3D G-vectors ``(ng, 3)`` into signed int64 keys (valid for ``|g_a| < 2^20``)."""
    g = np.asarray(g_arr, dtype=np.int64)
    return (((g[:, 0] + _G_PACK_OFF) << np.int64(42))
            | ((g[:, 1] + _G_PACK_OFF) << np.int64(21))
            | (g[:, 2] + _G_PACK_OFF))


@dataclass
class IBZKTable:
    """Verified exact IBZ k-point reduction table for a FitContext.

    Stores per-k block-diagonal band gauge blocks ``u_blocks`` (``None`` for parent identity k-points,
    else list of ``(b0, b1, u_blk)`` multiplet/slab blocks) instead of a dense ``(nk, B, B)`` tensor
    (avoids 102.4 GB host/HBM OOM at ``B = 10,000, nk = 64``).  The ``U_band`` property materializes
    the dense ``(nk, B, B)`` matrix lazily only if explicitly requested.
    """
    nk: int
    nk_ibz: int
    nb: int
    parent_k: np.ndarray        # (nk_ibz,) int32: indices of IBZ parent k-points in 0..nk-1
    k_to_ibz: np.ndarray        # (nk,) int32: parent slot in 0..nk_ibz-1 for each k
    R_k: np.ndarray             # (nk, 3, 3) float64: integer rotation R_s for each k (v = R_s (u - tau_s))
    tau_k: np.ndarray           # (nk, 3) float64: fractional translation tau_s for each k
    is_trs: np.ndarray          # (nk,) bool: whether TRS is applied after R_s
    D_spin: np.ndarray          # (nk, ns, ns) complex128: exact spinor matrix D_s (or T D_s for TRS)
    u_blocks: list              # length nk: None (identity) or list[(b0, b1, (d, d) complex128)]
    R_uniq: np.ndarray          # (n_uniq, 3, 3) float64: unique (R_s, tau_s) ops actually used (for fast closure check)
    tau_uniq: np.ndarray        # (n_uniq, 3) float64
    k_to_uniq: np.ndarray       # (nk,) int32: index into unique ops for each k
    k_parent_vec: np.ndarray    # (nk, 3) float64: k_0 vector of each k's parent

    @property
    def U_band(self) -> np.ndarray:
        out = np.zeros((self.nk, self.nb, self.nb), dtype=np.complex128)
        eye = np.eye(self.nb, dtype=np.complex128)
        for ik, blks in enumerate(self.u_blocks):
            if blks is None:
                out[ik] = eye
            else:
                for b0, b1, u_blk in blks:
                    out[ik, b0:b1, b0:b1] = u_blk
        return out


def _multiplet_subslabs(el_row, slabs, degen_tol=1e-3):
    """Partition disjoint band slabs into degenerate energy multiplet blocks (O(1) width)."""
    out = []
    for b0, b1 in slabs:
        if b1 <= b0:
            continue
        cur = b0
        for b in range(b0 + 1, b1):
            if abs(float(el_row[b]) - float(el_row[b - 1])) > degen_tol:
                out.append((cur, b))
                cur = b
        out.append((cur, b1))
    return out


def _check_slab_unitary_match(c_child, c_tilde, slabs, tol):
    """Check if c_child = U @ c_tilde with U block-diagonal unitary on each band block.

    Returns list of ``(b0, b1, u_blk)`` (never allocates dense ``(nb, nb)``) or ``None``.
    """
    nb = c_child.shape[0]
    cc_flat = c_child.reshape(nb, -1)
    ct_flat = c_tilde.reshape(nb, -1)
    blocks = []
    for b0, b1 in slabs:
        if b1 <= b0:
            continue
        d = b1 - b0
        a = cc_flat[b0:b1]
        b = ct_flat[b0:b1]
        norm_a = float(np.linalg.norm(a))
        if norm_a < 1e-14:
            blocks.append((b0, b1, np.eye(d, dtype=np.complex128)))
            continue
        u_blk = a @ np.conj(b.T)
        res = float(np.linalg.norm(a - u_blk @ b)) / norm_a
        if res > tol:
            return None
        eye = np.eye(d, dtype=np.complex128)
        unit_err = float(np.linalg.norm(u_blk @ np.conj(u_blk.T) - eye)) / np.sqrt(d)
        if unit_err > tol:
            return None
        blocks.append((b0, b1, u_blk))
    return blocks


def build_ibz_k_table(ctx, time_reversal=False, tol=1e-10):
    """Build and rigorously verify the IBZ k-point reduction table from ``ctx.store`` and ``ctx.wfn.space_group()``.

    Every candidate (k_child -> k_parent, R_s, tau_s, is_trs) is verified against the actual stored
    plane-wave coefficients across all three disjoint band slabs [0, e1), [e1, e2), [e2, B) (further
    refined to degenerate energy multiplets when ``wfn.el`` is available, avoiding dense ``(nk, B, B)``
    allocations at large ``B``).  Uses packed int64 G-vector keys + ``np.searchsorted`` instead of per-G
    Python dict lookups.  Default ``tol=1e-10`` guarantees exact drop-in parity with full-BZ ``QObjective``
    even at ``cond(G + lam) ~ 1e10``.  Returns ``IBZKTable`` if ``nk_ibz < nk``, else ``None``.
    """
    wfn = getattr(ctx, "wfn", None)
    if wfn is None or not hasattr(wfn, "space_group"):
        return None
    sym = wfn.space_group()
    if sym is None:
        return None
    R_all, Rinv_all, tau_all = (np.asarray(x) for x in sym)
    n_sym = len(R_all)
    if n_sym == 0:
        return None

    nk, nb, ns, ngmax = (int(x) for x in ctx.store.c.shape)
    if nk <= 1 or nb == 0:
        return None
    g_all = np.asarray(ctx.store.g, dtype=np.int64)        # (nk, ngmax, 3)
    kpts = np.asarray(ctx.store.k, dtype=np.float64)       # (nk, 3)

    e1, e2 = min(int(ctx.nl), int(ctx.nocc)), max(int(ctx.nl), int(ctx.nocc))
    slabs = [(b0, b1) for b0, b1 in ((0, e1), (e1, e2), (e2, nb)) if b1 > b0]
    el_all = getattr(wfn, "el", None)
    if el_all is not None:
        el_arr = np.asarray(el_all, dtype=np.float64)
        if el_arr.shape[0] < nk or el_arr.shape[1] < nb:
            el_arr = None
    else:
        el_arr = None

    # Precompute multiplet subslabs and 1-2 compact pre-screen blocks (typically 2-8 bands total) per k.
    # On broken symmetries (e.g. AFM NiO), candidates fail immediately on these few bands without ever
    # copying or transforming all nb bands on CPU.
    subslabs_all = []
    pre_slabs_all = []
    vbm_band = min(int(ctx.nocc), nb) - 1 if int(ctx.nocc) > 0 else -1
    for ik in range(nk):
        ss = _multiplet_subslabs(el_arr[ik, :nb], slabs) if el_arr is not None else slabs
        ss = [(b0, b1) for b0, b1 in ss if b1 > b0]
        subslabs_all.append(ss)
        if len(ss) <= 1:
            pre_slabs_all.append([])
        else:
            s_first = ss[0] if (ss[0][1] - ss[0][0]) <= 8 else min(ss, key=lambda ab: ab[1] - ab[0])
            pre = [s_first]
            if vbm_band >= 0:
                s_vbm = next((ab for ab in ss if ab[0] <= vbm_band < ab[1]), None)
                if s_vbm is not None and s_vbm != s_first and (s_vbm[1] - s_vbm[0]) <= 8:
                    pre.append(s_vbm)
            pre_slabs_all.append(pre)

    pre_band_set = set()
    for pre in pre_slabs_all:
        for b0, b1 in pre:
            pre_band_set.update(range(b0, b1))
    pre_band_idx = np.array(sorted(pre_band_set), dtype=np.int32)
    c_store = ctx.store.c
    if 0 < pre_band_idx.size < nb:
        if isinstance(c_store, jax.Array):
            c_pre = np.asarray(c_store[:, jnp.asarray(pre_band_idx)], dtype=np.complex128)
        else:
            c_pre = np.asarray(c_store[:, pre_band_idx], dtype=np.complex128)
        band_to_pre = {int(b): i for i, b in enumerate(pre_band_idx)}
        c_all = None
    else:
        c_all = np.asarray(c_store, dtype=np.complex128)
        c_pre = None
        band_to_pre = None

    def _ensure_c_all():
        nonlocal c_all
        if c_all is None:
            c_all = np.asarray(c_store, dtype=np.complex128)
        return c_all

    def _get_sub_bands(ik_idx, b0, b1, ng_k):
        if c_all is not None:
            return c_all[ik_idx, b0:b1, :, :ng_k]
        pos = [band_to_pre[b] for b in range(b0, b1)]
        return c_pre[ik_idx, pos, :, :ng_k]

    # Active plane-wave counts and sorted packed-int64 G-tables per k (zero per-G Python dicts)
    active_counts = []
    g_sorted_tables = []
    use_packed = (g_all.size == 0) or (int(np.max(np.abs(g_all))) < (1 << 19))
    for ik in range(nk):
        ng_k = int(wfn.ngk[ik]) if hasattr(wfn, "ngk") else ngmax
        active_counts.append(ng_k)
        g_k = g_all[ik, :ng_k]
        if use_packed and ng_k > 0:
            keys = _pack_g_int64(g_k)
            order = np.argsort(keys, kind="stable")
            g_sorted_tables.append((keys[order], order))
        else:
            g_sorted_tables.append({(int(v[0]), int(v[1]), int(v[2])): j for j, v in enumerate(g_k)})

    # Precompute SU(2) spinor candidates per symmetry op if ns == 2
    t_mat = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.complex128)
    eye_s = np.eye(ns, dtype=np.complex128)
    su2_cache = {}

    def _spin_candidates(s_idx, trs_flag):
        if ns == 1:
            return [eye_s]
        if s_idx not in su2_cache:
            d_su2 = _spinor_su2_from_rot(Rinv_all[s_idx], wfn.avec)
            su2_cache[s_idx] = d_su2
        d_su2 = su2_cache[s_idx]
        if not trs_flag:
            return [d_su2, np.conj(d_su2.T), eye_s]
        return [t_mat @ d_su2, t_mat @ np.conj(d_su2.T), t_mat, eye_s]

    parent_k = []
    k_to_ibz = -np.ones(nk, dtype=np.int32)
    R_k = np.zeros((nk, 3, 3), dtype=np.float64)
    tau_k = np.zeros((nk, 3), dtype=np.float64)
    is_trs = np.zeros(nk, dtype=bool)
    D_spin = np.zeros((nk, ns, ns), dtype=np.complex128)
    u_blocks = [None] * nk
    op_key_list = []
    k_to_uniq = np.zeros(nk, dtype=np.int32)
    op_key_to_uniq = {}

    def _register_op(s_idx):
        key = int(s_idx)
        if key not in op_key_to_uniq:
            op_key_to_uniq[key] = len(op_key_list)
            op_key_list.append(key)
        return op_key_to_uniq[key]

    # Find identity op index in sym (or synthesize identity)
    id_op = -1
    for s_idx in range(n_sym):
        if np.allclose(R_all[s_idx], np.eye(3), atol=1e-12) and np.allclose(tau_all[s_idx] % 1.0, 0.0, atol=1e-12):
            id_op = s_idx
            break

    trs_modes = (False, True) if time_reversal else (False,)

    for ik in range(nk):
        matched = False
        kc = kpts[ik]
        ng_c = active_counts[ik]
        g_tbl_c = g_sorted_tables[ik]
        subslabs_c = subslabs_all[ik]
        pre_slabs_c = pre_slabs_all[ik]

        for p_slot, p_ik in enumerate(parent_k):
            if el_arr is not None:
                if float(np.max(np.abs(el_arr[ik, :nb] - el_arr[p_ik, :nb]))) > max(1e-4, 100.0 * tol):
                    continue
            k0 = kpts[p_ik]
            ng_0 = active_counts[p_ik]
            g0_vec = g_all[p_ik, :ng_0]

            for trs_flag in trs_modes:
                sign = -1.0 if trs_flag else 1.0
                # Candidate k_images = sign * (k0 @ R_s) for all s
                k_imgs = sign * np.einsum("i,sij->sj", k0, R_all.astype(np.float64))
                dk = kc[None, :] - k_imgs
                errs = np.abs(dk - np.rint(dk)).max(axis=1)
                cand_ops = np.flatnonzero(errs < 1e-6)
                if cand_ops.size == 0:
                    continue

                for s_idx in cand_ops:
                    Rs = R_all[s_idx].astype(np.int64)
                    taus = tau_all[s_idx].astype(np.float64)
                    gs_shift = np.rint(kc - sign * (k0 @ Rs.astype(np.float64))).astype(np.int64)
                    # Mapped G' = sign * (g0 @ Rs) - gs_shift
                    g_prime = int(sign) * (g0_vec @ Rs) - gs_shift[None, :]
                    miss = None
                    if use_packed and ng_c > 0 and ng_0 > 0:
                        c_keys_sorted, c_order = g_tbl_c
                        gp_keys = _pack_g_int64(g_prime)
                        pos = np.searchsorted(c_keys_sorted, gp_keys, side="right") - 1
                        in_b = pos >= 0
                        safe_pos = np.where(in_b, pos, 0)
                        hit_g = in_b & (c_keys_sorted[safe_pos] == gp_keys)
                        dst_idx = np.where(hit_g, c_order[safe_pos], -1)
                        if not np.all(hit_g):
                            miss = np.flatnonzero(~hit_g)
                    else:
                        c0_full = _ensure_c_all()[p_ik, :, :, :ng_0]
                        gmap_c = g_tbl_c if isinstance(g_tbl_c, dict) else {}
                        dst_idx = np.empty(ng_0, dtype=np.int64)
                        all_found = True
                        for j in range(ng_0):
                            gp = g_prime[j]
                            slot = gmap_c.get((int(gp[0]), int(gp[1]), int(gp[2])), -1)
                            if slot < 0:
                                if np.max(np.abs(c0_full[:, :, j])) > tol:
                                    all_found = False
                                    break
                                dst_idx[j] = -1
                            else:
                                dst_idx[j] = slot
                        if not all_found:
                            continue

                    valid = dst_idx >= 0
                    dst_valid = dst_idx[valid]
                    if np.any(np.abs(taus) > 1e-14):
                        kg_dot_tau = (kc[None, :] + g_prime.astype(np.float64)) @ taus
                        ph_tau = np.exp((-2j * np.pi) * kg_dot_tau)
                    else:
                        ph_tau = None

                    def _map_bands(c_in):
                        c_src = np.conj(c_in) if trs_flag else c_in
                        if ph_tau is not None:
                            c_src = c_src * ph_tau[None, None, :]
                        out = np.zeros((c_in.shape[0], ns, ng_c), dtype=np.complex128)
                        out[:, :, dst_valid] = c_src[:, :, valid]
                        return out

                    passing_d = list(_spin_candidates(int(s_idx), trs_flag))
                    # Fast 2-4 band pre-screen on compact occupied multiplets before touching all nb bands
                    if pre_slabs_c:
                        for b0, b1 in pre_slabs_c:
                            c0_sub = _get_sub_bands(p_ik, b0, b1, ng_0)
                            if miss is not None and float(np.max(np.abs(c0_sub[:, :, miss]))) > tol:
                                passing_d = []
                                break
                            c_m_sub = _map_bands(c0_sub)
                            cc_sub = _get_sub_bands(ik, b0, b1, ng_c)
                            d_blk = b1 - b0
                            next_d = []
                            for d_cand in passing_d:
                                c_t_sub = c_m_sub if ns == 1 else np.einsum("ab,mbg->mag", d_cand, c_m_sub)
                                if _check_slab_unitary_match(cc_sub, c_t_sub, [(0, d_blk)], tol) is not None:
                                    next_d.append(d_cand)
                            passing_d = next_d
                            if not passing_d:
                                break
                        if not passing_d:
                            continue

                    # Full verification across all nb bands (lazily fetches c_all only after pre-screen passes)
                    ca = _ensure_c_all()
                    c0 = ca[p_ik, :, :, :ng_0]
                    if miss is not None and float(np.max(np.abs(c0[:, :, miss]))) > tol:
                        continue
                    c_c = ca[ik, :, :, :ng_c]
                    c_mapped = _map_bands(c0)

                    for d_cand in passing_d:
                        c_tilde = c_mapped if ns == 1 else np.einsum("ab,mbg->mag", d_cand, c_mapped)
                        blks = _check_slab_unitary_match(c_c, c_tilde, subslabs_c, tol)
                        if blks is not None:
                            k_to_ibz[ik] = p_slot
                            R_k[ik] = R_all[s_idx].astype(np.float64)
                            tau_k[ik] = taus
                            is_trs[ik] = trs_flag
                            D_spin[ik] = d_cand
                            u_blocks[ik] = blks
                            k_to_uniq[ik] = _register_op(int(s_idx))
                            matched = True
                            break
                    if matched:
                        break
                if matched:
                    break
            if matched:
                break

        if not matched:
            p_slot = len(parent_k)
            parent_k.append(ik)
            k_to_ibz[ik] = p_slot
            R_k[ik] = np.eye(3, dtype=np.float64)
            tau_k[ik] = np.zeros(3, dtype=np.float64)
            is_trs[ik] = False
            D_spin[ik] = eye_s
            u_blocks[ik] = None
            k_to_uniq[ik] = _register_op(id_op if id_op >= 0 else -1)

    nk_ibz = len(parent_k)
    if nk_ibz >= nk:
        return None

    R_uniq = np.array([np.eye(3, dtype=np.float64) if s < 0 else R_all[s].astype(np.float64) for s in op_key_list])
    tau_uniq = np.array([np.zeros(3, dtype=np.float64) if s < 0 else tau_all[s].astype(np.float64) for s in op_key_list])
    parent_arr = np.asarray(parent_k, dtype=np.int32)
    k_parent_vec = kpts[parent_arr[k_to_ibz]]

    return IBZKTable(
        nk=nk,
        nk_ibz=nk_ibz,
        nb=nb,
        parent_k=parent_arr,
        k_to_ibz=k_to_ibz,
        R_k=R_k,
        tau_k=tau_k,
        is_trs=is_trs,
        D_spin=D_spin,
        u_blocks=u_blocks,
        R_uniq=R_uniq,
        tau_uniq=tau_uniq,
        k_to_uniq=k_to_uniq,
        k_parent_vec=k_parent_vec,
    )


def _reconstruct_ibz_c(ctx, tbl: IBZKTable) -> np.ndarray:
    """Reconstruct exact IBZ-unfolded ``c_sym (nk, B, ns, ngmax)`` from ``tbl`` (for SeriesObjective IBZ consistency)."""
    c_all = np.asarray(ctx.store.c, dtype=np.complex128)
    g_all = np.asarray(ctx.store.g, dtype=np.int64)
    kpts = np.asarray(ctx.store.k, dtype=np.float64)
    wfn = ctx.wfn
    nk, nb, ns, ngmax = c_all.shape
    c_sym = c_all.copy()
    use_packed = (g_all.size == 0) or (int(np.max(np.abs(g_all))) < (1 << 19))
    for ik in range(nk):
        p_ik = int(tbl.parent_k[tbl.k_to_ibz[ik]])
        if p_ik == ik:
            continue
        ng_c = int(wfn.ngk[ik]) if hasattr(wfn, "ngk") else ngmax
        ng_0 = int(wfn.ngk[p_ik]) if hasattr(wfn, "ngk") else ngmax
        Rs = tbl.R_k[ik].astype(np.int64)
        taus = tbl.tau_k[ik]
        kc, k0 = kpts[ik], kpts[p_ik]
        sign = -1 if tbl.is_trs[ik] else 1
        gs_shift = np.rint(kc - float(sign) * (k0 @ Rs.astype(np.float64))).astype(np.int64)
        g_prime = sign * (g_all[p_ik, :ng_0] @ Rs) - gs_shift[None, :]
        g_c = g_all[ik, :ng_c]
        if use_packed and ng_c > 0 and ng_0 > 0:
            ck = _pack_g_int64(g_c)
            order = np.argsort(ck, kind="stable")
            ck_s = ck[order]
            pk = _pack_g_int64(g_prime)
            pos = np.searchsorted(ck_s, pk, side="right") - 1
            in_b = pos >= 0
            safe_pos = np.where(in_b, pos, 0)
            hit = in_b & (ck_s[safe_pos] == pk)
            dst_idx = np.where(hit, order[safe_pos], -1)
        else:
            gmap = {(int(v[0]), int(v[1]), int(v[2])): j for j, v in enumerate(g_c)}
            dst_idx = np.array([gmap.get((int(gp[0]), int(gp[1]), int(gp[2])), -1) for gp in g_prime], dtype=np.int64)
        c_src = np.conj(c_all[p_ik, :, :, :ng_0]) if tbl.is_trs[ik] else c_all[p_ik, :, :, :ng_0].copy()
        if np.any(np.abs(taus) > 1e-14):
            ph = np.exp((-2j * np.pi) * ((kc[None, :] + g_prime.astype(np.float64)) @ taus))
            c_src = c_src * ph[None, None, :]
        c_mapped = np.zeros((nb, ns, ng_c), dtype=np.complex128)
        valid = dst_idx >= 0
        c_mapped[:, :, dst_idx[valid]] = c_src[:, :, valid]
        c_tilde = c_mapped if ns == 1 else np.einsum("ab,mbg->mag", tbl.D_spin[ik], c_mapped)
        blks = tbl.u_blocks[ik]
        if blks is None:
            c_sym[ik, :, :, :ng_c] = c_tilde
        else:
            out_k = np.empty_like(c_tilde)
            for b0, b1, u_blk in blks:
                out_k[b0:b1] = np.einsum("nm,msg->nsg", u_blk, c_tilde[b0:b1])
            c_sym[ik, :, :, :ng_c] = out_k
    return c_sym


def match_point_permutations(pts, R_uniq, tau_uniq, tol=1e-7, cached_perm=None):
    """Find permutation pi_s(mu) such that R_s (u_mu - tau_s) == u_{pi_s(mu)} mod 1 for all unique ops.

    Fast path: if ``cached_perm`` is supplied and still satisfies closure for ``pts`` (O(n_uniq * M), ~10 us
    across all L-BFGS iterations on an orbit-closed set), returns it immediately without rebuilding cKDTree.
    Returns ``(perm (n_uniq, M) int32, is_closed bool)``.
    """
    pts = np.asarray(pts, dtype=np.float64)
    m = pts.shape[0]
    n_op = len(R_uniq)
    if cached_perm is not None and cached_perm.shape == (n_op, m):
        ok = True
        for s in range(n_op):
            v = (pts - tau_uniq[s][None, :]) @ R_uniq[s].T
            d = v - pts[cached_perm[s]]
            if float(np.abs(d - np.rint(d)).max()) > tol:
                ok = False
                break
        if ok:
            return cached_perm, True

    from scipy.spatial import cKDTree
    p_mod = np.mod(pts, 1.0)
    p_mod[p_mod >= 1.0] = 0.0
    tree = cKDTree(p_mod, boxsize=1.0)
    perm = np.empty((n_op, m), dtype=np.int32)
    for s in range(n_op):
        v = np.mod((pts - tau_uniq[s][None, :]) @ R_uniq[s].T, 1.0)
        v[v >= 1.0] = 0.0
        dist, idx = tree.query(v, distance_upper_bound=tol)
        if not np.all(np.isfinite(dist)):
            return None, False
        # Verify bijection (no duplicate targets)
        if len(np.unique(idx)) != m:
            return None, False
        perm[s] = idx.astype(np.int32)
    return perm, True


# ─────────────────────────────────────────────────────────────────────────────
# Band Grams, pair contractions, and IBZ unfold / fold primitives
# ─────────────────────────────────────────────────────────────────────────────
def _flat(y):
    """(n, s, M) -> F (s M, n)."""
    return jnp.transpose(y, (1, 2, 0)).reshape(y.shape[1] * y.shape[2], y.shape[0])


def _pin_rm(y):
    """Pin 2D row-major layout so cuBLAS chooses identical GEMM kernels across 1-dev and multi-dev."""
    if _with_layout_constraint is not None:
        return _with_layout_constraint(y, _Layout((0, 1)))
    return y


def _gram_segments(f, nl, nocc):
    """Cumulative Grams ``(A^L, A^R, A^occ)`` of ``f (rows, B)`` from disjoint band segments [0, e1), [e1, e2), [e2, B)."""
    e1, e2 = min(nl, nocc), max(nl, nocc)
    gram = lambda a: _pin_rm(a @ jnp.conj(a.T))
    s1 = gram(f[:, :e1])
    s2 = s1 + gram(f[:, e1:e2]) if e2 > e1 else s1
    s3 = s2 + gram(f[:, e2:]) if f.shape[1] > e2 else s2
    return (s1 if nl == e1 else s2), s3, (s1 if nocc == e1 else s2)


def _gram3(x_k, nl, nocc):
    """A^L, A^R, A^occ (each (n_s M, n_s M)) of one k from ``_gram_segments(_flat(x_k), nl, nocc)``."""
    return _gram_segments(_flat(x_k), nl, nocc)


def _gram3_stack(x_k, nl, nocc):
    """Stacked ``(3, n_s M, n_s M)`` array ``[A^L, A^R, A^occ]`` of one k (zero-copy packing for all_gather)."""
    return jnp.stack(_gram3(x_k, nl, nocc), axis=0)


def _pack_hermitian_rfp(a):
    """Pack Hermitian ``(..., n, n)`` matrices into exact ``n*(n+1)//2`` Rectangular Full Packed (RFP) form.

    Uses pure contiguous slices, register-computed ``iota`` masks, transpose, and concat (ZERO scatter,
    ZERO gather, ZERO index arrays) while halving NCCL ``all_gather`` volume to the exact lower bound
    ``n*(n+1)//2`` for both even and odd ``n``.  Reads only the upper triangle ``i <= j``.
    """
    n = a.shape[-1]
    if n <= 1:
        return a
    lead = [(0, 0)] * (a.ndim - 2)
    if n % 2 == 0:
        k = n // 2
        a00 = a[..., :k, :k]
        a01 = a[..., :k, k:]
        a11 = a[..., k:, k:]
        u00_pad = jnp.pad(a00, lead + [(0, 1), (0, 0)])
        l11_pad = jnp.pad(jnp.conj(jnp.swapaxes(a11, -1, -2)), lead + [(1, 0), (0, 0)])
        mask = jnp.arange(k + 1)[:, None] <= jnp.arange(k)[None, :]
        t_blk = jnp.where(mask, u00_pad, l11_pad)
        return jnp.concatenate([t_blk, a01], axis=-2)               # (..., n + 1, n // 2)
    k = (n + 1) // 2
    a00 = a[..., :k, :k]
    a01 = a[..., :k, k:]
    a11 = a[..., k:, k:]
    l11_pad = jnp.pad(jnp.conj(jnp.swapaxes(a11, -1, -2)), lead + [(1, 0), (0, 1)])
    m_u = jnp.arange(k)[:, None] <= jnp.arange(k)[None, :]
    t_blk = jnp.where(m_u, a00, l11_pad)
    a01_t = jnp.swapaxes(a01, -1, -2)
    return jnp.concatenate([t_blk, a01_t], axis=-2)                 # (..., n, (n + 1) // 2)


def _unpack_hermitian_rfp(p, n):
    """Exact inverse of ``_pack_hermitian_rfp``: ``(..., r, c)`` -> Hermitian ``(..., n, n)`` (0.00e+00 error)."""
    if n <= 1:
        return p
    if n % 2 == 0:
        k = n // 2
        t_blk = p[..., :k + 1, :]
        a01 = p[..., k + 1:, :]
        a10 = jnp.conj(jnp.swapaxes(a01, -1, -2))
        m_u = jnp.arange(k)[:, None] <= jnp.arange(k)[None, :]
        t_top = t_blk[..., :k, :]
        a00 = jnp.where(m_u, t_top, jnp.conj(jnp.swapaxes(t_top, -1, -2)))
        t_bot = t_blk[..., 1:, :]
        a11 = jnp.where(m_u, jnp.conj(jnp.swapaxes(t_bot, -1, -2)), t_bot)
        top = jnp.concatenate([a00, a01], axis=-1)
        bot = jnp.concatenate([a10, a11], axis=-1)
        return jnp.concatenate([top, bot], axis=-2)
    k = (n + 1) // 2
    k1 = k - 1
    t_blk = p[..., :k, :]
    a01_t = p[..., k:, :]
    a01 = jnp.swapaxes(a01_t, -1, -2)
    a10 = jnp.conj(a01_t)
    m_u = jnp.arange(k)[:, None] <= jnp.arange(k)[None, :]
    a00 = jnp.where(m_u, t_blk, jnp.conj(jnp.swapaxes(t_blk, -1, -2)))
    t_bot = t_blk[..., 1:, :k1]
    m_u1 = jnp.arange(k1)[:, None] <= jnp.arange(k1)[None, :]
    a11 = jnp.where(m_u1, jnp.conj(jnp.swapaxes(t_bot, -1, -2)), t_bot)
    top = jnp.concatenate([a00, a01], axis=-1)
    bot = jnp.concatenate([a10, a11], axis=-1)
    return jnp.concatenate([top, bot], axis=-2)


def _all_gather_hermitian(arr, axes):
    """All-gather Hermitian matrices ``(..., n, n)`` along axis 0 at 2x lower NCCL volume via RFP packing."""
    n = arr.shape[-1]
    packed = _pack_hermitian_rfp(arr)
    gathered = lax.all_gather(packed, axes, axis=0, tiled=True)
    return _unpack_hermitian_rfp(gathered, n)


def _gram_l_only(x_k, nl):
    """A^L (ns*M, ns*M) of one k (used by k-streaming without computing A^R/A^occ)."""
    fl = _flat(x_k[:nl])
    return _pin_rm(fl @ jnp.conj(fl.T))


def _gram_ro_only(x_k, nocc):
    """Stacked (2, ns*M, ns*M) [A^R, A^occ] of one k from disjoint [0, nocc) and [nocc, B) slabs."""
    f = _flat(x_k)
    go = _pin_rm(f[:, :nocc] @ jnp.conj(f[:, :nocc].T))
    gr = go + _pin_rm(f[:, nocc:] @ jnp.conj(f[:, nocc:].T)) if f.shape[1] > nocc else go
    return jnp.stack([gr, go], axis=0)


def _grams_as_stack(grams):
    """Accept either packed ``(nk, 3, nsm, nsm)`` or tuple ``(gl, gr, go)`` and return ``(nk, 3, nsm, nsm)``."""
    return jnp.stack(grams, axis=1) if isinstance(grams, tuple) else grams


def _pair(a, b, ns, m):
    """pair(a, b)[mu, nu] = sum_ss' conj(a[s mu, s' nu]) b[s mu, s' nu] -> (M, M)."""
    return jnp.sum((jnp.conj(a) * b).reshape(ns, m, ns, m), axis=(0, 2))


def _pair_both(g_l, g_ro, ns, m):
    """Fused (pair(g_l, g_r), pair(g_l, g_o)) -> (2, M, M): reads g_l once against contiguous g_ro (2, nsm, nsm)."""
    cgl = jnp.conj(g_l.reshape(ns, m, ns, m))
    return jnp.sum(cgl[None] * g_ro.reshape(2, ns, m, ns, m), axis=(1, 3))


def _ibz_phases(pts, R_k, tau_k, k_parent_vec, is_trs, perm_k):
    """Exact Bloch wrap phases phi_{k, mu} = exp(+- 2 pi i k_0 . L_{k, mu}) -> (nk, M) complex128."""
    # v[k, mu] = (pts[mu] - tau_k[k]) @ R_k[k].T
    v = jnp.einsum("kmi,kji->kmj", pts[None, :, :] - tau_k[:, None, :], R_k)
    l_wrap = jnp.rint(v - pts[perm_k])                                         # (nk, M, 3) integer lattice wraps
    sign = jnp.where(is_trs, -1.0, 1.0)
    dots = jnp.einsum("kmi,ki->km", l_wrap, k_parent_vec)
    return jnp.exp((2j * jnp.pi) * (sign[:, None] * dots))


def _spinor_perm_idx(perm, ns, m):
    """Combined 1D index ``s * m + perm[mu]`` of length ``ns * m`` for 1-pass 2D Gram gather."""
    if ns == 1:
        return perm
    if ns == 2:
        return jnp.concatenate([perm, perm + m])
    return (jnp.arange(ns, dtype=perm.dtype)[:, None] * m + perm[None, :]).reshape(-1)


def _spinor_matvec_2x2(x, d_mat):
    """Explicit 2x2 spinor rotation ``sum_b d_mat[a, b] x[..., b, :]`` (no 2x2 einsum/cuBLAS)."""
    x0, x1 = x[..., 0, :], x[..., 1, :]
    y0 = d_mat[0, 0] * x0 + d_mat[0, 1] * x1
    y1 = d_mat[1, 0] * x0 + d_mat[1, 1] * x1
    return jnp.stack((y0, y1), axis=-2)


def _spinor_sandwich_2x2(a, d_left, d_right_conj):
    """Explicit 2x2 spinor congruence ``sum_{b,c} d_left[i, b] a[..., b, :, c, :] d_right_conj[j, c]``."""
    a0, a1 = a[..., 0, :, :, :], a[..., 1, :, :, :]
    l0 = d_left[0, 0] * a0 + d_left[0, 1] * a1
    l1 = d_left[1, 0] * a0 + d_left[1, 1] * a1
    c00, c01 = d_right_conj[0, 0], d_right_conj[0, 1]
    c10, c11 = d_right_conj[1, 0], d_right_conj[1, 1]
    r00 = l0[..., 0, :] * c00 + l0[..., 1, :] * c01
    r01 = l0[..., 0, :] * c10 + l0[..., 1, :] * c11
    r10 = l1[..., 0, :] * c00 + l1[..., 1, :] * c01
    r11 = l1[..., 0, :] * c10 + l1[..., 1, :] * c11
    row0 = jnp.stack((r00, r01), axis=-2)
    row1 = jnp.stack((r10, r11), axis=-2)
    return jnp.stack((row0, row1), axis=-4)


def _unfold_gram_one(g_par, perm, phase, d_spin, is_trs, ns, m):
    """Unfold one parent band Gram (ns*M, ns*M) to child k in ONE gather pass + explicit 2x2 spinor."""
    idx = _spinor_perm_idx(perm, ns, m)
    a = g_par[idx[:, None], idx[None, :]].reshape(ns, m, ns, m)
    a = jnp.where(is_trs, jnp.conj(a), a)
    if ns == 2:
        a = _spinor_sandwich_2x2(a, d_spin, jnp.conj(d_spin))
    elif ns > 2:
        a = jnp.einsum("ab,bmcn,dc->amdn", d_spin, a, jnp.conj(d_spin))
    a = a * (phase[None, :, None, None] * jnp.conj(phase)[None, None, None, :])
    return a.reshape(ns * m, ns * m)


def _unfold_gram_pair(g_par2, perm, phase, d_spin, is_trs, ns, m):
    """Unfold stacked (2, ns*M, ns*M) [A^R, A^occ] from parent to child k in ONE gather pass."""
    idx = _spinor_perm_idx(perm, ns, m)
    a = g_par2[:, idx[:, None], idx[None, :]].reshape(2, ns, m, ns, m)
    a = jnp.where(is_trs, jnp.conj(a), a)
    if ns == 2:
        a = _spinor_sandwich_2x2(a, d_spin, jnp.conj(d_spin))
    elif ns > 2:
        a = jnp.einsum("ab,wbmcn,dc->wamdn", d_spin, a, jnp.conj(d_spin))
    a = a * (phase[None, None, :, None, None] * jnp.conj(phase)[None, None, None, None, :])
    return a.reshape(2, ns * m, ns * m)


def _fold_gram_bar_one(bar_c, inv_perm, phase, d_spin, is_trs, ns, m):
    """Exact adjoint of ``_unfold_gram_one``: child bar (ns, M, ns, M) -> parent bar (ns, M, ns, M)."""
    t = bar_c * (jnp.conj(phase)[None, :, None, None] * phase[None, None, None, :])
    if ns == 2:
        t = _spinor_sandwich_2x2(t, jnp.conj(d_spin.T), d_spin.T)
    elif ns > 2:
        t = jnp.einsum("ab,amdn,dc->bmcn", jnp.conj(d_spin), t, d_spin)
    inv_idx = _spinor_perm_idx(inv_perm, ns, m)
    t = t.reshape(ns * m, ns * m)[inv_idx[:, None], inv_idx[None, :]].reshape(ns, m, ns, m)
    return jnp.where(is_trs, jnp.conj(t), t)


def _unfold_x_one(x_par, perm, phase, d_spin, is_trs):
    """Unfold parent wavefunctions ``x_par (B, ns, M)`` to child k in parent band gauge: ``(B, ns, M)``."""
    x = jnp.where(is_trs, jnp.conj(x_par), x_par)[:, :, perm]
    ns = x_par.shape[1]
    if ns == 2:
        x = _spinor_matvec_2x2(x, d_spin)
    elif ns > 2:
        x = jnp.einsum("ab,mbu->mau", d_spin, x)
    return x * phase[None, None, :]


def _fold_x_bar_one(bar_c, inv_perm, phase, d_spin, is_trs):
    """Exact adjoint of ``_unfold_x_one``: child bar ``(B, ns, M)`` -> parent bar ``(B, ns, M)``."""
    t = bar_c * jnp.conj(phase)[None, None, :]
    ns = bar_c.shape[1]
    if ns == 2:
        t = _spinor_matvec_2x2(t, jnp.conj(d_spin.T))
    elif ns > 2:
        t = jnp.einsum("ab,mau->mbu", jnp.conj(d_spin), t)
    t = t[:, :, inv_perm]
    return jnp.where(is_trs, jnp.conj(t), t)


# ─────────────────────────────────────────────────────────────────────────────
# Core forward / solve / adjoint kernels
# ─────────────────────────────────────────────────────────────────────────────
def _q_forward(x, grams, kq_row, c_q, nl, nocc, c_k_first=False, stream_k=False):
    """G_q, G^D_q (M, M), b_q, b^D_q (P, M) and the kept T^D, T^vir (n_k, P, L, n_s, M) of one q.

    x : (n_k, B, n_s, M);  grams : (n_k, 3, n_s M, n_s M) or 3-tuple (ignored when ``stream_k=True``);
    kq_row : (n_k,) index of [k+q];  c_q : (n_k, P, L, B) if ``c_k_first`` else (P, n_k, L, B).
    """
    g_all = None if stream_k else _grams_as_stack(grams)
    nk, nb, ns, m = x.shape
    c_seq = c_q if c_k_first else jnp.moveaxis(c_q, 1, 0)
    npr = c_seq.shape[1]

    def step(acc, a):
        ik, kp, c_k = a
        fr = x[kp].reshape(nb, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        t_occ = _pin_rm(c2[:, :nocc] @ fr[:nocc]).reshape(npr, nl, ns, m)
        xl = jnp.conj(x[ik, :nl])
        bd_k = jnp.einsum("msu,pmsu->pu", xl, t_occ)
        if nb > nocc:
            t_vir = _pin_rm(c2[:, nocc:] @ fr[nocc:]).reshape(npr, nl, ns, m)
            b_k = bd_k + jnp.einsum("msu,pmsu->pu", xl, t_vir)
        else:
            t_vir = None
            b_k = bd_k
        g2, b, bd = acc
        if stream_k:
            g_l = _gram_l_only(x[ik], nl)
            g_ro = _gram_ro_only(x[kp], nocc)
        else:
            g_l = g_all[ik, 0]
            g_ro = g_all[kp, 1:]
        acc = (g2 + _pair_both(g_l, g_ro, ns, m), b + b_k, bd + bd_k)
        return acc, (t_occ, t_vir)

    z2, zb = jnp.zeros((2, m, m), x.dtype), jnp.zeros((npr, m), x.dtype)
    (g2, b, bd), (t_occ, t_vir) = lax.scan(step, (z2, zb, zb), (jnp.arange(nk), kq_row, c_seq))
    return g2[0], g2[1], b, bd, t_occ, t_vir


def _q_forward_ibz(x_ibz, grams_ibz, kq_row, c_q, nl, nocc, k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k,
                   stream_k=False):
    """IBZ-reduced ``_q_forward``: unfolds child X[k] and A[k] on the fly from IBZ parents only."""
    nk = kq_row.shape[0]
    nb, ns, m = x_ibz.shape[1], x_ibz.shape[2], x_ibz.shape[3]
    npr = c_q.shape[1]

    def step(acc, a):
        ik, kp, c_k = a
        p_l, p_r = k_to_ibz[ik], k_to_ibz[kp]
        x_l = _unfold_x_one(x_ibz[p_l, :nl], perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik])
        x_r = _unfold_x_one(x_ibz[p_r], perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp])
        fr = x_r.reshape(nb, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        t_occ = _pin_rm(c2[:, :nocc] @ fr[:nocc]).reshape(npr, nl, ns, m)
        cxl = jnp.conj(x_l)
        bd_k = jnp.einsum("msu,pmsu->pu", cxl, t_occ)
        if nb > nocc:
            t_vir = _pin_rm(c2[:, nocc:] @ fr[nocc:]).reshape(npr, nl, ns, m)
            b_k = bd_k + jnp.einsum("msu,pmsu->pu", cxl, t_vir)
        else:
            t_vir = None
            b_k = bd_k
        if stream_k:
            gl_par = _gram_l_only(x_ibz[p_l], nl)
            gro_par = _gram_ro_only(x_ibz[p_r], nocc)
        else:
            gl_par = grams_ibz[p_l, 0]
            gro_par = grams_ibz[p_r, 1:]
        g_l = _unfold_gram_one(gl_par, perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik], ns, m)
        g_ro = _unfold_gram_pair(gro_par, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
        g2, b, bd = acc
        acc = (g2 + _pair_both(g_l, g_ro, ns, m), b + b_k, bd + bd_k)
        return acc, (t_occ, t_vir)

    z2, zb = jnp.zeros((2, m, m), x_ibz.dtype), jnp.zeros((npr, m), x_ibz.dtype)
    (g2, b, bd), (t_occ, t_vir) = lax.scan(step, (z2, zb, zb), (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q))
    return g2[0], g2[1], b, bd, t_occ, t_vir


def _solve_adjoint(g, gd, b, bd, wv, wx, lam_rel):
    """cap_v, cap_x of one q and the adjoint matrices of S = wv cap_v + wx cap_x (place_mem, stage 3).

    g, gd : (M, M);  b, bd : (P, M).  a = (G + lam)^-1 b^T, lam = lam_rel tr G / M,
    cap_v = tr b^+ a, cap_x = 2 Re tr a^+ b^D - tr a^+ G^D a, z = (G + lam)^-1 (b^D - G^D a),
    Q = -wv a a^+ - wx (z a^+ + a z^+) + (lam_rel / M) tr[.] 1,  Q_D = -wx a a^+,  Bb = 2 (wv a + wx z),  Bd = 2 wx a.
    Returns cap_v, cap_x, Q (M, M), Q_D (M, M), Bb (P, M), Bd (P, M).
    """
    m = g.shape[0]
    idx = jnp.arange(m)
    g = 0.5 * (g + jnp.conj(g.T))
    gd = 0.5 * (gd + jnp.conj(gd.T))
    lam = lam_rel * jnp.real(jnp.trace(g)) / m
    chol = jnp.linalg.cholesky(g.at[idx, idx].add(lam))
    lower = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True)
    upper = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True, trans="C")
    bm, bdm = b.T, bd.T
    y = lower(bm)
    cap_v = jnp.sum(jnp.abs(y) ** 2)
    a = upper(y)
    ga = gd @ a
    cap_x = 2 * jnp.sum(jnp.real(jnp.conj(a) * bdm)) - jnp.sum(jnp.real(jnp.conj(a) * ga))
    z = upper(lower(bdm - ga))
    aa = a @ jnp.conj(a.T)
    za = z @ jnp.conj(a.T)
    q0 = -wv * aa - wx * (za + jnp.conj(za.T))
    q = q0.at[idx, idx].add((lam_rel / m) * jnp.real(jnp.trace(q0)))
    return cap_v, cap_x, q, -wx * aa, (2 * (wv * a + wx * z)).T, (2 * wx * a).T


def _b_adjoint(xb, x, kq_row, c_q, t_occ, t_vir, bb, bdb, nl, nocc, c_k_first=False):
    """Add the adjoint of b_q, b^D_q to Xbar (n_k, B, n_s, M); shapes as ``_q_forward``; bb, bdb : (P, M)."""
    nk, nb, ns, m = x.shape
    c_seq = c_q if c_k_first else jnp.moveaxis(c_q, 1, 0)
    npr = c_seq.shape[1]
    bb_occ = bb + bdb
    cbb_occ, cbb = jnp.conj(bb_occ), jnp.conj(bb)

    def step(xb, a):
        ik, kp, c_k, to_k, tv_k = a
        bar_l = jnp.einsum("pu,pmsu->msu", cbb_occ, to_k)
        if nb > nocc:
            bar_l = bar_l + jnp.einsum("pu,pmsu->msu", cbb, tv_k)
        xl = x[ik, :nl]
        y_occ = (bb_occ[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        bar_occ = jnp.conj(c2[:, :nocc]).T @ y_occ
        if nb > nocc:
            y_vir = (bb[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
            bar_r = jnp.concatenate([bar_occ, jnp.conj(c2[:, nocc:]).T @ y_vir], axis=0).reshape(nb, ns, m)
        else:
            bar_r = bar_occ.reshape(nb, ns, m)
        return xb.at[ik, :nl].add(bar_l).at[kp].add(bar_r), None

    xb, _ = lax.scan(step, xb, (jnp.arange(nk), kq_row, c_seq, t_occ, t_vir))
    return xb


def _b_adjoint_ibz(xb_k, x_ibz, kq_row, c_q, t_occ, t_vir, bb, bdb, nl, nocc,
                   k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k):
    """IBZ version of ``_b_adjoint`` accumulating into full-k ``xb_k (nk, B, ns, M)`` in child tilde-X space."""
    nk = kq_row.shape[0]
    nb, ns, m = x_ibz.shape[1], x_ibz.shape[2], x_ibz.shape[3]
    npr = c_q.shape[1]
    bb_occ = bb + bdb
    cbb_occ, cbb = jnp.conj(bb_occ), jnp.conj(bb)

    def step(xb, a):
        ik, kp, c_k, to_k, tv_k = a
        bar_l = jnp.einsum("pu,pmsu->msu", cbb_occ, to_k)
        if nb > nocc:
            bar_l = bar_l + jnp.einsum("pu,pmsu->msu", cbb, tv_k)
        p_l = k_to_ibz[ik]
        xl = _unfold_x_one(x_ibz[p_l, :nl], perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik])
        y_occ = (bb_occ[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        bar_occ = jnp.conj(c2[:, :nocc]).T @ y_occ
        if nb > nocc:
            y_vir = (bb[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
            bar_r = jnp.concatenate([bar_occ, jnp.conj(c2[:, nocc:]).T @ y_vir], axis=0).reshape(nb, ns, m)
        else:
            bar_r = bar_occ.reshape(nb, ns, m)
        return xb.at[ik, :nl].add(bar_l).at[kp].add(bar_r), None

    xb_k, _ = lax.scan(step, xb_k, (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q, t_occ, t_vir))
    return xb_k


def _pull_psi_one(cg, g, kvec, pts, bar, inv_sqrt_n, ph=None):
    """grad[mu, :] = Re sum_ns conj(bar[n, s, mu]) d psi_nks(u_mu) / d u_mu for one k: (M, 3).

    psi_nks(u) = inv_sqrt_n sum_G c[n, s, G] exp(2 pi i (k + G).u), so with W[G, mu] = sum_ns c[n, s, G]
    conj(bar[n, s, mu]) (one GEMM), grad[mu, j] = -2 pi inv_sqrt_n sum_G (k + G)_j Im(exp(2 pi i (k+G).u_mu) W[G, mu]).
    cg : (B, n_s, n_G) (pad slots zero);  g : (n_G, 3) int;  bar : (B, n_s, M).
    """
    gk = g.astype(pts.dtype) + kvec[None, :]
    if ph is None:
        ph = jnp.exp(2j * jnp.pi * (gk @ pts.T))
    nb, ns, ng = cg.shape
    w = cg.reshape(nb * ns, ng).T @ jnp.conj(bar.reshape(nb * ns, -1))
    return (-2.0 * jnp.pi * inv_sqrt_n) * (jnp.imag(ph * w).T @ gk)


def _eval_psi_all(psi_g, pts, inv_sqrt_n, g_bounds=None):
    """Evaluate psi at ``pts (M, 3)`` for all k; returns ``(x, tables, ek)`` (reusing 1D phase tables)."""
    if g_bounds is None:
        return lax.map(lambda a: og._psi_points_one(a[0], a[1], a[2], pts, inv_sqrt_n), psi_g), None, None
    tables = og._phase_tables_1d(pts, g_bounds)
    ek = jnp.exp((2j * jnp.pi) * (psi_g[2] @ pts.T))
    m = pts.shape[0]

    def one_k(a):
        cg, g, ek_s = a
        ph = og._phases_from_tables(g, ek_s, tables, g_bounds)
        # Pin row-major output layout {1,0} so cuBLAS uses the same GEMM kernel whether x is
        # consumed locally (q-sharded / 1-dev) or via all_gather (k-sharded), preventing 1-ULP
        # layout-induced drift from amplifying through ill-conditioned (G + lam)^-1 solves.
        y = cg.reshape(-1, cg.shape[-1]) @ ph
        if _with_layout_constraint is not None:
            y = _with_layout_constraint(y, _Layout((0, 1)))
        return y.reshape(cg.shape[:2] + (m,))

    return lax.map(one_k, (psi_g[0], psi_g[1], ek * inv_sqrt_n)), tables, ek


def _eval_psi_nufft_all(u_psi, k_psi, pts, nb, ns, inv_sqrt_n, nufft_w, nufft_beta, chunk_bytes):
    """Evaluate psi at ``pts (M, 3)`` for all k using precomputed oversampled ES NUFFT grids ``u_psi``."""
    m = pts.shape[0]

    def one_k(a):
        u_k, kvec = a
        y = en.eval_bloch_nufft(
            u_k, kvec, pts, scale=inv_sqrt_n, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes)
        return y.reshape(nb, ns, m)

    return lax.map(one_k, (u_psi, k_psi))


def _prepare_psi_nufft_grids(c_arr, g_arr, bounds, w=8, sigma=2.0):
    """One-time Half A setup: build oversampled ES NUFFT grids ``(nk, N1, N2, N3, B*ns)`` on host/device."""
    nk, nb, ns, ng = c_arr.shape
    beta = en.default_beta(w, sigma)
    grids = []
    for ik in range(nk):
        c_flat = c_arr[ik].reshape(nb * ns, ng)
        u_k = en.prepare_sparse(c_flat, g_arr[ik], bounds, w=w, sigma=sigma, beta=beta, use_local_fft=False)
        grids.append(np.asarray(u_k))
    return np.stack(grids, axis=0)


_PSI_G_HBM_FRACTION = 0.15
_GRAM_HBM_FRACTION = 0.25
_STEP1_NUFFT_HBM_FRACTION = 0.20
_K_SHARD_NVLINK_MIN_BYTES = 64 << 20   # intra-node NVLink: shard heavy k-GEMMs when psi_g >= 64 MiB and nk >= P


def _rank_hbm_budget_bytes(mesh):
    """Per-device HBM/RAM budget in bytes (generalizes across CUDA, ROCm, and CPU)."""
    devs = [d for d in mesh.devices.flat if d.process_index == jax.process_index()] or list(jax.local_devices())
    limits = []
    for d in devs:
        stats = (d.memory_stats() or {}) if hasattr(d, "memory_stats") else {}
        lim = int(stats.get("bytes_limit") or 0)
        if lim > 0:
            limits.append(lim)
    if limits:
        return min(limits)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        pgsz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and pgsz > 0:
            return int(pages * pgsz) // max(1, len(devs))
    except (AttributeError, OSError, ValueError):
        pass
    return 1 << 34


def _should_stream_k(nk_eff, ns, m, itemsize, rank_budget_bytes, stream_k="auto"):
    """Byte-driven decision for streaming A^L/A^R/A^occ per k instead of materializing (nk_eff, 3, nsm, nsm)."""
    if stream_k is True:
        return True
    if stream_k is False:
        return False
    grams_bytes = int(nk_eff) * 3 * (int(ns) * int(m)) ** 2 * int(itemsize)
    return grams_bytes > int(_GRAM_HBM_FRACTION * int(rank_budget_bytes))


def _should_use_nufft_psi(nk_eff, nb, ns, ng_max, g_bounds, n_dev, shard_mode, rank_budget_bytes,
                          use_nufft_psi="auto", nufft_w=8, nufft_sigma=2.0):
    """Byte- and roofline-driven decision for Step 1 ES NUFFT on wavefunctions X_k."""
    if use_nufft_psi is False:
        return False
    nc = int(nb) * int(ns)
    nk_per_dev = int(nk_eff) if shard_mode == "q" else -(-int(nk_eff) // max(1, int(n_dev)))
    bytes_per_dev = nk_per_dev * en.nufft_grid_bytes(nc, g_bounds, w=nufft_w, sigma=nufft_sigma, itemsize=16)
    fits = bytes_per_dev <= int(_STEP1_NUFFT_HBM_FRACTION * int(rank_budget_bytes))
    if use_nufft_psi is True:
        return fits
    # Auto: direct DFT c_k @ exp(i G.r) runs on FP64 Tensor Cores (~15-19 TFLOP/s),
    # whereas pure-JAX 3D separable NUFFT gather is HBM-bandwidth-bound (~1.5 TB/s,
    # ~50x lower effective FLOP/s).  Require BOTH HBM fit AND ng_max past the real
    # DMMA-vs-HBM crossover (explicit use_nufft_psi=True still forces ES NUFFT).
    k_len = 2 * int(nufft_w)
    nufft_fmas = k_len ** 3 + k_len ** 2 + k_len
    return fits and (int(ng_max) >= max(60_000, 12 * nufft_fmas))


def _pack_psum_outputs(cv_s, cx_s, grad, axes):
    """Pack (cv_s, cx_s, grad) into a single float all-reduce (1 NCCL collective)."""
    if not axes:
        return cv_s, cx_s, grad
    packed = jnp.concatenate([jnp.stack([cv_s, cx_s]).astype(grad.dtype), grad.reshape(-1)])
    reduced = lax.psum(packed, axes)
    return reduced[0], reduced[1], reduced[2:].reshape(grad.shape)


def _apply_gram_bars(bl, br, bo, x_k, nl, nocc):
    """Convert Gram adjoints (bl, br, bo) of shape (ns, M, ns, M) to Xbar_g (B, ns, M) via disjoint slabs."""
    nb, ns, m = x_k.shape
    e1, e2 = min(nl, nocc), max(nl, nocc)
    f = _flat(x_k)
    mid4 = br + (bl if nl >= nocc else bo)
    low = (mid4 + (bo if nl >= nocc else bl)).reshape(ns * m, ns * m)
    parts = [low @ f[:, :e1]]
    if e2 > e1:
        parts.append(mid4.reshape(ns * m, ns * m) @ f[:, e1:e2])
    if nb > e2:
        parts.append(br.reshape(ns * m, ns * m) @ f[:, e2:])
    bar_f = 2.0 * (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1))
    return jnp.transpose(bar_f.reshape(ns, m, nb), (2, 0, 1))


def _gram_bars_and_apply_tiled(x_k, g4, x_ref, qqd, kq_col, kinv_col, nl, nocc, stream_k=False, m_tile=None):
    """L2-tiled Gram-adjoint accumulation fused with ``_apply_gram_bars`` -> ``Xbar_g (B, ns, M)``.

    Tiles over ``M``-row blocks (fitting ``(bl_T, br_T, bo_T)`` inside A100 40 MB L2) and reduces
    q-contributions in byte-bounded chunks before contracting each row block directly with ``f = _flat(x_k)``.
    Never materializes the full ``(3, ns, M, ns, M)`` Gram-bar tensors in HBM (-1.4 GB peak HBM and
    eliminates 2*nq carry ping-pong passes in HBM).
    """
    nb, ns, m = x_k.shape
    nq_local = qqd.shape[0]
    e1, e2 = min(nl, nocc), max(nl, nocc)
    f = _flat(x_k)                                                  # (ns * m, nb)

    if m_tile is None:
        # Target <= 28 MiB per M-tile for (bl_T, br_T, bo_T) (fits A100 40 MB L2 cache)
        row_bytes = 3 * ns * ns * m * 16
        b_m = max(1, min(m, (28 << 20) // max(1, row_bytes)))
        align = max(1, 64 // ns)
        if b_m >= align:
            b_m = (b_m // align) * align
    else:
        b_m = max(1, min(m, int(m_tile)))

    tile_3_bytes = max(1, 3 * ns * b_m * ns * m * 16)
    q_max = max(1, min(nq_local, (224 << 20) // tile_3_bytes))
    if q_max >= nq_local:
        q_blk = nq_local
    else:
        n_qch = -(-nq_local // q_max)
        q_blk = max(1, min(q_max, -(-nq_local // n_qch)))

    def _contract_tile(bl_t, br_t, bo_t, tile_m):
        mid4 = br_t + (bl_t if nl >= nocc else bo_t)
        low = (mid4 + (bo_t if nl >= nocc else bl_t)).reshape(ns * tile_m, ns * m)
        parts = [_pin_rm(low @ f[:, :e1])]
        if e2 > e1:
            parts.append(_pin_rm(mid4.reshape(ns * tile_m, ns * m) @ f[:, e1:e2]))
        if nb > e2:
            parts.append(_pin_rm(br_t.reshape(ns * tile_m, ns * m) @ f[:, e2:]))
        bar_f_t = 2.0 * (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1))
        return bar_f_t.reshape(ns, tile_m, nb)

    def _eval_tile(mu0, tile_m):
        z0, o1 = jnp.int32(0), jnp.int32(1)
        mu0_i = jnp.asarray(mu0, dtype=jnp.int32)
        qqd_t = lax.dynamic_slice_in_dim(qqd, mu0_i, tile_m, axis=2)  # (nq_local, 2, tile_m, m)
        if stream_k:
            def _one_q_stream(qqd_i, kp, km):
                kp_i = jnp.asarray(kp, dtype=jnp.int32)
                km_i = jnp.asarray(km, dtype=jnp.int32)
                qe = qqd_i[0][None, :, None, :]
                qde = qqd_i[1][None, :, None, :]
                xl_full = _flat(x_ref[km_i, :nl])
                xl_t = _flat(lax.dynamic_slice(x_ref, (km_i, z0, z0, mu0_i), (1, nl, ns, tile_m))[0])
                glm = _pin_rm(xl_t @ jnp.conj(xl_full.T)).reshape(ns, tile_m, ns, m)
                xr_full = _flat(x_ref[kp_i])
                xr_t = _flat(lax.dynamic_slice(x_ref, (kp_i, z0, z0, mu0_i), (1, nb, ns, tile_m))[0])
                gop = _pin_rm(xr_t[:, :nocc] @ jnp.conj(xr_full[:, :nocc].T)).reshape(ns, tile_m, ns, m)
                grp = (gop + _pin_rm(xr_t[:, nocc:] @ jnp.conj(xr_full[:, nocc:].T)).reshape(ns, tile_m, ns, m)) \
                    if nb > nocc else gop
                return jnp.conj(qe) * grp + jnp.conj(qde) * gop, qe * glm, qde * glm

            if nq_local == 1:
                bl_t, br_t, bo_t = _one_q_stream(qqd_t[0], kq_col[0], kinv_col[0])
            else:
                z_t = jnp.zeros((ns, tile_m, ns, m), x_k.dtype)

                def acc_s(bars, b):
                    dbl, dbr, dbo = _one_q_stream(b[0], b[1], b[2])
                    return (bars[0] + dbl, bars[1] + dbr, bars[2] + dbo), None

                (bl_t, br_t, bo_t), _ = lax.scan(acc_s, (z_t, z_t, z_t), (qqd_t, kq_col, kinv_col))
            return _contract_tile(bl_t, br_t, bo_t, tile_m)

        def _reduce_q_chunk(qqd_c, kp_c, km_c):
            kp_i = jnp.asarray(kp_c, dtype=jnp.int32)
            km_i = jnp.asarray(km_c, dtype=jnp.int32)
            glm = jax.vmap(
                lambda km: lax.dynamic_slice(g4, (km, z0, z0, mu0_i, z0, z0), (1, 1, ns, tile_m, ns, m))[0, 0]
            )(km_i)
            gro = jax.vmap(
                lambda kp: lax.dynamic_slice(g4, (kp, o1, z0, mu0_i, z0, z0), (1, 2, ns, tile_m, ns, m))[0]
            )(kp_i)
            q_e = qqd_c[:, :, None, :, None, :]                     # (q_c, 2, 1, tile_m, 1, m)
            bl_c = jnp.sum(jnp.conj(q_e) * gro, axis=(0, 1))
            br_bo_c = jnp.sum(q_e * glm[:, None], axis=0)
            return bl_c, br_bo_c[0], br_bo_c[1]

        if nq_local == 1:
            qe = qqd_t[0, 0][None, :, None, :]
            qde = qqd_t[0, 1][None, :, None, :]
            km0 = jnp.asarray(kinv_col[0], dtype=jnp.int32)
            kp0 = jnp.asarray(kq_col[0], dtype=jnp.int32)
            glm = lax.dynamic_slice(g4, (km0, z0, z0, mu0_i, z0, z0), (1, 1, ns, tile_m, ns, m))[0, 0]
            gro = lax.dynamic_slice(g4, (kp0, o1, z0, mu0_i, z0, z0), (1, 2, ns, tile_m, ns, m))[0]
            bl_t = jnp.conj(qe) * gro[0] + jnp.conj(qde) * gro[1]
            br_t = qe * glm
            bo_t = qde * glm
        elif q_blk >= nq_local:
            bl_t, br_t, bo_t = _reduce_q_chunk(qqd_t, kq_col, kinv_col)
        else:
            n_qf = nq_local // q_blk
            q_rem = nq_local - n_qf * q_blk
            z_t = jnp.zeros((ns, tile_m, ns, m), x_k.dtype)
            qqd_b = qqd_t[:n_qf * q_blk].reshape(n_qf, q_blk, 2, tile_m, m)
            kp_b = kq_col[:n_qf * q_blk].reshape(n_qf, q_blk)
            km_b = kinv_col[:n_qf * q_blk].reshape(n_qf, q_blk)

            def acc_q(bars, blk):
                dbl, dbr, dbo = _reduce_q_chunk(blk[0], blk[1], blk[2])
                return (bars[0] + dbl, bars[1] + dbr, bars[2] + dbo), None

            (bl_t, br_t, bo_t), _ = lax.scan(acc_q, (z_t, z_t, z_t), (qqd_b, kp_b, km_b))
            if q_rem > 0:
                dbl, dbr, dbo = _reduce_q_chunk(
                    qqd_t[n_qf * q_blk:], kq_col[n_qf * q_blk:], kinv_col[n_qf * q_blk:])
                bl_t, br_t, bo_t = bl_t + dbl, br_t + dbr, bo_t + dbo
        return _contract_tile(bl_t, br_t, bo_t, tile_m)

    if b_m >= m:
        bar_f = _eval_tile(jnp.int32(0), m)
        return jnp.transpose(bar_f, (2, 0, 1))

    n_full = m // b_m
    rem = m - n_full * b_m
    starts = jnp.arange(n_full, dtype=jnp.int32) * b_m
    full_out = lax.map(lambda mu0: _eval_tile(mu0, b_m), starts)    # (n_full, ns, b_m, nb)
    full_out = jnp.transpose(full_out, (1, 0, 2, 3)).reshape(ns, n_full * b_m, nb)
    if rem > 0:
        tail_out = _eval_tile(jnp.int32(n_full * b_m), rem)
        bar_f = jnp.concatenate([full_out, tail_out], axis=1)
    else:
        bar_f = full_out
    return jnp.transpose(bar_f, (2, 0, 1))


def _gram_adjoint_pull(pts, psi_g, x, grams, xb, qqd_all, kq_t, kinv_t, nl, nocc, inv_sqrt_n,
                       tables=None, ek=None, g_bounds=None, stream_k=False, x_full=None,
                       u_psi=None, nufft_w=8, nufft_beta=None, chunk_bytes=en._DEFAULT_CHUNK_BYTES,
                       m_tile=None):
    """Position gradient (M, 3) for the local k-points ``psi_g``, ``x``, ``xb`` (optional): per k, the adjoint of the
    three Gram factors from ``qqd_all (n_q, 2, M, M)`` (or ``(q_all, qd_all)`` tuple), their pull-back to Xbar_k,
    and the pull-back to positions.

    psi_g : (c (nk_loc, B, n_s, n_G), g (nk_loc, n_G, 3), k (nk_loc, 3));
    grams : (nk, 3, n_s M, n_s M) packed stack (or 3-tuple; ignored when ``stream_k=True``);
    kq_t, kinv_t : (nk_loc, n_q) indices of [k+q] and [k-q] into ``grams`` (all real k).
    """
    g_all = None if stream_k else _grams_as_stack(grams)
    x_ref = x if x_full is None else x_full
    qqd = jnp.stack(qqd_all, axis=1) if isinstance(qqd_all, tuple) else qqd_all
    nk_loc, nb, ns, m = x.shape
    g4 = None if stream_k else g_all.reshape(g_all.shape[0], 3, ns, m, ns, m)
    ek_seq = jnp.zeros((nk_loc, 1), pts.dtype) if ek is None else ek
    has_xb = xb is not None
    use_nufft = u_psi is not None

    def step(grad, a):
        if use_nufft:
            if has_xb:
                u_k, kvec, x_k, xb_k, kq_col, kinv_col = a
            else:
                u_k, kvec, x_k, kq_col, kinv_col = a
        else:
            if has_xb:
                cg, g, kvec, x_k, xb_k, kq_col, kinv_col, ek_k = a
            else:
                cg, g, kvec, x_k, kq_col, kinv_col, ek_k = a

        bar_g = _gram_bars_and_apply_tiled(
            x_k, g4, x_ref, qqd, kq_col, kinv_col, nl, nocc, stream_k=stream_k, m_tile=m_tile)
        bar_x = xb_k + bar_g if has_xb else bar_g
        if use_nufft:
            g_step = en.pull_bloch_nufft(
                u_k, kvec, pts, bar_x.reshape(nb * ns, m), x_val=x_k.reshape(nb * ns, m),
                scale=inv_sqrt_n, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes)
        else:
            ph = None if tables is None else og._phases_from_tables(g, ek_k, tables, g_bounds)
            g_step = _pull_psi_one(cg, g, kvec, pts, bar_x, inv_sqrt_n, ph=ph)
        return grad + g_step, None

    if use_nufft:
        xs = (u_psi, psi_g[2], x, xb, kq_t, kinv_t) if has_xb else (u_psi, psi_g[2], x, kq_t, kinv_t)
    else:
        xs = psi_g + ((x, xb, kq_t, kinv_t, ek_seq) if has_xb else (x, kq_t, kinv_t, ek_seq))
    grad, _ = lax.scan(step, jnp.zeros_like(pts), xs)
    return grad


def _gram_adjoint_pull_ibz(pts, psi_g_ibz, x_ibz, grams_ibz, xb_k, qqd_all, kq_t, kinv_t, nl, nocc, inv_sqrt_n,
                           k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k,
                           tables=None, ek_ibz=None, g_bounds=None, stream_k=False, orbit_grad=False,
                           u_psi_ibz=None, nufft_w=8, nufft_beta=None, chunk_bytes=en._DEFAULT_CHUNK_BYTES):
    """IBZ-reduced Gram adjoint and position gradient pullback.

    - ``orbit_grad=False`` (default): returns exact unconstrained ``(M, 3)`` gradient matching full-BZ
      ``FastObjective`` to machine precision (even with random probes), using only IBZ parent wavefunctions.
    - ``orbit_grad=True`` (used inside ``lbfgs_sym`` / ``optimise_sym``): merges all child adjoints onto their
      IBZ parent first so Gram-adjoint GEMMs and wavefunction pullbacks execute only ``nk_ibz`` times
      (4-12x faster Step 5!) while yielding exact ``OrbitParam.pull(grad)``.
    """
    nk_ibz, nb, ns, m = x_ibz.shape
    nk = k_to_ibz.shape[0]
    r4 = lambda a: a.reshape(ns, m, ns, m)
    zero = jnp.zeros((ns, m, ns, m), x_ibz.dtype)
    has_xb = xb_k is not None
    use_nufft = u_psi_ibz is not None
    qqd = jnp.stack(qqd_all, axis=1) if isinstance(qqd_all, tuple) else qqd_all
    nq_local = qqd.shape[0]

    def _get_ro_child(kp):
        pr = k_to_ibz[kp]
        gro_par = _gram_ro_only(x_ibz[pr], nocc) if stream_k else grams_ibz[pr, 1:]
        gro = _unfold_gram_pair(gro_par, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
        return r4(gro[0]), r4(gro[1])

    def _get_l_child(km):
        pl_idx = k_to_ibz[km]
        gl_par = _gram_l_only(x_ibz[pl_idx], nl) if stream_k else grams_ibz[pl_idx, 0]
        gl = _unfold_gram_one(gl_par, perm_k[km], phase_k[km], d_spin_k[km], is_trs_k[km], ns, m)
        return r4(gl)

    def _child_bars(kq_col, kinv_col):
        if nq_local == 1:
            qe, qde = qqd[0, 0][None, :, None, :], qqd[0, 1][None, :, None, :]
            glm = _get_l_child(kinv_col[0])
            grp, gop = _get_ro_child(kq_col[0])
            return jnp.conj(qe) * grp + jnp.conj(qde) * gop, qe * glm, qde * glm

        def acc(bars, b):
            qqd_i, kp, km = b
            qe, qde = qqd_i[0][None, :, None, :], qqd_i[1][None, :, None, :]
            glm = _get_l_child(km)
            grp, gop = _get_ro_child(kp)
            return (bars[0] + jnp.conj(qe) * grp + jnp.conj(qde) * gop,
                    bars[1] + qe * glm, bars[2] + qde * glm), None

        (bl, br, bo), _ = lax.scan(acc, (zero, zero, zero), (qqd, kq_col, kinv_col))
        return bl, br, bo

    def _pull_parent(p_idx, bar_x):
        if use_nufft:
            return en.pull_bloch_nufft(
                u_psi_ibz[p_idx], psi_g_ibz[2][p_idx], pts,
                bar_x.reshape(nb * ns, m), x_val=x_ibz[p_idx].reshape(nb * ns, m),
                scale=inv_sqrt_n, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes)
        cg, g, kvec = psi_g_ibz[0][p_idx], psi_g_ibz[1][p_idx], psi_g_ibz[2][p_idx]
        ph = None if tables is None else og._phases_from_tables(g, ek_ibz[p_idx], tables, g_bounds)
        return _pull_psi_one(cg, g, kvec, pts, bar_x, inv_sqrt_n, ph=ph)

    if orbit_grad:
        # Merge all children onto their IBZ parent BEFORE the psi pullback (nk_ibz pullbacks only!).
        # Along any orbit-closed displacement d u, sum_mu (R_s^T g_{pi(mu)}) . d u_mu = sum_a g_a . d u_a identically.
        if stream_k:
            # CRITICAL OOM FIX: when stream_k=True, NEVER materialize z_bar_g (nk_ibz, 3, ns, m, ns, m)
            # (192 GB at M=10k, ns=2, nk_ibz=10!).  Contract each child's folded Gram bars linearly against
            # x_ibz[p_idx] immediately and accumulate ONLY bar_x (nk_ibz, B, ns, m).
            z_bar_x = jnp.zeros_like(x_ibz)

            def accum_child_stream(bx_acc, a):
                ik, kq_col, kinv_col = a
                p_idx = k_to_ibz[ik]
                bl, br, bo = _child_bars(kq_col, kinv_col)
                inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
                bl_p = _fold_gram_bar_one(bl, inv_p, ph_k, ds_k, tr_k, ns, m)
                br_p = _fold_gram_bar_one(br, inv_p, ph_k, ds_k, tr_k, ns, m)
                bo_p = _fold_gram_bar_one(bo, inv_p, ph_k, ds_k, tr_k, ns, m)
                bar_g = _apply_gram_bars(bl_p, br_p, bo_p, x_ibz[p_idx], nl, nocc)
                if has_xb:
                    bar_ik = _fold_x_bar_one(xb_k[ik], inv_p, ph_k, ds_k, tr_k) + bar_g
                else:
                    bar_ik = bar_g
                return bx_acc.at[p_idx].add(bar_ik), None

            bx_tot, _ = lax.scan(
                accum_child_stream, z_bar_x, (jnp.arange(nk, dtype=jnp.int32), kq_t, kinv_t))

            def pull_one_parent_stream(grad, p_idx):
                return grad + _pull_parent(p_idx, bx_tot[p_idx]), None

            grad, _ = lax.scan(
                pull_one_parent_stream, jnp.zeros_like(pts), jnp.arange(nk_ibz, dtype=jnp.int32))
            return grad

        z_bar_g = jnp.zeros((nk_ibz, 3, ns, m, ns, m), x_ibz.dtype)
        z_bar_x = jnp.zeros_like(x_ibz) if has_xb else None

        def accum_child(carry, a):
            bg_acc, bx_acc = carry
            ik, kq_col, kinv_col = a
            p_idx = k_to_ibz[ik]
            bl, br, bo = _child_bars(kq_col, kinv_col)
            inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
            bl_p = _fold_gram_bar_one(bl, inv_p, ph_k, ds_k, tr_k, ns, m)
            br_p = _fold_gram_bar_one(br, inv_p, ph_k, ds_k, tr_k, ns, m)
            bo_p = _fold_gram_bar_one(bo, inv_p, ph_k, ds_k, tr_k, ns, m)
            bg_acc = bg_acc.at[p_idx].add(jnp.stack([bl_p, br_p, bo_p], axis=0))
            if has_xb:
                bx_p = _fold_x_bar_one(xb_k[ik], inv_p, ph_k, ds_k, tr_k)
                bx_acc = bx_acc.at[p_idx].add(bx_p)
            return (bg_acc, bx_acc), None

        (bg_tot, bx_tot), _ = lax.scan(
            accum_child, (z_bar_g, z_bar_x), (jnp.arange(nk, dtype=jnp.int32), kq_t, kinv_t))

        def pull_one_parent(grad, p_idx):
            bg_p = bg_tot[p_idx]
            bar_g = _apply_gram_bars(bg_p[0], bg_p[1], bg_p[2], x_ibz[p_idx], nl, nocc)
            bar_x = bx_tot[p_idx] + bar_g if has_xb else bar_g
            return grad + _pull_parent(p_idx, bar_x), None

        grad, _ = lax.scan(pull_one_parent, jnp.zeros_like(pts), jnp.arange(nk_ibz, dtype=jnp.int32))
        return grad

    # Exact unconstrained (M, 3) gradient: rotate each child's parent pullback by R_k^T and un-permute by perm_k
    def step_child(grad, a):
        ik, kq_col, kinv_col = a
        p_idx = k_to_ibz[ik]
        bl, br, bo = _child_bars(kq_col, kinv_col)
        inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
        bl_p = _fold_gram_bar_one(bl, inv_p, ph_k, ds_k, tr_k, ns, m)
        br_p = _fold_gram_bar_one(br, inv_p, ph_k, ds_k, tr_k, ns, m)
        bo_p = _fold_gram_bar_one(bo, inv_p, ph_k, ds_k, tr_k, ns, m)
        bar_g = _apply_gram_bars(bl_p, br_p, bo_p, x_ibz[p_idx], nl, nocc)
        if has_xb:
            bar_x = _fold_x_bar_one(xb_k[ik], inv_p, ph_k, ds_k, tr_k) + bar_g
        else:
            bar_x = bar_g
        g_par = _pull_parent(p_idx, bar_x)
        # (grad_child)[mu] = R_k^T @ g_par[perm_k[mu]]
        g_child = g_par[perm_k[ik]] @ R_k[ik]
        return grad + g_child, None

    grad, _ = lax.scan(step_child, jnp.zeros_like(pts), (jnp.arange(nk, dtype=jnp.int32), kq_t, kinv_t))
    return grad


def _k_forward_gather(pts, psi_g_loc, nk, nl, nocc, inv_sqrt_n, g_bounds, axes, need_x=True,
                      stream_k=False, u_psi_loc=None, nb=None, ns=None, nufft_w=8, nufft_beta=None,
                      chunk_bytes=en._DEFAULT_CHUNK_BYTES):
    """Evaluate local k-points' psi and stacked 3 band Grams (nk_loc, 3, nsm, nsm); zero-copy all_gather."""
    if u_psi_loc is not None:
        x_loc = _eval_psi_nufft_all(
            u_psi_loc, psi_g_loc[2], pts, nb, ns, inv_sqrt_n, nufft_w, nufft_beta, chunk_bytes)
        tables, ek_loc = None, None
    else:
        x_loc, tables, ek_loc = _eval_psi_all(psi_g_loc, pts, inv_sqrt_n, g_bounds=g_bounds)

    if stream_k:
        x = lax.all_gather(x_loc, axes, axis=0, tiled=True)[:nk] if axes else x_loc
        return x_loc, tables, ek_loc, x, None

    if not axes:
        g_loc = lax.map(lambda x_k: _gram3_stack(x_k, nl, nocc), x_loc)
        return x_loc, tables, ek_loc, (x_loc if need_x else None), g_loc
    nsm = x_loc.shape[2] * x_loc.shape[3]
    g_loc_p = lax.map(lambda x_k: _pack_hermitian_rfp(_gram3_stack(x_k, nl, nocc)), x_loc)
    x = lax.all_gather(x_loc, axes, axis=0, tiled=True)[:nk] if need_x else None
    g_all_p = lax.all_gather(g_loc_p, axes, axis=0, tiled=True)[:nk]
    g_all = _unpack_hermitian_rfp(g_all_p, nsm)
    return x_loc, tables, ek_loc, x, g_all


def _k_backward_pull(pts, psi_g_loc, x_loc, grams, xb, qqd_loc, kq_t_loc, kinv_t_loc,
                     nk, nk_pad, nl, nocc, inv_sqrt_n, tables, ek_loc, g_bounds, axes,
                     stream_k=False, x_full=None, u_psi_loc=None, nufft_w=8, nufft_beta=None,
                     chunk_bytes=en._DEFAULT_CHUNK_BYTES):
    """RFP-packed 2x-smaller all_gather of Hermitian (Q, Q_D) over q, reduce-scatter Xbar over k, pull on local k."""
    qqd_full = _all_gather_hermitian(qqd_loc, axes) if axes else qqd_loc
    if xb is None:
        xb_loc = None
    elif axes:
        xb_pad = xb if nk_pad == nk else jnp.pad(xb, ((0, nk_pad - nk), (0, 0), (0, 0), (0, 0)))
        xb_loc = lax.psum_scatter(xb_pad, axes, scatter_dimension=0, tiled=True)
    else:
        xb_loc = xb
    return _gram_adjoint_pull(
        pts, psi_g_loc, x_loc, grams, xb_loc, qqd_full, kq_t_loc, kinv_t_loc,
        nl, nocc, inv_sqrt_n, tables=tables, ek=ek_loc, g_bounds=g_bounds,
        stream_k=stream_k, x_full=x_full, u_psi=u_psi_loc, nufft_w=nufft_w,
        nufft_beta=nufft_beta, chunk_bytes=chunk_bytes)


def _fast_q_loop(x, grams, kq, c, w, wv, wx, nl, nocc, lam_rel, c_k_first, stream_k=False):
    """Per-q scan of FastObjective: forward Gram/b, Cholesky solve & adjoint, b-adjoint into Xbar."""
    def one_q(xb, a):
        kq_row, c_q, w_q = a
        g, gd, b, bd, t_occ, t_vir = _q_forward(
            x, grams, kq_row, c_q, nl, nocc, c_k_first=c_k_first, stream_k=stream_k)
        cap_v, cap_x, q, qd, bb, bdb = _solve_adjoint(g, gd, b, bd, w_q * wv, w_q * wx, lam_rel)
        xb = _b_adjoint(xb, x, kq_row, c_q, t_occ, t_vir, bb, bdb, nl, nocc, c_k_first=c_k_first)
        return xb, (w_q * cap_v, w_q * cap_x, jnp.stack([q, qd], axis=0))

    if kq.shape[0] == 1:
        xb, (cv0, cx0, qqd0) = one_q(jnp.zeros_like(x), (kq[0], c[0], w[0]))
        return xb, (cv0[None], cx0[None], qqd0[None])
    return lax.scan(one_q, jnp.zeros_like(x), (kq, c, w))


def _fast_q_loop_ibz(x_ibz, grams_ibz, kq, c, w, wv, wx, nl, nocc, lam_rel,
                     k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k, stream_k=False):
    """Per-q scan of IBZ-reduced FastObjective."""
    nk = kq.shape[1]
    nb, ns, m = x_ibz.shape[1], x_ibz.shape[2], x_ibz.shape[3]
    z_xb = jnp.zeros((nk, nb, ns, m), x_ibz.dtype)

    def one_q(xb, a):
        kq_row, c_q, w_q = a
        g, gd, b, bd, t_occ, t_vir = _q_forward_ibz(
            x_ibz, grams_ibz, kq_row, c_q, nl, nocc,
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k, stream_k=stream_k)
        cap_v, cap_x, q, qd, bb, bdb = _solve_adjoint(g, gd, b, bd, w_q * wv, w_q * wx, lam_rel)
        xb = _b_adjoint_ibz(
            xb, x_ibz, kq_row, c_q, t_occ, t_vir, bb, bdb, nl, nocc,
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k)
        return xb, (w_q * cap_v, w_q * cap_x, jnp.stack([q, qd], axis=0))

    if kq.shape[0] == 1:
        xb, (cv0, cx0, qqd0) = one_q(z_xb, (kq[0], c[0], w[0]))
        return xb, (cv0[None], cx0[None], qqd0[None])
    return lax.scan(one_q, z_xb, (kq, c, w))


def device_value_and_grad(pts, psi_g, kq, kinv, c, w, wv, wx, nl, nocc, lam_rel, inv_sqrt_n,
                          g_bounds=None, c_k_first=False, stream_k=False):
    """Single-device value and gradient: (sum_q w_q cap_v_q, sum_q w_q cap_x_q, grad of sum_q w_q (wv cap_v + wx cap_x))."""
    x, tables, ek = _eval_psi_all(psi_g, pts, inv_sqrt_n, g_bounds=g_bounds)
    grams = None if stream_k else lax.map(lambda x_k: _gram3_stack(x_k, nl, nocc), x)
    xb, (cv, cx, qqd_all) = _fast_q_loop(
        x, grams, kq, c, w, wv, wx, nl, nocc, lam_rel, c_k_first, stream_k=stream_k)
    grad = _gram_adjoint_pull(
        pts, psi_g, x, grams, xb, qqd_all, kq.T, kinv.T, nl, nocc, inv_sqrt_n,
        tables=tables, ek=ek, g_bounds=g_bounds, stream_k=stream_k)
    return jnp.sum(cv), jnp.sum(cx), grad


def default_mesh(n_dev=None):
    """First ``n_dev`` (default: all) devices of this process as a ('x', 'y') mesh (square if square, else n x 1)."""
    dev = jax.devices()
    n = len(dev) if n_dev is None else int(n_dev)
    nx = int(round(np.sqrt(n)))
    shape = (nx, nx) if nx * nx == n else (n, 1)
    return Mesh(np.array(dev[:n]).reshape(shape), ("x", "y"))


def compile_value_and_grad(mesh, nk, nk_pad, nl, nocc, lam_rel, inv_sqrt_n, g_bounds=None, c_k_first=False,
                           shard_mode="k", stream_k=False, use_nufft_psi=False, nb=None, ns=None,
                           nufft_w=8, nufft_sigma=2.0, chunk_bytes=en._DEFAULT_CHUNK_BYTES):
    """The jitted mesh program -> (cap_v, cap_x, grad (M, 3)).

    shard_mode == "q": q-sharded fast-path (replicated psi_g, local x/grams, 1 packed psum collective).
        Signature: (pts, psi_g_rep, kq, kinv, c, w, wv, wx).
    shard_mode == "k": k+q-sharded path (k-sharded psi_g, packed collectives).
        Signature: (pts, psi_g_k, kq, kq_t, kinv_t, c, w, wv, wx).
    When ``use_nufft_psi=True``, ``psi_g`` is ``(u_psi, dummy_g, k_psi)`` where ``u_psi`` holds oversampled ES grids.
    """
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    c_axes = axes if n_dev > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    nufft_beta = en.default_beta(nufft_w, nufft_sigma)

    if shard_mode == "q":
        def body_q(pts, psi_g, kq, kinv, c, w, wv, wx):
            if use_nufft_psi:
                u_psi = psi_g[0]
                x = _eval_psi_nufft_all(u_psi, psi_g[2], pts, nb, ns, inv_sqrt_n, nufft_w, nufft_beta, chunk_bytes)
                tables, ek = None, None
            else:
                u_psi = None
                x, tables, ek = _eval_psi_all(psi_g, pts, inv_sqrt_n, g_bounds=g_bounds)
            grams = None if stream_k else lax.map(lambda x_k: _gram3_stack(x_k, nl, nocc), x)
            xb, (cv, cx, qqd_all) = _fast_q_loop(
                x, grams, kq, c, w, wv, wx, nl, nocc, lam_rel, c_k_first, stream_k=stream_k)
            grad = _gram_adjoint_pull(
                pts, psi_g, x, grams, xb, qqd_all, kq.T, kinv.T,
                nl, nocc, inv_sqrt_n, tables=tables, ek=ek, g_bounds=g_bounds,
                stream_k=stream_k, u_psi=u_psi, nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes)
            return _pack_psum_outputs(jnp.sum(cv), jnp.sum(cx), grad, c_axes)

        return jax.jit(shard_map(
            body_q, mesh=mesh,
            in_specs=(rep, (rep, rep, rep), by_all, by_all, by_all, by_all, rep, rep),
            out_specs=(rep, rep, rep), check_vma=False))

    if shard_mode != "k":
        raise ValueError(f"unknown shard_mode={shard_mode!r}; expected 'q' or 'k'")

    def body_k(pts, psi_g_loc, kq, kq_t_loc, kinv_t_loc, c, w, wv, wx):
        u_psi_loc = psi_g_loc[0] if use_nufft_psi else None
        x_loc, tables, ek_loc, x, grams = _k_forward_gather(
            pts, psi_g_loc, nk, nl, nocc, inv_sqrt_n, g_bounds, c_axes, need_x=True,
            stream_k=stream_k, u_psi_loc=u_psi_loc, nb=nb, ns=ns,
            nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes)
        xb, (cv, cx, qqd_all) = _fast_q_loop(
            x, grams, kq, c, w, wv, wx, nl, nocc, lam_rel, c_k_first, stream_k=stream_k)
        grad = _k_backward_pull(
            pts, psi_g_loc, x_loc, grams, xb, qqd_all, kq_t_loc, kinv_t_loc,
            nk, nk_pad, nl, nocc, inv_sqrt_n, tables, ek_loc, g_bounds, c_axes,
            stream_k=stream_k, x_full=x, u_psi_loc=u_psi_loc,
            nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes)
        return _pack_psum_outputs(jnp.sum(cv), jnp.sum(cx), grad, c_axes)

    return jax.jit(shard_map(
        body_k, mesh=mesh,
        in_specs=(rep, (by_all, by_all, by_all), by_all, by_all, by_all, by_all, by_all, rep, rep),
        out_specs=(rep, rep, rep), check_vma=False))


def compile_value_and_grad_ibz(mesh, nl, nocc, lam_rel, inv_sqrt_n, g_bounds=None,
                               stream_k=False, orbit_grad=False, use_nufft_psi=False,
                               nb=None, ns=None, nufft_w=8, nufft_sigma=2.0,
                               chunk_bytes=en._DEFAULT_CHUNK_BYTES):
    """Jitted IBZ-reduced mesh program for FastObjective (1 packed psum collective per evaluation)."""
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    c_axes = axes if n_dev > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    nufft_beta = en.default_beta(nufft_w, nufft_sigma)

    def body_ibz(pts, psi_g_ibz, ibz_meta, perm_k, inv_perm_k, kq, kinv, c, w, wv, wx):
        k_to_ibz, R_k, tau_k, k_parent_vec, is_trs_k, d_spin_k = ibz_meta
        phase_k = _ibz_phases(pts, R_k, tau_k, k_parent_vec, is_trs_k, perm_k)
        if use_nufft_psi:
            u_psi_ibz = psi_g_ibz[0]
            x_ibz = _eval_psi_nufft_all(
                u_psi_ibz, psi_g_ibz[2], pts, nb, ns, inv_sqrt_n, nufft_w, nufft_beta, chunk_bytes)
            tables, ek_ibz = None, None
        else:
            u_psi_ibz = None
            x_ibz, tables, ek_ibz = _eval_psi_all(psi_g_ibz, pts, inv_sqrt_n, g_bounds=g_bounds)
        grams_ibz = None if stream_k else lax.map(lambda x_k: _gram3_stack(x_k, nl, nocc), x_ibz)
        xb_k, (cv, cx, qqd_all) = _fast_q_loop_ibz(
            x_ibz, grams_ibz, kq, c, w, wv, wx, nl, nocc, lam_rel,
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k, stream_k=stream_k)
        grad = _gram_adjoint_pull_ibz(
            pts, psi_g_ibz, x_ibz, grams_ibz, xb_k, qqd_all, kq.T, kinv.T, nl, nocc, inv_sqrt_n,
            k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k,
            tables=tables, ek_ibz=ek_ibz, g_bounds=g_bounds, stream_k=stream_k, orbit_grad=orbit_grad,
            u_psi_ibz=u_psi_ibz, nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes)
        return _pack_psum_outputs(jnp.sum(cv), jnp.sum(cx), grad, c_axes)

    ibz_spec = (rep, rep, rep, rep, rep, rep)
    return jax.jit(shard_map(
        body_ibz, mesh=mesh,
        in_specs=(rep, (rep, rep, rep), ibz_spec, rep, rep, by_all, by_all, by_all, by_all, rep, rep),
        out_specs=(rep, rep, rep), check_vma=False))


def _pad0(a, pad):
    return a if not pad else np.pad(a, ((0, pad),) + ((0, 0),) * (a.ndim - 1))


def _pack_u_blocks_sparse(u_blocks, nk, nb, nl):
    """Pack block-diagonal ``u_blocks`` into compact ``(nk, band, w_max)`` arrays for O(nk * B * w_max) gauge rotation.

    Returns ``(u_left_h (nk, nl, w_l), u_col_l (nk, nl, w_l), u_right (nk, nb, w_r), u_col_r (nk, nb, w_r))``,
    or ``None`` if the largest block width exceeds 64 (dense slab fallback is faster there).
    """
    w_l = 1
    w_r = 1
    for blks in u_blocks:
        if blks is None:
            continue
        for b0, b1, _ in blks:
            d = b1 - b0
            if b1 <= nl:
                w_l = max(w_l, d)
            w_r = max(w_r, d)
    if max(w_l, w_r) > 64:
        return None

    u_left_h = np.zeros((nk, nl, w_l), dtype=np.complex128)
    u_col_l = np.zeros((nk, nl, w_l), dtype=np.int32)
    u_right = np.zeros((nk, nb, w_r), dtype=np.complex128)
    u_col_r = np.zeros((nk, nb, w_r), dtype=np.int32)
    for ik, blks in enumerate(u_blocks):
        if blks is None:
            u_left_h[ik, :, 0] = 1.0
            u_col_l[ik, :, 0] = np.arange(nl, dtype=np.int32)
            u_right[ik, :, 0] = 1.0
            u_col_r[ik, :, 0] = np.arange(nb, dtype=np.int32)
            continue
        for b0, b1, u_blk in blks:
            d = b1 - b0
            cols = np.arange(b0, b1, dtype=np.int32)
            # U_right[ik, z, j] = U[ik, b0 + j, z] for z in [b0, b1)
            u_right[ik, b0:b1, :d] = u_blk.T
            u_col_r[ik, b0:b1, :d] = cols[None, :]
            if b1 <= nl:
                # U_left_h[ik, x, j] = conj(U[ik, b0 + j, x]) for x in [b0, b1)
                u_left_h[ik, b0:b1, :d] = np.conj(u_blk.T)
                u_col_l[ik, b0:b1, :d] = cols[None, :]
    return u_left_h, u_col_l, u_right, u_col_r


def _rotate_c_to_ibz_gauge(c_kf_sh, kq_sh, tbl_or_u, nl, mesh):
    """Absorb block-diagonal band gauge U^{(k)} into sharded probe tensor c_kf (nq, nk, P, L, B) on device.

    tilde_c[q, k, p, m', n'] = sum_{m, n} conj(U[k, m, m']) c[q, k, p, m, n] U[kp, n, n'].
    Executes per-q inside ``lax.map`` so 1-device and multi-device shards compute bit-identical
    fixed-shape contractions (preventing cuBLAS batch-size layout drift at cond(G+lam) ~ 1e10),
    and uses compact ``(nk, B, w_max)`` block-sparse gathers when multiplet widths are <= 64.
    """
    axes = tuple(mesh.axis_names)
    rep_spec, by_q_spec = PartitionSpec(), PartitionSpec(axes)
    rep_sh = NamedSharding(mesh, rep_spec)

    if isinstance(tbl_or_u, IBZKTable):
        packed = _pack_u_blocks_sparse(tbl_or_u.u_blocks, tbl_or_u.nk, tbl_or_u.nb, nl)
        if packed is not None:
            ul_d, cl_d, ur_d, cr_d = (device_put_process_local(a, rep_sh) for a in packed)

            def body_sparse(c_loc, kq_loc, u_lh, u_cl, u_r, u_cr):
                nk_i = c_loc.shape[1]
                k_idx = jnp.arange(nk_i, dtype=jnp.int32)[:, None, None]

                def one_q_clean(a):
                    cq, kq_q = a                                # cq: (nk, P, L, B)
                    # Gather along L (axis 2): shape (nk, L, w_l, P, B)
                    c_g = jnp.transpose(cq, (0, 2, 1, 3))[k_idx, u_cl]
                    tmp = jnp.einsum("kxj,kxjpn->kpxn", u_lh, c_g)
                    # Gather along B (axis 3): shape (nk, B, w_r, P, L)
                    cr_kp = u_cr[kq_q]
                    ur_kp = u_r[kq_q]
                    t_g = jnp.transpose(tmp, (0, 3, 1, 2))[k_idx, cr_kp]
                    return jnp.einsum("kzjpx,kzj->kpxz", t_g, ur_kp)

                return lax.map(one_q_clean, (c_loc, kq_loc))

            return shard_map(
                body_sparse, mesh=mesh,
                in_specs=(by_q_spec, by_q_spec, rep_spec, rep_spec, rep_spec, rep_spec),
                out_specs=by_q_spec, check_vma=False,
            )(c_kf_sh, kq_sh, ul_d, cl_d, ur_d, cr_d)
        u_band = tbl_or_u.U_band
    else:
        u_band = np.asarray(tbl_or_u, dtype=np.complex128)

    u_d = device_put_process_local(u_band, rep_sh)

    def body_dense(c_loc, kq_loc, u_b):
        u_l = jnp.conj(u_b[:, :nl, :nl])                        # (nk, L, L)

        def one_q(a):
            cq, kq_q = a                                        # cq: (nk, P, L, B)
            npr, nb_i = cq.shape[1], cq.shape[3]

            def one_k(ka):
                ck, ul_k, ur_k = ka                             # (P, L, B), (L, L), (B, B)
                # (L, L)^T @ (L, P*B) -> (L, P*B) with pinned row-major layout
                t_l = _pin_rm(ul_k.T @ jnp.transpose(ck, (1, 0, 2)).reshape(nl, npr * nb_i))
                t_l = jnp.transpose(t_l.reshape(nl, npr, nb_i), (1, 0, 2))
                return _pin_rm(t_l.reshape(npr * nl, nb_i) @ ur_k).reshape(npr, nl, nb_i)

            return lax.map(one_k, (cq, u_l, u_b[kq_q]))

        return lax.map(one_q, (c_loc, kq_loc))

    return shard_map(
        body_dense, mesh=mesh, in_specs=(by_q_spec, by_q_spec, rep_spec), out_specs=by_q_spec, check_vma=False
    )(c_kf_sh, kq_sh, u_d)


class FastObjective(pl.CoulombObjective):
    """Drop-in for place_nio.QObjective / place_mem.StagedObjective: value = (1 - occ_weight) J_v + occ_weight J_x.

    FastObjective(ctx, probes, lam_rel=1e-9, occ_weight=0.5, star=False, time_reversal=False, mesh=None,
                  shard_mode="auto", ibz=True, use_nufft_psi="auto", nufft_w=8, nufft_sigma=2.0,
                  stream_k="auto")
      star           one q per star of ``probes.qs`` with the star multiplicity as weight
      mesh           a ``jax.sharding.Mesh`` (any axis names); default: every device of the process
      shard_mode     "auto" (default), "q", or "k"
      ibz            True (default): automatically reduce Steps 1 & 2 to irreducible k-parents when both
                     wavefunctions and points respect crystal symmetry (seamless fallback to full BZ otherwise)
      use_nufft_psi  "auto" (default), True, or False: native Barnett ES Type-2 NUFFT for Step 1 X_k
      nufft_w        ES NUFFT half-width (default 8 -> ~3e-14; 6 -> ~1e-11)
      stream_k       "auto" (default), True, or False: stream band Grams per k when (nk, 3, ns*M, ns*M)
                     would exceed the rank HBM budget
    """

    def __init__(self, ctx, probes, lam_rel=1e-9, occ_weight=0.5, star=False, time_reversal=False, mesh=None,
                 shard_mode="auto", ibz=True, ibz_tol=1e-10, use_nufft_psi="auto", nufft_w=8, nufft_sigma=2.0,
                 stream_k="auto"):
        if shard_mode not in ("auto", "q", "k"):
            raise ValueError(f"shard_mode must be 'auto', 'q', or 'k'; got {shard_mode!r}")
        if stream_k not in ("auto", True, False):
            raise ValueError(f"stream_k must be 'auto', True, or False; got {stream_k!r}")
        if use_nufft_psi not in ("auto", True, False):
            raise ValueError(f"use_nufft_psi must be 'auto', True, or False; got {use_nufft_psi!r}")
        self.ctx, self.probes, self.fresh, self.occ_weight = ctx, probes, 0, float(occ_weight)
        self.n_call, self.n_draw, self.t_vg, self.t_calls = 0, 0, 0.0, []
        self.mesh = default_mesh() if mesh is None else mesh
        self.star, self.time_reversal = bool(star), bool(time_reversal)
        self.n_dev = int(np.prod([self.mesh.shape[a] for a in self.mesh.axis_names]))
        self._rep = NamedSharding(self.mesh, PartitionSpec())
        self._by_q = NamedSharding(self.mesh, PartitionSpec(tuple(self.mesh.axis_names)))
        self._shard_mode_req = shard_mode
        self._ibz_req = bool(ibz)
        self._ibz_tol = float(ibz_tol)
        self._use_nufft_psi_req = use_nufft_psi
        self._nufft_w = int(nufft_w)
        self._nufft_sigma = float(nufft_sigma)
        self._stream_k_req = stream_k
        self._orbit_grad = False
        self._rank_budget_bytes = _rank_hbm_budget_bytes(self.mesh)
        self._chunk_bytes = min(en._DEFAULT_CHUNK_BYTES, max(4 << 20, self._rank_budget_bytes // 1024))
        store = ctx.store
        self._nk = int(store.c.shape[0])
        self._nb = int(store.c.shape[1])
        self._ns = int(store.c.shape[2])
        self._ngmax = int(store.c.shape[3])
        self._nk_pad = -(-self._nk // self.n_dev) * self.n_dev
        self._psi_g_bytes = int(store.c.nbytes + store.g.nbytes + store.k.nbytes)
        self._g_bounds = getattr(store, "_g_bounds", None) or og._g_bounds(store.g)
        self._inv_sqrt_n = 1.0 / np.sqrt(ctx.wfn.n_r)
        self._lam_rel = lam_rel
        self._psi_g = None
        self._prog = None
        self._prog_stream = None
        self._use_nufft_psi = False
        self.shard_mode = None
        self._q_key = None

        # IBZ k-point reduction state (verified once per ctx, cached on ctx)
        self._ibz_table = None
        if self._ibz_req:
            cache_attr = (f"_ibz_k_table_trs{int(self.time_reversal)}_L{ctx.nl}"
                          f"_B{self._nb}_occ{ctx.nocc}_tol{self._ibz_tol:.3e}")
            tbl = getattr(ctx, cache_attr, None)
            if tbl is None and not hasattr(ctx, cache_attr):
                tbl = build_ibz_k_table(ctx, time_reversal=self.time_reversal, tol=self._ibz_tol)
                setattr(ctx, cache_attr, tbl)
            self._ibz_table = tbl
        self.ibz_active = self._ibz_table is not None
        self._psi_g_ibz = None
        self._ibz_meta_dev = None
        self._ibz_use_nufft_psi = False
        self._ibz_progs = {}
        self._ibz_q_cache = None
        self._ibz_q_key = None
        self._perm_cache = None
        self._perm_dev_cache = None

        sel = self._select_q()[0]
        self._set_shard_mode(self._choose_shard_mode(len(sel)))

    def _choose_shard_mode(self, n_q):
        if self._shard_mode_req in ("q", "k"):
            return self._shard_mode_req
        if self.n_dev <= 1:
            return "q"
        fits_psi = self._psi_g_bytes <= int(_PSI_G_HBM_FRACTION * self._rank_budget_bytes)
        if not (int(n_q) >= self.n_dev and fits_psi):
            return "k"
        # Intra-node single-process NVLink with heavy k-GEMMs (nk >= P and large psi_g): splitting k-GEMMs
        # across GPUs with zero-copy packed all_gather beats replicating k-GEMMs; multi-process/multi-node
        # fabric or small k-work prefers the 1-collective q-sharded floor.
        if jax.process_count() == 1 and self._nk >= self.n_dev and self._psi_g_bytes >= _K_SHARD_NVLINK_MIN_BYTES:
            return "k"
        return "q"

    def _set_shard_mode(self, mode):
        if mode == self.shard_mode and self._psi_g is not None:
            return
        store = self.ctx.store
        use_nufft = _should_use_nufft_psi(
            self._nk, self._nb, self._ns, self._ngmax, self._g_bounds, self.n_dev, mode,
            self._rank_budget_bytes, use_nufft_psi=self._use_nufft_psi_req,
            nufft_w=self._nufft_w, nufft_sigma=self._nufft_sigma)
        self._use_nufft_psi = use_nufft
        if use_nufft:
            u_all = _prepare_psi_nufft_grids(
                np.asarray(store.c), np.asarray(store.g), self._g_bounds,
                w=self._nufft_w, sigma=self._nufft_sigma)
            dummy_g = np.zeros((self._nk, 1, 3), dtype=np.int32)
            tri = (u_all, dummy_g, np.asarray(store.k))
        else:
            tri = (np.asarray(store.c), np.asarray(store.g), np.asarray(store.k))
        if mode == "q":
            self._psi_g = tuple(device_put_process_local(a, self._rep) for a in tri)
        else:
            kpad = self._nk_pad - self._nk
            self._psi_g = tuple(device_put_process_local(_pad0(a, kpad), self._by_q) for a in tri)
        self.shard_mode = mode
        self._prog = self._build_prog(stream_k=(self._stream_k_req is True))
        self._prog_stream = None

    def _build_prog(self, stream_k=False):
        return compile_value_and_grad(
            self.mesh, self._nk, self._nk_pad, self.ctx.nl, self.ctx.nocc, self._lam_rel, self._inv_sqrt_n,
            g_bounds=self._g_bounds, c_k_first=True, shard_mode=self.shard_mode, stream_k=stream_k,
            use_nufft_psi=self._use_nufft_psi, nb=self._nb, ns=self._ns,
            nufft_w=self._nufft_w, nufft_sigma=self._nufft_sigma, chunk_bytes=self._chunk_bytes)

    def _ensure_ibz_psi(self):
        if self._psi_g_ibz is not None:
            return
        tbl = self._ibz_table
        store = self.ctx.store
        p_idx = tbl.parent_k
        c_p = np.asarray(store.c)[p_idx]
        g_p = np.asarray(store.g)[p_idx]
        k_p = np.asarray(store.k)[p_idx]
        use_nufft = _should_use_nufft_psi(
            tbl.nk_ibz, self._nb, self._ns, self._ngmax, self._g_bounds, self.n_dev, "q",
            self._rank_budget_bytes, use_nufft_psi=self._use_nufft_psi_req,
            nufft_w=self._nufft_w, nufft_sigma=self._nufft_sigma)
        self._ibz_use_nufft_psi = use_nufft
        if use_nufft:
            u_p = _prepare_psi_nufft_grids(c_p, g_p, self._g_bounds, w=self._nufft_w, sigma=self._nufft_sigma)
            dummy_g = np.zeros((tbl.nk_ibz, 1, 3), dtype=np.int32)
            tri = (u_p, dummy_g, k_p)
        else:
            tri = (c_p, g_p, k_p)
        self._psi_g_ibz = tuple(device_put_process_local(a, self._rep) for a in tri)
        self._ibz_meta_dev = tuple(
            device_put_process_local(a, self._rep)
            for a in (tbl.k_to_ibz, tbl.R_k, tbl.tau_k, tbl.k_parent_vec, tbl.is_trs, tbl.D_spin))

    def _get_ibz_prog(self, stream_k, orbit_grad):
        key = (bool(stream_k), bool(orbit_grad), bool(self._ibz_use_nufft_psi))
        prog = self._ibz_progs.get(key)
        if prog is None:
            prog = compile_value_and_grad_ibz(
                self.mesh, self.ctx.nl, self.ctx.nocc, self._lam_rel, self._inv_sqrt_n,
                g_bounds=self._g_bounds, stream_k=stream_k, orbit_grad=orbit_grad,
                use_nufft_psi=self._ibz_use_nufft_psi, nb=self._nb, ns=self._ns,
                nufft_w=self._nufft_w, nufft_sigma=self._nufft_sigma, chunk_bytes=self._chunk_bytes)
            self._ibz_progs[key] = prog
        return prog

    def _select_q(self):
        """Host-side active q selection and mesh padding (shared with SeriesObjective)."""
        p = self.probes
        nq = len(p.qs)
        w = np.ones(nq)
        if self.star:
            star = q_star_weights(np.asarray(self.ctx.qs)[p.qs], self.ctx.wfn.space_group()[0], self.time_reversal)
            w = np.array([np.sum(star == j) if star[j] == j else 0 for j in range(nq)], float)
        sel = np.nonzero(w)[0]
        pad = (-len(sel)) % self.n_dev                                  # weight-0 copies of the first q
        sel_p = np.concatenate([sel, np.repeat(sel[:1], pad)])
        w_p = np.concatenate([w[sel], np.zeros(pad)])
        kq = np.asarray(self.ctx.kq)[np.asarray(p.qs)[sel_p]].astype(np.int32)
        kinv = np.argsort(kq, axis=1).astype(np.int32)
        kpad = self._nk_pad - self._nk
        kq_t = _pad0(np.ascontiguousarray(kq.T), kpad)
        kinv_t = _pad0(np.ascontiguousarray(kinv.T), kpad)
        norm = float(np.asarray(p.norm) @ w), float(np.asarray(p.norm_occ) @ w)
        return sel, sel_p, pad, w, w_p, kq, kinv, kq_t, kinv_t, norm

    def _q_args(self):
        """Device q-arguments on the mesh and the two normalisations for the present ``probes`` (cached)."""
        p = self.probes
        if self._q_key != id(p.c):
            sel, sel_p, _, w, w_p, kq, kinv, kq_t, kinv_t, self._norm = self._select_q()
            mode = self._choose_shard_mode(len(sel))
            self._set_shard_mode(mode)
            c_sel = p.c if np.array_equal(sel_p, np.arange(len(p.qs))) else p.c[jnp.asarray(sel_p)]
            c_kf = jnp.moveaxis(c_sel, 2, 1)                            # (n_q_pad, n_k, P, L, B): no moveaxis per call
            if mode == "q":
                self._q = tuple(device_put_process_local(a, self._by_q) for a in (kq, kinv, c_kf, w_p))
            else:
                self._q = tuple(device_put_process_local(a, self._by_q) for a in (kq, kq_t, kinv_t, c_kf, w_p))
            self.q_used, self.q_weight, self._q_key = np.asarray(p.qs)[sel], w[sel], id(p.c)
            self._ibz_q_key = None                                      # invalidate rotated probe cache
        return self._q, self._norm

    def _ibz_q_args(self):
        """Gauge-rotated q-arguments for IBZ FastObjective (cached per probe set)."""
        self._q_args()
        p = self.probes
        if self._ibz_q_key != id(p.c):
            sel, sel_p, _, _, w_p, kq, kinv, _, _, _ = self._select_q()
            c_sel = p.c if np.array_equal(sel_p, np.arange(len(p.qs))) else p.c[jnp.asarray(sel_p)]
            c_kf = jnp.moveaxis(c_sel, 2, 1)
            kq_d = device_put_process_local(kq, self._by_q)
            kinv_d = device_put_process_local(kinv, self._by_q)
            c_d = device_put_process_local(c_kf, self._by_q)
            w_d = device_put_process_local(w_p, self._by_q)
            c_rot = _rotate_c_to_ibz_gauge(c_d, kq_d, self._ibz_table, self.ctx.nl, self.mesh)
            self._ibz_q_cache = (kq_d, kinv_d, c_rot, w_d)
            self._ibz_q_key = id(p.c)
        return self._ibz_q_cache, self._norm

    def _match_ibz_perms(self, pts_np):
        """Return device (perm_k, inv_perm_k) if ``pts_np`` is orbit-closed under IBZ ops, else None."""
        tbl = self._ibz_table
        if tbl is None:
            return None
        prev = self._perm_cache
        perm_u, ok = match_point_permutations(pts_np, tbl.R_uniq, tbl.tau_uniq, cached_perm=prev)
        if not ok:
            return None
        if prev is perm_u and self._perm_dev_cache is not None:
            return self._perm_dev_cache
        self._perm_cache = perm_u
        perm_k = perm_u[tbl.k_to_uniq]
        inv_perm_k = np.argsort(perm_k, axis=1).astype(np.int32)
        self._perm_dev_cache = (
            device_put_process_local(perm_k, self._rep),
            device_put_process_local(inv_perm_k, self._rep),
        )
        return self._perm_dev_cache

    def _run_ibz(self, pts_d, perms, nv, nx, alpha, m):
        self._ensure_ibz_psi()
        q_ibz, _ = self._ibz_q_args()
        stream_now = _should_stream_k(
            self._ibz_table.nk_ibz, self._ns, m, 16, self._rank_budget_bytes, self._stream_k_req)
        prog = self._get_ibz_prog(stream_now, self._orbit_grad)
        return prog(pts_d, self._psi_g_ibz, self._ibz_meta_dev, perms[0], perms[1],
                    *q_ibz, -(1.0 - alpha) / nv, -alpha / nx)

    def _full_q_args(self):
        return self._q

    def _run(self, pts):
        pts_np = np.asarray(pts, np.float64)
        m = pts_np.shape[0]
        _, (nv, nx) = self._q_args()
        alpha = self.occ_weight
        t0 = time.time()
        pts_d = device_put_process_local(pts_np, self._rep)
        perms = self._match_ibz_perms(pts_np) if self._ibz_table is not None else None
        if perms is not None:
            out = self._run_ibz(pts_d, perms, nv, nx, alpha, m)
        else:
            q = self._full_q_args()
            stream_now = _should_stream_k(
                self._nk, self._ns, m, 16, self._rank_budget_bytes, self._stream_k_req)
            if stream_now and self._stream_k_req != True:
                if self._prog_stream is None:
                    self._prog_stream = self._build_prog(stream_k=True)
                prog = self._prog_stream
            else:
                prog = self._prog
            out = prog(pts_d, self._psi_g, *q, -(1.0 - alpha) / nv, -alpha / nx)
        cv = float(out[0].addressable_data(0))
        cx = float(out[1].addressable_data(0))
        grad = out[2].addressable_data(0)                               # replicated: keep on device 0 (no CPU bounce)
        grad.block_until_ready()
        jv, jx = 1.0 - cv / nv, 1.0 - cx / nx
        self.t_calls.append(time.time() - t0)
        return (1.0 - alpha) * jv + alpha * jx, (jv, jx), grad

    def parts(self, pts):
        return self._run(pts)[1]

    def residual(self, pts):
        return self._run(pts)[0]

    def value_and_grad(self, pts):
        v, _, grad = self._run(pts)
        self.n_call += 1
        self.t_vg += self.t_calls[-1]
        return v, grad
