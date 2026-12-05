"""Value, gradient, and Gauss-Newton Hessian of the Coulomb placement objective ``J``.

For points ``u_mu = rows_mu / lattice`` (crystal, dimensionless), ``mu < N``, and the probe couplings
``c[q, p, k, m, n]`` of ``centroid.refine_probes`` (Eq. 6: ``sum_p c_p c_p^dag`` estimates ``V_q = Z_q^dag v_q Z_q``)
this module computes, per call,

    J   = 1/2 (J_v + J_x)                                                                   (Eq. 5)
    J_v = 1 - sum_qp w_q b^dag (G_q + lambda_q)^-1 b / sum_qp w_q |c|^2                     (Eq. 3 via Eq. 7)
    J_x = 1 - sum_qp w_q [2 Re a^dag b_D - a^dag G_D a] / sum_qp w_q |D c|^2,  a = (G_q + lambda_q)^-1 b   (Eq. 4)
    lambda_q = ridge_rel tr(G_q) / N

and ``dJ/du (N, 3)``, with (spin index ``s`` summed wherever it appears):
  - Exact 1D factored modular-residue phase tables (or native Barnett ES Type-2 3D NUFFT via
    :mod:`centroid.es_nufft` when past the HBM/DMMA crossover or explicitly requested).
  - Exact IBZ k-point symmetry reduction (:func:`build_ibz_k_table`, with Wave 11 compact multiplet
    pre-screen and packed int64 G-vector ``searchsorted``) when wavefunctions and points respect
    crystal symmetry, with automatic exact fallback to full BZ otherwise.
  - Wave 12 roofline closure:
      1. Window deduplication (:func:`_window_plan`): when ``L == O`` (the standard ``nl == nocc`` case)
         or ``L == R``, merges the redundant Gram and its backward adjoint (``bl + bo`` / ``bl + br``),
         eliminating 1/3 of forward/backward Gram HBM, GEMMs, collectives, and IBZ folds.
      2. Hoisted IBZ ``x_full`` (and ``grams_full`` within HBM budget) + single stacked
         ``_fold_gram_bars`` gather/fold pass instead of separate per-window unfolds/folds per ``(q, k)``.
      3. Batched ``_solve_adjoint`` rank-k GEMM (single ``(2M, P) @ (P, M)`` GEMM replacing two full
         ``(M, M)`` GEMMs; zero ``jnp.eye`` or ``conj(chol.T)`` copies; batched triangular solves in
         :func:`gn_hessian`) and transpose-free native ``(B, ns*M)`` Gram builds and pullbacks.
  - Strict 1-slot device caches shared with :mod:`centroid.refine_probes` and :func:`gn_hessian`
    (zero per-call D2H/H2D bounce), byte-driven ``stream_k`` fallback for large ``M``, ``q`` and
    ``k+q`` mesh sharding, and rank-ordered reductions via ``common.collectives.ordered_psum`` /
    ``ordered_psum_scatter``.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import io_callback
from jax.sharding import NamedSharding, PartitionSpec

try:
    from jax.experimental.layout import Layout as _Layout, with_layout_constraint as _with_layout_constraint
except ImportError:
    _Layout = None
    _with_layout_constraint = None

from common.collectives import device_put_process_local, ordered_psum, ordered_psum_scatter
from . import es_nufft as _en

RIDGE_REL = 1e-9    # lambda_q = RIDGE_REL tr(G_q) / N

_PSI_G_HBM_FRACTION = 0.15
_GRAM_HBM_FRACTION = 0.25
_X_HOIST_HBM_FRACTION = 0.20
_STEP1_NUFFT_HBM_FRACTION = 0.20
_GN_GRAM4_HBM_FRACTION = 0.15
_K_SHARD_NVLINK_MIN_BYTES = 64 << 20
_G_PACK_OFF = np.int64(1 << 20)
_UPPER_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


class RefineProblem(NamedTuple):
    """Everything the objective needs besides the points (shapes: ``n_k`` k, ``n_q`` q, ``P`` probes per q).

    read_psi_G : host ``k -> (n_band, n_s, n_G) complex128``, pad slots 0, band axis = hull of the two windows,
        normalised to ``sum_G |c|^2 = 1``; called behind ``io_callback`` once per k per problem.
    miller (n_k, n_G, 3) int32 signed Miller indices;  live (n_k, n_G) bool.
    kpts (n_k, 3) float64 crystal: the exact grid nodes;  kq (n_q, n_k) int32 index of ``k + q``.
    couplings : (n_q, P, n_k, L, B) complex128 (Eq. 6), numpy or a jax array on the mesh; None for a problem used
        only by ``refine_probes.project_probes``.
    q_weight (n_q,) float64 star multiplicities (ones on the full grid).
    left, right : half-open band windows ``[lo, hi)`` on the band axis of ``read_psi_G``; ``L``, ``B`` their sizes.
    n_occ : right bands with index ``< n_occ`` are occupied (the projector ``D`` of ``J_x``).
    ridge_rel : ``lambda_q = ridge_rel tr(G_q) / N`` (``RIDGE_REL``).
    sym_group : optional ``(R, Rinv, tau, avec)`` for verified IBZ k-point reduction (``u' = Rinv u + tau``,
        ``R = Rinv^-1``, ``avec (3, 3)`` bohr).
    energies : optional ``(n_k, n_band) float64`` band eigenvalues (Ry) for multiplet subslabs & fast IBZ pre-screen.
    """
    read_psi_G: Callable[[int], np.ndarray]
    miller: np.ndarray
    live: np.ndarray
    kpts: np.ndarray
    kq: np.ndarray
    couplings: object
    q_weight: np.ndarray
    left: tuple
    right: tuple
    n_occ: int
    ridge_rel: float = RIDGE_REL
    sym_group: tuple | None = None
    energies: np.ndarray | None = None


class RefineValue(NamedTuple):
    """``value`` J (Eq. 5), ``j_v`` (Eq. 3), ``j_x`` (Eq. 4): floats, dimensionless; ``grad (N, 3) float64`` dJ/du
    (crystal), the same on every rank."""
    value: float
    j_v: float
    j_x: float
    grad: np.ndarray


class _WindowPlan(NamedTuple):
    """Deduplicated window layout for ``(L, R, O)`` merging identical windows (e.g. ``L == O`` when ``nl == nocc``)."""
    left: tuple[int, int]
    right: tuple[int, int]
    occ: tuple[int, int]
    no: int                                     # occupied bands inside right window: o1 - r0
    n_u: int                                    # number of unique non-empty windows in {1, 2, 3}
    idx_l: int                                  # slot of L in 0..n_u-1 (always 0)
    idx_r: int                                  # slot of R in 0..n_u-1
    idx_o: int                                  # slot of O in 0..n_u-1, or -1 if no == 0
    segs: tuple                                 # ((lo, hi, active_slots), ...)


def _window_plan(left, right, n_occ) -> _WindowPlan:
    """Disjoint band segments and deduplicated Gram slots for ``(left, right, n_occ)``.

    When ``L == O`` (standard ``nl == nocc``), ``idx_l == idx_o == 0`` and ``n_u == 2``, merging
    ``A^L == A^O`` forward and ``bl + bo`` backward (eliminating 1/3 of Gram HBM, GEMMs, and folds).
    Similarly when ``L == R`` (``idx_l == idx_r == 0``) or ``L == R == O`` (``n_u == 1``).
    """
    (l0, l1), (r0, r1) = (int(a) for a in left), (int(a) for a in right)
    o1 = min(max(int(n_occ), r0), r1)
    no = o1 - r0
    w_l, w_r, w_o = (l0, l1), (r0, r1), (r0, o1)
    uniq = [w_l]
    idx_l = 0
    if w_r == w_l:
        idx_r = 0
    else:
        idx_r = len(uniq)
        uniq.append(w_r)
    if no == 0:
        idx_o = -1
    elif w_o == w_l:
        idx_o = 0
    elif w_o == w_r:
        idx_o = idx_r
    else:
        idx_o = len(uniq)
        uniq.append(w_o)
    edges = sorted({l0, l1, r0, r1, o1})
    segs = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > lo:
            slots = tuple(s for s, (w0, w1) in enumerate(uniq) if w0 <= lo and hi <= w1)
            if slots:
                segs.append((lo, hi, slots))
    return _WindowPlan(w_l, w_r, w_o, no, len(uniq), idx_l, idx_r, idx_o, tuple(segs))


def _pin_rm(y):
    """Pin 2D row-major layout so cuBLAS selects identical GEMM kernels across 1-dev and multi-dev."""
    if _with_layout_constraint is not None:
        return _with_layout_constraint(y, _Layout((0, 1)))
    return y


def _rank_hbm_budget_bytes(mesh) -> int:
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


# ── Exact IBZ k-point symmetry table (with Wave 11 Fix #5 compact multiplet pre-screen) ─────────────────────────────
def _spinor_su2_from_rot(r_inv_frac, avec):
    """Proper SU(2) spin-1/2 rotation matrix ``D^(1/2)(R_+)`` for active real-space op ``u' = R_inv u``."""
    at = np.asarray(avec, float).T
    r_act = at @ np.asarray(r_inv_frac, float) @ np.linalg.inv(at)
    det = float(np.linalg.det(r_act))
    r_prop = r_act * (1.0 if det >= 0.0 else -1.0)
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
    return np.array([[qw - 1j * qz, -qy - 1j * qx], [qy - 1j * qx, qw + 1j * qz]], dtype=np.complex128)


def _pack_g_int64(g_arr):
    """Pack integer 3D G-vectors ``(ng, 3)`` into signed int64 keys (valid for ``|g_a| < 2^20``)."""
    g = np.asarray(g_arr, dtype=np.int64)
    return (((g[:, 0] + _G_PACK_OFF) << np.int64(42))
            | ((g[:, 1] + _G_PACK_OFF) << np.int64(21))
            | (g[:, 2] + _G_PACK_OFF))


@dataclass
class IBZKTable:
    """Verified exact IBZ k-point reduction table with block-diagonal multiplet gauge blocks (no dense ``(nk, B, B)``)."""
    nk: int
    nk_ibz: int
    nb: int
    parent_k: np.ndarray        # (nk_ibz,) int32
    k_to_ibz: np.ndarray        # (nk,) int32
    R_k: np.ndarray             # (nk, 3, 3) float64
    tau_k: np.ndarray           # (nk, 3) float64
    is_trs: np.ndarray          # (nk,) bool
    D_spin: np.ndarray          # (nk, ns, ns) complex128
    u_blocks: list              # length nk: None (identity) or list[(b0, b1, (d, d) complex128)]
    R_uniq: np.ndarray          # (n_uniq, 3, 3) float64
    tau_uniq: np.ndarray        # (n_uniq, 3) float64
    k_to_uniq: np.ndarray       # (nk,) int32
    k_parent_vec: np.ndarray    # (nk, 3) float64

    @property
    def U_band(self) -> np.ndarray:
        out = np.zeros((self.nk, self.nb, self.nb), dtype=np.complex128)
        eye = np.eye(self.nb, dtype=np.complex128)
        for ik, blks in enumerate(self.u_blocks):
            if blks is None:
                out[ik] = eye
            else:
                out[ik] = eye
                for b0, b1, u_blk in blks:
                    out[ik, b0:b1, b0:b1] = u_blk
        return out


def _multiplet_subslabs(el_row, slabs, degen_tol: float = 1e-3):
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


def _check_slab_unitary_match(c_child, c_tilde, slabs, tol: float):
    """Check ``c_child = U @ c_tilde`` with block-diagonal unitary ``U`` on ``slabs``; returns block list or ``None``."""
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


def build_ibz_k_table(problem: RefineProblem, *, time_reversal: bool = False, tol: float = 1e-10,
                      psi_array=None) -> IBZKTable | None:
    """Build and rigorously verify the IBZ k-point reduction table from ``problem``.

    Verifies every candidate ``(k_child -> k_parent, R_s, tau_s, is_trs)`` against actual plane-wave
    coefficients across every disjoint band slab of ``(left, right, n_occ)`` (refined into degenerate
    energy multiplets when ``problem.energies`` is provided).  Implements Wave 11 Fix #5 compact
    pre-screen (2-8 bands first before touching all ``n_band`` bands) and packed int64 G-vector
    ``searchsorted``.  Returns ``IBZKTable`` if ``nk_ibz < nk``, else ``None``.
    """
    if problem.sym_group is None:
        return None
    R_all, Rinv_all, tau_all, avec = problem.sym_group
    R_all = np.asarray(R_all, dtype=np.int64)
    Rinv_all = np.asarray(Rinv_all, dtype=np.int64)
    tau_all = np.asarray(tau_all, dtype=np.float64)
    avec = np.asarray(avec, dtype=np.float64)
    n_sym = len(R_all)
    if n_sym <= 1:
        return None

    miller = np.asarray(problem.miller, dtype=np.int64)
    live = np.asarray(problem.live, dtype=bool)
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    nk = len(kpts)
    if nk <= 1:
        return None

    if psi_array is not None:
        nb, ns, ngmax = (int(x) for x in psi_array.shape[1:])
    else:
        nb, ns, ngmax = (int(x) for x in np.shape(problem.read_psi_G(0)))
    if nb == 0:
        return None

    plan = _window_plan(problem.left, problem.right, problem.n_occ)
    slabs = [(lo, hi) for lo, hi, _ in plan.segs]
    el_arr = None
    if problem.energies is not None:
        el_tmp = np.asarray(problem.energies, dtype=np.float64)
        if el_tmp.shape[0] >= nk and el_tmp.shape[1] >= nb:
            el_arr = el_tmp

    # Wave 11 Fix #5: compact multiplet pre-screen blocks (2-8 bands) before touching all nb bands.
    subslabs_all, pre_slabs_all = [], []
    vbm_band = min(int(problem.n_occ), nb) - 1 if int(problem.n_occ) > 0 else -1
    for ik in range(nk):
        ss = _multiplet_subslabs(el_arr[ik, :nb], slabs) if el_arr is not None else list(slabs)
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

    c_pre = None
    band_to_pre = None
    c_all_cache: dict[int, np.ndarray] = {}
    c_all_full = None

    if psi_array is not None and 0 < pre_band_idx.size < nb:
        if isinstance(psi_array, jax.Array):
            c_pre = np.asarray(psi_array[:, jnp.asarray(pre_band_idx)], dtype=np.complex128)
        else:
            c_pre = np.asarray(psi_array[:, pre_band_idx], dtype=np.complex128)
        band_to_pre = {int(b): i for i, b in enumerate(pre_band_idx)}

    def _get_full_k(ik_idx: int) -> np.ndarray:
        nonlocal c_all_full
        if psi_array is not None:
            if c_all_full is None:
                c_all_full = np.asarray(psi_array, dtype=np.complex128)
            return c_all_full[ik_idx]
        arr = c_all_cache.get(ik_idx)
        if arr is None:
            arr = np.asarray(problem.read_psi_G(ik_idx), dtype=np.complex128)
            c_all_cache[ik_idx] = arr
        return arr

    # Active G-vectors and sorted packed-int64 lookup tables per k
    live_idx = [np.flatnonzero(live[ik]) for ik in range(nk)]
    g_active = [miller[ik, live_idx[ik]] for ik in range(nk)]
    max_g = max((int(np.max(np.abs(g))) for g in g_active if g.size > 0), default=0)
    use_packed = max_g < (1 << 19)
    g_sorted_tables = []
    for ik in range(nk):
        g_k = g_active[ik]
        if use_packed and g_k.shape[0] > 0:
            keys = _pack_g_int64(g_k)
            order = np.argsort(keys, kind="stable")
            g_sorted_tables.append((keys[order], order))
        else:
            g_sorted_tables.append({(int(v[0]), int(v[1]), int(v[2])): j for j, v in enumerate(g_k)})

    def _get_sub_bands(ik_idx: int, b0: int, b1: int) -> np.ndarray:
        idx_g = live_idx[ik_idx]
        if c_pre is not None and c_all_full is None:
            pos = [band_to_pre[b] for b in range(b0, b1)]
            return c_pre[ik_idx, pos][:, :, idx_g]
        return _get_full_k(ik_idx)[b0:b1][:, :, idx_g]

    t_mat = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.complex128)
    eye_s = np.eye(ns, dtype=np.complex128)
    su2_cache: dict[int, np.ndarray] = {}

    def _spin_candidates(s_idx: int, trs_flag: bool):
        if ns == 1:
            return [eye_s]
        if s_idx not in su2_cache:
            su2_cache[s_idx] = _spinor_su2_from_rot(Rinv_all[s_idx], avec)
        d_su2 = su2_cache[s_idx]
        if not trs_flag:
            return [d_su2, np.conj(d_su2.T), eye_s]
        return [t_mat @ d_su2, t_mat @ np.conj(d_su2.T), t_mat, eye_s]

    parent_k: list[int] = []
    k_to_ibz = -np.ones(nk, dtype=np.int32)
    R_k = np.zeros((nk, 3, 3), dtype=np.float64)
    tau_k = np.zeros((nk, 3), dtype=np.float64)
    is_trs = np.zeros(nk, dtype=bool)
    D_spin = np.zeros((nk, ns, ns), dtype=np.complex128)
    u_blocks: list = [None] * nk
    op_key_list: list[int] = []
    k_to_uniq = np.zeros(nk, dtype=np.int32)
    op_key_to_uniq: dict[int, int] = {}

    def _register_op(s_idx: int) -> int:
        if s_idx not in op_key_to_uniq:
            op_key_to_uniq[s_idx] = len(op_key_list)
            op_key_list.append(s_idx)
        return op_key_to_uniq[s_idx]

    id_op = -1
    for s_idx in range(n_sym):
        if np.allclose(R_all[s_idx], np.eye(3), atol=1e-12) and np.allclose(tau_all[s_idx] % 1.0, 0.0, atol=1e-12):
            id_op = s_idx
            break

    trs_modes = (False, True) if time_reversal else (False,)

    for ik in range(nk):
        matched = False
        kc = kpts[ik]
        ng_c = len(live_idx[ik])
        g_tbl_c = g_sorted_tables[ik]
        subslabs_c = subslabs_all[ik]
        pre_slabs_c = pre_slabs_all[ik]

        for p_slot, p_ik in enumerate(parent_k):
            if el_arr is not None:
                if float(np.max(np.abs(el_arr[ik, :nb] - el_arr[p_ik, :nb]))) > max(1e-4, 100.0 * tol):
                    continue
            k0 = kpts[p_ik]
            g0_vec = g_active[p_ik]
            ng_0 = len(g0_vec)

            for trs_flag in trs_modes:
                sign = -1.0 if trs_flag else 1.0
                k_imgs = sign * np.einsum("i,sij->sj", k0, R_all.astype(np.float64))
                dk = kc[None, :] - k_imgs
                errs = np.abs(dk - np.rint(dk)).max(axis=1)
                cand_ops = np.flatnonzero(errs < 1e-6)
                if cand_ops.size == 0:
                    continue

                for s_idx in cand_ops:
                    Rs = R_all[s_idx]
                    taus = tau_all[s_idx]
                    gs_shift = np.rint(kc - sign * (k0 @ Rs.astype(np.float64))).astype(np.int64)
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
                        c0_full = _get_full_k(p_ik)[:, :, live_idx[p_ik]]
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
                    if pre_slabs_c:
                        for b0, b1 in pre_slabs_c:
                            c0_sub = _get_sub_bands(p_ik, b0, b1)
                            if miss is not None and float(np.max(np.abs(c0_sub[:, :, miss]))) > tol:
                                passing_d = []
                                break
                            c_m_sub = _map_bands(c0_sub)
                            cc_sub = _get_sub_bands(ik, b0, b1)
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

                    c0 = _get_full_k(p_ik)[:, :, live_idx[p_ik]]
                    if miss is not None and float(np.max(np.abs(c0[:, :, miss]))) > tol:
                        continue
                    c_c = _get_full_k(ik)[:, :, live_idx[ik]]
                    c_mapped = _map_bands(c0)

                    for d_cand in passing_d:
                        c_tilde = c_mapped if ns == 1 else np.einsum("ab,mbg->mag", d_cand, c_mapped)
                        blks = _check_slab_unitary_match(c_c, c_tilde, subslabs_c, tol)
                        if blks is not None:
                            k_to_ibz[ik] = p_slot
                            R_k[ik] = Rs.astype(np.float64)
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
    return IBZKTable(
        nk=nk, nk_ibz=nk_ibz, nb=nb, parent_k=parent_arr, k_to_ibz=k_to_ibz,
        R_k=R_k, tau_k=tau_k, is_trs=is_trs, D_spin=D_spin, u_blocks=u_blocks,
        R_uniq=R_uniq, tau_uniq=tau_uniq, k_to_uniq=k_to_uniq,
        k_parent_vec=kpts[parent_arr[k_to_ibz]],
    )


def match_point_permutations(pts, R_uniq, tau_uniq, tol: float = 1e-7, cached_perm=None):
    """Find permutation ``pi_s(mu)`` with ``R_s (u_mu - tau_s) == u_{pi_s(mu)} mod 1`` for every unique op."""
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
        if not np.all(np.isfinite(dist)) or len(np.unique(idx)) != m:
            return None, False
        perm[s] = idx.astype(np.int32)
    return perm, True


def _pack_u_blocks_sparse(u_blocks, nk: int, left: tuple[int, int], right: tuple[int, int]):
    """Pack block-diagonal ``u_blocks`` into compact ``(nk, window, w_max)`` arrays for O(nk * B * w_max) rotation."""
    (l0, l1), (r0, r1) = left, right
    nl, nb_r = l1 - l0, r1 - r0
    w_l, w_r = 1, 1
    for blks in u_blocks:
        if blks is None:
            continue
        for b0, b1, _ in blks:
            d = b1 - b0
            if l0 <= b0 and b1 <= l1:
                w_l = max(w_l, d)
            if r0 <= b0 and b1 <= r1:
                w_r = max(w_r, d)
    if max(w_l, w_r) > 64:
        return None

    u_left_h = np.zeros((nk, nl, w_l), dtype=np.complex128)
    u_col_l = np.zeros((nk, nl, w_l), dtype=np.int32)
    u_right = np.zeros((nk, nb_r, w_r), dtype=np.complex128)
    u_col_r = np.zeros((nk, nb_r, w_r), dtype=np.int32)
    for ik, blks in enumerate(u_blocks):
        if blks is None:
            u_left_h[ik, :, 0] = 1.0
            u_col_l[ik, :, 0] = np.arange(nl, dtype=np.int32)
            u_right[ik, :, 0] = 1.0
            u_col_r[ik, :, 0] = np.arange(nb_r, dtype=np.int32)
            continue
        for b0, b1, u_blk in blks:
            d = b1 - b0
            if l0 <= b0 and b1 <= l1:
                s0, s1 = b0 - l0, b1 - l0
                u_left_h[ik, s0:s1, :d] = np.conj(u_blk.T)
                u_col_l[ik, s0:s1, :d] = np.arange(s0, s1, dtype=np.int32)[None, :]
            if r0 <= b0 and b1 <= r1:
                s0, s1 = b0 - r0, b1 - r0
                u_right[ik, s0:s1, :d] = u_blk.T
                u_col_r[ik, s0:s1, :d] = np.arange(s0, s1, dtype=np.int32)[None, :]
    return u_left_h, u_col_l, u_right, u_col_r


def _rotate_c_to_ibz_gauge(c_kf_sh, kq_sh, tbl: IBZKTable, left: tuple[int, int], right: tuple[int, int], mesh):
    """Absorb block-diagonal band gauge ``U^{(k)}`` into sharded ``c_kf (nq_pad, nk, B, L, P)`` on device."""
    axes = tuple(mesh.axis_names)
    rep_spec, by_q_spec = PartitionSpec(), PartitionSpec(axes)
    rep_sh = NamedSharding(mesh, rep_spec)
    (l0, l1), (r0, r1) = left, right
    nl, nb_r = l1 - l0, r1 - r0

    packed = _pack_u_blocks_sparse(tbl.u_blocks, tbl.nk, left, right)
    if packed is not None:
        ul_np, cl_np, ur_np, cr_np = packed
        w_l, w_r = int(ul_np.shape[2]), int(ur_np.shape[2])
        ul_d, cl_d, ur_d, cr_d = (device_put_process_local(a, rep_sh) for a in packed)

        def body_sparse(c_loc, kq_loc, u_lh, u_cl, u_r, u_cr):
            nk_i = c_loc.shape[1]
            k_idx = jnp.arange(nk_i, dtype=jnp.int32)[:, None, None]

            def one_q(a):
                cq, kq_q = a                                                # (nk, B, L, P)
                if w_l == 1:
                    tmp = cq * u_lh[:, None, :, 0, None]                    # zero-transpose phase multiply
                else:
                    c_g = jnp.transpose(cq, (0, 2, 1, 3))[k_idx, u_cl]      # (nk, L, w_l, B, P)
                    tmp = jnp.einsum("kxj,kxjnp->knxp", u_lh, c_g)          # (nk, B, L, P)
                if w_r == 1:
                    return tmp * u_r[kq_q][:, :, 0, None, None]             # zero-transpose phase multiply
                t_g = tmp[k_idx, u_cr[kq_q]]                                # (nk, B, w_r, L, P)
                return jnp.einsum("kzjxp,kzj->kzxp", t_g, u_r[kq_q])        # (nk, B, L, P)

            return lax.map(one_q, (c_loc, kq_loc))

        return jax.jit(shard_map(
            body_sparse, mesh=mesh,
            in_specs=(by_q_spec, by_q_spec, rep_spec, rep_spec, rep_spec, rep_spec),
            out_specs=by_q_spec, check_vma=False,
        ))(c_kf_sh, kq_sh, ul_d, cl_d, ur_d, cr_d)

    u_band = tbl.U_band
    ul_d = device_put_process_local(np.ascontiguousarray(np.conj(u_band[:, l0:l1, l0:l1])), rep_sh)
    ur_d = device_put_process_local(np.ascontiguousarray(u_band[:, r0:r1, r0:r1]), rep_sh)

    def body_dense(c_loc, kq_loc, u_l, u_r):
        def one_q(a):
            cq, kq_q = a                                                    # (nk, B, L, P)
            npr = cq.shape[3]

            def one_k(ka):
                ck, ul_k, ur_k = ka                                         # (B, L, P), (L, L), (B, B)
                t_r = _pin_rm(ur_k.T @ ck.reshape(nb_r, nl * npr)).reshape(nb_r, nl, npr)
                return jnp.einsum("zlp,lx->zxp", t_r, ul_k)

            return lax.map(one_k, (cq, u_l, u_r[kq_q]))

        return lax.map(one_q, (c_loc, kq_loc))

    return jax.jit(shard_map(
        body_dense, mesh=mesh,
        in_specs=(by_q_spec, by_q_spec, rep_spec, rep_spec),
        out_specs=by_q_spec, check_vma=False,
    ))(c_kf_sh, kq_sh, ul_d, ur_d)


# ── Transpose-free band Grams, pair contractions, and stacked IBZ unfold/fold primitives ────────────────────────────
def _gram_seg(x_mat, lo: int, hi: int):
    """``F[:, lo:hi] F[:, lo:hi]^H`` directly from native ``x_mat (B, ns*M)`` with ZERO ``(B, ns, M)`` transpose."""
    a = x_mat[lo:hi]
    return jnp.conj(_pin_rm(jnp.conj(a).T @ a))


def _gram_windows_stack(x_k, plan: _WindowPlan):
    """Deduplicated Gram stack ``(n_u, ns*M, ns*M)`` directly from ``x_k (B, ns, M)`` (zero layout transposes)."""
    nb, ns, m = x_k.shape
    nsm = ns * m
    x_mat = x_k.reshape(nb, nsm)
    out = [None] * plan.n_u
    for lo, hi, slots in plan.segs:
        s = _gram_seg(x_mat, lo, hi)
        for slot in slots:
            out[slot] = s if out[slot] is None else (out[slot] + s)
    z = jnp.zeros((nsm, nsm), x_k.dtype)
    return jnp.stack([z if o is None else o for o in out], axis=0)


def _gram_l_only(x_k, plan: _WindowPlan):
    """``A^L (ns*M, ns*M)`` of one k (used by ``stream_k=True``)."""
    nb, ns, m = x_k.shape
    return _gram_seg(x_k.reshape(nb, ns * m), plan.left[0], plan.left[1])


def _gram_ro_only(x_k, plan: _WindowPlan):
    """Stacked ``(2, ns*M, ns*M)`` ``[A^R, A^O]`` of one k from disjoint ``[r0, o1)`` and ``[o1, r1)`` slabs."""
    nb, ns, m = x_k.shape
    nsm = ns * m
    x_mat = x_k.reshape(nb, nsm)
    r0, r1 = plan.right
    o1 = plan.occ[1]
    go = _gram_seg(x_mat, r0, o1) if o1 > r0 else jnp.zeros((nsm, nsm), x_k.dtype)
    gr = (go + _gram_seg(x_mat, o1, r1)) if r1 > o1 else go
    return jnp.stack([gr, go], axis=0)


def _pair(a, b, ns: int, m: int):
    """``pair(a, b)[mu, nu] = sum_ss' conj(a[s mu, s' nu]) b[s mu, s' nu]`` -> ``(M, M)``."""
    return jnp.sum((jnp.conj(a) * b).reshape(ns, m, ns, m), axis=(0, 2))


def _pair_both(g_l, g_ro, ns: int, m: int):
    """Fused ``(pair(g_l, g_ro[0]), pair(g_l, g_ro[1])) -> (2, M, M)`` reading ``g_l`` once."""
    cgl = jnp.conj(g_l.reshape(ns, m, ns, m))
    return jnp.sum(cgl[None] * g_ro.reshape(2, ns, m, ns, m), axis=(1, 3))


def _pair_from_stack(g_l, g_kp, plan: _WindowPlan, ns: int, m: int):
    """Compute ``(G_q_k, G_D_k)`` packed as ``(2, M, M)`` from deduplicated ``g_kp (n_u, nsm, nsm)`` with zero copy."""
    ir, io = plan.idx_r, plan.idx_o
    if io < 0:
        gq = _pair(g_l, g_kp[ir], ns, m)
        return jnp.stack([gq, jnp.zeros_like(gq)], axis=0)
    if ir == io:
        gq = _pair(g_l, g_kp[ir], ns, m)
        return jnp.stack([gq, gq], axis=0)
    if ir == 1 and io == 2:
        return _pair_both(g_l, g_kp[1:3], ns, m)
    if ir == 1 and io == 0:
        p2 = _pair_both(g_l, g_kp, ns, m)
        return jnp.stack([p2[1], p2[0]], axis=0)
    return _pair_both(g_l, g_kp, ns, m)


def _ibz_phases(u, R_k, tau_k, k_parent_vec, is_trs, perm_k):
    """Exact Bloch wrap phases ``phi_{k, mu} = exp(+- 2 pi i k_0 . L_{k, mu}) -> (nk, M)`` complex128."""
    v = jnp.einsum("kmi,kji->kmj", u[None, :, :] - tau_k[:, None, :], R_k)
    l_wrap = jnp.rint(v - u[perm_k])
    sign = jnp.where(is_trs, -1.0, 1.0)
    dots = jnp.einsum("kmi,ki->km", l_wrap, k_parent_vec)
    return jnp.exp((2j * jnp.pi) * (sign[:, None] * dots))


def _spinor_perm_idx(perm, ns: int, m: int):
    """Combined 1D index ``s * m + perm[mu]`` of length ``ns * m`` for 1-pass 2D Gram gather."""
    if ns == 1:
        return perm
    if ns == 2:
        return jnp.concatenate([perm, perm + m])
    return (jnp.arange(ns, dtype=perm.dtype)[:, None] * m + perm[None, :]).reshape(-1)


def _spinor_matvec_2x2(x, d_mat):
    """Explicit 2x2 spinor rotation ``sum_b d_mat[a, b] x[..., b, :]``."""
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
    return jnp.stack((jnp.stack((r00, r01), axis=-2), jnp.stack((r10, r11), axis=-2)), axis=-4)


def _unfold_gram_stack(g_par, perm, phase, d_spin, is_trs, ns: int, m: int):
    """Unfold stacked ``(n_w, ns*M, ns*M)`` Grams from parent to child in ONE gather + spinor + phase pass."""
    nw = g_par.shape[0]
    idx = _spinor_perm_idx(perm, ns, m)
    a = g_par[:, idx[:, None], idx[None, :]].reshape(nw, ns, m, ns, m)
    a = jnp.where(is_trs, jnp.conj(a), a)
    if ns == 2:
        a = _spinor_sandwich_2x2(a, d_spin, jnp.conj(d_spin))
    elif ns > 2:
        a = jnp.einsum("ab,wbmcn,dc->wamdn", d_spin, a, jnp.conj(d_spin))
    a = a * (phase[None, None, :, None, None] * jnp.conj(phase)[None, None, None, None, :])
    return a.reshape(nw, ns * m, ns * m)


def _fold_gram_bars(bars, inv_perm, phase, d_spin, is_trs, ns: int, m: int):
    """Exact stacked adjoint of ``_unfold_gram_stack``: ``(n_u, ns, M, ns, M) -> (n_u, ns, M, ns, M)`` in ONE pass."""
    nu = bars.shape[0]
    t = bars * (jnp.conj(phase)[None, None, :, None, None] * phase[None, None, None, None, :])
    if ns == 2:
        t = _spinor_sandwich_2x2(t, jnp.conj(d_spin.T), d_spin.T)
    elif ns > 2:
        t = jnp.einsum("ab,wamdn,dc->wbmcn", jnp.conj(d_spin), t, d_spin)
    inv_idx = _spinor_perm_idx(inv_perm, ns, m)
    t = t.reshape(nu, ns * m, ns * m)[:, inv_idx[:, None], inv_idx[None, :]].reshape(nu, ns, m, ns, m)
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


# ── Exact 1D modular-residue phase tables & Step 1 wavefunction evaluation / pullback ─────────────────────────────
def _g_bounds_from_miller(miller, live) -> tuple[int, int, int]:
    """Static integer axis bounds ``(hx, hy, hz) = max |miller|`` over live G-vectors."""
    safe = np.where(np.asarray(live, bool)[..., None], np.asarray(miller, np.int64), 0)
    if safe.size == 0:
        return (0, 0, 0)
    return tuple(int(x) for x in np.abs(safe).reshape(-1, 3).max(axis=0))


def _phase_tables_1d(rows, lattice, g_bounds: tuple[int, int, int]):
    """Exact modular-residue 1D tables ``exp(2 pi i ((g * rows_a) mod M_a) / M_a)``: 3 arrays ``(2*h_a + 1, M)``."""
    r64 = rows.astype(jnp.int64)
    m64 = lattice.astype(jnp.int64)
    out = []
    for a, h in enumerate(g_bounds):
        g_ax = jnp.arange(-h, h + 1, dtype=jnp.int64)[:, None]
        res = jnp.mod(g_ax * r64[None, :, a], m64[a]).astype(jnp.float64) / m64[a].astype(jnp.float64)
        out.append(jnp.exp((2j * jnp.pi) * res))
    return tuple(out)


def _phases_from_tables(miller_k, live_k, ek_k, tables, g_bounds: tuple[int, int, int]):
    """Assemble ``exp(2 pi i (k + G) . u)`` from 1D tables with exact zero on pad slots -> ``(n_G, M)``."""
    ex, ey, ez = tables
    hx, hy, hz = g_bounds
    ph = ex[miller_k[:, 0] + hx] * ey[miller_k[:, 1] + hy] * ez[miller_k[:, 2] + hz] * ek_k[None, :]
    return jnp.where(live_k[:, None], ph, 0.0)


def _eval_psi_all(psi_pack, rows, lattice, g_bounds: tuple[int, int, int]):
    """Evaluate psi at ``u = rows / lattice`` for all k using 1D exact modular-residue phase tables."""
    psi_c, miller, live, kpts = psi_pack
    u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
    tables = _phase_tables_1d(rows, lattice, g_bounds)
    ek = jnp.exp((2j * jnp.pi) * (kpts @ u.T))
    m = rows.shape[0]

    def one_k(a):
        cg, gk, lv, ek_k = a
        ph = _phases_from_tables(gk, lv, ek_k, tables, g_bounds)
        y = _pin_rm(cg.reshape(-1, cg.shape[-1]) @ ph)
        return y.reshape(cg.shape[:2] + (m,))

    return lax.map(one_k, (psi_c, miller, live, ek)), tables, ek


def _eval_psi_nufft_all(u_psi, kpts, u, nb: int, ns: int, nufft_w: int, nufft_beta: float, chunk_bytes: int):
    """Evaluate psi at ``u (M, 3)`` for all k with hoisted 1D ES stencil tables and Bloch phases."""
    m = u.shape[0]
    weights = _en.prepare_eval_weights(u, u_psi.shape[1:4], w=nufft_w, beta=nufft_beta, need_grad=True)
    ek = jnp.exp((2j * jnp.pi) * (kpts @ u.T))

    def one_k(a):
        u_k, kvec, ek_k = a
        y = _en.eval_bloch_nufft(
            u_k, kvec, u, scale=1.0, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes,
            weights=weights, ek=ek_k)
        return y.reshape(nb, ns, m)

    return lax.map(one_k, (u_psi, kpts, ek)), weights, ek


def _prepare_psi_nufft_grids(c_arr, miller_arr, live_arr, bounds, w: int = 8, sigma: float = 2.0):
    """One-time Half A setup: build oversampled ES NUFFT grids ``(nk, N1, N2, N3, B*ns)``."""
    nk, nb, ns, ng = c_arr.shape
    beta = _en.default_beta(w, sigma)
    grids = []
    for ik in range(nk):
        c_live = np.where(live_arr[ik][None, None, :], c_arr[ik], 0.0).reshape(nb * ns, ng)
        g_live = np.where(live_arr[ik][:, None], miller_arr[ik], 0)
        u_k = _en.prepare_sparse(c_live, g_live, bounds, w=w, sigma=sigma, beta=beta)
        grids.append(np.asarray(u_k))
    return np.stack(grids, axis=0)


def _pull_psi_one(psi_k, miller_k, kvec, ph, bar):
    """``grad[mu, j] = Re sum_ns conj(bar[n, s, mu]) dX[n, s, mu] / du_mu_j`` of one k -> ``(M, 3)``."""
    gk = miller_k.astype(jnp.float64) + kvec[None, :]
    nb, ns, ng = psi_k.shape
    w = _pin_rm(psi_k.reshape(nb * ns, ng).T @ jnp.conj(bar.reshape(nb * ns, -1)))
    return -2.0 * jnp.pi * (jnp.imag(ph * w).T @ gk)


# ── Unified core forward, batched solve-adjoint, W-factored b-adjoint, and Gram-adjoint pullback ──────────────────
def _get_x_slice(x_src, k_idx, lo: int, hi: int, ibz_x):
    if ibz_x is None:
        return x_src[k_idx, lo:hi]
    k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
    return _unfold_x_one(
        x_src[k_to_ibz[k_idx], lo:hi], perm_k[k_idx], phase_k[k_idx], d_spin_k[k_idx], is_trs_k[k_idx])


def _get_gram_l(x_src, g_src, km, plan: _WindowPlan, ns: int, m: int, stream_k: bool, ibz_x, ibz_g):
    if stream_k:
        if ibz_x is None:
            return _gram_l_only(x_src[km], plan)
        k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
        gl_p = _gram_l_only(x_src[k_to_ibz[km]], plan)[None]
        return _unfold_gram_stack(gl_p, perm_k[km], phase_k[km], d_spin_k[km], is_trs_k[km], ns, m)[0]
    if ibz_g is None:
        return g_src[km, plan.idx_l]
    k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_g
    gl_p = g_src[k_to_ibz[km], plan.idx_l:plan.idx_l + 1]
    return _unfold_gram_stack(gl_p, perm_k[km], phase_k[km], d_spin_k[km], is_trs_k[km], ns, m)[0]


def _get_gram_ro(x_src, g_src, kp, plan: _WindowPlan, ns: int, m: int, stream_k: bool, ibz_x, ibz_g):
    if stream_k:
        if ibz_x is None:
            gro = _gram_ro_only(x_src[kp], plan)
        else:
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
            gro = _unfold_gram_stack(
                _gram_ro_only(x_src[k_to_ibz[kp]], plan),
                perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
        return gro[0], gro[1]
    if ibz_g is None:
        g_kp = g_src[kp]
    else:
        k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_g
        g_kp = _unfold_gram_stack(
            g_src[k_to_ibz[kp]], perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
    return g_kp[plan.idx_r], (g_kp[plan.idx_o] if plan.idx_o >= 0 else None)


def _pair_at_k(x_src, g_src, ik, kp, plan: _WindowPlan, ns: int, m: int, stream_k: bool, ibz_x, ibz_g):
    g_l = _get_gram_l(x_src, g_src, ik, plan, ns, m, stream_k, ibz_x, ibz_g)
    if stream_k:
        if ibz_x is None:
            g_ro = _gram_ro_only(x_src[kp], plan)
        else:
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
            g_ro = _unfold_gram_stack(
                _gram_ro_only(x_src[k_to_ibz[kp]], plan),
                perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
        return _pair_both(g_l, g_ro, ns, m)
    if ibz_g is None:
        g_kp = g_src[kp]
    else:
        k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_g
        g_kp = _unfold_gram_stack(
            g_src[k_to_ibz[kp]], perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
    return _pair_from_stack(g_l, g_kp, plan, ns, m)


def _q_forward(x_src, g_src, kq_row, c_q, plan: _WindowPlan, stream_k: bool = False, ibz_x=None, ibz_g=None):
    """``G_q, G_D (M, M)``, ``b, b_D (M, P)`` of one q (``c_q`` is ``(nk, B, L, P)``; zero ``t_occ/t_vir`` storage)."""
    nk = kq_row.shape[0]
    ns, m = x_src.shape[2], x_src.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[3]

    def step(acc, a):
        ik, kp, c_k = a
        x_l = _get_x_slice(x_src, ik, l0, l1, ibz_x)
        x_r = _get_x_slice(x_src, kp, r0, r1, ibz_x)
        fr = x_r.reshape(nb_r, ns * m)
        c2 = c_k.reshape(nb_r, nl * npr)
        cxl = jnp.conj(x_l)
        if no > 0:
            t_occ = _pin_rm(lax.dot_general(c2[:no], fr[:no], (((0,), (0,)), ((), ())))).reshape(nl, npr, ns, m)
            bd_k = jnp.sum(cxl[:, None, :, :] * t_occ, axis=(0, 2))          # (P, M) coalesced, zero 4D transpose
        else:
            bd_k = jnp.zeros((npr, m), x_src.dtype)
        if nb_r > no:
            t_vir = _pin_rm(lax.dot_general(c2[no:], fr[no:], (((0,), (0,)), ((), ())))).reshape(nl, npr, ns, m)
            b_k = bd_k + jnp.sum(cxl[:, None, :, :] * t_vir, axis=(0, 2))
        else:
            b_k = bd_k
        g2, b, bd = acc
        g2_k = _pair_at_k(x_src, g_src, ik, kp, plan, ns, m, stream_k, ibz_x, ibz_g)
        return (g2 + g2_k, b + b_k, bd + bd_k), None

    z2, zb = jnp.zeros((2, m, m), x_src.dtype), jnp.zeros((npr, m), x_src.dtype)
    (g2, b_pm, bd_pm), _ = lax.scan(step, (z2, zb, zb), (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q))
    return g2[0], g2[1], b_pm.T, bd_pm.T


def _solve_adjoint(g, gd, bm, bdm, wv, wx, ridge_rel):
    """``cap_v, cap_x`` and cotangents ``(Q, Q_D, Bb, Bd)`` for single ``(M, M)`` or batched ``(B, M, M)`` q."""
    batched = (g.ndim == 3)
    if not batched:
        g, gd, bm, bdm = g[None], gd[None], bm[None], bdm[None]
        wv = jnp.asarray(wv, dtype=jnp.float64)[None]
        wx = jnp.asarray(wx, dtype=jnp.float64)[None]
    m = g.shape[-1]
    idx = jnp.arange(m)
    g = 0.5 * (g + jnp.conj(jnp.swapaxes(g, -2, -1)))
    gd = 0.5 * (gd + jnp.conj(jnp.swapaxes(gd, -2, -1)))
    lam = (ridge_rel / m) * jnp.real(jnp.trace(g, axis1=-2, axis2=-1))
    chol = jnp.linalg.cholesky(g.at[:, idx, idx].add(lam[:, None]))
    lower = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True)
    upper = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True, trans="C")
    y = lower(bm)
    cap_v = jnp.sum(jnp.abs(y) ** 2, axis=(-2, -1))
    a = upper(y)
    ga = lax.dot_general(gd, a, (((2,), (1,)), ((0,), (0,))))
    cap_x = (2.0 * jnp.sum(jnp.real(jnp.conj(a) * bdm), axis=(-2, -1))
             - jnp.sum(jnp.real(jnp.conj(a) * ga), axis=(-2, -1)))
    z = upper(lower(bdm - ga))
    wv_b, wx_b = wv[:, None, None], wx[:, None, None]
    u = (-0.5 * wv_b) * a - wx_b * z
    au_a = lax.dot_general(jnp.concatenate([a, u], axis=1), jnp.conj(a), (((2,), (2,)), ((0,), (0,))))
    aa, ua = au_a[:, :m], au_a[:, m:]
    q0 = ua + jnp.conj(jnp.swapaxes(ua, -2, -1))
    q = q0.at[:, idx, idx].add(((ridge_rel / m) * jnp.real(jnp.trace(q0, axis1=-2, axis2=-1)))[:, None])
    qd = -wx_b * aa
    bb = 2.0 * (wv_b * a + wx_b * z)
    bdb = (2.0 * wx_b) * a
    if not batched:
        return cap_v[0], cap_x[0], q[0], qd[0], bb[0], bdb[0]
    return cap_v, cap_x, q, qd, bb, bdb


def _b_adjoint(xb, x_src, kq_row, c_q, bb, bdb, plan: _WindowPlan, ibz_x=None):
    """Add cotangent of ``b, b_D`` (``bb, bdb (M, P)``) to ``xb (nk, B_all, ns, M)`` via W-factored single GEMM."""
    nk = kq_row.shape[0]
    ns, m = x_src.shape[2], x_src.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[3]
    bb_t = bb.T                                                             # (P, M) hoisted once per q
    cbb_occ_t, cbb_t = jnp.conj(bb_t + bdb.T), jnp.conj(bb_t)

    def step(xb_c, a):
        ik, kp, c_k = a
        x_l = _get_x_slice(x_src, ik, l0, l1, ibz_x)                        # (L, ns, M)
        x_r = _get_x_slice(x_src, kp, r0, r1, ibz_x)                        # (B, ns, M)
        parts = []
        if no > 0:
            parts.append(_pin_rm(c_k[:no].reshape(no * nl, npr) @ cbb_occ_t).reshape(no, nl, m))
        if nb_r > no:
            parts.append(_pin_rm(c_k[no:].reshape((nb_r - no) * nl, npr) @ cbb_t).reshape(nb_r - no, nl, m))
        w_all = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)  # (B, L, M)
        bar_l = jnp.stack([jnp.sum(w_all * x_r[:, s:s + 1, :], axis=0) for s in range(ns)], axis=1)
        bar_r = jnp.stack([jnp.sum(jnp.conj(w_all) * x_l[None, :, s, :], axis=1) for s in range(ns)], axis=1)
        return xb_c.at[ik, l0:l1].add(bar_l).at[kp, r0:r1].add(bar_r), None

    xb, _ = lax.scan(step, xb, (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q))
    return xb


def _accum_bars_step(bars, qe, qde, glm, grp, gop, plan: _WindowPlan):
    """Update deduplicated stacked Gram bars ``(n_u, ns, M, ns, M)`` for one ``(q, kp, km)`` term."""
    d_l = jnp.conj(qe) * grp + (jnp.conj(qde) * gop if plan.idx_o >= 0 else 0.0)
    d_r = qe * glm
    d_o = qde * glm if plan.idx_o >= 0 else None
    out = [bars[s] for s in range(plan.n_u)]
    out[plan.idx_l] = out[plan.idx_l] + d_l
    out[plan.idx_r] = out[plan.idx_r] + d_r
    if plan.idx_o >= 0:
        out[plan.idx_o] = out[plan.idx_o] + d_o
    return jnp.stack(out, axis=0)


def _apply_gram_bars(bars, x_k, plan: _WindowPlan, xb_k=None):
    """Apply stacked Gram adjoints ``bars (n_u, ns, M, ns, M)`` to ``x_k (B, ns, M)`` with ZERO transposes."""
    nb, ns, m = x_k.shape
    nsm = ns * m
    x_mat = x_k.reshape(nb, nsm)
    contiguous = (plan.segs[0][0] == 0 and plan.segs[-1][1] == nb
                  and all(a[1] == b[0] for a, b in zip(plan.segs[:-1], plan.segs[1:])))
    if contiguous:
        parts = []
        for lo, hi, slots in plan.segs:
            tot = bars[slots[0]]
            for s in slots[1:]:
                tot = tot + bars[s]
            parts.append(2.0 * _pin_rm(x_mat[lo:hi] @ tot.reshape(nsm, nsm).T))
        bar_g = (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)).reshape(nb, ns, m)
        return (xb_k + bar_g) if xb_k is not None else bar_g

    bar_x = xb_k if xb_k is not None else jnp.zeros_like(x_k)
    for lo, hi, slots in plan.segs:
        tot = bars[slots[0]]
        for s in slots[1:]:
            tot = tot + bars[s]
        bar_seg = (2.0 * _pin_rm(x_mat[lo:hi] @ tot.reshape(nsm, nsm).T)).reshape(hi - lo, ns, m)
        bar_x = bar_x.at[lo:hi].add(bar_seg)
    return bar_x


def _gram_adjoint_pull(u, psi_pack, x_pull, x_gram, g_gram, xb_pull, qqd_all, kq_t, kinv_t, plan: _WindowPlan,
                       tables=None, ek=None, g_bounds=None, stream_k: bool = False,
                       ibz=None, ibz_x=None, ibz_g=None, orbit_grad: bool = False,
                       u_psi=None, nufft_w: int = 8, nufft_beta: float | None = None,
                       chunk_bytes: int = _en._DEFAULT_CHUNK_BYTES, nufft_weights=None):
    """Unified full-BZ and IBZ Gram-adjoint pullback -> ``(M, 3)`` float64."""
    nk_pull, nb, ns, m = x_pull.shape
    r4 = lambda a: a.reshape(ns, m, ns, m)
    z_bars = jnp.zeros((plan.n_u, ns, m, ns, m), x_pull.dtype)
    use_nufft = u_psi is not None
    nq_local = qqd_all.shape[0]

    def _child_bars(kq_col, kinv_col):
        def _one_q_bars(b_cur, qqd_i, kp, km):
            qe, qde = qqd_i[0][None, :, None, :], qqd_i[1][None, :, None, :]
            glm = r4(_get_gram_l(x_gram, g_gram, km, plan, ns, m, stream_k, ibz_x, ibz_g))
            grp_raw, gop_raw = _get_gram_ro(x_gram, g_gram, kp, plan, ns, m, stream_k, ibz_x, ibz_g)
            return _accum_bars_step(b_cur, qe, qde, glm, r4(grp_raw), (None if gop_raw is None else r4(gop_raw)), plan)

        if nq_local == 1:
            return _one_q_bars(z_bars, qqd_all[0], kq_col[0], kinv_col[0])
        bars, _ = lax.scan(lambda b_c, b: (_one_q_bars(b_c, b[0], b[1], b[2]), None),
                           z_bars, (qqd_all, kq_col, kinv_col))
        return bars

    def _pull_one(idx, bar_x):
        if use_nufft:
            return _en.pull_bloch_nufft(
                u_psi[idx], psi_pack[3][idx], u,
                bar_x.reshape(nb * ns, m), x_val=x_pull[idx].reshape(nb * ns, m),
                scale=1.0, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes,
                weights=nufft_weights, ek=ek[idx])
        psi_k, miller_k, live_k, kvec = psi_pack[0][idx], psi_pack[1][idx], psi_pack[2][idx], psi_pack[3][idx]
        ph = _phases_from_tables(miller_k, live_k, ek[idx], tables, g_bounds)
        return _pull_psi_one(psi_k, miller_k, kvec, ph, bar_x)

    if ibz is None:
        def step_full(grad, a):
            ik, kq_col, kinv_col = a
            bars = _child_bars(kq_col, kinv_col)
            bar_x = _apply_gram_bars(bars, x_pull[ik], plan, xb_k=xb_pull[ik])
            return grad + _pull_one(ik, bar_x), None

        grad, _ = lax.scan(step_full, jnp.zeros((m, 3), jnp.float64),
                           (jnp.arange(nk_pull, dtype=jnp.int32), kq_t, kinv_t))
        return grad

    k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k = ibz
    nk = k_to_ibz.shape[0]
    k_range = jnp.arange(nk, dtype=jnp.int32)
    p_range = jnp.arange(nk_pull, dtype=jnp.int32)

    def _folded_child(ik, kq_col, kinv_col):
        bars = _child_bars(kq_col, kinv_col)
        inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
        return (_fold_gram_bars(bars, inv_p, ph_k, ds_k, tr_k, ns, m),
                _fold_x_bar_one(xb_pull[ik], inv_p, ph_k, ds_k, tr_k))

    if orbit_grad:
        if stream_k:
            def accum_stream(bx_acc, a):
                ik, kq_col, kinv_col = a
                p_idx = k_to_ibz[ik]
                bars_p, bx_p = _folded_child(ik, kq_col, kinv_col)
                return bx_acc.at[p_idx].add(_apply_gram_bars(bars_p, x_pull[p_idx], plan, xb_k=bx_p)), None

            bx_tot, _ = lax.scan(accum_stream, jnp.zeros_like(x_pull), (k_range, kq_t, kinv_t))
            grad, _ = lax.scan(lambda g, p: (g + _pull_one(p, bx_tot[p]), None),
                               jnp.zeros((m, 3), jnp.float64), p_range)
            return grad

        z_bg = jnp.zeros((nk_pull, plan.n_u, ns, m, ns, m), x_pull.dtype)

        def accum_child(carry, a):
            bg_acc, bx_acc = carry
            ik, kq_col, kinv_col = a
            p_idx = k_to_ibz[ik]
            bars_p, bx_p = _folded_child(ik, kq_col, kinv_col)
            return (bg_acc.at[p_idx].add(bars_p), bx_acc.at[p_idx].add(bx_p)), None

        (bg_tot, bx_tot), _ = lax.scan(accum_child, (z_bg, jnp.zeros_like(x_pull)), (k_range, kq_t, kinv_t))
        grad, _ = lax.scan(
            lambda g, p: (g + _pull_one(p, _apply_gram_bars(bg_tot[p], x_pull[p], plan, xb_k=bx_tot[p])), None),
            jnp.zeros((m, 3), jnp.float64), p_range)
        return grad

    def step_child(grad, a):
        ik, kq_col, kinv_col = a
        p_idx = k_to_ibz[ik]
        bars_p, bx_p = _folded_child(ik, kq_col, kinv_col)
        g_par = _pull_one(p_idx, _apply_gram_bars(bars_p, x_pull[p_idx], plan, xb_k=bx_p))
        return grad + g_par[perm_k[ik]] @ R_k[ik], None

    grad, _ = lax.scan(step_child, jnp.zeros((m, 3), jnp.float64), (k_range, kq_t, kinv_t))
    return grad


def _fast_q_loop(x_src, g_src, kq, c, w, wv, wx, plan: _WindowPlan, ridge_rel: float,
                 stream_k: bool = False, ibz_x=None, ibz_g=None):
    """Batched per-q pipeline: forward Gram/b, SINGLE batched Cholesky solve across ``nq_loc``, W-factored b-adjoint."""
    nq_loc, nk = kq.shape
    nb, ns, m = x_src.shape[1], x_src.shape[2], x_src.shape[3]
    z_xb = jnp.zeros((nk, nb, ns, m), x_src.dtype)
    if nq_loc == 1:
        g0, gd0, bm0, bdm0 = _q_forward(x_src, g_src, kq[0], c[0], plan, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g)
        cv0, cx0, q0, qd0, bb0, bdb0 = _solve_adjoint(g0, gd0, bm0, bdm0, w[0] * wv, w[0] * wx, ridge_rel)
        xb = _b_adjoint(z_xb, x_src, kq[0], c[0], bb0, bdb0, plan, ibz_x=ibz_x)
        return xb, ((w[0] * cv0)[None], (w[0] * cx0)[None], jnp.stack([q0, qd0], axis=0)[None])
    g_all, gd_all, bm_all, bdm_all = lax.map(
        lambda a: _q_forward(x_src, g_src, a[0], a[1], plan, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g),
        (kq, c))
    cv_all, cx_all, q_all, qd_all, bb_all, bdb_all = _solve_adjoint(
        g_all, gd_all, bm_all, bdm_all, w * wv, w * wx, ridge_rel)
    xb, _ = lax.scan(
        lambda xb_c, a: (_b_adjoint(xb_c, x_src, a[0], a[1], a[2], a[3], plan, ibz_x=ibz_x), None),
        z_xb, (kq, c, bb_all, bdb_all))
    return xb, (w * cv_all, w * cx_all, jnp.stack([q_all, qd_all], axis=1))


def _pack_ordered_psum(cv_s, cx_s, grad, axes):
    """Single rank-ordered all-reduce over ``axes`` packing ``(cv_s, cx_s, grad)``."""
    if not axes:
        return cv_s, cx_s, grad
    packed = jnp.concatenate([jnp.stack([cv_s, cx_s]).astype(grad.dtype), grad.reshape(-1)])
    reduced = ordered_psum(packed, axes)
    return reduced[0], reduced[1], reduced[2:].reshape(grad.shape)


def _norms_ordered(c_kf, w, no: int, axes):
    """Compute ``(norm_v, norm_x)`` with rank-ordered sum over ``axes`` (``c_kf`` is ``(nq_loc, nk, B, P, L)``)."""
    nv_loc = jnp.sum(w * jnp.sum(jnp.abs(c_kf) ** 2, axis=(1, 2, 3, 4)))
    nx_loc = (jnp.sum(w * jnp.sum(jnp.abs(c_kf[:, :, :no]) ** 2, axis=(1, 2, 3, 4)))
              if no > 0 else jnp.zeros_like(nv_loc))
    if not axes:
        return nv_loc, nx_loc
    packed = ordered_psum(jnp.stack([nv_loc, nx_loc]), axes)
    return packed[0], packed[1]


# ── Byte-driven policy helpers ────────────────────────────────────────────────────────────────────────────────────
def _should_stream_k(nk_eff: int, n_u: int, ns: int, m: int, budget: int, stream_k="auto") -> bool:
    if stream_k is True:
        return True
    if stream_k is False:
        return False
    return int(nk_eff) * int(n_u) * (int(ns) * int(m)) ** 2 * 16 > int(_GRAM_HBM_FRACTION * int(budget))


def _should_use_nufft_psi(nk_eff: int, nb: int, ns: int, ng_max: int, g_bounds, n_dev: int, shard_mode: str,
                          budget: int, use_nufft_psi="auto", nufft_w: int = 8, nufft_sigma: float = 2.0) -> bool:
    if use_nufft_psi is False:
        return False
    nc = int(nb) * int(ns)
    nk_per_dev = int(nk_eff) if shard_mode == "q" else -(-int(nk_eff) // max(1, int(n_dev)))
    bytes_per_dev = nk_per_dev * _en.nufft_grid_bytes(nc, g_bounds, w=nufft_w, sigma=nufft_sigma, itemsize=16)
    fits = bytes_per_dev <= int(_STEP1_NUFFT_HBM_FRACTION * int(budget))
    if use_nufft_psi is True:
        return fits
    k_len = 2 * int(nufft_w)
    nufft_fmas = k_len ** 3 + k_len ** 2 + k_len
    return fits and (int(ng_max) >= max(60_000, 12 * nufft_fmas))


def _choose_shard_mode(shard_mode_req: str, n_dev: int, n_q: int, nk: int, psi_bytes: int, budget: int) -> str:
    if shard_mode_req in ("q", "k"):
        return shard_mode_req
    if n_dev <= 1:
        return "q"
    fits_psi = psi_bytes <= int(_PSI_G_HBM_FRACTION * budget)
    if not (n_q >= n_dev and fits_psi):
        return "k"
    if jax.process_count() == 1 and nk >= n_dev and psi_bytes >= _K_SHARD_NVLINK_MIN_BYTES:
        return "k"
    return "q"


def _pad0_np(a: np.ndarray, pad: int) -> np.ndarray:
    return a if not pad else np.pad(a, ((0, pad),) + ((0, 0),) * (a.ndim - 1))


def k_minus_q(kq) -> np.ndarray:
    """``kinv (n_q, n_k) int32``, ``kinv[q, k]`` = the index of ``k - q`` (``kq[q, kinv[q, k]] == k``).

    Refuses (``GATE refine_kq_table``) a ``kq (n_q, n_k)`` row that is not a permutation of the k points.
    """
    kq = np.asarray(kq, np.int64)
    kinv = np.argsort(kq, axis=1)
    if not np.array_equal(np.take_along_axis(kq, kinv, axis=1), np.broadcast_to(np.arange(kq.shape[1]), kq.shape)):
        bad = int(np.flatnonzero([len(set(r)) != len(r) or set(r) != set(range(len(r))) for r in kq.tolist()])[0])
        raise ValueError(f"GATE refine_kq_table: got kq[{bad}] = {kq[bad].tolist()}; want a permutation of the "
                         f"{kq.shape[1]} k points for every q; why: every k needs its partner k + q and k - q on the "
                         "full grid; fix: build kq from the exact grid nodes (refine_stage.grid_kpoints).")
    return kinv.astype(np.int32)


# ── Strict 1-slot device caches & compiled mesh programs ──────────────────────────────────────────────────────────
_PROGRAMS: dict = {}
_PSI_SHAPE_CACHE: dict = {}  # 1-slot: id(read_psi_G) -> (read_psi_G, (n_band, n_s, n_G))
_RESIDENT: dict = {}         # 1-slot: (id(read_psi_G), mesh) -> (read_psi_G, (psi, miller, live, kpts), g_bounds, shape)
_RESIDENT_K: dict = {}     # 1-slot: (id(read_psi_G), mesh, nk_pad) -> (read_psi_G, k-sharded psi_pack)
_NUFFT_FULL: dict = {}     # 1-slot: (id(read_psi_G), mesh, mode, w, sigma) -> (read_psi_G, nufft_pack)
_Q_SIDE: dict = {}         # 1-slot: (ids, mesh) -> (refs, (kq_d, kinv_d, kq_t_d, kinv_t_d, c_kf_d, w_d, n_q))
_IBZ_TBL_CACHE: dict = {}  # 1-slot: (id(read_psi_G), left, right, n_occ, tol) -> (read_psi_G, IBZKTable | None)
_IBZ_PSI_CACHE: dict = {}  # 1-slot: (id(read_psi_G), mesh, use_nufft, w, sigma) -> (read_psi_G, psi_ibz, meta_dev)
_IBZ_Q_CACHE: dict = {}    # 1-slot: (id(c), id(kq), id(tbl), mesh) -> (refs, c_rot_d)
_IBZ_PERM_CACHE: dict = {} # 1-slot: (id(tbl), mesh) -> (tbl, perm_u_np, (perm_k_d, inv_perm_k_d))
_GN_KERNELS: dict = {}


def _load_psi_indices(read_psi_G, idx_np: np.ndarray, nk: int, shape, mesh, spec: PartitionSpec):
    """Pull ``psi(G)`` for ``idx_np`` onto ``mesh`` with sharding ``spec`` via ``io_callback(read_psi_G)``."""
    shape_t = tuple(int(a) for a in shape)
    sds = jax.ShapeDtypeStruct(shape_t, jnp.complex128)
    zero_k = np.zeros(shape_t, dtype=np.complex128)
    fetch = lambda k: (np.asarray(read_psi_G(int(k)), dtype=np.complex128) if int(k) < nk else zero_k)
    idx_d = device_put_process_local(np.asarray(idx_np, dtype=np.int32), NamedSharding(mesh, spec))
    return jax.jit(shard_map(
        lambda ks_loc: lax.map(lambda k: io_callback(fetch, sds, k, ordered=False), ks_loc),
        mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False))(idx_d)


def load_psi_resident(read_psi_G, n_k: int, shape, mesh):
    """Pull ``psi(G)`` of every k onto every device of ``mesh`` once via ``io_callback(read_psi_G)``."""
    return _load_psi_indices(read_psi_G, np.arange(n_k, dtype=np.int32), n_k, shape, mesh, PartitionSpec())


def _psi_shape_cached(problem: RefineProblem) -> tuple[int, int, int]:
    """1-slot cached ``(n_band, n_s, n_G)`` of ``problem.read_psi_G`` (zero host re-read on warm calls)."""
    fn = problem.read_psi_G
    key = id(fn)
    hit = _PSI_SHAPE_CACHE.get(key)
    if hit is not None and hit[0] is fn:
        return hit[1]
    for cache in (_RESIDENT, _RESIDENT_K):
        for entry in cache.values():
            if entry[0] is fn:
                shape = entry[3]
                _PSI_SHAPE_CACHE.clear()
                _PSI_SHAPE_CACHE[key] = (fn, shape)
                return shape
    shape = tuple(int(a) for a in np.shape(fn(0)))
    _PSI_SHAPE_CACHE.clear()
    _PSI_SHAPE_CACHE[key] = (fn, shape)
    return shape


def _resident_psi_cached(problem: RefineProblem, mesh):
    """Return already-cached replicated device ``psi`` for ``(problem.read_psi_G, mesh)`` if hot, else ``None``."""
    hit = _RESIDENT.get((id(problem.read_psi_G), mesh))
    return hit[1][0] if (hit is not None and hit[0] is problem.read_psi_G) else None


def _resident(problem: RefineProblem, mesh):
    """1-slot cached device-resident ``((psi, miller_safe, live, kpts), g_bounds, (n_band, n_s, n_G))``."""
    key = (id(problem.read_psi_G), mesh)
    hit = _RESIDENT.get(key)
    if hit is None or hit[0] is not problem.read_psi_G:
        _RESIDENT.clear()
        rep = NamedSharding(mesh, PartitionSpec())
        shape = _psi_shape_cached(problem)
        psi = load_psi_resident(problem.read_psi_G, len(problem.live), shape, mesh)
        live_np = np.asarray(problem.live, dtype=bool)
        miller_safe = np.where(live_np[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
        g_bounds = _g_bounds_from_miller(miller_safe, live_np)
        tables = tuple(device_put_process_local(np.asarray(a, dt), rep) for a, dt in
                       ((miller_safe, np.int32), (live_np, bool), (problem.kpts, np.float64)))
        hit = _RESIDENT[key] = (problem.read_psi_G, (psi,) + tables, g_bounds, shape)
    return hit[1], hit[2], hit[3]


def _resident_k_sharded(problem: RefineProblem, mesh, nk_pad: int):
    """1-slot k-sharded ``(psi_k, miller_k, live_k, kpts_k)`` pulled via ``io_callback`` per local k shard."""
    key = (id(problem.read_psi_G), mesh, int(nk_pad))
    hit = _RESIDENT_K.get(key)
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1], hit[2], hit[3]
    _RESIDENT_K.clear()
    axes = tuple(mesh.axis_names)
    by_k_spec = PartitionSpec(axes)
    by_k = NamedSharding(mesh, by_k_spec)
    nk = len(problem.live)
    shape = _psi_shape_cached(problem)
    live_np = np.asarray(problem.live, dtype=bool)
    miller_safe = np.where(live_np[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    g_bounds = _g_bounds_from_miller(miller_safe, live_np)
    kpad = int(nk_pad) - nk
    psi_rep = _resident_psi_cached(problem, mesh)
    if psi_rep is not None:
        psi_pad = (jax.jit(lambda a: jnp.pad(a, ((0, kpad), (0, 0), (0, 0), (0, 0))), out_shardings=by_k)(psi_rep)
                   if kpad > 0 else device_put_process_local(psi_rep, by_k))
    else:
        psi_pad = _load_psi_indices(problem.read_psi_G, np.arange(nk_pad, dtype=np.int32), nk, shape, mesh, by_k_spec)
    tables = tuple(
        device_put_process_local(np.ascontiguousarray(_pad0_np(np.asarray(a, dt), kpad)), by_k)
        for a, dt in ((miller_safe, np.int32), (live_np, bool), (problem.kpts, np.float64)))
    pack = (psi_pad,) + tables
    _RESIDENT_K[key] = (problem.read_psi_G, pack, g_bounds, shape)
    return pack, g_bounds, shape


def _nufft_pack_full(problem: RefineProblem, mesh, mode: str, nk_pad: int, g_bounds, nufft_w: int, nufft_sigma: float):
    """1-slot oversampled ES NUFFT grids for full-BZ Step 1 (``q`` replicated or ``k`` sharded)."""
    key = (id(problem.read_psi_G), mesh, mode, int(nk_pad), int(nufft_w), float(nufft_sigma))
    hit = _NUFFT_FULL.get(key)
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1]
    _NUFFT_FULL.clear()
    nk = len(problem.live)
    psi_rep = _resident_psi_cached(problem, mesh)
    c_all = (np.asarray(psi_rep.addressable_data(0)) if psi_rep is not None
             else np.stack([np.asarray(problem.read_psi_G(ik), dtype=np.complex128) for ik in range(nk)], axis=0))
    u_all = _prepare_psi_nufft_grids(
        c_all, np.asarray(problem.miller, dtype=np.int32), np.asarray(problem.live, dtype=bool),
        g_bounds, w=nufft_w, sigma=nufft_sigma)
    axes = tuple(mesh.axis_names)
    sh = NamedSharding(mesh, PartitionSpec() if mode == "q" else PartitionSpec(axes))
    kpad = 0 if mode == "q" else (int(nk_pad) - nk)
    pack = tuple(device_put_process_local(np.ascontiguousarray(_pad0_np(a, kpad)), sh)
                 for a in (u_all, np.zeros((nk, 1, 3), np.int32), np.ones((nk, 1), bool),
                           np.asarray(problem.kpts, np.float64)))
    _NUFFT_FULL[key] = (problem.read_psi_G, pack)
    return pack


def _q_side(problem: RefineProblem, mesh):
    """1-slot ``(kq, kinv, kq_t, kinv_t, c_kf, w, n_q)`` sharded on q with ``c_kf`` in ``(nq_pad, nk, B, L, P)``."""
    refs = (problem.couplings, problem.kq, problem.q_weight)
    key = tuple(id(r) for r in refs) + (mesh,)
    hit = _Q_SIDE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], refs)):
        return hit[1]
    _Q_SIDE.clear()
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    kq = np.asarray(problem.kq, np.int32)
    n_q, n_k = kq.shape
    kpad = -(-n_k // n_dev) * n_dev - n_k
    sel = np.concatenate([np.arange(n_q), np.zeros((-n_q) % n_dev, np.int64)])
    w = np.concatenate([np.asarray(problem.q_weight, np.float64), np.zeros(len(sel) - n_q)])
    kq_sel = kq[sel]
    kinv_sel = k_minus_q(kq)[sel]
    by_q = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), by_q)
    c = problem.couplings
    # Store c_kf in (nq_pad, nk, B, L, P) layout: [:no]/[no:] are zero-copy leading slices & c @ conj(bb) is 2D GEMM!
    if isinstance(c, jax.Array) and getattr(c.sharding, "mesh", None) == mesh:
        if ("pad_q_kf_blp", mesh) not in _PROGRAMS:
            _PROGRAMS["pad_q_kf_blp", mesh] = jax.jit(
                lambda a, i: jnp.transpose(a[i], (0, 2, 4, 3, 1)), out_shardings=by_q)
        c_kf = _PROGRAMS["pad_q_kf_blp", mesh](c, device_put_process_local(sel.astype(np.int32), rep))
    else:
        c_kf = put(np.transpose(np.asarray(c, np.complex128)[sel], (0, 2, 4, 3, 1)))
    entry = (put(kq_sel), put(kinv_sel),
             put(_pad0_np(np.ascontiguousarray(kq_sel.T), kpad)),
             put(_pad0_np(np.ascontiguousarray(kinv_sel.T), kpad)),
             c_kf, put(w), n_q)
    _Q_SIDE[key] = (refs, entry)
    return entry


def _get_ibz_table(problem: RefineProblem, tol: float) -> IBZKTable | None:
    if problem.sym_group is None:
        return None
    key = (id(problem.read_psi_G), tuple(problem.left), tuple(problem.right), int(problem.n_occ), float(tol))
    hit = _IBZ_TBL_CACHE.get(key)
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1]
    _IBZ_TBL_CACHE.clear()
    tbl = build_ibz_k_table(problem, time_reversal=False, tol=tol)
    _IBZ_TBL_CACHE[key] = (problem.read_psi_G, tbl)
    return tbl


def _ibz_psi_resident(problem: RefineProblem, tbl: IBZKTable, mesh, g_bounds,
                      use_nufft: bool, nufft_w: int, nufft_sigma: float):
    """1-slot IBZ parent wavefunctions (or ES NUFFT grids) + IBZ metadata on ``mesh``."""
    key = (id(problem.read_psi_G), mesh, bool(use_nufft), int(nufft_w), float(nufft_sigma))
    hit = _IBZ_PSI_CACHE.get(key)
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1], hit[2]
    _IBZ_PSI_CACHE.clear()
    rep = NamedSharding(mesh, PartitionSpec())
    p_idx = tbl.parent_k
    live_p = np.asarray(problem.live, dtype=bool)[p_idx]
    miller_p = np.where(live_p[..., None], np.asarray(problem.miller, dtype=np.int32)[p_idx], np.int32(0))
    kpts_p = np.asarray(problem.kpts, dtype=np.float64)[p_idx]
    psi_rep = _resident_psi_cached(problem, mesh)
    if use_nufft:
        c_p = (np.asarray(psi_rep.addressable_data(0))[p_idx] if psi_rep is not None
               else np.stack([np.asarray(problem.read_psi_G(int(ik)), dtype=np.complex128) for ik in p_idx], axis=0))
        u_p = _prepare_psi_nufft_grids(c_p, miller_p, live_p, g_bounds, w=nufft_w, sigma=nufft_sigma)
        psi_ibz = tuple(device_put_process_local(a, rep) for a in (
            u_p, np.zeros((tbl.nk_ibz, 1, 3), np.int32), np.ones((tbl.nk_ibz, 1), bool), kpts_p))
    else:
        if psi_rep is not None:
            psi_p = jax.jit(lambda a, i: a[i], out_shardings=rep)(psi_rep, device_put_process_local(p_idx, rep))
        else:
            psi_p = _load_psi_indices(
                problem.read_psi_G, p_idx, len(problem.live), _psi_shape_cached(problem), mesh, PartitionSpec())
        psi_ibz = (psi_p,) + tuple(device_put_process_local(a, rep) for a in (miller_p, live_p, kpts_p))
    meta_dev = tuple(
        device_put_process_local(a, rep)
        for a in (tbl.k_to_ibz, tbl.R_k, tbl.tau_k, tbl.k_parent_vec, tbl.is_trs, tbl.D_spin))
    _IBZ_PSI_CACHE[key] = (problem.read_psi_G, psi_ibz, meta_dev)
    return psi_ibz, meta_dev


def _ibz_c_rotated(problem: RefineProblem, tbl: IBZKTable, c_kf_d, kq_d, mesh):
    """1-slot gauge-rotated sharded probe couplings ``c_rot`` for IBZ mode."""
    refs = (problem.couplings, problem.kq, tbl)
    key = tuple(id(r) for r in refs) + (mesh,)
    hit = _IBZ_Q_CACHE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], refs)):
        return hit[1]
    _IBZ_Q_CACHE.clear()
    c_rot = _rotate_c_to_ibz_gauge(c_kf_d, kq_d, tbl, tuple(int(a) for a in problem.left),
                                   tuple(int(a) for a in problem.right), mesh)
    _IBZ_Q_CACHE[key] = (refs, c_rot)
    return c_rot


def _ibz_perms_dev(tbl: IBZKTable, u_np: np.ndarray, mesh):
    """Return cached device ``(perm_k, inv_perm_k)`` if ``u_np`` is orbit-closed under ``tbl`` ops, else ``None``."""
    key = (id(tbl), mesh)
    hit = _IBZ_PERM_CACHE.get(key)
    prev_perm = hit[1] if (hit is not None and hit[0] is tbl) else None
    perm_u, ok = match_point_permutations(u_np, tbl.R_uniq, tbl.tau_uniq, cached_perm=prev_perm)
    if not ok:
        return None
    if prev_perm is perm_u and hit is not None:
        return hit[2]
    _IBZ_PERM_CACHE.clear()
    rep = NamedSharding(mesh, PartitionSpec())
    perm_k = perm_u[tbl.k_to_uniq]
    inv_perm_k = np.argsort(perm_k, axis=1).astype(np.int32)
    dev_pair = (device_put_process_local(perm_k, rep), device_put_process_local(inv_perm_k, rep))
    _IBZ_PERM_CACHE[key] = (tbl, perm_u, dev_pair)
    return dev_pair


def _eval_psi(psi_pack, rows, lattice, u, g_bounds, use_nufft: bool, nb: int, ns: int,
              nufft_w: int, nufft_beta: float, chunk_bytes: int):
    """Unified Step 1 wavefunction evaluation (exact 1D phase tables or ES Type-2 3D NUFFT)."""
    if use_nufft:
        u_psi = psi_pack[0]
        x, nufft_weights, ek = _eval_psi_nufft_all(
            u_psi, psi_pack[3], u, nb, ns, nufft_w, nufft_beta, chunk_bytes)
        return x, None, ek, u_psi, nufft_weights
    x, tables, ek = _eval_psi_all(psi_pack, rows, lattice, g_bounds)
    return x, tables, ek, None, None


def _objective_body(rows, lattice, psi_pack, kq, kq_t, kinv_t, c_kf, w, *,
                    plan: _WindowPlan, ridge_rel: float, g_bounds, c_axes, stream_k: bool,
                    use_nufft: bool, nb: int, ns: int, nufft_w: int, nufft_beta: float, chunk_bytes: int,
                    shard_k: bool = False, nk: int = 0, nk_pad: int = 0,
                    ibz_meta=None, perm_k=None, inv_perm_k=None,
                    hoist_x: bool = True, hoist_grams: bool = True, orbit_grad: bool = False):
    """Unified mesh-sharded objective & gradient body for full-BZ (q/k sharded) and IBZ modes."""
    u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
    m = rows.shape[0]
    norm_v, norm_x = _norms_ordered(c_kf, w, plan.no, c_axes)
    wv = -0.5 / norm_v
    wx = (-0.5 / norm_x) if plan.no > 0 else jnp.zeros_like(wv)
    x_loc, tables, ek, u_psi, nufft_weights = _eval_psi(
        psi_pack, rows, lattice, u, g_bounds, use_nufft, nb, ns, nufft_w, nufft_beta, chunk_bytes)
    g_loc = None if stream_k else lax.map(lambda x_k: _gram_windows_stack(x_k, plan), x_loc)

    if ibz_meta is not None:
        k_to_ibz, R_k, tau_k, k_parent_vec, is_trs_k, d_spin_k = ibz_meta
        phase_k = _ibz_phases(u, R_k, tau_k, k_parent_vec, is_trs_k, perm_k)
        ibz_full = (k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k)
        ibz_short = (k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k)
        x_full = (lax.map(lambda a: _unfold_x_one(x_loc[a[0]], a[1], a[2], a[3], a[4]), ibz_short)
                  if hoist_x else None)
        g_full = (lax.map(lambda a: _unfold_gram_stack(g_loc[a[0]], a[1], a[2], a[3], a[4], ns, m), ibz_short)
                  if (hoist_grams and not stream_k) else None)
        x_src, ibz_x = (x_full, None) if x_full is not None else (x_loc, ibz_short)
        g_src, ibz_g = (g_full, None) if g_full is not None else (g_loc, ibz_short)
    else:
        ibz_full = ibz_x = ibz_g = None
        if shard_k and c_axes:
            x_src = lax.all_gather(x_loc, c_axes, axis=0, tiled=True)[:nk]
            g_src = None if stream_k else lax.all_gather(g_loc, c_axes, axis=0, tiled=True)[:nk]
        else:
            x_src, g_src = x_loc, g_loc

    xb, (cv, cx, qqd_loc) = _fast_q_loop(
        x_src, g_src, kq, c_kf, w, wv, wx, plan, ridge_rel, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g)
    if shard_k and c_axes:
        qqd_use = lax.all_gather(qqd_loc, c_axes, axis=0, tiled=True)
        xb_pad = xb if nk_pad == nk else jnp.pad(xb, ((0, nk_pad - nk), (0, 0), (0, 0), (0, 0)))
        xb_pull = ordered_psum_scatter(xb_pad, c_axes, scatter_dimension=0, tiled=True)
    else:
        qqd_use, xb_pull = qqd_loc, xb

    grad = _gram_adjoint_pull(
        u, psi_pack, x_loc, x_src, g_src, xb_pull, qqd_use, kq_t, kinv_t, plan,
        tables=tables, ek=ek, g_bounds=g_bounds, stream_k=stream_k,
        ibz=ibz_full, ibz_x=ibz_x, ibz_g=ibz_g, orbit_grad=orbit_grad,
        u_psi=u_psi, nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes,
        nufft_weights=nufft_weights)
    cap_v, cap_x, grad = _pack_ordered_psum(jnp.sum(cv), jnp.sum(cx), grad, c_axes)
    j_v = 1.0 - cap_v / norm_v
    j_x = (1.0 - cap_x / norm_x) if plan.no > 0 else jnp.zeros_like(j_v)
    return 0.5 * (j_v + j_x), j_v, j_x, grad


def _program_full(mesh, nk: int, nk_pad: int, plan: _WindowPlan, ridge_rel: float, g_bounds,
                  shard_mode: str, stream_k: bool, use_nufft: bool, nb: int, ns: int,
                  nufft_w: int, nufft_sigma: float, chunk_bytes: int):
    """Cached full-BZ jitted mesh program for ``shard_mode`` in ``('q', 'k')``."""
    key = ("full", mesh, int(nk), int(nk_pad), plan, float(ridge_rel), tuple(g_bounds),
           shard_mode, bool(stream_k), bool(use_nufft), int(nb), int(ns),
           int(nufft_w), float(nufft_sigma), int(chunk_bytes))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    kw = dict(plan=plan, ridge_rel=ridge_rel, g_bounds=g_bounds, c_axes=c_axes, stream_k=stream_k,
              use_nufft=use_nufft, nb=nb, ns=ns, nufft_w=nufft_w,
              nufft_beta=_en.default_beta(nufft_w, nufft_sigma), chunk_bytes=chunk_bytes)
    if shard_mode == "q":
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, kq, kinv, c, w: _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c, w, **kw),
            mesh=mesh, in_specs=(rep, rep, (rep,) * 4, by_all, by_all, by_all, by_all),
            out_specs=(rep,) * 4, check_vma=False))
    else:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, kq, kqt, kinvt, c, w: _objective_body(
                rows, lat, psi, kq, kqt, kinvt, c, w, shard_k=True, nk=nk, nk_pad=nk_pad, **kw),
            mesh=mesh, in_specs=(rep, rep, (by_all,) * 4, by_all, by_all, by_all, by_all, by_all),
            out_specs=(rep,) * 4, check_vma=False))
    _PROGRAMS[key] = fn
    return fn


def _program_ibz(mesh, plan: _WindowPlan, ridge_rel: float, g_bounds,
                 stream_k: bool, hoist_x: bool, hoist_grams: bool, orbit_grad: bool,
                 use_nufft: bool, nb: int, ns: int, nufft_w: int, nufft_sigma: float, chunk_bytes: int):
    """Cached IBZ-reduced jitted mesh program backed by unified :func:`_objective_body`."""
    key = ("ibz", mesh, plan, float(ridge_rel), tuple(g_bounds), bool(stream_k), bool(hoist_x),
           bool(hoist_grams), bool(orbit_grad), bool(use_nufft), int(nb), int(ns),
           int(nufft_w), float(nufft_sigma), int(chunk_bytes))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    kw = dict(plan=plan, ridge_rel=ridge_rel, g_bounds=g_bounds, c_axes=c_axes, stream_k=stream_k,
              use_nufft=use_nufft, nb=nb, ns=ns, nufft_w=nufft_w,
              nufft_beta=_en.default_beta(nufft_w, nufft_sigma), chunk_bytes=chunk_bytes,
              hoist_x=hoist_x, hoist_grams=hoist_grams, orbit_grad=orbit_grad)
    fn = jax.jit(shard_map(
        lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w: _objective_body(
            rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk, **kw),
        mesh=mesh, in_specs=(rep, rep, (rep,) * 4, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all),
        out_specs=(rep,) * 4, check_vma=False))
    _PROGRAMS[key] = fn
    return fn


def value_and_grad(problem: RefineProblem, rows, lattice, *, mesh,
                   shard_mode: str = "auto", ibz: bool = True, ibz_tol: float = 1e-10,
                   use_nufft_psi="auto", nufft_w: int = 8, nufft_sigma: float = 2.0,
                   stream_k="auto", orbit_grad: bool = False) -> RefineValue:
    """``J`` (Eq. 5), ``J_v``, ``J_x`` and ``dJ/du (N, 3)`` at ``u = rows / lattice``.

    ``rows (N, 3)`` integers in ``[0, lattice_a)``; ``lattice`` the 3 extents; ``mesh`` the runtime's
    mesh (q sharded over all of its axes by name).  Every rank gets bitwise the same numbers.
    """
    if shard_mode not in ("auto", "q", "k"):
        raise ValueError(f"shard_mode must be 'auto', 'q', or 'k'; got {shard_mode!r}")
    if stream_k not in ("auto", True, False):
        raise ValueError(f"stream_k must be 'auto', True, or False; got {stream_k!r}")
    if use_nufft_psi not in ("auto", True, False):
        raise ValueError(f"use_nufft_psi must be 'auto', True, or False; got {use_nufft_psi!r}")

    rep = NamedSharding(mesh, PartitionSpec())
    n_dev = int(mesh.devices.size)
    budget = _rank_hbm_budget_bytes(mesh)
    chunk_bytes = min(_en._DEFAULT_CHUNK_BYTES, max(4 << 20, budget // 1024))
    rows_np = np.asarray(rows, np.int32)
    lat_np = np.asarray(lattice, np.int32).reshape(3)
    m = int(rows_np.shape[0])
    nk = len(problem.live)
    nk_pad = -(-nk // n_dev) * n_dev
    plan = _window_plan(problem.left, problem.right, problem.n_occ)
    kq_d, kinv_d, kq_t_d, kinv_t_d, c_kf_d, w_d, n_q = _q_side(problem, mesh)
    rows_d = device_put_process_local(rows_np, rep)
    lat_d = device_put_process_local(lat_np, rep)
    nb, ns, ng = _psi_shape_cached(problem)

    tbl = _get_ibz_table(problem, ibz_tol) if ibz else None
    perms = (_ibz_perms_dev(tbl, rows_np.astype(np.float64) / lat_np.astype(np.float64)[None, :], mesh)
             if tbl is not None else None)
    if tbl is not None and perms is not None:
        g_bounds = _g_bounds_from_miller(problem.miller, np.asarray(problem.live, dtype=bool))
        use_nufft = _should_use_nufft_psi(
            tbl.nk_ibz, nb, ns, ng, g_bounds, n_dev, "q", budget,
            use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
        psi_ibz, meta_dev = _ibz_psi_resident(problem, tbl, mesh, g_bounds, use_nufft, nufft_w, nufft_sigma)
        c_rot_d = _ibz_c_rotated(problem, tbl, c_kf_d, kq_d, mesh)
        stream_now = _should_stream_k(tbl.nk_ibz, plan.n_u, ns, m, budget, stream_k=stream_k)
        hoist_x = (nk * nb * ns * m * 16) <= int(_X_HOIST_HBM_FRACTION * budget)
        hoist_grams = (not stream_now) and ((nk * plan.n_u * (ns * m) ** 2 * 16) <= int(_GRAM_HBM_FRACTION * budget))
        prog = _program_ibz(
            mesh, plan, float(problem.ridge_rel), g_bounds, stream_now, hoist_x, hoist_grams,
            bool(orbit_grad), use_nufft, nb, ns, nufft_w, nufft_sigma, chunk_bytes)
        out = prog(rows_d, lat_d, psi_ibz, meta_dev, perms[0], perms[1], kq_d, kinv_d, c_rot_d, w_d)
    else:
        psi_bytes = nk * nb * ns * ng * 16 + int(np.asarray(problem.miller).nbytes)
        mode = _choose_shard_mode(shard_mode, n_dev, n_q, nk, psi_bytes, budget)
        psi_pack, g_bounds, _ = (_resident(problem, mesh) if mode == "q"
                                 else _resident_k_sharded(problem, mesh, nk_pad))
        use_nufft = _should_use_nufft_psi(
            nk, nb, ns, ng, g_bounds, n_dev, mode, budget,
            use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
        if use_nufft:
            psi_pack = _nufft_pack_full(problem, mesh, mode, nk_pad, g_bounds, nufft_w, nufft_sigma)
        stream_now = _should_stream_k(nk, plan.n_u, ns, m, budget, stream_k=stream_k)
        prog = _program_full(
            mesh, nk, nk_pad, plan, float(problem.ridge_rel), g_bounds,
            mode, stream_now, use_nufft, nb, ns, nufft_w, nufft_sigma, chunk_bytes)
        out = (prog(rows_d, lat_d, psi_pack, kq_d, kinv_d, c_kf_d, w_d) if mode == "q"
               else prog(rows_d, lat_d, psi_pack, kq_d, kq_t_d, kinv_t_d, c_kf_d, w_d))
    j, j_v, j_x, grad = (np.asarray(o.addressable_data(0)) for o in out)
    return RefineValue(float(j), float(j_v), float(j_x), grad.astype(np.float64))


# ── Variable-projection Gauss-Newton Hessian (IBZ + ES-NUFFT, zero 5D transposes, batched 18-GEMM) ────────────────
def _pull_hess_blocks_all(h6_pair, k_jac, orbit_idx, var_pos, n_rep: int):
    """Exact block-sparse ``sum_{a,b} J_a^T H_{ab} J_b`` for BOTH ``(Hv, Hx)`` in 6 ``segment_sum``s total."""
    h00, h01, h02, h11, h12, h22 = (h6_pair[:, i] for i in range(6))
    h_full = jnp.stack([
        jnp.stack([h00, h01, h02], axis=1),
        jnp.stack([jnp.swapaxes(h01, -2, -1), h11, h12], axis=1),
        jnp.stack([jnp.swapaxes(h02, -2, -1), jnp.swapaxes(h12, -2, -1), h22], axis=1),
    ], axis=1)                                                                  # (2, 3, 3, M, M)
    s_cols = [
        jax.ops.segment_sum(jnp.einsum("ma,tabmn->mtbn", k_jac[:, :, k1], h_full),
                            orbit_idx, num_segments=n_rep, indices_are_sorted=True)
        for k1 in (0, 1, 2)
    ]
    s_mat = jnp.stack(s_cols, axis=1).reshape(3 * n_rep, 2, 3, -1)[var_pos]     # (nf, 2, 3, M)
    b_cols = [
        jax.ops.segment_sum(jnp.einsum("nb,ftbn->ntf", k_jac[:, :, k2], s_mat),
                            orbit_idx, num_segments=n_rep, indices_are_sorted=True)
        for k2 in (0, 1, 2)
    ]
    h_red = jnp.stack(b_cols, axis=1).reshape(3 * n_rep, 2, -1)[var_pos]
    return jnp.transpose(h_red, (1, 2, 0))                                      # (2, nf, nf)


def _gn_10blocks_seg(y4_seg):
    """Compute all 10 unique Hermitian Gram blocks ``((0..3,0), (1,1..3), (2,2..3), (3,3))`` in 4 wide GEMMs."""
    b0 = jnp.conj(lax.dot_general(jnp.conj(y4_seg), y4_seg[0], (((1,), (0,)), ((), ()))))
    b1 = jnp.moveaxis(
        jnp.conj(lax.dot_general(jnp.conj(y4_seg[1]), y4_seg[1:4], (((0,), (1,)), ((), ())))), 1, 0)
    b2 = jnp.moveaxis(
        jnp.conj(lax.dot_general(jnp.conj(y4_seg[2]), y4_seg[2:4], (((0,), (1,)), ((), ())))), 1, 0)
    b3 = jnp.conj(_pin_rm(jnp.conj(y4_seg[3]).T @ y4_seg[3]))[None]
    return jnp.concatenate([b0, b1, b2, b3], axis=0)


def _gn_10blocks_stack(y4, plan: _WindowPlan):
    """Deduplicated 10-block Gram stack ``(10, n_u, ns, M, ns, M)`` for one k via 4 wide GEMMs per segment."""
    _, nb, ns, m = y4.shape
    nsm = ns * m
    y4_m = y4.reshape(4, nb, nsm)
    out = [None] * plan.n_u
    for lo, hi, slots in plan.segs:
        s10 = _gn_10blocks_seg(y4_m[:, lo:hi])
        for slot in slots:
            out[slot] = s10 if out[slot] is None else (out[slot] + s10)
    z = jnp.zeros((10, nsm, nsm), y4.dtype)
    return jnp.stack([z if o is None else o for o in out], axis=1).reshape(10, plan.n_u, ns, m, ns, m)


def _gn_d6(gl, gx):
    """Exact 6-pair ``Dm_u`` / ``Dd_u`` ``(6, M, M)`` contracting swapped axes directly (ZERO 5D transposes)."""
    ns = gl.shape[1]
    base = (jnp.sum(jnp.conj(gl[4:10]) * gx[0:1], axis=(1, 3))
            + jnp.sum(jnp.conj(gl[0:1]) * gx[4:10], axis=(1, 3)))
    cross = []
    for a, b in _UPPER_PAIRS:
        s1 = sum(gl[1 + a, s, :, t, :] * gx[1 + b, t, :, s, :].T for s in range(ns) for t in range(ns))
        if a == b:
            cross.append(jnp.conj(s1) + s1.T)
        else:
            s2 = sum(gl[1 + b, t, :, s, :].T * gx[1 + a, s, :, t, :] for s in range(ns) for t in range(ns))
            cross.append(jnp.conj(s1) + s2)
    return base + jnp.stack(cross, axis=0)


def _unfold_x4_one(x4_par, perm, phase, d_spin, is_trs, r_k):
    """Unfold IBZ parent ``(4, B, ns, M)`` (value + 3 spatial gradients) to child k in parent band gauge."""
    y = jnp.where(is_trs, jnp.conj(x4_par), x4_par)[:, :, :, perm]
    ns = x4_par.shape[2]
    if ns == 2:
        y = _spinor_matvec_2x2(y, d_spin)
    elif ns > 2:
        y = jnp.einsum("ab,cmbu->cmau", d_spin, y)
    y = y * phase[None, None, None, :]
    dy = jnp.einsum("ja,jbsm->absm", r_k, y[1:4])
    return jnp.concatenate([y[0:1], dy], axis=0)


def _eval_psi4_all(psi_pack, rows, lattice, u, g_bounds, use_nufft: bool, nb: int, ns: int,
                   nufft_w: int, nufft_beta: float, chunk_bytes: int):
    """Evaluate ``(psi, d_x psi, d_y psi, d_z psi) -> (nk_eff, 4, B, ns, M)`` via ES-NUFFT or 1D phase tables."""
    m = rows.shape[0]
    kpts = psi_pack[3]
    ek = jnp.exp((2j * jnp.pi) * (kpts @ u.T))
    if use_nufft:
        u_psi = psi_pack[0]
        weights = _en.prepare_eval_weights(u, u_psi.shape[1:4], w=nufft_w, beta=nufft_beta, need_grad=True)

        def one_k_nufft(a):
            u_k, kvec, ek_k = a
            val, dval = _en.eval_and_grad_nufft(
                u_k, u, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes, weights=weights)
            psi0 = val * ek_k[None, :]
            dpsi = dval * ek_k[None, None, :] + (2j * jnp.pi) * kvec[:, None, None] * psi0[None, :, :]
            return jnp.concatenate([psi0[None], dpsi], axis=0).reshape(4, nb, ns, m)

        return lax.map(one_k_nufft, (u_psi, kpts, ek))

    tables = _phase_tables_1d(rows, lattice, g_bounds)

    def one_k_dft(a):
        cg, gk, lv, kv, ekk = a
        ph = _phases_from_tables(gk, lv, ekk, tables, g_bounds)
        gvec_k = gk.astype(jnp.float64) + kv[None, :]
        dph = (2j * jnp.pi) * (gvec_k[:, :, None] * ph[:, None, :])
        ph4 = jnp.concatenate([ph[:, None, :], dph], axis=1).reshape(cg.shape[-1], 4 * m)
        out = _pin_rm(cg.reshape(-1, cg.shape[-1]) @ ph4).reshape(nb, ns, 4, m)
        return jnp.transpose(out, (2, 0, 1, 3))

    return lax.map(one_k_dft, (psi_pack[0], psi_pack[1], psi_pack[2], kpts, ek))


def _gn_kernel(mesh, plan: _WindowPlan, ridge_rel: float, g_bounds, stream_k: bool, n_rep: int,
               use_ibz: bool, use_nufft: bool, nb: int, ns: int,
               nufft_w: int, nufft_sigma: float, chunk_bytes: int):
    """Cached mesh-sharded Gauss-Newton Hessian kernel (IBZ + ES-NUFFT, zero 5D transposes, batched 18-GEMM)."""
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    key = (mesh, plan, float(ridge_rel), tuple(g_bounds), bool(stream_k), int(n_rep),
           bool(use_ibz), bool(use_nufft), int(nb), int(ns), int(nufft_w), float(nufft_sigma), int(chunk_bytes))
    if key in _GN_KERNELS:
        return _GN_KERNELS[key]

    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r = l1 - l0, r1 - r0
    ua_np = np.array([a for a, _ in _UPPER_PAIRS], dtype=np.int32)
    ub_np = np.array([b for _, b in _UPPER_PAIRS], dtype=np.int32)
    nufft_beta = _en.default_beta(nufft_w, nufft_sigma)

    def _run_gn(rows, lattice, psi_pack, k_jac, orbit_idx, var_pos, kq_loc, c_kf_loc, w_loc,
                ibz_meta=None, perm_k=None):
        nk = kq_loc.shape[1]
        m = rows.shape[0]
        nsm = ns * m
        norm_v, norm_x = _norms_ordered(c_kf_loc, w_loc, plan.no, c_axes)
        u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
        x4_src = _eval_psi4_all(
            psi_pack, rows, lattice, u, g_bounds, use_nufft, nb, ns, nufft_w, nufft_beta, chunk_bytes)
        if ibz_meta is not None:
            k_to_ibz, R_k, tau_k, k_parent_vec, is_trs_k, d_spin_k = ibz_meta
            phase_k = _ibz_phases(u, R_k, tau_k, k_parent_vec, is_trs_k, perm_k)
            x4 = lax.map(
                lambda a: _unfold_x4_one(x4_src[a[0]], a[1], a[2], a[3], a[4], a[5]),
                (k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k, R_k))
        else:
            x4 = x4_src
        g10 = None if stream_k else lax.map(lambda y4: _gn_10blocks_stack(y4, plan), x4)

        idx = jnp.arange(m)
        ua_j, ub_j = jnp.asarray(ua_np), jnp.asarray(ub_np)
        P4 = lambda a, b: jnp.sum(jnp.conj(a) * b, axis=(-4, -2))
        npr = c_kf_loc.shape[4]
        dt = x4.dtype
        z_g, z_e, z_d, z_b = (jnp.zeros((m, m), dt), jnp.zeros((3, m, m), dt),
                              jnp.zeros((6, m, m), dt), jnp.zeros((npr, m), dt))

        def one_q(acc_h, qa):
            kq_row, c_q, w_q = qa

            def one_k(acc, ka):
                ik, kp, c_k = ka
                if stream_k:
                    gl = _gn_10blocks_seg(x4[ik].reshape(4, nb, nsm)[:, l0:l1]).reshape(10, ns, m, ns, m)
                    gro = _gn_10blocks_stack(x4[kp], plan)
                    gr = gro[:, plan.idx_r]
                    go = gro[:, plan.idx_o] if plan.idx_o >= 0 else None
                else:
                    gl = g10[ik, :, plan.idx_l]
                    gr = g10[kp, :, plan.idx_r]
                    go = g10[kp, :, plan.idx_o] if plan.idx_o >= 0 else None

                G = P4(gl[0], gr[0])
                E = P4(gl[1:4], gr[0:1]) + P4(gl[0:1], gr[1:4])
                Dm_u = _gn_d6(gl, gr)
                if plan.idx_o < 0:
                    Gd, Ed, Dd_u = z_g, z_e, z_d
                elif plan.idx_o == plan.idx_r:
                    Gd, Ed, Dd_u = G, E, Dm_u
                else:
                    Gd = P4(gl[0], go[0])
                    Ed = P4(gl[1:4], go[0:1]) + P4(gl[0:1], go[1:4])
                    Dd_u = _gn_d6(gl, go)

                fr = x4[kp, 0, r0:r1].reshape(nb_r, nsm)
                t = _pin_rm(lax.dot_general(
                    c_k.reshape(nb_r, nl * npr), fr, (((0,), (0,)), ((), ())))).reshape(nl, npr, ns, m)
                bk = jnp.sum(jnp.conj(x4[ik, 0, l0:l1])[:, None, :, :] * t, axis=(0, 2))
                return (acc[0] + G, acc[1] + E, acc[2] + Dm_u,
                        acc[3] + Gd, acc[4] + Ed, acc[5] + Dd_u, acc[6] + bk), None

            (G, E, Dm_u, Gd, Ed, Dd_u, bm_pm), _ = lax.scan(
                one_k, (z_g, z_e, z_d, z_g, z_e, z_d, z_b), (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q))
            bm = bm_pm.T
            g = 0.5 * (G + jnp.conj(G.T))
            gd = 0.5 * (Gd + jnp.conj(Gd.T))
            lam = ridge_rel * jnp.real(jnp.trace(g)) / m
            chol = jnp.linalg.cholesky(g.at[idx, idx].add(lam))
            cs = lambda rhs: jax.scipy.linalg.solve_triangular(
                chol, jax.scipy.linalg.solve_triangular(chol, rhs, lower=True), lower=True, trans="C")
            e_rhs = jnp.conj(jnp.transpose(E, (2, 0, 1))).reshape(m, 3 * m)
            sol_all = cs(jnp.concatenate([bm, e_rhs], axis=1))
            a_sol = sol_all[:, :npr]
            F = jnp.conj(jnp.transpose(sol_all[:, npr:].reshape(m, 3, m), (1, 2, 0)))
            W = _pin_rm(jnp.conj(a_sol) @ a_sol.T)
            Eh = jnp.conj(jnp.transpose(E, (0, 2, 1)))
            Edh = jnp.conj(jnp.transpose(Ed, (0, 2, 1)))
            Fh = jnp.conj(jnp.transpose(F, (0, 2, 1)))
            Mh = jnp.einsum("ij,bjk->bik", gd, Fh) - Edh
            prod18 = lax.dot_general(
                jnp.concatenate([F[ua_j], Ed[ua_j], F[ua_j]], axis=0),
                jnp.concatenate([Eh[ub_j], Fh[ub_j], Mh[ub_j]], axis=0),
                (((2,), (1,)), ((0,), (0,))))
            hv_all = 2.0 * jnp.real(W[None] * (Dm_u - prod18[0:6]))
            hx_all = 2.0 * jnp.real(W[None] * (Dd_u - prod18[6:12] + prod18[12:18]))
            return (acc_h[0] + w_q * hv_all, acc_h[1] + w_q * hx_all), None

        zh6 = jnp.zeros((6, m, m), jnp.float64)
        (hv6, hx6), _ = lax.scan(one_q, (zh6, zh6), (kq_loc, c_kf_loc, w_loc))
        stacked = _pull_hess_blocks_all(jnp.stack([hv6, hx6], axis=0), k_jac, orbit_idx, var_pos, n_rep)
        if c_axes:
            stacked = ordered_psum(stacked, c_axes)
        return stacked[0] / norm_v, (stacked[1] / norm_x if plan.no > 0 else jnp.zeros_like(stacked[1]))

    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    if use_ibz:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, meta, pk, kj, oi, vp, kq, c, w: _run_gn(
                rows, lat, psi, kj, oi, vp, kq, c, w, ibz_meta=meta, perm_k=pk),
            mesh=mesh,
            in_specs=(rep, rep, (rep,) * 4, (rep,) * 6, rep, rep, rep, rep, by_all, by_all, by_all),
            out_specs=(rep, rep), check_vma=False))
    else:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, kj, oi, vp, kq, c, w: _run_gn(
                rows, lat, psi, kj, oi, vp, kq, c, w),
            mesh=mesh,
            in_specs=(rep, rep, (rep,) * 4, rep, rep, rep, by_all, by_all, by_all),
            out_specs=(rep, rep), check_vma=False))
    _GN_KERNELS[key] = fn
    return fn


def gn_hessian(problem: RefineProblem, rows, lattice, Rinv, tau, avec, *, mesh,
               stream_k="auto", parts: bool = False, ibz: bool = True, ibz_tol: float = 1e-10,
               use_nufft_psi="auto", nufft_w: int = 8, nufft_sigma: float = 2.0):
    """Variable-projection Gauss-Newton Hessian of ``J = 0.5 (J_v + J_x)`` in the reduced orbit variables.

    Reuses cached IBZ / full-BZ ``psi`` (and ES Type-2 3D NUFFT grids when active), eliminates 5D transpose
    copies via :func:`_gn_d6`, batches triangular solves and 18-GEMM contractions, and pulls back orbit
    Jacobians once outside the ``q``-scan via block-sparse ``segment_sum``.
    """
    if stream_k not in ("auto", True, False):
        raise ValueError(f"stream_k must be 'auto', True, or False; got {stream_k!r}")
    if use_nufft_psi not in ("auto", True, False):
        raise ValueError(f"use_nufft_psi must be 'auto', True, or False; got {use_nufft_psi!r}")
    from symmetry_maps import lattice_orbit_structure, require_invariant_lattice
    from .refine_descent import reduced_basis

    lat = tuple(int(v) for v in np.asarray(lattice).reshape(3))
    m_arr = np.asarray(lat, dtype=np.int64)
    rows_np = np.asarray(rows, dtype=np.int64)
    Rinv_np = np.asarray(Rinv, dtype=np.int64)
    tau_np = np.asarray(tau, dtype=np.float64)
    orbit_id, rep_index, _, projector = lattice_orbit_structure(rows_np, lat, Rinv_np, tau_np)
    A, t = require_invariant_lattice(lat, Rinv_np, tau_np)
    images = (np.einsum("sab,ob->soa", A, rows_np[rep_index]) + t[:, None, :]) % m_arr
    op = np.argmax(np.all(images[:, orbit_id, :] == rows_np[None], axis=-1), axis=0)
    basis = reduced_basis(projector, avec)
    active = np.any(basis != 0.0, axis=1)
    n_rep = int(len(rep_index))
    var_pos = np.flatnonzero(active.reshape(-1)).astype(np.int32)
    order = np.argsort(orbit_id, kind="stable")
    rows_ord = rows_np[order].astype(np.int32)
    orbit_ord = orbit_id[order].astype(np.int32)
    k_jac = np.einsum("iab,ibc->iac", Rinv_np[op[order]].astype(np.float64), basis[orbit_ord])

    n_dev = int(mesh.devices.size)
    budget = _rank_hbm_budget_bytes(mesh)
    chunk_bytes = min(_en._DEFAULT_CHUNK_BYTES, max(4 << 20, budget // 1024))
    kq_d, _, _, _, c_kf_d, w_d, _ = _q_side(problem, mesh)
    nk = len(problem.live)
    m = len(rows_ord)
    nb, ns, ng = _psi_shape_cached(problem)
    plan = _window_plan(problem.left, problem.right, problem.n_occ)
    stream_now = (int(nk) * 10 * int(plan.n_u) * (int(ns) * m) ** 2 * 16 > int(_GN_GRAM4_HBM_FRACTION * budget)
                  if stream_k == "auto" else bool(stream_k))

    rep = NamedSharding(mesh, PartitionSpec())
    rows_d = device_put_process_local(rows_ord, rep)
    lat_d = device_put_process_local(np.asarray(lat, dtype=np.int32), rep)
    kj_d = device_put_process_local(np.ascontiguousarray(k_jac), rep)
    oi_d = device_put_process_local(orbit_ord, rep)
    vp_d = device_put_process_local(var_pos, rep)

    tbl = _get_ibz_table(problem, ibz_tol) if ibz else None
    perms = (_ibz_perms_dev(tbl, rows_ord.astype(np.float64) / m_arr.astype(np.float64)[None, :], mesh)
             if tbl is not None else None)
    if tbl is not None and perms is not None:
        g_bounds = _g_bounds_from_miller(problem.miller, np.asarray(problem.live, dtype=bool))
        use_nufft = _should_use_nufft_psi(
            tbl.nk_ibz, nb, ns, ng, g_bounds, n_dev, "q", budget,
            use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
        psi_ibz, meta_dev = _ibz_psi_resident(problem, tbl, mesh, g_bounds, use_nufft, nufft_w, nufft_sigma)
        c_rot_d = _ibz_c_rotated(problem, tbl, c_kf_d, kq_d, mesh)
        kernel = _gn_kernel(
            mesh, plan, float(problem.ridge_rel), g_bounds, stream_now, n_rep,
            True, use_nufft, nb, ns, nufft_w, nufft_sigma, chunk_bytes)
        Hv_d, Hx_d = kernel(rows_d, lat_d, psi_ibz, meta_dev, perms[0], kj_d, oi_d, vp_d, kq_d, c_rot_d, w_d)
    else:
        g_bounds = _g_bounds_from_miller(problem.miller, np.asarray(problem.live, dtype=bool))
        use_nufft = _should_use_nufft_psi(
            nk, nb, ns, ng, g_bounds, n_dev, "q", budget,
            use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
        psi_pack = (_nufft_pack_full(problem, mesh, "q", nk, g_bounds, nufft_w, nufft_sigma)
                    if use_nufft else _resident(problem, mesh)[0])
        kernel = _gn_kernel(
            mesh, plan, float(problem.ridge_rel), g_bounds, stream_now, n_rep,
            False, use_nufft, nb, ns, nufft_w, nufft_sigma, chunk_bytes)
        Hv_d, Hx_d = kernel(rows_d, lat_d, psi_pack, kj_d, oi_d, vp_d, kq_d, c_kf_d, w_d)

    Hv = np.asarray(Hv_d.addressable_data(0))
    Hx = np.asarray(Hx_d.addressable_data(0))
    Hv, Hx = 0.5 * (Hv + Hv.T), 0.5 * (Hx + Hx.T)
    H = 0.5 * (Hv + Hx)
    return (H, Hv, Hx) if parts else H
