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


def _windows(left, right, n_occ):
    """Legacy-compatible segment descriptor ``([(lo, hi, in_L, in_R, in_O)], no)``."""
    plan = _window_plan(left, right, n_occ)
    segs = tuple(
        (lo, hi, plan.idx_l in slots, plan.idx_r in slots, plan.idx_o >= 0 and plan.idx_o in slots)
        for lo, hi, slots in plan.segs
    )
    return segs, plan.no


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
    """Absorb block-diagonal band gauge ``U^{(k)}`` into sharded ``c_kf (nq_pad, nk, B, P, L)`` on device."""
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
                cq, kq_q = a                                                # (nk, B, P, L)
                if w_l == 1:
                    tmp = cq * u_lh[:, None, None, :, 0]                    # zero-transpose phase multiply
                else:
                    c_g = jnp.transpose(cq, (0, 3, 1, 2))[k_idx, u_cl]      # (nk, L, w_l, B, P)
                    tmp = jnp.einsum("kxj,kxjnp->knpx", u_lh, c_g)          # (nk, B, P, L)
                if w_r == 1:
                    return tmp * u_r[kq_q][:, :, None, None, 0]             # zero-transpose phase multiply
                # Right band axis B is already at axis 1: ZERO transpose before or after gather!
                t_g = tmp[k_idx, u_cr[kq_q]]                                # (nk, B, w_r, P, L)
                return jnp.einsum("kzjpx,kzj->kzpx", t_g, u_r[kq_q])        # (nk, B, P, L)

            return lax.map(one_q, (c_loc, kq_loc))

        return jax.jit(shard_map(
            body_sparse, mesh=mesh,
            in_specs=(by_q_spec, by_q_spec, rep_spec, rep_spec, rep_spec, rep_spec),
            out_specs=by_q_spec, check_vma=False,
        ))(c_kf_sh, kq_sh, ul_d, cl_d, ur_d, cr_d)

    u_band = tbl.U_band
    u_l_np = np.ascontiguousarray(np.conj(u_band[:, l0:l1, l0:l1]))
    u_r_np = np.ascontiguousarray(u_band[:, r0:r1, r0:r1])
    ul_d = device_put_process_local(u_l_np, rep_sh)
    ur_d = device_put_process_local(u_r_np, rep_sh)

    def body_dense(c_loc, kq_loc, u_l, u_r):
        def one_q(a):
            cq, kq_q = a                                                    # (nk, B, P, L)
            npr = cq.shape[2]

            def one_k(ka):
                ck, ul_k, ur_k = ka                                         # (B, P, L), (L, L), (B, B)
                t_l = _pin_rm(ck.reshape(nb_r * npr, nl) @ ul_k)
                return _pin_rm(ur_k.T @ t_l.reshape(nb_r, npr * nl)).reshape(nb_r, npr, nl)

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


# ── Core forward, batched solve-adjoint, b-adjoint, and Gram-adjoint pullback ─────────────────────────────────────
def _q_forward(x, grams, kq_row, c_q, plan: _WindowPlan, stream_k: bool = False):
    """``G_q, G_D (M, M)``, ``b, b_D (M, P)`` and kept ``(t_occ, t_vir)`` of one q (``c_q`` is ``(nk, B, P, L)``)."""
    nk, _, ns, m = x.shape
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[2]

    def step(acc, a):
        ik, kp, c_k = a
        fr = x[kp, r0:r1].reshape(nb_r, ns * m)
        c2 = c_k.reshape(nb_r, npr * nl)
        xl = jnp.conj(x[ik, l0:l1])
        if no > 0:
            t_occ = _pin_rm(lax.dot_general(c2[:no], fr[:no], (((0,), (0,)), ((), ())))).reshape(npr, nl, ns, m)
            bd_k = jnp.sum(xl[None] * t_occ, axis=(1, 2))                   # (P, M) coalesced, zero 4D transpose
        else:
            t_occ = None
            bd_k = jnp.zeros((npr, m), x.dtype)
        if nb_r > no:
            t_vir = _pin_rm(lax.dot_general(c2[no:], fr[no:], (((0,), (0,)), ((), ())))).reshape(npr, nl, ns, m)
            b_k = bd_k + jnp.sum(xl[None] * t_vir, axis=(1, 2))
        else:
            t_vir = None
            b_k = bd_k
        g2, b, bd = acc
        if stream_k:
            g_l = _gram_l_only(x[ik], plan)
            g_ro = _gram_ro_only(x[kp], plan)
            g2_k = _pair_both(g_l, g_ro, ns, m)
        else:
            g2_k = _pair_from_stack(grams[ik, plan.idx_l], grams[kp], plan, ns, m)
        return (g2 + g2_k, b + b_k, bd + bd_k), (t_occ, t_vir)

    z2, zb = jnp.zeros((2, m, m), x.dtype), jnp.zeros((npr, m), x.dtype)
    (g2, b_pm, bd_pm), (t_occ, t_vir) = lax.scan(step, (z2, zb, zb), (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q))
    return g2[0], g2[1], b_pm.T, bd_pm.T, t_occ, t_vir


def _q_forward_ibz(x_ibz, grams_ibz, kq_row, c_q, plan: _WindowPlan,
                   k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k,
                   x_full=None, grams_full=None, stream_k: bool = False):
    """IBZ ``_q_forward`` reusing hoisted ``x_full`` / ``grams_full`` whenever available."""
    if x_full is not None and (grams_full is not None or stream_k):
        return _q_forward(x_full, grams_full, kq_row, c_q, plan, stream_k=stream_k)

    nk = kq_row.shape[0]
    _, ns, m = x_ibz.shape[1], x_ibz.shape[2], x_ibz.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[2]

    def step(acc, a):
        ik, kp, c_k = a
        p_l, p_r = k_to_ibz[ik], k_to_ibz[kp]
        if x_full is not None:
            x_l, x_r = x_full[ik, l0:l1], x_full[kp, r0:r1]
        else:
            x_l = _unfold_x_one(x_ibz[p_l, l0:l1], perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik])
            x_r = _unfold_x_one(x_ibz[p_r, r0:r1], perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp])
        fr = x_r.reshape(nb_r, ns * m)
        c2 = c_k.reshape(nb_r, npr * nl)
        cxl = jnp.conj(x_l)
        if no > 0:
            t_occ = _pin_rm(lax.dot_general(c2[:no], fr[:no], (((0,), (0,)), ((), ())))).reshape(npr, nl, ns, m)
            bd_k = jnp.sum(cxl[None] * t_occ, axis=(1, 2))
        else:
            t_occ = None
            bd_k = jnp.zeros((npr, m), x_ibz.dtype)
        if nb_r > no:
            t_vir = _pin_rm(lax.dot_general(c2[no:], fr[no:], (((0,), (0,)), ((), ())))).reshape(npr, nl, ns, m)
            b_k = bd_k + jnp.sum(cxl[None] * t_vir, axis=(1, 2))
        else:
            t_vir = None
            b_k = bd_k

        if grams_full is not None:
            g2_k = _pair_from_stack(grams_full[ik, plan.idx_l], grams_full[kp], plan, ns, m)
        elif stream_k:
            gl_par = _gram_l_only(x_ibz[p_l], plan)[None]
            gro_par = _gram_ro_only(x_ibz[p_r], plan)
            g_l = _unfold_gram_stack(gl_par, perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik], ns, m)[0]
            g_ro = _unfold_gram_stack(gro_par, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
            g2_k = _pair_both(g_l, g_ro, ns, m)
        else:
            g_l = _unfold_gram_stack(
                grams_ibz[p_l, plan.idx_l:plan.idx_l + 1], perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik], ns, m
            )[0]
            g_kp = _unfold_gram_stack(
                grams_ibz[p_r], perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
            g2_k = _pair_from_stack(g_l, g_kp, plan, ns, m)
        g2, b, bd = acc
        return (g2 + g2_k, b + b_k, bd + bd_k), (t_occ, t_vir)

    z2, zb = jnp.zeros((2, m, m), x_ibz.dtype), jnp.zeros((npr, m), x_ibz.dtype)
    (g2, b_pm, bd_pm), (t_occ, t_vir) = lax.scan(step, (z2, zb, zb), (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q))
    return g2[0], g2[1], b_pm.T, bd_pm.T, t_occ, t_vir


def _solve_adjoint(g, gd, bm, bdm, wv, wx, ridge_rel):
    """``cap_v, cap_x`` of one q and the cotangents of ``S = wv cap_v + wx cap_x``.

    Inputs ``bm, bdm`` are already in ``(M, P)`` layout (zero ``(P, M) <-> (M, P)`` transposes).
    Wave 12 roofline closure:
      - Zero ``jnp.eye(m)`` allocations (in-place diagonal updates) and zero ``conj(chol.T)`` copies
        (``solve_triangular(..., lower=True, trans='C')``).
      - Single batched ``(2M, P) @ (P, M)`` rank-k GEMM computing ``[a; u] @ a^H`` with
        ``u = -0.5 * wv * a - wx * z`` so ``Q_0 = ua + ua^H`` (eliminating 1 full ``(M, M)`` GEMM
        and 1 full ``(M, M)`` HBM read of ``aa``).
    Returns ``cap_v, cap_x, Q (M, M), Q_D (M, M), Bb (M, P), Bd (M, P)``.
    """
    m = g.shape[0]
    idx = jnp.arange(m)
    g = 0.5 * (g + jnp.conj(g.T))
    gd = 0.5 * (gd + jnp.conj(gd.T))
    lam = ridge_rel * jnp.real(jnp.trace(g)) / m
    chol = jnp.linalg.cholesky(g.at[idx, idx].add(lam))
    lower = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True)
    upper = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True, trans="C")
    y = lower(bm)
    cap_v = jnp.sum(jnp.abs(y) ** 2)
    a = upper(y)
    ga = _pin_rm(gd @ a)
    cap_x = 2.0 * jnp.sum(jnp.real(jnp.conj(a) * bdm)) - jnp.sum(jnp.real(jnp.conj(a) * ga))
    z = upper(lower(bdm - ga))
    u = (-0.5 * wv) * a - wx * z
    au_a = _pin_rm(jnp.concatenate([a, u], axis=0) @ jnp.conj(a.T))
    aa, ua = au_a[:m], au_a[m:]
    q0 = ua + jnp.conj(ua.T)
    q = q0.at[idx, idx].add((ridge_rel / m) * jnp.real(jnp.trace(q0)))
    return cap_v, cap_x, q, -wx * aa, 2.0 * (wv * a + wx * z), (2.0 * wx) * a


def _b_adjoint(xb, x, kq_row, c_q, t_occ, t_vir, bb, bdb, plan: _WindowPlan):
    """Add cotangent of ``b, b_D`` (``bb, bdb (M, P)``) to ``xb (nk, n_band, ns, M)`` (``c_q`` is ``(nk, B, P, L)``)."""
    nk, _, ns, m = x.shape
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[2]
    bb_t = bb.T                                                             # (P, M) hoisted once per q
    bb_occ_t = bb_t + bdb.T                                                 # (P, M)
    cbb_occ_t, cbb_t = jnp.conj(bb_occ_t), jnp.conj(bb_t)

    def step(xb_c, a):
        ik, kp, c_k, to_k, tv_k = a
        if no > 0 and nb_r > no:
            bar_l = jnp.sum(cbb_occ_t[:, None, None, :] * to_k + cbb_t[:, None, None, :] * tv_k, axis=0)
        elif no > 0:
            bar_l = jnp.sum(cbb_occ_t[:, None, None, :] * to_k, axis=0)
        else:
            bar_l = jnp.sum(cbb_t[:, None, None, :] * tv_k, axis=0)
        xl = x[ik, l0:l1]                                                   # (L, ns, M)
        c2 = c_k.reshape(nb_r, npr * nl)
        parts = []
        if no > 0:
            y_occ = (bb_occ_t[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
            parts.append(_pin_rm(jnp.conj(c2[:no]) @ y_occ))
        if nb_r > no:
            y_vir = (bb_t[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
            parts.append(_pin_rm(jnp.conj(c2[no:]) @ y_vir))
        bar_r = (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)).reshape(nb_r, ns, m)
        return xb_c.at[ik, l0:l1].add(bar_l).at[kp, r0:r1].add(bar_r), None

    xb, _ = lax.scan(step, xb, (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q, t_occ, t_vir))
    return xb


def _b_adjoint_ibz(xb_k, x_ibz, kq_row, c_q, t_occ, t_vir, bb, bdb, plan: _WindowPlan,
                   k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k, x_full=None):
    """IBZ ``_b_adjoint`` reusing hoisted ``x_full`` when available."""
    if x_full is not None:
        return _b_adjoint(xb_k, x_full, kq_row, c_q, t_occ, t_vir, bb, bdb, plan)

    nk = kq_row.shape[0]
    _, ns, m = x_ibz.shape[1], x_ibz.shape[2], x_ibz.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[2]
    bb_t = bb.T
    bb_occ_t = bb_t + bdb.T
    cbb_occ_t, cbb_t = jnp.conj(bb_occ_t), jnp.conj(bb_t)

    def step(xb_c, a):
        ik, kp, c_k, to_k, tv_k = a
        if no > 0 and nb_r > no:
            bar_l = jnp.sum(cbb_occ_t[:, None, None, :] * to_k + cbb_t[:, None, None, :] * tv_k, axis=0)
        elif no > 0:
            bar_l = jnp.sum(cbb_occ_t[:, None, None, :] * to_k, axis=0)
        else:
            bar_l = jnp.sum(cbb_t[:, None, None, :] * tv_k, axis=0)
        p_l = k_to_ibz[ik]
        xl = _unfold_x_one(x_ibz[p_l, l0:l1], perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik])
        c2 = c_k.reshape(nb_r, npr * nl)
        parts = []
        if no > 0:
            y_occ = (bb_occ_t[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
            parts.append(_pin_rm(jnp.conj(c2[:no]) @ y_occ))
        if nb_r > no:
            y_vir = (bb_t[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
            parts.append(_pin_rm(jnp.conj(c2[no:]) @ y_vir))
        bar_r = (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)).reshape(nb_r, ns, m)
        return xb_c.at[ik, l0:l1].add(bar_l).at[kp, r0:r1].add(bar_r), None

    xb_k, _ = lax.scan(step, xb_k, (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q, t_occ, t_vir))
    return xb_k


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
    # Fast contiguous partition check (no gaps across [0, nb))
    contiguous = (plan.segs[0][0] == 0 and plan.segs[-1][1] == nb
                  and all(a[1] == b[0] for a, b in zip(plan.segs[:-1], plan.segs[1:])))
    if contiguous:
        parts = []
        for lo, hi, slots in plan.segs:
            tot = bars[slots[0]]
            for s in slots[1:]:
                tot = tot + bars[s]
            tot2 = tot.reshape(nsm, nsm)
            parts.append(2.0 * _pin_rm(x_mat[lo:hi] @ tot2.T))
        bar_g = (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)).reshape(nb, ns, m)
        return (xb_k + bar_g) if xb_k is not None else bar_g

    bar_x = xb_k if xb_k is not None else jnp.zeros_like(x_k)
    for lo, hi, slots in plan.segs:
        tot = bars[slots[0]]
        for s in slots[1:]:
            tot = tot + bars[s]
        tot2 = tot.reshape(nsm, nsm)
        bar_seg = (2.0 * _pin_rm(x_mat[lo:hi] @ tot2.T)).reshape(hi - lo, ns, m)
        bar_x = bar_x.at[lo:hi].add(bar_seg)
    return bar_x


def _gram_adjoint_pull(u, psi_pack, x, grams, xb, qqd_all, kq_t, kinv_t, plan: _WindowPlan,
                       tables=None, ek=None, g_bounds=None, stream_k: bool = False, x_full=None,
                       u_psi=None, nufft_w: int = 8, nufft_beta: float | None = None,
                       chunk_bytes: int = _en._DEFAULT_CHUNK_BYTES, nufft_weights=None):
    """Position gradient ``(M, 3)`` for local k-points via deduplicated Gram bars and transpose-free pullbacks."""
    x_ref = x if x_full is None else x_full
    nk_loc, nb, ns, m = x.shape
    r4 = lambda a: a.reshape(ns, m, ns, m)
    z_bars = jnp.zeros((plan.n_u, ns, m, ns, m), x.dtype)
    ek_seq = jnp.zeros((nk_loc, 1), u.dtype) if ek is None else ek
    use_nufft = u_psi is not None
    nq_local = qqd_all.shape[0]

    def _get_ro(kp):
        if stream_k:
            gro = _gram_ro_only(x_ref[kp], plan)
            return r4(gro[0]), r4(gro[1])
        grp = r4(grams[kp, plan.idx_r])
        gop = r4(grams[kp, plan.idx_o]) if plan.idx_o >= 0 else None
        return grp, gop

    def _get_l(km):
        if stream_k:
            return r4(_gram_l_only(x_ref[km], plan))
        return r4(grams[km, plan.idx_l])

    def step(grad, a):
        if use_nufft:
            u_k, kvec, x_k, xb_k, kq_col, kinv_col, ek_k = a
        else:
            psi_k, miller_k, live_k, kvec, x_k, xb_k, kq_col, kinv_col, ek_k = a

        if nq_local == 1:
            qe, qde = qqd_all[0, 0][None, :, None, :], qqd_all[0, 1][None, :, None, :]
            glm = _get_l(kinv_col[0])
            grp, gop = _get_ro(kq_col[0])
            bars = _accum_bars_step(z_bars, qe, qde, glm, grp, gop, plan)
        else:
            def acc(b_cur, b):
                qqd_i, kp, km = b
                qe, qde = qqd_i[0][None, :, None, :], qqd_i[1][None, :, None, :]
                glm = _get_l(km)
                grp, gop = _get_ro(kp)
                return _accum_bars_step(b_cur, qe, qde, glm, grp, gop, plan), None

            bars, _ = lax.scan(acc, z_bars, (qqd_all, kq_col, kinv_col))

        bar_x = _apply_gram_bars(bars, x_k, plan, xb_k=xb_k)
        if use_nufft:
            g_step = _en.pull_bloch_nufft(
                u_k, kvec, u, bar_x.reshape(nb * ns, m), x_val=x_k.reshape(nb * ns, m),
                scale=1.0, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes,
                weights=nufft_weights, ek=ek_k)
        else:
            ph = _phases_from_tables(miller_k, live_k, ek_k, tables, g_bounds)
            g_step = _pull_psi_one(psi_k, miller_k, kvec, ph, bar_x)
        return grad + g_step, None

    if use_nufft:
        xs = (u_psi, psi_pack[3], x, xb, kq_t, kinv_t, ek_seq)
    else:
        xs = psi_pack + (x, xb, kq_t, kinv_t, ek_seq)
    grad, _ = lax.scan(step, jnp.zeros((m, 3), jnp.float64), xs)
    return grad


def _gram_adjoint_pull_ibz(u, psi_ibz, x_ibz, grams_ibz, xb_k, qqd_all, kq_t, kinv_t, plan: _WindowPlan,
                           k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k,
                           tables=None, ek_ibz=None, g_bounds=None, grams_full=None,
                           stream_k: bool = False, orbit_grad: bool = False,
                           u_psi_ibz=None, nufft_w: int = 8, nufft_beta: float | None = None,
                           chunk_bytes: int = _en._DEFAULT_CHUNK_BYTES, nufft_weights=None):
    """IBZ Gram adjoint and pullback using hoisted ``grams_full`` (when available) & single stacked ``_fold_gram_bars``."""
    nk_ibz, nb, ns, m = x_ibz.shape
    nk = k_to_ibz.shape[0]
    r4 = lambda a: a.reshape(ns, m, ns, m)
    z_bars = jnp.zeros((plan.n_u, ns, m, ns, m), x_ibz.dtype)
    use_nufft = u_psi_ibz is not None
    nq_local = qqd_all.shape[0]

    def _get_ro_child(kp):
        if grams_full is not None:
            grp = r4(grams_full[kp, plan.idx_r])
            gop = r4(grams_full[kp, plan.idx_o]) if plan.idx_o >= 0 else None
            return grp, gop
        pr = k_to_ibz[kp]
        if stream_k:
            gro_par = _gram_ro_only(x_ibz[pr], plan)
            gro = _unfold_gram_stack(gro_par, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
            return r4(gro[0]), r4(gro[1])
        g_kp = _unfold_gram_stack(grams_ibz[pr], perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
        grp = r4(g_kp[plan.idx_r])
        gop = r4(g_kp[plan.idx_o]) if plan.idx_o >= 0 else None
        return grp, gop

    def _get_l_child(km):
        if grams_full is not None:
            return r4(grams_full[km, plan.idx_l])
        pl_idx = k_to_ibz[km]
        gl_par = _gram_l_only(x_ibz[pl_idx], plan)[None] if stream_k else grams_ibz[pl_idx, plan.idx_l:plan.idx_l + 1]
        return r4(_unfold_gram_stack(gl_par, perm_k[km], phase_k[km], d_spin_k[km], is_trs_k[km], ns, m)[0])

    def _child_bars(kq_col, kinv_col):
        if nq_local == 1:
            qe, qde = qqd_all[0, 0][None, :, None, :], qqd_all[0, 1][None, :, None, :]
            glm = _get_l_child(kinv_col[0])
            grp, gop = _get_ro_child(kq_col[0])
            return _accum_bars_step(z_bars, qe, qde, glm, grp, gop, plan)

        def acc(b_cur, b):
            qqd_i, kp, km = b
            qe, qde = qqd_i[0][None, :, None, :], qqd_i[1][None, :, None, :]
            glm = _get_l_child(km)
            grp, gop = _get_ro_child(kp)
            return _accum_bars_step(b_cur, qe, qde, glm, grp, gop, plan), None

        bars, _ = lax.scan(acc, z_bars, (qqd_all, kq_col, kinv_col))
        return bars

    def _pull_parent(p_idx, bar_x):
        if use_nufft:
            return _en.pull_bloch_nufft(
                u_psi_ibz[p_idx], psi_ibz[3][p_idx], u,
                bar_x.reshape(nb * ns, m), x_val=x_ibz[p_idx].reshape(nb * ns, m),
                scale=1.0, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes,
                weights=nufft_weights, ek=ek_ibz[p_idx])
        psi_k, miller_k, live_k, kvec = psi_ibz[0][p_idx], psi_ibz[1][p_idx], psi_ibz[2][p_idx], psi_ibz[3][p_idx]
        ph = _phases_from_tables(miller_k, live_k, ek_ibz[p_idx], tables, g_bounds)
        return _pull_psi_one(psi_k, miller_k, kvec, ph, bar_x)

    if orbit_grad:
        if stream_k:
            def accum_stream(bx_acc, a):
                ik, kq_col, kinv_col = a
                p_idx = k_to_ibz[ik]
                bars = _child_bars(kq_col, kinv_col)
                inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
                bars_p = _fold_gram_bars(bars, inv_p, ph_k, ds_k, tr_k, ns, m)
                bx_p = _fold_x_bar_one(xb_k[ik], inv_p, ph_k, ds_k, tr_k)
                bar_ik = _apply_gram_bars(bars_p, x_ibz[p_idx], plan, xb_k=bx_p)
                return bx_acc.at[p_idx].add(bar_ik), None

            bx_tot, _ = lax.scan(accum_stream, jnp.zeros_like(x_ibz), (jnp.arange(nk, dtype=jnp.int32), kq_t, kinv_t))
            grad, _ = lax.scan(lambda g, p: (g + _pull_parent(p, bx_tot[p]), None),
                               jnp.zeros((m, 3), jnp.float64), jnp.arange(nk_ibz, dtype=jnp.int32))
            return grad

        z_bg = jnp.zeros((nk_ibz, plan.n_u, ns, m, ns, m), x_ibz.dtype)
        z_bx = jnp.zeros_like(x_ibz)

        def accum_child(carry, a):
            bg_acc, bx_acc = carry
            ik, kq_col, kinv_col = a
            p_idx = k_to_ibz[ik]
            bars = _child_bars(kq_col, kinv_col)
            inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
            bars_p = _fold_gram_bars(bars, inv_p, ph_k, ds_k, tr_k, ns, m)
            bx_p = _fold_x_bar_one(xb_k[ik], inv_p, ph_k, ds_k, tr_k)
            return (bg_acc.at[p_idx].add(bars_p), bx_acc.at[p_idx].add(bx_p)), None

        (bg_tot, bx_tot), _ = lax.scan(
            accum_child, (z_bg, z_bx), (jnp.arange(nk, dtype=jnp.int32), kq_t, kinv_t))

        def pull_parent(grad, p_idx):
            bar_x = _apply_gram_bars(bg_tot[p_idx], x_ibz[p_idx], plan, xb_k=bx_tot[p_idx])
            return grad + _pull_parent(p_idx, bar_x), None

        grad, _ = lax.scan(pull_parent, jnp.zeros((m, 3), jnp.float64), jnp.arange(nk_ibz, dtype=jnp.int32))
        return grad

    # Exact unconstrained (M, 3) gradient: rotate each child's parent pullback by R_k^T and un-permute by perm_k
    def step_child(grad, a):
        ik, kq_col, kinv_col = a
        p_idx = k_to_ibz[ik]
        bars = _child_bars(kq_col, kinv_col)
        inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
        bars_p = _fold_gram_bars(bars, inv_p, ph_k, ds_k, tr_k, ns, m)
        bx_p = _fold_x_bar_one(xb_k[ik], inv_p, ph_k, ds_k, tr_k)
        bar_x = _apply_gram_bars(bars_p, x_ibz[p_idx], plan, xb_k=bx_p)
        g_par = _pull_parent(p_idx, bar_x)
        return grad + g_par[perm_k[ik]] @ R_k[ik], None

    grad, _ = lax.scan(step_child, jnp.zeros((m, 3), jnp.float64), (jnp.arange(nk, dtype=jnp.int32), kq_t, kinv_t))
    return grad


def _fast_q_loop(x, grams, kq, c, w, wv, wx, plan: _WindowPlan, ridge_rel: float, stream_k: bool = False):
    """Per-q scan: forward Gram/b, batched Cholesky solve-adjoint, b-adjoint into ``xb``."""
    def one_q(xb, a):
        kq_row, c_q, w_q = a
        g, gd, bm, bdm, t_occ, t_vir = _q_forward(x, grams, kq_row, c_q, plan, stream_k=stream_k)
        cap_v, cap_x, q, qd, bb, bdb = _solve_adjoint(g, gd, bm, bdm, w_q * wv, w_q * wx, ridge_rel)
        xb = _b_adjoint(xb, x, kq_row, c_q, t_occ, t_vir, bb, bdb, plan)
        return xb, (w_q * cap_v, w_q * cap_x, jnp.stack([q, qd], axis=0))

    z_xb = jnp.zeros_like(x)
    if kq.shape[0] == 1:
        xb, (cv0, cx0, qqd0) = one_q(z_xb, (kq[0], c[0], w[0]))
        return xb, (cv0[None], cx0[None], qqd0[None])
    return lax.scan(one_q, z_xb, (kq, c, w))


def _fast_q_loop_ibz(x_ibz, grams_ibz, kq, c, w, wv, wx, plan: _WindowPlan, ridge_rel: float,
                     k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k,
                     x_full=None, grams_full=None, stream_k: bool = False):
    """IBZ per-q scan reusing hoisted ``x_full`` / ``grams_full`` whenever available."""
    if x_full is not None and (grams_full is not None or stream_k):
        return _fast_q_loop(x_full, grams_full, kq, c, w, wv, wx, plan, ridge_rel, stream_k=stream_k)

    nk = kq.shape[1]
    nb, ns, m = x_ibz.shape[1], x_ibz.shape[2], x_ibz.shape[3]
    z_xb = jnp.zeros((nk, nb, ns, m), x_ibz.dtype)

    def one_q(xb, a):
        kq_row, c_q, w_q = a
        g, gd, bm, bdm, t_occ, t_vir = _q_forward_ibz(
            x_ibz, grams_ibz, kq_row, c_q, plan, k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k,
            x_full=x_full, grams_full=grams_full, stream_k=stream_k)
        cap_v, cap_x, q, qd, bb, bdb = _solve_adjoint(g, gd, bm, bdm, w_q * wv, w_q * wx, ridge_rel)
        xb = _b_adjoint_ibz(
            xb, x_ibz, kq_row, c_q, t_occ, t_vir, bb, bdb, plan,
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k, x_full=x_full)
        return xb, (w_q * cap_v, w_q * cap_x, jnp.stack([q, qd], axis=0))

    if kq.shape[0] == 1:
        xb, (cv0, cx0, qqd0) = one_q(z_xb, (kq[0], c[0], w[0]))
        return xb, (cv0[None], cx0[None], qqd0[None])
    return lax.scan(one_q, z_xb, (kq, c, w))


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


def load_psi_resident(read_psi_G, n_k: int, shape, mesh):
    """Pull ``psi(G)`` of every k onto every device of ``mesh`` once via ``io_callback(read_psi_G)``."""
    sds = jax.ShapeDtypeStruct(tuple(int(a) for a in shape), jnp.complex128)
    fetch = lambda k: np.asarray(read_psi_G(int(k)), dtype=np.complex128)

    def body():
        return lax.map(lambda k: io_callback(fetch, sds, k, ordered=False), jnp.arange(n_k, dtype=jnp.int32))

    return jax.jit(shard_map(body, mesh=mesh, in_specs=(), out_specs=PartitionSpec(), check_vma=False))()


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
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1][0]
    return None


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
    by_k = NamedSharding(mesh, PartitionSpec(axes))
    nk = len(problem.live)
    shape = _psi_shape_cached(problem)
    live_np = np.asarray(problem.live, dtype=bool)
    miller_safe = np.where(live_np[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    g_bounds = _g_bounds_from_miller(miller_safe, live_np)
    kpad = int(nk_pad) - nk
    psi_rep = _resident_psi_cached(problem, mesh)
    if psi_rep is not None:
        if kpad > 0:
            psi_pad = jax.jit(
                lambda a: jnp.pad(a, ((0, kpad), (0, 0), (0, 0), (0, 0))), out_shardings=by_k)(psi_rep)
        else:
            psi_pad = device_put_process_local(psi_rep, by_k)
    else:
        sds = jax.ShapeDtypeStruct(shape, jnp.complex128)
        zero_k = np.zeros(shape, dtype=np.complex128)
        fetch = lambda k: (np.asarray(problem.read_psi_G(int(k)), dtype=np.complex128) if int(k) < nk else zero_k)
        ks_d = device_put_process_local(np.arange(nk_pad, dtype=np.int32), by_k)

        def body(ks_loc):
            return lax.map(lambda k: io_callback(fetch, sds, k, ordered=False), ks_loc)

        psi_pad = jax.jit(shard_map(
            body, mesh=mesh, in_specs=(PartitionSpec(axes),), out_specs=PartitionSpec(axes), check_vma=False))(ks_d)

    tables = tuple(
        device_put_process_local(np.ascontiguousarray(_pad0_np(np.asarray(a, dt), kpad)), by_k)
        for a, dt in ((miller_safe, np.int32), (live_np, bool), (problem.kpts, np.float64))
    )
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
    c_all = np.stack([np.asarray(problem.read_psi_G(ik), dtype=np.complex128) for ik in range(nk)], axis=0)
    live_np = np.asarray(problem.live, dtype=bool)
    miller_np = np.asarray(problem.miller, dtype=np.int32)
    u_all = _prepare_psi_nufft_grids(c_all, miller_np, live_np, g_bounds, w=nufft_w, sigma=nufft_sigma)
    dummy_m = np.zeros((nk, 1, 3), dtype=np.int32)
    dummy_l = np.ones((nk, 1), dtype=bool)
    kpts_np = np.asarray(problem.kpts, dtype=np.float64)
    axes = tuple(mesh.axis_names)
    sh = NamedSharding(mesh, PartitionSpec() if mode == "q" else PartitionSpec(axes))
    kpad = 0 if mode == "q" else (int(nk_pad) - nk)
    pack = tuple(device_put_process_local(np.ascontiguousarray(_pad0_np(a, kpad)), sh)
                 for a in (u_all, dummy_m, dummy_l, kpts_np))
    _NUFFT_FULL[key] = (problem.read_psi_G, pack)
    return pack


def _q_side(problem: RefineProblem, mesh):
    """1-slot ``(kq, kinv, kq_t, kinv_t, c_kf, w, n_q)`` sharded on q (and k-transposed tables for ``shard_mode='k'``)."""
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
    nk_pad = -(-n_k // n_dev) * n_dev
    kpad = nk_pad - n_k
    sel = np.concatenate([np.arange(n_q), np.zeros((-n_q) % n_dev, np.int64)])
    w = np.concatenate([np.asarray(problem.q_weight, np.float64), np.zeros(len(sel) - n_q)])
    kinv = k_minus_q(kq)
    kq_sel = kq[sel]
    kinv_sel = kinv[sel]
    by_q = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), by_q)
    c = problem.couplings
    # Store c_kf in (nq_pad, nk, B, P, L) layout so [:no] and [no:] are zero-copy contiguous leading-axis slices!
    if isinstance(c, jax.Array) and getattr(c.sharding, "mesh", None) == mesh:
        if ("pad_q_kf_bpl", mesh) not in _PROGRAMS:
            _PROGRAMS["pad_q_kf_bpl", mesh] = jax.jit(
                lambda a, i: jnp.transpose(a[i], (0, 2, 4, 1, 3)), out_shardings=by_q)
        c_kf = _PROGRAMS["pad_q_kf_bpl", mesh](c, device_put_process_local(sel.astype(np.int32), rep))
    else:
        c_kf = put(np.transpose(np.asarray(c, np.complex128)[sel], (0, 2, 4, 1, 3)))
    kq_t = _pad0_np(np.ascontiguousarray(kq_sel.T), kpad)
    kinv_t = _pad0_np(np.ascontiguousarray(kinv_sel.T), kpad)
    entry = (put(kq_sel), put(kinv_sel), put(kq_t), put(kinv_t), c_kf, put(w), n_q)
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
        if psi_rep is not None:
            c_p = np.asarray(psi_rep.addressable_data(0))[p_idx]
        else:
            c_p = np.stack([np.asarray(problem.read_psi_G(int(ik)), dtype=np.complex128) for ik in p_idx], axis=0)
        u_p = _prepare_psi_nufft_grids(c_p, miller_p, live_p, g_bounds, w=nufft_w, sigma=nufft_sigma)
        dummy_m = np.zeros((tbl.nk_ibz, 1, 3), dtype=np.int32)
        dummy_l = np.ones((tbl.nk_ibz, 1), dtype=bool)
        psi_ibz = tuple(device_put_process_local(a, rep) for a in (u_p, dummy_m, dummy_l, kpts_p))
    else:
        if psi_rep is not None:
            p_d = device_put_process_local(p_idx, rep)
            psi_p = jax.jit(lambda a, i: a[i], out_shardings=rep)(psi_rep, p_d)
        else:
            shape = _psi_shape_cached(problem)
            sds = jax.ShapeDtypeStruct(shape, jnp.complex128)
            fetch = lambda k: np.asarray(problem.read_psi_G(int(k)), dtype=np.complex128)
            p_d = device_put_process_local(p_idx, rep)

            def body(p_loc):
                return lax.map(lambda k: io_callback(fetch, sds, k, ordered=False), p_loc)

            psi_p = jax.jit(shard_map(
                body, mesh=mesh, in_specs=(PartitionSpec(),), out_specs=PartitionSpec(), check_vma=False))(p_d)
        psi_ibz = (psi_p,) + tuple(device_put_process_local(a, rep) for a in (miller_p, live_p, kpts_p))
    meta_dev = tuple(
        device_put_process_local(a, rep)
        for a in (tbl.k_to_ibz, tbl.R_k, tbl.tau_k, tbl.k_parent_vec, tbl.is_trs, tbl.D_spin)
    )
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
    nufft_beta = _en.default_beta(nufft_w, nufft_sigma)

    if shard_mode == "q":
        def body_q(rows, lattice, psi_pack, kq, kinv, c_kf, w):
            u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
            norm_v, norm_x = _norms_ordered(c_kf, w, plan.no, c_axes)
            wv = -0.5 / norm_v
            wx = (-0.5 / norm_x) if plan.no > 0 else jnp.zeros_like(wv)
            if use_nufft:
                u_psi = psi_pack[0]
                x, nufft_weights, ek = _eval_psi_nufft_all(
                    u_psi, psi_pack[3], u, nb, ns, nufft_w, nufft_beta, chunk_bytes)
                tables = None
            else:
                u_psi, nufft_weights = None, None
                x, tables, ek = _eval_psi_all(psi_pack, rows, lattice, g_bounds)
            grams = None if stream_k else lax.map(lambda x_k: _gram_windows_stack(x_k, plan), x)
            xb, (cv, cx, qqd_all) = _fast_q_loop(x, grams, kq, c_kf, w, wv, wx, plan, ridge_rel, stream_k=stream_k)
            grad = _gram_adjoint_pull(
                u, psi_pack, x, grams, xb, qqd_all, kq.T, kinv.T, plan,
                tables=tables, ek=ek, g_bounds=g_bounds, stream_k=stream_k,
                u_psi=u_psi, nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes,
                nufft_weights=nufft_weights)
            cap_v, cap_x, grad = _pack_ordered_psum(jnp.sum(cv), jnp.sum(cx), grad, c_axes)
            j_v = 1.0 - cap_v / norm_v
            j_x = (1.0 - cap_x / norm_x) if plan.no > 0 else jnp.zeros_like(j_v)
            return 0.5 * (j_v + j_x), j_v, j_x, grad

        fn = jax.jit(shard_map(
            body_q, mesh=mesh,
            in_specs=(rep, rep, (rep, rep, rep, rep), by_all, by_all, by_all, by_all),
            out_specs=(rep, rep, rep, rep), check_vma=False))
    else:
        def body_k(rows, lattice, psi_loc, kq, kq_t_loc, kinv_t_loc, c_kf, w):
            u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
            norm_v, norm_x = _norms_ordered(c_kf, w, plan.no, c_axes)
            wv = -0.5 / norm_v
            wx = (-0.5 / norm_x) if plan.no > 0 else jnp.zeros_like(wv)
            if use_nufft:
                u_psi_loc = psi_loc[0]
                x_loc, nufft_weights, ek_loc = _eval_psi_nufft_all(
                    u_psi_loc, psi_loc[3], u, nb, ns, nufft_w, nufft_beta, chunk_bytes)
                tables = None
            else:
                u_psi_loc, nufft_weights = None, None
                x_loc, tables, ek_loc = _eval_psi_all(psi_loc, rows, lattice, g_bounds)
            x = lax.all_gather(x_loc, c_axes, axis=0, tiled=True)[:nk] if c_axes else x_loc
            if stream_k:
                grams = None
            else:
                g_loc = lax.map(lambda x_k: _gram_windows_stack(x_k, plan), x_loc)
                grams = lax.all_gather(g_loc, c_axes, axis=0, tiled=True)[:nk] if c_axes else g_loc
            xb, (cv, cx, qqd_loc) = _fast_q_loop(x, grams, kq, c_kf, w, wv, wx, plan, ridge_rel, stream_k=stream_k)
            qqd_full = lax.all_gather(qqd_loc, c_axes, axis=0, tiled=True) if c_axes else qqd_loc
            if c_axes:
                xb_pad = xb if nk_pad == nk else jnp.pad(xb, ((0, nk_pad - nk), (0, 0), (0, 0), (0, 0)))
                xb_loc = ordered_psum_scatter(xb_pad, c_axes, scatter_dimension=0, tiled=True)
            else:
                xb_loc = xb
            grad = _gram_adjoint_pull(
                u, psi_loc, x_loc, grams, xb_loc, qqd_full, kq_t_loc, kinv_t_loc, plan,
                tables=tables, ek=ek_loc, g_bounds=g_bounds, stream_k=stream_k, x_full=x,
                u_psi=u_psi_loc, nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes,
                nufft_weights=nufft_weights)
            cap_v, cap_x, grad = _pack_ordered_psum(jnp.sum(cv), jnp.sum(cx), grad, c_axes)
            j_v = 1.0 - cap_v / norm_v
            j_x = (1.0 - cap_x / norm_x) if plan.no > 0 else jnp.zeros_like(j_v)
            return 0.5 * (j_v + j_x), j_v, j_x, grad

        fn = jax.jit(shard_map(
            body_k, mesh=mesh,
            in_specs=(rep, rep, (by_all, by_all, by_all, by_all), by_all, by_all, by_all, by_all, by_all),
            out_specs=(rep, rep, rep, rep), check_vma=False))

    _PROGRAMS[key] = fn
    return fn


def _program_ibz(mesh, plan: _WindowPlan, ridge_rel: float, g_bounds,
                 stream_k: bool, hoist_x: bool, hoist_grams: bool, orbit_grad: bool,
                 use_nufft: bool, nb: int, ns: int, nufft_w: int, nufft_sigma: float, chunk_bytes: int):
    """Cached IBZ-reduced jitted mesh program with hoisted ``x_full`` / ``grams_full`` and stacked fold."""
    key = ("ibz", mesh, plan, float(ridge_rel), tuple(g_bounds), bool(stream_k), bool(hoist_x),
           bool(hoist_grams), bool(orbit_grad), bool(use_nufft), int(nb), int(ns),
           int(nufft_w), float(nufft_sigma), int(chunk_bytes))
    if key in _PROGRAMS:
        return _PROGRAMS[key]

    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    nufft_beta = _en.default_beta(nufft_w, nufft_sigma)

    def body_ibz(rows, lattice, psi_ibz, ibz_meta, perm_k, inv_perm_k, kq, kinv, c_rot, w):
        k_to_ibz, R_k, tau_k, k_parent_vec, is_trs_k, d_spin_k = ibz_meta
        u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
        m = rows.shape[0]
        norm_v, norm_x = _norms_ordered(c_rot, w, plan.no, c_axes)
        wv = -0.5 / norm_v
        wx = (-0.5 / norm_x) if plan.no > 0 else jnp.zeros_like(wv)
        phase_k = _ibz_phases(u, R_k, tau_k, k_parent_vec, is_trs_k, perm_k)
        if use_nufft:
            u_psi_ibz = psi_ibz[0]
            x_ibz, nufft_weights, ek_ibz = _eval_psi_nufft_all(
                u_psi_ibz, psi_ibz[3], u, nb, ns, nufft_w, nufft_beta, chunk_bytes)
            tables = None
        else:
            u_psi_ibz, nufft_weights = None, None
            x_ibz, tables, ek_ibz = _eval_psi_all(psi_ibz, rows, lattice, g_bounds)
        grams_ibz = None if stream_k else lax.map(lambda x_k: _gram_windows_stack(x_k, plan), x_ibz)

        # Wave 12 Fix #2: hoist x_full (and grams_full when within HBM budget) ONCE before q-loop
        if hoist_x:
            x_full = lax.map(
                lambda a: _unfold_x_one(x_ibz[a[0]], a[1], a[2], a[3], a[4]),
                (k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k))
        else:
            x_full = None
        if hoist_grams and not stream_k:
            grams_full = lax.map(
                lambda a: _unfold_gram_stack(grams_ibz[a[0]], a[1], a[2], a[3], a[4], ns, m),
                (k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k))
        else:
            grams_full = None

        xb_k, (cv, cx, qqd_all) = _fast_q_loop_ibz(
            x_ibz, grams_ibz, kq, c_rot, w, wv, wx, plan, ridge_rel,
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k,
            x_full=x_full, grams_full=grams_full, stream_k=stream_k)
        grad = _gram_adjoint_pull_ibz(
            u, psi_ibz, x_ibz, grams_ibz, xb_k, qqd_all, kq.T, kinv.T, plan,
            k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k,
            tables=tables, ek_ibz=ek_ibz, g_bounds=g_bounds, grams_full=grams_full,
            stream_k=stream_k, orbit_grad=orbit_grad,
            u_psi_ibz=u_psi_ibz, nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes,
            nufft_weights=nufft_weights)
        cap_v, cap_x, grad = _pack_ordered_psum(jnp.sum(cv), jnp.sum(cx), grad, c_axes)
        j_v = 1.0 - cap_v / norm_v
        j_x = (1.0 - cap_x / norm_x) if plan.no > 0 else jnp.zeros_like(j_v)
        return 0.5 * (j_v + j_x), j_v, j_x, grad

    ibz_spec = (rep, rep, rep, rep, rep, rep)
    fn = jax.jit(shard_map(
        body_ibz, mesh=mesh,
        in_specs=(rep, rep, (rep, rep, rep, rep), ibz_spec, rep, rep, by_all, by_all, by_all, by_all),
        out_specs=(rep, rep, rep, rep), check_vma=False))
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

    # Check IBZ symmetry fast-path when sym_group is supplied and points are orbit-closed
    tbl = _get_ibz_table(problem, ibz_tol) if ibz else None
    if tbl is not None:
        u_np = rows_np.astype(np.float64) / lat_np.astype(np.float64)[None, :]
        perms = _ibz_perms_dev(tbl, u_np, mesh)
    else:
        perms = None

    if tbl is not None and perms is not None:
        live_np = np.asarray(problem.live, dtype=bool)
        g_bounds = _g_bounds_from_miller(problem.miller, live_np)
        nb, ns, ng = _psi_shape_cached(problem)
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
        j, j_v, j_x, grad = (np.asarray(o.addressable_data(0)) for o in out)
        return RefineValue(float(j), float(j_v), float(j_x), grad.astype(np.float64))

    # Full-BZ path (q-sharded or k+q-sharded)
    nb, ns, ng = _psi_shape_cached(problem)
    psi_bytes = nk * nb * ns * ng * 16 + int(np.asarray(problem.miller).nbytes)
    mode = _choose_shard_mode(shard_mode, n_dev, n_q, nk, psi_bytes, budget)
    if mode == "q":
        psi_pack, g_bounds, _ = _resident(problem, mesh)
    else:
        psi_pack, g_bounds, _ = _resident_k_sharded(problem, mesh, nk_pad)

    use_nufft = _should_use_nufft_psi(
        nk, nb, ns, ng, g_bounds, n_dev, mode, budget,
        use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
    if use_nufft:
        psi_pack = _nufft_pack_full(problem, mesh, mode, nk_pad, g_bounds, nufft_w, nufft_sigma)

    stream_now = _should_stream_k(nk, plan.n_u, ns, m, budget, stream_k=stream_k)
    prog = _program_full(
        mesh, nk, nk_pad, plan, float(problem.ridge_rel), g_bounds,
        mode, stream_now, use_nufft, nb, ns, nufft_w, nufft_sigma, chunk_bytes)
    if mode == "q":
        out = prog(rows_d, lat_d, psi_pack, kq_d, kinv_d, c_kf_d, w_d)
    else:
        out = prog(rows_d, lat_d, psi_pack, kq_d, kq_t_d, kinv_t_d, c_kf_d, w_d)
    j, j_v, j_x, grad = (np.asarray(o.addressable_data(0)) for o in out)
    return RefineValue(float(j), float(j_v), float(j_x), grad.astype(np.float64))


# ── Variable-projection Gauss-Newton Hessian (Wave 11 Fix #4 cached psi + Wave 12/13 batched solves & GEMMs) ───────
def _pull_hess_blocks_all(h6_pair, k_jac, orbit_idx, var_pos, n_rep: int):
    """Exact block-sparse ``sum_{a,b} J_a^T H_{ab} J_b`` for BOTH ``(Hv, Hx)`` in 6 ``segment_sum``s total.

    ``h6_pair`` has shape ``(2, 6, M, M)`` storing the 6 upper-triangular spatial blocks ``_UPPER_PAIRS``
    for ``(Hv, Hx)``. Expands the symmetric ``(2, 3, 3, M, M)`` tensor (``H_{ba} = H_{ab}^T``) and pulls back
    left and right orbit Jacobians in ONE call outside the ``q``-scan (eliminating ``72 * nq`` ``segment_sum``s).
    """
    # Expand (2, 6, M, M) -> (2, 3, 3, M, M) with H_{b, a} = H_{a, b}^T for a < b
    h00, h01, h02, h11, h12, h22 = (h6_pair[:, i] for i in range(6))
    h10 = jnp.swapaxes(h01, -2, -1)
    h20 = jnp.swapaxes(h02, -2, -1)
    h21 = jnp.swapaxes(h12, -2, -1)
    h_full = jnp.stack([
        jnp.stack([h00, h01, h02], axis=1),
        jnp.stack([h10, h11, h12], axis=1),
        jnp.stack([h20, h21, h22], axis=1),
    ], axis=1)                                                                  # (2, 3, 3, M, M) = (t, a, b, mu, nu)

    # Left pass: contract a with k_jac[mu, a, k1] and segment_sum mu -> o1 (3 segment_sums total)
    s_cols = []
    for k1 in (0, 1, 2):
        # Sum over a in {0, 1, 2}: w_l[mu, t, b, nu] -> (M, 2, 3, M)
        w_l = jnp.einsum("ma,tabmn->mtbn", k_jac[:, :, k1], h_full)
        s_cols.append(jax.ops.segment_sum(w_l, orbit_idx, num_segments=n_rep, indices_are_sorted=True))
    # (n_rep, 3, 2, 3, M) -> select active var_pos -> (nf, 2, 3, M) -> (M, 2, 3, nf)
    s_mat = jnp.stack(s_cols, axis=1).reshape(3 * n_rep, 2, 3, -1)[var_pos]     # (nf, 2, 3, M)

    # Right pass: contract b with k_jac[nu, b, k2] and segment_sum nu -> o2 (3 segment_sums total)
    b_cols = []
    for k2 in (0, 1, 2):
        # Sum over b in {0, 1, 2}: w_r[nu, t, nf] -> (M, 2, nf)
        w_r = jnp.einsum("nb,ftbn->ntf", k_jac[:, :, k2], s_mat)
        b_cols.append(jax.ops.segment_sum(w_r, orbit_idx, num_segments=n_rep, indices_are_sorted=True))
    # (n_rep, 3, 2, nf) -> select var_pos -> (nf_col, 2, nf_row) -> (2, nf_row, nf_col)
    h_red = jnp.stack(b_cols, axis=1).reshape(3 * n_rep, 2, -1)[var_pos]
    return jnp.transpose(h_red, (1, 2, 0))                                      # (2, nf, nf)


def _gn_10blocks_seg(y4_seg):
    """Compute all 10 unique Hermitian Gram blocks ``((0..3,0), (1,1..3), (2,2..3), (3,3))`` in 4 wide GEMMs.

    ``y4_seg`` has shape ``(4, B_seg, nsm)``. Output shape is ``(10, nsm, nsm)`` with ZERO extra FLOPs vs 10 GEMMs.
    """
    nsm = y4_seg.shape[2]
    # 4 blocks (0..3, 0): (4*nsm, B_seg) @ (B_seg, nsm) -> (4, nsm, nsm)
    b0 = jnp.conj(lax.dot_general(jnp.conj(y4_seg), y4_seg[0], (((1,), (0,)), ((), ()))))
    # 3 blocks (1, 1..3): compute conj(y4[1:4]) @ y4[1] -> (3, nsm, nsm) = (y4[1..3], y4[1])^T, then transpose
    # Or directly (nsm, B) @ (B, 3*nsm) via dot_general -> (nsm, 3, nsm)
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
        s10 = _gn_10blocks_seg(y4_m[:, lo:hi])                                  # (10, nsm, nsm)
        for slot in slots:
            out[slot] = s10 if out[slot] is None else (out[slot] + s10)
    z = jnp.zeros((10, nsm, nsm), y4.dtype)
    return jnp.stack([z if o is None else o for o in out], axis=1).reshape(10, plan.n_u, ns, m, ns, m)


def _gn_kernel(mesh, plan: _WindowPlan, ridge_rel: float, g_bounds, stream_k: bool, n_rep: int):
    """Cached mesh-sharded Gauss-Newton Hessian kernel (4-GEMM 10-block hoist, vectorized 6-pair, batched 18-GEMM)."""
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    key = (mesh, plan, float(ridge_rel), tuple(g_bounds), bool(stream_k), int(n_rep))
    if key in _GN_KERNELS:
        return _GN_KERNELS[key]

    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r = l1 - l0, r1 - r0
    ua_np = np.array([a for a, _ in _UPPER_PAIRS], dtype=np.int32)
    ub_np = np.array([b for _, b in _UPPER_PAIRS], dtype=np.int32)

    def body(rows, lattice, psi_pack, k_jac, orbit_idx, var_pos, kq_loc, c_kf_loc, w_loc):
        psi_c, miller, live, kpts = psi_pack
        nk, nb, ns, _ = psi_c.shape
        m = rows.shape[0]
        nsm = ns * m
        nf = var_pos.shape[0]
        norm_v, norm_x = _norms_ordered(c_kf_loc, w_loc, plan.no, c_axes)
        u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
        tables = _phase_tables_1d(rows, lattice, g_bounds)
        ek = jnp.exp((2j * jnp.pi) * (kpts @ u.T))

        def eval_psi4(a):
            cg, gk, lv, kv, ekk = a
            ph = _phases_from_tables(gk, lv, ekk, tables, g_bounds)
            gvec_k = gk.astype(jnp.float64) + kv[None, :]
            dph = (2j * jnp.pi) * (gvec_k[:, :, None] * ph[:, None, :])
            ph4 = jnp.concatenate([ph[:, None, :], dph], axis=1).reshape(cg.shape[-1], 4 * m)
            out = _pin_rm(cg.reshape(-1, cg.shape[-1]) @ ph4).reshape(nb, ns, 4, m)
            return jnp.transpose(out, (2, 0, 1, 3))                               # (4, nb, ns, M)

        x4 = lax.map(eval_psi4, (psi_c, miller, live, kpts, ek))
        g10 = None if stream_k else lax.map(lambda y4: _gn_10blocks_stack(y4, plan), x4)

        idx = jnp.arange(m)
        ua_j, ub_j = jnp.asarray(ua_np), jnp.asarray(ub_np)
        P4 = lambda a, b: jnp.sum(jnp.conj(a) * b, axis=(-4, -2))
        npr = c_kf_loc.shape[3]
        z_g = jnp.zeros((m, m), psi_c.dtype)
        z_e = jnp.zeros((3, m, m), psi_c.dtype)
        z_d = jnp.zeros((6, m, m), psi_c.dtype)
        z_b = jnp.zeros((npr, m), psi_c.dtype)

        def one_q(acc_h, qa):
            kq_row, c_q, w_q = qa

            def one_k(acc, ka):
                ik, kp, c_k = ka
                if stream_k:
                    ml = x4[ik].reshape(4, nb, nsm)[:, l0:l1]
                    gl = _gn_10blocks_seg(ml).reshape(10, ns, m, ns, m)
                    gro = _gn_10blocks_stack(x4[kp], plan)
                    gr = gro[:, plan.idx_r]
                    go = gro[:, plan.idx_o] if plan.idx_o >= 0 else jnp.zeros_like(gr)
                else:
                    gl = g10[ik, :, plan.idx_l]
                    gr = g10[kp, :, plan.idx_r]
                    go = g10[kp, :, plan.idx_o] if plan.idx_o >= 0 else jnp.zeros_like(gr)

                G = P4(gl[0], gr[0])
                Gd = P4(gl[0], go[0])
                E = P4(gl[1:4], gr[0:1]) + P4(gl[0:1], gr[1:4])
                Ed = P4(gl[1:4], go[0:1]) + P4(gl[0:1], go[1:4])
                gl_h = jnp.conj(jnp.transpose(gl[1:4], (0, 3, 4, 1, 2)))
                gr_h = jnp.conj(jnp.transpose(gr[1:4], (0, 3, 4, 1, 2)))
                go_h = jnp.conj(jnp.transpose(go[1:4], (0, 3, 4, 1, 2)))
                gl_da, gr_da, go_da = gl[1:4][ua_j], gr[1:4][ua_j], go[1:4][ua_j]
                gl_hb, gr_hb, go_hb = gl_h[ub_j], gr_h[ub_j], go_h[ub_j]
                Dm_u = P4(gl[4:10], gr[0:1]) + P4(gl_da, gr_hb) + P4(gl_hb, gr_da) + P4(gl[0:1], gr[4:10])
                Dd_u = P4(gl[4:10], go[0:1]) + P4(gl_da, go_hb) + P4(gl_hb, go_da) + P4(gl[0:1], go[4:10])

                fr = x4[kp, 0, r0:r1].reshape(nb_r, nsm)
                t = _pin_rm(lax.dot_general(
                    c_k.reshape(nb_r, npr * nl), fr, (((0,), (0,)), ((), ())))).reshape(npr, nl, ns, m)
                bk = jnp.sum(jnp.conj(x4[ik, 0, l0:l1])[None] * t, axis=(1, 2))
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
            # Wave 12 Fix #3: batch [bm, e_rhs] into 2 triangular solves instead of 4!
            e_rhs = jnp.conj(jnp.transpose(E, (2, 0, 1))).reshape(m, 3 * m)
            sol_all = cs(jnp.concatenate([bm, e_rhs], axis=1))
            a_sol = sol_all[:, :npr]
            F = jnp.conj(jnp.transpose(sol_all[:, npr:].reshape(m, 3, m), (1, 2, 0)))
            W = _pin_rm(jnp.conj(a_sol) @ a_sol.T)
            Eh = jnp.conj(jnp.transpose(E, (0, 2, 1)))
            Edh = jnp.conj(jnp.transpose(Ed, (0, 2, 1)))
            Fh = jnp.conj(jnp.transpose(F, (0, 2, 1)))
            # Wave 13: algebraic factor Mh = gd @ Fh - Edh cuts 6 (M, M) GEMMs, and 1 batched (18, M, M) GEMM
            # replaces 24 serial GEMMs per q!
            Mh = jnp.einsum("ij,bjk->bik", gd, Fh) - Edh
            lhs18 = jnp.concatenate([F[ua_j], Ed[ua_j], F[ua_j]], axis=0)
            rhs18 = jnp.concatenate([Eh[ub_j], Fh[ub_j], Mh[ub_j]], axis=0)
            prod18 = lax.dot_general(lhs18, rhs18, (((2,), (1,)), ((0,), (0,))))
            hv_all = 2.0 * jnp.real(W[None] * (Dm_u - prod18[0:6]))
            hx_all = 2.0 * jnp.real(W[None] * (Dd_u - prod18[6:12] + prod18[12:18]))
            return (acc_h[0] + w_q * hv_all, acc_h[1] + w_q * hx_all), None

        zh6 = jnp.zeros((6, m, m), jnp.float64)
        (hv6, hx6), _ = lax.scan(one_q, (zh6, zh6), (kq_loc, c_kf_loc, w_loc))
        # Pull back orbit Jacobians ONCE outside the q-scan (6 segment_sums total instead of 72 * nq_loc!)
        stacked = _pull_hess_blocks_all(jnp.stack([hv6, hx6], axis=0), k_jac, orbit_idx, var_pos, n_rep)
        if c_axes:
            stacked = ordered_psum(stacked, c_axes)
        return stacked[0] / norm_v, (stacked[1] / norm_x if plan.no > 0 else jnp.zeros_like(stacked[1]))

    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    fn = jax.jit(shard_map(
        body, mesh=mesh,
        in_specs=(rep, rep, (rep, rep, rep, rep), rep, rep, rep, by_all, by_all, by_all),
        out_specs=(rep, rep), check_vma=False))
    _GN_KERNELS[key] = fn
    return fn


def gn_hessian(problem: RefineProblem, rows, lattice, Rinv, tau, avec, *, mesh,
               stream_k="auto", parts: bool = False):
    """Variable-projection Gauss-Newton Hessian of ``J = 0.5 (J_v + J_x)`` in the reduced orbit variables.

    Reuses the 1-slot cached device-resident ``psi`` of :func:`_resident` (Wave 11 Fix #4, zero per-call
    D2H/H2D bounce), batches triangular solves (Wave 12 Fix #3), computes only the 10 unique Hermitian
    Gram blocks and 6 upper-triangular spatial blocks, and contracts orbit Jacobians via block-sparse
    ``segment_sum``.
    """
    if stream_k not in ("auto", True, False):
        raise ValueError(f"stream_k must be 'auto', True, or False; got {stream_k!r}")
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
    basis = reduced_basis(projector, avec)                                        # (n_rep, 3, 3)
    active = np.any(basis != 0.0, axis=1)                                         # (n_rep, 3)
    n_rep = int(len(rep_index))
    var_pos = np.flatnonzero(active.reshape(-1)).astype(np.int32)
    # Sort points by orbit_id so segment_sum(indices_are_sorted=True) applies identically to rows
    order = np.argsort(orbit_id, kind="stable")
    rows_ord = rows_np[order].astype(np.int32)
    orbit_ord = orbit_id[order].astype(np.int32)
    k_jac = np.einsum("iab,ibc->iac", Rinv_np[op[order]].astype(np.float64), basis[orbit_ord])

    psi_pack, g_bounds, (_, ns, _) = _resident(problem, mesh)
    kq_d, _, _, _, c_kf_d, w_d, _ = _q_side(problem, mesh)
    nk = len(problem.live)
    m = len(rows_ord)
    plan = _window_plan(problem.left, problem.right, problem.n_occ)
    budget = _rank_hbm_budget_bytes(mesh)
    if stream_k == "auto":
        hoist_bytes = int(nk) * 10 * int(plan.n_u) * (int(ns) * m) ** 2 * 16
        stream_now = hoist_bytes > int(_GN_GRAM4_HBM_FRACTION * budget)
    else:
        stream_now = bool(stream_k)

    rep = NamedSharding(mesh, PartitionSpec())
    kernel = _gn_kernel(mesh, plan, float(problem.ridge_rel), g_bounds, stream_now, n_rep)
    Hv_d, Hx_d = kernel(
        device_put_process_local(rows_ord, rep),
        device_put_process_local(np.asarray(lat, dtype=np.int32), rep),
        psi_pack,
        device_put_process_local(np.ascontiguousarray(k_jac), rep),
        device_put_process_local(orbit_ord, rep),
        device_put_process_local(var_pos, rep),
        kq_d, c_kf_d, w_d,
    )
    Hv = np.asarray(Hv_d.addressable_data(0))
    Hx = np.asarray(Hx_d.addressable_data(0))
    Hv, Hx = 0.5 * (Hv + Hv.T), 0.5 * (Hx + Hx.T)
    H = 0.5 * (Hv + Hx)
    return (H, Hv, Hx) if parts else H
