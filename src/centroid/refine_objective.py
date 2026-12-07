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
  - Wave 19 vectorized roofline closure:
      1. Canonical ``(n_u, ns, ns, M, M)`` Gram layout with separable 1D ``jnp.take`` IBZ unfold/fold
         and byte-bounded batched ``k_blk`` ``jax.vmap`` across wavefunction eval, Gram build, and unfold.
      2. Vectorized wide-batched-GEMM ``_q_forward`` (optional HBM-admitted ``t_occ/t_vir`` reuse) and
         zero-``w_all``, zero-scatter ``_b_adjoint`` via coalesced ``kinv_row`` gather.
      3. Vectorized ``_gram_adjoint_pull`` replacing serial per-k scatters with tiled ``jax.vmap`` +
         ``jax.ops.segment_sum`` and batched parent pullbacks.
      4. Bucketed ``M_pad`` padding in :func:`value_and_grad` (zero XLA recompiles across starts/growth
         rounds) with exact zero-drift ridge/Cholesky masking, plus ``k_hint``-accelerated
         :func:`build_ibz_k_table`.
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
    k_hint : optional ``(irr_idx_k, sym_idx_k)`` hint from ``SymMaps`` to try hinted parent/op first (still verified).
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
    k_hint: tuple | None = None


class RefineValue(NamedTuple):
    """``value`` J (Eq. 5), ``j_v`` (Eq. 3), ``j_x`` (Eq. 4): floats, dimensionless; ``grad (N, 3) float64`` dJ/du
    (crystal), the same on every rank.

    ``band_caps (n_k, L, 3) float64``: per k and left band ``m``, summed over q (weights ``q_weight``), the
    occupied right bands ``n`` and the probes, ``[sum |c|^2, sum |c^|^2, Re sum conj(c) c^]`` with
    ``c^ = C^dag a`` the fitted couplings (:func:`_band_caps`).  With ``Sigma_x`` of ``(m, k)`` proportional to
    ``-sum |c|^2``, column 1 minus column 0 estimates the signed error of its fitted exchange, and
    ``col0 - 2 col2 + col1`` summed over k and m is the numerator of ``J_x``.  With one q per star the rows are
    the exchange sums of ``(m, k)`` only after their mean over the k of each orbit (the sum over a star of q at k
    is the sum over the orbit of k at the representative q).  Bands of one degenerate multiplet are resolved only
    as their sum (the IBZ route rotates the couplings inside multiplets)."""
    value: float
    j_v: float
    j_x: float
    grad: np.ndarray
    band_caps: np.ndarray | None = None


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


_EYE_CACHE = {d: np.eye(d, dtype=np.complex128) for d in range(1, 17)}


def _check_slab_unitary_match(c_child, c_tilde, slabs, tol: float):
    """Check ``c_child = U @ c_tilde`` with block-diagonal unitary ``U`` on ``slabs``; returns block list or ``None``."""
    nb = c_child.shape[0]
    cc_flat = c_child.reshape(nb, -1)
    ct_flat = c_tilde.reshape(nb, -1)
    tol2 = tol * tol
    blocks = []
    for b0, b1 in slabs:
        if b1 <= b0:
            continue
        d = b1 - b0
        if d == 1:
            a0 = cc_flat[b0]
            b0_v = ct_flat[b0]
            na2 = float(np.vdot(a0, a0).real)
            if na2 < 1e-28:
                blocks.append((b0, b1, _EYE_CACHE[1]))
                continue
            u0 = np.vdot(b0_v, a0)
            if abs(u0.real * u0.real + u0.imag * u0.imag - 1.0) > tol:
                return None
            diff = a0 - u0 * b0_v
            err2 = float(np.vdot(diff, diff).real)
            if err2 > tol2 * na2 and np.sqrt(max(err2, 0.0) / na2) > tol:
                return None
            blocks.append((b0, b1, np.array([[u0]], dtype=np.complex128)))
            continue
        a = cc_flat[b0:b1]
        b = ct_flat[b0:b1]
        na2 = float(np.vdot(a, a).real)
        eye = _EYE_CACHE[d] if d in _EYE_CACHE else np.eye(d, dtype=np.complex128)
        if na2 < 1e-28:
            blocks.append((b0, b1, eye))
            continue
        u_blk = a @ b.conj().T
        uu = u_blk @ u_blk.conj().T - eye
        uerr2 = float(np.vdot(uu, uu).real)
        if uerr2 > d * tol2 and np.sqrt(max(uerr2, 0.0) / d) > tol:
            return None
        diff = a - u_blk @ b
        err2 = float(np.vdot(diff, diff).real)
        if err2 > tol2 * na2 and np.sqrt(max(err2, 0.0) / na2) > tol:
            return None
        blocks.append((b0, b1, u_blk))
    return blocks


def build_ibz_k_table(problem: RefineProblem, *, time_reversal: bool = False, tol: float = 1e-10,
                      psi_array=None) -> IBZKTable | None:
    """Build and rigorously verify the IBZ k-point reduction table from ``problem``.

    Verifies every candidate ``(k_child -> k_parent, R_s, tau_s, is_trs)`` against actual plane-wave
    coefficients across every disjoint band slab of ``(left, right, n_occ)`` (refined into degenerate
    energy multiplets when ``problem.energies`` is provided).  Implements Wave 11 Fix #5 compact
    pre-screen (2-8 bands first before touching all ``n_band`` bands), packed int64 G-vector
    ``searchsorted``, cached live-sliced ``psi``, preferred spinor convention memory, and optional
    ``problem.k_hint`` ordering.  Returns ``IBZKTable`` if ``nk_ibz < nk``, else ``None``.
    """
    if problem.sym_group is None:
        return None
    R_all, Rinv_all, tau_all, avec = problem.sym_group
    R_all = np.asarray(R_all, dtype=np.int64)
    R_all_f64 = R_all.astype(np.float64)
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
    c_live_cache: dict[int, np.ndarray] = {}
    c_pre_live_cache: dict[int, np.ndarray] = {}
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
    live_is_prefix = [bool(idx.size == 0 or int(idx[-1]) == idx.size - 1) for idx in live_idx]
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

    def _get_live_k(ik_idx: int) -> np.ndarray:
        arr = c_live_cache.get(ik_idx)
        if arr is None:
            full_k = _get_full_k(ik_idx)
            if live_is_prefix[ik_idx]:
                ng_i = live_idx[ik_idx].size
                arr = full_k if ng_i == ngmax else full_k[:, :, :ng_i]
            else:
                arr = np.ascontiguousarray(full_k[:, :, live_idx[ik_idx]])
            c_live_cache[ik_idx] = arr
        return arr

    def _get_sub_bands(ik_idx: int, b0: int, b1: int) -> np.ndarray:
        if c_pre is not None and c_all_full is None:
            arr = c_pre_live_cache.get(ik_idx)
            if arr is None:
                pk = c_pre[ik_idx]
                if live_is_prefix[ik_idx]:
                    ng_i = live_idx[ik_idx].size
                    arr = pk if ng_i == ngmax else pk[:, :, :ng_i]
                else:
                    arr = np.ascontiguousarray(pk[:, :, live_idx[ik_idx]])
                c_pre_live_cache[ik_idx] = arr
            pos = [band_to_pre[b] for b in range(b0, b1)]
            return arr[pos]
        return _get_live_k(ik_idx)[b0:b1]

    def _apply_spin(d_cand, c_arr):
        return c_arr if ns == 1 else (d_cand @ c_arr)

    t_mat = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.complex128)
    eye_s = np.eye(ns, dtype=np.complex128)
    su2_cache: dict[int, np.ndarray] = {}
    preferred_spin_idx: dict[bool, int] = {}

    def _spin_candidates(s_idx: int, trs_flag: bool):
        if ns == 1:
            return [(0, eye_s)]
        if s_idx not in su2_cache:
            su2_cache[s_idx] = _spinor_su2_from_rot(Rinv_all[s_idx], avec)
        d_su2 = su2_cache[s_idx]
        raw = ([d_su2, np.conj(d_su2.T), eye_s] if not trs_flag
               else [t_mat @ d_su2, t_mat @ np.conj(d_su2.T), t_mat, eye_s])
        cands = list(enumerate(raw))
        pref = preferred_spin_idx.get(trs_flag)
        if pref is not None and 0 < pref < len(cands):
            cands.insert(0, cands.pop(pref))
        return cands

    hint_irr = hint_sym = None
    if problem.k_hint is not None:
        h_irr, h_sym = problem.k_hint
        h_irr = np.asarray(h_irr, dtype=np.int64).reshape(-1)
        h_sym = np.asarray(h_sym, dtype=np.int64).reshape(-1)
        if len(h_irr) == nk and len(h_sym) == nk:
            hint_irr, hint_sym = h_irr, h_sym
    hint_label_to_pslot: dict[int, int] = {}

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

        n_par = len(parent_k)
        p_hint = hint_label_to_pslot.get(int(hint_irr[ik])) if hint_irr is not None else None
        if p_hint is not None and p_hint < n_par:
            p_order = [p_hint] + [p for p in range(n_par) if p != p_hint]
        else:
            p_order = range(n_par)

        for p_slot in p_order:
            p_ik = parent_k[p_slot]
            if el_arr is not None:
                if float(np.max(np.abs(el_arr[ik, :nb] - el_arr[p_ik, :nb]))) > max(1e-4, 100.0 * tol):
                    continue
            k0 = kpts[p_ik]
            g0_vec = g_active[p_ik]
            ng_0 = len(g0_vec)

            for trs_flag in trs_modes:
                sign = -1.0 if trs_flag else 1.0
                k_imgs = sign * np.einsum("i,sij->sj", k0, R_all_f64)
                dk = kc[None, :] - k_imgs
                errs = np.abs(dk - np.rint(dk)).max(axis=1)
                cand_ops = np.flatnonzero(errs < 1e-6)
                if cand_ops.size == 0:
                    continue
                if p_slot == p_hint and hint_sym is not None and cand_ops.size > 1:
                    s_h = int(hint_sym[ik]) % n_sym
                    hit_pos = np.flatnonzero(cand_ops == s_h)
                    if hit_pos.size > 0 and hit_pos[0] > 0:
                        idx0 = int(hit_pos[0])
                        cand_ops = np.concatenate([cand_ops[idx0:idx0 + 1], cand_ops[:idx0], cand_ops[idx0 + 1:]])

                for s_idx in cand_ops:
                    Rs = R_all[s_idx]
                    taus = tau_all[s_idx]
                    gs_shift = np.rint(kc - sign * (k0 @ R_all_f64[s_idx])).astype(np.int64)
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
                        c0_full = _get_live_k(p_ik)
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

                    all_valid = (miss is None)
                    valid = None if all_valid else (dst_idx >= 0)
                    dst_valid = dst_idx if all_valid else dst_idx[valid]
                    inv_dst = None
                    if all_valid and ng_0 == ng_c and ng_c > 0:
                        inv_dst = np.empty(ng_c, dtype=np.intp)
                        inv_dst[dst_valid] = np.arange(ng_c, dtype=np.intp)
                    if np.any(np.abs(taus) > 1e-14):
                        kg_dot_tau = (kc[None, :] + g_prime.astype(np.float64)) @ taus
                        ph_tau = np.exp((-2j * np.pi) * kg_dot_tau)
                    else:
                        ph_tau = None

                    def _map_bands(c_in):
                        c_src = np.conj(c_in) if trs_flag else c_in
                        if ph_tau is not None:
                            c_src = c_src * ph_tau[None, None, :]
                        if inv_dst is not None:
                            return np.take(c_src, inv_dst, axis=-1)
                        out = np.zeros((c_in.shape[0], ns, ng_c), dtype=np.complex128)
                        out[:, :, dst_valid] = c_src if all_valid else c_src[:, :, valid]
                        return out

                    pre_pairs = None
                    if pre_slabs_c:
                        pre_pairs = []
                        miss_fail = False
                        for b0, b1 in pre_slabs_c:
                            c0_sub = _get_sub_bands(p_ik, b0, b1)
                            if miss is not None and float(np.max(np.abs(c0_sub[:, :, miss]))) > tol:
                                miss_fail = True
                                break
                            pre_pairs.append((_get_sub_bands(ik, b0, b1), _map_bands(c0_sub), b1 - b0))
                        if miss_fail:
                            continue

                    c_mapped = None
                    c_c = None
                    full_miss_fail = False
                    for cand_idx, d_cand in _spin_candidates(int(s_idx), trs_flag):
                        if pre_pairs is not None:
                            pre_ok = True
                            for cc_sub, c_m_sub, d_blk in pre_pairs:
                                if _check_slab_unitary_match(cc_sub, _apply_spin(d_cand, c_m_sub),
                                                             [(0, d_blk)], tol) is None:
                                    pre_ok = False
                                    break
                            if not pre_ok:
                                continue

                        if c_mapped is None:
                            c0 = _get_live_k(p_ik)
                            if miss is not None and float(np.max(np.abs(c0[:, :, miss]))) > tol:
                                full_miss_fail = True
                                break
                            c_c = _get_live_k(ik)
                            c_mapped = _map_bands(c0)

                        blks = _check_slab_unitary_match(c_c, _apply_spin(d_cand, c_mapped), subslabs_c, tol)
                        if blks is not None:
                            if ns > 1:
                                preferred_spin_idx[trs_flag] = cand_idx
                            k_to_ibz[ik] = p_slot
                            R_k[ik] = R_all_f64[s_idx]
                            tau_k[ik] = taus
                            is_trs[ik] = trs_flag
                            D_spin[ik] = d_cand
                            u_blocks[ik] = blks
                            k_to_uniq[ik] = _register_op(int(s_idx))
                            matched = True
                            break
                    if full_miss_fail:
                        continue
                    if matched:
                        break
                if matched:
                    break
            if matched:
                break

        if not matched:
            p_slot = len(parent_k)
            parent_k.append(ik)
            if hint_irr is not None:
                hint_label_to_pslot.setdefault(int(hint_irr[ik]), p_slot)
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

    R_uniq = np.array([np.eye(3, dtype=np.float64) if s < 0 else R_all_f64[s] for s in op_key_list])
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


# ── Bucketed padding, byte-bounded tile helpers, canonical Grams, & separable 1D IBZ unfold/fold ──────────────────
def _bucket_m(m: int) -> int:
    """Bucket logical centroid count ``m`` to a padded static shape to prevent XLA recompiles.

    Small ``m <= 64`` (synthetic unit-test sizes) stays unpadded so ill-conditioned ``ridge=1e-9``
    BLAS/LAPACK rounding matches unpadded direct programs bit-for-bit; production sizes ``m > 64``
    bucket in steps of 64 up to 2560 (e.g. 392 and 408 -> 448; 2187 -> 2240) and 128 above 2560.
    """
    m = int(m)
    if m <= 64:
        return m
    if m <= 2560:
        return -(-m // 64) * 64
    return -(-m // 128) * 128


def _slice_tree(tree, start: int, stop: int):
    return jax.tree_util.tree_map(lambda a: a[start:stop], tree)


def _reshape_chunks(tree, n_full: int, blk: int):
    return jax.tree_util.tree_map(lambda a: a[:n_full * blk].reshape((n_full, blk) + a.shape[1:]), tree)


def _map_chunks(chunk_fn, arrays, n: int, blk: int):
    """Apply ``chunk_fn(chunk) -> chunk_out`` across leading axis ``n`` in static tiles of size ``blk`` (O(1) HLO)."""
    if blk >= n:
        return chunk_fn(arrays)
    n_full = n // blk
    rem = n - n_full * blk
    head = lax.map(chunk_fn, _reshape_chunks(arrays, n_full, blk))
    head = jax.tree_util.tree_map(lambda a: a.reshape((n_full * blk,) + a.shape[2:]), head)
    if rem == 0:
        return head
    tail = chunk_fn(_slice_tree(arrays, n_full * blk, n))
    return jax.tree_util.tree_map(lambda h, t: jnp.concatenate([h, t], axis=0), head, tail)


def _vmap_or_scan_tiles(fn, arrays, n: int, blk: int):
    """Apply ``fn`` across leading axis ``n`` via ``lax.map`` (``blk <= 1``) or tiled ``jax.vmap`` (O(1) HLO)."""
    if blk <= 1:
        if n == 1:
            out = fn(jax.tree_util.tree_map(lambda a: a[0], arrays))
            return jax.tree_util.tree_map(lambda a: a[None], out)
        return lax.map(fn, arrays)
    return _map_chunks(jax.vmap(fn), arrays, n, blk)


def _scan_tiles_reduce(tile_fn, init_carry, arrays, n: int, blk: int):
    """Reduce across leading axis ``n`` in static tiles of size ``blk`` via ``tile_fn(carry, chunk)``."""
    if blk >= n:
        return tile_fn(init_carry, arrays)
    n_full = n // blk
    rem = n - n_full * blk
    carry, _ = lax.scan(lambda c, ch: (tile_fn(c, ch), None), init_carry, _reshape_chunks(arrays, n_full, blk))
    if rem > 0:
        carry = tile_fn(carry, _slice_tree(arrays, n_full * blk, n))
    return carry


def _to_canon_gram(g_flat, ns: int, m: int):
    """Convert ``(..., ns*M, ns*M)`` Gram to canonical ``(..., ns, ns, M, M)`` (bitcast when ``ns == 1``)."""
    lead = g_flat.shape[:-2]
    if ns == 1:
        return g_flat.reshape(lead + (1, 1, m, m))
    return jnp.swapaxes(g_flat.reshape(lead + (ns, m, ns, m)), -3, -2)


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
    return jnp.concatenate([(z if o is None else o)[None] for o in out], axis=0)


def _gram_l_only(x_k, plan: _WindowPlan):
    """Canonical ``A^L (ns, ns, M, M)`` of one k (used by ``stream_k=True``)."""
    nb, ns, m = x_k.shape
    return _to_canon_gram(_gram_seg(x_k.reshape(nb, ns * m), plan.left[0], plan.left[1]), ns, m)


def _gram_ro_only(x_k, plan: _WindowPlan):
    """Canonical stacked ``(2, ns, ns, M, M)`` ``[A^R, A^O]`` of one k from disjoint ``[r0, o1)`` and ``[o1, r1)`` slabs."""
    nb, ns, m = x_k.shape
    nsm = ns * m
    x_mat = x_k.reshape(nb, nsm)
    r0, r1 = plan.right
    o1 = plan.occ[1]
    go = _gram_seg(x_mat, r0, o1) if o1 > r0 else jnp.zeros((nsm, nsm), x_k.dtype)
    gr = (go + _gram_seg(x_mat, o1, r1)) if r1 > o1 else go
    return _to_canon_gram(jnp.concatenate([gr[None], go[None]], axis=0), ns, m)


def _pair(a, b):
    """``pair(a, b)[..., mu, nu] = sum_ss' conj(a[..., s, s', mu, nu]) b[..., s, s', mu, nu]`` -> ``(..., M, M)``."""
    return jnp.sum(jnp.conj(a) * b, axis=(-4, -3))


def _pair_both(g_l, g_ro):
    """Fused ``(pair(g_l, g_ro[0]), pair(g_l, g_ro[1])) -> (2, M, M)`` reading ``g_l (ns, ns, M, M)`` once."""
    return jnp.sum(jnp.conj(g_l)[None] * g_ro, axis=(-4, -3))


def _pair_blk_sum(a, b):
    """Fused reduction ``sum_{k, s, s'} conj(a[k, s, s', mu, nu]) b[k, s, s', mu, nu]`` -> ``(M, M)``."""
    return jnp.sum(jnp.conj(a) * b, axis=(0, 1, 2))


def _pair_both_blk_sum(g_l_blk, g_ro_blk):
    """Fused reduction of ``(k_blk, ns, ns, M, M)`` and ``(k_blk, 2, ns, ns, M, M)`` -> ``(2, M, M)``."""
    return jnp.sum(jnp.conj(g_l_blk)[:, None] * g_ro_blk, axis=(0, 2, 3))


def _pair_from_stack_blk(g_l_blk, g_kp_blk, plan: _WindowPlan):
    """Batched ``sum_k (G_q_k, G_D_k)`` packed as ``(2, M, M)`` from canonical ``g_kp_blk (k_blk, n_u, ns, ns, M, M)``."""
    ir, io = plan.idx_r, plan.idx_o
    if io < 0:
        gq = _pair_blk_sum(g_l_blk, g_kp_blk[:, ir])
        return jnp.stack([gq, jnp.zeros_like(gq)], axis=0)
    if ir == io:
        gq = _pair_blk_sum(g_l_blk, g_kp_blk[:, ir])
        return jnp.stack([gq, gq], axis=0)
    if ir == 1 and io == 2:
        return _pair_both_blk_sum(g_l_blk, g_kp_blk[:, 1:3])
    if ir == 1 and io == 0:
        p2 = _pair_both_blk_sum(g_l_blk, g_kp_blk[:, 0:2])
        return jnp.stack([p2[1], p2[0]], axis=0)
    return _pair_both_blk_sum(g_l_blk, g_kp_blk[:, 0:2])


def _ibz_phases(u, R_k, tau_k, k_parent_vec, is_trs, perm_k):
    """Exact Bloch wrap phases ``phi_{k, mu} = exp(+- 2 pi i k_0 . L_{k, mu}) -> (nk, M)`` complex128."""
    v = jnp.einsum("kmi,kji->kmj", u[None, :, :] - tau_k[:, None, :], R_k)
    l_wrap = jnp.rint(v - u[perm_k])
    sign = jnp.where(is_trs, -1.0, 1.0)
    dots = jnp.einsum("kmi,ki->km", l_wrap, k_parent_vec)
    return jnp.exp((2j * jnp.pi) * (sign[:, None] * dots))


def _spinor_matvec_2x2(x, d_mat):
    """Explicit 2x2 spinor rotation ``sum_b d_mat[a, b] x[..., b, :]``."""
    x0, x1 = x[..., 0, :], x[..., 1, :]
    y0 = d_mat[0, 0] * x0 + d_mat[0, 1] * x1
    y1 = d_mat[1, 0] * x0 + d_mat[1, 1] * x1
    return jnp.stack((y0, y1), axis=-2)


def _spinor_sandwich_2x2(a, d_left, d_right_conj):
    """Explicit 2x2 spinor congruence ``sum_{b,c} d_left[i, b] a[..., b, c, :, :] d_right_conj[j, c]``."""
    a0, a1 = a[..., 0, :, :, :], a[..., 1, :, :, :]
    l0 = d_left[0, 0] * a0 + d_left[0, 1] * a1
    l1 = d_left[1, 0] * a0 + d_left[1, 1] * a1
    c00, c01 = d_right_conj[0, 0], d_right_conj[0, 1]
    c10, c11 = d_right_conj[1, 0], d_right_conj[1, 1]
    r00 = l0[..., 0, :, :] * c00 + l0[..., 1, :, :] * c01
    r01 = l0[..., 0, :, :] * c10 + l0[..., 1, :, :] * c11
    r10 = l1[..., 0, :, :] * c00 + l1[..., 1, :, :] * c01
    r11 = l1[..., 0, :, :] * c10 + l1[..., 1, :, :] * c11
    return jnp.stack((jnp.stack((r00, r01), axis=-3), jnp.stack((r10, r11), axis=-3)), axis=-4)


def _gather_last_3d(x, idx):
    """Gather ``x (B, ns, M)`` along axis -1 by ``idx (M,)`` via compact 1D gather (zero 3D index / 4D transpose)."""
    return jnp.take(x.reshape(-1, x.shape[-1]), idx, axis=-1, mode="clip").reshape(x.shape)


def _gather_2d_5d(a, idx):
    """Separable 1D row+col gather of ``a (nw, ns, ns, M, M)`` by ``idx (M,)`` (zero 5D index tensor)."""
    return jnp.take(jnp.take(a, idx, axis=-2, mode="clip"), idx, axis=-1, mode="clip")


def _unfold_gram_stack(g_par, perm, phase, d_spin, is_trs, ns: int, m: int):
    """Unfold canonical ``(n_w, ns, ns, M, M)`` Grams via separable 1D gathers + spinor + phase (zero transpose)."""
    a = _gather_2d_5d(g_par, perm)
    a = jnp.where(is_trs, jnp.conj(a), a)
    if ns == 2:
        a = _spinor_sandwich_2x2(a, d_spin, jnp.conj(d_spin))
    elif ns > 2:
        a = jnp.einsum("ab,wbcmn,dc->wadmn", d_spin, a, jnp.conj(d_spin))
    return a * (phase[None, None, None, :, None] * jnp.conj(phase)[None, None, None, None, :])


def _fold_gram_bars(bars, inv_perm, phase, d_spin, is_trs, ns: int, m: int):
    """Exact adjoint of ``_unfold_gram_stack`` on canonical ``(n_u, ns, ns, M, M)`` via separable 1D gathers."""
    t = bars * (jnp.conj(phase)[None, None, None, :, None] * phase[None, None, None, None, :])
    if ns == 2:
        t = _spinor_sandwich_2x2(t, jnp.conj(d_spin.T), d_spin.T)
    elif ns > 2:
        t = jnp.einsum("sb,wstmn,tc->wbcmn", jnp.conj(d_spin), t, d_spin)
    t = _gather_2d_5d(t, inv_perm)
    return jnp.where(is_trs, jnp.conj(t), t)


def _unfold_x_one(x_par, perm, phase, d_spin, is_trs):
    """Unfold parent wavefunctions ``x_par (B, ns, M)`` to child k in parent band gauge: ``(B, ns, M)``."""
    x = _gather_last_3d(jnp.where(is_trs, jnp.conj(x_par), x_par), perm)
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
    t = _gather_last_3d(t, inv_perm)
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


def _eval_psi_all(psi_pack, rows, lattice, g_bounds: tuple[int, int, int], budget: int = 1 << 34):
    """Evaluate psi at ``u = rows / lattice`` for all k using batched 1D exact modular-residue phase tables."""
    psi_c, miller, live, kpts = psi_pack
    nk_loc, nb, ns, ng = psi_c.shape
    u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
    tables = _phase_tables_1d(rows, lattice, g_bounds)
    ek = jnp.exp((2j * jnp.pi) * (kpts @ u.T))
    m = rows.shape[0]
    saturates_gemm = (nb * ns * m >= 512 * 512) or (nb * ns * ng * m >= 10**10)
    per_k = max(1, (ng * m + nb * ns * m) * 16)
    k_blk = 1 if saturates_gemm else max(1, min(nk_loc, int(0.10 * int(budget)) // per_k))

    def one_k(a):
        cg, gk, lv, ek_k = a
        ph = _phases_from_tables(gk, lv, ek_k, tables, g_bounds)
        y = _pin_rm(cg.reshape(-1, cg.shape[-1]) @ ph)
        return y.reshape(cg.shape[:2] + (m,))

    return _vmap_or_scan_tiles(one_k, (psi_c, miller, live, ek), nk_loc, k_blk), tables, ek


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


# ── Vectorized core forward, padded batched solve-adjoint, zero-scatter b-adjoint, and Gram-adjoint pullback ─────
def _get_x_slice_blk(x_src, k_idx_blk, lo: int, hi: int, ibz_x):
    if ibz_x is None:
        return x_src[k_idx_blk, lo:hi]
    k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
    return jax.vmap(
        lambda k: _unfold_x_one(x_src[k_to_ibz[k], lo:hi], perm_k[k], phase_k[k], d_spin_k[k], is_trs_k[k])
    )(k_idx_blk)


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


def _pair_blk(x_src, g_src, ik_blk, kp_blk, g_l_pre, plan: _WindowPlan, ns: int, m: int,
              stream_k: bool, ibz_x, ibz_g):
    if stream_k:
        g_l_blk = jax.vmap(lambda ik: _get_gram_l(x_src, None, ik, plan, ns, m, True, ibz_x, None))(ik_blk)
        if ibz_x is None:
            g_ro_blk = jax.vmap(lambda kp: _gram_ro_only(x_src[kp], plan))(kp_blk)
        else:
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
            g_ro_blk = jax.vmap(
                lambda kp: _unfold_gram_stack(
                    _gram_ro_only(x_src[k_to_ibz[kp]], plan),
                    perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
            )(kp_blk)
        return _pair_both_blk_sum(g_l_blk, g_ro_blk)
    if ibz_g is None:
        g_l_blk = g_l_pre if g_l_pre is not None else g_src[ik_blk, plan.idx_l]
        g_kp_blk = g_src[kp_blk]
    else:
        k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_g
        g_l_blk = jax.vmap(
            lambda ik: _unfold_gram_stack(
                g_src[k_to_ibz[ik], plan.idx_l:plan.idx_l + 1],
                perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik], ns, m)[0]
        )(ik_blk)
        g_kp_blk = jax.vmap(
            lambda kp: _unfold_gram_stack(
                g_src[k_to_ibz[kp]], perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
        )(kp_blk)
    return _pair_from_stack_blk(g_l_blk, g_kp_blk, plan)


def _q_forward(x_src, g_src, kq_row, c_q, plan: _WindowPlan, stream_k: bool = False, ibz_x=None, ibz_g=None,
               cache_t: bool = False, budget: int = 1 << 34):
    """Vectorized ``G_q, G_D (M, M)``, ``b, b_D (M, P)``, and optional ``(t_occ, t_vir)`` for one q."""
    nk = kq_row.shape[0]
    ns, m = x_src.shape[2], x_src.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[3]
    t_parts = (1 if no > 0 else 0) + (1 if nb_r > no else 0)
    t_bytes = nl * npr * ns * m * 16 * max(1, t_parts)
    x_bytes = (nl + nb_r) * ns * m * 16
    g_mult = (1 + max(plan.n_u, 2)) if (stream_k or ibz_g is not None) else plan.n_u
    g_bytes = g_mult * (ns * m) ** 2 * 16
    per_k = max(1, t_bytes + x_bytes + g_bytes)
    k_blk = max(1, min(nk, int(0.10 * int(budget)) // per_k))

    x_l_all = x_src[:, l0:l1] if ibz_x is None else None
    g_l_all = g_src[:, plan.idx_l] if (not stream_k and ibz_g is None) else None
    arrays = (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q, x_l_all, g_l_all)

    def tile_step(acc, ch):
        ik_blk, kp_blk, c_blk, x_l_pre, g_l_pre = ch
        b_k = ik_blk.shape[0]
        x_l_blk = x_l_pre if x_l_pre is not None else _get_x_slice_blk(x_src, ik_blk, l0, l1, ibz_x)
        x_r_blk = _get_x_slice_blk(x_src, kp_blk, r0, r1, ibz_x)
        fr_blk = x_r_blk.reshape(b_k, nb_r, ns * m)
        cxl_blk = jnp.conj(x_l_blk)
        t_occ = None
        t_all = None
        if no == nb_r:
            t_occ = lax.dot_general(
                c_blk.reshape(b_k, nb_r, nl * npr), fr_blk,
                (((1,), (1,)), ((0,), (0,)))).reshape(b_k, nl, npr, ns, m)
            bd_blk = jnp.sum(cxl_blk[:, :, None, :, :] * t_occ, axis=(0, 1, 3))
            b_blk = bd_blk
        elif no == 0:
            t_all = lax.dot_general(
                c_blk.reshape(b_k, nb_r, nl * npr), fr_blk,
                (((1,), (1,)), ((0,), (0,)))).reshape(b_k, nl, npr, ns, m)
            bd_blk = jnp.zeros((npr, m), x_src.dtype)
            b_blk = jnp.sum(cxl_blk[:, :, None, :, :] * t_all, axis=(0, 1, 3))
        else:
            t_occ = lax.dot_general(
                c_blk[:, :no].reshape(b_k, no, nl * npr), fr_blk[:, :no],
                (((1,), (1,)), ((0,), (0,)))).reshape(b_k, nl, npr, ns, m)
            t_vir = lax.dot_general(
                c_blk[:, no:].reshape(b_k, nb_r - no, nl * npr), fr_blk[:, no:],
                (((1,), (1,)), ((0,), (0,)))).reshape(b_k, nl, npr, ns, m)
            t_all = t_occ + t_vir
            bd_blk = jnp.sum(cxl_blk[:, :, None, :, :] * t_occ, axis=(0, 1, 3))
            b_blk = jnp.sum(cxl_blk[:, :, None, :, :] * t_all, axis=(0, 1, 3))
        g2, b, bd = acc
        g2_blk = _pair_blk(x_src, g_src, ik_blk, kp_blk, g_l_pre, plan, ns, m, stream_k, ibz_x, ibz_g)
        ys = (t_occ, t_all) if cache_t else None
        return (g2 + g2_blk, b + b_blk, bd + bd_blk), ys

    z2, zb = jnp.zeros((2, m, m), x_src.dtype), jnp.zeros((npr, m), x_src.dtype)
    if k_blk >= nk:
        (g2, b_pm, bd_pm), ys = tile_step((z2, zb, zb), arrays)
        t_occ_full, t_all_full = ys if cache_t else (None, None)
    else:
        n_full = nk // k_blk
        rem = nk - n_full * k_blk
        carry, ys_head = lax.scan(tile_step, (z2, zb, zb), _reshape_chunks(arrays, n_full, k_blk))
        if cache_t:
            ys_head = jax.tree_util.tree_map(lambda a: a.reshape((n_full * k_blk,) + a.shape[2:]), ys_head)
        if rem > 0:
            carry, ys_tail = tile_step(carry, _slice_tree(arrays, n_full * k_blk, nk))
            if cache_t:
                ys_head = jax.tree_util.tree_map(
                    lambda h, t: jnp.concatenate([h, t], axis=0), ys_head, ys_tail)
        g2, b_pm, bd_pm = carry
        t_occ_full, t_all_full = ys_head if cache_t else (None, None)
    return g2[0], g2[1], b_pm.T, bd_pm.T, t_occ_full, t_all_full


def _solve_adjoint(g, gd, bm, bdm, wv, wx, ridge_rel, m_logical=None, return_a: bool = False):
    """``cap_v, cap_x`` and cotangents ``(Q, Q_D, Bb, Bd)`` for single ``(M, M)`` or batched ``(B, M, M)`` q;
    with ``return_a`` also the fit coefficients ``a = (G + lambda)^-1 b``, ``(M, P)`` or ``(B, M, P)``."""
    batched = (g.ndim == 3)
    if not batched:
        g, gd, bm, bdm = g[None], gd[None], bm[None], bdm[None]
        wv = jnp.asarray(wv, dtype=jnp.float64)[None]
        wx = jnp.asarray(wx, dtype=jnp.float64)[None]
    m = g.shape[-1]
    idx = jnp.arange(m)
    g = 0.5 * (g + jnp.conj(jnp.swapaxes(g, -2, -1)))
    gd = 0.5 * (gd + jnp.conj(jnp.swapaxes(gd, -2, -1)))
    m_eff = jnp.asarray(m, dtype=jnp.float64) if m_logical is None else m_logical.astype(jnp.float64)
    lam = (ridge_rel / m_eff) * jnp.real(jnp.trace(g, axis1=-2, axis2=-1))
    if m_logical is not None:
        valid = jnp.arange(m, dtype=jnp.int32) < m_logical
        diag_add = jnp.where(valid[None, :], lam[:, None], 1.0)
    else:
        valid = None
        diag_add = lam[:, None]
    chol = jnp.linalg.cholesky(g.at[:, idx, idx].add(diag_add))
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
    q_tr = (ridge_rel / m_eff) * jnp.real(jnp.trace(q0, axis1=-2, axis2=-1))
    q_diag = jnp.where(valid[None, :], q_tr[:, None], 0.0) if valid is not None else q_tr[:, None]
    q = q0.at[:, idx, idx].add(q_diag)
    qd = -wx_b * aa
    bb = 2.0 * (wv_b * a + wx_b * z)
    bdb = (2.0 * wx_b) * a
    if not batched:
        out = (cap_v[0], cap_x[0], q[0], qd[0], bb[0], bdb[0])
        return out + (a[0],) if return_a else out
    out = (cap_v, cap_x, q, qd, bb, bdb)
    return out + (a,) if return_a else out


def _band_caps(x_src, kq_row, c_q, a, plan: _WindowPlan, ibz_x=None, budget: int = 1 << 34):
    """Exchange sums of one q per k and left band -> ``(n_k, L, 3) float64`` (forward only, no adjoint).

    ``c_q (n_k, B, L, P)`` the couplings of the q, ``a (M, P)`` the fit coefficients of :func:`_solve_adjoint`.
    With ``C[mu; k, m, n] = sum_s conj(x_m,k(s, mu)) x_n,k+q(s, mu)`` (so ``b = C c``) the fitted couplings are
    ``c^[k, m, n, p] = sum_mu conj(C[mu; k, m, n]) a[mu, p]``; the columns are, summed over the occupied right
    bands ``n`` and the probes ``p``: ``sum |c|^2``, ``sum |c^|^2``, ``Re sum conj(c) c^``.  Summed over k and the
    left bands, ``col0 - 2 col2 + col1`` is ``norm_x - cap_x`` of the q.  Cost ``n_k P L n_occ n_s M``.
    """
    nk = kq_row.shape[0]
    ns, m = x_src.shape[2], x_src.shape[3]
    (l0, l1), (r0, _) = plan.left, plan.right
    nl, no = l1 - l0, plan.no
    npr = c_q.shape[3]
    if no == 0:
        return jnp.zeros((nk, nl, 3), jnp.float64)
    per_k = max(1, (nl * npr + nl + no) * ns * m * 16 + 2 * no * nl * npr * 16)
    k_blk = max(1, min(nk, int(0.10 * int(budget)) // per_k))
    a_t = a.T                                                                     # (P, M)

    def tile(ch):
        ik_blk, kp_blk, c_blk = ch
        b_k = ik_blk.shape[0]
        x_l = _get_x_slice_blk(x_src, ik_blk, l0, l1, ibz_x)                     # (b_k, L, ns, M)
        x_o = _get_x_slice_blk(x_src, kp_blk, r0, r0 + no, ibz_x)                # (b_k, no, ns, M)
        y = (x_l[:, :, None, :, :] * a_t[None, None, :, None, :]).reshape(b_k, nl * npr, ns * m)
        c_hat = lax.dot_general(jnp.conj(x_o).reshape(b_k, no, ns * m), y,
                                (((2,), (2,)), ((0,), (0,)))).reshape(b_k, no, nl, npr)
        c_o = c_blk[:, :no]                                                       # (b_k, no, L, P)
        t0 = jnp.sum(jnp.abs(c_o) ** 2, axis=(1, 3))
        t1 = jnp.sum(jnp.abs(c_hat) ** 2, axis=(1, 3))
        t2 = jnp.sum(jnp.real(jnp.conj(c_o) * c_hat), axis=(1, 3))
        return jnp.stack([t0, t1, t2], axis=2)                                   # (b_k, L, 3)

    arrays = (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q)
    return _map_chunks(tile, arrays, nk, k_blk)


def _b_adjoint(xb_l, xb_r, x_src, kq_row, kinv_row, c_q, bb, bdb, plan: _WindowPlan,
               ibz_x=None, t_occ=None, t_all=None, budget: int = 1 << 34):
    """Zero-``w_all``, zero-scatter cotangent of ``b, b_D`` accumulating directly into ``(xb_l, xb_r)``."""
    nk = kq_row.shape[0]
    ns, m = x_src.shape[2], x_src.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[3]
    bb_t = bb.T                                                             # (P, M)
    bdb_t = bdb.T                                                           # (P, M)
    bb_occ_t = bb_t + bdb_t                                                 # (P, M)
    cbb_occ_t, cbb_t, cbdb_t = jnp.conj(bb_occ_t), jnp.conj(bb_t), jnp.conj(bdb_t)
    have_t = (no == 0 or t_occ is not None) and (nb_r == no or t_all is not None)

    h_bytes = nl * npr * ns * m * 16
    x_bytes = (nl + (0 if have_t else nb_r)) * ns * m * 16
    r_bytes = nb_r * ns * m * 16
    per_k = max(1, h_bytes + x_bytes + r_bytes)
    k_blk = max(1, min(nk, int(0.10 * int(budget)) // per_k))

    x_l_all = x_src[:, l0:l1] if ibz_x is None else None
    k_range = jnp.arange(nk, dtype=jnp.int32)

    def _bar_r_tile(c_blk, x_l_blk):
        b_k = c_blk.shape[0]
        parts = []
        if no > 0:
            h_occ = (x_l_blk[:, :, None, :, :] * bb_occ_t[None, None, :, None, :]).reshape(b_k, nl * npr, ns * m)
            parts.append(lax.dot_general(
                jnp.conj(c_blk[:, :no]).reshape(b_k, no, nl * npr), h_occ,
                (((2,), (1,)), ((0,), (0,)))).reshape(b_k, no, ns, m))
        if nb_r > no:
            h_vir = (x_l_blk[:, :, None, :, :] * bb_t[None, None, :, None, :]).reshape(b_k, nl * npr, ns * m)
            parts.append(lax.dot_general(
                jnp.conj(c_blk[:, no:]).reshape(b_k, nb_r - no, nl * npr), h_vir,
                (((2,), (1,)), ((0,), (0,)))).reshape(b_k, nb_r - no, ns, m))
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)

    if have_t:
        if no == nb_r:
            bar_l = jnp.sum(t_occ * cbb_occ_t[None, None, :, None, :], axis=2)
        elif no == 0:
            bar_l = jnp.sum(t_all * cbb_t[None, None, :, None, :], axis=2)
        else:
            bar_l = (jnp.sum(t_occ * cbdb_t[None, None, :, None, :], axis=2)
                     + jnp.sum(t_all * cbb_t[None, None, :, None, :], axis=2))

        def _tile_r(ch):
            ik_blk, c_blk, x_l_pre = ch
            x_l_blk = x_l_pre if x_l_pre is not None else _get_x_slice_blk(x_src, ik_blk, l0, l1, ibz_x)
            return _bar_r_tile(c_blk, x_l_blk)

        bar_r_k = _map_chunks(_tile_r, (k_range, c_q, x_l_all), nk, k_blk)
        return xb_l + bar_l, xb_r + bar_r_k[kinv_row]

    def _tile_both(ch):
        ik_blk, kp_blk, c_blk, x_l_pre = ch
        b_k = ik_blk.shape[0]
        x_l_blk = x_l_pre if x_l_pre is not None else _get_x_slice_blk(x_src, ik_blk, l0, l1, ibz_x)
        x_r_blk = _get_x_slice_blk(x_src, kp_blk, r0, r1, ibz_x)
        fr_blk = x_r_blk.reshape(b_k, nb_r, ns * m)
        if no == nb_r:
            to_blk = lax.dot_general(
                c_blk.reshape(b_k, nb_r, nl * npr), fr_blk,
                (((1,), (1,)), ((0,), (0,)))).reshape(b_k, nl, npr, ns, m)
            bl_blk = jnp.sum(to_blk * cbb_occ_t[None, None, :, None, :], axis=2)
        elif no == 0:
            ta_blk = lax.dot_general(
                c_blk.reshape(b_k, nb_r, nl * npr), fr_blk,
                (((1,), (1,)), ((0,), (0,)))).reshape(b_k, nl, npr, ns, m)
            bl_blk = jnp.sum(ta_blk * cbb_t[None, None, :, None, :], axis=2)
        else:
            to_blk = lax.dot_general(
                c_blk[:, :no].reshape(b_k, no, nl * npr), fr_blk[:, :no],
                (((1,), (1,)), ((0,), (0,)))).reshape(b_k, nl, npr, ns, m)
            tv_blk = lax.dot_general(
                c_blk[:, no:].reshape(b_k, nb_r - no, nl * npr), fr_blk[:, no:],
                (((1,), (1,)), ((0,), (0,)))).reshape(b_k, nl, npr, ns, m)
            bl_blk = (jnp.sum(to_blk * cbdb_t[None, None, :, None, :], axis=2)
                      + jnp.sum((to_blk + tv_blk) * cbb_t[None, None, :, None, :], axis=2))
        return bl_blk, _bar_r_tile(c_blk, x_l_blk)

    bar_l, bar_r_k = _map_chunks(_tile_both, (k_range, kq_row, c_q, x_l_all), nk, k_blk)
    return xb_l + bar_l, xb_r + bar_r_k[kinv_row]


def _accum_bars_step(bars, qe, qde, glm, grp, gop, plan: _WindowPlan):
    """Update deduplicated stacked canonical Gram bars ``(n_u, ns, ns, M, M)`` for one ``(q, kp, km)`` term."""
    d_l = jnp.conj(qe) * grp + (jnp.conj(qde) * gop if plan.idx_o >= 0 else 0.0)
    d_r = qe * glm
    d_o = qde * glm if plan.idx_o >= 0 else None
    out = [bars[s] for s in range(plan.n_u)]
    out[plan.idx_l] = out[plan.idx_l] + d_l
    out[plan.idx_r] = out[plan.idx_r] + d_r
    if plan.idx_o >= 0:
        out[plan.idx_o] = out[plan.idx_o] + d_o
    return jnp.concatenate([o[None] for o in out], axis=0)


def _bars_from_parts(d_l, d_r, d_o, plan: _WindowPlan):
    """Pack deduplicated ``(d_l, d_r, d_o)`` into canonical ``(n_u, ns, ns, M, M)`` Gram bars."""
    out = [None] * plan.n_u
    out[plan.idx_l] = d_l
    out[plan.idx_r] = d_r if out[plan.idx_r] is None else (out[plan.idx_r] + d_r)
    if plan.idx_o >= 0:
        out[plan.idx_o] = d_o if out[plan.idx_o] is None else (out[plan.idx_o] + d_o)
    return jnp.concatenate([(jnp.zeros_like(d_l) if o is None else o)[None] for o in out], axis=0)


def _apply_gram_bars(bars, x_k, plan: _WindowPlan, xb_k=None, *, canonical: bool = False):
    """Apply stacked Gram adjoints to ``x_k (B, ns, M)`` (supports canonical ``(n_u, ns, ns, M, M)`` and flat-4D)."""
    nb, ns, m = x_k.shape
    nsm = ns * m
    x_mat = x_k.reshape(nb, nsm)

    def _to_flat(tot):
        if canonical and ns > 1:
            tot = jnp.transpose(tot, (0, 2, 1, 3))
        return tot.reshape(nsm, nsm)

    contiguous = (plan.segs[0][0] == 0 and plan.segs[-1][1] == nb
                  and all(a[1] == b[0] for a, b in zip(plan.segs[:-1], plan.segs[1:])))
    if contiguous:
        parts = []
        for lo, hi, slots in plan.segs:
            tot = bars[slots[0]]
            for s in slots[1:]:
                tot = tot + bars[s]
            parts.append(2.0 * _pin_rm(x_mat[lo:hi] @ _to_flat(tot).T))
        bar_g = (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)).reshape(nb, ns, m)
        return (xb_k + bar_g) if xb_k is not None else bar_g

    bar_x = xb_k if xb_k is not None else jnp.zeros_like(x_k)
    for lo, hi, slots in plan.segs:
        tot = bars[slots[0]]
        for s in slots[1:]:
            tot = tot + bars[s]
        bar_seg = (2.0 * _pin_rm(x_mat[lo:hi] @ _to_flat(tot).T)).reshape(hi - lo, ns, m)
        bar_x = bar_x.at[lo:hi].add(bar_seg)
    return bar_x


def _gram_adjoint_pull(u, psi_pack, x_pull, x_gram, g_gram, xb_pull, qqd_all, kq_t, kinv_t, plan: _WindowPlan,
                       tables=None, ek=None, g_bounds=None, stream_k: bool = False,
                       ibz=None, ibz_x=None, ibz_g=None, orbit_grad: bool = False,
                       u_psi=None, nufft_w: int = 8, nufft_beta: float | None = None,
                       chunk_bytes: int = _en._DEFAULT_CHUNK_BYTES, nufft_weights=None,
                       budget: int = 1 << 34):
    """Unified vectorized full-BZ and IBZ canonical Gram-adjoint pullback -> ``(M, 3)`` float64."""
    nk_pull, nb, ns, m = x_pull.shape
    z_bars = jnp.zeros((plan.n_u, ns, ns, m, m), x_pull.dtype)
    use_nufft = u_psi is not None
    ng = 0 if use_nufft else int(psi_pack[0].shape[3])
    nq_local = qqd_all.shape[0]
    bud = int(budget)

    def _child_bars(kq_col, kinv_col):
        if nq_local == 1:
            qe, qde = qqd_all[0, 0][None, None, :, :], qqd_all[0, 1][None, None, :, :]
            glm = _get_gram_l(x_gram, g_gram, kinv_col[0], plan, ns, m, stream_k, ibz_x, ibz_g)
            grp, gop = _get_gram_ro(x_gram, g_gram, kq_col[0], plan, ns, m, stream_k, ibz_x, ibz_g)
            d_l = jnp.conj(qe) * grp + (jnp.conj(qde) * gop if plan.idx_o >= 0 else 0.0)
            return _bars_from_parts(d_l, qe * glm, (qde * glm if plan.idx_o >= 0 else None), plan)
        if nq_local <= 8 and not stream_k:
            if ibz_g is None:
                qe = qqd_all[:, 0, None, None, :, :]
                qde = qqd_all[:, 1, None, None, :, :]
                glm = g_gram[kinv_col, plan.idx_l]
                grp = g_gram[kq_col, plan.idx_r]
                if plan.idx_o >= 0:
                    gop = g_gram[kq_col, plan.idx_o]
                    d_l = jnp.sum(jnp.conj(qe) * grp + jnp.conj(qde) * gop, axis=0)
                    d_o = jnp.sum(qde * glm, axis=0)
                else:
                    d_l = jnp.sum(jnp.conj(qe) * grp, axis=0)
                    d_o = None
                return _bars_from_parts(d_l, jnp.sum(qe * glm, axis=0), d_o, plan)

            def _one_q_delta(qqd_i, kp, km):
                qe, qde = qqd_i[0][None, None, :, :], qqd_i[1][None, None, :, :]
                glm = _get_gram_l(x_gram, g_gram, km, plan, ns, m, False, ibz_x, ibz_g)
                grp, gop = _get_gram_ro(x_gram, g_gram, kp, plan, ns, m, False, ibz_x, ibz_g)
                d_l = jnp.conj(qe) * grp + (jnp.conj(qde) * gop if plan.idx_o >= 0 else 0.0)
                return _bars_from_parts(d_l, qe * glm, (qde * glm if plan.idx_o >= 0 else None), plan)

            return jnp.sum(jax.vmap(_one_q_delta)(qqd_all, kq_col, kinv_col), axis=0)

        def _one_q_bars(b_cur, b):
            qqd_i, kp, km = b
            qe, qde = qqd_i[0][None, None, :, :], qqd_i[1][None, None, :, :]
            glm = _get_gram_l(x_gram, g_gram, km, plan, ns, m, stream_k, ibz_x, ibz_g)
            grp, gop = _get_gram_ro(x_gram, g_gram, kp, plan, ns, m, stream_k, ibz_x, ibz_g)
            return _accum_bars_step(b_cur, qe, qde, glm, grp, gop, plan), None

        bars, _ = lax.scan(_one_q_bars, z_bars, (qqd_all, kq_col, kinv_col))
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

    z_grad = jnp.zeros((m, 3), jnp.float64)
    gram_bytes = plan.n_u * (ns * m) ** 2 * 16
    x_bytes = nb * ns * m * 16
    pull_bytes = (2 * ng * m + nb * ns * m) * 16 + (ns * m) ** 2 * 16
    pull_saturates = (nb * ns * m >= 512 * 512) or (nb * ns * ng * m >= 10**10)

    if ibz is None:
        k_pull_range = jnp.arange(nk_pull, dtype=jnp.int32)
        if not stream_k and not use_nufft and not pull_saturates:
            k_blk_f = max(1, min(nk_pull, int(0.10 * bud) // max(1, gram_bytes + pull_bytes)))
            if k_blk_f > 1:
                def _one_full(a):
                    ik, kq_col, kinv_col = a
                    bars = _child_bars(kq_col, kinv_col)
                    bar_x = _apply_gram_bars(bars, x_pull[ik], plan, xb_k=xb_pull[ik], canonical=True)
                    return _pull_one(ik, bar_x)

                return _scan_tiles_reduce(
                    lambda g, ch: g + jnp.sum(jax.vmap(_one_full)(ch), axis=0),
                    z_grad, (k_pull_range, kq_t, kinv_t), nk_pull, k_blk_f)

        def step_full(grad, a):
            ik, kq_col, kinv_col = a
            bars = _child_bars(kq_col, kinv_col)
            bar_x = _apply_gram_bars(bars, x_pull[ik], plan, xb_k=xb_pull[ik], canonical=True)
            return grad + _pull_one(ik, bar_x), None

        grad, _ = lax.scan(step_full, z_grad, (k_pull_range, kq_t, kinv_t))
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
                return bx_acc.at[p_idx].add(
                    _apply_gram_bars(bars_p, x_pull[p_idx], plan, xb_k=bx_p, canonical=True)), None

            bx_tot, _ = lax.scan(accum_stream, jnp.zeros_like(x_pull), (k_range, kq_t, kinv_t))
            if not use_nufft and not pull_saturates:
                p_blk = max(1, min(nk_pull, int(0.10 * bud) // max(1, pull_bytes)))
                if p_blk > 1:
                    return _scan_tiles_reduce(
                        lambda g, ch: g + jnp.sum(jax.vmap(lambda p: _pull_one(p, bx_tot[p]))(ch), axis=0),
                        z_grad, p_range, nk_pull, p_blk)
            grad, _ = lax.scan(lambda g, p: (g + _pull_one(p, bx_tot[p]), None), z_grad, p_range)
            return grad

        per_child = max(1, ((1 + nq_local * (1 + plan.n_u)) * gram_bytes + x_bytes
                            if (ibz_g is not None and nq_local <= 8)
                            else (2 + (nq_local if nq_local <= 8 else 1)) * gram_bytes + x_bytes))
        k_blk_pull = min(nk, max(1, min(8, int(0.06 * bud) // per_child)))
        z_bg = jnp.zeros((nk_pull, plan.n_u, ns, ns, m, m), x_pull.dtype)

        def _tile_fold(carry, ch):
            bg_acc, bx_acc = carry
            ik_t, kq_t_b, kinv_t_b, p_t = ch
            bars_t, bx_t = jax.vmap(_folded_child)(ik_t, kq_t_b, kinv_t_b)
            bg_d = jax.ops.segment_sum(bars_t, p_t, num_segments=nk_pull)
            bx_d = jax.ops.segment_sum(bx_t, p_t, num_segments=nk_pull)
            return bg_acc + bg_d, bx_acc + bx_d

        if k_blk_pull >= nk:
            bars_t, bx_t = jax.vmap(_folded_child)(k_range, kq_t, kinv_t)
            bg_tot = jax.ops.segment_sum(bars_t, k_to_ibz, num_segments=nk_pull)
            bx_tot = jax.ops.segment_sum(bx_t, k_to_ibz, num_segments=nk_pull)
        else:
            bg_tot, bx_tot = _scan_tiles_reduce(
                _tile_fold, (z_bg, jnp.zeros_like(x_pull)),
                (k_range, kq_t, kinv_t, k_to_ibz), nk, k_blk_pull)

        def _pull_parent(p):
            return _pull_one(p, _apply_gram_bars(bg_tot[p], x_pull[p], plan, xb_k=bx_tot[p], canonical=True))

        if not use_nufft and not pull_saturates:
            p_blk = max(1, min(nk_pull, int(0.10 * bud) // max(1, pull_bytes)))
            if p_blk > 1:
                return _scan_tiles_reduce(
                    lambda g, ch: g + jnp.sum(jax.vmap(_pull_parent)(ch), axis=0),
                    z_grad, p_range, nk_pull, p_blk)
        grad, _ = lax.scan(lambda g, p: (g + _pull_parent(p), None), z_grad, p_range)
        return grad

    if not stream_k and not use_nufft and not pull_saturates:
        per_c = max(1, gram_bytes + pull_bytes)
        k_blk_c = max(1, min(nk, int(0.10 * bud) // per_c))
        if k_blk_c > 1:
            def _one_child(a):
                ik, kq_col, kinv_col = a
                p_idx = k_to_ibz[ik]
                bars_p, bx_p = _folded_child(ik, kq_col, kinv_col)
                g_par = _pull_one(p_idx, _apply_gram_bars(bars_p, x_pull[p_idx], plan, xb_k=bx_p, canonical=True))
                return g_par[perm_k[ik]] @ R_k[ik]

            return _scan_tiles_reduce(
                lambda g, ch: g + jnp.sum(jax.vmap(_one_child)(ch), axis=0),
                z_grad, (k_range, kq_t, kinv_t), nk, k_blk_c)

    def step_child(grad, a):
        ik, kq_col, kinv_col = a
        p_idx = k_to_ibz[ik]
        bars_p, bx_p = _folded_child(ik, kq_col, kinv_col)
        g_par = _pull_one(p_idx, _apply_gram_bars(bars_p, x_pull[p_idx], plan, xb_k=bx_p, canonical=True))
        return grad + g_par[perm_k[ik]] @ R_k[ik], None

    grad, _ = lax.scan(step_child, z_grad, (k_range, kq_t, kinv_t))
    return grad


def _assemble_xb(xb_l, xb_r, nb: int, plan: _WindowPlan):
    """Assemble full-band ``xb (nk, nb, ns, M)`` once from accumulated ``(xb_l, xb_r)``."""
    (l0, l1), (r0, r1) = plan.left, plan.right
    if l0 == 0 and l1 == nb and r0 == 0 and r1 == nb:
        return xb_l + xb_r
    if r0 == 0 and r1 == nb:
        return xb_r.at[:, l0:l1].add(xb_l)
    if l0 == 0 and l1 == nb:
        return xb_l.at[:, r0:r1].add(xb_r)
    nk, _, ns, m = xb_r.shape
    return jnp.zeros((nk, nb, ns, m), xb_r.dtype).at[:, l0:l1].add(xb_l).at[:, r0:r1].add(xb_r)


def _fast_q_loop(x_src, g_src, kq, c, w, wv, wx, plan: _WindowPlan, ridge_rel: float,
                 stream_k: bool = False, ibz_x=None, ibz_g=None, m_logical=None, budget: int = 1 << 34):
    """Fused per-q pipeline: tiled forward Gram/b -> Cholesky solve -> zero-scatter b-adjoint (1 q live at a time).

    Returns ``xb`` and ``(cv, cx, qqd, caps)`` per local q, each already weighted by ``w_q``;
    ``caps (n_q, n_k, L, 3)`` are the exchange sums of :func:`_band_caps`."""
    nq_loc, nk = kq.shape
    nb, ns, m = x_src.shape[1], x_src.shape[2], x_src.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c.shape[4]
    kinv_q = jnp.argsort(kq, axis=1).astype(jnp.int32)
    t_parts = (1 if no > 0 else 0) + (1 if nb_r > no else 0)
    one_q_t_bytes = int(nk) * int(nl) * int(npr) * int(ns) * int(m) * 16 * t_parts
    cache_t = one_q_t_bytes <= int(0.12 * int(budget))
    z_xbl = jnp.zeros((nk, nl, ns, m), x_src.dtype)
    z_xbr = jnp.zeros((nk, nb_r, ns, m), x_src.dtype)

    def _one_q_step(acc, a):
        xb_l, xb_r = acc
        kq_r, kinv_r, c_q, w_q = a
        g_q, gd_q, bm_q, bdm_q, to_q, ta_q = _q_forward(
            x_src, g_src, kq_r, c_q, plan, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g,
            cache_t=cache_t, budget=budget)
        cv_q, cx_q, q_q, qd_q, bb_q, bdb_q, a_q = _solve_adjoint(
            g_q, gd_q, bm_q, bdm_q, w_q * wv, w_q * wx, ridge_rel, m_logical=m_logical, return_a=True)
        caps_q = _band_caps(x_src, kq_r, c_q, a_q, plan, ibz_x=ibz_x, budget=budget)
        xb_l, xb_r = _b_adjoint(
            xb_l, xb_r, x_src, kq_r, kinv_r, c_q, bb_q, bdb_q, plan,
            ibz_x=ibz_x, t_occ=to_q, t_all=ta_q, budget=budget)
        return (xb_l, xb_r), (w_q * cv_q, w_q * cx_q, jnp.stack([q_q, qd_q], axis=0), w_q * caps_q)

    if nq_loc == 1:
        (xb_l, xb_r), (cv0, cx0, qqd0, caps0) = _one_q_step((z_xbl, z_xbr), (kq[0], kinv_q[0], c[0], w[0]))
        return _assemble_xb(xb_l, xb_r, nb, plan), (cv0[None], cx0[None], qqd0[None], caps0[None])

    (xb_l, xb_r), (cv_all, cx_all, qqd_all, caps_all) = lax.scan(
        _one_q_step, (z_xbl, z_xbr), (kq, kinv_q, c, w))
    return _assemble_xb(xb_l, xb_r, nb, plan), (cv_all, cx_all, qqd_all, caps_all)


def _pack_ordered_psum(cv_s, cx_s, grad, axes, caps=None):
    """Single rank-ordered all-reduce over ``axes`` packing ``(cv_s, cx_s, grad)`` and, when given, ``caps``."""
    if caps is None:
        if not axes:
            return cv_s, cx_s, grad
        packed = jnp.concatenate([jnp.stack([cv_s, cx_s]).astype(grad.dtype), grad.reshape(-1)])
        reduced = ordered_psum(packed, axes)
        return reduced[0], reduced[1], reduced[2:].reshape(grad.shape)
    if not axes:
        return cv_s, cx_s, grad, caps
    n_c = caps.size
    packed = jnp.concatenate([jnp.stack([cv_s, cx_s]).astype(grad.dtype), caps.reshape(-1).astype(grad.dtype),
                              grad.reshape(-1)])
    reduced = ordered_psum(packed, axes)
    return reduced[0], reduced[1], reduced[2 + n_c:].reshape(grad.shape), reduced[2:2 + n_c].reshape(caps.shape)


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
_IBZ_PERM_CACHE: dict = {} # 1-slot: (id(tbl), mesh, m_pad) -> (tbl, perm_u_np, (perm_k_d, inv_perm_k_d))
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


def _ibz_perms_dev(tbl: IBZKTable, u_np: np.ndarray, mesh, m_pad: int | None = None):
    """Return cached device ``(perm_k, inv_perm_k)`` if ``u_np`` is orbit-closed under ``tbl`` ops, else ``None``."""
    m = int(u_np.shape[0])
    m_p = m if m_pad is None else int(m_pad)
    key = (id(tbl), mesh, m_p)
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
    if m_p > m:
        tail = np.broadcast_to(np.arange(m, m_p, dtype=np.int32), (tbl.nk, m_p - m))
        perm_k = np.ascontiguousarray(np.concatenate([perm_k, tail], axis=1))
        inv_perm_k = np.ascontiguousarray(np.concatenate([inv_perm_k, tail], axis=1))
    dev_pair = (device_put_process_local(perm_k, rep), device_put_process_local(inv_perm_k, rep))
    _IBZ_PERM_CACHE[key] = (tbl, perm_u, dev_pair)
    return dev_pair


def _eval_psi(psi_pack, rows, lattice, u, g_bounds, use_nufft: bool, nb: int, ns: int,
              nufft_w: int, nufft_beta: float, chunk_bytes: int, budget: int = 1 << 34):
    """Unified Step 1 wavefunction evaluation (exact 1D phase tables or ES Type-2 3D NUFFT)."""
    if use_nufft:
        u_psi = psi_pack[0]
        x, nufft_weights, ek = _eval_psi_nufft_all(
            u_psi, psi_pack[3], u, nb, ns, nufft_w, nufft_beta, chunk_bytes)
        return x, None, ek, u_psi, nufft_weights
    x, tables, ek = _eval_psi_all(psi_pack, rows, lattice, g_bounds, budget=budget)
    return x, tables, ek, None, None


def _objective_body(rows, lattice, psi_pack, kq, kq_t, kinv_t, c_kf, w, *,
                    plan: _WindowPlan, ridge_rel: float, g_bounds, c_axes, stream_k: bool,
                    use_nufft: bool, nb: int, ns: int, nufft_w: int, nufft_beta: float, chunk_bytes: int,
                    shard_k: bool = False, nk: int = 0, nk_pad: int = 0,
                    ibz_meta=None, perm_k=None, inv_perm_k=None,
                    hoist_x: bool = True, hoist_grams: bool = True, orbit_grad: bool = False,
                    m_logical=None, budget: int = 1 << 34):
    """Unified mesh-sharded objective & gradient body for full-BZ (q/k sharded) and IBZ modes."""
    u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
    m = rows.shape[0]
    bud = int(budget)
    norm_v, norm_x = _norms_ordered(c_kf, w, plan.no, c_axes)
    wv = -0.5 / norm_v
    wx = (-0.5 / norm_x) if plan.no > 0 else jnp.zeros_like(wv)
    x_loc, tables, ek, u_psi, nufft_weights = _eval_psi(
        psi_pack, rows, lattice, u, g_bounds, use_nufft, nb, ns, nufft_w, nufft_beta, chunk_bytes, budget=bud)
    if m_logical is not None:
        valid = jnp.arange(m, dtype=jnp.int32) < m_logical
        x_loc = jnp.where(valid[None, None, None, :], x_loc, 0.0)
    nk_loc = x_loc.shape[0]
    if stream_k:
        g_loc = None
    else:
        g_blk = (1 if (ns * m >= 2048)
                 else max(1, min(nk_loc, int(0.12 * bud) // max(1, (1 + plan.n_u) * (ns * m) ** 2 * 16))))
        g_loc = _vmap_or_scan_tiles(
            lambda x_k: _to_canon_gram(_gram_windows_stack(x_k, plan), ns, m), x_loc, nk_loc, g_blk)

    if ibz_meta is not None:
        k_to_ibz, R_k, tau_k, k_parent_vec, is_trs_k, d_spin_k = ibz_meta
        nk_full = k_to_ibz.shape[0]
        phase_k = _ibz_phases(u, R_k, tau_k, k_parent_vec, is_trs_k, perm_k)
        ibz_full = (k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k)
        ibz_short = (k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k)
        if hoist_x:
            x_blk = min(nk_full, max(1, min(16, int(0.08 * bud) // max(1, 2 * nb * ns * m * 16))))
            x_full = _vmap_or_scan_tiles(
                lambda a: _unfold_x_one(x_loc[a[0]], a[1], a[2], a[3], a[4]), ibz_short, nk_full, x_blk)
        else:
            x_full = None
        if hoist_grams and not stream_k:
            ug_blk = min(nk_full, max(1, min(16, int(0.08 * bud) // max(1, 2 * plan.n_u * (ns * m) ** 2 * 16))))
            g_full = _vmap_or_scan_tiles(
                lambda a: _unfold_gram_stack(g_loc[a[0]], a[1], a[2], a[3], a[4], ns, m), ibz_short, nk_full, ug_blk)
        else:
            g_full = None
        x_src, ibz_x = (x_full, None) if x_full is not None else (x_loc, ibz_short)
        g_src, ibz_g = (g_full, None) if g_full is not None else (g_loc, ibz_short)
    else:
        ibz_full = ibz_x = ibz_g = None
        if shard_k and c_axes:
            x_src = lax.all_gather(x_loc, c_axes, axis=0, tiled=True)[:nk]
            g_src = None if stream_k else lax.all_gather(g_loc, c_axes, axis=0, tiled=True)[:nk]
        else:
            x_src, g_src = x_loc, g_loc

    xb, (cv, cx, qqd_loc, caps_loc) = _fast_q_loop(
        x_src, g_src, kq, c_kf, w, wv, wx, plan, ridge_rel, stream_k=stream_k,
        ibz_x=ibz_x, ibz_g=ibz_g, m_logical=m_logical, budget=bud)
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
        nufft_weights=nufft_weights, budget=bud)
    cap_v, cap_x, grad, caps = _pack_ordered_psum(
        jnp.sum(cv), jnp.sum(cx), grad, c_axes, caps=jnp.sum(caps_loc, axis=0))
    j_v = 1.0 - cap_v / norm_v
    j_x = (1.0 - cap_x / norm_x) if plan.no > 0 else jnp.zeros_like(j_v)
    return 0.5 * (j_v + j_x), j_v, j_x, grad, caps


def _program_full(mesh, nk: int, nk_pad: int, plan: _WindowPlan, ridge_rel: float, g_bounds,
                  shard_mode: str, stream_k: bool, use_nufft: bool, nb: int, ns: int,
                  nufft_w: int, nufft_sigma: float, chunk_bytes: int, *,
                  padded: bool = False, budget: int | None = None):
    """Cached full-BZ jitted mesh program for ``shard_mode`` in ``('q', 'k')``."""
    bud = _rank_hbm_budget_bytes(mesh) if budget is None else int(budget)
    key = ("full", mesh, int(nk), int(nk_pad), plan, float(ridge_rel), tuple(g_bounds),
           shard_mode, bool(stream_k), bool(use_nufft), int(nb), int(ns),
           int(nufft_w), float(nufft_sigma), int(chunk_bytes), bool(padded), bud)
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    kw = dict(plan=plan, ridge_rel=ridge_rel, g_bounds=g_bounds, c_axes=c_axes, stream_k=stream_k,
              use_nufft=use_nufft, nb=nb, ns=ns, nufft_w=nufft_w,
              nufft_beta=_en.default_beta(nufft_w, nufft_sigma), chunk_bytes=chunk_bytes, budget=bud)
    if shard_mode == "q":
        if padded:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, kq, kinv, c, w, ml: _objective_body(
                    rows, lat, psi, kq, kq.T, kinv.T, c, w, m_logical=ml, **kw),
                mesh=mesh, in_specs=(rep, rep, (rep,) * 4, by_all, by_all, by_all, by_all, rep),
                out_specs=(rep,) * 5, check_vma=False))
        else:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, kq, kinv, c, w: _objective_body(
                    rows, lat, psi, kq, kq.T, kinv.T, c, w, **kw),
                mesh=mesh, in_specs=(rep, rep, (rep,) * 4, by_all, by_all, by_all, by_all),
                out_specs=(rep,) * 5, check_vma=False))
    else:
        if padded:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, kq, kqt, kinvt, c, w, ml: _objective_body(
                    rows, lat, psi, kq, kqt, kinvt, c, w, shard_k=True, nk=nk, nk_pad=nk_pad, m_logical=ml, **kw),
                mesh=mesh, in_specs=(rep, rep, (by_all,) * 4, by_all, by_all, by_all, by_all, by_all, rep),
                out_specs=(rep,) * 5, check_vma=False))
        else:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, kq, kqt, kinvt, c, w: _objective_body(
                    rows, lat, psi, kq, kqt, kinvt, c, w, shard_k=True, nk=nk, nk_pad=nk_pad, **kw),
                mesh=mesh, in_specs=(rep, rep, (by_all,) * 4, by_all, by_all, by_all, by_all, by_all),
                out_specs=(rep,) * 5, check_vma=False))
    _PROGRAMS[key] = fn
    return fn


def _program_ibz(mesh, plan: _WindowPlan, ridge_rel: float, g_bounds,
                 stream_k: bool, hoist_x: bool, hoist_grams: bool, orbit_grad: bool,
                 use_nufft: bool, nb: int, ns: int, nufft_w: int, nufft_sigma: float, chunk_bytes: int, *,
                 padded: bool = False, budget: int | None = None):
    """Cached IBZ-reduced jitted mesh program backed by unified :func:`_objective_body`."""
    bud = _rank_hbm_budget_bytes(mesh) if budget is None else int(budget)
    key = ("ibz", mesh, plan, float(ridge_rel), tuple(g_bounds), bool(stream_k), bool(hoist_x),
           bool(hoist_grams), bool(orbit_grad), bool(use_nufft), int(nb), int(ns),
           int(nufft_w), float(nufft_sigma), int(chunk_bytes), bool(padded), bud)
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    kw = dict(plan=plan, ridge_rel=ridge_rel, g_bounds=g_bounds, c_axes=c_axes, stream_k=stream_k,
              use_nufft=use_nufft, nb=nb, ns=ns, nufft_w=nufft_w,
              nufft_beta=_en.default_beta(nufft_w, nufft_sigma), chunk_bytes=chunk_bytes,
              hoist_x=hoist_x, hoist_grams=hoist_grams, orbit_grad=orbit_grad, budget=bud)
    if padded:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w, ml: _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                m_logical=ml, **kw),
            mesh=mesh, in_specs=(rep, rep, (rep,) * 4, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all, rep),
            out_specs=(rep,) * 5, check_vma=False))
    else:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w: _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk, **kw),
            mesh=mesh, in_specs=(rep, rep, (rep,) * 4, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all),
            out_specs=(rep,) * 5, check_vma=False))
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
    m_pad = _bucket_m(m)
    rows_pad = rows_np if m_pad == m else np.ascontiguousarray(np.pad(rows_np, ((0, m_pad - m), (0, 0))))
    nk = len(problem.live)
    nk_pad = -(-nk // n_dev) * n_dev
    plan = _window_plan(problem.left, problem.right, problem.n_occ)
    kq_d, kinv_d, kq_t_d, kinv_t_d, c_kf_d, w_d, n_q = _q_side(problem, mesh)
    rows_d = device_put_process_local(rows_pad, rep)
    lat_d = device_put_process_local(lat_np, rep)
    m_logical_d = device_put_process_local(np.int32(m), rep)
    nb, ns, ng = _psi_shape_cached(problem)

    tbl = _get_ibz_table(problem, ibz_tol) if ibz else None
    perms = (_ibz_perms_dev(tbl, rows_np.astype(np.float64) / lat_np.astype(np.float64)[None, :], mesh, m_pad=m_pad)
             if tbl is not None else None)
    if tbl is not None and perms is not None:
        g_bounds = _g_bounds_from_miller(problem.miller, np.asarray(problem.live, dtype=bool))
        use_nufft = _should_use_nufft_psi(
            tbl.nk_ibz, nb, ns, ng, g_bounds, n_dev, "q", budget,
            use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
        psi_ibz, meta_dev = _ibz_psi_resident(problem, tbl, mesh, g_bounds, use_nufft, nufft_w, nufft_sigma)
        c_rot_d = _ibz_c_rotated(problem, tbl, c_kf_d, kq_d, mesh)
        stream_now = _should_stream_k(tbl.nk_ibz, plan.n_u, ns, m_pad, budget, stream_k=stream_k)
        hoist_x = (nk * nb * ns * m_pad * 16) <= int(_X_HOIST_HBM_FRACTION * budget)
        hoist_grams = (not stream_now) and ((nk * plan.n_u * (ns * m_pad) ** 2 * 16) <= int(_GRAM_HBM_FRACTION * budget))
        prog = _program_ibz(
            mesh, plan, float(problem.ridge_rel), g_bounds, stream_now, hoist_x, hoist_grams,
            bool(orbit_grad), use_nufft, nb, ns, nufft_w, nufft_sigma, chunk_bytes,
            padded=True, budget=budget)
        out = prog(rows_d, lat_d, psi_ibz, meta_dev, perms[0], perms[1], kq_d, kinv_d, c_rot_d, w_d, m_logical_d)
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
        stream_now = _should_stream_k(nk, plan.n_u, ns, m_pad, budget, stream_k=stream_k)
        prog = _program_full(
            mesh, nk, nk_pad, plan, float(problem.ridge_rel), g_bounds,
            mode, stream_now, use_nufft, nb, ns, nufft_w, nufft_sigma, chunk_bytes,
            padded=True, budget=budget)
        out = (prog(rows_d, lat_d, psi_pack, kq_d, kinv_d, c_kf_d, w_d, m_logical_d) if mode == "q"
               else prog(rows_d, lat_d, psi_pack, kq_d, kq_t_d, kinv_t_d, c_kf_d, w_d, m_logical_d))
    j, j_v, j_x, grad, caps = (np.asarray(o.addressable_data(0)) for o in out)
    return RefineValue(float(j), float(j_v), float(j_x), grad[:m].astype(np.float64), caps.astype(np.float64))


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
