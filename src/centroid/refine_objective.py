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
import math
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
from common.fft_helpers import local_fftn3
from common.fourier_plan import LocalFourierPlan
from . import es_nufft as _en

RIDGE_REL = 1e-9    # lambda_q = RIDGE_REL tr(G_q) / N

_PSI_G_HBM_FRACTION = 0.15
_GRAM_HBM_FRACTION = 0.25
_X_HOIST_HBM_FRACTION = 0.20
_STEP1_NUFFT_HBM_FRACTION = 0.20
_UB_HBM_FRACTION = 0.20
_KCONV_HBM_FRACTION = 0.20
_UB_W_DEFAULT = 9
_UB_SIGMA_DEFAULT = 1.5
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
    trs_allowed : whether time-reversal symmetry is authorized for ``build_ibz_k_table`` (from ``SymMaps.trs_allowed``).
    ibz_table : optional pre-built verified :class:`IBZKTable` (e.g. built directly from ``SymMaps`` in ``refine_stage``).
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
    trs_allowed: bool = False
    ibz_table: IBZKTable | None = None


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
    R_grp: np.ndarray | None = None         # (n_grp, 3, 3) float64 verified electronic group
    tau_grp: np.ndarray | None = None       # (n_grp, 3) float64 fractional translations
    trs_grp: np.ndarray | None = None       # (n_grp,) bool TRS flags of electronic group
    k_perm_grp: np.ndarray | None = None    # (n_grp, nk) int32 k -> g . k permutation
    grp_to_uniq: np.ndarray | None = None   # (n_grp,) int32 index into (R_uniq, tau_uniq)
    D_spin_grp: np.ndarray | None = None    # (n_grp, ns, ns) complex128 spinor action of electronic group
    is_sym_exact: bool = False              # True when constructed directly from SymMaps (WfnLoader unfold)
    parent_stab: list | None = None         # optional per-parent verified stabilizer data (double-coset)
    ibz_kg0_phase: np.ndarray | None = None # (nk,) complex128 scalar phase for SymMaps real-space u_l unfold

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
               else [t_mat @ d_su2, t_mat @ np.conj(d_su2), t_mat @ np.conj(d_su2.T), t_mat, eye_s])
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

    parent_arr = np.asarray(parent_k, dtype=np.int32)
    # Verify full electronic symmetry group (for exact G_q little-group orbit folding)
    R_grp = tau_grp = trs_grp = k_perm_grp = grp_to_uniq = D_spin_grp = None
    if nk_ibz * nb * ngmax <= 50_000_000:
        cand_R, cand_tau, cand_trs, cand_kp, cand_u, cand_d = [], [], [], [], [], []
        # Identity first
        id_u = _register_op(id_op if id_op >= 0 else -1)
        cand_R.append(np.eye(3, dtype=np.float64))
        cand_tau.append(np.zeros(3, dtype=np.float64))
        cand_trs.append(False)
        cand_kp.append(np.arange(nk, dtype=np.int32))
        cand_u.append(id_u)
        cand_d.append(eye_s)
        for trs_flag in trs_modes:
            sign = -1.0 if trs_flag else 1.0
            for s_idx in range(n_sym):
                if (not trs_flag) and s_idx == id_op:
                    continue
                Rs = R_all[s_idx]
                Rs_f = R_all_f64[s_idx]
                taus = tau_all[s_idx]
                kp_op = _k_perm_for_op(kpts, Rs_f, trs_flag)
                if kp_op is None:
                    continue
                if el_arr is not None:
                    p_imgs = kp_op[parent_arr]
                    if float(np.max(np.abs(el_arr[p_imgs, :nb] - el_arr[parent_arr, :nb]))) > max(1e-4, 100.0 * tol):
                        continue
                # Try each spinor candidate consistently across all nk_ibz parents
                spin_cands = _spin_candidates(int(s_idx), trs_flag)
                # Pre-build G-mapped parent wavefunctions once per s_idx/trs_flag
                mapped_parents = []
                g_ok = True
                for p_slot in range(nk_ibz):
                    p_ik = int(parent_arr[p_slot])
                    k_img = int(kp_op[p_ik])
                    # Fast skip if this exact (s_idx, trs_flag) already matched k_img -> p_slot
                    if (int(k_to_ibz[k_img]) == p_slot
                            and bool(is_trs[k_img]) == trs_flag
                            and np.allclose(R_k[k_img], Rs_f, atol=1e-12)
                            and np.allclose((tau_k[k_img] - taus) - np.rint(tau_k[k_img] - taus), 0.0, atol=1e-9)):
                        mapped_parents.append((k_img, None, D_spin[k_img]))
                        continue
                    k0 = kpts[p_ik]
                    kc = kpts[k_img]
                    g0_vec = g_active[p_ik]
                    ng_0 = len(g0_vec)
                    ng_c = len(live_idx[k_img])
                    gs_shift = np.rint(kc - sign * (k0 @ Rs_f)).astype(np.int64)
                    g_prime = int(sign) * (g0_vec @ Rs) - gs_shift[None, :]
                    c0 = _get_live_k(p_ik)
                    if use_packed and ng_c > 0 and ng_0 > 0:
                        c_keys_sorted, c_order = g_sorted_tables[k_img]
                        gp_keys = _pack_g_int64(g_prime)
                        pos = np.searchsorted(c_keys_sorted, gp_keys, side="right") - 1
                        in_b = pos >= 0
                        safe_pos = np.where(in_b, pos, 0)
                        hit_g = in_b & (c_keys_sorted[safe_pos] == gp_keys)
                        dst_idx = np.where(hit_g, c_order[safe_pos], -1)
                        if not np.all(hit_g):
                            miss_p = np.flatnonzero(~hit_g)
                            if float(np.max(np.abs(c0[:, :, miss_p]))) > tol:
                                g_ok = False
                                break
                    else:
                        gmap_c = g_sorted_tables[k_img] if isinstance(g_sorted_tables[k_img], dict) else {}
                        dst_idx = np.empty(ng_0, dtype=np.int64)
                        for j in range(ng_0):
                            gp = g_prime[j]
                            slot = gmap_c.get((int(gp[0]), int(gp[1]), int(gp[2])), -1)
                            if slot < 0:
                                if float(np.max(np.abs(c0[:, :, j]))) > tol:
                                    g_ok = False
                                    break
                                dst_idx[j] = -1
                            else:
                                dst_idx[j] = slot
                        if not g_ok:
                            break
                    c_src = np.conj(c0) if trs_flag else c0
                    if np.any(np.abs(taus) > 1e-14):
                        kg_dot_tau = (kc[None, :] + g_prime.astype(np.float64)) @ taus
                        c_src = c_src * np.exp((-2j * np.pi) * kg_dot_tau)[None, None, :]
                    valid_m = dst_idx >= 0
                    if np.all(valid_m) and ng_0 == ng_c and ng_c > 0:
                        inv_dst = np.empty(ng_c, dtype=np.intp)
                        inv_dst[dst_idx] = np.arange(ng_c, dtype=np.intp)
                        c_map = np.take(c_src, inv_dst, axis=-1)
                    else:
                        c_map = np.zeros((nb, ns, ng_c), dtype=np.complex128)
                        c_map[:, :, dst_idx[valid_m]] = c_src[:, :, valid_m]
                    mapped_parents.append((k_img, c_map, None))
                if not g_ok:
                    continue
                for _, d_cand in spin_cands:
                    all_p_ok = True
                    for k_img, c_map, pre_d in mapped_parents:
                        if c_map is None:
                            if ns > 1 and not (np.allclose(pre_d, d_cand, atol=1e-7) or np.allclose(pre_d, -d_cand, atol=1e-7)):
                                d_rel = d_cand @ pre_d.conj().T
                                if _check_slab_unitary_match(_get_live_k(k_img), _apply_spin(d_rel, _get_live_k(k_img)), subslabs_all[k_img], tol) is None:
                                    all_p_ok = False
                                    break
                            continue
                        if _check_slab_unitary_match(_get_live_k(k_img), _apply_spin(d_cand, c_map),
                                                     subslabs_all[k_img], tol) is None:
                            all_p_ok = False
                            break
                    if all_p_ok:
                        cand_R.append(Rs_f)
                        cand_tau.append(taus)
                        cand_trs.append(trs_flag)
                        cand_kp.append(kp_op)
                        cand_u.append(_register_op(int(s_idx)))
                        cand_d.append(d_cand)
                        break
        closed = _close_group_ops(cand_R, cand_tau, cand_trs, cand_kp, cand_u, cand_d)
        if closed is not None:
            R_grp, tau_grp, trs_grp, k_perm_grp, grp_to_uniq, D_spin_grp = closed

    R_uniq = np.array([np.eye(3, dtype=np.float64) if s < 0 else R_all_f64[s] for s in op_key_list])
    tau_uniq = np.array([np.zeros(3, dtype=np.float64) if s < 0 else tau_all[s].astype(np.float64) for s in op_key_list])
    return IBZKTable(
        nk=nk, nk_ibz=nk_ibz, nb=nb, parent_k=parent_arr, k_to_ibz=k_to_ibz,
        R_k=R_k, tau_k=tau_k, is_trs=is_trs, D_spin=D_spin, u_blocks=u_blocks,
        R_uniq=R_uniq, tau_uniq=tau_uniq, k_to_uniq=k_to_uniq,
        k_parent_vec=kpts[parent_arr[k_to_ibz]],
        R_grp=R_grp, tau_grp=tau_grp, trs_grp=trs_grp, k_perm_grp=k_perm_grp,
        grp_to_uniq=grp_to_uniq, D_spin_grp=D_spin_grp,
    )


def _k_perm_for_op(kpts: np.ndarray, r_f64: np.ndarray, is_trs: bool) -> np.ndarray | None:
    """Return ``(nk,) int32`` bijection ``k -> sign * (k @ R) mod 1`` or ``None`` if not a bijection."""
    nk = len(kpts)
    sign = -1.0 if is_trs else 1.0
    k_img = sign * (kpts @ r_f64)
    if nk <= 256:
        dk = k_img[:, None, :] - kpts[None, :, :]
        errs = np.abs(dk - np.rint(dk)).max(axis=2)
        perm = np.argmin(errs, axis=1)
        if float(errs[np.arange(nk), perm].max()) > 1e-6 or len(np.unique(perm)) != nk:
            return None
        return perm.astype(np.int32)
    scale = 1000000
    k_mod = np.mod(kpts, 1.0)
    k_mod[k_mod >= 1.0 - 1e-9] = 0.0
    lookup = {tuple(int(v) % scale for v in np.rint(row * scale)): i for i, row in enumerate(k_mod)}
    img_mod = np.mod(k_img, 1.0)
    img_mod[img_mod >= 1.0 - 1e-9] = 0.0
    perm = np.empty(nk, dtype=np.int32)
    seen = np.zeros(nk, dtype=bool)
    for i, row in enumerate(img_mod):
        key = tuple(int(v) % scale for v in np.rint(row * scale))
        j = lookup.get(key, -1)
        if j < 0 or seen[j]:
            return None
        dk = k_img[i] - kpts[j]
        if float(np.abs(dk - np.rint(dk)).max()) > 1e-6:
            return None
        seen[j] = True
        perm[i] = j
    return perm


def _close_group_ops(R_list, tau_list, trs_list, kp_list, uniq_list, d_list):
    """Filter candidate electronic ops to a verified closed group (with identity at slot 0)."""
    n = len(R_list)
    if n <= 1:
        return None
    R_int = [np.rint(r).astype(np.int64) for r in R_list]
    Rinv_int = [np.rint(np.linalg.inv(r)).astype(np.int64) for r in R_list]

    def _prune(seed: list[int]) -> list[int]:
        keep = list(seed)
        while len(keep) > 1:
            by_key: dict[tuple[bytes, bool], list[int]] = {}
            for idx in keep:
                by_key.setdefault((R_int[idx].tobytes(), bool(trs_list[idx])), []).append(idx)

            def _has(r_m, tau_v, tr_b):
                for c_idx in by_key.get((r_m.tobytes(), bool(tr_b)), ()):
                    dt = tau_v - tau_list[c_idx]
                    if float(np.abs(dt - np.rint(dt)).max()) <= 1e-5:
                        return True
                return False

            bad = set()
            for i in keep:
                if i == 0:
                    continue
                if not _has(Rinv_int[i], -(R_int[i] @ tau_list[i]), trs_list[i]):
                    bad.add(i)
                    continue
                for j in keep:
                    r_ij = R_int[j] @ R_int[i]
                    t_ij = Rinv_int[i] @ tau_list[j] + tau_list[i]
                    if not _has(r_ij, t_ij, bool(trs_list[i]) ^ bool(trs_list[j])):
                        bad.add(i)
                        bad.add(j)
            bad.discard(0)
            if not bad:
                break
            keep = [i for i in keep if i not in bad]
        return keep

    keep = _prune(list(range(n)))
    if any(trs_list):
        keep_notrs = _prune([i for i in range(n) if not trs_list[i]])
        if len(keep_notrs) > len(keep):
            keep = keep_notrs
    if len(keep) <= 1:
        return None
    return (
        np.asarray([R_list[i] for i in keep], dtype=np.float64),
        np.asarray([tau_list[i] for i in keep], dtype=np.float64),
        np.asarray([trs_list[i] for i in keep], dtype=bool),
        np.asarray([kp_list[i] for i in keep], dtype=np.int32),
        np.asarray([uniq_list[i] for i in keep], dtype=np.int32),
        np.asarray([d_list[i] for i in keep], dtype=np.complex128),
    )


def build_ibz_k_table_from_sym(sym, kpts, left: tuple[int, int], right: tuple[int, int], n_occ: int,
                               nb: int, *, nspinor: int = 1, k_raw_exact: np.ndarray | None = None,
                               energies_full: np.ndarray | None = None, h0: int = 0) -> IBZKTable | None:
    """Build exact :class:`IBZKTable` directly from ``SymMaps`` in < 1 ms (zero full-BZ WFN scan).

    Matches ``WfnLoader``'s ``unfold_psi`` convention identically:
      - ``R_k[ik] = sym.sym_matrices[s]``, ``tau_k[ik] = exact(sym.translations[s] / 2pi)``,
        ``is_trs[ik] = sym_idx_k[ik] >= n_tran``, ``D_spin[ik] = sym.spinor_action(sym_idx_k[ik])``.
      - Exact global scalar phase ``alpha_k = exp(2 pi i sign_k (k_bar @ R_k) . tau_k)`` in
        ``u_blocks[ik]`` (``None`` when ``|alpha_k - 1| <= 1e-13`` -> zero gauge rotation!).
      - Verified electronic group ``(R_grp, tau_grp, trs_grp, k_perm_grp)`` from
        ``sym.active_symmetry_rows`` whenever window boundaries do not cut a degenerate multiplet.
    """
    from fractions import Fraction

    if sym is None or not all(
        hasattr(sym, a) for a in ("irr_idx_k", "sym_idx_k", "kirr_fullids", "sym_matrices", "translations", "spinor_action")
    ):
        return None
    irr_idx_k = np.asarray(sym.irr_idx_k, dtype=np.int64)
    sym_idx_k = np.asarray(sym.sym_idx_k, dtype=np.int64)
    kirr_fullids = np.asarray(sym.kirr_fullids, dtype=np.int64)
    kpts = np.asarray(kpts, dtype=np.float64)
    nk = len(kpts)
    if nk <= 1 or len(irr_idx_k) != nk or len(sym_idx_k) != nk:
        return None
    used_irr, k_to_ibz = np.unique(irr_idx_k, return_inverse=True)
    nk_ibz = len(used_irr)
    if nk_ibz >= nk:
        return None

    R_sym_raw = np.asarray(sym.sym_matrices, dtype=np.int64)
    n_tran = len(R_sym_raw)
    if n_tran <= 0:
        return None
    R_sym = R_sym_raw.astype(np.float64)
    tau_raw = np.asarray(sym.translations[:n_tran], dtype=np.float64) / (2.0 * np.pi)
    tau_sym = tau_raw.copy()
    for idx in np.ndindex(tau_sym.shape):
        frac = Fraction(float(tau_sym[idx])).limit_denominator(48)
        if abs(float(frac) - float(tau_sym[idx])) <= 1e-6:
            tau_sym[idx] = float(frac)

    eye3 = np.eye(3, dtype=np.float64)
    parent_k = np.empty(nk_ibz, dtype=np.int32)
    for p_slot, kbar in enumerate(used_irr):
        full_id = int(kirr_fullids[int(kbar)])
        if not (0 <= full_id < nk) or int(irr_idx_k[full_id]) != int(kbar):
            return None
        sr = int(sym_idx_k[full_id])
        if sr >= n_tran:
            return None
        if not (np.allclose(R_sym[sr], eye3, atol=1e-12) and np.allclose(tau_sym[sr] % 1.0, 0.0, atol=1e-12)):
            return None
        parent_k[p_slot] = full_id

    ns = int(nspinor)
    D_spin = np.asarray(sym.spinor_action(sym_idx_k.astype(np.int32), nspinor=ns), dtype=np.complex128)
    k_to_ibz_i32 = k_to_ibz.astype(np.int32)
    k_parent_vec = kpts[parent_k[k_to_ibz_i32]]
    k_bar_per_p = (kpts[parent_k] if k_raw_exact is None
                   else np.asarray(k_raw_exact, dtype=np.float64))

    op_key_list: list[int] = []
    op_key_to_uniq: dict[int, int] = {}

    def _reg(s_i: int) -> int:
        if s_i not in op_key_to_uniq:
            op_key_to_uniq[s_i] = len(op_key_list)
            op_key_list.append(s_i)
        return op_key_to_uniq[s_i]

    R_k = np.zeros((nk, 3, 3), dtype=np.float64)
    tau_k = np.zeros((nk, 3), dtype=np.float64)
    is_trs = np.zeros(nk, dtype=bool)
    k_to_uniq = np.zeros(nk, dtype=np.int32)
    ibz_kg0_phase = np.ones(nk, dtype=np.complex128)
    u_blocks: list = [None] * nk
    for ik in range(nk):
        sr = int(sym_idx_k[ik])
        tr = sr >= n_tran
        s = sr % n_tran
        R_k[ik] = R_sym[s]
        tau_k[ik] = tau_sym[s]
        is_trs[ik] = tr
        k_to_uniq[ik] = _reg(s)
        if np.any(np.abs(tau_sym[s]) > 1e-14):
            sign = -1.0 if tr else 1.0
            p_slot = int(k_to_ibz_i32[ik])
            phi_g = 2.0 * np.pi * sign * float((k_bar_per_p[p_slot] @ R_sym[s]) @ tau_sym[s])
            alpha = complex(np.exp(1j * phi_g))
            if abs(alpha - 1.0) > 1e-13:
                blk1 = np.array([[alpha]], dtype=np.complex128)
                u_blocks[ik] = [(b, b + 1, blk1) for b in range(nb)]
            dk_p = k_parent_vec[ik] - k_bar_per_p[p_slot]
            if np.any(np.abs(dk_p) > 1e-14):
                ibz_kg0_phase[ik] = complex(np.exp((-2j * np.pi) * sign * float((dk_p @ R_sym[s]) @ tau_sym[s])))

    # Build verified electronic symmetry group from SymMaps.active_symmetry_rows when window edges are multiplet-clean
    edges_clean = True
    if energies_full is not None:
        el_f = np.asarray(energies_full, dtype=np.float64)
        nb_tot = int(el_f.shape[-1])
        (l0, l1), (r0, r1) = (int(left[0]) + h0, int(left[1]) + h0), (int(right[0]) + h0, int(right[1]) + h0)
        o1 = min(max(int(n_occ) + h0, r0), r1)
        for edge in {l0, l1, r0, r1, o1}:
            if 0 < edge < nb_tot:
                if float(np.min(np.abs(el_f[:, edge] - el_f[:, edge - 1]))) <= 1e-4:
                    edges_clean = False
                    break

    R_grp = tau_grp = trs_grp = k_perm_grp = grp_to_uniq = D_spin_grp = None
    if edges_clean:
        active = np.asarray(getattr(sym, "active_symmetry_rows", np.arange(n_tran)), dtype=np.int64)
        id_row = next(
            (int(r) for r in active
             if r < n_tran and np.allclose(R_sym[int(r)], eye3, atol=1e-12)
             and np.allclose(tau_sym[int(r)] % 1.0, 0.0, atol=1e-12)),
            -1,
        )
        if id_row >= 0:
            ordered_rows = [id_row] + [int(r) for r in active if int(r) != id_row]
            d_active = np.asarray(sym.spinor_action(np.asarray(ordered_rows, dtype=np.int32), nspinor=ns),
                                  dtype=np.complex128)
            cand_R, cand_tau, cand_trs, cand_kp, cand_u, cand_d = [], [], [], [], [], []
            for idx_r, r in enumerate(ordered_rows):
                tr = r >= n_tran
                s = r % n_tran
                kp_op = _k_perm_for_op(kpts, R_sym[s], tr)
                if kp_op is None:
                    continue
                cand_R.append(R_sym[s])
                cand_tau.append(tau_sym[s])
                cand_trs.append(tr)
                cand_kp.append(kp_op)
                cand_u.append(_reg(s))
                cand_d.append(d_active[idx_r])
            closed = _close_group_ops(cand_R, cand_tau, cand_trs, cand_kp, cand_u, cand_d)
            if closed is not None:
                R_grp, tau_grp, trs_grp, k_perm_grp, grp_to_uniq, D_spin_grp = closed

    R_uniq = np.array([R_sym[s] for s in op_key_list], dtype=np.float64)
    tau_uniq = np.array([tau_sym[s] for s in op_key_list], dtype=np.float64)
    return IBZKTable(
        nk=nk, nk_ibz=nk_ibz, nb=nb, parent_k=parent_k, k_to_ibz=k_to_ibz_i32,
        R_k=R_k, tau_k=tau_k, is_trs=is_trs, D_spin=D_spin, u_blocks=u_blocks,
        R_uniq=R_uniq, tau_uniq=tau_uniq, k_to_uniq=k_to_uniq,
        k_parent_vec=k_parent_vec,
        R_grp=R_grp, tau_grp=tau_grp, trs_grp=trs_grp, k_perm_grp=k_perm_grp,
        grp_to_uniq=grp_to_uniq, D_spin_grp=D_spin_grp, is_sym_exact=True,
        ibz_kg0_phase=ibz_kg0_phase,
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


def _rank_index_and_size(c_axes):
    """Flat rank index ``0 .. P-1`` and total size ``P`` across ``c_axes``."""
    r = lax.axis_index(c_axes[0])
    n = int(lax.axis_size(c_axes[0]))
    for ax in c_axes[1:]:
        sz = int(lax.axis_size(ax))
        r = r * sz + lax.axis_index(ax)
        n *= sz
    return r, n


def _gram_windows_stack_sharded(x_k, plan: _WindowPlan, r_idx, n_dev: int):
    """Rank-local partial Gram stack ``(n_u, ns*M, ns*M)`` contracting this rank's ``1/P`` band slice per segment."""
    nb, ns, m = x_k.shape
    nsm = ns * m
    x_mat = x_k.reshape(nb, nsm)
    out = [None] * plan.n_u
    for lo, hi, slots in plan.segs:
        w = hi - lo
        chunk = -(-w // n_dev)
        w_pad = chunk * n_dev
        a = x_mat[lo:hi]
        if w_pad > w:
            a = jnp.pad(a, ((0, w_pad - w), (0, 0)))
        a_loc = lax.dynamic_slice_in_dim(a, r_idx * chunk, chunk, axis=0)
        s = jnp.conj(_pin_rm(jnp.conj(a_loc).T @ a_loc))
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


def _l_wrap_uniq(u, R_uniq, tau_uniq, perm_u):
    """Exact integer lattice wraps ``L_{s, mu} = rint(R_s (u_mu - tau_s) - u_{perm_u[s, mu]}) -> (n_uniq, M, 3)``."""
    v = jnp.einsum("umi,uji->umj", u[None, :, :] - tau_uniq[:, None, :], R_uniq)
    return jnp.rint(v - u[perm_u])


def _is_id_k_mask(tbl: IBZKTable) -> np.ndarray:
    """Boolean ``(nk,)`` mask: True where child ``k`` is an identity unfold of its IBZ parent."""
    eye_r = np.eye(3, dtype=np.float64)
    eye_s = np.eye(tbl.D_spin.shape[1], dtype=np.complex128)
    mask = np.zeros(tbl.nk, dtype=bool)
    for ik in range(tbl.nk):
        if (not tbl.is_trs[ik]
                and np.allclose(tbl.R_k[ik], eye_r, atol=1e-12)
                and np.allclose(tbl.tau_k[ik] % 1.0, 0.0, atol=1e-12)
                and np.allclose(tbl.D_spin[ik], eye_s, atol=1e-12)):
            mask[ik] = True
    return mask


def _build_gq_tables(tbl: IBZKTable, kpts: np.ndarray, kq_sel: np.ndarray):
    """Build exact per-q little-group ``G_q`` and ``G_q``-orbit tables for padded ``kq_sel (nq_pad, nk)``.

    Returns ``(q_vecs, n_g, g_uniq, g_trs, n_orb, rep_k, rep_kp, rep_w)`` (all leading axis ``nq_pad``)
    or ``None`` if no ``q`` has a nontrivial little group ``|G_q| > 1``.
    """
    if tbl.k_perm_grp is None or tbl.grp_to_uniq is None or tbl.trs_grp is None:
        return None
    k_perm = np.asarray(tbl.k_perm_grp, dtype=np.int32)         # (n_grp, nk)
    grp_u = np.asarray(tbl.grp_to_uniq, dtype=np.int32)         # (n_grp,)
    grp_tr = np.asarray(tbl.trs_grp, dtype=bool)                # (n_grp,)
    n_grp, nk = k_perm.shape
    if n_grp <= 1:
        return None
    kpts = np.asarray(kpts, dtype=np.float64)
    kq_sel = np.asarray(kq_sel, dtype=np.int32)
    nq_pad = kq_sel.shape[0]
    parent_set = set(int(x) for x in tbl.parent_k)

    q_vecs = np.zeros((nq_pad, 3), dtype=np.float64)
    g_lists, orb_lists = [], []
    max_g = 1
    max_orb = 1
    total_orbs = 0
    for iq in range(nq_pad):
        kq_r = kq_sel[iq]
        qv = kpts[int(kq_r[0])] - kpts[0]
        dk = (kpts[kq_r] - kpts) - qv[None, :]
        if float(np.abs(dk - np.rint(dk)).max()) > 1e-8:
            return None
        q_vecs[iq] = qv
        gq_idx = [g for g in range(n_grp) if np.array_equal(k_perm[g, kq_r], kq_r[k_perm[g]])]
        if not gq_idx:
            return None
        g_lists.append(gq_idx)
        max_g = max(max_g, len(gq_idx))
        kp_gq = k_perm[gq_idx]                                  # (|G_q|, nk)
        visited = np.zeros(nk, dtype=bool)
        orbs = []
        for k0 in range(nk):
            if visited[k0]:
                continue
            members = np.unique(kp_gq[:, k0])
            visited[members] = True
            # Prefer an IBZ parent as representative so its left Gram needs zero unfold
            rep = next((int(m_k) for m_k in members if int(m_k) in parent_set), int(members[0]))
            orbs.append((rep, int(kq_r[rep]), float(members.size) / float(len(gq_idx))))
        orb_lists.append(orbs)
        max_orb = max(max_orb, len(orbs))
        total_orbs += len(orbs)

    if max_g <= 1 or total_orbs >= nq_pad * nk:
        return None

    n_g = np.array([len(gl) for gl in g_lists], dtype=np.int32)
    g_uniq = np.zeros((nq_pad, max_g), dtype=np.int32)
    g_trs = np.zeros((nq_pad, max_g), dtype=bool)
    n_orb = np.array([len(ol) for ol in orb_lists], dtype=np.int32)
    rep_k = np.zeros((nq_pad, max_orb), dtype=np.int32)
    rep_kp = np.zeros((nq_pad, max_orb), dtype=np.int32)
    rep_w = np.zeros((nq_pad, max_orb), dtype=np.float64)
    for iq in range(nq_pad):
        gl = g_lists[iq]
        g_uniq[iq, :len(gl)] = grp_u[gl]
        g_trs[iq, :len(gl)] = grp_tr[gl]
        for j, (rk, rkp, rw) in enumerate(orb_lists[iq]):
            rep_k[iq, j] = rk
            rep_kp[iq, j] = rkp
            rep_w[iq, j] = rw
    return q_vecs, n_g, g_uniq, g_trs, n_orb, rep_k, rep_kp, rep_w


def _reynolds_forward(h2, q_vec, n_g_q, g_uniq_q, g_trs_q, perm_u, l_wrap_u):
    """Exact ``G_q`` Reynolds projection of ``h2 (2, M, M)`` over ``n_g_q`` little-group operations."""
    def body(i, acc):
        s = g_uniq_q[i]
        tr = g_trs_q[i]
        pg = perm_u[s]
        sign = jnp.where(tr, -1.0, 1.0)
        ph = jnp.exp((2j * jnp.pi) * (sign * jnp.einsum("mi,i->m", l_wrap_u[s], q_vec)))
        a = jnp.take(jnp.take(h2, pg, axis=-2, mode="clip"), pg, axis=-1, mode="clip")
        a = jnp.where(tr, jnp.conj(a), a)
        return acc + a * (ph[None, :, None] * jnp.conj(ph)[None, None, :])

    return lax.fori_loop(0, n_g_q, body, jnp.zeros_like(h2))


def _reynolds_adjoint(q2, q_vec, n_g_q, g_uniq_q, g_trs_q, inv_perm_u, l_wrap_u):
    """Exact adjoint of :func:`_reynolds_forward` wrt ``Re <q2, h2>`` on ``(2, M, M)``."""
    def body(i, acc):
        s = g_uniq_q[i]
        tr = g_trs_q[i]
        ipg = inv_perm_u[s]
        sign = jnp.where(tr, -1.0, 1.0)
        ph = jnp.exp((2j * jnp.pi) * (sign * jnp.einsum("mi,i->m", l_wrap_u[s], q_vec)))
        t = q2 * (jnp.conj(ph)[None, :, None] * ph[None, None, :])
        t = jnp.take(jnp.take(t, ipg, axis=-2, mode="clip"), ipg, axis=-1, mode="clip")
        t = jnp.where(tr, jnp.conj(t), t)
        return acc + t

    return lax.fori_loop(0, n_g_q, body, jnp.zeros_like(q2))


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
    """Gather ``x (B, ns, M_in)`` along axis -1 by ``idx (M_out,)`` via compact 1D gather (zero 3D index / 4D transpose)."""
    return jnp.take(x.reshape(-1, x.shape[-1]), idx, axis=-1, mode="clip").reshape(x.shape[:-1] + (idx.shape[0],))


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


def _nufft_stream_params(nufft_w: int, nufft_sigma: float) -> tuple[int, float]:
    """Streaming ES-NUFFT ``(w, sigma)``: ``(9, 1.5)`` at ``w >= 8`` (exact ``beta=12*pi`` as ``(8, 2.0)``, 2.3x less HBM)."""
    w_i = int(nufft_w)
    if w_i >= 8:
        return max(w_i, 9), min(float(nufft_sigma), 1.5)
    return w_i, float(nufft_sigma)


def _nufft_band_chunk_size(nb: int, ns: int, g_bounds, nufft_w: int, nufft_sigma: float,
                           budget: int, requested="auto") -> int:
    """Auto-size band chunk ``B_chunk`` for streaming ES-NUFFT so one chunk stays <= 10-15% HBM (<= 3 GiB)."""
    nb_i = int(nb)
    if requested != "auto" and requested is not None:
        return max(1, min(nb_i, int(requested)))
    per_band = _en.nufft_grid_bytes(int(ns), g_bounds, w=nufft_w, sigma=nufft_sigma, itemsize=16)
    target = min(int(0.15 * int(budget)) // 2, 3 << 30)
    max_b = max(1, target // max(1, per_band))
    b_ch = max(1, min(nb_i, 128, max_b))
    if b_ch < nb_i and b_ch > 64 and b_ch * per_band > (3 << 30):
        b_ch = 64
    return b_ch


def _window_chunk_masks(nb: int, plan: _WindowPlan, b_chunk: int) -> np.ndarray:
    """Host float64 mask ``(n_u, n_ch, b_chunk)`` indicating membership of padded bands in each deduplicated window."""
    n_ch = -(-int(nb) // int(b_chunk))
    nb_pad = n_ch * int(b_chunk)
    masks = np.zeros((plan.n_u, nb_pad), dtype=np.float64)
    for lo, hi, slots in plan.segs:
        for s in slots:
            masks[s, lo:hi] = 1.0
    return masks.reshape(plan.n_u, n_ch, int(b_chunk))


def _eval_psi_nufft_chunked(psi_pack, u, g_bounds, nb: int, ns: int, nufft_w: int,
                            stream_sigma: float, stream_beta: float, chunk_bytes: int, b_chunk: int):
    """Band-chunked streaming ES-NUFFT forward via a single static ``lax.scan`` (O(B_chunk) HBM)."""
    psi_c, miller, live, kpts = psi_pack
    m = u.shape[0]
    grid_shape = _en.oversampled_grid(g_bounds, w=nufft_w, sigma=stream_sigma)
    weights = _en.prepare_eval_weights(u, grid_shape, w=nufft_w, beta=stream_beta, need_grad=True)
    ek = jnp.exp((2j * jnp.pi) * (kpts @ u.T))
    n_ch = -(-int(nb) // int(b_chunk))
    nb_pad = n_ch * int(b_chunk)
    pad_b = nb_pad - int(nb)

    def one_k(a):
        cg, gk, lv, kv, ekk = a
        cg_p = cg if pad_b == 0 else jnp.pad(cg, ((0, pad_b), (0, 0), (0, 0)))
        cg_b = jnp.where(lv[None, None, :], cg_p.reshape(n_ch, b_chunk * ns, cg.shape[-1]), 0.0)
        g_live = jnp.where(lv[:, None], gk, jnp.int32(0))

        def step(_, c_blk):
            u_blk = _en.prepare_sparse(c_blk, g_live, g_bounds, w=nufft_w, sigma=stream_sigma, beta=stream_beta)
            y_blk = _en.eval_bloch_nufft(
                u_blk, kv, u, scale=1.0, w=nufft_w, beta=stream_beta, chunk_bytes=chunk_bytes,
                weights=weights, ek=ekk)
            return None, y_blk.reshape(b_chunk, ns, m)

        _, y_all = lax.scan(step, None, cg_b)
        return y_all.reshape(nb_pad, ns, m)[:nb]

    return lax.map(one_k, (psi_c, miller, live, kpts, ek)), weights, ek


def _pull_psi_nufft_chunked_one(psi_k, miller_k, live_k, kvec, u, bar_x_k, x_k, g_bounds,
                                nufft_w: int, stream_sigma: float, stream_beta: float,
                                chunk_bytes: int, weights, ek_k, b_chunk: int):
    """Band-chunked streaming ES-NUFFT pullback of one k via a single static ``lax.scan`` (O(B_chunk) HBM)."""
    nb, ns, ng = psi_k.shape
    m = u.shape[0]
    n_ch = -(-int(nb) // int(b_chunk))
    nb_pad = n_ch * int(b_chunk)
    pad_b = nb_pad - int(nb)
    cg_p = psi_k if pad_b == 0 else jnp.pad(psi_k, ((0, pad_b), (0, 0), (0, 0)))
    bx_p = bar_x_k if pad_b == 0 else jnp.pad(bar_x_k, ((0, pad_b), (0, 0), (0, 0)))
    x_p = x_k if pad_b == 0 else jnp.pad(x_k, ((0, pad_b), (0, 0), (0, 0)))
    cg_b = jnp.where(live_k[None, None, :], cg_p.reshape(n_ch, b_chunk * ns, ng), 0.0)
    bx_b = bx_p.reshape(n_ch, b_chunk * ns, m)
    x_b = x_p.reshape(n_ch, b_chunk * ns, m)
    g_live = jnp.where(live_k[:, None], miller_k, jnp.int32(0))

    def step(g_acc, a):
        c_blk, b_blk, xv_blk = a
        u_blk = _en.prepare_sparse(c_blk, g_live, g_bounds, w=nufft_w, sigma=stream_sigma, beta=stream_beta)
        g_blk = _en.pull_bloch_nufft(
            u_blk, kvec, u, b_blk, x_val=xv_blk, scale=1.0, w=nufft_w, beta=stream_beta,
            chunk_bytes=chunk_bytes, weights=weights, ek=ek_k)
        return g_acc + g_blk, None

    return lax.scan(step, jnp.zeros((m, 3), jnp.float64), (cg_b, bx_b, x_b))[0]


def _eval_gram_nufft_chunked(psi_pack, u, plan: _WindowPlan, g_bounds, nb: int, ns: int, nufft_w: int,
                             stream_sigma: float, stream_beta: float, chunk_bytes: int, b_chunk: int,
                             m_logical=None):
    """Fused band-chunked streaming ES-NUFFT + Gram build (ZERO full ``(nk_loc, nb, ns, M)`` ``X`` allocation)."""
    psi_c, miller, live, kpts = psi_pack
    m = u.shape[0]
    nsm = ns * m
    grid_shape = _en.oversampled_grid(g_bounds, w=nufft_w, sigma=stream_sigma)
    weights = _en.prepare_eval_weights(u, grid_shape, w=nufft_w, beta=stream_beta, need_grad=True)
    ek = jnp.exp((2j * jnp.pi) * (kpts @ u.T))
    n_ch = -(-int(nb) // int(b_chunk))
    nb_pad = n_ch * int(b_chunk)
    pad_b = nb_pad - int(nb)
    w_masks = jnp.asarray(_window_chunk_masks(nb, plan, b_chunk))           # (n_u, n_ch, b_chunk)
    valid_m = (jnp.arange(m, dtype=jnp.int32) < m_logical) if m_logical is not None else None

    def one_k(a):
        cg, gk, lv, kv, ekk = a
        cg_p = cg if pad_b == 0 else jnp.pad(cg, ((0, pad_b), (0, 0), (0, 0)))
        cg_b = jnp.where(lv[None, None, :], cg_p.reshape(n_ch, b_chunk * ns, cg.shape[-1]), 0.0)
        g_live = jnp.where(lv[:, None], gk, jnp.int32(0))

        def step(g_acc, ch):
            c_blk, m_blk = ch                                               # (b_chunk*ns, ng), (n_u, b_chunk)
            u_blk = _en.prepare_sparse(c_blk, g_live, g_bounds, w=nufft_w, sigma=stream_sigma, beta=stream_beta)
            y_blk = _en.eval_bloch_nufft(
                u_blk, kv, u, scale=1.0, w=nufft_w, beta=stream_beta, chunk_bytes=chunk_bytes,
                weights=weights, ek=ekk).reshape(b_chunk, ns, m)
            if valid_m is not None:
                y_blk = jnp.where(valid_m[None, None, :], y_blk, 0.0)
            y_mat = y_blk.reshape(b_chunk, nsm)
            parts = []
            for s in range(plan.n_u):
                a_s = y_mat * m_blk[s][:, None]
                parts.append(jnp.conj(_pin_rm(jnp.conj(a_s).T @ a_s)))
            return g_acc + jnp.stack(parts, axis=0), None

        z_g = jnp.zeros((plan.n_u, nsm, nsm), cg.dtype)
        g_flat, _ = lax.scan(step, z_g, (cg_b, jnp.swapaxes(w_masks, 0, 1)))
        return _to_canon_gram(g_flat, ns, m)

    return lax.map(one_k, (psi_c, miller, live, kpts, ek)), weights, ek


def _pull_gram_nufft_chunked_one(psi_k, miller_k, live_k, kvec, u, bars_k, plan: _WindowPlan, g_bounds,
                                 nufft_w: int, stream_sigma: float, stream_beta: float, chunk_bytes: int,
                                 weights, ek_k, b_chunk: int, m_logical=None):
    """Fused band-chunked streaming ES-NUFFT backward directly from canonical Gram bars ``bars_k`` (ZERO ``X``)."""
    nb, ns, ng = psi_k.shape
    m = u.shape[0]
    nsm = ns * m
    n_ch = -(-int(nb) // int(b_chunk))
    nb_pad = n_ch * int(b_chunk)
    pad_b = nb_pad - int(nb)
    cg_p = psi_k if pad_b == 0 else jnp.pad(psi_k, ((0, pad_b), (0, 0), (0, 0)))
    cg_b = jnp.where(live_k[None, None, :], cg_p.reshape(n_ch, b_chunk * ns, ng), 0.0)
    g_live = jnp.where(live_k[:, None], miller_k, jnp.int32(0))
    w_masks = jnp.asarray(_window_chunk_masks(nb, plan, b_chunk))           # (n_u, n_ch, b_chunk)
    valid_m = (jnp.arange(m, dtype=jnp.int32) < m_logical) if m_logical is not None else None
    m_mats = []
    for s in range(plan.n_u):
        tot = jnp.transpose(bars_k[s], (0, 2, 1, 3)).reshape(nsm, nsm) if ns > 1 else bars_k[s].reshape(nsm, nsm)
        m_mats.append(2.0 * tot.T)

    def step(g_acc, ch):
        c_blk, m_blk = ch
        u_blk = _en.prepare_sparse(c_blk, g_live, g_bounds, w=nufft_w, sigma=stream_sigma, beta=stream_beta)
        y_blk = _en.eval_bloch_nufft(
            u_blk, kvec, u, scale=1.0, w=nufft_w, beta=stream_beta, chunk_bytes=chunk_bytes,
            weights=weights, ek=ek_k).reshape(b_chunk, ns, m)
        if valid_m is not None:
            y_blk = jnp.where(valid_m[None, None, :], y_blk, 0.0)
        y_mat = y_blk.reshape(b_chunk, nsm)
        bar_mat = jnp.zeros_like(y_mat)
        for s in range(plan.n_u):
            bar_mat = bar_mat + m_blk[s][:, None] * _pin_rm(y_mat @ m_mats[s])
        g_blk = _en.pull_bloch_nufft(
            u_blk, kvec, u, bar_mat.reshape(b_chunk * ns, m), x_val=y_blk.reshape(b_chunk * ns, m),
            scale=1.0, w=nufft_w, beta=stream_beta, chunk_bytes=chunk_bytes, weights=weights, ek=ek_k)
        return g_acc + g_blk, None

    return lax.scan(step, jnp.zeros((m, 3), jnp.float64), (cg_b, jnp.swapaxes(w_masks, 0, 1)))[0]


# ── Vectorized core forward, padded batched solve-adjoint, zero-scatter b-adjoint, and Gram-adjoint pullback ─────
def _get_x_slice_blk(x_src, k_idx_blk, lo: int, hi: int, ibz_x):
    if ibz_x is None:
        return x_src[k_idx_blk, lo:hi]
    k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
    return jax.vmap(
        lambda k: _unfold_x_one(x_src[k_to_ibz[k], lo:hi], perm_k[k], phase_k[k], d_spin_k[k], is_trs_k[k])
    )(k_idx_blk)


def _get_gram_l(x_src, g_src, km, plan: _WindowPlan, ns: int, m: int, stream_k: bool, ibz_x, ibz_g, is_id_k=None):
    if stream_k:
        if ibz_x is None:
            return _gram_l_only(x_src[km], plan)
        k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
        gl_p = _gram_l_only(x_src[k_to_ibz[km]], plan)[None]
        if is_id_k is not None:
            return lax.cond(
                is_id_k[km], lambda _: gl_p[0],
                lambda _: _unfold_gram_stack(gl_p, perm_k[km], phase_k[km], d_spin_k[km], is_trs_k[km], ns, m)[0],
                None)
        return _unfold_gram_stack(gl_p, perm_k[km], phase_k[km], d_spin_k[km], is_trs_k[km], ns, m)[0]
    if ibz_g is None:
        return g_src[km, plan.idx_l]
    k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_g
    gl_p = g_src[k_to_ibz[km], plan.idx_l:plan.idx_l + 1]
    if is_id_k is not None:
        return lax.cond(
            is_id_k[km], lambda _: gl_p[0],
            lambda _: _unfold_gram_stack(gl_p, perm_k[km], phase_k[km], d_spin_k[km], is_trs_k[km], ns, m)[0],
            None)
    return _unfold_gram_stack(gl_p, perm_k[km], phase_k[km], d_spin_k[km], is_trs_k[km], ns, m)[0]


def _get_gram_ro(x_src, g_src, kp, plan: _WindowPlan, ns: int, m: int, stream_k: bool, ibz_x, ibz_g, is_id_k=None):
    if stream_k:
        if ibz_x is None:
            gro = _gram_ro_only(x_src[kp], plan)
        else:
            k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_x
            gro_p = _gram_ro_only(x_src[k_to_ibz[kp]], plan)
            if is_id_k is not None:
                gro = lax.cond(
                    is_id_k[kp], lambda _: gro_p,
                    lambda _: _unfold_gram_stack(gro_p, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m),
                    None)
            else:
                gro = _unfold_gram_stack(gro_p, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
        return gro[0], gro[1]
    if ibz_g is None:
        g_kp = g_src[kp]
        return g_kp[plan.idx_r], (g_kp[plan.idx_o] if plan.idx_o >= 0 else None)
    k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k = ibz_g
    g_par = g_src[k_to_ibz[kp]]
    ir, io = plan.idx_r, plan.idx_o
    if io < 0 or io == ir:
        gr_p = g_par[ir:ir + 1]
        if is_id_k is not None:
            gr = lax.cond(
                is_id_k[kp], lambda _: gr_p[0],
                lambda _: _unfold_gram_stack(gr_p, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)[0],
                None)
        else:
            gr = _unfold_gram_stack(gr_p, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)[0]
        return gr, (gr if io == ir else None)
    gro_p = jnp.stack([g_par[ir], g_par[io]], axis=0)
    if is_id_k is not None:
        gro = lax.cond(
            is_id_k[kp], lambda _: gro_p,
            lambda _: _unfold_gram_stack(gro_p, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m),
            None)
    else:
        gro = _unfold_gram_stack(gro_p, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
    return gro[0], gro[1]


def _fold_gram_slots_fast(bars_sub, ik, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns: int, m: int):
    """Exact adjoint of ``_unfold_gram_stack`` on 1- or 2-slot ``(nw, ns, ns, M, M)``, skipping identity parents."""
    return lax.cond(
        is_id_k[ik], lambda _: bars_sub,
        lambda _: _fold_gram_bars(bars_sub, inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik], ns, m),
        None)


def _apply_win_gram_bar(bar_4d, x_k, lo: int, hi: int):
    """Apply one canonical ``(ns, ns, M, M)`` Gram bar to ``x_k[lo:hi]`` -> ``(hi - lo, ns, M)``."""
    nb_w, ns, m = hi - lo, x_k.shape[1], x_k.shape[2]
    nsm = ns * m
    tot = jnp.transpose(bar_4d, (0, 2, 1, 3)).reshape(nsm, nsm) if ns > 1 else bar_4d.reshape(nsm, nsm)
    return (2.0 * _pin_rm(x_k[lo:hi].reshape(nb_w, nsm) @ tot.T)).reshape(nb_w, ns, m)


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


def _q_gram_only(x_src, g_src, kq_row, plan: _WindowPlan, ns: int, m: int, dtype,
                 stream_k: bool = False, ibz_x=None, ibz_g=None, budget: int = 1 << 34,
                 gq_row=None, x_loc=None, g_loc=None, ibz_short=None, gq_shared=None):
    """Compute ``(G_q, G_D)`` for one q WITHOUT ``b_q`` (used when ``U_b`` supplies ``b_q`` and Mode 1 is off)."""
    z2 = jnp.zeros((2, m, m), dtype)
    if gq_row is not None:
        q_vec_q, n_g_q, g_uniq_q, g_trs_q, n_orb_q, rep_k_q, rep_kp_q, rep_w_q = gq_row
        perm_u, _, l_wrap_u, is_id_k = gq_shared
        x_ibz_s = x_loc if stream_k else x_src
        ibx_s = ibz_short if stream_k else None
        ibg_s = None if stream_k else ibz_short

        def orb_body(j, h2_acc):
            kl, kr, wj = rep_k_q[j], rep_kp_q[j], rep_w_q[j]
            gl = _get_gram_l(x_ibz_s, g_loc, kl, plan, ns, m, stream_k, ibx_s, ibg_s, is_id_k=is_id_k)
            gr, go = _get_gram_ro(x_ibz_s, g_loc, kr, plan, ns, m, stream_k, ibx_s, ibg_s, is_id_k=is_id_k)
            gq_j = _pair(gl, gr)
            if plan.idx_o < 0:
                gd_j = jnp.zeros_like(gq_j)
            elif plan.idx_o == plan.idx_r:
                gd_j = gq_j
            else:
                gd_j = _pair(gl, go)
            return h2_acc + wj * jnp.stack([gq_j, gd_j], axis=0)

        h2_rep = lax.fori_loop(0, n_orb_q, orb_body, z2)
        g2 = _reynolds_forward(h2_rep, q_vec_q, n_g_q, g_uniq_q, g_trs_q, perm_u, l_wrap_u)
        return g2[0], g2[1]

    nk = kq_row.shape[0]
    g_mult = (1 + max(plan.n_u, 2)) if (stream_k or ibz_g is not None) else plan.n_u
    per_k = max(1, g_mult * (ns * m) ** 2 * 16)
    k_blk = max(1, min(nk, int(0.10 * int(budget)) // per_k))
    g_l_all = g_src[:, plan.idx_l] if ((not stream_k) and ibz_g is None) else None
    g2 = _scan_tiles_reduce(
        lambda acc, ch: acc + _pair_blk(x_src, g_src, ch[0], ch[1], ch[2], plan, ns, m, stream_k, ibz_x, ibz_g),
        z2, (jnp.arange(nk, dtype=jnp.int32), kq_row, g_l_all), nk, k_blk)
    return g2[0], g2[1]


def _q_forward(x_src, g_src, kq_row, c_q, plan: _WindowPlan, stream_k: bool = False, ibz_x=None, ibz_g=None,
               cache_t: bool = False, budget: int = 1 << 34, gq_row=None, x_loc=None, g_loc=None,
               ibz_short=None, gq_shared=None, skip_gram: bool = False):
    """Vectorized ``G_q, G_D (M, M)``, ``b, b_D (M, P)``, and optional ``(t_occ, t_vir)`` for one q."""
    nk = kq_row.shape[0]
    ns, m = x_src.shape[2], x_src.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[3]
    use_gq = (gq_row is not None) and (not skip_gram)
    t_parts = (1 if no > 0 else 0) + (1 if nb_r > no else 0)
    t_bytes = nl * npr * ns * m * 16 * max(1, t_parts)
    x_bytes = (nl + nb_r) * ns * m * 16
    g_mult = 0 if (use_gq or skip_gram) else ((1 + max(plan.n_u, 2)) if (stream_k or ibz_g is not None) else plan.n_u)
    g_bytes = g_mult * (ns * m) ** 2 * 16
    per_k = max(1, t_bytes + x_bytes + g_bytes)
    k_blk = max(1, min(nk, int(0.10 * int(budget)) // per_k))

    x_l_all = x_src[:, l0:l1] if ibz_x is None else None
    g_l_all = g_src[:, plan.idx_l] if ((not use_gq) and (not skip_gram) and (not stream_k) and ibz_g is None) else None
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
        if (not use_gq) and (not skip_gram):
            g2 = g2 + _pair_blk(x_src, g_src, ik_blk, kp_blk, g_l_pre, plan, ns, m, stream_k, ibz_x, ibz_g)
        ys = (t_occ, t_all) if cache_t else None
        return (g2, b + b_blk, bd + bd_blk), ys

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

    if use_gq:
        q_vec_q, n_g_q, g_uniq_q, g_trs_q, n_orb_q, rep_k_q, rep_kp_q, rep_w_q = gq_row
        perm_u, _, l_wrap_u, is_id_k = gq_shared
        x_ibz_s = x_loc if stream_k else x_src
        g_ibz_s = g_loc
        ibx_s = ibz_short if stream_k else None
        ibg_s = None if stream_k else ibz_short

        def orb_body(j, h2_acc):
            kl = rep_k_q[j]
            kr = rep_kp_q[j]
            wj = rep_w_q[j]
            gl = _get_gram_l(x_ibz_s, g_ibz_s, kl, plan, ns, m, stream_k, ibx_s, ibg_s, is_id_k=is_id_k)
            gr, go = _get_gram_ro(x_ibz_s, g_ibz_s, kr, plan, ns, m, stream_k, ibx_s, ibg_s, is_id_k=is_id_k)
            gq_j = _pair(gl, gr)
            if plan.idx_o < 0:
                gd_j = jnp.zeros_like(gq_j)
            elif plan.idx_o == plan.idx_r:
                gd_j = gq_j
            else:
                gd_j = _pair(gl, go)
            return h2_acc + wj * jnp.stack([gq_j, gd_j], axis=0)

        h2_rep = lax.fori_loop(0, n_orb_q, orb_body, z2)
        g2 = _reynolds_forward(h2_rep, q_vec_q, n_g_q, g_uniq_q, g_trs_q, perm_u, l_wrap_u)
    return g2[0], g2[1], b_pm.T, bd_pm.T, t_occ_full, t_all_full


def _solve_adjoint(g, gd, bm, bdm, wv, wx, ridge_rel, m_logical=None, *, return_factors: bool = False):
    """``cap_v, cap_x`` and cotangents ``(Q, Q_D, Bb, Bd)`` (or low-rank factors ``(a, u, q_tr, Bb, Bd)``)."""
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
    bb = 2.0 * (wv_b * a + wx_b * z)
    bdb = (2.0 * wx_b) * a
    if return_factors:
        q_tr = (ridge_rel / m_eff) * 2.0 * jnp.sum(jnp.real(jnp.conj(a) * u), axis=(-2, -1))
        if not batched:
            return cap_v[0], cap_x[0], a[0], u[0], q_tr[0], bb[0], bdb[0]
        return cap_v, cap_x, a, u, q_tr, bb, bdb
    au_a = lax.dot_general(jnp.concatenate([a, u], axis=1), jnp.conj(a), (((2,), (2,)), ((0,), (0,))))
    aa, ua = au_a[:, :m], au_a[:, m:]
    q0 = ua + jnp.conj(jnp.swapaxes(ua, -2, -1))
    q_tr = (ridge_rel / m_eff) * jnp.real(jnp.trace(q0, axis1=-2, axis2=-1))
    q_diag = jnp.where(valid[None, :], q_tr[:, None], 0.0) if valid is not None else q_tr[:, None]
    q = q0.at[:, idx, idx].add(q_diag)
    qd = -wx_b * aa
    if not batched:
        return cap_v[0], cap_x[0], q[0], qd[0], bb[0], bdb[0]
    return cap_v, cap_x, q, qd, bb, bdb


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


# ── Double-coset stabilizer verification & orbit-only eval_psi / pull_psi ─────────────────────────────────────────
def _ensure_parent_stab(problem: RefineProblem, tbl: IBZKTable, c_by_k: dict[int, np.ndarray],
                        tol: float = 1e-10) -> None:
    """Lazily verify per-parent stabilizer band gauges ``U^{(p, g)}`` via BFS generator closure (zero extra reads)."""
    if tbl.parent_stab is not None or tbl.k_perm_grp is None or tbl.R_grp is None or len(tbl.R_grp) <= 1:
        return
    nk_ibz = int(tbl.nk_ibz)
    nb = int(tbl.nb)
    ns = int(tbl.D_spin.shape[1])
    R_grp = np.asarray(tbl.R_grp, dtype=np.float64)
    R_int = np.rint(R_grp).astype(np.int64)
    Rinv_f = np.rint(np.linalg.inv(R_grp)).astype(np.float64)
    tau_grp = np.asarray(tbl.tau_grp, dtype=np.float64)
    trs_grp = np.asarray(tbl.trs_grp, dtype=bool)
    k_perm = np.asarray(tbl.k_perm_grp, dtype=np.int32)
    d_grp = np.asarray(tbl.D_spin_grp, dtype=np.complex128)
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    miller = np.asarray(problem.miller, dtype=np.int64)
    live = np.asarray(problem.live, dtype=bool)
    el_arr = None if problem.energies is None else np.asarray(problem.energies, dtype=np.float64)
    (l0, l1), (r0, r1) = (int(problem.left[0]), int(problem.left[1])), (int(problem.right[0]), int(problem.right[1]))
    o1 = min(max(int(problem.n_occ), r0), r1)
    cuts = sorted({0, nb, l0, l1, r0, r1, o1})
    base_slabs = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    stab_tol = max(float(tol), 1e-6) if tbl.is_sym_exact else float(tol)
    n_grp = len(R_grp)

    out_list = []
    for p_slot in range(nk_ibz):
        p_ik = int(tbl.parent_k[p_slot])
        stab_ops = [g for g in range(n_grp) if int(k_perm[g, p_ik]) == p_ik]
        subslabs = (_multiplet_subslabs(el_arr[p_ik, :nb], base_slabs)
                    if (el_arr is not None and el_arr.shape[0] > p_ik and el_arr.shape[1] >= nb) else base_slabs)
        w_p = max((b1 - b0 for b0, b1 in subslabs), default=1)
        c_full = c_by_k.get(p_ik)
        if len(stab_ops) <= 1 or w_p > 32 or c_full is None:
            u1 = np.ones((1, nb, 1), dtype=np.complex128)
            uc1 = np.arange(nb, dtype=np.int32)[None, :]
            out_list.append((
                np.array([0], dtype=np.int32), u1, u1.copy(), uc1,
                d_grp[:1].copy(), trs_grp[:1].copy(),
            ))
            continue

        lv = live[p_ik]
        g_vec = miller[p_ik, lv]
        ng_0 = len(g_vec)
        c0 = np.ascontiguousarray(c_full[:, :, lv])
        k0 = kpts[p_ik]
        use_packed = (ng_0 > 0) and (int(np.max(np.abs(g_vec))) < int(_G_PACK_OFF))
        if use_packed:
            keys = _pack_g_int64(g_vec)
            order = np.argsort(keys)
            keys_sorted = keys[order]
        else:
            gmap = {(int(r[0]), int(r[1]), int(r[2])): j for j, r in enumerate(g_vec)}

        by_rt: dict[tuple[bytes, bool], list[int]] = {}
        for g in stab_ops:
            by_rt.setdefault((R_int[g].tobytes(), bool(trs_grp[g])), []).append(g)

        eye_blks = [(b0, b1, np.eye(b1 - b0, dtype=np.complex128)) for b0, b1 in subslabs]
        known: dict[int, list] = {0: eye_blks}

        def _try_compose(g1: int, g2: int):
            r3 = R_int[g2] @ R_int[g1]
            t_raw = tau_grp[g1] + Rinv_f[g1] @ tau_grp[g2]
            tr3 = bool(trs_grp[g1]) ^ bool(trs_grp[g2])
            for g3 in by_rt.get((r3.tobytes(), tr3), ()):
                if g3 in known:
                    continue
                dt = t_raw - tau_grp[g3]
                m_tau = np.rint(dt)
                if float(np.max(np.abs(dt - m_tau))) > 1e-5:
                    continue
                d_prod = d_grp[g1] @ (np.conj(d_grp[g2]) if trs_grp[g1] else d_grp[g2])
                sigma = complex(np.trace(d_grp[g3].conj().T @ d_prod) / ns)
                if abs(abs(sigma) - 1.0) > 1e-6 or float(np.max(np.abs(d_prod - sigma * d_grp[g3]))) > 1e-6:
                    continue
                proj_ph = sigma * complex(np.exp((-2j * np.pi) * float(k0 @ m_tau)))
                b1s, b2s = known[g1], known[g2]
                b3s = [(b0, b1, proj_ph * (u1 @ (np.conj(u2) if trs_grp[g1] else u2)))
                       for (b0, b1, u1), (_, _, u2) in zip(b1s, b2s)]
                known[g3] = b3s
                return g3
            return None

        for g in stab_ops:
            if g in known:
                continue
            tr_g = bool(trs_grp[g])
            sign = -1.0 if tr_g else 1.0
            gs_shift = np.rint(k0 - sign * (k0 @ R_grp[g])).astype(np.int64)
            g_prime = int(sign) * (g_vec @ R_int[g]) - gs_shift[None, :]
            g_ok = True
            if use_packed:
                gp_keys = _pack_g_int64(g_prime)
                pos = np.searchsorted(keys_sorted, gp_keys, side="right") - 1
                in_b = pos >= 0
                safe_pos = np.where(in_b, pos, 0)
                hit_g = in_b & (keys_sorted[safe_pos] == gp_keys)
                dst_idx = np.where(hit_g, order[safe_pos], -1)
                if not np.all(hit_g):
                    miss = np.flatnonzero(~hit_g)
                    if float(np.max(np.abs(c0[:, :, miss]))) > stab_tol:
                        g_ok = False
            else:
                dst_idx = np.empty(ng_0, dtype=np.int64)
                for j in range(ng_0):
                    gp = g_prime[j]
                    slot = gmap.get((int(gp[0]), int(gp[1]), int(gp[2])), -1)
                    if slot < 0:
                        if float(np.max(np.abs(c0[:, :, j]))) > stab_tol:
                            g_ok = False
                            break
                        dst_idx[j] = -1
                    else:
                        dst_idx[j] = slot
            if not g_ok:
                continue
            c_src = np.conj(c0) if tr_g else c0
            if np.any(np.abs(tau_grp[g]) > 1e-14):
                kg_dot = (k0[None, :] + g_prime.astype(np.float64)) @ tau_grp[g]
                c_src = c_src * np.exp((-2j * np.pi) * kg_dot)[None, None, :]
            valid_m = dst_idx >= 0
            if np.all(valid_m) and ng_0 > 0:
                inv_dst = np.empty(ng_0, dtype=np.intp)
                inv_dst[dst_idx] = np.arange(ng_0, dtype=np.intp)
                c_map = np.take(c_src, inv_dst, axis=-1)
            else:
                c_map = np.zeros_like(c0)
                c_map[:, :, dst_idx[valid_m]] = c_src[:, :, valid_m]
            if ns > 1:
                c_map = d_grp[g] @ c_map
            blks = _check_slab_unitary_match(c0, c_map, subslabs, stab_tol)
            if blks is None:
                continue
            known[g] = blks
            queue = [g]
            while queue:
                ga = queue.pop()
                for gb in list(known.keys()):
                    for pair in ((ga, gb), (gb, ga)):
                        gc = _try_compose(pair[0], pair[1])
                        if gc is not None:
                            queue.append(gc)

        g_ids = np.array(sorted(known.keys()), dtype=np.int32)
        n_s = len(g_ids)
        u_val = np.zeros((w_p, nb, n_s), dtype=np.complex128)
        u_dag = np.zeros((w_p, nb, n_s), dtype=np.complex128)
        u_col = np.zeros((w_p, nb), dtype=np.int32)
        for b0, b1 in subslabs:
            d = b1 - b0
            for w_i in range(d):
                u_col[w_i, b0:b1] = b0 + w_i
        for s_i, g_id in enumerate(g_ids):
            for b0, b1, u_blk in known[int(g_id)]:
                d = b1 - b0
                u_val[:d, b0:b1, s_i] = u_blk.T
                u_dag[:d, b0:b1, s_i] = np.conj(u_blk)
        out_list.append((
            g_ids, np.ascontiguousarray(u_val), np.ascontiguousarray(u_dag),
            np.ascontiguousarray(u_col), np.ascontiguousarray(d_grp[g_ids]),
            np.ascontiguousarray(trs_grp[g_ids]),
        ))
    tbl.parent_stab = out_list


def _dc_apply_u_block(u_w, u_col, stab_mu, x_g):
    """Apply block-diagonal ``U^{(p, g_mu)}`` (or ``U^dag``) on ``x_g (B, ns, M)`` with zero 4D transpose."""
    w_max = int(u_col.shape[0])
    if w_max == 1:
        return x_g * u_w[0][:, stab_mu][:, None, :]
    def _step(w, acc):
        coeff = u_w[w][:, stab_mu]                                          # (B, M) 2D
        return acc + coeff[:, None, :] * x_g[u_col[w]]
    return lax.fori_loop(0, w_max, _step, jnp.zeros_like(x_g))


def _dc_phi_one(l_wrap_u, k_p, g_u_ids, trs_stab, stab_mu, m_logical):
    """Exact Bloch wrap phase ``exp(2 pi i s_g k_p . L_g(mu)) -> (M_pad,)`` (zero on padded ``mu >= m_logical``)."""
    m = stab_mu.shape[0]
    u_id_mu = g_u_ids[stab_mu]
    trs_mu = trs_stab[stab_mu]
    l_mu = l_wrap_u[u_id_mu, jnp.arange(m, dtype=jnp.int32)]                # (M, 3)
    sign_mu = jnp.where(trs_mu, -1.0, 1.0)
    phi = jnp.exp((2j * jnp.pi) * (sign_mu * (l_mu @ k_p)))
    if m_logical is not None:
        phi = jnp.where(jnp.arange(m, dtype=jnp.int32) < m_logical, phi, 0.0)
    return phi


def _dc_reconstruct_one(x_rep_p, rep_idx_p, stab_mu, u_val_p, u_col_p, d_stab_p, trs_stab_p, phi_p):
    """Reconstruct full ``x_loc_p (B, ns, M_pad)`` from double-coset reps ``x_rep_p (B, ns, m_bkt)``."""
    x_g = _gather_last_3d(x_rep_p, rep_idx_p)
    trs_mu = trs_stab_p[stab_mu]
    x_g = jnp.where(trs_mu[None, None, :], jnp.conj(x_g), x_g)
    ns = x_g.shape[1]
    if ns == 2:
        d_mu = d_stab_p[stab_mu]                                            # (M, 2, 2)
        x0, x1 = x_g[:, 0, :], x_g[:, 1, :]
        y0 = d_mu[:, 0, 0][None, :] * x0 + d_mu[:, 0, 1][None, :] * x1
        y1 = d_mu[:, 1, 0][None, :] * x0 + d_mu[:, 1, 1][None, :] * x1
        x_g = jnp.stack([y0, y1], axis=1)
    elif ns > 2:
        x_g = jnp.einsum("mst,btm->bsm", d_stab_p[stab_mu], x_g)
    x_g = _dc_apply_u_block(u_val_p, u_col_p, stab_mu, x_g)
    return x_g * phi_p[None, None, :]


def _dc_fold_bar_one(bar_x_p, orb_mem_p, stab_mu, u_dag_p, u_col_p, d_stab_p, trs_stab_p, phi_p):
    """Exact bitwise-deterministic adjoint of ``_dc_reconstruct_one``: ``(B, ns, M_pad) -> (B, ns, m_bkt)``."""
    bx = bar_x_p * jnp.conj(phi_p)[None, None, :]
    bx = _dc_apply_u_block(u_dag_p, u_col_p, stab_mu, bx)
    ns = bx.shape[1]
    if ns == 2:
        d_mu = jnp.conj(d_stab_p[stab_mu])                                  # (M, 2, 2), apply D^H = conj(D)^T
        b0, b1 = bx[:, 0, :], bx[:, 1, :]
        y0 = d_mu[:, 0, 0][None, :] * b0 + d_mu[:, 1, 0][None, :] * b1
        y1 = d_mu[:, 0, 1][None, :] * b0 + d_mu[:, 1, 1][None, :] * b1
        bx = jnp.stack([y0, y1], axis=1)
    elif ns > 2:
        bx = jnp.einsum("mts,btm->bsm", jnp.conj(d_stab_p[stab_mu]), bx)
    trs_mu = trs_stab_p[stab_mu]
    bx = jnp.where(trs_mu[None, None, :], jnp.conj(bx), bx)
    nb_i, ns_i = bx.shape[0], bx.shape[1]
    m_bkt, max_mult = orb_mem_p.shape[0], orb_mem_p.shape[1]
    bx_z = jnp.concatenate([bx, jnp.zeros((nb_i, ns_i, 1), bx.dtype)], axis=-1)
    return lax.fori_loop(
        0, max_mult,
        lambda j, acc: acc + _gather_last_3d(bx_z, orb_mem_p[:, j]),
        jnp.zeros((nb_i, ns_i, m_bkt), bx.dtype))


def _eval_psi_dc(psi_pack, rows, lattice, u, g_bounds, l_wrap_u, dc_buckets, bkt_p_ids, inv_p_order,
                 m_logical, shard_ng: bool, c_axes):
    """Double-coset orbit-only ``eval_psi``: evaluates ``psi @ ph`` ONLY on ``m_p << M`` reps per parent."""
    psi_c, miller, live, kpts = psi_pack
    nb, ns = psi_c.shape[1], psi_c.shape[2]
    tables = _phase_tables_1d(rows, lattice, g_bounds)
    ek = jnp.exp((2j * jnp.pi) * (kpts @ u.T))
    parts = []
    for p_ids_np, bkt in zip(bkt_p_ids, dc_buckets):
        rep_pts_b, _, rep_idx_b, stab_mu_b, _, g_u_b, u_val_b, _, u_col_b, d_b, trs_b = bkt
        p_idx_j = jnp.asarray(p_ids_np, dtype=jnp.int32)
        m_bkt = rep_pts_b.shape[1]

        def _eval_rep_one(a):
            p, r_pts = a
            t_sub = (tables[0][:, r_pts], tables[1][:, r_pts], tables[2][:, r_pts])
            ph_sub = _phases_from_tables(miller[p], live[p], ek[p, r_pts], t_sub, g_bounds)
            y = _pin_rm(psi_c[p].reshape(nb * ns, -1) @ ph_sub)
            return y.reshape(nb, ns, m_bkt)

        x_rep_b = lax.map(_eval_rep_one, (p_idx_j, rep_pts_b))
        if shard_ng and c_axes:
            x_rep_b = ordered_psum(x_rep_b, c_axes)

        def _recon_one(a):
            p, xr, ridx, smu, gu, uv, uc, ds, tr = a
            phi_p = _dc_phi_one(l_wrap_u, kpts[p], gu, tr, smu, m_logical)
            return _dc_reconstruct_one(xr, ridx, smu, uv, uc, ds, tr, phi_p)

        parts.append(lax.map(_recon_one, (
            p_idx_j, x_rep_b, rep_idx_b, stab_mu_b, g_u_b, u_val_b, u_col_b, d_b, trs_b)))
    x_cat = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
    x_loc = x_cat[jnp.asarray(inv_p_order, dtype=jnp.int32)]
    return x_loc, tables, ek


def _dc_pull_parents_all(bar_x_parents, psi_pack, tables, ek, g_bounds, l_wrap_u,
                         dc_buckets, bkt_p_ids, m_logical, shard_ng: bool, c_axes):
    """Double-coset orbit-only ``pull_psi``: folds ``bar_x`` to ``m_p`` reps and pulls ONLY those reps."""
    psi_c, miller, live, kpts = psi_pack
    m = bar_x_parents.shape[3]
    grad = jnp.zeros((m, 3), jnp.float64)
    for p_ids_np, bkt in zip(bkt_p_ids, dc_buckets):
        rep_pts_b, rep_mask_b, _, stab_mu_b, orb_mem_b, g_u_b, _, u_dag_b, u_col_b, d_b, trs_b = bkt
        p_idx_j = jnp.asarray(p_ids_np, dtype=jnp.int32)

        def _fold_one(a):
            p, smu, om, gu, ud, uc, ds, tr = a
            phi_p = _dc_phi_one(l_wrap_u, kpts[p], gu, tr, smu, m_logical)
            return _dc_fold_bar_one(bar_x_parents[p], om, smu, ud, uc, ds, tr, phi_p)

        bx_rep_b = lax.map(_fold_one, (
            p_idx_j, stab_mu_b, orb_mem_b, g_u_b, u_dag_b, u_col_b, d_b, trs_b))
        if shard_ng and c_axes:
            bx_rep_b = ordered_psum(bx_rep_b, c_axes)

        def _pull_step(g_acc, a):
            p, r_pts, r_msk, bx_r = a
            t_sub = (tables[0][:, r_pts], tables[1][:, r_pts], tables[2][:, r_pts])
            ph_sub = _phases_from_tables(miller[p], live[p], ek[p, r_pts], t_sub, g_bounds)
            g_rep = _pull_psi_one(psi_c[p], miller[p], kpts[p], ph_sub, bx_r)
            g_rep = jnp.where(r_msk[:, None], g_rep, 0.0)
            return g_acc.at[r_pts].add(g_rep), None

        grad, _ = lax.scan(_pull_step, grad, (p_idx_j, rep_pts_b, rep_mask_b, bx_rep_b))
    return grad


def _build_dc_plan(tbl: IBZKTable, perm_u_np: np.ndarray, m_logical: int, m_pad: int):
    """Partition centroids into ``G_{k_p}``-orbits per parent and bucket into <= 4 static buckets."""
    if tbl.parent_stab is None or tbl.grp_to_uniq is None:
        return None
    nk_ibz = int(tbl.nk_ibz)
    nb = int(tbl.nb)
    ns = int(tbl.D_spin.shape[1])
    inv_perm_u = np.argsort(perm_u_np, axis=1).astype(np.int32)
    per_p = []
    tot_reps = 0
    for p in range(nk_ibz):
        g_ids, u_val, u_dag, u_col, d_stab, trs_stab = tbl.parent_stab[p]
        u_ids = np.asarray(tbl.grp_to_uniq[g_ids], dtype=np.int32)
        visited = np.zeros(m_logical, dtype=bool)
        rep_pts_l: list[int] = []
        rep_idx = np.zeros(m_pad, dtype=np.int32)
        stab_mu = np.zeros(m_pad, dtype=np.int32)
        orb_lists: list[list[int]] = []
        for mu0 in range(m_logical):
            if visited[mu0]:
                continue
            r = len(rep_pts_l)
            rep_pts_l.append(mu0)
            members: list[int] = []
            for s_i, u_id in enumerate(u_ids):
                mu = int(inv_perm_u[int(u_id), mu0])
                if not visited[mu]:
                    visited[mu] = True
                    rep_idx[mu] = r
                    stab_mu[mu] = s_i
                    members.append(mu)
            orb_lists.append(members)
        m_p = len(rep_pts_l)
        tot_reps += m_p
        max_mult = max((len(mb) for mb in orb_lists), default=1)
        orb_mem = np.full((m_p, max_mult), m_pad, dtype=np.int32)
        for r, mb in enumerate(orb_lists):
            orb_mem[r, :len(mb)] = mb
        per_p.append((
            p, m_p, np.asarray(rep_pts_l, dtype=np.int32), rep_idx, stab_mu, orb_mem,
            u_ids, u_val, u_dag, u_col, d_stab, trs_stab,
        ))
    if tot_reps > int(0.85 * nk_ibz * m_logical):
        return None

    # Sort by m_p and group into <= 4 buckets (zero padding waste when nk_ibz <= 4!)
    order = sorted(range(nk_ibz), key=lambda i: per_p[i][1])
    n_bkt = min(4, nk_ibz)
    groups: list[list[int]] = []
    for b in range(n_bkt):
        i0 = (b * nk_ibz) // n_bkt
        i1 = ((b + 1) * nk_ibz) // n_bkt
        if i1 > i0:
            groups.append([order[i] for i in range(i0, i1)])
    flat_p = [p for grp in groups for p in grp]
    inv_p_order = np.argsort(np.asarray(flat_p, dtype=np.int32)).astype(np.int32)
    bkt_p_ids = tuple(tuple(int(p) for p in grp) for grp in groups)

    host_buckets = []
    for grp in groups:
        n_pg = len(grp)
        m_b = max(per_p[p][1] for p in grp)
        mult_b = max(int(per_p[p][5].shape[1]) for p in grp)
        w_b = max(int(per_p[p][7].shape[0]) for p in grp)
        ns_b = max(int(per_p[p][6].shape[0]) for p in grp)
        rep_pts_b = np.zeros((n_pg, m_b), dtype=np.int32)
        rep_mask_b = np.zeros((n_pg, m_b), dtype=bool)
        rep_idx_b = np.zeros((n_pg, m_pad), dtype=np.int32)
        stab_mu_b = np.zeros((n_pg, m_pad), dtype=np.int32)
        orb_mem_b = np.full((n_pg, m_b, mult_b), m_pad, dtype=np.int32)
        g_u_b = np.zeros((n_pg, ns_b), dtype=np.int32)
        u_val_b = np.zeros((n_pg, w_b, nb, ns_b), dtype=np.complex128)
        u_dag_b = np.zeros((n_pg, w_b, nb, ns_b), dtype=np.complex128)
        u_col_b = np.zeros((n_pg, w_b, nb), dtype=np.int32)
        d_b = np.broadcast_to(np.eye(ns, dtype=np.complex128), (n_pg, ns_b, ns, ns)).copy()
        trs_b = np.zeros((n_pg, ns_b), dtype=bool)
        for j, p in enumerate(grp):
            _, m_p, rpts, ridx, smu, om, uids, uv, ud, uc, ds, tr = per_p[p]
            n_s_p = len(uids)
            w_p = uv.shape[0]
            mm_p = om.shape[1]
            rep_pts_b[j, :m_p] = rpts
            rep_mask_b[j, :m_p] = True
            rep_idx_b[j] = ridx
            stab_mu_b[j] = smu
            orb_mem_b[j, :m_p, :mm_p] = om
            g_u_b[j, :n_s_p] = uids
            u_val_b[j, :w_p, :, :n_s_p] = uv
            u_dag_b[j, :w_p, :, :n_s_p] = ud
            u_col_b[j, :w_p, :] = uc
            d_b[j, :n_s_p] = ds
            trs_b[j, :n_s_p] = tr
        host_buckets.append((
            rep_pts_b, rep_mask_b, rep_idx_b, stab_mu_b, orb_mem_b,
            g_u_b, u_val_b, u_dag_b, u_col_b, d_b, trs_b,
        ))
    return bkt_p_ids, tuple(int(x) for x in inv_p_order), host_buckets


def _gram_adjoint_pull(u, psi_pack, x_pull, x_gram, g_gram, xb_pull, qqd_all, kq_t, kinv_t, plan: _WindowPlan,
                       tables=None, ek=None, g_bounds=None, stream_k: bool = False,
                       ibz=None, ibz_x=None, ibz_g=None, orbit_grad: bool = False,
                       u_psi=None, nufft_w: int = 8, nufft_beta: float | None = None,
                       chunk_bytes: int = _en._DEFAULT_CHUNK_BYTES, nufft_weights=None,
                       budget: int = 1 << 34, gq_q=None, gq_shared=None,
                       shard_ng: bool = False, c_axes=(),
                       dc_pull=None, m_logical=None,
                       stream_nufft: bool = False, nufft_stream_w: int | None = None,
                       nufft_stream_sigma: float = 1.5,
                       nufft_stream_beta: float | None = None, nufft_b_chunk: int = 0,
                       fuse_nufft_gram: bool = False, nb_arg: int = 0, ns_arg: int = 0):
    """Unified vectorized full-BZ and IBZ canonical Gram-adjoint pullback -> ``(M, 3)`` float64."""
    if x_pull is not None:
        nk_pull, nb, ns, m = x_pull.shape
        dtype = x_pull.dtype
    else:
        nk_pull = int(psi_pack[0].shape[0])
        nb, ns, m = int(nb_arg), int(ns_arg), int(u.shape[0])
        dtype = psi_pack[0].dtype
    z_bars = jnp.zeros((plan.n_u, ns, ns, m, m), dtype)
    use_nufft_5d = u_psi is not None
    use_nufft_any = use_nufft_5d or stream_nufft
    ng = 0 if use_nufft_5d else int(psi_pack[0].shape[3])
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

    stream_w_eff = int(nufft_w if nufft_stream_w is None else nufft_stream_w)

    def _pull_one(idx, bar_x):
        if use_nufft_5d:
            return _en.pull_bloch_nufft(
                u_psi[idx], psi_pack[3][idx], u,
                bar_x.reshape(nb * ns, m), x_val=x_pull[idx].reshape(nb * ns, m),
                scale=1.0, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes,
                weights=nufft_weights, ek=ek[idx])
        if stream_nufft:
            return _pull_psi_nufft_chunked_one(
                psi_pack[0][idx], psi_pack[1][idx], psi_pack[2][idx], psi_pack[3][idx],
                u, bar_x, x_pull[idx], g_bounds, stream_w_eff, nufft_stream_sigma, nufft_stream_beta,
                chunk_bytes, nufft_weights, ek[idx], nufft_b_chunk)
        psi_k, miller_k, live_k, kvec = psi_pack[0][idx], psi_pack[1][idx], psi_pack[2][idx], psi_pack[3][idx]
        ph = _phases_from_tables(miller_k, live_k, ek[idx], tables, g_bounds)
        return _pull_psi_one(psi_k, miller_k, kvec, ph, bar_x)

    def _pull_bars_fused(idx, bars_k):
        return _pull_gram_nufft_chunked_one(
            psi_pack[0][idx], psi_pack[1][idx], psi_pack[2][idx], psi_pack[3][idx],
            u, bars_k, plan, g_bounds, stream_w_eff, nufft_stream_sigma, nufft_stream_beta,
            chunk_bytes, nufft_weights, ek[idx], nufft_b_chunk, m_logical=m_logical)

    z_grad = jnp.zeros((m, 3), jnp.float64)
    gram_bytes = plan.n_u * (ns * m) ** 2 * 16
    x_bytes = nb * ns * m * 16
    pull_bytes = (2 * ng * m + nb * ns * m) * 16 + (ns * m) ** 2 * 16
    pull_saturates = (nb * ns * m >= 512 * 512) or (nb * ns * ng * m >= 10**10)

    if ibz is None:
        k_pull_range = jnp.arange(nk_pull, dtype=jnp.int32)
        if fuse_nufft_gram:
            def step_fused_full(grad, a):
                ik, kq_col, kinv_col = a
                return grad + _pull_bars_fused(ik, _child_bars(kq_col, kinv_col)), None
            grad, _ = lax.scan(step_fused_full, z_grad, (k_pull_range, kq_t, kinv_t))
            return grad
        if not stream_k and not use_nufft_any and not pull_saturates:
            k_blk_f = max(1, min(nk_pull, int(0.10 * bud) // max(1, gram_bytes + pull_bytes)))
            if k_blk_f > 1:
                def _one_full(a):
                    ik, kq_col, kinv_col = a
                    bars = _child_bars(kq_col, kinv_col)
                    xb_k = None if xb_pull is None else xb_pull[ik]
                    bar_x = _apply_gram_bars(bars, x_pull[ik], plan, xb_k=xb_k, canonical=True)
                    return _pull_one(ik, bar_x)

                return _scan_tiles_reduce(
                    lambda g, ch: g + jnp.sum(jax.vmap(_one_full)(ch), axis=0),
                    z_grad, (k_pull_range, kq_t, kinv_t), nk_pull, k_blk_f)

        def step_full(grad, a):
            ik, kq_col, kinv_col = a
            bars = _child_bars(kq_col, kinv_col)
            xb_k = None if xb_pull is None else xb_pull[ik]
            bar_x = _apply_gram_bars(bars, x_pull[ik], plan, xb_k=xb_k, canonical=True)
            return grad + _pull_one(ik, bar_x), None

        grad, _ = lax.scan(step_full, z_grad, (k_pull_range, kq_t, kinv_t))
        return grad

    k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k = ibz
    nk = k_to_ibz.shape[0]
    k_range = jnp.arange(nk, dtype=jnp.int32)
    p_range = jnp.arange(nk_pull, dtype=jnp.int32)
    need_ng_sync = bool(shard_ng and c_axes)

    def _pull_parents_all(bar_x_parents):
        if dc_pull is not None:
            dc_buckets, bkt_p_ids, l_wrap_dc = dc_pull
            return _dc_pull_parents_all(
                bar_x_parents, psi_pack, tables, ek, g_bounds, l_wrap_dc,
                dc_buckets, bkt_p_ids, m_logical, need_ng_sync, c_axes)
        bx_use = ordered_psum(bar_x_parents, c_axes) if need_ng_sync else bar_x_parents
        if not use_nufft_any and not pull_saturates:
            p_blk = max(1, min(nk_pull, int(0.10 * bud) // max(1, pull_bytes)))
            if p_blk > 1:
                return _scan_tiles_reduce(
                    lambda g, ch: g + jnp.sum(jax.vmap(lambda p: _pull_one(p, bx_use[p]))(ch), axis=0),
                    z_grad, p_range, nk_pull, p_blk)
        grad, _ = lax.scan(lambda g, p: (g + _pull_one(p, bx_use[p]), None), z_grad, p_range)
        return grad

    def _folded_child(ik, kq_col, kinv_col):
        bars = _child_bars(kq_col, kinv_col)
        inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
        bg_f = _fold_gram_bars(bars, inv_p, ph_k, ds_k, tr_k, ns, m)
        bx_f = None if xb_pull is None else _fold_x_bar_one(xb_pull[ik], inv_p, ph_k, ds_k, tr_k)
        return bg_f, bx_f

    if orbit_grad:
        if gq_q is not None and gq_shared is not None:
            # Exact G_q-little-group orbit-folded Gram adjoint: zero full-BZ g_full, O(N_orb(q)) folds!
            _, inv_perm_u, l_wrap_u, is_id_k = gq_shared
            ibz_short_l = (k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k)
            if xb_pull is not None:
                xb_blk = min(nk, max(1, min(16, int(0.08 * bud) // max(1, 2 * x_bytes))))

                def _fold_xb_tile(bx_acc, ch):
                    ik_t, p_t = ch
                    bx_t = jax.vmap(
                        lambda ik: _fold_x_bar_one(xb_pull[ik], inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik])
                    )(ik_t)
                    return bx_acc + jax.ops.segment_sum(bx_t, p_t, num_segments=nk_pull)

                bx_tot = _scan_tiles_reduce(_fold_xb_tile, jnp.zeros_like(x_pull), (k_range, k_to_ibz), nk, xb_blk)
            else:
                bx_tot = None

            q_vecs_l, n_g_l, g_uniq_l, g_trs_l, n_orb_l, rep_k_l, rep_kp_l, rep_w_l = gq_q
            ibx_s = ibz_short_l if stream_k else None
            ibg_s = None if stream_k else ibz_short_l
            x_ibz_s = x_pull if stream_k else x_gram
            (l0, l1), (r0, r1) = plan.left, plan.right
            o0, o1 = plan.occ

            if stream_k:
                def _q_gq_stream(bx_acc, qa):
                    qqd_i, qv, ng_q, gu_q, gt_q, norb_q, rk_q, rkp_q, rw_q = qa
                    qt = _reynolds_adjoint(qqd_i, qv, ng_q, gu_q, gt_q, inv_perm_u, l_wrap_u)

                    def _orb_stream(j, bx_c):
                        kl, kr, wj = rk_q[j], rkp_q[j], rw_q[j]
                        pl, pr = k_to_ibz[kl], k_to_ibz[kr]
                        gl = _get_gram_l(x_ibz_s, None, kl, plan, ns, m, True, ibx_s, None, is_id_k=is_id_k)
                        gr, go = _get_gram_ro(x_ibz_s, None, kr, plan, ns, m, True, ibx_s, None, is_id_k=is_id_k)
                        qe = (wj * qt[0])[None, None, :, :]
                        qde = (wj * qt[1])[None, None, :, :]
                        d_l = jnp.conj(qe) * gr + (jnp.conj(qde) * go if plan.idx_o >= 0 else 0.0)
                        dl_p = _fold_gram_slots_fast(d_l[None], kl, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns, m)[0]
                        bx_c = bx_c.at[pl, l0:l1].add(_apply_win_gram_bar(dl_p, x_pull[pl], l0, l1))
                        if plan.idx_o < 0:
                            dr_p = _fold_gram_slots_fast((qe * gl)[None], kr, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns, m)[0]
                            bx_c = bx_c.at[pr, r0:r1].add(_apply_win_gram_bar(dr_p, x_pull[pr], r0, r1))
                        elif plan.idx_o == plan.idx_r:
                            dro_p = _fold_gram_slots_fast(((qe + qde) * gl)[None], kr, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns, m)[0]
                            bx_c = bx_c.at[pr, r0:r1].add(_apply_win_gram_bar(dro_p, x_pull[pr], r0, r1))
                        else:
                            dro_p = _fold_gram_slots_fast(
                                jnp.stack([qe * gl, qde * gl], axis=0), kr, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns, m)
                            bx_c = bx_c.at[pr, r0:r1].add(_apply_win_gram_bar(dro_p[0], x_pull[pr], r0, r1))
                            bx_c = bx_c.at[pr, o0:o1].add(_apply_win_gram_bar(dro_p[1], x_pull[pr], o0, o1))
                        return bx_c

                    return lax.fori_loop(0, norb_q, _orb_stream, bx_acc), None

                bx_init = bx_tot if bx_tot is not None else jnp.zeros_like(x_pull)
                bx_tot, _ = lax.scan(_q_gq_stream, bx_init, (qqd_all, q_vecs_l, n_g_l, g_uniq_l, g_trs_l, n_orb_l, rep_k_l, rep_kp_l, rep_w_l))
                return _pull_parents_all(bx_tot)

            z_bg = jnp.zeros((nk_pull, plan.n_u, ns, ns, m, m), dtype)

            def _q_gq_step(bg_acc, qa):
                qqd_i, qv, ng_q, gu_q, gt_q, norb_q, rk_q, rkp_q, rw_q = qa
                qt = _reynolds_adjoint(qqd_i, qv, ng_q, gu_q, gt_q, inv_perm_u, l_wrap_u)

                def _orb_step(j, bg_c):
                    kl, kr, wj = rk_q[j], rkp_q[j], rw_q[j]
                    pl, pr = k_to_ibz[kl], k_to_ibz[kr]
                    gl = _get_gram_l(x_ibz_s, g_gram, kl, plan, ns, m, False, None, ibg_s, is_id_k=is_id_k)
                    gr, go = _get_gram_ro(x_ibz_s, g_gram, kr, plan, ns, m, False, None, ibg_s, is_id_k=is_id_k)
                    qe = (wj * qt[0])[None, None, :, :]
                    qde = (wj * qt[1])[None, None, :, :]
                    d_l = jnp.conj(qe) * gr + (jnp.conj(qde) * go if plan.idx_o >= 0 else 0.0)
                    dl_p = _fold_gram_slots_fast(d_l[None], kl, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns, m)[0]
                    bg_c = bg_c.at[pl, plan.idx_l].add(dl_p)
                    if plan.idx_o < 0:
                        dr_p = _fold_gram_slots_fast((qe * gl)[None], kr, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns, m)[0]
                        bg_c = bg_c.at[pr, plan.idx_r].add(dr_p)
                    elif plan.idx_o == plan.idx_r:
                        dro_p = _fold_gram_slots_fast(((qe + qde) * gl)[None], kr, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns, m)[0]
                        bg_c = bg_c.at[pr, plan.idx_r].add(dro_p)
                    else:
                        dro_p = _fold_gram_slots_fast(
                            jnp.stack([qe * gl, qde * gl], axis=0), kr, inv_perm_k, phase_k, d_spin_k, is_trs_k, is_id_k, ns, m)
                        bg_c = bg_c.at[pr, plan.idx_r].add(dro_p[0]).at[pr, plan.idx_o].add(dro_p[1])
                    return bg_c

                return lax.fori_loop(0, norb_q, _orb_step, bg_acc), None

            bg_tot, _ = lax.scan(_q_gq_step, z_bg, (qqd_all, q_vecs_l, n_g_l, g_uniq_l, g_trs_l, n_orb_l, rep_k_l, rep_kp_l, rep_w_l))
            if fuse_nufft_gram:
                grad, _ = lax.scan(lambda g, p: (g + _pull_bars_fused(p, bg_tot[p]), None), z_grad, p_range)
                return grad
            bar_x_parents = lax.map(
                lambda p: _apply_gram_bars(bg_tot[p], x_pull[p], plan,
                                           xb_k=(None if bx_tot is None else bx_tot[p]), canonical=True),
                p_range)
            return _pull_parents_all(bar_x_parents)

        if stream_k:
            def accum_stream(bx_acc, a):
                ik, kq_col, kinv_col = a
                p_idx = k_to_ibz[ik]
                bars_p, bx_p = _folded_child(ik, kq_col, kinv_col)
                return bx_acc.at[p_idx].add(
                    _apply_gram_bars(bars_p, x_pull[p_idx], plan, xb_k=bx_p, canonical=True)), None

            bx_tot, _ = lax.scan(accum_stream, jnp.zeros_like(x_pull), (k_range, kq_t, kinv_t))
            return _pull_parents_all(bx_tot)

        per_child = max(1, ((1 + nq_local * (1 + plan.n_u)) * gram_bytes + (0 if xb_pull is None else x_bytes)
                            if (ibz_g is not None and nq_local <= 8)
                            else (2 + (nq_local if nq_local <= 8 else 1)) * gram_bytes + (0 if xb_pull is None else x_bytes)))
        k_blk_pull = min(nk, max(1, min(8, int(0.06 * bud) // per_child)))
        z_bg = jnp.zeros((nk_pull, plan.n_u, ns, ns, m, m), dtype)

        if xb_pull is None:
            def _tile_fold_g(bg_acc, ch):
                ik_t, kq_t_b, kinv_t_b, p_t = ch
                bars_t = jax.vmap(lambda i, kqc, kic: _folded_child(i, kqc, kic)[0])(ik_t, kq_t_b, kinv_t_b)
                return bg_acc + jax.ops.segment_sum(bars_t, p_t, num_segments=nk_pull)

            if k_blk_pull >= nk:
                bars_t = jax.vmap(lambda i, kqc, kic: _folded_child(i, kqc, kic)[0])(k_range, kq_t, kinv_t)
                bg_tot = jax.ops.segment_sum(bars_t, k_to_ibz, num_segments=nk_pull)
            else:
                bg_tot = _scan_tiles_reduce(_tile_fold_g, z_bg, (k_range, kq_t, kinv_t, k_to_ibz), nk, k_blk_pull)
            bx_tot = None
        else:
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

        if fuse_nufft_gram:
            grad, _ = lax.scan(lambda g, p: (g + _pull_bars_fused(p, bg_tot[p]), None), z_grad, p_range)
            return grad
        bar_x_parents = lax.map(
            lambda p: _apply_gram_bars(bg_tot[p], x_pull[p], plan,
                                       xb_k=(None if bx_tot is None else bx_tot[p]), canonical=True),
            p_range)
        return _pull_parents_all(bar_x_parents)

    if fuse_nufft_gram:
        def step_child_fused(grad, a):
            ik, kq_col, kinv_col = a
            p_idx = k_to_ibz[ik]
            bars_p, _ = _folded_child(ik, kq_col, kinv_col)
            g_par = _pull_bars_fused(p_idx, bars_p)
            return grad + g_par[perm_k[ik]] @ R_k[ik], None

        grad, _ = lax.scan(step_child_fused, z_grad, (k_range, kq_t, kinv_t))
        return grad

    if not stream_k and not use_nufft_any and not pull_saturates and not need_ng_sync:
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
        bar_x = _apply_gram_bars(bars_p, x_pull[p_idx], plan, xb_k=bx_p, canonical=True)
        if need_ng_sync:
            bar_x = ordered_psum(bar_x, c_axes)
        g_par = _pull_one(p_idx, bar_x)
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
                 stream_k: bool = False, ibz_x=None, ibz_g=None, m_logical=None, budget: int = 1 << 34,
                 gq_q=None, x_loc=None, g_loc=None, ibz_short=None, gq_shared=None,
                 pre_g=None, return_factors: bool = False):
    """Fused per-q pipeline: tiled forward Gram/b -> Cholesky solve -> zero-scatter b-adjoint (1 q live at a time)."""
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
    use_gq = (gq_q is not None) and (pre_g is None)
    has_pre = pre_g is not None

    def _one_q_step(acc, a):
        xb_l, xb_r = acc
        if has_pre:
            kq_r, kinv_r, c_q, w_q, g_p, gd_p = a
            gq_row = None
        elif use_gq:
            kq_r, kinv_r, c_q, w_q, gq_row = a
            g_p = gd_p = None
        else:
            kq_r, kinv_r, c_q, w_q = a
            gq_row = g_p = gd_p = None
        g_q, gd_q, bm_q, bdm_q, to_q, ta_q = _q_forward(
            x_src, g_src, kq_r, c_q, plan, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g,
            cache_t=cache_t, budget=budget, gq_row=gq_row, x_loc=x_loc, g_loc=g_loc,
            ibz_short=ibz_short, gq_shared=gq_shared, skip_gram=has_pre)
        if has_pre:
            g_q, gd_q = g_p, gd_p
        if return_factors:
            cv_q, cx_q, a_q, u_q, qtr_q, bb_q, bdb_q = _solve_adjoint(
                g_q, gd_q, bm_q, bdm_q, w_q * wv, w_q * wx, ridge_rel, m_logical=m_logical, return_factors=True)
            q_out = (a_q, u_q, qtr_q)
        else:
            cv_q, cx_q, q_q, qd_q, bb_q, bdb_q = _solve_adjoint(
                g_q, gd_q, bm_q, bdm_q, w_q * wv, w_q * wx, ridge_rel, m_logical=m_logical)
            q_out = jnp.stack([q_q, qd_q], axis=0)
        xb_l, xb_r = _b_adjoint(
            xb_l, xb_r, x_src, kq_r, kinv_r, c_q, bb_q, bdb_q, plan,
            ibz_x=ibz_x, t_occ=to_q, t_all=ta_q, budget=budget)
        return (xb_l, xb_r), (w_q * cv_q, w_q * cx_q, q_out)

    if has_pre:
        scan_in = (kq, kinv_q, c, w, pre_g[0], pre_g[1])
    elif use_gq:
        scan_in = (kq, kinv_q, c, w, gq_q)
    else:
        scan_in = (kq, kinv_q, c, w)
    if nq_loc == 1:
        item0 = jax.tree_util.tree_map(lambda a: a[0], scan_in)
        (xb_l, xb_r), (cv0, cx0, q0) = _one_q_step((z_xbl, z_xbr), item0)
        q_all = jax.tree_util.tree_map(lambda a: a[None], q0)
        return _assemble_xb(xb_l, xb_r, nb, plan), (cv0[None], cx0[None], q_all)

    (xb_l, xb_r), (cv_all, cx_all, q_all) = lax.scan(_one_q_step, (z_xbl, z_xbr), scan_in)
    return _assemble_xb(xb_l, xb_r, nb, plan), (cv_all, cx_all, q_all)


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


def _nufft_precomp_fits(nk_eff: int, nb: int, ns: int, g_bounds, n_dev: int, shard_mode: str,
                        budget: int, nufft_w: int = 8, nufft_sigma: float = 2.0) -> bool:
    """Whether precomputed 5D ``U_psi (nk_loc, N1, N2, N3, B*ns)`` fits within ``_STEP1_NUFFT_HBM_FRACTION``."""
    nc = int(nb) * int(ns)
    nk_per_dev = int(nk_eff) if shard_mode == "q" else -(-int(nk_eff) // max(1, int(n_dev)))
    bytes_per_dev = nk_per_dev * _en.nufft_grid_bytes(nc, g_bounds, w=nufft_w, sigma=nufft_sigma, itemsize=16)
    return bytes_per_dev <= int(_STEP1_NUFFT_HBM_FRACTION * int(budget))


def _should_use_nufft_psi(nk_eff: int, nb: int, ns: int, ng_max: int, g_bounds, n_dev: int, shard_mode: str,
                          budget: int, use_nufft_psi="auto", nufft_w: int = 8, nufft_sigma: float = 2.0,
                          *, m_points: int | None = None, nufft_band_chunk="auto") -> bool:
    if use_nufft_psi is False:
        return False
    precomp_fits = _nufft_precomp_fits(
        nk_eff, nb, ns, g_bounds, n_dev, shard_mode, budget, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
    if use_nufft_psi is True:
        if precomp_fits:
            return True
        stream_w, stream_sig = _nufft_stream_params(nufft_w, nufft_sigma)
        per_band = _en.nufft_grid_bytes(int(ns), g_bounds, w=stream_w, sigma=stream_sig, itemsize=16)
        return (2 * per_band) <= int(_STEP1_NUFFT_HBM_FRACTION * int(budget))
    if not (precomp_fits and nufft_band_chunk == "auto"):
        return False
    k_len = 2 * int(nufft_w)
    nufft_fmas = k_len ** 3 + k_len ** 2 + k_len
    ng_per_dev = int(ng_max) // max(1, int(n_dev))
    if ng_per_dev < max(60_000, 12 * nufft_fmas):
        return False
    return True if m_points is None else (int(m_points) >= 64)


# ── Precomputed F_{q,p}(r) + es_nufft (U_b, sigma=1.5, w=8) helpers ──────────────────────────────────────────────
def _smooth_box(n: int) -> int:
    """Smallest integer ``>= max(1, n)`` with prime factors in ``{2, 3, 5, 7}``."""
    n = max(1, int(n))
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _ub_q_meta(kpts, kq_sel, miller, live):
    """Exact ``(q_vecs, m_jk, h_bounds, b_box)`` for ``F_{q,p}(r)`` band-limited 3D fields, or ``None``."""
    kpts_np = np.asarray(kpts, dtype=np.float64)
    kq_np = np.asarray(kq_sel, dtype=np.int32)
    mil_np = np.asarray(miller, dtype=np.int64)
    liv_np = np.asarray(live, dtype=bool)
    nq_pad, nk = kq_np.shape
    q_vecs = np.zeros((nq_pad, 3), dtype=np.float64)
    m_jk = np.zeros((nq_pad, nk, 3), dtype=np.int32)
    for j in range(nq_pad):
        qv = kpts_np[int(kq_np[j, 0])] - kpts_np[0]
        dk = (kpts_np[kq_np[j]] - kpts_np) - qv[None, :]
        mj = np.rint(dk)
        if float(np.max(np.abs(dk - mj))) > 1e-8:
            return None
        q_vecs[j] = qv
        m_jk[j] = mj.astype(np.int32)

    big = np.iinfo(np.int64).max
    has_any = np.any(liv_np, axis=1)
    lo = np.where(has_any[:, None], np.where(liv_np[..., None], mil_np, big).min(axis=1), 0)
    hi = np.where(has_any[:, None], np.where(liv_np[..., None], mil_np, -big).max(axis=1), 0)
    h_max = np.zeros(3, dtype=np.int64)
    for j in range(nq_pad):
        kp_j = kq_np[j]
        mj64 = m_jk[j].astype(np.int64)
        cand = np.maximum(np.abs(hi[kp_j] + mj64 - lo), np.abs(lo[kp_j] + mj64 - hi)).max(axis=0)
        h_max = np.maximum(h_max, cand)
    h_bounds = tuple(int(x) for x in h_max)
    b_box = tuple(_smooth_box(2 * h + 1) for h in h_bounds)
    return q_vecs, m_jk, h_bounds, b_box


def _should_use_ub(nk: int, n_q: int, n_dev: int, nb_r: int, nl: int, ns: int, ng: int, n_p: int,
                   no: int, m: int, h_bounds, budget: int, *,
                   use_ub="auto", ub_w: int = _UB_W_DEFAULT, ub_sigma: float = _UB_SIGMA_DEFAULT,
                   expected_evals: int = 1) -> bool:
    """Auto roofline + setup-amortization gate for precomputed ``U_b`` (``sigma=1.5, w=9``)."""
    if use_ub is False or h_bounds is None or int(n_p) <= 0 or int(n_q) <= 0:
        return False
    n_ch = int(n_p) if (int(no) == 0 or int(no) == int(nb_r)) else 2 * int(n_p)
    nq_loc = -(-int(n_q) // max(1, int(n_dev)))
    ub_bytes = nq_loc * _en.nufft_grid_bytes(n_ch, h_bounds, w=ub_w, sigma=ub_sigma, itemsize=16)
    fits = ub_bytes <= int(_UB_HBM_FRACTION * int(budget))
    if use_ub is True:
        return fits
    if not fits:
        return False
    t_parts = (1 if int(no) > 0 else 0) + (1 if int(nb_r) > int(no) else 0)
    t_1q_bytes = int(nk) * int(nl) * int(n_p) * int(ns) * int(m) * 16 * max(1, t_parts)
    cache_mult = 1.5 if t_1q_bytes > int(0.12 * int(budget)) else 1.0
    direct_ops = (float(nk) * float(nl) * float(nb_r) * float(ns)
                  * (float(n_p) / float(max(n_ch, 1))) * cache_mult)
    ub_ops = 300.0 * float((2 * int(ub_w)) ** 3)
    if direct_ops <= ub_ops:
        return False
    n_r = int(np.prod([_smooth_box(2 * int(h) + 1) for h in h_bounds]))
    m_scale = 2.0 * float(max(int(m), 1)) * float(max(n_ch, 1))
    t_direct_q = m_scale * direct_ops
    t_ub_q = m_scale * ub_ops
    t_setup_q = float(nk) * float(nl) * float(ns) * (
        float(nb_r) * float(n_p) * float(ng) + 20.0 * float(n_ch) * float(n_r)
    )
    return (t_setup_q / float(max(int(expected_evals), 1))) < 0.5 * (t_direct_q - t_ub_q)


_UB_BUILD_KERNELS: dict = {}
_UB_CACHE: dict = {}  # 1-slot: (ids, plan, mesh, w, sigma) -> (refs, ub_entry)


def _ub_grids_cached(problem: RefineProblem, c_kf_d, kq_d, w_d, plan: _WindowPlan, mesh, budget: int,
                     *, ub_w: int = _UB_W_DEFAULT, ub_sigma: float = _UB_SIGMA_DEFAULT):
    """1-slot cached q-sharded ``U_b`` NUFFT grids ``(u_b_sh, q_vecs_sh, norm_v_d, norm_x_d, ub_static)``."""
    refs = (problem.read_psi_G, problem.couplings, problem.kq, problem.q_weight)
    key = tuple(id(r) for r in refs) + (plan, mesh, int(ub_w), float(ub_sigma))
    hit = _UB_CACHE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], refs)):
        return hit[1]

    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    c_axes = axes if n_dev > 1 else ()
    kq_np = np.asarray(problem.kq, dtype=np.int32)
    n_q, nk = kq_np.shape
    sel = np.concatenate([np.arange(n_q), np.zeros((-n_q) % n_dev, np.int64)])
    kq_sel = kq_np[sel]
    live_np = np.asarray(problem.live, dtype=bool)
    miller_np = np.where(live_np[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    meta = _ub_q_meta(problem.kpts, kq_sel, miller_np, live_np)
    if meta is None:
        return None
    q_vecs_np, m_jk_np, h_bounds, b_box = meta
    g_bounds = _g_bounds_from_miller(miller_np, live_np)
    nb, ns, ng = _psi_shape_cached(problem)
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = int(c_kf_d.shape[4])
    n_ch = npr if (no == 0 or no == nb_r) else (2 * npr)
    ub_mode = 0 if no == 0 else (1 if no == nb_r else 2)

    b0, b1, b2 = b_box
    n_r = b0 * b1 * b2
    max_ch_r = max(1, int(0.08 * int(budget)) // max(1, ns * n_r * 16))
    pb = n_ch
    if pb > max_ch_r:
        divs = [d for d in range(1, min(n_ch, max_ch_r) + 1) if n_ch % d == 0]
        pb = divs[-1] if divs else max(1, max_ch_r)
    n_pb = -(-n_ch // pb)
    n_ch_pad = n_pb * pb
    lb = min(nl, max(1, max_ch_r // max(1, pb)))
    n_lb = -(-nl // lb)
    nl_pad = n_lb * lb

    k0, k1, k2 = 2 * g_bounds[0] + 1, 2 * g_bounds[1] + 1, 2 * g_bounds[2] + 1
    k_tot = k0 * k1 * k2
    flat_k_np = ((((miller_np[:, :, 0] % k0) * k1 + (miller_np[:, :, 1] % k1)) * k2 + (miller_np[:, :, 2] % k2))
                 .astype(np.int32))
    rep = NamedSharding(mesh, PartitionSpec())
    by_q = NamedSharding(mesh, PartitionSpec(axes))
    flat_k_d = device_put_process_local(np.ascontiguousarray(flat_k_np), rep)
    live_d = device_put_process_local(np.ascontiguousarray(live_np), rep)
    m_jk_d = device_put_process_local(np.ascontiguousarray(m_jk_np), by_q)
    q_vecs_d = device_put_process_local(np.ascontiguousarray(q_vecs_np), by_q)

    psi_rep = _resident_psi_cached(problem, mesh)
    has_rep = psi_rep is not None

    in_sup = {-3 + d: _en._axis_support(g_bounds[d], b_box[d])
              for d in range(3) if 2 * g_bounds[d] + 1 < b_box[d]}
    fplan = LocalFourierPlan(b_box, (-3, -2, -1), sign=+1, norm="forward", in_support=in_sup, mesh=mesh)
    ub_beta = _en.default_beta(ub_w, ub_sigma)

    # Host fetch closures when psi is not already replicated on device (bounded host cache for small WFN only)
    read_fn = problem.read_psi_G
    use_tmp_cache = (not has_rep) and (nk * nb * ns * ng * 16 <= (2 << 30))
    tmp_k_cache: dict[int, np.ndarray] = {}

    def _get_k_host(ki: int) -> np.ndarray:
        if use_tmp_cache:
            arr = tmp_k_cache.get(ki)
            if arr is None:
                arr = np.asarray(read_fn(ki), dtype=np.complex128)
                tmp_k_cache[ki] = arr
            return arr
        return np.asarray(read_fn(ki), dtype=np.complex128)

    sds_l = jax.ShapeDtypeStruct((nl, ns, ng), jnp.complex128)
    sds_r = jax.ShapeDtypeStruct((nb_r, ns, ng), jnp.complex128)
    fetch_l = lambda k: np.ascontiguousarray(_get_k_host(int(k))[l0:l1])
    fetch_r = lambda k: np.ascontiguousarray(_get_k_host(int(k))[r0:r1])

    def _build_body(c_loc, kq_loc, w_loc, mjk_loc, flat_k_r, live_r, psi_r=None):
        norm_v, norm_x = _norms_ordered(c_loc, w_loc, no, c_axes)
        px_grid = jnp.arange(b0, dtype=jnp.float64) / float(b0)
        py_grid = jnp.arange(b1, dtype=jnp.float64) / float(b1)
        pz_grid = jnp.arange(b2, dtype=jnp.float64) / float(b2)
        k_range = jnp.arange(nk, dtype=jnp.int32)
        pad_l = nl_pad - nl
        pad_p = n_ch_pad - n_ch

        def one_q(qa):
            c_q, kq_q, mjk_q = qa                                           # (nk, nb_r, nl, npr), (nk,), (nk, 3)

            def one_k(f_acc, ka):
                ik, kp, c_k, mjk_k = ka
                if psi_r is not None:
                    c_l = psi_r[ik, l0:l1]
                    c_r = psi_r[kp, r0:r1]
                else:
                    c_l = io_callback(fetch_l, sds_l, ik, ordered=False)
                    c_r = io_callback(fetch_r, sds_r, kp, ordered=False)
                c_l = jnp.where(live_r[ik][None, None, :], c_l, 0.0)
                c_r = jnp.where(live_r[kp][None, None, :], c_r, 0.0)
                c_r_mat = c_r.reshape(nb_r, ns * ng)
                c_l_p = c_l if pad_l == 0 else jnp.pad(c_l, ((0, pad_l), (0, 0), (0, 0)))
                c_l_blks = c_l_p.reshape(n_lb, lb, ns, ng)
                c_k_p = c_k if pad_l == 0 else jnp.pad(c_k, ((0, 0), (0, pad_l), (0, 0)))
                c_k_blks = jnp.swapaxes(c_k_p.reshape(nb_r, n_lb, lb, npr), 0, 1)
                fl_k = flat_k_r[ik]
                fl_kp = flat_k_r[kp]

                def one_lblk(fk_acc, lb_a):
                    cl_b, ck_b = lb_a                                       # (lb, ns, ng), (nb_r, lb, npr)
                    ul_box = (jnp.zeros((lb, ns, k_tot), jnp.complex128)
                              .at[:, :, fl_k].add(cl_b).reshape(lb, ns, k0, k1, k2))
                    ul_r = fplan(ul_box)                                    # (lb, ns, b0, b1, b2)
                    if ub_mode != 2:
                        d_g = _pin_rm(ck_b.reshape(nb_r, lb * npr).T @ c_r_mat).reshape(lb, npr, ns, ng)
                    else:
                        d_occ = _pin_rm(ck_b[:no].reshape(no, lb * npr).T @ c_r_mat[:no]).reshape(lb, npr, ns, ng)
                        d_vir = _pin_rm(ck_b[no:].reshape(nb_r - no, lb * npr).T @ c_r_mat[no:]).reshape(lb, npr, ns, ng)
                        d_g = jnp.concatenate([d_occ + d_vir, d_occ], axis=1)
                    if pad_p > 0:
                        d_g = jnp.pad(d_g, ((0, 0), (0, pad_p), (0, 0), (0, 0)))
                    d_blks = jnp.swapaxes(d_g.reshape(lb, n_pb, pb, ns, ng), 0, 1)

                    def one_pblk(dg_p):
                        vr_box = (jnp.zeros((lb, pb, ns, k_tot), jnp.complex128)
                                  .at[:, :, :, fl_kp].add(dg_p).reshape(lb, pb, ns, k0, k1, k2))
                        vr_r = fplan(vr_box)                                # (lb, pb, ns, b0, b1, b2)
                        return jnp.sum(jnp.conj(ul_r)[:, None, :, :, :, :] * vr_r, axis=(0, 2))

                    fp = lax.map(one_pblk, d_blks).reshape(n_ch_pad, b0, b1, b2)
                    return fk_acc + fp, None

                f_k, _ = lax.scan(one_lblk, jnp.zeros((n_ch_pad, b0, b1, b2), jnp.complex128), (c_l_blks, c_k_blks))
                px = jnp.exp((2j * jnp.pi) * (mjk_k[0].astype(jnp.float64) * px_grid))
                py = jnp.exp((2j * jnp.pi) * (mjk_k[1].astype(jnp.float64) * py_grid))
                pz = jnp.exp((2j * jnp.pi) * (mjk_k[2].astype(jnp.float64) * pz_grid))
                ph_m = px[:, None, None] * py[None, :, None] * pz[None, None, :]
                return f_acc + f_k * ph_m[None, :, :, :], None

            f_r_q, _ = lax.scan(one_k, jnp.zeros((n_ch_pad, b0, b1, b2), jnp.complex128), (k_range, kq_q, c_q, mjk_q))
            hat_f = local_fftn3(f_r_q[:n_ch], axes=(-3, -2, -1), norm="forward")
            return _en.prepare_box(hat_f, b_box, w=ub_w, sigma=ub_sigma, beta=ub_beta, mode_bounds=h_bounds)

        return lax.map(one_q, (c_loc, kq_loc, mjk_loc)), norm_v, norm_x

    rep_s, by_q_s = PartitionSpec(), PartitionSpec(axes)
    if has_rep:
        kkey = (mesh, b_box, g_bounds, h_bounds, int(ub_w), float(ub_sigma), nl, nb_r, no, npr, ns, ng, lb, pb, True)
        fn = _UB_BUILD_KERNELS.get(kkey)
        if fn is None:
            _UB_BUILD_KERNELS.clear()
            fn = jax.jit(shard_map(
                _build_body, mesh=mesh,
                in_specs=(by_q_s, by_q_s, by_q_s, by_q_s, rep_s, rep_s, rep_s),
                out_specs=(by_q_s, rep_s, rep_s), check_vma=False))
            _UB_BUILD_KERNELS[kkey] = fn
        u_b_sh, nv_d, nx_d = fn(c_kf_d, kq_d, w_d, m_jk_d, flat_k_d, live_d, psi_rep)
    else:
        fn = jax.jit(shard_map(
            _build_body, mesh=mesh,
            in_specs=(by_q_s, by_q_s, by_q_s, by_q_s, rep_s, rep_s),
            out_specs=(by_q_s, rep_s, rep_s), check_vma=False))
        u_b_sh, nv_d, nx_d = fn(c_kf_d, kq_d, w_d, m_jk_d, flat_k_d, live_d)
        tmp_k_cache.clear()

    ub_static = (int(ub_mode), int(ub_w), float(ub_sigma), float(ub_beta), int(npr))
    entry = ((u_b_sh, q_vecs_d, nv_d, nx_d), ub_static)
    _UB_CACHE.clear()
    _UB_CACHE[key] = (refs, entry)
    return entry


# ── GWJAX Mode 1 (make_fused_conv_kparent) + Mode 7 (KCONV_KLEAD_UNFOLD + Reynolds) adapter ──────────────────────
def _detect_regular_kgrid(kpts, kq):
    """Detect regular C-order 3D k-grid ``(kgrid, k_from_c, c_from_k, q_c_rows)`` or return ``None``."""
    kpts_np = np.asarray(kpts, dtype=np.float64)
    kq_np = np.asarray(kq, dtype=np.int32)
    nk = int(kpts_np.shape[0])
    if nk <= 1:
        return None
    k_rel = np.mod(kpts_np - kpts_np[0], 1.0)
    k_rel = np.where(np.abs(k_rel - 1.0) < 1e-7, 0.0, k_rel)
    k_rel = np.where(np.abs(k_rel) < 1e-7, 0.0, k_rel)
    kg = []
    nodes = np.zeros((nk, 3), dtype=np.int64)
    for a in range(3):
        vals = np.unique(np.round(k_rel[:, a], 7))
        n_a = int(vals.size)
        if n_a < 1:
            return None
        scaled = k_rel[:, a] * float(n_a)
        idx = np.rint(scaled).astype(np.int64)
        if float(np.max(np.abs(scaled - idx))) > 1e-5:
            return None
        kg.append(n_a)
        nodes[:, a] = idx % n_a
    if kg[0] * kg[1] * kg[2] != nk:
        return None
    c_from_k = ((nodes[:, 0] * kg[1] + nodes[:, 1]) * kg[2] + nodes[:, 2]).astype(np.int32)
    if np.unique(c_from_k).size != nk:
        return None
    k_from_c = np.empty(nk, dtype=np.int32)
    k_from_c[c_from_k] = np.arange(nk, dtype=np.int32)

    nq = int(kq_np.shape[0])
    q_c_rows = np.empty(nq, dtype=np.int32)
    kg_arr = np.asarray(kg, dtype=np.int64)
    for j in range(nq):
        qv = np.mod(kpts_np[int(kq_np[j, 0])] - kpts_np[0], 1.0)
        q_scaled = qv * kg_arr.astype(np.float64)
        q_node = np.rint(q_scaled).astype(np.int64)
        if float(np.max(np.abs(q_scaled - q_node))) > 1e-5:
            return None
        q_node = q_node % kg_arr
        exp_nodes = (nodes + q_node[None, :]) % kg_arr
        exp_c = (exp_nodes[:, 0] * kg[1] + exp_nodes[:, 1]) * kg[2] + exp_nodes[:, 2]
        if not np.array_equal(c_from_k[kq_np[j]], exp_c):
            return None
        q_c_rows[j] = int((q_node[0] * kg[1] + q_node[1]) * kg[2] + q_node[2])
    return (int(kg[0]), int(kg[1]), int(kg[2])), k_from_c, c_from_k, q_c_rows


def _should_use_kconv(kgrid_info, n_q: int, nk: int, nk_pad: int, n_u: int, ns: int, m_pad: int,
                      stream_k: bool, shard_k: bool, is_ibz: bool, gq_ok: bool, orbit_grad: bool,
                      budget: int, *, use_kconv="auto") -> bool:
    """Gate for GWJAX Mode 1 + Mode 7 adapter."""
    if use_kconv is False or stream_k or kgrid_info is None or int(nk) <= 1:
        return False
    if is_ibz and not (gq_ok and bool(orbit_grad)):
        return False
    q_buf_bytes = 4 * int(nk) * int(m_pad) * int(m_pad) * 16
    if q_buf_bytes > int(_KCONV_HBM_FRACTION * int(budget)):
        return False
    if shard_k and (int(nk_pad) * int(n_u) * (int(ns) * int(m_pad)) ** 2 * 16 > int(_KCONV_HBM_FRACTION * int(budget))):
        return False
    if use_kconv is True:
        return True
    g_full_bytes = int(nk) * int(n_u) * (int(ns) * int(m_pad)) ** 2 * 16
    return (int(n_q) >= 4) and (int(nk) >= 9 or int(m_pad) > 64 or g_full_bytes > int(0.15 * int(budget)))


_KCONV_CACHE: dict = {}     # 1-slot: (ids, mesh, is_ibz, orbit_grad) -> (refs, kc_entry)


def _make_local_mode7_fn(mesh, kgrid: tuple[int, int, int], ns: int, store_rows: np.ndarray,
                         spin_host: np.ndarray, is_ibz: bool):
    """Rank-local Mode 7 (IBZ unfold conv) or Mode 2 (full-BZ conv) callable on canonical Grams."""
    from ffi.fft import (
        KCONV_KLEAD_UNFOLD_TARGET, _kgrid_attrs, _mathdx_common, _require_target, _store_row_map,
        cubin_cache_dir, ffi_fft_scale, kconv_backend, klead_unfold_kf, klead_unfold_scratch_bytes,
        make_local_kconv_klead, rocm_kbox_target,
    )
    from symmetry_maps import apply_unfold_load_tables_local

    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    if not is_ibz:
        conv_local = make_local_kconv_klead(mesh, kg, norm="ortho", mult=1.0)

        def _full_m2(g_canon, v_r, _t_dev):
            m = int(g_canon.shape[-1])
            t_in = g_canon.reshape(nk, 1, m, 1, m) if ns == 1 else jnp.transpose(g_canon, (0, 1, 3, 2, 4))
            u = conv_local(t_in, v_r)
            return u.reshape(nk, 1, 1, m, m) if ns == 1 else jnp.transpose(u, (0, 1, 3, 2, 4))

        return _full_m2

    rows, kout = _store_row_map(store_rows, nk, "refine Mode 7")
    n_out = int(rows.size)
    backend = kconv_backend(mesh, kg)
    si, sf = ffi_fft_scale("ifftn", "ortho", nk), ffi_fft_scale("fftn", "ortho", nk)
    eff_scale = float(si * sf)
    kout_np = np.asarray(kout, dtype=np.int32)

    if backend == "mathdx":
        use_kf = ns <= 2 and klead_unfold_scratch_bytes(kg, ns, 1, fused_w=False) == 0
        target = KCONV_KLEAD_UNFOLD_TARGET if use_kf else "lorrax_mathdx_kconv_klead_unfold_xblock"
        _require_target(target, "CUDA")
        attrs = _kgrid_attrs(kg, scale=np.float64(eff_scale), **_mathdx_common())

        def _cuda_m7(g_canon, v_r, t_dev):
            n_par, m = int(g_canon.shape[0]), int(g_canon.shape[-1])
            g_flat = (g_canon.reshape(n_par, m, m) if ns == 1
                      else jnp.transpose(g_canon, (0, 3, 1, 4, 2)).reshape(n_par, m * ns, m * ns))
            kf_args = (klead_unfold_kf(t_dev.lsrc, ns), klead_unfold_kf(t_dev.rsrc, ns)) if use_kf else ()
            u = jax.ffi.ffi_call(target, jax.ShapeDtypeStruct((n_out, ns, m, ns, m), g_canon.dtype))(
                g_flat, g_flat, t_dev.row, t_dev.trs, t_dev.lsrc, t_dev.rsrc, t_dev.mph, t_dev.nph,
                t_dev.spin, jnp.asarray(kout_np), v_r, *kf_args,
                conj_src=np.int64(1), x0=np.int64(0), bx=np.int64(0), xs=np.int64(0), xn=np.int64(0), **attrs)
            return u.reshape(n_out, 1, 1, m, m) if ns == 1 else jnp.transpose(u, (0, 1, 3, 2, 4))

        return _cuda_m7

    kbox = rocm_kbox_target(mesh, kg, "kconv_klead_unfold", ns)
    if kbox is not None:
        attrs = _kgrid_attrs(kg, scale=np.float64(eff_scale), cubin_dir=cubin_cache_dir())

        def _rocm_m7(g_canon, v_r, t_dev):
            n_par, m = int(g_canon.shape[0]), int(g_canon.shape[-1])
            g_flat = (g_canon.reshape(n_par, m, m) if ns == 1
                      else jnp.transpose(g_canon, (0, 3, 1, 4, 2)).reshape(n_par, m * ns, m * ns))
            u = jax.ffi.ffi_call(kbox, jax.ShapeDtypeStruct((n_out, ns, m, ns, m), g_canon.dtype))(
                g_flat, g_flat, t_dev.row, t_dev.trs, t_dev.lsrc, t_dev.rsrc, t_dev.mph, t_dev.nph,
                t_dev.spin, jnp.asarray(kout_np), v_r,
                conj_src=np.int64(1), x0=np.int64(0), bx=np.int64(0), xs=np.int64(0), xn=np.int64(0), **attrs)
            return u.reshape(n_out, 1, 1, m, m) if ns == 1 else jnp.transpose(u, (0, 1, 3, 2, 4))

        return _rocm_m7

    conv_local = make_local_kconv_klead(mesh, kg, norm="ortho", mult=1.0)
    rows_np = np.asarray(rows, dtype=np.int32)

    def _xla_m7(g_canon, v_r, t_dev):
        n_par, m = int(g_canon.shape[0]), int(g_canon.shape[-1])
        g_flat = (g_canon.reshape(n_par, m, m) if ns == 1
                  else jnp.transpose(g_canon, (0, 3, 1, 4, 2)).reshape(n_par, m * ns, m * ns))
        o = apply_unfold_load_tables_local(g_flat, jnp.conj(g_flat), t_dev, spin_host)
        u = jnp.take(conv_local(jnp.transpose(o, (0, 2, 1, 4, 3)), v_r), jnp.asarray(rows_np), axis=0)
        return u.reshape(n_out, 1, 1, m, m) if ns == 1 else jnp.transpose(u, (0, 1, 3, 2, 4))

    return _xla_m7


def _kconv_plan_cached(problem: RefineProblem, tbl: IBZKTable | None, mesh, plan: _WindowPlan,
                       ns: int, m_pad: int, n_pr: int, orbit_grad: bool, gq_ok: bool,
                       budget: int | None = None):
    """1-slot cached Mode 1 + Mode 7 host/device plan ``(kc_dev, kc_static)`` or ``None``."""
    is_ibz = tbl is not None
    bud = _rank_hbm_budget_bytes(mesh) if budget is None else int(budget)
    refs = (tbl, problem.kq, problem.kpts)
    key = tuple(id(r) for r in refs) + (mesh, plan, int(ns), int(m_pad), int(n_pr), bool(orbit_grad), bool(gq_ok), bud)
    hit = _KCONV_CACHE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], refs)):
        return hit[1]

    kq_np = np.asarray(problem.kq, dtype=np.int32)
    kpts_np = np.asarray(problem.kpts, dtype=np.float64)
    grid_info = _detect_regular_kgrid(kpts_np, kq_np)
    if grid_info is None:
        return None
    kgrid, k_from_c, c_from_k, q_c_rows_raw = grid_info
    nk = int(kpts_np.shape[0])
    n_q = int(kq_np.shape[0])

    from contextlib import nullcontext
    from ffi.common import ffi_loader
    from ffi.fft import (
        HOST_KCONV_KLEAD_TARGET, kconv_backend, make_fused_conv_kparent,
        make_local_kfft_klead, rocm_parent_target, xla_reference,
    )
    try:
        backend = kconv_backend(mesh, kgrid)
        if max(kgrid) > 64:
            return None
    except ValueError:
        return None
    use_cpu_xla = (backend == "plan") and (not ffi_loader.probe_target(HOST_KCONV_KLEAD_TARGET, "cpu")[0])

    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    sel = np.concatenate([np.arange(n_q), np.zeros((-n_q) % n_dev, np.int64)])
    kq_sel = kq_np[sel]
    q_c_rows_pad = q_c_rows_raw[sel].astype(np.int32)
    nq_pad = int(sel.size)
    rep = NamedSharding(mesh, PartitionSpec())
    by_q = NamedSharding(mesh, PartitionSpec(axes))

    if is_ibz:
        if (not gq_ok) or (not orbit_grad) or (tbl.k_perm_grp is None) or (tbl.grp_to_uniq is None):
            return None
        k_perm = np.asarray(tbl.k_perm_grp, dtype=np.int32)
        grp_u = np.asarray(tbl.grp_to_uniq, dtype=np.int32)
        grp_tr = np.asarray(tbl.trs_grp, dtype=bool)
        n_grp = int(k_perm.shape[0])
        kg_arr = np.asarray(kgrid, dtype=np.int64)
        # Map every (q_j, g) -> image q_c in C-order and verify disjoint stars across real q's
        q_vecs_pad = np.zeros((nq_pad, 3), dtype=np.float64)
        g_lists: list[list[int]] = []
        star_lists: list[list[tuple[int, int]]] = []
        seen_real_q: set[int] = set()
        for j in range(nq_pad):
            kq_r = kq_sel[j]
            qv = kpts_np[int(kq_r[0])] - kpts_np[0]
            dk = (kpts_np[kq_r] - kpts_np) - qv[None, :]
            if float(np.max(np.abs(dk - np.rint(dk)))) > 1e-8:
                return None
            q_vecs_pad[j] = qv
            q_self = int(q_c_rows_pad[j])
            gq_ops: list[int] = []
            star_map: dict[int, int] = {}
            for g in range(n_grp):
                k1 = int(k_perm[g, 0])
                kp1 = int(k_perm[g, int(kq_r[0])])
                dq = np.mod(kpts_np[kp1] - kpts_np[k1], 1.0) * kg_arr.astype(np.float64)
                qn = np.rint(dq).astype(np.int64)
                if float(np.max(np.abs(dq - qn))) > 1e-5:
                    return None
                qn = qn % kg_arr
                qc_img = int((qn[0] * kgrid[1] + qn[1]) * kgrid[2] + qn[2])
                if qc_img == q_self:
                    if not np.array_equal(k_perm[g, kq_r], kq_r[k_perm[g]]):
                        return None
                    gq_ops.append(g)
                if qc_img not in star_map:
                    star_map[qc_img] = g
            if (not gq_ops) or (len(gq_ops) * len(star_map) != n_grp):
                return None
            if j < n_q:
                if any(qc in seen_real_q for qc in star_map):
                    return None
                seen_real_q.update(star_map.keys())
            g_lists.append(gq_ops)
            star_lists.append(list(star_map.items()))

        max_g = max(len(gl) for gl in g_lists)
        max_star = max(len(sl) for sl in star_lists)
        n_g_arr = np.array([len(gl) for gl in g_lists], dtype=np.int32)
        g_uniq_arr = np.zeros((nq_pad, max_g), dtype=np.int32)
        g_trs_arr = np.zeros((nq_pad, max_g), dtype=bool)
        star_len_arr = np.array([len(sl) for sl in star_lists], dtype=np.int32)
        star_qc_arr = np.zeros((nq_pad, max_star), dtype=np.int32)
        star_u_arr = np.zeros((nq_pad, max_star), dtype=np.int32)
        star_tr_arr = np.zeros((nq_pad, max_star), dtype=bool)
        for j in range(nq_pad):
            gl = g_lists[j]
            g_uniq_arr[j, :len(gl)] = grp_u[gl]
            g_trs_arr[j, :len(gl)] = grp_tr[gl]
            for t, (qc_img, g_rep) in enumerate(star_lists[j]):
                star_qc_arr[j, t] = qc_img
                star_u_arr[j, t] = grp_u[g_rep]
                star_tr_arr[j, t] = grp_tr[g_rep]

        irr_c = np.ascontiguousarray(tbl.k_to_ibz[k_from_c], dtype=np.int32)
        sym_c = np.ascontiguousarray(tbl.k_to_uniq[k_from_c], dtype=np.int32)
        trs_c = np.ascontiguousarray(tbl.is_trs[k_from_c], dtype=np.int32)
        k_par_c = np.ascontiguousarray(kpts_np[tbl.parent_k], dtype=np.float64)
        d_spin_c = np.ascontiguousarray(tbl.D_spin[k_from_c], dtype=np.complex128)
        coef_c = np.ascontiguousarray(
            np.einsum("kac,kbe->kabce", d_spin_c, np.conj(d_spin_c)).reshape(nk, ns * ns, ns * ns),
            dtype=np.complex128)
        store_rows = np.ascontiguousarray(c_from_k[tbl.parent_k], dtype=np.int32)
        star_mult_p = np.ascontiguousarray(np.bincount(tbl.k_to_ibz, minlength=tbl.nk_ibz), dtype=np.float64)
        use_lr_reynolds = bool(
            int(n_pr) <= 128
            and 2 * int(max_g) * int(m_pad) * int(n_pr) * 16 <= int(0.05 * int(bud))
        )
        kc_q_sh = tuple(device_put_process_local(np.ascontiguousarray(a), by_q) for a in (
            q_c_rows_pad, q_vecs_pad, n_g_arr, g_uniq_arr, g_trs_arr,
            star_len_arr, star_qc_arr, star_u_arr, star_tr_arr,
        ))
        kc_rep_d = tuple(device_put_process_local(np.ascontiguousarray(a), rep) for a in (
            irr_c, sym_c, trs_c, k_par_c, d_spin_c, coef_c, star_mult_p,
            k_from_c.astype(np.int32), c_from_k.astype(np.int32),
            np.ascontiguousarray(tbl.R_uniq, dtype=np.float64),
            np.ascontiguousarray(tbl.tau_uniq, dtype=np.float64),
        ))
        n_par = int(tbl.nk_ibz)
    else:
        irr_c = np.ascontiguousarray(k_from_c, dtype=np.int32)
        sym_c = np.zeros(nk, dtype=np.int32)
        trs_c = np.zeros(nk, dtype=np.int32)
        k_par_c = np.zeros((nk, 3), dtype=np.float64)
        d_spin_c = np.broadcast_to(np.eye(ns, dtype=np.complex128), (nk, ns, ns)).copy()
        coef_c = np.broadcast_to(np.eye(ns * ns, dtype=np.complex128), (nk, ns * ns, ns * ns)).copy()
        store_rows = np.arange(nk, dtype=np.int32)
        star_mult_p = np.ones(nk, dtype=np.float64)
        use_lr_reynolds = False
        kc_q_sh = (device_put_process_local(np.ascontiguousarray(q_c_rows_pad), by_q),)
        kc_rep_d = tuple(device_put_process_local(np.ascontiguousarray(a), rep) for a in (
            irr_c, sym_c, trs_c, k_par_c, d_spin_c, coef_c, star_mult_p,
            k_from_c.astype(np.int32), c_from_k.astype(np.int32),
        ))
        n_par = nk

    is_rocm = (backend != "mathdx") and (rocm_parent_target(mesh, kgrid, ns) is not None)
    pl_id = np.arange(ns, dtype=np.int32)
    ph_id = np.ones(ns, dtype=np.complex128)
    eq_lr = (plan.idx_r == plan.idx_l) and (not is_rocm)
    eq_lo = (plan.idx_o == plan.idx_l) and (not is_rocm)
    with (xla_reference() if use_cpu_xla else nullcontext()):
        pair_lr = make_fused_conv_kparent(
            mesh, kgrid, ns, (m_pad, m_pad),
            perm_l=pl_id, phase_l=ph_id, perm_r=pl_id, phase_r=ph_id,
            centroid_major=True, close_conj=False, equal_windows=eq_lr)
        if plan.idx_o < 0 or plan.idx_o == plan.idx_r:
            pair_lo = None
        elif eq_lo == eq_lr:
            pair_lo = pair_lr
        else:
            pair_lo = make_fused_conv_kparent(
                mesh, kgrid, ns, (m_pad, m_pad),
                perm_l=pl_id, phase_l=ph_id, perm_r=pl_id, phase_r=ph_id,
                centroid_major=True, close_conj=False, equal_windows=eq_lo)

        kfft_ifft_fwd = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="forward")
        m7_fn = _make_local_mode7_fn(mesh, kgrid, ns, store_rows, d_spin_c, is_ibz)

    kc_static = (
        kgrid, int(nk), int(n_par), bool(is_ibz), bool(use_lr_reynolds),
        pair_lr, pair_lo, kfft_ifft_fwd, m7_fn,
    )
    entry = ((kc_q_sh, kc_rep_d), kc_static)
    _KCONV_CACHE.clear()
    _KCONV_CACHE[key] = (refs, entry)
    return entry


def _reynolds_low_rank(a_q, u_q, q_tr_q, wx_q, q_vec, n_g_q, g_uniq_q, g_trs_q, perm_u, l_wrap_u, valid, idx):
    """Low-rank ``O(|G_q| M P + M^2 |G_q| P)`` Reynolds projection of ``(Q, Q_D)`` over ``G_q``."""
    m, npr = int(a_q.shape[0]), int(a_q.shape[1])
    max_g = int(g_uniq_q.shape[0])
    i_arr = jnp.arange(max_g, dtype=jnp.int32)

    def one_g(a):
        i, s, tr = a
        pg = perm_u[s]
        msk = (i < n_g_q).astype(jnp.float64)
        sign = jnp.where(tr, -1.0, 1.0)
        ph = jnp.exp((2j * jnp.pi) * (sign * jnp.einsum("mi,i->m", l_wrap_u[s], q_vec))) * msk
        ag = jnp.take(a_q, pg, axis=0, mode="clip")
        ug = jnp.take(u_q, pg, axis=0, mode="clip")
        ag = jnp.where(tr, jnp.conj(ag), ag) * ph[:, None]
        ug = jnp.where(tr, jnp.conj(ug), ug) * ph[:, None]
        return ag, ug

    a_all, u_all = jax.vmap(one_g)((i_arr, g_uniq_q, g_trs_q))              # (max_g, M, P)
    a_mat = jnp.swapaxes(a_all, 0, 1).reshape(m, max_g * npr)
    u_mat = jnp.swapaxes(u_all, 0, 1).reshape(m, max_g * npr)
    inv_ng = 1.0 / jnp.maximum(n_g_q.astype(jnp.float64), 1.0)
    au = _pin_rm(jnp.concatenate([a_mat, u_mat], axis=0) @ jnp.conj(a_mat).T) * inv_ng
    aa_bar, ua_bar = au[:m], au[m:]
    q0_bar = ua_bar + jnp.conj(ua_bar.T)
    q_tr_eff = jnp.where(n_g_q > 0, q_tr_q, 0.0) if max_g > 0 else jnp.zeros_like(q_tr_q)
    q_diag = jnp.where(valid, q_tr_eff, 0.0) if valid is not None else jnp.full((m,), q_tr_eff)
    q_bar = q0_bar.at[idx, idx].add(q_diag)
    qd_bar = (-wx_q) * aa_bar
    return q_bar, qd_bar


def _kconv_mode1_forward(g_loc, plan: _WindowPlan, ns: int, m: int, perm_u, l_wrap_u, kc_pack, kc_static):
    """Exact Mode 1 forward ``(G_q, G_D)`` of shape ``(nq_loc, M, M)`` each from parent/full Grams."""
    kc_q_sh, kc_rep_d = kc_pack
    _, _, n_par, is_ibz, _, pair_lr, pair_lo, _, _ = kc_static
    q_c_rows_loc = kc_q_sh[0]
    irr_c, sym_c, trs_c, k_par_c, _, coef_c = kc_rep_d[:6]
    if is_ibz:
        left_p = right_p = perm_u
        l_arr = r_arr = l_wrap_u
    else:
        left_p = right_p = jnp.arange(m, dtype=jnp.int32)[None, :]
        l_arr = r_arr = jnp.zeros((1, m, 3), jnp.float64)
    tables = (irr_c, sym_c, left_p, right_p, l_arr, r_arr, k_par_c, trs_c, coef_c, coef_c)
    to_m1 = (lambda g4: g4.reshape(n_par, 1, m, 1, m)) if ns == 1 else (lambda g4: jnp.transpose(g4, (0, 1, 3, 2, 4)))
    d_l = to_m1(g_loc[:, plan.idx_l])
    d_r = d_l if plan.idx_r == plan.idx_l else to_m1(g_loc[:, plan.idx_r])
    g_q = jnp.conj(pair_lr(d_l, d_r, tables, q_rows=q_c_rows_loc))
    if plan.idx_o < 0:
        gd_q = jnp.zeros_like(g_q)
    elif plan.idx_o == plan.idx_r:
        gd_q = g_q
    else:
        d_o = d_l if plan.idx_o == plan.idx_l else to_m1(g_loc[:, plan.idx_o])
        gd_q = jnp.conj(pair_lo(d_l, d_o, tables, q_rows=q_c_rows_loc))
    return g_q, gd_q


def _kconv_mode7_backward(g_loc, plan: _WindowPlan, ns: int, m: int, qqd_or_factors, w_loc, wx,
                          perm_u, l_wrap_u, perm_k, phase_k, kc_pack, kc_static, m_logical=None):
    """Exact Mode 7 (IBZ) / Mode 2 (full-BZ) Gram adjoint -> ``bg_tot (n_out, n_u, ns, ns, M, M)``."""
    from symmetry_maps import UnfoldLoadTables

    kc_q_sh, kc_rep_d = kc_pack
    _, nk, n_par, is_ibz, use_lr_reynolds, _, _, kfft_ifft_fwd, m7_fn = kc_static
    irr_c, _, trs_c, _, d_spin_c, _, star_mult_p, k_from_c, c_from_k = kc_rep_d[:9]
    need_d = plan.idx_o >= 0
    z_q = jnp.zeros((nk, m, m), g_loc.dtype)
    z_qt = (z_q, z_q) if need_d else (z_q,)

    if is_ibz:
        _, q_vecs_l, n_g_l, g_uniq_l, g_trs_l, star_len_l, star_qc_l, star_u_l, star_tr_l = kc_q_sh
        idx = jnp.arange(m, dtype=jnp.int32)
        valid = (idx < m_logical) if m_logical is not None else None

        def _scatter_q(qt_acc, qa):
            if use_lr_reynolds:
                a_q, u_q, qtr_q, w_q, qv, ng_q, gu_q, gt_q, sl_q, sqc_q, su_q, str_q = qa
                qb, qdb = _reynolds_low_rank(
                    a_q, u_q, qtr_q, w_q * wx, qv, ng_q, gu_q, gt_q, perm_u, l_wrap_u, valid, idx)
                q2_bar = jnp.stack([qb, qdb], axis=0) if need_d else qb[None]
            else:
                qqd_q, qv, ng_q, gu_q, gt_q, sl_q, sqc_q, su_q, str_q = qa
                q2_in = qqd_q if need_d else qqd_q[0:1]
                inv_ng = 1.0 / jnp.maximum(ng_q.astype(jnp.float64), 1.0)
                q2_bar = _reynolds_forward(q2_in, qv, ng_q, gu_q, gt_q, perm_u, l_wrap_u) * inv_ng
            q2_bar = q2_bar / jnp.maximum(sl_q.astype(jnp.float64), 1.0)

            def _star_step(t, acc):
                qc = sqc_q[t]
                s = su_q[t]
                tr = str_q[t]
                pg = perm_u[s]
                sign = jnp.where(tr, -1.0, 1.0)
                ph = jnp.exp((2j * jnp.pi) * (sign * jnp.einsum("mi,i->m", l_wrap_u[s], qv)))
                val = jnp.take(jnp.take(q2_bar, pg, axis=-2, mode="clip"), pg, axis=-1, mode="clip")
                val = jnp.where(tr, jnp.conj(val), val) * (ph[None, :, None] * jnp.conj(ph)[None, None, :])
                cur0 = lax.dynamic_slice_in_dim(acc[0], qc, 1, axis=0)
                nxt0 = lax.dynamic_update_slice_in_dim(acc[0], (cur0 + val[0:1]).astype(acc[0].dtype), qc, axis=0)
                if not need_d:
                    return (nxt0,)
                cur1 = lax.dynamic_slice_in_dim(acc[1], qc, 1, axis=0)
                nxt1 = lax.dynamic_update_slice_in_dim(acc[1], (cur1 + val[1:2]).astype(acc[1].dtype), qc, axis=0)
                return (nxt0, nxt1)

            return lax.fori_loop(0, sl_q, _star_step, qt_acc), None

        if use_lr_reynolds:
            a_all, u_all, qtr_all = qqd_or_factors
            scan_in = (a_all, u_all, qtr_all, w_loc, q_vecs_l, n_g_l, g_uniq_l, g_trs_l,
                       star_len_l, star_qc_l, star_u_l, star_tr_l)
        else:
            scan_in = (qqd_or_factors, q_vecs_l, n_g_l, g_uniq_l, g_trs_l,
                       star_len_l, star_qc_l, star_u_l, star_tr_l)
        q_tildes, _ = lax.scan(_scatter_q, z_qt, scan_in)
        perm_c = perm_k[k_from_c]
        phase_c = phase_k[k_from_c]
        mph = jnp.repeat(phase_c, ns, axis=1)
        lsrc = (perm_c[:, :, None] * ns + jnp.arange(ns, dtype=jnp.int32)[None, None, :]).reshape(nk, m * ns)
        t_dev = UnfoldLoadTables(
            row=irr_c, trs=trs_c, lsrc=lsrc, rsrc=lsrc, mph=mph, nph=jnp.conj(mph),
            spin=d_spin_c, n_parent=n_par, mesh_shape=(1, 1), conj_trs=0, spin_r=d_spin_c)
        g_in = g_loc
    else:
        q_c_rows_loc = kc_q_sh[0]
        qt0 = z_q.at[q_c_rows_loc].add(qqd_or_factors[:, 0])
        q_tildes = (qt0, z_q.at[q_c_rows_loc].add(qqd_or_factors[:, 1])) if need_d else (qt0,)
        t_dev = None
        g_in = g_loc[k_from_c]

    w_r = kfft_ifft_fwd(q_tildes[0])
    wd_r = kfft_ifft_fwd(q_tildes[1]) if need_d else None

    g_l = g_in[:, plan.idx_l]
    g_r = g_in[:, plan.idx_r]
    g_o = g_in[:, plan.idx_o] if need_d else None
    if plan.n_u == 1:
        v_tot = (2.0 * jnp.real(w_r) if not need_d else 2.0 * jnp.real(w_r + wd_r)).astype(w_r.dtype)
        bg = m7_fn(g_l, v_tot, t_dev)[:, None]
    elif plan.idx_r == plan.idx_l:
        b_0 = m7_fn(g_l, (2.0 * jnp.real(w_r)).astype(w_r.dtype), t_dev) + m7_fn(g_o, jnp.conj(wd_r), t_dev)
        b_1 = m7_fn(g_l, wd_r, t_dev)
        bg = jnp.stack([b_0, b_1], axis=1)
    elif not need_d:
        b_l = m7_fn(g_r, jnp.conj(w_r), t_dev)
        b_r = m7_fn(g_l, w_r, t_dev)
        bg = jnp.stack([b_l, b_r], axis=1)
    elif plan.idx_o == plan.idx_r:
        w_sum = w_r + wd_r
        b_l = m7_fn(g_r, jnp.conj(w_sum), t_dev)
        b_r = m7_fn(g_l, w_sum, t_dev)
        bg = jnp.stack([b_l, b_r], axis=1)
    elif plan.idx_o == plan.idx_l:
        b_l = m7_fn(g_r, jnp.conj(w_r), t_dev) + m7_fn(g_l, (2.0 * jnp.real(wd_r)).astype(wd_r.dtype), t_dev)
        b_r = m7_fn(g_l, w_r, t_dev)
        bg = jnp.stack([b_l, b_r], axis=1)
    else:
        b_l = m7_fn(g_r, jnp.conj(w_r), t_dev) + m7_fn(g_o, jnp.conj(wd_r), t_dev)
        b_r = m7_fn(g_l, w_r, t_dev)
        b_o = m7_fn(g_l, wd_r, t_dev)
        bg = jnp.stack([b_l, b_r, b_o], axis=1)

    if is_ibz:
        return bg * star_mult_p[:, None, None, None, None, None]
    return bg[c_from_k]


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
_IBZ_PSI_CACHE: dict = {}  # 1-slot: (id(read_psi_G), mesh, use_nufft, w, sigma, shard_ng) -> (read_psi_G, psi_ibz, meta_dev)
_IBZ_Q_CACHE: dict = {}    # 1-slot: (id(c), id(kq), id(tbl), mesh) -> (refs, c_rot_d)
_IBZ_PERM_CACHE: dict = {} # 1-slot: (id(tbl), mesh, m_pad) -> (tbl, perm_u_np, (pk, ipk), (pu, ipu, gq_ok))
_IBZ_GQ_CACHE: dict = {}   # 1-slot: (id(tbl), id(kq), id(kpts), mesh) -> (refs, gq_dev | None)
_IBZ_DC_CACHE: dict = {}   # 1-slot: (id(tbl), mesh, m, m_pad, id(perm_u)) -> (refs, (bkt_p_ids, inv_p_order, dc_dev) | None)
_GN_KERNELS: dict = {}


def _load_psi_indices(read_psi_G, idx_np: np.ndarray, nk: int, shape, mesh, spec: PartitionSpec,
                      capture: dict[int, np.ndarray] | None = None):
    """Pull ``psi(G)`` for ``idx_np`` onto ``mesh`` with sharding ``spec`` via ``io_callback(read_psi_G)``."""
    shape_t = tuple(int(a) for a in shape)
    sds = jax.ShapeDtypeStruct(shape_t, jnp.complex128)
    zero_k = np.zeros(shape_t, dtype=np.complex128)
    local_cache: dict[int, np.ndarray] = capture if capture is not None else {}

    def fetch(k):
        ki = int(k)
        if ki >= nk:
            return zero_k
        arr = local_cache.get(ki)
        if arr is None:
            arr = np.asarray(read_psi_G(ki), dtype=np.complex128)
            local_cache[ki] = arr
        return arr

    idx_d = device_put_process_local(np.asarray(idx_np, dtype=np.int32), NamedSharding(mesh, spec))
    out = jax.jit(shard_map(
        lambda ks_loc: lax.map(lambda k: io_callback(fetch, sds, k, ordered=False), ks_loc),
        mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False))(idx_d)
    if capture is None:
        local_cache.clear()
    return out


def _load_psi_indices_ng_sharded(read_psi_G, idx_np: np.ndarray, nk: int, shape, mesh,
                                 capture: dict[int, np.ndarray] | None = None):
    """Pull ``psi(G)`` for ``idx_np`` sharded along plane-wave axis ``ng`` across all devices of ``mesh``."""
    nb, ns, ng = (int(a) for a in shape)
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    ng_pad = -(-ng // n_dev) * n_dev
    ng_loc = ng_pad // n_dev
    sds_loc = jax.ShapeDtypeStruct((nb, ns, ng_loc), jnp.complex128)
    zero_loc = np.zeros((nb, ns, ng_loc), dtype=np.complex128)
    local_cache: dict[int, np.ndarray] = capture if capture is not None else {}

    slice_fn = getattr(read_psi_G, "read_slice", None)
    if slice_fn is not None and capture is None:
        def fetch_slice(k, r):
            ki, ri = int(k), int(r)
            g0 = ri * ng_loc
            g1 = g0 + ng_loc
            if ki >= nk or g0 >= ng:
                return zero_loc
            sub = np.asarray(slice_fn(ki, g0, min(g1, ng)), dtype=np.complex128)
            if sub.shape[2] == ng_loc:
                return np.ascontiguousarray(sub)
            out_s = np.zeros((nb, ns, ng_loc), dtype=np.complex128)
            out_s[:, :, :sub.shape[2]] = sub
            return out_s
    else:
        def fetch_slice(k, r):
            ki, ri = int(k), int(r)
            g0 = ri * ng_loc
            g1 = g0 + ng_loc
            if ki >= nk or g0 >= ng:
                return zero_loc
            arr = local_cache.get(ki)
            if arr is None:
                arr = np.asarray(read_psi_G(ki), dtype=np.complex128)
                local_cache[ki] = arr
            if g1 <= ng:
                return np.ascontiguousarray(arr[:, :, g0:g1])
            out_s = np.zeros((nb, ns, ng_loc), dtype=np.complex128)
            out_s[:, :, :ng - g0] = arr[:, :, g0:ng]
            return out_s

    idx_d = device_put_process_local(np.asarray(idx_np, dtype=np.int32), NamedSharding(mesh, PartitionSpec()))
    out_spec = PartitionSpec(None, None, None, axes)

    def _load_body(ks_rep):
        r_idx, _ = _rank_index_and_size(axes)
        return lax.map(lambda k: io_callback(fetch_slice, sds_loc, k, r_idx, ordered=False), ks_rep)

    out = jax.jit(shard_map(
        _load_body, mesh=mesh, in_specs=(PartitionSpec(),), out_specs=out_spec, check_vma=False))(idx_d)
    if capture is None:
        local_cache.clear()
    return out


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
    preset = getattr(fn, "psi_shape", None)
    if preset is not None:
        shape = tuple(int(a) for a in preset)
        _PSI_SHAPE_CACHE.clear()
        _PSI_SHAPE_CACHE[key] = (fn, shape)
        return shape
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


_STASH_RESHARD_CACHE: dict = {}


def _reshard_stash_to_local_host(stash: dict, h0: int, h1: int, mesh, target_kind: str):
    """Redistribute a band-sharded ``sampling_metric`` host stash into process-local ``k`` or ``ng`` host slices.

    Eliminates redundant WFN re-reads between ``_resolve_weight`` and ``prepare_refine_context`` while
    keeping peak host RAM strictly ``O(WFN / P)`` on multi-process runs.
    """
    n_parents = int(len(stash["parents"]))
    ns = int(stash["nspinor"])
    ng = int(stash["ngkmax"])
    nb_hull = int(h1) - int(h0)
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    band_sh = NamedSharding(mesh, PartitionSpec(None, axes, None, None))
    chunks = stash["chunks"]
    shards_map = stash["shards"]

    if target_kind == "full":
        out = np.zeros((n_parents, nb_hull, ns, ng), dtype=np.complex128)
        for c0, c1, lo, hi, b_sl, _ in chunks:
            b_clip0 = max(lo, int(h0))
            b_clip1 = min(hi, int(h1))
            if b_clip1 <= b_clip0:
                shards_map.pop((c0, lo), None)
                continue
            local_parts = shards_map.pop((c0, lo))
            for arr, (bs, be) in zip(local_parts, b_sl):
                g_lo = lo + bs
                g_hi = min(lo + be, hi)
                ov0 = max(g_lo, b_clip0)
                ov1 = min(g_hi, b_clip1)
                if ov1 > ov0:
                    out[c0:c1, ov0 - h0:ov1 - h0] = arr[:, ov0 - g_lo:ov1 - g_lo]
        return out

    if target_kind == "ng":
        ng_pad = -(-ng // n_dev) * n_dev
        ng_loc = ng_pad // n_dev
        target_sh = NamedSharding(mesh, PartitionSpec(None, None, None, axes))
        local_ords = sorted(i for i, d in enumerate(mesh.devices.flat) if d.process_index == jax.process_index())
        g_lo = local_ords[0] * ng_loc
        g_hi = min(ng, (local_ords[-1] + 1) * ng_loc)
        out = np.zeros((n_parents, nb_hull, ns, max(0, g_hi - g_lo)), dtype=np.complex128)
        gpad = ng_pad - ng
        rkey = ("ng", mesh, gpad)
        reshard_fn = _STASH_RESHARD_CACHE.get(rkey)
        if reshard_fn is None:
            _STASH_RESHARD_CACHE.clear()
            reshard_fn = jax.jit(
                lambda x: x if gpad == 0 else jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, gpad))),
                out_shardings=target_sh)
            _STASH_RESHARD_CACHE[rkey] = reshard_fn
        for c0, c1, lo, hi, _, _ in chunks:
            b_clip0 = max(lo, int(h0))
            b_clip1 = min(hi, int(h1))
            local_parts = shards_map.pop((c0, lo))
            if b_clip1 <= b_clip0:
                continue
            loc_cat = local_parts[0] if len(local_parts) == 1 else np.concatenate(local_parts, axis=1)
            arr_b = jax.make_array_from_process_local_data(band_sh, loc_cat)
            arr_g = reshard_fn(arr_b)
            arr_b.delete()
            for sh in arr_g.addressable_shards:
                s_idx = sh.index[3]
                s0 = 0 if s_idx.start is None else int(s_idx.start)
                s1 = min(ng, ng_pad if s_idx.stop is None else int(s_idx.stop))
                if s1 > s0:
                    host_sh = np.asarray(sh.data)
                    out[c0:c1, b_clip0 - h0:b_clip1 - h0, :, s0 - g_lo:s1 - g_lo] = (
                        host_sh[:, b_clip0 - lo:b_clip1 - lo, :, :s1 - s0])
            arr_g.delete()
        return out, g_lo, g_hi

    # target_kind == "k": redistribute chunk-by-chunk into process-local k dictionary
    nk_pad = -(-n_parents // n_dev) * n_dev
    nk_loc = nk_pad // n_dev
    local_ords = sorted(i for i, d in enumerate(mesh.devices.flat) if d.process_index == jax.process_index())
    local_ks = sorted({k for oi in local_ords for k in range(oi * nk_loc, min(n_parents, (oi + 1) * nk_loc))})
    k_cache = {ki: np.zeros((nb_hull, ns, ng), dtype=np.complex128) for ki in local_ks}
    target_sh = NamedSharding(mesh, PartitionSpec(None, None, None, None))
    rkey = ("k_rep", mesh)
    reshard_fn = _STASH_RESHARD_CACHE.get(rkey)
    if reshard_fn is None:
        _STASH_RESHARD_CACHE.clear()
        reshard_fn = jax.jit(lambda x: x, out_shardings=target_sh)
        _STASH_RESHARD_CACHE[rkey] = reshard_fn
    for c0, c1, lo, hi, _, _ in chunks:
        b_clip0 = max(lo, int(h0))
        b_clip1 = min(hi, int(h1))
        local_parts = shards_map.pop((c0, lo))
        if b_clip1 <= b_clip0:
            continue
        loc_cat = local_parts[0] if len(local_parts) == 1 else np.concatenate(local_parts, axis=1)
        arr_b = jax.make_array_from_process_local_data(band_sh, loc_cat)
        arr_r = reshard_fn(arr_b)
        arr_b.delete()
        if any(c0 <= ki < c1 for ki in local_ks):
            host_chunk = np.asarray(arr_r.addressable_data(0))
            for ki in local_ks:
                if c0 <= ki < c1:
                    k_cache[ki][b_clip0 - h0:b_clip1 - h0] = host_chunk[ki - c0, b_clip0 - lo:b_clip1 - lo]
        arr_r.delete()
    return k_cache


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


def _nufft_pack_full(problem: RefineProblem, mesh, mode: str, nk_pad: int, g_bounds, nufft_w: int, nufft_sigma: float,
                     *, budget: int | None = None, nufft_band_chunk="auto"):
    """1-slot ES NUFFT pack for full-BZ Step 1: 5D precomputed ``U_psi`` when it fits HBM, else 4D streaming pack."""
    bud = _rank_hbm_budget_bytes(mesh) if budget is None else int(budget)
    nk = len(problem.live)
    nb, ns, _ = _psi_shape_cached(problem)
    n_dev = int(mesh.devices.size)
    precomp_ok = (nufft_band_chunk == "auto") and _nufft_precomp_fits(
        nk, nb, ns, g_bounds, n_dev, mode, bud, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
    if not precomp_ok:
        return (_resident(problem, mesh)[0] if mode == "q" else _resident_k_sharded(problem, mesh, nk_pad)[0])
    key = (id(problem.read_psi_G), mesh, mode, int(nk_pad), int(nufft_w), float(nufft_sigma))
    hit = _NUFFT_FULL.get(key)
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1]
    _NUFFT_FULL.clear()
    if mode != "q":
        # k-sharded grids: each process builds the grids of its own k only, on its device (no host copy)
        axes_k = tuple(mesh.axis_names)
        sh_k = NamedSharding(mesh, PartitionSpec(axes_k))
        grid = tuple(int(v) for v in _en.oversampled_grid(g_bounds, w=nufft_w, sigma=nufft_sigma))
        miller_np = np.asarray(problem.miller, dtype=np.int32)
        live_np = np.asarray(problem.live, dtype=bool)
        beta_k = _en.default_beta(nufft_w, nufft_sigma)
        shape_u = (int(nk_pad),) + grid + (nb * ns,)
        shards = []
        for dev, idx in sh_k.addressable_devices_indices_map(shape_u).items():
            k_sl = idx[0]
            k0 = 0 if k_sl.start is None else int(k_sl.start)
            k1 = int(nk_pad) if k_sl.stop is None else int(k_sl.stop)
            parts = []
            for k in range(k0, k1):
                if k >= nk:
                    # a padding k takes the same build on zero coefficients: every process then compiles and
                    # runs the same sequence of programs (the cross-rank compile check requires it)
                    c_k = np.zeros((nb * ns, miller_np.shape[1]), dtype=np.complex128)
                    g_k = np.zeros((miller_np.shape[1], 3), dtype=np.int32)
                else:
                    c_k = np.asarray(problem.read_psi_G(k), dtype=np.complex128)
                    c_k = np.where(live_np[k][None, None, :], c_k, 0.0).reshape(nb * ns, -1)
                    g_k = np.where(live_np[k][:, None], miller_np[k], 0)
                parts.append(_en.prepare_sparse(c_k, g_k, g_bounds, w=nufft_w, sigma=nufft_sigma, beta=beta_k))
            piece = parts[0][None] if len(parts) == 1 else jnp.stack(parts)
            del parts
            shards.append(jax.device_put(piece, dev))
            del piece
        u_dev = jax.make_array_from_single_device_arrays(shape_u, sh_k, shards)
        del shards
        kpad_k = int(nk_pad) - nk
        rest = tuple(device_put_process_local(np.ascontiguousarray(_pad0_np(a, kpad_k)), sh_k)
                     for a in (np.zeros((nk, 1, 3), np.int32), np.ones((nk, 1), bool),
                               np.asarray(problem.kpts, np.float64)))
        pack = (u_dev,) + rest
        _NUFFT_FULL[key] = (problem.read_psi_G, pack)
        return pack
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
    if problem.ibz_table is not None:
        return problem.ibz_table
    if problem.sym_group is None:
        return None
    trs_flag = bool(problem.trs_allowed)
    key = (id(problem.read_psi_G), tuple(problem.left), tuple(problem.right), int(problem.n_occ), float(tol), trs_flag)
    hit = _IBZ_TBL_CACHE.get(key)
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1]
    _IBZ_TBL_CACHE.clear()
    tbl = build_ibz_k_table(problem, time_reversal=trs_flag, tol=tol)
    _IBZ_TBL_CACHE[key] = (problem.read_psi_G, tbl)
    return tbl


def _ibz_psi_resident(problem: RefineProblem, tbl: IBZKTable, mesh, g_bounds,
                      use_nufft: bool, nufft_w: int, nufft_sigma: float, *,
                      shard_ng: bool = False, ibz_tol: float = 1e-10,
                      budget: int | None = None, nufft_band_chunk="auto"):
    """1-slot IBZ parent wavefunctions (replicated, ``ng``-sharded, 5D NUFFT, or 4D streaming NUFFT) + IBZ metadata."""
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    shape = _psi_shape_cached(problem)
    nb, ns, ng = (int(a) for a in shape)
    bud = _rank_hbm_budget_bytes(mesh) if budget is None else int(budget)
    precomp_nufft = bool(
        use_nufft and (nufft_band_chunk == "auto")
        and _nufft_precomp_fits(tbl.nk_ibz, nb, ns, g_bounds, n_dev, "q", bud, nufft_w=nufft_w, nufft_sigma=nufft_sigma))
    do_ng = bool(shard_ng and n_dev > 1 and (not use_nufft) and ng >= 4 * n_dev)
    key = (id(problem.read_psi_G), mesh, precomp_nufft, int(nufft_w), float(nufft_sigma), do_ng)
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
    need_stab = (tbl.parent_stab is None and tbl.k_perm_grp is not None
                 and (not use_nufft) and (getattr(problem.read_psi_G, "read_slice", None) is None))
    c_capture: dict[int, np.ndarray] | None = {} if need_stab else None
    if precomp_nufft:
        c_p = (np.asarray(psi_rep.addressable_data(0))[p_idx] if psi_rep is not None
               else np.stack([np.asarray(problem.read_psi_G(int(ik)), dtype=np.complex128) for ik in p_idx], axis=0))
        u_p = _prepare_psi_nufft_grids(c_p, miller_p, live_p, g_bounds, w=nufft_w, sigma=nufft_sigma)
        psi_ibz = tuple(device_put_process_local(a, rep) for a in (
            u_p, np.zeros((tbl.nk_ibz, 1, 3), np.int32), np.ones((tbl.nk_ibz, 1), bool), kpts_p))
    elif do_ng:
        ng_pad = -(-ng // n_dev) * n_dev
        gpad = ng_pad - ng
        sh_psi = NamedSharding(mesh, PartitionSpec(None, None, None, axes))
        sh_mil = NamedSharding(mesh, PartitionSpec(None, axes, None))
        sh_liv = NamedSharding(mesh, PartitionSpec(None, axes))
        if psi_rep is not None:
            if need_stab:
                host_rep = np.asarray(psi_rep.addressable_data(0))
                for ik in p_idx:
                    c_capture[int(ik)] = host_rep[int(ik)]
            p_idx_d = device_put_process_local(p_idx, rep)
            if gpad > 0:
                psi_p = jax.jit(
                    lambda a, i: jnp.pad(a[i], ((0, 0), (0, 0), (0, 0), (0, gpad))),
                    out_shardings=sh_psi)(psi_rep, p_idx_d)
            else:
                psi_p = jax.jit(lambda a, i: a[i], out_shardings=sh_psi)(psi_rep, p_idx_d)
        else:
            psi_p = _load_psi_indices_ng_sharded(
                problem.read_psi_G, p_idx, len(problem.live), shape, mesh, capture=c_capture)
        if gpad > 0:
            miller_p = np.ascontiguousarray(np.pad(miller_p, ((0, 0), (0, gpad), (0, 0))))
            live_p = np.ascontiguousarray(np.pad(live_p, ((0, 0), (0, gpad)), constant_values=False))
        psi_ibz = (
            psi_p,
            device_put_process_local(miller_p, sh_mil),
            device_put_process_local(live_p, sh_liv),
            device_put_process_local(kpts_p, rep),
        )
    else:
        if psi_rep is not None:
            if need_stab:
                host_rep = np.asarray(psi_rep.addressable_data(0))
                for ik in p_idx:
                    c_capture[int(ik)] = host_rep[int(ik)]
            psi_p = jax.jit(lambda a, i: a[i], out_shardings=rep)(psi_rep, device_put_process_local(p_idx, rep))
        else:
            psi_p = _load_psi_indices(
                problem.read_psi_G, p_idx, len(problem.live), shape, mesh, PartitionSpec(), capture=c_capture)
        psi_ibz = (psi_p,) + tuple(device_put_process_local(a, rep) for a in (miller_p, live_p, kpts_p))
    if c_capture is not None:
        _ensure_parent_stab(problem, tbl, c_capture, tol=ibz_tol)
        c_capture.clear()
    meta_dev = tuple(
        device_put_process_local(a, rep)
        for a in (tbl.k_to_ibz, tbl.R_k, tbl.tau_k, tbl.k_parent_vec, tbl.is_trs, tbl.D_spin))
    _IBZ_PSI_CACHE[key] = (problem.read_psi_G, psi_ibz, meta_dev)
    return psi_ibz, meta_dev


def _ibz_c_rotated(problem: RefineProblem, tbl: IBZKTable, c_kf_d, kq_d, mesh):
    """1-slot gauge-rotated sharded probe couplings ``c_rot`` for IBZ mode (zero-copy when ``u_blocks`` all None)."""
    if all(b is None for b in tbl.u_blocks):
        return c_kf_d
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


def _ibz_perms_and_uniq_dev(tbl: IBZKTable, u_np: np.ndarray, mesh, m_pad: int | None = None):
    """Return cached device ``((perm_k, inv_perm_k), (perm_u, inv_perm_u, gq_ok))`` if closed, else ``None``."""
    m = int(u_np.shape[0])
    m_p = m if m_pad is None else int(m_pad)
    key = (id(tbl), mesh, m_p)
    hit = _IBZ_PERM_CACHE.get(key)
    prev_perm = hit[1] if (hit is not None and hit[0] is tbl) else None
    perm_u, ok = match_point_permutations(u_np, tbl.R_uniq, tbl.tau_uniq, cached_perm=prev_perm)
    if ok:
        if prev_perm is perm_u and hit is not None:
            return hit[2], hit[3]
        _IBZ_PERM_CACHE.clear()
        rep = NamedSharding(mesh, PartitionSpec())
        if m_p > m:
            tail_u = np.broadcast_to(np.arange(m, m_p, dtype=np.int32), (len(tbl.R_uniq), m_p - m))
            perm_u_p = np.ascontiguousarray(np.concatenate([perm_u, tail_u], axis=1))
        else:
            perm_u_p = np.ascontiguousarray(perm_u)
        inv_perm_u_p = np.ascontiguousarray(np.argsort(perm_u_p, axis=1).astype(np.int32))
        perm_k = np.ascontiguousarray(perm_u_p[tbl.k_to_uniq])
        inv_perm_k = np.ascontiguousarray(inv_perm_u_p[tbl.k_to_uniq])
        dev_pair = (device_put_process_local(perm_k, rep), device_put_process_local(inv_perm_k, rep))
        dev_uniq = (device_put_process_local(perm_u_p, rep), device_put_process_local(inv_perm_u_p, rep), True, perm_u)
        _IBZ_PERM_CACHE[key] = (tbl, perm_u, dev_pair, dev_uniq)
        return dev_pair, dev_uniq

    # Fallback: u_np may be closed under k_to_uniq ops even if not under every extra stabilizer op in R_uniq
    used_ops, inv_map = np.unique(tbl.k_to_uniq, return_inverse=True)
    if len(used_ops) < len(tbl.R_uniq):
        perm_sub, ok_sub = match_point_permutations(u_np, tbl.R_uniq[used_ops], tbl.tau_uniq[used_ops])
        if ok_sub:
            rep = NamedSharding(mesh, PartitionSpec())
            perm_k = perm_sub[inv_map]
            inv_perm_k = np.argsort(perm_k, axis=1).astype(np.int32)
            if m_p > m:
                tail = np.broadcast_to(np.arange(m, m_p, dtype=np.int32), (tbl.nk, m_p - m))
                perm_k = np.ascontiguousarray(np.concatenate([perm_k, tail], axis=1))
                inv_perm_k = np.ascontiguousarray(np.concatenate([inv_perm_k, tail], axis=1))
            dev_pair = (device_put_process_local(perm_k, rep), device_put_process_local(inv_perm_k, rep))
            return dev_pair, (None, None, False, None)
    return None


def _ibz_dc_tables_dev(tbl: IBZKTable, perm_u_np: np.ndarray | None, m_logical: int, m_pad: int, mesh):
    """1-slot cached device double-coset bucket tables ``(bkt_p_ids, inv_p_order, dc_dev_buckets, r_u, t_u)``."""
    if perm_u_np is None or tbl.parent_stab is None:
        return None
    key = (id(tbl), mesh, int(m_logical), int(m_pad), id(perm_u_np))
    hit = _IBZ_DC_CACHE.get(key)
    if hit is not None and hit[0][0] is tbl and hit[0][1] is perm_u_np:
        return hit[1]
    _IBZ_DC_CACHE.clear()
    built = _build_dc_plan(tbl, perm_u_np, m_logical, m_pad)
    if built is None:
        _IBZ_DC_CACHE[key] = ((tbl, perm_u_np), None)
        return None
    bkt_p_ids, inv_p_order, host_buckets = built
    rep = NamedSharding(mesh, PartitionSpec())
    dc_dev = tuple(
        tuple(device_put_process_local(np.ascontiguousarray(a), rep) for a in bkt)
        for bkt in host_buckets
    )
    entry = (
        bkt_p_ids, inv_p_order, dc_dev,
        device_put_process_local(np.ascontiguousarray(tbl.R_uniq), rep),
        device_put_process_local(np.ascontiguousarray(tbl.tau_uniq), rep),
    )
    _IBZ_DC_CACHE[key] = ((tbl, perm_u_np), entry)
    return entry


def _ibz_perms_dev(tbl: IBZKTable, u_np: np.ndarray, mesh, m_pad: int | None = None):
    """Return cached device ``(perm_k, inv_perm_k)`` if ``u_np`` is orbit-closed under ``tbl`` ops, else ``None``."""
    res = _ibz_perms_and_uniq_dev(tbl, u_np, mesh, m_pad=m_pad)
    return None if res is None else res[0]


def _ibz_gq_tables_dev(problem: RefineProblem, tbl: IBZKTable, mesh):
    """1-slot cached device ``(gq_q_sh, R_uniq_d, tau_uniq_d, is_id_k_d)`` for exact ``G_q``-orbit folding."""
    refs = (tbl, problem.kq, problem.kpts)
    key = tuple(id(r) for r in refs) + (mesh,)
    hit = _IBZ_GQ_CACHE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], refs)):
        return hit[1]
    _IBZ_GQ_CACHE.clear()
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    kq = np.asarray(problem.kq, dtype=np.int32)
    n_q = kq.shape[0]
    sel = np.concatenate([np.arange(n_q), np.zeros((-n_q) % n_dev, np.int64)])
    raw = _build_gq_tables(tbl, np.asarray(problem.kpts, dtype=np.float64), kq[sel])
    if raw is None:
        _IBZ_GQ_CACHE[key] = (refs, None)
        return None
    by_q = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    gq_q_sh = tuple(device_put_process_local(np.ascontiguousarray(a), by_q) for a in raw)
    entry = (
        gq_q_sh,
        device_put_process_local(np.ascontiguousarray(tbl.R_uniq), rep),
        device_put_process_local(np.ascontiguousarray(tbl.tau_uniq), rep),
        device_put_process_local(np.ascontiguousarray(_is_id_k_mask(tbl)), rep),
    )
    _IBZ_GQ_CACHE[key] = (refs, entry)
    return entry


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
                    m_logical=None, budget: int = 1 << 34,
                    shard_ng: bool = False, gq_pack=None,
                    dc_pack=None, dc_static=None,
                    ub_pack=None, ub_static=None,
                    kc_pack=None, kc_static=None,
                    nufft_sigma: float = 2.0, nufft_band_chunk="auto"):
    """Unified mesh-sharded objective & gradient body for full-BZ (q/k sharded) and IBZ modes."""
    u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
    m = rows.shape[0]
    bud = int(budget)
    use_ub = ub_pack is not None
    use_kc = kc_pack is not None
    if use_ub:
        u_b_loc, q_vecs_ub, norm_v, norm_x = ub_pack
    else:
        u_b_loc = q_vecs_ub = None
        norm_v, norm_x = _norms_ordered(c_kf, w, plan.no, c_axes)
    wv = -0.5 / norm_v
    wx = (-0.5 / norm_x) if plan.no > 0 else jnp.zeros_like(wv)

    l_wrap_u = None
    perm_u = None
    if gq_pack is not None:
        gq_q, perm_u, inv_perm_u, r_uniq, tau_uniq, is_id_k = gq_pack
        l_wrap_u = _l_wrap_uniq(u, r_uniq, tau_uniq, perm_u)
    elif use_kc and kc_static[3]:
        perm_u = kc_pack[2]
        r_uniq_kc, tau_uniq_kc = kc_pack[1][9], kc_pack[1][10]
        l_wrap_u = _l_wrap_uniq(u, r_uniq_kc, tau_uniq_kc, perm_u)
    elif dc_pack is not None:
        _, perm_u_dc, r_uniq_dc, tau_uniq_dc = dc_pack
        perm_u = perm_u_dc
        l_wrap_u = _l_wrap_uniq(u, r_uniq_dc, tau_uniq_dc, perm_u_dc)

    stream_nufft = bool(use_nufft and psi_pack[0].ndim == 4)
    stream_w, stream_sigma = _nufft_stream_params(nufft_w, nufft_sigma)
    stream_beta = _en.default_beta(stream_w, stream_sigma)
    b_chunk = (_nufft_band_chunk_size(nb, ns, g_bounds, stream_w, stream_sigma, bud, requested=nufft_band_chunk)
               if stream_nufft else 0)
    nk_loc = int(psi_pack[0].shape[0])
    fuse_nufft_gram = bool(
        stream_nufft and use_ub and (not stream_k)
        and (nk_loc * int(nb) * int(ns) * int(m) * 16 > int(0.15 * bud)))

    if fuse_nufft_gram:
        g_loc, nufft_weights, ek = _eval_gram_nufft_chunked(
            psi_pack, u, plan, g_bounds, nb, ns, stream_w, stream_sigma, stream_beta, chunk_bytes, b_chunk,
            m_logical=m_logical)
        x_loc = tables = u_psi = dc_pull = None
    elif dc_pack is not None and dc_static is not None and (not use_nufft):
        dc_buckets = dc_pack[0]
        bkt_p_ids, inv_p_order = dc_static
        x_loc, tables, ek = _eval_psi_dc(
            psi_pack, rows, lattice, u, g_bounds, l_wrap_u, dc_buckets, bkt_p_ids, inv_p_order,
            m_logical, shard_ng, c_axes)
        u_psi = nufft_weights = None
        dc_pull = (dc_buckets, bkt_p_ids, l_wrap_u) if orbit_grad else None
    else:
        if stream_nufft:
            x_loc, nufft_weights, ek = _eval_psi_nufft_chunked(
                psi_pack, u, g_bounds, nb, ns, stream_w, stream_sigma, stream_beta, chunk_bytes, b_chunk)
            tables = u_psi = None
        else:
            x_loc, tables, ek, u_psi, nufft_weights = _eval_psi(
                psi_pack, rows, lattice, u, g_bounds, use_nufft, nb, ns, nufft_w, nufft_beta, chunk_bytes, budget=bud)
        if shard_ng and c_axes:
            x_loc = ordered_psum(x_loc, c_axes)
        if m_logical is not None:
            valid = jnp.arange(m, dtype=jnp.int32) < m_logical
            x_loc = jnp.where(valid[None, None, None, :], x_loc, 0.0)
        dc_pull = None

    if not fuse_nufft_gram:
        if stream_k:
            g_loc = None
        else:
            g_blk = (1 if (ns * m >= 2048)
                     else max(1, min(nk_loc, int(0.12 * bud) // max(1, (1 + plan.n_u) * (ns * m) ** 2 * 16))))
            shard_gram = False
            if ibz_meta is not None and c_axes:
                n_dev_c = math.prod(int(lax.axis_size(ax)) for ax in c_axes)
                shard_gram = (int(nb) * (1.0 - 1.0 / max(n_dev_c, 1))) > (800.0 * max(int(plan.n_u), 1))
            if shard_gram:
                r_idx, n_dev_c = _rank_index_and_size(c_axes)
                g_partial = _vmap_or_scan_tiles(
                    lambda x_k: _to_canon_gram(_gram_windows_stack_sharded(x_k, plan, r_idx, n_dev_c), ns, m),
                    x_loc, nk_loc, g_blk)
                g_loc = ordered_psum(g_partial, c_axes)
            else:
                g_loc = _vmap_or_scan_tiles(
                    lambda x_k: _to_canon_gram(_gram_windows_stack(x_k, plan), ns, m), x_loc, nk_loc, g_blk)

    gq_q = gq_shared = ibz_short = phase_k = None
    if ibz_meta is not None:
        k_to_ibz, R_k, tau_k, k_parent_vec, is_trs_k, d_spin_k = ibz_meta
        nk_full = k_to_ibz.shape[0]
        phase_k = _ibz_phases(u, R_k, tau_k, k_parent_vec, is_trs_k, perm_k)
        ibz_full = (k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k)
        ibz_short = (k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k)
        if gq_pack is not None:
            gq_q, perm_u_g, inv_perm_u, _, _, is_id_k = gq_pack
            gq_shared = (perm_u_g, inv_perm_u, l_wrap_u, is_id_k)
        if hoist_x and (not use_ub):
            x_blk = min(nk_full, max(1, min(16, int(0.08 * bud) // max(1, 2 * nb * ns * m * 16))))
            x_full = _vmap_or_scan_tiles(
                lambda a: _unfold_x_one(x_loc[a[0]], a[1], a[2], a[3], a[4]), ibz_short, nk_full, x_blk)
        else:
            x_full = None
        if hoist_grams and (not stream_k) and (gq_pack is None) and (not use_kc):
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
            x_src = None if (use_ub and (not stream_k)) else lax.all_gather(x_loc, c_axes, axis=0, tiled=True)[:nk]
            g_src = None if stream_k else lax.all_gather(g_loc, c_axes, axis=0, tiled=True)[:nk]
        else:
            x_src, g_src = x_loc, g_loc

    pre_g = (_kconv_mode1_forward(g_loc if ibz_meta is not None else g_src, plan, ns, m, perm_u, l_wrap_u,
                                  kc_pack[:2], kc_static)
             if use_kc else None)
    use_lr_reynolds = bool(use_kc and kc_static[4])

    if use_ub:
        ub_mode, ub_w, _, ub_beta, ub_npr = ub_static
        ub_weights = _en.prepare_eval_weights(u, u_b_loc.shape[1:4], w=ub_w, beta=ub_beta, need_grad=True)
        eq_ub = jnp.exp((2j * jnp.pi) * (q_vecs_ub @ u.T))
        valid_m = (jnp.arange(m, dtype=jnp.int32) < m_logical) if m_logical is not None else None
        nq_loc = int(w.shape[0])
        g_dt = g_loc.dtype if g_loc is not None else x_loc.dtype
        use_gq_ub = (gq_q is not None) and (not use_kc)

        def _ub_q_step(gb_acc, a):
            if use_kc:
                ub_q, qv_q, eq_q, w_q, g_q, gd_q = a
            elif use_gq_ub:
                ub_q, qv_q, eq_q, w_q, kq_r, gq_row = a
                g_q, gd_q = _q_gram_only(
                    x_src, g_src, kq_r, plan, ns, m, g_dt, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g,
                    budget=bud, gq_row=gq_row, x_loc=x_loc, g_loc=g_loc, ibz_short=ibz_short, gq_shared=gq_shared)
            else:
                ub_q, qv_q, eq_q, w_q, kq_r = a
                g_q, gd_q = _q_gram_only(
                    x_src, g_src, kq_r, plan, ns, m, g_dt, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g,
                    budget=bud)
            y_q = _en.eval_bloch_nufft(
                ub_q, qv_q, u, scale=1.0, w=ub_w, beta=ub_beta, chunk_bytes=chunk_bytes,
                weights=ub_weights, ek=eq_q)
            if valid_m is not None:
                y_q = jnp.where(valid_m[None, :], y_q, 0.0)
            if ub_mode == 0:
                bm_q = y_q.T
                bdm_q = jnp.zeros_like(bm_q)
            elif ub_mode == 1:
                bm_q = y_q.T
                bdm_q = bm_q
            else:
                bm_q = y_q[:ub_npr].T
                bdm_q = y_q[ub_npr:].T
            if use_lr_reynolds:
                cv_q, cx_q, a_q, u_q, qtr_q, bb_q, bdb_q = _solve_adjoint(
                    g_q, gd_q, bm_q, bdm_q, w_q * wv, w_q * wx, ridge_rel, m_logical=m_logical, return_factors=True)
                q_out = (a_q, u_q, qtr_q)
            else:
                cv_q, cx_q, q_q, qd_q, bb_q, bdb_q = _solve_adjoint(
                    g_q, gd_q, bm_q, bdm_q, w_q * wv, w_q * wx, ridge_rel, m_logical=m_logical)
                q_out = jnp.stack([q_q, qd_q], axis=0)
            if ub_mode == 0:
                bar_ch = bb_q.T
            elif ub_mode == 1:
                bar_ch = (bb_q + bdb_q).T
            else:
                bar_ch = jnp.concatenate([bb_q.T, bdb_q.T], axis=0)
            gb_q = _en.pull_bloch_nufft(
                ub_q, qv_q, u, bar_ch, x_val=y_q, scale=1.0, w=ub_w, beta=ub_beta, chunk_bytes=chunk_bytes,
                weights=ub_weights, ek=eq_q)
            return gb_acc + gb_q, (w_q * cv_q, w_q * cx_q, q_out)

        if use_kc:
            ub_in = (u_b_loc, q_vecs_ub, eq_ub, w, pre_g[0], pre_g[1])
        elif use_gq_ub:
            ub_in = (u_b_loc, q_vecs_ub, eq_ub, w, kq, gq_q)
        else:
            ub_in = (u_b_loc, q_vecs_ub, eq_ub, w, kq)
        z_gb = jnp.zeros((m, 3), jnp.float64)
        if nq_loc == 1:
            grad_b, (cv0, cx0, q0) = _ub_q_step(z_gb, jax.tree_util.tree_map(lambda a: a[0], ub_in))
            cv, cx = cv0[None], cx0[None]
            qqd_loc = jax.tree_util.tree_map(lambda a: a[None], q0)
        else:
            grad_b, (cv, cx, qqd_loc) = lax.scan(_ub_q_step, z_gb, ub_in)
        xb_pull = None
        qqd_use = (lax.all_gather(qqd_loc, c_axes, axis=0, tiled=True)
                   if (shard_k and c_axes and (not use_kc)) else qqd_loc)
    else:
        grad_b = None
        xb, (cv, cx, qqd_loc) = _fast_q_loop(
            x_src, g_src, kq, c_kf, w, wv, wx, plan, ridge_rel, stream_k=stream_k,
            ibz_x=ibz_x, ibz_g=ibz_g, m_logical=m_logical, budget=bud,
            gq_q=gq_q, x_loc=x_loc, g_loc=g_loc, ibz_short=ibz_short, gq_shared=gq_shared,
            pre_g=pre_g, return_factors=use_lr_reynolds)
        if shard_k and c_axes:
            qqd_use = qqd_loc if use_kc else lax.all_gather(qqd_loc, c_axes, axis=0, tiled=True)
            xb_pad = xb if nk_pad == nk else jnp.pad(xb, ((0, nk_pad - nk), (0, 0), (0, 0), (0, 0)))
            xb_pull = ordered_psum_scatter(xb_pad, c_axes, scatter_dimension=0, tiled=True)
        else:
            qqd_use, xb_pull = qqd_loc, xb

    if use_kc:
        bg_tot = _kconv_mode7_backward(
            g_loc if ibz_meta is not None else g_src, plan, ns, m, qqd_use, w, wx,
            perm_u, l_wrap_u, perm_k, phase_k, kc_pack[:2], kc_static, m_logical=m_logical)
        need_ng_sync = bool(shard_ng and c_axes)
        z_grad = jnp.zeros((m, 3), jnp.float64)
        use_nufft_5d = u_psi is not None
        use_nufft_any = use_nufft_5d or stream_nufft
        ng_l = 0 if use_nufft_5d else int(psi_pack[0].shape[3])
        pull_bytes = (2 * ng_l * m + nb * ns * m) * 16 + (ns * m) ** 2 * 16
        pull_saturates = (nb * ns * m >= 512 * 512) or (nb * ns * ng_l * m >= 10**10)

        def _pull_kc_one(idx, bar_x):
            if use_nufft_5d:
                return _en.pull_bloch_nufft(
                    u_psi[idx], psi_pack[3][idx], u,
                    bar_x.reshape(nb * ns, m), x_val=x_loc[idx].reshape(nb * ns, m),
                    scale=1.0, w=nufft_w, beta=nufft_beta, chunk_bytes=chunk_bytes,
                    weights=nufft_weights, ek=ek[idx])
            if stream_nufft:
                return _pull_psi_nufft_chunked_one(
                    psi_pack[0][idx], psi_pack[1][idx], psi_pack[2][idx], psi_pack[3][idx],
                    u, bar_x, x_loc[idx], g_bounds, stream_w, stream_sigma, stream_beta,
                    chunk_bytes, nufft_weights, ek[idx], b_chunk)
            psi_k, miller_k, live_k, kvec = psi_pack[0][idx], psi_pack[1][idx], psi_pack[2][idx], psi_pack[3][idx]
            ph = _phases_from_tables(miller_k, live_k, ek[idx], tables, g_bounds)
            return _pull_psi_one(psi_k, miller_k, kvec, ph, bar_x)

        if ibz_meta is not None:
            k_to_ibz, _, _, _, _, _ = ibz_meta
            nk_full = int(k_to_ibz.shape[0])
            p_range = jnp.arange(nk_loc, dtype=jnp.int32)
            if fuse_nufft_gram:
                grad_g, _ = lax.scan(
                    lambda g, p: (g + _pull_gram_nufft_chunked_one(
                        psi_pack[0][p], psi_pack[1][p], psi_pack[2][p], psi_pack[3][p],
                        u, bg_tot[p], plan, g_bounds, stream_w, stream_sigma, stream_beta,
                        chunk_bytes, nufft_weights, ek[p], b_chunk, m_logical=m_logical), None),
                    z_grad, p_range)
            else:
                if xb_pull is not None:
                    x_bytes = nb * ns * m * 16
                    xb_blk = min(nk_full, max(1, min(16, int(0.08 * bud) // max(1, 2 * x_bytes))))
                    k_range = jnp.arange(nk_full, dtype=jnp.int32)
                    _, _, _, _, _, d_spin_k = ibz_meta
                    is_trs_k = ibz_meta[4]

                    def _fold_xb_kc(bx_acc, ch):
                        ik_t, p_t = ch
                        bx_t = jax.vmap(
                            lambda ik: _fold_x_bar_one(xb_pull[ik], inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik])
                        )(ik_t)
                        return bx_acc + jax.ops.segment_sum(bx_t, p_t, num_segments=nk_loc)

                    bx_tot = _scan_tiles_reduce(_fold_xb_kc, jnp.zeros_like(x_loc), (k_range, k_to_ibz), nk_full, xb_blk)
                else:
                    bx_tot = None
                ag_per_p = ((ns * m) ** 2 + nb * ns * m) * 16
                ag_blk = (1 if (ns * m >= 2048)
                          else max(1, min(nk_loc, int(0.08 * bud) // max(1, ag_per_p))))
                bar_x_parents = _vmap_or_scan_tiles(
                    lambda a: _apply_gram_bars(a[0], a[1], plan, xb_k=a[2], canonical=True),
                    (bg_tot, x_loc, bx_tot), nk_loc, ag_blk)
                if dc_pull is not None:
                    dc_buckets, bkt_p_ids, l_wrap_dc = dc_pull
                    grad_g = _dc_pull_parents_all(
                        bar_x_parents, psi_pack, tables, ek, g_bounds, l_wrap_dc,
                        dc_buckets, bkt_p_ids, m_logical, need_ng_sync, c_axes)
                else:
                    bx_use = ordered_psum(bar_x_parents, c_axes) if need_ng_sync else bar_x_parents
                    if not use_nufft_any and not pull_saturates:
                        p_blk = max(1, min(nk_loc, int(0.10 * bud) // max(1, pull_bytes)))
                        if p_blk > 1:
                            grad_g = _scan_tiles_reduce(
                                lambda g, ch: g + jnp.sum(jax.vmap(lambda p: _pull_kc_one(p, bx_use[p]))(ch), axis=0),
                                z_grad, p_range, nk_loc, p_blk)
                        else:
                            grad_g, _ = lax.scan(lambda g, p: (g + _pull_kc_one(p, bx_use[p]), None), z_grad, p_range)
                    else:
                        grad_g, _ = lax.scan(lambda g, p: (g + _pull_kc_one(p, bx_use[p]), None), z_grad, p_range)
        else:
            if shard_k and c_axes:
                bg_pad = bg_tot if nk_pad == nk else jnp.pad(bg_tot, ((0, nk_pad - nk),) + ((0, 0),) * (bg_tot.ndim - 1))
                bg_loc = ordered_psum_scatter(bg_pad, c_axes, scatter_dimension=0, tiled=True)
            else:
                bg_loc = bg_tot
            k_pull_range = jnp.arange(nk_loc, dtype=jnp.int32)
            if fuse_nufft_gram:
                grad_g, _ = lax.scan(
                    lambda g, ik: (g + _pull_gram_nufft_chunked_one(
                        psi_pack[0][ik], psi_pack[1][ik], psi_pack[2][ik], psi_pack[3][ik],
                        u, bg_loc[ik], plan, g_bounds, stream_w, stream_sigma, stream_beta,
                        chunk_bytes, nufft_weights, ek[ik], b_chunk, m_logical=m_logical), None),
                    z_grad, k_pull_range)
            else:
                def _kc_full_one(ik):
                    xb_k = None if xb_pull is None else xb_pull[ik]
                    return _pull_kc_one(ik, _apply_gram_bars(bg_loc[ik], x_loc[ik], plan, xb_k=xb_k, canonical=True))

                if not use_nufft_any and not pull_saturates:
                    k_blk_f = max(1, min(nk_loc, int(0.10 * bud) // max(1, pull_bytes)))
                    if k_blk_f > 1:
                        grad_g = _scan_tiles_reduce(
                            lambda g, ch: g + jnp.sum(jax.vmap(_kc_full_one)(ch), axis=0),
                            z_grad, k_pull_range, nk_loc, k_blk_f)
                    else:
                        grad_g, _ = lax.scan(lambda g, ik: (g + _kc_full_one(ik), None), z_grad, k_pull_range)
                else:
                    grad_g, _ = lax.scan(lambda g, ik: (g + _kc_full_one(ik), None), z_grad, k_pull_range)
    else:
        grad_g = _gram_adjoint_pull(
            u, psi_pack, x_loc, x_src, g_src, xb_pull, qqd_use, kq_t, kinv_t, plan,
            tables=tables, ek=ek, g_bounds=g_bounds, stream_k=stream_k,
            ibz=ibz_full, ibz_x=ibz_x, ibz_g=ibz_g, orbit_grad=orbit_grad,
            u_psi=u_psi, nufft_w=nufft_w, nufft_beta=nufft_beta, chunk_bytes=chunk_bytes,
            nufft_weights=nufft_weights, budget=bud, gq_q=gq_q, gq_shared=gq_shared,
            shard_ng=shard_ng, c_axes=c_axes, dc_pull=dc_pull, m_logical=m_logical,
            stream_nufft=stream_nufft, nufft_stream_w=stream_w,
            nufft_stream_sigma=stream_sigma, nufft_stream_beta=stream_beta,
            nufft_b_chunk=b_chunk, fuse_nufft_gram=fuse_nufft_gram, nb_arg=nb, ns_arg=ns)

    grad = grad_g if grad_b is None else (grad_g + grad_b)
    cap_v, cap_x, grad = _pack_ordered_psum(jnp.sum(cv), jnp.sum(cx), grad, c_axes)
    j_v = 1.0 - cap_v / norm_v
    j_x = (1.0 - cap_x / norm_x) if plan.no > 0 else jnp.zeros_like(j_v)
    return 0.5 * (j_v + j_x), j_v, j_x, grad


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
              nufft_beta=_en.default_beta(nufft_w, nufft_sigma), chunk_bytes=chunk_bytes, budget=bud,
              nufft_sigma=nufft_sigma)
    if shard_mode == "q":
        if padded:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, kq, kinv, c, w, ml: _objective_body(
                    rows, lat, psi, kq, kq.T, kinv.T, c, w, m_logical=ml, **kw),
                mesh=mesh, in_specs=(rep, rep, (rep,) * 4, by_all, by_all, by_all, by_all, rep),
                out_specs=(rep,) * 4, check_vma=False))
        else:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, kq, kinv, c, w: _objective_body(
                    rows, lat, psi, kq, kq.T, kinv.T, c, w, **kw),
                mesh=mesh, in_specs=(rep, rep, (rep,) * 4, by_all, by_all, by_all, by_all),
                out_specs=(rep,) * 4, check_vma=False))
    else:
        if padded:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, kq, kqt, kinvt, c, w, ml: _objective_body(
                    rows, lat, psi, kq, kqt, kinvt, c, w, shard_k=True, nk=nk, nk_pad=nk_pad, m_logical=ml, **kw),
                mesh=mesh, in_specs=(rep, rep, (by_all,) * 4, by_all, by_all, by_all, by_all, by_all, rep),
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
                 use_nufft: bool, nb: int, ns: int, nufft_w: int, nufft_sigma: float, chunk_bytes: int, *,
                 padded: bool = False, budget: int | None = None,
                 shard_ng: bool = False, use_gq: bool = False, dc_static=None):
    """Cached IBZ-reduced jitted mesh program backed by unified :func:`_objective_body`."""
    bud = _rank_hbm_budget_bytes(mesh) if budget is None else int(budget)
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    do_ng = bool(shard_ng and c_axes and (not use_nufft))
    key = ("ibz", mesh, plan, float(ridge_rel), tuple(g_bounds), bool(stream_k), bool(hoist_x),
           bool(hoist_grams), bool(orbit_grad), bool(use_nufft), int(nb), int(ns),
           int(nufft_w), float(nufft_sigma), int(chunk_bytes), bool(padded), bud, do_ng, bool(use_gq), dc_static)
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    psi_spec = ((PartitionSpec(None, None, None, axes), PartitionSpec(None, axes, None), PartitionSpec(None, axes), rep)
                if do_ng else (rep,) * 4)
    gq_spec = ((by_all,) * 8, rep, rep, rep, rep, rep)
    dc_spec = (tuple((rep,) * 11 for _ in dc_static[0]), rep, rep, rep) if dc_static is not None else None
    kw = dict(plan=plan, ridge_rel=ridge_rel, g_bounds=g_bounds, c_axes=c_axes, stream_k=stream_k,
              use_nufft=use_nufft, nb=nb, ns=ns, nufft_w=nufft_w,
              nufft_beta=_en.default_beta(nufft_w, nufft_sigma), chunk_bytes=chunk_bytes,
              hoist_x=hoist_x, hoist_grams=hoist_grams, orbit_grad=orbit_grad, budget=bud,
              shard_ng=do_ng, dc_static=dc_static, nufft_sigma=nufft_sigma)
    if dc_static is not None and use_gq and padded:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w, ml, gqp, dcp: _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                m_logical=ml, gq_pack=gqp, dc_pack=dcp, **kw),
            mesh=mesh, in_specs=(rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all, rep, gq_spec, dc_spec),
            out_specs=(rep,) * 4, check_vma=False))
    elif dc_static is not None and padded:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w, ml, dcp: _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                m_logical=ml, dc_pack=dcp, **kw),
            mesh=mesh, in_specs=(rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all, rep, dc_spec),
            out_specs=(rep,) * 4, check_vma=False))
    elif use_gq:
        if padded:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w, ml, gqp: _objective_body(
                    rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                    m_logical=ml, gq_pack=gqp, **kw),
                mesh=mesh, in_specs=(rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all, rep, gq_spec),
                out_specs=(rep,) * 4, check_vma=False))
        else:
            fn = jax.jit(shard_map(
                lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w, gqp: _objective_body(
                    rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                    gq_pack=gqp, **kw),
                mesh=mesh, in_specs=(rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all, gq_spec),
                out_specs=(rep,) * 4, check_vma=False))
    elif padded:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w, ml: _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                m_logical=ml, **kw),
            mesh=mesh, in_specs=(rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all, rep),
            out_specs=(rep,) * 4, check_vma=False))
    else:
        fn = jax.jit(shard_map(
            lambda rows, lat, psi, meta, pk, ipk, kq, kinv, c, w: _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk, **kw),
            mesh=mesh, in_specs=(rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all),
            out_specs=(rep,) * 4, check_vma=False))
    _PROGRAMS[key] = fn
    return fn


_ACCEL_PROGRAMS: dict = {}    # 1-slot: Layer-2 (U_b / Mode 1+7 / streaming NUFFT) value_and_grad program
_ACCEL_LBFGS_CACHE: dict = {} # 1-slot: Layer-2 GPU-resident L-BFGS program


def _prepare_layer2(problem: RefineProblem, tbl: IBZKTable | None, perm_res, m: int, m_pad: int,
                    mesh, plan: _WindowPlan, kq_d, kinv_d, kq_t_d, kinv_t_d, c_kf_d, w_d,
                    n_q: int, nk: int, nk_pad: int, nb: int, ns: int, ng: int, budget: int, *,
                    shard_mode: str, ibz_tol: float, use_nufft_psi, nufft_w: int, nufft_sigma: float,
                    nufft_band_chunk, stream_k, orbit_grad: bool, use_ub, use_kconv, expected_evals: int):
    """Resolve Layer-2 policy (streaming ES-NUFFT, ``U_b``, Mode 1+7) and stage device packs once."""
    n_dev = int(mesh.devices.size)
    use_ibz = (tbl is not None) and (perm_res is not None)
    live_np = np.asarray(problem.live, dtype=bool)
    miller_np = np.asarray(problem.miller, dtype=np.int32)
    g_bounds = _g_bounds_from_miller(miller_np, live_np)
    npr = int(c_kf_d.shape[4])
    nl = plan.left[1] - plan.left[0]
    nb_r = plan.right[1] - plan.right[0]

    # Check U_b eligibility
    ub_entry = None
    if use_ub is not False:
        kq_np = np.asarray(problem.kq, dtype=np.int32)
        sel = np.concatenate([np.arange(n_q), np.zeros((-n_q) % n_dev, np.int64)])
        ub_meta = _ub_q_meta(problem.kpts, kq_np[sel], miller_np, live_np)
        if ub_meta is not None and _should_use_ub(
                nk, n_q, n_dev, nb_r, nl, ns, ng, npr, plan.no, m_pad, ub_meta[2], budget,
                use_ub=use_ub, expected_evals=expected_evals):
            ub_entry = _ub_grids_cached(problem, c_kf_d, kq_d, w_d, plan, mesh, budget)

    if use_ibz:
        perms, (perm_u_d, inv_perm_u_d, gq_ok, perm_u_np) = perm_res
        mode = "q"
        use_nufft = _should_use_nufft_psi(
            tbl.nk_ibz, nb, ns, ng, g_bounds, n_dev, "q", budget,
            use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma,
            m_points=m, nufft_band_chunk=nufft_band_chunk)
        shard_ng = (n_dev > 1) and (not use_nufft) and (ng >= 4 * n_dev)
        psi_pack, meta_dev = _ibz_psi_resident(
            problem, tbl, mesh, g_bounds, use_nufft, nufft_w, nufft_sigma,
            shard_ng=shard_ng, ibz_tol=ibz_tol, budget=budget, nufft_band_chunk=nufft_band_chunk)
        stream_now = _should_stream_k(tbl.nk_ibz, plan.n_u, ns, m_pad, budget, stream_k=stream_k)
        kgrid_info = _detect_regular_kgrid(problem.kpts, problem.kq) if use_kconv is not False else None
        kc_entry = None
        if _should_use_kconv(
                kgrid_info, n_q, nk, nk_pad, plan.n_u, ns, m_pad, stream_now, False,
                True, gq_ok, bool(orbit_grad), budget, use_kconv=use_kconv):
            kc_entry = _kconv_plan_cached(
                problem, tbl, mesh, plan, ns, m_pad, npr, bool(orbit_grad), gq_ok, budget=budget)
        c_use = None if ub_entry is not None else _ibz_c_rotated(problem, tbl, c_kf_d, kq_d, mesh)
        gq_dev = (_ibz_gq_tables_dev(problem, tbl, mesh)
                  if (gq_ok and bool(orbit_grad) and kc_entry is None) else None)
        gq_pack = ((gq_dev[0], perm_u_d, inv_perm_u_d, gq_dev[1], gq_dev[2], gq_dev[3])
                   if gq_dev is not None else None)
        dc_dev = (_ibz_dc_tables_dev(tbl, perm_u_np, m, m_pad, mesh)
                  if (gq_ok and (not use_nufft) and bool(orbit_grad)) else None)
        dc_static = (dc_dev[0], dc_dev[1]) if dc_dev is not None else None
        dc_pack = (dc_dev[2], perm_u_d, dc_dev[3], dc_dev[4]) if dc_dev is not None else None
        hoist_x = (ub_entry is None) and ((nk * nb * ns * m_pad * 16) <= int(_X_HOIST_HBM_FRACTION * budget))
        hoist_grams = ((gq_pack is None) and (kc_entry is None) and (not stream_now)
                       and ((nk * plan.n_u * (ns * m_pad) ** 2 * 16) <= int(_GRAM_HBM_FRACTION * budget)))
        kc_pack = (kc_entry[0][0], kc_entry[0][1], perm_u_d) if kc_entry is not None else None
        kc_static = kc_entry[1] if kc_entry is not None else None
        return dict(
            use_ibz=True, mode=mode, g_bounds=g_bounds, use_nufft=use_nufft, shard_ng=shard_ng,
            psi_pack=psi_pack, meta_dev=meta_dev, perms=perms, c_use=c_use,
            gq_pack=gq_pack, dc_pack=dc_pack, dc_static=dc_static,
            ub_pack=(None if ub_entry is None else ub_entry[0]),
            ub_static=(None if ub_entry is None else ub_entry[1]),
            kc_pack=kc_pack, kc_static=kc_static,
            stream_now=stream_now, hoist_x=hoist_x, hoist_grams=hoist_grams,
        )

    psi_bytes = nk * nb * ns * ng * 16 + int(miller_np.nbytes)
    mode = _choose_shard_mode(shard_mode, n_dev, n_q, nk, psi_bytes, budget)
    use_nufft = _should_use_nufft_psi(
        nk, nb, ns, ng, g_bounds, n_dev, mode, budget,
        use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma,
        m_points=m, nufft_band_chunk=nufft_band_chunk)
    if use_nufft:
        psi_pack = _nufft_pack_full(
            problem, mesh, mode, nk_pad, g_bounds, nufft_w, nufft_sigma,
            budget=budget, nufft_band_chunk=nufft_band_chunk)
    else:
        psi_pack, g_bounds, _ = (_resident(problem, mesh) if mode == "q"
                                 else _resident_k_sharded(problem, mesh, nk_pad))
    stream_now = _should_stream_k(nk, plan.n_u, ns, m_pad, budget, stream_k=stream_k)
    kgrid_info = _detect_regular_kgrid(problem.kpts, problem.kq) if use_kconv is not False else None
    kc_entry = None
    if _should_use_kconv(
            kgrid_info, n_q, nk, nk_pad, plan.n_u, ns, m_pad, stream_now, (mode == "k"),
            False, False, False, budget, use_kconv=use_kconv):
        kc_entry = _kconv_plan_cached(problem, None, mesh, plan, ns, m_pad, npr, False, False, budget=budget)
    return dict(
        use_ibz=False, mode=mode, g_bounds=g_bounds, use_nufft=use_nufft, shard_ng=False,
        psi_pack=psi_pack, meta_dev=None, perms=None,
        c_use=(None if ub_entry is not None else c_kf_d),
        gq_pack=None, dc_pack=None, dc_static=None,
        ub_pack=(None if ub_entry is None else ub_entry[0]),
        ub_static=(None if ub_entry is None else ub_entry[1]),
        kc_pack=(None if kc_entry is None else kc_entry[0]),
        kc_static=(None if kc_entry is None else kc_entry[1]),
        stream_now=stream_now, hoist_x=False, hoist_grams=False,
    )


def _layer2_specs(mesh, st: dict):
    """Build ``shard_map`` input specs & dynamic argument tuple for optional Layer-2 packs."""
    axes = tuple(mesh.axis_names)
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    has_c = st["c_use"] is not None
    has_gq = st["gq_pack"] is not None
    has_dc = st["dc_pack"] is not None
    has_ub = st["ub_pack"] is not None
    has_kc = st["kc_pack"] is not None
    specs: list = []
    args: list = []
    if has_c:
        specs.append(by_all)
        args.append(st["c_use"])
    if has_gq:
        specs.append(((by_all,) * 8, rep, rep, rep, rep, rep))
        args.append(st["gq_pack"])
    if has_dc:
        specs.append((tuple((rep,) * 11 for _ in st["dc_static"][0]), rep, rep, rep))
        args.append(st["dc_pack"])
    if has_ub:
        specs.append((by_all, by_all, rep, rep))
        args.append(st["ub_pack"])
    if has_kc:
        if st["use_ibz"]:
            specs.append(((by_all,) * 9, (rep,) * 11, rep))
        else:
            specs.append(((by_all,), (rep,) * 9))
        args.append(st["kc_pack"])
    flags = (has_c, has_gq, has_dc, has_ub, has_kc)
    return flags, tuple(specs), tuple(args)


def _unpack_layer2(extra, flags):
    has_c, has_gq, has_dc, has_ub, has_kc = flags
    pos = 0
    c_val = extra[pos] if has_c else None
    pos += int(has_c)
    gq_val = extra[pos] if has_gq else None
    pos += int(has_gq)
    dc_val = extra[pos] if has_dc else None
    pos += int(has_dc)
    ub_val = extra[pos] if has_ub else None
    pos += int(has_ub)
    kc_val = extra[pos] if has_kc else None
    return c_val, gq_val, dc_val, ub_val, kc_val


def _program_accel(mesh, nk: int, nk_pad: int, plan: _WindowPlan, ridge_rel: float,
                   nb: int, ns: int, nufft_w: int, nufft_sigma: float, chunk_bytes: int,
                   budget: int, orbit_grad: bool, nufft_band_chunk, st: dict, flags, ex_specs):
    """1-slot cached Layer-2 jitted mesh program for :func:`value_and_grad`."""
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    use_ibz = bool(st["use_ibz"])
    do_ng = bool(st["shard_ng"] and c_axes and (not st["use_nufft"]))
    kc_key = None if st["kc_static"] is None else st["kc_static"][:5]
    key = (
        use_ibz, st["mode"], mesh, int(nk), int(nk_pad), plan, float(ridge_rel),
        tuple(st["g_bounds"]), bool(st["stream_now"]), bool(st["hoist_x"]), bool(st["hoist_grams"]),
        bool(orbit_grad), bool(st["use_nufft"]), int(st["psi_pack"][0].ndim), int(nb), int(ns),
        int(nufft_w), float(nufft_sigma), int(chunk_bytes), int(budget), do_ng,
        st["dc_static"], st["ub_static"], kc_key, flags, nufft_band_chunk,
    )
    fn = _ACCEL_PROGRAMS.get(key)
    if fn is not None:
        return fn
    _ACCEL_PROGRAMS.clear()
    kw = dict(
        plan=plan, ridge_rel=ridge_rel, g_bounds=st["g_bounds"], c_axes=c_axes,
        stream_k=st["stream_now"], use_nufft=st["use_nufft"], nb=nb, ns=ns,
        nufft_w=nufft_w, nufft_beta=_en.default_beta(nufft_w, nufft_sigma),
        chunk_bytes=chunk_bytes, budget=budget, nufft_sigma=nufft_sigma,
        nufft_band_chunk=nufft_band_chunk,
        ub_static=st["ub_static"], kc_static=st["kc_static"],
    )
    if use_ibz:
        psi_spec = ((PartitionSpec(None, None, None, axes), PartitionSpec(None, axes, None),
                     PartitionSpec(None, axes), rep) if do_ng else (rep,) * 4)
        kw.update(hoist_x=st["hoist_x"], hoist_grams=st["hoist_grams"], orbit_grad=bool(orbit_grad),
                  shard_ng=do_ng, dc_static=st["dc_static"])

        def _body_ibz(rows, lat, psi, meta, pk, ipk, kq, kinv, w, ml, *extra):
            c_v, gq_v, dc_v, ub_v, kc_v = _unpack_layer2(extra, flags)
            return _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c_v, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                m_logical=ml, gq_pack=gq_v, dc_pack=dc_v, ub_pack=ub_v, kc_pack=kc_v, **kw)

        base_specs = (rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, rep)
        fn = jax.jit(shard_map(
            _body_ibz, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep,) * 4, check_vma=False))
    elif st["mode"] == "q":
        def _body_q(rows, lat, psi, kq, kinv, w, ml, *extra):
            c_v, _, _, ub_v, kc_v = _unpack_layer2(extra, flags)
            return _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c_v, w, m_logical=ml, ub_pack=ub_v, kc_pack=kc_v, **kw)

        base_specs = (rep, rep, (rep,) * 4, by_all, by_all, by_all, rep)
        fn = jax.jit(shard_map(
            _body_q, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep,) * 4, check_vma=False))
    else:
        def _body_k(rows, lat, psi, kq, kqt, kinvt, w, ml, *extra):
            c_v, _, _, ub_v, kc_v = _unpack_layer2(extra, flags)
            return _objective_body(
                rows, lat, psi, kq, kqt, kinvt, c_v, w, shard_k=True, nk=nk, nk_pad=nk_pad,
                m_logical=ml, ub_pack=ub_v, kc_pack=kc_v, **kw)

        base_specs = (rep, rep, (by_all,) * 4, by_all, by_all, by_all, by_all, rep)
        fn = jax.jit(shard_map(
            _body_k, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep,) * 4, check_vma=False))
    _ACCEL_PROGRAMS[key] = fn
    return fn


def value_and_grad(problem: RefineProblem, rows, lattice, *, mesh,
                   shard_mode: str = "auto", ibz: bool = True, ibz_tol: float = 1e-10,
                   use_nufft_psi="auto", nufft_w: int = 8, nufft_sigma: float = 2.0,
                   stream_k="auto", orbit_grad: bool = False,
                   use_ub="auto", use_kconv="auto", nufft_band_chunk="auto",
                   expected_evals: int = 1) -> RefineValue:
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
    if use_ub not in ("auto", True, False):
        raise ValueError(f"use_ub must be 'auto', True, or False; got {use_ub!r}")
    if use_kconv not in ("auto", True, False):
        raise ValueError(f"use_kconv must be 'auto', True, or False; got {use_kconv!r}")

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
    perm_res = (_ibz_perms_and_uniq_dev(tbl, rows_np.astype(np.float64) / lat_np.astype(np.float64)[None, :], mesh, m_pad=m_pad)
                if tbl is not None else None)
    st = _prepare_layer2(
        problem, tbl, perm_res, m, m_pad, mesh, plan, kq_d, kinv_d, kq_t_d, kinv_t_d, c_kf_d, w_d,
        n_q, nk, nk_pad, nb, ns, ng, budget, shard_mode=shard_mode, ibz_tol=ibz_tol,
        use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma,
        nufft_band_chunk=nufft_band_chunk, stream_k=stream_k, orbit_grad=bool(orbit_grad),
        use_ub=use_ub, use_kconv=use_kconv, expected_evals=int(expected_evals))

    stream_nufft = bool(st["use_nufft"] and st["psi_pack"][0].ndim == 4)
    has_layer2 = (
        (st["ub_pack"] is not None) or (st["kc_pack"] is not None)
        or (nufft_band_chunk != "auto") or stream_nufft
    )
    if has_layer2:
        flags, ex_specs, ex_args = _layer2_specs(mesh, st)
        prog = _program_accel(
            mesh, nk, nk_pad, plan, float(problem.ridge_rel), nb, ns, nufft_w, nufft_sigma,
            chunk_bytes, budget, bool(orbit_grad), nufft_band_chunk, st, flags, ex_specs)
        if st["use_ibz"]:
            out = prog(rows_d, lat_d, st["psi_pack"], st["meta_dev"], st["perms"][0], st["perms"][1],
                       kq_d, kinv_d, w_d, m_logical_d, *ex_args)
        elif st["mode"] == "q":
            out = prog(rows_d, lat_d, st["psi_pack"], kq_d, kinv_d, w_d, m_logical_d, *ex_args)
        else:
            out = prog(rows_d, lat_d, st["psi_pack"], kq_d, kq_t_d, kinv_t_d, w_d, m_logical_d, *ex_args)
    elif st["use_ibz"]:
        prog = _program_ibz(
            mesh, plan, float(problem.ridge_rel), st["g_bounds"], st["stream_now"], st["hoist_x"],
            st["hoist_grams"], bool(orbit_grad), st["use_nufft"], nb, ns, nufft_w, nufft_sigma, chunk_bytes,
            padded=True, budget=budget, shard_ng=st["shard_ng"], use_gq=(st["gq_pack"] is not None),
            dc_static=st["dc_static"])
        if st["dc_pack"] is not None and st["gq_pack"] is not None:
            out = prog(rows_d, lat_d, st["psi_pack"], st["meta_dev"], st["perms"][0], st["perms"][1],
                       kq_d, kinv_d, st["c_use"], w_d, m_logical_d, st["gq_pack"], st["dc_pack"])
        elif st["dc_pack"] is not None:
            out = prog(rows_d, lat_d, st["psi_pack"], st["meta_dev"], st["perms"][0], st["perms"][1],
                       kq_d, kinv_d, st["c_use"], w_d, m_logical_d, st["dc_pack"])
        elif st["gq_pack"] is not None:
            out = prog(rows_d, lat_d, st["psi_pack"], st["meta_dev"], st["perms"][0], st["perms"][1],
                       kq_d, kinv_d, st["c_use"], w_d, m_logical_d, st["gq_pack"])
        else:
            out = prog(rows_d, lat_d, st["psi_pack"], st["meta_dev"], st["perms"][0], st["perms"][1],
                       kq_d, kinv_d, st["c_use"], w_d, m_logical_d)
    else:
        prog = _program_full(
            mesh, nk, nk_pad, plan, float(problem.ridge_rel), st["g_bounds"],
            st["mode"], st["stream_now"], st["use_nufft"], nb, ns, nufft_w, nufft_sigma, chunk_bytes,
            padded=True, budget=budget)
        out = (prog(rows_d, lat_d, st["psi_pack"], kq_d, kinv_d, st["c_use"], w_d, m_logical_d)
               if st["mode"] == "q"
               else prog(rows_d, lat_d, st["psi_pack"], kq_d, kq_t_d, kinv_t_d, st["c_use"], w_d, m_logical_d))
    j, j_v, j_x, grad = (np.asarray(o.addressable_data(0)) for o in out)
    return RefineValue(float(j), float(j_v), float(j_x), grad[:m].astype(np.float64))


def refine_points_device_accelerated(problem: RefineProblem, rows, lattice, Rinv, tau, avec, *, mesh,
                                     fine_lattice, max_iters: int, stop: tuple[int, float],
                                     multiplicity_precond: bool = True, accept_cap: bool = False,
                                     orbit_grad: bool = True, shard_mode: str = "auto", ibz: bool = True,
                                     ibz_tol: float = 1e-10, use_nufft_psi="auto", nufft_w: int = 8,
                                     nufft_sigma: float = 2.0, stream_k="auto",
                                     use_ub="auto", use_kconv="auto", nufft_band_chunk="auto"):
    """GPU-resident JAX L-BFGS descent with Layer-2 accelerations (``U_b``, Mode 1+7, streaming ES-NUFFT).

    Delegates to :func:`centroid.refine_descent.refine_points_device` when no Layer-2 acceleration activates,
    and reuses ``refine_descent``'s exact L-BFGS body (zero duplicated descent code) when active.
    """
    from . import refine_descent as rd

    (fine, m_arr, Rinv_arr, tau_arr, rows0, orbit_id, stabilizer, A_all, t_all, u0,
     A_op, t_op, Rinv_op, basis, active, sizes) = rd._orbit_setup(
        rows, lattice, Rinv, tau, avec, fine_lattice, multiplicity_precond)
    window, rel = int(stop[0]), float(stop[1])
    n_pts = int(rows0.shape[0])
    m_pad = _bucket_m(n_pts)
    nf = int(active.sum())
    hist_cap = rd._hist_bucket(int(max_iters) + 1)
    act_r, act_c = np.nonzero(active)
    rows0_i32 = rows0.astype(np.int32)
    rows_pad0 = rows0_i32 if m_pad == n_pts else np.ascontiguousarray(np.pad(rows0_i32, ((0, m_pad - n_pts), (0, 0))))

    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    c_axes = axes if n_dev > 1 else ()
    rep_spec, by_all = PartitionSpec(), PartitionSpec(axes)
    rep = NamedSharding(mesh, rep_spec)
    budget = _rank_hbm_budget_bytes(mesh)
    chunk_bytes = min(_en._DEFAULT_CHUNK_BYTES, max(4 << 20, budget // 1024))
    nk = len(problem.live)
    nk_pad = -(-nk // n_dev) * n_dev
    plan = _window_plan(problem.left, problem.right, problem.n_occ)
    kq_d, kinv_d, kq_t_d, kinv_t_d, c_kf_d, w_d, n_q = _q_side(problem, mesh)
    nb, ns, ng = _psi_shape_cached(problem)

    tbl = _get_ibz_table(problem, ibz_tol) if ibz else None
    u0_all = rows0.astype(np.float64) / m_arr.astype(np.float64)[None, :]
    perm_res = _ibz_perms_and_uniq_dev(tbl, u0_all, mesh, m_pad=m_pad) if tbl is not None else None
    expected_evals = max(1, min(int(max_iters) * 2, 40))
    st = _prepare_layer2(
        problem, tbl, perm_res, n_pts, m_pad, mesh, plan, kq_d, kinv_d, kq_t_d, kinv_t_d, c_kf_d, w_d,
        n_q, nk, nk_pad, nb, ns, ng, budget, shard_mode=shard_mode, ibz_tol=ibz_tol,
        use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma,
        nufft_band_chunk=nufft_band_chunk, stream_k=stream_k, orbit_grad=bool(orbit_grad),
        use_ub=use_ub, use_kconv=use_kconv, expected_evals=expected_evals)

    stream_nufft = bool(st["use_nufft"] and st["psi_pack"][0].ndim == 4)
    if (st["ub_pack"] is None) and (st["kc_pack"] is None) and (nufft_band_chunk == "auto") and (not stream_nufft):
        return rd.refine_points_device(
            problem, rows, lattice, Rinv, tau, avec, mesh=mesh, fine_lattice=fine_lattice,
            max_iters=max_iters, stop=stop, multiplicity_precond=multiplicity_precond,
            accept_cap=accept_cap, orbit_grad=orbit_grad, shard_mode=shard_mode, ibz=ibz,
            ibz_tol=ibz_tol, use_nufft_psi=use_nufft_psi, nufft_w=nufft_w,
            nufft_sigma=nufft_sigma, stream_k=stream_k)

    put_rep = lambda a: device_put_process_local(a if np.ndim(a) == 0 else np.ascontiguousarray(a), rep)
    orb_dev = tuple(put_rep(a) for a in (
        m_arr, A_all, t_all, stabilizer, u0, orbit_id.astype(np.int32),
        A_op, t_op, Rinv_op, basis, act_r.astype(np.int32), act_c.astype(np.int32), rd._NEIGHBOURS_NP,
    ))
    rows_pad0_d = put_rep(rows_pad0)
    lat_d = put_rep(np.asarray(fine, dtype=np.int32))
    m_log_d = put_rep(np.int32(n_pts))
    max_it_d = put_rep(np.int32(max_iters))
    win_d = put_rep(np.int32(window))
    rel_d = put_rep(np.float64(rel))

    flags, ex_specs, ex_args = _layer2_specs(mesh, st)
    use_ibz = bool(st["use_ibz"])
    do_ng = bool(st["shard_ng"] and c_axes and (not st["use_nufft"]))
    kc_key = None if st["kc_static"] is None else st["kc_static"][:5]
    key = (
        use_ibz, st["mode"], mesh, int(nk), int(nk_pad), plan, float(problem.ridge_rel),
        tuple(st["g_bounds"]), bool(st["stream_now"]), bool(st["hoist_x"]), bool(st["hoist_grams"]),
        bool(orbit_grad), bool(st["use_nufft"]), int(st["psi_pack"][0].ndim), int(nb), int(ns),
        int(nufft_w), float(nufft_sigma), int(chunk_bytes), int(budget), do_ng,
        st["dc_static"], st["ub_static"], kc_key, flags, nufft_band_chunk,
        int(m_pad), int(n_pts), int(nf), int(hist_cap),
    )
    prog = _ACCEL_LBFGS_CACHE.get(key)
    if prog is None:
        _ACCEL_LBFGS_CACHE.clear()
        orb_spec = (rep_spec,) * len(orb_dev)
        kw = dict(
            plan=plan, ridge_rel=float(problem.ridge_rel), g_bounds=st["g_bounds"], c_axes=c_axes,
            stream_k=st["stream_now"], use_nufft=st["use_nufft"], nb=nb, ns=ns,
            nufft_w=nufft_w, nufft_beta=_en.default_beta(nufft_w, nufft_sigma),
            chunk_bytes=chunk_bytes, budget=budget, nufft_sigma=nufft_sigma,
            nufft_band_chunk=nufft_band_chunk,
            ub_static=st["ub_static"], kc_static=st["kc_static"],
        )
        if use_ibz:
            psi_spec = ((PartitionSpec(None, None, None, axes), PartitionSpec(None, axes, None),
                         PartitionSpec(None, axes), rep_spec) if do_ng else (rep_spec,) * 4)
            kw.update(hoist_x=st["hoist_x"], hoist_grams=st["hoist_grams"], orbit_grad=bool(orbit_grad),
                      shard_ng=do_ng, dc_static=st["dc_static"])

            def _lbfgs_ibz(orb, rp0, lat, ml, mi, wi, rl, psi, meta, pk, ipk, kq, kinv, w, *extra):
                c_v, gq_v, dc_v, ub_v, kc_v = _unpack_layer2(extra, flags)
                eval_fn = lambda r_, l_, m_: _objective_body(
                    r_, l_, psi, kq, kq.T, kinv.T, c_v, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                    m_logical=m_, gq_pack=gq_v, dc_pack=dc_v, ub_pack=ub_v, kc_pack=kc_v, **kw)
                return rd._run_lbfgs_device_body(
                    orb, rp0, lat, ml, mi, wi, rl, eval_fn, m_pad=m_pad, n_pts=n_pts, nf=nf, hist_cap=hist_cap)

            base_specs = (orb_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec,
                          psi_spec, (rep_spec,) * 6, rep_spec, rep_spec, by_all, by_all, by_all)
            prog = jax.jit(shard_map(
                _lbfgs_ibz, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep_spec,) * 9, check_vma=False))
        elif st["mode"] == "q":
            def _lbfgs_q(orb, rp0, lat, ml, mi, wi, rl, psi, kq, kinv, w, *extra):
                c_v, _, _, ub_v, kc_v = _unpack_layer2(extra, flags)
                eval_fn = lambda r_, l_, m_: _objective_body(
                    r_, l_, psi, kq, kq.T, kinv.T, c_v, w, m_logical=m_, ub_pack=ub_v, kc_pack=kc_v, **kw)
                return rd._run_lbfgs_device_body(
                    orb, rp0, lat, ml, mi, wi, rl, eval_fn, m_pad=m_pad, n_pts=n_pts, nf=nf, hist_cap=hist_cap)

            base_specs = (orb_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec,
                          (rep_spec,) * 4, by_all, by_all, by_all)
            prog = jax.jit(shard_map(
                _lbfgs_q, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep_spec,) * 9, check_vma=False))
        else:
            def _lbfgs_k(orb, rp0, lat, ml, mi, wi, rl, psi, kq, kqt, kinvt, w, *extra):
                c_v, _, _, ub_v, kc_v = _unpack_layer2(extra, flags)
                eval_fn = lambda r_, l_, m_: _objective_body(
                    r_, l_, psi, kq, kqt, kinvt, c_v, w, shard_k=True, nk=nk, nk_pad=nk_pad,
                    m_logical=m_, ub_pack=ub_v, kc_pack=kc_v, **kw)
                return rd._run_lbfgs_device_body(
                    orb, rp0, lat, ml, mi, wi, rl, eval_fn, m_pad=m_pad, n_pts=n_pts, nf=nf, hist_cap=hist_cap)

            base_specs = (orb_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec,
                          (by_all,) * 4, by_all, by_all, by_all, by_all)
            prog = jax.jit(shard_map(
                _lbfgs_k, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep_spec,) * 9, check_vma=False))
        _ACCEL_LBFGS_CACHE[key] = prog

    if use_ibz:
        out_dev = prog(orb_dev, rows_pad0_d, lat_d, m_log_d, max_it_d, win_d, rel_d,
                       st["psi_pack"], st["meta_dev"], st["perms"][0], st["perms"][1],
                       kq_d, kinv_d, w_d, *ex_args)
    elif st["mode"] == "q":
        out_dev = prog(orb_dev, rows_pad0_d, lat_d, m_log_d, max_it_d, win_d, rel_d,
                       st["psi_pack"], kq_d, kinv_d, w_d, *ex_args)
    else:
        out_dev = prog(orb_dev, rows_pad0_d, lat_d, m_log_d, max_it_d, win_d, rel_d,
                       st["psi_pack"], kq_d, kq_t_d, kinv_t_d, w_d, *ex_args)

    r_fin, j_s, j_e, jv_e, jx_e, n_ev, n_it, hist_arr, code = (np.asarray(o.addressable_data(0)) for o in out_dev)
    out_rows = np.ascontiguousarray(r_fin[:n_pts], dtype=np.int64)
    n_iter_i = int(n_it)
    hist = np.ascontiguousarray(hist_arr[:n_iter_i + 1], dtype=np.float64)
    reason = rd._STOP_CODES[int(code)]
    res = rd._finalize_result(out_rows, fine, Rinv_arr, tau_arr, sizes, hist, int(n_ev),
                              reason, window, rel, max_iters, accept_cap)
    return res, float(jv_e), float(jx_e)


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
        use_nufft = (_should_use_nufft_psi(
            tbl.nk_ibz, nb, ns, ng, g_bounds, n_dev, "q", budget,
            use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
            and _nufft_precomp_fits(tbl.nk_ibz, nb, ns, g_bounds, n_dev, "q", budget,
                                    nufft_w=nufft_w, nufft_sigma=nufft_sigma))
        psi_ibz, meta_dev = _ibz_psi_resident(problem, tbl, mesh, g_bounds, use_nufft, nufft_w, nufft_sigma)
        c_rot_d = _ibz_c_rotated(problem, tbl, c_kf_d, kq_d, mesh)
        kernel = _gn_kernel(
            mesh, plan, float(problem.ridge_rel), g_bounds, stream_now, n_rep,
            True, use_nufft, nb, ns, nufft_w, nufft_sigma, chunk_bytes)
        Hv_d, Hx_d = kernel(rows_d, lat_d, psi_ibz, meta_dev, perms[0], kj_d, oi_d, vp_d, kq_d, c_rot_d, w_d)
    else:
        g_bounds = _g_bounds_from_miller(problem.miller, np.asarray(problem.live, dtype=bool))
        use_nufft = (_should_use_nufft_psi(
            nk, nb, ns, ng, g_bounds, n_dev, "q", budget,
            use_nufft_psi=use_nufft_psi, nufft_w=nufft_w, nufft_sigma=nufft_sigma)
            and _nufft_precomp_fits(nk, nb, ns, g_bounds, n_dev, "q", budget,
                                    nufft_w=nufft_w, nufft_sigma=nufft_sigma))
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
