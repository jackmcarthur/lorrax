"""Value, gradient, and probe exchange score of the Coulomb placement objective ``J``.

For points ``u_mu = rows_mu / lattice`` (crystal, dimensionless), ``mu < N``, and the probe couplings
``c[q, p, k, m, n]`` of ``centroid.refine_probes`` (Eq. 6: ``sum_p c_p c_p^dag`` estimates ``V_q = Z_q^dag v_q Z_q``)
this module computes, per call,

    J   = 1/2 (J_v + J_x)                                                                   (Eq. 5)
    J_v = 1 - sum_qp w_q b^dag (G_q + lambda_q)^-1 b / sum_qp w_q |c|^2                     (Eq. 3 via Eq. 7)
    J_x = 1 - sum_qp w_q [2 Re a^dag b_D - a^dag G_D a] / sum_qp w_q |D c|^2,  a = (G_q + lambda_q)^-1 b   (Eq. 4)
    lambda_q = ridge_rel tr(G_q) / N

and ``dJ/du (N, 3)``, with (spin index ``s`` summed wherever it appears):
  - Exact 1D factored modular-residue phase tables (FP64 DMMA Direct DFT for Step 1/6; native
    Barnett ES Type-2 3D NUFFT via :mod:`centroid.es_nufft` for ``U_b`` probe channels).
  - Exact IBZ k-point symmetry reduction (:func:`build_ibz_k_table`, with Wave 11 compact multiplet
    pre-screen and packed int64 G-vector ``searchsorted``) when wavefunctions and points respect
    crystal symmetry, with automatic exact fallback to full BZ otherwise.
  - Vectorized roofline closure:
      1. Canonical ``(n_u, ns, ns, M, M)`` Gram layout with separable 1D ``jnp.take`` IBZ unfold/fold,
         parent-axis Gram sharding in IBZ mode, and byte-bounded batched ``k_blk`` ``jax.vmap``.
      2. Vectorized wide-batched-GEMM ``_q_forward`` (optional HBM-admitted ``t_occ/t_vir`` reuse) and
         zero-``w_all``, zero-scatter ``_b_adjoint`` via coalesced ``kinv_row`` gather.
      3. Bucketed ``M_pad`` padding in :func:`value_and_grad` (zero XLA recompiles across starts)
         with exact zero-drift ridge/Cholesky masking, plus ``k_hint``-accelerated :func:`build_ibz_k_table`.
  - Strict 1-slot device caches shared with :mod:`centroid.refine_probes` (zero per-call D2H/H2D bounce),
    byte-driven ``stream_k`` fallback for large ``M``, ``q`` and ``k+q`` mesh sharding, and rank-ordered
    reductions via ``common.collectives.ordered_psum`` / ``ordered_psum_scatter``.
"""
from __future__ import annotations

from dataclasses import dataclass
import sys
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
from common.sphere_fft import SphereBoxPlan
from common.log import get_logger
from . import es_nufft as _en

log = get_logger(__name__)

RIDGE_REL = 1e-9    # lambda_q = RIDGE_REL tr(G_q) / N

_PSI_G_HBM_FRACTION = 0.15
_GRAM_HBM_FRACTION = 0.32
_X_HOIST_HBM_FRACTION = 0.20
_UB_HBM_FRACTION = 0.20
_KCONV_HBM_FRACTION = 0.20
_UB_W_DEFAULT = 9
_UB_SIGMA_DEFAULT = 1.5
_K_SHARD_NVLINK_MIN_BYTES = 64 << 20
_G_PACK_OFF = np.int64(1 << 20)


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
    """Collectively agreed per-device HBM/RAM budget in bytes, honoring ``device_budget_bytes()``."""
    from lxkit import memory as _lx_mem
    if "budget" in _lx_mem.run():
        from common.gpu_utils import device_budget_bytes
        bud = float(device_budget_bytes() or 0.0)
        if bud > 0.0:
            return max(1, int(bud))
    from common.collectives import all_gather_processes
    from common.gpu_utils import get_host_memory_total_gb

    devs = [d for d in mesh.devices.flat if d.process_index == jax.process_index()] or list(jax.local_devices())
    limits = [
        int((d.memory_stats() or {}).get("bytes_limit") or 0)
        for d in devs if hasattr(d, "memory_stats")
    ]
    limits = [lim for lim in limits if lim > 0]
    host_gb = float(get_host_memory_total_gb() or 0.0)
    fallback_lim = int(host_gb * 1e9) // max(1, len(devs)) if host_gb > 0.0 else (1 << 34)
    local_lim = min(limits) if limits else fallback_lim
    gathered = np.asarray(all_gather_processes(np.array([float(local_lim)], dtype=np.float64)), dtype=np.float64)
    return max(1, int(np.min(gathered)))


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


def _g_map_indices(g0_vec: np.ndarray, g_tbl_c, ng_c: int, Rs: np.ndarray, sign: int,
                   gs_shift: np.ndarray, use_packed: bool):
    """Map parent active G-vectors ``g0_vec`` to child active G-slots without touching wavefunction data."""
    ng_0 = len(g0_vec)
    g_prime = sign * (g0_vec @ Rs) - gs_shift[None, :]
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
        gmap_c = g_tbl_c if isinstance(g_tbl_c, dict) else {}
        dst_idx = np.array([gmap_c.get((int(gp[0]), int(gp[1]), int(gp[2])), -1) for gp in g_prime], dtype=np.int64)
        miss_arr = np.flatnonzero(dst_idx < 0)
        if miss_arr.size > 0:
            miss = miss_arr
    inv_dst = None
    if miss is None and ng_0 == ng_c and ng_c > 0:
        inv_dst = np.empty(ng_c, dtype=np.intp)
        inv_dst[dst_idx] = np.arange(ng_c, dtype=np.intp)
    return g_prime, dst_idx, miss, inv_dst


def _apply_g_map(c_in: np.ndarray, dst_idx: np.ndarray, miss, inv_dst, ph_tau, trs_flag: bool,
                 ng_c: int, ns: int) -> np.ndarray:
    """Apply TRS conjugation, fractional translation phase, and G-index scatter/gather to ``c_in``."""
    c_src = np.conj(c_in) if trs_flag else c_in
    if ph_tau is not None:
        c_src = c_src * ph_tau[None, None, :]
    if inv_dst is not None:
        return np.take(c_src, inv_dst, axis=-1)
    out = np.zeros((c_in.shape[0], ns, ng_c), dtype=np.complex128)
    if miss is None:
        out[:, :, dst_idx] = c_src
    else:
        valid = dst_idx >= 0
        out[:, :, dst_idx[valid]] = c_src[:, :, valid]
    return out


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
                    g_prime, dst_idx, miss, inv_dst = _g_map_indices(
                        g0_vec, g_tbl_c, ng_c, Rs, int(sign), gs_shift, use_packed)
                    ph_tau = (np.exp((-2j * np.pi) * ((kc[None, :] + g_prime.astype(np.float64)) @ taus))
                              if np.any(np.abs(taus) > 1e-14) else None)

                    pre_pairs = None
                    if pre_slabs_c:
                        pre_pairs = []
                        miss_fail = False
                        for b0, b1 in pre_slabs_c:
                            c0_sub = _get_sub_bands(p_ik, b0, b1)
                            if miss is not None and float(np.max(np.abs(c0_sub[:, :, miss]))) > tol:
                                miss_fail = True
                                break
                            pre_pairs.append((
                                _get_sub_bands(ik, b0, b1),
                                _apply_g_map(c0_sub, dst_idx, miss, inv_dst, ph_tau, trs_flag, ng_c, ns),
                                b1 - b0,
                            ))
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
                            c_mapped = _apply_g_map(c0, dst_idx, miss, inv_dst, ph_tau, trs_flag, ng_c, ns)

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
                    ng_c = len(live_idx[k_img])
                    gs_shift = np.rint(kc - sign * (k0 @ Rs_f)).astype(np.int64)
                    g_prime, dst_idx, miss_p, inv_dst = _g_map_indices(
                        g0_vec, g_sorted_tables[k_img], ng_c, Rs, int(sign), gs_shift, use_packed)
                    c0 = _get_live_k(p_ik)
                    if miss_p is not None and float(np.max(np.abs(c0[:, :, miss_p]))) > tol:
                        g_ok = False
                        break
                    ph_tau = (np.exp((-2j * np.pi) * ((kc[None, :] + g_prime.astype(np.float64)) @ taus))
                              if np.any(np.abs(taus) > 1e-14) else None)
                    c_map = _apply_g_map(c0, dst_idx, miss_p, inv_dst, ph_tau, trs_flag, ng_c, ns)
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


def _periodic_nearest(pts, image, tol, shape, keys, order):
    """Nearest point strictly within tol on the unit torus, or -1 for a miss."""
    # At most two cells per axis meet the search box. Allow roundoff
    # at a cell boundary, then use the actual Euclidean radius below.
    radius = min(0.5, tol + np.finfo(float).eps)
    wrapped = image % 1.0
    lower = np.floor((wrapped - radius) * shape[0]).astype(np.int64)
    upper = np.floor((wrapped + radius) * shape[0]).astype(np.int64)
    best = np.full(len(pts), tol, dtype=np.float64)
    idx = np.full(len(pts), -1, dtype=np.int32)
    for offset in np.ndindex((2, 2, 2)):
        cells = lower + offset
        rows = np.flatnonzero(np.all(cells <= upper, axis=1))
        query = np.ravel_multi_index(cells[rows].T, shape, mode="wrap")
        pos = np.searchsorted(keys, query)
        end = np.searchsorted(keys, query, side="right")
        # Distinct points may share a cell. Walk equal-key runs without
        # forming an all-pairs array, including on a crowded cell.
        while (live := pos < end).any():
            rows, pos, end = rows[live], pos[live], end[live]
            candidate = order[pos]
            delta = image[rows] - pts[candidate]
            dist = np.linalg.norm(delta - np.rint(delta), axis=1)
            closer = dist < best[rows]
            idx[rows[closer]] = candidate[closer]
            best[rows[closer]] = dist[closer]
            pos += 1
    return idx


def match_point_permutations(pts, R_uniq, tau_uniq, tol: float = 1e-7, cached_perm=None):
    """Match (N, 3) fractional points under each R_s (u - tau_s) modulo one.

    Return an integer permutation per operation or (None, False) for the
    full-zone fallback. Cached permutations obey the same strict radius.
    """
    if not np.isscalar(tol) or any(np.iscomplexobj(a) for a in (pts, R_uniq, tau_uniq, tol)):
        return None, False
    pts, rotations, shifts = (np.asarray(a, dtype=np.float64) for a in (pts, R_uniq, tau_uniq))
    if (pts.ndim != 2 or pts.shape[1] != 3 or rotations.ndim != 3 or rotations.shape[1:] != (3, 3)
            or shifts.shape != (len(rotations), 3) or not np.isfinite(tol) or tol <= 0
            or not all(np.isfinite(a).all() for a in (pts, rotations, shifts))):
        return None, False
    m, n_op = len(pts), len(rotations)
    pts = pts % 1.0
    pts[pts >= 1.0] = 0.0
    # A sparse 3-D grid with at most 60 bits per key, regardless of tol.
    bins = max(1, min(1 << 20, int(0.25 / max(tol, np.finfo(float).eps))))
    shape = (bins,) * 3
    cell = np.ravel_multi_index((pts * bins).astype(np.int64).T, shape, mode="wrap")
    order = np.argsort(cell, kind="stable")
    keys = cell[order]
    # Reject periodic duplicates even if a stale cache maps them one-to-one.
    if np.any(keys[1:] == keys[:-1]) and np.unique(pts, axis=0).shape[0] != m:
        return None, False
    if (isinstance(cached_perm, np.ndarray) and cached_perm.shape == (n_op, m)
            and cached_perm.dtype.kind in "iu" and np.all((cached_perm >= 0) & (cached_perm < m))):
        for rot, shift, idx in zip(rotations, shifts, cached_perm):
            d = (pts - shift) @ rot.T - pts[idx]
            if not np.all(np.linalg.norm(d - np.rint(d), axis=1) < tol) or np.unique(idx).size != m:
                break
        else:
            return cached_perm, True

    perm = np.empty((n_op, m), dtype=np.int32)
    for s, (rot, shift) in enumerate(zip(rotations, shifts)):
        image = (pts - shift) @ rot.T
        if not np.isfinite(image).all():
            return None, False
        idx = _periodic_nearest(pts, image, tol, shape, keys, order)
        if np.any(idx < 0) or np.unique(idx).size != m:
            return None, False
        perm[s] = idx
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


def _ibz_has_scalar_gauge(tbl: IBZKTable | None) -> bool:
    """True when ``tbl`` maps every child ``k`` from its IBZ parent with a band-independent scalar phase."""
    if tbl is None or tbl.nk_ibz >= tbl.nk:
        return False
    for blks in tbl.u_blocks:
        if blks is None:
            continue
        if len(blks) != tbl.nb:
            return False
        a0 = complex(blks[0][2][0, 0])
        if not all((b1 - b0 == 1) and (b0 == i) and abs(complex(u[0, 0]) - a0) <= 1e-13
                   for i, (b0, b1, u) in enumerate(blks)):
            return False
    return True


def _ibz_g_unfold_tables(tbl: IBZKTable, miller_np: np.ndarray, live_np: np.ndarray,
                         kpts_np: np.ndarray, nk_pad: int, *, include_alpha: bool = True):
    """Build padded ``(nk_pad,)`` G-space IBZ unfold tables ``(p_slot, src_idx, src_ph, d_spin, is_trs)``.

    Dead G-slots and padded ``k >= nk`` slots carry ``src_ph = 0`` so GPU unfold yields exact zeros.
    """
    nk = int(tbl.nk)
    ng = int(miller_np.shape[1])
    ns = int(tbl.D_spin.shape[1])
    p_slot = np.zeros(nk_pad, dtype=np.int32)
    src_idx = np.zeros((nk_pad, ng), dtype=np.int32)
    src_ph = np.zeros((nk_pad, ng), dtype=np.complex128)
    d_spin = np.broadcast_to(np.eye(ns, dtype=np.complex128), (nk_pad, ns, ns)).copy()
    is_trs = np.zeros(nk_pad, dtype=bool)

    live_pos = [np.flatnonzero(live_np[k]) for k in range(nk)]
    g_act = [miller_np[k, live_pos[k]].astype(np.int64) for k in range(nk)]
    max_g = max((int(np.max(np.abs(g))) for g in g_act if g.size > 0), default=0)
    use_packed = max_g < (1 << 19)

    for ki in range(nk):
        ps = int(tbl.k_to_ibz[ki])
        p_ik = int(tbl.parent_k[ps])
        p_slot[ki] = ps
        d_spin[ki] = tbl.D_spin[ki]
        is_trs[ki] = bool(tbl.is_trs[ki])
        alpha = complex(tbl.u_blocks[ki][0][2][0, 0]) if (include_alpha and tbl.u_blocks[ki] is not None) else 1.0
        if ki == p_ik:
            lvc = live_pos[ki]
            src_idx[ki, lvc] = lvc.astype(np.int32)
            src_ph[ki, lvc] = alpha
            continue
        lv0, lvc = live_pos[p_ik], live_pos[ki]
        g0, gc = g_act[p_ik], g_act[ki]
        ngc = len(gc)
        if len(g0) == 0 or ngc == 0:
            continue
        if use_packed:
            c_keys = _pack_g_int64(gc)
            c_ord = np.argsort(c_keys, kind="stable")
            g_tbl_c = (c_keys[c_ord], c_ord)
        else:
            g_tbl_c = {(int(v[0]), int(v[1]), int(v[2])): j for j, v in enumerate(gc)}
        tr = bool(tbl.is_trs[ki])
        sign = -1 if tr else 1
        Rs = np.rint(tbl.R_k[ki]).astype(np.int64)
        taus = tbl.tau_k[ki]
        gs = np.rint(kpts_np[ki] - float(sign) * (kpts_np[p_ik] @ tbl.R_k[ki])).astype(np.int64)
        gp, dst, _, _ = _g_map_indices(g0, g_tbl_c, ngc, Rs, sign, gs, use_packed)
        valid = dst >= 0
        if not np.any(valid):
            continue
        dst_slot = lvc[dst[valid]]
        src_idx[ki, dst_slot] = lv0[valid].astype(np.int32)
        if np.any(np.abs(taus) > 1e-14):
            ph = alpha * np.exp((-2j * np.pi) * ((kpts_np[ki][None, :] + gp[valid].astype(np.float64)) @ taus))
        else:
            ph = np.full(int(np.count_nonzero(valid)), alpha, dtype=np.complex128)
        src_ph[ki, dst_slot] = ph
    return p_slot, src_idx, src_ph, d_spin, is_trs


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


def _unfold_g_one(c_p, s_idx, s_ph, d_spin, is_trs):
    """Unfold one IBZ parent G-sphere ``c_p (B, ns, ng)`` to child ``k`` via 1D gather + phase + spinor."""
    c = _gather_last_3d(jnp.where(is_trs, jnp.conj(c_p), c_p), s_idx) * s_ph[None, None, :]
    ns = c.shape[1]
    if ns == 2:
        return _spinor_matvec_2x2(c, d_spin)
    if ns > 2:
        return jnp.einsum("ab,mbg->mag", d_spin, c)
    return c


def _fetch_ibz_parent_gpu(psi_p_loc, p_j, b0: int, b1: int, ng: int, do_ng: bool, axes):
    """Reconstruct one IBZ parent ``psi[p_j, b0:b1, :, :ng]`` on GPU from replicated or ``ng``-sharded ``psi_p_loc``."""
    if not do_ng:
        return psi_p_loc[p_j, b0:b1]
    p_all = lax.all_gather(p_j[None], axes, axis=0, tiled=True)
    send = psi_p_loc[p_all, b0:b1]
    return lax.all_to_all(send, axes, split_axis=0, concat_axis=3, tiled=True)[0, ..., :ng]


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
            gro_p = _gram_ro_only(x_src[k_to_ibz[kp]], plan)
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
        gr = _unfold_gram_stack(gr_p, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)[0]
        return gr, (gr if io == ir else None)
    gro_p = jnp.stack([g_par[ir], g_par[io]], axis=0)
    gro = _unfold_gram_stack(gro_p, perm_k[kp], phase_k[kp], d_spin_k[kp], is_trs_k[kp], ns, m)
    return gro[0], gro[1]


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
                 stream_k: bool = False, ibz_x=None, ibz_g=None, budget: int = 1 << 34):
    """Compute ``(G_q, G_D)`` for one q WITHOUT ``b_q`` (used when ``U_b`` supplies ``b_q`` and Mode 1 is off)."""
    z2 = jnp.zeros((2, m, m), dtype)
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
               cache_t: bool = False, budget: int = 1 << 34, skip_gram: bool = False):
    """Vectorized ``G_q, G_D (M, M)``, ``b, b_D (M, P)``, and optional ``(t_occ, t_vir)`` for one q."""
    nk = kq_row.shape[0]
    ns, m = x_src.shape[2], x_src.shape[3]
    (l0, l1), (r0, r1) = plan.left, plan.right
    nl, nb_r, no = l1 - l0, r1 - r0, plan.no
    npr = c_q.shape[3]
    t_parts = (1 if no > 0 else 0) + (1 if nb_r > no else 0)
    t_bytes = nl * npr * ns * m * 16 * max(1, t_parts)
    x_bytes = (nl + nb_r) * ns * m * 16
    g_mult = 0 if skip_gram else ((1 + max(plan.n_u, 2)) if (stream_k or ibz_g is not None) else plan.n_u)
    g_bytes = g_mult * (ns * m) ** 2 * 16
    per_k = max(1, t_bytes + x_bytes + g_bytes)
    k_blk = max(1, min(nk, int(0.10 * int(budget)) // per_k))

    x_l_all = x_src[:, l0:l1] if ibz_x is None else None
    g_l_all = g_src[:, plan.idx_l] if ((not skip_gram) and (not stream_k) and ibz_g is None) else None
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
        if not skip_gram:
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


def _solve_a_only(g, bm, ridge_rel, m_logical=None):
    """Fit coefficients ``a = (G + lambda)^-1 b`` matching :func:`_solve_adjoint` bit-for-bit."""
    m = g.shape[-1]
    idx = jnp.arange(m)
    g = 0.5 * (g + jnp.conj(g.T))
    m_eff = jnp.asarray(m, dtype=jnp.float64) if m_logical is None else m_logical.astype(jnp.float64)
    lam = (ridge_rel / m_eff) * jnp.real(jnp.trace(g))
    diag_add = (jnp.where(jnp.arange(m, dtype=jnp.int32) < m_logical, lam, 1.0)
                if m_logical is not None else jnp.full((m,), lam))
    chol = jnp.linalg.cholesky(g.at[idx, idx].add(diag_add))
    y = jax.scipy.linalg.solve_triangular(chol, bm, lower=True)
    return jax.scipy.linalg.solve_triangular(chol, y, lower=True, trans="C")


def _band_caps(x_src, kq_row, c_q, a, plan: _WindowPlan, ibz_x=None, budget: int = 1 << 34):
    """Exchange sums of one q per k and left band -> ``(n_k, L, 3) float64`` (forward only, no adjoint).

    ``c_q (n_k, B, L, P)`` the couplings of the q, ``a (M, P)`` the fit coefficients of :func:`_solve_a_only`.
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
        x_l = _get_x_slice_blk(x_src, ik_blk, l0, l1, ibz_x)                      # (b_k, L, ns, M)
        x_o = _get_x_slice_blk(x_src, kp_blk, r0, r0 + no, ibz_x)                 # (b_k, no, ns, M)
        y = (x_l[:, :, None, :, :] * a_t[None, None, :, None, :]).reshape(b_k, nl * npr, ns * m)
        c_hat = lax.dot_general(jnp.conj(x_o).reshape(b_k, no, ns * m), y,
                                (((2,), (2,)), ((0,), (0,)))).reshape(b_k, no, nl, npr)
        c_o = c_blk[:, :no]                                                       # (b_k, no, L, P)
        t0 = jnp.sum(jnp.abs(c_o) ** 2, axis=(1, 3))
        t1 = jnp.sum(jnp.abs(c_hat) ** 2, axis=(1, 3))
        t2 = jnp.sum(jnp.real(jnp.conj(c_o) * c_hat), axis=(1, 3))
        return jnp.stack([t0, t1, t2], axis=2)                                    # (b_k, L, 3)

    return _map_chunks(tile, (jnp.arange(nk, dtype=jnp.int32), kq_row, c_q), nk, k_blk)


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


def _pull_psi_batch(bar_x_arr, psi_pack, tables, ek, g_bounds, pull_saturates: bool, pull_bytes: int, bud: int,
                    z_grad):
    """Pull back ``bar_x_arr (nk_pull, B, ns, M)`` through ``psi_pack`` using tiled ``vmap`` or ``lax.scan``."""
    nk_pull = int(bar_x_arr.shape[0])
    p_range = jnp.arange(nk_pull, dtype=jnp.int32)

    def _pull_one(idx, bar_x):
        psi_k, miller_k, live_k, kvec = psi_pack[0][idx], psi_pack[1][idx], psi_pack[2][idx], psi_pack[3][idx]
        ph = _phases_from_tables(miller_k, live_k, ek[idx], tables, g_bounds)
        return _pull_psi_one(psi_k, miller_k, kvec, ph, bar_x)

    if not pull_saturates:
        p_blk = max(1, min(nk_pull, int(0.10 * bud) // max(1, pull_bytes)))
        if p_blk > 1:
            return _scan_tiles_reduce(
                lambda g, ch: g + jnp.sum(jax.vmap(lambda p: _pull_one(p, bar_x_arr[p]))(ch), axis=0),
                z_grad, p_range, nk_pull, p_blk)
    grad, _ = lax.scan(lambda g, p: (g + _pull_one(p, bar_x_arr[p]), None), z_grad, p_range)
    return grad


def _fold_xb_to_parents(xb_pull, x_loc, k_to_ibz, inv_perm_k, phase_k, d_spin_k, is_trs_k, bud: int):
    """Fold child ``xb_pull (nk, B, ns, M)`` onto IBZ parents ``(nk_ibz, B, ns, M)``."""
    if xb_pull is None:
        return None
    nk_full = int(k_to_ibz.shape[0])
    nk_par, nb, ns, m = x_loc.shape
    x_bytes = nb * ns * m * 16
    xb_blk = min(nk_full, max(1, min(16, int(0.08 * bud) // max(1, 2 * x_bytes))))
    k_range = jnp.arange(nk_full, dtype=jnp.int32)

    def _fold_tile(bx_acc, ch):
        ik_t, p_t = ch
        bx_t = jax.vmap(
            lambda ik: _fold_x_bar_one(xb_pull[ik], inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik])
        )(ik_t)
        return bx_acc + jax.ops.segment_sum(bx_t, p_t, num_segments=nk_par)

    return _scan_tiles_reduce(_fold_tile, jnp.zeros_like(x_loc), (k_range, k_to_ibz), nk_full, xb_blk)


def _gram_adjoint_pull(u, psi_pack, x_pull, x_gram, g_gram, xb_pull, qqd_all, kq_t, kinv_t, plan: _WindowPlan,
                       tables=None, ek=None, g_bounds=None, stream_k: bool = False,
                       ibz=None, ibz_x=None, ibz_g=None, orbit_grad: bool = False,
                       budget: int = 1 << 34, shard_ng: bool = False, c_axes=()):
    """Unified vectorized full-BZ and IBZ canonical Gram-adjoint pullback -> ``(M, 3)`` float64."""
    nk_pull, nb, ns, m = x_pull.shape
    dtype = x_pull.dtype
    z_bars = jnp.zeros((plan.n_u, ns, ns, m, m), dtype)
    ng = int(psi_pack[0].shape[3])
    nq_local = qqd_all.shape[0]
    bud = int(budget)
    need_ng_sync = bool(shard_ng and c_axes)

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
        if not stream_k and not pull_saturates:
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

    def _pull_parents_all(bar_x_parents):
        bx_use = ordered_psum(bar_x_parents, c_axes) if need_ng_sync else bar_x_parents
        return _pull_psi_batch(bx_use, psi_pack, tables, ek, g_bounds, pull_saturates, pull_bytes, bud, z_grad)

    def _folded_child(ik, kq_col, kinv_col):
        bars = _child_bars(kq_col, kinv_col)
        inv_p, ph_k, ds_k, tr_k = inv_perm_k[ik], phase_k[ik], d_spin_k[ik], is_trs_k[ik]
        bg_f = _fold_gram_bars(bars, inv_p, ph_k, ds_k, tr_k, ns, m)
        bx_f = None if xb_pull is None else _fold_x_bar_one(xb_pull[ik], inv_p, ph_k, ds_k, tr_k)
        return bg_f, bx_f

    if orbit_grad:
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

        bar_x_parents = lax.map(
            lambda p: _apply_gram_bars(bg_tot[p], x_pull[p], plan,
                                       xb_k=(None if bx_tot is None else bx_tot[p]), canonical=True),
            p_range)
        return _pull_parents_all(bar_x_parents)

    if not stream_k and not pull_saturates and not need_ng_sync:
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
    has_pre = pre_g is not None

    def _one_q_step(acc, a):
        xb_l, xb_r = acc
        if has_pre:
            kq_r, kinv_r, c_q, w_q, g_p, gd_p = a
        else:
            kq_r, kinv_r, c_q, w_q = a
            g_p = gd_p = None
        g_q, gd_q, bm_q, bdm_q, to_q, ta_q = _q_forward(
            x_src, g_src, kq_r, c_q, plan, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g,
            cache_t=cache_t, budget=budget, skip_gram=has_pre)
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

    scan_in = (kq, kinv_q, c, w, pre_g[0], pre_g[1]) if has_pre else (kq, kinv_q, c, w)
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


# ── Precomputed F_{q,p}(r) + es_nufft (U_b, sigma=1.5, w=9) helpers ──────────────────────────────────────────────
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
                     *, ub_w: int = _UB_W_DEFAULT, ub_sigma: float = _UB_SIGMA_DEFAULT,
                     tbl: IBZKTable | None = None):
    """1-slot cached q-sharded ``U_b`` NUFFT grids ``(u_b_sh, q_vecs_sh, norm_v_d, norm_x_d, ub_static)``.

    Reuses already-resident GPU wavefunctions (``_RESIDENT``, ``_IBZ_PSI_CACHE``, or ``_RESIDENT_K``) so
    ``WFN.h5`` is NEVER re-read when called after staging ``psi_pack``.
    """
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
    nk_pad = -(-nk // n_dev) * n_dev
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
    flat_k_np = np.where(
        live_np,
        (((miller_np[:, :, 0] % k0) * k1 + (miller_np[:, :, 1] % k1)) * k2 + (miller_np[:, :, 2] % k2)),
        k_tot,
    ).astype(np.int32)
    rep = NamedSharding(mesh, PartitionSpec())
    by_q = NamedSharding(mesh, PartitionSpec(axes))
    flat_k_d = device_put_process_local(np.ascontiguousarray(flat_k_np), rep)
    live_d = device_put_process_local(np.ascontiguousarray(live_np), rep)
    m_jk_d = device_put_process_local(np.ascontiguousarray(m_jk_np), by_q)
    q_vecs_d = device_put_process_local(np.ascontiguousarray(q_vecs_np), by_q)

    # Pick zero-re-read GPU wavefunction source: replicated > IBZ parent cache > full-BZ k-sharded > host fallback
    psi_rep = _resident_psi_cached(problem, mesh)
    ibz_hit = None if psi_rep is not None else (_ibz_psi_cached(problem, mesh) if tbl is not None else None)
    psi_k_sh = (None if (psi_rep is not None or ibz_hit is not None or n_dev <= 1)
                else _resident_k_psi_cached(problem, mesh, nk_pad))

    c_in = c_kf_d
    ibz_do_ng = False
    if psi_rep is not None:
        src_mode = "rep"
        src_extra_args = (psi_rep,)
        src_extra_specs = (PartitionSpec(),)
    elif ibz_hit is not None:
        psi_p, ibz_do_ng = ibz_hit
        src_mode = "ibz_ng" if ibz_do_ng else "ibz_rep"
        c_in = _ibz_c_rotated(problem, tbl, c_kf_d, kq_d, mesh)
        ibz_g_host = _ibz_g_unfold_tables(
            tbl, miller_np, live_np, np.asarray(problem.kpts, dtype=np.float64), nk, include_alpha=False)
        ibz_g_rep = tuple(device_put_process_local(np.ascontiguousarray(a), rep) for a in ibz_g_host)
        psi_p_spec = PartitionSpec(None, None, None, axes) if ibz_do_ng else PartitionSpec()
        src_extra_args = (psi_p,) + ibz_g_rep
        src_extra_specs = (psi_p_spec,) + (PartitionSpec(),) * 5
    elif psi_k_sh is not None:
        src_mode = "k"
        src_extra_args = (psi_k_sh,)
        src_extra_specs = (PartitionSpec(axes),)
    else:
        src_mode = "io"
        src_extra_args = ()
        src_extra_specs = ()

    splan = SphereBoxPlan.from_supports(
        b_box,
        _en._axis_support(g_bounds[0], b_box[0]),
        _en._axis_support(g_bounds[1], b_box[1]),
        _en._axis_support(g_bounds[2], b_box[2]),
    )
    fplan = splan.plan_to_rbox(norm="forward", mesh=mesh)
    ub_beta = _en.default_beta(ub_w, ub_sigma)

    read_fn = problem.read_psi_G
    tmp_cache_bytes_per_rank = (nk * nb * ns * ng * 16) // max(1, int(n_dev))
    tmp_cache_cap = 2 << 30
    if src_mode == "io":
        from common.gpu_utils import host_bytes_per_process
        avail_host = float(host_bytes_per_process(1.0))
        if np.isfinite(avail_host) and avail_host < 1e20:
            tmp_cache_cap = max(tmp_cache_cap, min(16 << 30, int(0.15 * avail_host)))
    use_tmp_cache = (src_mode == "io") and (tmp_cache_bytes_per_rank <= tmp_cache_cap)
    if src_mode == "io" and not use_tmp_cache:
        log.info(
            "refine_objective: disabling host tmp_k_cache (per-rank %.2f GiB > cap %.2f GiB)",
            tmp_cache_bytes_per_rank / float(1 << 30),
            tmp_cache_cap / float(1 << 30),
        )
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
    nk_loc_k = nk_pad // n_dev

    def _build_body(c_loc, kq_loc, w_loc, mjk_loc, flat_k_r, live_r, *src_args):
        norm_v, norm_x = _norms_ordered(c_loc, w_loc, no, c_axes)
        px_grid = jnp.arange(b0, dtype=jnp.float64) / float(b0)
        py_grid = jnp.arange(b1, dtype=jnp.float64) / float(b1)
        pz_grid = jnp.arange(b2, dtype=jnp.float64) / float(b2)
        k_range = jnp.arange(nk, dtype=jnp.int32)
        pad_l = nl_pad - nl
        pad_p = n_ch_pad - n_ch
        r_idx_k = _rank_index_and_size(axes)[0] if src_mode == "k" else None

        def one_q(qa):
            c_q, kq_q, mjk_q = qa                                           # (nk, nb_r, nl, npr), (nk,), (nk, 3)

            def one_k(f_acc, ka):
                ik, kp, c_k, mjk_k = ka
                if src_mode == "rep":
                    psi_r = src_args[0]
                    c_l = psi_r[ik, l0:l1]
                    c_r = psi_r[kp, r0:r1]
                elif src_mode in ("ibz_rep", "ibz_ng"):
                    psi_p_loc, p_sl, s_idx, s_ph, d_sp, tr_f = src_args
                    c_l = _unfold_g_one(
                        _fetch_ibz_parent_gpu(psi_p_loc, p_sl[ik], l0, l1, ng, ibz_do_ng, axes),
                        s_idx[ik], s_ph[ik], d_sp[ik], tr_f[ik])
                    c_r = _unfold_g_one(
                        _fetch_ibz_parent_gpu(psi_p_loc, p_sl[kp], r0, r1, ng, ibz_do_ng, axes),
                        s_idx[kp], s_ph[kp], d_sp[kp], tr_f[kp])
                elif src_mode == "k":
                    psi_k_loc = src_args[0]
                    c_l = ordered_psum(
                        jnp.where(r_idx_k == (ik // nk_loc_k), psi_k_loc[ik % nk_loc_k, l0:l1], 0.0), axes)
                    kp_all = lax.all_gather(kp[None], axes, axis=0, tiled=True)
                    in_r = (kp_all >= r_idx_k * nk_loc_k) & (kp_all < (r_idx_k + 1) * nk_loc_k)
                    loc_i = jnp.clip(kp_all - r_idx_k * nk_loc_k, 0, nk_loc_k - 1)
                    send = jnp.where(in_r[:, None, None, None], psi_k_loc[loc_i, r0:r1], 0.0)
                    c_r = jnp.sum(lax.all_to_all(send, axes, split_axis=0, concat_axis=0, tiled=True), axis=0)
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
                    ul_box = splan.scatter_to_compact(cl_b, fl_k, compact_index=True)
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
                        vr_box = splan.scatter_to_compact(dg_p, fl_kp, compact_index=True)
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
    base_specs = (by_q_s, by_q_s, by_q_s, by_q_s, rep_s, rep_s)
    if src_mode != "io":
        kkey = (mesh, b_box, g_bounds, h_bounds, int(ub_w), float(ub_sigma), nl, nb_r, no, npr, ns, ng,
                lb, pb, src_mode, int(nk), int(nk_pad))
        fn = _UB_BUILD_KERNELS.get(kkey)
        if fn is None:
            _UB_BUILD_KERNELS.clear()
            fn = jax.jit(shard_map(
                _build_body, mesh=mesh,
                in_specs=base_specs + src_extra_specs,
                out_specs=(by_q_s, rep_s, rep_s), check_vma=False))
            _UB_BUILD_KERNELS[kkey] = fn
        u_b_sh, nv_d, nx_d = fn(c_in, kq_d, w_d, m_jk_d, flat_k_d, live_d, *src_extra_args)
    else:
        fn = jax.jit(shard_map(
            _build_body, mesh=mesh, in_specs=base_specs,
            out_specs=(by_q_s, rep_s, rep_s), check_vma=False))
        u_b_sh, nv_d, nx_d = fn(c_in, kq_d, w_d, m_jk_d, flat_k_d, live_d)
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
                      budget: int, *, use_kconv="auto", n_dev: int = 1, nk_par: int | None = None) -> bool:
    """Gate for GWJAX Mode 1 + Mode 7/2 adapter."""
    if use_kconv is False or stream_k or kgrid_info is None or int(nk) <= 1:
        return False
    if is_ibz and not (gq_ok and bool(orbit_grad)):
        return False
    nq_loc = -(-int(n_q) // max(1, int(n_dev)))
    nk_bg = int(nk_par) if (is_ibz and nk_par is not None) else int(nk_pad)
    nk_scr = int(nk_par) if (is_ibz and nk_par is not None) else int(nk)
    bg_bytes = nk_bg * int(n_u) * (int(ns) * int(m_pad)) ** 2 * 16
    q_buf_bytes = 4 * int(nk) * int(m_pad) * int(m_pad) * 16
    scratch_bytes = (2 * nk_scr * (int(ns) * int(m_pad)) ** 2 + 2 * nq_loc * int(m_pad) ** 2) * 16
    if (bg_bytes + q_buf_bytes + scratch_bytes) > int(_KCONV_HBM_FRACTION * int(budget)):
        return False
    if use_kconv is True:
        return True
    if is_ibz:
        return (int(nk) >= 16) and (int(n_q) >= 4)
    if shard_k:
        return False
    return nq_loc >= 12 * int(ns)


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
    q_sel_kw = None if is_rocm else q_c_rows_raw
    with (xla_reference() if use_cpu_xla else nullcontext()):
        pair_lr = make_fused_conv_kparent(
            mesh, kgrid, ns, (m_pad, m_pad),
            perm_l=pl_id, phase_l=ph_id, perm_r=pl_id, phase_r=ph_id,
            centroid_major=True, close_conj=False, equal_windows=eq_lr, q_sel=q_sel_kw)
        if plan.idx_o < 0 or plan.idx_o == plan.idx_r:
            pair_lo = None
        elif eq_lo == eq_lr:
            pair_lo = pair_lr
        else:
            pair_lo = make_fused_conv_kparent(
                mesh, kgrid, ns, (m_pad, m_pad),
                perm_l=pl_id, phase_l=ph_id, perm_r=pl_id, phase_r=ph_id,
                centroid_major=True, close_conj=False, equal_windows=eq_lo, q_sel=q_sel_kw)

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


def _choose_shard_mode(shard_mode_req: str, n_dev: int, n_q: int, nk: int, psi_bytes: int, budget: int,
                       ng: int = 0) -> str:
    del ng
    if n_dev <= 1:
        return "q"
    if shard_mode_req in ("q", "k"):
        return shard_mode_req
    fits_psi = psi_bytes <= int(_PSI_G_HBM_FRACTION * budget)
    want_shard = (not (n_q >= n_dev and fits_psi)) or (
        nk >= n_dev and psi_bytes >= _K_SHARD_NVLINK_MIN_BYTES
    )
    return "k" if want_shard else "q"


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
_BAND_CAPS_PROGRAMS: dict = {}
_PSI_SHAPE_CACHE: dict = {}  # 1-slot: id(read_psi_G) -> (read_psi_G, (n_band, n_s, n_G))
_RESIDENT: dict = {}         # 1-slot: (id(read_psi_G), mesh) -> (read_psi_G, (psi, miller, live, kpts), g_bounds, shape)
_RESIDENT_K: dict = {}     # 1-slot: (id(read_psi_G), mesh, nk_pad) -> (read_psi_G, k-sharded psi_pack, g_bounds, shape)
_Q_SIDE: dict = {}         # 1-slot: (ids, mesh) -> (refs, (kq_d, kinv_d, kq_t_d, kinv_t_d, c_kf_d, w_d, n_q))
_IBZ_TBL_CACHE: dict = {}  # 1-slot: (id(read_psi_G), left, right, n_occ, tol) -> (read_psi_G, IBZKTable | None)
_IBZ_PSI_CACHE: dict = {}  # 1-slot: (id(read_psi_G), mesh, shard_ng) -> (read_psi_G, psi_ibz, meta_dev)
_IBZ_Q_CACHE: dict = {}    # 1-slot: (id(c), id(kq), id(tbl), mesh) -> (refs, c_rot_d)
_IBZ_PERM_CACHE: dict = {} # 1-slot: (id(tbl), mesh, m_pad) -> (tbl, perm_u_np, (pk, ipk), (pu, gq_ok))


def _load_psi_indices(read_psi_G, idx_np: np.ndarray, nk: int, shape, mesh, spec: PartitionSpec):
    """Pull ``psi(G)`` for ``idx_np`` onto ``mesh`` with sharding ``spec`` via ``io_callback(read_psi_G)``."""
    shape_t = tuple(int(a) for a in shape)
    sds = jax.ShapeDtypeStruct(shape_t, jnp.complex128)
    zero_k = np.zeros(shape_t, dtype=np.complex128)
    local_cache: dict[int, np.ndarray] = {}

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
    local_cache.clear()
    return out


def _load_psi_indices_ng_sharded(read_psi_G, idx_np: np.ndarray, nk: int, shape, mesh):
    """Pull IBZ parent ``psi(G)`` sharded along plane-wave axis ``ng`` across all devices of ``mesh``."""
    nb, ns, ng = (int(a) for a in shape)
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    ng_pad = -(-ng // n_dev) * n_dev
    ng_loc = ng_pad // n_dev
    sds_loc = jax.ShapeDtypeStruct((nb, ns, ng_loc), jnp.complex128)
    zero_loc = np.zeros((nb, ns, ng_loc), dtype=np.complex128)
    local_cache: dict[int, np.ndarray] = {}

    slice_fn = getattr(read_psi_G, "read_slice", None)
    if slice_fn is not None:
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
_SKETCH_LOAD_CACHE: dict = {}


def release_refine_caches() -> None:
    """Release all module-level GPU/host refinement caches (objective, probes, and descent)."""
    for cache in (
        _RESIDENT, _RESIDENT_K, _IBZ_PSI_CACHE, _UB_CACHE, _UB_BUILD_KERNELS,
        _KCONV_CACHE, _Q_SIDE, _IBZ_Q_CACHE, _IBZ_PERM_CACHE, _IBZ_TBL_CACHE,
        _PSI_SHAPE_CACHE, _PROGRAMS, _BAND_CAPS_PROGRAMS,
        _SKETCH_LOAD_CACHE, _STASH_RESHARD_CACHE,
    ):
        cache.clear()
    pkg = __package__ or "centroid"
    rp = sys.modules.get(f"{pkg}.refine_probes")
    if rp is not None and hasattr(rp, "release_probe_caches"):
        rp.release_probe_caches()
    rd = sys.modules.get(f"{pkg}.refine_descent")
    if rd is not None and hasattr(rd, "release_descent_caches"):
        rd.release_descent_caches()


def _get_exact_reshard_fn(mesh, mode: str, nk_logical: int, nb_p: int, nb_log: int,
                          ns: int, ng: int, gpad: int, kpad: int):
    """Bounded cache factory for band-to-(ng/k/full) reshard during collective WFN load."""
    ekey = ("exact", mesh, mode, int(nk_logical), int(nb_p), int(nb_log), int(ns), int(ng))
    fn = _SKETCH_LOAD_CACHE.get(ekey)
    if fn is not None:
        return fn
    if len(_SKETCH_LOAD_CACHE) >= 8:
        _SKETCH_LOAD_CACHE.clear()
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    sh_band_spec = PartitionSpec(None, axes, None, None) if n_dev > 1 else PartitionSpec()
    out_spec = (PartitionSpec(None, None, None, axes) if mode == "ng"
                else (PartitionSpec(axes, None, None, None) if mode == "k" else PartitionSpec()))
    if n_dev <= 1:
        out_spec = PartitionSpec()

    def _reshard_exact(x):
        if n_dev <= 1:
            return x
        if mode == "ng":
            xp = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, gpad))) if gpad > 0 else x
            return lax.all_to_all(xp, axes, split_axis=3, concat_axis=1, tiled=True)
        if mode == "k":
            xp = jnp.pad(x, ((0, kpad), (0, 0), (0, 0), (0, 0))) if kpad > 0 else x
            return lax.all_to_all(xp, axes, split_axis=0, concat_axis=1, tiled=True)
        return lax.all_gather(x, axes, axis=1, tiled=True)

    fn = jax.jit(shard_map(
        _reshard_exact, mesh=mesh, in_specs=(sh_band_spec,), out_specs=out_spec, check_vma=False))
    _SKETCH_LOAD_CACHE[ekey] = fn
    return fn


def _get_sketch_step_fn(mesh, mode: str, nk_logical: int, nb_p: int, ns: int, ng: int,
                        r_v: int, gpad: int, kpad: int):
    """Bounded cache factory for GPU FP64 real-matrix sketch + rank-ordered reduction."""
    skey = ("sketch", mesh, mode, int(nk_logical), int(nb_p), int(ns), int(ng), int(r_v))
    sfn = _SKETCH_LOAD_CACHE.get(skey)
    if sfn is not None:
        return sfn
    if len(_SKETCH_LOAD_CACHE) >= 8:
        _SKETCH_LOAD_CACHE.clear()
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    sh_band_spec = PartitionSpec(None, axes, None, None) if n_dev > 1 else PartitionSpec()
    sh_s_spec = PartitionSpec(None, axes) if n_dev > 1 else PartitionSpec()
    out_spec = (PartitionSpec(None, None, None, axes) if mode == "ng"
                else (PartitionSpec(axes, None, None, None) if mode == "k" else PartitionSpec()))
    if n_dev <= 1:
        out_spec = PartitionSpec()

    def _sketch_step(x_loc, s_loc, acc_loc):
        pr = lax.dot_general(s_loc, jnp.real(x_loc), (((1,), (1,)), ((), ())))
        pi = lax.dot_general(s_loc, jnp.imag(x_loc), (((1,), (1,)), ((), ())))
        part = jnp.transpose(lax.complex(pr, pi), (1, 0, 2, 3))
        if n_dev <= 1:
            return acc_loc + part
        if mode == "ng":
            pp = jnp.pad(part, ((0, 0), (0, 0), (0, 0), (0, gpad))) if gpad > 0 else part
            return acc_loc + ordered_psum_scatter(pp, axes, scatter_dimension=3, tiled=True)
        if mode == "k":
            pp = jnp.pad(part, ((0, kpad), (0, 0), (0, 0), (0, 0))) if kpad > 0 else part
            return acc_loc + ordered_psum_scatter(pp, axes, scatter_dimension=0, tiled=True)
        return acc_loc + ordered_psum(part, axes)

    sfn = jax.jit(shard_map(
        _sketch_step, mesh=mesh, in_specs=(sh_band_spec, sh_s_spec, out_spec),
        out_specs=out_spec, check_vma=False))
    _SKETCH_LOAD_CACHE[skey] = sfn
    return sfn


def _sketch_load_band_chunk(
    nk_logical: int, ns: int, ng: int, n_dev: int, budget_bytes: float, *, mode: str = "ng",
) -> tuple[int, int]:
    """Return ``(b_per_dev, b_chunk)`` scaled to live device budget so ``b_per_dev`` never collapses at 200k."""
    per_band_bytes = max(1, int(nk_logical) * int(ns) * int(ng) * 16)
    b_budget = max(512 << 20, min(4 << 30, int(0.08 * max(0.0, float(budget_bytes)))))
    scale = max(1, int(n_dev)) if mode == "full" else 1
    b_per_dev = max(1, int(b_budget // (per_band_bytes * scale)))
    b_chunk = max(max(1, int(n_dev)), b_per_dev * max(1, int(n_dev)))
    return b_per_dev, b_chunk


def _load_sketched_sharded_gpu(wfn, h0: int, h1: int, k_spec, nk_logical: int,
                               l_top: int, s_vir: np.ndarray | None, mesh, mode: str):
    """Collective ``WfnLoader.load`` + GPU FP64 real-matrix virtual-band sketch directly into host ``ng``/``k``/``full``.

    Eliminates multi-rank redundant HDF5 reads and single-threaded CPU sketch GEMMs: every rank reads ``1/P`` of
    each band chunk via collective ``phdf5`` / sharded eager load, computes its local partial sketch on GPU, and
    exchanges via ``lax.all_to_all`` / ``ordered_psum_scatter`` directly into the process-local host output.
    """
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    ns = int(wfn.nspinor)
    ng = int(wfn.ngkmax)
    nb_hull = int(h1) - int(h0)
    r_v = int(s_vir.shape[0]) if s_vir is not None else 0
    nb_eff = (int(l_top) + r_v) if s_vir is not None else nb_hull
    exact_hi = (int(h0) + int(l_top)) if s_vir is not None else int(h1)
    sh_band_spec = PartitionSpec(None, axes, None, None) if n_dev > 1 else PartitionSpec()
    sh_s = NamedSharding(mesh, PartitionSpec(None, axes) if n_dev > 1 else PartitionSpec())
    ng_pad = -(-ng // n_dev) * n_dev
    ng_loc = ng_pad // n_dev
    nk_pad = -(-int(nk_logical) // n_dev) * n_dev
    nk_loc = nk_pad // n_dev
    gpad = ng_pad - ng
    kpad = nk_pad - int(nk_logical)
    local_ords = sorted(i for i, d in enumerate(mesh.devices.flat) if d.process_index == jax.process_index())
    if not local_ords:
        local_ords = [0]

    if mode == "ng":
        out_spec = PartitionSpec(None, None, None, axes) if n_dev > 1 else PartitionSpec()
        g_lo = local_ords[0] * ng_loc
        g_hi = min(ng, (local_ords[-1] + 1) * ng_loc)
        out = np.zeros((int(nk_logical), nb_eff, ns, max(0, g_hi - g_lo)), dtype=np.complex128)
    elif mode == "k":
        out_spec = PartitionSpec(axes, None, None, None) if n_dev > 1 else PartitionSpec()
        local_ks = sorted({k for oi in local_ords for k in range(oi * nk_loc, min(int(nk_logical), (oi + 1) * nk_loc))})
        out = {ki: np.zeros((nb_eff, ns, ng), dtype=np.complex128) for ki in local_ks}
    else:
        out_spec = PartitionSpec()
        out = np.zeros((int(nk_logical), nb_eff, ns, ng), dtype=np.complex128)

    b_per_dev, b_chunk = _sketch_load_band_chunk(
        int(nk_logical), ns, ng, n_dev, _rank_hbm_budget_bytes(mesh), mode=mode,
    )

    def _copy_out_block(arr, b_dst0: int, b_dst1: int):
        nb_take = b_dst1 - b_dst0
        if mode == "ng":
            for sh in arr.addressable_shards:
                s_idx = sh.index[3]
                s0 = 0 if s_idx.start is None else int(s_idx.start)
                s1 = min(ng, ng_pad if s_idx.stop is None else int(s_idx.stop))
                if s1 > s0:
                    out[:, b_dst0:b_dst1, :, s0 - g_lo:s1 - g_lo] = np.asarray(sh.data)[:, :nb_take, :, :s1 - s0]
        elif mode == "k":
            for sh in arr.addressable_shards:
                k_idx = sh.index[0]
                k0 = 0 if k_idx.start is None else int(k_idx.start)
                k1 = min(int(nk_logical), nk_pad if k_idx.stop is None else int(k_idx.stop))
                if k1 > k0:
                    host_sh = np.asarray(sh.data)
                    for ki in range(k0, k1):
                        if ki in out:
                            out[ki][b_dst0:b_dst1] = host_sh[ki - k0, :nb_take]
        else:
            out[:, b_dst0:b_dst1] = np.asarray(arr.addressable_data(0))[:, :nb_take]

    for b0 in range(int(h0), exact_hi, b_chunk):
        b1 = min(b0 + b_chunk, exact_hi)
        nb_log = b1 - b0
        slab = wfn.load(bands=(b0, b1), k=k_spec, sharding=sh_band_spec)
        fn = _get_exact_reshard_fn(mesh, mode, int(nk_logical), int(slab.shape[1]), nb_log, ns, ng, gpad, kpad)
        arr_e = fn(slab)
        if arr_e is not slab and not slab.is_deleted():
            slab.delete()
        _copy_out_block(arr_e, b0 - int(h0), b1 - int(h0))
        if not arr_e.is_deleted():
            arr_e.delete()

    if s_vir is not None and exact_hi < int(h1):
        out_sh = NamedSharding(mesh, out_spec)
        acc_shape = ((int(nk_logical), r_v, ns, ng_pad) if mode == "ng"
                     else ((nk_pad, r_v, ns, ng) if mode == "k" else (int(nk_logical), r_v, ns, ng)))
        acc = jax.jit(lambda: jnp.zeros(acc_shape, jnp.complex128), out_shardings=out_sh)()
        for b0 in range(exact_hi, int(h1), b_chunk):
            b1 = min(b0 + b_chunk, int(h1))
            nb_log = b1 - b0
            slab = wfn.load(bands=(b0, b1), k=k_spec, sharding=sh_band_spec)
            nb_p = int(slab.shape[1])
            s_ch = s_vir[:, b0 - exact_hi:b1 - exact_hi]
            if nb_p > nb_log:
                s_ch = np.pad(s_ch, ((0, 0), (0, nb_p - nb_log)))
            s_d = device_put_process_local(np.ascontiguousarray(s_ch, dtype=np.float64), sh_s)
            sfn = _get_sketch_step_fn(mesh, mode, int(nk_logical), nb_p, ns, ng, r_v, gpad, kpad)
            acc = sfn(slab, s_d, acc)
            slab.delete()
            s_d.delete()
        _copy_out_block(acc, int(l_top), nb_eff)
        acc.delete()

    return (out, g_lo, g_hi) if mode == "ng" else out


def _reshard_stash_to_local_host(stash: dict, h0: int, h1: int, mesh, target_kind: str, *,
                                  parent_slots=None):
    """Redistribute a band-sharded ``sampling_metric`` host stash into process-local ``full``, ``k``, or ``ng`` slices.

    Supports selecting an arbitrary parent subset/order via ``parent_slots`` (e.g. under ``downsample_k=True``)
    and keeps peak HBM/host RAM strictly ``O(WFN / P)`` on multi-process runs without replicating ``k``-sharded chunks.
    """
    n_parents = int(len(stash["parents"]))
    slots = (np.arange(n_parents, dtype=np.int64) if parent_slots is None
             else np.asarray(parent_slots, dtype=np.int64).reshape(-1))
    n_out = int(slots.size)
    ns = int(stash["nspinor"])
    ng = int(stash["ngkmax"])
    nb_hull = int(h1) - int(h0)
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    band_spec = PartitionSpec(None, axes, None, None) if n_dev > 1 else PartitionSpec()
    band_sh = NamedSharding(mesh, band_spec)
    chunks = stash["chunks"]
    shards_map = stash["shards"]

    def _chunk_sel(c0: int, c1: int):
        mask = (slots >= c0) & (slots < c1)
        dst_idxs = np.flatnonzero(mask)
        src_rel = (slots[dst_idxs] - c0).astype(np.int64)
        return dst_idxs, src_rel

    if target_kind == "full":
        out = np.zeros((n_out, nb_hull, ns, ng), dtype=np.complex128)
        reshard_fn = None
        if jax.process_count() > 1:
            rep_sh = NamedSharding(mesh, PartitionSpec())
            rkey = ("full_rep", mesh)
            reshard_fn = _STASH_RESHARD_CACHE.get(rkey)
            if reshard_fn is None:
                if len(_STASH_RESHARD_CACHE) >= 8:
                    _STASH_RESHARD_CACHE.clear()
                reshard_fn = jax.jit(lambda x: x, out_shardings=rep_sh)
                _STASH_RESHARD_CACHE[rkey] = reshard_fn
        for c0, c1, lo, hi, b_sl, _ in chunks:
            b_clip0 = max(lo, int(h0))
            b_clip1 = min(hi, int(h1))
            local_parts = shards_map.pop((c0, lo), None)
            dst_idxs, src_rel = _chunk_sel(c0, c1)
            if local_parts is None or b_clip1 <= b_clip0 or dst_idxs.size == 0:
                continue
            if reshard_fn is None:
                for arr, (bs, be) in zip(local_parts, b_sl):
                    g_lo_b = lo + bs
                    g_hi_b = min(lo + be, hi)
                    ov0 = max(g_lo_b, b_clip0)
                    ov1 = min(g_hi_b, b_clip1)
                    if ov1 > ov0:
                        out[dst_idxs, ov0 - h0:ov1 - h0] = arr[src_rel, ov0 - g_lo_b:ov1 - g_lo_b]
            else:
                parts_sel = [np.ascontiguousarray(p[src_rel]) for p in local_parts]
                loc_cat = parts_sel[0] if len(parts_sel) == 1 else np.concatenate(parts_sel, axis=1)
                arr_b = jax.make_array_from_process_local_data(band_sh, loc_cat)
                arr_r = reshard_fn(arr_b)
                arr_b.delete()
                host_chunk = np.asarray(arr_r.addressable_data(0))
                out[dst_idxs, b_clip0 - h0:b_clip1 - h0] = host_chunk[:, b_clip0 - lo:b_clip1 - lo]
                arr_r.delete()
        return out

    if target_kind == "ng":
        ng_pad = -(-ng // n_dev) * n_dev
        ng_loc = ng_pad // n_dev
        target_sh = NamedSharding(mesh, PartitionSpec(None, None, None, axes) if n_dev > 1 else PartitionSpec())
        local_ords = sorted(i for i, d in enumerate(mesh.devices.flat) if d.process_index == jax.process_index())
        if not local_ords:
            local_ords = [0]
        g_lo = local_ords[0] * ng_loc
        g_hi = min(ng, (local_ords[-1] + 1) * ng_loc)
        out = np.zeros((n_out, nb_hull, ns, max(0, g_hi - g_lo)), dtype=np.complex128)
        gpad = ng_pad - ng
        rkey = ("ng", mesh, gpad)
        reshard_fn = _STASH_RESHARD_CACHE.get(rkey)
        if reshard_fn is None:
            if len(_STASH_RESHARD_CACHE) >= 8:
                _STASH_RESHARD_CACHE.clear()
            reshard_fn = jax.jit(
                lambda x: x if gpad == 0 else jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, gpad))),
                out_shardings=target_sh)
            _STASH_RESHARD_CACHE[rkey] = reshard_fn
        for c0, c1, lo, hi, _, _ in chunks:
            b_clip0 = max(lo, int(h0))
            b_clip1 = min(hi, int(h1))
            local_parts = shards_map.pop((c0, lo), None)
            dst_idxs, src_rel = _chunk_sel(c0, c1)
            if local_parts is None or b_clip1 <= b_clip0 or dst_idxs.size == 0:
                continue
            parts_sel = [np.ascontiguousarray(p[src_rel]) for p in local_parts]
            loc_cat = parts_sel[0] if len(parts_sel) == 1 else np.concatenate(parts_sel, axis=1)
            arr_b = jax.make_array_from_process_local_data(band_sh, loc_cat)
            arr_g = reshard_fn(arr_b)
            arr_b.delete()
            for sh in arr_g.addressable_shards:
                s_idx = sh.index[3]
                s0 = 0 if s_idx.start is None else int(s_idx.start)
                s1 = min(ng, ng_pad if s_idx.stop is None else int(s_idx.stop))
                if s1 > s0:
                    host_sh = np.asarray(sh.data)
                    out[dst_idxs, b_clip0 - h0:b_clip1 - h0, :, s0 - g_lo:s1 - g_lo] = (
                        host_sh[:, b_clip0 - lo:b_clip1 - lo, :, :s1 - s0])
            arr_g.delete()
        return out, g_lo, g_hi

    # target_kind == "k": reshard directly to PartitionSpec(axes, None, None, None) via all_to_all (no replication!)
    if n_out == 0:
        for c0, _, lo, _, _, _ in chunks:
            shards_map.pop((c0, lo), None)
        return {}
    nk_pad = -(-n_out // n_dev) * n_dev
    nk_loc = nk_pad // n_dev
    local_ords = sorted(i for i, d in enumerate(mesh.devices.flat) if d.process_index == jax.process_index())
    if not local_ords:
        local_ords = [0]
    local_ks = sorted({k for oi in local_ords for k in range(oi * nk_loc, min(n_out, (oi + 1) * nk_loc))})
    k_cache = {ki: np.zeros((nb_hull, ns, ng), dtype=np.complex128) for ki in local_ks}
    rep_spec = PartitionSpec()
    rep_sh = NamedSharding(mesh, rep_spec)
    k_spec = PartitionSpec(axes, None, None, None) if n_dev > 1 else rep_spec
    rkey = ("k_sharded", mesh)
    reshard_fn = _STASH_RESHARD_CACHE.get(rkey)
    if reshard_fn is None:
        if len(_STASH_RESHARD_CACHE) >= 8:
            _STASH_RESHARD_CACHE.clear()
        if n_dev <= 1:
            def _reshard_k_body(x_loc, idx, mask):
                return jnp.where(mask[:, None, None, None], x_loc[idx], 0)
        else:
            def _reshard_k_body(x_loc, idx, mask):
                y_loc = jnp.where(mask[:, None, None, None], x_loc[idx], 0)
                return lax.all_to_all(y_loc, axes, split_axis=0, concat_axis=1, tiled=True)

        reshard_fn = jax.jit(shard_map(
            _reshard_k_body, mesh=mesh, in_specs=(band_spec, rep_spec, rep_spec),
            out_specs=k_spec, check_vma=False))
        _STASH_RESHARD_CACHE[rkey] = reshard_fn
    for c0, c1, lo, hi, _, _ in chunks:
        b_clip0 = max(lo, int(h0))
        b_clip1 = min(hi, int(h1))
        local_parts = shards_map.pop((c0, lo), None)
        dst_idxs, src_rel = _chunk_sel(c0, c1)
        if local_parts is None or b_clip1 <= b_clip0 or dst_idxs.size == 0:
            continue
        bins: list[list[tuple[int, int]]] = [[] for _ in range(n_dev)]
        for loc_i, dst_k in enumerate(dst_idxs.tolist()):
            bins[int(dst_k) // nk_loc].append((int(dst_k), loc_i))
        per_dev = max(len(b) for b in bins)
        idx_np = np.zeros(n_dev * per_dev, dtype=np.int32)
        mask_np = np.zeros(n_dev * per_dev, dtype=bool)
        for d_ord, b_list in enumerate(bins):
            base = d_ord * per_dev
            for j, (_, loc_i) in enumerate(b_list):
                idx_np[base + j] = loc_i
                mask_np[base + j] = True
        parts_sel = [np.ascontiguousarray(p[src_rel]) for p in local_parts]
        loc_cat = parts_sel[0] if len(parts_sel) == 1 else np.concatenate(parts_sel, axis=1)
        arr_b = jax.make_array_from_process_local_data(band_sh, loc_cat)
        idx_d = device_put_process_local(idx_np, rep_sh)
        mask_d = device_put_process_local(mask_np, rep_sh)
        arr_k = reshard_fn(arr_b, idx_d, mask_d)
        arr_b.delete()
        idx_d.delete()
        mask_d.delete()
        for sh in arr_k.addressable_shards:
            k_idx = sh.index[0]
            d_ord = (0 if k_idx.start is None else int(k_idx.start)) // per_dev
            if bins[d_ord]:
                host_sh = np.asarray(sh.data)
                for j, (dst_k, _) in enumerate(bins[d_ord]):
                    k_cache[dst_k][b_clip0 - h0:b_clip1 - h0] = host_sh[j, b_clip0 - lo:b_clip1 - lo]
        arr_k.delete()
    return k_cache


def _resident_psi_cached(problem: RefineProblem, mesh):
    """Return already-cached replicated device ``psi`` for ``(problem.read_psi_G, mesh)`` if hot, else ``None``."""
    hit = _RESIDENT.get((id(problem.read_psi_G), mesh))
    return hit[1][0] if (hit is not None and hit[0] is problem.read_psi_G) else None


def _resident_k_psi_cached(problem: RefineProblem, mesh, nk_pad: int):
    """Return already-cached k-sharded device ``psi`` for ``(problem.read_psi_G, mesh, nk_pad)`` if hot."""
    hit = _RESIDENT_K.get((id(problem.read_psi_G), mesh, int(nk_pad)))
    return hit[1][0] if (hit is not None and hit[0] is problem.read_psi_G) else None


def _ibz_psi_cached(problem: RefineProblem, mesh):
    """Return ``(psi_ibz_p, do_ng)`` if ``_IBZ_PSI_CACHE`` is hot for ``(problem.read_psi_G, mesh)``, else ``None``."""
    for do_ng in (True, False):
        hit = _IBZ_PSI_CACHE.get((id(problem.read_psi_G), mesh, do_ng))
        if hit is not None and hit[0] is problem.read_psi_G:
            return hit[1][0], do_ng
    return None


def _resident(problem: RefineProblem, mesh):
    """1-slot cached device-resident ``((psi, miller_safe, live, kpts), g_bounds, (n_band, n_s, n_G))``."""
    key = (id(problem.read_psi_G), mesh)
    hit = _RESIDENT.get(key)
    if hit is None or hit[0] is not problem.read_psi_G:
        _RESIDENT.clear()
        rep = NamedSharding(mesh, PartitionSpec())
        nk = len(problem.live)
        shape = _psi_shape_cached(problem)
        n_dev = int(mesh.devices.size)
        nk_pad = -(-nk // n_dev) * n_dev
        psi_k = _resident_k_psi_cached(problem, mesh, nk_pad)
        if psi_k is not None:
            psi = jax.jit(lambda a: a[:nk], out_shardings=rep)(psi_k)
            _RESIDENT_K.clear()
        else:
            psi = load_psi_resident(problem.read_psi_G, nk, shape, mesh)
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
        if int(c.shape[0]) == len(sel):
            if ("tr_q_kf_blp", mesh) not in _PROGRAMS:
                _PROGRAMS["tr_q_kf_blp", mesh] = jax.jit(
                    lambda a: jnp.transpose(a, (0, 2, 4, 3, 1)), out_shardings=by_q)
            c_kf = _PROGRAMS["tr_q_kf_blp", mesh](c)
        else:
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


def _ibz_psi_resident(problem: RefineProblem, tbl: IBZKTable, mesh, g_bounds, *,
                      shard_ng: bool = False, ibz_tol: float = 1e-10):
    """1-slot IBZ parent wavefunctions (replicated or ``ng``-sharded) + IBZ metadata."""
    del g_bounds, ibz_tol
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    shape = _psi_shape_cached(problem)
    _, _, ng = (int(a) for a in shape)
    do_ng = bool(shard_ng and n_dev > 1 and ng >= 4 * n_dev)
    key = (id(problem.read_psi_G), mesh, do_ng)
    hit = _IBZ_PSI_CACHE.get(key)
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1], hit[2]
    _IBZ_PSI_CACHE.clear()
    rep = NamedSharding(mesh, PartitionSpec())
    nk = len(problem.live)
    p_idx = tbl.parent_k
    live_p = np.asarray(problem.live, dtype=bool)[p_idx]
    miller_p = np.where(live_p[..., None], np.asarray(problem.miller, dtype=np.int32)[p_idx], np.int32(0))
    kpts_p = np.asarray(problem.kpts, dtype=np.float64)[p_idx]
    psi_src = _resident_psi_cached(problem, mesh)
    if psi_src is None and n_dev > 1:
        psi_src = _resident_k_psi_cached(problem, mesh, -(-nk // n_dev) * n_dev)
    if do_ng:
        ng_pad = -(-ng // n_dev) * n_dev
        gpad = ng_pad - ng
        sh_psi = NamedSharding(mesh, PartitionSpec(None, None, None, axes))
        sh_mil = NamedSharding(mesh, PartitionSpec(None, axes, None))
        sh_liv = NamedSharding(mesh, PartitionSpec(None, axes))
        if psi_src is not None:
            p_idx_d = device_put_process_local(p_idx, rep)
            psi_p = (jax.jit(lambda a, i: jnp.pad(a[i], ((0, 0), (0, 0), (0, 0), (0, gpad))),
                             out_shardings=sh_psi)(psi_src, p_idx_d)
                     if gpad > 0 else jax.jit(lambda a, i: a[i], out_shardings=sh_psi)(psi_src, p_idx_d))
        else:
            psi_p = _load_psi_indices_ng_sharded(problem.read_psi_G, p_idx, nk, shape, mesh)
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
        if psi_src is not None:
            psi_p = jax.jit(lambda a, i: a[i], out_shardings=rep)(psi_src, device_put_process_local(p_idx, rep))
        else:
            psi_p = _load_psi_indices(problem.read_psi_G, p_idx, nk, shape, mesh, PartitionSpec())
        psi_ibz = (psi_p,) + tuple(device_put_process_local(a, rep) for a in (miller_p, live_p, kpts_p))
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
    """Return cached device ``((perm_k, inv_perm_k), (perm_u, gq_ok))`` if closed, else ``None``."""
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
        dev_uniq = (device_put_process_local(perm_u_p, rep), True)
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
            return dev_pair, (None, False)
    return None


def _ibz_perms_dev(tbl: IBZKTable, u_np: np.ndarray, mesh, m_pad: int | None = None):
    """Return cached device ``(perm_k, inv_perm_k)`` if ``u_np`` is orbit-closed under ``tbl`` ops, else ``None``."""
    res = _ibz_perms_and_uniq_dev(tbl, u_np, mesh, m_pad=m_pad)
    return None if res is None else res[0]


def _eval_x_and_grams(rows, lattice, u, psi_pack, *, plan: _WindowPlan, g_bounds, c_axes,
                      stream_k: bool, nb: int, ns: int, shard_k: bool, nk: int,
                      ibz_meta, perm_k, inv_perm_k, hoist_x: bool, hoist_grams: bool,
                      m_logical, bud: int, shard_ng: bool, use_ub: bool, use_kc: bool):
    """Evaluate ``psi`` at ``u``, build parent/full Grams (with IBZ parent-axis sharding), and unfold."""
    m = rows.shape[0]
    nk_loc = int(psi_pack[0].shape[0])
    x_loc, tables, ek = _eval_psi_all(psi_pack, rows, lattice, g_bounds, budget=bud)
    if shard_ng and c_axes:
        x_loc = ordered_psum(x_loc, c_axes)
    if m_logical is not None:
        valid = jnp.arange(m, dtype=jnp.int32) < m_logical
        x_loc = jnp.where(valid[None, None, None, :], x_loc, 0.0)

    if stream_k:
        g_loc = None
    else:
        g_blk = (1 if (ns * m >= 2048)
                 else max(1, min(nk_loc, int(0.12 * bud) // max(1, (1 + plan.n_u) * (ns * m) ** 2 * 16))))
        if ibz_meta is not None and c_axes:
            r_idx, n_dev_c = _rank_index_and_size(c_axes)
            if nk_loc >= n_dev_c:
                nk_p_pad = -(-nk_loc // n_dev_c) * n_dev_c
                p_chunk = nk_p_pad // n_dev_c
                x_pad = (x_loc if nk_p_pad == nk_loc
                         else jnp.pad(x_loc, ((0, nk_p_pad - nk_loc), (0, 0), (0, 0), (0, 0))))
                x_p_loc = lax.dynamic_slice_in_dim(x_pad, r_idx * p_chunk, p_chunk, axis=0)
                g_p_loc = _vmap_or_scan_tiles(
                    lambda x_k: _to_canon_gram(_gram_windows_stack(x_k, plan), ns, m),
                    x_p_loc, p_chunk, min(g_blk, p_chunk))
                g_loc = lax.all_gather(g_p_loc, c_axes, axis=0, tiled=True)[:nk_loc]
            elif (int(nb) * (1.0 - 1.0 / max(n_dev_c, 1))) > (800.0 * max(int(plan.n_u), 1)):
                g_partial = _vmap_or_scan_tiles(
                    lambda x_k: _to_canon_gram(_gram_windows_stack_sharded(x_k, plan, r_idx, n_dev_c), ns, m),
                    x_loc, nk_loc, g_blk)
                g_loc = ordered_psum(g_partial, c_axes)
            else:
                g_loc = _vmap_or_scan_tiles(
                    lambda x_k: _to_canon_gram(_gram_windows_stack(x_k, plan), ns, m), x_loc, nk_loc, g_blk)
        else:
            g_loc = _vmap_or_scan_tiles(
                lambda x_k: _to_canon_gram(_gram_windows_stack(x_k, plan), ns, m), x_loc, nk_loc, g_blk)

    phase_k = None
    if ibz_meta is not None:
        k_to_ibz, R_k, tau_k, k_parent_vec, is_trs_k, d_spin_k = ibz_meta
        nk_full = k_to_ibz.shape[0]
        phase_k = _ibz_phases(u, R_k, tau_k, k_parent_vec, is_trs_k, perm_k)
        ibz_full = (k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k)
        ibz_short = (k_to_ibz, perm_k, phase_k, d_spin_k, is_trs_k)
        if hoist_x and (not use_ub):
            x_blk = min(nk_full, max(1, min(16, int(0.08 * bud) // max(1, 2 * nb * ns * m * 16))))
            x_full = _vmap_or_scan_tiles(
                lambda a: _unfold_x_one(x_loc[a[0]], a[1], a[2], a[3], a[4]), ibz_short, nk_full, x_blk)
        else:
            x_full = None
        if hoist_grams and (not stream_k) and (not use_kc):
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
    return x_loc, g_loc, x_src, g_src, tables, ek, ibz_full, ibz_x, ibz_g, phase_k


def _objective_body(rows, lattice, psi_pack, kq, kq_t, kinv_t, c_kf, w, *,
                    plan: _WindowPlan, ridge_rel: float, g_bounds, c_axes, stream_k: bool,
                    nb: int, ns: int, chunk_bytes: int = _en._DEFAULT_CHUNK_BYTES,
                    shard_k: bool = False, nk: int = 0, nk_pad: int = 0,
                    ibz_meta=None, perm_k=None, inv_perm_k=None,
                    hoist_x: bool = True, hoist_grams: bool = True, orbit_grad: bool = False,
                    m_logical=None, budget: int = 1 << 34, shard_ng: bool = False,
                    ub_pack=None, ub_static=None, kc_pack=None, kc_static=None):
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

    l_wrap_u = perm_u = None
    if use_kc and kc_static[3]:
        perm_u = kc_pack[2]
        l_wrap_u = _l_wrap_uniq(u, kc_pack[1][9], kc_pack[1][10], perm_u)

    (x_loc, g_loc, x_src, g_src, tables, ek,
     ibz_full, ibz_x, ibz_g, phase_k) = _eval_x_and_grams(
        rows, lattice, u, psi_pack, plan=plan, g_bounds=g_bounds, c_axes=c_axes,
        stream_k=stream_k, nb=nb, ns=ns, shard_k=shard_k, nk=nk,
        ibz_meta=ibz_meta, perm_k=perm_k, inv_perm_k=inv_perm_k,
        hoist_x=hoist_x, hoist_grams=hoist_grams, m_logical=m_logical, bud=bud,
        shard_ng=shard_ng, use_ub=use_ub, use_kc=use_kc)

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

        def _ub_q_step(gb_acc, a):
            if use_kc:
                ub_q, qv_q, eq_q, w_q, g_q, gd_q = a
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
                bm_q, bdm_q = y_q.T, jnp.zeros_like(y_q.T)
            elif ub_mode == 1:
                bm_q = bdm_q = y_q.T
            else:
                bm_q, bdm_q = y_q[:ub_npr].T, y_q[ub_npr:].T
            if use_lr_reynolds:
                cv_q, cx_q, a_q, u_q, qtr_q, bb_q, bdb_q = _solve_adjoint(
                    g_q, gd_q, bm_q, bdm_q, w_q * wv, w_q * wx, ridge_rel, m_logical=m_logical, return_factors=True)
                q_out = (a_q, u_q, qtr_q)
            else:
                cv_q, cx_q, q_q, qd_q, bb_q, bdb_q = _solve_adjoint(
                    g_q, gd_q, bm_q, bdm_q, w_q * wv, w_q * wx, ridge_rel, m_logical=m_logical)
                q_out = jnp.stack([q_q, qd_q], axis=0)
            bar_ch = (bb_q.T if ub_mode == 0
                      else ((bb_q + bdb_q).T if ub_mode == 1 else jnp.concatenate([bb_q.T, bdb_q.T], axis=0)))
            gb_q = _en.pull_bloch_nufft(
                ub_q, qv_q, u, bar_ch, x_val=y_q, scale=1.0, w=ub_w, beta=ub_beta, chunk_bytes=chunk_bytes,
                weights=ub_weights, ek=eq_q)
            return gb_acc + gb_q, (w_q * cv_q, w_q * cx_q, q_out)

        ub_in = ((u_b_loc, q_vecs_ub, eq_ub, w, pre_g[0], pre_g[1])
                 if use_kc else (u_b_loc, q_vecs_ub, eq_ub, w, kq))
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
        nk_loc = int(x_loc.shape[0])
        need_ng_sync = bool(shard_ng and c_axes)
        z_grad = jnp.zeros((m, 3), jnp.float64)
        ng_l = int(psi_pack[0].shape[3])
        pull_bytes = (2 * ng_l * m + nb * ns * m) * 16 + (ns * m) ** 2 * 16
        pull_saturates = (nb * ns * m >= 512 * 512) or (nb * ns * ng_l * m >= 10**10)
        ag_blk = (1 if (ns * m >= 2048)
                  else max(1, min(nk_loc, int(0.08 * bud) // max(1, ((ns * m) ** 2 + nb * ns * m) * 16))))
        if ibz_meta is not None:
            k_to_ibz, _, _, _, is_trs_k, d_spin_k = ibz_meta
            bx_tot = _fold_xb_to_parents(
                xb_pull, x_loc, k_to_ibz, inv_perm_k, phase_k, d_spin_k, is_trs_k, bud)
            bar_x = _vmap_or_scan_tiles(
                lambda a: _apply_gram_bars(a[0], a[1], plan, xb_k=a[2], canonical=True),
                (bg_tot, x_loc, bx_tot), nk_loc, ag_blk)
            if need_ng_sync:
                bar_x = ordered_psum(bar_x, c_axes)
        else:
            if shard_k and c_axes:
                bg_pad = bg_tot if nk_pad == nk else jnp.pad(bg_tot, ((0, nk_pad - nk),) + ((0, 0),) * (bg_tot.ndim - 1))
                bg_loc = ordered_psum_scatter(bg_pad, c_axes, scatter_dimension=0, tiled=True)
            else:
                bg_loc = bg_tot
            bar_x = _vmap_or_scan_tiles(
                lambda a: _apply_gram_bars(a[0], a[1], plan, xb_k=a[2], canonical=True),
                (bg_loc, x_loc, xb_pull), nk_loc, ag_blk)
        grad_g = _pull_psi_batch(bar_x, psi_pack, tables, ek, g_bounds, pull_saturates, pull_bytes, bud, z_grad)
    else:
        grad_g = _gram_adjoint_pull(
            u, psi_pack, x_loc, x_src, g_src, xb_pull, qqd_use, kq_t, kinv_t, plan,
            tables=tables, ek=ek, g_bounds=g_bounds, stream_k=stream_k,
            ibz=ibz_full, ibz_x=ibz_x, ibz_g=ibz_g, orbit_grad=orbit_grad,
            budget=bud, shard_ng=shard_ng, c_axes=c_axes)

    grad = grad_g if grad_b is None else (grad_g + grad_b)
    cap_v, cap_x, grad = _pack_ordered_psum(jnp.sum(cv), jnp.sum(cx), grad, c_axes)
    j_v = 1.0 - cap_v / norm_v
    j_x = (1.0 - cap_x / norm_x) if plan.no > 0 else jnp.zeros_like(j_v)
    return 0.5 * (j_v + j_x), j_v, j_x, grad


def _band_caps_body(rows, lattice, psi_pack, kq, c_kf, w, *,
                    plan: _WindowPlan, ridge_rel: float, g_bounds, c_axes, stream_k: bool,
                    nb: int, ns: int, shard_k: bool = False, nk: int = 0,
                    ibz_meta=None, perm_k=None, inv_perm_k=None,
                    hoist_x: bool = True, hoist_grams: bool = True,
                    m_logical=None, budget: int = 1 << 34, shard_ng: bool = False):
    """Forward-only mesh-sharded exchange sums ``(n_k, L, 3) float64`` (zero backward/adjoint overhead)."""
    u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)[None, :]
    bud = int(budget)
    _, _, x_src, g_src, _, _, _, ibz_x, ibz_g, _ = _eval_x_and_grams(
        rows, lattice, u, psi_pack, plan=plan, g_bounds=g_bounds, c_axes=c_axes,
        stream_k=stream_k, nb=nb, ns=ns, shard_k=shard_k, nk=nk,
        ibz_meta=ibz_meta, perm_k=perm_k, inv_perm_k=inv_perm_k,
        hoist_x=hoist_x, hoist_grams=hoist_grams, m_logical=m_logical, bud=bud,
        shard_ng=shard_ng, use_ub=False, use_kc=False)
    nq_loc, nk_q = kq.shape
    nl = plan.left[1] - plan.left[0]
    if plan.no == 0:
        return jnp.zeros((nk_q, nl, 3), jnp.float64)

    def _one_q(acc, qa):
        kq_r, c_q, w_q = qa
        g_q, _, bm_q, _, _, _ = _q_forward(
            x_src, g_src, kq_r, c_q, plan, stream_k=stream_k, ibz_x=ibz_x, ibz_g=ibz_g,
            cache_t=False, budget=bud, skip_gram=False)
        a_q = _solve_a_only(g_q, bm_q, ridge_rel, m_logical=m_logical)
        return acc + w_q * _band_caps(x_src, kq_r, c_q, a_q, plan, ibz_x=ibz_x, budget=bud), None

    z_caps = jnp.zeros((nk_q, nl, 3), jnp.float64)
    if nq_loc == 1:
        caps_loc, _ = _one_q(z_caps, (kq[0], c_kf[0], w[0]))
    else:
        caps_loc, _ = lax.scan(_one_q, z_caps, (kq, c_kf, w))
    return ordered_psum(caps_loc, c_axes) if c_axes else caps_loc


def _prepare_objective(problem: RefineProblem, tbl: IBZKTable | None, perm_res, m_pad: int,
                       mesh, plan: _WindowPlan, kq_d, c_kf_d, w_d,
                       n_q: int, nk: int, nk_pad: int, nb: int, ns: int, ng: int, budget: int, *,
                       shard_mode: str, stream_k, orbit_grad: bool,
                       use_ub, use_kconv, expected_evals: int):
    """Resolve full-BZ/IBZ/U_b/kconv policy and stage device packs once (zero WFN re-reads)."""
    n_dev = int(mesh.devices.size)
    use_ibz = (tbl is not None) and (perm_res is not None)
    live_np = np.asarray(problem.live, dtype=bool)
    miller_np = np.asarray(problem.miller, dtype=np.int32)
    g_bounds = _g_bounds_from_miller(miller_np, live_np)
    npr = int(c_kf_d.shape[4])
    nl = plan.left[1] - plan.left[0]
    nb_r = plan.right[1] - plan.right[0]

    # 1. Stage psi_pack FIRST so _IBZ_PSI_CACHE / _RESIDENT / _RESIDENT_K is hot before _ub_grids_cached!
    if use_ibz:
        perms, (perm_u_d, gq_ok) = perm_res
        mode = "q"
        shard_ng = (n_dev > 1) and (ng >= 4 * n_dev)
        psi_pack, meta_dev = _ibz_psi_resident(problem, tbl, mesh, g_bounds, shard_ng=shard_ng)
        stream_now = _should_stream_k(tbl.nk_ibz, plan.n_u, ns, m_pad, budget, stream_k=stream_k)
    else:
        perms = meta_dev = perm_u_d = None
        gq_ok = False
        psi_bytes = nk * nb * ns * ng * 16 + int(miller_np.nbytes)
        mode = _choose_shard_mode(shard_mode, n_dev, n_q, nk, psi_bytes, budget, ng=ng)
        shard_ng = False
        if mode == "q":
            psi_pack, g_bounds, _ = _resident(problem, mesh)
        else:
            psi_pack, g_bounds, _ = _resident_k_sharded(problem, mesh, nk_pad)
        stream_now = _should_stream_k(nk, plan.n_u, ns, m_pad, budget, stream_k=stream_k)

    # 2. Check U_b eligibility (reuses hot GPU psi cache: zero WFN re-reads!)
    ub_entry = None
    if use_ub is not False:
        kq_np = np.asarray(problem.kq, dtype=np.int32)
        sel = np.concatenate([np.arange(n_q), np.zeros((-n_q) % n_dev, np.int64)])
        ub_meta = _ub_q_meta(problem.kpts, kq_np[sel], miller_np, live_np)
        if ub_meta is not None and _should_use_ub(
                nk, n_q, n_dev, nb_r, nl, ns, ng, npr, plan.no, m_pad, ub_meta[2], budget,
                use_ub=use_ub, expected_evals=expected_evals):
            ub_entry = _ub_grids_cached(
                problem, c_kf_d, kq_d, w_d, plan, mesh, budget, tbl=(tbl if use_ibz else None))

    # 3. Check Mode 1+7/2 kconv eligibility
    kgrid_info = _detect_regular_kgrid(problem.kpts, problem.kq) if use_kconv is not False else None
    kc_entry = None
    if _should_use_kconv(
            kgrid_info, n_q, nk, nk_pad, plan.n_u, ns, m_pad, stream_now, (mode == "k"),
            use_ibz, gq_ok, bool(orbit_grad), budget, use_kconv=use_kconv, n_dev=n_dev,
            nk_par=(tbl.nk_ibz if use_ibz else None)):
        kc_entry = _kconv_plan_cached(
            problem, (tbl if use_ibz else None), mesh, plan, ns, m_pad, npr,
            bool(orbit_grad) if use_ibz else False, gq_ok, budget=budget)

    if use_ibz:
        c_use = None if ub_entry is not None else _ibz_c_rotated(problem, tbl, c_kf_d, kq_d, mesh)
        hoist_x = (ub_entry is None) and ((nk * nb * ns * m_pad * 16) <= int(_X_HOIST_HBM_FRACTION * budget))
        hoist_grams = ((kc_entry is None) and (not stream_now)
                       and ((nk * plan.n_u * (ns * m_pad) ** 2 * 16) <= int(_GRAM_HBM_FRACTION * budget)))
        kc_pack = (kc_entry[0][0], kc_entry[0][1], perm_u_d) if kc_entry is not None else None
    else:
        c_use = None if ub_entry is not None else c_kf_d
        hoist_x = hoist_grams = False
        kc_pack = None if kc_entry is None else kc_entry[0]

    return dict(
        use_ibz=use_ibz, mode=mode, g_bounds=g_bounds, shard_ng=shard_ng,
        psi_pack=psi_pack, meta_dev=meta_dev, perms=perms, c_use=c_use,
        ub_pack=(None if ub_entry is None else ub_entry[0]),
        ub_static=(None if ub_entry is None else ub_entry[1]),
        kc_pack=kc_pack,
        kc_static=(None if kc_entry is None else kc_entry[1]),
        stream_now=stream_now, hoist_x=hoist_x, hoist_grams=hoist_grams,
    )


def _layer2_specs(mesh, st: dict):
    """Build ``shard_map`` input specs & dynamic argument tuple for optional ``(c, ub, kc)`` packs."""
    axes = tuple(mesh.axis_names)
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    has_c = st["c_use"] is not None
    has_ub = st["ub_pack"] is not None
    has_kc = st["kc_pack"] is not None
    specs: list = []
    args: list = []
    if has_c:
        specs.append(by_all)
        args.append(st["c_use"])
    if has_ub:
        specs.append((by_all, by_all, rep, rep))
        args.append(st["ub_pack"])
    if has_kc:
        specs.append(((by_all,) * 9, (rep,) * 11, rep) if st["use_ibz"] else ((by_all,), (rep,) * 9))
        args.append(st["kc_pack"])
    return (has_c, has_ub, has_kc), tuple(specs), tuple(args)


def _unpack_layer2(extra, flags):
    has_c, has_ub, has_kc = flags
    pos = 0
    c_val = extra[pos] if has_c else None
    pos += int(has_c)
    ub_val = extra[pos] if has_ub else None
    pos += int(has_ub)
    kc_val = extra[pos] if has_kc else None
    return c_val, ub_val, kc_val


def _program_objective(mesh, nk: int, nk_pad: int, plan: _WindowPlan, ridge_rel: float,
                       nb: int, ns: int, chunk_bytes: int, budget: int, orbit_grad: bool,
                       st: dict, flags, ex_specs):
    """Unified cached jitted mesh program for :func:`value_and_grad` (IBZ / full-BZ, q/k, U_b, Mode 1+7/2)."""
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    use_ibz = bool(st["use_ibz"])
    do_ng = bool(use_ibz and st["shard_ng"] and c_axes)
    kc_key = None if st["kc_static"] is None else st["kc_static"][:5]
    key = (
        "obj", use_ibz, st["mode"], mesh, int(nk), int(nk_pad), plan, float(ridge_rel),
        tuple(st["g_bounds"]), bool(st["stream_now"]), bool(st["hoist_x"]), bool(st["hoist_grams"]),
        bool(orbit_grad), int(nb), int(ns), int(chunk_bytes), int(budget), do_ng,
        st["ub_static"], kc_key, flags,
    )
    fn = _PROGRAMS.get(key)
    if fn is not None:
        return fn
    if len(_PROGRAMS) >= 16:
        _PROGRAMS.clear()
    kw = dict(
        plan=plan, ridge_rel=ridge_rel, g_bounds=st["g_bounds"], c_axes=c_axes,
        stream_k=st["stream_now"], nb=nb, ns=ns, chunk_bytes=chunk_bytes, budget=budget,
        ub_static=st["ub_static"], kc_static=st["kc_static"],
    )
    if use_ibz:
        psi_spec = ((PartitionSpec(None, None, None, axes), PartitionSpec(None, axes, None),
                     PartitionSpec(None, axes), rep) if do_ng else (rep,) * 4)
        kw.update(hoist_x=st["hoist_x"], hoist_grams=st["hoist_grams"], orbit_grad=bool(orbit_grad),
                  shard_ng=do_ng)

        def _body_ibz(rows, lat, psi, meta, pk, ipk, kq, kinv, w, ml, *extra):
            c_v, ub_v, kc_v = _unpack_layer2(extra, flags)
            return _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c_v, w, ibz_meta=meta, perm_k=pk, inv_perm_k=ipk,
                m_logical=ml, ub_pack=ub_v, kc_pack=kc_v, **kw)

        base_specs = (rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, rep)
        fn = jax.jit(shard_map(
            _body_ibz, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep,) * 4, check_vma=False))
    elif st["mode"] == "q":
        def _body_q(rows, lat, psi, kq, kinv, w, ml, *extra):
            c_v, ub_v, kc_v = _unpack_layer2(extra, flags)
            return _objective_body(
                rows, lat, psi, kq, kq.T, kinv.T, c_v, w, m_logical=ml, ub_pack=ub_v, kc_pack=kc_v, **kw)

        base_specs = (rep, rep, (rep,) * 4, by_all, by_all, by_all, rep)
        fn = jax.jit(shard_map(
            _body_q, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep,) * 4, check_vma=False))
    else:
        def _body_k(rows, lat, psi, kq, kqt, kinvt, w, ml, *extra):
            c_v, ub_v, kc_v = _unpack_layer2(extra, flags)
            return _objective_body(
                rows, lat, psi, kq, kqt, kinvt, c_v, w, shard_k=True, nk=nk, nk_pad=nk_pad,
                m_logical=ml, ub_pack=ub_v, kc_pack=kc_v, **kw)

        base_specs = (rep, rep, (by_all,) * 4, by_all, by_all, by_all, by_all, rep)
        fn = jax.jit(shard_map(
            _body_k, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=(rep,) * 4, check_vma=False))
    _PROGRAMS[key] = fn
    return fn


def _program_full(mesh, nk: int, nk_pad: int, plan: _WindowPlan, ridge_rel: float, g_bounds,
                  shard_mode: str, stream_k: bool, nb: int, ns: int, *,
                  padded: bool = False, budget: int | None = None):
    """Thin test-compatibility shim for direct full-BZ ``(rows, lat, psi, ..., c, w[, ml])`` calls."""
    bud = _rank_hbm_budget_bytes(mesh) if budget is None else int(budget)
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    kw = dict(plan=plan, ridge_rel=ridge_rel, g_bounds=g_bounds, c_axes=c_axes, stream_k=stream_k,
              nb=nb, ns=ns, budget=bud)
    if shard_mode == "q":
        fn = lambda r, l, p, kq, ki, c, w, *ml: _objective_body(
            r, l, p, kq, kq.T, ki.T, c, w, m_logical=(ml[0] if ml else None), **kw)
        specs = (rep, rep, (rep,) * 4, by_all, by_all, by_all, by_all) + ((rep,) if padded else ())
    else:
        fn = lambda r, l, p, kq, kqt, kit, c, w, *ml: _objective_body(
            r, l, p, kq, kqt, kit, c, w, shard_k=True, nk=nk, nk_pad=nk_pad,
            m_logical=(ml[0] if ml else None), **kw)
        specs = (rep, rep, (by_all,) * 4, by_all, by_all, by_all, by_all, by_all) + ((rep,) if padded else ())
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=specs, out_specs=(rep,) * 4, check_vma=False))


def _program_ibz(mesh, plan: _WindowPlan, ridge_rel: float, g_bounds,
                 stream_k: bool, hoist_x: bool, hoist_grams: bool, orbit_grad: bool,
                 nb: int, ns: int, *, padded: bool = False, budget: int | None = None,
                 shard_ng: bool = False):
    """Thin test-compatibility shim for direct IBZ ``(rows, lat, psi, meta, pk, ipk, kq, kinv, c, w[, ml])`` calls."""
    bud = _rank_hbm_budget_bytes(mesh) if budget is None else int(budget)
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    do_ng = bool(shard_ng and c_axes)
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    psi_spec = ((PartitionSpec(None, None, None, axes), PartitionSpec(None, axes, None), PartitionSpec(None, axes), rep)
                if do_ng else (rep,) * 4)
    kw = dict(plan=plan, ridge_rel=ridge_rel, g_bounds=g_bounds, c_axes=c_axes, stream_k=stream_k,
              nb=nb, ns=ns, hoist_x=hoist_x, hoist_grams=hoist_grams, orbit_grad=orbit_grad,
              budget=bud, shard_ng=do_ng)
    fn = lambda r, l, p, mt, pk, ipk, kq, ki, c, w, *ml: _objective_body(
        r, l, p, kq, kq.T, ki.T, c, w, ibz_meta=mt, perm_k=pk, inv_perm_k=ipk,
        m_logical=(ml[0] if ml else None), **kw)
    specs = (rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, by_all) + ((rep,) if padded else ())
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=specs, out_specs=(rep,) * 4, check_vma=False))


def _eval_band_caps(problem: RefineProblem, tbl: IBZKTable | None, st: dict, rows_d, lat_d, m_logical_d,
                    kq_d, c_kf_d, w_d, *, mesh, plan: _WindowPlan, nk: int, nb: int, ns: int, m_pad: int,
                    budget: int) -> np.ndarray:
    """Evaluate forward-only ``band_caps (n_k, L, 3)`` reusing staged ``st`` and cached ``_q_side``."""
    axes = tuple(mesh.axis_names)
    c_axes = axes if int(mesh.devices.size) > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)
    use_ibz = bool(st["use_ibz"])
    do_ng = bool(use_ibz and st["shard_ng"] and c_axes)
    hoist_x = use_ibz and ((nk * nb * ns * m_pad * 16) <= int(_X_HOIST_HBM_FRACTION * budget))
    hoist_g = (use_ibz and (not st["stream_now"])
               and ((nk * plan.n_u * (ns * m_pad) ** 2 * 16) <= int(_GRAM_HBM_FRACTION * budget)))
    c_caps = _ibz_c_rotated(problem, tbl, c_kf_d, kq_d, mesh) if use_ibz else c_kf_d
    key = (
        use_ibz, st["mode"], mesh, int(nk), plan, float(problem.ridge_rel),
        tuple(st["g_bounds"]), bool(st["stream_now"]), bool(hoist_x), bool(hoist_g),
        int(nb), int(ns), int(budget), do_ng,
    )
    prog = _BAND_CAPS_PROGRAMS.get(key)
    if prog is None:
        if len(_BAND_CAPS_PROGRAMS) >= 8:
            _BAND_CAPS_PROGRAMS.clear()
        kw = dict(plan=plan, ridge_rel=float(problem.ridge_rel), g_bounds=st["g_bounds"], c_axes=c_axes,
                  stream_k=st["stream_now"], nb=nb, ns=ns, budget=budget)
        if use_ibz:
            psi_spec = ((PartitionSpec(None, None, None, axes), PartitionSpec(None, axes, None),
                         PartitionSpec(None, axes), rep) if do_ng else (rep,) * 4)
            prog = jax.jit(shard_map(
                lambda r, l, p, mt, pk, ipk, kq, c, w, ml: _band_caps_body(
                    r, l, p, kq, c, w, ibz_meta=mt, perm_k=pk, inv_perm_k=ipk,
                    hoist_x=hoist_x, hoist_grams=hoist_g, m_logical=ml, shard_ng=do_ng, **kw),
                mesh=mesh, in_specs=(rep, rep, psi_spec, (rep,) * 6, rep, rep, by_all, by_all, by_all, rep),
                out_specs=rep, check_vma=False))
        else:
            is_k = st["mode"] == "k"
            psi_spec = (by_all,) * 4 if is_k else (rep,) * 4
            prog = jax.jit(shard_map(
                lambda r, l, p, kq, c, w, ml: _band_caps_body(
                    r, l, p, kq, c, w, shard_k=is_k, nk=nk, m_logical=ml, **kw),
                mesh=mesh, in_specs=(rep, rep, psi_spec, by_all, by_all, by_all, rep),
                out_specs=rep, check_vma=False))
        _BAND_CAPS_PROGRAMS[key] = prog

    if use_ibz:
        out_d = prog(rows_d, lat_d, st["psi_pack"], st["meta_dev"], st["perms"][0], st["perms"][1],
                     kq_d, c_caps, w_d, m_logical_d)
    else:
        out_d = prog(rows_d, lat_d, st["psi_pack"], kq_d, c_caps, w_d, m_logical_d)
    return np.asarray(out_d.addressable_data(0), dtype=np.float64)


def band_caps(problem: RefineProblem, rows, lattice, *, mesh,
              shard_mode: str = "auto", ibz: bool = True, ibz_tol: float = 1e-10,
              stream_k="auto") -> np.ndarray:
    """Forward-only exchange sums ``(n_k, L, 3) float64`` at ``u = rows / lattice`` (zero backward/adjoint work)."""
    if shard_mode not in ("auto", "q", "k"):
        raise ValueError(f"shard_mode must be 'auto', 'q', or 'k'; got {shard_mode!r}")
    if stream_k not in ("auto", True, False):
        raise ValueError(f"stream_k must be 'auto', True, or False; got {stream_k!r}")
    rep = NamedSharding(mesh, PartitionSpec())
    n_dev = int(mesh.devices.size)
    budget = _rank_hbm_budget_bytes(mesh)
    rows_np = np.asarray(rows, np.int32)
    lat_np = np.asarray(lattice, np.int32).reshape(3)
    m = int(rows_np.shape[0])
    m_pad = _bucket_m(m)
    rows_pad = rows_np if m_pad == m else np.ascontiguousarray(np.pad(rows_np, ((0, m_pad - m), (0, 0))))
    nk = len(problem.live)
    nk_pad = -(-nk // n_dev) * n_dev
    plan = _window_plan(problem.left, problem.right, problem.n_occ)
    kq_d, _, _, _, c_kf_d, w_d, n_q = _q_side(problem, mesh)
    rows_d = device_put_process_local(rows_pad, rep)
    lat_d = device_put_process_local(lat_np, rep)
    m_logical_d = device_put_process_local(np.int32(m), rep)
    nb, ns, ng = _psi_shape_cached(problem)
    tbl = _get_ibz_table(problem, ibz_tol) if ibz else None
    perm_res = (_ibz_perms_and_uniq_dev(tbl, rows_np.astype(np.float64) / lat_np.astype(np.float64)[None, :],
                                        mesh, m_pad=m_pad)
                if tbl is not None else None)
    st = _prepare_objective(
        problem, tbl, perm_res, m_pad, mesh, plan, kq_d, c_kf_d, w_d,
        n_q, nk, nk_pad, nb, ns, ng, budget, shard_mode=shard_mode,
        stream_k=stream_k, orbit_grad=False, use_ub=False, use_kconv=False, expected_evals=1)
    return _eval_band_caps(
        problem, tbl, st, rows_d, lat_d, m_logical_d, kq_d, c_kf_d, w_d,
        mesh=mesh, plan=plan, nk=nk, nb=nb, ns=ns, m_pad=m_pad, budget=budget)


def value_and_grad(problem: RefineProblem, rows, lattice, *, mesh,
                   shard_mode: str = "auto", ibz: bool = True, ibz_tol: float = 1e-10,
                   stream_k="auto", orbit_grad: bool = False,
                   use_ub="auto", use_kconv="auto",
                   expected_evals: int = 1) -> RefineValue:
    """``J`` (Eq. 5), ``J_v``, ``J_x``, ``dJ/du (N, 3)``, and ``band_caps (n_k, L, 3)`` at ``u = rows / lattice``.

    ``rows (N, 3)`` integers in ``[0, lattice_a)``; ``lattice`` the 3 extents; ``mesh`` the runtime's
    mesh (q sharded over all of its axes by name).  Every rank gets bitwise the same numbers.
    """
    if shard_mode not in ("auto", "q", "k"):
        raise ValueError(f"shard_mode must be 'auto', 'q', or 'k'; got {shard_mode!r}")
    if stream_k not in ("auto", True, False):
        raise ValueError(f"stream_k must be 'auto', True, or False; got {stream_k!r}")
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
    perm_res = (_ibz_perms_and_uniq_dev(tbl, rows_np.astype(np.float64) / lat_np.astype(np.float64)[None, :],
                                        mesh, m_pad=m_pad)
                if tbl is not None else None)
    st = _prepare_objective(
        problem, tbl, perm_res, m_pad, mesh, plan, kq_d, c_kf_d, w_d,
        n_q, nk, nk_pad, nb, ns, ng, budget, shard_mode=shard_mode,
        stream_k=stream_k, orbit_grad=bool(orbit_grad),
        use_ub=use_ub, use_kconv=use_kconv, expected_evals=int(expected_evals))

    flags, ex_specs, ex_args = _layer2_specs(mesh, st)
    prog = _program_objective(
        mesh, nk, nk_pad, plan, float(problem.ridge_rel), nb, ns,
        chunk_bytes, budget, bool(orbit_grad), st, flags, ex_specs)
    if st["use_ibz"]:
        out = prog(rows_d, lat_d, st["psi_pack"], st["meta_dev"], st["perms"][0], st["perms"][1],
                   kq_d, kinv_d, w_d, m_logical_d, *ex_args)
    elif st["mode"] == "q":
        out = prog(rows_d, lat_d, st["psi_pack"], kq_d, kinv_d, w_d, m_logical_d, *ex_args)
    else:
        out = prog(rows_d, lat_d, st["psi_pack"], kq_d, kq_t_d, kinv_t_d, w_d, m_logical_d, *ex_args)
    j, j_v, j_x, grad = (np.asarray(o.addressable_data(0)) for o in out)
    caps = _eval_band_caps(
        problem, tbl, st, rows_d, lat_d, m_logical_d, kq_d, c_kf_d, w_d,
        mesh=mesh, plan=plan, nk=nk, nb=nb, ns=ns, m_pad=m_pad, budget=budget)
    return RefineValue(float(j), float(j_v), float(j_x), grad[:m].astype(np.float64), caps)


def refine_points_device_accelerated(problem: RefineProblem, rows, lattice, Rinv, tau, avec, *, mesh,
                                     fine_lattice, max_iters: int, stop: tuple[int, float],
                                     multiplicity_precond: bool = True, accept_cap: bool = False,
                                     orbit_grad: bool = True, shard_mode: str = "auto", ibz: bool = True,
                                     ibz_tol: float = 1e-10, stream_k="auto",
                                     use_ub="auto", use_kconv="auto"):
    """Compatibility alias delegating to unified :func:`centroid.refine_descent.refine_points_device`."""
    from .refine_descent import refine_points_device
    return refine_points_device(
        problem, rows, lattice, Rinv, tau, avec, mesh=mesh, fine_lattice=fine_lattice,
        max_iters=max_iters, stop=stop, multiplicity_precond=multiplicity_precond,
        accept_cap=accept_cap, orbit_grad=orbit_grad, shard_mode=shard_mode, ibz=ibz,
        ibz_tol=ibz_tol, stream_k=stream_k, use_ub=use_ub, use_kconv=use_kconv)
