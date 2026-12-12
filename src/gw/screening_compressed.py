"""gw/screening_compressed.py — the high-band operand B_H in O(N^3): compressed chi_H closure.

Route (d) of the campaign's ``oracle/SCREENING_SCALING.md`` behind
``screening_high_band = compressed``.  It returns the same operand as
:mod:`gw.screening_sternheimer` (S4),

    B_H(u) = F^dag (I + K_u)^-1 F,   K_u = -v^1/2 chi_H(iu) v^1/2,   F = v^1/2 Z,   (B1)

without N_v x m sources per (k, q):

(B2) Galerkin closure on W = [Q_F, orth(P_perp K Q_F)] (two Krylov blocks;
     F = Q_F S Vh, the range basis S uses):
         B_H = (S Vh)^dag [(I + W^dag K W)^-1]_{r x r} (S Vh).
(B3) Product ISDF of the sources.  The source of occupied band v at k and
     field b at q lives at k' = k + q (= kvecs[k'] + G0); its cell part
     p(r) = e^{iG0.r} u_vk(r) c_b(r), c_b(r) = sum_G Y(G, b) e^{iG.r} (Y = v^1/2 F),
     is interpolated as p(r) ~ sum_nu xi_{nu,k'}(r) p(r_nu) with one point set
     {r_nu} for every k' and q (``complement_green`` C1, C2).  The orbital
     sources are S_{nu sigma, k'} = Q FFT[xi_nu e_sigma] on the k' sphere.
(B4) Separable kernel: the TRS-paired resolvent of ``gw.high_band_response``,
     R_u(e_h - e_v) = 2(e_h - e_v)/((e_h - e_v)^2 + u^2) ~ sum_s A_s(e_h) B_s(e_v),
     a few SVD terms per frequency, every frequency in one term list.
(B5) Excluded-space propagator between the sources, per k' and term,
     M_s(k') = U^dag Q A_s(H_k') Q U (U an orthonormal basis of span S_k',
     S = U R; Chebyshev on the lifted H, ``solvers.high_band_resolvent``):
     G_s(k') = R^dag M_s R.  One Chebyshev pass per k' for all terms.
(B6) chi in point space with the k sum as a k-grid convolution (C4):
         kappa_u,q(nu, nu') = (n_deg/N_k) sum_{s in u} sum_{sigma sigma'} sum_k
               G~_s(k+q)(nu sigma, nu' sigma') Gocc_s(k)(nu sigma, nu' sigma'),
         G~_s(k') = e^{ik'.r_nu} G_s(k') e^{-ik'.r_nu'},
         Gocc_s(k)(nu sigma, nu' sigma') = sum_v B_s(e_vk) conj(psi_vk sigma(r_nu)) psi_vk sigma'(r_nu'),
         Y^dag K Y' = Yt^dag kappa Yt',  Yt[nu, b] = e^{iq.r_nu} c_b(r_nu)      (fields Y = v^1/2 X)
     with psi_vk(r) = e^{ik.r} u_vk(r) (Bloch phases on the points make the k
     sum a cyclic correlation; the umklapp G0 cancels).
(B7) Back-projection of the first block (K Q_F in D space, exact on the
     output side, streamed over terms and point blocks):
         K X_b(G') = v^1/2(G') (n_deg/N_k) sum_r e^{-i(q+G').r} sum_nu Yt[nu, b] T_q(nu, r),
         T_q(nu, r) = sum_s sum_{sigma sigma'} sum_k gocc_s(k)(r sigma, nu sigma') eta~_s(k+q)(nu sigma', r sigma),
         gocc_s(k)(r sigma, nu sigma') = sum_v B_s(e_vk) conj(psi_vk sigma(r)) psi_vk sigma'(r_nu),
         eta~_s(k')(nu sigma', r sigma) = e^{ik'.(r - r_nu)} [IFFT_o Q A_s(H_k') Q S_{nu sigma'}](r, sigma).

Grid conventions are those of ``gw.high_band_response`` (u_vk ortho-normalised
on the box, sum_r |u|^2 = 1; IFFT_o/FFT_o unitary), so (B6) is exactly
F^dag K F of that module's chi_H when the ISDF is exact (more points than the
rank of the products), and (B7) is exactly its K F.

Cost (N ~ system size; the per-k' and per-q pieces):
  ISDF fit  N_r N_xi N_v per k + N_r N_xi m per wedge q + N_q N_r N_xi per k' (the
            cross-Grams as a direct wedge-q sum, B~_q = 0 off the wedge) + N_xi^3 and
            N_G N_r N_xi per k' (pseudo-inverse, slab DFT to the sphere)      N^3
  Chebyshev p/2 * min(2 N_xi, ns N_G) H-applications per k' (moments)       N^3
  G_s tiles N_s (r^2 + 2 N_xi r) 2 N_xi per k'               N^3
  kappa     N_s N_q (n_occ + 1) (2 N_xi)^2 per k' (direct wedge sum)
  back-proj N_s N_q ns^2 n_occ N_r N_xi per k' + N_u N_q N_xi N_r log N_r per k'
Layout (campaign lane L3, "k'-owner streaming, reduce-only"): every stage after the
points is per k' or a k-sum that is LINEAR in the per-k' objects and ends in a small
output (forms m x m, back-projection D x m per (u, q)); the kappa and back-projection
k-sums are direct sums over (owned k', wedge q), k = k' - q.  Process p reduces its own
block of k' rows (:func:`owned_kprimes`; groups of processes share a row by panels of its
source basis when P > N_k) and ONE all-reduce per pass sums the outputs; the k' of a block
are streamed in chunks under :data:`LAYOUT_BYTES` (M_s, eta, G tiles, back-projection
blocks exist for one chunk), pass 1's M_s waits in host RAM for pass 2.  Per process:
the context (u_occ on the box at every k), the fields, the sources of its own rows, the
forms/back-projection accumulators.  The points: a gauge-invariant sketch, orbit-closed,
pivoted Gram-Schmidt split over the processes' box-point blocks.

Scope: the proof of concept of the campaign (TRS gapped decks, Gamma-centred full k grid),
as ``gw.high_band_response``; the whole context on every process.
"""
from __future__ import annotations

import functools
import math
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from common.log import get_logger
from . import complement_green as cg

log = get_logger(__name__)

_RANGE_RTOL = 1e-12          # source range compression (relative singular value)
_BLOCK_DROP_RTOL = 1e-10     # second Galerkin block (relative to |K Q_F|)


# ═══════════════════════════════════════════════════════════════════════
#  (B4) separable kernel
# ═══════════════════════════════════════════════════════════════════════

def _paired_kernel(eh, ev, u):
    """R_u(e_h - e_v) = 2 d/(d^2 + u^2), d = e_h - e_v (Ry^-1)."""
    d = eh[..., :, None] - ev[None, :]
    return 2.0 * d / (d * d + u * u)


def separable_kernel(e_occ, a, b, freqs, *, rtol=1e-9, n_fit=1024, n_cheb=1024):
    """(B4) Chebyshev rows of A_s on every [a_k, b_k] and the occupied weights B_s.

    Parameters
    ----------
    e_occ : (nk, nocc) float, Ry — occupied energies.
    a, b : (nk,) float, Ry — the excluded-spectrum interval per k (lifted H).
    freqs : sequence of float u >= 0, Ry (z = i u).
    rtol : relative accuracy of the separated kernel (max error / max |R_u|).

    Returns
    -------
    dict with ``coef`` (N_s, nk, p+1) float64 (A_s on each k's interval),
    ``B`` (N_s, nk, nocc) float64, ``freq`` (N_s,) int (index into ``freqs``),
    ``n_terms`` per frequency, ``degree`` p, ``sep_err`` per frequency
    (max error of the truncated separation on the fit nodes, relative).
    """
    from scipy.fft import dct
    e_occ = np.asarray(e_occ, np.float64)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    nk, nocc = e_occ.shape
    ev_all = e_occ.ravel()
    evu, inv = np.unique(np.round(ev_all, 10), return_inverse=True)
    lo, hi = float(a.min()), float(b.max())
    if lo <= float(evu.max()):
        raise ValueError(
            f"GATE high_band_compressed_gap: excluded interval starts at {lo:.6f} Ry, "
            f"at or below the highest occupied energy {evu.max():.6f} Ry")
    x = np.cos(np.pi * (np.arange(n_fit) + 0.5) / n_fit)
    eh = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
    coefs, Bs, fidx, nterms, errs = [], [], [], [], []
    for iu, u in enumerate(freqs):
        Kmat = _paired_kernel(eh, evu, float(u))
        kmax = float(np.abs(Kmat).max())
        _, S, Vh = np.linalg.svd(Kmat, full_matrices=False)
        n = 0
        for n in range(1, len(S) + 1):
            err = float(np.abs(Kmat - (Kmat @ Vh[:n].conj().T) @ Vh[:n]).max()) / kmax
            if err <= rtol:
                break
        nterms.append(n)
        errs.append(err)
        # A_s(e) = sum_j R_u(e - e_vj) conj(Vh[s, j])  (= U S at the fit nodes),
        # B_s(e_vj) = Vh[s, j]:  sum_s A_s B_s = R_u P_V exactly.
        xc = np.cos(np.pi * (np.arange(n_cheb) + 0.5) / n_cheb)
        lam = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * xc[None, :]      # (nk, n_cheb)
        A = np.einsum("kcj,sj->skc", _paired_kernel(lam, evu, float(u)), Vh[:n].conj())
        c = dct(A.real, type=2, axis=-1) / n_cheb + 1j * dct(A.imag, type=2, axis=-1) / n_cheb
        c[..., 0] *= 0.5
        coefs.append(c)
        Bs.append(Vh[:n][:, inv].reshape(n, nk, nocc))
        fidx += [iu] * n
    coef = np.concatenate(coefs, 0)
    if np.abs(coef.imag).max() > 1e-12 * np.abs(coef).max():
        raise ValueError("separable_kernel: complex A_s rows (the paired kernel is real)")
    coef = coef.real
    B = np.concatenate(Bs, 0)
    if np.abs(B.imag).max() > 1e-12:
        raise ValueError("separable_kernel: complex B_s (the paired kernel is real)")
    B = B.real
    scale = max(float(np.abs(_paired_kernel(eh, evu, float(u))).max()) for u in freqs)
    tail = np.abs(coef).max(axis=(0, 1))
    keep = np.nonzero(tail > 0.1 * rtol * scale)[0]
    p = int(keep.max()) if keep.size else 0
    if p > n_cheb - 64:
        raise ValueError(f"separable_kernel: Chebyshev degree {p} reaches the sampling "
                         f"limit {n_cheb}; raise n_cheb")
    return dict(coef=coef[..., :p + 1], B=B, freq=np.asarray(fidx, int),
                n_terms=nterms, degree=p, sep_err=errs)


# ═══════════════════════════════════════════════════════════════════════
#  Grid / k-grid bookkeeping
# ═══════════════════════════════════════════════════════════════════════

def kgrid_tables(kvecs):
    """Gamma-centred k grid of the context's full-zone list.

    Returns ``(kgrid, gidx, order, refl_order)``: ``gidx[k]`` the C-order grid
    index of k; ``order[g]`` the list index at grid index g; ``refl_order[g]``
    the list index of -k(g) (so ``X[refl_order]`` is X(-k) in grid order).
    """
    kv = np.asarray(kvecs, np.float64)
    nk = kv.shape[0]
    kgrid = []
    for ax in range(3):
        vals = np.unique(np.round(np.mod(kv[:, ax], 1.0), 8) % 1.0)
        kgrid.append(len(vals))
    kgrid = tuple(int(n) for n in kgrid)
    n = kv * np.asarray(kgrid)
    if int(np.prod(kgrid)) != nk or np.abs(n - np.rint(n)).max() > 1e-6:
        raise ValueError(
            "GATE high_band_compressed_kgrid: the context's k list is not a full "
            f"Gamma-centred grid (kgrid {kgrid}, nk {nk}); the k sum is a k-grid convolution")
    ni = np.mod(np.rint(n).astype(np.int64), kgrid)
    gidx = np.ravel_multi_index(tuple(ni.T), kgrid)
    if len(np.unique(gidx)) != nk:
        raise ValueError("GATE high_band_compressed_kgrid: duplicate k on the grid")
    order = np.empty(nk, np.int64)
    order[gidx] = np.arange(nk)
    gm = np.ravel_multi_index(tuple(np.mod(-ni, kgrid).T), kgrid)   # grid index of -k, per k
    refl_order = np.empty(nk, np.int64)
    refl_order[gidx] = order[gm]
    return kgrid, gidx, order, refl_order


def q_grid_index(qvecs, kgrid):
    n = np.asarray(qvecs, np.float64) * np.asarray(kgrid)
    if np.abs(n - np.rint(n)).max() > 1e-6:
        raise ValueError("GATE high_band_compressed_kgrid: a wedge q is not a k-grid vector")
    return np.ravel_multi_index(tuple(np.mod(np.rint(n).astype(np.int64), kgrid).T), kgrid)


def _grid_frac(pts, grid):
    return np.stack(np.unravel_index(np.asarray(pts), tuple(grid)), -1) / np.asarray(grid, float)


def _box_phase(kfrac, grid):
    """``e^{2 pi i k.r}`` on the whole box, ``kfrac (n, 3)`` -> ``(n, N_r)``."""
    r = _grid_frac(np.arange(int(np.prod(grid))), grid)
    return np.exp(2j * np.pi * np.asarray(kfrac) @ r.T)


def _sphere_flat(ctx):
    """Flat box index of every k sphere slot (pad slots -> 0, masked), ``(nk, ngkmax)``."""
    arr = ctx["arr"]
    G = np.stack([np.asarray(arr["Gx"]), np.asarray(arr["Gy"]), np.asarray(arr["Gz"])], -1)
    mask = np.asarray(arr["mask"])
    flat = cg.flat_box_index(np.where(mask[..., None], G, 0), ctx["grid"])
    return jnp.asarray(flat), jnp.asarray(mask)


# ═══════════════════════════════════════════════════════════════════════
#  Fields on the density sphere: cells and point values
# ═══════════════════════════════════════════════════════════════════════

def field_cells(Y, flat_q, grid):
    """``c_b(r) = sum_G Y(G, b) e^{iG.r}``: ``Y (D, m)`` -> ``(m, N_r)``."""
    return cg.scatter_to_box(jnp.asarray(Y).T, flat_q, grid).reshape(Y.shape[1], -1)


def field_points(Y, flat_q, grid, q, pts):
    """``Yt[nu, b] = e^{iq.r_nu} c_b(r_nu)``, ``(N_xi, m)``."""
    c = field_cells(Y, flat_q, grid)
    ph = jnp.asarray(cg.point_phase(np.asarray(q)[None], pts, grid)[0])
    return ph[:, None] * c[:, jnp.asarray(pts)].T


def field_set(ys, fields, grid):
    """Per wedge q the fields Y (D_q, m_q) on the density sphere with its Miller rows and
    flat box indices: what the sketch (cells by FFT, one q at a time) and the fit (cells
    on a slab of box rows by a DFT GEMM, :func:`_cells_rows`) read instead of holding
    every q's cells (N_q m N_r) at once."""
    return [dict(Y=jnp.asarray(y), G=jnp.asarray(np.asarray(f["gvecs"]), jnp.float64),
                 flat=_flat_unique(f["gvecs"], grid)) for y, f in zip(ys, fields)]


def _cells_rows(Y, G, rfrac):
    """``c_b(r) = sum_G Y(G, b) e^{iG.r}`` on the box rows ``rfrac (n, 3)`` (crystal):
    ``(m, n)``, a DFT GEMM (same values as :func:`field_cells` up to roundoff)."""
    return (jnp.exp(2j * jnp.pi * (rfrac @ G.T)) @ Y).T


# ═══════════════════════════════════════════════════════════════════════
#  Layout: k'-owner streaming, reduce-only (campaign lane L3)
# ═══════════════════════════════════════════════════════════════════════
#
#  Every stage below is either per k' (fit, sources, range basis, moments,
#  G_s = R^dag M_s R, the vectors eta_s) or a sum over (k', wedge q) pairs,
#  k = k' - q, that is LINEAR in the per-k' objects and ends in a small output
#  (the point-space forms, m x m per (u, q), and the back-projected K X, D x m).
#  So process p reduces its own block of k' rows into those outputs and the
#  only collective of a pass is ONE all-reduce of them; the k' of a block are
#  streamed in chunks, so M_s, eta_s, the G_s tiles and the back-projection
#  blocks exist for one chunk at a time (device memory independent of N_k and
#  of the process count).  Replicated: the high-band context (u_occ on the box),
#  the fields, the points (rank 0's pivots).  Every process runs the same
#  sequence of program shapes (short k' blocks are padded with weight-0 rows,
#  sizes come from one budget agreed across processes): the cross-rank compile
#  agreement of docs/architecture/compilation.md.

def owned_kprimes(nk, world=None, rank=None, group=None):
    """``(slots, weight, member, group)``: the k' rows (list order) this process reduces.

    The processes form ``world // group`` groups of ``group`` consecutive ranks; group
    ``rank // group`` owns a contiguous block of ``ceil(nk / n_groups)`` rows, a short block
    repeating its last row at weight 0 (computed, multiplied by zero) so every process has
    the same slots; ``member = rank % group`` selects the member's panel of the k' source
    basis (:func:`kprime_pass`).  ``group`` None: 1, or ``world // nk`` when there are more
    processes than k' rows (Gamma-only / few-k supercells keep every process busy).
    One process: every row at weight 1, member 0 of 1.
    """
    from common.collectives import process_count, process_rank
    world = process_count() if world is None else int(world)
    rank = process_rank() if rank is None else int(rank)
    g = (max(1, world // int(nk)) if group is None else int(group))
    if world % g:
        raise ValueError(f"GATE high_band_compressed_group: {world} processes do not split into "
                         f"groups of {g}")
    n_groups = world // g
    gid, member = rank // g, rank % g
    per = -(-int(nk) // n_groups)
    rows = np.arange(gid * per, min(int(nk), (gid + 1) * per))
    pad = per - rows.size
    fill = rows[-1] if rows.size else 0
    slots = np.concatenate([rows, np.full(pad, fill, np.int64)]).astype(np.int64)
    weight = np.concatenate([np.ones(rows.size), np.zeros(pad)])
    return slots, weight, member, g


def _group_override():
    """Debug (lane L3 A/B): ``LORRAX_L3_GROUP`` processes per k' row (default: automatic)."""
    import os
    v = os.environ.get("LORRAX_L3_GROUP", "")
    return int(v) if v else None


def _allreduce(x, mesh):
    """Sum over processes, host array on every process (one psum; P = 1: identity)."""
    from common.collectives import process_count, psum_replicate
    x = np.asarray(x)
    if process_count() <= 1:
        return x
    if mesh is None:
        raise ValueError("GATE high_band_compressed_mesh: a multi-process run needs the "
                         "run's mesh for the reduction of the k' partial sums")
    return psum_replicate(x, mesh)


def _agree(x, op):
    """``op`` (np.min / np.max / np.all) of a host scalar or array over processes."""
    if jax.process_count() <= 1:
        return x
    from common.collectives import all_gather_processes
    return op(all_gather_processes(np.asarray(x)), axis=0)


def _peak_gib():
    """This process's device peak (GiB) so far; nan without memory statistics."""
    try:
        return jax.local_devices()[0].memory_stats()["peak_bytes_in_use"] / 2 ** 30
    except Exception:                                       # noqa: BLE001
        return float("nan")


def _agreed_budget():
    """The high-band device budget (80 % of the free pool), the smallest over processes;
    None without memory statistics (CPU)."""
    from . import high_band_response as hbr
    b = hbr._device_budget(None)
    if b is None:
        return None
    return float(_agree(np.array(b), np.min))


def k_minus_q_rows(ctx):
    """``(nk, nq)`` list index of the grid point k' - q for every k' and wedge q."""
    kgrid, gidx, order, _ = kgrid_tables(ctx["kvecs"])
    qg = q_grid_index(ctx["qvecs"], kgrid)
    gk = np.stack(np.unravel_index(gidx, kgrid), -1)
    gq = np.stack(np.unravel_index(qg, kgrid), -1)
    d = np.mod(gk[:, None, :] - gq[None, :, :], np.asarray(kgrid))
    return order[np.ravel_multi_index(tuple(np.moveaxis(d, -1, 0)), kgrid)]


def _k_subset(ctx, kidx):
    """K's context on the k' rows ``kidx``; the moments plan/executable caches are
    shared with the parent (their keys carry every shape)."""
    from .sigma_high_band import k_subset_context
    sub = k_subset_context(ctx, np.asarray(kidx))
    for key in ("_mom_exec", "_mom_plans"):
        sub[key] = ctx.setdefault(key, {})
    return sub


# ═══════════════════════════════════════════════════════════════════════
#  (B3) points, interpolating vectors, sources
# ═══════════════════════════════════════════════════════════════════════

def _occ_cells(ctx):
    """u_vk(r) as ``(nk, N_r, nocc * ns)`` (ortho normalised)."""
    u = ctx["arr"]["u_occ_r"]
    nk, nocc, ns = u.shape[:3]
    return jnp.moveaxis(u.reshape(nk, nocc * ns, -1), 1, 2)


def select_points(ctx, fset, n_xi, *, seed=11, oversample=32, mesh=None, orbit=None):
    """(C1) points from a gauge-invariant Khatri-Rao sketch of the products, summed over wedge q.

    Column j of the sketch is sum_q [sum_k g_kj e^{iG0.r} rho_k(r, r_j)] [sum_b c_qb(r)
    conj(c_qb(r'_j))], rho_k(r, r') = sum_{v sigma} u_vk sigma(r) conj(u_vk sigma(r')), at random
    box points r_j, r'_j with Gaussian g: a random sample of the product space that is
    INVARIANT under any unitary mixing of the occupied orbitals at a k (degenerate
    multiplets come out of Rayleigh-Ritz in a roundoff-determined gauge) and of the fields
    within a degenerate singular block, so the points depend on the physics, not on the
    gauge (a Gaussian combination of the orbitals themselves picked 329 of 3200 common
    points between two runs of the same deck, L1 2026-12-11).  O(N_r (N_k N_v + m) n_sketch)
    per q.
    ``fset`` : list over wedge q of :func:`field_set` entries; the cells
    c_qb(r) (m_q x N_r) of one q exist at a time.
    ``orbit`` : (N_r,) symmetry-orbit label of every box point
    (``complement_green.box_point_orbits``) — whole orbits are taken, so the
    point set is closed under the run's group; None: every point its own orbit.
    Several processes (``mesh``, one device each): every process builds the sketch
    rows of its own block of box points only and the pivoting runs distributed over
    the blocks (:func:`_pivot_points`, the same pivots as one block).
    Returns the sorted flat box indices (n >= n_xi with orbits).
    """
    rng = np.random.default_rng(seed)
    n_sk = int(n_xi) + oversample
    grid = ctx["grid"]
    uc = _occ_cells(ctx)                                  # (nk, N_r, nocc ns)
    nk, n_r, n_o = uc.shape
    dist = jax.process_count() > 1 and mesh is not None
    nb, b = _point_block(mesh) if dist else (1, 0)
    nc = -(-n_r // nb)
    cols = np.arange(b * nc, min(n_r, (b + 1) * nc))
    cj = jnp.asarray(cols)
    sk = jnp.zeros((cols.size, n_sk), jnp.complex128)
    for iq, fq in enumerate(fset):
        c = field_cells(fq["Y"], fq["flat"], grid)
        G0 = np.asarray(ctx["G0"][iq])                     # (nk, 3) per source k
        ph = jnp.asarray(_box_phase(G0, grid))             # (nk, N_r) e^{iG0.r}
        g = jnp.asarray(rng.standard_normal((nk, n_sk)) + 1j * rng.standard_normal((nk, n_sk)))
        rj = jnp.asarray(rng.integers(0, n_r, n_sk))       # rho_k(., r_j)
        rf = jnp.asarray(rng.integers(0, n_r, n_sk))       # field kernel (., r'_j)
        uj = jnp.conj(uc[:, rj]) * g[:, :, None]           # (nk, n_sk, n_o)
        A = jnp.einsum("kr,kro,kso->rs", ph[:, cj], uc[:, cj], uj)
        sk = sk + A * (c[:, cj].T @ jnp.conj(c[:, rf]))
        del c, A
    return _pivot_points(sk.T, int(n_xi), mesh if dist else None, n_r, nc, orbit)


def _crc(pts):
    """Checksum of a point set (the run log compares layouts by it)."""
    import zlib
    return int(zlib.crc32(np.asarray(pts, np.int64).tobytes()))


def _point_block(mesh):
    """``(n_blocks, block)``: this process's position in the flattened mesh (one device each)."""
    flat = list(mesh.devices.flat)
    mine = [i for i, d in enumerate(flat) if d.process_index == jax.process_index()]
    if len(mine) != 1:
        raise ValueError("GATE high_band_compressed_mesh: want one mesh device per process, "
                         f"this process holds {len(mine)}")
    return len(flat), mine[0]


def _orbit_tables(orbit, n_r):
    """``(orbit_of (N_r,), members (n_orbits, s_max))`` int32, members ascending, -1 padded;
    ``orbit = None``: singletons."""
    if orbit is None:
        return np.arange(n_r, dtype=np.int32), np.arange(n_r, dtype=np.int32)[:, None]
    lab = np.asarray(orbit)
    uniq, oid = np.unique(lab, return_inverse=True)
    order = np.argsort(oid, kind="stable")
    counts = np.bincount(oid, minlength=uniq.size)
    members = -np.ones((uniq.size, int(counts.max())), np.int32)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for o in range(uniq.size):
        members[o, :counts[o]] = order[starts[o]:starts[o] + counts[o]]
    return oid.astype(np.int32), members


_POINTS_FNS = {}


def _pivot_body(Y, base, orbit_of, members, *, n_xi, n_r, nc, axes):
    """Businger-Golub pivoted Gram-Schmidt over whole orbits on one block of box points
    (``complement_green.product_points`` semantics: the orbit holding the largest residual
    norm, all its members in ascending order; norms downdated, the chosen retired).

    ``axes``: mesh axes the blocks are split over (None: one block).  Per pivot the blocks
    exchange their best (norm, index) and the pivot column (one all-gather of n_s + 2
    numbers per block).  Returns ``(piv (n_cap,), count)``.
    """
    n_s = Y.shape[0]
    s_max = members.shape[1]
    n_cap = n_xi + s_max - 1
    idx = base + jnp.arange(nc)
    norms = jnp.where(idx < n_r, jnp.sum(jnp.abs(Y) ** 2, axis=0), -jnp.inf)
    Q = jnp.zeros((n_s, n_cap), Y.dtype)
    piv = jnp.zeros(n_cap, jnp.int32)

    def gather(x):
        return x[None] if axes is None else lax.all_gather(x, axes)

    def cond(st):
        _, _, _, t, queue, qpos = st
        more = (qpos < s_max) & (jnp.take(queue, jnp.minimum(qpos, s_max - 1)) >= 0)
        return ((t < n_xi) | more) & (t < n_cap)

    def step(st):
        Q, norms, piv, t, queue, qpos = st
        il = jnp.argmax(norms)
        more = (qpos < s_max) & (jnp.take(queue, jnp.minimum(qpos, s_max - 1)) >= 0)
        # the best proposal of every block (only read when a new orbit starts)
        best = gather(jnp.stack([norms[il].astype(Y.dtype), (base + il).astype(Y.dtype)]))
        o = jnp.argmax(jnp.real(best[:, 0]))
        p_new = jnp.real(best[o, 1]).astype(jnp.int32)
        queue = jnp.where(more, queue, members[orbit_of[p_new]])
        qpos = jnp.where(more, qpos, 0)
        p = queue[qpos]
        own = (p >= base) & (p < base + nc)
        col = jnp.where(own, Y[:, jnp.clip(p - base, 0, nc - 1)], 0.0)
        y = jnp.sum(gather(col), axis=0)                          # the owner's column
        for _ in range(2):                                        # re-orthogonalise once
            y = y - Q @ (jnp.conj(Q).T @ y)
        y = y / jnp.maximum(jnp.linalg.norm(y), 1e-300)
        Q = Q.at[:, t].set(y)
        norms = norms - jnp.abs(jnp.conj(y) @ Y) ** 2
        norms = jnp.where(idx == p, -jnp.inf, norms)
        return Q, norms, piv.at[t].set(p), t + 1, queue, qpos + 1

    st = (Q, norms, piv, jnp.int32(0), -jnp.ones(s_max, jnp.int32), jnp.int32(s_max))
    _, _, piv, t, _, _ = lax.while_loop(cond, step, st)
    return piv, t


def _pivot_points(Yl, n_xi, mesh, n_r, nc, orbit, *, whole=False):
    """The points of :func:`_pivot_body` (jitted; distributed over ``mesh`` when given).

    ``Yl`` is this process's block of ``nc`` box points (one device per process); with
    ``whole`` it is the whole ``(n_s, N_r)`` sketch and every local device of ``mesh``
    gets its block (one process, several devices: the unit test of the split)."""
    from functools import partial
    orbit_of, members = _orbit_tables(orbit, n_r)
    n_s = int(Yl.shape[0])
    Yl = _pad_axis(Yl, nc, 1)
    if mesh is None:
        key = ("one", n_s, nc, n_xi, members.shape)
        fn = _POINTS_FNS.get(key)
        if fn is None:
            fn = jax.jit(lambda Y, o, m: _pivot_body(Y, 0, o, m, n_xi=n_xi, n_r=n_r, nc=nc,
                                                     axes=None))
            _POINTS_FNS[key] = fn
        piv, t = fn(Yl, jnp.asarray(orbit_of), jnp.asarray(members))
        return np.sort(np.asarray(piv)[:int(t)])
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import put_local_device_shards
    axes = tuple(mesh.axis_names)
    flat = list(mesh.devices.flat)
    nb = len(flat)
    if whole:
        Yl = _pad_axis(Yl, nc * nb, 1)
        local = [(i, d) for i, d in enumerate(flat) if d.process_index == jax.process_index()]
    else:
        local = [(_point_block(mesh)[1], [d for d in flat
                                          if d.process_index == jax.process_index()][0])]
    key = (id(mesh), n_s, nc, n_xi, members.shape)
    fn = _POINTS_FNS.get(key)
    if fn is None:
        def body(Y, base, o, m):
            piv, t = _pivot_body(Y, base[0], o, m, n_xi=n_xi, n_r=n_r, nc=nc, axes=axes)
            return piv[None], t[None]
        fn = jax.jit(shard_map(body, mesh=mesh, in_specs=(P(None, axes), P(axes), P(), P()),
                               out_specs=(P(axes), P(axes)), check_vma=False))
        _POINTS_FNS[key] = fn
    blk = (lambda i: np.asarray(Yl[:, i * nc:(i + 1) * nc])) if whole else (lambda i: Yl)
    Yg = put_local_device_shards((n_s, nc * nb), NamedSharding(mesh, P(None, axes)),
                                 [(d, blk(i)) for i, d in local])
    bg = put_local_device_shards((nb,), NamedSharding(mesh, P(axes)),
                                 [(d, np.array([i * nc], np.int32)) for i, d in local])
    rep = NamedSharding(mesh, P())
    og = put_local_device_shards(orbit_of.shape, rep, [(d, orbit_of) for _, d in local])
    mg = put_local_device_shards(members.shape, rep, [(d, members) for _, d in local])
    piv, t = fn(Yg, bg, og, mg)
    t = int(np.asarray(t.addressable_data(0))[0])
    return np.sort(np.asarray(piv.addressable_data(0))[0][:t])


@jax.jit
def _fit_gram_rows(rows, uc, upts, ph_box_k, ph_pts_k, fset, rfrac, cpts, ph_box_q, ph_pts_q,
                   kmq, ph_box_kp, ph_pts_kp):
    """(B3') the fit cross-Gram F P^dag of the k' rows ``kmq`` stands for, on a slab of grid
    rows, as a direct sum over the wedge q.

    F P^dag_{k'}(r, nu) = sum_q e^{iG0.(r - r_nu)} rho_{k'-q}(r, nu) B_q(r, nu),
    rho_k = sum_{v sigma} u_vk(r) conj(u_vk(r_nu)),  B_q = sum_b c_qb(r) conj(c_qb(r_nu)),
    and with k + q = k' + G0:  e^{iG0.d} = e^{ik.d} e^{iq.d} e^{-ik'.d}  (d = r - r_nu), so
    F P^dag_{k'} = e^{-ik'.d} sum_q rho~_{k'-q} B~_q,  rho~_k = e^{ik.d} rho_k,  B~_q = e^{iq.d} B_q.
    ``kmq (n_kp, nq)`` the list index of k' - q per row and wedge q; ``ph_*_kp`` the
    phases of the rows.  Returns (n_kp, n, N_xi).
    """
    rho = jnp.einsum("kro,kno->krn", uc[:, rows], jnp.conj(upts))
    rho = rho * ph_box_k[:, rows, None] * jnp.conj(ph_pts_k)[:, None, :]
    acc = jnp.zeros((kmq.shape[0],) + rho.shape[1:], rho.dtype)
    for iq in range(len(fset)):
        b = _cells_rows(fset[iq]["Y"], fset[iq]["G"], rfrac[rows]).T @ jnp.conj(cpts[iq])
        acc = acc + rho[kmq[:, iq]] * (b * ph_box_q[iq, rows][:, None]
                                       * jnp.conj(ph_pts_q[iq])[None, :])[None]
    return acc * jnp.conj(ph_box_kp[:, rows, None]) * ph_pts_kp[:, None, :]


@functools.partial(jax.jit, static_argnames=("ns",))
def _sources_q_svd(Sg, psi_L_k, *, ns):
    """(N_xi, ngk) sphere vectors xi_nu -> Q (xi_nu e_sigma), (N_xi ns, ns, ngk)."""
    nxi, ngk = Sg.shape
    S = jnp.zeros((nxi, ns, ns, ngk), jnp.complex128)
    for s in range(ns):
        S = S.at[:, s, s, :].set(Sg)                               # (nu, sigma) -> sigma slot
    S = S.reshape(nxi * ns, ns, ngk)
    ov = jnp.einsum("bsg,jsg->jb", jnp.conj(psi_L_k), S)
    return S - jnp.einsum("jb,bsg->jsg", ov, psi_L_k)


def build_sources(ctx, fset, pts, *, kidx=None, rcond=1e-12, slab_bytes=None):
    """(B3) interpolating vectors of the k' rows ``kidx`` (default: all), mapped to the k'
    spheres, Q-projected, compressed to an orthonormal range basis.

    The least-squares fit Xi_{k'} = (F P^dag)_{k'} (P P^dag)_{k'}^+ (ISDF Hadamard-Gram form)
    with both Grams from :func:`_fit_gram_rows` (a direct wedge-q sum per slab of grid
    rows: N_r N_xi (N_k N_v + N_q m) + n_kp N_q N_r N_xi, no (k', q) pair loop over the box);
    the sphere coefficients S_{k'}(nu, G) = N^-1/2 sum_r Xi_{k'}(r, nu) e^{-iG.r} accumulate
    slab by slab (a DFT GEMM, N_G N_r N_xi per k'), so no k' holds Xi on the whole grid.

    Returns ``U (n_kp, r, ns, ngkmax)``, ``R (n_kp, r, N_xi ns)`` (S = U R per k', rows past a
    k''s rank zero), ``ranks (n_kp,)``; r is the largest rank over every process's rows.
    """
    grid = ctx["grid"]
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    n_r = int(np.prod(grid))
    kidx = np.arange(nk) if kidx is None else np.asarray(kidx, np.int64)
    nkp = int(kidx.size)
    qv = np.asarray(ctx["qvecs"])
    kv = np.asarray(ctx["kvecs"])
    pts = np.asarray(pts)
    nxi = len(pts)
    uc = _occ_cells(ctx)                                           # (nk, N_r, nocc ns)
    pts_j = jnp.asarray(pts)
    upts = uc[:, pts_j]
    rfrac = jnp.asarray(_grid_frac(np.arange(n_r), grid))
    fset = [dict(Y=f["Y"], G=f["G"]) for f in fset]
    cpts = [_cells_rows(f["Y"], f["G"], rfrac[pts_j]) for f in fset]
    ph_box_k = jnp.asarray(_box_phase(kv, grid))
    ph_pts_k = jnp.asarray(cg.point_phase(kv, pts, grid))
    ph_box_q = jnp.asarray(_box_phase(qv, grid))
    ph_pts_q = jnp.asarray(cg.point_phase(qv, pts, grid))
    kmq = jnp.asarray(k_minus_q_rows(ctx)[kidx])
    ops = (uc, upts, ph_box_k, ph_pts_k, fset, rfrac, cpts, ph_box_q, ph_pts_q, kmq,
           ph_box_k[jnp.asarray(kidx)], ph_pts_k[jnp.asarray(kidx)])
    mq = max(int(f["Y"].shape[0]) + int(f["Y"].shape[1]) for f in fset)
    # slab rows independent of the number of rows a process owns: the per-k' arithmetic
    # (and its roundoff, which the pseudo-inverse amplifies) is the same for every layout
    slab_bytes = 0.1 * LAYOUT_BYTES if slab_bytes is None else float(slab_bytes)
    slab = max(1, int(slab_bytes // (16.0 * ((3 * nk + len(fset)) * nxi + mq))))
    # P P^dag per k' (rows = the points), then its pseudo-inverse
    PP = jnp.concatenate([_fit_gram_rows(pts_j[i:i + slab], *ops)
                          for i in range(0, nxi, slab)], axis=1)   # (n_kp, N_xi, N_xi)
    Pinv = jnp.stack([cg.herm_pinv_power(PP[k], -1.0, rcond) for k in range(nkp)])
    del PP
    arr = ctx["arr"]
    G = jnp.stack([arr["Gx"], arr["Gy"], arr["Gz"]], -1).astype(jnp.float64)[jnp.asarray(kidx)]
    mask = arr["mask"][jnp.asarray(kidx)]
    Sg = jnp.zeros((nkp, int(ctx["ngkmax"]), nxi), jnp.complex128)
    for i in range(0, n_r, slab):
        rows = jnp.arange(i, min(n_r, i + slab))
        Xi = _fit_gram_rows(rows, *ops) @ Pinv                                  # (n_kp, n, N_xi)
        E = jnp.exp(-2j * jnp.pi * jnp.einsum("kgi,ri->kgr", G, rfrac[rows]))
        Sg = Sg + (E * mask[:, :, None]) @ Xi
    del Pinv
    Sg = Sg / math.sqrt(n_r)
    psi_L = arr["psi_L"]
    Us, Rs, ranks = [], [], []
    for j, kp in enumerate(kidx):
        S = _sources_q_svd(Sg[j].T, psi_L[int(kp)], ns=ns)
        Sm = S.reshape(S.shape[0], -1).T                           # (ns ngk, N_xi ns)
        Uk, sv, Vh = jnp.linalg.svd(Sm, full_matrices=False)
        sv_h = np.asarray(sv)
        ranks.append(int(np.sum(sv_h > _RANGE_RTOL * sv_h[0])))
        Us.append(Uk)
        Rs.append(sv[:, None] * Vh)
    del Sg
    ranks = np.asarray(ranks)
    rmax = int(_agree(np.array(int(ranks.max())), np.max))     # one padded width everywhere
    ngk = int(ctx["ngkmax"])
    U = jnp.stack([(u[:, :rmax] * (jnp.arange(rmax) < r)[None, :]).T for u, r in zip(Us, ranks)])
    R = jnp.stack([x[:rmax] * (jnp.arange(rmax) < r)[:, None] for x, r in zip(Rs, ranks)])
    return U.reshape(nkp, rmax, ns, ngk), R, ranks


# ═══════════════════════════════════════════════════════════════════════
#  (B5) Chebyshev passes
# ═══════════════════════════════════════════════════════════════════════

@functools.partial(jax.jit, static_argnames=("sphere_tx", "vector_batch"))
def _pass_vectors(U, Ub, coef, a, b, hargs, psi_L, e_L, lam_star, *, sphere_tx, vector_batch):
    """eta_s = Q A_s(H_lift) Q U_b on a column block and M_s[:, :, b] = U^dag eta_s."""
    from solvers.high_band_resolvent import chebyshev_apply
    from . import high_band_response as hbr

    QU = hbr._project(Ub, psi_L)

    def apply_lift(X):
        HX = hbr._h_stack(X, *hargs, sphere_tx=sphere_tx, vector_batch=vector_batch)
        return hbr._lift(X, HX, psi_L, e_L, lam_star)

    eta = chebyshev_apply(apply_lift, QU, a, b, coef)            # (N_s, nk, nb, ns, ngk)
    eta = jax.vmap(lambda x: hbr._project(x, psi_L))(eta)
    M = jnp.einsum("kisg,akjsg->akij", jnp.conj(U), eta)
    return eta, M


@functools.partial(jax.jit, donate_argnums=(0, 1), static_argnames=("axis_eta", "axis_m"))
def _put_block(eta, M, eb, mb, start, *, axis_eta, axis_m):
    eta = jax.lax.dynamic_update_slice_in_dim(eta, eb, start, axis_eta)
    M = jax.lax.dynamic_update_slice_in_dim(M, mb, start, axis_m)
    return eta, M


def propagator_vectors(ctx, U, coef, *, block_bytes=6e9):
    """Pass-1 form: ``(eta (N_s, nk, r, ns, ngk), M (N_s, nk, r, r))``; p H-applications per vector.

    The Chebyshev recurrence runs on column blocks of U (independent columns),
    sized so the block's accumulators fit ``block_bytes``.  ``ctx`` may be a k'
    subset (:func:`_k_subset`); ``coef`` then holds that subset's rows.
    """
    from . import high_band_response as hbr
    arr = ctx["arr"]
    coef = jnp.asarray(coef)
    n_s = int(coef.shape[0])
    nk, r = int(U.shape[0]), int(U.shape[1])
    per_col = 16.0 * nk * int(U.shape[2]) * int(U.shape[3]) * (n_s + 4)
    nb = max(1, min(r, int(block_bytes // per_col)))
    nblk = -(-r // nb)
    nb = -(-r // nblk)
    pad = nblk * nb - r
    Up = jnp.pad(U, ((0, 0), (0, pad), (0, 0), (0, 0))) if pad else U
    eta = jnp.zeros((n_s,) + Up.shape, jnp.complex128)
    M = jnp.zeros((n_s, nk, r, nblk * nb), jnp.complex128)
    for i in range(nblk):
        eb, mb = _pass_vectors(U, Up[:, i * nb:(i + 1) * nb], coef, arr["a"], arr["b"],
                               hbr._h_args(arr), arr["psi_L"], arr["e_L"], arr["lam_star"],
                               sphere_tx=ctx["sphere_tx"], vector_batch=ctx["vector_batch"])
        eta, M = _put_block(eta, M, eb, mb, i * nb, axis_eta=2, axis_m=3)
    if pad:
        eta, M = eta[:, :, :r], M[..., :r]
    return eta, M


def propagator_moments(ctx, U, coef, *, mesh=None, kidx=None, memory_budget=None,
                       vector_batch=None):
    """``M (N_s, n, r, r)`` from Gram moments (doubling: p/2 H-applications per vector).

    ``gw.high_band_response.chebyshev_moments_high`` on the k' rows ``kidx``
    (default: every row of ``ctx``; ``U`` holds exactly those rows, ``coef``
    every row of ``ctx``).  ``mesh``: the rows sharded over the mesh devices
    (K's single-program route, gathered to every process); the closure itself
    passes none (one device per process, k' rows owned per process).
    """
    from . import high_band_response as hbr
    coef = np.asarray(coef)
    if kidx is not None:
        ctx = _k_subset(ctx, kidx)
        coef = coef[:, np.asarray(kidx)]
    M = hbr.chebyshev_moments_high(ctx, U, coef=jnp.asarray(coef), gram=True, mesh=mesh,
                                   memory_budget=memory_budget, vector_batch=vector_batch)
    if mesh is not None and mesh.devices.size > 1:
        from common.collectives import gather_to_host
        M = jnp.asarray(gather_to_host(M))
    return M


def spans_q_space(ctx, ranks, kidx=None):
    """True when every k' source basis U (rows ``kidx``, default all) spans the whole
    excluded space Q_k'.

    Then Q A_s(H) Q U = U M_s exactly (U U^dag = Q on the k' sphere): the
    back-projection needs no vector accumulators (small cells, 2 N_xi >= ns N_G).
    """
    ngk = np.asarray(ctx["arr"]["mask"]).sum(axis=1)
    dim_q = int(ctx["ns"]) * ngk - int(ctx["n_L"])
    if kidx is not None:
        dim_q = dim_q[np.asarray(kidx)]
    return bool(np.all(np.asarray(ranks) == dim_q))


# ═══════════════════════════════════════════════════════════════════════
#  (B6) point-space forms, one k' at a time
# ═══════════════════════════════════════════════════════════════════════

@functools.partial(jax.jit, static_argnames=("ns", "n_u", "tile"), donate_argnames=("forms",))
def _forms_kp(forms, w, M, Rtp, Rt, psi_q, B_q, fidx, Yt, t0, *, ns, n_u, tile):
    """``forms[u, q] += w Yt^dag kappa_k'(:, tile) Yt[tile]`` for one k' and a tile of points.

    kappa_k'(nu, nu') = sum_s sum_{sigma sigma'} G~_s(k')(nu sigma, nu' sigma')
    Gocc_s(k' - q)(nu sigma, nu' sigma'), G~_s = Rt^dag M_s Rt (Rt = R e^{-ik'.r_nu}),
    Gocc_s(k) = sum_v B_s(e_vk) conj(psi_vk) psi_vk^T at the points: the k' term of
    sum_k G~_s(k+q) o Gocc_s(k).  M (N_s, r_p, r) the rows of a panel of the source basis
    (every row: the whole M_s) and Rtp (r_p, X) the same rows of Rt (r, X): G~_s is then
    the panel's share Rtp^dag (M_s Rt) (the panels of a k' sum to G~_s).
    psi_q (nq, nocc, X) at k' - q; B_q (N_s, nq, nocc); fidx (N_s,) frequency of each term;
    Yt (n_u, nq, N_xi, w) the field point values; ``t0`` first point of the tile.
    """
    nq = psi_q.shape[0]
    nxi = Rt.shape[1] // ns
    Rc = lax.dynamic_slice_in_dim(Rt, t0 * ns, tile * ns, axis=1)
    psic = lax.dynamic_slice_in_dim(psi_q, t0 * ns, tile * ns, axis=2)
    pc = jnp.conj(psi_q)
    RtH = jnp.conj(Rtp).T

    def term(kap, s):
        G = RtH @ (M[s] @ Rc)                                             # (X, T)
        Go = jnp.einsum("qvi,qvj->qij", pc * B_q[s][:, :, None], psic)     # (nq, X, T)
        H = (G[None] * Go).reshape(nq, nxi, ns, tile, ns).sum(axis=(2, 4))
        return kap.at[fidx[s]].add(H), None

    kap, _ = lax.scan(term, jnp.zeros((n_u, nq, nxi, tile), jnp.complex128),
                      jnp.arange(M.shape[0]))
    KY = jnp.einsum("uqij,uqjn->uqin", kap, lax.dynamic_slice_in_dim(Yt, t0, tile, axis=2))
    return forms + w * jnp.einsum("uqim,uqin->uqmn", jnp.conj(Yt), KY)


# ═══════════════════════════════════════════════════════════════════════
#  (B7) back-projection of the first block, one k' and one point block at a time
# ═══════════════════════════════════════════════════════════════════════

@functools.partial(jax.jit, static_argnames=("grid", "ns", "n_u", "per_term", "nb"),
                   donate_argnames=("out",))
def _backproj_kp(out, w, vec, M, R, flat, mask, ph_box, ph, ucon_q, psi_q, B_q, fidx,
                 box_q, flat_q, Y, b0, *, grid, ns, n_u, per_term, nb):
    """``out[q][u] += w sum_r e^{-i(q+G').r} sum_nu Y_q[nu] T_q,u(nu, r)`` for one k' and the
    ``nb`` points from ``b0`` (B7, before the n_deg/N_k and v^1/2 factors).

    T_q(nu, r) = sum_s sum_{sigma sigma'} gocc_s(k'-q)(r sigma, nu sigma') eta~_s(k')(nu sigma', r sigma),
    eta_s(k') = V_s C_s (spanning basis: V = U, C_s = M_s R; vector pass: V = eta_s, C = R;
    on a panel of the source basis V and the rows of M or R are the panel's, a partial sum),
    eta~ = e^{ik'.(r - r_nu)} IFFT_o[eta], gocc_s(k) = sum_v B_s(e_vk) conj(psi_vk(r)) psi_vk(r_nu):
    the k' term of sum_k gocc_s(k) o eta~_s(k+q).  vec (N_v, r, ns, ngk); M (N_s, r, r);
    R (r, X_pad); flat/mask (ngk,) of k'; ph_box (N_r,) e^{ik'.r}; ph (X_pad,) e^{ik'.r_nu};
    ucon_q (nq, nocc, ns, N_r) conj(psi_vk(r)) and psi_q (nq, nocc, X_pad) at k' - q;
    box_q (nq, N_r) e^{-iq.r}; flat_q list (nq) of (D_q,) sphere indices; Y (nq, N_xi_pad, m).
    """
    n = int(np.prod(grid))
    nq = ucon_q.shape[0]
    Xb = nb * ns
    Rb = lax.dynamic_slice_in_dim(R, b0 * ns, Xb, axis=1)
    phb = lax.dynamic_slice_in_dim(ph, b0 * ns, Xb, axis=0)
    psib = lax.dynamic_slice_in_dim(psi_q, b0 * ns, Xb, axis=2)
    Yb = lax.dynamic_slice_in_dim(Y, b0, nb, axis=1)

    def term(T, s):
        V, C = (vec[s], Rb) if per_term else (vec[0], M[s] @ Rb)
        eS = jnp.einsum("asg,aj->jsg", V, C) * mask[None, None, :]
        er = cg.scatter_to_box(eS, flat, grid).reshape(Xb, ns, n) / math.sqrt(n)    # IFFT_o
        et = er * ph_box[None, None, :] * jnp.conj(phb)[:, None, None]
        go = jnp.einsum("qvsr,qvj->qjsr", ucon_q * B_q[s][:, :, None, None], psib)
        c = jnp.sum(go * et[None], axis=2).reshape(nq, nb, ns, n).sum(axis=2)
        return T.at[fidx[s]].add(c), None

    T, _ = lax.scan(term, jnp.zeros((n_u, nq, nb, n), jnp.complex128), jnp.arange(M.shape[0]))
    new = []
    for iq in range(nq):
        f = (T[:, iq] * box_q[iq][None, None, :]).reshape((n_u * nb,) + tuple(grid))
        Z = n * cg.gather_from_box(f, flat_q[iq], grid).reshape(n_u, nb, -1)
        new.append(out[iq] + w * jnp.einsum("ubd,bm->udm", Z, Yb[iq]))
    return new


# ═══════════════════════════════════════════════════════════════════════
#  (B1)-(B2) the closure on every wedge q and GN frequency
# ═══════════════════════════════════════════════════════════════════════

def _flat_unique(gvecs, grid):
    flat = cg.flat_box_index(np.asarray(gvecs), grid)
    if len(np.unique(flat)) != len(flat):
        raise ValueError("GATE high_band_compressed_box: the density sphere aliases on the "
                         f"orbital FFT box {grid}")
    return jnp.asarray(flat)


def _orth_new(Q, B, rtol):
    """Orthonormal directions of B outside span(Q) (two Gram-Schmidt passes, SVD drop)."""
    for _ in range(2):
        B = B - Q @ (jnp.conj(Q).T @ B)
    if B.shape[1] == 0:
        return B
    U, s, _ = jnp.linalg.svd(B, full_matrices=False)
    s_h = np.asarray(s)
    k = int(np.sum(s_h > rtol))
    return U[:, :k]


def _reuse_basis(U1, U2, R2):
    """``(R2 in U1's basis, worst relative residual of U2 outside span U1)`` on these rows."""
    C = jnp.einsum("kisg,kjsg->kij", jnp.conj(U1), U2)                # (n, r1, r2)
    res = U2 - jnp.einsum("kisg,kij->kjsg", U1, C)
    n2 = jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(U2) ** 2, axis=(1, 2, 3)), 1e-300))
    rel = np.asarray(jnp.sqrt(jnp.sum(jnp.abs(res) ** 2, axis=(1, 2, 3))) / n2)
    return jnp.einsum("kij,kjx->kix", C, R2), float(rel.max())


def _point_tables(ctx, pts):
    """Per list k: ``ph (nk, X)`` e^{ik.r_nu} per (nu, sigma) and ``psi (nk, nocc, X)``
    the Bloch occupied orbitals at the points."""
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    nxi = len(pts)
    ph1 = cg.point_phase(np.asarray(ctx["kvecs"]), pts, ctx["grid"])        # (nk, N_xi)
    ph = jnp.asarray(np.repeat(ph1, ns, axis=1))                             # (nk, X)
    uc = ctx["arr"]["u_occ_r"]
    nocc = uc.shape[1]
    up = uc.reshape(nk, nocc, ns, -1)[:, :, :, jnp.asarray(pts)]             # (nk, nocc, ns, N_xi)
    psi = jnp.moveaxis(up, 2, 3).reshape(nk, nocc, nxi * ns) * ph[:, None, :]
    return ph, psi


def _pad_axis(x, n, axis):
    pad = n - int(x.shape[axis])
    if pad <= 0:
        return x
    widths = [(0, 0)] * x.ndim
    widths[axis] = (0, pad)
    return jnp.pad(x, widths)


def _stack_fields(fp, nxi_pad, width):
    """``fp[u][q] (N_xi, w_uq)`` -> ``(n_u, nq, nxi_pad, width)`` (zero padded)."""
    return jnp.stack([jnp.stack([_pad_axis(_pad_axis(jnp.asarray(f), nxi_pad, 0), width, 1)
                                 for f in fu]) for fu in fp])


#: Device bytes the k' streaming plans for (moments chunk, forms tiles, back-projection
#: blocks): the per-process working set above the replicated context and fields.  The
#: lane-L3 memory knob — lower it for lower peaks at more kernel launches.
LAYOUT_BYTES = 16 * 2 ** 30


def _balanced(n, cap):
    """The smallest equal split of ``n`` into pieces of at most ``cap``: the piece size."""
    cap = max(1, min(int(n), int(cap)))
    return -(-int(n) // (-(-int(n) // cap)))


def _plan_sizes(budget, *, n_s, nkp, r, X, nq, n_u, n_r, ns, nxi, tile, block):
    """k' chunk (moments), forms tile and back-projection block (points), balanced (equal
    pieces, padding < one piece), from one budget agreed over processes (every process
    compiles the same shapes)."""
    if budget is None:                       # CPU: no memory statistics
        return nkp, int(tile or nxi), int(block or min(nxi, 64))
    chunk = _balanced(nkp, 0.4 * budget // (16.0 * n_s * r * r))
    col = 16.0 * X * (2 * nq + 3)
    t = int(tile or _balanced(nxi, 0.15 * budget // (col * ns)))
    per_pt = 16.0 * n_r * (4 * ns * ns + 2 * nq * ns * ns + nq * ns + n_u * nq)
    b = int(block or _balanced(nxi, 0.15 * budget // per_pt))
    return chunk, t, b


def _rup(n, m):
    return -(-int(n) // int(m)) * int(m)


def propagator_panel(ctx, U, cols, coef, *, block_bytes=4e9):
    """Column panel ``cols`` of the vector pass: ``(eta (N_s, n, c, ns, ngk) = Q A_s Q U[:, cols],
    M (N_s, n, r, c) = U^dag eta)`` — p H-applications per panel vector (no doubling; a
    group of processes shares a k' by panels).  ``ctx``: the k' subset of ``U``."""
    from . import high_band_response as hbr
    arr = ctx["arr"]
    coef = jnp.asarray(coef)
    Ub = U[:, jnp.asarray(cols)]
    etas, Ms = [], []
    per_col = 16.0 * int(U.shape[0]) * int(U.shape[2]) * int(U.shape[3]) * (int(coef.shape[0]) + 4)
    nb = _balanced(len(cols), max(1, int(block_bytes // per_col)))
    for i in range(0, len(cols), nb):
        e, m = _pass_vectors(U, _pad_axis(Ub[:, i:i + nb], nb, 1), coef, arr["a"], arr["b"],
                             hbr._h_args(arr), arr["psi_L"], arr["e_L"], arr["lam_star"],
                             sphere_tx=ctx["sphere_tx"], vector_batch=ctx["vector_batch"])
        etas.append(e)
        Ms.append(m)
    c = len(cols)
    return jnp.concatenate(etas, axis=2)[:, :, :c], jnp.concatenate(Ms, axis=3)[..., :c]


def kprime_pass(ctx, kern, U, R, slots, weight, pts, fields_pts, *, n_u, tile, chunk,
                budget=None, back=None, keep_m=False, M_of=None, spans=True, panel=(0, 1)):
    """Reduce this process's k' rows ``slots`` into the point-space forms (B6) and, with
    ``back``, the back-projection (B7).  Partial sums only: the caller all-reduces.

    U, R : the sources of ``slots`` (:func:`build_sources`).
    fields_pts : ``[u][q] (N_xi, w_uq)`` field point values Yt (frequency dependent in pass 2).
    back : None or dict(Y [q] (N_xi, m_q), flat_q [q] (D_q,), block) — pass 1.
    M_of : callable ``chunk rows -> M (N_s, n, r, r)`` (pass 2 reusing pass 1's propagator),
        else the moments (``spans``) or the vector pass (not ``spans``: eta for the back-projection).
    keep_m : return every chunk's M on the host (pass 1 -> pass 2 reuse).
    panel : ``(member, group)`` — a group of processes shares each k' row: member p takes
        the rows ``[p c, (p + 1) c)`` of the source basis (c = ceil(r / group)), propagates
        them by the vector pass (:func:`propagator_panel`) and reduces its share of G~_s and
        of the back-projection (every output is linear in the rows of M_s); group 1: the
        whole basis by the moments.

    Returns ``(forms (n_u, nq, w, w) local partial, back_out [q] (n_u, D_q, m) or None,
    kept [host M per chunk], h_applies (local))``.
    """
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    grid = ctx["grid"]
    n_r = int(np.prod(grid))
    nxi = len(pts)
    nq = len(fields_pts[0])
    coef = np.asarray(kern["coef"])
    B = jnp.asarray(kern["B"])
    fidx = jnp.asarray(np.asarray(kern["freq"]), jnp.int32)
    kmq = k_minus_q_rows(ctx)
    ph, psi = _point_tables(ctx, pts)
    w_ = max(int(f.shape[1]) for fu in fields_pts for f in fu)
    nf = _rup(nxi, tile)
    Yt = _stack_fields(fields_pts, nf, w_)
    psi_f = _pad_axis(psi, nf * ns, 2)
    ph_f = _pad_axis(ph, nf * ns, 1)
    forms = jnp.zeros((n_u, nq, w_, w_), jnp.complex128)
    if back is not None:
        blk = int(back["block"])
        nbp = _rup(nxi, blk)
        m_ = max(int(y.shape[1]) for y in back["Y"])
        Yb = jnp.stack([_pad_axis(_pad_axis(jnp.asarray(y), nbp, 0), m_, 1) for y in back["Y"]])
        psi_b = _pad_axis(psi, nbp * ns, 2)
        ph_b = _pad_axis(ph, nbp * ns, 1)
        kv = np.asarray(ctx["kvecs"])
        ph_box = jnp.asarray(_box_phase(kv, grid))                             # (nk, N_r)
        uc = ctx["arr"]["u_occ_r"]
        ucon = jnp.conj(uc.reshape(nk, uc.shape[1], ns, n_r) * ph_box[:, None, None, :])
        flat, mask = _sphere_flat(ctx)
        qv = np.asarray(ctx["qvecs"])
        box_q = jnp.asarray(_box_phase(-qv, grid))                             # e^{-iq.r}
        out = [jnp.zeros((n_u, len(back["flat_q"][iq]), m_), jnp.complex128) for iq in range(nq)]
    kept, n_app = [], 0
    nkp = len(slots)
    member, g = (int(x) for x in panel)
    r = int(R.shape[1])                          # the basis M_s lives in (pass 2 reuse: U1's)
    cbw = -(-r // g)
    if g > 1:                                    # every member's panel has cbw rows
        R = _pad_axis(R, g * cbw, 1)
        if M_of is None:
            U = _pad_axis(U, g * cbw, 1)
    prow = np.arange(member * cbw, (member + 1) * cbw) if g > 1 else np.arange(r)
    prow_j = jnp.asarray(prow)
    tm = {"moments": 0.0, "forms": 0.0, "backproj": 0.0}
    t1 = time.perf_counter()

    def lap(name, *xs):
        nonlocal t1
        jax.block_until_ready(xs)
        tm[name] += time.perf_counter() - t1
        t1 = time.perf_counter()
    for c0 in range(0, nkp, chunk):
        cs = np.arange(c0, min(nkp, c0 + chunk))
        kidx = slots[cs]
        Uc = U[jnp.asarray(cs)]
        if M_of is not None:
            M, vec, per_term = M_of(cs), None, False
        elif g > 1:
            eta, Mc = propagator_panel(_k_subset(ctx, kidx), Uc, prow, coef[:, kidx])
            M = jnp.conj(jnp.swapaxes(Mc, -1, -2))          # rows of the Hermitian M_s
            del Mc
            vec, per_term = (eta if back is not None else None), True
            del eta
            n_app += len(cs) * cbw * int(kern["degree"])
        elif spans:
            M = propagator_moments(ctx, Uc, coef, kidx=kidx, memory_budget=budget)
            vec, per_term = None, False
            n_app += len(cs) * int(U.shape[1]) * ((int(kern["degree"]) + 1) // 2)
        else:
            vec, M = propagator_vectors(_k_subset(ctx, kidx), Uc, coef[:, kidx])
            per_term = True
            n_app += len(cs) * int(U.shape[1]) * int(kern["degree"])
        lap("moments", M)
        for jj, j in enumerate(cs):
            kp = int(slots[j])
            wj = jnp.asarray(float(weight[j]))
            Mj = M[:, jj]
            kq = jnp.asarray(kmq[kp])
            B_q = B[:, kq]
            Rt = _pad_axis(R[j] * jnp.conj(ph[kp])[None, :], nf * ns, 1)
            Rtp = Rt if g == 1 else Rt[prow_j]
            psi_q = psi_f[kq]
            for t0 in range(0, nf, tile):
                forms = _forms_kp(forms, wj, Mj, Rtp, Rt, psi_q, B_q, fidx, Yt, jnp.int32(t0),
                                  ns=ns, n_u=n_u, tile=tile)
            lap("forms", forms)
            if back is not None:
                Vj = vec[:, jj] if per_term else Uc[jj][None]
                Rj = _pad_axis(R[j] if g == 1 else R[j][prow_j], nbp * ns, 1)
                for b0 in range(0, nbp, blk):
                    out = _backproj_kp(out, wj, Vj, Mj, Rj, flat[kp], mask[kp], ph_box[kp],
                                       ph_b[kp], ucon[kq], psi_b[kq], B_q, fidx, box_q,
                                       back["flat_q"], Yb, jnp.int32(b0), grid=tuple(grid),
                                       ns=ns, n_u=n_u, per_term=per_term, nb=blk)
                lap("backproj", out)
        if keep_m:
            kept.append(np.asarray(M))
        del M, vec
    log.info("  [high-band compressed] k' pass: " + ", ".join(f"{k} {v:.1f} s" for k, v in tm.items()))
    return forms, (out if back is not None else None), kept, n_app


def compressed_closure(ctx, fields, freqs, *, n_xi, kernel_rtol=1e-9, tile=None, block=None,
                       two_blocks=True, report=None, mesh=None, slots=None, orbit=None):
    """B_H - V on every wedge q for every GN frequency u in ``freqs`` (Ry).

    Parameters
    ----------
    ctx : ``gw.high_band_response`` context whose ``qvecs`` are the wedge rows (the whole
        context on every process).
    fields : list (wedge q) of dicts with ``F`` (D_q, m) = v^1/2 Z, ``sqrt_v``
        (D_q,), ``gvecs`` (D_q, 3) Miller rows of the density sphere
        (:func:`gw.screening_sternheimer.high_band_fields`).
    freqs : sequence of u >= 0 (z = i u), Ry.
    n_xi : int — interpolation points per pass (N_xi).
    tile, block : points per forms tile / back-projection block (None: from the budget).
    mesh : the run's mesh (one device per process): the k'-partial sums are all-reduced
        over it.  Every process reduces its own k' rows (:func:`owned_kprimes`).
    slots : ``(rows, weight)`` override of :func:`owned_kprimes` (single-process tests of
        the partition; the outputs are then this subset's partial sums, unreduced).
    orbit : (N_r,) orbit labels of the box points under the run's group
        (``complement_green.box_point_orbits``): orbit-closed points (:func:`select_points`).

    Returns
    -------
    corr : dict u -> list (wedge q) of (m, m) F^dag dY = B_H - V (Hermitian, host arrays).
    stats : dict (timings, ranks, H-applications, kernel terms, j = 1 forms).
    """
    from .screening_sternheimer import _range_basis
    from common.collectives import gather_to_host
    if ctx.get("sharded"):
        raise ValueError(
            "GATE high_band_compressed_sharded: got a high-band context distributed over "
            "processes (build_high_band_context(mesh=)); want the whole context on every "
            "process; why: every process reduces its own k' rows of the compressed closure "
            "and reads u_occ at every k = k' - q; fix: build the context without mesh=")
    grid = ctx["grid"]
    nk = int(ctx["nk"])
    ns = int(ctx["ns"])
    n_r = int(np.prod(grid))
    t_all = time.perf_counter()
    st = dict(n_xi=int(n_xi), times={})
    arr = ctx["arr"]
    kern = separable_kernel(np.asarray(arr["e_occ"]), np.asarray(arr["a"]),
                            np.asarray(arr["b"]), list(freqs), rtol=kernel_rtol)
    st.update(n_terms=kern["n_terms"], degree=kern["degree"], sep_err=kern["sep_err"])
    n_s = int(kern["coef"].shape[0])
    nq = len(fields)
    nu_f = len(freqs)
    qv = np.asarray(ctx["qvecs"])
    if slots is None:
        rows, weight, member, group = owned_kprimes(nk, group=_group_override())
        reduce = (lambda x: _allreduce(x, mesh))
    else:
        rows, weight = (np.asarray(x) for x in slots[:2])
        member, group = (tuple(slots[2:4]) + (0, 1))[:2] if len(slots) > 2 else (0, 1)
        reduce = np.asarray
    panel = (int(member), int(group))
    st["kprime_group"] = int(group)
    st["kprime_rows"] = [int(rows[0]), int(rows[-1])]
    flat_q, sv, Qf, SVh, y_train, y_con = [], [], [], [], [], []
    for iq, f in enumerate(fields):
        if not np.allclose(np.asarray(f["q_frac"]), qv[iq], atol=1e-8):
            raise ValueError("GATE high_band_compressed_q: the context's q rows are not "
                             "the fields' wedge rows")
        fl = _flat_unique(f["gvecs"], grid)
        s = jnp.asarray(f["sqrt_v"])
        Q, sh = _range_basis(jnp.asarray(gather_to_host(f["F"])))
        flat_q.append(fl)
        sv.append(s)
        Qf.append(Q)
        SVh.append(sh)
        nrm = jnp.linalg.norm(sh, axis=1)                      # = singular values of F
        y_train.append(s[:, None] * Q * nrm[None, :])          # v^1/2 Fp
        y_con.append(s[:, None] * Q)                           # v^1/2 Q_F
    st["ranks_F"] = [int(Q.shape[1]) for Q in Qf]
    if all(int(Q.shape[1]) == int(np.sum(np.asarray(f["sqrt_v"]) > 0))
           for Q, f in zip(Qf, fields)):
        two_blocks = False            # span F = every v > 0 row (range of K): j = 1 is exact
    budget = _agreed_budget()
    budget = None if budget is None else min(budget, float(LAYOUT_BYTES))
    pref = float(ctx["n_deg"]) / nk

    def tick(name, t0):
        st["times"][name] = st["times"].get(name, 0.0) + time.perf_counter() - t0
        return time.perf_counter()

    # ---- pass 1: sources trained on v^1/2 F, Chebyshev, forms, back-projection
    t0 = time.perf_counter()
    fset = field_set(y_train, fields, grid)
    pts1 = select_points(ctx, fset, n_xi, mesh=mesh if slots is None else None, orbit=orbit)
    st["points_crc"] = [_crc(pts1)]
    st["n_points"] = [int(len(pts1))]
    t0 = tick("points1", t0)
    U1, R1, rk1 = build_sources(ctx, fset, pts1, kidx=rows)
    del fset
    t0 = tick("sources1", t0)
    invariant = bool(_agree(np.array(spans_q_space(ctx, rk1, rows)), np.all))
    st["source_rank1"] = [int(_agree(np.array(rk1.min()), np.min)),
                          int(_agree(np.array(rk1.max()), np.max))]
    st["sources_span_Q"] = invariant
    r1 = int(U1.shape[1])
    chunk, tile_, block_ = _plan_sizes(budget, n_s=n_s, nkp=len(rows), r=r1, X=n_xi * ns, nq=nq,
                                       n_u=nu_f, n_r=n_r, ns=ns, nxi=len(pts1), tile=tile,
                                       block=block)
    st["plan"] = dict(chunk=chunk, tile=tile_, block=block_)
    fp1 = [field_points(y, fl, grid, qv[iq], pts1) for iq, (y, fl) in enumerate(zip(y_con, flat_q))]
    back = (dict(Y=fp1, flat_q=flat_q, block=block_) if two_blocks else None)
    forms1, KQ, kept, n_app1 = kprime_pass(ctx, kern, U1, R1, rows, weight, pts1, [fp1] * nu_f,
                                           n_u=nu_f, tile=tile_, chunk=chunk, budget=budget,
                                           back=back, keep_m=two_blocks,
                                           spans=invariant or not two_blocks, panel=panel)
    del R1
    st["allreduce_bytes"] = int(forms1.nbytes)
    forms1 = pref * reduce(forms1)
    st["h_applies1"] = int(_agree(np.array(n_app1), np.sum)) if slots is None else n_app1
    forms1 = [[jnp.asarray(forms1[iu, iq, :Qf[iq].shape[1], :Qf[iq].shape[1]])
               for iq in range(nq)] for iu in range(nu_f)]
    t0 = tick("pass1 (chebyshev + forms + backproj)", t0)
    st["forms_j1"] = forms1
    if not two_blocks:
        forms, W = forms1, [[Q for Q in Qf] for _ in range(nu_f)]
    else:
        st["allreduce_bytes"] += int(sum(o.nbytes for o in KQ))
        KQ = [pref * reduce(o) for o in KQ]
        KQ = [[jnp.asarray(KQ[iq][iu][:, :Qf[iq].shape[1]]) for iq in range(nq)]
              for iu in range(nu_f)]
        t0 = tick("allreduce1", t0)
        st["KQ"] = [[sv[iq][:, None] * KQ[iu][iq] for iq in range(nq)] for iu in range(nu_f)]
        W, y2 = [], []
        st["block2_dims"] = []
        for iu in range(nu_f):
            Wu, dims = [], []
            for iq in range(nq):
                Kq = sv[iq][:, None] * KQ[iu][iq]
                scale = float(jnp.max(jnp.linalg.norm(Kq, axis=0)))
                Bn = _orth_new(Qf[iq], Kq, _BLOCK_DROP_RTOL * max(scale, 1e-300))
                Wu.append(jnp.concatenate([Qf[iq], Bn], axis=1))
                dims.append(int(Bn.shape[1]))
                if iu == 0:
                    y2.append([y_train[iq]])
                nrm = jnp.linalg.norm(SVh[iq], axis=1)
                Pk = Kq - Qf[iq] @ (jnp.conj(Qf[iq]).T @ Kq)
                y2[iq].append(sv[iq][:, None] * Pk * nrm[None, :])
            W.append(Wu)
            st["block2_dims"].append(dims)
        del KQ
        if max(max(d) for d in st["block2_dims"]) == 0:
            forms = forms1                              # span F is K-invariant: j = 1 exact
        else:
            # pass 1's M and U wait in host RAM while the pass-2 sources are fitted
            U1h = np.asarray(U1)
            del U1
            fset2 = field_set([jnp.concatenate(ys, axis=1) for ys in y2], fields, grid)
            pts2 = select_points(ctx, fset2, n_xi, seed=23, mesh=mesh if slots is None else None,
                                 orbit=orbit)
            st["points_crc"].append(_crc(pts2))
            st["n_points"].append(int(len(pts2)))
            t0 = tick("points2", t0)
            U2, R2, rk2 = build_sources(ctx, fset2, pts2, kidx=rows)
            del fset2
            t0 = tick("sources2", t0)
            st["source_rank2"] = [int(_agree(np.array(rk2.min()), np.min)),
                                  int(_agree(np.array(rk2.max()), np.max))]
            # span S2 ⊂ span S1 on every k' of every process -> pass 1's propagator serves
            R2r, worst = [], 0.0
            for c0 in range(0, len(rows), chunk):
                cs = np.arange(c0, min(len(rows), c0 + chunk))
                rr, res = _reuse_basis(jnp.asarray(U1h[cs]), U2[jnp.asarray(cs)],
                                       R2[jnp.asarray(cs)])
                R2r.append(rr)
                worst = max(worst, res)
            worst = float(_agree(np.array(worst), np.max))
            st["pass2_basis_residual"] = worst
            del U1h
            fp2 = [[field_points(sv[iq][:, None] * W[iu][iq], flat_q[iq], grid, qv[iq], pts2)
                    for iq in range(nq)] for iu in range(nu_f)]
            if worst <= 1e-9:
                R2 = jnp.concatenate(R2r, axis=0)
                del R2r
                by_chunk = {int(i * chunk): m for i, m in enumerate(kept)}
                M_of = (lambda cs: jnp.asarray(by_chunk.pop(int(cs[0]))))
                forms2, _, _, n_app2 = kprime_pass(ctx, kern, U2, R2, rows, weight, pts2, fp2,
                                                   n_u=nu_f, tile=tile_, chunk=chunk,
                                                   budget=budget, M_of=M_of, panel=panel)
            else:
                del R2r, kept
                forms2, _, _, n_app2 = kprime_pass(ctx, kern, U2, R2, rows, weight, pts2, fp2,
                                                   n_u=nu_f, tile=tile_, chunk=chunk,
                                                   budget=budget, spans=True, panel=panel)
            st["h_applies2"] = int(_agree(np.array(n_app2), np.sum)) if slots is None else n_app2
            del U2, R2
            st["allreduce_bytes"] += int(forms2.nbytes)
            forms2 = pref * reduce(forms2)
            forms = [[jnp.asarray(forms2[iu, iq, :W[iu][iq].shape[1], :W[iu][iq].shape[1]])
                      for iq in range(nq)] for iu in range(nu_f)]
            t0 = tick("pass2 (forms) + allreduce", t0)
    corr = {}
    for iu, u in enumerate(freqs):
        out = []
        for iq in range(nq):
            r = int(Qf[iq].shape[1])
            KW = 0.5 * (forms[iu][iq] + jnp.conj(forms[iu][iq]).T)
            Ainv = jnp.linalg.inv(jnp.eye(KW.shape[0], dtype=KW.dtype) + KW)[:r, :r]
            X = jnp.conj(SVh[iq]).T @ ((Ainv - jnp.eye(r, dtype=KW.dtype)) @ SVh[iq])
            out.append(np.asarray(0.5 * (X + jnp.conj(X).T)))
        corr[float(u)] = out
    st["seconds"] = time.perf_counter() - t_all
    import os
    dump = os.environ.get("LORRAX_L3_DUMP", "")
    if dump and jax.process_index() == 0:          # debug: layout parity at the array level
        np.savez(dump, pts1=pts1, pts2=locals().get("pts2", np.zeros(0)),
                 **{f"forms1_{iu}_{iq}": np.asarray(forms1[iu][iq]) for iu in range(nu_f)
                    for iq in range(nq)},
                 **{f"KQ_{iu}_{iq}": np.asarray(st["KQ"][iu][iq]) for iu in range(nu_f)
                    for iq in range(nq) if "KQ" in st},
                 **{f"corr_{iu}_{iq}": corr[float(u)][iq] for iu, u in enumerate(freqs)
                    for iq in range(nq)})
    from common.collectives import all_gather_processes
    st["device_peak_gib"] = [round(float(x), 2) for x in
                             np.ravel(all_gather_processes(np.array([_peak_gib()])))]
    if report is not None:
        report.update(st)
    log.info(f"  [high-band compressed] N_xi {n_xi}, terms {kern['n_terms']} (degree "
             f"{kern['degree']}), source rank {st['source_rank1']}, block-2 dims "
             f"{st.get('block2_dims')}, H-applies {st['h_applies1']} + "
             f"{st.get('h_applies2', 0)}, k' rows {st['kprime_rows']} of {nk} (group {group}) on process "
             f"{jax.process_index()}/{jax.process_count()}, plan {st['plan']}, points crc "
             f"{st['points_crc']} ({st['n_points']} points{', orbit-closed' if orbit is not None else ''}), all-reduced {st['allreduce_bytes'] / 2 ** 20:.0f} MiB, device peak "
             f"per process {st['device_peak_gib']} GiB, "
             f"{st['seconds']:.1f} s ({', '.join(f'{k} {v:.1f}' for k, v in st['times'].items())})")
    return corr, st


# ═══════════════════════════════════════════════════════════════════════
#  The seam in gw.screening_sternheimer (screening_high_band = compressed)
# ═══════════════════════════════════════════════════════════════════════

#: Vectors per k in one batched H application (bounds the FFT working set of
#: the nk x r source stack; throughput is flat above ~16, K's measurement).
VECTOR_BATCH = 32


def prepare_state(ctx, fields, config, *, mesh=None, sym=None):
    """Backend state for :func:`wedge_corrections`: every GN frequency of the run at once.

    The frequencies are the imaginary-axis screening requests of the deck
    (``gw.screening.screening_requests_for``: 0, and i omega_p for GN-PPM);
    N_xi = ``high_band_xi_per_mu`` x min(N_mu, max D_q) (the rank bound of the fields).
    """
    from .screening import screening_requests_for
    us = sorted({float(abs(r.omega_ry.imag)) for r in screening_requests_for(config.compute_mode, config)
                 if r.omega_ry.real == 0.0})
    if ctx.get("vector_batch") is None:
        ctx["vector_batch"] = VECTOR_BATCH
    # The products are psi_v x (range of F): rank F <= min(N_mu, D_q) fields per q.
    # N_mu = the nonzero columns of F: the packed mu axis is padded to a multiple of the
    # process count (504 for 500 at P = 4), which must not change N_xi.
    from common.collectives import gather_to_host
    n_live = int(np.sum(np.linalg.norm(gather_to_host(fields[0]["F"]), axis=0) > 0))
    n_mu = min(n_live, max(int(f["F"].shape[0]) for f in fields))
    ratio = float(config.screening.high_band_xi_per_mu)
    grid_n = int(np.prod(ctx["grid"]))
    n_xi = min(int(round(ratio * n_mu)), grid_n)
    import os
    no_orbit = os.environ.get("LORRAX_L3_ASYM", "") == "noorbit"     # debug A/B of the points
    orbit = None if (sym is None or no_orbit) else cg.box_point_orbits(sym, ctx["grid"])
    return dict(ctx=ctx, fields=fields, freqs=us, n_xi=n_xi, cache={}, mesh=mesh, orbit=orbit,
                kernel_rtol=min(1e-9, float(config.screening.high_band_tol)))


def wedge_corrections(state, z, *, stats=None, role=""):
    """F^dag dY = B_H(z) - V per wedge q (the list ``bare_operand`` stacks).

    The first call computes every frequency of ``state['freqs']`` (one
    Chebyshev pass serves them all) and caches the rest.
    """
    u = float(abs(complex(z).imag))
    key = min(state["freqs"], key=lambda x: abs(x - u)) if state["freqs"] else None
    if key is None or abs(key - u) > 1e-12:
        raise ValueError(f"GATE high_band_compressed_freq: z = {complex(z)} is not one of "
                         f"the run's GN frequencies {state['freqs']} (Ry)")
    if key not in state["cache"]:
        rep = {}
        corr, st = compressed_closure(state["ctx"], state["fields"], state["freqs"],
                                      n_xi=state["n_xi"], kernel_rtol=state["kernel_rtol"],
                                      report=rep, mesh=state.get("mesh"),
                                      orbit=state.get("orbit"))
        import os
        if os.environ.get("LORRAX_L3_SELFCHECK", "") and jax.process_count() > 1:
            # debug: the one-process closure on the SAME inputs, on every process
            nk = int(state["ctx"]["nk"])
            ref, st1 = compressed_closure(state["ctx"], state["fields"], state["freqs"],
                                          n_xi=state["n_xi"], kernel_rtol=state["kernel_rtol"],
                                          slots=(np.arange(nk), np.ones(nk)),
                                          orbit=state.get("orbit"))
            worst = max(float(np.linalg.norm(corr[u][iq] - ref[u][iq])
                              / max(np.linalg.norm(ref[u][iq]), 1e-300))
                        for u in ref for iq in range(len(ref[u])))
            log.info(f"  [high-band compressed] L3 self-check: max |dB_P - dB_1|/|dB_1| = "
                     f"{worst:.3e}; points crc P {st['points_crc']} vs 1 {st1['points_crc']}")
        state["cache"].update(corr)
        if stats is not None:
            stats.append(dict(role=role, backend="compressed",
                              **{k: v for k, v in st.items()
                                 if k not in ("forms_j1", "KQ")}))
    return state["cache"][key]
