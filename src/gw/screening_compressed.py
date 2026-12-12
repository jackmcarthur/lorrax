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
  ISDF fit  N_r N_xi N_v per k + N_r N_xi m per wedge q + N_r N_xi N_k log N_k (the
            cross-Grams are one k-grid convolution, B~_q = 0 off the wedge) + N_xi^3 and
            N_G N_r N_xi per k' (pseudo-inverse, slab DFT to the sphere)      N^3, N_k log N_k
  Chebyshev p * min(2 N_xi, ns N_G) H-applications per k'    N^3 (pass 1: p, pass 2: p/2)
  G_s tiles N_s (r^2 + 2 N_xi r) 2 N_xi per k'               N^3
  kappa     N_s (2 N_xi)^2 N_k log N_k (FFT over the k grid)
  back-proj N_s ns^2 N_r N_xi N_k log N_k + N_xi N_r log N_r + D N_xi m per q
Memory: sources N_xi x N_G per k', M_s r^2 per k' and term (and eta_s r x N_G in pass 1),
kappa tiles.  The PoC keeps M_s for every k' and term because the range compression
r = rank S_k' < 2 N_xi saves H-applications on small cells; the memory-class layout
streams column tiles of S through the vector recurrence instead (G_s(:, tile) = S^dag
eta_s(tile), back-projection of the same tile), memory N_k (2 N_xi + N_s n_tile) N_G,
H-applications N_k 2 N_xi p: the same O(N^3).

Scope: the proof of concept of the campaign (one device, every k' resident,
TRS gapped decks, Gamma-centred full k grid), as ``gw.high_band_response``.
"""
from __future__ import annotations

import functools
import math
import time

import numpy as np
import jax
import jax.numpy as jnp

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


# ═══════════════════════════════════════════════════════════════════════
#  (B3) points, interpolating vectors, sources
# ═══════════════════════════════════════════════════════════════════════

def _occ_cells(ctx):
    """u_vk(r) as ``(nk, N_r, nocc * ns)`` (ortho normalised)."""
    u = ctx["arr"]["u_occ_r"]
    nk, nocc, ns = u.shape[:3]
    return jnp.moveaxis(u.reshape(nk, nocc * ns, -1), 1, 2)


def select_points(ctx, cells, n_xi, *, seed=11, oversample=32):
    """(C1) points from a Khatri-Rao sketch of the products, summed over wedge q.

    Column j of the sketch is sum_q (sum_{k v sigma} g e^{iG0 r} u_vk sigma)(r)
    (sum_b h c_qb)(r) with independent Gaussians g, h: a random combination of
    every product of the wedge, at O(N_r (N_k N_v + m) n_sketch) per q.
    ``cells`` : list over wedge q of ``(m_q, N_r)`` field cells.
    """
    rng = np.random.default_rng(seed)
    n_sk = int(n_xi) + oversample
    grid = ctx["grid"]
    uc = _occ_cells(ctx)                                  # (nk, N_r, nocc ns)
    nk, n_r, n_o = uc.shape
    sk = jnp.zeros((n_r, n_sk), jnp.complex128)
    for iq, c in enumerate(cells):
        G0 = np.asarray(ctx["G0"][iq])                     # (nk, 3) per source k
        ph = jnp.asarray(_box_phase(G0, grid))             # (nk, N_r) e^{iG0.r}
        g = rng.standard_normal((nk, n_o, n_sk)) + 1j * rng.standard_normal((nk, n_o, n_sk))
        A = jnp.einsum("kr,kro,kos->rs", ph, uc, jnp.asarray(g))
        h = rng.standard_normal((c.shape[0], n_sk)) + 1j * rng.standard_normal((c.shape[0], n_sk))
        sk = sk + A * (c.T @ jnp.asarray(h))
    return cg.product_points(np.asarray(sk).T, int(n_xi))


@functools.partial(jax.jit, static_argnames=("kgrid",))
def _fit_gram_rows(rows, uc, upts, ph_box_k, ph_pts_k, cells, cpts, ph_box_q, ph_pts_q, qg,
                   order, gidx, *, kgrid):
    """(B3') the fit cross-Gram F P^dag of every k' on a slab of grid rows, as ONE k-grid convolution.

    F P^dag_{k'}(r, nu) = sum_q e^{iG0.(r - r_nu)} rho_{k'-q}(r, nu) B_q(r, nu),
    rho_k = sum_{v sigma} u_vk(r) conj(u_vk(r_nu)),  B_q = sum_b c_qb(r) conj(c_qb(r_nu)),
    and with k + q = k' + G0:  e^{iG0.d} = e^{ik.d} e^{iq.d} e^{-ik'.d}  (d = r - r_nu), so
    F P^dag_{k'} = e^{-ik'.d} sum_q rho~_{k'-q} B~_q,  rho~_k = e^{ik.d} rho_k,  B~_q = e^{iq.d} B_q:
    a cyclic convolution over the k grid (B~_q = 0 off the wedge rows).  Returns (nk, n, N_xi),
    list order of k'.
    """
    rho = jnp.einsum("kro,kno->krn", uc[:, rows], jnp.conj(upts))
    rho = rho * ph_box_k[:, rows, None] * jnp.conj(ph_pts_k)[:, None, :]
    Bt = jnp.zeros(rho.shape, rho.dtype)
    for iq in range(len(cells)):
        b = cells[iq][:, rows].T @ jnp.conj(cpts[iq])
        Bt = Bt.at[qg[iq]].set(b * ph_box_q[iq, rows][:, None] * jnp.conj(ph_pts_q[iq])[None, :])
    conv = cg.kgrid_convolution(rho[order], Bt, kgrid)            # grid order of k' = k + q
    return conv[gidx] * jnp.conj(ph_box_k[:, rows, None]) * ph_pts_k[:, None, :]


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


def build_sources(ctx, cells, pts, *, rcond=1e-12, slab_bytes=5e8):
    """(B3) interpolating vectors of every k' at once, mapped to the k' spheres, Q-projected,
    compressed to an orthonormal range basis.

    The least-squares fit Xi_{k'} = (F P^dag)_{k'} (P P^dag)_{k'}^+ (ISDF Hadamard-Gram form)
    with both Grams from :func:`_fit_gram_rows` (one k-grid FFT convolution per slab of grid
    rows: N_r N_xi N_k log N_k, no (k', q) pair loop); the sphere coefficients
    S_{k'}(nu, G) = N^-1/2 sum_r Xi_{k'}(r, nu) e^{-iG.r} accumulate slab by slab (a DFT GEMM,
    N_G N_r N_xi per k'), so no k' ever holds Xi on the whole grid.

    Returns ``U (nk, r, ns, ngkmax)``, ``R (nk, r, N_xi ns)`` (S = U R per k'), ``ranks (nk,)``.
    """
    grid = ctx["grid"]
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    n_r = int(np.prod(grid))
    kgrid, gidx, order, _ = kgrid_tables(ctx["kvecs"])
    qv = np.asarray(ctx["qvecs"])
    qg = jnp.asarray(q_grid_index(qv, kgrid))
    kv = np.asarray(ctx["kvecs"])
    pts = np.asarray(pts)
    nxi = len(pts)
    uc = _occ_cells(ctx)                                           # (nk, N_r, nocc ns)
    pts_j = jnp.asarray(pts)
    upts = uc[:, pts_j]
    cells = [jnp.asarray(c) for c in cells]
    cpts = [c[:, pts_j] for c in cells]
    ph_box_k = jnp.asarray(_box_phase(kv, grid))
    ph_pts_k = jnp.asarray(cg.point_phase(kv, pts, grid))
    ph_box_q = jnp.asarray(_box_phase(qv, grid))
    ph_pts_q = jnp.asarray(cg.point_phase(qv, pts, grid))
    ops = (uc, upts, ph_box_k, ph_pts_k, cells, cpts, ph_box_q, ph_pts_q, qg,
           jnp.asarray(order), jnp.asarray(gidx))
    slab = max(1, int(slab_bytes // (16.0 * nk * nxi)))
    # P P^dag per k' (rows = the points), then its pseudo-inverse
    PP = jnp.concatenate([_fit_gram_rows(pts_j[i:i + slab], *ops, kgrid=kgrid)
                          for i in range(0, nxi, slab)], axis=1)   # (nk, N_xi, N_xi)
    Pinv = jnp.stack([cg.herm_pinv_power(PP[k], -1.0, rcond) for k in range(nk)])
    del PP
    arr = ctx["arr"]
    G = jnp.stack([arr["Gx"], arr["Gy"], arr["Gz"]], -1).astype(jnp.float64)   # (nk, ngk, 3)
    mask = arr["mask"]
    rfrac = jnp.asarray(_grid_frac(np.arange(n_r), grid))
    Sg = jnp.zeros((nk, int(ctx["ngkmax"]), nxi), jnp.complex128)
    for i in range(0, n_r, slab):
        rows = jnp.arange(i, min(n_r, i + slab))
        Xi = _fit_gram_rows(rows, *ops, kgrid=kgrid) @ Pinv                     # (nk, n, N_xi)
        E = jnp.exp(-2j * jnp.pi * jnp.einsum("kgi,ri->kgr", G, rfrac[rows]))
        Sg = Sg + (E * mask[:, :, None]) @ Xi
    Sg = Sg / math.sqrt(n_r)
    psi_L = arr["psi_L"]
    Us, Rs, ranks = [], [], []
    for kp in range(nk):
        S = _sources_q_svd(Sg[kp].T, psi_L[kp], ns=ns)
        Sm = S.reshape(S.shape[0], -1).T                           # (ns ngk, N_xi ns)
        Uk, sv, Vh = jnp.linalg.svd(Sm, full_matrices=False)
        sv_h = np.asarray(sv)
        r = int(np.sum(sv_h > _RANGE_RTOL * sv_h[0]))
        Us.append(Uk[:, :r].T)
        Rs.append(sv[:r, None] * Vh[:r])
        ranks.append(r)
    rmax = max(ranks)
    U = jnp.stack([jnp.pad(u, ((0, rmax - u.shape[0]), (0, 0))) for u in Us])
    R = jnp.stack([jnp.pad(x, ((0, rmax - x.shape[0]), (0, 0))) for x in Rs])
    ngk = int(ctx["ngkmax"])
    return U.reshape(U.shape[0], rmax, ns, ngk), R, np.asarray(ranks)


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
    sized so the block's accumulators fit ``block_bytes``.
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


def propagator_moments(ctx, U, coef, *, mesh=None):
    """``M (N_s, nk, r, r)`` from Gram moments (doubling: p/2 H-applications per vector).

    ``gw.high_band_response.chebyshev_moments_high`` with ``mesh``: the k' rows
    are sharded over every device of the mesh (one device: the single-device
    kernel).  The k'-sharded result is gathered to every process
    (``common.collectives.gather_to_host``) for the point-space stages, which
    run process-locally in this proof of concept.
    """
    from . import high_band_response as hbr
    M = hbr.chebyshev_moments_high(ctx, U, coef=jnp.asarray(coef), gram=True, mesh=mesh)
    if mesh is not None and mesh.devices.size > 1:
        from common.collectives import gather_to_host
        M = jnp.asarray(gather_to_host(M))          # every process: the whole M (PoC)
    return M


def spans_q_space(ctx, ranks):
    """True when every k' source basis U spans the whole excluded space Q_k'.

    Then Q A_s(H) Q U = U M_s exactly (U U^dag = Q on the k' sphere): the
    back-projection needs no vector accumulators (small cells, 2 N_xi >= ns N_G).
    """
    ngk = np.asarray(ctx["arr"]["mask"]).sum(axis=1)
    dim_q = int(ctx["ns"]) * ngk - int(ctx["n_L"])
    return bool(np.all(np.asarray(ranks) == dim_q))


# ═══════════════════════════════════════════════════════════════════════
#  (B6) point-space forms
# ═══════════════════════════════════════════════════════════════════════

@functools.partial(jax.jit, static_argnames=("kgrid", "ns"))
def _kappa_tile(M_s, R, Rc, ph, phc, psi, psic, B_s, order, refl_order, qg, *, kgrid, ns):
    """sum_{sigma sigma'} sum_k G~_s(k+q) o Gocc_s(k) on a column tile, wedge q rows.

    M_s (nk, r, r); R (nk, r, X); Rc (nk, r, Xt); ph (nk, X), phc (nk, Xt) the
    e^{ik.r_nu} per (nu, sigma) row/column; psi (nk, nocc, X), psic the point
    values psi_vk sigma(r_nu); B_s (nk, nocc).  Returns (nq_w, X/ns, Xt/ns).
    """
    G = jnp.einsum("kai,kaj->kij", jnp.conj(R), jnp.einsum("kab,kbj->kaj", M_s, Rc))
    Gt = ph[:, :, None] * G * jnp.conj(phc)[:, None, :]
    Go = jnp.einsum("kv,kvi,kvj->kij", B_s.astype(jnp.complex128), jnp.conj(psi), psic)
    corr = cg.kgrid_convolution(Gt[order], Go[refl_order], kgrid)    # sum_k G~[k+q] Go[k]
    c = corr[qg]
    nq = c.shape[0]
    return c.reshape(nq, c.shape[1] // ns, ns, c.shape[2] // ns, ns).sum(axis=(2, 4))


def point_forms(ctx, M, R, pts, kern, field_pts, *, tile=None, tile_bytes=1e9):
    """(B6) ``Yt_u,q^dag kappa_u,q Yt_u,q`` for every frequency u and wedge q.

    ``field_pts[u][iq]`` : (N_xi, m) point values of the fields Y = v^1/2 X
    contracted at frequency u (B6).  Returns ``forms[u][iq]`` (m, m).
    """
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    grid = ctx["grid"]
    kgrid, _, order, refl_order = kgrid_tables(ctx["kvecs"])
    qg = jnp.asarray(q_grid_index(ctx["qvecs"], kgrid))
    nxi = len(pts)
    if tile is None:
        tile = max(1, min(nxi, int(tile_bytes // (16.0 * nk * nxi * ns * ns))))
    ph1 = cg.point_phase(np.asarray(ctx["kvecs"]), pts, grid)       # (nk, N_xi)
    ph = jnp.asarray(np.repeat(ph1, ns, axis=1))                     # (nk, X) (nu, sigma)
    uc = ctx["arr"]["u_occ_r"]
    nocc = uc.shape[1]
    up = uc.reshape(nk, nocc, ns, -1)[:, :, :, jnp.asarray(pts)]     # (nk, nocc, ns, N_xi)
    psi = jnp.moveaxis(up, 2, 3).reshape(nk, nocc, nxi * ns) * ph[:, None, :]
    B = jnp.asarray(kern["B"])
    freq = np.asarray(kern["freq"])
    nu_f = len(field_pts)
    nq = len(ctx["qvecs"])
    forms = [[0.0 for _ in range(nq)] for _ in range(nu_f)]
    pref = float(ctx["n_deg"]) / nk
    order_j, refl_j = jnp.asarray(order), jnp.asarray(refl_order)
    for t0 in range(0, nxi, tile):
        t1 = min(nxi, t0 + tile)
        cols = jnp.arange(t0 * ns, t1 * ns)
        Rc, phc, psic = R[:, :, cols], ph[:, cols], psi[:, :, cols]
        kap = [None] * nu_f
        for s in range(M.shape[0]):
            c = _kappa_tile(M[s], R, Rc, ph, phc, psi, psic, B[s], order_j, refl_j, qg,
                            kgrid=kgrid, ns=ns)
            iu = int(freq[s])
            kap[iu] = c if kap[iu] is None else kap[iu] + c
        for iu in range(nu_f):
            if kap[iu] is None:
                continue
            for iq in range(nq):
                Yq = field_pts[iu][iq]
                forms[iu][iq] = forms[iu][iq] + jnp.conj(Yq).T @ (kap[iu][iq] @ Yq[t0:t1])
    return [[pref * f for f in fu] for fu in forms]


# ═══════════════════════════════════════════════════════════════════════
#  (B7) back-projection of the first block
# ═══════════════════════════════════════════════════════════════════════

@functools.partial(jax.jit, static_argnames=("kgrid", "grid", "ns"))
def _backproj_block(eta_s, Rb, flat, mask, ph_box, phb, ucon, psib, B_s, order, refl_order,
                    qg, *, kgrid, grid, ns):
    """T_q(nu, r) of (B7) for one term and one block of points (both sigma').

    eta_s (nk, r, ns, ngk); Rb (nk, r, Xb); ph_box (nk, N_r) e^{ik.r}; phb (nk, Xb)
    e^{ik.r_nu}; ucon (nk, nocc, ns, N_r) conj(psi_vk sigma(r)) = conj(e^{ik.r} u);
    psib (nk, nocc, Xb) psi_vk sigma'(r_nu).  Returns (nq_w, N_r, Xb/ns).
    """
    n = int(np.prod(grid))
    nk = eta_s.shape[0]
    eS = jnp.einsum("kasg,kaj->kjsg", eta_s, Rb) * mask[:, None, None, :]
    er = jax.vmap(lambda c, f: cg.scatter_to_box(c, f, grid))(eS, flat)
    er = er.reshape(nk, eS.shape[1], ns, n) / math.sqrt(n)                # IFFT_o
    et = er * ph_box[:, None, None, :] * jnp.conj(phb)[:, :, None, None]   # (nk, Xb, ns, N_r)
    et = jnp.moveaxis(et, 1, 3)                                            # (nk, ns, N_r, Xb)
    go = jnp.einsum("kv,kvsr,kvj->ksrj", B_s.astype(jnp.complex128), ucon, psib)
    corr = cg.kgrid_convolution(et[order], go[refl_order], kgrid)        # sum_k go[k] et[k+q]
    c = corr[qg].sum(axis=1)                                               # sigma: (nq, N_r, Xb)
    nq = c.shape[0]
    return c.reshape(nq, n, c.shape[2] // ns, ns).sum(axis=3)


#: Box bytes per back-projection block (one (nk, ns, ns, N_r) slab per point): the floor
#: and cap of the free-memory sizing.  The fixed 1e9 it replaces gave 17-point blocks on
#: Si SOC 4x4x4 (118 blocks x 16 terms = 1888 jit calls + 1888 x (2 u x 8 q) eager
#: gather/FFT/GEMM sequences): 18.6 s of 81.8 s GPU-idle in dispatch (PA nsys 2026-12-11).
_BACKPROJ_BYTES_MIN, _BACKPROJ_BYTES_MAX = 1e9, 6e9


def _backproj_block_bytes():
    """Box bytes per back-projection block: 1/8 of the high-band budget (80 % of the
    free device pool; the block's temporaries are a few box slabs), clamped to
    [_BACKPROJ_BYTES_MIN, _BACKPROJ_BYTES_MAX]; the floor when the backend reports
    no memory statistics.  Every process takes the smallest (one compiled block shape)."""
    from . import high_band_response as hbr
    budget = hbr._device_budget(None)
    nbytes = (_BACKPROJ_BYTES_MIN if budget is None else
              float(min(_BACKPROJ_BYTES_MAX, max(_BACKPROJ_BYTES_MIN, budget / 8.0))))
    if jax.process_count() > 1:
        from common.collectives import all_gather_processes
        nbytes = float(np.min(all_gather_processes(np.array([nbytes]))))
    return nbytes


def back_projection(ctx, eta, R, pts, kern, field_pts, sphere_flat_q, *, block=None,
                    block_bytes=None, M=None):
    """(B7) ``K X`` restricted to the density spheres, before the v^1/2 factor.

    ``field_pts[iq]`` (N_xi, m) points of Y = v^1/2 X; ``sphere_flat_q[iq]``
    (D_q,) flat box index of the density sphere rows.  Returns per frequency u
    and wedge q the D_q x m array (n_deg/N_k) sum_r e^{-i(q+G).r} sum_nu Yt T_q,
    i.e. -chi_H(iu) Y on the sphere (multiply by v^1/2 for K X).

    ``eta`` : (N_s, nk, r, ns, ngk) the vectors Q A_s Q U; or, with ``M``
    (N_s, nk, r, r) given, the basis U itself (eta_s = U M_s, valid when U
    spans the k' Q space, :func:`spans_q_space`).
    """
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    grid = ctx["grid"]
    n = int(np.prod(grid))
    kgrid, _, order, refl_order = kgrid_tables(ctx["kvecs"])
    qv = np.asarray(ctx["qvecs"])
    qg = jnp.asarray(q_grid_index(qv, kgrid))
    nxi = len(pts)
    if block is None:
        if block_bytes is None:
            block_bytes = _backproj_block_bytes()
        block = max(1, min(nxi, int(block_bytes // (16.0 * nk * ns * ns * n))))
    kv = np.asarray(ctx["kvecs"])
    ph_box = jnp.asarray(_box_phase(kv, grid))                        # (nk, N_r)
    ph1 = cg.point_phase(kv, pts, grid)
    ph = jnp.asarray(np.repeat(ph1, ns, axis=1))                      # (nk, X)
    uc = ctx["arr"]["u_occ_r"]
    nocc = uc.shape[1]
    ucon = jnp.conj(uc.reshape(nk, nocc, ns, n) * ph_box[:, None, None, :])
    up = uc.reshape(nk, nocc, ns, n)[:, :, :, jnp.asarray(pts)]
    psi = jnp.moveaxis(up, 2, 3).reshape(nk, nocc, nxi * ns) * ph[:, None, :]
    flat, mask = _sphere_flat(ctx)
    B = jnp.asarray(kern["B"])
    freq = np.asarray(kern["freq"])
    nu_f = int(freq.max()) + 1
    nq = len(qv)
    box_q = [jnp.asarray(_box_phase(-qv[iq][None], grid)[0]) for iq in range(nq)]   # e^{-iq.r}
    out = [[jnp.zeros((len(sphere_flat_q[iq]), field_pts[iq].shape[1]), jnp.complex128)
            for iq in range(nq)] for _ in range(nu_f)]
    order_j, refl_j = jnp.asarray(order), jnp.asarray(refl_order)
    for t0 in range(0, nxi, block):
        t1 = min(nxi, t0 + block)
        cols = jnp.arange(t0 * ns, t1 * ns)
        Rb, phb, psib = R[:, :, cols], ph[:, cols], psi[:, :, cols]
        T = [None] * nu_f
        for s in range(B.shape[0]):
            if M is None:
                e_s, Rs = eta[s], Rb
            else:
                e_s, Rs = eta, jnp.einsum("kab,kbj->kaj", M[s], Rb)
            c = _backproj_block(e_s, Rs, flat, mask, ph_box, phb, ucon, psib, B[s],
                                order_j, refl_j, qg, kgrid=kgrid, grid=grid, ns=ns)
            iu = int(freq[s])
            T[iu] = c if T[iu] is None else T[iu] + c
        for iu in range(nu_f):
            for iq in range(nq):
                f = jnp.moveaxis(T[iu][iq], 0, 1) * box_q[iq][None, :]       # (nb, N_r)
                Zq = n * cg.gather_from_box(f.reshape((-1,) + tuple(grid)),
                                            sphere_flat_q[iq], grid)          # (nb, D_q)
                out[iu][iq] = out[iu][iq] + Zq.T @ field_pts[iq][t0:t1]
    pref = float(ctx["n_deg"]) / nk
    return [[pref * o for o in ou] for ou in out]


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


def _reuse_basis(U1, U2, R2, tol=1e-9):
    """R2 in U1's basis when span U2 ⊂ span U1 on every k' (else None)."""
    C = jnp.einsum("kisg,kjsg->kij", jnp.conj(U1), U2)                # (nk, r1, r2)
    res = U2 - jnp.einsum("kisg,kij->kjsg", U1, C)
    n2 = jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(U2) ** 2, axis=(1, 2, 3)), 1e-300))
    rel = np.asarray(jnp.sqrt(jnp.sum(jnp.abs(res) ** 2, axis=(1, 2, 3))) / n2)
    if float(rel.max()) > tol:
        return None, float(rel.max())
    return jnp.einsum("kij,kjx->kix", C, R2), float(rel.max())


def compressed_closure(ctx, fields, freqs, *, n_xi, kernel_rtol=1e-9, tile=None, block=None,
                       two_blocks=True, report=None, mesh=None):
    """B_H - V on every wedge q for every GN frequency u in ``freqs`` (Ry).

    Parameters
    ----------
    ctx : ``gw.high_band_response`` context whose ``qvecs`` are the wedge rows.
    fields : list (wedge q) of dicts with ``F`` (D_q, m) = v^1/2 Z, ``sqrt_v``
        (D_q,), ``gvecs`` (D_q, 3) Miller rows of the density sphere
        (:func:`gw.screening_sternheimer.high_band_fields`).
    freqs : sequence of u >= 0 (z = i u), Ry.
    n_xi : int — interpolation points per pass (N_xi).
    mesh : Mesh or None — the Chebyshev passes shard the k' rows over it
        (``chebyshev_moments_high(mesh=)``); the other stages run on one device.

    Returns
    -------
    corr : dict u -> list (wedge q) of (m, m) F^dag dY = B_H - V (Hermitian).
    stats : dict (timings, ranks, H-applications, kernel terms, j = 1 forms).
    """
    from .screening_sternheimer import _range_basis
    if ctx.get("sharded"):
        raise ValueError(
            "GATE high_band_compressed_sharded: got a high-band context distributed over "
            "processes (build_high_band_context(mesh=)); want the whole context on one "
            "process; why: the point-space stages (ISDF fit, G_s tiles, the k-grid FFT and "
            "the back-projection) are single-process in this proof of concept; fix: one "
            "rank, or screening_high_band = sternheimer")
    grid = ctx["grid"]
    t_all = time.perf_counter()
    st = dict(n_xi=int(n_xi), times={})
    arr = ctx["arr"]
    kern = separable_kernel(np.asarray(arr["e_occ"]), np.asarray(arr["a"]),
                            np.asarray(arr["b"]), list(freqs), rtol=kernel_rtol)
    st.update(n_terms=kern["n_terms"], degree=kern["degree"], sep_err=kern["sep_err"])
    nq = len(fields)
    qv = np.asarray(ctx["qvecs"])
    flat_q, sv, Qf, SVh, y_train, y_con = [], [], [], [], [], []
    for iq, f in enumerate(fields):
        if not np.allclose(np.asarray(f["q_frac"]), qv[iq], atol=1e-8):
            raise ValueError("GATE high_band_compressed_q: the context's q rows are not "
                             "the fields' wedge rows")
        fl = _flat_unique(f["gvecs"], grid)
        s = jnp.asarray(f["sqrt_v"])
        Q, sh = _range_basis(jnp.asarray(f["F"]))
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

    def tick(name, t0):
        st["times"][name] = st["times"].get(name, 0.0) + time.perf_counter() - t0
        return time.perf_counter()

    # ---- pass 1: sources trained on v^1/2 F, vector Chebyshev, forms, back-projection
    t0 = time.perf_counter()
    cells = [field_cells(y, fl, grid) for y, fl in zip(y_train, flat_q)]
    pts1 = select_points(ctx, cells, n_xi)
    t0 = tick("points1", t0)
    U1, R1, rk1 = build_sources(ctx, cells, pts1)
    del cells
    t0 = tick("sources1", t0)
    invariant = spans_q_space(ctx, rk1)
    if invariant:
        M1 = propagator_moments(ctx, U1, kern["coef"], mesh=mesh)
        eta = U1
        n_app = (int(kern["degree"]) + 1) // 2
    else:
        eta, M1 = propagator_vectors(ctx, U1, kern["coef"])
        n_app = int(kern["degree"])
    M1.block_until_ready()
    t0 = tick("chebyshev1", t0)
    st["source_rank1"] = [int(rk1.min()), int(rk1.max())]
    st["sources_span_Q"] = invariant
    st["h_applies1"] = int(ctx["nk"]) * int(U1.shape[1]) * n_app
    nu_f = len(freqs)
    fp1 = [field_points(y, fl, grid, qv[iq], pts1) for iq, (y, fl) in enumerate(zip(y_con, flat_q))]
    forms1 = point_forms(ctx, M1, R1, pts1, kern, [fp1] * nu_f, tile=tile)
    t0 = tick("forms1", t0)
    st["forms_j1"] = forms1
    if not two_blocks:
        del eta
        forms, W = forms1, [[Q for Q in Qf] for _ in range(nu_f)]
    else:
        KQ = back_projection(ctx, eta, R1, pts1, kern, fp1, flat_q, block=block,
                             M=M1 if invariant else None)
        del eta
        t0 = tick("backproj1", t0)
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
        if max(max(d) for d in st["block2_dims"]) == 0:
            forms = forms1                              # span F is K-invariant: j = 1 exact
        else:
            from common.collectives import spill_to_host, restore_from_host
            # M_1 (N_s N_k r^2, the largest array) waits in host RAM while the
            # pass-2 sources are fitted; it comes back if span S2 ⊂ span S1.
            M1_host = spill_to_host(M1)
            del M1, R1
            cells2 = [field_cells(jnp.concatenate(ys, axis=1), fl, grid)
                      for ys, fl in zip(y2, flat_q)]
            pts2 = select_points(ctx, cells2, n_xi, seed=23)
            t0 = tick("points2", t0)
            U2, R2, rk2 = build_sources(ctx, cells2, pts2)
            del cells2
            t0 = tick("sources2", t0)
            st["source_rank2"] = [int(rk2.min()), int(rk2.max())]
            R2r, res = _reuse_basis(U1, U2, R2)
            st["pass2_basis_residual"] = res
            if R2r is not None:
                M2, R2 = restore_from_host(M1_host, consume=True), R2r   # same propagator
                st["h_applies2"] = 0
            else:
                del M1_host
                M2 = propagator_moments(ctx, U2, kern["coef"], mesh=mesh)
                st["h_applies2"] = int(ctx["nk"]) * int(U2.shape[1]) * (int(kern["degree"]) + 1) // 2
            M2.block_until_ready()
            del U1, U2
            t0 = tick("chebyshev2", t0)
            fp2 = [[field_points(sv[iq][:, None] * W[iu][iq], flat_q[iq], grid, qv[iq], pts2)
                    for iq in range(nq)] for iu in range(nu_f)]
            forms = point_forms(ctx, M2, R2, pts2, kern, fp2, tile=tile)
            t0 = tick("forms2", t0)
    corr = {}
    for iu, u in enumerate(freqs):
        out = []
        for iq in range(nq):
            r = int(Qf[iq].shape[1])
            KW = 0.5 * (forms[iu][iq] + jnp.conj(forms[iu][iq]).T)
            Ainv = jnp.linalg.inv(jnp.eye(KW.shape[0], dtype=KW.dtype) + KW)[:r, :r]
            X = jnp.conj(SVh[iq]).T @ ((Ainv - jnp.eye(r, dtype=KW.dtype)) @ SVh[iq])
            out.append(0.5 * (X + jnp.conj(X).T))
        corr[float(u)] = out
    st["seconds"] = time.perf_counter() - t_all
    if report is not None:
        report.update(st)
    log.info(f"  [high-band compressed] N_xi {n_xi}, terms {kern['n_terms']} (degree "
             f"{kern['degree']}), source rank {st['source_rank1']}, block-2 dims "
             f"{st.get('block2_dims')}, H-applies {st['h_applies1']} + "
             f"{st.get('h_applies2', 0)}, {st['seconds']:.1f} s "
             f"({', '.join(f'{k} {v:.1f}' for k, v in st['times'].items())})")
    return corr, st


# ═══════════════════════════════════════════════════════════════════════
#  The seam in gw.screening_sternheimer (screening_high_band = compressed)
# ═══════════════════════════════════════════════════════════════════════

#: Vectors per k in one batched H application (bounds the FFT working set of
#: the nk x r source stack; throughput is flat above ~16, K's measurement).
VECTOR_BATCH = 32


def prepare_state(ctx, fields, config, *, mesh=None):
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
    n_mu = min(int(fields[0]["F"].shape[1]), max(int(f["F"].shape[0]) for f in fields))
    ratio = float(config.screening.high_band_xi_per_mu)
    grid_n = int(np.prod(ctx["grid"]))
    n_xi = min(int(round(ratio * n_mu)), grid_n)
    return dict(ctx=ctx, fields=fields, freqs=us, n_xi=n_xi, cache={}, mesh=mesh,
                kernel_rtol=(float(getattr(config.screening, "high_band_kernel_rtol", 0.0))
                             or min(1e-9, float(config.screening.high_band_tol))))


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
                                      report=rep, mesh=state.get("mesh"))
        state["cache"].update(corr)
        if stats is not None:
            stats.append(dict(role=role, backend="compressed",
                              **{k: v for k, v in st.items()
                                 if k not in ("forms_j1", "KQ")}))
    return state["cache"][key]
