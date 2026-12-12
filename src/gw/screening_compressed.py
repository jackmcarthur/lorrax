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
#  Layout L1: the k' rows over every mesh device
# ═══════════════════════════════════════════════════════════════════════
#
# Every per-k' object (u_occ_r, the sources U and R, M_s, eta, the G~ tiles)
# lives on the device that owns its k' row: the rows are block-distributed over
# ALL mesh devices (flattened ('x', 'y'); the distributed context of
# ``gw.high_band_response.build_high_band_context(mesh=)``).  The k sums are the
# only couplings between rows:
#   points  the Khatri-Rao sketch is a sum over k: per-device partial sums,
#           psum-scattered over the box points, then the column-distributed
#           pivoted QR (``complement_green.product_points(mesh=)``);
#   fit Grams, kappa, back-projection  the cyclic k-grid correlation: one
#           all-to-all moves the local k rows of a column block to every device
#           (each then holds ALL k of 1/P of the columns), the FFT over the k
#           grid runs locally, and the result either returns per k' by the
#           inverse all-to-all (fit Grams) or stays column-sharded and is
#           contracted to (m, m) / (D_q, m) partial forms summed once (kappa,
#           back-projection);
#   Chebyshev   ``chebyshev_moments_high(mesh=)``, row-local (K3/K4).
# Small replicated objects (fields, forms, the Galerkin closure, per-k tables)
# stay on the host / the process's own device.  On one device the bodies run
# without collectives: the single-device programs are the pre-L1 ones.

def _axes(mesh):
    """The mesh axes the k' rows are sharded over, or None (one device)."""
    if mesh is None or int(mesh.devices.size) <= 1:
        return None
    return tuple(mesh.axis_names)


def _nd(mesh):
    return 1 if _axes(mesh) is None else int(mesh.devices.size)


def _spec(mesh, code):
    """PartitionSpec of a layout code: ``K`` rows (axis 0) over the mesh, ``R``
    replicated, ``C1`` / ``C2`` axis 1 / 2 over the mesh."""
    from jax.sharding import PartitionSpec as P
    ax = _axes(mesh)
    return {"R": P(), "K": P(ax), "C1": P(None, ax), "C2": P(None, None, ax)}[code]


@functools.lru_cache(maxsize=None)
def _rows_fn_cached(body, mesh, ins, outs, static):
    fn = functools.partial(body, axes=_axes(mesh), **dict(static))
    if mesh is None:
        return jax.jit(fn)
    from jax import shard_map
    sp = (lambda c: _spec(mesh, c) if isinstance(c, str) else tuple(_spec(mesh, x) for x in c))
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=tuple(sp(c) for c in ins),
                             out_specs=sp(outs), check_vma=False))


def _rows_fn(body, mesh, ins, outs, **static):
    """``body(*args, axes=..., **static)`` jitted: a ``shard_map`` over every mesh
    device with the specs of the codes ``ins`` / ``outs`` (:func:`_spec`), or the
    plain body (``axes=None``) on one device.  Cached per (body, mesh, statics)."""
    return _rows_fn_cached(body, mesh if _axes(mesh) else None, tuple(ins),
                           outs if isinstance(outs, str) else tuple(outs),
                           tuple(sorted(static.items())))


def _put(x, mesh, code="R"):
    """A host / process-local value identical on every process -> the global array of
    layout ``code`` (one device: ``jnp.asarray``)."""
    if _axes(mesh) is None:
        return jnp.asarray(x)
    if isinstance(x, jax.Array) and not x.is_fully_addressable:
        return x
    from . import high_band_response as hbr
    return hbr._mesh_put(np.asarray(x), mesh, _spec(mesh, code))


def _host(x):
    """A global or local array -> host numpy on every process (replicated: no collective)."""
    from common.collectives import gather_to_host
    return gather_to_host(x)


def _ctx_rows(ctx, key, mesh):
    """``ctx['arr'][key]`` with its k rows on the mesh (``K``): as stored in a
    distributed context, put once (cached) from a resident one."""
    arr = ctx["arr"][key]
    if _axes(mesh) is None or ctx.get("sharded"):
        return arr
    cache = ctx.setdefault("_l1_rows", {})
    if (mesh, key) not in cache:
        cache[(mesh, key)] = _put(np.asarray(arr), mesh, "K")
    return cache[(mesh, key)]


def _ctx_host(ctx, key):
    """A small per-k / per-q table of the context on the host (both context kinds)."""
    from . import high_band_response as hbr
    out = hbr._host(ctx, key)
    return np.asarray(out)[:int(ctx["nk"])] if key in ("e_L", "e_occ", "a", "b", "mask", "Gx",
                                                       "Gy", "Gz") else np.asarray(out)


def _check_rows(ctx, mesh):
    nd = _nd(mesh)
    if int(ctx["nk"]) % nd:
        raise ValueError(
            f"GATE high_band_compressed_rows: {ctx['nk']} k' rows on {nd} devices; want a "
            "multiple (layout L1 block-distributes the k' rows with no padding); fix: a "
            "device count dividing the k grid")
    if ctx.get("sharded") and (_axes(mesh) is None or mesh != ctx["mesh"]):
        raise ValueError("GATE high_band_compressed_sharded: the distributed context needs "
                         "its own build mesh (mesh=ctx['mesh'])")


def _pad_to(n, nd):
    return -(-int(n) // nd) * nd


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


def _sphere_flat(ctx, host=False):
    """Flat box index of every k sphere slot (pad slots -> 0, masked), ``(nk, ngkmax)``
    (host numpy with ``host``)."""
    G = np.stack([_ctx_host(ctx, "Gx"), _ctx_host(ctx, "Gy"), _ctx_host(ctx, "Gz")], -1)
    mask = _ctx_host(ctx, "mask")
    flat = cg.flat_box_index(np.where(mask[..., None], G, 0), ctx["grid"])
    if host:
        return flat, mask
    return jnp.asarray(flat), jnp.asarray(mask)


# ═══════════════════════════════════════════════════════════════════════
#  Fields on the density sphere: cells and point values
# ═══════════════════════════════════════════════════════════════════════

def field_cells(Y, flat_q, grid):
    """``c_b(r) = sum_G Y(G, b) e^{iG.r}``: ``Y (D, m)`` -> ``(m, N_r)``."""
    return cg.scatter_to_box(jnp.asarray(Y).T, flat_q, grid).reshape(Y.shape[1], -1)


def _cells_body(Ys, flats, *, grid, axes):
    return [field_cells(y, f, grid) for y, f in zip(Ys, flats)]


def _field_cells(Ys, flats, grid, mesh):
    """``[field_cells(Y_q)]`` per wedge q: process-local on one device, replicated global
    arrays (every device transforms its own copy) on a mesh."""
    if _axes(mesh) is None:
        return [field_cells(y, fl, grid) for y, fl in zip(Ys, flats)]
    return _rows_fn(_cells_body, mesh, ("R", "R"), "R", grid=tuple(grid))(
        [_put(_host(y), mesh) for y in Ys], [_put(_host(f), mesh) for f in flats])


def field_points(Y, flat_q, grid, q, pts):
    """``Yt[nu, b] = e^{iq.r_nu} c_b(r_nu)``, ``(N_xi, m)``."""
    c = field_cells(Y, flat_q, grid)
    ph = jnp.asarray(cg.point_phase(np.asarray(q)[None], pts, grid)[0])
    return ph[:, None] * c[:, jnp.asarray(pts)].T


# ═══════════════════════════════════════════════════════════════════════
#  (B3) points, interpolating vectors, sources
# ═══════════════════════════════════════════════════════════════════════

def _occ_cells(ctx, mesh=None):
    """u_vk(r) as ``(nk, N_r, nocc * ns)`` (ortho normalised; k rows on the mesh, ``K``)."""
    u = _ctx_rows(ctx, "u_occ_r", mesh)
    nk, nocc, ns = u.shape[:3]
    return jnp.moveaxis(u.reshape(nk, nocc * ns, -1), 1, 2)


def _sketch_body(uc, ph, gam, rs, cells, eta, rt, *, axes):
    """(C1) the Khatri-Rao sketch, transposed ``(n_sk, N_r)``: the local k rows' partial
    sum; with ``axes`` psum-scattered over the box points (this device's column block).
    uc (nloc, nocc, ns, *grid); ph (nloc, nq, N_r) e^{iG0.r}; gam (nloc, nq, n_sk) and
    rs (nq, n_sk) the random weights and points of the orbital factor; cells (m_q, N_r)
    per wedge q, eta / rt (nq, n_sk) those of the field factor, replicated.  Both factors
    of column s are GAUGE-INVARIANT kernels at random points: sum_k gam_ks e^{iG0.r}
    rho_k(r, r_s), rho_k(r, r') = sum_v u_vk(r) conj(u_vk(r')), and eta_s sum_b c_qb(r)
    conj(c_qb(rt_s)) (= the kernel of F F^dag: no dependence on the SVD basis of F)."""
    nloc, n_r = uc.shape[0], int(np.prod(uc.shape[3:]))
    u = jnp.moveaxis(uc.reshape(nloc, -1, n_r), 1, 2)                 # (nloc, N_r, nocc ns)
    sk = jnp.zeros((n_r, eta.shape[1]), jnp.complex128)
    for iq, c in enumerate(cells):
        g = jnp.conj(jnp.swapaxes(u[:, rs[iq], :], 1, 2)) * gam[:, iq, None, :]   # (nloc, n_o, n_sk)
        A = jnp.einsum("kr,kro,kos->rs", ph[:, iq], u, g)
        h = jnp.conj(c[:, rt[iq]]) * eta[iq][None, :]                      # (m_q, n_sk)
        sk = sk + A * (c.T @ h)
    if axes:
        sk = jax.lax.psum_scatter(sk, axes, scatter_dimension=0, tiled=True)
    return sk.T


def select_points(ctx, cells, n_xi, *, seed=11, oversample=32, mesh=None, orbit=None):
    """(C1) points from a Khatri-Rao sketch of the products, summed over wedge q.

    Column j of the sketch is sum_q (sum_k gam_kj e^{iG0 r} rho_k(r, r_j))
    eta_j (sum_b c_qb(r) conj(c_qb(r'_j))) with Gaussians gam, eta and random box points
    r_j, r'_j: a random
    combination of every product of the wedge, at O(N_r (N_k N_v + m) n_sketch) per q.
    The orbital factor is the density matrix rho_k(r, r_j) = sum_v u_vk(r) conj(u_vk(r_j)),
    invariant under rotations of the occupied orbitals: a Gaussian weight per orbital
    is not, and the Rayleigh-Ritz gauge of degenerate (Kramers, symmetry) multiplets
    differs between a resident and a distributed context, so with per-orbital weights
    1 and 4 devices drew different sketches (s16: 315 of 2000 points in common).  The
    field factor likewise: the fields' SVD basis rotates inside degenerate singular
    subspaces when zeta differs at roundoff (ISDF on 1 vs 4 devices).
    ``cells`` : list over wedge q of ``(m_q, N_r)`` field cells (replicated).
    ``mesh`` (L1): each device sums its own k rows, the partial sketches are
    psum-scattered over the box points and the pivoted QR runs column-distributed.
    """
    rng = np.random.default_rng(seed)
    n_sk = int(n_xi) + oversample
    grid = ctx["grid"]
    nk, nq = int(ctx["nk"]), len(cells)
    n_r = int(np.prod(grid))
    if n_r % _nd(mesh):
        raise ValueError(f"GATE high_band_compressed_rows: {n_r} box points on {_nd(mesh)} devices")
    G0 = np.asarray(ctx["G0"])                                          # (nq, nk, 3)
    ph = np.stack([_box_phase(G0[iq], grid) for iq in range(nq)], 1)   # (nk, nq, N_r)
    gam, rs = np.empty((nk, nq, n_sk), np.complex128), np.empty((nq, n_sk), np.int64)
    eta, rt = np.empty((nq, n_sk), np.complex128), np.empty((nq, n_sk), np.int64)
    for iq in range(nq):
        gam[:, iq] = rng.standard_normal((nk, n_sk)) + 1j * rng.standard_normal((nk, n_sk))
        eta[iq] = rng.standard_normal(n_sk) + 1j * rng.standard_normal(n_sk)
        rs[iq], rt[iq] = rng.integers(0, n_r, n_sk), rng.integers(0, n_r, n_sk)
    fn = _rows_fn(_sketch_body, mesh, ("K", "K", "K", "R", "R", "R", "R"), "C1")
    skT = fn(_ctx_rows(ctx, "u_occ_r", mesh), _put(ph, mesh, "K"), _put(gam, mesh, "K"),
             _put(rs, mesh), [_put(c, mesh) for c in cells], _put(eta, mesh), _put(rt, mesh))
    return cg.product_points(skT, int(n_xi), mesh=mesh if _axes(mesh) else None, orbit=orbit)


def _fit_gram_body(rows, keep, uc, upts, ph_box_k, ph_pts_k, cells, cpts, ph_box_q, ph_pts_q,
                   qg, order, gidx, *, kgrid, axes):
    """(B3') the fit cross-Gram F P^dag of the local k' rows on a slab of grid rows, as ONE
    k-grid convolution.

    F P^dag_{k'}(r, nu) = sum_q e^{iG0.(r - r_nu)} rho_{k'-q}(r, nu) B_q(r, nu),
    rho_k = sum_{v sigma} u_vk(r) conj(u_vk(r_nu)),  B_q = sum_b c_qb(r) conj(c_qb(r_nu)),
    and with k + q = k' + G0:  e^{iG0.d} = e^{ik.d} e^{iq.d} e^{-ik'.d}  (d = r - r_nu), so
    F P^dag_{k'} = e^{-ik'.d} sum_q rho~_{k'-q} B~_q,  rho~_k = e^{ik.d} rho_k,  B~_q = e^{iq.d} B_q:
    a cyclic convolution over the k grid (B~_q = 0 off the wedge rows).  Local k rows
    ``uc (nloc, N_r, n_o)``, ``upts (nloc, N_xi, n_o)``, ``ph_*_k`` (nloc, ·); with ``axes``
    the k rows of rho are traded for a block of the slab rows (all-to-all), convolved over
    the whole k grid and traded back.  ``keep (n,)`` zeroes pad rows.  Returns
    (nloc, n, N_xi), list order of k'.
    """
    rho = jnp.einsum("kro,kno->krn", uc[:, rows], jnp.conj(upts))
    rho = rho * ph_box_k[:, rows, None] * jnp.conj(ph_pts_k)[:, None, :]
    rd = rows
    if axes:
        rho = jax.lax.all_to_all(rho, axes, 1, 0, tiled=True)         # (nk, n/P, N_xi)
        nb = rho.shape[1]
        rd = jax.lax.dynamic_slice_in_dim(rows, jax.lax.axis_index(axes) * nb, nb)
    Bt = jnp.zeros(rho.shape, rho.dtype)
    for iq in range(len(cells)):
        b = cells[iq][:, rd].T @ jnp.conj(cpts[iq])
        Bt = Bt.at[qg[iq]].set(b * ph_box_q[iq, rd][:, None] * jnp.conj(ph_pts_q[iq])[None, :])
    conv = cg.kgrid_convolution(rho[order], Bt, kgrid)[gidx]           # list order of k' = k + q
    if axes:
        conv = jax.lax.all_to_all(conv, axes, 0, 1, tiled=True)       # (nloc, n, N_xi)
    out = conv * jnp.conj(ph_box_k[:, rows, None]) * ph_pts_k[:, None, :]
    return out if keep is None else out * keep[None, :, None]


def _pinv_body(PP, *, rcond, axes):
    """(nloc, N_xi, N_xi) P P^dag per k' -> its pseudo-inverse (eigh per k')."""
    return jax.lax.map(lambda M: cg.herm_pinv_power(M, -1.0, rcond), PP)


def _sg_body(Sg, Pinv, G, mask, rfrac, rows, keep, uc, upts, ph_box_k, ph_pts_k, cells, cpts,
             ph_box_q, ph_pts_q, qg, order, gidx, *, kgrid, axes):
    """S_{k'}(nu, G) += sum_r e^{-iG.r} Xi_{k'}(r, nu) over one slab of grid rows (local k')."""
    Xi = _fit_gram_body(rows, keep, uc, upts, ph_box_k, ph_pts_k, cells, cpts, ph_box_q,
                        ph_pts_q, qg, order, gidx, kgrid=kgrid, axes=axes) @ Pinv
    E = jnp.exp(-2j * jnp.pi * jnp.einsum("kgi,ri->kgr", G, rfrac[rows]))
    return Sg + (E * mask[:, :, None]) @ Xi


def _qsvd_body(Sg, psi_L, *, ns, axes):
    """Q (xi_nu e_sigma) and its thin SVD per local k': U (nloc, ns ngk, n), sv, Vh."""
    def one(x):
        S = _sources_q_svd(x[0].T, x[1], ns=ns)
        return tuple(jnp.linalg.svd(S.reshape(S.shape[0], -1).T, full_matrices=False))
    return jax.lax.map(one, (Sg, psi_L))


def _trunc_body(U, sv, Vh, rk, *, rmax, ns, axes):
    """Range basis U (nloc, rmax, ns, ngk) and R = S V^dag (nloc, rmax, X), columns >= r_k' zero."""
    m = (jnp.arange(rmax)[None, :] < rk[:, None]).astype(U.dtype)
    Ut = jnp.swapaxes(U[:, :, :rmax] * m[:, None, :], 1, 2)
    R = sv[:, :rmax, None] * Vh[:, :rmax] * m[:, :, None]
    return Ut.reshape(Ut.shape[:2] + (ns, -1)), R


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


def build_sources(ctx, cells, pts, *, rcond=1e-12, slab_bytes=5e8, mesh=None):
    """(B3) interpolating vectors of every k' at once, mapped to the k' spheres, Q-projected,
    compressed to an orthonormal range basis.

    The least-squares fit Xi_{k'} = (F P^dag)_{k'} (P P^dag)_{k'}^+ (ISDF Hadamard-Gram form)
    with both Grams from :func:`_fit_gram_body` (one k-grid FFT convolution per slab of grid
    rows: N_r N_xi N_k log N_k, no (k', q) pair loop); the sphere coefficients
    S_{k'}(nu, G) = N^-1/2 sum_r Xi_{k'}(r, nu) e^{-iG.r} accumulate slab by slab (a DFT GEMM,
    N_G N_r N_xi per k'), so no k' ever holds Xi on the whole grid.  ``mesh`` (L1): every
    per-k' step runs on the k' row's device; the k-grid convolution trades rows for slab
    rows by an all-to-all (slabs are multiples of the device count, pad rows masked).

    Returns ``U (nk, r, ns, ngkmax)``, ``R (nk, r, N_xi ns)`` (S = U R per k', k' rows on
    the mesh), ``ranks (nk,)`` (host).
    """
    grid = ctx["grid"]
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    nd = _nd(mesh)
    nloc = nk // nd
    n_r = int(np.prod(grid))
    kgrid, gidx, order, _ = kgrid_tables(ctx["kvecs"])
    qv = np.asarray(ctx["qvecs"])
    qg = q_grid_index(qv, kgrid)
    kv = np.asarray(ctx["kvecs"])
    pts = np.asarray(pts)
    nxi = len(pts)
    uc = _occ_cells(ctx, mesh)                                     # (nk, N_r, nocc ns), K
    rep = lambda x: _put(x, mesh)
    ops = (uc, jnp.take(uc, jnp.asarray(pts), axis=1) if _axes(mesh) is None else
           _rows_fn(_take_pts_body, mesh, ("K", "R"), "K", axis=1)(uc, rep(pts)),
           _put(_box_phase(kv, grid), mesh, "K"), _put(cg.point_phase(kv, pts, grid), mesh, "K"),
           [rep(c) for c in cells],
           [_rows_fn(_take_pts_body, mesh, ("R", "R"), "R", axis=1)(c, rep(pts)) if _axes(mesh)
            else c[:, jnp.asarray(pts)] for c in cells],              # on the devices (no host copy)
           rep(_box_phase(qv, grid)), rep(cg.point_phase(qv, pts, grid)), rep(qg),
           rep(order), rep(gidx))
    slab = max(1, int(slab_bytes // (16.0 * nloc * nxi))) * nd
    gram = _rows_fn(_fit_gram_body, mesh, ("R", "R", "K", "K", "K", "K", "R", "R", "R", "R",
                                           "R", "R", "R"), "K", kgrid=kgrid)

    def slabs(idx):
        for i in range(0, len(idx), slab):
            rows = np.asarray(idx[i:i + slab])
            n = len(rows)
            npad = _pad_to(n, nd) - n
            keep = None
            if npad:
                rows = np.concatenate([rows, np.full(npad, rows[0])])
                keep = np.concatenate([np.ones(n), np.zeros(npad)])
            yield n, rep(rows), (None if keep is None else rep(keep))
    # P P^dag per k' (rows = the points), then its pseudo-inverse
    PP = jnp.concatenate([gram(rows, keep, *ops)[:, :n] for n, rows, keep in slabs(pts)],
                         axis=1)                                   # (nk, N_xi, N_xi), K
    Pinv = _rows_fn(_pinv_body, mesh, ("K",), "K", rcond=float(rcond))(PP)
    del PP
    G = jnp.stack([_ctx_rows(ctx, n, mesh) for n in ("Gx", "Gy", "Gz")], -1).astype(jnp.float64)
    mask = _ctx_rows(ctx, "mask", mesh)
    rfrac = rep(_grid_frac(np.arange(n_r), grid))
    sg = _rows_fn(_sg_body, mesh, ("K", "K", "K", "K", "R", "R", "R", "K", "K", "K", "K", "R",
                                   "R", "R", "R", "R", "R", "R"), "K", kgrid=kgrid)
    Sg = _put(np.zeros((nk, int(ctx["ngkmax"]), nxi), np.complex128), mesh, "K")
    for _, rows, keep in slabs(np.arange(n_r)):
        Sg = sg(Sg, Pinv, G, mask, rfrac, rows, keep, *ops)
    Sg = Sg / math.sqrt(n_r)                                       # (nk, ngk, N_xi)
    U, sv, Vh = _rows_fn(_qsvd_body, mesh, ("K", "K"), ("K", "K", "K"), ns=ns)(
        Sg, _ctx_rows(ctx, "psi_L", mesh))
    del Sg
    sv_h = _host(sv)
    ranks = np.sum(sv_h > _RANGE_RTOL * sv_h[:, :1], axis=1)
    rmax = int(ranks.max())
    U, R = _rows_fn(_trunc_body, mesh, ("K", "K", "K", "K"), ("K", "K"), rmax=rmax, ns=ns)(
        U, sv, Vh, _put(ranks, mesh, "K"))
    return U, R, np.asarray(ranks)


def _take_pts_body(uc, pts, *, axis, axes):
    return jnp.take(uc, pts, axis=axis)


# ═══════════════════════════════════════════════════════════════════════
#  (B5) Chebyshev passes
# ═══════════════════════════════════════════════════════════════════════

def _pass_vectors_body(U, Ub, coef, a, b, hargs, psi_L, e_L, lam_star, *, sphere_tx,
                       vector_batch, axes):
    """eta_s = Q A_s(H_lift) Q U_b on a column block and M_s[:, :, b] = U^dag eta_s (local k'
    rows; no collective: every k' is independent)."""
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


def propagator_vectors(ctx, U, coef, *, block_bytes=6e9, mesh=None):
    """Pass-1 form: ``(eta (N_s, nk, r, ns, ngk), M (N_s, nk, r, r))``; p H-applications per vector.

    The Chebyshev recurrence runs on column blocks of U (independent columns),
    sized so the block's accumulators fit ``block_bytes`` (per device).  ``mesh`` (L1):
    the k' rows (U, the H operands, eta, M) on their devices, as K3's moments kernel.
    """
    from . import high_band_response as hbr
    arr = ctx["arr"]
    coef = np.asarray(coef)
    n_s = int(coef.shape[0])
    nk, r = int(U.shape[0]), int(U.shape[1])
    per_col = 16.0 * (nk // _nd(mesh)) * int(U.shape[2]) * int(U.shape[3]) * (n_s + 4)
    nb = max(1, min(r, int(block_bytes // per_col)))
    nblk = -(-r // nb)
    nb = -(-r // nblk)
    pad = nblk * nb - r
    Up = jnp.pad(U, ((0, 0), (0, pad), (0, 0), (0, 0))) if pad else U
    if _axes(mesh) is None:
        hargs, rows = hbr._h_args(arr), arr
        eta = jnp.zeros((n_s,) + Up.shape, jnp.complex128)
        M = jnp.zeros((n_s, nk, r, nblk * nb), jnp.complex128)
        a, b = arr["a"], arr["b"]
    else:
        from jax.sharding import NamedSharding
        _, rows, rep = hbr._mesh_operands(ctx, mesh)
        hargs = hbr._mesh_hargs(rows, rep)
        sh = NamedSharding(mesh, _spec(mesh, "C1"))
        eta = jax.jit(lambda: jnp.zeros((n_s,) + Up.shape, jnp.complex128), out_shardings=sh)()
        M = jax.jit(lambda: jnp.zeros((n_s, nk, r, nblk * nb), jnp.complex128),
                    out_shardings=sh)()
        a, b = rows["a"], rows["b"]
    fn = _rows_fn(_pass_vectors_body, mesh, ("K", "K", "C1", "K", "K",
                                             ("K", "K", "K", "K", "K", "K", "R", "R"),
                                             "K", "K", "K"), ("C1", "C1"),
                  sphere_tx=ctx["sphere_tx"], vector_batch=ctx["vector_batch"])
    coef = _put(coef, mesh, "C1")
    for i in range(nblk):
        eb, mb = fn(U, Up[:, i * nb:(i + 1) * nb], coef, a, b, hargs, rows["psi_L"],
                    rows["e_L"], rows["lam_star"])
        eta, M = _put_block(eta, M, eb, mb, i * nb, axis_eta=2, axis_m=3)
    if pad:
        eta, M = eta[:, :, :r], M[..., :r]
    return eta, M


def propagator_moments(ctx, U, coef, *, mesh=None):
    """``M (N_s, nk, r, r)`` from Gram moments (doubling: p/2 H-applications per vector).

    ``gw.high_band_response.chebyshev_moments_high`` with ``mesh``: the k' rows
    are sharded over every device of the mesh (one device: the single-device
    kernel) and STAY there (L1: M_s is consumed per k' by the point-space forms
    and the back-projection; nothing gathers it).
    """
    from . import high_band_response as hbr
    if _axes(mesh) is None:
        return hbr.chebyshev_moments_high(ctx, U, coef=jnp.asarray(coef), gram=True)
    return hbr.chebyshev_moments_high(ctx, U, coef=np.asarray(coef), gram=True, mesh=mesh,
                                      source_axes=())


def spans_q_space(ctx, ranks):
    """True when every k' source basis U spans the whole excluded space Q_k'.

    Then Q A_s(H) Q U = U M_s exactly (U U^dag = Q on the k' sphere): the
    back-projection needs no vector accumulators (small cells, 2 N_xi >= ns N_G).
    """
    ngk = _ctx_host(ctx, "mask").sum(axis=1)
    dim_q = int(ctx["ns"]) * ngk - int(ctx["n_L"])
    return bool(np.all(np.asarray(ranks) == dim_q))


# ═══════════════════════════════════════════════════════════════════════
#  (B6) point-space forms
# ═══════════════════════════════════════════════════════════════════════

def _kappa_body(M_s, R, Rc, ph, phc, psi, psic, B_s, order, refl_order, qg, *, kgrid, ns, axes):
    """sum_{sigma sigma'} sum_k G~_s(k+q) o Gocc_s(k) on a column tile, wedge q rows.

    Local k' rows: M_s (nloc, r, r); R (nloc, r, X); Rc (nloc, r, Xt); ph (nloc, X), phc
    (nloc, Xt) the e^{ik.r_nu} per (nu, sigma) row/column.  Replicated, every k: psi
    (nk, nocc, X), psic (nk, nocc, Xt) the point values psi_vk sigma(r_nu); B_s (nk, nocc).
    With ``axes`` the k' rows of G~ are traded for a block of its (nu sigma) rows by an
    all-to-all before the k-grid FFT.  Returns (nq_w, X/ns, Xt/ns) (this device's nu block).
    """
    G = jnp.einsum("kai,kaj->kij", jnp.conj(R), jnp.einsum("kab,kbj->kaj", M_s, Rc))
    Gt = ph[:, :, None] * G * jnp.conj(phc)[:, None, :]
    if axes:
        Gt = jax.lax.all_to_all(Gt, axes, 1, 0, tiled=True)           # (nk, X/P, Xt)
        xb = Gt.shape[1]
        psi = jax.lax.dynamic_slice_in_dim(psi, jax.lax.axis_index(axes) * xb, xb, axis=2)
    Go = jnp.einsum("kv,kvi,kvj->kij", B_s.astype(jnp.complex128), jnp.conj(psi), psic)
    corr = cg.kgrid_convolution(Gt[order], Go[refl_order], kgrid)    # sum_k G~[k+q] Go[k]
    c = corr[qg]
    nq = c.shape[0]
    return c.reshape(nq, c.shape[1] // ns, ns, c.shape[2] // ns, ns).sum(axis=(2, 4))


def _forms_body(kap, Yr, Yt, *, axes):
    """This device's partial Yt_q^dag kappa_q Yt_q[tile]: ``kap[u]`` (nq, N_xi/P, Xt/ns) (its
    nu rows), ``Yr[u][q]`` (N_xi, m) (sliced here), ``Yt[u][q]`` (Xt/ns, m).  Returns
    ``[[(1, m, m)]]`` (leading axis: the device)."""
    out = []
    for iu, k in enumerate(kap):
        row = []
        for iq in range(k.shape[0]):
            Y = Yr[iu][iq]
            if axes:
                Y = jax.lax.dynamic_slice_in_dim(Y, jax.lax.axis_index(axes) * k.shape[1],
                                                 k.shape[1], axis=0)
            row.append((jnp.conj(Y).T @ (k[iq] @ Yt[iu][iq]))[None])
        out.append(row)
    return out


def _occ_points(ctx, pts, mesh):
    """psi_vk sigma(r_nu) = e^{ik.r_nu} u_vk sigma(r_nu) for EVERY k, ``(nk, nocc, N_xi ns)``
    ((nu, sigma) columns), and the phases ``ph (nk, N_xi ns)``; replicated (small)."""
    nk, ns = int(ctx["nk"]), int(ctx["ns"])
    nxi = len(pts)
    ph = jnp.asarray(np.repeat(cg.point_phase(np.asarray(ctx["kvecs"]), pts, ctx["grid"]),
                               ns, axis=1))                         # (nk, X) (nu, sigma)
    uc = ctx["arr"]["u_occ_r"]
    nocc = uc.shape[1]
    if _axes(mesh) is None:
        up = uc.reshape(nk, nocc, ns, -1)[:, :, :, jnp.asarray(pts)]
        psi = jnp.moveaxis(up, 2, 3).reshape(nk, nocc, nxi * ns) * ph[:, None, :]
        return psi, ph
    up = _host(_rows_fn(_take_pts_body, mesh, ("K", "R"), "K", axis=2)(
        _ctx_rows(ctx, "u_occ_r", mesh).reshape(nk, nocc * ns, -1), _put(pts, mesh)))
    psi = np.moveaxis(up.reshape(nk, nocc, ns, nxi), 2, 3).reshape(nk, nocc, nxi * ns)
    return _put(psi * np.asarray(ph)[:, None, :], mesh), _put(np.asarray(ph), mesh)


def _pad_points(R, psi, ph, field_pts, nxi, nd, ns):
    """Pad the point axis to a multiple of the device count with exact zeros (R columns,
    point values, field rows): the pad points contribute 0 to every form."""
    npad = _pad_to(nxi, nd) - nxi
    if not npad:
        return R, psi, ph, field_pts, nxi
    z = ns * npad
    pad_y = (lambda Y: jnp.pad(jnp.asarray(Y), ((0, npad), (0, 0))))
    fp = [[pad_y(Y) for Y in fu] for fu in field_pts] if isinstance(field_pts[0], list) \
        else [pad_y(Y) for Y in field_pts]
    return (jnp.pad(R, ((0, 0), (0, 0), (0, z))), jnp.pad(psi, ((0, 0), (0, 0), (0, z))),
            jnp.pad(ph, ((0, 0), (0, z))), fp, nxi + npad)


def point_forms(ctx, M, R, pts, kern, field_pts, *, tile=None, tile_bytes=1e9, mesh=None):
    """(B6) ``Yt_u,q^dag kappa_u,q Yt_u,q`` for every frequency u and wedge q.

    ``field_pts[u][iq]`` : (N_xi, m) point values of the fields Y = v^1/2 X
    contracted at frequency u (B6).  Returns ``forms[u][iq]`` (m, m) (host).
    ``mesh`` (L1): M and R k'-sharded; per tile and term one all-to-all of the G~ tile
    (k' rows -> nu rows), the partial forms of each device's nu rows summed once.
    """
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    nd = _nd(mesh)
    kgrid, _, order, refl_order = kgrid_tables(ctx["kvecs"])
    qg = _put(q_grid_index(ctx["qvecs"], kgrid), mesh)
    psi, ph = _occ_points(ctx, pts, mesh)
    R, psi, ph, field_pts, nxi = _pad_points(R, psi, ph, field_pts, len(pts), nd, ns)
    if tile is None:
        tile = max(1, min(nxi, int(nd * tile_bytes // (16.0 * nk * nxi * ns * ns))))
    phk = ph if _axes(mesh) is None else _put(_host(ph), mesh, "K")
    B = _put(np.asarray(kern["B"]), mesh)
    freq = np.asarray(kern["freq"])
    nu_f = len(field_pts)
    pref = float(ctx["n_deg"]) / nk
    order_j, refl_j = _put(order, mesh), _put(refl_order, mesh)
    kap_fn = _rows_fn(_kappa_body, mesh, ("K", "K", "K", "K", "K", "R", "R", "R", "R", "R", "R"),
                      "C1", kgrid=kgrid, ns=ns)
    forms_fn = _rows_fn(_forms_body, mesh, ("C1", "R", "R"), "K")
    Yr = [[_put(Y, mesh) for Y in fu] for fu in field_pts]
    forms = None
    for t0 in range(0, nxi, tile):
        t1 = min(nxi, t0 + tile)
        cols = jnp.arange(t0 * ns, t1 * ns)
        Rc, phc, psic = R[:, :, cols], phk[:, cols], psi[:, :, cols]
        kap = [None] * nu_f
        for s in range(M.shape[0]):
            c = kap_fn(M[s], R, Rc, phk, phc, psi, psic, B[s], order_j, refl_j, qg)
            iu = int(freq[s])
            kap[iu] = c if kap[iu] is None else kap[iu] + c
        part = forms_fn(kap, Yr, [[Y[t0:t1] for Y in fu] for fu in Yr])
        forms = part if forms is None else jax.tree_util.tree_map(jnp.add, forms, part)
    return [[_host(pref * f.sum(axis=0)) for f in fu] for fu in forms]


# ═══════════════════════════════════════════════════════════════════════
#  (B7) back-projection of the first block
# ═══════════════════════════════════════════════════════════════════════

def _backproj_body(eta_s, Rb, mask, flat, mask_all, ph_box, phb, ucon, psib, B_s, order,
                   refl_order, qg, *, kgrid, grid, ns, axes):
    """T_q(nu, r) of (B7) for one term and one block of points (both sigma').

    Local k' rows: eta_s (nloc, r, ns, ngk); Rb (nloc, r, Xb); mask (nloc, ngk).
    Replicated, every k: flat, mask_all (nk, ngk) the sphere slots; ph_box (nk, N_r)
    e^{ik.r}; phb (nk, Xb) e^{ik.r_nu}; ucon (nk, nocc, ns, N_r) conj(psi_vk sigma(r)) =
    conj(e^{ik.r} u); psib (nk, nocc, Xb) psi_vk sigma'(r_nu); B_s (nk, nocc).  With
    ``axes`` the sphere vectors' k' rows are traded for a block of the points (all-to-all,
    ngk-sized: N_r / N_G cheaper than the box) before the box IFFT.  Returns
    (nq_w, N_r, Xb/ns) (this device's points).
    """
    n = int(np.prod(grid))
    eS = jnp.einsum("kasg,kaj->kjsg", eta_s, Rb) * mask[:, None, None, :]
    if axes:
        eS = jax.lax.all_to_all(eS, axes, 1, 0, tiled=True) * mask_all[:, None, None, :]
        xb = eS.shape[1]
        me = jax.lax.axis_index(axes)
        phb = jax.lax.dynamic_slice_in_dim(phb, me * xb, xb, axis=1)
        psib = jax.lax.dynamic_slice_in_dim(psib, me * xb, xb, axis=2)
    nk = eS.shape[0]
    er = jax.vmap(lambda c, f: cg.scatter_to_box(c, f, grid))(eS, flat)
    er = er.reshape(nk, eS.shape[1], ns, n) / math.sqrt(n)                # IFFT_o
    et = er * ph_box[:, None, None, :] * jnp.conj(phb)[:, :, None, None]   # (nk, Xb, ns, N_r)
    et = jnp.moveaxis(et, 1, 3)                                            # (nk, ns, N_r, Xb)
    go = jnp.einsum("kv,kvsr,kvj->ksrj", B_s.astype(jnp.complex128), ucon, psib)
    corr = cg.kgrid_convolution(et[order], go[refl_order], kgrid)        # sum_k go[k] et[k+q]
    c = corr[qg].sum(axis=1)                                               # sigma: (nq, N_r, Xb)
    nq = c.shape[0]
    return c.reshape(nq, n, c.shape[2] // ns, ns).sum(axis=3)


def _bproj_body(T, Yb, flat_q, box_q, *, grid, axes):
    """This device's partial n Z_q^T Yt of a block: ``T[u]`` (nq, N_r, nb/P) (its points),
    ``Yb[q]`` (nb, m) the block's field rows (sliced here), ``flat_q[q]`` (D_q,), ``box_q[q]``
    (N_r,) e^{-iq.r}.  Returns ``[[(1, D_q, m)]]`` (leading axis: the device)."""
    n = int(np.prod(grid))
    out = []
    for Tu in T:
        row = []
        for iq in range(len(flat_q)):
            Y = Yb[iq]
            if axes:
                Y = jax.lax.dynamic_slice_in_dim(Y, jax.lax.axis_index(axes) * Tu.shape[2],
                                                 Tu.shape[2], axis=0)
            f = jnp.moveaxis(Tu[iq], 0, 1) * box_q[iq][None, :]       # (nb, N_r)
            Zq = n * cg.gather_from_box(f.reshape((-1,) + tuple(grid)), flat_q[iq], grid)
            row.append((Zq.T @ Y)[None])
        out.append(row)
    return out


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


def _admit_block(fn, args_of, block, nd, budget, label):
    """The largest point block (a multiple of ``nd``, <= ``block``) whose compiled per-device
    footprint (XLA memory analysis: temporaries + output) fits ``budget`` bytes: the stage
    is priced by the program that runs it (AGENTS.md, memory).  None budget: ``block``."""
    from . import high_band_response as hbr
    if budget is None:
        return block
    for _ in range(16):
        need = hbr._compiled_need(fn.lower(*args_of(block)).compile())
        if need is None or need <= budget:
            log.info(f"  [high-band compressed] {label}: {block} points per block, compiled "
                     f"footprint {(need or 0) / 2**30:.1f} GiB per device (budget "
                     f"{budget / 2**30:.1f} GiB)")
            return block
        if block <= nd:
            raise ValueError(f"GATE high_band_memory: {label} needs {need / 2**30:.1f} GiB per "
                             f"device at {nd} points per block; budget {budget / 2**30:.1f} GiB")
        block = max(nd, int(block * 0.9 * budget / need) // nd * nd)
    return block


def back_projection(ctx, eta, R, pts, kern, field_pts, sphere_flat_q, *, block=None,
                    block_bytes=None, M=None, mesh=None):
    """(B7) ``K X`` restricted to the density spheres, before the v^1/2 factor.

    ``field_pts[iq]`` (N_xi, m) points of Y = v^1/2 X; ``sphere_flat_q[iq]``
    (D_q,) flat box index of the density sphere rows.  Returns per frequency u
    and wedge q the D_q x m array (n_deg/N_k) sum_r e^{-i(q+G).r} sum_nu Yt T_q,
    i.e. -chi_H(iu) Y on the sphere (multiply by v^1/2 for K X), host.

    ``eta`` : (N_s, nk, r, ns, ngk) the vectors Q A_s Q U; or, with ``M``
    (N_s, nk, r, r) given, the basis U itself (eta_s = U M_s, valid when U
    spans the k' Q space, :func:`spans_q_space`).  ``mesh`` (L1): eta / U, M, R
    k'-sharded; per block and term one all-to-all of the sphere vectors (k' rows ->
    points), the partial (D_q, m) of each device's points summed once at the end.
    """
    from . import high_band_response as hbr
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    nd = _nd(mesh)
    grid = ctx["grid"]
    n = int(np.prod(grid))
    kgrid, _, order, refl_order = kgrid_tables(ctx["kvecs"])
    qv = np.asarray(ctx["qvecs"])
    qg = _put(q_grid_index(qv, kgrid), mesh)
    psi, ph = _occ_points(ctx, pts, mesh)
    R, psi, ph, field_pts, nxi = _pad_points(R, psi, ph, field_pts, len(pts), nd, ns)
    auto_block = block is None
    if block is None:
        if block_bytes is None:
            block_bytes = _backproj_block_bytes()
        block = max(1, min(nxi // nd, int(block_bytes // (16.0 * nk * ns * ns * n)))) * nd
    elif block % nd:
        block = _pad_to(block, nd)
    kv = np.asarray(ctx["kvecs"])
    ph_box_h = _box_phase(kv, grid)                                   # (nk, N_r)
    if _axes(mesh) is None:
        uc = ctx["arr"]["u_occ_r"]
        nocc = uc.shape[1]
        ph_box = jnp.asarray(ph_box_h)
        ucon = jnp.conj(uc.reshape(nk, nocc, ns, n) * ph_box[:, None, None, :])
        flat, mask = _sphere_flat(ctx)
        mask_all = mask
    else:
        uc = _host(_ctx_rows(ctx, "u_occ_r", mesh))
        nocc = uc.shape[1]
        ph_box = _put(ph_box_h, mesh)
        ucon = _put(np.conj(uc.reshape(nk, nocc, ns, n) * ph_box_h[:, None, None, :]), mesh)
        del uc
        flat_h, mask_h = _sphere_flat(ctx, host=True)
        flat, mask_all = _put(flat_h, mesh), _put(mask_h, mesh)
        mask = _ctx_rows(ctx, "mask", mesh)
    B = _put(np.asarray(kern["B"]), mesh)
    freq = np.asarray(kern["freq"])
    nu_f = int(freq.max()) + 1
    nq = len(qv)
    box_q = [_put(_box_phase(-qv[iq][None], grid)[0], mesh) for iq in range(nq)]   # e^{-iq.r}
    flat_q = [_put(f, mesh) for f in sphere_flat_q]
    Yq = [_put(Y, mesh) for Y in field_pts]
    order_j, refl_j = _put(order, mesh), _put(refl_order, mesh)
    conv = _rows_fn(_backproj_body, mesh, ("K", "K", "K", "R", "R", "R", "R", "R", "R", "R",
                                           "R", "R", "R"), "C2", kgrid=kgrid, grid=grid, ns=ns)
    proj = _rows_fn(_bproj_body, mesh, ("C2", "R", "R", "R"), "K", grid=grid)
    def conv_args(t0, t1, s):
        cols = jnp.arange(t0 * ns, t1 * ns)
        Rb, phb, psib = R[:, :, cols], ph[:, cols], psi[:, :, cols]
        if M is None:
            e_s, Rs = eta[s], Rb
        else:
            e_s, Rs = eta, jnp.einsum("kab,kbj->kaj", M[s], Rb)
        return (e_s, Rs, mask, flat, mask_all, ph_box, phb, ucon, psib, B[s], order_j, refl_j, qg)
    if auto_block:
        block = _admit_block(conv, lambda b: conv_args(0, b, 0), block, nd,
                             hbr._device_budget(None, mesh if _axes(mesh) else None),
                             "back-projection")
    out = None
    for t0 in range(0, nxi, block):
        t1 = min(nxi, t0 + block)
        T = [None] * nu_f
        for s in range(B.shape[0]):
            c = conv(*conv_args(t0, t1, s))
            iu = int(freq[s])
            T[iu] = c if T[iu] is None else T[iu] + c
        part = proj(T, [Y[t0:t1] for Y in Yq], flat_q, box_q)
        out = part if out is None else jax.tree_util.tree_map(jnp.add, out, part)
    pref = float(ctx["n_deg"]) / nk
    return [[_host(pref * o.sum(axis=0)) for o in ou] for ou in out]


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


def _digest(pts):
    """Short fingerprint of a point set (compare runs: same digest = same points)."""
    import hashlib
    return hashlib.sha1(np.asarray(pts, np.int64).tobytes()).hexdigest()[:10]


def _m1_spills(M1, mesh):
    """Spill M_1 to host RAM while the pass-2 sources are fitted when it holds more than a
    quarter of the device budget (Si8 on one A100: 42 GiB); on a mesh (1/P per device) it
    usually stays resident.  Same decision on every process (the budget is agreed)."""
    from . import high_band_response as hbr
    budget = hbr._device_budget(None, mesh)
    if budget is None:
        return True
    per_dev = 16.0 * float(np.prod(M1.shape)) / _nd(mesh)
    return per_dev > 0.25 * budget


def _reuse_basis(U1, U2, R2, tol=1e-9):
    """R2 in U1's basis when span U2 ⊂ span U1 on every k' (else None)."""
    C = jnp.einsum("kisg,kjsg->kij", jnp.conj(U1), U2)                # (nk, r1, r2)
    res = U2 - jnp.einsum("kisg,kij->kjsg", U1, C)
    n2 = jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(U2) ** 2, axis=(1, 2, 3)), 1e-300))
    rel = _host(jnp.sqrt(jnp.sum(jnp.abs(res) ** 2, axis=(1, 2, 3))) / n2)
    if float(rel.max()) > tol:
        return None, float(rel.max())
    return jnp.einsum("kij,kjx->kix", C, R2), float(rel.max())


def compressed_closure(ctx, fields, freqs, *, n_xi, kernel_rtol=1e-9, tile=None, block=None,
                       two_blocks=True, report=None, mesh=None, orbit=None):
    """B_H - V on every wedge q for every GN frequency u in ``freqs`` (Ry).

    Parameters
    ----------
    ctx : ``gw.high_band_response`` context whose ``qvecs`` are the wedge rows.
    fields : list (wedge q) of dicts with ``F`` (D_q, m) = v^1/2 Z, ``sqrt_v``
        (D_q,), ``gvecs`` (D_q, 3) Miller rows of the density sphere
        (:func:`gw.screening_sternheimer.high_band_fields`).
    freqs : sequence of u >= 0 (z = i u), Ry.
    n_xi : int — interpolation points per pass (N_xi; with ``orbit`` whole orbits, >= N_xi).
    orbit : (N_r,) int or None — symmetry-orbit labels of the box points: orbit-closed
        point sets (``complement_green.product_points(orbit=)``).
    mesh : Mesh or None — layout L1 (more than one device): every per-k' stage runs on
        the device owning the k' row (``ctx`` resident or distributed over this mesh,
        ``nk`` a multiple of the device count); see the L1 block at the top.

    Returns
    -------
    corr : dict u -> list (wedge q) of (m, m) F^dag dY = B_H - V (Hermitian).
    stats : dict (timings, ranks, H-applications, kernel terms, j = 1 forms).
    """
    from .screening_sternheimer import _range_basis
    mesh = mesh if _axes(mesh) else None
    _check_rows(ctx, mesh)
    grid = ctx["grid"]
    t_all = time.perf_counter()
    st = dict(n_xi=int(n_xi), times={}, devices=_nd(mesh), orbit_closed=orbit is not None)
    kern = separable_kernel(_ctx_host(ctx, "e_occ"), _ctx_host(ctx, "a"), _ctx_host(ctx, "b"),
                            list(freqs), rtol=kernel_rtol)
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
        Q, sh = _range_basis(jnp.asarray(_host(f["F"])))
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
    cells = _field_cells(y_train, flat_q, grid, mesh)
    pts1 = select_points(ctx, cells, n_xi, mesh=mesh, orbit=orbit)
    st["points_digest"] = [_digest(pts1)]
    t0 = tick("points1", t0)
    U1, R1, rk1 = build_sources(ctx, cells, pts1, mesh=mesh)
    del cells
    t0 = tick("sources1", t0)
    invariant = spans_q_space(ctx, rk1)
    if invariant:
        M1 = propagator_moments(ctx, U1, kern["coef"], mesh=mesh)
        eta = U1
        n_app = (int(kern["degree"]) + 1) // 2
    else:
        eta, M1 = propagator_vectors(ctx, U1, kern["coef"], mesh=mesh)
        n_app = int(kern["degree"])
    M1.block_until_ready()
    t0 = tick("chebyshev1", t0)
    st["source_rank1"] = [int(rk1.min()), int(rk1.max())]
    st["sources_span_Q"] = invariant
    st["h_applies1"] = int(ctx["nk"]) * int(U1.shape[1]) * n_app
    nu_f = len(freqs)
    fp1 = [field_points(y, fl, grid, qv[iq], pts1) for iq, (y, fl) in enumerate(zip(y_con, flat_q))]
    forms1 = point_forms(ctx, M1, R1, pts1, kern, [fp1] * nu_f, tile=tile, mesh=mesh)
    t0 = tick("forms1", t0)
    st["forms_j1"] = forms1
    if not two_blocks:
        del eta
        forms, W = forms1, [[Q for Q in Qf] for _ in range(nu_f)]
    else:
        KQ = back_projection(ctx, eta, R1, pts1, kern, fp1, flat_q, block=block,
                             M=M1 if invariant else None, mesh=mesh)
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
            M1_host = spill_to_host(M1) if _m1_spills(M1, mesh) else M1
            del M1, R1
            cells2 = _field_cells([jnp.concatenate(ys, axis=1) for ys in y2], flat_q, grid, mesh)
            pts2 = select_points(ctx, cells2, n_xi, seed=23, mesh=mesh, orbit=orbit)
            st["points_digest"].append(_digest(pts2))
            t0 = tick("points2", t0)
            U2, R2, rk2 = build_sources(ctx, cells2, pts2, mesh=mesh)
            del cells2
            t0 = tick("sources2", t0)
            st["source_rank2"] = [int(rk2.min()), int(rk2.max())]
            R2r, res = _reuse_basis(U1, U2, R2)
            st["pass2_basis_residual"] = res
            if R2r is not None:
                M2 = (M1_host if isinstance(M1_host, jax.Array)
                      else restore_from_host(M1_host, consume=True))   # same propagator
                R2 = R2r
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
            forms = point_forms(ctx, M2, R2, pts2, kern, fp2, tile=tile, mesh=mesh)
            t0 = tick("forms2", t0)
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
    if report is not None:
        report.update(st)
    log.info(f"  [high-band compressed] {_nd(mesh)} device(s), N_xi {n_xi} -> {len(pts1)} points"
             f"{' (orbit-closed)' if orbit is not None else ''}, terms {kern['n_terms']} (degree "
             f"{kern['degree']}), source rank {st['source_rank1']}, block-2 dims "
             f"{st.get('block2_dims')}, H-applies {st['h_applies1']} + "
             f"{st.get('h_applies2', 0)}, points {st['points_digest']}, {st['seconds']:.1f} s "
             f"({', '.join(f'{k} {v:.1f}' for k, v in st['times'].items())})")
    return corr, st


# ═══════════════════════════════════════════════════════════════════════
#  The seam in gw.screening_sternheimer (screening_high_band = compressed)
# ═══════════════════════════════════════════════════════════════════════

#: Vectors per k in one batched H application (bounds the FFT working set of
#: the nk x r source stack; throughput is flat above ~16, K's measurement).
VECTOR_BATCH = 32


def prepare_state(ctx, fields, config, *, mesh=None, orbit=None):
    """Backend state for :func:`wedge_corrections`: every GN frequency of the run at once.

    The frequencies are the imaginary-axis screening requests of the deck
    (``gw.screening.screening_requests_for``: 0, and i omega_p for GN-PPM);
    N_xi = ``high_band_xi_per_mu`` x min(N_mu, max D_q) (the rank bound of the fields).
    ``orbit (N_r,)``: symmetry-orbit labels of the context's box points
    (``complement_green.box_point_orbits``): the points are then whole orbits (a
    symmetric point set keeps B_H covariant under the little group).
    """
    from .screening import screening_requests_for
    us = sorted({float(abs(r.omega_ry.imag)) for r in screening_requests_for(config.compute_mode, config)
                 if r.omega_ry.real == 0.0})
    if ctx.get("vector_batch") is None:
        ctx["vector_batch"] = VECTOR_BATCH
    # The products are psi_v x (range of F): rank F <= min(N_mu, D_q) fields per q.  N_mu
    # counts the centroids, not the mesh-padded mu columns (zero), so that N_xi does not
    # depend on the device count.
    n_mu = int(np.count_nonzero(np.abs(_host(fields[0]["F"])).sum(axis=0)))
    n_mu = min(n_mu, max(int(f["F"].shape[0]) for f in fields))
    ratio = float(config.screening.high_band_xi_per_mu)
    grid_n = int(np.prod(ctx["grid"]))
    n_xi = min(int(round(ratio * n_mu)), grid_n)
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
        state["cache"].update(corr)
        if stats is not None:
            stats.append(dict(role=role, backend="compressed",
                              **{k: v for k, v in st.items()
                                 if k not in ("forms_j1", "KQ")}))
    mesh = state.get("mesh")
    if _axes(mesh) is not None:
        from common.collectives import replicate_to_mesh
        return [replicate_to_mesh(x, mesh) for x in state["cache"][key]]
    return state["cache"][key]
