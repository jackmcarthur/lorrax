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

Layout: the run's square ('x', 'y') mesh, one rank per GPU (section "Layout" below):
k' rows for the sphere objects, box rows for the sketch and the fit rows, (nu, nu')
tiles with every k on the rank for the point-space forms (B6); the k-grid FFT is
rank-local.  One device is the 1 x 1 mesh of the same programs.

Scope: the proof of concept of the campaign (TRS gapped decks, Gamma-centred full k
grid, the whole high-band context on every process), as ``gw.high_band_response``.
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


# ═══════════════════════════════════════════════════════════════════════
#  Layout on the run's ('x', 'y') mesh (P = px x py ranks, square)
# ═══════════════════════════════════════════════════════════════════════
#
#  Three layouts, one per kind of object:
#    k' rows   P(('x','y'), ...)     objects of one k' sphere (U, R, M_s, Sg, Pinv, eta):
#                                    the Chebyshev passes, pseudo-inverses, range SVDs,
#                                    G_s = R^dag M_s R and the back-projection (B7)
#    box rows  P(..., ('x','y'))     the grid r of the box: the sketch columns (C1) and
#                                    the rows of the fit cross-Gram (B3')
#    tiles     P(None, 'x', 'y')     point-space (nu, nu') objects with EVERY k on the
#                                    rank (PP_k', G~_s o Gocc_s, kappa_q), the layout of
#                                    LORRAX's N_mu x N_mu operators: the k-grid FFT of
#                                    (B6) is rank-local and no N_xi^2 object is replicated
#  Transitions: k' rows -> tiles, one all_to_all per (term, column block) of (B6);
#  tiles -> k' rows, one all_to_all for PP; box rows -> k' rows, one reduce-scatter of
#  the fit (B3').  Outputs that are small (m x m forms, D_q x m back-projections) are
#  summed over ranks once (``lxkit.ordered_psum``); the Galerkin closure is replicated.
#  A 1 x 1 mesh is the single-device run: the same programs, no collective emitted.

#: Bytes each rank SENDS in the collectives of this module (analytic, from the program
#: shapes: all_to_all (P-1)/P of the block, reduce-scatter (P-1)/P, all-reduce 2(P-1)/P),
#: by transition; ``comm_report()`` returns and clears it.  Zero on one device.
_COMM: dict = {}


def _comm(name, nbytes, mesh, kind):
    n = int(mesh.devices.size)
    if n == 1:
        return
    f = {"all_to_all": (n - 1) / n, "reduce_scatter": (n - 1) / n, "all_reduce": 2.0 * (n - 1) / n,
         "all_gather": float(n - 1)}[kind]                       # all_gather: nbytes = own block
    _COMM[name] = _COMM.get(name, 0.0) + f * float(nbytes)


def comm_report(clear=True):
    """``{transition: bytes sent per rank}`` since the last report."""
    out = dict(_COMM)
    if clear:
        _COMM.clear()
    return out


def _mesh1():
    """The 1 x 1 ('x', 'y') mesh on this process's device (single-device callers)."""
    from common.collectives import single_device_mesh
    return single_device_mesh()


def _run_mesh(mesh):
    return _mesh1() if mesh is None else mesh


def _ax(mesh):
    return tuple(mesh.axis_names)


def _pxy(mesh):
    s = dict(zip(mesh.axis_names, mesh.devices.shape))
    return int(s["x"]), int(s["y"])


def _sharding(mesh, *spec):
    from jax.sharding import NamedSharding, PartitionSpec as P
    return NamedSharding(mesh, P(*spec))


def _place(x, mesh, *spec):
    """A process-identical value (host or process-local device array) as a global
    array on ``mesh`` with ``P(*spec)``: each rank keeps its own shard, no collective."""
    from lxkit import device_put_process_local
    return device_put_process_local(x, _sharding(mesh, *spec))


def _on(x, dev):
    """A process-local array on one local device (multi-device processes)."""
    from jax.sharding import SingleDeviceSharding
    from lxkit import device_put_process_local
    if isinstance(x, jax.Array) and x.devices() == {dev}:
        return x
    return device_put_process_local(x, SingleDeviceSharding(dev))


def _local(x):
    """Process-local full value of a global array (replicated: the local copy)."""
    if isinstance(x, jax.Array) and not x.is_fully_addressable:
        if x.sharding.is_fully_replicated:
            return x.addressable_data(0)
        from common.collectives import gather_to_host
        return jnp.asarray(gather_to_host(x))
    return x


def _pad_to(x, n, axis):
    x = jnp.asarray(x)
    m = int(x.shape[axis])
    if m == n:
        return x
    w = [(0, 0)] * x.ndim
    w[axis] = (0, n - m)
    return jnp.pad(x, w)


def _row_shards(nkp, mesh):
    """``[(device, row0, row1)]`` of this process's devices in the k'-rows layout."""
    sh = _sharding(mesh, _ax(mesh))
    out = []
    for dev, idx in sh.addressable_devices_indices_map((int(nkp),)).items():
        s = idx[0]
        out.append((dev, int(s.start or 0), int(nkp if s.stop is None else s.stop)))
    return sorted(out, key=lambda t: t[1])


def _rows_global(mesh, pieces, nkp):
    """The k'-rows global array from ``{device: (n_local, ...)}`` local blocks."""
    sh = _sharding(mesh, _ax(mesh))
    devs = list(pieces)
    shape = (int(nkp),) + tuple(pieces[devs[0]].shape[1:])
    return jax.make_array_from_single_device_arrays(shape, sh, [pieces[d] for d in devs])


def _row_blocks(x):
    """``{device: local block}`` of a k'-rows array."""
    return {s.device: s.data for s in x.addressable_shards}


def _rows_to_tiles(g, px, py, ax):
    """Inside ``shard_map``: the k'-row block ``(..., n_r, A, B)`` of this rank ->
    its tile ``(..., P n_r, A/px, B/py)`` of every row (rank (i, j): A-tile i, B-tile j).
    One ``all_to_all`` over every rank."""
    lead = tuple(g.shape[:-3])
    nr, A, B = (int(n) for n in g.shape[-3:])
    nl = len(lead)
    g = g.reshape(lead + (nr, px, A // px, py, B // py))
    perm = (nl + 1, nl + 3) + tuple(range(nl)) + (nl, nl + 2, nl + 4)
    g = jnp.transpose(g, perm).reshape((px * py,) + lead + (nr, A // px, B // py))
    g = lax.all_to_all(g, ax, 0, 0)                       # [c] = row block c's tile
    g = jnp.moveaxis(g, 0, nl)
    return g.reshape(lead + (px * py * nr, A // px, B // py))


def _tiles_to_rows(t, px, py, ax):
    """Inside ``shard_map``: the tile ``(nkp, a, b)`` -> the k'-row block
    ``(nkp/P, a px, b py)`` (inverse of :func:`_rows_to_tiles`)."""
    nkp, a, b = (int(n) for n in t.shape)
    n = px * py
    t = lax.all_to_all(t.reshape(n, nkp // n, a, b), ax, 0, 0)   # [c] = tile c of my rows
    t = t.reshape(px, py, nkp // n, a, b)
    return jnp.transpose(t, (2, 0, 3, 1, 4)).reshape(nkp // n, px * a, py * b)


@functools.lru_cache(maxsize=None)
def _rank_sum_program(mesh):
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum
    ax = _ax(mesh)
    return jax.jit(shard_map(lambda a: ordered_psum(a[0], ax), mesh=mesh, in_specs=P(ax),
                             out_specs=P(), check_vma=False))


def _rank_sum(acc, mesh, name="rank sums"):
    """``(P, ...)`` per-rank partials (k'-rows layout of the leading axis) -> their sum,
    replicated, as a process-local array (``lxkit.ordered_psum``)."""
    _comm(name, 16.0 * np.prod(acc.shape[1:]), mesh, "all_reduce")
    return _local(_rank_sum_program(mesh)(acc))


@functools.lru_cache(maxsize=None)
def _zeros_program(mesh, shape):
    return jax.jit(lambda: jnp.zeros(shape, jnp.complex128),
                   out_shardings=_sharding(mesh, _ax(mesh)))


def _zeros_rows(mesh, tail):
    """``(P, *tail)`` zeros, one block per rank (accumulators of per-rank partials)."""
    return _zeros_program(mesh, (int(mesh.devices.size),) + tuple(int(t) for t in tail))()


@functools.lru_cache(maxsize=None)
def _pad_program(mesh, n, axis, spec):
    """Zero-pad ``axis`` to ``n`` keeping the layout ``P(*spec)``."""
    return jax.jit(lambda x: _pad_to(x, n, axis), out_shardings=_sharding(mesh, *spec))


@functools.lru_cache(maxsize=None)
def _take_program(mesh, axis):
    """``x[..., idx, ...]`` along ``axis``, replicated (point values of a box-rows array)."""
    return jax.jit(lambda x, i: jnp.take(x, i, axis=axis), out_shardings=_sharding(mesh))


@functools.lru_cache(maxsize=None)
def _conj_t_program(mesh, xp):
    """``R^dag`` per k' row, ``(nkp, r, X) -> (nkp, xp, r)`` (first xp columns), k'-rows layout."""
    return jax.jit(lambda R: jnp.conj(jnp.swapaxes(R[:, :, :xp], 1, 2)),
                   out_shardings=_sharding(mesh, _ax(mesh)))


@functools.lru_cache(maxsize=None)
def _stack_program(mesh, spec):
    return jax.jit(lambda *xs: jnp.stack(xs), out_shardings=_sharding(mesh, *spec))


# ═══════════════════════════════════════════════════════════════════════
#  (B3) points, interpolating vectors, sources
# ═══════════════════════════════════════════════════════════════════════

def _occ_cells(ctx):
    """u_vk(r) as ``(nk, N_r, nocc * ns)`` (ortho normalised)."""
    u = ctx["arr"]["u_occ_r"]
    nk, nocc, ns = u.shape[:3]
    return jnp.moveaxis(u.reshape(nk, nocc * ns, -1), 1, 2)


def _box_rows_pad(n_r, mesh):
    nd = int(mesh.devices.size)
    return -(-int(n_r) // nd) * nd


def cells_box_rows(ys, flats, grid, mesh):
    """Field cells c_qb(r) of every wedge q in the box-rows layout.

    ``ys[iq] (D_q, m_q)`` fields on the density sphere, ``flats[iq] (D_q,)`` their
    flat box index.  Returns ``(nq, m_max, N_r_pad)`` complex128 at
    ``P(None, None, ('x', 'y'))`` (zero rows past m_q, zero columns past N_r).  Each
    q's cells are formed on the process (m_q x N_r, transient) and only this rank's
    box rows are kept.
    """
    n_r = int(np.prod(grid))
    nrp = _box_rows_pad(n_r, mesh)
    mmax = max(int(y.shape[1]) for y in ys)
    rows = []
    for y, fl in zip(ys, flats):
        c = field_cells(y, fl, grid)
        c = _pad_to(_pad_to(c, mmax, 0), nrp, 1)
        rows.append(_place(c, mesh, None, _ax(mesh)))
        del c
    return _stack_program(mesh, (None, None, _ax(mesh)))(*rows)


@functools.lru_cache(maxsize=None)
def _sketch_program(mesh, nq):
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    ax = _ax(mesh)

    def body(uc, ph, cells, g, h):
        sk = None
        for iq in range(nq):
            A = jnp.einsum("kr,kro,kos->rs", ph[iq], uc, g[iq])
            t = A * (cells[iq].T @ h[iq])
            sk = t if sk is None else sk + t
        return sk.T                                           # (n_sk, n_r local)
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(P(None, ax, None), P(None, None, ax),
                                                        P(None, None, ax), P(), P()),
                             out_specs=P(None, ax), check_vma=False))


def select_points(ctx, cells, n_xi, *, mesh=None, seed=11, oversample=32, m_q=None,
                  orbit=None):
    """(C1) points from a Khatri-Rao sketch of the products, summed over wedge q.

    Column j of the sketch is sum_q (sum_{k v sigma} g e^{iG0 r} u_vk sigma)(r)
    (sum_b h c_qb)(r) with independent Gaussians g, h: a random combination of
    every product of the wedge, at O(N_r (N_k N_v + m) n_sketch) per q.
    ``cells`` : ``(nq, m_max, N_r_pad)`` field cells in the box-rows layout
    (:func:`cells_box_rows`); ``m_q`` the true field count per q (the rest is zero
    padding; the Gaussians are drawn for m_q rows).  ``orbit (N_r,)``: symmetry-orbit
    label of every box point (``complement_green.box_point_orbits``): whole orbits are
    taken, so the point set (>= n_xi points) is closed under the run's group.  Sketch columns (box points) and
    the pivoted QR are distributed over the ranks (``complement_green.product_points``).
    """
    mesh = _run_mesh(mesh)
    rng = np.random.default_rng(seed)
    n_sk = int(n_xi) + oversample
    grid = ctx["grid"]
    uc = _occ_cells(ctx)                                  # (nk, N_r, nocc ns)
    nk, n_r, n_o = uc.shape
    nq, mmax, nrp = (int(n) for n in cells.shape)
    m_q = [mmax] * nq if m_q is None else [int(m) for m in m_q]
    ph, gs, hs = [], [], []
    for iq in range(nq):
        G0 = np.asarray(ctx["G0"][iq])                     # (nk, 3) per source k
        ph.append(_box_phase(G0, grid))                    # (nk, N_r) e^{iG0.r}
        g = rng.standard_normal((nk, n_o, n_sk)) + 1j * rng.standard_normal((nk, n_o, n_sk))
        h = rng.standard_normal((m_q[iq], n_sk)) + 1j * rng.standard_normal((m_q[iq], n_sk))
        gs.append(g)
        hs.append(np.pad(h, ((0, mmax - m_q[iq]), (0, 0))))
    ax = _ax(mesh)
    Y = _sketch_program(mesh, nq)(
        _place(_pad_to(uc, nrp, 1), mesh, None, ax, None),
        _place(np.pad(np.stack(ph), ((0, 0), (0, 0), (0, nrp - n_r))), mesh, None, None, ax),
        cells, _place(np.stack(gs), mesh), _place(np.stack(hs), mesh))
    _comm("pivot all_gathers (C1)", 16.0 * (n_sk + 2) * int(n_xi), mesh, "all_gather")
    return cg.product_points(Y, int(n_xi), mesh=mesh, n_valid=n_r, orbit=orbit)


def _fit_gram(ur, pkr, cr, pqr, uc, pkc, cc, pqc, qg, order, gidx, kgrid):
    """(B3') the fit cross-Gram F P^dag of every k' between a set of rows and of
    columns (points), as ONE k-grid convolution.

    F P^dag_{k'}(r, nu) = sum_q e^{iG0.(r - r_nu)} rho_{k'-q}(r, nu) B_q(r, nu),
    rho_k = sum_{v sigma} u_vk(r) conj(u_vk(r_nu)),  B_q = sum_b c_qb(r) conj(c_qb(r_nu)),
    and with k + q = k' + G0:  e^{iG0.d} = e^{ik.d} e^{iq.d} e^{-ik'.d}  (d = r - r_nu), so
    F P^dag_{k'} = e^{-ik'.d} sum_q rho~_{k'-q} B~_q,  rho~_k = e^{ik.d} rho_k,  B~_q = e^{iq.d} B_q:
    a cyclic convolution over the k grid (B~_q = 0 off the wedge rows).

    Rows: ``ur (nk, n, n_o)`` u at the rows, ``pkr (nk, n)`` e^{ik.r}, ``cr (nq, m, n)``
    field cells, ``pqr (nq, n)`` e^{iq.r}; columns ``uc, pkc, cc, pqc`` the same at the
    points.  Returns ``(nk, n, n_c)``, list order of k'.
    """
    rho = jnp.einsum("kro,kno->krn", ur, jnp.conj(uc))
    rho = rho * pkr[:, :, None] * jnp.conj(pkc)[:, None, :]
    b = jnp.einsum("qmr,qmn->qrn", cr, jnp.conj(cc))
    b = b * pqr[:, :, None] * jnp.conj(pqc)[:, None, :]
    Bt = jnp.zeros(rho.shape, rho.dtype).at[qg].set(b)
    conv = cg.kgrid_convolution(rho[order], Bt, kgrid)            # grid order of k' = k + q
    return conv[gidx] * jnp.conj(pkr)[:, :, None] * pkc[:, None, :]


@functools.lru_cache(maxsize=None)
def _pp_program(mesh, kgrid, nkp):
    """PP_{k'} (B3' on the points) on (nu, nu') tiles, then moved to k' rows."""
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    ax = _ax(mesh)
    px, py = _pxy(mesh)

    def body(u_r, u_c, c_r, c_c, pk_r, pk_c, pq_r, pq_c, qg, order, gidx):
        t = _fit_gram(u_r, pk_r, c_r, pq_r, u_c, pk_c, c_c, pq_c, qg, order, gidx, kgrid)
        return _tiles_to_rows(_pad_to(t, nkp, 0), px, py, ax)
    X, Y = P(None, "x", None), P(None, "y", None)
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(
        X, Y, P(None, None, "x"), P(None, None, "y"), P(None, "x"), P(None, "y"),
        P(None, "x"), P(None, "y"), P(), P(), P()), out_specs=P(ax), check_vma=False))


@functools.lru_cache(maxsize=None)
def _fit_rows_program(mesh, kgrid, nkp, slab, n_chunks):
    """sum_r E_k'(G, r) F P^dag_k'(r, nu) over this rank's box rows (slabs of ``slab``
    rows, a scan), then reduce-scattered over the ranks onto k' rows."""
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum_scatter
    ax = _ax(mesh)

    def body(uc, pk, cells, pq, rf, upts, pk_p, cpts, pq_p, G, mask, qg, order, gidx):
        n_loc = int(uc.shape[1])
        n_pad = slab * n_chunks
        uc, pk = _pad_to(uc, n_pad, 1), _pad_to(pk, n_pad, 1)
        cells, pq, rf = _pad_to(cells, n_pad, 2), _pad_to(pq, n_pad, 1), _pad_to(rf, n_pad, 0)
        del n_loc

        def step(acc, c):
            s = c * slab
            ur = lax.dynamic_slice_in_dim(uc, s, slab, 1)
            fp = _fit_gram(ur, lax.dynamic_slice_in_dim(pk, s, slab, 1),
                           lax.dynamic_slice_in_dim(cells, s, slab, 2),
                           lax.dynamic_slice_in_dim(pq, s, slab, 1),
                           upts, pk_p, cpts, pq_p, qg, order, gidx, kgrid)   # (nk, slab, N_xi)
            r = lax.dynamic_slice_in_dim(rf, s, slab, 0)
            E = jnp.exp(-2j * jnp.pi * jnp.einsum("kgi,ri->kgr", G, r))
            return acc + (E * mask[:, :, None]) @ fp, None
        acc0 = jnp.zeros((int(G.shape[0]), int(G.shape[1]), int(upts.shape[1])), jnp.complex128)
        acc, _ = lax.scan(step, acc0, jnp.arange(n_chunks))
        return ordered_psum_scatter(_pad_to(acc, nkp, 0), ax, scatter_dimension=0, tiled=True)
    R = P()
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(
        P(None, ax, None), P(None, ax), P(None, None, ax), P(None, ax), P(ax, None),
        R, R, R, R, R, R, R, R, R), out_specs=P(ax), check_vma=False))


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


@functools.partial(jax.jit, static_argnames=("ns", "n_r"))
def _range_rows(sgf, pinv, psi, valid, *, ns, n_r):
    """Per k' row of this rank's block: Sg = N^-1/2 S F Pinv, S = Q (xi_nu e_sigma), thin
    SVD; the range basis U and R = S V of the numerical rank, masked (not sliced), so every
    rank compiles the same program.  ``valid`` False (pad rows): rank 0."""
    def one(a):
        sg, pv, ps, ok = a
        Sg = (sg @ pv) / math.sqrt(n_r)                               # (ngk, N_xp)
        S = _sources_q_svd(Sg.T, ps, ns=ns)
        Sm = S.reshape(S.shape[0], -1).T                              # (ns ngk, N_xp ns)
        Uk, sv, Vh = jnp.linalg.svd(Sm, full_matrices=False)
        keep = (sv > _RANGE_RTOL * sv[0]) & ok                        # a prefix: sv descends
        return (Uk * keep[None, :]).T, (sv * keep)[:, None] * Vh, jnp.sum(keep)
    return lax.map(one, (sgf, pinv, psi, valid))


@functools.partial(jax.jit, static_argnames=("rmax", "ns"))
def _rank_cut(U, R, *, rmax, ns):
    """The first ``rmax`` (global max rank) range directions, U as (n, rmax, ns, ngk)."""
    return U[:, :rmax].reshape(U.shape[0], rmax, ns, -1), R[:, :rmax]


def build_sources(ctx, cells, pts, *, mesh=None, rcond=1e-12, slab_bytes=5e8):
    """(B3) interpolating vectors of every k' at once, mapped to the k' spheres, Q-projected,
    compressed to an orthonormal range basis.

    The least-squares fit Xi_{k'} = (F P^dag)_{k'} (P P^dag)_{k'}^+ (ISDF Hadamard-Gram form)
    with both Grams from :func:`_fit_gram` (one k-grid FFT convolution: N_r N_xi N_k log
    N_k, no (k', q) pair loop).  P P^dag is formed on (nu, nu') tiles and moved to k' rows
    for the pseudo-inverse; F P^dag is formed on this rank's box rows and folded at once
    into the sphere coefficients S F_{k'}(G, nu) = sum_r e^{-iG.r} (F P^dag)_{k'}(r, nu) (a DFT
    GEMM, N_G N_r N_xi per k'), reduce-scattered onto k' rows; then per k' row
    S_{k'} = N^-1/2 S F_{k'} (P P^dag)_{k'}^+, Q (xi_nu e_sigma), thin SVD.  No rank ever
    holds Xi on the whole grid or any k' it does not own.

    ``cells`` : ``(nq, m_max, N_r_pad)`` box-rows layout (:func:`cells_box_rows`).
    Returns ``U (nkp, r, ns, ngkmax)``, ``R (nkp, r, N_xp ns)`` in the k'-rows layout
    (S = U R per k'; zero rows past nk, zero columns past N_xi ns), ``ranks (nk,)``.
    """
    mesh = _run_mesh(mesh)
    ax = _ax(mesh)
    px, py = _pxy(mesh)
    nd = px * py
    grid = ctx["grid"]
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    n_r = int(np.prod(grid))
    nkp = -(-nk // nd) * nd
    kgrid, gidx, order, _ = kgrid_tables(ctx["kvecs"])
    qv = np.asarray(ctx["qvecs"])
    qg = jnp.asarray(q_grid_index(qv, kgrid))
    kv = np.asarray(ctx["kvecs"])
    pts = np.asarray(pts)
    nxi = len(pts)
    nxp = -(-nxi // px) * px
    nrp = int(cells.shape[-1])
    uc = _occ_cells(ctx)                                           # (nk, N_r, nocc ns)
    pts_j = jnp.asarray(pts)
    upts = _pad_to(uc[:, pts_j], nxp, 1)
    cpts = _pad_to(_local(_take_program(mesh, 2)(cells, _place(pts_j, mesh))), nxp, 2)
    pk_p = _pad_to(jnp.asarray(cg.point_phase(kv, pts, grid)), nxp, 1)
    pq_p = _pad_to(jnp.asarray(cg.point_phase(qv, pts, grid)), nxp, 1)
    tabs = (qg, jnp.asarray(order), jnp.asarray(gidx))
    # P P^dag on tiles -> k' rows, pseudo-inverse per k' row
    upts, cpts, pk_p, pq_p = (_place(x, mesh) for x in (upts, cpts, pk_p, pq_p))
    tabs = tuple(_place(t, mesh) for t in tabs)
    PP = _pp_program(mesh, kgrid, nkp)(upts, upts, cpts, cpts, pk_p, pk_p, pq_p, pq_p, *tabs)
    _comm("PP tiles -> k' rows (B3')", 16.0 * nkp * nxp * nxp / nd, mesh, "all_to_all")
    Pinv = {}
    for dev, blk in _row_blocks(PP).items():
        Pinv[dev] = jnp.stack([cg.herm_pinv_power(blk[i], -1.0, rcond)
                               for i in range(int(blk.shape[0]))])
    del PP
    # F P^dag on box rows, summed into the k' spheres, reduce-scattered to k' rows
    arr = ctx["arr"]
    G = jnp.stack([arr["Gx"], arr["Gy"], arr["Gz"]], -1).astype(jnp.float64)   # (nk, ngk, 3)
    n_loc = nrp // nd
    slab = max(1, min(n_loc, int(slab_bytes // (16.0 * nk * nxp))))
    n_chunks = -(-n_loc // slab)
    rfrac = np.pad(_grid_frac(np.arange(n_r), grid), ((0, nrp - n_r), (0, 0)))
    SgF = _fit_rows_program(mesh, kgrid, nkp, slab, n_chunks)(
        _place(_pad_to(uc, nrp, 1), mesh, None, ax, None),
        _place(np.pad(_box_phase(kv, grid), ((0, 0), (0, nrp - n_r))), mesh, None, ax),
        cells, _place(np.pad(_box_phase(qv, grid), ((0, 0), (0, nrp - n_r))), mesh, None, ax),
        _place(rfrac, mesh, ax, None), upts, pk_p, cpts, pq_p, _place(G, mesh),
        _place(arr["mask"], mesh), *tabs)
    _comm("fit rows -> k' rows reduce-scatter (B3')", 16.0 * nkp * int(G.shape[1]) * nxp, mesh,
          "reduce_scatter")
    # per k' row: S = Q (xi e_sigma), its range basis
    psi_L = arr["psi_L"]
    blocks = _row_blocks(SgF)
    rows = {dev: (r0, r1) for dev, r0, r1 in _row_shards(nkp, mesh)}
    loc = {}
    for dev, sgf in blocks.items():
        r0, r1 = rows[dev]
        kps = np.arange(r0, r1)
        loc[dev] = _range_rows(sgf, Pinv[dev], _on(psi_L[jnp.asarray(np.minimum(kps, nk - 1))], dev),
                               _on(jnp.asarray(kps < nk), dev), ns=ns, n_r=n_r)
    del SgF, Pinv
    rk = np.zeros(nkp, np.int64)
    for dev, (r0, r1) in rows.items():
        rk[r0:r1] = np.asarray(loc[dev][2])
    if jax.process_count() > 1:
        from common.collectives import all_gather_processes
        rk = np.asarray(all_gather_processes(rk)).max(axis=0)
    rmax = int(rk.max())
    Ub, Rb = {}, {}
    for dev, (U_, R_, _) in loc.items():
        Ub[dev], Rb[dev] = _rank_cut(U_, R_, rmax=rmax, ns=ns)
    return _rows_global(mesh, Ub, nkp), _rows_global(mesh, Rb, nkp), rk[:nk]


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


@functools.lru_cache(maxsize=None)
def _vectors_program(mesh, sphere_tx, vector_batch, treedef):
    """:func:`_pass_vectors` on this rank's k' rows (per-k H operands row-sharded,
    V_scf and the nonlocal coupling replicated; no collective)."""
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    K, R = P(_ax(mesh)), P()
    E = jax.tree_util.tree_unflatten(treedef, [R] * treedef.num_leaves)
    hspec = (K, K, K, K, K, K, R, E)
    C = P(None, _ax(mesh))

    def body(U, Ub, coef, a, b, hargs, psi_L, e_L, lam_star):
        return _pass_vectors(U, Ub, coef, a, b, hargs, psi_L, e_L, lam_star,
                             sphere_tx=sphere_tx, vector_batch=vector_batch)
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(K, K, C, K, K, hspec, K, K, K),
                             out_specs=(C, C), check_vma=False))


def propagator_vectors(ctx, U, coef, *, mesh=None, block_bytes=6e9):
    """Pass-1 form: ``(eta (N_s, nkp, r, ns, ngk), M (N_s, nkp, r, r))``; p H-applications per
    vector, in the k'-rows layout of ``U (nkp, r, ns, ngk)``.

    The Chebyshev recurrence runs on column blocks of U (independent columns),
    sized so a rank's block accumulators fit ``block_bytes``.
    """
    from . import high_band_response as hbr
    mesh = _run_mesh(mesh)
    nd = int(mesh.devices.size)
    ax = _ax(mesh)
    coef = np.asarray(coef)
    n_s = int(coef.shape[0])
    nkp, r = int(U.shape[0]), int(U.shape[1])
    nk = int(ctx["nk"])
    _, rows, rep = hbr._row_operands(ctx, mesh, ax) if nd > 1 else (None, None, None)
    if nd == 1:
        arr = ctx["arr"]
        rows = {k: arr[k] for k in hbr._ROW_KEYS}
        rep = dict(V_scf=arr["V_scf"], vnl_E=arr["vnl_E"])
    rows = {k: (v if int(v.shape[0]) == nkp else _pad_program(mesh, nkp, 0, (ax,))(v))
            for k, v in rows.items()} if nkp != nk else rows
    hargs = hbr._mesh_hargs(rows, rep)
    prog = _vectors_program(mesh, ctx["sphere_tx"], ctx["vector_batch"],
                            jax.tree_util.tree_structure(rep["vnl_E"]))
    cf = _place(np.pad(coef, ((0, 0), (0, nkp - coef.shape[1]), (0, 0))), mesh, None, ax)
    per_col = 16.0 * (nkp // nd) * int(U.shape[2]) * int(U.shape[3]) * (n_s + 4)
    nb = max(1, min(r, int(block_bytes // per_col)))
    nblk = -(-r // nb)
    nb = -(-r // nblk)
    pad = nblk * nb - r
    Up = _pad_program(mesh, r + pad, 1, (ax,))(U) if pad else U
    eta = M = None
    for i in range(nblk):
        Ub = _cols_program(mesh, nb)(Up, _place(np.int32(i * nb), mesh))
        eb, mb = prog(U, Ub, cf, rows["a"], rows["b"], hargs, rows["psi_L"], rows["e_L"],
                      rows["lam_star"])
        if eta is None:
            eta = _zeros_like_program(mesh, (n_s,) + tuple(Up.shape))()
            M = _zeros_like_program(mesh, (n_s, nkp, r, nblk * nb))()
        eta, M = _put_block(eta, M, eb, mb, i * nb, axis_eta=2, axis_m=3)
    if pad:
        eta, M = eta[:, :, :r], M[..., :r]
    return eta, M


@functools.lru_cache(maxsize=None)
def _cols_program(mesh, nb):
    """Columns ``[c0, c0 + nb)`` of a k'-rows ``(nkp, r, ...)`` array (axis 1), k'-rows layout."""
    return jax.jit(lambda x, c0: lax.dynamic_slice_in_dim(x, c0, nb, 1),
                   out_shardings=_sharding(mesh, _ax(mesh)))


@functools.lru_cache(maxsize=None)
def _zeros_like_program(mesh, shape):
    """Zeros ``(N_s, nkp, ...)`` in the k'-rows layout of axis 1."""
    return jax.jit(lambda: jnp.zeros(shape, jnp.complex128),
                   out_shardings=_sharding(mesh, None, _ax(mesh)))


def propagator_moments(ctx, U, coef, *, mesh=None):
    """``M (N_s, nkp, r, r)`` from Gram moments (doubling: p/2 H-applications per vector).

    ``gw.high_band_response.chebyshev_moments_high`` on the k'-rows layout of ``U``
    (``mesh=``, rows only: every k' is independent, no collective in the recurrence);
    the result stays in the k'-rows layout for (B6) and (B7).
    """
    from . import high_band_response as hbr
    mesh = _run_mesh(mesh)
    if int(mesh.devices.size) == 1:
        return hbr.chebyshev_moments_high(ctx, jnp.asarray(U)[:int(ctx["nk"])],
                                          coef=jnp.asarray(coef), gram=True)
    nk, nkp = int(ctx["nk"]), int(U.shape[0])
    M = hbr.chebyshev_moments_high(ctx, U, coef=np.asarray(coef), gram=True, mesh=mesh,
                                   source_axes=())
    if int(M.shape[1]) != nkp:                     # K pads to the device count and slices
        M = _pad_program(mesh, nkp, 1, (None, _ax(mesh)))(M)
    del nk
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
#  (B6) point-space forms on (nu, nu') tiles
# ═══════════════════════════════════════════════════════════════════════

@functools.lru_cache(maxsize=None)
def _forms_program(mesh, kgrid, ns, nk, nq, nu_f, nt, xp):
    """One column block of (B6): every term, then the forms' partial sums of this rank.

    k' rows: G_s(k') = R^dag M_s R[:, block] (this rank's k'); one all_to_all moves it to
    the (nu, nu' in block) tile with every k; on the tile: G~_s o Gocc_s, the k-grid
    FFT correlation (rank-local), the wedge q rows, the spin sum -> kappa_u,q tiles;
    then Yt_u,q[nu]^dag kappa Yt_u,q[nu'] of the tile, added to this rank's partials.
    """
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    ax = _ax(mesh)
    px, py = _pxy(mesh)
    xt = nt * ns

    def body(acc, M, R, Rh, b, ph_r, ph_c, psi_r, psi_c, B, freq, Y_r, Y_c, order, refl, qg):
        Rc = lax.dynamic_slice_in_dim(R, b * xt, xt, 2)                     # (nkl, r, Xt)
        pc, qc = ph_c[:, b, 0], psi_c[:, :, b, 0]                          # this rank's columns
        n_i = int(ph_r.shape[1]) // ns
        n_s = int(M.shape[0])

        def g_rows(s):                                                      # this rank's k'
            return jnp.einsum("kia,kaj->kij", Rh, jnp.einsum("kab,kbj->kaj", M[s], Rc))

        def term(s, carry):
            # software pipeline: the k' rows of term s + 1 are built while term s's
            # all_to_all is in flight (independent work in the same step)
            kap, G = carry
            G_next = g_rows(jnp.minimum(s + 1, n_s - 1))
            G = _rows_to_tiles(G, px, py, ax)[:nk]                          # (nk, Xp/px, Xt/py)
            Gt = ph_r[:, :, None] * G * jnp.conj(pc)[:, None, :]
            Go = jnp.einsum("kv,kvi,kvj->kij", B[s].astype(jnp.complex128), jnp.conj(psi_r), qc)
            corr = cg.kgrid_convolution(Gt[order], Go[refl], kgrid)         # sum_k G~[k+q] Go[k]
            c = corr[qg]
            c = c.reshape(nq, n_i, ns, c.shape[2] // ns, ns).sum(axis=(2, 4))
            return kap.at[freq[s]].add(c), G_next
        kap = jnp.zeros((nu_f, nq, n_i, nt // py), jnp.complex128)
        kap, _ = lax.fori_loop(0, n_s, term, (kap, g_rows(0)))
        part = jnp.einsum("uqim,uqij,uqjn->uqmn", jnp.conj(Y_r), kap, Y_c[:, :, b, 0])
        return acc + part[None]
    K, R_ = P(None, ax), P(ax)
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(
        P(ax), K, R_, R_, P(), P(None, "x"), P(None, None, "y"), P(None, None, "x"),
        P(None, None, None, "y"), P(), P(), P(None, None, "x", None),
        P(None, None, None, "y"), P(), P(), P()), out_specs=P(ax), check_vma=False),
        donate_argnums=(0,))


def point_forms(ctx, M, R, pts, kern, field_pts, *, mesh=None, tile=None, tile_bytes=1e9):
    """(B6) ``Yt_u,q^dag kappa_u,q Yt_u,q`` for every frequency u and wedge q.

    ``M (N_s, nkp, r, r)`` and ``R (nkp, r, N_xp ns)`` in the k'-rows layout;
    ``field_pts[u][iq]`` : (N_xi, m) point values of the fields Y = v^1/2 X contracted
    at frequency u (process-local).  kappa lives on (nu, nu') tiles with every k on the
    rank (:func:`_forms_program`), in column blocks of ``tile`` points.  Returns
    ``forms[u][iq]`` (m, m), process-local.
    """
    mesh = _run_mesh(mesh)
    px, py = _pxy(mesh)
    nd = px * py
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    grid = ctx["grid"]
    kgrid, _, order, refl_order = kgrid_tables(ctx["kvecs"])
    qg = jnp.asarray(q_grid_index(ctx["qvecs"], kgrid))
    nxi = len(pts)
    nxp = int(R.shape[2]) // ns
    nq = len(ctx["qvecs"])
    nu_f = len(field_pts)
    if tile is None:              # per-rank bytes of one (k, nu, nu') tile ~ tile_bytes
        tile = int(tile_bytes * nd // (16.0 * nk * nxp * ns * ns))
    nt = max(py, min(-(-nxp // py) * py, (int(tile) // py) * py))
    nblk = -(-nxp // nt)
    ncol = nblk * nt
    if ncol != nxp:
        R = _pad_program(mesh, ncol * ns, 2, (_ax(mesh),))(R)
    kv = np.asarray(ctx["kvecs"])
    ph1 = cg.point_phase(kv, pts, grid)                                   # (nk, N_xi)
    ph = np.repeat(np.pad(ph1, ((0, 0), (0, ncol - nxi))), ns, axis=1)   # (nk, X) (nu, sigma)
    uc = ctx["arr"]["u_occ_r"]
    nocc = uc.shape[1]
    up = uc.reshape(nk, nocc, ns, -1)[:, :, :, jnp.asarray(pts)]          # (nk, nocc, ns, N_xi)
    psi = jnp.moveaxis(_pad_to(up, ncol, 3), 2, 3).reshape(nk, nocc, ncol * ns) * jnp.asarray(ph)[:, None, :]
    xc = nt * ns // py
    ph_c = ph.reshape(nk, nblk, py, xc)
    psi_c = psi.reshape(nk, nocc, nblk, py, xc)
    mmax = max(int(f.shape[1]) for fu in field_pts for f in fu)
    Y = jnp.stack([jnp.stack([_pad_to(_pad_to(_local(f), ncol, 0), mmax, 1) for f in fu])
                   for fu in field_pts])                                   # (nu_f, nq, ncol, m)
    Y_c = Y.reshape(nu_f, nq, nblk, py, nt // py, mmax)
    freq = jnp.asarray(np.asarray(kern["freq"]), jnp.int32)
    B = jnp.asarray(kern["B"])
    ax = _ax(mesh)
    prog = _forms_program(mesh, kgrid, ns, nk, nq, nu_f, nt, nxp * ns)
    args = (M, R, None, _place(ph[:, :nxp * ns], mesh, None, "x"),
            _place(ph_c, mesh, None, None, "y"), _place(psi[:, :, :nxp * ns], mesh, None, None, "x"),
            _place(psi_c, mesh, None, None, None, "y"), _place(B, mesh), _place(freq, mesh),
            _place(Y[:, :, :nxp], mesh, None, None, "x", None),
            _place(Y_c, mesh, None, None, None, "y"), _place(jnp.asarray(order), mesh),
            _place(jnp.asarray(refl_order), mesh), _place(qg, mesh))
    acc = _zeros_rows(mesh, (nu_f, nq, mmax, mmax))
    Rh = _conj_t_program(mesh, nxp * ns)(R)                      # (nkp, Xp, r), once per pass
    for ib in range(nblk):
        acc = prog(acc, args[0], args[1], Rh, _place(np.int32(ib), mesh), *args[3:])
    del Rh
    _comm("G_s k' rows -> tiles (B6)", 16.0 * int(M.shape[0]) * nblk * (int(R.shape[0]) // nd)
          * nxp * ns * nt * ns, mesh, "all_to_all")
    tot = _rank_sum(acc, mesh, "forms rank sum (B6)")
    pref = float(ctx["n_deg"]) / nk
    del ax
    return [[pref * tot[iu, iq, :field_pts[iu][iq].shape[1], :field_pts[iu][iq].shape[1]]
             for iq in range(nq)] for iu in range(nu_f)]


# ═══════════════════════════════════════════════════════════════════════
#  (B7) back-projection of the first block, on k' rows
# ═══════════════════════════════════════════════════════════════════════

@functools.lru_cache(maxsize=None)
def _backproj_program(mesh, grid, kgrid, ns, nk, nq, nu_f, nb, vectors):
    """One point block of (B7), every term: k' rows -> point columns with every k.

    k' rows: the sphere vectors eS_s(k') = [Q A_s Q S]_{block} = U (M_s R_b) (or the vector
    accumulators) of this rank's k'; ONE all_to_all moves them to this rank's slice of the
    block's points (nu, sigma') with EVERY k' (sphere vectors, N_G per point: N_r/N_G
    cheaper than moving box arrays).  Then, rank-locally and exactly as on one device:
    box IFFT, eta~_s(k')(nu sigma', r sigma), gocc_s(k) for every k on the slice, the
    k-grid FFT correlation T_q(nu, r) = sum_k gocc_s(k) o eta~_s(k+q) on the wedge q, and
    per u and q the sphere gather and the contraction with the slice's field points,
    added to this rank's partial (D_q, m) sums.
    """
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    ax = _ax(mesh)
    nd = int(mesh.devices.size)
    n = int(np.prod(grid))
    xb = nb * ns
    xs = xb // nd                                     # this rank's (nu, sigma') columns
    ns_pts = nb // nd

    def body(acc, E, R, M, b, flat, mask, ph_box, phb, ucon, psi, B, freq, order, refl,
             qg, box_q, sph, Yb):
        me = lax.axis_index(ax)
        Rb = lax.dynamic_slice_in_dim(R, b * xb, xb, 2)                     # (nkl, r, Xb)
        c0 = b * xb + me * xs                                               # my columns
        pb = lax.dynamic_slice_in_dim(phb, c0, xs, 1)                       # (nk, xs)
        psib = lax.dynamic_slice_in_dim(psi, c0, xs, 2)                     # (nk, nocc, xs)

        def term(s, T):
            if vectors:
                e_s, Rs = E[s], Rb
            else:
                e_s, Rs = E, jnp.einsum("kab,kbj->kaj", M[s], Rb)
            eS = jnp.einsum("kasg,kaj->kjsg", e_s, Rs)                     # (nkl, Xb, ns, ngk)
            eS = lax.all_to_all(eS, ax, 1, 0, tiled=True)[:nk]              # (nk, xs, ns, ngk)
            eS = eS * mask[:, None, None, :]
            er = jax.vmap(lambda c, f: cg.scatter_to_box(c, f, grid))(eS, flat)
            er = er.reshape(nk, xs, ns, n) / math.sqrt(n)                   # IFFT_o
            et = er * ph_box[:, None, None, :] * jnp.conj(pb)[:, :, None, None]
            et = jnp.moveaxis(et, 1, 3)                                     # (nk, ns, N_r, xs)
            go = jnp.einsum("kv,kvsr,kvj->ksrj", B[s].astype(jnp.complex128), ucon, psib)
            corr = cg.kgrid_convolution(et[order], go[refl], kgrid)         # sum_k go[k] et[k+q]
            c = corr[qg].sum(axis=1)                                        # sigma: (nq, N_r, xs)
            return T.at[freq[s]].add(c.reshape(nq, n, ns_pts, ns).sum(axis=3))
        T = jnp.zeros((nu_f, nq, n, ns_pts), jnp.complex128)
        T = lax.fori_loop(0, int(B.shape[0]), term, T)
        yb = lax.dynamic_slice_in_dim(Yb, b * nb + me * ns_pts, ns_pts, 1)   # (nq, my points, m)
        outs = []
        for iu in range(nu_f):
            ou = []
            for iq in range(nq):
                f = jnp.moveaxis(T[iu, iq], 0, 1) * box_q[iq][None, :]      # (my points, N_r)
                Zq = n * cg.gather_from_box(f.reshape((ns_pts,) + tuple(grid)), sph[iq], grid)
                ou.append(Zq.T @ yb[iq])                                    # (D_max, m)
            outs.append(jnp.stack(ou))
        return acc + jnp.stack(outs)[None]
    K = P(ax)
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(
        K, P(None, ax) if vectors else K, K, P() if vectors else P(None, ax), P(), P(), P(),
        P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P()), out_specs=K,
        check_vma=False), donate_argnums=(0,))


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


def back_projection(ctx, eta, R, pts, kern, field_pts, sphere_flat_q, *, mesh=None,
                    block=None, block_bytes=None, M=None):
    """(B7) ``K X`` restricted to the density spheres, before the v^1/2 factor.

    ``field_pts[iq]`` (N_xi, m) points of Y = v^1/2 X; ``sphere_flat_q[iq]``
    (D_q,) flat box index of the density sphere rows.  Returns per frequency u
    and wedge q the D_q x m array (n_deg/N_k) sum_r e^{-i(q+G).r} sum_nu Yt T_q,
    i.e. -chi_H(iu) Y on the sphere (multiply by v^1/2 for K X), process-local.

    ``eta`` : (N_s, nkp, r, ns, ngk) the vectors Q A_s Q U; or, with ``M``
    (N_s, nkp, r, r) given, the basis U itself (eta_s = U M_s, valid when U spans the
    k' Q space, :func:`spans_q_space`).  ``eta``/``U``, ``R``, ``M`` in the k'-rows
    layout; per point block the sphere vectors move to point-column ownership with every
    k (:func:`_backproj_program`) and the (D_q, m) partials are summed over the ranks once.
    """
    mesh = _run_mesh(mesh)
    nd = int(mesh.devices.size)
    ns = int(ctx["ns"])
    nk = int(ctx["nk"])
    grid = tuple(int(g) for g in ctx["grid"])
    n = int(np.prod(grid))
    kgrid, _, order, refl_order = kgrid_tables(ctx["kvecs"])
    qv = np.asarray(ctx["qvecs"])
    qg = q_grid_index(qv, kgrid)
    nq = len(qv)
    nxi = len(pts)
    nxp = int(R.shape[2]) // ns
    nkp = int(R.shape[0])
    if block is None:
        if block_bytes is None:
            block_bytes = _backproj_block_bytes()
        block = max(1, min(nxp, int(block_bytes * nd // (16.0 * nk * ns * ns * n))))
    nb = -(-int(block) // nd) * nd                     # every rank gets nb / P points
    nblk = -(-nxp // nb)
    ncol = nblk * nb
    kv = np.asarray(ctx["kvecs"])
    ph_box = _box_phase(kv, grid)                                         # (nk, N_r)
    ph1 = np.pad(cg.point_phase(kv, pts, grid), ((0, 0), (0, ncol - nxi)))
    phb = np.repeat(ph1, ns, axis=1)                                      # (nk, X)
    uc = ctx["arr"]["u_occ_r"]
    nocc = uc.shape[1]
    ucon = jnp.conj(uc.reshape(nk, nocc, ns, n) * jnp.asarray(ph_box)[:, None, None, :])
    up = uc.reshape(nk, nocc, ns, n)[:, :, :, jnp.asarray(pts)]
    psi = (jnp.moveaxis(_pad_to(up, ncol, 3), 2, 3).reshape(nk, nocc, ncol * ns)
           * jnp.asarray(phb)[:, None, :])
    flat, mask = _sphere_flat(ctx)
    B = jnp.asarray(kern["B"])
    freq = jnp.asarray(np.asarray(kern["freq"]), jnp.int32)
    nu_f = int(np.asarray(kern["freq"]).max()) + 1
    box_q = np.stack([_box_phase(-qv[iq][None], grid)[0] for iq in range(nq)])   # e^{-iq.r}
    dmax = max(len(f) for f in sphere_flat_q)
    sph = np.stack([np.pad(np.asarray(f), (0, dmax - len(f))) for f in sphere_flat_q])
    mmax = max(int(f.shape[1]) for f in field_pts)
    Yb = jnp.stack([_pad_to(_pad_to(_local(f), ncol, 0), mmax, 1) for f in field_pts])
    vectors = M is None
    ax = _ax(mesh)
    if ncol * ns != int(R.shape[2]):
        R = _pad_program(mesh, ncol * ns, 2, (ax,))(R)
    prog = _backproj_program(mesh, grid, kgrid, ns, nk, nq, nu_f, nb, vectors)
    Mg = M if M is not None else _place(np.zeros((1,), np.complex128), mesh)
    rep = [_place(x, mesh) for x in (flat, mask, ph_box, phb, ucon, psi, B, freq,
                                     jnp.asarray(order), jnp.asarray(refl_order),
                                     jnp.asarray(qg), box_q, sph, Yb)]
    acc = _zeros_rows(mesh, (nu_f, nq, dmax, mmax))
    for ib in range(nblk):
        acc = prog(acc, eta, R, Mg, _place(np.int32(ib), mesh), *rep)
    n_s = int(B.shape[0])
    _comm("eta sphere vectors k' rows -> point columns (B7)",
          16.0 * n_s * nblk * (nkp // nd) * nb * ns * ns * int(ctx["ngkmax"]), mesh, "all_to_all")
    tot = _rank_sum(acc, mesh, "back-projection rank sum (B7)")
    pref = float(ctx["n_deg"]) / nk
    return [[pref * tot[iu, iq, :len(sphere_flat_q[iq]), :field_pts[iq].shape[1]]
             for iq in range(nq)] for iu in range(nu_f)]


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


@functools.lru_cache(maxsize=None)
def _reuse_program(mesh):
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    K = P(_ax(mesh))

    def body(U1, U2, R2):
        C = jnp.einsum("kisg,kjsg->kij", jnp.conj(U1), U2)            # (nk, r1, r2)
        res = U2 - jnp.einsum("kisg,kij->kjsg", U1, C)
        n2 = jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(U2) ** 2, axis=(1, 2, 3)), 1e-300))
        rel = jnp.sqrt(jnp.sum(jnp.abs(res) ** 2, axis=(1, 2, 3))) / n2
        return jnp.einsum("kij,kjx->kix", C, R2), rel
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(K, K, K), out_specs=(K, K),
                             check_vma=False))


def _reuse_basis(U1, U2, R2, tol=1e-9, *, mesh=None):
    """R2 in U1's basis when span U2 ⊂ span U1 on every k' (else None); k'-rows layout."""
    R2r, rel = _reuse_program(_run_mesh(mesh))(U1, U2, R2)
    rel = np.asarray(_local(rel))
    if float(rel.max()) > tol:
        return None, float(rel.max())
    return R2r, float(rel.max())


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
    n_xi : int — interpolation points per pass (N_xi; whole orbits with ``orbit``: >= N_xi).
    orbit : (N_r,) int or None — symmetry-orbit labels of the box points: orbit-closed
        point sets (the run's little groups act on them; plain pivoting breaks the
        symmetry of B_H at the 1e-4 level, agent P's Si8 measurement).
    mesh : Mesh or None — the run's ('x', 'y') mesh (None: one device).  Layout per
        stage in the "Layout" section above: k' rows for sources, Chebyshev passes and
        (B7); box rows for the sketch and the fit rows; (nu, nu') tiles for (B6).

    Returns
    -------
    corr : dict u -> list (wedge q) of (m, m) F^dag dY = B_H - V (Hermitian).
    stats : dict (timings, ranks, H-applications, kernel terms, j = 1 forms).
    """
    from .screening_sternheimer import _range_basis
    mesh = _run_mesh(mesh)
    if ctx.get("sharded"):
        raise ValueError(
            "GATE high_band_compressed_sharded: got a high-band context distributed over "
            "processes (build_high_band_context(mesh=)); want the whole context on every "
            "process; why: the box/point tables (u_occ on the box, psi_L per k') are read "
            "by every rank and only re-laid out here; fix: build_high_band_context without "
            "mesh=")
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
        Q, sh = _range_basis(jnp.asarray(_local(f["F"])))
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
    cells = cells_box_rows(y_train, flat_q, grid, mesh)
    pts1 = select_points(ctx, cells, n_xi, mesh=mesh, m_q=[int(y.shape[1]) for y in y_train],
                         orbit=orbit)
    import zlib
    st["points_crc"] = [zlib.crc32(np.asarray(pts1, np.int64).tobytes())]
    st["n_points"] = [len(pts1)]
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
    forms1 = point_forms(ctx, M1, R1, pts1, kern, [fp1] * nu_f, mesh=mesh, tile=tile)
    t0 = tick("forms1", t0)
    st["forms_j1"] = forms1
    if not two_blocks:
        del eta
        forms, W = forms1, [[Q for Q in Qf] for _ in range(nu_f)]
    else:
        KQ = back_projection(ctx, eta, R1, pts1, kern, fp1, flat_q, mesh=mesh, block=block,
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
            y2c = [jnp.concatenate(ys, axis=1) for ys in y2]
            cells2 = cells_box_rows(y2c, flat_q, grid, mesh)
            pts2 = select_points(ctx, cells2, n_xi, seed=23, mesh=mesh,
                                 m_q=[int(y.shape[1]) for y in y2c], orbit=orbit)
            del y2c
            st["points_crc"].append(zlib.crc32(np.asarray(pts2, np.int64).tobytes()))
            st["n_points"].append(len(pts2))
            t0 = tick("points2", t0)
            U2, R2, rk2 = build_sources(ctx, cells2, pts2, mesh=mesh)
            del cells2
            t0 = tick("sources2", t0)
            st["source_rank2"] = [int(rk2.min()), int(rk2.max())]
            R2r, res = _reuse_basis(U1, U2, R2, mesh=mesh)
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
            forms = point_forms(ctx, M2, R2, pts2, kern, fp2, mesh=mesh, tile=tile)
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
    st["comm_bytes_per_rank"] = comm_report()
    for u in corr:              # basis-order-free fingerprint for cross-run / cross-layout parity
        fp = []
        for c in corr[u]:
            w = np.linalg.eigvalsh(np.asarray(c))
            fp.append(f"tr {float(w.sum()):.12e} eig {w[0]:.12e} {w[1]:.12e} {w[-1]:.12e}")
        log.info(f"  [high-band compressed] B_H - V at u = {u:.6g} Ry per wedge q: "
                 + " | ".join(fp))
    if report is not None:
        report.update(st)
    log.info(f"  [high-band compressed] N_xi {n_xi} (points {st['n_points']}"
             f"{', orbit-closed' if orbit is not None else ''}), terms {kern['n_terms']} (degree "
             f"{kern['degree']}), source rank {st['source_rank1']}, block-2 dims "
             f"{st.get('block2_dims')}, H-applies {st['h_applies1']} + "
             f"{st.get('h_applies2', 0)}, {st['seconds']:.1f} s "
             f"({', '.join(f'{k} {v:.1f}' for k, v in st['times'].items())}); "
             f"ranks {int(mesh.devices.size)}, sent per rank "
             f"{sum(st['comm_bytes_per_rank'].values()) / 2**30:.2f} GiB ("
             + ", ".join(f"{k} {v / 2**30:.3f}" for k, v in st["comm_bytes_per_rank"].items())
             + ")")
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
    # The products are psi_v x (range of F): rank F <= min(N_mu, D_q) fields per q.  N_mu is
    # the count of nonzero columns (F is padded to the mesh: zero columns past N_mu).
    F0 = np.asarray(_local(fields[0]["F"]))
    n_mu = min(int(np.count_nonzero(np.abs(F0).sum(axis=0))),
               max(int(f["F"].shape[0]) for f in fields))
    ratio = float(config.screening.high_band_xi_per_mu)
    grid_n = int(np.prod(ctx["grid"]))
    n_xi = min(int(round(ratio * n_mu)), grid_n)
    orbit = None if sym is None else cg.box_point_orbits(sym, ctx["grid"])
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
        if _layout_check_requested() and int(_run_mesh(state.get("mesh")).devices.size) > 1:
            _layout_check(state, corr, st)
        if stats is not None:
            stats.append(dict(role=role, backend="compressed",
                              **{k: v for k, v in st.items()
                                 if k not in ("forms_j1", "KQ")}))
    mesh = _run_mesh(state.get("mesh"))
    return [_place(c, mesh) for c in state["cache"][key]]     # replicated on the run's mesh


def _layout_check_requested():
    import os
    return os.environ.get("LORRAX_HIGH_BAND_LAYOUT_CHECK", "").strip().lower() not in (
        "", "0", "false", "no", "off")


def _layout_check(state, corr, st):
    """Diagnostic (``LORRAX_HIGH_BAND_LAYOUT_CHECK=1``, P > 1): every rank re-runs the whole
    closure on ONE device (1 x 1 mesh on its own GPU) on the SAME inputs (context, fields)
    and logs max |dB_P - dB_1| / |dB_1| over (u, q) and both runs' point checksums: the
    layout's own error, separated from upstream differences between a P-rank and a 1-rank
    run (the zeta fit is itself P-dependent at roundoff, and the pivoted point selection
    turns roundoff into a different point set)."""
    ref, st1 = compressed_closure(state["ctx"], state["fields"], state["freqs"],
                                  n_xi=state["n_xi"], kernel_rtol=state["kernel_rtol"],
                                  mesh=_mesh1(), orbit=state.get("orbit"))
    rel = max(float(np.linalg.norm(np.asarray(corr[u][iq]) - np.asarray(ref[u][iq]))
                    / max(float(np.linalg.norm(np.asarray(ref[u][iq]))), 1e-300))
              for u in corr for iq in range(len(corr[u])))
    st["layout_check_rel"] = rel
    log.info(f"  [high-band compressed] LAYOUT CHECK ({int(_run_mesh(state.get('mesh')).devices.size)} "
             f"ranks vs one device, same inputs): max |dB_P - dB_1|/|dB_1| = {rel:.3e}; points "
             f"crc {st.get('points_crc')} vs {st1.get('points_crc')}")
