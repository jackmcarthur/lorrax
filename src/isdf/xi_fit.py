"""The second ISDF fit: interpolating vectors ξ of a separable product family.

The empty-band-free GW stages (``gw.screening_compressed``, route (d), and the
Σ tail T3 of ``gw.sigma_high_band``) never sample excluded states at points;
they interpolate the LOW-energy products that feed them and propagate the
excluded space between the interpolating vectors (THEORY_ADDENDUM §7).  This
module is that second fit, in the form of the charge ζ fit
(``docs/theory/isdf-zeta-vq.md`` §1–3) with the right factor generalised from
orbitals to fields:

Products at product momentum k' (every k' of the full Γ-centred k list)

    f(r) = e^{iG₀·r} L_{k,l}(r) R_{j,b}(r),      k + m_j = k' + G₀,             (P)

with the left factor L (orbitals u_{vkσ}(r) on the box, spinor components as
columns) at every k and the right factor R_j (fields c_{jb}(r)) at momentum
m_j on the k grid.  chi sources: L = occupied u, R = v^{1/2} F at m = q (wedge);
Σ sources: L = QP-window u, R = conj(ĝ_{jq}) at m = −q.

(X1) points r_ν: the production orbit-blocked QRCP
     (``centroid.sketch_select.sketch_block_select``) on a Khatri–Rao sketch of
     (P) (:func:`product_sketch`): whole symmetry orbits when ``orbit`` is given.
(X2) normal equations of the least-squares fit f(r) ≈ Σ_ν ξ_{k'ν}(r) f(r_ν):
         Z_{k'}(r, ν) = Σ_j e^{iG₀·(r − r_ν)} D^L_{k}(r, ν) D^R_j(r, ν),
         D^L_k(r, ν) = Σ_l L_{kl}(r) conj L_{kl}(r_ν),  D^R_j = Σ_b R_{jb}(r) conj R_{jb}(r_ν),
         C_{k'}(ν', ν) = Z_{k'}(r_ν', ν)   (Hermitian PSD).
     With e^{iG₀·d} = e^{ik·d} e^{im·d} e^{−ik'·d} (d = r − r_ν) the sum over the
     pairs (k, j) of one k' is ONE cyclic convolution over the k grid
     (isdf-zeta-vq.md §1: the ζ fit's k-correlation, here a convolution), run
     through the ``ffi.fft`` k-lead router.
(X3) G space first, C⁺ after (isdf-zeta-vq.md §3): Z̃_{k'}(ν, G) on the k'
     orbital sphere accumulates slab by slab of grid rows (a DFT GEMM, so ξ(r)
     never exists on the whole grid), then
         ξ̃_{k'}(ν, G) = Σ_ν' conj(C⁺_{k'})(ν, ν') Z̃_{k'}(ν', G),
     C⁺ by the charge fit's one conditioning seam ``isdf.cplus`` (rank cut
     λ > rcond·λ_max, never inside a degenerate multiplet).

Convention of the output (the IFFT_o of ``gw.high_band_response``):
ξ̃_{k'ν}(G) = N_r^{-1/2} Σ_r ξ_{k'ν}(r) e^{−iG·r} on each k' sphere, pads zero.

Cost per k' (N = system size): Gram rows N_r N_ξ (n_l + n_R) + N_r N_ξ N_k log N_k
for the convolution, N_G N_r N_ξ for the sphere DFT, N_ξ³ for the factor.
Memory: one slab of grid rows (N_k × n × N_ξ), C and its factor N_k N_ξ²,
Z̃ N_k N_ξ N_G.
"""
from __future__ import annotations

import functools
import math

import numpy as np
import jax
import jax.numpy as jnp

from common.log import get_logger

log = get_logger(__name__)

#: Points per propagated source (``oracle/SCREENING_SCALING.md`` §4 (d)): with N
#: points the consumers propagate at most the rank-(N/OVERSAMPLE) W-weighted
#: truncation of the sources per spinor component (``gw.complement_green.source_basis``);
#: extra points cost no H-applications, only point-space work (∝ N², which is the
#: larger stage on the Si decks: see the I1 report before raising it; 1 = range
#: compression only).
XI_OVERSAMPLE = 1

#: The symmetric fit: points closed under the run's space group (whole orbits of the
#: box points, ``gw.complement_green.box_point_orbits``) and, for the screening, the
#: whole star of every wedge field in the training set (``complement_green.field_star``).
#: Measured on Si8 (I1 report): the little-group/TRS asymmetry of the compressed W
#: 4.2e-4 (neither) -> 5.2e-5 (points only) -> 2.7e-8 (both; the cg backend: 2.7e-8).
XI_ORBIT_CLOSED = True

#: Relative eigenvalue cut of C_{k'}⁺ (the proof-of-concept fit's value; the
#: sources are range-compressed downstream at 1e-12, so near-null directions
#: of an over-complete point set carry no weight into the propagator).
XI_RCOND = 1e-12


# ═══════════════════════════════════════════════════════════════════════
#  k-grid bookkeeping
# ═══════════════════════════════════════════════════════════════════════

def kgrid_tables(kvecs):
    """Gamma-centred k grid of a full-zone list.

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
    """C-order k-grid index of each crystal vector of ``qvecs (n, 3)`` (refuses off-grid)."""
    n = np.asarray(qvecs, np.float64).reshape(-1, 3) * np.asarray(kgrid)
    if np.abs(n - np.rint(n)).max() > 1e-6:
        raise ValueError("GATE high_band_compressed_kgrid: a wedge q is not a k-grid vector")
    return np.ravel_multi_index(tuple(np.mod(np.rint(n).astype(np.int64), kgrid).T), kgrid)


def _grid_frac(pts, grid):
    return np.stack(np.unravel_index(np.asarray(pts), tuple(grid)), -1) / np.asarray(grid, float)


def box_phase(kfrac, grid):
    """``e^{2 pi i k.r}`` on the whole box, ``kfrac (n, 3)`` crystal -> ``(n, N_r)``."""
    r = _grid_frac(np.arange(int(np.prod(grid))), grid)
    return np.exp(2j * np.pi * np.asarray(kfrac).reshape(-1, 3) @ r.T)


def point_phase(kfrac, pts, grid):
    """``e^{ik·r_ν}`` at the points, ``kfrac (…, 3)`` crystal -> ``(…, n_xi)``."""
    return np.exp(2j * np.pi * np.asarray(kfrac) @ _grid_frac(pts, grid).T)


def _one_device_mesh():
    from common.collectives import single_device_mesh
    return single_device_mesh()


_KCONV: dict = {}


def _kconv(kgrid, mesh):
    """``(X, Y) -> Σ_q X[k − q] Y[q]`` on the flat k-lead axis, via the ``ffi.fft`` router
    (one callable per grid, mesh and backend, so the jitted Gram rows compile once)."""
    from ffi.fft import kconv_backend, make_local_kfft_klead
    key = (tuple(int(n) for n in kgrid), mesh, kconv_backend(mesh, kgrid))
    if key not in _KCONV:
        fwd = make_local_kfft_klead(mesh, kgrid, kind="fftn", norm="backward")
        inv = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="backward")
        _KCONV[key] = lambda X, Y: inv(fwd(X) * fwd(Y))
    return _KCONV[key]


# ═══════════════════════════════════════════════════════════════════════
#  (X1) the product sketch and the points
# ═══════════════════════════════════════════════════════════════════════

def product_sketch(left, right, n_rows, *, kvecs, grid, seed=11):
    """Khatri–Rao Gaussian sketch of the family (P): ``(n_rows, N_r)``.

    Row s is Σ_j Σ_k e^{iG₀·r} (Σ_l g_{s,j,k,l} L_{kl}(r)) (Σ_b h_{s,j,b} R_{jb}(r)),
    g, h ~ CN(0, 1) independent per (j, k) and per j, so E[Y^H Y] is the products'
    Gram summed over every (k, j) pair: the training metric of the fit.  Cost
    N_r (N_k n_l + n_R) n_rows per j.
    """
    rng = np.random.default_rng(seed)
    left = jnp.asarray(left)
    nk, n_r, n_l = left.shape
    kv = np.asarray(kvecs, np.float64)
    sk = jnp.zeros((n_r, int(n_rows)), jnp.complex128)
    for m, cells in right:
        # e^{iG0.r} with k + m = k' + G0: the umklapp of each source k
        k_to = kv + np.asarray(m, np.float64)[None]
        G0 = np.rint(k_to - _wrap_to_list(k_to, kv)).astype(np.int64)
        ph = jnp.asarray(box_phase(G0, grid))                                   # (nk, N_r)
        g = rng.standard_normal((nk, n_l, n_rows)) + 1j * rng.standard_normal((nk, n_l, n_rows))
        A = jnp.einsum("kr,kro,kos->rs", ph, left, jnp.asarray(g))
        cells = jnp.asarray(cells)
        h = rng.standard_normal((cells.shape[0], n_rows)) + 1j * rng.standard_normal(
            (cells.shape[0], n_rows))
        sk = sk + A * (cells.T @ jnp.asarray(h))
    return sk.T


def _wrap_to_list(kfrac, kvecs, tol=1e-8):
    """The list representative of each crystal vector of ``kfrac (n, 3)`` (refuses off-list)."""
    kv = np.asarray(kvecs, np.float64)
    d = np.asarray(kfrac, np.float64)[:, None, :] - kv[None]
    hit = np.all(np.abs(d - np.rint(d)) < tol, axis=-1)
    if not np.all(hit.sum(axis=1) == 1):
        raise ValueError("GATE xi_fit_kgrid: a product momentum k + m is not a unique "
                         "point of the context's k list")
    return kv[np.argmax(hit, axis=1)]


def select_points(sketch, n_xi, *, orbit=None, mesh=None, block_orbits=None, gamma=None):
    """(X1) points: the production orbit-blocked QRCP on a product sketch.

    ``sketch (n_rows, N_r)`` -> sorted flat box indices.  The selection is
    ``centroid.sketch_select.sketch_block_select`` (the centroid driver's
    prune, ``docs/theory/centroid-selection.md``) with every box point a
    candidate; ``orbit (N_r,)`` labels (``complement_green.box_point_orbits``)
    deliver whole symmetry orbits, otherwise every point is its own group.
    The default (``None``) takes the centroid driver's blocks (up to ~1024 candidate
    columns per block, ``gamma`` 0.7: pivoted Cholesky inside a block, a near-greedy QRCP
    order in few passes); ``block_orbits = 1, gamma = 1`` is the sequential greedy order,
    exactly LAPACK geqp3 on the sketch.  Measured (I1 report): the same B_H accuracy on
    real Si at 2 N_mu (3.6e-4 vs 3.4e-4 relative to the correction; the oracle's
    §4 finding that the selection variant does not move L), 5x less wall on Si8
    (13 s vs 64 s for 3200 points: the sequential order deflates the whole sketch once
    per pivot).  Returns ``(n,)``,
    ``n <= n_xi`` (whole orbits under the budget).
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid.sketch_select import (CAND, GAMMA_DEFAULT, sketch_block_default,
                                        sketch_block_select, sketch_row_carrier)
    from centroid.candidates import emit_complete_groups
    from common.collectives import device_put_process_local
    from runtime.padding import padded_mu_extent
    mesh = _one_device_mesh() if mesh is None else mesh
    Y = np.asarray(sketch, np.complex128)
    n_rows, M = Y.shape
    R = sketch_row_carrier(n_rows, mesh)
    m_pad = padded_mu_extent(M, mesh)
    Yp = np.zeros((1, R, m_pad), np.complex128)
    Yp[0, :n_rows, :M] = Y
    Yd = device_put_process_local(Yp, NamedSharding(mesh, P(None, None, CAND)))
    del Yp
    if orbit is None:
        gid, n_groups = np.arange(M, dtype=np.int32), M
    else:
        _, gid = np.unique(np.asarray(orbit), return_inverse=True)
        gid = gid.astype(np.int32)
        n_groups = int(gid.max()) + 1
    if block_orbits is None:
        block_orbits = sketch_block_default(int(np.bincount(gid).max()), R)
    gamma = GAMMA_DEFAULT if gamma is None else gamma
    piv, *_ = sketch_block_select(Yd, mesh, group_id=gid, n_groups=n_groups,
                                  point_budget=int(n_xi), n_slots=int(block_orbits),
                                  gamma=float(gamma), n_rows=int(n_rows))
    keep, *_ = emit_complete_groups(np.arange(M), gid, piv)
    return np.sort(np.asarray(keep, np.int64))


# ═══════════════════════════════════════════════════════════════════════
#  (X2)-(X3) the normal equations, ν-owned Gram rows, k'-owned factor
# ═══════════════════════════════════════════════════════════════════════

#: Every device of the ('x','y') mesh, flattened: the owner axis of the ν columns
#: (Gram rows, Z̃) and of the k' rows (the factor and ξ̃), as the ζ fit's μ owners.
_AX = ("x", "y")


def _gram_body(rows, left, lpts, ph_box_k, ph_pts_k, rstack, rpts, parent, perm, cj, ph_box_m,
               ph_pts_m, mg, order, gidx, *, conv):
    """``Z_{k'}(r, ν)`` of (X2) on a slab of grid rows, every k', this device's ν: ``(nk, n, ν)``.

    Z_{k'} = e^{−ik'·d} Σ_j D̃^L_{k'−m_j} D̃^R_j,  D̃^L_k = e^{ik·d} D^L_k,  D̃^R_j = e^{im_j·d} D^R_j
    (d = r − r_ν): a cyclic convolution over the k grid, D̃^R_j placed at m_j's grid
    index (zero elsewhere).  Right block j reads its parent's cells through a pull-back
    gather (identity for the parents themselves; a symmetry image for a star member),
    conjugated on antiunitary images.  Output in list order of k'.
    """
    rho = jnp.einsum("kro,kno->krn", left[:, rows], jnp.conj(lpts))
    rho = rho * ph_box_k[:, rows, None] * jnp.conj(ph_pts_k)[:, None, :]

    mm = jnp.arange(rstack.shape[1])[:, None]

    def block(p, pr, c_, phb, php, cpts):
        c = rstack[p, mm, pr[rows][None, :]]                           # (m_max, n): one gather
        c = jnp.where(c_, jnp.conj(c), c)
        return (c.T @ jnp.conj(cpts)) * phb[rows][:, None] * jnp.conj(php)[None, :]

    b = jax.vmap(block)(parent, perm, cj, ph_box_m, ph_pts_m, rpts)       # (n_b, n, ν)
    Bt = jnp.zeros(rho.shape, rho.dtype).at[mg].add(b)
    cv = conv(rho[order], Bt)                                          # grid order of k'
    return cv[gidx] * jnp.conj(ph_box_k[:, rows, None]) * ph_pts_k[:, None, :]


def _zt_body(rows, G, mask, rfrac, rw, *ops, conv):
    """Z̃ slab of (X3): ``Σ_r rw_r e^{−iG·r} Z(r, ν)`` on each k' sphere, ``(nk, ngk, ν)``
    (``rw`` zeroes the pad rows of the last, fixed-width slab)."""
    E = jnp.exp(-2j * jnp.pi * jnp.einsum("kgi,ri->kgr", G, rfrac))
    return (E * mask[:, :, None] * rw[None, None, :]) @ _gram_body(rows, *ops, conv=conv)


def _factor_body(C, Zt, *, rcond):
    """ξ̃ = conj(C⁺) Z̃ per local k' with C⁺ = B Bᴴ from ``isdf.cplus.factor`` (X3):
    ``C (nk, N, N)``, ``Zt (nk, ngk, N)`` -> ``(ξ̃ (nk, N, ngk), n_keep (nk,), κ (nk,),
    C^{1/2} (nk, N, N))``; the last is the factor C B = V_keep Λ^{1/2} (C B Bᴴ C = C on the
    kept range), the point Gram weight of the sources' rank truncation."""
    from isdf import cplus
    n = int(C.shape[-1])
    C = 0.5 * (C + jnp.conj(jnp.swapaxes(C, -1, -2)))
    B, fig = cplus.factor(C, rcond=rcond, rank_log=False, n_log=n, where="xi fit")
    xi = cplus.apply(jnp.conj(B), jnp.swapaxes(Zt, -1, -2))
    n_keep = jnp.sum(jnp.any(B != 0, axis=-2), axis=-1)
    kappa = fig["certify"][0] if "certify" in fig else jnp.full(C.shape[:1], jnp.nan)
    return xi, n_keep, kappa, C @ B


_PROGRAMS: dict = {}


def _programs(mesh, conv, rcond):
    """The three shard_map programs of one mesh / k-convolution / cut."""
    key = (mesh, conv, float(rcond))
    if key not in _PROGRAMS:
        from jax import shard_map
        from jax.sharding import PartitionSpec as P
        rep, nu2, nu3 = P(), P(None, _AX), P(None, _AX, None)
        nu_last = P(None, None, _AX)
        ops_specs = (rep, nu3, rep, nu2, rep, nu_last, rep, rep, rep, rep, nu2, rep, rep, rep)
        out_nu = P(None, None, _AX)
        gram = jax.jit(shard_map(functools.partial(_gram_body, conv=conv), mesh=mesh,
                                 in_specs=(rep,) + ops_specs, out_specs=out_nu,
                                 check_vma=False))
        zt = jax.jit(shard_map(functools.partial(_zt_body, conv=conv), mesh=mesh,
                               in_specs=(rep,) * 5 + ops_specs, out_specs=out_nu,
                               check_vma=False))
        kp = P(_AX, None, None)
        fac = jax.jit(shard_map(functools.partial(_factor_body, rcond=float(rcond)), mesh=mesh,
                                in_specs=(kp, kp), out_specs=(kp, P(_AX), P(_AX), kp),
                                check_vma=False))
        _PROGRAMS[key] = (gram, zt, fac)
    return _PROGRAMS[key]


def _operands(left, right, pts, kvecs, grid, mesh, n_pad, star):
    """Replicated factors and the ν-owned point operands (ν padded with zero columns)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    kv = np.asarray(kvecs, np.float64)
    kgrid, gidx, order, _ = kgrid_tables(kv)
    pts = np.asarray(pts)
    pad = int(n_pad) - len(pts)

    def put(x, spec):
        return device_put_process_local(x, NamedSharding(mesh, spec))

    def nu(x, axis):                                     # point-indexed operand, zero pads
        x = jnp.asarray(x)
        w = [(0, 0)] * x.ndim
        w[axis] = (0, pad)
        spec = [None] * x.ndim
        spec[axis] = _AX
        return put(jnp.pad(x, w), P(*spec))

    pts_j = jnp.asarray(pts)
    left = jnp.asarray(left)
    n_r = int(np.prod(grid))
    m_max = max(int(c.shape[0]) for _, c in right)
    rstack = jnp.stack([jnp.pad(jnp.asarray(c), ((0, m_max - int(c.shape[0])), (0, 0)))
                        for _, c in right])                               # (n_p, m_max, N_r)
    if star is None:                                     # every parent is its own block
        n_p = len(right)
        star = dict(parent=np.arange(n_p), perm=np.tile(np.arange(n_r), (n_p, 1)),
                    conj=np.zeros(n_p, bool),
                    m=np.stack([np.asarray(m, np.float64) for m, _ in right]))
    parent = np.asarray(star["parent"], np.int32)
    perm = np.asarray(star["perm"], np.int32)
    cj = np.asarray(star["conj"], bool)
    mvec = np.asarray(star["m"], np.float64)
    pj, cjj = jnp.asarray(parent), jnp.asarray(cj)
    rpts = rstack[pj[:, None, None], jnp.arange(m_max)[None, :, None],
                  jnp.asarray(perm[:, pts])[:, None, :]]                # (n_b, m_max, N_ξ)
    rpts = jnp.where(cjj[:, None, None], jnp.conj(rpts), rpts)
    ops = (put(left, P()), nu(left[:, pts_j], 1), put(box_phase(kv, grid), P()),
           nu(point_phase(kv, pts, grid), 1), put(rstack, P()), nu(rpts, 2), put(parent, P()),
           put(perm, P()), put(cj, P()), put(box_phase(mvec, grid), P()),
           nu(point_phase(mvec, pts, grid), 1), put(q_grid_index(mvec, kgrid), P()),
           put(order, P()), put(gidx, P()))
    return kgrid, ops


def fit_xi(left, right, pts, *, kvecs, grid, sphere_G, sphere_mask, rcond=XI_RCOND,
           slab_bytes=5e8, mesh=None, star=None):
    """(X2)–(X3) interpolating vectors of the family (P) on every k' sphere.

    The Gram rows and Z̃ are built with the ν columns owned across every device
    of ``mesh`` (each device: every k', its ν; the k-convolution is local); C and
    Z̃ then move to k' owners (one all-to-all each) for the per-k' factor and
    ξ̃ = conj(C⁺) Z̃.  The factors are replicated on every device.

    Parameters
    ----------
    left : (nk, N_r, n_l) complex — L_{kl}(r) on the box at every k of ``kvecs``.
    right : list of ``(m (3,) crystal, cells (n_j, N_r))`` — R_{jb}(r) at momentum m_j.
    pts : (N_ξ,) int — flat C-order box indices of the points.
    kvecs : (nk, 3) crystal — the full Γ-centred k list (also the k' list).
    grid : (3,) int — the box.
    sphere_G : (nk, ngkmax, 3) int — Miller rows of each k' sphere (pads arbitrary).
    sphere_mask : (nk, ngkmax) bool — live sphere slots.
    rcond : the C⁺ cut (``isdf.cplus``).
    slab_bytes : bytes of one slab of grid rows per device (``nk × n × N_ξ/P`` complex).
    mesh : ``('x','y')`` mesh (None: this process's first device).
    star : dict or None — the right blocks as images of the ``right`` parents
        (:func:`gw.complement_green.field_star`): ``parent (n_b,)``, ``m (n_b, 3)`` the
        block's exact momentum, ``perm (n_b, N_r)`` the pull-back gather (block cells
        ``c_b(r) = c_parent(r[perm])``), ``conj (n_b,)`` (antiunitary images).  With the
        whole star of every wedge row the training set is closed under the group, so
        with orbit-closed points ξ_{Sk'} is the image of ξ_{k'} (the little-group
        covariance of what the fit feeds).  None: the parents alone.

    Returns
    -------
    dict with ``xi (nk, N_ξ, ngkmax)`` complex128 (module convention, pads 0; k' rows
    owned across ``mesh``, ``P(('x','y'), None, None)``), ``pts (N_ξ,)``,
    ``n_keep (nk,)`` and ``kappa (nk,)`` (host; the C⁺ cut per k'), ``chalf (nk, N_ξ, N_ξ)``
    (C^{1/2} factor per k', same owners; the weight of the sources' rank truncation).
    """
    import time
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local, gather_to_host
    times, t0 = {}, time.perf_counter()

    def lap(name, *arrays):
        nonlocal t0
        jax.block_until_ready(arrays)
        times[name] = time.perf_counter() - t0
        t0 = time.perf_counter()

    mesh = _one_device_mesh() if mesh is None else mesh
    n_dev = int(mesh.devices.size)
    grid = tuple(int(n) for n in grid)
    pts = np.asarray(pts)
    nk = int(np.asarray(kvecs).shape[0])
    nxi = len(pts)
    n_r = int(np.prod(grid))
    nx_pad = -(-nxi // n_dev) * n_dev
    nk_pad = -(-nk // n_dev) * n_dev
    kgrid, ops = _operands(left, right, pts, kvecs, grid, mesh, nx_pad, star)
    conv = _kconv(tuple(kgrid), mesh)
    gram, zt, fac = _programs(mesh, conv, rcond)
    lap("operands", ops)
    rep = NamedSharding(mesh, P())
    slab = max(1, int(slab_bytes * n_dev // (16.0 * nk * nx_pad)))

    def fixed(idx):                       # one compiled slab width: pad with row 0
        return device_put_process_local(np.pad(idx, (0, slab - len(idx))), rep)

    C = jnp.concatenate([gram(fixed(pts[i:i + slab]), *ops)[:, :min(slab, nxi - i)]
                         for i in range(0, nxi, slab)], axis=1)        # (nk, N_ξ rows, ν)
    lap("C rows", C)
    G = device_put_process_local(np.asarray(sphere_G, np.float64), rep)
    mask = device_put_process_local(np.asarray(sphere_mask, bool), rep)
    rfrac = _grid_frac(np.arange(n_r), grid)
    Zt = None
    for i in range(0, n_r, slab):
        rows = np.arange(i, min(n_r, i + slab))
        rw = np.pad(np.ones(len(rows)), (0, slab - len(rows)))
        part = zt(fixed(rows), G, mask,
                  device_put_process_local(rfrac[np.pad(rows, (0, slab - len(rows)))], rep),
                  device_put_process_local(rw, rep), *ops)
        Zt = part if Zt is None else Zt + part
    lap("Z sphere", Zt)
    kp = NamedSharding(mesh, P(_AX, None, None))
    to_kp = jax.jit(lambda c, z: (jnp.pad(c, ((0, nk_pad - nk), (0, nx_pad - nxi), (0, 0))),
                                  jnp.pad(z, ((0, nk_pad - nk), (0, 0), (0, 0))) / math.sqrt(n_r)),
                    out_shardings=(kp, kp))
    C, Zt = to_kp(C, Zt)
    lap("to k' owners", C, Zt)
    xi, n_keep, kappa, chalf = fac(C, Zt)
    del C, Zt
    lap("factor + apply", xi)
    if nk_pad != nk or nx_pad != nxi:
        cut = jax.jit(lambda x, c: (x[:nk, :nxi], c[:nk, :nxi, :nxi]),
                      out_shardings=(kp, kp) if nk % n_dev == 0 else (rep, rep))
        xi, chalf = cut(xi, chalf)
    n_keep, kappa = (np.asarray(gather_to_host(a))[:nk] for a in (n_keep, kappa))
    n_blocks = len(right) if star is None else len(star["parent"])
    log.info(f"  [xi fit] N_xi {nxi}, {nk} k', {n_blocks} right blocks, {n_dev} devices, "
             f"kept {int(n_keep.min())}-{int(n_keep.max())}, kappa <= {np.nanmax(kappa):.2e}; "
             + ", ".join(f"{k} {v:.2f} s" for k, v in times.items()))
    return dict(xi=xi, pts=pts, n_keep=n_keep, kappa=kappa, chalf=chalf, times=times)


# ═══════════════════════════════════════════════════════════════════════
#  The ξ file: the ``zeta_q_G`` layout of ``zeta_loader``, k' on the q axis
# ═══════════════════════════════════════════════════════════════════════

def fingerprint(*arrays):
    """A short, run-stable digest of the factors a fit was trained on (for the
    restart provenance): per array its Frobenius norm and one fixed random
    projection, 8 significant digits.  Device arrays are reduced on the device."""
    out = []
    for a in arrays:
        a = jnp.asarray(a)
        w = jnp.cos(0.7 * jnp.arange(a.shape[-1], dtype=jnp.float64) + 0.3)
        proj = jnp.sum(a * w)
        out += [float(jnp.linalg.norm(a)), float(jnp.real(proj)), float(jnp.imag(proj))]
    return [float(f"{v:.8g}") for v in out]


def provenance_json(**fields):
    """The ``isdf_header/fit_provenance`` string of a ξ file (sorted-key JSON)."""
    import json
    return json.dumps(fields, sort_keys=True)


def write_xi_file(path, fit, *, mesh, wfn_path, grid, sphere_G, sphere_mask, cutoff_ry,
                  provenance):
    """Write ``fit['xi']`` as a G-flat ζ file: ``zeta_q_G (nk', N_ξ, ngkmax)``.

    The same transport and header as the charge ζ (``gw.isdf_fitting``): SlabIO
    creates the inode collectively, rank 0 copies the WFN ``mf_header`` and writes
    an ``isdf_header`` (points as the centroid rows, the k' orbital spheres as the
    per-row G lists, sentinel padded), every rank writes its own k' rows, and
    ``zeta_is_done`` + ``fit_provenance`` are stamped last.  ``zeta_loader.ZetaLoader``
    reads it back (``read_zeta_G_slab``), so the k' rows come back on any mesh.
    """
    from file_io.slab_io import SlabIO
    from file_io.mf_header import copy_mf_header
    from file_io.isdf_header import (IsdfHeader, mark_zeta_done, stamp_fit_provenance,
                                     write_isdf_header)
    from common.collectives import barrier, rank0_transaction
    from common.gvec_fft_box import pad_gvecs_to_sentinel
    grid = tuple(int(n) for n in grid)
    G = np.asarray(sphere_G, np.int64)
    m = np.asarray(sphere_mask, bool)
    ngk = m.sum(axis=1)
    if not all(m[k, :ngk[k]].all() for k in range(m.shape[0])):
        raise ValueError("write_xi_file: the sphere's live slots are not a prefix")
    gv, ngk = pad_gvecs_to_sentinel([G[k, :ngk[k]] for k in range(G.shape[0])], grid,
                                    ngkmax=int(G.shape[1]))
    pts = np.asarray(fit["pts"])
    hdr = IsdfHeader.build(
        r_mu_fft_idx=np.stack(np.unravel_index(pts, grid), -1), fft_grid=grid,
        density="scalar", vertex_mu_L=0, zeta_layout="G_flat",
        gvec_components=np.transpose(gv, (0, 2, 1)), ngk_per_q=ngk,
        zeta_cutoff_ry=float(cutoff_ry))
    with SlabIO(path, mode="w", mesh=mesh):
        pass

    def headers():
        copy_mf_header(wfn_path, path, dst_mode="a")
        write_isdf_header(path, hdr, mode="a")

    rank0_transaction(path, stage="xi_fit_headers", write=headers)
    xi = fit["xi"]
    with SlabIO(path, mode="a", mesh=mesh) as io:
        io.create_dataset("zeta_q_G", shape=tuple(int(n) for n in xi.shape),
                          dtype=np.complex128)
        io.write_slab("zeta_q_G", xi, offset=(0, 0, 0))
    barrier("xi_writes_complete")

    def done():
        mark_zeta_done(path)
        stamp_fit_provenance(path, provenance)

    rank0_transaction(path, stage="xi_fit_complete", write=done)


def read_xi_file(path, *, mesh, provenance):
    """``fit`` dict of a complete ξ file whose provenance equals ``provenance``, else None.

    Read through ``zeta_loader.ZetaLoader`` (``read_zeta_G_slab``: the k' rows at
    ``P(None, ('x','y'), None)``), then moved to k' owners as :func:`fit_xi` returns them.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from zeta_loader import ZetaLoader, probe_zeta_file
    probe = probe_zeta_file(path)
    if not (probe.readable and probe.zeta_done):
        return None
    import h5py
    with h5py.File(path, "r") as f:
        prov = f["isdf_header"].get("fit_provenance")
        prov = None if prov is None else np.asarray(prov[()]).item().decode()
    if prov != provenance:
        log.info(f"  [xi] {path}: provenance differs, refitting")
        return None
    with ZetaLoader(path, mesh=mesh) as zl:
        nk, nxi = int(zl.n_q_on_disk), int(zl.n_rmu)
        xi = zl.read_zeta_G_slab(q_offset=0, q_count=nk, mu_offset=0, mu_count=nxi, mesh=mesh)
        grid = tuple(int(n) for n in zl.fft_grid)
        rows = np.asarray(zl.r_mu_fft_idx)
    n_dev = int(mesh.devices.size)
    if nk % n_dev == 0:
        xi = jax.jit(lambda x: x, out_shardings=NamedSharding(mesh, P(_AX, None, None)))(xi)
    pts = np.ravel_multi_index(tuple(rows.T), grid)
    return dict(xi=xi[:, :nxi], pts=pts, n_keep=None, kappa=None, chalf=None)


def read_xi_points(path, grid):
    """The points of a complete ξ file as sorted flat box indices on ``grid``, or None
    (missing, incomplete, unreadable).  The header only (``zeta_loader.probe_zeta_file``)."""
    from zeta_loader import probe_zeta_file
    probe = probe_zeta_file(path)
    if not (probe.readable and probe.zeta_done) or probe.r_mu_fft_idx is None:
        return None
    rows = np.asarray(probe.r_mu_fft_idx, np.int64)
    if rows.ndim != 2 or np.any(rows >= np.asarray(grid)[None]) or np.any(rows < 0):
        return None
    return np.sort(np.ravel_multi_index(tuple(rows.T), tuple(int(n) for n in grid)))


def fit_or_read_xi(left, right, pts, *, path=None, restart=False, write=False, wfn_path=None,
                   cutoff_ry=None, family="", mesh=None, **kw):
    """:func:`fit_xi`, reading a matching ξ file instead under ``restart`` and writing
    one when ``write`` (``path`` beside ``zeta_q.h5``).  The provenance names the
    family, the points, the cut and a fingerprint of both factors."""
    import hashlib
    mesh = _one_device_mesh() if mesh is None else mesh
    prov = None
    if path is not None and (restart or write):
        prov = provenance_json(
            family=str(family), n_xi=int(len(pts)), rcond=float(kw.get("rcond", XI_RCOND)),
            pts=hashlib.sha1(np.asarray(pts, np.int64).tobytes()).hexdigest(),
            kvecs=np.round(np.asarray(kw["kvecs"], np.float64), 8).ravel().tolist(),
            left=fingerprint(left), right=fingerprint(*[c for _, c in right]),
            m=np.round(np.stack([np.asarray(m_, np.float64) for m_, _ in right]), 8).ravel().tolist(),
            star=None if kw.get("star") is None else int(len(kw["star"]["parent"])))
    if restart and path is not None:
        fit = read_xi_file(path, mesh=mesh, provenance=prov)
        if fit is not None:
            log.info(f"  [xi] {family}: read {path} (restart)")
            return fit
    fit = fit_xi(left, right, pts, mesh=mesh, **kw)
    if write and path is not None:
        write_xi_file(path, fit, mesh=mesh, wfn_path=wfn_path, grid=kw["grid"],
                      sphere_G=kw["sphere_G"], sphere_mask=kw["sphere_mask"],
                      cutoff_ry=cutoff_ry, provenance=prov)
    return fit
