"""LORRAX static W -> BerkeleyGW 4.0 ``bsemat.h5`` (TDA or extended); see docs/theory/bgw-bsemat-export.md.

The outline, in the order it runs. Once per restart (``_export_context``):

1. the restart bundle at full q (``bse_loading``): ψ at the centroids, V(q),
   W(q) and the head-less Γ tiles, all canonical centroid order;
2. BerkeleyGW's head momentum of every (k, k′) pair (``fullbz`` + ``sortbyq``,
   ties included) and the ζ column at it, unfolded from the q wedge;
3. the file-only split E3–E5 (``bse.bsemat_algebra``): one batched eigh of V per
   wedge q, the solve carried to every head key as ζ is, E3–E5 on each key's
   own V/W faces with its gates (``head_split_keys``);
4. the gauge map of ψ into the coarse WFN's coefficient gauge.

Then once per file written (``_write_output``; ``run_bsemat_exports`` writes
several from one load): the q → 0 body, ψ in the file's gauge and band order,
the optional downfold, and one k′ row of the file at a time: E7 against
W(k − k′) for all k, then the exchange row, each written from its existing band-face shards through SlabIO. Every stage is a ``common.timing`` row
(``SHARED_STAGES``, ``OUTPUT_STAGES``).

Staging: W and V stay at ``P('x','y',None)``; wavefunctions, gauge
matrices and head vectors remain on device. A row materialises C
(n_k, n²·mu/sqrt(P)), W permuted to its q order, and band-face-sharded
(n_k, n², n²) outputs. SlabIO clips only their inert band padding.
"""
from __future__ import annotations

import os
import time
from functools import lru_cache, partial

import h5py
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

import common.timing as timing
from . import bsemat_algebra as A
from .exchange_path import exchange_tile_momentum
from common.log import get_logger

log = get_logger(__name__)

EIGHT_PI = 8.0 * np.pi
#: BerkeleyGW ``nrtype.f90``: ``ncell`` (fullbz's Wigner–Seitz scan) and TOL_Small.
BGW_NCELL = 3
BGW_TOL_SMALL = 1.0e-6
#: Relative band-energy tolerance between the restart and the coarse WFN (Ry).
ENERGY_MATCH_TOL_RY = 2.0e-3


def _log(msg):
    log.info(msg)


# ---------------------------------------------------------------------------
# Cached sharded micro-programs (reused across calls and loop iterations;
# no per-call ``jax.jit(lambda ...)`` recompiles).
# ---------------------------------------------------------------------------

def _id_op(a): return a
def _pair_op(a, b): return a, b
def _dup_op(a): return a, a
def _idx0_op(a): return a[0]
def _idx_op(a, i): return a[i]
def _exp0_op(a): return a[None]
def _stack_op(*items): return jnp.stack(items)
def _take_op(a, i, axis): return jnp.take(a, i, axis=axis)
def _moveaxis_op(w, src, dst): return jnp.moveaxis(w, src, dst)
def _flatten_q_op(w): return w.reshape(w.shape[0], w.shape[1], -1)
def _concat1_op(v, c): return jnp.concatenate((v, c), axis=1)
def _conj_psi_to_x_op(a): return jnp.conj(a).transpose(0, 3, 1, 2)
def _div_eigvals_op(x, lam): return x / lam[..., None]
def _frob_sq_op(a): return jnp.sum(a * a)
def _unrotate_psi_op(a, nk, mu, ns, width, nb):
    return a.reshape(nk, mu, ns, width).transpose(0, 3, 2, 1)[:, :nb]
def _identity_gauge_op(logical, nk, width):
    i = jnp.arange(width)
    eye = ((i[:, None] == i[None, :]) & (i[:, None] < logical)).astype(jnp.complex128)
    return jnp.broadcast_to(eye, (nk, width, width))
def _pad_gram_diag_op(g, ga, nbg):
    return g + jnp.diag((jnp.arange(ga) >= nbg).astype(g.dtype))[None]
def _scale_mask_col_op(a, sqrt_omega, n_rmu):
    return jnp.where(jnp.arange(a.shape[1]) < n_rmu, a[0, :, 0] / sqrt_omega, 0)
def _scale_mask_cols_wave_op(a, sqrt_omega, n_rmu):
    mask = jnp.arange(a.shape[2])[None, :] < n_rmu
    return jnp.where(mask, a[:, 0, :, 0] / sqrt_omega, 0)
def _head_g0_rel_diff_op(z, g, sqrt_omega, n_rmu):
    return jnp.linalg.norm((z * sqrt_omega - g)[:n_rmu]) / jnp.linalg.norm(g[:n_rmu])
def _q0_update_op(w, a, d):
    return w.at[:, :, 0].set(A.add_q0_body_update(w[:, :, 0], a, d, xp=jnp))
def _q0_dipole_op(w, l, r, se, sd, q0_cart, omega):
    return A.q0_dipole_body_rows(w[:, :, 0], l, r, se, sd, q0_cart, omega, xp=jnp)
def _frob_accum_direct_op(fro_acc, h, w_, b):
    dh = jnp.sum(jnp.square(h.astype(jnp.float64)))
    dw = jnp.sum(jnp.square(w_.astype(jnp.float64)))
    db = jnp.sum(jnp.square(b.astype(jnp.float64)))
    z0 = jnp.asarray(0.0, dtype=jnp.float64)
    return fro_acc + jnp.stack([dh, dw, db, z0])
def _frob_accum_exch_op(fro_acc, x):
    return fro_acc.at[3].add(jnp.sum(jnp.square(x.astype(jnp.float64))))
def _take_q_herm_op(v_flat, i, mesh_xy):
    from common.collectives import transpose_xy
    a = jnp.take(v_flat, i, axis=2)
    return 0.5 * (a + jnp.conj(transpose_xy(a, mesh_xy)))
def _take_herm_stack_op(v_flat, iqs, mesh_xy):
    from common.collectives import transpose_xy
    t = jnp.moveaxis(jnp.take(v_flat, iqs, axis=2), 2, 0)
    return 0.5 * (t + jnp.conj(transpose_xy(t, mesh_xy)))
def _transform_head_vec_op(z, t, q, mesh_xy):
    from gw.downfold import transform_head_vector
    return transform_head_vector(z, t, q, mesh_xy)


@lru_cache(maxsize=None)
def _sjit(fn, out_shardings, static_argnames=()):
    return jax.jit(fn, static_argnames=static_argnames, out_shardings=out_shardings)


def _j(mesh_xy, spec, fn, static=()):
    return _sjit(fn, NamedSharding(mesh_xy, P(*spec)), static)


def _jpair(mesh_xy, spec_a, spec_b, fn):
    return _sjit(fn, (NamedSharding(mesh_xy, P(*spec_a)), NamedSharding(mesh_xy, P(*spec_b))))


def _psi_views(psi, mesh_xy):
    """The existing row-contraction's two centroid faces, without host staging."""
    return _jpair(mesh_xy, (None, None, None, "x"), (None, None, None, "y"), _dup_op)(psi)


def _canonical_psi(psi, mesh_xy, *, n_mu_logical, n_mu_out, rows=None):
    """Keep a wavefunction bank on its all-rank centroid carrier.

    Inputs and outputs are device arrays; only k-index metadata is host data.
    Cropping, padding and indexing happen under the explicit output layout.
    """
    if not isinstance(psi, jax.Array):
        raise TypeError("bsemat wavefunctions must remain sharded device arrays")
    if int(mesh_xy.size)>1 and psi.sharding.is_fully_replicated:
        raise ValueError("bsemat wavefunctions must arrive on their distributed centroid carrier")
    physical, carrier = int(n_mu_logical), int(n_mu_out)
    if carrier < physical or carrier % int(mesh_xy.size):
        raise ValueError("bsemat centroid carrier must contain the logical axis and tile all ranks")
    sh = NamedSharding(mesh_xy, P(None, None, None, ("x", "y")))
    indices = None if rows is None else np.asarray(rows, np.int32)

    @partial(jax.jit, out_shardings=sh)
    def place(a):
        if indices is not None:
            a = jnp.take(a, jnp.asarray(indices), axis=0)
        a = jnp.where(jnp.arange(a.shape[-1]) < physical, a, 0)
        width = min(carrier, int(a.shape[-1]))
        return jnp.pad(a[..., :width],
                       ((0, 0), (0, 0), (0, 0), (0, carrier-width)))
    return place(psi)


def _band_face(psi, mesh_xy, *, band_carrier, logical_bands):
    """(k,b,s,mu) -> (k,mu*s,b) on the existing distributed GEMM face."""
    face = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.jit, out_shardings=face)
    def pack(a):
        a = jnp.where(jnp.arange(a.shape[1])[None, :, None, None] < logical_bands, a, 0)
        a = jnp.pad(a[:, :band_carrier],
                    ((0, 0), (0, max(0, band_carrier-a.shape[1])), (0, 0), (0, 0)))
        return a.transpose(0, 3, 2, 1).reshape(a.shape[0], a.shape[-1]*a.shape[2], band_carrier)
    return pack(psi)


def _rotate_psi(psi, U, mesh_xy):
    """psi_file,m = sum_n psi_LX,n conj(U[m,n]), using the shared GEMM."""
    import distrib_la as dla
    nk, nb, ns, mu = map(int, psi.shape)
    width = int(U.shape[-1])
    a = _band_face(psi, mesh_xy, band_carrier=width, logical_bands=nb)
    u = _j(mesh_xy, (None, "x", "y"), jnp.conj)(U)
    out = dla.matmul(a, u, mesh=mesh_xy, transb="T", batched_route="auto")
    return _j(mesh_xy, (None, None, None, ("x", "y")), _unrotate_psi_op,
              ("nk", "mu", "ns", "width", "nb"))(out, nk, mu, ns, width, nb)


def _identity_gauge(nk, nb, mesh_xy):
    """Identity band gauge on a legal matrix face, including exact-zero pads."""
    from common.collectives import device_put_process_local
    width = -(-int(nb)//int(mesh_xy.size))*int(mesh_xy.size)
    logical = device_put_process_local(np.asarray(nb, np.int32), NamedSharding(mesh_xy, P()))
    return _j(mesh_xy, (None, "x", "y"), _identity_gauge_op, ("nk", "width"))(logical, int(nk), width)


def _gauge_unitaries(A_r, B, *, nbg, w0, nv, mesh_xy):
    """The export's least-squares gauge and block polar factors on device faces.

    A/B are (k,band,spin,mu), with the centroid axis distributed. The normal
    equations and the window unitary use the existing distributed matrix
    owners; only per-k residuals and singular-value summaries reach the host.
    """
    import distrib_la as dla
    from lxkit import memory
    nk, nb = int(B.shape[0]), int(B.shape[1])
    nc, p = nb-int(nv), int(mesh_xy.size)
    ga, gb = -(-int(nbg)//p)*p, -(-nb//p)*p
    a = _band_face(A_r, mesh_xy, band_carrier=ga, logical_bands=int(nbg))
    b = _band_face(B, mesh_xy, band_carrier=gb, logical_bands=nb)
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())
    mm = partial(dla.matmul, mesh=mesh_xy, batched_route="auto")
    gram, rhs = mm(a, a, transa="C"), mm(a, b, transa="C")
    # The guard-band carrier is an identity extension of the SAME normal
    # equations. Its zero RHS leaves the logical least-squares fit intact.
    gram = _j(mesh_xy, (None, "x", "y"), _pad_gram_diag_op, ("ga", "nbg"))(gram, ga, int(nbg))
    eig = dla.plan("eigh", mesh_xy, backend="auto", n=ga,
                   budget_bytes=memory.room(bucketed=False))
    lam, vectors = eig.batched(gram)
    if not bool(jnp.all(jnp.isfinite(lam) & (lam > 0))):
        raise ValueError("GATE bsemat_gauge_span: the file-band normal matrix is not positive definite")
    rx = mm(vectors, rhs, transa="C")
    rx = _j(mesh_xy, (None, "x", "y"), _div_eigvals_op)(rx, lam)
    x = mm(vectors, rx)
    predicted = mm(a, x)

    @partial(jax.jit, out_shardings=(face, rep, rep))
    def window(x, prediction, target):
        xw = jnp.pad(x[:, w0:w0+nb, :gb], ((0, 0), (0, gb-nb), (0, 0)))
        ssq = lambda z: jnp.sum(jnp.abs(z)**2, axis=(-2, -1))
        res = jnp.sqrt(ssq(prediction-target)/ssq(target))
        cross = (jnp.sqrt(ssq(xw[:, :nv, nv:nb]))
                 + jnp.sqrt(ssq(xw[:, nv:nb, :nv])))/jnp.sqrt(ssq(xw))
        return xw, res, cross
    xw, res, cross = window(x, predicted, b)
    divisor = int(np.lcm(int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])))
    block = -(-max(int(nv), nc)//divisor)*divisor
    polar = dla.plan_polar_factor(mesh_xy, n=block, backend="native", rcond=GAUGE_POLAR_RCOND,
                                  batched_route=dla.ROUTE_BATCH_RESHARD)

    @partial(jax.jit, out_shardings=face)
    def blocks(x):
        pad = lambda z: jnp.pad(z, ((0, 0), (0, block-z.shape[1]), (0, block-z.shape[2])))
        return jnp.concatenate((pad(x[:, :nv, :nv]), pad(x[:, nv:nb, nv:nb])))
    link, sv = polar.batched(blocks(xw))

    @partial(jax.jit, out_shardings=(face, rep))
    def assemble(link, sv):
        u = jnp.zeros((nk, gb, gb), jnp.complex128)
        u = u.at[:, :nv, :nv].set(link[:nk, :nv, :nv])
        u = u.at[:, nv:nb, nv:nb].set(link[nk:, :nc, :nc])
        spread = lambda s: jnp.max((jnp.max(s, axis=1)-jnp.min(s, axis=1))/jnp.max(s, axis=1))
        return u, jnp.maximum(spread(sv[:nk, :nv]), spread(sv[nk:, :nc]))
    u, spread = assemble(link, sv)
    figures = {"lsq_residual_max": float(jnp.max(res)), "sv_spread_max": float(spread),
               "cross_block_max": float(jnp.max(cross))}
    return u, figures


@lru_cache(maxsize=None)
def _head_programs(mesh_xy, *, rcond=A.RCOND):
    """The shared E3–E5 equations with device-vector and scalar outputs."""
    vec = NamedSharding(mesh_xy, P("x"))
    row = NamedSharding(mesh_xy, P("y"))
    rep = NamedSharding(mesh_xy, P())

    @partial(jax.jit, out_shardings=(vec, rep))
    def _solve(l, u, z):
        return A.head_solve(l, u, z, xp=jnp, rcond=rcond)

    @partial(jax.jit, out_shardings=(rep, row, rep, rep, rep))
    def _rows(v, w, z, a, h):
        return A.head_row_values(v, w, z, a, h, xp=jnp)

    return _solve, _rows


def _head_receipt(values, z, rank, v1):
    """Only E3–E5 scalar figures leave the devices; y remains sharded."""
    h, y, residual, headrow, s = values
    return A.HeadSplit(float(h), y, z,
        dict(solve_residual=float(residual), head_row=float(headrow),
             eps_inv_head=float(h)/float(v1), rank=int(rank), s=float(s)))




# ---------------------------------------------------------------------------
# 2. BerkeleyGW's head momentum per pair
# ---------------------------------------------------------------------------

def _bgw_length(f, bdot):
    """``DOT_PRODUCT(f, MATMUL(bdot, f))`` in BerkeleyGW's sequential order (no FMA)."""
    m = [bdot[i][0] * f[0] + bdot[i][1] * f[1] + bdot[i][2] * f[2] for i in range(3)]
    return f[0] * m[0] + f[1] * m[1] + f[2] * m[2]


def _k_range(x):
    """``Common/misc.f90`` ``k_range``: components into [−TOL_Small, 1 − TOL_Small)."""
    t = [float(v) for v in x]
    for i in range(3):
        while t[i] < -BGW_TOL_SMALL:
            t[i] += 1.0
        while t[i] >= 1.0 - BGW_TOL_SMALL:
            t[i] -= 1.0
    return t


def ws_bgw(t, bdot):
    """``fullbz(wigner_seitz=.true.)`` on one [0,1) point: the first strict minimum of
    ``|t − n|²`` over n ∈ [−ncell+1, ncell]³ in (i1, i2, i3) order, with BerkeleyGW's
    own arithmetic (it decides the zone-boundary ties)."""
    bd = [[float(bdot[i][j]) for j in range(3)] for i in range(3)]
    best, lmin = None, 1.0e10
    rng = range(-BGW_NCELL + 1, BGW_NCELL + 1)
    for i1 in rng:
        for i2 in rng:
            for i3 in rng:
                f = [t[0] - i1, t[1] - i2, t[2] - i3]
                L = _bgw_length(f, bd)
                if L < lmin:
                    lmin, best = L, f
    return np.asarray(best)


def bgw_kernel_q_list(q_wedge, mtrx, bdot):
    """BerkeleyGW's kernel q list ``qg%f``: ``fullbz`` of ``[0] + q_wedge`` over the WFN ops.

    ``q_wedge`` (nq, 3) the epsmat q points (crystal) or a stand-in wedge;
    ``mtrx`` (ntran, 3, 3) as h5py reads ``mf_header/symmetry/mtrx`` (so the
    Fortran ``mtrx(:,:,it)`` is ``mtrx[it].T``). Rotation, ``k_range``,
    first-occurrence dedupe (``TOL_Small``) and the Wigner–Seitz fold follow
    ``Common/fullbz.f90`` line by line.
    """
    r = [np.zeros(3)] + [np.asarray(q, dtype=np.float64) for q in q_wedge
                         if np.linalg.norm(q) > BGW_TOL_SMALL]
    fk = []
    for q in r:
        for it in range(len(mtrx)):
            M = np.asarray(mtrx[it], dtype=np.float64).T
            t = _k_range([M[i, 0] * q[0] + M[i, 1] * q[1] + M[i, 2] * q[2] for i in range(3)])
            if any(all(abs(t[i] - g[i]) < BGW_TOL_SMALL for i in range(3)) for g in fk):
                continue
            fk.append(t)
    return np.array([ws_bgw(t, bdot) for t in fk])


def pair_head_momenta(kpts, bdot, q_list):
    """Per BerkeleyGW pair (ik, ikp): head momentum K (crystal) and |q| (bohr⁻¹).

    ``sortbyq.f90``: fq = σ(k_ik − k_ikp), σ = −1 when ik > ikp, matched to the
    first ``q_list`` entry equal mod G; the pair's G₁ plane wave sits at σ·q.
    Returns ``K (nk, nk, 3)`` indexed [ik, ikp] and ``qlen (nk, nk)``.
    """
    nk = len(kpts)
    K = np.empty((nk, nk, 3))
    qlen = np.empty((nk, nk))
    bd = np.asarray(bdot, dtype=np.float64)
    for i in range(nk):
        for j in range(nk):
            s = 1.0 if i <= j else -1.0
            d = s * (kpts[i] - kpts[j])[None, :] - q_list
            d -= np.rint(d)
            hit = np.flatnonzero(np.einsum("qi,ij,qj->q", d, bd, d) <= 1.0e-12)
            if hit.size == 0:
                raise ValueError(f"GATE bsemat_q_list: pair ({i},{j}) has no q in the "
                                 "kernel q list; the wedge does not cover the grid.")
            f = q_list[hit[0]]
            K[i, j] = s * f
            qlen[i, j] = np.sqrt(max(float(f @ bd @ f), 0.0))
    return K, qlen


def grid_index(frac, grid):
    """Flat fft-order index of crystal points on the uniform grid (refuses off-grid)."""
    n = np.asarray(frac, dtype=np.float64) * np.asarray(grid)[None, :]
    ni = np.rint(n).astype(np.int64)
    if not np.allclose(n, ni, atol=1e-6):
        raise ValueError("GATE bsemat_k_on_grid: a WFN_co k point is off the restart grid")
    ni = np.mod(ni, grid)
    return (ni[:, 0] * grid[1] + ni[:, 1]) * grid[2] + ni[:, 2]


def finite_q_legs(kpts, grid, exciton_Q):
    """``(qflag, c_rows, v_rows)``: where the two legs of each file row live at exciton momentum Q.

    File row j is BerkeleyGW's ik, the WFN_co point k_j. Its conduction leg is
    at k_j and its valence leg at k_j − Q: BerkeleyGW's ``exciton_Q_shift`` is
    −Q (``BSE/input_kernel.f90``: valence at ``kg%f + finiteq``). The pair set
    is LORRAX's |v k, c k+Q⟩ (``bse.exciton_bands``), labelled by the electron.
    The hole is always on the restart grid: ``v_rows`` is its flat index.
    Q = 0 gives ``qflag`` 1, and Q on the grid gives 2 (``c_rows`` the flat
    index of k_j). Q off the grid gives 0: WFN_co is the restart grid shifted
    by Q, and ``c_rows`` is None (the conduction leg comes from the htransform at k_j).
    docs/theory/bgw-bsemat-export.md#finite-q.
    """
    Q = np.asarray(exciton_Q, dtype=np.float64).reshape(3)
    g = np.asarray(grid, dtype=np.float64)
    try:
        v_rows = grid_index(np.asarray(kpts, dtype=np.float64) - Q[None, :], grid)
    except ValueError:
        raise ValueError(f"GATE bsemat_finite_q_grid: a WFN_co point minus exciton_Q {Q.tolist()} is "
                         "off the restart grid; the hole leg must be on it. fix: for Q off the grid, "
                         "WFN_co is the restart grid shifted by +Q (the electron leg) and the "
                         "restart grid's own WFN is --wfnq-co.") from None
    if len(set(v_rows.tolist())) != len(v_rows):
        raise ValueError("GATE bsemat_finite_q_grid: WFN_co minus Q does not cover the restart grid once")
    if np.allclose(Q - np.rint(Q), 0.0, atol=1e-9):
        qflag = 1
    elif np.allclose(Q * g, np.rint(Q * g), atol=1e-6):
        qflag = 2
    else:
        qflag = 0
    return qflag, (None if qflag == 0 else grid_index(kpts, grid)), v_rows


def require_offgrid_zeta(restart, nk, exciton_Q, *, zeta_lattice):
    """``GATE bsemat_finite_q_offgrid``: the off-grid route (qflag 0) runs only on a full-zone ζ.

    ``zeta_lattice``: the deck's centroid lattice, ``off_box_lattice`` spelling.

    That route is implemented but not validated against ``kernel.x``
    (docs/theory/bgw-bsemat-export.md#finite-q). Its exchange is the per-Q ζ refit,
    whose reader labels an IBZ-stored ζ by the first WFN k-points, and gw_init stores
    the IBZ by default (``write_ibz_only_charge``). Until the route is certified it
    refuses unless the restart's ``zeta_q.h5`` holds every q of the grid
    (``zeta_loader.ZetaLoader.q_layout == 'full_bz'``). Returns the stored q count.
    """
    from zeta_loader import ZetaLoader
    path = os.path.join(os.path.dirname(os.path.abspath(restart)), "zeta_q.h5")
    Q = np.asarray(exciton_Q, dtype=np.float64).reshape(3).tolist()
    why = (f"exciton_Q {Q} is off the restart grid (qflag 0), a route not yet validated against "
           "kernel.x; it runs only on a full-zone zeta")
    fix = ("fix: put Q on the restart grid (every N_i Q_i an integer: qflag 2), or rerun GW with "
           "full-zone zeta storage")
    from file_io.commit_state import agreed_path_exists
    if not agreed_path_exists(path):
        raise ValueError(f"GATE bsemat_finite_q_offgrid: {why}, and {path} is absent. {fix}")
    with ZetaLoader(path, centroid_lattice=zeta_lattice) as zl:
        layout, nq = str(zl.q_layout), int(zl.n_q_on_disk)
    if layout != "full_bz" or nq != int(nk):
        raise ValueError(f"GATE bsemat_finite_q_offgrid: {why}, and {path} stores {nq} of the grid's "
                         f"{int(nk)} q (q_layout {layout!r}; gw_init writes the IBZ by default). {fix}")
    _log(f"[bsemat] qflag 0 route on a full-zone zeta ({nq} q): implemented, NOT validated against "
         "kernel.x (docs/theory/bgw-bsemat-export.md#finite-q)")
    return nq


def htransform_window(input_file, kpts, *, n_val, n_cond, n_rmu, mesh_xy, n_rmu_pad=None):
    """ψ and ε of the BSE window at explicit points, from the deck's htransform.

    Built exactly as ``bse.exciton_bands`` builds its conduction caches. The
    fit is ``fh_interp.initialize_wfns`` on the deck's band window, the BSE
    bands are returned from inside it (``bse_setup.resolve_conduction_window``),
    and ``bse_setup.compute_wfns_fi`` runs with ``q_list = kpts`` (crystal). One
    f(H) covers every band the deck loads. Returns device ``psi`` with shape
    (nk, n_val + n_cond, ns, n_rmu), bands ascending, ``enk`` with shape
    (nk, n_val + n_cond) in Ry, and the receipts. Only the conduction block is
    consumed; the valence block enters the gauge fit
    (docs/how-to/htransform-and-exciton-bands.md §7).
    """
    from gw.gw_config import linalg_resolution, read_lorrax_input, resolve_distrib_la_batched_route
    from bandstructure import fh_interp as ht
    from bandstructure.bse_setup import compute_wfns_fi, resolve_conduction_window
    from common.band_degeneracy import DEFAULT_MODE, DEGENERACY_TOL_RY
    params = read_lorrax_input(input_file)
    base = os.path.dirname(os.path.abspath(input_file))
    absp = lambda p: p if os.path.isabs(p) else os.path.join(base, p)
    params["centroids_file"] = absp(str(params["centroids_file"]))
    route = resolve_distrib_la_batched_route(params)
    wfn, sym = ht.setup_wfn_and_sym(absp(str(params["wfn_file"])), mesh_xy=mesh_xy)
    try:
        receipts = []
        wfn, sym, meta, _, basis, enk_sigma = ht.initialize_wfns(
            input_file, params, _log, mesh_xy=mesh_xy, centroid_subset_idx=None, wfn_sym=(wfn, sym),
            rank_record_fn=receipts.append, distrib_la_batched_route=route)
        nval_in = int(params["nval"])
        if n_rmu_pad is None:
            from runtime.padding import padded_mu_extent
            n_rmu_pad = int(padded_mu_extent(n_rmu,mesh_xy))
        if nval_in < int(n_val):
            raise ValueError(f"GATE bsemat_finite_q_window: the deck's nval {nval_in} < n_val {n_val}; the "
                             "htransform window must hold the BSE valence bands")
        _, b_max, _ = resolve_conduction_window(
            enk_sigma, nb_window=int(basis.ctilde.shape[1]), nval_in=nval_in, n_cond=int(n_cond),
            tol_ry=DEGENERACY_TOL_RY, mode=DEFAULT_MODE, input_file=input_file, log_fn=_log)
        bundle = compute_wfns_fi(
            ctilde=basis.ctilde, B_at_mu=basis.basis_at_nodes, enk_sigma=enk_sigma,
            kgrid_co=(int(meta.nkx), int(meta.nky), int(meta.nkz)),
            band_window_fi=(nval_in - int(n_val), b_max), mesh_xy=mesh_xy,
            q_list=np.asarray(kpts, dtype=np.float64),
            n_mu_out=int(n_rmu_pad),
            batch_size=int(params.get("wfn_fi_q_chunk", 0)),
            use_low_mem_eigh=linalg_resolution(params).layout == "distributed", log_fn=_log,
            htransform_quality_record_fn=receipts.append)
        rep = _j(mesh_xy, (), _id_op)
        psi, enk = bundle.psi_rmu_Y, np.asarray(rep(bundle.enk_full))
        if int(bundle.n_mu_logical) != int(n_rmu):
            raise ValueError(f"GATE bsemat_finite_q_basis: the htransform fitted ψ at {psi.shape[-1]} "
                             f"centroids, the restart stores μ = {n_rmu} (a downfolded bundle needs its "
                             "parent's table)")
    finally:
        wfn.close()
    return psi, enk, receipts


def exchange_tile(Q, qflag, *, data, input_file, restart, grid, n_rmu, n_rmu_pad, mesh_xy):
    """The exchange tile the file contracts (μ, ν) at ``P('x','y')``, and its receipt.

    At Q = 0 this is the head-less Γ tile: kernel.x drops G = 0 (E1d). At
    finite Q it is V at tile momentum :func:`exchange_tile_momentum` (Q) =
    wrap(+Q) with every G kept: BerkeleyGW's ``energy_loss`` exchange, whose
    plane wave e^{i(Q_s+G)·r} (``kernel_main.f90``: ``vcoularray(:, nf+1)`` at
    ``finiteq`` = Q_s = −Q) picks the density component of momentum Q − G
    (E12). The tile comes from ``bse.exchange_path.exchange_tiles``, the
    evaluator ``bse.exciton_bands`` solves with, using the same +Q. On the
    grid it is the stored tile (``ongrid``, exact); off the grid it is the
    per-Q ζ refit on the BSE window (``refit``, the arbitrary-Q route).
    """
    from .exchange_path import exchange_tiles
    if qflag == 1:
        return data["V_q0"], "head-less Gamma tile (G = 0 dropped, E1d)"
    rst = None
    if qflag == 2:
        route, refit = "ongrid", None
    else:
        from . import vq_interp
        zx = vq_interp.read_vq_payload(restart, os.path.join(os.path.dirname(restart), "zeta_q.h5"),
                                       mesh=mesh_xy, log_fn=_log, input_file=input_file,
                                       require_slab=False, require_full_bz_zeta=False,
                                       include_interactions=False)
        rst = vq_interp.refit_prepare(input_file, mesh_xy, zx, log_fn=_log, policy=zx.get("policy"),
                                      keep_idx=None, window_mode="bse")
        route, refit = "refit", (rst["zx_fit"], rst)
    q_tile = exchange_tile_momentum(Q)
    V_stack, _, _, _ = exchange_tiles(
        q_tile.reshape(1, 3), route=route, mesh_xy=mesh_xy,
        V_q0=data["V_q0"], V_ongrid=data.get("V_q_full"), kgrid_vq=np.asarray(grid),
        n_rmu=n_rmu, n_rmu_pad=n_rmu_pad, refit=refit, log_fn=_log)
    if mesh_xy is None:
        V = V_stack[0]
    elif "_j" in globals():
        V = _j(mesh_xy, ("x", "y"), _idx0_op)(V_stack)
    else:
        def _take0(a):
            return a[0]
        V = jax.jit(_take0, out_shardings=NamedSharding(mesh_xy, P("x", "y")))(V_stack)
    if rst is not None:
        from . import vq_interp
        vq_interp.close_refit_state(rst)
    return V, (f"stored tile V[wrap(+Q) = {np.round(q_tile, 9).tolist()}], every G (energy_loss)"
               if qflag == 2 else
               f"per-Q zeta refit on the BSE window at wrap(+Q) = {np.round(q_tile, 9).tolist()}, "
               "every G (energy_loss)")


# ---------------------------------------------------------------------------
# 2b. ζ columns at the head momenta, unfolded from the wedge
# ---------------------------------------------------------------------------

def _head_parents(keys, *, tables, sym, grid, n_rmu_pad):
    """Parent ``(wedge q, ζ slot)`` of every head key, from SymMaps' star rows (host).

    A key ``(iq, G)`` sits at ``q + G = S(q_p + G_p)`` with ``S`` its star row,
    so ``G_p = S⁻¹(q + G) − q_p``. Returns the padded tables, the full and
    wedge q (BerkeleyGW-wrapped crystal) and ``need[kk] = (p, G_p)``.
    """
    from symmetry_maps import bgw_integer_q_to_fractional
    tp = tables.padded(int(n_rmu_pad))
    g3 = np.asarray(grid, dtype=np.int64).reshape(3)
    q_full = bgw_integer_q_to_fractional(np.asarray(sym.kvecs_asints, np.int64), g3)
    q_parent = np.asarray(tp.q_irr_frac, dtype=np.float64)
    if not np.allclose(q_parent, bgw_integer_q_to_fractional(
            np.asarray(sym.q_irr_kgrid_int, np.int64), g3), rtol=0.0, atol=1e-12):
        raise ValueError("GATE bsemat_head_parent: the restart's q wedge is not SymMaps' q-IBZ")
    idx = np.asarray(sym.irr_idx_q, dtype=np.int64)
    rows = np.asarray(tp.sym_idx_q, dtype=np.int64)
    S_all = np.asarray(sym.sym_mats_k, dtype=np.int64)
    if idx.shape != (q_full.shape[0],) or rows.shape != idx.shape or np.any(rows >= S_all.shape[0]):
        raise ValueError("GATE bsemat_head_parent: SymMaps star rows do not cover the full q grid")
    need = []
    for iq, G in keys:
        S = np.asarray(S_all[int(rows[iq])], dtype=np.float64)
        Gp_f = np.linalg.solve(S, q_full[iq] + np.asarray(G, float)) - q_parent[int(idx[iq])]
        Gp = np.rint(Gp_f).astype(np.int64)
        if not np.allclose(Gp_f, Gp, atol=1e-8):
            raise ValueError(f"GATE bsemat_head_parent: key {(iq, tuple(G))} has parent G {Gp_f}")
        need.append((int(idx[iq]), tuple(int(v) for v in Gp)))
    return tp, q_full, q_parent, idx, need


def _parent_columns(need, *, zeta_path, zeta_lattice=None, n_qi, n_rmu, n_rmu_pad, mesh_xy):
    """``ζ_{q_p}(μ, G_p)/√Ω`` at every distinct parent slot of ``need`` (device, mu_pad each), and Omega.

    ``zeta_lattice``: the lattice of the deck's centroid rows in the
    ``file_io.isdf_header.off_box_lattice`` spelling (``None`` for box cells); a
    ζ fitted on other rows is refused by the loader.  Resolves all requested
    G-slots per wedge q once and batches disjoint ascending-p reads into one
    collective ``SlabIO.read_slabs`` wave per tie layer.
    """
    from zeta_loader import ZetaLoader
    cols = {}
    scale_col = _j(mesh_xy, (("x", "y"),), _scale_mask_col_op, ("n_rmu",))
    scale_wave = _j(mesh_xy, (None, ("x", "y")), _scale_mask_cols_wave_op, ("n_rmu",))
    pick_row = _j(mesh_xy, (("x", "y"),), _idx_op)
    by_p: dict[int, list[tuple[int, int, int]]] = {}
    for p, g in sorted(set(need)):
        by_p.setdefault(int(p), []).append(g)
    with ZetaLoader(zeta_path, mesh=mesh_xy, centroid_lattice=zeta_lattice) as zl:
        omega = float(zl.cell_volume)
        sqrt_omega = float(np.sqrt(omega))
        if zl.zeta_layout != "G_flat":
            raise ValueError("bsemat head columns require the canonical G-flat zeta layout")
        gcomp = np.asarray(zl.gvec_components, dtype=np.int64)
        ngk = np.asarray(zl.ngk_per_q, dtype=np.int64)
        if gcomp.shape[0] != n_qi:
            raise ValueError(f"GATE bsemat_zeta_wedge: {zeta_path} holds {gcomp.shape[0]} q, "
                             f"the W0 wedge {n_qi}")
        # Resolve G-slot indices once per wedge q without rebuilding a full
        # Python tuple dict on every (p, g) request.
        resolved_by_p: dict[int, list[tuple[tuple[int, int, int], int]]] = {}
        for p, g_list in by_p.items():
            n_g = int(ngk[p])
            gp = gcomp[p, :, :n_g]
            if len(g_list) <= 8:
                slots_p = []
                for g in g_list:
                    hits = np.flatnonzero(
                        (gp[0] == g[0]) & (gp[1] == g[1]) & (gp[2] == g[2]))
                    if hits.size == 0:
                        raise ValueError(
                            f"GATE bsemat_head_in_sphere: wedge q {p} slot {g} "
                            "is outside the stored ζ sphere; fix: raise the ζ cutoff.")
                    slots_p.append((g, int(hits[-1])))
            else:
                lut = {tuple(v): i for i, v in enumerate(gp.T)}
                slots_p = []
                for g in g_list:
                    if g not in lut:
                        raise ValueError(
                            f"GATE bsemat_head_in_sphere: wedge q {p} slot {g} "
                            "is outside the stored ζ sphere; fix: raise the ζ cutoff.")
                    slots_p.append((g, int(lut[g])))
            resolved_by_p[p] = slots_p

        # Pack into strictly ascending-p waves (pairwise disjoint & file-ordered)
        # so each wave reads all distinct wedge-q columns in one collective call.
        n_waves = max((len(v) for v in resolved_by_p.values()), default=0)
        sorted_ps = sorted(resolved_by_p)
        n_mu_disk = int(getattr(zl, "n_rmu_disk", n_rmu))
        valid_mu = min(int(n_mu_disk), int(n_rmu_pad))
        can_union = hasattr(zl.slab_io, "read_slabs")
        for w in range(n_waves):
            wave = [
                (p, resolved_by_p[p][w][0], resolved_by_p[p][w][1])
                for p in sorted_ps if w < len(resolved_by_p[p])
            ]
            if len(wave) > 1 and can_union:
                offsets = np.asarray(
                    [(p, 0, ig) for p, _, ig in wave], dtype=np.int64)
                valid_shapes = np.broadcast_to(
                    np.asarray([1, valid_mu, 1], dtype=np.int64),
                    (len(wave), 3)).copy()
                raw = zl.slab_io.read_slabs(
                    "zeta_q_G",
                    shape=(1, int(n_rmu_pad), 1),
                    offsets=offsets,
                    valid_shapes=valid_shapes,
                    partition_spec=P(None, ("x", "y"), None),
                    window_axis=0,
                    dtype=np.complex128,
                    mesh=mesh_xy,
                )
                scaled = scale_wave(raw, sqrt_omega, int(n_rmu))
                for idx, (p, g, _) in enumerate(wave):
                    cols[(p, g)] = pick_row(scaled, idx)
            else:
                for p, g, ig in wave:
                    c = zl.slab_io.read_slab(
                        "zeta_q_G", shape=(1, int(n_rmu_pad), 1),
                        dtype=np.complex128, offset=(p, 0, ig), mesh=mesh_xy,
                        partition_spec=P(None, ("x", "y"), None))
                    cols[(p, g)] = scale_col(c, sqrt_omega, int(n_rmu))
    return cols, omega


def _unfold_to_keys(cols, need, keys, *, tp, sym, grid, n_qi, n_rmu_pad, mesh_xy):
    """Carry parent vectors to their keys by ``symmetry_maps.unfold_isdf_one_leg`` (device, (n_keys, mu_pad)).

    ``cols[(p, G_p)]`` is a ζ-like parent column: it moves as ``ζ_q(·, G_p)``
    does (centroid permutation, L and τ phases, conjugation on antiunitary
    rows). Keys of one wedge q that need different parent slots (zone-boundary
    ties) go through separate unfold layers; a parent with no key carries zeros.
    """
    from symmetry_maps import unfold_isdf_one_leg
    per_p = {p: sorted({g for (pp, g) in need if pp == p}) for p in range(n_qi)}
    n_layer = max(len(v) for v in per_p.values() if v) if need else 0
    out = [None]*len(keys)
    vec = NamedSharding(mesh_xy, P(('x','y')))
    zero = jnp.zeros((int(n_rmu_pad),), jnp.complex128, device=vec)
    stack_col = _j(mesh_xy, (None, "x"), _stack_op)
    pick = _j(mesh_xy, (("x", "y"),), _idx_op)
    for j in range(n_layer):
        src = np.zeros((n_qi,3),np.int64)
        columns = []
        for p in range(n_qi):
            gl = per_p[p]
            if gl:
                src[p] = gl[min(j,len(gl)-1)]
                columns.append(cols[(p,tuple(int(v) for v in src[p]))])
            else:
                columns.append(zero)
        col = stack_col(*columns)
        u = unfold_isdf_one_leg(col,
            source_gvec_components=src.astype(np.int32),sym=sym,sym_idx=tp.sym_idx_q,
            sym_perm=tp.sym_perm,L_table=tp.L_table,q_irr_frac=tp.q_irr_frac,
            kgrid=tuple(int(g) for g in grid),mesh_xy=mesh_xy,component_action='scalar')
        for kk,(p,g) in enumerate(need):
            if src[p].tolist()==list(g):
                out[kk]=pick(u,keys[kk][0])
    if any(a is None for a in out):
        raise ValueError('bsemat head unfold did not fill every requested key')
    out = _j(mesh_xy, (None, ("x", "y")), _stack_op)(*out)
    return out


def head_columns(keys, *, zeta_path, zeta_lattice=None, tables, sym, grid, n_rmu, n_rmu_pad,
                 mesh_xy, return_parent_cols: bool = False):
    """ζ_q(μ, G)/√Ω at each requested ``(iq, G)`` of the full grid (device, (n_keys, mu_pad)).

    Each key's parent column is ``G_p = S⁻¹(q + G) − q_p`` at its wedge q_p, read
    from ``zeta_q.h5`` (centroid rows on ``zeta_lattice``, :func:`_parent_columns`)
    and carried to q by ``symmetry_maps.unfold_isdf_one_leg``
    (preselected carrier). Keys of one wedge q that need different parent
    slots (zone-boundary ties) go through separate unfold layers.
    """
    from ffi import _services
    _services.ensure_on_path()
    tp, q_full, q_parent, _, need = _head_parents(keys, tables=tables, sym=sym, grid=grid,
                                                  n_rmu_pad=n_rmu_pad)
    cols, omega = _parent_columns(need, zeta_path=zeta_path, zeta_lattice=zeta_lattice,
                                  n_qi=q_parent.shape[0], n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
                                  mesh_xy=mesh_xy)
    out = _unfold_to_keys(cols, need, keys, tp=tp, sym=sym, grid=grid, n_qi=q_parent.shape[0],
                          n_rmu_pad=n_rmu_pad, mesh_xy=mesh_xy)
    if return_parent_cols:
        return out, q_full, omega, cols
    return out, q_full, omega


# ---------------------------------------------------------------------------
# 3. the split per key from one eigendecomposition per wedge q
# ---------------------------------------------------------------------------

def _self_images(parents, *, q_parent, idx, tp, sym, grid):
    """Full-grid index of each wedge q in ``parents`` where its star row is the identity (host).

    There the centroid action is trivial (S = 1, τ = 0, unitary, identity
    permutation, L = 0), so the bundle's full-q V and W tiles ARE the parent
    tiles that every star member's tiles, and the one-leg ζ unfold, are built from.
    """
    S_all = np.asarray(sym.sym_mats_k, dtype=np.int64)
    n_sp = int(np.asarray(sym.sym_matrices).shape[0])
    tau = np.asarray(sym.translations, dtype=np.float64)
    rows = np.asarray(tp.sym_idx_q, dtype=np.int64)
    perm, L = np.asarray(tp.sym_perm), np.asarray(tp.L_table)
    out = {}
    for p in parents:
        iq = int(grid_index(q_parent[p][None], grid)[0])
        r = int(rows[iq])
        if not (int(idx[iq]) == p and r < n_sp and np.array_equal(S_all[r], np.eye(3, dtype=np.int64))
                and not np.any(np.abs(tau[r]) > 1e-12)
                and np.array_equal(perm[r], np.arange(perm.shape[1])) and not np.any(L[r])):
            raise ValueError(f"GATE bsemat_head_parent_self: wedge q {p} (full q {iq}) is reached by "
                             f"star row {r}, not the identity; the split's one solve per wedge q needs "
                             "the parent's own tile. fix: regenerate the restart's q-star tables "
                             "(symmetry_maps.write_tables) so each IBZ point is its own identity image.")
        out[p] = iq
    return out


def head_split_keys(keys, z_keys, V_flat, W_flat, *, zeta_path, zeta_lattice=None, tables, sym, grid,
                    n_rmu, n_rmu_pad, v_head_q, q_frac, head_K, bvec, rcond, mesh_xy,
                    parent_cols=None):
    """E3–E5 at every head key from ONE eigendecomposition per wedge q (docs/theory/bgw-bsemat-export.md#split-ibz).

    A star member S q of wedge q_p carries the parent tiles by the centroid action
    (``unfold_isdf_operator``: V_Sq = M V_q M†, conjugated on antiunitary rows) and
    its head column by the one-leg action (``unfold_isdf_one_leg``, the same
    permutation and phases). So V_Sq⁺ = M V_q⁺ M† and conj(a) = conj(V⁺ z*)
    moves exactly as z does: conj(a_Sq) = unfold(conj(a_q)) at the key's own
    parent slot G_p, time reversal and zone-boundary ties included. Here:

    1. one batched ``distrib_la`` eigh over the wedge tiles that some key needs
       (the bundle's tiles at the wedge points' identity images);
    2. one E3 solve per parent slot (p, G_p), with the parent's gates;
    3. conj(a) carried to every key through head_columns' unfold layers;
    4. per key, E3's residual, E4, E5 on the key's OWN V and W tiles (O(μ²)):
       ``check_split`` as before, and s against the parent's
       (``check_rotation``) certifies the rotation where it is consumed.

    ``V_flat``/``W_flat`` (μ, ν, n_q) at ``P('x','y',None)``; ``z_keys`` (n_keys, μ_pad)
    device from :func:`head_columns`; ``v_head_q`` (n_q,) v(q + G₁); ``q_frac`` (n_q, 3) the
    bundle's full q (crystal), ``head_K`` (n_q, 3) V's head momentum per q and
    ``bvec`` (3, 3) for the shortest-q+G gate. Returns ``W11 (n_keys,)``,
    ``y_keys (n_keys, μ_pad)`` device, the per-key figures and a stage summary
    (eigh faces, parent slots, keys, wall).
    """
    import distrib_la as dla
    from ffi import _services
    _services.ensure_on_path()

    t0 = time.time()
    tp, _, q_parent, idx, need = _head_parents(keys, tables=tables, sym=sym, grid=grid,
                                               n_rmu_pad=n_rmu_pad)
    n_qi = q_parent.shape[0]
    slots = sorted({need[kk] for kk, (iq, _) in enumerate(keys) if iq != 0})
    parents = sorted({p for p, _ in slots})
    self_iq = _self_images(parents, q_parent=q_parent, idx=idx, tp=tp, sym=sym, grid=grid)
    if parent_cols is not None and all(slot in parent_cols for slot in slots):
        cols = parent_cols
    else:
        cols, _ = _parent_columns(slots, zeta_path=zeta_path, zeta_lattice=zeta_lattice,
                                  n_qi=n_qi, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad,
                                  mesh_xy=mesh_xy)

    from common.collectives import device_put_process_local
    rs = NamedSharding(mesh_xy, P())
    vec_sh = NamedSharding(mesh_xy, P(("x", "y")))
    tile = partial(_j(mesh_xy, ("x", "y"), _take_op, ("axis",)), axis=2)
    tile_herm = partial(_j(mesh_xy, ("x", "y"), _take_q_herm_op, ("mesh_xy",)), mesh_xy=mesh_xy)
    solve, rows = _head_programs(mesh_xy, rcond=rcond)
    conjugate = _j(mesh_xy, (("x", "y"),), jnp.conj)

    # 1. one eigendecomposition per wedge q, as one batched call
    plan = dla.plan("eigh", mesh_xy, backend="distributed" if jax.process_count() > 1 else "native",
                    n=n_rmu_pad)
    iqs = np.asarray([self_iq[p] for p in parents], dtype=np.int32)
    t_e, lam_all, U_all = time.time(), None, None
    if parents:                                       # a Γ-only grid has no split to make
        stack = _j(mesh_xy, (None, "x", "y"), _take_herm_stack_op, ("mesh_xy",))(
            V_flat, device_put_process_local(iqs, rs), mesh_xy=mesh_xy)
        lam_all, U_all = plan.batched(stack)
        del stack
    t_eigh = time.time() - t_e
    pick = _j(mesh_xy, ("x", "y"), _idx_op)

    # 2. one solve per parent slot, with the parent's own gates
    abar, s_par, rank_par, par_fig = {}, {}, {}, {}
    for p in parents:
        i = parents.index(p)
        U_p = pick(U_all, i)
        V_p = tile_herm(V_flat, self_iq[p])
        W_p = tile(W_flat, self_iq[p])
        for (pp, g) in slots:
            if pp != p:
                continue
            zr = cols[(p,g)]
            # The caller's existing cut is shared by every parent/key solve.
            a, rank = solve(lam_all[i],U_p,zr)
            v1 = float(v_head_q[self_iq[p]])
            sp = _head_receipt(rows(V_p,W_p,zr,a,v1),zr,rank,v1)
            A.check_split(sp, where=f"wedge q {p} slot {g}")
            abar[(p,g)] = conjugate(a)
            s_par[(p, g)], rank_par[(p, g)] = sp.figures["s"], sp.figures["rank"]
            par_fig[(p, g)] = sp.figures
    del U_all
    zero_vec = None
    for (p, g) in set(need) - set(slots):
        if zero_vec is None:
            zero_vec = jnp.zeros((int(n_rmu_pad),), jnp.complex128, device=vec_sh)
        abar[(p, g)] = zero_vec  # q=0: no split

    # 3. a at every key, carried exactly as z
    a_keys = _j(mesh_xy, (None, ("x", "y")), jnp.conj)(_unfold_to_keys(
        abar, need, keys, tp=tp, sym=sym, grid=grid, n_qi=n_qi,
        n_rmu_pad=n_rmu_pad, mesh_xy=mesh_xy))

    # 4. E3 residual, E4, E5 on each key's own tiles
    W11 = np.zeros(len(keys))
    y_keys = []
    figs = []
    for kk, (iq, G) in enumerate(keys):
        if iq == 0:
            figs.append({"iq": 0, "G": G, "q0": True})
            y_keys.append(abar[need[kk]])
            continue
        Kc = (q_frac[iq] + np.asarray(G)) @ bvec
        if abs(np.linalg.norm(Kc) - np.linalg.norm(head_K[iq] @ bvec)) > 1e-8 * np.linalg.norm(Kc):
            raise ValueError(f"GATE bsemat_head_length: key {(iq, G)} is not a shortest q+G")
        par = need[kk]
        v1 = float(v_head_q[iq])
        sp = _head_receipt(rows(tile_herm(V_flat, iq), tile(W_flat, iq), z_keys[kk], a_keys[kk], v1),
                           z_keys[kk], rank_par[par], v1)
        A.check_split(sp, where=f"q {iq} G {G}")
        rel = A.check_rotation(sp, s_par[par], where=f"q {iq} G {G} (wedge q {par[0]} slot {par[1]})")
        W11[kk] = sp.W11
        y_keys.append(sp.y)
        figs.append({"iq": int(iq), "G": G, "qlen": float(np.linalg.norm(Kc)),
                     "v1": float(v_head_q[iq]), **sp.figures,
                     "parent": [int(par[0]), list(par[1])], "s_parent_rel": rel})
    stats = {"eigh_faces": len(parents), "eigh_extent": int(n_rmu_pad), "parent_slots": len(slots),
             "keys_split": sum(1 for iq, _ in keys if iq != 0), "wall_eigh_s": t_eigh,
             "wall_s": time.time() - t0,
             "parent_solve_residual_max": max((f["solve_residual"] for f in par_fig.values()), default=0.0)}
    _log(f"[bsemat] split: {stats['eigh_faces']} wedge-q eigh (one batched call, {t_eigh:.2f} s) "
         f"for {stats['parent_slots']} parent slots -> {stats['keys_split']} keys; "
         f"max |s/s_parent - 1| {max((f.get('s_parent_rel', 0.0) for f in figs), default=0.0):.1e}; "
         f"{stats['wall_s']:.2f} s")
    y_keys = _j(mesh_xy, (None, ("x", "y")), _stack_op)(*y_keys)
    return W11, y_keys, figs, stats


# ---------------------------------------------------------------------------
# 4. gauge map into the coarse WFN's coefficient gauge
# ---------------------------------------------------------------------------

#: Relative singular-value cut of the block polar factor (the parallel-transport links' value).
GAUGE_POLAR_RCOND = 1.0e-10


def gauge_map(psi, *, wfn_co, k_rows, bands_abs, centroid_rows, centroid_lattice, fft_grid, nv,
              enk_win, mesh_xy, guard=8):
    """Window unitaries ``U[k] (nb, nb)`` with ψ_LX ≈ ψ_file U, valence and conduction blocks.

    ``psi`` (nk_L, nb, ns, μ) device, LORRAX ψ at the centroids (canonical order,
    bands ascending); ``k_rows[j]`` the LORRAX k of WFN row j; ``bands_abs``
    the absolute 0-based file bands of ψ's band axis; ``enk_win`` (nk_L, nb) Ry
    the restart's energies of those bands (gated against the file's).
    ``centroid_rows`` (μ, 3) integer rows on ``centroid_lattice`` (M1, M2, M3),
    the FFT grid for box cells (``file_io.centroids.read_centroid_table``). The
    file states over the window plus ``guard`` bands each side are evaluated at
    the centroids ``u_μ = rows / lattice``, ψ_LX is fitted by least squares (the
    centroids are not a quadrature, dipfix), and each block's polar factor is
    kept. Returns ``(U (nk_wfn, nb_pad, nb_pad) device face, figures)``.

    Device route, all existing LORRAX paths: ``WfnLoader.load(k='ibz')`` reads the
    file's own rows (no unfold; the collective read at P > 1) and GW's centroid
    face kernel (``common.psi_G_store.load_parent_psi_G``, faces only) evaluates
    ``ψ_file,b(u_μ) = Σ_G c_b(G) e^{2πi(G+k)·u_μ}`` on the box or off it (the
    loader's own k table; the kernel's 1/√N_r is undone, so A is the
    forward-normalised sample). The normal equations ``(A*Aᵀ) X = A*Bᵀ`` are formed
    with μ over the whole mesh and solved batched over k; the block polar factors
    go through ``distrib_la.plan_polar_factor(...).batched`` on the batch-reshard
    route, as the parallel-transport links do. ``mesh_xy`` is the run's mesh.
    """
    from types import SimpleNamespace
    from file_io.commit_state import open_h5_settled
    import distrib_la as dla
    from wfn_loader import WfnLoader
    from common.gvec_fft_box import build_sphere_box_index
    from common.psi_G_store import load_parent_psi_G
    from runtime.padding import padded_axis
    t0 = time.time()
    grid = tuple(int(n) for n in fft_grid)
    rows = np.asarray(centroid_rows, dtype=np.int64)
    nb, ns, n_mu = int(psi.shape[1]), int(psi.shape[2]), int(rows.shape[0])
    nc = nb - nv
    k_rows = np.asarray(k_rows, dtype=np.int64)
    with open_h5_settled(wfn_co, "r") as w:
        el = np.asarray(w["mf_header/kpoints/el"][()], dtype=np.float64)
    el = el.reshape(-1, el.shape[-2], el.shape[-1])[0]                 # (nk_wfn, mnband) Ry, spin 1
    nk_w, nb_file = el.shape
    b_lo, b_hi = max(0, int(bands_abs[0]) - guard), min(nb_file, int(bands_abs[-1]) + 1 + guard)
    nbg, w0 = b_hi - b_lo, int(bands_abs[0]) - b_lo
    de = np.max(np.abs(el[:, int(bands_abs[0]):int(bands_abs[-1]) + 1] - enk_win[k_rows]), axis=1)
    if np.any(de > 5.0e-2):
        j = int(np.flatnonzero(de > 5.0e-2)[0])
        raise ValueError(f"GATE bsemat_band_offset: WFN_co row {j} window energies differ "
                         f"from the restart's by {de[j]:.3e} Ry; want the same bands.")

    mu_w = int(padded_axis(n_mu, mesh_xy, name="bsemat gauge centroid axis").carrier)
    # ψ_file(u_μ): (nk_wfn, nbg, ns, μ) on GW's centroid face.
    with WfnLoader(wfn_co, mesh=mesh_xy) as loader:
        if int(loader.nspinor) != ns or int(loader.nkpts) != nk_w:
            raise ValueError(f"GATE bsemat_gauge_layout: WFN_co has nspinor {int(loader.nspinor)}, "
                             f"{int(loader.nkpts)} k; ψ_LX has {ns}, the file's energies {nk_w}.")
        ngk = loader.ngk_valid(k="ibz")
        g_index = build_sphere_box_index(loader.gvecs(k="ibz"), grid, int(loader.ngkmax),
                                         ngk_valid=ngk)
        for j in range(nk_w):
            if np.unique(g_index[j, :ngk[j]]).size != int(ngk[j]):
                raise ValueError(f"GATE bsemat_gauge_box_alias: WFN_co row {j}'s G sphere aliases "
                                 f"on the FFT grid {grid}; the centroid grid must hold the sphere.")
        meta = SimpleNamespace(fft_grid=grid, nspinor=ns, nk_tot=nk_w, b_id_4_user=b_hi)
        A_r = load_parent_psi_G(
            wfn=loader, mesh_xy=mesh_xy, meta=meta, band_range=(b_lo, b_hi), band_chunk=nbg,
            centroid_indices=rows, centroid_lattice=centroid_lattice, placement="none",
            k_domain="ibz", print_fn=log.debug).faces[0]

    # The face onto all-rank centroids, at the forward normalisation, then the
    # fit of the requested logical band window.
    A_r = _canonical_psi(A_r * np.sqrt(float(np.prod(grid))), mesh_xy,
                         n_mu_logical=n_mu, n_mu_out=mu_w)
    B = _canonical_psi(psi, mesh_xy, n_mu_logical=n_mu, n_mu_out=mu_w, rows=k_rows)
    U, fig = _gauge_unitaries(A_r, B, nbg=nbg, w0=w0, nv=nv, mesh_xy=mesh_xy)
    fig.update(energy_mismatch_max_ry=float(np.max(de)), wall_s=round(time.time()-t0, 3))
    return U, fig


# ---------------------------------------------------------------------------
# 5. one k′ row: E7 and the exchange row
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("omega", "mesh_xy"))
def _direct_row(psiL_X, psiL_Y, psiR_X, psiR_Y, W_flat, iq_pair, key_pair, z_keys, y_keys,
                W11_keys, lam_pair, kp, *, omega, mesh_xy):
    """BerkeleyGW (head, wing, body) of row k′ = kp for all k, (nk, n2′, n2, n1′, n1) each.

    ``psiL`` the n1 (valence-role) leg, ``psiR`` the n2 leg, each (nk, n, ns, μ)
    at μ on 'x' (``_X``) and on 'y' (``_Y``); ``W_flat`` (μ, ν, nq) at
    ``P('x','y',None)``; ``iq_pair``/``key_pair``/``lam_pair`` (nk, nk) the q
    index, head-column key and |q| of each (k, k′); ``z_keys``/``y_keys``
    (n_keys, μ) and ``W11_keys`` (n_keys,) the split per key (replicated).
    """
    iq_row, kidx, lam_row = iq_pair[:, kp], key_pair[:, kp], lam_pair[:, kp]
    z_row, y_row, W11_row = z_keys[kidx], y_keys[kidx], W11_keys[kidx]
    # Split the first orbital band before forming pairs. Both partners use
    # the existing mu-Y face; this is a local X-band selection, not a full
    # pair tensor followed by a generic reshard.
    pair = NamedSharding(mesh_xy,P(None,'x',None,'y'))
    pr = jax.lax.with_sharding_constraint(psiR_Y,pair)
    pl = jax.lax.with_sharding_constraint(psiL_Y,pair)
    Ccc = jax.lax.with_sharding_constraint(A.pair_amplitudes(
        pr,jnp.broadcast_to(psiR_Y[kp],psiR_Y.shape),xp=jnp),pair)
    Cvv = jax.lax.with_sharding_constraint(A.pair_amplitudes(
        pl,jnp.broadcast_to(psiL_Y[kp],psiL_Y.shape),xp=jnp),pair)
    Wq = jnp.moveaxis(jnp.take(W_flat, iq_row, axis=2), 2, 0)
    Wq = jax.lax.with_sharding_constraint(Wq,NamedSharding(mesh_xy,P(None,'x','y')))
    from distrib_la import matmul
    product = partial(matmul,mesh=mesh_xy,batched_route='auto')
    head, wing, body = A.direct_parts(Ccc, Cvv, Wq, z_row, y_row, W11_row,
                                      omega=omega, lam_q=lam_row, xp=jnp, matmul=product)
    order = lambda a: jnp.transpose(a, (0, 2, 1, 4, 3))
    return order(head), order(wing), order(body)


def _downfold_stage(*, mu_small, rcond, restart, psi_win, psi_1, psi_2, n_rmu, W_flat, V_flat,
                    z_keys, y_keys, W11, keys, v_head_q, Vbar, grid, mesh_xy):
    """The downfold (``gw.downfold``; docs/downfold.md) as the writer's first kernel stage.

    The window is the file's own band set (``psi_win``: the n_v + n_c bands, bundle k
    order); the pair-density Gram, the orbit-closed CUR selection and the transfer
    T_q = S_SS⁺ S_SL are the driver's functions, unmodified. Every linear object of the
    kernel then rides T: W_S = T W T†, V̄_Γ,S = T₀ V̄_Γ T₀†, and the split's vectors
    z_S = T̄ z, y_S = T̄ y (Z_S = Z T†, so the plane-wave head W₁₁ is unchanged and the
    child's head, wing and body are the parent's carried by T; docs/theory/bgw-bsemat-export.md
    #downfold). ψ at the kept centroids is the column slice. The child split
    (a = V_S⁺ z_S*) runs as a gated diagnostic: its residual is exact by construction,
    its W₁₁ equals the parent's only where head_row_S = 1.
    """
    from gw.downfold import (BandWindow, pair_density_gram, select_cur_centroids,
                             slice_psi_to_centroids, build_transfer, congruence, epsilon_w,
                             record_kept_rank, transform_head_vector)
    from file_io.restart_bundle import read_interaction_orbits
    from runtime.padding import padded_mu_extent
    from common.collectives import device_put_process_local

    t0 = time.time()
    nw = int(psi_win.shape[1])
    window = BandWindow(left=(0, nw), right=(0, nw))
    kg = tuple(int(g) for g in grid)
    conj_psi_to_x = _j(mesh_xy, (None, "x", None, None), _conj_psi_to_x_op)
    index0_face = _j(mesh_xy, ("x", "y"), _idx0_op)
    psi0X, psiY = _psi_views(psi_win, mesh_xy)
    psiX = conj_psi_to_x(psi0X)
    S_LL = pair_density_gram(psiX, psiY, window, kgrid=kg, mesh_xy=mesh_xy)
    S_q0 = index0_face(S_LL)
    tables = read_interaction_orbits(restart, n_rmu, _log)
    keep_idx, sel = select_cur_centroids(
        S_q0, mu_small, rcond=rcond, select_tol=None, mesh_xy=mesh_xy, mu_large_logical=n_rmu,
        print_fn=_log, sym_perm=None if tables is None else np.asarray(tables.sym_perm)[:, :n_rmu])
    _log(sel.describe())
    mu_S = int(sel.mu_small)
    mu_S_pad = int(padded_mu_extent(mu_S, mesh_xy))
    keep = np.asarray(keep_idx, dtype=np.int64)
    psiSX, psiSY = slice_psi_to_centroids(psiX, psiY, keep, mu_S_pad, mesh_xy)
    S_cross = pair_density_gram(psiSX, psiY, window, kgrid=kg, mesh_xy=mesh_xy)
    S_SS = pair_density_gram(psiSX, psiSY, window, kgrid=kg, mesh_xy=mesh_xy)
    T_x, T_y, reports, _ = build_transfer(S_SS, S_cross, mesh_xy, rcond=rcond, print_fn=_log)
    record_kept_rank(sel, reports[0])                          # the kept-block rank, from the q = 0 solve
    operands, project = congruence(mesh_xy)                    # A_S = project(A_L, *operands(T_x, T_y))
    ops = operands(T_x, T_y)
    qmaj = partial(_j(mesh_xy, (None, "x", "y"), _moveaxis_op, ("src", "dst")), src=2, dst=0)
    flat = partial(_j(mesh_xy, ("x", "y", None), _moveaxis_op, ("src", "dst")), src=0, dst=2)
    Wq = qmaj(W_flat)
    W_Sq = project(Wq, *ops)
    eps_W, _, _ = epsilon_w(Wq, S_LL, W_Sq, S_SS, mesh_xy)
    del Wq, S_LL
    V_Sq = project(qmaj(V_flat), *ops)
    V0 = _j(mesh_xy, (None, "x", "y"), _exp0_op)(Vbar)
    Vbar_S = index0_face(project(V0, *operands(T_x[:1], T_y[:1])))
    # Vector transforms and the child split stay on the same device faces.
    # Only scalar diagnostics are read; no T, V or W host mirror is built.
    transform = partial(_j(mesh_xy, ("y",), _transform_head_vec_op, ("mesh_xy",)), mesh_xy=mesh_xy)
    zdev, ydev = _jpair(mesh_xy, (None, "x"), (None, "x"), _pair_op)(z_keys, y_keys)
    zrows, yrows = [], []
    for k, (iq, _) in enumerate(keys):
        zrows.append(transform(zdev[k], T_x, iq))
        yrows.append(transform(ydev[k], T_x, iq))
    stack_y = _j(mesh_xy, (None, "y"), _stack_op)
    zS = stack_y(*zrows)
    yS = stack_y(*yrows)
    t_df = time.time()-t0

    import distrib_la as dla
    eig = dla.plan("eigh", mesh_xy, backend="auto", n=mu_S_pad)
    lam, vec = eig.batched(V_Sq)
    pick = _j(mesh_xy, ("x", "y"), _idx_op)
    solve, rows = _head_programs(mesh_xy)
    res, hrow, w11 = [], [], []
    for k, (iq, _) in enumerate(keys):
        if iq == 0:
            continue
        a, _ = solve(lam[iq], pick(vec, iq), zS[k])
        h, _, residual, headrow, _ = rows(pick(V_Sq, iq), pick(W_Sq, iq), zS[k], a,
                                           float(v_head_q[iq]))
        res.append(float(residual))
        hrow.append(float(headrow))
        w11.append(abs(float(h)/float(W11[k])-1.0))
    del V_Sq
    if max(res,default=0.0) > 1e-6:
        raise ValueError(f"GATE bsemat_downfold_head_solve: |V_S a - z_S*|/|z_S*| = {max(res,default=0.0):.2e} "
                         "> 1e-6; z_S* must lie in range(V_S) = range(Z_S†) by construction.")
    def cut(a):
        ax, ay = _psi_views(a, mesh_xy)
        ax = conj_psi_to_x(ax)
        _, out = slice_psi_to_centroids(ax, ay, keep, mu_S_pad, mesh_xy)
        return _canonical_psi(out, mesh_xy, n_mu_logical=mu_S, n_mu_out=mu_S_pad)
    eps = np.asarray(eps_W, dtype=np.float64).ravel()
    fig = {"mu_L": int(n_rmu), "mu_S_requested": int(sel.mu_small_requested or mu_S),
           "mu_S": mu_S, "mu_S_pad": mu_S_pad, "N_b": nw, "rcond": float(rcond),
           "ceiling_eigen_rank_pool": int(sel.eigen_rank_pool), "eigen_rank_kept": int(sel.eigen_rank_kept),
           "orbits_kept": sel.n_orbits_kept, "orbits_pool": sel.n_orbits_pool,
           "rank_per_q_min": int(min(r.rank_criterion for r in reports)),
           "rank_per_q_max": int(max(r.rank_criterion for r in reports)),
           "eps_W_min": float(np.nanmin(eps)), "eps_W_median": float(np.nanmedian(eps)),
           "eps_W_max": float(np.nanmax(eps)),
           "child_solve_residual_max": max(res,default=0.0), "child_head_row_min": min(hrow,default=0.0),
           "child_head_row_max": max(hrow,default=0.0), "child_W11_rel_max": max(w11,default=0.0),
           "wall_downfold_s": t_df}
    _log(f"[bsemat] downfold: mu_L {n_rmu} -> mu_S {mu_S} (requested {fig['mu_S_requested']}, "
         f"ceiling {fig['ceiling_eigen_rank_pool']} at rcond {rcond:g}); eps_W "
         f"{fig['eps_W_min']:.2e}/{fig['eps_W_median']:.2e}/{fig['eps_W_max']:.2e}; child split: residual "
         f"{max(res,default=0.0):.1e}, head_row {min(hrow,default=0.0):.6f}-{max(hrow,default=0.0):.6f}, |W11_S/W11 - 1| {max(w11,default=0.0):.1e}; "
         f"{t_df:.1f} s")
    return dict(W_flat=flat(W_Sq), z_keys=zS, y_keys=yS, Vbar=Vbar_S,
                psi_1=cut(psi_1), psi_2=cut(psi_2), fig=fig)


@partial(jax.jit, static_argnames=("omega",))
def _exchange_row(T_cv, Ccv, kp, *, omega):
    """BerkeleyGW exchange of row k′ for all k, (nk, n2′, n2, n1′, n1) (E7).

    ``T_cv = C_cv(k) V̄_Γ`` (nk, n2, n1, ν) precomputed; ``Ccv`` (nk, n2, n1, ν).
    """
    return jnp.einsum("kcvn,dun->kdcuv", T_cv, jnp.conj(Ccv[kp])) * (omega / EIGHT_PI)


def _ri(a):
    return jnp.stack([a.real, a.imag], axis=-1)[None]


@lru_cache(maxsize=None)
def _row_programs(mesh_xy):
    """Existing E7 contractions with band-face outputs consumed by SlabIO."""
    out=NamedSharding(mesh_xy,P(None,None,None,'x',None,'y',None))
    exchange_out=NamedSharding(mesh_xy,P(None,None,'x',None,'y',None,None))
    @partial(jax.jit,static_argnames=('omega',),out_shardings=(out,out,out))
    def direct(*operands,omega):
        h,w,b=_direct_row.__wrapped__(*operands,omega=omega,mesh_xy=mesh_xy)
        return _ri(h),_ri(w),_ri(b)
    @partial(jax.jit,static_argnames=('omega',),out_shardings=exchange_out)
    def exchange(*operands,omega):
        return _ri(_exchange_row.__wrapped__(*operands,omega=omega))
    return direct,exchange


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

#: The writer's ``common.timing`` rows, in run order. The shared stages run once
#: per process (top-level ``bsemat.<stage>``); the output stages run once per file
#: written (children of ``bsemat.output``). The CLI adds the pre-``main`` rows
#: ``bsemat.runtime_stack.<phase>`` and ``bsemat.imports`` (``runtime.run_session``).
SHARED_STAGES = ("deferred_imports", "restart_load", "wfn_co_read", "head_columns", "head_split",
                 "psi_gauge")
OUTPUT_STAGES = ("q0_body", "psi_map", "downfold", "rows", "exchange", "write")
_OPEN_STAGE = []


def _stage(name, *, error=None):
    """Close the running shared-stage section, then open ``bsemat.<name>`` (``None``: close only).

    The shared stages are consecutive spans of one body (``_export_context``),
    marked in sequence rather than indented into ``with`` blocks so each span's
    code reads as it does in a one-stage edit. ``error`` closes a span an
    exception left open (``run_bsemat_exports``). Rank 0 announces each span's
    entry and exit, with a 60 s heartbeat while it runs (``common.timing``).
    """
    if _OPEN_STAGE:
        sec = _OPEN_STAGE.pop()
        sec.__exit__(None if error is None else type(error), error, None)
    if name is not None:
        sec = timing.section(f"bsemat.{name}", announce=True)
        sec.__enter__()
        _OPEN_STAGE.append(sec)


def _stage_walls(parent=()):
    """``{name: inclusive s}`` of the ``common.timing`` rows directly under the path ``parent``."""
    d = len(parent)
    return {str(r["name"]): float(r["inclusive"]) for r in timing.records()
            if r["depth"] == d and tuple(r["path"][:d]) == tuple(parent)}


def output_spec(out_path, *, extended=False, use_gauge_map=True, q0_body="head_less",
                q0_vector=None, q0_body_update=None, mu_small=None, downfold_rcond=None):
    """One file of an export: ``run_bsemat_export``'s per-file options as a plain dict."""
    if q0_body not in ("head_less", "dipole"):
        raise ValueError(f"q0_body must be head_less or dipole, got {q0_body!r}")
    return dict(out_path=out_path, extended=bool(extended), use_gauge_map=bool(use_gauge_map),
                q0_body=q0_body, q0_vector=q0_vector, q0_body_update=q0_body_update,
                mu_small=mu_small, downfold_rcond=downfold_rcond)


def run_bsemat_export(*, input_file, wfn_co, out_path, n_val, n_cond, extended=False,
                      use_gauge_map=True, rcond=A.RCOND, bgw_eps=None, q0_body="head_less",
                      q0_vector=None, q0_body_update=None, mu_small=None,
                      downfold_rcond=None, exciton_Q=(0.0, 0.0, 0.0), wfnq_co=None, mesh_xy):
    """Write ``out_path`` (BerkeleyGW bsemat.h5) from the deck's restart. Returns a summary dict.

    ``bgw_eps`` (an ``epsmat.h5``) supplies BerkeleyGW's own q wedge, so the
    head slot of every zone-boundary tie is BerkeleyGW's; without it the
    restart's full q grid stands in (same physics, possibly another tied slot).
    ``q0_body_update`` ``(A (n, μ), D (n, n))`` is the q → 0 hook
    (``bsemat_algebra.add_q0_body_update``): the wing-mediated body term of
    BerkeleyGW's eps0mat, from the eps export's dipole wing vector. ``None``
    keeps the head-less Γ body. ``q0_body = "dipole"`` builds it from the
    restart's stored wings (``head_wing_L``/``head_wing_R``, ``S_cart_head``,
    ``S_cart_head_direct``; ``bsemat_algebra.q0_dipole_body_rows``) along
    BerkeleyGW's q0 (``q0_vector`` crystal, else the ``eps0mat.h5`` beside
    ``bgw_eps``); 3-D only, the term is O(q0) in a slab.
    ``mu_small`` (int or ``"auto"``) runs the downfold on the file's band window
    before the rows (``_downfold_stage``), at ``downfold_rcond`` (default the
    downfold driver's); ``None`` builds the rows on the parent's μ.
    ``exciton_Q`` (crystal) writes the finite-momentum kernel of the pairs
    |v k−Q, c k⟩ on WFN_co's k list (``finite_q_legs``); off the restart grid,
    WFN_co is the grid shifted by Q and ``wfnq_co`` the restart grid's own WFN
    (BerkeleyGW's WFNq_co).
    One file of ``run_bsemat_exports``, which shares the load across files.
    """
    return run_bsemat_exports(
        input_file=input_file, wfn_co=wfn_co, n_val=n_val, n_cond=n_cond, rcond=rcond,
        bgw_eps=bgw_eps, exciton_Q=exciton_Q, wfnq_co=wfnq_co, mesh_xy=mesh_xy,
        outputs=[output_spec(out_path, extended=extended, use_gauge_map=use_gauge_map,
                             q0_body=q0_body, q0_vector=q0_vector,
                             q0_body_update=q0_body_update, mu_small=mu_small,
                             downfold_rcond=downfold_rcond)])[0]


def run_bsemat_exports(*, input_file, wfn_co, n_val, n_cond, outputs, rcond=A.RCOND,
                       bgw_eps=None, exciton_Q=(0.0, 0.0, 0.0), wfnq_co=None, mesh_xy):
    """Write several bsemat files from one load of the deck's restart; one summary per file.

    ``outputs`` are ``output_spec`` dicts with distinct ``out_path``; they may differ
    in kernel form, gauge, q → 0 body and downfold. The bundle, BerkeleyGW's head
    momenta and ζ columns, the split (E3–E5) and the gauge map are built once
    (``_export_context``); each file then applies its own q → 0 body, ψ map,
    downfold and rows (``_write_output``), and files of one shape reuse the
    compiled row kernels. The split reads W only at q ≠ 0, so a per-file q → 0
    body leaves it exact, and each output uses the same row equations and HDF5 schema. Each summary carries ``stages`` (the shared
    stages' and its own walls, s), ``wall_shared_s``, and ``wall_total_s`` from
    the start of the export to the end of that file.
    """
    outputs = list(outputs)
    paths = [os.path.abspath(o["out_path"]) for o in outputs]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError(f"run_bsemat_exports: want one or more distinct output paths, got {paths}")
    Q = np.asarray(exciton_Q, dtype=np.float64).reshape(3)
    if np.any(np.abs(Q - np.rint(Q)) > 1e-9):
        bad = [o["out_path"] for o in outputs if o["extended"] or o["mu_small"] is not None]
        if bad:
            raise ValueError(f"GATE bsemat_finite_q_form: {bad} ask for extended_kernel or the downfold "
                             "at exciton_Q != 0; the finite-Q file is the TDA kernel on the parent's "
                             "centroids (kernel.x's finite-Q route). fix: extended_kernel = false and --mu-small off")
    t0, w0 = time.time(), _stage_walls()
    try:
        ctx = _export_context(input_file=input_file, wfn_co=wfn_co, n_val=n_val, n_cond=n_cond,
                              rcond=rcond, bgw_eps=bgw_eps, exciton_Q=Q, wfnq_co=wfnq_co,
                              use_gauge_map=any(o["use_gauge_map"] for o in outputs),
                              mesh_xy=mesh_xy)
    except BaseException as exc:
        _stage(None, error=exc)
        raise
    try:
        if all(o["mu_small"] is None for o in outputs):
            ctx["V_flat"] = None                         # past the split only the downfold reads V
            ctx["psi_win"] = None                        # likewise its unrotated band window
        w1, t_shared = _stage_walls(), time.time() - t0
        shared = {n: w1[f"bsemat.{n}"] - w0.get(f"bsemat.{n}", 0.0)
                  for n in SHARED_STAGES if f"bsemat.{n}" in w1}
        summaries = []
        for i, out in enumerate(outputs):
            before = _stage_walls(("bsemat.output",))
            s = _write_output(ctx, out, release=i == len(outputs) - 1)
            after = _stage_walls(("bsemat.output",))
            s["stages"] = {"shared": shared, "output": {n: after[n] - before.get(n, 0.0)
                                                        for n in OUTPUT_STAGES if n in after}}
            s["wall_shared_s"] = t_shared
            s["wall_total_s"] = time.time() - t0
            summaries.append(s)
    finally:
        ctx["wfn"].close()
    return summaries


def export_w0_provenance(restart, params, *, print_fn=None) -> dict:
    """Which stored W the export's direct term reads: the RPA ``W0_qmunu``, always.

    The export splits W's head and wings with the file's RPA head tensor and
    wings (``S_cart_head``, ``head_wing_L``/``head_wing_R``) and the unfold
    tables of ``W0_qmunu``; the ladder W(0) of a ``screening_diagrams = w_bse``
    GW run stores none of them.  ``GATE bsemat_ladder_w0`` therefore refuses
    ``bse_screening_diagrams = w_bse`` (the shared loader would hand the
    ladder body to that RPA head), and ``GATE w0_series`` refuses a file whose
    ``W0_qmunu`` is not the RPA series.  Prints the ``W0 provenance:`` line
    (``restart_bundle.require_w0_series``) and returns the provenance.
    """
    from file_io.restart_bundle import require_w0_series, resolve_bse_w_series
    if resolve_bse_w_series(params) != "w_rpa":
        raise ValueError(
            "GATE bsemat_ladder_w0: got bse_screening_diagrams = w_bse; the bsemat "
            "export wants w_rpa.  why: the export splits the head and wings of W "
            "with the file's RPA head tensor and wings and W0_qmunu's unfold "
            "tables, and the ladder W(0) stores none of them, so the kernel file "
            "would hold a ladder body on an RPA head.  fix: export with "
            "bse_screening_diagrams = w_rpa (or without the key); the bsemat "
            "then carries the RPA W(0).")
    return require_w0_series(
        restart, "w_rpa", consumer="the bsemat export's direct term (BerkeleyGW kernel)",
        print_fn=print_fn or _log)


def _export_context(*, input_file, wfn_co, n_val, n_cond, rcond, bgw_eps, use_gauge_map,
                    mesh_xy, exciton_Q=(0.0, 0.0, 0.0), wfnq_co=None):
    """The shared stages of an export, once per restart; returns the plain dict ``_write_output`` reads.

    The bundle at full q (1), BerkeleyGW's head momenta and ζ columns (2), the
    split per key on V's face (3) and the gauge map (4), fitted when
    ``use_gauge_map`` (some file wants the coarse WFN's gauge). W and V stay
    resident flattened at ``P('x','y',None)``; the bundle's own copies are dropped.
    """
    from file_io.commit_state import open_h5_settled
    _stage("deferred_imports")
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from vcoul import lr_channels as vc_lr_channels
    from symmetry_maps import read_tables
    from file_io import bgw_bsemat as F
    from file_io.restart_bundle import (_find_restart_file, read_metadata,
                                        refuse_mpa_static_w)
    from file_io.centroids import read_centroid_table
    from file_io.isdf_header import off_box_lattice
    from gw.lr_channels import slab_shells
    from .bse_loading import load_bse_data_from_restart_sharded
    from .bse_window import resolve_n_occ

    _stage("restart_load")
    restart = _find_restart_file(input_file)
    refuse_mpa_static_w(restart)                         # GATE bse_mpa_w0
    params = _deck_params(input_file)
    export_w0_provenance(restart, params)       # GATE bsemat_ladder_w0, GATE w0_series
    sys_dim = int(params.get("sys_dim", 3))
    if sys_dim == 3 and str(params.get("mc_average_vcoul_body", "false")).lower() in ("true", "1", "yes"):
        raise ValueError("GATE bsemat_point_head: mc_average_vcoul_body = true puts a cell "
                         "average in V's head slot at every q; the split needs the point "
                         "v(q+G1) that BerkeleyGW's kernel uses. fix: a deck with it false.")
    wfn_path = params["wfn_file"] if os.path.isabs(params["wfn_file"]) else os.path.join(
        os.path.dirname(os.path.abspath(input_file)), params["wfn_file"])
    from vcoul import CoulombGeometry
    with WfnLoader(wfn_path) as wfn:
        sym = wfn.symmetry()
        wfn_fft_grid = tuple(int(x) for x in wfn.fft_grid)
        bvec = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)
        try:
            from common.parallel_transport import wfn_fingerprint as _bm_wfn_fp
            wfn_fp_live = str(_bm_wfn_fp(wfn))
        except Exception:
            wfn_fp_live = ""
    header = read_metadata(restart)
    # P0-16a: Validate restart bundle's stamped coulomb_policy (not just deck params!).
    _r_cp = header.get("coulomb_policy")
    if isinstance(_r_cp, dict):
        if _r_cp.get("sys_dim") and str(_r_cp["sys_dim"]).strip() != str(sys_dim):
            raise ValueError(
                f"GATE bsemat_coulomb_policy: {restart} has sys_dim={_r_cp['sys_dim']!r} "
                f"but deck specifies sys_dim={sys_dim}; regenerate matching restart."
            )
        if sys_dim == 3 and str(_r_cp.get("mc_average_vcoul_body", "")).strip().lower() in ("true", "1", "yes"):
            raise ValueError(
                f"GATE bsemat_point_head: {restart} was built with mc_average_vcoul_body=true "
                "which puts a cell average in V's head slot; regenerate with mc_average_vcoul_body = false."
            )
        if params.get("use_bgw_vcoul") is not None and _r_cp.get("use_bgw_vcoul"):
            _db = str(params["use_bgw_vcoul"]).strip().lower() in ("true", "1", "yes")
            _fb = str(_r_cp["use_bgw_vcoul"]).strip().lower() in ("true", "1", "yes")
            if _db != _fb:
                raise ValueError(
                    f"GATE bsemat_coulomb_policy: {restart} has use_bgw_vcoul={_fb} vs deck {_db}."
                )
    # The deck's centroid rows on their lattice (the FFT grid for box cells):
    # the ζ columns are read on it and the gauge map samples the file there.
    centroids_path = (params["centroids_file"] if os.path.isabs(params["centroids_file"])
                      else os.path.join(os.path.dirname(os.path.abspath(input_file)),
                                        params["centroids_file"]))
    _, cent_rows, cent_lattice, _ = read_centroid_table(
        centroids_path, wfn_fft_grid)
    zeta_lattice = off_box_lattice(cent_lattice, wfn_fft_grid)

    # ── 1. the bundle at full q ───────────────────────────────────────────
    data = load_bse_data_from_restart_sharded(
        restart, n_val, n_cond, mesh_xy=mesh_xy, pad_bands=False, inject_head=False,
        load_v_full=True, input_file=input_file, w_series="w_rpa")
    n_val, n_cond = int(data["n_val"]), int(data["n_cond"])
    grid = np.array([data["nkx"], data["nky"], data["nkz"]], dtype=np.int64)
    nk = int(np.prod(grid))
    n_rmu, n_rmu_pad = int(data["n_rmu"]), int(data["n_rmu_pad"])
    rep = _j(mesh_xy, (), _id_op)
    psi_v = data["psi_v_X"]                         # (nk, nv, ns, μ_pad), bands ascending
    psi_c = data["psi_c_X"]
    k_int = np.asarray(sym.kvecs_asints, dtype=np.int64)
    fft_int = np.stack(np.meshgrid(*[np.arange(n) for n in grid], indexing="ij"), -1).reshape(-1, 3)
    if k_int.shape != fft_int.shape or not np.array_equal(np.mod(k_int, grid), fft_int):
        raise ValueError("GATE bsemat_k_order: SymMaps' k rows are not the bundle's flat fft order")

    _stage("wfn_co_read")
    # BerkeleyGW's coarse k list and its map onto the bundle's k rows.
    kpts, kgrid_w, bdot, celvol = F.read_wfn_k_list(wfn_co)
    if len(kpts) != nk:
        raise ValueError(f"GATE bsemat_full_grid: {wfn_co} has {len(kpts)} k, the bundle {nk}; "
                         "want an explicit full-grid WFN_co (no_symmetries_coarse_grid).")
    # Finite Q: row j holds the electron at k_j (WFN_co) and the hole at k_j − Q (the grid).
    exciton_Q = np.asarray(exciton_Q, dtype=np.float64).reshape(3)
    qflag, c_rows, v_rows = finite_q_legs(kpts, grid, exciton_Q)
    if (qflag == 0) != bool(wfnq_co):
        raise ValueError(f"GATE bsemat_finite_q_wfnq: exciton_Q {exciton_Q.tolist()} is "
                         + ("off the restart grid and no WFNq_co was given; fix: --wfnq-co, the "
                            "restart grid's explicit WFN (BerkeleyGW reads the hole leg from it)"
                            if qflag == 0 else "on the restart grid, where WFNq_co is not read; "
                            "fix: drop --wfnq-co"))
    if qflag == 0:                                       # GATE bsemat_finite_q_offgrid
        require_offgrid_zeta(restart, nk, exciton_Q, zeta_lattice=zeta_lattice)
    if c_rows is not None and len(set(c_rows.tolist())) != nk:
        raise ValueError("GATE bsemat_k_bijection: WFN_co k points do not cover the grid once")
    wfn_v = wfnq_co if qflag == 0 else wfn_co            # the file whose gauge the hole leg takes
    kv = F.read_wfn_k_list(wfn_v)[0] if qflag == 0 else kpts
    kv_rows = grid_index(kv, grid)
    if len(kv) != nk or len(set(kv_rows.tolist())) != nk:
        raise ValueError(f"GATE bsemat_k_bijection: {wfn_v} k points do not cover the grid once")
    row_of = np.empty(nk, np.int64)
    row_of[kv_rows] = np.arange(nk)                      # flat grid index -> row of wfn_v
    with open_h5_settled(wfn_co, "r") as w:
        el_all = np.asarray(w["mf_header/kpoints/el"][()]).reshape(-1, nk, int(w["mf_header/kpoints/mnband"][()]))[0]
        ecutwfc = float(w["mf_header/kpoints/ecutwfc"][()])

    _stage("head_columns")
    # ── 2. head momenta and ζ columns ─────────────────────────────────────
    with open_h5_settled(restart, "r") as f:
        tables = read_tables(f, "W0_qmunu")
    with open_h5_settled(wfn_co, "r") as w:
        mtrx = np.asarray(w["mf_header/symmetry/mtrx"][()])[:int(w["mf_header/symmetry/ntran"][()])]
    from symmetry_maps import bgw_integer_q_to_fractional
    q_full_L = bgw_integer_q_to_fractional(fft_int, grid)
    if bgw_eps:
        with open_h5_settled(bgw_eps, "r") as e:
            q_wedge = np.asarray(e["eps_header/qpoints/qpts"][()], dtype=np.float64)
            # P0-16a: Verify bgw_eps crystal/kgrid header matches WFN_co when present.
            if "mf_header/crystal/bdot" in e:
                _e_bdot = np.asarray(e["mf_header/crystal/bdot"][()], dtype=np.float64)
                if not np.allclose(_e_bdot, np.asarray(bdot, dtype=np.float64), rtol=1e-5, atol=1e-5):
                    raise ValueError(
                        f"GATE bsemat_bgw_eps_provenance: {bgw_eps} reciprocal metric bdot "
                        f"disagrees with {wfn_co}; point --bgw-eps at the matching epsmat.h5."
                    )
            if "mf_header/kpoints/kgrid" in e:
                _e_kg = tuple(int(x) for x in np.asarray(e["mf_header/kpoints/kgrid"][()]).reshape(-1)[:3])
                if _e_kg != tuple(int(x) for x in grid):
                    raise ValueError(
                        f"GATE bsemat_bgw_eps_provenance: {bgw_eps} kgrid={_e_kg} disagrees "
                        f"with bundle kgrid={tuple(int(x) for x in grid)}."
                    )
        q_src = f"BerkeleyGW eps q list ({bgw_eps})"
    else:
        # The restart wedge may use authenticated antiunitary operations that
        # the coarse WFN's spatial-only header cannot unfold. All q of the
        # validated restart grid provide the standalone head-order carrier.
        q_wedge = q_full_L
        q_src = "restart full q grid"
    q_list = bgw_kernel_q_list(q_wedge, mtrx, bdot)
    K, qlen = pair_head_momenta(kpts, bdot, q_list)
    iq_pair = np.empty((nk, nk), np.int64)
    keys, key_of = [], {}
    for i in range(nk):
        for j in range(nk):
            dq = kpts[i] - kpts[j]
            iq = int(grid_index(dq[None], grid)[0])
            G = K[i, j] - q_full_L[iq]
            Gi = np.rint(G).astype(np.int64)
            if not np.allclose(G, Gi, atol=1e-6):
                raise ValueError("GATE bsemat_head_label: head momentum off the q's lattice")
            kk = (iq, tuple(int(v) for v in Gi))
            if kk not in key_of:
                key_of[kk] = len(keys)
                keys.append(kk)
            iq_pair[i, j] = iq
    key_pair = np.array([[key_of[(int(iq_pair[i, j]), tuple(int(v) for v in np.rint(
        K[i, j] - q_full_L[iq_pair[i, j]]).astype(np.int64)))] for j in range(nk)] for i in range(nk)])
    zeta_path = os.path.join(os.path.dirname(restart), "zeta_q.h5")
    # P0-16a: Authenticate sibling zeta_q.h5 centroids MD5 & WFN fingerprint before reading head columns.
    from file_io.isdf_header import read_isdf_header as _read_bm_zhdr
    from file_io.wfn_basis import centroid_table_md5 as _bm_cent_md5
    _bm_zhdr = _read_bm_zhdr(zeta_path, centroid_lattice=zeta_lattice)
    _z_c_md5 = _bm_cent_md5(np.asarray(_bm_zhdr.r_mu_fft_idx, dtype=np.int32), cent_lattice, wfn_fft_grid)
    _d_c_md5 = _bm_cent_md5(cent_rows, cent_lattice, wfn_fft_grid)
    if _z_c_md5 != _d_c_md5:
        raise ValueError(
            f"GATE bsemat_zeta_provenance: {zeta_path} centroids md5={_z_c_md5!r} "
            f"disagrees with deck centroids_file {centroids_path!r} md5={_d_c_md5!r}."
        )
    if wfn_fp_live and getattr(_bm_zhdr, "fit_provenance", None):
        import json as _bm_json
        try:
            _bm_zp = _bm_json.loads(str(_bm_zhdr.fit_provenance))
            _bm_zfp = _bm_zp.get("wfn_fingerprint") if isinstance(_bm_zp, dict) else None
        except Exception:
            _bm_zfp = None
        if _bm_zfp and str(_bm_zfp) != wfn_fp_live:
            raise ValueError(
                f"GATE bsemat_zeta_provenance: {zeta_path} wfn_fingerprint={_bm_zfp!r} "
                f"disagrees with deck WFN fingerprint {wfn_fp_live!r}."
            )
    z_keys, _, omega, parent_cols = head_columns(
        keys, zeta_path=zeta_path, zeta_lattice=zeta_lattice,
        tables=tables, sym=sym, grid=grid, n_rmu=n_rmu,
        n_rmu_pad=n_rmu_pad, mesh_xy=mesh_xy, return_parent_cols=True)
    n_ties = len(keys) - len({k[0] for k in keys})
    _log(f"[bsemat] {nk} k, {len(keys)} head columns ({n_ties} extra from zone-boundary ties, "
         f"kernel q list of {len(q_list)} from the {q_src}); Ω = {omega:.4f} bohr³")

    # v(q + G₁) as V carries it: the point kernel of the head channel.
    n_z = slab_shells(bvec) if sys_dim == 2 else 0
    ch = vc_lr_channels(q_full_L, bvec=bvec, sys_dim=sys_dim, n_z=n_z, head_fn=None)
    c0 = n_z if sys_dim == 2 else 0
    v_head_q = np.asarray(ch.v)[:, c0]
    K_ch = q_full_L + np.asarray(ch.gvec)[:, c0]

    _stage("head_split")
    # ── 3. the split per key, on V's face ─────────────────────────────────
    flatten_q = _j(mesh_xy, ("x", "y", None), _flatten_q_op)
    W_flat = flatten_q(data["W_q"])
    V_flat = flatten_q(data["V_q_full"])
    W11, y_keys, figs, split_stats = head_split_keys(
        keys, z_keys, V_flat, W_flat, zeta_path=zeta_path, zeta_lattice=zeta_lattice,
        tables=tables, sym=sym, grid=grid,
        n_rmu=n_rmu, n_rmu_pad=n_rmu_pad, v_head_q=v_head_q, q_frac=q_full_L, head_K=K_ch,
        bvec=bvec, rcond=rcond, mesh_xy=mesh_xy, parent_cols=parent_cols)
    del parent_cols
    _log("[bsemat] split: max solve residual %.2e, head_row min/max %.6f/%.6f, "
         "W11/v1 min/max %.4f/%.4f" % (
             max(f.get("solve_residual", 0) for f in figs),
             min(f.get("head_row", 1) for f in figs), max(f.get("head_row", 0) for f in figs),
             min(f.get("eps_inv_head", 1) for f in figs), max(f.get("eps_inv_head", 0) for f in figs)))

    _stage("psi_gauge")
    # ── 4. gauge map ──────────────────────────────────────────────────────
    bw = header.get("band_window")
    b0 = int(np.asarray(bw).reshape(-1)[0]) if bw is not None else 0
    psi_win = _j(mesh_xy, (None, None, None, ("x", "y")), _concat1_op)(psi_v, psi_c)
    enk = np.asarray(header["energies"])
    n_occ_w = int(resolve_n_occ(enk, input_file=input_file))
    bands_abs = b0 + np.arange(n_occ_w - n_val, n_occ_w + n_cond)
    enk_win = enk[:, n_occ_w - n_val:n_occ_w + n_cond]
    nb = n_val + n_cond
    eye = lambda: _identity_gauge(nk, nb, mesh_xy)
    gmap = lambda psi, wfile, rows, e: gauge_map(
        psi, wfn_co=wfile, k_rows=rows, bands_abs=bands_abs, centroid_rows=cent_rows,
        centroid_lattice=cent_lattice, fft_grid=wfn_fft_grid, nv=n_val, enk_win=e,
        mesh_xy=mesh_xy)
    if use_gauge_map:
        U_file, gfig = gmap(psi_win, wfn_v, kv_rows, enk_win)
    else:
        U_file, gfig = eye(), {"gauge_map": "identity (control variant)"}
    _log(f"[bsemat] gauge map ({os.path.basename(wfn_v)}): {gfig}")
    # The two legs of every file row, in its own k order: source ψ and window unitary.
    from common.collectives import device_put_process_local
    take_u = partial(_j(mesh_xy, (None, "x", "y"), _take_op, ("axis",)), axis=0)
    rep_sh = NamedSharding(mesh_xy, P())
    select = lambda a, rows: _canonical_psi(a, mesh_xy, n_mu_logical=n_rmu,
        n_mu_out=n_rmu_pad, rows=rows)
    select_u = lambda a, rows: take_u(
        a, device_put_process_local(np.asarray(rows, np.int32), rep_sh))
    src_v, Uv = select(psi_win, v_rows), select_u(U_file, row_of[v_rows])
    if qflag == 0:
        psi_h, enk_h, ht_rec = htransform_window(input_file, kpts, n_val=n_val, n_cond=n_cond,
                                                 n_rmu=n_rmu, n_rmu_pad=n_rmu_pad, mesh_xy=mesh_xy)
        src_c = _canonical_psi(psi_h, mesh_xy, n_mu_logical=n_rmu, n_mu_out=n_rmu_pad)
        eps_c = enk_h[:, n_val:]
        if use_gauge_map:
            Uc, gfig_c = gmap(src_c, wfn_co, np.arange(nk), enk_h)
        else:
            Uc, gfig_c = eye(), {"gauge_map": "identity (control variant)"}
        _log(f"[bsemat] gauge map ({os.path.basename(wfn_co)}, htransform electron leg): {gfig_c}")
        gfig = {"hole_leg": gfig, "electron_leg": gfig_c,
                "htransform": [str(r)[:400] for r in ht_rec]}
    else:
        src_c, Uc, eps_c = select(psi_win, c_rows), select_u(U_file, row_of[c_rows]), enk_win[c_rows, n_val:]

    # q = 0 head column check against the bundle's G = 0 vector.
    q0 = [kk for kk, (iq, G) in enumerate(keys) if iq == 0 and G == (0, 0, 0)][0]
    if data.get("g0_X") is not None:
        dz = float(_j(mesh_xy, (), _head_g0_rel_diff_op, ("n_rmu",))(
            z_keys[q0], data["g0_X"], float(np.sqrt(omega)), n_rmu))
        _log(f"[bsemat] q=0 column vs bundle G0 vector: rel. diff {dz:.2e}")

    nocc_abs = int(bands_abs[n_val])
    efermi = 0.5 * (el_all[:, :nocc_abs].max() + el_all[:, nocc_abs:].min()) * 13.605693122994
    # The exchange tile: head-less Γ at Q = 0, V at wrap(+Q) with every G otherwise (E12).
    V_ex, ex_rec = exchange_tile(exciton_Q, qflag, data=data, input_file=input_file, restart=restart,
                                 grid=grid, n_rmu=n_rmu, n_rmu_pad=n_rmu_pad, mesh_xy=mesh_xy)
    _log(f"[bsemat] exchange: {ex_rec}; exciton_Q {exciton_Q.tolist()} (qflag {qflag}, "
         f"exciton_Q_shift {(-exciton_Q).tolist()})")
    _stage(None)
    data["W_q"] = data["V_q_full"] = None            # the flattened copies above stay resident
    return dict(restart=restart, sys_dim=sys_dim, bgw_eps=bgw_eps, wfn=wfn, wfn_co=wfn_co,
                mesh_xy=mesh_xy, rep=rep, n_val=n_val, n_cond=n_cond, nk=nk, grid=grid,
                n_rmu=n_rmu, n_rmu_pad=n_rmu_pad, nspinor=int(psi_v.shape[2]), omega=omega,
                bvec=bvec, kpts=kpts, kgrid_w=kgrid_w, ecutwfc=ecutwfc, efermi=efermi,
                exciton_Q=exciton_Q, qflag=qflag, exchange=ex_rec, eps_c=eps_c,
                src_c=src_c, src_v=src_v, Uc=Uc, Uv=Uv,
                keys=keys, n_ties=n_ties, iq_pair=iq_pair, key_pair=key_pair,
                lam_pair=qlen if sys_dim == 3 else np.ones_like(qlen),
                z_keys=z_keys, y_keys=y_keys, W11=W11, figs=figs, split_stats=split_stats,
                v_head_q=v_head_q,
                W_flat=W_flat, V_flat=V_flat, Vbar=V_ex, psi_win=psi_win,
                use_gauge_map=use_gauge_map, gfig=gfig, q0_dipole={},
                q0_update=_sjit(_q0_update_op, W_flat.sharding))


def _q0_dipole_rows(ctx, q0_vector, W_flat):
    """``(A, D, figures)`` of BerkeleyGW's 3-D q0 body term along q0 (``bsemat_algebra.q0_dipole_body_rows``).

    From the restart's stored q → 0 wings and the head-less Γ tile of ``W_flat``
    (before any q0 update), gated; computed once per q0 direction per export
    (``ctx['q0_dipole']``). ``q0_vector`` (crystal) or ``None`` for the
    ``eps0mat.h5`` beside ``bgw_eps``.
    """
    from file_io.commit_state import open_h5_settled
    from common.collectives import device_put_process_local
    restart, sys_dim, bgw_eps, bvec = ctx["restart"], ctx["sys_dim"], ctx["bgw_eps"], ctx["bvec"]
    n_rmu, n_rmu_pad, omega, mesh_xy = ctx["n_rmu"], ctx["n_rmu_pad"], ctx["omega"], ctx["mesh_xy"]
    memo = None if q0_vector is None else tuple(float(x) for x in q0_vector)
    if memo in ctx["q0_dipole"]:
        return ctx["q0_dipole"][memo]
    if sys_dim != 3:
        raise ValueError("GATE bsemat_q0_body_dim: the dipole q0 body term is O(q0) in a slab "
                         "(BerkeleyGW's own body moves 8e-8); fix: --q0-body head-less.")
    names = ("head_wing_L", "head_wing_R", "S_cart_head", "S_cart_head_direct")
    with open_h5_settled(restart, "r") as f:
        miss = [n for n in names if n not in f]
        if miss:
            raise ValueError(f"GATE bsemat_q0_wings_source: {restart} lacks {miss}; the dipole "
                             "q0 body needs the GW bundle's stored q -> 0 wings. fix: rerun GW "
                             "with wing storage, or --q0-body head-less.")
        wing_shapes = [tuple(f[n].shape) for n in names[:2]]
        S_eff, S_d = (np.asarray(f[n][()]) for n in names[2:])
    if q0_vector is None:
        eps0 = os.path.join(os.path.dirname(os.path.abspath(bgw_eps)), "eps0mat.h5") if bgw_eps else None
        from file_io.commit_state import agreed_path_exists
        if not eps0 or not agreed_path_exists(eps0):
            raise ValueError("GATE bsemat_q0_vector: the dipole q0 body is direction dependent; "
                             "give --q0-vector (crystal) or an eps0mat.h5 beside --bgw-eps.")
        with open_h5_settled(eps0, "r") as e:
            q0_vector = np.asarray(e["eps_header/qpoints/qpts"][()], np.float64)[0]
    q0_cart = np.asarray(q0_vector, np.float64) @ bvec
    if wing_shapes != [(3,n_rmu),(n_rmu,3)]:
        raise ValueError(f"GATE bsemat_q0_wing_fold: wings {wing_shapes}, bundle has {n_rmu} mu")
    from file_io.slab_io import SlabIO
    with SlabIO(restart,mode='r',mesh=mesh_xy) as io:
        Lp = io.read_slab(names[0],shape=(3,n_rmu_pad),dtype=np.complex128,
                         offset=(0,0),mesh=mesh_xy,partition_spec=P(None,'x'))
        Rp = io.read_slab(names[1],shape=(n_rmu_pad,3),dtype=np.complex128,
                         offset=(0,0),mesh=mesh_xy,partition_spec=P('y',None))
    rs = NamedSharding(mesh_xy,P())
    dip = _sjit(_q0_dipole_op, (NamedSharding(mesh_xy, P(None, ("x", "y"))), rs, rs))
    A_d,D_d,fig = dip(W_flat,Lp,Rp,*(device_put_process_local(np.asarray(x,np.complex128),rs)
                                   for x in (S_eff,S_d)),
                      device_put_process_local(np.asarray(q0_cart,np.float64),rs), float(omega))
    q0_fig = {k: (complex(np.asarray(v)) if np.iscomplexobj(np.asarray(v)) else float(np.asarray(v)))
              for k, v in fig.items()}
    q0_fig["q0_vector"] = [float(x) for x in q0_vector]
    if not q0_fig["fold_gate"] <= 1e-3 or not q0_fig["R_vs_LH"] <= 1e-10:
        raise ValueError(f"GATE bsemat_q0_wing_fold: Ω q̂(S_eff − S_d)q̂ vs q̂ L W R q̂ on this W "
                         f"differs by {q0_fig['fold_gate']:.2e} (R vs Lᴴ {q0_fig['R_vs_LH']:.2e}); "
                         "L's μ order or normalisation is not this bundle's.")
    out = (A_d,D_d,q0_fig)
    _log(f"[bsemat] q0 body: dipole term along q0 = {q0_fig['q0_vector']} (crystal), "
         f"ε_M = {q0_fig['eps_M']:.4f}, fold gate {q0_fig['fold_gate']:.1e}")
    ctx["q0_dipole"][memo] = out
    return out


def _q0_update_operands(update, mesh_xy, *, n_mu, n_mu_pad):
    """A rank-n q0 update on device, or from only addressable host columns."""
    from common.collectives import device_put_process_local, device_put_process_tiles
    a, d = update
    ash = NamedSharding(mesh_xy,P(None,('x','y')))
    rep = NamedSharding(mesh_xy,P())
    if not isinstance(a,jax.Array):
        a=np.asarray(a,np.complex128)
    if len(a.shape)!=2 or int(a.shape[1])<n_mu:
        raise ValueError('bsemat q0 body rows must cover the logical centroid axis')
    if isinstance(a,jax.Array):
        @partial(jax.jit,out_shardings=ash)
        def place(a):
            a=jnp.where(jnp.arange(a.shape[1])<n_mu,a,0)
            width=min(int(a.shape[1]),n_mu_pad)
            return jnp.pad(a[:,:width],((0,0),(0,n_mu_pad-width)))
        a=place(a)
    else:
        host=np.asarray(a,np.complex128)
        def tile(index):
            band,mu=index
            lo,hi=mu.start or 0,mu.stop or n_mu_pad
            out=np.zeros((len(range(*band.indices(host.shape[0]))),hi-lo),np.complex128)
            end=min(hi,n_mu)
            if end>lo:
                out[:,:end-lo]=host[band,lo:end]
            return out
        a=device_put_process_tiles((int(host.shape[0]),n_mu_pad),ash,tile)
    return a,device_put_process_local(d,rep)


def _write_output(ctx, out, *, release):
    """One bsemat file from the shared context: q → 0 body, ψ map, downfold, rows (E7), write.

    ``ctx`` (``_export_context``) is only read, except that ``release`` (the last
    file) hands its W and V to this file, so the rows run with the resident
    copies a one-file export holds, and the dipole term is memoised per q0.
    ``out`` an ``output_spec``. Returns the file's summary dict.
    """
    from common.collectives import device_put_process_local
    from file_io import bgw_bsemat as F
    from file_io.slab_io import SlabIO

    mesh_xy, rep, omega, nk = ctx["mesh_xy"], ctx["rep"], ctx["omega"], ctx["nk"]
    n_val, n_cond, n_rmu, n_rmu_pad = ctx["n_val"], ctx["n_cond"], ctx["n_rmu"], ctx["n_rmu_pad"]
    out_path, extended, mu_small = out["out_path"], out["extended"], out["mu_small"]
    q0_body, q0_body_update = out["q0_body"], out["q0_body_update"]
    W_flat, V_flat = ctx["W_flat"], ctx["V_flat"]
    if release:
        ctx["W_flat"] = ctx["V_flat"] = None
    with timing.section("bsemat.output", announce=True,
                        label=f"bsemat.output {os.path.basename(out_path)}"):
        # ── the q → 0 body of this file (the split never reads q = 0) ──────
        with timing.section("q0_body"):
            q0_fig = None
            if q0_body == "dipole":
                A_d, D_d, q0_fig = _q0_dipole_rows(ctx, out["q0_vector"], W_flat)
                q0_body_update = (A_d, D_d)
            if q0_body_update is not None:
                A0,D0 = _q0_update_operands(q0_body_update,mesh_xy,
                                            n_mu=n_rmu,n_mu_pad=n_rmu_pad)
                W_flat = ctx["q0_update"](W_flat,A0,D0)
                _log(f"[bsemat] q -> 0 body update of rank {A0.shape[0]} applied")

        # ── ψ in the file's gauge, k order and band order ─────────────────
        with timing.section("psi_map"):
            Uc, Uv, gfig = ctx["Uc"], ctx["Uv"], ctx["gfig"]
            if ctx["use_gauge_map"] and not out["use_gauge_map"]:     # control variant beside mapped files
                nb = n_val + n_cond
                Uc = Uv = _identity_gauge(nk, nb, mesh_xy)
                gfig = {"gauge_map": "identity (control variant)"}
                _log(f"[bsemat] gauge map: {gfig}")
            # ψ_file,n = Σ_m ψ_LX,m conj(U[n, m]); rows of the file in WFN_co order, the hole leg
            # at k − Q and the electron leg at k (the same rows at Q = 0).
            v = _rotate_psi(ctx["src_v"], Uv, mesh_xy)
            c = _rotate_psi(ctx["src_c"], Uc, mesh_xy)
            mu_sh = NamedSharding(mesh_xy, P(None, None, None, ("x", "y")))
            @partial(jax.jit, out_shardings=(mu_sh, mu_sh))
            def file_bands(v, c):
                val, cond = v[:, :n_val][:, ::-1], c[:, n_val:]
                legs = ((jnp.concatenate((val, cond), axis=1),)*2 if extended else (val, cond))
                divisor = int(np.lcm(int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])))
                return tuple(jnp.pad(a, ((0,0),(0,-(-a.shape[1]//divisor)*divisor-a.shape[1]),
                                         (0,0),(0,0))) for a in legs)
            psi_1, psi_2 = file_bands(v, c)
            del v, c
            p1x, p1y = _psi_views(psi_1, mesh_xy)
            p2x, p2y = _psi_views(psi_2, mesh_xy)

        z_keys, y_keys, Vbar = ctx["z_keys"], ctx["y_keys"], ctx["Vbar"]
        df_fig = None
        if mu_small is not None:
            with timing.section("downfold"):
                from gw.downfold import DEFAULT_RCOND
                dfo = _downfold_stage(
                    mu_small=mu_small, rcond=float(out["downfold_rcond"] or DEFAULT_RCOND),
                    restart=ctx["restart"], psi_win=ctx["psi_win"], psi_1=psi_1, psi_2=psi_2,
                    n_rmu=n_rmu, W_flat=W_flat, V_flat=V_flat, z_keys=z_keys, y_keys=y_keys,
                    W11=ctx["W11"], keys=ctx["keys"], v_head_q=ctx["v_head_q"], Vbar=Vbar,
                    grid=ctx["grid"], mesh_xy=mesh_xy)
                W_flat = dfo["W_flat"]
                z_keys, y_keys, Vbar, psi_1, psi_2 = (dfo[k] for k in ("z_keys", "y_keys", "Vbar", "psi_1", "psi_2"))
                df_fig = dfo["fig"]
                p1x, p1y = _psi_views(psi_1, mesh_xy)
                p2x, p2y = _psi_views(psi_2, mesh_xy)
                del dfo
        del psi_1, psi_2                              # final readers are the prepared X/Y faces
        V_flat = None

        # Exchange operands: C_{n2 n1}(k) = Σ conj(ψ_n2) ψ_n1, T = C V̄_Γ.
        with timing.section("exchange"):
            vim = float(jnp.linalg.norm(Vbar.imag) / jnp.linalg.norm(Vbar))
            Ccv = A.pair_amplitudes(p2x, p1x, xp=jnp)                  # (nk, n2, n1, μ)
            T_cv = jnp.einsum("kcvm,mn->kcvn", Ccv, Vbar)

        # ── 5. rows ───────────────────────────────────────────────────────
        n1b = n2b = n_val+n_cond
        if not extended:
            n1b, n2b = n_val, n_cond
        direct_row, exchange_row = _row_programs(mesh_xy)
        with timing.section("write"):
            if jax.process_index() == 0:
                F.create_bsemat_file(
                    out_path, wfn_file=ctx["wfn_co"], kpts=ctx["kpts"], kgrid=ctx["kgrid_w"],
                    nvb=n_val, ncb=n_cond, extended=extended,
                    icutv=F.ICUTV_OF_SYS_DIM[ctx["sys_dim"]], ecuts=ctx["ecutwfc"],
                    ecutg=ctx["ecutwfc"], efermi=ctx["efermi"], nspinor=ctx["nspinor"],
                    qflag=ctx["qflag"], exciton_Q_shift=-ctx["exciton_Q"])
            shape = F.matrix_shape(nk, n1b, n2b)
            _barrier()
        fro = np.zeros(4)
        with timing.section("rows"):
            r_sh = NamedSharding(mesh_xy, P())
            zk, yk = _jpair(mesh_xy, (None, ("x", "y")), (None, ("x", "y")), _pair_op)(z_keys, y_keys)
            w11k = device_put_process_local(ctx["W11"], r_sh)
            iqp, kyp, lmp = (device_put_process_local(np.ascontiguousarray(a), r_sh)
                             for a in (ctx["iq_pair"].astype(np.int32), ctx["key_pair"].astype(np.int32),
                                       ctx["lam_pair"]))
        t_rows = time.time()
        # Admit the exact row programs beside their already-resident inputs.
        # There is one compiled signature per output shape, not one per k',
        # cached on ctx across multi-file outputs of the same shape.
        from lxkit import memory
        from runtime.aot_memory import compiled_price
        from common.gpu_utils import device_budget_bytes
        device_budget_bytes()
        row_args=(p1x,p1y,p2x,p2y,W_flat,iqp,kyp,zk,yk,w11k,lmp)
        index0=device_put_process_local(np.asarray(0,np.int32),r_sh)
        row_cache = ctx.setdefault("_row_exe_cache", {})
        def admit_row(program, operands, label):
            sig = (label, tuple((a.shape, a.dtype, a.sharding) for a in operands), float(omega))
            hit = row_cache.get(sig)
            if hit is None:
                executable = program.lower(*operands, index0, omega=omega).compile()
                quote = compiled_price(compiled=executable, ranks=int(mesh_xy.size), face=True, source=label)
                row_cache[sig] = (executable, quote)
            else:
                executable, quote = hit
            memory.admit(label,(("band-face row",quote),),memory.room(bucketed=False))
            return executable
        direct_exe=admit_row(direct_row,row_args,"bsemat direct row")
        exchange_exe=admit_row(exchange_row,(T_cv,Ccv),"bsemat exchange row")
        frob_accum_direct = _j(mesh_xy, (), _frob_accum_direct_op)
        frob_accum_exch = _j(mesh_xy, (), _frob_accum_exch_op)
        fro_dev = device_put_process_local(np.zeros(4, dtype=np.float64), r_sh)
        with SlabIO(out_path, mode="a", mesh=mesh_xy) as io:
            F.register_matrices(io, shape)
            for jp in range(nk):
                index=device_put_process_local(np.asarray(jp,np.int32),r_sh)
                # Accumulate Frobenius sums on device across all nk rows (zero
                # per-k host syncs) and sync once after all slabs are queued.
                with timing.section("rows"):
                    h, w_, b = direct_exe(*row_args,index)
                    fro_dev = frob_accum_direct(fro_dev, h, w_, b)
                for m, arr in enumerate((h, w_, b)):
                    with timing.section("write"):
                        io.write_slab(F.MATRICES[m], arr, offset=(jp, 0, 0, 0, 0, 0, 0))
                with timing.section("exchange"):
                    arr = exchange_exe(T_cv,Ccv,index)
                    fro_dev = frob_accum_exch(fro_dev, arr)
                with timing.section("write"):
                    io.write_slab(F.MATRICES[3], arr, offset=(jp, 0, 0, 0, 0, 0, 0))
            with timing.section("write"):
                io.sync_writes()                      # the queued hyperslabs, before the close
        fro = np.asarray(jax.device_get(fro_dev), dtype=np.float64)
        t_end = time.time()
        names = ("Head", "Wing", "Body", "X   ")
        for nm, v in zip(names, np.sqrt(fro)):
            _log(f" - {nm} : {v:21.12E}")
    return {"out_path": out_path, "extended": extended, "use_gauge_map": out["use_gauge_map"],
            "mu_small": mu_small, "nk": nk, "n1b": n1b, "n2b": n2b, "keys": len(ctx["keys"]),
            "ties": ctx["n_ties"], "q0_body": q0_body, "q0_dipole": q0_fig, "downfold": df_fig,
            "frobenius": dict(zip(("head", "wing", "body", "exchange"), np.sqrt(fro).tolist())),
            "split": ctx["figs"], "head_split": ctx["split_stats"], "gauge": gfig, "vbar_imag_rel": vim,
            "exciton_Q": ctx["exciton_Q"].tolist(), "qflag": int(ctx["qflag"]),
            "exciton_Q_shift": (-ctx["exciton_Q"]).tolist(), "exchange": ctx["exchange"],
            "kpts": np.asarray(ctx["kpts"]).tolist(),
            "eps_c_ry": np.asarray(ctx["eps_c"]).tolist(),
            "wall_rows_s": t_end - t_rows, "peak_device_bytes": _peak_device_bytes()}


def _deck_params(input_file):
    from .bse_densify import _read_lorrax_input_quietly
    return _read_lorrax_input_quietly(input_file)


def _barrier():
    from jax.experimental import multihost_utils
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices("bsemat_header")


def _peak_device_bytes():
    try:
        st = jax.local_devices()[0].memory_stats() or {}
        return int(st.get("peak_bytes_in_use", 0))
    except Exception:
        return 0
