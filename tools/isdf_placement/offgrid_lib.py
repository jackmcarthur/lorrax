"""Off-grid ISDF centroid lane library (2026-12-01).

Standalone JAX (x64, one GPU) evaluation of the ISDF fit for a full-zone BerkeleyGW WFN.h5, with
interpolation points at ARBITRARY fractional positions.  LORRAX is used as a library for the pieces that must
be identical to production: the weighted orbit Lloyd loop (``centroid.kmeans_isdf.weighted_kmeans_jax``), the
on-grid snap / unfold / pool restore (``centroid.kmeans_cli._snap_and_unfold``) and the decorated-atom space
group (``symmetry_maps.recover_atomic_space_group``).

Conventions
-----------
* fractional coordinates ``u`` in units of the lattice vectors, ``r = u @ avec`` (rows of ``avec`` in bohr);
* wavefunctions carry the full Bloch phase and are normalised on the FFT grid, ``sum_r |psi(r)|^2 = 1``:
  ``psi_nk(u) = N_r^{-1/2} sum_G c_nk(G) exp(2 pi i (k+G).u)``;
* pair densities ``rho_{mk,nk'}(u) = sum_s conj(psi_mks(u)) psi_nk's(u)``, left band m in window L at k,
  right band n in window R at k' = [k+q]; the ISDF fit is per q with unit band weights (as LORRAX);
* symmetry acts on points as ``u' = Rinv u + tau`` (BGW forward r-action, as in ``symmetry_maps``).
"""
from __future__ import annotations

import time
from functools import partial

import h5py
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210544


# ─────────────────────────────────────────────────────────────────────────────
# WFN.h5 reader (BerkeleyGW layout)
# ─────────────────────────────────────────────────────────────────────────────
class Wfn:
    def __init__(self, path):
        self.path = path
        with h5py.File(path, "r") as f:
            h = f["mf_header"]
            self.alat = float(h["crystal/alat"][()])
            self.avec = np.array(h["crystal/avec"][()], float) * self.alat      # rows, bohr
            self.vol = float(h["crystal/celvol"][()])
            self.bvec = 2 * np.pi * np.linalg.inv(self.avec).T                  # rows, bohr^-1
            self.fft_grid = tuple(int(x) for x in h["gspace/FFTgrid"][()])
            self.nk = int(h["kpoints/nrk"][()])
            self.nb = int(h["kpoints/mnband"][()])
            self.ns = int(h["kpoints/nspinor"][()])
            self.kpts = np.array(h["kpoints/rk"][()], float).reshape(-1, 3)[: self.nk]
            self.ngk = np.array(h["kpoints/ngk"][()], int)
            self.kgrid = tuple(int(x) for x in h["kpoints/kgrid"][()])
            self.el = np.array(h["kpoints/el"][()], float)[0]                    # (nk, nb) Ry
            self.occ = np.array(h["kpoints/occ"][()], float)[0]
            apos = np.array(h["crystal/apos"][()], float) * self.alat
            self.atom_crys = apos @ np.linalg.inv(self.avec)
            self.atom_types = np.array(h["crystal/atyp"][()], int)
            self.ntran = int(h["symmetry/ntran"][()])
            self.gvecs_all = np.array(f["wfns/gvecs"][()], int)
        self.koff = np.concatenate([[0], np.cumsum(self.ngk)])
        self.n_r = int(np.prod(self.fft_grid))
        assert abs(abs(np.linalg.det(self.avec)) - self.vol) < 1e-6 * self.vol

    def gvec(self, ik):
        return self.gvecs_all[self.koff[ik]: self.koff[ik + 1]]

    def coeffs(self, ik, b0, b1):
        with h5py.File(self.path, "r") as f:
            c = f["wfns/coeffs"][b0:b1, :, self.koff[ik]: self.koff[ik + 1], :]
        return c[..., 0] + 1j * c[..., 1]                                       # (nb, ns, ngk)

    def n_occ(self):
        return int(round(self.occ[0].sum()))

    def space_group(self):
        import symmetry_maps as sm
        R, Rinv, tau = sm.recover_atomic_space_group(self.avec, self.atom_crys, self.atom_types)
        return np.asarray(R), np.asarray(Rinv), np.asarray(tau)


def clean_window_edge(wfn, want, tol_ry=5e-5, search=8):
    """Band count in [want, want + search) whose edge is farthest from cutting a degenerate multiplet:
    the largest over the candidates of the smallest gap (over k) between the last kept and first dropped band."""
    cand = list(range(want, min(want + search, wfn.nb)))
    gaps = [float(np.min(wfn.el[:, n] - wfn.el[:, n - 1])) for n in cand]
    best = int(np.argmax(gaps))
    if gaps[best] < tol_ry:
        raise ValueError(f"no clean window edge within {search} bands of {want} (best gap {gaps[best]:.2e} Ry)")
    return cand[best]


def kq_table(wfn):
    """``kq[q, k]`` = index of [k + q] for q = k_j - k_0, and the q list (fractional, in (-1/2, 1/2])."""
    kp = wfn.kpts
    qs = kp - kp[0]
    qs = qs - np.round(qs - 1e-9)
    kq = np.zeros((wfn.nk, wfn.nk), int)
    for iq, q in enumerate(qs):
        for ik in range(wfn.nk):
            d = kp - (kp[ik] + q)
            hit = np.where(np.max(np.abs(d - np.round(d)), axis=1) < 1e-6)[0]
            assert hit.size == 1, "k set is not closed under q differences (need a full uniform zone)"
            kq[iq, ik] = hit[0]
    return qs, kq


# ─────────────────────────────────────────────────────────────────────────────
# psi(G) store, psi on the FFT grid, psi at arbitrary points
# ─────────────────────────────────────────────────────────────────────────────
class PsiG:
    """All k of a band window on the device: ``c (nk, nb, ns, ngmax)``, ``g (nk, ngmax, 3)``, ``live``."""

    def __init__(self, wfn, nb):
        self.wfn, self.nb = wfn, nb
        ngmax = int(wfn.ngk.max())
        c = np.zeros((wfn.nk, nb, wfn.ns, ngmax), np.complex128)
        g = np.zeros((wfn.nk, ngmax, 3), np.int32)
        for ik in range(wfn.nk):
            n = wfn.ngk[ik]
            c[ik, :, :, :n] = wfn.coeffs(ik, 0, nb)
            g[ik, :n] = wfn.gvec(ik)
        self.c, self.g = jnp.asarray(c), jnp.asarray(g)
        self.k = jnp.asarray(wfn.kpts)
        self._g_bounds = _g_bounds(g)
        self.grid = wfn.fft_grid
        self.n_r = wfn.n_r


@partial(jax.jit, static_argnames=("grid",))
def _psi_grid_one(c, g, kvec, grid):
    """(nb, ns, ng) -> psi on the FFT grid with Bloch phase, (nb, ns, n_r)."""
    n1, n2, n3 = grid
    n_r = n1 * n2 * n3
    flat = (g[:, 0] % n1) * (n2 * n3) + (g[:, 1] % n2) * n3 + (g[:, 2] % n3)
    box = jnp.zeros(c.shape[:2] + (n_r,), c.dtype).at[:, :, flat].add(c)        # pad slots carry c = 0
    u = jnp.fft.ifftn(box.reshape(c.shape[:2] + grid), axes=(-3, -2, -1)) * np.sqrt(n_r)
    p1 = jnp.exp(2j * jnp.pi * kvec[0] * jnp.arange(n1) / n1)
    p2 = jnp.exp(2j * jnp.pi * kvec[1] * jnp.arange(n2) / n2)
    p3 = jnp.exp(2j * jnp.pi * kvec[2] * jnp.arange(n3) / n3)
    u = u * p1[:, None, None] * p2[None, :, None] * p3[None, None, :]
    return u.reshape(c.shape[:2] + (n_r,))


def psi_on_grid(store: PsiG):
    return jnp.stack([_psi_grid_one(store.c[ik], store.g[ik], store.k[ik], store.grid)
                      for ik in range(store.c.shape[0])])


def _g_bounds(g):
    """Static integer axis bounds ``(hx, hy, hz) = max |g|`` over all k and G."""
    return tuple(int(x) for x in np.abs(np.asarray(g)).reshape(-1, 3).max(axis=0))


def _phase_tables_1d(pts, bounds):
    """1D plane-wave phase tables ``exp(2 pi i n u_a)`` for ``n in [-h_a, h_a]``: 3 arrays ``(2 h_a + 1, M)``."""
    return tuple(
        jnp.exp((2j * jnp.pi) * (jnp.arange(-h, h + 1, dtype=pts.dtype)[:, None] * pts[None, :, a]))
        for a, h in enumerate(bounds)
    )


def _phases_from_tables(g, ek, tables, bounds):
    """Assemble ``exp(2 pi i (k + G).u) = ek[None, :] * prod_a tables[a][g[:, a] + h_a] -> (n_G, M)``."""
    ex, ey, ez = tables
    hx, hy, hz = bounds
    return ex[g[:, 0] + hx] * ey[g[:, 1] + hy] * ez[g[:, 2] + hz] * ek[None, :]


@jax.jit
def _psi_points_one(c, g, kvec, pts, inv_sqrt_n):
    """Exact psi at arbitrary fractional points: one (ng x M) phase matrix, one GEMM. (nb, ns, M)."""
    ph = jnp.exp(2j * jnp.pi * ((g.astype(jnp.float64) + kvec[None, :]) @ pts.T))   # (ng, M)
    return (c.reshape(-1, c.shape[-1]) @ ph).reshape(c.shape[:2] + (pts.shape[0],)) * inv_sqrt_n


@partial(jax.jit, static_argnames=("bounds",))
def _psi_at_points_all(c, g, kvecs, pts, inv_sqrt_n, bounds):
    """Exact psi at arbitrary fractional points for all k using 1D factored phase tables: (nk, nb, ns, M)."""
    tables = _phase_tables_1d(pts, bounds)
    ek = jnp.exp((2j * jnp.pi) * (kvecs @ pts.T)) * inv_sqrt_n
    m = pts.shape[0]

    def one_k(a):
        cg, gk, ekk = a
        ph = _phases_from_tables(gk, ekk, tables, bounds)
        return (cg.reshape(-1, cg.shape[-1]) @ ph).reshape(cg.shape[:2] + (m,))

    return jax.lax.map(one_k, (c, g, ek))


def psi_at_points(store: PsiG, pts):
    pts = jnp.asarray(pts, jnp.float64)
    bounds = getattr(store, "_g_bounds", None)
    if bounds is None:
        bounds = _g_bounds(store.g)
        store._g_bounds = bounds
    return _psi_at_points_all(store.c, store.g, store.k, pts, 1.0 / np.sqrt(store.n_r), bounds)


def grid_points(grid):
    ax = [np.arange(n) / n for n in grid]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


# ─────────────────────────────────────────────────────────────────────────────
# Pair kernels: Gram, Z C^dagger, weight
# ─────────────────────────────────────────────────────────────────────────────
@jax.jit
def _pair_kernel(la, lb, ra, rb):
    """sum_{m in L, n in R} rho_mn(a) conj(rho_mn(b)) for row points a, column points b.

    ``la (nL, ns, Na)`` left window at k on the rows, ``lb`` on the columns; ``ra, rb`` the right window at k'.
    """
    al = jnp.einsum("nsa,ntb->satb", la, jnp.conj(lb))
    ar = jnp.einsum("nsa,ntb->satb", ra, jnp.conj(rb))
    return jnp.einsum("satb,satb->ab", jnp.conj(al), ar)


@jax.jit
def _pair_diag(l, r):
    """Diagonal of the pair kernel: sum_{mn} |rho_mn(a)|^2, (Na,)."""
    dl = jnp.einsum("nsa,nta->sta", l, jnp.conj(l))
    dr = jnp.einsum("nsa,nta->sta", r, jnp.conj(r))
    return jnp.einsum("sta,sta->a", jnp.conj(dl), dr).real


@partial(jax.jit, static_argnames=("nl",))
def _gram_all_q_jit(x_mu, nl, kq):
    nk, _, ns, m = x_mu.shape
    flat = lambda y: jnp.transpose(y, (0, 2, 3, 1)).reshape(nk, ns * m, y.shape[1])
    gram_k = lambda y: flat(y) @ jnp.conj(jnp.transpose(flat(y), (0, 2, 1)))
    gl, gr = gram_k(x_mu[:, :nl]), gram_k(x_mu)
    return jax.lax.map(lambda row: jnp.sum((jnp.conj(gl) * gr[row]).reshape(nk, ns, m, ns, m), axis=(0, 1, 3)), kq)


def gram_all_q(x_mu, nl, kq):
    """Gram C C^dagger of the points for every q: (nq, M, M). ``x_mu (nk, nb, ns, M)``; L = bands [0, nl)."""
    return _gram_all_q_jit(x_mu, int(nl), jnp.asarray(kq, jnp.int32))


def weight_diag(psi_r, nl):
    """q = 0 diagonal of the pair Gram on the grid: sum_k sum_{m in L, n in R} |rho_mn(r)|^2, (n_r,)."""
    d = 0.0
    for ik in range(psi_r.shape[0]):
        d = d + _pair_diag(psi_r[ik, :nl], psi_r[ik])
    return d


# ─────────────────────────────────────────────────────────────────────────────
# Coulomb, exact exchange reference, ISDF exchange
# ─────────────────────────────────────────────────────────────────────────────
def coulomb_box(wfn, q):
    """v(q+G) = 4 pi / |q+G|^2 on the FFT box (flattened, C order), bohr; mini-BZ average at q+G = 0."""
    grid = wfn.fft_grid
    ms = [np.fft.fftfreq(n, 1.0 / n) for n in grid]
    g = np.stack(np.meshgrid(*ms, indexing="ij"), -1).reshape(-1, 3) + np.asarray(q)[None, :]
    k2 = np.sum((g @ wfn.bvec) ** 2, axis=1)
    v = np.where(k2 > 1e-14, 4 * np.pi / np.where(k2 > 1e-14, k2, 1.0), 0.0)
    if np.min(k2) < 1e-14:
        nk_omega = wfn.nk * wfn.vol
        q_s = (6 * np.pi ** 2 / nk_omega) ** (1.0 / 3.0)
        v[np.argmin(k2)] = 2 * nk_omega * q_s / np.pi
    return v


@partial(jax.jit, static_argnames=("grid",))
def _exact_sx_kq(left_t, right_v, vq, qphase, grid):
    """-(sum_v sum_G v |rho_tv(q+G)|^2) for target bands t at k, occupied v at k': (nt,)."""
    rho = jnp.einsum("tsr,vsr->tvr", jnp.conj(left_t), right_v) * qphase[None, None, :]
    rg = jnp.fft.fftn(rho.reshape(rho.shape[:2] + grid), axes=(-3, -2, -1)).reshape(rho.shape)
    return -jnp.einsum("tvg,g->t", jnp.abs(rg) ** 2, vq)


def exact_exchange(wfn, psi_r, nl, nocc, qs, kq):
    """Exchange self-energy of the bands [0, nl) at every k from exact pair densities on the FFT box (eV)."""
    pts = jnp.asarray(grid_points(wfn.fft_grid))
    sx = np.zeros((wfn.nk, nl))
    for iq, q in enumerate(qs):
        vq = jnp.asarray(coulomb_box(wfn, q))
        qph = jnp.exp(-2j * jnp.pi * (pts @ jnp.asarray(q)))
        for ik in range(wfn.nk):
            kp = int(kq[iq, ik])
            sx[ik] += np.asarray(_exact_sx_kq(psi_r[ik, :nl], psi_r[kp, :nocc], vq, qph, wfn.fft_grid))
    return sx * HA_EV / (wfn.nk * wfn.vol)


class FitContext:
    """Everything about the fit that does not depend on the points: psi on the grid, the q table, the
    pair-density sphere |q+G|^2 <= 4 ecut_wfc of every q with its Coulomb values, ||Z_q||^2 and the exact
    exchange.  One per (WFN, windows)."""

    def __init__(self, wfn, nb, nl, nocc, ecut_pair_ry=None, verbose=True):
        t0 = time.time()
        self.wfn, self.nb, self.nl, self.nocc = wfn, nb, nl, nocc
        self.store = PsiG(wfn, nb)
        self.psi_r = psi_on_grid(self.store)                                    # (nk, nb, ns, n_r)
        self.qs, self.kq = kq_table(wfn)
        self.grid = wfn.fft_grid
        with h5py.File(wfn.path, "r") as f:
            ecut_wfc = float(f["mf_header/kpoints/ecutwfc"][()])
        ecut = 4.0 * ecut_wfc if ecut_pair_ry is None else ecut_pair_ry
        ms = [np.fft.fftfreq(n, 1.0 / n) for n in self.grid]
        gbox = np.stack(np.meshgrid(*ms, indexing="ij"), -1).reshape(-1, 3)
        pts = grid_points(self.grid)
        sph, vq, qph = [], [], []
        for q in self.qs:
            k2 = np.sum(((gbox + q[None, :]) @ wfn.bvec) ** 2, axis=1)
            idx = np.flatnonzero(k2 <= ecut * (1 + 1e-9))
            sph.append(idx)
            vq.append(coulomb_box(wfn, q)[idx])
            qph.append(np.exp(-2j * np.pi * (pts @ q)))
        ng = max(len(i) for i in sph)
        self.ng = ng
        self.sph = np.zeros((len(sph), ng), np.int32)
        self.vq = np.zeros((len(sph), ng))
        self.live = np.zeros((len(sph), ng))
        for i, (a, b) in enumerate(zip(sph, vq)):
            self.sph[i, :len(a)] = a
            self.vq[i, :len(a)] = b                                              # pad slots: v = 0
            self.live[i, :len(a)] = 1.0
        self.sph, self.vq, self.live = jnp.asarray(self.sph), jnp.asarray(self.vq), jnp.asarray(self.live)
        self.qph = jnp.asarray(np.array(qph))
        self.znorm = np.zeros(len(self.qs))
        for iq in range(len(self.qs)):
            for ik in range(wfn.nk):
                kp = int(self.kq[iq, ik])
                self.znorm[iq] += float(jnp.sum(_pair_diag(self.psi_r[ik, :nl], self.psi_r[kp])))
        self.weight0 = np.asarray(weight_diag(self.psi_r, nl))                  # q = 0 Gram diagonal on the grid
        self.sx_exact = exact_exchange(wfn, self.psi_r, nl, nocc, self.qs, self.kq)
        if verbose:
            print(f"[fit context] grid {self.grid} nk {wfn.nk} bands L 0:{nl} R 0:{nb} occ {nocc} "
                  f"pair sphere {ng} of {wfn.n_r} box points; {time.time() - t0:.1f} s", flush=True)

    def psi_points(self, pts):
        return psi_at_points(self.store, pts)


@partial(jax.jit, static_argnames=("grid", "nl"))
def _khat_tile(psi_r, x_tile, nl, kq, qph, sph, grid):
    """K^_q(G, mu) = FFT_r[e^{-2 pi i q.u} (Z C^dagger)_q(r, mu)] on the pair sphere, for a tile of columns
    and every q.  ``psi_r (nk, nb, ns, n_r)``, ``x_tile (nk, nb, ns, T)``; returns (nq, ng, T)."""
    nk, nb, ns, n_r = psi_r.shape
    t = x_tile.shape[-1]

    def proj(p, x):                                                              # one GEMM per k
        a = jnp.transpose(p, (0, 2, 3, 1)).reshape(nk, ns * n_r, p.shape[1])     # (k, s a, n)
        b = jnp.conj(x).reshape(nk, x.shape[1], ns * t)                          # (k, n, t b)
        return (a @ b).reshape(nk, ns, n_r, ns, t)

    al = proj(psi_r[:, :nl], x_tile[:, :nl])                                     # (nk, ns, n_r, ns, T)
    ar = proj(psi_r, x_tile)

    def one_q(args):
        kq_row, ph, idx = args

        def add_k(acc, ik):
            return acc + jnp.einsum("satb,satb->ab", jnp.conj(al[ik]), ar[kq_row[ik]]), None

        k, _ = jax.lax.scan(add_k, jnp.zeros((psi_r.shape[-1], x_tile.shape[-1]), psi_r.dtype),
                            jnp.arange(psi_r.shape[0]))
        k = k * ph[:, None]                                                       # (n_r, T)
        kg = jnp.fft.fftn(k.T.reshape((k.shape[1],) + grid), axes=(-3, -2, -1)).reshape(k.shape[1], -1)
        return jnp.take(kg, idx, axis=1).T                                        # (ng, T)

    return jax.lax.map(one_q, (kq, qph, sph))


@jax.jit
def _fit_one_q(khat, gram, vq, live, rcond):
    """zeta^ = K^ G^+ (eigen-decomposition with a relative cutoff); V = zeta^dagger v zeta; captured norm."""
    w, u = jnp.linalg.eigh(gram)
    keep = w > rcond * w[-1]
    winv = jnp.where(keep, 1.0 / jnp.where(keep, w, 1.0), 0.0)
    ku = (khat * live[:, None]) @ u                                              # (ng, M); pad slots zeroed
    captured = jnp.sum(jnp.abs(ku) ** 2 * winv[None, :])
    zeta = (ku * winv[None, :]) @ jnp.conj(u.T)
    vmat = (jnp.conj(zeta.T) * vq[None, :]) @ zeta                               # sum_G conj(z_mu) v z_nu
    return vmat, captured, w, jnp.sum(keep)


@jax.jit
def _isdf_sx_kq(xl_t, xr_v, vmat):
    c = jnp.einsum("tsm,vsm->tvm", jnp.conj(xl_t), xr_v)
    return -jnp.einsum("tvm,mn,tvn->t", jnp.conj(c), vmat, c).real


def isdf_metrics(ctx: FitContext, pts, rcond=1e-13, tile=32, want_v=False, x_mu=None):
    """Fit zeta per q on the points ``pts (M, 3)`` (fractional, anywhere) and return the receipts:
    ``cond`` / ``resid`` / ``rank`` per q, ``sx`` (nk, nl) in eV, ``rms`` / ``max`` exchange error in meV
    against the exact pair densities, and with ``want_v`` the V matrices of every q."""
    wfn, nl, nocc = ctx.wfn, ctx.nl, ctx.nocc
    if x_mu is None:
        x_mu = ctx.psi_points(pts)
    m = x_mu.shape[-1]
    nq = len(ctx.qs)
    kq = jnp.asarray(ctx.kq)
    cols = []
    for m0 in range(0, m, tile):
        xt = x_mu[..., m0:m0 + tile]
        if xt.shape[-1] < tile:                                                  # one compiled shape
            xt = jnp.pad(xt, ((0, 0),) * 3 + ((0, tile - xt.shape[-1]),))
        cols.append(_khat_tile(ctx.psi_r, xt, nl, kq, ctx.qph, ctx.sph, ctx.grid))
    khat = jnp.concatenate(cols, axis=2)[:, :, :m]                               # (nq, ng, M)
    del cols
    gram = gram_all_q(x_mu, nl, ctx.kq)
    sx = np.zeros((wfn.nk, nl))
    cond, resid, rank, vs = [], [], [], []
    for iq in range(nq):
        vmat, captured, w, nkeep = _fit_one_q(khat[iq], gram[iq], ctx.vq[iq], ctx.live[iq], rcond)
        w = np.asarray(w)
        cond.append(float(w[-1] / max(w[0], 1e-300)))
        rank.append(int(nkeep))
        resid.append(float(1.0 - captured / wfn.n_r / ctx.znorm[iq]))
        for ik in range(wfn.nk):
            kp = int(ctx.kq[iq, ik])
            sx[ik] += np.asarray(_isdf_sx_kq(x_mu[ik, :nl], x_mu[kp, :nocc], vmat))
        if want_v:
            vs.append(np.asarray(vmat))
    sx = sx * HA_EV / (wfn.nk * wfn.vol)
    err = (sx - ctx.sx_exact) * 1e3
    out = dict(n=m, cond=np.array(cond), resid=np.array(resid), rank=np.array(rank), sx=sx,
               rms=float(np.sqrt(np.mean(err ** 2))), max=float(np.max(np.abs(err))),
               gram0=np.asarray(gram[0]))
    if want_v:
        out["v"] = np.array(vs)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers: minimum image, orbits in continuous coordinates
# ─────────────────────────────────────────────────────────────────────────────
def min_image_offsets(avec):
    from centroid.kmeans_isdf import build_min_image_offsets
    return np.asarray(build_min_image_offsets(avec @ avec.T), float)


def min_image(d, avec, offsets):
    """Minimum-image displacement (fractional) and its length (bohr) for fractional differences ``d (..., 3)``."""
    d0 = d - np.round(d)
    cand = d0[..., None, :] + offsets                                # (..., n_off, 3)
    l2 = np.einsum("...i,ij,...j->...", cand, avec @ avec.T, cand)
    best = np.argmin(l2, axis=-1)
    disp = np.take_along_axis(cand, best[..., None, None], axis=-2)[..., 0, :]
    return disp, np.sqrt(np.take_along_axis(l2, best[..., None], axis=-1)[..., 0])


def project_to_special(rep, Rinv, tau, avec, offsets, tol_bohr, max_iter=12):
    """Move a point onto the symmetry element it is near.

    The operations whose image of ``rep`` lies within ``tol_bohr`` form (after iteration) the site-symmetry
    group H of the returned point: the mean of the H-images is the orthogonal projection onto the fixed set
    of H, so the returned point is exactly invariant under H and its orbit has |G|/|H| distinct points.
    Returns ``(point, stabiliser mask, distance moved in bohr)``.
    """
    p = np.array(rep, float)
    moved = 0.0
    for _ in range(max_iter):
        img = p @ np.transpose(Rinv, (0, 2, 1)) + tau                # (n_sym, 3)
        disp, dist = min_image(img - p[None, :], avec, offsets)
        near = dist < tol_bohr
        shift = disp[near].mean(axis=0)
        step = float(np.sqrt(shift @ (avec @ avec.T) @ shift))
        p = p + shift
        moved += step
        if step < 1e-13:
            break
    img = p @ np.transpose(Rinv, (0, 2, 1)) + tau
    _, dist = min_image(img - p[None, :], avec, offsets)
    return p % 1.0, dist < 1e-9, moved


def unfold_continuous(reps, Rinv, tau, avec, tol_bohr):
    """Orbit representatives -> closed point set in continuous coordinates.

    Each representative is projected onto the symmetry element within ``tol_bohr`` of it (``tol_bohr = 0``
    keeps it where Lloyd left it), then every image is generated exactly; images coinciding to 1e-9 bohr are
    one point.  Orbits that coincide with an earlier orbit are dropped.
    Returns ``(points (n, 3), orbit_id (n,), info dict)``.
    """
    offsets = min_image_offsets(avec)
    pts, oid, sizes, moved = [], [], [], []
    n_orb = 0
    for rep in np.asarray(reps, float):
        if tol_bohr > 0:
            p, _, mv = project_to_special(rep, Rinv, tau, avec, offsets, tol_bohr)
        else:
            p, mv = rep % 1.0, 0.0
        img = (p @ np.transpose(Rinv, (0, 2, 1)) + tau) % 1.0
        keep = []
        for x in img:
            if keep:
                _, dist = min_image(np.asarray(keep) - x[None, :], avec, offsets)
                if dist.min() < 1e-9:
                    continue
            keep.append(x)
        keep = np.asarray(keep)
        if pts:
            allp = np.concatenate(pts)
            _, dist = min_image(allp - keep[0][None, :], avec, offsets)
            if dist.min() < 1e-9:
                continue                                              # same orbit as an earlier representative
        pts.append(keep)
        oid.append(np.full(len(keep), n_orb))
        sizes.append(len(keep))
        moved.append(mv)
        n_orb += 1
    pts = np.concatenate(pts)
    return pts, np.concatenate(oid), dict(sizes=np.array(sizes), moved=np.array(moved))


def nearest_pair_distance(pts, avec, chunk=512):
    offsets = min_image_offsets(avec)
    best = np.inf
    for i0 in range(0, len(pts), chunk):
        d = pts[i0:i0 + chunk, None, :] - pts[None, :, :]
        _, dist = min_image(d, avec, offsets)
        dist[np.arange(d.shape[0]), i0 + np.arange(d.shape[0])] = np.inf
        best = min(best, float(dist.min()))
    return best


def point_permutations(pts, Rinv, tau, avec, tol_bohr=1e-7):
    """perm[s, mu] = index of the point Rinv_s u_mu + tau_s, or -1 where the set is not closed."""
    from scipy.spatial import cKDTree

    pts = np.asarray(pts, dtype=np.float64)
    Rinv = np.asarray(Rinv, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    avec = np.asarray(avec, dtype=np.float64)
    n_sym, m = len(Rinv), len(pts)
    offsets = min_image_offsets(avec)
    perm = np.full((n_sym, m), -1, int)
    if n_sym == 0 or m == 0:
        return perm

    # Any pair within tol_bohr in Cartesian distance has fractional L_inf delta
    # bounded by max_a ||inv(avec)[:, a]||_2 * tol_bohr.
    frac_bound = float(np.max(np.linalg.norm(np.linalg.inv(avec), axis=0))) * float(tol_bohr) + 1e-12
    if frac_bound >= 0.49:
        for s in range(n_sym):
            img = pts @ Rinv[s].T + tau[s]
            for i0 in range(0, m, 256):
                _, dist = min_image(img[i0:i0 + 256, None, :] - pts[None, :, :], avec, offsets)
                j = np.argmin(dist, axis=1)
                ok = dist[np.arange(len(j)), j] < tol_bohr
                perm[s, i0:i0 + 256] = np.where(ok, j, -1)
        return perm

    pts_w = np.mod(pts, 1.0)
    pts_w[pts_w >= 1.0] = 0.0
    tree = cKDTree(pts_w, boxsize=1.0)
    k_q = 2 if m >= 2 else 1

    for s in range(n_sym):
        img = pts @ Rinv[s].T + tau[s]
        img_w = np.mod(img, 1.0)
        img_w[img_w >= 1.0] = 0.0
        dists_f, idx_f = tree.query(img_w, k=k_q, p=np.inf)
        if k_q == 1:
            j0 = idx_f
            d0_f = dists_f
            d1_f = np.full(m, np.inf)
        else:
            j0 = idx_f[:, 0]
            d0_f = dists_f[:, 0]
            d1_f = dists_f[:, 1]
        _, d_bohr = min_image(img - pts[j0], avec, offsets)
        # Fast path: 1st neighbor is within tol_bohr AND no other point can be within frac_bound
        exact_ok = (d_bohr < tol_bohr) & (d1_f > frac_bound)
        perm[s, exact_ok] = j0[exact_ok]
        # Ambiguous points (close neighbors or skewed metric where 2nd frac neighbor is within frac_bound)
        need_ball = np.flatnonzero((~exact_ok) & (d0_f <= frac_bound))
        if need_ball.size > 0:
            nbr_lists = tree.query_ball_point(img_w[need_ball], r=frac_bound, p=np.inf)
            for loc_i, mu in enumerate(need_ball):
                nbrs = nbr_lists[loc_i]
                if not nbrs:
                    continue
                nbr_arr = np.asarray(nbrs, dtype=np.int64)
                _, db = min_image(img[mu][None, :] - pts[nbr_arr], avec, offsets)
                best = int(np.argmin(db))
                if db[best] < tol_bohr:
                    perm[s, mu] = int(nbr_arr[best])
    return perm


# ─────────────────────────────────────────────────────────────────────────────
# Orbit-blocked greedy prune on the dense q = 0 pair Gram (LORRAX's rule without the sketch)
# ─────────────────────────────────────────────────────────────────────────────
def prune_orbit_blocked(gram, orbit_id, n_keep, rel_floor=1e-13):
    """Whole-orbit pivoted Cholesky: admit the orbit with the largest mean residual that fits the budget.

    Returns ``(kept indices, rank)``.  ``gram`` is the pool's q = 0 Gram (M, M), Hermitian PSD.
    """
    g = np.asarray(gram)
    m = g.shape[0]
    d = np.real(np.diag(g)).copy()
    floor = rel_floor * d.max()
    orbit_id = np.asarray(orbit_id, dtype=np.int64)
    n_orb = int(orbit_id.max()) + 1 if m > 0 else 0
    sizes = np.bincount(orbit_id, minlength=n_orb)
    order = np.argsort(orbit_id, kind="stable")
    members = np.split(order, np.cumsum(sizes)[:-1]) if n_orb > 0 else []
    inv_sizes = np.where(sizes > 0, 1.0 / np.maximum(sizes, 1), 0.0)
    active = sizes > 0
    lfac = np.zeros((m, 0), complex)
    kept, rank = [], 0
    while True:
        room = n_keep - len(kept)
        ok = active & (sizes <= room)
        if not ok.any():
            break
        orb_sum = np.bincount(orbit_id, weights=d, minlength=n_orb)
        score = np.where(ok, orb_sum * inv_sizes, -1.0)
        o = int(np.argmax(score))
        if score[o] <= floor:
            break
        new_cols = []
        mem_o = members[o]
        for i in mem_o[np.argsort(-d[mem_o], kind="stable")]:
            i = int(i)
            col = g[:, i] - lfac @ np.conj(lfac[i, :])
            for c in new_cols:
                col = col - c * np.conj(c[i])
            piv = col[i].real
            if piv > floor:
                c = col / np.sqrt(piv)
                new_cols.append(c)
                rank += 1
        if new_cols:
            block = np.stack(new_cols, axis=1)
            lfac = np.concatenate([lfac, block], axis=1)
            d = np.maximum(d - np.sum(np.abs(block) ** 2, axis=1), 0.0)
        kept.extend(mem_o.tolist())
        active[o] = False
    return np.array(sorted(kept)), rank
