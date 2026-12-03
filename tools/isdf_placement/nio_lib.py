"""nio_lib: standalone exchange-error harness for LARGE cells (NiO 60^3, 606 bands, 8 k, spinors), 2026-12-02.

Same measure as ``offgrid_lib.isdf_metrics`` (ISDF exchange of the left-window bands against the exchange from
exact pair densities), restructured for memory:

* psi on the FFT grid is never held for all k on a GPU: per k it is rebuilt from psi(G) (one batched FFT) inside
  the column-tile loop (on a CPU node it is held, ``hold_grid``, because the FFT is the slow part there);
* the pair kernel ``K_q(r, mu) = sum_k sum_{ss'} conj(A^L_k) A^R_[k+q]`` with ``A_k(s r, s' mu) = sum_n
  psi_nks(r) conj(psi_nks'(mu))`` is built per tile of columns from two GEMMs per k (left and right window),
  shared by every q; only its FFT on the pair sphere, ``K^_q (ng, T)``, is kept;
* the q are processed in passes so that the stored ``K^`` stays under ``budget_gb``;
* per q: one ``eigh`` of the Gram, ``KU = K^ U``, ``W = KU^dagger v KU``; the exchange at every relative cut
  ``rcond`` then costs only M^3 work (``V = U w^-1 W w^-1 U^dagger``), so the production cut 1e-8 and the
  lane's 1e-13 come from the same pass.

``NioContext`` is the (WFN, windows) object: psi(G) store, q table, pair spheres, and the cached point-independent
reference (exact exchange, ||Z_q||^2, the q = 0 Gram diagonal on the grid).  It has what the lane's light
contexts have (``psi_points``, ``store``, ``qs``, ``kq``, ``wfn``, ``nl``, ``nb``, ``nocc``, ``grid``, ``weight0``),
so ``opt_lib.Objective``, ``micro_lib.FastJ`` and ``select_lib`` run on it; it has NO ``psi_r``.

``NioSetup`` mirrors ``exp_common.Setup`` (``select_sym``, ``select_ns``, ``record``, ``sym``, ``grid``, ``ctx``,
``q_subset``, ``weight``) for NiO.

Band windows are 0-based half-open here (left 0:nl, right 0:nb); "bands 17 to 64" of the notes is 16:64.
"""
from __future__ import annotations

import json
import os
import re
import resource
import time

import h5py
import numpy as np
import functools
import jax
import jax.numpy as jnp

import offgrid_lib as og

NIO_WFN = "/pscratch/sd/j/jackm/qe_gpu_batchtest_20261126/lxcheck/new60/WFN.h5"
CACHE = "/pscratch/sd/j/jackm/isdf_placement_20261202/nio"
ON_CPU = jax.default_backend() == "cpu"
NTHREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
GROUPS = {"all": 0, "b17": 16, "b33": 32}          # first band (0-based) of the three reported groups


def peak_mem_gb():
    out = dict(host_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 2)
    try:
        st = jax.devices()[0].memory_stats()
        if st and "peak_bytes_in_use" in st:
            out["device_peak"] = st["peak_bytes_in_use"] / 1024.0 ** 3
    except Exception:
        pass
    return out


def read_centroids(path, grid):
    """LORRAX centroid file -> fractional points put back on the lattice they were written on (the centroid
    lattice of the header, else the FFT box).  Returns ``(points, lattice, header lines)``."""
    header = [l.rstrip("\n") for l in open(path) if l.lstrip().startswith("#")]
    hit = [re.search(r"centroid lattice:\s*\(?\s*(\d+)[,\sx]+(\d+)[,\sx]+(\d+)", h) for h in header]
    hit = [h for h in hit if h]
    lat = np.array([int(v) for v in hit[0].groups()] if hit else grid, dtype=float)
    x = np.loadtxt(path, ndmin=2) % 1.0
    return (np.rint(x * lat) % lat) / lat, lat.astype(np.int64), header


# ─────────────────────────────────────────────────────────────────────────────
# small jitted pieces
# ─────────────────────────────────────────────────────────────────────────────
@jax.jit
def _dens(p):
    """Spin density matrix on the grid of a band block: (nb, ns, n_r) -> (ns, ns, n_r)."""
    return jnp.einsum("nsa,nta->sta", p, jnp.conj(p))


@jax.jit
def _gemm(a, b):
    return a @ b


# sum_{s s'} conj(A^L[(s' mu), (s r)]) A^R[(s' mu), (s r)] -> (T, n_r)
_spin_prod = jax.jit(lambda al, ar, ns: jnp.sum(
    (jnp.conj(al) * ar).reshape(ns, al.shape[0] // ns, ns, al.shape[1] // ns), axis=(0, 2)), static_argnums=2)


def _fft_sphere(k, ph, idx, grid):
    """(T, n_r) -> FFT_r[e^{-2 pi i q.u} K] on the pair sphere, (ng, T)."""
    if ON_CPU:
        import scipy.fft as sf
        x = (np.asarray(k) * np.asarray(ph)[None, :]).reshape((k.shape[0],) + tuple(grid))
        kg = sf.fftn(x, axes=(-3, -2, -1), workers=NTHREADS).reshape(k.shape[0], -1)
        return jnp.asarray(np.ascontiguousarray(kg[:, np.asarray(idx)].T))
    return _fft_sphere_jit(k, ph, idx, tuple(grid))


@functools.partial(jax.jit, static_argnums=(3, 4, 5))
def _fft_sphere_dev(k, ph, idx, n1, n2, n3):
    kg = jnp.fft.fftn((k * ph[None, :]).reshape((k.shape[0], n1, n2, n3)), axes=(-3, -2, -1)).reshape(k.shape[0], -1)
    return jnp.take(kg, idx, axis=1).T


def _fft_sphere_jit(k, ph, idx, grid):
    return _fft_sphere_dev(k, ph, idx, *[int(g) for g in grid])


@jax.jit
def _fit_core(khat, gram, vq, live):
    """eigh of the Gram, KU = K^ U (pad slots zeroed), column norms and W = KU^dagger v KU."""
    w, u = jnp.linalg.eigh(gram)
    ku = (khat * live[:, None]) @ u
    n2 = jnp.sum(jnp.abs(ku) ** 2, axis=0)
    wmat = (jnp.conj(ku.T) * vq[None, :]) @ ku
    return w, u, n2, wmat


@jax.jit
def _vmat_cut(w, u, n2, wmat, rcond):
    keep = w > rcond * w[-1]
    winv = jnp.where(keep, 1.0 / jnp.where(keep, w, 1.0), 0.0)
    uw = u * winv[None, :]
    return (uw @ wmat) @ jnp.conj(uw.T), jnp.sum(n2 * winv), jnp.sum(keep)


@jax.jit
def _isdf_sx(xl_t, xr_v, vmat):
    c = jnp.einsum("tsm,vsm->tvm", jnp.conj(xl_t), xr_v)
    cv = c.reshape(-1, c.shape[-1]) @ vmat.T                       # sum_n V[m, n] c[n] -> index m
    return -jnp.sum((jnp.conj(c) * cv.reshape(c.shape)).real, axis=(1, 2))


@jax.jit
def _gram_kq(xl, xl2, xr, xr2):
    return og._pair_kernel(xl, xl2, xr, xr2)


def _exact_block(left_t, right_v, vq, qph, grid):
    """-(sum_v sum_G v |rho_tv(q+G)|^2) for a block of target bands: (nt,)."""
    if not ON_CPU:
        return np.asarray(og._exact_sx_kq(left_t, right_v, jnp.asarray(vq), jnp.asarray(qph), tuple(grid)))
    import scipy.fft as sf
    rho = np.einsum("tsr,vsr->tvr", np.conj(np.asarray(left_t)), np.asarray(right_v), optimize=True) * qph[None, None, :]
    rg = sf.fftn(rho.reshape(rho.shape[:2] + tuple(grid)), axes=(-3, -2, -1), workers=NTHREADS, overwrite_x=True)
    return -np.einsum("tvg,g->t", (np.abs(rg) ** 2).reshape(rho.shape), vq, optimize=True)


# ─────────────────────────────────────────────────────────────────────────────
# context
# ─────────────────────────────────────────────────────────────────────────────
class NioContext:
    def __init__(self, wfn, nb, nl, nocc=None, tag="nio", cache_dir=CACHE, hold_grid=None, verbose=True):
        t0 = time.time()
        self.wfn = wfn if isinstance(wfn, og.Wfn) else og.Wfn(wfn)
        w = self.wfn
        self.nb, self.nl = int(nb), int(nl)
        self.nocc = w.n_occ() if nocc is None else int(nocc)
        self.tag, self.cache_dir, self.verbose = tag, cache_dir, verbose
        self.hold_grid = ON_CPU if hold_grid is None else hold_grid
        self._grid_cache = {}
        self.store = og.PsiG(w, self.nb)
        self.qs, self.kq = og.kq_table(w)
        self.grid = w.fft_grid
        with h5py.File(w.path, "r") as f:
            ecut = 4.0 * float(f["mf_header/kpoints/ecutwfc"][()])
        ms = [np.fft.fftfreq(n, 1.0 / n) for n in self.grid]
        gbox = np.stack(np.meshgrid(*ms, indexing="ij"), -1).reshape(-1, 3)
        pts = og.grid_points(self.grid)
        sph, vq, qph = [], [], []
        for q in self.qs:
            k2 = np.sum(((gbox + q[None, :]) @ w.bvec) ** 2, axis=1)
            idx = np.flatnonzero(k2 <= ecut * (1 + 1e-9))
            sph.append(idx)
            vq.append(og.coulomb_box(w, q)[idx])
            qph.append(np.exp(-2j * np.pi * (pts @ q)))
        self.ng = ng = max(len(i) for i in sph)
        self.sph = np.zeros((len(sph), ng), np.int32)
        self.vq = np.zeros((len(sph), ng))
        self.live = np.zeros((len(sph), ng))
        for i, (a, b) in enumerate(zip(sph, vq)):
            self.sph[i, :len(a)] = a
            self.vq[i, :len(a)] = b
            self.live[i, :len(a)] = 1.0
        self.qph = np.array(qph)
        if verbose:
            print(f"[nio context] {w.path}: grid {self.grid} nk {w.nk} ns {w.ns} ngk max {int(w.ngk.max())}; windows "
                  f"L 0:{self.nl} R 0:{self.nb} occ {self.nocc}; pair sphere {ng} of {w.n_r}; psi(G) loaded "
                  f"{time.time() - t0:.1f} s", flush=True)
        self._reference()

    # ── wavefunctions ────────────────────────────────────────────────────────────────────────────────────
    def psi_points(self, pts):
        return og.psi_at_points(self.store, pts)

    def psi_grid_k(self, ik):
        """psi of the right window at one k on the FFT grid, (nb, ns, n_r)."""
        if ik in self._grid_cache:
            return self._grid_cache[ik]
        p = og._psi_grid_one(self.store.c[ik], self.store.g[ik], self.store.k[ik], self.grid)
        if self.hold_grid:
            self._grid_cache[ik] = p
        return p

    # ── point-independent reference, cached ──────────────────────────────────────────────────────────────
    def _reference(self):
        w = self.wfn
        os.makedirs(self.cache_dir, exist_ok=True)
        st = os.stat(w.path)
        sig = f"{w.path}|{st.st_size}|{int(st.st_mtime)}"
        f_pair = os.path.join(self.cache_dir, f"pair_{self.tag}_nl{self.nl}_nb{self.nb}.npz")
        f_sx = os.path.join(self.cache_dir, f"sx_exact_{self.tag}_nl{self.nl}_nocc{self.nocc}.npz")
        have_pair = os.path.isfile(f_pair) and str(np.load(f_pair)["sig"]) == sig
        have_sx = os.path.isfile(f_sx) and str(np.load(f_sx)["sig"]) == sig
        nkeep = max(self.nl, self.nocc)
        if not (have_pair and have_sx):
            t0 = time.time()
            dl, dr, small = [], [], []
            for ik in range(w.nk):
                p = self.psi_grid_k(ik)
                dl.append(np.asarray(_dens(p[:self.nl])))
                dr.append(np.asarray(_dens(p)))
                if not have_sx:
                    small.append(np.asarray(p[:nkeep]))
                del p
            if not have_pair:
                znorm = np.zeros(len(self.qs))
                for iq in range(len(self.qs)):
                    for ik in range(w.nk):
                        znorm[iq] += float(np.sum((np.conj(dl[ik]) * dr[int(self.kq[iq, ik])]).real))
                weight0 = sum(np.sum((np.conj(dl[ik]) * dr[ik]).real, axis=(0, 1)) for ik in range(w.nk))
                tmp = f_pair + f".{os.getpid()}.tmp.npz"
                np.savez(tmp, sig=sig, znorm=znorm, weight0=weight0)
                os.replace(tmp, f_pair)
                if self.verbose:
                    print(f"[nio context] pair norms and q = 0 Gram diagonal: {time.time() - t0:.1f} s -> {f_pair}", flush=True)
            if not have_sx:
                t1 = time.time()
                sx = np.zeros((w.nk, self.nl))
                tb = 16
                for iq, q in enumerate(self.qs):
                    vq = og.coulomb_box(w, q)
                    for ik in range(w.nk):
                        kp = int(self.kq[iq, ik])
                        for b0 in range(0, self.nl, tb):
                            sx[ik, b0:b0 + tb] += _exact_block(small[ik][b0:min(b0 + tb, self.nl)], small[kp][:self.nocc],
                                                               vq, self.qph[iq], self.grid)
                    if self.verbose:
                        print(f"[nio context] exact exchange q {iq + 1}/{len(self.qs)}: {time.time() - t1:.1f} s", flush=True)
                sx = sx * og.HA_EV / (w.nk * w.vol)
                tmp = f_sx + f".{os.getpid()}.tmp.npz"
                np.savez(tmp, sig=sig, sx_exact=sx, seconds=time.time() - t1)
                os.replace(tmp, f_sx)
                if self.verbose:
                    print(f"[nio context] exact exchange of bands 0:{self.nl} (occupied 0:{self.nocc}): "
                          f"{time.time() - t1:.1f} s -> {f_sx}", flush=True)
        zp = np.load(f_pair)
        self.znorm, self.weight0 = zp["znorm"], zp["weight0"]
        self.sx_exact = np.load(f_sx)["sx_exact"]
        self.ref_files = (f_pair, f_sx)


# ─────────────────────────────────────────────────────────────────────────────
# the metric
# ─────────────────────────────────────────────────────────────────────────────
def metrics(ctx: NioContext, pts, rconds=(1e-13, 1e-8), tile=64, budget_gb=36.0, x_mu=None, verbose=False):
    """ISDF fit on the points ``pts (M, 3)`` at every q and its exchange error against the exact pair densities.

    Returns the keys of ``og.isdf_metrics`` at ``rconds[0]`` (``cond``, ``resid``, ``rank``, ``sx``, ``rms``,
    ``max``, ``gram0``) and ``cuts[rcond] = dict(resid, rank, sx, err (nk, nl) in meV)`` for every cut."""
    t0 = time.time()
    w, nl, nocc, nb = ctx.wfn, ctx.nl, ctx.nocc, ctx.nb
    ns, nk, n_r = w.ns, w.nk, w.n_r
    if x_mu is None:
        x_mu = ctx.psi_points(pts)                                                # (nk, nb, ns, M)
    m = x_mu.shape[-1]
    nq = len(ctx.qs)
    per_q = ctx.ng * m * 16 / 1024.0 ** 3
    q_per_pass = int(max(1, min(nq, budget_gb // per_q)))
    passes = [list(range(i, min(i + q_per_pass, nq))) for i in range(0, nq, q_per_pass)]
    sx = {rc: np.zeros((nk, nl)) for rc in rconds}
    resid = {rc: np.zeros(nq) for rc in rconds}
    rank = {rc: np.zeros(nq, int) for rc in rconds}
    cond = np.zeros(nq)
    gram0 = None
    tt = dict(gemm=0.0, prod_fft=0.0, fit=0.0, sx=0.0)
    for qlist in passes:
        cols = {iq: [] for iq in qlist}
        sph = {iq: jnp.asarray(ctx.sph[iq]) for iq in qlist}
        qph = {iq: jnp.asarray(ctx.qph[iq]) for iq in qlist}
        for m0 in range(0, m, tile):
            t1 = time.time()
            xt = x_mu[..., m0:m0 + tile]
            nt = xt.shape[-1]
            if nt < tile:
                xt = jnp.pad(xt, ((0, 0),) * 3 + ((0, tile - nt),))
            al, ar = [], []
            for ik in range(nk):
                p = ctx.psi_grid_k(ik).reshape(nb, ns * n_r)
                xc = jnp.conj(jnp.transpose(xt[ik], (1, 2, 0))).reshape(ns * tile, nb)     # [(s' mu), n]
                ar.append(_gemm(xc, p))                                                    # [(s' mu), (s r)]
                al.append(_gemm(xc[:, :nl], p[:nl]))
                del p
            ar[-1].block_until_ready()
            t2 = time.time()
            for iq in qlist:
                k = 0.0
                for ik in range(nk):
                    k = k + _spin_prod(al[ik], ar[int(ctx.kq[iq, ik])], ns)
                cols[iq].append(_fft_sphere(k, qph[iq], sph[iq], ctx.grid)[:, :nt])
            cols[qlist[-1]][-1].block_until_ready()
            del al, ar
            tt["gemm"] += t2 - t1
            tt["prod_fft"] += time.time() - t2
        for iq in qlist:
            t1 = time.time()
            khat = jnp.concatenate(cols[iq], axis=1)
            cols[iq] = None
            gram = 0.0
            for ik in range(nk):
                kp = int(ctx.kq[iq, ik])
                gram = gram + _gram_kq(x_mu[ik, :nl], x_mu[ik, :nl], x_mu[kp], x_mu[kp])
            if iq == 0:
                gram0 = np.asarray(gram)
            ev, u, n2, wmat = _fit_core(khat, gram, jnp.asarray(ctx.vq[iq]), jnp.asarray(ctx.live[iq]))
            del khat
            evn = np.asarray(ev)
            cond[iq] = float(evn[-1] / max(evn[0], 1e-300))
            tt["fit"] += time.time() - t1
            t1 = time.time()
            for rc in rconds:
                vmat, captured, nkeep = _vmat_cut(ev, u, n2, wmat, rc)
                rank[rc][iq] = int(nkeep)
                resid[rc][iq] = float(1.0 - captured / n_r / ctx.znorm[iq])
                for ik in range(nk):
                    kp = int(ctx.kq[iq, ik])
                    sx[rc][ik] += np.asarray(_isdf_sx(x_mu[ik, :nl], x_mu[kp, :nocc], vmat))
            tt["sx"] += time.time() - t1
            del u, wmat
            if verbose:
                print(f"    q {iq}: cond {cond[iq]:.2e} rank {[int(rank[rc][iq]) for rc in rconds]} "
                      f"({time.time() - t0:.0f} s)", flush=True)
    cuts = {}
    for rc in rconds:
        s = sx[rc] * og.HA_EV / (nk * w.vol)
        cuts[rc] = dict(resid=resid[rc], rank=rank[rc], sx=s, err=(s - ctx.sx_exact) * 1e3)
    e0 = cuts[rconds[0]]["err"]
    return dict(n=m, cond=cond, resid=resid[rconds[0]], rank=rank[rconds[0]], sx=cuts[rconds[0]]["sx"],
                rms=float(np.sqrt(np.mean(e0 ** 2))), max=float(np.max(np.abs(e0))), gram0=gram0, cuts=cuts,
                seconds=time.time() - t0, timing=tt, passes=len(passes), tile=tile)


# ─────────────────────────────────────────────────────────────────────────────
# symmetry receipts
# ─────────────────────────────────────────────────────────────────────────────
def k_stars(wfn, sym, nl, tol_ry=3e-3 / 13.605693):
    """Classes of k related by the decorated-atom space group (and k -> -k), checked on the band energies:
    a pair whose energies of the bands 0:nl differ by more than ``tol_ry`` (3 meV, the tolerance of the earlier
    lane's a5_nio_symmetry.py: the magnetic order with SOC lowers the true group below the decorated-atom one, and
    the WFN itself is symmetric only to its own convergence) is NOT put in one class.
    Returns ``(label per k, number of geometric pairs rejected by the energy check)``."""
    R, Rinv, tau = sym
    kp = wfn.kpts
    lab = np.arange(wfn.nk)
    rejected = 0
    mats = [np.linalg.inv(np.asarray(a, float)) for a in Rinv] + [np.asarray(a, float) for a in Rinv]
    for a in mats:
        for sign in (1.0, -1.0):
            img = sign * (kp @ a)
            for ik in range(wfn.nk):
                d = kp - img[ik][None, :]
                hit = np.where(np.max(np.abs(d - np.round(d)), axis=1) < 1e-6)[0]
                if hit.size != 1 or hit[0] == ik:
                    continue
                j = int(hit[0])
                if np.max(np.abs(wfn.el[ik, :nl] - wfn.el[j, :nl])) > tol_ry:
                    rejected += 1
                    continue
                lo, hi = min(lab[ik], lab[j]), max(lab[ik], lab[j])
                lab[lab == hi] = lo
    return lab, rejected


def multiplets(e, tol_ry=1e-5):
    """Runs of degenerate bands: list of (b0, b1)."""
    out, b0 = [], 0
    for b in range(1, len(e) + 1):
        if b == len(e) or e[b] - e[b - 1] > tol_ry:
            out.append((b0, b))
            b0 = b
    return out


def symmetry_spread(wfn, err, lab, b_lo=0, tol_k_ry=3e-3 / 13.605693):
    """Symmetry-breaking receipts of an error table ``err (nk, nl)`` (meV), bands ``b_lo:``:
    ``multiplet``: largest spread inside a degenerate multiplet (DFT energies within 1e-5 Ry, as exp_common);
    ``equiv_k``: largest difference of the multiplet-mean error (multiplets: DFT energies within 3 meV) between
    symmetry-equivalent k."""
    nl = err.shape[1]
    worst_m, worst_k = 0.0, 0.0
    for ik in range(wfn.nk):
        for b0, b1 in multiplets(wfn.el[ik, :nl]):
            if b1 - b0 > 1 and b0 >= b_lo:
                worst_m = max(worst_m, float(np.ptp(err[ik, b0:b1])))
    for c in np.unique(lab):
        ks = np.flatnonzero(lab == c)
        if len(ks) < 2:
            continue
        for b0, b1 in multiplets(wfn.el[ks[0], :nl], tol_k_ry):          # 3 meV, as a5_nio_symmetry.py
            if b0 < b_lo:
                continue
            means = [float(np.mean(err[k, b0:b1])) for k in ks]
            worst_k = max(worst_k, float(np.ptp(means)))
    return dict(multiplet=worst_m, equiv_k=worst_k)


def closed_ops(pts, sym, avec):
    # periodic k-d tree in fractional coordinates (og.point_permutations is M^2 x 27 images: 4 min at 2112 points);
    # tolerance 1e-8 fractional (about 1e-7 bohr, as og)
    from scipy.spatial import cKDTree
    R, Rinv, tau = sym
    p = np.mod(np.asarray(pts, float), 1.0)
    p[p >= 1.0] = 0.0
    tree = cKDTree(p, boxsize=1.0)
    n = 0
    for s in range(len(Rinv)):
        img = np.mod(p @ np.asarray(Rinv[s]).T + np.asarray(tau[s]), 1.0)
        img[img >= 1.0] = 0.0
        n += bool(np.all(np.isfinite(tree.query(img, distance_upper_bound=1e-8)[0])))
    return n


def nearest_pair_bohr(pts, avec):
    """Nearest pair distance with periodic images (27 cells), k-d tree."""
    from scipy.spatial import cKDTree
    p = np.mod(np.asarray(pts, float), 1.0)
    sh = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    allp = (p[None] + sh[:, None]).reshape(-1, 3) @ np.asarray(avec)
    d = cKDTree(allp).query(p @ np.asarray(avec), k=2)[0][:, 1]
    return float(d.min())


def summarise(ctx, m, sym=None, klab=None, pts=None):
    """Flat JSON-able row from ``metrics`` output: the three band groups at every cut, receipts."""
    w = ctx.wfn
    row = dict(n=int(m["n"]), nl=ctx.nl, nb=ctx.nb, nocc=ctx.nocc, cond_max=float(m["cond"].max()),
               cond_gmean=float(np.exp(np.mean(np.log(m["cond"])))), cond_q=[float(x) for x in m["cond"]],
               seconds=m["seconds"], timing=m["timing"], passes=m["passes"], tile=m["tile"], mem_gb=peak_mem_gb())
    for rc, c in m["cuts"].items():
        key = f"{rc:.0e}".replace("-", "m")                                   # 1e-13 -> "1em13"
        d = dict(rank_min=int(c["rank"].min()), rank_max=int(c["rank"].max()), rank_q=[int(x) for x in c["rank"]],
                 resid_mean=float(c["resid"].mean()), resid_max=float(c["resid"].max()),
                 resid_q=[float(x) for x in c["resid"]])
        for g, b0 in GROUPS.items():
            e = c["err"][:, b0:]
            d[f"rms_{g}"] = float(np.sqrt(np.mean(e ** 2))) if e.size else float("nan")
            d[f"max_{g}"] = float(np.max(np.abs(e))) if e.size else float("nan")
            d[f"mean_{g}"] = float(np.mean(e)) if e.size else float("nan")
            if klab is not None and e.size:
                sp = symmetry_spread(w, c["err"], klab, b0)
                d[f"spread_multiplet_{g}"], d[f"spread_equiv_k_{g}"] = sp["multiplet"], sp["equiv_k"]
        row[key] = d
    first = list(m["cuts"])[0]
    k0 = f"{first:.0e}".replace("-", "m")
    row.update(rms=row[k0]["rms_all"], max=row[k0]["max_all"], resid_mean=row[k0]["resid_mean"],
               resid_max=row[k0]["resid_max"])
    if sym is not None and pts is not None:
        row["closed"] = closed_ops(pts, sym, w.avec)
        row["n_sym"] = int(len(sym[0]))
        g = np.asarray(ctx.grid)
        x = np.asarray(pts) * g
        row["on_grid"] = bool(np.abs(x - np.rint(x)).max() < 1e-6)
        row["dmin_ang"] = nearest_pair_bohr(pts, w.avec) * og.BOHR_ANG
    return row


# ─────────────────────────────────────────────────────────────────────────────
# exp_common.Setup for NiO
# ─────────────────────────────────────────────────────────────────────────────
def _setup_base():
    import exp_common as ec
    return ec.Setup


class NioSetup:
    """``exp_common.Setup`` for a large cell: same method names (``select_sym``, ``select_ns``, ``pool_sym``,
    ``pool_ns``, ``reps``, ``lloyd_ns``, ``record``, ``closed_ops``, ``on_grid``, ``dist_to_atom``, ``weight_at``,
    ``multiplet_spread``) and attributes (``w``, ``nl``, ``nb``, ``nocc``, ``sym``, ``n_sym``, ``ctx``, ``weight``,
    ``h``, ``grid``, ``q_subset``, ``offsets``).  ``ctx`` is a ``NioContext`` (no ``psi_r``); ``record`` uses
    ``nio_lib.metrics`` and adds the band-group and symmetry receipts."""

    def __init__(self, name="nio", wfn=None, nl=64, nb=606, q_subset=None, tag=None, **kw):
        import select_lib as sl
        self.name = name
        self.w = w = og.Wfn(wfn or os.environ.get("OFFGRID_WFN_NIO", NIO_WFN))
        self.nl, self.nb = int(nl), int(nb)
        self.ctx = NioContext(w, self.nb, self.nl, tag=tag or name, **kw)
        self.nocc = self.ctx.nocc
        self.sym = w.space_group()
        self.n_sym = len(self.sym[0])
        self.weight = sl.kmeans_weight(self.ctx, sym=self.sym)
        self.h = sl.grid_spacing(w)
        self.grid = np.asarray(w.fft_grid)
        self.q_subset = q_subset
        self.offsets = og.min_image_offsets(w.avec)
        self.klab, self.k_rejected = k_stars(w, self.sym, self.nl)

    def __getattr__(self, name):                                   # the selection and geometry methods of Setup
        base = _setup_base()
        if name.startswith("__") or not hasattr(base, name):
            raise AttributeError(name)
        return getattr(base, name).__get__(self, type(self))

    def record(self, rows, out, arm, n_c, seed, pts, extra=None, tile=64, verbose=True, **kw):
        t0 = time.time()
        pts = np.asarray(pts)
        m = metrics(self.ctx, pts, tile=tile, **kw)
        row = dict(crystal=self.name, arm=arm, n_req=int(n_c), seed=int(seed),
                   **summarise(self.ctx, m, self.sym, self.klab, pts), **(extra or {}))
        row["spread_multiplet"] = row["1em13"].get("spread_multiplet_all", float("nan"))
        rows.append(row)
        if verbose:
            a, b = row["1em13"], row.get("1em08", row["1em13"])
            print(f"  {self.name:3s} {arm:22s} N {n_c:5d} seed {seed} n {row['n']:5d} closed {row['closed']:2d}/{self.n_sym} "
                  f"grid {int(row['on_grid'])} | cut 1e-13: Sx rms all {a['rms_all']:9.3f} b17+ {a['rms_b17']:9.3f} "
                  f"b33+ {a['rms_b33']:9.3f} meV resid {a['resid_mean']:.3e} rank {a['rank_min']}-{a['rank_max']} | "
                  f"cut 1e-8: {b['rms_all']:9.3f} {b['rms_b17']:9.3f} {b['rms_b33']:9.3f} meV rank {b['rank_min']}-{b['rank_max']} "
                  f"| cond {row['cond_max']:.2e} spread k {a.get('spread_equiv_k_all', float('nan')):.2e} mult "
                  f"{a.get('spread_multiplet_all', float('nan')):.2e} meV ({time.time() - t0:.1f} s, {row['mem_gb']})", flush=True)
        if out:
            json.dump(dict(meta=dict(crystal=self.name, wfn=self.w.path, nl=self.nl, nb=self.nb, nocc=self.nocc,
                                     grid=[int(x) for x in self.grid], n_sym=self.n_sym, h_ang=self.h * og.BOHR_ANG,
                                     k_classes=[int(x) for x in self.klab], k_pairs_rejected=int(self.k_rejected),
                                     reference=list(self.ctx.ref_files)), rows=rows),
                      open(out + ".tmp", "w"), indent=1, default=float)
            os.replace(out + ".tmp", out)
        return row
