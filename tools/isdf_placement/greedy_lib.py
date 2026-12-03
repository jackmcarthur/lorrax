"""Greedy / exchange selection of ISDF interpolation points on the FFT grid (placement campaign, 2026-12-02,
"greedy" lane).  One loop replaces k-means + snap + refill + prune.

Notation of DESIGN.md section 3 and ``offgrid_lib`` (og).  Per q: pair kernel K(a, b) = sum_P rho_P(a)
conj(rho_P(b)) (``og._pair_kernel``), G = K(S, S) on the selected set S, probes p with pair vectors c_p and
b_p(a) = sum_P rho_P(a) c_p[P] at any point a.  Residuals given S:

    s(a)    = K(a, a) - K(a, S) G^-1 K(S, a)                  pivot (what the production prune maximises, q = 0)
    e_p(a)  = b_p(a) - K(a, S) G^-1 b_p(S)                    residual of probe p's fitted pair density at a
    gain(a) = sum_q sum_p |e_p,q(a)|^2 / s_q(a)               rise of the covered probe trace when a is added
    gain(O) = sum_q tr[S_OO^-1 E_O E_O^dagger]                the same for a block O (an orbit), exact

Candidates are blocks of FFT-grid points: family ``sym`` = every orbit of the grid under the space group (all
multiplicities), family ``ns`` = every single grid point.  Only one representative row per candidate is
tracked (``E (nq, n_cand, n_probe)``, ``s (nq, n_cand)``): for an orbit-closed S and a q set closed under the
point group the one-point gain is the same at every image, so the representative screens the orbit; the exact
block gain is evaluated for the ``k_exact`` best.  Admitting a block costs one kernel block K(T, O), a
triangular solve against the Cholesky factor of G and a rank-|O| update of E.  Removing a block (exchange pass)
uses G^-1:  cost(O) = sum_q tr[H^-1 a_O a_O^dagger], H = (G^-1)_OO, a = G^-1 b(S), and the rank-|O| update
E += K(T, S) (G^-1)_{.O} H^-1 a_O.  A ridge ``lam = lam_rel * mean K(a, a)`` is added to the diagonal of G.

Probe objects need: ``qs`` (indices into ctx.qs), ``n_p``, ``norm2 (nq,)`` = sum_p |c_p|^2 and
``b(x) -> (nq, M, n_p)`` for psi at M points ``x (nk, nb, ns, M)``.
  UnitProbes     b_p = K(., t_p), t_p a uniform sample of grid points: unit-weight I-optimal greedy (objective J)
  CoulombProbes  c_p = Z^dagger w_p with covariance v_q (convention and layout of ``place_lib.Probes.c``;
                 ``CoulombProbes.from_c`` wraps such an array): Coulomb-weighted greedy (objective J_v);
                 ``occ_only`` keeps the right bands n < nocc (the pairs that enter the exchange).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import scipy.linalg as sla
import jax
import jax.numpy as jnp

import offgrid_lib as og


# ── candidates ───────────────────────────────────────────────────────────────────────────────────────────
def grid_orbits(grid, sym):
    """Every orbit of the FFT grid under the space group: list of sorted flat (C order) index arrays; the
    representative is the first (smallest) index."""
    R, Rinv, tau = sym
    g = np.asarray(grid, np.int64)
    n = np.stack(np.meshgrid(*[np.arange(x) for x in g], indexing="ij"), -1).reshape(-1, 3)
    tg = np.asarray(tau) * g
    ri = np.rint(np.asarray(Rinv)).astype(np.int64)
    assert np.abs(tg - np.rint(tg)).max() < 1e-6 and np.abs(np.asarray(Rinv) - ri).max() < 1e-9, \
        "the FFT grid is not invariant under the space group"
    tg = np.rint(tg).astype(np.int64)
    imgs = np.empty((len(ri), len(n)), np.int64)
    for s in range(len(ri)):
        m = (n @ ri[s].T + tg[s]) % g
        imgs[s] = (m[:, 0] * g[1] + m[:, 1]) * g[2] + m[:, 2]
    reps = np.unique(imgs.min(axis=0))
    return [np.unique(imgs[:, r]) for r in reps]


def grid_singles(n_r):
    return [np.array([i]) for i in range(n_r)]


def frac(idx, grid):
    g = np.asarray(grid)
    return np.stack(np.unravel_index(np.asarray(idx), tuple(g)), -1) / g.astype(float)


# ── kernels ──────────────────────────────────────────────────────────────────────────────────────────────
@jax.jit
def flat(x):
    """psi at points (nk, nb, ns, M) -> (nk, ns * M, nb), row index (s, mu)."""
    nk, nb, ns, m = x.shape
    return jnp.transpose(x, (0, 2, 3, 1)).reshape(nk, ns * m, nb)


@partial(jax.jit, static_argnames=("nl", "ns"))
def kern(fa, xo, kq_sel, nl, ns):
    """K_q(a, o) for row points given flat (``fa (nk, ns * A, nb)``) and column points ``xo (nk, nb, ns, m)``:
    (nq, A, m).  Same as og._pair_kernel summed over k with the right window at [k + q]."""
    nk, nb, _, m = xo.shape
    na = fa.shape[1] // ns
    gl = fa[:, :, :nl] @ jnp.conj(xo[:, :nl].reshape(nk, nl, ns * m))
    gr = fa @ jnp.conj(xo.reshape(nk, nb, ns * m))

    def one_q(kq_row):
        return jnp.sum((jnp.conj(gl) * gr[kq_row]).reshape(nk, ns, na, ns, m), axis=(0, 1, 3))

    return jax.lax.map(one_q, kq_sel)


def kern_diag(ctx, x, qs):
    """K_q(a, a), (nq, M)."""
    kq = np.asarray(ctx.kq)
    out = []
    for iq in qs:
        d = 0.0
        for ik in range(x.shape[0]):
            d = d + og._pair_diag(x[ik, :ctx.nl], x[int(kq[iq, ik])])
        out.append(np.asarray(d))
    return np.array(out)


# ── probes ───────────────────────────────────────────────────────────────────────────────────────────────
class UnitProbes:
    """Unit weight: probes are delta functions at ``n_p`` grid points drawn uniformly (seeded)."""

    def __init__(self, ctx, n_p=1000, seed=0, qs=None, tile=100):
        self.ctx, self.n_p, self.tile = ctx, int(n_p), tile
        self.qs = list(range(len(ctx.qs))) if qs is None else list(qs)
        self.kq_sel = jnp.asarray(np.asarray(ctx.kq)[self.qs])
        rng = np.random.default_rng(int(seed) + 4242)
        self.idx = np.sort(rng.choice(ctx.wfn.n_r, self.n_p, replace=False))
        self.x = ctx.psi_r[..., self.idx]
        self.norm2 = kern_diag(ctx, self.x, self.qs).sum(axis=1)
        self.name = "unit"

    def b(self, x):
        fa = flat(x)
        nl, ns = self.ctx.nl, self.ctx.wfn.ns
        out = [np.asarray(kern(fa, self.x[..., p0:p0 + self.tile], self.kq_sel, nl, ns))
               for p0 in range(0, self.n_p, self.tile)]
        return np.concatenate(out, axis=2)


@jax.jit
def _coul_project(al, br, w):
    """a[p, m, n] = sum_{s r} al[m, s, r] w[p, r] br[n, s, r] as one GEMM."""
    p, nl = w.shape[0], al.shape[0]
    x = (al[None] * w[:, None, None, :]).reshape(p * nl, -1)
    return (x @ br.reshape(br.shape[0], -1).T).reshape(p, nl, br.shape[0])


@partial(jax.jit, static_argnames=("nl",))
def _coul_b(fa, c, kq_sel, nl):
    """b[q, x, p] = sum_k sum_mn conj(fa[k, x, m]) c[q, p, k, m, n] fa[kq, x, n] (x = (s, mu), s not summed)."""
    nk, nx, nb = fa.shape

    def one_q(args):
        kq_row, cq = args                                                        # cq (P, nk, nl, nb)

        def add(acc, ik):
            cm = jnp.transpose(cq[:, ik], (1, 0, 2)).reshape(nl, -1)             # (nl, P nb)
            t = (jnp.conj(fa[ik, :, :nl]) @ cm).reshape(nx, -1, nb)
            return acc + jnp.einsum("xpn,xn->xp", t, fa[kq_row[ik]]), None

        acc, _ = jax.lax.scan(add, jnp.zeros((nx, cq.shape[0]), fa.dtype), jnp.arange(nk))
        return acc

    return jax.lax.map(one_q, (kq_sel, c))


class CoulombProbes:
    """Coulomb-coloured probes.  ``n_det`` deterministic probes per q (unit vectors on the largest v_q(G), the
    head first at q = 0) and ``n_rand`` random-phase probes on the rest of the pair sphere, scaled so that
    sum_p c_p c_p^dagger estimates V_q.  ``c (nq, P, nk, nl, nb)`` as ``place_lib.Probes.c``."""

    def __init__(self, ctx, n_det=64, n_rand=192, seed=0, qs=None, occ_only=False, tile=32, c=None, verbose=True):
        t0 = time.time()
        self.ctx = ctx
        self.qs = list(range(len(ctx.qs))) if qs is None else list(qs)
        self.kq_sel = jnp.asarray(np.asarray(ctx.kq)[self.qs])
        nk, nl, nb, n_r = ctx.wfn.nk, ctx.nl, ctx.nb, ctx.wfn.n_r
        if c is None:
            n_p = n_det + n_rand
            rng = np.random.default_rng(int(seed) + 777)
            c = np.zeros((len(self.qs), n_p, nk, nl, nb), complex)
            sph, vq, live = np.asarray(ctx.sph), np.asarray(ctx.vq), np.asarray(ctx.live)
            for j, iq in enumerate(self.qs):
                ok = live[iq] > 0
                idx, v = sph[iq][ok], vq[iq][ok]
                order = np.argsort(-v)
                det, rest = order[:n_det], order[n_det:]
                box = np.zeros((n_p, n_r), complex)
                box[np.arange(len(det)), idx[det]] = np.sqrt(v[det])
                if n_rand:
                    xi = np.exp(2j * np.pi * rng.random((n_rand, len(rest))))
                    box[n_det:, idx[rest]] = np.conj(xi) * np.sqrt(v[rest])[None, :] / np.sqrt(n_rand)
                # sum_G box[G] rho^(G) = sum_r rho(r) qph(r) fftn(box)(r)
                w = np.fft.fftn(box.reshape((n_p,) + tuple(ctx.grid)), axes=(1, 2, 3)).reshape(n_p, n_r)
                w = w * np.asarray(ctx.qph[iq])[None, :]
                for ik in range(nk):
                    al, br = jnp.conj(ctx.psi_r[ik, :nl]), ctx.psi_r[int(ctx.kq[iq, ik])]
                    for p0 in range(0, n_p, tile):
                        a = _coul_project(al, br, jnp.asarray(w[p0:p0 + tile]))
                        c[j, p0:p0 + tile, ik] = np.conj(np.asarray(a))
        c = np.array(c)
        if occ_only:
            c[..., ctx.nocc:] = 0.0
        self.c = jnp.asarray(c)
        self.n_p = c.shape[1]
        self.norm2 = np.sum(np.abs(c) ** 2, axis=(1, 2, 3, 4))
        self.name = "coul_occ" if occ_only else "coul"
        if verbose:
            print(f"[coulomb probes] {self.n_p} per q, {len(self.qs)} q, occ_only {occ_only}: "
                  f"{time.time() - t0:.1f} s", flush=True)

    @classmethod
    def from_c(cls, ctx, c, qs=None, occ_only=False):
        return cls(ctx, qs=qs, c=np.asarray(c), occ_only=occ_only, verbose=False)

    def b(self, x, chunk=2048):
        nl, ns, m = self.ctx.nl, self.ctx.wfn.ns, x.shape[-1]
        out = []
        for m0 in range(0, m, chunk):
            xc = x[..., m0:m0 + chunk]
            mc = xc.shape[-1]
            if m > chunk and mc < chunk:
                xc = jnp.pad(xc, ((0, 0),) * 3 + ((0, chunk - mc),))
            bb = np.asarray(_coul_b(flat(xc), self.c, self.kq_sel, nl))           # (nq, ns * M, P)
            bb = bb.reshape(bb.shape[0], ns, -1, bb.shape[-1]).sum(axis=1)
            out.append(bb[:, :mc])
        return np.concatenate(out, axis=1)


class MixProbes:
    """Concatenation of probe sets, each scaled to unit total weight and then by 1 / len: the gain is the mean of
    the fractional gains of the parts."""

    def __init__(self, parts):
        self.parts, self.qs = parts, parts[0].qs
        self.scale = [1.0 / np.sqrt(len(parts) * float(np.sum(p.norm2))) for p in parts]
        self.n_p = sum(p.n_p for p in parts)
        self.norm2 = np.sum([np.asarray(p.norm2) * sc ** 2 for p, sc in zip(parts, self.scale)], axis=0)
        self.name = "+".join(p.name for p in parts)

    def b(self, x):
        return np.concatenate([p.b(x) * sc for p, sc in zip(self.parts, self.scale)], axis=2)


# ── the greedy / exchange state ──────────────────────────────────────────────────────────────────────────
class Greedy:
    """crit: "gain" (probe gain) or "piv" (largest pivot at the first q, the production rule).
    mode: "per_point" (block gain per point added) or "total" (block gain; needs the count budget)."""

    def __init__(self, ctx, members, probes, cap, crit="gain", mode="per_point", k_exact=8, lam_rel=1e-11,
                 threads=8, verbose=True, s_floor=0.0):
        t0 = time.time()
        self.s_floor = float(s_floor)
        self.ctx, self.probes, self.crit, self.mode, self.verbose = ctx, probes, crit, mode, verbose
        self.members = [np.asarray(m) for m in members]
        self.sizes = np.array([len(m) for m in self.members])
        self.m_max = int(self.sizes.max())
        self.k_exact = int(k_exact) if (crit == "gain" and self.m_max > 1) else 1
        self.n_t = len(self.members)
        self.qs = list(probes.qs)
        self.nq, self.n_p = len(self.qs), probes.n_p
        self.kq_sel = jnp.asarray(np.asarray(ctx.kq)[self.qs])
        self.nl, self.ns = ctx.nl, ctx.wfn.ns
        self.cap = int(cap)
        reps = np.array([m[0] for m in self.members])
        x_t = ctx.psi_r if (self.n_t == ctx.wfn.n_r and np.array_equal(reps, np.arange(self.n_t))) \
            else ctx.psi_r[..., reps]
        self.f_t = flat(x_t)
        self.d_t = kern_diag(ctx, x_t, self.qs)                                   # (nq, n_t)
        self.lam = lam_rel * self.d_t.mean(axis=1)
        self.s = self.d_t.copy()
        self.E = np.ascontiguousarray(probes.b(x_t))                              # (nq, n_t, n_p)
        self.esq = np.sum(np.abs(self.E) ** 2, axis=2)
        self.total = float(np.sum(probes.norm2))
        nk, nb = ctx.wfn.nk, ctx.nb
        self.KT = np.zeros((self.nq, self.n_t, self.cap), complex)
        self.G = np.zeros((self.nq, self.cap, self.cap), complex)
        self.L = np.zeros((self.nq, self.cap, self.cap), complex)
        self.BS = np.zeros((self.nq, self.cap, self.n_p), complex)
        self.xS = np.zeros((nk, nb, self.ns, self.cap), complex)
        self.sel_idx = np.zeros(self.cap, np.int64)                               # flat grid index per point
        self.sel_c = np.full(self.cap, -1, np.int64)                              # candidate id per point
        self.n = 0
        self.order = []                                                           # candidate ids, admission order
        self.selected = np.zeros(self.n_t, bool)
        self.cov = 0.0
        self.hist = []                                                            # (cand, n after, J after)
        self.pool = ThreadPoolExecutor(max_workers=max(1, min(self.nq, threads)))
        self._ginv = None
        self.t_admit, self.n_admit, self.n_exch = 0.0, 0, 0
        if verbose:
            print(f"[greedy] {self.n_t} candidates (sizes {dict(zip(*np.unique(self.sizes, return_counts=True)))}), "
                  f"{self.n_p} {probes.name} probes, {self.nq} q, crit {crit}/{mode}: init {time.time() - t0:.1f} s",
                  flush=True)

    # ── objective ──
    def j(self):
        return 1.0 - self.cov / self.total

    def points(self, order=None):
        """(fractional points, orbit ids) of the current set, or of a list of candidate ids."""
        order = self.order if order is None else order
        idx = np.concatenate([self.members[o] for o in order])
        oid = np.concatenate([np.full(len(self.members[o]), i) for i, o in enumerate(order)])
        return frac(idx, self.ctx.grid), oid

    def prefix(self, n_max):
        """Longest prefix of the admission order with at most ``n_max`` points."""
        c = np.cumsum(self.sizes[self.order])
        return self.order[:int(np.searchsorted(c, n_max, side="right"))]

    # ── screening ──
    def screen(self, room):
        if self.crit == "piv":
            sc = self.s[0].copy()
        else:
            # s_floor: candidates whose pivot is below s_floor of their diagonal (nearly dependent on the set)
            # have their gain damped; without it an exhausted probe residual admits numerically dependent points
            sc = np.sum(self.esq / (np.maximum(self.s, self.s_floor * self.d_t) + self.lam[:, None]), axis=0)
            if self.mode == "total":
                sc = sc * self.sizes
        sc[self.selected | (self.sizes > room)] = -np.inf
        return sc

    def _chol(self, a, lam):
        for boost in (0.0, 1e1, 1e3, 1e5, 1e7):
            try:
                return sla.cholesky(a + boost * lam * np.eye(len(a)), lower=True)
            except sla.LinAlgError:
                continue
        raise sla.LinAlgError("block not positive definite")

    def evaluate(self, o):
        """Exact block gain of candidate ``o`` and the pieces its admission needs."""
        idx = self.members[o]
        m, n = len(idx), self.n
        pad = np.concatenate([idx, np.zeros(self.m_max - m, np.int64)])
        xo = self.ctx.psi_r[..., pad]
        if m < self.m_max:
            xo = xo * jnp.asarray((np.arange(self.m_max) < m).astype(float))
        fo = flat(xo)
        kso = np.asarray(kern(flat(jnp.asarray(self.xS)), xo, self.kq_sel, self.nl, self.ns))[:, :n, :m]
        koo = np.asarray(kern(fo, xo, self.kq_sel, self.nl, self.ns))[:, :m, :m]
        bo = self.probes.b(xo)[:, :m]
        ev = dict(o=o, m=m, xo=np.asarray(xo)[..., :m], kso=kso, koo=koo, bo=bo, a=[], z=[], c=[], y=[], gain=0.0)
        for q in range(self.nq):
            lq = self.L[q, :n, :n]
            a = sla.solve_triangular(lq, kso[q], lower=True) if n else np.zeros((0, m), complex)
            z = sla.solve_triangular(lq, a, lower=True, trans="C") if n else a
            soo = koo[q] + self.lam[q] * np.eye(m) - np.conj(a.T) @ a
            soo = 0.5 * (soo + np.conj(soo.T))
            c = self._chol(soo, self.lam[q])
            y = sla.solve_triangular(c, bo[q] - np.conj(z.T) @ self.BS[q, :n], lower=True)
            ev["a"].append(a), ev["z"].append(z), ev["c"].append(c), ev["y"].append(y)
            ev["gain"] += float(np.sum(np.abs(y) ** 2))
        return ev

    def _rank_update(self, q, u, v, sign):
        """E[q] += sign * u @ v with the row norms kept current; u (n_t, m), v (m, n_p)."""
        e, vh, vv = self.E[q], np.conj(v.T), v @ np.conj(v.T)
        for i0 in range(0, self.n_t, 4096):
            ech, uch = e[i0:i0 + 4096], u[i0:i0 + 4096]
            mm = ech @ vh
            self.esq[q, i0:i0 + 4096] += (2 * sign * np.sum((uch * np.conj(mm)).real, axis=1)
                                          + np.sum(((uch @ vv) * np.conj(uch)).real, axis=1))
            ech += sign * (uch @ v)
        np.maximum(self.esq[q], 0.0, out=self.esq[q])

    def add(self, ev):
        o, m, n = ev["o"], ev["m"], self.n
        assert n + m <= self.cap and not self.selected[o]
        kto = np.asarray(kern(self.f_t, jnp.asarray(ev["xo"]), self.kq_sel, self.nl, self.ns))

        def one(q):
            sto = kto[q] - self.KT[q, :, :n] @ ev["z"][q]
            lt = np.conj(sla.solve_triangular(ev["c"][q], np.conj(sto.T), lower=True).T)
            self._rank_update(q, lt, ev["y"][q], -1.0)
            self.s[q] -= np.sum(np.abs(lt) ** 2, axis=1)
            self.KT[q, :, n:n + m] = kto[q]
            self.G[q, :n, n:n + m] = ev["kso"][q]
            self.G[q, n:n + m, :n] = np.conj(ev["kso"][q].T)
            self.G[q, n:n + m, n:n + m] = ev["koo"][q] + self.lam[q] * np.eye(m)
            self.L[q, n:n + m, :n] = np.conj(ev["a"][q].T)
            self.L[q, n:n + m, n:n + m] = ev["c"][q]
            self.BS[q, n:n + m] = ev["bo"][q]

        list(self.pool.map(one, range(self.nq)))
        self.xS[..., n:n + m] = ev["xo"]
        self.sel_idx[n:n + m] = self.members[o]
        self.sel_c[n:n + m] = o
        self.n += m
        self.order.append(o)
        self.selected[o] = True
        self.cov += ev["gain"]
        self._ginv = None

    def best(self, room):
        """Best admissible candidate (screen, then exact block gain of the k best): its evaluation or None."""
        sc = self.screen(room)
        top = np.argsort(-sc)[:self.k_exact]
        top = [int(o) for o in top if np.isfinite(sc[o])]
        if not top:
            return None
        evs = [self.evaluate(o) for o in top]
        if self.crit == "piv" or len(evs) == 1:
            return evs[0]
        val = [e["gain"] / (e["m"] if self.mode == "per_point" else 1.0) for e in evs]
        return evs[int(np.argmax(val))]

    def run(self, n_max, log_every=50):
        """Admit candidates while they fit the budget ``n_max``."""
        t0, k0 = time.time(), len(self.order)
        while self.n < n_max:
            ev = self.best(n_max - self.n)
            if ev is None or (self.crit == "gain" and ev["gain"] <= 1e-14 * self.total):
                break
            self.add(ev)
            self.hist.append((ev["o"], self.n, self.j()))
            if self.verbose and len(self.order) % log_every == 0:
                print(f"    greedy: {len(self.order)} blocks, {self.n} points, J {self.j():.4e}, "
                      f"{time.time() - t0:.1f} s", flush=True)
        dt = time.time() - t0
        self.t_admit += dt
        self.n_admit += len(self.order) - k0
        if self.verbose:
            k = max(1, len(self.order) - k0)
            print(f"    greedy -> {self.n} points in {len(self.order)} blocks, J {self.j():.4e}; {dt:.1f} s "
                  f"({1e3 * dt / k:.0f} ms per block)", flush=True)
        return self

    # ── removal / exchange ──
    def ginv(self):
        if self._ginv is None:
            n = self.n

            def one(q):
                li = sla.solve_triangular(self.L[q, :n, :n], np.eye(n), lower=True)
                gi = np.conj(li.T) @ li
                return gi, gi @ self.BS[q, :n]

            self._ginv = list(self.pool.map(one, range(self.nq)))
        return self._ginv

    def removal_costs(self):
        """{candidate id: loss of covered trace when its block is dropped}."""
        gi = self.ginv()
        cost = {}
        for o in self.order:
            cols = np.flatnonzero(self.sel_c[:self.n] == o)
            c = 0.0
            for q in range(self.nq):
                h, al = gi[q][0][np.ix_(cols, cols)], gi[q][1][cols]
                c += float(np.sum((np.conj(al) * np.linalg.solve(h, al)).real))
            cost[o] = c
        return cost

    def remove(self, o):
        gi = self.ginv()
        n = self.n
        cols = np.flatnonzero(self.sel_c[:n] == o)
        m = len(cols)
        perm = list(range(n))
        for jx in sorted(cols.tolist(), reverse=True):
            perm[jx] = perm[-1]
            perm.pop()
        perm = np.array(perm, np.int64)
        moved = np.flatnonzero(perm != np.arange(n - m))
        cost = [0.0] * self.nq

        def one(q):
            ginv, al = gi[q]
            h = ginv[np.ix_(cols, cols)]
            w = self.KT[q, :, :n] @ ginv[:, cols]
            hia = np.linalg.solve(h, al[cols])
            cost[q] = float(np.sum((np.conj(al[cols]) * hia).real))
            self._rank_update(q, w, hia, +1.0)
            self.s[q] += np.sum((np.linalg.solve(h, np.conj(w.T)).T * w).real, axis=1)
            for i in moved:
                self.KT[q, :, i] = self.KT[q, :, perm[i]]
            g = self.G[q, :n, :n][np.ix_(perm, perm)]
            self.G[q, :n - m, :n - m] = g
            self.L[q, :n, :n] = 0.0
            if n - m:
                self.L[q, :n - m, :n - m] = self._chol(0.5 * (g + np.conj(g.T)), self.lam[q])
            self.BS[q, :n - m] = self.BS[q, :n][perm]

        list(self.pool.map(one, range(self.nq)))
        self.xS[..., :n - m] = self.xS[..., :n][..., perm]
        self.sel_idx[:n - m] = self.sel_idx[:n][perm]
        self.sel_c[:n - m] = self.sel_c[:n][perm]
        self.sel_c[n - m:n] = -1
        self.n -= m
        self.order.remove(o)
        self.selected[o] = False
        self.cov -= sum(cost)
        self._ginv = None
        return sum(cost)

    def exchange(self, max_x=40, n_try=3, rel_tol=1e-6):
        """Drop the block whose removal costs least (per point), refill the freed count with the best
        candidates, keep the move when the covered probe trace rises; otherwise undo and try the next block.
        Stops after ``n_try`` failed drops in a row or ``max_x`` exchanges.  Returns the number of exchanges."""
        t0, j0, budget, n_x = time.time(), self.j(), self.n, 0
        while n_x < max_x:
            cost = self.removal_costs()
            cand = sorted(cost, key=lambda o: cost[o] / self.sizes[o])[:n_try]
            improved = False
            for o in cand:
                c = self.remove(o)
                added, gain, same = [], 0.0, False
                while self.n < budget:
                    ev = self.best(budget - self.n)
                    if ev is None or ev["gain"] <= 1e-14 * self.total:
                        break
                    self.add(ev)
                    added.append(ev["o"])
                    gain += ev["gain"]
                    if ev["o"] == o and len(added) == 1:
                        same = True
                        break
                if not same and gain > c * (1.0 + rel_tol):
                    improved = True
                    n_x += 1
                    break
                if not same:                                                     # undo
                    for a in added:
                        self.remove(a)
                    self.add(self.evaluate(o))
            if not improved:
                break
        self.n_exch += n_x
        if self.verbose:
            print(f"    exchange at {self.n} points: {n_x} exchanges, J {j0:.4e} -> {self.j():.4e}, "
                  f"{time.time() - t0:.1f} s", flush=True)
        return n_x

    # ── checks ──
    def selfcheck(self, n_rows=40, seed=0):
        """Tracked residuals of a few candidates against a direct solve; covered trace against its definition."""
        n = self.n
        rng = np.random.default_rng(seed)
        rows = rng.choice(self.n_t, min(n_rows, self.n_t), replace=False)
        err_e = err_s = 0.0
        cov = 0.0
        for q in range(self.nq):
            g = self.G[q, :n, :n]
            sol = np.linalg.solve(g, self.BS[q, :n])
            cov += float(np.sum((np.conj(self.BS[q, :n]) * sol).real))
            kt = self.KT[q, rows, :n]
            x_t = self.ctx.psi_r[..., np.array([self.members[o][0] for o in rows])]
            b_t = self.probes.b(x_t)[q]
            e = b_t - kt @ sol
            s = self.d_t[q, rows] - np.sum((kt @ np.linalg.inv(g)) * np.conj(kt), axis=1).real
            err_e = max(err_e, float(np.abs(e - self.E[q, rows]).max() / np.abs(b_t).max()))
            err_s = max(err_s, float(np.abs(s - self.s[q, rows]).max() / self.d_t[q].max()))
            err_q = float(np.abs(np.sum(np.abs(self.E[q, rows]) ** 2, axis=1) - self.esq[q, rows]).max()
                          / np.sum(np.abs(b_t) ** 2, axis=1).max())
            err_e = max(err_e, err_q)
        return dict(err_e=err_e, err_s=err_s, cov_rel=abs(cov - self.cov) / self.total)


# ── polish guard ─────────────────────────────────────────────────────────────────────────────────────────
def guard_images(pts, oid, pts0, avec, d_min_bohr):
    """After a continuous polish of orbit representatives: orbits with a point closer than ``d_min_bohr`` to
    any other point go back to their positions before the polish (``pts0``).  Returns (points, n reverted)."""
    pts, oid = np.array(pts, float), np.asarray(oid)
    offsets = og.min_image_offsets(avec)
    n_rev = 0
    for _ in range(len(np.unique(oid))):
        bad = set()
        for i0 in range(0, len(pts), 256):
            _, dist = og.min_image(pts[i0:i0 + 256, None, :] - pts[None, :, :], avec, offsets)
            dist[np.arange(dist.shape[0]), i0 + np.arange(dist.shape[0])] = np.inf
            bad |= set(oid[i0 + np.flatnonzero(dist.min(axis=1) < d_min_bohr)].tolist())
        bad = [o for o in bad if not np.allclose(pts[oid == o], pts0[oid == o])]
        if not bad:
            break
        for o in bad:
            pts[oid == o] = pts0[oid == o]
        n_rev += len(bad)
    return pts, n_rev
