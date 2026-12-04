"""Coulomb-weighted placement objective for ISDF interpolation points (placement campaign, 2026-12-02).

Notation of ``offgrid_lib`` (og): left window L (bands m at k), right window R (bands n at [k+q]), pair index
P = (k, m, n) at fixed q, ``rho_P(u) = sum_s conj(psi_mks(u)) psi_n[k+q]s(u)`` (psi with its Bloch phase, grid
normalised: sum_r |psi(r)|^2 = 1, so NO factor n_r appears anywhere below).  Z_q[r, P] = rho_P(r) on the FFT
grid, C_q[mu, P] = rho_P(u_mu) at the points, G_q = C C^dagger (``og._pair_kernel``), Pi_q = C^dagger G^-1 C.

Coulomb tensor in pair space:  V_q[P, P'] = sum_G conj(rho^_P(G)) v_q(G) rho^_P'(G),
    rho^_P(G) = sum_r exp(-2 pi i (q+G).u_r) rho_P(r)            (unnormalised FFT, the convention of
    ``og._khat_tile`` and ``og._exact_sx_kq``), G on the pair sphere ``ctx.sph`` with ``ctx.vq`` (bohr).
    Multiply by HA_EV / (n_k Omega) for eV; minus the sum of V_PP over occupied n is the exchange of (k, m).

Probes:  w_p(r) = exp(+2 pi i q.u_r) sum_G exp(2 pi i G.u_r) sqrt(v_q(G)) xi_p(G)   (= conj(ctx.qph) n_r ifft),
    c_p[P] = sum_r conj(rho_P(r)) w_p(r) = sum_G conj(rho^_P(G)) sqrt(v_q(G)) xi_p(G),
with xi_p random unit-modulus phases scaled by 1/sqrt(n_rand), plus ``n_det`` deterministic probes per q (unit
vector on the n_det largest v_q(G); for q = 0 the first is the head, the mini-zone average).  The scaling is
folded into c, so that for every q

    sum_p c_p c_p^dagger  ~  V_q        (exact on the deterministic G, unbiased on the rest),
    tr[Pi_q V_q] ~ sum_p b_p^dagger G_q^-1 b_p ,   b_p[mu] = (C c_p)[mu] = sum_P rho_P(u_mu) c_p[P]
                 = sum_k sum_{m n s} conj(psi_mks(mu)) c_p[k, m, n] psi_n[k+q]s(mu) .

Array layout: ``Probes.c[j, p, k, m, n]``: j runs over ``Probes.qs`` (indices into ctx.qs), p over the probes
(deterministic first), k is the k of the LEFT band m (window [0, nl)), n is the right band at ctx.kq[q, k]
(window [0, nb)).  b needs psi at the points only.

Objectives (CoulombObjective), both in [0, 1], both from psi (and grad psi) at the points only:
    J_v = sum_q tr[(1 - Pi) V] / sum_q tr V                      uncovered fraction of the Coulomb tensor
        = 1 - sum_qp b^dagger (G + lam)^-1 b / sum_qp |c|^2 ;
    J_x = sum_q sum_{P in L x occ} [(1 - Pi) V (1 - Pi)]_PP / sum_q sum_{P in L x occ} V_PP
        the Coulomb norm of the fit residual of exactly the pair densities that enter the exchange,
        = sum_qp |D (c - C^dagger a)|^2 / sum_qp |D c|^2,  a = (G + lam)^-1 b,  D = restriction to n occupied,
        = 1 - sum_qp [2 Re a^dagger b_D - a^dagger G_D a] / sum_qp |D c|^2   (b_D, G_D: right window = occ).
    value = (1 - occ_weight) J_v + occ_weight J_x.
``lam = lam_rel tr G / M`` as in ``opt_lib.Objective``.
"""
from __future__ import annotations

import time
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

import offgrid_lib as og


@jax.jit
def _project(pl, pr, w):
    """c[p, m, n] = sum_{s r} psi_ms(r) conj(psi_ns(r)) w_p(r); pl (nl, ns, n_r), pr (nb, ns, n_r), w (P, n_r).
    One GEMM."""
    a = (pl[None] * w[:, None, None, :]).reshape(w.shape[0] * pl.shape[0], -1)
    return (a @ jnp.conj(pr.reshape(pr.shape[0], -1)).T).reshape(w.shape[0], pl.shape[0], pr.shape[0])


def draw_xi(ctx, qs, n_rand=32, n_det=1, seed=0, weight="coulomb"):
    """Probe amplitudes on the pair sphere, sqrt(weight) folded in: ``xi (nq, n_rand + n_det, ng)`` complex
    (deterministic probes first), with ``(v, live, top)`` as ``Probes._v``, ``_live``, ``_top``."""
    live = np.asarray(ctx.live)[qs]
    v = np.asarray(ctx.vq)[qs] if weight == "coulomb" else live.copy()
    top = np.argsort(-v, axis=1)[:, :n_det]
    nq, ng = v.shape
    rng = np.random.default_rng(int(seed) + 777)
    xi = np.zeros((nq, n_rand + n_det, ng), complex)
    if n_rand:
        ph = np.exp(2j * np.pi * rng.random((nq, n_rand, ng))) / np.sqrt(n_rand)
        ph = ph * live[:, None, :]
        for j in range(nq):
            ph[j][:, top[j]] = 0.0
        xi[:, n_det:] = ph
    for j in range(nq):
        xi[j, np.arange(n_det), top[j]] = 1.0
    return xi * np.sqrt(v)[:, None, :], v, live, top


class Probes:
    """Probes of the Coulomb tensor projected onto the pairs.  See the module docstring for conventions.

    Probes(ctx, n_rand=32, seed=0, weight="coulomb", n_det=1, q_subset=None, batch=16)
      weight   "coulomb": covariance v_q on the pair sphere;  "unit": covariance 1 on the pair sphere (the
               unit-weight fit residual, like-for-like with opt_lib.Objective; use n_det=0)
      n_det    deterministic probes per q on the n_det largest weights (the head first at q = 0)
    Attributes: ``qs`` (q indices), ``c (nq, P, nk, nl, nb)`` complex, ``norm (nq,)`` = sum_p |c_p|^2 (the
    estimate of tr V_q), ``norm_occ`` the same over n occupied, ``xi (nq, P, ng)`` (sqrt(weight) folded in),
    ``n_probe`` = P.  ``draw(seed)`` redraws the random probes in place (same shapes).
    ``b(pts)`` -> (nq, P, M);  ``w_grid(j)`` -> the probes of q number j on the FFT grid, (P, n_r).
    """

    def __init__(self, ctx: og.FitContext, n_rand=32, seed=0, weight="coulomb", n_det=1, q_subset=None,
                 batch=16):
        self.ctx, self.n_rand, self.n_det, self.weight, self.batch = ctx, int(n_rand), int(n_det), weight, batch
        self.qs = list(range(len(ctx.qs))) if q_subset is None else [int(q) for q in q_subset]
        self.n_probe = self.n_rand + self.n_det
        self.t_project = 0.0
        self.draw(seed)

    def draw(self, seed):
        self.xi, self._v, self._live, self._top = draw_xi(
            self.ctx, self.qs, self.n_rand, self.n_det, seed, self.weight)
        t0 = time.time()
        ctx = self.ctx
        nk, nl = ctx.wfn.nk, ctx.nl
        c = []
        for j, iq in enumerate(self.qs):
            cq = []
            for p0 in range(0, self.n_probe, self.batch):
                w = self.w_grid(j, slice(p0, p0 + self.batch))
                cq.append(jnp.stack([_project(ctx.psi_r[ik, :nl], ctx.psi_r[int(ctx.kq[iq, ik])], w)
                                     for ik in range(nk)], axis=1))             # (p, nk, nl, nb)
            c.append(jnp.concatenate(cq))
        self.c = jnp.stack(c)
        a2 = jnp.abs(self.c) ** 2
        self.norm = np.asarray(jnp.sum(a2, axis=(1, 2, 3, 4)))
        self.norm_occ = np.asarray(jnp.sum(a2[..., :ctx.nocc], axis=(1, 2, 3, 4)))
        self.t_project = time.time() - t0
        return self

    def w_grid(self, j, sl=slice(None)):
        ctx = self.ctx
        xi = jnp.asarray(self.xi[j, sl])
        box = jnp.zeros((xi.shape[0], ctx.wfn.n_r), xi.dtype).at[:, ctx.sph[self.qs[j]]].add(xi)
        w = jnp.fft.ifftn(box.reshape((-1,) + tuple(ctx.grid)), axes=(-3, -2, -1)).reshape(xi.shape[0], -1)
        return w * ctx.wfn.n_r * jnp.conj(ctx.qph[self.qs[j]])[None, :]

    def b(self, pts):
        """b[j, p, mu] = sum_P rho_P(u_mu) c[j, p, P] for fractional points ``pts (M, 3)``."""
        if not hasattr(self, "_b"):
            ctx = self.ctx
            nl = ctx.nl
            kq_sel = jnp.asarray(np.asarray(ctx.kq)[self.qs])

            def f(x, c):
                return jax.lax.map(lambda a: _b_one_q(x[:, :nl], x[a[0]], a[1]), (kq_sel, c))

            self._b = jax.jit(f)
        return self._b(self.ctx.psi_points(pts), self.c)


def _b_one_q(xl, xr, c_q):
    """xl (nk, nl, ns, M) at k, xr (nk, nR, ns, M) at [k+q], c_q (P, nk, nl, nR) -> b (P, M)."""
    t = jnp.einsum("pkmn,knsu->pkmsu", c_q, xr)
    return jnp.einsum("kmsu,pkmsu->pu", jnp.conj(xl), t)


class CoulombObjective:
    """value = (1 - occ_weight) J_v + occ_weight J_x on the probes (module docstring).

    ``fresh = k > 0``: the random probes are redrawn every k-th ``value_and_grad`` call (stochastic use);
    ``fresh = 0``: fixed probes, a deterministic function (L-BFGS).  ``redraw()`` draws the next set by hand.
    ``probes`` and ``occ_weight`` are plain attributes and may be swapped between calls (one compilation per
    probe count; the probes must share ``qs``).  ``parts(pts)`` -> (J_v, J_x);  ``value_and_grad(pts)`` -> (value, d value / d pts (M, 3)).
    ``optimise_symmetric`` / ``optimise_free`` are those of ``opt_lib.Objective`` (they use value_and_grad only).
    """

    def __init__(self, ctx: og.FitContext, probes: Probes, lam_rel=1e-9, occ_weight=0.0, fresh=0):
        self.ctx, self.probes, self.fresh, self.occ_weight = ctx, probes, int(fresh), float(occ_weight)
        self.n_call, self.n_draw, self.t_vg = 0, 0, 0.0
        store, inv = ctx.store, 1.0 / np.sqrt(ctx.wfn.n_r)
        nk, ns, nl, nocc = ctx.wfn.nk, ctx.wfn.ns, ctx.nl, ctx.nocc
        kq_sel = jnp.asarray(np.asarray(ctx.kq)[probes.qs])

        def captured(pts, c):
            """(sum_qp b^dagger (G+lam)^-1 b,  sum_qp [2 Re a^dagger b_D - a^dagger G_D a])."""
            m = pts.shape[0]
            x = jax.vmap(lambda cc, g, k: og._psi_points_one(cc, g, k, pts, inv))(store.c, store.g, store.k)
            flat_x = jnp.transpose(x, (0, 2, 3, 1)).reshape(nk, ns * m, x.shape[1])            # (k, s mu, B)
            gram_slab = lambda a: a @ jnp.conj(jnp.transpose(a, (0, 2, 1)))                    # (k, s mu, s' nu)
            e1, e2 = min(nl, nocc), max(nl, nocc)
            s1 = gram_slab(flat_x[:, :, :e1])
            s2 = s1 + gram_slab(flat_x[:, :, e1:e2]) if e2 > e1 else s1
            s3 = s2 + gram_slab(flat_x[:, :, e2:]) if flat_x.shape[2] > e2 else s2
            gl, gr, go = (s1 if nl == e1 else s2), s3, (s1 if nocc == e1 else s2)
            eye = jnp.eye(m, dtype=gl.dtype)
            pair = lambda a, b: jnp.sum((jnp.conj(a) * b).reshape(nk, ns, m, ns, m), axis=(0, 1, 3))

            def one_q(args):
                kq_row, c_q = args
                gram = pair(gl, gr[kq_row])
                gram = 0.5 * (gram + jnp.conj(gram.T))
                chol = jnp.linalg.cholesky(gram + lam_rel * jnp.real(jnp.trace(gram)) / m * eye)
                xr = x[kq_row]
                b = _b_one_q(x[:, :nl], xr, c_q).T                                             # (M, P)
                y = jax.scipy.linalg.solve_triangular(chol, b, lower=True)
                cap_v = jnp.sum(jnp.abs(y) ** 2)
                a = jax.scipy.linalg.solve_triangular(jnp.conj(chol.T), y, lower=False)
                b_d = _b_one_q(x[:, :nl], xr[:, :nocc], c_q[..., :nocc]).T
                g_d = pair(gl, go[kq_row])
                cap_x = 2 * jnp.sum(jnp.real(jnp.conj(a) * b_d)) - jnp.sum(jnp.real(jnp.conj(a) * (g_d @ a)))
                return cap_v, cap_x

            cv, cx = jax.lax.map(one_q, (kq_sel, c))
            return jnp.sum(cv), jnp.sum(cx)

        def value(pts, c, nv, nx, alpha):
            cv, cx = captured(pts, c)
            jv, jx = 1.0 - cv / nv, 1.0 - cx / nx
            return (1.0 - alpha) * jv + alpha * jx, (jv, jx)

        self._val = jax.jit(value)
        self._vg = jax.jit(jax.value_and_grad(value, has_aux=True))

    def _args(self, pts):
        p = self.probes
        return jnp.asarray(pts, jnp.float64), p.c, float(p.norm.sum()), float(p.norm_occ.sum()), self.occ_weight

    def redraw(self):
        self.n_draw += 1
        self.probes.draw(10007 * self.n_draw + 31)

    def parts(self, pts):
        _, (jv, jx) = self._val(*self._args(pts))
        return float(jv), float(jx)

    def residual(self, pts):
        return float(self._val(*self._args(pts))[0])

    def value_and_grad(self, pts):
        if self.fresh and self.n_call and self.n_call % self.fresh == 0:
            self.redraw()
        t0 = time.time()
        (v, _), g = self._vg(*self._args(pts))
        v = float(v)
        self.n_call += 1
        self.t_vg += time.time() - t0
        return v, g

    def optimise_symmetric(self, pts0, orbit_id, sym, avec, maxiter=150, verbose=True):
        import opt_lib as ol
        return ol.Objective.optimise_symmetric(self, pts0, orbit_id, sym, avec, maxiter=maxiter, verbose=verbose)

    def optimise_free(self, pts0, maxiter=150, verbose=True):
        import opt_lib as ol
        return ol.Objective.optimise_free(self, pts0, maxiter=maxiter, verbose=verbose)

    def optimise_free_rounds(self, pts0, rounds=5, iters=30, verbose=True):
        """Free points, stochastic without a step size: ``rounds`` L-BFGS runs of ``iters`` iterations, each on
        a NEW probe draw (deterministic inside a round, so the line search is sound; no draw is seen for more
        than ``iters`` iterations, so the points cannot adapt to one draw)."""
        pts, t0, hist = np.asarray(pts0, float), time.time(), []
        for r in range(rounds):
            if r:
                self.redraw()
            pts, info = self.optimise_free(pts, maxiter=iters, verbose=False)
            hist.append((info["j0"], info["j1"], info["nfev"]))
            if verbose:
                print(f"    round {r}: J {info['j0']:.4e} -> {info['j1']:.4e} ({info['nfev']} evaluations)", flush=True)
        return pts, dict(j0=hist[0][0], j1=hist[-1][1], j1_start_last=hist[-1][0], rounds=rounds,
                         nfev=int(sum(h[2] for h in hist)), seconds=time.time() - t0, history=hist)


# ─────────────────────────────────────────────────────────────────────────────
# Exact referee on the full grid
# ─────────────────────────────────────────────────────────────────────────────
@partial(jax.jit, static_argnames=("grid",))
def _diag_v(left, right, vbox, qphase, grid):
    """V_PP = sum_G v |rho^_mn(G)|^2 for left bands m at k and right bands n at k': (nm, nn)."""
    rho = jnp.einsum("tsr,vsr->tvr", jnp.conj(left), right) * qphase[None, None, :]
    rg = jnp.fft.fftn(rho.reshape(rho.shape[:2] + grid), axes=(-3, -2, -1)).reshape(rho.shape)
    return jnp.einsum("tvg,g->tv", jnp.abs(rg) ** 2, vbox)


K_TF = 1.0                                                  # bohr^-1, the one screening length of the held-out receipt


def screened(v, k_tf=K_TF):
    """v = 4 pi / K^2  ->  4 pi / (K^2 + k_TF^2)  (Thomas-Fermi weight; the q = 0 head becomes finite)."""
    return v / (1.0 + k_tf ** 2 * v / (4.0 * np.pi))


def trace_v(ctx: og.FitContext, chunk=4, k_tf=None):
    """Exact diagonal sums of the Coulomb tensor, one pass over the pairs (cached on the context and in $D/cache/trv_<wfn dir>_<windows>.npz):
    ``all[q, k, m] = sum_{n in R} V_q[(k m n), (k m n)]`` and ``occ[q, k, m]`` (n occupied), pair sphere, bohr."""
    import os
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache")
    if not os.path.isdir(cache_dir):
        cache_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), "isdf_placement_cache")
        os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir,
                         f"trv_{os.path.basename(os.path.dirname(ctx.wfn.path))}_L{ctx.nl}_R{ctx.nb}_occ{ctx.nocc}"
                         + ("" if k_tf is None else f"_ktf{k_tf:g}") + ".npz")
    attr = "_trv" if k_tf is None else "_trv_s"
    if not hasattr(ctx, attr) and os.path.isfile(cache):
        setattr(ctx, attr, dict(np.load(cache)))
    if not hasattr(ctx, attr):
        nq, nk, nl = len(ctx.qs), ctx.wfn.nk, ctx.nl
        out = np.zeros((2, nq, nk, nl))
        for iq in range(nq):
            vq = np.asarray(ctx.vq[iq]) if k_tf is None else screened(np.asarray(ctx.vq[iq]), k_tf)
            vbox = jnp.zeros(ctx.wfn.n_r).at[ctx.sph[iq]].add(vq * ctx.live[iq])
            for ik in range(nk):
                kp = int(ctx.kq[iq, ik])
                for m0 in range(0, nl, chunk):
                    d = np.asarray(_diag_v(ctx.psi_r[ik, m0:m0 + chunk], ctx.psi_r[kp], vbox, ctx.qph[iq], ctx.grid))
                    out[0, iq, ik, m0:m0 + chunk] = d.sum(axis=1)
                    out[1, iq, ik, m0:m0 + chunk] = d[:, :ctx.nocc].sum(axis=1)
        setattr(ctx, attr, dict(all=out[0], occ=out[1]))
        np.savez(cache + f".{os.getpid()}.npz", **getattr(ctx, attr))          # 0.1 MB; written once per window
        os.replace(cache + f".{os.getpid()}.npz", cache)
    return getattr(ctx, attr)


@jax.jit
def _fit_one_q_v(khat, gram, vq, live, rcond, vq_s):
    """``og._fit_one_q`` plus tr[G^+ K^^dagger v K^] = tr[Pi V] (the covered Coulomb trace)."""
    w, u = jnp.linalg.eigh(gram)
    keep = w > rcond * w[-1]
    winv = jnp.where(keep, 1.0 / jnp.where(keep, w, 1.0), 0.0)
    ku = (khat * live[:, None]) @ u
    a2 = jnp.abs(ku) ** 2 * winv[None, :]
    zeta = (ku * winv[None, :]) @ jnp.conj(u.T)
    vmat = (jnp.conj(zeta.T) * vq[None, :]) @ zeta
    vmat_s = (jnp.conj(zeta.T) * vq_s[None, :]) @ zeta
    return vmat, jnp.sum(a2), jnp.sum(a2 * vq[:, None]), w, jnp.sum(keep), vmat_s


def isdf_metrics_v(ctx: og.FitContext, pts, rcond=1e-13, tile=32, x_mu=None):
    """``og.isdf_metrics`` with the exact Coulomb-weighted residual added:
    ``resid_v = 1 - sum_q tr[G_q^-1 K^_q^dagger v_q K^_q] / sum_q tr V_q`` and ``resid_v_q`` per q."""
    wfn, nl, nocc = ctx.wfn, ctx.nl, ctx.nocc
    trv = trace_v(ctx)["all"].sum(axis=(1, 2))
    if x_mu is None:
        x_mu = ctx.psi_points(pts)
    m = x_mu.shape[-1]
    kq = jnp.asarray(ctx.kq)
    cols = []
    for m0 in range(0, m, tile):
        xt = x_mu[..., m0:m0 + tile]
        if xt.shape[-1] < tile:
            xt = jnp.pad(xt, ((0, 0),) * 3 + ((0, tile - xt.shape[-1]),))
        cols.append(og._khat_tile(ctx.psi_r, xt, nl, kq, ctx.qph, ctx.sph, ctx.grid))
    khat = jnp.concatenate(cols, axis=2)[:, :, :m]
    del cols
    gram = og.gram_all_q(x_mu, nl, ctx.kq)
    sx = np.zeros((wfn.nk, nl))
    s_all, s_scr = np.zeros((wfn.nk, nl)), np.zeros((wfn.nk, nl))       # held-out sums: all right bands; screened
    cond, resid, rank, capv = [], [], [], []
    for iq in range(len(ctx.qs)):
        vmat, captured, cap_v, w, nkeep, vmat_s = _fit_one_q_v(khat[iq], gram[iq], ctx.vq[iq], ctx.live[iq], rcond,
                                                               screened(jnp.asarray(ctx.vq[iq])))
        w = np.asarray(w)
        cond.append(float(w[-1] / max(w[0], 1e-300)))
        rank.append(int(nkeep))
        resid.append(float(1.0 - captured / wfn.n_r / ctx.znorm[iq]))
        capv.append(float(cap_v))
        for ik in range(wfn.nk):
            kp = int(ctx.kq[iq, ik])
            sx[ik] += np.asarray(og._isdf_sx_kq(x_mu[ik, :nl], x_mu[kp, :nocc], vmat))
            s_all[ik] += np.asarray(og._isdf_sx_kq(x_mu[ik, :nl], x_mu[kp], vmat))
            s_scr[ik] += np.asarray(og._isdf_sx_kq(x_mu[ik, :nl], x_mu[kp, :nocc], vmat_s))
    unit = og.HA_EV / (wfn.nk * wfn.vol)
    sx = sx * unit
    err = (sx - ctx.sx_exact) * 1e3
    tv, ts = trace_v(ctx), trace_v(ctx, k_tf=K_TF)
    e_all = (s_all + tv["all"].sum(axis=0)) * unit * 1e3                # meV; the sums carry the sign of exchange
    e_occ = (sx / unit + tv["occ"].sum(axis=0)) * unit * 1e3
    e_scr = (s_scr + ts["occ"].sum(axis=0)) * unit * 1e3
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    capv = np.array(capv)
    return dict(n=m, cond=np.array(cond), resid=np.array(resid), rank=np.array(rank), sx=sx,
                rms=float(np.sqrt(np.mean(err ** 2))), max=float(np.max(np.abs(err))), gram0=np.asarray(gram[0]),
                resid_v=float(1.0 - capv.sum() / trv.sum()), resid_v_q=1.0 - capv / trv,
                resid_unit=float(1.0 - (1.0 - np.array(resid)) @ ctx.znorm / ctx.znorm.sum()),
                coh_rms=rms(e_all), emp_rms=rms(e_all - e_occ), scr_rms=rms(e_scr), occ_rms=rms(e_occ),
                coh_ref_ev=float(np.mean(tv["all"].sum(axis=0)) * unit), emp_ref_ev=float(np.mean((tv["all"] - tv["occ"]).sum(axis=0)) * unit))


def record(S, rows, out, arm, n_c, seed, pts, extra=None, **kw):
    """``Setup.record`` with ``resid_v`` (exact), ``resid_unit`` (exact unit-weight residual as a ratio of sums
    over q, the quantity opt_lib.Objective estimates) and the nucleus counts added; one metrics pass."""
    m = isdf_metrics_v(S.ctx, np.asarray(pts))
    d, _ = S.dist_to_atom(pts)
    extra = dict(extra or {}, resid_v=m["resid_v"], resid_v_max=float(m["resid_v_q"].max()),
                 resid_unit=m["resid_unit"], coh_rms=m["coh_rms"], emp_rms=m["emp_rms"], scr_rms=m["scr_rms"],
                 occ_rms=m["occ_rms"], coh_ref_ev=m["coh_ref_ev"], emp_ref_ev=m["emp_ref_ev"], near03=int(np.sum(d < 0.3)), near06=int(np.sum(d < 0.6)),
                 d_atom_med=float(np.median(d)))
    orig = og.isdf_metrics
    og.isdf_metrics = lambda *a, **k: m                       # Setup.record reads the receipts from here
    try:
        row = S.record(rows, out, arm, n_c, seed, pts, extra, **kw)
    finally:
        og.isdf_metrics = orig
    print(f"      held-out sums, rms meV: all right bands {row['coh_rms']:.3f}, empty right bands {row['emp_rms']:.3f}, "
          f"occupied screened {row['scr_rms']:.3f} (occupied bare, sphere reference {row['occ_rms']:.3f})", flush=True)
    print(f"      resid_v {row['resid_v']:.3e} resid_unit {row['resid_unit']:.3e} near0.3A {row['near03']} "
          f"near0.6A {row['near06']}", flush=True)
    return row
