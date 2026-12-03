"""Continuous optimisation of ISDF interpolation-point positions (question 4 of the off-grid lane).

psi_nk(u) is analytic in u, so the fit residual is a smooth function of the point positions:

    J(points) = sum_q sum_t [ D_q(t) - k_q(t)^dagger (G_q + lam)^{-1} k_q(t) ] / sum_q sum_t D_q(t),

with D_q(t) = sum_{k,m,n} |rho_{mk,n[k+q]}(t)|^2 the pair-density weight at a test point t, k_q(t)_mu the pair
kernel between t and point mu, and G_q the points' Gram.  With the test points a uniform random sample of the
cell this is an unbiased estimate of the relative ISDF fit residual sum_q ||Z_q - zeta_q C_q||^2 / sum_q ||Z_q||^2
(every integrand is band limited, so a uniform sample is a fair quadrature).  ``lam`` is a Tikhonov shift relative
to the largest eigenvalue scale (trace / M), the smooth stand-in for the fit's eigenvalue cutoff.

Symmetric mode: the unknowns are orbit representatives; each representative moves only inside the fixed set of
its site-symmetry group (generic: all three directions) and every image is regenerated exactly, so the point
set stays closed under the space group at every step.

Memory: the test points are processed in tiles of 250, one compiled value-and-gradient call per tile, summed on
the host (reverse mode stores one (n_k, n_s T, n_s M) product per q; a tile keeps that near 0.3 GB).
"""
from __future__ import annotations

import time

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

import offgrid_lib as og


class Objective:
    def __init__(self, ctx: og.FitContext, n_test=1000, seed=0, lam_rel=1e-9, q_subset=None, tile=250):
        self.ctx = ctx
        rng = np.random.default_rng(seed + 12345)
        n_tiles = max(1, int(n_test) // tile)
        n_use = n_tiles * tile
        self.test = jnp.asarray(rng.random((n_use, 3)))
        x_t = ctx.psi_points(self.test)                                        # (nk, nb, ns, T)
        kq = np.asarray(ctx.kq)
        qs = list(range(len(ctx.qs))) if q_subset is None else list(q_subset)
        nl, nk, ns = ctx.nl, ctx.wfn.nk, ctx.wfn.ns
        nb = int(x_t.shape[1])
        self.lam_rel = lam_rel
        store, inv = ctx.store, 1.0 / np.sqrt(ctx.wfn.n_r)
        kq_sel = jnp.asarray(kq[np.asarray(qs)])                               # (nq_sel, nk)
        d = 0.0
        for iq in qs:
            for ik in range(nk):
                d = d + jnp.sum(og._pair_diag(x_t[ik, :nl], x_t[int(kq[iq, ik])]))
        self.dnorm = dnorm = float(d)
        # test-point factors, fixed, in tiles: (n_tiles, nk, ns Tt, n) for the left window and for all bands
        tl = jnp.transpose(x_t[:, :nl], (0, 2, 3, 1)).reshape(nk, ns, n_tiles, tile, nl)
        tr = jnp.transpose(x_t, (0, 2, 3, 1)).reshape(nk, ns, n_tiles, tile, nb)
        self._tl = jnp.transpose(tl, (2, 0, 1, 3, 4)).reshape(n_tiles, nk, ns * tile, nl)
        self._tr = jnp.transpose(tr, (2, 0, 1, 3, 4)).reshape(n_tiles, nk, ns * tile, nb)
        del x_t, tl, tr

        def captured(pts, tl_t, tr_t):
            """sum_q sum_{t in tile} k_q(t)^dagger (G_q + lam)^{-1} k_q(t)."""
            m = pts.shape[0]
            x = jax.vmap(lambda c, g, k: og._psi_points_one(c, g, k, pts, inv))(store.c, store.g, store.k)
            pl = jnp.transpose(x[:, :nl], (0, 2, 3, 1)).reshape(nk, ns * m, nl)   # (k, s mu, n)
            pr = jnp.transpose(x, (0, 2, 3, 1)).reshape(nk, ns * m, nb)
            gl = pl @ jnp.conj(jnp.transpose(pl, (0, 2, 1)))                     # (k, s mu, s' nu)
            gr = pr @ jnp.conj(jnp.transpose(pr, (0, 2, 1)))
            kl = tl_t @ jnp.conj(jnp.transpose(pl, (0, 2, 1)))                   # (k, s t, s' mu)
            kr = tr_t @ jnp.conj(jnp.transpose(pr, (0, 2, 1)))
            eye = jnp.eye(m, dtype=gl.dtype)

            def one_q(kq_row):
                gram = jnp.sum((jnp.conj(gl) * gr[kq_row]).reshape(nk, ns, m, ns, m), axis=(0, 1, 3))
                kmat = jnp.sum((jnp.conj(kl) * kr[kq_row]).reshape(nk, ns, tile, ns, m), axis=(0, 1, 3))
                gram = 0.5 * (gram + jnp.conj(gram.T))
                lam = lam_rel * jnp.real(jnp.trace(gram)) / m
                chol = jnp.linalg.cholesky(gram + lam * eye)
                y = jax.scipy.linalg.solve_triangular(chol, jnp.conj(kmat.T), lower=True)   # (M, Tt)
                return jnp.sum(jnp.abs(y) ** 2)

            return jnp.sum(jax.lax.map(one_q, kq_sel))

        cap = jax.jit(captured)
        cap_vg = jax.jit(jax.value_and_grad(captured))

        def residual(pts):
            pts = jnp.asarray(pts)
            return 1.0 - sum(float(cap(pts, self._tl[i], self._tr[i])) for i in range(n_tiles)) / dnorm

        def value_and_grad(pts):
            pts = jnp.asarray(pts)
            v, g = 0.0, 0.0
            for i in range(n_tiles):
                vi, gi = cap_vg(pts, self._tl[i], self._tr[i])
                v, g = v + float(vi), g + gi
            return 1.0 - v / dnorm, -g / dnorm

        self.residual = residual
        self.value_and_grad = value_and_grad

    # ── free points ──────────────────────────────────────────────────────────────────────────────────────
    def optimise_free(self, pts0, maxiter=200, verbose=True):
        shape = pts0.shape

        def fun(x):
            v, g = self.value_and_grad(x.reshape(shape))
            return float(v), np.asarray(g, float).ravel()

        t0 = time.time()
        j0 = fun(np.asarray(pts0, float).ravel())[0]
        res = minimize(fun, np.asarray(pts0, float).ravel(), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxcor=20, ftol=1e-12, gtol=1e-12))
        if verbose:
            print(f"    free optimisation: J {j0:.4e} -> {res.fun:.4e} in {res.nit} iterations, "
                  f"{res.nfev} evaluations, {time.time() - t0:.1f} s", flush=True)
        return res.x.reshape(shape) % 1.0, dict(j0=j0, j1=float(res.fun), nit=int(res.nit), nfev=int(res.nfev),
                                               seconds=time.time() - t0)

    # ── symmetric: representatives move inside their site-symmetry fixed sets ───────────────────────────
    def optimise_symmetric(self, pts0, orbit_id, sym, avec, maxiter=200, verbose=True):
        R, Rinv, tau = sym
        offsets = og.min_image_offsets(avec)
        orbit_id = np.asarray(orbit_id)
        reps, projs, img_ops, img_shift = [], [], [], []
        for o in np.unique(orbit_id):
            members = pts0[orbit_id == o]
            rep = members[0]
            img = rep @ np.transpose(Rinv, (0, 2, 1)) + tau                      # (n_sym, 3)
            _, dist = og.min_image(img - rep[None, :], avec, offsets)
            stab = dist < 1e-7
            projs.append(np.mean(Rinv[stab], axis=0))                            # projector onto Fix(H) directions
            ops, shifts = [], []
            for x in members:                                                    # one operation per distinct image
                _, dist = og.min_image(img - x[None, :], avec, offsets)
                s = int(np.argmin(dist))
                assert dist[s] < 1e-7, "orbit member is not an image of its representative"
                ops.append(s)
                shifts.append(np.rint(x - img[s]))
            reps.append(rep)
            img_ops.append(np.array(ops))
            img_shift.append(np.array(shifts))
        reps0 = np.array(reps)
        projs = jnp.asarray(np.array(projs))
        n_per = [len(o) for o in img_ops]
        rep_of = jnp.asarray(np.repeat(np.arange(len(reps)), n_per))
        op_of = np.concatenate(img_ops)
        rinv_pt = jnp.asarray(Rinv[op_of])
        tau_pt = jnp.asarray(tau[op_of] + np.concatenate(img_shift))
        reps0_j = jnp.asarray(reps0)

        def points_of(delta):
            rep = reps0_j + jnp.einsum("rij,rj->ri", projs, delta)               # stay on the symmetry element
            return jnp.einsum("pij,pj->pi", rinv_pt, rep[rep_of]) + tau_pt

        points = jax.jit(points_of)
        pull = jax.jit(lambda dlt, gp: jax.vjp(points_of, dlt)[1](gp)[0])
        shape = reps0.shape

        def fun(x):
            dlt = jnp.asarray(x.reshape(shape))
            v, gp = self.value_and_grad(points(dlt))
            return float(v), np.asarray(pull(dlt, gp), float).ravel()

        t0 = time.time()
        j0 = fun(np.zeros(reps0.size))[0]
        res = minimize(fun, np.zeros(reps0.size), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxcor=20, ftol=1e-12, gtol=1e-12))
        pts = np.asarray(points(jnp.asarray(res.x.reshape(shape)))) % 1.0
        new_orbit = np.repeat(np.arange(len(reps)), n_per)
        if verbose:
            print(f"    symmetric optimisation ({len(reps)} representatives, {int(np.sum(np.array(n_per) < len(R)))} "
                  f"on symmetry elements): J {j0:.4e} -> {res.fun:.4e} in {res.nit} iterations, "
                  f"{res.nfev} evaluations, {time.time() - t0:.1f} s", flush=True)
        return pts, new_orbit, dict(j0=j0, j1=float(res.fun), nit=int(res.nit), nfev=int(res.nfev),
                                    seconds=time.time() - t0, n_rep=len(reps))
