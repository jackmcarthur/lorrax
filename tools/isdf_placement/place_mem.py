"""place_mem: the Coulomb-weighted placement objective of place_lib / place_nio with a STAGED gradient
(second placement campaign, lane C, 2026-12-03).  Same value, same gradient as place_nio.QObjective (check:
t12_place_mem.py), but nothing of size (n_k, n_s M, n_s M) and no Cholesky factor is ever on a reverse-mode tape:

  stage 1  psi at the points, k by k                       x_k (nb, ns, M)
  stage 2  one-particle Gram factors, k by k               gl_k = X_L X_L^+, gr_k = X_R X_R^+, go_k = X_occ X_occ^+
  stage 3  per q: G = sum_k pair(gl_k, gr_k'), G_D = sum_k pair(gl_k, go_k'), B, B_D; Cholesky of G + lam;
           a = (G + lam)^-1 B;  cap_v = tr B^+ a;  cap_x = 2 Re tr a^+ B_D - tr a^+ G_D a
           and the ANALYTIC adjoint of the solve (S = w_v cap_v + w_x cap_x, z = (G + lam)^-1 (B_D - G_D a)):
               dS = Re tr(Q^+ dG) + Re tr(Q_D^+ dG_D) + Re tr(Bb^+ dB) + Re tr(Bd^+ dB_D),
               Q   = -w_v a a^+ - w_x (z a^+ + a z^+) + (lam_rel / M) tr[.] 1,     Q_D = -w_x a a^+,
               Bb  = 2 (w_v a + w_x z),                                            Bd  = 2 w_x a
  stage 4  the linear forms Re tr(Q^+ G(x)) + ... are differentiated with respect to gl, gr, go (elementwise
           products, mode "cache") or directly to x_k (mode "lowmem": Gram factors rebuilt per (q, k)), then
           pulled back to x_k (one GEMM per k) and to the positions (the plane-wave phase matrix, k by k).

mode "cache":  the 3 n_k Gram factors and their adjoints are held: 6 n_k (n_s M)^2 complex numbers
               (NiO, 8 k, spinors: 7.6 GB at M = 1584, 30.8 GB at M = 3168).  GEMMs: 3 n_k forward + 3 n_k back.
mode "lowmem": nothing held beyond one (q, k): a few (n_s M)^2.  GEMMs: 3 n_q n_k forward + twice that in stage 4.

Also here: ``sym_param`` (the orbit-closed parametrisation of opt_lib.Objective.optimise_symmetric as a reusable
object) and ``optimise_sym`` (the same L-BFGS-B call, with snapshots of the iterate at chosen iteration counts and
the wall time at each).
"""
from __future__ import annotations

import time

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

import offgrid_lib as og
import place_lib as pl


def _flat(y):
    """(n, s, M) -> (s M, n)."""
    return jnp.transpose(y, (1, 2, 0)).reshape(y.shape[1] * y.shape[2], y.shape[0])


def _gram1(y):
    f = _flat(y)
    return f @ jnp.conj(f.T)


def _pair(a, b, ns, m):
    """sum_{s s'} conj(a[s mu, s' nu]) b[s mu, s' nu] -> (M, M)."""
    return jnp.sum((jnp.conj(a) * b).reshape(ns, m, ns, m), axis=(0, 2))


def _b_k(xl, xr, c_k, nocc):
    """b (P, M), b_D (P, M) contributions of one k: xl (nl, ns, M), xr (nb, ns, M), c_k (P, nl, nb)."""
    t = jnp.einsum("pmn,nsu->pmsu", c_k, xr)
    b = jnp.einsum("msu,pmsu->pu", jnp.conj(xl), t)
    td = jnp.einsum("pmn,nsu->pmsu", c_k[..., :nocc], xr[:nocc])
    bd = jnp.einsum("msu,pmsu->pu", jnp.conj(xl), td)
    return b, bd


class StagedObjective(pl.CoulombObjective):
    """value = (1 - occ_weight) J_v + occ_weight J_x on the probes; see the module docstring.
    ``self.prof``: seconds per stage, accumulated over value_and_grad calls (synchronised when ``profile``)."""

    def __init__(self, ctx, probes, lam_rel=1e-9, occ_weight=0.5, mode="cache", profile=False):
        assert mode in ("cache", "lowmem")
        self.ctx, self.probes, self.fresh, self.occ_weight = ctx, probes, 0, float(occ_weight)
        self.n_call, self.n_draw, self.t_vg = 0, 0, 0.0
        self.mode, self.profile = mode, profile
        self.prof = dict(psi=0.0, gram=0.0, pairb=0.0, solve=0.0, adj=0.0, pull_gram=0.0, pull_psi=0.0)
        store, inv = ctx.store, 1.0 / np.sqrt(ctx.wfn.n_r)
        nk, ns, nl, nocc = ctx.wfn.nk, ctx.wfn.ns, ctx.nl, ctx.nocc
        kq_sel = np.asarray(ctx.kq)[probes.qs]
        nq = len(kq_sel)

        psi_k = jax.jit(lambda c, g, k, pts: og._psi_points_one(c, g, k, pts, inv))
        psi_vjp = jax.jit(lambda c, g, k, pts, xb: jax.vjp(lambda p: og._psi_points_one(c, g, k, p, inv), pts)[1](xb)[0])
        gram3 = jax.jit(lambda x: (_gram1(x[:nl]), _gram1(x), _gram1(x[:nocc])))

        def pair2(gl, gr, go):
            m = gl.shape[0] // ns
            return _pair(gl, gr, ns, m), _pair(gl, go, ns, m)

        pair2_j = jax.jit(pair2)
        bk_j = jax.jit(lambda xl, xr, c_k: _b_k(xl, xr, c_k, nocc))

        def fwd_qk(x_k, x_kp, c_k):                             # lowmem forward of one (q, k)
            g, gd = pair2(_gram1(x_k[:nl]), _gram1(x_kp), _gram1(x_kp[:nocc]))
            b, bd = _b_k(x_k[:nl], x_kp, c_k, nocc)
            return g, gd, b, bd

        fwd_qk_j = jax.jit(fwd_qk)

        def solve(g, gd, b, bd, wv, wx):
            m = g.shape[0]
            g = 0.5 * (g + jnp.conj(g.T))
            gd = 0.5 * (gd + jnp.conj(gd.T))
            lam = lam_rel * jnp.real(jnp.trace(g)) / m
            chol = jnp.linalg.cholesky(g + lam * jnp.eye(m, dtype=g.dtype))
            cs = lambda rhs: jax.scipy.linalg.solve_triangular(
                jnp.conj(chol.T), jax.scipy.linalg.solve_triangular(chol, rhs, lower=True), lower=False)
            bm, bdm = b.T, bd.T
            y = jax.scipy.linalg.solve_triangular(chol, bm, lower=True)
            cap_v = jnp.sum(jnp.abs(y) ** 2)
            a = jax.scipy.linalg.solve_triangular(jnp.conj(chol.T), y, lower=False)
            ga = gd @ a
            cap_x = 2 * jnp.sum(jnp.real(jnp.conj(a) * bdm)) - jnp.sum(jnp.real(jnp.conj(a) * ga))
            z = cs(bdm - ga)
            aa = a @ jnp.conj(a.T)
            za = z @ jnp.conj(a.T)
            q0 = -wv * aa - wx * (za + jnp.conj(za.T))
            q = q0 + (lam_rel / m) * jnp.real(jnp.trace(q0)) * jnp.eye(m, dtype=g.dtype)
            return cap_v, cap_x, q, -wx * aa, (2 * (wv * a + wx * z)).T, (2 * wx * a).T

        solve_j = jax.jit(solve)
        capvx = jax.jit(lambda g, gd, b, bd: solve(g, gd, b, bd, 0.0, 0.0)[:2])

        def phi_g(gl, gr, go, q, qd):
            g, gd = pair2(gl, gr, go)
            return jnp.sum(jnp.real(jnp.conj(q) * g)) + jnp.sum(jnp.real(jnp.conj(qd) * gd))

        def phi_b(xl, xr, c_k, bb, bdb):
            b, bd = _b_k(xl, xr, c_k, nocc)
            return jnp.sum(jnp.real(jnp.conj(bb) * b)) + jnp.sum(jnp.real(jnp.conj(bdb) * bd))

        def phi_full(x_k, x_kp, c_k, q, qd, bb, bdb):
            return phi_g(_gram1(x_k[:nl]), _gram1(x_kp), _gram1(x_kp[:nocc]), q, qd) + phi_b(x_k[:nl], x_kp, c_k, bb, bdb)

        d_phi_g = jax.jit(jax.grad(phi_g, argnums=(0, 1, 2)))
        d_phi_b = jax.jit(jax.grad(phi_b, argnums=(0, 1)))
        d_phi_full = jax.jit(jax.grad(phi_full, argnums=(0, 1)))
        gram_vjp = jax.jit(lambda x, bl, br, bo: jax.vjp(lambda y: (_gram1(y[:nl]), _gram1(y), _gram1(y[:nocc])), x)[1]((bl, br, bo))[0])

        def tick(key, t0, *arrs):
            if self.profile:
                for a in arrs:
                    a.block_until_ready()
            t1 = time.time()
            self.prof[key] += t1 - t0
            return t1

        def run(pts, c, nv, nx, alpha, want_grad):
            wv, wx = -(1.0 - alpha) / nv, -alpha / nx
            t = time.time()
            x = [psi_k(store.c[ik], store.g[ik], store.k[ik], pts) for ik in range(nk)]
            t = tick("psi", t, *x)
            cache = self.mode == "cache"
            if cache:
                gs = [gram3(x[ik]) for ik in range(nk)]
                t = tick("gram", t, *[g[1] for g in gs])
                if want_grad:
                    gb = [[0.0, 0.0, 0.0] for _ in range(nk)]
            xb = [jnp.zeros_like(x[ik]) for ik in range(nk)] if want_grad else None
            cv = cx = 0.0
            for j in range(nq):
                g = gd = b = bd = 0.0
                for ik in range(nk):
                    kp = int(kq_sel[j, ik])
                    if cache:
                        g1, gd1 = pair2_j(gs[ik][0], gs[kp][1], gs[kp][2])
                        b1, bd1 = bk_j(x[ik][:nl], x[kp], c[j, :, ik])
                    else:
                        g1, gd1, b1, bd1 = fwd_qk_j(x[ik], x[kp], c[j, :, ik])
                    g, gd, b, bd = g + g1, gd + gd1, b + b1, bd + bd1
                t = tick("pairb", t, g, b)
                if not want_grad:
                    a_, b_ = capvx(g, gd, b, bd)
                    cv, cx = cv + float(a_), cx + float(b_)
                    t = tick("solve", t)
                    continue
                a_, b_, q, qd, bb, bdb = solve_j(g, gd, b, bd, wv, wx)
                cv, cx = cv + float(a_), cx + float(b_)
                t = tick("solve", t, q, bb)
                del g, gd, b, bd
                for ik in range(nk):
                    kp = int(kq_sel[j, ik])
                    if cache:
                        dl, dr, do = d_phi_g(gs[ik][0], gs[kp][1], gs[kp][2], q, qd)
                        gb[ik][0] = gb[ik][0] + dl
                        gb[kp][1] = gb[kp][1] + dr
                        gb[kp][2] = gb[kp][2] + do
                        el, er = d_phi_b(x[ik][:nl], x[kp], c[j, :, ik], bb, bdb)
                        xb[ik] = xb[ik].at[:nl].add(el)
                        xb[kp] = xb[kp] + er
                    else:
                        el, er = d_phi_full(x[ik], x[kp], c[j, :, ik], q, qd, bb, bdb)
                        xb[ik] = xb[ik] + el
                        xb[kp] = xb[kp] + er
                t = tick("adj", t, *xb)
                del q, qd, bb, bdb
            jv, jx = 1.0 - cv / nv, 1.0 - cx / nx
            val = (1.0 - alpha) * jv + alpha * jx
            if not want_grad:
                return val, (jv, jx)
            if cache:
                for ik in range(nk):
                    xb[ik] = xb[ik] + gram_vjp(x[ik], gb[ik][0], gb[ik][1], gb[ik][2])
                    gb[ik] = None
                t = tick("pull_gram", t, *xb)
                del gs
            grad = 0.0
            for ik in range(nk):
                grad = grad + psi_vjp(store.c[ik], store.g[ik], store.k[ik], pts, xb[ik])
            t = tick("pull_psi", t, grad)
            return (val, (jv, jx)), grad

        self._val = lambda pts, c, nv, nx, alpha: run(pts, c, nv, nx, alpha, False)
        self._vg = lambda pts, c, nv, nx, alpha: run(pts, c, nv, nx, alpha, True)


# ─────────────────────────────────────────────────────────────────────────────
# orbit-closed parametrisation and the optimiser, with snapshots
# ─────────────────────────────────────────────────────────────────────────────
class SymParam:
    """The parametrisation of opt_lib.Objective.optimise_symmetric: one displacement (3,) per orbit
    representative, projected onto the fixed directions of its site group; all images regenerated.
    ``points(delta)`` -> (M, 3) jnp;  ``pull(delta, g_pts)`` -> gradient with respect to delta;
    ``n_free`` = number of free parameters (sum of the dimensions of the fixed sets)."""

    def __init__(self, pts0, orbit_id, sym, avec):
        R, Rinv, tau = sym
        offsets = og.min_image_offsets(avec)
        orbit_id = np.asarray(orbit_id)
        reps, projs, img_ops, img_shift = [], [], [], []
        for o in np.unique(orbit_id):
            members = pts0[orbit_id == o]
            rep = members[0]
            img = rep @ np.transpose(Rinv, (0, 2, 1)) + tau
            _, dist = og.min_image(img - rep[None, :], avec, offsets)
            stab = dist < 1e-7
            projs.append(np.mean(Rinv[stab], axis=0))
            ops, shifts = [], []
            for x in members:
                _, dist = og.min_image(img - x[None, :], avec, offsets)
                s = int(np.argmin(dist))
                assert dist[s] < 1e-7, "orbit member is not an image of its representative"
                ops.append(s)
                shifts.append(np.rint(x - img[s]))
            reps.append(rep)
            img_ops.append(np.array(ops))
            img_shift.append(np.array(shifts))
        self.reps0 = np.array(reps)
        self.n_per = np.array([len(o) for o in img_ops])
        self.n_sym = len(R)
        self.projs_np = np.array(projs)
        self.n_free = int(round(sum(np.trace(p) for p in self.projs_np)))
        projs = jnp.asarray(self.projs_np)
        rep_of = jnp.asarray(np.repeat(np.arange(len(reps)), self.n_per))
        op_of = np.concatenate(img_ops)
        rinv_pt = jnp.asarray(Rinv[op_of])
        tau_pt = jnp.asarray(tau[op_of] + np.concatenate(img_shift))
        reps0_j = jnp.asarray(self.reps0)

        def points_of(delta):
            rep = reps0_j + jnp.einsum("rij,rj->ri", projs, delta)
            return jnp.einsum("pij,pj->pi", rinv_pt, rep[rep_of]) + tau_pt

        self.points = jax.jit(points_of)
        self.pull = jax.jit(lambda dlt, gp: jax.vjp(points_of, dlt)[1](gp)[0])
        self.shape = self.reps0.shape
        self.orbit = np.repeat(np.arange(len(reps)), self.n_per)


def optimise_sym(obj, pts0, orbit_id, sym, avec, maxiter=80, snaps=(), verbose=True, maxcor=20):
    """L-BFGS-B over the orbit representatives (the call of opt_lib.Objective.optimise_symmetric: maxcor 20,
    ftol = gtol = 1e-12, so in practice it stops at ``maxiter``).  ``snaps``: iteration counts at which the
    iterate is kept.  Returns (points, orbit ids, info); info["snaps"] = {iteration: dict(pts, seconds, nfev, j)}."""
    sp = SymParam(np.asarray(pts0, float), orbit_id, sym, avec)
    state = dict(nfev=0, it=0, last=None)
    t0 = time.time()
    snap = {}

    def fun(x):
        dlt = jnp.asarray(x.reshape(sp.shape))
        v, gp = obj.value_and_grad(sp.points(dlt))
        state["nfev"] += 1
        state["last"] = float(v)
        return float(v), np.asarray(sp.pull(dlt, gp), float).ravel()

    def cb(xk):
        state["it"] += 1
        if state["it"] in snaps:
            snap[state["it"]] = dict(pts=np.asarray(sp.points(jnp.asarray(xk.reshape(sp.shape)))) % 1.0,
                                     seconds=time.time() - t0, nfev=state["nfev"])

    j0 = fun(np.zeros(sp.reps0.size))[0]
    t_first = time.time() - t0
    res = minimize(fun, np.zeros(sp.reps0.size), jac=True, method="L-BFGS-B", callback=cb,
                   options=dict(maxiter=maxiter, maxcor=maxcor, ftol=1e-12, gtol=1e-12))
    pts = np.asarray(sp.points(jnp.asarray(res.x.reshape(sp.shape)))) % 1.0
    info = dict(j0=j0, j1=float(res.fun), nit=int(res.nit), nfev=int(res.nfev) + 1, seconds=time.time() - t0,
                seconds_first_call=t_first, n_rep=len(sp.reps0), n_free=sp.n_free, snaps=snap,
                n_special=int(np.sum(sp.n_per < sp.n_sym)), message=str(res.message))
    if verbose:
        print(f"    symmetric optimisation ({len(sp.reps0)} representatives, {info['n_special']} on symmetry elements, "
              f"{sp.n_free} free parameters): J {j0:.4e} -> {res.fun:.4e} in {res.nit} iterations, {info['nfev']} "
              f"evaluations, {info['seconds']:.1f} s", flush=True)
    return pts, sp.orbit, info


def refine_file2(ctx, obj, cin, cout, maxiter=80, snaps=(), lattice=483840, note=""):
    """place_nio.refine_file for orbit-closed sets with ``optimise_sym``: also writes the iterates after the
    iteration counts ``snaps`` as ``<cout>.it<k>.txt`` (same format), each with the wall time up to it.
    Receipt ``<cout>.json``: objective before / after, seconds, seconds per value-and-gradient, stage profile,
    device peak, hardware.  Returns the info dict."""
    import json, os
    import nio_lib as nl_
    import place_nio as pn
    from centroid.lattice_orbits import unfold_on_lattice
    t0 = time.time()
    w = ctx.wfn
    pts0, in_lat, header = nl_.read_centroids(cin, ctx.grid)
    lat = np.full(3, int(lattice), np.int64)
    R, Rinv, tau = sym = w.space_group()
    oid = pn.orbit_ids(pts0, sym)
    n0, tv0 = obj.n_call, obj.t_vg
    prof0 = dict(getattr(obj, "prof", {}))
    pts1, orbit1, info = optimise_sym(obj, pts0, oid, sym, w.avec, maxiter=maxiter, snaps=snaps)
    snap = info.pop("snaps")
    head = [h[2:] if h.startswith("# ") else h.lstrip("#") for h in header if "centroid lattice" not in h]
    head.append(f"centroid lattice: {lat[0]} {lat[1]} {lat[2]} (coordinates are multiples of 1/M on this lattice, "
                "not FFT-box cells)")
    os.makedirs(os.path.dirname(os.path.abspath(cout)), exist_ok=True)

    def write(pts, path, nit):
        reps = np.array([pts[orbit1 == o][0] for o in range(int(orbit1.max()) + 1)])
        rows, _, uinfo = unfold_on_lattice(reps, tuple(int(x) for x in lat), Rinv, tau, w.avec * og.BOHR_ANG, 1e-6)
        out = rows / lat.astype(float)
        h = head + [f"positions refined by isdf_placement2_20261203/lane/place_mem.py: mode sym, objective (1 - a) J_v + a J_x "
                    f"with a = {obj.occ_weight} on {obj.probes.n_probe} Coulomb probes, {nit} L-BFGS iterations, "
                    f"source {cin}{note}"]
        np.savetxt(path + ".tmp", out, header="\n".join(h), fmt="%.12f", delimiter=" ", comments="# ")
        os.replace(path + ".tmp", path)
        return out, uinfo

    snap_info = {}
    for it, s in sorted(snap.items()):
        o, _ = write(s["pts"], f"{cout}.it{it}.txt", it)
        snap_info[it] = dict(seconds=s["seconds"], nfev=s["nfev"], n_out=int(len(o)), file=f"{cout}.it{it}.txt")
    out, uinfo = write(pts1, cout, info["nit"])
    t_opt = time.time() - t0
    jv, jx = obj.parts(out)
    n_vg = obj.n_call - n0
    import jax as _jax
    info.update(mode="sym", source=cin, n_in=int(len(pts0)), n_out=int(len(out)), occ_weight=obj.occ_weight,
                n_probe=obj.probes.n_probe, n_sym=len(R), unfold=uinfo, jv_written=jv, jx_written=jx, n_vg=n_vg,
                sec_per_vg=(obj.t_vg - tv0) / max(n_vg, 1), seconds_total=time.time() - t0, seconds_optimise=t_opt,
                mem_gb=nl_.peak_mem_gb(), dmin_ang=nl_.nearest_pair_bohr(out, w.avec) * og.BOHR_ANG, snaps=snap_info,
                gradient=f"staged ({getattr(obj, 'mode', 'taped')})", hardware=str(_jax.devices()[0]),
                windows=f"L 0:{ctx.nl} R 0:{ctx.nb} occ {ctx.nocc}", nk=int(w.nk), grid=[int(x) for x in ctx.grid],
                profile={k: v - prof0.get(k, 0.0) for k, v in getattr(obj, "prof", {}).items()})
    json.dump(info, open(cout + ".json", "w"), indent=1, default=float)
    print("PLACE", json.dumps({k: v for k, v in info.items() if k not in ("history", "unfold")}, default=float), flush=True)
    return info
