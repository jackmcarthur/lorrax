"""place_opt: a second-order optimiser for the orbit-closed placement of ISDF points (speed campaign, lane O,
2026-12-03).  Drop-in for ``place_mem.optimise_sym`` / ``opt_lib.Objective.optimise_symmetric``: any objective
with ``value_and_grad(pts) -> (value, d value / d pts (M, 3))`` works.  Mathematics: ``$D/notes/O_method.md``.

  OrbitParam        the orbit-closed parametrisation (Eq. 8 of the short paper) in REDUCED variables t (n_free,):
                    one orthonormal Cartesian basis (bohr) of the fixed directions per orbit representative, so the
                    variables of general (3), plane (2) and line (1) positions are all lengths in bohr and the
                    null directions of special positions are not variables at all.
                    points(t) = base + (J t).reshape(M, 3);  pull(g_pts) = J^T g_pts.
  optimise_sym      trust-region quasi-Newton in the reduced variables: dense model Hessian B (n_free is 20 to a
                    few hundred), exact trust-region step from the eigen-decomposition of B, ONE objective
                    evaluation per iteration (no line search), and a secant update (SR1 or damped BFGS) from every
                    evaluation, accepted or rejected.  ``hess``: the initial B, an array (n_free, n_free) or a
                    callable pts -> array (e.g. ``lambda p: gn_hessian(ctx, probes, sp, p)``); None: |g0|/delta0 * 1.
                    ``refresh = k``: B is recomputed from ``hess`` after every k accepted steps (k = 1 is
                    Levenberg-Marquardt / trust-region Gauss-Newton).  ``precond``: "full" | "block" | "diag" part
                    of the initial Hessian that is kept.
  gn_hessian        the variable-projection (Kaufman) Gauss-Newton matrix of J = (1 - a) J_v + a J_x in the reduced
                    variables, from psi and grad psi at the points only (O_method.md section 3).
  fd_hessian        central finite differences of the analytic gradient in the reduced variables (diagnosis).
  lbfgs_sym         THE DEFAULT: scipy L-BFGS-B in the reduced variables, with the stop rule ``stop=(5, 0.03)`` and
                    maxiter 60 (campaign default, notes/O.md line 1; used by place_fast_cli.py).
  optimise_two_phase  experimental, rejected as default: trust-region BFGS from the identity, the Gauss-Newton
                    matrix replaces the model once, at evaluation 10 (``refresh_at``); converges fast into a worse
                    minimum on several starts (notes/O.md, O_method.md section 6).
"""
from __future__ import annotations

import time

import numpy as np
import jax
import jax.numpy as jnp

import offgrid_lib as og
import place_fast as pf


# ─────────────────────────────────────────────────────────────────────────────
# parametrisation
# ─────────────────────────────────────────────────────────────────────────────
class OrbitParam:
    """Reduced orbit-closed parametrisation.  ``metric``: "cart" (variables are Cartesian lengths in bohr along
    an orthonormal basis of each fixed set) or "frac" (orthonormal in fractional coordinates, the scaling of the
    present code up to the removal of the null directions).
    Attributes: n_free, n_rep, n_per (images per orbit), var_orbit (n_free,), var_dim (n_free,: 3 general, 2 plane,
    1 line), J (3 M, n_free), base (M, 3), orbit (M,) orbit id of every point (points ordered by orbit)."""

    def __init__(self, pts0, orbit_id, sym, avec, metric="cart"):
        R, Rinv, tau = sym
        pts0 = np.asarray(pts0, float)
        avec = np.asarray(avec, float)
        offsets = og.min_image_offsets(avec)
        orbit_id = np.asarray(orbit_id)
        at, ati = avec.T, np.linalg.inv(avec.T)                      # r_cart = avec^T r_frac (rows of avec: lattice vectors)
        reps, bases, img_ops, img_shift = [], [], [], []
        for o in np.unique(orbit_id):
            members = pts0[orbit_id == o]
            rep = members[0]
            img = rep @ np.transpose(Rinv, (0, 2, 1)) + tau
            _, dist = og.min_image(img - rep[None, :], avec, offsets)
            proj = np.mean(Rinv[dist < 1e-7], axis=0)                # projector on the fixed directions (fractional)
            if metric == "cart":
                pc = at @ proj @ ati
                w, v = np.linalg.eigh(0.5 * (pc + pc.T))
                basis = ati @ v[:, w > 0.5]                          # (3, d) fractional, orthonormal in Cartesian
            else:
                u, s, _ = np.linalg.svd(proj)
                basis = u[:, s > 0.5]
            assert np.allclose(proj @ basis, basis, atol=1e-9)
            ops, shifts = [], []
            for x in members:
                _, dist = og.min_image(img - x[None, :], avec, offsets)
                s = int(np.argmin(dist))
                assert dist[s] < 1e-7, "orbit member is not an image of its representative"
                ops.append(s)
                shifts.append(np.rint(x - img[s]))
            reps.append(rep)
            bases.append(basis)
            img_ops.append(np.array(ops))
            img_shift.append(np.array(shifts))
        self.reps0 = np.array(reps)
        self.n_rep = len(reps)
        self.n_per = np.array([len(o) for o in img_ops])
        self.n_sym = len(R)
        self.orbit = np.repeat(np.arange(self.n_rep), self.n_per)
        op_of = np.concatenate(img_ops)
        rinv_pt = np.asarray(Rinv)[op_of].astype(float)
        self._rinv_pt = rinv_pt
        self.base = np.einsum("pij,pj->pi", rinv_pt, self.reps0[self.orbit]) + (np.asarray(tau)[op_of] + np.concatenate(img_shift))
        dims = [b.shape[1] for b in bases]
        self.n_free = int(sum(dims))
        self.var_orbit = np.repeat(np.arange(self.n_rep), dims)
        self.var_dim = np.repeat(dims, dims)
        self._b_pad = np.zeros((self.n_rep, 3, 3))
        var_pos = []
        for r, b in enumerate(bases):
            d = b.shape[1]
            self._b_pad[r, :, :d] = b
            var_pos.extend(3 * r + k for k in range(d))
        self._var_pos = np.asarray(var_pos, dtype=np.intp)
        self._J_cache = None
        self.n_special = int(np.sum(self.n_per < self.n_sym))

    @property
    def J(self):
        if self._J_cache is None:
            m = len(self.orbit)
            dims = np.bincount(self.var_orbit, minlength=self.n_rep)
            J = np.zeros((m, 3, self.n_free))
            col0 = np.concatenate([[0], np.cumsum(dims)])
            for p in range(m):
                r = self.orbit[p]
                J[p, :, col0[r]:col0[r + 1]] = self._rinv_pt[p] @ self._b_pad[r, :, :dims[r]]
            self._J_cache = J.reshape(3 * m, self.n_free)
        return self._J_cache

    def points(self, t):
        dt = np.zeros(self.n_rep * 3, float)
        dt[self._var_pos] = np.asarray(t, float)
        drep = np.einsum("rij,rj->ri", self._b_pad, dt.reshape(self.n_rep, 3))
        return self.base + np.einsum("pij,pj->pi", self._rinv_pt, drep[self.orbit])

    def pull(self, g_pts):
        g_loc = np.einsum("pji,pj->pi", self._rinv_pt, np.asarray(g_pts, float))
        g_rep = np.zeros((self.n_rep, 3), float)
        np.add.at(g_rep, self.orbit, g_loc)
        return np.einsum("rij,ri->rj", self._b_pad, g_rep).ravel()[self._var_pos]


# ─────────────────────────────────────────────────────────────────────────────
# trust-region quasi-Newton
# ─────────────────────────────────────────────────────────────────────────────
def tr_step(B, g, delta):
    """argmin_s g.s + s.B.s / 2 subject to |s| <= delta, exact (eigen-decomposition; B may be indefinite).
    Returns (s, predicted decrease >= 0)."""
    w, v = np.linalg.eigh(0.5 * (B + B.T))
    gt = v.T @ g
    scale = max(abs(w[0]), abs(w[-1]), 1e-300)

    def step(mu):
        return -gt / (w + mu)

    if w[0] > 1e-12 * scale and np.linalg.norm(step(0.0)) <= delta:
        st = step(0.0)
    else:
        lo = max(0.0, -w[0]) + 1e-12 * scale
        hi = lo + np.linalg.norm(g) / delta + scale
        if np.linalg.norm(step(lo)) <= delta:                        # hard case: add the lowest eigenvector
            st = step(lo)
            st[0] += np.sqrt(max(delta ** 2 - st @ st, 0.0)) * (1.0 if gt[0] <= 0 else -1.0)
        else:
            for _ in range(200):                                     # bisection on the secular equation (log scale)
                mid = np.sqrt(lo * hi) if lo > 0 else 0.5 * (lo + hi)
                if np.linalg.norm(step(mid)) > delta:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1e-12 * hi:
                    break
            st = step(hi)
    pred = -(gt @ st + 0.5 * st @ (w * st))
    return v @ st, float(pred)


def _secant(B, s, y, kind):
    if kind == "sr1":
        r = y - B @ s
        den = r @ s
        if abs(den) > 1e-8 * np.linalg.norm(r) * np.linalg.norm(s):
            B = B + np.outer(r, r) / den
    elif kind == "bfgs":
        bs = B @ s
        sbs, sy = s @ bs, s @ y
        if sbs > 0:
            if sy < 0.2 * sbs:                                       # Powell damping keeps B positive definite
                th = 0.8 * sbs / (sbs - sy)
                y = th * y + (1 - th) * bs
                sy = s @ y
            B = B - np.outer(bs, bs) / sbs + np.outer(y, y) / sy
    return B


def _part(H, sp, precond):
    """The part of an initial Hessian that is kept: full, per-orbit blocks, or the diagonal."""
    if precond == "full":
        return H
    if precond == "diag":
        return np.diag(np.diag(H))
    return H * (sp.var_orbit[:, None] == sp.var_orbit[None, :])


def optimise_sym(obj, pts0, orbit_id, sym, avec, maxiter=20, snaps=(), verbose=True, hess=None, update="sr1",
                 delta0=0.1, delta_max=1.0, refresh=0, precond="full", metric="cart", floor_rel=1e-3, gtol=0.0,
                 refresh_at=(), start_identity=False):
    """Trust-region quasi-Newton over the reduced orbit variables.  ``maxiter`` counts objective evaluations after
    the first (every iteration is exactly one value-and-gradient).  ``snaps``: evaluation counts at which the best
    iterate so far is kept.  Returns (points, orbit ids, info) like place_mem.optimise_sym;
    info["snaps"][k] = dict(pts, seconds, nfev, j);  info["hist"] = [(nfev, j_best, j_trial, |g|, delta, rho)].
    ``floor_rel``: eigenvalues of the INITIAL Hessian below floor_rel * largest are raised to it (a Gauss-Newton
    matrix is positive semi-definite but may be near singular).  ``delta0`` / ``delta_max``: trust radius (2-norm
    of the reduced variables; bohr for metric "cart").
    ``refresh_at``: evaluation counts at which the model Hessian is REPLACED by ``hess`` at the best point so far
    (the two-phase scheme of notes/O_method.md section 5: quasi-Newton through the non-convex start, then the
    Gauss-Newton matrix where it is accurate).  ``start_identity``: start from the scaled identity although ``hess``
    is given (so that the only Hessian evaluations are those of ``refresh_at`` / ``refresh``)."""
    sp = OrbitParam(pts0, orbit_id, sym, avec, metric=metric)
    t0 = time.time()
    nfev, t_hess, n_hess = 0, 0.0, 0

    def fg(t):
        v, gp = obj.value_and_grad(sp.points(t))
        return float(v), sp.pull(np.asarray(gp, float))

    def model(t, g):
        nonlocal t_hess, n_hess
        if hess is None or (start_identity and nfev == 1):
            return np.eye(sp.n_free) * (np.linalg.norm(g) / delta0)
        th = time.time()
        H = hess(sp.points(t)) if callable(hess) else np.asarray(hess, float)
        H = _part(0.5 * (H + H.T), sp, precond)
        if floor_rel is not None:
            w, v = np.linalg.eigh(H)
            H = (v * np.maximum(w, floor_rel * w[-1])) @ v.T
        t_hess += time.time() - th
        n_hess += 1
        return H

    x = np.zeros(sp.n_free)
    f, g = fg(x)
    nfev += 1
    j0, t_first = f, time.time() - t0
    B = model(x, g)
    delta, snap, hist, n_acc = float(delta0), {}, [], 0
    hist.append((nfev, f, f, float(np.linalg.norm(g)), delta, 1.0))
    for it in range(1, int(maxiter) + 1):
        s, pred = tr_step(B, g, delta)
        f1, g1 = fg(x + s)
        nfev += 1
        rho = (f - f1) / pred if pred > 0 else -1.0
        B = _secant(B, s, g1 - g, update)                            # every evaluation feeds the model
        ns = float(np.linalg.norm(s))
        if rho < 0.25:
            delta = 0.25 * ns if rho < 0 else 0.5 * ns
        elif rho > 0.75 and ns > 0.9 * delta:
            delta = min(2.0 * delta, delta_max)
        if f1 < f and rho > 1e-4:
            x, f, g = x + s, f1, g1
            n_acc += 1
            if refresh and callable(hess) and n_acc % refresh == 0 and it < maxiter:
                B = model(x, g)
        if callable(hess) and it in refresh_at and it < maxiter:
            B = model(x, g)
        hist.append((nfev, f, f1, float(np.linalg.norm(g)), delta, float(rho)))
        if it in snaps:
            snap[it] = dict(pts=sp.points(x) % 1.0, seconds=time.time() - t0, nfev=nfev, j=f)
        if np.linalg.norm(g) < gtol or delta < 1e-9:
            break
    pts = sp.points(x) % 1.0
    info = dict(j0=j0, j1=f, nit=n_acc, nfev=nfev, seconds=time.time() - t0, seconds_first_call=t_first,
                seconds_hessian=t_hess, n_hessian=n_hess, n_rep=sp.n_rep, n_free=sp.n_free, n_special=sp.n_special,
                snaps=snap, hist=hist, method=f"trust-region {update}, initial Hessian "
                f"{'identity' if hess is None or start_identity else precond}, refresh {refresh}, refresh at {tuple(refresh_at)}, metric {metric}")
    if verbose:
        print(f"    place_opt ({info['method']}; {sp.n_rep} representatives, {sp.n_free} free parameters): J {j0:.4e} -> "
              f"{f:.4e} in {nfev} evaluations ({n_acc} accepted), {info['seconds']:.1f} s of which Hessian {t_hess:.1f} s",
              flush=True)
    return pts, sp.orbit, info


class _Stop(Exception):
    pass


def lbfgs_sym(obj, pts0, orbit_id, sym, avec, maxiter=80, snaps=(), verbose=True, maxcor=20, metric="cart", hess=None,
              stop=None):
    """scipy L-BFGS-B in the reduced variables (the present method up to the scaling of the variables).  With
    ``hess`` (n_free, n_free) positive definite: the variables are changed to L^T t (H = L L^T), i.e. L-BFGS with
    that initial Hessian.  Snapshots by ITERATION as in place_mem.optimise_sym, each with its nfev.
    ``stop = (w, r)``: stop at the first iteration k >= w with (J_{k-w} - J_k) < r J_k (relative decrease of J over
    the last w iterations below r); ``maxiter`` stays the cap.  ``info["hist"]``: (iteration, nfev, J) per iteration."""
    from scipy.optimize import minimize
    sp = OrbitParam(pts0, orbit_id, sym, avec, metric=metric)
    t0 = time.time()
    state = dict(nfev=0, it=0)
    snap = {}
    if hess is None:
        Li = None
    else:
        H = 0.5 * (np.asarray(hess) + np.asarray(hess).T)
        w, v = np.linalg.eigh(H)
        Li = v / np.sqrt(np.maximum(w, 1e-3 * w[-1]))                # t = Li z ; H_z = Li^T H Li = 1

    z0 = np.zeros(sp.n_free)
    cached0 = None

    def to_t(z):
        return z if Li is None else Li @ z

    def fun(z):
        nonlocal cached0
        if cached0 is not None and np.array_equal(z, z0):
            out0 = cached0
            cached0 = None
            return out0
        v_, gp = obj.value_and_grad(sp.points(to_t(z)))
        state["nfev"] += 1
        state["last"] = float(v_)
        g_t = sp.pull(np.asarray(gp, float))
        return float(v_), (g_t if Li is None else Li.T @ g_t)

    def cb(zk):
        state["it"] += 1
        hist.append((state["it"], state["nfev"], state["last"]))
        if state["it"] in snaps:
            snap[state["it"]] = dict(pts=sp.points(to_t(zk)) % 1.0, seconds=time.time() - t0, nfev=state["nfev"], j=state["last"])
        if stop and state["it"] >= stop[0] and hist[-1 - stop[0]][2] - state["last"] < stop[1] * state["last"]:
            state["z"] = np.array(zk)
            raise _Stop

    v0, g0 = fun(z0)
    j0 = v0
    cached0 = (v0, g0)
    hist = [(0, 1, j0)]
    try:
        res = minimize(fun, z0, jac=True, method="L-BFGS-B", callback=cb,
                       options=dict(maxiter=maxiter, maxcor=maxcor, ftol=1e-12, gtol=1e-12))
    except _Stop:
        from scipy.optimize import OptimizeResult
        res = OptimizeResult(x=state["z"], fun=state["last"], nit=state["it"],
                             message=f"STOP: relative decrease of J over {stop[0]} iterations below {stop[1]}")
    pts = sp.points(to_t(res.x)) % 1.0
    info = dict(j0=j0, j1=float(res.fun), nit=int(res.nit), nfev=state["nfev"], seconds=time.time() - t0, hist=hist,
                n_rep=sp.n_rep, n_free=sp.n_free, n_special=sp.n_special, snaps=snap, message=str(res.message),
                method=f"L-BFGS-B maxcor {maxcor}, metric {metric}, initial Hessian {'identity' if hess is None else 'given'}")
    if verbose:
        print(f"    lbfgs_sym ({info['method']}): J {j0:.4e} -> {res.fun:.4e} in {res.nit} iterations, {state['nfev']} evaluations, "
              f"{info['seconds']:.1f} s", flush=True)
    return pts, sp.orbit, info


# ─────────────────────────────────────────────────────────────────────────────
# Hessians
# ─────────────────────────────────────────────────────────────────────────────
def fd_hessian(obj, sp, t, h=1e-3, verbose=False):
    """Hessian of the objective in the reduced variables by central differences of the analytic gradient
    (2 n_free value-and-gradient calls; h in the units of the variables, bohr for metric "cart")."""
    t = np.asarray(t, float)
    H = np.zeros((sp.n_free, sp.n_free))
    for i in range(sp.n_free):
        e = np.zeros(sp.n_free)
        e[i] = h
        gp = sp.pull(np.asarray(obj.value_and_grad(sp.points(t + e))[1], float))
        gm = sp.pull(np.asarray(obj.value_and_grad(sp.points(t - e))[1], float))
        H[:, i] = (gp - gm) / (2 * h)
        if verbose and i % 10 == 0:
            print(f"      fd_hessian column {i} / {sp.n_free}", flush=True)
    return 0.5 * (H + H.T), float(np.abs(H - H.T).max() / max(np.abs(H).max(), 1e-300))


def _flat4(y):
    """(4, n, ns, M) -> (4 ns M, n): rows (alpha, s, mu), alpha = 0 psi, 1..3 d psi / d u_alpha."""
    return jnp.transpose(y, (0, 2, 3, 1)).reshape(-1, y.shape[1])


_GN_KERNELS = {}


def _gn_kernel(nl, nocc, lam_rel, inv_sqrt_n, g_bounds):
    """Cached compiled Gauss-Newton Hessian kernel: hoisted psi4 + gram4 per k, lax.scan over q and k."""
    key = (int(nl), int(nocc), float(lam_rel), float(inv_sqrt_n), tuple(g_bounds))
    if key in _GN_KERNELS:
        return _GN_KERNELS[key]

    @jax.jit
    def kernel(pts, c_psi, g_psi, k_psi, kq_sel, c_probe, Jr):
        nk, nb, ns, _ = c_psi.shape
        m = pts.shape[0]
        nf = Jr.shape[2]
        tables = og._phase_tables_1d(pts, g_bounds)
        ek = jnp.exp((2j * jnp.pi) * (k_psi @ pts.T)) * inv_sqrt_n

        def eval_psi4(a):
            cg, g, ekk, kv = a
            ph = og._phases_from_tables(g, ekk, tables, g_bounds)
            gk = g.astype(pts.dtype) + kv[None, :]
            dph = (2j * jnp.pi) * (gk[:, :, None] * ph[:, None, :])
            ph4 = jnp.concatenate([ph[:, None, :], dph], axis=1).reshape(cg.shape[-1], 4 * m)
            out = (cg.reshape(-1, cg.shape[-1]) @ ph4).reshape(nb, ns, 4, m)
            return jnp.transpose(out, (2, 0, 1, 3))                  # (4, nb, ns, M)

        x4 = jax.lax.map(eval_psi4, (c_psi, g_psi, ek, k_psi))
        gl4, gr4, go4 = jax.lax.map(
            lambda y: tuple(a.reshape(4, ns * m, 4, ns * m) for a in pf._gram_segments(_flat4(y), nl, nocc)), x4)
        idx = jnp.arange(m)
        P = lambda a, b: pf._pair(a, b, ns, m)
        npr = c_probe.shape[1]
        z_g = jnp.zeros((m, m), c_psi.dtype)
        z_e = jnp.zeros((3, m, m), c_psi.dtype)
        z_d = jnp.zeros((3, 3, m, m), c_psi.dtype)
        z_b = jnp.zeros((npr, m), c_psi.dtype)

        def one_q(acc_h, qa):
            kq_row, c_q = qa

            def one_k(acc, ka):
                ik, kp, c_k = ka
                gl, gr, go = gl4[ik], gr4[kp], go4[kp]
                out = []
                for g2 in (gr, go):
                    G = P(gl[0, :, 0], g2[0, :, 0])
                    E = jnp.stack([P(gl[a, :, 0], g2[0, :, 0]) + P(gl[0, :, 0], g2[a, :, 0]) for a in (1, 2, 3)])
                    Dm = jnp.stack([jnp.stack([P(gl[a, :, b], g2[0, :, 0]) + P(gl[a, :, 0], g2[0, :, b])
                                               + P(gl[0, :, b], g2[a, :, 0]) + P(gl[0, :, 0], g2[a, :, b])
                                               for b in (1, 2, 3)]) for a in (1, 2, 3)])
                    out += [G, E, Dm]
                fr = x4[kp, 0].reshape(nb, ns * m)
                t = (c_k.reshape(npr * nl, nb) @ fr).reshape(npr, nl, ns, m)
                bk = jnp.einsum("msu,pmsu->pu", jnp.conj(x4[ik, 0, :nl]), t)
                return tuple(u + v for u, v in zip(acc, tuple(out) + (bk,))), None

            (G, E, Dm, Gd, Ed, Dd, b), _ = jax.lax.scan(
                one_k, (z_g, z_e, z_d, z_g, z_e, z_d, z_b), (jnp.arange(nk), kq_row, jnp.moveaxis(c_q, 1, 0)))
            g = 0.5 * (G + jnp.conj(G.T))
            gd = 0.5 * (Gd + jnp.conj(Gd.T))
            lam = lam_rel * jnp.real(jnp.trace(g)) / m
            chol = jnp.linalg.cholesky(g.at[idx, idx].add(lam))
            cs = lambda rhs: jax.scipy.linalg.solve_triangular(
                chol, jax.scipy.linalg.solve_triangular(chol, rhs, lower=True), lower=True, trans="C")
            a = cs(b.T)
            W = jnp.conj(a) @ a.T
            e_rhs = jnp.conj(jnp.transpose(E, (2, 0, 1))).reshape(m, 3 * m)
            F = jnp.conj(jnp.transpose(cs(e_rhs).reshape(m, 3, m), (1, 2, 0)))  # F_a = E_a (G + lam)^-1
            Eh = jnp.conj(jnp.transpose(E, (0, 2, 1)))
            Edh = jnp.conj(jnp.transpose(Ed, (0, 2, 1)))
            Fh = jnp.conj(jnp.transpose(F, (0, 2, 1)))
            Tv = Dm - jnp.einsum("aij,bjk->abik", F, Eh)
            FG = jnp.einsum("aij,jk->aik", F, gd)
            Tx = (Dd - jnp.einsum("aij,bjk->abik", Ed, Fh) - jnp.einsum("aij,bjk->abik", F, Edh)
                  + jnp.einsum("aij,bjk->abik", FG, Fh))
            hv = 2 * jnp.real(W[None, None] * Tv)
            hx = 2 * jnp.real(W[None, None] * Tx)
            return (acc_h[0] + jnp.einsum("mai,abmn,nbj->ij", Jr, hv, Jr),
                    acc_h[1] + jnp.einsum("mai,abmn,nbj->ij", Jr, hx, Jr)), None

        zh = jnp.zeros((nf, nf), pts.dtype)
        (Hv, Hx), _ = jax.lax.scan(one_q, (zh, zh), (kq_sel, c_probe))
        return Hv, Hx

    _GN_KERNELS[key] = kernel
    return kernel


def gn_hessian(ctx, probes, sp, pts, lam_rel=1e-9, occ_weight=0.5, verbose=False, parts=False):
    """Variable-projection Gauss-Newton matrix of J = (1 - a) J_v + a J_x in the reduced variables of ``sp``
    (O_method.md, Eq. O5-O7), at the fractional points ``pts`` (M, 3) in the order of ``sp``:

        H[(mu a), (nu b)] = sum_q 2 Re { W_q[mu, nu] ( w_v T^v_ab + w_x T^x_ab )[mu, nu] },   H_red = J^T H J,
        W[mu, nu]  = sum_p conj(a_p[mu]) a_p[nu],                a_p = (G + lam)^-1 b_p,
        T^v_ab     = D_ab - E_a (G + lam)^-1 E_b^+,
        T^x_ab     = D'_ab - E'_a Gi E_b^+ - E_a Gi E'_b^+ + E_a Gi G' Gi E_b^+      (' : right window = occupied),
        E_a[mu, nu]  = sum_P d_a rho_P(mu) conj(rho_P(nu)),   D_ab[mu, nu] = sum_P d_a rho_P(mu) conj(d_b rho_P(nu)),

    all from the band Grams of (psi, grad psi) at the points (16 blocks per window and k).  Cost: one (4 n_s M)^2
    Gram per window and k (hoisted over q), one batched 3 M solve and about 30 M^3 products per q.  Returns
    H (n_free, n_free) [and with ``parts`` also (H_v, H_x) unweighted]."""
    store, inv = ctx.store, 1.0 / np.sqrt(ctx.wfn.n_r)
    kq_sel = jnp.asarray(np.asarray(ctx.kq)[probes.qs], jnp.int32)
    nv, nx = float(probes.norm.sum()), float(probes.norm_occ.sum())
    pts_d = jnp.asarray(pts, jnp.float64)
    m = pts_d.shape[0]
    g_bounds = getattr(store, "_g_bounds", None) or og._g_bounds(store.g)
    Jr = jnp.asarray(sp.J.reshape(m, 3, sp.n_free))
    kernel = _gn_kernel(ctx.nl, ctx.nocc, lam_rel, inv, g_bounds)
    Hv_d, Hx_d = kernel(pts_d, store.c, store.g, store.k, kq_sel, probes.c, Jr)
    Hv, Hx = np.asarray(Hv_d), np.asarray(Hx_d)
    if verbose:
        print(f"      gn_hessian {len(probes.qs)} q done", flush=True)
    Hv, Hx = 0.5 * (Hv + Hv.T) / nv, 0.5 * (Hx + Hx.T) / nx
    H = (1.0 - occ_weight) * Hv + occ_weight * Hx
    return (H, Hv, Hx) if parts else H


# ─────────────────────────────────────────────────────────────────────────────
# the recommended scheme
# ─────────────────────────────────────────────────────────────────────────────
def optimise_two_phase(obj, ctx, probes, pts0, orbit_id, sym, avec, maxiter=25, switch=10, snaps=(), verbose=True,
                       lam_rel=1e-9, occ_weight=0.5, **kw):
    """Trust-region BFGS from the scaled identity; at evaluation ``switch`` the model Hessian is replaced by the
    variable-projection Gauss-Newton matrix at the best point so far (one ``gn_hessian``), BFGS updates continue.
    ``maxiter`` objective evaluations after the first.  Same return as ``optimise_sym`` (notes/O_method.md
    section 5; ``lam_rel`` / ``occ_weight`` must be those of ``obj``)."""
    sp = OrbitParam(pts0, orbit_id, sym, avec)
    gn = lambda p: gn_hessian(ctx, probes, sp, p, lam_rel=lam_rel, occ_weight=occ_weight)
    return optimise_sym(obj, pts0, orbit_id, sym, avec, maxiter=maxiter, snaps=snaps, verbose=verbose, hess=gn,
                        start_identity=True, update="bfgs", refresh_at=(int(switch),), **kw)


def optimise_lbfgs_gn(obj, ctx, probes, pts0, orbit_id, sym, avec, maxiter=22, k1=10, snaps=(), verbose=True,
                      lam_rel=1e-9, occ_weight=0.5, **kw):
    """``k1`` iterations of ``lbfgs_sym`` (L-BFGS-B, Cartesian orbit variables), then ``maxiter`` evaluations of
    trust-region BFGS whose model starts from the Gauss-Newton matrix at the point reached (one ``gn_hessian``).
    ``snaps`` count evaluations of the second phase; ``info["nfev"]`` / ``["seconds"]`` are totals, ``info["phase1"]``
    the first phase.  Same return as ``optimise_sym`` (notes/O_method.md section 5)."""
    pa, orba, ia = lbfgs_sym(obj, pts0, orbit_id, sym, avec, maxiter=k1, verbose=verbose)
    sp = OrbitParam(pa, orba, sym, avec)
    gn = lambda p: gn_hessian(ctx, probes, sp, p, lam_rel=lam_rel, occ_weight=occ_weight)
    p1, orb, info = optimise_sym(obj, pa, orba, sym, avec, maxiter=maxiter, snaps=snaps, verbose=verbose, hess=gn,
                                 update="bfgs", **kw)
    info.update(j0=ia["j0"], nfev=info["nfev"] + ia["nfev"], seconds=info["seconds"] + ia["seconds"],
                phase1={k: ia[k] for k in ("j1", "nfev", "seconds")})
    return p1, orb, info
