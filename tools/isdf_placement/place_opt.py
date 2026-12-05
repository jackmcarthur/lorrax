"""place_opt: a second-order optimiser for the orbit-closed placement of ISDF points (speed campaign, lane O,
2026-12-03; Wave 7 orbit-multiplicity preconditioning & sharded/streamed upper-triangular gn_hessian, 2026-12-04).

Drop-in for ``place_mem.optimise_sym`` / ``opt_lib.Objective.optimise_symmetric``: any objective
with ``value_and_grad(pts) -> (value, d value / d pts (M, 3))`` works.

  OrbitParam        the orbit-closed parametrisation in REDUCED variables t (n_free,):
                    one orthonormal Cartesian basis (bohr) of the fixed directions per orbit representative,
                    plus optional exact orbit-multiplicity metric preconditioning D_aa = sqrt(m_a) so that
                    J_cart^T J_cart = I (removes up to 48x diagonal Hessian imbalance on iteration 0 for zero cost!).
  optimise_sym      trust-region quasi-Newton in the reduced variables.
  gn_hessian        variable-projection (Kaufman) Gauss-Newton matrix of J = (1 - a) J_v + a J_x in the reduced
                    variables: sharded over q across the device mesh via shard_map, byte-bounded k-streaming of
                    gram4 (eliminating the 49 GB single-GPU OOM), and upper-triangular (a <= b) blocks only
                    (33% fewer M x M GEMMs & HBM, 37.5% fewer Gram blocks).
  fd_hessian        central finite differences of the analytic gradient in the reduced variables (diagnosis).
  lbfgs_sym         THE DEFAULT: scipy L-BFGS-B in the reduced variables with exact orbit-multiplicity metric
                    preconditioning (default enabled via ``multiplicity_precond=True``).
"""
from __future__ import annotations

import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as PS

import offgrid_lib as og
import place_fast as pf

_GN_GRAM4_HBM_FRACTION = 0.15
_UPPER_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


# ─────────────────────────────────────────────────────────────────────────────
# parametrisation
# ─────────────────────────────────────────────────────────────────────────────
class OrbitParam:
    """Reduced orbit-closed parametrisation.  ``metric``: "cart" (variables are Cartesian lengths in bohr along
    an orthonormal basis of each fixed set) or "frac" (orthonormal in fractional coordinates).
    ``multiplicity_precond``: when True, scales each orbit's basis by 1 / sqrt(m_r) (D_aa = sqrt(m_a)) so
    that the Cartesian Jacobian columns are unit-norm orthonormal (J_cart^T J_cart = I), removing up to 48x
    multiplicity-induced diagonal Hessian conditioning imbalance at zero extra cost.

    Attributes: n_free, n_rep, n_per (images per orbit), var_orbit (n_free,), var_dim (n_free,: 3 general,
    2 plane, 1 line), var_mult (n_free,), mult_scale (n_free,: sqrt(m_a)), J (3 M, n_free), base (M, 3),
    orbit (M,) orbit id of every point (points ordered by orbit)."""

    def __init__(self, pts0, orbit_id, sym, avec, metric="cart", multiplicity_precond=False):
        R, Rinv, tau = sym
        pts0 = np.asarray(pts0, float)
        avec = np.asarray(avec, float)
        offsets = og.min_image_offsets(avec)
        orbit_id = np.asarray(orbit_id)
        at, ati = avec.T, np.linalg.inv(avec.T)                      # r_cart = avec^T r_frac (rows of avec: lattice vectors)
        reps, bases, img_ops, img_shift = [], [], [], []
        order = np.argsort(orbit_id, kind="stable")
        sorted_oid = orbit_id[order]
        _, split_idx = np.unique(sorted_oid, return_index=True)
        groups = np.split(pts0[order], split_idx[1:]) if len(pts0) > 0 else []
        for members in groups:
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
            if multiplicity_precond:
                basis = basis / np.sqrt(float(len(ops)))             # D_aa = sqrt(m_a) => J_cart^T J_cart = I
            bases.append(basis)
            img_ops.append(np.array(ops))
            img_shift.append(np.array(shifts))
        self.reps0 = np.array(reps)
        self.n_rep = len(reps)
        self.n_per = np.array([len(o) for o in img_ops])
        self.n_sym = len(R)
        self.multiplicity_precond = bool(multiplicity_precond)
        self.orbit = np.repeat(np.arange(self.n_rep), self.n_per)
        op_of = np.concatenate(img_ops)
        rinv_pt = np.asarray(Rinv)[op_of].astype(float)
        self._rinv_pt = rinv_pt
        self.base = np.einsum("pij,pj->pi", rinv_pt, self.reps0[self.orbit]) + (np.asarray(tau)[op_of] + np.concatenate(img_shift))
        dims = [b.shape[1] for b in bases]
        self.n_free = int(sum(dims))
        self.var_orbit = np.repeat(np.arange(self.n_rep), dims)
        self.var_dim = np.repeat(dims, dims)
        self.var_mult = self.n_per[self.var_orbit].astype(float)
        self.mult_scale = np.sqrt(self.var_mult)                     # D_aa = sqrt(m_a)
        self._b_pad = np.zeros((self.n_rep, 3, 3))
        var_pos = []
        for r, b in enumerate(bases):
            d = b.shape[1]
            self._b_pad[r, :, :d] = b
            var_pos.extend(3 * r + k for k in range(d))
        self._var_pos = np.asarray(var_pos, dtype=np.intp)
        # Compact block-sparse per-point orbit Jacobian K[p, a, k] = (Rinv[p] @ B_pad[orbit[p]])[a, k]: (M, 3, 3).
        # Avoids materializing dense (3M, n_free) J (7.2 GB at M=10k) while matching J identically.
        self._K = np.einsum("pij,pjk->pik", self._rinv_pt, self._b_pad[self.orbit])
        self._J_cache = None
        self.n_special = int(np.sum(self.n_per < self.n_sym))

    @property
    def J(self):
        if self._J_cache is None:
            m = len(self.orbit)
            j_full = np.zeros((m, 3, 3 * self.n_rep), dtype=np.float64)
            if m > 0:
                p_idx = np.arange(m)
                r_idx = self.orbit
                for k in range(3):
                    j_full[p_idx, :, 3 * r_idx + k] = self._K[:, :, k]
            self._J_cache = j_full[:, :, self._var_pos].reshape(3 * m, self.n_free)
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
                 refresh_at=(), start_identity=False, multiplicity_precond=True):
    """Trust-region quasi-Newton over the reduced orbit variables."""
    use_mpre = bool(multiplicity_precond) and (hess is None)
    sp = OrbitParam(pts0, orbit_id, sym, avec, metric=metric, multiplicity_precond=use_mpre)
    t0 = time.time()
    nfev, t_hess, n_hess = 0, 0.0, 0
    has_og = hasattr(obj, "_orbit_grad")
    prev_og = getattr(obj, "_orbit_grad", False)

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

    if has_og:
        obj._orbit_grad = True
    try:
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
    finally:
        if has_og:
            obj._orbit_grad = prev_og

    pts = sp.points(x) % 1.0
    info = dict(j0=j0, j1=f, nit=n_acc, nfev=nfev, seconds=time.time() - t0, seconds_first_call=t_first,
                seconds_hessian=t_hess, n_hessian=n_hess, n_rep=sp.n_rep, n_free=sp.n_free, n_special=sp.n_special,
                snaps=snap, hist=hist, multiplicity_precond=use_mpre,
                method=f"trust-region {update}, initial Hessian "
                f"{'identity' if hess is None or start_identity else precond}, refresh {refresh}, refresh at {tuple(refresh_at)}, metric {metric}")
    if verbose:
        print(f"    place_opt ({info['method']}; {sp.n_rep} representatives, {sp.n_free} free parameters): J {j0:.4e} -> "
              f"{f:.4e} in {nfev} evaluations ({n_acc} accepted), {info['seconds']:.1f} s of which Hessian {t_hess:.1f} s",
              flush=True)
    return pts, sp.orbit, info


class _Stop(Exception):
    pass


def lbfgs_sym(obj, pts0, orbit_id, sym, avec, maxiter=80, snaps=(), verbose=True, maxcor=20, metric="cart", hess=None,
              stop=None, multiplicity_precond=True):
    """scipy L-BFGS-B in the reduced variables with exact orbit-multiplicity preconditioning D_aa = sqrt(m_a).

    ``multiplicity_precond=True`` (default when ``hess is None``): solves in coordinates z = D t (D_aa = sqrt(m_a))
    so every reduced variable moves an equal Euclidean total displacement across all images in its orbit,
    eliminating up to 48x diagonal Hessian conditioning imbalance on iteration 0 for zero extra compute.
    With ``hess`` (n_free, n_free) positive definite: the variables are changed to L^T t (H = L L^T).
    ``stop = (w, r)``: stop at the first iteration k >= w with (J_{k-w} - J_k) < r J_k.
    """
    from scipy.optimize import minimize
    use_mpre = bool(multiplicity_precond) and (hess is None)
    sp = OrbitParam(pts0, orbit_id, sym, avec, metric=metric, multiplicity_precond=use_mpre)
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
    has_og = hasattr(obj, "_orbit_grad")
    prev_og = getattr(obj, "_orbit_grad", False)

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

    if has_og:
        obj._orbit_grad = True
    try:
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
    finally:
        if has_og:
            obj._orbit_grad = prev_og

    pts = sp.points(to_t(res.x)) % 1.0
    info = dict(j0=j0, j1=float(res.fun), nit=int(res.nit), nfev=state["nfev"], seconds=time.time() - t0, hist=hist,
                n_rep=sp.n_rep, n_free=sp.n_free, n_special=sp.n_special, snaps=snap, message=str(res.message),
                multiplicity_precond=use_mpre,
                method=f"L-BFGS-B maxcor {maxcor}, metric {metric}, "
                       f"precond {'multiplicity' if use_mpre else ('hess' if hess is not None else 'identity')}")
    if verbose:
        print(f"    lbfgs_sym ({info['method']}): J {j0:.4e} -> {res.fun:.4e} in {res.nit} iterations, {state['nfev']} evaluations, "
              f"{info['seconds']:.1f} s", flush=True)
    return pts, sp.orbit, info


# ─────────────────────────────────────────────────────────────────────────────
# Hessians (sharded across mesh, k-streamed gram4, upper-triangular blocks)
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


def _gram_cross_segments(fa, fb, nl, nocc):
    """Disjoint-slab cross-Grams (A^L, A^R, A^occ) for fa @ fb^H (B columns of GEMM total)."""
    e1, e2 = min(nl, nocc), max(nl, nocc)
    s1 = fa[:, :e1] @ jnp.conj(fb[:, :e1].T)
    s2 = s1 + (fa[:, e1:e2] @ jnp.conj(fb[:, e1:e2].T)) if e2 > e1 else s1
    s3 = s2 + (fa[:, e2:] @ jnp.conj(fb[:, e2:].T)) if fa.shape[1] > e2 else s2
    return (s1 if nl == e1 else s2), s3, (s1 if nocc == e1 else s2)


def _gram_cross_l(fa, fb, nl):
    """Left-window cross-Gram A^L = fa[:, :nl] @ fb[:, :nl]^H."""
    return fa[:, :nl] @ jnp.conj(fb[:, :nl].T)


def _gram_cross_ro(fa, fb, nocc):
    """Right + occupied cross-Grams (A^R, A^occ) from disjoint [0, nocc) and [nocc, B) slabs."""
    go = fa[:, :nocc] @ jnp.conj(fb[:, :nocc].T)
    gr = go + (fa[:, nocc:] @ jnp.conj(fb[:, nocc:].T)) if fa.shape[1] > nocc else go
    return gr, go


_GN_KERNELS = {}


def _pull_hess_block_sparse(h_mm, ka, kb, orbit_idx, var_pos, n_rep):
    """Exact block-sparse ``J_a^T H J_b`` in ``O(M^2 + n_rep M)`` using compact ``(M, 3)`` orbit Jacobians.

    Avoids materializing dense ``(3M, n_free)`` ``J`` (7.2 GB at M=10k) and cuts the ``O(M^2 n_free)``
    dense GEMM to two sorted ``segment_sum`` contractions over orbit representatives.
    """
    # Step 1: S[q, i] = sum_{p in orb(i)} Ka[p, k(i)] * H[p, q] -> (M, n_free)
    s_cols = [
        jax.ops.segment_sum(
            ka[:, k1:k1 + 1] * h_mm, orbit_idx, num_segments=n_rep, indices_are_sorted=True)
        for k1 in (0, 1, 2)
    ]
    s_mat = jnp.stack(s_cols, axis=1).reshape(3 * n_rep, -1)[var_pos, :].T  # (M, n_free)
    # Step 2: B[j, i] = sum_{q in orb(j)} Kb[q, k(j)] * S[q, i] -> transpose to (n_free, n_free)
    b_cols = [
        jax.ops.segment_sum(
            kb[:, k2:k2 + 1] * s_mat, orbit_idx, num_segments=n_rep, indices_are_sorted=True)
        for k2 in (0, 1, 2)
    ]
    return jnp.stack(b_cols, axis=1).reshape(3 * n_rep, -1)[var_pos, :].T


def _gn_kernel(mesh, nl, nocc, lam_rel, inv_sqrt_n, g_bounds, stream_k, n_rep):
    """Cached mesh-sharded Gauss-Newton Hessian kernel.

    - Shards q across ``mesh`` via ``shard_map`` with 1 tiny ``lax.psum`` on (2, nf, nf).
    - Computes ONLY the 10 unique Hermitian Gram blocks (0 <= alpha <= beta <= 3: 37.5% fewer Gram GEMMs)
      and ONLY the 6 upper-triangular spatial blocks (a <= b: 33% fewer M x M GEMMs & HBM).
    - Applies compact block-sparse ``(M, 3, 3)`` orbit Jacobians directly via ``segment_sum`` (O(M^2)
      instead of O(M^2 n_free), zero dense ``(3M, n_free)`` ``J`` allocation).
    - When ``stream_k=True`` (automatic when hoisted 10-block gram4 exceeds 15% of rank HBM budget),
      streams gram4 per k inside ``one_k``, cutting NiO single-GPU HBM from ~49-109 GB to ~4 GB.
    """
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    c_axes = axes if n_dev > 1 else ()
    key = (tuple(mesh.devices.flat), axes, int(nl), int(nocc), float(lam_rel),
           float(inv_sqrt_n), tuple(g_bounds), bool(stream_k), int(n_rep))
    if key in _GN_KERNELS:
        return _GN_KERNELS[key]

    # 10 unique (alpha, beta) pairs: 0=(0,0), 1=(1,0), 2=(2,0), 3=(3,0), 4..9=(a+1, b+1) for (a,b) in _UPPER_PAIRS
    blk_pairs = ((0, 0), (1, 0), (2, 0), (3, 0), (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))

    def body(pts, c_psi, g_psi, k_psi, k_jac, orbit_idx, var_pos, kq_loc, c_probe_loc, w_loc):
        nk, nb, ns, _ = c_psi.shape
        m = pts.shape[0]
        nf = var_pos.shape[0]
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

        x4 = lax.map(eval_psi4, (c_psi, g_psi, ek, k_psi))          # (nk, 4, nb, ns, M)

        if not stream_k:
            def _hoist_k(y4):
                # y4: (4, nb, ns, M) -> 10 unique blocks each for (L, R, occ): (10, 3, nsm, nsm)
                fs = [pf._flat(y4[i]) for i in range(4)]
                blks = []
                for a_i, b_i in blk_pairs:
                    blks.append(jnp.stack(_gram_cross_segments(fs[a_i], fs[b_i], nl, nocc), axis=0))
                return jnp.stack(blks, axis=0)

            g10 = lax.map(_hoist_k, x4)                             # (nk, 10, 3, nsm, nsm)
        else:
            g10 = None

        idx = jnp.arange(m)
        P = lambda a, b: pf._pair(a, b, ns, m)
        npr = c_probe_loc.shape[1]
        z_g = jnp.zeros((m, m), c_psi.dtype)
        z_e = jnp.zeros((3, m, m), c_psi.dtype)
        z_d = jnp.zeros((6, m, m), c_psi.dtype)
        z_b = jnp.zeros((npr, m), c_psi.dtype)

        def one_q(acc_h, qa):
            kq_row, c_q, w_q = qa

            def one_k(acc, ka):
                ik, kp, c_k = ka
                if stream_k:
                    fl = [pf._flat(x4[ik, i, :nl]) for i in range(4)]
                    fr4 = [pf._flat(x4[kp, i]) for i in range(4)]
                    # Base 4 blocks: (0,0), (1,0), (2,0), (3,0)
                    gl_0 = [fl[i] @ jnp.conj(fl[0].T) for i in range(4)]
                    gro_0 = [_gram_cross_ro(fr4[i], fr4[0], nocc) for i in range(4)]
                    gr_0 = [x[0] for x in gro_0]
                    go_0 = [x[1] for x in gro_0]

                    G = P(gl_0[0], gr_0[0])
                    Gd = P(gl_0[0], go_0[0])
                    E = jnp.stack([P(gl_0[a], gr_0[0]) + P(gl_0[0], gr_0[a]) for a in (1, 2, 3)])
                    Ed = jnp.stack([P(gl_0[a], go_0[0]) + P(gl_0[0], go_0[a]) for a in (1, 2, 3)])

                    # Hermitian transposes A[0, b] = conj(A[b, 0].T)
                    gl_0h = [jnp.conj(gl_0[b].T) for b in (1, 2, 3)]
                    gr_0h = [jnp.conj(gr_0[b].T) for b in (1, 2, 3)]
                    go_0h = [jnp.conj(go_0[b].T) for b in (1, 2, 3)]

                    dm_list, dd_list = [], []
                    for a, b in _UPPER_PAIRS:
                        da, db = a + 1, b + 1
                        gl_ab = _gram_cross_l(fl[da], fl[db], nl)
                        gr_ab, go_ab = _gram_cross_ro(fr4[da], fr4[db], nocc)
                        dm_list.append(
                            P(gl_ab, gr_0[0]) + P(gl_0[da], gr_0h[b])
                            + P(gl_0h[b], gr_0[da]) + P(gl_0[0], gr_ab))
                        dd_list.append(
                            P(gl_ab, go_0[0]) + P(gl_0[da], go_0h[b])
                            + P(gl_0h[b], go_0[da]) + P(gl_0[0], go_ab))
                    Dm_u = jnp.stack(dm_list, axis=0)
                    Dd_u = jnp.stack(dd_list, axis=0)
                else:
                    gl = g10[ik, :, 0]                              # (10, nsm, nsm)
                    gr = g10[kp, :, 1]
                    go = g10[kp, :, 2]
                    G = P(gl[0], gr[0])
                    Gd = P(gl[0], go[0])
                    E = jnp.stack([P(gl[a], gr[0]) + P(gl[0], gr[a]) for a in (1, 2, 3)])
                    Ed = jnp.stack([P(gl[a], go[0]) + P(gl[0], go[a]) for a in (1, 2, 3)])
                    gl_0h = [jnp.conj(gl[b].T) for b in (1, 2, 3)]
                    gr_0h = [jnp.conj(gr[b].T) for b in (1, 2, 3)]
                    go_0h = [jnp.conj(go[b].T) for b in (1, 2, 3)]
                    dm_list, dd_list = [], []
                    for u_idx, (a, b) in enumerate(_UPPER_PAIRS):
                        da, ab_slot = a + 1, 4 + u_idx
                        dm_list.append(
                            P(gl[ab_slot], gr[0]) + P(gl[da], gr_0h[b])
                            + P(gl_0h[b], gr[da]) + P(gl[0], gr[ab_slot]))
                        dd_list.append(
                            P(gl[ab_slot], go[0]) + P(gl[da], go_0h[b])
                            + P(gl_0h[b], go[da]) + P(gl[0], go[ab_slot]))
                    Dm_u = jnp.stack(dm_list, axis=0)
                    Dd_u = jnp.stack(dd_list, axis=0)

                fr = x4[kp, 0].reshape(nb, ns * m)
                t = (c_k.reshape(npr * nl, nb) @ fr).reshape(npr, nl, ns, m)
                bk = jnp.einsum("msu,pmsu->pu", jnp.conj(x4[ik, 0, :nl]), t)
                return (acc[0] + G, acc[1] + E, acc[2] + Dm_u,
                        acc[3] + Gd, acc[4] + Ed, acc[5] + Dd_u, acc[6] + bk), None

            (G, E, Dm_u, Gd, Ed, Dd_u, b), _ = lax.scan(
                one_k, (z_g, z_e, z_d, z_g, z_e, z_d, z_b),
                (jnp.arange(nk, dtype=jnp.int32), kq_row, jnp.moveaxis(c_q, 1, 0)))

            g = 0.5 * (G + jnp.conj(G.T))
            gd = 0.5 * (Gd + jnp.conj(Gd.T))
            lam = lam_rel * jnp.real(jnp.trace(g)) / m
            chol = jnp.linalg.cholesky(g.at[idx, idx].add(lam))
            cs = lambda rhs: jax.scipy.linalg.solve_triangular(
                chol, jax.scipy.linalg.solve_triangular(chol, rhs, lower=True), lower=True, trans="C")
            a_sol = cs(b.T)
            W = jnp.conj(a_sol) @ a_sol.T
            e_rhs = jnp.conj(jnp.transpose(E, (2, 0, 1))).reshape(m, 3 * m)
            F = jnp.conj(jnp.transpose(cs(e_rhs).reshape(m, 3, m), (1, 2, 0)))  # F_a = E_a (G + lam)^-1
            Eh = jnp.conj(jnp.transpose(E, (0, 2, 1)))
            Edh = jnp.conj(jnp.transpose(Ed, (0, 2, 1)))
            Fh = jnp.conj(jnp.transpose(F, (0, 2, 1)))
            FG = jnp.einsum("aij,jk->aik", F, gd)

            # Upper-triangular (a <= b) blocks ONLY (6 instead of 9: 33% fewer M x M GEMMs & HBM!)
            hv_q = jnp.zeros((nf, nf), pts.dtype)
            hx_q = jnp.zeros((nf, nf), pts.dtype)
            for u_idx, (a, b_i) in enumerate(_UPPER_PAIRS):
                tv_ab = Dm_u[u_idx] - (F[a] @ Eh[b_i])
                tx_ab = (Dd_u[u_idx] - (Ed[a] @ Fh[b_i]) - (F[a] @ Edh[b_i]) + (FG[a] @ Fh[b_i]))
                hv_ab = 2.0 * jnp.real(W * tv_ab)
                hx_ab = 2.0 * jnp.real(W * tx_ab)
                ka = k_jac[:, a, :]
                kb = k_jac[:, b_i, :]
                bv = _pull_hess_block_sparse(hv_ab, ka, kb, orbit_idx, var_pos, n_rep)
                bx = _pull_hess_block_sparse(hx_ab, ka, kb, orbit_idx, var_pos, n_rep)
                if a == b_i:
                    hv_q = hv_q + bv
                    hx_q = hx_q + bx
                else:
                    hv_q = hv_q + bv + bv.T
                    hx_q = hx_q + bx + bx.T
            return (acc_h[0] + w_q * hv_q, acc_h[1] + w_q * hx_q), None

        zh = jnp.zeros((nf, nf), pts.dtype)
        (Hv, Hx), _ = lax.scan(one_q, (zh, zh), (kq_loc, c_probe_loc, w_loc))
        stacked = jnp.stack([Hv, Hx], axis=0)
        if c_axes:
            stacked = lax.psum(stacked, c_axes)
        return stacked[0], stacked[1]

    rep, by_all = PS(), PS(axes)
    fn = jax.jit(shard_map(
        body, mesh=mesh,
        in_specs=(rep, rep, rep, rep, rep, rep, rep, by_all, by_all, by_all),
        out_specs=(rep, rep), check_vma=False))
    _GN_KERNELS[key] = fn
    return fn


def _get_gn_psi_rep(ctx, mesh):
    """Cached replicated ``(c, g, k)`` on ``mesh`` for ``gn_hessian`` without per-call D2H/H2D bounce."""
    store = ctx.store
    refs = (store.c, store.g, store.k)
    prev_refs = getattr(ctx, "_gn_psi_refs", None)
    if prev_refs is None or any(a is not b for a, b in zip(prev_refs, refs)):
        ctx._gn_psi_cache = {}
        ctx._gn_psi_refs = refs
    cache = ctx._gn_psi_cache
    axes = tuple(mesh.axis_names)
    key = (tuple(mesh.devices.flat), axes)
    cached = cache.get(key)
    if cached is not None:
        return cached
    rep = NamedSharding(mesh, PS())
    placed = tuple(
        pf.device_put_process_local(a if isinstance(a, jax.Array) else np.asarray(a), rep)
        for a in refs
    )
    cache.clear()                                                   # 1-slot cache: release prior mesh immediately
    cache[key] = placed
    return placed


def gn_hessian(ctx, probes, sp, pts, lam_rel=1e-9, occ_weight=0.5, verbose=False, parts=False,
               mesh=None, stream_k="auto"):
    """Variable-projection Gauss-Newton matrix of J = (1 - a) J_v + a J_x in the reduced variables of ``sp``
    at the fractional points ``pts`` (M, 3) in the order of ``sp``.

    Sharded over q across ``mesh`` (default: all devices) via ``shard_map``, with byte-bounded k-streaming
    of gram4 and upper-triangular (a <= b) blocks only (33% fewer M x M GEMMs & HBM).
    Returns H (n_free, n_free) [and with ``parts=True`` also (H_v, H_x) unweighted]."""
    if stream_k not in ("auto", True, False):
        raise ValueError(f"stream_k must be 'auto', True, or False; got {stream_k!r}")
    mesh = pf.default_mesh() if mesh is None else mesh
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    budget = pf._rank_hbm_budget_bytes(mesh)

    store, inv = ctx.store, 1.0 / np.sqrt(ctx.wfn.n_r)
    pts_np = np.asarray(pts, dtype=np.float64)
    m = pts_np.shape[0]
    nk, _, ns, _ = store.c.shape
    g_bounds = getattr(store, "_g_bounds", None) or og._g_bounds(store.g)

    # Byte-driven streaming decision for the 10-block gram4 stack
    if stream_k == "auto":
        hoist_bytes = int(nk) * 10 * 3 * (int(ns) * int(m)) ** 2 * 16
        stream_now = hoist_bytes > int(_GN_GRAM4_HBM_FRACTION * budget)
    else:
        stream_now = bool(stream_k)

    kq_raw = np.asarray(ctx.kq, np.int32)[probes.qs]
    nq = len(probes.qs)
    pad = (-nq) % n_dev
    sel_p = np.concatenate([np.arange(nq, dtype=np.int32), np.zeros(pad, dtype=np.int32)])
    kq_pad = kq_raw[sel_p]
    w_pad = np.concatenate([np.ones(nq, dtype=np.float64), np.zeros(pad, dtype=np.float64)])
    c_pad = probes.c if pad == 0 else probes.c[jnp.asarray(sel_p)]

    rep = NamedSharding(mesh, PS())
    by_all = NamedSharding(mesh, PS(axes))
    put_rep = lambda a: pf.device_put_process_local(a if isinstance(a, jax.Array) else np.asarray(a), rep)
    put_sh = lambda a: pf.device_put_process_local(a, by_all)

    c_rep, g_rep, k_rep = _get_gn_psi_rep(ctx, mesh)
    nv, nx = float(probes.norm.sum()), float(probes.norm_occ.sum())
    kernel = _gn_kernel(mesh, ctx.nl, ctx.nocc, lam_rel, inv, g_bounds, stream_now, sp.n_rep)
    Hv_d, Hx_d = kernel(
        put_rep(pts_np), c_rep, g_rep, k_rep,
        put_rep(sp._K), put_rep(sp.orbit.astype(np.int32)), put_rep(sp._var_pos.astype(np.int32)),
        put_sh(kq_pad), put_sh(c_pad), put_sh(w_pad))
    Hv = np.asarray(Hv_d.addressable_data(0))
    Hx = np.asarray(Hx_d.addressable_data(0))
    if verbose:
        print(f"      gn_hessian {nq} q done (n_dev={n_dev}, stream_k={stream_now})", flush=True)
    Hv, Hx = 0.5 * (Hv + Hv.T) / nv, 0.5 * (Hx + Hx.T) / nx
    H = (1.0 - occ_weight) * Hv + occ_weight * Hx
    return (H, Hv, Hx) if parts else H


# ─────────────────────────────────────────────────────────────────────────────
# the recommended scheme
# ─────────────────────────────────────────────────────────────────────────────
def optimise_two_phase(obj, ctx, probes, pts0, orbit_id, sym, avec, maxiter=25, switch=10, snaps=(), verbose=True,
                       lam_rel=1e-9, occ_weight=0.5, **kw):
    """Trust-region BFGS from the scaled identity; at evaluation ``switch`` the model Hessian is replaced by the
    variable-projection Gauss-Newton matrix at the best point so far (one ``gn_hessian``), BFGS updates continue."""
    sp = OrbitParam(pts0, orbit_id, sym, avec)
    gn = lambda p: gn_hessian(ctx, probes, sp, p, lam_rel=lam_rel, occ_weight=occ_weight)
    return optimise_sym(obj, pts0, orbit_id, sym, avec, maxiter=maxiter, snaps=snaps, verbose=verbose, hess=gn,
                        start_identity=True, update="bfgs", refresh_at=(int(switch),), **kw)


def optimise_lbfgs_gn(obj, ctx, probes, pts0, orbit_id, sym, avec, maxiter=22, k1=10, snaps=(), verbose=True,
                      lam_rel=1e-9, occ_weight=0.5, **kw):
    """``k1`` iterations of ``lbfgs_sym`` (L-BFGS-B, Cartesian orbit variables), then ``maxiter`` evaluations of
    trust-region BFGS whose model starts from the Gauss-Newton matrix at the point reached (one ``gn_hessian``)."""
    pa, orba, ia = lbfgs_sym(obj, pts0, orbit_id, sym, avec, maxiter=k1, verbose=verbose)
    sp = OrbitParam(pa, orba, sym, avec)
    gn = lambda p: gn_hessian(ctx, probes, sp, p, lam_rel=lam_rel, occ_weight=occ_weight)
    p1, orb, info = optimise_sym(obj, pa, orba, sym, avec, maxiter=maxiter, snaps=snaps, verbose=verbose, hess=gn,
                                 update="bfgs", **kw)
    info.update(j0=ia["j0"], nfev=info["nfev"] + ia["nfev"], seconds=info["seconds"] + ia["seconds"],
                phase1={k: ia[k] for k in ("j1", "nfev", "seconds")})
    return p1, orb, info
