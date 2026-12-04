"""Check of place_opt (orbit variables, trust-region step, Gauss-Newton matrix, optimiser) on the Si harness.

    t22_place_opt.py [si|hbn] [N=336]     Si: 2 atoms, 8 k (2x2x2), L 1-16, R 1-52, 8 occupied (CPU node, about 3 min)

 1. OrbitParam: points(0) are the input points (grouped by orbit); a random displacement keeps the set closed under every operation;
    the columns of the map are orthonormal (Cartesian metric);
 2. reduced gradient (pull of the analytic gradient) against a central difference of J along a random direction;
 3. tr_step: inside the radius, never worse than the Cauchy point, equal to the Newton step when that is inside;
    indefinite matrices included (the step then sits on the boundary);
 4. gn_hessian: symmetric, positive semi-definite, and it reproduces the stiff end of the exact Hessian (central
    differences of the analytic gradient): the largest eigenvalue to 20 % and the median diagonal ratio to 30 %;
 5. optimise_sym: 10 evaluations lower J at least three-fold, the reported value is the objective at the returned
    points, every snapshot is closed; lbfgs_sym in the same variables and optimise_lbfgs_gn (10 L-BFGS-B iterations,
    then 10 trust-region evaluations from the Gauss-Newton matrix): same checks.
Prints ALL PASS.
"""
import sys
import time

import numpy as np
import jax.numpy as jnp

import exp_common as ec
try:
    import mat_common  # noqa: F401  (registers the ten table crystals; only in the first campaign's lane)
except ImportError:
    pass
import place_lib as pl
import place_opt as po

try:
    import place_mem as pm
    make_obj = lambda ctx, P: pm.StagedObjective(ctx, P, mode="cache", occ_weight=0.5)
except ImportError:  # the reference objective of the first campaign has the same interface
    import place_nio as pn
    make_obj = lambda ctx, P: pn.QObjective(ctx, P, occ_weight=0.5)

name = sys.argv[1] if len(sys.argv) > 1 else "si"
n_c = int(sys.argv[2]) if len(sys.argv) > 2 else 336
ok = True


def check(label, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'ok' if cond else 'FAIL'}] {label} {detail}", flush=True)


S = ec.Setup(name)
P = pl.Probes(S.ctx, n_rand=32, seed=0, q_subset=S.q_subset)
obj = make_obj(S.ctx, P)
pts0, oid = S.select_sym(n_c, 0)
sym, avec = S.sym, S.w.avec
sp = po.OrbitParam(pts0, oid, sym, avec)
rng = np.random.default_rng(0)
fg = lambda t: obj.value_and_grad(jnp.asarray(sp.points(t)))
print(f"{name}: {len(pts0)} points, {sp.n_rep} representatives, {sp.n_special} on symmetry elements, {sp.n_free} free parameters")

# 1. parametrisation
d = lambda a, b: np.abs((a - b + 0.5) % 1.0 - 0.5).max()
order = np.argsort(np.asarray(oid), kind="stable")                  # OrbitParam keeps the points grouped by orbit
check("points(0) are the input points (grouped by orbit)", d(sp.points(np.zeros(sp.n_free)), np.asarray(pts0)[order]) < 1e-12)
t = 0.05 * rng.standard_normal(sp.n_free)
check("a displaced set is closed under all operations", S.closed_ops(sp.points(t)) == S.n_sym, f"({S.closed_ops(sp.points(t))} of {S.n_sym})")
cart = (sp.J.reshape(-1, 3, sp.n_free).transpose(0, 2, 1) @ np.asarray(avec)).transpose(0, 2, 1).reshape(-1, sp.n_free)
gram = cart.T @ cart
blocks_ok = all(np.allclose(gram[np.ix_(i, i)] / gram[i[0], i[0]], np.eye(len(i)), atol=1e-9)
                for o in np.unique(sp.var_orbit) for i in [np.flatnonzero(sp.var_orbit == o)])
check("orthonormal Cartesian directions within each orbit", blocks_ok)

# 2. gradient
v0, g0 = fg(t)
g_t = sp.pull(np.asarray(g0, float))
u = rng.standard_normal(sp.n_free); u /= np.linalg.norm(u)
h = 1e-4
fd = (float(fg(t + h * u)[0]) - float(fg(t - h * u)[0])) / (2 * h)
check("reduced gradient against a central difference", abs(fd - g_t @ u) < 1e-5 * abs(fd) + 1e-12, f"({g_t @ u:.6e} / {fd:.6e})")

# 3. trust-region step
bad = 0
for trial in range(50):
    n = 12
    A = rng.standard_normal((n, n)); B = A + A.T if trial % 2 else A @ A.T + 0.1 * np.eye(n)
    g = rng.standard_normal(n); delta = 10.0 ** rng.uniform(-2, 1)
    s, pred = po.tr_step(B, g, delta)
    q = lambda x: g @ x + 0.5 * x @ B @ x
    gBg = g @ B @ g
    tau = min(1.0, np.linalg.norm(g) ** 3 / (delta * gBg)) if gBg > 0 else 1.0
    cauchy = -tau * delta * g / np.linalg.norm(g)
    bad += np.linalg.norm(s) > delta * (1 + 1e-8) or q(s) > q(cauchy) + 1e-10 * abs(q(cauchy)) or abs(pred + q(s)) > 1e-8 * abs(q(s))
    if np.linalg.eigvalsh(B).min() > 0:
        sn = -np.linalg.solve(B, g)
        bad += np.linalg.norm(sn) < delta and np.linalg.norm(s - sn) > 1e-6 * np.linalg.norm(sn)
check("tr_step on 50 random models (definite and indefinite)", bad == 0, f"({bad} violations)")

# 4. Gauss-Newton matrix against the exact Hessian
t0 = time.time(); Hgn = po.gn_hessian(S.ctx, P, sp, sp.points(np.zeros(sp.n_free))); t_gn = time.time() - t0
t0 = time.time(); H, asym = po.fd_hessian(obj, sp, np.zeros(sp.n_free)); t_fd = time.time() - t0
w, wg = np.linalg.eigvalsh(H), np.linalg.eigvalsh(Hgn)
ratio = np.median(np.diag(Hgn) / np.diag(H))
print(f"    exact Hessian {w[0]:.3e} .. {w[-1]:.3e} ({int((w < 0).sum())} negative, {t_fd:.1f} s); "
      f"Gauss-Newton {wg[0]:.3e} .. {wg[-1]:.3e} ({t_gn:.1f} s); median diagonal ratio {ratio:.3f}")
check("Gauss-Newton matrix symmetric", np.abs(Hgn - Hgn.T).max() < 1e-10 * np.abs(Hgn).max())
check("Gauss-Newton matrix positive semi-definite", wg[0] > -1e-8 * wg[-1])
check("largest eigenvalue within 20 % of the exact one", abs(wg[-1] / w[-1] - 1) < 0.2, f"({wg[-1] / w[-1]:.3f})")
check("median diagonal ratio within 30 %", abs(ratio - 1) < 0.3)

# 5. optimisers
for label, run in (("optimise_sym (trust region, SR1)", lambda: po.optimise_sym(obj, pts0, oid, sym, avec, maxiter=10, snaps=(5, 10), verbose=False)),
                   ("lbfgs_sym", lambda: po.lbfgs_sym(obj, pts0, oid, sym, avec, maxiter=10, snaps=(5, 10), verbose=False)),
                   ("optimise_lbfgs_gn", lambda: po.optimise_lbfgs_gn(obj, S.ctx, P, pts0, oid, sym, avec, maxiter=10, snaps=(5, 10), verbose=False))):
    p1, orb, info = run()
    v1 = float(obj.value_and_grad(jnp.asarray(p1))[0])
    print(f"    {label}: J {info['j0']:.4e} -> {info['j1']:.4e}, {info['nfev']} evaluations, {info['seconds']:.1f} s")
    check(f"{label}: J lowered three-fold in 10", info["j1"] < info["j0"] / 3)
    check(f"{label}: reported value is the objective at the returned points", abs(v1 - info["j1"]) < 1e-9 * abs(v1))
    check(f"{label}: snapshots closed", all(S.closed_ops(s["pts"]) == S.n_sym for s in info["snaps"].values()) and S.closed_ops(p1) == S.n_sym)

# 6. stopping rule of lbfgs_sym: relative decrease of J over the last 5 iterations below 3 %
p1, orb, info = po.lbfgs_sym(obj, pts0, oid, sym, avec, maxiter=60, stop=(5, 0.03), verbose=False)
h, k = info["hist"], info["nit"]
v1 = float(obj.value_and_grad(jnp.asarray(p1))[0])
print(f"    lbfgs_sym stop=(5, 0.03): J {info['j0']:.4e} -> {info['j1']:.4e}, {k} iterations, {info['nfev']} evaluations; {info['message']}")
check("stop rule: stops before the cap with its own message", k < 60 and info["message"].startswith("STOP"))
check("stop rule: criterion true at the stop, false at every earlier iteration",
      h[k - 5][2] - h[k][2] < 0.03 * h[k][2] and all(h[i - 5][2] - h[i][2] >= 0.03 * h[i][2] for i in range(5, k)))
check("stop rule: reported value is the objective at the returned points", abs(v1 - info["j1"]) < 1e-9 * abs(v1))
check("stop rule: returned set closed", S.closed_ops(p1) == S.n_sym)

print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
