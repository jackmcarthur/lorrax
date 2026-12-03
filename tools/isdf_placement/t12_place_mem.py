"""Check of place_mem.StagedObjective (both modes) against place_nio.QObjective and a finite difference, and of
optimise_sym against opt_lib's optimise_symmetric.   t12_place_mem.py [si] [N=336]
 1. parts (J_v, J_x) of the three implementations agree;
 2. gradient at a production orbit-closed set and at random points: staged (cache, lowmem) against the taped
    gradient of QObjective (all three occ_weight 0, 0.5, 1) and against a central finite difference;
 3. optimise_sym (20 iterations) reproduces optimise_symmetric; snapshots are closed sets.
"""
import sys, time
import numpy as np
import exp_common as ec
import place_lib as pl
import place_nio as pn
import place_mem as pm

name = sys.argv[1] if len(sys.argv) > 1 else "si"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 336
S = ec.Setup(name)
ctx = S.ctx
P = pl.Probes(ctx, n_rand=8, seed=0)
ref = pn.QObjective(ctx, P)
objs = dict(cache=pm.StagedObjective(ctx, P, mode="cache"), lowmem=pm.StagedObjective(ctx, P, mode="lowmem"))
pts, oid = S.select_sym(n, 0)
oid = np.unique(oid, return_inverse=True)[1]
rnd = np.random.default_rng(1).random((200, 3))
ok = True
for label, p in (("production", pts), ("random", rnd)):
    pr = ref.parts(p)
    for mode, o in objs.items():
        got = o.parts(p)
        good = np.allclose(pr, got, rtol=1e-9, atol=1e-15)
        ok &= good
        print(f"1. {label} parts {mode}: {got} reference {pr} {'PASS' if good else 'FAIL'}", flush=True)
    for a in (0.0, 0.5, 1.0):
        ref.occ_weight = a
        v0, g0 = ref.value_and_grad(p)
        g0 = np.asarray(g0)
        d = np.random.default_rng(2).standard_normal(p.shape); eps = 1e-6 if label == "production" else 1e-5
        fd = (ref.residual(p + eps * d) - ref.residual(p - eps * d)) / (2 * eps)
        for mode, o in objs.items():
            o.occ_weight = a
            v1, g1 = o.value_and_grad(p)
            g1 = np.asarray(g1)
            rel = np.linalg.norm(g1 - g0) / np.linalg.norm(g0)
            good = rel < 1e-6 and abs(v1 - v0) < 1e-9 * abs(v0) + 1e-15
            ok &= good
            print(f"2. {label} occ_weight {a} {mode}: value {v1:.10e} (taped {v0:.10e}), |g - g_taped| / |g_taped| {rel:.2e}, "
                  f"g.d {float(np.sum(g1 * d)):.8e} taped {float(np.sum(g0 * d)):.8e} finite difference {fd:.8e} "
                  f"{'PASS' if good else 'FAIL'}", flush=True)
        if label == "random":
            good = abs(float(np.sum(g0 * d)) - fd) < 1e-4 * abs(fd)      # 1e-4: round-off of the value in the difference (run-to-run 2e-5)
            ok &= good
            print(f"   finite difference against taped: {'PASS' if good else 'FAIL'}", flush=True)
for o in list(objs.values()) + [ref]:
    o.occ_weight = 0.5
t0 = time.time(); p_ref, _, i_ref = ref.optimise_symmetric(pts, oid, S.sym, S.w.avec, maxiter=20); t_ref = time.time() - t0
t0 = time.time(); p_new, o_new, i_new = pm.optimise_sym(objs["cache"], pts, oid, S.sym, S.w.avec, maxiter=20, snaps=(5, 10, 20)); t_new = time.time() - t0
dmax = float(np.abs((p_ref - p_new + 0.5) % 1.0 - 0.5).max())
good = abs(i_ref["j1"] - i_new["j1"]) < 1e-3 * i_ref["j1"] and all(S.closed_ops(s["pts"]) == S.n_sym for s in i_new["snaps"].values())
ok &= good
print(f"3. 20 iterations: taped J {i_ref['j0']:.6e} -> {i_ref['j1']:.6e} ({t_ref:.1f} s), staged {i_new['j0']:.6e} -> {i_new['j1']:.6e} "
      f"({t_new:.1f} s), largest coordinate difference {dmax:.2e}, snapshots at {sorted(i_new['snaps'])} closed "
      f"{'PASS' if good else 'FAIL'}", flush=True)
print("profile (cache):", {k: round(v, 2) for k, v in objs["cache"].prof.items()}, flush=True)
print("T12", "ALL PASS" if ok else "FAILED")
