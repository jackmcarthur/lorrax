"""Unit test of place_lib (Si, windows L 0:16, R 0:52, 8 occupied, 2x2x2 k):  t10_probes.py [n_draws=8] [n_rand=32]
 1. exact tr V over n occupied reproduces the exact exchange (conventions of trace_v);
 2. b(pts) against the brute-force sum_r K(mu, r) w_p(r) on the grid, off-grid points;
 3. probe estimate of tr V against the exact trace;
 4. probe estimate of J_v (n_draws independent draws of n_rand probes) against the exact resid_v, for a random
    point set and for a production orbit-closed set; the same for weight="unit" against the unit residual;
 5. gradient of the objective against a finite difference.
"""
import sys, time
import numpy as np
import jax.numpy as jnp
import exp_common as ec
import offgrid_lib as og
import place_lib as pl

n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 8
n_rand = int(sys.argv[2]) if len(sys.argv) > 2 else 32
S = ec.Setup("si")
ctx = S.ctx
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}", flush=True)


t0 = time.time(); trv = pl.trace_v(ctx); print(f"trace_v {time.time() - t0:.1f} s", flush=True)
sx = -trv["occ"].sum(axis=0) * og.HA_EV / (ctx.wfn.nk * ctx.wfn.vol)
d = np.abs(sx - ctx.sx_exact).max()
print(f"1. exact exchange from trace_v(occ): max |diff| {d:.3e} eV (sphere against full box)")
check("trace_v occ = exact exchange", d < 1e-6)
tr_exact = trv["all"].sum(axis=(1, 2))

t0 = time.time(); P = pl.Probes(ctx, n_rand=n_rand, seed=0); print(f"Probes({n_rand}+1) {time.time() - t0:.1f} s, c {P.c.shape}", flush=True)
rng = np.random.default_rng(5)
pts8 = rng.random((8, 3))
b = np.asarray(P.b(pts8))
x8 = ctx.psi_points(pts8)
worst = 0.0
for j, iq in enumerate(P.qs):
    k = 0.0
    for ik in range(ctx.wfn.nk):
        kp = int(ctx.kq[iq, ik])
        k = k + og._pair_kernel(x8[ik, :ctx.nl], ctx.psi_r[ik, :ctx.nl], x8[kp], ctx.psi_r[kp])   # K(mu, r)
    brute = np.asarray(k @ P.w_grid(j).T).T                                                        # (P, 8)
    worst = max(worst, np.abs(brute - b[j]).max() / np.abs(brute).max())
print(f"2. b(pts) against brute force K(mu, r) w(r): max relative difference {worst:.2e}")
check("b(pts) = sum_r K(mu, r) w_p(r)", worst < 1e-10)

pts_rand = rng.random((200, 3))
pts_prod, _ = S.select_sym(336, 0)
sets = dict(random200=pts_rand, production336=pts_prod)
exact = {k: pl.isdf_metrics_v(ctx, v) for k, v in sets.items()}
for weight in ("coulomb", "unit"):
    Pw = pl.Probes(ctx, n_rand=n_rand, seed=100, weight=weight, n_det=1 if weight == "coulomb" else 0)
    obj = pl.CoulombObjective(ctx, Pw)
    tr, jv = [], {k: [] for k in sets}
    for i in range(n_draws):
        if i:
            obj.redraw()
        tr.append(Pw.norm.sum())
        for k, v in sets.items():
            jv[k].append(obj.parts(v)[0])
    tr = np.array(tr)
    ref = tr_exact.sum() if weight == "coulomb" else ctx.znorm.sum() * ctx.wfn.n_r
    sem = tr.std(ddof=1) / np.sqrt(n_draws)
    print(f"3. [{weight}] tr V: probes {tr.mean():.6e} +- {sem:.1e} (sem, {n_draws} draws of {n_rand}), exact {ref:.6e}, "
          f"deviation {(tr.mean() - ref) / sem:+.2f} sigma, single-draw scatter {tr.std(ddof=1) / ref:.2e} relative")
    check(f"{weight}: tr V within 4 sigma", abs(tr.mean() - ref) < 4 * sem)
    for k in sets:
        a = np.array(jv[k]); sem = a.std(ddof=1) / np.sqrt(n_draws)
        ex = exact[k]["resid_v"] if weight == "coulomb" else exact[k]["resid_unit"]
        print(f"4. [{weight}] {k}: J probes {a.mean():.6e} +- {sem:.1e}, exact {ex:.6e}, deviation {(a.mean() - ex) / sem:+.2f} sigma, "
              f"single-draw scatter {a.std(ddof=1) / ex:.2e} relative; Sx rms {exact[k]['rms']:.2f} meV cond {exact[k]['cond'].max():.1e}")
        check(f"{weight}: J({k}) within 4 sigma", abs(a.mean() - ex) < 4 * sem)

obj = pl.CoulombObjective(ctx, P, occ_weight=0.5)
v0, g = obj.value_and_grad(pts_rand)
t0 = time.time(); obj.value_and_grad(pts_rand); print(f"   value_and_grad, 200 points, {P.n_probe} probes: {time.time() - t0:.2f} s")
dirn = rng.standard_normal(pts_rand.shape); eps = 1e-5
fd = (obj.residual(pts_rand + eps * dirn) - obj.residual(pts_rand - eps * dirn)) / (2 * eps)
an = float(np.sum(np.asarray(g) * dirn))
print(f"5. gradient (occ_weight 0.5): analytic {an:.8e}, finite difference {fd:.8e}; parts J_v, J_x = {obj.parts(pts_rand)}")
check("gradient", abs(an - fd) < 1e-5 * abs(fd))
print("T10", "ALL PASS" if ok else "FAILED", flush=True)
