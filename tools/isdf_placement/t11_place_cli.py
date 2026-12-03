"""Check of place_nio / place_points_cli on Si (L 0:16, R 0:52, 8 occupied):  t11_place_cli.py
 1. QObjective on a light context (no psi_r; probes projected k by k) = CoulombObjective on the FitContext;
 2. refine_file in both modes: the objective falls, the written set is closed (sym) and re-read exactly.
"""
import os, subprocess, sys
import numpy as np
import exp_common as ec
import nio_lib as nl_
import place_lib as pl
import place_nio as pn

S = ec.Setup("si")
pts, _ = S.select_sym(336, 0)
ref = pl.CoulombObjective(S.ctx, pl.Probes(S.ctx, n_rand=8, seed=0)).parts(pts)
ctx = pn.light_context(S.w.path, S.nl, S.nb, nocc=S.nocc)
obj = pn.QObjective(ctx, pn.make_probes(ctx, n_rand=8, seed=0))
got = obj.parts(pts)
print("1. parts: FitContext", ref, "light context, q by q", got)
ok = np.allclose(ref, got, rtol=1e-8)
obj.occ_weight = 0.5
rnd = np.random.default_rng(1).random((200, 3))            # well conditioned, so the finite difference is clean
v, g = obj.value_and_grad(rnd)
d = np.random.default_rng(1).standard_normal(rnd.shape); eps = 1e-5
fd = (obj.residual(rnd + eps * d) - obj.residual(rnd - eps * d)) / (2 * eps)
print("   gradient: analytic", float(np.sum(np.asarray(g) * d)), "finite difference", fd)
ok &= abs(float(np.sum(np.asarray(g) * d)) - fd) < 1e-5 * abs(fd)
tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"t11_{os.getpid()}")
os.makedirs(tmp, exist_ok=True)
cin = os.path.join(tmp, "in.txt")
np.savetxt(cin, pts, header="test\nFFT grid: " + str(tuple(int(x) for x in S.grid)), fmt="%.6f")
for mode in ("sym", "free"):
    cout = os.path.join(tmp, f"out_{mode}.txt")
    info = pn.refine_file(ctx, obj, cin, cout, mode=mode, maxiter=20)
    back = nl_.read_centroids(cout, S.grid)[0]
    closed = nl_.closed_ops(back, S.sym, S.w.avec)
    print(f"2. {mode}: J {info['j0']:.3e} -> {info['j1']:.3e}, written {info['n_out']} points, closed {closed}/{S.n_sym}, "
          f"J of the written file {0.5 * (info['jv_written'] + info['jx_written']):.3e}")
    ok &= info["j1"] < info["j0"] and (mode == "free" or closed == S.n_sym)
    ok &= abs(0.5 * (info["jv_written"] + info["jx_written"]) - info["j1"]) < 0.05 * info["j1"]
print("T11", "ALL PASS" if ok else "FAILED")
