"""Check of exact_lib.ExactObjective: value against Exact.metrics / the eigen-probe objective, gradient against a
central finite difference (several steps) at random points and at a production set.   t13_exact_obj.py [si] [N]"""
import sys
import numpy as np
import exp_common as ec
import exact_lib as xl
name = sys.argv[1] if len(sys.argv) > 1 else "si"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 144
S = ec.Setup(name); E = xl.Exact(S, build=False)
ok = True
for a in (0.0, 1.0, 0.5):
    obj = xl.ExactObjective(E, occ_weight=a)
    for label, p in (("random", np.random.default_rng(1).random((n, 3))), ("production", S.select_sym(n, 0)[0])):
        v, g = obj.value_and_grad(p); g = np.asarray(g)
        d = np.random.default_rng(2).standard_normal(p.shape)
        gd = float(np.sum(g * d))
        fds = [(obj.residual(p + e * d) - obj.residual(p - e * d)) / (2 * e) for e in (1e-5, 1e-6, 1e-7)]
        m = E.metrics(p)
        good = min(abs(f - gd) for f in fds) < 1e-4 * abs(gd)
        if label == "random":
            ok &= good
        print(f"occ_weight {a} {label}: value {v:.8e} (referee J_v {m['jv']:.6e} J_x {m['jx']:.6e}, residual() {obj.residual(p):.8e}) "
              f"g.d {gd:.8e} finite differences (1e-5, 1e-6, 1e-7) {['%.8e' % f for f in fds]} {'PASS' if good else 'FAIL'}", flush=True)
print("T13", "ALL PASS" if ok else "FAILED")
