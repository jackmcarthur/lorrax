"""Check of place_fast.FastObjective against place_nio.QObjective (reverse-mode tape, the reference), against
place_mem.StagedObjective when that module is importable, and against central finite differences.

    t20_place_fast.py si [N=336]            Si, 2 atoms, 8 k, L 1-16, R 1-52 (CPU node; hbn works the same way)
    t20_place_fast.py nio <centroid file>   NiO, 8 k, L 1-64, R 1-606, 33 probes (one A100; 1056 points)

 1. parts (J_v, J_x) at a production orbit-closed set and at random points: equal to the reference;
 2. value and gradient for occ_weight 0, 0.5, 1: equal to the taped ones; g.d against a central difference
    (a criterion at the random points; at the production set, whose Gram is near-singular, the difference
    quotient is printed for two steps and is not a criterion: measured 2e-4 to 3e-4 off on NiO at 1056 points
    while the three gradients agree to 1e-8);
 3. stars of q: for the orbit-closed set the Gram spectra of star mates are equal to within the symmetry of the
    stored wave functions, which is measured in the same run (change of the density at the points under the
    operations that close the set: 5e-7 on hBN, 6e-5 on NiO), and, where the exact referee is available, so are
    the exact per-q residuals 1 - tr[Pi_q V_q] / tr V_q; ``star=True`` equals the reference
    evaluated on the representatives' probes with the star weights; the time-reversal pairing q ~ -q is
    reported, not assumed;
 4. every device of the process (XLA_FLAGS=--xla_force_host_platform_device_count=4 on a CPU node, or four
    GPUs): value and gradient equal to the one-device result, seconds per evaluation of both;
 5. (Si / hBN) 20 iterations of place_mem.optimise_sym on FastObjective reproduce those on the reference.
Prints ALL PASS.
"""
import copy
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh

import offgrid_lib as og
import place_lib as pl
import place_nio as pn
import place_fast as pf

try:
    import place_mem as pm
except ImportError:
    pm = None

name = sys.argv[1] if len(sys.argv) > 1 else "si"
ok = True


def check(label, good):
    global ok
    ok &= bool(good)
    print(f"{label} {'PASS' if good else 'FAIL'}", flush=True)


def one_device():
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def star_reference(ctx, probes, star):
    """The reference objective on one q per star: probes of the representatives scaled by sqrt(multiplicity)."""
    reps = np.unique(star)
    w = np.array([np.sum(star == r) for r in reps], float)
    p = copy.copy(probes)
    p.qs = [probes.qs[r] for r in reps]
    p.c = probes.c[jnp.asarray(reps)] * jnp.sqrt(jnp.asarray(w))[:, None, None, None, None]
    p.norm, p.norm_occ = np.asarray(probes.norm)[reps] * w, np.asarray(probes.norm_occ)[reps] * w
    return pn.QObjective(ctx, p), reps, w


def spread_in_stars(vals, star):
    """Largest relative spread of a per-q quantity (n_q, ...) inside one star."""
    vals = np.asarray(vals).reshape(len(star), -1)
    return max(float(np.abs(vals[star == r] - vals[r]).max() / np.abs(vals[r]).max()) for r in np.unique(star))


if name == "nio":
    import nio_lib as nl_
    ctx = pn.light_context(nl_.NIO_WFN, 64, 606)
    P = pn.make_probes(ctx, n_rand=32, seed=0, cache=nl_.CACHE + "/probes_c_n32_s0.npy")
    pts, _, _ = nl_.read_centroids(sys.argv[2], ctx.grid)
    sets = (("production", pts, 1e-6), ("random", np.random.default_rng(1).random((264, 3)), 1e-5))
    tol_g, S = 1e-6, None
else:
    import exp_common as ec
    try:
        import mat_common  # noqa: F401  (registers the ten table crystals; only in the first campaign's lane)
    except ImportError:
        pass
    S = ec.Setup(name)
    ctx = S.ctx
    P = pl.Probes(ctx, n_rand=8, seed=0, q_subset=S.q_subset)
    pts, oid = S.select_sym(int(sys.argv[2]) if len(sys.argv) > 2 else 336, 0)
    oid = np.unique(oid, return_inverse=True)[1]
    sets = (("production", pts, 1e-6), ("random", np.random.default_rng(1).random((200, 3)), 1e-5))
    tol_g = 1e-6
w = ctx.wfn
print(f"{name}: {len(pts)} points, {w.nk} k, L 1-{ctx.nl}, R 1-{ctx.nb}, {ctx.nocc} occupied, {P.n_probe} probes, "
      f"{len(P.qs)} q, devices {jax.devices()}", flush=True)

ref = pn.QObjective(ctx, P)
fast = pf.FastObjective(ctx, P, mesh=one_device())
others = dict(taped=ref)
if pm is not None:
    others["staged"] = pm.StagedObjective(ctx, P, mode="cache")

for label, p, eps in sets:
    pr = ref.parts(p)
    got = fast.parts(p)
    check(f"1. {label} parts fast {got} reference {pr}", np.allclose(pr, got, rtol=1e-9, atol=1e-15))
    d = np.random.default_rng(2).standard_normal(p.shape)
    for a in (0.0, 0.5, 1.0):
        fast.occ_weight = a
        v1, g1 = fast.value_and_grad(p)
        g1 = np.asarray(g1)
        fd = (fast.residual(p + eps * d) - fast.residual(p - eps * d)) / (2 * eps)
        for tag, o in others.items():
            o.occ_weight = a
            v0, g0 = o.value_and_grad(p)
            g0 = np.asarray(g0)
            rel = np.linalg.norm(g1 - g0) / np.linalg.norm(g0)
            check(f"2. {label} occ_weight {a}: value {v1:.12e} ({tag} {v0:.12e}, relative difference "
                  f"{abs(v1 - v0) / abs(v0):.1e}), |g - g_{tag}| / |g_{tag}| {rel:.2e}",
                  rel < tol_g and abs(v1 - v0) < 1e-10 * abs(v0) + 1e-15)
        gd = float(np.sum(g1 * d))
        if label == "random":
            # J = 1 - capture is known to about 1e-14 absolute (Si, 200 random points, J_x 5.1e-5: 6e-15 between a
            # run on 10 and one on 20 cores), so the quotient carries 1e-14 / (2 eps) beside its truncation error
            check(f"   occ_weight {a}: g.d {gd:.8e} central difference {fd:.8e} (difference {abs(gd - fd):.1e})",
                  abs(gd - fd) < 2e-5 * abs(fd) + 1e-14 / (2 * eps))
        else:                # near-singular Gram, lam_rel 1e-9: the difference quotient is not a reference here
            fd4 = (fast.residual(p + 0.25 * eps * d) - fast.residual(p - 0.25 * eps * d)) / (0.5 * eps)
            print(f"   occ_weight {a}: g.d {gd:.8e} central difference {fd:.8e} (step {eps:.0e}), {fd4:.8e} (step "
                  f"{0.25 * eps:.1e}): relative {abs(gd - fd) / abs(fd):.1e}, {abs(gd - fd4) / abs(fd4):.1e} "
                  f"(ill-conditioned set: reported, not a criterion)", flush=True)
for o in list(others.values()) + [fast]:
    o.occ_weight = 0.5

# 3. stars of q
qs_used = np.asarray(ctx.qs)[P.qs]
rot = w.space_group()[0]
star = pf.q_star_weights(qs_used, rot)
star_tr = pf.q_star_weights(qs_used, rot, time_reversal=True)
print(f"3. stars of the {len(P.qs)} q: {len(np.unique(star))} without, {len(np.unique(star_tr))} with q ~ -q; "
      f"multiplicities {[int(np.sum(star == r)) for r in np.unique(star)]}", flush=True)
x_mu = ctx.psi_points(pts)
ev = np.stack([np.linalg.eigvalsh(np.asarray(g)) for g in og.gram_all_q(x_mu, ctx.nl, np.asarray(ctx.kq)[P.qs])])
# The star statement can only hold as well as the stored wave functions are symmetric, so the criterion is that
# symmetry itself, measured here: the largest relative change of the density of bands 1..B at the points under the
# operations that close the set (floor 1e-9).  Measured spread / density change: Si 5e-11 / -, hBN 4.5e-8 / 5e-7,
# NiO at 1056 points 4.7e-6 / 6e-5 (lane/k3_star_diag.py, lane/k3_star_nio.py).  Printed beside it: the smallest
# difference between the spectra of q of DIFFERENT stars (what a wrong star map would give).
_, r_inv, tau = w.space_group()
perm = np.asarray(og.point_permutations(np.asarray(pts), r_inv, tau, w.avec))         # (n_sym, M), -1: no image
ops = np.nonzero(np.all(perm >= 0, axis=1))[0]
rho = np.sum(np.abs(np.asarray(x_mu)) ** 2, axis=(0, 1, 2))                           # (M,) density of bands 1..B
asym = np.array([float(np.abs(rho[perm[s]] - rho).max() / rho.mean()) for s in ops])
TOL_STAR = max(float(asym.max()), 1e-9)
reps_ = np.unique(star)
other = min([float(np.abs(ev[i] - ev[j]).max() / np.abs(ev[i]).max()) for i in reps_ for j in reps_ if i < j], default=np.nan)
print(f"   set closed under {len(ops)} of {len(perm)} operations; density of bands 1-{ctx.nb} changes by at most "
      f"{asym.max():.1e} under them ({int(np.sum(asym > 0.1 * asym.max()))} operations above a tenth of that); "
      f"spectra of q of different stars differ by at least {other:.1e}", flush=True)
check(f"3. Gram spectra of star mates, largest relative spread {spread_in_stars(ev, star):.1e} (criterion {TOL_STAR:.1e}: "
      f"the symmetry of the stored wave functions at these points)", spread_in_stars(ev, star) < TOL_STAR)
print(f"   with q ~ -q: {spread_in_stars(ev, star_tr):.1e} "
      f"({'holds' if spread_in_stars(ev, star_tr) < TOL_STAR else 'DOES NOT HOLD'} for the Gram spectrum)", flush=True)
if S is not None and len(P.qs) == len(ctx.qs):
    rq = pl.isdf_metrics_v(ctx, np.asarray(pts))["resid_v_q"]
    tv = pl.trace_v(ctx)["all"].sum(axis=(1, 2))
    check(f"3. exact per-q residual 1 - tr[Pi_q V_q] / tr V_q, spread inside stars {spread_in_stars(rq, star):.1e}; "
          f"tr V_q {spread_in_stars(tv, star):.1e}", spread_in_stars(rq, star) < 1e-7 and spread_in_stars(tv, star) < 1e-9)
    print(f"   with q ~ -q: residual {spread_in_stars(rq, star_tr):.1e}, tr V_q {spread_in_stars(tv, star_tr):.1e}", flush=True)
ref_s, reps, mult = star_reference(ctx, P, star)
fast_s = pf.FastObjective(ctx, P, star=True, mesh=one_device())
v0, g0 = ref_s.value_and_grad(pts)
v1, g1 = fast_s.value_and_grad(pts)
rel = np.linalg.norm(np.asarray(g1) - np.asarray(g0)) / np.linalg.norm(np.asarray(g0))
check(f"3. star=True ({len(reps)} q, weights {mult.astype(int).tolist()}): value {v1:.12e} reference on the same probes "
      f"{v0:.12e}, gradient difference {rel:.2e}", rel < tol_g and abs(v1 - v0) < 1e-10 * abs(v0) + 1e-15)
vf = fast.residual(pts)
print(f"   full q set {vf:.6e}, star estimator {v1:.6e} (same exact quantity, other probes: {abs(v1 - vf) / vf:.1e} apart)", flush=True)

# 4. all devices of the process
if len(jax.devices()) > 1:
    for tag, kw, one in (("full", {}, fast), ("star", dict(star=True), fast_s)):
        multi = pf.FastObjective(ctx, P, **kw)
        va, ga = one.value_and_grad(pts)
        vb, gb = multi.value_and_grad(pts)
        t1, tn = [], []
        for _ in range(3):
            one.value_and_grad(pts); t1.append(one.t_calls[-1])
            multi.value_and_grad(pts); tn.append(multi.t_calls[-1])
        rel = np.linalg.norm(np.asarray(ga) - np.asarray(gb)) / np.linalg.norm(np.asarray(ga))
        check(f"4. {tag}: {multi.n_dev} devices value {vb:.12e} one device {va:.12e}, gradient difference {rel:.1e}; "
              f"seconds per evaluation {min(tn):.3f} ({multi.n_dev} devices) {min(t1):.3f} (1 device), first call "
              f"{multi.t_calls[0]:.1f} s", rel < 1e-9 and abs(va - vb) < 1e-11 * abs(va) + 2e-15)    # J = 1 - capture: a few ulp of 1 is the floor
else:
    print("4. one device only: the multi-device comparison is skipped (not a pass)", flush=True)
print(f"   one device: first call (compilation and one evaluation) {fast.t_calls[0]:.2f} s; timings: lane/k2_time.py", flush=True)

# 5. the optimiser on the fast objective
if S is not None and pm is not None:
    t0 = time.time(); p_ref, _, i_ref = pm.optimise_sym(others["staged"], pts, oid, S.sym, w.avec, maxiter=20, verbose=False); t_ref = time.time() - t0
    t0 = time.time(); p_new, _, i_new = pm.optimise_sym(fast, pts, oid, S.sym, w.avec, maxiter=20, verbose=False); t_new = time.time() - t0
    check(f"5. 20 iterations: staged J {i_ref['j0']:.6e} -> {i_ref['j1']:.6e} ({t_ref:.1f} s), fast {i_new['j0']:.6e} -> "
          f"{i_new['j1']:.6e} ({t_new:.1f} s), closed under {S.closed_ops(p_new)} of {S.n_sym} operations",
          abs(i_ref["j1"] - i_new["j1"]) < 1e-3 * i_ref["j1"] and S.closed_ops(p_new) == S.n_sym)
print("T20", "ALL PASS" if ok else "FAILED")
