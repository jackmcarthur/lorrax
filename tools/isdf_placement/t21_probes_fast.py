"""t21: place_probes_fast against place_lib.Probes.     t21_probes_fast.py [si|hbn|si,hbn] [n_dev=1]

Per system (Si: L 0:16, R 0:52, 8 occupied, 2x2x2 k; hBN: L 0:28, R 0:40, 16 occupied, 3x3x2 k, every third q):
 1. c of ``fast_probes`` (file grid and ``exact_grid``) = c of ``place_lib.Probes``, same seed: max |diff| / max |c|;
 2. the same for other draws: n_det = 3, weight "unit" with n_det = 0, a q subset, a probe batch that pads;
 3. ``draw(seed)`` of the fast object = a new ``Probes`` of that seed;  norm, norm_occ, b(pts);
 4. ``CoulombObjective`` value and gradient with the fast object = with the reference object;
 (1b. method "dense", Eq. P3, experimental: printed, NOT counted; it fails on four host devices with >= 9 batches.)
 The tolerance for c is 1e-11 + 20 x the k-point rounding of the file (hBN: k to 9 digits, difference 8.7e-10).
 5. ``q_stars``: the EXACT per-q uncovered fraction (``isdf_metrics_v``) of an orbit-closed set is equal inside
    every star (what licenses probes on star representatives with multiplicities).
``n_dev`` > 1 on a CPU node: that many host devices, mesh ('x', 'y') (hBN: 18 k padded to a multiple of n_dev).
"""
import os, sys, time
names = (sys.argv[1] if len(sys.argv) > 1 else "si").split(",")
n_dev = int(sys.argv[2]) if len(sys.argv) > 2 else 1
import jax
if os.environ.get("JAX_PLATFORMS", "") == "cpu" and n_dev > 1:
    jax.config.update("jax_num_cpu_devices", n_dev)
import numpy as np
import exp_common as ec
import place_lib as pl
import place_probes_fast as pf

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}", flush=True)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


for name in names:
    S = ec.Setup(name)
    ctx = S.ctx
    mesh = pf.default_mesh(n_dev)
    qsub = S.q_subset
    grid_x, need = pf.exact_grid(ctx, qsub)
    kpts = np.asarray(ctx.wfn.kpts, float)
    dk = kpts[None, :, :] + np.asarray(ctx.qs, float)[:, None, :] - kpts[np.asarray(ctx.kq)]
    kerr = float(np.abs(dk - np.rint(dk)).max())
    tol = 1e-11 + 20.0 * kerr
    print(f"k + q - [k+q] is an integer vector to {kerr:.1e} in the file (the reference carries this phase error, the "
          f"sphere projection uses the integer): tolerance for c {tol:.1e}")
    print(f"== {name}: file grid {tuple(ctx.grid)}, exact grid {grid_x} (need {need}), devices {mesh.devices.size} "
          f"({jax.default_backend()}), nk {ctx.wfn.nk}, q subset {qsub}", flush=True)
    t0 = time.time(); ref = pl.Probes(ctx, n_rand=32, seed=0, q_subset=qsub); t_ref = time.time() - t0
    for grid in ("full", None, tuple(ctx.grid)):
        t0 = time.time(); fp = pf.fast_probes(ctx, n_rand=32, seed=0, q_subset=qsub, grid=grid, mesh=mesh)
        t1 = time.time() - t0
        d = rel(fp.c, ref.c)
        print(f"1. grid {fp.stats['grid']} batch {fp.stats['batch']} x {fp.stats['n_batch']}: max rel diff {d:.2e}; "
              f"fast {t1:.2f} s (kernel {fp.stats['t_kernel']:.2f} s, first call compiles), reference {t_ref:.2f} s")
        check(f"{name}: c fast = c reference, grid {grid}", d < tol and fp.c.shape == ref.c.shape)
    t0 = time.time(); fd = pf.fast_probes(ctx, n_rand=32, seed=0, q_subset=qsub, mesh=mesh, method="dense", batch=3)
    d = rel(fd.c, ref.c)
    print(f"1. method dense (Eq. P3), batch {fd.stats['batch']} x {fd.stats['n_batch']}: max rel diff {d:.2e}; {time.time() - t0:.2f} s")
    print(f"  [INFO, not counted] {name}: experimental method dense {'=' if d < tol else 'DIFFERS FROM'} the reference "
          f"({mesh.devices.size} device(s); known: differs on four host devices with nine or more batches)", flush=True)
    del fd
    d = max(rel(fp.norm, ref.norm), rel(fp.norm_occ, ref.norm_occ))
    check(f"{name}: norm, norm_occ ({d:.1e})", d < tol)
    q2 = [1, len(ctx.qs) - 1]
    for kw in (dict(n_rand=5, n_det=3), dict(n_rand=6, n_det=0, weight="unit"), dict(n_rand=4, n_det=1, q_subset=q2)):
        kw.setdefault("q_subset", qsub)
        r2 = pl.Probes(ctx, seed=3, **kw)
        f2 = pf.fast_probes(ctx, seed=3, batch=4, mesh=mesh, **kw)
        d = rel(f2.c, r2.c)
        check(f"{name}: {kw} batch 4 ({d:.1e})", d < tol and rel(f2.xi, r2.xi) == 0.0)
    fp = pf.fast_probes(ctx, n_rand=32, seed=0, q_subset=qsub, mesh=mesh)
    t0 = time.time(); fp.draw(31); t_fast = time.time() - t0
    r3 = pl.Probes(ctx, n_rand=32, seed=31, q_subset=qsub)
    d = rel(fp.c, r3.c)
    print(f"3. redraw: fast {t_fast:.2f} s (compiled; draw {fp.t_draw:.2f} s, kernel {fp.stats['t_kernel']:.2f} s), "
          f"reference {r3.t_project:.2f} s; backend {jax.default_backend()}, {mesh.devices.size} device(s)")
    check(f"{name}: draw(31) ({d:.1e})", d < tol)
    rng = np.random.default_rng(5)
    pts = rng.random((60, 3))
    d = rel(fp.b(pts), r3.b(pts))
    check(f"{name}: b(pts) ({d:.1e})", d < 10 * tol)
    obj = pl.CoulombObjective(ctx, r3, occ_weight=0.5)
    v0, g0 = obj.value_and_grad(pts)
    obj.probes = fp
    v1, g1 = obj.value_and_grad(pts)
    d = max(abs(v1 - v0) / abs(v0), rel(g1, g0))
    print(f"4. objective {v0:.12e} / {v1:.12e}, gradient rel diff {rel(g1, g0):.1e}")
    check(f"{name}: CoulombObjective value and gradient ({d:.1e})", d < max(1e-9, 100 * tol))
    reps, mult, sid = pf.q_stars(ctx.qs, S.sym[0])
    sel, _ = S.select_sym(240 if name == "si" else 400, 0)
    rq = pl.isdf_metrics_v(ctx, sel)["resid_v_q"]
    spread = max(float(np.ptp(rq[sid == s]) / rq[sid == s].mean()) for s in range(len(reps)))
    aspread = max(float(np.ptp(rq[sid == s])) for s in range(len(reps)))
    print(f"5. stars of q: representatives {reps}, multiplicities {mult.astype(int).tolist()}; exact resid_v_q "
          f"{np.array2string(rq, precision=4)}; largest spread inside a star: {aspread:.1e} of tr V_q (the residual is "
          f"1 - tr[Pi V]/tr V, a difference of numbers of order one), {spread:.1e} of the residual")
    check(f"{name}: exact per-q residual equal inside stars (orbit-closed set)", aspread < 1e-10 + 20 * kerr and mult.sum() == len(ctx.qs))
print("T21", "ALL PASS" if ok else "FAILED", flush=True)
