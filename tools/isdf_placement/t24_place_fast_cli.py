"""Check of place_fast_cli.py (prints T24 ALL PASS):   t24_place_fast_cli.py <si|hbn|nio> [N or centroid file] [CLI options]
 1. the CLI runs as its own process on the devices of this one and writes the centroid file and the receipt;
 2. the objective of the CLI path (class named in the receipt, probes of place_probes_fast with the CLI's options)
    equals the reference place_nio.QObjective on the same probes: J_v, J_x and the gradient at the input set;
 3. its gradient agrees with central finite differences at random points (at most 264 of them: a Gram that is
    not near-singular, as in t20_place_fast.py, where the production sets are shown to give quotients 2e-4 off);
 4. the written file is closed under the space group in exact integers on its centroid lattice, and its J,
    recomputed here, equals the receipt.
Si (L 1-16, R 1-52, 8 occupied, 8 k) and hBN (L 1-28, R 1-40, 16 occupied, 18 k) from exp_common.Setup, orbit-closed
start of N points (default 336 / 480);  nio: the centroid file given (L 1-64, R 1-606, 48 occupied, 8 k).
CLI options after the second argument are passed on (e.g. --star --n-probe 8 --maxiter 10 --objective series).
"""
import json, os, subprocess, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np

name, item, extra = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else ""), sys.argv[3:]
opt = dict(zip(extra, extra[1:] + [""]))                    # option -> the word after it
n_probe, seed, star = int(opt.get("--n-probe", 8)), int(opt.get("--seed", 0)), "--star" in extra
import nio_lib as nl_
import place_nio as pn
import place_fast as pf
import place_fastb as pb
import place_probes_fast as ppf
from centroid.lattice_orbits import lattice_action

tmp = os.environ.get("T24_DIR") or os.path.join(os.environ.get("TMPDIR", "/tmp"), f"t24_{name}_{os.getpid()}")
os.makedirs(tmp, exist_ok=True)
if name == "nio":
    wfn, nl, nb, nocc, cin = nl_.NIO_WFN, 64, 606, None, item
else:
    import exp_common as ec
    S = ec.Setup(name)
    wfn, nl, nb, nocc, cin = S.w.path, S.nl, S.nb, S.nocc, os.path.join(tmp, "in.txt")
    np.savetxt(cin, S.select_sym(int(item or dict(si=336, hbn=480)[name]), 0)[0],
               header="t24\nFFT grid: " + str(tuple(int(x) for x in S.grid)), fmt="%.6f")
cout = os.path.join(tmp, "out.txt")
cmd = [sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "place_fast_cli.py"), wfn, cin, cout,
       "--left", f"0:{nl}", "--right", f"0:{nb}"] + (["--nocc", str(nocc)] if nocc else []) + extra
t0 = time.time()
rc = subprocess.run(cmd).returncode
wall = time.time() - t0
ok = rc == 0 and os.path.isfile(cout + ".json")
print(f"1. CLI exit {rc}, whole process {wall:.1f} s: {' '.join(cmd)}", flush=True)
if not ok:
    sys.exit("T24 FAILED (the CLI did not finish)")
rec = json.load(open(cout + ".json"))
print(f"   receipt: seconds_total {rec['seconds_total']:.1f}, stages " + ", ".join(f"{k} {v:.2f}" for k, v in rec["stages"].items()))
ok &= abs(sum(rec["stages"].values()) - rec["seconds_total"]) < 0.5 and rec["seconds_total"] <= wall + 0.5

ctx = pn.light_context(wfn, nl, nb, nocc=nocc)
R, Rinv, tau = sym = ctx.wfn.space_group()
kw = {}
if star:
    reps, mult, _ = ppf.q_stars(ctx.qs, R)
    kw = dict(q_subset=reps, star_mult=mult)
probes = ppf.fast_probes(ctx, n_rand=n_probe, seed=seed, **kw)
obj = (pb.SeriesObjective if rec["objective"] == "series" else pf.FastObjective)(ctx, probes, occ_weight=rec["occ_weight"])
ref = pn.QObjective(ctx, probes, occ_weight=rec["occ_weight"])
pts0 = nl_.read_centroids(cin, ctx.grid)[0]
(v, g), (vr, gr) = obj.value_and_grad(pts0), ref.value_and_grad(pts0)
g, gr = np.asarray(g), np.asarray(gr)
e_v, e_g = abs(v - vr) / abs(vr), np.linalg.norm(g - gr) / np.linalg.norm(gr)
e_p = max(abs(x - y) / abs(y) for x, y in zip(obj.parts(pts0), ref.parts(pts0)))
print(f"2. {rec['objective']} objective against place_nio.QObjective at the input set ({len(pts0)} points, {probes.n_probe} probes "
      f"x {len(probes.qs)} q): J {v:.12e} / {vr:.12e} (rel. {e_v:.1e}), J_v and J_x rel. {e_p:.1e}, gradient rel. {e_g:.1e}; "
      f"receipt j0 rel. {abs(rec['j0'] - vr) / abs(vr):.1e}", flush=True)
ok &= e_v < 1e-8 and e_p < 1e-8 and e_g < 1e-5 and abs(rec["j0"] - vr) < 1e-8 * abs(vr)

rng = np.random.default_rng(1)
m = min(len(pts0), 264)
rnd, d, eps = rng.random((m, 3)), rng.standard_normal((m, 3)), 1e-5
gd = float(np.sum(np.asarray(obj.value_and_grad(rnd)[1]) * d))
fd = (obj.residual(rnd + eps * d) - obj.residual(rnd - eps * d)) / (2 * eps)
print(f"3. gradient at {m} random points: analytic {gd:.10e}, finite difference {fd:.10e} (rel. {abs(gd - fd) / abs(fd):.1e})", flush=True)
ok &= abs(gd - fd) < 2e-5 * abs(fd) + 1e-14 / (2 * eps)

back, lat, _ = nl_.read_centroids(cout, ctx.grid)
x = np.loadtxt(cout, ndmin=2) * lat
rows = np.rint(x).astype(np.int64) % lat
act, shift, lat_ok = lattice_action(lat, Rinv, tau)
key = lambda r: set(map(tuple, r.tolist()))
n_closed = sum(key((rows @ act[s].T + shift[s]) % lat) == key(rows) for s in range(len(act)))
jv, jx = obj.parts(back)
j_w = (1 - rec["occ_weight"]) * jv + rec["occ_weight"] * jx
print(f"4. written file: {len(rows)} rows ({len(key(rows))} distinct) on the lattice {lat.tolist()}, off-lattice {np.abs(x - np.rint(x)).max():.1e}, "
      f"closed in integers under {n_closed}/{len(act)} operations; J recomputed {j_w:.12e}, receipt {rec['j_written']:.12e} "
      f"(rel. {abs(j_w - rec['j_written']) / j_w:.1e}); J {rec['j0']:.4e} -> {rec['j1']:.4e} in {rec['nfev']} evaluations", flush=True)
ok &= bool(np.all(lat_ok)) and n_closed == len(act) and len(key(rows)) == len(rows) == rec["n_out"] and np.abs(x - np.rint(x)).max() < 1e-5
ok &= abs(j_w - rec["j_written"]) < 1e-8 * j_w and rec["j1"] < rec["j0"] and abs(rec["j_written"] - rec["j1"]) < 0.05 * rec["j1"]
print("T24", "ALL PASS" if ok else "FAILED", flush=True)
sys.exit(0 if ok else 1)
