"""Refine an orbit-closed ISDF centroid file on the Coulomb-weighted placement objective J_m = (J_v + J_x) / 2
(one GPU or CPU cores, full-zone WFN.h5).  Successor of place_points_cli.py: same objective and probes, gradient
by the staged analytic adjoint of place_mem (no (n_k, n_s M, n_s M) tape: NiO at 3168 points fits one A100).

usage: place_cli.py WFN.h5 centroids_in.txt centroids_out.txt --left 0:64 --right 0:606
           [--objective mix|x|v] [--maxiter 80] [--nprobe 32] [--lattice 483840] [--nocc N] [--probe-cache c.npy]
           [--gradient cache|lowmem|taped] [--snapshots 10,20,40]
   or  place_cli.py WFN.h5 --jobs jobs.txt ...          (lines: objective centroids_in centroids_out)
--gradient cache   (default) Gram factors of every k held: fastest; 6 n_k (n_s M)^2 complex numbers
           lowmem  nothing held beyond one (q, k): for point counts where ``cache`` does not fit
           taped   the first campaign's reverse-mode gradient (place_nio.QObjective), for comparison
The input must be closed under the decorated-atom space group; the output is closed in exact integers on the
centroid lattice.  ``<out>.json``: receipts (objective before / after, wall time, seconds per value-and-gradient,
stage profile, device peak).  METHOD.md of the campaign isdf_placement2_20261203 is the mathematical description.
Check: t12_place_mem.py.
"""
import argparse, os, time
import jax
import nio_lib as nl_
import place_nio as pn
import place_mem as pm

p = argparse.ArgumentParser()
p.add_argument("wfn"); p.add_argument("cin", nargs="?"); p.add_argument("cout", nargs="?")
p.add_argument("--jobs")
p.add_argument("--left", default="0:64"); p.add_argument("--right", default="0:606")
p.add_argument("--objective", default="mix", choices=("mix", "x", "v"))
p.add_argument("--maxiter", type=int, default=80)
p.add_argument("--nprobe", type=int, default=32)
p.add_argument("--lattice", type=int, default=483840)
p.add_argument("--nocc", type=int, default=None)
p.add_argument("--probe-cache", default=None)
p.add_argument("--gradient", default="cache", choices=("cache", "lowmem", "taped"))
p.add_argument("--snapshots", default="")
p.add_argument("--profile", action="store_true")
a = p.parse_args()
t0 = time.time()
print("device:", jax.devices(), flush=True)
ctx = pn.light_context(a.wfn, int(a.left.split(":")[1]), int(a.right.split(":")[1]), nocc=a.nocc)
probes = pn.make_probes(ctx, n_rand=a.nprobe, seed=0, cache=a.probe_cache)
print(f"probes: {probes.n_probe} per q on {len(probes.qs)} q, projection {probes.t_project:.1f} s, ready after "
      f"{time.time() - t0:.1f} s, mem {nl_.peak_mem_gb()}", flush=True)
obj = pn.QObjective(ctx, probes) if a.gradient == "taped" else pm.StagedObjective(ctx, probes, mode=a.gradient, profile=a.profile)
snaps = tuple(int(s) for s in a.snapshots.split(",") if s)
jobs = [l.split() for l in open(a.jobs) if l.strip() and not l.startswith("#")] if a.jobs else [[a.objective, a.cin, a.cout]]
for objective, cin, cout in jobs:
    if os.path.isfile(cout):
        print("exists, skipped:", cout, flush=True)
        continue
    obj.occ_weight = dict(mix=0.5, x=1.0, v=0.0)[objective]
    pm.refine_file2(ctx, obj, cin, cout, maxiter=a.maxiter, snaps=snaps, lattice=a.lattice)
print(f"PLACE_DONE {time.time() - t0:.0f} s; mem {nl_.peak_mem_gb()}", flush=True)
