"""Refine an ISDF centroid file on the Coulomb-weighted placement objective (one GPU, full-zone WFN).

usage: place_points_cli.py WFN.h5 centroids_in.txt centroids_out.txt --left 0:64 --right 0:606
           [--mode sym|free] [--objective mix|x|v] [--maxiter 100] [--nprobe 32] [--lattice 483840]
           [--nocc N] [--probe-cache c.npy]
   or, several files with one set of probes:
       place_points_cli.py WFN.h5 --jobs jobs.txt ...      (lines: mode objective centroids_in centroids_out)

Objective (place_lib): v = J_v, the uncovered fraction of the Coulomb tensor of the pairs left x right;
x = J_x, the Coulomb norm of the fit residual of the pairs left x occupied (those of the exchange);
mix = (J_v + J_x) / 2 (default, the lane's recommendation).  ``sym`` keeps the set closed under the decorated-atom
space group (the input must be closed); ``free`` moves every point.  Output: a LORRAX centroid file on the
centroid lattice named in its header, and ``<out>.json`` with the receipts (objective before / after, seconds per
value-and-gradient, device peak).  Check: t11_place_cli.py.
"""
import argparse, time
import jax
import nio_lib as nl_
import place_nio as pn

p = argparse.ArgumentParser()
p.add_argument("wfn"); p.add_argument("cin", nargs="?"); p.add_argument("cout", nargs="?")
p.add_argument("--jobs")
p.add_argument("--left", default="0:64"); p.add_argument("--right", default="0:606")
p.add_argument("--mode", default="sym", choices=("sym", "free"))
p.add_argument("--objective", default="mix", choices=("mix", "x", "v"))
p.add_argument("--maxiter", type=int, default=100)
p.add_argument("--nprobe", type=int, default=32)
p.add_argument("--lattice", type=int, default=483840)
p.add_argument("--nocc", type=int, default=None)
p.add_argument("--probe-cache", default=None)
a = p.parse_args()
t0 = time.time()
print("device:", jax.devices(), flush=True)
ctx = pn.light_context(a.wfn, int(a.left.split(":")[1]), int(a.right.split(":")[1]), nocc=a.nocc)
probes = pn.make_probes(ctx, n_rand=a.nprobe, seed=0, cache=a.probe_cache)
print(f"probes: {probes.n_probe} per q on {len(probes.qs)} q, projection {probes.t_project:.1f} s, ready after "
      f"{time.time() - t0:.1f} s, mem {nl_.peak_mem_gb()}", flush=True)
obj = pn.QObjective(ctx, probes)
jobs = [l.split() for l in open(a.jobs) if l.strip() and not l.startswith("#")] if a.jobs else \
    [[a.mode, a.objective, a.cin, a.cout]]
import os
for mode, objective, cin, cout in jobs:
    if os.path.isfile(cout):
        print("exists, skipped:", cout, flush=True)
        continue
    obj.occ_weight = dict(mix=0.5, x=1.0, v=0.0)[objective]
    pn.refine_file(ctx, obj, cin, cout, mode=mode, maxiter=a.maxiter, lattice=a.lattice)
print(f"PLACE_DONE {time.time() - t0:.0f} s; mem {nl_.peak_mem_gb()}", flush=True)
