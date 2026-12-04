"""place_fast_cli: refine an orbit-closed ISDF centroid file on the Coulomb-weighted placement objective
J = (1 - a) J_v + a J_x as ONE short process on all devices it is given (speed campaign, lane K, 2026-12-03).
Same objective, probes and file formats as place_points_cli.py / place_cli.py; the pieces are the fast ones:
probes by place_probes_fast.fast_probes, value and gradient by place_fast.FastObjective (or place_fastb.SeriesObjective),
optimiser place_opt.lbfgs_sym.  Check: t24_place_fast_cli.py.

usage: place_fast_cli.py WFN.h5 centroids_in.txt centroids_out.txt [--left 0:64] [--right 0:606] [--nocc N]
           [--n-probe 15] [--star|--no-star] [--maxiter 60] [--stop 5,0.03|none] [--seed 0] [--objective auto|fast|series]
           [--optimiser lbfgs_sym|present] [--occ-weight 0.5] [--lattice 483840] [--ranks] [--jit-cache DIR]
  --n-probe    random Coulomb probes per q (one deterministic probe is added, as everywhere in place_lib).
               Defaults = the campaign default of notes/O.md: 16 probes per q, star, lbfgs_sym, stop (5, 0.03), cap 60
  --star       probes on one q per star only, weighted with the star multiplicity (place_probes_fast.q_stars)
  --stop       W,R: lbfgs_sym stops at the first iteration k >= W with J_{k-W} - J_k < R J_k (place_opt.lbfgs_sym)
  --objective  fast: b by the contraction with psi at the points;  series: b from the Fourier series of the probe
               functions (exact only for k-points stored to full precision, pays for many bands);  auto: series
               where it is exact, its two GEMMs are at least four times smaller and its setup (one device) is
               expected to be recovered: 2.8 x series box x devices < maxiter x points;  else fast
  --optimiser  lbfgs_sym: L-BFGS-B in orthonormal reduced orbit variables (place_opt);  present: the
               parametrisation of opt_lib.Objective.optimise_symmetric
  --ranks      one rank per GPU under srun (LORRAX launch form): initialise the communicator stack first
  --jit-cache  directory of JAX's persistent compilation cache for the one-process form (default
               <lxkit.user_cache_dir("place_fast_jit")>/dev<device count>; "" = off, every program compiled in the
               process).  Under --ranks the LORRAX runtime arms its own (common.jax_compile_cache).
The input must be closed under the decorated-atom space group; the output is closed in exact integers on the
centroid lattice.  Receipt ``<out>.json``: stage table in seconds (``stages``: python_start = exec of the process to
the first line of this file, imports, devices = what is left of the start of the JAX backend on the cards after the
imports (it runs in a thread behind them; its own duration is ``device_start_seconds``), context = WFN read + tables + centroid file, probes, setup, first_call
(compile), evaluations, write = unfold + file + J of the written set), ``seconds_total`` from the exec of the
process, nfev, J before / after / of the written file, device peak per device, device count, allocator setting.
"""
import time

_T = [("line1", time.time())]
import argparse
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("wfn"); p.add_argument("cin"); p.add_argument("cout")
p.add_argument("--left", default="0:64"); p.add_argument("--right", default="0:606")
p.add_argument("--nocc", type=int, default=None)
p.add_argument("--n-probe", type=int, default=15)              # random probes per q; one deterministic is added
p.add_argument("--star", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--maxiter", type=int, default=60)
p.add_argument("--stop", default="5,0.03")                     # "none" switches the rule off
p.add_argument("--seed", type=int, default=0)
p.add_argument("--objective", default="auto", choices=("auto", "fast", "series"))
p.add_argument("--optimiser", default="lbfgs_sym", choices=("lbfgs_sym", "present"))
p.add_argument("--occ-weight", type=float, default=0.5)
p.add_argument("--lattice", type=int, default=483840)
p.add_argument("--ranks", action="store_true")
p.add_argument("--jit-cache", default=None)
a = p.parse_args()


def tick(name):
    _T.append((name, time.time()))
    print(f"[place_fast_cli] {name}: {_T[-1][1] - _T[-2][1]:.2f} s", flush=True)


def proc_start():
    """Wall-clock time of the exec of this process: start time of /proc/self/stat (field 22, clock ticks after
    boot) against /proc/uptime; the first line of this file where /proc is not there."""
    try:
        ticks = int(open("/proc/self/stat").read().rsplit(")", 1)[1].split()[19])
        return time.time() - (float(open("/proc/uptime").read().split()[0]) - ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError):
        return _T[0][1]


import runtime

mesh = None
if a.ranks:                                             # above the first ``import jax``
    mesh = runtime.initialize_communicator_stack(platform="gpu").mesh
import threading

# ponytail: the PYTHONPATH directories of a LORRAX environment sit on the shared file system in front of the stdlib
# and site-packages, and every top-level import asks each of them: moved behind for the third-party imports
# (numpy + jax + scipy.optimize + h5py 21-25 s -> 19 s on a slow day, lane/k23_path_import.sh), restored after.
# Only third-party modules may be imported in between: a LORRAX service found through the environment's .pth files
# instead of PYTHONPATH is another checkout (the source-closure guard of the runtime refuses it).
_pp = [x for x in os.environ.get("PYTHONPATH", "").split(":") if x]
_path = list(sys.path)
sys.path[:] = [x for x in _path if x not in _pp] + _pp
import numpy as np

# ponytail: the imports beside JAX (HDF5; space group, orbit ids, L-BFGS-B, unfold: several seconds from a shared file
# system) run in a thread beside it; the import locks make their first use wait for them
side = threading.Thread(target=lambda: [__import__(m) for m in ("h5py", "scipy.optimize", "scipy.spatial")], daemon=True)
side.start()
import jax

t_dev = []


def start_devices():                                    # the CUDA contexts of all cards, behind the remaining imports
    t = time.time()
    jax.local_devices()
    t_dev.append(time.time() - t)


dev_thread = threading.Thread(target=start_devices, daemon=True)
dev_thread.start()
side.join()
sys.path[:] = _path
import nio_lib as nl_
import offgrid_lib as og
import place_nio as pn
import place_fast as pf
import place_fastb as pb
import place_probes_fast as ppf
import place_opt as po

tick("imports")
t_late = []
threading.Thread(target=lambda t=time.time(): [__import__(m) for m in ("symmetry_maps", "centroid.lattice_orbits")]
                 and t_late.append(time.time() - t), daemon=True).start()   # for the space group and the unfold: 1.5 s
# and more; a stage that needs them earlier waits for them (small cells: the wait shows in the optimiser stage)
dev_thread.join()
jit_cache = None
if not a.ranks and a.jit_cache != "":
    from lxkit import user_cache_dir
    jit_cache = a.jit_cache or os.path.join(str(user_cache_dir("place_fast_jit")), f"dev{len(jax.devices())}")
    os.makedirs(jit_cache, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", jit_cache)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    n_cached = len(os.listdir(jit_cache))
rank0 = jax.process_index() == 0
tick("devices")
if a.left.split(":")[0] != "0" or a.right.split(":")[0] != "0":
    raise SystemExit("place_fast_cli: --left and --right must start at band 0 (windows 0:L, 0:B)")
nl, nb = (int(s.split(":")[1]) for s in (a.left, a.right))
ctx = pn.light_context(a.wfn, nl, nb, nocc=a.nocc)
w = ctx.wfn
R, Rinv, tau = sym = w.space_group()
pts0, _, header = nl_.read_centroids(a.cin, ctx.grid)
oid = pn.orbit_ids(pts0, sym)                           # asserts closure of the input
tick("context")
star = {}
if a.star:
    reps, mult, _ = ppf.q_stars(ctx.qs, R)
    star = dict(q_subset=reps, star_mult=mult)
if a.ranks:     # ponytail: place_probes_fast gathers on jax.devices()[0], another process's card under ranks: every
    _devices, jax.devices = jax.devices, jax.local_devices      # rank projects all probes on its own card instead
probes = ppf.fast_probes(ctx, n_rand=a.n_probe, seed=a.seed, **star)
if a.ranks:
    jax.devices = _devices
tick("probes")
kind = a.objective
if kind == "auto":                                      # series where it is exact and pays
    # ponytail: cost model fitted to ONE measurement (NiO 2112 points, 8 probes x 4 q, A100: setup 3.6 s on one
    # device, saving 0.07 s per evaluation on one card and 0.02 s on four, i.e. break-even near box / M evaluations
    # per device); 2.8 = cap / evaluations where the stop rule ended earliest (60 / 21).  Measure again if it matters.
    kind = "series" if (pb.series_exact(ctx)[0] <= 1e-13 and pb.series_gain(ctx) >= 4.0
                        and 2.8 * np.prod(pb.series_box(ctx)) * len(jax.devices()) < a.maxiter * len(pts0)) else "fast"
obj = (pb.SeriesObjective if kind == "series" else pf.FastObjective)(ctx, probes, occ_weight=a.occ_weight, mesh=mesh)
obj._q_args()                                           # probe coefficients (and the series) on the devices
tick("setup")
_vg, first = obj.value_and_grad, []


def vg(pts):                                            # fingerprint of the first value and gradient for the receipt
    out = _vg(pts)
    if not first:
        g = np.asarray(out[1])
        first.append(dict(value=float(out[0]), g_norm=float(np.linalg.norm(g)),
                          g_dot_d=float(np.sum(g * np.random.default_rng(0).standard_normal(g.shape)))))
    return out


obj.value_and_grad = vg
if a.optimiser == "lbfgs_sym":
    stop = (int(a.stop.split(",")[0]), float(a.stop.split(",")[1])) if a.stop and a.stop != "none" else None
    pts1, orbit1, info = po.lbfgs_sym(obj, pts0, oid, sym, w.avec, maxiter=a.maxiter, verbose=rank0, stop=stop)
else:
    pts1, orbit1, info = obj.optimise_symmetric(pts0, oid, sym, w.avec, maxiter=a.maxiter, verbose=rank0)
nfev = obj.n_call
tick("optimise")
from centroid.lattice_orbits import unfold_on_lattice
lat = np.full(3, a.lattice, np.int64)
reps = np.array([pts1[orbit1 == o][0] for o in range(int(orbit1.max()) + 1)])
rows, _, uinfo = unfold_on_lattice(reps, tuple(int(x) for x in lat), Rinv, tau, w.avec * og.BOHR_ANG, 1e-6)
out = rows / lat.astype(float)
jv, jx = obj.parts(out)                                 # J of the set that is written
if rank0:
    head = [h[2:] if h.startswith("# ") else h.lstrip("#") for h in header if "centroid lattice" not in h]
    head += [f"centroid lattice: {lat[0]} {lat[1]} {lat[2]} (coordinates are multiples of 1/M on this lattice, not FFT-box cells)",
             f"positions refined by tools/isdf_placement/place_fast_cli.py: orbit-closed, objective (1 - a) J_v + a J_x with "
             f"a = {a.occ_weight} on {probes.n_probe} Coulomb probes x {len(probes.qs)} q{' (star representatives)' if a.star else ''}, "
             f"{kind} b, {a.optimiser}, {info['j0']:.3e} -> {info['j1']:.3e} in {nfev} evaluations, source {a.cin}"]
    os.makedirs(os.path.dirname(os.path.abspath(a.cout)), exist_ok=True)
    np.savetxt(a.cout + ".tmp", out, header="\n".join(head), fmt="%.12f", delimiter=" ", comments="# ")
    os.replace(a.cout + ".tmp", a.cout)
tick("write")
t_proc = proc_start()
stages = {"python_start": _T[0][1] - t_proc}
stages.update({name: t - _T[i][1] for i, (name, t) in enumerate(_T[1:])})
stages["first_call"] = obj.t_calls[0]                   # the first evaluation of the optimiser compiles the program
stages["evaluations"] = stages.pop("optimise") - stages["first_call"]
peak = [(d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2.0 ** 30 for d in jax.local_devices()]
rec = dict(stages=stages, seconds_total=time.time() - t_proc, nfev=nfev, nit=info.get("nit"), j0=info["j0"], j1=info["j1"],
           jv_written=jv, jx_written=jx, j_written=(1.0 - a.occ_weight) * jv + a.occ_weight * jx,
           sec_per_vg=float(np.mean(obj.t_calls[1:nfev])) if nfev > 1 else None, n_in=len(pts0), n_out=len(out),
           device_peak_gb=peak, n_dev=obj.n_dev, ranks=jax.process_count(), hardware=str(jax.devices()[0]),
           allocator={k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION",
                                                     "XLA_PYTHON_CLIENT_ALLOCATOR")},
           objective=kind, shard_mode=getattr(obj, "shard_mode", None), optimiser=a.optimiser, n_probe=probes.n_probe, n_q=len(probes.qs), star=a.star,
           maxiter=a.maxiter, stop=a.stop, seed=a.seed, occ_weight=a.occ_weight, lattice=a.lattice,
           windows=f"L 0:{nl} R 0:{nb} occ {ctx.nocc}", nk=int(w.nk), grid=[int(x) for x in ctx.grid],
           n_sym=len(R), n_free=info.get("n_free"), message=info.get("message"), unfold=uinfo, source=a.cin,
           device_start_seconds=t_dev[0] if t_dev else None, late_import_seconds=t_late[0] if t_late else None,
           optimiser_seconds=info.get("seconds"), first_vg=first[0], hist=info.get("hist"), series_setup=getattr(obj, "t_setup", None), n_g=getattr(obj, "n_g", None), argv=sys.argv,
           jit_cache=dict(dir=jit_cache, entries_before=n_cached, entries_after=len(os.listdir(jit_cache))) if jit_cache
           else "LORRAX runtime" if a.ranks else None)
if rank0:
    json.dump(rec, open(a.cout + ".json", "w"), indent=1, default=float)
    print("PLACE_FAST", json.dumps({k: v for k, v in rec.items() if k not in ("unfold", "argv", "hist")}, default=float), flush=True)
    print(f"PLACE_FAST_DONE {rec['seconds_total']:.1f} s", flush=True)
