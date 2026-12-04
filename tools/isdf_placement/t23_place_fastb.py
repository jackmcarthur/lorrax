"""Check of place_fastb.SeriesObjective (b from the Fourier series of the probe functions) against place_fast.FastObjective:
value and gradient at an orbit-closed production set and at random points, full q set and star=True; seconds of the
series setup and per warm evaluation; every device of the process against one device when there are several.

    t23_place_fastb.py <nio|si|hbn> <N or centroid file>[,...] [--nprobe 32]

Prints T23 lines and T23 ALL PASS (criteria: value 1e-9 relative + 1e-14, gradient 1e-6 relative; the two programs
share the pair Grams and the solve, so they differ by the rounding of b only, amplified by the conditioning).
"""
import argparse
import time

import numpy as np
import jax
from jax.sharding import Mesh

import place_lib as pl
import place_nio as pn
import place_fast as pf
import place_fastb as pb

ap = argparse.ArgumentParser()
ap.add_argument("crystal"); ap.add_argument("sets"); ap.add_argument("--nprobe", type=int, default=32)
a = ap.parse_args()
if a.crystal == "nio":
    import nio_lib as nl_
    ctx = pn.light_context(nl_.NIO_WFN, 64, 606)
    P = pn.make_probes(ctx, n_rand=a.nprobe, seed=0, cache=nl_.CACHE + f"/probes_c_n{a.nprobe}_s0.npy")
    S = None
else:
    import exp_common as ec
    try:
        import mat_common  # noqa: F401  (registers the ten table crystals; only in the first campaign's lane)
    except ImportError:
        pass
    S = ec.Setup(a.crystal)
    ctx = S.ctx
    P = pl.Probes(ctx, n_rand=a.nprobe, seed=0, q_subset=S.q_subset)
print(f"T23 {a.crystal}: {ctx.wfn.nk} k, L 1-{ctx.nl}, R 1-{ctx.nb}, {ctx.nocc} occupied, {P.n_probe} probes, {len(P.qs)} q, "
      f"devices {jax.devices()}", flush=True)
one = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
ok = True
peak = lambda: [round(d.memory_stats()["peak_bytes_in_use"] / 1e9, 2) if d.platform == "gpu" else None for d in jax.devices()]


def compare(tag, o0, o1, p, n_rep=3):
    global ok
    v0, g0 = o0.value_and_grad(p)
    v1, g1 = o1.value_and_grad(p)
    f0, f1 = o0.t_calls[-1], o1.t_calls[-1]
    for _ in range(n_rep):
        o0.value_and_grad(p); o1.value_and_grad(p)
    g0, g1 = np.asarray(g0), np.asarray(g1)
    rel = float(np.linalg.norm(g1 - g0) / np.linalg.norm(g0))
    good = rel < 1e-6 and abs(v1 - v0) < 1e-9 * abs(v0) + 1e-14
    ok &= good
    print(f"T23 {tag} M {len(p)}: value {v1:.13e} against {v0:.13e} (relative {abs(v1 - v0) / abs(v0):.1e}), gradient "
          f"difference {rel:.2e}; warm seconds {min(o1.t_calls[-n_rep:]):.4f} against {min(o0.t_calls[-n_rep:]):.4f}, "
          f"first call {f1:.2f} against {f0:.2f}; peak GB so far {peak()} {'PASS' if good else 'FAIL'}", flush=True)


for item in a.sets.split(","):
    pts = np.asarray(nl_.read_centroids(item, ctx.grid)[0] if S is None else S.select_sym(int(item), 0)[0])
    rnd = np.random.default_rng(1).random((max(len(pts) // 4, 64), 3))
    for star in (False, True):
        fast = pf.FastObjective(ctx, P, star=star, mesh=one)
        ser = pb.SeriesObjective(ctx, P, star=star, mesh=one)
        t0 = time.time(); ser._q_args()
        print(f"T23 series setup star={star}: {ser.t_setup:.2f} s, box {ser.box.tolist()} = {int(np.prod(ser.box))} grid "
              f"points, {ser.n_g} coefficients kept, {len(ser.q_used)} q", flush=True)
        compare(f"series against fast, star={star}, production", fast, ser, pts)
        if not star:
            compare("series against fast, random", fast, ser, rnd)
            if len(jax.devices()) > 1:
                multi = pb.SeriesObjective(ctx, P)
                compare(f"series on {multi.n_dev} devices against series on one, production", ser, multi, pts)
print("T23 ALL PASS" if ok else "T23 FAILED", flush=True)
