"""place_nio: the Coulomb-weighted refinement of place_lib for LARGE cells (NiO) and for centroid files.

Differences from place_lib (same objective, same conventions, same numbers; check: t11_place_cli.py):
* ``light_context(wfn, nl, nb)``: a nio_lib.NioContext without the exact-exchange reference (psi(G) only);
* ``make_probes``: psi on the FFT grid is built k by k and held on the device ONLY while the probes are projected
  (NiO: 8 k x 4.2 GB), then dropped; c (nq, P, nk, nl, nb) is cached on disk (NiO, 33 probes: 1.3 GB);
* ``QObjective``: value and gradient q by q (the reverse-mode tape of one q at a time instead of all q: NiO at
  2112 points would not fit otherwise).  Same ``parts`` / ``value_and_grad`` / ``optimise_*`` as CoulombObjective;
* ``refine_file``: centroid file -> refined centroid file on a centroid lattice (what $OLD/lane/opt_points_cli.py
  did for the unit-weight objective), with or without orbit closure.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

import offgrid_lib as og
import nio_lib as nl_
import place_lib as pl


class _Light(nl_.NioContext):
    def _reference(self):                                   # no exact exchange, no pair norms: placement only
        pass


def light_context(wfn, nl, nb, nocc=None):
    return _Light(wfn, nb, nl, nocc=nocc, hold_grid=False)


class _LazyPsiR:
    """``ctx.psi_r[ik, :nl]`` / ``ctx.psi_r[ik]`` for a context that builds psi on the grid one k at a time."""

    def __init__(self, ctx):
        self.ctx = ctx

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self.ctx.psi_grid_k(int(key[0]))[key[1]]
        return self.ctx.psi_grid_k(int(key))


def make_probes(ctx, n_rand=32, seed=0, q_subset=None, cache=None, batch=8, **kw):
    """place_lib.Probes on a context without ``psi_r``; ``cache``: .npy file of c (written if absent)."""
    lazy = not hasattr(ctx, "psi_r")
    if cache and os.path.isfile(cache):
        p = pl.Probes.__new__(pl.Probes)                    # the object without the projection
        p.ctx, p.n_rand, p.n_det, p.weight, p.batch = ctx, int(n_rand), int(kw.get("n_det", 1)), "coulomb", batch
        p.qs = list(range(len(ctx.qs))) if q_subset is None else [int(q) for q in q_subset]
        p.n_probe = p.n_rand + p.n_det
        p.c = jnp.asarray(np.load(cache))
        assert p.c.shape[:2] == (len(p.qs), p.n_probe), f"probe cache {cache} has shape {p.c.shape}"
        p.t_project = 0.0
    else:
        if lazy:
            ctx.psi_r, ctx.hold_grid = _LazyPsiR(ctx), True
        try:
            p = pl.Probes(ctx, n_rand=n_rand, seed=seed, q_subset=q_subset, batch=batch, **kw)
        finally:
            if lazy:
                ctx.hold_grid = False
                ctx._grid_cache.clear()
                del ctx.psi_r
        if cache:
            np.save(cache + f".{os.getpid()}.npy", np.asarray(p.c))
            os.replace(cache + f".{os.getpid()}.npy", cache)
    a2 = jnp.abs(p.c) ** 2
    p.norm = np.asarray(jnp.sum(a2, axis=(1, 2, 3, 4)))
    p.norm_occ = np.asarray(jnp.sum(a2[..., :ctx.nocc], axis=(1, 2, 3, 4)))
    return p


class QObjective(pl.CoulombObjective):
    """CoulombObjective evaluated q by q (one jitted function of one q; value and gradient are sums over q)."""

    def __init__(self, ctx, probes, lam_rel=1e-9, occ_weight=0.5):
        self.ctx, self.probes, self.fresh, self.occ_weight = ctx, probes, 0, float(occ_weight)
        self.n_call, self.n_draw, self.t_vg = 0, 0, 0.0
        store, inv = ctx.store, 1.0 / np.sqrt(ctx.wfn.n_r)
        nk, ns, nl, nocc = ctx.wfn.nk, ctx.wfn.ns, ctx.nl, ctx.nocc
        kq_sel = np.asarray(ctx.kq)[probes.qs]

        def cap_q(pts, kq_row, c_q, wv, wx):                # the body of CoulombObjective.captured for one q
            m = pts.shape[0]
            x = jax.vmap(lambda cc, g, k: og._psi_points_one(cc, g, k, pts, inv))(store.c, store.g, store.k)
            flat = lambda y: jnp.transpose(y, (0, 2, 3, 1)).reshape(nk, ns * m, y.shape[1])
            gram_k = lambda y: flat(y) @ jnp.conj(jnp.transpose(flat(y), (0, 2, 1)))
            xr = x[kq_row]
            gl, gr, go = gram_k(x[:, :nl]), gram_k(xr), gram_k(xr[:, :nocc])
            pair = lambda a, b: jnp.sum((jnp.conj(a) * b).reshape(nk, ns, m, ns, m), axis=(0, 1, 3))
            gram = pair(gl, gr)
            gram = 0.5 * (gram + jnp.conj(gram.T))
            chol = jnp.linalg.cholesky(gram + lam_rel * jnp.real(jnp.trace(gram)) / m * jnp.eye(m, dtype=gl.dtype))
            b = pl._b_one_q(x[:, :nl], xr, c_q).T
            y = jax.scipy.linalg.solve_triangular(chol, b, lower=True)
            cap_v = jnp.sum(jnp.abs(y) ** 2)
            a = jax.scipy.linalg.solve_triangular(jnp.conj(chol.T), y, lower=False)
            b_d = pl._b_one_q(x[:, :nl], xr[:, :nocc], c_q[..., :nocc]).T
            cap_x = 2 * jnp.sum(jnp.real(jnp.conj(a) * b_d)) - jnp.sum(jnp.real(jnp.conj(a) * (pair(gl, go) @ a)))
            return wv * cap_v + wx * cap_x, (cap_v, cap_x)

        f, fg = jax.jit(cap_q), jax.jit(jax.value_and_grad(cap_q, has_aux=True))

        def val(pts, c, nv, nx, alpha):
            cv = cx = 0.0
            for j in range(len(kq_sel)):
                _, (a, b) = f(pts, kq_sel[j], c[j], 0.0, 0.0)
                cv, cx = cv + float(a), cx + float(b)
            jv, jx = 1.0 - cv / nv, 1.0 - cx / nx
            return (1.0 - alpha) * jv + alpha * jx, (jv, jx)

        def vg(pts, c, nv, nx, alpha):
            cv = cx = 0.0
            g = 0.0
            for j in range(len(kq_sel)):
                (_, (a, b)), gj = fg(pts, kq_sel[j], c[j], -(1.0 - alpha) / nv, -alpha / nx)
                cv, cx, g = cv + float(a), cx + float(b), g + gj
            jv, jx = 1.0 - cv / nv, 1.0 - cx / nx
            return ((1.0 - alpha) * jv + alpha * jx, (jv, jx)), g

        self._val, self._vg = val, vg


def orbit_ids(pts, sym):
    """Orbit label per point of a set closed under ``sym`` (periodic k-d tree; asserts closure)."""
    from scipy.spatial import cKDTree
    R, Rinv, tau = sym
    p = np.mod(np.asarray(pts, float), 1.0)
    p[p >= 1.0] = 0.0
    tree = cKDTree(p, boxsize=1.0)
    perms = []
    for s in range(len(Rinv)):
        img = np.mod(p @ np.asarray(Rinv[s]).T + np.asarray(tau[s]), 1.0)
        img[img >= 1.0] = 0.0
        d, j = tree.query(img, distance_upper_bound=1e-7)
        assert np.all(np.isfinite(d)), "the input set is not closed under the decorated-atom space group"
        perms.append(j)
    label = np.arange(len(p))
    while True:
        new = label
        for j in perms:
            new = np.minimum(new, new[j])
        if np.array_equal(new, label):
            break
        label = new
    return np.unique(label, return_inverse=True)[1]


def refine_file(ctx, obj, cin, cout, mode="sym", maxiter=100, lattice=483840, note=""):
    """Refine the points of the centroid file ``cin`` on ``obj`` and write the centroid file ``cout`` (rows on
    the centroid lattice ``lattice``^3, named in the header; orbit-closed in exact integers for ``mode="sym"``).
    Returns the info dict (also written to ``cout + ".json"``)."""
    t0 = time.time()
    w = ctx.wfn
    pts0, in_lat, header = nl_.read_centroids(cin, ctx.grid)
    lat = np.full(3, int(lattice), np.int64)
    n0, tv0 = obj.n_call, obj.t_vg
    info = dict(mode=mode, source=cin, n_in=int(len(pts0)), occ_weight=obj.occ_weight, n_probe=obj.probes.n_probe)
    if mode == "sym":
        R, Rinv, tau = sym = w.space_group()
        oid = orbit_ids(pts0, sym)
        pts1, orbit1, inf = obj.optimise_symmetric(pts0, oid, sym, w.avec, maxiter=maxiter)
        from centroid.lattice_orbits import unfold_on_lattice
        reps = np.array([pts1[orbit1 == o][0] for o in range(int(orbit1.max()) + 1)])
        rows, _, uinfo = unfold_on_lattice(reps, tuple(int(x) for x in lat), Rinv, tau, w.avec * og.BOHR_ANG, 1e-6)
        info.update(inf, n_sym=len(R), unfold=uinfo)
    else:
        pts1, inf = obj.optimise_free(pts0, maxiter=maxiter)
        rows = np.unique(np.rint(pts1 * lat).astype(np.int64) % lat, axis=0)
        info.update(inf)
    out = rows / lat.astype(float)
    jv, jx = obj.parts(out)
    n_vg = obj.n_call - n0
    info.update(n_out=int(len(out)), jv_written=jv, jx_written=jx, n_vg=n_vg,
                sec_per_vg=(obj.t_vg - tv0) / max(n_vg, 1), seconds_total=time.time() - t0, mem_gb=nl_.peak_mem_gb(),
                dmin_ang=nl_.nearest_pair_bohr(out, w.avec) * og.BOHR_ANG)
    head = [h[2:] if h.startswith("# ") else h.lstrip("#") for h in header if "centroid lattice" not in h]
    head.append(f"centroid lattice: {lat[0]} {lat[1]} {lat[2]} (coordinates are multiples of 1/M on this lattice, "
                "not FFT-box cells)")
    head.append(f"positions refined by isdf_placement_20261202/lane/place_nio.py: mode {mode}, objective "
                f"(1 - a) J_v + a J_x with a = {obj.occ_weight} on {obj.probes.n_probe} Coulomb probes, "
                f"{info['j0']:.3e} -> {info['j1']:.3e}, {info.get('nit', 0)} L-BFGS iterations, source {cin}{note}")
    os.makedirs(os.path.dirname(os.path.abspath(cout)), exist_ok=True)
    np.savetxt(cout + ".tmp", out, header="\n".join(head), fmt="%.12f", delimiter=" ", comments="# ")
    os.replace(cout + ".tmp", cout)
    json.dump(info, open(cout + ".json", "w"), indent=1, default=float)
    print("PLACE", json.dumps({k: v for k, v in info.items() if k not in ("history", "unfold")}, default=float), flush=True)
    return info
