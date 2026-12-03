"""Shared setup of the follow-up experiments of 2026-12-01 evening (owner's questions on conditioning and on
micro-adjustments): one crystal, the production selection with and without orbit closure, and the receipts
every arm reports.  Laptop GPU; LORRAX used as a library.

    S = Setup("si")            # or "hbn"
    pts, oid = S.select_sym(n_c, seed)        # production: orbit Lloyd, snap, unfold, refill, orbit-blocked prune
    pts      = S.select_ns(n_c, seed)         # production without symmetry: Lloyd on literal points, snap, prune
    row      = S.record(rows, out, arm, n_c, seed, pts, extra)     # exchange error, residual, condition number ...

Every number in a row is measured on the full FFT grid against the exact pair densities (og.isdf_metrics):
``rms`` / ``max`` exchange error (meV) of the left-window bands, ``resid_mean`` relative fit residual averaged
over q, ``cond_max`` largest Gram condition number over q, ``closed`` number of space-group operations under
which the set is closed, ``spread_multiplet`` exchange spread inside degenerate multiplets (meV).
"""
import json
import os
import time

import numpy as np

import offgrid_lib as og
import select_lib as sl

CRYSTALS = {
    "si": dict(path="/home/jackm/lorrax_offgrid_20261201/work/si_k2/WFN.h5", nl=16, nb=52, q_subset=None),
    "hbn": dict(path="/home/jackm/projects/lorrax_main_wt/tests/regression/hbn_cohsex_debug/WFN.h5", nl=28, nb=40,
                q_subset="sub3"),
}


class Setup:
    def __init__(self, name):
        c = CRYSTALS[name]
        self.name = name
        # OFFGRID_WFN_SI / OFFGRID_WFN_HBN point at a copy of the same file on another machine
        self.w = w = og.Wfn(os.environ.get("OFFGRID_WFN_" + name.upper(), c["path"]))
        self.nocc = w.n_occ()
        self.nl, self.nb = og.clean_window_edge(w, c["nl"]), og.clean_window_edge(w, c["nb"])
        self.sym = w.space_group()
        self.n_sym = len(self.sym[0])
        self.ctx = og.FitContext(w, self.nb, self.nl, self.nocc)
        self.weight = sl.kmeans_weight(self.ctx, sym=self.sym)                 # (n1, n2, n3), the k-means mass
        self.h = sl.grid_spacing(w)                                            # bohr
        self.grid = np.asarray(w.fft_grid)
        # q subset for test-sample objectives (hBN: every third q, as in the earlier runs, for memory)
        self.q_subset = (None if c["q_subset"] is None else
                         list(range(0, len(self.ctx.qs), int(c["q_subset"].replace("sub", "")))))
        self.offsets = og.min_image_offsets(w.avec)

    # ── production selections ────────────────────────────────────────────────────────────────────────────
    def reps(self, n_c, seed, oversample=3):
        m_cand = int(oversample * n_c)
        return sl.lloyd_reps(self.w, self.weight, int(np.ceil(m_cand / self.n_sym)), seed, self.sym)[0], m_cand

    def pool_sym(self, n_c, seed, oversample=3):
        reps, m_cand = self.reps(n_c, seed, oversample)
        return sl.pool_ongrid(reps, self.w, self.weight, self.sym, m_cand)        # (points, orbit ids)

    def select_sym(self, n_c, seed, oversample=3):
        pool, oid = self.pool_sym(n_c, seed, oversample)
        sel, sel_oid, _ = sl.prune(self.ctx, pool, oid, n_c)
        return sel, sel_oid

    def lloyd_ns(self, n_c, seed, oversample=3):
        """Lloyd means on literal points (no symmetry), continuous fractional coordinates, (3 n_c, 3)."""
        from centroid import kmeans_isdf as km
        m_cand = int(oversample * n_c)
        init, _ = km._decide_init_method(m_cand, self.w.n_r)
        _, cent, _, _ = km.weighted_kmeans_jax(self.w.avec * og.BOHR_ANG, self.weight, N_c=m_cand, seed=int(seed),
                                               mesh=sl.mesh(), mesh_axis=("x", "y"), init_method=init,
                                               return_labels=False)
        return np.asarray(cent)

    def pool_ns(self, n_c, seed, oversample=3):
        from centroid import kmeans_isdf as km
        cent = self.lloyd_ns(n_c, seed, oversample)
        snapped = km.ensure_unique_centroids(cent, self.w.fft_grid, rho=self.weight)
        return np.unique(np.rint(np.asarray(snapped) * self.grid).astype(int) % self.grid, axis=0) / self.grid.astype(float)

    def select_ns(self, n_c, seed, oversample=3):
        pool = self.pool_ns(n_c, seed, oversample)
        sel, _, _ = sl.prune(self.ctx, pool, np.arange(len(pool)), n_c)
        return sel

    # ── receipts ─────────────────────────────────────────────────────────────────────────────────────────
    def multiplet_spread(self, sx):
        worst = 0.0
        for ik in range(self.w.nk):
            e = self.w.el[ik, :self.nl]
            b0 = 0
            for b in range(1, self.nl + 1):
                if b == self.nl or e[b] - e[b - 1] > 1e-5:
                    if b - b0 > 1:
                        worst = max(worst, float(np.ptp(sx[ik, b0:b])))
                    b0 = b
        return worst * 1e3

    def closed_ops(self, pts):
        R, Rinv, tau = self.sym
        perm = og.point_permutations(np.asarray(pts), Rinv, tau, self.w.avec)
        return int(np.sum(np.all(perm >= 0, axis=1)))

    def on_grid(self, pts):
        x = np.asarray(pts) * self.grid
        return bool(np.abs(x - np.rint(x)).max() < 1e-6)

    def dist_to_atom(self, pts):
        """Distance of every point to the nearest atom (Angstrom) and that atom's type."""
        d = np.asarray(pts)[:, None, :] - self.w.atom_crys[None, :, :]
        _, dist = og.min_image(d, self.w.avec, self.offsets)
        j = np.argmin(dist, axis=1)
        return dist[np.arange(len(j)), j] * og.BOHR_ANG, self.w.atom_types[j]

    def weight_at(self, pts):
        """k-means mass at grid points (nearest grid point for off-grid ones), relative to its maximum."""
        idx = np.rint(np.asarray(pts) * self.grid).astype(int) % self.grid
        return self.weight[idx[:, 0], idx[:, 1], idx[:, 2]] / float(self.weight.max())

    def record(self, rows, out, arm, n_c, seed, pts, extra=None, tile=32, verbose=True):
        t0 = time.time()
        pts = np.asarray(pts)
        m = og.isdf_metrics(self.ctx, pts, tile=tile)
        row = dict(crystal=self.name, arm=arm, n_req=int(n_c), seed=int(seed), n=int(len(pts)), rms=m["rms"],
                   max=m["max"], cond_max=float(m["cond"].max()), cond_gmean=float(np.exp(np.mean(np.log(m["cond"])))),
                   resid_mean=float(m["resid"].mean()), resid_max=float(m["resid"].max()),
                   closed=self.closed_ops(pts), on_grid=self.on_grid(pts),
                   spread_multiplet=self.multiplet_spread(m["sx"]),
                   dmin=og.nearest_pair_distance(pts, self.w.avec) * og.BOHR_ANG, **(extra or {}))
        rows.append(row)
        if verbose:
            print(f"  {self.name:3s} {arm:16s} N {n_c:4d} seed {seed} n {row['n']:4d} closed {row['closed']:2d}/{self.n_sym} "
                  f"grid {int(row['on_grid'])} Sx rms {row['rms']:8.3f} meV resid {row['resid_mean']:.3e} "
                  f"cond {row['cond_max']:.2e} spread {row['spread_multiplet']:.1e} ({time.time() - t0:.1f} s)", flush=True)
        if out:
            json.dump(dict(meta=dict(crystal=self.name, nl=self.nl, nb=self.nb, grid=[int(x) for x in self.grid],
                                     n_sym=self.n_sym, h_ang=self.h * og.BOHR_ANG), rows=rows),
                      open(out, "w"), indent=1, default=float)
        return row
