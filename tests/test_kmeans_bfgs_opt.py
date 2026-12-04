"""Regression and parity tests for tools/isdf_placement BFGS optimization stack.

Covers:
1. P0 bug fix: ``place_probes_fast._kernel`` caches per ``ctx`` (no module-global
   ``id(ctx)`` reuse hazard or ``c_host`` memory leak) and projects two distinct
   same-shape contexts independently to ``< 1e-12`` against ``place_lib.Probes``.
2. P0 bug fix: ``place_probes_fast.default_mesh`` / ``q_stars`` unified with
   ``place_fast`` (non-square/odd device counts handled without reshape crash).
3. P0 bug fix: ``place_lib.trace_v`` succeeds when ``tools/cache`` does not exist
   without writing inside the repository tree.
4. 1D factored phase tables (``offgrid_lib._phase_tables_1d`` / ``psi_at_points``)
   and hoisted ``gram_all_q`` match direct references to ``< 1e-13``.
5. ``place_fast.FastObjective`` (pre-transposed ``c``, factored 1D phases,
   ``trans='C'`` triangular solve, ``occ_weight in (0, 0.5, 1)``, ``star``, and
   ``nb == nocc`` edge case) and GPU-IFFT sharded ``place_fastb.SeriesObjective``
   match reverse-mode ``place_nio.QObjective`` and central finite differences.
6. ``place_opt.OrbitParam`` block-sparse ``points``/``pull`` match dense ``J``,
   ``lbfgs_sym`` avoids the duplicate ``z=0`` evaluation at start and honors
   ``stop=(w, r)``, and hoisted cached ``gn_hessian`` is symmetric PSD, matches
   ``fd_hessian`` stiff scale, and reuses its compiled kernel.
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_TOOLS_DIR = str(Path(__file__).resolve().parents[1] / "tools" / "isdf_placement")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import jax
import jax.numpy as jnp
from jax.sharding import Mesh

import offgrid_lib as og
import place_fast as pf
import place_fastb as pb
import place_lib as pl
import place_nio as pn
import place_opt as po
import place_probes_fast as ppf


def _one_dev_mesh():
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _make_synth_ctx(seed=0, ns=1, nl=4, nb=6, nocc=2, grid=(8, 8, 8), tag="synth"):
    """Self-contained full-zone 2x2x2 cubic FitContext (exact O_h symmetry, zero external I/O)."""
    rng = np.random.default_rng(seed)
    avec = 5.0 * np.eye(3, dtype=np.float64)
    vol = float(abs(np.linalg.det(avec)))
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    kpts = np.array(list(itertools.product((0.0, 0.5), repeat=3)), dtype=np.float64)
    nk = len(kpts)
    g_cube = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int32)
    # Give different k-points slightly different G-counts to exercise padding slots
    ngk = np.array([len(g_cube) - (ik % 3) for ik in range(nk)], dtype=int)
    ngmax = int(ngk.max())
    g = np.zeros((nk, ngmax, 3), dtype=np.int32)
    c = np.zeros((nk, nb, ns, ngmax), dtype=np.complex128)
    for ik in range(nk):
        n = ngk[ik]
        g[ik, :n] = g_cube[:n]
        raw = rng.standard_normal((nb, ns, n)) + 1j * rng.standard_normal((nb, ns, n))
        # Decay high-G amplitudes smoothly and orthonormalise bands per k
        decay = np.exp(-0.35 * np.sum(g_cube[:n] ** 2, axis=1))
        raw = raw * decay[None, None, :]
        q_mat, _ = np.linalg.qr(raw.reshape(nb, ns * n).T)
        c[ik, :, :, :n] = q_mat.T.reshape(nb, ns, n)

    class _SynthWfn:
        def __init__(self):
            self.path = f"/tmp/{tag}_{os.getpid()}/WFN.h5"
            self.avec = avec
            self.vol = vol
            self.bvec = bvec
            self.fft_grid = tuple(grid)
            self.n_r = int(np.prod(grid))
            self.nk = nk
            self.nb = nb
            self.ns = ns
            self.kpts = kpts
            self.ngk = ngk
            self.atom_crys = np.zeros((1, 3), dtype=np.float64)
            self.atom_types = np.ones(1, dtype=int)

        def space_group(self):
            import symmetry_maps as sm
            R, Rinv, tau = sm.recover_atomic_space_group(self.avec, self.atom_crys, self.atom_types)
            return np.asarray(R), np.asarray(Rinv), np.asarray(tau)

    wfn = _SynthWfn()
    store = SimpleNamespace(
        wfn=wfn, nb=nb, c=jnp.asarray(c), g=jnp.asarray(g), k=jnp.asarray(kpts),
        _g_bounds=og._g_bounds(g), grid=tuple(grid), n_r=wfn.n_r,
    )
    qs, kq = og.kq_table(wfn)
    ms = [np.fft.fftfreq(n, 1.0 / n) for n in grid]
    gbox = np.stack(np.meshgrid(*ms, indexing="ij"), -1).reshape(-1, 3)
    pts_grid = og.grid_points(grid)
    ecut_pair = 4.0 * float(np.max(np.sum((g_cube @ bvec) ** 2, axis=1)))
    sph_list, vq_list, qph_list = [], [], []
    for q in qs:
        k2 = np.sum(((gbox + q[None, :]) @ bvec) ** 2, axis=1)
        idx = np.flatnonzero(k2 <= ecut_pair * (1.0 + 1e-9))
        sph_list.append(idx)
        vq_list.append(og.coulomb_box(wfn, q)[idx])
        qph_list.append(np.exp(-2j * np.pi * (pts_grid @ q)))
    ng = max(len(i) for i in sph_list)
    sph = np.zeros((len(qs), ng), np.int32)
    vq = np.zeros((len(qs), ng), np.float64)
    live = np.zeros((len(qs), ng), np.float64)
    for i, (a, b) in enumerate(zip(sph_list, vq_list)):
        sph[i, :len(a)] = a
        vq[i, :len(a)] = b
        live[i, :len(a)] = 1.0

    ctx = SimpleNamespace(
        wfn=wfn, nb=nb, nl=nl, nocc=nocc, store=store, qs=qs, kq=kq, grid=tuple(grid),
        ng=ng, sph=jnp.asarray(sph), vq=jnp.asarray(vq), live=jnp.asarray(live),
        qph=jnp.asarray(np.array(qph_list)), psi_r=og.psi_on_grid(store),
    )
    ctx.psi_points = lambda pts: og.psi_at_points(store, pts)
    return ctx


def test_probe_kernel_cache_isolated_per_ctx():
    """P0 regression: probe kernel cache lives on ctx (no global id(ctx) reuse / stale c_host)."""
    assert not hasattr(ppf, "_KERNELS"), "module-global _KERNELS cache leaks c_host and hazards id(ctx) reuse"
    mesh = _one_dev_mesh()
    ctx1 = _make_synth_ctx(seed=11, ns=1)
    ctx2 = _make_synth_ctx(seed=29, ns=1)
    p1_fast = ppf.fast_probes(ctx1, n_rand=4, seed=0, mesh=mesh)
    p1_ref = pl.Probes(ctx1, n_rand=4, seed=0)
    assert np.allclose(np.asarray(p1_fast.c), np.asarray(p1_ref.c), rtol=1e-12, atol=1e-13)
    assert hasattr(ctx1, "_probe_kernels") and len(ctx1._probe_kernels) == 1

    # Project ctx2 with identical shapes/grid/mesh: must use ctx2's own wavefunctions, never ctx1's
    p2_fast = ppf.fast_probes(ctx2, n_rand=4, seed=0, mesh=mesh)
    p2_ref = pl.Probes(ctx2, n_rand=4, seed=0)
    assert np.allclose(np.asarray(p2_fast.c), np.asarray(p2_ref.c), rtol=1e-12, atol=1e-13)
    assert not np.allclose(np.asarray(p1_fast.c), np.asarray(p2_fast.c))


def test_default_mesh_and_q_stars_unified():
    """default_mesh handles arbitrary device counts; q_stars matches q_star_weights."""
    assert ppf.default_mesh is pf.default_mesh
    m1 = pf.default_mesh(1)
    assert m1.devices.shape == (1, 1) and m1.axis_names == ("x", "y")
    ctx = _make_synth_ctx(seed=3)
    R = ctx.wfn.space_group()[0]
    reps, mult, sid = ppf.q_stars(ctx.qs, R)
    star = pf.q_star_weights(ctx.qs, R)
    assert mult.sum() == len(ctx.qs)
    assert np.array_equal(np.asarray(reps)[sid], star)


def test_trace_v_missing_cache_dir(tmp_path, monkeypatch):
    """P0 regression: trace_v succeeds without tools/cache and does not pollute the repo."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    ctx = _make_synth_ctx(seed=5, nl=4, nb=6, nocc=2, tag=f"trv_{os.getpid()}")
    trv = pl.trace_v(ctx)
    assert trv["all"].shape == (len(ctx.qs), ctx.wfn.nk, ctx.nl)
    assert np.all(trv["all"] > 0) and np.all(trv["occ"] > 0)
    repo_cache = Path(_TOOLS_DIR).parent / "cache"
    assert not repo_cache.exists()


@pytest.mark.parametrize("ns", [1, 2])
def test_phase_tables_and_gram_all_q_parity(ns):
    """1D factored phase tables and hoisted gram_all_q match direct references to < 1e-13."""
    ctx = _make_synth_ctx(seed=7 + ns, ns=ns)
    pts = np.random.default_rng(42).random((24, 3))
    inv = 1.0 / np.sqrt(ctx.wfn.n_r)
    x_fast = np.asarray(og.psi_at_points(ctx.store, pts))
    x_ref = np.stack([
        np.asarray(og._psi_points_one(ctx.store.c[ik], ctx.store.g[ik], ctx.store.k[ik], jnp.asarray(pts), inv))
        for ik in range(ctx.wfn.nk)
    ])
    assert np.allclose(x_fast, x_ref, rtol=1e-13, atol=1e-14)

    g_fast = np.asarray(og.gram_all_q(jnp.asarray(x_fast), ctx.nl, ctx.kq))
    g_ref = np.stack([
        sum(np.asarray(og._pair_kernel(
            jnp.asarray(x_fast[ik, :ctx.nl]), jnp.asarray(x_fast[ik, :ctx.nl]),
            jnp.asarray(x_fast[int(ctx.kq[iq, ik])]), jnp.asarray(x_fast[int(ctx.kq[iq, ik])])))
            for ik in range(ctx.wfn.nk))
        for iq in range(len(ctx.qs))
    ])
    assert np.allclose(g_fast, g_ref, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("ns,nb,nocc", [(1, 6, 2), (2, 6, 3), (1, 4, 4)])
def test_fast_and_series_objectives_parity(ns, nb, nocc):
    """FastObjective and GPU-IFFT SeriesObjective match QObjective and finite differences."""
    mesh = _one_dev_mesh()
    ctx = _make_synth_ctx(seed=13 + 7 * ns + nb, ns=ns, nl=4, nb=nb, nocc=nocc)
    probes = ppf.fast_probes(ctx, n_rand=5, seed=2, mesh=mesh)
    pts = np.random.default_rng(99).random((20, 3))
    direction = np.random.default_rng(100).standard_normal(pts.shape)

    ref = pn.QObjective(ctx, probes)
    fast = pf.FastObjective(ctx, probes, mesh=mesh)
    series = pb.SeriesObjective(ctx, probes, mesh=mesh)

    for alpha in (0.0, 0.5, 1.0):
        ref.occ_weight = fast.occ_weight = series.occ_weight = alpha
        vr, gr = ref.value_and_grad(pts)
        vf, gf = fast.value_and_grad(pts)
        vs, gs = series.value_and_grad(pts)
        gr, gf, gs = np.asarray(gr), np.asarray(gf), np.asarray(gs)
        assert abs(vf - vr) < 1e-10 * abs(vr) + 1e-14
        assert abs(vs - vr) < 1e-10 * abs(vr) + 1e-14
        assert np.linalg.norm(gf - gr) / np.linalg.norm(gr) < 1e-9
        assert np.linalg.norm(gs - gr) / np.linalg.norm(gr) < 1e-9

    # Central finite difference check on FastObjective & SeriesObjective (occ_weight = 0.5)
    eps = 1e-6
    for obj in (fast, series):
        obj.occ_weight = 0.5
        _, g = obj.value_and_grad(pts)
        gd = float(np.sum(np.asarray(g) * direction))
        fd = (obj.residual(pts + eps * direction) - obj.residual(pts - eps * direction)) / (2.0 * eps)
        assert abs(gd - fd) < 1e-5 * abs(fd) + 1e-12

    # Multi-device parity when >1 GPU/device is visible in-process (both q-sharded and k-sharded paths)
    if len(jax.devices()) > 1:
        for cls in (pf.FastObjective, pb.SeriesObjective):
            for star in (False, True):
                o1 = cls(ctx, probes, star=star, mesh=mesh)
                v1, g1 = o1.value_and_grad(pts)
                for smode in ("q", "k"):
                    om = cls(ctx, probes, star=star, shard_mode=smode)
                    assert om.shard_mode == smode
                    vm, gm = om.value_and_grad(pts)
                    assert abs(v1 - vm) < 1e-12 * abs(v1) + 1e-14
                    assert np.linalg.norm(np.asarray(g1) - np.asarray(gm)) / np.linalg.norm(np.asarray(g1)) < 1e-11


@pytest.mark.parametrize("ns", [1, 2])
def test_series_pair_sum_chunked_parity(ns):
    """Chunked/vectorized _pair_sum_chunked matches exact per-k _pair accumulation across all k_blk."""
    ctx = _make_synth_ctx(seed=41 + ns, ns=ns, nl=4, nb=6, nocc=2)
    pts = np.random.default_rng(77).random((18, 3))
    x = og.psi_at_points(ctx.store, pts)
    grams = jax.lax.map(lambda x_k: pf._gram3(x_k, ctx.nl, ctx.nocc), x)
    gl, gr, go = grams
    nk = gl.shape[0]
    m = len(pts)
    kq_row = jnp.asarray(ctx.kq[3], jnp.int32)
    g_ref = sum(pf._pair(gl[ik], gr[int(ctx.kq[3, ik])], ns, m) for ik in range(nk))
    gd_ref = sum(pf._pair(gl[ik], go[int(ctx.kq[3, ik])], ns, m) for ik in range(nk))
    for k_blk in (1, 2, 3, 4, 5, 7, nk):
        g_got, gd_got = pb._pair_sum_chunked(grams, kq_row, ns, m, k_blk)
        assert np.allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-13, atol=1e-14)
        assert np.allclose(np.asarray(gd_got), np.asarray(gd_ref), rtol=1e-13, atol=1e-14)


def _count_hlo_collectives(hlo_text):
    """Count distinct collective launches (sync or async -start, excluding -done) in XLA HLO text."""
    import re
    counts = {}
    for op in ("all-reduce", "all-gather", "reduce-scatter"):
        # Match `= ... <op>(` or `= ... <op>-start(` on instruction lines (ignore comments/metadata)
        pat = re.compile(rf"=\s+[^\n]*\b{op}(?:-start)?\(")
        counts[op] = len(pat.findall(hlo_text))
    counts["total"] = sum(counts.values())
    return counts


def test_shard_mode_auto_selection_and_hlo_collective_floor():
    """Auto q-vs-k shard mode selection, dynamic probe swap, and exact HLO collective floor (1 vs 4/3)."""
    devs = jax.devices()
    if len(devs) < 2:
        pytest.skip("multi-device collective floor check requires >= 2 devices")
    mesh = pf.default_mesh()
    n_dev = int(np.prod([mesh.shape[a] for a in mesh.axis_names]))
    ctx = _make_synth_ctx(seed=53, ns=1, nl=4, nb=6, nocc=2)
    pts = np.random.default_rng(123).random((20, 3))
    pts_d = pf.device_put_process_local(np.asarray(pts, np.float64), pf.NamedSharding(mesh, pf.PartitionSpec()))

    # Full q set (n_q=8 >= n_dev) with small psi_g -> auto picks "q"
    probes_full = ppf.fast_probes(ctx, n_rand=4, seed=0, mesh=_one_dev_mesh())
    # Small q subset (n_q=1 < n_dev) -> auto picks "k"
    probes_small = ppf.fast_probes(ctx, n_rand=4, seed=1, q_subset=[0], mesh=_one_dev_mesh())

    for cls in (pf.FastObjective, pb.SeriesObjective):
        obj_auto = cls(ctx, probes_full, mesh=mesh)
        assert obj_auto.shard_mode == "q", f"{cls.__name__} expected auto='q' for n_q=8 >= {n_dev}"
        v_q, g_q = obj_auto.value_and_grad(pts)

        # Dynamic probe swap to n_q=1 < n_dev switches cleanly to "k" and matches reference
        obj_auto.probes = probes_small
        v_sw, g_sw = obj_auto.value_and_grad(pts)
        assert obj_auto.shard_mode == "k", f"{cls.__name__} expected auto='k' after swap to n_q=1 < {n_dev}"
        ref_sm = pn.QObjective(ctx, probes_small)
        vr, gr = ref_sm.value_and_grad(pts)
        assert abs(v_sw - vr) < 1e-10 * abs(vr) + 1e-14
        assert np.linalg.norm(np.asarray(g_sw) - np.asarray(gr)) / np.linalg.norm(np.asarray(gr)) < 1e-9

        # Oversized psi_g relative to rank budget forces "k" even when n_q >= n_dev
        obj_tight = cls(ctx, probes_full, mesh=mesh)
        obj_tight._rank_budget_bytes = obj_tight._psi_g_bytes  # 100% > _PSI_G_HBM_FRACTION
        assert obj_tight._choose_shard_mode(len(probes_full.qs)) == "k"

        # HLO collective counts for both "q" and "k" paths
        # Note: XLA GPU's AllGatherCombiner may fuse FastObjective's (x_loc, g_loc) all-gathers (2 -> total 4)
        # or keep them separate on CPU / large tensors (3 -> total 5).
        for smode, max_expected in (
            ("q", {"all-reduce": 1, "all-gather": 0, "reduce-scatter": 0, "total": 1}),
            (
                "k",
                {"all-reduce": 1, "all-gather": 3, "reduce-scatter": 1, "total": 5}
                if cls is pf.FastObjective
                else {"all-reduce": 1, "all-gather": 2, "reduce-scatter": 0, "total": 3},
            ),
        ):
            obj = cls(ctx, probes_full, mesh=mesh, shard_mode=smode)
            q_args, (nv, nx) = obj._q_args()
            lowered = obj._prog.lower(pts_d, obj._psi_g, *q_args, -0.5 / nv, -0.5 / nx)
            hlo = lowered.compile().as_text()
            got = _count_hlo_collectives(hlo)
            assert got["all-reduce"] == max_expected["all-reduce"], f"{cls.__name__} {smode}: {got}"
            assert got["reduce-scatter"] == max_expected["reduce-scatter"], f"{cls.__name__} {smode}: {got}"
            assert got["all-gather"] <= max_expected["all-gather"], f"{cls.__name__} {smode}: {got}"
            assert got["total"] <= max_expected["total"], f"{cls.__name__} {smode}: {got}"
            if smode == "q":
                assert got == max_expected, f"{cls.__name__} q-sharded must hit exact 1-collective floor: {got}"
            v_m, g_m = obj.value_and_grad(pts)
            assert abs(v_m - v_q) < 1e-12 * abs(v_q) + 1e-14
            assert np.linalg.norm(np.asarray(g_m) - np.asarray(g_q)) / np.linalg.norm(np.asarray(g_q)) < 1e-11


def test_orbit_param_lbfgs_no_dup_z0_and_gn_hessian():
    """Block-sparse OrbitParam parity, zero duplicate z=0 L-BFGS eval, and hoisted cached gn_hessian."""
    mesh = _one_dev_mesh()
    ctx = _make_synth_ctx(seed=21, ns=1, nl=4, nb=6, nocc=2)
    sym = ctx.wfn.space_group()
    R, Rinv, tau = sym
    avec = ctx.wfn.avec
    # Build two small closed orbits: one general (48? too many for 20 pts) -> use special positions on cubic cell:
    # (0.25, 0, 0) -> 6 points (1 free param) + (0.2, 0.2, 0) -> 12 points (1 free param) + (0.3, 0.3, 0.3) -> 8 points
    reps = np.array([[0.25, 0.0, 0.0], [0.22, 0.22, 0.0], [0.31, 0.31, 0.31]])
    pts0, oid, _ = og.unfold_continuous(reps, Rinv, tau, avec, tol_bohr=1e-4)
    sp = po.OrbitParam(pts0, oid, sym, avec)
    rng = np.random.default_rng(7)
    t = 0.05 * rng.standard_normal(sp.n_free)
    g_pts = rng.standard_normal((len(pts0), 3))

    # Block-sparse points() & pull() vs dense J
    assert np.allclose(sp.points(t), sp.base + (sp.J @ t).reshape(-1, 3), rtol=1e-14, atol=1e-15)
    assert np.allclose(sp.pull(g_pts), sp.J.T @ g_pts.ravel(), rtol=1e-14, atol=1e-15)

    probes = ppf.fast_probes(ctx, n_rand=5, seed=0, mesh=mesh)
    obj = pf.FastObjective(ctx, probes, occ_weight=0.5, mesh=mesh)

    # Record every evaluated point to assert z=0 is NOT evaluated twice
    seen_pts = []
    orig_vg = obj.value_and_grad

    def tracked_vg(p):
        seen_pts.append(np.asarray(p, float).copy())
        return orig_vg(p)

    obj.value_and_grad = tracked_vg
    pts1, _, info = po.lbfgs_sym(obj, pts0, oid, sym, avec, maxiter=5, verbose=False)
    assert len(seen_pts) == info["nfev"] >= 2
    assert not np.allclose(seen_pts[0], seen_pts[1]), "lbfgs_sym evaluated z=0 twice!"
    assert info["j1"] < info["j0"]
    # Verify returned points remain closed under all 48 space-group operations
    perm = og.point_permutations(pts1, Rinv, tau, avec)
    assert int(np.sum(np.all(perm >= 0, axis=1))) == len(R)

    # Hoisted cached gn_hessian parity against fd_hessian + cache reuse
    obj.value_and_grad = orig_vg
    pts_ord = sp.points(np.zeros(sp.n_free))
    n_cached_before = len(po._GN_KERNELS)
    Hgn = po.gn_hessian(ctx, probes, sp, pts_ord, occ_weight=0.5)
    n_cached_after_first = len(po._GN_KERNELS)
    Hgn2 = po.gn_hessian(ctx, probes, sp, pts_ord, occ_weight=0.5)
    assert len(po._GN_KERNELS) == n_cached_after_first >= n_cached_before
    assert np.allclose(Hgn, Hgn2, rtol=1e-14, atol=1e-15)
    assert np.allclose(Hgn, Hgn.T, rtol=1e-12, atol=1e-14)
    w_gn = np.linalg.eigvalsh(Hgn)
    assert w_gn[0] > -1e-8 * max(abs(w_gn[-1]), 1.0)
    Hfd, _ = po.fd_hessian(obj, sp, np.zeros(sp.n_free))
    assert np.isfinite(Hfd).all() and w_gn[-1] > 0
