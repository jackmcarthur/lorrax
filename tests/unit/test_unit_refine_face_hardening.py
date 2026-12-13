"""Targeted hardening tests for Coulomb refine_face / refine_sketch / refine_stage / kmeans_cli / runtime hooks.

Covers:
1. P0-3:
   - Per-strip ``jax.block_until_ready()`` on H2D/D2H strip transfers in ``refine_face.py`` and ``refine_sketch.py``;
   - Fixed-shape ``lax.dynamic_slice`` / ``dynamic_update_slice`` compiling once across multi-strip loops
     (including uneven tails) with bit-exact round-trip parity;
   - Exception-safe ``try / finally`` ``.delete()`` of transient GPU buffers in ``_evaluate_on_mesh_cholesky``.
2. Pure-TRS IBZ + odd ``--refine-sketch`` (e.g. 1, 3, 5):
   - Zero ``IndexError`` across all full-BZ k-points for both replicated and row-sharded ``ShardedCarriedBands``,
     fresh read and ``keep_face_bands`` handoff, scalar (``ns=1``) and spinor (``ns=2``), with exact parity.
3. ROCm / Frontier support:
   - Platform-aware ``ranks_per_node`` fallback (8 GCDs/node on ROCm, 4 on CUDA, scheduler env override);
   - Capability-based 2D distributed Cholesky detection (ROCm ``native2d``, ELPA/ScaLAPACK, CUDA ``cusolvermp``)
     plus truthful ROCm ``cholesky_workspace_bytes`` and ``route_text`` without breaking CUDA or LU overrides.
4. ``kmeans_cli.py`` MDS-storm fix:
   - Passes prepared mesh into ``WfnLoader(wfn_path, mesh=init_mesh)`` at ``P > 1`` so rank-0 header broadcast
     avoids an all-rank serial ``h5py`` storm, while preserving ``P == 1`` latency-floor ``adopt_mesh``.
5. Stage-cache hook registration:
   - ``clear_refine_face_caches`` registered in ``runtime._STAGE_CACHE_HOOK_SPECS`` and invoked cleanly by
     ``runtime.release_stage_caches()``, deleting device buffers and emptying ``_STATE/_PROGRAMS/_PROVIDERS/_CARD``.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def test_p03_stage_L_fixed_shape_single_compile_and_block_until_ready(monkeypatch):
    """P0-3: _stage_L_to_host & _stage_L_from_host drain every strip via block_until_ready and compile ONCE."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid import refine_face as rf
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh((2, 2))
    rf.clear_refine_face_caches()
    rng = np.random.default_rng(101)
    n_pad = 20  # local shard shape = (1, 10, 10); m1 = 10, m2 = 10
    arr_h = rng.standard_normal((1, n_pad, n_pad)) + 1j * rng.standard_normal((1, n_pad, n_pad))
    face = NamedSharding(mesh, P(None, "x", "y"))
    L_dev = jax.device_put(arr_h, face)

    # Force 4 strips per shard with an uneven tail: m1 = 10, r_step = 3 -> strips [0:3], [3:6], [6:9], [9:10]
    m2 = n_pad // 2
    monkeypatch.setattr(rf, "_HOST_STAGE_BYTES", 3 * m2 * 16)

    ready_calls = {"n": 0}
    real_bur = jax.block_until_ready

    def _spy_bur(x):
        ready_calls["n"] += 1
        return real_bur(x)

    monkeypatch.setattr(jax, "block_until_ready", _spy_bur)

    try:
        host_shards, is_csmp = rf._stage_L_to_host(L_dev, mesh)
        assert not is_csmp
        # 4 shards * 4 strips = 16 block_until_ready calls
        assert ready_calls["n"] >= 16, f"Expected >= 16 strip syncs on D2H, got {ready_calls['n']}"
        # Every device shard must have compiled _l_shard_slice_dev AT MOST ONCE (1 fixed shape, no tail recompile!)
        slice_progs = [v for k, v in rf._PROGRAMS.items() if isinstance(k, tuple) and k[0] == "l_shard_slice_dev"]
        assert len(slice_progs) == len(host_shards)
        for fn in slice_progs:
            assert fn._cache_size() == 1, f"Expected 1 compile for fixed-shape slice, got {fn._cache_size()}"

        ready_calls["n"] = 0
        L_back = rf._stage_L_from_host(host_shards, is_csmp, mesh=mesh, n_pad=n_pad)
        assert ready_calls["n"] >= 16, f"Expected >= 16 strip syncs on H2D, got {ready_calls['n']}"
        upd_progs = [v for k, v in rf._PROGRAMS.items() if isinstance(k, tuple) and k[0] == "l_shard_upd_dev"]
        assert len(upd_progs) == len(host_shards)
        for fn in upd_progs:
            assert fn._cache_size() == 1, f"Expected 1 compile for fixed-shape update, got {fn._cache_size()}"

        # Bit-exact round trip
        np.testing.assert_array_equal(np.asarray(L_back), arr_h)
        L_back.delete()
    finally:
        L_dev.delete()
        rf.clear_refine_face_caches()


def test_p03_strip_sync_in_refine_face_and_refine_sketch_loaders(monkeypatch):
    """P0-3: multi-strip H2D/D2H loops in refine_face & refine_sketch call block_until_ready per strip."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid import refine_face as rf
    from centroid import refine_sketch as rs
    from centroid.refine_objective import RefineProblem
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh((2, 2))
    rf.clear_refine_face_caches()
    rs.release_sketch_caches()

    rng = np.random.default_rng(202)
    nk, nb, ns, ng = 4, 10, 1, 8
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    miller = np.zeros((nk, ng, 3), dtype=np.int32)
    for g in range(ng):
        miller[:, g, 0] = g - 3
    live = np.ones((nk, ng), dtype=bool)
    kpts = np.zeros((nk, 3), dtype=np.float64)

    ready_calls = {"n": 0}
    real_bur = jax.block_until_ready

    def _spy_bur(x):
        ready_calls["n"] += 1
        return real_bur(x)

    monkeypatch.setattr(jax, "block_until_ready", _spy_bur)

    # 1. refine_face._orbital_source & _exact_values & _put_q_array_chunked multi-strip H2D
    monkeypatch.setattr(rf, "_HOST_STAGE_BYTES", 3 * ns * ng * 16)  # 3 bands per strip -> 4 strips for nb=10
    def _reader(k):
        return psi[int(k)]
    _reader.psi_shape = (nb, ns, ng)
    prob = RefineProblem(
        read_psi_G=_reader, miller=miller, live=live, kpts=kpts,
        kq=np.zeros((1, nk), dtype=np.int32),
        couplings=np.zeros((1, 1, nk, 1, 1), dtype=np.complex128),
        q_weight=np.ones(1), left=(0, 1), right=(0, 1), n_occ=1, ridge_rel=1e-5,
    )
    try:
        src = rf._orbital_source(prob, mesh, "direct")
        assert ready_calls["n"] >= nk * 4
        np.testing.assert_array_equal(np.asarray(src["psi"])[:nk], psi)

        # _put_q_array_chunked
        ready_calls["n"] = 0
        big_q = rng.standard_normal((6, nb, ns, ng)) + 1j * rng.standard_normal((6, nb, ns, ng))
        rep = NamedSharding(mesh, P())
        q_dev = rf._put_q_array_chunked(big_q, rep)
        assert ready_calls["n"] >= 6
        np.testing.assert_array_equal(np.asarray(q_dev), big_q)
        q_dev.delete()

        # 2. refine_sketch: ShardedCarriedBands multi-strip D2H (ChunkMixer.end) & H2D
        #    (to_k_sharded_device, to_replicated_device, to_ng_sharded_device) with uneven tail!
        sh_b = NamedSharding(mesh, P(None, ("x", "y"), None, None))
        # Use nb20=20 -> rows_per_dev=5; with _HOST_STAGE_BYTES = 2 * ns * ng * 16 -> 3 strips/shard (uneven tail 5%2=1)
        # and 10 strips/k in to_*_device!
        nb20 = 20
        psi20 = rng.standard_normal((nk, nb20, ns, ng)) + 1j * rng.standard_normal((nk, nb20, ns, ng))
        m_id = np.eye(nb20, dtype=np.complex128)
        monkeypatch.setattr(rs, "_HOST_STAGE_BYTES", 2 * ns * ng * 16)
        ready_calls["n"] = 0
        mixer = rs.ChunkMixer(m_id, 0, nk, ns, ng, mesh, strict=True, sharded=True)
        for k in range(nk):
            mixer.begin([k])
            mixer.add(0, nb20, jax.device_put(np.ascontiguousarray(psi20[k:k + 1]), sh_b))
            mixer.end()
        carried = mixer.result()
        # 4 k * 4 shards * 3 strips = 48 D2H strip syncs, and 1 mesh-wide compile for fixed-shape g_to_row_slab!
        assert ready_calls["n"] >= nk * 4 * 3
        slab_progs = [v[4] for k, v in rs._PROGRAMS.items() if isinstance(k, tuple) and k[0] == "mix_sharded_g"]
        assert len(slab_progs) == 1
        assert slab_progs[0]._cache_size() == 1, (
            f"Expected 1 compile for ChunkMixer.end fixed-shape g_to_row_slab, got {slab_progs[0]._cache_size()}"
        )

        ready_calls["n"] = 0
        k_dev = carried.to_k_sharded_device(
            list(range(nk)), [False] * nk, list(range(nk)), list(range(nk)),
            miller, live, kpts, 0, nb20, mesh,
        )
        assert ready_calls["n"] >= nk * 10
        np.testing.assert_allclose(np.asarray(k_dev)[:nk], psi20, atol=1e-13)
        k_dev.delete()

        ready_calls["n"] = 0
        r_dev = carried.to_replicated_device(
            list(range(nk)), [False] * nk, list(range(nk)), list(range(nk)),
            miller, live, kpts, 0, nb20, mesh,
        )
        assert ready_calls["n"] >= nk * 10
        np.testing.assert_allclose(np.asarray(r_dev), psi20, atol=1e-13)
        r_dev.delete()

        ready_calls["n"] = 0
        g_dev = carried.to_ng_sharded_device(list(range(nk)), 0, nb20, mesh)
        assert ready_calls["n"] >= nk * 10
        np.testing.assert_allclose(np.asarray(g_dev)[..., :ng], psi20, atol=1e-13)
        g_dev.delete()
    finally:
        rf.clear_refine_face_caches()
        rs.release_sketch_caches()


def test_p03_evaluate_on_mesh_cholesky_deletes_buffers_on_exception(monkeypatch):
    """P0-3: _evaluate_on_mesh_cholesky deletes ALL transient GPU buffers in try/finally on exception."""
    import jax
    import distrib_la
    from centroid import refine_face as rf
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh((2, 2))
    probe_miller, xi = t.complete_probes()
    prob = t._problem(t.brute_couplings(xi, probe_miller))
    rows = t._general_rows()

    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
    rf.clear_refine_face_caches()

    # Capture transient buffers returned by cholesky_factor & cholesky_solve before an exception fires
    tracked_L: list = []
    tracked_solve: list = []
    real_chol = distrib_la.cholesky_factor
    real_solve = distrib_la.cholesky_solve

    def _boom_on_second_solve(L, B, *, mesh, backend="auto"):
        out = real_solve(L, B, mesh=mesh, backend=backend)
        tracked_solve.append(out)
        if len(tracked_solve) == 2:  # fail during adjoint z solve (q=0, grad=True)
            raise RuntimeError("synthetic mid-solve GPU error")
        return out

    def _track_chol(A, *, mesh, backend="auto", transposed=False):
        L, bk = real_chol(A, mesh=mesh, backend=backend, transposed=transposed)
        tracked_L.append(L)
        return L, bk

    monkeypatch.setattr(distrib_la, "cholesky_factor", _track_chol)
    monkeypatch.setattr(distrib_la, "cholesky_solve", _boom_on_second_solve)

    try:
        with pytest.raises(RuntimeError, match="synthetic mid-solve GPU error"):
            rf.value_and_grad_face(prob, rows, t.FINE, mesh=mesh, orbitals="direct", route="mesh")
        assert len(tracked_L) == 1
        assert all(isinstance(x, jax.Array) and x.is_deleted() for x in tracked_L)
        assert tracked_solve[0].is_deleted()

        # Also test grad=False (a_sharded_list cleanup when q=1 fails after q=0 appended to a_sharded_list!)
        tracked_L.clear()
        tracked_solve.clear()
        real_after_a_tracked: list = []

        def _fail_q1_chol(A, *, mesh, backend="auto", transposed=False):
            if len(tracked_L) == 1:
                raise RuntimeError("synthetic q=1 failure")
            L, bk = real_chol(A, mesh=mesh, backend=backend, transposed=transposed)
            tracked_L.append(L)
            return L, bk

        monkeypatch.setattr(distrib_la, "cholesky_factor", _fail_q1_chol)
        monkeypatch.setattr(distrib_la, "cholesky_solve", real_solve)

        # Spy on _evaluate_on_mesh_cholesky's from_face output for q=0 via _point_face_bridge
        orig_bridge = rf._point_face_bridge

        def _spy_bridge(*args, **kwargs):
            to_f, from_f = orig_bridge(*args, **kwargs)
            def _wrapped_from(arr):
                res = from_f(arr)
                real_after_a_tracked.append(res)
                return res
            return to_f, _wrapped_from

        monkeypatch.setattr(rf, "_point_face_bridge", _spy_bridge)
        with pytest.raises(RuntimeError, match="synthetic q=1 failure"):
            rf.exchange_sums_face(prob, prob, rows, t.FINE, mesh=mesh, orbitals="direct", route="mesh")
        assert len(tracked_L) == 1 and tracked_L[0].is_deleted()
        # q=0's a_loc appended to a_sharded_list must also have been deleted on exception!
        assert len(real_after_a_tracked) == 1 and real_after_a_tracked[0].is_deleted()
    finally:
        rf.clear_refine_face_caches()


def _make_pure_trs_ibz_fixtures(ns: int, seed: int = 303):
    """Build matched (5-row pure-TRS IBZ WFN, 9-row full-BZ WFN) on a 3x3x1 grid with exact T(-k) = +k."""
    import jax
    from jax.sharding import NamedSharding
    from common.gvec_fft_box import build_sphere_box_index
    from centroid.refine_sketch import apply_trs_G
    from centroid.refine_stage import _trs_k_map

    kgrid = (3, 3, 1)
    fft_grid = (8, 8, 6)
    kpts = np.array([[i / 3.0, j / 3.0, 0.0] for i in range(3) for j in range(3)], dtype=np.float64)
    nk = len(kpts)
    sym_probe = SimpleNamespace(trs_allowed=True)
    parents, k_to_pos, k_is_conj, trim_mask, k_minus = _trs_k_map(kpts, sym_probe)
    nk_ibz = len(parents)
    assert nk == 9 and nk_ibz == 5

    g_cand = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-1, 2)], dtype=np.int32)
    ecut2 = 2.1
    g_per_k = [g_cand[np.sum((g_cand + kpts[k][None, :]) ** 2, axis=1) <= ecut2] for k in range(nk)]
    ng = max(len(g) for g in g_per_k)
    miller = np.zeros((nk, ng, 3), dtype=np.int32)
    live = np.zeros((nk, ng), dtype=bool)
    for k, gk in enumerate(g_per_k):
        miller[k, :len(gk)] = gk
        live[k, :len(gk)] = True
    cells_full = build_sphere_box_index(g_per_k, fft_grid, ng)

    rng = np.random.default_rng(seed)
    nb = 12
    psi_full = np.zeros((nk, nb, ns, ng), dtype=np.complex128)
    for s_idx, kf in enumerate(parents):
        psi_full[kf] = (rng.standard_normal((nb, ns, ng)) + 1j * rng.standard_normal((nb, ns, ng))) * live[kf][None, None, :]
    for kf in range(nk):
        if k_is_conj[kf]:
            kp = int(parents[int(k_to_pos[kf])])
            psi_full[kf] = apply_trs_G(
                psi_full[kp], miller[kp], live[kp], kpts[kp],
                miller[kf], live[kf], kpts[kf],
            )
    psi_ibz = psi_full[parents]
    cells_ibz = cells_full[parents]
    kpts_ibz = kpts[parents]

    sym_ibz = SimpleNamespace(
        trs_allowed=True,
        irr_idx_k=k_to_pos.astype(np.int64),
        sym_idx_k=np.zeros(nk, dtype=np.int64),
        nk_tot=nk,
        nk_red=nk_ibz,
    )
    sym_full = SimpleNamespace(
        trs_allowed=True,
        irr_idx_k=np.arange(nk, dtype=np.int64),
        sym_idx_k=np.zeros(nk, dtype=np.int64),
        nk_tot=nk,
        nk_red=nk,
    )

    class _FakeWfn:
        def __init__(self, psi_arr, k_arr, cells_arr, sym_obj, mesh):
            self._psi = psi_arr
            self._k = k_arr
            self._cells = cells_arr
            self._sym = sym_obj
            self._mesh = mesh
            self.nkpts = int(len(k_arr))
            self.nspinor = int(ns)
            self.ngkmax = int(ng)
            self.fft_grid = fft_grid
            self.kgrid = np.asarray(kgrid, dtype=np.int32)
            self.energies = np.broadcast_to(np.linspace(-2.0, 2.0, nb)[None, None, :], (1, self.nkpts, nb)).copy()
            self.occs = np.zeros((1, self.nkpts, nb), dtype=np.float64)
            self.occs[:, :, :4] = 1.0

        def symmetry(self):
            return self._sym

        def kvecs(self, k="full_bz"):
            if k == "full_bz":
                return kpts.copy()
            rows = tuple(int(r) for r in getattr(k, "rows", k))
            return self._k[list(rows)].copy()

        def box_index(self, k="full_bz"):
            if k == "full_bz":
                return cells_full.copy()
            rows = tuple(int(r) for r in getattr(k, "rows", k))
            return self._cells[list(rows)].copy()

        def load(self, *, bands, k, sharding=None, **kwargs):
            lo, hi = int(bands[0]), int(bands[1])
            rows = tuple(int(r) for r in getattr(k, "rows", k))
            sub = np.ascontiguousarray(self._psi[list(rows), lo:hi], dtype=np.complex128)
            n_dev = int(self._mesh.devices.size)
            pad = (-sub.shape[1]) % n_dev
            if pad:
                sub = np.pad(sub, ((0, 0), (0, pad), (0, 0), (0, 0)))
            if sharding is None:
                return sub
            return jax.device_put(sub, NamedSharding(self._mesh, sharding))

    return dict(
        kpts=kpts, cells_full=cells_full, miller=miller, live=live, kgrid=kgrid,
        psi_full=psi_full, psi_ibz=psi_ibz, kpts_ibz=kpts_ibz, cells_ibz=cells_ibz,
        sym_ibz=sym_ibz, sym_full=sym_full, FakeWfn=_FakeWfn,
    )


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("sketch_spec", ["1,1,1", "3,3,3", "3,3,5", "5,3,5"])
@pytest.mark.parametrize("force_sharded", [False, True])
def test_pure_trs_ibz_odd_refine_sketch_no_index_error_and_parity(monkeypatch, ns, sketch_spec, force_sharded):
    """Pure-TRS IBZ WFN with odd --refine-sketch unfolds cleanly with zero IndexError and exact full-BZ parity."""
    from centroid import refine_face as rf
    from centroid import refine_sketch as rs
    from centroid import refine_stage as rstage
    from centroid.refine_objective import RefineProblem
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh((2, 2))
    fx = _make_pure_trs_ibz_fixtures(ns=ns, seed=310 + ns)
    wfn_ibz = fx["FakeWfn"](fx["psi_ibz"], fx["kpts_ibz"], fx["cells_ibz"], fx["sym_ibz"], mesh)
    wfn_full = fx["FakeWfn"](fx["psi_full"], fx["kpts"], fx["cells_full"], fx["sym_full"], mesh)

    if force_sharded:
        monkeypatch.setattr(rs, "KEEP_HOST_BYTES", 1)

    args = SimpleNamespace(refine_sketch=sketch_spec, seed=19, refine_step="face")
    common = dict(
        hull=(0, 12), left_rel=(0, 6), right_rel=(0, 12), n_occ_rel=4,
        kvecs_full=fx["kpts"], cells=fx["cells_full"], n_points=12,
        miller=fx["miller"], live=fx["live"],
    )

    fb_ibz = rstage.face_bands(args, wfn_ibz, fx["sym_ibz"], mesh, **common)
    fb_full = rstage.face_bands(args, wfn_full, fx["sym_full"], mesh, **common)

    # Odd sketch disables TRS q-reduction (TRIM pairing needs even blocks) while keeping all 9 k readable!
    assert fb_ibz.use_trs is False
    assert fb_full.use_trs is False
    if force_sharded:
        assert isinstance(fb_ibz.carried, rs.ShardedCarriedBands)

    # Every full-BZ k in 0..8 must read with ZERO IndexError and match full-BZ to machine precision!
    for k in range(9):
        np.testing.assert_allclose(fb_ibz.read_sketch(k), fb_full.read_sketch(k), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(fb_ibz.read_exact(k), fb_full.read_exact(k), atol=1e-12, rtol=1e-12)

    # Also verify keep_face_bands -> face_bands(kept=...) path on pure-TRS IBZ with odd sketch!
    if not force_sharded and sketch_spec == "3,3,5":
        kept = rstage.keep_face_bands(args, wfn_ibz, fx["sym_ibz"], mesh, windows=((0, 6), (0, 12)), deck=None)
        assert kept is not None and kept.trs_ibz is not None
        for s in range(wfn_ibz.nkpts):
            kept.mixer.begin([s])
            kept.mixer.add(0, 12, wfn_ibz.load(bands=(0, 12), k=[s], sharding=None))
            kept.mixer.end()
        fb_kept = rstage.face_bands(args, wfn_ibz, fx["sym_ibz"], mesh, kept=kept, **common)
        assert fb_kept.use_trs is False
        for k in range(9):
            np.testing.assert_allclose(fb_kept.read_sketch(k), fb_full.read_sketch(k), atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(fb_kept.read_exact(k), fb_full.read_exact(k), atol=1e-12, rtol=1e-12)

    # End-to-end value_and_grad_face parity on one representative odd sketch
    if sketch_spec == "3,3,5" and not force_sharded:
        kq_all, _ = rstage._pair_q_table(fx["kpts"], fx["kgrid"], np.zeros(3))
        rng = np.random.default_rng(77 + ns)
        nl = fb_ibz.left[1] - fb_ibz.left[0]
        nr = fb_ibz.right[1] - fb_ibz.right[0]
        couplings = rng.standard_normal((9, 2, 9, nl, nr)) + 1j * rng.standard_normal((9, 2, 9, nl, nr))
        rows = np.unique(rng.integers(0, 12, size=(12, 3), dtype=np.int64), axis=0)
        lattice = (12, 12, 12)
        p_ibz = RefineProblem(
            read_psi_G=fb_ibz.read_sketch, miller=fx["miller"], live=fx["live"], kpts=fx["kpts"],
            kq=kq_all, couplings=couplings, q_weight=np.ones(9),
            left=fb_ibz.left, right=fb_ibz.right, n_occ=fb_ibz.n_occ, ridge_rel=1e-5,
        )
        p_full = p_ibz._replace(read_psi_G=fb_full.read_sketch)
        rf.clear_refine_face_caches()
        try:
            res_ibz = rf.value_and_grad_face(p_ibz, rows, lattice, mesh=mesh, orbitals="direct", route="owners")
            res_full = rf.value_and_grad_face(p_full, rows, lattice, mesh=mesh, orbitals="direct", route="owners")
            np.testing.assert_allclose([res_ibz.value, res_ibz.j_v, res_ibz.j_x],
                                       [res_full.value, res_full.j_v, res_full.j_x], rtol=1e-11)
            np.testing.assert_allclose(res_ibz.grad, res_full.grad, rtol=1e-10, atol=1e-12)
        finally:
            rf.clear_refine_face_caches()


def test_rocm_ranks_per_node_and_2d_cholesky_capability(monkeypatch):
    """ROCm / Frontier: 8-GCD ranks_per_node fallback, 2D Cholesky capability detection, and workspace pricing."""
    import jax
    import distrib_la
    import common.collectives as collectives
    from centroid import refine_face as rf
    from tests.unit import test_unit_centroid_refine as t

    mesh = t._mesh((2, 2))
    rf.clear_refine_face_caches()

    # Clear all scheduler ranks/node env vars to exercise the platform-aware fallback
    for var in (
        "SLURM_NTASKS_PER_NODE", "SLURM_TASKS_PER_NODE",
        "PALS_LOCAL_SIZE", "PMI_LOCAL_SIZE",
        "OMPI_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Platform-aware _default_ranks_per_node & _host_ram_per_rank_bytes
    monkeypatch.setattr(jax, "process_count", lambda: 16)
    monkeypatch.setattr(jax, "local_device_count", lambda: 1)  # 1 rank per GCD (ROCR_VISIBLE_DEVICES)
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "ROCM")
    assert rf._default_ranks_per_node(mesh) == 8

    # When local_device_count raises on ROCm, still falls back cleanly to 8
    monkeypatch.setattr(jax, "local_device_count", lambda: (_ for _ in ()).throw(RuntimeError("no local count")))
    assert rf._default_ranks_per_node(mesh) == 8

    # On CUDA with 1-rank-per-GPU masking, defaults to 4
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "CUDA")
    monkeypatch.setattr(jax, "local_device_count", lambda: 1)
    assert rf._default_ranks_per_node(mesh) == 4

    # Host RAM division: ROCm (8 GCDs/node) gets half the per-rank host RAM of CUDA (4 GPUs/node)
    monkeypatch.setattr(rf, "_cgroup_avail_bytes", lambda: 64.0e9)
    monkeypatch.setattr(collectives, "all_gather_processes", lambda arr, **kw: np.asarray(arr)[None])
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "ROCM")
    ram_rocm = rf._host_ram_per_rank_bytes(mesh)
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "CUDA")
    ram_cuda = rf._host_ram_per_rank_bytes(mesh)
    np.testing.assert_allclose(ram_rocm * 2.0, ram_cuda, rtol=1e-12)

    # Scheduler env var (e.g. PALS_LOCAL_SIZE=8 on Frontier) overrides fallback
    monkeypatch.setenv("PALS_LOCAL_SIZE", "8")
    ram_pals = rf._host_ram_per_rank_bytes(mesh)
    np.testing.assert_allclose(ram_pals, ram_rocm, rtol=1e-12)
    monkeypatch.delenv("PALS_LOCAL_SIZE", raising=False)

    # Restore jax.process_count / local_device_count for live mesh evaluation below
    monkeypatch.undo()
    rf.clear_refine_face_caches()

    # 2. Capability-based 2D Cholesky detection under default MESH_SOLVER="distributed", FACE_MESH_SOLVER="auto"
    assert rf.MESH_SOLVER == "distributed"
    assert rf.FACE_MESH_SOLVER == "auto"

    # Simulate Frontier ROCm (mesh_platform -> "ROCM", solve_lu distributed -> "native2d")
    import distrib_la._cholesky_face as cf
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "ROCM")
    monkeypatch.setattr(cf, "mesh_platform", lambda m: "ROCM")
    monkeypatch.setattr(rf, "mesh_provider", lambda m, n: ("native2d", None))

    assert rf._resolve_mesh_cholesky_backend(mesh, "native2d") == "native2d"
    assert rf._use_mesh_cholesky(mesh, "native2d") is True
    # ELPA / ScaLAPACK providers on square meshes also enable 2D distributed Cholesky via distrib_la capability
    assert rf._use_mesh_cholesky(mesh, "elpa") is True
    assert rf._use_mesh_cholesky(mesh, "scalapack") is True

    # Truthful ROCm native2d Cholesky workspace (2 * tile, NOT 0.0)
    n_test = 1024
    expected_tile = 16.0 * (n_test // 2) * (n_test // 2)
    assert rf.mesh_workspace_bytes(mesh, n_test) == pytest.approx(2.0 * expected_tile)

    # route_text reports native2d Cholesky and omits cuSOLVERMp's relabel mb=
    rtxt = rf.route_text(20, 8, mesh, "mesh", 80e9)
    assert "1-q distributed Cholesky + 2x potrs (distrib_la native2d" in rtxt
    assert "mb=" not in rtxt

    # Explicit overrides still honored: FACE_MESH_SOLVER="lu" and MESH_SOLVER="native2d" disable Cholesky
    monkeypatch.setattr(rf, "FACE_MESH_SOLVER", "lu")
    assert rf._use_mesh_cholesky(mesh, "native2d") is False
    monkeypatch.setattr(rf, "FACE_MESH_SOLVER", "auto")
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d")
    assert rf._use_mesh_cholesky(mesh, "native2d") is False
    monkeypatch.setattr(rf, "MESH_SOLVER", "distributed")

    # End-to-end live 1-q Cholesky execution under ROCm simulated default MESH_SOLVER="distributed"
    probe_miller, xi = t.complete_probes()
    prob = t._problem(t.brute_couplings(xi, probe_miller))
    rows = t._general_rows()
    try:
        own = rf.value_and_grad_face(prob, rows, t.FINE, mesh=mesh, orbitals="direct", route="owners")
        rf.clear_refine_face_caches()
        got = rf.value_and_grad_face(prob, rows, t.FINE, mesh=mesh, orbitals="direct", route="mesh")
        assert rf._STATE["last_mesh"]["algo"] == "cholesky"
        assert rf._STATE["last_mesh"]["provider"] == "native2d"
        np.testing.assert_allclose([got.value, got.j_v, got.j_x], [own.value, own.j_v, own.j_x], rtol=1e-11)
        np.testing.assert_allclose(got.grad, own.grad, rtol=1e-10, atol=1e-12)
    finally:
        rf.clear_refine_face_caches()

    # 3. CUDA cuSOLVERMp path stays intact when CUDA potrf+potrs resolve to "cusolvermp"
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "CUDA")
    monkeypatch.setattr(cf, "mesh_platform", lambda m: "CUDA")
    monkeypatch.setattr(distrib_la, "resolve_cholesky_face_backend", lambda m, req="auto": "cusolvermp")
    monkeypatch.setattr(cf, "resolve_cholesky_face_backend", lambda m, req="auto": "cusolvermp")
    assert rf._resolve_mesh_cholesky_backend(mesh, "cusolvermp") == "cusolvermp"
    assert rf._use_mesh_cholesky(mesh, "cusolvermp") is True
    assert rf.mesh_workspace_bytes(mesh, 1024, cholesky=True) >= float(512 << 20)


def test_kmeans_cli_passes_mesh_to_wfn_loader_at_multi_rank(monkeypatch):
    """kmeans_cli.select_points passes RUNTIME.mesh / resolved 2-D mesh to WfnLoader at P > 1 (avoids MDS storm)."""
    from centroid import kmeans_cli as kcli

    kcli._load_deps()
    sentinel_rt_mesh = object()
    sentinel_res_mesh = object()
    calls: list[dict] = []

    class _StopAfterInit(RuntimeError):
        pass

    class _SpyWfnLoader:
        def __init__(self, path, *, mesh=None, **kwargs):
            calls.append(dict(path=path, mesh=mesh, kwargs=kwargs))
            raise _StopAfterInit("stop after WfnLoader init")

    monkeypatch.setattr(kcli, "WfnLoader", _SpyWfnLoader)
    monkeypatch.setattr(kcli.dist, "resolve_mesh", lambda axis_names=None: sentinel_res_mesh)

    args = SimpleNamespace(plot=False, refine="none")

    # Multi-rank (P = 4) with RUNTIME initialized (normal CLI path): WfnLoader receives RUNTIME.mesh
    monkeypatch.setattr(kcli, "RUNTIME", SimpleNamespace(mesh=sentinel_rt_mesh))
    monkeypatch.setattr(kcli.dist, "process_count", lambda: 4)
    with pytest.raises(_StopAfterInit):
        kcli.select_points(args, "/tmp/fake_WFN.h5")
    assert len(calls) == 1
    assert calls[0]["mesh"] is sentinel_rt_mesh

    # Multi-rank (P = 4) library call with RUNTIME=None: falls back cleanly to dist.resolve_mesh
    calls.clear()
    monkeypatch.setattr(kcli, "RUNTIME", None)
    with pytest.raises(_StopAfterInit):
        kcli.select_points(args, "/tmp/fake_WFN.h5")
    assert len(calls) == 1
    assert calls[0]["mesh"] is sentinel_res_mesh

    # Single-rank (P = 1): mesh=None so build_mesh latency floor can pick single_device_mesh before adopt_mesh
    calls.clear()
    monkeypatch.setattr(kcli.dist, "process_count", lambda: 1)
    with pytest.raises(_StopAfterInit):
        kcli.select_points(args, "/tmp/fake_WFN.h5")
    assert len(calls) == 1
    assert calls[0]["mesh"] is None


def test_clear_refine_face_caches_wired_into_runtime_release_stage_caches():
    """clear_refine_face_caches is registered in runtime._STAGE_CACHE_HOOK_SPECS and clears all caches & buffers."""
    import jax.numpy as jnp
    import runtime
    from centroid import refine_face as rf
    from tests.unit import test_unit_centroid_refine as t

    assert ("centroid.refine_face", "clear_refine_face_caches") in runtime._STAGE_CACHE_HOOK_SPECS

    mesh = t._mesh((2, 2))
    rf.clear_refine_face_caches()

    # Populate _STATE (with device arrays + caller-owned couplings), _PROGRAMS, _PROVIDERS, _CARD
    owned_arr = jnp.ones((4, 4), dtype=jnp.complex128)
    pcg_arr = jnp.ones((4, 2), dtype=jnp.complex128)
    caller_couplings = jnp.ones((1, 2, 2), dtype=jnp.complex128)
    rf._STATE["sources"] = {("k",): dict(psi=owned_arr)}
    rf._STATE["pcg_cache"] = dict(a_prev={(1, 0): pcg_arr}, z_prev={}, L_host={0: "x"}, u_ref={}, coup_refs={1: caller_couplings})
    rf._STATE["q_tables"] = {("q",): (caller_couplings, 4, dict(kq=jnp.zeros((1, 2), dtype=jnp.int32)))}
    rf._PROGRAMS[("dummy",)] = lambda x: x
    rf._PROVIDERS[("dummy",)] = ("native2d", None)
    rf._CARD[mesh] = 80e9

    invoked = runtime.release_stage_caches()
    assert "centroid.refine_face.clear_refine_face_caches" in invoked
    assert rf._STATE == {}
    assert rf._PROGRAMS == {}
    assert rf._PROVIDERS == {}
    assert rf._CARD == {}
    assert owned_arr.is_deleted()
    assert pcg_arr.is_deleted()
    # Caller-owned couplings array must NEVER be deleted by refine_face cache teardown
    assert not caller_couplings.is_deleted()
    caller_couplings.delete()


def test_reduction_guard_raise_refine_sketch_refine_face_and_potrs(monkeypatch):
    """Audit #2: refine_sketch, refine_face._gram_subtiled_program, and _native2d._potrs_kernel
    pass under LORRAX_REDUCTION_GUARD=raise with n > 2 ranks."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from lxkit import collectives as lx_coll
    from centroid import refine_face as rf
    from centroid import refine_sketch as rs
    from distrib_la import _native2d as n2d
    from tests.unit import test_unit_centroid_refine as t

    prev_mode = lx_coll._GUARD["mode"]
    lx_coll.install_reduction_guard("raise")
    mesh22 = t._mesh((2, 2))
    devs = np.asarray(jax.devices())[:4]
    rng = np.random.default_rng(202612)

    try:
        # 1. P0: refine_sketch._mix_sharded_programs over P=4 (('x','y') axis size 4 > 2)
        rs.release_sketch_caches()
        nk, nb, ns, ng = 2, 8, 1, 6
        psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
        mix = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
        sh_b = NamedSharding(mesh22, P(None, ("x", "y"), None, None))
        mixer = rs.ChunkMixer(mix, 0, nk, ns, ng, mesh22, strict=True, sharded=True)
        for k in range(nk):
            mixer.begin([k])
            mixer.add(0, nb, jax.device_put(np.ascontiguousarray(psi[k:k + 1]), sh_b))
            mixer.end()
        carried = mixer.result()
        got_mix = np.asarray(carried.to_ng_sharded_device(list(range(nk)), 0, nb, mesh22))[..., :ng]
        ref_mix = np.einsum("sb,kbr->ksr", mix, psi.reshape(nk, nb, ns * ng)).reshape(nk, nb, ns, ng)
        np.testing.assert_allclose(got_mix, ref_mix, rtol=1e-12, atol=1e-12)

        # 2. P1: _native2d._potrs_kernel with axis_size > 2 along BOTH 'x' (4x1) and 'y' (1x4)
        for shape in ((4, 1), (1, 4), (2, 2)):
            m_rect = Mesh(devs.reshape(shape), ("x", "y"))
            n2d._KERNEL_CACHE.clear()
            q, n, nrhs = 2, 12, 8
            A = rng.standard_normal((q, n, n)) + 1j * rng.standard_normal((q, n, n))
            H = np.matmul(A, np.conj(np.swapaxes(A, -1, -2))) + n * np.eye(n)[None]
            L = np.linalg.cholesky(H)
            B = rng.standard_normal((q, n, nrhs)) + 1j * rng.standard_normal((q, n, nrhs))
            face = NamedSharding(m_rect, P(None, "x", "y"))
            X_got = np.asarray(n2d.batched_distributed_potrs(
                jax.device_put(L, face), jax.device_put(B, face), mesh=m_rect, block_size=4,
            ))
            X_ref = np.linalg.solve(H, B)
            np.testing.assert_allclose(X_got, X_ref, rtol=1e-11, atol=1e-11)

        # 3. P1: refine_face._gram_subtiled_program line 1209 diagonal psum marked exact-reduce
        # Simulate P >= 9 (px = 3 > 2) inside the guard's _axis_size check while tracing on 2x2.
        rf.clear_refine_face_caches()
        real_axis_size = lx_coll._axis_size
        monkeypatch.setattr(lx_coll, "_axis_size", lambda ax: max(4, real_axis_size(ax)))
        prog = rf._gram_subtiled_program(
            mesh22, (0, 2), (0, 2), n_log=8, n_pad=8, ns=1, ridge_rel=1e-4, transposed=False,
        )
        x_h = rng.standard_normal((2, 2, 1, 8)) + 1j * rng.standard_normal((2, 2, 1, 8))
        x_d = jax.device_put(x_h, NamedSharding(mesh22, P(None, None, None, ("x", "y"))))
        kq_d = jax.device_put(np.array([0, 1], dtype=np.int32), NamedSharding(mesh22, P()))
        G_out, lam_out = prog(x_d, kq_d)
        assert np.all(np.isfinite(np.asarray(G_out)))
        assert float(np.asarray(lam_out)) > 0.0
    finally:
        lx_coll._GUARD["mode"] = prev_mode
        rf.clear_refine_face_caches()
        rs.release_sketch_caches()
        n2d._KERNEL_CACHE.clear()
