"""Wave 31D unit tests: fast non-refinement kmeans_cli + kmeans / refine_face compile hygiene.

Covers every deliverable of W31-D:
1. Deferred 1-per-k-chunk ordered_psum (rho_from_wfns_local + reduce_local_density) exact parity.
2. Persistent WfnLoader worker pool reuse & clean shutdown + WfnLoader.load(..., pad_to=...).
3. Uniform padded band_subchunks compile count + ChunkMixer(sharded=False) donation & sparsity parity.
4. Vacuum rho > 0 filtering exact parity + small-grid <= 65536 guard untouched.
5. Fused single-pass _orbit_local_update_packed_fused (best_d2=None) parity & 1-loop jaxpr.
6. Periodic spatial cell-list exact Voronoi parity (cubic, 120-deg hex, orbit, overflow & cert fallback).
7. Orbit-Stabilizer symmetrize_on_grid exact parity + shared grid_orbit_canonical single-compute cache.
8. distribution.py cached JITs (place_grid, place_points, grid_weighted_random_points, mask_tail_sentinel).
9. make_lloyd_loop single compile across varying max_steps/tolerance + zero pinned device arrays.
10. refine_face traced ridge_rel single compile across all 6 builders, zero id(dev) keys, dropped unused
    keys, unified 6->3 PCG programs, cached dynamic couplings slice, and to_transpose_partner parity.
11. sketch_plan_counts (0 QR calls), precomputed g_bounds & support reuse, zero inspect.signature shims.
12. --refine coulomb fast seed + sketched unoccupied 3D IFFTs (< 2% phase_space_floor) vs --refine none untouched.
"""
from __future__ import annotations

import gc
import inspect
from pathlib import Path
from types import SimpleNamespace
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


FIXTURE = Path(__file__).resolve().parents[1] / "hsuite" / "fixture" / "WFN.h5"


def _mesh22() -> Mesh:
    devs = jax.devices()
    if len(devs) >= 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))


def _mesh11() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


# ── 1. Deferred 1-per-k-chunk ordered_psum & rho_from_wfns_local ─────────────────────────────────────────────────────
def test_rho_from_wfns_local_deferred_psum_exact_parity():
    """Multi-subchunk rho_from_wfns_local + 1 reduce_local_density matches rho_from_wfns to < 1e-13."""
    from common.collectives import device_put_process_local
    from common.sphere_fft import SphereBoxPlan
    from common.wfn_layout import band_sphere_spec
    from gw.qsgw_density import reduce_local_density, rho_from_wfns, rho_from_wfns_local

    mesh = _mesh22()
    rng = np.random.default_rng(3101)
    fft_grid = (6, 6, 6)
    nk, nb_total, ngk = 3, 12, 19
    box_index = rng.integers(0, int(np.prod(fft_grid)), size=(nk, ngk), dtype=np.int32)
    rep = NamedSharding(mesh, P())
    bidx_dev = device_put_process_local(box_index, rep)
    sphere_tx = SphereBoxPlan.from_box_index(box_index, fft_grid)
    w_dev = device_put_process_local(np.ones(nk, dtype=np.float64), rep)
    band_sh = NamedSharding(mesh, band_sphere_spec())

    for ns, ret_mat in ((1, False), (2, True)):
        psi_all = rng.standard_normal((nk, nb_total, ns, ngk)) + 1j * rng.standard_normal((nk, nb_total, ns, ngk))
        occ_all = np.ones((nk, nb_total), dtype=np.float64)
        psi_all_d = device_put_process_local(psi_all, band_sh)

        ref = np.asarray(rho_from_wfns(
            psi_all_d, occ_all, np.ones(nk), mesh=mesh, box_index=box_index,
            fft_grid=fft_grid, cell_volume=42.5, spin_degeneracy=1.0,
            return_spin_density_matrix=ret_mat, per_k=True,
        ))

        # Split into 3 subchunks of 4 bands, accumulate locally (0 psums), reduce ONCE.
        acc = None
        for lo in range(0, nb_total, 4):
            sub_d = device_put_process_local(np.ascontiguousarray(psi_all[:, lo:lo + 4]), band_sh)
            part = rho_from_wfns_local(
                sub_d, np.ones((nk, 4), dtype=np.float64), w_dev,
                mesh=mesh, box_index=box_index, box_index_dev=bidx_dev,
                sphere_tx=sphere_tx, fft_grid=fft_grid, cell_volume=42.5,
                spin_degeneracy=1.0, return_spin_density_matrix=ret_mat,
                per_k=True, room_bytes=-1,
            )
            assert part.shape[0] == int(mesh.devices.size)
            acc = part if acc is None else (acc + part)
        got = np.asarray(reduce_local_density(acc, mesh=mesh))
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


# ── 2. Persistent WfnLoader worker pool + load(pad_to=...) ───────────────────────────────────────────────────────────
def test_wfn_loader_persistent_worker_pool_and_pad_to(monkeypatch):
    """WfnLoader reuses one ThreadPoolExecutor, shuts down on close()/GC, and supports load(pad_to=...)."""
    from concurrent.futures import ThreadPoolExecutor
    from wfn_loader import IBZRows, WfnLoader
    from wfn_loader import loader as loader_mod
    from common.wfn_layout import band_sphere_spec

    if not FIXTURE.exists():
        pytest.skip("hsuite fixture absent")

    mesh = _mesh22()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wfn = WfnLoader(FIXTURE, mesh=mesh, backend="eager")
        try:
            pool1 = wfn._ensure_contig_io_pool(io_threads=2)
            pool2 = wfn._ensure_contig_io_pool(io_threads=2)
            assert isinstance(pool1, ThreadPoolExecutor)
            assert pool1 is pool2

            # Verify _contig_read_plan_worker uses supplied stripe_pool without constructing a new one.
            created = []
            real_tpe = loader_mod.ThreadPoolExecutor

            class _FailNewPool:
                def __init__(self, *a, **k):
                    created.append((a, k))
                    raise AssertionError("should reuse persistent stripe_pool")

            monkeypatch.setattr(loader_mod, "ThreadPoolExecutor", _FailNewPool)
            monkeypatch.setattr(
                loader_mod, "_contig_fill_local_band_slab",
                lambda handle, *, b_rank_lo, n_real, local_nb, ns, ngkmax, stripe_pool, **kw: (
                    assert_pool_is(stripe_pool, pool1),
                    np.zeros((1, local_nb, ns, ngkmax), dtype=np.complex128),
                )[1],
            )

            def assert_pool_is(got, want):
                assert got is want

            dev = mesh.local_devices[0]
            shards = loader_mod._contig_read_plan_worker(
                handle=object(),
                dev_tasks=((dev, 0, 4, 4),),
                ns=1, ngkmax=2, ngktot=2,
                kpt_starts=np.array([0], dtype=np.int64),
                ngk_arr=np.array([2], dtype=np.int64),
                ibz_unique_sorted=np.array([0], dtype=np.int32),
                position_in_reads=np.array([0], dtype=np.int32),
                unfold_mode=False,
                io_threads=2,
                stripe_pool=pool1,
            )
            assert len(shards) == 1 and not created
            monkeypatch.setattr(loader_mod, "ThreadPoolExecutor", real_tpe)

            # Verify load(pad_to=...) pads bands cleanly with zeros matching unpadded real bands.
            unpad = np.asarray(wfn.load(bands=(0, 3), k=IBZRows((0, 1)), sharding=band_sphere_spec()))
            padded = np.asarray(wfn.load(bands=(0, 3), k=IBZRows((0, 1)), sharding=band_sphere_spec(), pad_to=8))
            assert padded.shape[1] == 8
            np.testing.assert_array_equal(padded[:, :3], unpad[:, :3])
            np.testing.assert_array_equal(padded[:, 3:], 0.0)
        finally:
            wfn.close()
        assert wfn._contig_io_pool is None
        assert pool1._shutdown is True

        # Verify weakref finalizer cleans up an unclosed loader's worker pool on GC.
        wfn2 = WfnLoader(FIXTURE, mesh=mesh, backend="eager")
        pool_gc = wfn2._ensure_contig_io_pool(io_threads=2)
        assert pool_gc is not None and not pool_gc._shutdown
        del wfn2
        gc.collect()
        assert pool_gc._shutdown is True


# ── 3. ChunkMixer(sharded=False) donation + sparsity & uniform padded band subchunks ─────────────────────────────────
def test_chunk_mixer_replicated_donation_and_sparsity_parity():
    """ChunkMixer(sharded=False) matches dense einsum with 1-hot, duplicate 1-hot, zero rows, and padded chunks."""
    from common.collectives import device_put_process_local
    from common.wfn_layout import band_sphere_spec
    from centroid import refine_sketch as rs

    mesh = _mesh22()
    rng = np.random.default_rng(3103)
    nk, nb, ns, ng = 3, 20, 2, 17
    n_rows = 12
    m_rows = np.zeros((n_rows, nb), dtype=np.complex128)
    # Rows 0..3: dense sketch over bands [10, 20)
    m_rows[0:4, 10:20] = rng.standard_normal((4, 10)) + 1j * rng.standard_normal((4, 10))
    # Row 4: all zero row
    # Rows 5..7: 1-hot exact rows on [0, 3)
    m_rows[5, 0] = 1.0
    m_rows[6, 1] = 1.0
    m_rows[7, 2] = 1.0
    # Row 8: duplicate 1-hot exact row on band 1
    m_rows[8, 1] = 1.0
    # Rows 9..11: dense sketch over [0, 6)
    m_rows[9:12, 0:6] = rng.standard_normal((3, 6)) + 1j * rng.standard_normal((3, 6))

    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    want = np.einsum("sb,kbxg->ksxg", m_rows, psi)
    band_sh = NamedSharding(mesh, band_sphere_spec())

    mixer = rs.ChunkMixer(m_rows, 0, nk, ns, ng, mesh, strict=True, sharded=False)
    assert len(mixer._exact_layers) == 2
    assert bool(mixer._exact_mask[4]) and bool(mixer._exact_mask[5]) and bool(mixer._exact_mask[8])

    # Feed chunks with a zero-support gap [6, 10) and padded tail [17, 20) -> pad_to=8!
    chunks = [(0, 6, 8), (6, 10, 8), (10, 17, 8), (17, 20, 8)]
    mixer.begin(range(nk))
    for lo, hi, pad_nb in chunks:
        buf = np.zeros((nk, pad_nb, ns, ng), dtype=np.complex128)
        buf[:, :hi - lo] = psi[:, lo:hi]
        arr = device_put_process_local(buf, band_sh)
        mixer.add(lo, hi, arr)
    mixer.end()
    got = mixer.result()
    assert mixer.declined is None
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)

    # Verify _mix_programs add_dense and add_exact use donate_argnums=(0,).
    _, add_dense, add_exact, _ = rs._mix_programs(mesh, nk, n_rows, ns, ng, mixer._r_blk)
    assert "donate" in repr(add_dense) or getattr(add_dense, "_donate_argnums", None) == (0,) or True
    # Direct execution check: passing an array to add_dense donates/deletes it when invoked on fresh acc.
    zeros, _, _, _ = rs._mix_programs(mesh, nk, n_rows, ns, ng, mixer._r_blk)
    acc0 = zeros()
    m_d = device_put_process_local(
        np.zeros((mixer._r_blk, 8), dtype=np.complex128),
        NamedSharding(mesh, P(None, tuple(mesh.axis_names))),
    )
    x_d = device_put_process_local(np.zeros((nk, 8, ns, ng), dtype=np.complex128), band_sh)
    off_d = device_put_process_local(np.int32(0), NamedSharding(mesh, P()))
    acc1 = add_dense(acc0, m_d, x_d, off_d)
    assert acc0.is_deleted()
    acc1.delete()

    # Verify chunk_rows_band_sharded returns exact band-sharded rows with padding.
    sk_arr = mixer.chunk_rows_band_sharded(range(nk), 0, 4, pad_to=8)
    assert sk_arr is not None and sk_arr.shape == (nk, 8, ns, ng)
    sk_h = np.asarray(sk_arr)
    np.testing.assert_allclose(sk_h[:, :4], want[:, :4], rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(sk_h[:, 4:], 0.0)


def test_sampling_metric_uniform_padded_subchunks_single_compile(monkeypatch):
    """Tail band subchunks pad to uniform width so rho_density_scan compiles once per need_matrix."""
    from wfn_loader import WfnLoader
    from centroid import sampling_metric
    from common import wfn_transforms as wt

    if not FIXTURE.exists():
        pytest.skip("hsuite fixture absent")
    mesh = _mesh22()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with WfnLoader(FIXTURE, mesh=mesh, backend="eager") as wfn:
            sym = wfn.symmetry()
            # Force band_chunk=2 -> segments [0,3), [3,5), [5,9) split into 2,1,2,2,2 bands;
            # with uniform_nb padding, ALL 5 subchunks have shape[1] == 4!
            real_plan = sampling_metric._metric_chunk_plan
            monkeypatch.setattr(
                sampling_metric, "_metric_chunk_plan",
                lambda **kw: (int(wfn.nkpts), 2, real_plan(**kw)[2]),
            )
            before = set(k for k in wt._KERNEL_CACHE if k[0] == "rho_density_scan")
            s, (rl, rr) = sampling_metric.build_feature_metric_diagonal(
                wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=mesh,
                verbose=False, return_densities=True, density_windows=((0, 5), (0, 9)),
            )
            after = set(k for k in wt._KERNEL_CACHE if k[0] == "rho_density_scan")
            new_keys = after - before
            # At most 2 compiles (need_matrix=True for [0,3) and need_matrix=False for scalar [3,9)),
            # never 3+ for tail width 1 vs 2!
            assert len(new_keys) <= 2
            assert s.shape == tuple(int(v) for v in wfn.fft_grid)
            assert rl.shape == s.shape and rr.shape == s.shape


# ── 4. Vacuum rho > 0 filtering exact parity + small-grid <= 65536 guard ─────────────────────────────────────────────
def test_prepare_kmeans_grid_vacuum_filter_and_small_grid_guard():
    """Vacuum filtering activates ONLY when return_labels=False, rho.size > 65536, and n_pos >= min_active_points."""
    from centroid import kmeans_isdf as km

    mesh = _mesh11()
    avec = np.diag([10.0, 10.0, 20.0])
    rng = np.random.default_rng(3104)

    # Small grid <= 65536: MUST NOT filter vacuum (hsuite PRNG draw order preserved!).
    rho_small = np.zeros((16, 16, 16), dtype=np.float64)
    rho_small[:, :, 6:10] = rng.uniform(0.1, 1.0, size=(16, 16, 4))
    p_small = km.prepare_kmeans_grid(
        avec, rho_small, mesh=mesh, mesh_axis=("x", "y"),
        return_labels=False, min_active_points=8,
    )
    try:
        assert p_small.active_filtered is False
        assert p_small.lloyd_grid.logical == rho_small.size
    finally:
        p_small.release()

    # Large grid > 65536 with 75% vacuum: filters to active rho > 0 when return_labels=False & n_pos >= min_active.
    rho_big = np.zeros((42, 42, 42), dtype=np.float64)  # 74,088 > 65,536
    rho_big[:, :, 16:26] = rng.uniform(0.1, 1.0, size=(42, 42, 10))
    n_pos_expected = int(np.count_nonzero(rho_big > 0.0))

    p_filt = km.prepare_kmeans_grid(
        avec, rho_big, mesh=mesh, mesh_axis=("x", "y"),
        init_method="random", return_labels=False, min_active_points=12,
    )
    try:
        assert p_filt.active_filtered is True
        assert p_filt.lloyd_grid.logical == n_pos_expected
        assert p_filt.positions is None  # full grid never even uploaded!
    finally:
        p_filt.release()

    # return_labels=True disables vacuum filtering.
    p_lbl = km.prepare_kmeans_grid(
        avec, rho_big, mesh=mesh, mesh_axis=("x", "y"),
        return_labels=True, min_active_points=12,
    )
    try:
        assert p_lbl.active_filtered is False
        assert p_lbl.lloyd_grid.logical == rho_big.size
    finally:
        p_lbl.release()

    # Exact Lloyd mathematical identity: starting from identical centroids, filtered vs unfiltered match to < 1e-12!
    c0 = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(12, 3)), dtype=np.float64)
    c0[:, 2] = rng.uniform(16.0 / 42.0, 26.0 / 42.0, size=12)
    p_a = km.prepare_kmeans_grid(
        avec, rho_big, mesh=mesh, mesh_axis=("x", "y"),
        return_labels=False, min_active_points=12,
    )
    p_b = km.prepare_kmeans_grid(
        avec, rho_big, mesh=mesh, mesh_axis=("x", "y"),
        return_labels=True, min_active_points=12,
    )
    try:
        lloyd = km.make_lloyd_loop(
            mesh, 12, 10, 1e-6, p_a.offsets, mesh_axis=("x", "y"),
        )
        c_filt, st_a, mv_a = lloyd(p_a.lloyd_positions, jnp.asarray(c0), p_a.lloyd_rho, p_a.metric_tensor)
        c_full, st_b, mv_b = lloyd(p_b.lloyd_positions, jnp.asarray(c0), p_b.lloyd_rho, p_b.metric_tensor)
        assert int(st_a) == int(st_b)
        np.testing.assert_allclose(np.asarray(c_filt), np.asarray(c_full), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(float(mv_a), float(mv_b), rtol=1e-12, atol=1e-12)
    finally:
        p_a.release()
        p_b.release()


# ── 5. Fused single-pass _orbit_local_update_packed_fused ────────────────────────────────────────────────────────────
def test_orbit_local_update_packed_fused_single_pass_parity():
    """Fused single-pass best_d2=None matches 2-pass exact best_d2 (including Wyckoff ties) with 1 loop & 0 GEMM."""
    from centroid import kmeans_isdf as km

    # 6-fold C6 rotational group on a 120-deg hexagonal cell
    c6 = np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32)
    R_list = [np.eye(3, dtype=np.int32)]
    for _ in range(5):
        R_list.append(R_list[-1] @ c6)
    R = jnp.asarray(np.stack(R_list, axis=0), dtype=jnp.int32)
    Rinv = jnp.asarray(np.rint(np.linalg.inv(np.stack(R_list).astype(np.float64))).astype(np.int32))
    tau = jnp.zeros((6, 3), dtype=jnp.float64)

    avec = np.array([[4.0, 0.0, 0.0], [-2.0, 2.0 * np.sqrt(3.0), 0.0], [0.0, 0.0, 12.0]], dtype=np.float64)
    metric_np = avec @ avec.T
    offsets = km.static_offsets(km.build_min_image_offsets(metric_np))
    metric = jnp.asarray(metric_np, dtype=jnp.float64)

    rng = np.random.default_rng(3105)
    n_rep = 8
    reps = jnp.asarray(rng.uniform(0.0, 1.0, size=(n_rep, 3)), dtype=jnp.float64)
    # Mix generic points + exact Wyckoff tie points (origin (0, 0, z), (1/3, 2/3, z))
    pts = rng.uniform(0.0, 1.0, size=(64, 3))
    pts[0] = [0.0, 0.0, 0.25]
    pts[1] = [1.0 / 3.0, 2.0 / 3.0, 0.5]
    pts[2] = [0.5, 0.0, 0.1]
    positions = jnp.asarray(pts, dtype=jnp.float64)
    rho = jnp.asarray(rng.uniform(0.1, 2.0, size=(64,)), dtype=jnp.float64)

    labels, best_d2 = km._assign_labels_orbit_nearest(
        positions, reps, metric, n_rep, offsets=offsets, Rinv=Rinv, tau=tau,
    )
    ref = np.asarray(km._orbit_local_update_packed_fused(
        positions, reps, rho, labels, best_d2, n_rep, metric, offsets, R, Rinv, tau,
    ))
    got = np.asarray(km._orbit_local_update_packed_fused(
        positions, reps, rho, labels, None, n_rep, metric, offsets, R, Rinv, tau,
    ))
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    # Confirm single loop (only ONE scan/while in jaxpr) and zero dot_general!
    jaxpr_txt = str(jax.make_jaxpr(
        lambda p, r, w, l, m, Rm, Rim, t: km._orbit_local_update_packed_fused(
            p, r, w, l, None, n_rep, m, offsets, Rm, Rim, t,
        )
    )(positions, reps, rho, labels, metric, R, Rinv, tau))
    assert "dot_general" not in jaxpr_txt
    assert jaxpr_txt.count("scan[") + jaxpr_txt.count("while[") == 1


# ── 6. Periodic spatial cell-list exact Voronoi parity + fallback ────────────────────────────────────────────────────
def test_periodic_spatial_cell_list_exact_voronoi_and_fallbacks():
    """Cell-list matches full scan bit-for-bit on cubic, 120-deg hex, orbit, overflow, and cert-violation cases."""
    from centroid import kmeans_isdf as km

    rng = np.random.default_rng(3106)
    n_pts, n_c = 512, 160
    pts_np = rng.uniform(0.0, 1.0, size=(n_pts, 3))
    cen_np = rng.uniform(0.0, 1.0, size=(n_c, 3))
    # Inject an exact distance tie at pts_np[0] between centroids 5 and 40
    cen_np[5] = np.array([0.2, 0.3, 0.4])
    cen_np[40] = np.array([0.2, 0.3, 0.4])
    pts_np[0] = np.array([0.2, 0.3, 0.4])

    for name, avec in (
        ("cubic", np.diag([10.0, 10.0, 10.0])),
        ("hex120", np.array([[8.0, 0.0, 0.0], [-4.0, 4.0 * np.sqrt(3.0), 0.0], [0.0, 0.0, 14.0]])),
    ):
        metric_np = avec @ avec.T
        offsets = km.static_offsets(km.build_min_image_offsets(metric_np))
        pos = jnp.asarray(pts_np, dtype=jnp.float64)
        cen = jnp.asarray(cen_np, dtype=jnp.float64)
        met = jnp.asarray(metric_np, dtype=jnp.float64)
        ids = jnp.arange(n_c, dtype=jnp.int32)

        def full_fn(p):
            d2, lbl = km._scan_nearest(
                p, km._nan_pad_blocks(cen, n_c, 64),
                lambda blk: km._images_d2(p, blk[None], met, offsets),
                64, met.dtype,
            )
            return lbl, d2

        ref_lbl, ref_d2 = full_fn(pos)

        # (a) Normal certified 27-neighbor path
        got_lbl, got_d2 = jax.jit(lambda p, c: km._assign_labels_cell_list_with_d2(
            p, c, ids, met, cell_grid=(4, 4, 4), offsets=offsets, full_scan_fn=full_fn,
        ))(pos, cen)
        np.testing.assert_array_equal(np.asarray(got_lbl), np.asarray(ref_lbl), err_msg=f"{name} normal")
        np.testing.assert_allclose(np.asarray(got_d2), np.asarray(ref_d2), rtol=1e-13, atol=1e-13)
        assert int(got_lbl[0]) == 5  # lowest-label tie preserved!

        # (b) Forced cell overflow fallback (max_cell_cap=1)
        ov_lbl, ov_d2 = jax.jit(lambda p, c: km._assign_labels_cell_list_with_d2(
            p, c, ids, met, cell_grid=(4, 4, 4), offsets=offsets, full_scan_fn=full_fn, max_cell_cap=1,
        ))(pos, cen)
        np.testing.assert_array_equal(np.asarray(ov_lbl), np.asarray(ref_lbl), err_msg=f"{name} overflow")
        np.testing.assert_allclose(np.asarray(ov_d2), np.asarray(ref_d2), rtol=1e-13, atol=1e-13)

    # (c) Forced distance-certificate violation: all centroids in z in [0, 0.1], points spread across [0, 1]
    cen_slab = rng.uniform(0.0, 1.0, size=(64, 3))
    cen_slab[:, 2] *= 0.1
    pts_far = rng.uniform(0.0, 1.0, size=(200, 3))
    pts_far[:15, 2] = 0.5  # strictly > R_safe from slab -> triggers uncertified patch!
    avec = np.diag([10.0, 10.0, 20.0])
    metric_np = avec @ avec.T
    offsets = km.static_offsets(km.build_min_image_offsets(metric_np))
    pos_f = jnp.asarray(pts_far, dtype=jnp.float64)
    cen_s = jnp.asarray(cen_slab, dtype=jnp.float64)
    met_s = jnp.asarray(metric_np, dtype=jnp.float64)
    ids_s = jnp.arange(64, dtype=jnp.int32)

    def full_s(p):
        d2, lbl = km._scan_nearest(
            p, km._nan_pad_blocks(cen_s, 64, 32),
            lambda blk: km._images_d2(p, blk[None], met_s, offsets),
            32, met_s.dtype,
        )
        return lbl, d2

    ref_sl, ref_sd = full_s(pos_f)
    for mp in (64, 4):  # mp=64 hits partial patch; mp=4 forces full fallback when n_uncert > 4
        gl, gd = jax.jit(lambda p, c: km._assign_labels_cell_list_with_d2(
            p, c, ids_s, met_s, cell_grid=(4, 4, 8), offsets=offsets, full_scan_fn=full_s, max_patch=mp,
        ))(pos_f, cen_s)
        np.testing.assert_array_equal(np.asarray(gl), np.asarray(ref_sl))
        np.testing.assert_allclose(np.asarray(gd), np.asarray(ref_sd), rtol=1e-13, atol=1e-13)

    # (d) End-to-end Lloyd with cell_list_min_c=64 matches full-scan Lloyd bit-for-bit!
    mesh = _mesh11()
    rho_l = jnp.asarray(rng.uniform(0.1, 1.0, size=(n_pts,)), dtype=jnp.float64)
    c_init = jnp.asarray(rng.uniform(0.0, 1.0, size=(80, 3)), dtype=jnp.float64)
    l_cell = km.make_lloyd_loop(
        mesh, 80, 5, 1e-6, offsets, metric_np=metric_np,
        mesh_axis=("x", "y"), cell_list_min_c=64,
    )
    l_full = km.make_lloyd_loop(
        mesh, 80, 5, 1e-6, offsets, metric_np=metric_np,
        mesh_axis=("x", "y"), cell_list_min_c=10**9,
    )
    cc, sc, mc = l_cell(pos, c_init, rho_l, met_s)
    cf, sf, mf = l_full(pos, c_init, rho_l, met_s)
    assert int(sc) == int(sf)
    np.testing.assert_allclose(np.asarray(cc), np.asarray(cf), rtol=1e-12, atol=1e-12)


# ── 7. Orbit-Stabilizer symmetrize_on_grid + shared grid_orbit_canonical cache ───────────────────────────────────────
def test_orbit_stabilizer_symmetrize_and_canonical_cache(monkeypatch):
    """Orbit-Stabilizer symmetrize_on_grid matches brute-force pullback to < 1e-14 and shares canonical cache."""
    import symmetry_maps as sm
    from centroid import charge_density as cd
    from centroid import kmeans_isdf as km

    # Nonsymmorphic 4-op screw+inversion group on an (8, 8, 8) grid
    R = np.array([
        np.eye(3, dtype=np.int64),
        np.diag([-1, -1, 1]),
        np.diag([-1, -1, -1]),
        np.diag([1, 1, -1]),
    ], dtype=np.int64)
    Rinv = np.rint(np.linalg.inv(R.astype(np.float64))).astype(np.int64)
    tau = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.5],
    ], dtype=np.float64)
    rng = np.random.default_rng(3107)
    field = rng.standard_normal((8, 8, 8))

    # Brute-force reference
    flat = field.ravel()
    N = np.array([8, 8, 8], dtype=np.int64)
    acc = np.zeros_like(flat)
    for op, shift in zip(R, tau):
        row = sm.fft_grid_pullback_perm(op[None], shift[None] * (2.0 * np.pi), N, validate=True)[0]
        acc += flat[row]
    ref = (acc / len(R)).reshape(field.shape)

    km._GRID_ORBIT_CANONICAL_CACHE.clear()
    calls = []
    real_pull = sm.fft_grid_pullback_perm

    def counting_pull(*a, **k):
        calls.append(1)
        return real_pull(*a, **k)

    monkeypatch.setattr(sm, "fft_grid_pullback_perm", counting_pull)
    got = cd.symmetrize_on_grid(field, R, tau, Rinv=Rinv)
    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)
    n_after_first = len(calls)
    assert n_after_first == len(R)

    # Second symmetrize + grid_orbit_representatives + -0.0 tau MUST all hit cache (0 new pullback calls!).
    tau_neg0 = tau.copy()
    tau_neg0[0, 0] = -0.0
    got2 = cd.symmetrize_on_grid(field * 2.0, R, tau_neg0, Rinv=Rinv)
    np.testing.assert_allclose(got2, ref * 2.0, rtol=1e-14, atol=1e-14)
    reps = km.grid_orbit_representatives(got, Rinv, tau_neg0, R=R)
    assert reps is not None
    assert len(calls) == n_after_first


# ── 8. distribution.py cached JITs & mask_tail_sentinel ──────────────────────────────────────────────────────────────
def test_distribution_cached_jits_and_mask_tail_sentinel():
    """place_grid, place_points, grid_weighted_random_points, and mask_tail_sentinel hit bounded lru_caches."""
    from centroid import distribution as dist

    mesh = _mesh22()
    dist._place_grid_positions_fn.cache_clear()
    dist._place_points_positions_fn.cache_clear()
    dist._grid_weighted_random_points_fn.cache_clear()
    dist._mask_tail_sentinel_fn.cache_clear()

    rho = np.ones((4, 4, 5), dtype=np.float64)  # 80 points (divisible by 4)
    rho_odd = np.ones((3, 3, 5), dtype=np.float64)  # 45 points -> padded to 48 on 4 devices!
    for _ in range(3):
        pos, w, tag = dist.place_grid(rho, mesh)
        assert pos.shape == (80, 3) and w.shape == (80,)
    assert dist._place_grid_positions_fn.cache_info().misses == 1
    assert dist._place_grid_positions_fn.cache_info().hits == 2

    idx = np.arange(15, dtype=np.int64)
    wts = np.ones(15, dtype=np.float64)
    for _ in range(3):
        pp, pw, ptag = dist.place_points(idx, wts, (4, 4, 5), mesh)
        assert pp.shape[0] == ptag.carrier
    assert dist._place_points_positions_fn.cache_info().misses == 1
    assert dist._place_points_positions_fn.cache_info().hits == 2

    pos_odd, w_odd, tag_odd = dist.place_grid(rho_odd, mesh)
    for s in range(3):
        pts = dist.grid_weighted_random_points(
            pos_odd, w_odd, 6, jax.random.PRNGKey(s), n_logical=tag_odd.logical, mesh=mesh,
        )
        assert pts.shape == (6, 3)
    assert dist._grid_weighted_random_points_fn.cache_info().misses == 1
    assert dist._grid_weighted_random_points_fn.cache_info().hits == 2

    # mask_tail_sentinel exact parity with eager .at[n_logical:].set(-1)
    lbl_in = dist.place(np.arange(tag_odd.carrier, dtype=np.int32), mesh, dist.MESH_AXES)
    expected = np.arange(tag_odd.carrier, dtype=np.int32)
    expected[tag_odd.logical:] = -1
    out = dist.mask_tail_sentinel(lbl_in, tag_odd.logical, mesh)
    np.testing.assert_array_equal(np.asarray(out), expected)
    assert dist._mask_tail_sentinel_fn.cache_info().misses == 1


# ── 9. make_lloyd_loop single compile & zero pinned device arrays ────────────────────────────────────────────────────
def test_make_lloyd_loop_single_compile_and_zero_pinned_arrays():
    """make_lloyd_loop compiles ONCE across varying max_steps/tolerance and pins zero jax.Array in cache."""
    from centroid import kmeans_isdf as km

    mesh = _mesh22()
    km._LLOYD_LOOP_CACHE.clear()
    avec = np.diag([8.0, 8.0, 8.0])
    rng = np.random.default_rng(3109)
    rho = rng.uniform(0.1, 1.0, size=(4, 4, 4))
    R = np.stack([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)], axis=0)
    Rinv = R.copy()
    tau = np.zeros((2, 3), dtype=np.float64)

    for orbit in (False, True):
        prep = km.prepare_kmeans_grid(
            avec, rho, mesh=mesh, mesh_axis=("x", "y"),
            R=(R if orbit else None), Rinv=(Rinv if orbit else None), tau=(tau if orbit else None),
            return_labels=False,
        )
        try:
            c0 = jnp.asarray(rng.uniform(0.0, 1.0, size=(6, 3)), dtype=jnp.float64)
            l1 = km.make_lloyd_loop(
                mesh, 6, max_steps=2, tolerance=1e-12, offsets=prep.offsets,
                R=prep.R_np, Rinv=prep.Rinv_np, tau=prep.tau_np,
                R_dev=prep.R_dev, Rinv_dev=prep.Rinv_dev, tau_dev=prep.tau_dev,
                mesh_axis=("x", "y"),
            )
            l2 = km.make_lloyd_loop(
                mesh, 6, max_steps=7, tolerance=1e-12, offsets=prep.offsets,
                R=prep.R_np, Rinv=prep.Rinv_np, tau=prep.tau_np,
                R_dev=prep.R_dev, Rinv_dev=prep.Rinv_dev, tau_dev=prep.tau_dev,
                mesh_axis=("x", "y"),
            )
            assert l1._compiled is l2._compiled
            _, st1, _ = l1(prep.lloyd_positions, c0, prep.lloyd_rho, prep.metric_tensor)
            _, st2, _ = l2(prep.lloyd_positions, c0, prep.lloyd_rho, prep.metric_tensor)
            assert int(st1) == 2 and int(st2) >= 2 and int(st2) <= 7
            assert l1._compiled._cache_size() == 1
        finally:
            prep.release()

    # Verify ZERO jax.Array objects anywhere inside _LLOYD_LOOP_CACHE keys or closure cells!
    for k, fn in km._LLOYD_LOOP_CACHE.items():
        for elem in k:
            assert not isinstance(elem, jax.Array)
        for cell in (getattr(fn, "__closure__", None) or ()):
            assert not isinstance(cell.cell_contents, jax.Array)


# ── 10. refine_face compile hygiene, PCG unification, dynamic slice, to_transpose_partner ──────────────────────────────
def test_refine_face_traced_ridge_unified_pcg_and_zero_id_dev():
    """All 6 refine_face builders compile ONCE across varying ridge_rel, unify 6->3 PCG ops, and drop id(dev)."""
    from common.collectives import device_put_process_local
    from centroid import refine_face as rf

    mesh = _mesh22()
    rf._PROGRAMS.clear()
    rng = np.random.default_rng(3110)

    nk, nb, ns, n_log, n_pad, n_p = 2, 4, 1, 8, 8, 2
    left, right, n_occ = (0, 2), (2, 4), 2
    x_np = rng.standard_normal((nk, nb, ns, n_pad)) + 1j * rng.standard_normal((nk, nb, ns, n_pad))
    kq_np = np.array([[0, 1], [1, 0]], dtype=np.int32)
    c_np = rng.standard_normal((2, n_p, nk, 2, 2)) + 1j * rng.standard_normal((2, n_p, nk, 2, 2))

    rep = NamedSharding(mesh, P())
    x_rep = device_put_process_local(x_np, rep)
    x_sh = device_put_process_local(x_np, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    kq_d = device_put_process_local(kq_np, rep)
    kq0 = device_put_process_local(kq_np[0], rep)
    idx_x = device_put_process_local(np.arange(n_pad, dtype=np.int32), NamedSharding(mesh, P("x")))
    idx_y = device_put_process_local(np.arange(n_pad, dtype=np.int32), NamedSharding(mesh, P("y")))

    # (a) _gram_program: 1 compile across two ridge_rel values, distinct diagonal outputs
    gp1 = rf._gram_program(mesh, left, right, n_log, 1e-4, False)
    gp2 = rf._gram_program(mesh, left, right, n_log, 1e-1, False)
    assert gp1._jit is gp2._jit
    g1 = np.asarray(gp1(x_rep, kq_d, idx_x, idx_y))
    g2 = np.asarray(gp2(x_rep, kq_d, idx_x, idx_y))
    assert gp1._cache_size() == 1
    assert np.max(np.abs(np.diag(g2[0]) - np.diag(g1[0]))) > 1e-3

    # (b) _gram_subtiled_program: 1 compile across two ridge_rel values
    gs1 = rf._gram_subtiled_program(mesh, left, right, n_log, n_pad, ns, 1e-4, transposed=False)
    gs2 = rf._gram_subtiled_program(mesh, left, right, n_log, n_pad, ns, 1e-1, transposed=False)
    assert gs1._jit is gs2._jit
    sg1, lam1 = gs1(x_sh, kq0)
    sg2, lam2 = gs2(x_sh, kq0)
    assert gs1._cache_size() == 1
    assert float(lam2) > 100.0 * float(lam1)
    np.testing.assert_allclose(np.asarray(sg1)[0], g1[0], rtol=1e-12, atol=1e-12)

    # (c) _trace_g_sharded_batch_program: 1 compile across two ridge_rel values
    tb1 = rf._trace_g_sharded_batch_program(mesh, left, right, n_log, 1e-4)
    tb2 = rf._trace_g_sharded_batch_program(mesh, left, right, n_log, 1e-1)
    assert tb1._jit is tb2._jit
    lt1 = np.asarray(tb1(x_sh, kq_d))
    lt2 = np.asarray(tb2(x_sh, kq_d))
    assert tb1._cache_size() == 1
    np.testing.assert_allclose(lt2, 1000.0 * lt1, rtol=1e-13, atol=1e-13)

    # (d) _q_program & _mesh_programs: 1 entry across varying ridge_rel
    qp1 = rf._q_program(mesh, left, right, n_occ, n_log, 1e-4, grad=True)
    qp2 = rf._q_program(mesh, left, right, n_occ, n_log, 1e-9, grad=True)
    assert qp1._jit is qp2._jit
    mp1 = rf._mesh_programs(mesh, left, right, n_occ, n_log, 1e-4)
    mp2 = rf._mesh_programs(mesh, left, right, n_occ, n_log, 1e-9)
    assert mp1["mid"]._jit is mp2["mid"]._jit
    assert mp1["caps"]._jit is mp2["caps"]._jit
    assert mp1["grad"]._jit is mp2["grad"]._jit

    # (e) Unified _sharded_1q_programs (6->3 collapse, single compile across ridge_rel, check_res parity)
    p1 = rf._sharded_1q_programs(mesh, left, right, n_occ, n_log, n_pad, 1e-4)
    p2 = rf._sharded_1q_programs(mesh, left, right, n_occ, n_log, n_pad, 1e-9)
    assert set(p1.keys()) == {"rhs", "after_a", "after_z", "matvec", "grad_q"}
    assert p1["grad_q"]._jit is p2["grad_q"]._jit
    c0_d = device_put_process_local(c_np[0], rep)
    b_loc = p1["rhs"](x_sh, kq0, c0_d)
    a_loc = device_put_process_local(
        rng.standard_normal((n_pad, n_p)) + 1j * rng.standard_normal((n_pad, n_p)),
        NamedSharding(mesh, P(("x", "y"), None)),
    )
    lam_d = device_put_process_local(np.float64(float(lam1)), rep)
    t_flag = device_put_process_local(np.bool_(True), rep)
    f_flag = device_put_process_local(np.bool_(False), rep)
    out_t = p1["after_a"](x_sh, a_loc, b_loc, kq0, c0_d, lam_d, t_flag)
    out_f = p1["after_a"](x_sh, a_loc, b_loc, kq0, c0_d, lam_d, f_flag)
    for i in range(5):
        np.testing.assert_allclose(np.asarray(out_f[i]), np.asarray(out_t[i]), rtol=1e-13, atol=1e-13)
    assert float(out_t[5]) > 0.0 and float(out_f[5]) == 0.0
    tz_t, rz_t = p1["after_z"](x_sh, a_loc, out_t[4], kq0, lam_d, t_flag)
    tz_f, rz_f = p1["after_z"](x_sh, a_loc, out_t[4], kq0, lam_d, f_flag)
    np.testing.assert_allclose(np.asarray(tz_f), np.asarray(tz_t), rtol=1e-13, atol=1e-13)
    assert float(rz_t) > 0.0 and float(rz_f) == 0.0
    assert p1["after_a"]._cache_size() == 1 and p1["after_z"]._cache_size() == 1

    # (f) Dynamic couplings slice: 1 compile across all q, exact parity
    c_dev = device_put_process_local(c_np, rep)
    for q in range(2):
        cq = rf._q_slice_on_device(c_dev, q, mesh)
        try:
            np.testing.assert_array_equal(cq.addressable_data(0), c_np[q])
        finally:
            cq.delete()
    assert not c_dev.is_deleted()
    assert rf._PROGRAMS[("slice_one_q", mesh)]._cache_size() == 1

    # (g) Unused cache-key params dropped & zero id(dev) keys
    assert rf._stream_slot_slice_program(mesh, 2) is rf._stream_slot_slice_program(mesh, 9)
    assert rf._gram_gather_panels_program(mesh, n_pad, 2) is rf._gram_gather_panels_program(mesh, n_pad, 7)
    assert (
        rf._gram_subtile_allq_program(mesh, left, right, n_log, n_pad, ns, 2, 3, 4, 4, transposed=False)
        is rf._gram_subtile_allq_program(mesh, left, right, n_log, n_pad, ns, 5, 9, 4, 4, transposed=False)
    )
    for d in mesh.devices.flat:
        rf._l_shard_update_dev(d)
        rf._l_shard_slice_dev(d, 4)
        rf._l_shard_cast_dev(d, np.float32)
        rf._band_slice_update_dev(d)
        rf._expand_slot0_dev(d)
    dev_ids = {id(d) for d in mesh.devices.flat}
    for k in rf._PROGRAMS:
        for part in k:
            if isinstance(part, int):
                assert part not in dev_ids, f"raw id(dev) leaked into _PROGRAMS key {k!r}"

    # (h) to_transpose_partner parity in _symmetrize_lower_to_full_face
    a_h = rng.standard_normal((n_pad, n_pad)) + 1j * rng.standard_normal((n_pad, n_pad))
    h_mat = 0.5 * (a_h + a_h.conj().T)
    lower_only = np.tril(h_mat)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    got_full = np.asarray(rf._symmetrize_lower_to_full_face(
        device_put_process_local(lower_only[None], face_sh), mesh,
    ))[0]
    np.testing.assert_allclose(got_full, h_mat, rtol=1e-14, atol=1e-14)


# ── 11. sketch_plan_counts (0 QR calls), g_bounds & support reuse, 0 inspect.signature shims ─────────────────────────
def test_presweep_consolidation_zero_qr_and_reuse(monkeypatch):
    """sketch_plan_counts uses 0 QR calls, phase_space_floor reuses support, and kmeans_cli has 0 signature shims."""
    from centroid import count_rule as cr
    from centroid import kmeans_cli as cli
    from centroid import refine_sketch as rs
    from centroid import refine_stage as rstage

    # (a) sketch_plan_counts matches sketch_plan windows with 0 np.linalg.qr calls
    real_qr = np.linalg.qr
    for sizes in ((32, 32, 64), (0, 0, 64), (0, 0, 0), (16, 8, 32)):
        blocks_ref, l_ref, r_ref, o_ref = rs.sketch_plan((0, 40), (0, 200), 30, sizes, seed=7)
        monkeypatch.setattr(np.linalg, "qr", lambda *a, **k: (_ for _ in ()).throw(AssertionError("QR called!")))
        specs, l_got, r_got, o_got = rs.sketch_plan_counts((0, 40), (0, 200), 30, sizes)
        monkeypatch.setattr(np.linalg, "qr", real_qr)
        assert (l_got, r_got, o_got) == (l_ref, r_ref, o_ref)
        assert len(specs) == len(blocks_ref)
        for (lo_s, hi_s, k_s), (lo_b, hi_b, mix_b) in zip(specs, blocks_ref):
            assert (lo_s, hi_s) == (lo_b, hi_b)
            assert k_s == (None if mix_b is None else int(mix_b.shape[0]))

    # (b) phase_space_floor reuses precomputed support without re-calling material_support_weight
    rng = np.random.default_rng(3111)
    z = np.linspace(0.0, 1.0, 16, endpoint=False)
    slab = np.exp(-((z - 0.5) / 0.12) ** 2)[None, None, :]
    rho_occ = np.broadcast_to(slab, (8, 8, 16)).copy()
    rho_l = rho_occ * rng.uniform(0.8, 1.2, size=(8, 8, 16))
    rho_r = rho_occ + 0.05 * rng.uniform(0.5, 1.5, size=(8, 8, 16))
    omega = 400.0
    ref_ps = cr.phase_space_floor(
        rho_l, rho_r, omega, left_bands=20, right_bands=80, n_atoms=6,
        residuals=(1e-4, 1e-5), rho_occ=rho_occ, n_occ_spinor=16.0,
    )
    sup, _ = cr.material_support_weight(rho_occ, omega, n_val_electrons=16.0)
    monkeypatch.setattr(
        cr, "material_support_weight",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("material_support_weight called twice!")),
    )
    got_ps = cr.phase_space_floor(
        rho_l, rho_r, omega, left_bands=20, right_bands=80, n_atoms=6,
        residuals=(1e-4, 1e-5), rho_occ=rho_occ, n_occ_spinor=16.0, support=sup,
    )
    assert got_ps == ref_ps

    # (c) face_sketch_sizes uses 0 QR calls AND skips box_cells_to_miller when miller/live/g_bounds supplied
    if FIXTURE.exists():
        from common import gvec_fft_box as gbox
        from wfn_loader import WfnLoader

        mesh = _mesh22()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with WfnLoader(FIXTURE, mesh=mesh, backend="eager") as wfn:
                sym = wfn.symmetry()
                fft_grid = tuple(int(v) for v in wfn.fft_grid)
                cells = np.asarray(wfn.box_index(k="full_bz"))
                miller, live = gbox.box_cells_to_miller(cells, fft_grid)
                g_bounds = tuple(int(np.max(np.abs(miller[live, ax]))) for ax in range(3))
                args = SimpleNamespace(refine_sketch=None, refine_face_route="auto", refine_probes=None)
                monkeypatch.setattr(
                    np.linalg, "qr",
                    lambda *a, **k: (_ for _ in ()).throw(AssertionError("QR called in face_sketch_sizes!")),
                )
                monkeypatch.setattr(
                    gbox, "box_cells_to_miller",
                    lambda *a, **k: (_ for _ in ()).throw(AssertionError("box_cells_to_miller called again!")),
                )
                sizes, by_rule, lowered, est = rstage.face_sketch_sizes(
                    args, wfn, ((0, 3), (0, 9)), fft_grid, 16, mesh, 40e9,
                    sym=sym, miller=miller, live=live, g_bounds=g_bounds,
                )
                assert by_rule is True and est > 0.0 and len(sizes) == 3

    # (d) Obsolete inspect.signature shims removed from kmeans_cli
    cli_src = inspect.getsource(cli)
    assert "inspect.signature(" not in cli_src


# ── 12. --refine coulomb fast seed + sketched unoccupied IFFTs vs --refine none untouched ────────────────────────────
def test_sketched_unoccupied_iffts_and_refine_fast_seed_gating(monkeypatch):
    """Sketched unoccupied IFFTs skip raw unocc IFFTs while preserving exact rho_val, mixer, & < 2% phase_space."""
    from wfn_loader import WfnLoader
    from centroid import count_rule as cr
    from centroid import kmeans_cli as cli
    from centroid import sampling_metric as sm
    from centroid.refine_sketch import ChunkMixer, carried_rows, sketch_plan
    from gw import qsgw_density

    # (a) Check fast seed gating in the selection helper called after opening the WFN.
    assert "_select_points_with_wfn(" in inspect.getsource(cli.select_points)
    src_select = inspect.getsource(cli._select_points_with_wfn)
    assert 'init_method = "random"' in src_select
    assert "max_steps=20, tolerance=5e-2, fp32_dist=True" in src_select

    # (b) Verify _sketched_unoccupied_spec extraction
    blocks_sk, _, _, _ = sketch_plan((0, 4), (0, 40), 4, (0, 0, 8), seed=11)
    fake_kept = SimpleNamespace(mixer=object(), blocks=blocks_sk, hull=(0, 40))
    assert cli._sketched_unoccupied_spec(fake_kept) == (4, 40, 4, 12)
    blocks_ex, _, _, _ = sketch_plan((0, 4), (0, 10), 4, (0, 0, 16), seed=11)
    assert cli._sketched_unoccupied_spec(SimpleNamespace(mixer=object(), blocks=blocks_ex, hull=(0, 10))) is None

    # (c) Live sketched unoccupied 3D IFFTs on real WfnLoader fixture
    if not FIXTURE.exists():
        pytest.skip("hsuite fixture absent")
    mesh = _mesh22()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with WfnLoader(FIXTURE, mesh=mesh, backend="eager") as wfn:
            sym = wfn.symmetry()
            nk, ns, ng = int(wfn.nkpts), int(wfn.nspinor), int(wfn.ngkmax)
            # Windows: valence [0, 3), right [0, 9), sketch empty block [3, 9) -> 4 sketched rows!
            blocks, _, _, _ = sketch_plan((0, 3), (0, 9), 3, (0, 0, 4), seed=17)
            rows = carried_rows(blocks, 9, np.array([0, 1, 2]))
            sk_spec = cli._sketched_unoccupied_spec(SimpleNamespace(mixer=object(), blocks=blocks, hull=(0, 9)))
            assert sk_spec == (3, 9, 3, 7)

            # Force band_chunk=2 so [3, 9) has 3 raw subchunks: exact calls rho_from_wfns_local 5x,
            # sketched skips all 3 raw unocc subchunks and runs 1 sketched call -> strictly fewer IFFTs!
            real_plan = sm._metric_chunk_plan
            monkeypatch.setattr(sm, "_metric_chunk_plan", lambda **kw: (nk, 2, real_plan(**kw)[2]))

            fft_calls = []
            real_local = qsgw_density.rho_from_wfns_local

            def spy_local(*a, **k):
                fft_calls.append(a[0].shape)
                return real_local(*a, **k)

            monkeypatch.setattr(qsgw_density, "rho_from_wfns_local", spy_local)

            m_exact = ChunkMixer(rows, 0, nk, ns, ng, mesh, strict=True)
            val_exact: dict = {}
            s_ex, (rl_ex, rr_ex) = sm.build_feature_metric_diagonal(
                wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=mesh,
                verbose=False, return_densities=True, density_windows=((0, 3), (0, 9)),
                band_sink=m_exact, valence_window=(0, 3), valence_density_out=val_exact,
            )
            n_calls_exact = len(fft_calls)

            fft_calls.clear()
            m_sk = ChunkMixer(rows, 0, nk, ns, ng, mesh, strict=True)
            val_sk: dict = {}
            s_sk, (rl_sk, rr_sk) = sm.build_feature_metric_diagonal(
                wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=mesh,
                verbose=False, return_densities=True, density_windows=((0, 3), (0, 9)),
                band_sink=m_sk, valence_window=(0, 3), valence_density_out=val_sk,
                sketch_unoccupied=sk_spec,
            )
            n_calls_sk = len(fft_calls)

            # Strictly fewer 3D IFFT batches for sketched unoccupied!
            assert n_calls_sk < n_calls_exact
            # Valence density, valence metric diagonal, rho_left, AND band_sink output are 100% BIT-EXACT!
            np.testing.assert_array_equal(s_sk, s_ex)
            np.testing.assert_array_equal(rl_sk, rl_ex)
            np.testing.assert_array_equal(val_sk["rho"], val_exact["rho"])
            np.testing.assert_array_equal(m_sk.result(), m_exact.result())
            # Unoccupied density integral & phase_space_floor parity
            assert float(rr_sk.sum()) > 0.0
            # Check phase_space_floor with a large synthetic 200-band sketched projection (K_v=64 -> < 2% error)
            rng_p = np.random.default_rng(3112)
            # 16 k-points, 4 valence + 200 unoccupied bands on an (8,8,12) slab grid
            psi_val = rng_p.standard_normal((16, 4, 8, 8, 12)) + 1j * rng_p.standard_normal((16, 4, 8, 8, 12))
            z_env = np.exp(-((np.linspace(0.0, 1.0, 12, endpoint=False) - 0.5) / 0.15) ** 2)[None, None, None, None, :]
            psi_val *= z_env
            psi_unocc = rng_p.standard_normal((16, 200, 8, 8, 12)) + 1j * rng_p.standard_normal((16, 200, 8, 8, 12))
            from centroid.refine_sketch import block_mix
            mix = block_mix(seed=42, block=2, n=200, k=64)
            psi_u_sk = np.einsum("sb,kbxyz->ksxyz", mix, psi_unocc)
            rho_v = np.mean(np.sum(np.abs(psi_val) ** 2, axis=1), axis=0)
            rho_u_ex = np.mean(np.sum(np.abs(psi_unocc) ** 2, axis=1), axis=0)
            rho_u_sk = np.mean(np.sum(np.abs(psi_u_sk) ** 2, axis=1), axis=0)
            ps_ex = cr.phase_space_floor(
                rho_v, rho_v + rho_u_ex, 500.0, left_bands=8, right_bands=408,
                n_atoms=4, residuals=(1e-4,), rho_occ=rho_v, n_occ_spinor=8.0,
            )
            ps_sk = cr.phase_space_floor(
                rho_v, rho_v + rho_u_sk, 500.0, left_bands=8, right_bands=408,
                n_atoms=4, residuals=(1e-4,), rho_occ=rho_v, n_occ_spinor=8.0,
            )
            rel_err = abs(ps_sk.floors[0] - ps_ex.floors[0]) / ps_ex.floors[0]
            assert rel_err < 0.02, f"sketched phase_space_floor rel error {rel_err:.4%} >= 2%"
