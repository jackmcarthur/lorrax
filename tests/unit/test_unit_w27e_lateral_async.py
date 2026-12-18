"""Wave 27E Builder 1 focused unit tests (4-device CPU 2x2 mesh):

1. P0-1/P0-2: ``spill_to_host`` & ``restore_from_host`` strip-chunking under
   lowered ``PINNED_BURST_FLUSH_BYTES`` (``<= 2 * strip <= cap``), bit-exact
   roundtrip across 3D/4D prime shapes, ``delete=True/False``, ``consume=True/False``,
   and ``P=1`` + ``P=4`` ``NamedSharding``.
2. P0-1/P0-2: ``AsyncQHostWriter.submit(..., overlap=True)`` & ``spill_to_q_host``
   enforce ``<= PINNED_BURST_FLUSH_BYTES`` strip chunking (single huge shards &
   multi-tensor ``flush_prior=False`` batches), and ``write_q_host_slice`` /
   ``AsyncQHostWriter`` always yield writable (``flags.writeable == True``)
   ``MADV_HUGEPAGE``-advised host buffers (preserving ``preallocate=True`` slots).
3. P0-2: ``isdf_fitting`` ``_cct_factor_bytes`` uses 1-q peak (``~5*M``) when
   ``b_host_staged=True`` so ``parent_psi.psi_G`` is not needlessly spilled.
4. P0-4: ``plan_zeta_route_g`` on 80 Ry 8x8 MoS2 (``N_mu=86,912, P=16, B=63.4 GB,
   host_budget=102.4 GB``) at ``psi_ngk=500k`` and ``725k`` never falls onto the
   Tier-2 ``b_host_staged=False`` cliff and keeps total H2D ``<= 2.5 TB``; and
   4x4 MoS2 @ 3.2 GB cuts ``n_batch`` to ``<= 50`` with ``hwm <= 0.90 * B``.
5. P0-4: ``RouteGHostPipeline`` 1-thread double-buffered async H2D matches
   resident ``make_route_g_kernel`` bit-accurately (``< 1e-12``) across
   multi-``p0`` + Phase-1->Phase-2 + Tier-3 ``split_lr_psi``, runs ``_put_chunk``
   on the worker thread, and shuts down its executor cleanly on exceptions.
6. P1-1: ``_parallel_copy_2d``, ``_get_reusable_stage_buf`` +
   ``clear_collectives_staging_cache`` (via ``runtime.release_stage_caches()``),
   2-strip double-buffered ``stream_q_host_subtile_4d`` / ``write_q_host_subtile``,
   ``isdf.core._write_cct_tile_to_q_host_spill`` threaded non-contiguous column
   scatter, and ``psi_G_store`` host-tile conjugation + ``_g_prev.delete()``
   cleanup match references bit-for-bit.
"""
from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace

# Import runtime BEFORE numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _kconv_xla_fallback_on_ffiless_cpu():
    """Use native kconv when available; fall back to xla_reference on FFI-less CPU."""
    from ffi import fft as ffi_fft

    use_xla = False
    if jax.devices()[0].platform == "cpu":
        try:
            from ffi.common import ffi_loader
            ok, _ = ffi_loader.probe_target("lorrax_mklfft_flat_k", "cpu")
            use_xla = not ok
        except Exception:
            use_xla = True
    ctx = ffi_fft.xla_reference() if use_xla else contextlib.nullcontext()
    with ctx:
        yield


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip(f"needs 4 devices (2x2 mesh), got {devs.size}")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _mesh1x1() -> Mesh:
    devs = np.asarray(jax.devices())
    return Mesh(devs[:1].reshape(1, 1), ("x", "y"))


def _rand_c128(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. spill_to_host & restore_from_host strip-chunking (P=1 and P=4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_kind,shape,spec", [
    ("p4", (5, 42, 34), P(None, "x", "y")),          # 3D prime local dims (21, 17), axis 0 split
    ("p4", (3, 19, 2, 36), P(None, None, None, ("x", "y"))),  # 4D psi_G-like, axis 0 > strip_cap -> axis 1 split
    ("p1", (7, 33, 29), P(None, "x", "y")),          # P=1 single-device NamedSharding
])
def test_w27e_1_spill_and_restore_from_host_strip_chunking(monkeypatch, mesh_kind, shape, spec):
    from common import collectives

    mesh = _mesh2x2() if mesh_kind == "p4" else _mesh1x1()
    sh = NamedSharding(mesh, spec)
    rng = np.random.default_rng(27501 + len(shape) + (4 if mesh_kind == "p4" else 1))
    arr_np = _rand_c128(rng, shape)

    # Lower burst ceiling so every local shard requires multiple <= cap//2 strips.
    cap = 16 * 1024
    strip_cap = cap // 2
    monkeypatch.setattr(collectives, "_is_cpu_array", lambda _a: False)
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", cap)

    d2h_strip_bytes: list[int] = []
    h2d_put_bytes: list[int] = []
    orig_slice_dim = collectives._dynamic_slice_dim
    orig_device_put = jax.device_put

    def _spy_slice_dim(a, axis, start, length):
        out = orig_slice_dim(a, axis, start, length)
        d2h_strip_bytes.append(int(out.nbytes))
        return out

    def _spy_device_put(x, device=None, *args, **kwargs):
        if isinstance(x, np.ndarray) and x.ndim >= 1:
            h2d_put_bytes.append(int(x.nbytes))
        return orig_device_put(x, device, *args, **kwargs)

    monkeypatch.setattr(collectives, "_dynamic_slice_dim", _spy_slice_dim)
    monkeypatch.setattr(jax, "device_put", _spy_device_put)

    # A) delete=True + consume=False -> preserves spill, bit-exact roundtrip
    arr_dev = collectives.device_put_process_local(arr_np, sh)
    spill = collectives.spill_to_host(arr_dev, delete=True)
    assert arr_dev.is_deleted()
    assert isinstance(spill, collectives.HostSpill)
    assert len(d2h_strip_bytes) >= 2 * len(mesh.local_devices)
    assert max(d2h_strip_bytes) <= strip_cap, (
        f"D2H strip exceeded strip_cap={strip_cap}: max={max(d2h_strip_bytes)}"
    )
    for _, buf in spill.shards:
        assert isinstance(buf, np.ndarray) and buf.flags.writeable and buf.flags.c_contiguous

    h2d_put_bytes.clear()
    restored = collectives.restore_from_host(spill, consume=False)
    assert restored.sharding == sh
    assert restored.shape == shape
    assert len(spill.shards) == len(mesh.local_devices)
    assert len(h2d_put_bytes) >= 2 * len(mesh.local_devices)
    assert max(h2d_put_bytes) <= strip_cap, (
        f"H2D strip exceeded strip_cap={strip_cap}: max={max(h2d_put_bytes)}"
    )
    np.testing.assert_array_equal(np.asarray(restored), arr_np)
    restored.delete()

    # B) consume=True releases host shards immediately, still bit-exact
    h2d_put_bytes.clear()
    restored2 = collectives.restore_from_host(spill, consume=True)
    assert len(spill.shards) == 0
    assert restored2.sharding == sh
    assert max(h2d_put_bytes) <= strip_cap
    np.testing.assert_array_equal(np.asarray(restored2), arr_np)

    # C) delete=False leaves source device array live
    spill_keep = collectives.spill_to_host(restored2, delete=False)
    assert not restored2.is_deleted()
    restored3 = collectives.restore_from_host(spill_keep, consume=True)
    np.testing.assert_array_equal(np.asarray(restored3), arr_np)
    restored2.delete()
    restored3.delete()


# ---------------------------------------------------------------------------
# 2. AsyncQHostWriter.submit & spill_to_q_host strip-chunking + writability
# ---------------------------------------------------------------------------


def test_w27e_2_async_q_host_writer_and_spill_to_q_host_strip_guard_and_writable_p4(monkeypatch):
    from common import collectives

    mesh = _mesh2x2()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(27502)

    # Local shard per q for 3D (nq=3, 30, 26) on 2x2 is (1, 15, 13) * 16 = 3120 B.
    arr_3d = _rand_c128(rng, (3, 30, 26))
    cap_3d = 1024  # << 3120 B -> must strip-chunk in <= 512 B strips!

    monkeypatch.setattr(collectives, "_is_cpu_array", lambda _a: False)
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", cap_3d)

    subtile_d2h_bytes: list[int] = []
    orig_sub_3d = collectives._dynamic_slice_subtile_3d

    def _spy_sub_3d(*args, **kwargs):
        out = orig_sub_3d(*args, **kwargs)
        subtile_d2h_bytes.append(int(out.nbytes))
        return out

    monkeypatch.setattr(collectives, "_dynamic_slice_subtile_3d", _spy_sub_3d)

    # A) AsyncQHostWriter.submit(..., overlap=True) on oversized 3D shard MUST strip-chunk!
    #    Preallocate writable slots and verify they remain writable and reused.
    spill_async = collectives.allocate_q_host_spill(
        arr_3d.shape, arr_3d.dtype, sh_3d, preallocate=True,
    )
    prealloc_ids = {
        (q, dev): id(buf)
        for q in range(3)
        for dev, buf in spill_async.q_shards[q].items()
    }
    with collectives.AsyncQHostWriter() as writer:
        for q in range(3):
            q_arr = collectives.device_put_process_local(arr_3d[q:q + 1], sh_3d)
            writer.submit(spill_async, q, q_arr, delete=True, overlap=True, flush_prior=False)
            # Oversized shard bypassed raw async enqueue and strip-wrote synchronously.
            assert q_arr.is_deleted()
            assert len(writer._pending) == 0
    assert len(subtile_d2h_bytes) >= 3 * 4 * 2
    assert max(subtile_d2h_bytes) <= cap_3d // 2
    for q in range(3):
        for dev, buf in spill_async.q_shards[q].items():
            assert buf.flags.writeable and buf.flags.c_contiguous
            assert id(buf) == prealloc_ids[(q, dev)]
    np.testing.assert_array_equal(
        np.asarray(collectives.restore_q_host_spill(spill_async, consume=True)), arr_3d,
    )

    # B) spill_to_q_host on oversized 3D array MUST strip-chunk and yield writable shards!
    subtile_d2h_bytes.clear()
    dev_3d = collectives.device_put_process_local(arr_3d, sh_3d)
    qspill_3d = collectives.spill_to_q_host(dev_3d, delete=True)
    assert dev_3d.is_deleted()
    assert len(subtile_d2h_bytes) >= 3 * 4 * 2
    assert max(subtile_d2h_bytes) <= cap_3d // 2
    for q in range(3):
        for buf in qspill_3d.q_shards[q].values():
            assert buf.flags.writeable and buf.flags.c_contiguous
    np.testing.assert_array_equal(
        np.asarray(collectives.restore_q_host_spill(qspill_3d, consume=True)), arr_3d,
    )

    # C) Oversized 4D QHostSpill via write_q_host_slice / spill_to_q_host uses _dynamic_slice_dim
    arr_4d = _rand_c128(rng, (2, 7, 12, 10))  # per-q local shard = (1, 7, 6, 5)*16 = 3360 B > 1024 B
    dim_d2h_bytes: list[int] = []
    orig_dim = collectives._dynamic_slice_dim

    def _spy_dim(*args, **kwargs):
        out = orig_dim(*args, **kwargs)
        dim_d2h_bytes.append(int(out.nbytes))
        return out

    monkeypatch.setattr(collectives, "_dynamic_slice_dim", _spy_dim)
    dev_4d = collectives.device_put_process_local(arr_4d, sh_4d)
    qspill_4d = collectives.spill_to_q_host(dev_4d, delete=True)
    assert dev_4d.is_deleted()
    assert len(dim_d2h_bytes) >= 2 * 4 * 2
    assert max(dim_d2h_bytes) <= cap_3d // 2
    for q in range(2):
        for buf in qspill_4d.q_shards[q].values():
            assert buf.flags.writeable and buf.flags.c_contiguous
    np.testing.assert_array_equal(
        np.asarray(collectives.restore_q_host_spill(qspill_4d, consume=True)), arr_4d,
    )

    # D) Multi-tensor flush_prior=False cumulative pinned cap + writable flush even on read-only views
    small_arr = _rand_c128(rng, (3, 8, 8))  # per-q local shard = (1, 4, 4)*16 = 256 B
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", 400)  # 256 fits, 2*256=512 > 400 -> flush!
    flush_count = [0]
    orig_flush = collectives.AsyncQHostWriter.flush

    def _spy_flush(self):
        if self._pending:
            flush_count[0] += 1
        return orig_flush(self)

    monkeypatch.setattr(collectives.AsyncQHostWriter, "flush", _spy_flush)
    sp_a = collectives.allocate_q_host_spill(small_arr.shape, small_arr.dtype, sh_3d, preallocate=False)
    sp_b = collectives.allocate_q_host_spill(small_arr.shape, small_arr.dtype, sh_3d, preallocate=False)
    sp_c = collectives.allocate_q_host_spill(small_arr.shape, small_arr.dtype, sh_3d, preallocate=False)
    with collectives.AsyncQHostWriter() as w:
        w.submit(sp_a, 0, collectives.device_put_process_local(small_arr[0:1], sh_3d),
                 delete=True, overlap=True, flush_prior=False)
        assert len(w._pending) == 1
        # Submitting second 256 B tensor would hit 512 B > 400 B -> must flush first!
        w.submit(sp_b, 0, collectives.device_put_process_local(small_arr[1:2], sh_3d),
                 delete=True, overlap=True, flush_prior=False)
        assert flush_count[0] == 1 and len(w._pending) == 1
        w.submit(sp_c, 0, collectives.device_put_process_local(small_arr[2:3], sh_3d),
                 delete=True, overlap=True, flush_prior=False)
        assert flush_count[0] == 2 and len(w._pending) == 1
    assert flush_count[0] == 3
    for idx_sp, sp_x in enumerate((sp_a, sp_b, sp_c)):
        for buf in sp_x.q_shards[0].values():
            assert buf.flags.writeable and buf.flags.c_contiguous
        np.testing.assert_array_equal(
            np.asarray(collectives.slice_host_spill(sp_x, 0, 1)), small_arr[idx_sp:idx_sp + 1],
        )


def test_w27e_2b_isdf_fitting_cct_factor_bytes_uses_1q_peak_when_b_host_staged():
    """Verify isdf_fitting prices ~5*M (not 3.5*Q*M) when b_host_staged=True."""
    from gw import isdf_fitting
    from gw.gw_init import should_spill_parent_psi_during_cct

    # Concrete MoS2 8x8 50 Ry scenario (N_mu=45,120, P=16, Q=5, B=63.4 GB):
    # M = (45120/4)^2 * 16 = 2.04 GB; psi_G = 14 GB; faces = 5 GB.
    # b_host_staged=False -> 3.5*Q*M = 35.7 GB -> 14 + 35.7 + 5 = 54.7 > 47.55 GB (spills).
    # b_host_staged=True  -> 5.0*M   = 10.2 GB -> 14 + 10.2 + 5 = 29.2 <= 47.55 GB (no spill!).
    m_bytes = float((45120 // 4) ** 2 * 16)
    old_cct = isdf_fitting._cct_factor_peak_bytes(
        5, 45120, 4, 4, (0,), b_host_staged=False,
    )
    new_cct = isdf_fitting._cct_factor_peak_bytes(
        5, 45120, 4, 4, (0,), b_host_staged=True,
    )
    assert old_cct == pytest.approx(3.5 * 5 * m_bytes)
    assert new_cct == pytest.approx(5.0 * m_bytes)
    assert should_spill_parent_psi_during_cct(14e9, old_cct, 5e9, 63.4e9, backend="CUDA") is True
    assert should_spill_parent_psi_during_cct(14e9, new_cct, 5e9, 63.4e9, backend="CUDA") is False

    # Transverse + charge channels still price the full-q resident transverse vertices!
    trans_cct = isdf_fitting._cct_factor_peak_bytes(
        5, 45120, 4, 4, (0, 1, 2, 3), b_host_staged=True,
    )
    assert trans_cct == pytest.approx(5.5 * 5 * m_bytes)


# ---------------------------------------------------------------------------
# 3. Route-G planner: 80 Ry 86k Tier-2 cliff elimination & 4x4 src_cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("psi_ngk,ngkmax", [
    (500_000, 70_000),
    (725_000, 70_000),
    (500_000, 100_000),
    (725_000, 100_000),
])
def test_w27e_3_route_g_80ry_86k_no_tier2_cliff_and_4x4_src_cap(psi_ngk, ngkmax):
    from gw.gflat_memory_model import plan_zeta_route_g

    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    meta_86k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=86912, n_rmu_padded=86912, fft_grid=(160, 160, 160),
    )
    plan = plan_zeta_route_g(
        meta=meta_86k,
        mesh_xy=mesh16,
        n_q_selected=5,
        ngkmax=ngkmax,
        psi_ngkmax=psi_ngk,
        fit_nb=20032,
        fit_nb_left=1216,
        n_col=2500,
        n_s=110,
        budget_gb=63.4,
        psi_face_bytes=2.0 * 16.0 * 5 * 20032 * 86912 / 16.0,
        n_parent=5,
        orbit_width=4,
        factor_on_face=True,
        host_budget_bytes=102.4e9,
        backend="CUDA",
    )
    # Must NEVER pick (Tier-2 'host', b_host_staged=False) cliff!
    assert not (plan.source == "host" and plan.b_host_staged is False)
    assert plan.source == "host_passes"
    assert plan.b_host_staged is True
    assert plan.n_batch <= 35
    assert plan.hwm_bytes <= 0.90 * plan.budget_bytes
    h2d_tb = plan.transfer.get("psi(G) H2D stream", 0.0) / 1e12
    assert h2d_tb <= 2.5, f"Expected <= 2.5 TB H2D at psi_ngk={psi_ngk}, got {h2d_tb:.2f} TB"

    # Also verify 4x4 MoS2 @ 3.2 GB cuts n_batch from ~94 to ~44-50 with hwm <= 0.90 * B
    mesh4 = SimpleNamespace(shape={"x": 2, "y": 2}, size=4)
    meta_4x4 = SimpleNamespace(
        nk_tot=16, nspinor=1, n_rmu=11280, n_rmu_padded=11280, fft_grid=(64, 64, 128),
    )
    p4 = plan_zeta_route_g(
        meta=meta_4x4,
        mesh_xy=mesh4,
        n_q_selected=5,
        ngkmax=40_000,
        psi_ngkmax=80_000,
        fit_nb=1264,
        fit_nb_left=304,
        n_col=1200,
        n_s=80,
        budget_gb=3.2,
        psi_face_bytes=2.0 * 16.0 * 5 * 1264 * 11280 / 4.0,
        n_parent=5,
        orbit_width=4,
        factor_on_face=True,
        host_budget_bytes=51.2e9,
        backend="CUDA",
    )
    assert p4.source == "host"
    assert p4.b_host_staged is True
    assert p4.n_batch <= 50, f"Expected 4x4 @ 3.2 GB n_batch <= 50, got {p4.n_batch}"
    assert p4.hwm_bytes <= 0.90 * p4.budget_bytes


# ---------------------------------------------------------------------------
# 4. RouteGHostPipeline 1-thread double-buffered async H2D parity & cleanup
# ---------------------------------------------------------------------------


def test_w27e_4_route_g_host_pipeline_threaded_h2d_parity_and_exception_cleanup(monkeypatch):
    from common.collectives import device_put_process_local
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from common.wfn_transforms import psi_cylinder_tables
    from gw.isdf_fitting import route_g_sample_operands
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis
    from symmetry_maps import q_negation_index
    from tests.unit.test_unit_w24_route_g_streaming import _build_periodic_route_g_fixture

    mesh = _mesh2x2()
    kgrid = (3, 2, 1)  # nk_ibz = 4 -> exercises multi-p0 (n_pc=1, 4 chunks) + 2-phase nb_l_split
    fx = _build_periodic_route_g_fixture(
        mesh, ns=2, nb_tot=12, nb_l=4, with_sym=True, kgrid=kgrid, seed=27504,
    )
    p_dev = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=None, placement="device", k_domain="ibz", print_fn=lambda *_a: None,
    )
    p_host = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=None, placement="host", store_conj=True, k_domain="ibz",
        print_fn=lambda *_a: None,
    )

    P_ = 4
    rep = NamedSharding(mesh, P())
    rank_sh = NamedSharding(mesh, P(("x", "y")))
    fft_grid = fx.meta.fft_grid
    axis = int(np.argmax(fft_grid))
    Q = int(fx.q_sel_ibz.shape[0])
    ngk = int(fx.g_sphere.shape[0])
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(ngk, P_, name="g")
    cyl = psi_cylinder_tables(fx.wfn.box_index(k="full_bz"), fft_grid, axis, ngkmax=ngk)
    zt = zmb.zeta_plane_tables(fx.gvec_comp_ibz, fx.ngk_per_q_ibz, fft_grid, axis, g_axis)
    plane_from_col = np.asarray(jax.device_get(cyl[2]))
    sphere_par = np.asarray(jax.device_get(p_dev.sphere_index), dtype=np.int64)
    g3_np, x_cent = route_g_sample_operands(sphere_par, fft_grid, fx.cidx, fx.k_unfold_plan.lattice)
    g3 = jax.make_array_from_callback(
        g3_np.shape, NamedSharding(mesh, P(None, ("x", "y"), None)), lambda idx: g3_np[idx],
    )
    pslot, phase, anti = zmb.typed_child_G_tables(
        fx.k_unfold_plan, fft_grid=fft_grid, lattice=fx.k_unfold_plan.lattice,
        sphere_par=sphere_par, gvec_child=fx.wfn.gvecs(k="full_bz"),
        ngk_child=fx.wfn.ngk_valid(k="full_bz"), k_child=fx.k_full,
    )
    unf = tuple(device_put_process_local(np.asarray(a), rep) for a in (
        np.asarray(fx.k_unfold_plan.irr_idx, np.int32),
        np.asarray(fx.k_unfold_plan.sym_idx, np.int32), anti,
        np.asarray(fx.k_unfold_plan.spin_action_full, np.complex128), pslot, phase, fx.k_full,
    ))
    tabs = (
        tuple(device_put_process_local(np.asarray(a), rep) for a in cyl[:2]),
        tuple(device_put_process_local(a, rep) for a in zt),
    )
    mb = zmb.best_owner_orbit_batches(fx.k_unfold_plan, fx.meta.n_rmu_padded, P_, c_max=4)
    canon = np.asarray(fx.k_unfold_plan.layout.axis.packed_to_canonical)
    slots = mb.mu[0]
    live = (slots >= 0).astype(np.float64)
    xmu = x_cent[canon[np.clip(slots, 0, None)]] * live[:, None]
    lt = tuple(
        jax.make_array_from_callback(a.shape, rank_sh, lambda i, a=a: a[i])
        for a in (mb.left_perm[0], mb.left_L[0])
    )
    kvecs_d = device_put_process_local(fx.k_ibz, rep)
    xmu_d = device_put_process_local(xmu, rep)
    live_d = device_put_process_local(live, rep)
    d_own_sh = NamedSharding(mesh, P(None, None, ("x", "y"), None, None))
    n_par, nb_p, _, ngk_c = p_dev.global_shape(mesh)
    ngk_l = ngk_c // P_
    cbar = jnp.conj(p_dev.psi_G)
    q_neg = q_negation_index(kgrid)
    v_terms = (current_fit_terms(0, None),)

    wl = np.array([1.0 if i < 4 else 0.0 for i in range(nb_p)], dtype=np.float64)
    wr = np.ones((nb_p,), dtype=np.float64)
    wl_d = device_put_process_local(wl, rep)
    wr_d = device_put_process_local(wr, rep)

    pk = zmb.make_route_g_planes_kernel(
        mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=2, b=int(mb.b),
        q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg, qvec_frac=fx.q_frac_ibz,
        n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
        plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
        vertices=(0,), c_out=int(mb.c), n_blk=1,
        vertex_terms=v_terms, equal_windows=False, zc_static=zt[0],
    )
    d_abs = jax.ShapeDtypeStruct(
        (n_par, 2, P_ * 2 * int(mb.c), 2, ngk_c + 1), jnp.complex128, sharding=d_own_sh,
    )
    planes_ex = pk.lower(d_abs, kvecs_d, *tabs, unf, lt).compile()

    try:
        # A) Parity vs resident kernel + verify _put_chunk runs on ONE persistent producer
        #    thread reused across consecutive batches, then tears down cleanly on pipe.close().
        pipe = zmb.RouteGHostPipeline(
            mesh=mesh, fft_grid=fft_grid, ns=2, b=int(mb.b), n_src=n_par, n_pc=1,
            ngk_l=ngk_l, nb_l_tot=nb_p, planes_ex=planes_ex,
            equal_windows=False, nb_l_split=4, nb_chunk=2,
        )
        main_tid = threading.get_ident()
        put_tids: set[int] = set()
        put_names: set[str] = set()
        orig_put = pipe._put_chunk

        def _spy_put(*args, **kwargs):
            put_tids.add(threading.get_ident())
            put_names.add(threading.current_thread().name)
            return orig_put(*args, **kwargs)

        monkeypatch.setattr(pipe, "_put_chunk", _spy_put)
        out_pipe = pipe.run_batch(
            p_host.host_tiles, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf, lt,
        )
        assert pipe._active_executor is None
        first_exec = pipe._executor
        assert first_exec is not None, "Expected persistent FIFO SerialLane to stay alive across batches"
        assert any(t.name.startswith("lorrax-io-lane") and t.is_alive() for t in threading.enumerate())
        assert put_tids and main_tid not in put_tids, (
            f"Expected off-main-thread H2D producer on shared IO lane; got {put_tids} vs main {main_tid}"
        )
        assert all(n.startswith("lorrax-io-lane") for n in put_names), f"unexpected worker threads: {put_names}"

        # Second batch must reuse the exact same persistent SerialLane without spawning bespoke threads.
        out_pipe_2 = pipe.run_batch(
            p_host.host_tiles, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf, lt,
        )
        assert pipe._active_executor is None
        assert pipe._executor is first_exec
        assert main_tid not in put_tids
        np.testing.assert_array_equal(np.asarray(out_pipe_2[0]), np.asarray(out_pipe[0]))

        # Closing the pipeline drains & clears the SerialLane cleanly.
        pipe.close()
        assert pipe._executor is None
        assert not first_exec._running and not first_exec._queue

        ref_k = zmb.make_route_g_kernel(
            mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=2, b=int(mb.b),
            q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg, qvec_frac=fx.q_frac_ibz,
            n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
            plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
            vertices=(0,), c_out=int(mb.c), n_blk=1, n_pc=1, nb_chunk=2,
            vertex_terms=v_terms, equal_windows=False, zc_static=zt[0], nb_l_split=4,
        )
        out_ref = ref_k(cbar, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf, lt)
        np.testing.assert_allclose(np.asarray(out_pipe[0]), np.asarray(out_ref[0]), rtol=1e-12, atol=1e-12)

        # B) Exception inside _put_chunk -> persistent executor shuts down immediately (no leaked threads)
        call_n = [0]

        def _boom_put(*args, **kwargs):
            call_n[0] += 1
            if call_n[0] == 3:
                raise RuntimeError("injected producer H2D failure")
            return orig_put(*args, **kwargs)

        monkeypatch.setattr(pipe, "_put_chunk", _boom_put)
        with pytest.raises(RuntimeError, match="injected producer H2D failure"):
            pipe.run_batch(
                p_host.host_tiles, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf, lt,
            )
        assert pipe._active_executor is None
        assert pipe._executor is None
        assert not any(t.name.startswith("route_g_h2d") and t.is_alive() for t in threading.enumerate())

        # C) Exception inside step_ex -> in-flight nxt_fut drained & executor shuts down immediately
        monkeypatch.setattr(pipe, "_put_chunk", orig_put)
        orig_get_step = pipe._get_step_ex
        step_calls = [0]

        def _boom_get_step(*args, **kwargs):
            ex = orig_get_step(*args, **kwargs)

            def _wrapped(*s_args, **s_kw):
                step_calls[0] += 1
                if step_calls[0] == 2:
                    raise RuntimeError("injected step_ex failure")
                return ex(*s_args, **s_kw)

            return _wrapped

        monkeypatch.setattr(pipe, "_get_step_ex", _boom_get_step)
        with pytest.raises(RuntimeError, match="injected step_ex failure"):
            pipe.run_batch(
                p_host.host_tiles, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf, lt,
            )
        assert pipe._active_executor is None
        assert pipe._executor is None
        assert not any(t.name.startswith("route_g_h2d") and t.is_alive() for t in threading.enumerate())
        pipe.close()
    finally:
        p_host.release()


# ---------------------------------------------------------------------------
# 5. _parallel_copy_2d, reusable staging buf, 2-strip subtile, core col-scatter
# ---------------------------------------------------------------------------


def test_w27e_5_parallel_copy_reusable_stage_2strip_subtile_and_cct_scatter_p4(monkeypatch):
    from common import collectives
    from isdf import core as isdf_core

    rng = np.random.default_rng(27505)

    # A) _parallel_copy_2d: N-D copy/conj (2D & 4D with small axis 0), contiguous runs & scattered cols
    src_2d = _rand_c128(rng, (67, 53))
    dst_2d = np.empty_like(src_2d)
    collectives._parallel_copy_2d(dst_2d, src_2d, conj=False, min_bytes=1, max_workers=4)
    np.testing.assert_array_equal(dst_2d, src_2d)

    dst_2d_conj = np.empty_like(src_2d)
    collectives._parallel_copy_2d(dst_2d_conj, src_2d, conj=True, min_bytes=1, max_workers=4)
    np.testing.assert_array_equal(dst_2d_conj, np.conj(src_2d))

    # 4D psi_G-like with nk=1 (splits across axis 1) and strided dst slice
    src_4d = _rand_c128(rng, (1, 25, 2, 31))
    dst_4d_full = np.zeros((1, 40, 2, 31), dtype=np.complex128)
    collectives._parallel_copy_2d(dst_4d_full[:, 5:30], src_4d, conj=True, min_bytes=1, max_workers=4)
    np.testing.assert_array_equal(dst_4d_full[:, 5:30], np.conj(src_4d))

    # Contiguous-run column scatter (orbit-block pattern)
    src_cols_runs = np.arange(24, dtype=np.int64)
    dst_cols_runs = np.concatenate([
        np.arange(3, 11), np.arange(20, 28), np.arange(35, 43),
    ]).astype(np.int64)
    dst_sc_runs = np.zeros((67, 53), dtype=np.complex128)
    ref_sc_runs = np.zeros_like(dst_sc_runs)
    ref_sc_runs[:, dst_cols_runs] = src_2d[:, src_cols_runs]
    collectives._parallel_copy_2d(
        dst_sc_runs, src_2d, src_cols=src_cols_runs, dst_cols=dst_cols_runs,
        min_bytes=1, max_workers=4,
    )
    np.testing.assert_array_equal(dst_sc_runs, ref_sc_runs)

    # Fully scattered (non-adjacent) column scatter
    perm_dst = rng.permutation(53)[:29].astype(np.int64)
    perm_src = rng.permutation(53)[:29].astype(np.int64)
    dst_sc_rand = np.zeros((67, 53), dtype=np.complex128)
    ref_sc_rand = np.zeros_like(dst_sc_rand)
    ref_sc_rand[:, perm_dst] = src_2d[:, perm_src]
    collectives._parallel_copy_2d(
        dst_sc_rand, src_2d, src_cols=perm_src, dst_cols=perm_dst,
        min_bytes=1, max_workers=4,
    )
    np.testing.assert_array_equal(dst_sc_rand, ref_sc_rand)

    # B) _checkout_reusable_stage_buf reuses same underlying buffer & clears via runtime.release_stage_caches()
    collectives.clear_collectives_staging_cache()
    with collectives._checkout_reusable_stage_buf((1, 8, 8), np.complex128, slot=0) as b0:
        b0_ptr = b0.ctypes.data
        with collectives._checkout_reusable_stage_buf((1, 8, 8), np.complex128, slot=1) as b1:
            assert b0_ptr != b1.ctypes.data
    with collectives._checkout_reusable_stage_buf((1, 4, 4), np.complex128, slot=0) as b0_again:
        assert b0_again.ctypes.data == b0_ptr
    assert len(collectives._REUSABLE_STAGE_BUF) == 2
    invoked = runtime.release_stage_caches()
    assert "common.collectives.clear_collectives_staging_cache" in invoked
    assert len(collectives._REUSABLE_STAGE_BUF) == 0

    # C) 2-strip double-buffered stream_q_host_subtile_4d + write_q_host_subtile bit-exact
    mesh = _mesh2x2()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    nq, loc_r, loc_c = 4, 11, 9
    full = _rand_c128(rng, (nq, px * loc_r, py * loc_c))
    spill = collectives.allocate_q_host_spill(full.shape, full.dtype, sh_3d, preallocate=True)

    # Cap at 512 B -> strip_cap = 256 B -> forces multi-strip 2-strip double-buffering
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", 512)
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", 512)
    monkeypatch.setattr(collectives, "_is_cpu_devices", lambda _d: False)
    monkeypatch.setattr(collectives, "_is_cpu_array", lambda _a: False)

    h2d_sizes: list[int] = []
    orig_put = collectives.put_local_device_shards

    def _spy_put(gshape, shd, pairs):
        for _, buf in pairs:
            h2d_sizes.append(int(np.asarray(buf).nbytes))
        return orig_put(gshape, shd, pairs)

    monkeypatch.setattr(collectives, "put_local_device_shards", _spy_put)

    # Write full tensor via write_q_host_subtile in 2x2 tiles with halos
    for rs, rlo, rhi in [(0, 0, 6), (5, 1, 6)]:
        for cs, clo, chi in [(0, 0, 5), (4, 1, 5)]:
            tile = np.full((nq, px * 6, py * 5), np.nan, dtype=np.complex128)
            for ix in range(px):
                for iy in range(py):
                    tile[:, ix * 6 + rlo:ix * 6 + rhi, iy * 5 + clo:iy * 5 + chi] = full[
                        :,
                        ix * loc_r + rs + rlo:ix * loc_r + rs + rhi,
                        iy * loc_c + cs + clo:iy * loc_c + cs + chi,
                    ]
            collectives.write_q_host_subtile(
                spill, collectives.device_put_process_local(tile, sh_3d),
                rs, rlo, rhi, cs, clo, chi, delete=True,
            )

    # Stream non-contiguous 2D sub-tile [2:9, 2:7] (uses _get_reusable_stage_buf + _parallel_copy_2d)
    sub_4d = collectives.stream_q_host_subtile_4d(spill, 2, 7, 2, 5, sh_4d, consume=True)
    assert len(h2d_sizes) >= nq * 2
    assert max(h2d_sizes) <= 256
    assert all(slot is None for slot in spill.q_shards)
    got = np.asarray(sub_4d)[0]
    exp = np.empty_like(got)
    for ix in range(px):
        for iy in range(py):
            exp[:, ix * 7:(ix + 1) * 7, iy * 5:(iy + 1) * 5] = full[
                :, ix * loc_r + 2:ix * loc_r + 9, iy * loc_c + 2:iy * loc_c + 7,
            ]
    np.testing.assert_array_equal(got, exp)
    sub_4d.delete()

    # D) isdf.core._write_cct_tile_to_q_host_spill non-contiguous threaded col-scatter (GPU strip path)
    ml, nl, width = 13, 12, 5
    C_host = collectives.allocate_q_host_spill(
        (nq, px * ml, py * nl), np.complex128, sh_3d, preallocate=True,
    )
    for q in range(nq):
        for buf in C_host.q_shards[q].values():
            buf[...] = 0.0
    dev_coords = {
        dev: (int(idx[0]), int(idx[1]))
        for idx, dev in np.ndenumerate(np.asarray(mesh.devices))
    }
    # Deliberately non-contiguous column indices with -1 padding in each y-rank!
    mu_tiles_beta = np.array([
        [9, 2, 11, 5, -1],          # y=0: local cols [9, 2, 11, 5]
        [12 + 7, 12 + 1, 12 + 10, -1, 12 + 3],  # y=1: local cols [7, 1, 10, 3] with interior -1!
    ], dtype=np.int32)
    u_np = _rand_c128(rng, (nq, px * ml, py * width))
    u_dev = collectives.device_put_process_local(u_np, sh_3d)
    isdf_core._write_cct_tile_to_q_host_spill(
        C_host, u_dev, mu_tiles_beta, dev_coords, nl, delete=True,
    )
    assert u_dev.is_deleted()

    # Build exact reference C_ref
    C_ref = np.zeros((nq, px * ml, py * nl), dtype=np.complex128)
    for ix in range(px):
        for iy in range(py):
            gcols = mu_tiles_beta[iy]
            for j_src, gcol in enumerate(gcols):
                if gcol >= 0:
                    C_ref[:, ix * ml:(ix + 1) * ml, gcol] = u_np[
                        :, ix * ml:(ix + 1) * ml, iy * width + j_src,
                    ]
    C_got = np.asarray(collectives.restore_q_host_spill(C_host, consume=True))
    np.testing.assert_array_equal(C_got, C_ref)
    collectives.clear_collectives_staging_cache()
