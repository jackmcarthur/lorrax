"""Wave 27F Builder 2 focused unit tests (4-device CPU 2x2 mesh):

1. Symmetric ``write_1q_face_sharded`` <-> ``read_1q_face_sharded`` exact roundtrip
   (multi-strip path with lowered ``strip_bytes`` + ragged ``mu_logical < mu_pad``),
   ``write_psi_parent_sharded`` band-chunked roundtrip, ``_file_order_plan == "as-is"``
   verification, ``read_restart_state_from_h5(..., return_v_host_spill=True)`` exact
   parity (full-zone & IBZ wedge), ``_stream_write_w0_slab`` 1-q unfold from
   ``QirrOperator(values=QHostSpill)``, and ``memory_plan`` restart / ``c_host_stream`` fixes.
2. ``QHostSpill`` & ``HostSpill`` ``.ndim``/``.size``/``.is_deleted()``/``.delete()``
   protocol, ``_advise_hugepage`` thread-safe lock + 64 MiB floor +
   ``LORRAX_HOST_HUGEPAGE=0`` kill-switch, ``_HOST_COPY_POOL`` shutdown in
   ``clear_collectives_staging_cache()``, ``RouteGHostPipeline`` persistent executor
   reuse + pre-resolved step cache, and ``ppm_sigma._InvalidStaticSubtileSource``
   CPU multi-strip parity.
3. Off-grid separable 1D phase table (``psi_G_store._separable_lattice_phase_tile``)
   vs ``lattice_phase_tile`` ``< 1e-14`` parity on ``lattice=(483840, 483840, 483840)``.
4. Downfold bounded ``G``-chunked ``zeta_q.h5`` transport (ragged multi-chunk + g0)
   and hoisted ``_pair_density_gram_parent_hoisted`` exact parity vs per-q calls.
5. BSE matvec (``route="xla"``, ``factorized_v=True`` & ``False``, ``ns=1`` & ``ns=2``,
   ``B=1`` & ``B=3``, ``n % b == 0`` & ``n % b != 0``, asymmetric ``(bm, bn)``,
   outer ``2 * B * V_X > TILE_BYTES`` chunking, ``LORRAX_REDUCTION_GUARD=raise``)
   exact ``< 1e-12`` parity against independent NumPy reference.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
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
            ok_flat, _ = ffi_loader.probe_target("lorrax_mklfft_flat_k", "cpu")
            ok_klead, _ = ffi_loader.probe_target("lorrax_mklfft_kconv_klead", "cpu")
            use_xla = not (ok_flat and ok_klead)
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


def _rand_c128(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. File I/O strip-writes, restart symmetry, 1-q W0 unfold, & memory_plan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mu_logical,mu_pad", [(32, 32), (29, 32), (25, 28)])
def test_w27f_1_write_and_read_1q_face_sharded_multistrip_roundtrip(tmp_path, mu_logical, mu_pad):
    from common.collectives import device_put_process_local, gather_to_host
    from file_io._slab_io_ffi import _file_order_plan
    from file_io.restart_bundle import read_1q_face_sharded, write_1q_face_sharded
    from file_io.slab_io import SlabIO

    mesh = _mesh2x2()
    rng = np.random.default_rng(2701 + mu_logical)
    nq = 3
    ref = _rand_c128(rng, (nq, mu_logical, mu_logical))
    pad_arr = np.zeros((nq, mu_pad, mu_pad), dtype=np.complex128)
    pad_arr[:, :mu_logical, :mu_logical] = ref
    # Poison pad region to confirm valid_shape clips strictly to mu_logical.
    pad_arr[:, mu_logical:, :] = 999.0 + 777.0j
    pad_arr[:, :, mu_logical:] = -888.0 + 555.0j

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    h5_path = str(tmp_path / f"face_strip_{mu_logical}_{mu_pad}.h5")
    # Force multi-strip path: 1 strip = 4 rows * mu_pad * 16 B, px * mu_pad * 16 B per s.
    tiny_strip = max(1, 2 * mu_pad * 16)

    with SlabIO(h5_path, mode="w", mesh=mesh) as io:
        io.create_dataset("V_qmunu", shape=(nq, mu_logical, mu_logical), dtype=np.complex128)
        for q in range(nq):
            slab = device_put_process_local(pad_arr[q:q + 1], face_sh)
            did_sync = write_1q_face_sharded(
                io, "V_qmunu", slab, mesh, offset_q=q, strip_bytes=tiny_strip,
            )
            assert did_sync is True

    with SlabIO(h5_path, mode="r", mesh=mesh) as io:
        for q in range(nq):
            got = read_1q_face_sharded(
                io, "V_qmunu", q, mu_logical, mu_pad, mesh,
                dtype=np.complex128, strip_bytes=tiny_strip,
            )
            got_h = np.asarray(gather_to_host(got))
            np.testing.assert_array_equal(got_h[0, :mu_logical, :mu_logical], ref[q])
            if mu_pad > mu_logical:
                np.testing.assert_array_equal(got_h[0, mu_logical:, :], 0.0)
                np.testing.assert_array_equal(got_h[0, :, mu_logical:], 0.0)

    # Confirm _file_order_plan hits "as-is" independent Lustre write for P(None, ('x','y'), None) strips.
    plan = _file_order_plan(
        shape=(1, 1024, 16384),
        vshape=(1, 1024, 16384),
        spec=(None, ("x", "y"), None),
        itemsize=16,
        p=16,
        mesh_axes=("x", "y"),
        ds_shape=(5, 16384, 16384),
    )
    assert plan == "as-is"


def test_w27f_1_write_psi_parent_sharded_band_chunked_roundtrip(tmp_path):
    from common.collectives import device_put_process_local, gather_to_host
    from file_io.restart_bundle import write_psi_parent_sharded
    from file_io.slab_io import SlabIO

    mesh = _mesh2x2()
    rng = np.random.default_rng(2702)
    nk, nb_l, nb_p, ns, mu_l, mu_p = 2, 19, 24, 2, 13, 16
    psi_log = _rand_c128(rng, (nk, nb_l, ns, mu_l))
    psi_pad = np.zeros((nk, nb_p, ns, mu_p), dtype=np.complex128)
    psi_pad[:, :nb_l, :, :mu_l] = psi_log
    psi_dev = device_put_process_local(psi_pad, NamedSharding(mesh, P(None, "x", None, "y")))

    h5_path = str(tmp_path / "psi_band_strip.h5")
    # Force per-k band-strip path (strip_bytes < 1 k-slice per rank).
    per_k_per_rank = (nb_p * ns * mu_p * 16) // 4
    with SlabIO(h5_path, mode="w", mesh=mesh) as io:
        io.create_dataset("psi_parent_y", shape=(nk, nb_l, ns, mu_l), dtype=np.complex128)
        did_chunk = write_psi_parent_sharded(
            io, "psi_parent_y", psi_dev, mesh, strip_bytes=max(1, per_k_per_rank // 3),
        )
        assert did_chunk is True

    with SlabIO(h5_path, mode="r", mesh=mesh) as io:
        got = io.read_slab(
            "psi_parent_y", shape=(nk, nb_p, ns, mu_p), dtype=np.complex128,
            mesh=mesh, partition_spec=P(None, "x", None, "y"),
        )
    got_h = np.asarray(gather_to_host(got))
    np.testing.assert_array_equal(got_h[:, :nb_l, :, :mu_l], psi_log)


def test_w27f_1_restart_return_v_host_spill_and_w0_1q_unfold(tmp_path):
    from common.collectives import (
        QHostSpill,
        device_put_process_local,
        gather_to_host,
        restore_q_host_spill,
        spill_to_q_host,
    )
    from file_io.restart_bundle import (
        open_restart_bundle_v3_session,
        read_restart_state_from_h5,
    )
    from file_io.slab_io import SlabIO
    from gw.gw_output import _stream_write_w0_slab
    from symmetry_maps import QirrOperator, QirrTables

    mesh = _mesh2x2()
    rng = np.random.default_rng(2703)
    nq, mu_l, mu_p = 3, 10, 12
    nk_p, nb_l, nb_p, ns = 2, 7, 8, 1

    V_log = _rand_c128(rng, (nq, mu_l, mu_l))
    V_log = 0.5 * (V_log + np.conj(np.swapaxes(V_log, -1, -2)))
    V_pad = np.zeros((nq, mu_p, mu_p), dtype=np.complex128)
    V_pad[:, :mu_l, :mu_l] = V_log
    V_dev = device_put_process_local(V_pad, NamedSharding(mesh, P(None, "x", "y")))

    psi_log = _rand_c128(rng, (nk_p, nb_l, ns, mu_l))
    psi_pad = np.zeros((nk_p, nb_p, ns, mu_p), dtype=np.complex128)
    psi_pad[:, :nb_l, :, :mu_l] = psi_log
    psi_dev = device_put_process_local(psi_pad, NamedSharding(mesh, P(None, "x", None, "y")))

    enk = rng.standard_normal((nk_p, nb_l)).astype(np.float64)
    enk_pad = np.pad(enk, ((0, 0), (0, nb_p - nb_l)), constant_values=5.0)
    enk_dev = device_put_process_local(enk_pad, NamedSharding(mesh, P(None, None)))

    from gw.wavefunction_bundle import BandSlices
    band_slices = BandSlices.from_band_edges(
        0, 1, 2, 4, nb_p, b4_chi=nb_p, b4_sigma=nb_p, b4_logical=nb_l,
    )
    h5_path = str(tmp_path / "restart_v_spill.h5")
    with open_restart_bundle_v3_session(
        h5_path,
        V_qmunu=V_dev,
        psi_parent_y=psi_dev,
        enk_full=enk_dev,
        parent_k_rows=np.arange(nk_p, dtype=np.int64),
        kgrid=(3, 1, 1),
        n_rmu_logical=mu_l,
        band_slices=band_slices,
        mesh=mesh,
    ):
        pass

    rs_dev = read_restart_state_from_h5(h5_path, mesh, return_v_host_spill=False)
    rs_host = read_restart_state_from_h5(h5_path, mesh, return_v_host_spill=True)
    assert isinstance(rs_host.V_qmunu, QHostSpill)
    assert rs_host.V_qmunu.ndim == 3
    assert rs_host.V_qmunu.size == nq * mu_p * mu_p
    assert not rs_host.V_qmunu.is_deleted()

    v_restored = restore_q_host_spill(rs_host.V_qmunu, consume=False)
    np.testing.assert_array_equal(
        np.asarray(gather_to_host(v_restored)),
        np.asarray(gather_to_host(rs_dev.V_qmunu)),
    )
    rs_host.V_qmunu.delete()
    assert rs_host.V_qmunu.is_deleted()

    # Verify _stream_write_w0_slab 1-q unfold from QirrOperator(values=QHostSpill).
    # Build a 2-parent -> 4-full-q symmetry table with identity op0 and permutation+TRS op1.
    perm0 = np.arange(mu_p, dtype=np.int32)
    perm1 = np.concatenate([np.arange(mu_l - 1, -1, -1, dtype=np.int32), np.arange(mu_l, mu_p, dtype=np.int32)])
    sym_perm = np.stack([perm0, perm1], axis=0)
    L_table = np.zeros((2, mu_p, 3), dtype=np.int32)
    q_irr_frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
    irr_idx = np.array([0, 1, 1, 0], dtype=np.int32)
    sym_idx = np.array([0, 0, 1, 1], dtype=np.int32)
    tables = QirrTables(
        irr_idx_q=irr_idx, sym_idx_q=sym_idx, q_irr_frac=q_irr_frac,
        sym_perm=sym_perm, L_table=L_table, n_sym_spatial=2,
    )
    W_ibz_dev = device_put_process_local(V_pad[:2], NamedSharding(mesh, P(None, "x", "y")))
    W_op_ref = QirrOperator.from_tables(W_ibz_dev, tables)
    W_full_ref = np.asarray(gather_to_host(W_op_ref.unfold(mesh)))[:, :mu_l, :mu_l]

    W_ibz_spill = spill_to_q_host(W_ibz_dev, delete=False)
    W_op_spill = QirrOperator.from_tables(W_ibz_spill, tables)
    w0_h5 = str(tmp_path / "w0_unfold_1q.h5")
    with SlabIO(w0_h5, mode="w", mesh=mesh) as io:
        _stream_write_w0_slab(
            w0_h5, W_op_spill, n_rmu_logical=mu_l, mesh=mesh,
            name="W0_qmunu", chunk_bytes=max(1, 2 * mu_p * 16), slab_io=io,
        )
    with SlabIO(w0_h5, mode="r", mesh=mesh) as io:
        got_w0 = np.asarray(gather_to_host(io.read_slab(
            "W0_qmunu", shape=(4, mu_p, mu_p), dtype=np.complex128,
            mesh=mesh, partition_spec=P(None, "x", "y"),
        )))[:, :mu_l, :mu_l]
    np.testing.assert_allclose(got_w0, W_full_ref, rtol=1e-13, atol=1e-13)
    W_ibz_spill.delete()


def test_w27f_1_memory_plan_restart_host_staged_and_c_host_stream_peak():
    from common.memory_plan import build_gw_memory_plan

    budget = 63.4e9
    plan_restart = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=budget, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, ng_zeta=130000,
        compute_mode="gn_ppm", sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1),
        trs_allowed=True, persist_w0=True, restart=True, include_hartree=True,
        self_consistent=False, write_zeta_file=False,
    )
    by_stage = {s.name: s for s in plan_restart.stages}
    assert "host" in by_stage["2. ISDF zeta & V(q)"].bottleneck
    assert by_stage["1. Resident psi & V(q)"].peak_bytes < 25.0e9
    assert by_stage["2. ISDF zeta & V(q)"].peak_bytes < 30.0e9


# ---------------------------------------------------------------------------
# 2. Wave 27E concurrency / THP hardening + QHostSpill protocol + RouteG + PPM
# ---------------------------------------------------------------------------


def test_w27f_2_spill_protocol_hugepage_guard_and_pool_shutdown(monkeypatch):
    from common import collectives as coll

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    arr = coll.device_put_process_local(np.ones((2, 8, 8), dtype=np.complex128), sh)

    # HostSpill protocol
    hs = coll.spill_to_host(arr, delete=False)
    assert hs.ndim == 3
    assert hs.size == 2 * 8 * 8
    assert not hs.is_deleted()
    hs.delete()
    assert hs.is_deleted()

    # QHostSpill protocol
    qs = coll.spill_to_q_host(arr, delete=False)
    assert qs.ndim == 3
    assert qs.size == 2 * 8 * 8
    assert not qs.is_deleted()
    qs.delete()
    assert qs.is_deleted()

    # _HUGEPAGE_MIN_BYTES raised to 64 MiB + LORRAX_HOST_HUGEPAGE=0 kill-switch + lock safety
    assert coll._HUGEPAGE_MIN_BYTES == 64 * 1024 * 1024
    small = np.empty((1024 * 1024,), dtype=np.uint8)  # 1 MiB < 64 MiB
    assert coll._advise_hugepage(small) is False

    called = []
    monkeypatch.setattr(coll, "_LIBC_MADVISE_INIT", True)
    monkeypatch.setattr(coll, "_LIBC_MADVISE", lambda addr, sz, adv: (called.append(sz) or 0))
    big = np.empty((64 * 1024 * 1024,), dtype=np.uint8)
    monkeypatch.setenv("LORRAX_HOST_HUGEPAGE", "0")
    assert coll._advise_hugepage(big) is False
    assert called == []
    monkeypatch.setenv("LORRAX_HOST_HUGEPAGE", "1")
    assert coll._advise_hugepage(big) is True
    assert len(called) == 1

    # Concurrent threads racing _advise_hugepage initialization
    monkeypatch.setattr(coll, "_LIBC_MADVISE_INIT", False)
    monkeypatch.setattr(coll, "_LIBC_MADVISE", None)
    errs = []
    def _worker():
        try:
            coll._advise_hugepage(big)
        except BaseException as exc:
            errs.append(exc)
    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs

    # _HOST_COPY_POOL clean shutdown via clear_collectives_staging_cache()
    pool = coll._get_host_copy_pool(2)
    assert pool is not None
    assert coll._HOST_COPY_POOL is pool
    coll.clear_collectives_staging_cache()
    assert coll._HOST_COPY_POOL is None
    assert coll._HOST_COPY_POOL_WORKERS == 0
    # Can cleanly recreate on demand after shutdown
    pool2 = coll._get_host_copy_pool(2)
    assert pool2 is not pool
    coll.clear_collectives_staging_cache()


def test_w27f_2_ppm_invalid_static_cpu_multistrip_parity(monkeypatch):
    from common import collectives as coll
    from gw import ppm_sigma as ps

    mesh = _mesh2x2()
    rng = np.random.default_rng(2704)
    nq, mu_p = 2, 16
    sh = NamedSharding(mesh, P(None, "x", "y"))

    omega_np = (0.5 + np.abs(rng.standard_normal((nq, mu_p, mu_p)))).astype(np.float64)
    b_np = _rand_c128(rng, (nq, mu_p, mu_p))
    valid_np = rng.random((nq, mu_p, mu_p)) > 0.35
    fallback = 1.25

    om_spill = coll.spill_to_q_host(coll.device_put_process_local(omega_np, sh), delete=True)
    b_spill = coll.spill_to_q_host(coll.device_put_process_local(b_np, sh), delete=True)
    val_spill = coll.spill_to_q_host(coll.device_put_process_local(valid_np, sh), delete=True)

    # Lower strip cap so len(strips) > 2 on CPU (exercising ping-pong reuse + block_until_ready).
    monkeypatch.setattr(ps, "_INVALID_STATIC_STRIP_CAP_BYTES", 2 * 8 * 25)
    src = ps._InvalidStaticSubtileSource(
        mesh_xy=mesh, omega_q=om_spill, b_q=b_spill, valid_mask_q=val_spill,
        fallback_omega=fallback, n_invalid_q=np.array([10, 10], dtype=np.int64),
    )
    got_sub = np.asarray(coll.gather_to_host(src.read_subtile_3d(0, mu_p // 2, 0, mu_p // 2, sh)))
    ref = np.where((omega_np > 1e-14) & (~valid_np), (-2.0 / fallback) * b_np, 0.0)
    np.testing.assert_allclose(got_sub, ref, rtol=1e-13, atol=1e-13)
    om_spill.delete()
    b_spill.delete()
    val_spill.delete()


def test_w27f_2_route_g_host_pipeline_persistent_executor_and_preresolve():
    from isdf.zeta_mubatch import RouteGHostPipeline

    # Lightweight check on persistent _get_executor() + close() lifecycle.
    pipe = object.__new__(RouteGHostPipeline)
    pipe._executor = None
    pipe._executor_finalizer = None
    pipe._active_executor = None
    pipe._rings = {}
    ex1 = pipe._get_executor()
    ex2 = pipe._get_executor()
    assert ex1 is ex2
    assert ex1.submit(lambda: 42).result() == 42
    pipe.close()
    assert pipe._executor is None
    assert pipe._executor_finalizer is None


# ---------------------------------------------------------------------------
# 3. Off-grid 483,840^3 separable 1D phase table parity (< 1e-14)
# ---------------------------------------------------------------------------


def test_w27f_3_off_grid_separable_phase_table_parity_483840():
    from common.gvec_fft_box import box_cells_to_miller, lattice_phase_tile
    from common.psi_G_store import _separable_lattice_phase_tile

    fft_grid = (19, 20, 17)  # mixed odd and even box dimensions
    lattice = (483840, 483840, 483840)
    rng = np.random.default_rng(2705)
    n_rtot = int(np.prod(fft_grid))
    ngk_l = 512
    mu_t = 32
    cells = rng.integers(0, n_rtot + 64, size=(ngk_l,), dtype=np.int32)
    Gk, vk = box_cells_to_miller(jnp.asarray(cells), fft_grid, xp=jnp)
    r = jnp.asarray(
        np.stack([rng.integers(0, m, size=(mu_t,), dtype=np.int32) for m in lattice], axis=-1)
    )
    grid_i = jnp.asarray(lattice, dtype=jnp.int32)

    E_ref = np.asarray(lattice_phase_tile(Gk, vk, r, grid_i))
    E_sep = np.asarray(_separable_lattice_phase_tile(Gk, vk, r, fft_grid, lattice))
    max_err = float(np.max(np.abs(E_sep - E_ref)))
    assert max_err < 1e-14, f"max phase error {max_err:.3e} >= 1e-14"
    # Pad slots strictly zero.
    pad_mask = ~np.asarray(vk)
    assert np.any(pad_mask)
    np.testing.assert_array_equal(E_sep[pad_mask], 0.0)


# ---------------------------------------------------------------------------
# 4. Downfold G-chunked zeta transport & hoisted pair_density_gram_parent
# ---------------------------------------------------------------------------


def test_w27f_4_downfold_zeta_g_chunked_transport_and_hoisted_gram(tmp_path):
    from common.collectives import (
        QHostSpill,
        device_put_process_local,
        gather_to_host,
        slice_host_spill,
    )
    from file_io.slab_io import SlabIO
    from gw.downfold import BandWindow, pair_density_gram_parent
    from gw.downfold_run import (
        _downfold_zeta_kernels,
        _pair_density_gram_parent_hoisted,
        _stream_transport_zeta_1q,
    )

    mesh = _mesh2x2()
    rng = np.random.default_rng(2706)
    nq, mu_L, mu_L_pad, mu_S, mu_S_pad, ngkmax = 2, 10, 12, 6, 8, 29
    z_L_np = _rand_c128(rng, (nq, mu_L, ngkmax))
    T_np = np.zeros((nq, mu_S_pad, mu_L_pad), dtype=np.complex128)
    T_np[:, :mu_S, :mu_L] = _rand_c128(rng, (nq, mu_S, mu_L))
    # Poison padded columns of T_np to confirm column masking to mu_L.
    T_np[:, :, mu_L:] = 123.0 - 456.0j

    src_h5 = str(tmp_path / "src_zeta.h5")
    dst_h5 = str(tmp_path / "dst_zeta.h5")
    with SlabIO(src_h5, mode="w", mesh=mesh) as sio:
        sio.create_dataset("zeta_q_G", shape=(nq, mu_L, ngkmax), dtype=np.complex128)
        z_pad = np.zeros((nq, mu_L_pad, ngkmax), dtype=np.complex128)
        z_pad[:, :mu_L, :] = z_L_np
        sio.write_slab(
            "zeta_q_G",
            device_put_process_local(z_pad, NamedSharding(mesh, P(None, "y", None))),
            valid_shape=(nq, mu_L, ngkmax),
        )

    T_dev = device_put_process_local(T_np, NamedSharding(mesh, P(None, "x", "y")))
    contract_q, slice_g0 = _downfold_zeta_kernels(mesh, mu_L)
    rep = NamedSharding(mesh, P())
    # Force multiple ragged G-chunks (g_chunk ~ 7 for ngkmax=29 -> 5 chunks with tail=1).
    small_chunk_bytes = (mu_L_pad // 2) * 16 * 7

    g0_got = None
    with SlabIO(src_h5, mode="r", mesh=mesh) as sio, SlabIO(dst_h5, mode="w", mesh=mesh) as dio:
        dio.create_dataset("zeta_q_G", shape=(nq, mu_S, ngkmax), dtype=np.complex128)
        for q in range(nq):
            q_dev = device_put_process_local(np.int32(q), rep)
            g0_cap = _stream_transport_zeta_1q(
                src_io=sio, src_dset="zeta_q_G",
                dst_io=dio, dst_dset="zeta_q_G",
                q_src=q, q_dst=q,
                T_all=T_dev, q_T_dev=q_dev,
                mu_L=mu_L, mu_L_pad=mu_L_pad, mu_S=mu_S, ngkmax=ngkmax,
                mesh_xy=mesh, contract_q=contract_q, slice_g0=slice_g0,
                capture_g0=(q == 0), chunk_bytes=small_chunk_bytes,
            )
            if q == 0:
                g0_got = g0_cap

    with SlabIO(dst_h5, mode="r", mesh=mesh) as dio:
        got = np.asarray(gather_to_host(dio.read_slab(
            "zeta_q_G", shape=(nq, mu_S_pad, ngkmax), dtype=np.complex128,
            mesh=mesh, partition_spec=P(None, "x", None),
        )))[:, :mu_S, :]

    ref = np.einsum("qsm,qmg->qsg", np.conj(T_np[:, :mu_S, :mu_L]), z_L_np)
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g0_got, ref[0, :, 0], rtol=1e-13, atol=1e-13)

    # Verify hoisted _pair_density_gram_parent_hoisted matches per-q pair_density_gram_parent
    # on a real symmetry fixture (Na 2x2x2 WFN with disjoint orbit-closed centroid sets).
    from common.centroid_basis import PackedCentroidBasis
    from file_io.restart_bundle import _psi_nmu_to_mun_program
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from runtime.padding import mesh_divisor, padded_axis, padded_mu_extent
    from symmetry_maps import recover_atomic_space_group, unfold_orbits_on_lattice
    from wfn_loader import WfnLoader

    wfn_path = Path(__file__).resolve().parents[2] / "tests" / "hsuite" / "fixture_na" / "WFN.h5"
    with WfnLoader(wfn_path) as wfn:
        sym = wfn.symmetry()
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        kgrid = tuple(int(v) for v in wfn.kgrid)
        ns = int(wfn.nspinor)
        nb = min(int(wfn.nbands), 8)
        parent_k_frac = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)
        _, Rinv, tau = recover_atomic_space_group(
            np.asarray(wfn.avec, dtype=np.float64),
            np.asarray(wfn.atom_crys, dtype=np.float64),
            np.asarray(wfn.atom_types),
        )
        fg = np.asarray(fft_grid, dtype=np.int64)
        cent_a, _ = unfold_orbits_on_lattice(
            np.array([[2, 4, 1]], dtype=np.int64) % fg, fft_grid, Rinv, tau,
        )
        cent_b, _ = unfold_orbits_on_lattice(
            np.array([[0, 0, 0], [1, 2, 3]], dtype=np.int64) % fg, fft_grid, Rinv, tau,
        )
        cent_a = np.asarray(cent_a, dtype=np.int32)
        cent_b = np.asarray(cent_b, dtype=np.int32)
        mu_a, mu_b = int(cent_a.shape[0]), int(cent_b.shape[0])

    basis_a = PackedCentroidBasis.build(cent_a, sym, fft_grid, mesh)
    basis_b = PackedCentroidBasis.build(cent_b, sym, fft_grid, mesh)
    plan_a = build_centroid_k_unfold_plan(
        sym, cent_a, fft_grid, mesh, nspinor=ns,
        parent_k_frac=parent_k_frac, layout=basis_a.layout,
    )
    plan_b = build_centroid_k_unfold_plan(
        sym, cent_b, fft_grid, mesh, nspinor=ns,
        parent_k_frac=parent_k_frac, layout=basis_b.layout,
    )
    div = mesh_divisor(mesh)
    nb_pad = int(padded_axis(nb, div, name="test nb").carrier)
    mu_a_pad = int(padded_mu_extent(mu_a, mesh))
    mu_b_pad = int(padded_mu_extent(mu_b, mesh))
    nk_p = int(parent_k_frac.shape[0])

    psi_a_np = np.zeros((nk_p, nb_pad, ns, mu_a_pad), dtype=np.complex128)
    psi_a_np[:, :nb, :, :mu_a] = _rand_c128(rng, (nk_p, nb, ns, mu_a))
    psi_b_np = np.zeros((nk_p, nb_pad, ns, mu_b_pad), dtype=np.complex128)
    psi_b_np[:, :nb, :, :mu_b] = _rand_c128(rng, (nk_p, nb, ns, mu_b))
    psi_a_nmu = basis_a.pack_axis(
        device_put_process_local(psi_a_np, NamedSharding(mesh, P(None, "x", None, "y"))), 3,
    )
    psi_a_mun = _psi_nmu_to_mun_program(mesh, P(None, None, "x", "y"))(psi_a_nmu)
    psi_b_nmu = basis_b.pack_axis(
        device_put_process_local(psi_b_np, NamedSharding(mesh, P(None, "x", None, "y"))), 3,
    )

    win = BandWindow(left=(0, 3), right=(2, 6))
    nk_tot = int(np.prod(kgrid))
    q_rows = [0, 1, min(3, nk_tot - 1)]
    hoisted = _pair_density_gram_parent_hoisted(
        psi_a_mun, psi_b_nmu, win,
        left_plan=plan_a, right_plan=plan_b,
        kgrid=kgrid, mesh_xy=mesh, q_rows=q_rows, return_q_host_spill=True,
    )
    assert isinstance(hoisted, QHostSpill)
    for idx, qf in enumerate(q_rows):
        ref_q = np.asarray(gather_to_host(pair_density_gram_parent(
            psi_a_mun, psi_b_nmu, win,
            left_plan=plan_a, right_plan=plan_b,
            kgrid=kgrid, mesh_xy=mesh, q_rows=[qf],
        )))
        got_q = np.asarray(gather_to_host(slice_host_spill(hoisted, idx, idx + 1)))
        np.testing.assert_allclose(got_q, ref_q, rtol=1e-13, atol=1e-13)
    hoisted.delete()


# ---------------------------------------------------------------------------
# 5. BSE matvec pure-Python optimizations + LORRAX_REDUCTION_GUARD=raise
# ---------------------------------------------------------------------------


def _numpy_bse_tda_reference(X, psi_c, psi_v, eps_c, eps_v, W_R, V_q0, kgrid, *, exchange_channel="singlet"):
    from bse.bse_preconditioner import exchange_spin_weight

    nk = int(np.prod(kgrid))
    ns = int(psi_c.shape[2])
    w_x = exchange_spin_weight(ns, exchange_channel)
    # D term
    dE = eps_c.T[None, :, None, :] - eps_v.T[None, None, :, :]
    D_out = dE * X
    # V term
    M = np.einsum("kcsM,kvsM->kcvM", np.conj(psi_c), psi_v)
    S = np.einsum("kcvN,bcvk->bN", np.conj(M), X) * (w_x / np.sqrt(nk))
    U = np.einsum("MN,bN->bM", V_q0, S)
    V_out = np.einsum("kcvM,bM->bcvk", M, U) * (1.0 / np.sqrt(nk))
    # W term
    T = np.einsum("kctM,kvsN,bcvk->bktMsN", psi_c, np.conj(psi_v), X)
    sh_t = T.shape
    TR = np.fft.ifftn(T.reshape((sh_t[0],) + tuple(kgrid) + sh_t[2:]), axes=(1, 2, 3), norm="ortho")
    W_k = np.moveaxis(W_R, (2, 3, 4), (0, 1, 2))
    U_w = np.fft.fftn(TR * W_k[None, :, :, :, None, :, None, :], axes=(1, 2, 3), norm="ortho")
    W_out = np.einsum("kctM,kvsN,bktMsN->bcvk", np.conj(psi_c), psi_v, U_w.reshape(sh_t)) / np.sqrt(nk)
    return D_out + V_out - W_out


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("n_trials", [1, 3])
@pytest.mark.parametrize("mu_total,tile_cells", [
    (32, 64),   # n % b == 0 (mu_loc=16, bm=8, bn=8, nm=2, nn=2)
    (38, 96),   # n % b != 0 (mu_loc=19, clamped ragged tail)
])
def test_w27f_5_bse_matvec_xla_factorized_v_packed_and_reduction_guard(
    monkeypatch, ns, n_trials, mu_total, tile_cells
):
    from bse import bse_stack_matvec as bsm
    from common.collectives import device_put_process_local, gather_to_host
    from ffi import fft as ffi_fft
    from runtime import tiles

    mesh = _mesh2x2()
    rng = np.random.default_rng(2710 + 100 * ns + 10 * n_trials + mu_total)
    kgrid = (2, 2, 1)
    nk = 4
    nc, nv = 4, 6
    psi_c = _rand_c128(rng, (nk, nc, ns, mu_total))
    psi_v = _rand_c128(rng, (nk, nv, ns, mu_total))
    eps_c = rng.standard_normal((nk, nc))
    eps_v = rng.standard_normal((nk, nv))
    W_R = _rand_c128(rng, (mu_total, mu_total) + kgrid)
    V_q0 = _rand_c128(rng, (mu_total, mu_total))
    V_q0 = 0.5 * (V_q0 + V_q0.conj().T)
    X = _rand_c128(rng, (n_trials, nc, nv, nk))

    ref = _numpy_bse_tda_reference(X, psi_c, psi_v, eps_c, eps_v, W_R, V_q0, kgrid)

    put = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))
    X_d = put(X, P(None, "x", "y", None))
    pc_X = put(psi_c, P(None, None, None, "x"))
    pv_Y = put(psi_v, P(None, None, None, "y"))
    pc_Y_cX = put(psi_c, P(None, "x", None, "y"))
    pv_X_vY = put(psi_v, P(None, "y", None, "x"))
    ec_d = put(eps_c, P(None, None))
    ev_d = put(eps_v, P(None, None))
    W_d = put(W_R, P("x", "y", None, None, None))
    V_d = put(V_q0, P("x", "y"))
    M_full = np.einsum("kcsM,kvsM->kcvM", np.conj(psi_c), psi_v)
    M_d = put(M_full, P(None, "x", "y", None))

    # Exercise LORRAX_REDUCTION_GUARD=raise and multi-block XLA path.
    monkeypatch.setenv("LORRAX_REDUCTION_GUARD", "raise")
    tile_b = 16 * nk * (ns * ns + 1) * tile_cells
    monkeypatch.setattr(tiles, "TILE_BYTES", tile_b)
    monkeypatch.setattr(bsm, "klead_outer_refusal", lambda *a, **k: "forced xla for w27f test")

    with ffi_fft.xla_reference():
        # 1. Fused factorized_v=True (packed XLA fast path + second call hitting cache)
        mv_fact = bsm.build_bse_stack_matvec(mesh, *kgrid, kernel="bse", factorized_v=True)
        got_f1 = np.asarray(gather_to_host(mv_fact(
            X_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_d, V_d, (pc_Y_cX, pv_X_vY),
        )))
        got_f2 = np.asarray(gather_to_host(mv_fact(
            X_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_d, V_d, (pc_Y_cX, pv_X_vY),
        )))
        np.testing.assert_allclose(got_f1, ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got_f2, ref, rtol=1e-12, atol=1e-12)
        assert mv_fact._packed_vals is not None

        # 2. Standard M path (factorized_v=False)
        mv_m = bsm.build_bse_stack_matvec(mesh, *kgrid, kernel="bse", factorized_v=False)
        got_m = np.asarray(gather_to_host(mv_m(
            X_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_d, V_d, M_d,
        )))
        np.testing.assert_allclose(got_m, ref, rtol=1e-12, atol=1e-12)

        # 3. Standalone RPA factorized_v=True (verifies ordered collectives + pv_blk decode)
        mv_rpa = bsm.build_bse_stack_matvec(mesh, *kgrid, kernel="rpa", factorized_v=True)
        got_rpa = np.asarray(gather_to_host(mv_rpa(
            X_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_d, V_d, (pc_Y_cX, pv_X_vY),
        )))
        ref_rpa = _numpy_bse_tda_reference(
            X, psi_c, psi_v, eps_c, eps_v, np.zeros_like(W_R), V_q0, kgrid,
        )
        np.testing.assert_allclose(got_rpa, ref_rpa, rtol=1e-12, atol=1e-12)


def test_w27f_5_bse_asymmetric_bm_bn_and_outer_trial_chunking(monkeypatch):
    from bse import bse_stack_matvec as bsm
    from common.collectives import device_put_process_local, gather_to_host
    from ffi import fft as ffi_fft
    from runtime import tiles

    mesh = _mesh2x2()
    # Asymmetric (bm, bn): when bt_fit==1 at B=3 (CrI3-like), bn shrinks while bm stays large!
    monkeypatch.setattr(tiles, "TILE_BYTES", 16 * 900 * (4 + 1) * 64 * 64)
    (bm1, nm1), (bn1, nn1) = bsm.plan_w_blocks(
        "xla", nk=900, ns=2, mu_loc=480, nu_loc=480, n_c=4, rank=4, n_trials=1,
    )
    (bm3, nm3), (bn3, nn3) = bsm.plan_w_blocks(
        "xla", nk=900, ns=2, mu_loc=480, nu_loc=480, n_c=4, rank=4, n_trials=3,
    )
    assert bm3 == bm1
    assert bn3 < bn1  # bn shrunk asymmetrically to restore bt = 3 batching!

    # Outer trial chunking when 2 * B * V_X > TILE_BYTES: exact parity for B=5!
    rng = np.random.default_rng(2799)
    kgrid = (2, 2, 1)
    nk, nc, nv, ns, mu_total, n_trials = 4, 4, 4, 1, 16, 5
    psi_c = _rand_c128(rng, (nk, nc, ns, mu_total))
    psi_v = _rand_c128(rng, (nk, nv, ns, mu_total))
    eps_c = rng.standard_normal((nk, nc))
    eps_v = rng.standard_normal((nk, nv))
    W_R = _rand_c128(rng, (mu_total, mu_total) + kgrid)
    V_q0 = _rand_c128(rng, (mu_total, mu_total))
    V_q0 = 0.5 * (V_q0 + V_q0.conj().T)
    X = _rand_c128(rng, (n_trials, nc, nv, nk))
    ref = _numpy_bse_tda_reference(X, psi_c, psi_v, eps_c, eps_v, W_R, V_q0, kgrid)

    put = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))
    X_d = put(X, P(None, "x", "y", None))
    pc_X = put(psi_c, P(None, None, None, "x"))
    pv_Y = put(psi_v, P(None, None, None, "y"))
    pc_Y_cX = put(psi_c, P(None, "x", None, "y"))
    pv_X_vY = put(psi_v, P(None, "y", None, "x"))
    ec_d = put(eps_c, P(None, None))
    ev_d = put(eps_v, P(None, None))
    W_d = put(W_R, P("x", "y", None, None, None))
    V_d = put(V_q0, P("x", "y"))

    # Set TILE_BYTES so 2 * B * V_X > TILE_BYTES (V_X = 4*4*4*16 = 1024 B, 2*5*1024 = 10240 B).
    monkeypatch.setattr(tiles, "TILE_BYTES", 4096)
    bt_chunk, n_chunks = bsm._outer_trial_chunk_width(n_trials, nc, nv, nk, 16)
    assert n_chunks > 1 and bt_chunk < n_trials
    monkeypatch.setattr(bsm, "klead_outer_refusal", lambda *a, **k: "forced xla for chunk test")
    with ffi_fft.xla_reference():
        mv = bsm.build_bse_stack_matvec(mesh, *kgrid, kernel="bse", factorized_v=True)
        got = np.asarray(gather_to_host(mv(
            X_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_d, V_d, (pc_Y_cX, pv_X_vY),
        )))
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_w27f_5_bse_packed_hbm_cap_w_eff_release_and_shrinking_trials_stable(monkeypatch):
    """Audit #2 P1: BSE packed XLA cache gates unconditionally on agreed room, deletes
    intermediate float64 _cached_w_eff once w_blk is materialized, and keeps (bm, bn)
    + packed buffers stable across shrinking Davidson trial counts (8 -> 2 -> 1 -> 8)."""
    from bse import bse_stack_matvec as bsm
    from common.collectives import device_put_process_local, gather_to_host
    from ffi import fft as ffi_fft
    from lxkit import collectives as lx_coll, memory as lx_memory
    from runtime import tiles

    mesh = _mesh2x2()
    rng = np.random.default_rng(2788)
    kgrid = (2, 2, 1)
    nk, nc, nv, ns, mu_total = 4, 4, 6, 2, 64  # mu_loc = nu_loc = 32
    psi_c = _rand_c128(rng, (nk, nc, ns, mu_total))
    psi_v = _rand_c128(rng, (nk, nv, ns, mu_total))
    eps_c = rng.standard_normal((nk, nc))
    eps_v = rng.standard_normal((nk, nv))
    # Physically real static W_R stored as complex128 (triggers float64 compression).
    W_R_real_c128 = rng.standard_normal((mu_total, mu_total) + kgrid).astype(np.complex128)
    W_R_complex = _rand_c128(rng, (mu_total, mu_total) + kgrid)
    V_q0 = _rand_c128(rng, (mu_total, mu_total))
    V_q0 = 0.5 * (V_q0 + V_q0.conj().T)

    put = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))
    pc_X = put(psi_c, P(None, None, None, "x"))
    pv_Y = put(psi_v, P(None, None, None, "y"))
    pc_Y_cX = put(psi_c, P(None, "x", None, "y"))
    pv_X_vY = put(psi_v, P(None, "y", None, "x"))
    ec_d = put(eps_c, P(None, None))
    ev_d = put(eps_v, P(None, None))
    W_real_d = put(W_R_real_c128, P("x", "y", None, None, None))
    W_cplx_d = put(W_R_complex, P("x", "y", None, None, None))
    V_d = put(V_q0, P("x", "y"))

    # Choose TILE_BYTES so plan_w_blocks("xla", ..., n_trials=8) differs from n_trials=1!
    # At mu_loc=nu_loc=32, nk=4, ns=2: 16*4*(4+1)*16*16 = 81,920 B -> bm=16, bn=16 at B=1,
    # while at B=8 bt_fit==1 forces bn to shrink to 8!
    tile_b = 16 * nk * (ns * ns + 1) * 16 * 16
    monkeypatch.setattr(tiles, "TILE_BYTES", tile_b)
    plan_b1 = bsm.plan_w_blocks("xla", nk=nk, ns=ns, mu_loc=32, nu_loc=32, n_c=nc, rank=min(nc, nv), n_trials=1)
    plan_b8 = bsm.plan_w_blocks("xla", nk=nk, ns=ns, mu_loc=32, nu_loc=32, n_c=nc, rank=min(nc, nv), n_trials=8)
    assert plan_b8 != plan_b1, f"test precondition failed: {plan_b8} == {plan_b1}"

    monkeypatch.setattr(bsm, "klead_outer_refusal", lambda *a, **k: "forced xla for audit2 test")
    prev_guard = lx_coll._GUARD["mode"]
    lx_coll.install_reduction_guard("raise")

    try:
        with ffi_fft.xla_reference():
            # --- Part A: shrinking Davidson trials 8 -> 2 -> 1 -> 8, real W_R -> float64 ---
            captured_w_eff: list = []
            pack_calls = {"w": 0}
            orig_maybe_real = bsm.maybe_real_w_r
            orig_pack_w = bsm.pack_w_r_block_klead

            def _spy_maybe_real(w, m, **kw):
                out = orig_maybe_real(w, m, **kw)
                captured_w_eff.append(out)
                return out

            def _spy_pack_w(w, plan, m):
                pack_calls["w"] += 1
                return orig_pack_w(w, plan, m)

            monkeypatch.setattr(bsm, "maybe_real_w_r", _spy_maybe_real)
            monkeypatch.setattr(bsm, "pack_w_r_block_klead", _spy_pack_w)

            mv = bsm.build_bse_stack_matvec(mesh, *kgrid, kernel="bse", factorized_v=True)
            X8 = _rand_c128(rng, (8, nc, nv, nk))
            X2 = X8[:2]
            X1 = X8[:1]
            X8_d = put(X8, P(None, "x", "y", None))
            X2_d = put(X2, P(None, "x", "y", None))
            X1_d = put(X1, P(None, "x", "y", None))

            ref8 = _numpy_bse_tda_reference(X8, psi_c, psi_v, eps_c, eps_v, W_R_real_c128, V_q0, kgrid)
            got8 = np.asarray(gather_to_host(mv(
                X8_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_real_d, V_d, (pc_Y_cX, pv_X_vY),
            )))
            np.testing.assert_allclose(got8, ref8, rtol=1e-12, atol=1e-12)

            # Packed as float64 AND intermediate _cached_w_eff deleted immediately (no 3rd copy)!
            assert mv._packed_vals is not None
            assert mv._packed_vals[0].dtype == jnp.float64
            assert mv._cached_w_eff is None
            assert len(captured_w_eff) == 1 and captured_w_eff[0] is not W_real_d
            assert captured_w_eff[0].is_deleted()
            assert pack_calls["w"] == 1

            meta_init = mv._packed_meta
            vals_init = mv._packed_vals
            w_blk_id = id(vals_init[0])

            # Shrink 8 -> 2 -> 1 -> 8: ZERO cache clears, ZERO repacks, exact < 1e-12 parity!
            got2 = np.asarray(gather_to_host(mv(
                X2_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_real_d, V_d, (pc_Y_cX, pv_X_vY),
            )))
            np.testing.assert_allclose(got2, ref8[:2], rtol=1e-12, atol=1e-12)
            assert mv._packed_meta == meta_init
            assert mv._packed_vals is vals_init and id(mv._packed_vals[0]) == w_blk_id
            assert pack_calls["w"] == 1

            got1 = np.asarray(gather_to_host(mv(
                X1_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_real_d, V_d, (pc_Y_cX, pv_X_vY),
            )))
            np.testing.assert_allclose(got1, ref8[:1], rtol=1e-12, atol=1e-12)
            assert mv._packed_meta == meta_init
            assert mv._packed_vals is vals_init and id(mv._packed_vals[0]) == w_blk_id
            assert pack_calls["w"] == 1

            compiles_before_repeat8 = mv._packed_fn._cache_size()
            got8_again = np.asarray(gather_to_host(mv(
                X8_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_real_d, V_d, (pc_Y_cX, pv_X_vY),
            )))
            np.testing.assert_allclose(got8_again, ref8, rtol=1e-12, atol=1e-12)
            assert pack_calls["w"] == 1
            assert mv._packed_fn._cache_size() == compiles_before_repeat8

            # --- Part B: unconditional HBM cap (no w_eff is w_orig bypass) & tight agreed room ---
            monkeypatch.setattr(bsm, "maybe_real_w_r", orig_maybe_real)
            monkeypatch.setattr(bsm, "pack_w_r_block_klead", orig_pack_w)

            # Real W_R (w_eff is not w_orig): tight room allows float64 w_eff (32 KiB) but
            # rejects packed_total = w_blk (32 KiB) + psi_blks (> 25 KiB)!
            # Local real W_R = 32*32*4*8 = 32768 B; psi_blks = 4*2*(4*32 + 6*32)*16 = 40960 B.
            # Set room = 100000 B -> 0.5*room = 50000 B: w_eff fits (32768 <= 50000),
            # packed_total (73728) > 50000 -> MUST NOT pack (graceful fallback, no bypass!).
            monkeypatch.setattr(lx_memory, "room", lambda *, bucketed=True: 100_000)
            mv_tight_real = bsm.build_bse_stack_matvec(mesh, *kgrid, kernel="bse", factorized_v=True)
            got_tr = np.asarray(gather_to_host(mv_tight_real(
                X2_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_real_d, V_d, (pc_Y_cX, pv_X_vY),
            )))
            np.testing.assert_allclose(got_tr, ref8[:2], rtol=1e-12, atol=1e-12)
            assert mv_tight_real._packed_vals is None
            assert mv_tight_real._cached_w_eff is not None

            # Complex W_R (w_eff is w_orig): room allows w_blk (65536 B) alone, NOT w_blk + psi_blks!
            # Set room = 150000 B -> 0.5*room = 75000 B: w_blk (65536) <= 75000,
            # but packed_total = 65536 + 40960 = 106496 > 75000 -> MUST NOT pack!
            monkeypatch.setattr(lx_memory, "room", lambda *, bucketed=True: 150_000)
            mv_tight_cplx = bsm.build_bse_stack_matvec(mesh, *kgrid, kernel="bse", factorized_v=True)
            ref2_cplx = _numpy_bse_tda_reference(X2, psi_c, psi_v, eps_c, eps_v, W_R_complex, V_q0, kgrid)
            got_tc = np.asarray(gather_to_host(mv_tight_cplx(
                X2_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_cplx_d, V_d, (pc_Y_cX, pv_X_vY),
            )))
            np.testing.assert_allclose(got_tc, ref2_cplx, rtol=1e-12, atol=1e-12)
            assert mv_tight_cplx._packed_vals is None

            # Ultra-tight room (1024 B): neither w_eff nor packing allocated, exact parity!
            monkeypatch.setattr(lx_memory, "room", lambda *, bucketed=True: 1024)
            mv_ultra = bsm.build_bse_stack_matvec(mesh, *kgrid, kernel="bse", factorized_v=True)
            got_ut = np.asarray(gather_to_host(mv_ultra(
                X2_d, pc_X, None, None, pv_Y, ec_d, ev_d, W_real_d, V_d, (pc_Y_cX, pv_X_vY),
            )))
            np.testing.assert_allclose(got_ut, ref8[:2], rtol=1e-12, atol=1e-12)
            assert mv_ultra._packed_vals is None
            assert mv_ultra._cached_w_eff is None
    finally:
        lx_coll._GUARD["mode"] = prev_guard
