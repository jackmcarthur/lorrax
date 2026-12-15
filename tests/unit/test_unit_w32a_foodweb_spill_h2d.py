"""Wave 32A Food Web 2 unit tests: Scratch Mixin, QSpillBase, H2D Pipeline, VSource.

Verifies all four W32-3 consolidations and live bug fixes:
1. ``RankLocalScratchMixin`` delegation across ``QDiskSpill``, ``ZDiskSpill``, ``DiskPoleStore``.
2. ``QDiskSpillRowView.scratch_dir`` live bug fix + ``QHostSpill.scratch_dir is None`` + read-only guard.
3. ``resolve_scratch_dir`` precedence and ``prefer_non_dvs`` filtering.
4. ``iter_q_spill_slots``, ``can_stream_host_disjoint``, ``as_q_spill_view``, and uniform
   ``QSpillBase`` parity (flush, prefetch order, ``read_diag_sum``, ``add_diag_elements``).
5. ``_DoubleBufferedH2DPipeline`` parity across ``QHostSpill`` vs ``QDiskSpill`` (slice + 4D
   sub-tile + exception teardown) and ``_InvalidStaticSubtileSource`` mixed-tier parity.
6. ``VSource.read_subtile_3d`` / ``read_1q_3d`` / ``prefetch`` parity across device,
   ``QHostSpill``, ``HostSpill``, ``QDiskSpill``, ``QDiskSpillRowView``, plus
   ``cohsex_sigma._as_static_subtile_source``, ``_DiffStaticSource``, and ``_is_host_interaction``.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Expected >= 4 host devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_complex_3d(nq: int, mu: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((nq, mu, mu)) + 1j * rng.standard_normal((nq, mu, mu))).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. RankLocalScratchMixin across QDiskSpill, ZDiskSpill, DiskPoleStore
# ---------------------------------------------------------------------------


def test_rank_local_scratch_mixin_delegation(tmp_path):
    """QDiskSpill, ZDiskSpill, and DiskPoleStore inherit RankLocalScratchMixin cleanly."""
    from file_io._rank_local_scratch import RankLocalScratchMixin
    from file_io._slab_io_contig import QDiskSpill, ZDiskSpill
    from gw.mpa.poles import DiskPoleStore

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    devs = list(mesh.local_devices)

    qd = QDiskSpill((2, 4, 4), np.complex128, sh3, scratch_dir=str(tmp_path), tag="w32_qd")
    zd = ZDiskSpill(
        n_batch=1, n_Gt=2, Q=2, c=2, g_tile=2, local_devices=devs,
        scratch_dir=str(tmp_path), tag="w32_zd",
    )
    dp_path = str(tmp_path / "w32_dp.bin")
    dp = DiskPoleStore(
        dp_path, n_p=1, n_q=2, n_mu_pad=4, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=False, owned=True,
    )

    for obj in (qd, zd, dp):
        assert isinstance(obj, RankLocalScratchMixin)
        assert obj.scratch_dir == os.path.abspath(str(tmp_path))
        assert obj._scratch_dir == obj.scratch_dir
        assert not obj.closed
        assert obj._worker_err is None
        assert obj.nbytes_disk >= 0
        sentinel = OSError("synthetic-w32")
        obj._worker_err = sentinel
        assert obj._worker_err is sentinel
        obj._worker_err = None
        obj.check_errors(agree=False)
        obj.flush(agree=False)

    with qd as ctx_qd:
        assert ctx_qd is qd
    assert qd.closed
    with zd as ctx_zd:
        assert ctx_zd is zd
    assert zd.closed
    with dp as ctx_dp:
        assert ctx_dp is dp
    assert dp.closed


# ---------------------------------------------------------------------------
# 2. Live bug fix: QDiskSpillRowView.scratch_dir & QSpillBase uniform protocol
# ---------------------------------------------------------------------------


def test_qdiskspill_row_view_scratch_dir_and_readonly(tmp_path):
    """QDiskSpillRowView exposes .scratch_dir; QHostSpill.scratch_dir is None; writes refused."""
    from common import collectives as coll

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    arr_np = _make_complex_3d(4, 4, seed=11)
    arr_dev = jax.device_put(arr_np, sh3)

    qh = coll.spill_to_q_host(arr_dev, delete=False)
    qd = coll.spill_to_q_disk(arr_dev, delete=True, scratch_dir=str(tmp_path), tag="w32_rv")
    try:
        assert qh.scratch_dir is None
        assert not qh.is_disk_spill
        assert qd.scratch_dir == os.path.abspath(str(tmp_path))
        assert qd.is_disk_spill

        rv = coll.view_q_spill_rows(qd, [1, 3])
        assert isinstance(rv, coll.QDiskSpillRowView)
        assert rv.scratch_dir == qd.scratch_dir
        assert rv._scratch_dir == qd.scratch_dir
        assert rv.is_disk_spill

        with pytest.raises(TypeError, match="read-only"):
            rv.put_slot_host(0, {})
        with pytest.raises(TypeError, match="read-only"):
            rv.add_diag_elements(0, mesh.local_devices[0], np.array([0]), np.array([0]), 1.0)
    finally:
        coll.release_host_spill(qh)
        coll.release_host_spill(qd)


# ---------------------------------------------------------------------------
# 3. resolve_scratch_dir precedence & prefer_non_dvs
# ---------------------------------------------------------------------------


def test_resolve_scratch_dir_precedence_and_non_dvs(tmp_path, monkeypatch):
    """resolve_scratch_dir inspects QDiskSpill, RowView, .path, fallback, and prefer_non_dvs."""
    from common import collectives as coll
    from file_io import paths as fio_paths

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    arr_dev = jax.device_put(_make_complex_3d(2, 4, seed=12), sh3)
    d_fast = tmp_path / "fast_nvme"
    d_dvs = tmp_path / "slow_dvs"
    d_fast.mkdir()
    d_dvs.mkdir()

    qh = coll.spill_to_q_host(arr_dev, delete=False)
    qd = coll.spill_to_q_disk(arr_dev, delete=True, scratch_dir=str(d_fast), tag="w32_res")
    try:
        rv = coll.view_q_spill_rows(qd, [0])
        assert coll.resolve_scratch_dir(None, qh, rv) == os.path.abspath(str(d_fast))
        path_holder = SimpleNamespace(path=str(d_dvs / "file.bin"))
        assert coll.resolve_scratch_dir(qh, path_holder) == str(d_dvs)
        assert coll.resolve_scratch_dir(qh, fallback=str(d_fast)) == str(d_fast)
        assert coll.resolve_scratch_dir(None, qh) is None

        monkeypatch.setattr(
            fio_paths, "dvs_reason",
            lambda p: "mock_dvs" if "slow_dvs" in str(p) else None,
        )
        assert coll.resolve_scratch_dir(path_holder, qd, prefer_non_dvs=True) == os.path.abspath(str(d_fast))
        # When all candidates are DVS, prefer_non_dvs falls back to candidates[0].
        assert coll.resolve_scratch_dir(path_holder, prefer_non_dvs=True) == str(d_dvs)
    finally:
        coll.release_host_spill(qh)
        coll.release_host_spill(qd)


# ---------------------------------------------------------------------------
# 4. iter_q_spill_slots, can_stream_host_disjoint, as_q_spill_view, diag ops
# ---------------------------------------------------------------------------


def test_iter_q_spill_slots_and_qspill_base_parity(tmp_path, monkeypatch):
    """iter_q_spill_slots flushes disk inputs, prefetches q+1, and gives bit-exact parity across tiers."""
    from common import collectives as coll

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    arr_np = _make_complex_3d(3, 4, seed=13)
    arr_dev = jax.device_put(arr_np, sh3)

    qh = coll.spill_to_q_host(arr_dev, delete=False)
    qd = coll.spill_to_q_disk(arr_dev, delete=False, scratch_dir=str(tmp_path), tag="w32_iter")
    hs = coll.spill_to_host(arr_dev, delete=True)
    try:
        assert coll.can_stream_host_disjoint((qh, qd), mesh, required_spec=P(None, "x", "y"), require_mesh_match=True)
        assert not coll.can_stream_host_disjoint((qh, hs), mesh)

        flushes: list[bool] = []
        prefetched: list[int] = []
        orig_flush = qd.flush
        orig_prefetch = qd.prefetch

        def _spy_flush(*, agree=False):
            flushes.append(bool(agree))
            return orig_flush(agree=agree)

        def _spy_prefetch(q):
            prefetched.append(int(q))
            return orig_prefetch(q)

        monkeypatch.setattr(qd, "flush", _spy_flush)
        monkeypatch.setattr(qd, "prefetch", _spy_prefetch)

        hs_view = coll.as_q_spill_view(hs)
        seen_qs = []
        for q, (s_h, s_d, s_hs) in coll.iter_q_spill_slots(qh, qd, hs_view, flush_in=True):
            seen_qs.append(q)
            for dev in mesh.local_devices:
                np.testing.assert_array_equal(s_h[dev], s_d[dev])
                np.testing.assert_array_equal(s_h[dev], s_hs[dev])

        assert seen_qs == [0, 1, 2]
        assert flushes == [True]
        assert prefetched == [0, 1, 2]

        # Test read_diag_sum & add_diag_elements parity across QHostSpill, QDiskSpill, QDiskSpillRowView
        dev0 = mesh.local_devices[0]
        r_idx = np.asarray([0, 1], dtype=np.int64)
        c_idx = np.asarray([0, 1], dtype=np.int64)
        rv = coll.view_q_spill_rows(qd, [0, 2])
        assert np.isclose(qh.read_diag_sum(2, dev0, r_idx, c_idx), qd.read_diag_sum(2, dev0, r_idx, c_idx))
        assert np.isclose(rv.read_diag_sum(1, dev0, r_idx, c_idx), qd.read_diag_sum(2, dev0, r_idx, c_idx))

        qh.add_diag_elements(1, dev0, r_idx, c_idx, 2.5)
        qd.add_diag_elements(1, dev0, r_idx, c_idx, 2.5)
        qd.flush(agree=True)
        assert np.isclose(qh.read_diag_sum(1, dev0, r_idx, c_idx), qd.read_diag_sum(1, dev0, r_idx, c_idx))

        # Test HostSpill view writeback via put_slot_host
        new_slot = {dev: hs_view.get_slot_host(0)[dev] * 2.0 for dev in mesh.local_devices}
        hs_view.put_slot_host(0, new_slot)
        for dev in mesh.local_devices:
            np.testing.assert_allclose(hs_view.get_slot_host(0)[dev], arr_np[0:1, :2, :2] * 2.0 if dev == dev0 else hs_view.get_slot_host(0)[dev])
    finally:
        coll.release_host_spill(qh)
        coll.release_host_spill(qd)
        coll.release_host_spill(hs)


# ---------------------------------------------------------------------------
# 5. _DoubleBufferedH2DPipeline parity + abort safety + _InvalidStaticSubtileSource
# ---------------------------------------------------------------------------


def test_double_buffered_h2d_pipeline_parity_and_abort(tmp_path, monkeypatch):
    """Streaming slice, 4D sub-tile, and abort cleanup match bit-for-bit across QHostSpill & QDiskSpill."""
    from common import collectives as coll

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    arr_np = _make_complex_3d(3, 8, seed=14)
    arr_dev = jax.device_put(arr_np, sh3)

    qh = coll.spill_to_q_host(arr_dev, delete=False)
    qd = coll.spill_to_q_disk(arr_dev, delete=True, scratch_dir=str(tmp_path), tag="w32_pipe")
    try:
        # Force non-CPU streaming H2D path with tight burst cap so multi-strip double-buffering runs!
        monkeypatch.setattr(coll, "_is_cpu_devices", lambda _devs: False)
        monkeypatch.setattr(coll, "PINNED_BURST_FLUSH_BYTES", 256)
        monkeypatch.setattr(coll, "_H2D_CHUNK_BYTES", 256)

        sl_h = coll.slice_host_spill(qh, 0, 3)
        sl_d = coll.slice_host_spill(qd, 0, 3)
        np.testing.assert_array_equal(np.asarray(sl_h), arr_np)
        np.testing.assert_array_equal(np.asarray(sl_d), arr_np)

        sub_h = coll.stream_q_host_subtile_4d(qh, 1, 2, 1, 3, sh4, consume=False)
        sub_d = coll.stream_q_host_subtile_4d(qd, 1, 2, 1, 3, sh4, consume=False)
        np.testing.assert_array_equal(np.asarray(sub_h), np.asarray(sub_d))
        assert sub_h.shape == (1, 3, 4, 6)

        # Verify _DoubleBufferedH2DPipeline deletes prev strips + owned dst on exception.
        dst = jax.device_put(np.zeros((2, 4, 4), dtype=np.complex128), sh3)
        strip0 = jax.device_put(np.ones((1, 4, 4), dtype=np.complex128), sh3)
        strip1 = jax.device_put(np.ones((1, 4, 4), dtype=np.complex128), sh3)

        def _boom(_dst):
            raise RuntimeError("injected-h2d-failure")

        with pytest.raises(RuntimeError, match="injected-h2d-failure"):
            with coll._DoubleBufferedH2DPipeline(dst, pipeline=True, delete_out_on_error=True) as pipe:
                pipe.submit(strip0, lambda d: d)
                pipe.submit(strip1, _boom)

        assert strip0.is_deleted()
        assert strip1.is_deleted()
        assert dst.is_deleted()
    finally:
        coll.release_host_spill(qh)
        coll.release_host_spill(qd)


def test_invalid_static_subtile_source_parity_across_tiers(tmp_path):
    """ppm_sigma._InvalidStaticSubtileSource matches bit-for-bit across QHost, QDisk, mixed, and HostSpill."""
    from common import collectives as coll
    from gw.ppm_sigma import _InvalidStaticSubtileSource

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu = 3, 8
    rng = np.random.default_rng(15)
    om_np = np.abs(rng.standard_normal((nq, mu, mu))).astype(np.float64) + 0.2
    b_np = _make_complex_3d(nq, mu, seed=16)
    val_np = np.ones((nq, mu, mu), dtype=bool)
    val_np[0, 1:4, 2:6] = False
    val_np[2, 0:3, 0:4] = False
    n_inv = np.asarray([int(np.count_nonzero(~val_np[q])) for q in range(nq)], dtype=np.int64)

    om_dev = jax.device_put(om_np, sh3)
    b_dev = jax.device_put(b_np, sh3)
    val_dev = jax.device_put(val_np, sh3)

    om_qh = coll.spill_to_q_host(om_dev, delete=False)
    b_qh = coll.spill_to_q_host(b_dev, delete=False)
    val_qh = coll.spill_to_q_host(val_dev, delete=False)

    om_qd = coll.spill_to_q_disk(om_dev, delete=False, scratch_dir=str(tmp_path), tag="w32_is_om")
    b_qd = coll.spill_to_q_disk(b_dev, delete=False, scratch_dir=str(tmp_path), tag="w32_is_b")
    val_qd = coll.spill_to_q_disk(val_dev, delete=False, scratch_dir=str(tmp_path), tag="w32_is_v")

    om_hs = coll.spill_to_host(om_dev, delete=True)
    b_hs = coll.spill_to_host(b_dev, delete=True)
    val_hs = coll.spill_to_host(val_dev, delete=True)

    try:
        src_qh = _InvalidStaticSubtileSource(om_qh, b_qh, val_qh, n_invalid_q=n_inv, fallback_omega=1.0, mesh_xy=mesh)
        src_qd = _InvalidStaticSubtileSource(om_qd, b_qd, val_qd, n_invalid_q=n_inv, fallback_omega=1.0, mesh_xy=mesh)
        src_mix = _InvalidStaticSubtileSource(om_qd, b_qh, val_qd, n_invalid_q=n_inv, fallback_omega=1.0, mesh_xy=mesh)
        src_hs = _InvalidStaticSubtileSource(om_hs, b_hs, val_hs, n_invalid_q=n_inv, fallback_omega=1.0, mesh_xy=mesh)

        ref = np.asarray(src_qh.read_subtile_3d(0, 3, 1, 3, sh3))
        for src in (src_qd, src_mix, src_hs):
            got = np.asarray(src.read_subtile_3d(0, 3, 1, 3, sh3))
            np.testing.assert_allclose(got, ref, atol=0.0, rtol=0.0)
            src.release_staging()
        src_qh.release_staging()
    finally:
        for sp in (om_qh, b_qh, val_qh, om_qd, b_qd, val_qd, om_hs, b_hs, val_hs):
            coll.release_host_spill(sp)


# ---------------------------------------------------------------------------
# 6. VSource.read_subtile_3d / read_1q_3d / prefetch + cohsex_sigma integration
# ---------------------------------------------------------------------------


def test_vsource_read_subtile_3d_and_cohsex_unification(tmp_path, monkeypatch):
    """VSource unifies device, QHostSpill, HostSpill, QDiskSpill, and QDiskSpillRowView for cohsex_sigma."""
    from common import collectives as coll
    from gw.cohsex_sigma import (
        _DiffStaticSource,
        _as_static_subtile_source,
        _is_host_interaction,
    )
    from gw.v_source import VSource

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    arr_np = _make_complex_3d(4, 8, seed=17)
    arr_dev = jax.device_put(arr_np, sh3)

    qh = coll.spill_to_q_host(arr_dev, delete=False)
    hs = coll.spill_to_host(arr_dev, delete=False)
    qd = coll.spill_to_q_disk(arr_dev, delete=False, scratch_dir=str(tmp_path), tag="w32_vs")
    try:
        rv = coll.view_q_spill_rows(qd, [1, 3])

        vs_dev = _as_static_subtile_source(arr_dev, mesh)
        vs_qh = _as_static_subtile_source(qh, mesh)
        vs_hs = _as_static_subtile_source(hs, mesh)
        vs_qd = _as_static_subtile_source(qd, mesh)
        vs_rv = _as_static_subtile_source(rv, mesh)

        for src in (vs_dev, vs_qh, vs_hs, vs_qd, vs_rv):
            assert isinstance(src, VSource)

        assert not _is_host_interaction(vs_dev)
        assert _is_host_interaction(vs_qh)
        assert _is_host_interaction(vs_hs)
        assert _is_host_interaction(vs_qd)
        assert _is_host_interaction(vs_dev.select_rows([1, 3]))

        # Sub-tile parity across all 4 full-zone tiers
        ref_sub = np.asarray(vs_dev.read_subtile_3d(1, 2, 1, 3, sh3))
        for src in (vs_qh, vs_hs, vs_qd):
            got_sub = np.asarray(src.read_subtile_3d(1, 2, 1, 3, sh3))
            np.testing.assert_allclose(got_sub, ref_sub, atol=0.0, rtol=0.0)
            got_1q = np.asarray(src.read_1q_3d(2, sh3))
            np.testing.assert_allclose(got_1q, arr_np[2:3], atol=0.0, rtol=0.0)

        # Row-subset parity across select_rows (device & QHostSpill) and QDiskSpillRowView
        sub_dev_sel = np.asarray(vs_dev.select_rows([1, 3]).read_subtile_3d(1, 2, 1, 3, sh3))
        sub_qh_sel = np.asarray(vs_qh.select_rows([1, 3]).read_subtile_3d(1, 2, 1, 3, sh3))
        sub_rv = np.asarray(vs_rv.read_subtile_3d(1, 2, 1, 3, sh3))
        np.testing.assert_allclose(sub_dev_sel, ref_sub[[1, 3]], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(sub_qh_sel, ref_sub[[1, 3]], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(sub_rv, ref_sub[[1, 3]], atol=0.0, rtol=0.0)

        # VSource.prefetch forwards mapped backing index to QDiskSpill
        prefetched: list[int] = []
        orig_pf = qd.prefetch
        monkeypatch.setattr(qd, "prefetch", lambda q: (prefetched.append(int(q)), orig_pf(q))[1])
        vs_qd.select_rows([3, 1]).prefetch(0)
        vs_qd.select_rows([3, 1]).prefetch(1)
        assert prefetched == [3, 1]

        # _DiffStaticSource on top of VSource (mixed QDiskSpill - resident)
        diff = _DiffStaticSource(vs_qd, vs_dev)
        np.testing.assert_allclose(np.asarray(diff.read_subtile_3d(0, 2, 0, 2, sh3)), 0.0, atol=0.0)
        np.testing.assert_allclose(np.asarray(diff.read_1q_3d(0, sh3)), 0.0, atol=0.0)

        # Resident nq == 1 read_1q_3d returns an owned buffer safe to delete without touching backing array!
        arr_1q = jax.device_put(arr_np[:1], sh3)
        vs_1q = VSource.of(arr_1q, mesh_xy=mesh)
        out_1q = vs_1q.read_1q_3d(0, sh3)
        out_1q.delete()
        assert not arr_1q.is_deleted()
        np.testing.assert_array_equal(np.asarray(arr_1q), arr_np[:1])
    finally:
        coll.release_host_spill(qh)
        coll.release_host_spill(hs)
        coll.release_host_spill(qd)
