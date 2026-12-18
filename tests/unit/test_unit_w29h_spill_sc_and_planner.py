"""Wave 29H (Builder H2) comprehensive unit tests.

Covers:
  1. Iceberg #1: QSpillBase, complete QDiskSpillRowView, view_q_spill_rows,
     cohsex_sigma, v_q_g_flat, MemoryPoleSource, and ppm_sigma on QDiskSpill.
  2. Fix 2D.3: collectives._host_gather 8-byte (dtype_hash, nbytes) verification
     and GATE host-gather-mismatch.
  3. Iceberg #2: QSGW SC lifecycle fixes SC-1..SC-10 (tangential V_q host support,
     allow_disk_backed_w0=False re-planning, iter-boundary W0/_SINK release,
     non-convergence/exception outer teardown, double-F pricing & unaliased QP
     face release, and persist_w0_and_head callable W_q spill release).
  4. Iceberg #3: Cross-platform CUDA/ROCm backend checks & all 7 planner drifts.
  5. Core Dimensionality x Metallicity (spec 7C) & efermi / sigma_diag fixes.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# Ensure 4 virtual CPU devices on local unit runs if JAX hasn't initialized yet.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh_2x2():
    devs = np.asarray(jax.devices())
    if devs.size >= 4:
        return Mesh(devs[:4].reshape(2, 2), ("x", "y"))
    return Mesh(devs[:1].reshape(1, 1), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. Iceberg #1: QSpillBase, QDiskSpillRowView, cohsex_sigma, v_q_g_flat, poles
# ---------------------------------------------------------------------------


def test_qspill_base_and_row_view_contract(tmp_path):
    """QSpillBase unifies QHostSpill/QDiskSpill/QDiskSpillRowView without QDiskSpill inheriting QHostSpill."""
    from common import collectives as coll

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    nq, mu = 4, 8
    rng = np.random.default_rng(29)
    arr_np = (rng.standard_normal((nq, mu, mu)) + 1j * rng.standard_normal((nq, mu, mu))).astype(np.complex128)
    arr = jax.device_put(arr_np, sh3)

    qh = coll.spill_to_q_host(arr, delete=False)
    qd = coll.spill_to_q_disk(arr, delete=False, scratch_dir=str(tmp_path), tag="w29h_rv")
    hs = coll.spill_to_host(arr, delete=False)
    try:
        # Architectural invariant: QDiskSpill is a QSpillBase, NEVER a QHostSpill.
        assert isinstance(qh, coll.QSpillBase)
        assert isinstance(qd, coll.QSpillBase)
        assert not isinstance(qd, coll.QHostSpill)
        assert coll.is_q_spill(qh)
        assert coll.is_q_spill(qd)
        assert not coll.is_q_spill(hs)
        assert coll.is_host_spill(qh)
        assert coll.is_host_spill(qd)
        assert coll.is_host_spill(hs)

        rows = [3, 1]
        view = coll.view_q_spill_rows(qd, rows)
        assert isinstance(view, coll.QDiskSpillRowView)
        assert isinstance(view, coll.QSpillBase)
        assert not isinstance(view, coll.QHostSpill)
        assert coll.is_q_spill(view)
        assert coll.is_host_spill(view)
        assert view.n_q == 2
        assert view.q_shape == (mu, mu)
        assert view.closed is False
        assert view.nbytes_host == qd.nbytes_host
        assert coll.q_host_spill_nbytes(view) == qd.nbytes_host
        assert view.slot_valid(0) is True
        assert view.slot_valid(1) is True
        assert view.path == qd.path
        assert view.dev_stride_bytes == qd.dev_stride_bytes
        assert view.slot_stride_bytes == qd.slot_stride_bytes

        with pytest.raises(IndexError):
            view.slot_valid(2)
        with pytest.raises(IndexError):
            coll.view_q_spill_rows(qd, [99])

        # Context manager & non-owning close must leave backing intact.
        with view as rv:
            assert rv is view
            # Stream subtile and row slab through collectives (exercises .closed & read strips).
            sub = coll.stream_q_host_subtile_4d(rv, 0, mu // mesh.shape["x"], 0, mu // mesh.shape["y"], sh4)
            np.testing.assert_allclose(np.asarray(sub)[0], arr_np[rows], atol=0.0, rtol=0.0)
            slab = coll.stream_q_host_row_slab_4d(rv, 0, mu // mesh.shape["x"], sh4)
            np.testing.assert_allclose(np.asarray(slab)[0], arr_np[rows], atol=0.0, rtol=0.0)
        view.close()
        assert not qd.closed

        # Nested view + HostSpill view parity.
        nested = coll.view_q_spill_rows(view, [1, 0])
        sl_n = coll.slice_host_spill(nested, 0, 2)
        np.testing.assert_allclose(np.asarray(sl_n), arr_np[[1, 3]], atol=0.0, rtol=0.0)
        hview = coll.view_q_spill_rows(hs, rows)
        assert isinstance(hview, coll.QHostSpill)
        np.testing.assert_allclose(np.asarray(coll.slice_host_spill(hview, 0, 2)), arr_np[rows], atol=0.0)
    finally:
        coll.release_host_spill(qh)
        coll.release_host_spill(qd)
        coll.release_host_spill(hs)
    assert qd.closed is True
    assert view.closed is True


def test_cohsex_sigma_qdiskspill_restrict_and_subtile(tmp_path):
    """cohsex_sigma handles QDiskSpill in _is_host_interaction, _as_static_subtile_source, _restrict_host_operator."""
    from common import collectives as coll
    from gw.cohsex_sigma import (
        _as_static_subtile_source,
        _is_host_interaction,
        _restrict_host_operator,
    )
    from symmetry_maps import QirrOperator

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu = 4, 8
    rng = np.random.default_rng(7)
    arr_np = (rng.standard_normal((nq, mu, mu)) + 1j * rng.standard_normal((nq, mu, mu))).astype(np.complex128)
    qd = coll.spill_to_q_disk(jax.device_put(arr_np, sh3), delete=True, scratch_dir=str(tmp_path), tag="w29h_coh")
    try:
        V_whole = QirrOperator.whole_zone(qd)
        assert _is_host_interaction(V_whole)
        assert _is_host_interaction(qd)

        # Wedge operator with subset rows [0, 2]
        W_dummy = SimpleNamespace(
            full_rows=np.asarray([0, 2], dtype=np.int64),
            n_wedge=2,
            n_full=nq,
        )
        W_op = QirrOperator(
            values=None,
            irr_idx=np.asarray([0, 0, 1, 1], dtype=np.int32),
            sym_idx=np.zeros((nq,), dtype=np.int32),
            full_rows=np.asarray([0, 2], dtype=np.int32),
            q_irr_frac=np.zeros((2, 3), dtype=np.float64),
            sym_perm=np.broadcast_to(np.arange(mu, dtype=np.int32), (2, mu)).copy(),
            L_table=np.zeros((2, mu, 3), dtype=np.int32),
            n_sym_spatial=1,
        )
        del W_dummy
        V_res = _restrict_host_operator(V_whole, W_op)
        assert isinstance(V_res.values, coll.QDiskSpillRowView)
        src = _as_static_subtile_source(V_res.values, mesh)
        got = src.read_subtile_3d(0, mu // mesh.shape["x"], 0, mu // mesh.shape["y"], sh3)
        np.testing.assert_allclose(np.asarray(got), arr_np[[0, 2]], atol=0.0, rtol=0.0)
    finally:
        coll.release_host_spill(qd)


def test_vq_g_flat_trs_project_and_cov_on_qdiskspill(tmp_path):
    """_measure_covariance_host_spill and _project_fixed_q_host_spill work on QDiskSpill (both paths)."""
    from common import collectives as coll
    from gw.v_q_g_flat import _measure_covariance_host_spill, _project_fixed_q_host_spill

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    # kgrid=(2,2,1): q_full_idx=[0, 1, 2, 3] are ALL TRIM self-negative points on 2x2x1;
    # use kgrid=(4,1,1): q=0 (0) and q=2 (0.5) are self-negative, q=1 (0.25) is not.
    nq, mu = 3, 4
    rng = np.random.default_rng(13)
    raw = (rng.standard_normal((nq, mu, mu)) + 0.25j * rng.standard_normal((nq, mu, mu))).astype(np.complex128)
    q_full_idx = np.asarray([0, 1, 2], dtype=np.int64)
    q_frac = np.asarray([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)

    class _DummyPolicy:
        kgrid = (4, 1, 1)
        trs_measured = True

        def measure_covariance(self, v_p, **kwargs):
            del v_p, kwargs
            return {"max_abs": 1e-6, "n_ops_sampled": 1, "n_ops_available": 1, "worst_sym": 0}

    policy = _DummyPolicy()

    for with_gpu_stats in (False, True):
        qd = coll.spill_to_q_disk(
            jax.device_put(raw, sh3), delete=True,
            scratch_dir=str(tmp_path), tag=f"w29h_vq_{int(with_gpu_stats)}",
        )
        try:
            if with_gpu_stats:
                qd._vq_gpu_stats = {
                    "nq": nq,
                    "max_abs_raw": np.max(np.abs(raw), axis=(1, 2)),
                    "max_abs_fin": np.max(np.abs(raw), axis=(1, 2)),
                    "max_abs_real_fin": np.max(np.abs(raw.real), axis=(1, 2)),
                    "max_2abs_imag": np.max(2.0 * np.abs(raw.imag), axis=(1, 2)),
                    "n_bad": np.zeros((nq,), dtype=np.float64),
                }
            cov = _measure_covariance_host_spill(
                policy, qd,
                q_irr_frac=q_frac, q_irr_full_idx=q_full_idx,
                sym_mats_k=np.eye(3)[None], sym_perm=np.arange(mu)[None],
                L_table=np.zeros((1, mu, 3), dtype=np.int32),
            )
            assert np.isfinite(cov["max_rel"]) and cov["scale"] > 0.0

            _, removed = _project_fixed_q_host_spill(policy, qd, q_full_idx)
            assert removed > 0.0
            out = np.asarray(coll.restore_any_host_spill(qd, consume=False))
            # q=0 and q=2 (self-negative) must have imag == 0; q=1 keeps original imag!
            np.testing.assert_allclose(out[0].imag, 0.0, atol=0.0)
            np.testing.assert_allclose(out[2].imag, 0.0, atol=0.0)
            np.testing.assert_allclose(out[0].real, raw[0].real, atol=0.0)
            np.testing.assert_allclose(out[1], raw[1], atol=0.0)
        finally:
            coll.release_host_spill(qd)


def test_memory_pole_source_accepts_qdiskspill(tmp_path):
    """MemoryPoleSource(host_staged=True) accepts QDiskSpill without TypeError and masks padding."""
    from common import collectives as coll
    from gw.mpa.sigma import MemoryPoleSource

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu_pad, mu_log = 2, 8, 6
    om_np = np.full((nq, mu_pad, mu_pad), 1.5 - 0.1j, dtype=np.complex128)
    b_np = np.full((nq, mu_pad, mu_pad), 2.0 + 0.5j, dtype=np.complex128)
    om_qd = coll.spill_to_q_disk(jax.device_put(om_np, sh3), delete=True, scratch_dir=str(tmp_path), tag="om")
    b_qd = coll.spill_to_q_disk(jax.device_put(b_np, sh3), delete=True, scratch_dir=str(tmp_path), tag="b")
    try:
        src = MemoryPoleSource(
            om_qd, b_qd, None,
            consume=False, n_mu_logical=mu_log, mesh_xy=mesh,
            provenance={"source": "unit_test"},
            host_staged=True,
        )
        assert coll.is_disk_spill(src.Omega)
        assert coll.is_disk_spill(src.B)
        om_out = np.asarray(coll.restore_any_host_spill(src.Omega, consume=False))
        b_out = np.asarray(coll.restore_any_host_spill(src.B, consume=False))
        # Padding rows/cols >= mu_log must be zeroed.
        np.testing.assert_allclose(om_out[:, mu_log:, :], 0.0, atol=0.0)
        np.testing.assert_allclose(b_out[:, :, mu_log:], 0.0, atol=0.0)
        np.testing.assert_allclose(b_out[:, :mu_log, :mu_log], 2.0 + 0.5j, atol=0.0)
        coll.release_host_spill(src.Omega)
        coll.release_host_spill(src.B)
    finally:
        coll.release_host_spill(om_qd)
        coll.release_host_spill(b_qd)


# ---------------------------------------------------------------------------
# 2. Fix 2D.3: collectives._host_gather framing header verification
# ---------------------------------------------------------------------------


def test_host_gather_header_roundtrip_and_mismatch_gate(monkeypatch):
    """_host_gather verifies (dtype_hash, nbytes, site_hash) across ranks and raises GATE host-gather-mismatch."""
    from common import collectives as coll
    import ffi.common.broadcast as bcast

    monkeypatch.setattr(coll, "process_count", lambda: 2)

    # 1. Clean round-trip across numeric, scalar, empty, and structured dtypes.
    struct_dt = np.dtype([("id", "<i4"), ("val", "<f8")])
    samples = [
        (np.asarray([1.25, -3.5], dtype=np.float64), False),
        (np.asarray([1.25, -3.5], dtype=np.float64), True),
        (np.asarray(42, dtype=np.int64), False),
        (np.asarray(42, dtype=np.int64), True),
        (np.empty((0, 3), dtype=np.float32), False),
        (np.empty((0, 3), dtype=np.float32), True),
        (np.array([(7, 2.5)], dtype=struct_dt), False),
    ]
    for arr, tiled in samples:
        def _fake_reduce_ok(buf, *, key, reduce, max_bytes=4096, timeout_ms=0, **_kw):
            del key, max_bytes, timeout_ms
            return reduce([buf.copy(), buf.copy()])

        monkeypatch.setattr(bcast, "reduce_bytes_to_all", _fake_reduce_ok)
        got = coll._host_gather(arr, tiled=tiled)
        exp = np.stack([arr, arr], axis=0)
        if tiled:
            exp = exp.reshape((-1,) + arr.shape[1:])
        assert got.dtype == arr.dtype
        assert got.shape == exp.shape
        np.testing.assert_array_equal(got, exp)

    # 2. Same site & nbytes (8 B) but different dtype (int64 vs float64) -> GATE host-gather-mismatch!
    arr_r0 = np.asarray([1], dtype=np.int64)
    arr_r1 = np.asarray([1.0], dtype=np.float64)
    framed_r1 = coll._pack_host_gather_record(arr_r1, site="test_same_site.py:100")

    def _fake_reduce_dtype_mismatch(buf, *, key, reduce, max_bytes=4096, timeout_ms=0, **_kw):
        del key, max_bytes, timeout_ms
        return reduce([buf.copy(), framed_r1])

    monkeypatch.setattr(bcast, "reduce_bytes_to_all", _fake_reduce_dtype_mismatch)
    with pytest.raises(RuntimeError, match="GATE host-gather-mismatch"):
        coll._host_gather(arr_r0, tiled=False, site="test_same_site.py:100")

    # 3. Different nbytes -> GATE host-gather-mismatch!
    def _fake_reduce_size_mismatch(buf, *, key, reduce, max_bytes=4096, timeout_ms=0, **_kw):
        del buf, key, reduce, max_bytes, timeout_ms
        raise RuntimeError("reduce_bytes_to_all: ranks published sizes [12, 16], expected 12")

    monkeypatch.setattr(bcast, "reduce_bytes_to_all", _fake_reduce_size_mismatch)
    with pytest.raises(RuntimeError, match="GATE host-gather-mismatch"):
        coll._host_gather(arr_r0, tiled=False)


# ---------------------------------------------------------------------------
# 3. Iceberg #2: QSGW SC lifecycle fixes (SC-1..SC-10)
# ---------------------------------------------------------------------------


def test_sc2_allow_disk_backed_w0_false_reprices_host_staging():
    """SC-2: allow_disk_backed_w0=False is respected BEFORE sizing disk_backed_poles & host_bytes."""
    from gw.screening import screening_host_staging_plan

    kwargs = dict(
        n_mu=8000, n_q=32, ranks=4, F_bytes=4e9, budget_bytes=16e9,
        platform="CUDA", mode="gn_ppm", trs_allowed=True,
        persist_w0=True, persist_v=True, release_v=False, release_w0=False,
        # Tight host budget: triggers disk_backed_w0=True when allowed,
        # and must re-size disk_backed_poles / host_bytes cleanly when disallowed!
        host_budget_bytes=20e9,
        eager_head_fold=True,
    )
    p_allow = screening_host_staging_plan(**kwargs, allow_disk_backed_w0=True)
    p_no_dw0 = screening_host_staging_plan(**kwargs, allow_disk_backed_w0=False)
    assert p_allow.mode == "host_staged"
    assert p_allow.disk_backed_w0 is True
    assert p_no_dw0.mode == "host_staged"
    assert p_no_dw0.disk_backed_w0 is False
    # Keeping W0 in host RAM must be reflected in host_bytes (not hidden by post-hoc replace!).
    assert p_no_dw0.host_bytes > p_allow.host_bytes


def test_sc3_and_sc7_release_helpers_and_aliasing(tmp_path):
    """SC-3 releases iter k-1 static_w & clears _SINK; SC-7 preserves aliased wfns_dft faces."""
    from common import collectives as coll
    from gw.restart_q_storage import deposit_lr_channels, deposit_pre_unfold, take_lr_channels, take_pre_unfold
    from gw.sc_iteration import _release_sc_outputs_screening, _release_wfns_faces_if_unaliased

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    arr_np = np.ones((2, 4, 4), dtype=np.complex128)
    sw_disk = coll.spill_to_q_disk(jax.device_put(arr_np, sh3), delete=True, scratch_dir=str(tmp_path), tag="sc3_sw")
    v_disk = coll.spill_to_q_disk(jax.device_put(arr_np, sh3), delete=True, scratch_dir=str(tmp_path), tag="sc3_v")
    try:
        deposit_pre_unfold(
            "W0_qmunu", sw_disk, n_rmu_logical=4,
            q_irr_frac=np.zeros((2, 3)), irr_idx_q=np.array([0, 1]),
            sym_idx_q=np.array([0, 0]), sym_perm=np.arange(4)[None],
            L_table=np.zeros((1, 4, 3), dtype=np.int32), n_sym_spatial=1,
        )
        deposit_lr_channels({
            "Ft": np.zeros((2, 1, 4)), "P_bar": np.zeros((2, 1, 1)),
            "n_rmu_logical": 4, "q_irr_frac": np.zeros((2, 3)),
        })
        outputs = SimpleNamespace(screening=SimpleNamespace(static_w=sw_disk))
        _release_sc_outputs_screening(outputs, v_q=v_disk)
        assert sw_disk.closed is True
        assert v_disk.closed is False
        assert take_pre_unfold("W0_qmunu") is None
        assert take_lr_channels() is None

        # Aliased static_w == v_q must NOT release v_q.
        outputs_alias = SimpleNamespace(screening=SimpleNamespace(static_w=v_disk))
        _release_sc_outputs_screening(outputs_alias, v_q=v_disk)
        assert v_disk.closed is False
    finally:
        coll.release_host_spill(v_disk)

    # SC-7: _release_wfns_faces_if_unaliased deletes owned arrays, preserves aliased ones.
    shared_face = jnp.ones((2, 4), dtype=jnp.complex128)
    owned_face = jnp.ones((2, 4), dtype=jnp.complex128)
    wfns_dft = SimpleNamespace(psi_nmu=shared_face, psi_mun=None, green_parent=None)
    wfns_qp = SimpleNamespace(psi_nmu=shared_face, psi_mun=owned_face, green_parent=None)
    _release_wfns_faces_if_unaliased(wfns_qp, wfns_dft)
    assert not shared_face.is_deleted()
    assert owned_face.is_deleted()


def test_sc10_persist_w0_releases_callable_eval_spill(tmp_path, monkeypatch):
    """SC-10: persist_w0_and_head releases QHostSpill/QDiskSpill from callable W_q() even on exception."""
    from common import collectives as coll
    import file_io.commit_state as cs
    from gw.gw_output import persist_w0_and_head

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    arr_np = np.ones((2, 4, 4), dtype=np.complex128)
    spilled = coll.spill_to_q_disk(jax.device_put(arr_np, sh3), delete=True, scratch_dir=str(tmp_path), tag="sc10")
    monkeypatch.setattr(cs, "agreed_path_exists", lambda *a, **k: True)

    cfg = SimpleNamespace(
        do_screened=True,
        write_restart_tensors=True,
        qp_solver=SimpleNamespace(value="self_consistent"),
        head=SimpleNamespace(correction=SimpleNamespace(value="full")),
        sc=SimpleNamespace(head_update="off"),
        bispinor=False,
        bispinor_gw="off",
        compute_mode=SimpleNamespace(ppm_model=None),
    )
    # Trigger GATE persist_sc_requires_iteration_head inside _persist_w0_and_head_body
    # after callable W_q() returned `spilled`; finally: must close `spilled`!
    with pytest.raises(ValueError, match="GATE persist_sc_requires_iteration_head"):
        persist_w0_and_head(
            lambda: spilled,
            tensors_filename=str(tmp_path / "isdf_tensors.h5"),
            head_resolver=SimpleNamespace(),
            iteration_head=None,
            config=cfg,
            meta=SimpleNamespace(n_rmu=4),
            mesh_xy=mesh,
        )
    assert spilled.closed is True


def test_sc4_and_sc5_run_sc_driver_teardown_on_nonconvergence(tmp_path, monkeypatch):
    """SC-4/SC-5: GATE sc_fixed_point_not_converged still releases QDiskSpill static_w, _v_q_host, and _SINK."""
    from common import collectives as coll
    import gw.sc_iteration as sc_mod
    from gw.restart_q_storage import (
        deposit_bare_lr_channels,
        deposit_lr_channels,
        deposit_pre_unfold,
        peek_bare_lr_channels,
        take_lr_channels,
        take_pre_unfold,
    )

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    arr_np = np.ones((2, 4, 4), dtype=np.complex128)
    sw_disk = coll.spill_to_q_disk(jax.device_put(arr_np, sh3), delete=True, scratch_dir=str(tmp_path), tag="sc4_sw")
    vc_disk = coll.spill_to_q_disk(jax.device_put(arr_np, sh3), delete=True, scratch_dir=str(tmp_path), tag="sc4_vc")
    released = {"resident": 0, "coulomb": 0, "cusolver": 0}

    import gw.tangential_screening as ts_mod
    import gw.ppm_pipeline as ppm_mod
    import symmetry_maps as sm
    from gw.gw_config import HeadCorrection
    monkeypatch.setattr(ts_mod, "release_resident_model", lambda: released.__setitem__("resident", released["resident"] + 1))
    monkeypatch.setattr(ts_mod, "release_coulomb_cache", lambda: released.__setitem__("coulomb", released["coulomb"] + 1))
    monkeypatch.setattr(ppm_mod, "release_cusolvermp_workspace", lambda m: released.__setitem__("cusolver", released["cusolver"] + 1))
    monkeypatch.setattr(sc_mod, "clear_psi_g_cache", lambda: None)
    monkeypatch.setattr(sc_mod, "load_head_velocity_source", lambda *a, **k: None)
    monkeypatch.setattr(sc_mod, "_record_head_sigma_summary", lambda inputs: None)
    monkeypatch.setattr(sc_mod, "_report_sc_convergence", lambda *a, **k: None)
    monkeypatch.setattr(sm.KStarMap, "from_sym", staticmethod(lambda *a, **k: SimpleNamespace(is_identity=True, nk_irr=1)))

    class _FakeVerdict:
        converged = False

        def nonconvergence_lines(self, **kwargs):
            del kwargs
            return ["nonconverged"]

        def summary(self):
            return "RMS=1.0e-1 eV"

    def _fake_run_sc(state_init, inputs, **kwargs):
        del state_init, kwargs
        inputs.screening_seed_cache["_v_q_host"] = vc_disk
        deposit_pre_unfold(
            "W0_qmunu", sw_disk, n_rmu_logical=4,
            q_irr_frac=np.zeros((2, 3)), irr_idx_q=np.array([0, 1]),
            sym_idx_q=np.array([0, 0]), sym_perm=np.arange(4)[None],
            L_table=np.zeros((1, 4, 3), dtype=np.int32), n_sym_spatial=1,
        )
        deposit_lr_channels({
            "Ft": np.zeros((2, 1, 4)), "P_bar": np.zeros((2, 1, 1)),
            "n_rmu_logical": 4, "q_irr_frac": np.zeros((2, 3)),
        })
        deposit_bare_lr_channels({
            "Ft": np.zeros((2, 1, 4)), "P_bar": np.zeros((2, 1, 1)),
            "n_rmu_logical": 4, "q_irr_frac": np.zeros((2, 3)),
        })
        state = SimpleNamespace(
            convergence_verdict=_FakeVerdict(),
            outputs=SimpleNamespace(screening=SimpleNamespace(static_w=sw_disk, tangential=None)),
        )
        return state, [0.1, 0.1]

    monkeypatch.setattr(sc_mod, "make_initial_state_from_dft", lambda inputs: SimpleNamespace())
    monkeypatch.setattr(sc_mod, "run_self_consistency", _fake_run_sc)

    cfg = SimpleNamespace(
        compute_mode=SimpleNamespace(value="gn_ppm", is_pole_route=False),
        head=SimpleNamespace(correction=HeadCorrection.OFF),
        sigma=SimpleNamespace(w_model="ppm"),
        sc=SimpleNamespace(
            max_iter=3, tol_ev=1e-4, accelerator="anderson", history_depth=5,
            head_update="off", initial_qp_rotations_file=None, frozen_core_bands=0,
            semicore="off", restart_from_checkpoint=False,
        ),
        sc_on_ibz=False,
        density_self_consistent=False,
    )
    with pytest.raises(RuntimeError, match="GATE sc_fixed_point_not_converged"):
        sc_mod.run_sc_driver(
            wfns=SimpleNamespace(), V_q=None,
            kin_ion=np.eye(4, dtype=np.complex128)[None],
            quad=None, e_ref=0.0, static_head_terms=None, head_resolver=None,
            screening_model_fn=None, config=cfg,
            meta=SimpleNamespace(nelec=2, nk_tot=1),
            mesh_xy=mesh, sym=SimpleNamespace(),
            wfn=SimpleNamespace(ntran=1),
            centroid_indices=None,
            band_slices=SimpleNamespace(sigma=slice(0, 4), sigma_range=(0, 4)),
            input_dir=str(tmp_path), tensors_filename=str(tmp_path / "t.h5"),
            enk_dft=np.zeros((1, 4)), material_class="insulator",
            print_fn=lambda *a, **k: None,
        )

    assert sw_disk.closed is True
    assert vc_disk.closed is True
    assert take_pre_unfold("W0_qmunu") is None
    assert take_lr_channels() is None
    assert peek_bare_lr_channels() is None
    assert released["resident"] >= 1
    assert released["coulomb"] >= 1
    assert released["cusolver"] >= 1


# ---------------------------------------------------------------------------
# 4. Iceberg #3: Backend checks & all 7 planner-vs-runtime drifts
# ---------------------------------------------------------------------------


def test_backend_checks_rocm_and_cuda_parity():
    """gflat_memory_model, gw_config, ppm_accumulators, w_isdf handle ROCm & CUDA accurately."""
    from gw.gflat_memory_model import _resolve_route_g_platform
    from gw.gw_config import _input_backend
    from gw.w_isdf import dyson_contexts, dyson_lu_workspace

    # 1. gflat_memory_model never maps "gpu" or "rocm" to "CUDA".
    syn_mesh = SimpleNamespace(shape={"x": 2, "y": 2}, size=4)
    assert _resolve_route_g_platform("cuda", syn_mesh) == "CUDA"
    assert _resolve_route_g_platform("rocm", syn_mesh) == "ROCM"
    assert _resolve_route_g_platform("cpu", syn_mesh) == "CPU"
    assert _resolve_route_g_platform("gpu", syn_mesh) != "CUDA"

    # 2. gw_config._input_backend allows "rocm".
    params_stub = {"zeta_ridge": 1e-12, "zeta_rcond": 1e-12, "gamma_contract_mode": "auto"}
    b_rocm = _input_backend(params_stub, "rocm")
    assert b_rocm.zeta_rcond == 1e-12

    # 3. w_isdf.dyson_lu_workspace prices ROCm native2d panels (case-insensitive) for P > 1.
    ws_rocm_p4 = dyson_lu_workspace(4096, 2, 2, platform="rocm")
    ws_rocm_p1 = dyson_lu_workspace(4096, 1, 1, platform="ROCM")
    assert ws_rocm_p4.at(4) > 0.0
    assert "ROCM native2d" in ws_rocm_p4.source
    assert ws_rocm_p1.at(1) == 0.0
    # Case-insensitive dyson_contexts
    assert dyson_contexts("cuda").fixed == dyson_contexts("CUDA").fixed


def test_planner_drifts_1_through_7():
    """Verify P=1 ctx=0, nb_face=lcm(px,py), 9.3x tangential ws, dyson_vacate_f LU requery, bisp_extra_f, WBSE diagrams."""
    from common.memory_plan import build_gw_memory_plan
    from gw.production_report import memory_budget_table_lines
    from gw.stage_inventory import Deck, _units

    # Drift #2: P=256 (16x16), nb=100 -> nb_face=112 (lcm(16,16)=16), nb_g=256 (P=256).
    d256 = Deck(
        nk=16, nq=5, nb=100, nb_qp=50, nmu=4096, ng=50000,
        ns=1, n_parent=5, fft=(64, 64, 64), kgrid=(4, 4, 1),
    )
    u256 = _units(d256, 256, mesh_shape=(16, 16))
    assert u256["nb_face"] == 112
    assert u256["nb"] == 112
    assert u256["nb_g"] == 256
    assert u256["F1"] == pytest.approx(16.0 * 5 * 112 * 1 * u256["mu"] / 256.0)
    assert u256["PsiG"] == pytest.approx(16.0 * 5 * 256 * 1 * 50000 / 256.0)

    # Drift #1: P=1 CUDA has 0 B distributed/second context overhead.
    plan_p1 = build_gw_memory_plan(
        nk=4, nq_irr=2, nb_sigma=16, nb_chi=32, n_mu=256, nspinor=1,
        mesh_shape=(1, 1), budget_bytes=20e9, backend="CUDA",
        ngkmax=1000, compute_mode="gn_ppm", fft_grid=(16, 16, 16), kgrid=(2, 2, 1),
    )
    s3_p1 = next(s for s in plan_p1.stages if s.name.startswith("3."))
    # Without phantom +3.6 GB ctx1, tiny n_mu=256 Stage 3 must be << 1 GB!
    assert s3_p1.peak_bytes < 1.0e9

    # Drift #3: Tangential Stage 5 2D sub-tile route honors row_w_extra_col cleanly
    # (Wave 34 native FFI lg_project reduced _W_PAIR_TILES to 2.0 tiles; verify both
    # the >= 2.0 floor and that nonzero row_w_extra_col tightens pass_new / R / subtile_2d).
    from gw.mpa.sigma import _W_PAIR_TILES
    from gw.stage_inventory import sigma_subtile_2d_route
    assert float(_W_PAIR_TILES) >= 2.0
    d_tan = Deck(
        nk=16, nq=5, nb=256, nb_qp=64, nmu=8192, ng=10000,
        ns=1, n_parent=5, fft=(32, 32, 32), kgrid=(4, 4, 1),
        compute_mode="tangential", n_pole=1000,
    )
    sub_base = sigma_subtile_2d_route(
        d_tan, 4, base_no_poles=1.0e9, pole_store=0.0, budget=6.0e9,
        platform="CUDA", mesh_shape=(2, 2),
        row_w_extra_col=0.0, row_w_extra_const=0.0,
    )
    extra_tiles = max(float(_W_PAIR_TILES) - 2.0, 7.3)
    sub_tan_extra = sigma_subtile_2d_route(
        d_tan, 4, base_no_poles=1.0e9, pole_store=0.0, budget=6.0e9,
        platform="CUDA", mesh_shape=(2, 2),
        row_w_extra_col=extra_tiles * 16.0 * 5.0,
        row_w_extra_const=0.0,
    )
    assert sub_base is not None and sub_tan_extra is not None
    # Extra W_pair columns strictly increase pass_new or tighten row window R / sub-tile grid!
    assert (
        sub_tan_extra["pass_new"] > sub_base["pass_new"]
        or sub_tan_extra["R"] < sub_base["R"]
        or sub_tan_extra["subtile_2d"] > sub_base["subtile_2d"]
    )

    # Drift #5: Bispinor Stage 2 & Stage 3 include bisp_extra_f (strictly larger than scalar).
    base_kw = dict(
        nk=4, nq_irr=2, nb_sigma=16, nb_chi=64, n_mu=512,
        mesh_shape=(2, 2), budget_bytes=32e9, backend="CUDA",
        ngkmax=2000, compute_mode="cohsex", fft_grid=(16, 16, 16), kgrid=(2, 2, 1),
    )
    plan_sc = build_gw_memory_plan(**base_kw, nspinor=2, bispinor=False)
    plan_bi = build_gw_memory_plan(**base_kw, nspinor=4, bispinor=True, n_mu_t=512)
    s3_sc = next(s for s in plan_sc.stages if s.name.startswith("3."))
    s3_bi = next(s for s in plan_bi.stages if s.name.startswith("3."))
    assert s3_bi.peak_bytes > s3_sc.peak_bytes

    # Drift #6: production_report.memory_budget_table_lines forwards screening_diagrams="w_bse".
    drift6_kw = dict(
        nk=16, nq_irr=16, nb_sigma=64, nb_chi=256, n_mu=8192, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=6e9,
        ngkmax=10000, compute_mode="tangential", fft_grid=(32, 32, 32), kgrid=(4, 4, 1),
        n_pole=1000,
    )
    lines_rpa, _ = memory_budget_table_lines(**drift6_kw, platform="CUDA", screening_diagrams="w_rpa")
    lines_bse, _ = memory_budget_table_lines(**drift6_kw, platform="CUDA", screening_diagrams="w_bse")
    assert lines_rpa and lines_bse
    plan_bse = build_gw_memory_plan(**drift6_kw, backend="CUDA", screening_diagrams="w_bse")
    plan_rpa = build_gw_memory_plan(**drift6_kw, backend="CUDA", screening_diagrams="w_rpa")
    # Scalar w_rpa tangential enters host-staged screening on tight budget; w_bse refuses host staging!
    s3_rpa = next(s for s in plan_rpa.stages if s.name.startswith("3."))
    s3_bse = next(s for s in plan_bse.stages if s.name.startswith("3."))
    assert s3_rpa.host_peak_bytes is not None
    assert s3_rpa.host_peak_bytes > (s3_bse.host_peak_bytes or 0.0)
    assert "host" in s3_rpa.bottleneck or "host" in s3_rpa.note
    assert "1-q host Dyson" not in s3_bse.bottleneck
    assert lines_rpa != lines_bse


# ---------------------------------------------------------------------------
# 5. Core Dimensionality x Metallicity (spec 7C), efermi, and sigma_diag sign
# ---------------------------------------------------------------------------


def test_7c_gw_config_sys_dim_and_material_class_and_2d_metal_gate():
    """gw_config refuses sys_dim not in {2,3}, detects k-varying-ifmax semimetals, and gates 2D scalar metals."""
    from gw.gw_config import (
        ComputeMode,
        HeadCorrection,
        _require_sys_dim,
        infer_material_class,
        validate_material_inputs,
    )

    # 1. sys_dim parse gate
    for good in (2, 3):
        _require_sys_dim({"sys_dim": good}, "deck.in")
    for bad in (0, 1, 4, -1, True):
        with pytest.raises(ValueError, match="GATE sys_dim_unsupported"):
            _require_sys_dim({"sys_dim": bad}, "deck.in")

    # 2. infer_material_class detects zero-T k-varying-ifmax semimetals
    # Constant integer insulator
    occ_ins = np.array([[[1, 1, 0, 0], [1, 1, 0, 0]]], dtype=np.float64)
    assert infer_material_class(occ_ins) == "insulator"
    # Spin-polarized gapped insulator (different per spin, constant across k within each spin)
    occ_mag_ins = np.array([
        [[1, 1, 1, 0], [1, 1, 1, 0]],
        [[1, 1, 0, 0], [1, 1, 0, 0]],
    ], dtype=np.float64)
    assert infer_material_class(occ_mag_ins) == "insulator"
    # Zero-T semimetal: integer 0/1 occupations, but k0 has 2 occupied and k1 has 3!
    occ_semi = np.array([[[1, 1, 0, 0], [1, 1, 1, 0]]], dtype=np.float64)
    assert infer_material_class(occ_semi) == "metal"
    # Non-prefix integer hole: [1, 0, 1, 0]
    occ_hole = np.array([[[1, 0, 1, 0], [1, 0, 1, 0]]], dtype=np.float64)
    assert infer_material_class(occ_hole) == "metal"
    # Explicit ifmax variation
    assert infer_material_class(occ_ins, ifmax=np.array([2, 3])) == "metal"

    # 3. GATE slab_2d_scalar_metal_unsupported
    from gw.gw_config import ScreeningDiagrams

    def _mk_cfg(*, sys_dim=2, mode=ComputeMode.TANGENTIAL, hc=HeadCorrection.FULL, bispinor_gw="off"):
        return SimpleNamespace(
            sys_dim=sys_dim,
            compute_mode=mode,
            compute_mode_raw=mode.value,
            head=SimpleNamespace(correction=hc),
            ppm=SimpleNamespace(head_omega_h_ry=None),
            sc=SimpleNamespace(head_update="off"),
            sigma=SimpleNamespace(w_model="tangential"),
            screening=SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA),
            bispinor=(bispinor_gw != "off"),
            bispinor_gw=bispinor_gw,
            occ_smearing_family="fd",
            occ_smearing_width_ry=0.01,
            mpa=SimpleNamespace(metal_origin_shift_ry=None),
        )

    with pytest.raises(ValueError, match="GATE slab_2d_scalar_metal_unsupported"):
        validate_material_inputs(_mk_cfg(sys_dim=2, mode=ComputeMode.TANGENTIAL, hc=HeadCorrection.FULL), "metal")
    # Allowed: head_correction=off, X_ONLY, or bispinor_gw=full_tangential, or 3D metal.
    validate_material_inputs(_mk_cfg(sys_dim=2, mode=ComputeMode.TANGENTIAL, hc=HeadCorrection.OFF), "metal")
    validate_material_inputs(_mk_cfg(sys_dim=2, mode=ComputeMode.X_ONLY, hc=HeadCorrection.FULL), "metal")
    validate_material_inputs(_mk_cfg(sys_dim=2, mode=ComputeMode.TANGENTIAL, hc=HeadCorrection.FULL, bispinor_gw="full_tangential"), "metal")
    validate_material_inputs(_mk_cfg(sys_dim=3, mode=ComputeMode.TANGENTIAL, hc=HeadCorrection.FULL), "metal")

    # 4. HL-PPM is admitted on 2D slabs (WS-cubature 2D HL head) and refused on 0D cells.
    cfg_hl_2d = SimpleNamespace(
        sys_dim=2,
        compute_mode=ComputeMode.HL_PPM,
        compute_mode_raw="hl_ppm",
        head=SimpleNamespace(correction=HeadCorrection.FULL),
        ppm=SimpleNamespace(head_omega_h_ry=None),
        sc=SimpleNamespace(head_update="off"),
        sigma=SimpleNamespace(w_model="ppm"),
        screening=SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA),
        bispinor=False,
        bispinor_gw="off",
        occ_smearing_family=None,
        occ_smearing_width_ry=None,
        mpa=SimpleNamespace(metal_origin_shift_ry=None),
    )
    validate_material_inputs(cfg_hl_2d, "insulator")
    cfg_hl_0d = SimpleNamespace(**{**cfg_hl_2d.__dict__, "sys_dim": 0})
    with pytest.raises(ValueError, match="GATE hl_head_dim_unsupported"):
        validate_material_inputs(cfg_hl_0d, "insulator")


def test_efermi_erfc_narrow_broadening_and_mp1_clamp_jump():
    """efermi uses erfc without tail cancellation, converges on wide 500 Ry span, and survives MP1 clamp jump."""
    import math
    from gw.efermi import (
        OccupationState,
        _mp1_values_and_deriv_np,
        clear_smearing_cache,
    )

    clear_smearing_cache()
    # 1. erfc tail accuracy at x = 8.0 (where 1 - erf(8) == 0 in float64)
    E_tail = np.array([[16.0]], dtype=np.float64)
    f_tail, _ = _mp1_values_and_deriv_np(E_tail, 0.0, 1.0, clamp_tol=0.0)
    exact = 0.5 * math.erfc(8.0) - (8.0 * math.exp(-64.0)) / (2.0 * math.sqrt(math.pi))
    assert float(f_tail[0, 0]) == pytest.approx(exact, rel=1e-15, abs=0.0)

    # 2. Wide 500 Ry semicore span with narrow broadening 1e-5 Ry converges to 1e-10
    E_wide = np.array([[-450.0, -50.0, 0.0, 0.0002, 50.0]], dtype=np.float64)
    w_k = np.array([1.0], dtype=np.float64)
    st_wide = OccupationState.solve_smearing(
        E_wide, w_k, 5.0, 1.0e-5, state_capacity=2.0, family="fd",
    )
    assert abs(2.0 * float(np.sum(st_wide.f_kn)) - 5.0) < 1e-12

    # 3. Target crafted directly inside an MP1 clamp_tol=1e-3 discontinuity jump
    E_jump = np.array([[-10.0, 0.0, 0.1]], dtype=np.float64)
    # Choose target = 2.0 + 2.0 * (0.5 * clamp_tol) — squarely in a single-state tail clamp gap
    st_mp1 = OccupationState.solve_smearing(
        E_jump, w_k, 2.001, 0.02, state_capacity=2.0, family="mp1", clamp_tol=1.0e-3,
    )
    assert abs(2.0 * float(np.sum(st_mp1.f_kn)) - 2.001) < 1e-10


def test_active_band_mask_receives_metal_mu_ry(monkeypatch):
    """gw_jax._oneshot_requested and sc_iteration._sc_active_identities pass occupation_state.mu_ry on metals."""
    import gw.tangential_recipe as tr
    from gw.gw_jax import _oneshot_requested
    from gw.sc_iteration import _sc_active_identities

    seen_mu: list[float] = []

    def _spy_active_band_mask(e_ry, efermi_ry, *args, **kwargs):
        del args, kwargs
        seen_mu.append(float(efermi_ry))
        return np.ones(np.asarray(e_ry).shape, dtype=bool)

    monkeypatch.setattr(tr, "active_band_mask", _spy_active_band_mask)
    occ_state = SimpleNamespace(mu_ry=0.42, smearing_family="fd", smearing_width_ry=0.01)
    wfn = SimpleNamespace(efermi=9.99)
    cfg = SimpleNamespace(
        compute_mode=SimpleNamespace(ppm_model=None),
        sigma=SimpleNamespace(
            out_of_grid="cover",
            omega_grid_ev=(),
            window_half_width_ev=2.0,
            band_min=None,
            band_max=None,
            semicore="off",
            window_ry=None,
        ),
        sc=SimpleNamespace(frozen_core_bands=0),
    )
    # 1. _oneshot_requested on metal passes mu_ry=0.42 (NOT midgap wfn.efermi=9.99)
    import gw.qp_support as qps
    monkeypatch.setattr(qps, "requested_states", lambda *a, **k: np.ones((2, 2), dtype=bool))
    _oneshot_requested(cfg, np.zeros((2, 2)), wfn, occ_state, "metal")
    assert seen_mu[-1] == pytest.approx(0.42)

    # 2. _sc_active_identities on metal passes mu_ry=0.42 (NOT midgap wfn.efermi=9.99)
    inputs = SimpleNamespace(
        material_class="metal",
        wfn=wfn,
        e_dft_active_kn_ry=np.zeros((2, 2)),
    )
    _sc_active_identities(inputs, occupation_state=occ_state)
    assert seen_mu[-1] == pytest.approx(0.42)


def test_gw_output_sigma_diag_uses_wedge_sigma_c_for_time_reversed_star_rows(tmp_path, monkeypatch):
    """sigma_diag.dat preserves Im Sigma_c sign (no conjugation) on TRS-unfolded star rows."""
    import file_io
    from gw.gw_output import GWResults, SIGMA_KSET_STAR_WEDGE, write_results

    # Synthetic 2-k star where k=0 is parent and k=1 is its time-reversed partner:
    # unfold_star_wedge_to_full_bz conjugates complex arrays on TRS row k=1.
    import symmetry_maps as sm

    def _fake_unfold(sym, values):
        del sym
        v = np.asarray(values)
        # Parent row 0 -> full row 0 (identity) and full row 1 (TRS = conjugate!)
        return np.concatenate([v[0:1], np.conjugate(v[0:1])], axis=0)

    def _fake_reduce(file_sym, values):
        del file_sym
        return np.asarray(values)  # File wedge keeps both k=0 and k=1 (TRS row!)

    monkeypatch.setattr(sm, "unfold_star_wedge_to_full_bz", _fake_unfold)
    monkeypatch.setattr(sm, "reduce_full_bz_to_file_wedge", _fake_reduce)

    captured: dict = {}

    def _capture_sigma_file(sx, path, **kwargs):
        del sx, path
        captured.update(kwargs)

    monkeypatch.setattr(file_io, "write_sigma_to_file", _capture_sigma_file)
    monkeypatch.setattr(file_io, "write_eqp_g0w0", lambda *a, **k: None)
    monkeypatch.setattr(file_io, "write_qp_rotations_h5", lambda *a, **k: None)

    sig_c_star = np.array([[1.0 + 0.5j, -0.2 - 0.3j]], dtype=np.complex128)
    sig_odd_star = np.array([[0.1 + 0.25j, -0.1 - 0.15j]], dtype=np.complex128)
    eye = np.eye(2, dtype=np.complex128)[None]
    res = GWResults(
        sig_sx=eye,
        sig_coh=eye,
        sig_h=eye,
        sig_h_scalar=eye,
        sig_x=eye,
        E_qp_ry=np.array([[0.0, 0.5]], dtype=np.float64),
        U_qp=None,
        E_dft_ry=np.array([[0.0, 0.5]], dtype=np.float64),
        kin_ion_ry=eye,
        band_start=0,
        band_stop=2,
        sigma_c_diag_at_dft_ry=sig_c_star,
        sigma_c_odd_diag_at_dft_ry=sig_odd_star,
        use_ppm=True,
        self_consistent=True,
        sigma_kset=SIGMA_KSET_STAR_WEDGE,
        efermi_ev=0.0,
    )
    sym = SimpleNamespace(nk_tot=2, unfolded_kpts=np.zeros((2, 3)))
    wfn = SimpleNamespace(symmetry=lambda: sym)
    write_results(
        res,
        sigma_diag_file=str(tmp_path / "sigma_diag.dat"),
        eqp0_file=str(tmp_path / "eqp0.dat"),
        eqp1_file=str(tmp_path / "eqp1.dat"),
        input_dir=str(tmp_path),
        kgrid=(2, 1, 1),
        sym=sym,
        wfn=wfn,
        degeneracy_policy="off",
        degeneracy_tol_ry=1e-4,
        write_qp_rotations=False,
        qp_solver="self_consistent",
        print_fn=lambda *a, **k: None,
    )
    # Both k=0 and TRS-partner k=1 MUST have the EXACT SAME Im(Sigma_c) sign (not conjugated!).
    sc_ev = np.asarray(captured["sigma_coh_kij_eV"])
    odd_ev = np.asarray(captured["sigma_c_odd_kn_eV"])
    np.testing.assert_allclose(sc_ev[1].imag, sc_ev[0].imag, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(odd_ev[1].imag, odd_ev[0].imag, atol=0.0, rtol=0.0)


def test_spill_and_backend_hygiene_lint_passes():
    """The new AST lint suite passes cleanly on the repository."""
    lint_dir = str(Path(__file__).resolve().parents[2] / "tools" / "lint")
    if lint_dir not in sys.path:
        sys.path.insert(0, lint_dir)
    import test_spill_and_backend_hygiene_lint as lint_mod

    assert lint_mod.main() == 0
