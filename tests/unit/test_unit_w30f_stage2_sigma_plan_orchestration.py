"""Wave 30F unit tests: Stage-2 Sigma, SubTile2D, MemoryPlan, Driver Orchestration & AST Seals.

Covers every P0, P1, P2, Iceberg, and slop-consolidation fix across:
- ``src/gw/gw_init.py`` (P0-1, P0-2, P0-3, Icebergs #1/#2, P1-6, P1-7, P1-9, P2-3)
- ``src/gw/gw_output.py`` & ``src/gw/gw_jax.py`` (P0-7, P0 Iceberg, P1-8, P1-9, slop dedup)
- ``src/gw/{mpa/sigma,mpa/sector_sigma,ppm_sigma,cohsex_sigma,ppm_accumulators,subtile_stream,sigma_dispatch}.py``
  (P0-4, P0-5, P0-6, P0-8, Iceberg #3, P1-1..P1-4, P1-10..P1-13, P2-1, P2-2, sector_sigma icebergs)
- ``src/common/memory_plan.py`` & ``src/gw/stage_inventory.py`` (P1-5, P1-6, P1-7, P1-3(5))
"""
from __future__ import annotations

import gc
import inspect
from types import SimpleNamespace
from unittest import mock

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _cpu_mesh_1x1() -> Mesh:
    devs = np.array(jax.devices("cpu")[:1]).reshape(1, 1)
    return Mesh(devs, ("x", "y"))


def _fake_mesh(
    px: int,
    py: int,
    platform: str = "gpu",
    device_kind: str = "NVIDIA A100",
) -> SimpleNamespace:
    d0 = SimpleNamespace(platform=platform, device_kind=device_kind)
    return SimpleNamespace(shape={"x": px, "y": py}, size=px * py, local_devices=(d0,))


# =============================================================================
# 1. src/gw/gw_init.py
# =============================================================================


def _make_cfg(
    *,
    compute_mode=None,
    bispinor: bool = False,
    bispinor_gw: str = "bare_transverse",
    restart: bool = False,
    write_restart_tensors: bool = True,
    diagrams=None,
    zeta_nband=None,
    self_consistent: bool = False,
):
    from gw.gw_config import ComputeMode, ScreeningDiagrams

    cm = ComputeMode.GN_PPM if compute_mode is None else compute_mode
    diag = ScreeningDiagrams.W_RPA if diagrams is None else diagrams
    return SimpleNamespace(
        compute_mode=cm,
        bispinor=bool(bispinor),
        bispinor_gw=bispinor_gw,
        restart=bool(restart),
        write_restart_tensors=bool(write_restart_tensors),
        zeta_nband=zeta_nband,
        self_consistent=bool(self_consistent),
        screening=SimpleNamespace(diagrams=diag),
        head=SimpleNamespace(
            mode="off",
            mc_average_placement="off",
            bare_coulomb_cutoff=None,
            zeta_cutoff=None,
        ),
        paths=SimpleNamespace(centroids_file_current=None),
        sigma=SimpleNamespace(w_model="auto"),
        ppm=SimpleNamespace(model="gn"),
        mpa=SimpleNamespace(n_poles=4),
        raw_input_keys=frozenset(),
        sys_dim=3,
        coulomb_truncation=None,
        qp_solver=None,
    )


def test_p0_1_bispinor_restart_provenance_includes_transverse_basis(monkeypatch):
    """P0-1: _enforce_restart_provenance must include n_rmu_transverse & centroids_transverse_md5."""
    from gw import gw_init
    from gw.gw_config import ComputeMode

    captured = {}

    monkeypatch.setattr(gw_init, "_centroid_table_md5", lambda *a, **kw: "charge_md5_abc")
    monkeypatch.setattr(
        gw_init,
        "_transverse_centroid_identity",
        lambda cfg, meta, sym, mesh_xy: {"n_rmu": 64, "centroids_md5": "deadbeef12345678"},
    )

    import file_io.tagged_arrays as ta

    def _spy_build(*, wfn, cfg, meta, sections, extras):
        captured["extras"] = extras
        return {"basis": dict(extras["basis"]), "wfn": dict(extras["wfn"])}

    def _spy_verify(stored, expected, **kw):
        captured["verify_ignore"] = kw.get("ignore_keys")
        captured["expected"] = expected

    monkeypatch.setattr(ta, "build_artifact_identity", _spy_build)
    monkeypatch.setattr(ta, "verify_artifact_identity", _spy_verify)
    monkeypatch.setattr(ta, "coulomb_policy_from_config", lambda cfg, meta: {"kind": "bare"})
    monkeypatch.setattr(ta, "compare_coulomb_policy", lambda a, b: [])

    cfg = _make_cfg(compute_mode=ComputeMode.TANGENTIAL, bispinor=True)
    meta = SimpleNamespace(
        n_rmu=32,
        n_rmu_padded=32,
        nspinor=4,
        nk_tot=1,
        kgrid=(1, 1, 1),
        fft_grid=(4, 4, 4),
        mu_basis=SimpleNamespace(lattice=np.eye(3)),
    )
    wfn = SimpleNamespace(filename="wfn.h5")
    sym = SimpleNamespace()
    band_slices = SimpleNamespace(b0=0, b1=2, b2=4, b3=6, b4=8, b4_logical=8, b4_chi=8, b4_sigma=8)
    rs = SimpleNamespace(
        kgrid=(1, 1, 1),
        nspinor=4,
        artifact_identity={"basis": {"n_rmu_charge": 32}},
        coulomb_policy={"kind": "bare"},
        wfn_fingerprint_binding=None,
        charge_zeta_identity=None,
    )

    gw_init._enforce_restart_provenance(
        rs,
        cfg=cfg,
        meta=meta,
        wfn=wfn,
        sym=sym,
        band_slices=band_slices,
        centroid_indices=np.arange(32, dtype=np.int32),
        mesh_xy=_cpu_mesh_1x1(),
        tensors_filename="restart.h5",
    )

    basis = captured["extras"]["basis"]
    assert basis["n_rmu_transverse"] == 64
    assert basis["centroids_transverse_md5"] == "deadbeef12345678"
    assert captured["verify_ignore"]["basis"] == ()


def test_p0_2_restart_zeta_identity_passes_screening_diagrams_and_transverse(monkeypatch):
    """P0-2: both restart identity helpers forward screening_diagrams and transverse_identity."""
    from gw import gw_init
    from gw.gw_config import ComputeMode, ScreeningDiagrams

    band_range_calls = []
    prov_calls = []

    def _spy_band_ranges(*args, **kwargs):
        band_range_calls.append(kwargs.get("screening_diagrams"))
        return ((0, 8), (0, 8))

    def _spy_zeta_prov(**kwargs):
        prov_calls.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr(gw_init, "zeta_fit_band_ranges", _spy_band_ranges)
    monkeypatch.setattr(gw_init, "_zeta_fit_provenance", _spy_zeta_prov)
    monkeypatch.setattr(gw_init, "charge_zeta_identity", lambda prov, **kw: {"prov": prov})
    monkeypatch.setattr(
        gw_init,
        "_transverse_centroid_identity",
        lambda cfg, meta, sym, mesh_xy: {"n_rmu": 48, "centroids_md5": "cafebabe00001111"},
    )

    cfg = _make_cfg(
        compute_mode=ComputeMode.TANGENTIAL,
        bispinor=True,
        diagrams=ScreeningDiagrams.W_BSE,
    )
    meta = SimpleNamespace(
        n_rmu=16, n_rmu_padded=16, nspinor=4, nk_tot=1, fft_grid=(4, 4, 4),
        ecutwfc=10.0, ecutrho=40.0,
    )
    wfn = SimpleNamespace(filename="wfn.h5", ecutwfc=10.0, ecutrho=40.0, band_norms=None)
    sym = SimpleNamespace(q_irr_full_idx=np.array([0], dtype=np.int32))
    band_slices = SimpleNamespace(b0=0, b1=2, b2=4, b3=6, b4=8, b4_chi=8, b4_sigma=8)

    out = gw_init._expected_charge_zeta_identity_for_restart(
        wfn=wfn,
        sym=sym,
        meta=meta,
        cfg=cfg,
        band_slices=band_slices,
        mesh_xy=_cpu_mesh_1x1(),
    )
    assert band_range_calls == [ScreeningDiagrams.W_BSE]
    assert prov_calls[0]["transverse_identity"] == {"n_rmu": 48, "centroids_md5": "cafebabe00001111"}
    assert out == {"prov": {"ok": True}}


def test_p0_3_compute_photon_vq_opens_zeta_c_path_for_bispinor_fit_v(monkeypatch, tmp_path):
    """P0-3: _compute_photon_vq must open ZetaLoader on zeta_C_path, not raw BispinorFitV."""
    from gw import gw_init
    from gw.gw_config import ComputeMode
    from gw.v_q_bispinor import BispinorFitV

    opened_paths = []

    class _StopAfterLoader(Exception):
        pass

    def _spy_loader(path, **kw):
        opened_paths.append(path)
        raise _StopAfterLoader()

    import file_io.centroids as fic
    import file_io.restart_bundle as rb
    from gw import v_q_bispinor as vqb

    from gw import gw_init_vcoul as _gw_init_vcoul
    monkeypatch.setattr(fic, "load_centroids", lambda *a, **kw: (None, np.arange(8, dtype=np.int32), None))
    monkeypatch.setattr(fic, "read_centroid_table", lambda *a, **kw: (None, np.arange(8, dtype=np.int32), (4, 4, 4), 8))
    monkeypatch.setattr(_gw_init_vcoul, "ZetaLoader", _spy_loader)
    monkeypatch.setattr(_gw_init_vcoul, "_bispinor_tt_head", lambda c: "off")
    monkeypatch.setattr(_gw_init_vcoul, "_bispinor_v_policy", lambda c, m: "bare")
    monkeypatch.setattr(
        vqb,
        "compute_V_q_bispinor_g_flat_to_h5",
        lambda **kw: ("dummy_bispinor_v", (np.zeros((1, 8)),)),
    )
    monkeypatch.setattr(rb, "read_photon_charge", lambda *a, **kw: None)

    # Real BispinorFitV instance with tt populated and cc=None -> reaches
    # `ZetaLoader(zeta_C_path, ...)` and must pass the string path, not BispinorFitV.
    fit_v = BispinorFitV(str(tmp_path / "correct_zeta_C.h5"))
    fit_v.cc = None
    fit_v.tt = object()
    fit_v.n_rmu_T = 8
    cfg = _make_cfg(compute_mode=ComputeMode.TANGENTIAL, bispinor=True)
    cfg.head.mc_average_vcoul_body = False
    cfg.memory = SimpleNamespace(vq_g_chunk_size=0)
    meta = SimpleNamespace(
        n_rmu=8, n_rmu_padded=8, nspinor=4, nk_tot=1, fft_grid=(4, 4, 4),
        kgrid=(1, 1, 1), cell_volume=1.0, sys_dim=3, current_basis_rows=None,
        mu_basis=SimpleNamespace(lattice=(4, 4, 4)),
    )
    sym = SimpleNamespace(q_irr_full_idx=np.array([0], dtype=np.int32))
    wfn = SimpleNamespace(bvec=np.eye(3), ngkmax=4)

    with pytest.raises(_StopAfterLoader):
        gw_init._compute_photon_vq(
            np.eye(3),
            np.arange(8, dtype=np.int32),
            cfg,
            _cpu_mesh_1x1(),
            meta,
            lambda *a, **kw: None,
            sym,
            1.0,
            wfn,
            [str(tmp_path / "zt0.h5"), str(tmp_path / "zt1.h5"), str(tmp_path / "zt2.h5")],
            str(tmp_path),
            fit_v,
        )
    assert opened_paths == [str(tmp_path / "correct_zeta_C.h5")]


def test_iceberg_1_2_coulomb_on_wedge_agreed_live_host_and_dropped_pad_stats(monkeypatch):
    """Icebergs #1/#2: _coulomb_on_wedge cross-rank agrees live_host and drops poisoned pad stats."""
    from common import collectives as _coll
    from gw import gw_init
    from lxkit import memory as _lx_mem

    mesh = _cpu_mesh_1x1()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    monkeypatch.setattr(_lx_mem, "room", lambda **kw: int(16e9))
    monkeypatch.setattr(_lx_mem, "admit", lambda *a, **kw: None)

    arr = jax.device_put(np.arange(2 * 4 * 4, dtype=np.complex128).reshape(2, 4, 4), sh)
    v_spill = _coll.spill_to_q_host(arr)
    v_spill._vq_gpu_stats = {
        "shape": (2, 4, 4),
        "n_bad": np.array([7, 0], dtype=np.int64),  # poisoned by dropped pad slots!
        "n_nan": np.array([0, 0], dtype=np.int64),
        "max_abs_fin": np.array([1.0, 1.0], dtype=np.float64),
        "max_abs_raw": np.array([1.0, 1.0], dtype=np.float64),
        "max_2abs_imag": np.array([0.0, 0.0], dtype=np.float64),
        "max_abs_real_fin": np.array([1.0, 1.0], dtype=np.float64),
    }

    agreed_calls = []
    from runtime import aot_memory

    orig_agreed = aot_memory.agreed_chunk

    def _spy_agreed(val):
        agreed_calls.append(int(val))
        return orig_agreed(val)

    monkeypatch.setattr(aot_memory, "agreed_chunk", _spy_agreed)

    class _FakeBasisDrop:
        is_identity = False
        n_packed = 2
        n_logical = 2
        n_canonical = 4

    from gw import gw_init_vcoul as _gw_init_vcoul
    meta = SimpleNamespace(mu_basis=_FakeBasisDrop(), n_rmu=2)
    monkeypatch.setattr(
        _gw_init_vcoul,
        "_pack_coulomb_program",
        lambda b, sp, consume=True: jax.jit(lambda x: x[:, :2, :2]),
    )

    op = gw_init._coulomb_on_wedge(v_spill, q_tables=None, meta=meta, consume=False)
    expected_nbytes = int(_coll.q_host_spill_nbytes(v_spill))
    assert -expected_nbytes in agreed_calls
    # Dropped pad slots -> poisoned stats MUST NOT be copied onto packed_host!
    assert getattr(op.values, "_vq_gpu_stats", None) is None

    # No pad slots dropped (n_can == n_logical == n_packed == 4) -> clean stats ARE preserved.
    class _KeepAllBasis:
        is_identity = False
        n_packed = 4
        n_logical = 4
        n_canonical = 4

    arr_b = jax.device_put(np.arange(2 * 4 * 4, dtype=np.complex128).reshape(2, 4, 4), sh)
    v_spill_b = _coll.spill_to_q_host(arr_b)
    v_spill_b._vq_gpu_stats = {
        "shape": (2, 4, 4),
        "n_bad": np.array([0, 0], dtype=np.int64),
        "n_nan": np.array([0, 0], dtype=np.int64),
        "max_abs_fin": np.array([2.0, 2.0], dtype=np.float64),
        "max_abs_raw": np.array([2.0, 2.0], dtype=np.float64),
        "max_2abs_imag": np.array([0.0, 0.0], dtype=np.float64),
        "max_abs_real_fin": np.array([2.0, 2.0], dtype=np.float64),
    }
    monkeypatch.setattr(
        _gw_init_vcoul,
        "_pack_coulomb_program",
        lambda b, sp, consume=True: jax.jit(lambda x: x),
    )
    op_b = gw_init._coulomb_on_wedge(
        v_spill_b, q_tables=None, meta=SimpleNamespace(mu_basis=_KeepAllBasis(), n_rmu=4), consume=False,
    )
    out_stats = getattr(op_b.values, "_vq_gpu_stats", None)
    assert out_stats is not None
    assert out_stats["shape"] == (2, 4, 4)
    assert np.array_equal(out_stats["n_bad"], np.array([0, 0], dtype=np.int64))


def test_p1_6_p1_7_gw_init_x_only_restart_1x_face_and_no_dead_tier_pin(monkeypatch):
    """P1-6/P1-7: X_ONLY restart uses 1*F1 on square non-bispinor mesh (2*F1 on rect), no dead tier_pin."""
    from gw import gw_init
    from gw.gw_config import ComputeMode

    mesh = _fake_mesh(2, 2, platform="gpu", device_kind="NVIDIA A100")
    meta = SimpleNamespace(
        nk_tot=8, n_rmu=2000, n_rmu_padded=2000, nspinor=2,
        b_id_0=0, b_id_4=100, nb_sigma=100,
    )
    sym = SimpleNamespace(
        q_irr_full_idx=np.arange(8, dtype=np.int32),
        parent_k_domain="ibz",
        nk_red=4,
    )

    qm = 8 * 16.0 * 2000 * 2000 / 4.0
    f1 = 16.0 * 4 * 100 * 2 * 2000 / 4.0
    mid_budget = qm + 1.5 * f1

    monkeypatch.setattr("common.gpu_utils.device_budget_bytes", lambda: mid_budget)
    monkeypatch.setattr("distrib_la.mesh_platform", lambda m: "CUDA")

    cfg_scalar = _make_cfg(compute_mode=ComputeMode.X_ONLY, bispinor=False)
    assert gw_init._should_return_v_host_spill_restart(cfg_scalar, meta, mesh, sym) is False

    mesh_rect = _fake_mesh(1, 4, platform="gpu", device_kind="NVIDIA A100")
    assert gw_init._should_return_v_host_spill_restart(cfg_scalar, meta, mesh_rect, sym) is True

    assert "tier_pin_policy" not in inspect.getsource(gw_init._should_return_v_host_spill)
    assert "tier_pin_policy" not in inspect.getsource(gw_init._should_return_v_host_spill_restart)


def test_p1_9_p2_3_init_exception_unwind_and_coulomb_ahead_cleared():
    """P1-9/P2-3: ZStore unwind on exception, restart V_qmunu spill release, _COULOMB_AHEAD cleared."""
    from gw import gw_init

    src_fresh = inspect.getsource(gw_init._prepare_fresh_parent_faces)
    assert "_ParentFacesUnwind" in src_fresh
    assert ".close()" in src_fresh

    src_restart = inspect.getsource(gw_init._read_authenticated_restart)
    assert "release_host_spill" in src_restart

    cancelled = []

    class _FakeFut:
        def cancel(self):
            cancelled.append(True)
            return True

    from gw.gw_config import ComputeMode

    gw_init._COULOMB_AHEAD.clear()
    gw_init._COULOMB_AHEAD[("sentinel",)] = _FakeFut()
    with pytest.raises(RuntimeError, match="boom"):
        with mock.patch.object(gw_init, "_prepare_restart_isdf", side_effect=RuntimeError("boom")):
            gw_init.prepare_isdf_and_wavefunctions(
                cfg=_make_cfg(restart=True, compute_mode=ComputeMode.GN_PPM),
                wfn=SimpleNamespace(filename="wfn.h5"),
                sym=SimpleNamespace(),
                meta=SimpleNamespace(b_id_4_user=8, nspinor=1),
                centroid_indices=np.arange(4, dtype=np.int32),
                band_slices=SimpleNamespace(b0=0, b1=2, b2=4, b3=6, b4=8),
                mesh_xy=_cpu_mesh_1x1(),
                tmp_dir="/tmp",
                tensors_filename="none.h5",
                print0=lambda *a, **kw: None,
            )
    assert len(gw_init._COULOMB_AHEAD) == 0
    assert cancelled == [True]


# =============================================================================
# 2. src/gw/gw_output.py & src/gw/gw_jax.py
# =============================================================================


def test_p0_7_stamp_w0_route_respects_write_restart_tensors_false(tmp_path, monkeypatch):
    """P0-7: stamp_w0_route must NOT open HDF5 when write_restart_tensors=False."""
    from gw import gw_output
    from gw.gw_config import ComputeMode

    h5_path = str(tmp_path / "tensors.h5")
    with h5py.File(h5_path, "w") as f:
        f.attrs["sentinel"] = 1

    opened = []
    import file_io.commit_state as cs

    orig_open = cs.open_h5_settled

    def _spy_open(*a, **kw):
        opened.append((a, kw))
        return orig_open(*a, **kw)

    monkeypatch.setattr(cs, "open_h5_settled", _spy_open)

    cfg_off = _make_cfg(
        compute_mode=ComputeMode.GN_PPM,
        write_restart_tensors=False,
    )
    gw_output.stamp_w0_route(h5_path, cfg_off)
    assert opened == []
    with h5py.File(h5_path, "r") as f:
        assert "gw_compute_mode" not in f.attrs

    cfg_on = _make_cfg(
        compute_mode=ComputeMode.GN_PPM,
        write_restart_tensors=True,
    )
    gw_output.stamp_w0_route(h5_path, cfg_on)
    assert len(opened) == 1
    with h5py.File(h5_path, "r") as f:
        assert f.attrs["gw_compute_mode"] == "gn_ppm"


def test_p0_iceberg_direct_w0_slab_writer_exit_guards_drain_and_context_error():
    """P0 Iceberg: DirectW0SlabWriter.__exit__ skips drain on error AND poisons io._context_error."""
    from gw.gw_output import DirectW0SlabWriter

    class _FakeBackend:
        def __init__(self):
            self._context_error = None

    class _FakeIO:
        def __init__(self):
            self._context_error = None
            self._backend = _FakeBackend()
            self.closed = False
            self.exited_with = None

        def close(self):
            self.closed = True

        def __exit__(self, exc_type, exc, tb):
            self.exited_with = (exc_type, exc)
            self._context_error = exc
            self._backend._context_error = exc
            self.closed = True

    # Case 1: External exception inside `with` block -> MUST NOT call _drain_pending_slab()!
    io1 = _FakeIO()
    w1 = DirectW0SlabWriter(
        "dummy.h5", src_shape=(2, 4, 4), n_rmu_logical=4, mesh=_cpu_mesh_1x1(), slab_io=io1,
    )
    w1._io = io1
    w1._owns_io = True
    w1._has_pending_write = True
    drain_calls_1 = []
    w1._drain_pending_slab = lambda: drain_calls_1.append(True)

    ext_err = ValueError("rank-0 only external failure")
    w1.__exit__(ValueError, ext_err, None)
    assert drain_calls_1 == []
    assert io1._context_error is ext_err
    assert io1._backend._context_error is ext_err
    assert io1.closed is True

    # Case 2: Internal submit failure caught by caller (exc_type=None, _failed=True) ->
    # MUST NOT drain AND MUST stamp _context_error on both io and io._backend before io.close()!
    io2 = _FakeIO()
    w2 = DirectW0SlabWriter(
        "dummy.h5", src_shape=(2, 4, 4), n_rmu_logical=4, mesh=_cpu_mesh_1x1(), slab_io=io2,
    )
    w2._io = io2
    w2._owns_io = True
    w2._failed = True
    w2._failure_exc = OSError("disk full during submit_q")
    w2._has_pending_write = True
    drain_calls_2 = []
    w2._drain_pending_slab = lambda: drain_calls_2.append(True)

    w2.__exit__(None, None, None)
    assert drain_calls_2 == []
    assert isinstance(io2._context_error, OSError)
    assert io2._backend._context_error is io2._context_error
    assert io2.closed is True


def test_p1_8_p1_9_gw_jax_clears_isdf_carriers_and_finally_releases_spills(monkeypatch):
    """P1-8/P1-9: _run_oneshot_sigma clears isdf carriers and releases V_q even on exception."""
    from common import collectives as _coll
    from gw import gw_jax
    from gw.gw_config import ComputeMode, QPSolver

    mesh = _cpu_mesh_1x1()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    # Test _materialize_v_to_device helper directly (slop dedup).
    v_dev = jax.device_put(np.ones((2, 4, 4), dtype=np.complex128), sh)
    v_host = _coll.spill_to_q_host(v_dev)
    isdf_box = SimpleNamespace(V_qmunu=v_host)
    mat = gw_jax._materialize_v_to_device(v_host, isdf_box)
    assert isinstance(mat, jax.Array)
    assert np.allclose(np.asarray(mat), 1.0)
    assert isdf_box.V_qmunu is mat
    assert v_host.is_deleted()

    src_sigma = inspect.getsource(gw_jax._run_oneshot_sigma)
    assert "wf_bundle_transverse" in src_sigma
    assert "green_parent_carrier" in src_sigma
    assert "sigma_parent_carrier" in src_sigma
    assert "finally:" in src_sigma
    assert "cohsex_v_host_op" not in inspect.getsource(gw_jax._run_oneshot_screening)

    # Runtime test: exception inside compute_sigma_xc STILL releases V_q QHostSpill in finally!
    v_dev2 = jax.device_put(np.ones((2, 4, 4), dtype=np.complex128), sh)
    v_host2 = _coll.spill_to_q_host(v_dev2)
    isdf2 = SimpleNamespace(
        V_qmunu=v_host2,
        wf_bundle=object(),
        wf_bundle_transverse=object(),
        green_parent_carrier=object(),
        sigma_parent_carrier=object(),
        wf_binding_charge=object(),
        wf_binding_transverse=object(),
        mu_bases=None,
        photon_g0_vectors=None,
        head_channel=None,
        charge_zeta_identity=None,
        wfn_fingerprint_binding=None,
    )
    cfg = _make_cfg(compute_mode=ComputeMode.GN_PPM)
    import contextlib
    stages = SimpleNamespace(
        x_only=False,
        one_shot=True,
        open=lambda *a, **kw: contextlib.nullcontext(SimpleNamespace(result=lambda *x, **k: None)),
    )

    monkeypatch.setattr(gw_jax, "_oneshot_sampled_support", lambda c, *a, **kw: c)
    monkeypatch.setattr(gw_jax, "compute_sigma_xc", mock.Mock(side_effect=RuntimeError("sigma failed")))
    with pytest.raises(RuntimeError, match="sigma failed"):
        gw_jax._run_oneshot_sigma(
            V_q=v_host2,
            W_by_role={},
            band_slices=SimpleNamespace(),
            bispinor_v_q_path=None,
            config=cfg,
            enk_dft=np.zeros((1, 2)),
            head_resolver=None,
            input_dir=".",
            isdf=isdf2,
            material_class="insulator",
            mesh_xy=mesh,
            meta=SimpleNamespace(),
            mode=ComputeMode.GN_PPM,
            oneshot_occupation_state=None,
            photon_response=None,
            print0=lambda *a, **kw: None,
            qp_solver=QPSolver.ONE_SHOT_DFT,
            quad=SimpleNamespace(),
            static_head_terms=None,
            sym=SimpleNamespace(),
            wfn=SimpleNamespace(),
            wfns_sigma=SimpleNamespace(),
            wfns_transverse=None,
            report=SimpleNamespace(progress=lambda *a, **kw: None),
            stages=stages,
            precomputed_sigma_x=None,
        )
    assert v_host2.is_deleted()
    assert isdf2.V_qmunu is None


# =============================================================================
# 3. Stage-2 Sigma, SubTile2D, Accumulators, sector_sigma
# =============================================================================


def test_p0_4_scalar_windowed_synthesis_respects_axis_layout():
    """P0-4: unified scalar synthesis + subtile_stream gather respect in_layout == 'axis' (not hardcoded face)."""
    from gw import subtile_stream as ss
    from gw.mpa import sigma as mpa_sigma

    assert mpa_sigma._build_scalar_windowed_synthesis_tau is mpa_sigma._build_scalar_synthesis_tau
    src_tau = inspect.getsource(mpa_sigma._build_scalar_windowed_synthesis_tau)
    assert 'eff_sum_layout = "axis" if is_slab else sum_layout' in src_tau
    assert 'pole_slab_spec=(slab_plan.spec if is_slab else None)' in src_tau

    src_gather = inspect.getsource(ss.prepare_subtile_2d_gather_programs)
    assert 'in_layout == "axis"' in src_gather
    assert 'input_layout=in_layout' in src_gather
    src_col = inspect.getsource(ss.gather_col_slab_program)
    assert 'P(None, None, None, "y")' in src_col


def test_p0_5_amortized_slab_accumulation_atomic_cap_and_rollback():
    """P0-5: amortized_slab_accumulation checks aggregate cap atomically and aborts all on error."""
    from gw.ppm_accumulators import amortized_slab_accumulation

    class _MockAcc:
        def __init__(self, name: str, local_b: int, *, fail_begin: bool = False):
            self.name = name
            self._local_b = local_b
            self._fail_begin = fail_begin
            self._deferred_reduce = object()
            self.is_grid = False
            self._slab_amortized = False
            self._sharding = None
            self.started = False
            self.finished = False
            self.aborted = False

        def local_acc_bytes(self) -> int:
            return self._local_b

        def begin_slab_accumulation(self, *, max_bytes=None) -> bool:
            if self._fail_begin:
                raise MemoryError("oom on second acc")
            self.started = True
            self._slab_amortized = True
            return True

        def finish_slab_accumulation(self) -> None:
            self.finished = True
            self.started = False
            self._slab_amortized = False

        def abort_slab_accumulation(self) -> None:
            self.aborted = True
            self.started = False
            self._slab_amortized = False

    # Case 1: Aggregate exceeds max_bytes (2*60 + 2*60 = 240 > 200) -> ALL-OR-NONE (neither starts!)
    a1, a2 = _MockAcc("a1", 60), _MockAcc("a2", 60)
    with amortized_slab_accumulation([a1, a2], max_bytes=200) as active:
        assert active is False
        assert not a1.started and not a2.started
    assert not a1.finished and not a2.finished

    # Case 2: Aggregate fits (240 <= 240) -> BOTH start and BOTH finish cleanly!
    b1, b2 = _MockAcc("b1", 60), _MockAcc("b2", 60)
    with amortized_slab_accumulation([b1, b2], max_bytes=240) as active:
        assert active is True
        assert b1.started and b2.started
    assert b1.finished and b2.finished
    assert not b1.aborted and not b2.aborted

    # Case 3: Second accumulator fails inside begin_slab_accumulation -> first is ABORTED!
    c1, c2 = _MockAcc("c1", 60), _MockAcc("c2", 60, fail_begin=True)
    with pytest.raises(MemoryError, match="oom on second acc"):
        with amortized_slab_accumulation([c1, c2], max_bytes=300):
            pass
    assert c1.aborted is True
    assert c1.finished is False

    # Case 4: Body raises -> ALL started accumulators are ABORTED!
    d1, d2 = _MockAcc("d1", 60), _MockAcc("d2", 60)
    with pytest.raises(RuntimeError, match="body boom"):
        with amortized_slab_accumulation([d1, d2], max_bytes=300):
            raise RuntimeError("body boom")
    assert d1.aborted and d2.aborted
    assert not d1.finished and not d2.finished


def test_p0_6_and_iceberg_3_memory_pole_source_owns_disk_spills_and_partial_slice(tmp_path):
    """P0-6 & Iceberg #3: MemoryPoleSource tracks owns_disk_spills and only consumes on final slice."""
    from common import collectives as _coll
    from gw.mpa.sigma import MemoryPoleSource

    mesh = _cpu_mesh_1x1()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    # Host-staged source with 2 logical poles to verify Iceberg #3 partial-slice consume=True safety:
    # reading slice [0:1] MUST NOT release underlying QHostSpills before final slice [1:2] is read!
    om_h = _coll.spill_to_q_host(jax.device_put(np.ones((2, 4, 4), dtype=np.float64), sh))
    b_h = _coll.spill_to_q_host(jax.device_put(np.ones((2, 4, 4), dtype=np.complex128), sh))
    src = MemoryPoleSource(
        om_h,
        b_h,
        n_mu_logical=4,
        mesh_xy=mesh,
        provenance={"source": "test"},
        host_staged=True,
        consume=True,
    )
    # Simulate a 2-pole host-staged batch reader to test partial-slice consume guard directly.
    src.n_poles = 2
    src.ledger["n_p"] = 2
    om_2p_dev = jax.device_put(
        np.stack([np.ones((2, 4, 4), dtype=np.float64), 2.0 * np.ones((2, 4, 4), dtype=np.float64)], axis=0),
        NamedSharding(mesh, P(None, None, "x", "y")),
    )
    b_2p_dev = jax.device_put(
        np.stack([np.ones((2, 4, 4), dtype=np.complex128), 2.0 * np.ones((2, 4, 4), dtype=np.complex128)], axis=0),
        NamedSharding(mesh, P(None, None, "x", "y")),
    )
    slab_consume_flags = []

    def _fake_read_row_slab(r0, sm, *, include_odd=False, consume=False):
        slab_consume_flags.append(bool(consume))
        return om_2p_dev, b_2p_dev, None

    src.read_row_slab = _fake_read_row_slab

    # Reading slice [0:1] with consume=True MUST NOT pass consume=True or release!
    om_s0, b_s0, _ = src.read(pole_slice=slice(0, 1), return_sharded=True, consume=True)
    assert np.allclose(np.asarray(om_s0), 1.0)
    assert slab_consume_flags == [False]
    assert src.Omega is not None and not om_h.is_deleted()

    # Reading final slice [1:2] with consume=True DOES consume and release!
    om_s1, b_s1, _ = src.read(pole_slice=slice(1, 2), return_sharded=True, consume=True)
    assert np.allclose(np.asarray(om_s1), 2.0)
    assert slab_consume_flags == [False, True]
    assert src.Omega is None and om_h.is_deleted() and b_h.is_deleted()

    # P0-6: disk-backed QDiskSpill owned by MemoryPoleSource (owns_disk_spills=True)
    # has disk_backed=False (does not trigger DiskPoleSource APIs) and unlinks on close().
    om_d = _coll.spill_to_q_disk(
        jax.device_put(np.ones((2, 4, 4), dtype=np.float64), sh),
        scratch_dir=str(tmp_path),
        tag="om_p06",
    )
    b_d = _coll.spill_to_q_disk(
        jax.device_put(np.ones((2, 4, 4), dtype=np.complex128), sh),
        scratch_dir=str(tmp_path),
        tag="b_p06",
    )
    src_d = MemoryPoleSource(
        om_d,
        b_d,
        n_mu_logical=4,
        mesh_xy=mesh,
        provenance={"source": "test_disk"},
        host_staged=True,
        consume=True,
        owns_disk_spills=True,
    )
    assert getattr(src_d, "disk_backed", False) is False
    assert src_d.owns_disk_spills is True
    src_d.release()
    assert om_d.is_deleted() and b_d.is_deleted()


def test_p0_8_ppm_sigma_passes_wfns_layout_to_nmu_to_mun_face():
    """P0-8: ppm_sigma passes input_layout=wfns.layout into nmu_to_mun_face."""
    from gw import ppm_sigma

    src = inspect.getsource(ppm_sigma)
    assert "nmu_to_mun_face(psi_nmu, mesh_xy, input_layout=wfns.layout)" in src


def test_p1_1_p1_2_rocm_window_ahead_is_cuda_and_cleanup():
    """P1-1/P1-2: ROCm _WINDOW_AHEAD matches target._is_cuda, pre-gates via choose_sigma_pole_slabs, and clears cache."""
    from gw.mpa import sigma as mpa_sigma

    src = inspect.getsource(mpa_sigma.compute_sigma_c_mpa_omega_grid)
    assert "device_vendor" in src
    assert "supports_async_collectives" in src
    assert "choose_sigma_pole_slabs" in src
    assert "is_tangential_synth=True" in src

    cancelled = []

    class _FakeFut:
        def cancel(self):
            cancelled.append(True)
            return True

    mpa_sigma._WINDOW_AHEAD.clear()
    mpa_sigma._WINDOW_AHEAD[("k",)] = _FakeFut()
    mpa_sigma._clear_window_ahead()
    assert len(mpa_sigma._WINDOW_AHEAD) == 0
    assert cancelled == [True]


def test_p1_3_all_five_sigma_sizing_fixes(monkeypatch):
    """P1-3: all 5 Sigma sizing fixes across sigma_dispatch, mpa/sigma, cohsex_sigma, memory_plan."""
    from gw import cohsex_sigma, sigma_dispatch
    from gw.gw_config import ComputeMode
    from gw.mpa import sigma as mpa_sigma

    # (1) sigma_dispatch._should_spill_idle_w_for_sigma_x reads wfns.green_parent & respects axis layout.
    mesh = _fake_mesh(2, 2, platform="gpu", device_kind="NVIDIA A100")
    # Put psi_nmu ONLY on green_parent (not on outer wfns!) with layout="axis".
    # Size it at 100 MB (per-rank shard on 1x1 CPU sharding = 100 MB), and pick live_room
    # so that f_bytes == 0 gives (live_used + sx_extra) < 0.85*budget, whereas f_bytes > 0 tips it over!
    psi_arr = jax.device_put(np.zeros((1, 256, 256, 4), dtype=np.complex128), NamedSharding(_cpu_mesh_1x1(), P()))
    f_exact = float(psi_arr.nbytes)  # 4 MiB on 1x1 sharding
    green_parent = SimpleNamespace(psi_nmu=psi_arr, psi_mun=None, layout="axis")
    wfns = SimpleNamespace(green_parent=green_parent, layout="axis")
    v_arr = jax.device_put(np.zeros((2, 8, 8), dtype=np.complex128), NamedSharding(_cpu_mesh_1x1(), P()))
    qm_v = float(v_arr.nbytes) / 4.0
    m_v = qm_v / 2.0
    budget = 10.0e9
    # sx_extra_without_f = max(4*m_v, 1.5*qm_v) + 0.5e9
    # Set live_used = 0.85*budget - sx_extra_without_f - 0.5*f_exact
    sx_no_f = max(4.0 * m_v, 1.5 * qm_v) + 0.5e9
    live_used_target = 0.85 * budget - sx_no_f - 0.5 * f_exact
    live_room_val = budget - live_used_target

    monkeypatch.setattr("common.gpu_utils.device_budget_bytes", lambda: budget)
    monkeypatch.setattr("common.gpu_utils.shared_device_room", lambda *a: live_room_val)
    monkeypatch.setattr("common.collectives.tier_pin_policy", lambda: "auto")
    should_spill = sigma_dispatch._should_spill_idle_w_for_sigma_x(
        consume_screening=True,
        builds_static_screened=False,
        has_prefitted_ppm=False,
        mode=ComputeMode.GN_PPM,
        W_by_role={"w0": object()},
        V_q=v_arr,
        wfns=wfns,
        mesh_xy=mesh,
    )
    assert should_spill is True

    # Confirm without green_parent psi_nmu (f_bytes == 0), the exact same room does NOT spill!
    wfns_empty = SimpleNamespace(green_parent=SimpleNamespace(psi_nmu=None, psi_mun=None, layout="axis"), layout="axis")
    assert sigma_dispatch._should_spill_idle_w_for_sigma_x(
        consume_screening=True,
        builds_static_screened=False,
        has_prefitted_ppm=False,
        mode=ComputeMode.GN_PPM,
        W_by_role={"w0": object()},
        V_q=v_arr,
        wfns=wfns_empty,
        mesh_xy=mesh,
    ) is False

    # (2), (3), (4), (5) Verify exact unified sizing logic in choose_sigma_subtile_plan & cohsex_sigma.
    from gw import ppm_tau_kernel as ptk
    assert mpa_sigma.choose_sigma_pole_slabs is ptk.choose_sigma_subtile_plan
    src_choose = inspect.getsource(mpa_sigma.choose_sigma_pole_slabs)
    assert "max(float(F_bytes), float(budget) - live_room)" in src_choose
    assert "m_w_1x1" in src_choose
    assert "live_room_bytes is not None and not is_tangential_synth" in src_choose

    src_coh = inspect.getsource(cohsex_sigma)
    assert "choose_sigma_subtile_plan(" in src_coh
    assert "live_room_bytes=live_room" in src_coh

    # (5) Verify Stage-1 memory_plan tangential tau_res uses _W_PAIR_TILES * QM when row_win is None!
    from common.memory_plan import _evaluate_gw_stage_model
    from gw.stage_inventory import Deck

    d_tan = Deck(
        nk=2, n_parent=2, nq=2, ns=1, nb=16, nb_qp=8, ng=64,
        fft=(8, 8, 8), nmu=32, kgrid=(2, 1, 1), trs=True,
        compute_mode="tangential", n_pole=4,
    )
    m_tan = _evaluate_gw_stage_model(
        deck=d_tan, mesh_shape=(2, 2), budget_bytes=66.35e9, backend="CUDA",
    )
    assert "float(_W_PAIR_TILES) * QM if row_win is None" in inspect.getsource(_evaluate_gw_stage_model)
    assert len(m_tan.stages) > 0


def test_p1_4_subtile_2d_1xN_and_row_cuts_empty():
    """P1-4: select_subtile_2d_grid allows (1, n_col) when max_r==1 and build_subtile_2d_grid handles row_cuts=()."""
    from gw.subtile_stream import build_subtile_2d_grid, select_subtile_2d_grid

    # local_rows=1, local_cols=8: 1x1 needs 1000 (> room 600), 1x2 needs 500 (<= 0.9*600 = 540).
    sel = select_subtile_2d_grid(
        1, 8,
        need_bytes_fn=lambda sr, sc: 1000.0 * (sc / 8.0),
        room_bytes=600.0,
        safety=0.90,
    )
    assert sel == (1, 2, 1, 4)

    # build_subtile_2d_grid with row_cuts=() and target_row_slabs=1, target_col_slabs=2 must succeed!
    # row_plan_fn returns (R, windows) where each window is (start, lo, hi).
    grid = build_subtile_2d_grid(
        local_rows=1,
        local_cols=8,
        target_row_slabs=1,
        target_col_slabs=2,
        row_cuts=(),
        col_cuts=(2, 4, 6),
        row_plan_fn=lambda s_nu, cuts_fn: (1, ((0, 0, 1),)),
    )
    assert grid is not None
    assert grid.n_row_slabs == 1
    assert grid.n_col_slabs == 2
    assert grid.S_cols == 4


def test_p1_10_ppm_accumulators_guards_and_weak_compiled_cache():
    """P1-10: px!=py guard, n_mat==0/n_cnt==0 guards, and weak-key _WINDOW_COMPILED eviction."""
    from gw import ppm_accumulators as pa

    # Non-square mesh guard in _deferred_window_finish_local.
    with pytest.raises(ValueError, match="px == py"):
        pa._deferred_window_finish_local(
            jnp.zeros((1, 2, 2), dtype=jnp.complex128),
            jnp.zeros((1, 2), dtype=jnp.complex128),
            px=1,
            py=2,
        )

    # Empty n_mat==0 / n_cnt==0 guard in _deferred_window_finish_local.
    m_out, d_out = pa._deferred_window_finish_local(
        (),
        (),
        px=1,
        py=1,
    )
    assert m_out == ()
    assert d_out == ()

    # _WINDOW_COMPILED weak-key eviction: when a runner is GC'd, its cached executables vanish!
    cache = pa._WindowCompiledCache(maxsize_per_runner=4, maxsize_fallback=8)

    class _DummyRunner:
        pass

    runner = _DummyRunner()
    cache[(runner, "k1", 1)] = "exec1"
    cache[(runner, "k2", 2)] = "exec2"
    assert len(cache) == 2
    assert (runner, "k1", 1) in cache
    del runner
    gc.collect()
    assert len(cache) == 0


def test_p1_11_p1_12_subtile_stream_shared_gather_and_sharding_spec():
    """P1-11/P1-12: prepare_subtile_2d_gather_programs handles green_parent=None; _nmu_input_layout checks aval.sharding."""
    from gw import subtile_stream as ss

    mesh = _cpu_mesh_1x1()
    sh_face = NamedSharding(mesh, P(None, "x", None, "y"))
    sh_axis = NamedSharding(mesh, P(None, None, None, "y"))

    # P1-12: _nmu_input_layout checks aval.sharding (e.g., JAX tracer/ShapeDtypeStruct-like objects).
    tracer_axis = SimpleNamespace(aval=SimpleNamespace(sharding=sh_axis), sharding=None)
    tracer_face = SimpleNamespace(aval=SimpleNamespace(sharding=sh_face), sharding=None)
    assert ss._nmu_input_layout(tracer_axis) == "axis"
    assert ss._nmu_input_layout(tracer_face) == "face"

    # P1-12: _green_operand_program_impl checks actual sharding specs (not just shape % px == 0).
    src_gop = inspect.getsource(ss._green_operand_program_impl)
    assert "left_face_sharded" in src_gop
    assert "right_face_sharded" in src_gop

    # P1-11: prepare_subtile_2d_gather_programs with wfns.green_parent=None does NOT dereference None!
    psi_nmu = jax.device_put(np.zeros((1, 4, 2, 4), dtype=np.complex128), sh_face)
    psi_mun = jax.device_put(np.zeros((1, 2, 4, 4), dtype=np.complex128), NamedSharding(mesh, P(None, None, "x", "y")))
    wfns = SimpleNamespace(
        psi_nmu=psi_nmu,
        psi_mun=psi_mun,
        layout="face",
        green_parent=None,
    )
    shared_proj, col_g, row_g, proj_xr, proj_yn, owned = ss.prepare_subtile_2d_gather_programs(
        wfns,
        mesh,
        S_rows=2,
        S_cols=2,
        ns=2,
        proj_nb=4,
        proj_logical=4,
        shared_proj_ok=True,
        pad_single_face_fn=lambda a, lay: (a, a),
        pad_two_face_fn=lambda a, b, lay: (a, b),
    )
    assert shared_proj is False
    assert col_g is not None and row_g is not None
    assert proj_xr is psi_mun and proj_yn is psi_nmu
    assert owned == ()


def test_p1_13_invalid_static_qdiskspill_strip_read_and_cohsex_shares_buffer(tmp_path, monkeypatch):
    """P1-13: _InvalidStaticSubtileSource reads QDiskSpill via bounded strips; cohsex _shares_buffer."""
    from common import collectives as _coll
    from gw import cohsex_sigma, ppm_sigma

    mesh = _cpu_mesh_1x1()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    rng = np.random.default_rng(42)
    om_np = rng.uniform(0.5, 2.0, size=(2, 4, 4)).astype(np.float64)
    b_np = (rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))).astype(np.complex128)
    val_np = np.ones((2, 4, 4), dtype=bool)
    val_np[0, 1, 2] = False  # one invalid entry inside subtile [0:3, 1:4]
    fallback_om = 1.5

    om_disk = _coll.spill_to_q_disk(jax.device_put(om_np, sh), scratch_dir=str(tmp_path), tag="om_inv")
    b_disk = _coll.spill_to_q_disk(jax.device_put(b_np, sh), scratch_dir=str(tmp_path), tag="b_inv")
    val_ram = _coll.spill_to_q_host(jax.device_put(val_np, sh))

    try:
        src = ppm_sigma._InvalidStaticSubtileSource(
            omega_q=om_disk,
            b_q=b_disk,
            valid_mask_q=val_ram,
            n_invalid_q=np.array([1, 0], dtype=np.int32),
            fallback_omega=fallback_om,
            mesh_xy=mesh,
        )
        # Fail test if legacy full-q slice_host_spill is called!
        monkeypatch.setattr(
            _coll,
            "slice_host_spill",
            mock.Mock(side_effect=AssertionError("must NOT call full-q slice_host_spill on QDiskSpill")),
        )
        dest = jax.device_put(np.zeros((1, 3, 3), dtype=np.complex128), sh)
        out = src._reconstruct_strip_into(dest, q_dst=0, q_src=0, rs=0, sm=3, cs=1, sn=3, sharding_3d=sh)
        out_np = np.asarray(out)[0]
        # Reconstructed invalid static W = (-2 / fallback_omega) * B_q where invalid & Re(Om)>1e-14, 0 elsewhere.
        expected = np.where(
            val_np[0, 0:3, 1:4],
            0.0,
            (-2.0 / fallback_om) * b_np[0, 0:3, 1:4],
        )
        assert np.allclose(out_np, expected)
    finally:
        om_disk.close(suppress_error=True)
        b_disk.close(suppress_error=True)
        _coll.release_host_spill(val_ram)

    from gw import sigma_dispatch

    a = jax.device_put(np.ones((2, 2), dtype=np.complex128), NamedSharding(mesh, P()))
    b = jax.device_put(np.ones((2, 2), dtype=np.complex128), NamedSharding(mesh, P()))
    assert sigma_dispatch._shares_buffer(a, a) is True
    assert sigma_dispatch._shares_buffer(a, b) is False
    assert sigma_dispatch._shares_buffer(a, None) is False
    assert "_shares_buffer" in inspect.getsource(cohsex_sigma)


def test_p2_1_p2_2_and_sector_sigma_icebergs():
    """P2-1, P2-2 & sector_sigma: SynthesisTau.price, checkpoint publish_window_source, kmax==0 & psi_mun=None."""
    from gw import sigma_dispatch
    from gw.mpa import sector_sigma, sigma as mpa_sigma

    # P2-1: SynthesisTau sets self.price from sigma_pass_price(spatial).
    src_st = inspect.getsource(mpa_sigma.SynthesisTau.__init__)
    assert "_sp_price = sigma_pass_price(spatial)" in src_st
    assert "self.price = _sp_price" in src_st

    # P2-2: sigma_dispatch calls publish_window_source on restart checkpoint hit.
    src_sd = inspect.getsource(sigma_dispatch._compute_mpa_sigma)
    assert "publish_window_source" in src_sd
    assert "observing_window_source()" in src_sd

    # sector_sigma Iceberg A: kmax == 0 branch uses a 2-arg lambda (space, intervals).
    src_sec = inspect.getsource(sector_sigma)
    assert "lambda _space,_intervals:()" in src_sec
    assert "lambda _space,_indices,_bounds:()" not in src_sec

    # sector_sigma Iceberg B: sector_left_operands and sector_right_operands handle psi_mun=None!
    mesh = _cpu_mesh_1x1()
    sh_nmu = NamedSharding(mesh, P(None, "x", None, "y"))
    psi_nmu = jax.device_put(
        np.arange(1 * 4 * 2 * 4, dtype=np.complex128).reshape(1, 4, 2, 4),
        sh_nmu,
    )
    from runtime.padding import padded_axis

    band_axis = padded_axis(4, 1, name="band")
    carrier = SimpleNamespace(
        psi_nmu=psi_nmu,
        psi_mun=None,
        green_left=None,
        green_right=None,
        enk=np.zeros((1, 4), dtype=np.float64),
        occ=np.zeros((1, 4), dtype=np.float64),
        layout="face",
        projection_faces=lambda: (psi_nmu, None),
    )
    family = SimpleNamespace(
        psi_nmu=psi_nmu,
        psi_mun=None,
        green_parent=carrier,
        sigma_parent=carrier,
        layout="face",
    )
    xr, _ = sector_sigma.sector_left_operands(family, band_axis, mesh)
    yr, yn = sector_sigma.sector_right_operands(family, band_axis, mesh)
    assert xr is not None and yr is not None and yn is not None
    assert yr.shape == (1, 4, 8) and yn.shape == (1, 2, 4, 4)


# =============================================================================
# 4. src/common/memory_plan.py & src/gw/stage_inventory.py
# =============================================================================


def test_p1_5_cohsex_never_gets_phantom_disk_backed_v():
    """P1-5: COHSEX keeps V_q live past screening -> release_v=False, never disk-V."""
    from common.memory_plan import build_gw_memory_plan

    plan = build_gw_memory_plan(
        nk=32,
        nq_irr=32,
        nb_sigma=32,
        nb_chi=128,
        n_mu=8192,
        nspinor=2,
        mesh_shape=(2, 2),
        budget_bytes=66.35e9,
        backend="CUDA",
        fft_grid=(48, 48, 48),
        kgrid=(4, 4, 2),
        compute_mode="cohsex",
        persist_w0=True,
        restart=True,
        host_budget_bytes=20e9,
    )
    assert "disk-V" not in plan.host_policies


def test_p1_6_stage_inventory_pauli_bispinor_single_face_false():
    """P1-6: Pauli-charge bispinor (ns=2, bispinor=True) on square mesh has single_face=False (2*F1)."""
    from common.memory_plan import build_gw_memory_plan
    from gw.stage_inventory import Deck, _units

    d_scalar = Deck(
        nk=4, n_parent=4, nq=4, ns=2, nb=32, nb_qp=16, ng=256,
        fft=(16, 16, 16), nmu=64, bispinor=False,
    )
    d_bisp = Deck(
        nk=4, n_parent=4, nq=4, ns=2, nb=32, nb_qp=16, ng=256,
        fft=(16, 16, 16), nmu=64, bispinor=True,
    )
    u_scalar = _units(d_scalar, 4)
    u_bisp = _units(d_bisp, 4)
    assert u_scalar["single_face"] is True
    assert u_scalar["n_faces"] == 1
    assert u_bisp["single_face"] is False
    assert u_bisp["n_faces"] == 2
    assert u_bisp["F"] == pytest.approx(2.0 * u_scalar["F1"])

    p_sc = build_gw_memory_plan(
        nk=4, nq_irr=4, nb_sigma=16, nb_chi=32, n_mu=64, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=66.35e9, backend="CUDA",
        fft_grid=(16, 16, 16), kgrid=(2, 2, 1), compute_mode="tangential",
        bispinor=False,
    )
    p_bi = build_gw_memory_plan(
        nk=4, nq_irr=4, nb_sigma=16, nb_chi=32, n_mu=64, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=66.35e9, backend="CUDA",
        fft_grid=(16, 16, 16), kgrid=(2, 2, 1), compute_mode="tangential",
        bispinor=True, n_mu_t=64,
    )
    assert p_bi.stages[0].peak_bytes > p_sc.stages[0].peak_bytes


def test_p1_7_vq_1q_route_tier_pin_and_cd_trs_pricing(monkeypatch):
    """P1-7: vq_1q_route honors tier_pin_policy, and dynamic modes price TRS vs non-TRS cleanly."""
    from common.memory_plan import _evaluate_gw_stage_model, build_gw_memory_plan
    from gw.stage_inventory import Deck, vq_1q_route, zeta_plan

    d_gn_trs = Deck(
        nk=4, n_parent=4, nq=4, ns=2, nb=32, nb_qp=16, ng=256,
        fft=(16, 16, 16), nmu=512, kgrid=(2, 2, 1), trs=True,
        compute_mode="gn_ppm", n_pole=1,
    )
    d_gn_notrs = Deck(
        nk=4, n_parent=4, nq=4, ns=2, nb=32, nb_qp=16, ng=256,
        fft=(16, 16, 16), nmu=512, kgrid=(2, 2, 1), trs=False,
        compute_mode="gn_ppm", n_pole=1,
    )
    d_cd = Deck(
        nk=4, n_parent=4, nq=4, ns=2, nb=32, nb_qp=16, ng=256,
        fft=(16, 16, 16), nmu=512, kgrid=(2, 2, 1), trs=True,
        compute_mode="cd", n_pole=1,
    )
    m_trs = _evaluate_gw_stage_model(deck=d_gn_trs, mesh_shape=(2, 2), budget_bytes=66.35e9, backend="CUDA")
    m_notrs = _evaluate_gw_stage_model(deck=d_gn_notrs, mesh_shape=(2, 2), budget_bytes=66.35e9, backend="CUDA")
    m_cd = _evaluate_gw_stage_model(deck=d_cd, mesh_shape=(2, 2), budget_bytes=66.35e9, backend="CUDA")

    sig_trs = next(s.peak_bytes for s in m_trs.stages if "Sigma" in s.name)
    sig_notrs = next(s.peak_bytes for s in m_notrs.stages if "Sigma" in s.name)
    sig_cd = next(s.peak_bytes for s in m_cd.stages if "Sigma" in s.name)
    assert sig_trs > 0.0 and sig_notrs > 0.0 and sig_cd > 0.0

    # tier_pin_policy() == "host" forces ZStore placement from "disk" -> "host" in MemoryPlan!
    monkeypatch.setenv("LORRAX_TIER_PIN", "host")
    zeta_plan.cache_clear()
    plan_host = build_gw_memory_plan(
        nk=16, nq_irr=16, nb_sigma=32, nb_chi=128, n_mu=4096, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=66.35e9, backend="CUDA",
        fft_grid=(64, 64, 64), kgrid=(4, 4, 1), ngkmax=40000,
        compute_mode="gn_ppm", host_budget_bytes=4e9,
    )
    assert "disk-ZStore" not in plan_host.host_policies
    assert "host-ZStore" in plan_host.host_policies

    # vq_1q_route respects tier_pin_policy() == "gpu" when resident fits budget.
    monkeypatch.setenv("LORRAX_TIER_PIN", "gpu")
    d_small = Deck(
        nk=4, n_parent=4, nq=4, ns=2, nb=32, nb_qp=16, ng=256,
        fft=(16, 16, 16), nmu=128, kgrid=(2, 2, 1), compute_mode="gn_ppm",
    )
    fake_z = SimpleNamespace(g_tile=64, b_host_staged=True, source="resident", breakdown={})
    _, uses_1q = vq_1q_route(
        d_small, 4, budget=66.35e9, platform="CUDA", z_plan_override=fake_z,
    )
    assert uses_1q is False

    monkeypatch.setenv("LORRAX_TIER_PIN", "auto")
    _, uses_1q_auto = vq_1q_route(
        d_small, 4, budget=66.35e9, platform="CUDA", z_plan_override=fake_z,
    )
    assert uses_1q_auto is True
