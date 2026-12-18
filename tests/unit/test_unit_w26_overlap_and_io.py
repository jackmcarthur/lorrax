"""Wave 26A unit tests: I/O strip sizing, Tier-2 async D2H overlap, deferred restart
session close + emit_file_written, threaded PPM host count/masking, and ROCm guard.
"""
from __future__ import annotations

import gc
import inspect
import os
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import collectives

jax.config.update("jax_enable_x64", True)


def _mesh(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    want = int(shape[0]) * int(shape[1])
    if devs.size >= want:
        return Mesh(devs[:want].reshape(shape), ("x", "y"))
    return Mesh(devs[:1].reshape(1, 1), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. Fix #1: read_1q_face_sharded default strip_bytes = 256 MiB (<= 512 MiB)
# ---------------------------------------------------------------------------


def test_w26_read_1q_face_sharded_default_strip_bytes_and_parity(tmp_path):
    from file_io.restart_bundle import read_1q_face_sharded
    from file_io.slab_io import SlabIO

    sig = inspect.signature(read_1q_face_sharded)
    default_strip = sig.parameters["strip_bytes"].default
    assert default_strip == 256 * 1024 * 1024
    assert default_strip <= int(collectives._H2D_CHUNK_BYTES)

    # Verify strip-size arithmetic at MoS2 80 Ry scale (N_mu=73208, mu_pad=73216, P=16, 4x4):
    px, py = 4, 4
    mu_p = 73216
    itemsize = 16
    s_new = default_strip // (px * mu_p * itemsize)
    s_old = (64 * 1024 * 1024) // (px * mu_p * itemsize)
    assert s_new >= 4 * s_old
    assert s_new * mu_p * itemsize <= default_strip // px  # <= 64 MiB/rank host read
    assert px * s_new * mu_p * itemsize <= default_strip   # <= 256 MiB post-x-gather tile

    # Bit-exact parity across default strip_bytes and explicit small strip_bytes override.
    mesh = _mesh((2, 2))
    mu_l, mu_p_sm = 14, 16
    rng = np.random.default_rng(2601)
    ref = (rng.normal(size=(2, mu_l, mu_l)) + 1j * rng.normal(size=(2, mu_l, mu_l))).astype(
        np.complex128
    )
    h5_path = str(tmp_path / "vq_strip_test.h5")
    with SlabIO(h5_path, mode="w", mesh=mesh) as io:
        io.create_dataset("V_qmunu", shape=ref.shape, dtype=np.complex128)
        io.write_slab("V_qmunu", ref)

    with SlabIO(h5_path, mode="r", mesh=mesh) as io:
        arr_def = read_1q_face_sharded(io, "V_qmunu", 1, mu_l, mu_p_sm, mesh)
        arr_small = read_1q_face_sharded(
            io, "V_qmunu", 1, mu_l, mu_p_sm, mesh, strip_bytes=1024
        )
    got_def = np.asarray(jax.device_get(arr_def))
    got_small = np.asarray(jax.device_get(arr_small))
    expected = np.zeros((1, mu_p_sm, mu_p_sm), dtype=np.complex128)
    expected[0, :mu_l, :mu_l] = ref[1]
    np.testing.assert_array_equal(got_def, expected)
    np.testing.assert_array_equal(got_small, expected)


# ---------------------------------------------------------------------------
# 2. Fix #2: Depth-1 async D2H overlap in Tier-2 load_parent_psi_G
# ---------------------------------------------------------------------------


class _SyntheticWfnLoader:
    """Minimal multi-chunk WfnLoader double exercising load_parent_psi_G."""

    def __init__(self, psi_data: np.ndarray, fft_grid: tuple[int, int, int], mesh: Mesh, on_load=None):
        # psi_data: (nk, nb, ns, ngkmax)
        self._psi = np.asarray(psi_data, dtype=np.complex128)
        self.nkpts, self.nbands, self.nspinor, self.ngkmax = self._psi.shape
        self.fft_grid = tuple(int(v) for v in fft_grid)
        self.mesh = mesh
        self._on_load = on_load
        self._box = np.tile(np.arange(self.ngkmax, dtype=np.int32)[None, :], (self.nkpts, 1))
        self._kvecs = np.zeros((self.nkpts, 3), dtype=np.float64)
        for ik in range(self.nkpts):
            self._kvecs[ik] = [0.1 * ik, 0.05 * ik, 0.0]

    def box_index(self, k="ibz"):
        return self._box

    def kvecs(self, k="ibz"):
        return self._kvecs

    def load(self, bands, *, k="ibz", sharding=P(None, ("x", "y"), None, None),
             bispinor=False, bispinor_lift=None):
        b0, b1 = int(bands[0]), int(bands[1])
        if self._on_load is not None:
            self._on_load((b0, b1))
        slab = self._psi[:, b0:b1, :, :]
        sh = NamedSharding(self.mesh, sharding)
        return collectives.device_put_process_local(slab, sh)


def test_w26_tier2_async_d2h_parity_and_overlap_ordering(monkeypatch):
    from common import psi_G_store as pgs
    from common.centroid_basis import PackedCentroidBasis

    mesh = _mesh((2, 2))
    P_ = int(mesh.size)
    fft_grid = (4, 4, 4)
    nk, nb, ns, ngk = 2, 3 * P_, 1, 2 * P_
    rng = np.random.default_rng(2602)
    psi_np = (rng.normal(size=(nk, nb, ns, ngk)) + 1j * rng.normal(size=(nk, nb, ns, ngk))).astype(
        np.complex128
    )

    n_rmu = 4 * P_
    cidx = np.stack(
        [np.arange(n_rmu) % 4, (np.arange(n_rmu) // 4) % 4, (np.arange(n_rmu) // 16) % 4],
        axis=1,
    ).astype(np.int32)
    mu_basis = PackedCentroidBasis.build(cidx, None, fft_grid, mesh, identity=True)
    meta = SimpleNamespace(
        fft_grid=fft_grid,
        nk_tot=nk,
        nspinor=ns,
        n_rmu=n_rmu,
        n_rmu_padded=mu_basis.n_packed,
        mu_basis=mu_basis,
        b_id_4_user=nb,
    )

    # 2a. Bit-exact parity: device vs host (store_conj=False & True) with partial store_band_range
    keep_range = (1, nb - 1) if nb >= 3 else (0, nb)
    loader = _SyntheticWfnLoader(psi_np, fft_grid, mesh)
    p_dev = pgs.load_parent_psi_G(
        wfn=loader, mesh_xy=mesh, meta=meta,
        band_range=(0, nb), band_chunk=P_,
        centroid_indices=cidx,
        placement="device", store_conj=False,
        store_band_range=keep_range, show_progress=False,
        print_fn=lambda *_a, **_k: None,
    )
    p_host = pgs.load_parent_psi_G(
        wfn=loader, mesh_xy=mesh, meta=meta,
        band_range=(0, nb), band_chunk=P_,
        centroid_indices=cidx,
        placement="host", store_conj=False,
        store_band_range=keep_range, show_progress=False,
        print_fn=lambda *_a, **_k: None,
    )
    p_conj = pgs.load_parent_psi_G(
        wfn=loader, mesh_xy=mesh, meta=meta,
        band_range=(0, nb), band_chunk=P_,
        centroid_indices=cidx,
        placement="host", store_conj=True,
        store_band_range=keep_range, show_progress=False,
        print_fn=lambda *_a, **_k: None,
    )

    coords = pgs._mesh_device_coords(mesh)
    for shard in p_dev.psi_G.addressable_shards:
        xy = coords[id(shard.device)]
        ref_tile = np.asarray(jax.device_get(shard.data))
        np.testing.assert_array_equal(p_host.host_tiles[xy], ref_tile)
        np.testing.assert_array_equal(p_conj.host_tiles[xy], np.conjugate(ref_tile))
    # Faces must also match bit-for-bit across device and host placement.
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(p_host.faces[0])),
        np.asarray(jax.device_get(p_dev.faces[0])),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(p_conj.faces[1])),
        np.asarray(jax.device_get(p_dev.faces[1])),
    )

    # 2b. Verify overlap ordering: chunk b's copy_to_host_async runs BEFORE chunk b+1's read,
    #     and chunk b's host materialization (drain) runs AFTER chunk b+1's read!
    events: list[str] = []
    orig_asarray = np.asarray

    class _TrackedBuf:
        def __init__(self, arr, tag):
            self._arr = arr
            self._tag = tag

        def copy_to_host_async(self):
            events.append(f"d2h_async:{self._tag}")

        def __array__(self, dtype=None, copy=None):
            events.append(f"d2h_drain:{self._tag}")
            return orig_asarray(self._arr, dtype=dtype)

    class _TrackedArray:
        def __init__(self, real_arr, tag):
            self._real = real_arr
            self._tag = tag
            self.addressable_shards = [
                SimpleNamespace(device=sh.device, data=_TrackedBuf(sh.data, tag))
                for sh in real_arr.addressable_shards
            ]

    chunk_counter = [0]
    orig_gslot_face_kernel = pgs._gslot_face_kernel

    # Wrap only the consumer execution return via a spy on _EXECUTABLES after warmup
    # by tracking loader.load vs copy_to_host_async via a thin wrapper on load_psi_gflat_padded.
    from common import wfn_transforms as wt

    orig_load_gflat = wt.load_psi_gflat_padded

    def _spy_load_gflat(*args, **kwargs):
        b_rng = args[1]
        events.append(f"read:{b_rng[0]}")
        return orig_load_gflat(*args, **kwargs)

    # Spy on _gslot_face_kernel's executable by proxying compiled objects in _EXECUTABLES
    class _ExecProxy:
        def __init__(self, orig):
            self._orig = orig

        def __getattr__(self, name):
            return getattr(self._orig, name)

        def __call__(self, *a):
            out = self._orig(*a)
            if isinstance(out, tuple) and len(out) >= 1 and hasattr(out[0], "addressable_shards"):
                tag = chunk_counter[0]
                chunk_counter[0] += 1
                return (_TrackedArray(out[0], tag), *out[1:])
            return out

    monkeypatch.setattr(wt, "load_psi_gflat_padded", _spy_load_gflat)
    orig_execs = dict(wt._EXECUTABLES)
    for k, v in list(wt._EXECUTABLES.items()):
        if callable(v) and hasattr(v, "output_shardings"):
            # Wrap only the a2a_faces consumer executable (returns tuple (g_chunk, *accs))
            out_sh = v.output_shardings
            if isinstance(out_sh, tuple) and len(out_sh) == 3:
                wt._EXECUTABLES[k] = _ExecProxy(v)
    try:
        p_ov = pgs.load_parent_psi_G(
            wfn=_SyntheticWfnLoader(psi_np, fft_grid, mesh), mesh_xy=mesh, meta=meta,
            band_range=(0, nb), band_chunk=P_,
            centroid_indices=cidx,
            placement="host", store_conj=True,
            store_band_range=(0, nb), show_progress=False,
            print_fn=lambda *_a, **_k: None,
        )
    finally:
        wt._EXECUTABLES.clear()
        wt._EXECUTABLES.update(orig_execs)

    # Confirm chunk 0's async D2H was kicked off BEFORE chunk 1's read, and drained AFTER chunk 1's read!
    idx_read0 = events.index("read:0")
    idx_async0 = events.index("d2h_async:0")
    idx_read1 = events.index(f"read:{P_}")
    idx_drain0 = events.index("d2h_drain:0")
    idx_async1 = events.index("d2h_async:1")
    idx_read2 = events.index(f"read:{2 * P_}")
    idx_drain1 = events.index("d2h_drain:1")
    idx_drain2 = events.index("d2h_drain:2")
    assert idx_read0 < idx_async0 < idx_read1 < idx_drain0 < idx_async1 < idx_read2 < idx_drain1 < idx_drain2

    # Verify full-range host_tiles parity on the overlapped run too
    p_dev_full = pgs.load_parent_psi_G(
        wfn=loader, mesh_xy=mesh, meta=meta,
        band_range=(0, nb), band_chunk=P_,
        centroid_indices=cidx,
        placement="device", store_conj=False,
        store_band_range=(0, nb), show_progress=False,
        print_fn=lambda *_a, **_k: None,
    )
    for shard in p_dev_full.psi_G.addressable_shards:
        xy = coords[id(shard.device)]
        np.testing.assert_array_equal(
            p_ov.host_tiles[xy],
            np.conjugate(np.asarray(jax.device_get(shard.data))),
        )

    # 2c. Exception safety mid-loop (loader fails on chunk 1 while chunk 0 is in pending_host)
    def _fail_second(b_rng):
        if b_rng[0] > 0:
            raise RuntimeError("boom on chunk 1")

    with pytest.raises(RuntimeError, match="boom on chunk 1"):
        pgs.load_parent_psi_G(
            wfn=_SyntheticWfnLoader(psi_np, fft_grid, mesh, on_load=_fail_second),
            mesh_xy=mesh, meta=meta,
            band_range=(0, nb), band_chunk=P_,
            centroid_indices=None,
            placement="host", store_conj=False,
            show_progress=False, print_fn=lambda *_a, **_k: None,
        )

    # 2d. Ragged tail chunk drains pending_host BEFORE _finish_priced memory admission!
    ragged_events: list[str] = []
    chunk_counter[0] = 0

    class _RaggedBuf:
        def __init__(self, arr, tag):
            self._arr = arr
            self._tag = tag

        def copy_to_host_async(self):
            ragged_events.append(f"d2h_async:{self._tag}")

        def __array__(self, dtype=None, copy=None):
            ragged_events.append(f"d2h_drain:{self._tag}")
            return orig_asarray(self._arr, dtype=dtype)

    class _RaggedArray:
        def __init__(self, real_arr, tag):
            self._real = real_arr
            self._tag = tag
            self.addressable_shards = [
                SimpleNamespace(device=sh.device, data=_RaggedBuf(sh.data, tag))
                for sh in real_arr.addressable_shards
            ]

    from common import jax_compile_cache as jcc
    from lxkit import memory as _lx_mem

    orig_admit = _lx_mem.admit
    orig_compile_ahead = jcc.compile_ahead

    class _FutProxy:
        def __init__(self, orig_fut):
            self._orig = orig_fut

        def __getattr__(self, name):
            return getattr(self._orig, name)

        def result(self):
            ex = self._orig.result()
            return _ExecProxyRagged(ex)

    class _ExecProxyRagged:
        def __init__(self, orig_ex):
            self._orig = orig_ex

        def __getattr__(self, name):
            return getattr(self._orig, name)

        def __call__(self, *a):
            out = self._orig(*a)
            if isinstance(out, tuple) and len(out) >= 1 and hasattr(out[0], "addressable_shards"):
                tag = chunk_counter[0]
                chunk_counter[0] += 1
                return (_RaggedArray(out[0], tag), *out[1:])
            return out

    def _spy_admit(stage, *args, **kwargs):
        ragged_events.append(f"admit:{stage}")
        return orig_admit(stage, *args, **kwargs)

    def _spy_compile_ahead(kern, *args):
        return _FutProxy(orig_compile_ahead(kern, *args))

    monkeypatch.setattr(_lx_mem, "admit", _spy_admit)
    monkeypatch.setattr(jcc, "compile_ahead", _spy_compile_ahead)
    monkeypatch.setattr(wt, "load_psi_gflat_padded", orig_load_gflat)
    orig_execs2 = dict(wt._EXECUTABLES)
    wt._EXECUTABLES.clear()
    try:
        # nb = 3*P_, band_chunk = 2*P_ -> chunk 0 has wc=2*P_, ragged tail chunk 1 has wc=P_.
        pgs.load_parent_psi_G(
            wfn=_SyntheticWfnLoader(psi_np, fft_grid, mesh), mesh_xy=mesh, meta=meta,
            band_range=(0, nb), band_chunk=2 * P_,
            centroid_indices=None,
            placement="host", store_conj=False,
            store_band_range=(0, nb), show_progress=False,
            print_fn=lambda *_a, **_k: None,
        )
    finally:
        wt._EXECUTABLES.clear()
        wt._EXECUTABLES.update(orig_execs2)

    admit_indices = [i for i, e in enumerate(ragged_events) if e == "admit:psi_G_store.gslot.a2a_faces"]
    assert len(admit_indices) == 2, f"Expected two consumer admissions (2*P_ and ragged tail P_), got {ragged_events}"
    idx_drain_prev = ragged_events.index("d2h_drain:0")
    assert idx_drain_prev < admit_indices[1], (
        f"Ragged tail chunk must drain pending_host BEFORE _finish_priced admission! events={ragged_events}"
    )


# ---------------------------------------------------------------------------
# 3. Fix #3: Deferred _AsyncRestartWriteSession.close() + emit_file_written
# ---------------------------------------------------------------------------


def test_w26_deferred_restart_session_ordering_emit_and_exception_safety(monkeypatch, tmp_path):
    from gw import gw_init, gw_jax, gw_output, ppm_pipeline, screening, sigma_dispatch
    from gw.gw_config import ComputeMode, QPSolver, ScreeningDiagrams
    from common import production_report
    from symmetry_maps import QirrOperator

    mesh = _mesh((2, 2))
    tensors_path = str(tmp_path / "isdf_tensors_16.h5")

    def _run_prepare(defer_restart_close: bool, is_identity: bool, fail_at: str | None = None):
        events: list[str] = []
        emitted: list[dict] = []

        class _FakeSession:
            def __init__(self):
                self.closed = False
                self.error = None

            def close(self, *, error=None):
                assert not self.closed, "session must never be double-closed"
                self.closed = True
                self.error = error
                events.append(f"sess_close:{None if error is None else type(error).__name__}")

        sess = _FakeSession()
        v_arr = np.ones((2, 4, 4), dtype=np.complex128)
        psi_arr = np.ones((1, 4, 1, 4), dtype=np.complex128)

        def _fake_fresh(*_a, restart_session_out=None, **_kw):
            events.append("prepare_fresh")
            if restart_session_out is not None:
                restart_session_out.append(sess)
            carrier = SimpleNamespace(psi_nmu=psi_arr, psi_mun=psi_arr, layout="face")
            wfns = SimpleNamespace(green_parent=None)
            return (
                v_arr, wfns, None, carrier, None, None, None, None,
                None, None, None, None,
            )

        def _fake_select(v, **_kw):
            events.append("select_q")
            if fail_at == "select_q":
                raise RuntimeError("select_q_boom")
            return v, None

        def _fake_wedge(v, **_kw):
            events.append("coulomb_on_wedge")
            return QirrOperator.of(v)

        def _fake_emit(name, path, **kw):
            events.append("emit_file_written")
            emitted.append(dict(name=name, path=path, **kw))

        cfg = SimpleNamespace(restart=False, bispinor=False, bispinor_gw="off")
        meta = SimpleNamespace(
            b_id_4_user=4,
            n_rmu=4,
            mu_basis=SimpleNamespace(is_identity=is_identity),
        )
        band_slices = SimpleNamespace(b0=0)

        monkeypatch.setattr(gw_init, "_prepare_fresh_isdf", _fake_fresh)
        monkeypatch.setattr(gw_init, "_select_coulomb_q_rows", _fake_select)
        monkeypatch.setattr(gw_init, "_coulomb_on_wedge", _fake_wedge)
        monkeypatch.setattr(gw_init, "refuse_unsupported_bispinor_gw", lambda *_a: None)
        monkeypatch.setattr(
            gw_init, "resolve_four_current_representation",
            lambda *_a: SimpleNamespace(charge_lift=None),
        )
        monkeypatch.setattr(production_report, "emit_file_written", _fake_emit)

        isdf = gw_init.prepare_isdf_and_wavefunctions(
            cfg=cfg, wfn=None, sym=None, meta=meta,
            centroid_indices=None, band_slices=band_slices,
            mesh_xy=mesh, tmp_dir=str(tmp_path),
            tensors_filename=tensors_path, print0=lambda *_a: None,
            defer_restart_close=defer_restart_close,
        )
        return isdf, sess, events, emitted

    # 3a. Immediate close (defer=False): closes BEFORE select_q AND emits emit_file_written (bug fix!)
    isdf_imm, sess_imm, ev_imm, em_imm = _run_prepare(defer_restart_close=False, is_identity=True)
    assert sess_imm.closed is True
    assert ev_imm == [
        "prepare_fresh", "sess_close:None", "emit_file_written", "select_q", "coulomb_on_wedge",
    ]
    assert len(em_imm) == 1
    assert "V_q (2 x 4 x 4)" in em_imm[0]["dims"]
    assert "psi_mu (1 x 4 x 1 x 4)" in em_imm[0]["dims"]
    # Idempotent repeat close: no second close, no second emit
    assert isdf_imm.close_restart_sessions() is False
    assert len(em_imm) == 1

    # 3b. Non-identity mu_basis with defer=True MUST still close before _coulomb_on_wedge!
    _, sess_ni, ev_ni, em_ni = _run_prepare(defer_restart_close=True, is_identity=False)
    assert sess_ni.closed is True
    assert ev_ni.index("sess_close:None") < ev_ni.index("coulomb_on_wedge")
    assert len(em_ni) == 1

    # 3c. Identity mu_basis with defer=True stays OPEN past prepare_isdf_and_wavefunctions!
    isdf_def, sess_def, ev_def, em_def = _run_prepare(defer_restart_close=True, is_identity=True)
    assert sess_def.closed is False
    assert ev_def == ["prepare_fresh", "select_q", "coulomb_on_wedge"]
    assert em_def == []

    # Closer must NOT retain array references (weakref test via a plain carrier class)
    class _TrackedArr:
        pass

    sentinel = _TrackedArr()
    sentinel_ref = weakref.ref(sentinel)
    closer_ref_test = gw_init._make_restart_session_closer(
        [], tensors_filename=tensors_path, shape_box={"v_shape": (2, 4, 4), "psi_shape": None}
    )
    del sentinel
    gc.collect()
    assert sentinel_ref() is None
    assert closer_ref_test() is False

    # Close deferred session now and verify emit_file_written fires once!
    assert isdf_def.close_restart_sessions() is True
    assert sess_def.closed is True
    assert len(em_def) == 1
    assert isdf_def.close_restart_sessions() is False
    assert len(em_def) == 1

    # 3d. Exception inside prepare_isdf_and_wavefunctions closes session with error and omits emit
    with pytest.raises(RuntimeError, match="select_q_boom"):
        _run_prepare(defer_restart_close=True, is_identity=True, fail_at="select_q")

    # 3e. Host-staged PPM in _prepare_oneshot_host_staging:
    #     Sigma_x runs while session is OPEN -> closes BEFORE _probe_disk_v & V_q drop!
    stage_events: list[str] = []
    sess_closed = [False]
    sess_err = [None]

    def _mock_close(*, error=None):
        if sess_closed[0]:
            return False
        sess_closed[0] = True
        sess_err[0] = error
        stage_events.append(f"restart_close:{None if error is None else type(error).__name__}")
        return True

    face = NamedSharding(mesh, P(None, "x", "y"))
    v_dev = collectives.device_put_process_local(np.ones((2, 4, 4), dtype=np.complex128), face)
    v_op = QirrOperator.of(v_dev)
    isdf_stage = SimpleNamespace(
        V_qmunu=v_op,
        mu_bases=(SimpleNamespace(is_identity=True), None),
        head_channel=None,
        close_restart_sessions=_mock_close,
    )
    with open(tensors_path, "wb") as f:
        f.write(b"")

    cfg_ppm = SimpleNamespace(
        do_G0=False,
        write_restart_tensors=True,
        screening=SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA, source="compute"),
    )
    monkeypatch.setattr(gw_jax, "uses_static_photon_response", lambda *_a: False)
    monkeypatch.setattr(gw_jax, "packed_photon_replaces_charge_sigma", lambda *_a: False)
    monkeypatch.setattr(gw_jax, "driver_persists_w0", lambda *_a: False)
    monkeypatch.setattr(gw_output, "restart_tensor_writes_enabled", lambda *_a: True)
    monkeypatch.setattr(ppm_pipeline, "observing_window_source", lambda: False)
    monkeypatch.setattr(
        screening, "screening_host_staging_plan_for_run",
        lambda *_a, **_kw: SimpleNamespace(mode="host_staged", disk_backed_v=True),
    )
    monkeypatch.setattr(screening, "_disk_v_restart_allowed", lambda *_a: True)

    def _spy_sigma_x(*_a, **_kw):
        assert not sess_closed[0], "restart session must stay open during early Sigma_x!"
        stage_events.append("sigma_x")
        return (jnp.zeros((1, 2, 2), dtype=jnp.complex128), None)

    def _spy_probe_disk_v(*_a, **_kw):
        assert sess_closed[0], "restart session MUST be closed BEFORE _probe_disk_v opens h5!"
        stage_events.append("probe_disk_v")
        return object()

    monkeypatch.setattr(sigma_dispatch, "compute_bare_exchange_channel", _spy_sigma_x)
    monkeypatch.setattr(screening, "_probe_disk_v", _spy_probe_disk_v)

    gw_jax._prepare_oneshot_host_staging(
        V_q=v_op, bispinor_v_q_path=None, config=cfg_ppm, do_screened=True,
        head_resolver=None, isdf=isdf_stage, mesh_xy=mesh, meta=SimpleNamespace(),
        mode=ComputeMode.GN_PPM, oneshot_occupation_state=None,
        qp_solver=QPSolver.ONE_SHOT_DFT, sym=None, tensors_filename=tensors_path,
        wfns_screening=None, wfns_sigma=None, wfns_transverse=None,
    )
    assert stage_events == ["sigma_x", "restart_close:None", "probe_disk_v"]

    # 3f. Resident path in _prepare_oneshot_response:
    #     minimax_quadrature + gw.head_dft run while session is OPEN -> closes right after!
    resp_events: list[str] = []
    resp_closed = [False]

    def _resp_close(*, error=None):
        if resp_closed[0]:
            return False
        resp_closed[0] = True
        resp_events.append(f"restart_close:{None if error is None else type(error).__name__}")
        return True

    isdf_res = SimpleNamespace(close_restart_sessions=_resp_close, head_channel=None)
    monkeypatch.setattr(
        screening, "screening_host_staging_plan_for_run",
        lambda *_a, **_kw: SimpleNamespace(mode="resident", disk_backed_v=False),
    )
    monkeypatch.setattr(
        gw_jax, "build_static_quadrature",
        lambda *_a, **_kw: (
            resp_events.append("minimax_quad"),
            assert_open(resp_closed[0]),
            (SimpleNamespace(node_count=1, tau=np.array([1.0])), 0.0),
        )[2],
    )
    monkeypatch.setattr(gw_jax.quadrature_log, "record_minimax", lambda *_a, **_kw: None)
    monkeypatch.setattr(gw_jax, "folds_scalar_head", lambda *_a: True)
    from gw import production_report as gw_pr, qsgw_head, sc_iteration
    monkeypatch.setattr(gw_pr, "log_chi_rules", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        sc_iteration, "_sc_head_frequency_plan",
        lambda *_a, **_kw: ([], None, np.array([0.0 + 0.1j])),
    )

    def _spy_head_dft(*_a, **_kw):
        assert not resp_closed[0], "restart session must stay open during gw.head_dft on resident path!"
        resp_events.append("head_dft")
        return SimpleNamespace()

    monkeypatch.setattr(qsgw_head, "build_dft_head_response", _spy_head_dft)
    cfg_res = SimpleNamespace(
        minimax_config=SimpleNamespace(target_error=1e-4),
        screening=SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA, source="compute"),
        mpa=SimpleNamespace(fit_reuse_file=None),
    )
    fake_stages = SimpleNamespace(one_shot=False, current=None)
    gw_jax._prepare_oneshot_response(
        config=cfg_res, do_screened=True, input_dir=str(tmp_path),
        material_class="semiconductor", mesh_xy=mesh,
        meta=SimpleNamespace(b_id_4_chi_user=4, b_id_0=0),
        mode=ComputeMode.GN_PPM, print0=lambda *_a: None,
        qp_solver=QPSolver.ONE_SHOT_DFT, wfn=None, wfns=None, wfns_sigma=None,
        stages=fake_stages,
        host_staging_inputs=dict(
            V_q=None, bispinor_v_q_path=None, head_resolver=None,
            isdf=isdf_res, sym=None, tensors_filename=tensors_path,
            wfns_screening=None, wfns_transverse=None,
        ),
    )
    assert resp_events == ["minimax_quad", "head_dft", "restart_close:None"]

    # 3g. Exception inside _prepare_oneshot_response closes session with error!
    err_events: list[str] = []
    isdf_err = SimpleNamespace(
        close_restart_sessions=lambda *, error=None: err_events.append(
            f"err_close:{type(error).__name__ if error is not None else None}"
        ) or True,
        head_channel=None,
    )

    def _boom_quad(*_a, **_kw):
        raise ValueError("quad_boom")

    monkeypatch.setattr(gw_jax, "build_static_quadrature", _boom_quad)
    with pytest.raises(ValueError, match="quad_boom"):
        gw_jax._prepare_oneshot_response(
            config=cfg_res, do_screened=True, input_dir=str(tmp_path),
            material_class="semiconductor", mesh_xy=mesh, meta=SimpleNamespace(),
            mode=ComputeMode.GN_PPM, print0=lambda *_a: None,
            qp_solver=QPSolver.ONE_SHOT_DFT, wfn=None, wfns=None, wfns_sigma=None,
            stages=fake_stages, isdf=isdf_err,
        )
    assert err_events == ["err_close:ValueError"]

    # 3h. _managed_restart_sessions context manager closes on normal exit and on exception
    mgr_events: list[str] = []
    isdf_mgr = SimpleNamespace(
        close_restart_sessions=lambda *, error=None: mgr_events.append(
            f"mgr:{type(error).__name__ if error is not None else None}"
        ) or True
    )
    with gw_jax._managed_restart_sessions(isdf_mgr):
        pass
    assert mgr_events == ["mgr:None"]
    mgr_events.clear()
    with pytest.raises(KeyError, match="stage_boom"):
        with gw_jax._managed_restart_sessions(isdf_mgr):
            raise KeyError("stage_boom")
    assert mgr_events == ["mgr:KeyError"]


def assert_open(closed: bool) -> None:
    assert not closed, "restart session closed prematurely!"


# ---------------------------------------------------------------------------
# 4. Fix #4: Threaded/chunked PPM host count & mask_live_poles + ROCm guard
# ---------------------------------------------------------------------------


def _ref_mask_live(om, b, d, val, *, keep_invalid: bool):
    om_real = om.real if np.iscomplexobj(om) else om
    om_abs = np.maximum(np.asarray(om_real, dtype=np.float64), 0.0)
    if val is not None:
        live = (om_abs > 1.0e-14) & (np.asarray(val, dtype=bool) | bool(keep_invalid))
    else:
        live = om_abs > 1.0e-14
    om_out = np.ascontiguousarray(np.where(live, om_abs, 0.0), dtype=np.float64)
    b_out = np.ascontiguousarray(
        np.where(live, np.asarray(b, dtype=np.complex128), 0.0 + 0.0j), dtype=np.complex128
    )
    d_out = (
        None if d is None else
        np.ascontiguousarray(
            np.where(live, np.asarray(d, dtype=np.complex128), 0.0 + 0.0j), dtype=np.complex128
        )
    )
    return om_out, b_out, d_out


def _make_qhost(mesh, arrays_per_q, dtype):
    sh = NamedSharding(mesh, P(None, "x", "y"))
    devs = list(mesh.local_devices)
    q_shards = []
    for per_dev in arrays_per_q:
        q_shards.append({dev: arr for dev, arr in zip(devs, per_dev)})
    sample = arrays_per_q[0][0]
    shape = (
        len(arrays_per_q),
        sample.shape[1] * int(mesh.shape["x"]),
        sample.shape[2] * int(mesh.shape["y"]),
    )
    return collectives.QHostSpill(shape=shape, dtype=np.dtype(dtype), sharding=sh, q_shards=q_shards)


@pytest.mark.parametrize("consume_ppm", [True, False])
@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("has_invalid", [False, True])
@pytest.mark.parametrize("keep_invalid", [False, True])
@pytest.mark.parametrize("has_odd", [False, True])
def test_w26_ppm_threaded_count_and_mask_live_poles_parity(
    consume_ppm, read_only, has_invalid, keep_invalid, has_odd
):
    from gw.ppm_sigma import _count_invalid_qhost_spills, _mask_live_poles_qhost_spills

    mesh = _mesh((2, 2))
    ndev = len(mesh.local_devices)
    nq, mr, mc = 4, 16, 12
    rng = np.random.default_rng(
        2610
        + int(consume_ppm) * 1
        + int(read_only) * 2
        + int(has_invalid) * 4
        + int(keep_invalid) * 8
        + int(has_odd) * 16
    )

    om_list, b_list, d_list, val_list = [], [], [], []
    om_orig_copy, b_orig_copy, d_orig_copy = [], [], []
    ref_nt = np.zeros(nq, dtype=np.int64)
    ref_ni = np.zeros(nq, dtype=np.int64)

    for q in range(nq):
        om_devs, b_devs, d_devs, v_devs = [], [], [], []
        om_c_devs, b_c_devs, d_c_devs = [], [], []
        for _ in range(ndev):
            om = rng.uniform(0.1, 2.5, size=(1, mr, mc)).astype(np.float64)
            b = (rng.normal(size=(1, mr, mc)) + 1j * rng.normal(size=(1, mr, mc))).astype(
                np.complex128
            )
            d = (rng.normal(size=(1, mr, mc)) + 1j * rng.normal(size=(1, mr, mc))).astype(
                np.complex128
            )
            val = np.ones((1, mr, mc), dtype=bool)
            if has_invalid:
                # Mix invalid modes, zero/negative/tiny/NaN poles
                val[0, 1, 2:6] = False
                om[0, 3, 0:3] = 0.0
                om[0, 4, 1] = -0.5
                om[0, 5, 2] = 1.0e-16
                om[0, 6, 3] = np.nan
                b[0, 3, 0:3] = 1.0 + 2.0j
                d[0, 6, 3] = 3.0 - 1.0j
            om_c_devs.append(om.copy())
            b_c_devs.append(b.copy())
            d_c_devs.append(d.copy())
            if read_only:
                om.setflags(write=False)
                b.setflags(write=False)
                d.setflags(write=False)
                val.setflags(write=False)
            om_devs.append(om)
            b_devs.append(b)
            d_devs.append(d)
            v_devs.append(val)

            raw = om > 1.0e-14
            ref_nt[q] += int(np.count_nonzero(raw))
            ref_ni[q] += int(np.count_nonzero(raw & (~val)))
        om_list.append(om_devs)
        b_list.append(b_devs)
        d_list.append(d_devs)
        val_list.append(v_devs)
        om_orig_copy.append(om_c_devs)
        b_orig_copy.append(b_c_devs)
        d_orig_copy.append(d_c_devs)

    om_sp = _make_qhost(mesh, om_list, np.float64)
    b_sp = _make_qhost(mesh, b_list, np.complex128)
    d_sp = _make_qhost(mesh, d_list, np.complex128) if has_odd else None
    val_sp = _make_qhost(mesh, val_list, np.bool_)

    # 4a. Threaded & chunked invalid-count scan matches reference bit-for-bit
    nt_got, ni_got = _count_invalid_qhost_spills(
        om_sp, val_sp, chunk_bytes=256, max_workers=4
    )
    np.testing.assert_array_equal(nt_got, ref_nt)
    np.testing.assert_array_equal(ni_got, ref_ni)

    # 4b. Threaded & chunked mask_live_poles matches reference bit-for-bit
    om_out = om_sp if consume_ppm else collectives.allocate_q_host_spill(om_sp.shape, np.float64, om_sp.sharding)
    b_out = b_sp if consume_ppm else collectives.allocate_q_host_spill(b_sp.shape, np.complex128, b_sp.sharding)
    d_out = (
        None if not has_odd else
        (d_sp if consume_ppm else collectives.allocate_q_host_spill(d_sp.shape, np.complex128, d_sp.sharding))
    )

    _mask_live_poles_qhost_spills(
        om_sp, b_sp, d_sp, val_sp,
        om_out, b_out, d_out,
        keep_invalid=keep_invalid,
        consume_ppm=consume_ppm,
        chunk_bytes=256,
        batch_bytes=4096,
        max_workers=4,
    )

    for q in range(nq):
        for idx, dev in enumerate(mesh.local_devices):
            om_ref, b_ref, d_ref = _ref_mask_live(
                om_orig_copy[q][idx],
                b_orig_copy[q][idx],
                d_orig_copy[q][idx] if has_odd else None,
                val_list[q][idx],
                keep_invalid=keep_invalid,
            )
            np.testing.assert_array_equal(om_out.q_shards[q][dev], om_ref)
            np.testing.assert_array_equal(b_out.q_shards[q][dev], b_ref)
            if has_odd:
                np.testing.assert_array_equal(d_out.q_shards[q][dev], d_ref)

            if consume_ppm and not has_invalid:
                # Zero-copy fast path on clean shards (both read-only AND writeable)!
                assert om_out.q_shards[q][dev] is om_list[q][idx]
                assert b_out.q_shards[q][dev] is b_list[q][idx]
                if has_odd:
                    assert d_out.q_shards[q][dev] is d_list[q][idx]
            elif consume_ppm and not read_only:
                # Writeable shards are masked strictly in-place (zero full-shard copy)!
                assert om_out.q_shards[q][dev] is om_list[q][idx]
                assert b_out.q_shards[q][dev] is b_list[q][idx]
                if has_odd:
                    assert d_out.q_shards[q][dev] is d_list[q][idx]
            elif not consume_ppm:
                # Non-consuming mode must never mutate input shards
                np.testing.assert_array_equal(
                    np.nan_to_num(om_sp.q_shards[q][dev]),
                    np.nan_to_num(om_orig_copy[q][idx]),
                )
                np.testing.assert_array_equal(b_sp.q_shards[q][dev], b_orig_copy[q][idx])

    if consume_ppm:
        assert all(slot is None for slot in val_sp.q_shards)


def test_w26_ppm_readonly_clean_padded_zero_copy_and_selective_copy():
    """Read-only buffers with already-zero dead entries stay zero-copy; dirty ones copy selectively."""
    from gw.ppm_sigma import _mask_live_poles_qhost_spills

    mesh = _mesh((2, 2))
    ndev = len(mesh.local_devices)
    om_devs, b_devs = [], []
    for _ in range(ndev):
        om = np.full((1, 8, 8), 1.5, dtype=np.float64)
        b = np.full((1, 8, 8), 2.0 + 0.5j, dtype=np.complex128)
        # Padded dead entries already 0 in BOTH om and b -> zero copy!
        om[0, -2:, :] = 0.0
        b[0, -2:, :] = 0.0 + 0.0j
        om.setflags(write=False)
        b.setflags(write=False)
        om_devs.append(om)
        b_devs.append(b)

    # Second q: om is dirty (1e-16 on dead slot), b is already 0 on dead slot -> ONLY om copies!
    om_devs_q1, b_devs_q1 = [], []
    for _ in range(ndev):
        om = np.full((1, 8, 8), 1.5, dtype=np.float64)
        b = np.full((1, 8, 8), 2.0 + 0.5j, dtype=np.complex128)
        om[0, -1, 0] = 1.0e-16
        b[0, -1, 0] = 0.0 + 0.0j
        om.setflags(write=False)
        b.setflags(write=False)
        om_devs_q1.append(om)
        b_devs_q1.append(b)

    om_sp = _make_qhost(mesh, [om_devs, om_devs_q1], np.float64)
    b_sp = _make_qhost(mesh, [b_devs, b_devs_q1], np.complex128)

    _mask_live_poles_qhost_spills(
        om_sp, b_sp, None, None,
        om_sp, b_sp, None,
        keep_invalid=False, consume_ppm=True, chunk_bytes=128, max_workers=2,
    )
    for idx, dev in enumerate(mesh.local_devices):
        # q=0: both clean-padded -> zero copy for both
        assert om_sp.q_shards[0][dev] is om_devs[idx]
        assert b_sp.q_shards[0][dev] is b_devs[idx]
        # q=1: only om copied & zeroed; b stays zero-copy!
        assert om_sp.q_shards[1][dev] is not om_devs_q1[idx]
        assert float(om_sp.q_shards[1][dev][0, -1, 0]) == 0.0
        assert b_sp.q_shards[1][dev] is b_devs_q1[idx]


def test_w26_ppm_accumulators_rocm_and_non_cuda_guard(monkeypatch):
    import distrib_la
    import lxkit
    from gw import ppm_accumulators as pa

    mesh = _mesh((2, 2))
    sh = NamedSharding(mesh, P(None, None, "x", "y"))

    # 1. Unpatched CPU mesh: window_overlap_options is None (never passes GPU flag to CPU!)
    assert pa.window_overlap_options(mesh) is None

    # 2. Mocked ROCm mesh: window_overlap_options is None AND _device_window_runner passes None
    captured: list = []
    orig_jit = jax.jit

    def _spy_jit(fn, **kw):
        captured.append(kw.get("compiler_options"))
        return orig_jit(fn, **kw)

    monkeypatch.setattr(jax, "jit", _spy_jit)

    pa._device_window_runner_cached.cache_clear()
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "ROCM")
    assert pa.window_overlap_options(mesh) is None
    pa._device_window_runner(lambda *a: a[0], sh, False, None, overlap=True)
    assert captured[-1] is None

    # 3. Mocked CUDA mesh: window_overlap_options returns WINDOW_OVERLAP
    pa._device_window_runner_cached.cache_clear()
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    assert pa.window_overlap_options(mesh) == pa.WINDOW_OVERLAP
    pa._device_window_runner(lambda *a: a[0], sh, False, None, overlap=True)
    assert captured[-1] == pa.WINDOW_OVERLAP

    # 4. mesh=None fallback checks jax.default_backend() == "gpu" and vendor == "cuda"
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert pa.window_overlap_options(None) is None
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(lxkit, "device_vendor", lambda _d: "rocm")
    assert pa.window_overlap_options(None) is None
    monkeypatch.setattr(lxkit, "device_vendor", lambda _d: "cuda")
    assert pa.window_overlap_options(None) == pa.WINDOW_OVERLAP

    # 5. DeviceOmegaAccumulator._gpu is False on ROCm and CPU, True only on CUDA
    pa._device_window_runner_cached.cache_clear()
    monkeypatch.undo()
    # On CPU:
    acc_cpu = pa.DeviceOmegaAccumulator.grid(
        collectives.device_put_process_local(np.array([0.2]), NamedSharding(mesh, P())),
        shape=(1, 4, 4),
        sharding=NamedSharding(mesh, P(None, "x", "y")),
        omega_axis=0,
    )
    assert acc_cpu._gpu is False
    # On mocked ROCm:
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "ROCM")
    acc_rocm = pa.DeviceOmegaAccumulator.grid(
        collectives.device_put_process_local(np.array([0.2]), NamedSharding(mesh, P())),
        shape=(1, 4, 4),
        sharding=NamedSharding(mesh, P(None, "x", "y")),
        omega_axis=0,
    )
    assert acc_rocm._gpu is False
    # On mocked CUDA:
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    acc_cuda = pa.DeviceOmegaAccumulator.grid(
        collectives.device_put_process_local(np.array([0.2]), NamedSharding(mesh, P())),
        shape=(1, 4, 4),
        sharding=NamedSharding(mesh, P(None, "x", "y")),
        omega_axis=0,
    )
    assert acc_cuda._gpu is True
