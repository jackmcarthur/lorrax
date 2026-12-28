"""W26 unit tests: direct 1-q GPU -> SlabIO streaming for ``disk_backed_w0``.

Covers:
1. Bit-for-bit ``W0_qmunu`` HDF5 parity (``0.0`` exact diff) and zero ``W0_host``
   allocation (spy-verified) across both ``nosym`` (identity ``mu_basis``, 9 q,
   non-empty ``deferred_conj_qs``) and ``ibz`` (non-identity orbit-packed
   ``mu_basis``, TRS=True and TRS=False with non-empty ``deferred_conj_qs``).
2. Non-identity ``mu_basis`` with unequal carriers (``n_packed != n_canonical``)
   and combined ``disk_backed_v + disk_backed_w0`` sharing a single ``SlabIO``
   ``mode="a"`` handle (and separate-path handling).
3. Clean fallbacks when ``tensors_filename`` is absent/missing,
   ``write_restart_tensors=False``, ``disk_backed_w0=False``, restart q-storage
   demotes an IBZ solve to ``full``, or a custom non-identity ``mu_basis``
   cannot unpack in place.
4. Async ``SlabIO`` overlap vs tight-HBM/``disk_v`` pre-solve sync, verifying
   device-buffer lifetime (zero premature ``.delete()`` / use-after-free).
5. Exception-safe ``try/finally`` cleanup when ``_on_static_q`` raises mid-loop
   (drains in-flight async write before deleting GPU buffer, closes ``SlabIO``
   uncommitted, releases ``hdf5_owner`` lock and ``chi0_host``).
6. End-to-end ``persist_w0_and_head(..., w0_already_written=True)`` integration
   and ``screening_host_staging_plan`` zero-``W0_host`` accounting.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from tests.unit.test_unit_w24_host_staged_screening import (  # noqa: E402
    _build_symmetric_crystal_pair,
    _make_gn_ppm_config,
    _mesh4,
)
from tests.unit.test_unit_w25_host_ram_and_rocm import _write_v_qmunu_h5  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _disk_w0_plan(
    *,
    disk_backed_w0: bool = True,
    disk_backed_v: bool = False,
    budget_bytes: float = 0.0,
    dyson_t2_bytes: float = 0.0,
    reason: str = "test_w26",
):
    from gw.screening import ScreeningHostStagingPlan

    return ScreeningHostStagingPlan(
        mode="host_staged",
        dyson_tier=2,
        disk_backed_w0=bool(disk_backed_w0),
        disk_backed_v=bool(disk_backed_v),
        reason=reason,
        resident_peak_bytes=0.0,
        staged_peak_bytes=0.0,
        dyson_t2_bytes=float(dyson_t2_bytes),
        budget_bytes=float(budget_bytes),
        host_bytes=0.0,
    )


class _FakeAsyncSlabIO:
    """Thread-backed mock ``SlabIO`` verifying async overlap & device buffer lifetime."""

    retained_previous_write_inputs = 3

    def __init__(self, *, write_delay_s: float = 0.05) -> None:
        self.write_delay_s = float(write_delay_s)
        self.events: list[tuple] = []
        self.datasets: dict[str, np.ndarray] = {}
        self.attrs: dict[str, dict] = {}
        self.uaf_detected: list[int] = []
        self.closed = False
        self.context_error = None
        self.sync_calls = 0
        self.submitted_arrays: list[tuple[int, object]] = []
        self._lock = threading.Lock()
        self._in_flight: list[threading.Thread] = []
        self._active_qs: set[int] = set()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.context_error = exc
        self.close()
        return False

    def create_dataset(self, name, *, shape, dtype, attrs=None):
        self.datasets[name] = np.zeros(tuple(int(s) for s in shape), dtype=np.dtype(dtype))
        self.attrs[name] = dict(attrs or {})

    def is_q_in_flight(self, q: int) -> bool:
        with self._lock:
            return int(q) in self._active_qs

    def any_in_flight(self) -> bool:
        with self._lock:
            return bool(self._active_qs)

    def write_slab(self, name, A, *, offset=None, **kwargs):
        del kwargs
        q0 = int(offset[0]) if offset is not None else 0
        self.submitted_arrays.append((q0, A))
        with self._lock:
            self._active_qs.add(q0)
            self.events.append(("write_enqueued", q0))

        def _worker():
            with self._lock:
                self.events.append(("write_started", q0))
            if isinstance(A, jax.Array) and A.is_deleted():
                with self._lock:
                    self.uaf_detected.append(q0)
            time.sleep(self.write_delay_s)
            if isinstance(A, jax.Array) and A.is_deleted():
                with self._lock:
                    self.uaf_detected.append(q0)
            else:
                arr_np = np.asarray(A)
                ds = self.datasets[name]
                n_log = ds.shape[-1]
                ds[q0 : q0 + arr_np.shape[0]] = arr_np[:, :n_log, :n_log]
            with self._lock:
                self._active_qs.discard(q0)
                self.events.append(("write_finished", q0))

        t = threading.Thread(target=_worker, daemon=True)
        with self._lock:
            self._in_flight.append(t)
        t.start()

    def sync_writes(self):
        self.sync_calls += 1
        with self._lock:
            threads = list(self._in_flight)
            self._in_flight.clear()
        for t in threads:
            t.join()
        with self._lock:
            self.events.append(("sync_writes",))

    def close(self):
        self.sync_writes()
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Bit-for-bit parity & zero W0_host allocation (identity + non-identity, TRS +/-)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["nosym", "ibz"])
@pytest.mark.parametrize("trs_allowed", [True, False])
def test_w26_direct_stream_parity_and_zero_w0_host_ibz_and_nosym_p4(
    monkeypatch, tmp_path, kind, trs_allowed
):
    from common import collectives
    from ffi import fft as F
    from gw import gw_output, restart_q_storage
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import compute_screening_host_staged, screening_requests_for

    mesh = _mesh4((2, 2))
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=trs_allowed, seed=26100 + int(trs_allowed))
    fx = pair[kind]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    if kind == "nosym":
        assert meta.mu_basis.is_identity is True
    else:
        assert meta.mu_basis.is_identity is False

    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.do_screened = True
    reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None
        )

        # Reference legacy path: W0_host in RAM -> _stream_write_w0_slab
        V_leg = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False)
        )
        with restart_q_storage.capture_scope():
            W_leg = compute_screening_host_staged(
                wfns, V_leg, reqs,
                quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=_disk_w0_plan(disk_backed_w0=False),
                release_v=True, release_w0=False,
                tensors_filename=None,
                print_fn=lambda *a, **k: None,
            )
        legacy_h5 = tmp_path / f"legacy_{kind}_trs{int(trs_allowed)}.h5"
        with h5py.File(legacy_h5, "w"):
            pass
        gw_output._stream_write_w0_slab(
            str(legacy_h5),
            W_leg["static"].values,
            n_rmu_logical=int(meta.n_rmu),
            mesh=mesh,
            mu_basis=meta.mu_basis,
            qirr=None,
            name="W0_qmunu",
        )

        # Direct-streaming path: spy on allocate_q_host_spill, AsyncQHostWriter, _stream_write_w0_slab
        direct_h5 = tmp_path / f"direct_{kind}_trs{int(trs_allowed)}.h5"
        with h5py.File(direct_h5, "w"):
            pass

        from gw import screening as _scr

        alloc_calls: list[tuple[tuple[int, ...], str]] = []
        static_alloc_calls: list[tuple[tuple[int, ...], str]] = []
        static_async_host_submits: list[tuple[tuple[int, ...], int]] = []
        stream_write_calls: list[str] = []
        in_static = {"flag": False}
        in_spill = {"depth": 0}
        orig_alloc = collectives.allocate_q_host_spill
        orig_spill = collectives.spill_to_q_host
        orig_submit = collectives.AsyncQHostWriter.submit
        orig_stream = gw_output._stream_write_w0_slab
        orig_static = _scr._compute_static_w_host_staged

        def _spy_static(*a, **kw):
            in_static["flag"] = True
            try:
                return orig_static(*a, **kw)
            finally:
                in_static["flag"] = False

        def _spy_spill(*a, **kw):
            in_spill["depth"] += 1
            try:
                return orig_spill(*a, **kw)
            finally:
                in_spill["depth"] -= 1

        def _spy_alloc(shape, dtype, sharding, *args, **kwargs):
            # Track direct allocate_q_host_spill calls (W0_host, Omega/B/valid/a_odd/B_odd),
            # excluding spill_to_q_host's internal container helper (chi0_host, 1-q W0_gamma, chi_probe).
            if in_spill["depth"] == 0:
                rec = (tuple(int(s) for s in shape), str(np.dtype(dtype)))
                alloc_calls.append(rec)
                if in_static["flag"]:
                    static_alloc_calls.append(rec)
            return orig_alloc(shape, dtype, sharding, *args, **kwargs)

        def _spy_submit(self, spill, q0, arr, **kw):
            if in_static["flag"]:
                static_async_host_submits.append((tuple(int(s) for s in spill.shape), int(q0)))
            return orig_submit(self, spill, q0, arr, **kw)

        def _spy_stream(*a, **kw):
            stream_write_calls.append(str(kw.get("name", "W0_qmunu")))
            return orig_stream(*a, **kw)

        V_dir = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False)
        )
        monkeypatch.setattr(_scr, "_compute_static_w_host_staged", _spy_static)
        monkeypatch.setattr(collectives, "spill_to_q_host", _spy_spill)
        monkeypatch.setattr(collectives, "allocate_q_host_spill", _spy_alloc)
        monkeypatch.setattr(collectives.AsyncQHostWriter, "submit", _spy_submit)
        monkeypatch.setattr(gw_output, "_stream_write_w0_slab", _spy_stream)

        with restart_q_storage.capture_scope():
            W_dir = compute_screening_host_staged(
                wfns, V_dir, reqs,
                quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=_disk_w0_plan(disk_backed_w0=True),
                release_v=True, release_w0=False,
                tensors_filename=str(direct_h5),
                print_fn=lambda *a, **k: None,
            )

    assert W_dir.get("_w0_flushed_to_disk") is True
    assert W_dir.get("_w0_direct_streamed") is True
    assert collectives.q_host_spill_nbytes(W_dir["static"].values) == 0
    assert stream_write_calls == [], "Direct streaming must bypass _stream_write_w0_slab entirely"
    assert static_alloc_calls == [], f"Must not allocate W0_host during static Dyson; got {static_alloc_calls}"
    assert static_async_host_submits == [], (
        f"Must not spill W0_q to AsyncQHostWriter during static Dyson; got {static_async_host_submits}"
    )

    # Probe allocates only Omega (float64), B (complex128), valid (bool) [+ a_odd, B_odd shell when broken TRS].
    c128_allocs = [sh for sh, dt in alloc_calls if dt == "complex128"]
    expected_probe_c128 = 1 if trs_allowed else 3
    assert len(c128_allocs) == expected_probe_c128, (
        f"Expected only probe complex128 allocations ({expected_probe_c128}), "
        f"got {len(c128_allocs)}: {alloc_calls}"
    )

    # Verify bit-for-bit identical W0_qmunu dataset and receipt attrs on disk!
    with h5py.File(legacy_h5, "r") as hf_l, h5py.File(direct_h5, "r") as hf_d:
        w_l = np.asarray(hf_l["W0_qmunu"])
        w_d = np.asarray(hf_d["W0_qmunu"])
        assert w_d.shape == w_l.shape
        assert w_d.dtype == w_l.dtype
        assert float(np.max(np.abs(w_d - w_l))) == 0.0
        for attr_key in ("restart_logical_shape", "restart_carrier_shape", "restart_padded_axes"):
            assert np.array_equal(
                np.asarray(hf_d["W0_qmunu"].attrs[attr_key]),
                np.asarray(hf_l["W0_qmunu"].attrs[attr_key]),
            )

    # Verify W0_gamma and PPM fit results match legacy to machine precision.
    g_l = np.asarray(collectives.slice_host_spill(W_leg["_gamma_rows"]["static"], 0, 1))
    g_d = np.asarray(collectives.slice_host_spill(W_dir["_gamma_rows"]["static"], 0, 1))
    assert float(np.max(np.abs(g_d - g_l))) == 0.0

    om_l = np.asarray(collectives.restore_q_host_spill(W_leg["ppm_prefitted"].Omega_q, consume=True))
    om_d = np.asarray(collectives.restore_q_host_spill(W_dir["ppm_prefitted"].Omega_q, consume=True))
    b_l = np.asarray(collectives.restore_q_host_spill(W_leg["ppm_prefitted"].B_q, consume=True))
    b_d = np.asarray(collectives.restore_q_host_spill(W_dir["ppm_prefitted"].B_q, consume=True))
    assert float(np.max(np.abs(om_d - om_l))) < 1e-14
    assert float(np.max(np.abs(b_d - b_l))) < 1e-14
    if not trs_allowed:
        odd_l = np.asarray(collectives.restore_q_host_spill(W_leg["ppm_prefitted"].B_odd_q, consume=True))
        odd_d = np.asarray(collectives.restore_q_host_spill(W_dir["ppm_prefitted"].B_odd_q, consume=True))
        assert float(np.max(np.abs(odd_d - odd_l))) < 1e-14


# ---------------------------------------------------------------------------
# 2. Unequal-carrier non-identity mu_basis & shared-handle disk_v + direct_w0
# ---------------------------------------------------------------------------


def test_w26_direct_writer_unequal_packed_vs_canonical_basis_p4(tmp_path):
    """DirectW0SlabWriter handles non-identity mu_basis with n_packed != n_canonical bit-identically."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from common.grouped_layout import build_square_grouped_shard_layout
    from gw.gw_output import DirectW0SlabWriter, _stream_write_w0_slab
    from runtime.padding import padded_mu_extent

    mesh = _mesh4((2, 2))
    # 5 logical centroids in two uneven orbits [0,0,0, 1,1]: on 2 shards,
    # shard 0 gets orbit 0 (3 slots), shard 1 gets orbit 1 (2 slots + 1 pad) -> n_packed=6,
    # while canonical carrier for n_logical=5 on 2x2 mesh is padded_mu_extent(5, 2x2) = 6 or 8.
    # Use 7 logical centroids with groups [0,0,0,0,0, 1,1] -> shard_size=5 -> n_packed=10 != n_canonical=8!
    n_log = 7
    groups = np.asarray([0, 0, 0, 0, 0, 1, 1], dtype=np.int32)
    n_can = int(padded_mu_extent(n_log, mesh))
    layout = build_square_grouped_shard_layout(groups, (2, 2))
    basis = PackedCentroidBasis(
        mesh_xy=mesh,
        layout=layout,
        canonical_indices=np.arange(n_log * 3, dtype=np.int32).reshape(n_log, 3),
        n_canonical=n_can,
        lattice=(8, 8, 8),
    )
    assert not basis.is_identity
    assert basis.n_packed != basis.n_canonical

    rng = np.random.default_rng(26201)
    nq = 3
    w_can = np.zeros((nq, n_can, n_can), dtype=np.complex128)
    w_can[:, :n_log, :n_log] = (
        rng.normal(size=(nq, n_log, n_log)) + 1j * rng.normal(size=(nq, n_log, n_log))
    )
    face = NamedSharding(mesh, P(None, "x", "y"))
    w_can_dev = device_put_process_local(w_can, face)
    w_pk_dev = basis.pack_operator(w_can_dev)
    assert tuple(w_pk_dev.shape) == (nq, basis.n_packed, basis.n_packed)

    h5_ref = tmp_path / "ref_unequal.h5"
    h5_dir = tmp_path / "dir_unequal.h5"
    with h5py.File(h5_ref, "w"), h5py.File(h5_dir, "w"):
        pass

    _stream_write_w0_slab(
        str(h5_ref), w_pk_dev, n_rmu_logical=n_log, mesh=mesh, mu_basis=basis, name="W0_qmunu"
    )
    w_pk_np = np.asarray(w_pk_dev)
    with DirectW0SlabWriter(
        str(h5_dir),
        src_shape=tuple(int(s) for s in w_pk_dev.shape),
        dtype=np.complex128,
        n_rmu_logical=n_log,
        mesh=mesh,
        mu_basis=basis,
        name="W0_qmunu",
    ) as writer:
        for q in range(nq):
            q_arr = device_put_process_local(w_pk_np[q : q + 1], face)
            writer.submit(None, q, q_arr, delete=True, overlap=True)
        writer.flush()

    with h5py.File(h5_ref, "r") as fr, h5py.File(h5_dir, "r") as fd:
        a_r = np.asarray(fr["W0_qmunu"])
        a_d = np.asarray(fd["W0_qmunu"])
        assert a_d.shape == (nq, n_log, n_log)
        assert bool(fd["W0_qmunu"].attrs["W0_ready"]) is False
        assert float(np.max(np.abs(a_d - a_r))) == 0.0
        assert float(np.max(np.abs(a_d - w_can[:, :n_log, :n_log]))) == 0.0


def test_w26_disk_v_plus_direct_w0_shares_single_slabio_handle_p4(monkeypatch, tmp_path):
    """Combined disk_backed_v + disk_backed_w0 opens ONE mode='a' SlabIO handle during static Dyson."""
    from common import collectives
    from ffi import fft as F
    from file_io import slab_io
    from gw import gw_output, restart_q_storage
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import compute_screening_host_staged, screening_requests_for

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=26250)["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.do_screened = True
    reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)

    tensors_h5 = tmp_path / "shared_disk_v_w0.h5"
    _write_v_qmunu_h5(tensors_h5, V_q, meta, mesh, tag_ibz=True)

    opens: list[tuple[str, str]] = []
    orig_init = slab_io.SlabIO.__init__

    def _spy_init(self, path, *, mode, mesh=None):
        opens.append((str(path), str(mode)))
        return orig_init(self, path, mode=mode, mesh=mesh)

    stream_calls: list[str] = []
    monkeypatch.setattr(
        gw_output,
        "_stream_write_w0_slab",
        lambda *a, **k: stream_calls.append("called"),
    )

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None
        )
        V_in = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False)
        )
        monkeypatch.setattr(slab_io.SlabIO, "__init__", _spy_init)
        with restart_q_storage.capture_scope():
            W_out = compute_screening_host_staged(
                wfns, V_in, reqs,
                quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=_disk_w0_plan(disk_backed_w0=True, disk_backed_v=True),
                release_v=True, release_w0=False,
                tensors_filename=str(tensors_h5),
                print_fn=lambda *a, **k: None,
            )

    assert W_out.get("_v_disk_backed") is True
    assert W_out.get("_w0_flushed_to_disk") is True
    assert W_out.get("_w0_direct_streamed") is True
    assert stream_calls == []
    # Expect exactly 2 SlabIO opens on tensors_h5 total:
    # 1) mode='a' shared by disk_v + direct_w0 during static Dyson,
    # 2) mode='r' shared by disk_v + disk_w0 during probe Dyson.
    assert opens == [(str(tensors_h5), "a"), (str(tensors_h5), "r")], f"Unexpected SlabIO opens: {opens}"
    with h5py.File(tensors_h5, "r") as hf:
        assert "V_qmunu" in hf and "W0_qmunu" in hf
        assert hf["W0_qmunu"].shape == (int(V_q.values.shape[0]), int(meta.n_rmu), int(meta.n_rmu))
        assert np.isfinite(np.asarray(hf["W0_qmunu"])).all()


# ---------------------------------------------------------------------------
# 3. Clean fallbacks (missing path, write_restart_tensors=False, non-wedge, custom basis)
# ---------------------------------------------------------------------------


def test_w26_direct_stream_fallbacks_p4(monkeypatch, tmp_path):
    from common import collectives
    from ffi import fft as F
    from gw import restart_q_storage, screening
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import compute_screening_host_staged, screening_requests_for

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=26300)["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    reqs = screening_requests_for(ComputeMode.GN_PPM, _make_gn_ppm_config(write_restart_tensors=True))

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, _make_gn_ppm_config().minimax_config, print_fn=lambda *a, **k: None
        )

        # Fallback A: tensors_filename=None
        cfg_w = _make_gn_ppm_config(write_restart_tensors=True)
        V_a = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        W_a = compute_screening_host_staged(
            wfns, V_a, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_w, meta=meta, mesh_xy=mesh,
            host_plan=_disk_w0_plan(disk_backed_w0=True),
            release_v=True, release_w0=False,
            tensors_filename=None,
            print_fn=lambda *a, **k: None,
        )
        assert not W_a.get("_w0_direct_streamed", False)
        assert not W_a.get("_w0_flushed_to_disk", False)
        assert collectives.q_host_spill_nbytes(W_a["static"].values) > 0

        # Fallback B: tensors_filename does not exist
        missing_h5 = tmp_path / "does_not_exist.h5"
        V_b = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        W_b = compute_screening_host_staged(
            wfns, V_b, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_w, meta=meta, mesh_xy=mesh,
            host_plan=_disk_w0_plan(disk_backed_w0=True),
            release_v=True, release_w0=False,
            tensors_filename=str(missing_h5),
            print_fn=lambda *a, **k: None,
        )
        assert not W_b.get("_w0_direct_streamed", False)
        assert not missing_h5.exists()
        assert collectives.q_host_spill_nbytes(W_b["static"].values) > 0
        from common import gpu_utils as _gu
        _v_sh = tuple(int(s) for s in V_q.values.shape)
        _m_b = 16.0 * float(_v_sh[1] * _v_sh[2]) / float(mesh.size)
        _qm_b = float(_v_sh[0]) * _m_b
        # Fallback from disk_backed_w0=True to resident W0_host must update host hold telemetry
        # to 3*QM + 2*M (Wave 27F includes retained W0_gamma + W_probe_gamma rows).
        assert _gu.host_holds()["screening.host_staged"] == pytest.approx(3.0 * _qm_b + 2.0 * _m_b)

        # Fallback C: write_restart_tensors=False even when tensors_filename exists
        existing_h5 = tmp_path / "untouched_no_write.h5"
        with h5py.File(existing_h5, "w") as f:
            f.attrs["sentinel"] = "keep"
        cfg_nw = _make_gn_ppm_config(write_restart_tensors=False)
        V_c = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        W_c = compute_screening_host_staged(
            wfns, V_c, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_nw, meta=meta, mesh_xy=mesh,
            host_plan=_disk_w0_plan(disk_backed_w0=True),
            release_v=True, release_w0=False,
            tensors_filename=str(existing_h5),
            print_fn=lambda *a, **k: None,
        )
        assert not W_c.get("_w0_direct_streamed", False)
        with h5py.File(existing_h5, "r") as f:
            assert "W0_qmunu" not in f

        # Fallback D: disk_backed_w0=False with write_restart_tensors=True must NOT touch file (SC safety!)
        sc_h5 = tmp_path / "sc_intermediate_untouched.h5"
        with h5py.File(sc_h5, "w") as f:
            f.attrs["sentinel"] = "sc_iter"
        V_d = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        W_d = compute_screening_host_staged(
            wfns, V_d, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_w, meta=meta, mesh_xy=mesh,
            host_plan=_disk_w0_plan(disk_backed_w0=False),
            release_v=True, release_w0=False,
            tensors_filename=str(sc_h5),
            print_fn=lambda *a, **k: None,
        )
        assert not W_d.get("_w0_direct_streamed", False)
        assert not W_d.get("_w0_flushed_to_disk", False)
        with h5py.File(sc_h5, "r") as f:
            assert "W0_qmunu" not in f

        # Fallback E: IBZ solve when restart_q_storage resolves mode='full' (store_wedge=False)
        full_only_h5 = tmp_path / "full_only.h5"
        with h5py.File(full_only_h5, "w"):
            pass
        monkeypatch.setattr(
            restart_q_storage,
            "resolve_restart_q_storage_for_run",
            lambda *a, **k: restart_q_storage.RestartQStorage(
                mode="full", requested="auto", resolution=None, reason="test_forced_full"
            ),
        )
        V_e = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        W_e = compute_screening_host_staged(
            wfns, V_e, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_w, meta=meta, mesh_xy=mesh,
            host_plan=_disk_w0_plan(disk_backed_w0=True),
            release_v=True, release_w0=False,
            tensors_filename=str(full_only_h5),
            print_fn=lambda *a, **k: None,
        )
        assert not W_e.get("_w0_direct_streamed", False)
        assert not W_e.get("_w0_flushed_to_disk", False)
        assert collectives.q_host_spill_nbytes(W_e["static"].values) > 0
        with h5py.File(full_only_h5, "r") as f:
            assert "W0_qmunu" not in f

    # Fallback F: custom non-identity mu_basis lacking unpack_operator -> _resolve_direct_w0_spec returns None
    monkeypatch.undo()
    custom_basis = NS(is_identity=False, lattice=meta.mu_basis.lattice)
    meta_custom = NS(**{**vars(meta), "mu_basis": custom_basis})
    spec_none = screening._resolve_direct_w0_spec(
        str(existing_h5),
        chi0_shape=tuple(int(s) for s in V_q.values.shape),
        use_ibz_w=True,
        tables={"irr_idx": V_q.irr_idx, "sym_idx": V_q.sym_idx},
        config=cfg_w,
        sym=sym,
        centroid_indices=cidx,
        meta=meta_custom,
        mesh_xy=mesh,
        disk_v=None,
        host_plan=_disk_w0_plan(disk_backed_w0=True),
    )
    assert spec_none is None


# ---------------------------------------------------------------------------
# 4. Async overlap vs tight-HBM pre-solve sync & zero use-after-free
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("overlap_dyson", [True, False])
def test_w26_direct_writer_async_overlap_and_buffer_lifetime_p4(tmp_path, overlap_dyson):
    """Verify async SlabIO overlap with q+1 solve when overlap_dyson=True and strict pre-solve drain when False."""
    from common.collectives import device_put_process_local
    from gw.gw_output import DirectW0SlabWriter

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu = 4, 8
    rng = np.random.default_rng(26400 + int(overlap_dyson))
    data = rng.normal(size=(nq, mu, mu)) + 1j * rng.normal(size=(nq, mu, mu))
    fake_io = _FakeAsyncSlabIO(write_delay_s=0.06)
    dummy_path = tmp_path / f"fake_async_{int(overlap_dyson)}.h5"

    prev_still_in_flight_during_next_solve: list[bool] = []
    with DirectW0SlabWriter(
        str(dummy_path),
        src_shape=(nq, mu, mu),
        dtype=np.complex128,
        n_rmu_logical=mu,
        mesh=mesh,
        mu_basis=None,
        name="W0_qmunu",
        slab_io=fake_io,
        overlap_dyson=overlap_dyson,
    ) as writer:
        for q in range(nq):
            # Mimic w_isdf._run_1q_host_staged_dyson calling writer.flush() before solve_1q_fn(q):
            writer.flush()
            if q > 0:
                prev_still_in_flight_during_next_solve.append(fake_io.is_q_in_flight(q - 1))
            q_arr = device_put_process_local(data[q : q + 1], face)
            writer.submit(None, q, q_arr, delete=True, overlap=True)
        writer.flush()

    assert fake_io.uaf_detected == [], f"Detected deleted-array use-after-free: {fake_io.uaf_detected}"
    assert all(arr.is_deleted() for _, arr in fake_io.submitted_arrays), "All submitted GPU slabs must be freed"
    assert float(np.max(np.abs(fake_io.datasets["W0_qmunu"] - data))) == 0.0

    if overlap_dyson:
        assert any(prev_still_in_flight_during_next_solve), (
            "With overlap_dyson=True, W_{q-1}'s async write must overlap with iteration q!"
        )
        # sync_writes called once before each q>=1 submit (nq-1) + once on final flush = nq
        assert fake_io.sync_calls == nq
    else:
        assert not any(prev_still_in_flight_during_next_solve), (
            "With overlap_dyson=False, W_{q-1} must be drained before iteration q begins!"
        )


def test_w26_resolve_overlap_dyson_respects_hbm_budget_and_disk_v(tmp_path):
    """_resolve_direct_w0_spec disables overlap_dyson when disk_v is active or dyson_t2 + M > budget."""
    from gw import screening

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=26450)["ibz"]
    meta, sym, V_q, cidx = fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    h5_p = tmp_path / "budget_check.h5"
    with h5py.File(h5_p, "w"):
        pass

    chi_sh = tuple(int(s) for s in V_q.values.shape)
    m_bytes = 16.0 * chi_sh[1] * chi_sh[2] / float(mesh.size)
    tables = {"irr_idx": V_q.irr_idx, "sym_idx": V_q.sym_idx}

    # Sufficient HBM headroom & disk_v=None -> overlap_dyson=True
    spec_room = screening._resolve_direct_w0_spec(
        str(h5_p), chi0_shape=chi_sh, use_ibz_w=True, tables=tables,
        config=cfg, sym=sym, centroid_indices=cidx, meta=meta, mesh_xy=mesh,
        disk_v=None,
        host_plan=_disk_w0_plan(disk_backed_w0=True, dyson_t2_bytes=10 * m_bytes, budget_bytes=12 * m_bytes),
    )
    assert spec_room is not None and spec_room.overlap_dyson is True

    # Tight HBM (dyson_t2 + M > budget) -> overlap_dyson=False
    spec_tight = screening._resolve_direct_w0_spec(
        str(h5_p), chi0_shape=chi_sh, use_ibz_w=True, tables=tables,
        config=cfg, sym=sym, centroid_indices=cidx, meta=meta, mesh_xy=mesh,
        disk_v=None,
        host_plan=_disk_w0_plan(disk_backed_w0=True, dyson_t2_bytes=10 * m_bytes, budget_bytes=10.5 * m_bytes),
    )
    assert spec_tight is not None and spec_tight.overlap_dyson is False

    # disk_v active -> overlap_dyson=False regardless of HBM room
    fake_disk_v = screening._DiskVSpec(
        path=str(h5_p), mu_logical=int(meta.n_rmu), n_can=int(meta.mu_basis.n_canonical),
        dtype=np.dtype(np.complex128), basis=meta.mu_basis,
        parent_disk_rows=np.arange(chi_sh[0], dtype=np.int64), full_bz_on_disk=False,
    )
    spec_dv = screening._resolve_direct_w0_spec(
        str(h5_p), chi0_shape=chi_sh, use_ibz_w=True, tables=tables,
        config=cfg, sym=sym, centroid_indices=cidx, meta=meta, mesh_xy=mesh,
        disk_v=fake_disk_v,
        host_plan=_disk_w0_plan(disk_backed_w0=True, dyson_t2_bytes=10 * m_bytes, budget_bytes=100 * m_bytes),
    )
    assert spec_dv is not None and spec_dv.overlap_dyson is False

    # Non-identity basis with n_can > n_packed prices max(n_packed^2, n_can^2) for overlap_dyson.
    n_pk = int(chi_sh[1])
    n_can_big = int(meta.mu_basis.n_canonical) + 4
    big_basis = NS(
        is_identity=False,
        lattice=meta.mu_basis.lattice,
        n_packed=n_pk,
        n_canonical=n_can_big,
        unpack_operator=lambda x, consume=True: x,
    )
    meta_big = NS(**{**vars(meta), "n_rmu": n_can_big, "mu_basis": big_basis})
    m_pk = 16.0 * float(n_pk * n_pk) / float(mesh.size)
    m_can = 16.0 * float(n_can_big * n_can_big) / float(mesh.size)
    assert m_can > m_pk
    spec_unpacked = screening._resolve_direct_w0_spec(
        str(h5_p), chi0_shape=chi_sh, use_ibz_w=True, tables=tables,
        config=cfg, sym=sym, centroid_indices=cidx, meta=meta_big, mesh_xy=mesh,
        disk_v=None,
        host_plan=_disk_w0_plan(
            disk_backed_w0=True,
            dyson_t2_bytes=10.0 * m_pk,
            budget_bytes=10.0 * m_pk + 0.5 * (m_pk + m_can),
        ),
    )
    assert spec_unpacked is not None and spec_unpacked.overlap_dyson is False


# ---------------------------------------------------------------------------
# 5. Exception-safe try/finally resource cleanup inside _on_static_q
# ---------------------------------------------------------------------------


def test_w26_error_inside_on_static_q_cleans_up_slabio_and_gpu_buffers_p4(monkeypatch, tmp_path):
    """An exception inside _on_static_q drains async writes before deleting buffers and releases HDF5 locks."""
    from common import collectives, sanity
    from ffi import fft as F
    from file_io import hdf5_owner, slab_io
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import _compute_static_w_host_staged

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=26500)["nosym"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None
        )

        # Part A: Real SlabIO handle closes cleanly & releases hdf5_owner lock on error in _on_static_q(q=1)
        err_h5 = tmp_path / "err_real_slabio.h5"
        with h5py.File(err_h5, "w"):
            pass
        calls = {"n": 0}
        orig_fin = sanity.finite_stats_program

        def _boom_on_q1(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected _on_static_q failure at q=1")
            return orig_fin(*args, **kwargs)

        monkeypatch.setattr(sanity, "finite_stats_program", _boom_on_q1)
        V_sp = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        state: dict = {}
        with pytest.raises(RuntimeError, match="injected _on_static_q failure at q=1"):
            _compute_static_w_host_staged(
                wfns, V_sp, quad,
                e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg, meta=meta, mesh_xy=mesh,
                direct_w0_path=str(err_h5),
                host_plan=_disk_w0_plan(disk_backed_w0=True),
                direct_w0_state=state,
                print_fn=lambda *a, **k: None,
            )
        assert "spec" not in state
        assert hdf5_owner.live_verdict(str(err_h5)) == "free"

        # Part B: Async mock SlabIO drains q=0 write BEFORE deleting slab_0 when q=1 raises!
        fake_io = _FakeAsyncSlabIO(write_delay_s=0.05)

        class _SlabIOStandIn:
            direct_posix_contig_write_allowed = staticmethod(slab_io.SlabIO.direct_posix_contig_write_allowed)

            def __new__(cls, path, *, mode, mesh=None):
                return fake_io

        monkeypatch.setattr(slab_io, "SlabIO", _SlabIOStandIn)
        calls["n"] = 0
        V_sp2 = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        with pytest.raises(RuntimeError, match="injected _on_static_q failure at q=1"):
            _compute_static_w_host_staged(
                wfns, V_sp2, quad,
                e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg, meta=meta, mesh_xy=mesh,
                direct_w0_path=str(err_h5),
                host_plan=_disk_w0_plan(disk_backed_w0=True),
                direct_w0_state={},
                print_fn=lambda *a, **k: None,
            )
        assert fake_io.closed is True
        assert isinstance(fake_io.context_error, RuntimeError)
        assert fake_io.uaf_detected == [], f"UAF on error unwind: {fake_io.uaf_detected}"
        assert len(fake_io.submitted_arrays) == 1
        assert fake_io.submitted_arrays[0][1].is_deleted()


# ---------------------------------------------------------------------------
# 6. persist_w0_and_head integration & screening_host_staging_plan accounting
# ---------------------------------------------------------------------------


def test_w26_direct_stream_persist_w0_and_head_end_to_end_p4(monkeypatch, tmp_path):
    """After direct streaming sets _w0_flushed_to_disk, persist_w0_and_head stamps metadata without rewriting W0."""
    from common import collectives
    from ffi import fft as F
    from gw import gw_output, restart_q_storage
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import compute_screening_host_staged, screening_requests_for

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=26600)["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.do_screened = True
    reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)

    restart_h5 = tmp_path / "isdf_w26_persist.h5"
    with h5py.File(restart_h5, "w"):
        pass

    stream_calls: list[str] = []
    monkeypatch.setattr(
        gw_output,
        "_stream_write_w0_slab",
        lambda *a, **k: stream_calls.append("called"),
    )

    class _FakeHeadResolver:
        def at(self, omega):
            return NS(
                omega=complex(omega),
                vc0=complex(1.25, 0.0),
                wcoul0=complex(0.42 if abs(omega) == 0 else 0.91, 0.0),
                S_cart=None,
                source="unit_test",
                response_kind=None,
            )

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None
        )
        V_sp = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        with restart_q_storage.capture_scope():
            W_dir = compute_screening_host_staged(
                wfns, V_sp, reqs,
                quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=_disk_w0_plan(disk_backed_w0=True),
                release_v=True, release_w0=False,
                tensors_filename=str(restart_h5),
                print_fn=lambda *a, **k: None,
            )
            assert W_dir.get("_w0_flushed_to_disk") is True
            assert W_dir.get("_w0_direct_streamed") is True
            # Immediately after DirectW0SlabWriter closes (before persist_w0_and_head),
            # W0_ready MUST be False so a crash before head commit cannot leave a torn W0_ready=True.
            with h5py.File(restart_h5, "r") as hf_mid:
                assert "W0_qmunu" in hf_mid
                assert bool(hf_mid["W0_qmunu"].attrs["W0_ready"]) is False

            gw_output.persist_w0_and_head(
                W_dir["static"],
                tensors_filename=str(restart_h5),
                head_resolver=_FakeHeadResolver(),
                config=cfg,
                meta=meta,
                mesh_xy=mesh,
                sym=sym,
                centroid_indices=cidx,
                w0_already_written=bool(W_dir.get("_w0_flushed_to_disk", False)),
                print_fn=lambda *a, **k: None,
            )

    assert stream_calls == [], "persist_w0_and_head must not rewrite W0_qmunu when already direct-streamed"
    from symmetry_maps import read_tables
    from symmetry_maps.qirr_store import QIRR_TABLE_SUFFIX

    with h5py.File(restart_h5, "r") as hf:
        assert "W0_qmunu" in hf
        assert bool(hf["W0_qmunu"].attrs["W0_ready"]) is True
        assert str(hf["W0_qmunu"].attrs["q_storage"]) == "ibz"
        assert ("W0_qmunu" + QIRR_TABLE_SUFFIX) in hf
        tbl = read_tables(hf, "W0_qmunu")
        assert tbl.q_irr_frac.shape[0] == int(V_q.values.shape[0])
        assert "vhead" in hf and "whead" in hf
        assert np.asarray(hf["whead"]).shape == (2,)
        assert np.isfinite(np.asarray(hf["W0_qmunu"])).all()


def test_w26_host_staging_plan_zero_w0_host_accounting():
    """screening_host_staging_plan accounts for 0 B W0_host and 0 separate persist stage when disk_backed_w0=True."""
    from gw.gw_config import ComputeMode
    from gw.screening import screening_host_staging_plan

    # 80 Ry / 73k mu MoS2 (Q=5, P=16): M = 5.36 GB, QM = 26.80 GB/rank
    m = 16.0 * (73216.0 ** 2) / 16.0
    qm = 5.0 * m
    plan = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=51.2e9,
    )
    assert plan.disk_backed_w0 is True
    assert plan.disk_backed_v is True
    # Wave 28B: 1.5625*QM + 2*M = 52.60 GB > 51.2 GB auto-engages disk_backed_poles -> 1.0*QM + 2*M!
    assert plan.disk_backed_poles is True
    assert plan.host_bytes == pytest.approx(1.0 * qm + 2.0 * m)
    # With disk_backed_poles explicitly disabled: static peak 1.0*QM, probe peak 1.5625*QM + 2*M.
    plan_ram = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=51.2e9, _force_disk_poles=False,
    )
    assert plan_ram.disk_backed_poles is False
    assert plan_ram.host_bytes == pytest.approx(1.5625 * qm + 2.0 * m)

    # Small synthetic GPU deck where staged_persist would exceed dyson_t2 if not zeroed under disk_backed_w0:
    plan_small_disk = screening_host_staging_plan(
        n_mu=1024, n_q=16, ranks=4, F_bytes=1e6,
        budget_bytes=10e6, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=False,
        host_budget_bytes=1.0,
    )
    assert plan_small_disk.disk_backed_w0 is True
    m_small = 16.0 * (1024 ** 2) / 4.0
    assert plan_small_disk.staged_peak_bytes == pytest.approx(
        max(plan_small_disk.dyson_t2_bytes, 1e6 + m_small)
    )


def test_w26_plan_for_run_gates_persist_w0_on_existing_tensors_file(monkeypatch, tmp_path):
    """screening_host_staging_plan_for_run gates persist_w0 on os.path.exists(tensors_filename)."""
    from common import gpu_utils
    from gw import screening
    from gw.gw_config import ComputeMode

    mesh = _mesh4((2, 2))
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    meta = NS(n_rmu=64, nk_tot=8, nb_sigma=4, nspinor=1)
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(8, dtype=np.int32))
    fake_v = NS(shape=(8, 64, 64))

    monkeypatch.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda: 1.0)

    missing_h5 = tmp_path / "missing_tensors.h5"
    plan_missing = screening.screening_host_staging_plan_for_run(
        ComputeMode.GN_PPM, cfg, meta, mesh,
        V_q=fake_v, sym=sym,
        tensors_filename=str(missing_h5),
        budget_bytes=1.0,
    )
    assert plan_missing.mode == "host_staged"
    assert plan_missing.disk_backed_w0 is False

    present_h5 = tmp_path / "present_tensors.h5"
    with h5py.File(present_h5, "w"):
        pass
    plan_present = screening.screening_host_staging_plan_for_run(
        ComputeMode.GN_PPM, cfg, meta, mesh,
        V_q=fake_v, sym=sym,
        tensors_filename=str(present_h5),
        budget_bytes=1.0,
    )
    assert plan_present.mode == "host_staged"
    assert plan_present.disk_backed_w0 is True
