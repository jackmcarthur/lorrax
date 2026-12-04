"""Wave 5 Worker 4 regression tests: phdf5 read-only coll_metadata & zero-warning
build, _probe_mpi_bootstrap fast path (MPI initialized / PALS_), prechecked_ro_open
for WfnLoader, bit-exact vectorized tangential_store SHA-256 digest, and size-aware
single-stripe static_gauge_head persistence.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import runtime  # noqa: F401 — must precede jax
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

_STACK = (runtime.initialize_communicator_stack()
          if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None)

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    if _STACK is not None:
        return _STACK.mesh
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires at least 4 devices for 2x2 mesh")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _shared_dir(tmp_path: Path, tag: str) -> Path:
    from common.collectives import process_count, rank0_read
    if process_count() <= 1:
        return tmp_path
    return Path(rank0_read(f"w5_4_test_shared_dir/{tag}", stage=f"w5_4_dir.{tag}",
                           read=lambda: str(tmp_path)))


def test_phdf5_ro_vs_rw_coll_metadata_and_read_whole(tmp_path):
    """Read-only opens use coll_metadata=false; writable opens keep coll_metadata=true."""
    repo = Path(__file__).resolve().parents[1]
    ctx_src = (repo / "src" / "ffi" / "cpp" / "phdf5" / "context.cc").read_text()
    assert "ctx->coll_metadata        = (mode_flag != 2);" in ctx_src
    # Host-build unused-variable warning in retire_read_buf is guarded.
    retire_idx = ctx_src.index("void retire_read_buf(PhdfCtx* ctx)")
    retire_body = ctx_src[retire_idx:retire_idx + 500]
    assert "#if LRX_LEG_DEVICE\n    const size_t capacity" in retire_body

    from common.collectives import barrier, gather_to_host, process_count, process_rank
    from file_io.commit_state import set_commit_state
    from file_io.slab_io import SlabIO

    mesh = _mesh_2x2()
    shared = _shared_dir(tmp_path, "collmeta")
    path = str(shared / "ro_rw_collmeta.h5")
    rng = np.random.default_rng(504)
    arr_w = rng.standard_normal((4, 6)) + 1j * rng.standard_normal((4, 6))
    arr_a = rng.standard_normal((4, 8))
    chunked = rng.standard_normal((4, 8)) + 1j * rng.standard_normal((4, 8))
    scalar_val = np.float64(2.718281828459045)

    # Writable mode='w' (coll_metadata=true).
    with SlabIO(path, mode="w", mesh=mesh) as io:
        io.create_dataset("w_data", shape=arr_w.shape, dtype=np.complex128)
        io.write_slab("w_data", arr_w)
        io.write_attr("scalar_v", scalar_val)

    # Writable mode='a' (coll_metadata=true).
    with SlabIO(path, mode="a", mesh=mesh) as io:
        io.create_dataset("a_data", shape=arr_a.shape, dtype=np.float64)
        io.write_slab("a_data", arr_a)

    # Add a chunked dataset on rank 0 while keeping the commit receipt valid.
    if process_rank() == 0:
        with h5py.File(path, "r+") as h5:
            h5.create_dataset("chunked", data=chunked, chunks=(2, 4))
            set_commit_state(h5, True)
    barrier("w5_4_collmeta_chunked")

    # Read-only mode='r' (coll_metadata=false): slab, union, and read_small (contig/scalar/chunked).
    with SlabIO(path, mode="r", mesh=mesh) as io:
        got_w = gather_to_host(io.read_slab("w_data", shape=(4, 6), partition_spec=P("x", "y")))
        got_a = gather_to_host(io.read_slab("a_data", shape=(4, 8), partition_spec=P("x", "y")))
        got_s = io.read_small("scalar_v")
        got_c = io.read_small("chunked")
        got_union = gather_to_host(io.read_slabs(
            "a_data",
            shape=(4, 4),
            offsets=np.array([[0, 0], [0, 4]], dtype=np.int64),
            valid_shapes=np.array([[4, 4], [4, 4]], dtype=np.int64),
            partition_spec=P(("x", "y"), None),
            window_axis=1,
            dtype=np.float64,
        ))
    barrier("w5_4_collmeta_done")
    np.testing.assert_array_equal(got_w, arr_w)
    np.testing.assert_array_equal(got_a, arr_a)
    np.testing.assert_allclose(got_s, scalar_val, rtol=0, atol=0)
    np.testing.assert_array_equal(got_c, chunked)
    np.testing.assert_array_equal(got_union[:, 0, :], arr_a[:, :4])
    np.testing.assert_array_equal(got_union[:, 1, :], arr_a[:, 4:])
    if process_count() > 1:
        from file_io._slab_io_ffi import _mpi_already_initialized
        assert _mpi_already_initialized() is True


def test_probe_mpi_bootstrap_fast_path_no_subprocess(monkeypatch):
    """_probe_mpi_bootstrap avoids spawning a subprocess when MPI is initialized or PALS_ is set."""
    from file_io import _slab_io_ffi as sio

    # Strip all launcher variables to isolate each fast-path condition.
    for key in list(os.environ):
        if key.startswith(("PMI_", "PMIX_", "PALS_")) or key == "HYDI_CONTROL_FD":
            monkeypatch.delenv(key, raising=False)

    # Plain SLURM_JOB_ID / SLURM_STEP_ID alone must NOT count as PMI launcher env.
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    assert sio._mpi_launcher_env() is None

    # PALS_* (Perlmutter/Cray PALS launcher) must be recognized.
    monkeypatch.setenv("PALS_APID", "62599615.1")
    assert sio._mpi_launcher_env() == "PALS_APID"

    # Case 1: PALS_ present, MPI not yet initialized -> fast path, zero subprocess fork.
    with mock.patch.object(sio, "_mpi_already_initialized", return_value=False), \
            mock.patch.object(sio, "_mpi_singleton_probe",
                              side_effect=AssertionError("must not fork subprocess")):
        ok, how = sio._probe_mpi_bootstrap("CUDA")
    assert ok is True
    assert "PALS_APID" in how

    # Case 2: No launcher env at all, but MPI already initialized in process -> zero subprocess fork.
    monkeypatch.delenv("PALS_APID", raising=False)
    assert sio._mpi_launcher_env() is None
    with mock.patch.object(sio, "_mpi_already_initialized", return_value=True), \
            mock.patch.object(sio, "_mpi_singleton_probe",
                              side_effect=AssertionError("must not fork subprocess")):
        ok, how = sio._probe_mpi_bootstrap("CUDA")
    assert ok is True
    assert "already initialized" in how


def test_prechecked_ro_open_skips_redundant_h5py_preflight(tmp_path):
    """prechecked_ro_open skips the redundant rank-0 h5py reopen only on mode='r'."""
    from common.collectives import barrier, process_count, process_rank
    from file_io import _slab_io_ffi as sio
    from file_io.commit_state import set_commit_state
    from file_io.slab_io import SlabIO

    mesh = _mesh_2x2()
    shared = _shared_dir(tmp_path, "precheck")
    good_path = str(shared / "committed.h5")
    bad_path = str(shared / "uncommitted.h5")
    if process_rank() == 0:
        with h5py.File(good_path, "w") as f:
            f.create_dataset("x", data=np.arange(8, dtype=np.float64))
            set_commit_state(f, True)
        with h5py.File(bad_path, "w") as f:
            f.create_dataset("x", data=np.arange(8, dtype=np.float64))
            set_commit_state(f, False)
    barrier("w5_4_precheck_ready")

    # Normal mode='r' MUST still refuse an uncommitted file.
    with pytest.raises((ValueError, RuntimeError), match="not globally committed|SlabIO.open"):
        with SlabIO(bad_path, mode="r", mesh=mesh):
            pass

    if process_count() > 1:
        # Count serial open_h5_settled calls during _FfiBackend.__init__ on mode='r'.
        orig_open = sio.open_h5_settled
        calls = [0]

        def _counting_open(*args, **kwargs):
            calls[0] += 1
            return orig_open(*args, **kwargs)

        with mock.patch.object(sio, "open_h5_settled", side_effect=_counting_open):
            with SlabIO(good_path, mode="r", mesh=mesh) as io:
                assert io.read_small("x").shape == (8,)
        plain_calls = calls[0]

        calls[0] = 0
        with mock.patch.object(sio, "open_h5_settled", side_effect=_counting_open):
            with sio.prechecked_ro_open(good_path):
                with SlabIO(good_path, mode="r", mesh=mesh) as io:
                    assert io.read_small("x").shape == (8,)
        prechecked_calls = calls[0]

        if process_rank() == 0:
            assert plain_calls == 1
            assert prechecked_calls == 0

        # mode='a' must STILL run the preflight even inside prechecked_ro_open.
        with pytest.raises((ValueError, RuntimeError), match="not globally committed|SlabIO.open"):
            with sio.prechecked_ro_open(bad_path):
                with SlabIO(bad_path, mode="a", mesh=mesh):
                    pass

    # WfnLoader.__init__ itself refuses an uncommitted HDF5 file.
    from wfn_loader import WfnLoader
    with pytest.raises(ValueError, match="not globally committed"):
        WfnLoader(bad_path, backend="eager")
    barrier("w5_4_precheck_done")


def _legacy_tangential_digest(header, factor_full, poles_full):
    """Exact bit-for-bit reference of the legacy triple-nested Python SHA-256 loop."""
    from file_io.tangential_store import _json
    identity = {k: v for k, v in header.items()
                if k not in ("digest", "finalized", "batches", "direct_extent")}
    digest = hashlib.sha256(_json(identity).encode())
    n_q = header["n_q_irr"]
    nmu = header["n_mu_logical"]
    components = header.get("factor_components", 1)
    for q in range(n_q):
        row_hashes = np.zeros((nmu * components, 32), np.uint8)
        for i in range(nmu):
            for c in range(components):
                h = hashlib.sha256()
                h.update(np.asarray(factor_full[q, i, c, :], dtype="<c16").tobytes())
                row_hashes[i * components + c] = np.frombuffer(h.digest(), np.uint8)
        digest.update(row_hashes.tobytes())
        digest.update(np.asarray(poles_full[q:q + 1], dtype="<f8").tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("components", [1, 3])
def test_tangential_store_vectorized_digest_bit_exact(tmp_path, components):
    """Vectorized 1D memoryview SHA-256 digest matches legacy triple-nested loop bit-for-bit."""
    from common.collectives import barrier, process_rank
    from file_io.commit_state import set_commit_state
    from file_io.tangential_store import _model_digest

    mesh = _mesh_2x2()
    shared = _shared_dir(tmp_path, f"tdigest_c{components}")
    path = shared / f"model_c{components}.h5"
    # Non-multiple n_q (5 > P=4 -> overlapping q batch with q_new > 0),
    # non-multiple nmu (7 -> padding rows), odd Kmax (7 -> overlapping col panel c_new > 0),
    # ragged active K counts (some < width, some == Kmax).
    n_q, nmu, kmax = 5, 7, 7
    active_k = [2, 5, 7, 1, 4]
    rng = np.random.default_rng(100 + components)
    factor = rng.standard_normal((n_q, nmu, components, kmax)) + 1j * rng.standard_normal(
        (n_q, nmu, components, kmax))
    poles = np.zeros((n_q, kmax), dtype=np.float64)
    for q, k_cnt in enumerate(active_k):
        factor[q, :, :, k_cnt:] = 0.0
        poles[q, :k_cnt] = np.sort(rng.uniform(0.5, 5.0, size=k_cnt))

    if process_rank() == 0:
        with h5py.File(path, "w") as f:
            f.create_dataset("factor", data=factor)
            f.create_dataset("poles2_ry2", data=poles)
            f.create_dataset("K", data=np.asarray(active_k, dtype=np.int64))
            set_commit_state(f, True)
    barrier(f"w5_4_tdigest_ready_c{components}")

    header = {
        "n_q_irr": n_q,
        "n_mu_logical": nmu,
        "nspinor": 4 if components == 3 else 2,
        "qirr": {"irr_idx_q": np.zeros(n_q, dtype=np.int32)},
        "Kmax": kmax,
        "K": active_k,
        "factor_components": components,
        "identity": {"test": f"w5_4_c{components}"},
    }
    from gw.tangential_recipe import CapacityLedger
    meta = SimpleNamespace(
        nk_tot=n_q,
        n_rmu=nmu,
        nspinor=header["nspinor"],
        mu_basis=SimpleNamespace(n_logical=nmu, mesh_xy=mesh),
    )
    cap = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 32)
    cap.live_stages = ()
    got = _model_digest(path, header, mesh, capacity=cap)
    expected = _legacy_tangential_digest(header, factor, poles)
    assert got == expected

    # Inactive-column nonzero contamination must still be refused.
    bad_path = shared / f"model_bad_c{components}.h5"
    if process_rank() == 0:
        bad_factor = factor.copy()
        bad_factor[0, 0, 0, active_k[0]] = 1e-6  # inactive column nonzero
        with h5py.File(bad_path, "w") as f:
            f.create_dataset("factor", data=bad_factor)
            f.create_dataset("poles2_ry2", data=poles)
            f.create_dataset("K", data=np.asarray(active_k, dtype=np.int64))
            set_commit_state(f, True)
    barrier(f"w5_4_tdigest_bad_c{components}")
    with pytest.raises(ValueError):
        _model_digest(bad_path, header, mesh, capacity=cap)
    barrier(f"w5_4_tdigest_done_c{components}")


def test_static_gauge_head_size_aware_single_stripe_and_roundtrip(tmp_path):
    """write_static_gauge_hall_artifact uses size-aware 1-stripe rank0 write (no collective SlabIO(mode='w'))."""
    from common.collectives import barrier, process_rank, replicate_to_mesh
    from file_io import commit_state as cs
    from file_io import static_gauge_head as sgh
    from gw.qsgw_head import (
        _STATIC_GAUGE_HALL_PRODUCER_ID,
        _STATIC_GAUGE_HALL_TOKEN,
        StaticGaugeHallTransaction,
    )

    mesh = _mesh_2x2()
    shared = _shared_dir(tmp_path, "static_gauge")
    out_path = shared / "static_gauge_hall.h5"

    wfn_sha = "a" * 64
    op_sha = "sha256:" + "b" * 64
    sigma_h_host = np.array([0.125, -0.5, 1.75], dtype=np.float64)
    stamps = sgh.hall_operator_stamps(
        skip_vnl=False, vnl_mode="analytic", kinetic_balance_lift="raw")
    tx = StaticGaugeHallTransaction(
        sigma_H=replicate_to_mesh(sigma_h_host, mesh),
        hamiltonian_config_operator_fingerprint=op_sha,
        wfn_fingerprint=wfn_sha,
        band_start=0,
        band_stop=16,
        nk_tot=64,
        producer_id=_STATIC_GAUGE_HALL_PRODUCER_ID,
        _producer_token=_STATIC_GAUGE_HALL_TOKEN,
    )

    recorded_prestripe = []
    orig_prestripe = cs.prestripe_new_file

    def _spy_prestripe(p, **kw):
        recorded_prestripe.append((str(p), kw))
        return orig_prestripe(p, **kw)

    orig_slabio = sgh.SlabIO

    def _forbid_write_slabio(path, *, mode, mesh=None):
        assert mode == "r", f"StaticGaugeHall writer must not open collective SlabIO(mode={mode!r})"
        return orig_slabio(path, mode=mode, mesh=mesh)

    with mock.patch.object(cs, "prestripe_new_file", side_effect=_spy_prestripe), \
            mock.patch.object(sgh, "SlabIO", side_effect=_forbid_write_slabio):
        sgh.write_static_gauge_hall_artifact(
            out_path, tx, mesh_xy=mesh, operator_stamps=stamps)

    if process_rank() == 0:
        assert len(recorded_prestripe) == 1
        _, kw = recorded_prestripe[0]
        assert kw.get("expected_bytes") == 4096
        assert cs.size_aware_stripe_policy(64, kw["expected_bytes"]) == (1, cs._STRIPE_UNIT_MIN)
        assert cs.read_commit_state(out_path) == 1

    # Immutability: second write to the same final path refuses.
    with pytest.raises(FileExistsError):
        sgh.write_static_gauge_hall_artifact(
            out_path, tx, mesh_xy=mesh, operator_stamps=stamps)

    # Round-trip through load_static_gauge_hall_artifact (collective SlabIO(mode='r')).
    fake_wfn = SimpleNamespace(nbands=32)
    with mock.patch.object(sgh, "wfn_fingerprint", return_value=wfn_sha):
        loaded = sgh.load_static_gauge_hall_artifact(
            out_path,
            mesh_xy=mesh,
            wfn=fake_wfn,
            expected_band_start=0,
            expected_band_stop=16,
            expected_nk_tot=64,
            expected_operator=stamps,
        )
    np.testing.assert_array_equal(np.asarray(jax.device_get(loaded.sigma_H)), sigma_h_host)
    assert loaded.wfn_fingerprint == wfn_sha
    assert loaded.hamiltonian_config_operator_fingerprint == op_sha
    assert loaded.band_stop == 16 and loaded.nk_tot == 64
    barrier("w5_4_static_gauge_done")
