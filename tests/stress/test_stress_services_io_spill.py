"""CPU stress & regression suite for ``SlabIO``, ``QHostSpill``, ``QDiskSpill``, ``DiskPoleStore``, and ``CollectiveIOGuard``."""
from __future__ import annotations

import errno
import gc
import os
import time

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives
from tests.stress._telemetry import host_rss_mib, open_fd_count

pytestmark = pytest.mark.stress_cpu


def test_stress_slabio_ffi_suspend_resume_multi_cycle(
    cpu_mesh_2x2, tmp_path, monkeypatch, stress_ledger
):
    """Multi-cycle mocked _FfiBackend AND real _SerialBackend HDF5 lifecycle, require_finite, and zero fd leaks."""
    # Bind real _publish_metadata in _slab_io_serial BEFORE patching sffi._publish_metadata.
    import file_io._slab_io_serial as _slab_io_serial
    assert hasattr(_slab_io_serial, "_SerialBackend")
    import file_io._slab_io_ffi as sffi
    import file_io.hdf5_owner as h5_owner
    import file_io.slab_io as slab_io_mod
    import ffi.common.ffi_loader as ffi_loader
    import ffi.io as ffi_io
    from file_io.commit_state import COMMIT_STATE

    t0 = time.perf_counter()
    gc.collect()
    fd_before = open_fd_count()
    rss_before, _ = host_rss_mib()

    # ------------------------------------------------------------------
    # Part A: Multi-cycle mocked _FfiBackend (5x suspend/resume, mode='a' inode guard)
    # ------------------------------------------------------------------
    ffi_target = tmp_path / "mocked_ffi_model.h5"
    with h5py.File(str(ffi_target), "w"):
        pass
    ino_before = os.stat(ffi_target).st_ino

    ensure_calls: list[tuple[str, tuple[int, ...], str]] = []
    replace_calls: list[tuple[str, str]] = []
    dispatched: list[tuple[str, int]] = []

    class _DummyTok:
        def block_until_ready(self):
            return self

    with monkeypatch.context() as mp:
        mp.setattr(slab_io_mod, "mesh_is_emulated", lambda _m: False)
        mp.setattr(sffi, "assert_available", lambda *_a, **_kw: None)
        mp.setattr(ffi_loader, "has_phdf5_timing", lambda: False)
        mp.setattr(
            ffi_loader,
            "phdf5_ensure_dataset",
            lambda _fh, name, shape, dtype: (
                ensure_calls.append((str(name), tuple(int(x) for x in shape), str(dtype))) or 777
            ),
        )
        mp.setattr(
            sffi,
            "_replace_inode_for_write",
            lambda path, *, expected_bytes=None, mode="w": replace_calls.append((str(path), str(mode))),
        )
        mp.setattr(sffi, "_assert_shared_directory", lambda _p: None)
        mp.setattr(sffi, "_assert_mpi_world", lambda _m: None)
        mp.setattr(sffi, "_resolve_striping", lambda: (0, 0))
        mp.setattr(sffi, "_publish_metadata", lambda *_a, **_kw: None)
        mp.setattr(slab_io_mod, "_publish_metadata", lambda *_a, **_kw: None)
        mp.setattr(ffi_io, "assert_writable_open_available", lambda _p: None)
        mp.setattr(ffi_io, "open_file", lambda _p, *, mesh=None, mode="r": 12345)
        mp.setattr(ffi_io, "close_file", lambda _fh, timing=False: None)
        mp.setattr(h5_owner, "note_open", lambda *_a, **_kw: 99)
        mp.setattr(h5_owner, "note_close", lambda *_a, **_kw: None)
        mp.setattr(sffi._LANE, "quiesce", lambda _s: None)
        mp.setattr(sffi, "_get_write_sm", lambda *_a, **_kw: object())
        mp.setattr(
            sffi,
            "_compiled_write",
            lambda _sm, _arr: (lambda _a: dispatched.append(("write", 1)) or _DummyTok()),
        )
        mp.setattr(sffi, "_posted", lambda _plat, _addr, _kind, _ctrl, fn: fn())
        mp.setattr(sffi, "_local_address", lambda _arr: 0)
        mp.setattr(sffi._LANE, "submit", lambda _s, fn, *_a, **_kw: fn())
        mp.setattr(sffi, "_write_route", lambda *_a, **_kw: None)
        mp.setattr(slab_io_mod, "_barrier", lambda *_a, **_kw: None)
        mp.setattr(slab_io_mod, "_agree_io_error", lambda *_a, **_kw: None)

        io_a = slab_io_mod.SlabIO(str(ffi_target), mode="a", mesh=cpu_mesh_2x2)
        try:
            assert replace_calls == [], f"mode='a' must NEVER call _replace_inode_for_write: {replace_calls}"
            ensure_calls.clear()
            dispatched.clear()

            io_a.create_dataset("poles2_ry2", shape=(10, 16), dtype=np.float64)
            assert ensure_calls == [("poles2_ry2", (10, 16), "float64")]
            ensure_calls.clear()

            # 5 suspend/resume cycles interleaving partial writes WITHOUT global_shape.
            for cycle in range(5):
                slab = np.full((2, 16), float(cycle + 1), dtype=np.float64)
                io_a.write_slab("poles2_ry2", slab, offset=(2 * cycle, 0))
                assert io_a._backend._known_shape("poles2_ry2") == (10, 16)
                assert "poles2_ry2" in io_a._backend._deferred_slab_names
                assert io_a._backend._deferred_slab_bytes == (cycle + 1) * 2 * 16 * 8

                io_a._suspend_backend_for_contig()
                assert not io_a._backend_open
                io_a._resume_backend_from_contig()
                assert io_a._backend_open
                # Resume must preserve geometry, deferred writes, and NEVER unlink inode.
                assert replace_calls == []
                assert io_a._backend._known_shape("poles2_ry2") == (10, 16)
                assert "poles2_ry2" in io_a._backend._deferred_slab_names
                assert io_a._backend._deferred_slab_bytes == (cycle + 1) * 2 * 16 * 8

            poles_ensures = [c for c in ensure_calls if c[0] != COMMIT_STATE]
            assert poles_ensures == [], f"Partial writes after resume re-ensured dataset: {poles_ensures}"
            ensure_calls.clear()
            dispatched.clear()
            io_a._backend._flush_deferred_for("poles2_ry2")
            assert ensure_calls == [("poles2_ry2", (10, 16), "float64")]
            assert len(dispatched) == 5
            assert "poles2_ry2" in io_a._backend._phdf5_written_names
            assert os.stat(ffi_target).st_ino == ino_before
        finally:
            io_a.close()

    # ------------------------------------------------------------------
    # Part B: Real _SerialBackend HDF5 lifecycle (w -> a -> 5x suspend/resume -> flush -> r)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261218)
    real_path = tmp_path / "serial_lifecycle.h5"
    sh_3d = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))

    n_cycles = 5
    factor_ref = (
        rng.standard_normal((n_cycles, 8, 8)) + 1j * rng.standard_normal((n_cycles, 8, 8))
    ).astype(np.complex128)
    poles_ref = rng.uniform(0.1, 10.0, size=(2 * n_cycles, 12)).astype(np.float64)

    # Initial mode='w' creation and commit.
    with slab_io_mod.SlabIO(str(real_path), mode="w", mesh=cpu_mesh_2x2) as io_w:
        io_w.create_dataset("factor", shape=factor_ref.shape, dtype=np.complex128, early_alloc=True)
        io_w.create_dataset("poles2_ry2", shape=poles_ref.shape, dtype=np.float64)
        io_w.write_attr("cycle_count", np.int32(n_cycles))
    ino_real = os.stat(real_path).st_ino

    # Mode='a' with 5 cycles alternating partial regular writes (no global_shape) and async_contig writes.
    with slab_io_mod.SlabIO(str(real_path), mode="a", mesh=cpu_mesh_2x2) as io_app:
        io_app.create_dataset("factor", shape=factor_ref.shape, dtype=np.complex128, early_alloc=True)
        io_app.create_dataset("poles2_ry2", shape=poles_ref.shape, dtype=np.float64)
        for cycle in range(n_cycles):
            # Partial write WITHOUT global_shape via HDF5 backend.
            io_app.write_slab(
                "poles2_ry2",
                poles_ref[2 * cycle : 2 * (cycle + 1)],
                offset=(2 * cycle, 0),
                require_finite=True,
            )
            # Transition to async_contig POSIX write (triggers suspend -> contig write).
            arr_c = collectives.device_put_process_local(factor_ref[cycle : cycle + 1], sh_3d)
            io_app.write_slab(
                "factor",
                arr_c,
                offset=(cycle, 0, 0),
                async_contig=True,
                overlap=True,
                delete=True,
                require_finite=True,
            )
            assert arr_c.is_deleted()
            # Resume backend explicitly between cycles (as _finalize_model does before next regular slab).
            io_app._ensure_backend_open(op=f"stress_cycle_{cycle}")
    assert os.stat(real_path).st_ino == ino_real

    # Byte-exact readback via mode='r' + COMMIT_STATE == 1.
    with h5py.File(str(real_path), "r") as hf:
        assert int(hf[COMMIT_STATE][0]) == 1
        np.testing.assert_array_equal(hf["poles2_ry2"][:], poles_ref)
        np.testing.assert_array_equal(hf["factor"][:], factor_ref)

    with slab_io_mod.SlabIO(str(real_path), mode="r", mesh=cpu_mesh_2x2) as io_r:
        got_factor = collectives.gather_to_host(
            io_r.read_slab("factor", shape=factor_ref.shape, dtype=np.complex128, partition_spec=P(None, "x", "y"))
        )
        got_poles = io_r.read_small("poles2_ry2")
        np.testing.assert_array_equal(got_factor, factor_ref)
        np.testing.assert_array_equal(got_poles, poles_ref)

    # ------------------------------------------------------------------
    # Part C: require_finite=True NaN & Inf refusal leaves COMMIT_STATE == 0
    # ------------------------------------------------------------------
    for bad_label, bad_val in (("nan", np.nan), ("inf", np.inf)):
        bad_path = tmp_path / f"bad_{bad_label}.h5"
        bad_arr = factor_ref[:1].copy()
        bad_arr[0, 1, 2] = complex(bad_val, 0.0)
        with pytest.raises(ValueError, match="slab_io_write_finite"):
            with slab_io_mod.SlabIO(str(bad_path), mode="w", mesh=cpu_mesh_2x2) as io_bad:
                io_bad.create_dataset("factor", shape=(2, 8, 8), dtype=np.complex128)
                io_bad.write_slab(
                    "factor",
                    collectives.device_put_process_local(factor_ref[:1], sh_3d),
                    offset=(0, 0, 0),
                    require_finite=True,
                )
                io_bad.write_slab(
                    "factor",
                    collectives.device_put_process_local(bad_arr, sh_3d),
                    offset=(1, 0, 0),
                    require_finite=True,
                )
        with h5py.File(str(bad_path), "r") as hf_bad:
            assert int(hf_bad[COMMIT_STATE][0]) == 0
        with pytest.raises((ValueError, RuntimeError), match="not globally committed|SlabIO.open"):
            with slab_io_mod.SlabIO(str(bad_path), mode="r", mesh=cpu_mesh_2x2):
                pass

    gc.collect()
    fd_after = open_fd_count()
    rss_after, _ = host_rss_mib()
    wall_s = time.perf_counter() - t0
    stress_ledger.record(
        "cpu_slabio_suspend_resume",
        warm_ms=wall_s * 1000.0,
        compiles=0,
        rss_leak_mib=max(0.0, rss_after - rss_before),
        extra={"fd_delta": fd_after - fd_before, "wall_s": round(wall_s, 3)},
    )
    assert fd_after <= fd_before, f"Open FD leak detected: before={fd_before} after={fd_after}"
    assert wall_s < 15.0, f"SlabIO stress took {wall_s:.2f}s >= 15.0s"


def test_stress_qspill_disk_poles_parity_and_fault_injection(
    cpu_mesh_2x2, tmp_path, monkeypatch, stress_ledger
):
    """Stress QHostSpill, QDiskSpill, DiskPoleStore, and CollectiveIOGuard on prime nq=7, n_mu=20 (19)."""
    from file_io._rank_local_scratch import CollectiveIOGuard
    from file_io.slab_io import QDiskSpill
    from gw.mpa import poles as poles_mod
    from gw.mpa.poles import DiskPoleStore, make_disk_pole_scratch_path

    t0 = time.perf_counter()
    gc.collect()
    fd_before = open_fd_count()

    rng = np.random.default_rng(20261219)
    nq = 7  # prime q count
    n_log, n_pad = 19, 20  # logical 19 padded to 20 (divisible by 2x2)
    sh3 = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))

    # Construct padded complex128 tensor with exact zeros in padded row/col 19.
    c_np = np.zeros((nq, n_pad, n_pad), dtype=np.complex128)
    c_np[:, :n_log, :n_log] = (
        rng.standard_normal((nq, n_log, n_log)) + 1j * rng.standard_normal((nq, n_log, n_log))
    )
    c_reuse = np.zeros((nq, n_pad, n_pad), dtype=np.complex128)
    c_reuse[:, :n_log, :n_log] = (
        rng.standard_normal((nq, n_log, n_log)) + 1j * rng.standard_normal((nq, n_log, n_log))
    )

    # Warm up one tiny spill/pole cycle before measuring steady-state live-array & RSS deltas
    # so one-time cached constant shardings are excluded from leak accounting.
    def _run_parity_and_poles_cycle(cycle_tag: str) -> None:
        c_dev = collectives.device_put_process_local(c_np, sh3)
        h_spill = collectives.spill_to_q_host(c_dev, delete=False)
        assert isinstance(h_spill, collectives.QHostSpill)

        scratch_sub = tmp_path / f"qspill_{cycle_tag}"
        scratch_sub.mkdir()
        with collectives.allocate_q_disk_spill(
            (nq, n_pad, n_pad),
            np.complex128,
            sh3,
            scratch_dir=str(scratch_sub),
            tag=f"stress_{cycle_tag}",
            max_stage_bytes=1024,
            unlink_on_open=True,
        ) as d_spill:
            assert isinstance(d_spill, QDiskSpill)
            with collectives.AsyncQHostWriter() as wr:
                for q in range(nq):
                    sl = collectives.device_put_process_local(c_np[q : q + 1], sh3)
                    wr.submit(d_spill, q, sl, delete=True)

            d_spill.prefetch(0)
            for q in range(nq):
                if q + 1 < nq:
                    d_spill.prefetch(q + 1)
                q_h_arr = collectives.slice_host_spill(h_spill, q, q + 1)
                q_d_arr = collectives.slice_host_spill(d_spill, q, q + 1)
                q_host = np.asarray(collectives.gather_to_host(q_h_arr))
                q_disk = np.asarray(collectives.gather_to_host(q_d_arr))
                q_dev = np.asarray(collectives.gather_to_host(c_dev[q : q + 1]))
                q_h_arr.delete()
                q_d_arr.delete()
                np.testing.assert_array_equal(q_dev, q_host)
                np.testing.assert_array_equal(q_host, q_disk)
                assert np.all(q_disk[:, n_log:, :] == 0.0) and np.all(q_disk[:, :, n_log:] == 0.0)

            restored_stream = collectives.restore_q_host_spill_streaming(d_spill, consume=False)
            np.testing.assert_array_equal(collectives.gather_to_host(restored_stream), c_np)
            restored_stream.delete()

            # In-place reset_for_reuse cycle.
            d_spill.reset_for_reuse((nq, n_pad, n_pad), np.complex128, sh3)
            for q in range(nq):
                sl2 = collectives.device_put_process_local(c_reuse[q : q + 1], sh3)
                collectives.write_q_host_slice(d_spill, q, sl2, delete=True)
            restored2 = collectives.restore_q_host_spill(d_spill, consume=False)
            np.testing.assert_array_equal(collectives.gather_to_host(restored2), c_reuse)
            restored2.delete()

        collectives.release_host_spill(h_spill)
        c_dev.delete()
        assert list(scratch_sub.iterdir()) == [], f"Leftover QDiskSpill scratch files: {list(scratch_sub.iterdir())}"

    _run_parity_and_poles_cycle("warm")
    gc.collect()
    rss_before, _ = host_rss_mib()
    live_bytes_before = sum(int(a.nbytes) for a in jax.live_arrays())
    _run_parity_and_poles_cycle("steady")

    # ------------------------------------------------------------------
    # 2. DiskPoleStore bit-exact multi-strip parity across nq=7, n_mu=20 (logical 19)
    # ------------------------------------------------------------------
    pole_dir = tmp_path / "pole_scratch"
    pole_dir.mkdir()
    om_np = np.zeros((nq, n_pad, n_pad), dtype=np.float64)
    om_np[:, :n_log, :n_log] = rng.uniform(0.2, 8.0, size=(nq, n_log, n_log))
    b_np = np.zeros((nq, n_pad, n_pad), dtype=np.complex128)
    b_np[:, :n_log, :n_log] = (
        rng.standard_normal((nq, n_log, n_log)) + 1j * rng.standard_normal((nq, n_log, n_log))
    )
    valid_np = np.zeros((nq, n_pad, n_pad), dtype=bool)
    valid_np[:, :n_log, :n_log] = rng.random((nq, n_log, n_log)) > 0.15

    pole_path = make_disk_pole_scratch_path(str(pole_dir), tag="stress_poles")
    store = DiskPoleStore(
        pole_path,
        n_p=1,
        n_q=nq,
        n_mu_pad=n_pad,
        mesh_xy=cpu_mesh_2x2,
        omega_dtype=np.float64,
        ordered=False,
        has_valid=True,
        owned=True,
        write_strip_cap_bytes=4096,
        read_strip_cap_bytes=4096,
    )
    store.open_write()
    try:
        for q in range(nq):
            store.write_1q(
                q,
                collectives.device_put_process_local(om_np[q : q + 1], sh3),
                collectives.device_put_process_local(b_np[q : q + 1], sh3),
                collectives.device_put_process_local(valid_np[q : q + 1], sh3),
                delete=True,
                overlap=True,
            )
        store.finish_writes()

        q_all = tuple(range(nq))
        got_om = store.read_subtile_field(None, "Omega", 0, store.ml, 0, store.nl, p_lo=0, p_hi=1, q_indices=q_all)
        got_b = store.read_subtile_field(None, "B", 0, store.ml, 0, store.nl, p_lo=0, p_hi=1, q_indices=q_all)
        np.testing.assert_array_equal(collectives.gather_to_host(got_om), om_np[None, ...])
        np.testing.assert_array_equal(collectives.gather_to_host(got_b), b_np[None, ...])
        got_om.delete()
        got_b.delete()

        # ------------------------------------------------------------------
        # 3. Fault injection: OSError(EIO) on DiskPoleStore 2nd strip read (single agree, no hang)
        # ------------------------------------------------------------------
        with monkeypatch.context() as mp:
            events: list[str] = []
            orig_agree = collectives.agree_io_error
            orig_read_box = store._read_dev_box
            orig_insert_builder = poles_mod._insert_4d_strip_program
            box_calls = 0

            def _spy_agree(err, *, path="", stage=""):
                events.append(f"{type(err).__name__ if err is not None else 'None'}:{stage}")
                return orig_agree(err, path=path, stage=stage)

            def _spy_insert(m):
                fn = orig_insert_builder(m)

                def _wrap(*args, **kwargs):
                    events.append("insert")
                    return fn(*args, **kwargs)

                return _wrap

            def _boom_eio(*args, **kwargs):
                nonlocal box_calls
                box_calls += 1
                if box_calls > len(store._local_devs):
                    raise OSError(errno.EIO, "injected stress EIO")
                return orig_read_box(*args, **kwargs)

            mp.setattr(collectives, "agree_io_error", _spy_agree)
            mp.setattr(poles_mod, "_insert_4d_strip_program", _spy_insert)
            mp.setattr(store, "_read_dev_box", _boom_eio)

            with pytest.raises(RuntimeError, match="injected stress EIO"):
                store.read_subtile_field(None, "B", 0, store.ml, 0, store.nl, p_lo=0, p_hi=1, q_indices=q_all)
            agree_events = [e for e in events if e != "insert"]
            assert len(agree_events) == 1, f"Expected single hoisted agree_io_error, got: {events}"
            assert agree_events[0].startswith("OSError:disk_poles.read_subtile.B")
            assert events[-1] == agree_events[0], f"Post-agree insert detected: {events}"

        # Already-agreed strip error must not double-raise on release().
        store.release(unlink=True)
    finally:
        store.release(unlink=True, suppress_error=True)

    assert list(pole_dir.iterdir()) == [], f"Leftover DiskPoleStore scratch files: {list(pole_dir.iterdir())}"

    # ------------------------------------------------------------------
    # 4. Fault injection: OSError(ENOSPC) on QDiskSpill async write + CollectiveIOGuard single agree
    # ------------------------------------------------------------------
    enospc_dir = tmp_path / "enospc_scratch"
    enospc_dir.mkdir()
    with monkeypatch.context() as mp:
        agreed_stages: list[tuple[str, str]] = []
        orig_agree = collectives.agree_io_error

        def _spy_enospc_agree(err, *, path="", stage=""):
            agreed_stages.append((type(err).__name__ if err is not None else "None", str(stage)))
            return orig_agree(err, path=path, stage=stage)

        mp.setattr(collectives, "agree_io_error", _spy_enospc_agree)

        with pytest.raises(RuntimeError, match="No space left on device|injected ENOSPC"):
            with collectives.allocate_q_disk_spill(
                (nq, n_pad, n_pad),
                np.complex128,
                sh3,
                scratch_dir=str(enospc_dir),
                tag="stress_enospc",
                max_stage_bytes=1024,
                unlink_on_open=False,
            ) as d_err:
                mp.setattr(
                    d_err._scratch,
                    "_pwrite_direct_aware",
                    lambda *_a, **_kw: (_ for _ in ()).throw(
                        OSError(errno.ENOSPC, "injected ENOSPC: No space left on device")
                    ),
                )
                sl0 = collectives.device_put_process_local(c_np[:1], sh3)
                collectives.write_q_host_slice(d_err, 0, sl0, delete=True)
                d_err.flush(agree=True)

        err_agrees = [st for typ, st in agreed_stages if typ == "OSError"]
        assert len(err_agrees) == 1, f"Expected single agree_io_error on ENOSPC, got {agreed_stages}"
    assert list(enospc_dir.iterdir()) == [], f"Leftover scratch after ENOSPC: {list(enospc_dir.iterdir())}"

    # CollectiveIOGuard explicit close() inside `with` must call agree_io_error ONCE (no double-agree hang).
    with monkeypatch.context() as mp:
        guard_agrees: list[str] = []

        def _spy_guard(err, *, path="", stage=""):
            guard_agrees.append(f"{type(err).__name__ if err is not None else 'None'}:{stage}")
            if err is not None:
                raise RuntimeError(f"agreed:{err}")

        mp.setattr(collectives, "agree_io_error", _spy_guard)

        class _StressGuard(CollectiveIOGuard):
            def __init__(self):
                self._init_io_guard(io_path="stress_guard", io_stage_prefix="stress_guard", collective_close=True)

            def _release_io_resources(self):
                return None

        with pytest.raises(RuntimeError, match="agreed:.*ENOSPC"):
            with _StressGuard() as g:
                g.record_io_error(OSError(errno.ENOSPC, "ENOSPC"))
                g.close()
        assert guard_agrees == ["OSError:stress_guard.close"]

    gc.collect()
    fd_after = open_fd_count()
    rss_after, _ = host_rss_mib()
    live_bytes_after = sum(int(a.nbytes) for a in jax.live_arrays())
    live_bytes_delta = max(0, live_bytes_after - live_bytes_before)
    rss_leak = max(0.0, rss_after - rss_before)
    wall_s = time.perf_counter() - t0
    stress_ledger.record(
        "cpu_qspill_disk_poles_faults",
        warm_ms=wall_s * 1000.0,
        compiles=0,
        rss_leak_mib=rss_leak,
        extra={
            "fd_delta": fd_after - fd_before,
            "live_bytes_delta": live_bytes_delta,
            "wall_s": round(wall_s, 3),
        },
    )
    assert fd_after <= fd_before, f"Open FD leak detected: before={fd_before} after={fd_after}"
    assert rss_leak <= 64.0, f"Host RSS leak {rss_leak:.2f} MiB > 64.0 MiB"
    assert live_bytes_delta <= 4096, f"Live JAX buffer bytes leaked: delta={live_bytes_delta} B"
    assert wall_s < 20.0, f"QSpill/DiskPoleStore stress took {wall_s:.2f}s >= 20.0s"


def test_stress_w36_slabio_sorted_deferred_flush_snapshot_and_contig_guards(
    cpu_mesh_2x2, tmp_path, stress_ledger
):
    """Wave 36 C1 SlabIO invariants: deterministic sorted deferred flush, snapshot metadata, non-overwrite & 3D offset guards."""
    import h5py
    from file_io import _slab_io_contig as contig
    from file_io.slab_io import SlabIO

    t0 = time.perf_counter()
    rng = np.random.default_rng(3601)

    # 1. Deterministic sorted multi-dataset deferred flush + _BackendStateSnapshot metadata preservation.
    p_flush = tmp_path / "w36_sorted_flush.h5"
    a_ref = rng.standard_normal((4, 8)).astype(np.float64)
    b_ref = rng.standard_normal((4, 8)).astype(np.float64)
    f_ref = (rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8))).astype(np.complex128)
    flush_order: list[str] = []

    with SlabIO(
        str(p_flush),
        mode="w",
        mesh=cpu_mesh_2x2,
        expected_bytes=123456,
    ) as io:
        io.create_dataset("ds_b", shape=b_ref.shape, dtype=np.float64)
        io.create_dataset("ds_a", shape=a_ref.shape, dtype=np.float64)
        io.create_dataset("factor", shape=f_ref.shape, dtype=np.complex128, early_alloc=True)
        io.write_slab("ds_b", b_ref, offset=(0, 0))
        io.write_slab("ds_a", a_ref, offset=(0, 0))

        # Inject deferred slab markers + stripe metadata + spy flush hook to assert strict sorted flush order.
        io._backend._expected_bytes = 123456
        io._backend._stripe_layout = (4, 1 << 20)
        io._backend._deferred_slab_names = {"ds_b", "ds_a"}
        io._backend._flush_deferred_for = lambda nm: (
            flush_order.append(nm),
            io._backend._deferred_slab_names.discard(nm),
        )
        io._suspend_backend_for_contig(flush_names=("ds_b", "ds_a"))
        assert flush_order == ["ds_a", "ds_b"], f"Expected sorted flush order, got {flush_order}"

        # Snapshot preserves expected_bytes, stripe_layout & written names onto an _FfiBackend-like target.
        assert io._backend_snapshot.expected_bytes == 123456
        assert io._backend_snapshot.stripe_layout == (4, 1 << 20)
        io._contig_written_names.add("factor")
        from types import SimpleNamespace
        ffi_like = SimpleNamespace(
            _expected_bytes=None,
            _stripe_layout=None,
            _phdf5_written_names=set(),
            _deferred_attrs=[],
            _deferred_ds_attrs=[],
            _deferred_slab_writes=[],
            _deferred_slab_names=set(),
            _deferred_slab_bytes=0,
        )
        io._backend_snapshot.restore(ffi_like, extra_written_names=io._contig_written_names)
        assert ffi_like._expected_bytes == 123456
        assert ffi_like._stripe_layout == (4, 1 << 20)
        assert "factor" in ffi_like._phdf5_written_names
        io._ensure_backend_open(op="resume_check")

    with h5py.File(p_flush, "r") as hf:
        np.testing.assert_array_equal(hf["ds_a"][...], a_ref)
        np.testing.assert_array_equal(hf["ds_b"][...], b_ref)

    # 2. create_early_alloc_dataset_on_h5(..., overwrite_mismatch=False) preserves chunked/gzip data
    #    (returns -1) and raises ValueError on shape/dtype mismatch without clobbering existing data.
    p_chunk = tmp_path / "w36_chunked_preserve.h5"
    orig_data = rng.standard_normal((2, 8, 8)).astype(np.float64)
    with h5py.File(p_chunk, "w") as hf:
        hf.create_dataset("chunked_ds", data=orig_data, chunks=(1, 8, 8), compression="gzip")

    with h5py.File(p_chunk, "a") as hf:
        off_chunk = contig.create_early_alloc_dataset_on_h5(
            hf, "chunked_ds", shape=orig_data.shape, dtype=orig_data.dtype,
            reuse_matching=True, overwrite_mismatch=False,
        )
        assert off_chunk == -1, f"Expected -1 for existing chunked dataset, got {off_chunk}"
        with pytest.raises(ValueError, match="refusing to delete"):
            contig.create_early_alloc_dataset_on_h5(
                hf, "chunked_ds", shape=(3, 8, 8), dtype=orig_data.dtype,
                reuse_matching=True, overwrite_mismatch=False,
            )
    with h5py.File(p_chunk, "r") as hf:
        np.testing.assert_array_equal(hf["chunked_ds"][...], orig_data)

    # 3. Active contig prefetcher collision refusal & create_dataset not recording -1 non-contig spec.
    p_pf = tmp_path / "w36_prefetch_collision.h5"
    pf_data = rng.standard_normal((2, 8, 8)).astype(np.float64)
    with SlabIO(str(p_pf), mode="w", mesh=cpu_mesh_2x2) as io:
        io.create_dataset("pf_ds", shape=pf_data.shape, dtype=np.float64, early_alloc=True)
        io.write_slab("pf_ds", pf_data, offset=(0, 0, 0))
    with h5py.File(p_pf, "a") as hf:
        hf.create_dataset("gz_ds", data=pf_data, chunks=(1, 8, 8), compression="gzip")

    with SlabIO(str(p_pf), mode="a", mesh=cpu_mesh_2x2) as io:
        io._created_specs["pf_ds"] = (pf_data.shape, np.dtype(np.float64))
        pf = io.open_prefetch("pf_ds", partition_spec=P(None, "x", "y"), dtype=np.float64)
        try:
            assert io._contig_prefetchers, "Expected active contig prefetcher on early_alloc dataset"
            with pytest.raises(RuntimeError, match="slab_io_active_contig_prefetcher"):
                io.prepare_contig_write(("pf_ds",))
            # Creating a matching non-contig dataset while prefetcher is active returns -1 and
            # must NOT record it in _early_alloc_specs.
            io.create_dataset("gz_ds", shape=pf_data.shape, dtype=np.float64, early_alloc=True)
            assert "gz_ds" not in io._early_alloc_specs
        finally:
            pf.close()

    # 4. AsyncContigWriter.can_write_3d_face rejects non-zero trailing offset, out-of-range offset[0], and clipped valid_shape.
    p_face = tmp_path / "w36_can_write_3d.h5"
    sh3 = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    slab1 = jax.device_put(np.zeros((1, 8, 8), dtype=np.complex128), sh3)
    with SlabIO(str(p_face), mode="w", mesh=cpu_mesh_2x2) as io:
        io.create_dataset("face3d", shape=(4, 8, 8), dtype=np.complex128, early_alloc=True)
        assert io.prepare_contig_write(("face3d",)) is True
        cw = io._contig_writer
        assert cw.can_write_3d_face("face3d", slab1, offset=(1, 0, 0), valid_shape=(1, 8, 8)) is True
        assert cw.can_write_3d_face("face3d", slab1, offset=(0, 2, 0), valid_shape=(1, 8, 8)) is False
        assert cw.can_write_3d_face("face3d", slab1, offset=(0, 0, 2), valid_shape=(1, 8, 8)) is False
        assert cw.can_write_3d_face("face3d", slab1, offset=(4, 0, 0), valid_shape=(1, 8, 8)) is False
        assert cw.can_write_3d_face("face3d", slab1, offset=(0, 0, 0), valid_shape=(1, 4, 8)) is False
        assert cw.can_write_3d_face("face3d", slab1, offset=(0, 0, 0), valid_shape=(1, 8, 4)) is False

    # 5. BaselineLedger PASS / WARN / FAIL tiers (soft creep watch never breaks assert_within_baseline).
    import json as _json
    from tests.stress._telemetry import BaselineLedger

    base_file = tmp_path / "ledger_warn_fail.json"
    base_file.write_text(
        _json.dumps(
            {
                "schema_version": 1,
                "platform": "test",
                "calibrated": True,
                "benchmarks": {
                    "b_pass": {"hbm_peak_mib": 100.0, "warm_ms": 100.0, "compiles": 0},
                    "b_warn": {"hbm_peak_mib": 100.0, "warm_ms": 100.0, "compiles": 0},
                    "b_fail": {"hbm_peak_mib": 100.0, "warm_ms": 100.0, "compiles": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    led = BaselineLedger(base_file)
    led.record("b_pass", hbm_peak_mib=102.0, warm_ms=105.0, compiles=0, hbm_leak_mib=1.0, rss_leak_mib=5.0)
    led.record("b_warn", hbm_peak_mib=110.0, warm_ms=118.0, compiles=0, hbm_leak_mib=6.0, rss_leak_mib=40.0)
    assert led.compare("b_pass") == [] and led.warnings("b_pass") == []
    assert led.compare("b_warn") == [] and len(led.warnings("b_warn")) == 4
    led.assert_within_baseline("b_warn")  # WARN is non-fatal
    card_w = led.format_scorecard()
    assert "| PASS" in card_w and "| WARN" in card_w and "Warnings (non-fatal creep watch):" in card_w
    led.record("b_fail", hbm_peak_mib=120.0, warm_ms=130.0, compiles=1)
    assert len(led.compare("b_fail")) == 3 and led.warnings("b_fail") == []
    with pytest.raises(AssertionError, match="LORRAX stress telemetry regression"):
        led.assert_within_baseline("b_fail")

    wall_s = time.perf_counter() - t0
    stress_ledger.record("cpu_w36_slabio_consolidations", warm_ms=wall_s * 1000.0, compiles=0)
    assert wall_s < 5.0
