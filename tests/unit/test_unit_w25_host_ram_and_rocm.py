"""Wave 25B unit & parity tests for 73k Host-RAM bounds and Frontier ROCm calibration:
1. ``slice_host_spill`` 512 MiB strip-streaming parity & chunking at P=4 CPU
   (single-q, multi-q Case A & Case B, fast direct path when <= cap, CPU guard,
   shared ``PINNED_BURST_FLUSH_BYTES`` constant).
2. ISDF 1-q pinned-burst flush ordering in ``isdf.core._factor_c_q_face`` and
   ``isdf.zeta_mubatch.ZetaG._contract_v_face_1q_host`` (overlap when
   ``slice_bytes < PINNED_BURST_FLUSH_BYTES``, flush-before-H2D when ``>=``).
3. Automatic ``disk_backed_v`` tier in ``gw.screening``: planning thresholds
   (73k Perlmutter/Frontier, COHSEX, CPU guard, ``persist_v=False``), immediate
   ``V_op_host`` release, 1-q ``SlabIO`` read parity ``< 1e-14`` vs in-RAM
   ``V_op_host`` (both IBZ-tagged and full-BZ HDF5, with and without
   ``disk_backed_w0``), and QSGW ``release_v=False`` safety.
4. Frontier BFC ``first_withheld`` in ``lxkit.memory.contexts()`` (zero double-charge
   under enforced BFC arena vs CUDA ``cuda_async`` and ``set_budget`` default).
5. ROCm calibration & model fixes in ``gw.stage_inventory`` and ``common.memory_plan``
   (``ffi_platform="rocm"`` + bare ``gfx90a``, ``ctx1_pending=0``, ``ROCM_HOST_SHARE``
   & ``ROCM_BUDGET``, ``disk_backed_v`` propagation, ROCm Sigma k-box/hipFFT scratch,
   dipole ``psi_tile + diag_g + <v>``, and downfold Stage-3 band-chunk buffer).
6. Defensive ROCm fixes: scalar-zero ``donate_argnums=0`` in ``cuda_lhs_jit``,
   and ``ppm_accumulators`` ROCm ``overlap`` guard.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace as NS

# Import runtime BEFORE numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

assert runtime is not None
jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip(
            "requires 4 virtual CPU devices "
            "(XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def _make_qspill(arr_np: np.ndarray, sh: NamedSharding):
    from common import collectives

    dev_arr = collectives.device_put_process_local(arr_np, sh)
    return collectives.spill_to_q_host(dev_arr, delete=True)


# ---------------------------------------------------------------------------
# 1. Task 1: slice_host_spill <= 512 MiB strip streaming & shared constant
# ---------------------------------------------------------------------------


def test_w25_slice_host_spill_streaming_parity_and_chunking_p4(monkeypatch):
    from common import collectives, host_spill
    from gw import w_isdf

    assert collectives.PINNED_BURST_FLUSH_BYTES == int(collectives._H2D_CHUNK_BYTES)
    assert collectives.PINNED_BURST_FLUSH_BYTES == 512 * 1024 * 1024
    assert w_isdf._PINNED_BURST_FLUSH_BYTES == collectives.PINNED_BURST_FLUSH_BYTES

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(25001)

    # local_rows = 7 (prime -> tail strip height 1 when strip_rows = 2), local_cols = 5
    nq, n_rows, n_cols = 4, 14, 10
    local_cols = n_cols // 2
    row_bytes = local_cols * 16  # complex128
    shard_1q_bytes = (n_rows // 2) * row_bytes
    arr_np = rng.normal(size=(nq, n_rows, n_cols)) + 1j * rng.normal(size=(nq, n_rows, n_cols))
    spill = _make_qspill(arr_np, sh)

    put_nbytes: list[int] = []
    sync_calls: list[int] = []
    zeros_calls: list[tuple[int, ...]] = []
    orig_put_shards = collectives.put_local_device_shards
    orig_block = jax.block_until_ready
    orig_zeros_fn = host_spill._get_stream_restore_zeros_fn

    def _spy_put(shape, sharding, local_shards):
        for _d, buf in local_shards:
            put_nbytes.append(int(np.asarray(buf).nbytes))
        return orig_put_shards(shape, sharding, local_shards)

    def _spy_block(x):
        sync_calls.append(1)
        return orig_block(x)

    def _spy_zeros(mesh_arg, shape_t, dtype_arg, sh_arg):
        zeros_calls.append(tuple(int(s) for s in shape_t))
        return orig_zeros_fn(mesh_arg, shape_t, dtype_arg, sh_arg)

    monkeypatch.setattr(collectives, "put_local_device_shards", _spy_put)
    monkeypatch.setattr(jax, "block_until_ready", _spy_block)
    monkeypatch.setattr(host_spill, "_get_stream_restore_zeros_fn", _spy_zeros)

    # 1a. CPU path stays on the direct fast path even with tiny _H2D_CHUNK_BYTES
    #     (one unchunked put_local_device_shards call across the local devices,
    #     zero streaming zeros allocations, zero strip syncs).
    monkeypatch.setattr(collectives, "_is_cpu_devices", lambda _devs: True)
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", 2 * row_bytes)
    sl_cpu = collectives.slice_host_spill(spill, 1, 2)
    np.testing.assert_array_equal(np.asarray(sl_cpu), arr_np[1:2])
    assert put_nbytes == [shard_1q_bytes] * len(mesh.local_devices)
    assert len(zeros_calls) == 0
    assert len(sync_calls) == 0

    # 1b. Simulated accelerator: single-q slice > _H2D_CHUNK_BYTES streams in <= strip_cap strips
    #     (double-buffered 2 * strip_cap <= chunk_cap) and does NOT consume/release the spill.
    monkeypatch.setattr(collectives, "_is_cpu_devices", lambda _devs: False)
    chunk_cap = 4 * row_bytes
    strip_cap = chunk_cap // 2
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", chunk_cap)
    for q in range(nq):
        put_nbytes.clear()
        sync_calls.clear()
        sl_q = collectives.slice_host_spill(spill, q, q + 1)
        np.testing.assert_array_equal(np.asarray(sl_q), arr_np[q:q + 1])
        # 7 local rows / 2 -> 4 strips (2, 2, 2, 1) * 4 local devices = 16 puts, 4 syncs.
        assert len(sync_calls) == 4
        assert len(put_nbytes) == 16
        assert max(put_nbytes) <= strip_cap
        assert 2 * max(put_nbytes) <= chunk_cap
        assert min(put_nbytes) == row_bytes
    assert collectives.q_host_spill_nbytes(spill) == arr_np.nbytes

    # 1c. Multi-q slice [1:3) when shard_1q_bytes > chunk_cap streams 2 * 4 = 8 strips.
    put_nbytes.clear()
    sync_calls.clear()
    sl_multi_a = collectives.slice_host_spill(spill, 1, 3)
    np.testing.assert_array_equal(np.asarray(sl_multi_a), arr_np[1:3])
    assert len(sync_calls) == 8
    assert max(put_nbytes) <= strip_cap
    assert collectives.q_host_spill_nbytes(spill) == arr_np.nbytes

    # 1d. Multi-q slice [1:3) when shard_1q_bytes <= chunk_cap < 2 * shard_1q_bytes
    #     streams 1-q at a time (2 synced per-q updates, zero np.concatenate spike).
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", shard_1q_bytes)
    put_nbytes.clear()
    sync_calls.clear()
    sl_multi_b = collectives.slice_host_spill(spill, 1, 3)
    np.testing.assert_array_equal(np.asarray(sl_multi_b), arr_np[1:3])
    assert len(sync_calls) == 2

    # 1e. Single-q slice <= _H2D_CHUNK_BYTES takes direct fast path (single unchunked put, 0 zeros, 0 syncs).
    put_nbytes.clear()
    sync_calls.clear()
    zeros_calls.clear()
    sl_fast = collectives.slice_host_spill(spill, 2, 3)
    np.testing.assert_array_equal(np.asarray(sl_fast), arr_np[2:3])
    assert put_nbytes == [shard_1q_bytes] * len(mesh.local_devices)
    assert len(zeros_calls) == 0
    assert len(sync_calls) == 0

    # 1f. H2: HostSpill (NumPy host shards on accelerator) > _H2D_CHUNK_BYTES ALSO streams!
    raw_hs = collectives.spill_to_host(collectives.device_put_process_local(arr_np, sh))
    h_spill = collectives.HostSpill(
        shape=raw_hs.shape,
        sharding=raw_hs.sharding,
        shards=[(dev, np.array(buf, copy=True)) for dev, buf in raw_hs.shards],
    )
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", chunk_cap)
    put_nbytes.clear()
    sync_calls.clear()
    sl_hs = collectives.slice_host_spill(h_spill, 1, 2)
    np.testing.assert_array_equal(np.asarray(sl_hs), arr_np[1:2])
    assert len(sync_calls) == 4
    assert max(put_nbytes) <= strip_cap

    # 1g. M2: Axis-2 split when axis 1 has local_len == 1, and direct fallback when unsplittable!
    arr_thin = rng.normal(size=(2, 2, 10)) + 1j * rng.normal(size=(2, 2, 10))
    spill_thin = _make_qspill(arr_thin, sh)  # local shape per dev = (1, 1, 5), 16 B/elem
    col_cap = 4 * 16  # double-buf strip_cap = 2 * 16 -> 2 cols per strip -> 3 strips (2, 2, 1) along axis 2!
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", col_cap)
    put_nbytes.clear()
    sync_calls.clear()
    sl_thin = collectives.slice_host_spill(spill_thin, 0, 1)
    np.testing.assert_array_equal(np.asarray(sl_thin), arr_thin[0:1])
    assert len(sync_calls) == 3
    assert max(put_nbytes) <= col_cap // 2

    # Unsplittable 1x1 local shard (shape (1, 2, 2) on 2x2 mesh -> local (1, 1, 1) = 16 B > cap 8 B):
    # falls back to direct put_local_device_shards (16 B per dev, 0 zero_fn / strip syncs, avoiding 2x HBM doubling!).
    arr_1x1 = rng.normal(size=(1, 2, 2)) + 1j * rng.normal(size=(1, 2, 2))
    spill_1x1 = _make_qspill(arr_1x1, sh)
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", 8)
    put_nbytes.clear()
    sync_calls.clear()
    zeros_calls.clear()
    sl_1x1 = collectives.slice_host_spill(spill_1x1, 0, 1)
    np.testing.assert_array_equal(np.asarray(sl_1x1), arr_1x1[0:1])
    assert put_nbytes == [16] * len(mesh.local_devices)
    assert len(zeros_calls) == 0
    assert len(sync_calls) == 0


# ---------------------------------------------------------------------------
# 2. Task 2: ISDF 1-q pinned-burst flush ordering (core.py & zeta_mubatch.py)
# ---------------------------------------------------------------------------


def test_w25_isdf_pinned_burst_flush_ordering_p4(monkeypatch, tmp_path):
    from common import collectives
    from isdf.core import factor_c_q
    from isdf.zeta_mubatch import ZStore, ZetaG
    from lxkit import memory
    from runtime.padding import padded_axis

    saved_run = dict(memory._RUN)
    saved_hook = dict(memory._HOOK)
    memory.set_budget(16.0e9)
    try:
        mesh = _mesh4((2, 2))
        face = NamedSharding(mesh, P(None, "x", "y"))
        rng = np.random.default_rng(25002)

        # --- 2a. isdf.core._factor_c_q_face ---
        nq, n, n_log = 3, 16, 14
        C_np = np.zeros((nq, n, n), dtype=np.complex128)
        for q in range(nq):
            x = rng.standard_normal((n_log, n_log)) + 1j * rng.standard_normal((n_log, n_log))
            u, _ = np.linalg.qr(x)
            lam = np.geomspace(1e-2, 5.0, n_log) * (1.0 + 0.1 * q)
            C_np[q, :n_log, :n_log] = (u * lam[None, :]) @ u.conj().T
            C_np[q, n_log:, n_log:] = np.eye(n - n_log)

        shard_bytes = 16 * (n // 2) * (n // 2)

        def _run_factor_trace(thresh: int) -> list[tuple]:
            events: list[tuple] = []
            orig_slice = collectives.slice_host_spill
            orig_submit = collectives.AsyncQHostWriter.submit
            orig_flush = collectives.AsyncQHostWriter.flush

            def _spy_slice(sp, q0, q1):
                events.append(("h2d", int(q0)))
                return orig_slice(sp, q0, q1)

            def _spy_submit(self, sp, q0, arr, **kw):
                events.append(("submit", int(q0)))
                return orig_submit(self, sp, q0, arr, **kw)

            def _spy_flush(self):
                events.append(("flush",))
                return orig_flush(self)

            monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", int(thresh))
            monkeypatch.setattr(collectives, "slice_host_spill", _spy_slice)
            monkeypatch.setattr(collectives.AsyncQHostWriter, "submit", _spy_submit)
            monkeypatch.setattr(collectives.AsyncQHostWriter, "flush", _spy_flush)
            C_dev = collectives.device_put_process_local(C_np, face)
            B_out = factor_c_q(
                C_dev, mesh, n_rmu_logical=n_log, consume=True,
                _force_1q_host_spill=True, return_q_host_spill=True,
            )
            assert isinstance(B_out, collectives.QHostSpill)
            return events

        ev_overlap = _run_factor_trace(shard_bytes * 10)
        # With shard_bytes < thresh: h2d(1) runs BEFORE flush!
        idx_sub0 = ev_overlap.index(("submit", 0))
        idx_h2d1 = ev_overlap.index(("h2d", 1))
        assert ("flush",) not in ev_overlap[idx_sub0:idx_h2d1]

        ev_guarded = _run_factor_trace(shard_bytes)
        # With shard_bytes >= thresh: flush runs AFTER submit(0) and BEFORE h2d(1)!
        idx_sub0_g = ev_guarded.index(("submit", 0))
        idx_h2d1_g = ev_guarded.index(("h2d", 1))
        assert ("flush",) in ev_guarded[idx_sub0_g:idx_h2d1_g]

        # --- 2b. isdf.zeta_mubatch.ZetaG._contract_v_face_1q_host ---
        Q, n_rmu, mu_pad, ngkmax = 3, 12, 16, 16
        b, g_tile = 8, 8
        q_axis = padded_axis(Q, 4, name="q")
        g_axis = padded_axis(ngkmax, g_tile, name="g")
        Z_rows = [
            (rng.standard_normal((Q, b, g_axis.carrier))
             + 1j * rng.standard_normal((Q, b, g_axis.carrier))).astype(np.complex128)
            for _ in range(mu_pad // b)
        ]
        B_np = (
            rng.standard_normal((Q, mu_pad, mu_pad))
            + 1j * rng.standard_normal((Q, mu_pad, mu_pad))
        ).astype(np.complex128) / np.sqrt(mu_pad)
        v_table = (1.0 + rng.random((Q, ngkmax))).astype(np.complex128)
        ngk_per_q = np.full((Q,), ngkmax, dtype=np.int32)
        keep = np.array([[0, 1], [0, 2], [0, 1]], dtype=np.int32)
        gvec_comp = np.zeros((Q, 3, ngkmax), dtype=np.int32)

        def _run_vq_trace(thresh: int, tag: str) -> list[tuple]:
            events: list[tuple] = []
            orig_slice = collectives.slice_host_spill
            orig_submit = collectives.AsyncQHostWriter.submit
            orig_flush = collectives.AsyncQHostWriter.flush

            def _spy_slice(sp, q0, q1):
                events.append(("h2d", int(q0)))
                return orig_slice(sp, q0, q1)

            def _spy_submit(self, sp, q0, arr, **kw):
                events.append(("submit", int(q0)))
                return orig_submit(self, sp, q0, arr, **kw)

            def _spy_flush(self):
                events.append(("flush",))
                return orig_flush(self)

            monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", int(thresh))
            monkeypatch.setattr(collectives, "slice_host_spill", _spy_slice)
            monkeypatch.setattr(collectives.AsyncQHostWriter, "submit", _spy_submit)
            monkeypatch.setattr(collectives.AsyncQHostWriter, "flush", _spy_flush)

            st = ZStore(
                mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
                placement="host", scratch_path=str(tmp_path / f"z_{tag}.h5"),
            )
            for beta, rows in enumerate(Z_rows):
                r_dev = collectives.device_put_process_local(
                    rows, NamedSharding(mesh, P(None, ("x", "y"), None)))
                st.write_batch(beta, r_dev)
            st.sync()
            B_dev = collectives.device_put_process_local(B_np, face)
            zg = ZetaG(
                st, mesh=mesh, L_q=B_dev, lu_piv=None, solver_kind="rank_truncate",
                batched_route="auto", n_rmu_solve=n_rmu, n_rmu=n_rmu, mu_basis=None,
                ngk_per_q=ngk_per_q, gvec_components=gvec_comp,
                path=str(tmp_path / f"zeta_{tag}.h5"),
            )
            try:
                zg.contract_v(v_table, keep=keep, consume_fit_factor=True, _force_1q_host_v=True)
            finally:
                zg.close()
            return events

        vq_overlap = _run_vq_trace(shard_bytes * 10, "ov")
        idx_s0 = vq_overlap.index(("submit", 0))
        idx_h1 = vq_overlap.index(("h2d", 1))
        assert ("flush",) not in vq_overlap[idx_s0:idx_h1]

        vq_guarded = _run_vq_trace(shard_bytes, "gd")
        idx_s0_g = vq_guarded.index(("submit", 0))
        idx_h1_g = vq_guarded.index(("h2d", 1))
        assert ("flush",) in vq_guarded[idx_s0_g:idx_h1_g]
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        memory._HOOK.clear()
        memory._HOOK.update(saved_hook)


# ---------------------------------------------------------------------------
# 3. Task 3: Automatic disk_backed_v planning & P=4 1-q SlabIO parity < 1e-14
# ---------------------------------------------------------------------------


def test_w25_disk_backed_v_planning_thresholds():
    from gw.gw_config import ComputeMode
    from gw.screening import screening_host_staging_plan

    # 73k centroids (Q=5, P=16): M = 5.36 GB, QM = 26.80 GB/rank.
    # Wave 27F: PPM host accounting includes +2*M (10.72 GB) for retained W0_gamma + W_probe_gamma.
    # 2*QM + 2*M = 64.33 GB > 51.2 GB (Perlmutter) and > 54.98 GB (Frontier ROCm).
    m_73k = 16.0 * (73216.0 ** 2) / 16.0
    qm_73k = 5.0 * m_73k
    plan_73k = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=51.2e9,
    )
    assert plan_73k.mode == "host_staged"
    assert plan_73k.disk_backed_w0 is True
    assert plan_73k.disk_backed_v is True
    # Wave 28B: 1.5625*QM + 2*M = 52.60 GB > 51.2 GB auto-engages disk_backed_poles (1.0*QM + 2*M = 37.52 GB).
    assert plan_73k.disk_backed_poles is True
    assert plan_73k.host_bytes == pytest.approx(1.0 * qm_73k + 2.0 * m_73k)
    # With disk_backed_poles explicitly disabled, retains 1.5625*QM + 2*M.
    plan_73k_ram = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=51.2e9, _force_disk_poles=False,
    )
    assert plan_73k_ram.disk_backed_poles is False
    assert plan_73k_ram.host_bytes == pytest.approx(1.5625 * qm_73k + 2.0 * m_73k)

    # Without persist_v, disk_backed_v stays False; QDiskSpill (disk_backed_chi0) auto-engages
    # because V + chi0 + 2*M = 64.33 GB > 51.2 GB, dropping host_bytes to V + (M + 0.5 GB) + 2*M.
    plan_no_pv = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=False,
        host_budget_bytes=51.2e9,
    )
    assert plan_no_pv.disk_backed_v is False
    assert plan_no_pv.disk_backed_chi0 is True
    assert plan_no_pv.host_bytes == pytest.approx(1.0 * qm_73k + min(qm_73k, m_73k + 0.5e9) + 2.0 * m_73k)
    # With disk_backed_chi0 explicitly disabled, retains 2.0*QM + 2*M.
    plan_no_pv_ram_chi = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=False,
        host_budget_bytes=51.2e9, _force_disk_chi0=False,
    )
    assert plan_no_pv_ram_chi.disk_backed_v is False
    assert plan_no_pv_ram_chi.disk_backed_chi0 is False
    assert plan_no_pv_ram_chi.host_bytes == pytest.approx(2.0 * qm_73k + 2.0 * m_73k)

    # On Frontier ROCm (54.98 GB host share): 2*QM + 2*M = 64.33 GB > 54.98 GB, so
    # BOTH disk_backed_w0 and disk_backed_v trigger (Wave 27F +2*M Gamma-row safety fix).
    plan_rocm_frontier = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=48.99e9, platform="ROCM", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=54.98e9,
    )
    assert plan_rocm_frontier.disk_backed_w0 is True
    assert plan_rocm_frontier.disk_backed_v is True

    # Above 2*QM + 2*M = 64.33 GB (and below 3*QM + 2*M = 91.13 GB): disk_backed_v stays False,
    # while disk_backed_w0 stays True.
    plan_rocm_ok = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=48.99e9, platform="ROCM", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=66.0e9,
    )
    assert plan_rocm_ok.disk_backed_w0 is True
    assert plan_rocm_ok.disk_backed_v is False

    # Tighter ROCm host share (e.g. Q=6 -> 2*QM = 64.3 GB > 54.98 GB): disk_backed_v engages!
    plan_rocm_dv = screening_host_staging_plan(
        n_mu=73216, n_q=6, ranks=16, F_bytes=12.0e9,
        budget_bytes=48.99e9, platform="ROCM", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=54.98e9,
    )
    assert plan_rocm_dv.disk_backed_v is True

    # COHSEX with 2*QM > host_budget drops host_bytes from 2*QM to 1*QM!
    plan_coh_dv = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.COHSEX,
        persist_w0=True, persist_v=True, host_budget_bytes=51.2e9,
    )
    assert plan_coh_dv.disk_backed_v is True
    assert plan_coh_dv.host_bytes == pytest.approx(1.0 * qm_73k)

    # Hard CPU guard: disk_backed_v stays False even under _force_host_staged=True.
    plan_cpu = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=1.0, platform="CPU", mode=ComputeMode.GN_PPM,
        persist_w0=True, persist_v=True, host_budget_bytes=1.0,
        _force_host_staged=True,
    )
    assert plan_cpu.disk_backed_v is False


def _write_v_qmunu_h5(
    h5_path,
    V_q,
    meta,
    mesh,
    *,
    tag_ibz: bool = True,
) -> None:
    """Write canonical ``V_qmunu`` into ``h5_path``, optionally stamping real ``q_storage='ibz'`` tables."""
    from gw.gw_output import _stream_write_w0_slab

    with h5py.File(h5_path, "w"):
        pass
    _stream_write_w0_slab(
        str(h5_path), V_q.values, n_rmu_logical=int(meta.n_rmu),
        mesh=mesh, mu_basis=getattr(meta, "mu_basis", None), qirr=None, name="V_qmunu",
    )
    if tag_ibz and not V_q.is_whole_zone():
        from symmetry_maps.qirr_store import QIRR_TABLE_SUFFIX, QIRR_VERSION_ATTR

        with h5py.File(h5_path, "a") as f:
            ds = f["V_qmunu"]
            ds.attrs[QIRR_VERSION_ATTR] = np.int64(1)
            ds.attrs["q_storage"] = "ibz"
            ds.attrs["V_ready"] = True
            tgrp = f.create_group("V_qmunu" + QIRR_TABLE_SUFFIX)
            tgrp.create_dataset("irr_idx_q", data=np.asarray(V_q.irr_idx, dtype=np.int32))
            tgrp.create_dataset("sym_idx_q", data=np.asarray(V_q.sym_idx, dtype=np.int32))
            tgrp.create_dataset("q_irr_frac", data=np.asarray(V_q.q_irr_frac, dtype=np.float64))
            tgrp.create_dataset("sym_perm", data=np.asarray(V_q.sym_perm, dtype=np.int32))
            tgrp.create_dataset("L_table", data=np.asarray(V_q.L_table, dtype=np.int32))
            tgrp.attrs["n_sym_spatial"] = int(V_q.n_sym_spatial)


@pytest.mark.parametrize("disk_w0", [False, True])
def test_w25_disk_backed_v_end_to_end_parity_p4(monkeypatch, tmp_path, disk_w0):
    from common import collectives
    from common import fft_helpers as F
    from file_io import restart_bundle
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw import screening, w_isdf
    from gw.screening import (
        ScreeningHostStagingPlan,
        compute_screening_host_staged,
        screening_requests_for,
    )
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh4((2, 2))
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=25003)
    fx = pair["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)

    # Write canonical unpacked V_qmunu WITH real q_storage="ibz" + V_qmunu_qirr tables!
    tensors_h5 = tmp_path / f"isdf_tensors_diskv_{int(disk_w0)}.h5"
    _write_v_qmunu_h5(tensors_h5, V_q, meta, mesh, tag_ibz=True)

    # M3: untagged IBZ file (nq_disk < nk_tot without q_storage="ibz") AND dtype mismatch MUST be refused!
    untagged_h5 = tmp_path / f"isdf_untagged_{int(disk_w0)}.h5"
    _write_v_qmunu_h5(untagged_h5, V_q, meta, mesh, tag_ibz=False)
    assert screening._probe_disk_v(str(untagged_h5), V_q, meta, mesh) is None

    bad_dtype_h5 = tmp_path / f"isdf_bad_dtype_{int(disk_w0)}.h5"
    _write_v_qmunu_h5(bad_dtype_h5, V_q, meta, mesh, tag_ibz=True)
    with h5py.File(bad_dtype_h5, "a") as f:
        data_c64 = np.asarray(f["V_qmunu"][()], dtype=np.complex64)
        attrs = dict(f["V_qmunu"].attrs)
        del f["V_qmunu"]
        ds64 = f.create_dataset("V_qmunu", data=data_c64)
        for k, v in attrs.items():
            ds64.attrs[k] = v
    assert screening._probe_disk_v(str(bad_dtype_h5), V_q, meta, mesh) is None

    base_plan = ScreeningHostStagingPlan(
        mode="host_staged", dyson_tier=2, disk_backed_w0=False,
        reason="test_in_ram_v",
        resident_peak_bytes=0.0, staged_peak_bytes=0.0,
        dyson_t2_bytes=0.0, budget_bytes=0.0, host_bytes=0.0,
        disk_backed_v=False,
    )
    disk_v_plan = dataclasses.replace(
        base_plan, disk_backed_w0=bool(disk_w0), disk_backed_v=True,
        reason="test_disk_backed_v",
    )

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        V_ref_spill = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        W_ram = compute_screening_host_staged(
            wfns, V_ref_spill, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg, meta=meta, mesh_xy=mesh, host_plan=base_plan,
            release_v=True, release_w0=False, tensors_filename=str(tensors_h5),
            print_fn=lambda *a, **k: None,
        )

        # Verify V_op_host is released BEFORE static & probe solve_w calls run,
        # AND H3: probe Dyson reuses V_c via pass_v_to_callback (ONLY 1 disk read per q per Dyson)!
        from file_io.slab_io import SlabPrefetcher

        V_dv_spill = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        live_v_at_solve: list[int] = []
        v_reads: list[int] = []
        orig_solve_w = w_isdf.solve_w
        orig_pf_submit = SlabPrefetcher.submit

        def _spy_solve_w(*args, **kwargs):
            live_v_at_solve.append(collectives.q_host_spill_nbytes(V_dv_spill.values))
            return orig_solve_w(*args, **kwargs)

        def _spy_pf_submit(self, offset, shape=None, **kwargs):
            if getattr(self, "_name", None) == "V_qmunu":
                v_reads.append(int(offset[0]))
            return orig_pf_submit(self, offset, shape, **kwargs)

        monkeypatch.setattr(w_isdf, "solve_w", _spy_solve_w)
        monkeypatch.setattr(SlabPrefetcher, "submit", _spy_pf_submit)
        W_dv = compute_screening_host_staged(
            wfns, V_dv_spill, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg, meta=meta, mesh_xy=mesh, host_plan=disk_v_plan,
            release_v=True, release_w0=False, tensors_filename=str(tensors_h5),
            print_fn=lambda *a, **k: None,
        )

    nq_ibz = int(V_q.values.shape[0])
    assert W_dv.get("_v_disk_backed") is True
    assert live_v_at_solve == [0, 0], (
        f"V_op_host must have 0 live host bytes during BOTH static & probe Dyson, got {live_v_at_solve}"
    )
    assert len(v_reads) == 2 * nq_ibz, (
        f"Expected exactly 2*nq_ibz={2 * nq_ibz} V_qmunu reads (1x static + 1x probe via pass_v_to_callback), "
        f"got {len(v_reads)}: {v_reads}"
    )
    assert collectives.q_host_spill_nbytes(V_dv_spill.values) == 0

    # H2: Gamma rows are stored as 1-q QHostSpill (never monolithic HostSpill)!
    assert isinstance(W_dv["_gamma_rows"]["static"], collectives.QHostSpill)
    assert isinstance(W_dv["_gamma_rows"]["probe"], collectives.QHostSpill)
    assert W_dv["_gamma_rows"]["static"].shape[0] == 1
    assert W_dv["_gamma_rows"]["probe"].shape[0] == 1
    g_s_ram = np.asarray(collectives.slice_host_spill(W_ram["_gamma_rows"]["static"], 0, 1))
    g_s_dv = np.asarray(collectives.slice_host_spill(W_dv["_gamma_rows"]["static"], 0, 1))
    g_p_ram = np.asarray(collectives.slice_host_spill(W_ram["_gamma_rows"]["probe"], 0, 1))
    g_p_dv = np.asarray(collectives.slice_host_spill(W_dv["_gamma_rows"]["probe"], 0, 1))
    assert float(np.max(np.abs(g_s_dv - g_s_ram))) < 1e-14
    assert float(np.max(np.abs(g_p_dv - g_p_ram))) < 1e-14

    om_ram = np.asarray(collectives.restore_q_host_spill(W_ram["ppm_prefitted"].Omega_q, consume=True))
    b_ram = np.asarray(collectives.restore_q_host_spill(W_ram["ppm_prefitted"].B_q, consume=True))
    om_dv = np.asarray(collectives.restore_q_host_spill(W_dv["ppm_prefitted"].Omega_q, consume=True))
    b_dv = np.asarray(collectives.restore_q_host_spill(W_dv["ppm_prefitted"].B_q, consume=True))
    assert float(np.max(np.abs(om_dv - om_ram))) < 1e-14
    assert float(np.max(np.abs(b_dv - b_ram))) < 1e-14

    if not disk_w0:
        w0_ram = np.asarray(collectives.restore_q_host_spill(W_ram["static"].values, consume=True))
        w0_dv = np.asarray(collectives.restore_q_host_spill(W_dv["static"].values, consume=True))
        assert float(np.max(np.abs(w0_dv - w0_ram))) < 1e-14

    # Verify full-BZ V_qmunu on disk (nq_disk == nk_tot) maps via V_op_host.full_rows < 1e-14!
    if not disk_w0:
        nosym_fx = pair["nosym"]
        full_h5 = tmp_path / "isdf_tensors_fullbz_v.h5"
        _write_v_qmunu_h5(full_h5, nosym_fx["V_q"], nosym_fx["meta"], mesh, tag_ibz=False)
        V_dv_full = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        monkeypatch.setattr(w_isdf, "solve_w", orig_solve_w)
        monkeypatch.setattr(SlabPrefetcher, "submit", orig_pf_submit)
        with F.xla_reference():
            W_dv_full = compute_screening_host_staged(
                wfns, V_dv_full, reqs,
                quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg, meta=meta, mesh_xy=mesh, host_plan=disk_v_plan,
                release_v=True, release_w0=False, tensors_filename=str(full_h5),
                print_fn=lambda *a, **k: None,
            )
        assert W_dv_full.get("_v_disk_backed") is True
        assert collectives.q_host_spill_nbytes(V_dv_full.values) == 0
        om_f = np.asarray(collectives.restore_q_host_spill(W_dv_full["ppm_prefitted"].Omega_q, consume=True))
        b_f = np.asarray(collectives.restore_q_host_spill(W_dv_full["ppm_prefitted"].B_q, consume=True))
        assert float(np.max(np.abs(om_f - om_ram))) < 1e-14
        assert float(np.max(np.abs(b_f - b_ram))) < 1e-14

    # H1: Stale isdf_tensors.h5 MUST be rejected when write_restart_tensors=False & restart=False!
    cfg_no_write = _make_gn_ppm_config(write_restart_tensors=False)
    monkeypatch.setattr(w_isdf, "solve_w", orig_solve_w)
    monkeypatch.setattr(SlabPrefetcher, "submit", orig_pf_submit)
    assert screening._disk_v_restart_allowed(cfg_no_write, str(tensors_h5)) is False
    V_stale = dataclasses.replace(
        V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
    with F.xla_reference():
        W_stale = compute_screening_host_staged(
            wfns, V_stale, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_no_write, meta=meta, mesh_xy=mesh,
            host_plan=dataclasses.replace(disk_v_plan, disk_backed_w0=False),
            release_v=True, release_w0=False, tensors_filename=str(tensors_h5),
            print_fn=lambda *a, **k: None,
        )
    assert not W_stale.get("_v_disk_backed", False)

    # Restart=True overrides write_restart_tensors=False (restart file IS authenticated!).
    cfg_restart = NS(**vars(cfg_no_write), restart=True)
    assert screening._disk_v_restart_allowed(cfg_restart, str(tensors_h5)) is True

    # QSGW safety: release_v=False MUST keep V_op_host intact!
    V_qsgw_spill = dataclasses.replace(
        V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
    nbytes_before = collectives.q_host_spill_nbytes(V_qsgw_spill.values)
    assert nbytes_before > 0
    with F.xla_reference():
        W_qsgw = compute_screening_host_staged(
            wfns, V_qsgw_spill, reqs,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg, meta=meta, mesh_xy=mesh,
            host_plan=dataclasses.replace(disk_v_plan, disk_backed_w0=False),
            release_v=False, release_w0=False, tensors_filename=str(tensors_h5),
            print_fn=lambda *a, **k: None,
        )
    assert not W_qsgw.get("_v_disk_backed", False)
    assert collectives.q_host_spill_nbytes(V_qsgw_spill.values) == nbytes_before


def test_w25_unfold_1q_packed_row_nontrivial_sym_and_trs_false_disk_v(monkeypatch, tmp_path):
    """M3 & H3: _unfold_1q_packed_row matches nosym full-BZ under M_y + umklapp + trs=False,
    and HL-PPM disk_backed_v unfolds IBZ V_qmunu on-the-fly with single disk read per full-BZ q."""
    from common import collectives
    from common import fft_helpers as F
    from file_io import restart_bundle
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw import screening
    from gw.screening import (
        ScreeningHostStagingPlan,
        compute_screening_host_staged,
        screening_requests_for,
    )
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh4((2, 2))
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=False, seed=25009)
    ibz_fx, nosym_fx = pair["ibz"], pair["nosym"]
    V_ibz = ibz_fx["V_q"]
    V_full_ref = np.asarray(nosym_fx["V_q"].values)
    basis_ibz = getattr(ibz_fx["meta"], "mu_basis", None)
    basis_nosym = getattr(nosym_fx["meta"], "mu_basis", None)
    V_full_ref_unpacked = (
        np.asarray(basis_nosym.unpack_operator(nosym_fx["V_q"].values, spec=P(None, "x", "y")))
        if (basis_nosym is not None and not basis_nosym.is_identity)
        else V_full_ref
    )

    # 1. Direct _unfold_1q_packed_row check across ALL 9 full-BZ q-points (non-trivial sym_i > 0 + L_table!).
    nontrivial_count = 0
    for q_full in range(int(ibz_fx["meta"].nk_tot)):
        p_idx = int(V_ibz.irr_idx[q_full])
        if int(V_ibz.sym_idx[q_full]) != 0:
            nontrivial_count += 1
        row_par = V_ibz.values[p_idx:p_idx + 1]
        unfolded = screening._unfold_1q_packed_row(V_ibz, row_par, q_full, p_idx, mesh_xy=mesh)
        unfolded_can = (
            np.asarray(basis_ibz.unpack_operator(unfolded, spec=P(None, "x", "y")))
            if (basis_ibz is not None and not basis_ibz.is_identity)
            else np.asarray(unfolded)
        )
        n_log = int(ibz_fx["meta"].n_rmu)
        err = float(np.max(np.abs(
            unfolded_can[0, :n_log, :n_log] - V_full_ref_unpacked[q_full, :n_log, :n_log]
        )))
        assert err < 1e-13, f"q_full={q_full} (parent={p_idx}, sym={int(V_ibz.sym_idx[q_full])}) err={err}"
    assert nontrivial_count > 0

    # 2. End-to-end real-axis full-BZ probe Dyson with IBZ q_storage="ibz" disk_backed_v + trs=False!
    tensors_h5 = tmp_path / "isdf_notrs_hl_diskv.h5"
    _write_v_qmunu_h5(tensors_h5, V_ibz, ibz_fx["meta"], mesh, tag_ibz=True)
    cfg_hl = _make_gn_ppm_config(write_restart_tensors=True)
    cfg_hl.compute_mode = ComputeMode.HL_PPM
    cfg_hl.ppm = dataclasses.replace(cfg_hl.ppm, model="hl", omega_p=10.0)
    from gw.screening import ScreeningRequest
    reqs_hl = [
        ScreeningRequest(omega_ry=0.0 + 0.0j, role="static"),
        ScreeningRequest(omega_ry=complex(float(cfg_hl.ppm.omega_p), 0.0), role="probe"),
    ]
    base_plan = ScreeningHostStagingPlan(
        mode="host_staged", dyson_tier=2, disk_backed_w0=False, reason="test_hl_ram",
        resident_peak_bytes=0.0, staged_peak_bytes=0.0, dyson_t2_bytes=0.0,
        budget_bytes=0.0, host_bytes=0.0, disk_backed_v=False,
    )
    dv_plan = dataclasses.replace(base_plan, disk_backed_v=True, reason="test_hl_disk_v")
    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            ibz_fx["wfns"], cfg_hl.minimax_config, print_fn=lambda *a, **k: None,
        )
        V_ram = dataclasses.replace(V_ibz, values=collectives.spill_to_q_host(V_ibz.values, delete=False))
        W_ram = compute_screening_host_staged(
            ibz_fx["wfns"], V_ram, reqs_hl,
            quad=quad, e_ref=e_ref, sym=ibz_fx["sym"], centroid_indices=ibz_fx["cidx"],
            config=cfg_hl, meta=ibz_fx["meta"], mesh_xy=mesh, host_plan=base_plan,
            release_v=True, release_w0=False, tensors_filename=str(tensors_h5),
            print_fn=lambda *a, **k: None,
        )
        from file_io.slab_io import SlabPrefetcher

        v_reads: list[int] = []
        orig_pf_submit = SlabPrefetcher.submit

        def _spy_pf_submit(self, offset, shape=None, **kw):
            if getattr(self, "_name", None) == "V_qmunu":
                v_reads.append(int(offset[0]))
            return orig_pf_submit(self, offset, shape, **kw)

        monkeypatch.setattr(SlabPrefetcher, "submit", _spy_pf_submit)
        V_dv = dataclasses.replace(V_ibz, values=collectives.spill_to_q_host(V_ibz.values, delete=False))
        W_dv = compute_screening_host_staged(
            ibz_fx["wfns"], V_dv, reqs_hl,
            quad=quad, e_ref=e_ref, sym=ibz_fx["sym"], centroid_indices=ibz_fx["cidx"],
            config=cfg_hl, meta=ibz_fx["meta"], mesh_xy=mesh, host_plan=dv_plan,
            release_v=True, release_w0=False, tensors_filename=str(tensors_h5),
            print_fn=lambda *a, **k: None,
        )
    assert W_dv.get("_v_disk_backed") is True
    # Static reads nq_ibz (=6), probe full-BZ reads nk_tot (=9) ONCE via pass_v_to_callback (total 15, not 24)!
    assert len(v_reads) == int(V_ibz.values.shape[0]) + int(ibz_fx["meta"].nk_tot)
    om_ram = np.asarray(collectives.restore_q_host_spill(W_ram["ppm_prefitted"].Omega_q, consume=True))
    om_dv = np.asarray(collectives.restore_q_host_spill(W_dv["ppm_prefitted"].Omega_q, consume=True))
    b_ram = np.asarray(collectives.restore_q_host_spill(W_ram["ppm_prefitted"].B_q, consume=True))
    b_dv = np.asarray(collectives.restore_q_host_spill(W_dv["ppm_prefitted"].B_q, consume=True))
    assert float(np.max(np.abs(om_dv - om_ram))) < 1e-13
    assert float(np.max(np.abs(b_dv - b_ram))) < 1e-13


def test_w25_slab_io_large_read_progress_gates_on_global_bytes(monkeypatch, tmp_path, caplog):
    """H3: _large_read_progress gates on global_bytes (not total file_bytes) so 64 MiB strips
    of an 850 GB file do not spawn thousands of daemon threads / log lines."""
    import logging
    from file_io import _slab_io_ffi as sffi

    dummy = tmp_path / "huge_850gb.h5"
    dummy.write_bytes(b"x")
    spawned: list[str] = []

    class _FakeThread:
        def __init__(self, target=None, name=None, daemon=None):
            spawned.append(str(name))
            self._target = target

        def start(self):
            if self._target is not None:
                self._target()

    monkeypatch.setattr(sffi, "_rank0", lambda: True)
    monkeypatch.setattr(sffi, "_LARGE_READ_LAYOUT_BYTES", 1024)
    monkeypatch.setattr(sffi.os.path, "getsize", lambda _p: 850 * (1 << 30))
    monkeypatch.setattr(sffi.threading, "Thread", _FakeThread)

    done_tok = NS(is_ready=lambda: True)
    with caplog.at_level(logging.INFO, logger=sffi.log.name):
        with sffi._large_read_progress(str(dummy), "V_qmunu", global_bytes=64, local_bytes=16) as watch:
            watch(done_tok)
    assert spawned == []
    assert "[SlabIO.read]" not in caplog.text

    with caplog.at_level(logging.INFO, logger=sffi.log.name):
        with sffi._large_read_progress(str(dummy), "V_qmunu", global_bytes=2048, local_bytes=512) as watch:
            watch(done_tok)
    assert len(spawned) == 1
    assert "[SlabIO.read] START" in caplog.text
    assert "[SlabIO.read] COMPLETE" in caplog.text


def test_w25_gw_jax_prepare_oneshot_drops_gpu_v_directly_on_disk_v(monkeypatch, tmp_path):
    """H4: _prepare_oneshot_host_staging passes tensors_filename and drops GPU V_q directly
    (0 B D2H spill) when disk_backed_v is active and V_qmunu is validated on disk."""
    from common import collectives
    from gw import gw_jax, screening
    from gw.gw_config import ComputeMode, QPSolver
    from gw.screening import ScreeningHostStagingPlan
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=25011)["ibz"]
    V_q, meta, sym = fx["V_q"], fx["meta"], fx["sym"]
    tensors_h5 = tmp_path / "isdf_h4_drop.h5"
    _write_v_qmunu_h5(tensors_h5, V_q, meta, mesh, tag_ibz=True)

    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    seen_tensors_fn: list = []
    ensure_called: list = []

    def _fake_plan(*args, **kwargs):
        seen_tensors_fn.append(kwargs.get("tensors_filename"))
        return ScreeningHostStagingPlan(
            mode="host_staged", dyson_tier=2, disk_backed_w0=True, disk_backed_v=True,
            reason="test_h4", resident_peak_bytes=0.0, staged_peak_bytes=0.0,
            dyson_t2_bytes=0.0, budget_bytes=0.0, host_bytes=0.0,
        )

    def _spy_ensure(*args, **kwargs):
        ensure_called.append(True)
        return orig_ensure(*args, **kwargs)

    orig_ensure = collectives.ensure_q_host_spill
    monkeypatch.setattr(screening, "screening_host_staging_plan_for_run", _fake_plan)
    monkeypatch.setattr(collectives, "ensure_q_host_spill", _spy_ensure)
    monkeypatch.setattr(
        "gw.sigma_dispatch.compute_bare_exchange_channel",
        lambda *a, **k: (jnp.zeros((1,), dtype=jnp.float64), None),
    )
    monkeypatch.setattr(gw_jax, "uses_static_photon_response", lambda _c: False)
    monkeypatch.setattr(gw_jax, "packed_photon_replaces_charge_sigma", lambda _c: True)

    v_arr_orig = V_q.values
    isdf_box = NS(V_qmunu=V_q, head_channel=None, mu_bases=None)
    V_out, _sx, plan_out, rel_v, _rel_w0, _coh = gw_jax._prepare_oneshot_host_staging(
        V_q=V_q, bispinor_v_q_path=None, config=cfg, do_screened=True,
        head_resolver=None, isdf=isdf_box, mesh_xy=mesh, meta=meta,
        mode=ComputeMode.GN_PPM, oneshot_occupation_state=None,
        qp_solver=QPSolver.ONE_SHOT_DFT, sym=sym, tensors_filename=str(tensors_h5),
        wfns_screening=fx["wfns"], wfns_sigma=fx["wfns"], wfns_transverse=None,
    )
    assert seen_tensors_fn == [str(tensors_h5)]
    assert plan_out.disk_backed_v is True
    assert rel_v is True
    assert ensure_called == [], "Must drop GPU V_q directly without D2H spilling 26.65 GB/rank!"
    assert v_arr_orig.is_deleted()
    assert isinstance(V_out.values, collectives.QHostSpill)
    assert collectives.q_host_spill_nbytes(V_out.values) == 0
    assert isdf_box.V_qmunu is None


# ---------------------------------------------------------------------------
# 4. Task 4: Frontier BFC first_withheld in lxkit.memory.contexts()
# ---------------------------------------------------------------------------


def test_w25_lxkit_memory_bfc_first_withheld_no_double_charge(monkeypatch):
    from lxkit import legs, memory

    saved_run = dict(memory._RUN)
    saved_hook = dict(memory._HOOK)
    try:
        # 4a. Enforced BFC arena (ROCm/Frontier): pool_reservation already withheld
        #     distributed_context (3.6 GB) outside bytes_limit -> first_withheld=True -> contexts() == 0!
        rocm_leg = legs.LEGS["ROCM"]
        fake_rocm_dev = NS(
            device_kind="gfx90a",
            memory_stats=lambda: {"bytes_limit": int(60.18e9), "bytes_in_use": 0},
        )
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "bfc")
        monkeypatch.setattr(memory, "_leg", lambda: rocm_leg)
        monkeypatch.setattr(jax, "local_devices", lambda: [fake_rocm_dev])
        monkeypatch.setattr(jax, "local_device_count", lambda: 1)

        memory.resolve(0.0, total=68.70e9)
        assert memory.run()["first_withheld"] is True
        assert memory.contexts(layouts=1).fixed == 0.0

        # 4b. Non-enforced cuda_async (Perlmutter): distributed_context NOT withheld upfront;
        #     deducted lazily once via note_distributed_context_open().
        cuda_leg = legs.LEGS["CUDA"]
        fake_cuda_dev = NS(
            device_kind="NVIDIA A100-SXM4-80GB",
            memory_stats=lambda: {"bytes_limit": int(75.0e9), "bytes_in_use": 0},
        )
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        monkeypatch.setattr(memory, "_leg", lambda: cuda_leg)
        monkeypatch.setattr(jax, "local_devices", lambda: [fake_cuda_dev])

        memory.resolve(0.0, total=85.0e9)
        assert memory.run()["first_withheld"] is False
        assert memory.contexts(layouts=1).fixed == pytest.approx(3.6e9)
        memory.note_distributed_context_open()
        assert memory.contexts(layouts=1).fixed == 0.0

        # 4c. Backwards-compatible default in set_budget: first_withheld=False.
        memory.set_budget(60.0e9)
        assert memory.run()["first_withheld"] is False
        assert memory.contexts(layouts=1).fixed == pytest.approx(3.6e9)
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        memory._HOOK.clear()
        memory._HOOK.update(saved_hook)


# ---------------------------------------------------------------------------
# 5. Task 5: Frontier ROCm calibration & model fixes (stage_inventory & memory_plan)
# ---------------------------------------------------------------------------


def test_w25_rocm_calibration_and_dipole_downfold_memory_plans():
    from common import memory_plan as mp
    from gw import stage_inventory as inv

    # 5a. device_memory_limits: ffi_platform takes priority + bare "gfx90a" maps to ROCM!
    rt_ffi = NS(facts={"backend": "gpu", "ffi_platform": "rocm", "device_kind": "unknown_gpu"})
    assert mp.device_memory_limits(rt_ffi)[3] == "ROCM"

    rt_ffi_cuda = NS(facts={"backend": "gpu", "ffi_platform": "cuda", "device_kind": "gfx90a"})
    assert mp.device_memory_limits(rt_ffi_cuda)[3] == "CUDA"

    rt_gfx = NS(facts={"backend": "gpu", "device_kind": "gfx90a"})
    assert mp.device_memory_limits(rt_gfx)[3] == "ROCM"

    # 5b. Platform-aware host share & default budget helpers (with legacy constants intact).
    assert inv.HOST_SHARE == pytest.approx(0.8 * 256e9 / 4)
    assert inv.BUDGET == {"local": 66.35 * inv.GB, "distributed": 63.4 * inv.GB}
    assert inv.host_share_for_platform("CUDA") == pytest.approx(51.2e9)
    assert inv.host_share_for_platform("ROCM") == pytest.approx(0.8 * 512.0 * (1024.0 ** 3) / 8.0)
    assert inv.default_budget_for_platform("ROCM") == pytest.approx(48.99e9)
    assert inv.default_budget_for_platform("CUDA") == pytest.approx(66.35e9)

    # 5c. On ROCM, ctx1_pending == 0.0 (no double-charged 3.6 GB!).
    d_small = inv.Deck(
        nk=4, n_parent=2, nq=2, ns=2, nb=3264, nb_qp=832, ng=229376,
        fft=(128, 128, 250), nmu=16320, kgrid=(2, 2, 1), sys_dim=2,
    )
    prices_rocm = inv.stage_prices(d_small, 4, budget=48.99e9, platform="ROCM")
    assert dict(prices_rocm["W"])["distributed"].outside.fixed == 0.0

    # 5d. disk_backed_v propagates into memory_plan host peak at 73k (Q=5, P=16)
    #     on BOTH Perlmutter CUDA and Frontier ROCM (since 2*QM > host share),
    #     landing at 1.5625*QM (Wave 27G eager q=0 head-wing fold drops -2*M!).
    m_73k = 16.0 * (73216.0 ** 2) / 16.0
    qm_73k = 5.0 * m_73k
    d_73k = inv.Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=20032, nb_qp=1216, ng=200000,
        fft=(160, 160, 128), nmu=73216, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    m_73k_restart = mp._evaluate_gw_stage_model(
        deck=d_73k, mesh_shape=(4, 4), budget_bytes=63.4e9,
        backend="cuda", restart=True, build_inventory=False,
    )
    assert m_73k_restart.host_extra == pytest.approx(1.5625 * qm_73k)
    m_73k_rocm = mp._evaluate_gw_stage_model(
        deck=d_73k, mesh_shape=(4, 4), budget_bytes=48.99e9,
        backend="ROCM", restart=True, build_inventory=False,
    )
    assert m_73k_rocm.host_extra == pytest.approx(1.5625 * qm_73k)

    # 5e. ROCm _sigma_new: hipFFT fallback prices scratch > 0 when kgrid exceeds kdft range!
    d_hugek = inv.Deck(
        nk=32 * 32 * 16, n_parent=64, nq=64, ns=1, nb=64, nb_qp=16, ng=4096,
        fft=(16, 16, 16), nmu=512, kgrid=(32, 32, 16), trs=True, sys_dim=3,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    sig_rocm_huge = inv._sigma_new(d_hugek, 4, static=False, platform="ROCM")
    sig_cpu_huge = inv._sigma_new(d_hugek, 4, static=False, platform="CPU")
    assert sig_rocm_huge > sig_cpu_huge

    # 5f. build_dipole_memory_plan prices psi_tile + diag_g + <v> honestly (not capped at ~3 GiB!).
    dip_big = mp.build_dipole_memory_plan(
        nk_full=9, nk_irr=5, nb_head=20032, nspinor=1, ngkmax=200000,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA",
    )
    assert dip_big.peak_bytes > 10.0e9  # old formula capped at ~3.2 GB!
    dip_p1 = mp.build_dipole_memory_plan(
        nk_full=9, nk_irr=5, nb_head=20032, nspinor=1, ngkmax=200000,
        mesh_shape=(1, 1), budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA",
    )
    assert dip_p1.peak_bytes > 63.4e9
    assert dip_p1.min_square_p is not None and dip_p1.min_square_p >= 4

    # 5g. build_downfold_memory_plan prices Stage-3 min(256, nb_projected) band-chunk buffer!
    df_small_proj = mp.build_downfold_memory_plan(
        mu_large=8000, mu_small=1200, nk_parent=6, nk_tot=16, nq_disk=6,
        nb_window=16, nb_parent=2000, nb_projected=16, nspinor=2,
        mode="overlap", mesh_shape=(2, 2), budget_bytes=32e9, backend="CUDA",
    )
    df_256_proj = mp.build_downfold_memory_plan(
        mu_large=8000, mu_small=1200, nk_parent=6, nk_tot=16, nq_disk=6,
        nb_window=16, nb_parent=2000, nb_projected=256, nspinor=2,
        mode="overlap", mesh_shape=(2, 2), budget_bytes=32e9, backend="CUDA",
    )
    df_1000_proj = mp.build_downfold_memory_plan(
        mu_large=8000, mu_small=1200, nk_parent=6, nk_tot=16, nq_disk=6,
        nb_window=16, nb_parent=2000, nb_projected=1000, nspinor=2,
        mode="overlap", mesh_shape=(2, 2), budget_bytes=32e9, backend="CUDA",
    )
    assert df_256_proj.stages[0].peak_bytes > df_small_proj.stages[0].peak_bytes
    assert df_1000_proj.stages[0].peak_bytes == pytest.approx(df_256_proj.stages[0].peak_bytes)


# ---------------------------------------------------------------------------
# 6. Task 6: Scalar-zero donate_argnums=0 in cuda_lhs_jit & ppm_accumulators ROCm guard
# ---------------------------------------------------------------------------


def test_w25_cuda_lhs_jit_donate_zero_and_ppm_accumulators_rocm_guard(monkeypatch):
    from distrib_la._panel_matmul import _CudaLhsJit, cuda_lhs_jit
    from gw import ppm_accumulators as pa
    import distrib_la

    mesh = _mesh4((2, 2))

    # 6a. donate_argnums=0 (scalar int 0) MUST wrap in _CudaLhsJit so nested trace stays safe!
    wrapped = cuda_lhs_jit(mesh, lambda x: x + 1.0, donate_argnums=0)
    assert isinstance(wrapped, _CudaLhsJit)
    x0 = jnp.ones((4,), dtype=jnp.float64)
    # Nested trace inside outer jax.jit & jax.eval_shape would crash on raw donated jit!
    out_eval = jax.eval_shape(wrapped, x0)
    assert out_eval.shape == (4,)
    out_nested = jax.jit(lambda y: wrapped(y) + y)(x0)
    np.testing.assert_allclose(np.asarray(out_nested), np.full((4,), 3.0))

    # Empty / None donate_argnums without CUDA LHS returns plain jit.
    plain = cuda_lhs_jit(mesh, lambda x: x + 1.0, donate_argnums=())
    assert not isinstance(plain, _CudaLhsJit)

    # 6b. ppm_accumulators._device_window_runner disables overlap on ROCM!
    sh = NamedSharding(mesh, P(None, None, "x", "y"))
    captured_opts: list = []
    orig_jit = jax.jit

    def _spy_jit(fn, **kw):
        captured_opts.append(kw.get("compiler_options"))
        return orig_jit(fn, **kw)

    pa._device_window_runner_cached.cache_clear()
    monkeypatch.setattr(jax, "jit", _spy_jit)
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "ROCM")
    pa._device_window_runner(lambda *a: a[0], sh, False, None, overlap=True)
    assert captured_opts[-1] is None, f"ROCM must never enable WINDOW_OVERLAP, got {captured_opts[-1]!r}"

    pa._device_window_runner_cached.cache_clear()
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    pa._device_window_runner(lambda *a: a[0], sh, False, None, overlap=True)
    assert captured_opts[-1] == pa.WINDOW_OVERLAP
