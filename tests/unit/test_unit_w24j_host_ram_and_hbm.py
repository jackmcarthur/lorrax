"""Wave 24J unit & parity tests for host RAM bounding & PJRT pinned-pool cap (P=4 CPU):
- Streaming ``restore_q_host_spill_streaming`` (un-chunked and row-strip sub-chunked
  with non-divisible tail rows), auto-delegation in ``restore_q_host_spill``, per-chunk
  ``block_until_ready`` synchronization, and progressive ``consume=True`` slot release.
- Single-compile dynamic ``spill_to_q_host`` / ``write_q_host_slice`` accelerator path.
- Streaming ``_q_host_spill_row_slab`` / ``stream_q_host_row_slab_4d`` for ``K=1``
  (``consume=True`` frees host slots progressively before returning) and ``K=2``
  (``slab_start > 0``, non-divisible tail strips) with bit-identical ``0.0`` diff.
- ``MemoryPoleSource(..., host_staged=True)`` zero-PCIe CPU-side masking & validation
  (active_mask, logical n_mu, read-only PJRT buffers, NaN/Inf/causal refusal parity).
- ``MemoryPoleSource.summarize_host_staged`` zero-H2D CPU census parity vs GPU path
  (real & complex Omega, with & without B_odd, extra_edges, refusal errors).
- ``hartree.direct_field_matrices`` staging release & ``clear_retained_psi_G()``.
- ``response_bank.streamed_moment_totals`` CPU ``memory.room(bucketed=False) // 2`` guard.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

assert runtime is not None
jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def _make_qspill(arr_np: np.ndarray, sh: NamedSharding):
    from common import collectives

    dev_arr = collectives.device_put_process_local(arr_np, sh)
    return collectives.spill_to_q_host(dev_arr, delete=True)


def test_restore_q_host_spill_streaming_and_auto_delegate_p4(monkeypatch):
    from common import collectives

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(24101)

    # local_rows = 7 (prime -> non-divisible for strip_rows=2), local_cols = 5
    nq, n_rows, n_cols = 4, 14, 10
    arr_np = rng.normal(size=(nq, n_rows, n_cols)) + 1j * rng.normal(size=(nq, n_rows, n_cols))

    # Simulate accelerator platform so streaming & pinned-cap paths execute on P=4.
    monkeypatch.setattr(collectives, "_is_cpu_devices", lambda _devs: False)

    # 1. Un-chunked path (shard_1q_bytes <= _H2D_CHUNK_BYTES): sync per q + progressive release.
    spill_1 = _make_qspill(arr_np, sh)
    sync_calls: list[int] = []
    release_live_bytes: list[int] = []
    orig_block = jax.block_until_ready
    orig_release = collectives.release_q_slice

    def _spy_block(x):
        sync_calls.append(1)
        return orig_block(x)

    def _spy_release(sp, q0, q1):
        orig_release(sp, q0, q1)
        release_live_bytes.append(collectives.q_host_spill_nbytes(sp))

    monkeypatch.setattr(jax, "block_until_ready", _spy_block)
    monkeypatch.setattr(collectives, "release_q_slice", _spy_release)

    restored_1 = collectives.restore_q_host_spill_streaming(spill_1, consume=True)
    np.testing.assert_array_equal(np.asarray(restored_1), arr_np)
    assert len(sync_calls) == nq
    assert len(release_live_bytes) == nq
    assert release_live_bytes[-1] == 0
    assert all(release_live_bytes[i] > release_live_bytes[i + 1] for i in range(nq - 1))

    # 2. restore_q_host_spill auto-delegates to restore_q_host_spill_streaming on non-CPU (nq > 1).
    spill_2 = _make_qspill(arr_np, sh)
    orig_streaming = collectives.restore_q_host_spill_streaming
    stream_delegations = []

    def _spy_streaming(sp, *, consume=False):
        stream_delegations.append((sp.shape, bool(consume)))
        return orig_streaming(sp, consume=consume)

    monkeypatch.setattr(collectives, "restore_q_host_spill_streaming", _spy_streaming)
    restored_2 = collectives.restore_q_host_spill(spill_2, consume=False)
    np.testing.assert_array_equal(np.asarray(restored_2), arr_np)
    assert stream_delegations == [(arr_np.shape, False)]
    assert collectives.q_host_spill_nbytes(spill_2) == arr_np.nbytes

    # Restore un-spied streaming function for sub-chunk tests below.
    monkeypatch.setattr(collectives, "restore_q_host_spill_streaming", orig_streaming)

    # 3. Row-strip sub-chunked path (non-divisible tail rows: local_rows=7, strip_rows=2 -> 2+2+2+1).
    #    Double-buffered H2D caps each strip at strip_cap = _double_buf_strip_cap(chunk_cap) = chunk_cap // 2
    #    so 2 in-flight strips stay <= chunk_cap; set chunk_cap = 4 * row_bytes -> strip_cap = 2 * row_bytes.
    local_cols = n_cols // 2
    row_bytes = local_cols * 16  # complex128
    chunk_cap = 4 * row_bytes
    strip_cap = chunk_cap // 2
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", chunk_cap)

    put_nbytes: list[int] = []
    orig_put_shards = collectives.put_local_device_shards

    def _spy_put_shards(shape, sharding, local_shards):
        for _d, buf in local_shards:
            put_nbytes.append(int(np.asarray(buf).nbytes))
        return orig_put_shards(shape, sharding, local_shards)

    monkeypatch.setattr(collectives, "put_local_device_shards", _spy_put_shards)
    sync_calls.clear()
    release_live_bytes.clear()

    spill_3 = _make_qspill(arr_np, sh)
    restored_3 = collectives.restore_q_host_spill_streaming(spill_3, consume=True)
    np.testing.assert_array_equal(np.asarray(restored_3), arr_np)
    # 4 strips per q (2, 2, 2, 1) * 4 q = 16 synced strips; every strip <= strip_cap (2*strip <= chunk_cap)!
    assert len(sync_calls) == nq * 4
    assert len(put_nbytes) == nq * 4 * 4  # 4 local devices per strip
    assert max(put_nbytes) <= strip_cap
    assert 2 * max(put_nbytes) <= chunk_cap
    assert min(put_nbytes) == row_bytes  # tail strip height 1
    assert release_live_bytes == [arr_np[q + 1:].nbytes for q in range(nq)]
    assert collectives.q_host_spill_nbytes(spill_3) == 0

    # 4. nq == 1 with shard_1q_bytes > _H2D_CHUNK_BYTES STILL streams via restore_q_host_spill!
    arr_1q = arr_np[:1]
    spill_1q = _make_qspill(arr_1q, sh)
    put_nbytes.clear()
    sync_calls.clear()
    restored_1q = collectives.restore_q_host_spill(spill_1q, consume=True)
    np.testing.assert_array_equal(np.asarray(restored_1q), arr_1q)
    assert len(sync_calls) == 4
    assert max(put_nbytes) <= strip_cap
    assert collectives.q_host_spill_nbytes(spill_1q) == 0


def test_spill_to_q_host_and_write_slice_dynamic_accelerator_p4(monkeypatch):
    from common import collectives

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(24102)
    arr_np = rng.normal(size=(5, 8, 6)) + 1j * rng.normal(size=(5, 8, 6))

    monkeypatch.setattr(collectives, "_is_cpu_array", lambda _a: False)

    dev_arr = collectives.device_put_process_local(arr_np, sh)
    qspill = collectives.spill_to_q_host(dev_arr, delete=True)
    assert dev_arr.is_deleted()
    for q in range(5):
        np.testing.assert_array_equal(
            np.asarray(collectives.slice_host_spill(qspill, q, q + 1)),
            arr_np[q:q + 1],
        )

    dst = collectives.allocate_q_host_spill(arr_np.shape, arr_np.dtype, sh)
    chunk = collectives.device_put_process_local(arr_np[1:4], sh)
    collectives.write_q_host_slice(dst, 1, chunk, delete=True)
    assert chunk.is_deleted()
    np.testing.assert_array_equal(
        np.asarray(collectives.slice_host_spill(dst, 1, 4)),
        arr_np[1:4],
    )


def test_q_host_spill_row_slab_streaming_k1_k2_and_consume_p4(monkeypatch):
    from common import collectives
    from gw.mpa.sigma import MemoryPoleSource, _q_host_spill_row_slab

    mesh = _mesh4((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(24103)

    # local_rows = 7 (prime!), local_cols = 5 -> global (4, 14, 10)
    nq, n_rows, n_cols = 4, 14, 10
    local_rows, local_cols = n_rows // 2, n_cols // 2
    arr_np = rng.normal(size=(nq, n_rows, n_cols)) + 1j * rng.normal(size=(nq, n_rows, n_cols))

    # Simulate accelerator platform + small chunk cap (strip_rows = 2 -> tail strips!)
    row_bytes = local_cols * 16
    chunk_cap = 2 * row_bytes
    monkeypatch.setattr(collectives, "_is_cpu_devices", lambda _d: False)
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", chunk_cap)

    put_nbytes: list[int] = []
    release_bytes: list[int] = []
    orig_put = collectives.put_local_device_shards
    orig_rel = collectives.release_q_slice

    def _spy_put(shape, sharding, local_shards):
        for _d, buf in local_shards:
            put_nbytes.append(int(np.asarray(buf).nbytes))
        return orig_put(shape, sharding, local_shards)

    def _spy_rel(sp, q0, q1):
        orig_rel(sp, q0, q1)
        release_bytes.append(collectives.q_host_spill_nbytes(sp))

    monkeypatch.setattr(collectives, "put_local_device_shards", _spy_put)
    monkeypatch.setattr(collectives, "release_q_slice", _spy_rel)

    # 1. K=1 full slab with consume=True: bit-exact & progressively frees every q BEFORE return!
    spill_k1 = _make_qspill(arr_np, sh3)
    out_k1 = _q_host_spill_row_slab(spill_k1, 0, local_rows, sh4, consume=True)
    assert out_k1.shape == (1, nq, n_rows, n_cols)
    assert out_k1.sharding == sh4
    np.testing.assert_array_equal(np.asarray(out_k1), arr_np[None, ...])
    assert max(put_nbytes) <= chunk_cap
    assert min(put_nbytes) == row_bytes
    assert release_bytes == [arr_np[q + 1:].nbytes for q in range(nq)]
    assert collectives.q_host_spill_nbytes(spill_k1) == 0

    # 2. K=2 split slabs (slab_start=0, slab_rows=4) and (slab_start=4, slab_rows=3 -> tail 2+1)!
    spill_k2 = _make_qspill(arr_np, sh3)
    put_nbytes.clear()
    release_bytes.clear()
    slab0 = _q_host_spill_row_slab(spill_k2, 0, 4, sh4, consume=False)
    assert collectives.q_host_spill_nbytes(spill_k2) == arr_np.nbytes
    slab1 = _q_host_spill_row_slab(spill_k2, 4, 3, sh4, consume=True)
    assert collectives.q_host_spill_nbytes(spill_k2) == 0
    assert release_bytes == [arr_np[q + 1:].nbytes for q in range(nq)]
    assert max(put_nbytes) <= chunk_cap

    # Expected global rows for px=2, local_rows=7:
    # slab0 owns [0:4] on x=0 and [7:11] on x=1; slab1 owns [4:7] on x=0 and [11:14] on x=1.
    exp_s0 = np.concatenate([arr_np[:, 0:4, :], arr_np[:, 7:11, :]], axis=1)[None, ...]
    exp_s1 = np.concatenate([arr_np[:, 4:7, :], arr_np[:, 11:14, :]], axis=1)[None, ...]
    np.testing.assert_array_equal(np.asarray(slab0), exp_s0)
    np.testing.assert_array_equal(np.asarray(slab1), exp_s1)

    # 3. MemoryPoleSource.read(..., consume=True) frees Omega + B slots progressively before return!
    om_np = np.abs(rng.normal(size=(nq, 14, 14))) + 0.5
    b_np = rng.normal(size=(nq, 14, 14)) + 1j * rng.normal(size=(nq, 14, 14))
    d_np = rng.normal(size=(nq, 14, 14)) + 1j * rng.normal(size=(nq, 14, 14))
    src = MemoryPoleSource(
        _make_qspill(om_np, sh3),
        _make_qspill(b_np, sh3),
        _make_qspill(d_np, sh3),
        n_mu_logical=14,
        mesh_xy=mesh,
        provenance={"test": True},
        already_packed=True,
        active_mask=np.ones(14, dtype=bool),
        consume=True,
        host_staged=True,
    )
    release_bytes.clear()
    om_r, b_r, d_r = src.read(
        slice(0, 1), return_sharded=True, to_unit="Ry", include_odd=True, consume=True)
    np.testing.assert_array_equal(np.asarray(om_r), om_np[None, ...])
    np.testing.assert_array_equal(np.asarray(b_r), b_np[None, ...])
    np.testing.assert_array_equal(np.asarray(d_r), d_np[None, ...])
    assert src.Omega is None and src.B is None and src.B_odd is None
    # Each of Omega, B, B_odd released nq slots progressively (+ 3 zero-op calls from release())
    assert release_bytes.count(0) >= 3


def test_memory_pole_source_host_staged_cpu_validation_and_masking_p4(monkeypatch):
    from common import collectives
    from gw.mpa.sigma import MemoryPoleSource

    mesh = _mesh4((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(24104)

    nq, n_pad = 3, 12
    # Non-trivial active mask with inactive entries on EVERY (x, y) shard!
    active_mask = np.array([True, True, False, True, True, False,
                            True, False, True, True, True, False], dtype=bool)
    n_mu = int(np.count_nonzero(active_mask))

    om_np = np.abs(rng.normal(size=(nq, n_pad, n_pad))) + 0.4
    b_np = rng.normal(size=(nq, n_pad, n_pad)) + 1j * rng.normal(size=(nq, n_pad, n_pad))
    d_np = rng.normal(size=(nq, n_pad, n_pad)) + 1j * rng.normal(size=(nq, n_pad, n_pad))

    # Deliberately plant NaN and negative Omega in INACTIVE slots: masking must clear them BEFORE validation!
    om_dirty = om_np.copy()
    b_dirty = b_np.copy()
    om_dirty[0, 2, :] = np.nan
    om_dirty[1, :, 5] = -5.0
    b_dirty[2, 7, 11] = np.inf

    # Reference resident MemoryPoleSource (GPU/device path)
    ref = MemoryPoleSource(
        collectives.device_put_process_local(om_dirty[None], sh4),
        collectives.device_put_process_local(b_dirty[None], sh4),
        collectives.device_put_process_local(d_np[None], sh4),
        n_mu_logical=n_mu,
        mesh_xy=mesh,
        provenance={"test": True},
        already_packed=True,
        active_mask=active_mask,
        consume=False,
        host_staged=False,
    )

    # Forbid ANY GPU round-trip during host-staged MemoryPoleSource.__init__!
    def _forbid(*_a, **_kw):
        raise AssertionError("GPU round-trip forbidden in host-staged MemoryPoleSource.__init__")

    monkeypatch.setattr(collectives, "slice_host_spill", _forbid)
    monkeypatch.setattr(collectives, "write_q_host_slice", _forbid)

    # A) consume=False leaves caller spills untouched and matches resident bit-for-bit!
    om_sp = _make_qspill(om_dirty, sh3)
    b_sp = _make_qspill(b_dirty, sh3)
    d_sp = _make_qspill(d_np, sh3)
    src_copy = MemoryPoleSource(
        om_sp, b_sp, d_sp,
        n_mu_logical=n_mu,
        mesh_xy=mesh,
        provenance={"test": True},
        already_packed=True,
        active_mask=active_mask,
        consume=False,
        host_staged=True,
    )
    # Restore slice_host_spill just to inspect outputs
    monkeypatch.undo()
    om_h, b_h, d_h = src_copy.read(slice(0, 1), return_sharded=True, to_unit="Ry", include_odd=True)
    np.testing.assert_array_equal(np.asarray(om_h), np.asarray(ref.Omega))
    np.testing.assert_array_equal(np.asarray(b_h), np.asarray(ref.B))
    np.testing.assert_array_equal(np.asarray(d_h), np.asarray(ref.B_odd))
    # Original caller buffer still has the dirty NaN because consume=False copied it.
    assert np.isnan(np.asarray(collectives.restore_q_host_spill(om_sp))[0, 2, 0])

    # B) Read-only PJRT buffers with consume=True:
    #    - Clean inactive slots -> ZERO copy (same buffer object preserved!)
    #    - Dirty inactive slots -> safely copied & zeroed without ValueError!
    om_clean = np.asarray(ref.Omega)[0]
    b_clean = np.asarray(ref.B)[0]
    sp_om_ro = _make_qspill(om_clean, sh3)
    sp_b_ro = _make_qspill(b_clean, sh3)
    orig_ids = {}
    for q in range(nq):
        for dev in sp_om_ro.q_shards[q]:
            sp_om_ro.q_shards[q][dev].setflags(write=False)
            sp_b_ro.q_shards[q][dev].setflags(write=False)
            orig_ids[(q, dev)] = id(sp_om_ro.q_shards[q][dev])

    monkeypatch.setattr(collectives, "slice_host_spill", _forbid)
    monkeypatch.setattr(collectives, "write_q_host_slice", _forbid)
    src_ro_clean = MemoryPoleSource(
        sp_om_ro, sp_b_ro, None,
        n_mu_logical=n_mu, mesh_xy=mesh, provenance={"test": True},
        already_packed=True, active_mask=active_mask, consume=True, host_staged=True,
    )
    for q in range(nq):
        for dev, buf in src_ro_clean.Omega.q_shards[q].items():
            assert id(buf) == orig_ids[(q, dev)]

    # Dirty read-only buffer with consume=True -> copies and zeros without failing
    sp_om_ro_dirty = _make_qspill(om_dirty, sh3)
    sp_b_ro_dirty = _make_qspill(b_dirty, sh3)
    for q in range(nq):
        for dev in sp_om_ro_dirty.q_shards[q]:
            sp_om_ro_dirty.q_shards[q][dev].setflags(write=False)
            sp_b_ro_dirty.q_shards[q][dev].setflags(write=False)
    src_ro_dirty = MemoryPoleSource(
        sp_om_ro_dirty, sp_b_ro_dirty, None,
        n_mu_logical=n_mu, mesh_xy=mesh, provenance={"test": True},
        already_packed=True, active_mask=active_mask, consume=True, host_staged=True,
    )
    monkeypatch.undo()
    om_rd, b_rd, _ = src_ro_dirty.read(slice(0, 1), return_sharded=True, to_unit="Ry")
    np.testing.assert_array_equal(np.asarray(om_rd), np.asarray(ref.Omega))
    np.testing.assert_array_equal(np.asarray(b_rd), np.asarray(ref.B))

    # C) Logical n_mu masking (already_packed=False)
    om_log = np.abs(rng.normal(size=(nq, n_pad, n_pad))) + 0.5
    b_log = rng.normal(size=(nq, n_pad, n_pad)) + 1j * rng.normal(size=(nq, n_pad, n_pad))
    om_log[:, 9:, :] = np.nan  # outside logical n_mu=9
    monkeypatch.setattr(collectives, "slice_host_spill", _forbid)
    monkeypatch.setattr(collectives, "write_q_host_slice", _forbid)
    src_log = MemoryPoleSource(
        _make_qspill(om_log, sh3),
        _make_qspill(b_log, sh3),
        None,
        n_mu_logical=9, mesh_xy=mesh, provenance={"test": True},
        already_packed=False, consume=True, host_staged=True,
    )
    monkeypatch.undo()
    om_l_out, b_l_out, _ = src_log.read(slice(0, 1), return_sharded=True, to_unit="Ry")
    assert np.all(np.asarray(om_l_out)[:, :, 9:, :] == 0.0)
    assert np.all(np.asarray(om_l_out)[:, :, :, 9:] == 0.0)
    assert np.all(np.asarray(b_l_out)[:, :, 9:, :] == 0.0)

    # D) Refusal checks match refuse_bad_pole_fields identically!
    # Dormant pole (B == 0) with Omega == 0 is allowed:
    om_dorm = om_clean.copy()
    b_dorm = b_clean.copy()
    om_dorm[1, 0, 0] = 0.0
    b_dorm[1, 0, 0] = 0.0
    MemoryPoleSource(
        _make_qspill(om_dorm, sh3), _make_qspill(b_dorm, sh3), None,
        n_mu_logical=n_mu, mesh_xy=mesh, provenance={"test": True},
        already_packed=True, active_mask=active_mask, consume=True, host_staged=True,
    )

    # Active NaN in Omega -> ValueError
    om_nan = om_clean.copy()
    om_nan[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match=r"MemoryPoleSource\[host_staged, q=1\] refuses 1 non-finite"):
        MemoryPoleSource(
            _make_qspill(om_nan, sh3), _make_qspill(b_clean, sh3), None,
            n_mu_logical=n_mu, mesh_xy=mesh, provenance={"test": True},
            already_packed=True, active_mask=active_mask, consume=True, host_staged=True,
        )

    # Active Re Omega <= 0 on live pole -> ValueError
    om_neg = om_clean.copy()
    om_neg[2, 3, 4] = -0.1
    with pytest.raises(ValueError, match=r"MemoryPoleSource\[host_staged, q=2\] refuses 1 live poles with Re Omega <= 0 or Im Omega > 0"):
        MemoryPoleSource(
            _make_qspill(om_neg, sh3), _make_qspill(b_clean, sh3), None,
            n_mu_logical=n_mu, mesh_xy=mesh, provenance={"test": True},
            already_packed=True, active_mask=active_mask, consume=True, host_staged=True,
        )

    # Active Im Omega > 0 on complex live pole -> ValueError
    om_cplx = om_clean.astype(np.complex128) - 0.05j
    om_cplx[0, 1, 1] = 1.0 + 0.02j
    with pytest.raises(ValueError, match=r"MemoryPoleSource\[host_staged, q=0\] refuses 1 live poles with Re Omega <= 0 or Im Omega > 0"):
        MemoryPoleSource(
            _make_qspill(om_cplx, sh3), _make_qspill(b_clean, sh3), None,
            n_mu_logical=n_mu, mesh_xy=mesh, provenance={"test": True},
            already_packed=True, active_mask=active_mask, consume=True, host_staged=True,
        )


@pytest.mark.parametrize("complex_omega", [False, True])
@pytest.mark.parametrize("with_odd", [False, True])
def test_summarize_host_staged_cpu_parity_p4(monkeypatch, complex_omega, with_odd):
    from common import collectives
    from gw.mpa.sigma import (
        MemoryPoleSource,
        _augment_mpa_pole_summaries,
        _geometry_residue,
        _refuse_nonfinite_pole_slab,
    )
    from gw.mpa.sigma_windows import summarize_sigma_poles
    from gw.ppm_windows import branches_for_omega_grid

    mesh = _mesh4((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(24105 + int(complex_omega) * 10 + int(with_odd))

    nq, n_mu = 4, 12
    # Span shallow, intermediate, and deep pole regimes + some dormant zero poles!
    om_re = np.exp(rng.uniform(np.log(0.05), np.log(8.0), size=(nq, n_mu, n_mu)))
    if complex_omega:
        om_im = -rng.uniform(0.0, 0.4, size=(nq, n_mu, n_mu))
        om_np = om_re + 1j * om_im
    else:
        om_np = om_re
    b_np = rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))
    d_np = (
        rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))
        if with_odd else None
    )
    # Make some entries dormant (and for with_odd, test B + B_odd == 0 while B - B_odd != 0!)
    b_np[0, 0, :] = 0.0
    if d_np is not None:
        d_np[0, 0, :] = 0.0
        d_np[1, 2, 3] = -b_np[1, 2, 3]  # B + B_odd == 0, B - B_odd == 2*B != 0

    enk = np.linspace(-0.8, 1.2, 8).reshape(2, 4)
    occ = np.asarray([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    omega_grid = np.linspace(-1.5, 1.5, 9)
    occupied = occ > 0.5
    branches = branches_for_omega_grid(
        omega_grid, E_cond=enk, H_val=-enk, cond_mask=~occupied, val_mask=occupied)
    extra_edges = (0.35, 1.25, 100.0)  # include an edge above max(a) so deep is None!

    # Reference GPU/resident census
    om_dev = collectives.device_put_process_local(om_np[None], sh4)
    b_dev = collectives.device_put_process_local(b_np[None], sh4)
    d_dev = None if d_np is None else collectives.device_put_process_local(d_np[None], sh4)
    _refuse_nonfinite_pole_slab(0, om_dev, b_dev, d_dev)
    b_res_dev = _geometry_residue(b_dev, d_dev)
    ref_slab = summarize_sigma_poles(
        om_dev, b_res_dev, branches,
        regularization_width_ry=0.05, edge_factor=1.5, pole_offset=0,
    )
    ref_slab = _augment_mpa_pole_summaries(ref_slab, om_dev, b_res_dev, extra_edges)

    # Host-staged CPU census: forbid ANY slice_host_spill H2D!
    src = MemoryPoleSource(
        _make_qspill(om_np, sh3),
        _make_qspill(b_np, sh3),
        None if d_np is None else _make_qspill(d_np, sh3),
        n_mu_logical=n_mu, mesh_xy=mesh, provenance={"test": True},
        already_packed=True, active_mask=np.ones(n_mu, dtype=bool),
        consume=True, host_staged=True,
    )

    def _forbid_h2d(*_a, **_kw):
        raise AssertionError("H2D slice_host_spill forbidden during CPU summarize_host_staged")

    monkeypatch.setattr(collectives, "slice_host_spill", _forbid_h2d)
    got_slab = src.summarize_host_staged(
        branches, regularization_width_ry=0.05, edge_factor=1.5, extra_edges=extra_edges)

    assert len(got_slab) == 1 and got_slab[0][0] == 0
    ref_ev = ref_slab[0][1]
    got_ev = got_slab[0][1]
    assert set(got_ev.keys()) == set(ref_ev.keys())
    for k in ref_ev:
        assert got_ev[k] == ref_ev[k], f"Mismatch on selector {k}: got={got_ev[k]} vs ref={ref_ev[k]}"

    # Refusal parity if a host buffer becomes non-finite or non-causal
    dev0 = next(iter(src.Omega.q_shards[0]))
    saved = src.Omega.q_shards[0][dev0].copy()
    src.Omega.q_shards[0][dev0][0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite payload"):
        src.summarize_host_staged(branches, regularization_width_ry=0.05, edge_factor=1.5)
    src.Omega.q_shards[0][dev0] = saved
    # Set a live pole frequency <= 0
    src.Omega.q_shards[0][dev0][0, 1, 1] = -0.25
    src.B.q_shards[0][dev0][0, 1, 1] = 1.0 + 0.0j
    with pytest.raises(ValueError, match="unsupported live poles"):
        src.summarize_host_staged(branches, regularization_width_ry=0.05, edge_factor=1.5)


def test_hartree_releases_staging_and_clears_retained_sphere(monkeypatch):
    from common import collectives
    from gw import hartree

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, ("x", "y"), None, None))
    psi_dummy = collectives.device_put_process_local(
        np.ones((1, 4, 1, 4), dtype=np.complex128), sh)

    # Plant an unmatched retained entry in _RETAINED_OCCUPIED_PSI_G
    hartree.clear_retained_psi_G()
    hartree._RETAINED_OCCUPIED_PSI_G["entry"] = {"wfn_key": ("stale",), "spill": None}

    events: list[str] = []

    class _MockWfn:
        nelec = 2
        nbands = 4
        ngkmax = 4
        occupations_are_exact_integer = True
        physical_density_band_stop = 2
        nspinor = 1
        occupation_state_capacity = 2.0
        cell_volume = 10.0
        num_electrons = 4.0

        def load(self, **_kw):
            events.append("load")
            return psi_dummy

        def release_read_staging(self):
            events.append("release_read_staging")

        def box_index_dev(self, **_kw):
            # Stop right after step 1 staging/clearing so we verify ordering without full FFT!
            raise _EarlyStop()

    class _EarlyStop(Exception):
        pass

    sym = NS(nk_tot=1, active_symmetry_rows=(0,))
    meta = NS(nspinor=1, fft_grid=(2, 2, 2))

    monkeypatch.setattr(hartree, "star_wedge_kspec", lambda _w, _s: ("ibz", None, 1))
    monkeypatch.setattr(hartree, "_book_density_price", lambda **_kw: 0)
    import psp.dft_operators as _dft_ops
    monkeypatch.setattr(
        _dft_ops, "padded_gvectors",
        lambda _w, k=None: NS(gvecs=np.zeros((1, 4, 3), dtype=np.int32)),
    )

    try:
        with pytest.raises(_EarlyStop):
            hartree.direct_field_matrices(
                _MockWfn(), sym, meta, truncation_2d=False, nb=2, mesh=mesh)
        assert events == ["load", "release_read_staging"]
        assert "entry" not in hartree._RETAINED_OCCUPIED_PSI_G
    finally:
        hartree.clear_retained_psi_G()


def test_response_bank_streamed_moment_totals_cpu_room_guard(monkeypatch):
    from common import gpu_utils
    from file_io import slab_io
    from gw import response_bank
    import gw.w_isdf as _w_isdf
    from lxkit import memory as lx_memory

    mesh = _mesh4((2, 2))
    recorded_kinds: list[str] = []

    class _SpyStreamedBank:
        def __init__(self, _mesh, *, root, label, kind, n_out, q, segments, tile):
            recorded_kinds.append(kind)
            self.fits = False  # stop cleanly right after recording `kind`!

    monkeypatch.setattr(slab_io, "StreamedBank", _SpyStreamedBank)
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda: 1024 * 1024 * 1024)
    monkeypatch.setattr(
        response_bank, "response_weights",
        lambda _w, _m: (np.zeros((1, 2)), np.ones((1, 2)), np.zeros((1, 2)), 0.0, None),
    )
    monkeypatch.setattr(response_bank, "_stream_scratch", lambda *_a, **_kw: 0)
    monkeypatch.setattr(_w_isdf, "_w_solve_pref_scalar", lambda _m: 1.0)
    monkeypatch.setattr(
        response_bank, "stream_segments",
        lambda *_a, **_kw: ([(8, 8, 0)], (8, 8), None),
    )
    monkeypatch.setattr(response_bank, "stream_weights", lambda *_a, **_kw: None)

    meta = NS(
        tangential_capacity=NS(live_stages=(), room_bytes_per_rank=lambda _s: 0),
        _last_direct_stream=None,
        mu_basis=NS(n_packed=8),
    )
    wfns = NS()
    vertex = NS(n=8)

    # 1. Host RAM ample (1 GiB) but CPU memory.room(bucketed=False) tiny (128 B -> cap 64 B) -> kind="file"!
    monkeypatch.setattr(lx_memory, "room", lambda *, bucketed=True: 128)
    res_tight = response_bank.streamed_moment_totals(
        wfns, meta, mesh_xy=mesh, qids=(0,), width=1, ordered=False,
        vertex=vertex, root=None, execute=lambda *_a, **_kw: None,
        receipt={"correlation_count": 0},
    )
    assert res_tight is None
    assert recorded_kinds == ["file"]

    # 2. Both host RAM and CPU memory.room(bucketed=False) ample (1 GiB) -> kind="host"!
    monkeypatch.setattr(lx_memory, "room", lambda *, bucketed=True: 1024 * 1024 * 1024)
    res_ample = response_bank.streamed_moment_totals(
        wfns, meta, mesh_xy=mesh, qids=(0,), width=1, ordered=False,
        vertex=vertex, root=None, execute=lambda *_a, **_kw: None,
        receipt={"correlation_count": 0},
    )
    assert res_ample is None
    assert recorded_kinds == ["file", "host"]
