"""Wave 24A core primitives and surgical bug-fix unit tests on P=4 CPU:
- CPU zero-copy HostSpill (no 2x RAM copy/delete) vs accelerator copy+delete.
- QHostSpill per-q host staging (spill, allocate, write, slice, progressive release, restore).
- HeadResolver.bare_vc0() HeadCorrection.OFF guard.
- ppm_tau_kernel sigma_pass_bytes(face) zero phantom sum_bytes & per-row conj parity.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def test_host_spill_cpu_zero_copy_and_gpu_copy_delete(monkeypatch):
    from common import collectives

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2401)
    arr_np = rng.normal(size=(3, 8, 8)) + 1j * rng.normal(size=(3, 8, 8))

    # 1. CPU backend: spill_to_host is zero-copy (never deletes); restore_from_host(consume=False)
    #    returns a safe non-aliased copy (Wave 28E UAD guard), while consume=True is zero-copy.
    arr_cpu = collectives.device_put_process_local(arr_np, sh)
    ptrs_before = [s.data.unsafe_buffer_pointer() for s in arr_cpu.addressable_shards]
    spill_cpu = collectives.spill_to_host(arr_cpu)
    assert isinstance(spill_cpu, collectives.HostSpill)
    assert not arr_cpu.is_deleted()
    assert [buf.unsafe_buffer_pointer() for _, buf in spill_cpu.shards] == ptrs_before
    restored_copy = collectives.restore_from_host(spill_cpu, consume=False)
    np.testing.assert_array_equal(np.asarray(restored_copy), arr_np)
    restored_copy.delete()
    assert not arr_cpu.is_deleted()
    restored_cpu = collectives.restore_from_host(spill_cpu, consume=True)
    ptrs_after = [s.data.unsafe_buffer_pointer() for s in restored_cpu.addressable_shards]
    assert ptrs_before == ptrs_after
    np.testing.assert_array_equal(np.asarray(restored_cpu), arr_np)

    # 2. Accelerator path (simulated): copies to NumPy, deletes original, restores bit-exact.
    monkeypatch.setattr(collectives, "_is_cpu_array", lambda _a: False)
    arr_gpu = collectives.device_put_process_local(arr_np, sh)
    spill_gpu = collectives.spill_to_host(arr_gpu)
    assert arr_gpu.is_deleted()
    assert all(isinstance(buf, np.ndarray) for _, buf in spill_gpu.shards)
    restored_gpu = collectives.restore_from_host(spill_gpu, consume=True)
    assert len(spill_gpu.shards) == 0
    np.testing.assert_array_equal(np.asarray(restored_gpu), arr_np)


@pytest.mark.parametrize("shape", [(2, 2), (4, 1)])
def test_q_host_spill_roundtrip_and_progressive_release(shape):
    from common import collectives

    mesh = _mesh4(shape)
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2402)
    nq, mu = 5, 8
    arr_np = rng.normal(size=(nq, mu, mu)) + 1j * rng.normal(size=(nq, mu, mu))
    arr_dev = collectives.device_put_process_local(arr_np, sh)

    # spill_to_q_host pulls per-q slices and deletes device array
    qspill = collectives.spill_to_q_host(arr_dev)
    assert arr_dev.is_deleted()
    full_bytes = collectives.q_host_spill_nbytes(qspill)
    assert full_bytes == arr_np.nbytes

    # Single-q and multi-q slice_host_spill
    for q in range(nq):
        sl = collectives.slice_host_spill(qspill, q, q + 1)
        assert sl.shape == (1, mu, mu)
        assert sl.sharding == sh
        np.testing.assert_array_equal(np.asarray(sl), arr_np[q:q + 1])
    sl2 = collectives.slice_host_spill(qspill, 1, 4)
    np.testing.assert_array_equal(np.asarray(sl2), arr_np[1:4])

    # Progressive release shrinks live host bytes monotonically and raises on released slot
    collectives.release_q_slice(qspill, 0, 2)
    assert collectives.q_host_spill_nbytes(qspill) == arr_np[2:].nbytes
    with pytest.raises(RuntimeError, match="already released"):
        collectives.slice_host_spill(qspill, 0, 1)

    # allocate_q_host_spill + write_q_host_slice + restore_q_host_spill(consume=True)
    out_spill = collectives.allocate_q_host_spill((nq, mu, mu), np.complex128, sh)
    assert collectives.q_host_spill_nbytes(out_spill) == 0
    for q in range(nq):
        row = collectives.device_put_process_local(arr_np[q:q + 1], sh)
        collectives.write_q_host_slice(out_spill, q, row, delete=True)
        assert row.is_deleted()
    assert collectives.q_host_spill_nbytes(out_spill) == arr_np.nbytes
    restored = collectives.restore_q_host_spill(out_spill, consume=True)
    assert collectives.q_host_spill_nbytes(out_spill) == 0
    np.testing.assert_array_equal(np.asarray(restored), arr_np)

    # HostSpill slice_host_spill also works
    hs = collectives.spill_to_host(restored)
    np.testing.assert_array_equal(
        np.asarray(collectives.slice_host_spill(hs, 2, 4)), arr_np[2:4]
    )

    # Sharded leading q axis must be rejected
    bad_sh = NamedSharding(mesh, P("x", "y", None))
    with pytest.raises(ValueError, match="unsharded leading q axis"):
        collectives.allocate_q_host_spill((4, 8, 8), np.complex128, bad_sh)


def test_head_resolver_bare_vc0_respects_head_correction_off():
    from gw.gw_config import HeadCorrection
    from gw.head_correction import HeadResolver, HeadResponseKind

    resolver = HeadResolver.__new__(HeadResolver)
    resolver._policy = HeadCorrection.OFF
    resolver._cache = {}
    resolver._direct_cache = {}
    resolver._params = {}
    sample = resolver.bare_vc0()
    assert sample.response_kind is HeadResponseKind.OFF
    assert sample.vc0 == 0.0j
    assert sample.wcoul0 == 0.0j


def test_sigma_pass_bytes_face_has_zero_sum_copy():
    from gw.ppm_tau_kernel import sigma_pass_bytes

    common = dict(
        nk=9, n_parent=5, n_w=5, nb=20000, nb_sig=960, n_rmu=59648, ns=1,
        px=4, py=4, partner=1, static=False, R=139, passes=108,
        stores_rows_in_kernel=True, scratch=lambda _rows: 0, fused_w=True,
    )
    p_face = sigma_pass_bytes(**common, sum_layout="face")
    p_axis = sigma_pass_bytes(**common, sum_layout="axis")
    # Face mode borrows canonical psi_nmu directly (no nb-scaled full-F copy):
    # only nb_sig projection faces + tile row bytes.
    assert p_face["new"] < 5e9
    assert p_axis["new"] > 70e9


def test_gamma_only_slice_host_spill_cpu_delete_safe_and_qhost_checks():
    """Aud3 #5 & #15 + Aud1 H2: Gamma-only CPU slice_host_spill copy & QHostSpill checks."""
    from common.collectives import (
        allocate_q_host_spill,
        device_put_process_local,
        restore_from_host,
        restore_q_host_spill,
        slice_host_spill,
        spill_to_host,
        spill_to_q_host,
        write_q_host_slice,
    )

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2480)
    data_1q = (rng.normal(size=(1, 8, 8)) + 1j * rng.normal(size=(1, 8, 8))).astype(np.complex128)
    arr_1q = device_put_process_local(data_1q, face)
    sp = spill_to_host(arr_1q)
    # Aud3 #5: slicing [0:1] of a Gamma-only CPU HostSpill must return an independent copy.
    sl = slice_host_spill(sp, 0, 1)
    sl.delete()
    restored = restore_from_host(sp)
    np.testing.assert_allclose(np.asarray(restored), data_1q, rtol=0, atol=0)

    # Aud3 #15: write_q_host_slice validates dtype and sharding.
    qsp = allocate_q_host_spill((2, 8, 8), jnp.complex128, face)
    bad_dtype = device_put_process_local(np.zeros((1, 8, 8), dtype=np.float64), face)
    with pytest.raises(ValueError, match="dtype"):
        write_q_host_slice(qsp, 0, bad_dtype)
    bad_sh = device_put_process_local(
        np.zeros((1, 8, 8), dtype=np.complex128), NamedSharding(mesh, P()))
    with pytest.raises(ValueError, match="sharding"):
        write_q_host_slice(qsp, 0, bad_sh)

    # Aud1 H2: single-local-device restore_q_host_spill(consume=True) path.
    mesh1 = Mesh(np.array([jax.devices()[0]]).reshape(1, 1), ("x", "y"))
    face1 = NamedSharding(mesh1, P(None, "x", "y"))
    data_3q = (rng.normal(size=(3, 6, 6)) + 1j * rng.normal(size=(3, 6, 6))).astype(np.complex128)
    arr_3q = device_put_process_local(data_3q, face1)
    qsp1 = spill_to_q_host(arr_3q, delete=False)
    out_3q = restore_q_host_spill(qsp1, consume=True)
    assert all(slot is None for slot in qsp1.q_shards)
    np.testing.assert_allclose(np.asarray(out_3q), data_3q, rtol=0, atol=0)
