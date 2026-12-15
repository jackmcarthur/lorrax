"""Wave 32A Food Web 3 unit tests: canonical room/budget/cap/tile primitives and live fixes."""
from __future__ import annotations

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

MIB = 1 << 20
GIB = 1 << 30


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def test_snap_pow2_bucket_and_sub_octave():
    from lxkit import memory
    from isdf import zeta_mubatch as zm

    # Power-of-2 snapping {64 MiB .. 4 GiB}
    assert memory.snap_pow2_bucket(0) == 64 * MIB
    assert memory.snap_pow2_bucket(-100) == 64 * MIB
    assert memory.snap_pow2_bucket(float("nan")) == 64 * MIB
    assert memory.snap_pow2_bucket(float("inf")) == 4 * GIB
    assert memory.snap_pow2_bucket(100 * MIB) == 64 * MIB
    assert memory.snap_pow2_bucket(128 * MIB) == 128 * MIB
    assert memory.snap_pow2_bucket(307 * MIB) == 256 * MIB
    assert memory.snap_pow2_bucket(1.9 * GIB) == 1 * GIB
    assert memory.snap_pow2_bucket(3.9 * GIB) == 2 * GIB
    assert memory.snap_pow2_bucket(99 * GIB) == 4 * GIB

    # 1/8-octave snapping retains >= 87.5% and preserves exact _face_room values
    assert memory.snap_pow2_bucket(int(15.8 * GIB), floor=256 * MIB, ceil=1 << 50, sub_octave=8) == 15 * GIB
    assert memory.snap_pow2_bucket(int(14.5 * GIB), floor=256 * MIB, ceil=1 << 50, sub_octave=8) == 14 * GIB
    assert memory.snap_pow2_bucket(int(63.4 * GIB), floor=256 * MIB, ceil=1 << 50, sub_octave=8) == 60 * GIB
    assert zm._face_room(int(15.8 * GIB)) == 15 * GIB
    assert zm._face_room(int(14.5 * GIB)) == 14 * GIB
    assert zm._face_room(100 * MIB) == 100 * MIB
    for half_gib in range(2, 161):
        raw = int(half_gib * 0.5 * GIB)
        snapped = memory.snap_pow2_bucket(raw, floor=256 * MIB, ceil=1 << 50, sub_octave=8)
        assert int(0.875 * raw) <= snapped <= raw


def test_room_or_none_and_room_cap_bytes(monkeypatch):
    from distrib_la import RoomExhausted
    from lxkit import memory

    # Unconfigured run -> None (zero collectives)
    memory.reset(run=True)
    assert memory.room_or_none() is None
    assert memory.room_cap_bytes(0.10, floor=64 * MIB, ceil=2 * GIB) == 64 * MIB
    assert memory.room_cap_bytes(0.10, floor=64 * MIB, ceil=2 * GIB, default=512 * MIB) == 512 * MIB

    # Active budget -> reads room()
    memory.set_budget(20 * GIB)
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: 16 * GIB)
    assert memory.room_or_none(bucketed=False) == 16 * GIB
    assert memory.room_cap_bytes(0.10, floor=64 * MIB, ceil=2 * GIB) == 1 * GIB

    # RoomExhausted sentinel -> 0 (not None), room_cap_bytes -> floor
    ex = RoomExhausted("test_stage", 100, 100)
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: ex)
    assert memory.room_or_none() == 0
    assert memory.room_cap_bytes(0.10, floor=64 * MIB, ceil=2 * GIB, room_bytes=ex) == 64 * MIB

    # Never swallows unrelated RuntimeError
    def _boom(*, bucketed=True):
        raise RuntimeError("collective broken")

    monkeypatch.setattr(memory, "room", _boom)
    with pytest.raises(RuntimeError, match="collective broken"):
        memory.room_or_none()

    # Edge cases: <=0 -> floor, inf -> ceil, non-numeric -> default/floor, snap=False exact
    assert memory.room_cap_bytes(0.10, floor=64 * MIB, ceil=2 * GIB, room_bytes=0, default=512 * MIB) == 64 * MIB
    assert memory.room_cap_bytes(0.10, floor=64 * MIB, ceil=2 * GIB, room_bytes=float("inf")) == 2 * GIB
    assert memory.room_cap_bytes(0.10, floor=64 * MIB, ceil=2 * GIB, room_bytes=object(), default=256 * MIB) == 256 * MIB
    assert memory.room_cap_bytes(0.10, floor=256 * MIB, ceil=1 << 50, room_bytes=40e9, snap=False) == int(4e9)


def test_static_cap_bytes_compile_safe_and_tile_units(monkeypatch):
    from lxkit import memory
    from runtime import tiles

    # Poison memory.room() — static_cap_bytes must NEVER call it!
    def _forbid_room(*_a, **_kw):
        raise AssertionError("static_cap_bytes must never call memory.room()")

    monkeypatch.setattr(memory, "room", _forbid_room)
    memory.reset(run=True)
    assert tiles.static_cap_bytes(0.03, floor=512 * MIB, ceil=2 * GIB) == 512 * MIB

    memory.set_budget(64e9)
    assert tiles.static_cap_bytes(0.03, floor=512 * MIB, ceil=2 * GIB) == 1 * GIB
    memory.set_budget(140e9)
    assert tiles.static_cap_bytes(0.03, floor=512 * MIB, ceil=2 * GIB) == 2 * GIB

    # scaled_tile_bytes preserves exact unquantized contract and ignores ambient memory.run() for None/0
    assert tiles.scaled_tile_bytes(None) == tiles.TILE_BYTES
    assert tiles.scaled_tile_bytes(0) == tiles.TILE_BYTES
    assert tiles.scaled_tile_bytes(60 * GIB) == int(0.03 * 60 * GIB)

    # tile_units default + balanced + multiple + dynamic TILE_BYTES override
    assert tiles.tile_units(256 * MIB, 10) == 4
    assert tiles.tile_units(256 * MIB, 10, balanced=True) == 4   # ceil(10/3) = 4
    assert tiles.tile_units(200 * MIB, 10, cap_bytes=1 * GIB, balanced=False) == 5
    assert tiles.tile_units(180 * MIB, 10, cap_bytes=1 * GIB, balanced=True) == 5  # raw=5 -> 2 chunks of 5
    assert tiles.tile_units(170 * MIB, 10, cap_bytes=1 * GIB, balanced=True) == 5  # raw=6 -> 2 chunks of 5
    assert tiles.tile_units(100 * MIB, 25, cap_bytes=1 * GIB, balanced=True, multiple=4) == 12  # raw=10 -> 3 chunks -> 9 -> 12
    assert tiles.tile_units(100 * MIB, 7, cap_bytes=1 * GIB, balanced=True, multiple=8) == 7

    monkeypatch.setattr(tiles, "TILE_BYTES", 512 * MIB)
    assert tiles.tile_units(256 * MIB, 10) == 2


def test_refine_objective_rank_hbm_budget_respects_device_budget(monkeypatch):
    from centroid import refine_face as rf, refine_probes as rp
    from common import gpu_utils

    mesh = _mesh2x2()
    # refine_probes._rank_hbm_budget_bytes returns a positive agreed per-device budget,
    # and refine_face.card_bytes honors an explicit per-device limit.
    assert rp._rank_hbm_budget_bytes(mesh) > 0
    assert rf.card_bytes(mesh, limit=12e9) == 12e9
    monkeypatch.setattr(gpu_utils, "get_host_memory_total_gb", lambda: 48.0)
    assert rp._rank_hbm_budget_bytes(mesh) > 0


def test_downfold_zeta_g_chunk_is_pow2_bucketed():
    from gw import downfold_run

    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=0) == 256 * MIB
    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=4e9) == 256 * MIB
    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=6e9) == 512 * MIB
    assert downfold_run._effective_zeta_g_chunk_bytes(room_bytes=12e9) == 1 * GIB
    assert downfold_run._effective_zeta_g_chunk_bytes(chunk_bytes=4096, room_bytes=32e9) == 4096


def test_response_bank_defer_line_route_uses_plan_cap():
    from gw import response_bank as rb

    # 4N Fe 20x20x20: carry_per_sample = 1.85 GB <= 5.79 GB, but plan_cap * carry = 11.1 GB > 5.79 GB!
    assert rb._should_defer_line_route(
        p0=0, p1=6, carry_per_sample=int(1.85e9), room_bytes=int(5.79e9), plan_cap=6, streamable=True,
    ) is True
    # Fits on device: plan_cap * carry <= room -> do NOT defer!
    assert rb._should_defer_line_route(
        p0=0, p1=6, carry_per_sample=int(0.50e9), room_bytes=int(5.79e9), plan_cap=6, streamable=True,
    ) is False
    # Non-streamable or empty line window -> never defer!
    assert rb._should_defer_line_route(
        p0=0, p1=6, carry_per_sample=int(1.85e9), room_bytes=int(5.79e9), plan_cap=6, streamable=False,
    ) is False
    assert rb._should_defer_line_route(
        p0=6, p1=6, carry_per_sample=int(1.85e9), room_bytes=int(5.79e9), plan_cap=6, streamable=True,
    ) is False


def test_response_bank_staged_coulomb_bq_gt_1_retry_and_prefetch(monkeypatch, tmp_path):
    import distrib_la as dla
    from common import collectives
    from common import gpu_utils
    from gw import response_bank as rb
    from lxkit import memory

    mesh = _mesh2x2()
    nq, n = 6, 4
    rng = np.random.default_rng(3201)
    mats = []
    for _ in range(nq):
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        mats.append(a @ a.conj().T + 0.5 * np.eye(n))
    v_np = np.stack(mats, axis=0)

    face = NamedSharding(mesh, P(None, "x", "y"))
    v_dev = collectives.device_put_process_local(v_np, face)
    v_disk = collectives.allocate_q_disk_spill(
        (nq, n, n), np.complex128, face, scratch_dir=str(tmp_path), tag="w32a_v",
    )
    for q in range(nq):
        collectives.write_q_host_slice(v_disk, q, v_dev[q : q + 1], delete=False)
    v_disk.flush(agree=True)
    v_dev.delete()

    prefetched: list[int] = []
    orig_prefetch = v_disk.prefetch

    def _spy_prefetch(q_idx: int) -> None:
        prefetched.append(int(q_idx))
        orig_prefetch(q_idx)

    monkeypatch.setattr(v_disk, "prefetch", _spy_prefetch)

    # Inject one result-check ValueError on chunk 1 AND one custom LinalgFailed on chunk 2!
    class _FakeLinalgFailed(RuntimeError):
        pass

    monkeypatch.setattr(dla, "LinalgFailed", _FakeLinalgFailed, raising=False)
    calls: list[dict] = []
    orig_batched = dla.Plan.batched

    def _flaky_batched(self, *args, **kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise ValueError("GATE distrib_la_result_check: injected b_q>1 check failure")
        if len(calls) == 3:
            raise _FakeLinalgFailed("injected LinalgFailed on chunk 2")
        return orig_batched(self, *args, **kwargs)

    monkeypatch.setattr(dla.Plan, "batched", _flaky_batched)
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 64e9)
    monkeypatch.setattr("gw.w_dyson.staged_batch_q_width", lambda *a, **k: 4)

    op_key = "w32a_test_v_disk"
    rb._COULOMB_OPERATORS[op_key] = v_disk
    basis = SimpleNamespace(n_packed=n, n_logical=n, n_canonical=n)
    h_src = hi_src = None
    saved_run = dict(memory._RUN)
    try:
        memory.set_budget(64e9)
        h_src, hi_src, ranks = rb._coulomb_roots_staged_1q(
            None,
            basis,
            {"operator": op_key},
            "local",
            mesh,
            (0, nq),
            bank_io={"root": str(tmp_path), "_force_vacate_coulomb": False},
            need_inv=True,
            force_disk=False,
        )
        assert ranks == [n] * nq
        # Prefetch ran for all q rows across both b_q=4 chunks (0..3, then 4..5)
        assert sorted(set(prefetched)) == list(range(nq))
        # Both chunks failed once with _route=ROUTE_BATCH_RESHARD, then retried with donate=False!
        assert len(calls) == 4
        assert calls[0].get("_route") == dla.ROUTE_BATCH_RESHARD
        assert calls[1].get("donate") is False and "_route" not in calls[1]
        assert calls[2].get("_route") == dla.ROUTE_BATCH_RESHARD
        assert calls[3].get("donate") is False and "_route" not in calls[3]
        # Verify numerical reconstruction V = H^2 and H @ H^{-1} = I across all q!
        for q in range(nq):
            hq = np.asarray(h_src.read_1q(q, mesh))[0]
            hiq = np.asarray(hi_src.read_1q(q, mesh))[0]
            np.testing.assert_allclose(hq @ hq, v_np[q], rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(hq @ hiq, np.eye(n), rtol=1e-11, atol=1e-11)
    finally:
        rb._COULOMB_OPERATORS.pop(op_key, None)
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        if h_src is not None:
            h_src.release()
        if hi_src is not None:
            hi_src.release()
        collectives.release_host_spill(v_disk)
