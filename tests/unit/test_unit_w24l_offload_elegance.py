"""Wave 24L Part 2 unit tests: host-spill lifecycle helpers, unified 1-q Dyson,
runtime allocator_room parity, Stage 2/3 minimum comms, and Sigma K-slab ordering
& live-room accounting.
"""
from __future__ import annotations

import importlib
import logging
import types
from unittest.mock import patch

import runtime  # noqa: F401
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import collectives, timing

jax.config.update("jax_enable_x64", True)


def _mesh(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    want = int(shape[0]) * int(shape[1])
    if devs.size >= want:
        return Mesh(devs[:want].reshape(shape), ("x", "y"))
    return Mesh(devs[:1].reshape(1, 1), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. collectives.py host-spill lifecycle helpers (CPU + GPU-mocked paths)
# ---------------------------------------------------------------------------


def test_w24l_collectives_host_spill_helpers_cpu_and_gpu_mocked(monkeypatch):
    """Test is_host_spill, ensure_q_host_spill, restore_any_host_spill, release_host_spill."""
    mesh = _mesh((2, 2))
    nat = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(24100)
    raw = (rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))).astype(np.complex128)

    arr = collectives.device_put_process_local(raw, nat)
    hs_keep = collectives.spill_to_host(collectives.device_put_process_local(raw, nat))
    qs_orig = collectives.spill_to_q_host(collectives.device_put_process_local(raw, nat), delete=True)

    # 1a. is_host_spill
    assert collectives.is_host_spill(hs_keep) is True
    assert collectives.is_host_spill(qs_orig) is True
    assert collectives.is_host_spill(arr) is False
    assert collectives.is_host_spill(raw) is False
    assert collectives.is_host_spill(None) is False

    # 1b. ensure_q_host_spill: QHostSpill identity
    assert collectives.ensure_q_host_spill(qs_orig, consume=True) is qs_orig

    # 1c. ensure_q_host_spill: HostSpill -> QHostSpill purely on CPU (consume=False & True)
    qs_from_hs_keep = collectives.ensure_q_host_spill(hs_keep, consume=False)
    assert isinstance(qs_from_hs_keep, collectives.QHostSpill)
    assert len(hs_keep.shards) > 0, "consume=False must preserve HostSpill shards"
    rec = np.asarray(jax.device_get(collectives.restore_any_host_spill(qs_from_hs_keep, consume=True)))
    assert np.allclose(rec, raw, atol=0.0, rtol=0.0)
    assert collectives.q_host_spill_nbytes(qs_from_hs_keep) == 0

    # GPU-like HostSpill (NumPy shard payloads) with consume=True clears HostSpill shards
    np_shards = [(dev, np.array(np.asarray(buf), copy=True)) for dev, buf in hs_keep.shards]
    hs_consume = collectives.HostSpill(shape=hs_keep.shape, sharding=hs_keep.sharding, shards=np_shards)
    qs_from_hs_consume = collectives.ensure_q_host_spill(hs_consume, consume=True)
    assert isinstance(qs_from_hs_consume, collectives.QHostSpill)
    assert hs_consume.shards == [], "consume=True must clear HostSpill shards"
    rec2 = np.asarray(jax.device_get(collectives.restore_any_host_spill(qs_from_hs_consume, consume=False)))
    assert np.allclose(rec2, raw, atol=0.0, rtol=0.0)

    # 1d. ensure_q_host_spill: jax.Array with consume=False vs consume=True
    qs_from_arr_keep = collectives.ensure_q_host_spill(arr, consume=False)
    assert isinstance(qs_from_arr_keep, collectives.QHostSpill)
    assert not arr.is_deleted()
    qs_from_arr_del = collectives.ensure_q_host_spill(arr, consume=True)
    assert isinstance(qs_from_arr_del, collectives.QHostSpill)
    assert arr.is_deleted()

    # 1e. restore_any_host_spill: passthrough jax.Array, HostSpill, QHostSpill (CPU & GPU-mocked)
    live = collectives.device_put_process_local(raw, nat)
    assert collectives.restore_any_host_spill(live, consume=True) is live

    hs_res = collectives.restore_any_host_spill(hs_keep, consume=False)
    assert np.allclose(np.asarray(jax.device_get(hs_res)), raw, atol=0.0, rtol=0.0)
    assert len(hs_keep.shards) > 0

    # CPU QHostSpill delegates to restore_q_host_spill; GPU QHostSpill to streaming
    calls: list[tuple[str, bool]] = []
    orig_restore_q = collectives.restore_q_host_spill

    def _spy_restore_q(sp, *, consume=False):
        calls.append(("direct", bool(consume)))
        return orig_restore_q(sp, consume=consume)

    def _spy_restore_stream(sp, *, consume=False):
        calls.append(("streaming", bool(consume)))
        return "GPU_STREAMED_SENTINEL"

    monkeypatch.setattr(collectives, "restore_q_host_spill", _spy_restore_q)
    monkeypatch.setattr(collectives, "restore_q_host_spill_streaming", _spy_restore_stream)

    is_cpu_host = all(str(getattr(d, "platform", "")).lower() == "cpu" for d in jax.local_devices())
    out_host = collectives.restore_any_host_spill(qs_from_arr_keep, consume=False)
    if is_cpu_host:
        assert calls == [("direct", False)]
        assert np.allclose(np.asarray(jax.device_get(out_host)), raw, atol=0.0, rtol=0.0)
    else:
        assert calls == [("streaming", False)]
        assert out_host == "GPU_STREAMED_SENTINEL"

    # Explicit CPU-mocked QHostSpill always routes to restore_q_host_spill (even on GPU hosts)
    class _FakeCpuDev:
        platform = "cpu"
        id = 0

    fake_cpu = _FakeCpuDev()
    fake_cpu_spill = collectives.QHostSpill(
        shape=(2, 4, 4),
        dtype=np.dtype(np.complex128),
        sharding=nat,
        q_shards=[{fake_cpu: np.zeros((1, 2, 2), dtype=np.complex128)} for _ in range(2)],
    )
    calls.clear()
    monkeypatch.setattr(collectives, "restore_q_host_spill", lambda sp, *, consume=False: (calls.append(("direct", bool(consume))), "CPU_DIRECT_SENTINEL")[1])
    out_cpu_mock = collectives.restore_any_host_spill(fake_cpu_spill, consume=False)
    assert out_cpu_mock == "CPU_DIRECT_SENTINEL"
    assert calls == [("direct", False)]

    # GPU-mocked QHostSpill routes explicitly to restore_q_host_spill_streaming
    class _FakeGpuDev:
        platform = "gpu"
        id = 0

    fake_gpu = _FakeGpuDev()
    fake_gpu_spill = collectives.QHostSpill(
        shape=(2, 4, 4),
        dtype=np.dtype(np.complex128),
        sharding=nat,
        q_shards=[{fake_gpu: np.zeros((1, 2, 2), dtype=np.complex128)} for _ in range(2)],
    )
    calls.clear()
    out_gpu = collectives.restore_any_host_spill(fake_gpu_spill, consume=True)
    assert out_gpu == "GPU_STREAMED_SENTINEL"
    assert calls == [("streaming", True)]

    monkeypatch.undo()

    # 1f. release_host_spill: QHostSpill, HostSpill, live/deleted jax.Array, None
    collectives.release_host_spill(None)
    collectives.release_host_spill(qs_from_arr_del)
    assert collectives.q_host_spill_nbytes(qs_from_arr_del) == 0
    assert all(slot is None for slot in qs_from_arr_del.q_shards)

    collectives.release_host_spill(hs_keep)
    assert hs_keep.shards == []

    assert not live.is_deleted()
    collectives.release_host_spill(live)
    assert live.is_deleted()
    # Second release on already-deleted jax.Array is a safe no-op.
    collectives.release_host_spill(live)
    collectives.release_host_spill(qs_orig)
    collectives.release_host_spill(qs_from_hs_consume)
    collectives.release_host_spill(qs_from_arr_keep)


# ---------------------------------------------------------------------------
# 2. Unified _run_1q_host_staged_dyson & v_slice_fn (zero per-q route setup)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["local", "distributed"])
def test_w24l_unified_1q_dyson_v_flat_and_v_slice_fn_and_cleanup(monkeypatch, solver):
    """Unified _run_1q_host_staged_dyson handles V_flat, v_slice_fn, timers, progress, and errors."""
    from gw import w_isdf
    from gw.w_isdf import solve_w
    from runtime.padding import padded_mu_axis

    mesh = _mesh((2, 2))
    nat = NamedSharding(mesh, P(None, "x", "y"))
    n_q, n_mu = 4, 8
    rng = np.random.default_rng(24200 + (0 if solver == "local" else 1))
    V_np = np.zeros((n_q, n_mu, n_mu), dtype=np.complex128)
    chi_np = np.zeros((n_q, n_mu, n_mu), dtype=np.complex128)
    for q in range(n_q):
        a = rng.normal(size=(n_mu, n_mu)) + 1j * rng.normal(size=(n_mu, n_mu))
        V_np[q] = 0.05 * (a @ a.conj().T) + np.eye(n_mu)
        b = rng.normal(size=(n_mu, n_mu)) + 1j * rng.normal(size=(n_mu, n_mu))
        chi_np[q] = -0.02 * (b @ b.conj().T)

    axis = padded_mu_axis(n_mu, mesh)
    V_dev = collectives.device_put_process_local(V_np, nat)
    W_ref = np.asarray(jax.device_get(
        solve_w(V_dev, collectives.device_put_process_local(chi_np, nat), None, mesh,
                dyson_solver="local", pref=1.0, axis=axis)
    ))

    if solver == "distributed":
        _dla_plan = importlib.import_module("distrib_la.plan")
        _orig_resolve = _dla_plan.resolve_backend

        def _resolve_native2d(op, requested, mesh_xy, **kw):
            if op == "solve_lu" and str(requested).strip().lower() in ("distributed", "scalapack"):
                return _orig_resolve(op, "native2d", mesh_xy, **kw)
            return _orig_resolve(op, requested, mesh_xy, **kw)

        monkeypatch.setattr(_dla_plan, "resolve_backend", _resolve_native2d)
        w_isdf._w_solve_cache.clear()

    # Count route-plan evaluations during a 4-q v_slice_fn solve -> must be ONCE!
    route_calls: list[int] = []
    orig_route_plan = w_isdf._dyson_route_plan

    def _spy_route_plan(*args, **kwargs):
        route_calls.append(1)
        return orig_route_plan(*args, **kwargs)

    monkeypatch.setattr("gw.w_dyson._dyson_route_plan", _spy_route_plan)

    captured: list[tuple[str, dict]] = []

    class _Cap(logging.Handler):
        def emit(self, record):
            captured.append((record.getMessage(), dict(getattr(record, "lorrax", {}) or {})))

    plog = logging.getLogger("lorrax.progress")
    prev_level = plog.level
    plog.setLevel(logging.INFO)
    h = _Cap()
    plog.addHandler(h)
    try:
        # 2a. V_flat QHostSpill with release_v=True and release_chi=True
        V_sp = collectives.spill_to_q_host(V_dev, delete=False)
        chi_sp = collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, nat), delete=True)
        route_calls.clear()
        timing.reset()
        with timing.section("W.exec"):
            W_flat = solve_w(
                V_sp, chi_sp, None, mesh, dyson_solver=solver, pref=1.0, axis=axis,
                release_v=True, release_chi=True, write_output=True, host_staged_tier=2,
                progress_title=f"W flat ({solver})",
            )
        assert len(route_calls) == 1
        assert collectives.q_host_spill_nbytes(V_sp) == 0, "release_v=True must free V_sp slots"
        assert collectives.q_host_spill_nbytes(chi_sp) == 0, "release_chi=True must free chi_sp slots"
        W_flat_np = np.asarray(jax.device_get(collectives.restore_any_host_spill(W_flat, consume=True)))
        assert np.allclose(W_flat_np, W_ref, atol=1e-12, rtol=1e-12)

        # 2b. v_slice_fn path (models HL-PPM full-BZ 1-q unfolded V_q) -> 1 route setup for all 4 q!
        V_sp2 = collectives.spill_to_q_host(V_dev, delete=False)
        chi_sp2 = collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, nat), delete=True)
        seen_qs: list[int] = []
        solved_qs: list[int] = []

        def _v_slice(q: int):
            seen_qs.append(int(q))
            return collectives.slice_host_spill(V_sp2, q, q + 1)

        def _on_q(q: int, W_c):
            solved_qs.append(int(q))
            return W_c

        route_calls.clear()
        captured.clear()
        timing.reset()
        with timing.section("W.exec"):
            W_fn = solve_w(
                None, chi_sp2, None, mesh, dyson_solver=solver, pref=1.0, axis=axis,
                v_slice_fn=_v_slice, on_q_solved=_on_q,
                release_chi=True, write_output=True, host_staged_tier=2,
                progress_title=f"W v_slice_fn ({solver})",
            )
        assert len(route_calls) == 1, f"v_slice_fn must configure route ONCE, got {len(route_calls)}"
        assert seen_qs == [0, 1, 2, 3] and solved_qs == [0, 1, 2, 3]
        assert collectives.q_host_spill_nbytes(chi_sp2) == 0
        W_fn_np = np.asarray(jax.device_get(collectives.restore_any_host_spill(W_fn, consume=True)))
        assert np.allclose(W_fn_np, W_ref, atol=1e-12, rtol=1e-12)
        names = {r["name"] for r in timing.records()}
        assert {"W.exec", "dyson.1q_h2d", "dyson.1q_solve", "dyson.1q_d2h"}.issubset(names)
        phases = [extra.get("phase") for _, extra in captured]
        assert phases[0] == "start" and phases[-1] == "finish" and phases.count("bar") == n_q

        # 2c. Exception cleanup: GPU intermediates deleted and writer discarded
        chi_sp3 = collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, nat), delete=True)
        discarded = [False]
        created_v_slices: list = []

        class _TrackWriter(collectives.AsyncQHostWriter):
            def discard(self):
                discarded[0] = True
                return super().discard()

        def _v_slice_track(q: int):
            arr_q = collectives.slice_host_spill(V_sp2, q, q + 1)
            created_v_slices.append(arr_q)
            return arr_q

        def _boom(q: int, W_c):
            if q == 1:
                raise RuntimeError("injected on_q_solved failure")
            return W_c

        with pytest.raises(RuntimeError, match="injected on_q_solved failure"):
            solve_w(
                None, chi_sp3, None, mesh, dyson_solver=solver, pref=1.0, axis=axis,
                v_slice_fn=_v_slice_track, on_q_solved=_boom,
                release_chi=True, write_output=True, host_staged_tier=2,
                async_writer=_TrackWriter(),
            )
        assert discarded[0] is True, "AsyncQHostWriter must be discarded on exception"
        assert all(a.is_deleted() for a in created_v_slices), "v_slice_fn GPU arrays must be cleaned up"
        collectives.release_host_spill(V_sp2)
        collectives.release_host_spill(chi_sp3)
    finally:
        plog.removeHandler(h)
        plog.setLevel(prev_level)
        w_isdf._w_solve_cache.clear()
        timing.reset()


# ---------------------------------------------------------------------------
# 3. Runtime allocator_room parity in screening_host_staging_plan_for_run
# ---------------------------------------------------------------------------


def test_w24l_screening_host_staging_plan_for_run_allocator_room_parity(monkeypatch):
    """screening_host_staging_plan_for_run passes exact budget - 2*QM - F allocator_room."""
    from gw import screening, w_isdf
    from gw.gw_config import ComputeMode
    from lxkit import memory as _mem

    mesh = _mesh((2, 2))
    ranks = int(mesh.size)
    n_q, n_mu = 5, 1600
    F_bytes = 2.0e9
    budget = 22.0e9
    qm_bytes = 16.0 * n_q * n_mu * n_mu / ranks

    seen_qc: list[dict] = []
    seen_rm: list[dict] = []
    orig_qc = w_isdf.dyson_q_chunk
    orig_rm = w_isdf.dyson_room

    def _spy_qc(*args, **kwargs):
        seen_qc.append(dict(kwargs))
        return orig_qc(*args, **kwargs)

    def _spy_rm(*args, **kwargs):
        seen_rm.append(dict(kwargs))
        return orig_rm(*args, **kwargs)

    monkeypatch.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr("gw.w_dyson.dyson_q_chunk", _spy_qc)
    monkeypatch.setattr("gw.w_dyson.dyson_room", _spy_rm)
    monkeypatch.setattr("gw.w_dyson.dyson_contexts", lambda _p="CUDA": _mem.Term(fixed=0.0))
    monkeypatch.setattr("gw.w_dyson.dyson_lu_workspace", lambda *a, **k: _mem.Term(fixed=0.0))
    monkeypatch.setattr(screening, "_wfns_face_bytes_per_rank", lambda *a, **k: F_bytes)
    monkeypatch.setattr(_mem, "run", lambda: {"second_context": 0.0})

    cfg = types.SimpleNamespace(
        write_restart_tensors=True,
        bispinor=False,
        screening=types.SimpleNamespace(diagrams="w_rpa", source="compute"),
    )
    meta = types.SimpleNamespace(n_rmu=n_mu, nk_tot=n_q, nb_sigma=16, nspinor=1)
    v_stub = types.SimpleNamespace(shape=(n_q, n_mu, n_mu))
    sym = types.SimpleNamespace(trs_allowed=True, q_irr_full_idx=np.arange(n_q))

    screening.screening_host_staging_plan_for_run(
        ComputeMode.GN_PPM, cfg, meta, mesh,
        V_q=v_stub, sym=sym, budget_bytes=budget,
    )
    exp_res = max(0.0, budget - 2.0 * qm_bytes - F_bytes)
    exp_t2 = max(0.0, budget - F_bytes)
    assert len(seen_qc) == 1
    assert seen_qc[0]["allocator_room"] == pytest.approx(exp_res)
    if ranks > 1:
        assert len(seen_rm) == 2
        assert seen_rm[0]["allocator_room"] == pytest.approx(exp_res)
        assert seen_rm[1]["allocator_room"] == pytest.approx(exp_t2)


# ---------------------------------------------------------------------------
# 4. choose_sigma_pole_slabs (MoS2 4x4@5.5GB, 8x8@22.0GB, 8x8@63.4GB) & ordering
# ---------------------------------------------------------------------------


def test_w24l_choose_sigma_pole_slabs_mos2_operating_points_and_live_room():
    """Verify real unmocked sigma_pass_bytes on MoS2 4x4@5.5GB, 8x8@22.0GB, & 8x8@63.4GB."""
    from gw.mpa.sigma import choose_sigma_pole_slabs

    mesh_4 = _mesh((2, 2))
    # Build lightweight stub mesh for 16-rank (4x4) pricing checks
    mesh_16 = types.SimpleNamespace(size=16, shape={"x": 4, "y": 4})

    def _run_case(
        *, mesh_xy, n_rmu, nb, nb_sig, n_q_pole, F_bytes, budget,
        live_room_bytes=None, poles_on_host=True,
    ):
        px = int(mesh_xy.shape["x"])
        captured_k: list[int] = []
        stub_tables = types.SimpleNamespace(
            lsrc=np.zeros((1, 1), dtype=np.int32), n_parent=5,
        )
        stub_kunf = types.SimpleNamespace(
            n_parent=5,
            unfold_load_tables=lambda: stub_tables,
            has_antiunitary=True,
            sym=types.SimpleNamespace(trs_allowed=True),
        )

        class _StubWedge:
            def load_tables(self, _m):
                return stub_tables

        def _fake_plan(**kw):
            captured_k.append(int(kw["target_slabs"]))
            return types.SimpleNamespace(n_slabs=int(kw["target_slabs"]))

        with (
            patch("distrib_la.mesh_platform", return_value="CUDA"),
            patch("dataclasses.replace", return_value=_StubWedge()),
            patch("gw.greens_function_kernel.has_antiunitary_rows", return_value=True),
            patch("common.fft_helpers.kconv_backend", return_value="mathdx"),
            patch("ffi.fft.rocm_kbox_target", return_value=None),
            patch("ffi.fft._optin_smem_bytes", return_value=164 * 1024),
            patch("gw.subtile_stream.orbit_cuts", return_value=list(range(0, n_rmu // px + 1))),
            patch("gw.ppm_tau_kernel.plan_sigma_pole_slabs", side_effect=_fake_plan),
        ):
            res = choose_sigma_pole_slabs(
                mesh_xy=mesh_xy,
                kgrid=(3, 3, 1),
                k_unfold_plan=stub_kunf,
                q_wedge=_StubWedge(),
                face_shape=(5, nb, n_rmu, 1),
                face_band_extent=nb_sig,
                n_q_pole=n_q_pole,
                n_p_batch=1,
                has_odd=False,
                omega_is_complex=False,
                F_bytes=F_bytes,
                budget_bytes=budget,
                live_room_bytes=live_room_bytes,
                poles_on_host=poles_on_host,
            )
        return res, captured_k

    # Case 1: MoS2 4x4 @ 5.5 GB (unmocked sigma_pass_bytes ~1.318 GB, poles=3.817 GB, live=0.76 GB)
    # 3.817 + 1.318 = 5.135 GB > 4.74 GB -> K=2 slabs (2.06 GB poles, letting prepare_green_operands
    # stay in "axis" layout at 5.33 GB peak instead of forcing "face"!).
    res_4x4, k_4x4 = _run_case(
        mesh_xy=mesh_4, n_rmu=11280, nb=1264, nb_sig=304, n_q_pole=5,
        F_bytes=0.708e9, budget=5.5e9,
        live_room_bytes=5.5e9 - 0.76e9, poles_on_host=True,
    )
    assert res_4x4 is not None and k_4x4 == [2], f"MoS2 4x4 @ 5.5 GB must pick K=2, got {k_4x4}"

    # Case 2a: MoS2 4x4 @ 6.2 GB (Wave 30F gate_1x1 = min(0.90*room, 0.84*budget - effective_live)
    # = min(4.896, 4.448) = 4.448 GB < 5.136 GB -> triggers K=2 to preserve 84% headroom!).
    res_4x4_tight, k_4x4_tight = _run_case(
        mesh_xy=mesh_4, n_rmu=11280, nb=1264, nb_sig=304, n_q_pole=5,
        F_bytes=0.708e9, budget=6.2e9,
        live_room_bytes=6.2e9 - 0.76e9, poles_on_host=True,
    )
    assert res_4x4_tight is not None and k_4x4_tight == [2], (
        f"MoS2 4x4 @ 6.2 GB must pick K=2 under Wave 30F 0.84*budget headroom gate, got {k_4x4_tight}"
    )

    # Case 2b: MoS2 4x4 @ 7.2 GB (Wave 34 warm-cache invariant: static budget without
    # unbucketed live_room_bytes gives gate_1x1 = min(0.90*(7.20-0.708), 0.85*7.20-0.708)
    # = 5.412 GB >= 5.136 GB -> MUST keep K=1; double-counting F_bytes=0.708 GB would push
    # need to 5.844 GB > 5.412 GB! Meanwhile passing live_room_bytes=6.44e9 quantizes down
    # via memory.bucket to 5 GiB = 5.369 GB -> gate_1x1 = 4.289 GB < 5.136 GB -> K=2).
    res_4x4_fit, k_4x4_fit = _run_case(
        mesh_xy=mesh_4, n_rmu=11280, nb=1264, nb_sig=304, n_q_pole=5,
        F_bytes=0.708e9, budget=7.2e9,
        live_room_bytes=None, poles_on_host=True,
    )
    assert res_4x4_fit is None and k_4x4_fit == [], (
        f"MoS2 4x4 @ 7.2 GB must keep K=1 without double-counting green_face, got {k_4x4_fit}"
    )
    res_4x4_bucket, k_4x4_bucket = _run_case(
        mesh_xy=mesh_4, n_rmu=11280, nb=1264, nb_sig=304, n_q_pole=5,
        F_bytes=0.708e9, budget=7.2e9,
        live_room_bytes=7.2e9 - 0.76e9, poles_on_host=True,
    )
    assert res_4x4_bucket is not None and k_4x4_bucket == [2], (
        f"MoS2 4x4 @ 7.2 GB with live_room_bytes=6.44 GB quantized to 5 GiB must pick K=2, got {k_4x4_bucket}"
    )

    # Case 3: MoS2 8x8 @ 22.0 GB (unmocked sigma_pass_bytes ~3.263 GB, poles=15.269 GB, live=3.50 GB)
    # live_room=18.50 GB; 15.269 + 3.263 = 18.532 GB > 18.50 GB -> MUST trigger K=2!
    res_8x8_22, k_8x8_22 = _run_case(
        mesh_xy=mesh_16, n_rmu=45120, nb=5057, nb_sig=1216, n_q_pole=5,
        F_bytes=2.83e9, budget=22.0e9,
        live_room_bytes=22.0e9 - 3.50e9, poles_on_host=True,
    )
    assert res_8x8_22 is not None and k_8x8_22 == [2], (
        f"MoS2 8x8 @ 22.0 GB (unmocked sigma_pass_bytes) must pick K=2, got {k_8x8_22}"
    )

    # Case 4: MoS2 8x8 @ 63.4 GB -> MUST pick K=1 (None, allowing 'axis' layout)!
    res_8x8_big, k_8x8_big = _run_case(
        mesh_xy=mesh_16, n_rmu=45120, nb=5057, nb_sig=1216, n_q_pole=5,
        F_bytes=2.83e9, budget=63.4e9,
        live_room_bytes=63.4e9 - 3.50e9, poles_on_host=True,
    )
    assert res_8x8_big is None and k_8x8_big == [], f"MoS2 8x8 @ 63.4 GB must keep K=1, got {k_8x8_big}"

    # Case 5: Wave 34 warm-cache invariant — when budget_bytes=None and live_room_bytes=None,
    # choose_sigma_pole_slabs uses static device_budget_bytes() and NEVER queries unbucketed
    # memory.room(bucketed=False), while still selecting K=2 at MoS2 8x8 @ 22.0 GB.
    captured_auto: list[int] = []
    stub_tables = types.SimpleNamespace(lsrc=np.zeros((1, 1), dtype=np.int32), n_parent=5)
    stub_kunf = types.SimpleNamespace(
        n_parent=5,
        unfold_load_tables=lambda: stub_tables,
        has_antiunitary=True,
        sym=types.SimpleNamespace(trs_allowed=True),
    )

    class _StubWedge:
        def load_tables(self, _m):
            return stub_tables
    with (
        patch("distrib_la.mesh_platform", return_value="CUDA"),
        patch("common.gpu_utils.device_budget_bytes", return_value=22.0e9),
        patch("lxkit.memory.run", return_value={"budget": 22.0e9}),
        patch("lxkit.memory.room", return_value=int(22.0e9 - 3.5e9)) as mock_room,
        patch("dataclasses.replace", return_value=_StubWedge()),
        patch("gw.greens_function_kernel.has_antiunitary_rows", return_value=False),
        patch("common.fft_helpers.kconv_backend", return_value="mathdx"),
        patch("ffi.fft.rocm_kbox_target", return_value=None),
        patch("gw.ppm_tau_kernel.sigma_row_plan", return_value=(225, [(0, 0, 225)])),
        patch("gw.ppm_tau_kernel.sigma_pass_bytes", return_value={"new": 3.34e9}),
        patch("gw.ppm_tau_kernel.plan_sigma_pole_slabs",
              side_effect=lambda **kw: captured_auto.append(int(kw["target_slabs"])) or types.SimpleNamespace(n_slabs=int(kw["target_slabs"]))),
    ):
        res_auto = choose_sigma_pole_slabs(
            mesh_xy=mesh_16, kgrid=(3, 3, 1), k_unfold_plan=stub_kunf, q_wedge=_StubWedge(),
            face_shape=(5, 5057, 45120, 1), face_band_extent=1216,
            n_q_pole=5, n_p_batch=1, has_odd=False, omega_is_complex=False,
            F_bytes=2.83e9, poles_on_host=True,
        )
    assert not mock_room.called and res_auto is not None and captured_auto == [2]


def test_w24l_sigma_kslab_ordering_and_admit_driven_layout():
    """Verify AST/source contract + ordering: slab_plan runs before _compiled_green_placement
    and prepare_green_operands, and prepare_green_operands is NOT forced to 'face' when
    slab_plan is set (so K=2 on 4x4@5.5GB can stay in fast 'axis' layout when it fits!)."""
    import inspect
    from gw.mpa import sigma as mpa_sigma

    src = inspect.getsource(mpa_sigma._integrate_sigma_batches)
    pos_choose = src.index("choose_sigma_pole_slabs(")
    pos_ahead = src.index("_compiled_green_placement(")
    pos_prepare = src.index("prepare_green_operands(")
    assert pos_choose < pos_ahead < pos_prepare, (
        "choose_sigma_pole_slabs must run BEFORE _compiled_green_placement and prepare_green_operands"
    )
    assert "_force_layout=" not in src


# ---------------------------------------------------------------------------
# 5. Stage 2/3 minimum comms: MemoryPoleSource 2-int fast-path, fused gather,
#    minimax_screening agreed_chunk, ppm_sigma submesh guard & cached put
# ---------------------------------------------------------------------------


def test_w24l_memory_pole_source_2int_fast_path_and_fused_summarize(monkeypatch):
    """MemoryPoleSource.__init__ gathers 2 int64s on clean path (full nq only on error);
    summarize_host_staged fuses counts + selector bounds into ONE all_gather_processes."""
    from gw.mpa.sigma import MemoryPoleSource, branches_for_omega_grid

    mesh = _mesh((2, 2))
    nat = NamedSharding(mesh, P(None, "x", "y"))
    nq, n_mu = 16, 4
    rng = np.random.default_rng(24500)
    om_np = rng.uniform(0.5, 2.0, size=(nq, n_mu, n_mu)).astype(np.float64)
    b_np = (rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))).astype(np.complex128)

    om_sp = collectives.spill_to_q_host(collectives.device_put_process_local(om_np, nat), delete=True)
    b_sp = collectives.spill_to_q_host(collectives.device_put_process_local(b_np, nat), delete=True)

    gather_shapes: list[tuple[tuple[int, ...], str]] = []
    orig_gather = collectives.all_gather_processes

    def _spy_gather(x, *, tiled: bool = False):
        arr = np.asarray(x)
        gather_shapes.append((tuple(arr.shape), str(arr.dtype)))
        return orig_gather(x, tiled=tiled)

    monkeypatch.setattr(collectives, "all_gather_processes", _spy_gather)

    # 5a. Clean MemoryPoleSource.__init__: ONE 2-element int64 gather (16 B), NOT (nq, 2)!
    src = MemoryPoleSource(
        om_sp, b_sp, n_mu_logical=n_mu, mesh_xy=mesh, provenance={},
        consume=False, host_staged=True,
    )
    assert gather_shapes == [((2,), "int64")], (
        f"Clean host-staged MemoryPoleSource must do ONE (2,) int64 gather, got {gather_shapes}"
    )

    # 5b. summarize_host_staged: ONE fused gather (counts + selector bounds), NOT two!
    gather_shapes.clear()
    enk = np.linspace(-0.8, 1.2, 8).reshape(2, 4)
    occ = np.asarray([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    occupied = occ > 0.5
    branches = branches_for_omega_grid(
        np.linspace(-1.5, 1.5, 9), E_cond=enk, H_val=-enk,
        cond_mask=~occupied, val_mask=occupied,
    )
    summaries = src.summarize_host_staged(
        branches, regularization_width_ry=0.05, edge_factor=1.5,
    )
    assert len(gather_shapes) == 1, (
        f"summarize_host_staged must issue ONE fused gather, got {gather_shapes}"
    )
    assert len(summaries) == 1 and summaries[0][0] == 0
    assert any(v is not None for v in summaries[0][1].values())
    src.release()

    # 5c. Error path in MemoryPoleSource.__init__: gathers (2,) first, then (nq, 2) to report exact q!
    om_bad = om_np.copy()
    om_bad[11, 0, 0] = -1.0
    om_bad_sp = collectives.spill_to_q_host(collectives.device_put_process_local(om_bad, nat), delete=True)
    gather_shapes.clear()
    with pytest.raises(ValueError, match=r"MemoryPoleSource\[host_staged, q=11\] refuses 1 live poles"):
        MemoryPoleSource(
            om_bad_sp, b_sp, n_mu_logical=n_mu, mesh_xy=mesh, provenance={},
            consume=True, host_staged=True,
        )
    assert gather_shapes == [((2,), "int64"), ((nq, 2), "int64")], (
        f"Error path must gather (2,) then (nq, 2), got {gather_shapes}"
    )

    # 5d. Error path in summarize_host_staged (fused gather still catches non-finite payload)
    om_nan = om_np.copy()
    om_nan[3, 1, 1] = np.nan
    om_nan_sp = collectives.spill_to_q_host(collectives.device_put_process_local(om_nan, nat), delete=True)
    # Bypass __init__ validation to test summarize_host_staged directly
    src_err = MemoryPoleSource(
        om_sp, b_sp, n_mu_logical=n_mu, mesh_xy=mesh, provenance={},
        consume=False, host_staged=True,
    )
    src_err.Omega = om_nan_sp
    gather_shapes.clear()
    with pytest.raises(ValueError, match="non-finite payload"):
        src_err.summarize_host_staged(
            branches, regularization_width_ry=0.01, edge_factor=2.0,
        )
    assert len(gather_shapes) == 1, f"Fused error path must still be 1 gather, got {gather_shapes}"
    src_err.release()
    collectives.release_host_spill(om_sp)
    collectives.release_host_spill(b_sp)


def test_w24l_ppm_sigma_submesh_guard_and_minimax_single_agreed_chunk():
    """Verify ppm_sigma submesh guard + cached put and minimax_screening single agreed_chunk."""
    import inspect
    from gw import minimax_screening, ppm_sigma

    ppm_src = inspect.getsource(ppm_sigma.compute_sigma_c_ppm_omega_grid)
    assert "_InvalidStaticSubtileSource(" in ppm_src
    assert "_coll.process_count() <= 1" in ppm_src
    assert "int(mesh_xy.devices.size) == int(jax.device_count())" in ppm_src
    sub_src = inspect.getsource(ppm_sigma._InvalidStaticSubtileSource)
    assert "device_put_process_local_cached(np.int32(q_dst), rep0)" in sub_src

    mm_src = inspect.getsource(minimax_screening.fit_gn_ppm_from_wc_pair)
    assert "agreed_chunks(" not in mm_src
    assert "need = -agreed_chunk(-compiled_new_bytes(program))" in mm_src
