"""Wave 35 unit tests:
- P0-1: Pure deterministic ctx_key emission via record_traced_contexts() / ensure_traced_contexts(),
  decoupled from live 3.6 GB cuSOLVERMp / MPI mesh context bootstrap across checked_program,
  compiled_price, precompile_charge_factor_ahead (nq=1 and nq=64), workspace_bytes_per_rank,
  lu_workspace_query, and provider_contexts.
- P0-2 & P0-3: NiO T2 (budget=4.5 GB, n_mu=2116, nq=64, P=4, CUDA) preflight memory plan
  routing BOTH coulomb_sqrt and sample_dyson to local-batch with peak < 4.5 GB (not 6.63 GB /
  distributed-face), Stage 4 parent_batch=P single_ws, tangential_coulomb_roots_resident_peak,
  _charge_factor_room_plan, and response_bank._coulomb_algebra_cached round-chunked local-batch.
- P0-4 & P2-2: room=0 guards in isdf.core.c_q_from_psi_sm, runtime.aot_memory.check_chunk /
  step_up, lxkit.memory.note_distributed_context_open / room_cap_bytes, and
  common.q_sweep.choose_q_batch_width.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import runtime  # noqa: F401


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) >= 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.array([devs[0]]).reshape(1, 1), ("x", "y"))


def _mesh1x1() -> Mesh:
    return Mesh(np.array([jax.devices()[0]]).reshape(1, 1), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. P0-1: record_traced_contexts / ensure_traced_contexts / pricing_only
# ---------------------------------------------------------------------------


def test_w35_p0_1_record_traced_contexts_and_mesh_ctx_lazy_init(monkeypatch):
    import distrib_la
    from distrib_la import _cusolvermp, _mesh_ctx, loader

    # Top-level exports required by test_layering.py
    assert callable(distrib_la.record_traced_contexts)
    assert callable(distrib_la.ensure_traced_contexts)
    assert callable(distrib_la.pricing_only)

    mesh = _mesh1x1()
    mp_inits: list[tuple] = []
    mesh_inits: list[tuple] = []

    monkeypatch.setattr(
        _cusolvermp, "get_or_init_context",
        lambda m, *, col_major=False: mp_inits.append((m, bool(col_major))) or 101,
    )
    monkeypatch.setattr(
        _mesh_ctx, "get_or_init_context",
        lambda m: mesh_inits.append((m,)) or 202,
    )
    monkeypatch.setattr(_mesh_ctx, "validate_mesh", lambda m, require_square=False: (1, 1))

    expected_mp_key = loader.context_key(_cusolvermp._ctx_config((1, 1, False)))
    expected_mesh_key = loader.context_key(_mesh_ctx._ctx_config((1, 1), "cpu"))

    # Nesting-safe recording: BOTH outer and inner recorders capture entries, ZERO init calls!
    with distrib_la.record_traced_contexts() as outer:
        k1 = _cusolvermp.context_key(mesh, col_major=False)
        with distrib_la.record_traced_contexts() as inner:
            k2 = _cusolvermp.context_key(mesh, col_major=False)
            k3 = _cusolvermp.context_key(mesh, col_major=True)
            km = _mesh_ctx.context_key(mesh)

    assert k1 == expected_mp_key
    assert k2 == expected_mp_key
    assert k3 == loader.context_key(_cusolvermp._ctx_config((1, 1, True)))
    assert km == expected_mesh_key
    assert mp_inits == []
    assert mesh_inits == []
    assert outer == [(mesh, False), (mesh, False), (mesh, True), (mesh, None)]
    assert inner == [(mesh, False), (mesh, True), (mesh, None)]

    # pricing_only() also emits pure deterministic keys without opening contexts.
    with distrib_la.pricing_only():
        assert _cusolvermp.context_key(mesh, col_major=False) == expected_mp_key
        assert _mesh_ctx.context_key(mesh) == expected_mesh_key
    assert mp_inits == []
    assert mesh_inits == []

    # ensure_traced_contexts deduplicates and opens each distinct context once right before exec.
    distrib_la.ensure_traced_contexts(outer)
    assert mp_inits == [(mesh, False), (mesh, True)]
    assert mesh_inits == [(mesh,)]


def test_w35_p0_1_checked_program_and_compiled_price_never_open_before_exec(monkeypatch):
    import distrib_la
    from distrib_la import _cusolvermp
    from runtime.aot_memory import compiled_price

    mesh = _mesh1x1()
    sh = NamedSharding(mesh, P("x", "y"))
    inits: list[tuple] = []

    monkeypatch.setattr(
        _cusolvermp, "get_or_init_context",
        lambda m, *, col_major=False: inits.append((m, bool(col_major))) or 77,
    )

    def _body(x):
        # Simulate an FFI tracing step that reads cuSOLVERMp's deterministic ctx_key.
        key_val = _cusolvermp.context_key(mesh, col_major=False)
        assert isinstance(key_val, int) and key_val > 0
        return x * 2.0

    prog = distrib_la.checked_program(_body, mesh, out_shardings=sh, in_shardings=(sh,))
    x_abs = jax.ShapeDtypeStruct((4, 4), jnp.float64, sharding=sh)
    x_val = jax.device_put(jnp.ones((4, 4), dtype=jnp.float64), sh)

    # 1. checked_program.lower() and .compile() must NOT open cuSOLVERMp
    low = prog.lower(x_abs)
    assert inits == []
    ex = low.compile()
    assert inits == []

    # 2. checked_program.compiled() must NOT open cuSOLVERMp
    ex2, run2 = prog.compiled(x_abs)
    assert inits == []

    # 3. compiled_price(prog, x_abs) AND compiled_price(plain_jit, x_abs) must NOT open cuSOLVERMp
    price1 = compiled_price(prog, x_abs, ranks=1, face=True, source="w35 checked")
    assert price1.bytes() >= 0
    assert inits == []

    plain_jit = jax.jit(_body, in_shardings=(sh,), out_shardings=sh)
    price2 = compiled_price(plain_jit, x_abs, ranks=1, face=True, source="w35 plain jit")
    assert price2.bytes() >= 0
    assert inits == []

    # 4. Executing via runner(ex2) DOES lazily open cuSOLVERMp right before GPU execution!
    out = run2(x_val)
    np.testing.assert_allclose(np.asarray(out), 2.0 * np.ones((4, 4)))
    assert inits == [(mesh, False)]

    # 5. Executing raw lowered.compile() executable directly ALSO ensures contexts!
    inits.clear()
    out_raw, _status = ex(x_val)
    np.testing.assert_allclose(np.asarray(out_raw), 2.0 * np.ones((4, 4)))
    assert inits == [(mesh, False)]


def test_w35_p0_1_precompile_charge_factor_ahead_and_workspace_never_open_ctx(monkeypatch):
    import distrib_la
    from distrib_la import _cusolvermp, workspace
    from common import gpu_utils
    from isdf import core as isdf_core
    from lxkit import memory

    mesh = _mesh2x2()
    inits: list[tuple] = []
    monkeypatch.setattr(
        _cusolvermp, "get_or_init_context",
        lambda m, *, col_major=False: inits.append((m, bool(col_major))) or 99,
    )
    monkeypatch.setattr(_cusolvermp, "has_context", lambda m, col_major=False: False)
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _stage: int(8e9))

    saved_run = dict(memory._RUN)
    saved_cache = dict(isdf_core._charge_face_cache)
    try:
        memory.set_budget(10e9, linalg="auto")
        isdf_core._charge_face_cache.clear()

        # Both nq=1 (stream_1q=False) and nq=64 must NEVER bootstrap cuSOLVERMp during ahead-compile.
        for nq in (1, 64):
            fut = isdf_core.precompile_charge_factor_ahead(
                mesh_xy=mesh, nq=nq, n_pad=8, n_log=8, zeta_rcond=1e-10,
            )
            if fut is not None:
                ex = fut.result()
                assert ex is not None
        assert inits == []

        # workspace._workspace_details & workspace_bytes_per_rank on unopened CUDA context
        # use the analytic upper bound and NEVER open cuSOLVERMp.
        fake_mesh = SimpleNamespace(shape={"x": 2, "y": 2}, size=4, axis_names=("x", "y"))
        mp_plan = distrib_la.Plan(
            op="eigh", requested="auto", backend="cusolvermp", mesh=fake_mesh, n=2116,
            in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
        )
        monkeypatch.setattr(workspace, "mesh_platform", lambda _m: "CUDA")
        ws_val = workspace.workspace_bytes_per_rank(mp_plan, "eigh", ((2116, 2116),), np.complex128)
        assert ws_val > 0
        assert inits == []

        # lu_workspace_query inside pricing_only() and record_traced_contexts() falls back to model.
        with distrib_la.pricing_only():
            lu_p = workspace.lu_workspace_query(fake_mesh, 2116, 2116, np.complex128, 0)
        with distrib_la.record_traced_contexts():
            lu_r = workspace.lu_workspace_query(fake_mesh, 2116, 2116, np.complex128, 0)
        assert lu_p == lu_r == workspace.lu_workspace_bytes(fake_mesh, 2116, np.complex128)
        assert inits == []

        # provider_contexts returns 0 for ROUTE_BATCH_RESHARD, is_native, and ONE_DEVICE.
        reshard_plan = distrib_la.Plan(
            op="solve_lu", requested="auto", backend="cusolvermp", mesh=fake_mesh, n=2116,
            in_sharding=None, batch_in_sharding=None,
            requested_batched_route=distrib_la.ROUTE_BATCH_RESHARD,
        )
        assert workspace.provider_contexts(reshard_plan).fixed == 0.0
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        isdf_core._charge_face_cache.clear()
        isdf_core._charge_face_cache.update(saved_cache)


# ---------------------------------------------------------------------------
# 2. P0-2 & P0-3: NiO T2 (4.5 GB) preflight banner & runtime context siblings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compute_mode", ("gn_ppm", "tangential"))
@pytest.mark.parametrize("nb_chi", (256, 1024))
def test_w35_p0_2_nio_t2_memory_plan_routes_local_batch_under_budget(compute_mode, nb_chi):
    from common import memory_plan as mp
    from gw.stage_inventory import effective_linalg_resident_peak
    from gw.screening import tangential_coulomb_roots_resident_peak

    # NiO T2: budget=4.5 GB, n_mu=2116, nq=64, P=4 (2x2), CUDA
    # nb_chi=256 exercises resident local-batch; nb_chi=1024 exercises Tier-2 host-staged local-batch!
    plan = mp.build_gw_memory_plan(
        nk=64, n_parent=64, nq_irr=64, nb_sigma=64, nb_chi=nb_chi, n_mu=2116, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=4.5e9, limit_bytes=5.0e9, total_bytes=6.0e9,
        backend="CUDA", ngkmax=4000, compute_mode=compute_mode,
        sys_dim=3, fft_grid=(32, 32, 32), kgrid=(4, 4, 4), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    by_route = {r.op: r for r in plan.routes}
    assert by_route["coulomb_sqrt (eigh)"].route == "local-batch"
    assert by_route["sample_dyson (LU)"].route == "local-batch"
    assert plan.peak_bytes < 4.5e9, f"Expected peak < 4.5 GB (not 6.63 GB!), got {plan.peak_bytes / 1e9:.2f} GB"

    # Stage 4 gram_reduction uses 1 parent/rank per round (single_ws), NOT q_per_rank * single_ws.
    if compute_mode == "tangential":
        assert "gram_reduction (Ritz)" in by_route
        assert by_route["gram_reduction (Ritz)"].workspace_bytes < 0.5e9
        if nb_chi == 256:
            assert by_route["gram_reduction (Ritz)"].route == "local-batch"

    # effective_linalg_resident_peak uses round-chunked local-batch (0 B ctx) on NiO T2.
    m_bytes = 16.0 * 2116.0 * 2116.0 / 4.0
    eff = effective_linalg_resident_peak(
        psi_dev_bytes=0.0, faces_bytes=0.5e9, m_bytes=m_bytes,
        n_q=64, ranks=4, is_cuda=True, ctx_bytes=3.6e9,
        linalg="auto", tiles_mesh=True, budget_bytes=4.5e9,
    )
    assert eff < 4.5e9

    # tangential_coulomb_roots_resident_peak compares 0 B ctx local-batch vs distributed+ctx.
    _, _, root_peak = tangential_coulomb_roots_resident_peak(
        n_mu=2116, n_q=64, ranks=4, F_bytes=0.5e9, lu_ws_bytes=2.15e9,
        contexts_bytes=3.6e9, linalg="auto", budget_bytes=4.5e9,
    )
    assert root_peak < 4.5e9


def test_w35_p0_3_charge_factor_room_plan_prefers_local_batch_on_nio_t2(monkeypatch):
    from common import gpu_utils
    from isdf import core as isdf_core

    mesh = _mesh2x2()
    if int(mesh.size) < 4:
        pytest.skip("requires 4 CPU devices for 2x2 mesh")
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _s: int(3.2e9))
    room, plan_room, prefer_local_batch = isdf_core._charge_factor_room_plan(
        mesh, (64, 2116, 2116), np.complex128,
    )
    assert prefer_local_batch is True
    assert int(plan_room) == int(room) == int(3.2e9)


def test_w35_p0_3_response_bank_coulomb_algebra_round_chunked_local_batch(monkeypatch):
    from distrib_la import ROUTE_BATCH_RESHARD
    from gw import response_bank as rb

    mesh = _mesh2x2()
    if int(mesh.size) < 4:
        pytest.skip("requires 4 CPU devices for 2x2 mesh")
    rb._coulomb_algebra_cached.cache_clear()
    try:
        # Tight room where 1-round ws_coul (16 * 5 * n^2) exceeds room,
        # while round-chunked local-batch easily fits room!
        n = 64
        nb = 64
        single_mat = 16 * n * n
        tight_room = 12 * single_mat  # > single_ws (5.5*n^2), < 1-round (16*5*n^2 = 80*n^2)
        kernel = rb._coulomb_algebra(mesh, n, n, "local", room=tight_room, nb=nb)
        assert getattr(kernel, "dense_layout", None) == "local"
        eig_plan = getattr(kernel, "eigh_plan", None)
        assert eig_plan is not None
        assert eig_plan.batched_route == ROUTE_BATCH_RESHARD
        assert eig_plan.is_native
    finally:
        rb._coulomb_algebra_cached.cache_clear()


# ---------------------------------------------------------------------------
# 3. P0-4 & P2-2: room=0 guards in c_q_from_psi_sm, check_chunk, step_up,
#    lxkit.memory, and q_sweep
# ---------------------------------------------------------------------------


def test_w35_p0_4_aot_memory_check_chunk_and_step_up_room_zero_guards(caplog):
    from lxkit import memory
    from runtime import aot_memory as aot

    saved_run = dict(memory._RUN)
    saved_announced = set(aot._announced)
    try:
        memory.reset(run=True)
        memory.set_budget(4.5e9)
        memory._RUN["distributed_context_open"] = True
        aot._announced.clear()

        build_calls: list[int] = []

        class _FakeExe:
            def __init__(self, chunk):
                self.chunk = chunk

            def memory_analysis(self):
                return SimpleNamespace(
                    temp_size_in_bytes=128 * 1024 * 1024,
                    output_size_in_bytes=64 * 1024 * 1024,
                    argument_size_in_bytes=0,
                    alias_size_in_bytes=0,
                )

            def as_text(self):
                return ""

        def _build(c):
            build_calls.append(int(c))
            return _FakeExe(c)

        with caplog.at_level(logging.WARNING, logger="lorrax.runtime.aot_memory"):
            chk = aot.check_chunk(
                chunk=16, build=_build, fixed=1e6, per_unit=8e6,
                room=0.0, minimum=1, stage="w35_test_stage", platform="cpu",
            )
        # Must keep caller's bounded proposal chunk=16 (NEVER shrink to minimum=1 or recompile!)
        assert chk.chunk == 16
        assert chk.recompiled is False
        assert build_calls == [16]
        assert any(
            "w35_test_stage" in rec.message
            and "room=0" in rec.message
            and "distributed_context_open=True" in rec.message
            for rec in caplog.records
        )

        # step_up with room=0 must keep caller proposal value=2 without marching to top=64!
        step_builds: list[int] = []
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="lorrax.runtime.aot_memory"):
            val, exe_out = aot.step_up(
                2, 64,
                build=lambda v: step_builds.append(v) or _FakeExe(v),
                compiled="initial_exe",
                figure=lambda _e: 500_000_000,
                room=0.0,
                stage="w35_step_stage",
            )
        assert val == 2
        assert exe_out == "initial_exe"
        assert step_builds == []
        assert any(
            "w35_step_stage" in rec.message
            and "room=0" in rec.message
            and "distributed_context_open=True" in rec.message
            for rec in caplog.records
        )
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        aot._announced.clear()
        aot._announced.update(saved_announced)


def test_w35_p0_4_cct_c_q_from_psi_sm_room_zero_never_collapses_to_width_1(monkeypatch, caplog):
    from common.collectives import device_put_process_local, gather_to_host
    from common.grouped_layout import build_square_grouped_shard_layout
    from distrib_la import gemm_plan
    from ffi import fft as ffi_fft
    from gw.centroid_k_unfold import CentroidKUnfoldPlan
    from isdf import core as isdf_core
    from lxkit import memory

    mesh = _mesh2x2()
    if int(mesh.size) < 4:
        pytest.skip("requires 4 CPU devices for 2x2 mesh")
    kgrid = (2, 2, 1)
    nk, np_, nb, ns = 4, 2, 6, 1
    rng = np.random.default_rng(3504)
    labels = np.arange(16) // 2
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    mu = layout.axis.n_padded
    sym_perm = layout.axis.pack_permutations_host(np.tile(np.arange(16), (2, 1)))
    wraps = np.zeros((2, mu, 3), dtype=np.float64)
    irr = np.array([0, 1, 0, 1], dtype=np.int32)
    sym = np.array([0, 0, 1, 1], dtype=np.int32)
    kp = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    u = np.ones((nk, 1, 1), dtype=np.complex128)
    plan = CentroidKUnfoldPlan(mesh, layout, irr, sym, sym_perm, wraps, kp, u, 2, ns)

    psi_np = (rng.standard_normal((np_, ns, mu, nb)) + 1j * rng.standard_normal((np_, ns, mu, nb))) * 0.1
    psi_np[:, :, ~layout.axis.active_mask, :] = 0.0
    pm = device_put_process_local(psi_np, NamedSharding(mesh, P(None, None, "x", "y")))
    pn = device_put_process_local(psi_np.transpose(0, 3, 1, 2), NamedSharding(mesh, P(None, "x", None, "y")))
    wl = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    wr = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    gemm = gemm_plan(mesh, m=ns * mu, n=ns * mu, k=nb, nq=np_, dtype=np.complex128,
                     layout="face", warmup=False)
    q_rows = np.array([0, 1], dtype=np.int32)

    saved_cache = dict(isdf_core._isdf_pipeline_cache)
    saved_futs = dict(isdf_core._isdf_ahead_futures)
    try:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_ahead_futures.clear()
        monkeypatch.setattr(memory, "room", lambda *a, **k: int(1 << 32))
        _, _, _, _, cplan, width0 = isdf_core._cct_column_sizing(
            plan, mesh, np_=np_, ns=ns, mu=mu, nk=nk, nq=len(q_rows), itemsize=16,
            has_partners=False, fft_close=False, eq_win=False,
        )
        assert width0 > 1

        with ffi_fft.xla_reference():
            # Reference with ample room
            c_ref = np.asarray(gather_to_host(isdf_core.c_q_from_psi_sm(
                pm, pn, wl, wr, k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
                q_rows=q_rows,
            )))

            # Now force room=0: must keep width0 (NOT shrink to width=1) and log warning!
            isdf_core._isdf_pipeline_cache.clear()
            isdf_core._isdf_ahead_futures.clear()
            monkeypatch.setattr(memory, "room", lambda *a, **k: 0)
            with caplog.at_level(logging.WARNING):
                c_zero = np.asarray(gather_to_host(isdf_core.c_q_from_psi_sm(
                    pm, pn, wl, wr, k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
                    q_rows=q_rows,
                )))

        np.testing.assert_allclose(c_zero, c_ref, rtol=1e-12, atol=1e-12)
        # Verify cached meta width did NOT collapse to 1
        cct_entries = [
            v for k, v in isdf_core._isdf_pipeline_cache.items()
            if isinstance(k, tuple) and k[0] == "cct_room"
        ]
        assert cct_entries
        meta_used = cct_entries[0][0][2][2]
        assert int(meta_used["width"]) == int(cplan.cct_column_shape(width0)[1])
        assert int(meta_used["width"]) > 1
        assert any("skipping width-shrinkage" in rec.message for rec in caplog.records)
    finally:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_pipeline_cache.update(saved_cache)
        isdf_core._isdf_ahead_futures.clear()
        isdf_core._isdf_ahead_futures.update(saved_futs)


def test_w35_p2_2_memory_context_warning_room_cap_and_q_sweep_zero_room(caplog):
    from common import q_sweep
    from lxkit import memory

    saved_run = dict(memory._RUN)
    saved_q_warned = set(q_sweep._ZERO_ROOM_WARNED)
    said: list[str] = []
    try:
        memory.reset(run=True)
        memory.set_sink(said.append)
        memory.set_budget(4.5e9)

        # 3.6 GB >= 0.75 * 4.5 GB -> prominent rank-0 warning!
        deducted = memory.note_distributed_context_open(3.6e9)
        assert deducted == pytest.approx(3.6e9)
        assert any("WARNING" in s and "3.60 GB" in s and "4.50 GB" in s for s in said)

        # room_cap_bytes(floor=1, room_bytes=0) warns once per callsite and still returns 1.
        said.clear()
        assert memory.room_cap_bytes(0.10, floor=1, ceil=1024, room_bytes=0) == 1
        assert any("room_cap_bytes" in s and "room=0" in s for s in said)

        # choose_q_batch_width logs once per stage when room_bytes <= 0 forces 1-q fallback.
        q_sweep._ZERO_ROOM_WARNED.clear()
        mesh = _mesh2x2()
        with caplog.at_level(logging.WARNING, logger="lorrax.common.q_sweep"):
            assert q_sweep.choose_q_batch_width(64, 16, mesh, 0.0, stage="w35_dyson") == 1
            assert q_sweep.choose_q_batch_width(64, 16, mesh, 0.0, stage="w35_dyson") == 1
        warns = [r for r in caplog.records if "w35_dyson" in r.message]
        assert len(warns) == 1
    finally:
        memory.set_sink(None)
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        q_sweep._ZERO_ROOM_WARNED.clear()
        q_sweep._ZERO_ROOM_WARNED.update(saved_q_warned)


def test_w35_fh_interp_put_ws_code_chunked_uses_put_local_device_shards():
    from bandstructure import fh_interp

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    shape = (4, 2 * px, 2 * py)
    idx_map = sh.addressable_devices_indices_map(shape)
    payload = {}
    for i, (_dev, ix) in enumerate(idx_map.items()):
        key = (ix[1].start, ix[2].start)
        payload[key] = np.full((4, 2, 2), i + 1, dtype=np.int16)

    arr = fh_interp._put_ws_code_chunked(
        shape, sh, payload, lambda sub_ix: (sub_ix[0].start, sub_ix[1].start),
    )
    assert arr.shape == shape
    assert arr.dtype == jnp.int16
    for _dev, ix in idx_map.items():
        key = (ix[1].start, ix[2].start)
        np.testing.assert_array_equal(np.asarray(arr)[ix], payload[key])


def test_w35_cct_fixed_floor_above_room_never_collapses_to_width_1(monkeypatch):
    """When XLA's fixed CCT floor c_fixed already exceeds room (e.g. NiO T2 mem=4.5GB:
    c_fixed=2.83 GB > room=2.42 GB), linear interpolation must NOT clamp w_star to 1
    (1058 tiles / 90s cliff); it must stop at w_floor bounded by min(TILE_BYTES, 10% c_fixed)."""
    from common.collectives import device_put_process_local
    from common.grouped_layout import build_square_grouped_shard_layout
    from distrib_la import gemm_plan
    from ffi import fft as ffi_fft
    from gw.centroid_k_unfold import CentroidKUnfoldPlan
    from isdf import core as isdf_core
    from lxkit import memory

    mesh = _mesh2x2()
    if int(mesh.size) < 4:
        pytest.skip("requires 4 CPU devices for 2x2 mesh")
    kgrid = (2, 2, 1)
    nk, np_, nb, ns = 4, 2, 6, 1
    rng = np.random.default_rng(3505)
    # 64 centroids -> 32 columns per rank (y=2), enough room to distinguish w_floor from width=1.
    labels = np.arange(64)
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    mu = layout.axis.n_padded
    sym_perm = layout.axis.pack_permutations_host(np.tile(np.arange(64), (2, 1)))
    wraps = np.zeros((2, mu, 3), dtype=np.float64)
    irr = np.array([0, 1, 0, 1], dtype=np.int32)
    sym = np.array([0, 0, 1, 1], dtype=np.int32)
    kp = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    u = np.ones((nk, 1, 1), dtype=np.complex128)
    plan = CentroidKUnfoldPlan(mesh, layout, irr, sym, sym_perm, wraps, kp, u, 2, ns)

    psi_np = rng.standard_normal((np_, ns, mu, nb)) + 1j * rng.standard_normal((np_, ns, mu, nb))
    pm_l = device_put_process_local(psi_np, NamedSharding(mesh, P(None, None, "x", "y")))
    pn_l = device_put_process_local(psi_np.transpose(0, 3, 1, 2), NamedSharding(mesh, P(None, "x", None, "y")))
    wt = np.ones((nb,), dtype=np.float64)
    gemm = gemm_plan(mesh, m=ns * mu, n=ns * mu, k=nb, nq=np_, dtype=np.complex128,
                     layout="face", warmup=False)
    rows = np.arange(nk, dtype=np.int32)

    probed_widths: list[int] = []
    # Model NiO T2 regime: room=2.42 GB, c_fixed=2.83 GB (> room!), c_col=30 MB/col.
    # var_cap = min(256 MB, 0.10 * 2.83 GB) = 256 MB -> w_floor = int(256 / 30) = 8 (NEVER 1!).
    c_fixed_sim = 2_830_000_000
    c_col_sim = 30_000_000
    room_sim = 2_420_000_000

    class _FakeCompiled:
        def __init__(self, w: int):
            self.w = int(w)

        def __call__(self, *_a, **_kw):
            return self.w

    class _FakeLowered:
        def __init__(self, w: int):
            self.w = int(w)

        def compile(self):
            return _FakeCompiled(self.w)

    class _FakeRun:
        def __init__(self, w: int):
            self.w = int(w)

        def lower(self, *_a, **_kw):
            return _FakeLowered(self.w)

    def _fake_program(_plan, _kg, _gemm, _ms, _dt, _nq, _hp, w, **_kw):
        probed_widths.append(int(w))
        nt, eff_w = plan.cct_column_shape(int(w))
        meta = {
            "tiles": int(nt),
            "width": int(eff_w),
            "requested_width": int(w),
            "sharding": NamedSharding(mesh, P(None, "x", "y")),
        }
        return _FakeRun(int(eff_w)), None, meta

    saved_cache = dict(isdf_core._isdf_pipeline_cache)
    saved_futs = dict(isdf_core._isdf_ahead_futures)
    try:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_ahead_futures.clear()
        monkeypatch.setattr(memory, "room", lambda **_kw: room_sim)
        monkeypatch.setattr(memory, "admit", lambda *_a, **_kw: None)
        monkeypatch.setattr(isdf_core, "_c_q_parent_program", _fake_program)
        from runtime import aot_memory as _aot_mem
        monkeypatch.setattr(
            _aot_mem,
            "compiled_new_bytes",
            lambda exe: int(c_fixed_sim + c_col_sim * int(exe.w)),
        )
        with ffi_fft.xla_reference():
            chosen_w = isdf_core.c_q_from_psi_sm(
                pm_l, pn_l, wt, wt, k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
                q_rows=rows, return_q_host_spill=False,
            )
        assert int(chosen_w) >= 8, f"collapsed to width={chosen_w} (probed={probed_widths})"
        assert 1 not in probed_widths, f"must never probe width=1 when c_fixed > room (probed={probed_widths})"
    finally:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_pipeline_cache.update(saved_cache)
        isdf_core._isdf_ahead_futures.clear()
        isdf_core._isdf_ahead_futures.update(saved_futs)


def test_w35_resident_c_q_tight_room_prefers_batched_local_host_spill_before_whole_cusolvermp(monkeypatch):
    """When resident C_q (c_is_host_spill=False, consume=True) exceeds room for all-q
    local-batch, _factor_c_q_face MUST offer P-q local-batch host spill (0 B cuSOLVERMp context)
    BEFORE 'whole' so tight-budget runs (e.g. NiO Tangential T2 mem=6.0 GB) never open a 3.6 GB
    permanent cuSOLVERMp context for small n."""
    from common.collectives import device_put_process_local
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import aot_memory as _aot_mem

    mesh = _mesh2x2()
    if int(mesh.size) < 4:
        pytest.skip("requires 4 CPU devices for 2x2 mesh")
    nq, n = 8, 16
    rng = np.random.default_rng(3506)
    mats = rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n))
    mats = np.einsum("qik,qjk->qij", mats, mats.conj()) + 2.0 * np.eye(n)[None, :, :]
    face = NamedSharding(mesh, P(None, "x", "y"))
    C_q = device_put_process_local(mats, face)

    # Simulate accelerator with tight room where all-8-q resident local-batch is over room,
    # while 4-q host-spilled local-batch fits cleanly without opening cuSOLVERMp.
    # On CPU devices, force is_accel=True via a tiny device-platform stub on mesh_xy.local_devices?
    # Simpler: test via monkeypatching memory.admit to inspect route order & verify 'batched host spill'
    # precedes 'whole' and wins without calling 'whole'.
    seen_route_names: list[str] = []
    whole_priced: list[bool] = []
    orig_admit = memory.admit

    def _spy_admit(where, candidates, room_arg, *a, **kw):
        if where == "charge Cplus factor":
            seen_route_names[:] = [name for name, _ in candidates]
        return orig_admit(where, candidates, room_arg, *a, **kw)

    monkeypatch.setattr(memory, "admit", _spy_admit)
    # Mark local devices as non-cpu platform via a thin mesh proxy or patch _factor_c_q_face pricing:
    # Force all-q resident price > room=50_000 while batched 4-q spill price <= eff_room.
    orig_compiled_price = _aot_mem.compiled_price

    def _fake_compiled_price(*, compiled, extra, ranks, face, contexts, source):
        if "whole" in source:
            whole_priced.append(True)
        if "host-staged" in source:
            return memory.priced(4_000, source)
        # All-q resident local-batch: exceed room=50_000 so admit advances to batched host spill!
        return memory.priced(500_000, source)

    monkeypatch.setattr(_aot_mem, "compiled_price", _fake_compiled_price)
    monkeypatch.setattr(
        isdf_core,
        "_charge_factor_room_plan",
        lambda _m, _sh, _dt: (50_000, 50_000, True),
    )
    monkeypatch.setattr(isdf_core, "_is_accel_mesh", lambda _m: True)
    monkeypatch.setattr(isdf_core, "_choose_host_spill_eigh_batch", lambda *a, **kw: 4)
    B = isdf_core._factor_c_q_face(C_q, mesh, n, consume=True)
    B_np = np.asarray(B)
    assert "batched host spill" in seen_route_names
    assert seen_route_names.index("batched host spill") < seen_route_names.index("whole")
    assert whole_priced == [], "must never price or compile whole-mesh cuSOLVERMp when batched local-batch host spill fits"
    # Verify numerical accuracy: B @ B^H == C_q^+ == C_q^{-1} (all mats SPD)
    for q in range(nq):
        recon = B_np[q] @ B_np[q].conj().T
        np.testing.assert_allclose(recon @ mats[q], np.eye(n), rtol=1e-10, atol=1e-10)


def test_w35_distrib_la_eigh_errors_zero_matrix_with_cut_never_underflows_to_nan():
    """P0 regression guard: when a padded batch slot is an all-zero matrix (e.g. final round
    of tangential partner directions on P=16 with nq % batch != 0) and cut is set, norm(a)==0
    and norm(x)==0 used to compute max(0, tiny) * max(0, tiny) == tiny**2 == 0.0 -> 0/0 == NaN."""
    from distrib_la._result_check import eigh_errors
    from distrib_la.plan import _eigh_errors_from_sketch, _eigh_sketch, _local_eigh_errors

    n = 8
    a_zero = jnp.zeros((2, n, n), dtype=jnp.complex128)
    vals = jnp.zeros((2, n), dtype=jnp.float64)
    vecs = jnp.broadcast_to(jnp.eye(n, dtype=jnp.complex128), (2, n, n))

    res_e, ortho_e = eigh_errors(a_zero, vals, vecs, mesh=None, cut=1e-6)
    res_l, ortho_l = _local_eigh_errors(a_zero, vals, vecs, mesh=None, cut=1e-6)
    sketch = _eigh_sketch(a_zero, mesh=None)
    res_s, ortho_s = _eigh_errors_from_sketch(sketch, vals, vecs, mesh=None, cut=1e-6)

    for label, (r, o) in (
        ("eigh_errors", (res_e, ortho_e)),
        ("_local_eigh_errors", (res_l, ortho_l)),
        ("_eigh_errors_from_sketch", (res_s, ortho_s)),
    ):
        r_f, o_f = float(r), float(o)
        assert np.isfinite(r_f) and r_f == 0.0, f"{label} residual={r_f} (expected 0.0, not NaN)"
        assert np.isfinite(o_f) and o_f == 0.0, f"{label} orthogonality={o_f} (expected 0.0)"
