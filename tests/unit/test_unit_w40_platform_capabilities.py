"""Wave 40 unit tests (Builder F6): PlatformLeg capability dispatch across dense LA &
memory planners, room-driven ROCm ``ONE_DEVICE_BY_ROOM`` & ELPA 1-stage crossover,
zero phantom 3.6 GB ROCm context reservation, and Mode-1 ``kconv_backend`` gating.

Pure-Python / mock tests (zero heavy XLA compiles).
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_GIB = 1 << 30
_GB = 1e9


def _fake_mesh(px: int, py: int, platform: str):
    """Lightweight synthetic ('x', 'y') mesh requiring zero JAX backend compilation."""
    kind = {
        "CUDA": "NVIDIA A100-SXM4-80GB",
        "ROCM": "AMD Instinct MI250X",
        "cpu": "cpu",
        "CPU": "cpu",
    }.get(platform, platform)
    plat = "cpu" if platform.lower() == "cpu" else "gpu"
    devs = np.array(
        [SimpleNamespace(platform=plat, device_kind=kind, id=i) for i in range(px * py)],
        dtype=object,
    ).reshape(px, py)
    return SimpleNamespace(
        shape={"x": px, "y": py},
        size=px * py,
        devices=devs,
        axis_names=("x", "y"),
    )


# ---------------------------------------------------------------------------
# 1. Room-driven ROCm ONE_DEVICE_BY_ROOM & ELPA 1-stage crossover monotonicity
# ---------------------------------------------------------------------------


def test_w40_rocm_one_device_by_room_monotonicity_and_elpa_crossover(monkeypatch):
    """ROCm ('eigh', 'ROCM') & ('solve_lu', 'ROCM') are room-driven, monotone in room
    and ranks, never over-commit tight budgets <= 16 GiB, and cross over to ELPA 1-stage
    at P >= 16 while preserving all ROCm safety contracts."""
    import importlib
    from distrib_la import local_eigh, local_lu
    from distrib_la import resolve
    plan_mod = importlib.import_module("distrib_la.plan")

    # All four GPU (op, leg) pairs are room-driven; no hardcoded room-less 16384 bypass.
    assert ("eigh", "ROCM") in resolve.ONE_DEVICE_BY_ROOM
    assert ("eigh", "CUDA") in resolve.ONE_DEVICE_BY_ROOM
    assert ("solve_lu", "ROCM") in resolve.ONE_DEVICE_BY_ROOM
    assert ("solve_lu", "CUDA") in resolve.ONE_DEVICE_BY_ROOM
    assert ("eigh", "ROCM") not in resolve.ONE_DEVICE_MAX_N

    # Without room (or room == 0), room-driven legs return None (defer to leg library).
    for op, plat in (("eigh", "ROCM"), ("eigh", "CUDA"), ("solve_lu", "ROCM"), ("solve_lu", "CUDA")):
        assert resolve.one_device_max_n(op, plat, None) is None
        assert resolve.one_device_max_n(op, plat, 0) is None

    # Monotonicity in room (non-decreasing) at P = 4, 16, 64 for both eigh and solve_lu.
    rooms = [
        1 * _GIB,
        2 * _GIB,
        4 * _GIB,
        8 * _GIB,
        12 * _GIB,
        16 * _GIB,
        24 * _GIB,
        32 * _GIB,
        int(48.99 * _GB),
        int(51.94 * _GB),
        64 * _GIB,
    ]
    for op in ("eigh", "solve_lu"):
        for ranks in (4, 16, 64):
            prev = 0
            for rm in rooms:
                b = resolve.one_device_max_n(op, "ROCM", rm, ranks=ranks)
                assert b is not None and b >= prev
                assert plan_mod.analytic_op_bytes(op, b, itemsize=16) <= rm
                prev = b

    # Tight budgets (<= 16 GiB) never over-commit a 16384x16384 c128 local eigh.
    b_4g = resolve.one_device_max_n("eigh", "ROCM", 4 * _GIB, ranks=4)
    b_8g = resolve.one_device_max_n("eigh", "ROCM", 8 * _GIB, ranks=4)
    b_16g_p4 = resolve.one_device_max_n("eigh", "ROCM", 16 * _GIB, ranks=4)
    assert b_4g == 5792
    assert b_8g == 8192
    assert b_16g_p4 == 11585 < 16384
    assert plan_mod.analytic_op_bytes("eigh", b_4g + 1, itemsize=16) > 4 * _GIB

    # Scale monotonicity (non-increasing in ranks) for ELPA 1-stage crossover on 2+ Frontier nodes.
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=4) == 16384
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=8) == 16384
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=16) == 10240
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=36) == 10240
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=64) == 8192

    for rm in (8 * _GIB, 16 * _GIB, int(48.99 * _GB), int(51.94 * _GB)):
        b4 = resolve.one_device_max_n("eigh", "ROCM", rm, ranks=4)
        b16 = resolve.one_device_max_n("eigh", "ROCM", rm, ranks=16)
        b64 = resolve.one_device_max_n("eigh", "ROCM", rm, ranks=64)
        assert b4 >= b16 >= b64

    # Full MI250X GCD budget (~51.94 GB): single-node caps at 16384; P=16 caps at 10240; P=64 at 8192.
    assert resolve.one_device_max_n("eigh", "ROCM", int(51.94 * _GB), ranks=4) == 16384
    assert resolve.one_device_max_n("eigh", "ROCM", int(51.94 * _GB), ranks=16) == 10240
    assert resolve.one_device_max_n("eigh", "ROCM", int(51.94 * _GB), ranks=64) == 8192

    # _size_route + routing_decisions + _size_routed_library respect room and P >= 16 crossover.
    m4 = _fake_mesh(2, 2, "ROCM")
    m16 = _fake_mesh(4, 4, "ROCM")
    monkeypatch.setattr(resolve, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(plan_mod, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(resolve, "announce_once", lambda *a, **k: False)
    plan_mod.reset_routing_decisions()

    # Tight 16 GiB room on 2x2: n=16384 MUST route to ELPA (None -> library), n=8192 -> one_device.
    assert resolve._size_route("eigh", m4, 16384, room=16 * _GIB) is None
    assert resolve._size_route("eigh", m4, 8192, room=16 * _GIB) == resolve.ONE_DEVICE

    # Multi-node 4x4 (P=16) with ample 51.94 GB room: n=12288 exceeds 10240 crossover -> ELPA,
    # and records a consistent distributed-face decision (never contradictory local-batch).
    plan_mod.reset_routing_decisions()
    assert resolve._size_route("eigh", m16, 12288, room=int(51.94 * _GB)) is None
    decs = plan_mod.routing_decisions()
    assert len(decs) == 1
    assert decs[0].route == "distributed-face"
    assert "crossover ceiling 10240" in decs[0].reason
    assert resolve._size_route("eigh", m16, 8192, room=int(51.94 * _GB)) == resolve.ONE_DEVICE

    # size_route_note reflects ranks-aware bound.
    note_p16 = resolve.size_route_note("eigh", "distributed", m16, 12288, "elpa", room=int(51.94 * _GB))
    assert note_p16 is not None and "10240" in note_p16 and "elpa" in note_p16

    # _size_routed_library switches batched_route above the P=16 ceiling (10240) and stays local below.
    from lxkit import memory
    monkeypatch.setattr(memory, "run", lambda: {"budget": int(51.94 * _GB)})
    assert plan_mod._size_routed_library("eigh", "distributed", m16, 12288, "elpa") is True
    assert plan_mod._size_routed_library("eigh", "distributed", m16, 10240, "elpa") is False
    assert plan_mod._size_routed_library("eigh", "distributed", m4, 16384, "elpa") is False
    assert plan_mod._size_routed_library("eigh", "distributed", m4, 20480, "elpa") is True

    # Existing ROCm safety contracts remain untouched:
    # 1) c128 min_n >= 128 stopgap in local_eigh
    assert local_eigh.BATCHED_EIGH_ROUTE["ROCM"].windows["complex128"].min_n == 128
    # 2) > 2^31 B rocSOLVER LU route in local_lu
    assert local_lu.LOCAL_LU_ROUTE["ROCM"].min_span_bytes == (1 << 31)
    # 3) ELPA 1-stage default for distributed ROCm eigh & native2d for distributed ROCm solve_lu
    assert resolve._DISTRIBUTED_DEFAULT[("eigh", "ROCM")] == "elpa"
    assert resolve._DISTRIBUTED_DEFAULT[("solve_lu", "ROCM")] == resolve.NATIVE2D
    elpa_src = (_REPO / "services/distrib_la/src/distrib_la/_elpa.py").read_text(encoding="utf-8")
    assert "ELPA_SOLVER_1STAGE" in elpa_src


# ---------------------------------------------------------------------------
# 2. LEGS-based capability dispatch in distrib_la._cholesky_face
# ---------------------------------------------------------------------------


def test_w40_cholesky_face_legs_capability_dispatch(monkeypatch):
    """_cholesky_face dispatches via PlatformLeg.has_distributed_cholesky & .accelerator
    (including synthetic legs and pre-F1 fallback) rather than raw plat == 'CUDA' checks."""
    from distrib_la import _cholesky_face as cf
    from distrib_la import loader
    from lxkit import LEGS

    m2_cuda = _fake_mesh(2, 2, "CUDA")
    m2_rocm = _fake_mesh(2, 2, "ROCM")
    m2_cpu = _fake_mesh(2, 2, "cpu")
    m2_xpu = _fake_mesh(2, 2, "XPU")

    monkeypatch.setattr(cf.jax, "process_count", lambda: 4)
    probed: list[tuple[str, str]] = []

    def _ok_probe(target, plat):
        probed.append((target, plat))
        return True, "ok"

    monkeypatch.setattr(loader, "probe_target", _ok_probe)

    # CUDA (has_distributed_cholesky=True) -> cusolvermp & >= 512 MiB workspace.
    assert LEGS["CUDA"].has_distributed_cholesky is True
    assert cf._has_distributed_cholesky("CUDA") is True
    assert cf.resolve_cholesky_face_backend(m2_cuda, "auto") == "cusolvermp"
    assert cf.cholesky_workspace_bytes(m2_cuda, 4096) >= float(512 << 20)
    assert all(plat == "CUDA" for _, plat in probed)

    # ROCm (has_distributed_cholesky=False, accelerator=True) -> native2d & 2 * face_tile.
    assert LEGS["ROCM"].has_distributed_cholesky is False
    assert cf._has_distributed_cholesky("ROCM") is False
    probed.clear()
    assert cf.resolve_cholesky_face_backend(m2_rocm, "auto") == "native2d"
    assert cf.resolve_cholesky_face_backend(m2_rocm, "distributed") == "native2d"
    assert probed == []
    tile_b = 16.0 * (4096 // 2) * (4096 // 2)
    assert cf.cholesky_workspace_bytes(m2_rocm, 4096) == pytest.approx(2.0 * tile_b)
    with pytest.raises(ValueError, match="CUDA mesh"):
        cf.resolve_cholesky_face_backend(m2_rocm, "cusolvermp")

    # CPU (has_distributed_cholesky=False, accelerator=False) -> native2d & 0.0 workspace.
    assert cf.resolve_cholesky_face_backend(m2_cpu, "auto") == "native2d"
    assert cf.cholesky_workspace_bytes(m2_cpu, 4096) == 0.0

    # Synthetic accelerator leg ("XPU") with has_distributed_cholesky=True proves capability dispatch.
    fake_xpu_leg = SimpleNamespace(key="XPU", accelerator=True, has_distributed_cholesky=True)
    monkeypatch.setattr(cf, "mesh_platform", lambda m: "XPU" if m is m2_xpu else "ROCM")
    monkeypatch.setattr(cf, "_platform_leg", lambda p: fake_xpu_leg if p == "XPU" else LEGS["ROCM"])
    probed.clear()
    assert cf.resolve_cholesky_face_backend(m2_xpu, "auto") == "cusolvermp"
    assert [p for _, p in probed] == ["XPU", "XPU"]

    # Pre-F1 fallback: leg object lacking has_distributed_cholesky falls back cleanly via leg.key == "CUDA".
    legacy_cuda = SimpleNamespace(key="CUDA", accelerator=True)
    legacy_rocm = SimpleNamespace(key="ROCM", accelerator=True)
    monkeypatch.setattr(cf, "_platform_leg", lambda p: legacy_cuda if p == "CUDA" else legacy_rocm)
    assert cf._has_distributed_cholesky("CUDA") is True
    assert cf._has_distributed_cholesky("ROCM") is False


# ---------------------------------------------------------------------------
# 3. Zero phantom 3.6 GB ROCm context & LEGS dispatch in memory_plan / w_dyson
# ---------------------------------------------------------------------------


def test_w40_zero_phantom_rocm_context_and_memory_plan_w_dyson_parity(monkeypatch):
    """LEGS['ROCM'].distributed_context == 0.0 eliminates phantom 3.6 GB reservation in
    pool_reservation, w_dyson.dyson_contexts, memory_plan, and stage_inventory."""
    from common import memory_plan as mp
    from gw import stage_inventory as inv
    from gw import w_dyson
    from lxkit import LEGS, memory

    # 1. LEGS['ROCM'] has distributed_context == 0.0 -> pool_reservation withholds only outside_allowance (4.92 GB).
    rocm_leg = LEGS["ROCM"]
    assert rocm_leg.distributed_context[0] == 0.0
    assert memory.pool_reservation(68.70 * _GB, rocm_leg, ranks=4) == pytest.approx(68.70 * _GB - 4.92 * _GB)
    assert inv._platform_contexts("ROCM", ranks=4) == (0.0, 0.0)

    # 2. w_dyson.dyson_contexts uses LEGS capabilities: 0 B on ROCM & CPU even when memory.contexts
    #    would return 3.6 GB; CUDA delegates to memory.contexts(layouts=2).
    seen_layouts: list[int] = []

    def _fake_contexts(*, layouts: int = 1):
        seen_layouts.append(int(layouts))
        return memory.Term(3.6 * _GB, source="mock cuda ctx")

    monkeypatch.setattr(memory, "contexts", _fake_contexts)
    assert w_dyson.dyson_contexts("ROCM").fixed == 0.0
    assert w_dyson.dyson_contexts("rocm").fixed == 0.0
    assert w_dyson.dyson_contexts("CPU").fixed == 0.0
    assert seen_layouts == []
    assert w_dyson.dyson_contexts("CUDA").fixed == pytest.approx(3.6 * _GB)
    assert w_dyson.dyson_contexts("cuda").fixed == pytest.approx(3.6 * _GB)
    assert seen_layouts == [2, 2]

    # 3. w_dyson.dyson_lu_workspace routes by LEGS capabilities (native2d on ROCm, 0 on CPU, cusolvermp on CUDA).
    ws_rocm = w_dyson.dyson_lu_workspace(4096, 2, 2, platform="ROCM")
    ws_cpu = w_dyson.dyson_lu_workspace(4096, 2, 2, platform="CPU")
    ws_cuda = w_dyson.dyson_lu_workspace(4096, 2, 2, platform="CUDA", room=40 * _GIB)
    assert ws_rocm.at(4) > 0.0 and "ROCM native2d" in ws_rocm.source
    assert ws_cpu.at(4) == 0.0
    assert ws_cuda.at(4) > 0.0

    # 3b. w_dyson._dyson_route_plan passes donate_lu=False and zero external context deduction on ROCm,
    #     and donate_lu=True with external context deduction on CUDA.
    import distrib_la
    from common import gpu_utils, stage_plan
    recorded_donate: list[tuple[bool, float]] = []
    orig_dyson_room = w_dyson.dyson_room

    def _spy_dyson_room(n, stack, ranks, budget, contexts=0.0, allocator_room=None, *,
                        q_chunk=None, host_staged_tier=0, donate_lu=False):
        recorded_donate.append((bool(donate_lu), float(budget)))
        return orig_dyson_room(
            n, stack, ranks, budget, contexts, allocator_room,
            q_chunk=q_chunk, host_staged_tier=host_staged_tier, donate_lu=donate_lu,
        )

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(w_dyson, "dyson_room", _spy_dyson_room)
        mp_ctx.setattr(gpu_utils, "device_budget_bytes", lambda: 50.0 * _GB)
        mp_ctx.setattr(memory, "run", lambda: {"second_context": 0.0, "distributed_context_bytes": 3.6 * _GB})
        mp_ctx.setattr(stage_plan, "resolve_room", lambda *a, **k: (40.0 * _GB, 40.0 * _GB))
        for plat, want_donate, want_budget in (("ROCM", False, 50.0 * _GB), ("CUDA", True, 46.4 * _GB)):
            recorded_donate.clear()
            m_p = _fake_mesh(2, 2, plat)
            mp_ctx.setattr(distrib_la, "mesh_platform", lambda _m, _p=plat: _p)
            route, _rm, _qc = w_dyson._dyson_route_plan("distributed", 4096, 2, m_p)
            assert route == "distributed"
            assert len(recorded_donate) == 1
            assert recorded_donate[0][0] is want_donate
            assert recorded_donate[0][1] == pytest.approx(want_budget)

    # 4. memory_plan + stage_inventory have zero pending distributed context on ROCm at P=4 AND P=16,
    #    matching runtime BFC memory.contexts() (first_withheld=True).
    deck = inv.Deck(
        nk=4, n_parent=2, nq=2, ns=2, nb=3264, nb_qp=832, ng=229376,
        fft=(128, 128, 250), nmu=16320, kgrid=(2, 2, 1), sys_dim=2,
    )
    for p_ranks in (4, 16):
        prices_rocm = inv.stage_prices(deck, p_ranks, budget=51.94 * _GB, platform="ROCM")
        assert dict(prices_rocm["W"])["distributed"].outside.fixed == 0.0
        prices_cuda = inv.stage_prices(deck, p_ranks, budget=66.35 * _GB, platform="CUDA")
        assert dict(prices_cuda["W"])["distributed"].outside.fixed >= 3.6 * _GB

    # 5. build_gw_memory_plan uses LEGS['ROCM'].node_devices == 8 (Frontier 8 GCDs, 512 GiB node).
    gw_rocm = mp.build_gw_memory_plan(
        nk=4, nq_irr=2, nb_sigma=128, nb_chi=256, n_mu=1024, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=51.94 * _GB, backend="ROCM",
        fft_grid=(32, 32, 32), kgrid=(2, 2, 1), compute_mode="gn_ppm",
    )
    assert gw_rocm.ranks_per_node == 8
    assert gw_rocm.host_node_total_bytes == pytest.approx(512.0 * _GIB)
    gw_cuda = mp.build_gw_memory_plan(
        nk=4, nq_irr=2, nb_sigma=128, nb_chi=256, n_mu=1024, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=66.35 * _GB, backend="CUDA",
        fft_grid=(32, 32, 32), kgrid=(2, 2, 1), compute_mode="gn_ppm",
    )
    assert gw_cuda.ranks_per_node == 4
    assert gw_cuda.host_node_total_bytes == pytest.approx(256.0 * _GB)

    # 6. build_downfold_memory_plan dispatches 4*M (donated) vs 6*M (non-donated) via has_distributed_cholesky.
    df_kw = dict(
        mu_large=4096, mu_small=2048, nk_parent=4, nk_tot=4, nq_disk=2,
        nb_window=128, nb_parent=128, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=50.0 * _GB, linalg="distributed",
    )
    df_cuda = mp.build_downfold_memory_plan(**df_kw, backend="CUDA")
    df_rocm = mp.build_downfold_memory_plan(**df_kw, backend="ROCM")
    s_cuda = [r.workspace_bytes for r in df_cuda.routes if r.op == "S_SS (eigh)"][0]
    s_rocm = [r.workspace_bytes for r in df_rocm.routes if r.op == "S_SS (eigh)"][0]
    m_ss = 16.0 * 2048 * 2048 / 4.0
    assert s_cuda == pytest.approx(4.0 * m_ss)
    assert s_rocm == pytest.approx(6.0 * m_ss)


# ---------------------------------------------------------------------------
# 4. LEGS-based capability dispatch in distrib_la.plan
# ---------------------------------------------------------------------------


def test_w40_distrib_la_plan_legs_capability_dispatch(monkeypatch):
    """plan.py uses PlatformLeg.node_devices, distributed_context/xla_allocator, and
    eigh_workspace_external across _effective_per_node, decide_route, and _measured_rounds."""
    import importlib
    from distrib_la import _cusolvermp, workspace
    from distrib_la import resolve
    from lxkit import memory
    plan_mod = importlib.import_module("distrib_la.plan")

    # 1. _effective_per_node reads LEGS[plat].node_devices (8 on ROCM, 4 on CUDA, 4 fallback on CPU/empty).
    monkeypatch.setattr(memory, "run", lambda: {})
    assert plan_mod._effective_per_node("ROCM") == 8
    assert plan_mod._effective_per_node("CUDA") == 4
    assert plan_mod._effective_per_node("cpu") == 4
    assert plan_mod._effective_per_node("") == 4

    # 2. decide_route._unopened_ctx_bytes charges unopened context on CUDA (cuda_async, 3.6 GB)
    #    and charges 0 on ROCm (distributed_context=0.0, BFC arena) without touching _cusolvermp.
    m4_rocm = _fake_mesh(2, 2, "ROCM")
    m4_cuda = _fake_mesh(2, 2, "CUDA")
    monkeypatch.setattr(memory, "contexts", lambda **_kw: memory.Term(3.6 * _GB, source="mock ctx"))
    monkeypatch.setattr(_cusolvermp, "has_context", lambda _m: False)

    # Pick n=12288, nb=1 on P=4 (above ELPA's calibrated 11264 P=4 crossover so both legs prefer
    # distributed-face on speed), with room=20 GiB and provider_bytes=18 GiB: fits distributed
    # workspace + 0 ctx (ROCm) while unopened 3.6 GB ctx exceeds room on CUDA (local-batch ~13.3 GB fits).
    dec_rocm = plan_mod.decide_route(
        "eigh", nb=1, n=12288, dtype=np.complex128, mesh=m4_rocm, room=20 * _GIB,
        whole_mesh_available=True, provider_bytes=18 * _GIB, platform="ROCM",
    )
    dec_cuda = plan_mod.decide_route(
        "eigh", nb=1, n=12288, dtype=np.complex128, mesh=m4_cuda, room=20 * _GIB,
        whole_mesh_available=True, provider_bytes=18 * _GIB, platform="CUDA",
    )
    assert dec_rocm.route == "distributed-face"
    assert dec_rocm.workspace_bytes == 18 * _GIB
    # On CUDA, 18 GiB + 3.6 GB = 22.93 GB > 20 GiB room -> refuses distributed-face in favor of local-batch.
    assert dec_cuda.route == "local-batch"

    # 3. _measured_rounds consults eigh_workspace_external: calls local_eigh_workspace on CUDA, skips on ROCm.
    ws_calls: list[str] = []
    monkeypatch.setattr(workspace, "local_eigh_workspace", lambda *a, **k: ws_calls.append("eigh") or 0)
    monkeypatch.setattr(workspace, "local_lu_workspace", lambda *a, **k: ws_calls.append("lu") or 0)

    n = 16
    tight_room = plan_mod.analytic_op_bytes("eigh", n) - 1
    dummy_a = SimpleNamespace(shape=(n, n), dtype=np.dtype("complex128"))

    for plat, mesh_obj, want_calls in (("ROCM", m4_rocm, []), ("CUDA", m4_cuda, ["eigh"])):
        ws_calls.clear()
        monkeypatch.setattr(resolve, "mesh_platform", lambda _m, _p=plat: _p)
        monkeypatch.setattr(plan_mod, "mesh_platform", lambda _m, _p=plat: _p)
        p = plan_mod.Plan(
            op="eigh", requested="distributed", backend=plan_mod.ONE_DEVICE,
            mesh=mesh_obj, n=n, in_sharding=None, batch_in_sharding=None,
            requested_batched_route="auto", budget_bytes=tight_room,
        )
        monkeypatch.setattr(plan_mod.Plan, "_library_plan", lambda self: self)
        _ = plan_mod._measured_rounds(p, dummy_a, (), single=True)
        assert ws_calls == want_calls


# ---------------------------------------------------------------------------
# 5. isdf.core Mode-1 capability gating & AST audit (zero raw CUDA/ROCM branches)
# ---------------------------------------------------------------------------


def test_w40_isdf_core_capability_gating_and_ast_audit():
    """isdf.core._c_q_parent_program gates m1_eq_win via kconv_backend == 'mathdx'
    (preserving lines 1809-1821 ROCm permutation_sort_simplifier fix) and capability-refactored
    files contain zero ad-hoc plat == 'CUDA'/'ROCM' branches."""
    core_src = (_REPO / "src/isdf/core.py").read_text(encoding="utf-8")
    core_tree = ast.parse(core_src, filename="src/isdf/core.py")

    fn_node = next(
        n for n in ast.walk(core_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_c_q_parent_program"
    )
    fn_src = ast.get_source_segment(core_src, fn_node) or ""
    assert "kconv_parent_supports_equal_windows(mesh, kgrid, ns=hs)" in fn_src
    assert 'mesh_platform(mesh) == "CUDA"' not in fn_src

    # Verify lines 1809-1821 ROCm permutation_sort_simplifier fix stays intact.
    assert "permutation_sort_simplifier" in core_src

    # AST audit: no raw == 'CUDA' / != 'CUDA' / == 'ROCM' comparisons remain in the
    # capability-refactored functions (excluding pre-F1 getattr(..., leg.key == "CUDA") fallbacks).
    audited_functions = [
        ("services/distrib_la/src/distrib_la/_cholesky_face.py", {
            "resolve_cholesky_face_backend", "cholesky_workspace_bytes",
        }),
        ("services/distrib_la/src/distrib_la/plan.py", {
            "_effective_per_node", "decide_route", "_measured_rounds",
        }),
        ("src/common/memory_plan.py", {
            "_evaluate_gw_stage_model", "build_gw_memory_plan",
            "build_kmeans_memory_plan", "build_downfold_memory_plan",
        }),
        ("src/gw/w_dyson.py", {
            "dyson_lu_workspace", "dyson_contexts", "_dyson_route_plan",
        }),
        ("src/isdf/core.py", {"_c_q_parent_program"}),
    ]

    for rel, fn_names in audited_functions:
        src = (_REPO / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.FunctionDef) and node.name in fn_names):
                continue
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Compare):
                    continue
                vals = [sub.left, *sub.comparators]
                has_plat_lit = any(
                    isinstance(v, ast.Constant) and v.value in ("CUDA", "ROCM")
                    for v in vals
                )
                if not has_plat_lit:
                    continue
                # Only allowed form is pre-F1 fallback `leg.key == "CUDA"` inside getattr().
                is_leg_key_fallback = (
                    isinstance(sub.left, ast.Attribute)
                    and sub.left.attr == "key"
                    and len(sub.ops) == 1
                    and isinstance(sub.ops[0], ast.Eq)
                )
                assert is_leg_key_fallback, (
                    f"raw platform string compare in {rel}:{sub.lineno} ({node.name}): "
                    f"{ast.unparse(sub)}"
                )
