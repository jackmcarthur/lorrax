"""Unit tests for Wave 39 provably sound zero-compile pricing pre-filters & prewarm hooks.

Covers all 6 pre-filter sites (and 2 runtime ``wait_prewarm_ready`` hooks) using
lightweight analytic / monkeypatched fixtures so tests execute in < 2 s without
heavy XLA compiles:

- Site 1: ``gw.response_bank._dyson_phase_lower_bound`` & ``device_groups(require_all=True)``
- Site 2: ``distrib_la.plan._route_c_round_floor_bytes`` & ``Plan._admitted``
- Site 3: ``gw._bank_coulomb._coulomb_local_floor_bytes`` & ``_select_coulomb_program`` / ahead paths
- Site 4: ``isdf.core`` 4A / 4B / 4C pre-filters & ``c_q_from_psi_sm`` prewarm wait
- Site 5: ``gw._bank_quadrature._resolve_stream_program`` (exact ``room`` vs bucketed) & prewarm wait
- Site 6: ``gw.gw_init_vcoul``, ``distrib_la.nonnegative._admit_fused``, ``bse.w_ladder.dyson_close_tile``
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest


class _FakeMesh(SimpleNamespace):
    """Mesh stand-in usable as a cache key, as ``jax.sharding.Mesh`` is."""

    __hash__ = object.__hash__


def _fake_mesh(px: int = 2, py: int = 2, *, platform: str = "cpu"):
    devs = tuple(SimpleNamespace(platform=platform, id=i) for i in range(px * py))
    return _FakeMesh(
        shape={"x": px, "y": py},
        size=px * py,
        axis_names=("x", "y"),
        local_devices=devs,
        devices=np.asarray(devs, dtype=object).reshape(px, py),
    )


def _fake_face_sharding(px: int = 2, py: int = 2, *, ndim: int = 3):
    def _shard_shape(shape):
        if ndim == 3:
            return (int(shape[0]), int(shape[1]) // px, int(shape[2]) // py)
        return (int(shape[0]) // px, int(shape[1]) // py)

    return SimpleNamespace(shard_shape=_shard_shape)


def _fake_batch_sharding(ranks: int = 4):
    def _shard_shape(shape):
        return (int(shape[0]) // ranks, int(shape[1]), int(shape[2]))

    return SimpleNamespace(shard_shape=_shard_shape)


# ---------------------------------------------------------------------------
# Site 1 — gw.response_bank._dyson_phase_lower_bound & device_groups pre-filter
# ---------------------------------------------------------------------------

def test_site1_dyson_phase_lower_bound_soundness_and_zero_local_ws(monkeypatch):
    from gw import response_bank as rb

    def _forbid_local_ws(*args, **kwargs):
        raise AssertionError("pre-filter must NEVER call response_dense_workspace(..., layout='local')")

    monkeypatch.setattr(rb, "response_dense_workspace", _forbid_local_ws)

    mesh = _fake_mesh(2, 2)
    nq, n = 6, 32
    held = 16 * nq * n * n // mesh.size
    face_sh = _fake_face_sharding(2, 2, ndim=3)
    batch_sh = _fake_batch_sharding(4)
    r_abs = SimpleNamespace(shape=(nq, n, n), dtype=np.complex128, sharding=face_sh)
    bp = -(-nq // mesh.size) * mesh.size
    h_abs = SimpleNamespace(shape=(bp, n, n), dtype=np.complex128, sharding=batch_sh)
    contact = SimpleNamespace(shape=(1, n, n), dtype=np.complex128, sharding=face_sh)
    contact_b = 16 * n * n // mesh.size

    # Plain charge case: exact 3 * held resident lower bound, 0 workspace.
    lb_plain = rb._dyson_phase_lower_bound(r_abs, r_abs, mesh, nq=nq, n=n)
    assert lb_plain == (3 * held, 0)

    # Local-batch held_roots (padded bp >= nq): min(r_b, h_b) == held -> 3 * held.
    lb_local = rb._dyson_phase_lower_bound(r_abs, h_abs, mesh, nq=nq, n=n)
    assert lb_local == (3 * held, 0)

    # Extra contact operand + mirrored case: strictly <= actual argument + kept bytes.
    lb_extra = rb._dyson_phase_lower_bound(
        r_abs, r_abs, mesh, nq=nq, n=n, extra=(contact,), mirrored=True,
    )
    from runtime.tiles import TILE_BYTES
    expected_mirror = 2 * held + min(int(TILE_BYTES), 2 * rb.MIRROR_TILE_STACKS * held)
    assert lb_extra == (3 * held + contact_b + expected_mirror, 0)

    # Non-resident VSource returns (0, 3 * face_b).
    staged_src = SimpleNamespace(is_resident=False)
    monkeypatch.setattr("gw.v_source.is_v_source", lambda obj: obj is staged_src)
    assert rb._dyson_phase_lower_bound(staged_src, staged_src, mesh, nq=nq, n=n) == (
        0, 3 * (16 * n * n // mesh.size),
    )

    # Missing sharding returns (0, 0); row mismatch raises ValueError.
    assert rb._dyson_phase_lower_bound(object(), object(), mesh, nq=nq, n=n) == (0, 0)
    with pytest.raises(ValueError, match="Dyson phase roots"):
        rb._dyson_phase_lower_bound(r_abs, r_abs, mesh, nq=nq + 1, n=n)

    # Verify _dyson_phase itself was left untouched and device_groups pre-checks before _dyson_phase.
    src_sample = inspect.getsource(rb._produce_sample_bank_impl)
    idx_lb = src_sample.index("_dyson_phase_lower_bound(")
    idx_line = src_sample.index("selection, selection_resident, selection_workspace, line_layout = _admit_line_selection(")
    idx_dyson = src_sample.index("d_phase = _dyson_phase(")
    assert idx_lb < idx_dyson
    assert idx_line < idx_dyson
    assert "_pre_over_room(" in src_sample


# ---------------------------------------------------------------------------
# Site 2 — distrib_la.plan._route_c_round_floor_bytes & Plan._admitted
# ---------------------------------------------------------------------------

def test_site2_route_c_round_floor_and_plan_admitted_pruning(monkeypatch):
    import importlib
    plan_mod = importlib.import_module("distrib_la.plan")
    from distrib_la import workspace as ws_mod
    from lxkit import memory

    mesh = _fake_mesh(2, 2, platform="cpu")
    nb, n = 16, 64
    dtype = np.dtype(np.complex128)
    item = dtype.itemsize
    real_item = 8
    mat_b = n * n * item
    out_lb = (nb * mat_b) // 4 + nb * n * real_item

    monkeypatch.setattr(ws_mod, "local_eigh_workspace", lambda m, share, side, dt, batched=False: 1000 * int(share))

    # r=1, share=4 -> active_mats=4
    assert plan_mod._route_c_round_floor_bytes(mesh, nb, n, dtype, 1, 4, phase="first") == (
        out_lb + 4 * mat_b + 4000
    )
    # r=2, share=2 -> pipelined 2 * (2 // 2) = 2
    assert plan_mod._route_c_round_floor_bytes(mesh, nb, n, dtype, 2, 2, phase="first") == (
        out_lb + 2 * mat_b + 2000
    )
    # r=2, share=3 -> pipelined 2 * (3 // 2) = 2
    assert plan_mod._route_c_round_floor_bytes(mesh, nb, n, dtype, 2, 3, phase="first") == (
        out_lb + 2 * mat_b + 3000
    )
    # r=4, share=1 -> sequential 1
    assert plan_mod._route_c_round_floor_bytes(mesh, nb, n, dtype, 4, 1, phase="first") == (
        out_lb + 1 * mat_b + 1000
    )
    # retry phase -> non-pipelined share
    assert plan_mod._route_c_round_floor_bytes(mesh, nb, n, dtype, 2, 3, phase="retry") == (
        out_lb + 3 * mat_b + 3000
    )
    # ranks == 1 -> active_mats = 0
    mesh1 = _fake_mesh(1, 1, platform="cpu")
    assert plan_mod._route_c_round_floor_bytes(mesh1, nb, n, dtype, 1, nb, phase="first") == (
        nb * mat_b + nb * n * real_item + 1000 * nb
    )

    # Exercise Plan._admitted with mock _executable counting compiled rounds.
    p = object.__new__(plan_mod.Plan)
    object.__setattr__(p, "mesh", mesh)
    A = SimpleNamespace(shape=(nb, n, n), dtype=dtype)
    compiled_rounds: list[int] = []

    def _fake_executable(prog, _args):
        r = prog
        compiled_rounds.append(r)
        share = dict(plan_mod.eigh_rounds(nb, 4, 1))[r]
        # True compiled bytes strictly >= floor (add +512 overhead).
        actual_xla = (
            plan_mod._route_c_round_floor_bytes(mesh, nb, n, dtype, r, share, phase="first")
            - 1000 * share + 512
        )
        return SimpleNamespace(
            rounds=r,
            memory_analysis=lambda: SimpleNamespace(
                temp_size_in_bytes=actual_xla, output_size_in_bytes=0, alias_size_in_bytes=0,
            ),
        )

    monkeypatch.setattr(plan_mod, "_executable", _fake_executable)
    monkeypatch.setattr(memory, "run", lambda: {"budget": 1 << 30})
    monkeypatch.setattr(memory, "_agree", lambda v: v)
    admit_seen: list[list[str]] = []
    orig_admit = memory.admit

    def _spy_admit(stage, routes, room_arg, **kw):
        admit_seen.append([name for name, _ in routes])
        return orig_admit(stage, routes, room_arg, **kw)

    monkeypatch.setattr(memory, "admit", _spy_admit)

    # Case 1: room == 0 -> all tries[:-1] pruned (0 compiles for them), tries[-1] preserved!
    compiled_rounds.clear()
    admit_seen.clear()
    chosen_r, exe = p._admitted(lambda phase, r: r, A, 1, "first", room_bytes=0)
    assert chosen_r == 4
    assert exe.rounds == 4
    assert admit_seen == [["4 round(s)"]]
    assert set(compiled_rounds) == {4}

    # Case 2: room strictly between r=2 floor and r=1 floor -> r=1 pruned, r=2 compiled!
    f1 = plan_mod._route_c_round_floor_bytes(mesh, nb, n, dtype, 1, 4, phase="first")
    f2 = plan_mod._route_c_round_floor_bytes(mesh, nb, n, dtype, 2, 2, phase="first")
    mid_room = f2 + 1024
    assert f2 <= mid_room < f1
    compiled_rounds.clear()
    admit_seen.clear()
    chosen_r, _ = p._admitted(lambda phase, r: r, A, 1, "first", room_bytes=mid_room)
    assert chosen_r == 2
    assert admit_seen == [["2 round(s)", "4 round(s)"]]
    assert 1 not in compiled_rounds

    # Case 3: exact boundary room == f1 -> r=1 NOT pruned (strict '>' only!).
    compiled_rounds.clear()
    admit_seen.clear()
    p._admitted(lambda phase, r: r, A, 1, "first", room_bytes=f1)
    assert admit_seen == [["1 round(s)", "2 round(s)", "4 round(s)"]]
    assert 1 in compiled_rounds


# ---------------------------------------------------------------------------
# Site 3 — gw._bank_coulomb._coulomb_local_floor_bytes & selection/ahead guards
# ---------------------------------------------------------------------------

def test_site3_coulomb_local_floor_and_selection_and_ahead_guards(monkeypatch):
    import distrib_la
    from gw import _bank_coulomb as bc
    from gw import response_bank as rb
    from lxkit import memory

    mesh = _fake_mesh(2, 2, platform="cpu")
    n, batch = 32, 6
    mat_b = n * n * 16
    face_b = mat_b // 4
    local_b = -(-batch // 4)  # 2

    # Forbid response_dense_workspace(..., "local") inside floor helper!
    def _forbid_dense_ws(mesh_xy, side, b, layout, *, with_eigh, eigh_plan=None):
        if layout == "local":
            raise AssertionError("pre-filter must NEVER call response_dense_workspace(..., 'local')")
        return {"gemm": 0, "eigh": 0, "total": 0}

    monkeypatch.setattr(rb, "response_dense_workspace", _forbid_dense_ws)

    # Case A: _LocalCoulombProgram
    local_prog = bc._LocalCoulombProgram(
        SimpleNamespace(lower=None), lambda: None, "local",
    )
    floor_a = bc._coulomb_local_floor_bytes(local_prog, batch, n, np.complex128, mesh)
    assert floor_a == 2 * batch * face_b + 2 * local_b * mat_b

    # Case B: checked local sqrt_v with CUDA ROUTE_BATCH_RESHARD eigh_plan
    cuda_mesh = _fake_mesh(2, 2, platform="gpu")
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "CUDA" if m is cuda_mesh else "CPU")
    monkeypatch.setattr(distrib_la, "local_eigh_workspace", lambda m, lb, side, dt, batched=False: 777 * int(lb) if m is cuda_mesh else 0)
    checked_batch = SimpleNamespace(
        dense_layout="local",
        eigh_plan=SimpleNamespace(backend="off", batched_route=distrib_la.ROUTE_BATCH_RESHARD),
    )
    floor_b_cuda = bc._coulomb_local_floor_bytes(checked_batch, batch, n, np.complex128, cuda_mesh)
    assert floor_b_cuda == 2 * batch * face_b + max(batch * face_b, mat_b) + 777 * local_b

    # Non-CUDA: eigh_ws_lb == 0
    floor_b_cpu = bc._coulomb_local_floor_bytes(checked_batch, batch, n, np.complex128, mesh)
    assert floor_b_cpu == 2 * batch * face_b + max(batch * face_b, mat_b)

    # Case B with distributed ctx plan
    monkeypatch.setattr(memory, "contexts", lambda: SimpleNamespace(at=lambda r: 9999))
    checked_dist_ctx = SimpleNamespace(
        dense_layout="local",
        eigh_plan=SimpleNamespace(backend="cusolvermp", batched_route="auto"),
    )
    floor_b_ctx = bc._coulomb_local_floor_bytes(checked_dist_ctx, batch, n, np.complex128, mesh)
    assert floor_b_ctx == 2 * batch * face_b + max(batch * face_b, mat_b) + 9999

    # Exercise _select_coulomb_program: room == 0 -> prunes "local" with 0 local compiles!
    compiled_layouts: list[str] = []
    dist_prog = SimpleNamespace(dense_layout="distributed", eigh_plan=SimpleNamespace(backend="native2d", batched_route="auto"))

    def _fake_compiled(kern, args, ahead=False):
        compiled_layouts.append(getattr(kern, "dense_layout", "?"))
        return SimpleNamespace(
            memory_analysis=lambda: SimpleNamespace(
                temp_size_in_bytes=128, output_size_in_bytes=128, alias_size_in_bytes=0,
                argument_size_in_bytes=0,
            ),
            as_text=lambda: "",
        )

    monkeypatch.setattr(rb, "_compiled", _fake_compiled)
    monkeypatch.setattr(rb, "_coulomb_algebra", lambda m, side, nl, cand, r, nb=None: dist_prog)
    monkeypatch.setattr(
        "runtime.aot_memory.compiled_price",
        lambda *, compiled, extra, ranks, face, source, contexts: memory.priced(
            floor_a + 100 if "local" in source else 500, source,
        ),
    )

    vals = SimpleNamespace(shape=(batch, n, n), dtype=np.dtype(np.complex128))
    chosen = bc._select_coulomb_program(local_prog, vals, mesh_xy=mesh, n_logical=n, layout="local", room=0)
    assert chosen is dist_prog
    assert compiled_layouts == ["distributed"]

    # Boundary room == floor_a -> strict '>' does NOT prune "local" (so price("local")
    # legitimately calls response_dense_workspace)!
    compiled_layouts.clear()
    monkeypatch.setattr(rb, "response_dense_workspace", lambda *a, **kw: {"gemm": 0, "eigh": 0, "total": 0})
    bc._select_coulomb_program(local_prog, vals, mesh_xy=mesh, n_logical=n, layout="local", room=floor_a)
    assert compiled_layouts[0] == "local"

    # Exercise compile_coulomb_roots_ahead: tight room switches doomed local -> distributed
    # without calling response_dense_workspace(..., "local")!
    monkeypatch.setattr(rb, "response_dense_workspace", _forbid_dense_ws)
    compiled_layouts.clear()
    monkeypatch.setattr("common.gpu_utils.shared_device_room", lambda _stage: 100)
    monkeypatch.setattr(bc, "_packed_v", lambda m, nq_v, side: SimpleNamespace(shape=(nq_v, side, side)))
    monkeypatch.setattr(
        rb, "_coulomb_algebra",
        lambda m, side, nl, cand, r, nb=None: local_prog if cand == "local" else dist_prog,
    )
    basis = SimpleNamespace(n_packed=n, n_logical=n)
    meta = SimpleNamespace(mu_basis=basis, tangential_capacity=None, host_staging_plan=None)
    bc.compile_coulomb_roots_ahead(meta, None, mesh, batch)
    assert compiled_layouts == ["distributed"]


# ---------------------------------------------------------------------------
# Site 4 — isdf.core 4A / 4B / 4C pre-filters & c_q_from_psi_sm prewarm wait
# ---------------------------------------------------------------------------

def test_site4_charge_factor_prefilters_and_w24l_contract(monkeypatch):
    from distrib_la import workspace as ws_mod
    from isdf import core as isdf_core
    from lxkit import memory

    # Hard guard from test_unit_w24l_memory_model_unification.py:307
    src_factor = inspect.getsource(isdf_core._factor_c_q_face)
    assert "agreed_chunk(int(room))" not in src_factor
    # Runtime wait_prewarm_ready() hook in c_q_from_psi_sm
    src_cct = inspect.getsource(isdf_core.c_q_from_psi_sm)
    assert "wait_prewarm_ready()" in src_cct

    mesh = _fake_mesh(2, 2, platform="gpu")
    nq, n = 8, 32
    dtype = np.dtype(np.complex128)
    mat_b = n * n * 16
    slice_b = mat_b // 4
    qm_b = nq * slice_b

    import distrib_la
    monkeypatch.setattr(ws_mod, "local_eigh_workspace", lambda m, sh, side, dt, batched=False: 500 * int(sh))
    monkeypatch.setattr(distrib_la, "local_eigh_workspace", lambda m, sh, side, dt, batched=False: 500 * int(sh))

    # 4A: r=1 share=2 -> qm_b + 2*mat_b + 1000; r=2 share=1 -> qm_b + 1*mat_b + 500
    assert isdf_core._charge_factor_round_floor_bytes(mesh, nq, n, dtype, 1, 2) == qm_b + 2 * mat_b + 1000
    assert isdf_core._charge_factor_round_floor_bytes(mesh, nq, n, dtype, 2, 1) == qm_b + 1 * mat_b + 500

    # 4B: try_bq=8 -> share_b=2 -> 2*8*slice_b + 2*mat_b + 1000
    assert isdf_core._charge_factor_batched_spill_floor_bytes(mesh, 8, n, dtype) == (
        2 * 8 * slice_b + 2 * mat_b + 1000
    )

    # 4C: 2*slice_b + native_whole + ctx_b
    monkeypatch.setattr(isdf_core, "_charge_factor_workspace", lambda eig, sh, dt, *, first, force_distributed: 1234)
    monkeypatch.setattr(memory, "contexts", lambda: SimpleNamespace(at=lambda p: 4000))
    assert isdf_core._charge_factor_whole_floor_bytes(SimpleNamespace(), mesh, n, dtype) == (
        2 * slice_b + 1234 + 4000
    )

    # Verify 4A/4B/4C pruning behavior on source structure + boundary invariant:
    # 4C only fires when spill_1q_phase == 'first' (never when spill_1q_phase == 'whole' -> test_w35 safe!)
    assert "if can_1q_spill and spill_1q_phase == 'first':" in src_factor
    assert "_charge_factor_round_floor_bytes(" in src_factor
    assert "_charge_factor_batched_spill_floor_bytes(" in src_factor
    assert "_charge_factor_whole_floor_bytes(" in src_factor


def test_site4_factor_c_q_face_4a_4b_4c_skip_compiles_and_preserve_fallback(mesh_2x2, monkeypatch):
    import distrib_la
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import q_store as q_store_mod
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import aot_memory as aot_mem

    mesh = mesh_2x2
    nq, n = 8, 32
    dtype = np.dtype(np.complex128)
    face_sh = NamedSharding(mesh_2x2, P(None, "x", "y"))

    # 4B: _try_batched_spill skips compiling doomed try_bq on host-spilled C_q.
    prog_calls: list[tuple] = []

    _dt = dtype

    class _FakeSpillStore:
        is_resident = False
        tier = "host"
        shape = (nq, n, n)
        dtype = _dt
        sharding = face_sh
        raw = None

    monkeypatch.setattr(q_store_mod, "wrap_q_store", lambda obj, mesh_xy=None: _FakeSpillStore())
    monkeypatch.setattr(isdf_core, "_charge_factor_room_plan", lambda *a, **kw: (100, 100, True))
    monkeypatch.setattr(isdf_core, "_is_accel_mesh", lambda _m: True)
    monkeypatch.setattr(isdf_core, "_choose_host_spill_eigh_batch", lambda *a, **kw: 8)
    monkeypatch.setattr(distrib_la, "local_eigh_workspace", lambda *a, **kw: 0)
    monkeypatch.setattr(isdf_core, "_charge_factor_workspace", lambda *a, **kw: 0)

    class _FakeEig:
        is_native = False
        backend = "cusolvermp"
        batched_route = distrib_la.ROUTE_BATCH_RESHARD
        requested_batched_route = "auto"
        budget_bytes = 100
        capacity_refusal = None

        def stack_route(self, shape, dt, traced=False):
            return SimpleNamespace(route=distrib_la.ROUTE_BATCH_RESHARD, rounds=1, per_rank=-(-shape[0] // 4))

    monkeypatch.setattr(distrib_la, "plan", lambda *a, **kw: _FakeEig())

    def _fake_prog(operand, m, nl, rc, rm, rds, **kw):
        prog_calls.append((tuple(operand.shape), rds, kw.get("prefer_local_batch"), kw.get("force_distributed")))
        return (_FakeEig(), SimpleNamespace(), lambda phase: SimpleNamespace(phase=phase))

    monkeypatch.setattr(isdf_core, "_charge_factor_program", _fake_prog)
    monkeypatch.setattr(aot_mem, "compiled_price", lambda **kw: memory.priced(50, kw["source"]))
    monkeypatch.setattr(aot_mem, "agreed_chunk", lambda v: v)

    # Stop right after memory.admit returns to inspect what _try_batched_spill compiled!
    class _StopAfterAdmit(Exception):
        pass

    admit_routes_seen: list[list[str]] = []

    def _stop_admit(stage, routes, room_arg, *a, **kw):
        admit_routes_seen.append([name for name, _ in routes])
        raise _StopAfterAdmit()

    monkeypatch.setattr(memory, "admit", _stop_admit)
    with pytest.raises(_StopAfterAdmit):
        isdf_core._factor_c_q_face(object(), mesh, n, consume=True)
    # Both try_bq=8 and try_bq=4 floors exceed room=100 -> 0 batched-spill compiles!
    assert prog_calls == []
    assert admit_routes_seen == [["1-q host spill"]]

    # 4A + 4C: resident C_q with room=0 -> 4A prunes all resident route-(c) rounds and
    # 4C omits 'whole' when spill_1q_phase=='first', leaving '1-q host spill' as fallback!
    prog_calls.clear()
    admit_routes_seen.clear()

    class _FakeResStore:
        is_resident = True
        tier = "device"
        shape = (nq, n, n)
        dtype = _dt
        sharding = face_sh
        raw = SimpleNamespace(shape=(nq, n, n), dtype=_dt, sharding=face_sh)

    monkeypatch.setattr(q_store_mod, "wrap_q_store", lambda obj, mesh_xy=None: _FakeResStore())
    monkeypatch.setattr(isdf_core, "_charge_factor_room_plan", lambda *a, **kw: (0, 0, False))
    monkeypatch.setattr(isdf_core, "_choose_host_spill_eigh_batch", lambda *a, **kw: 1)
    monkeypatch.setattr(isdf_core, "_charge_factor_is_dist_face", lambda *a, **kw: True)
    monkeypatch.setattr(memory, "contexts", lambda: SimpleNamespace(at=lambda p: 1000))

    with pytest.raises(_StopAfterAdmit):
        isdf_core._factor_c_q_face(object(), mesh, n, consume=True)
    # stream_1q_first=True -> 'first' is the 1-q donated program, while 4C omits 'whole'!
    assert admit_routes_seen == [["first", "1-q host spill"]]
    assert prog_calls == []

    # When spill_1q_phase == 'whole' (prefer_local_batch=True), 4A prunes doomed resident rounds
    # while 4C MUST keep 'whole' (preserving test_w35 contract) and non-empty fallback!
    admit_routes_seen.clear()
    monkeypatch.setattr(isdf_core, "_charge_factor_room_plan", lambda *a, **kw: (0, 0, True))
    with pytest.raises(_StopAfterAdmit):
        isdf_core._factor_c_q_face(object(), mesh, n, consume=True)
    assert admit_routes_seen == [["whole", "1-q host spill"]]
    assert prog_calls == []


# ---------------------------------------------------------------------------
# Site 5 — gw._bank_quadrature exact room threshold & wait_prewarm_ready hook
# ---------------------------------------------------------------------------

def test_site5_quadrature_exact_room_and_prewarm_wait(monkeypatch):
    from common import stage_plan as sp_mod
    from gw import _bank_quadrature as bq
    from gw import response_bank as rb

    mesh = _fake_mesh(2, 2)
    built_layouts: list[str] = []

    def _build(layout):
        built_layouts.append(layout)
        return f"kern_{layout}"

    state = {
        "mesh": mesh,
        "build": _build,
        "native": 0,
        "axis_min_bytes": 1500,
        "force": None,
        "variants": {},
        "last_layout": None,
    }

    # plan_room=1000 < axis_min=1500 <= room=2000: must STILL pick 'axis' (never over-reject at bucket!)
    monkeypatch.setattr(sp_mod, "resolve_room", lambda *a, **kw: (2000, 1000))
    monkeypatch.setattr(rb, "_program_compiled", lambda k, args, ahead=False: k)
    chosen_ahead = bq._resolve_stream_program(state, (), ahead=True)
    assert chosen_ahead == "kern_axis"
    assert built_layouts == ["axis"]

    # axis_min=1500 > room=1499: prunes 'axis' directly and compiles 'face' with 0 'axis' compiles!
    built_layouts.clear()
    state["variants"].clear()
    monkeypatch.setattr(sp_mod, "resolve_room", lambda *a, **kw: (1499, 1000))
    chosen_ahead2 = bq._resolve_stream_program(state, (), ahead=True)
    assert chosen_ahead2 == "kern_face"
    assert built_layouts == ["face"]

    # Runtime wait_prewarm_ready() hook at entry of integrate_response_group.
    from ffi import fft as ffi_fft
    prewarm_calls: list[bool] = []
    monkeypatch.setattr(ffi_fft, "wait_prewarm_ready", lambda *a, **kw: prewarm_calls.append(True) or 0)
    monkeypatch.setattr(bq, "_integrate_block_passes", lambda *a, **kw: "sentinel")
    res = bq.integrate_response_group(
        None, None, mesh, {}, {"passes": []}, q_ids=(0,), execute=None, receipt={},
    )
    assert res == "sentinel"
    assert prewarm_calls == [True]


# ---------------------------------------------------------------------------
# Site 6A — gw.gw_init_vcoul._canonical_coulomb_full_floor_bytes
# ---------------------------------------------------------------------------

def test_site6a_canonical_coulomb_full_floor_bytes_and_wiring():
    from gw import gw_init_vcoul as vc

    n_mu, ranks = 32, 4
    m = (n_mu * n_mu * 16) // ranks
    assert vc._canonical_coulomb_full_floor_bytes(8, n_mu, np.complex128, ranks, reciprocity=True) == 2 * m
    assert vc._canonical_coulomb_full_floor_bytes(8, n_mu, np.complex128, ranks, reciprocity=False) == m
    assert vc._canonical_coulomb_full_floor_bytes(1, n_mu, np.complex128, ranks, reciprocity=True) == m
    assert vc._canonical_coulomb_full_floor_bytes(1, n_mu, np.complex128, ranks, reciprocity=False) == 0

    src = inspect.getsource(vc._canonical_coulomb_stats)
    assert "len(routes) > 1" in src
    assert "_canonical_coulomb_full_floor_bytes(" in src
    assert 'routes = [("parents", _price_parents)]' in src


# ---------------------------------------------------------------------------
# Site 6B — distrib_la.nonnegative._admit_fused (never _principal!)
# ---------------------------------------------------------------------------

def test_site6b_nonnegative_admit_fused_prefilter_and_principal_untouched(monkeypatch):
    from distrib_la import nonnegative as nn
    from lxkit import memory

    mesh = _fake_mesh(2, 2, platform="cpu")
    cuda_mesh = _fake_mesh(2, 2, platform="gpu")
    n = 64
    linear_1d = SimpleNamespace(backend="one_device")
    linear_dist = SimpleNamespace(backend="native2d")

    # CPU: 16 * n * n (2 * 8 * n * n)
    assert nn._admit_fused_local_floor_bytes(mesh, n, np.float64, linear_1d) == 16 * n * n
    # CUDA with one_device: 16 * n * n + local_lu_workspace
    monkeypatch.setattr(nn, "mesh_platform", lambda m: "CUDA" if m is cuda_mesh else "CPU")
    monkeypatch.setattr(nn, "local_lu_workspace", lambda m, side, dt: 4321)
    assert nn._admit_fused_local_floor_bytes(cuda_mesh, n, np.float64, linear_1d) == 16 * n * n + 4321
    # CUDA with use_local=True (local_linear=None): vendor is 0 in _lower -> floor omits lu_ws!
    assert nn._admit_fused_local_floor_bytes(cuda_mesh, n, np.float64, None) == 16 * n * n

    # Exercise _admit_fused: when floor > room, _lower is called ONLY for distributed face!
    lowered_backends: list[str] = []
    monkeypatch.setattr(nn, "_fused_program", lambda *a, **kw: "prog")
    monkeypatch.setattr(nn, "resolve_backend", lambda *a, **kw: "native2d")
    monkeypatch.setattr(nn, "plan", lambda *a, **kw: linear_dist)

    def _fake_lower(fn, operands, m, label, *, linear=None, agree=False):
        bname = "local_none" if linear is None else linear.backend
        lowered_backends.append(bname)
        return (f"run_{bname}", memory.priced(20 * n * n if bname != "native2d" else 500, bname))

    monkeypatch.setattr(nn, "_lower", _fake_lower)
    operands = (SimpleNamespace(shape=(n, n), dtype=np.dtype(np.float64)),)

    # room == 0 -> local skipped (0 local compiles), distributed fallback returned!
    out = nn._admit_fused(mesh, n, n, linear_1d, operands, use_local=False, room=0)
    assert out == "run_native2d"
    assert lowered_backends == ["native2d"]

    # Exact boundary room == 16 * n * n -> strict '>' does NOT skip local!
    lowered_backends.clear()
    nn._admit_fused(mesh, n, n, linear_1d, operands, use_local=False, room=16 * n * n)
    assert lowered_backends[0] == "one_device"

    # _principal MUST remain untouched (test_unit_response_and_minimax.py:1250 pins it).
    assert "_admit_fused_local_floor_bytes" not in inspect.getsource(nn._principal)


# ---------------------------------------------------------------------------
# Site 6C — bse.w_ladder.dyson_close_tile
# ---------------------------------------------------------------------------

def test_site6c_bse_w_ladder_dyson_close_tile_prefilter(mesh_2x2, monkeypatch):
    import distrib_la
    from bse import w_ladder as wl
    from lxkit import memory

    mesh = mesh_2x2
    cuda_mesh = _fake_mesh(2, 2, platform="gpu")
    n = 32
    item = 16
    face_b = (n * n * item) // 4

    monkeypatch.setattr(distrib_la, "mesh_platform", lambda m: "CUDA" if m is cuda_mesh else "CPU")
    monkeypatch.setattr(distrib_la, "local_lu_workspace", lambda m, side, dt: 5555 if m is cuda_mesh else 0)

    assert wl._dyson_close_local_floor_bytes(mesh, n, np.complex128, slope_mode="none") == (
        face_b + 2 * n * n * item
    )
    assert wl._dyson_close_local_floor_bytes(mesh, n, np.complex128, slope_mode="dT") == (
        2 * face_b + 2 * n * n * item
    )
    assert wl._dyson_close_local_floor_bytes(cuda_mesh, n, np.complex128, slope_mode="v_dT") == (
        2 * face_b + 2 * n * n * item + 5555
    )

    # Exercise dyson_close_tile with mocked plan / _dyson_close_program:
    # when floor > room, build(one_device) is NEVER called!
    built_backends: list[str] = []

    class _FakePlan:
        def __init__(self, backend):
            self.backend = backend
            self.budget_bytes = 0

        def decision(self, *_a):
            return self.backend

        def external_lu_workspace(self, n, dtype, *, nrhs=None, cap=None, room=None):
            return 0

    monkeypatch.setattr(wl, "_DYSON_CACHE", {})
    monkeypatch.setattr("common.gpu_utils.device_budget_bytes", lambda: 1 << 30)
    monkeypatch.setattr(distrib_la, "room_or_exhausted", lambda r, **kw: r)
    monkeypatch.setattr(distrib_la, "resolve_backend", lambda *a, **kw: "native2d")
    monkeypatch.setattr(
        distrib_la, "plan",
        lambda op, m, *, backend="distributed", **kw: _FakePlan(
            "one_device" if backend == "distributed" else backend
        ),
    )
    monkeypatch.setattr(distrib_la, "provider_contexts", lambda _lin: memory.Term())

    class _FakeExec:
        def __init__(self, bname):
            self.bname = bname

        def __call__(self, *a):
            return f"exec_{self.bname}"

    class _FakeProg:
        def __init__(self, bname):
            self.bname = bname

        def lower(self, *ops):
            return SimpleNamespace(compile=lambda: _FakeExec(self.bname))

        def finish(self, _ops, res):
            return res

    monkeypatch.setattr(
        wl, "_dyson_close_program",
        lambda _m, lin, _n, *, slope_mode: (built_backends.append(lin.backend), _FakeProg(lin.backend))[1],
    )
    monkeypatch.setattr(
        "runtime.aot_memory.compiled_price",
        lambda *, compiled, extra, ranks, face, source, contexts: memory.priced(
            10_000_000 if getattr(compiled, "bname", "") == "one_device" else 500, source,
        ),
    )
    monkeypatch.setattr(memory, "book", lambda *a, **kw: None)

    class _FakeArr:
        def __init__(self):
            self.ndim = 2
            self.shape = (n, n)
            self.dtype = np.dtype(np.complex128)
            self.sharding = SimpleNamespace(mesh=mesh)

    T = _FakeArr()
    V = _FakeArr()
    res = wl.dyson_close_tile(T, V, room_bytes=0)
    assert res == "exec_native2d"
    assert built_backends == ["native2d"]

    # Boundary room == floor -> strict '>' does NOT skip one_device!
    built_backends.clear()
    wl._DYSON_CACHE.clear()
    floor_none = wl._dyson_close_local_floor_bytes(mesh, n, np.complex128, slope_mode="none")
    wl.dyson_close_tile(T, V, room_bytes=floor_none)
    assert built_backends[0] == "one_device"
