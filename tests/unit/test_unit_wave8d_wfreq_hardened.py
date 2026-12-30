"""Unit tests for Wave 8D W-frequency 1-GPU hardening and P0/P1/P2 audit fixes.

Covers:
1. ``Plan`` split-brain closure: ``_whole_mesh_usable()`` consistency across
   ``admits_local_batch``, ``_decide_stack``, ``stack_route``, ``known_route``,
   ``mesh_bytes``, and ``plan(..., nb=...)`` forwarding.
2. ``distrib_la.mesh_is_faster`` and ``decide_route`` guards (``nb <= 0``, ``n <= 0``,
   1x1 mesh, non-divisible ``n``, rectangular ``matmul`` mesh, explicit local backends,
   and CPU meshes without ScaLAPACK).
3. ``response_bank._LocalOrFaceProgram.resolve`` (``room=None``, non-divisible ``n``
   reason, rectangular mesh), lazy ``'local'`` pricing in
   ``tangential_execution.whole_parent_execution``, eager ``device_copy`` in
   ``_MemberPair.take``, and ``cd/sigma.py`` passing ``parents`` to ``dense_layout``.
4. ``tangential_directions._randomized_right_singular_vectors`` with empty and short
   ``rank_hint`` in both ``face`` and ``batch`` modes.
5. ``distrib_la._panel_matmul`` numerical parity (``< 1e-12``) across ``q in (1, 4)``,
   ``transa/transb``, ``active``, ``weighted``, ``partner``, real/complex, ``c is not None``,
   ``a_spin``/``b_spin``, CPU HLO axis-0 gather layout verification, and
   ``cuda_lhs_compiler_options`` platform gating.
"""
from __future__ import annotations

from dataclasses import replace
import importlib
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

import runtime as _runtime
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

assert _runtime is not None
jax.config.update("jax_enable_x64", True)

GIB = 1 << 30


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires >= 4 virtual CPU devices")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _mesh1x1() -> Mesh:
    return Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _mesh1x4() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires >= 4 virtual CPU devices")
    return Mesh(devs[:4].reshape(1, 4), ("x", "y"))


# ===========================================================================
# 1. Plan split-brain closure, _whole_mesh_usable(), and plan(..., nb=...)
# ===========================================================================

def test_plan_split_brain_closure_and_whole_mesh_usable(monkeypatch):
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")
    res = importlib.import_module("distrib_la.resolve")
    loader = importlib.import_module("distrib_la.loader")
    # Pre-import lazy submodules before patching res.mesh_platform so none capture the monkeypatch.
    for mod_name in (
        "distrib_la.workspace", "distrib_la.matmul", "distrib_la.matmul_plan", "distrib_la._panel_matmul",
    ):
        importlib.import_module(mod_name)

    mesh2x2 = _mesh2x2()
    mesh1x1 = _mesh1x1()

    pm._STACK_CLASSES.clear()
    pm._STACK_ROUTES.clear()
    try:
        # On an emulated 4-device CPU mesh (nproc=1, no liblorrax_ffi_host.so),
        # _whole_mesh_usable() MUST be False for a distributed->one_device plan.
        base_native = distrib_la.plan("eigh", mesh2x2, n=8192, backend="off", batched_route="auto")
        sized_cpu = replace(base_native, requested="distributed", backend="one_device", budget_bytes=64 * GIB)
        assert sized_cpu._whole_mesh_usable() is False
        assert sized_cpu.admits_local_batch(10 * GIB, nb=1, n=8192, dtype=np.complex128)[0] is True
        assert sized_cpu.stack_route((1, 8192, 8192), np.complex128).route == pm.ROUTE_BATCH_RESHARD

        # When budget_bytes is None, _measured_rounds cannot hand off to _library_plan(),
        # so _whole_mesh_usable() MUST be False even if the library backend is runnable.
        sized_nobudget = replace(sized_cpu, budget_bytes=None)
        with patch.object(res, "distributed_backend_available", return_value=True):
            assert sized_nobudget._whole_mesh_usable() is False
            assert sized_nobudget.admits_local_batch(10 * GIB, nb=1, n=8192, room=64 * GIB)[0] is True

        # Rectangular mesh -> _whole_mesh_usable() is False for distributed->one_device.
        rect_mesh = _mesh1x4()
        sized_rect = replace(sized_cpu, mesh=rect_mesh)
        with patch.object(res, "distributed_backend_available", return_value=True):
            assert sized_rect._whole_mesh_usable() is False

        # 1x1 mesh -> _whole_mesh_usable() is False.
        sized_1x1 = replace(sized_cpu, mesh=mesh1x1)
        assert sized_1x1._whole_mesh_usable() is False

        # Now simulate a real 2x2 CUDA mesh with runnable cuSOLVERMp (guards 2-5 pass, no ctx opened).
        monkeypatch.setattr(res, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(res, "_process_count", lambda: 4)
        monkeypatch.setattr(loader, "probe_target", lambda _t, _p: (True, ""))
        pm._STACK_CLASSES.clear()
        pm._STACK_ROUTES.clear()

        sized = distrib_la.plan("eigh", mesh2x2, backend="distributed", n=8192, budget_bytes=64 * GIB)
        assert sized.backend == "one_device"
        assert sized._measured_applies() is True
        assert sized._whole_mesh_usable() is True

        # Underfilled nb=1: admits_local_batch, stack_route, _decide_stack, and known_route ALL agree!
        ok_1, why_1 = sized.admits_local_batch(10 * GIB, nb=1, n=8192, dtype=np.complex128)
        sr_1 = sized.stack_route((1, 8192, 8192), np.complex128)
        ds_1 = sized._decide_stack("eigh", 1, 8192, np.complex128, "first")
        kr_1 = sized.known_route((1, 8192, 8192), np.complex128)
        assert ok_1 is False and "speed crossover" in why_1
        assert sr_1.route != pm.ROUTE_BATCH_RESHARD
        assert ds_1.route != pm.ROUTE_BATCH_RESHARD
        assert kr_1 != pm.ROUTE_BATCH_RESHARD
        assert sr_1.route == ds_1.route == kr_1 == pm.ROUTE_BACKEND_BATCHED

        # Full batch nb=4: admits_local_batch and stack_route BOTH pick local-batch / batch_reshard!
        ok_4, _ = sized.admits_local_batch(10 * GIB, nb=4, n=8192, dtype=np.complex128)
        sr_4 = sized.stack_route((4, 8192, 8192), np.complex128)
        assert ok_4 is True
        assert sr_4.route == pm.ROUTE_BATCH_RESHARD

        # Explicit one_device plan has NO whole-mesh library behind it.
        named = replace(sized, requested="one_device")
        assert named._whole_mesh_usable() is False
        assert named.admits_local_batch(10 * GIB, nb=1, n=8192, dtype=np.complex128)[0] is True
        assert named.stack_route((1, 8192, 8192), np.complex128).route == pm.ROUTE_BATCH_RESHARD

        # When probe_target reports cuSOLVERMp unavailable, _whole_mesh_usable() flips to False.
        monkeypatch.setattr(loader, "probe_target", lambda _t, _p: (False, "missing symbol"))
        assert sized._whole_mesh_usable() is False
    finally:
        pm._STACK_CLASSES.clear()
        pm._STACK_ROUTES.clear()


def test_plan_forwards_nb_to_resolve_backend(monkeypatch):
    """plan(..., nb=...) forwards nb to resolve_backend so ROCm ceiling exempts full batches."""
    import distrib_la
    res = importlib.import_module("distrib_la.resolve")
    loader = importlib.import_module("distrib_la.loader")

    mesh2x2 = _mesh2x2()
    monkeypatch.setattr(res, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(res, "_process_count", lambda: 4)
    monkeypatch.setattr(loader, "probe_target", lambda _t, _p: (True, ""))

    # On ROCm P=4, ONE_DEVICE_CEILING_BY_RANKS caps ("eigh", "ROCM") at 16384 for nb < P,
    # while exempting full batches nb >= P. At n=18432 with generous room (128 GiB):
    p_under = distrib_la.plan("eigh", mesh2x2, backend="distributed", n=18432, nb=1, budget_bytes=128 * GIB)
    p_full = distrib_la.plan("eigh", mesh2x2, backend="distributed", n=18432, nb=4, budget_bytes=128 * GIB)
    assert p_under.backend == "elpa"
    assert p_full.backend == "one_device"


# ===========================================================================
# 2. mesh_is_faster & decide_route guards
# ===========================================================================

def test_mesh_is_faster_and_decide_route_guards(monkeypatch):
    import distrib_la
    res = importlib.import_module("distrib_la.resolve")

    mesh2x2 = _mesh2x2()
    mesh1x1 = _mesh1x1()
    mesh1x4 = _mesh1x4()

    # mesh_is_faster basic bounds & geometry guards
    assert distrib_la.mesh_is_faster("matmul", 0, 12800, mesh2x2) is False
    assert distrib_la.mesh_is_faster("matmul", -1, 12800, mesh2x2) is False
    assert distrib_la.mesh_is_faster("matmul", 1, 0, mesh2x2) is False
    assert distrib_la.mesh_is_faster("matmul", 1, -16, mesh2x2) is False
    assert distrib_la.mesh_is_faster("matmul", 1, 12800, mesh1x1) is False
    # Non-divisible n -> False
    assert distrib_la.mesh_is_faster("matmul", 1, 12801, mesh2x2) is False
    assert distrib_la.mesh_is_faster("eigh", 1, 12801, mesh2x2) is False
    # Rectangular mesh for matmul -> False (panel_matmul requires px == py)
    assert distrib_la.mesh_is_faster("matmul", 1, 12800, mesh1x4) is False
    # Explicit local backends -> False
    for be in ("off", "one_device", "native"):
        assert distrib_la.mesh_is_faster("matmul", 1, 12800, mesh2x2, backend=be) is False
        assert distrib_la.mesh_is_faster("eigh", 1, 12800, mesh2x2, backend=be) is False
    # CPU mesh without ScaLAPACK: matmul True (pure JAX), eigh/solve_lu False
    assert distrib_la.mesh_is_faster("matmul", 1, 12800, mesh2x2) is True
    assert distrib_la.mesh_is_faster("eigh", 1, 12800, mesh2x2) is False
    assert distrib_la.mesh_is_faster("solve_lu", 1, 12800, mesh2x2) is False

    # decide_route workspace_bytes fast path & room=None path:
    # Non-divisible n and rectangular matmul mesh MUST NOT route to distributed panel_matmul.
    dec_nondiv = distrib_la.decide_route(
        "matmul", nb=1, n=12801, mesh=mesh2x2, room=64 * GIB, workspace_bytes=8 * GIB,
    )
    assert dec_nondiv.local_batch is True
    assert "does not tile mesh" in dec_nondiv.reason

    dec_rect = distrib_la.decide_route(
        "matmul", nb=1, n=12800, mesh=mesh1x4, room=64 * GIB, workspace_bytes=8 * GIB,
    )
    assert dec_rect.local_batch is True
    assert "square mesh" in dec_rect.reason

    dec_nondiv_noroom = distrib_la.decide_route(
        "matmul", nb=1, n=12801, mesh=mesh2x2, room=None, workspace_bytes=8 * GIB,
    )
    assert dec_nondiv_noroom.local_batch is True
    assert "does not tile mesh" in dec_nondiv_noroom.reason

    dec_rect_noroom = distrib_la.decide_route(
        "matmul", nb=1, n=12800, mesh=mesh1x4, room=None, workspace_bytes=8 * GIB,
    )
    assert dec_rect_noroom.local_batch is True
    assert "square mesh" in dec_rect_noroom.reason

    # Square divisible matmul with nb=1, n=12800 STILL picks distributed-face on speed crossover!
    dec_sq = distrib_la.decide_route(
        "matmul", nb=1, n=12800, mesh=mesh2x2, room=64 * GIB, workspace_bytes=8 * GIB,
    )
    assert dec_sq.local_batch is False
    assert dec_sq.route == "distributed-face"

    # With runnable distributed backend, eigh/solve_lu on divisible square mesh return True
    with patch.object(res, "distributed_backend_available", return_value=True):
        assert distrib_la.mesh_is_faster("eigh", 1, 12800, mesh2x2) is True
        assert distrib_la.mesh_is_faster("solve_lu", 1, 12800, mesh2x2) is True


# ===========================================================================
# 3. _LocalOrFaceProgram.resolve, whole_parent_execution lazy local, device_copy
# ===========================================================================

def test_local_or_face_program_resolve_edge_cases(monkeypatch):
    from distrib_la import Plan
    from gw import response_bank as rb

    mesh2x2 = _mesh2x2()
    mesh1x4 = _mesh1x4()

    calls = []

    class _FakeBuilder:
        def nosolve_for(self, name, use_local):
            calls.append((name, use_local))
            return NS(name=name, use_local=use_local)

    monkeypatch.setattr(rb, "_response_programs", lambda *a: _FakeBuilder())

    # (a) room=None with small divisible n=64, nb=4 -> local-batch (not crushed to room=0!)
    rb._VARIANTS.clear()
    Plan.reset_routing_decisions()
    monkeypatch.setattr(rb, "_dyson_room", lambda *_a: None)
    prog_small = rb._LocalOrFaceProgram(
        builder=(mesh2x2, 64, "distributed", "auto", 1.0, False, None),
        name="slope", stage="bank.test", ledger=None,
    )
    arr_small = jax.ShapeDtypeStruct((4, 64, 64), np.complex128)
    out_small = prog_small.resolve(arr_small)
    assert out_small.use_local is True

    # (b) Non-divisible n=65 on 2x2 with generous room -> use_local=False AND non-contradictory reason!
    rb._VARIANTS.clear()
    Plan.reset_routing_decisions()
    monkeypatch.setattr(rb, "_dyson_room", lambda *_a: 64 * GIB)
    prog_odd = rb._LocalOrFaceProgram(
        builder=(mesh2x2, 65, "distributed", "auto", 1.0, False, None),
        name="slope", stage="bank.test.odd", ledger=None,
    )
    arr_odd = jax.ShapeDtypeStruct((1, 65, 65), np.complex128)
    out_odd = prog_odd.resolve(arr_odd)
    assert out_odd.use_local is False
    decs = Plan.routing_decisions()
    assert decs[-1].route == "distributed-face"
    assert decs[-1].reason == "n not divisible by mesh"

    # (c) Rectangular 1x4 mesh with divisible n=12800, nb=1, generous room -> use_local=True (never panel_matmul!)
    rb._VARIANTS.clear()
    Plan.reset_routing_decisions()
    monkeypatch.setattr(rb, "_dyson_room", lambda *_a: 64 * GIB)
    prog_rect = rb._LocalOrFaceProgram(
        builder=(mesh1x4, 12800, "distributed", "auto", 1.0, False, None),
        name="moments", stage="bank.test.rect", ledger=None,
    )
    arr_rect = jax.ShapeDtypeStruct((1, 12800, 12800), np.complex128)
    out_rect = prog_rect.resolve(arr_rect)
    assert out_rect.use_local is True

    rb._VARIANTS.clear()


def test_whole_parent_execution_lazy_local_and_member_pair_device_copy():
    from gw import response_bank as rb, tangential_execution as ex
    from gw.tangential_recipe import CapacityLedger

    mesh = _mesh2x2()
    ledger = CapacityLedger(
        NS(nk_tot=1, nspinor=1, n_rmu=12800), mesh_xy=mesh, device_budget_bytes=60 * 10**9,
    )
    ledger.live_stages = ()

    # When mesh_first=True and 'face' fits, 'local' MUST NOT be priced eagerly!
    priced: list[str] = []

    def price_fits(execution):
        priced.append(execution)
        return (0, 10**9)

    chosen, _, _ = ex.whole_parent_execution(
        price_fits, ledger=ledger, whole=12800, mesh_first=True,
    )
    assert chosen == "face"
    assert priced == ["face"]

    # When mesh_first=True and 'face' overflows budget, lazy 'local' IS evaluated and chosen.
    priced.clear()

    def price_face_over(execution):
        priced.append(execution)
        return (0, 10**12 if execution == "face" else 10**9)

    chosen2, _, _ = ex.whole_parent_execution(
        price_face_over, ledger=ledger, whole=12800, mesh_first=True,
    )
    assert chosen2 == "local"
    assert priced == ["face", "local"]

    # _MemberPair.take(..., copy=True) uses lxkit.device_copy (returns an independent device buffer)
    face = NamedSharding(mesh, P(None, "x", "y"))
    v0 = jax.device_put(jnp.arange(16, dtype=jnp.complex128).reshape(1, 4, 4), face)
    v1 = jax.device_put(jnp.ones((1, 4, 4), dtype=jnp.complex128), face)
    pair = rb._MemberPair.__new__(rb._MemberPair)
    pair._q_rows = np.asarray([0])
    pair._pair = (v0, v1)
    copied = pair.take(0, [0], copy=True)
    assert copied is not v0
    np.testing.assert_array_equal(np.asarray(jax.device_get(copied)), np.asarray(jax.device_get(v0)))
    v0.delete()
    assert not copied.is_deleted()

    # cd/sigma.py forwards parents=max(1, int(nq_irr)) into rb.dense_layout
    import inspect
    from gw.cd import sigma as cd_sigma
    cd_src = inspect.getsource(cd_sigma)
    assert "rb.dense_layout(meta, config, mesh_xy, n, parents=" in cd_src


# ===========================================================================
# 4. tangential_directions._randomized_right_singular_vectors rank_hint guards
# ===========================================================================

@pytest.mark.parametrize("layout", ["face", "batch"])
def test_rsvd_empty_and_short_rank_hint_guards(layout: str):
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    n, cap, nq = 256, 48, 4
    rng = np.random.default_rng(20261231)
    left, right = (
        np.linalg.qr(rng.standard_normal((n, 64)) + 1j * rng.standard_normal((n, 64)))[0]
        for _ in range(2)
    )
    sv = np.concatenate([np.geomspace(1.0, 0.05, 16), np.geomspace(1e-5, 1e-9, 48)])
    w_np = np.stack([(left * sv[None, :]) @ right.conj().T for _ in range(nq)])
    spec = P(None, "x", "y") if layout == "face" else P(("x", "y"), None, None)
    w_dev = jax.device_put(jnp.asarray(w_np), NamedSharding(mesh, spec))
    eigh_plan = distrib_la.plan("eigh", mesh, backend="auto", n=n, budget_bytes=4 * GIB)
    col_ext = lambda c: max(2, -(-int(c) // 2) * 2)

    q_ref, s_ref = td._randomized_right_singular_vectors(
        w_dev, 1e-2, eigh_plan=eigh_plan, column_extent=col_ext, max_rank=cap, rank_hint=None,
    )
    q_ref_h = np.asarray(jax.device_get(q_ref))

    # Empty rank_hint=[] and short rank_hint=[16] MUST NOT raise ValueError / IndexError.
    for hint in ([], [16], (x for x in (16,))):
        q_h, s_h = td._randomized_right_singular_vectors(
            w_dev, 1e-2, eigh_plan=eigh_plan, column_extent=col_ext, max_rank=cap, rank_hint=hint,
        )
        q_arr = np.asarray(jax.device_get(q_h))
        assert [int(x.size) for x in s_h] == [int(x.size) for x in s_ref] == [16] * nq
        for b in range(nq):
            a0, a1 = q_ref_h[b, :, :16], q_arr[b, :, :16]
            assert np.linalg.norm(a0 @ a0.conj().T - a1 @ a1.conj().T) < 1e-12


# ===========================================================================
# 5. _panel_matmul parity, HLO layout, and cuda_lhs_compiler_options
# ===========================================================================

def test_panel_matmul_comprehensive_parity_hlo_and_lhs_options():
    import distrib_la
    from distrib_la._panel_matmul import _interleaved_kernel, _interleaved_width, panel_matmul

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(8401)

    def _op(arr, mode):
        if mode == "N":
            return arr
        t = np.swapaxes(arr, -1, -2)
        return np.conj(t) if mode == "C" else t

    # (a) q in (1, 4), transa/transb in ('N', 'T', 'C'), real & complex
    for q in (1, 4):
        m, k, n = 24, 30, 20
        for dt in (np.float64, np.complex128):
            is_c = np.issubdtype(dt, np.complexfloating)
            mk = lambda sh: (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)).astype(dt) if is_c else rng.standard_normal(sh).astype(dt)
            for ta, tb in (("N", "N"), ("T", "N"), ("N", "C"), ("C", "T")):
                a_np = mk((q, m, k) if ta == "N" else (q, k, m))
                b_np = mk((q, k, n) if tb == "N" else (q, n, k))
                ref = _op(a_np, ta) @ _op(b_np, tb)
                out = panel_matmul(
                    jax.device_put(jnp.asarray(a_np), face),
                    jax.device_put(jnp.asarray(b_np), face),
                    mesh=mesh, panel_bytes=8192, transa=ta, transb=tb,
                )
                assert np.max(np.abs(np.asarray(jax.device_get(out)) - ref)) < 1e-12

    # (b) active bounds, weights, partner, and accumulator c (alpha, beta) for q in (1, 4)
    for q in (1, 4):
        m, k, n = 24, 30, 20
        a_np = rng.standard_normal((q, m, k)) + 1j * rng.standard_normal((q, m, k))
        b_np = rng.standard_normal((q, k, n)) + 1j * rng.standard_normal((q, k, n))
        w_np = rng.standard_normal((q, k)) + 1j * rng.standard_normal((q, k))
        c_np = rng.standard_normal((q, m, n)) + 1j * rng.standard_normal((q, m, n))
        bounds_np = np.asarray([[2 + b, k - 3 - b] for b in range(q)], dtype=np.int32)
        a_masked = np.zeros_like(a_np)
        for b in range(q):
            lo, hi = int(bounds_np[b, 0]), int(bounds_np[b, 1])
            a_masked[b, :, lo:hi] = a_np[b, :, lo:hi]

        ref_act = (a_masked * w_np[:, None, :]) @ b_np
        ref_part = (np.conj(a_masked) * w_np[:, None, :]) @ np.conj(b_np)
        out_p, out_q = panel_matmul(
            jax.device_put(jnp.asarray(a_masked), face),
            jax.device_put(jnp.asarray(b_np), face),
            mesh=mesh, panel_bytes=8192, bounds=jnp.asarray(bounds_np),
            weights=jnp.asarray(w_np), partner=True,
        )
        assert np.max(np.abs(np.asarray(jax.device_get(out_p)) - ref_act)) < 1e-12
        assert np.max(np.abs(np.asarray(jax.device_get(out_q)) - ref_part)) < 1e-12

        alpha, beta = 1.5 - 0.25j, -0.75 + 0.5j
        ref_c = beta * c_np + alpha * ((a_np * w_np[:, None, :]) @ b_np)
        out_c = panel_matmul(
            jax.device_put(jnp.asarray(a_np), face),
            jax.device_put(jnp.asarray(b_np), face),
            mesh=mesh, panel_bytes=8192, weights=jnp.asarray(w_np),
            c=jax.device_put(jnp.asarray(c_np), face), alpha=alpha, beta=beta,
        )
        assert np.max(np.abs(np.asarray(jax.device_get(out_c)) - ref_c)) < 1e-12

    # (c) a_spin > 0 & b_spin > 0 parity (fused single-transpose gather path)
    a_sh4 = NamedSharding(mesh, P(None, "x", None, "y"))
    b_sh4 = NamedSharding(mesh, P(None, "x", None, "y"))
    for ns in (1, 2):
        q, k, mu, nu = 2, 30, 12, 10
        a4 = rng.standard_normal((q, k, ns, mu)) + 1j * rng.standard_normal((q, k, ns, mu))
        b4 = rng.standard_normal((q, k, ns, nu)) + 1j * rng.standard_normal((q, k, ns, nu))
        w4 = rng.standard_normal((q, k)) + 1j * rng.standard_normal((q, k))
        a4_ref = np.transpose(a4, (0, 3, 2, 1)).reshape(q, mu * ns, k)
        b4_ref = np.transpose(b4, (0, 1, 3, 2)).reshape(q, k, nu * ns)
        ref4 = (a4_ref * w4[:, None, :]) @ b4_ref
        out4 = panel_matmul(
            jax.device_put(jnp.asarray(a4), a_sh4),
            jax.device_put(jnp.asarray(b4), b_sh4),
            mesh=mesh, panel_bytes=8192, weights=jnp.asarray(w4),
        )
        assert np.max(np.abs(np.asarray(jax.device_get(out4)) - ref4)) < 1e-12

    # (d) CPU HLO: both all-gathers in while body run along dimensions={0} with row-major layout
    for q in (1, 4):
        w = _interleaved_width(64, 2, 16)
        kern = _interleaved_kernel(mesh, q, 64, 64, 32, w)
        a_d = jax.device_put(jnp.ones((q, 64, 64), jnp.complex128), face)
        b_d = jax.device_put(jnp.ones((q, 64, 32), jnp.complex128), face)
        hlo = kern.lower(a_d, b_d).compile().as_text()
        ag_lines = [ln for ln in hlo.splitlines() if "all-gather(" in ln]
        assert len(ag_lines) >= 2
        assert all("dimensions={0}" in ln for ln in ag_lines)

    # (e) cuda_lhs_compiler_options: overlap_limit=2 on multi-GPU CUDA; None on ROCm/CPU/1x1
    class _Dev:
        def __init__(self, idx, plat, ver):
            self.id, self.platform, self.device_kind = idx, plat, ver
            self.client = NS(platform=plat, platform_version=ver)

    class _FakeMesh:
        def __init__(self, px, py, plat, ver):
            self.shape = {"x": px, "y": py}
            self.devices = np.array([_Dev(i, plat, ver) for i in range(px * py)], dtype=object).reshape(px, py)

    assert distrib_la.cuda_lhs_compiler_options(_FakeMesh(2, 2, "gpu", "cuda 13.0")) == {
        "xla_gpu_enable_latency_hiding_scheduler": True,
        "xla_gpu_experimental_parallel_collective_overlap_limit": 2,
    }
    assert distrib_la.cuda_lhs_compiler_options(_FakeMesh(1, 1, "gpu", "cuda 13.0")) is None
    assert distrib_la.cuda_lhs_compiler_options(_FakeMesh(2, 2, "gpu", "rocm 6.2")) is None
    assert distrib_la.cuda_lhs_compiler_options(mesh) is None


# ===========================================================================
# 6. Wave 8P-2 Critic Fixes: P0-3 ONE_DEVICE handoff + P2-2 rank_hint slice
# ===========================================================================

def test_p03_one_device_whole_mesh_handoff_and_library_plan(monkeypatch):
    """P0-3: _measured_rounds hands off on force_distributed_la, batch_reshard_underfilled,
    and checked retry; _decide_stack/stack_route/known_route/_decide handle ROUTE_SCAN;
    _library_plan preserves budget_bytes & requested_batched_route; _Decided passes nb."""
    import distrib_la
    from distrib_la import _result_check as rc
    from gw import response_bank as rb
    from lxkit import memory as lx_mem

    pm = importlib.import_module("distrib_la.plan")
    res = importlib.import_module("distrib_la.resolve")
    loader = importlib.import_module("distrib_la.loader")

    class _Dev:
        def __init__(self, idx, plat, kind):
            self.id, self.platform, self.device_kind = idx, plat, kind
            self.client = None

    class _MockMesh:
        def __init__(self, px, py, plat, kind):
            devs = [_Dev(i, plat, kind) for i in range(px * py)]
            self.shape = {"x": px, "y": py}
            self.size = px * py
            self.axis_names = ("x", "y")
            self.devices = np.array(devs, dtype=object).reshape(px, py)

    mesh2x2 = _mesh2x2()
    mesh8x8 = _MockMesh(8, 8, "gpu", "AMD Instinct MI250X")
    pm._STACK_CLASSES.clear()
    pm._STACK_ROUTES.clear()
    pm._LIBRARY_PLANS.clear()
    try:
        # (a) _measured_rounds hands off (returns 0) on LORRAX_FORCE_DISTRIBUTED_LA=1
        # even for a small matrix where prefer_speed is False and room is generous.
        monkeypatch.setattr(res, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(res, "_process_count", lambda: 4)
        monkeypatch.setattr(loader, "probe_target", lambda _t, _p: (True, ""))
        p_small = distrib_la.plan(
            "solve_lu", mesh2x2, backend="distributed", n=64, nb=4,
            batched_route="auto", budget_bytes=64 * GIB,
        )
        assert p_small.backend == "one_device" and p_small._measured_applies()
        a_small = jax.ShapeDtypeStruct((4, 64, 64), np.complex128)
        b_small = jax.ShapeDtypeStruct((4, 64, 64), np.complex128)
        assert pm._measured_rounds(p_small, a_small, (b_small,)) == 1
        with patch.object(lx_mem, "force_distributed_la", return_value=True):
            assert pm._measured_rounds(p_small, a_small, (b_small,)) == 0
        # Checked retry also hands off to whole-mesh (return 0)
        with patch.object(pm, "in_checked_retry", return_value=True):
            assert pm._measured_rounds(p_small, a_small, (b_small,)) == 0

        # (b) _measured_rounds hands off (return 0) on batch_reshard_underfilled (P=64, nb=2, n=2048)
        # even where prefer_speed is False and local memory easily fits.
        from distrib_la import _collectives as dla_coll
        monkeypatch.setattr(res, "mesh_platform", lambda _m: "ROCM")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "ROCM")
        monkeypatch.setattr(res, "_process_count", lambda: 64)
        monkeypatch.setattr(pm, "NamedSharding", lambda m, spec: (m, spec))
        monkeypatch.setattr(dla_coll, "warm_mesh_cliques", lambda _m: None)
        p_64_lu = distrib_la.plan(
            "solve_lu", mesh8x8, backend="distributed", n=2048, nb=64,
            batched_route="auto", budget_bytes=64 * GIB,
        )
        assert p_64_lu.backend == "one_device"
        a_uf = jax.ShapeDtypeStruct((2, 2048, 2048), np.complex128)
        b_uf = jax.ShapeDtypeStruct((2, 2048, 2048), np.complex128)
        assert pm._measured_rounds(p_64_lu, a_uf, (b_uf,)) == 0

        # (c) _decide_stack, stack_route, known_route, and _decide handle ROUTE_SCAN on ONE_DEVICE->ELPA
        # At P=64 (8x8 ROCM), n=8192 (<= 8192 ceiling), nb=4 (< 64//4=16 -> underfilled):
        # tile = 16 MiB, ELPA extra = 3 * 3 * 16 MiB = 144 MiB > 128 MiB -> ROUTE_SCAN!
        p_64_eigh = distrib_la.plan(
            "eigh", mesh8x8, backend="distributed", n=8192, nb=64,
            batched_route="auto", budget_bytes=64 * GIB,
        )
        assert p_64_eigh.backend == "one_device" and p_64_eigh._whole_mesh_usable()
        sr_scan = p_64_eigh.stack_route((4, 8192, 8192), np.complex128)
        ds_scan = p_64_eigh._decide_stack("eigh", 4, 8192, np.complex128, "first")
        kr_scan = p_64_eigh.known_route((4, 8192, 8192), np.complex128)
        assert sr_scan.route == ds_scan.route == kr_scan == pm.ROUTE_SCAN

        a_scan = jax.ShapeDtypeStruct((4, 8192, 8192), np.complex128)
        assert p_64_eigh._decide(a_scan, (), traced=False) == ("one_device", pm.ROUTE_SCAN, 0)

        # Explicit ROUTE_BATCH_RESHARD on ONE_DEVICE->ELPA ALSO agrees on ROUTE_SCAN when underfilled!
        p_64_br = replace(p_64_eigh, requested_batched_route=pm.ROUTE_BATCH_RESHARD)
        assert p_64_br.stack_route((4, 8192, 8192), np.complex128).route == pm.ROUTE_SCAN
        assert p_64_br.known_route((4, 8192, 8192), np.complex128) == pm.ROUTE_SCAN

        # _library_plan preserves budget_bytes (and keys cache on it) & maps batch_reshard -> "auto"
        lib_br = p_64_br._library_plan()
        assert lib_br.backend == "elpa"
        assert lib_br.requested_batched_route == "auto"
        assert lib_br.budget_bytes == 64 * GIB
        p_64_small_room = replace(p_64_eigh, budget_bytes=16 * GIB)
        lib_small = p_64_small_room._library_plan()
        assert lib_small is not lib_br
        assert lib_small.budget_bytes == 16 * GIB

        # RoomExhausted plan hands off to _library_plan without GATE distrib_la_room
        ex = pm.RoomExhausted("test_stage", 80 * GIB, 64 * GIB)
        p_ex = replace(p_64_eigh, budget_bytes=0, room_exhausted=ex)
        lib_ex = p_ex._library_plan()
        assert lib_ex.budget_bytes == 0 and lib_ex.room_exhausted == ex

        # Plan.batched on ROUTE_SCAN hands off to _library_plan().batched() (never _scan_over_single!)
        handoff_calls = []
        fake_lib = NS(batched=lambda *a, **k: (handoff_calls.append(a[0].shape), "LIB_OK")[1])
        with patch.object(pm.Plan, "_library_plan", return_value=fake_lib), \
             patch.object(pm.Plan, "_scan_over_single", side_effect=AssertionError("must hand off")):
            assert p_64_eigh.batched(a_scan) == "LIB_OK"
        assert handoff_calls == [(4, 8192, 8192)]

        # (d) response_bank._Decided.resolve forwards nb=nb into _dyson_plan -> distrib_la.plan
        seen_nb = []
        orig_plan = distrib_la.plan

        def _spy_plan(op, m, *, nb=None, **kw):
            seen_nb.append((op, nb))
            return orig_plan(op, m, nb=nb, **kw)

        rb._VARIANTS.clear()
        monkeypatch.setattr(res, "mesh_platform", lambda _m: "cpu")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "cpu")
        monkeypatch.setattr(rb, "_dyson_room", lambda *_a: 8 * GIB)
        monkeypatch.setattr(rb, "_response_programs", lambda *_a: NS(
            program_for=lambda name, fn, q_chunk=None: NS(name=name, q_chunk=q_chunk),
            program_for_local=lambda name: NS(name=name),
        ))
        decided = rb._Decided(
            builder=(mesh2x2, 8, "off", "auto", 1.0, False, None),
            name="value",
            ledger=None,
        )
        with patch.object(distrib_la, "plan", side_effect=_spy_plan):
            decided.resolve(
                jax.ShapeDtypeStruct((3, 8, 8), np.complex128),
                jax.ShapeDtypeStruct((3, 8, 8), np.complex128),
            )
        assert seen_nb == [("solve_lu", 3)]
        assert rc is not None
    finally:
        pm._STACK_CLASSES.clear()
        pm._STACK_ROUTES.clear()
        pm._LIBRARY_PLANS.clear()
        rb._VARIANTS.clear()


def test_p22_line_selection_slices_rank_hint_to_eff_real(monkeypatch):
    """P2-2: LineSelection.select slices parents[:eff_real] for rank_hint so padding slots never pollute max."""
    from gw import tangential_directions as td

    sel = td.LineSelection.__new__(td.LineSelection)
    sel.nq = 4
    sel.ordered = False
    sel.symmetric_complex = False
    sel.mesh = _mesh2x2()
    sel.extent = lambda c: int(c)
    sel.families = [{"name": "charge", "index": 0, "cross": False, "recipe": {}, "logical_n": 16}]
    sel.plans = {"charge": None}
    sel._ranks = {
        ("charge", 0): 10,
        ("charge", 1): 14,
        ("charge", 2): 999,
        ("charge", 3): 777,
    }
    sel._rounds = {
        ("charge", 0): 1,
        ("charge", 1): 2,
        ("charge", 2): 99,
        ("charge", 3): 88,
    }
    monkeypatch.setattr(sel, "_cut", lambda ops: ({"charge": (ops[0], ops[1])}, None))
    seen_hints: list[list[int]] = []
    seen_rounds: list[list[int]] = []

    def _fake_line_sample_states(W, dW, recipe, *, rank_hint=None, rounds=None, **kw):
        seen_hints.append(list(rank_hint))
        seen_rounds.append(list(rounds))
        rounds[0], rounds[1] = 2, 3
        return {"counts": [11, 15], "states": []}

    monkeypatch.setattr(td, "line_sample_states", _fake_line_sample_states)
    sel.select(sid=0, operands=[object(), object()], real_rows=2, first_parent=0)
    assert seen_hints == [[10, 14]]
    assert seen_rounds == [[1, 2]]
    assert sel._ranks[("charge", 0)] == 11
    assert sel._ranks[("charge", 1)] == 15
    assert sel._ranks[("charge", 2)] == 999  # untouched padding slot
    assert sel._rounds[("charge", 0)] == 2
    assert sel._rounds[("charge", 1)] == 3
    assert sel._rounds[("charge", 2)] == 99  # untouched padding slot


def test_p01_matmul_real_partner_rectangular_mesh_and_divisibility():
    """P0-1: mixed float64/complex128 matmul on rectangular 2x4 mesh must match op(A) @ op(B)
    for all transa/transb (promoting on px!=py with trans!='N') and validate tiling first."""
    import distrib_la
    from distrib_la.matmul import _real_partner

    devs = jax.devices("cpu")
    if len(devs) < 8:
        pytest.skip("requires 8 virtual CPU devices for 2x4 rectangular mesh")
    mesh2x4 = Mesh(np.array(devs[:8]).reshape(2, 4), ("x", "y"))
    face = NamedSharding(mesh2x4, P(None, "x", "y"))
    face2d = NamedSharding(mesh2x4, P("x", "y"))

    rng = np.random.default_rng(20261230)
    m, k, n = 8, 8, 8

    def _op(arr, t):
        if t == "N":
            return arr
        out = np.swapaxes(arr, -1, -2)
        return out.conj() if t == "C" else out

    # Non-divisible shape must fail cleanly before _real_partner (even for 3 which 2*3=6 would mask).
    a_bad = jnp.asarray(rng.standard_normal((1, 3, 4)) + 1j * rng.standard_normal((1, 3, 4)))
    b_bad = jnp.asarray(rng.standard_normal((1, 4, 4)))
    with pytest.raises(ValueError, match="must tile"):
        distrib_la.matmul(a_bad, b_bad, mesh=mesh2x4, backend="off", batched_route="batch_reshard")

    # Direct _real_partner guard on px != py with trans != 'N'.
    a_c = jax.device_put(jnp.asarray(rng.standard_normal((1, k, m)) + 1j * rng.standard_normal((1, k, m))), face)
    b_r = jax.device_put(jnp.asarray(rng.standard_normal((1, k, n))), face)
    with pytest.raises(ValueError, match="square mesh"):
        _real_partner(a_c, b_r, mesh=mesh2x4, transa="C", transb="N", backend="off", batched_route="batch_reshard")

    # Full parity matrix across complex-left and complex-right, all transa/transb, alpha=1 and complex alpha.
    for left_complex in (True, False):
        for ta in ("N", "T", "C"):
            for tb in ("N", "T", "C"):
                a_shape = (2, m, k) if ta == "N" else (2, k, m)
                b_shape = (2, k, n) if tb == "N" else (2, n, k)
                a_np = rng.standard_normal(a_shape) + (1j * rng.standard_normal(a_shape) if left_complex else 0.0)
                b_np = rng.standard_normal(b_shape) + (0.0 if left_complex else 1j * rng.standard_normal(b_shape))
                a_np = a_np.astype(np.complex128 if left_complex else np.float64)
                b_np = b_np.astype(np.float64 if left_complex else np.complex128)
                alpha = 0.7 - 0.3j if (ta == "C" and tb == "T") else 1.0
                got = distrib_la.matmul(
                    jax.device_put(jnp.asarray(a_np), face),
                    jax.device_put(jnp.asarray(b_np), face),
                    mesh=mesh2x4, alpha=alpha, transa=ta, transb=tb,
                    backend="off", batched_route="batch_reshard",
                )
                ref = alpha * (_op(a_np, ta) @ _op(b_np, tb))
                np.testing.assert_allclose(np.asarray(got), ref, atol=1e-12)

    # Rank-2 parity on rectangular 2x4 mesh with transa='C'.
    a2 = (rng.standard_normal((k, m)) + 1j * rng.standard_normal((k, m))).astype(np.complex128)
    b2 = rng.standard_normal((k, n)).astype(np.float64)
    got2 = distrib_la.matmul(
        jax.device_put(jnp.asarray(a2), face2d),
        jax.device_put(jnp.asarray(b2), face2d),
        mesh=mesh2x4, transa="C", transb="N",
        backend="off", batched_route="batch_reshard",
    )
    np.testing.assert_allclose(np.asarray(got2), a2.conj().T @ b2, atol=1e-12)


def test_p02_decided_complement_solve_requires_square_divisible_mesh(monkeypatch):
    """P0-2: response_bank._Decided.resolve uses complement_solve only when even=True,
    px == py, and n % px == 0."""
    import distrib_la
    from gw import response_bank as rb

    devs = jax.devices("cpu")
    if len(devs) < 8:
        pytest.skip("requires 8 virtual CPU devices")
    mesh2x2 = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    mesh2x4 = Mesh(np.array(devs[:8]).reshape(2, 4), ("x", "y"))

    seen: list[tuple[str, bool]] = []
    orig_complement = distrib_la.complement_solve

    def _spy_complement(pivoted, *, mesh):
        fn = orig_complement(pivoted, mesh=mesh)
        fn._is_complement = True
        return fn

    monkeypatch.setattr(distrib_la, "complement_solve", _spy_complement)
    monkeypatch.setattr(rb, "_dyson_room", lambda *_a: 8 * GIB)
    monkeypatch.setattr(rb, "_response_programs", lambda *_a: NS(
        program_for=lambda name, fn, q_chunk=None: (
            seen.append((name, bool(getattr(fn, "_is_complement", False)))) or NS(name=name, q_chunk=q_chunk)
        ),
        program_for_local=lambda name: NS(name=name),
    ))
    rb._VARIANTS.clear()
    try:
        # 1. Square 2x2, divisible n=8, even=True -> complement_solve IS used, program.lu is None.
        d_sq = rb._Decided(
            builder=(mesh2x2, 8, "off", "auto", 1.0, False, None, False, True),
            name="value", ledger=None,
        )
        p_sq = d_sq.resolve(
            jax.ShapeDtypeStruct((2, 8, 8), np.complex128),
            jax.ShapeDtypeStruct((2, 8, 8), np.complex128),
        )
        assert seen[-1] == ("value", True) and p_sq.lu is None

        # 2. Rectangular 2x4, even=True -> complement_solve MUST NOT be used, program.lu is preserved.
        d_rect = rb._Decided(
            builder=(mesh2x4, 8, "off", "auto", 1.0, False, None, False, True),
            name="value", ledger=None,
        )
        p_rect = d_rect.resolve(
            jax.ShapeDtypeStruct((2, 8, 8), np.complex128),
            jax.ShapeDtypeStruct((2, 8, 8), np.complex128),
        )
        assert seen[-1] == ("value", False) and p_rect.lu is not None

        # 3. Square 2x2, non-divisible n=5, even=True -> complement_solve MUST NOT be used.
        d_odd = rb._Decided(
            builder=(mesh2x2, 5, "off", "auto", 1.0, False, None, False, True),
            name="value", ledger=None,
        )
        p_odd = d_odd.resolve(
            jax.ShapeDtypeStruct((2, 5, 5), np.complex128),
            jax.ShapeDtypeStruct((2, 5, 5), np.complex128),
        )
        assert seen[-1] == ("value", False) and p_odd.lu is not None
    finally:
        rb._VARIANTS.clear()


def test_p2_precompile_charge_factor_ahead_skips_float64_on_host_spill(monkeypatch):
    """P2: precompile_charge_factor_ahead with nq=1 skips speculative float64 compile when
    return_q_host_spill=True."""
    from isdf import core as isdf_core

    mesh = _mesh2x2()
    seen_dtypes = []
    monkeypatch.setattr(isdf_core, "_charge_factor_room_plan", lambda *_a, **_kw: (8 << 30, 8 << 30, True))
    monkeypatch.setattr(
        isdf_core, "_charge_factor_program",
        lambda abstract_c, *_a, **_kw: (
            seen_dtypes.append(str(abstract_c.dtype)) or (None, None, NS(start_ahead=lambda _p: None))
        ),
    )
    isdf_core.precompile_charge_factor_ahead(
        mesh_xy=mesh, nq=1, n_pad=8, n_log=8, return_q_host_spill=True, room_bytes=8 << 30,
    )
    assert seen_dtypes == ["complex128"]

    seen_dtypes.clear()
    isdf_core.precompile_charge_factor_ahead(
        mesh_xy=mesh, nq=1, n_pad=8, n_log=8, return_q_host_spill=False, room_bytes=8 << 30,
    )
    assert seen_dtypes == ["float64", "complex128"]


# ===========================================================================
# 9. Critic C1 Polish Fixes: P0-1, P0-2, P1-5, P2-2, P2-3
# ===========================================================================

def test_c1_p01_one_device_handoff_forwards_last_reload_and_solves_in_place(monkeypatch):
    """C1 P0-1: Plan.batched forwards last/reload on rounds==0 handoff to _library_plan();
    solves_in_place and _in_place_bytes resolve lib_be via _whole_mesh_backend()."""
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")
    res = importlib.import_module("distrib_la.resolve")
    loader = importlib.import_module("distrib_la.loader")
    cusmp = importlib.import_module("distrib_la._cusolvermp")
    ws_mod = importlib.import_module("distrib_la.workspace")

    mesh2x2 = _mesh2x2()
    pm._STACK_CLASSES.clear()
    pm._STACK_ROUTES.clear()
    pm._LIBRARY_PLANS.clear()
    try:
        monkeypatch.setattr(res, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(res, "_process_count", lambda: 4)
        monkeypatch.setattr(loader, "probe_target", lambda _t, _p: (True, ""))
        monkeypatch.setattr(cusmp, "solves_in_place", lambda: True)

        # Size-routed ONE_DEVICE -> cusolvermp eigh plan (n=16384 at tight room forces whole mesh).
        p = distrib_la.plan(
            "eigh", mesh2x2, backend="distributed", n=64, nb=4,
            batched_route="auto", budget_bytes=64 * GIB,
        )
        assert p.backend == "one_device" and p._whole_mesh_usable()
        assert p._whole_mesh_backend() == "cusolvermp"

        # 1. solves_in_place recognizes size-routed ONE_DEVICE -> cusolvermp when route_for == ROUTE_BACKEND_BATCHED
        monkeypatch.setattr(pm.Plan, "route_for", lambda self, shape, dt, traced=True: pm.ROUTE_BACKEND_BATCHED)
        assert p.solves_in_place((1, 64, 64), np.float64) is True

        # 2. _in_place_bytes replaces backend=lib_be ('cusolvermp') so workspace query prices cuSOLVERMp, not one_device
        seen_backends = []

        def _fake_ws_details(sized, op, shapes, dtype, **_kw):
            seen_backends.append((sized.backend, sized.n, sized.budget_bytes))
            return {"native_device_bytes": 128 << 20}

        monkeypatch.setattr(ws_mod, "_workspace_details", _fake_ws_details)
        monkeypatch.setattr(cusmp, "solve_layout", lambda n, _p: (n, 64))
        ipb = p._in_place_bytes(1, 64, np.float64)
        assert seen_backends == [("cusolvermp", 64, None)]
        assert ipb > (128 << 20)

        # 3. Plan.batched forwards last and reload explicitly across rounds==0 handoff
        forwarded = []

        class _FakeLib:
            def batched(self, A, *args, donate=False, compute_evecs=True, last=None, reload=None, **kw):
                forwarded.append((donate, compute_evecs, last, reload, kw))
                return ("ok", last, reload)

        reload_fn = lambda: None
        monkeypatch.setattr(pm.Plan, "_decide", lambda self, A, args, traced, route: ("one_device", route, 0))
        monkeypatch.setattr(pm.Plan, "_library_plan", lambda self: _FakeLib())
        face = NamedSharding(mesh2x2, P(None, "x", "y"))
        a_arr = jax.device_put(np.eye(64, dtype=np.float64)[None], face)
        out = p.batched(a_arr, donate=True, compute_evecs=True, last=16, reload=reload_fn)
        assert out == ("ok", 16, reload_fn)
        assert forwarded == [(True, True, 16, reload_fn, {})]
    finally:
        pm._STACK_CLASSES.clear()
        pm._STACK_ROUTES.clear()
        pm._LIBRARY_PLANS.clear()


def test_c1_p02_measured_rounds_whole_avail_false_and_library_not_built(monkeypatch):
    """C1 P0-2: _measured_rounds respects _whole_mesh_usable(n=n, backend=library), passes
    whole_mesh_available=False to decide_route, gates policy_handoff on whole_avail, and
    catches LibraryNotBuilt at both _library_plan() probe sites."""
    import distrib_la
    from lxkit import memory as lx_mem

    pm = importlib.import_module("distrib_la.plan")
    res = importlib.import_module("distrib_la.resolve")
    loader = importlib.import_module("distrib_la.loader")

    mesh2x2 = _mesh2x2()
    pm._STACK_CLASSES.clear()
    pm._STACK_ROUTES.clear()
    pm._LIBRARY_PLANS.clear()
    try:
        # 1. On a real Plan where probe_target returns False (unavailable library):
        #    _whole_mesh_usable is False -> decide_route receives whole_mesh_available=False
        #    and policy_handoff does NOT fire even under force_distributed_la=True.
        monkeypatch.setattr(res, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(res, "_process_count", lambda: 4)
        monkeypatch.setattr(loader, "probe_target", lambda _t, _p: (False, "not built"))

        p = distrib_la.plan(
            "solve_lu", mesh2x2, backend="distributed", n=64, nb=4,
            batched_route="auto", budget_bytes=64 * GIB,
        )
        assert p.backend == "one_device"
        assert p._whole_mesh_usable(n=64, backend="cusolvermp") is False

        seen_avail = []
        orig_decide_route = pm.decide_route

        def _spy_decide_route(*a, **kw):
            seen_avail.append(kw.get("whole_mesh_available"))
            return orig_decide_route(*a, **kw)

        monkeypatch.setattr(pm, "decide_route", _spy_decide_route)
        lib_calls = []
        monkeypatch.setattr(pm.Plan, "_library_plan", lambda self: lib_calls.append(1) or self)
        a_s = jax.ShapeDtypeStruct((4, 64, 64), np.complex128)
        b_s = jax.ShapeDtypeStruct((4, 64, 64), np.complex128)
        with patch.object(lx_mem, "force_distributed_la", return_value=True):
            r = pm._measured_rounds(p, a_s, (b_s,))
        assert seen_avail == [False]
        assert r == 1 and lib_calls == []

        # 2. Catch LibraryNotBuilt cleanly at BOTH policy_handoff (site 1) and room-exceeded (site 2)
        monkeypatch.setattr(loader, "probe_target", lambda _t, _p: (True, ""))
        monkeypatch.setattr(
            pm.Plan, "_library_plan",
            lambda self: (_ for _ in ()).throw(loader.LibraryNotBuilt("missing cusolvermp")),
        )
        # Site 1: policy_handoff triggers via force_distributed_la, LibraryNotBuilt caught -> local fallback rounds
        monkeypatch.setattr(
            pm, "decide_route",
            lambda *a, **kw: NS(local_batch=False, workspace_bytes=0, rounds=2)
            if kw.get("whole_mesh_available", True)
            else NS(local_batch=True, workspace_bytes=0, rounds=3),
        )
        with patch.object(lx_mem, "force_distributed_la", return_value=True):
            assert pm._measured_rounds(p, a_s, (b_s,)) == 3

        # Site 2: policy_handoff is False, candidates exceed tight room -> LibraryNotBuilt caught -> None
        p_tight = replace(p, budget_bytes=1)
        monkeypatch.setattr(pm, "_speed_prefers_distributed", lambda *a, **kw: (False, 1.0, 0.0))
        assert pm._measured_rounds(p_tight, a_s, (b_s,)) is None
    finally:
        pm._STACK_CLASSES.clear()
        pm._STACK_ROUTES.clear()
        pm._LIBRARY_PLANS.clear()


def test_c1_p15_p22_p23_w_dyson_nonmultiple_promotion_cache_key_and_block_inverse_local(monkeypatch):
    """C1 P1-5 / P2-2 / P2-3: w_dyson promotes non-multiple-of-P stacks at tier=0 when mesh is faster,
    distinctly keys _w_solve_cache for nb==P vs nb==P+1, and block_inverse_local accepts assume_hermitian."""
    from distrib_la.block_inverse import block_inverse_local
    from gw import w_dyson

    # P2-2: block_inverse_local accepts assume_hermitian=True/False with identical HPD inverse.
    rng = np.random.default_rng(202612)
    m = rng.standard_normal((2, 6, 6)) + 1j * rng.standard_normal((2, 6, 6))
    hpd = np.einsum("bij,bkj->bik", m, m.conj()) + 2.0 * np.eye(6)[None]
    inv_f = np.asarray(block_inverse_local(jnp.asarray(hpd), hermitian=True, assume_hermitian=False))
    inv_t = np.asarray(block_inverse_local(jnp.asarray(hpd), hermitian=True, assume_hermitian=True))
    np.testing.assert_allclose(inv_t, inv_f, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(inv_t @ hpd, np.broadcast_to(np.eye(6), (2, 6, 6)), atol=1e-12)

    # P2-3: _w_solve_cache keys (min(nb, P), nb % P != 0) separately for nb==4 vs nb==5 on P=4.
    import distrib_la
    mesh = _mesh2x2()
    seen_plan_nb = []

    def _fake_plan(op, mesh_xy, *, nb=None, **_kw):
        seen_plan_nb.append(nb)
        return NS(batched=lambda a, b, **_k: b, supports_donated_lu=False, backend="fake")

    w_dyson._w_solve_cache.clear()
    try:
        with patch.object(distrib_la, "plan", side_effect=_fake_plan):
            fn_4 = w_dyson._get_w_solve_fn(mesh, 4, 8, 8, mode="distributed", distrib_la_batched_route="auto")
            fn_5 = w_dyson._get_w_solve_fn(mesh, 5, 8, 8, mode="distributed", distrib_la_batched_route="auto")
        assert fn_4 is not fn_5
        assert seen_plan_nb == [4, 5]
        assert len(w_dyson._w_solve_cache) == 2
    finally:
        w_dyson._w_solve_cache.clear()

    # P1-5: tier==0 with nb=5 on P=4 enters decide_route and promotes when u_local < eta_mp,
    # while tier>0 (host_staged_tier=2) with nb=5 does not preempt choose_q_batch_width.
    from common import gpu_utils, stage_plan
    from lxkit import memory as lx_mem

    class _CudaDev:
        id, platform, device_kind, client = 0, "gpu", "NVIDIA A100", None

    cuda_mesh = NS(
        shape={"x": 2, "y": 2}, size=4, axis_names=("x", "y"),
        devices=np.array([[_CudaDev(), _CudaDev()], [_CudaDev(), _CudaDev()]], dtype=object),
    )
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 256 * GIB)
    monkeypatch.setattr(stage_plan, "resolve_room", lambda *_a, **_kw: (0, 200 * GIB))
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(distrib_la, "distributed_backend_available", lambda *_a, **_kw: True)
    monkeypatch.setattr(distrib_la, "supports_donated_distributed_la", lambda *_a, **_kw: True)
    monkeypatch.setattr(distrib_la, "resolve_backend", lambda *_a, **_kw: "cusolvermp")
    monkeypatch.setattr(w_dyson, "dyson_lu_workspace", lambda *_a, **_kw: lx_mem.Term(fixed=1 * GIB, source="mock"))
    monkeypatch.setattr(lx_mem, "run", lambda: {})
    monkeypatch.setattr(lx_mem, "admit", lambda _site, routes, _bud, **_kw: routes[0][0])

    # P1-5: tier==0 with nb=5 >= P=4 consults decide_route (honoring force_distributed_la / crossover),
    # while tier>0 (host_staged_tier=2) with nb=5 >= P=4 skips preemption to keep choose_q_batch_width.
    decide_nbs: list[int] = []
    orig_decide = distrib_la.decide_route

    def _spy_decide(*a, **kw):
        decide_nbs.append(int(kw.get("nb", 0)))
        return orig_decide(*a, **kw)

    monkeypatch.setattr(distrib_la, "decide_route", _spy_decide)
    with patch.object(lx_mem, "force_distributed_la", return_value=True):
        r_tier0, _, _ = w_dyson._dyson_route_plan("auto", 8192, 5, cuda_mesh, host_staged_tier=0)
        assert r_tier0 == "distributed"
        assert decide_nbs == [5]
        # On host_staged_tier=2 with nb=5 >= P=4, keeps local route priority (choose_q_batch_width).
        r_tier2, _, _ = w_dyson._dyson_route_plan("auto", 8192, 5, cuda_mesh, host_staged_tier=2)
        assert r_tier2 == "local"
        assert decide_nbs == [5]
    # Underfilled nb=1 < P=4 promotes on speed crossover on both tier=0 and tier=2.
    r_under, _, _ = w_dyson._dyson_route_plan("auto", 8192, 1, cuda_mesh, host_staged_tier=2)
    assert r_under == "distributed"
    assert decide_nbs == [5, 1]



