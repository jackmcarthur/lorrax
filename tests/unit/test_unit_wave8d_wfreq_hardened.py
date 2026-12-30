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
