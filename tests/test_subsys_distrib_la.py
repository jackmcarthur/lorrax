"""Consolidated distrib_la, native2d, CholQR2, batch_reshard & contract_bands regression suite.

Absorbs ``test_distrib_la_w2_fixes``, ``test_distrib_la_s2_fixes``, and
``test_w9_distrib_la_unify`` (100% behavioral/numerical/HLO parity preserved).
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _rand(rng, shape, dtype):
    x = rng.standard_normal(shape)
    return (x + 1j * rng.standard_normal(shape)).astype(dtype) if np.dtype(dtype).kind == "c" else x.astype(dtype)


def _make_row_blocks(rng: np.random.Generator, k: int, dim: int) -> dict[str, np.ndarray]:
    well = wf.cgrand(rng, k, dim)
    u, _, vh = np.linalg.svd(well, full_matrices=False)
    ill = (u * np.geomspace(1.0, 1e-11, k)) @ vh
    rankdef = well.copy()
    rankdef[-1] = 0.5 * rankdef[0] - 0.3j * rankdef[1]
    rankdef[-2] = 0.0
    return {"well": well, "ill": ill, "rankdef": rankdef, "zero": np.zeros((k, dim), np.complex128)}


# ---------------------------------------------------------------------------
# 1. Public exports, dead-code removal & analytic byte / routing model
# ---------------------------------------------------------------------------

def test_distrib_la_exports_and_dead_symbols_removed():
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")
    mm = importlib.import_module("distrib_la.matmul")

    for mod in (distrib_la, mm):
        assert not hasattr(mod, "contract_faces") and "contract_faces" not in mod.__all__
    for mod in (distrib_la, pm):
        assert not hasattr(mod, "_EIGH_SECONDS") and not hasattr(mod, "_eigh_seconds")

    required = (
        "chol_qr2", "batched_chol_qr2", "batched_gram_right_svd", "batched_hermitian_subspace_eigh",
        "distributed_chol_qr2", "analytic_op_bytes", "analytic_single_matrix_bytes",
        "decide_route", "RouteDecision", "RoutingDecision", "ANALYTIC_TILE_BYTES",
        "SINGLE_MATRIX_DISTRIBUTE_BYTES", "BATCH_EIGH_TILES", "ONE_DEVICE_LU_TILES",
        "CHOLESKY_LOCAL_TILES", "record_routing_decision", "routing_decisions",
        "reset_routing_decisions", "NATIVE2D", "ONE_DEVICE", "one_device_max_n",
        "one_device_round_n", "size_route_note",
    )
    all_set = set(distrib_la.__all__)
    for sym in required:
        assert sym in all_set and hasattr(distrib_la, sym)
    assert distrib_la.chol_qr2 is distrib_la.batched_chol_qr2
    assert distrib_la.SINGLE_MATRIX_DISTRIBUTE_BYTES == (3 * distrib_la.ANALYTIC_TILE_BYTES) // 2


def test_unified_analytic_op_bytes_and_uniform_routing(mesh2x2):
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")
    od = importlib.import_module("distrib_la._one_device")
    res = importlib.import_module("distrib_la.resolve")

    for dt, item in ((np.float64, 8), (np.complex128, 16)):
        n = 512
        for op, mult in (("eigh", 8), ("normal_eigh", 8), ("checked_eigh", 8), ("solve_lu", 5), ("cholesky", 4)):
            assert distrib_la.analytic_op_bytes(op, n, dt) == mult * n * n * item
        assert distrib_la.analytic_op_bytes("solve_lu", n, dt, width=64) == (3 * n * n + 2 * n * 64) * item
        for op in ("eigh", "solve_lu", "cholesky"):
            assert distrib_la.analytic_single_matrix_bytes(op, n, dt) == distrib_la.analytic_op_bytes(op, n, dt)
        for op in ("eigh", "solve_lu"):
            assert od.one_device_bytes(op, n, item) == distrib_la.analytic_op_bytes(op, n, itemsize=item)
        with pytest.raises(ValueError, match="one_device_bytes"):
            od.one_device_bytes("cholesky", n, item)
        for b, rounds in ((1, 1), (16, 1), (16, 2), (32, 4)):
            share = max(1, -(-(-(-b // rounds)) // 4))
            expected = share * 8 * n * n * item + -(-(b * n * n * item) // 4)
            assert distrib_la.analytic_op_bytes("eigh", n, dt, nb=b, ranks=4, rounds=rounds, include_face=True) == expected
            assert pm._stack_bytes("eigh", mesh2x2, b, n, dt, rounds) == expected

    gib = 1 << 30
    for op, plat in (("eigh", "CUDA"), ("solve_lu", "CUDA"), ("solve_lu", "ROCM")):
        max_n = res.one_device_max_n(op, plat, 4 * gib)
        assert max_n and distrib_la.analytic_op_bytes(op, max_n, itemsize=16) <= 4 * gib
        assert distrib_la.analytic_op_bytes(op, max_n + 1, itemsize=16) > 4 * gib

    cases = [
        ("eigh", 1, 512, np.complex128, 16 * gib, True),
        ("eigh", 1, 8192, np.complex128, 32 * gib, True),
        ("eigh", 1, 8192, np.complex128, 32 * gib, False),
        ("eigh", 1, 8192, np.complex128, 2 * gib, True),
        ("eigh", 16, 4096, np.complex128, 16 * gib, True),
        ("eigh", 16, 4096, np.complex128, 4 * gib, True),
        ("eigh", 16, 8192, np.complex128, 4 * gib, True),
        ("solve_lu", 1, 1024, np.complex128, 8 * gib, True),
        ("solve_lu", 1, 8192, np.complex128, 32 * gib, True),
        ("solve_lu", 8, 4096, np.complex128, 16 * gib, True),
        ("eigh", 4, 2048, np.float64, 8 * gib, True),
    ]
    for op, nb, n, dtype, room, whole_ok in cases:
        per_plat = {}
        for plat in ("CUDA", "ROCM", "cpu"):
            with patch.object(pm, "mesh_platform", return_value=plat):
                dec = distrib_la.decide_route(op, nb=nb, n=n, dtype=dtype, mesh=mesh2x2, room=room, whole_mesh_available=whole_ok)
            per_plat[plat] = (dec.route, dec.local_batch, dec.rounds, dec.per_rank, dec.workspace_bytes)
        assert per_plat["CUDA"] == per_plat["ROCM"] == per_plat["cpu"]

    assert distrib_la.decide_route("eigh", nb=1, n=512, dtype=np.complex128, mesh=mesh2x2, room=16 * gib).route == "local-batch"
    assert distrib_la.decide_route("eigh", nb=1, n=8192, dtype=np.complex128, mesh=mesh2x2, room=32 * gib).route == "distributed-face"
    assert distrib_la.decide_route("eigh", nb=16, n=4096, dtype=np.complex128, mesh=mesh2x2, room=16 * gib).route == "local-batch"
    assert distrib_la.decide_route("eigh", nb=16, n=8192, dtype=np.complex128, mesh=mesh2x2, room=4 * gib).route == "distributed-face"

    with patch.object(pm, "mesh_platform", return_value="CUDA"):
        plan_auto = distrib_la.plan("eigh", mesh2x2, n=512, backend="auto", budget_bytes=16 * gib)
        admitted, _ = plan_auto.admits_local_batch(distrib_la.analytic_op_bytes("eigh", 512, np.complex128), nb=1, n=512, dtype=np.complex128)
        assert admitted is True
        placed = pm.place("eigh", mesh2x2, 1, 512, np.complex128, 16 * gib, "cusolvermp",
                          lambda: plan_auto.mesh_bytes("eigh", 1, 512, np.complex128, "first"), "first")
        assert placed.route == "batch_reshard" and placed.rounds == 1


def test_unified_routing_ledger_and_cold_compile_cuts(mesh2x2, monkeypatch):
    import distrib_la
    from distrib_la import Plan
    pm = importlib.import_module("distrib_la.plan")
    mm = importlib.import_module("distrib_la.matmul")
    res = importlib.import_module("distrib_la.resolve")

    Plan.reset_routing_decisions()
    gib = 1 << 30
    with patch.object(res, "mesh_platform", return_value="CUDA"):
        assert res._size_route("eigh", mesh2x2, 512, 16 * gib) == distrib_la.ONE_DEVICE
    p = distrib_la.plan("eigh", mesh2x2, n=512, backend="auto", budget_bytes=16 * gib)
    assert p.stack_route((4, 512, 512), np.complex128, op="eigh", traced=False).route == "batch_reshard"
    assert distrib_la.decide_route("solve_lu", nb=1, n=8192, dtype=np.complex128, mesh=mesh2x2, room=32 * gib, stage="test.lu", record=True).route == "distributed-face"
    decisions = Plan.routing_decisions()
    assert decisions == distrib_la.routing_decisions() and len(decisions) >= 3
    assert {"eigh", "solve_lu"}.issubset({d.op for d in decisions})
    assert all(isinstance(d, distrib_la.RoutingDecision) and d.shape and d.reason for d in decisions)
    Plan.reset_routing_decisions()

    compiled_calls = []
    monkeypatch.setattr(pm, "compiled_bytes", lambda fn, *a, **k: compiled_calls.append(fn))
    assert pm._gathered_admitted(mesh2x2, (64, 64), np.complex128, None) is True
    assert pm._gathered_admitted(mesh2x2, (4096, 4096), np.complex128, None) is False
    assert pm._gathered_admitted(mesh2x2, (2048, 2048), np.complex128, 10 * gib) is True
    assert compiled_calls == []
    assert pm._reshard_stack_program("eigh", mesh2x2, (4, 32, 32), "complex128", 1, "first", None, False) is (
        pm._reshard_stack_program("eigh", mesh2x2, (4, 32, 32), "complex128", 1, "first", None, True))
    rb = mm.route_bytes(mesh2x2, (5, 32, 32), (5, 32, 32), np.complex128, route=mm.ROUTE_BATCH_RESHARD)
    assert rb is not None and rb > 0


# ---------------------------------------------------------------------------
# 2. Lazy cuSOLVERMp & local_lu_workspace handle cache
# ---------------------------------------------------------------------------

def test_cusolvermp_lazy_and_local_lu_workspace_caches_handle(mesh2x2, monkeypatch):
    from distrib_la import _cusolvermp, loader, workspace
    from lxkit import memory

    saved_cache, saved_run = dict(_cusolvermp._CTX_CACHE), dict(memory._RUN)
    try:
        _cusolvermp._CTX_CACHE.clear()
        monkeypatch.setattr(_cusolvermp, "_make_ctx", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected ctx")))
        with _cusolvermp.pricing_only():
            assert isinstance(_cusolvermp.context_key(mesh2x2), int)
        assert not _cusolvermp._CTX_CACHE
    finally:
        _cusolvermp._CTX_CACHE.clear(); _cusolvermp._CTX_CACHE.update(saved_cache)
        memory._RUN.clear(); memory._RUN.update(saved_run)

    calls = {"create": 0, "destroy": 0, "query": 0}
    def _create(ptr): calls["create"] += 1; ptr._obj.value = 0x1234; return 0
    def _destroy(_h): calls["destroy"] += 1; return 0
    def _zgetrf(_h, m, _n, _a, _lda, lp): calls["query"] += 1; lp._obj.value = m * 2; return 0
    def _dgetrf(_h, m, _n, _a, _lda, lp): calls["query"] += 1; lp._obj.value = m; return 0
    fake = SimpleNamespace(cusolverDnCreate=_create, cusolverDnDestroy=_destroy,
                           cusolverDnZgetrf_bufferSize=_zgetrf, cusolverDnDgetrf_bufferSize=_dgetrf)
    monkeypatch.setattr(workspace, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(loader, "get_lib", lambda _p: fake)
    workspace.local_lu_workspace.cache_clear()
    try:
        m = object()
        assert workspace.local_lu_workspace(m, 32, np.complex128) == 32 * 2 * 16
        assert workspace.local_lu_workspace(m, 64, np.complex128) == 64 * 2 * 16
        assert workspace.local_lu_workspace(m, 64, np.float64) == 64 * 8
        assert calls == {"create": 1, "destroy": 0, "query": 3}
    finally:
        workspace._CUSOLVER_DN_HANDLES.pop(id(fake), None)
        workspace.local_lu_workspace.cache_clear()


# ---------------------------------------------------------------------------
# 3. contract_bands split_reim, cyclic_to_block & batch_reshard
# ---------------------------------------------------------------------------

def test_contract_bands_split_reim_float64_lowering_and_parity(mesh2x2):
    from common.contract_bands import contract_bands_block_reshard
    nk, nb, mu, ns = 2, 8, 12, 2
    rng = np.random.default_rng(606)
    psi_l_np = _rand(rng, (nk, nb, ns, mu), np.complex128)
    psi_r_np = _rand(rng, (nk, ns, mu, nb), np.complex128)
    O_np = _rand(rng, (nk, ns, mu, ns, mu), np.complex128)
    ref_re = np.einsum("kmsu,ksutv,ktvn->kmn", np.conj(psi_l_np), O_np.real, psi_r_np)
    ref_im = np.einsum("kmsu,ksutv,ktvn->kmn", np.conj(psi_l_np), O_np.imag, psi_r_np)
    O = wf.put(O_np, mesh2x2, P(None, None, "x", None, "y"))

    for layout, l_spec, r_spec in (
        ("face", P(None, "x", None, "y"), P(None, None, "x", "y")),
        ("axis", P(None, None, None, "x"), P(None, None, "y", None)),
    ):
        proj = contract_bands_block_reshard(mesh2x2, channels="split_reim", layout=layout, face_shape=(nk, nb, mu, ns))
        psi_l, psi_r = wf.put(psi_l_np, mesh2x2, l_spec), wf.put(psi_r_np, mesh2x2, r_spec)
        s_re, s_im = proj(psi_l, O, psi_r)
        assert wf.rel_err(wf.gather(s_re), ref_re) < 1e-12
        assert wf.rel_err(wf.gather(s_im), ref_im) < 1e-12
        hlo = jax.jit(lambda f, o: proj.accumulate(f, o)).lower(proj.prepare(psi_l, psi_r), O).as_text()
        assert "dot_general" in hlo and "xf64>" in hlo


def test_cyclic_to_block_zero_padding_all_regimes(mesh2x2):
    from distrib_la._cyclic import cyclic_to_block

    def _check(mesh, p, C, mb, cols):
        n = p * C * mb
        Q = np.zeros((n, cols), np.float64)
        exp = np.zeros((n, cols), np.float64)
        for a in range(p):
            for c in range(C):
                g = c * p + a
                blk = (g * 100 + np.arange(mb)[:, None] * 10 + np.arange(cols)[None, :]).astype(np.float64)
                Q[a * C * mb + c * mb : a * C * mb + (c + 1) * mb] = blk
                exp[g * mb : (g + 1) * mb] = blk
        Q_sh = wf.put(Q, mesh, P("x", None))
        fn = jax.jit(jax.shard_map(
            lambda q: cyclic_to_block(q, n=n, p=p, mb=mb, axis="x"),
            mesh=mesh, in_specs=P("x", None), out_specs=P("x", None), check_vma=False))
        assert np.array_equal(wf.gather(fn(Q_sh)), exp)
        if C < p:
            assert "all_to_all" not in fn.lower(Q_sh).as_text()

    for C in (1, 2, 3, 5):
        _check(mesh2x2, 2, C, 4, 6)
    mesh_4 = Mesh(np.array(jax.devices()[:4]).reshape(4), ("x",))
    for C in (1, 2, 3, 4, 5, 7, 8, 9):
        _check(mesh_4, 4, C, 4, 5)


def test_batch_reshard_vectorized_local_batch_and_ops(mesh2x2):
    from distrib_la import _batch_reshard as br, matmul

    rng = np.random.default_rng(77)
    n = 24

    def _spd_norm(x):
        return (x @ jnp.swapaxes(x.conj(), -1, -2)) / jnp.linalg.norm(x, axis=(-2, -1), keepdims=True)

    A_div = _rand(rng, (8, n, n), np.complex128) + 3.0 * np.eye(n, dtype=np.complex128)[None]
    A_div_sh = wf.put(A_div, mesh2x2, P(None, "x", "y"))
    jitted = br.local_batch(_spd_norm, mesh2x2)
    assert "while" not in jitted.lower(A_div_sh).compile().as_text()
    ref_div = np.stack([(A_div[q] @ A_div[q].conj().T) / np.linalg.norm(A_div[q]) for q in range(8)])
    np.testing.assert_allclose(wf.gather(jitted(A_div_sh)), ref_div, rtol=1e-12, atol=1e-12)

    for nb in (1, 3, 5, 7):
        A_r = _rand(rng, (nb, n, n), np.complex128) + 3.0 * np.eye(n, dtype=np.complex128)[None]
        out_r = wf.gather(jitted(wf.put(A_r, mesh2x2, P(None, "x", "y"))))
        assert np.all(np.isfinite(out_r))
        ref_r = np.stack([(A_r[q] @ A_r[q].conj().T) / np.linalg.norm(A_r[q]) for q in range(nb)])
        np.testing.assert_allclose(out_r, ref_r, rtol=1e-12, atol=1e-12)

    for nb in (5, 8):
        M = _rand(rng, (nb, n, n), np.complex128)
        A_spd = np.einsum("qik,qjk->qij", M, M.conj()) + 2.0 * np.eye(n, dtype=np.complex128)[None]
        B = _rand(rng, (nb, n, 16), np.complex128)
        A_sh, B_sh = wf.put(A_spd, mesh2x2, P(None, "x", "y")), wf.put(B, mesh2x2, P(None, "x", "y"))
        np.testing.assert_allclose(wf.gather(br.batch_reshard_call("cholesky", mesh2x2, (A_sh,))),
                                   np.stack([np.linalg.cholesky(A_spd[q]) for q in range(nb)]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(wf.gather(br.batch_reshard_call("solve_lu", mesh2x2, (A_sh, B_sh))),
                                   np.stack([np.linalg.solve(A_spd[q], B[q]) for q in range(nb)]), rtol=1e-12, atol=1e-12)
        S_res, U_res = br.batch_reshard_call("polar", mesh2x2, (A_sh,), rcond=1e-12)
        S_out, U_out = wf.gather(S_res), wf.gather(U_res)
        for q in range(nb):
            u, s, vh = np.linalg.svd(A_spd[q])
            np.testing.assert_allclose(U_out[q], u @ vh, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(S_out[q], s, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(wf.gather(matmul(A_sh, B_sh, mesh=mesh2x2, batched_route="batch_reshard")),
                                   np.einsum("qik,qkj->qij", A_spd, B), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. native2d Cholesky & LU: bounded panels, fused collective & accuracy
# ---------------------------------------------------------------------------

def test_native2d_cholesky_and_lu_parity_and_hlo(mesh2x2):
    import distrib_la
    from distrib_la import _native2d as n2d

    b_cap, j_cap = n2d.block_size_for(8192, 2, 2)
    assert 64 <= b_cap <= 256 and b_cap * j_cap == 8192 and (8192 // 2) % b_cap == 0

    rng = np.random.default_rng(101)
    for dt in (np.float64, np.complex128):
        for n, b in ((32, 8), (64, 16)):
            M = _rand(rng, (3, n, n), dt)
            A = np.einsum("qik,qjk->qij", M, M.conj()) + 2.0 * np.eye(n, dtype=dt)[None]
            L_out = wf.gather(n2d.cholesky(wf.put(A, mesh2x2, P(None, "x", "y")), mesh=mesh2x2, block_size=b))
            np.testing.assert_allclose(L_out, np.stack([np.linalg.cholesky(A[q]) for q in range(3)]), rtol=1e-11, atol=1e-11)

    m14 = wf.mesh_1x4()
    M14 = _rand(rng, (2, 64, 64), np.complex128)
    A14 = np.einsum("qik,qjk->qij", M14, M14.conj()) + 2.0 * np.eye(64, dtype=np.complex128)[None]
    np.testing.assert_allclose(
        wf.gather(n2d.cholesky(wf.put(A14, m14, P(None, "x", "y")), mesh=m14, block_size=8)),
        np.stack([np.linalg.cholesky(A14[q]) for q in range(2)]), rtol=1e-11, atol=1e-11)

    sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    hlo_ch = jax.jit(lambda a: n2d.cholesky(a, mesh=mesh2x2, block_size=32), in_shardings=sh, out_shardings=sh).lower(
        jax.ShapeDtypeStruct((1, 512, 512), np.complex128)).as_text()
    assert "c128[16,32,32]" not in hlo_ch

    # native2d LU: cross-owner pivot, ties, padded identity tail, singular check & zero all-gather
    for dt in (np.float64, np.complex128):
        nq, n, nrhs, b = 3, 64, 32, 16
        A = _rand(rng, (nq, n, n), dt)
        A[0, :n // 2, :n // 2] = 0
        A[1, :, 0] = dt(1.0 + 0j) if np.dtype(dt).kind == "c" else dt(1.0)
        A[2, 47:, :] = 0; A[2, :, 47:] = 0; A[2, 47:, 47:] = np.eye(n - 47, dtype=dt)
        B = _rand(rng, (nq, n, nrhs), dt)
        X_out = wf.gather(n2d.batched_distributed_solve_lu(
            wf.put(A, mesh2x2, P(None, "x", "y")), wf.put(B, mesh2x2, P(None, "x", "y")), mesh=mesh2x2, block_size=b))
        np.testing.assert_allclose(X_out, np.stack([np.linalg.solve(A[q], B[q]) for q in range(nq)]), rtol=1e-11, atol=1e-11)

    lu_plan = distrib_la.plan("solve_lu", mesh2x2, n=32, backend="native2d", batched_route="auto")
    A_sing = _rand(rng, (1, 32, 32), np.complex128); A_sing[0, 5, :] = 0
    with pytest.raises(ValueError, match="GATE distrib_la_result_check"):
        lu_plan.batched(wf.put(A_sing, mesh2x2, P(None, "x", "y")), wf.put(_rand(rng, (1, 32, 16), np.complex128), mesh2x2, P(None, "x", "y")))

    hlo_lu = jax.jit(lambda a, b_: n2d.batched_distributed_solve_lu(a, b_, mesh=mesh2x2, block_size=32),
                     in_shardings=(sh, sh), out_shardings=sh).lower(
        jax.ShapeDtypeStruct((1, 128, 128), np.complex128), jax.ShapeDtypeStruct((1, 128, 64), np.complex128)).compile().as_text()
    assert "all-gather" not in hlo_lu and ("all-reduce(" in hlo_lu or "all-reduce-start(" in hlo_lu)


# ---------------------------------------------------------------------------
# 5. Shared CholQR2 wiring across SubspacePlans, response_pencil & pseudobands_v2
# ---------------------------------------------------------------------------

def test_subspace_plans_cholqr2_parity_and_hlo(mesh2x2):
    sub_mod = importlib.import_module("distrib_la.subspace")
    act_mod = importlib.import_module("distrib_la.active_subspace")
    rng = np.random.default_rng(20261204)
    k, dim = 6, 64
    blocks = _make_row_blocks(rng, k, dim)
    cpu_plan = sub_mod.CpuSubspacePlan(capacity=16, n_eig=4, max_block_size=k)
    plans = (act_mod.LocalSubspacePlan(capacity=16, n_eig=4, lwork=0, max_block_size=k),
             cpu_plan, sub_mod.XlaSubspacePlan(capacity=16, n_eig=4, max_block_size=k))

    for plan in plans:
        hlo = jax.jit(plan.qr).lower(jnp.asarray(blocks["well"])).as_text().lower()
        assert ("potrf" in hlo or "cholesky" in hlo) and ("triangular_solve" in hlo or "triangular-solve" in hlo or "trsm" in hlo)
        for label, P_np in blocks.items():
            q, r = jax.jit(plan.qr)(jnp.asarray(P_np))
            q_np, r_np = np.asarray(q), np.asarray(r)
            assert np.all(np.isfinite(q_np)) and np.all(np.isfinite(r_np))
            assert np.linalg.norm(r_np.T @ q_np - P_np) / max(np.linalg.norm(P_np), 1.0) <= 1e-12
            if label in ("well", "ill"):
                assert np.linalg.norm(q_np @ q_np.conj().T - np.eye(k)) <= 1e-13
                q_ref, _ = jnp.linalg.qr(jnp.asarray(P_np).T, mode="reduced")
                assert np.linalg.norm(q_np.T @ q_np.conj() - np.asarray(q_ref) @ np.asarray(q_ref).conj().T) <= 1e-12
            elif label == "rankdef":
                proj_q = q_np.T @ q_np.conj()
                assert np.linalg.norm((np.eye(dim) - proj_q) @ P_np.T) / np.linalg.norm(P_np) <= 1e-12

    dist_plan = sub_mod.DistributedSubspacePlan(local=cpu_plan, vector_sharding=NamedSharding(mesh2x2, P(None, ("x", "y"))))
    for label, P_np in blocks.items():
        q_d, r_d = dist_plan.qr(wf.put(P_np, mesh2x2, P(None, ("x", "y"))))
        q_np, r_np = wf.gather(q_d), wf.gather(r_d)
        assert np.linalg.norm(r_np.T @ q_np - P_np) / max(np.linalg.norm(P_np), 1.0) <= 1e-12
        if label in ("well", "ill"):
            assert np.linalg.norm(q_np @ q_np.conj().T - np.eye(k)) <= 1e-13


def test_response_pencil_and_pseudobands_v2_cholqr2_parity():
    from distrib_la import eigh_local
    from gw import response_pencil as rp
    from solvers import pseudobands_v2 as pb2

    def _pencil_ref(zps, columns, padding, step, *, size, rank):
        rows = jnp.arange(size, dtype=jnp.float64)[:, None]
        base = -padding + (rows + columns[None, :].astype(jnp.float64)) * step
        block = 1.0 / (base[None] - zps[:, None, None])
        scale = 1.0 / jnp.sqrt(jnp.sum(jnp.real(block * jnp.conj(block)), axis=(1, 2)))
        shifted = jnp.swapaxes(scale[:, None, None] / (base[None] + step - zps[:, None, None]), 0, 1)
        hh = jnp.conj(jnp.swapaxes(scale[:, None, None] * block, 1, 2)).reshape(-1, size)
        q, r = jnp.linalg.qr(hh, mode="reduced")
        a = jnp.conj(r.T); kk = a.shape[1]
        dil = jnp.zeros((size + kk, size + kk), a.dtype).at[:size, size:].set(a).at[size:, :size].set(jnp.conj(a.T))
        w, v = eigh_local(dil)
        top = np.sqrt(2.0) * v[:, ::-1][:, :rank]
        return w[::-1][:rank], jnp.conj(top[:size].T) @ (shifted.reshape(size, -1) @ q) @ top[size:]

    size, rank = 12, 8
    cols = jnp.arange(10, dtype=jnp.int32)
    z_well = jnp.asarray([0.4 + 0.35j, -0.7 + 0.55j, 1.3 + 0.25j, -1.9 + 0.8j], dtype=jnp.complex128)
    z_rdef = jnp.asarray([0.4 + 0.35j, 0.4 + 0.35j, 0.4 + 0.35j, -0.7 + 0.55j], dtype=jnp.complex128)
    hlo_rp = jax.jit(lambda z, c: rp._pencil(z, c, 1.5, 0.25, size=size, rank=rank)).lower(z_well, cols).as_text().lower()
    assert ("potrf" in hlo_rp or "cholesky" in hlo_rp) and ("triangular_solve" in hlo_rp or "trsm" in hlo_rp)
    for zps in (z_well, z_rdef):
        s_g, sh_g = jax.jit(lambda z, c: rp._pencil(z, c, 1.5, 0.25, size=size, rank=rank))(zps, cols)
        s_r, sh_r = jax.jit(lambda z, c: _pencil_ref(z, c, 1.5, 0.25, size=size, rank=rank))(zps, cols)
        assert wf.rel_err(s_g, s_r) <= 1e-12
        r_eff = int(np.sum(np.asarray(s_r) > 1e-8 * float(np.asarray(s_r)[0])))
        ev_g = np.sort_complex(np.linalg.eigvals(np.asarray(sh_g)[:r_eff, :r_eff]))
        ev_r = np.sort_complex(np.linalg.eigvals(np.asarray(sh_r)[:r_eff, :r_eff]))
        assert wf.rel_err(ev_g, ev_r) <= 1e-11
        # Bucketed padded path
        m_b = 48
        zf = np.zeros(m_b, np.complex128); cf = np.zeros(m_b, np.float64)
        pid = np.zeros(m_b, np.int32); lc = np.zeros(m_b, bool)
        idx = 0
        for pi in range(zps.shape[0]):
            for ci in range(cols.shape[0]):
                zf[idx], cf[idx], pid[idx], lc[idx] = np.asarray(zps)[pi], float(np.asarray(cols)[ci]), pi, True
                idx += 1
        s_b, _ = jax.jit(lambda a, b, c, d: rp._pencil_bucketed(a, b, c, d, size, 1.5, 0.25, size_buck=16, m_buck=m_b, max_rank=rank))(
            jnp.asarray(zf), jnp.asarray(cf), jnp.asarray(pid), jnp.asarray(lc))
        assert wf.rel_err(s_b, s_r) <= 1e-12

    # pseudobands_v2 CholQR2 parity (well/ill/rankdef CJ + Davidson windows)
    rng = np.random.default_rng(20261205)
    dim, k, n_det = 48, 6, 4
    A = wf.cgrand(rng, dim, dim)
    H_np = 0.5 * (A + A.conj().T)
    H_j = jnp.asarray(H_np)
    apply_H = lambda X: X @ H_j.T
    evals_H, evecs_H = np.linalg.eigh(H_np)
    Phi_det = jnp.asarray(evecs_H[:, :n_det].T)
    blocks = _make_row_blocks(rng, k, dim)
    hlo_pb = jax.jit(lambda y: pb2._galerkin_ritz_cj(apply_H, y, Phi_det)).lower(jnp.asarray(blocks["well"])).as_text().lower()
    assert ("potrf" in hlo_pb or "cholesky" in hlo_pb) and ("triangular_solve" in hlo_pb or "trsm" in hlo_pb)

    for label in ("well", "ill", "rankdef"):
        Y_j = jnp.asarray(blocks[label])
        Y_o = Y_j - jnp.einsum("nk,nd->kd", jnp.einsum("nd,kd->nk", jnp.conj(Phi_det), Y_j), Phi_det)
        Q_r = jnp.linalg.qr(Y_o.T, mode="reduced")[0].T
        Hp = jnp.einsum("kd,ld->kl", jnp.conj(Q_r), apply_H(Q_r))
        th_r, S_r = jnp.linalg.eigh(0.5 * (Hp + Hp.conj().T))
        Xi_r = jnp.einsum("kl,kd->ld", S_r.T, Q_r)
        Xi_2, th_2 = pb2._galerkin_ritz_cj(apply_H, Y_j, Phi_det)
        assert np.linalg.norm(np.asarray(Xi_2) @ np.asarray(Xi_2).conj().T - np.eye(k)) <= 1e-13
        assert wf.rel_err(th_2, th_r) <= 1e-12
        assert np.linalg.norm(np.asarray(Xi_2).T @ np.asarray(Xi_2).conj() - np.asarray(Xi_r).T @ np.asarray(Xi_r).conj()) <= 1e-12

    Phi_win, E_win = evecs_H[:, n_det:n_det + 14].T.copy(), evals_H[n_det:n_det + 14].copy()
    key = jax.random.PRNGKey(42)
    Xi_dav, th_dav = pb2._galerkin_ritz_dav(Phi_win, E_win, k, key)
    assert np.linalg.norm(Xi_dav @ Xi_dav.conj().T - np.eye(k)) <= 1e-13
    Xi_sm, th_sm = pb2._galerkin_ritz_dav(Phi_win[:3], E_win[:3], k, key)
    assert Xi_sm.shape == (k, dim) and np.allclose(th_sm[:3], E_win[:3])


# ---------------------------------------------------------------------------
# 6. CUDA-only GPU hardware gates (skipped cleanly on CPU)
# ---------------------------------------------------------------------------

def test_cuda_active_gemm_panel_matmul_and_cusolvermp_parity(mesh2x2):
    from distrib_la.resolve import mesh_platform
    if mesh_platform(mesh2x2) != "CUDA":
        pytest.skip("CUDA-only DMMA / cuBLAS panel_matmul / cuSOLVERMp hardware test")
    import distrib_la
    from distrib_la import _active_local_device as dvc, _cusolvermp
    from distrib_la._panel_matmul import _interleaved_kernel, panel_matmul

    # active_gemm_device DMMA 64x64 + 32x32 with NaN-poisoned inactive cols & conj_b
    dvc.require_active_local_device("CUDA")
    for m, k, n in ((256, 73, 256), (156, 45, 156)):
        bounds = np.array([[0, k], [5, k - 7], [11, 11], [3, 20]], np.int32)
        for dt in (np.complex128, np.float64):
            rng = np.random.default_rng(100 + m)
            a0, b0, w0, c0 = _rand(rng, (4, m, k), dt), _rand(rng, (4, k, n), dt), _rand(rng, (4, k), dt), _rand(rng, (4, m, n), dt)
            a, b, w = a0.copy(), b0.copy(), w0.copy()
            for q, (lo, hi) in enumerate(bounds):
                dead = np.r_[0:lo, hi:k]; a[q][:, dead] = np.nan; b[q][dead] = np.nan; w[q][dead] = np.nan
            alpha = np.complex128(1.25 - 0.5j) if dt == np.complex128 else np.complex128(1.25)
            beta = np.complex128(0.5 + 0.25j) if dt == np.complex128 else np.complex128(0.5)
            got = np.asarray(jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(A, B, BD, W, C, alpha=alpha, beta=beta))(a, b, bounds, w, c0))
            ref = np.stack([(alpha if dt == np.complex128 else alpha.real) * ((a0[q][:, lo:hi] * w0[q][lo:hi]) @ b0[q][lo:hi])
                            + (beta if dt == np.complex128 else beta.real) * c0[q] for q, (lo, hi) in enumerate(bounds)])
            assert np.isfinite(got).all() and wf.rel_err(got, ref) < 1e-13

    # Dense panel_matmul routes to cuBLAS prepared target
    px = int(mesh2x2.shape["x"])
    A_np, B_np = _rand(np.random.default_rng(202), (4, 32 * px, 48 * px), np.complex128), _rand(np.random.default_rng(203), (4, 48 * px, 32 * px), np.complex128)
    A, B = wf.put(A_np, mesh2x2, P(None, "x", "y")), wf.put(B_np, mesh2x2, P(None, "x", "y"))
    assert wf.rel_err(wf.gather(panel_matmul(A, B, mesh=mesh2x2, panel_bytes=16 * 4 * (64) * 2 * px * 4)), A_np @ B_np) < 1e-12
    hlo = _interleaved_kernel(mesh2x2, 4, 32 * px, 48 * px, 32 * px, 4, False, False, False).lower(A, B).as_text()
    assert "lorrax_cublas_local_prepared_active_range_gemm" in hlo and "lorrax_active_gemm_device" not in hlo

    if jax.process_count() == 4:
        rng = np.random.default_rng(300)
        for n in (64, 526):
            X = _rand(rng, (n, n), np.complex128); H = 0.5 * (X + X.conj().T)
            W_pl, V_pl = distrib_la.plan("eigh", mesh2x2, n=n, backend="cusolvermp", batched_route="auto")(wf.put(H, mesh2x2, P("x", "y")))
            np.testing.assert_allclose(wf.gather(W_pl), np.linalg.eigvalsh(H), rtol=1e-11, atol=1e-11)
        assert (int(mesh2x2.shape["x"]), int(mesh2x2.shape["y"]), False) in _cusolvermp._CTX_CACHE
        assert (int(mesh2x2.shape["x"]), int(mesh2x2.shape["y"]), True) not in _cusolvermp._CTX_CACHE
