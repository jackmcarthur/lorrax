"""Consolidated LORRAX test suite: ``tests/subsys/test_subsys_distrib_la.py``.

Covers: test_subsys_distrib_la, test_w16_la_interfaces, test_w16_route_and_comm, test_w17_batched_eigh_and_pipeline, test_w18_lane3_compile_and_face_stability.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_subsys_distrib_la.py
# ==========================================================================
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
        assert per_plat["CUDA"] == per_plat["cpu"]
        # HBM-wall, whole_ok=False, and Q>=P cases route identically on all 3 platforms;
        # ROCm speed-crossover uses calibrated ELPA (n>11264) / native2d profiles when HBM fits.
        if (not whole_ok) or nb >= 4 or distrib_la.analytic_op_bytes(op, n, dtype) > room:
            assert per_plat["ROCM"] == per_plat["CUDA"]
        else:
            assert per_plat["ROCM"][0] in ("local-batch", "distributed-face")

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
    # Multi-rank gathered retry is capped at min(GATHERED_EIGH_BYTES=64 MiB, 0.25*room).
    assert pm._gathered_admitted(mesh2x2, (2048, 2048), np.complex128, 10 * gib) is False
    assert pm._gathered_admitted(mesh2x2, (512, 512), np.complex128, 10 * gib) is True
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
    assert 64 <= b_cap <= n2d._CHOL_BLOCK_MAX and b_cap * j_cap == 8192 and (8192 // 2) % b_cap == 0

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

    # Wave-45 blocked panel CALU uses bounded thin-panel gathers (never full n×n matrix gathers) + all-reduce.
    hlo_lu = jax.jit(lambda a, b_: n2d.batched_distributed_solve_lu(a, b_, mesh=mesh2x2, block_size=32),
                     in_shardings=(sh, sh), out_shardings=sh).lower(
        jax.ShapeDtypeStruct((1, 128, 128), np.complex128), jax.ShapeDtypeStruct((1, 128, 64), np.complex128)).compile().as_text()
    assert "c128[1,128,128]" not in hlo_lu.replace(" ", "") or "all-gather(" not in "\n".join(
        ln for ln in hlo_lu.splitlines() if "128,128" in ln
    )
    assert ("all-reduce(" in hlo_lu or "all-reduce-start(" in hlo_lu)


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
    # W44: response_pencil replaced failing batched_chol_qr2 + dilation with QR-based rSVD.
    assert "potrf" not in hlo_rp and "cholesky" not in hlo_rp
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


# ==========================================================================
# Source: tests/test_w16_la_interfaces.py
# ==========================================================================
import ctypes
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

ROOT = Path(__file__).resolve().parents[2]
CXX = shutil.which("g++")
MPICXX = shutil.which("mpicxx")


def _make_2x2_mesh() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _hermitian(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    a = rng.standard_normal((n, n))
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal((n, n))
    h = 0.5 * (a + a.conj().T)
    if np.dtype(dtype).kind == "c":
        h[np.diag_indices(n)] = h.diagonal().real
    return h.astype(dtype)


# ---------------------------------------------------------------------------
# 1. ROCm & Frontier GCC-14 Fixes
# ---------------------------------------------------------------------------


def test_kdft_core_warning_clean_strict_gcc_and_dft3_parity(tmp_path: Path):
    """kdft_core.h compiles with zero warnings under -Wall -Wextra -Werror -Wunused-but-set-parameter."""
    if CXX is None:
        pytest.skip("g++ not available")
    src = tmp_path / "kdft_strict.cc"
    src.write_text(r"""
#include <cmath>
#include <cstdio>
#include <vector>
#define __device__
#define __forceinline__ inline
#define LRX_F32 0
struct dim3_s { unsigned x, y, z; };
static dim3_s threadIdx{0, 0, 0};
inline void __syncthreads() {}
inline void sincospi(double a, double* s, double* c) {
    *s = std::sin(3.1415926535897932384626433832795 * a);
    *c = std::cos(3.1415926535897932384626433832795 * a);
}
using std::fma;
#include "src/ffi/cpp/kdft/kdft_core.h"

template <int N>
int check_line() {
    static constexpr double kPi = 3.1415926535897932384626433832795;
    std::vector<cplx> in(N);
    for (int j = 0; j < N; ++j)
        in[j] = {std::sin(0.31 * (j + 1) + 0.07 * N), std::cos(0.47 * (j + 1) - 0.13 * N)};
    for (double sgn : {-1.0, 1.0}) {
        std::vector<cplx> got = in;
        kdft::line_reg<N>(got.data(), sgn);
        double max_err = 0.0;
        for (int m = 0; m < N; ++m) {
            double rx = 0.0, ry = 0.0;
            for (int j = 0; j < N; ++j) {
                double ang = sgn * 2.0 * kPi * double((m * j) % N) / double(N);
                double c = std::cos(ang), s = std::sin(ang);
                rx += in[j].x * c - in[j].y * s;
                ry += in[j].x * s + in[j].y * c;
            }
            max_err = std::max(max_err, std::hypot(got[m].x - rx, got[m].y - ry));
        }
        if (max_err > 1e-12) {
            std::fprintf(stderr, "FAIL N=%d sgn=%.0f err=%g\n", N, sgn, max_err);
            return 1;
        }
    }
    return 0;
}

int main() {
    int rc = 0;
    rc |= check_line<1>();
    rc |= check_line<2>();
    rc |= check_line<4>();
    rc |= check_line<6>();
    rc |= check_line<8>();
    rc |= check_line<11>();
    rc |= check_line<16>();
    rc |= check_line<32>();
    // Also instantiate line_dft / dft3 base case for unused-parameter check.
    cplx tw[2 + 2 + 2];
    cplx s[8];
    for (int i = 0; i < 8; ++i) s[i] = {double(i + 1), -0.5 * double(i)};
    kdft::fill_twiddles<2, 2, 2, 1>(tw);
    kdft::dft3<2, 2, 2, 1, 1>(s, tw, -1.0);
    return rc;
}
""")
    exe = tmp_path / "kdft_strict"
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2",
            "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
            "-Wunused-but-set-parameter", "-Wunused-parameter",
            f"-I{ROOT}", str(src), "-o", str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_local_eigh_vmap_uses_sequential_and_1d_arena(monkeypatch):
    """jax.vmap(eigh_local) must emit a sequential 1D batch=1 arena, never 2D broadcast_all."""
    from distrib_la import local_eigh as owner

    arena_1 = 88_944_640
    queried = []

    def fake_ws(shape, dtype, driver, tile_bytes, *, lower=1):
        queried.append((tuple(shape), np.dtype(dtype).name, driver))
        return arena_1 if shape[:-2] == (1,) else 999_999_999

    monkeypatch.setattr(owner, "_process_leg_key", lambda: "ROCM")
    monkeypatch.setattr(owner, "_require_target", lambda *_a: None)
    monkeypatch.setattr(owner, "_workspace_bytes", fake_ws)
    monkeypatch.setattr(owner, "eigh_local_jacobi", jnp.linalg.eigh)

    # Confirm vmap_method="sequential" is passed directly to jax.ffi.ffi_call.
    seen_kwargs = []
    real_ffi_call = jax.ffi.ffi_call

    def spy_ffi_call(target, outputs, **kwargs):
        seen_kwargs.append((target, kwargs.get("vmap_method")))
        return real_ffi_call(target, outputs, **kwargs)

    monkeypatch.setattr(jax.ffi, "ffi_call", spy_ffi_call)

    batch = 4
    n = 128
    vmapped = jax.jit(jax.vmap(owner.eigh_local))
    a_spec = jax.ShapeDtypeStruct((batch, n, n), np.complex128)
    out_w, out_v = jax.eval_shape(vmapped, a_spec)
    assert out_w.shape == (batch, n) and out_v.shape == (batch, n, n)
    assert seen_kwargs and seen_kwargs[-1] == ("lorrax_rocsolver_batched_eigh", "sequential")
    assert queried and all(s == (1, n, n) for s, _dt, _drv in queried)

    # Lower to HLO and confirm the custom-call arena output is 1D u8[88944640], NOT 2D u8[4, 88944640].
    hlo = vmapped.lower(a_spec).as_text("hlo")
    assert f"u8[{arena_1}]" in hlo, f"Expected 1D batch=1 arena u8[{arena_1}] in HLO"
    assert f"u8[{batch},{arena_1}]" not in hlo, "2D broadcast_all arena leaked into HLO"


def test_rocsolver_batched_eigh_cpp_diagnostic_includes_shape_and_rank(tmp_path: Path):
    """Compile rocsolver/batched_eigh_ffi.cc with stub HIP headers and check arena mismatch error."""
    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "stubs"
    (stubs / "hip").mkdir(parents=True)
    (stubs / "hip" / "hip_runtime_api.h").write_text(r"""
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
using hipError_t = int;
using hipStream_t = void*;
using hipEvent_t = void*;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
constexpr int hipSuccess = 0;
constexpr int hipErrorOutOfMemory = 2;
constexpr unsigned hipStreamNonBlocking = 1;
constexpr unsigned hipEventDisableTiming = 2;
constexpr unsigned hipHostMallocDefault = 0;
enum hipDeviceAttribute_t { hipDeviceAttributeMultiprocessorCount = 63 };
struct hipDeviceProp_t { char gcnArchName[64]; };
inline const char* hipGetErrorName(hipError_t) { return "hipSuccess"; }
inline const char* hipGetErrorString(hipError_t) { return "ok"; }
inline hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t, int) { *v = 110; return hipSuccess; }
inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { *s = nullptr; return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { *e = nullptr; return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipMemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind, hipStream_t) {
    if (dst && src && n) std::memcpy(dst, src, n);
    return hipSuccess;
}
inline hipError_t hipMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; }
inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t) { if (p && n) std::memset(p, v, n); return hipSuccess; }
inline hipError_t hipMalloc(void** p, size_t n) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipMemcpy(void* dst, const void* src, size_t n, hipMemcpyKind) { if (dst && src && n) std::memcpy(dst, src, n); return hipSuccess; }
inline hipError_t hipPeekAtLastError() { return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { std::strcpy(p->gcnArchName, "gfx90a"); return hipSuccess; }
inline hipError_t hipHostMalloc(void** p, size_t n, unsigned) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipHostFree(void* p) { std::free(p); return hipSuccess; }
""")
    obj = tmp_path / "batched_eigh_ffi.o"
    subprocess.run(
        [
            CXX, "-std=c++17", "-c", "-Wall", "-Wextra", "-Werror",
            "-DLORRAX_FFI_ROCM=1",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            str(ROOT / "src/ffi/cpp/rocsolver/batched_eigh_ffi.cc"),
            "-o", str(obj),
        ],
        check=True,
    )
    src = (ROOT / "src/ffi/cpp/rocsolver/batched_eigh_ffi.cc").read_text()
    assert '<< " (n=" << n << ", batch=" << batch' in src
    assert '<< ", arena_rank=" << arena->dimensions().size() << ")"' in src


# ---------------------------------------------------------------------------
# 2. cuSOLVERMp Interface-Only Wins (Compiled + Executed C++17 & Python)
# ---------------------------------------------------------------------------


def _write_cuda_stubs(stub_dir: Path) -> None:
    """Write minimal mock CUDA/cuBLAS/cuSOLVERMp/NCCL/NVTX headers for host C++17 execution."""
    (stub_dir / "nvtx3").mkdir(parents=True, exist_ok=True)
    (stub_dir / "nvtx3" / "nvToolsExt.h").write_text(
        "#pragma once\ninline void nvtxRangePushA(const char*) {}\ninline void nvtxRangePop() {}\n"
    )
    (stub_dir / "cuda_runtime.h").write_text(r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16, cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
constexpr int cudaSuccess = 0;
constexpr int cudaErrorMemoryAllocation = 2;
constexpr unsigned cudaStreamNonBlocking = 1;
constexpr unsigned cudaEventDisableTiming = 2;

enum cudaDataType_t { CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_C_32F = 4, CUDA_C_64F = 5 };
using cudaDataType = cudaDataType_t;

struct MockCudaCounters {
    int malloc_calls = 0;
    int free_calls = 0;
    int sync_calls = 0;
    int nccl_allreduce_calls = 0;
    int geam_calls = 0;
    int getrf_calls = 0;
    int getrs_calls = 0;
    int potrs_calls = 0;
    size_t last_malloc_bytes = 0;
    int forced_remote_info = 0;
    uint64_t forced_remote_min_k = UINT64_MAX;
    bool inject_sync_error = false;
};
extern MockCudaCounters g_mock_cuda;

inline const char* cudaGetErrorName(cudaError_t) { return "cudaSuccess"; }
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 13000; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 13000; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { std::free(s); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
    ++g_mock_cuda.sync_calls;
    return g_mock_cuda.inject_sync_error ? 1 : cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { std::free(e); return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) {
    ++g_mock_cuda.malloc_calls;
    g_mock_cuda.last_malloc_bytes = n;
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
template <typename T>
inline cudaError_t cudaMalloc(T** p, size_t n) {
    return cudaMalloc(reinterpret_cast<void**>(p), n);
}
inline cudaError_t cudaFree(void* p) {
    if (p) ++g_mock_cuda.free_calls;
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMallocHost(void** p, size_t n) { *p = std::malloc(n ? n : 1); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
    *v = (a == cudaDevAttrMultiProcessorCount) ? 108 : ((a == cudaDevAttrComputeCapabilityMajor) ? 8 : 0);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) { if (p && n) std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {
    if (p && n) std::memset(p, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (dst && src && n) std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    if (dst && src && n) std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
    return cudaSuccess;
}
""")
    (stub_dir / "cublas_v2.h").write_text(r"""
#pragma once
#include <complex>
#include "cuda_runtime.h"

using cublasStatus_t = int;
using cublasHandle_t = void*;
constexpr int CUBLAS_STATUS_SUCCESS = 0;
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 };
enum cublasFillMode_t { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1 };
enum cublasPointerMode_t { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 };
struct cuDoubleComplex { double x, y; };

inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = std::malloc(8); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDestroy(cublasHandle_t h) { std::free(h); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t, cublasPointerMode_t) { return CUBLAS_STATUS_SUCCESS; }

inline cublasStatus_t cublasDgeam(
    cublasHandle_t, cublasOperation_t ta, cublasOperation_t, int m, int n,
    const double* alpha, const double* A, int lda,
    const double* beta, const double* B, int ldb, double* C, int ldc) {
    ++g_mock_cuda.geam_calls;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double a_val = (ta == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda];
            double b_val = (*beta == 0.0) ? 0.0 : B[i + j * ldb];
            C[i + j * ldc] = (*alpha) * a_val + (*beta) * b_val;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t cublasZgeam(
    cublasHandle_t, cublasOperation_t ta, cublasOperation_t, int m, int n,
    const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda,
    const cuDoubleComplex* beta, const cuDoubleComplex*, int, cuDoubleComplex* C, int ldc) {
    ++g_mock_cuda.geam_calls;
    std::complex<double> al(alpha->x, alpha->y);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            cuDoubleComplex raw = (ta == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda];
            std::complex<double> a_val(raw.x, raw.y);
            if (ta == CUBLAS_OP_C) a_val = std::conj(a_val);
            std::complex<double> out = al * a_val;
            C[i + j * ldc] = {out.real(), out.imag()};
        }
    }
    (void)beta;
    return CUBLAS_STATUS_SUCCESS;
}
""")
    (stub_dir / "cublasmp.h").write_text(r"""
#pragma once
#include "cuda_runtime.h"
#include "nccl.h"
using cublasMpStatus_t = int;
using cublasMpHandle_t = void*;
using cublasMpGrid_t = void*;
constexpr int CUBLASMP_STATUS_SUCCESS = 0;
enum cublasMpGridLayout_t { CUBLASMP_GRID_LAYOUT_COL_MAJOR = 0, CUBLASMP_GRID_LAYOUT_ROW_MAJOR = 1 };
inline cublasMpStatus_t cublasMpGetVersion(int* v) { *v = 1000; return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpCreate(cublasMpHandle_t* h, cudaStream_t) { *h = std::malloc(8); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpDestroy(cublasMpHandle_t h) { std::free(h); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpGridCreate(int, int, cublasMpGridLayout_t, ncclComm_t, cublasMpGrid_t* g) { *g = std::malloc(8); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpGridDestroy(cublasMpGrid_t g) { std::free(g); return CUBLASMP_STATUS_SUCCESS; }
""")
    (stub_dir / "nccl.h").write_text(r"""
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "cuda_runtime.h"

using ncclResult_t = int;
using ncclComm_t = void*;
constexpr int ncclSuccess = 0;
struct ncclUniqueId { char internal[128]; };
enum ncclDataType_t { ncclInt = 2, ncclUint64 = 5, ncclFloat32 = 7 };
enum ncclRedOp_t { ncclSum = 0, ncclMax = 2, ncclMin = 3 };

inline const char* ncclGetErrorString(ncclResult_t) { return "ncclSuccess"; }
inline ncclResult_t ncclGetVersion(int* v) { *v = 22902; return ncclSuccess; }
inline ncclResult_t ncclGetUniqueId(ncclUniqueId* id) { std::memset(id, 0x5A, sizeof(*id)); return ncclSuccess; }
inline ncclResult_t ncclCommInitRank(ncclComm_t* c, int, ncclUniqueId, int) { *c = std::malloc(8); return ncclSuccess; }
inline ncclResult_t ncclCommDestroy(ncclComm_t c) { std::free(c); return ncclSuccess; }
inline ncclResult_t ncclAllReduce(
    const void* sendbuf, void* recvbuf, size_t count,
    ncclDataType_t dt, ncclRedOp_t op, ncclComm_t, cudaStream_t) {
    ++g_mock_cuda.nccl_allreduce_calls;
    if (dt == ncclInt) {
        const int* s = static_cast<const int*>(sendbuf);
        int* r = static_cast<int*>(recvbuf);
        for (size_t i = 0; i < count; ++i) {
            r[i] = (op == ncclMax) ? std::max(s[i], g_mock_cuda.forced_remote_info) : s[i];
        }
    } else if (dt == ncclUint64) {
        const uint64_t* s = static_cast<const uint64_t*>(sendbuf);
        uint64_t* r = static_cast<uint64_t*>(recvbuf);
        for (size_t i = 0; i < count; ++i) {
            if (op == ncclMin && g_mock_cuda.forced_remote_min_k != UINT64_MAX)
                r[i] = std::min(s[i], g_mock_cuda.forced_remote_min_k);
            else
                r[i] = s[i];
        }
    } else if (sendbuf != recvbuf) {
        std::memcpy(recvbuf, sendbuf, count * sizeof(float));
    }
    return ncclSuccess;
}
""")
    (stub_dir / "cusolverDn.h").write_text(r"""
#pragma once
#include "cublas_v2.h"
using cusolverStatus_t = int;
using cusolverDnHandle_t = void*;
using cusolverDnParams_t = void*;
using syevjInfo_t = void*;
constexpr int CUSOLVER_STATUS_SUCCESS = 0;
constexpr int CUSOLVER_STATUS_NOT_INITIALIZED = 1;
enum cusolverEigMode_t { CUSOLVER_EIG_MODE_VECTOR = 1 };
inline cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* h) { *h = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t* p) { *p = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t p) { std::free(p); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnXsyevd_bufferSize(
    cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t,
    int64_t n, cudaDataType, const void*, int64_t, cudaDataType, const void*, cudaDataType,
    size_t* d, size_t* h) { *d = size_t(n) * 64; *h = 0; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t* p) { *p = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t p) { std::free(p); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnZheevj_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, const void*, int, const double*, int* l, syevjInfo_t) { *l = 0; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDsyevj_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, const double*, int, const double*, int* l, syevjInfo_t) { *l = 0; return CUSOLVER_STATUS_SUCCESS; }
""")
    (stub_dir / "cusolverMp.h").write_text(r"""
#pragma once
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>
#include "cublas_v2.h"
#include "cusolverDn.h"
#include "nccl.h"

using cusolverMpHandle_t = void*;
using cusolverMpGrid_t = void*;
struct MockMatrixDesc { int64_t m, n, mb, nb, lld; cudaDataType dt; };
using cusolverMpMatrixDescriptor_t = MockMatrixDesc*;
enum cusolverMpGridMapping_t { CUSOLVERMP_GRID_MAPPING_COL_MAJOR = 0, CUSOLVERMP_GRID_MAPPING_ROW_MAJOR = 1 };

inline cusolverStatus_t cusolverMpCreate(cusolverMpHandle_t* h, int, cudaStream_t) { *h = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpDestroy(cusolverMpHandle_t h) { std::free(h); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpGetVersion(cusolverMpHandle_t, int* v) { *v = 901; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpCreateDeviceGrid(cusolverMpHandle_t, cusolverMpGrid_t* g, ncclComm_t, int, int, cusolverMpGridMapping_t) { *g = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpDestroyGrid(cusolverMpGrid_t g) { std::free(g); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpCreateMatrixDesc(
    cusolverMpMatrixDescriptor_t* d, cusolverMpGrid_t, cudaDataType dt,
    int64_t m, int64_t n, int64_t mb, int64_t nb, int64_t, int64_t, int64_t lld) {
    *d = new MockMatrixDesc{m, n, mb, nb, lld, dt};
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpDestroyMatrixDesc(cusolverMpMatrixDescriptor_t d) { delete d; return CUSOLVER_STATUS_SUCCESS; }

inline cusolverStatus_t cusolverMpSyevd_bufferSize(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t n,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * 64; *h = 64; return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpSyevd(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, void*, size_t, void*, size_t, int* info) {
    if (info) *info = 0; return CUSOLVER_STATUS_SUCCESS;
}

// Column-major LU factorization with partial pivoting (for single-rank 1x1 verification).
template <typename T>
inline int mock_getrf_cm(int64_t n, T* A, int64_t lda, int64_t* ipiv) {
    for (int64_t k = 0; k < n; ++k) {
        int64_t piv = k;
        double best = std::abs(A[k + k * lda]);
        for (int64_t i = k + 1; i < n; ++i) {
            double v = std::abs(A[i + k * lda]);
            if (v > best) { best = v; piv = i; }
        }
        ipiv[k] = piv;
        if (best == 0.0) return int(k + 1);
        if (piv != k) {
            for (int64_t j = 0; j < n; ++j) std::swap(A[k + j * lda], A[piv + j * lda]);
        }
        T diag = A[k + k * lda];
        for (int64_t i = k + 1; i < n; ++i) {
            A[i + k * lda] /= diag;
            T lik = A[i + k * lda];
            for (int64_t j = k + 1; j < n; ++j) A[i + j * lda] -= lik * A[k + j * lda];
        }
    }
    return 0;
}

template <typename T>
inline void mock_getrs_cm(int64_t n, int64_t nrhs, const T* LU, int64_t lda, const int64_t* ipiv, T* B, int64_t ldb) {
    for (int64_t j = 0; j < nrhs; ++j) {
        for (int64_t k = 0; k < n; ++k) {
            int64_t piv = ipiv[k];
            if (piv != k) std::swap(B[k + j * ldb], B[piv + j * ldb]);
        }
        for (int64_t i = 0; i < n; ++i) {
            T sum = B[i + j * ldb];
            for (int64_t k = 0; k < i; ++k) sum -= LU[i + k * lda] * B[k + j * ldb];
            B[i + j * ldb] = sum;
        }
        for (int64_t i = n - 1; i >= 0; --i) {
            T sum = B[i + j * ldb];
            for (int64_t k = i + 1; k < n; ++k) sum -= LU[i + k * lda] * B[k + j * ldb];
            B[i + j * ldb] = sum / LU[i + i * lda];
        }
    }
}

inline cusolverStatus_t cusolverMpGetrf_bufferSize(
    cusolverMpHandle_t, int64_t, int64_t n, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, int64_t*, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * 64; *h = 64; return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpGetrf(
    cusolverMpHandle_t, int64_t, int64_t n, void* A, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t descA, int64_t* ipiv, cudaDataType dt,
    void*, size_t, void*, size_t, int* info) {
    ++g_mock_cuda.getrf_calls;
    int rc = 0;
    if (dt == CUDA_R_64F) rc = mock_getrf_cm<double>(n, static_cast<double*>(A), descA->lld, ipiv);
    else rc = mock_getrf_cm<std::complex<double>>(n, static_cast<std::complex<double>*>(A), descA->lld, ipiv);
    if (info) *info = rc;
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpGetrs_bufferSize(
    cusolverMpHandle_t, cublasOperation_t, int64_t n, int64_t nrhs,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, const int64_t*,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * size_t(nrhs) * 1024;
    *h = 64;
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpGetrs(
    cusolverMpHandle_t, cublasOperation_t, int64_t n, int64_t nrhs,
    const void* A, int64_t, int64_t, cusolverMpMatrixDescriptor_t descA, const int64_t* ipiv,
    void* B, int64_t, int64_t, cusolverMpMatrixDescriptor_t descB, cudaDataType dt,
    void*, size_t, void*, size_t, int* info) {
    ++g_mock_cuda.getrs_calls;
    if (dt == CUDA_R_64F)
        mock_getrs_cm<double>(n, nrhs, static_cast<const double*>(A), descA->lld, ipiv, static_cast<double*>(B), descB->lld);
    else
        mock_getrs_cm<std::complex<double>>(n, nrhs, static_cast<const std::complex<double>*>(A), descA->lld, ipiv, static_cast<std::complex<double>*>(B), descB->lld);
    if (info) *info = 0;
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpPotrs_bufferSize(
    cusolverMpHandle_t, cublasFillMode_t, int64_t n, int64_t nrhs,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * size_t(nrhs) * 1024;
    *h = 64;
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpPotrs(
    cusolverMpHandle_t, cublasFillMode_t, int64_t, int64_t,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, void*, size_t, void*, size_t, int* info) {
    ++g_mock_cuda.potrs_calls;
    if (info) *info = 0;
    return CUSOLVER_STATUS_SUCCESS;
}
""")


def test_cusolvermp_cpp_wins_a_b_c_d_compile_and_execute(tmp_path: Path):
    """Compile ALL cuSOLVERMp C++ files under -Wall -Wextra -Werror and run behavioral tests."""
    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "cuda_stubs"
    _write_cuda_stubs(stubs)

    driver = tmp_path / "test_cusolvermp_driver.cc"
    driver.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_runtime.h"
#include "cusolverMp.h"
#include "src/ffi/cpp/cusolvermp/ctx.h"
#include "src/ffi/cpp/cusolvermp/info.h"
#include "src/ffi/cpp/cusolvermp/mp_plan_cache.h"

MockCudaCounters g_mock_cuda;

namespace lorrax_ffi::cusolvermp {
int64_t create_context(int rank, int world_size, uintptr_t nccl_unique_id_addr,
                       int nccl_unique_id_nbytes, int p, int q, bool grid_layout_col_major);
void destroy_context(int64_t ctx_handle);
cudaError_t transpose_inplace_square_f64(int64_t n, double* data, cudaStream_t) {
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j)
            std::swap(data[i * n + j], data[j * n + i]);
    return cudaSuccess;
}
cudaError_t transpose_inplace_square_c128(int64_t n, std::complex<double>* data, cudaStream_t) {
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j)
            std::swap(data[i * n + j], data[j * n + i]);
    return cudaSuccess;
}
}

extern "C" void lrx_cusolvermp_release_workspace();
extern "C" int lrx_lu_getrs_room(int64_t n, int64_t nrhs, int64_t bytes);

using namespace lorrax_ffi::cusolvermp;

int main() {
    ncclUniqueId uid{};
    int64_t h1 = create_context(0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, false);
    int64_t h2 = create_context(0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, true);
    auto* c1 = reinterpret_cast<LorraxCusolverMpCtx*>(h1);
    auto* c2 = reinterpret_cast<LorraxCusolverMpCtx*>(h2);

    // --- Win A: fallback > cap immediately frees pinned d_workspace; release_workspace frees all ---
    void* p1 = nullptr;
    assert(try_ensure_device_workspace(c1, 1 << 20, &p1));
    assert(p1 != nullptr && c1->d_workspace == p1 && c1->d_workspace_bytes == (1u << 20));
    int frees_before = g_mock_cuda.free_calls;
    void* p_big = reinterpret_cast<void*>(0x1);
    assert(!try_ensure_device_workspace(c1, kMaxPersistentDeviceWorkspaceBytes + 4096, &p_big));
    assert(p_big == nullptr);
    assert(c1->d_workspace == nullptr && c1->d_workspace_bytes == 0);
    assert(g_mock_cuda.free_calls == frees_before + 1);

    // Re-populate both contexts, then call extern "C" lrx_cusolvermp_release_workspace()
    assert(try_ensure_device_workspace(c1, 2 << 20, &p1));
    void* p2 = nullptr;
    assert(try_ensure_device_workspace(c2, 3 << 20, &p2));
    assert(c1->d_workspace != nullptr && c2->d_workspace != nullptr);
    frees_before = g_mock_cuda.free_calls;
    lrx_cusolvermp_release_workspace();
    assert(c1->d_workspace == nullptr && c1->d_workspace_bytes == 0);
    assert(c2->d_workspace == nullptr && c2->d_workspace_bytes == 0);
    assert(g_mock_cuda.free_calls == frees_before + 2);

    // Destroying c2 removes it from live_ctxs cleanly.
    destroy_context(h2);
    lrx_cusolvermp_release_workspace();

    // --- Win B.1: rhs_chunk_cap_and_epoch shared between getrs and potrs ---
    uint64_t cap = 0, ep1 = 0, ep2 = 0;
    rhs_chunk_cap_and_epoch(256, 512, &cap, &ep1);
    assert(cap == kRhsChunkDefaultCap);
    assert(lrx_lu_getrs_room(256, 512, 123456) == 0);
    rhs_chunk_cap_and_epoch(256, 512, &cap, &ep2);
    assert(cap == 123456 && ep2 > ep1);
    assert(lrx_lu_getrs_room(256, 512, -1) == 0);

    // --- Win B.3: select_rhs_chunk does AT MOST 1 ncclAllReduce on cold miss, 0 on warm hit ---
    c1->world_size = 4;  // simulate multi-rank grid for collective count check
    c1->p = 2; c1->q = 2;
    RhsChunkCache cache;
    std::mutex mu;
    uint64_t d_agree[2] = {0, 0};
    int query_count = 0;
    int64_t k_out = 0;
    const RhsChunk* ch = nullptr;
    g_mock_cuda.nccl_allreduce_calls = 0;
    g_mock_cuda.forced_remote_min_k = 3;  // remote rank constrains k to 3 (divisor of 12)
    // blk = 12 => divisors {1, 2, 3, 4, 6, 12} (6 divisors => 3 bisection probes)
    auto err = select_rhs_chunk(
        c1, mu, cache, d_agree, CUDA_C_64F, /*n=*/64, /*nrhs=*/24, /*mb_b=*/32, /*nb_b=*/1,
        /*cap=*/1000000, "test", "query", nullptr,
        [&](int64_t chunk_nrhs, cusolverMpMatrixDescriptor_t, size_t* d, size_t* h) {
            ++query_count;
            *d = size_t(chunk_nrhs) * 1000;  // local rank fits k=12 easily
            *h = 64;
            return CUSOLVER_STATUS_SUCCESS;
        },
        &k_out, &ch);
    assert(err.success());
    assert(k_out == 3 && ch != nullptr);
    // EXACTLY 2 collective agreements on cold miss (k agreement + post-setup error guard),
    // NOT 3..4 per bisection step!
    assert(g_mock_cuda.nccl_allreduce_calls == 2);

    // Warm hit for same cap: ZERO queries, ZERO collectives!
    int q_before = query_count;
    int ar_before = g_mock_cuda.nccl_allreduce_calls;
    int64_t k_warm = 0;
    const RhsChunk* ch_warm = nullptr;
    err = select_rhs_chunk(
        c1, mu, cache, d_agree, CUDA_C_64F, 64, 24, 32, 1, 1000000, "test", "query", nullptr,
        [&](int64_t, cusolverMpMatrixDescriptor_t, size_t*, size_t*) {
            ++query_count;
            return CUSOLVER_STATUS_SUCCESS;
        },
        &k_warm, &ch_warm);
    assert(err.success() && k_warm == 3 && ch_warm == ch);
    assert(query_count == q_before && g_mock_cuda.nccl_allreduce_calls == ar_before);
    g_mock_cuda.forced_remote_min_k = UINT64_MAX;
    c1->world_size = 1; c1->p = 1; c1->q = 1;

    // --- Win D: read_info agrees across ranks via ncclAllReduce(ncclMax) ---
    c1->d_info[0] = 0; c1->d_info[1] = 0;
    g_mock_cuda.forced_remote_info = 7;
    g_mock_cuda.nccl_allreduce_calls = 0;
    auto info_err = read_info(c1, "cusolverMpSyevd", "failed", 16, 16);
    assert(!info_err.success());
    assert(g_mock_cuda.nccl_allreduce_calls == 1);
    assert(info_err.message().find("info=7") != std::string::npos);
    g_mock_cuda.forced_remote_info = 0;

    destroy_context(h1);
    std::printf("CUSOLVERMP_WINS_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_cusolvermp_driver"
    sources = [
        str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
        str(ROOT / "src/ffi/cpp/cusolvermp/context.cc"),
        str(ROOT / "src/ffi/cpp/cusolvermp/eigh_ffi.cc"),
        str(ROOT / "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc"),
        str(ROOT / "src/ffi/cpp/cusolvermp/batched_potrs_ffi.cc"),
        str(driver),
    ]
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2",
            "-Wall", "-Wextra", "-Werror",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{ROOT}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            f"-I{ROOT / 'src/ffi/cpp/common'}",
            *sources,
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "CUSOLVERMP_WINS_OK" in res.stdout


def test_cusolvermp_row_major_solve_lu_cpp_numerical_parity(tmp_path: Path):
    """Execute BatchedSolveLuImpl(row_major=true) on multi-q F64 & C128 non-square B and verify <1e-13."""
    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "cuda_stubs_rm"
    _write_cuda_stubs(stubs)

    harness = tmp_path / "test_rm_lu.cc"
    harness.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "cuda_runtime.h"
#include "cusolverMp.h"
MockCudaCounters g_mock_cuda;

// Include implementation directly to exercise BatchedSolveLuImpl(row_major=true) end-to-end.
#include "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc"

namespace lorrax_ffi::cusolvermp {
int64_t create_context(int rank, int world_size, uintptr_t nccl_unique_id_addr,
                       int nccl_unique_id_nbytes, int p, int q, bool grid_layout_col_major);
void destroy_context(int64_t ctx_handle);
cudaError_t transpose_inplace_square_f64(int64_t n, double* data, cudaStream_t) {
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j)
            std::swap(data[i * n + j], data[j * n + i]);
    return cudaSuccess;
}
cudaError_t transpose_inplace_square_c128(int64_t n, std::complex<double>* data, cudaStream_t) {
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j)
            std::swap(data[i * n + j], data[j * n + i]);
    return cudaSuccess;
}
}

template <typename T>
double check_rm_solve(lorrax_ffi::cusolvermp::LorraxCusolverMpCtx* ctx, int64_t nq, int64_t n, int64_t nrhs) {
    std::vector<T> A(nq * n * n), B(nq * n * nrhs);
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                double re = std::sin(0.37 * (i + 1) + 0.53 * (j + 1) + 0.19 * (q + 1));
                if (i == j) re += 4.0 + 0.3 * double(q);
                if constexpr (std::is_same_v<T, double>) {
                    A[q * n * n + i * n + j] = re;
                } else {
                    double im = std::cos(0.41 * (i + 1) - 0.29 * (j + 1) + 0.23 * (q + 1));
                    A[q * n * n + i * n + j] = T(re, im);
                }
            }
            for (int64_t j = 0; j < nrhs; ++j) {
                double re = std::cos(0.61 * (i + 1) + 0.17 * (j + 1) + 0.43 * (q + 1));
                if constexpr (std::is_same_v<T, double>) {
                    B[q * n * nrhs + i * nrhs + j] = re;
                } else {
                    double im = std::sin(0.23 * (i + 1) + 0.71 * (j + 1) - 0.11 * (q + 1));
                    B[q * n * nrhs + i * nrhs + j] = T(re, im);
                }
            }
        }
    }
    const std::vector<T> A_orig = A;
    const std::vector<T> B_orig = B;
    // Test IN-PLACE aliasing: X_out == B_in!
    ::xla::ffi::DiagnosticEngine diag;
    auto scratch = *::xla::ffi::CtxDecoding<::xla::ffi::ScratchAllocator>::Decode(nullptr, nullptr, diag);
    auto err = lorrax_ffi::cusolvermp_batched_solve_lu::BatchedSolveLuImpl<T>(
        nq, n, nrhs, n, n, n, nrhs, ctx->stream, scratch, ctx,
        A.data(), B.data(), nullptr, B.data(), /*row_major=*/true);
    assert(err.success());
    // A must be untouched (read-only).
    assert(A == A_orig);
    // Verify row-major A_q @ X_q == B_orig_q to < 1e-13.
    double max_res = 0.0;
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < nrhs; ++j) {
                T acc{};
                for (int64_t k = 0; k < n; ++k) {
                    acc += A_orig[q * n * n + i * n + k] * B[q * n * nrhs + k * nrhs + j];
                }
                max_res = std::max(max_res, std::abs(acc - B_orig[q * n * nrhs + i * nrhs + j]));
            }
        }
    }
    return max_res;
}

int main() {
    ncclUniqueId uid{};
    int64_t h = lorrax_ffi::cusolvermp::create_context(
        0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, false);
    auto* ctx = reinterpret_cast<lorrax_ffi::cusolvermp::LorraxCusolverMpCtx*>(h);

    // Run nq=4 (non-square B: n=6, nrhs=4) in F64 and C128; also verify 1*ipiv_slice + 1-slice tiles.
    g_mock_cuda.geam_calls = 0;
    double res_f64 = check_rm_solve<double>(ctx, 4, 6, 4);
    double res_c128 = check_rm_solve<std::complex<double>>(ctx, 4, 6, 4);
    assert(res_f64 < 1e-13);
    assert(res_c128 < 1e-13);
    // 3 geam calls per q (A rm->cm, B rm->cm, X cm->rm) * 4 slices * 2 dtypes = 24
    assert(g_mock_cuda.geam_calls == 24);
    // Persistent workspace for nq=4 must hold 1*ipiv + 1*A_tile + 1*B_tile, far smaller than nq*tiles.
    assert(ctx->d_workspace_bytes > 0);
    lorrax_ffi::cusolvermp::destroy_context(h);
    std::printf("RM_LU_PARITY_OK f64=%g c128=%g\n", res_f64, res_c128);
    return 0;
}
""")
    exe = tmp_path / "test_rm_lu"
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2",
            "-Wall", "-Wextra", "-Werror",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{ROOT}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            f"-I{ROOT / 'src/ffi/cpp/common'}",
            str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
            str(ROOT / "src/ffi/cpp/cusolvermp/context.cc"),
            str(harness),
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "RM_LU_PARITY_OK" in res.stdout


def test_cusolvermp_python_release_workspace_and_rm_dispatch(monkeypatch):
    """Verify release_cusolvermp_workspace(), loader target tables, and row-major LU dispatch."""
    from distrib_la import _cusolvermp as mp, loader
    from ffi.common import ffi_loader

    # Both loaders register the row-major target and preserve ABI version 15.
    assert loader._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_solve_lu_rm"] == "CusolverMpBatchedSolveLuRowMajorFfi"
    assert ffi_loader._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_solve_lu_rm"] == "CusolverMpBatchedSolveLuRowMajorFfi"
    assert loader.LORRAX_FFI_ABI_VERSION == ffi_loader.LORRAX_FFI_ABI_VERSION == 15

    # release_cusolvermp_workspace() is a quiet no-op when no context/CUDA lib is open.
    saved_cache = dict(mp._CTX_CACHE)
    try:
        mp._CTX_CACHE.clear()
        monkeypatch.setattr(loader, "loaded_lib_path", lambda _p: None)
        assert mp.release_cusolvermp_workspace() is False

        called = []
        class _FakeRelease:
            argtypes = None
            restype = None
            def __call__(self):
                called.append(True)

        fake_release = _FakeRelease()
        monkeypatch.setattr(loader, "loaded_lib_path", lambda _p: "/fake/liblorrax_ffi.so")
        monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace(lrx_cusolvermp_release_workspace=fake_release))
        assert mp.release_cusolvermp_workspace() is True
        assert called == [True] and fake_release.argtypes == [] and fake_release.restype is None

        # Graceful False on an older .so lacking the symbol.
        monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
        assert mp.release_cusolvermp_workspace() is False
    finally:
        mp._CTX_CACHE.clear()
        mp._CTX_CACHE.update(saved_cache)

    # Verify batched_distributed_solve_lu selects row-major target for nq >= 1 (zero batch transpose)
    # and falls back to col-major target only when row-major target is unavailable.
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    monkeypatch.setattr(mp, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 42)
    captured = []

    def fake_ffi_call(target, outputs, **kwargs):
        def _invoke(*args, **attrs):
            captured.append((target, kwargs.get("input_output_aliases"), tuple(a.shape for a in args)))
            if isinstance(outputs, tuple):
                return tuple(jnp.zeros(o.shape, o.dtype) for o in outputs)
            return jnp.zeros(outputs.shape, outputs.dtype)
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(mp._JIT_CACHE)
    try:
        mp._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda t, _p: t == mp._SOLVE_LU_RM_TARGET)
        A3 = jnp.ones((3, 8, 8), dtype=jnp.complex128)
        B3 = jnp.ones((3, 8, 4), dtype=jnp.complex128)
        X3 = mp.batched_distributed_solve_lu(A3, B3, mesh=mesh)
        assert X3.shape == (3, 8, 4)
        assert captured[-1] == (mp._SOLVE_LU_RM_TARGET, {1: 0}, ((3, 8, 8), (3, 8, 4)))

        # nq == 1 also uses row-major target when available (avoids XLA A_T/B_T/X_T copies).
        A1 = jnp.ones((1, 8, 8), dtype=jnp.complex128)
        B1 = jnp.ones((1, 8, 4), dtype=jnp.complex128)
        X1 = mp.batched_distributed_solve_lu(A1, B1, mesh=mesh)
        assert X1.shape == (1, 8, 4)
        assert captured[-1] == (mp._SOLVE_LU_RM_TARGET, {1: 0}, ((1, 8, 8), (1, 8, 4)))

        # When row-major target is unavailable, fall back to col-major target.
        monkeypatch.setattr(loader, "has_target", lambda _t, _p: False)
        X1_cm = mp.batched_distributed_solve_lu(A1, B1, mesh=mesh)
        assert X1_cm.shape == (1, 8, 4)
        assert captured[-1] == (mp._SOLVE_LU_TARGET, {0: 1, 1: 0}, ((1, 8, 8), (1, 4, 8)))
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved_jit)


# ---------------------------------------------------------------------------
# 3. ScaLAPACK Interface-Only Wins (Real ScaLAPACK C++ + Python Relabeling)
# ---------------------------------------------------------------------------


def test_scalapack_cpp_eigh_cache_pool_and_direct_ipiv_live(tmp_path: Path):
    """Compile eigh_ffi.cc & solve_lu_ffi.cc against real libscalapack-openmpi and execute."""
    if MPICXX is None:
        pytest.skip("mpicxx not available")
    scalapack_lib = Path("/usr/lib/x86_64-linux-gnu/libscalapack-openmpi.so")
    if not scalapack_lib.exists():
        pytest.skip("libscalapack-openmpi not installed")
    jax_inc = jax.ffi.include_dir()

    driver = tmp_path / "test_scalapack_live.cc"
    driver.write_text(r"""
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>
#include <mpi.h>

#include "src/ffi/cpp/scalapack/eigh_ffi.cc"
#include "src/ffi/cpp/scalapack/solve_lu_ffi.cc"

template <typename T>
void check_eigh(lorrax_ffi::mesh::MeshCtx* ctx, int64_t nq, int64_t n, int64_t g) {
    std::vector<T> A(nq * n * n), Z(nq * n * n);
    std::vector<double> W(nq * n);
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                double re = std::cos(0.13 * (i + 1) * (j + 1) + 0.7 * (q + 1)) / double(n);
                if (i == j) re += double(i + 1) * 0.25 + double(q);
                if constexpr (std::is_same_v<T, double>) {
                    A[q * n * n + i + j * n] = re;
                } else {
                    double im = (i == j) ? 0.0 : (i > j ? 1.0 : -1.0) * std::sin(0.17 * (i + j + 2) + 0.3 * q) / double(n);
                    A[q * n * n + i + j * n] = T(re, im);
                }
            }
        }
    }
    // Call twice to exercise both cache miss (query + pool grow) and cache hit (cached WorkSizes + pool reuse).
    for (int iter = 0; iter < 2; ++iter) {
        auto err = lorrax_ffi::scalapack_eigh::EighImpl<T>(
            nq, n, g, ctx,
            A.data(), int64_t(A.size()),
            W.data(), int64_t(W.size()),
            Z.data(), int64_t(Z.size()));
        assert(err.success());
        for (int64_t q = 0; q < nq; ++q) {
            for (int64_t i = 1; i < n; ++i) assert(W[q * n + i] >= W[q * n + i - 1] - 1e-14);
            double max_res = 0.0, max_orth = 0.0;
            for (int64_t col = 0; col < n; ++col) {
                for (int64_t row = 0; row < n; ++row) {
                    T az{};
                    for (int64_t k = 0; k < n; ++k)
                        az += A[q * n * n + row + k * n] * Z[q * n * n + k + col * n];
                    max_res = std::max(max_res, std::abs(az - Z[q * n * n + row + col * n] * W[q * n + col]));
                }
                for (int64_t c2 = 0; c2 < n; ++c2) {
                    T dot{};
                    for (int64_t k = 0; k < n; ++k) {
                        T z1 = Z[q * n * n + k + col * n];
                        if constexpr (!std::is_same_v<T, double>) z1 = std::conj(z1);
                        dot += z1 * Z[q * n * n + k + c2 * n];
                    }
                    double want = (col == c2) ? 1.0 : 0.0;
                    max_orth = std::max(max_orth, std::abs(dot - T(want)));
                }
            }
            assert(max_res < 1e-12);
            assert(max_orth < 1e-12);
        }
    }
}

template <typename T>
void check_lu(lorrax_ffi::mesh::MeshCtx* ctx, int64_t nq, int64_t n, int64_t nrhs, int64_t g) {
    std::vector<T> A(nq * n * n), LU(nq * n * n), B(nq * n * nrhs), X(nq * n * nrhs);
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                double re = std::sin(0.21 * (i + 1) + 0.37 * (j + 1) + 0.5 * q);
                if (i == j) re += 5.0 + double(q);
                if constexpr (std::is_same_v<T, double>) A[q * n * n + i + j * n] = re;
                else A[q * n * n + i + j * n] = T(re, std::cos(0.19 * (i + 1) - 0.31 * (j + 1)));
            }
        }
        for (int64_t j = 0; j < nrhs; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                double re = std::cos(0.41 * (i + 1) + 0.23 * (j + 1) + 0.3 * q);
                if constexpr (std::is_same_v<T, double>) B[q * n * nrhs + i + j * n] = re;
                else B[q * n * nrhs + i + j * n] = T(re, std::sin(0.29 * (i + 1) + 0.11 * (j + 1)));
            }
        }
    }
    auto err = lorrax_ffi::scalapack_solve_lu::SolveLuImpl<T>(
        nq, n, nrhs, g, nrhs, ctx,
        A.data(), int64_t(A.size()),
        B.data(), int64_t(B.size()),
        LU.data(), int64_t(LU.size()),
        X.data(), int64_t(X.size()));
    assert(err.success());
    double max_res = 0.0;
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t j = 0; j < nrhs; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                T ax{};
                for (int64_t k = 0; k < n; ++k)
                    ax += A[q * n * n + i + k * n] * X[q * n * nrhs + k + j * n];
                max_res = std::max(max_res, std::abs(ax - B[q * n * nrhs + i + j * n]));
            }
        }
    }
    assert(max_res < 1e-12);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    lorrax_ffi::mesh::MeshCtx ctx{};
    ctx.comm = MPI_COMM_WORLD;
    ctx.rank = 0; ctx.world_size = 1; ctx.p = 1; ctx.q = 1;
    // Test eigh with non-dividing nb=64 on n=72 (1x1) and nb=16 on n=32 for both F64 and C128.
    check_eigh<double>(&ctx, 2, 72, 64);
    check_eigh<std::complex<double>>(&ctx, 2, 72, 64);
    assert(lorrax_ffi::scalapack_eigh::work_cache().size() == 2);
    // Test fused solve_lu (pXgetrf + pXgetrs) for both F64 and C128.
    check_lu<double>(&ctx, 3, 24, 10, 16);
    check_lu<std::complex<double>>(&ctx, 3, 24, 10, 16);
    MPI_Finalize();
    std::printf("SCALAPACK_LIVE_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_scalapack_live"
    subprocess.run(
        [
            MPICXX, "-std=c++17", "-O2",
            "-Wall", "-Wextra", "-Werror", "-DOMPI_SKIP_MPICXX=1",
            f"-isystem{jax_inc}",
            f"-I{ROOT}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            f"-I{ROOT / 'src/ffi/cpp/common'}",
            str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
            str(driver),
            "-lscalapack-openmpi", "-llapack", "-lblas", "-ldl",
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "SCALAPACK_LIVE_OK" in res.stdout


def test_scalapack_eigh_layout_properties():
    """Verify eigh_layout(n, p) covers all p=1..8 and tiles (including primes and 20k MKL case)."""
    from distrib_la._scalapack import _BLOCK_MAX, _BLOCK_MIN, eigh_layout

    # 1x1 grid: no padding, nb capped at 64.
    for n in (1, 16, 64, 65, 100, 20000):
        side, nb = eigh_layout(n, 1)
        assert side == n and nb == min(n, _BLOCK_MIN)

    # Square grids p=2..8: tiles <= 128 stay whole; larger tiles get nb in [64, 128] with pad < 64.
    sample_tiles = list(range(1, 260)) + [301, 511, 512, 1009, 2048, 3954, 5000, 10000, 10002, 15013]
    for p in range(2, 9):
        for local in sample_tiles:
            n = p * local
            side, nb = eigh_layout(n, p)
            tile = side // p
            assert side % p == 0 and side >= n and tile % nb == 0
            if local <= _BLOCK_MAX:
                assert (side, nb) == (n, local)
            else:
                assert _BLOCK_MIN <= nb <= _BLOCK_MAX
                assert 0 <= tile - local < _BLOCK_MIN


def _scalapack_cyclic_oracle(local_A_T_shards: np.ndarray, *, p: int, g: int):
    """Exact ScaLAPACK 2D block-cyclic oracle on a p x p grid (col-major tiles, block g).

    local_A_T_shards: shape (p, p, nq, local, local) where [rx, ry, q, c_loc, r_loc] = A_local(r_loc, c_loc).
    Returns (W (nq, n), Z_T_shards (p, p, nq, local, local)) matching ScaLAPACK's exact output layout.
    """
    nq, local = local_A_T_shards.shape[2], local_A_T_shards.shape[3]
    n = p * local
    C = local // g
    W_all = np.empty((nq, n), dtype=np.float64)
    Z_T_shards = np.empty_like(local_A_T_shards)
    for q in range(nq):
        B = np.empty((n, n), dtype=local_A_T_shards.dtype)
        for rx in range(p):
            for ry in range(p):
                # local_A_T_shards[rx, ry, q] has axis 0 = c_loc, axis 1 = r_loc => transpose = (r_loc, c_loc)
                tile = local_A_T_shards[rx, ry, q].T
                for cr in range(C):
                    r0 = (cr * p + rx) * g
                    for cc in range(C):
                        c0 = (cc * p + ry) * g
                        B[r0:r0 + g, c0:c0 + g] = tile[cr * g:(cr + 1) * g, cc * g:(cc + 1) * g]
        w, u = np.linalg.eigh(B)
        W_all[q] = w
        for rx in range(p):
            for ry in range(p):
                tile_u = np.empty((local, local), dtype=B.dtype)
                for cr in range(C):
                    r0 = (cr * p + rx) * g
                    for cc in range(C):
                        c0 = (cc * p + ry) * g
                        tile_u[cr * g:(cr + 1) * g, cc * g:(cc + 1) * g] = u[r0:r0 + g, c0:c0 + g]
                Z_T_shards[rx, ry, q] = tile_u.T
    return W_all, Z_T_shards


def test_scalapack_python_relabeling_and_sentinel_padding_2x2_parity(monkeypatch):
    """End-to-end 2x2 JAX test of _scalapack.batched_distributed_eigh with Pi A Pi^T relabeling & padding."""
    from distrib_la import _scalapack as sp

    mesh = _make_2x2_mesh()
    px = py = 2
    monkeypatch.setattr(sp, "validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(sp, "ensure_registered", lambda _m: None)
    monkeypatch.setattr(sp, "context_key", lambda _m: 7)

    def fake_ffi_call(target, outputs, **_kw):
        assert target == sp._EIGH_TARGET
        def _invoke(local_A_T, *, nq, n, g, ctx_key):
            del ctx_key
            # Gather all 4 shards inside shard_map via all_gather to run the exact global ScaLAPACK oracle.
            all_x = jax.lax.all_gather(local_A_T, "x", axis=0)      # (px, nq, local, local)
            all_xy = jax.lax.all_gather(all_x, "y", axis=1)         # (px, py, nq, local, local)
            def _host_oracle(shards_np):
                w, zt = _scalapack_cyclic_oracle(np.asarray(shards_np), p=px, g=int(g))
                return w, zt
            W_all, Z_T_all = jax.pure_callback(
                _host_oracle,
                (jax.ShapeDtypeStruct((nq, n), jnp.float64),
                 jax.ShapeDtypeStruct((px, py, nq, n // py, n // px), local_A_T.dtype)),
                all_xy,
            )
            rx = jax.lax.axis_index("x")
            ry = jax.lax.axis_index("y")
            return W_all, Z_T_all[rx, ry]
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(sp._JIT_CACHE)
    rng = np.random.default_rng(202616)
    try:
        sp._JIT_CACHE.clear()
        # 1) Unpadded relabeled (C=4 multiple of p=2, and C=3 non-multiple of p=2) in F64 & C128.
        for n, blk in ((32, 4), (24, 4)):
            for dtype in (np.float64, np.complex128):
                nq = 3
                A_np = np.stack([_hermitian(rng, n, dtype) for _ in range(nq)])
                A_sh = jax.device_put(A_np, NamedSharding(mesh, P(None, "x", "y")))
                W, Z = sp.batched_distributed_eigh(A_sh, mesh=mesh, block_size=blk)
                W_np, Z_np = np.asarray(W), np.asarray(Z)
                for q in range(nq):
                    ref_w = np.linalg.eigvalsh(A_np[q])
                    scale = np.linalg.norm(A_np[q])
                    assert np.max(np.abs(W_np[q] - ref_w)) < 1e-12 * scale
                    assert np.linalg.norm(A_np[q] @ Z_np[q] - Z_np[q] * W_np[q][None, :]) < 1e-12 * scale
                    assert np.linalg.norm(Z_np[q].conj().T @ Z_np[q] - np.eye(n)) < 1e-12

        # 2) Sentinel-padded relabeled: local=131 (prime > 128) => n=262 -> padded side=264, nb=66.
        n_pad = 262
        A_pad = np.stack([_hermitian(rng, n_pad, np.complex128) - 0.5 * np.eye(n_pad) for _ in range(2)])
        A_pad_sh = jax.device_put(A_pad, NamedSharding(mesh, P(None, "x", "y")))
        W_p, Z_p = sp.batched_distributed_eigh(A_pad_sh, mesh=mesh)
        W_p_np, Z_p_np = np.asarray(W_p), np.asarray(Z_p)
        assert W_p_np.shape == (2, n_pad) and Z_p_np.shape == (2, n_pad, n_pad)
        for q in range(2):
            ref_w = np.linalg.eigvalsh(A_pad[q])
            scale = np.linalg.norm(A_pad[q])
            assert np.max(np.abs(W_p_np[q] - ref_w)) < 1e-12 * scale
            assert np.linalg.norm(A_pad[q] @ Z_p_np[q] - Z_p_np[q] * W_p_np[q][None, :]) < 1e-12 * scale
            assert np.linalg.norm(Z_p_np[q].conj().T @ Z_p_np[q] - np.eye(n_pad)) < 1e-12
    finally:
        sp._JIT_CACHE.clear()
        sp._JIT_CACHE.update(saved_jit)


def test_scalapack_solve_lu_relabeling_cancels_pi_2x2(monkeypatch):
    """Verify Pi A Pi^T / Pi B relabeling in _scalapack.batched_distributed_solve_lu cancels identically."""
    from distrib_la import _scalapack as sp

    mesh = _make_2x2_mesh()
    px = py = 2
    monkeypatch.setattr(sp, "validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(sp, "ensure_registered", lambda _m: None)
    monkeypatch.setattr(sp, "context_key", lambda _m: 9)
    seen_g = []

    def fake_ffi_call(target, outputs, **_kw):
        assert target == sp._SOLVE_LU_TARGET
        def _invoke(local_A_T, local_B_T, *, nq, n, nrhs, g, nb_b, ctx_key):
            del ctx_key
            seen_g.append(int(g))
            all_A = jax.lax.all_gather(jax.lax.all_gather(local_A_T, "x", axis=0), "y", axis=1)
            all_B = jax.lax.all_gather(jax.lax.all_gather(local_B_T, "x", axis=0), "y", axis=1)

            def _lu_oracle(a_sh, b_sh):
                a_sh, b_sh = np.asarray(a_sh), np.asarray(b_sh)
                local_n = n // px
                local_b = nrhs // py
                C = local_n // int(g)
                x_out = np.empty_like(b_sh)
                for q in range(nq):
                    A_p = np.empty((n, n), dtype=a_sh.dtype)
                    B_p = np.empty((n, nrhs), dtype=b_sh.dtype)
                    for rx in range(px):
                        for ry in range(py):
                            ta = a_sh[rx, ry, q].T
                            tb = b_sh[rx, ry, q].T
                            for cr in range(C):
                                r0 = (cr * px + rx) * int(g)
                                B_p[r0:r0 + int(g), ry * local_b:(ry + 1) * local_b] = tb[cr * int(g):(cr + 1) * int(g), :]
                                for cc in range(C):
                                    c0 = (cc * py + ry) * int(g)
                                    A_p[r0:r0 + int(g), c0:c0 + int(g)] = ta[cr * int(g):(cr + 1) * int(g), cc * int(g):(cc + 1) * int(g)]
                    X_p = np.linalg.solve(A_p, B_p)
                    for rx in range(px):
                        for ry in range(py):
                            tx = np.empty((local_n, local_b), dtype=b_sh.dtype)
                            for cr in range(C):
                                r0 = (cr * px + rx) * int(g)
                                tx[cr * int(g):(cr + 1) * int(g), :] = X_p[r0:r0 + int(g), ry * local_b:(ry + 1) * local_b]
                            x_out[rx, ry, q] = tx.T
                return x_out, a_sh

            X_all, LU_all = jax.pure_callback(
                _lu_oracle,
                (jax.ShapeDtypeStruct((px, py, nq, nrhs // py, n // px), local_B_T.dtype),
                 jax.ShapeDtypeStruct((px, py, nq, n // py, n // px), local_A_T.dtype)),
                all_A, all_B,
            )
            rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            return X_all[rx, ry], LU_all[rx, ry]
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(sp._JIT_CACHE)
    rng = np.random.default_rng(77)
    try:
        sp._JIT_CACHE.clear()
        # n=384 on 2x2 => local=192 > 128 => relabeled g=96 (zero movement, zero padding).
        nq, n, nrhs = 2, 384, 8
        A_np = rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)) + 20.0 * np.eye(n)
        B_np = rng.standard_normal((nq, n, nrhs)) + 1j * rng.standard_normal((nq, n, nrhs))
        X = sp.batched_distributed_solve_lu(
            jax.device_put(A_np, NamedSharding(mesh, P(None, "x", "y"))),
            jax.device_put(B_np, NamedSharding(mesh, P(None, "x", "y"))),
            mesh=mesh,
        )
        X_np = np.asarray(X)
        assert seen_g == [96]
        for q in range(nq):
            assert np.linalg.norm(A_np[q] @ X_np[q] - B_np[q]) < 1e-12 * np.linalg.norm(B_np[q])
    finally:
        sp._JIT_CACHE.clear()
        sp._JIT_CACHE.update(saved_jit)


# ---------------------------------------------------------------------------
# 4. _batch_reshard.py Single-Round Scan Invariant
# ---------------------------------------------------------------------------


def test_batch_reshard_rounds_parity_single_round_scan():
    """reshard_rounds_call preserves <1e-13 parity across rounds=1,2,3 without doubling HBM."""
    from distrib_la._batch_reshard import reshard_rounds_call

    mesh = _make_2x2_mesh()
    rng = np.random.default_rng(1234)
    nq, n, nrhs = 6, 8, 4
    A_h = np.stack([_hermitian(rng, n, np.complex128) for _ in range(nq)])
    A_sh = jax.device_put(A_h, NamedSharding(mesh, P(None, "x", "y")))

    w1, z1 = reshard_rounds_call("eigh", mesh, A_sh, rounds=1)
    for r in (2, 3):
        wr, zr = reshard_rounds_call("eigh", mesh, A_sh, rounds=r)
        np.testing.assert_allclose(np.asarray(wr), np.asarray(w1), atol=1e-13, rtol=1e-13)
        for q in range(nq):
            zq = np.asarray(zr)[q]
            assert np.linalg.norm(A_h[q] @ zq - zq * np.asarray(wr)[q][None, :]) < 1e-12

    A_lu = rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)) + 5.0 * np.eye(n)
    B_lu = rng.standard_normal((nq, n, nrhs)) + 1j * rng.standard_normal((nq, n, nrhs))
    X1 = reshard_rounds_call(
        "solve_lu", mesh,
        jax.device_put(A_lu, NamedSharding(mesh, P(None, "x", "y"))),
        jax.device_put(B_lu, NamedSharding(mesh, P(None, "x", "y"))),
        rounds=1,
    )
    for r in (2, 3):
        Xr = reshard_rounds_call(
            "solve_lu", mesh,
            jax.device_put(A_lu, NamedSharding(mesh, P(None, "x", "y"))),
            jax.device_put(B_lu, NamedSharding(mesh, P(None, "x", "y"))),
            rounds=r,
        )
        np.testing.assert_allclose(np.asarray(Xr), np.asarray(X1), atol=1e-13, rtol=1e-13)


# ==========================================================================
# Source: tests/test_w16_route_and_comm.py
# ==========================================================================
import importlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401


GIB = 1 << 30


# ---------------------------------------------------------------------------
# 1. Unified communication-aware decide_route across the full Pareto table
# ---------------------------------------------------------------------------

def test_decide_route_pareto_table_and_speed_crossover():
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")

    # (label, op, nb, n, ranks, room_gib, expected_route, expect_reason_substr)
    pareto = [
        # Si 4^3 P4: Q >= P, fits HBM -> local-batch
        ("Si 4^3 P4 eigh",        "eigh",     10,    960,   4, 28, "local-batch",      "full batch"),
        ("Si 4^3 P4 lu",          "solve_lu", 10,    960,   4, 28, "local-batch",      "full batch"),
        # CrI3 4k P4 & P16: fits HBM & u >= eta_mp -> local-batch
        ("CrI3 4k P4",            "eigh",      6,   3200,   4, 28, "local-batch",      "full batch"),
        ("CrI3 4k P16",           "eigh",      6,   3200,  16, 28, "local-batch",      "u="),
        # CrI3 8k P4 & P16: Q >= P, fits HBM -> local-batch
        ("CrI3 8k P4",            "eigh",     16,   6400,   4, 56, "local-batch",      "full batch"),
        ("CrI3 8k P16",           "eigh",     16,   6400,  16, 56, "local-batch",      "full batch"),
        # 148-at (Q=7, n=16384):
        #   P16 80GB (56 GiB room): fits HBM (34.4 GiB) AND u=7/16=0.438 >= eta_mp=0.342 -> local-batch
        ("148-at P16 80GB eigh",  "eigh",      7,  16384,  16, 56, "local-batch",      "u="),
        ("148-at P16 80GB lu",    "solve_lu",  7,  16384,  16, 56, "local-batch",      "u="),
        #   P16 40GB (28 GiB room): local single-mat eigh 34.4 GiB > 28 GiB -> distributed-face (HBM)
        ("148-at P16 40GB eigh",  "eigh",      7,  16384,  16, 28, "distributed-face", "room"),
        #   P36 80GB (56 GiB room): fits HBM; calibrated multi-node eigh eta_mp < u=7/36 -> local-batch,
        #   while solve_lu eta_mp > u=7/36 -> distributed-face (SPEED!)
        ("148-at P36 80GB eigh",  "eigh",      7,  16384,  36, 56, "local-batch",      "u="),
        ("148-at P36 80GB lu",    "solve_lu",  7,  16384,  36, 56, "distributed-face", "speed crossover"),
        #   P64 80GB (56 GiB room): nb=7 < 64//4=16 triggers W46 batch_reshard underfill guard
        #   (avoids idling 89% of ranks at P >= 64) -> distributed-face across all platforms.
        ("148-at P64 80GB eigh",  "eigh",      7,  16384,  64, 56, "distributed-face", "underfilled"),
        ("148-at P64 80GB lu",    "solve_lu",  7,  16384,  64, 56, "distributed-face", "underfilled"),
        # 250-at / 500-at / 1000-at: HBM wall -> distributed-face
        ("250-at P36 80GB eigh",  "eigh",      4,  28000,  36, 60, "distributed-face", "room"),
        ("250-at P36 80GB lu",    "solve_lu",  4,  30000,  36, 60, "distributed-face", "room"),
        ("500-at P64 80GB eigh",  "eigh",      2,  50000,  64, 60, "distributed-face", "underfilled"),
        ("500-at P64 80GB lu",    "solve_lu",  2,  50000,  64, 60, "distributed-face", "underfilled"),
        ("1000-at P144 80GB",     "eigh",      1, 100000, 144, 60, "distributed-face", "underfilled"),
    ]
    for label, op, nb, n, ranks, room_gib, want_route, want_why in pareto:
        per_plat = {}
        for plat in ("CUDA", "ROCM", "cpu"):
            dec = distrib_la.decide_route(
                op, nb=nb, n=n, dtype=np.complex128,
                ranks=ranks, room=room_gib * GIB, platform=plat,
            )
            # ROCm solve_lu uses calibrated native2d speed-crossover (lower eta_mp), so
            # speed-only crossover rows stay local-batch on ROCm when HBM fits; all HBM-wall
            # and non-crossover rows are identical across CUDA, ROCm, and CPU.
            if plat == "ROCM" and op == "solve_lu" and want_why == "speed crossover":
                assert dec.route == "local-batch", f"{label} ({plat}): got {dec}"
                assert dec.local_batch is True
                continue
            assert dec.route == want_route, f"{label} ({plat}): got {dec}"
            assert dec.local_batch == (want_route == "local-batch"), f"{label}: {dec}"
            assert want_why in dec.reason, f"{label}: expected {want_why!r} in {dec.reason!r}"
            per_plat[plat] = (dec.route, dec.local_batch, dec.rounds, dec.per_rank)
        assert per_plat["CUDA"] == per_plat["cpu"]
        if "ROCM" in per_plat:
            assert per_plat["CUDA"] == per_plat["ROCM"]

    # If no distributed provider is available, speed crossover never forces distributed-face.
    dec_no_dist = distrib_la.decide_route(
        "solve_lu", nb=7, n=16384, dtype=np.complex128, ranks=64, room=56 * GIB,
        whole_mesh_available=False,
    )
    assert dec_no_dist.local_batch and dec_no_dist.route == "local-batch"

    # Exact formula check for Wave 31.8 calibrated op/interconnect _speed_prefers_distributed
    L_36 = 16384.0 / 6.0
    pref_eigh, u_eigh, eta_eigh = pm._speed_prefers_distributed(
        7, 16384, 36, np.complex128, op="eigh", per_node=4,
    )
    assert pref_eigh is False
    assert u_eigh == pytest.approx(7.0 / 36.0)
    assert eta_eigh == pytest.approx(
        1.0 / (1.0 / 0.50 + 4500.0 / L_36 + (4800.0 * math.sqrt(6.0) / L_36) ** 2)
    )
    pref_lu, u_lu, eta_lu = pm._speed_prefers_distributed(
        7, 16384, 36, np.complex128, op="solve_lu", per_node=4,
    )
    assert pref_lu is True
    assert u_lu == pytest.approx(7.0 / 36.0)
    assert eta_lu == pytest.approx(
        1.0 / (1.0 / 0.65 + 2500.0 / L_36 + (1200.0 * math.sqrt(6.0) / L_36) ** 2)
    )


def test_unified_predicates_delegate_to_decide_route(mesh2x2):
    import distrib_la
    mm = importlib.import_module("distrib_la.matmul")
    ws = importlib.import_module("distrib_la.workspace")
    from lxkit import memory

    # 1. matmul.staged_fits uses unified decide_route (HBM wall + speed crossover)
    # Fits HBM & full batch (nb=4 >= P=4) -> True
    assert mm.staged_fits(mesh2x2, (4, 128, 128), (4, 128, 128), np.complex128, "N", "N", 1 * GIB)
    # Fits HBM & small matrix nb=1 (u=0.25 > eta_mp=0.014) -> True
    assert mm.staged_fits(mesh2x2, (1, 128, 128), (1, 128, 128), np.complex128, "N", "N", 1 * GIB)
    # Fits HBM, BUT nb=1 & n=8192 (u=0.25 < eta_mp=0.342) -> False (panel_matmul wins on speed)
    assert not mm.staged_fits(mesh2x2, (1, 8192, 8192), (1, 8192, 8192), np.complex128, "N", "N", 64 * GIB)
    # Overflows HBM (room=0) -> False
    assert not mm.staged_fits(mesh2x2, (4, 128, 128), (4, 128, 128), np.complex128, "N", "N", 0)

    # 2. Plan.admits_local_batch uses the same speed crossover
    native = distrib_la.plan("eigh", mesh2x2, n=8192, backend="off", batched_route="auto")
    dist_plan = replace(native, requested="auto", backend="cusolvermp", budget_bytes=64 * GIB)
    ok_batch, _ = dist_plan.admits_local_batch(10 * GIB, nb=4, n=8192, dtype=np.complex128)
    ok_under, why_under = dist_plan.admits_local_batch(10 * GIB, nb=1, n=8192, dtype=np.complex128)
    assert ok_batch is True
    assert ok_under is False and "speed crossover" in why_under
    # ``distributed`` resolved to ``one_device`` by its size keeps its library when runnable
    # (guards 2-5), so the crossover holds there too; without a runnable library (e.g. emulated
    # CPU mesh without ScaLAPACK) or for explicit ``one_device``, it stays local-batch safely.
    sized = replace(native, requested="distributed", backend="one_device", budget_bytes=64 * GIB)
    assert sized.admits_local_batch(10 * GIB, nb=1, n=8192, dtype=np.complex128)[0] is True
    with patch("distrib_la.resolve.distributed_backend_available", return_value=True):
        assert sized.admits_local_batch(10 * GIB, nb=4, n=8192, dtype=np.complex128)[0] is True
        assert sized.admits_local_batch(10 * GIB, nb=1, n=8192, dtype=np.complex128)[0] is False
    named = replace(native, requested="one_device", backend="one_device", budget_bytes=64 * GIB)
    with patch("distrib_la.resolve.distributed_backend_available", return_value=True):
        assert named.admits_local_batch(10 * GIB, nb=1, n=8192, dtype=np.complex128)[0] is True

    # 3. provider_contexts skips distributed vendor context when route_decision is local_batch
    dec_local = distrib_la.decide_route("eigh", nb=4, n=512, ranks=4, room=16 * GIB)
    dec_dist = distrib_la.decide_route("eigh", nb=1, n=8192, ranks=4, room=32 * GIB)
    fake_leg = SimpleNamespace(accelerator=True, distributed_context=(1.65e9, "cuSOLVERMp ctx"), second_context=(0.0, ""))
    saved_run = dict(memory._RUN)
    try:
        memory.set_budget(60 * GIB)
        with patch.object(memory, "_leg", return_value=fake_leg):
            assert ws.provider_contexts(dist_plan, route_decision=dec_local).fixed == 0.0
            assert ws.provider_contexts(dist_plan, route_decision=dec_dist).fixed == pytest.approx(1.65e9)
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)


# ---------------------------------------------------------------------------
# 2. Retired linalg refusal, lazy memory context policy & workspace probing
# ---------------------------------------------------------------------------

def test_linalg_auto_config_and_memory_context_policy(tmp_path, mesh2x2, monkeypatch):
    from gw import gw_config
    from lxkit import memory
    import distrib_la
    from distrib_la import _cusolvermp, workspace as ws

    # Retired linalg deck key is refused cleanly for all legacy values
    for val in ("local", "auto", "distributed"):
        deck = tmp_path / f"deck_{val}.in"
        deck.write_text(
            f"[cohsex]\nsys_dim = 3\nnval = 4\nncond = 4\nnumber_bands = 16\nlinalg = {val}\n"
        )
        with pytest.raises(ValueError, match="linalg"):
            gw_config.LorraxConfig.from_input_file(str(deck), resolve_hardware=False)

    # Memory model: outside_allowance withheld upfront; distributed_context deducted lazily once
    fake_leg = SimpleNamespace(
        accelerator=True,
        outside_allowance=2.0e9,
        distributed_context=(1.65e9, "cuSOLVERMp ctx"),
        second_context=(0.8e9, "second ctx"),
    )
    assert memory._outside(fake_leg) == pytest.approx(2.0e9)

    saved_run = dict(memory._RUN)
    try:
        with patch.object(memory, "_leg", return_value=fake_leg):
            memory.set_budget(60 * GIB)
            assert memory.contexts().fixed == pytest.approx(1.65e9)
            room_before = memory.room(bucketed=False)
            assert memory.note_distributed_context_open() == pytest.approx(1.65e9)
            assert memory.contexts().fixed == 0.0
            assert memory.room(bucketed=False) == pytest.approx(room_before - 1.65e9)
            # Second call is a no-op (no double deduction)
            assert memory.note_distributed_context_open() == 0.0
            assert memory.room(bucketed=False) == pytest.approx(room_before - 1.65e9)

        # Pricing a cusolvermp plan without an open context does not bootstrap cuSOLVERMp
        memory.set_budget(60 * GIB)
        native = distrib_la.plan("eigh", mesh2x2, n=64, backend="off", batched_route="auto")
        mp_plan = replace(native, requested="auto", backend="cusolvermp")
        pm = importlib.import_module("distrib_la.plan")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(_cusolvermp, "has_context", lambda _m: False)
        monkeypatch.setattr(_cusolvermp, "get_or_init_context",
                            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected ctx init")))
        monkeypatch.setattr(
            ws, "local_eigh_workspace",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected local_eigh_workspace call")),
        )
        side, _ = _cusolvermp.solve_layout(64, 2)
        expected_mp_ws = int(3.5 * (side // 2) * (side // 2) * np.dtype(np.complex128).itemsize + (64 << 20))
        assert pm.workspace_bytes_per_rank(mp_plan, "eigh", ((64, 64),), np.complex128) == expected_mp_ws
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)


# ---------------------------------------------------------------------------
# 3. Unified diagnostics = off | trace | strict mapping
# ---------------------------------------------------------------------------

def test_diagnostics_seam_mapping_and_roundtrip(tmp_path, monkeypatch):
    from gw import gw_config
    from lxkit import memory

    assert gw_config.resolve_diagnostics is memory.resolve_diagnostics
    assert gw_config.diagnostics_env is memory.diagnostics_env
    assert gw_config.DIAGNOSTICS_MODES == ("off", "trace", "strict")

    # Explicit modes & validation
    for raw, want in (("off", "off"), (" TRACE ", "trace"), ("Strict", "strict")):
        assert memory.resolve_diagnostics(raw) == want
    with pytest.raises(ValueError, match="off \\| trace \\| strict"):
        memory.resolve_diagnostics("verbose")

    # Env inference across existing knobs (including legacy LORRAX_MEM_DEBUG alias)
    assert memory.resolve_diagnostics(env={}) == "off"
    assert memory.resolve_diagnostics(env={"LORRAX_DEBUG_PRINT": "0", "LORRAX_SANITY": "warn"}) == "off"
    assert memory.resolve_diagnostics(env={"LORRAX_DEBUG_PRINT": "1"}) == "trace"
    assert memory.resolve_diagnostics(env={"LORRAX_MEM_DEBUG": "true"}) == "trace"
    assert memory.resolve_diagnostics(env={"LORRAX_MEMORY_TRACE": "/tmp/mem.jsonl"}) == "trace"
    assert memory.resolve_diagnostics(env={"LORRAX_MEMORY_RECEIPTS": "calibrate"}) == "trace"
    assert memory.resolve_diagnostics(env={"LORRAX_MEMORY_STRICT": "1"}) == "strict"
    assert memory.resolve_diagnostics(env={"LORRAX_SANITY": "strict"}) == "strict"
    # Strict dominates trace
    assert memory.resolve_diagnostics(env={"LORRAX_DEBUG_PRINT": "1", "LORRAX_SANITY": "strict"}) == "strict"

    # Forward mapping & round-trip identity
    for mode in memory.DIAGNOSTICS_MODES:
        mapped = memory.diagnostics_env(mode, trace_path="/tmp/t.jsonl")
        assert memory.resolve_diagnostics(env=mapped) == mode

    # LorraxConfig.debug.diagnostics integrates deck verbose + env cleanly
    for key in ("LORRAX_DEBUG_PRINT", "LORRAX_MEMORY_TRACE", "LORRAX_MEMORY_RECEIPTS",
                "LORRAX_MEMORY_STRICT", "LORRAX_SANITY"):
        monkeypatch.delenv(key, raising=False)
    deck = tmp_path / "diag.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nnval = 4\nncond = 4\nnumber_bands = 16\n")
    assert gw_config.LorraxConfig.from_input_file(str(deck), resolve_hardware=False).debug.diagnostics == "off"
    deck.write_text("[cohsex]\nsys_dim = 3\nnval = 4\nncond = 4\nnumber_bands = 16\nverbose = true\n")
    assert gw_config.LorraxConfig.from_input_file(str(deck), resolve_hardware=False).debug.diagnostics == "trace"
    monkeypatch.setenv("LORRAX_SANITY", "strict")
    assert gw_config.LorraxConfig.from_input_file(str(deck), resolve_hardware=False).debug.diagnostics == "strict"


# ---------------------------------------------------------------------------
# 4. parallel_transport G-split overlap exact parity < 1e-13 & O(1/P) HLO
# ---------------------------------------------------------------------------

def _reference_tile_overlaps(center_np, neighbor_np, c_idx, neigh_idx, g_idx, g_val):
    m_c, nd = neigh_idx.shape
    nb = center_np.shape[1]
    out = np.empty((m_c, nd, nb, nb), dtype=center_np.dtype)
    for ic in range(m_c):
        c = center_np[c_idx[ic]]  # (nb, ns, ngk)
        for idir in range(nd):
            n = neighbor_np[neigh_idx[ic, idir]]  # (nb, ns, ngk)
            n_wrap = np.take(n, g_idx[ic, idir], axis=-1)
            n_wrap = np.where(g_val[ic, idir][None, None, :], n_wrap, 0.0)
            out[ic, idir] = np.einsum("bsg,nsg->bn", np.conj(c), n_wrap)
    return out.reshape(m_c * nd, nb, nb)


@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
@pytest.mark.parametrize("ns,ngkmax", [(1, 37), (2, 41), (4, 32)])
def test_parallel_transport_g_slab_overlap_parity_and_hlo(mesh2x2, mesh_kind, ns, ngkmax):
    from common.wfn_layout import band_sphere_spec
    from file_io import parallel_transport as pt

    mesh = (Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
            if mesh_kind == "1x1" else mesh2x2)
    rng = np.random.default_rng(1603 + ns * 100 + ngkmax)
    n_c_tile, n_n_tile, m_c, nd, nb_pad = 4, 5, 3, 3, 16

    center_np = wf.cgrand(rng, n_c_tile, nb_pad, ns, ngkmax)
    neighbor_np = wf.cgrand(rng, n_n_tile, nb_pad, ns, ngkmax)
    # Include zero-padded tail bands to mirror WfnLoader band padding
    center_np[:, -3:, :, :] = 0.0
    neighbor_np[:, -3:, :, :] = 0.0

    c_idx = np.array([3, 0, 2], dtype=np.int32)
    neigh_idx = rng.integers(0, n_n_tile, size=(m_c, nd), dtype=np.int32)
    g_idx = rng.integers(0, ngkmax, size=(m_c, nd, ngkmax), dtype=np.int32)
    g_val = rng.random((m_c, nd, ngkmax)) > 0.25  # mix of valid and missing wrapped G-vectors

    ref = _reference_tile_overlaps(center_np, neighbor_np, c_idx, neigh_idx, g_idx, g_val)

    sphere_spec = band_sphere_spec()
    center_sh = wf.put(center_np, mesh, sphere_spec)
    neighbor_sh = wf.put(neighbor_np, mesh, sphere_spec)
    c_sh = wf.put(c_idx, mesh, P())
    n_sh = wf.put(neigh_idx, mesh, P())
    gi_sh = wf.put(g_idx, mesh, P())
    gv_sh = wf.put(g_val, mesh, P())

    scan_fn = pt._tile_overlap_scan_fn(mesh)
    got = scan_fn(center_sh, neighbor_sh, c_sh, n_sh, gi_sh, gv_sh)

    assert got.sharding.is_equivalent_to(NamedSharding(mesh, P(None, "x", "y")), 3)
    got_np = wf.gather(got)
    assert wf.rel_err(got_np, ref) < 1e-13
    assert float(np.max(np.abs(got_np - ref))) < 1e-13 * max(1.0, float(np.max(np.abs(ref))))

    if mesh_kind == "2x2":
        stablehlo = scan_fn.lower(center_sh, neighbor_sh, c_sh, n_sh, gi_sh, gv_sh).as_text()
        assert "all_to_all" in stablehlo
        assert "all_gather" not in stablehlo
        hlo = scan_fn.lower(center_sh, neighbor_sh, c_sh, n_sh, gi_sh, gv_sh).compile().as_text()
        assert "all-to-all" in hlo
        assert "all-gather(" not in hlo and "all-gather-start(" not in hlo


def test_parallel_transport_g_slab_overlap_row_paneled_parity(mesh2x2, monkeypatch):
    """Force n_panels > 1 via small TILE_BYTES to verify row-paneled G-slab contraction < 1e-13."""
    from common.wfn_layout import band_sphere_spec
    from file_io import parallel_transport as pt
    import runtime.tiles as tiles

    rng = np.random.default_rng(1604)
    n_c_tile, n_n_tile, m_c, nd, nb_pad, ns, ngkmax = 2, 3, 2, 2, 24, 2, 29
    center_np = wf.cgrand(rng, n_c_tile, nb_pad, ns, ngkmax)
    neighbor_np = wf.cgrand(rng, n_n_tile, nb_pad, ns, ngkmax)
    c_idx = np.array([1, 0], dtype=np.int32)
    neigh_idx = np.array([[2, 0], [1, 2]], dtype=np.int32)
    g_idx = rng.integers(0, ngkmax, size=(m_c, nd, ngkmax), dtype=np.int32)
    g_val = rng.random((m_c, nd, ngkmax)) > 0.2
    ref = _reference_tile_overlaps(center_np, neighbor_np, c_idx, neigh_idx, g_idx, g_val)

    # row_bytes = 2 * px(2) * nb_pad(24) * 16 = 1536; TILE_BYTES = 4096 -> fit = 2 < nbx(12) -> 6 panels
    monkeypatch.setattr(tiles, "TILE_BYTES", 4096)
    pt._tile_overlap_scan_fn.cache_clear()
    try:
        scan_fn = pt._tile_overlap_scan_fn(mesh2x2)
        got = scan_fn(
            wf.put(center_np, mesh2x2, band_sphere_spec()),
            wf.put(neighbor_np, mesh2x2, band_sphere_spec()),
            wf.put(c_idx, mesh2x2, P()),
            wf.put(neigh_idx, mesh2x2, P()),
            wf.put(g_idx, mesh2x2, P()),
            wf.put(g_val, mesh2x2, P()),
        )
        got_np = wf.gather(got)
        assert wf.rel_err(got_np, ref) < 1e-13
        assert float(np.max(np.abs(got_np - ref))) < 1e-13 * max(1.0, float(np.max(np.abs(ref))))
    finally:
        pt._tile_overlap_scan_fn.cache_clear()


# ==========================================================================
# Source: tests/test_w17_batched_eigh_and_pipeline.py
# ==========================================================================
from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

ROOT__w17_batched_eigh_and_pipeline = Path(__file__).resolve().parents[2]
CXX__w17_batched_eigh_and_pipeline = shutil.which("g++")


def _make_2x2_mesh__w17_batched_eigh_and_pipeline() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_1x1_mesh() -> Mesh:
    return Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _hermitian__w17_batched_eigh_and_pipeline(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    a = rng.standard_normal((n, n))
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal((n, n))
    h = 0.5 * (a + a.conj().T)
    if np.dtype(dtype).kind == "c":
        h[np.diag_indices(n)] = h.diagonal().real
    return h.astype(dtype)


def _cyclic_eigh_oracle(local_A_col_shards: np.ndarray, *, p: int, mb: int):
    """Exact 2D block-cyclic Hermitian eigh oracle on a p x p grid.

    ``local_A_col_shards``: shape ``(p, p, nq, local, local)`` where
    ``[rx, ry, q, c_loc, r_loc] = A_local(r_loc, c_loc)`` (i.e. col-major bytes viewed row-major).
    Returns ``W (nq, n)`` and ``Q_col_shards (p, p, nq, local, local)`` where
    ``[rx, ry, q, c_loc, r_loc] = V_local(r_loc, c_loc)`` (same col-major convention as
    cuSOLVERMp and ELPA).
    """
    nq, local = local_A_col_shards.shape[2], local_A_col_shards.shape[3]
    n = p * local
    C = local // mb
    W_all = np.empty((nq, n), dtype=np.float64)
    Q_col = np.empty_like(local_A_col_shards)
    for q in range(nq):
        B = np.empty((n, n), dtype=local_A_col_shards.dtype)
        for rx in range(p):
            for ry in range(p):
                tile = local_A_col_shards[rx, ry, q].T
                for cr in range(C):
                    r0 = (cr * p + rx) * mb
                    for cc in range(C):
                        c0 = (cc * p + ry) * mb
                        B[r0:r0 + mb, c0:c0 + mb] = tile[cr * mb:(cr + 1) * mb, cc * mb:(cc + 1) * mb]
        w, v = np.linalg.eigh(B)
        W_all[q] = w
        for rx in range(p):
            for ry in range(p):
                tile_v = np.empty((local, local), dtype=B.dtype)
                for cr in range(C):
                    r0 = (cr * p + rx) * mb
                    for cc in range(C):
                        c0 = (cc * p + ry) * mb
                        tile_v[cr * mb:(cr + 1) * mb, cc * mb:(cc + 1) * mb] = v[r0:r0 + mb, c0:c0 + mb]
                Q_col[rx, ry, q] = tile_v.T
    return W_all, Q_col


# ---------------------------------------------------------------------------
# 1. C++ Static Assertions + Compiled & Executed cuSOLVERMp BatchedEighImpl
# ---------------------------------------------------------------------------


def _write_cusolvermp_stubs(stub_dir: Path) -> None:
    (stub_dir / "nvtx3").mkdir(parents=True, exist_ok=True)
    (stub_dir / "nvtx3" / "nvToolsExt.h").write_text(
        "#pragma once\ninline void nvtxRangePushA(const char*) {}\ninline void nvtxRangePop() {}\n"
    )
    (stub_dir / "cuda_runtime.h").write_text(r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16, cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
constexpr int cudaSuccess = 0;
constexpr int cudaErrorMemoryAllocation = 2;
constexpr unsigned cudaStreamNonBlocking = 1;
constexpr unsigned cudaEventDisableTiming = 2;
enum cudaDataType_t { CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_C_32F = 4, CUDA_C_64F = 5 };
using cudaDataType = cudaDataType_t;

struct MockW17Cuda {
    int sync_calls = 0;
    int event_sync_calls = 0;
    int geam_calls = 0;
    int syevd_calls = 0;
    int event_wait_calls = 0;
    int memset_calls = 0;
    std::vector<void*> seen_h_ws;
    std::vector<void*> seen_d_a;
    std::vector<int> injected_infos;
    int injected_status_q = -1;
};
extern MockW17Cuda g_w17_cuda;

inline const char* cudaGetErrorName(cudaError_t) { return "cudaSuccess"; }
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 13000; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 13000; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { std::free(s); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { ++g_w17_cuda.sync_calls; return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { std::free(e); return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { ++g_w17_cuda.event_sync_calls; return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) {
    ++g_w17_cuda.event_wait_calls;
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n ? n : 1); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
template <typename T> inline cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc(reinterpret_cast<void**>(p), n); }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMallocHost(void** p, size_t n) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, n ? n : 64) != 0) return cudaErrorMemoryAllocation;
    *p = ptr;
    return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) { *v = (a == cudaDevAttrMultiProcessorCount) ? 108 : ((a == cudaDevAttrComputeCapabilityMajor) ? 8 : 0); return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { if (p && n) std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {
    ++g_w17_cuda.memset_calls;
    if (p && n) std::memset(p, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { if (d && s && n) std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { if (d && s && n) std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
""")
    (stub_dir / "cublas_v2.h").write_text(r"""
#pragma once
#include <complex>
#include "cuda_runtime.h"
using cublasStatus_t = int;
using cublasHandle_t = void*;
constexpr int CUBLAS_STATUS_SUCCESS = 0;
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 };
enum cublasFillMode_t { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1 };
enum cublasPointerMode_t { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 };
struct cuDoubleComplex { double x, y; };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = std::malloc(8); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDestroy(cublasHandle_t h) { std::free(h); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t, cublasPointerMode_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDgeam(
    cublasHandle_t, cublasOperation_t ta, cublasOperation_t, int m, int n,
    const double* alpha, const double* A, int lda, const double* beta, const double*, int, double* C, int ldc) {
    ++g_w17_cuda.geam_calls;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            C[i + j * ldc] = (*alpha) * ((ta == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda]);
    (void)beta;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasZgeam(
    cublasHandle_t, cublasOperation_t ta, cublasOperation_t, int m, int n,
    const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex* C, int ldc) {
    ++g_w17_cuda.geam_calls;
    std::complex<double> al(alpha->x, alpha->y);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            cuDoubleComplex raw = (ta == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda];
            std::complex<double> out = al * std::complex<double>(raw.x, raw.y);
            C[i + j * ldc] = {out.real(), out.imag()};
        }
    return CUBLAS_STATUS_SUCCESS;
}
""")
    (stub_dir / "nccl.h").write_text(r"""
#pragma once
#include "cuda_runtime.h"
using ncclResult_t = int;
using ncclComm_t = void*;
constexpr int ncclSuccess = 0;
struct ncclUniqueId { char internal[128]; };
enum ncclDataType_t { ncclInt = 2, ncclUint64 = 5, ncclFloat32 = 7 };
enum ncclRedOp_t { ncclSum = 0, ncclMax = 2, ncclMin = 3 };
inline const char* ncclGetErrorString(ncclResult_t) { return "ncclSuccess"; }
inline ncclResult_t ncclGetVersion(int* v) { *v = 22902; return ncclSuccess; }
inline ncclResult_t ncclGetUniqueId(ncclUniqueId* id) { std::memset(id, 0, sizeof(*id)); return ncclSuccess; }
inline ncclResult_t ncclCommInitRank(ncclComm_t* c, int, ncclUniqueId, int) { *c = std::malloc(8); return ncclSuccess; }
inline ncclResult_t ncclCommDestroy(ncclComm_t c) { std::free(c); return ncclSuccess; }
inline ncclResult_t ncclAllReduce(const void* s, void* r, size_t n, ncclDataType_t dt, ncclRedOp_t, ncclComm_t, cudaStream_t) {
    size_t sz = dt == ncclInt ? sizeof(int) : (dt == ncclUint64 ? sizeof(uint64_t) : sizeof(float));
    if (s != r) std::memcpy(r, s, n * sz);
    return ncclSuccess;
}
""")
    (stub_dir / "cublasmp.h").write_text(r"""
#pragma once
#include "cuda_runtime.h"
#include "nccl.h"
using cublasMpStatus_t = int;
using cublasMpHandle_t = void*;
using cublasMpGrid_t = void*;
constexpr int CUBLASMP_STATUS_SUCCESS = 0;
enum cublasMpGridLayout_t { CUBLASMP_GRID_LAYOUT_COL_MAJOR = 0, CUBLASMP_GRID_LAYOUT_ROW_MAJOR = 1 };
inline cublasMpStatus_t cublasMpGetVersion(int* v) { *v = 1000; return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpCreate(cublasMpHandle_t* h, cudaStream_t) { *h = std::malloc(8); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpDestroy(cublasMpHandle_t h) { std::free(h); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpGridCreate(int, int, cublasMpGridLayout_t, ncclComm_t, cublasMpGrid_t* g) { *g = std::malloc(8); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpGridDestroy(cublasMpGrid_t g) { std::free(g); return CUBLASMP_STATUS_SUCCESS; }
""")
    (stub_dir / "cusolverDn.h").write_text(r"""
#pragma once
#include "cublas_v2.h"
using cusolverStatus_t = int;
using cusolverDnHandle_t = void*;
using cusolverDnParams_t = void*;
using syevjInfo_t = void*;
constexpr int CUSOLVER_STATUS_SUCCESS = 0;
constexpr int CUSOLVER_STATUS_NOT_INITIALIZED = 1;
constexpr int CUSOLVER_STATUS_INTERNAL_ERROR = 7;
enum cusolverEigMode_t { CUSOLVER_EIG_MODE_VECTOR = 1 };
inline cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* h) { *h = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t* p) { *p = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t p) { std::free(p); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnXsyevd_bufferSize(
    cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t,
    int64_t n, cudaDataType, const void*, int64_t, cudaDataType, const void*, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * 64; *h = 96; return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t* p) { *p = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t p) { std::free(p); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnZheevj_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, const void*, int, const double*, int* l, syevjInfo_t) { *l = 0; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDsyevj_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, const double*, int, const double*, int* l, syevjInfo_t) { *l = 0; return CUSOLVER_STATUS_SUCCESS; }
""")
    (stub_dir / "cusolverMp.h").write_text(r"""
#pragma once
#include <complex>
#include <cstdint>
#include <cstring>
#include "cublas_v2.h"
#include "cusolverDn.h"
#include "nccl.h"

using cusolverMpHandle_t = void*;
using cusolverMpGrid_t = void*;
struct MockDesc { int64_t m, n, mb, nb, lld; cudaDataType dt; };
using cusolverMpMatrixDescriptor_t = MockDesc*;
enum cusolverMpGridMapping_t { CUSOLVERMP_GRID_MAPPING_COL_MAJOR = 0, CUSOLVERMP_GRID_MAPPING_ROW_MAJOR = 1 };

inline cusolverStatus_t cusolverMpCreate(cusolverMpHandle_t* h, int, cudaStream_t) { *h = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpDestroy(cusolverMpHandle_t h) { std::free(h); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpGetVersion(cusolverMpHandle_t, int* v) { *v = 901; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpCreateDeviceGrid(cusolverMpHandle_t, cusolverMpGrid_t* g, ncclComm_t, int, int, cusolverMpGridMapping_t) { *g = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpDestroyGrid(cusolverMpGrid_t g) { std::free(g); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpCreateMatrixDesc(
    cusolverMpMatrixDescriptor_t* d, cusolverMpGrid_t, cudaDataType dt,
    int64_t m, int64_t n, int64_t mb, int64_t nb, int64_t, int64_t, int64_t lld) {
    *d = new MockDesc{m, n, mb, nb, lld, dt};
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpDestroyMatrixDesc(cusolverMpMatrixDescriptor_t d) { delete d; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpSyevd_bufferSize(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t n,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * 64;
    *h = 100;  // deliberately non-multiple of 64 to verify align64 per-q stride
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpSyevd(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t n,
    void* A, int64_t, int64_t, cusolverMpMatrixDescriptor_t descA, void* W, void* Q, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType dt, void*, size_t, void* h_ws, size_t, int* info) {
    int idx = g_w17_cuda.syevd_calls++;
    g_w17_cuda.seen_h_ws.push_back(h_ws);
    g_w17_cuda.seen_d_a.push_back(A);
    if (g_w17_cuda.injected_status_q == idx) return CUSOLVER_STATUS_INTERNAL_ERROR;
    // Copy col-major diagonal into W and overwrite A (proving caller's A stays untouched if scratch is used).
    auto* w = static_cast<double*>(W);
    if (dt == CUDA_R_64F) {
        auto* a = static_cast<double*>(A);
        auto* q = static_cast<double*>(Q);
        for (int64_t j = 0; j < n; ++j) w[j] = a[j + j * descA->lld];
        std::memcpy(q, a, size_t(descA->lld) * size_t(descA->lld) * sizeof(double));
        a[0] = -9999.0;  // clobber operand in place like real cuSOLVERMp
    } else {
        auto* a = static_cast<std::complex<double>*>(A);
        auto* q = static_cast<std::complex<double>*>(Q);
        for (int64_t j = 0; j < n; ++j) w[j] = a[j + j * descA->lld].real();
        std::memcpy(q, a, size_t(descA->lld) * size_t(descA->lld) * sizeof(std::complex<double>));
        a[0] = std::complex<double>(-9999.0, 9999.0);
    }
    if (info) {
        *info = (idx < int(g_w17_cuda.injected_infos.size())) ? g_w17_cuda.injected_infos[idx] : 0;
    }
    return CUSOLVER_STATUS_SUCCESS;
}
""")


def test_cusolvermp_batched_eigh_cpp_async_infos_and_host_ws_isolation(tmp_path: Path):
    """Compile & run cuSOLVERMp BatchedEighImpl under -Wall -Wextra -Werror + static checks."""
    # Static assertions on C++ source contracts
    eigh_src = (ROOT__w17_batched_eigh_and_pipeline / "src/ffi/cpp/cusolvermp/eigh_ffi.cc").read_text()
    ctx_src = (ROOT__w17_batched_eigh_and_pipeline / "src/ffi/cpp/cusolvermp/ctx.h").read_text()
    lu_src = (ROOT__w17_batched_eigh_and_pipeline / "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc").read_text()
    info_src = (ROOT__w17_batched_eigh_and_pipeline / "src/ffi/cpp/cusolvermp/info.h").read_text()

    assert "CusolverMpBatchedEighFfi" in eigh_src
    assert "template <typename T>\ninline ::xla::ffi::Error transpose_tile(" in ctx_src
    assert "static ffi::Error transpose_tile(" not in lu_src
    assert "using lorrax_ffi::cusolvermp::transpose_tile;" in lu_src
    assert "read_info(" in info_src and "read_infos_agreed(" in info_src and "reset_infos(" in info_src
    # BatchedEighImpl must have ZERO cudaStreamSynchronize calls!
    batched_block = eigh_src.split("BatchedEighImpl(")[1].split("BatchedEighDispatch(")[0]
    assert "cudaStreamSynchronize" not in batched_block
    assert "read_info(" not in batched_block

    if CXX__w17_batched_eigh_and_pipeline is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "cuda_stubs"
    _write_cusolvermp_stubs(stubs)

    harness = tmp_path / "test_batched_eigh.cc"
    harness.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

#include "cuda_runtime.h"
#include "cusolverMp.h"
MockW17Cuda g_w17_cuda;

#include "src/ffi/cpp/cusolvermp/eigh_ffi.cc"

namespace lorrax_ffi::cusolvermp {
int64_t create_context(int rank, int world_size, uintptr_t nccl_unique_id_addr,
                       int nccl_unique_id_nbytes, int p, int q, bool grid_layout_col_major);
void destroy_context(int64_t ctx_handle);
cudaError_t transpose_inplace_square_f64(int64_t n, double* data, cudaStream_t) {
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j)
            std::swap(data[i * n + j], data[j * n + i]);
    return cudaSuccess;
}
cudaError_t transpose_inplace_square_c128(int64_t n, std::complex<double>* data, cudaStream_t) {
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j)
            std::swap(data[i * n + j], data[j * n + i]);
    return cudaSuccess;
}
}

int main() {
    using namespace lorrax_ffi::cusolvermp;
    ncclUniqueId uid{};
    int64_t h = create_context(0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, false);
    auto* ctx = reinterpret_cast<LorraxCusolverMpCtx*>(h);

    ::xla::ffi::DiagnosticEngine diag;
    auto scratch = *::xla::ffi::CtxDecoding<::xla::ffi::ScratchAllocator>::Decode(nullptr, nullptr, diag);

    constexpr int64_t nq = 4, n = 4;
    // 1) F64 test with mixed info = {0, +3, -5, 0} -> ZERO cudaStreamSynchronize!
    std::vector<double> A_f64(nq * n * n, 0.0), Q_f64(nq * n * n, 0.0), W_f64(nq * n, 0.0);
    std::vector<int> infos(nq, 99);
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                A_f64[q * n * n + i * n + j] = (i == j) ? double(10 * q + i + 1) : 0.1 * double(i + 2 * j);
    const auto A_f64_orig = A_f64;

    g_w17_cuda = MockW17Cuda{};
    g_w17_cuda.injected_infos = {0, 3, -5, 0};
    auto err = BatchedEighImpl<double>(nq, n, n, n, true, ctx->stream, scratch, ctx,
                                       A_f64.data(), W_f64.data(), Q_f64.data(), infos.data());
    assert(err.success());
    assert(g_w17_cuda.sync_calls == 0);          // ZERO cudaStreamSynchronize!
    assert(g_w17_cuda.event_wait_calls == 2);    // ONE in-wait before loop, ONE out-wait after loop
    assert(g_w17_cuda.geam_calls == nq);         // 1 transpose_tile per q
    assert(g_w17_cuda.syevd_calls == nq);
    assert(A_f64 == A_f64_orig);                 // Input A stays 100% read-only!
    assert(infos[0] == 0 && infos[1] == 3 && infos[2] == -5 && infos[3] == 0);
    // Verify ONE reusable d_A_col scratch tile across all q!
    for (int64_t q = 1; q < nq; ++q) assert(g_w17_cuda.seen_d_a[q] == g_w17_cuda.seen_d_a[0]);
    // Verify per-q distinct 64B-aligned host workspace strides (align64(100) == 128)!
    assert(ctx->h_workspace_bytes >= size_t(nq) * 128);
    const uintptr_t h_base = reinterpret_cast<uintptr_t>(ctx->h_workspace);
    std::set<uintptr_t> h_ptrs;
    for (int64_t q = 0; q < nq; ++q) {
        uintptr_t p = reinterpret_cast<uintptr_t>(g_w17_cuda.seen_h_ws[q]);
        assert((p - h_base) % 64 == 0);
        assert(p == h_base + size_t(q) * 128);
        h_ptrs.insert(p);
    }
    assert(h_ptrs.size() == size_t(nq));
    // Verify Q_f64 received transposed (col-major) A_f64 per q and W_f64 got diagonal!
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t i = 0; i < n; ++i) {
            assert(std::abs(W_f64[q * n + i] - double(10 * q + i + 1)) < 1e-14);
            for (int64_t j = 0; j < n; ++j) {
                // Q_f64 stores col-major A_q: Q_f64[q, j, i] == A_q[i, j]
                assert(std::abs(Q_f64[q * n * n + j * n + i] - A_f64_orig[q * n * n + i * n + j]) < 1e-14);
            }
        }
    }

    // 2) C128 test: zero sync + read-only A + distinct h_ws_q
    std::vector<std::complex<double>> A_c(nq * n * n), Q_c(nq * n * n);
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                A_c[q * n * n + i * n + j] = std::complex<double>(double(q + i + 1), double(j - i));
    const auto A_c_orig = A_c;
    g_w17_cuda = MockW17Cuda{};
    err = BatchedEighImpl<std::complex<double>>(nq, n, n, n, true, ctx->stream, scratch, ctx,
                                                A_c.data(), W_f64.data(), Q_c.data(), infos.data());
    assert(err.success());
    assert(g_w17_cuda.sync_calls == 0);          // ZERO cudaStreamSynchronize!
    assert(g_w17_cuda.event_sync_calls == 1);    // 1 h_workspace reuse guard from F64 call
    assert(A_c == A_c_orig);

    // 3) nq == 0 is a clean no-op
    g_w17_cuda = MockW17Cuda{};
    err = BatchedEighImpl<double>(0, n, n, n, true, ctx->stream, scratch, ctx,
                                  A_f64.data(), W_f64.data(), Q_f64.data(), infos.data());
    assert(err.success() && g_w17_cuda.sync_calls == 0 && g_w17_cuda.syevd_calls == 0);

    destroy_context(h);
    std::printf("CUSOLVERMP_BATCHED_EIGH_CPP_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_batched_eigh"
    subprocess.run(
        [
            CXX__w17_batched_eigh_and_pipeline, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-isystem{jax_inc}", f"-isystem{stubs}",
            f"-I{ROOT__w17_batched_eigh_and_pipeline}", f"-I{ROOT__w17_batched_eigh_and_pipeline / 'src/ffi/cpp'}", f"-I{ROOT__w17_batched_eigh_and_pipeline / 'src/ffi/cpp/common'}",
            str(ROOT__w17_batched_eigh_and_pipeline / "src/ffi/cpp/common/ctx_registry.cc"),
            str(ROOT__w17_batched_eigh_and_pipeline / "src/ffi/cpp/cusolvermp/context.cc"),
            str(harness),
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "CUSOLVERMP_BATCHED_EIGH_CPP_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. Compiled & Executed ELPA Batched eigh (Amortization + Multi-Rank Deadlock Guard)
# ---------------------------------------------------------------------------


def _write_elpa_rocm_stubs(stub_dir: Path) -> None:
    (stub_dir / "hip").mkdir(parents=True, exist_ok=True)
    (stub_dir / "elpa").mkdir(parents=True, exist_ok=True)
    (stub_dir / "rocblas").mkdir(parents=True, exist_ok=True)

    (stub_dir / "mpi.h").write_text(r"""
#pragma once
#include <cstdint>
using MPI_Comm = int;
using MPI_Datatype = int;
using MPI_Op = int;
constexpr MPI_Comm MPI_COMM_NULL = 0;
constexpr MPI_Comm MPI_COMM_WORLD = 1;
constexpr MPI_Datatype MPI_INT = 1;
constexpr MPI_Op MPI_LOR = 1;
constexpr int MPI_SUCCESS = 0;
#define MPI_IN_PLACE reinterpret_cast<void*>(1)

struct MockElpaState {
    int stream_syncs = 0;
    int device_syncs = 0;
    int alloc_hook_sets = 0;
    int rb_attach_calls = 0;
    int rb_detach_calls = 0;
    int elpa_calls = 0;
    int mpi_allreduce_calls = 0;
    int fail_local_at_q = -1;
    int fail_remote_at_q = -1;
    int memcpy_calls = 0;
    size_t last_memcpy_bytes = 0;
};
extern MockElpaState g_elpa;

inline int MPI_Comm_split(MPI_Comm c, int, int, MPI_Comm* out) { *out = c; return MPI_SUCCESS; }
inline int MPI_Comm_c2f(MPI_Comm c) { return c; }
inline int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype, MPI_Op, MPI_Comm) {
    ++g_elpa.mpi_allreduce_calls;
    int* out = static_cast<int*>(recvbuf);
    const int* in = (sendbuf == MPI_IN_PLACE) ? out : static_cast<const int*>(sendbuf);
    for (int i = 0; i < count; ++i) {
        int remote = (g_elpa.fail_remote_at_q >= 0 && g_elpa.fail_remote_at_q == g_elpa.elpa_calls - 1) ? 1 : 0;
        out[i] = (in[i] || remote) ? 1 : 0;
    }
    return MPI_SUCCESS;
}
""")
    (stub_dir / "hip" / "hip_runtime_api.h").write_text(r"""
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include "mpi.h"
using hipError_t = int;
using hipStream_t = void*;
using hipEvent_t = void*;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
constexpr int hipSuccess = 0;
constexpr int hipErrorOutOfMemory = 2;
constexpr unsigned hipStreamNonBlocking = 1;
constexpr unsigned hipEventDisableTiming = 2;
constexpr unsigned hipHostMallocDefault = 0;
enum hipDeviceAttribute_t { hipDeviceAttributeMultiprocessorCount = 63 };
struct hipDeviceProp_t { char gcnArchName[64]; };
inline const char* hipGetErrorName(hipError_t) { return "hipSuccess"; }
inline const char* hipGetErrorString(hipError_t) { return "ok"; }
inline hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t, int) { *v = 110; return hipSuccess; }
inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { *s = nullptr; return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { ++g_elpa.stream_syncs; return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { ++g_elpa.device_syncs; return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { *e = nullptr; return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind, hipStream_t) {
    ++g_elpa.memcpy_calls;
    g_elpa.last_memcpy_bytes = n;
    if (d && s && n) std::memcpy(d, s, n);
    return hipSuccess;
}
inline hipError_t hipMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; }
inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t) { if (p && n) std::memset(p, v, n); return hipSuccess; }
inline hipError_t hipMalloc(void** p, size_t n) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipFree(void* p) { std::free(p); return hipSuccess; }
inline hipError_t hipMemcpy(void* d, const void* s, size_t n, hipMemcpyKind) { if (d && s && n) std::memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipPeekAtLastError() { return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { std::strcpy(p->gcnArchName, "gfx90a"); return hipSuccess; }
inline hipError_t hipHostMalloc(void** p, size_t n, unsigned) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipHostFree(void* p) { std::free(p); return hipSuccess; }
""")
    (stub_dir / "rocblas" / "rocblas.h").write_text(r"""
#pragma once
#include <cstddef>
#include "mpi.h"
using rocblas_handle = void*;
using rocblas_status = int;
constexpr rocblas_status rocblas_status_success = 0;
constexpr rocblas_status rocblas_status_memory_error = 5;
""")
    (stub_dir / "mock_rocblas.cc").write_text(r"""
#include <cstddef>
#include <cstdint>
extern "C" {
int g_mock_rb_attach = 0;
int g_mock_rb_detach = 0;
int rocblas_create_handle(void** h) { *h = reinterpret_cast<void*>(0x1); return 0; }
int rocblas_destroy_handle(void*) { return 0; }
int rocblas_set_stream(void*, void*) { return 0; }
int rocblas_set_workspace(void*, void* p, std::size_t sz) {
    if (p && sz) ++g_mock_rb_attach;
    else ++g_mock_rb_detach;
    return 0;
}
int rocblas_get_device_memory_size(void*, std::size_t* sz) { *sz = 0; return 0; }
int rocblas_set_atomics_mode(void*, int) { return 0; }
int rocblas_dgemm_strided_batched(void*, int, int, int32_t, int32_t, int32_t, const double*,
    const double*, int32_t, int64_t, const double*, int32_t, int64_t, const double*, double*, int32_t, int64_t, int32_t) { return 0; }
int rocblas_zgemm_strided_batched(void*, int, int, int32_t, int32_t, int32_t, const void*,
    const void*, int32_t, int64_t, const void*, int32_t, int64_t, const void*, void*, int32_t, int64_t, int32_t) { return 0; }
int rocblas_dscal(void*, int32_t, const double*, double*, int32_t) { return 0; }
int rocblas_zscal(void*, int32_t, const void*, void*, int32_t) { return 0; }
}
""")
    (stub_dir / "elpa" / "elpa.h").write_text(r"""
#pragma once
#include <complex>
#include <cstring>
#include "mpi.h"
struct ElpaMockObj { int na = 0; int solver = 1; };
using elpa_t = ElpaMockObj*;
constexpr int ELPA_OK = 0;
constexpr int ELPA_ERROR = -1;
constexpr int ELPA_API_VERSION = 20260201;
constexpr int ELPA_SOLVER_1STAGE = 1;
inline int elpa_init(int) { return ELPA_OK; }
inline const char* elpa_strerr(int e) { return e == ELPA_OK ? "OK" : "ERR"; }
inline elpa_t elpa_allocate(int* err) { *err = ELPA_OK; return new ElpaMockObj{}; }
inline void elpa_deallocate(elpa_t h, int* err) { delete h; *err = ELPA_OK; }
inline void elpa_set(elpa_t h, const char* k, int v, int* err) {
    if (std::strcmp(k, "na") == 0) h->na = v;
    if (std::strcmp(k, "solver") == 0) h->solver = v;
    *err = ELPA_OK;
}
inline void elpa_get(elpa_t h, const char* k, int* v, int* err) {
    *v = (std::strcmp(k, "solver") == 0) ? h->solver : h->na;
    *err = ELPA_OK;
}
inline int elpa_setup(elpa_t) { return ELPA_OK; }
inline int elpa_setup_gpu(elpa_t) { return ELPA_OK; }
inline void elpa_eigenvectors_double(elpa_t h, double* a, double* w, double* q, int* err) {
    int idx = g_elpa.elpa_calls++;
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na];
    std::memcpy(q, a, size_t(h->na) * size_t(h->na) * sizeof(double));
    *err = (idx == g_elpa.fail_local_at_q) ? ELPA_ERROR : ELPA_OK;
}
inline void elpa_eigenvalues_double(elpa_t h, double* a, double* w, int* err) {
    int idx = g_elpa.elpa_calls++;
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na];
    *err = (idx == g_elpa.fail_local_at_q) ? ELPA_ERROR : ELPA_OK;
}
inline void elpa_eigenvectors_double_complex(elpa_t h, std::complex<double>* a, double* w, std::complex<double>* q, int* err) {
    int idx = g_elpa.elpa_calls++;
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na].real();
    std::memcpy(q, a, size_t(h->na) * size_t(h->na) * sizeof(std::complex<double>));
    *err = (idx == g_elpa.fail_local_at_q) ? ELPA_ERROR : ELPA_OK;
}
inline void elpa_eigenvalues_double_complex(elpa_t h, std::complex<double>* a, double* w, int* err) {
    int idx = g_elpa.elpa_calls++;
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na].real();
    *err = (idx == g_elpa.fail_local_at_q) ? ELPA_ERROR : ELPA_OK;
}
""")


def test_elpa_batched_eigh_cpp_amortization_and_multirank_deadlock_guard(tmp_path: Path):
    """Compile & run ELPA EighImpl(nq) under -Wall -Wextra -Werror + verify multi-rank MPI_Allreduce break."""
    src = (ROOT__w17_batched_eigh_and_pipeline / "src/ffi/cpp/elpa/eigh_ffi.cc").read_text()
    assert "ElpaBatchedEighFfi" in src
    assert "agree_any_error(" in src
    assert "MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_LOR, comm);" in src

    if CXX__w17_batched_eigh_and_pipeline is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "rocm_stubs"
    _write_elpa_rocm_stubs(stubs)

    harness = tmp_path / "test_elpa_batched.cc"
    mock_rb_so = tmp_path / "librocblas.so.5"
    subprocess.run(
        [CXX__w17_batched_eigh_and_pipeline, "-std=c++17", "-shared", "-fPIC",
         "-Wl,-soname,librocblas.so.5", str(stubs / "mock_rocblas.cc"), "-o", str(mock_rb_so)],
        check=True,
    )
    harness.write_text(r"""
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <dlfcn.h>
#include <vector>
#include "mpi.h"

MockElpaState g_elpa;

// Stub patched-ELPA hooks expected by eigh_ffi.cc
static void* g_fake_rb[2] = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000)};
static int g_fake_kinds[2] = {0, 1};
extern "C" {
typedef int (*lorrax_elpa_alloc_fn)(void**, std::size_t, void*);
typedef int (*lorrax_elpa_free_fn)(void*, void*);
void lorrax_elpa_set_device_allocator(lorrax_elpa_alloc_fn fn, lorrax_elpa_free_fn, void*) {
    if (fn != nullptr) ++g_elpa.alloc_hook_sets;
}
void lorrax_elpa_gpu_status(long* f, long* d, int* last) { *f = 0; *d = 0; *last = 0; }
int lorrax_elpa_rocblas_handles(void** hs, int* ks, int cap) {
    int n = cap < 2 ? cap : 2;
    for (int i = 0; i < n; ++i) { hs[i] = g_fake_rb[i]; ks[i] = g_fake_kinds[i]; }
    return n;
}
}

#include "src/ffi/cpp/elpa/eigh_ffi.cc"

int main(int argc, char** argv) {
    assert(argc >= 2);
    void* rb_h = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    assert(rb_h != nullptr);
    int* p_attach = reinterpret_cast<int*>(dlsym(rb_h, "g_mock_rb_attach"));
    int* p_detach = reinterpret_cast<int*>(dlsym(rb_h, "g_mock_rb_detach"));
    assert(p_attach && p_detach);

    using namespace lorrax_ffi::elpa_ffi;
    lorrax_ffi::mesh::MeshCtx ctx{};
    ctx.comm = MPI_COMM_WORLD;
    ctx.rank = 0; ctx.world_size = 1; ctx.p = 1; ctx.q = 1;

    constexpr int64_t nq = 4, n = 4, nb = 2;
    std::vector<char> ws(4 << 20);
    WsAttrs wa{2 << 20, 64 << 10, 64 << 10, 64 << 10};

    // 1) Batched F64 aliased: amortized ONCE per batch (not nq times)!
    std::vector<double> A(nq * n * n, 0.0), W(nq * n, 0.0), Q(nq * n * n, 0.0);
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = 0; i < n; ++i)
            A[q * n * n + i + i * n] = double(10 * q + i + 1);

    // First call creates the cached ELPA handle (+1 agree_any_error before handle commit).
    g_elpa = MockElpaState{};
    *p_attach = 0; *p_detach = 0;
    auto e1 = EighImpl<double>(nq, n, nb, true, nullptr, &ctx,
                               A.data(), A.size(), A.data(), A.size(),
                               W.data(), W.size(), Q.data(), Q.size(),
                               ws.data(), ws.size(), wa);
    assert(e1.success());
    assert(g_elpa.elpa_calls == nq);
    assert(g_elpa.stream_syncs == 1);           // ONCE outside loop!
    assert(g_elpa.device_syncs == 1);           // ONCE after loop!
    assert(g_elpa.alloc_hook_sets == 1);        // ONE PoolScope for the batch!
    assert(*p_attach == 2);                     // 2 handles attached ONCE, not 2*nq!
    assert(g_elpa.mpi_allreduce_calls == nq + 6);  // cold: 1 pre + 1 init + 3 handle gates + 1 setup + (nq-1) mid-batch + 1 post
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = 0; i < n; ++i)
            assert(std::abs(W[q * n + i] - double(10 * q + i + 1)) < 1e-14);

    // 2) Unaliased copy copies nq * abytes ONCE! (warm handle reuse -> nq + 1 allreduces: setup + (nq-1) + post)
    std::vector<double> A_io(nq * n * n, 0.0);
    g_elpa = MockElpaState{};
    *p_attach = 0; *p_detach = 0;
    auto e2 = EighImpl<double>(nq, n, nb, true, nullptr, &ctx,
                               A.data(), A.size(), A_io.data(), A_io.size(),
                               W.data(), W.size(), Q.data(), Q.size(),
                               ws.data(), ws.size(), wa);
    assert(e2.success());
    assert(g_elpa.memcpy_calls == 1);
    assert(g_elpa.last_memcpy_bytes == size_t(nq * n * n) * sizeof(double));
    assert(*p_attach == 2 && *p_detach == 2);
    assert(g_elpa.mpi_allreduce_calls == nq + 1);

    // 3) Multi-rank deadlock guard: peer rank fails at q=1 -> local rank breaks cleanly after q=1!
    g_elpa = MockElpaState{};
    *p_attach = 0; *p_detach = 0;
    g_elpa.fail_remote_at_q = 1;
    auto e3 = EighImpl<double>(nq, n, nb, true, nullptr, &ctx,
                               A.data(), A.size(), A.data(), A.size(),
                               W.data(), W.size(), Q.data(), Q.size(),
                               ws.data(), ws.size(), wa);
    assert(e3.failure());
    assert(g_elpa.elpa_calls == 2);             // executed q=0, q=1 then broke before q=2,3!
    assert(g_elpa.mpi_allreduce_calls == 4);    // 1 batched setup + q=0 (ok) + q=1 (remote fail -> break) + 1 post-solve
    assert(*p_detach == 2);                     // rocBLAS handles cleanly detached!

    // 4) Single-matrix nq=1 agrees batched setup + post-solve across ranks (2 allreduces, zero redundant mid-batch).
    g_elpa = MockElpaState{};
    auto e4 = EighImpl<double>(1, n, nb, true, nullptr, &ctx,
                               A.data(), size_t(n * n), A.data(), size_t(n * n),
                               W.data(), size_t(n), Q.data(), size_t(n * n),
                               ws.data(), ws.size(), wa);
    assert(e4.success() && g_elpa.elpa_calls == 1 && g_elpa.mpi_allreduce_calls == 2);

    std::printf("ELPA_BATCHED_EIGH_CPP_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_elpa_batched"
    subprocess.run(
        [
            CXX__w17_batched_eigh_and_pipeline, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DLORRAX_FFI_ROCM=1",
            f"-isystem{jax_inc}", f"-isystem{stubs}",
            f"-I{ROOT__w17_batched_eigh_and_pipeline}", f"-I{ROOT__w17_batched_eigh_and_pipeline / 'src/ffi/cpp'}", f"-I{ROOT__w17_batched_eigh_and_pipeline / 'src/ffi/cpp/common'}",
            str(ROOT__w17_batched_eigh_and_pipeline / "src/ffi/cpp/common/ctx_registry.cc"),
            str(harness),
            "-ldl",
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe), str(mock_rb_so)], check=True, capture_output=True, text=True)
    assert "ELPA_BATCHED_EIGH_CPP_OK" in res.stdout


# ---------------------------------------------------------------------------
# 3. Loader Registrations, ABI-15 Safety, and plan.py Wiring
# ---------------------------------------------------------------------------


def test_loader_registrations_and_plan_wiring():
    import importlib
    from distrib_la import loader, _cusolvermp, _elpa
    from ffi.common import ffi_loader
    pm = importlib.import_module("distrib_la.plan")

    # Both loaders register the two new optional targets while preserving ABI 15.
    assert loader.LORRAX_FFI_ABI_VERSION == ffi_loader.LORRAX_FFI_ABI_VERSION == 15
    assert loader._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_eigh"] == "CusolverMpBatchedEighFfi"
    assert ffi_loader._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_eigh"] == "CusolverMpBatchedEighFfi"
    assert loader._ROCM_TARGET_SYMBOLS["lorrax_elpa_batched_eigh"] == "ElpaBatchedEighFfi"
    assert ffi_loader._ROCM_TARGET_SYMBOLS["lorrax_elpa_batched_eigh"] == "ElpaBatchedEighFfi"
    assert "build_elpa_hip.sh" in loader.target_build_hint("ROCM", "lorrax_elpa_batched_eigh")

    assert "batched_distributed_eigh" in _cusolvermp.__all__
    assert "batched_distributed_eigh" in _elpa.__all__

    # plan.py _IMPL wiring and ROUTE_BACKEND_BATCHED
    assert pm._IMPL[("eigh", "cusolvermp")]["many"] == "batched_distributed_eigh"
    assert pm._IMPL[("eigh", "elpa")]["many"] == "batched_distributed_eigh"

    mesh = _make_1x1_mesh()
    base = pm.plan("eigh", mesh, backend="off", batched_route="auto")
    mp_plan = replace(base, requested="distributed", backend="cusolvermp")
    elpa_plan = replace(base, requested="distributed", backend="elpa")
    assert mp_plan.batched_route == pm.ROUTE_BACKEND_BATCHED
    assert elpa_plan.batched_route == pm.ROUTE_BACKEND_BATCHED

    # CRITICAL: _entry("one") and _entry("many") for cusolvermp both pass _columns=True!
    for key in ("one", "many"):
        seen_cols = []
        # Inspect inner partial created by Plan._entry by patching _checked_eigh temporarily.
        orig = pm.Plan._checked_eigh
        def _spy(self, call, post):
            seen_cols.append((call.keywords.get("_columns"), post("cusolvermp", "W", "Q")))
            return orig(self, call, post)
        try:
            pm.Plan._checked_eigh = _spy
            mp_plan._entry(key)
        finally:
            pm.Plan._checked_eigh = orig
        assert seen_cols == [(True, ("W", "Q"))], f"key={key} failed _columns=True wiring: {seen_cols}"


# ---------------------------------------------------------------------------
# 4. _cusolvermp.py Batched Wrapper, Single Reuse, Fallback, & Async infos
# ---------------------------------------------------------------------------


def test_cusolvermp_batched_eigh_2x2_parity_columns_fallback_and_async_infos(monkeypatch):
    from distrib_la import _cusolvermp as mp, loader
    from distrib_la._result_check import eigh_errors

    mesh = _make_2x2_mesh__w17_batched_eigh_and_pipeline()
    px = py = 2
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 77)

    called_targets: list[str] = []
    # Inject per-(rank_x, rank_y, q) info values: tests both positive (>0) and negative (<0) on a single rank.
    inject_info: dict[tuple[int, int, int], int] = {}

    def fake_ffi_call(target, outputs, **_kw):
        called_targets.append(target)

        if target == mp._BATCHED_EIGH_TARGET:
            def _invoke_batched(local_A, *, nq, n, mb, nb, ctx_key, compute_evecs):
                del nb, ctx_key, compute_evecs
                # Handler transposes row-major local_A into col-major internally.
                local_A_col = jnp.transpose(local_A, (0, 2, 1))
                all_xy = jax.lax.all_gather(jax.lax.all_gather(local_A_col, "x", axis=0), "y", axis=1)

                def _host_oracle(shards_np):
                    w, q_col = _cyclic_eigh_oracle(np.asarray(shards_np), p=px, mb=int(mb))
                    infos_grid = np.zeros((px, py, int(nq)), dtype=np.int32)
                    for (rx, ry, q_idx), val in inject_info.items():
                        infos_grid[rx, ry, q_idx] = val
                    return w, q_col, infos_grid

                W_all, Q_all, I_all = jax.pure_callback(
                    _host_oracle,
                    (
                        jax.ShapeDtypeStruct((nq, n), jnp.float64),
                        jax.ShapeDtypeStruct((px, py, nq, n // py, n // px), local_A.dtype),
                        jax.ShapeDtypeStruct((px, py, nq), jnp.int32),
                    ),
                    all_xy,
                )
                rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
                return W_all, Q_all[rx, ry], I_all[rx, ry]

            return _invoke_batched

        assert target == mp._EIGH_TARGET

        def _invoke_single(local_A_T, *, n, mb, nb, ctx_key, compute_evecs):
            del nb, ctx_key, compute_evecs
            all_xy = jax.lax.all_gather(jax.lax.all_gather(local_A_T[None], "x", axis=0), "y", axis=1)

            def _host_oracle(shards_np):
                w, q_col = _cyclic_eigh_oracle(np.asarray(shards_np), p=px, mb=int(mb))
                return w[0], q_col[:, :, 0]

            W_all, Q_all = jax.pure_callback(
                _host_oracle,
                (
                    jax.ShapeDtypeStruct((n,), jnp.float64),
                    jax.ShapeDtypeStruct((px, py, n // py, n // px), local_A_T.dtype),
                ),
                all_xy,
            )
            rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            return W_all, Q_all[rx, ry], local_A_T

        return _invoke_single

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(mp._JIT_CACHE)
    rng = np.random.default_rng(1703)
    try:
        mp._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda t, _p: t == mp._BATCHED_EIGH_TARGET)

        # 1) Batched F64 & C128, _columns=True and _columns=False, unpadded relabeled (C=3, C=4)
        for n, blk in ((24, 4), (32, 4)):
            for dtype in (np.float64, np.complex128):
                nq = 3
                A_np = np.stack([_hermitian__w17_batched_eigh_and_pipeline(rng, n, dtype) for _ in range(nq)])
                A_sh = jax.device_put(A_np, NamedSharding(mesh, P(None, "x", "y")))
                for cols in (True, False):
                    W, Q = mp.batched_distributed_eigh(A_sh, mesh=mesh, block=blk, _columns=cols)
                    W_np, Q_np = np.asarray(W), np.asarray(Q)
                    for q in range(nq):
                        V = Q_np[q] if cols else Q_np[q].conj().T
                        scale = np.linalg.norm(A_np[q])
                        assert np.max(np.abs(W_np[q] - np.linalg.eigvalsh(A_np[q]))) < 1e-12 * scale
                        assert np.linalg.norm(A_np[q] @ V - V * W_np[q][None, :]) < 1e-12 * scale
                        assert np.linalg.norm(V.conj().T @ V - np.eye(n)) < 1e-12

        # 2) Sentinel-padded batched solve (side > n) for both _columns=True and _columns=False
        n_pad, side_pad = 12, 16
        A_p = np.stack([_hermitian__w17_batched_eigh_and_pipeline(rng, n_pad, np.complex128) - 0.5 * np.eye(n_pad) for _ in range(2)])
        A_p_sh = jax.device_put(A_p, NamedSharding(mesh, P(None, "x", "y")))
        for cols in (True, False):
            Wp, Qp = mp.batched_distributed_eigh(A_p_sh, mesh=mesh, side=side_pad, block=4, _columns=cols)
            Wp_np, Qp_np = np.asarray(Wp), np.asarray(Qp)
            assert Wp_np.shape == (2, n_pad) and Qp_np.shape == (2, n_pad, n_pad)
            for q in range(2):
                V = Qp_np[q] if cols else Qp_np[q].conj().T
                scale = np.linalg.norm(A_p[q])
                assert np.max(np.abs(Wp_np[q] - np.linalg.eigvalsh(A_p[q]))) < 1e-12 * scale
                assert np.linalg.norm(A_p[q] @ V - V * Wp_np[q][None, :]) < 1e-12 * scale

        # 3) Single-matrix distributed_eigh delegates to batched_distributed_eigh when available
        called_targets.clear()
        mp._JIT_CACHE.clear()
        A_one = _hermitian__w17_batched_eigh_and_pipeline(rng, 16, np.complex128)
        A_one_sh = jax.device_put(A_one, NamedSharding(mesh, P("x", "y")))
        W1, Q1 = mp.distributed_eigh(A_one_sh, mesh=mesh, block=4, _columns=True)
        assert called_targets == [mp._BATCHED_EIGH_TARGET]
        assert np.linalg.norm(A_one @ np.asarray(Q1) - np.asarray(Q1) * np.asarray(W1)[None, :]) < 1e-12 * np.linalg.norm(A_one)

        # 4) Async device infos: single-rank info > 0 AND info < 0 poison W with NaN across ALL ranks
        #    and trip eigh_errors to (inf, inf)!
        mp._JIT_CACHE.clear()
        A_err = np.stack([_hermitian__w17_batched_eigh_and_pipeline(rng, 16, np.complex128) for _ in range(3)])
        A_err_sh = jax.device_put(A_err, NamedSharding(mesh, P(None, "x", "y")))
        inject_info.clear()
        inject_info[(1, 0, 1)] = 4    # positive non-convergence on rank (1,0) slice 1
        inject_info[(0, 1, 2)] = -7   # negative invalid-arg on rank (0,1) slice 2
        W_bad, Q_bad = mp.batched_distributed_eigh(A_err_sh, mesh=mesh, block=4, _columns=True)
        W_bad_np = np.asarray(W_bad)
        assert np.all(np.isfinite(W_bad_np[0]))
        assert np.all(np.isnan(W_bad_np[1]))
        assert np.all(np.isnan(W_bad_np[2]))
        res_err, orth_err = eigh_errors(A_err_sh, W_bad, Q_bad, mesh=mesh)
        assert np.isinf(float(res_err)) and np.isinf(float(orth_err))
        inject_info.clear()

        # 5) Fallback to lax.scan over distributed_eigh when batched target is absent
        called_targets.clear()
        mp._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda _t, _p: False)
        W_fb, Q_fb = mp.batched_distributed_eigh(A_err_sh, mesh=mesh, block=4, _columns=True)
        assert called_targets == [mp._EIGH_TARGET]
        for q in range(3):
            V = np.asarray(Q_fb)[q]
            assert np.linalg.norm(A_err[q] @ V - V * np.asarray(W_fb)[q][None, :]) < 1e-12 * np.linalg.norm(A_err[q])
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved_jit)


# ---------------------------------------------------------------------------
# 5. _elpa.py Rank-Agnostic Tail Swap, Batched Wrapper, Padding, & Fallback
# ---------------------------------------------------------------------------


def test_elpa_batched_eigh_2x2_tail_swap_padding_o1_ws_and_fallback(monkeypatch):
    from distrib_la import _elpa as elpa, _mesh_ctx, loader

    mesh = _make_2x2_mesh__w17_batched_eigh_and_pipeline()
    px = py = 2
    monkeypatch.setattr(_mesh_ctx, "validate_mesh", lambda m, require_square=False: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(_mesh_ctx, "ensure_registered", lambda _m, _t=None: None)
    monkeypatch.setattr(_mesh_ctx, "context_key", lambda _m: 88)

    # 1) Rank-agnostic _last_row_coupled & _swap on 2D and 3D with heterogeneous decoupled tails
    rng = np.random.default_rng(1704)
    n = 12
    A3 = np.zeros((3, n, n), dtype=np.complex128)
    # q=0: coupled up to row 7, decoupled diagonal tail [8..11]
    A3[0, :8, :8] = _hermitian__w17_batched_eigh_and_pipeline(rng, 8, np.complex128)
    A3[0, 8:, 8:] = np.diag([-10.0, -11.0, -12.0, -13.0])
    # q=1: fully coupled (no swap needed; j = n - 1)
    A3[1] = _hermitian__w17_batched_eigh_and_pipeline(rng, n, np.complex128)
    # q=2: purely diagonal (all rows decoupled; j = n - 1)
    A3[2] = np.diag(np.linspace(-2.0, 5.0, n))

    seen_last_coupled = []
    def _mock_solve_3d(a):
        # Verify q=0 moved a coupled row into the last row!
        a_np = np.asarray(a)
        seen_last_coupled.append(bool(np.any(a_np[0, -1, :-1] != 0)))
        return jnp.linalg.eigh(a)

    A3_sh = jax.device_put(A3, NamedSharding(mesh, P(None, "x", "y")))
    W_s, Q_s = elpa._last_row_coupled(_mock_solve_3d, mesh=mesh)(A3_sh)
    assert seen_last_coupled == [True]
    for q in range(3):
        V = np.asarray(Q_s)[q]
        W = np.asarray(W_s)[q]
        assert np.linalg.norm(A3[q] @ V - V * W[None, :]) < 1e-12 * max(1.0, np.linalg.norm(A3[q]))
        assert np.linalg.norm(V.conj().T @ V - np.eye(n)) < 1e-12

    # 2D still works identically
    W_2d, Q_2d = elpa._last_row_coupled(jnp.linalg.eigh, mesh=mesh)(
        jax.device_put(A3[0], NamedSharding(mesh, P("x", "y")))
    )
    assert np.linalg.norm(A3[0] @ np.asarray(Q_2d) - np.asarray(Q_2d) * np.asarray(W_2d)[None, :]) < 1e-12 * np.linalg.norm(A3[0])

    # 2) Full 2x2 batched_distributed_eigh with cyclic oracle + O(1) WS_out check + padding + fallback
    seen_calls: list[tuple[str, tuple]] = []

    def fake_ffi_call(target, outputs, **_kw):
        ws_shape = outputs[2].shape
        seen_calls.append((target, ws_shape))
        if target == elpa._BATCHED_EIGH_FFI_TARGET:
            def _invoke_batched(local_A_T, *, nq, n, nb, ctx_key, compute_evecs,
                                pool_bytes, rb_back_bytes, rb_stedc_bytes, rb_other_bytes):
                del ctx_key, compute_evecs, pool_bytes, rb_back_bytes, rb_stedc_bytes, rb_other_bytes
                all_xy = jax.lax.all_gather(jax.lax.all_gather(local_A_T, "x", axis=0), "y", axis=1)

                def _oracle(shards_np):
                    return _cyclic_eigh_oracle(np.asarray(shards_np), p=px, mb=int(nb))

                W_all, Q_all = jax.pure_callback(
                    _oracle,
                    (
                        jax.ShapeDtypeStruct((nq, n), jnp.float64),
                        jax.ShapeDtypeStruct((px, py, nq, n // py, n // px), local_A_T.dtype),
                    ),
                    all_xy,
                )
                rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
                return W_all, Q_all[rx, ry], jnp.zeros(ws_shape, jnp.uint8), local_A_T

            return _invoke_batched

        assert target == elpa._EIGH_FFI_TARGET

        def _invoke_single(local_A_T, *, n, nb, ctx_key, compute_evecs,
                           pool_bytes, rb_back_bytes, rb_stedc_bytes, rb_other_bytes):
            del ctx_key, compute_evecs, pool_bytes, rb_back_bytes, rb_stedc_bytes, rb_other_bytes
            all_xy = jax.lax.all_gather(jax.lax.all_gather(local_A_T[None], "x", axis=0), "y", axis=1)

            def _oracle(shards_np):
                w, q_col = _cyclic_eigh_oracle(np.asarray(shards_np), p=px, mb=int(nb))
                return w[0], q_col[:, :, 0]

            W_all, Q_all = jax.pure_callback(
                _oracle,
                (
                    jax.ShapeDtypeStruct((n,), jnp.float64),
                    jax.ShapeDtypeStruct((px, py, n // py, n // px), local_A_T.dtype),
                ),
                all_xy,
            )
            rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            return W_all, Q_all[rx, ry], jnp.zeros(ws_shape, jnp.uint8), local_A_T

        return _invoke_single

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(elpa._JIT_CACHE)
    try:
        elpa._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda t, _p: t == elpa._BATCHED_EIGH_FFI_TARGET)

        for dtype in (np.float64, np.complex128):
            nq, n_e = 3, 16
            Ae = np.stack([_hermitian__w17_batched_eigh_and_pipeline(rng, n_e, dtype) for _ in range(nq)])
            Ae_sh = jax.device_put(Ae, NamedSharding(mesh, P(None, "x", "y")))
            W, Q = elpa.batched_distributed_eigh(Ae_sh, mesh=mesh, block_size=2)
            assert seen_calls[-1] == (
                elpa._BATCHED_EIGH_FFI_TARGET,
                (elpa.workspace_bytes(n_e, px, dtype),),
            )
            for q in range(nq):
                V = np.asarray(Q)[q]
                scale = np.linalg.norm(Ae[q])
                assert np.max(np.abs(np.asarray(W)[q] - np.linalg.eigvalsh(Ae[q]))) < 1e-12 * scale
                assert np.linalg.norm(Ae[q] @ V - V * np.asarray(W)[q][None, :]) < 1e-12 * scale
                assert np.linalg.norm(V.conj().T @ V - np.eye(n_e)) < 1e-12

        # Sentinel-padded ELPA batched solve (n=12 -> side=16, nb=4)
        Ap = np.stack([_hermitian__w17_batched_eigh_and_pipeline(rng, 12, np.complex128) - 0.5 * np.eye(12) for _ in range(2)])
        Ap_sh = jax.device_put(Ap, NamedSharding(mesh, P(None, "x", "y")))
        Wp, Qp = elpa.batched_distributed_eigh(Ap_sh, mesh=mesh, side=16, block_size=4)
        assert Wp.shape == (2, 12) and Qp.shape == (2, 12, 12)
        for q in range(2):
            V = np.asarray(Qp)[q]
            assert np.linalg.norm(Ap[q] @ V - V * np.asarray(Wp)[q][None, :]) < 1e-12 * np.linalg.norm(Ap[q])

        # Fallback when batched target is absent
        seen_calls.clear()
        elpa._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda _t, _p: False)
        W_fb, Q_fb = elpa.batched_distributed_eigh(Ap_sh, mesh=mesh, side=16, block_size=4)
        assert seen_calls == [(elpa._EIGH_FFI_TARGET, (elpa.workspace_bytes(16, px, np.complex128),))]
        for q in range(2):
            V = np.asarray(Q_fb)[q]
            assert np.linalg.norm(Ap[q] @ V - V * np.asarray(W_fb)[q][None, :]) < 1e-12 * np.linalg.norm(Ap[q])
    finally:
        elpa._JIT_CACHE.clear()
        elpa._JIT_CACHE.update(saved_jit)


# ---------------------------------------------------------------------------
# 6. _batch_reshard Fused solve_lu Exchange & Software-Pipelined Rounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("nb,nrhs", [(1, 4), (3, 6), (4, 8), (7, 12)])
def test_batch_reshard_fused_solve_lu_hlo_and_parity(dtype, nb, nrhs):
    """solve_lu fuses A & B into ONE input all_to_all (2 total, not 3) with <1e-13 parity."""
    from distrib_la import _batch_reshard as br

    mesh = _make_2x2_mesh__w17_batched_eigh_and_pipeline()
    n = 8
    rng = np.random.default_rng(1705 + nb * 17 + nrhs)
    A = rng.standard_normal((nb, n, n)) + 6.0 * np.eye(n)
    B = rng.standard_normal((nb, n, nrhs))
    if np.dtype(dtype).kind == "c":
        A = A + 1j * rng.standard_normal((nb, n, n))
        B = B + 1j * rng.standard_normal((nb, n, nrhs))
    A, B = A.astype(dtype), B.astype(dtype)

    face = NamedSharding(mesh, P(None, "x", "y"))
    A_sh, B_sh = jax.device_put(A, face), jax.device_put(B, face)

    sig = (((nb, n, n), str(A.dtype)), ((nb, n, nrhs), str(B.dtype)))
    prog = br.reshard_program("solve_lu", mesh, sig)
    stablehlo = prog.lower(A_sh, B_sh).as_text()
    # Fused pair: exactly 1 input all_to_all + 1 output all_to_all = 2 (was 3).
    assert len(re.findall(r"stablehlo\.all_to_all\b", stablehlo)) == 2

    X = prog(A_sh, B_sh)
    X_np = np.asarray(X)
    ref = np.linalg.solve(A, B)
    np.testing.assert_allclose(X_np, ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
@pytest.mark.parametrize("nb", [5, 6, 7, 10, 11, 16])
def test_batch_reshard_pipelined_rounds_parity_nondivisible_and_hbm_halving(mesh_kind, nb):
    """Pipelined reshard_rounds_call gives <1e-13 parity across rounds=1,2,3 & halves micro-slice."""
    from distrib_la import _batch_reshard as br

    mesh = _make_1x1_mesh() if mesh_kind == "1x1" else _make_2x2_mesh__w17_batched_eigh_and_pipeline()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1706 + nb * 13 + (0 if mesh_kind == "1x1" else 1))
    n, nrhs = 8, 6

    A_h = np.stack([_hermitian__w17_batched_eigh_and_pipeline(rng, n, np.complex128) for _ in range(nb)])
    A_h_sh = jax.device_put(A_h, face)
    w1, z1 = br.reshard_rounds_call("eigh", mesh, A_h_sh, rounds=1)
    for r in (2, 3):
        wr, zr = br.reshard_rounds_call("eigh", mesh, A_h_sh, rounds=r)
        np.testing.assert_allclose(np.asarray(wr), np.asarray(w1), atol=1e-13, rtol=1e-13)
        for q in range(nb):
            zq = np.asarray(zr)[q]
            scale = np.linalg.norm(A_h[q])
            assert np.linalg.norm(A_h[q] @ zq - zq * np.asarray(wr)[q][None, :]) < 1e-12 * scale
            assert np.linalg.norm(zq.conj().T @ zq - np.eye(n)) < 1e-12

    # Shifted=True remains on non-pipelined path and matches exact parity
    if nb == 6 and mesh_kind == "2x2":
        ws, zs = br.reshard_rounds_call("eigh", mesh, A_h_sh, rounds=2, shifted=True)
        np.testing.assert_allclose(np.asarray(ws), np.asarray(w1), atol=1e-12, rtol=1e-12)
        for q in range(nb):
            zq = np.asarray(zs)[q]
            assert np.linalg.norm(A_h[q] @ zq - zq * np.asarray(ws)[q][None, :]) < 1e-12 * np.linalg.norm(A_h[q])

    # solve_lu pipelined across rounds=1,2,3 (non-square NRHS=6, non-divisible nb)
    A_lu = (rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n)) + 6.0 * np.eye(n))
    B_lu = rng.standard_normal((nb, n, nrhs)) + 1j * rng.standard_normal((nb, n, nrhs))
    A_lu_sh, B_lu_sh = jax.device_put(A_lu, face), jax.device_put(B_lu, face)
    X1 = br.reshard_rounds_call("solve_lu", mesh, A_lu_sh, B_lu_sh, rounds=1)
    ref_x = np.linalg.solve(A_lu, B_lu)
    np.testing.assert_allclose(np.asarray(X1), ref_x, atol=1e-13, rtol=1e-13)
    for r in (2, 3):
        Xr = br.reshard_rounds_call("solve_lu", mesh, A_lu_sh, B_lu_sh, rounds=r)
        np.testing.assert_allclose(np.asarray(Xr), ref_x, atol=1e-13, rtol=1e-13)


def test_batch_reshard_pipelined_hlo_single_shard_map_and_halved_microslice():
    """Verify HBM-safe micro-slice halving (m=4 instead of 8 for nb=16, P=4, rounds=2) & 1 outer shard_map."""
    from distrib_la import _batch_reshard as br

    mesh = _make_2x2_mesh__w17_batched_eigh_and_pipeline()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nb, n, nrhs = 16, 8, 6
    A_sh = jax.ShapeDtypeStruct((nb, n, n), np.complex128, sharding=face)
    B_sh = jax.ShapeDtypeStruct((nb, n, nrhs), np.complex128, sharding=face)

    # Trigger cache build via jax.jit lowering for eigh and solve_lu (nb=16, P=4, rounds=2 -> m0=8, local_share0=2 -> halved m=4!)
    low_eigh = jax.jit(lambda a: br.reshard_rounds_call("eigh", mesh, a, rounds=2)).lower(A_sh).as_text()
    low_lu = jax.jit(lambda a, b: br.reshard_rounds_call("solve_lu", mesh, a, b, rounds=2)).lower(A_sh, B_sh).as_text()

    # Micro-slice m=4 -> all_to_all operand has leading dim 4 (NOT 8!), and lax.scan while loop is present (n_rounds=4 > 2).
    assert "stablehlo.while" in low_eigh
    assert "stablehlo.while" in low_lu
    eigh_a2a = re.findall(r"stablehlo\.all_to_all.*tensor<(\d+)x", low_eigh)
    lu_a2a = re.findall(r"stablehlo\.all_to_all.*tensor<(\d+)x", low_lu)
    assert eigh_a2a and all(int(dim) == 4 for dim in eigh_a2a), f"Expected halved micro-slice 4, got {eigh_a2a}"
    assert lu_a2a and all(int(dim) == 4 for dim in lu_a2a), f"Expected halved micro-slice 4, got {lu_a2a}"
    # No nested call boundary around the scan body (single outer shard_map inlined cleanly).
    assert "call @reshard" not in low_eigh and "call @reshard" not in low_lu


# ==========================================================================
# Source: tests/test_w18_lane3_compile_and_face_stability.py
# ==========================================================================
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import compiler
from jax.sharding import NamedSharding, PartitionSpec as P

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401


def _track_compiles(monkeypatch):
    """Capture ``(name, lowered_bytes)`` for every XLA compile."""
    compiles: list[tuple[str, int]] = []
    orig = compiler.compile_or_get_cached

    def _hook(*args, **kwargs):
        mod = args[1]
        txt = mod.as_text() if hasattr(mod, "as_text") else str(mod)
        name = getattr(mod, "name", txt.splitlines()[0][:60] if txt else "")
        compiles.append((str(name), len(txt)))
        return orig(*args, **kwargs)

    monkeypatch.setattr(compiler, "compile_or_get_cached", _hook)
    return compiles


# ---------------------------------------------------------------------------
# 1. Multi-round face compile stability, bank line-panel bound & check_round
# ---------------------------------------------------------------------------

def test_w18_face_multi_round_compile_stability_and_parity(mesh2x2, monkeypatch):
    import distrib_la
    from gw import tangential_execution as te
    from gw import tangential_local as tl
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_directions import port_extent
    from gw.tangential_recipe import ROLE_CODES

    extent = port_extent(mesh2x2)

    # 1a. Grow-only recipe_infinity_width never bounces down across rounds.
    rec_inf = {"infinity_width": 4}
    hist: dict = {}
    key = ("w18-inf", 32, True, True)
    seen_inf = []
    for raw_w in (4, 6, 4, 8, 4, 6, 4):
        arr = (jax.ShapeDtypeStruct((1, 32, raw_w), jnp.complex128),)
        w = tl.recipe_infinity_width(
            arr, rec_inf, column_extent=extent, logical_n=32,
            key=key, history=hist, headroom=0.05,
        )
        seen_inf.append(w)
    # Strictly non-decreasing!
    assert seen_inf == sorted(seen_inf), f"infinity_width bounced: {seen_inf}"
    assert seen_inf[-1] >= 8
    # Legacy key=None remains exact without history.
    assert tl.recipe_infinity_width(
        (jax.ShapeDtypeStruct((1, 32, 4), jnp.complex128),),
        rec_inf, column_extent=extent, logical_n=32,
    ) == int(extent(4))

    # 1b. bank_line_panel_half_extents & tight constructor_side_upper_bound.
    n_line, n_imag, nq = 6, 2, 10
    rec_bound = dict(
        role=[ROLE_CODES["line"]] * n_line + [ROLE_CODES["imaginary"]] * n_imag + [ROLE_CODES["held_line"]],
        held=[False] * (n_line + n_imag) + [True],
        distinct_id=list(range(n_line + n_imag + 1)),
        line_direction_cap=16,
        imaginary_width=32,
        infinity_width=16,
    )
    side_recipe = te.constructor_side_upper_bound(
        rec_bound, ordered=True, odd_moments=True, logical_n=128, column_extent=extent)
    # Saturating counts == line_cap reproduces recipe-only bound identically.
    sat_counts = np.full((nq, n_line), 16, dtype=np.int64)
    side_sat = te.constructor_side_upper_bound(
        rec_bound, ordered=True, odd_moments=True, logical_n=128, column_extent=extent,
        line_panel_counts=sat_counts, line_panel_span=(0, n_line))
    assert side_sat == side_recipe
    # Narrower high-energy line counts strictly tighten the bound.
    narrow_counts = np.tile(np.array([16, 12, 8, 6, 4, 4], dtype=np.int64), (nq, 1))
    narrow_counts[0] = np.array([6, 4, 4, 2, 2, 2], dtype=np.int64)  # Gamma narrower
    side_narrow = te.constructor_side_upper_bound(
        rec_bound, ordered=True, odd_moments=True, logical_n=128, column_extent=extent,
        line_panel_counts=narrow_counts, line_panel_span=(0, n_line))
    assert side_narrow < side_recipe
    # Boundary multiplet exceeding line_cap is safely covered (wider than recipe bound).
    wide_counts = sat_counts.copy()
    wide_counts[7, 0] = 24
    side_wide = te.constructor_side_upper_bound(
        rec_bound, ordered=True, odd_moments=True, logical_n=128, column_extent=extent,
        line_panel_counts=wide_counts, line_panel_span=(0, n_line))
    assert side_wide > side_recipe
    half_ext = te.bank_line_panel_half_extents(
        rec_bound, {"line_panels": {"sample_span": [0, n_line], "counts": {"charge": narrow_counts}}},
        column_extent=extent)
    assert half_ext.shape == (nq,) and int(half_ext[0]) < int(half_ext[1])

    # 1c. 6-round face run with Gamma narrowest + bouncing M1 multiplet width:
    #     round ordering + min_extent + grow-only infinity_width ->
    #     shared pencil side & 1 face_round_check_program compile across all 6 rounds!
    te._FACE_COMPILED.clear()
    te.face_round_check_program.cache_clear()

    rng = np.random.default_rng(1801)
    n, k_poles, n_parents = 24, 20, 6
    nodes_f = (0.7j, 1.9j, -0.7j, -1.9j)
    w_cap = int(extent(6))
    widths = [w_cap] * len(nodes_f)
    # Parent 0 (Gamma) is narrow; parent 4 is widest.
    per_q_counts = [
        [2, 2, 2, 2],
        [4, 2, 4, 2],
        [4, 4, 4, 4],
        [2, 4, 2, 4],
        [6, 4, 6, 4],
        [4, 2, 4, 2],
    ]
    # Bouncing raw M1 multiplet counts across parents: 2, 4, 2, 4, 2, 2
    per_q_inf_raw = [2, 4, 2, 4, 2, 2]
    per_q_line_half = np.array([int(extent(c[0])) + int(extent(c[1])) for c in per_q_counts], dtype=np.int64)
    # Order rounds widest first (exactly as construct_tangential_poles does)
    q_order = sorted(range(n_parents), key=lambda q: int(per_q_line_half[q]), reverse=True)
    assert q_order[0] == 4

    models = []
    for p in range(n_parents):
        mu = np.sort(rng.uniform(0.6, 3.8, k_poles)) + 0.01 * p
        c = wf.cgrand(rng, n, k_poles) / np.sqrt(n)
        models.append((mu, c))

    def _build_parent_face(q_idx):
        mu, c = models[q_idx]
        cnt = per_q_counts[q_idx]
        iw_raw = per_q_inf_raw[q_idx]
        iw_cur = int(extent(iw_raw))
        r_loc = np.random.default_rng(1810 + q_idx)
        dirs = [np.linalg.qr(wf.cgrand(r_loc, n, w_cap))[0] for _ in range(2)]
        st_list = []
        for a, z in enumerate(nodes_f):
            q_a = np.zeros((1, n, w_cap), np.complex128)
            q_a[0, :, :cnt[a]] = dirs[a % 2][:, :cnt[a]]
            den = z * mu - 1.0
            w_m = (c / den[None]) @ c.conj().T
            dw_m = (c * (-mu / den ** 2)[None]) @ c.conj().T
            st_list.append((
                z,
                wf.put(q_a, mesh2x2, P(None, "x", "y")),
                wf.put((w_m @ q_a[0])[None], mesh2x2, P(None, "x", "y")),
                wf.put((dw_m @ q_a[0])[None], mesh2x2, P(None, "x", "y")),
            ))
        moms = [(c * (mu ** -(m + 1))[None]) @ c.conj().T for m in range(4)]
        m1_h = 0.5 * (moms[1] + moms[1].conj().T)
        qi_raw = np.zeros((1, n, iw_cur), np.complex128)
        qi_raw[0, :, :iw_raw] = np.linalg.eigh(m1_h)[1][:, -iw_raw:]
        inf_t = tuple(
            wf.put(arr, mesh2x2, P(None, "x", "y"))
            for arr in (qi_raw, *((m @ qi_raw[0])[None] for m in moms))
        )
        # Held samples & moments for check_round
        held_z = np.array([0.4 + 1.1j, 0.9 + 1.3j], np.complex128)
        w_h = np.stack([(c / (z * mu - 1.0)[None]) @ c.conj().T for z in held_z])[None]
        dw_h = np.stack([(c * (-mu / (z * mu - 1.0) ** 2 / (2.0 * z))[None]) @ c.conj().T for z in held_z])[None]
        inv_v = np.eye(n, dtype=np.complex128)[None]
        return st_list, inf_t, cnt, iw_raw, held_z, w_h, dw_h, moms[1][None], moms[3][None], inv_v

    rec_face = {"infinity_width": 4}  # raw recipe width 4 so iw_cur=4 stays constant
    hist_face: dict = {}
    ckey = ("w18-face", n, True, True)
    keep_budget = 8
    carrier = te.face_ritz_carrier(mesh2x2, keep_budget)
    seen_sides = []
    face_results = {}
    for q_idx in q_order:
        st_list, inf_t, cnt, iw_raw, held_z, w_h, dw_h, m1_a, m3_a, inv_v = _build_parent_face(q_idx)
        iw = tl.recipe_infinity_width(
            inf_t, rec_face, column_extent=extent, logical_n=n,
            key=ckey, history=hist_face, headroom=0.05)
        st_list, inf_t = tl.pad_states(st_list, widths, inf_t, iw)
        tabs = tl.round_tables(
            np.asarray([cnt], np.int64), widths, nodes_f, [iw_raw], iw,
            column_extent=extent, ordered=True, odd_moments=True,
            key=ckey, history=hist_face, headroom=tl.SC_ROUND_HEADROOM,
            min_extent=int(per_q_line_half.max()),
        )
        seen_sides.append(int(tabs["active"].shape[-1]))
        ep_side = _local_eigenplan(mesh2x2, int(tabs["active"].shape[-1]))
        rmodel, rsigned, rvecs, rdiag = te.face_reduce_decoupled(
            st_list, inf_t, tabs, mesh=mesh2x2,
            eigh_plans=(ep_side, ep_side, ep_side), width=1,
            ordered=True, odd_moments=True,
            keep_budget=keep_budget, carrier=carrier, consume_states=True,
        )
        eig_n = _local_eigenplan(mesh2x2, n)
        chk = tl.check_round(
            rmodel, rsigned,
            wf.put(inv_v, mesh2x2, P(None, "x", "y")),
            (wf.put(w_h, mesh2x2, P(None, None, "x", "y")),
             wf.put(dw_h, mesh2x2, P(None, None, "x", "y"))),
            (wf.put(m1_a, mesh2x2, P(None, "x", "y")),
             wf.put(m3_a, mesh2x2, P(None, "x", "y"))),
            inf_t[0], real=1, nodes=held_z, eta_ry=0.05,
            mesh_xy=mesh2x2, eigh_plan=eig_n, ordered=True,
        )
        face_results[q_idx] = (
            wf.gather(rmodel[0]), np.asarray(jax.device_get(rvecs[0])),
            np.asarray(jax.device_get(rvecs[1])), chk,
        )

    # All 6 rounds must share ONE exact pencil side and compile each stage + check program ONCE!
    assert len(set(seen_sides)) == 1, f"side varied across rounds: {seen_sides}"

    # Verify check_round with ordered=True does NOT recompile even when model[0]'s side changes!
    q0_st, q0_inf, q0_cnt, q0_iwr, held_z, w_h, dw_h, m1_a, m3_a, inv_v = _build_parent_face(0)
    t_narrow = tl.round_tables(
        np.asarray([q0_cnt], np.int64), widths, nodes_f, [q0_iwr], int(extent(4)),
        column_extent=extent, ordered=True, odd_moments=True,
    )
    assert int(t_narrow["active"].shape[-1]) < seen_sides[0]
    q0_st_p, q0_inf_p = tl.pad_states(q0_st, widths, q0_inf, int(extent(4)))
    ep_narrow = _local_eigenplan(mesh2x2, int(t_narrow["active"].shape[-1]))
    rm0, rs0, rv0, _ = te.face_reduce_decoupled(
        q0_st_p, q0_inf_p, t_narrow, mesh=mesh2x2,
        eigh_plans=(ep_narrow, ep_narrow, ep_narrow), width=1,
        ordered=True, odd_moments=True,
        keep_budget=keep_budget, carrier=carrier, consume_states=True,
    )
    # Parity of q=0 between wide multi-round side and minimal single-round side!
    b_wide, p_wide, a_wide, chk_wide = face_results[0]
    b_min, p_min, a_min = wf.gather(rm0[0]), np.asarray(jax.device_get(rv0[0])), np.asarray(jax.device_get(rv0[1]))
    np.testing.assert_array_equal(a_wide.sum(axis=-1), a_min.sum(axis=-1))
    k_live = int(a_wide[0].sum())
    np.testing.assert_allclose(p_wide[0, :k_live], p_min[0, :k_live], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        b_wide[0, :, :k_live] @ b_wide[0, :, :k_live].conj().T,
        b_min[0, :, :k_live] @ b_min[0, :, :k_live].conj().T,
        rtol=1e-9, atol=1e-10,
    )
    # Now check that check_round on rm0 (smaller model[0] width!) reuses the EXACT same check compile!
    # Pad q0_inf_p[0] to the held infinity width `iw` just as construct_tangential_poles does.
    iw_held = int(hist_face[(ckey, "infinity_width")][0])
    _, q0_inf_held = tl.pad_states([], [], q0_inf_p, iw_held)
    chk_compiles = _track_compiles(monkeypatch)
    chk_min = tl.check_round(
        rm0, rs0,
        wf.put(inv_v, mesh2x2, P(None, "x", "y")),
        (wf.put(w_h, mesh2x2, P(None, None, "x", "y")),
         wf.put(dw_h, mesh2x2, P(None, None, "x", "y"))),
        (wf.put(m1_a, mesh2x2, P(None, "x", "y")),
         wf.put(m3_a, mesh2x2, P(None, "x", "y"))),
        q0_inf_held[0], real=1, nodes=held_z, eta_ry=0.05,
        mesh_xy=mesh2x2, eigh_plan=_local_eigenplan(mesh2x2, n), ordered=True,
    )
    assert not [c for c in chk_compiles if c[1] > 10_000], f"ordered check_round recompiled on narrower model: {chk_compiles}"
    np.testing.assert_allclose(chk_wide[1], chk_min[1], rtol=1e-9, atol=1e-11)

    # 1d. _round_check_equations return_samples=True shape & numerical parity (even route).
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as even_gates
    n_s, k_m, n_h = 1, 6, 3
    poles2 = np.array([[0.5, 1.2, 2.5, 4.1, 6.0, 9.5]], np.float64)
    b_even = (rng.standard_normal((1, n_s, k_m)) + 1j * rng.standard_normal((1, n_s, k_m)))
    act_even = np.ones((1, k_m), bool)
    z_h = np.array([0.3 + 0.8j, 1.1 + 0.5j, 0.0 + 1.7j], np.complex128)
    s_h = z_h ** 2
    w_exact = np.stack([(b_even[0] * (1.0 / (s - poles2[0]))[None]) @ b_even[0].conj().T for s in s_h])[None]
    dw_exact = np.stack([(b_even[0] * (-1.0 / (s - poles2[0]) ** 2)[None]) @ b_even[0].conj().T for s in s_h])[None]
    m1_e = (b_even[0] @ b_even[0].conj().T)[None] / 2.0
    m3_e = ((b_even[0] * poles2[0][None]) @ b_even[0].conj().T)[None] / 2.0
    res_ret = tl._round_check_equations(
        (jnp.asarray(b_even), jnp.asarray(poles2), jnp.asarray(act_even)), (),
        jnp.ones((1, n_s, n_s), jnp.complex128),
        jnp.asarray(w_exact), jnp.asarray(dw_exact),
        jnp.asarray(z_h), jnp.float64(0.1),
        jnp.asarray(m1_e), jnp.asarray(m3_e), jnp.ones((1, n_s, 1), jnp.complex128),
        matmul=tl._mm, eigh=lambda a, cut=None: distrib_la.eigh_local(a), gates=even_gates,
        ordered=False, return_samples=True,
    )
    assert len(res_ret) == 5
    np.testing.assert_allclose(np.asarray(res_ret[1]), 0.0, atol=1e-13)
    pred = np.asarray(res_ret[4])
    assert pred.shape == (n_h, 2, n_s, n_s)
    np.testing.assert_allclose(pred[:, 0], w_exact[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(pred[:, 1], dw_exact[0], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. tangential_directions: unified canonical (P, n, n) dense & subspace eigh
# ---------------------------------------------------------------------------

def test_w18_tangential_directions_unified_dense_and_subspace(mesh2x2, monkeypatch):
    import distrib_la
    from gw import tangential_directions as td

    rng = np.random.default_rng(1802)
    world = int(mesh2x2.size)
    ce = td.port_extent(mesh2x2)
    k = td._round_kernels(mesh2x2, "batch")

    # 2a. Dense regime (n=32): 3 distinct (ndim, B, S, herm_sign) -> 1 heavy eigh compile!
    td._leading_dense_batch_kernel.cache_clear()
    td._take_batch_slab.cache_clear()
    td._join_batch_slabs.cache_clear()
    n = 32
    ep = distrib_la.plan("eigh", mesh2x2, backend="off", n=n)

    def _mk_psd(shape, rank, sign=1.0):
        flat = int(np.prod(shape[:-2]))
        out = np.zeros((flat, n, n), np.complex128)
        for i in range(flat):
            u, _ = np.linalg.qr(wf.cgrand(rng, n, rank))
            ev = np.linspace(5.0 + 0.1 * i, 0.5, rank)
            m = (u * ev[None]) @ u.conj().T
            anti = 1e-14 * (wf.cgrand(rng, n, n) - wf.cgrand(rng, n, n).conj().T)
            out[i] = sign * 0.5 * (m + m.conj().T) + (anti if sign != 0.0 else 0.0)
        return out.reshape(shape)

    m1_np = _mk_psd((world, n, n), 6, sign=1.0)
    wim_np = _mk_psd((world, 3, n, n), 10, sign=-1.0)
    m8_np = _mk_psd((2 * world, n, n), 6, sign=1.0)
    m8_np = 0.5 * (m8_np + m8_np.conj().swapaxes(-1, -2))

    m1_d = wf.put(m1_np, mesh2x2, P(("x", "y"), None, None))
    wim_d = wf.put(wim_np, mesh2x2, P(("x", "y"), None, None, None))
    m8_d = wf.put(m8_np, mesh2x2, P(("x", "y"), None, None))

    compiles = _track_compiles(monkeypatch)
    q1, s1 = td.infinity_directions(k, m1_d, 6, eigh_plan=ep, column_extent=ce, real_rows=world)
    q2, s2 = td.leading_response_directions(
        wim_d, 8, eigh_plan=ep, column_extent=ce, real_rows=world - 1, herm_sign=-1.0)
    q3, s3 = td.leading_response_directions(
        m8_d, 6, eigh_plan=ep, column_extent=ce, real_rows=5, herm_sign=0.0)

    heavy_dense = [c for c in compiles if c[1] > 10_000]
    assert len(heavy_dense) == 1, f"expected 1 dense eigh compile across 3 shapes/signs, got {heavy_dense}"

    # Verify < 1e-13 parity and exact zeros on synthetic rows across all 3 calls.
    q1_h, q2_h, q3_h = wf.gather(q1), wf.gather(q2), wf.gather(q3)
    for i in range(world):
        mh = 0.5 * (m1_np[i] + m1_np[i].conj().T)
        ev = np.linalg.eigvalsh(mh)[::-1][:6]
        np.testing.assert_allclose(s1[i], ev, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(q1_h[i, :, :6].conj().T @ mh @ q1_h[i, :, :6], np.diag(ev), rtol=1e-12, atol=1e-12)
    for i in range(world):
        for j in range(3):
            if i >= world - 1:
                assert len(s2[i][j]) == 0
                np.testing.assert_array_equal(q2_h[i, j], 0.0)
            else:
                mh = -0.5 * (wim_np[i, j] + wim_np[i, j].conj().T)
                ev = np.linalg.eigvalsh(mh)[::-1][:8]
                np.testing.assert_allclose(s2[i][j], ev, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(q2_h[i, j, :, :8].conj().T @ mh @ q2_h[i, j, :, :8], np.diag(ev), rtol=1e-12, atol=1e-12)
    for i in range(2 * world):
        if i >= 5:
            assert len(s3[i]) == 0
            np.testing.assert_array_equal(q3_h[i], 0.0)
        else:
            ev = np.linalg.eigvalsh(m8_np[i])[::-1][:6]
            np.testing.assert_allclose(s3[i], ev, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(q3_h[i, :, :6].conj().T @ m8_np[i] @ q3_h[i, :, :6], np.diag(ev), rtol=1e-12, atol=1e-12)

    # 2b. Subspace regime (n=512 with _SUBSPACE_EIGH_MIN_N lowered from Wave 36.3's 1024):
    #     3D (+1.0), 4D (-1.0), (8,512,512) (0.0) at same native width -> 2 compiles (n_flat=4, 8)
    #     (no coarse cert_w inflation that would add extra ROCm subspace iterations!).
    assert td._SUBSPACE_EIGH_MIN_N == 1024
    monkeypatch.setattr(td, "_SUBSPACE_EIGH_MIN_N", 512)
    td._leading_subspace_batch_kernel.cache_clear()
    n_sub = 512
    ep_sub = distrib_la.plan("eigh", mesh2x2, backend="off", n=n_sub)
    u_base, _ = np.linalg.qr(wf.cgrand(rng, n_sub, 16))
    ev_base = np.geomspace(12.0, 0.05, 16)
    base_m = (u_base * ev_base[None]) @ u_base.conj().T
    base_m = 0.5 * (base_m + base_m.conj().T)

    s_inf_np = np.stack([(1.0 + 0.1 * i) * base_m for i in range(world)])
    s_im_np = np.stack([[-(1.0 + 0.05 * (i * 2 + j)) * base_m for j in range(2)] for i in range(world)])
    s_8_np = np.stack([(1.0 + 0.05 * i) * base_m for i in range(2 * world)])

    compiles = _track_compiles(monkeypatch)
    qs1, ss1 = td.infinity_directions(
        k, wf.put(s_inf_np, mesh2x2, P(("x", "y"), None, None)), 64,
        eigh_plan=ep_sub, column_extent=ce, real_rows=world)
    qs2, ss2 = td.leading_response_directions(
        wf.put(s_im_np, mesh2x2, P(("x", "y"), None, None, None)), 64,
        eigh_plan=ep_sub, column_extent=ce, real_rows=world - 1, herm_sign=-1.0)
    qs3, ss3 = td.leading_response_directions(
        wf.put(s_8_np, mesh2x2, P(("x", "y"), None, None)), 64,
        eigh_plan=ep_sub, column_extent=ce, real_rows=5, herm_sign=0.0)

    # Batched subspace keeps full (n_flat, n, n) dispatch (s_im_np & s_8_np both
    # have n_flat=8 and share ONE compile despite different ndim & herm_sign!).
    heavy_sub = [c for c in compiles if c[1] > 20_000]
    assert len(heavy_sub) == 2, f"expected 2 subspace compiles (n_flat=4 and n_flat=8), got {heavy_sub}"
    assert td._subspace_bucket(1104, 137) == (137, 205)
    assert td._subspace_bucket(1104, 273) == (273, 409)
    for i in range(world):
        np.testing.assert_allclose(ss1[i], (1.0 + 0.1 * i) * ev_base, rtol=1e-12, atol=1e-12)
    assert len(ss2[world - 1][0]) == 0 and len(ss2[world - 1][1]) == 0
    for i in range(2 * world):
        if i >= 5:
            assert len(ss3[i]) == 0
        else:
            np.testing.assert_allclose(ss3[i], (1.0 + 0.05 * i) * ev_base, rtol=1e-12, atol=1e-12)

    # 2c. precompile_constructor_entry_ahead deduplicates inf+imag into 1 shared compile future.
    td._PRECOMPILED_AHEAD.clear()
    rec_even = {"infinity_width": 6, "imaginary_width": 12, "multiplet_relative_tolerance": 1e-6}
    f_even = td.precompile_constructor_entry_ahead(
        mesh2x2, n=n, logical_n=n, n_batch=world, n_dense_fit=2, recipe=rec_even, native_eigh=ep.native_fn)
    assert len(f_even) == 2 and f_even[0] is f_even[1] and f_even[0].result() is not None


# ---------------------------------------------------------------------------
# 3. distrib_la._batch_reshard: canonical (P, n, n) batch_layout_eigh_call
# ---------------------------------------------------------------------------

def test_w18_batch_layout_eigh_unified_canonical_slab(mesh2x2, monkeypatch):
    import distrib_la
    from distrib_la._batch_reshard import _JIT_CACHE, batch_layout_eigh_call

    rng = np.random.default_rng(1803)
    n = 24
    spec = P(("x", "y"), None, None)

    def _mk_herm(b):
        a = wf.cgrand(rng, b, n, n)
        return 0.5 * (a + a.conj().swapaxes(-1, -2))

    for op in ("eigh", "checked_eigh", "normal_eigh"):
        _JIT_CACHE.clear()
        compiles = _track_compiles(monkeypatch)
        for nb, nreal in ((4, 4), (4, 3), (8, 8), (8, 5), (8, 1), (12, 9)):
            a_np = wf.cgrand(rng, nb, n, n) if op == "normal_eigh" else _mk_herm(nb)
            a_d = wf.put(a_np, mesh2x2, spec)
            w_d, z_d = batch_layout_eigh_call(op, mesh2x2, a_d, real_rows=nreal)
            assert z_d.sharding.is_equivalent_to(NamedSharding(mesh2x2, spec), 3)
            assert w_d.sharding.is_equivalent_to(NamedSharding(mesh2x2, P()), 2)
            w_h, z_h = np.asarray(jax.device_get(w_d)), wf.gather(z_d)
            for i in range(nb):
                if i >= nreal:
                    np.testing.assert_array_equal(w_h[i], 0.0)
                    np.testing.assert_array_equal(z_h[i], 0.0)
                elif op == "normal_eigh":
                    sv = np.linalg.svd(a_np[i], compute_uv=False)[::-1]
                    np.testing.assert_allclose(w_h[i], sv, rtol=1e-12, atol=1e-12)
                    gram = a_np[i].conj().T @ a_np[i]
                    np.testing.assert_allclose(
                        z_h[i].conj().T @ gram @ z_h[i], np.diag(w_h[i] ** 2), rtol=1e-11, atol=1e-11)
                else:
                    ev = np.linalg.eigvalsh(a_np[i])
                    np.testing.assert_allclose(w_h[i], ev, rtol=1e-13, atol=1e-13)
                    recon = (z_h[i] * w_h[i][None]) @ z_h[i].conj().T
                    np.testing.assert_allclose(recon, a_np[i], rtol=1e-12, atol=1e-12)
        heavy_eigh = [c for c in compiles if c[1] > 10_000]
        assert len(heavy_eigh) == 1, f"{op}: expected 1 eigh compile across nb=4,8,12, got {heavy_eigh}"

    # Non-Hermitian row in multi-slab checked_eigh still refuses via NaN spectrum.
    bad_np = _mk_herm(8)
    bad_np[5, 0, 1] += 1.0
    w_bad, _ = batch_layout_eigh_call("checked_eigh", mesh2x2, wf.put(bad_np, mesh2x2, spec), real_rows=7)
    assert np.isnan(np.asarray(jax.device_get(w_bad))[5]).all()

    # leading_eigenvectors_above at nb=4 then nb=8 compiles checked_eigh ONCE!
    _JIT_CACHE.clear()
    ep = distrib_la.plan("eigh", mesh2x2, backend="off", n=n)
    ce = lambda w: max(2, -(-int(w) // 2) * 2)
    compiles = _track_compiles(monkeypatch)
    for nb, real in ((4, 3), (8, 6)):
        q_mat = wf.cgrand(rng, nb, n, 4)
        top_np = np.einsum("bik,bjk->bij", q_mat, q_mat.conj())
        top_np = 0.5 * (top_np + top_np.conj().swapaxes(-1, -2))
        perp_np = 0.5 * top_np
        distrib_la.leading_eigenvectors_above(
            wf.put(perp_np, mesh2x2, spec), wf.put(top_np, mesh2x2, spec),
            0.1, real=real, eigh_plan=ep, column_extent=ce, real_rows=real,
        )
    heavy_partner = [c for c in compiles if c[1] > 10_000]
    assert len(heavy_partner) == 1, f"leading_eigenvectors_above compiled eigh {len(heavy_partner)}x: {heavy_partner}"


# ---------------------------------------------------------------------------
# 4. pack_round: unified panel width (3 -> 1 _pack_round_place compile)
# ---------------------------------------------------------------------------

def test_w18_pack_round_single_place_compile_and_parity(mesh2x2, monkeypatch):
    from gw import tangential_local as tl
    from gw.tangential_directions import port_extent

    rng = np.random.default_rng(1804)
    world, n = int(mesh2x2.size), 20
    ce = port_extent(mesh2x2)

    for ordered in (False, True):
        tl._pack_round_start.cache_clear()
        tl._pack_round_place.cache_clear()
        tl._pack_round_finish.cache_clear()
        tl._pad_columns.cache_clear()

        widths = [ce(2), ce(6), ce(10)] * (2 if ordered else 1)
        nodes = [0.5 + 0.3j, 1.0 + 0.3j, 0.0 + 1.2j]
        if ordered:
            nodes = nodes + [-z for z in nodes]
        real = 3
        counts = np.zeros((world, len(widths)), np.int64)
        for p in range(real):
            counts[p] = [2, 6, 10] * (2 if ordered else 1)
        iw = 4
        icounts = [2, 4, 2, 0]
        tabs = tl.round_tables(
            counts, widths, nodes, icounts, iw,
            column_extent=ce, ordered=ordered, odd_moments=ordered,
        )
        # Build exact zero-tailed panels matching counts
        fields_np = [[], [], []]
        for s, w in enumerate(widths):
            for f in range(3):
                arr = np.zeros((world, n, w), np.complex128)
                for p in range(real):
                    c = int(counts[p, s])
                    arr[p, :, :c] = wf.cgrand(rng, n, c)
                fields_np[f].append(arr)
        fields_d = tuple([wf.put(a, mesh2x2, P(("x", "y"), None, None)) for a in lst] for lst in fields_np)
        qi_np = np.zeros((world, n, iw), np.complex128)
        for p in range(real):
            qi_np[p, :, :icounts[p]] = wf.cgrand(rng, n, icounts[p])
        inf_d = (wf.put(qi_np, mesh2x2, P(("x", "y"), None, None)),)

        compiles = _track_compiles(monkeypatch)
        live, pts, act, packed = tl.pack_round(
            fields_d, widths, nodes, inf_d, iw,
            extent=int(tabs["extent"]), halves=2 if ordered else 1,
            blocks=int(tabs["blocks"]), real=real, mesh_xy=mesh2x2, column_extent=ce,
        )
        # Native-width pack_round avoids 4x padding of narrow line panels;
        # ordered=True repeats each distinct width twice (3 distinct widths -> 3 compiles).
        heavy_place = [c for c in compiles if c[1] > 10_000]
        assert len(heavy_place) == len(set(widths)), (
            f"pack_round(ordered={ordered}) compiled _pack_round_place {len(heavy_place)}x, "
            f"expected {len(set(widths))}"
        )

        # Bit-for-bit parity against round_tables + pack_panels!
        ref_packed = tl.pack_panels(fields_d, tabs["order"], widths, mesh_xy=mesh2x2, layout="batch")
        np.testing.assert_array_equal(wf.gather(live), np.arange(world) < real)
        np.testing.assert_array_equal(wf.gather(pts), tabs["points"])
        np.testing.assert_array_equal(wf.gather(act), tabs["active"])
        for got_p, ref_p in zip(packed, ref_packed):
            np.testing.assert_array_equal(wf.gather(got_p), wf.gather(ref_p))


# ---------------------------------------------------------------------------
# 5. response_pencil: power-of-2 bucket ladder & numerical parity
# ---------------------------------------------------------------------------

def test_w18_response_pencil_pow2_buckets_and_parity(monkeypatch):
    import lxkit
    from gw import response_pencil as rp

    # Power-of-2 buckets collapse CrI3-like shapes from 5 -> 2 unique keys.
    assert rp._bucket_extent(256) == 256
    assert rp._bucket_extent(260) == 512
    assert rp._bucket_extent(1200) == 2048
    assert rp._bucket_extent(1500) == 2048
    assert rp._bucket_extent(1800) == 2048
    assert rp._bucket_extent(2400) == 4096
    assert rp._bucket_extent(3000) == 4096

    with monkeypatch.context() as mp:
        mp.setattr(lxkit, "device_vendor", lambda _dev: "cuda")
        shapes = [(1200, 12, 100), (1500, 16, 120), (1800, 16, 110), (2400, 16, 160), (3000, 16, 200)]
        keys = list(dict.fromkeys(rp._compile_key(s) for s in shapes))
        assert keys == [("bucket", 2048, 2048), ("bucket", 4096, 4096)]

    # Verify numerical parity of padded power-of-2 bucket (size=300 -> size_buck=512)
    # on the active backend (non-ROCm CPU also uses bucketed pencils without GPU-only Jacobi).
    rng = np.random.default_rng(1805)
    size, n_p, n_c = 300, 4, 8
    zps = rng.uniform(0.15, 1.4, n_p) + 1j * rng.uniform(0.5, 2.2, n_p)
    cols = np.arange(n_c, dtype=np.int64) * 3
    steps = ((0.2, 0.25), (0.35, 0.18))

    assert rp._compile_key((size, n_p, n_c)) == ("bucket", 512, 512)
    dp = rp.DevicePencils()
    got = list(dp(zps, size, cols, steps))
    # Independent SVD oracle
    rows = np.arange(size, dtype=np.float64)[:, None]
    for (s_got, sh_got), (pad, step) in zip(got, steps):
        base = -pad + (rows + cols[None, :].astype(np.float64)) * step
        h_blks, sh_blks = [], []
        for zp in zps:
            blk = 1.0 / (base - zp)
            sc = 1.0 / np.linalg.norm(blk)
            h_blks.append(sc * blk)
            sh_blks.append(sc / (base + step - zp))
        u, sr, vh = np.linalg.svd(np.hstack(h_blks), full_matrices=False)
        rk = min(len(s_got), len(sr))
        shr = u[:, :rk].conj().T @ np.hstack(sh_blks) @ vh[:rk].conj().T
        live = sr[:rk] > 1e-10 * sr[0]
        np.testing.assert_allclose(s_got[:rk][live], sr[:rk][live], rtol=1e-11, atol=1e-13)
        k = int(min(16, np.sum(sr[:rk] > 1e-6 * sr[0])))
        ord_ = lambda x: x[np.lexsort((x.imag, x.real))]
        np.testing.assert_allclose(
            ord_(np.linalg.eigvals(sh_got[:k, :k])),
            ord_(np.linalg.eigvals(shr[:k, :k])),
            rtol=2e-7, atol=2e-8,
        )

    # W44: ROCm leg enables power-of-2 bucketing via rank-k rSVD (no degenerate dilation).
    monkeypatch.setattr(lxkit, "device_vendor", lambda _dev: "rocm")
    assert rp._use_bucketed_pencil() is True
    assert rp._compile_key((1500, 16, 120)) == ("bucket", 2048, 2048)


# ---------------------------------------------------------------------------
# 6. CrI3-like face capacity: bank line-panel side + eigen_side + width=1 skip
# ---------------------------------------------------------------------------

def test_w18_face_capacity_bank_side_eigen_side_and_width1_zero_compile(mesh2x2, monkeypatch):
    from gw import tangential_execution as te
    from gw.tangential_directions import port_extent
    from gw.tangential_recipe import ROLE_CODES

    ce = port_extent(mesh2x2)
    n, nq, n_line, n_imag = 128, 8, 12, 2
    cap = math.ceil(n * 0.0625)
    pb = n
    recipe = dict(
        role=[ROLE_CODES["line"]] * n_line + [ROLE_CODES["imaginary"]] * n_imag + [ROLE_CODES["held_line"]],
        held=[False] * (n_line + n_imag) + [True],
        distinct_id=list(range(n_line + n_imag + 1)),
        fit_ids=list(range(n_line + n_imag)),
        held_ids=[n_line + n_imag],
        z_ry=[1.0 + 0.5j] * n_line + [0.0 + 1.0j] * n_imag + [0.5 + 0.5j],
        line_direction_cap=cap,
        imaginary_width=math.ceil(n * 0.25),
        infinity_width=math.ceil(n * 0.125),
        pole_budget=pb,
    )
    # Realistic decaying line counts across energy sites (Gamma narrower).
    counts = np.tile(np.linspace(cap, max(2, cap // 4), n_line).astype(np.int64)[None], (nq, 1))
    counts[0] = np.maximum(2, counts[0] // 2)
    side_recipe = te.constructor_side_upper_bound(
        recipe, ordered=True, odd_moments=True, logical_n=n, column_extent=ce)
    side_bank = te.constructor_side_upper_bound(
        recipe, ordered=True, odd_moments=True, logical_n=n, column_extent=ce,
        line_panel_counts=counts, line_panel_span=(0, n_line))
    assert side_bank < side_recipe

    # Paired ordered reduction's largest eigh extent is strictly < side_bank (half side -> ~4x smaller).
    carrier = te.face_ritz_carrier(mesh2x2, pb)
    eigen_side = max(side_bank // 2, 2 * min(side_bank // 2, int(carrier)))
    assert eigen_side < side_bank
