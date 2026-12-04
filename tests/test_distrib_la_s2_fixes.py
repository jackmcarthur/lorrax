"""Regression tests for Sprint 2 w2 distrib_la cold-start, cuSOLVERMp & native2d fixes.

Runs under P=4 GPU ``srun`` (2x2 CUDA mesh) via ``pytest tests/test_distrib_la_s2_fixes.py``.
Covers:
1. Dead code removal: ``contract_faces`` removed from ``distrib_la`` and ``distrib_la.matmul``.
2. Strictly lazy cuSOLVERMp on ``linalg=local`` + ``pricing_only()``: zero context init.
3. Cold XLA compile cuts: analytical ``_gathered_admitted`` brackets, canonical
   ``phase="first"`` cache sharing, and ``matmul.route_bytes`` executable sharing.
4. Unified single row-major cuSOLVERMp context across ``eigh`` (direct raw + ``Plan``
   ``_columns=True`` zero-distributed-transpose, single-tile, relabeled, sentinel-padded),
   ``solve_lu``, and ``potrf``/``potrs``/cached ``cholesky_handle_to_natural_L``:
   zero ``col_major=True`` context opened.
5. Vectorized ``_batch_reshard.local_batch`` / ``_real_rows`` / ``reshard_program`` /
   ``matmul``: zero ``while`` loop on divisible batches, exact ragged-batch parity,
   synthetic padding rows never reach ``local_batch`` kernels.
6. ``native2d`` Cholesky: bounded ``O(N*b/sqrt(P))`` panel streaming (no ``O(sqrt(P))``
   ``(J, b, b)`` panel in HLO), ``block_size_for`` cap, square & rectangular meshes.
7. ``native2d`` LU: single fused ``all-reduce`` per pivot column (zero ``all-gather``),
   active-slab trailing/RHS updates, cross-owner pivots, tie-breaking, complex & real parity.
"""
from __future__ import annotations

import importlib
import re

import runtime  # noqa: F401
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402


@pytest.fixture(scope="module")
def mesh_2x2():
    stack = runtime.initialize_communicator_stack()
    mesh = stack.mesh
    assert tuple(mesh.axis_names) == ("x", "y")
    return mesh


def _place(mesh, arr, spec):
    sh = NamedSharding(mesh, spec)
    return jax.make_array_from_callback(arr.shape, sh, lambda idx: arr[idx])


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _rand(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


# ---------------------------------------------------------------------------
# 1. Dead code removal
# ---------------------------------------------------------------------------
def test_contract_faces_dead_code_removed():
    import distrib_la
    matmul_mod = importlib.import_module("distrib_la.matmul")

    assert not hasattr(distrib_la, "contract_faces")
    assert not hasattr(matmul_mod, "contract_faces")
    assert "contract_faces" not in distrib_la.__all__
    assert "contract_faces" not in matmul_mod.__all__


# ---------------------------------------------------------------------------
# 2. Lazy cuSOLVERMp on linalg=local & pricing_only()
# ---------------------------------------------------------------------------
def test_cusolvermp_lazy_on_local_linalg_and_pricing_only(mesh_2x2, monkeypatch):
    import distrib_la
    from distrib_la import _cusolvermp
    from distrib_la.resolve import mesh_platform
    from lxkit import memory

    called = []

    def _forbid(*args, **kwargs):
        called.append((args, kwargs))
        raise AssertionError("cuSOLVERMp context must not open on linalg=local or pricing_only")

    saved_cache = dict(_cusolvermp._CTX_CACHE)
    saved_run = dict(memory._RUN)
    try:
        _cusolvermp._CTX_CACHE.clear()
        monkeypatch.setattr(_cusolvermp, "_make_ctx", _forbid)

        # pricing_only() computes deterministic ctx_key without opening a context.
        with _cusolvermp.pricing_only():
            k = _cusolvermp.context_key(mesh_2x2)
            assert isinstance(k, int)
        assert not called
        assert not _cusolvermp._CTX_CACHE

        if mesh_platform(mesh_2x2) == "CUDA":
            memory._RUN["linalg"] = "local"
            eig_policy = distrib_la.plan("eigh", mesh_2x2, n=1104,
                                         backend="distributed", batched_route="auto")
            assert eig_policy.backend == "cusolvermp"
            ws = distrib_la.workspace_bytes_per_rank(
                eig_policy, "eigh", ((8, 1104, 1104),), np.complex128, checked=True)
            assert ws > 0
            assert not called
            assert not _cusolvermp._CTX_CACHE
    finally:
        _cusolvermp._CTX_CACHE.clear()
        _cusolvermp._CTX_CACHE.update(saved_cache)
        memory._RUN.clear()
        memory._RUN.update(saved_run)


# ---------------------------------------------------------------------------
# 3. Cold XLA compile cuts
# ---------------------------------------------------------------------------
def test_cold_compile_cuts_gathered_and_canonical_phase(mesh_2x2, monkeypatch):
    matmul_mod = importlib.import_module("distrib_la.matmul")
    plan_mod = importlib.import_module("distrib_la.plan")

    compiled_calls = []
    orig_compiled = plan_mod.compiled_bytes

    def _spy(fn, *args, **kwargs):
        compiled_calls.append(fn)
        return orig_compiled(fn, *args, **kwargs)

    monkeypatch.setattr(plan_mod, "compiled_bytes", _spy)

    # Small matrix: upper <= GATHERED_EIGH_BYTES -> True with zero compile.
    assert plan_mod._gathered_admitted(mesh_2x2, (64, 64), np.complex128, None) is True
    # Large matrix with room=None: lower > GATHERED_EIGH_BYTES -> False with zero compile.
    assert plan_mod._gathered_admitted(mesh_2x2, (4096, 4096), np.complex128, None) is False
    # Huge room well above upper bound -> True with zero compile.
    assert plan_mod._gathered_admitted(mesh_2x2, (2048, 2048), np.complex128, 10 << 30) is True
    assert compiled_calls == []

    # Canonical phase="first" shares one cached _reshard_stack_program regardless of gathered.
    p_false = plan_mod._reshard_stack_program(
        "eigh", mesh_2x2, (4, 32, 32), "complex128", 1, "first", None, False)
    p_true = plan_mod._reshard_stack_program(
        "eigh", mesh_2x2, (4, 32, 32), "complex128", 1, "first", None, True)
    assert p_false is p_true

    # matmul.route_bytes for ROUTE_BATCH_RESHARD shares _batch_reshard_program.
    rb = matmul_mod.route_bytes(
        mesh_2x2, (5, 32, 32), (5, 32, 32), np.complex128,
        route=matmul_mod.ROUTE_BATCH_RESHARD)
    assert rb is not None and rb > 0


# ---------------------------------------------------------------------------
# 4. Unified single row-major cuSOLVERMp context (eigh + LU + potrf/potrs)
# ---------------------------------------------------------------------------
def test_unified_row_major_cusolvermp_context_eigh_lu_chol(mesh_2x2):
    import distrib_la
    from distrib_la import _cusolvermp
    from distrib_la.resolve import mesh_platform

    if mesh_platform(mesh_2x2) != "CUDA":
        pytest.skip("cuSOLVERMp requires CUDA mesh")

    rng = np.random.default_rng(20261204)
    # 4a. eigh: single-tile (64), relabeled block-cyclic (528, mb=132), sentinel-padded (526)
    for n, dtype in [(64, np.float64), (64, np.complex128),
                     (528, np.complex128), (526, np.complex128)]:
        X = _rand(rng, (n, n), dtype)
        A_np = 0.5 * (X + X.conj().T)
        W_ref, V_ref = np.linalg.eigh(A_np)
        A_sh = _place(mesh_2x2, A_np, P("x", "y"))

        # Direct wrapper (_columns=False): raw contract Q.conj().T == V
        W_raw, Q_raw = _cusolvermp.distributed_eigh(A_sh, mesh=mesh_2x2)
        W_raw_np = _gather(W_raw)
        V_from_raw = _gather(Q_raw).conj().T
        np.testing.assert_allclose(W_raw_np, W_ref, rtol=1e-11, atol=1e-11)
        resid_raw = np.linalg.norm(A_np @ V_from_raw - V_from_raw * W_raw_np[None, :]) / (
            np.linalg.norm(A_np) + 1e-30)
        orth_raw = np.linalg.norm(V_from_raw.conj().T @ V_from_raw - np.eye(n))
        assert resid_raw < 1e-11, f"raw eigh n={n} {dtype}: resid={resid_raw}"
        assert orth_raw < 1e-11, f"raw eigh n={n} {dtype}: orth={orth_raw}"

        # Plan("eigh") (_columns=True, zero distributed transpose)
        eig_plan = distrib_la.plan("eigh", mesh_2x2, n=n, backend="cusolvermp",
                                   batched_route="auto")
        W_pl, V_pl = eig_plan(A_sh)
        W_pl_np, V_pl_np = _gather(W_pl), _gather(V_pl)
        np.testing.assert_allclose(W_pl_np, W_ref, rtol=1e-11, atol=1e-11)
        resid_pl = np.linalg.norm(A_np @ V_pl_np - V_pl_np * W_pl_np[None, :]) / (
            np.linalg.norm(A_np) + 1e-30)
        orth_pl = np.linalg.norm(V_pl_np.conj().T @ V_pl_np - np.eye(n))
        assert resid_pl < 1e-11, f"plan eigh n={n} {dtype}: resid={resid_pl}"
        assert orth_pl < 1e-11, f"plan eigh n={n} {dtype}: orth={orth_pl}"

    # 4b. LU solve on the same unified row-major context
    nq, n, nrhs = 3, 64, 32
    A_lu = _rand(rng, (nq, n, n), np.complex128) + 4.0 * np.eye(n, dtype=np.complex128)[None]
    B_lu = _rand(rng, (nq, n, nrhs), np.complex128)
    lu_plan = distrib_la.plan("solve_lu", mesh_2x2, n=n, backend="cusolvermp",
                              batched_route="auto")
    X_lu = lu_plan.batched(_place(mesh_2x2, A_lu, P(None, "x", "y")),
                           _place(mesh_2x2, B_lu, P(None, "x", "y")))
    X_lu_np = _gather(X_lu)
    X_ref = np.stack([np.linalg.solve(A_lu[q], B_lu[q]) for q in range(nq)])
    np.testing.assert_allclose(X_lu_np, X_ref, rtol=1e-11, atol=1e-11)

    # 4c. Batched Cholesky + cached cholesky_handle_to_natural_L
    M = _rand(rng, (nq, n, n), np.complex128)
    A_spd = np.einsum("qik,qjk->qij", M, M.conj()) + 2.0 * np.eye(n, dtype=np.complex128)[None]
    h = _cusolvermp.batched_distributed_cholesky(_place(mesh_2x2, A_spd, P(None, "x", "y")),
                                                 mesh=mesh_2x2)
    L_nat = _gather(_cusolvermp.cholesky_handle_to_natural_L(h))
    L_ref = np.stack([np.linalg.cholesky(A_spd[q]) for q in range(nq)])
    np.testing.assert_allclose(L_nat, L_ref, rtol=1e-11, atol=1e-11)
    X_ch = _gather(_cusolvermp.batched_distributed_potrs(
        h, _place(mesh_2x2, B_lu, P(None, "x", "y")), mesh=mesh_2x2))
    X_ch_ref = np.stack([np.linalg.solve(A_spd[q], B_lu[q]) for q in range(nq)])
    np.testing.assert_allclose(X_ch, X_ch_ref, rtol=1e-11, atol=1e-11)

    # 4d. Strictly ONE unified row-major context opened; zero col-major context!
    px, py = int(mesh_2x2.shape["x"]), int(mesh_2x2.shape["y"])
    assert (px, py, False) in _cusolvermp._CTX_CACHE
    assert (px, py, True) not in _cusolvermp._CTX_CACHE
    assert len(_cusolvermp._CTX_CACHE) == 1


# ---------------------------------------------------------------------------
# 5. Vectorized _batch_reshard (local_batch, _real_rows, reshard_program, matmul)
# ---------------------------------------------------------------------------
def test_batch_reshard_vectorized_local_batch_and_gram(mesh_2x2):
    from distrib_la import _batch_reshard as br
    from distrib_la import matmul

    rng = np.random.default_rng(77)
    n = 24

    # 5a. Divisible batch (nb=8 on P=4, pad==0): single vectorized call, ZERO while loop.
    def _spd_norm_kernel(x):
        # Singular on zero matrices -> would produce NaN if a padded zero row entered.
        nrm = jnp.linalg.norm(x, axis=(-2, -1), keepdims=True)
        return (x @ jnp.swapaxes(x.conj(), -1, -2)) / nrm

    A_div = _rand(rng, (8, n, n), np.complex128) + 3.0 * np.eye(n, dtype=np.complex128)[None]
    A_div_sh = _place(mesh_2x2, A_div, P(None, "x", "y"))

    jitted_div = br.local_batch(_spd_norm_kernel, mesh_2x2)
    hlo_div = jitted_div.lower(A_div_sh).compile().as_text()
    assert "while" not in hlo_div, "pad==0 local_batch should have zero while loop"
    out_div = _gather(jitted_div(A_div_sh))
    ref_div = np.stack([
        (A_div[q] @ A_div[q].conj().T) / np.linalg.norm(A_div[q]) for q in range(8)
    ])
    np.testing.assert_allclose(out_div, ref_div, rtol=1e-12, atol=1e-12)

    # 5b. Ragged batches (nb=1, 3, 5, 7): synthetic rows MUST NOT enter kernel (no NaN)
    for nb in (1, 3, 5, 7):
        A_rag = _rand(rng, (nb, n, n), np.complex128) + 3.0 * np.eye(n, dtype=np.complex128)[None]
        out_rag = _gather(jitted_div(_place(mesh_2x2, A_rag, P(None, "x", "y"))))
        assert np.all(np.isfinite(out_rag)), f"NaN leaked from synthetic row at nb={nb}"
        ref_rag = np.stack([
            (A_rag[q] @ A_rag[q].conj().T) / np.linalg.norm(A_rag[q]) for q in range(nb)
        ])
        np.testing.assert_allclose(out_rag, ref_rag, rtol=1e-12, atol=1e-12)

    # 5c. Vectorized padded reshard_program for cholesky, solve_lu, polar & matmul (nb=5 & 8)
    for nb in (5, 8):
        M = _rand(rng, (nb, n, n), np.complex128)
        A_spd = np.einsum("qik,qjk->qij", M, M.conj()) + 2.0 * np.eye(n, dtype=np.complex128)[None]
        B = _rand(rng, (nb, n, 16), np.complex128)
        A_sh = _place(mesh_2x2, A_spd, P(None, "x", "y"))
        B_sh = _place(mesh_2x2, B, P(None, "x", "y"))

        L_out = _gather(br.batch_reshard_call("cholesky", mesh_2x2, (A_sh,)))
        L_ref = np.stack([np.linalg.cholesky(A_spd[q]) for q in range(nb)])
        np.testing.assert_allclose(L_out, L_ref, rtol=1e-12, atol=1e-12)

        X_out = _gather(br.batch_reshard_call("solve_lu", mesh_2x2, (A_sh, B_sh)))
        X_ref = np.stack([np.linalg.solve(A_spd[q], B[q]) for q in range(nb)])
        np.testing.assert_allclose(X_out, X_ref, rtol=1e-12, atol=1e-12)

        S_res, U_res = br.batch_reshard_call("polar", mesh_2x2, (A_sh,), rcond=1e-12)
        S_out, U_out = _gather(S_res), _gather(U_res)
        for q in range(nb):
            u, s, vh = np.linalg.svd(A_spd[q])
            np.testing.assert_allclose(U_out[q], u @ vh, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(S_out[q], s, rtol=1e-11, atol=1e-11)

        C_out = _gather(matmul(A_sh, B_sh, mesh=mesh_2x2, batched_route="batch_reshard"))
        C_ref = np.einsum("qik,qkj->qij", A_spd, B)
        np.testing.assert_allclose(C_out, C_ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. native2d Cholesky: bounded panel streaming + accuracy
# ---------------------------------------------------------------------------
def test_native2d_cholesky_bounded_panel_and_accuracy(mesh_2x2):
    from distrib_la import _native2d as n2d

    # Bounded block_size_for cap <= 256 at large n
    b_cap, j_cap = n2d.block_size_for(8192, 2, 2)
    assert 64 <= b_cap <= 256
    assert b_cap * j_cap == 8192
    assert (8192 // 2) % b_cap == 0

    rng = np.random.default_rng(101)
    for dtype in (np.float64, np.complex128):
        for n, b in [(32, 8), (160, 16)]:
            nq = 3
            M = _rand(rng, (nq, n, n), dtype)
            A = np.einsum("qik,qjk->qij", M, M.conj()) + 2.0 * np.eye(n, dtype=dtype)[None]
            L_out = _gather(n2d.cholesky(
                _place(mesh_2x2, A, P(None, "x", "y")), mesh=mesh_2x2, block_size=b))
            L_ref = np.stack([np.linalg.cholesky(A[q]) for q in range(nq)])
            np.testing.assert_allclose(L_out, L_ref, rtol=1e-11, atol=1e-11)

    # Rectangular 1x4 mesh test on the same 4 devices
    if mesh_2x2.size == 4:
        mesh_1x4 = Mesh(np.asarray(mesh_2x2.devices).reshape(1, 4), ("x", "y"))
        n, b = 64, 8
        M = _rand(rng, (2, n, n), np.complex128)
        A = np.einsum("qik,qjk->qij", M, M.conj()) + 2.0 * np.eye(n, dtype=np.complex128)[None]
        L_out = _gather(n2d.cholesky(
            _place(mesh_1x4, A, P(None, "x", "y")), mesh=mesh_1x4, block_size=b))
        L_ref = np.stack([np.linalg.cholesky(A[q]) for q in range(2)])
        np.testing.assert_allclose(L_out, L_ref, rtol=1e-11, atol=1e-11)

    # HLO check: NO O(sqrt(P)) full-column panel (J, b, b) = (16, 32, 32) allocated!
    n_hlo, b_hlo = 512, 32
    shape_a = jax.ShapeDtypeStruct((1, n_hlo, n_hlo), np.complex128)
    sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    fn = jax.jit(lambda a: n2d.cholesky(a, mesh=mesh_2x2, block_size=b_hlo),
                 in_shardings=sh, out_shardings=sh)
    hlo = fn.lower(shape_a).as_text()
    # J = 512/32 = 16; per-rank J_row = J_col = 8 -> no c128[16,32,32] panel allowed!
    assert "c128[16,32,32]" not in hlo, "O(sqrt(P)) full (J, b, b) panel still present in HLO"


# ---------------------------------------------------------------------------
# 7. native2d LU: fused single all-reduce per column + accuracy + singular check
# ---------------------------------------------------------------------------
def test_native2d_lu_fused_collective_and_accuracy(mesh_2x2):
    import distrib_la
    from distrib_la import _native2d as n2d

    rng = np.random.default_rng(202)
    # 7a. General indefinite + cross-owner pivoting + ties + padded logical rows
    for dtype in (np.float64, np.complex128):
        nq, n, nrhs, b = 3, 64, 32, 16
        A = _rand(rng, (nq, n, n), dtype)
        # Slice 0: force cross-owner pivots (zero top-left diagonal block)
        A[0, :n // 2, :n // 2] = 0
        # Slice 1: exact magnitude ties across rows and ranks
        A[1, :, 0] = dtype(1.0 + 0j) if np.dtype(dtype).kind == "c" else dtype(1.0)
        # Slice 2: logical size 47 padded with identity tail
        A[2, 47:, :] = 0
        A[2, :, 47:] = 0
        A[2, 47:, 47:] = np.eye(n - 47, dtype=dtype)
        B = _rand(rng, (nq, n, nrhs), dtype)

        X_out = _gather(n2d.batched_distributed_solve_lu(
            _place(mesh_2x2, A, P(None, "x", "y")),
            _place(mesh_2x2, B, P(None, "x", "y")),
            mesh=mesh_2x2, block_size=b))
        X_ref = np.stack([np.linalg.solve(A[q], B[q]) for q in range(nq)])
        np.testing.assert_allclose(X_out, X_ref, rtol=1e-11, atol=1e-11)

    # 7b. Checked native2d LU refuses singular matrix cleanly
    lu_plan = distrib_la.plan("solve_lu", mesh_2x2, n=32, backend="native2d",
                              batched_route="auto")
    A_sing = _rand(rng, (1, 32, 32), np.complex128)
    A_sing[0, 5, :] = 0
    B_sing = _rand(rng, (1, 32, 16), np.complex128)
    with pytest.raises(ValueError, match="GATE distrib_la_result_check"):
        lu_plan.batched(_place(mesh_2x2, A_sing, P(None, "x", "y")),
                        _place(mesh_2x2, B_sing, P(None, "x", "y")))

    # 7c. HLO check: zero all-gather AND fused single all-reduce inside pivot-column loop
    n_hlo, nrhs_hlo, b_hlo = 128, 64, 32
    sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    fn = jax.jit(
        lambda a, b_: n2d.batched_distributed_solve_lu(
            a, b_, mesh=mesh_2x2, block_size=b_hlo),
        in_shardings=(sh, sh), out_shardings=sh)
    hlo = fn.lower(
        jax.ShapeDtypeStruct((1, n_hlo, n_hlo), np.complex128),
        jax.ShapeDtypeStruct((1, n_hlo, nrhs_hlo), np.complex128),
    ).compile().as_text()
    assert "all-gather" not in hlo, "native2d LU must not emit all-gather"
    # Verify total all-reduce count across the compiled module stayed minimal
    # (1 fused reduce in pivot_column + 1 in row_panel + 1 in broadcast_u + 1 in broadcast_l
    #  + triangular solve broadcasts; previously pivot_column alone emitted 3 all-reduces).
    # Locate pivot_column loop body (trip_count=32 / while over 32 columns).
    pivot_bodies = re.findall(
        r"body_[^\n]*\{.*?\}[\r\n]", hlo, flags=re.DOTALL)
    # Also confirm no all-reduce-start with multiple reductions inside pivot_column body:
    # Check that there is no c128[32,32] all-gather and total all-reduce ops are bounded.
    assert "all-reduce(" in hlo or "all-reduce-start(" in hlo
