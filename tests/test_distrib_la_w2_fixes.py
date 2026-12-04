"""Regression tests for w2 distrib_la / active_gemm / cuSOLVERMp / contract_bands fixes.

Runs under P=4 GPU ``srun`` (2x2 CUDA mesh) via ``pytest tests/test_distrib_la_w2_fixes.py``.
Covers:
1. ``active_gemm_device`` DMMA 64x64 and 32x32 tiles (swizzled SMEM + <=128 regs):
   complex128, float64, conj_b bitwise parity, NaN-poisoned inactive cols, invalid bounds.
2. Dense ``panel_matmul(..., bounds=None)`` routes to ``_prepared_native`` cuBLAS
   (not ``active_gemm_device``) and matches NumPy for F64 & C128 with n_panel >= 3.
3. cuSOLVERMp batched LU (fused ``solve_lu`` + split ``getrf``/``getrs`` one-tile and
   relabeled multi-chunk) and Cholesky (``potrf``/``potrs``): XLA ScratchAllocator
   determinism, batched ``d_infos`` error detection mid-batch (q=1 of 4).
4. ``workspace.local_lu_workspace`` caches ``cusolverDnHandle_t`` (zero ``cusolverDnDestroy``).
5. ``contract_bands_block_reshard`` ``channels='split_reim'`` (face & axis layouts):
   numerical parity against NumPy + real float64 dot lowering (no complex promotion of Re/Im O).
6. ``cyclic_to_block`` zero-padding hybrid exchange (``C < p``, ``C % p == 0``, ``C > p``
   with remainder) + ``pad_with_sentinels`` + live P=4 relabeled ``distributed_eigh``.
"""
import ctypes
import math
from types import SimpleNamespace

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
# 1. active_gemm_device DMMA (64x64 + 32x32 swizzled SMEM, <=128 regs)
# ---------------------------------------------------------------------------
def test_active_gemm_dmma_numerics_and_conj_b(mesh_2x2):
    from distrib_la.resolve import mesh_platform
    if mesh_platform(mesh_2x2) != "CUDA":
        pytest.skip("CUDA-only DMMA kernel test")
    from distrib_la import _active_local_device as dvc
    dvc.require_active_local_device("CUDA")
    dev = jax.local_devices()[0]
    put = lambda x: jax.device_put(jnp.asarray(x), dev)

    # 256x256 -> 64x64 block tile; 156x156 -> 32x32 block tile (useful(32) > useful(64)+0.05)
    for m, k, n in ((256, 73, 256), (156, 45, 156)):
        nq = 4
        bounds = np.array([[0, k], [5, k - 7], [11, 11], [3, 20]], np.int32)
        for dt in (np.complex128, np.float64):
            rng = np.random.default_rng(100 + m + (1 if dt == np.complex128 else 0))
            a0 = _rand(rng, (nq, m, k), dt)
            b0 = _rand(rng, (nq, k, n), dt)
            w0 = _rand(rng, (nq, k), dt)
            c0 = _rand(rng, (nq, m, n), dt)
            # Poison inactive storage with NaN: kernel must never read inactive slices.
            a, b, w = a0.copy(), b0.copy(), w0.copy()
            for q, (lo, hi) in enumerate(bounds):
                dead = np.r_[0:lo, hi:k]
                a[q][:, dead] = np.nan
                b[q][dead] = np.nan
                w[q][dead] = np.nan
            cplx = dt == np.complex128
            alpha = np.complex128(1.25 - 0.5j) if cplx else np.complex128(1.25)
            beta = np.complex128(0.5 + 0.25j) if cplx else np.complex128(0.5)
            ref = np.zeros((nq, m, n), dt)
            a_sc = alpha if cplx else alpha.real
            b_sc = beta if cplx else beta.real
            for q, (lo, hi) in enumerate(bounds):
                ref[q] = a_sc * ((a0[q][:, lo:hi] * w0[q][lo:hi]) @ b0[q][lo:hi]) + b_sc * c0[q]
            got = np.asarray(jax.jit(
                lambda A, B, BD, W, C: dvc.active_local_device(
                    A, B, BD, W, C, alpha=alpha, beta=beta)
            )(put(a), put(b), put(bounds), put(w), put(c0)))
            scale = max(float(np.abs(ref).max()), 1.0)
            assert np.isfinite(got).all()
            assert float(np.abs(got - ref).max()) / scale < 1e-13
            if cplx:
                got_cj = np.asarray(jax.jit(
                    lambda A, B, BD, W, C: dvc.active_local_device(
                        A, B, BD, W, C, alpha=alpha, beta=beta, conj_b=True)
                )(put(a), put(np.conj(b)), put(bounds), put(w), put(c0)))
                assert np.array_equal(got_cj, got)


# ---------------------------------------------------------------------------
# 2. Dense panel_matmul routes to cuBLAS prepared target (not active_gemm_device)
# ---------------------------------------------------------------------------
def test_panel_matmul_dense_uses_cublas_prepared_route(mesh_2x2):
    from distrib_la._panel_matmul import _interleaved_kernel, panel_matmul
    from distrib_la.resolve import mesh_platform
    if mesh_platform(mesh_2x2) != "CUDA":
        pytest.skip("CUDA-only panel_matmul cuBLAS route check")
    px = int(mesh_2x2.shape["x"])
    nq, m, k, n = 4, 32 * px, 48 * px, 32 * px
    # Choose panel_bytes small enough to force n_panel >= 4 (triggers in_place=True).
    for dt in (np.complex128, np.float64):
        rng = np.random.default_rng(202 + (1 if dt == np.complex128 else 0))
        A_np = _rand(rng, (nq, m, k), dt)
        B_np = _rand(rng, (nq, k, n), dt)
        A = _place(mesh_2x2, A_np, P(None, "x", "y"))
        B = _place(mesh_2x2, B_np, P(None, "x", "y"))
        per_col = np.dtype(dt).itemsize * nq * (m // px + n // px)
        panel_bytes = per_col * 2 * px * 4  # width ~ 4 -> n_panel >= 12
        out = panel_matmul(A, B, mesh=mesh_2x2, panel_bytes=panel_bytes)
        got = _gather(out)
        ref = np.matmul(A_np, B_np)
        assert float(np.abs(got - ref).max()) / max(float(np.abs(ref).max()), 1.0) < 1e-12
        if dt == np.complex128:
            width = 4
            hlo = _interleaved_kernel(mesh_2x2, nq, m, k, n, width, False, False, False).lower(A, B).as_text()
            assert "lorrax_cublas_local_prepared_active_range_gemm" in hlo
            assert "lorrax_active_gemm_device" not in hlo


# ---------------------------------------------------------------------------
# 3. cuSOLVERMp batched LU (fused + split) & Cholesky: ScratchAllocator + batched d_infos
# ---------------------------------------------------------------------------
def test_cusolvermp_batched_lu_and_cholesky_scratch_and_infos(mesh_2x2):
    from distrib_la.resolve import mesh_platform
    if mesh_platform(mesh_2x2) != "CUDA" or jax.process_count() != 4:
        pytest.skip("Needs P=4 2x2 CUDA mesh")
    from distrib_la._cusolvermp import (
        batched_distributed_cholesky,
        batched_distributed_getrf,
        batched_distributed_getrs,
        batched_distributed_potrs,
        batched_distributed_solve_lu,
    )
    nq = 4
    # Test both one_tile=True (n=64) and relabeled block-cyclic multi-block (n=640, tile=320 -> mb=160)
    for n, nrhs, one_tile in ((64, 48, True), (640, 640, False)):
        for dt in (np.complex128, np.float64):
            rng = np.random.default_rng(300 + n + (1 if dt == np.complex128 else 0))
            A_np = _rand(rng, (nq, n, n), dt) + (n * 0.25) * np.eye(n, dtype=dt)[None]
            B_np = _rand(rng, (nq, n, nrhs), dt)
            ref = np.linalg.solve(A_np, B_np)
            scale = float(np.linalg.norm(B_np))

            # Repeat twice to prove ScratchAllocator reuse is deterministic across calls.
            for _ in range(2):
                A = _place(mesh_2x2, A_np, P(None, "x", "y"))
                B = _place(mesh_2x2, B_np, P(None, "x", "y"))
                X = _gather(batched_distributed_solve_lu(A, B, mesh=mesh_2x2, one_tile=one_tile))
                assert float(np.linalg.norm(A_np @ X - B_np)) / scale < 1e-12
                assert float(np.linalg.norm(X - ref)) / max(float(np.linalg.norm(ref)), 1.0) < 1e-12

            # Split getrf + getrs
            A = _place(mesh_2x2, A_np, P(None, "x", "y"))
            B = _place(mesh_2x2, B_np, P(None, "x", "y"))
            lu = batched_distributed_getrf(A, mesh=mesh_2x2, one_tile=one_tile)
            X_split = _gather(batched_distributed_getrs(lu, B, mesh=mesh_2x2))
            assert float(np.linalg.norm(A_np @ X_split - B_np)) / scale < 1e-12

    # Batched Cholesky potrf + potrs
    n = 64
    for dt in (np.complex128, np.float64):
        rng = np.random.default_rng(500 + (1 if dt == np.complex128 else 0))
        M = _rand(rng, (nq, n, n), dt)
        H = np.matmul(M, np.conj(np.swapaxes(M, -1, -2))) + 10.0 * np.eye(n, dtype=dt)[None]
        B_np = _rand(rng, (nq, n, n), dt)
        L = batched_distributed_cholesky(_place(mesh_2x2, H, P(None, "x", "y")), mesh=mesh_2x2)
        X = _gather(batched_distributed_potrs(L, _place(mesh_2x2, B_np, P(None, "x", "y")), mesh=mesh_2x2))
        assert float(np.linalg.norm(H @ X - B_np)) / float(np.linalg.norm(B_np)) < 1e-12


def test_cusolvermp_batched_error_detection_mid_batch(mesh_2x2):
    """Mid-batch singular LU / non-PD Cholesky at q=1 of nq=4 is detected on all ranks."""
    from distrib_la.resolve import mesh_platform
    if mesh_platform(mesh_2x2) != "CUDA" or jax.process_count() != 4:
        pytest.skip("Needs P=4 2x2 CUDA mesh")
    from distrib_la._cusolvermp import (
        batched_distributed_cholesky,
        batched_distributed_getrf,
        batched_distributed_solve_lu,
    )
    nq, n = 4, 64
    rng = np.random.default_rng(404)
    A_sing = _rand(rng, (nq, n, n), np.complex128) + 20.0 * np.eye(n, dtype=np.complex128)[None]
    A_sing[1, :, :] = 0.0
    B_sing = _rand(rng, (nq, n, n), np.complex128)
    errs = {}
    for label, fn in (
        ("solve_lu", lambda: batched_distributed_solve_lu(
            _place(mesh_2x2, A_sing, P(None, "x", "y")),
            _place(mesh_2x2, B_sing, P(None, "x", "y")),
            mesh=mesh_2x2, one_tile=True).block_until_ready()),
        ("getrf", lambda: batched_distributed_getrf(
            _place(mesh_2x2, A_sing, P(None, "x", "y")),
            mesh=mesh_2x2, one_tile=True).raw.block_until_ready()),
    ):
        try:
            fn()
            errs[label] = None
        except Exception as exc:
            errs[label] = str(exc)

    M = _rand(rng, (nq, n, n), np.complex128)
    H_bad = np.matmul(M, np.conj(np.swapaxes(M, -1, -2))) + 10.0 * np.eye(n, dtype=np.complex128)[None]
    H_bad[1] = -np.eye(n, dtype=np.complex128)
    try:
        batched_distributed_cholesky(
            _place(mesh_2x2, H_bad, P(None, "x", "y")), mesh=mesh_2x2
        ).raw.block_until_ready()
        errs["potrf"] = None
    except Exception as exc:
        errs["potrf"] = str(exc)

    print(f"[r{jax.process_index()}] mid-batch errs: {errs}", flush=True)
    assert errs["solve_lu"] is not None and "cusolverMpGetrf" in errs["solve_lu"] and "q=1" in errs["solve_lu"]
    assert errs["getrf"] is not None and "cusolverMpGetrf" in errs["getrf"] and "q=1" in errs["getrf"]
    assert errs["potrf"] is not None and "cusolverMpPotrf" in errs["potrf"] and "q=1" in errs["potrf"]


# ---------------------------------------------------------------------------
# 4. workspace.local_lu_workspace caches cusolverDnHandle_t (no cusolverDnDestroy)
# ---------------------------------------------------------------------------
def test_local_lu_workspace_caches_handle_without_destroy(monkeypatch):
    from distrib_la import loader, workspace
    calls = {"create": 0, "destroy": 0, "query": 0}

    def _create(ptr):
        calls["create"] += 1
        ptr._obj.value = 0x1234
        return 0

    def _destroy(handle):
        calls["destroy"] += 1
        return 0

    def _zgetrf(handle, m, n, a, lda, lwork_ptr):
        calls["query"] += 1
        lwork_ptr._obj.value = m * 2
        return 0

    def _dgetrf(handle, m, n, a, lda, lwork_ptr):
        calls["query"] += 1
        lwork_ptr._obj.value = m
        return 0

    fake = SimpleNamespace(
        cusolverDnCreate=_create,
        cusolverDnDestroy=_destroy,
        cusolverDnZgetrf_bufferSize=_zgetrf,
        cusolverDnDgetrf_bufferSize=_dgetrf,
    )
    monkeypatch.setattr(workspace, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(loader, "get_lib", lambda _p: fake)
    workspace.local_lu_workspace.cache_clear()
    try:
        m = object()
        assert workspace.local_lu_workspace(m, 32, np.complex128) == 32 * 2 * 16
        assert workspace.local_lu_workspace(m, 64, np.complex128) == 64 * 2 * 16
        assert workspace.local_lu_workspace(m, 64, np.float64) == 64 * 8
        assert calls["create"] == 1
        assert calls["destroy"] == 0
        assert calls["query"] == 3
    finally:
        workspace._CUSOLVER_DN_HANDLES.pop(id(fake), None)
        workspace.local_lu_workspace.cache_clear()


# ---------------------------------------------------------------------------
# 5. contract_bands split_reim uses float64 DGEMM (no complex promotion of Re/Im O)
# ---------------------------------------------------------------------------
def test_contract_bands_split_reim_float64_lowering_and_parity(mesh_2x2):
    from common.contract_bands import contract_bands_block_reshard
    nk, nb, mu, ns = 2, 8, 12, 2
    rng = np.random.default_rng(606)
    psi_l_np = _rand(rng, (nk, nb, ns, mu), np.complex128)
    psi_r_np = _rand(rng, (nk, ns, mu, nb), np.complex128)
    O_np = _rand(rng, (nk, ns, mu, ns, mu), np.complex128)

    ref_re = np.einsum("kmsu,ksutv,ktvn->kmn", np.conj(psi_l_np), O_np.real, psi_r_np)
    ref_im = np.einsum("kmsu,ksutv,ktvn->kmn", np.conj(psi_l_np), O_np.imag, psi_r_np)

    O = _place(mesh_2x2, O_np, P(None, None, "x", None, "y"))
    for layout, l_spec, r_spec in (
        ("face", P(None, "x", None, "y"), P(None, None, "x", "y")),
        ("axis", P(None, None, None, "x"), P(None, None, "y", None)),
    ):
        proj = contract_bands_block_reshard(
            mesh_2x2, channels="split_reim", layout=layout, face_shape=(nk, nb, mu, ns)
        )
        psi_l = _place(mesh_2x2, psi_l_np, l_spec)
        psi_r = _place(mesh_2x2, psi_r_np, r_spec)
        s_re, s_im = proj(psi_l, O, psi_r)
        got_re, got_im = _gather(s_re), _gather(s_im)
        assert float(np.abs(got_re - ref_re).max()) / float(np.abs(ref_re).max()) < 1e-12
        assert float(np.abs(got_im - ref_im).max()) / float(np.abs(ref_im).max()) < 1e-12

        # Verify HLO lowers the right contraction in f64 (real DGEMM), not complex promotion.
        faces = proj.prepare(psi_l, psi_r)
        acc_fn = jax.jit(lambda f, o: proj.accumulate(f, o))
        hlo = acc_fn.lower(faces, O).as_text()
        assert "dot_general" in hlo and "xf64>" in hlo


# ---------------------------------------------------------------------------
# 6. cyclic_to_block zero-padding hybrid exchange & pad_with_sentinels
# ---------------------------------------------------------------------------
def test_cyclic_to_block_zero_padding_and_padded_eigh(mesh_2x2):
    from distrib_la._cyclic import cyclic_to_block, pad_with_sentinels
    from distrib_la.resolve import mesh_platform

    # Multi-mesh math verification across C < p, C % p == 0, C > p with remainder
    # using a 1-D simulated axis via jax.shard_map on CPU or the live 2x2 mesh.
    for p, C, mb in ((2, 1, 4), (2, 2, 4), (2, 3, 4), (2, 5, 4)):
        n = p * C * mb
        cols = 6
        # Ground-truth global rows: local row c*mb+u on rank a is global row (c*p+a)*mb+u
        Q_global = np.zeros((n, cols), np.float64)
        expected = np.zeros((n, cols), np.float64)
        for a in range(p):
            for c in range(C):
                g = c * p + a
                block = (g * 100 + np.arange(mb)[:, None] * 10 + np.arange(cols)[None, :]).astype(np.float64)
                Q_global[a * C * mb + c * mb : a * C * mb + (c + 1) * mb] = block
                expected[g * mb : (g + 1) * mb] = block

        Q_sh = _place(mesh_2x2, Q_global, P("x", None))
        fn = jax.jit(jax.shard_map(
            lambda q: cyclic_to_block(q, n=n, p=p, mb=mb, axis="x"),
            mesh=mesh_2x2, in_specs=P("x", None), out_specs=P("x", None), check_vma=False,
        ))
        got = _gather(fn(Q_sh))
        assert np.array_equal(got, expected), f"Mismatch for p={p}, C={C}, mb={mb}"

    # Verify C < p on a 4-rank 1D mesh (p=4, C=2 -> 0 all-to-all, pure ppermute, no 2x padding!)
    mesh_4 = Mesh(np.array(jax.devices()).reshape(4), ("x",))
    for C in (1, 2, 3, 4, 5, 7, 8, 9):
        p, mb, cols = 4, 4, 5
        n = p * C * mb
        Q_global = np.zeros((n, cols), np.float64)
        expected = np.zeros((n, cols), np.float64)
        for a in range(p):
            for c in range(C):
                g = c * p + a
                block = (g * 100 + np.arange(mb)[:, None] * 10 + np.arange(cols)[None, :]).astype(np.float64)
                Q_global[a * C * mb + c * mb : a * C * mb + (c + 1) * mb] = block
                expected[g * mb : (g + 1) * mb] = block
        Q_sh = _place(mesh_4, Q_global, P("x", None))
        fn = jax.jit(jax.shard_map(
            lambda q: cyclic_to_block(q, n=n, p=p, mb=mb, axis="x"),
            mesh=mesh_4, in_specs=P("x", None), out_specs=P("x", None), check_vma=False,
        ))
        got = _gather(fn(Q_sh))
        assert np.array_equal(got, expected), f"Mismatch for p=4, C={C}"
        if C < p:
            hlo = fn.lower(Q_sh).as_text()
            assert "all_to_all" not in hlo, f"Unexpected all_to_all padding for C={C} < p={p}"

    # Live CUDA distributed_eigh with sentinel padding + relabeled cyclic_to_block
    if mesh_platform(mesh_2x2) == "CUDA" and jax.process_count() == 4:
        from distrib_la._cusolvermp import distributed_eigh
        # n=526 -> tile=263 (prime > 256) -> padded to side=528 (tile=264, block=132, C=2)
        n = 526
        rng = np.random.default_rng(707)
        M = _rand(rng, (n, n), np.complex128)
        H = M + M.conj().T
        W, Q = distributed_eigh(_place(mesh_2x2, H, P("x", "y")), mesh=mesh_2x2)
        W_np, Q_np = np.asarray(W), _gather(Q)
        V = Q_np.conj().T
        ref_w = np.linalg.eigvalsh(H)
        assert float(np.max(np.abs(W_np - ref_w))) / float(np.max(np.abs(ref_w))) < 1e-12
        assert float(np.linalg.norm(H @ V - V * W_np)) / float(np.linalg.norm(H)) < 1e-12
        assert float(np.linalg.norm(V.conj().T @ V - np.eye(n))) < 1e-12
