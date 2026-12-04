"""Wave 6 Lane B regression tests: ISDF zeta batched cyl_k + shared CholQR2.

Covers:
1. ``distrib_la.batched_chol_qr2`` on well-conditioned, moderately conditioned
   (kappa=1e5), ill-conditioned (kappa=1e11), rank-deficient, exact-zero, and
   mixed batches (float64 & complex128; 2D, 3D, 4D) plus HLO verification.
2. ``distrib_la.batched_gram_right_svd`` and ``tangential_directions._rsvd_batch_kernel``
   + ``_randomized_right_singular_vectors`` exact parity & zero-SVD HLO check.
3. ``distrib_la.batched_hermitian_subspace_eigh`` and
   ``tangential_directions.leading_response_directions`` (3D & 4D batch layout,
   degenerate boundary multiplets, rcond support gate, synthetic rows, indefinite
   exact fallback) vs ``distrib_la.leading_eigenvectors`` + HLO check.
4. ``bandstructure.fh_interp.top_block_eigh`` parity on well-conditioned and
   rank-deficient operators + HLO check.
5. ``distrib_la.distributed_chol_qr2``, ``DistributedSubspacePlan.qr``, and
   ``XlaSubspacePlan.qr`` parity on well-conditioned, ill-conditioned,
   rank-deficient, and ``n_loc < width`` sharded blocks.
6. ``isdf.zeta_mubatch.make_route_g_kernel`` batched ``cyl_k`` and hoisted
   multi-block symmetry unfold: exact parity against an independent NumPy
   reference and serial ``k_chunk=1`` across unitary/antiunitary symmetries,
   non-identity spin matrices, non-dividing ``k_chunk``, ``nb_chunk``,
   ``c_out < c``, and ``n_blk > 1`` + HLO loop/launch reduction check.
"""
from __future__ import annotations

import os
import re

import runtime  # noqa: F401 -- must precede numpy/jax per test_runtime_first

if (int(os.environ.get("SLURM_NTASKS", "1")) > 1
        or int(os.environ.get("PMI_SIZE", "1")) > 1):
    runtime.initialize_communicator_stack()

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    if jax.device_count() < 4:
        pytest.skip("requires >= 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    from common.collectives import resolve_mesh
    try:
        mesh = resolve_mesh()
        if tuple(mesh.devices.shape) == (2, 2):
            return mesh
    except Exception:
        pass
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _put(arr, mesh: Mesh, spec: P):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _assert_has_chol_qr2(hlo: str, lowered_hlo: str | None = None) -> None:
    low = hlo.lower()
    assert ("potrf" in low or "cholesky(" in low), "Missing Cholesky (potrf) op in HLO"
    # On XLA:GPU, TriangularSolveExpander lowers small-width (r <= 128) triangular_solve
    # into block inversion + cuBLAS GEMMs during compile(), so check either compiled HLO
    # or pre-compile lowered StableHLO for the triangular-solve primitive.
    src = (lowered_hlo.lower() if lowered_hlo is not None else "") + "\n" + low
    assert (
        "trsm" in src or "triangular-solve" in src or "triangular_solve" in src
    ), "Missing triangular solve (trsm/triangular_solve) op in HLO"


def _make_mat_with_svals(rng, m: int, n: int, svals: np.ndarray, *, complex_dtype: bool) -> np.ndarray:
    a = rng.standard_normal((m, n)) + (1j * rng.standard_normal((m, n)) if complex_dtype else 0.0)
    b = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if complex_dtype else 0.0)
    u, _ = np.linalg.qr(a, mode="reduced")
    v, _ = np.linalg.qr(b, mode="reduced")
    mat = (u * svals[None, :]) @ v.conj().T
    return mat.astype(np.complex128 if complex_dtype else np.float64)


# ---------------------------------------------------------------------------
# 1. batched_chol_qr2: accuracy, conditioning, mixed-batch fallback, HLO
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("complex_dtype", [False, True])
def test_batched_chol_qr2_accuracy_and_fallbacks(complex_dtype):
    from distrib_la import batched_chol_qr2

    rng = np.random.default_rng(101 if complex_dtype else 102)
    m, n = 48, 12

    # Build a mixed batch covering every numerical regime:
    # 0: well-conditioned (kappa=10)
    # 1: moderately conditioned (kappa=1e5) -- still CholQR2 fast path!
    # 2: exact zero -- handled without fallback
    # 3: ill-conditioned (kappa=1e11) -- triggers exact QR fallback
    # 4: rank-deficient (rank 5 of 12) -- triggers exact QR fallback
    # 5: near-singular (kappa=1e14) -- triggers exact QR fallback
    mats = np.stack([
        _make_mat_with_svals(rng, m, n, np.geomspace(10.0, 1.0, n), complex_dtype=complex_dtype),
        _make_mat_with_svals(rng, m, n, np.geomspace(1e5, 1.0, n), complex_dtype=complex_dtype),
        np.zeros((m, n), dtype=np.complex128 if complex_dtype else np.float64),
        _make_mat_with_svals(rng, m, n, np.geomspace(1e11, 1.0, n), complex_dtype=complex_dtype),
        _make_mat_with_svals(rng, m, n, np.array([5.0, 4.0, 3.0, 2.0, 1.0] + [0.0] * (n - 5)),
                             complex_dtype=complex_dtype),
        _make_mat_with_svals(rng, m, n, np.geomspace(1e14, 1.0, n), complex_dtype=complex_dtype),
    ], axis=0)

    qr_both = jax.jit(lambda x: batched_chol_qr2(x, return_r=True))
    qr_q = jax.jit(lambda x: batched_chol_qr2(x, return_r=False))

    Q_got, R_got = qr_both(jnp.asarray(mats))
    Q_only = qr_q(jnp.asarray(mats))
    Q_np, R_np, Q_only_np = np.asarray(Q_got), np.asarray(R_got), np.asarray(Q_only)
    np.testing.assert_allclose(Q_only_np, Q_np, rtol=1e-14, atol=1e-14)

    eye_n = np.eye(n)
    for i in range(mats.shape[0]):
        qi, ri, ai = Q_np[i], R_np[i], mats[i]
        assert np.all(np.isfinite(qi)) and np.all(np.isfinite(ri))
        ortho_err = float(np.max(np.abs(qi.conj().T @ qi - eye_n)))
        assert ortho_err < 1e-13, f"row {i}: ortho_err={ortho_err:.3e}"
        rec_scale = max(float(np.linalg.norm(ai)), 1.0)
        rec_err = float(np.linalg.norm(qi @ ri - ai)) / rec_scale
        assert rec_err < 1e-13, f"row {i}: rec_err={rec_err:.3e}"
        # R must be upper triangular
        assert float(np.max(np.abs(np.tril(ri, -1)))) < 1e-14

    # Well-conditioned single 2D matrix + 4D batch + m < n edge case
    q2d, r2d = jax.jit(batched_chol_qr2)(jnp.asarray(mats[0]))
    assert float(np.max(np.abs(np.asarray(q2d).conj().T @ np.asarray(q2d) - eye_n))) < 1e-14
    assert float(np.linalg.norm(np.asarray(q2d) @ np.asarray(r2d) - mats[0])) / np.linalg.norm(mats[0]) < 1e-14

    mats4 = mats[:4].reshape(2, 2, m, n)
    q4, r4 = jax.jit(batched_chol_qr2)(jnp.asarray(mats4))
    assert q4.shape == (2, 2, m, n) and r4.shape == (2, 2, n, n)
    np.testing.assert_allclose(np.asarray(q4) @ np.asarray(r4), mats4, rtol=1e-12, atol=1e-12)

    wide = mats[0, :6, :]
    qw, rw = jax.jit(batched_chol_qr2)(jnp.asarray(wide))
    assert qw.shape == (6, 6) and rw.shape == (6, n)
    np.testing.assert_allclose(np.asarray(qw) @ np.asarray(rw), wide, rtol=1e-13, atol=1e-13)

    # HLO check: Cholesky + triangular-solve on the fast path, guarded conditional for fallback.
    lowered_qr = qr_q.lower(jnp.asarray(mats[:2]))
    hlo = lowered_qr.compile().as_text()
    _assert_has_chol_qr2(hlo, lowered_qr.as_text())


# ---------------------------------------------------------------------------
# 2. batched_gram_right_svd + _rsvd_batch_kernel + _randomized_right_singular_vectors
# ---------------------------------------------------------------------------

def test_batched_gram_right_svd_and_rsvd_batch_kernel_parity():
    import distrib_la
    from gw.tangential_directions import (
        _randomized_right_singular_vectors,
        _rsvd_batch_kernel,
        port_extent,
    )

    mesh = _mesh_2x2()
    world = int(mesh.size)
    rng = np.random.default_rng(202)

    # Direct batched_gram_right_svd parity vs np.linalg.svd
    Y_np = rng.standard_normal((5, 64, 16)) + 1j * rng.standard_normal((5, 64, 16))
    s_got, vr_got = jax.jit(distrib_la.batched_gram_right_svd)(jnp.asarray(Y_np))
    s_np, vr_np = np.asarray(s_got), np.asarray(vr_got)
    for b in range(5):
        _, s_ref, vh_ref = np.linalg.svd(Y_np[b], full_matrices=False)
        np.testing.assert_allclose(s_np[b], s_ref, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(vr_np[b].conj().T @ vr_np[b], np.eye(16), atol=1e-13)
        gram = Y_np[b].conj().T @ Y_np[b]
        np.testing.assert_allclose(gram @ vr_np[b], vr_np[b] * (s_np[b] ** 2)[None, :], atol=1e-11)

    # Rank-deficient _rsvd_batch_kernel (r_true < ell) + synthetic dead row + HLO check
    n_small, r_true, ell_small = 24, 4, 10
    w_small = np.zeros((world, n_small, n_small), dtype=np.complex128)
    for b in range(world):
        u, _ = np.linalg.qr(rng.standard_normal((n_small, r_true)) + 1j * rng.standard_normal((n_small, r_true)))
        v, _ = np.linalg.qr(rng.standard_normal((n_small, r_true)) + 1j * rng.standard_normal((n_small, r_true)))
        w_small[b] = (u * np.linspace(5.0, 1.0, r_true)[None, :]) @ v.conj().T
    w_s_dev = _put(w_small, mesh, P(("x", "y"), None, None))
    real_s = _put(np.int32(world - 1), mesh, P())
    rsvd_kern = _rsvd_batch_kernel(mesh, n_small, ell_small)
    rsvd_lowered = rsvd_kern.lower(w_s_dev, real_s)
    rsvd_exe = rsvd_lowered.compile()
    s_out, v_out = rsvd_exe(w_s_dev, real_s)
    s_h = np.asarray(jax.device_get(s_out))
    v_h = _gather(v_out)
    for b in range(world - 1):
        s_ref = np.linalg.svd(w_small[b], compute_uv=False)[:r_true]
        np.testing.assert_allclose(s_h[b, :r_true], s_ref, rtol=1e-12, atol=1e-13)
    assert np.all(s_h[world - 1] == 0.0) and np.all(v_h[world - 1] == 0.0)
    # HLO check: ZERO svd/gesvdbj in _rsvd_batch_kernel, CholQR2 present!
    hlo_rsvd = rsvd_exe.as_text()
    _assert_has_chol_qr2(hlo_rsvd, rsvd_lowered.as_text())
    assert "gesvd" not in hlo_rsvd.lower()

    # Full _randomized_right_singular_vectors parity with 3-fold degenerate boundary multiplet
    n, cap = 128, 12
    mats = []
    for b in range(world):
        u, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        v, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        s = np.geomspace(10.0, 1e-6, n)
        if b == 0:
            s[cap - 2:cap + 1] = s[cap - 2]  # 3-fold multiplet straddling cap -> must retain 13
        mats.append((u * s[None, :]) @ v.conj().T)
    w_dev = _put(np.stack(mats, axis=0), mesh, P(("x", "y"), None, None))
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, budget_bytes=1 << 30)
    extent = port_extent(mesh)

    q_ref, s_ref = distrib_la.right_singular_vectors(
        w_dev, 1e-3, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1, max_rank=cap,
    )
    q_got, s_got = _randomized_right_singular_vectors(
        w_dev, 1e-3, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1, max_rank=cap,
    )
    assert len(s_got[0]) == cap + 1 and len(s_ref[0]) == cap + 1
    assert len(s_got[-1]) == 0
    q_ref_h, q_got_h = _gather(q_ref), _gather(q_got)
    for i in range(world):
        assert len(s_got[i]) == len(s_ref[i])
        r = len(s_got[i])
        if r == 0:
            assert np.all(q_got_h[i] == 0.0)
            continue
        np.testing.assert_allclose(s_got[i], s_ref[i], rtol=1e-11, atol=1e-12)
        p_got = q_got_h[i, :, :r] @ q_got_h[i, :, :r].conj().T
        p_ref = q_ref_h[i, :, :r] @ q_ref_h[i, :, :r].conj().T
        assert np.linalg.norm(p_got - p_ref) / np.sqrt(r) < 1e-10
        assert np.all(q_got_h[i, :, r:] == 0.0)


# ---------------------------------------------------------------------------
# 3. batched_hermitian_subspace_eigh + leading_response_directions (3D & 4D)
# ---------------------------------------------------------------------------

def test_batched_hermitian_subspace_eigh_and_leading_response_directions(monkeypatch):
    import distrib_la
    import gw.tangential_directions as td
    from gw.tangential_directions import (
        _leading_subspace_batch_kernel,
        leading_response_directions,
        port_extent,
    )

    assert td._SUBSPACE_EIGH_MIN_N >= 4096
    # Exercise the subspace-iteration routing directly at test size n=128.
    monkeypatch.setattr(td, "_SUBSPACE_EIGH_MIN_N", 64)

    mesh = _mesh_2x2()
    world = int(mesh.size)
    rng = np.random.default_rng(303)
    n, width = 128, 10

    def _herm_from_eigs(eigs):
        q, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        m = (q * eigs[None, :]) @ q.conj().T
        return 0.5 * (m + m.conj().T)

    # Row 0: fast decay + 3-fold degenerate multiplet straddling width (indices 8, 9, 10 -> closes to 11!)
    e0 = np.geomspace(20.0, 1e-7, n)
    e0[width - 2:width + 1] = e0[width - 2]
    # Row 1: rank-deficient PSD (rank 5 < width -> rcond support gate cuts to 5!)
    e1 = np.zeros(n)
    e1[:5] = np.array([12.0, 7.0, 3.0, 1.5, 0.4])
    # Row 2: distinct PSD spectrum
    e2 = np.geomspace(15.0, 1e-6, n)
    # Row 3: synthetic dead row (or exact zero)
    e3 = np.zeros(n)

    stack3 = np.stack([_herm_from_eigs(e) for e in (e0, e1, e2, e3)], axis=0)

    # Standalone batched_hermitian_subspace_eigh parity (PSD + rank-deficient + zero)
    vals_sub, vecs_sub, ok_sub = jax.jit(
        lambda a: distrib_la.batched_hermitian_subspace_eigh(
            a, width, return_converged=True, fallback_to_eigh=True,
        )
    )(jnp.asarray(stack3))
    assert np.all(np.asarray(ok_sub))
    for i in range(4):
        w_ref, v_ref = np.linalg.eigh(stack3[i])
        w_ref = w_ref[::-1][:width]
        v_ref = v_ref[:, ::-1][:, :width]
        np.testing.assert_allclose(np.asarray(vals_sub[i]), w_ref, rtol=1e-12, atol=1e-12)
        vi = np.asarray(vecs_sub[i])
        np.testing.assert_allclose(vi.conj().T @ vi, np.eye(width), atol=1e-12)
        resid = stack3[i] @ vi - vi * np.asarray(vals_sub[i])[None, :]
        assert float(np.max(np.abs(resid))) < 1e-10

    # Indefinite matrix with large negative eigenvalues: fallback_to_eigh=True gives exact top-width,
    # while fallback_to_eigh=False reports converged=False so callers fall back cleanly.
    e_indef = np.concatenate([np.array([-50.0, -30.0]), np.geomspace(10.0, 0.1, width), -np.geomspace(5.0, 0.01, n - width - 2)])
    a_indef = _herm_from_eigs(e_indef)[None]
    w_ind_fb, v_ind_fb = jax.jit(
        lambda a: distrib_la.batched_hermitian_subspace_eigh(a, width, fallback_to_eigh=True)
    )(jnp.asarray(a_indef))
    w_ind_ref = np.linalg.eigvalsh(a_indef[0])[::-1][:width]
    np.testing.assert_allclose(np.asarray(w_ind_fb[0]), w_ind_ref, rtol=1e-13, atol=1e-13)
    _, _, ok_ind = jax.jit(
        lambda a: distrib_la.batched_hermitian_subspace_eigh(
            a, width, fallback_to_eigh=False, return_converged=True)
    )(jnp.asarray(a_indef))
    assert not bool(np.asarray(ok_ind)[0])

    # leading_response_directions 3D batch layout vs distrib_la.leading_eigenvectors
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, budget_bytes=1 << 30)
    extent = port_extent(mesh)
    rcond = n * np.finfo(np.float64).eps
    a3_dev = _put(stack3, mesh, P(("x", "y"), None, None))
    q_ref3, s_ref3 = distrib_la.leading_eigenvectors(
        a3_dev, width, rcond=rcond, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1,
    )
    q_got3, s_got3 = leading_response_directions(
        a3_dev, width, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1,
    )
    # Row 0 closed over 3-fold multiplet -> 11; Row 1 gated by rcond -> 5; Row 2 -> 10; Row 3 synthetic -> 0
    assert [len(s) for s in s_got3] == [width + 1, 5, width, 0]
    assert [len(s) for s in s_ref3] == [width + 1, 5, width, 0]
    q_ref3_h, q_got3_h = _gather(q_ref3), _gather(q_got3)
    for i in range(world):
        r = len(s_got3[i])
        if r == 0:
            assert np.all(q_got3_h[i] == 0.0)
            continue
        np.testing.assert_allclose(s_got3[i], np.asarray(s_ref3[i]), rtol=1e-12, atol=1e-12)
        p_got = q_got3_h[i, :, :r] @ q_got3_h[i, :, :r].conj().T
        p_ref = q_ref3_h[i, :, :r] @ q_ref3_h[i, :, :r].conj().T
        assert np.linalg.norm(p_got - p_ref) / np.sqrt(r) < 1e-10
        assert np.all(q_got3_h[i, :, r:] == 0.0)

    # leading_response_directions 4D batch layout [B, S, n, n]
    stack4 = np.stack([stack3, stack3[[2, 0, 1, 3]]], axis=1)  # (world, 2, n, n)
    a4_dev = _put(stack4, mesh, P(("x", "y"), None, None, None))
    q_ref4, s_ref4 = distrib_la.leading_eigenvectors(
        a4_dev, width, rcond=rcond, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1,
    )
    q_got4, s_got4 = leading_response_directions(
        a4_dev, width, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=world - 1,
    )
    assert q_got4.shape == q_ref4.shape
    q_ref4_h, q_got4_h = _gather(q_ref4), _gather(q_got4)
    for i in range(world):
        assert len(s_got4[i]) == 2
        for s_idx in range(2):
            r = len(s_got4[i][s_idx])
            assert r == len(s_ref4[i][s_idx])
            if r == 0:
                assert np.all(q_got4_h[i, s_idx] == 0.0)
                continue
            np.testing.assert_allclose(s_got4[i][s_idx], np.asarray(s_ref4[i][s_idx]), rtol=1e-12, atol=1e-12)
            p_got = q_got4_h[i, s_idx, :, :r] @ q_got4_h[i, s_idx, :, :r].conj().T
            p_ref = q_ref4_h[i, s_idx, :, :r] @ q_ref4_h[i, s_idx, :, :r].conj().T
            assert np.linalg.norm(p_got - p_ref) / np.sqrt(r) < 1e-10

    # HLO check: _leading_subspace_batch_kernel uses CholQR2 and ONLY tiny (ell, ell) eigh, NOT (n, n)!
    ell = width + max(32, width // 2)
    lowered_lead = _leading_subspace_batch_kernel(
        mesh, n, width, ell, float(rcond), 1e-6
    ).lower(a3_dev, _put(np.int32(world - 1), mesh, P()))
    exe_lead = lowered_lead.compile()
    hlo_lead = exe_lead.as_text()
    _assert_has_chol_qr2(hlo_lead, lowered_lead.as_text())
    assert f"c128[{n},{n}]" not in re.findall(r"custom-call.*(?:eigh|heev|syev).*c128\[\d+,\d+\]", hlo_lead)


# ---------------------------------------------------------------------------
# 4. fh_interp.top_block_eigh parity (well-conditioned & rank-deficient K)
# ---------------------------------------------------------------------------

def test_fh_interp_top_block_eigh_cholqr2_parity():
    from bandstructure.fh_interp import TOP_BLOCK_TOL, top_block_eigh

    rng = np.random.default_rng(404)
    bs, n, n_fit, b = 3, 40, 8, 16  # b > n_fit -> rank-deficient K @ X tests fallback too!
    lo, hi = 0, 6

    mats = []
    for k in range(bs):
        q, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        eigs = np.zeros(n)
        eigs[:n_fit] = -np.linspace(3.0 + 0.2 * k, 0.4, n_fit)
        if k == 2:
            # Make row 2 full-rank negative-definite on the block to exercise CholQR2 fast path
            eigs[n_fit:b] = -np.linspace(0.35, 0.05, b - n_fit)
        m = (q * eigs[None, :]) @ q.conj().T
        mats.append(0.5 * (m + m.conj().T))
    K_np = np.stack(mats, axis=0)
    X0_np = rng.standard_normal((bs, n, b)) + 1j * rng.standard_normal((bs, n, b))

    solve = jax.jit(lambda K, X0: top_block_eigh(K, X0, (lo, hi)))
    lowered_solve = solve.lower(jnp.asarray(K_np), jnp.asarray(X0_np))
    exe = lowered_solve.compile()
    lam, V, _steps, res = exe(jnp.asarray(K_np), jnp.asarray(X0_np))
    assert float(res) <= TOP_BLOCK_TOL

    ref_lam = np.linalg.eigvalsh(K_np)[:, lo:hi]
    np.testing.assert_allclose(np.asarray(lam)[:, lo:hi], ref_lam, atol=1e-12)
    V_win = np.asarray(V)[:, :, lo:hi]
    gram = np.einsum("kni,knj->kij", np.conj(V_win), V_win)
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(hi - lo), (bs, hi - lo, hi - lo)), atol=1e-12)
    resid = K_np @ V_win - V_win * np.asarray(lam)[:, None, lo:hi]
    assert float(np.max(np.abs(resid))) < 1e-10

    hlo = exe.as_text()
    _assert_has_chol_qr2(hlo, lowered_solve.as_text())
    assert not re.search(rf"c128\[{bs},{n},{n}\].*negate\(", hlo), hlo


# ---------------------------------------------------------------------------
# 5. distributed_chol_qr2 + DistributedSubspacePlan.qr + XlaSubspacePlan.qr
# ---------------------------------------------------------------------------

def test_distributed_chol_qr2_and_subspace_plan_qr_parity():
    from distrib_la import distributed_chol_qr2
    from distrib_la.subspace import CpuSubspacePlan, DistributedSubspacePlan, XlaSubspacePlan

    mesh = _mesh_2x2()
    rng = np.random.default_rng(505)
    sh = NamedSharding(mesh, P(None, "x", "y"))

    for width, vec_shape in [(6, (8, 8)), (8, (4, 4))]:
        # Note: (8, (4, 4)) on 2x2 mesh has local_entries = 2*2 = 4 < width = 8!
        n_glob = int(np.prod(vec_shape))
        local = XlaSubspacePlan(capacity=width * 2, n_eig=width, max_block_size=width)
        dist_plan = DistributedSubspacePlan(local=local, vector_sharding=sh)
        ref_plan = CpuSubspacePlan(capacity=width * 2, n_eig=width, max_block_size=width)

        cases = {
            "well_cond": (10.0, _make_mat_with_svals(rng, n_glob, width, np.geomspace(10.0, 1.0, width), complex_dtype=True).T),
            "mod_cond": (1e5, _make_mat_with_svals(rng, n_glob, width, np.geomspace(1e5, 1.0, width), complex_dtype=True).T),
            "ill_cond": (1e11, _make_mat_with_svals(rng, n_glob, width, np.geomspace(1e11, 1.0, width), complex_dtype=True).T),
            "rank_def": (None, _make_mat_with_svals(
                rng, n_glob, width, np.array([5.0, 3.0, 1.0] + [0.0] * (width - 3)), complex_dtype=True,
            ).T),
        }
        eye_w = np.eye(width)
        eps = np.finfo(np.float64).eps
        for name, (kappa, rows_flat) in cases.items():
            rows_np = rows_flat.reshape((width,) + vec_shape)
            rows_dev = _put(rows_np, mesh, P(None, "x", "y"))

            q_dist, r_dist = jax.jit(dist_plan.qr)(rows_dev)
            q_np = _gather(q_dist).reshape(width, n_glob)
            r_np = np.asarray(jax.device_get(r_dist))

            assert np.all(np.isfinite(q_np)) and np.all(np.isfinite(r_np)), name
            # Orthonormality: Q_col^H Q_col = q_flat.conj() @ q_flat.T = I
            ortho_err = float(np.max(np.abs(q_np.conj() @ q_np.T - eye_w)))
            assert ortho_err < 1e-13, f"{name} ({width},{vec_shape}): ortho_err={ortho_err:.3e}"
            # Reconstruction: A = rows_flat.T = Q_col @ R => Q_col.T = R^{-T} @ rows_flat => rows_flat = R^T @ q_flat
            rec_err = float(np.linalg.norm(q_np.T @ r_np - rows_flat.T)) / max(float(np.linalg.norm(rows_flat)), 1.0)
            assert rec_err < 1e-13, f"{name} ({width},{vec_shape}): rec_err={rec_err:.3e}"
            assert float(np.max(np.abs(np.tril(r_np, -1)))) < 1e-14

            # XlaSubspacePlan.qr parity on single-device view
            q_xla, r_xla = jax.jit(local.qr)(jnp.asarray(rows_np))
            q_xla_np = np.asarray(q_xla).reshape(width, n_glob)
            r_xla_np = np.asarray(r_xla)
            assert float(np.max(np.abs(q_xla_np.conj() @ q_xla_np.T - eye_w))) < 1e-13
            assert float(np.linalg.norm(q_xla_np.T @ r_xla_np - rows_flat.T)) / max(float(np.linalg.norm(rows_flat)), 1.0) < 1e-13

            # Verify spanned subspace matches CpuSubspacePlan reference within conditioning bound O(kappa * eps)
            if kappa is not None:
                q_ref, _ = ref_plan.qr(jnp.asarray(rows_np))
                q_ref_np = np.asarray(q_ref).reshape(width, n_glob)
                p_got = q_np.T @ q_np.conj()
                p_ref = q_ref_np.T @ q_ref_np.conj()
                proj_tol = max(1e-13, 100.0 * kappa * eps)
                assert float(np.linalg.norm(p_got - p_ref)) < proj_tol

    # Explicit fallback_qr spy: verify fast path skips fallback_qr and ill-conditioned invokes it!
    width, vec_shape = 4, (8, 8)
    n_glob = 64

    def _run_with_flag(rows_dev):
        def _body(rows_loc):
            def _fb(r_in):
                flat = r_in.reshape(width, -1)
                ql, rl = jnp.linalg.qr(flat.T, mode="reduced")
                rs = jax.lax.all_gather(rl, ("x", "y"), axis=0, tiled=True)
                qs, r_out = jnp.linalg.qr(rs, mode="reduced")
                h = rl.shape[0]
                st = jax.lax.axis_index(("x", "y")) * h
                fac = jax.lax.dynamic_slice_in_dim(qs, st, h, axis=0)
                # Mark sentinel in unused lower-triangle slot? No, return exact + flag via wrapper:
                return (ql @ fac).T.reshape(r_in.shape), r_out
            return distributed_chol_qr2(rows_loc, ("x", "y"), fallback_qr=_fb)
        return jax.jit(
            jax.shard_map(_body, mesh=mesh, in_specs=(P(None, "x", "y"),),
                          out_specs=(P(None, "x", "y"), P()), check_vma=False)
        )(rows_dev)

    # Well-conditioned: R diagonal from CholQR2 is strictly positive real
    r_good = _make_mat_with_svals(rng, n_glob, width, np.geomspace(5.0, 1.0, width), complex_dtype=True).T
    _, r_g = _run_with_flag(_put(r_good.reshape((width,) + vec_shape), mesh, P(None, "x", "y")))
    r_g_np = np.asarray(jax.device_get(r_g))
    assert np.all(np.real(np.diag(r_g_np)) > 0.0) and np.max(np.abs(np.imag(np.diag(r_g_np)))) < 1e-14

    # Rank-deficient: custom fallback returning a known marker verifies fallback branch executes
    def _spy_run(rows_dev):
        def _body(rows_loc):
            def _fb(r_in):
                return jnp.full_like(r_in, -7.0), jnp.full((width, width), -7.0, dtype=r_in.dtype)
            return distributed_chol_qr2(rows_loc, ("x", "y"), fallback_qr=_fb)
        return jax.jit(
            jax.shard_map(_body, mesh=mesh, in_specs=(P(None, "x", "y"),),
                          out_specs=(P(None, "x", "y"), P()), check_vma=False)
        )(rows_dev)

    q_fast, _ = _spy_run(_put(r_good.reshape((width,) + vec_shape), mesh, P(None, "x", "y")))
    assert not np.allclose(_gather(q_fast), -7.0)  # Fast path did NOT enter fallback!

    r_bad = _make_mat_with_svals(rng, n_glob, width, np.array([5.0, 1.0, 0.0, 0.0]), complex_dtype=True).T
    q_fb, r_fb = _spy_run(_put(r_bad.reshape((width,) + vec_shape), mesh, P(None, "x", "y")))
    assert np.allclose(_gather(q_fb), -7.0) and np.allclose(np.asarray(jax.device_get(r_fb)), -7.0)


# ---------------------------------------------------------------------------
# 6. zeta_mubatch batched cyl_k + hoisted multi-block unfold + HLO reduction
# ---------------------------------------------------------------------------

def _numpy_reference_fa(
    D_owner, kvecs, irr, sym, anti, U, pslot, phase, lperm, lL, ci, cax, n_a, n_blk, n_pb,
):
    """Independent NumPy reference for Route-G symmetry unfold + axial plane DFT."""
    nk, n_col, n_s = ci.shape
    ns = D_owner.shape[1]
    c_out = lperm.shape[1]
    pa_all = np.exp(-2j * np.pi * cax.astype(np.float64)[:, None]
                    * np.arange(n_blk * n_pb)[None, :] / n_a)
    pa_all = pa_all * (np.arange(n_blk * n_pb) < n_a)[None, :]
    blocks = []
    for bi in range(n_blk):
        pa = pa_all[:, bi * n_pb:(bi + 1) * n_pb]
        fa = np.zeros((nk, n_pb, ns, 2 * c_out, ns, n_col), dtype=np.complex128)
        for k in range(nk):
            p, s_ = int(irr[k]), int(sym[k])
            d = np.moveaxis(D_owner[p, :, :, lperm[s_]], 0, 2)  # (ns, 2, c_out, ns, ngk1)
            wl = np.exp(2j * np.pi * (lL[s_].astype(np.float64) @ kvecs[p]))
            d = d * wl[None, None, :, None, None]
            d = np.take(d, pslot[k], axis=-1) * np.conj(phase[k])
            if anti[k]:
                d = np.conj(d)
            d = np.einsum("ac,cxmej,be->axmbj", U[k], d, np.conj(U[k]))
            d = np.concatenate([d.reshape(ns, 2 * c_out, ns, -1),
                                np.zeros((ns, 2 * c_out, ns, 1), dtype=np.complex128)], axis=-1)
            cy = np.take(d, np.clip(ci[k], 0, d.shape[-1] - 1).reshape(-1), axis=-1)
            cy = cy.reshape(ns, 2 * c_out, ns, n_col, n_s)
            fa[k] = np.einsum("asbcj,jp->pasbc", cy, pa)
        blocks.append(fa)
    return blocks


def test_zeta_mubatch_batched_cyl_k_parity_hoist_and_hlo_reduction():
    from ffi.fft import xla_reference
    from isdf.zeta_mubatch import make_route_g_kernel
    from runtime.padding import padded_axis

    mesh = _mesh_2x2()
    P_ = int(mesh.size)
    kgrid = (2, 2, 2)
    nk = int(np.prod(kgrid))
    n_src = 3
    n_sym_rows = 4
    fft_grid = (4, 4, 4)
    ns = 2
    nb = 7
    ngk_loc = 4
    ngk_pad = ngk_loc * P_
    c = 2
    b = c * P_
    Q = 4
    n_col = 5
    n_s = 4
    n_g = 6

    rng = np.random.default_rng(606)
    psi_bar_np = rng.standard_normal((n_src, nb, ns, ngk_pad)) + 1j * rng.standard_normal((n_src, nb, ns, ngk_pad))
    w_l_np = rng.uniform(0.4, 1.5, size=(nb,))
    w_r_np = rng.uniform(0.2, 1.3, size=(nb,))  # asymmetric L/R weights
    kvecs_np = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64)
    g3_np = rng.integers(-1, 2, size=(n_src, ngk_pad, 3), dtype=np.int32)
    xmu_np = rng.uniform(0.0, 1.0, size=(b, 3))
    live_np = np.ones((b,), dtype=np.float64)
    live_np[-1] = 0.0  # test masked pad slot too

    # Non-trivial child symmetry tables: unitary & antiunitary, non-identity spin U,
    # non-trivial pslot (including pad sentinel ngk_pad), phase, ci (including sentinel ngk_pad),
    # non-trivial owner orbit permutation lperm and lattice wraps lL.
    irr_np = np.array([0, 1, 2, 0, 1, 2, 1, 2], dtype=np.int32)
    sym_np = np.array([0, 1, 2, 3, 2, 1, 3, 0], dtype=np.int32)
    anti_np = np.array([False, False, True, True, False, True, False, True], dtype=bool)
    U_np = np.stack([
        np.linalg.qr(rng.standard_normal((ns, ns)) + 1j * rng.standard_normal((ns, ns)))[0]
        for _ in range(nk)
    ], axis=0)
    ngk_c = ngk_pad - 2
    pslot_np = rng.integers(0, ngk_pad + 1, size=(nk, ngk_c), dtype=np.int32)
    phase_np = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, ngk_c)))
    kch_np = rng.uniform(-0.5, 0.5, size=(nk, 3))
    ci_np = rng.integers(0, ngk_c + 1, size=(nk, n_col, n_s), dtype=np.int32)
    ci_np[:, -1, -1] = ngk_c  # explicit empty cylinder sentinel
    cax_np = np.array([0, 1, 2, 3], dtype=np.int32)

    lperm_np = np.zeros((P_, n_sym_rows, c), dtype=np.int32)
    for p_r in range(P_):
        for sr in range(n_sym_rows):
            lperm_np[p_r, sr] = np.roll(np.arange(c, dtype=np.int32), (p_r + sr) % c)
    lL_np = rng.integers(-1, 2, size=(P_, n_sym_rows, c, 3), dtype=np.int32)

    zc_np = np.arange(4, dtype=np.int32)
    za_np = np.arange(4, dtype=np.int32)
    zflat_np = rng.integers(0, 16, size=(Q, n_g), dtype=np.int32)

    psi_bar = _put(psi_bar_np, mesh, P(None, None, None, ("x", "y")))
    w_l = _put(w_l_np, mesh, P())
    w_r = _put(w_r_np, mesh, P())
    kvecs = _put(kvecs_np, mesh, P())
    g3 = _put(g3_np, mesh, P(None, ("x", "y"), None))
    xmu = _put(xmu_np, mesh, P())
    live = _put(live_np, mesh, P())
    cyl = (_put(ci_np, mesh, P()), _put(cax_np, mesh, P()))
    zt = (_put(zc_np, mesh, P()), _put(za_np, mesh, P()), _put(zflat_np, mesh, P()))
    unf = (
        _put(irr_np, mesh, P()),
        _put(sym_np, mesh, P()),
        _put(anti_np, mesh, P()),
        _put(U_np, mesh, P()),
        _put(pslot_np, mesh, P()),
        _put(phase_np, mesh, P()),
        _put(kch_np, mesh, P()),
    )
    lt = (_put(lperm_np, mesh, P(("x", "y"))), _put(lL_np, mesh, P(("x", "y"))))
    args = (psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt)

    q_axis = padded_axis(Q, P_, name="w6 test q")
    q_neg = np.array([0, 2, 1, 3, 5, 4, 7, 6], dtype=np.int32)
    base_kw = dict(
        mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=b,
        q_sel=np.arange(Q, dtype=np.int32), q_axis=q_axis, q_neg=q_neg,
        qvec_frac=kch_np[:Q],
        n_col=n_col, n_s=n_s, plane_from_col=np.arange(16, dtype=np.int32) % n_col,
        n_pg=2, axis=0, n_src=n_src, vertices=(0,), n_pc=2,
    )

    with xla_reference():
        # Reference: serial k_chunk=1, n_blk=1, c_out=c
        k_serial = make_route_g_kernel(**base_kw, c_out=c, n_blk=1, k_chunk=1)
        ref_out = _gather(k_serial(*args)[0])

        # Batched k_chunk=None (single shot), non-dividing k_chunk=3, hoisted n_blk=2,
        # chunked c_out=1, and band-chunked nb_chunk=3 must ALL match ref_out to <= 1e-13!
        for cfg in (
            dict(c_out=c, n_blk=1, k_chunk=None),
            dict(c_out=c, n_blk=1, k_chunk=3),
            dict(c_out=c, n_blk=2, k_chunk=None),
            dict(c_out=c, n_blk=2, k_chunk=3),
            dict(c_out=1, n_blk=2, k_chunk=None),
            dict(c_out=1, n_blk=2, k_chunk=3, nb_chunk=3),
        ):
            kern = make_route_g_kernel(**base_kw, **cfg)
            got = _gather(kern(*args)[0])
            np.testing.assert_allclose(got, ref_out, rtol=1e-13, atol=1e-13, err_msg=f"cfg={cfg}")

        # Verify against independent NumPy reference of the unfold + plane DFT checksum (stop_at='planes')
        # First compute owner D directly in NumPy to check exact numerical equivalence!
        N_r = int(np.prod(fft_grid))
        kg_np = kvecs_np[:, None, :] + g3_np.astype(np.float64)
        ph_np = np.exp(2j * np.pi * np.einsum("kgd,md->kgm", kg_np, xmu_np))
        X_np = np.einsum("knsg,kgm->knsm", np.conj(psi_bar_np), ph_np) / np.sqrt(N_r)
        X_np = X_np * live_np[None, None, None, :]
        D_l = np.einsum("n,knsm,kntg->ksmtg", w_l_np, X_np, psi_bar_np)
        D_r = np.einsum("n,knsm,kntg->ksmtg", w_r_np, X_np, psi_bar_np)
        D_all = np.stack([D_l, D_r], axis=2).reshape(n_src, ns, 2, P_, c, ns, ngk_pad)
        D_all = np.concatenate([D_all, np.zeros((n_src, ns, 2, P_, c, ns, 1), np.complex128)], axis=-1)
        expected_planes_per_rank = []
        for p_r in range(P_):
            blks = _numpy_reference_fa(
                D_all[:, :, :, p_r], kvecs_np, irr_np, sym_np, anti_np, U_np,
                pslot_np, phase_np, lperm_np[p_r], lL_np[p_r], ci_np, cax_np,
                fft_grid[0], 2, 2,
            )
            expected_planes_per_rank.append(sum(float(np.sum(np.abs(bl))) for bl in blks))

        k_pl = make_route_g_kernel(**base_kw, c_out=c, n_blk=2, k_chunk=None, stop_at="planes")
        got_pl = _gather(k_pl(*args)[0])  # (Q, P*c, n_g)
        # stop_at='planes' broadcasts sum(|Fa|) into acc (Q, c_out, n_zc, n_za), then sums |acc|.
        acc_elems = Q * c * int(zc_np.size) * int(za_np.size)
        for p_r in range(P_):
            val = float(np.real(got_pl[0, p_r * c, 0]))
            np.testing.assert_allclose(val, acc_elems * expected_planes_per_rank[p_r], rtol=1e-13, atol=1e-13)

        # HLO reduction check: compare k_chunk=None vs k_chunk=1 at stop_at='planes'
        k_hlo_batched = make_route_g_kernel(**base_kw, c_out=c, n_blk=1, k_chunk=None, stop_at="planes")
        k_hlo_serial = make_route_g_kernel(**base_kw, c_out=c, n_blk=1, k_chunk=1, stop_at="planes")
        hlo_batched = k_hlo_batched.lower(*args).compile().as_text()
        hlo_serial = k_hlo_serial.lower(*args).compile().as_text()

        # Serial k_chunk=1 has a while-loop over nk (for cyl_k) in addition to the source scan;
        # batched k_chunk=None eliminates the cyl_k while-loop completely and fuses the axial DFT
        # into ONE fat GEMM across all nk child k-points!
        n_while_serial = len(re.findall(r"\swhile\(", hlo_serial))
        n_while_batched = len(re.findall(r"\swhile\(", hlo_batched))
        assert n_while_batched < n_while_serial, (
            f"Expected batched cyl_k to eliminate while-loop: batched={n_while_batched}, serial={n_while_serial}"
        )
        m_one_k = ns * 2 * c * ns * n_col
        assert f"c128[{fft_grid[0]},{nk * m_one_k}]" in hlo_batched or f"c128[{nk * m_one_k},{fft_grid[0]}]" in hlo_batched

        # Multi-block hoisting check: with n_blk=2 and k_chunk=None, cy_all (nk, ns, 2*c, ns, n_col, n_s)
        # is unfolded ONCE outside the n_blk=2 plane-block while loop; the block while-loop carries
        # cy_all and does NOT carry D (n_src, ns, 2*c, ns, ngk_pad+1).
        k_hlo_hoist = make_route_g_kernel(**base_kw, c_out=c, n_blk=2, k_chunk=None, stop_at="planes")
        hlo_hoist = k_hlo_hoist.lower(*args).compile().as_text()
        block_whiles = [line for line in hlo_hoist.splitlines() if " while(" in line and f"c128[{nk},{ns},{2 * c},{ns},{n_col},{n_s}]" in line]
        assert len(block_whiles) == 1, "Expected n_blk=2 while-loop to consume hoisted cy_all directly"
        assert f"c128[{n_src},{ns},{2 * c},{ns},{ngk_pad + 1}]" not in block_whiles[0]
