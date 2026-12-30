"""``distrib_la.block_inverse``: the inverse by block recursion against ``numpy``."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

import distrib_la                                                  # noqa: E402
from distrib_la import block_cholesky, block_inverse, block_inverse_local  # noqa: E402


def _definite(n, dtype, batch=2, seed=0, decades=5.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch, n, n)) + (1j * rng.standard_normal((batch, n, n))
                                              if np.issubdtype(dtype, np.complexfloating) else 0.0)
    q = np.linalg.qr(x)[0]
    return (q * np.logspace(0.0, -decades, n)) @ np.conj(np.swapaxes(q, -1, -2))


def _near_one(n, batch=2, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch, n, n)) + 1j * rng.standard_normal((batch, n, n))
    return np.eye(n) + 0.8 * x / np.linalg.norm(x, 2, axis=(1, 2))[:, None, None]


def _small(monkeypatch, gather, sweep):
    import sys
    module = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(module, "_GATHER_EXTENT", gather)
    monkeypatch.setattr(module, "_SWEEP_EXTENT", sweep)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n", [52, 60])                            # tiles 26 and 30: odd halves
def test_block_inverse_on_the_mesh(cpu_mesh_2x2, monkeypatch, n, dtype):
    _small(monkeypatch, 16, 5)
    a = _definite(n, dtype)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    got = block_inverse(jax.device_put(jnp.asarray(a), face), mesh=cpu_mesh_2x2)
    assert got.sharding.is_equivalent_to(face, 3) and got.dtype == dtype
    err = np.linalg.norm(a @ np.asarray(got) - np.eye(n), 2, axis=(1, 2))
    assert err.max() < 100 * 1e5 * np.finfo(float).eps, err         # condition number 1e5


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n, gather", [(52, 16), (60, 16), (24, 64)])
def test_block_cholesky_on_the_mesh(cpu_mesh_2x2, monkeypatch, n, gather, dtype):
    """``L L^H = A`` and ``X L = 1``, also where the condition number is 1e10."""
    _small(monkeypatch, gather, 5)
    a = _definite(n, dtype, decades=10.0)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    got = block_cholesky(jax.device_put(jnp.asarray(a), face), mesh=cpu_mesh_2x2)
    assert all(x.sharding.is_equivalent_to(face, 3) and x.dtype == dtype for x in got)
    low, inverse = (np.asarray(x) for x in got)
    np.testing.assert_allclose(low @ np.conj(np.swapaxes(low, 1, 2)), a, atol=1e-13)
    err = np.linalg.norm(inverse @ low - np.eye(n), 2, axis=(1, 2))
    assert err.max() < 1e3 * 1e5 * np.finfo(float).eps, err         # sqrt(cond)
    bad = np.asarray(block_cholesky(jax.device_put(jnp.asarray(-a), face), mesh=cpu_mesh_2x2)[0])
    assert not np.isfinite(bad).all()                               # not definite: NaN


def test_block_inverse_without_symmetry(cpu_mesh_2x2, monkeypatch):
    _small(monkeypatch, 16, 5)
    a = _near_one(44)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    got = np.asarray(block_inverse(jax.device_put(jnp.asarray(a), face), mesh=cpu_mesh_2x2,
                                   hermitian=False))
    np.testing.assert_allclose(got, np.linalg.inv(a), atol=1e-12)


@pytest.mark.parametrize("hermitian", [True, False])
def test_block_inverse_local(monkeypatch, hermitian):
    _small(monkeypatch, 16, 7)
    a = _definite(45, np.complex128) if hermitian else _near_one(45)
    got = np.asarray(jax.jit(lambda t: block_inverse_local(t, hermitian=hermitian))(jnp.asarray(a)))
    np.testing.assert_allclose(got @ a, np.broadcast_to(np.eye(45), a.shape), atol=1e-9)


def test_an_indefinite_matrix_comes_back_as_nan(cpu_mesh_2x2, monkeypatch):
    """The caller tests its final result once instead of every inverse."""
    _small(monkeypatch, 16, 5)
    a = _definite(52, np.complex128, batch=1, decades=1.0)
    a = a - 0.3 * np.eye(52)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    got = np.asarray(block_inverse(jax.device_put(jnp.asarray(a), face), mesh=cpu_mesh_2x2))
    assert not np.isfinite(got).all()


def test_block_inverse_refuses_what_it_cannot_tile(cpu_mesh_2x2):
    with pytest.raises(ValueError, match="GATE block_inverse_shape"):
        distrib_la.block_inverse(jnp.eye(7)[None], mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="GATE block_inverse_shape"):
        distrib_la.block_inverse(jnp.eye(8), mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="GATE block_inverse_shape"):
        distrib_la.block_inverse(jnp.eye(8)[None, None], mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="GATE block_inverse_shape"):
        distrib_la.block_cholesky(jnp.eye(8), mesh=cpu_mesh_2x2)


@pytest.mark.parametrize("hermitian", [True, False])
def test_p1_fast_path_bypasses_distributed_recursion(cpu_mesh_1x1, monkeypatch, hermitian):
    """On a 1x1 mesh with n > _GATHER_EXTENT, block_inverse and block_cholesky run locally."""
    import sys
    module = sys.modules["distrib_la.block_inverse"]
    _small(monkeypatch, 8, 7)

    def _forbid(*args, **kwargs):
        raise AssertionError("panel_matmul must not be called on a 1x1 mesh")
    monkeypatch.setattr(module, "panel_matmul", _forbid)

    n = 24
    a = _definite(n, np.complex128, batch=2, decades=5.0) if hermitian else _near_one(n, batch=2)
    face = NamedSharding(cpu_mesh_1x1, P(None, "x", "y"))
    a_dev = jax.device_put(jnp.asarray(a), face)
    inv = block_inverse(a_dev, mesh=cpu_mesh_1x1, hermitian=hermitian)
    assert inv.sharding.is_equivalent_to(face, 3)
    np.testing.assert_allclose(a @ np.asarray(inv), np.broadcast_to(np.eye(n), a.shape), atol=1e-9)
    if hermitian:
        low, low_inv = block_cholesky(a_dev, mesh=cpu_mesh_1x1)
        assert low.sharding.is_equivalent_to(face, 3) and low_inv.sharding.is_equivalent_to(face, 3)
        np.testing.assert_allclose(
            np.asarray(low) @ np.conj(np.swapaxes(np.asarray(low), 1, 2)), a, atol=1e-12)
        np.testing.assert_allclose(
            np.asarray(low_inv) @ np.asarray(low), np.broadcast_to(np.eye(n), a.shape), atol=1e-9)


@pytest.mark.parametrize("hermitian", [True, False])
def test_gathered_batch_chunking_handles_non_multiple_batches(cpu_mesh_2x2, monkeypatch, hermitian):
    """_on_gathered chunks axis 0 inside lax.scan when b * n^2 * itemsize exceeds the cap."""
    import sys
    module = sys.modules["distrib_la.block_inverse"]
    _small(monkeypatch, 64, 7)
    n, batch = 12, 5                                                # b=5 with b_chunk=2 -> 3 chunks
    itemsize = np.dtype(np.complex128).itemsize
    monkeypatch.setattr(module, "_GATHER_CHUNK_BYTES", 2 * n * n * itemsize)
    a = (_definite(n, np.complex128, batch=batch, decades=4.0) if hermitian
         else _near_one(n, batch=batch))
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    a_dev = jax.device_put(jnp.asarray(a), face)
    inv = np.asarray(block_inverse(a_dev, mesh=cpu_mesh_2x2, hermitian=hermitian))
    np.testing.assert_allclose(inv, np.linalg.inv(a), atol=1e-10)
    if hermitian:
        low, low_inv = (np.asarray(x) for x in block_cholesky(a_dev, mesh=cpu_mesh_2x2))
        np.testing.assert_allclose(low @ np.conj(np.swapaxes(low, 1, 2)), a, atol=1e-12)
        np.testing.assert_allclose(low_inv @ low, np.broadcast_to(np.eye(n), a.shape), atol=1e-10)


def test_block_cholesky_x21_refinement_at_cond_1e8(cpu_mesh_2x2, monkeypatch):
    """Recursive block_cholesky keeps ||L^-1 L - I|| at O(eps * sqrt(cond)), not O(eps * cond)."""
    _small(monkeypatch, 12, 5)
    n = 52
    a = _definite(n, np.complex128, batch=2, seed=7, decades=8.0)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    low, low_inv = (np.asarray(x) for x in block_cholesky(
        jax.device_put(jnp.asarray(a), face), mesh=cpu_mesh_2x2))
    np.testing.assert_allclose(low @ np.conj(np.swapaxes(low, 1, 2)), a, atol=1e-13)
    err = np.linalg.norm(low_inv @ low - np.eye(n), 2, axis=(1, 2))
    eps = np.finfo(float).eps
    # sqrt(1e8) = 1e4; bound well below eps * cond (1e8 * eps ~ 2.2e-8).
    assert err.max() < 200.0 * 1e4 * eps, err


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n, gather", [(52, 16), (60, 12), (24, 64)])
def test_block_cholesky_factor_tri_solve_cho_solve_and_hpd_check(
    cpu_mesh_2x2, monkeypatch, n, gather, dtype
):
    """Blocked 2D Cholesky factor, N/C triangular solves, cho_solve, and hpd_check."""
    from distrib_la import (
        block_cholesky_factor, block_cho_solve, block_hpd_check, block_tri_solve,
    )
    _small(monkeypatch, gather, 5)
    rng = np.random.default_rng(17 + n)
    batch = 3
    a = _definite(n, dtype, batch=batch, seed=11, decades=8.0)
    k_rhs = n - 4
    rhs = rng.standard_normal((batch, n, k_rhs)) + (
        1j * rng.standard_normal((batch, n, k_rhs)) if dtype == np.complex128 else 0.0
    )
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    a_d = jax.device_put(jnp.asarray(a), face)
    rhs_d = jax.device_put(jnp.asarray(rhs), face)

    # 1. block_hpd_check: per-row HPD certificate with mixed HPD / indefinite batch.
    assert np.all(np.asarray(block_hpd_check(a_d, mesh=cpu_mesh_2x2)))
    mixed = a.copy()
    mixed[1] = -mixed[1]
    mixed_d = jax.device_put(jnp.asarray(mixed), face)
    flags = np.asarray(block_hpd_check(mixed_d, mesh=cpu_mesh_2x2))
    np.testing.assert_array_equal(flags, np.array([True, False, True]))

    # 2. block_cholesky_factor + block_tri_solve(N / C) + block_cho_solve.
    low_d = block_cholesky_factor(a_d, mesh=cpu_mesh_2x2)
    low = np.asarray(low_d)
    assert low_d.sharding.is_equivalent_to(face, 3) and low_d.dtype == dtype
    np.testing.assert_allclose(low @ np.conj(np.swapaxes(low, 1, 2)), a, atol=1e-13)

    y_d = block_tri_solve(low_d, rhs_d, mesh=cpu_mesh_2x2, trans="N")
    x_d = block_tri_solve(low_d, y_d, mesh=cpu_mesh_2x2, trans="C")
    x_cho_d = block_cho_solve(a_d, rhs_d, mesh=cpu_mesh_2x2)
    # Two routes to the same x at condition 1e8: they agree to eps * cond = 2e-8 of the solution's
    # size, not of each element's (the smallest ones are 1e-5 of the largest).
    x_ref = np.asarray(x_cho_d)
    assert np.all(np.abs(np.asarray(x_d) - x_ref).max(axis=(1, 2)) < 1e-7 * np.abs(x_ref).max(axis=(1, 2)))
    res = (np.linalg.norm(a @ np.asarray(x_cho_d) - rhs, 2, axis=(1, 2))
           / np.linalg.norm(rhs, 2, axis=(1, 2)))
    assert res.max() < 5e-7, res

    # 3. Non-HPD row isolation: row 1 becomes NaN, rows 0 and 2 stay finite and accurate.
    mixed_sol = np.asarray(block_cho_solve(mixed_d, rhs_d, mesh=cpu_mesh_2x2))
    assert not np.isfinite(mixed_sol[1]).all()
    assert np.isfinite(mixed_sol[0]).all() and np.isfinite(mixed_sol[2]).all()
    np.testing.assert_allclose(mixed_sol[0], np.asarray(x_cho_d)[0], atol=1e-10)
    np.testing.assert_allclose(mixed_sol[2], np.asarray(x_cho_d)[2], atol=1e-10)


def test_recursive_2x2_multi_level_odd_even_rect_rhs_cond1e9_and_hlo(cpu_mesh_2x2, cpu_mesh_1x1, monkeypatch):
    """Multi-level 2x2 block-cyclic recursion on even & odd tile extents, square & rectangular RHS,
    fused 1- & 2-RHS block_cho_solve_fwd (return_factor=True/False), P=4 vs P=1 parity,
    cond=1e9 QDWH-like accuracy, column-chunked x-only leaf gather, and non-HPD batch isolation."""
    import sys
    from distrib_la import (
        block_cholesky, block_cholesky_factor, block_cho_solve, block_cho_solve_fwd,
        block_hpd_check, block_inverse, block_tri_solve,
    )
    module = sys.modules["distrib_la.block_inverse"]
    face2 = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    face1 = NamedSharding(cpu_mesh_1x1, P(None, "x", "y"))

    # 1. Multi-level recursion on odd (n=10 -> m=5 -> 2,3; n=12 -> m=6 -> 3 -> 1,2) and n=28,
    #    both float64 and complex128, with square, wide (k=2*n), and narrow (k=n//2 or 4) RHS.
    _small(monkeypatch, 4, 5)
    for dtype in (np.float64, np.complex128):
        for n, k_list in ((10, (10, 4, 20)), (12, (12, 6, 24))):
            rng = np.random.default_rng(200 + n + (1 if dtype == np.complex128 else 0))
            a = _definite(n, dtype, batch=2, seed=31 + n, decades=5.0)
            a_d = jax.device_put(jnp.asarray(a), face2)
            a_1 = jax.device_put(jnp.asarray(a), face1)

            # Inverse & Cholesky pair
            inv_d = np.asarray(block_inverse(a_d, mesh=cpu_mesh_2x2, hermitian=True))
            assert np.linalg.norm(a @ inv_d - np.eye(n), 2, axis=(1, 2)).max() < 1e-8
            low_d, low_inv_d = block_cholesky(a_d, mesh=cpu_mesh_2x2)
            low, low_inv = np.asarray(low_d), np.asarray(low_inv_d)
            np.testing.assert_allclose(low @ np.conj(np.swapaxes(low, 1, 2)), a, atol=1e-12)
            np.testing.assert_allclose(low_inv @ low, np.broadcast_to(np.eye(n), a.shape), atol=1e-9)
            low_f = block_cholesky_factor(a_d, mesh=cpu_mesh_2x2)
            np.testing.assert_allclose(np.asarray(low_f), low, atol=1e-13)

            for k_rhs in k_list:
                b0 = rng.standard_normal((2, n, k_rhs)) + (
                    1j * rng.standard_normal((2, n, k_rhs)) if dtype == np.complex128 else 0.0
                )
                b1 = rng.standard_normal((2, n, k_rhs)) + (
                    1j * rng.standard_normal((2, n, k_rhs)) if dtype == np.complex128 else 0.0
                )
                b0_d = jax.device_put(jnp.asarray(b0), face2)
                b1_d = jax.device_put(jnp.asarray(b1), face2)

                # block_tri_solve (N & C) and block_cho_solve
                y0_t = block_tri_solve(low_f, b0_d, mesh=cpu_mesh_2x2, trans="N")
                x0_t = block_tri_solve(low_f, y0_t, mesh=cpu_mesh_2x2, trans="C")
                x0_c = block_cho_solve(a_d, b0_d, mesh=cpu_mesh_2x2)
                np.testing.assert_allclose(np.asarray(x0_t), np.asarray(x0_c), atol=1e-10)
                np.testing.assert_allclose(a @ np.asarray(x0_c), b0, atol=1e-9)

                # block_cho_solve_fwd: 1-RHS & 2-RHS, return_factor=False & True
                y0_f = block_cho_solve_fwd(a_d, b0_d, mesh=cpu_mesh_2x2, return_factor=False)
                l_f1, y0_f1 = block_cho_solve_fwd(a_d, b0_d, mesh=cpu_mesh_2x2, return_factor=True)
                y0_2, y1_2 = block_cho_solve_fwd(a_d, (b0_d, b1_d), mesh=cpu_mesh_2x2, return_factor=False)
                l_f2, y0_f2, y1_f2 = block_cho_solve_fwd(
                    a_d, (b0_d, b1_d), mesh=cpu_mesh_2x2, return_factor=True)

                np.testing.assert_allclose(np.asarray(l_f1), low, atol=1e-13)
                np.testing.assert_allclose(np.asarray(l_f2), low, atol=1e-13)
                np.testing.assert_allclose(np.asarray(y0_f), np.asarray(y0_t), atol=1e-11)
                np.testing.assert_allclose(np.asarray(y0_f1), np.asarray(y0_t), atol=1e-11)
                np.testing.assert_allclose(np.asarray(y0_2), np.asarray(y0_t), atol=1e-11)
                np.testing.assert_allclose(np.asarray(y0_f2), np.asarray(y0_t), atol=1e-11)
                np.testing.assert_allclose(
                    np.asarray(block_tri_solve(l_f2, y1_f2, mesh=cpu_mesh_2x2, trans="C")),
                    np.linalg.solve(a, b1), atol=1e-9,
                )
                np.testing.assert_allclose(np.asarray(y1_2), np.asarray(y1_f2), atol=1e-11)

                # P=4 vs P=1 invariant check: Y^H Y = B^H A^-1 B is gauge-independent of L ordering.
                y0_1 = np.asarray(block_cho_solve_fwd(
                    a_1, jax.device_put(jnp.asarray(b0), face1), mesh=cpu_mesh_1x1, return_factor=False))
                y0_2_arr = np.asarray(y0_f)
                np.testing.assert_allclose(
                    np.conj(np.swapaxes(y0_2_arr, 1, 2)) @ y0_2_arr,
                    np.conj(np.swapaxes(y0_1, 1, 2)) @ y0_1,
                    atol=1e-10,
                )

    # 2. High condition number (cond ~ 1.8e9, matching QDWH I + c_0 X^2) across multi-level recursion.
    _small(monkeypatch, 8, 5)
    n_hi = 28
    rng_hi = np.random.default_rng(77)
    q_hi = np.linalg.qr(rng_hi.standard_normal((n_hi, n_hi)) + 1j * rng_hi.standard_normal((n_hi, n_hi)))[0]
    x_eigs = np.geomspace(1e-5, 1.0, n_hi)
    x_mat = ((q_hi * x_eigs) @ q_hi.conj().T)[None]
    a_qdwh = np.eye(n_hi, dtype=np.complex128)[None] + 1.8e9 * (x_mat @ x_mat)
    a_qdwh_d = jax.device_put(jnp.asarray(a_qdwh), face2)
    x_mat_d = jax.device_put(jnp.asarray(x_mat), face2)
    z_got = np.asarray(block_cho_solve(a_qdwh_d, x_mat_d, mesh=cpu_mesh_2x2))[0]
    z_want = (q_hi * (x_eigs / (1.0 + 1.8e9 * x_eigs**2))) @ q_hi.conj().T
    z_lapack = np.linalg.solve(a_qdwh[0], x_mat[0])
    # Exact backward stability O(eps) and forward accuracy matching LAPACK at cond = 1.8e9.
    res_qdwh = np.linalg.norm(a_qdwh[0] @ z_got - x_mat[0], 2) / (
        np.linalg.norm(a_qdwh[0], 2) * np.linalg.norm(z_got, 2))
    assert res_qdwh < 1e-14
    assert np.linalg.norm(z_got - z_want, 2) < 1e-11
    assert np.linalg.norm(z_got - z_lapack, 2) / np.linalg.norm(z_want, 2) < 1e-7

    # 3. Non-HPD batch isolation: early fail, late Schur fail, and block-diagonal (zero off-diag) fail.
    _small(monkeypatch, 8, 5)
    n_m = 20
    a_hpd = _definite(n_m, np.complex128, batch=5, seed=91, decades=4.0)
    a_mix = a_hpd.copy()
    a_mix[1] = -a_mix[1]                                            # early fail
    a_mix[2, -2:, -2:] = -5.0 * np.eye(2, dtype=np.complex128)      # late Schur fail
    # Block-diagonal with zero off-diagonal blocks and indefinite leading tile (middle leaf).
    a_mix[3] = np.eye(n_m, dtype=np.complex128)
    a_mix[3, 4, 4] = -2.0
    rhs0 = rng_hi.standard_normal((5, n_m, n_m - 4)) + 1j * rng_hi.standard_normal((5, n_m, n_m - 4))
    rhs1 = rng_hi.standard_normal((5, n_m, n_m - 4)) + 1j * rng_hi.standard_normal((5, n_m, n_m - 4))
    a_mix_d = jax.device_put(jnp.asarray(a_mix), face2)
    rhs0_d = jax.device_put(jnp.asarray(rhs0), face2)
    rhs1_d = jax.device_put(jnp.asarray(rhs1), face2)

    flags = np.asarray(block_hpd_check(a_mix_d, mesh=cpu_mesh_2x2))
    np.testing.assert_array_equal(flags, np.array([True, False, False, False, True]))

    mix_l, mix_y0, mix_y1 = (np.asarray(x) for x in block_cho_solve_fwd(
        a_mix_d, (rhs0_d, rhs1_d), mesh=cpu_mesh_2x2, return_factor=True))
    mix_sol = np.asarray(block_cho_solve(a_mix_d, rhs0_d, mesh=cpu_mesh_2x2))
    mix_inv = np.asarray(block_inverse(a_mix_d, mesh=cpu_mesh_2x2, hermitian=True))
    for bad_idx in (1, 2, 3):
        assert not np.isfinite(mix_l[bad_idx]).any()
        assert not np.isfinite(mix_y0[bad_idx]).any()
        assert not np.isfinite(mix_y1[bad_idx]).any()
        assert not np.isfinite(mix_sol[bad_idx]).any()
        assert not np.isfinite(mix_inv[bad_idx]).any()
    for good_idx in (0, 4):
        assert np.isfinite(mix_l[good_idx]).all()
        np.testing.assert_allclose(a_hpd[good_idx] @ mix_sol[good_idx], rhs0[good_idx], atol=1e-9)
        np.testing.assert_allclose(a_hpd[good_idx] @ mix_inv[good_idx], np.eye(n_m), atol=1e-9)

    # 4. Leaf x-only exchange HLO & column chunking on wide rectangular RHS.
    _small(monkeypatch, 64, 5)
    n_leaf, k_wide = 8, 24
    # Force column chunking inside _solve_x_rhs (n_leaf * k_loc / p * item = 8*6*8 = 384 > 320).
    monkeypatch.setattr(module, "_GATHER_CHUNK_BYTES", 320)
    a_leaf = _definite(n_leaf, np.float64, batch=1, seed=5, decades=3.0)
    b_wide = rng_hi.standard_normal((1, n_leaf, k_wide))
    a_ld = jax.device_put(jnp.asarray(a_leaf), face2)
    b_wd = jax.device_put(jnp.asarray(b_wide), face2)
    x_wide = np.asarray(block_cho_solve(a_ld, b_wd, mesh=cpu_mesh_2x2))
    np.testing.assert_allclose(a_leaf @ x_wide, b_wide, atol=1e-11)
    # HLO check (non-chunked cap): leaf tri_solve gathers L (y, x) and exchanges B over x there and back.
    prog = module._gathered_x_tri_solve_program(cpu_mesh_2x2, "N", 64 << 20)
    l_ld = block_cholesky_factor(a_ld, mesh=cpu_mesh_2x2)
    hlo = prog.lower(l_ld, b_wd).as_text()
    assert (hlo.count("stablehlo.all_gather"), hlo.count("stablehlo.all_to_all")) == (2, 2)

    # 5. Refusals & empty edge cases for block_cho_solve_fwd.
    with pytest.raises(ValueError, match="GATE block_inverse_rhs"):
        block_cho_solve_fwd(a_ld, (b_wd,), mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="GATE block_inverse_rhs"):
        block_cho_solve_fwd(a_ld, (b_wd, b_wd[:, :, :4]), mesh=cpu_mesh_2x2)
    empty_b = jax.device_put(jnp.zeros((1, n_leaf, 0), dtype=jnp.float64), face2)
    l_emp, y_emp = block_cho_solve_fwd(a_ld, empty_b, mesh=cpu_mesh_2x2, return_factor=True)
    assert l_emp.shape == (1, n_leaf, n_leaf) and y_emp.shape == (1, n_leaf, 0)
    np.testing.assert_allclose(np.asarray(l_emp), np.asarray(l_ld), atol=1e-14)


def test_coalesced_multirhs_leaf_hlo_byte_leaf_and_force_distributed(cpu_mesh_2x2, monkeypatch):
    """Mismatched-width multi-RHS leaf uses 2 all_gathers for A and one exchange there and back for all RHS;
    byte-driven leaf threshold tracks analytic_op_bytes vs budget and honors force_distributed_la."""
    import sys
    from lxkit import memory
    from distrib_la import block_cho_solve, block_cho_solve_fwd, block_tri_solve

    module = sys.modules["distrib_la.block_inverse"]
    face2 = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))

    # 1. Mismatched-width n_rhs=3 leaf: 1 A-gather (2 AG) + 1 exchange of the concatenated RHS and back.
    rng = np.random.default_rng(123)
    n = 8
    a = _definite(n, np.complex128, batch=2, seed=19, decades=4.0)
    bs = [rng.standard_normal((2, n, k)) + 1j * rng.standard_normal((2, n, k)) for k in (4, 8, 12)]
    a_d = jax.device_put(jnp.asarray(a), face2)
    bs_d = [jax.device_put(jnp.asarray(b), face2) for b in bs]
    prog3 = module._gathered_x_cho_solve_fwd_program(cpu_mesh_2x2, 3, True, 64 << 20)
    hlo3 = prog3.lower(a_d, *bs_d).as_text()
    assert (hlo3.count("stablehlo.all_gather"), hlo3.count("stablehlo.all_to_all")) == (2, 2)
    l_got, y0, y1, y2 = prog3(a_d, *bs_d)
    l_np = np.asarray(l_got)
    np.testing.assert_allclose(l_np @ np.conj(np.swapaxes(l_np, 1, 2)), a, atol=1e-12)
    for y_d, b_np in zip((y0, y1, y2), bs):
        np.testing.assert_allclose(l_np @ np.asarray(y_d), b_np, atol=1e-11)

    # 2. Byte-driven leaf predicate (_GATHER_EXTENT is None): adapts to dtype & budget.
    monkeypatch.setattr(module, "_GATHER_EXTENT", None)
    monkeypatch.setattr(memory, "run", lambda: {"budget": 32 << 30})
    pb_32 = module._panel_budget()
    assert pb_32 == 1 << 30
    assert module._is_leaf(5824, np.float64, 2, pb_32) is False
    assert module._is_leaf(2912, np.float64, 2, pb_32) is True
    assert module._is_leaf(2912, np.complex128, 4, pb_32) is True
    assert module._is_leaf(5824, np.complex128, 4, pb_32) is False

    monkeypatch.setattr(memory, "run", lambda: {"budget": 4 << 30})
    pb_4 = module._panel_budget()
    assert pb_4 == 256 << 20
    assert module._is_leaf(2912, np.complex128, 4, pb_4) is False
    assert module._is_leaf(1456, np.complex128, 4, pb_4) is True

    # 3. LORRAX_FORCE_DISTRIBUTED_LA=1 exercises 2x2 distributed recursion even at small n=16.
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    monkeypatch.setattr(memory, "run", lambda: {"budget": 32 << 30})
    mm_calls = [0]
    orig_mm = module.panel_matmul

    def _cnt_mm(*args, **kwargs):
        mm_calls[0] += 1
        return orig_mm(*args, **kwargs)

    monkeypatch.setattr(module, "panel_matmul", _cnt_mm)
    n_f = 16
    af = _definite(n_f, np.float64, batch=1, seed=23, decades=4.0)
    bf = rng.standard_normal((1, n_f, n_f))
    af_d = jax.device_put(jnp.asarray(af), face2)
    bf_d = jax.device_put(jnp.asarray(bf), face2)
    xf_d = block_cho_solve(af_d, bf_d, mesh=cpu_mesh_2x2)
    lf_d, yf_d = block_cho_solve_fwd(af_d, bf_d, mesh=cpu_mesh_2x2, return_factor=True)
    assert mm_calls[0] >= 3, mm_calls[0]
    np.testing.assert_allclose(af @ np.asarray(xf_d), bf, atol=1e-10)
    np.testing.assert_allclose(
        np.asarray(block_tri_solve(lf_d, yf_d, mesh=cpu_mesh_2x2, trans="C")),
        np.asarray(xf_d), atol=1e-11,
    )


def test_block_potrs_local_exports_and_cholesky_face_routing(cpu_mesh_2x2, cpu_mesh_1x1, monkeypatch):
    """Verify block_potrs (single-L-gather leaf HLO, recursive, rectangular, non-HPD isolation,
    traced jit), top-level block_*_local exports, and square native2d cholesky_face routing."""
    import sys
    from types import SimpleNamespace
    import distrib_la
    from distrib_la import (
        block_cholesky_factor, block_cholesky_factor_local, block_cholesky_local,
        block_cho_solve, block_cho_solve_fwd_local, block_cho_solve_local,
        block_hpd_check_local, block_potrs, block_tri_solve_local,
        cholesky_factor, cholesky_solve, cholesky_workspace_bytes,
    )
    from lxkit import memory

    module = sys.modules["distrib_la.block_inverse"]
    cf_mod = sys.modules["distrib_la._cholesky_face"]
    face2 = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    face1 = NamedSharding(cpu_mesh_1x1, P(None, "x", "y"))
    rng = np.random.default_rng(771)

    # 1. block_potrs on p == 1, leaf (single-L-gather HLO), and multi-level recursion.
    for dtype in (np.float64, np.complex128):
        n_leaf, k_rect = 8, 12
        a_l = _definite(n_leaf, dtype, batch=2, seed=31, decades=3.0)
        b_l = (rng.standard_normal((2, n_leaf, k_rect))
               + (1j * rng.standard_normal((2, n_leaf, k_rect)) if dtype is np.complex128 else 0.0))

        # p == 1
        a1, b1 = jax.device_put(jnp.asarray(a_l), face1), jax.device_put(jnp.asarray(b_l), face1)
        l1 = block_cholesky_factor(a1, mesh=cpu_mesh_1x1)
        x1 = np.asarray(block_potrs(l1, b1, mesh=cpu_mesh_1x1))
        np.testing.assert_allclose(a_l @ x1, b_l, atol=1e-11)

        # p == 2 leaf: HLO must gather L once (2 AGs) and exchange B once there and once back
        _small(monkeypatch, 64, 5)
        a2, b2 = jax.device_put(jnp.asarray(a_l), face2), jax.device_put(jnp.asarray(b_l), face2)
        l2 = block_cholesky_factor(a2, mesh=cpu_mesh_2x2)
        hlo = module._gathered_x_potrs_program(cpu_mesh_2x2, 64 << 20).lower(l2, b2).as_text()
        assert (hlo.count("stablehlo.all_gather"), hlo.count("stablehlo.all_to_all")) == (2, 2)
        x2_leaf = np.asarray(block_potrs(l2, b2, mesh=cpu_mesh_2x2))
        np.testing.assert_allclose(a_l @ x2_leaf, b_l, atol=1e-11)

        # p == 2 multi-level recursion (n=28 > _GATHER_EXTENT=8), square & rectangular RHS
        _small(monkeypatch, 8, 5)
        n_rec = 28
        a_r = _definite(n_rec, dtype, batch=2, seed=37, decades=4.0)
        b_r = (rng.standard_normal((2, n_rec, k_rect))
               + (1j * rng.standard_normal((2, n_rec, k_rect)) if dtype is np.complex128 else 0.0))
        ar_d = jax.device_put(jnp.asarray(a_r), face2)
        br_d = jax.device_put(jnp.asarray(b_r), face2)
        lr_d = block_cholesky_factor(ar_d, mesh=cpu_mesh_2x2)
        xr_potrs = np.asarray(block_potrs(lr_d, br_d, mesh=cpu_mesh_2x2))
        xr_cho = np.asarray(block_cho_solve(ar_d, br_d, mesh=cpu_mesh_2x2))
        np.testing.assert_allclose(a_r @ xr_potrs, b_r, atol=1e-10)
        np.testing.assert_allclose(xr_potrs, xr_cho, atol=1e-10)

    # 2. Non-HPD row isolation + traced jax.jit compatibility for block_potrs.
    _small(monkeypatch, 8, 5)
    a_mix = _definite(16, np.float64, batch=2, seed=41, decades=3.0)
    a_mix[1, 0, 0] = -5.0
    b_mix = rng.standard_normal((2, 16, 8))
    l_mix = block_cholesky_factor(jax.device_put(jnp.asarray(a_mix), face2), mesh=cpu_mesh_2x2)
    x_mix = np.asarray(block_potrs(l_mix, jax.device_put(jnp.asarray(b_mix), face2), mesh=cpu_mesh_2x2))
    np.testing.assert_allclose(a_mix[0] @ x_mix[0], b_mix[0], atol=1e-10)
    assert np.all(np.isnan(x_mix[1]))
    # Traced inside jax.jit
    a_tr = _definite(16, np.float64, batch=1, seed=43, decades=3.0)
    b_tr = rng.standard_normal((1, 16, 8))
    x_tr = np.asarray(jax.jit(
        lambda a, b: block_potrs(block_cholesky_factor(a, mesh=cpu_mesh_2x2), b, mesh=cpu_mesh_2x2)
    )(jax.device_put(jnp.asarray(a_tr), face2), jax.device_put(jnp.asarray(b_tr), face2)))
    np.testing.assert_allclose(a_tr @ x_tr, b_tr, atol=1e-10)

    # 3. All 6 block_*_local exports including NaN-poisoning parity on mixed HPD + indefinite batches.
    a_loc = jnp.asarray(a_mix)
    b_loc = jnp.asarray(b_mix)
    ok_loc = np.asarray(block_hpd_check_local(a_loc))
    assert list(ok_loc) == [True, False]
    l_loc, linv_loc = (np.asarray(t) for t in block_cholesky_local(a_loc))
    np.testing.assert_allclose(l_loc[0] @ l_loc[0].T, a_mix[0], atol=1e-12)
    np.testing.assert_allclose(linv_loc[0] @ l_loc[0], np.eye(16), atol=1e-11)
    assert np.all(np.isnan(l_loc[1])) and np.all(np.isnan(linv_loc[1]))
    lf_loc = np.asarray(block_cholesky_factor_local(a_loc))
    np.testing.assert_allclose(lf_loc[0], l_loc[0], atol=1e-14)
    assert np.all(np.isnan(lf_loc[1]))
    y_loc = np.asarray(block_tri_solve_local(jnp.asarray(lf_loc), b_loc, trans="N"))
    np.testing.assert_allclose(lf_loc[0] @ y_loc[0], b_mix[0], atol=1e-11)
    x_loc = np.asarray(block_cho_solve_local(a_loc, b_loc))
    np.testing.assert_allclose(a_mix[0] @ x_loc[0], b_mix[0], atol=1e-11)
    assert np.all(np.isnan(x_loc[1]))
    lf2, y0_loc, y1_loc = (
        np.asarray(t) for t in block_cho_solve_fwd_local(a_loc, (b_loc, b_loc), return_factor=True)
    )
    np.testing.assert_allclose(lf2[0] @ y0_loc[0], b_mix[0], atol=1e-11)
    np.testing.assert_allclose(y1_loc[0], y0_loc[0], atol=1e-14)
    assert np.all(np.isnan(lf2[1])) and np.all(np.isnan(y0_loc[1])) and np.all(np.isnan(y1_loc[1]))

    # 4. Square native2d cholesky_factor + cholesky_solve route via block_cholesky_factor & block_potrs.
    seen = {"fac": 0, "potrs": 0}
    orig_fac, orig_potrs = cf_mod.block_cholesky_factor, cf_mod.block_potrs

    def _wrap_fac(*a, **kw):
        seen["fac"] += 1
        return orig_fac(*a, **kw)

    def _wrap_potrs(*a, **kw):
        seen["potrs"] += 1
        return orig_potrs(*a, **kw)

    monkeypatch.setattr(cf_mod, "block_cholesky_factor", _wrap_fac)
    monkeypatch.setattr(cf_mod, "block_potrs", _wrap_potrs)
    a_cf = _definite(16, np.float64, batch=2, seed=53, decades=3.0)
    b_cf_real = rng.standard_normal((2, 16, 8))
    b_cf_cplx = b_cf_real + 1j * rng.standard_normal((2, 16, 8))
    l_cf, bk = cholesky_factor(
        jax.device_put(jnp.asarray(a_cf), face2), mesh=cpu_mesh_2x2, backend="native2d"
    )
    assert bk == "native2d" and seen["fac"] == 1
    x_cf_r = np.asarray(cholesky_solve(l_cf, jax.device_put(jnp.asarray(b_cf_real), face2), mesh=cpu_mesh_2x2))
    x_cf_c = np.asarray(cholesky_solve(l_cf, jax.device_put(jnp.asarray(b_cf_cplx), face2), mesh=cpu_mesh_2x2))
    assert seen["potrs"] >= 2
    np.testing.assert_allclose(a_cf @ x_cf_r, b_cf_real, atol=1e-10)
    np.testing.assert_allclose(a_cf @ x_cf_c, b_cf_cplx, atol=1e-10)

    # 5. Square ROCm cholesky_workspace_bytes bounds panel workspace with panel_budget_bytes at large N.
    devs = np.array([SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI250X")
                     for _ in range(4)]).reshape(2, 2)
    m2_rocm = SimpleNamespace(shape={"x": 2, "y": 2}, devices=devs, axis_names=("x", "y"))
    monkeypatch.setattr(memory, "run", lambda: {"budget": 32 << 30})
    n_huge = 32768
    tile_huge = float(16 * (n_huge // 2) * (n_huge // 2))  # 4 GiB/rank
    ws_huge = cholesky_workspace_bytes(m2_rocm, n_huge)
    panel_cap = float(memory.panel_budget_bytes(0.10, floor=64 << 20, ceil=distrib_la.ANALYTIC_TILE_BYTES))
    assert ws_huge == pytest.approx(tile_huge + panel_cap)
    assert ws_huge < 2.0 * tile_huge


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("k", [2, 6, 10, 26])
def test_the_ranks_of_a_mesh_column_share_the_columns_of_a_leaf(cpu_mesh_2x2, monkeypatch, k, dtype):
    """Right-hand sides whose columns per rank do not divide by the side of the mesh, one leaf and several levels;
    the solve keeps the whole factor of every leaf and still equals the two triangular solves with its tiles."""
    from distrib_la import block_cho_solve, block_cho_solve_fwd, block_tri_solve
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rng, n = np.random.default_rng(k), 20
    a = _definite(n, dtype, batch=2, seed=k, decades=6.0)
    b = rng.standard_normal((2, n, k)) + (1j * rng.standard_normal((2, n, k)) if dtype is np.complex128 else 0.0)
    a_d, b_d = (jax.device_put(jnp.asarray(x), face) for x in (a, b))
    for gather in (64, 8, 4):
        _small(monkeypatch, gather, 5)
        x = np.asarray(block_cho_solve(a_d, b_d, mesh=cpu_mesh_2x2))
        assert np.linalg.norm(a @ x - b) < 1e-13 * np.linalg.norm(a) * np.linalg.norm(x)
        low, y = block_cho_solve_fwd(a_d, b_d, mesh=cpu_mesh_2x2, return_factor=True)
        by_tiles = np.asarray(block_tri_solve(low, y, mesh=cpu_mesh_2x2, trans="C"))
        np.testing.assert_allclose(by_tiles, x, atol=1e-9 * np.abs(x).max())


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("gather_extent", [64, 4])
def test_block_cho_solve_assume_hermitian_and_return_logdet_leaf_and_recursive(
    cpu_mesh_2x2, cpu_mesh_1x1, monkeypatch, dtype, gather_extent
):
    """Wave 6E + 4d130a69f merge: assume_hermitian + return_logdet across p=1, leaf, and recursive whole_factor."""
    from distrib_la import block_cho_solve

    _small(monkeypatch, gather_extent, 5)
    n, k = 16, 6
    rng = np.random.default_rng(910 + gather_extent)
    a = _definite(n, dtype, batch=3, seed=911, decades=3.0)
    a[1] = -a[1]  # non-HPD batch row
    b = rng.standard_normal((3, n, k)) + (
        1j * rng.standard_normal((3, n, k)) if dtype is np.complex128 else 0.0
    )
    b = b.astype(dtype)
    expected_ld = np.array([np.linalg.slogdet(a[i])[1] for i in (0, 2)], dtype=np.float64)

    for mesh in (cpu_mesh_1x1, cpu_mesh_2x2):
        face = NamedSharding(mesh, P(None, "x", "y"))
        a_d, b_d = jax.device_put(jnp.asarray(a), face), jax.device_put(jnp.asarray(b), face)
        sol_d, ld_d = block_cho_solve(a_d, b_d, mesh=mesh, assume_hermitian=True, return_logdet=True)
        sol, ld = np.asarray(sol_d), np.asarray(ld_d)
        assert not np.isfinite(sol[1]).all() and np.isnan(ld[1])
        np.testing.assert_allclose(ld[[0, 2]], expected_ld, rtol=1e-11, atol=1e-11)
        for i in (0, 2):
            np.testing.assert_allclose(a[i] @ sol[i], b[i], atol=1e-10)

