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
    np.testing.assert_allclose(np.asarray(x_d), np.asarray(x_cho_d), atol=1e-12)
    res = (np.linalg.norm(a @ np.asarray(x_cho_d) - rhs, 2, axis=(1, 2))
           / np.linalg.norm(rhs, 2, axis=(1, 2)))
    assert res.max() < 5e-7, res

    # 3. Non-HPD row isolation: row 1 becomes NaN, rows 0 and 2 stay finite and accurate.
    mixed_sol = np.asarray(block_cho_solve(mixed_d, rhs_d, mesh=cpu_mesh_2x2))
    assert not np.isfinite(mixed_sol[1]).all()
    assert np.isfinite(mixed_sol[0]).all() and np.isfinite(mixed_sol[2]).all()
    np.testing.assert_allclose(mixed_sol[0], np.asarray(x_cho_d)[0], atol=1e-10)
    np.testing.assert_allclose(mixed_sol[2], np.asarray(x_cho_d)[2], atol=1e-10)


def test_panel_cholesky_batch_chunking_and_o1_panel_memory_bounds(cpu_mesh_2x2, monkeypatch):
    """Panel batch chunking handles non-multiple b; panel bytes stay <= 64 MiB at N=46,592."""
    import sys
    from distrib_la import block_cholesky_factor, block_cho_solve, block_hpd_check
    module = sys.modules["distrib_la.block_inverse"]

    # O(1) panel memory across scaling ladder (Si32 -> 46k on P=64).
    for n, p, item in [
        (5824, 2, 8),
        (5824, 2, 16),
        (11648, 2, 16),
        (23296, 4, 8),
        (23296, 4, 16),
        (46592, 8, 16),
    ]:
        m = n // p
        w = module._chol_panel_width(m, p, item)
        assert p * w <= module._CHOL_MAX_BLOCK
        assert m * (p * w) * item <= 64 << 20
    # Si32 f64: widened macro-block cuts n_blk 6 -> 3 with 8-aligned w=976 (b_blk=1952).
    w_si32 = module._chol_panel_width(5824 // 2, 2, 8)
    assert -(-(5824 // 2) // w_si32) == 3
    assert w_si32 == 976 and 2 * w_si32 == 1952
    assert (3 * w_si32) * (2 * w_si32) * 8 <= 64 << 20

    # Force b_chunk < b (b=5, b_chunk=2 -> 3 chunks) on the multi-stage panel path.
    _small(monkeypatch, 12, 5)
    n, batch = 32, 5
    m = n // 2
    w = module._chol_panel_width(m, 2, 16)
    m_pad = (-(-m // w)) * w
    monkeypatch.setattr(module, "_CHOL_PANEL_BYTES", 2 * m_pad * (2 * w) * 16)
    a = _definite(n, np.complex128, batch=batch, seed=23, decades=4.0)
    rhs = np.broadcast_to(np.eye(n, dtype=np.complex128), (batch, n, n))
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    a_d = jax.device_put(jnp.asarray(a), face)
    rhs_d = jax.device_put(jnp.asarray(rhs), face)
    assert np.all(np.asarray(block_hpd_check(a_d, mesh=cpu_mesh_2x2)))
    low = np.asarray(block_cholesky_factor(a_d, mesh=cpu_mesh_2x2))
    np.testing.assert_allclose(low @ np.conj(np.swapaxes(low, 1, 2)), a, atol=1e-12)
    sol = np.asarray(block_cho_solve(a_d, rhs_d, mesh=cpu_mesh_2x2))
    np.testing.assert_allclose(a @ sol, rhs, atol=1e-10)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n, gather", [
    (36, 12),   # n_blk=3 (Si32 regime: shortcut_last Pass 1 -> Pass 2)
    (72, 8),    # n_blk=9 > _CHOL_MAX_STAGES=6 (multi-stage lax.scan Pass 1 & Pass 2)
])
def test_fused_cho_solve_stages_non_hpd_isolation_and_hlo_collectives(
    cpu_mesh_2x2, monkeypatch, n, gather, dtype,
):
    """Verify fused block_cho_solve / block_cholesky / block_inverse across both n_blk=3
    (shortcut_last) and n_blk=9 (multi-stage scan), full-row NaN isolation on early/late
    non-HPD failures, and coalesced collective counts in lowered HLO."""
    import sys
    from distrib_la import (
        block_cholesky, block_cholesky_factor, block_cho_solve, block_hpd_check,
        block_inverse, block_tri_solve,
    )
    module = sys.modules["distrib_la.block_inverse"]
    _small(monkeypatch, gather, 5)
    m = n // 2
    w = module._chol_panel_width(m, 2, np.dtype(dtype).itemsize)
    n_blk = -(-m // w)
    assert n_blk == (3 if n == 36 else 9)

    rng = np.random.default_rng(100 + n)
    a_hpd = _definite(n, dtype, batch=4, seed=37 + n, decades=6.0)
    # Row 1 fails on diagonal block 0; Row 2 fails only on the trailing Schur block.
    a_mix = a_hpd.copy()
    a_mix[1] = -a_mix[1]
    a_mix[2, -2:, -2:] = -5.0 * np.eye(2, dtype=dtype)
    rhs = rng.standard_normal((4, n, n - 4)) + (
        1j * rng.standard_normal((4, n, n - 4)) if dtype == np.complex128 else 0.0
    )
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    a_hpd_d = jax.device_put(jnp.asarray(a_hpd), face)
    a_mix_d = jax.device_put(jnp.asarray(a_mix), face)
    rhs_d = jax.device_put(jnp.asarray(rhs), face)

    # 1. Exact HPD solve, factor, cholesky pair, and inverse.
    sol = np.asarray(block_cho_solve(a_hpd_d, rhs_d, mesh=cpu_mesh_2x2))
    res = (np.linalg.norm(a_hpd @ sol - rhs, 2, axis=(1, 2))
           / np.linalg.norm(rhs, 2, axis=(1, 2)))
    assert res.max() < 1e-8, res

    low_d, low_inv_d = block_cholesky(a_hpd_d, mesh=cpu_mesh_2x2)
    low, low_inv = np.asarray(low_d), np.asarray(low_inv_d)
    np.testing.assert_allclose(low @ np.conj(np.swapaxes(low, 1, 2)), a_hpd, atol=1e-12)
    np.testing.assert_allclose(low_inv @ low, np.broadcast_to(np.eye(n), a_hpd.shape), atol=1e-9)

    low_f = block_cholesky_factor(a_hpd_d, mesh=cpu_mesh_2x2)
    np.testing.assert_allclose(np.asarray(low_f), low, atol=1e-13)
    y_t = block_tri_solve(low_f, rhs_d, mesh=cpu_mesh_2x2, trans="N")
    x_t = block_tri_solve(low_f, y_t, mesh=cpu_mesh_2x2, trans="C")
    np.testing.assert_allclose(np.asarray(x_t), sol, atol=1e-10)

    inv_a = np.asarray(block_inverse(a_hpd_d, mesh=cpu_mesh_2x2, hermitian=True))
    inv_err = np.linalg.norm(a_hpd @ inv_a - np.eye(n), 2, axis=(1, 2))
    assert inv_err.max() < 1e-7, inv_err

    # 2. Mixed HPD / early-fail / late-fail isolation: failed rows are ALL-NaN; good rows exact.
    flags = np.asarray(block_hpd_check(a_mix_d, mesh=cpu_mesh_2x2))
    np.testing.assert_array_equal(flags, np.array([True, False, False, True]))

    mix_sol = np.asarray(block_cho_solve(a_mix_d, rhs_d, mesh=cpu_mesh_2x2))
    assert not np.isfinite(mix_sol[1]).any() and not np.isfinite(mix_sol[2]).any()
    np.testing.assert_allclose(mix_sol[0], sol[0], atol=1e-10)
    np.testing.assert_allclose(mix_sol[3], sol[3], atol=1e-10)

    mix_l = np.asarray(block_cholesky_factor(a_mix_d, mesh=cpu_mesh_2x2))
    assert not np.isfinite(mix_l[1]).any() and not np.isfinite(mix_l[2]).any()
    np.testing.assert_allclose(mix_l[0], low[0], atol=1e-12)
    np.testing.assert_allclose(mix_l[3], low[3], atol=1e-12)

    # 3. Verify coalesced collective counts on n_blk=3 (Si32 regime).
    if n == 36 and dtype == np.float64:
        a1 = jax.device_put(jnp.asarray(a_hpd[:1]), face)
        b1 = jax.device_put(jnp.asarray(rhs[:1]), face)
        prog = module._panel_cho_solve_program(cpu_mesh_2x2, w, module._CHOL_PANEL_BYTES, solve_bwd=True)
        hlo = prog.lower(a1, b1).as_text()
        # 3 'y' + 3 coalesced 'x' in Pass 1 + 2 'y' + 2 coalesced 'x' in Pass 2 = 10 all-gathers.
        assert hlo.count("stablehlo.all_gather") == 10, (
            f"expected 10 stablehlo.all_gather ops, got {hlo.count('stablehlo.all_gather')}")
        # 2 psum in Pass 2 + 1 pmin HPD check at end = 3 all-reduces (zero per-panel u32 syncs).
        assert hlo.count("stablehlo.all_reduce") == 3, (
            f"expected 3 stablehlo.all_reduce ops, got {hlo.count('stablehlo.all_reduce')}")

