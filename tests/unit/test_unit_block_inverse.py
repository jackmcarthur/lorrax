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
