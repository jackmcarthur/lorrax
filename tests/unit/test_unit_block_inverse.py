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
