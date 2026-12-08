"""``panel_matmul(..., c=C)`` and ``matmul(A, B, C, beta=...)`` on the provider route: ``C + A@B`` exactly as before."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh(p):
    devs = np.array(jax.devices())
    if devs.size < p * p:
        pytest.skip(f"needs {p * p} devices, got {devs.size}")
    return Mesh(devs[:p * p].reshape(p, p), ("x", "y"))


def _rand(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@pytest.mark.parametrize("p", [2])
@pytest.mark.parametrize("k,panel_cols", [(8, 1000), (16, 2), (32, 2), (64, 1)])
@pytest.mark.parametrize("transb", ["N", "T"])
def test_panel_matmul_accumulates_into_c(p, k, panel_cols, transb):
    from distrib_la._panel_matmul import panel_matmul
    mesh = _mesh(p)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(k + panel_cols)
    q, m, n = 3, 8, 12
    a = _rand(rng, (q, m, k))
    b = _rand(rng, (q, k, n)) if transb == "N" else _rand(rng, (q, n, k))
    c = _rand(rng, (q, m, n))
    ref = c + (a @ (b if transb == "N" else np.swapaxes(b, 1, 2)))
    per_column = 16 * q * (m // p + n // p)
    out = panel_matmul(jax.device_put(a, face), jax.device_put(b, face), mesh=mesh,
                       panel_bytes=panel_cols * per_column, transb=transb,
                       c=jax.device_put(c, face))
    assert out.sharding.is_equivalent_to(face, 3)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-12)


def test_panel_matmul_refuses_c_with_partner():
    from distrib_la._panel_matmul import panel_matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    z = jax.device_put(np.zeros((1, 4, 4), complex), face)
    with pytest.raises(ValueError, match="accumulator"):
        panel_matmul(z, z, mesh=mesh, panel_bytes=1 << 20, partner=True, c=z)


@pytest.mark.parametrize("beta", [1.0, 0.5 - 0.25j, 0.0])
def test_matmul_provider_beta(beta):
    from distrib_la import matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(3)
    a, b, c = _rand(rng, (2, 8, 16)), _rand(rng, (2, 8, 16)), _rand(rng, (2, 8, 8))
    ref = a @ np.swapaxes(b, 1, 2) + beta * c
    out = matmul(jax.device_put(a, face), jax.device_put(b, face),
                 None if beta == 0 else jax.device_put(c, face), beta=beta,
                 transb="T", mesh=mesh, batched_route="auto")
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-12)


def test_matmul_provider_accumulates_inside_a_donating_jit():
    """The face-finalize pattern: V donated by the outer program, the Gram added into it."""
    from distrib_la import matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(4)
    z, w, v = _rand(rng, (3, 8, 16)), rng.standard_normal((3, 16)), _rand(rng, (3, 8, 8))
    ref = v + (np.conj(z) * w[:, None, :]) @ np.swapaxes(z, 1, 2)

    @jax.jit
    def plain(z, w, V):
        return V + matmul(jnp.conj(z) * w[:, None, :], z, transb="T", mesh=mesh, batched_route="auto")

    step = jax.jit(lambda z, w, V: matmul(jnp.conj(z) * w[:, None, :], z, V, beta=1.0, transb="T",
                                          mesh=mesh, batched_route="auto"), donate_argnums=(2,))
    out_plain = plain(jax.device_put(z, face), jnp.asarray(w), jax.device_put(v, face))
    out = step(jax.device_put(z, face), jnp.asarray(w), jax.device_put(v, face))
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out), np.asarray(out_plain), rtol=0, atol=1e-12)
