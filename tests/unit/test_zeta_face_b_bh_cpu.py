"""``isdf.zeta_mubatch._b_bh``: B (B^H Z) with B stationary equals the dense product, on 2x2 and 4x4 meshes."""
from __future__ import annotations

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("p", [1, 2, 4])
@pytest.mark.parametrize("q,mu,g", [(1, 8, 4), (5, 16, 8), (3, 24, 16)])
def test_b_bh_matches_dense(p, q, mu, g):
    from isdf.zeta_mubatch import _b_bh
    devs = np.array(jax.devices())
    if devs.size < p * p or mu % p or g % p:
        pytest.skip("mesh does not fit")
    mesh = Mesh(devs[:p * p].reshape(p, p), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(q * 100 + mu + g)
    B = rng.standard_normal((q, mu, mu)) + 1j * rng.standard_normal((q, mu, mu))
    Z = rng.standard_normal((q, mu, g)) + 1j * rng.standard_normal((q, mu, g))
    ref = B @ (np.conj(np.swapaxes(B, 1, 2)) @ Z)
    out = jax.jit(lambda b, z: _b_bh(mesh, b, z))(jax.device_put(B, face), jax.device_put(Z, face))
    assert out.sharding.is_equivalent_to(face, 3)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-11)
