"""Ordered tangent weights are unchanged by a basis rotation at a degenerate support."""
import numpy as np


def test_ordered_density_multiplet_and_face_order():
    import jax.numpy as jnp
    from gw.tangential_pencil import join_vectors, split_vectors
    from gw.tangential_reduction import _ordered_density_scale

    rng = np.random.default_rng(811)
    nodes = np.array([.4+1j, .4+1j, .8+1j, .8+1j, .8+1j, .8+1j, -1j, -1j])
    n, side = len(nodes), len(nodes)+2
    live = np.r_[np.ones(side-1, bool), False]
    def random(shape): return rng.normal(size=shape)+1j*rng.normal(size=shape)
    v, ow, ov = (random((12, side)) for _ in range(3))
    a = np.linspace(.1, 4., len(v))[:, None]
    # Original line outputs at columns 3 and 4 form one singular multiplet,
    # directly across the cut between two finite face tiles.
    tangent = np.linalg.qr(random((len(v), 2)))[0]
    ix = np.array([3, 4])
    ow[:, ix] = tangent - nodes[ix]*ov[:, ix]
    v[:, -1] = ow[:, -1] = ov[:, -1] = 0.

    def scales(p):
        def packed(x): return join_vectors((jnp.asarray(x[..., :n]), jnp.asarray(x[..., n:])), p)
        hv, hw = (abs(v)**2).sum(axis=0), (abs(a*v)**2).sum(axis=0)
        result = _ordered_density_scale(packed(hv[None]), packed(hw[None]), packed(ow[None]),
            packed(ov[None]), jnp.asarray(nodes[None]), jnp.asarray(live[None, :n]),
            jnp.asarray(live[None, n:]), p)
        return np.concatenate(split_vectors(result, (n, side-n), p), axis=-1)[0]

    original = scales(1)
    assert original[-1] == 0
    np.testing.assert_allclose(original[[3, 6]], original[[4, 7]], rtol=2e-13)
    for group in (ix, np.array([6, 7])):
        unitary = np.linalg.qr(random((2, 2)))[0]
        for x in (v, ow, ov): x[:, group] = x[:, group]@unitary
    for p in (1, 2): np.testing.assert_allclose(scales(p), original, rtol=2e-13, atol=2e-13)
