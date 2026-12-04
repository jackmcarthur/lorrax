"""Positive high-frequency channel reduction, including inactive-column padding."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from distrib_la import eigh_local
from gw.tangential_local import _mm
from gw.tangential_tail import balanced_tail


def test_positive_tail_matches_independent_resolvent_and_bounds():
    rng = np.random.default_rng(51)
    w = np.array([[.3, .7, 2., 2.5, 3., 5., 7., 10., 1., 1.],
                  [.5, .8, 2., 3., 1., 1., 1., 1., 1., 1.]])
    mask = np.arange(10) < np.array([[8], [4]])
    b = (rng.normal(size=(2,6,10)) + 1j*rng.normal(size=(2,6,10))) * mask[:,None,:]
    with jax.enable_x64(True):
        new, e2, live, bounds = map(np.asarray, balanced_tail(
            jnp.asarray(b), jnp.asarray(w*w), jnp.asarray(mask), jnp.array([[2,6,3],[2,2,0]]),
            1., far=8, kept=4, matmul=_mm, eigens=(eigh_local, eigh_local)))
    np.testing.assert_array_equal(live.sum(axis=-1), [5,4])
    np.testing.assert_allclose(new[0,:,:2], b[0,:,:2], atol=1.e-13)
    np.testing.assert_allclose(new[1], b[1], atol=1.e-13)
    t = w[0,2:8]
    a = b[0,:,2:8] / np.sqrt(2*t)
    values, vectors = np.linalg.eigh(a.conj().T@a / (t[:,None]+t[None,:]-2))
    v = vectors[:,-3:]
    xt, u = np.linalg.eigh(v.conj().T @ (t[:,None]*v))
    av = a@v@u
    np.testing.assert_allclose(bounds[0],2*values[:3].sum(),rtol=3.e-12)
    np.testing.assert_allclose(np.sqrt(e2[0,2:5]),xt,rtol=2.e-12)
    from_model = new[0,:,2:5] / np.sqrt(2*np.sqrt(e2[0,2:5]))
    for z in (1+1j, -.4+2j, .9+.01j):
        model = (from_model/(z-xt)) @ from_model.conj().T
        np.testing.assert_allclose(model, (av/(z-xt))@av.conj().T, rtol=2.e-12, atol=2.e-12)
        assert np.linalg.norm((a/(z-t))@a.conj().T - model, 2) <= bounds[0]


def test_degenerate_tail_has_no_preferred_partial_spatial_subspace():
    # Four identical poles with mutually orthogonal equal residues. Selecting
    # two from the resulting scalar Gram would depend on the eigensolver gauge.
    with jax.enable_x64(True):
        b = jnp.eye(4, dtype=jnp.complex128)[None]
        p = jnp.full((1,4),4.,dtype=jnp.float64)
        active = jnp.ones((1,4),dtype=bool)
        model = balanced_tail(b, p, active, jnp.array([[0,4,2]]), .5, far=4, kept=2,
                              matmul=_mm, eigens=(eigh_local,eigh_local))
    np.testing.assert_array_equal(model[0],b)
    np.testing.assert_array_equal(model[1],p)
    np.testing.assert_array_equal(model[2],active)
    np.testing.assert_array_equal(model[3],0)


def test_face_and_q_owned_positive_tails_represent_the_same_w():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_tail import _program
    if len(jax.devices()) < 4:
        pytest.skip('requires a four-device mesh')
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ('x','y'))
    rng = np.random.default_rng(203)
    b = rng.normal(size=(4,6,10)) + 1j*rng.normal(size=(4,6,10))
    w = np.broadcast_to(np.arange(1,11)**2, (4,10)).astype(float)
    live = np.ones((4,10), bool)
    counts = np.array([[2,8,4],[3,7,3],[2,8,4],[4,6,2]])
    plans = tuple(_local_eigenplan(mesh,n) for n in (8,4))
    kernels = []
    with jax.enable_x64(True):
        for local in (True, False):
            batch = P(('x','y'))
            vec = NamedSharding(mesh, batch if local else P())
            mat = NamedSharding(mesh, batch if local else P(None,'x','y'))
            args = (jax.device_put(b,mat), *(jax.device_put(x,vec) for x in (w,live,counts)),
                    jax.device_put(.3,NamedSharding(mesh,P())))
            program = _program(mesh,8,4,local,plans,(0,'test'),1.e-6)
            bv, pv, active, bounds = map(np.asarray, program(*args))
            z = 1.1j
            kernels.append((bv * np.where(active, 1/(z*z-pv),0)[:,None,:]) @ bv.conj().swapaxes(-1,-2))
    np.testing.assert_allclose(kernels[0],kernels[1],rtol=1e-10,atol=1e-10)
