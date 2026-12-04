"""Passivity, two-moment support, ordered signed branches and packed pole counts."""

from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax
import numpy as np
import pytest

from gw.tangential_ordered_support import bounds, mask_tail, norm_program, supported_count, transition_spans


def test_population_condition_and_kminusq_energy_envelope():
    e = np.array([[0., 2., 2.], [0.3, 1., 3.]])
    f = np.array([[1., 0.3, 0.2], [0.8, 0.4, 0.]])
    maps = np.array([[0, 1], [1, 0]])
    np.testing.assert_array_equal(transition_spans(e, f, maps), [2.7, 3.])
    f[1, 2] = 0.21
    with pytest.raises(ValueError, match="nonincreasing"):
        transition_spans(e, f, maps)


def test_two_native_whitened_moments_bound_a_signed_transition_realization():
    rng = np.random.default_rng(52)
    t = np.array([0.8, 1.3, 2.0, 2.7, 3.4, 4.1])
    sign = np.array([-1, 1, -1, 1, 1, -1])
    b = (rng.normal(size=(3, 6)) + 1j * rng.normal(size=(3, 6))) / 3
    x0 = (b * sign) @ b.conj().T
    x1 = (b * t) @ b.conj().T
    signed = np.diag(sign) @ (np.diag(t) + b.conj().T @ b)
    roots = np.linalg.eigvals(signed)
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    put = lambda x: jax.device_put(x[None], NamedSharding(mesh, P(None, "x", "y")))
    with jax.enable_x64(True):
        norms = np.asarray(norm_program(mesh)(put(x0), put(x1)))
    np.testing.assert_allclose(norms[0], [min(np.linalg.norm(x), np.linalg.norm(x, np.inf)) for x in (x0, x1)], rtol=1e-13)
    ceiling, = bounds([t.max()], norms)
    assert max(abs(roots.imag)) < 1e-12 and max(abs(roots.real)) < ceiling
    np.testing.assert_allclose(bounds([3.], [[0.,0.]]),[3.])


def test_prefix_removal_keeps_complete_equal_frequency_poles_and_safe_inactive_columns():
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    p = np.array([[1., 4., 4., 144., 1.]])
    b = np.arange(10.).reshape(1,2,5)
    initial = np.array([[True, True, True, True, False]])
    with jax.enable_x64(True):
        k = supported_count(p[0], 4, 2.)
        rb, rp, active = mask_tail(mesh)(b, p, initial, k)
    assert k == 3
    np.testing.assert_array_equal(np.asarray(rb)[0,:,:k],b[0,:,:k])
    np.testing.assert_array_equal(np.asarray(rb)[0,:,k:],0.)
    np.testing.assert_array_equal(rp,[[1.,4.,4.,1.,1.]])
    np.testing.assert_array_equal(active,[[True,True,True,False,False]])
    with pytest.raises(ValueError, match='sorted'):
        supported_count([1.,9.,4.],3,2.)
