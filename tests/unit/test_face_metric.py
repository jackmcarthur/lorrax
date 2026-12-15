"""Independent checks of orbit scaling learned from L-BFGS secants."""

import numpy as np
import pytest

from centroid.face_metric import fit_diagonal


def _pairs():
    # Include fixed sites, one- and two-dimensional stabilizers, and general sites.
    active = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1], [1, 0, 1]] * 3, dtype=bool)
    movable = active[active.any(axis=1)]
    orbit = np.nonzero(movable)[0]
    k = np.repeat([0.01, 100.0], len(movable) // 2)
    # Every site's s_i.T y_i is one, regardless of the number of active coordinates.
    signs = np.random.default_rng(75).choice([-1.0, 1.0], size=(6, len(orbit)))
    S = signs / np.sqrt((movable.sum(axis=1) * k)[orbit])
    Y = S * k[orbit]
    rho = 1.0 / np.sum(S * Y, axis=1)
    return S, Y, rho, active, orbit, k


def test_orbit_scaling_and_fixed_sites():
    S, Y, rho, active, orbit, k = _pairs()
    apply = fit_diagonal(S, Y, rho, 6, 0, active)
    # Both folds have the same large contrast, so the exponent saturates at one.
    u, v = 1.0 / k, k
    expected = np.sqrt((u + 0.05 * u.mean()) / (v + 0.05 * v.mean()))
    x = np.linspace(-1.0, 1.0, S.shape[1])
    np.testing.assert_allclose(apply(x), expected[orbit] * x, atol=1e-14)
    assert x @ apply(x) > 0
    # Removing fixed orbits or changing the units of the objective leaves P unchanged.
    free = active[active.any(axis=1)]
    scaled = fit_diagonal(S, 1e-8 * Y, 1e8 * rho, 6, 0, free)
    np.testing.assert_allclose(scaled(x), apply(x), atol=1e-14)


@pytest.mark.parametrize("head", [0, 1, 4, 6])
def test_wrapped_history_and_unused_slots(head):
    S, Y, rho, active, _, _ = _pairs()
    S[0, 0] *= 2
    rho[0] = 1 / (S[0] @ Y[0])
    x = np.ones(S.shape[1])
    reference = fit_diagonal(S, Y, rho, 6, 0, active)(x)

    def ring(values):
        buffer = np.full((7, *values.shape[1:]), np.nan)
        buffer[np.arange(head - 6, head) % 7] = values
        return buffer

    apply = fit_diagonal(ring(S), ring(Y), ring(rho), 6, head, active)
    np.testing.assert_allclose(apply(x), reference, atol=1e-14)


def test_uninformative_or_unsafe_history_keeps_scalar_scaling():
    S, Y, rho, active, _, _ = _pairs()
    assert fit_diagonal(S, Y, rho, 2, 2, active) is None
    assert fit_diagonal(S, S, 1 / (S * S).sum(axis=1), 6, 0, active) is None
    assert fit_diagonal(S, Y, rho, 6, 0, np.zeros_like(active)) is None
    assert fit_diagonal(S, Y * 0, rho, 6, 0, active) is None
    # Alternating stiffness patterns do not transfer to the opposite fold.
    S[1::2], Y[1::2] = Y[1::2].copy(), S[1::2].copy()
    assert fit_diagonal(S, Y, rho, 6, 0, active) is None
    rho[0] = np.nan
    assert fit_diagonal(S, Y, rho, 6, 0, active) is None
