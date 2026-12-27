"""``solvers.moment_tail``: a positive tail from four moments, against the exact sum."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from solvers.moment_tail import (          # noqa: E402
    COMMON_NODES, COMMON_POLES, common_pole_residues, confine_zeroth, consistent_third,
    dynamic_sum, local_ops, ritz_vectors, shifted_sum, stationary_moments)


def _measure(n=12, lines=400, seed=0, top=6.0):
    """Random complex tail lines ``b_t`` at ``x_t >= 1``; ``M_k = sum b_t^+ x^k b_t``."""
    rng = np.random.default_rng(seed)
    x = 1.0 + rng.gamma(2.0, (top - 1.0) / 8.0, lines)
    b = (rng.standard_normal((lines, n)) + 1j * rng.standard_normal((lines, n)))
    b *= np.exp(-0.3 * x)[:, None] / np.sqrt(lines)
    return x, b


def _moments(x, b):
    return [jnp.asarray((b.conj().T * x**k) @ b)[None] for k in range(4)]


def _exact(x, b, shift):
    return (b.conj().T / (x + shift)) @ b


@pytest.mark.parametrize("shift", [0.0, 0.35, 1.1])
def test_shifted_sum_is_close_and_below(shift):
    x, b = _measure()
    a = np.asarray(shifted_sum(local_ops(), _moments(x, b), shift))[0]
    ref = _exact(x, b, shift)
    assert np.linalg.norm(a - ref) < 0.03 * np.linalg.norm(ref)
    assert np.linalg.eigvalsh(ref - a).min() > -1e-9 * np.linalg.norm(ref)   # variational


def _two_lines(n=5):
    """Four moments determine a measure with two lines per direction."""
    rng = np.random.default_rng(3)
    q0, q1 = (np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
              for _ in range(2))
    return np.r_[1.0 + rng.random(n), 3.0 + rng.random(n)], np.vstack([q0, 0.5 * q1])


def test_shifted_sum_is_exact_for_two_lines_per_direction():
    x, b = _two_lines()
    a = np.asarray(shifted_sum(local_ops(), _moments(x, b), 0.2))[0]
    np.testing.assert_allclose(a, _exact(x, b, 0.2), atol=1e-5)


@pytest.mark.parametrize("nu", [0.62, 2.675])
def test_dynamic_sum_is_the_sum_at_an_imaginary_frequency(nu):
    """``Re A(i nu)`` without a complex shift: exact for two lines, close for many, and
    the same number as the complex 2n x 2n Ritz problem."""
    for (x, b), bound in ((_two_lines(), 1e-5), (_measure(), 0.03)):
        ops, m = local_ops(), _moments(x, b)
        a = np.asarray(dynamic_sum(ops, m, shifted_sum(ops, m), nu))[0]
        ref = (b.conj().T * (x / (x**2 + nu**2))) @ b
        assert np.linalg.norm(a - ref) < bound * np.linalg.norm(ref)
        m0, m1, m2, m3 = (np.asarray(k)[0] for k in m)
        z = 1j * nu
        k = np.block([[m1 + z * m0, m2 + z * m1], [m2 + z * m1, m3 + z * m2]])
        g = np.vstack([m0, m1])
        ritz = g.conj().T @ np.linalg.solve(k, g)
        np.testing.assert_allclose(a, 0.5 * (ritz + ritz.conj().T), atol=2e-5 * np.linalg.norm(ref))


def test_real_moments_stay_real():
    """At q = -q everything is float64: a quarter of the work."""
    x, b = _measure()
    ops, m = local_ops(), _moments(x, b.real)
    m = [k.real for k in m]
    out = [confine_zeroth(ops, m), shifted_sum(ops, m, 0.3), dynamic_sum(ops, m, m[0], 0.6),
           *ritz_vectors(ops, m, 1.09)]
    assert {a.dtype for a in out} == {jnp.dtype(jnp.float64)}


def test_empty_directions_stay_empty():
    """Padding rows and truncated Coulomb roots enter as zero rows and columns."""
    x, b = _measure(n=8)
    b = np.hstack([b, np.zeros((len(b), 3))])
    a = np.asarray(shifted_sum(local_ops(), _moments(x, b)))[0]
    assert np.isfinite(a).all()
    assert np.abs(a[8:]).max() == 0.0 and np.abs(a[:, 8:]).max() == 0.0


@pytest.mark.parametrize("top, bound", [(6.0, 0.10), (3.0, 0.03), (2.0, 0.03)])
def test_confine_zeroth_leaves_exact_data_and_repairs_contamination(top, bound):
    """What the repair leaves is the width of the allowed interval, so it shrinks with
    the spread of the spectrum (mean x = 1.9, 1.4, 1.2 here)."""
    x, b = _measure(top=top)
    ops, m = local_ops(), _moments(x, b)
    ref = _exact(x, b, 0.0)

    def error(m0):
        got = np.asarray(shifted_sum(ops, [jnp.asarray(m0), *m[1:]]))[0]
        return np.linalg.norm(got - ref) / np.linalg.norm(ref)
    same = confine_zeroth(ops, m)
    width = np.linalg.norm(np.asarray(m[1]) - np.asarray(m[0]))
    assert np.linalg.norm(np.asarray(same) - np.asarray(m[0])) < 0.004 * width
    assert abs(error(same) - error(m[0])) < 0.002
    # Weight at x = 0 (an occupied pair, badly subtracted) enters M_0 only: too much of it,
    # and too much taken away.
    v = np.random.default_rng(1).standard_normal((12, 1))
    for size in (5.0, -0.1):
        bad = m[0] + size * jnp.asarray(v @ v.T)[None]
        assert error(confine_zeroth(ops, [bad, *m[1:]])) < bound
        assert not error(bad) < 3.0 * bound                         # the control: no repair, no answer


@pytest.mark.parametrize("x", [1.0, 1.4, 2.2, 4.0])
def test_common_poles_reproduce_one_transition(x):
    """``T(i nu) = x^2/(x^2+nu^2)`` and its self-energy integral ``x / (2 (X + x))``."""
    samples = [jnp.full((1, 1, 1), x**2 / (x**2 + nu**2)) for nu in COMMON_NODES]
    d = [float(dk[0, 0, 0]) for dk in common_pole_residues(local_ops(), samples)]
    for shift in (-0.2, 0.0, 0.4, 1.0):
        got = sum(dk * g / (2.0 * (shift + g)) for dk, g in zip(d, COMMON_POLES))
        assert abs(got - x / (2.0 * (shift + x))) < 0.01 * 0.5


@pytest.mark.parametrize("seed", [0, 1])
def test_stationary_moments_serve_other_measures(seed):
    """One set of matrices from an average measure, evaluated on measures close to it."""
    ops, rng, n = local_ops(), np.random.default_rng(seed), 10
    lines = 500
    x = 1.0 + rng.gamma(2.0, 0.5, lines)
    amp = np.exp(-0.3 * x)[:, None] / np.sqrt(lines)

    def draw():
        return amp * (rng.standard_normal((lines, n)) + 1j * rng.standard_normal((lines, n)))
    common = draw()
    states = [common + 0.35 * draw() for _ in range(6)]
    average = [sum(m) / 6 for m in zip(*(_moments(x, b) for b in states))]
    trials = [ritz_vectors(ops, average, g) for g in COMMON_POLES]
    # An interaction with poles between 0.2 and 3 edges and Hermitian common residues.
    v = (rng.standard_normal((n, 25)) + 1j * rng.standard_normal((n, 25))) / 5
    w = rng.uniform(0.2, 3.0, 25)
    d = [0.2 * (a + a.conj().T) for a in (rng.standard_normal((n, n))
                                          + 1j * rng.standard_normal((n, n)) for _ in range(3))]
    pad = np.zeros((n, 3))                                          # empty columns, energy 0
    s = stationary_moments(
        ops, trials, COMMON_POLES, vectors=jnp.asarray(np.hstack([v, pad]))[None],
        energies=jnp.asarray(np.r_[w, 0, 0, 0])[None], residues=[jnp.asarray(a)[None] for a in d])

    def exact(b):
        out = sum(np.sum(np.abs(b @ v[:, p]) ** 2 / (2 * w[p] * (x + w[p]))) for p in range(25))
        return out + sum(np.sum(np.einsum("tm,mn,tn->t", b, a, b.conj()).real * g / (2 * (x + g)))
                         for a, g in zip(d, COMMON_POLES))

    def traces(b, matrices):
        return sum(np.trace(np.asarray(m[0]) @ np.asarray(k[0])).real
                   for m, k in zip(matrices, _moments(x, b)))
    # <n|F^+|j> B <j|F|n> = Tr[B M]: b_t is the row <j|F|n>, M = b^+ b.
    ref = np.array([exact(b) for b in states])
    got = np.array([traces(b, s) for b in states])
    assert np.abs(got - ref).max() < 0.01 * np.abs(ref).max(), (got, ref)
    # Control: closing with the first two moments only is not enough.
    two = np.array([traces(b, s[:2]) for b in states])
    assert np.abs(two - ref).max() > 0.05 * np.abs(ref).max()


def test_consistent_third_repairs_single_directions():
    """Exact moments stay; where ``M_2^2 > M_1 M_3`` the sum falls back to its lower bound."""
    ops, (x, b) = local_ops(), _measure()
    moments = [jnp.asarray(m) for m in _moments(x, b)]
    m3 = np.asarray(consistent_third(ops, moments))[0]
    exact = np.asarray(moments[3])[0]
    assert np.linalg.norm(m3 - exact, 2) < 2e-3 * np.linalg.norm(exact, 2)
    a = np.asarray(shifted_sum(ops, moments))[0]
    repaired = np.asarray(shifted_sum(ops, [*moments[:3], jnp.asarray(m3)[None]]))[0]
    assert np.linalg.norm(repaired - a, 2) < 1e-3 * np.linalg.norm(a, 2)

    m0, m1, m2 = (np.asarray(m)[0] for m in moments[:3])
    floor = m2 @ np.linalg.inv(m1) @ m2                             # the least M_3 allowed
    v = np.linalg.eigh(exact)[1][:, -1:]
    size = (v.conj().T @ exact @ v).real.item()
    for violation in (0.03, 0.08, 0.13, 0.25):
        gap = (v.conj().T @ (exact - floor) @ v).real.item()
        bad = exact - (gap + violation * size) * v @ v.conj().T
        assert np.linalg.eigvalsh(bad - floor)[0] < 0.0
        fixed = np.asarray(consistent_third(ops, [*moments[:3], jnp.asarray(bad)[None]]))[0]
        assert np.linalg.eigvalsh(fixed - floor)[0] > -1e-9 * size
        got = np.asarray(shifted_sum(ops, [*moments[:3], jnp.asarray(fixed)[None]]))[0]
        least = m0 @ np.linalg.inv(m1) @ m0
        assert np.linalg.eigvalsh(got - least)[0] > -1e-5 * np.linalg.norm(a, 2)
        assert np.linalg.eigvalsh(got - a)[-1] < 0.06 * np.linalg.norm(a, 2), violation
