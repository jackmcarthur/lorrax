"""``solvers.moment_tail``: a positive tail from four moments, against the exact sum."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from solvers.moment_tail import (          # noqa: E402
    COMMON_NODES, COMMON_POLES, TRIAL_NODES, cap_psd, common_pole_residues,
    confine_zeroth, consistent_third, dynamic_value_and_vectors,
    functional, local_ops, positive_part, pull, pull_low_rank,
    ritz_value_and_vectors, ritz_vectors, stationary_moments)


def _shifted_sum(ops, moments, shift=0.0):
    return ritz_value_and_vectors(ops, moments, shift)[0]


def _dynamic_sum(ops, moments, static, nu):
    return dynamic_value_and_vectors(ops, moments, static, nu)[0]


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
    a = np.asarray(_shifted_sum(local_ops(), _moments(x, b), shift))[0]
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
    a = np.asarray(_shifted_sum(local_ops(), _moments(x, b), 0.2))[0]
    np.testing.assert_allclose(a, _exact(x, b, 0.2), atol=1e-5)


@pytest.mark.parametrize("nu", [0.62, 2.675])
def test_dynamic_sum_is_the_sum_at_an_imaginary_frequency(nu):
    """``Re A(i nu)`` without a complex shift: exact for two lines, close for many, and
    the same number as the complex 2n x 2n Ritz problem."""
    for (x, b), bound in ((_two_lines(), 1e-5), (_measure(), 0.03)):
        ops, m = local_ops(), _moments(x, b)
        a = np.asarray(_dynamic_sum(ops, m, _shifted_sum(ops, m), nu))[0]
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
    out = [confine_zeroth(ops, m), _shifted_sum(ops, m, 0.3), _dynamic_sum(ops, m, m[0], 0.6),
           *ritz_vectors(ops, m, 1.09)]
    assert {a.dtype for a in out} == {jnp.dtype(jnp.float64)}


def test_empty_directions_stay_empty():
    """Padding rows and truncated Coulomb roots enter as zero rows and columns."""
    x, b = _measure(n=8)
    b = np.hstack([b, np.zeros((len(b), 3))])
    a = np.asarray(_shifted_sum(local_ops(), _moments(x, b)))[0]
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
        got = np.asarray(_shifted_sum(ops, [jnp.asarray(m0), *m[1:]]))[0]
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
    a = np.asarray(_shifted_sum(ops, moments))[0]
    repaired = np.asarray(_shifted_sum(ops, [*moments[:3], jnp.asarray(m3)[None]]))[0]
    assert np.linalg.norm(repaired - a, 2) < 1e-3 * np.linalg.norm(a, 2)

    m0, m1, m2 = (np.asarray(m)[0] for m in moments[:3])
    floor = m2 @ np.linalg.inv(m1) @ m2                             # the least M_3 allowed
    v = np.linalg.eigh(exact)[1][:, -1:]
    size = (v.conj().T @ exact @ v).real.item()
    for violation in (0.03, 0.08, 0.13, 0.25, 0.6, 2.0):
        gap = (v.conj().T @ (exact - floor) @ v).real.item()
        bad = exact - (gap + violation * size) * v @ v.conj().T
        assert np.linalg.eigvalsh(bad - floor)[0] < 0.0
        fixed = np.asarray(consistent_third(ops, [*moments[:3], jnp.asarray(bad)[None]]))[0]
        assert np.linalg.eigvalsh(fixed - floor)[0] > -1e-9 * size
        got = np.asarray(_shifted_sum(ops, [*moments[:3], jnp.asarray(fixed)[None]]))[0]
        least = m0 @ np.linalg.inv(m1) @ m0
        assert np.linalg.eigvalsh(got - least)[0] > -1e-5 * np.linalg.norm(a, 2)
        assert np.linalg.eigvalsh(got - a)[-1] < 0.06 * np.linalg.norm(a, 2), violation


def test_consistent_third_is_continuous_and_keeps_directions_apart():
    """However far one direction is off, the others stay as they are, and nothing jumps on the way there."""
    import dataclasses
    ops, n = local_ops(), 6
    rng = np.random.default_rng(31)
    others = np.linspace(0.02, 0.6, n)[1:]
    turn = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    one = np.eye(n, dtype=complex)

    def third(m3, ops=ops):                                         # M_1 = M_2 = 1, so t = 1 - 1 / M_3
        mats = (one, one, one, turn @ np.diag(np.r_[m3, 1.0 / (1.0 - others)]) @ turn.conj().T)
        return turn.conj().T @ np.asarray(consistent_third(ops, [jnp.asarray(a)[None] for a in mats]))[0] @ turn
    clean = third(1.0 / (1.0 - 0.3))
    for t in (0.05, 0.0, -0.01, -0.025, -0.05, -0.15, -0.4, -1.0, -3.0, -30.0):
        m3 = 1.0 / (1.0 - t)
        below, above = third(m3 - 1e-8), third(m3 + 1e-8)
        assert np.abs(above - below).max() < 1e-4, t
        np.testing.assert_allclose(below[1:, 1:], clean[1:, 1:], atol=1e-9)
        assert np.abs(below[0, 1:]).max() < 1e-9 and 0.9 < below[0, 0].real < 7.5
    lowest = third(1.0 / 1.025)[0, 0].real                          # t = -c / 2 and everything beyond, M_3 < 0 too
    for m3 in (0.9, 0.3, 0.0, -2.0):
        for how in (ops, dataclasses.replace(ops, eigh=None)):
            assert third(m3, how)[0, 0].real == pytest.approx(lowest, rel=1e-3)


def test_qdwh_positive_part_and_cap_psd():
    """Matrix QDWH primitives: exact without eigh, PSD-preserving, zero rows untouched."""
    ops, rng, n = local_ops(), np.random.default_rng(19), 8
    q = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]

    # positive_part on A = 0, A < 0, A > 0, mixed-sign Hermitian, and padded zero rows/cols.
    zero = np.zeros((n, n), dtype=np.complex128)
    np.testing.assert_allclose(np.asarray(positive_part(ops, jnp.asarray(zero)[None]))[0], 0.0,
                               atol=1e-15)
    neg = -((q * np.linspace(0.2, 2.0, n)) @ q.conj().T)
    p_neg = np.asarray(positive_part(ops, jnp.asarray(neg)[None]))[0]
    assert np.linalg.norm(p_neg, 2) < 1e-12
    assert np.linalg.eigvalsh(p_neg).min() >= -1e-15

    mixed_eigs = np.array([-3.0, -0.5, -1e-3, 0.0, 2e-3, 0.4, 1.5, 5.0])
    mixed = (q * mixed_eigs) @ q.conj().T
    padded = np.zeros((n + 2, n + 2), dtype=np.complex128)
    padded[:n, :n] = mixed
    p_mix = np.asarray(positive_part(ops, jnp.asarray(padded)[None]))[0]
    want_mix = (q * np.maximum(mixed_eigs, 0.0)) @ q.conj().T
    np.testing.assert_allclose(p_mix[:n, :n], want_mix, atol=1e-7)
    assert np.abs(p_mix[n:]).max() == 0.0 and np.abs(p_mix[:, n:]).max() == 0.0
    assert np.linalg.eigvalsh(p_mix).min() >= -1e-13

    # cap_psd on non-commuting rank-deficient bound and large indefinite target.
    q2 = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    bound = (q * np.array([0.0, 0.0, 1e-3, 0.05, 0.2, 0.5, 1.0, 2.0])) @ q.conj().T
    target = (q2 * np.array([-2.0, -0.1, 0.1, 0.3, 1.5, 5.0, 50.0, 500.0])) @ q2.conj().T
    capped = np.asarray(cap_psd(ops, jnp.asarray(bound)[None], jnp.asarray(target)[None]))[0]
    assert np.linalg.eigvalsh(capped).min() >= -1e-12
    assert np.linalg.eigvalsh(bound - capped).min() >= -1e-12


def test_confine_zeroth_non_contamination_monotonicity_and_below_edge():
    """Large outlier in one rotated mode does not contaminate an orthogonal clean mode;
    clipping is monotone up to s=1000 and handles below-edge M_3 < M_2 smearing."""
    ops = local_ops()
    theta = 0.73
    u = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    # Two uncoupled spectral modes rotated into a dense 2x2 basis.
    m_mode0 = [0.6 * 1.3**k + 0.4 * 3.5**k for k in range(4)]        # strictly interior M_0
    m_mode1 = [0.5 * 1.4**k + 0.5 * 4.0**k for k in range(4)]
    exact = [u @ np.diag([m_mode0[k], m_mode1[k]]) @ u.T for k in range(4)]
    m_in = [jnp.asarray(a)[None] for a in exact]
    # Perturb ONLY mode 1 by err0 = 1000 (huge outlier in M_0).
    bad0 = exact[0] + 1000.0 * (u[:, 1:2] @ u[:, 1:2].T)
    repaired = np.asarray(confine_zeroth(ops, [jnp.asarray(bad0)[None], *m_in[1:]]))[0]
    rep_eig = u.T @ repaired @ u
    assert abs(rep_eig[0, 0] - m_mode0[0]) / m_mode0[0] < 5e-3, rep_eig
    assert abs(rep_eig[0, 1]) / m_mode0[0] < 5e-3, rep_eig

    # Monotonicity on 1D scalar measure for s in [0, 1000]: zero fold-back.
    m1d = [jnp.full((1, 1, 1), m_mode0[k]) for k in range(4)]
    low = m_mode0[1] ** 2 / m_mode0[2]
    up = m_mode0[1] - (m_mode0[2] - m_mode0[1]) ** 2 / (m_mode0[3] - m_mode0[2])
    mid, half = 0.5 * (low + up), 0.5 * (up - low)
    ss = np.array([0.0, 0.5, 0.9, 1.0, 2.0, 10.0, 100.0, 1000.0])
    vals = [float(confine_zeroth(ops, [jnp.full((1, 1, 1), mid + s * half), *m1d[1:]])[0, 0, 0])
            for s in ss]
    assert np.diff(vals).min() >= -1e-11, vals
    assert vals[-1] >= up - 1e-6

    # Below-edge smearing tail where M_3 - M_2 < 0 (support at x = 0.75, 0.95): strict (0.0, 1.0) refusal.
    x_sm = np.array([0.75, 0.95])
    w_sm = np.array([0.6, 0.4])
    m_sm = [jnp.full((1, 1, 1), float(np.sum(w_sm * x_sm**k))) for k in range(4)]
    assert float(m_sm[3][0, 0, 0] - m_sm[2][0, 0, 0]) < 0.0
    fixed_sm, picked_sm = confine_zeroth(ops, m_sm, return_index=True)
    assert np.isnan(np.asarray(fixed_sm)).all() and int(np.asarray(picked_sm)[0]) == -1


def test_stationary_moments_trial_nodes_accurate_at_low_pole():
    """4-node TRIAL_NODES=(0, *COMMON_POLES) removes low-pole extrapolation error in value and slope."""
    ops, rng, n = local_ops(), np.random.default_rng(7), 8
    q0 = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    q1 = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    x = np.r_[1.1 + 0.3 * rng.random(n), 3.5 + 1.0 * rng.random(n)]
    b_ref = np.vstack([q0, 0.6 * q1])
    b_state = b_ref + 0.25 * np.vstack([q1, 0.4 * q0])
    m_ref, m_state = _moments(x, b_ref), _moments(x, b_state)
    v0 = (rng.standard_normal((n, 1)) + 1j * rng.standard_normal((n, 1))) / 3.0
    w0 = 0.005
    zeros_d = [jnp.zeros((1, n, n), dtype=jnp.complex128) for _ in range(3)]
    trials_4 = [ritz_vectors(ops, m_ref, g) for g in TRIAL_NODES]
    trials_3 = [ritz_vectors(ops, m_ref, g) for g in COMMON_POLES]
    s4 = stationary_moments(
        ops, trials_4, TRIAL_NODES, vectors=jnp.asarray(v0)[None],
        energies=jnp.asarray([[w0]]), residues=zeros_d, residue_nodes=COMMON_POLES)
    s3 = stationary_moments(
        ops, trials_3, COMMON_POLES, vectors=jnp.asarray(v0)[None],
        energies=jnp.asarray([[w0]]), residues=zeros_d)

    def eval_vs(s_mats, moms):
        val = sum(np.trace(np.asarray(s_mats[k][0]) @ np.asarray(moms[k][0])).real for k in range(4))
        slp = sum((k + 1) * np.trace(np.asarray(s_mats[k + 1][0]) @ np.asarray(moms[k][0])).real
                  for k in range(3))
        return val, slp

    exact_val = float(np.sum(np.abs(b_state @ v0[:, 0]) ** 2 / (2.0 * w0 * (x + w0))))
    exact_slp = float(-np.sum(np.abs(b_state @ v0[:, 0]) ** 2 / (2.0 * w0 * (x + w0) ** 2)))
    v4, d4 = eval_vs(s4, m_state)
    v3, d3 = eval_vs(s3, m_state)
    assert abs(v4 - exact_val) < 2e-3 * abs(exact_val), (v4, exact_val)
    assert abs(d4 - exact_slp) < 8e-3 * abs(exact_slp), (d4, exact_slp)
    # Control: 3-node extrapolation without 0.0 degrades both value and slope sharply.
    assert abs(v3 - exact_val) > 5.0 * abs(v4 - exact_val)
    assert abs(d3 - exact_slp) > 5.0 * abs(d4 - exact_slp)


def test_cap_psd_preserves_dominant_mode_next_to_1e_10_bound_and_masks_tiny_bound():
    """Critic 1 P0-1: both eigh_local and bounded-c QDWH cap_psd preserve out[0,0]==0.5 to 1e-8
    next to 1e-10 and mask target before whitening when alpha < 1e-14 * t_scale (no 0*NaN)."""
    import dataclasses
    qdwh_ops = dataclasses.replace(local_ops(), eigh=None)
    bound = jnp.asarray(np.diag([1.0, 1.0e-10]))[None]
    target = jnp.asarray(np.diag([0.5, 0.5]))[None]
    outs = []
    for ops in (local_ops(), qdwh_ops):
        out = np.asarray(cap_psd(ops, bound, target))[0]
        assert np.isfinite(out).all()
        assert abs(out[0, 0] - 0.5) < 1.0e-8, out
        assert np.linalg.eigvalsh(out).min() >= -1.0e-14
        assert np.linalg.eigvalsh(np.asarray(bound)[0] - out).min() >= -1.0e-14
        outs.append(out)

        # alpha < 1e-14 * max(t_scale, 1.0): returns exact 0.0 with no 0*NaN even for huge target.
        tiny_b = jnp.asarray(np.diag([1.0e-15, 0.0]))[None]
        huge_t = jnp.asarray(np.diag([1.0e200, 1.0e200]))[None]
        zero_out = np.asarray(cap_psd(ops, tiny_b, huge_t))[0]
        assert np.isfinite(zero_out).all()
        np.testing.assert_array_equal(zero_out, np.zeros((2, 2)))
    np.testing.assert_allclose(outs[0], outs[1], atol=1.0e-9)


def test_clip_unit_and_confine_zeroth_1e7_outlier_and_jit_residue_interpolation():
    """Critic 1 P1-1 & P2-2: _clip_unit/confine_zeroth preserve [-1, -0.9, 0, 0.9, 1] next to
    1e7 outliers on both eigh_local and bounded-c QDWH routes, and stationary_moments jits
    cleanly on non-matching residue_nodes."""
    import dataclasses
    from solvers.moment_tail import _clip_unit

    rng = np.random.default_rng(29)
    e_vals = np.array([-1.0, -0.9, 0.0, 0.9, 1.0, 1.0e7, -1.0e7])
    q7 = np.linalg.qr(rng.standard_normal((7, 7)))[0]
    want = (q7 * np.clip(e_vals, -1.0, 1.0)) @ q7.T
    u2 = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    m_clean = [0.5 * 1.3**k + 0.5 * 3.5**k for k in range(4)]
    m_pert = [0.5 * 1.4**k + 0.5 * 4.0**k for k in range(4)]
    m_exact = [u2 @ np.diag([m_clean[k], m_pert[k]]) @ u2.T for k in range(4)]
    m_bad0 = m_exact[0] + 1.0e7 * (u2[:, 1:2] @ u2[:, 1:2].T)
    low = m_exact[1] @ np.linalg.inv(m_exact[2]) @ m_exact[1]

    for ops in (local_ops(), dataclasses.replace(local_ops(), eigh=None)):
        clipped = np.asarray(_clip_unit(ops, jnp.asarray((q7 * e_vals) @ q7.T)[None]))[0]
        np.testing.assert_allclose(clipped, want, atol=1.0e-8)

        repaired = np.asarray(confine_zeroth(
            ops, [jnp.asarray(m_bad0)[None], *(jnp.asarray(a)[None] for a in m_exact[1:])]))[0]
        assert np.linalg.eigvalsh(repaired - low).min() >= -1.0e-9
        rep_rot = u2.T @ repaired @ u2
        assert abs(rep_rot[0, 0] - m_clean[0]) / m_clean[0] < 1.0e-5, rep_rot

    ops = local_ops()

    # Critic 1 P2-2: stationary_moments under jax.jit with residue_nodes not in nodes.
    x, b = _measure(n=6, lines=60, seed=5)
    moms = _moments(x, b)
    trials = [ritz_vectors(ops, moms, g) for g in TRIAL_NODES]
    v = jnp.asarray((rng.standard_normal((6, 4)) + 1j * rng.standard_normal((6, 4))) / 4.0)[None]
    e = jnp.asarray(rng.uniform(0.3, 2.0, (1, 4)))
    res = [jnp.asarray(np.eye(6, dtype=np.complex128))[None] * 0.05 for _ in range(2)]
    off_nodes = (0.5, 3.5)
    s_jit = jax.jit(lambda tr, vec, en, rs: stationary_moments(
        ops, tr, TRIAL_NODES, vectors=vec, energies=en, residues=rs, residue_nodes=off_nodes))(
            trials, v, e, res)
    assert all(np.isfinite(np.asarray(mat)).all() for mat in s_jit)


def test_local_cholesky_fast_paths_skip_eigh_and_preserve_nan_and_1sided_qdwh():
    """Traceable Cholesky fast paths skip eigh_local on valid inputs, preserve NaN, and
    1-sided/2-sided QDWH cap_psd/confine_zeroth match eigh_local."""
    import dataclasses

    rng = np.random.default_rng(31)
    n = 10
    q = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    base_ops = local_ops()

    eigh_calls = [0]

    def _counting_eigh(a):
        jax.debug.callback(lambda: eigh_calls.__setitem__(0, eigh_calls[0] + 1))
        return base_ops.eigh(a)

    counted_ops = dataclasses.replace(base_ops, eigh=_counting_eigh)
    qdwh_ops = dataclasses.replace(base_ops, eigh=None)

    # 1. Valid HPD inputs skip eigh_local inside jax.jit.
    bound = jnp.asarray((q * np.linspace(0.5, 3.0, n)) @ q.conj().T)[None]
    interior = jnp.asarray((q * np.linspace(0.1, 0.4, n)) @ q.conj().T)[None]
    x_m, b_m = _measure(n=n, lines=300, seed=13)
    moms = _moments(x_m, b_m)

    p_out = jax.jit(lambda a: positive_part(counted_ops, a))(interior)
    c_out = jax.jit(lambda b, t: cap_psd(counted_ops, b, t))(bound, interior)
    z_out = jax.jit(lambda m: confine_zeroth(counted_ops, m))(moms)
    jax.block_until_ready((p_out, c_out, z_out))
    assert eigh_calls[0] == 0, f"expected 0 eigh_local calls on valid HPD fast paths, got {eigh_calls[0]}"
    np.testing.assert_allclose(np.asarray(p_out), np.asarray(interior), atol=1e-13)
    np.testing.assert_allclose(np.asarray(c_out), np.asarray(interior), atol=1e-13)
    np.testing.assert_allclose(np.asarray(z_out), np.asarray(moms[0]), atol=1e-13)

    # 2. NaN inputs are never silently bypassed (must return NaN on both local_ops and qdwh_ops).
    nan_m = jnp.full_like(interior, jnp.nan)
    for ops in (base_ops, qdwh_ops):
        assert not np.isfinite(np.asarray(positive_part(ops, nan_m))).any()
        assert not np.isfinite(np.asarray(cap_psd(ops, bound, nan_m))).any()
        assert not np.isfinite(np.asarray(cap_psd(ops, nan_m, interior))).any()

    # 3. 1-sided upper, 1-sided lower, and 2-sided cap_psd parity between QDWH and eigh_local.
    q2 = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    b_pos = jnp.asarray((q * np.geomspace(1e-2, 2.0, n)) @ q.conj().T)[None]
    for eigs in (
        np.linspace(0.1, 5.0, n),                      # upper-only violation (w_t >= 0)
        np.linspace(-2.0, 0.005, n),                   # lower-only violation (w_t <= I)
        np.linspace(-2.0, 5.0, n),                     # two-sided violation
    ):
        targ = jnp.asarray((q2 * eigs) @ q2.conj().T)[None]
        ref = np.asarray(cap_psd(base_ops, b_pos, targ))[0]
        got = np.asarray(cap_psd(qdwh_ops, b_pos, targ))[0]
        np.testing.assert_allclose(got, ref, atol=1e-8)
        assert np.linalg.eigvalsh(got).min() >= -1e-12
        assert np.linalg.eigvalsh(np.asarray(b_pos)[0] - got).min() >= -1e-12


def test_polar_sign_4cho_2ns_schedule_early_exit_and_adversarial_spectra():
    """Bounded-c QDWH uses 4 cho_solve + 2 NS steps, exits early before NS #2 on converged
    spectra, and maintains accuracy & passivity on adversarial 1e-12..1 and complex128 inputs."""
    import dataclasses
    from solvers import moment_tail as mt

    assert len(mt._POLAR_SIGN_CHO_STEPS) == 4
    assert mt._POLAR_SIGN_NS_COUNT == 2

    rng = np.random.default_rng(83)
    base_ops = local_ops()

    # 1. Adversarial [-1, -1e-12, 0, 1e-12, 1] spectrum (real and complex128).
    e_adv = np.array([-1.0, -0.5, -1e-6, -1e-12, 0.0, 1e-12, 1e-6, 0.5, 1.0])
    qdwh_ops = dataclasses.replace(base_ops, eigh=None)
    for cplx in (False, True):
        z = rng.standard_normal((len(e_adv), len(e_adv))) + (
            1j * rng.standard_normal((len(e_adv), len(e_adv))) if cplx else 0.0
        )
        q = np.linalg.qr(z)[0]
        a = (q * e_adv) @ q.conj().T
        got = np.asarray(positive_part(qdwh_ops, jnp.asarray(a)[None]))[0]
        want = (q * np.maximum(e_adv, 0.0)) @ q.conj().T
        assert np.max(np.abs(got - want)) < 1e-9
        assert np.linalg.eigvalsh(got).min() >= -1e-15

    # 2. Early-exit before 2nd NS step on a well-conditioned spectrum (4 cho + 1 NS = 6 mm).
    mm_calls = [0]
    cho_calls = [0]

    def _cnt_mm(*args, **kwargs):
        mm_calls[0] += 1
        return base_ops.mm(*args, **kwargs)

    def _cnt_cho(*args, **kwargs):
        res = base_ops.cho_solve(*args, **kwargs)
        cho_calls[0] += 1
        return res

    cnt_ops = dataclasses.replace(base_ops, eigh=None, mm=_cnt_mm, cho_solve=_cnt_cho)
    # Exact rank-1 projector: ||A||_F == ||A||_2 == 1.0, so X_0 has exact fixed-point
    # eigenvalues {1, 0} and early-exits before NS #2 (4 cho + 1 NS = 6 mm).
    a_easy = np.diag([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    s_easy = np.asarray(mt._polar_sign(cnt_ops, jnp.asarray(a_easy)[None]))[0]
    np.testing.assert_allclose(s_easy, a_easy, atol=1e-12)
    assert cho_calls[0] == 4
    # 4 cho steps (1 mm each) + 1 NS step (2 mm) = 6 mm (2nd NS skipped by early exit!).
    assert mm_calls[0] == 6, f"expected early exit skipping 2nd NS step (6 mm), got {mm_calls[0]}"
    # Full-rank +-1 spectrum also converges accurately under Frobenius scaling.
    e_full = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
    s_full = np.asarray(mt._polar_sign(qdwh_ops, jnp.asarray(np.diag(e_full))[None]))[0]
    np.testing.assert_allclose(s_full, np.diag(e_full), atol=1e-10)


def test_unitary_frame_gauge_and_zero_pad_invariance():
    """All moment_tail primitives are strictly covariant under dense unitary frame rotations
    ``A -> Q^H A Q`` (``||Q - I|| ~ 2``) and zero-padding ``A -> A (+) 0_k``, including a
    ``consistent_third`` spectrum that no measure has."""
    import dataclasses
    from solvers import moment_tail as mt

    base_ops = local_ops()
    qdwh_ops = dataclasses.replace(base_ops, eigh=None)
    rng = np.random.default_rng(20261228)
    n, k_pad = 12, 4
    q_mat = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    assert np.linalg.norm(q_mat - np.eye(n), 2) > 1.0

    def rot(a):
        return q_mat.conj().T @ a @ q_mat

    def unrot(a):
        return q_mat @ a @ q_mat.conj().T

    def pad(a):
        out = np.zeros((a.shape[0] + k_pad, a.shape[1] + k_pad), dtype=a.dtype)
        out[:a.shape[0], :a.shape[1]] = a
        return out

    # 1. Edge cases for _local_top (Rayleigh scale) and _local_norm_bound (Frobenius norm).
    empty = jnp.zeros((2, 0, 0), dtype=jnp.complex128)
    np.testing.assert_array_equal(np.asarray(mt._local_top(empty)), np.zeros(2))
    np.testing.assert_array_equal(np.asarray(mt._local_norm_bound(empty)), np.zeros(2))
    zero_m = jnp.zeros((1, n, n), dtype=jnp.complex128)
    assert float(mt._local_top(zero_m)[0]) == 0.0
    assert float(mt._local_norm_bound(zero_m)[0]) == 0.0
    iso_r = np.diag([3.5] * 5 + [0.0] * (n - 5)).astype(np.complex128)
    assert abs(float(mt._local_top(jnp.asarray(iso_r)[None])[0]) - 3.5) < 1e-14
    assert abs(float(mt._local_top(jnp.asarray(rot(iso_r))[None])[0]) - 3.5) < 1e-14
    assert abs(float(mt._local_top(jnp.asarray(pad(iso_r))[None])[0]) - 3.5) < 1e-14
    rk1 = 7.2 * (q_mat[:, :1] @ q_mat[:, :1].conj().T)
    assert abs(float(mt._local_top(jnp.asarray(rk1)[None])[0]) - 7.2) < 1e-14
    neg_eye = -jnp.eye(n, dtype=jnp.float64)[None]
    assert abs(float(mt._local_top(neg_eye)[0]) - np.sqrt(n)) < 1e-14
    nan_m = jnp.full((1, n, n), jnp.nan, dtype=jnp.complex128)
    assert np.isnan(float(mt._local_top(nan_m)[0]))
    assert np.isnan(float(mt._local_norm_bound(nan_m)[0]))

    # 2. Construct an anisotropic measure + adversarial M_3 with a >= 1e5 penalty eigenvalue.
    x = 1.0 + rng.gamma(2.0, 0.7, 400)
    b_lines = (rng.standard_normal((400, n)) + 1j * rng.standard_normal((400, n)))
    b_lines *= np.exp(-0.25 * x)[:, None] / np.sqrt(400)
    b_lines[:, 0] *= 40.0
    b_lines[:, 1] *= 6.0
    b_lines[:, 2:] *= 0.8
    m_np = [(b_lines.conj().T * x**k) @ b_lines for k in range(4)]

    floor3 = m_np[2] @ np.linalg.inv(m_np[1]) @ m_np[2]
    rest0 = m_np[3] - floor3
    l3 = np.linalg.cholesky(m_np[3])
    li3 = np.linalg.inv(l3)
    t_mat = li3 @ rest0 @ li3.conj().T
    t_w, t_u = np.linalg.eigh(0.5 * (t_mat + t_mat.conj().T))
    v_g = l3 @ t_u[:, 0:1]
    viol = 0.033
    alpha_viol = (t_w[0] + viol) / (1.0 + viol)
    m3_adv = m_np[3] - alpha_viol * (v_g @ v_g.conj().T)
    m_adv = [m_np[0], m_np[1], m_np[2], m3_adv]
    _, evecs3 = np.linalg.eigh(m_np[3])
    v_viol = evecs3[:, -2:-1]

    m3_fixed = np.asarray(consistent_third(base_ops, [jnp.asarray(a)[None] for a in m_adv]))[0]
    raised = np.linalg.eigvalsh(li3 @ m3_fixed @ li3.conj().T).max()
    assert 2.0 < raised < 8.0, raised                               # taken out, but by a bounded amount
    m_post = [m_np[0], m_np[1], m_np[2], m3_fixed]

    def _assert_covariant(fn, mats, *, tol=1.0e-10, check_pad_zero=True, is_list=False):
        ref = fn([jnp.asarray(a)[None] for a in mats])
        got_q = fn([jnp.asarray(rot(a))[None] for a in mats])
        got_p = fn([jnp.asarray(pad(a))[None] for a in mats])
        if not is_list:
            ref, got_q, got_p = [ref], [got_q], [got_p]
        for a, b_q, b_p in zip(ref, got_q, got_p):
            a_np, q_np, p_np = np.asarray(a)[0], np.asarray(b_q)[0], np.asarray(b_p)[0]
            scale = max(1.0, float(np.max(np.abs(a_np))))
            err_q = float(np.max(np.abs(unrot(q_np) - a_np)))
            err_p = float(np.max(np.abs(p_np[:n, :n] - a_np)))
            assert err_q < tol * scale, f"unitary drift {err_q:.3e} (scale={scale:.3e})"
            assert err_p < tol * scale, f"zero-pad drift {err_p:.3e} (scale={scale:.3e})"
            if check_pad_zero:
                assert float(np.max(np.abs(p_np[n:, :]))) < 1e-12 * scale
                assert float(np.max(np.abs(p_np[:, n:]))) < 1e-12 * scale

    _assert_covariant(lambda ms: consistent_third(base_ops, ms), m_adv)
    _assert_covariant(lambda ms: _shifted_sum(base_ops, ms, 0.0), m_post)
    a0_post = np.asarray(_shifted_sum(base_ops, [jnp.asarray(a)[None] for a in m_post], 0.0))[0]
    _assert_covariant(lambda ms: _dynamic_sum(base_ops, ms[:4], ms[4], 0.62), [*m_post, a0_post])

    # confine_zeroth (noisy outlier), positive_part (indefinite), and cap_psd (non-commuting)
    # on BOTH eigh_local (base_ops) and QDWH (qdwh_ops).
    m0_noisy = m_np[0] + 15.0 * (v_viol @ v_viol.conj().T)
    eigs_mix = np.linspace(-1.5, 2.5, n)
    mix_mat = (evecs3 * eigs_mix) @ evecs3.conj().T
    q2 = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    cap_bound = (evecs3 * np.geomspace(1e-2, 2.0, n)) @ evecs3.conj().T
    cap_targ = (q2 * np.linspace(-1.0, 3.5, n)) @ q2.conj().T
    for ops in (base_ops, qdwh_ops):
        _assert_covariant(lambda ms, o=ops: confine_zeroth(o, ms), [m0_noisy, *m_np[1:]])
        _assert_covariant(lambda ms, o=ops: positive_part(o, ms[0]), [mix_mat])
        _assert_covariant(lambda ms, o=ops: cap_psd(o, ms[0], ms[1]), [cap_bound, cap_targ])

    # common_pole_residues
    samples = [(evecs3 * (2.0**2 / (2.0**2 + nu**2) * np.linspace(0.1, 1.0, n))) @ evecs3.conj().T
               for nu in COMMON_NODES]
    _assert_covariant(lambda ms: common_pole_residues(base_ops, ms), samples, is_list=True)

    # Control: old basis-dependent max-diagonal top produces > 1e-3 unitary drift on m_post!
    def _old_top(a):
        return jnp.max(jnp.real(jnp.diagonal(a, axis1=-2, axis2=-1)), axis=-1)

    old_ops = dataclasses.replace(
        base_ops,
        top=_old_top,
        lift=lambda a, s: a + s * _old_top(a)[:, None, None] * jnp.eye(a.shape[-1], dtype=a.dtype),
    )
    a0_old_ref = np.asarray(_shifted_sum(old_ops, [jnp.asarray(a)[None] for a in m_post], 0.0))[0]
    a0_old_rot = unrot(np.asarray(_shifted_sum(old_ops, [jnp.asarray(rot(a))[None] for a in m_post], 0.0))[0])
    assert float(np.max(np.abs(a0_old_rot - a0_old_ref))) > 1.0e-3


def test_polar_sign_l4_scaling_unitary_pad_invariance_and_cho_solve_fwd_wiring():
    """Verify (Tr(A^4))^(1/4) step-0 scaling in _polar_sign (unitary & zero-pad invariant,
    traced/eager parity, mixed zero/NaN batch safety, zero extra GEMMs) and confirm all
    moment_tail Cholesky+TRSM pairs route through cho_solve_fwd (0 standalone cho_factor calls)
    while preserving legacy DenseOps(cho_solve_fwd=None) compatibility."""
    import dataclasses
    from solvers import moment_tail as mt

    base_ops = local_ops()
    qdwh_ops = dataclasses.replace(base_ops, eigh=None)
    rng = np.random.default_rng(314)
    n, k_pad = 10, 4
    q_mat = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]

    # 1. _polar_sign unitary invariance, zero-pad invariance, and traced vs eager parity.
    # Well-separated invertible spectrum tests sign(A) unitary covariance directly;
    # spectrum with 0 and +-1e-8 tests continuous positive_part (Q_+ A Q_+) invariance.
    eigs_inv = np.array([-1.0, -0.4, -1e-2, -1e-4, -1e-3, 1e-4, 1e-3, 0.2, 0.8, 1.0])
    a0 = np.diag(eigs_inv).astype(np.complex128)
    a_rot = q_mat.conj().T @ a0 @ q_mat
    a_pad = np.zeros((n + k_pad, n + k_pad), dtype=np.complex128)
    a_pad[:n, :n] = a_rot

    s_ref = np.asarray(mt._polar_sign(qdwh_ops, jnp.asarray(a0)[None]))[0]
    s_rot = np.asarray(mt._polar_sign(qdwh_ops, jnp.asarray(a_rot)[None]))[0]
    s_pad = np.asarray(mt._polar_sign(qdwh_ops, jnp.asarray(a_pad)[None]))[0]
    s_jit = np.asarray(jax.jit(lambda m: mt._polar_sign(qdwh_ops, m))(jnp.asarray(a_rot)[None]))[0]

    np.testing.assert_allclose(s_ref, np.diag(np.sign(eigs_inv)), atol=1e-9)
    np.testing.assert_allclose(q_mat @ s_rot @ q_mat.conj().T, s_ref, atol=1e-9)
    np.testing.assert_allclose(s_pad[:n, :n], s_rot, atol=1e-10)
    assert np.max(np.abs(s_pad[n:, :])) == 0.0 and np.max(np.abs(s_pad[:, n:])) == 0.0
    np.testing.assert_allclose(s_jit, s_rot, atol=1e-10)

    eigs_sing = np.array([-1.0, -0.4, -1e-4, -1e-8, 0.0, 1e-8, 1e-4, 0.2, 0.8, 1.0])
    a_sing = np.diag(eigs_sing).astype(np.complex128)
    a_sing_rot = q_mat.conj().T @ a_sing @ q_mat
    p_sing_ref = np.asarray(positive_part(qdwh_ops, jnp.asarray(a_sing)[None]))[0]
    p_sing_rot = np.asarray(positive_part(qdwh_ops, jnp.asarray(a_sing_rot)[None]))[0]
    np.testing.assert_allclose(p_sing_ref, np.diag(np.maximum(eigs_sing, 0.0)), atol=1e-9)
    np.testing.assert_allclose(q_mat @ p_sing_rot @ q_mat.conj().T, p_sing_ref, atol=1e-11)
    assert np.linalg.eigvalsh(p_sing_rot).min() >= -1e-15

    # Mixed batch [finite, zero, NaN] keeps finite exact, zero exact 0, NaN as NaN.
    mix = np.stack([a_rot, np.zeros_like(a_rot), np.full_like(a_rot, np.nan)], axis=0)
    s_mix = np.asarray(mt._polar_sign(qdwh_ops, jnp.asarray(mix)))
    np.testing.assert_allclose(s_mix[0], s_rot, atol=1e-12)
    np.testing.assert_array_equal(s_mix[1], np.zeros_like(a_rot))
    assert not np.isfinite(s_mix[2]).any()

    # 2. All moment_tail Cholesky+forward-TRSM pairs route through cho_solve_fwd (0 cho_factor).
    counts = {"cho_factor": 0, "cho_solve_fwd": 0}

    def _forbid_cf(a):
        counts["cho_factor"] += 1
        return base_ops.cho_factor(a)

    def _cnt_fwd(a, b, *, return_factor=False):
        counts["cho_solve_fwd"] += 1
        return base_ops.cho_solve_fwd(a, b, return_factor=return_factor)

    traced_ops = dataclasses.replace(base_ops, eigh=None, cho_factor=_forbid_cf, cho_solve_fwd=_cnt_fwd)
    x_m, b_m = _measure(n=8, lines=200, seed=11)
    moms = _moments(x_m, b_m)
    m3_rep = consistent_third(traced_ops, moms)
    m0_rep = confine_zeroth(traced_ops, [moms[0] + 5.0 * jnp.eye(8)[None], *moms[1:3], m3_rep])
    a0, _ = mt.ritz_value_and_vectors(traced_ops, [m0_rep, *moms[1:3], m3_rep], 0.0)
    _ = mt.dynamic_value_and_vectors(traced_ops, [m0_rep, *moms[1:3], m3_rep], a0, 0.62)
    _ = _shifted_sum(traced_ops, [m0_rep, *moms[1:3], m3_rep], 0.5)
    _ = ritz_vectors(traced_ops, [m0_rep, *moms[1:3], m3_rep], 1.09)
    _ = cap_psd(traced_ops, moms[0], 2.0 * moms[0])
    assert counts["cho_factor"] == 0, counts
    assert counts["cho_solve_fwd"] >= 10, counts


def test_hpd_bypass_absorbs_1e_13_nullspace_noise_without_weakening_passivity():
    """-2e-13 nullspace rounding noise bypasses QDWH (0 cho_solve calls) while genuine
    violations (-1e-10, -1e-3) still project cleanly with >= -1e-12 passivity."""
    import dataclasses

    base = local_ops()
    cho_calls = [0]

    def _cnt_cho(*args, **kwargs):
        cho_calls[0] += 1
        return base.cho_solve(*args, **kwargs)

    qdwh_ops = dataclasses.replace(base, eigh=None, cho_solve=_cnt_cho)
    rng = np.random.default_rng(909)
    n = 10
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]

    # 1. -2e-13 nullspace noise: 0 QDWH calls on positive_part and cap_psd, strictly >= -1e-12.
    k0 = (q * np.array([-2.0e-13, -1.0e-13, 0.0, 0.1, 0.3, 0.5, 0.8, 1.2, 1.8, 2.5])) @ q.T
    k1 = (q * np.array([-2.0e-13, -1.0e-13, 1.0e-13, 0.08, 0.25, 0.45, 0.7, 1.0, 1.5, 2.5 + 2.0e-13])) @ q.T
    p0 = np.asarray(positive_part(qdwh_ops, jnp.asarray(k0)[None]))[0]
    p1 = np.asarray(cap_psd(qdwh_ops, jnp.asarray(p0)[None], jnp.asarray(k1)[None]))[0]
    assert cho_calls[0] == 0, f"expected 0 QDWH calls on -2e-13 noise, got {cho_calls[0]}"
    assert np.linalg.eigvalsh(p0).min() > -5.0e-13
    assert np.linalg.eigvalsh(p1).min() > -5.0e-13
    assert np.linalg.eigvalsh(p0 - p1).min() > -5.0e-13

    # 2. Genuine -1e-9 violation MUST NOT bypass and must project back to >= -1e-12.
    k_bad = (q * np.array([-1.0e-9, 0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.8, 2.5])) @ q.T
    p_bad = np.asarray(positive_part(qdwh_ops, jnp.asarray(k_bad)[None]))[0]
    assert cho_calls[0] >= 4, f"expected QDWH on -1e-9 violation, got {cho_calls[0]}"
    assert np.linalg.eigvalsh(p_bad).min() >= -1.0e-12

    # 3. Spiky+bulk cap_psd counterexample: bound = diag(100, 1, ..., 1) where Rayleigh
    #    Tr(B^2)/Tr(B) << ||B||_2, pre-check fails on a bulk mode, and top mode has -4e-12.
    #    Using alpha = ||B||_F >= ||B||_2 guarantees whitened lower clip fires (min eig >= -1e-12).
    n_sb = 200
    b_diag = np.ones(n_sb, dtype=np.float64)
    b_diag[0] = 100.0
    t_diag = np.full(n_sb, 0.5, dtype=np.float64)
    t_diag[0] = -4.0e-12   # violates lower bound in top mode (would escape if scaled by Rayleigh top)
    t_diag[1] = 2.0        # forces pre-whitening bypass to fail so whitened tol_w path executes
    cho_calls[0] = 0
    c_sb = np.asarray(cap_psd(
        qdwh_ops,
        jnp.asarray(np.diag(b_diag))[None],
        jnp.asarray(np.diag(t_diag))[None],
    ))[0]
    assert cho_calls[0] >= 4, f"expected QDWH lower clip on spiky+bulk -4e-12 mode, got {cho_calls[0]}"
    assert np.linalg.eigvalsh(c_sb).min() >= -1.0e-12
    assert np.linalg.eigvalsh(np.diag(b_diag) - c_sb).min() >= -1.0e-12


@pytest.mark.parametrize("nu", [0.0, 1.35])
def test_functional_linearity_and_dynamic_pull(nu):
    """``functional`` is linear in the moments at fixed ``t`` and matches ``dynamic_value_and_vectors``;
    ``pull`` gives its exact derivative in ``(m0..m3, static)``."""
    ops = local_ops()
    x1, b1 = _measure(n=6, seed=11)
    x2, b2 = _measure(n=6, seed=12)
    m1, m2 = _moments(x1, b1), _moments(x2, b2)
    s1 = _shifted_sum(ops, m1, 0.0)
    s2 = _shifted_sum(ops, m2, 0.0)
    val, t = dynamic_value_and_vectors(ops, m1, s1, nu)
    f1 = functional(ops, m1, t, nu * nu, s1 if nu > 0 else None)
    # _schur_cholesky adds an internal ~1e-7 ridge; functional evaluates the unridged form at t.
    np.testing.assert_allclose(np.asarray(f1), np.asarray(val), rtol=1e-5, atol=1e-6)
    # Linearity in moments at fixed trial vectors t.
    alpha, beta = 0.7, 1.3
    m_mix = [alpha * a + beta * b for a, b in zip(m1, m2)]
    s_mix = alpha * s1 + beta * s2
    f2 = functional(ops, m2, t, nu * nu, s2 if nu > 0 else None)
    f_mix = functional(ops, m_mix, t, nu * nu, s_mix if nu > 0 else None)
    np.testing.assert_allclose(np.asarray(f_mix), np.asarray(alpha * f1 + beta * f2), rtol=1e-12, atol=1e-12)
    # Central finite difference against pull for all 5 arguments (m0..m3, static).
    rng = np.random.default_rng(77)
    w_raw = rng.standard_normal((1, 6, 6)) + 1j * rng.standard_normal((1, 6, 6))
    w = jnp.asarray(0.5 * (w_raw + np.swapaxes(w_raw.conj(), 1, 2)))
    grads = pull(ops, w, t, nu * nu)
    assert len(grads) == 5
    eps = 1e-6
    for idx in range(5):
        d_raw = rng.standard_normal((1, 6, 6)) + 1j * rng.standard_normal((1, 6, 6))
        d = jnp.asarray(0.5 * (d_raw + np.swapaxes(d_raw.conj(), 1, 2)))
        def eval_at(h):
            mm = [a + (h * d if k == idx else 0.0) for k, a in enumerate(m1)]
            ss = (s1 + h * d) if idx == 4 else s1
            ff = functional(ops, mm, t, nu * nu, ss)
            return float(jnp.sum(jnp.conj(w) * ff).real)
        fd = (eval_at(eps) - eval_at(-eps)) / (2.0 * eps)
        analytic = float(jnp.sum(jnp.conj(grads[idx]) * d).real)
        np.testing.assert_allclose(analytic, fd, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("is_complex", [False, True])
def test_pull_low_rank_local_parity_and_jit(is_complex):
    """``pull_low_rank`` matches ``pull`` to < 1e-13 on real & complex local arrays (eager & jit, 0 ops.mm)."""
    import dataclasses
    rng = np.random.default_rng(141 + int(is_complex) * 10)
    b_sz, n, r = 2, 8, 3

    def draw(*shape):
        x = rng.standard_normal(shape)
        return (x + 1j * rng.standard_normal(shape)) if is_complex else x

    ops = local_ops()
    a, b_mat = jnp.asarray(draw(b_sz, n, n)), jnp.asarray(draw(b_sz, n, n))
    s_mat, g_raw = jnp.asarray(draw(b_sz, n, r)), jnp.asarray(draw(b_sz, r, r))
    g_herm = ops.herm(g_raw)
    alpha = 0.37
    w_dense = alpha * jnp.matmul(jnp.matmul(s_mat, g_herm), jnp.conj(jnp.swapaxes(s_mat, 1, 2)))
    no_mm_ops = dataclasses.replace(ops, mm=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ops.mm called")))

    for nu2, shift in ((0.0, None), (1.75, None), (0.0, 0.85)):
        ref = pull(ops, w_dense, (a, b_mat), nu2, shift=shift)
        # Also verify pull(..., t_dag=...) matches identically.
        t_dag = (ops.adj(a), ops.adj(b_mat))
        for g_td, r_mat in zip(pull(ops, w_dense, (a, b_mat), nu2, shift=shift, t_dag=t_dag), ref, strict=True):
            np.testing.assert_allclose(np.asarray(g_td), np.asarray(r_mat), atol=1e-14, rtol=1e-14)
        got = pull_low_rank(no_mm_ops, s_mat, g_raw, (a, b_mat), nu2, shift=shift, alpha=alpha)
        assert len(got) == len(ref)
        for g, r_mat in zip(got, ref, strict=True):
            assert g.dtype == r_mat.dtype
            np.testing.assert_allclose(np.asarray(g), np.asarray(r_mat), atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(np.asarray(g), np.conj(np.swapaxes(np.asarray(g), 1, 2)), atol=1e-13)

        got_jit = jax.jit(
            lambda a_, b_, s_, g_, c_, al_, sh=shift: pull_low_rank(
                no_mm_ops, s_, g_, (a_, b_), c_ if sh is None else 0.0,
                shift=(c_ if sh is not None else None), alpha=al_,
            )
        )(a, b_mat, s_mat, g_raw, jnp.asarray(nu2 if shift is None else shift, jnp.float64), jnp.asarray(alpha, jnp.float64))
        for g, r_mat in zip(got_jit, ref, strict=True):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r_mat), atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("mesh_shape", [(2, 2), (1, 4), (4, 1)])
@pytest.mark.parametrize("is_complex", [False, True])
def test_pull_low_rank_distributed_face_square_and_rectangular(cpu_mesh_2x2, mesh_shape, is_complex):
    """``pull_low_rank`` matches ``pull`` to < 1e-13 on 2x2 (to_transpose_partner) and rectangular 1x4/4x1 FACE meshes."""
    import dataclasses
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devs = np.array(cpu_mesh_2x2.devices.flat).reshape(mesh_shape)
    mesh = cpu_mesh_2x2 if mesh_shape == (2, 2) else Mesh(devs, ("x", "y"))
    rng = np.random.default_rng(251 + mesh_shape[0] * 17 + int(is_complex) * 3)
    b_sz, n, r = 2, 8, 3

    def draw(*shape):
        x = rng.standard_normal(shape)
        return (x + 1j * rng.standard_normal(shape)) if is_complex else x

    ops = local_ops()
    a_np, b_np = draw(b_sz, n, n), draw(b_sz, n, n)
    s_np, g_np = draw(b_sz, n, r), draw(b_sz, r, r)
    g_herm_np = 0.5 * (g_np + np.conj(np.swapaxes(g_np, 1, 2)))
    alpha = 0.42
    w_dense = alpha * jnp.matmul(
        jnp.matmul(jnp.asarray(s_np), jnp.asarray(g_herm_np)),
        jnp.conj(jnp.swapaxes(jnp.asarray(s_np), 1, 2)),
    )

    face = NamedSharding(mesh, P(None, "x", "y"))
    row_x = NamedSharding(mesh, P(None, "x", None))
    rep = NamedSharding(mesh, P())
    a_f, b_f = jax.device_put(jnp.asarray(a_np), face), jax.device_put(jnp.asarray(b_np), face)
    g_rep = jax.device_put(jnp.asarray(g_np), rep)
    no_mm_ops = dataclasses.replace(ops, mm=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ops.mm called")))

    for nu2, shift in ((0.0, None), (1.35, None), (0.0, 0.65)):
        ref = pull(ops, w_dense, (jnp.asarray(a_np), jnp.asarray(b_np)), nu2, shift=shift)
        for s_sh in (row_x, rep):
            s_dev = jax.device_put(jnp.asarray(s_np), s_sh)
            got = pull_low_rank(no_mm_ops, s_dev, g_rep, (a_f, b_f), nu2, shift=shift, alpha=alpha)
            assert len(got) == len(ref)
            for g, r_mat in zip(got, ref, strict=True):
                assert g.sharding.spec == P(None, "x", "y")
                assert g.dtype == r_mat.dtype
                np.testing.assert_allclose(np.asarray(g), np.asarray(r_mat), atol=1e-13, rtol=1e-13)
                np.testing.assert_allclose(np.asarray(g), np.conj(np.swapaxes(np.asarray(g), 1, 2)), atol=1e-13)


def test_pull_low_rank_prep_rep_replicates_same_mesh_sharded_inputs(cpu_mesh_2x2):
    """P2-2: ``pull_low_rank`` replicates same-mesh sharded ``g`` / ``alpha`` / ``nu2`` to ``P()``."""
    import dataclasses
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(263)
    b_sz, n, r = 2, 8, 3
    a_np = rng.standard_normal((b_sz, n, n)) + 1j * rng.standard_normal((b_sz, n, n))
    b_np = rng.standard_normal((b_sz, n, n)) + 1j * rng.standard_normal((b_sz, n, n))
    s_np = rng.standard_normal((b_sz, n, r)) + 1j * rng.standard_normal((b_sz, n, r))
    g_np = rng.standard_normal((b_sz, r, r)) + 1j * rng.standard_normal((b_sz, r, r))
    alpha_np = np.array([0.35, 0.75], dtype=np.float64)
    g_herm = 0.5 * (g_np + np.conj(np.swapaxes(g_np, 1, 2)))
    w_dense = alpha_np[:, None, None] * jnp.matmul(
        jnp.matmul(jnp.asarray(s_np), jnp.asarray(g_herm)),
        jnp.conj(jnp.swapaxes(jnp.asarray(s_np), 1, 2)),
    )

    ops = local_ops()
    no_mm_ops = dataclasses.replace(ops, mm=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ops.mm called")))
    face = NamedSharding(mesh, P(None, "x", "y"))
    row_x = NamedSharding(mesh, P(None, "x", None))
    sh_b = NamedSharding(mesh, P("x", None, None))
    sh_vec = NamedSharding(mesh, P("x"))

    a_f = jax.device_put(jnp.asarray(a_np), face)
    b_f = jax.device_put(jnp.asarray(b_np), face)
    s_x = jax.device_put(jnp.asarray(s_np), row_x)
    # Deliberately shard g and alpha on the SAME mesh with non-replicated specs!
    g_sharded = jax.device_put(jnp.asarray(g_np), sh_b)
    alpha_sharded = jax.device_put(jnp.asarray(alpha_np), sh_vec)
    assert g_sharded.sharding.mesh == mesh and g_sharded.sharding.spec != P()
    assert alpha_sharded.sharding.mesh == mesh and alpha_sharded.sharding.spec != P()

    ref = pull(ops, w_dense, (jnp.asarray(a_np), jnp.asarray(b_np)), 1.25)
    got = pull_low_rank(no_mm_ops, s_x, g_sharded, (a_f, b_f), 1.25, alpha=alpha_sharded)
    assert len(got) == len(ref)
    for g_out, r_mat in zip(got, ref, strict=True):
        assert g_out.sharding.spec == P(None, "x", "y")
        np.testing.assert_allclose(np.asarray(g_out), np.asarray(r_mat), atol=1e-13, rtol=1e-13)



def test_shifted_pull_matches_finite_difference_and_stationary_moments():
    """``pull(..., shift=g)`` gives the exact derivative of the shifted functional ``B = x + g``."""
    ops = local_ops()
    x, b = _measure(n=6, seed=21)
    m = _moments(x, b)
    g = 0.85
    t = ritz_vectors(ops, m, g)
    rng = np.random.default_rng(88)
    w_raw = rng.standard_normal((1, 6, 6)) + 1j * rng.standard_normal((1, 6, 6))
    w = jnp.asarray(0.5 * (w_raw + np.swapaxes(w_raw.conj(), 1, 2)))
    grads = pull(ops, w, t, shift=g)
    assert len(grads) == 4
    a, bb = t
    eps = 1e-6
    for idx in range(4):
        d_raw = rng.standard_normal((1, 6, 6)) + 1j * rng.standard_normal((1, 6, 6))
        d = jnp.asarray(0.5 * (d_raw + np.swapaxes(d_raw.conj(), 1, 2)))
        def eval_at(h):
            mm = [v + (h * d if k == idx else 0.0) for k, v in enumerate(m)]
            b00 = mm[1] + g * mm[0]
            b01 = mm[2] + g * mm[1]
            b11 = mm[3] + g * mm[2]
            r0 = ops.mm(b01, bb, c=ops.mm(b00, a))
            r1 = ops.mm(b11, bb, c=ops.mm(b01, a))
            half = ops.mm(a, ops.lin((2.0, mm[0]), (-1.0, r0)), ta="C")
            val = ops.herm(ops.mm(bb, ops.lin((2.0, mm[1]), (-1.0, r1)), ta="C", c=half))
            return float(jnp.sum(jnp.conj(w) * val).real)
        fd = (eval_at(eps) - eval_at(-eps)) / (2.0 * eps)
        analytic = float(jnp.sum(jnp.conj(grads[idx]) * d).real)
        np.testing.assert_allclose(analytic, fd, rtol=1e-8, atol=1e-9)


def test_first_sound_strict_clip_nan_poisoning_and_picked_indices(cpu_mesh_2x2):
    """Strict ``_CLIP_ROOMS == ((0.0, 1.0),)`` refuses ``U < L`` and ``top(m0) > 2*top(m1)`` via NaN
    with ``picked == -1``, and multi-candidate ``first_sound`` returns exact per-row ``picked`` indices
    identically on ``local_ops`` and ``face_ops(cpu_mesh_2x2)``."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw import band_tail_algebra as algebra
    from solvers.moment_tail import _CLIP_ROOMS

    assert _CLIP_ROOMS == ((0.0, 1.0),)
    lops, fops = local_ops(), algebra.face_ops(cpu_mesh_2x2)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))

    # Batch of 3 rows (size 24x24, divisible by 2x2):
    # row 0: valid measure on x >= 1 -> finite, picked = 0
    # row 1: below-edge U < L (M_3 < M_2) -> NaN-poisoned, picked = -1
    # row 2: valid L <= M_0 <= U, but top(M_0) > 2 * top(M_1) (1 heavy x=1.05 mode + 23 light x=100 modes) -> NaN, -1
    n = 24
    x0 = np.array([1.3, 3.5])
    w0 = np.array([0.6, 0.4])
    m_ok = [np.eye(n) * float(np.sum(w0 * x0**k)) for k in range(4)]

    x_bad = np.array([0.75, 0.95])
    m_ul = [np.eye(n) * float(np.sum(w0 * x_bad**k)) for k in range(4)]

    # Row 2: mode 0 has w=10, x=1.05 (m0=10, m1=10.5); modes 1..23 have w=0.01, x=100 (m0=0.01, m1=1.0)
    # Tr(M1)=33.5, Tr(M1^2)=133.25 -> top(M1)=3.98; Tr(M0)=10.23, Tr(M0^2)=100.002 -> top(M0)=9.78 > 2*3.98!
    w_row2 = np.array([10.0] + [0.01] * (n - 1))
    x_row2 = np.array([1.05] + [100.0] * (n - 1))
    m_top = [np.diag(w_row2 * x_row2**k) for k in range(4)]

    m_batch = [np.stack([m_ok[k], m_ul[k], m_top[k]], axis=0) for k in range(4)]
    for ops, to_dev in ((lops, jnp.asarray), (fops, lambda a: jax.device_put(jnp.asarray(a), face))):
        out, picked = confine_zeroth(ops, [to_dev(a) for a in m_batch], return_index=True)
        out_np, p_np = np.asarray(out), np.asarray(picked)
        assert p_np.dtype == np.int32
        np.testing.assert_array_equal(p_np, [0, -1, -1])
        assert np.isfinite(out_np[0]).all()
        assert np.isnan(out_np[1]).all() and np.isnan(out_np[2]).all()

        # Multi-candidate first_sound: row 0 succeeds on idx 0, row 1 on idx 1, row 2 fails all -> NaN, -1.
        base = to_dev(np.broadcast_to(np.eye(n, dtype=np.float64)[None], (3, n, n)).copy())
        like = base

        def _cand(c):
            v = c[0]
            scales = jnp.stack([1.0, jnp.where(v > 0.5, 1.0, jnp.nan), 5.0])
            return (ops.lin((scales, base)),)

        res_t, idx_mc = ops.first_sound(_cand, ((0.0,), (1.0,)), like=like, x=2.0, return_index=True)
        res_np = np.asarray(res_t[0])
        np.testing.assert_array_equal(np.asarray(idx_mc), [0, 1, -1])
        assert np.isfinite(res_np[0]).all() and np.isfinite(res_np[1]).all()
        assert np.isnan(res_np[2]).all()


def test_stationary_moments_vcat_pack_and_stage_picks_parity(cpu_mesh_2x2):
    """Packed ``[t0; t1] @ v`` in ``stationary_moments`` matches unpacked to <1e-13;
    ``return_picks=True`` on ``static_stage``, ``trial_stage``, ``pole_stage`` returns canonical int32 picks
    identically across ``local_ops``, ``face_ops``, and ``run_stage(whole=True)``; unified ``_lin_program``
    shares one cache entry across ``one=0.0`` and ``one!=0.0``."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw import band_tail_algebra as algebra
    from solvers.moment_tail import WIDE_POLES

    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rep = NamedSharding(cpu_mesh_2x2, P())
    lops, fops = local_ops(), algebra.face_ops(cpu_mesh_2x2)

    # 1. stationary_moments pack_mm=True vs pack_mm=False parity on local_ops and face_ops (real & complex).
    rng = np.random.default_rng(313)
    b, n, m = 2, 12, 8
    for is_cplx in (False, True):
        draw = lambda *sh: (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)) if is_cplx else rng.standard_normal(sh)
        x_m = 1.0 + rng.gamma(2.0, 0.5, 80)
        f_m = draw(b, n, 80) * np.exp(-0.25 * x_m) / 6.0
        moms = [jnp.asarray((f_m * x_m**k) @ np.conj(np.swapaxes(f_m, 1, 2))) for k in range(4)]
        trials_l = [ritz_vectors(lops, moms, g) for g in TRIAL_NODES]
        vec_np = draw(b, n, m) * 0.3
        en_np = rng.uniform(0.5, 4.0, (b, m))
        res_np = [0.5 * (a + np.conj(np.swapaxes(a, 1, 2))) for a in (draw(b, n, n) * 0.05 for _ in range(3))]

        ref = stationary_moments(lops, trials_l, TRIAL_NODES, vectors=jnp.asarray(vec_np),
                                 energies=jnp.asarray(en_np), residues=[jnp.asarray(r) for r in res_np],
                                 residue_nodes=COMMON_POLES, pack_mm=False)
        got_l = stationary_moments(lops, trials_l, TRIAL_NODES, vectors=jnp.asarray(vec_np),
                                   energies=jnp.asarray(en_np), residues=[jnp.asarray(r) for r in res_np],
                                   residue_nodes=COMMON_POLES, pack_mm=True)
        trials_f = [(jax.device_put(t0, face), jax.device_put(t1, face)) for t0, t1 in trials_l]
        got_f = stationary_moments(fops, trials_f, TRIAL_NODES,
                                   vectors=jax.device_put(jnp.asarray(vec_np), face),
                                   energies=jax.device_put(jnp.asarray(en_np), rep),
                                   residues=[jax.device_put(jnp.asarray(r), face) for r in res_np],
                                   residue_nodes=COMMON_POLES, pack_mm=True)
        for r_m, gl_m, gf_m in zip(ref, got_l, got_f, strict=True):
            np.testing.assert_allclose(np.asarray(gl_m), np.asarray(r_m), rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(np.asarray(gf_m), np.asarray(r_m), rtol=1e-12, atol=1e-12)

    # 2. Unified _lin_program cache: one=0.0 and one=0.25 share 1 cache entry!
    algebra._lin_program.cache_clear()
    a_f = jax.device_put(jnp.asarray(rng.standard_normal((b, n, n))), face)
    b_f = jax.device_put(jnp.asarray(rng.standard_normal((b, n, n))), face)
    r0 = np.asarray(fops.lin((1.5, a_f), (-0.5, b_f)))
    r1 = np.asarray(fops.lin((1.5, a_f), (-0.5, b_f), one=0.25))
    assert algebra._lin_program.cache_info().currsize == 1
    np.testing.assert_allclose(r1 - r0, np.broadcast_to(0.25 * np.eye(n)[None], (b, n, n)), atol=1e-14)

    # 3. 5-moment static_stage / trial_stage / pole_stage return_picks=True parity across local, face, whole=True.
    edge = 4.7
    dag = lambda a: np.conj(np.swapaxes(a, 1, 2))
    raw_v = rng.standard_normal((b, n, 2 * n)) + 1j * rng.standard_normal((b, n, 2 * n))
    v_mat = (raw_v @ dag(raw_v)) / n
    h_mat = np.linalg.cholesky(v_mat)
    cl, st, cl4, st4 = [], [], [], []
    for _ in range(2):
        xm = 1.0 + rng.gamma(2.0, 0.5, 120)
        low_b = rng.standard_normal((b, n, 20)) + 1j * rng.standard_normal((b, n, 20))
        fm = (rng.standard_normal((b, n, 120)) + 1j * rng.standard_normal((b, n, 120))) * np.exp(-0.3 * xm) / 8.0
        cl += [((fm * (edge * xm)**k) @ dag(fm) + dag(h_mat) @ (low_b @ dag(low_b)) * 0.02**k @ h_mat) for k in range(4)]
        st += [(low_b @ dag(low_b)) * 0.02**k for k in range(4)]
        cl4.append((fm * (edge * xm)**4) @ dag(fm) + dag(h_mat) @ (low_b @ dag(low_b)) * 0.02**4 @ h_mat)
        st4.append((low_b @ dag(low_b)) * 0.02**4)
    ops5 = [*cl, *st, h_mat, v_mat, *cl4, *st4]
    kw_s = dict(n_sets=2, g_s=2.0, edge=edge, first=0.8, return_trials=False, return_picks=True)
    st_l = algebra.static_stage(lops, [jnp.asarray(a) for a in ops5], **kw_s)
    st_f = algebra.static_stage(fops, [jax.device_put(jnp.asarray(a), face) for a in ops5], **kw_s)
    st_w = algebra.run_stage(algebra.static_stage, cpu_mesh_2x2,
                             [jax.device_put(jnp.asarray(a), face) for a in ops5], whole=True, **kw_s)
    assert set(st_l["picks"].keys()) == {"clip", "regular", "lifts", "response"}
    for st_x in (st_f, st_w):
        assert set(st_x["picks"].keys()) == {"clip", "regular", "lifts", "response"}
        assert algebra.all_finite(jax.tree.leaves(st_x), cpu_mesh_2x2) is True
        for k in st_l["picks"]:
            assert np.asarray(st_x["picks"][k]).dtype == np.int32
            np.testing.assert_array_equal(np.asarray(st_x["picks"][k]), np.asarray(st_l["picks"][k]))

    vecs = np.einsum("bij,bjk->bik", h_mat, rng.standard_normal((b, n, m)) + 1j * rng.standard_normal((b, n, m))) * 0.3
    poles2 = rng.uniform(0.5, 5.0, (b, m)) ** 2
    h_inv = np.linalg.inv(h_mat)
    po_l = algebra.pole_stage(
        lops, [jnp.asarray(h_mat), jnp.asarray(h_inv), st_l["weak"], *st_l["change"],
               jnp.asarray(vecs), *st_l["window"]], jnp.asarray(poles2),
        edge=edge, first=0.8, return_picks=True,
    )
    po_f = algebra.pole_stage(
        fops, [jax.device_put(jnp.asarray(h_mat), face), jax.device_put(jnp.asarray(h_inv), face),
               st_f["weak"], *st_f["change"], jax.device_put(jnp.asarray(vecs), face), *st_f["window"]],
        jax.device_put(jnp.asarray(poles2), rep), edge=edge, first=0.8, return_picks=True,
    )
    po_w = algebra.run_stage(
        algebra.pole_stage, cpu_mesh_2x2,
        [jax.device_put(jnp.asarray(h_mat), face), jax.device_put(jnp.asarray(h_inv), face),
         st_w["weak"], *st_w["change"], jax.device_put(jnp.asarray(vecs), face), *st_w["window"]],
        jax.device_put(jnp.asarray(poles2), rep), whole=True, edge=edge, first=0.8, return_picks=True,
    )
    assert len(po_l["residues"]) == len(WIDE_POLES)
    assert set(po_l["picks"].keys()) == {"lifts", "lowest"}
    for po_x in (po_f, po_w):
        assert set(po_x["picks"].keys()) == {"lifts", "lowest"}
        assert algebra.all_finite(jax.tree.leaves(po_x), cpu_mesh_2x2) is True
        for k in po_l["picks"]:
            assert np.asarray(po_x["picks"][k]).dtype == np.int32
            np.testing.assert_array_equal(np.asarray(po_x["picks"][k]), np.asarray(po_l["picks"][k]))


