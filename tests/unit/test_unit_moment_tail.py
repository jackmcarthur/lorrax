"""``solvers.moment_tail``: a positive tail from four moments, against the exact sum."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from solvers.moment_tail import (          # noqa: E402
    COMMON_NODES, COMMON_POLES, TRIAL_NODES, _inv_sqrt_hpd, cap_psd, common_pole_residues,
    confine_zeroth, consistent_third, dynamic_sum, local_ops, positive_part, ritz_vectors,
    shifted_sum, stationary_moments)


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


def test_qdwh_inv_sqrt_positive_part_and_cap_psd():
    """Matrix QDWH primitives: exact without eigh, PSD-preserving, zero rows untouched."""
    ops, rng, n = local_ops(), np.random.default_rng(19), 8
    q = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    eigs_pos = np.geomspace(1.0, 1.0e6, n)
    hpd = (q * eigs_pos) @ q.conj().T
    inv_sq = np.asarray(_inv_sqrt_hpd(ops, jnp.asarray(hpd)[None], lo=1.0))[0]
    np.testing.assert_allclose(inv_sq @ hpd @ inv_sq, np.eye(n), atol=1e-10)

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

    # Below-edge smearing tail where M_3 - M_2 < 0 (support at x = 0.75, 0.95): no NaN.
    x_sm = np.array([0.75, 0.95])
    w_sm = np.array([0.6, 0.4])
    m_sm = [jnp.full((1, 1, 1), float(np.sum(w_sm * x_sm**k))) for k in range(4)]
    assert float(m_sm[3][0, 0, 0] - m_sm[2][0, 0, 0]) < 0.0
    fixed_sm = np.asarray(confine_zeroth(ops, m_sm))[0, 0, 0]
    assert np.isfinite(fixed_sm) and abs(fixed_sm - float(m_sm[0][0, 0, 0])) < 0.05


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

    # 4. Backwards compatibility: minimal custom DenseOps with all optional fields None.
    minimal_ops = dataclasses.replace(
        base_ops,
        eigh=None, cho_factor=None, tri_solve=None, cho_solve=None, hpd_check=None, adj=None,
    )
    np.testing.assert_allclose(
        np.asarray(shifted_sum(minimal_ops, moms, 0.25)),
        np.asarray(shifted_sum(base_ops, moms, 0.25)),
        atol=1e-9,
    )

