"""solvers.high_band_resolvent: streamed Chebyshev moments against explicit sums.

Physics-free.  A random Hermitian matrix with a known spectrum inside [a, b]
gives T_ℓ(Ĥ) exactly through its eigendecomposition (T_ℓ(x) = cos(ℓ arccos x)),
so every moment, Gram block and contracted sum has an explicit reference
independent of the recurrence and of the doubling identity under test.
CPU, seconds.
"""
import runtime  # noqa: F401
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from solvers.high_band_resolvent import (  # noqa: E402
    chebyshev_moments, chebyshev_moment_sum, chebyshev_apply,
    resolvent_chebyshev_coefficients, paired_resolvent_chebyshev_coefficients,
    exponential_chebyshev_coefficients)

N = 48


def _hermitian(rng, lo, hi, n=N):
    lam = np.sort(rng.uniform(lo, hi, n))
    lam[0], lam[-1] = lo, hi
    U, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return (U * lam) @ U.conj().T, lam, U


def _tl(lam, a, b, n):
    x = np.clip((lam - 0.5 * (a + b)) / (0.5 * (b - a)), -1, 1)
    return np.cos(np.arange(n)[:, None] * np.arccos(x)[None, :])        # (n, N)


@pytest.fixture(scope="module")
def batch():
    """Two independent operators on a leading batch axis, each with its own [a, b]."""
    rng = np.random.default_rng(7)
    iv = [(0.7, 31.0), (1.3, 18.0)]
    Hs, refs = [], []
    for lo, hi in iv:
        H, lam, U = _hermitian(rng, lo, hi)
        Hs.append(H)
        refs.append((lam, U))
    S = rng.normal(size=(2, 5, N)) + 1j * rng.normal(size=(2, 5, N))
    Hj = jnp.asarray(np.stack(Hs))
    calls = []

    def apply_H(X):
        jax.debug.callback(lambda: calls.append(1))
        return jnp.einsum("kij,k...j->k...i", Hj, X)
    a = np.array([lo for lo, _ in iv])
    b = np.array([hi for _, hi in iv])
    return dict(S=S, a=a, b=b, apply_H=apply_H, refs=refs, calls=calls)


def _explicit_gram(batch, n):
    out = []
    for k, (lam, U) in enumerate(batch["refs"]):
        T = _tl(lam, batch["a"][k], batch["b"][k], n)
        W = U.conj().T @ batch["S"][k].T                                  # (N, src)
        out.append(np.einsum("ia,li,ib->lab", W.conj(), T, W))
    return np.stack(out, axis=1)                                          # (n, 2, src, src)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 8, 61])
def test_moments_match_explicit_with_half_the_applications(batch, n):
    """Diagonal and Gram moments = explicit S^† T_ℓ(Ĥ) S for every n (odd/even edges), at ⌊n/2⌋ H-applications.

    Fails if: a doubling index is off by one (μ_{2ℓ+1} paired with v_ℓ, v_ℓ), the
    odd-n tail moment is dropped or computed from the wrong vector, μ_1 is taken as
    ⟨v_0|v_1⟩ with a conjugation slip in the Gram form, per-batch intervals are not
    broadcast, or the loop applies H more often than ⌊n/2⌋ times."""
    ref = _explicit_gram(batch, n)
    S = jnp.asarray(batch["S"])
    f = jax.jit(lambda S: chebyshev_moments(batch["apply_H"], S, batch["a"], batch["b"], n,
                                            gram=True))
    batch["calls"].clear()
    G = np.asarray(jax.block_until_ready(f(S)))
    jax.effects_barrier()
    applies = len(batch["calls"])
    d = np.asarray(jax.jit(lambda S: chebyshev_moments(
        batch["apply_H"], S, batch["a"], batch["b"], n))(S))
    scale = np.max(np.abs(ref))
    err_g = np.max(np.abs(G - ref)) / scale
    err_d = np.max(np.abs(d - np.einsum("lkaa->lka", ref))) / scale
    print(f"moments n={n}: gram {err_g:.1e}, diag {err_d:.1e}, H-applications {applies}")
    assert err_g < 1e-13 and err_d < 1e-13
    assert applies == n // 2


def test_moment_sum_resolvent_and_exponential(batch):
    """Contracted moments reproduce ⟨s|f(H)|s⟩ and S^†f(H)S for paired-resolvent (z=0, 2i) and exponential f.

    The production use (Σ_H): coefficients from the planners, contraction streamed.
    Fails if: the contraction misaligns ℓ between moments and coefficients, the
    coefficient prefix broadcast is wrong, or the moment sum differs from the vector
    accumulator ``chebyshev_apply`` (same coefficients) beyond rounding."""
    S = jnp.asarray(batch["S"])
    a, b = batch["a"], batch["b"]
    e = np.array([-0.3, 0.2])                          # source energies below a (per batch)
    rows, fns = [], []
    for z in (0.0, 2.0j):
        c, _ = paired_resolvent_chebyshev_coefficients(a, b, e, z, rtol=1e-13)
        rows.append(c)
        fns.append(lambda lam, e0, z=z: 1 / (lam - e0 - z) + 1 / (lam - e0 + z))
    for tau in (0.3, 1.5):
        cs = [exponential_chebyshev_coefficients(a[k], b[k], tau, e[k], rtol=1e-14)[0]
              for k in range(2)]
        m = max(len(c) for c in cs)
        rows.append(np.stack([np.pad(c, (0, m - len(c))) for c in cs]))
        fns.append(lambda lam, e0, tau=tau: np.exp(-tau * (lam - e0)))
    p1 = max(r.shape[-1] for r in rows)
    coef = np.stack([np.pad(r, ((0, 0), (0, p1 - r.shape[-1]))) for r in rows])  # (4, 2, p1)
    Gs = np.asarray(jax.jit(lambda S: chebyshev_moment_sum(
        batch["apply_H"], S, a, b, coef, gram=True))(S))
    ds = np.asarray(jax.jit(lambda S: chebyshev_moment_sum(
        batch["apply_H"], S, a, b, coef))(S))
    Y = np.asarray(jax.jit(lambda S: chebyshev_apply(batch["apply_H"], S, a, b, coef))(S))
    worst = 0.0
    for j, f in enumerate(fns):
        for k, (lam, U) in enumerate(batch["refs"]):
            W = U.conj().T @ batch["S"][k].T
            ref = W.conj().T @ (f(lam, e[k])[:, None] * W)
            sc = np.max(np.abs(ref))
            worst = max(worst, np.max(np.abs(Gs[j, k] - ref)) / sc,
                        np.max(np.abs(ds[j, k] - np.diag(ref))) / sc,
                        np.max(np.abs(np.einsum("ag,ag->a", batch["S"][k].conj(), Y[j, k])
                                      - ds[j, k])) / sc)
    print(f"moment sums vs explicit f(H): {worst:.1e} (degree {p1 - 1})")
    assert worst < 1e-11


def test_resolvent_planner_meets_its_tail_bound():
    """Planner coefficients: sup-error on a dense grid ≤ the analytic tail (+ rounding).

    Fails if: the branch of h is wrong (|w| > 1: the series diverges), the δ_ℓ0
    factor is applied to ℓ > 0, or the tail bound is not an upper bound."""
    a, b = 0.8, 40.0
    lam = np.linspace(a, b, 20001)
    worst = 0.0
    for shift in (0.1, -2.0, 0.3 + 2j, 0.3 - 2j, 45.0):
        c, tail = resolvent_chebyshev_coefficients(a, b, shift, rtol=1e-10)
        T = _tl(lam, a, b, c.shape[-1])
        err = np.max(np.abs(c @ T - 1 / (lam - shift)))
        worst = max(worst, err / tail)
        assert err <= tail * (1 + 1e-6) + 1e-14
    print(f"resolvent planner: max err/tail {worst:.2f}")


def test_moment_sum_adaptive_stop():
    """``chebyshev_moment_sum(adaptive=W)``: the a-posteriori stop (deck ``high_band_cheb_adaptive``).

    Three cases on one operator (spectrum [1, 60], resolvent 1/(λ−σ) with σ just below):
    W = 0 is the fixed-degree code bit for bit; a source with a smooth spectral weight
    (its normalised moments ν_ℓ decay, KPM-like) stops well before p and stays within
    the planner's own truncation level of the fixed-degree sum; a Gram block of
    eigenvectors (ν_ℓ = |T_ℓ(λ)| does not decay — what the production blocks measure,
    ν ≈ 0.6 flat on Si SOC 80 Ry, reports/MIN_progress.md) runs to the end.
    Fails if: the stop fires without the measured decay, skips moments it needed
    (error above the truncation level), or the W = 0 path changes."""
    from scipy.fft import dct
    rng = np.random.default_rng(11)
    n_op, a, b, sig = 256, 1.0, 60.0, 0.4
    lam = np.linspace(a, b, n_op)
    U, _ = np.linalg.qr(rng.normal(size=(n_op, n_op)) + 1j * rng.normal(size=(n_op, n_op)))
    Hj = jnp.asarray((U * lam) @ U.conj().T)[None]
    apply_H = lambda X: jnp.einsum("kij,k...j->k...i", Hj, X)
    x = np.cos(np.pi * (np.arange(1024) + 0.5) / 1024)
    c = dct(1.0 / (0.5 * (a + b) + 0.5 * (b - a) * x - sig), type=2) / 1024
    c[0] *= 0.5
    p = int(np.nonzero(np.abs(c) > 1e-9 * np.abs(c).max())[0].max())
    coef = jnp.asarray(c[None, None, :p + 1])                     # (1 acc, 1 row, p+1)
    xs = (lam - 0.5 * (a + b)) / (0.5 * (b - a))
    smooth = U @ (np.sqrt(np.sqrt(1 - np.clip(xs, -1, 1) ** 2) + 1e-3) * np.exp(-xs ** 2))
    eig = U[:, :4].T                                              # 4 eigenvectors at the bottom
    for S, expect_early in ((smooth[None, None, None, :], True), (eig[None, :, None, :], False)):
        S = jnp.asarray(S)
        fixed = chebyshev_moment_sum(apply_H, S, [a], [b], coef, gram=True, vec_ndim=2)
        same = chebyshev_moment_sum(apply_H, S, [a], [b], coef, gram=True, vec_ndim=2, adaptive=0)
        assert np.array_equal(np.asarray(fixed), np.asarray(same))
        stops = []
        out = chebyshev_moment_sum(apply_H, S, [a], [b], coef, gram=True, vec_ndim=2,
                                   adaptive=6, on_stop=lambda l, n: stops.append(int(l)))
        jax.effects_barrier()
        err = float(np.abs(np.asarray(out) - np.asarray(fixed)).max())
        level = float(np.abs(c[p])) * float(np.abs(np.asarray(fixed)).max()) * 1e2
        print(f"adaptive: stop at moment {stops[0]} of {p}, |diff| {err:.1e} (level {level:.1e})")
        if expect_early:
            assert stops[0] < 0.8 * p
        else:
            assert stops[0] >= p - 2
        assert err < level
