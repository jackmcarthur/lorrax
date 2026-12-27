"""``gw.band_tail``: the tail of W against an exactly solvable response.

Random stored transitions and random tail transitions couple to the same few density
channels.  The full W comes from diagonalizing the RPA problem; the scheme sees only four
moments of the tail and the pole model of the stored part.
"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gw import band_tail_moments as btm                           # noqa: E402
from gw.band_tail import common_pole_samples, tail_kernels          # noqa: E402
from solvers.moment_tail import (                                   # noqa: E402
    COMMON_NODES, COMMON_POLES, common_pole_residues, local_ops)

G_S = 2.0
EDGE = 4.7                                                          # Ry


def _poles(b, d):
    """Poles ``w`` and vectors ``s`` of ``1 - (1 + K)^-1``, ``K = 2 g_s sum b b^+ d / (d^2 - z^2)``."""
    c = b * np.sqrt(2.0 * G_S * d)[None]
    w2, u = np.linalg.eigh(np.diag(d**2) + c.conj().T @ c)
    return np.sqrt(w2), c @ u


def _model(seed=0, n=10, low=60, high=600, strength=0.05):
    rng = np.random.default_rng(seed)

    def lines(m, scale):
        return scale * (rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m))) / np.sqrt(m)
    d_low = rng.uniform(0.3, 0.8 * EDGE, low)
    d_high = EDGE * (1.0 + rng.gamma(1.6, 0.45, high))
    return (lines(low, 0.7), d_low), (lines(high, np.sqrt(strength * EDGE)), d_high)


def _scheme(low, high):
    """``(C, W_A poles, D_k)`` exactly as the driver builds them."""
    ops = local_ops()
    (b_l, d_l), (b_h, d_h) = low, high
    moments = [jnp.asarray((b_h * (d_h / EDGE) ** k) @ b_h.conj().T)[None] for k in range(4)]
    weak, change = tail_kernels(ops, moments, G_S, EDGE)
    c = np.asarray(weak)[0]
    ev, u = np.linalg.eigh(c)
    root = (u * np.sqrt(ev)) @ u.conj().T
    w_a, s_a = _poles(root @ b_l, d_l)
    s_a = root @ s_a
    stored = [jnp.asarray((s_a / (w_a**2 + (nu * EDGE) ** 2)) @ s_a.conj().T)[None]
              for nu in COMMON_NODES[1:]]
    d = common_pole_residues(common_pole_samples(ops, weak, change, stored))
    return c, (w_a, s_a), [np.asarray(x)[0] for x in d]


def _sigma(poles, x, sign):
    """``sum |x s|^2 / (2 w)`` weighted with ``1 / (X + w)`` for internal states at X >= 0."""
    w, s = poles
    m = np.abs(x.conj() @ s) ** 2 / (2.0 * w)
    return sum(m @ (1.0 / (shift + w)) for shift in sign)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_static_w_and_self_energy_of_the_tail(seed):
    low, high = _model(seed)
    n = low[0].shape[0]
    exact = _poles(np.hstack([low[0], high[0]]), np.r_[low[1], high[1]])
    bare = _poles(*low)
    c, model, d = _scheme(low, high)
    # Static limit: C - S_A(0) must be the full (1 + K)^-1.
    k0 = 2.0 * G_S * sum((b / e) @ b.conj().T for b, e in (low, high))
    static = np.linalg.inv(np.eye(n) + k0)
    got = c - (model[1] / model[0] ** 2) @ model[1].conj().T
    assert np.linalg.norm(got - static) < 0.02 * np.linalg.norm(
        static - np.linalg.inv(np.eye(n) + 2.0 * G_S * (low[0] / low[1]) @ low[0].conj().T))
    # The self-energy integral of internal states from the gap to the top stored band.
    rng = np.random.default_rng(100 + seed)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    shifts = EDGE * np.linspace(0.0, 1.1, 7)
    ref = _sigma(exact, x, shifts)
    common = sum(0.5 * g * EDGE * np.real(x.conj() @ dk @ x) / (shift + g * EDGE)
                 for dk, g in zip(d, COMMON_POLES) for shift in shifts)
    missing = _sigma(bare, x, shifts) - ref
    error = _sigma(model, x, shifts) + common - ref
    assert abs(error) < 0.012 * abs(missing), (error, missing)
    # Controls: without the common poles, or with the static part alone, the answer is wrong.
    assert abs(_sigma(model, x, shifts) - ref) > 0.2 * abs(missing)


def test_common_residues_are_hermitian_and_sum_to_the_static_part():
    c, _, d = _scheme(*_model(3))
    np.testing.assert_allclose(sum(d), np.eye(len(c)) - c, atol=1e-10)
    for x in d:
        np.testing.assert_allclose(x, x.conj().T, atol=1e-12)


def test_the_regular_part_removes_noise_and_leaves_no_bias():
    """A long wave: large weight at zero energy, a tail hundreds of times smaller, and an
    error in M_3 that makes M_1 M_3 - M_2^2 vanish.  Solved as they are, the moments give
    the long wave a response that is wrong many times over."""
    from gw.band_tail import _regularized
    ops, rng, n = local_ops(), np.random.default_rng(5), 8
    x = 1.0 + rng.gamma(1.2, 0.8, 500)
    b = (rng.standard_normal((n, 500)) + 1j * rng.standard_normal((n, 500))) * np.exp(-0.2 * x) / 40
    b[0] *= 0.05                                                    # the long wave
    subtracted = np.diag([1.0] + [0.05] * (n - 1)) + 0j
    exact = [(b * x**k) @ b.conj().T for k in range(4)]
    weak = np.linalg.inv(np.eye(n) + 2 * G_S / EDGE * (b / x) @ b.conj().T)

    def static(moments, regular=None):
        c, _ = tail_kernels(ops, [jnp.asarray(m)[None] for m in moments], G_S, EDGE, regular)
        return np.asarray(c)[0]

    def with_regular(moments):
        m, regular = _regularized(ops, [jnp.asarray(m)[None] for m in moments],
                                  jnp.asarray(subtracted)[None])
        return static([np.asarray(a)[0] for a in m], regular)
    size = np.linalg.norm(weak - np.eye(n))
    # Exact data: no bias beyond the variational error.
    assert np.linalg.norm(with_regular(exact) - weak) < 0.03 * size
    long_wave, good, bad = abs(1.0 - weak[0, 0]), [], []
    for scale in np.linspace(0.5, 1.5, 21):                         # through the singular point
        noisy = [m.copy() for m in exact]
        noisy[3][0, 0] -= scale * (exact[3][0, 0] - np.abs(exact[2][0, 0]) ** 2 / exact[1][0, 0]).real
        change = with_regular(noisy) - weak
        assert np.linalg.norm(change) < 0.03 * size
        good.append(abs(change[0, 0]) / long_wave)
        bad.append(abs((static(noisy) - weak)[0, 0]) / long_wave)
    assert max(good) < 0.3 and max(bad) > 2.0, (good, bad)          # control: without it


def test_atoms_of_every_species_run_the_same_shapes():
    """Two species with 4 and 7 projectors: ranks on different atoms must compile one program.

    With shapes that followed the species, GaAs on four GPUs waited forever.  The filled-up
    rows must still add up to the full nonlocal potential.
    """
    from gw.band_tail import _atom_projectors
    rng = np.random.default_rng(3)
    owner = np.array([0] * 4 + [1] * 7)
    n, n_g = len(owner), 23
    z = rng.standard_normal((n, n_g)) + 1j * rng.standard_normal((n, n_g))
    e = rng.standard_normal((n, n)) * (owner[:, None] == owner[None])
    e = (e + e.T)[None, None]
    padded = np.concatenate([z, np.zeros((1, n_g))])
    parts = [_atom_projectors(owner, e, a, 7) for a in (0, 1)]
    assert {(r.shape, c.shape) for r, c in parts} == {((7,), (1, 1, 7, 7))}
    total = sum(padded[r].conj().T @ c[0, 0] @ padded[r] for r, c in parts)
    np.testing.assert_allclose(total, z.conj().T @ e[0, 0] @ z, atol=1e-12)


def _toy_rows(rng, n_mu, grid):
    """Random fields, tables and one projector sphere on a small FFT grid."""
    from common.fft_helpers import SphereBoxPlan
    freq = [np.fft.fftfreq(n, 1.0 / n).astype(int) for n in grid]
    g = np.stack(np.meshgrid(*freq, indexing="ij"), -1).reshape(-1, 3)
    g = g[(g**2).sum(1) <= 5]
    n_r, n_s, r = int(np.prod(grid)), 11, 5
    zeta = rng.standard_normal((1, n_mu, len(g))) + 1j * rng.standard_normal((1, n_mu, len(g)))

    def sphere():
        k = rng.standard_normal((3, 2, r, r))
        return (index, position, basis, jnp.asarray(k + np.swapaxes(k, -1, -2)))
    index = jnp.asarray(rng.integers(0, n_r, (2, n_s)))
    position, basis = jnp.asarray(rng.uniform(size=(2, n_s, 3))), jnp.asarray(
        rng.standard_normal((2, n_s, r)))
    return dict(
        zeta=jnp.asarray(zeta), v=jnp.asarray(rng.uniform(0.1, 1.0, len(g))),
        g=jnp.asarray(g, jnp.int32), mask=jnp.ones(len(g), bool), q=jnp.asarray([0.1, -0.2, 0.3]),
        cart=jnp.asarray(np.eye(3) + 0.1),
        tables=[jnp.asarray(rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))) for _ in range(2)],
        spheres=[sphere(), sphere()],
        plan=SphereBoxPlan.from_gvecs(g[:, 0], g[:, 1], g[:, 2], grid))


@pytest.mark.parametrize("n_mu, block, per", [(16, 2, 2), (12, 2, 1), (20, 3, 2), (20, 1, 4)])
def test_distributed_closures_equal_one_device(cpu_mesh_2x2, n_mu, block, per):
    """The chunked all-gather / reduce-scatter programs, in mu order and in value."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from gw.band_tail import _moment_program, _normalize_program, _pull_program, _transposed_rows
    grid, rng = (6, 5, 6), np.random.default_rng(n_mu)
    t = _toy_rows(rng, n_mu, grid)
    kw = dict(grid=grid, cart=t["cart"], plan=t["plan"], mask=t["mask"])
    constants = [jnp.asarray(rng.standard_normal((3, int(np.prod(grid))))) for _ in range(2)]
    f = t["zeta"][0] * t["v"]
    left, right = btm.closure_rows(f, t["g"], t["q"], sets=list(zip(
        t["tables"], t["spheres"], constants)), **kw)
    want = np.einsum("mx,sknx->skmn", np.conj(left), right)

    def put(x, spec=P()):
        return jax.device_put(x, NamedSharding(cpu_mesh_2x2, spec))
    # The normalization: rows of sum_mu zeta_mu R[mu, nu], from a matrix on the face.
    r = rng.standard_normal((n_mu, n_mu)) + 1j * rng.standard_normal((n_mu, n_mu))
    raw = np.linalg.solve(r.T, np.asarray(t["zeta"][0]))[None]
    zeta = _normalize_program(cpu_mesh_2x2, 7)(
        put(jnp.asarray(raw), P(None, ("x", "y"), None)),
        _transposed_rows(cpu_mesh_2x2)(put(jnp.asarray(r), P("x", "y"))))
    np.testing.assert_allclose(np.asarray(zeta), np.asarray(t["zeta"]), atol=1e-9)
    common = [put(t[k]) for k in ("v", "g", "mask", "q")]
    spheres = tuple(tuple(put(x) for x in s) for s in t["spheres"])
    got = _moment_program(cpu_mesh_2x2, grid, t["plan"], block, per, 2, True)(
        zeta, *common, tuple(put(x) for x in t["tables"]), tuple(put(x) for x in constants),
        spheres, put(t["cart"]))
    np.testing.assert_allclose(np.asarray(got)[:, :, 0], want, rtol=1e-9, atol=1e-9)

    s = rng.standard_normal((4, n_mu, n_mu)) + 1j * rng.standard_normal((4, n_mu, n_mu))
    s = s + np.conj(np.swapaxes(s, -1, -2))
    table, constant, kernel = _pull_program(cpu_mesh_2x2, grid, t["plan"], block, per, True)(
        zeta, put(jnp.asarray(s), P(None, ("x", "y"), None)), *common, spheres[0], put(t["cart"]))
    # <table, Theta> + <kernel, K> is the trace with the forward moments; the slope entry
    # is the trace with (m + 1) S_(m+1).
    slope = np.stack([(m + 1) * s[m + 1] if m < 3 else 0 * s[0] for m in range(4)])
    for e, mats in enumerate((s, slope)):
        trace = np.einsum("knm,kmn->", mats, want[0]).real
        pulled = float(jnp.sum(table[e] * t["tables"][0]) + jnp.sum(kernel[e] * t["spheres"][0][3])
                       + jnp.sum(constant[e] * constants[0]))
        assert abs(pulled - trace) < 1e-8 * abs(trace)
