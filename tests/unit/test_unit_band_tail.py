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

from jax.sharding import NamedSharding, PartitionSpec as P         # noqa: E402

from gw import band_tail_algebra as algebra, band_tail_fields as btf, band_tail_moments as btm  # noqa: E402
from gw.band_tail_algebra import common_pole_samples, omitted_moments, tail_kernels  # noqa: E402
from solvers.moment_tail import (                                   # noqa: E402
    COMMON_NODES, COMMON_POLES, common_pole_residues, local_ops, shifted_sum)

G_S = 2.0
EDGE = 4.7                                                          # Ry
FACTOR = 2.0 * G_S / EDGE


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
    weak, change = tail_kernels(ops, moments, 0.0 * moments[0],
                                FACTOR * shifted_sum(ops, moments), FACTOR)
    c = np.asarray(weak)[0]
    ev, u = np.linalg.eigh(c)
    root = (u * np.sqrt(ev)) @ u.conj().T
    w_a, s_a = _poles(root @ b_l, d_l)
    s_a = root @ s_a
    stored = [jnp.asarray((s_a / (w_a**2 + (nu * EDGE) ** 2)) @ s_a.conj().T)[None]
              for nu in COMMON_NODES[1:]]
    d = common_pole_residues(ops, common_pole_samples(ops, weak, change, stored))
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


@pytest.mark.parametrize("whole", [None, True, False])
def test_a_remainder_that_is_all_error_does_no_harm(cpu_mesh_2x2, whole):
    """Nearly complete stored bands: closure minus stored has any sign; no tail is added."""
    rng, n = np.random.default_rng(11), 12
    x = np.exp(rng.uniform(np.log(0.05), np.log(2.0), 400))         # all below the edge
    f = (rng.standard_normal((n, 400)) + 1j * rng.standard_normal((n, 400))) / 10
    stored = [((f * (EDGE * x) ** k) @ f.conj().T)[None] for k in range(4)]
    def noise(size):
        e = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        return size * np.linalg.norm(stored[0][0], 2) * (e + e.conj().T)[None] / n
    closure = [m + EDGE**k * noise(0.03) for k, m in enumerate(stored)]
    operands = [jnp.asarray(a) for a in (*closure, *stored, np.eye(n)[None] + 0j)]
    static = dict(n_sets=1, g_s=G_S, edge=EDGE, first=1.0)
    if whole is None:
        out = algebra.static_stage(local_ops(), operands, **static)
    else:
        face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
        out = algebra.run_stage(algebra.static_stage, cpu_mesh_2x2,
                                [jax.device_put(a, face) for a in operands], whole=whole, **static)
    np.testing.assert_allclose(np.asarray(out["weak"])[0], np.eye(n), atol=1e-5)
    np.testing.assert_allclose(np.asarray(out["change"]), 0.0, atol=1e-5)


def test_fields_in_a_vacuum_leave_the_others_alone():
    """Directions with 1e-9 of the weight and an error of 1e-5: the first one keeps its value."""
    ops, rng, n = local_ops(), np.random.default_rng(2), 9
    x = 1.0 + rng.gamma(1.2, 0.8, 500)
    b = (rng.standard_normal((n, 500)) + 1j * rng.standard_normal((n, 500))) * np.exp(-0.2 * x) / 40
    b[4:] *= np.logspace(-2, -4.5, n - 4)[:, None]
    subtracted = np.diag([0.8] * 4 + [1e-4] * (n - 4)) + 0j
    noise = -2e-5 * np.diag([0.0] * 4 + [1.0] * (n - 4))
    closure = [jnp.asarray(((b * x**k) @ b.conj().T + subtracted + (noise if k else 0.0)) * EDGE**k)[None]
               for k in range(4)]
    stored = [jnp.asarray(subtracted * EDGE**k)[None] for k in range(4)]
    m, _, k0 = omitted_moments(ops, closure, stored, jnp.eye(n)[None] + 0j, EDGE, factor=FACTOR)
    assert all(np.isfinite(np.asarray(a)).all() for a in (*m, k0))
    exact = FACTOR * (b / x) @ b.conj().T
    error = np.asarray(k0)[0] - exact
    assert np.linalg.norm(error, 2) < 0.04 * np.linalg.norm(exact, 2)   # that of four moments


def test_the_regular_part_removes_noise_and_leaves_no_bias():
    """A long wave: large weight at zero energy, a tail hundreds of times smaller, and an
    error in M_3 that makes M_1 M_3 - M_2^2 vanish.  Solved as they are, the moments give
    the long wave a response that is wrong many times over."""
    ops, rng, n = local_ops(), np.random.default_rng(5), 8
    x = 1.0 + rng.gamma(1.2, 0.8, 500)
    b = (rng.standard_normal((n, 500)) + 1j * rng.standard_normal((n, 500))) * np.exp(-0.2 * x) / 40
    b[0] *= 0.05                                                    # the long wave
    subtracted = np.diag([1.0] + [0.05] * (n - 1)) + 0j
    exact = [(b * x**k) @ b.conj().T for k in range(4)]
    weak = np.linalg.inv(np.eye(n) + 2 * G_S / EDGE * (b / x) @ b.conj().T)

    def static(moments):
        a = shifted_sum(ops, [jnp.asarray(m)[None] for m in moments])
        return np.linalg.inv(np.eye(n) + FACTOR * np.asarray(a)[0])

    def with_regular(moments):
        closure = [jnp.asarray((m + subtracted) * EDGE**k)[None] for k, m in enumerate(moments)]
        stored = [jnp.asarray(subtracted * EDGE**k)[None] for k in range(4)]
        _, _, k0 = omitted_moments(ops, closure, stored, jnp.eye(n)[None] + 0j, EDGE, factor=FACTOR)
        return np.linalg.inv(np.eye(n) + np.asarray(k0)[0])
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
        wrong = abs((static(noisy) - weak)[0, 0]) / long_wave
        bad.append(wrong if np.isfinite(wrong) else np.inf)
    assert max(good) < 0.3 and max(bad) > 2.0, (good, bad)          # control: without it


# ---------------------------------------------------------------------------
# On the mesh
# ---------------------------------------------------------------------------

def _stage_operands(rng, b, n, m, real):
    """Moments of a positive measure plus stored bands, a frame ``h``, and a pole model."""
    def draw(*shape):
        x = rng.standard_normal(shape)
        return x if real else x + 1j * rng.standard_normal(shape)
    dagger = lambda a: np.conj(np.swapaxes(a, 1, 2))
    h = np.linalg.cholesky(np.einsum("bij,bkj->bik", *[draw(b, n, 2 * n)] * 2 if real else (
        lambda a: (a, a.conj()))(draw(b, n, 2 * n))) / n)
    closure, stored = [], []
    for _ in range(2):
        x, low = 1.0 + rng.gamma(2.0, 0.5, 200), draw(b, n, 30)
        f = draw(b, n, 200) * np.exp(-0.3 * x) / 8
        closure += [((f * (EDGE * x) ** k) @ dagger(f)
                     + dagger(h) @ (low @ dagger(low)) * 0.02**k @ h) for k in range(4)]
        stored += [(low @ dagger(low)) * 0.02**k for k in range(4)]
    vectors = np.einsum("bij,bjk->bik", h, draw(b, n, m)) * 0.4
    return [*closure, *stored, h], vectors, rng.uniform(0.5, 6.0, (b, m)) ** 2


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("whole", [False, True])
def test_both_stages_give_the_same_on_faces_and_on_whole_matrices(cpu_mesh_2x2, real, whole):
    """The distributed route and the one-device-per-q route against plain local algebra."""
    b, n, m = 3, 12, 16
    operands, vectors, poles2 = _stage_operands(np.random.default_rng(4), b, n, m, real)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    static = dict(n_sets=2, g_s=G_S, edge=EDGE, first=0.8)

    def both(stage, arrays, *tables, **kw):
        want = stage(local_ops(), [jnp.asarray(a) for a in arrays],
                     *(jnp.asarray(t) for t in tables), **kw)
        rep = [jax.device_put(jnp.asarray(t), NamedSharding(cpu_mesh_2x2, P())) for t in tables]
        got = algebra.run_stage(stage, cpu_mesh_2x2, [jax.device_put(jnp.asarray(a), face)
                                                      for a in arrays], *rep, whole=whole, **kw)
        assert jax.tree.structure(want) == jax.tree.structure(got)
        for x, y in zip(jax.tree.leaves(want), jax.tree.leaves(got)):
            assert y.dtype == (jnp.float64 if real else jnp.complex128)
            np.testing.assert_allclose(np.asarray(y), np.asarray(x), atol=1e-8 * np.abs(x).max())
        return want
    out = both(algebra.static_stage, operands, **static)
    from gw.band_tail import _check_trial
    lo, hi = _check_trial(*(jax.device_put(a, face) for a in out["check"]), 0.8 + COMMON_POLES[0],
                          cpu_mesh_2x2)
    assert 0.0 < lo <= hi < 1.0
    with pytest.raises(ValueError, match="GATE sigma_band_tail_trial"):    # not a number: refused
        _check_trial(*(jax.device_put(np.nan * a, face) for a in out["check"]), 1.0, cpu_mesh_2x2)
    h = operands[-1]
    trials = [t for pair in out["trials"] for t in pair]
    second = both(algebra.pole_stage, [h, np.linalg.inv(h), out["weak"], *out["change"], vectors,
                                       *trials], poles2, edge=EDGE)
    # The residues belong to V - V~ at zero frequency: sum_k 2 B_k / g_k = h (1 - C) h^+.
    total = sum(2.0 * np.asarray(r) / (g * EDGE) for r, g in zip(second["residues"], COMMON_POLES))
    h_d = np.conj(np.swapaxes(h, 1, 2))
    np.testing.assert_allclose(total, h @ (np.eye(n) - np.asarray(out["weak"])) @ h_d, atol=1e-9)


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("whole", [False, True])
def test_the_frame_of_a_singular_coulomb_matrix(cpu_mesh_2x2, real, whole):
    """More centroids than plane waves: ``h h^+ = V``, and nothing where V vanishes."""
    rng, b, n, rank = np.random.default_rng(8), 3, 16, 10
    zeta = rng.standard_normal((b, n, rank)) + (0 if real else 1j) * rng.standard_normal((b, n, rank))
    potential = np.logspace(0.0, 3.0, rank)
    v = (zeta * potential) @ np.conj(np.swapaxes(zeta, 1, 2))
    out = algebra.run_stage(
        algebra.frame_stage, cpu_mesh_2x2,
        [jax.device_put(jnp.asarray(v), NamedSharding(cpu_mesh_2x2, P(None, "x", "y")))],
        whole=whole)
    h, h_inv = np.asarray(out["h"]), np.asarray(out["h_inv"])
    np.testing.assert_allclose(h @ np.conj(np.swapaxes(h, 1, 2)), v, atol=1e-8 * np.abs(v).max())
    # The fields v^(1/2) zeta h_inv^+ are orthonormal on the support and vanish outside it, also
    # when zeta carries an error of its own there.
    noisy = zeta * np.sqrt(potential)
    noisy = noisy + 1e-8 * np.linalg.norm(noisy, 2, axis=(1, 2))[:, None, None] * rng.standard_normal(
        noisy.shape)
    fields = h_inv @ noisy
    ev = np.linalg.eigvalsh(fields @ np.conj(np.swapaxes(fields, 1, 2)))
    np.testing.assert_allclose(ev[:, -rank:], 1.0, atol=1e-5)
    assert np.abs(ev[:, :-rank]).max() < 1e-9


def test_real_columns_keep_the_real_part_of_the_pole_sum(cpu_mesh_2x2):
    rng = np.random.default_rng(1)
    b = rng.standard_normal((2, 8, 6)) + 1j * rng.standard_normal((2, 8, 6))
    w = rng.uniform(1.0, 2.0, (2, 6))
    got, table = algebra.real_columns(
        jax.device_put(jnp.asarray(b), NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))),
        jax.device_put(jnp.asarray(w), NamedSharding(cpu_mesh_2x2, P())), cpu_mesh_2x2)
    got, table = np.asarray(got), np.asarray(table)
    want = np.einsum("qip,qp,qjp->qij", b, 1.0 / w, b.conj()).real
    np.testing.assert_allclose(np.einsum("qip,qp,qjp->qij", got, 1.0 / table, got), want, atol=1e-12)


def _toy(rng, n_mu, grid, q):
    """Fields on a small sphere closed under ``G -> -G - 2q``, random tables and spheres."""
    from common.fft_helpers import SphereBoxPlan
    cart = np.eye(3) + 0.1
    freq = [np.arange(-(n // 2), n // 2 + 1) for n in grid]
    g = np.stack(np.meshgrid(*freq, indexing="ij"), -1).reshape(-1, 3)
    g = g[(((g + q) @ cart) ** 2).sum(1) <= 5.5]
    assert np.abs(2 * g + 1).max() < min(grid)                      # inside the box
    n_g, pad = len(g), 3
    g, live = np.pad(g, ((0, pad), (0, 0))), np.arange(n_g + pad) < n_g
    plan = SphereBoxPlan.from_gvecs(g[:, 0], g[:, 1], g[:, 2], grid, mask=live)
    n_r, n_at, n_s, r = int(np.prod(grid)), 2, 11, 5
    index = np.stack([rng.choice(n_r, n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    position = (np.stack(np.unravel_index(index, grid), -1) / np.asarray(grid)
                + rng.integers(-1, 2, (n_at, n_s, 3)))
    atoms = btf.Atoms(*(jnp.asarray(x) for x in (
        index, position, rng.standard_normal((n_at, n_s, r)),
        btm.cover_table(index, [n_s, n_s], n_r))))

    def orbital_set():
        k = rng.standard_normal((3, n_at, r, r))
        return btf.OrbitalSet(*(jnp.asarray(x) for x in (
            rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r)), rng.standard_normal((3, n_r)),
            k + np.swapaxes(k, -1, -2))))
    waves, paired = btf.make_waves(q, g, live, cart=cart, plan=plan, position=position)
    f = (rng.standard_normal((n_mu, n_g + pad)) + 1j * rng.standard_normal((n_mu, n_g + pad))) * live
    if paired:
        f = f + np.conj(f[:, waves.partner])
    return f, plan, atoms, [orbital_set(), orbital_set()], waves, paired


@pytest.mark.parametrize("q", [(0.5, 0.0, 0.0), (0.1, -0.2, 0.3)])
@pytest.mark.parametrize("n_mu, block", [(16, 2), (12, 2), (20, 3)])
def test_mesh_programs_equal_one_device(cpu_mesh_2x2, monkeypatch, q, n_mu, block):
    """Fields, overlaps and their transpose, with real arithmetic where ``q = -q``; the plane
    waves in several chunks."""
    import runtime.tiles
    for program in (btf.field_program, btf.moment_program, btf.pull_program):
        program.cache_clear()
    monkeypatch.setattr(runtime.tiles, "TILE_BYTES", 32 * n_mu * 30)
    rng, grid = np.random.default_rng(n_mu), (8, 7, 8)
    f, plan, atoms, sets, waves, paired = _toy(rng, n_mu, grid, np.asarray(q))
    assert paired == (q[0] == 0.5)
    by_row, face, mesh = P(None, ("x", "y"), None), P(None, "x", "y"), cpu_mesh_2x2

    def put(x, spec=P()):
        return jax.tree.map(lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)), x)
    # F = v sum_mu zeta_mu (h^-1)^+_(mu nu).
    h_inv = rng.standard_normal((n_mu, n_mu)) + (0 if paired else 1j) * rng.standard_normal(
        (n_mu, n_mu))
    v = rng.uniform(0.1, 1.0, f.shape[1])
    if paired:
        v = 0.5 * (v + v[waves.partner])
    zeta = np.linalg.solve(np.conj(h_inv), f / v)
    field = btf.field_program(mesh)(put(zeta[None], by_row), put(h_inv[None], face), put(v))
    np.testing.assert_allclose(np.asarray(field)[0], f, atol=1e-9)
    if paired:                                                      # an odd error is taken out
        noise = 1e-3 * (rng.standard_normal(f.shape) + 1j * rng.standard_normal(f.shape))
        noise = noise - np.conj(noise[:, waves.partner])
        even, odd = btf.even_program(mesh)(field + put(noise[None], by_row), put(waves.partner))
        assert 1e-5 < float(odd) < 1e-1
        np.testing.assert_allclose(np.asarray(even)[0], f, atol=1e-9)

    on = put(waves)
    right = np.asarray(btf.right_factors(jnp.asarray(f), jax.tree.map(jnp.asarray, waves), sets,
                                         atoms, plan))
    want = np.einsum("mx,sknx->skmn", np.conj(f), right).reshape(8, n_mu, n_mu)
    got = btf.moment_program(mesh, plan, block, paired, 2, True)(
        field, on, tuple(put(s) for s in sets), put(atoms))
    assert got.dtype == (jnp.float64 if paired else jnp.complex128)
    np.testing.assert_allclose(np.asarray(got), np.conj(np.swapaxes(want, 1, 2)), rtol=1e-9,
                               atol=1e-9 * np.abs(want).max())

    s = rng.standard_normal((4, n_mu, n_mu)) + (0 if paired else 1j) * rng.standard_normal(
        (4, n_mu, n_mu))
    s = s + np.conj(np.swapaxes(s, -1, -2))
    acc = btf.empty_pull_program(mesh, int(np.prod(grid)), (2, 5))()
    pull = btf.pull_program(mesh, plan, block, paired, True)
    for part in (0.25, 0.75):                                       # it accumulates
        acc = pull(acc, field, put(part * s, face), on, put(atoms))
    table, constant, kernel = btf.finish_pull_program(mesh)(acc)
    # <table, Theta> + <kernel, K> + <constant, c> is the trace with the forward moments; the
    # slope entry is the trace with (m + 1) S_(m+1).
    slope = np.stack([(m + 1) * s[m + 1] if m < 3 else 0 * s[0] for m in range(4)])
    for e, mats in enumerate((s, slope)):
        trace = np.einsum("knm,kmn->", mats, want[:4]).real
        pulled = float(jnp.sum(table[e] * sets[0].theta) + jnp.sum(kernel[e] * sets[0].kernel)
                       + jnp.sum(constant[e] * sets[0].constant))
        assert abs(pulled - trace) < 1e-8 * abs(trace), (pulled, trace)
