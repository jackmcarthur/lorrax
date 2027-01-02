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
from tests._band_tail_tools import clear_programs, closure_moments, electron_pull  # noqa: E402
from solvers.moment_tail import (                                   # noqa: E402
    COMMON_NODES, COMMON_POLES, common_pole_residues, local_ops, ritz_value_and_vectors)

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
                                FACTOR * ritz_value_and_vectors(ops, moments)[0], FACTOR)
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
        a = ritz_value_and_vectors(ops, [jnp.asarray(m)[None] for m in moments])[0]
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
    basis = rng.standard_normal((n_at, n_s, r))
    atoms = btf.Atoms(*(jnp.asarray(x) for x in (
        index, position, basis, btm.cover_table(index, [n_s, n_s], n_r))))
    g_cart = jnp.asarray(btm.box_momenta(grid, cart))
    long_waves = 1.5

    def orbital_set():
        th = rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))
        th[:btm.N_LEFT, :btm.N_LEFT] = 0.5 * (
            th[:btm.N_LEFT, :btm.N_LEFT] + np.swapaxes(th[:btm.N_LEFT, :btm.N_LEFT], 0, 1))
        k = rng.standard_normal((3, n_at, r, r))
        km = k + np.swapaxes(k, -1, -2)
        co = btf.constant_field_rows(jnp.asarray(th), jnp.asarray(km), atoms, g_cart,
                                     grid=grid, long_waves=long_waves)
        return btf.OrbitalSet(jnp.asarray(th), co, jnp.asarray(km))
    waves, paired = btf.make_waves(q, g, live, cart=cart, plan=plan, position=position)
    f = (rng.standard_normal((n_mu, n_g + pad)) + 1j * rng.standard_normal((n_mu, n_g + pad))) * live
    if paired:
        f = f + np.conj(f[:, waves.partner])
    return f, plan, atoms, [orbital_set(), orbital_set()], waves, paired, cart, long_waves


@pytest.mark.parametrize("q", [(0.5, 0.0, 0.0), (0.1, -0.2, 0.3)])
@pytest.mark.parametrize("n_mu, block", [(16, 2), (12, 2), (20, 3)])
def test_mesh_programs_equal_one_device(cpu_mesh_2x2, monkeypatch, q, n_mu, block):
    """Fields, overlaps and their transpose, with real arithmetic where ``q = -q``; the plane
    waves in several chunks."""
    import runtime.tiles
    btf.field_program.cache_clear()
    clear_programs()
    monkeypatch.setattr(runtime.tiles, "TILE_BYTES", 32 * n_mu * 30)
    rng, grid = np.random.default_rng(n_mu), (8, 7, 8)
    f, plan, atoms, sets, waves, paired, cart, long_waves = _toy(rng, n_mu, grid, np.asarray(q))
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
    if paired:                                  # zeta in parts of two rows of every rank; an odd error is taken out
        noise = 1e-3 * (rng.standard_normal(f.shape) + 1j * rng.standard_normal(f.shape))
        own = (zeta + noise - np.conj(noise[:, waves.partner])).reshape(4, n_mu // 4, -1)
        rows, odd = put(np.zeros((1, *f.shape)), by_row), put(np.float64(0.0))
        for first in range(0, n_mu // 4, 2):
            part = own[:, first:first + 2].reshape(1, -1, f.shape[1])
            rows, odd = btf.even_rows_program(mesh)(rows, odd, put(part, by_row), put(waves.partner), put(np.int32(first)))
        assert 1e-5 < float(odd) < 1e-1
        np.testing.assert_allclose(np.asarray(rows)[0], btf.real_rows(zeta), atol=1e-9)
        real = btf.field_program(mesh)(rows, put(h_inv[None], face), put(v))
        np.testing.assert_allclose(np.asarray(real)[0], btf.real_rows(f), atol=1e-9)

    on = put(waves)
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    n_at, n_s = int(atoms.index.shape[0]), int(atoms.index.shape[1])
    atoms_sh = btf.build_sharded_atoms(
        np.asarray(atoms.index), np.asarray(atoms.basis), np.full(n_at, n_s, dtype=np.int32),
        mesh, grid=grid, n_atoms=n_at
    )
    sets_g = tuple(btf.build_orbital_sets_g(
        np.stack([np.asarray(s.theta) for s in sets], axis=0),
        np.stack([np.asarray(s.kernel) for s in sets], axis=0),
        atoms_sh, g_grid, g_tables, mesh=mesh, long_waves=long_waves, alias_free=False,
    ))

    right = np.asarray(btf.right_factors(jnp.asarray(f), jax.tree.map(jnp.asarray, waves), sets,
                                         atoms, plan))
    want = np.einsum("mx,sknx->skmn", np.conj(f), right).reshape(8, n_mu, n_mu)
    got = closure_moments(mesh, plan, block, paired, field, on, sets_g, atoms_sh)
    assert got.dtype == (jnp.float64 if paired else jnp.complex128)
    np.testing.assert_allclose(np.asarray(got), np.conj(np.swapaxes(want, 1, 2)), rtol=1e-9,
                               atol=1e-9 * np.abs(want).max())

    s = rng.standard_normal((4, n_mu, n_mu)) + (0 if paired else 1j) * rng.standard_normal(
        (4, n_mu, n_mu))
    s = s + np.conj(np.swapaxes(s, -1, -2))
    crys_stub = type("Stub", (), {"g_grid": g_grid, "g_tables": g_tables, "atoms": atoms_sh, "grid": grid})()
    acc = btf.empty_pull_for_crystal(mesh, crys_stub, plan=plan)
    for part in (0.25, 0.75):                                       # it accumulates
        acc = electron_pull(mesh, plan, block, paired, acc, field, put(part * s, face), on, atoms_sh)
    table_g, kernel_sh = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(acc, atoms_sh, long_waves)
    table = np.asarray(btf.expand_table_g_to_rbox_program(mesh, g_grid)(table_g, g_tables))
    kernel = np.transpose(np.asarray(kernel_sh)[:n_at], (1, 2, 0, 3, 4))
    # <table_folded, Theta> + <kernel_folded, K> equals the trace with the forward moments; the
    # slope entry is the trace with (m + 1) S_(m+1).
    slope = np.stack([(m + 1) * s[m + 1] if m < 3 else 0 * s[0] for m in range(4)])
    for e, mats in enumerate((s, slope)):
        trace = np.einsum("knm,kmn->", mats, want[:4]).real
        pulled = float(np.sum(table[e] * np.asarray(sets[0].theta))
                       + np.sum(kernel[e] * np.asarray(sets[0].kernel)))
        assert abs(pulled - trace) < 1e-8 * abs(trace), (pulled, trace)


def test_common_pole_samples_succeeds_with_indefinite_nonhermitian_and_zero_pivot(
        cpu_mesh_2x2, monkeypatch):
    """Non-commuting I + W_A dK with M[:h, :h] == 0 and indefinite Hermitian part fails unpivoted
    block_inverse(hermitian=False) (both local sweep and recursive mesh) while Woodbury HPD
    common_pole_samples succeeds on local_ops and face_ops."""
    import sys
    from distrib_la import block_inverse, block_inverse_local
    bi_mod = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi_mod, "_SWEEP_EXTENT", 1)
    monkeypatch.setattr(bi_mod, "_GATHER_EXTENT", 2)

    ops = local_ops()
    w_a = np.array([[2.0, -3.0], [-3.0, 5.0]]) / 10.0
    d_pos = np.array([[0.8, 0.2], [0.2, 0.06]]) * 10.0
    m = np.eye(2) - w_a @ d_pos
    assert abs(m[0, 0]) < 1e-14                                     # vanishing leading block
    assert np.linalg.eigvalsh(0.5 * (m + m.T))[0] < -0.1            # indefinite Hermitian part
    assert np.linalg.eigvals(m).real.min() > 0.2                    # strictly invertible
    # Control: unpivoted block_inverse_local(hermitian=False) fails on the zero leading block.
    bad_loc = np.asarray(block_inverse_local(jnp.asarray(m)[None], hermitian=False))[0]
    assert not np.isfinite(bad_loc).all() or np.linalg.norm(bad_loc @ m - np.eye(2)) > 1.0
    weak = w_a + 0.05 * np.eye(2)
    s_a = weak - w_a
    samples = common_pole_samples(
        ops, jnp.asarray(weak)[None], [jnp.asarray(-d_pos)[None]], [jnp.asarray(s_a)[None]])
    ref_w = np.linalg.solve(m, w_a)
    ref_t = np.eye(2) - weak + w_a - ref_w
    np.testing.assert_allclose(np.asarray(samples[1])[0], ref_t, atol=1e-9)

    # Distributed 4x4 check (block-cyclic 2x2 tiles -> recursive split sees a11 = m[0,0]*I_2 == 0).
    w_a4, d4, weak4, s_a4 = (np.kron(np.eye(2), a) for a in (w_a, d_pos, weak, s_a))
    m4 = np.eye(4) - w_a4 @ d4
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    bad_dist = np.asarray(block_inverse(
        jax.device_put(jnp.asarray(m4)[None], face), mesh=cpu_mesh_2x2, hermitian=False))[0]
    assert not np.isfinite(bad_dist).all()
    got_dist = common_pole_samples(
        algebra.face_ops(cpu_mesh_2x2),
        jax.device_put(jnp.asarray(weak4)[None], face),
        [jax.device_put(jnp.asarray(-d4)[None], face)],
        [jax.device_put(jnp.asarray(s_a4)[None], face)],
    )
    np.testing.assert_allclose(np.asarray(got_dist[1])[0], np.kron(np.eye(2), ref_t), atol=1e-9)


def test_frame_stage_nullspace_power3_cancellation_and_exact_v_when_zero_tail():
    """24x24 dense rank-16 singular V (cond=1e9): nullspace bounded, h_sub power-3 exact,
    and static_stage with trailing v returns V~ == V identically when K_t = 0."""
    ops, rng, n, rank = local_ops(), np.random.default_rng(42), 24, 16
    q_mat, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    u_range, u_null = q_mat[:, :rank], q_mat[:, rank:]
    eigs = np.geomspace(1.0, 1.0e-9, rank)
    v = (u_range * eigs) @ u_range.conj().T
    fr = algebra.frame_stage(ops, [jnp.asarray(v)[None]])
    h, h_inv, h_sub = (np.asarray(fr[k])[0] for k in ("h", "h_inv", "h_sub"))
    np.testing.assert_allclose(h @ h.conj().T, v, atol=1e-8 * np.abs(v).max())
    assert np.linalg.norm(h_inv @ u_null, 2) < 5e-3
    # Power-3 cancellation at lambda ~ 1e-8 * max(diag(V)): h_inv V B V h_inv^H == h_sub^H B h_sub.
    idx = int(np.argmin(np.abs(eigs - 1.0e-8 * np.max(np.diag(v).real))))
    u_small = u_range[:, idx : idx + 1]
    b_mat = u_small @ u_small.conj().T
    m_all = h_inv @ v @ b_mat @ v @ h_inv.conj().T
    m_sto = h_sub.conj().T @ b_mat @ h_sub
    assert np.linalg.norm(m_all - m_sto, 2) < 1e-10
    # Trailing v in static_stage gives exact V~ == V when K_t == 0 (closure == stored).
    stored = [jnp.asarray((0.1 * np.eye(n) + 0j) * EDGE**k)[None] for k in range(4)]
    closure = [jnp.asarray((h_sub.conj().T @ (0.1 * np.eye(n)) @ h_sub) * EDGE**k)[None]
               for k in range(4)]
    out = algebra.static_stage(
        ops, [*closure, *stored, jnp.asarray(h_sub)[None], jnp.asarray(v)[None]],
        n_sets=1, g_s=G_S, edge=EDGE, first=1.0)
    np.testing.assert_allclose(np.asarray(out["v_screen"])[0], v, atol=1e-12)


def test_passive_tail_kernels_high_x_and_two_line_scalar_bias():
    """Single lines up to x = 25 stay strictly passive & monotone; 2-line scalar bias < 0.5%."""
    ops = local_ops()
    h = jnp.ones((1, 1, 1))
    for x in (1.5, 3.0, 10.0, 15.0, 25.0):
        w_tail, w_sub = 0.05, 1.0
        closure = [jnp.full((1, 1, 1), (w_sub + w_tail * x**k) * EDGE**k) for k in range(4)]
        stored = [jnp.full((1, 1, 1), w_sub * EDGE**k) for k in range(4)]
        m, reg, k0, a0 = omitted_moments(ops, closure, stored, h, EDGE, factor=FACTOR,
                                         return_static=True)
        weak, change = tail_kernels(ops, m, reg, k0, FACTOR, static_total=a0)
        assert float(k0[0, 0, 0]) >= -1e-12
        assert 0.0 < float(weak[0, 0, 0]) <= 1.0 + 1e-12
        dk1, dk2 = float(change[0][0, 0, 0]), float(change[1][0, 0, 0])
        assert dk1 <= 1e-12 and dk2 <= dk1 + 1e-12

    # 2-line scalar benchmark: A_tot - J_reg(T_0) cuts bias below 0.5% (old A_tot - A_reg > 1.5%).
    lines, w_sub = ((1.5, 0.5), (5.0, 0.5)), 10.0
    closure = [jnp.full((1, 1, 1), (w_sub + sum(w * x**k for x, w in lines)) * EDGE**k)
               for k in range(4)]
    stored = [jnp.full((1, 1, 1), w_sub * EDGE**k) for k in range(4)]
    _, reg, k0, a0 = omitted_moments(ops, closure, stored, h, EDGE, factor=FACTOR,
                                     return_static=True)
    exact = FACTOR * sum(w / x for x, w in lines)
    err_new = abs(float(k0[0, 0, 0]) - exact) / exact
    err_old = abs(float(FACTOR * (a0[0, 0, 0] - algebra._REG_INV_SUM * reg[0, 0, 0])) - exact) / exact
    assert err_new < 0.005, (err_new, err_old)
    assert err_old > 0.015


def test_algebra_cache_hygiene_group_width_empty_cols_and_column_sums(cpu_mesh_2x2, monkeypatch):
    """_local_program shares one cache entry across varying floats; group_width honors
    available_bytes and LORRAX_FORCE_DISTRIBUTED_LA; empty columns and column_sums work."""
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    # 1. _local_program cache hit across varying edge/first/g_s.
    algebra._local_program.cache_clear()
    rng = np.random.default_rng(13)
    operands, _, _ = _stage_operands(rng, 2, 8, 4, real=True)
    sharded = [jax.device_put(jnp.asarray(a), face) for a in operands]
    algebra.run_stage(algebra.static_stage, cpu_mesh_2x2, sharded, whole=True,
                      n_sets=2, g_s=2.0, edge=4.7, first=0.8)
    info1 = algebra._local_program.cache_info()
    algebra.run_stage(algebra.static_stage, cpu_mesh_2x2, sharded, whole=True,
                      n_sets=2, g_s=1.0, edge=5.3, first=0.6)
    info2 = algebra._local_program.cache_info()
    assert info2.currsize == info1.currsize == 1 and info2.hits == info1.hits + 1

    # 2. group_width with explicit available_bytes and LORRAX_FORCE_DISTRIBUTED_LA.
    assert algebra.group_width(8, 32, cpu_mesh_2x2, available_bytes=1 << 30) >= 4
    assert algebra.group_width(8, 2048, cpu_mesh_2x2, available_bytes=1 << 20) == 1
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    assert algebra.group_width(8, 32, cpu_mesh_2x2, available_bytes=1 << 34) == 1
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA")

    # 3. real_columns / real_matrices with 0 columns.
    empty_b = jax.device_put(jnp.zeros((2, 8, 0), dtype=jnp.complex128), face)
    empty_w = jax.device_put(jnp.zeros((2, 0), dtype=jnp.float64), NamedSharding(cpu_mesh_2x2, P()))
    assert algebra.real_matrices(empty_b, cpu_mesh_2x2, 1e-12).all()
    out_b, out_w = algebra.real_columns(empty_b, empty_w, cpu_mesh_2x2)
    assert out_b.shape == (2, 8, 0) and out_b.dtype == jnp.float64 and out_w.shape == (2, 0)

    # 4. column_sums on 2x2 mesh matches exact real column sums.
    mat = rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))
    got = algebra.column_sums(jax.device_put(jnp.asarray(mat), face), cpu_mesh_2x2)
    np.testing.assert_allclose(got, mat.real.sum(axis=1), atol=1e-12)


def test_electron_sigma_symmetric_degen_host_spill_streaming_and_near_window(
        cpu_mesh_2x2, monkeypatch):
    """band_tail_electrons: symmetric TOL_DEGENERACY_RY averaging on both full & subtracted
    without boundary bleed, QHostSpill streaming without materialize_device + zero leak,
    and empty-near fallback."""
    from types import SimpleNamespace
    from common import collectives
    from common.q_store import HostQStore
    from gw import band_tail_electrons as bte, cohsex_sigma, qsgw_utils
    from gw.v_source import is_v_source

    # 1. symmetrized averages exact degeneracies (< 1e-6 Ry) and NOT accidental 5e-4 Ry gaps.
    energy = np.array([[0.0, 5e-7, 5e-4, 1.0, 1.0 + 2e-7]])         # n_external=4; band 4 is outside
    irr_idx = np.array([0])
    raw = np.array([[[1.0, 3.0, 5.0, 7.0, 100.0]]])                 # (1, k=1, n=5)
    sym_sliced = bte.symmetrized(raw[..., :4], energy[:, :4], irr_idx)
    np.testing.assert_allclose(sym_sliced[0, 0, :2], [2.0, 2.0])    # exact multiplet averaged
    np.testing.assert_allclose(sym_sliced[0, 0, 2], 5.0)            # 5e-4 Ry gap NOT averaged
    np.testing.assert_allclose(sym_sliced[0, 0, 3], 7.0)            # band 4 (100.0) did NOT bleed

    # 2. _stored_part streams HostQStore via VSource without calling materialize_device, and
    # releases all stores cleanly.
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    stores = []
    for p in range(4):
        arr = jax.device_put(jnp.full((2, 4, 4), float(p + 1), dtype=jnp.complex128), face)
        st = HostQStore(collectives.spill_to_q_host(arr, delete=True), mesh_xy=cpu_mesh_2x2)

        def _forbid_materialize(*args, **kwargs):
            raise AssertionError("materialize_device must not be called on spilled stores")
        st.materialize_device = _forbid_materialize
        stores.append(st)

    seen_vsource = []

    class _FakeWedge:
        def with_values(self, val):
            seen_vsource.append(is_v_source(val))
            return val

    levels = SimpleNamespace(
        band_energy=np.array([[0.1, 0.1 + 4e-7, 0.5, 0.9]]),
        energy=np.array([[0.1, 0.1 + 4e-7, 0.5, 0.9]]),
        occupation=np.array([[1.0, 1.0, 0.0, 0.0]]),
        top_ry=0.1,
        n_internal=4,
    )
    tail = SimpleNamespace(
        crystal=SimpleNamespace(levels=levels),
        n_external=4,
        wedge=_FakeWedge(),
        receipt={},
    )
    # Deterministic asymmetric raw diag across the degenerate pair (0, 1) to test cancellation.
    monkeypatch.setattr(cohsex_sigma, "compute_sigma_x",
                        lambda wfns, inter, meta, mesh, Gij=None, receipt_label="": np.array(
                            [[-1.0, -3.0, -2.0, -4.0]]))
    monkeypatch.setattr(qsgw_utils, "static_sigma_diag_to_host", lambda sx, mesh: sx)

    sub = bte._stored_part(tail, stores, None, None, cpu_mesh_2x2)
    assert sub.shape == (2, 1, 4)
    assert seen_vsource == [True, True, True, True]
    assert all(st.is_deleted() and st.host_resident_bytes() == 0 for st in stores)

    # 3. internal_electron_sigma applies the exact same symmetrized to full & subtracted
    # and handles an empty near window cleanly (fallback to all energy).
    monkeypatch.setattr(bte, "_closure_part",
                        lambda t, acc, irr, mesh: bte.symmetrized(
                            np.array([[[1.0, 3.0, 2.0, 4.0]], [[0.1, 0.3, 0.2, 0.4]]]),
                            t.crystal.levels.energy[:, :t.n_external], irr))
    monkeypatch.setattr(bte, "_stored_part",
                        lambda t, low, wfns, meta, mesh: np.array(
                            [[[1.0, 3.0, 2.0, 4.0]], [[0.1, 0.3, 0.2, 0.4]]]))
    # Make all energies far below top_ry - reach so initial `near` mask is empty.
    far_levels = SimpleNamespace(
        band_energy=np.array([[-50.0, -50.0 + 4e-7, -40.0, -30.0]]),
        energy=np.array([[-50.0, -50.0 + 4e-7, -40.0, -30.0]]),
        occupation=np.array([[1.0, 1.0, 1.0, 1.0]]),
        top_ry=0.0,
        n_internal=4,
    )
    tail_far = SimpleNamespace(crystal=SimpleNamespace(levels=far_levels), n_external=4, receipt={})
    res = bte.internal_electron_sigma(
        tail_far, None, [], None, None, cpu_mesh_2x2,
        sym=SimpleNamespace(irr_idx_k=np.array([0])), lap=lambda _msg: None)
    # Identical asymmetric inputs cancel identically to 0.0 on the degenerate pair!
    np.testing.assert_allclose(res.value, 0.0, atol=1e-14)
    np.testing.assert_allclose(res.slope, 0.0, atol=1e-14)
    assert "electron_term_mev" in tail_far.receipt


def test_common_pole_samples_tiny_dk_with_ulp_overshoot_and_static_panel_budget(
        cpu_mesh_2x2, monkeypatch):
    """Critic 1 P1-2, P2-3 & Critic 2 P2-1: common_pole_samples handles ||dK||=1e-7*||K_0||
    with -1e-16*||K_0|| rounding overshoot cleanly; _panel_budget never calls memory.room()."""
    import sys
    from lxkit import memory

    n = 4
    k0 = np.diag([1.0, 0.8, 0.5, 0.2])
    weak = np.linalg.inv(np.eye(n) + k0)
    # ||dK|| = 1e-7 * ||K_0|| on modes 0..2, plus a -1e-16 * ||K_0|| rounding overshoot on mode 3.
    d_true = np.diag([1.0e-7, 5.0e-8, 2.0e-8, -1.0e-16])
    w_a = 0.7 * weak
    s_a = weak - w_a

    # Local ops
    loc_samples = common_pole_samples(
        local_ops(), jnp.asarray(weak)[None], [jnp.asarray(-d_true)[None]], [jnp.asarray(s_a)[None]])
    assert all(np.isfinite(np.asarray(x)).all() for x in loc_samples)
    ref_dw = w_a @ np.diag(np.maximum(np.diag(d_true), 0.0)) @ np.linalg.inv(
        np.eye(n) - np.diag(np.maximum(np.diag(d_true), 0.0)) @ w_a) @ w_a
    ref_t = np.eye(n) - weak - ref_dw
    np.testing.assert_allclose(np.asarray(loc_samples[1])[0], ref_t, atol=1.0e-12)

    # Distributed face_ops on 2x2 mesh
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    dist_samples = common_pole_samples(
        algebra.face_ops(cpu_mesh_2x2),
        jax.device_put(jnp.asarray(weak)[None], face),
        [jax.device_put(jnp.asarray(-d_true)[None], face)],
        [jax.device_put(jnp.asarray(s_a)[None], face)],
    )
    assert all(np.isfinite(np.asarray(x)).all() for x in dist_samples)
    np.testing.assert_allclose(np.asarray(dist_samples[1])[0], ref_t, atol=1.0e-12)

    # Critic 2 P2-1: block_inverse._panel_budget uses static memory.run()['budget'], never room().
    import distrib_la  # noqa: F401
    _ = distrib_la.block_inverse
    bi_mod = sys.modules["distrib_la.block_inverse"]

    def _forbid_room(*args, **kwargs):
        raise AssertionError("memory.room() must not be called by block_inverse._panel_budget")

    monkeypatch.setattr(memory, "room", _forbid_room)
    monkeypatch.setattr(memory, "run", lambda: {"budget": 4 << 30})
    cap = bi_mod._panel_budget(jnp.zeros((1, 4, 4)), cpu_mesh_2x2)
    assert cap == 256 << 20


def test_occ_diag_full_handles_wider_gij_and_refuses_oversized():
    """Critic 1 P1-4: _occ_diag_full pads by nb_full - diag.shape[1] when diag.shape[1] > nb_sigma."""
    from gw.cohsex_sigma import _occ_diag_full

    nk, nb_sigma, n_internal, nb_full = 2, 4, 7, 10
    occ_2d = jnp.ones((nk, n_internal), dtype=jnp.float64)
    got_2d = np.asarray(_occ_diag_full(occ_2d, nb_sigma, nb_full))
    assert got_2d.shape == (nk, nb_full)
    np.testing.assert_array_equal(got_2d[:, :n_internal], 1.0)
    np.testing.assert_array_equal(got_2d[:, n_internal:], 0.0)

    occ_3d = jnp.broadcast_to(jnp.eye(n_internal, dtype=jnp.float64), (nk, n_internal, n_internal))
    got_3d = np.asarray(_occ_diag_full(occ_3d, nb_sigma, nb_full))
    assert got_3d.shape == (nk, nb_full)
    np.testing.assert_array_equal(got_3d[:, :n_internal], 1.0)
    np.testing.assert_array_equal(got_3d[:, n_internal:], 0.0)

    too_wide = jnp.ones((nk, nb_full + 1), dtype=jnp.float64)
    with pytest.raises(ValueError, match="exceeds nb_full"):
        _occ_diag_full(too_wide, nb_sigma, nb_full)


def _make_small_sigma_fixture(mesh, seed=17):
    """Lightweight 4-device CPU Wavefunctions + meta + QirrOperator fixture."""
    from types import SimpleNamespace
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import SymMaps

    rng = np.random.default_rng(seed)
    kgrid = (1, 1, 2)
    nk = 2
    nb = 4
    n_occ = 2
    n_mu = 8
    fft_grid = (2, 2, 2)
    rep = NamedSharding(mesh, P())
    cidx = np.stack(np.unravel_index(np.arange(n_mu), fft_grid), 1).astype(np.int32)
    kfull = np.stack(np.unravel_index(np.arange(nk), kgrid), 1) / np.asarray(kgrid, dtype=np.float64)
    wfn_stub = SimpleNamespace(
        kgrid=kgrid, fft_grid=fft_grid, nk=nk, kpoints=kfull,
        sym_matrices=np.eye(3, dtype=np.int32)[None, :, :],
        sym_translations=np.zeros((1, 3), dtype=np.float64),
        trs_holds=True, nbands=nb, nspinor=1, celvol=125.0,
        bvec=np.eye(3, dtype=np.float64),
    )
    sym = SymMaps(wfn_stub)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan_u = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=1,
        parent_k_frac=kfull, layout=basis.layout,
    )
    enk = np.array([[-0.8, -0.3, 0.4, 0.9], [-0.7, -0.25, 0.45, 0.95]], dtype=np.float64)
    occ_np = np.array([[1.0, 1.0, 0.0, 0.0]] * nk, dtype=np.float64)
    psi_k = (rng.standard_normal((nk, nb, n_mu)) + 1j * rng.standard_normal((nk, nb, n_mu))) * 0.25
    psi_pk = psi_k[:, :, None, :]
    nmu_dev = device_put_process_local(psi_pk, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    mun_dev = device_put_process_local(
        psi_pk.transpose(0, 2, 3, 1).copy(), NamedSharding(mesh, P(None, None, "x", "y"))
    )
    enk_dev = device_put_process_local(enk, rep)
    occ_dev = device_put_process_local(occ_np, rep)
    parent = ParentGreenCarrier(nmu_dev, mun_dev, enk_dev, occ_dev, plan_u)
    slices = BandSlices.from_band_edges(0, 0, n_occ, nb, nb, b4_logical=nb)
    wfns = Wavefunctions(enk_dev, occ_dev, slices, green_parent=parent)
    meta = SimpleNamespace(
        kgrid=kgrid, nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2], nk_tot=nk,
        nb_sigma=nb, b_id_4_sigma_user=nb, nelec=n_occ,
        nspin=1, nspinor=1, nspinor_wfnfile=1,
        mu_basis=basis, mu_active_mask=np.ones(n_mu, dtype=bool),
        n_rmu=n_mu, cell_volume=125.0, bvec=np.eye(3, dtype=np.float64),
        fft_grid=fft_grid,
    )
    return rng, wfns, meta, sym, nk, nb, n_mu


def test_r2_lane4_shared_pole_sigma_batched_table_no_gc_no_room_and_face_reuse(
        cpu_mesh_2x2, monkeypatch):
    """SharedPoleSource Sigma_c uses ONE batched WindowTable (zero integrate_window calls),
    reuses _pre_subtile_faces (zero duplicate pad_to_axis), skips gc.collect() on 1-batch
    sweeps, and skips memory.room() when room_bytes is passed (exact parity < 1e-12)."""
    from common.collectives import device_put_process_local, gather_to_host
    from common.units import RYD_TO_EV
    from ffi import fft as F
    from gw.mpa import sigma as sigma_mod
    from gw.mpa.sigma_pole_source import SharedPoleSource
    from gw.ppm_accumulators import DeviceOmegaAccumulator
    from gw.ppm_sigma import on_shell_request
    from lxkit import memory as lx_mem

    rng, wfns, meta, sym, nk, nb, n_mu = _make_small_sigma_fixture(cpu_mesh_2x2, seed=41)
    sh_4d = NamedSharding(cpu_mesh_2x2, P(None, None, "x", "y"))
    w3 = np.asarray(COMMON_POLES, dtype=np.float64) * 3.0
    raw = rng.standard_normal((3, nk, n_mu, n_mu)) + 1j * rng.standard_normal((3, nk, n_mu, n_mu))
    b3 = 0.05 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    omega_grid = np.array([-0.4, 0.05, 0.5], dtype=np.float64)
    efermi_ry = 0.05
    eta_ry = 0.05
    e_rel_ev = (np.asarray(wfns.enk, dtype=np.float64) - efermi_ry) * RYD_TO_EV
    req = on_shell_request(
        e_eval_rel_ev=e_rel_ev,
        e_dft_rel_ev=e_rel_ev,
        omega_range_ev=np.array([-20.0, 20.0]),
        out_of_grid="clamp",
        irr_idx=np.asarray(sym.irr_idx_k),
        n_parent=int(wfns.green_parent.plan.n_parent),
    )

    with F.xla_reference():
        # Reference with room_bytes=None (both on-shell and grid).
        src_ref_os = SharedPoleSource(
            w3, device_put_process_local(b3, sh_4d), n_mu_logical=n_mu, mesh_xy=cpu_mesh_2x2,
            provenance={"screening_diagrams": "w_rpa"}, already_packed=True,
        )
        res_ref_os = sigma_mod.compute_sigma_c_mpa_omega_grid(
            wfns, src_ref_os, meta, cpu_mesh_2x2,
            request=req, efermi_ry=efermi_ry, regularization_width_ry=eta_ry,
            quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.05,
            pole_batch_size=4, odd_reference=False, print_fn=lambda *a, **k: None,
        )
        ref_os_np = np.asarray(gather_to_host(res_ref_os.sigma_c_kij.pair))
        src_ref_os.release()

        src_ref_g = SharedPoleSource(
            w3, device_put_process_local(b3, sh_4d), n_mu_logical=n_mu, mesh_xy=cpu_mesh_2x2,
            provenance={"screening_diagrams": "w_rpa"}, already_packed=True,
        )
        res_ref_g = sigma_mod.compute_sigma_c_mpa_omega_grid(
            wfns, src_ref_g, meta, cpu_mesh_2x2,
            omega_grid_ry=omega_grid, efermi_ry=efermi_ry, regularization_width_ry=eta_ry,
            quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.05,
            pole_batch_size=4, odd_reference=False, print_fn=lambda *a, **k: None,
        )
        ref_g_np = np.asarray(gather_to_host(res_ref_g.sigma_c_kij))
        src_ref_g.release()

        # Instrumented pass with deterministic room_bytes: assert zero gc.collect, zero room(),
        # zero integrate_window(), and zero redundant pad_to_axis() in _integrate_sigma_batches.
        orig_pad = sigma_mod.pad_to_axis
        orig_pre = sigma_mod._padded_sigma_faces
        pad_calls = []
        pre_calls = []

        def _count_pad(*args, **kwargs):
            pad_calls.append(1)
            return orig_pad(*args, **kwargs)

        def _count_pre(*args, **kwargs):
            pre_calls.append(1)
            return orig_pre(*args, **kwargs)

        def _forbid(name):
            def _fn(*_a, **_kw):
                raise AssertionError(f"{name} must not be called on SharedPoleSource fast path")
            return _fn

        src_os = SharedPoleSource(
            w3, device_put_process_local(b3, sh_4d), n_mu_logical=n_mu, mesh_xy=cpu_mesh_2x2,
            provenance={"screening_diagrams": "w_rpa"}, already_packed=True,
        )
        src_g = SharedPoleSource(
            w3, device_put_process_local(b3, sh_4d), n_mu_logical=n_mu, mesh_xy=cpu_mesh_2x2,
            provenance={"screening_diagrams": "w_rpa"}, already_packed=True,
        )
        with monkeypatch.context() as mp:
            mp.setattr(sigma_mod.gc, "collect", _forbid("gc.collect"))
            mp.setattr(lx_mem, "room", _forbid("memory.room"))
            mp.setattr(DeviceOmegaAccumulator, "integrate_window", _forbid("integrate_window"))
            mp.setattr(sigma_mod, "pad_to_axis", _count_pad)
            mp.setattr(sigma_mod, "_padded_sigma_faces", _count_pre)

            pad_calls.clear()
            pre_calls.clear()
            res_os = sigma_mod.compute_sigma_c_mpa_omega_grid(
                wfns, src_os, meta, cpu_mesh_2x2,
                request=req, efermi_ry=efermi_ry, regularization_width_ry=eta_ry,
                quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.05,
                pole_batch_size=4, odd_reference=False, consume_source=True,
                room_bytes=2 << 30, print_fn=lambda *a, **k: None,
            )
            got_os_np = np.asarray(gather_to_host(res_os.sigma_c_kij.pair))
            assert len(pre_calls) == 1 and len(pad_calls) == 0
            np.testing.assert_allclose(got_os_np, ref_os_np, rtol=1e-12, atol=1e-12)

            pad_calls.clear()
            pre_calls.clear()
            res_g = sigma_mod.compute_sigma_c_mpa_omega_grid(
                wfns, src_g, meta, cpu_mesh_2x2,
                omega_grid_ry=omega_grid, efermi_ry=efermi_ry, regularization_width_ry=eta_ry,
                quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.05,
                pole_batch_size=4, odd_reference=False, consume_source=True,
                room_bytes=2 << 30, print_fn=lambda *a, **k: None,
            )
            got_g_np = np.asarray(gather_to_host(res_g.sigma_c_kij))
            assert len(pre_calls) == 1 and len(pad_calls) == 0
            np.testing.assert_allclose(got_g_np, ref_g_np, rtol=1e-12, atol=1e-12)


def test_r2_lane4_cohsex_stored_tail_room_bytes_skips_memory_room(cpu_mesh_2x2, monkeypatch):
    """compute_sigma_x_stored_tail(..., room_bytes=...) skips memory.room() and matches reference."""
    from common.collectives import device_put_process_local
    from common.q_store import allocate_q_store
    from ffi import fft as F
    from gw import cohsex_sigma
    from lxkit import memory as lx_mem
    from symmetry_maps import QirrOperator

    rng, wfns, meta, _sym, nk, nb, n_mu = _make_small_sigma_fixture(cpu_mesh_2x2, seed=43)
    face_sh = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    wedge = QirrOperator.whole_zone(jax.ShapeDtypeStruct((nk, n_mu, n_mu), jnp.complex128))
    raw_mats = []
    for _ in range(4):
        r = rng.standard_normal((nk, n_mu, n_mu)) + 1j * rng.standard_normal((nk, n_mu, n_mu))
        raw_mats.append(0.1 * (r + np.conj(np.swapaxes(r, -1, -2))))
    weights_list = [np.ones((nk, nb), dtype=np.float64) * (0.5 ** m) for m in range(4)]
    pairs = [(p, m) for p in range(4) for m in range(p + 1)]

    def _make_stores():
        stores = []
        for mat in raw_mats:
            st = allocate_q_store((nk, n_mu, n_mu), np.complex128, face_sh, tier="device")
            st.put_device(0, device_put_process_local(mat, face_sh), delete=True)
            stores.append(st)
        return stores

    with F.xla_reference():
        ref = cohsex_sigma.compute_sigma_x_stored_tail(
            wfns, _make_stores(), wedge, weights_list, pairs, meta, cpu_mesh_2x2, nb_out=nb,
        )

        def _forbid_room(*_a, **_kw):
            raise AssertionError("memory.room() must not be called when room_bytes is passed")

        with monkeypatch.context() as mp:
            mp.setattr(lx_mem, "room", _forbid_room)
            mp.setattr(lx_mem, "run", lambda: {"budget": 4 << 30})
            got = cohsex_sigma.compute_sigma_x_stored_tail(
                wfns, _make_stores(), wedge, weights_list, pairs, meta, cpu_mesh_2x2, nb_out=nb,
                room_bytes=2 << 30,
            )
        assert len(got) == len(ref) == 10
        for g_arr, r_arr in zip(got, ref):
            np.testing.assert_allclose(g_arr, r_arr, rtol=1e-12, atol=1e-12)


def test_r2_lane4_band_tail_fused_checks_and_deferred_odd(cpu_mesh_2x2):
    """Fused device checks (algebra.all_finite_dev, weakest_scale_program, trial_stats_program)
    match algebra references to <1e-14, and Potentials.make(..., sync_odd=False) defers odd sync."""
    from common.collectives import device_put_process_local
    from gw import band_tail as bt

    rng = np.random.default_rng(51)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    a_np = rng.standard_normal((2, 6, 6)) + 1j * rng.standard_normal((2, 6, 6))
    b_np = np.abs(rng.standard_normal((2, 6, 6))) + 0.5
    b_np = 0.5 * (b_np + np.swapaxes(b_np, -1, -2))
    a_dev = device_put_process_local(a_np, face)
    b_dev = device_put_process_local(b_np, face)

    assert bool(np.all(jax.device_get(algebra.all_finite_dev([a_dev, b_dev], cpu_mesh_2x2)))) is True
    bt._refuse_unsound(cpu_mesh_2x2, a_dev, b_dev)

    bad_np = a_np.copy()
    bad_np[1, 3, 2] = np.nan
    bad_dev = device_put_process_local(bad_np, face)
    assert bool(np.all(jax.device_get(algebra.all_finite_dev([a_dev, bad_dev], cpu_mesh_2x2)))) is False
    with pytest.raises(ValueError, match="GATE w_band_tail_moments"):
        bt._refuse_unsound(cpu_mesh_2x2, a_dev, bad_dev)

    c_np = np.eye(6, dtype=np.float64)[None] - 0.1 * (b_np / (np.linalg.norm(b_np, axis=(-2, -1), keepdims=True) + 1.0))
    c_dev = device_put_process_local(c_np, face)
    got_weak = np.asarray(jax.device_get(algebra.weakest_scale_program(cpu_mesh_2x2)(c_dev)))
    d_np = np.eye(6, dtype=np.float64)[None] - c_np
    tr_d = np.trace(d_np, axis1=-2, axis2=-1)
    tr2_d = np.sum(d_np * d_np, axis=(-2, -1))
    frob_d = np.sqrt(np.maximum(tr2_d, 0.0))
    ref_weak = 1.0 - np.where(tr_d > frob_d, tr2_d / np.where(tr_d > frob_d, tr_d, 1.0), frob_d)
    np.testing.assert_allclose(got_weak, ref_weak, rtol=1e-14, atol=1e-14)

    got_col, got_m0 = jax.device_get(algebra.trial_stats_program(cpu_mesh_2x2)(a_dev, b_dev))
    np.testing.assert_allclose(np.asarray(got_col), algebra.column_sums(a_dev, cpu_mesh_2x2), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(got_m0), algebra.diagonal(b_dev, cpu_mesh_2x2), rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="GATE sigma_band_tail_trial"):
        bt._eval_trial_bounds(np.array([[2.0, 2.0]]), np.array([[1.0, 1.0]]), lowest=1.0)

    # Potentials.make(..., sync_odd=False) returns a device scalar equal to sync_odd=True.
    from common.fft_helpers import SphereBoxPlan
    grid = (4, 4, 4)
    g_raw = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)
    n_mu = 4
    n_g = len(g_raw)
    z_np = rng.standard_normal((1, n_mu, n_g)) + 1j * rng.standard_normal((1, n_mu, n_g))
    z_sh = NamedSharding(cpu_mesh_2x2, P(None, ("x", "y"), None))
    h_inv_np = np.eye(n_mu, dtype=np.float64)[None]
    h_inv_dev = device_put_process_local(h_inv_np, face)
    pot = bt.Potentials.__new__(bt.Potentials)
    pot.mesh = cpu_mesh_2x2
    pot._read = lambda _iq: device_put_process_local(z_np, z_sh)
    pot.q = np.zeros((1, 3), dtype=np.float64)
    pot.g = g_raw.T[None].copy()
    pot.live = np.ones((1, n_g), dtype=bool)
    pot.v = np.ones((1, n_g), dtype=np.float64)
    pot._cart = np.eye(3, dtype=np.float64)
    pot.plan = plan
    pot._position = None
    pot._skip_zero_phase = True
    f_sync, _, p_sync, odd_sync = pot.make(0, h_inv_dev, real=True, sync_odd=True)
    f_def, _, p_def, odd_def = pot.make(0, h_inv_dev, real=True, sync_odd=False)
    assert isinstance(odd_sync, float)
    assert isinstance(odd_def, jax.Array)
    assert p_sync == p_def
    np.testing.assert_allclose(float(jax.device_get(odd_def)), odd_sync, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(f_def), np.asarray(f_sync), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("with_atoms", [False, True])
def test_r2_lane4_electrons_closure_fused_finish_and_seams(
        request, mesh_name, with_atoms, monkeypatch):
    """_closure_part uses Arch P-G finish_and_fold_pull_g_program, skips psum_replicate on
    single-process / 1x1 mesh, deletes acc.table/kernel while preserving g_tables, and wires
    the mesh_xy atom_state_values seam."""
    from types import SimpleNamespace
    from common import collectives
    from common.fft_helpers import SphereBoxPlan
    from gw import band_tail_electrons as bte
    from gw.band_tail_crystal import everywhere

    mesh = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(61 + int(with_atoms))
    grid = (4, 4, 4)
    n_r = int(np.prod(grid))
    g_raw = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)
    cart = np.eye(3, dtype=np.float64)
    g_cart = jnp.asarray(btm.box_momenta(grid, cart))
    long_waves = 1.5
    n_mu = 4
    n_at, n_s, rank = 2, 4, 2
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    atoms_loc = atoms_sh = None
    if with_atoms:
        idx = np.arange(n_at * n_s, dtype=np.int32).reshape(n_at, n_s) % n_r
        pos = rng.standard_normal((n_at, n_s, 3))
        bas = rng.standard_normal((n_at, n_s, rank))
        cov = btm.cover_table(idx, [n_s] * n_at, n_r)
        atoms_loc = btf.Atoms(jnp.asarray(idx), jnp.asarray(pos), jnp.asarray(bas), jnp.asarray(cov))
        atoms_sh = btf.build_sharded_atoms(
            idx, bas, np.full(n_at, n_s, dtype=np.int32), mesh,
            grid=grid, n_atoms=n_at
        )
    waves_np, paired = btf.make_waves(
        np.zeros(3), g_raw, np.ones(len(g_raw), bool), cart=cart, plan=plan,
        position=(None if not with_atoms else np.asarray(atoms_loc.position)),
    )
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
    waves_rep = jax.tree.map(lambda a: None if a is None else everywhere(a, mesh), waves_np)
    f_raw = rng.standard_normal((n_mu, len(g_raw))) + 1j * rng.standard_normal((n_mu, len(g_raw)))
    f_raw = 0.5 * (f_raw + np.conj(f_raw[:, waves_np.partner]))
    f_dev = jax.device_put(
        btf.real_rows(f_raw)[None], NamedSharding(mesh, P(None, ("x", "y"), None)),
    )
    s_raw = rng.standard_normal((4, n_mu, n_mu))
    s_raw = 0.5 * (s_raw + np.swapaxes(s_raw, -1, -2))
    s_dev = jax.device_put(s_raw, NamedSharding(mesh, P(None, "x", "y")))

    # Independent single-device reference
    y_ref = np.einsum("kmn,ng->kmg", np.conj(s_raw), f_raw)
    tab_u, con_u, ker_u = btf.pulled_tables(btf.pull_block(
        btf.empty_pull(n_r, atoms_loc), jnp.asarray(y_ref), jnp.asarray(f_raw), waves_j, atoms_loc, plan))
    first_box = np.asarray(btf._first_on_box(grid, g_cart))
    c_lp = np.asarray(btf._low_pass(con_u, grid, g_cart, long_waves))
    tab_r_np = np.asarray(tab_u, dtype=np.float64).copy()
    for e_i in range(2):
        tab_r_np[e_i, 0, 1] += c_lp[e_i, 0]
        for col, ci in ((1, 1), (5, 2)):
            cg = np.fft.fftn(c_lp[e_i, ci].reshape(*grid), axes=(-3, -2, -1))
            tab_r_np[e_i, :, col] += np.fft.ifftn(first_box * cg[None], axes=(-3, -2, -1)).real.reshape(
                btm.N_LEFT, n_r)
    if with_atoms:
        a_c = n_r * np.einsum("asr,epas->epar", bas, c_lp[:, :, idx])
        one_c = np.einsum("epar,aq->eparq", a_c, np.sum(bas, axis=1))
        ker_r_np = np.asarray(ker_u, dtype=np.float64) + 0.5 * (one_c + np.swapaxes(one_c, -1, -2))
    else:
        ker_r_np = None

    captured = {}

    class _FakeBlocks:
        def values(self, table, _ham):
            captured["table"] = np.asarray(table)
            return np.full((2, 1, 2), float(np.sum(captured["table"])))

        def from_slots(self, arr):
            return np.asarray(arr).reshape(2, 1, 2)

    levels = SimpleNamespace(energy=np.array([[0.1, 0.5]]))
    atom_states = btm.AtomStates(tuple(range(n_at)), None, None, None, None, n_r)
    crystal = SimpleNamespace(
        grid=grid, long_waves=long_waves, atoms=atoms_sh,
        g_grid=g_grid, g_tables=g_tables,
        hamiltonian=SimpleNamespace(g_cart=g_cart),
        blocks=_FakeBlocks(), levels=levels, atom_states=atom_states,
    )
    tail = SimpleNamespace(crystal=crystal, n_external=2)
    irr_idx = np.array([0], dtype=np.int32)

    def _build_acc():
        acc = btf.empty_pull_for_crystal(mesh, crystal, plan=plan)
        return electron_pull(mesh, plan, 2, paired, acc, f_dev, s_dev, waves_rep, atoms_sh)

    def _forbid(name):
        def _fn(*_a, **_kw):
            raise AssertionError(f"{name} must not be called")
        return _fn

    def _atom_no_mesh(k, _st):
        k_np = np.asarray(k)
        captured["kernel"] = k_np
        return np.full((2, 2), float(np.sum(k_np)))

    with monkeypatch.context() as mp:
        mp.setattr(collectives, "psum_replicate", _forbid("psum_replicate"))
        mp.setattr(btm, "atom_state_values", _atom_no_mesh)
        acc_fused = _build_acc()
        out_default = bte._closure_part(tail, acc_fused, irr_idx, mesh)
        assert acc_fused.table.is_deleted() and not g_tables.g_int.is_deleted()
        np.testing.assert_allclose(captured["table"], tab_r_np, rtol=1e-12, atol=1e-12)
        if with_atoms:
            assert acc_fused.kernel.is_deleted()
            np.testing.assert_allclose(captured["kernel"], ker_r_np, rtol=1e-12, atol=1e-12)
            want_val = float(np.sum(tab_r_np)) + float(np.sum(ker_r_np))
        else:
            want_val = float(np.sum(tab_r_np))
        np.testing.assert_allclose(out_default, want_val, rtol=1e-12, atol=1e-12)

        # Verify Lane 5 mesh_xy seam: when atom_state_values accepts mesh_xy, it receives mesh directly.
        if with_atoms:
            seen_mesh = []

            def _atom_with_mesh(k, _st, *, mesh_xy=None):
                seen_mesh.append(mesh_xy)
                return np.full((2, 2), float(np.sum(np.asarray(k))))

            mp.setattr(btm, "atom_state_values", _atom_with_mesh)
            acc_seam = _build_acc()
            out_seam = bte._closure_part(tail, acc_seam, irr_idx, mesh)
            assert seen_mesh == [mesh]
            np.testing.assert_allclose(out_seam, want_val, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Round-3 Lane 4 tests: window pre-picking, _pre_subtile_faces lifecycle,
# batched host spill/restore, and blocks.release_device_cache() ordering.
# ---------------------------------------------------------------------------


def test_r3_lane4_sigma_window_prepick_single_section_and_no_interleaved_pick(
        cpu_mesh_2x2, monkeypatch):
    """Non-slab SharedPoleSource pre-picks all windows ONCE before jit_run #0:
    zero window_pick / device_put_process_local_cached interleaved after first run_window,
    ONE tau.window_arguments timing entry per batch, exact numerical parity < 1e-12."""
    from common import timing
    from common.collectives import device_put_process_local, gather_to_host
    from common.units import RYD_TO_EV
    from ffi import fft as F
    from gw.mpa import sigma as sigma_mod
    from gw.mpa.sigma_pole_source import SharedPoleSource
    from gw.ppm_accumulators import DeviceOmegaAccumulator
    from gw.ppm_sigma import on_shell_request

    rng, wfns, meta, sym, nk, nb, n_mu = _make_small_sigma_fixture(cpu_mesh_2x2, seed=43)
    sh_4d = NamedSharding(cpu_mesh_2x2, P(None, None, "x", "y"))
    w3 = np.asarray(COMMON_POLES, dtype=np.float64) * 3.0
    raw = rng.standard_normal((3, nk, n_mu, n_mu)) + 1j * rng.standard_normal((3, nk, n_mu, n_mu))
    b3 = 0.05 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    efermi_ry = 0.05
    eta_ry = 0.05
    e_rel_ev = (np.asarray(wfns.enk, dtype=np.float64) - efermi_ry) * RYD_TO_EV
    req = on_shell_request(
        e_eval_rel_ev=e_rel_ev,
        e_dft_rel_ev=e_rel_ev,
        omega_range_ev=np.array([-20.0, 20.0]),
        out_of_grid="clamp",
        irr_idx=np.asarray(sym.irr_idx_k),
        n_parent=int(wfns.green_parent.plan.n_parent),
    )

    with F.xla_reference():
        # Reference with pre-picking disabled (_PREPICK_WINDOW_MAX_BYTES = 0).
        src_ref = SharedPoleSource(
            w3, device_put_process_local(b3, sh_4d), n_mu_logical=n_mu, mesh_xy=cpu_mesh_2x2,
            provenance={"screening_diagrams": "w_rpa"}, already_packed=True,
        )
        with monkeypatch.context() as mp:
            mp.setattr(sigma_mod, "_PREPICK_WINDOW_MAX_BYTES", 0)
            res_ref = sigma_mod.compute_sigma_c_mpa_omega_grid(
                wfns, src_ref, meta, cpu_mesh_2x2,
                request=req, efermi_ry=efermi_ry, regularization_width_ry=eta_ry,
                quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.05,
                pole_batch_size=4, odd_reference=False, room_bytes=2 << 30,
                print_fn=lambda *a, **k: None,
            )
        ref_np = np.asarray(gather_to_host(res_ref.sigma_c_kij.pair))
        src_ref.release()

        # Fast path: track event ordering between window_pick, device_put_cached, and run_window.
        events = []
        orig_pick = DeviceOmegaAccumulator.window_pick
        orig_run = DeviceOmegaAccumulator.run_window
        orig_put_c = sigma_mod.device_put_process_local_cached
        orig_section = timing.section
        win_arg_sections = []

        def _spy_pick(self, table, counter):
            events.append("pick")
            return orig_pick(self, table, counter)

        def _spy_run(self, *args, **kwargs):
            if not kwargs.get("compile_only", False):
                events.append("run")
            return orig_run(self, *args, **kwargs)

        def _spy_put_c(arr, sharding):
            events.append("put_cached")
            return orig_put_c(arr, sharding)

        def _spy_section(name, *args, **kwargs):
            if name == "tau.window_arguments":
                win_arg_sections.append(name)
            return orig_section(name, *args, **kwargs)

        src_fast = SharedPoleSource(
            w3, device_put_process_local(b3, sh_4d), n_mu_logical=n_mu, mesh_xy=cpu_mesh_2x2,
            provenance={"screening_diagrams": "w_rpa"}, already_packed=True,
        )
        with monkeypatch.context() as mp:
            mp.setattr(DeviceOmegaAccumulator, "window_pick", _spy_pick)
            mp.setattr(DeviceOmegaAccumulator, "run_window", _spy_run)
            mp.setattr(sigma_mod, "device_put_process_local_cached", _spy_put_c)
            mp.setattr(timing, "section", _spy_section)
            res_fast = sigma_mod.compute_sigma_c_mpa_omega_grid(
                wfns, src_fast, meta, cpu_mesh_2x2,
                request=req, efermi_ry=efermi_ry, regularization_width_ry=eta_ry,
                quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.05,
                pole_batch_size=4, odd_reference=False, consume_source=True,
                room_bytes=2 << 30, print_fn=lambda *a, **k: None,
            )
        fast_np = np.asarray(gather_to_host(res_fast.sigma_c_kij.pair))
        np.testing.assert_allclose(fast_np, ref_np, rtol=1e-12, atol=1e-12)

        assert "run" in events and "pick" in events
        first_run = events.index("run")
        # Every window_pick and selector/E_A cached put happens strictly BEFORE the first run_window.
        assert "pick" not in events[first_run:], f"interleaved window_pick after run: {events}"
        assert "put_cached" not in events[first_run:], f"interleaved put_cached after run: {events}"
        assert len(win_arg_sections) == 1, f"expected 1 tau.window_arguments section, got {len(win_arg_sections)}"


def test_r3_lane4_pre_subtile_faces_box_freed_and_wfns_never_deleted(cpu_mesh_2x2, monkeypatch):
    """Critic P1-3: compute_sigma_c_mpa_omega_grid drops dead _pre_subtile_faces kwarg,
    passes _pre_subtile_faces in a mutable box cleared before the sweep, deletes unaliased
    padded projection faces right after prepare_green_operands, and NEVER deletes wfns faces."""
    import dataclasses
    import inspect
    from common.collectives import device_put_process_local
    from common.units import RYD_TO_EV
    from ffi import fft as F
    from gw.mpa import sigma as sigma_mod
    from gw.mpa.sigma_pole_source import SharedPoleSource
    from gw.ppm_accumulators import DeviceOmegaAccumulator
    from gw.ppm_sigma import on_shell_request
    from gw.sigma_dispatch import _shares_buffer
    from gw.wavefunction_bundle import BandSlices

    sig = inspect.signature(sigma_mod.compute_sigma_c_mpa_omega_grid)
    assert "_pre_subtile_faces" not in sig.parameters

    # Use nb_sigma=2 < nb_full=4 so pad_to_axis allocates fresh unaliased projection buffers.
    rng, wfns_full, meta, sym, nk, nb, n_mu = _make_small_sigma_fixture(cpu_mesh_2x2, seed=47)
    wfns = dataclasses.replace(wfns_full, slices=BandSlices.from_band_edges(0, 0, 2, 2, nb, b4_logical=nb))
    meta.nb_sigma = 2
    sh_4d = NamedSharding(cpu_mesh_2x2, P(None, None, "x", "y"))
    w3 = np.asarray(COMMON_POLES, dtype=np.float64) * 3.0
    raw = rng.standard_normal((3, nk, n_mu, n_mu)) + 1j * rng.standard_normal((3, nk, n_mu, n_mu))
    b3 = 0.05 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    efermi_ry = 0.05
    e_rel_ev = (np.asarray(wfns.enk[:, :2], dtype=np.float64) - efermi_ry) * RYD_TO_EV
    req = on_shell_request(
        e_eval_rel_ev=e_rel_ev,
        e_dft_rel_ev=e_rel_ev,
        omega_range_ev=np.array([-20.0, 20.0]),
        out_of_grid="clamp",
        irr_idx=np.asarray(sym.irr_idx_k),
        n_parent=int(wfns.green_parent.plan.n_parent),
    )

    seen_pre_boxes = []
    pre_faces_captured = []
    proj_deleted_during_sweep = []
    orig_padded = sigma_mod._padded_sigma_faces
    orig_integrate = sigma_mod._integrate_sigma_batches
    orig_run = DeviceOmegaAccumulator.run_window

    def _spy_padded(*args, **kwargs):
        out = orig_padded(*args, **kwargs)
        assert not _shares_buffer(out[2], wfns.green_parent.psi_nmu, wfns.green_parent.psi_mun)
        assert not _shares_buffer(out[3], wfns.green_parent.psi_nmu, wfns.green_parent.psi_mun)
        pre_faces_captured.append(out)
        return out

    def _spy_integrate(*args, **kwargs):
        box = kwargs.get("_pre_subtile_faces")
        seen_pre_boxes.append(box)
        return orig_integrate(*args, **kwargs)

    def _spy_run(self, *args, **kwargs):
        if not kwargs.get("compile_only", False) and pre_faces_captured:
            # Verify caller box is empty and unaliased padded projections are already deleted
            # during the tau sweep (before run_window finishes).
            assert seen_pre_boxes and isinstance(seen_pre_boxes[-1], list)
            assert len(seen_pre_boxes[-1]) == 0
            pf = pre_faces_captured[-1]
            proj_deleted_during_sweep.append((pf[2].is_deleted(), pf[3].is_deleted()))
        return orig_run(self, *args, **kwargs)

    with F.xla_reference():
        src = SharedPoleSource(
            w3, device_put_process_local(b3, sh_4d), n_mu_logical=n_mu, mesh_xy=cpu_mesh_2x2,
            provenance={"screening_diagrams": "w_rpa"}, already_packed=True,
        )
        with monkeypatch.context() as mp:
            mp.setattr(sigma_mod, "_padded_sigma_faces", _spy_padded)
            mp.setattr(sigma_mod, "_integrate_sigma_batches", _spy_integrate)
            mp.setattr(DeviceOmegaAccumulator, "run_window", _spy_run)
            sigma_mod.compute_sigma_c_mpa_omega_grid(
                wfns, src, meta, cpu_mesh_2x2,
                request=req, efermi_ry=efermi_ry, regularization_width_ry=0.05,
                quadrature_eps=1.0e-7, edge_factor=1.0, omega_grid_step_ry=0.05,
                pole_batch_size=4, odd_reference=False, consume_source=True,
                room_bytes=2 << 30, print_fn=lambda *a, **k: None,
            )

    assert pre_faces_captured, "_padded_sigma_faces should have been called"
    pf = pre_faces_captured[-1]
    assert pf[2].is_deleted() and pf[3].is_deleted()
    assert proj_deleted_during_sweep and all(a and b for a, b in proj_deleted_during_sweep)
    # Caller-owned wfns faces MUST remain live and untouched!
    assert not wfns.green_parent.psi_nmu.is_deleted()
    assert not wfns.green_parent.psi_mun.is_deleted()


def test_r3_lane4_batched_host_spill_and_restore_caps_aliases_and_rollback(
        cpu_mesh_2x2, monkeypatch):
    """Batched spill_tree_to_host and restore_tree_from_host pack <= cap shards into
    few device_get / block_until_ready calls, enforce cap splitting, preserve alias dedup,
    two-phase safety, monkeypatches, and rollback on failure."""
    from common import collectives, host_spill

    mesh = cpu_mesh_2x2
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(304)
    # 6 distinct arrays (each 4*4*4*8 = 512 B total, 128 B/shard -> 4 shards = 512 B) + 1 alias.
    raws = [rng.standard_normal((4, 4, 4)) for _ in range(6)]
    devs = [jax.device_put(r, sh) for r in raws]
    tree = {"a": devs[:3], "b": devs[3:], "alias": devs[0], "meta": "keep"}

    # Simulate GPU path (_is_cpu_array -> False) with cap = 1024 B (fits 8 shards per batch -> 3 batches for 24 shards).
    get_calls = []
    block_calls = []
    orig_get = jax.device_get
    orig_block = jax.block_until_ready

    def _spy_get(x):
        n_leaves = len(jax.tree.leaves(x))
        get_calls.append(n_leaves)
        return orig_get(x)

    def _spy_block(x):
        n_leaves = len(jax.tree.leaves(x))
        block_calls.append(n_leaves)
        return orig_block(x)

    with monkeypatch.context() as mp:
        mp.setattr(host_spill, "_is_cpu_array", lambda _a: False)
        mp.setattr(collectives, "_is_cpu_array", lambda _a: False)
        mp.setattr(host_spill, "_live_pinned_burst_cap", lambda: 1024)
        mp.setattr(jax, "device_get", _spy_get)
        mp.setattr(jax, "block_until_ready", _spy_block)

        spilled = host_spill.spill_tree_to_host(tree)
        assert spilled["alias"] is spilled["a"][0]
        assert spilled["meta"] == "keep"
        assert all(d.is_deleted() for d in devs)
        # 24 shards * 128 B = 3072 B across cap=1024 B -> 3 batched device_get calls (not 24!).
        assert len(get_calls) == 3 and all(n == 8 for n in get_calls), f"unexpected get_calls={get_calls}"

        restored = host_spill.restore_tree_from_host(spilled, consume=True)
        assert restored["alias"] is restored["a"][0]
        assert restored["meta"] == "keep"
        # 3 batched block_until_ready calls (not 24!).
        assert len(block_calls) == 3 and all(n == 8 for n in block_calls), f"unexpected block_calls={block_calls}"
        assert all(len(sp.shards) == 0 for sp in jax.tree.leaves(spilled, is_leaf=host_spill.is_host_spill) if isinstance(sp, host_spill.HostSpill))
        for got, want in zip([*restored["a"], *restored["b"]], raws):
            np.testing.assert_allclose(np.asarray(got), want, rtol=0, atol=0)

    # Verify rollback on mid-batch H2D failure deletes already-placed fresh shards.
    devs2 = [jax.device_put(r, sh) for r in raws[:2]]
    with monkeypatch.context() as mp:
        mp.setattr(host_spill, "_is_cpu_array", lambda _a: False)
        mp.setattr(collectives, "_is_cpu_array", lambda _a: False)
        spilled2 = host_spill.spill_tree_to_host(devs2)
    created = []
    orig_put = jax.device_put

    def _fail_on_third(arr, dev):
        if len(created) == 2:
            raise RuntimeError("injected H2D failure")
        out = orig_put(arr, dev)
        created.append(out)
        return out

    with monkeypatch.context() as mp:
        mp.setattr(jax, "device_put", _fail_on_third)
        with pytest.raises(RuntimeError, match="injected H2D failure"):
            host_spill.restore_tree_from_host(spilled2, consume=True)
    assert len(created) == 2 and all(a.is_deleted() for a in created)

    # Verify monkeypatching collectives.spill_to_host / restore_from_host is honored.
    custom_spills, custom_restores = [], []
    d3 = jax.device_put(raws[0], sh)
    with monkeypatch.context() as mp:
        orig_s = host_spill.spill_to_host
        orig_r = host_spill.restore_from_host
        mp.setattr(collectives, "spill_to_host", lambda a, **kw: (custom_spills.append(1), orig_s(a, **kw))[1])
        mp.setattr(collectives, "restore_from_host", lambda s, **kw: (custom_restores.append(1), orig_r(s, **kw))[1])
        sp3 = host_spill.spill_tree_to_host([d3, d3])
        rs3 = host_spill.restore_tree_from_host(sp3, consume=True)
        assert rs3[0] is rs3[1]
        assert custom_spills == [1] and custom_restores == [1]


def test_r3_lane4_closure_part_releases_blocks_device_cache_before_atoms(cpu_mesh_2x2, monkeypatch):
    """Critic P1-4: _closure_part calls blocks.release_device_cache() in finally right after
    blocks.values(...) and BEFORE atom_state_values runs."""
    from types import SimpleNamespace
    from gw import band_tail_electrons as bte, band_tail_fields as btf, band_tail_moments as btm

    mesh = cpu_mesh_2x2
    grid = (2, 2, 2)
    n_r = int(np.prod(grid))
    order = []

    class _TrackingBlocks:
        def values(self, _table, _ham):
            order.append("values")
            return np.ones((2, 1, 2), dtype=np.float64)

        def release_device_cache(self):
            order.append("release_device_cache")

        def from_slots(self, arr):
            return np.asarray(arr).reshape(2, 1, 2)

    cart = np.eye(3, dtype=np.float64)
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    idx = np.arange(2, dtype=np.int32).reshape(1, 2) % n_r
    bas = np.ones((1, 2, 1), dtype=np.float64)
    atoms_sh = btf.build_sharded_atoms(
        idx, bas, np.array([2], dtype=np.int32), mesh, grid=grid, n_atoms=1
    )
    g_cart = jnp.asarray(btm.box_momenta(grid, cart))
    crystal = SimpleNamespace(
        grid=grid, long_waves=0.0, atoms=atoms_sh,
        g_grid=g_grid, g_tables=g_tables,
        hamiltonian=SimpleNamespace(g_cart=g_cart),
        blocks=_TrackingBlocks(),
        levels=SimpleNamespace(energy=np.array([[0.1, 0.5]])),
        atom_states=btm.AtomStates((0,), None, None, None, None, n_r),
    )
    acc = btf.empty_pull_for_crystal(mesh, crystal)
    tail = SimpleNamespace(crystal=crystal, n_external=2)

    def _spy_atoms(_k, _st, *, mesh_xy=None):
        order.append("atom_state_values")
        return np.zeros((2, 2), dtype=np.float64)

    with monkeypatch.context() as mp:
        mp.setattr(btm, "atom_state_values", _spy_atoms)
        bte._closure_part(tail, acc, np.array([0], dtype=np.int32), mesh)

    assert order == ["values", "release_device_cache", "atom_state_values"]


# ---------------------------------------------------------------------------
# Round-4 Lane F tests: Stage-2 live park_host cum_host seeding, static
# group_width + dtype forwarding, and canonical routing decision recording.
# ---------------------------------------------------------------------------


def test_r4_lane_f_finish_band_tail_seeds_cum_host_with_live_parked_bytes(
        cpu_mesh_2x2, tmp_path, monkeypatch):
    """finish_band_tail seeds cum_host with live parked host bytes (g.held, g.fields,
    live v_screen) so Stage-2 residue/low stores spill to DiskQStore when
    park_host + 3*QM > h_cap instead of over-committing host RAM."""
    import dataclasses
    import distrib_la
    from common import collectives, gpu_utils
    from common.host_spill import spill_tree_to_host
    from common.q_store import allocate_q_store
    from gw import band_tail
    from symmetry_maps import QirrOperator

    mesh = cpu_mesh_2x2
    face = NamedSharding(mesh, P(None, "x", "y"))
    by_mu = NamedSharding(mesh, P(None, ("x", "y"), None))
    n_q, n, n_g = 2, 4, 8
    qm = 16.0 * n_q * n * n / float(mesh.size)  # per-device QM bytes (128 B)

    # Park 5 complex128 held matrices + 1 complex128 field stack in host RAM.
    held_devs = {
        "h_sub": jax.device_put(jnp.zeros((n_q, n, n), dtype=jnp.complex128), face),
        "h_inv": jax.device_put(jnp.zeros((n_q, n, n), dtype=jnp.complex128), face),
        "weak": jax.device_put(jnp.zeros((n_q, n, n), dtype=jnp.complex128), face),
        "change": [
            jax.device_put(jnp.zeros((n_q, n, n), dtype=jnp.complex128), face),
            jax.device_put(jnp.zeros((n_q, n, n), dtype=jnp.complex128), face),
        ],
        "trials": [],
    }
    held_spilled = spill_tree_to_host(held_devs)
    field_spilled = collectives.spill_to_host(
        jax.device_put(jnp.zeros((1, n, n_g), dtype=jnp.complex128), by_mu)
    )
    # Also attach a still-live host-resident v_screen store to confirm it is accounted if unreleased.
    v_store = allocate_q_store((n_q, n, n), np.complex128, face, tier="host", tag="test_v_live")
    v_store.put_device(0, jax.device_put(jnp.zeros((n_q, n, n), dtype=jnp.complex128), face), delete=True)

    # Expected per-local-device parked bytes: 5*QM (held) + 1*n*n_g*16/P (field) + 1*QM (v_store).
    expected_park = 5.0 * qm + (16.0 * n * n_g / float(mesh.size)) + qm
    op = QirrOperator.whole_zone(np.zeros((n_q, n, n), dtype=np.complex128))
    wedge_no_vals = dataclasses.replace(op, values=None)

    grp = band_tail._Group(rows=range(0, n_q), held=held_spilled, fields=[(field_spilled, False)])
    tail = band_tail.BandTail(
        edge_ry=2.0, wedge=wedge_no_vals, groups=[grp], _v_screen_store=v_store,
    )
    assert band_tail._live_tail_parked_host_bytes(tail, mesh) == pytest.approx(expected_park)

    # Set per-device host cap so 3*QM <= h_cap (old cum_host=0.0 would put all 3 residues in host!)
    # while park_host + 1*QM <= h_cap < park_host + 2*QM (1st residue fits host, 2nd & 3rd spill to disk!).
    h_cap_per_dev = expected_park + 1.5 * qm
    assert 3.0 * qm < h_cap_per_dev
    n_loc = len(mesh.local_devices)

    seen_live_host: list[float] = []
    seen_tiers: list[str] = []
    orig_ms = band_tail.matrix_store

    def _spy_matrix_store(*args, **kwargs):
        seen_live_host.append(float(kwargs.get("live_host_bytes", 0.0)))
        st = orig_ms(*args, **kwargs)
        seen_tiers.append(st.tier)
        return st

    with monkeypatch.context() as mp:
        mp.setenv("LORRAX_SCRATCH_DIR", str(tmp_path))
        mp.setattr(distrib_la, "mesh_is_cpu", lambda _m: False)
        mp.setattr(gpu_utils, "host_bytes_per_process", lambda frac=0.9: h_cap_per_dev * float(n_loc))
        mp.setattr(band_tail, "matrix_store", _spy_matrix_store)
        residues, low = [], []
        band_tail._result_stores(
            residues, low, n_q, n, mesh, line=False, device_bytes=0.0,
            host_bytes=band_tail._live_tail_parked_host_bytes(tail, mesh))
        assert (len(residues), low) == (3, [])
        for st in residues:
            st.release()
    tail.release_all()

    # 1st residue: park + QM <= h_cap -> host (cum_host advances to park + QM).
    # 2nd & 3rd residues: (park + QM) + QM > h_cap -> disk (cum_host stays park + QM)!
    assert seen_tiers == ["host", "disk", "disk"]
    assert seen_live_host == pytest.approx([expected_park, expected_park + qm, expected_park + qm])


@pytest.mark.parametrize(
    "kgrid, n_q, expect_dtype, force_dist",
    [
        ((1, 1, 1), 1, np.float64, False),      # single-q Gamma -> float64, width=1 -> distributed-face
        ((2, 2, 1), 4, np.float64, False),      # multi-q all-TRIM -> float64, width=4 -> local-batch
        ((2, 2, 1), 4, np.float64, True),       # forced distributed -> width=1 -> distributed-face
        ((4, 1, 1), 4, np.complex128, False),   # non-TRIM -> complex128, width=4 -> local-batch
    ],
)
def test_r4_lane_f_build_band_tail_static_group_width_dtype_and_routing_decision(
        cpu_mesh_2x2, monkeypatch, kgrid, n_q, expect_dtype, force_dist):
    """build_band_tail calls algebra.group_width with static budget (no available_bytes)
    and real/complex dtype, scales n_q==1 real proposed_park_bytes by 0.5, and records
    its route in distrib_la.routing_decisions()."""
    from types import SimpleNamespace
    import distrib_la
    from gw import band_tail
    from lxkit import memory as lx_mem
    from symmetry_maps import QirrOperator

    mesh = cpu_mesh_2x2
    face = NamedSharding(mesh, P(None, "x", "y"))
    n = 4
    v_arr = jax.device_put(jnp.broadcast_to(jnp.eye(n, dtype=jnp.complex128), (n_q, n, n)), face)
    op = QirrOperator.whole_zone(v_arr)
    cfg = SimpleNamespace(
        screening=SimpleNamespace(w_band_tail=True),
        sigma=SimpleNamespace(band_tail=False),
    )
    meta = SimpleNamespace(
        nspin=1, nspinor_wfnfile=1, kgrid=kgrid,
        mu_basis=SimpleNamespace(n_packed=n, canonical_indices=np.zeros((n, 3), int)),
        tangential_capacity=None,
    )
    sym = SimpleNamespace(trs_allowed=True, q_irr_full_idx=np.arange(n_q, dtype=np.int64))
    wfns = SimpleNamespace(slices=SimpleNamespace(nb_sigma=2))

    q_coords = band_tail._wedge_q(op, meta)

    class _StubPotentials:
        def __init__(self, *_a, **_k):
            self.mesh = mesh
            self.n_q = n_q
            self.g = np.zeros((n_q, 3, 2), dtype=np.int32)
            self.q = q_coords

        def fixed(self, iq: int) -> bool:
            return bool(np.abs(2.0 * self.q[iq] - np.rint(2.0 * self.q[iq])).max() < 1.0e-9)

        def close(self, *_a):
            pass

    seen_gw_calls: list[dict] = []
    orig_gw = band_tail.algebra.group_width

    def _spy_group_width(nq_arg, n_arg, m_arg, available_bytes=None, *, dtype=np.complex128):
        seen_gw_calls.append(dict(available_bytes=available_bytes, dtype=np.dtype(dtype)))
        return orig_gw(nq_arg, n_arg, m_arg, available_bytes=available_bytes, dtype=dtype)

    seen_proposed: list[float] = []

    def _fake_first(rows, tail, _f, _c, _s, _l, _m, _sym, _lap, *, whole, left_out_all, tables_done=None):
        tail.receipt["weakest"] = 0.9
        tail._v_screen_store.put_device(rows.start, v_arr[rows.start:rows.stop], delete=False)
        return band_tail._Group(rows)

    saved_decisions = list(distrib_la.routing_decisions())
    distrib_la.reset_routing_decisions()
    tail = None
    try:
        with monkeypatch.context() as mp:
            if force_dist:
                mp.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
            else:
                mp.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
            mp.setattr(lx_mem, "run", lambda: {"budget": 4 << 30})
            mp.setattr(band_tail, "read_levels", lambda *_a, **_k: SimpleNamespace(
                edge_ry=2.0, first_ry=1.5, n_stored=10, sets=[None], window=None, n_internal=10,
            ))
            seen_crystal_sym = []
            mp.setattr(band_tail, "build_crystal", lambda *_a, **kw: (
                seen_crystal_sym.append(kw.get("sym"))
                or kw["receipt"].update(orbital_remainder_ry=0.1)
                or SimpleNamespace(sets=[None], atoms=None, atom_states=None, grid=(2, 2, 2), release=lambda: None)
            ))
            mp.setattr(band_tail, "_stored_moments", lambda *_a, **_k: SimpleNamespace(release=lambda: None))
            mp.setattr(band_tail, "Potentials", _StubPotentials)
            mp.setattr(band_tail.algebra, "group_width", _spy_group_width)
            mp.setattr(
                band_tail, "_should_park_to_disk",
                lambda b, _m: seen_proposed.append(float(b)) or False,
            )
            mp.setattr(band_tail, "_first_stage", _fake_first)

            tail = band_tail.build_band_tail(
                wfns, None, meta, cfg, sym=sym, V_q=op, zeta_source="zeta.h5", mesh_xy=mesh,
            )
            decisions = [
                d for d in distrib_la.routing_decisions()
                if d.stage == "band_tail" and d.op == "band_tail"
            ]
        assert seen_crystal_sym == [sym]
        assert len(seen_gw_calls) == 1
        assert seen_gw_calls[0]["available_bytes"] is None
        assert seen_gw_calls[0]["dtype"] == np.dtype(expect_dtype)

        # Real TRIM grids (single-q AND multi-q) halve proposed_park_bytes (8 B/elem), and
        # the 3 Hermitian matrices (weak, change[0..1]) pack via _hermitian_pack_shape.
        expected_elem = 8.0 if np.dtype(expect_dtype) == np.dtype(np.float64) else 16.0
        p_h, p_w = band_tail._hermitian_pack_shape(n, mesh)
        expected_held = expected_elem * n_q * (2.0 * n * n + 3.0 * p_h * p_w) / float(mesh.size)
        # v_store fits on device (< 6% of 4 GiB), so v_store_planned_host == 0.
        assert seen_proposed == [pytest.approx(expected_held)]

        assert len(decisions) == 1
        dec = decisions[0]
        expected_route = "distributed-face" if (n_q == 1 or force_dist) else "local-batch"
        assert dec.route == expected_route
        assert dec.room_bytes == int(0.8 * (4 << 30))
        assert str(np.dtype(expect_dtype)) in dec.shape
        assert dec.shape.startswith(f"({n_q}, {n}, {n})")
    finally:
        if tail is not None:
            tail.release_all()
        v_arr.delete()
        distrib_la.reset_routing_decisions()
        for prev in saved_decisions:
            distrib_la.record_routing_decision(
                stage=prev.stage, op=prev.op, shape=prev.shape,
                workspace_bytes=prev.workspace_bytes, room_bytes=prev.room_bytes,
                route=prev.route, reason=prev.reason, platform=prev.platform,
            )


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("b_tile", [2, 3, 4, 5, 7, 8])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_b2_hermitian_mirror_half_pack_unpack_bit_exact(request, mesh_name, b_tile, dtype):
    """Mirror-half Hermitian pack -> unpack round-trip is BIT-EXACT (0.0) on 1x1 and 2x2
    square meshes for even & odd local tile sizes B >= 2 and both float64 & complex128."""
    from gw import band_tail

    mesh = request.getfixturevalue(mesh_name)
    px = int(mesh.shape["x"])
    n = px * b_tile
    nq = 3
    rng = np.random.default_rng(700 + b_tile * 10 + (1 if dtype is np.complex128 else 0))
    raw = rng.standard_normal((nq, n, n))
    if dtype is np.complex128:
        raw = raw + 1j * rng.standard_normal((nq, n, n))
    herm = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    if dtype is np.complex128:
        # Ensure exact real diagonal (standard Hermitian matrix).
        idx = np.arange(n)
        herm[:, idx, idx] = herm[:, idx, idx].real

    face = NamedSharding(mesh, P(None, "x", "y"))
    a_dev = jax.device_put(jnp.asarray(herm), face)
    pack_shape = band_tail._hermitian_pack_shape(n, mesh)
    assert pack_shape is not None
    packed = band_tail._pack_hermitian_face_program(mesh)(a_dev)
    assert packed.shape == (nq, pack_shape[0], pack_shape[1])
    assert packed.dtype == a_dev.dtype
    # Every rank holds exactly B * (B + 1) // 2 elements per q (exact minimum uniform tile).
    shard_shape = packed.sharding.shard_shape(packed.shape)
    assert shard_shape[1] * shard_shape[2] == b_tile * (b_tile + 1) // 2
    assert packed.nbytes < a_dev.nbytes

    unpacked = band_tail._unpack_hermitian_face_program(mesh)(packed)
    assert unpacked.shape == a_dev.shape and unpacked.dtype == a_dev.dtype
    np.testing.assert_array_equal(np.asarray(unpacked), herm)

    # Tiny B < 2 returns None (graceful unpacked fallback).
    assert band_tail._hermitian_pack_shape(px, mesh) is None


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("park_to_disk", [False, True])
def test_b2_stage1_stage2_levers_1_to_4_parity_and_zeta_restream(
        cpu_mesh_2x2, tmp_path, monkeypatch, real, whole, park_to_disk):
    """End-to-end _first_stage -> finish_band_tail parity (< 1e-10) verifying all 4 Stage-1->2
    parking levers (4 Hermitian window vs 8 trials, defer_frame V_q recompute, mirror-half
    Hermitian packing, file-backed zeta_q.h5 re-streaming + multi-q float64 disk parking)
    and cross-lane B1 hooks (atom_positions_for_waves, empty_pull_for_crystal)."""
    from types import SimpleNamespace
    import dataclasses
    from common.q_store import allocate_q_store, wrap_q_store
    from gw import band_tail
    from symmetry_maps import QirrOperator

    mesh = cpu_mesh_2x2
    face = NamedSharding(mesh, P(None, "x", "y"))
    by_mu = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(910 + int(real) * 4 + int(whole) * 2 + int(park_to_disk))

    n_q, n, m_poles, n_g = (2 if whole else 1), 12, 8, 6
    operands, vectors, poles2 = _stage_operands(rng, n_q, n, m_poles, real)
    h_ref = operands[-1]
    v_np = np.einsum("bij,bkj->bik", h_ref, h_ref.conj())
    v_dev = jax.device_put(jnp.asarray(v_np, dtype=np.complex128), face)
    op = QirrOperator.whole_zone(v_dev)
    wedge = dataclasses.replace(op, values=None)

    # Closure & stored moments per q from _stage_operands (2 sets x 4 moments = 8 each).
    closure_ref = [np.asarray(operands[k]) for k in range(8)]
    stored_ref = [np.asarray(operands[8 + k]) for k in range(8)]

    def _make_stored():
        st = allocate_q_store((8 * n_q, n, n), np.complex128, face, tier="device")
        for k in range(8):
            st.put_device(k * n_q, jax.device_put(jnp.asarray(stored_ref[k], dtype=np.complex128), face), delete=True)
        return st

    # Deterministic synthetic per-q fields and pull accumulator spy.
    f_raw = [
        (rng.standard_normal((1, n, n_g)) if real
         else rng.standard_normal((1, n, n_g)) + 1j * rng.standard_normal((1, n, n_g)))
        for _ in range(n_q)
    ]

    class _FakePotentials:
        def __init__(self):
            self.mesh = mesh
            self.n_q = n_q
            self.g = np.zeros((n_q, 3, n_g), dtype=np.int32)
            self._read = lambda iq: None
            self.make_calls = []
            self.pulled = []

        def fixed(self, _iq: int) -> bool:
            return real

        def make(self, iq: int, h_inv_1q, *, real: bool, sync_odd: bool = True):
            self.make_calls.append((int(iq), bool(real)))
            # Bind f deterministically to h_inv_1q so Stage-2 recomputed h_inv parity is tested!
            h_scale = float(np.real(np.sum(np.asarray(h_inv_1q)))) * 1.0e-3
            arr = jax.device_put(jnp.asarray(f_raw[iq] + h_scale), by_mu)
            odd = jnp.asarray(0.0, dtype=jnp.float64) if not sync_odd else 0.0
            return arr, SimpleNamespace(partner=jnp.arange(n_g, dtype=jnp.int32)), bool(real), odd

        def closure(self, f, _waves, _paired: bool):
            # Return exact closure_ref for the current iq inferred from make_calls.
            iq = self.make_calls[-1][0]
            # closure_ref[k][iq] is M_k; algebra.by_moment expects M_k^dagger from fields.closure.
            mats = np.stack([np.conj(closure_ref[k][iq].T) for k in range(8)], axis=0)
            return jax.device_put(jnp.asarray(mats, dtype=(np.float64 if real else np.complex128)), face)

        def empty_pull(self):
            return jax.device_put(jnp.zeros((1,), dtype=jnp.float64), rep)

        def pull(self, acc, iq: int, f, s, paired: bool, *, waves=None):
            self.pulled.append((int(iq), np.asarray(f).copy(), np.asarray(s).copy(), bool(paired)))
            return acc

        def close(self, *_a):
            pass

    def _run_pipeline(*, defer_frame: bool, zeta_path: str | None, use_disk: bool):
        pot = _FakePotentials()
        v_store = allocate_q_store((n_q, n, n), np.complex128, face, tier="device")
        crystal = SimpleNamespace(
            grid=(2, 2, 2), atoms=None,
            to_device=lambda _m: None,
            release=lambda: None,
        )
        tail = band_tail.BandTail(
            edge_ry=EDGE, wedge=wedge, n_external=2,
            crystal=crystal, potentials=pot,
            _v_screen_store=v_store,
            _park_to_disk=use_disk,
            _defer_frame=defer_frame,
            _herm_pack_shape=band_tail._hermitian_pack_shape(n, mesh),
            _zeta_path=zeta_path,
            _g_s=G_S,
        )
        levels = SimpleNamespace(edge_ry=EDGE, first_ry=0.8 * EDGE, sets=[None, None])
        meta = SimpleNamespace(
            nspinor_wfnfile=1, mu_basis=SimpleNamespace(n_packed=n), tangential_capacity=None,
        )
        coulomb = wrap_q_store(v_dev, mesh_xy=mesh)
        stored = _make_stored()
        left_out_all: list[int] = []
        grp = band_tail._first_stage(
            range(n_q), tail, pot, coulomb, stored, levels, meta, sym=None,
            lap=band_tail.Laps(tail.receipt["seconds"]), whole=whole, left_out_all=left_out_all,
        )
        stored.release()
        tail.groups.append(grp)
        for st in (
            tail._held_store, tail._held_real_store,
            tail._frame_store, tail._frame_real_store,
            tail._fields_store, tail._fields_real_store,
        ):
            if st is not None:
                st.flush(agree=True)
        tail.receipt["q_per_group"] = n_q if whole else 1
        assert "trial_range" in tail.receipt
        assert 0.0 < tail.receipt["trial_range"][0] <= tail.receipt["trial_range"][1] < 1.0
        if zeta_path is not None:
            # File-backed zeta_q.h5 parks ZERO fields in Stage 1.
            assert tail._fields_store is None and tail._fields_real_store is None
            assert all(isinstance(f_ref, int) for f_ref, _ in grp.fields)
        if use_disk and real and zeta_path is None:
            # Multi-q & single-q real TRIM fields park natively as float64 (zero complex128 upcast).
            assert tail._fields_real_store is not None and tail._fields_store is None
        if use_disk and real:
            assert tail._held_real_store is not None and tail._held_store is None
        if defer_frame:
            assert tail._frame_store is None and tail._frame_real_store is None
            assert "h_sub" not in grp.held and "h_inv" not in grp.held

        # Stage 2: run finish_band_tail with synthetic tangential W vectors.
        b_dev = jax.device_put(jnp.asarray(vectors, dtype=np.complex128), face)
        p2_dev = jax.device_put(jnp.asarray(poles2, dtype=np.float64), rep)
        closed_readers: list[bool] = []
        captured_low = []

        class _FakeIO:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def _fake_el(_t, _acc, low, *_a, **_k):
            for st in low:
                captured_low.append(np.asarray(st.materialize_device(consume=True)))
                st.release()
            return SimpleNamespace(tag="ok")

        with monkeypatch.context() as mp:
            mp.setenv("LORRAX_SCRATCH_DIR", str(tmp_path))
            mp.setattr("file_io.tangential_store.validate_tangential_model", lambda *_a, **_k: {})
            mp.setattr("file_io.tangential_store.open_tangential_model", lambda *_a, **_k: _FakeIO())
            mp.setattr("file_io.tangential_store.read_tangential_matrix",
                       lambda _io, span, **_k: (b_dev[span[0]:span[1]], p2_dev[span[0]:span[1]], None))
            mp.setattr("gw.band_tail_electrons.internal_electron_sigma", _fake_el)
            mp.setattr(
                band_tail, "_zeta_reader",
                lambda *_a, **_k: (lambda _iq: None, None, None, lambda *_e: closed_readers.append(True)),
            )
            band_tail.finish_band_tail(
                tail, {"path": "m.h5", "identity": {}}, wfns=None, meta=meta, config=None,
                sym=None, mesh_xy=mesh, V_q=(op if defer_frame else None),
            )
        if zeta_path is not None:
            assert closed_readers == [True]
            assert len(pot.make_calls) == 2 * n_q
        else:
            assert len(pot.make_calls) == n_q
        residues_np = [np.asarray(st.materialize_device(consume=True)) for st in tail.residues]
        tail.release_all()
        return residues_np, captured_low, pot.pulled

    zeta_file = tmp_path / "zeta_q.h5"
    zeta_file.write_bytes(b"stub")
    with monkeypatch.context() as mp:
        mp.setenv("LORRAX_SCRATCH_DIR", str(tmp_path))
        ref_res, ref_low, ref_pulled = _run_pipeline(defer_frame=False, zeta_path=None, use_disk=False)
        opt_res, opt_low, opt_pulled = _run_pipeline(
            defer_frame=True, zeta_path=str(zeta_file), use_disk=park_to_disk,
        )

    for r_got, r_ref in zip(opt_res, ref_res):
        np.testing.assert_allclose(r_got, r_ref, rtol=1e-10, atol=1e-10 * max(1.0, float(np.abs(r_ref).max())))
    for l_got, l_ref in zip(opt_low, ref_low):
        np.testing.assert_allclose(l_got, l_ref, rtol=1e-10, atol=1e-10 * max(1.0, float(np.abs(l_ref).max())))
    assert len(opt_pulled) == len(ref_pulled) == n_q
    for (iq_g, f_g, s_g, p_g), (iq_r, f_r, s_r, p_r) in zip(opt_pulled, ref_pulled):
        assert iq_g == iq_r and p_g == p_r
        np.testing.assert_allclose(f_g, f_r, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(s_g, s_r, rtol=1e-10, atol=1e-10 * max(1.0, float(np.abs(s_r).max())))

    # Negative control: defer_frame=True without V_q refuses cleanly with GATE band_tail_order.
    bad_tail = band_tail.BandTail(
        edge_ry=EDGE, wedge=wedge, groups=[band_tail._Group(range(1))], _defer_frame=True,
    )
    with pytest.raises(ValueError, match="GATE band_tail_order:"):
        band_tail.finish_band_tail(
            bad_tail, {"path": "m.h5", "identity": {}}, wfns=None,
            meta=SimpleNamespace(mu_basis=SimpleNamespace(n_packed=n), tangential_capacity=None),
            config=None, sym=None, mesh_xy=mesh, V_q=None,
        )


def test_b2_cross_lane_b1_seams_atom_positions_and_empty_pull(cpu_mesh_1x1, monkeypatch):
    """Potentials uses crystal.atom_positions_for_waves() and btf.empty_pull_for_crystal() when present."""
    from types import SimpleNamespace
    from gw import band_tail

    mesh = cpu_mesh_1x1
    called = []
    pos_arr = np.zeros((2, 3, 3), dtype=np.float64)
    crystal = SimpleNamespace(
        sets=[None], atoms=SimpleNamespace(basis=np.zeros((2, 3, 1))),
        grid=(4, 4, 4),
        atom_positions_for_waves=lambda: (called.append("atom_positions_for_waves") or pos_arr),
    )
    class _FakeLoader:
        gvec_components = np.zeros((1, 3, 2), dtype=np.int32)
        ngk_per_q = np.array([2], dtype=np.int32)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    fake_loader = _FakeLoader()
    monkeypatch.setattr("gw.hl_ppm._open_hl_zeta_reader", lambda *_a, **_k: (fake_loader, False))
    monkeypatch.setattr("gw.gw_init_vcoul._vcoul_bvec_and_cutoff", lambda *_a, **_k: (np.eye(3), 1.0))
    monkeypatch.setattr("gw.compute_vcoul.compute_v_q_per_G", lambda *_a, **_k: np.ones((1, 2)))
    monkeypatch.setattr("gw.v_q_g_flat.v_head_fn_in_V", lambda *_a, **_k: None)
    monkeypatch.setattr(
        btf, "empty_pull_for_crystal",
        lambda m, c, *, plan=None: (called.append(("empty_pull_for_crystal", m, c, plan)) or "sharded_acc"),
        raising=False,
    )
    op = SimpleNamespace(
        values=np.zeros((1, 2, 2)), is_whole_zone=lambda: True, full_rows=np.array([0], dtype=np.int64),
    )
    meta = SimpleNamespace(
        kgrid=(1, 1, 1), cell_volume=10.0, sys_dim=3, fft_grid=(4, 4, 4),
        mu_basis=SimpleNamespace(n_packed=2, n_canonical=2),
    )
    cfg = SimpleNamespace(head=SimpleNamespace(mc_average_vcoul_body=False))
    pot = band_tail.Potentials(crystal, op, None, meta, cfg, zeta_source="z.h5", mesh_xy=mesh)
    try:
        assert pot._position is pos_arr
        assert pot.empty_pull() == "sharded_acc"
        assert called[0] == "atom_positions_for_waves"
        assert called[1][0] == "empty_pull_for_crystal"
        assert called[1][1] is mesh and called[1][2] is crystal and called[1][3] is pot.plan
    finally:
        pot.close()


@pytest.mark.parametrize("imaginary,kept", [(0.0, np.float64), (1.0e-15, np.float64), (1.0e-9, np.complex128)])
def test_real_moments_of_the_stored_bands_are_kept_in_float64(cpu_mesh_2x2, monkeypatch, imaginary, kept):
    """All q at once and nothing but rounding in the imaginary parts: half the bytes; else complex as they are."""
    from types import SimpleNamespace
    from gw import _bank_moments, band_tail, response_bank
    n = 8
    face = NamedSharding(cpu_mesh_2x2, P(None, None, "x", "y"))
    x = np.random.default_rng(4).standard_normal((8, 1, n, n))
    x = x + 1j * imaginary * x[::-1]
    monkeypatch.setattr(_bank_moments, "stored_band_moments", lambda *a, **k: jax.device_put(jnp.asarray(x), face))
    monkeypatch.setattr(response_bank, "_bank_execution", lambda *a, **k: None)
    levels = SimpleNamespace(window=object(), n_internal=3, n_stored=3, band_energy=None)
    meta = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=n))
    for room in (1.0e9, 0.0):                                       # on the device, in host memory
        store = band_tail._stored_moments(None, meta, None, levels, [0], cpu_mesh_2x2, available_device_bytes=room)
        assert np.dtype(store.dtype) == kept
        for row in range(8):
            got = np.asarray(store.get_device(row, row + 1))
            np.testing.assert_allclose(got, x[row], rtol=0, atol=1.0e-14 if kept is np.float64 else 0.0)
        store.release()


def test_potentials_make_keeps_paired_real_rows_float64_with_complex_group_h_inv(cpu_mesh_2x2):
    """ddf963c1c (280 meV Si 4x4x4 fix): real-paired rows stay float64 even when group h_inv is complex128."""
    from common.fft_helpers import SphereBoxPlan
    from gw import band_tail

    mesh = cpu_mesh_2x2
    n_mu, grid = 4, (4, 4, 4)
    g_vecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int32)
    n_g = g_vecs.shape[0]
    live = np.ones((1, n_g), dtype=bool)
    rng = np.random.default_rng(17)
    # Construct even zeta(G) = conj(zeta(-G)) so odd part is zero.
    partner = np.array([0, 2, 1, 4, 3], dtype=np.int32)
    z_raw = rng.standard_normal((1, n_mu, n_g)) + 1j * rng.standard_normal((1, n_mu, n_g))
    z_even = 0.5 * (z_raw + np.conj(z_raw[:, :, partner]))
    by_mu = NamedSharding(mesh, band_tail._BY_MU)
    face = NamedSharding(mesh, band_tail._FACE)

    pot = object.__new__(band_tail.Potentials)
    pot.mesh = mesh
    pot.n_q = 1
    pot.q = np.zeros((1, 3), dtype=np.float64)
    pot.g = g_vecs.T[None]
    pot.live = live
    pot.v = np.array([[1.0, 2.0, 2.0, 1.5, 1.5]], dtype=np.float64)
    pot._cart = np.eye(3, dtype=np.float64)
    pot._position = None
    pot._skip_zero_phase = True
    pot.plan = SphereBoxPlan.from_gvecs(pot.g[:, 0], pot.g[:, 1], pot.g[:, 2], grid, mask=live)
    pot._read = lambda _iq: jax.device_put(jnp.asarray(z_even), by_mu)

    h_real_np = rng.standard_normal((1, n_mu, n_mu))
    h_real = jax.device_put(jnp.asarray(h_real_np, dtype=jnp.float64), face)
    # Mixed real/complex group produces complex128 h_inv with rounding-level imaginary part at TRIM q.
    h_cplx = jax.device_put(jnp.asarray(h_real_np + 1j * 1.0e-15 * h_real_np.T, dtype=jnp.complex128), face)

    f_ref, _, paired_ref, _ = pot.make(0, h_real, real=True)
    f_mix, _, paired_mix, _ = pot.make(0, h_cplx, real=True)
    assert paired_ref is True and paired_mix is True
    assert f_ref.dtype == jnp.float64
    assert f_mix.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(f_mix), np.asarray(f_ref), atol=1e-14, rtol=1e-14)
    assert not h_cplx.is_deleted() and not h_real.is_deleted()
    f_ref.delete()
    f_mix.delete()
    h_real.delete()
    h_cplx.delete()


def test_first_stage_prebuilt_reads_qstore_fields_without_slice_q_span(cpu_mesh_2x2, monkeypatch):
    """C2 P0-1: _first_stage_prebuilt reads DeviceQStore-backed prebuilt.fields via get_device, not slice_q_span."""
    from types import SimpleNamespace
    from common.q_store import DeviceQStore
    from gw import band_tail

    mesh = cpu_mesh_2x2
    n_q, n_mu, n_g = 2, 4, 4
    face = NamedSharding(mesh, band_tail._FACE)
    by_mu = NamedSharding(mesh, band_tail._BY_MU)
    h_sub_store = DeviceQStore(jax.device_put(jnp.broadcast_to(jnp.eye(n_mu)[None], (n_q, n_mu, n_mu)), face), mesh_xy=mesh)
    h_inv_store = DeviceQStore(jax.device_put(jnp.broadcast_to(jnp.eye(n_mu)[None], (n_q, n_mu, n_mu)), face), mesh_xy=mesh)
    c_store = DeviceQStore(jax.device_put(jnp.zeros((8 * n_q, n_mu, n_mu)), face), mesh_xy=mesh)
    s_store = DeviceQStore(jax.device_put(jnp.zeros((8 * n_q, n_mu, n_mu)), face), mesh_xy=mesh)
    f_raw = jax.device_put(jnp.ones((n_q, n_mu, n_g), dtype=jnp.float64), by_mu)
    f_store = DeviceQStore(f_raw, mesh_xy=mesh)
    v_store = DeviceQStore(jax.device_put(jnp.broadcast_to(jnp.eye(n_mu)[None], (n_q, n_mu, n_mu)), face), mesh_xy=mesh)

    prebuilt = band_tail.BandTailHandoff(
        frame_h_sub=h_sub_store, frame_h_inv=h_inv_store, fields=f_store,
        stored=s_store, closure=c_store,
        real=np.array([True, True]), fixed_q=np.array([True, True]), frame_real=np.array([True, True]),
        n_q=n_q, n_g=n_g,
    )
    tail = band_tail.BandTail(edge_ry=2.0, wedge=None, n_external=2, _defer_frame=False, _zeta_path=None)
    levels = SimpleNamespace(sets=[None, None], first_ry=1.0)
    meta = SimpleNamespace(nspinor_wfnfile=1)

    called_finish = []

    def _fake_finish(rows, group, *_a, **_kw):
        called_finish.append(len(group.fields))
        return group

    monkeypatch.setattr(band_tail, "_finish_first_stage_group", _fake_finish)
    grp = band_tail._first_stage_prebuilt(
        range(0, n_q), tail, prebuilt, None, v_store, None, levels, meta, None, lambda *_a, **_k: None,
        mesh=mesh, n_q=n_q, whole=False, left_out_all=[], use_prebuilt_set1=True,
    )
    assert called_finish == [n_q]
    assert len(grp.fields) == n_q
    assert not f_raw.is_deleted()
    for st in (h_sub_store, h_inv_store, c_store, s_store, f_store, v_store):
        st.release()
    tail.release_all()


def test_the_local_functions_leave_and_the_rest_of_the_states_stays():
    """Nobody holds them afterwards; drops ``envelope`` too if present; a crystal without states passes."""
    import dataclasses
    import gc
    import weakref
    from types import SimpleNamespace
    from gw import band_tail
    from gw import band_tail_moments as btm
    crystal = SimpleNamespace(atom_states=btm.AtomStates((0,), "g", "fold", "c", np.zeros(1), 1, local=np.ones((1, 2, 3))))
    local = weakref.ref(crystal.atom_states.local)
    band_tail._drop_local_functions(crystal)
    gc.collect()
    assert local() is None and crystal.atom_states.local is None and crystal.atom_states.g == "g"

    @dataclasses.dataclass
    class _WithEnvelope:
        g: str
        local: object
        envelope: object

    c_env = SimpleNamespace(atom_states=_WithEnvelope("g", np.ones(3), np.ones(3)))
    env_ref = weakref.ref(c_env.atom_states.envelope)
    band_tail._drop_local_functions(c_env)
    gc.collect()
    assert c_env.atom_states.local is None and c_env.atom_states.envelope is None and env_ref() is None
    band_tail._drop_local_functions(SimpleNamespace())
    band_tail._drop_local_functions(SimpleNamespace(atom_states=None))


def test_sequence_picks_merge_and_spread_result_stores(cpu_mesh_2x2, caplog):
    """``_merge_sequence_picks`` records counts & warns only on picks > 0 or -1; ``_result_stores`` threads ``spread_stores``."""
    import logging
    from gw import band_tail

    receipt = {}
    with caplog.at_level(logging.WARNING, logger="gw.band_tail"):
        band_tail._merge_sequence_picks(receipt, {"regular": np.array([0, 0])}, range(0, 2))
    assert receipt["sequence_picks"] == {"regular": {"0": 2}}
    assert not caplog.records
    with caplog.at_level(logging.WARNING, logger="gw.band_tail"):
        band_tail._merge_sequence_picks(receipt, {"regular": np.array([0, 2]), "clip": np.array([-1, 0])}, range(2, 4))
    assert receipt["sequence_picks"]["regular"] == {"0": 3, "2": 1}
    assert receipt["sequence_picks"]["clip"] == {"-1": 1, "0": 1}
    assert len(caplog.records) == 1

    res, low, sp = [], [], []
    band_tail._result_stores(res, low, n_q=2, n=8, mesh_xy=cpu_mesh_2x2, line=True,
                             host_bytes=0.0, device_bytes=1e12, n_poles=3, n_low=4,
                             spread_stores=sp, n_spread=5)
    try:
        assert len(res) == 3 and len(low) == 4 and len(sp) == 5
    finally:
        for st in (*res, *low, *sp):
            st.release()
