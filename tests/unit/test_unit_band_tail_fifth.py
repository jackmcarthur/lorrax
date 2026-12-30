"""``gw.band_tail_fifth`` against brute force on the toy crystal of ``test_unit_band_tail_moments``."""
import copy
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gw import band_tail_fields as btf                           # noqa: E402
from gw import band_tail_fifth as fifth                          # noqa: E402
from gw import band_tail_moments as btm                          # noqa: E402
from gw.band_tail_crystal import _Share                          # noqa: E402
from tests.unit import test_unit_band_tail_moments as toys       # noqa: E402

GRID, N3 = toys.GRID, int(np.prod(toys.GRID))


def _mesh():
    return jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _brute(toy, fields, q, *, eigenstates):
    """``<(H - eps) c| (H - eps) c>`` with ``c = [H, F] psi`` or ``(H - eps) F psi``, state by state."""
    out = np.zeros((len(toy.f), len(fields), len(fields)), complex)
    for k, g, c, _, eps in toy.states:
        u = toy.periodic(g, c)
        for i in range(len(eps)):
            left = toy.apply(u[i], k, eps[i]) if eigenstates else 0.0 * u[i]
            x = [toy.apply(f * u[i], k + q, eps[i]) - f * left for f in fields]
            x = np.stack([toy.apply(y, k + q, eps[i]) for y in x])
            out[i] += np.einsum("msxyz,nsxyz->mn", x.conj(), x) / N3
    return out / len(toy.states)


def _fifth(toy, sets, *, with_atoms=True, long_waves=toys.LONG_WAVES):
    """The object of the band tail for orbital sets ``(set, k, n)``, and the orbital functions."""
    ham, points = toys._hamiltonian(toy)
    weights, mesh = np.asarray(sets, float) / len(toy.states), _mesh()
    theta, functions, u = np.zeros((len(weights), fifth.N_TABLE, N3)), [], []
    for k, g in enumerate(toys._functions(toy, ham)):
        h = np.asarray(fifth.second_functions(g))
        functions.append((np.asarray(g), h))
        for s, w in enumerate(weights[:, k]):
            for t, (a, b) in enumerate(zip(fifth._ROW, fifth._COL)):
                theta[s, t] += np.einsum("i,isr,isr->r", w, h[a].conj(), h[b]).real
        u.append(np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index]))
    parts = None
    if with_atoms:
        u = np.moveaxis(np.concatenate(u, axis=1), 3, 0)
        for a, (idx, _) in enumerate(points):
            u[a, ..., len(idx):] = 0.0
        counts = [len(idx) for idx, _ in points]
        t = jnp.sum(toys.G_CART.reshape(3, -1) ** 2, axis=0).reshape(GRID)
        b, c = fifth.nonlocal_powers(
            jnp.asarray(np.stack([toys._beta_g(np.zeros(3), a).reshape(4, -1) for a in range(2)])),
            np.arange(N3), np.stack(toy.e), jnp.asarray(toy.v - toys.E_REF), t=t,
            indices=np.asarray(ham.projectors.index), counts=counts)
        own = btm.OwnAtoms((0, 1), np.asarray(ham.projectors.index), np.asarray(ham.projectors.position), b, c)
        n = len(toy.f)
        orbitals = (np.array(toy.kpts), np.repeat(np.arange(len(toy.kpts)), n),
                    np.concatenate([st[4] for st in toy.states]), u)
        parts = fifth.atom_parts(
            orbitals, own, b, c, weights=weights.reshape(len(weights), -1), e_ref=toys.E_REF, unit=1.0, n_r=N3,
            share=_Share(2, range(2)), index_host=np.asarray(ham.projectors.index), counts=counts, mesh=mesh)
        assert parts.error < 1e-6
    crystal = SimpleNamespace(grid=GRID, hamiltonian=ham, long_waves=long_waves)
    return fifth.FifthMoment(jnp.asarray(theta), parts, crystal, mesh), functions


def _on_waves(g, coef, q, parts, position):
    coef, waves, paired, plan = toys._padded(
        g, coef, q, None if parts is None else SimpleNamespace(position=position))
    return coef, waves, paired, SimpleNamespace(plan=plan, _block_units=lambda paired, units: 2)


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("q", [(0.31, -0.12, 0.22), (0.0, 0.0, 0.0)])
def test_fifth_moment_matches_brute_force(ns, q):
    toy, q = toys._toy(ns), np.asarray(q)
    g, coef, fields = toys._fields(np.random.default_rng(7), q)
    ref = np.einsum("i,imn->mn", toy.f, _brute(toy, fields, q, eigenstates=False))
    f = np.broadcast_to(toy.f, (2, len(toy.f)))
    sets, error = np.stack([f, np.ones_like(f)]), []
    for with_atoms in (True, False):
        tail, _ = _fifth(toy, sets, with_atoms=with_atoms)
        c, waves, _, on = _on_waves(g, coef, q, tail.atoms, tail.crystal.hamiltonian.projectors.position)
        got = np.asarray(tail.moment(on, c[None], waves, False))[0]
        error.append(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    assert error[0] < 1e-3 and error[1] > 50 * error[0], error


@pytest.mark.parametrize("ns", [1, 2])
def test_single_states_from_the_transposed_fifth_moment(ns):
    """``Tr[S_4 M_4]`` and its slope ``4 Tr[S_4 M_3]`` for every orbital by itself."""
    toy, q = toys._toy(ns).in_sphere(3.0), np.array([0.31, -0.12, 0.22])
    rng = np.random.default_rng(11)
    g, coef, fields = toys._fields(rng, q)
    m, n = len(fields), len(toy.f)
    s = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    s = s + s.conj().T
    four = _brute(toy, fields, q, eigenstates=True)
    ref = np.zeros((2, n))
    for i in range(n):
        alone = copy.copy(toy)
        alone.states = [(*st[:3], (np.arange(n) == i) * 1.0, st[4]) for st in toy.states]
        ref[0, i] = np.einsum("vm,mv->", s, four[i]).real
        ref[1, i] = 4.0 * np.einsum("vm,mv->", s, alone.brute(fields, q, eigenstates=True)[3]).real
    f = np.broadcast_to(toy.f, (2, n))
    tail, functions = _fifth(toy, np.stack([f, np.ones_like(f)]))
    c, waves, _, on = _on_waves(g, coef, q, tail.atoms, tail.crystal.hamiltonian.projectors.position)
    tail.drop_tables()                                   # the bases wait in host memory ...
    assert tail.theta is None and tail.atoms.kernel is None
    tail.pull(on, c[None], jnp.asarray(s)[None], waves, False)
    a = tail.atoms                                       # ... and are back
    value, slope, at = fifth._finish_program(tail.mesh, GRID, True)(
        *tail.acc, toys.G_CART, np.float64(toys.LONG_WAVES), (a.index, a.basis))
    value, slope = np.asarray(value), np.asarray(slope)
    got = np.zeros((2, 2, n))
    for k, (low, h) in enumerate(functions):
        for t, (x, y) in enumerate(zip(fifth._ROW, fifth._COL)):
            got[0, k] += np.einsum("isr,isr,r->i", h[x].conj(), h[y], value[t]).real
        for x in range(5):
            for y in range(fifth.N_FUNC):
                got[1, k] += np.einsum("isr,isr,r->i", low[x].conj(), h[y], slope[x, y]).real
    local = got.mean(axis=1)
    for i in range(2):
        got += np.asarray(fifth._atom_values_program()(
            at[i], a.fold[i], a.coupling[i], a.g[i], jnp.asarray(a.shift), 1.0 / N3**2)).reshape(got.shape)
    err = np.abs(got.mean(axis=1) - ref).max(axis=1) / np.abs(ref).max(axis=1)
    assert err.max() < 1e-3, (err, got.mean(axis=1), ref)
    assert np.abs(local - ref).max() / np.abs(ref).max() > 50 * err.max()


@pytest.mark.parametrize("q", [(0.0, 0.0, 0.0), (0.5, 0.0, -0.5)])
def test_two_real_fields_share_one_transform(q):
    toy, q, rng = toys._toy(1), np.asarray(q), np.random.default_rng(17)
    f = np.broadcast_to(toy.f, (2, len(toy.f)))
    tail, _ = _fifth(toy, f[None])
    g, coef = toys._real_fields(rng, q)
    c, waves, paired, on = _on_waves(g, coef, q, tail.atoms, tail.crystal.hamiltonian.projectors.position)
    assert paired
    want = np.asarray(tail.moment(on, c[None], waves, False))[0]
    got = np.asarray(tail.moment(on, c[None], waves, True))[0]
    assert np.isrealobj(got)
    np.testing.assert_allclose(got, want, atol=1e-10 * np.abs(want).max())
    s = rng.standard_normal((len(coef), len(coef)))
    s, out = jnp.asarray(s + s.T)[None], []
    for x in (False, True):
        tail.acc = None
        tail.pull(on, c[None], s if x else s + 0j, waves, x)
        out.append([np.asarray(y) for y in tail.acc])
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, atol=1e-10 * np.abs(a).max())


@pytest.mark.parametrize("real", [True, False])
def test_every_state_lies_between_the_two_bounds(real):
    """``upper_moments`` against ``stationary_moments`` and the exact sum, states with one common trial."""
    from gw import band_tail_algebra as alg
    from solvers.moment_tail import COMMON_POLES, TRIAL_NODES, local_ops, ritz_vectors, stationary_moments
    rng, n, n_states, n_j = np.random.default_rng(5), 4, 7, 300

    def matrix(*shape):
        return rng.standard_normal(shape) + (0.0 if real else 1j * rng.standard_normal(shape))
    x = 1.0 + 3.0 * rng.gamma(1.5, 1.0, (n_states, n_j))
    b = matrix(n_states, n_j, n) * np.exp(-0.25 * x)[..., None]
    moments = np.stack([np.einsum("sj,sjm,sjn->smn", x**p, b.conj(), b) for p in range(5)])
    v, w = matrix(n, 3), np.array([0.6, 1.7, 4.0])
    d = [y @ y.conj().T / n for y in (matrix(n, n) for _ in COMMON_POLES)]

    def interaction(y):
        return sum(np.outer(v[:, p], v[:, p].conj()) / (2 * w[p] * (y + w[p])) for p in range(3)) + sum(
            g * a / (2 * (y + g)) for g, a in zip(COMMON_POLES, d))
    exact = np.array([sum(np.einsum("m,nm,n->", b[s, j].conj(), interaction(x[s, j]), b[s, j]).real
                          for j in range(n_j)) for s in range(n_states)])
    ops, window = local_ops(), [jnp.asarray(m.mean(axis=0))[None] for m in moments]
    vectors, energies, residues = jnp.asarray(v)[None], jnp.asarray(w)[None], [jnp.asarray(a)[None] for a in d]
    low = stationary_moments(ops, [ritz_vectors(ops, window[:4], g) for g in TRIAL_NODES], TRIAL_NODES,
                             vectors=vectors, energies=energies, residues=residues, residue_nodes=COMMON_POLES)
    high = alg.upper_moments(ops, window, vectors, energies, residues, first=1.0)

    def read(s):
        return sum(np.einsum("nm,smn->s", np.asarray(a[0]), moments[l]).real for l, a in enumerate(s))
    low, high = read(low), read(high)
    assert np.all(low < exact) and np.all(exact < high), (low, exact, high)
    mean = 0.5 * (low + high)
    assert np.abs(mean - exact).max() < 0.4 * max((exact - low).max(), (high - exact).max()), (low, exact, high)


def _two_point_rule(m):
    """``f(z) = int dmu / (x + z)`` of the two-point quadrature with the moments ``M_0 .. M_3``."""
    root = np.linalg.cholesky(m[0])
    to = np.linalg.inv(root).conj().T
    m1, m2, m3 = (to.conj().T @ x @ to for x in m[1:4])
    step = np.linalg.cholesky(m2 - m1 @ m1).conj().T
    back = np.linalg.inv(step)
    last = back.conj().T @ (m3 - m1 @ m2 - m2 @ m1 + m1 @ m1 @ m1) @ back
    n, j = len(m1), np.block([[m1, step.conj().T], [step, last]])
    return lambda z: root @ np.linalg.inv(j + z * np.eye(2 * n))[:n, :n] @ root.conj().T


@pytest.mark.parametrize("real", [True, False])
def test_two_bounds_of_the_response(real):
    """``response_mean``: two bounds of the static value, and their mean at the imaginary frequencies."""
    from gw import band_tail_algebra as alg
    from solvers.moment_tail import WIDE_NODES, local_ops
    rng, n, n_j = np.random.default_rng(8), 4, 2000
    x = 1.0 + 4.0 * rng.gamma(1.2, 1.0, n_j)
    b = rng.standard_normal((n_j, n)) + (0.0 if real else 1j * rng.standard_normal((n_j, n)))
    b = b * (np.exp(-0.2 * x)[:, None] * (1.0 + 0.3 * np.arange(n) * np.sqrt(x)[:, None]))
    moments = [np.einsum("j,jm,jn->mn", x**p, b.conj(), b) for p in range(5)]
    ops, m = local_ops(), [jnp.asarray(y)[None] for y in moments]
    mean = [np.asarray(y[0]) for y in alg.response_mean(ops, m, 0.0 * m[0])]
    a = alg._LOWEST[0][0]
    low, rest = _two_point_rule(moments), _two_point_rule([moments[p + 1] - a * moments[p] for p in range(4)])
    for y, nu in zip(mean, WIDE_NODES):
        z = 1j * nu
        want = 0.5 * (low(z) + (moments[0] - rest(z)) / (a + z))
        want = 0.5 * (want + want.conj().T)
        assert np.linalg.norm(y - want) < 2.0e-3 * np.linalg.norm(want), nu
    exact, least = np.einsum("j,jm,jn->mn", 1.0 / x, b.conj(), b), low(0.0)
    assert np.linalg.eigvalsh(exact - least).min() > -1.0e-6
    assert np.linalg.eigvalsh(2.0 * mean[0] - least - exact).min() > -1.0e-6
    assert np.linalg.norm(mean[0] - exact) < 0.45 * np.linalg.norm(least - exact)
    # The regular part drops out in first order.
    extra = jnp.asarray(np.eye(n) * 1.0e-4 * np.abs(moments[0]).max())[None] + 0.0 * m[0]
    more = [y + float(sum(c * e**p for e, c in alg._REGULAR)) * extra for p, y in enumerate(m)]
    for p, q in zip(alg.response_mean(ops, more, extra), mean):
        assert np.linalg.norm(np.asarray(p[0]) - q) < 2.0e-3 * np.linalg.norm(mean[0])


def test_constant_field_of_a_sphere_that_holds_a_point_twice():
    """In a sphere wider than the cell every point counts, as if equal points were one."""
    rng, mesh, n_at, n_s, rank = np.random.default_rng(5), _mesh(), 2, 120, 3
    index = rng.integers(0, 40, size=(n_at, n_s)).astype(np.int32)
    basis, once, merged, counts = rng.standard_normal((n_at, n_s, rank)), np.zeros_like(index), [], []
    for a in range(n_at):
        points, where = np.unique(index[a], return_inverse=True)
        once[a, : len(points)] = points
        merged.append(np.zeros((n_s, rank)))
        np.add.at(merged[-1], where, basis[a])
        counts.append(len(points))
    kernel = rng.standard_normal((1, 3, n_at, rank, rank))
    kernel = kernel + np.swapaxes(kernel, -1, -2)
    low = float(np.max(np.sum(np.asarray(toys.G_CART).reshape(3, -1) ** 2, axis=0))) / 9.0
    grid = btf.S2ZetaGrid.from_cutoff(GRID, toys.CART, low, 1, long_waves=toys.LONG_WAVES)
    out = [btf.build_orbital_sets_g(
        np.zeros((1, btm.N_LEFT, btm.N_ORB, N3)), kernel,
        btf.build_sharded_atoms(i, b, c, mesh, grid=GRID, n_atoms=n_at), grid, grid.device_tables(mesh),
        mesh=mesh, long_waves=toys.LONG_WAVES, **kw)[0]
        for i, b, c, kw in ((index, basis, [n_s] * n_at, dict(repeats=True)), (once, np.stack(merged), counts, {}))]
    size = float(np.abs(np.asarray(out[1].theta)).max())
    assert size > 0.0
    for name in ("theta", "constant"):
        np.testing.assert_allclose(np.asarray(getattr(out[0], name)), np.asarray(getattr(out[1], name)),
                                   atol=1e-12 * size)


def test_compressed_kernels_keep_long_waves():
    """A basis of fewer functions than the kernel has is exact between polynomials if it was told to keep them."""
    rng, n_s, n_local, n_i, n_b = np.random.default_rng(8), 400, 20, 12, 6
    r = rng.standard_normal((n_s, 3))
    r = 0.3 * r / np.linalg.norm(r, axis=1, keepdims=True) * rng.random((n_s, 1)) ** (1.0 / 3.0)
    phi, b = rng.standard_normal((n_local, n_s)), rng.standard_normal((n_b, n_s))
    g = rng.standard_normal((2, n_i, 1, n_local)) + 1j * rng.standard_normal((2, n_i, 1, n_local))
    c = rng.standard_normal((3, 1, 1, n_b, n_b)) + 0j
    args = [jnp.asarray(x) for x in (phi, g, rng.random((2, n_i)), rng.random(n_i), b, c + np.swapaxes(c, -1, -2))]
    p = np.asarray(btm.long_waves(jnp.asarray(r[None]), jnp.asarray(b[None]))[0])
    np.testing.assert_allclose(p.T @ p, np.eye(btm.N_LONG), atol=1e-10)

    def between(rank, *position):
        out = btm._atom_kernel_program(n_local, 40, rank)(*args, jnp.float64(1.0), *position)
        a = p.T @ np.asarray(out["basis"])
        return np.einsum("ma,pkab,nb->pkmn", a, np.asarray(out["kernel"]), a)
    exact, few = between(n_local * n_b + 10), btm.N_LONG + 10
    size = np.abs(exact).max()
    np.testing.assert_allclose(between(few, jnp.asarray(r)), exact, atol=1e-8 * size)
    assert np.abs(between(few) - exact).max() > 1e-4 * size


@pytest.mark.parametrize("key,value", [
    ("band_tail_outside", True), ("band_tail_moments", 5), ("band_tail_exact", True)])
def test_forces_refuse_what_they_do_not_contain(key, value):
    from gw.band_tail import build_band_tail
    handoff = SimpleNamespace(n_q=1, release=lambda: None)
    with pytest.raises(ValueError, match="GATE band_tail_outside_forces: got: " + key):
        build_band_tail(None, None, None, SimpleNamespace(sigma=SimpleNamespace(**{key: value})), sym=None, V_q=None,
                        zeta_source=None, mesh_xy=None, prebuilt=handoff)
