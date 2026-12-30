"""Five closure moments and the outside term against brute force on the toy crystal of ``test_unit_band_tail_moments``."""
import copy
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from gw import band_tail_fields as btf                           # noqa: E402
from gw import band_tail_fifth as fifth                          # noqa: E402
from gw import band_tail_moments as btm                          # noqa: E402
from tests._band_tail_tools import clear_programs, closure_moments, electron_pull  # noqa: E402
from tests.unit import test_unit_band_tail_moments as toys       # noqa: E402

GRID, N3 = toys.GRID, int(np.prod(toys.GRID))
N_FIELDS = 8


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


def _local_brute(toy, fields, q):
    """``M_0, M_1, M_2`` of a purely local Hamiltonian, state by state: ``c = [p^2, F] psi``."""
    out = np.zeros((3, len(toy.f), len(fields), len(fields)), complex)
    slope = lambda x, k: [toys._ifft(1j * toys._cart(k)[a] * toys._fft(x)) for a in range(3)]
    for k, g, c, _, eps in toy.states:
        u = toy.periodic(g, c)
        for i in range(len(eps)):
            du = slope(u[i], k)
            x = np.stack([f * u[i] for f in fields])
            y = np.stack([-sum(slope(d, q)[a] for a, d in enumerate(slope(f, q))) * u[i]
                          - 2.0 * sum(d * e for d, e in zip(slope(f, q), du)) for f in fields])
            for m, (left, right) in enumerate(((x, x), (x, y), (y, y))):
                out[m, i] += np.einsum("msxyz,nsxyz->mn", left.conj(), right) / N3
    out = out / len(toy.states)
    return 0.5 * (out + np.conj(np.swapaxes(out, -1, -2)))


def _tail(toy, sets, mesh, *, with_atoms=True):
    """Orbital sets, atoms and states for five moments, as ``build_crystal`` makes them; the orbital functions."""
    ham, points = toys._hamiltonian(toy)
    weights = np.asarray(sets, float) / len(toy.states)
    n_sets = len(weights)
    theta, spill = jnp.zeros((n_sets, btm.N_LEFT, btm.N_ORB, N3)), jnp.zeros(n_sets)
    fourth, functions, u = np.zeros((int(mesh.size), n_sets, fifth.N_TABLE, N3)), [], []
    for k, g in enumerate(toys._functions(toy, ham)):
        theta, spill = btm.add_tables(theta, spill, g, jnp.asarray(weights[:, k]))
        h = np.asarray(fifth.second_functions(g))
        functions.append((np.asarray(g), h))
        for s, w in enumerate(weights[:, k]):
            for t, (a, b) in enumerate(zip(fifth._ROW, fifth._COL)):
                fourth[k % int(mesh.size), s, t] += np.einsum("i,isr,isr->r", w, h[a].conj(), h[b]).real
        u.append(np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index]))
    grid = btf.S2ZetaGrid.from_cutoff(GRID, toys.CART, 1.0, int(mesh.size), long_waves=toys.LONG_WAVES, force_full_box=True)
    tables, index = grid.device_tables(mesh), np.asarray(ham.projectors.index)
    atoms = kernels = states = None
    if with_atoms:
        u = np.moveaxis(np.concatenate(u, axis=1), 3, 0)
        for a, (idx, _) in enumerate(points):
            u[a, ..., len(idx):] = 0.0
        counts = [len(idx) for idx, _ in points]
        t = jnp.sum(toys.G_CART.reshape(3, -1) ** 2, axis=0).reshape(GRID)
        b, c = fifth.nonlocal_powers(
            jnp.asarray(np.stack([toys._beta_g(np.zeros(3), a).reshape(4, -1) for a in range(2)])),
            np.arange(N3), np.stack(toy.e), jnp.asarray(toy.v - toys.E_REF), t=t, indices=index, counts=counts)
        own, n = btm.OwnAtoms((0, 1), index, np.asarray(ham.projectors.position), b, c), len(toy.f)
        orbitals = (np.array(toy.kpts), np.repeat(np.arange(len(toy.kpts)), n),
                    np.concatenate([st[4] for st in toy.states]), u)
        basis, kernels, states, left_out = btm.sphere_kernels(
            orbitals, own, n_atoms=2, n_r=N3, e_ref=toys.E_REF, n_s=index.shape[1], keep_long=True,
            weights=weights.reshape(n_sets, -1))
        assert left_out < 1e-6 and np.asarray(kernels).shape[1] == 4
        atoms = btf.build_sharded_atoms(index, basis.basis, counts, mesh, grid=GRID, n_atoms=2)
    sets_g = btf.build_orbital_sets_g(
        np.asarray(theta), kernels, atoms, grid, tables, mesh=mesh, long_waves=toys.LONG_WAVES,
        fourth=fifth._to_waves_program(mesh, grid, n_sets)(
            jax.device_put(fourth, NamedSharding(mesh, P(("x", "y"), None, None, None))), tables))
    return SimpleNamespace(five=True, sets=sets_g, atoms=atoms, states=states, g_grid=grid, g_tables=tables,
                           functions=functions, position=ham.projectors.position, mesh=mesh)


def _on_waves(tail, g, coef, q):
    coef, waves, paired, plan = toys._padded(g, coef, q, None if tail.atoms is None else tail)
    rep = NamedSharding(tail.mesh, P())
    return (jax.device_put(coef[None], NamedSharding(tail.mesh, P(None, ("x", "y"), None))),
            jax.tree.map(lambda a: jax.device_put(a, rep), waves), paired, plan)


def _two_sets(toy):
    f = np.broadcast_to(toy.f, (2, len(toy.f)))
    return np.stack([f, np.ones_like(f)])


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("q", [(0.31, -0.12, 0.22), (0.0, 0.0, 0.0)])
def test_five_moments_match_brute_force(ns, q):
    toy, q = toys._toy(ns), np.asarray(q)
    g, coef, fields = toys._fields(np.random.default_rng(7), q)
    ref = [*toy.brute(fields, q), np.einsum("i,imn->mn", toy.f, _brute(toy, fields, q, eigenstates=False))]
    error = []
    for with_atoms in (True, False):
        tail = _tail(toy, _two_sets(toy), _mesh(), with_atoms=with_atoms)
        f, waves, _, plan = _on_waves(tail, g, coef, q)
        got = np.asarray(closure_moments(tail.mesh, plan, 2, False, f, waves, tail.sets, tail.atoms))
        assert got.shape[0] == 10
        error.append([np.linalg.norm(got[m] - ref[m]) / np.linalg.norm(ref[m]) for m in range(5)])
    assert error[0][0] < 1e-12 and max(error[0][1:]) < 1e-3, error
    assert min(error[1][1:]) > 50 * max(error[0][1:]), error


@pytest.mark.parametrize("ns", [1, 2])
def test_moments_of_the_local_hamiltonian(ns):
    """The faces ``with_local``: ``M_1``, ``M_2`` of the first set and ``M_1`` of the second, and nothing else changes."""
    toy, q = toys._toy(ns).in_sphere(3.0), np.array([0.31, -0.12, 0.22])     # no aliasing: Re psi* grad psi = grad |psi|^2 / 2
    g, coef, fields = toys._fields(np.random.default_rng(3), q)
    tail = _tail(toy, _two_sets(toy), _mesh(), with_atoms=False)
    f, waves, _, plan = _on_waves(tail, g, coef, q)
    each = _local_brute(toy, fields, q)
    want = [np.einsum("i,imn->mn", toy.f, each[1]), np.einsum("i,imn->mn", toy.f, each[2]), each[1].sum(0)]
    got = np.asarray(btf.moment_program(tail.mesh, plan, 2, False, 2, True)(f, waves, tuple(tail.sets)))
    plain = np.asarray(btf.moment_program(tail.mesh, plan, 2, False, 2)(f, waves, tuple(tail.sets)))
    assert got.shape[0] == 10 + btf.LOCAL_FACES
    np.testing.assert_allclose(got[:10], plain, atol=1e-12 * np.abs(plain).max())
    for x, y in zip(got[10:], want):
        np.testing.assert_allclose(x, y, atol=1e-10 * np.abs(y).max())


def _single_states(tail, s, f, waves, plan, paired=False, *, local=False):
    """``(value, slope)`` of every orbital from the pull with the matrices ``s``, ``(2, i)``, and its part without atoms."""
    mesh, n = tail.mesh, len(tail.functions[0][0][0])
    acc = btf.empty_pull_for_crystal(mesh, tail, local=local)
    moments = jax.device_put(jnp.asarray(s), NamedSharding(mesh, P(None, "x", "y")))
    acc = electron_pull(mesh, plan, 2, paired, acc, f, moments, waves, tail.atoms)
    table, kernel, fourth = btf.finish_and_fold_pull_g_program(mesh, tail.g_grid, True)(acc, tail.atoms, toys.LONG_WAVES)
    table = btf.expand_table_g_to_rbox_program(mesh, tail.g_grid)(table, tail.g_tables)
    more = np.asarray(fifth._expand_program(mesh, tail.g_grid)(fourth, tail.g_tables))
    got = np.zeros((2, len(tail.functions), n))
    for k, (low, h) in enumerate(tail.functions):
        got[:, k] = np.asarray(btm.table_values(jnp.asarray(np.asarray(table)), jnp.asarray(low)))
        for t, (x, y) in enumerate(zip(fifth._ROW, fifth._COL)):
            got[0, k] += np.einsum("isr,isr,r->i", h[x].conj(), h[y], more[t]).real
        for t, (x, y) in enumerate(np.ndindex(btm.N_LEFT, fifth.N_FUNC)):
            got[1, k] += np.einsum("isr,isr,r->i", low[x].conj(), h[y], more[fifth.N_TABLE + t]).real
    kernel = jnp.asarray(np.transpose(np.asarray(kernel)[:2], (1, 2, 0, 3, 4)))
    whole = got + np.asarray(btm.atom_state_values(kernel, tail.states)).reshape(got.shape)
    return whole.mean(axis=1), got.mean(axis=1)                     # the tables hold the mean over k and -k


def _matrices(rng, m, n):
    s = rng.standard_normal((n, m, m)) + 1j * rng.standard_normal((n, m, m))
    return (s + np.conj(np.swapaxes(s, -1, -2))) * np.array([1.0, 0.3, 0.05, 0.01, 0.002])[:n, None, None]


def _every_orbital(toy, fields, q):
    """``M_0 .. M_4`` of each orbital by itself: ``(5, i, m, m)``."""
    n, four = len(toy.f), _brute(toy, fields, q, eigenstates=True)
    out = []
    for i in range(n):
        alone = copy.copy(toy)
        alone.states = [(*st[:3], (np.arange(n) == i) * 1.0, st[4]) for st in toy.states]
        out.append(np.stack([*alone.brute(fields, q, eigenstates=True), four[i]]))
    return np.stack(out, axis=1)


@pytest.mark.parametrize("ns", [1, 2])
def test_single_states_from_the_transposed_moments(ns):
    """``sum_l Tr[S_l M_l]`` with five moments and its slope for every orbital; then with matrices for the local Hamiltonian."""
    toy, q, rng = toys._toy(ns).in_sphere(3.0), np.array([0.31, -0.12, 0.22]), np.random.default_rng(11)
    g, coef, fields = toys._fields(rng, q)
    s, each = _matrices(rng, len(fields), 5), _every_orbital(toy, fields, q)
    power = np.arange(1, 5)[:, None, None]
    ref = np.stack([np.einsum("lvm,limv->i", s, each).real, np.einsum("lvm,limv->i", power * s[1:], each[:4]).real])
    tail = _tail(toy, _two_sets(toy), _mesh())
    f, waves, _, plan = _on_waves(tail, g, coef, q)
    got, without_atoms = _single_states(tail, s, f, waves, plan)
    size = np.abs(ref).max(axis=1)
    err = np.abs(got - ref).max(axis=1) / size
    assert err.max() < 1e-3, (err, got, ref)
    assert (np.abs(without_atoms - ref).max(axis=1) / size).max() > 50 * err.max()
    # More matrices S_0 .. S_2, read with the moments of the local Hamiltonian.
    more, own = _matrices(np.random.default_rng(12), len(fields), 3), _local_brute(toy, fields, q)
    both = np.concatenate([(s[0] + more[0])[None], s[1:], s[1:3] + more[1:]])
    extra = np.stack([np.einsum("lvm,limv->i", more, own).real,
                      np.einsum("lvm,limv->i", np.arange(1, 3)[:, None, None] * more[1:], own[:2]).real])
    joined, _ = _single_states(tail, both, f, waves, plan, local=True)
    np.testing.assert_allclose(joined - got, extra, atol=1e-9 * np.abs(extra).max())


@pytest.mark.parametrize("q", [(0.0, 0.0, 0.0), (0.5, 0.0, -0.5)])
def test_two_real_fields_share_one_transform_and_planes_come_in_blocks(q, cpu_mesh_2x2, monkeypatch):
    """Moments and pull are the same with two real fields in one transform, on four devices, and block by block of planes."""
    toy, q, rng = toys._toy(1), np.asarray(q), np.random.default_rng(17)
    g, coef = toys._real_fields(rng, q, n=N_FIELDS)
    s = _matrices(rng, N_FIELDS, 5).real
    s = np.concatenate([s, 1.7 * s[1:3]])
    out = []
    for mesh, pair, slab in ((_mesh(), False, None), (_mesh(), True, None), (_mesh(), True, 60_000), (cpu_mesh_2x2, True, 60_000),
                             (cpu_mesh_2x2, False, 60_000)):
        with monkeypatch.context() as mp:
            clear_programs()
            if slab is not None:
                mp.setattr(btf, "_PLANE_SLAB_BYTES", slab)
                mp.setattr(btf, "_PLANE_SLAB_MAX_BYTES", slab)
            tail = _tail(toy, _two_sets(toy), mesh)
            f, waves, paired, plan = _on_waves(tail, g, coef, q)
            assert paired
            blocks = btf.choose_plane_blocks(GRID, 2, axis=tail.g_grid.axis, cap_bytes=slab,
                                             n_channels=2 * (66 + btf.FOURTH_ROWS))[2]
            assert (blocks > 1) == (slab is not None)
            moments = btf.moment_program(mesh, plan, 1, pair, 2, True)(f, waves, tuple(tail.sets))
            assert np.isrealobj(np.asarray(moments)) == pair
            out.append([np.asarray(moments).real, *_single_states(tail, s if pair else s + 0j, f, waves, plan, pair, local=True)])
    clear_programs()
    for x in out[1:]:
        for a, b in zip(x, out[0]):
            np.testing.assert_allclose(a, b, atol=1e-9 * np.abs(b).max())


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
    """A basis of fewer functions than the kernels have is exact between polynomials if it was told to keep them."""
    rng, n_s, n_local, n_i, n_b = np.random.default_rng(8), 400, 20, 12, 8
    r = rng.standard_normal((n_s, 3))
    r = 0.3 * r / np.linalg.norm(r, axis=1, keepdims=True) * rng.random((n_s, 1)) ** (1.0 / 3.0)
    phi, b = rng.standard_normal((n_local, n_s)), rng.standard_normal((n_b, n_s))
    g = rng.standard_normal((2, n_i, 1, n_local)) + 1j * rng.standard_normal((2, n_i, 1, n_local))
    c = rng.standard_normal((4, 1, 1, n_b, n_b)) + 0j
    args = [jnp.asarray(x) for x in (phi, g, b, c + np.swapaxes(c, -1, -2), rng.random((2, n_i)), rng.random(n_i))]
    p = np.asarray(btm.long_waves(jnp.asarray(r[None]), jnp.asarray(b[None]))[0])
    np.testing.assert_allclose(p.T @ p, np.eye(btm.N_LONG), atol=1e-10)

    def between(rank, keep):
        out = btm._atom_kernels_program(300, 4, keep)(*args, jnp.float64(1.0), *((jnp.asarray(r),) if keep else ()))
        a = p.T @ np.asarray(out["basis"])[:, :rank]
        return np.einsum("ma,pkab,nb->pkmn", a, np.asarray(out["kernel"])[..., :rank, :rank], a)
    exact, few = between(300, True), btm.N_LONG + 10
    assert exact.shape[1] == 4
    size = np.abs(exact).max()
    np.testing.assert_allclose(between(300, False), exact, atol=1e-8 * size)
    np.testing.assert_allclose(between(few, True), exact, atol=1e-8 * size)
    assert np.abs(between(few, False) - exact).max() > 1e-4 * size


def test_all_ranks_cut_the_bases_of_their_atoms_alike(monkeypatch):
    """Another rank's atom needs more functions: this one keeps as many, or the ranks would compile different programs."""
    toy, widths, cut = toys._toy(1), [], btm._cut_kernels_program
    theirs = {"max": 150}

    def reduce(value, op):
        return max(value, theirs["max"]) if op == "max" and isinstance(value, int) else value

    def recorded(rank):
        widths.append(rank)
        return cut(rank)
    monkeypatch.setattr(btm, "_cut_kernels_program", recorded)
    kernels = btm.sphere_kernels
    monkeypatch.setattr(btm, "sphere_kernels", lambda *a, **k: kernels(*a, **k, reduce=reduce))
    _tail(toy, _two_sets(toy), _mesh())
    each, last = widths[:-2], widths[-2:]                          # atom by atom, then all of them to one size
    assert len(each) == 2 and min(each) >= 192 and len(set(each)) == 1, widths
    assert len(set(last)) == 1 and last[0] >= 150, widths


@pytest.mark.parametrize("key,value", [
    ("band_tail_outside", True), ("band_tail_moments", 5), ("band_tail_exact", True)])
def test_forces_refuse_what_they_do_not_contain(key, value):
    from gw.band_tail import build_band_tail
    handoff = SimpleNamespace(n_q=1, release=lambda: None)
    with pytest.raises(ValueError, match="GATE band_tail_outside_forces: got: " + key):
        build_band_tail(None, None, None, SimpleNamespace(sigma=SimpleNamespace(**{key: value})), sym=None, V_q=None,
                        zeta_source=None, mesh_xy=None, prebuilt=handoff)
