"""Five closure moments, outside term, exact product, and hardening checks against brute force."""
import copy
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from gw import band_tail as bt                                   # noqa: E402
from gw import band_tail_exact as bte                            # noqa: E402
from gw import band_tail_fields as btf                           # noqa: E402
from gw import band_tail_fifth as fifth                          # noqa: E402
from gw import band_tail_moments as btm                          # noqa: E402
from gw import band_tail_outside as bto_out                      # noqa: E402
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
    from solvers.moment_tail import WIDE_POLES, local_ops, ritz_vectors, stationary_moments
    rng, n, n_states, n_j = np.random.default_rng(5), 4, 7, 300

    def matrix(*shape):
        return rng.standard_normal(shape) + (0.0 if real else 1j * rng.standard_normal(shape))
    x = 1.0 + 3.0 * rng.gamma(1.5, 1.0, (n_states, n_j))
    b = matrix(n_states, n_j, n) * np.exp(-0.25 * x)[..., None]
    moments = np.stack([np.einsum("sj,sjm,sjn->smn", x**p, b.conj(), b) for p in range(5)])
    v, w = matrix(n, 3), np.array([0.6, 1.7, 4.0])
    d = [y @ y.conj().T / n for y in (matrix(n, n) for _ in WIDE_POLES)]

    def interaction(y):
        return sum(np.outer(v[:, p], v[:, p].conj()) / (2 * w[p] * (y + w[p])) for p in range(3)) + sum(
            g * a / (2 * (y + g)) for g, a in zip(WIDE_POLES, d))
    exact = np.array([sum(np.einsum("m,nm,n->", b[s, j].conj(), interaction(x[s, j]), b[s, j]).real
                          for j in range(n_j)) for s in range(n_states)])
    ops, window = local_ops(), [jnp.asarray(m.mean(axis=0))[None] for m in moments]
    nodes = (0.0, *WIDE_POLES)
    vectors, energies, residues = jnp.asarray(v)[None], jnp.asarray(w)[None], [jnp.asarray(a)[None] for a in d]
    low = stationary_moments(ops, [ritz_vectors(ops, window[:4], g) for g in nodes], nodes,
                             vectors=vectors, energies=energies, residues=residues, residue_nodes=WIDE_POLES)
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
    """In a sphere wider than the cell every point counts, as if equal points were one (no repeats flag needed)."""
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
        mesh=mesh, long_waves=toys.LONG_WAVES)[0]
        for i, b, c in ((index, basis, [n_s] * n_at), (once, np.stack(merged), counts))]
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
        out = btm._atom_kernels_program(300, 4, keep)(
            None, 0, 0, *(a[None] for a in args[:4]), args[4], args[5], jnp.float64(1.0),
            *((jnp.asarray(r[None]),) if keep else ()))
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
    theirs, int_calls = {"max": 150}, {"n": 0}

    def reduce(value, op):
        if op == "max" and isinstance(value, int):
            int_calls["n"] += 1
            # First two int agrees are LocalFunctions.finish (local orbital rank) and len(first) (species probe count);
            # subsequent int agrees are the kernel rank `need` across ranks.
            if int_calls["n"] >= 3:
                return max(value, theirs["max"])
        return value

    def recorded(rank):
        widths.append(rank)
        return cut(rank)
    monkeypatch.setattr(btm, "_cut_kernels_program", recorded)
    kernels = btm.sphere_kernels
    monkeypatch.setattr(btm, "sphere_kernels", lambda *a, **k: kernels(*a, **k, reduce=reduce))
    tail = _tail(toy, _two_sets(toy), _mesh())
    assert len(widths) == 1 and widths[0] >= 150, widths
    assert int(tail.atoms.basis.shape[-1]) == widths[0]


@pytest.mark.parametrize("key,value", [
    ("band_tail_outside", True), ("band_tail_moments", 5), ("band_tail_exact", True)])
def test_forces_refuse_what_they_do_not_contain(key, value):
    from gw.band_tail import build_band_tail
    handoff = SimpleNamespace(n_q=1, release=lambda: None)
    with pytest.raises(ValueError, match="GATE band_tail_outside_forces: got: " + key):
        build_band_tail(None, None, None, SimpleNamespace(sigma=SimpleNamespace(**{key: value})), sym=None, V_q=None,
                        zeta_source=None, mesh_xy=None, prebuilt=handoff)


# ===========================================================================
# Hardening & Regime A vs Regime B Parity Tests (ARCH_B §§1.1–1.3)
# ===========================================================================

def _fake_blocks(toy, mesh, *, ns=1, n_sets=2):
    """Build a lightweight ``OrbitalBlocks`` via ``load_orbital_blocks`` around ``toy`` on ``mesh``."""
    from gw.band_tail_orbitals import load_orbital_blocks

    ham, _ = toys._hamiltonian(toy)
    ham_local = btm.Hamiltonian(ham.g_cart, ham.cart, ham.v_loc, None)
    n_k_raw = len(toy.states)
    n_b = len(toy.f)
    n_g = max(len(st[1]) for st in toy.states)
    box_idx = np.full((n_k_raw, n_g), N3, dtype=np.int32)
    coeffs = np.zeros((n_k_raw, n_b, ns, n_g), dtype=np.complex128)
    k_crys = np.zeros((n_k_raw, 3), dtype=np.float64)
    energies = np.zeros((n_k_raw, n_b), dtype=np.float64)
    for ki in range(n_k_raw):
        k_v, g_v, c_v, _, eps_v = toy.states[ki]
        k_crys[ki] = k_v
        energies[ki] = eps_v
        flat = np.ravel_multi_index(tuple((np.asarray(g_v) % np.asarray(GRID)).T), GRID)
        m_g = len(flat)
        box_idx[ki, :m_g] = flat
        coeffs[ki, :, :, :m_g] = np.asarray(c_v)

    wfn = SimpleNamespace(
        fft_grid=GRID, nspinor=ns,
        kvecs=lambda k="full_bz": k_crys,
        box_index=lambda k="full_bz": box_idx,
        load_process_local=lambda *, bands, k, as_numpy=True: coeffs[np.asarray(k), slice(*bands)],
    )
    blocks = load_orbital_blocks(wfn, energies, mesh=mesh, grid=GRID, per_orbital_bytes=1.0e5)
    g_grid = btf.S2ZetaGrid.from_cutoff(
        GRID, toys.CART, 1.0, int(mesh.size), long_waves=toys.LONG_WAVES, force_full_box=True,
    )
    g_tables = g_grid.device_tables(mesh)
    weights = np.zeros((n_sets, n_k_raw, n_b), dtype=np.float64)
    for ki in range(n_k_raw):
        weights[0, ki] = toy.f
        if n_sets >= 2:
            weights[1, ki] = np.ones(n_b)
    return blocks, ham_local, g_grid, g_tables, weights, n_k_raw


@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
@pytest.mark.parametrize("n_sets", [1, 2])
def test_orbital_tables_regime_a_vs_regime_b_parity(mesh_kind, n_sets, cpu_mesh_2x2):
    """ARCH_B §1.1: Regime A (R-box carry) vs Regime B (channel-tiled local-FFT G-carry) match to < 1e-12."""
    mesh = _mesh() if mesh_kind == "1x1" else cpu_mesh_2x2
    toy = toys._toy(1)
    blocks, ham, g_grid, g_tables, weights, n_k_raw = _fake_blocks(toy, mesh, ns=1, n_sets=n_sets)

    out_a = fifth.orbital_tables(
        blocks, weights, ham, g_grid, g_tables, n_k=n_k_raw, acc_cap_bytes=1 << 30)
    out_b = fifth.orbital_tables(
        blocks, weights, ham, g_grid, g_tables, n_k=n_k_raw, acc_cap_bytes=4096)
    assert out_a.shape == out_b.shape == (g_grid.n_2z_pad, n_sets, fifth.N_TABLE)
    assert out_b.sharding.shard_shape(out_b.shape) == (g_grid.n_2z_loc, n_sets, fifth.N_TABLE)

    a_np, b_np = np.asarray(out_a), np.asarray(out_b)
    scale = max(float(np.abs(a_np).max()), 1.0)
    assert scale > 0.0
    np.testing.assert_allclose(b_np, a_np, atol=1e-12 * scale, rtol=1e-12)

    # Verify Regime B analytical peak HBM reduction on production grid (n_r=7.5M, n_2z=2.0M, n_sets=2, P=16).
    n_r_prod, n_2z_prod, n_sets_prod, p_prod = 7_500_000, 2_000_000, 2, 16
    cap_prod = 512 << 20
    ch_blk = 2 * max(1, min(8, cap_prod // max(16 * n_sets_prod * n_r_prod, 1)))
    n_ch_blk = -(-fifth.N_TABLE // ch_blk)
    acc_g_bytes = 8 * n_ch_blk * (n_2z_prod // p_prod) * n_sets_prod * ch_blk
    tile_fft_bytes = 2 * 16 * (ch_blk // 2) * n_sets_prod * n_r_prod
    naive_rbox_peak = 8 * n_sets_prod * (fifth.N_TABLE + 112) * n_r_prod
    assert (acc_g_bytes + tile_fft_bytes) < naive_rbox_peak / 18.0


@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
@pytest.mark.parametrize("ns", [1, 2])
def test_state_values_regime_a_vs_regime_b_parity(mesh_kind, ns, cpu_mesh_2x2):
    """ARCH_B §1.1: state_values Regime A vs Regime B (channel-tiled local-IFFT from _G_SHARD) match to < 1e-12."""
    mesh = _mesh() if mesh_kind == "1x1" else cpu_mesh_2x2
    toy = toys._toy(ns)
    blocks, ham, g_grid, g_tables, _, n_k_raw = _fake_blocks(toy, mesh, ns=ns, n_sets=1)
    rng = np.random.default_rng(42 + ns)

    # Synthesize valid Hermitian real-row tables on S_{2z} with shape (n_2z_pad, 175).
    raw_r = rng.standard_normal((fifth.N_TABLE + btm.N_LEFT * fifth.N_FUNC, N3))
    raw_g = np.fft.fftn(raw_r.reshape(-1, *GRID), axes=(-3, -2, -1)) / float(N3)
    flat_all = g_grid.flat_cell_all
    valid_all = g_grid.valid_all
    g_at = np.where(valid_all[:, None], raw_g.reshape(raw_r.shape[0], N3)[:, np.minimum(flat_all, N3 - 1)].T, 0.0)
    n_loc = g_grid.n_2z_loc
    rr = np.zeros((g_grid.n_2z_pad, raw_r.shape[0]), dtype=np.float64)
    for r_i in range(int(mesh.size)):
        sl = slice(r_i * n_loc, (r_i + 1) * n_loc)
        z_r = g_at[sl]
        part = g_grid.partner_loc_all[sl]
        ze = 0.5 * (z_r + np.conj(z_r[part]))
        rr[sl] = np.where(valid_all[sl, None], ze.real - ze.imag, 0.0)
    tables_g = jax.device_put(jnp.asarray(rr), NamedSharding(mesh, btf._G_SHARD))

    crystal = SimpleNamespace(blocks=blocks, hamiltonian=ham)
    n_ext = len(toy.f)
    val_a = fifth.state_values(crystal, tables_g, g_grid, g_tables, n_ext, mesh, stream_cap_bytes=1 << 30)
    val_b = fifth.state_values(crystal, tables_g, g_grid, g_tables, n_ext, mesh, stream_cap_bytes=4096)
    assert val_a.shape == val_b.shape == (2, n_k_raw, n_ext)
    scale = max(float(np.abs(val_a).max()), 1.0)
    assert scale > 0.0
    np.testing.assert_allclose(val_b, val_a, atol=1e-12 * scale, rtol=1e-12)


def test_outside_inverse_mean_algebraic_and_edge_cases():
    """ARCH_B §1.2: algebraic Gamma ratio parity, width <= 0.5*low clamp (no lgamma crash), degenerate & space_complete guards."""
    # 1. Parity against math.lgamma when k = low / width > 2 (q^-3/2 dq = q^-1/2 du).
    low, high, width = 3.0, 12.0, 0.8
    x, w_g = np.polynomial.legendre.leggauss(160)
    u = 0.5 * math.log(high / low) * (1.0 + x)
    q = low * np.exp(u)
    w_q = w_g * (q ** -0.5)
    k = q / width

    def _ref_moment(p):
        lp = np.array([math.lgamma(float(ki) + p) - math.lgamma(float(ki)) for ki in k])
        return float(np.sum(w_q * np.exp(lp + p * math.log(width))))

    m_ref = [_ref_moment(i) for i in range(-1, 5)]
    h_ref = np.array([[m_ref[i + j + 1] for j in range(3)] for i in range(3)])
    c_ref = np.linalg.solve(h_ref, np.array(m_ref[:3]))
    c_got = bto_out.inverse_mean(low, high, width)
    np.testing.assert_allclose(c_got, c_ref, rtol=1e-12, atol=1e-13)

    # 2. Previously crashing regime low <= width (k <= 1): must clamp width <= 0.5*low and return finite values!
    for low_bad, high_bad, width_bad in ((0.4, 5.0, 0.4), (0.3, 5.0, 1.2), (1.0, 10.0, 2.5)):
        c_safe = bto_out.inverse_mean(low_bad, high_bad, width_bad)
        c_clamped = bto_out.inverse_mean(low_bad, high_bad, 0.5 * low_bad)
        assert c_safe.shape == (3,) and np.isfinite(c_safe).all()
        np.testing.assert_allclose(c_safe, c_clamped, rtol=1e-14, atol=1e-15)
        assert c_safe[0] > 0.0

    # 3. Degenerate low >= 0.99 * high -> 1-point limit.
    c_deg = bto_out.inverse_mean(4.0, 4.01, 0.5)
    np.testing.assert_allclose(c_deg, np.array([1.0 / 4.01, 0.0, 0.0]), rtol=1e-14, atol=1e-15)

    # 4. space_complete guard when v == 0 (high == 0, t0 == 0, t1 == 0) in OutsideTerm.finish().
    mesh = _mesh()
    toy = toys._toy(1).in_sphere(3.0)
    tail = _tail(toy, _two_sets(toy), mesh, with_atoms=False)
    g_w, coef, _ = toys._fields(np.random.default_rng(31), np.zeros(3))
    f_dev, waves, _, plan = _on_waves(tail, g_w, coef, np.zeros(3))
    n_g = int(waves.index.shape[0])
    fields_stub = SimpleNamespace(
        mesh=mesh, plan=plan,
        live=np.ones((1, n_g), dtype=bool),
        v=np.zeros((1, n_g), dtype=np.float64),
    )
    term = bto_out.OutsideTerm(fields_stub, tail, np.array([1.0]), volume=50.0, spin=2.0)
    faces = btf.moment_program(mesh, plan, 2, False, 2, True)(f_dev, waves, tuple(tail.sets))
    _, local = term.add(0, f_dev, waves, faces)
    assert local.shape[0] == 3
    receipt = term.finish()
    assert receipt["skipped_reason"] == "space_complete"
    assert np.all(term.coefficients == 0.0)
    assert term.grids.shape == (8, N3) and np.all(np.asarray(term.grids) == 0.0)
    term.release()


@pytest.mark.parametrize("alias_free", [True, False])
def test_outside_7ch_extractor_and_chunked_whole_parity(alias_free, cpu_mesh_2x2):
    """ARCH_B §1.2: 7-ch G-space extractor matches to_rbox_66()[pick] to < 1e-14; 14-box chunked _whole_program matches 26-box formula."""
    mesh = cpu_mesh_2x2
    toy = toys._toy(1).in_sphere(3.0)
    ham, _ = toys._hamiltonian(toy)
    weights = _two_sets(toy) / len(toy.states)
    theta, spill = jnp.zeros((2, btm.N_LEFT, btm.N_ORB, N3)), jnp.zeros(2)
    for k, g in enumerate(toys._functions(toy, ham)):
        theta, spill = btm.add_tables(theta, spill, g, jnp.asarray(weights[:, k]))
    grid = btf.S2ZetaGrid.from_cutoff(GRID, toys.CART, 1.0, int(mesh.size), long_waves=toys.LONG_WAVES, force_full_box=True)
    tables = grid.device_tables(mesh)
    sets_g = btf.build_orbital_sets_g(
        np.asarray(theta), None, None, grid, tables, mesh=mesh,
        long_waves=toys.LONG_WAVES, alias_free=alias_free,
    )

    # 1. 7-channel extractor parity against full 66-channel to_rbox_66()[pick].
    pick = np.array([0, 9, 10, 11, 12, 13, 14])
    ref_7 = np.asarray(sets_g[0].to_rbox_66(mesh))[pick]
    got_7 = np.asarray(bto_out._density_tau_rbox_program(mesh, grid, alias_free)(sets_g[0].theta, tables))
    np.testing.assert_allclose(got_7, ref_7, atol=1e-14 * max(float(np.abs(ref_7).max()), 1.0))

    # 2. Chunked 14-box _whole_program parity against reference 26-box upstream formula at q=0 and non-TRIM q.
    rng = np.random.default_rng(55)
    tail_ns = SimpleNamespace(five=False, sets=sets_g, atoms=None, g_grid=grid, g_tables=tables, mesh=mesh)
    for q_vec in (np.zeros(3), np.array([0.31, -0.12, 0.22])):
        g_w, coef, _ = toys._fields(rng, q_vec, n=N_FIELDS)
        _, waves, _, plan = _on_waves(tail_ns, g_w, coef, q_vec)
        coul = rng.uniform(0.1, 2.0, size=waves.index.shape[0])
        got_9 = np.asarray(bto_out._whole_program(plan)(
            waves.second, waves.index, jnp.asarray(coul), jnp.float64(0.7)))

        # Upstream 26-box formula verbatim (using pair((l1,r1),(l2,r2)) = conj(g(r2,l1)) * g(l2,r1)):
        w = bto_out._weights(waves.second)
        odd = [0, 0, 1, 1, 1, 1, 1, 1]
        pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
        need = [(0, 0), (0, 1), (1, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
                (1, 2), (1, 3), (1, 4)] + [(2 + a, 2 + b) for a in range(3) for b in range(a, 3)] + [
                (2 + a, 5 + b) for a in range(3) for b in range(3)]
        rows_26 = jnp.stack([jnp.asarray(coul) * jnp.conj(w[i]) * w[j] for i, j in need])
        box_26 = plan.scatter_to_compact(rows_26, waves.index, compact_index=True)
        g_26 = plan.compact_to_rbox(box_26, norm="forward").reshape(len(need), N3)
        place = {p: k for k, p in enumerate(need)}

        def g_fn(i, j):
            if (i, j) in place:
                return g_26[place[i, j]]
            return (1.0 if odd[i] == odd[j] else -1.0) * g_26[place[j, i]]

        def pair_fn(left, right):
            (l1, r1), (l2, r2) = left, right
            return jnp.conj(g_fn(r2, l1)) * g_fn(l2, r1)

        one_p, sq_p = (0, 0), (1, 1)
        slope_p = [(2 + a, 2 + a) for a in range(3)]
        mixed_p = [(5 + a, 2 + a) for a in range(3)] + [(2 + a, 5 + a) for a in range(3)]
        ref_zero = pair_fn(one_p, one_p)
        ref_first = sum(pair_fn(s, one_p) + pair_fn(one_p, s) for s in slope_p)
        ref_second = (
            sum(pair_fn(m, one_p) + pair_fn(one_p, m) for m in mixed_p)
            - pair_fn(sq_p, one_p) - pair_fn(one_p, sq_p)
            + 2.0 * sum(pair_fn(s, t) for s in slope_p for t in slope_p)
        )
        ref_left = [2.0 * (pair_fn((2 + a, 2 + b), one_p) + pair_fn((2 + b, 2 + a), one_p)) for a, b in pairs]
        ref_right = [2.0 * (pair_fn(one_p, (2 + a, 2 + b)) + pair_fn(one_p, (2 + b, 2 + a))) for a, b in pairs]
        for l_ab, r_ab in zip(ref_left, ref_right):
            np.testing.assert_allclose(np.asarray(l_ab), np.asarray(r_ab), atol=1e-13)
        ref_15 = 0.7 * np.asarray(jnp.stack([ref_zero, ref_first, ref_second, *ref_left, *ref_right]))
        assert float(np.max(np.abs(ref_15.imag))) < 1e-12 * max(float(np.abs(ref_15).max()), 1.0)
        ref_9 = ref_15[:9].real
        np.testing.assert_allclose(got_9, ref_9, atol=1e-12 * max(float(np.abs(ref_9).max()), 1.0))

    # 3. Full OutsideTerm add -> finish -> join -> add_to_table -> release end-to-end check.
    q_vec = np.array([0.31, -0.12, 0.22])
    g_w, coef, _ = toys._fields(rng, q_vec, n=N_FIELDS)
    f_dev, waves, _, plan = _on_waves(tail_ns, g_w, coef, q_vec)
    n_g = int(waves.index.shape[0])
    v_q = rng.uniform(0.1, 1.5, size=(1, n_g))
    fields_stub = SimpleNamespace(mesh=mesh, plan=plan, live=np.ones((1, n_g), dtype=bool), v=v_q)
    vol = abs(float(np.linalg.det(2 * np.pi * np.linalg.inv(toys.CART))))
    term = bto_out.OutsideTerm(fields_stub, tail_ns, np.array([1.0]), volume=vol, spin=2.0)
    faces = btf.moment_program(mesh, plan, 2, False, 2, True)(f_dev, waves, tuple(sets_g))
    moments, local = term.add(0, f_dev, waves, faces)
    assert moments.shape[0] == 8 and local.shape[0] == 3
    receipt = term.finish()
    assert term.grids.shape == (8, N3) and np.isfinite(term.coefficients).all()
    assert "coefficients" in receipt
    sh = NamedSharding(mesh, P(None, "x", "y"))
    s_in = jax.device_put(jnp.zeros((4, int(local.shape[1]), int(local.shape[2])), jnp.complex128), sh)
    joined = term.join(s_in, local, 1.0)
    assert joined.shape == (6, int(local.shape[1]), int(local.shape[2])) and np.isfinite(np.asarray(joined)).all()
    tab0 = jax.device_put(jnp.zeros((grid.n_2z_pad, 2, btm.N_LEFT, btm.N_ORB)), NamedSharding(mesh, P(("x", "y"), None, None, None)))
    tab1 = bto_out.add_to_table(tab0, term.grids, grid, tables, mesh)
    assert tab1.shape == tab0.shape and np.isfinite(np.asarray(tab1)).all()
    term.release()


@pytest.mark.parametrize("park_to_disk", [False, True])
@pytest.mark.parametrize("real_mode", [False, True])
def test_outside_park_restore_hermitian_and_disk_spill(park_to_disk, real_mode, cpu_mesh_2x2):
    """ARCH_B §1.2: group.outside Hermitian-packs (0.5x on 2x2), spills to disk when _park_to_disk=True, and accounts in _groups_host_bytes."""
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(77 + int(park_to_disk) * 10 + int(real_mode))
    n = 8
    raw = rng.standard_normal((3, n, n)) + (0.0 if real_mode else 1j * rng.standard_normal((3, n, n)))
    raw = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    if real_mode:
        raw = raw.real.astype(np.float64)
    sh = NamedSharding(mesh, P(None, "x", "y"))
    dev = jax.device_put(jnp.asarray(raw), sh)

    tail = SimpleNamespace(
        _park_to_disk=park_to_disk,
        _herm_pack_shape=bt._hermitian_pack_shape(n, mesh),
        _outside_store=None,
        _outside_real_store=None,
        groups=[],
    )
    g = SimpleNamespace(
        outside=[], held={}, fields=[],
    )
    tail.groups.append(g)

    entry = bt._park_outside(tail, 0, dev, real_mode, mesh, n_q=1)
    g.outside.append(entry)
    # Emulated single-process cpu_mesh_2x2 holds all 4 local shards in one process:
    # unpacked = 3 * n * n * itemsize, Hermitian-packed on B=4 = 3 * (n/2) * (n + 2) * itemsize = 0.625 * unpacked.
    unpacked_bytes = (8 if real_mode else 16) * 3 * n * n
    host_b = bt._groups_host_bytes(tail.groups)
    if park_to_disk:
        assert host_b == 0
        st = tail._outside_real_store if real_mode else tail._outside_store
        assert st is not None
        st.flush(agree=True)
    else:
        assert 0 < host_b < unpacked_bytes, (host_b, unpacked_bytes)

    restored = bt._restore_outside(tail, entry, mesh)
    np.testing.assert_allclose(np.asarray(restored), raw, atol=1e-13, rtol=1e-13)
    for attr in bt._PARK_STORE_ATTRS:
        st = getattr(tail, attr, None)
        if st is not None:
            st.release()
            setattr(tail, attr, None)


def test_exact_gates_cached_jits_spill_and_stream_dens(cpu_mesh_2x2):
    """ARCH_B §1.2: empty-band GATE, reach floor, kgrid GATE, cached shard_map jits, host/disk spill, stream_dens parity."""
    mesh = cpu_mesh_2x2

    def _make_tail(energies, occ, n_internal, *, park_to_disk=False, q_vecs=None):
        levels = SimpleNamespace(
            band_energy=np.asarray(energies, dtype=np.float64),
            occupation=np.asarray(occ, dtype=np.float64),
            n_internal=int(n_internal),
            top_ry=float(np.max(energies)),
        )
        qs = np.zeros((1, 3), dtype=np.float64) if q_vecs is None else np.asarray(q_vecs, dtype=np.float64)
        pot = SimpleNamespace(
            q=qs,
            live=np.ones((len(qs), 4), dtype=bool),
            v=np.ones((len(qs), 4), dtype=np.float64),
            g=np.zeros((len(qs), 3, 4), dtype=np.int32),
            fixed=lambda iq: True,
        )
        return SimpleNamespace(
            edge_ry=1.0, n_external=1, _park_to_disk=park_to_disk,
            crystal=SimpleNamespace(levels=levels, grid=(6, 6, 6)),
            potentials=pot,
        )

    # 1. GATE band_tail_exact_bands on missing empty or missing filled bands.
    with pytest.raises(ValueError, match="GATE band_tail_exact_bands: got: filled=2, empty=0"):
        bte.ExactProduct(_make_tail([[-1.0, -0.5]], [[1.0, 1.0]], 2), None, None, mesh, n_q=1)
    with pytest.raises(ValueError, match="GATE band_tail_exact_bands: got: filled=0, empty=2"):
        bte.ExactProduct(_make_tail([[0.5, 1.0]], [[0.0, 0.0]], 2), None, None, mesh, n_q=1)

    # 2. Single valence + single conduction band -> reach floored >= 1e-3, polynomial() finite!
    tail_1 = _make_tail([[0.0, 1.5]], [[1.0, 0.0]], 2)
    ex = bte.ExactProduct(tail_1, None, None, mesh, n_q=1)
    assert ex.reach[0] >= bte._MIN_REACH and ex.reach[1] >= bte._MIN_REACH
    poly = bte.polynomial(jnp.array([1.0, 2.0]), 0.0)
    assert poly.shape == (bte.N_POWER, 2) and np.isfinite(np.asarray(poly)).all()

    # 3. GATE band_tail_exact_kgrid when k + q misses the k-grid.
    tail_badq = _make_tail([[0.0, 1.5]], [[1.0, 0.0]], 2, q_vecs=[[0.123, 0.0, 0.0]])
    wfn_k1 = SimpleNamespace(
        box_index=lambda k="full_bz": np.array([[0, 1, 2, 3]], dtype=np.int32),
        kvecs=lambda k="full_bz": np.zeros((1, 3), dtype=np.float64),
    )
    ex_bad = bte.ExactProduct(tail_badq, wfn_k1, None, mesh, n_q=1)
    with pytest.raises(ValueError, match="GATE band_tail_exact_kgrid"):
        ex_bad.finish(None, None)

    # 4. Cached shard_map _ext_and_cast_psi_program + _ext_mu_and_cast_program parity on 2x2 mesh.
    rng = np.random.default_rng(101)
    n_k, n_b, ns, n_g, n_ext, n_mu = 4, 4, 1, 8, 2, 4
    psi_np = (rng.standard_normal((n_k, n_b, ns, n_g)) + 1j * rng.standard_normal((n_k, n_b, ns, n_g))).astype(np.complex128)
    psi_sh = jax.device_put(jnp.asarray(psi_np), NamedSharding(mesh, P(None, ("x", "y"), None, None)))
    psi_c64, ext_c64 = bte._ext_and_cast_psi_program(mesh, n_ext)(psi_sh)
    assert psi_c64.dtype == jnp.complex64 and ext_c64.dtype == jnp.complex64
    assert ext_c64.sharding.spec == P()
    np.testing.assert_allclose(np.asarray(psi_c64), psi_np.astype(np.complex64), atol=1e-6)
    np.testing.assert_allclose(np.asarray(ext_c64), psi_np[:, :n_ext].astype(np.complex64), atol=1e-6)

    at_mu_np = (rng.standard_normal((n_k, n_b, ns, n_mu)) + 1j * rng.standard_normal((n_k, n_b, ns, n_mu))).astype(np.complex128)
    at_mu_sh = jax.device_put(jnp.asarray(at_mu_np), NamedSharding(mesh, P(None, ("x", "y"), None, None)))
    at_c64, ext_mu_c64 = bte._ext_mu_and_cast_program(mesh, n_ext)(at_mu_sh)
    assert at_c64.dtype == jnp.complex64 and ext_mu_c64.dtype == jnp.complex128
    assert ext_mu_c64.sharding.spec == P(None, None, None, ("x", "y"))
    np.testing.assert_allclose(np.asarray(at_c64), at_mu_np.astype(np.complex64), atol=1e-6)
    np.testing.assert_allclose(np.asarray(ext_mu_c64), at_mu_np[:, :n_ext], atol=1e-13)

    # 5. ExactProduct.add across device, host-spill, and disk-spill tiers + release().
    from common.collectives import is_host_spill, restore_from_host
    sh_row = NamedSharding(mesh, btf._BY_ROW)
    field_np = rng.standard_normal((1, n_mu, n_g))
    dressed_np = rng.standard_normal((bte.N_MATRIX, n_mu, n_mu))
    dressed_np = 0.5 * (dressed_np + np.swapaxes(dressed_np, -1, -2))
    for tier in ("device", "host", "disk"):
        tail_t = _make_tail([[0.0, 1.5]], [[1.0, 0.0]], 2, park_to_disk=(tier == "disk"))
        ex_t = bte.ExactProduct(tail_t, None, None, mesh, n_q=1)
        f_sh = jax.device_put(jnp.asarray(field_np), sh_row)
        d_sh = jax.device_put(jnp.asarray(dressed_np), NamedSharding(mesh, btf._FACE))
        if tier == "device":
            ex_t.add(f_sh, d_sh, paired=True)
            assert ex_t.on_device and isinstance(ex_t.rows[0], jax.Array)
            got_rows = np.asarray(ex_t.rows[0])
        else:
            # Force host or disk tier by calling add with small static cap via monkeypatch-free pre-state.
            # Test both host_spill and disk QStore paths cleanly:
            if tier == "host":
                from common.collectives import spill_to_host
                x = bte._rows_program(mesh, True)(f_sh, d_sh)
                ex_t.on_device, ex_t._rows_to_disk = False, False
                ex_t.rows.append(spill_to_host(x))
                assert is_host_spill(ex_t.rows[0])
                got_rows = np.asarray(restore_from_host(ex_t.rows[0], consume=False))
            else:
                x = bte._rows_program(mesh, True)(f_sh, d_sh)
                ex_t.on_device, ex_t._rows_to_disk = False, True
                st = ex_t._get_or_alloc_rows_disk_store(True, tuple(int(d) for d in x.shape))
                st.put_device(0, x, delete=True)
                st.flush(agree=True)
                ex_t.rows.append(("real_disk", 0))
                got_rows = np.asarray(st.get_device(0, bte.N_MATRIX, copy_if_resident=True))
        assert got_rows.shape == (bte.N_MATRIX, n_mu, n_g) and got_rows.dtype == np.float32
        ex_t.release()
        assert ex_t.rows == [] and ex_t.stores == []

    # 6. _pair_program stream_dens=False vs stream_dens=True parity (ns=1 and ns=2).
    from common.fft_helpers import SphereBoxPlan
    grid_e = (6, 6, 6)
    n_ge = 16
    cells = np.arange(n_ge, dtype=np.int32)
    plan_e = SphereBoxPlan.from_box_index(cells, grid_e)
    pairs_t = ((0, 0, 0, 1.0), (1, 0, 1, 1.0), (1, 1, 2, 0.5), (2, 0, 1, 0.25), (3, 1, 2, 0.125))
    for ns_e in (1, 2):
        n_k_e, n_b_e, n_ext_e, n_q_e, b_e, n_loc_e = 4, 4, 2, 2, 1, 1
        n_w_e, n_mat_e = 2, 3
        psi_e = (rng.standard_normal((n_k_e, n_b_e, ns_e, n_ge)) + 1j * rng.standard_normal((n_k_e, n_b_e, ns_e, n_ge))).astype(np.complex64)
        ext_e = psi_e[:, :n_ext_e].copy()
        at_e = (rng.standard_normal((n_k_e, n_b_e, ns_e, n_mu)) + 1j * rng.standard_normal((n_k_e, n_b_e, ns_e, n_mu))).astype(np.complex64)
        ext_mu_e = at_e[:, :n_ext_e].astype(np.complex128)
        w_e = rng.standard_normal((n_w_e, n_k_e, n_b_e)).astype(np.float32)
        xi_e = (rng.standard_normal((n_mat_e, n_q_e, n_mu, n_ge)) + 1j * rng.standard_normal((n_mat_e, n_q_e, n_mu, n_ge))).astype(np.complex64)
        index_k = jnp.broadcast_to(jnp.asarray(plan_e.compact_box_index_np(cells), jnp.int32)[None, :], (n_k_e, n_ge))
        index_q = jnp.broadcast_to(jnp.asarray(plan_e.compact_box_index_np(cells), jnp.int32)[None, :], (n_q_e, n_ge))
        partner = jnp.broadcast_to(jnp.arange(n_ge, dtype=jnp.int32)[None, :], (n_q_e, n_ge))
        q_crys = jnp.zeros((n_q_e, 3), dtype=jnp.float32)
        target = jnp.asarray((np.arange(n_k_e)[:, None] + np.arange(n_q_e)[None, :]) % n_k_e, jnp.int32)
        shift = jnp.zeros((n_k_e, n_q_e, 3), dtype=jnp.float32)
        star = jnp.ones((n_q_e,), dtype=jnp.float32)
        live_mu = jnp.ones((n_mu,), dtype=jnp.float32)
        sh_kb = NamedSharding(mesh, P(None, ("x", "y"), None, None))
        sh_w = NamedSharding(mesh, P(None, None, ("x", "y")))
        sh_xi = NamedSharding(mesh, P(None, None, ("x", "y"), None))
        sh_emu = NamedSharding(mesh, P(None, None, None, ("x", "y")))
        rep = NamedSharding(mesh, P())
        args_pair = (
            jax.device_put(jnp.asarray(psi_e), sh_kb),
            jax.device_put(jnp.asarray(at_e), sh_kb),
            jax.device_put(jnp.asarray(w_e), sh_w),
            jax.device_put(jnp.asarray(xi_e), sh_xi),
            jax.device_put(jnp.asarray(ext_e), rep),
            jax.device_put(jnp.asarray(ext_mu_e), sh_emu),
            jax.device_put(jnp.int32(0), rep),
            jax.device_put(live_mu, rep),
            jax.device_put(index_k, rep),
            jax.device_put(index_q, rep),
            jax.device_put(partner, rep),
            jax.device_put(q_crys, rep),
            jax.device_put(target, rep),
            jax.device_put(shift, rep),
            jax.device_put(star, rep),
        )
        out_batch = np.asarray(
            bte._pair_program(mesh, plan_e, plan_e, b_e, n_loc_e, ns_e, pairs_t, n_w_e, n_mat_e, False, stream_dens=False)(*args_pair))
        out_stream = np.asarray(
            bte._pair_program(mesh, plan_e, plan_e, b_e, n_loc_e, ns_e, pairs_t, n_w_e, n_mat_e, False, stream_dens=True)(*args_pair))
        scale = max(float(np.abs(out_batch).max()), 1.0)
        np.testing.assert_allclose(out_stream, out_batch, atol=1e-5 * scale, rtol=1e-5)


def test_keep_long_small_ns_and_low_rank_no_nan_or_wipeout():
    """ARCH_B §1.2: keep_long=True handles n_s < 84, rank <= N_LONG, and zero-projector atoms with zero NaNs or wipeout."""
    rng = np.random.default_rng(123)

    # 1. n_s = 32 < N_LONG (84): long_waves uses jnp.linalg.qr (not batched_chol_qr2) -> zero NaNs!
    n_s_small, n_local, n_i, n_b = 32, 6, 4, 4
    r_small = rng.standard_normal((n_s_small, 3)) * 0.25
    phi_s = rng.standard_normal((n_local, n_s_small))
    b_s = rng.standard_normal((n_b, n_s_small))
    g_s = rng.standard_normal((2, n_i, 1, n_local)) + 1j * rng.standard_normal((2, n_i, 1, n_local))
    c_s = rng.standard_normal((4, 1, 1, n_b, n_b)) + 0j
    c_s = c_s + np.swapaxes(c_s, -1, -2)
    lw_s = np.asarray(btm.long_waves(jnp.asarray(r_small[None]), jnp.asarray(b_s[None]))[0])
    assert lw_s.shape == (n_s_small, n_s_small) and np.isfinite(lw_s).all()
    out_s = btm._atom_kernels_program(48, 4, True)(
        None, 0, 0, jnp.asarray(phi_s[None]), jnp.asarray(g_s[None]), jnp.asarray(b_s[None]),
        jnp.asarray(c_s[None]), jnp.asarray(rng.random((2, n_i))), jnp.asarray(rng.random(n_i)),
        jnp.float64(1.0), jnp.asarray(r_small[None]),
    )
    assert np.isfinite(np.asarray(out_s["basis"])).all()
    assert np.isfinite(np.asarray(out_s["kernel"])).all()
    assert np.isfinite(np.asarray(out_s["weight"])).all()
    assert float(np.sum(np.asarray(out_s["basis"]) ** 2)) > 0.5

    # 2. Rank <= N_LONG on n_s = 140: live_cols computed BEFORE clamping ev -> basis NOT wiped out!
    n_s_low, n_loc_low, n_b_low = 140, 4, 2
    r_low = rng.standard_normal((n_s_low, 3)) * 0.25
    phi_l = rng.standard_normal((n_loc_low, n_s_low))
    b_l = rng.standard_normal((n_b_low, n_s_low))
    g_l = rng.standard_normal((2, n_i, 1, n_loc_low)) + 1j * rng.standard_normal((2, n_i, 1, n_loc_low))
    c_l = rng.standard_normal((4, 1, 1, n_b_low, n_b_low)) + 0j
    c_l = c_l + np.swapaxes(c_l, -1, -2)
    out_l = btm._atom_kernels_program(120, 4, True)(
        None, 0, 0, jnp.asarray(phi_l[None]), jnp.asarray(g_l[None]), jnp.asarray(b_l[None]),
        jnp.asarray(c_l[None]), jnp.asarray(rng.random((2, n_i))), jnp.asarray(rng.random(n_i)),
        jnp.float64(1.0), jnp.asarray(r_low[None]),
    )
    basis_l = np.asarray(out_l["basis"])
    weight_l = np.asarray(out_l["weight"])
    assert np.isfinite(basis_l).all() and np.isfinite(weight_l).all()
    # Basis MUST contain all 84 long-wave vectors with non-zero weight!
    assert int(np.sum(weight_l > 0.0)) >= btm.N_LONG
    lw_l = np.asarray(btm.long_waves(jnp.asarray(r_low[None]), jnp.asarray(b_l[None]))[0])
    proj = basis_l[:, :btm.N_LONG] @ (basis_l[:, :btm.N_LONG].T @ lw_l)
    np.testing.assert_allclose(proj, lw_l, atol=1e-10)

    # 3. Local-only zero-projector atom (b == 0): zero basis, zero NaNs!
    out_z = btm._atom_kernels_program(64, 4, True)(
        None, 0, 0, jnp.asarray(phi_l[None]), jnp.asarray(g_l[None]), jnp.zeros_like(jnp.asarray(b_l[None])),
        jnp.asarray(c_l[None]), jnp.asarray(rng.random((2, n_i))), jnp.asarray(rng.random(n_i)),
        jnp.float64(1.0), jnp.asarray(r_low[None]),
    )
    assert np.isfinite(np.asarray(out_z["basis"])).all()
    assert float(np.max(np.abs(np.asarray(out_z["basis"])))) == 0.0

    # 4. Critic W2-A P1-1: smooth atom whose kernel lies strictly inside span(long_waves) (n_s > N_LONG):
    #    ev_rest_max is ~1e-16 noise -> top = max(ev_rest_max, ev[0] - 2*n_ops) keeps weight[0] = O(1),
    #    avoiding false tier saturation where all modes appear above tol^2 * weight[0]!
    n_s_sm = 160
    r_sm = rng.standard_normal((n_s_sm, 3)) * 0.25
    ones_mask = np.ones((1, n_s_sm), dtype=np.float64)
    lw_sm = np.asarray(btm.long_waves(jnp.asarray(r_sm[None]), jnp.asarray(ones_mask[None]))[0])  # (160, 84)
    # Build smooth tilde = w_env * poly(deg <= 1) and b = poly(deg <= 1) so phi = tilde / w_env
    # and ALL products phi_l * b_x have degree <= 2 <= 6 and lie strictly inside span(long_waves)!
    b_sm = np.stack([np.ones(n_s_sm), r_sm[:, 0] - 0.5 * r_sm[:, 2]], axis=0)
    w_env_sm = np.asarray(btm._envelope_weights(jnp.asarray(b_sm)))
    phi_sm = w_env_sm[None, :] * np.stack([np.ones(n_s_sm), r_sm[:, 0], r_sm[:, 1], r_sm[:, 2]], axis=0)
    g_sm = rng.standard_normal((2, n_i, 1, 4)) + 1j * rng.standard_normal((2, n_i, 1, 4))
    c_sm = rng.standard_normal((4, 1, 1, 2, 2)) + 0j
    c_sm = c_sm + np.swapaxes(c_sm, -1, -2)
    out_sm = btm._atom_kernels_program(120, 4, True)(
        None, 0, 0, jnp.asarray(phi_sm[None]), jnp.asarray(g_sm[None]), jnp.asarray(b_sm[None]),
        jnp.asarray(c_sm[None]), jnp.asarray(rng.random((2, n_i))), jnp.asarray(rng.random(n_i)),
        jnp.float64(1.0), jnp.asarray(r_sm[None]),
    )
    w_sm = np.asarray(out_sm["weight"])
    assert np.isfinite(w_sm).all()
    assert float(w_sm[0]) > 0.1, f"expected O(1) top weight, got {w_sm[0]:.3e}"
    # No spurious modes beyond N_LONG pass the 1e-5^2 threshold!
    need_sm = int(np.sum(w_sm > (1.0e-5 ** 2) * w_sm[0]))
    assert need_sm <= btm.N_LONG, (need_sm, w_sm[0], w_sm[btm.N_LONG:btm.N_LONG + 5])
    # Also confirm span(long_waves) is preserved inside the first N_LONG basis columns.
    b_sm_out = np.asarray(out_sm["basis"])
    np.testing.assert_allclose(b_sm_out[:, :btm.N_LONG] @ (b_sm_out[:, :btm.N_LONG].T @ lw_sm), lw_sm, atol=1e-10)


def test_exact_polynomial_interactions_and_result_stores_hardening(cpu_mesh_2x2):
    """Critic W2-A P0-1, P0-2, P1-3: replicated polynomial/interactions, _slice_1q_tile_program, and exact.stores waits=True."""
    from common.collectives import device_put_process_local_cached
    from gw import band_tail_algebra as alg

    mesh = cpu_mesh_2x2
    rep = NamedSharding(mesh, P())
    face = NamedSharding(mesh, P(None, "x", "y"))

    # 1. P0-1: polynomial on pure NumPy vs NamedSharding(mesh, P()) JAX array matches to < 1e-13.
    e_np = np.array([[0.5, 1.2, 2.5, 4.0]], dtype=np.float64)
    p_np = bte.polynomial(e_np, 1.7)
    assert isinstance(p_np, np.ndarray) and p_np.shape == (bte.N_POWER, 1, 4)
    e_dev = jax.device_put(jnp.asarray(e_np), rep)
    p_dev = bte.polynomial(e_dev, 1.7)
    assert isinstance(p_dev, jax.Array) and p_dev.sharding.spec == P()
    np.testing.assert_allclose(np.asarray(p_dev), p_np, rtol=1e-13, atol=1e-14)

    # 2. P0-1: interactions() runs on face_ops(mesh) using ops.col_scale without SingleDeviceSharding errors.
    rng = np.random.default_rng(2026)
    n = 4
    h_np = rng.standard_normal((1, n, n)) + 1j * rng.standard_normal((1, n, n))
    v_np = rng.standard_normal((1, n, 4)) + 1j * rng.standard_normal((1, n, 4))
    res_np = [rng.standard_normal((1, n, n)) + 1j * rng.standard_normal((1, n, n)) for _ in range(3)]
    res_np = [0.5 * (r + np.conj(np.swapaxes(r, -1, -2))) for r in res_np]
    pull_np = [rng.standard_normal((1, n, n)) + 1j * rng.standard_normal((1, n, n)) for _ in range(bte.N_POWER)]
    pull_np = [0.5 * (p + np.conj(np.swapaxes(p, -1, -2))) for p in pull_np]
    dressed, between = bte.interactions(
        alg.face_ops(mesh),
        jax.device_put(jnp.asarray(h_np), face),
        jax.device_put(jnp.asarray(v_np), face),
        e_dev,
        [jax.device_put(jnp.asarray(r), face) for r in res_np],
        (1.0, 2.5, 6.0),
        [jax.device_put(jnp.asarray(p), face) for p in pull_np],
        edge=2.0, filled=0.8, empty=1.2,
    )
    assert len(dressed) == bte.N_MATRIX and len(between) == bte.N_MATRIX
    for a, b in zip(dressed, between):
        assert np.isfinite(np.asarray(a)).all() and np.isfinite(np.asarray(b)).all()

    # 3. P0-2: _slice_1q_tile_program indexes mirror_all[iq_dev] inside shard_map with replicated cached scalars.
    n_mu, n_g = 4, 8
    rows_q = jax.device_put(jnp.asarray(rng.standard_normal((bte.N_MATRIX, n_mu, n_g)).astype(np.float32)),
                            NamedSharding(mesh, btf._BY_ROW))
    mirror_all = jax.device_put(jnp.broadcast_to(jnp.arange(n_g, dtype=jnp.int32)[None, :], (2, n_g)), rep)
    at_dev = device_put_process_local_cached(np.int32(0), rep)
    cnt_dev = device_put_process_local_cached(np.int32(0), rep)
    iq_dev = device_put_process_local_cached(np.int32(1), rep)
    sliced = bte._slice_1q_tile_program(mesh, 1, True)(rows_q, at_dev, cnt_dev, mirror_all, iq_dev)
    assert sliced.shape == (bte.N_MATRIX, 4, n_g) and sliced.dtype == jnp.complex64
    assert np.isfinite(np.asarray(sliced)).all()

    # 4. P1-3: _result_stores allocates exact_stores with waits=True (never GPU-resident even with huge device_bytes).
    residues, low, exact_st = [], [], []
    bt._result_stores(
        residues, low, n_q=2, n=8, mesh_xy=mesh, line=True,
        host_bytes=0.0, device_bytes=1e12, n_poles=3, n_low=4,
        exact_stores=exact_st, n_exact=bte.N_MATRIX,
    )
    try:
        assert len(residues) == 3 and len(low) == 4 and len(exact_st) == bte.N_MATRIX
        assert all(st.tier != "device" for st in residues)
        assert all(st.tier == "device" for st in low)
        assert all(st.tier != "device" for st in exact_st)
    finally:
        for st in (*residues, *low, *exact_st):
            st.release()


def test_stage_inventory_band_tail_five_outside_exact():
    """ARCH_B §1.3 & Critic W2-A P1-2: stage_inventory.band_tail_plan preserves 4-moment defaults and prices 5-moment, outside, and exact."""
    from dataclasses import replace as dc_replace
    from gw.stage_inventory import Deck, band_tail_plan

    base = Deck(
        nk=4, n_parent=4, nq=4, ns=1, nb=200, nb_qp=40, ng=8000,
        fft=(64, 64, 64), nmu=2000, kgrid=(2, 2, 1), band_tail_sets=2,
    )
    est4 = band_tail_plan(base, 4, budget_bytes=32e9, host_budget_bytes=64e9)
    est4_explicit = band_tail_plan(
        dc_replace(base, band_tail_moments=4, band_tail_outside=False, band_tail_exact=False),
        4, budget_bytes=32e9, host_budget_bytes=64e9,
    )
    assert est4 == est4_explicit

    est5 = band_tail_plan(
        dc_replace(base, band_tail_moments=5), 4, budget_bytes=32e9, host_budget_bytes=64e9,
    )
    assert est5["s1_hbm_bytes"] > est4["s1_hbm_bytes"]
    assert est5["s2_hbm_bytes"] > est4["s2_hbm_bytes"]
    assert est5["n_held"] > est4["n_held"]
    assert est5["host_bytes"] >= est4["host_bytes"]

    est_out = band_tail_plan(
        dc_replace(base, band_tail_outside=True), 4, budget_bytes=32e9, host_budget_bytes=64e9,
    )
    assert est_out["s1_hbm_bytes"] > est4["s1_hbm_bytes"]
    assert est_out["s2_hbm_bytes"] > est4["s2_hbm_bytes"]
    # outside_s1_hbm is in s1_closure, NOT s1_orbitals!
    assert est_out["s1_orbitals_hbm_bytes"] == est4["s1_orbitals_hbm_bytes"]
    assert est_out["n_held"] > est4["n_held"]
    assert est_out["park_bytes"] > est4["park_bytes"]

    est_ex = band_tail_plan(
        dc_replace(base, band_tail_exact=True), 4, budget_bytes=32e9, host_budget_bytes=64e9,
    )
    assert est_ex["s2_hbm_bytes"] > est4["s2_hbm_bytes"]
    assert est_ex["s2_host_bytes"] + est_ex["disk_bytes"] > est4["s2_host_bytes"] + est4["disk_bytes"]
    # Critic W2-A P1-2: exact_finish_hbm scales with full-BZ d.nk (not reduced d.n_parent)!
    est_ex_sym = band_tail_plan(
        dc_replace(base, nk=8, n_parent=2, band_tail_exact=True),
        4, budget_bytes=32e9, host_budget_bytes=64e9,
    )
    est_ex_small = band_tail_plan(
        dc_replace(base, nk=2, n_parent=2, band_tail_exact=True),
        4, budget_bytes=32e9, host_budget_bytes=64e9,
    )
    assert est_ex_sym["s2_hbm_bytes"] > est_ex_small["s2_hbm_bytes"]


def test_stack_settle_releases_held_chunks_incrementally(monkeypatch):
    """Critic S2-3 P2-7: Stack.settle releases each held chunk as soon as its last target consumes it."""
    from lxkit import memory
    from gw.forces.preparation import Stack

    events = []

    class _FakeHeld:
        def __init__(self, idx, n):
            self.idx = idx
            self.n = n
            self._packed = False
            self._pack_shape = None
            self.released = False

        def get(self, r, rows):
            events.append(("get", self.idx, r))
            return jnp.zeros((1, 2, 2))

        def release(self):
            assert not self.released
            self.released = True
            events.append(("release", self.idx))

    class _FakeStack:
        def __init__(self, waiting):
            self.waiting = waiting
            self._packed = False
            self._pack_shape = None
            self.prep = SimpleNamespace(matrix=lambda rows: 100.0)

        def _add_now(self, weights, rows, batch):
            events.append(("add", len(batch)))

    # Force most = 1 (room = 100.0 -> max(1, int(0.8 * 100 / 100) - 2) = 1) so chunks flush one by one.
    monkeypatch.setattr(memory, "room_or_none", lambda bucketed=True: 100.0)
    h0, h1, h2 = _FakeHeld(0, 1), _FakeHeld(1, 2), _FakeHeld(2, 1)
    fake = _FakeStack([
        (np.ones((1, 2)), range(0, 1), h0),
        (np.ones((2, 2)), range(0, 1), h1),
        (np.ones((1, 2)), range(0, 1), h2),
    ])
    Stack.settle(fake)
    assert fake.waiting == []
    assert h0.released and h1.released and h2.released
    # h0 MUST be released BEFORE h1 is read, and h1 BEFORE h2 is read!
    assert events.index(("release", 0)) < events.index(("get", 1, 0)), events
    assert events.index(("release", 1)) < events.index(("get", 2, 0)), events


def test_fifth_nondivisible_r_gram_tile_and_stored_moment_q_batching(cpu_mesh_2x2, monkeypatch):
    """Non-divisible ``_R_GRAM_BLK`` matches full-grid Gram to < 1e-13, and ``stored_moment`` batches q + packs m=4."""
    mesh = cpu_mesh_2x2
    toy = toys._toy(1)
    blocks, ham, g_grid, g_tables, weights, n_k_raw = _fake_blocks(toy, mesh, ns=1, n_sets=2)

    # 1. Non-divisible r_blk (13 does not divide N3 = 12^3 or 6*6*6) parity on Regime A, Regime B, and state_values.
    ref_a = fifth.orbital_tables(blocks, weights, ham, g_grid, g_tables, n_k=n_k_raw, acc_cap_bytes=1 << 30)
    ref_b = fifth.orbital_tables(blocks, weights, ham, g_grid, g_tables, n_k=n_k_raw, acc_cap_bytes=4096)
    rng = np.random.default_rng(314)
    raw_g = jax.device_put(
        jnp.asarray(rng.standard_normal((g_grid.n_2z_pad, fifth.N_TABLE + btm.N_LEFT * fifth.N_FUNC))),
        NamedSharding(mesh, btf._G_SHARD))
    crystal = SimpleNamespace(blocks=blocks, hamiltonian=ham)
    ref_v = fifth.state_values(crystal, raw_g, g_grid, g_tables, len(toy.f), mesh, stream_cap_bytes=1 << 30)
    with monkeypatch.context() as mp:
        mp.setattr(fifth, "_R_GRAM_BLK", 13)
        fifth._table_program.cache_clear()
        fifth._table_g_program.cache_clear()
        fifth._values_program.cache_clear()
        got_a = fifth.orbital_tables(blocks, weights, ham, g_grid, g_tables, n_k=n_k_raw, acc_cap_bytes=1 << 30)
        got_b = fifth.orbital_tables(blocks, weights, ham, g_grid, g_tables, n_k=n_k_raw, acc_cap_bytes=4096)
        got_v = fifth.state_values(crystal, raw_g, g_grid, g_tables, len(toy.f), mesh, stream_cap_bytes=1 << 30)
    fifth._table_program.cache_clear()
    fifth._table_g_program.cache_clear()
    fifth._values_program.cache_clear()
    for got, ref in ((np.asarray(got_a), np.asarray(ref_a)), (np.asarray(got_b), np.asarray(ref_b)), (got_v, ref_v)):
        np.testing.assert_allclose(got, ref, atol=1e-13 * max(float(np.abs(ref).max()), 1.0))

    # 2. stored_moment q-batching & packed m=4 (3 calls per batch instead of 4 * n_q) + exact value parity.
    from gw import _bank_moments as bm
    from gw import _bank_quadrature as bq
    from gw import response_bank as rb
    n_q, n_k_m, nb, n_mu = 3, 2, 4, 4
    e_full = rng.uniform(-1.0, 2.0, (n_k_m, nb))
    f_occ = np.array([[1.0, 1.0, 0.0, 0.0]] * n_k_m)
    u_occ = 1.0 - f_occ
    win = np.array([[0.5, 0.5, 0.5, 0.0]] * n_k_m)
    q_weights = rng.uniform(0.5, 1.5, n_q)
    calls = []
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))

    def _fake_products(_wfns, _meta, left, right, *, waves, mesh_xy, q_ids, execute):
        calls.append(tuple(q_ids))
        # Deterministic synthetic bilinear form in (left, right) per q: sum_{k,i,a} left[s,k,i] right[s,k,a] * q_w * I
        out = np.zeros((4, len(q_ids), n_mu, n_mu), dtype=np.complex128)
        for qi, qid in enumerate(q_ids):
            val = np.einsum("ski,ska->s", left, right) * q_weights[qid]
            out[:, qi] = val[:, None, None] * np.eye(n_mu)[None]
        return jax.device_put(jnp.asarray(out), face4)

    placed = {}

    class _FakeStore:
        is_resident = True

        def put_device(self, start, arr, delete=False):
            arr_np = np.asarray(arr)
            for j in range(arr_np.shape[0]):
                placed[start + j] = arr_np[j].copy()

        def flush(self, agree=True):
            pass

        def release(self):
            pass

    meta_m = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=n_mu))
    levels_m = SimpleNamespace(band_energy=e_full, window=win, n_internal=3)
    with monkeypatch.context() as mp:
        mp.setattr(bm, "stored_band_products", _fake_products)
        mp.setattr(bq, "response_weights", lambda _w, _m: (e_full, f_occ, u_occ, 0.2, None))
        mp.setattr(rb, "_bank_execution", lambda *_a, **_k: None)
        fifth.stored_moment(None, meta_m, None, levels_m, (0, 1, 2), mesh, store=_FakeStore(),
                            available_device_bytes=1e12)
    # All 3 q-points batched into 1 batch -> exactly 3 calls (1 packed m=4 + 2 sets m=0..3), NOT 4 * 3 = 12!
    assert calls == [(0, 1, 2), (0, 1, 2), (0, 1, 2)], calls
    e_rel = e_full - 0.2
    for s_i, (first_w, final_w) in enumerate((
        (f_occ, np.ones_like(f_occ)),
        (win, np.broadcast_to((np.arange(nb) < 3) * 1.0, e_full.shape)),
    )):
        for qi in range(n_q):
            want = np.sum(first_w[:, :, None] * final_w[:, None, :] * (e_rel[:, None, :] - e_rel[:, :, None]) ** 4) * q_weights[qi]
            np.testing.assert_allclose(placed[s_i * n_q + qi], want * np.eye(n_mu), atol=1e-12)


def test_exact_product_caches_partner_during_add(cpu_mesh_2x2):
    """``ExactProduct.add(..., partner=...)`` caches ``waves.partner`` so ``finish()`` skips ``fields.waves(iq)``."""
    mesh = cpu_mesh_2x2
    n_mu, n_g = 4, 6
    waves_calls = []

    def _boom_waves(iq):
        waves_calls.append(iq)
        raise AssertionError("fields.waves() must not be called when partner was cached in add()")

    levels = SimpleNamespace(
        band_energy=np.array([[0.0, 1.5]], dtype=np.float64),
        occupation=np.array([[1.0, 0.0]], dtype=np.float64),
        n_internal=2, top_ry=0.0,
    )
    pot = SimpleNamespace(
        q=np.zeros((1, 3), dtype=np.float64),
        live=np.ones((1, n_g), dtype=bool),
        v=np.ones((1, n_g), dtype=np.float64),
        g=np.zeros((1, 3, n_g), dtype=np.int32),
        fixed=lambda iq: True,
        waves=_boom_waves,
    )
    tail = SimpleNamespace(edge_ry=1.0, n_external=1, _park_to_disk=False,
                           crystal=SimpleNamespace(levels=levels, grid=(6, 6, 6)), potentials=pot)
    ex = bte.ExactProduct(tail, None, None, mesh, n_q=1)
    rng = np.random.default_rng(9)
    f_sh = jax.device_put(jnp.asarray(rng.standard_normal((1, n_mu, n_g))), NamedSharding(mesh, btf._BY_ROW))
    d_sh = jax.device_put(jnp.asarray(rng.standard_normal((bte.N_MATRIX, n_mu, n_mu))), NamedSharding(mesh, btf._FACE))
    partner = np.array([0, 2, 1, 4, 3, 5], dtype=np.int32)
    ex.add(f_sh, d_sh, paired=True, partner=partner)
    assert len(ex.partners) == 1
    np.testing.assert_array_equal(ex.partners[0], partner)
    assert waves_calls == []
    ex.release()
    assert ex.partners == []

