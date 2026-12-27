"""``gw.band_tail_moments`` against brute force on a toy crystal.

Brute force applies ``H - eps`` to ``F psi`` on the FFT grid, state by state.  The
crystal has no inversion centre, two atoms with s and p projectors, complex Bloch
states at +k and -k (time reversal is what makes the tables real) and fractional
occupations.
"""
import copy
import functools
import itertools

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from common.fft_helpers import SphereBoxPlan                     # noqa: E402
from gw import band_tail_fields as btf                           # noqa: E402
from gw import band_tail_moments as btm                          # noqa: E402

N = 16
AVEC = np.array([[8.0, 0.0, 0.0], [1.0, 8.4, 0.0], [0.0, 0.7, 7.8]])
CART = 2 * np.pi * np.linalg.inv(AVEC).T                          # K_cart = K_crys @ CART
FREQ = np.fft.fftfreq(N, 1.0 / N)
G_BOX = np.stack(np.meshgrid(FREQ, FREQ, FREQ, indexing="ij"))
X_BOX = np.stack(np.meshgrid(*[np.arange(N) / N] * 3, indexing="ij"))
TAU = np.array([[0.15, 0.3, 0.45], [0.62, 0.7, 0.1]])
WIDTH = 0.7                                                        # bohr: 1e-5 at 3.3 bohr, 1e-5 at the box edge


def _fft(x):
    return np.fft.fftn(x, axes=(-3, -2, -1)) / N**3


def _ifft(x):
    return np.fft.ifftn(x, axes=(-3, -2, -1)) * N**3


def _cart(k):
    return np.einsum("cxyz,cd->dxyz", G_BOX + np.asarray(k)[:, None, None, None], CART)


def _potential(rng):
    v = np.zeros((N,) * 3)
    for m in itertools.product((-1, 0, 1), repeat=3):
        if any(m):
            v += 0.12 * rng.normal() * np.cos(
                2 * np.pi * np.einsum("c,cxyz->xyz", m, X_BOX) + rng.uniform(0, 6.28))
    return v


def _beta_g(k, atom):
    """s and p Gaussians at ``tau`` as plane-wave coefficients on the box."""
    kc = _cart(k)
    w = 9.0 * np.exp(-0.5 * WIDTH**2 * (kc**2).sum(0)) * np.exp(
        -2j * np.pi * np.einsum("cxyz,c->xyz", G_BOX + np.asarray(k)[:, None, None, None], TAU[atom]))
    w = w * np.all(np.abs(G_BOX) < N // 2, axis=0)                 # band limited, as a sphere cut is
    return np.stack([w, *(1j * kc[a] * WIDTH * w for a in range(3))]) / np.sqrt(abs(np.linalg.det(AVEC)))


def _coupling(atom, ns, rng):
    d = np.diag([0.9, -0.5, -0.5, -0.5]) if atom == 0 else np.diag([-0.7, 0.45, 0.45, 0.45])
    e = np.einsum("ab,xy->abxy", np.eye(ns), d).astype(complex)
    if ns == 2:                                                    # l.sigma in the p shell
        eps = np.zeros((3, 3, 3))
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
        sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
        e[:, :, 1:, 1:] += 0.2 * np.einsum("cab,cxy->abxy", sig, -1j * eps)
    return e


class Toy:
    def __init__(self, ns=1, seed=4):
        rng = np.random.default_rng(seed)
        self.ns, self.v = ns, _potential(rng)
        self.e = [_coupling(a, ns, rng) for a in range(2)]
        self.kpts = [np.array([0.13, -0.21, 0.07]), np.array([-0.13, 0.21, -0.07])]
        self.f = np.array([1.0, 0.7, 0.35] if ns == 1 else [1.0, 1.0, 0.6, 0.6])
        self.states = [self._solve(k) for k in self.kpts]

    def apply(self, u, k, eps):
        """``(H - eps) u`` for periodic parts ``(ns, box)`` at crystal momentum k."""
        t = (_cart(k)**2).sum(0)
        out = _ifft(t * _fft(u)) + (self.v - eps) * u
        for a in range(2):
            b = _beta_g(k, a)
            c = np.einsum("bxyz,sxyz->bs", b.conj(), _fft(u))
            out = out + _ifft(np.einsum("stbc,ct,bxyz->sxyz", self.e[a], c, b))
        return out

    def _solve(self, k):
        """Lowest eigenstates of the Hamiltonian on the full FFT grid.

        A plane-wave sphere would not do: the sum rule for a constant potential needs
        ``(H - eps) psi = 0`` at every grid point."""
        from scipy.sparse.linalg import LinearOperator, eigsh
        shape, n = (self.ns, N, N, N), len(self.f)
        h = LinearOperator((self.ns * N**3,) * 2, dtype=complex, matvec=lambda x: _fft(
            self.apply(_ifft(x.reshape(shape)), k, 0.0)).ravel())
        v0 = (np.random.default_rng(1).standard_normal(shape) / (1 + (_cart(k)**2).sum(0))**2).ravel()
        w, u = eigsh(h, k=n + 1, which="SA", tol=1e-13, v0=v0 + 0j, ncv=60)
        c = u[:, np.argsort(w)[:n]].T.reshape(n, self.ns, N**3)
        return k, G_BOX.reshape(3, -1).T.astype(int), c, self.f, np.sort(w)[:n]

    def periodic(self, g, c):
        box = np.zeros((*c.shape[:-1], N, N, N), complex)
        box[..., g[:, 0] % N, g[:, 1] % N, g[:, 2] % N] = c
        return _ifft(box)

    def in_sphere(self, cut):
        """The same crystal with orbitals from the plane waves ``|k+G|^2 < cut`` only."""
        new = copy.copy(self)
        new.states = []
        for k in self.kpts:
            inside = ((_cart(k)**2).sum(0) < cut).ravel()
            g = G_BOX.reshape(3, -1).T[inside].astype(int)
            n = len(g) * self.ns
            basis = np.zeros((n, self.ns, N**3), complex)
            basis[np.arange(n), np.repeat(np.arange(self.ns), len(g)),
                  np.tile(np.flatnonzero(inside), self.ns)] = 1.0
            h = np.stack([_fft(self.apply(_ifft(b.reshape(self.ns, N, N, N)), k, 0.0)).reshape(
                self.ns, -1)[:, inside].ravel() for b in basis])
            w, u = np.linalg.eigh(0.5 * (h.T + h.conj()))
            c = u[:, :len(self.f)].T.reshape(len(self.f), self.ns, len(g))
            new.states.append((k, g, c, self.f, w[:len(self.f)]))
        return new

    def brute(self, fields, q, *, eigenstates=False):
        """The moments; ``eigenstates``: with ``[H, F] psi`` for ``(H - eps) F psi``."""
        out = np.zeros((4, len(fields), len(fields)), complex)
        for k, g, c, f, eps in self.states:
            u = self.periodic(g, c)
            for i in range(len(f)):
                x = [np.stack([fr * u[i] for fr in fields])]
                left = self.apply(u[i], k, eps[i]) if eigenstates else 0.0 * u[i]
                x.append(np.stack([self.apply(y, k + q, eps[i]) - fr * left
                                   for y, fr in zip(x[0], fields)]))
                x.append(np.stack([self.apply(y, k + q, eps[i]) for y in x[1]]))
                for m, (p, r) in enumerate(((0, 0), (0, 1), (1, 1), (1, 2))):
                    out[m] += f[i] * np.einsum("msxyz,nsxyz->mn", x[p].conj(), x[r]) / N**3
        return out / len(self.states)


_toy = functools.lru_cache(maxsize=None)(Toy)


def _fields(rng, q, n=5):
    kc = (_cart(q)**2).sum(0)
    sel = np.argwhere(kc < 7.0)
    g = FREQ[sel].astype(int)
    coef = (rng.standard_normal((n, len(g))) + 1j * rng.standard_normal((n, len(g)))) / (1 + kc[tuple(sel.T)])
    box = np.zeros((n, N, N, N), complex)
    box[:, sel[:, 0], sel[:, 1], sel[:, 2]] = coef
    return g, coef, _ifft(box)


E_REF = 0.1
LONG_WAVES = 4.0                                                   # 1/bohr; the box reaches 6


GRID = (N,) * 3
G_CART = jnp.asarray(btm.box_momenta(GRID, CART))


def _hamiltonian(toy, radius=3.3, nonlocal_part=True):
    """The toy's Hamiltonian, its projectors on spheres of FFT grid points."""
    points = [btm.sphere_points(TAU[a], radius, GRID, AVEC) for a in range(2)]
    n_s = max(len(x[0]) for x in points)
    index, position = np.zeros((2, n_s), np.int32), np.zeros((2, n_s, 3))
    beta = np.zeros((2, 4, n_s))
    for a, (idx, pos) in enumerate(points):
        index[a, :len(idx)], position[a, :len(idx)] = idx, pos
        beta[a, :, :len(idx)] = _ifft(_beta_g(np.zeros(3), a)).reshape(4, -1)[:, idx].real
    cover = btm.cover_table(index, [len(x[0]) for x in points], N**3)
    projectors = btm.Projectors(*(jnp.asarray(x) for x in (
        index, position, beta, np.stack(toy.e), cover))) if nonlocal_part else None
    return btm.Hamiltonian(G_CART, jnp.asarray(CART),
                           jnp.asarray(toy.v), projectors), points


def _functions(toy, ham):
    """:func:`btm.orbital_functions` k by k."""
    for k, g, c, _, eps in toy.states:
        index = np.ravel_multi_index(tuple((g % N).T), GRID)
        yield btm.orbital_functions(jnp.asarray(c), jnp.asarray(index), jnp.asarray(k),
                                    jnp.asarray(eps), ham)


def _averages(toy, sets, radius=3.3, nonlocal_part=True):
    """Tables, atoms and kernels of the orbital sets ``(set, k, n)``, as the driver builds them."""
    ham, points = _hamiltonian(toy, radius, nonlocal_part)
    weights = np.asarray(sets, float) / len(toy.states)
    theta = jnp.zeros((len(weights), btm.N_LEFT, btm.N_ORB, N**3))
    spill, u = jnp.zeros(len(weights)), []
    for k, g in enumerate(_functions(toy, ham)):
        theta, spill = btm.add_tables(theta, spill, g, jnp.asarray(weights[:, k]))
        if nonlocal_part:
            u.append(np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index]))
    if not nonlocal_part:
        return theta, spill, None, [None] * len(weights), None, ham
    u = np.moveaxis(np.concatenate(u, axis=1), 3, 0)
    atoms = []
    for a, (idx, pos) in enumerate(points):
        # The kernels want functions normalized like u: mean |u|^2 = 1.
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        atoms.append((a, idx, pos, b, c))
        u[a, ..., len(idx):] = 0.0
    n = len(toy.f)
    orbitals = (np.array(toy.kpts), np.repeat(np.arange(len(toy.kpts)), n),
                np.concatenate([st[4] for st in toy.states]), u)
    basis, kernels, states, left_out = btm.sphere_kernels(
        orbitals, atoms, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=u.shape[-1],
        weights=weights.reshape(len(weights), -1))
    assert left_out < 1e-6
    on_grid = btf.Atoms(*(jnp.asarray(x) for x in (basis.index, basis.position, basis.basis)),
                        ham.projectors.cover)
    return theta, spill, on_grid, [jnp.asarray(k) for k in kernels], states, ham


def _padded(g, coef, q, atoms, pad=7):
    """Pad the G list as the zeta sphere does: zero coefficients behind the real ones."""
    plan = SphereBoxPlan.from_gvecs(g[:, 0], g[:, 1], g[:, 2], GRID)
    live = np.arange(len(g) + pad) < len(g)
    waves, paired = btf.make_waves(
        q, np.concatenate([g, np.full((pad, 3), 10**6)]), live, cart=CART, plan=plan,
        position=None if atoms is None else atoms.position)
    return jnp.asarray(np.pad(coef, ((0, 0), (0, pad)))), jax.tree.map(jnp.asarray, waves), paired, plan


def _closure(toy, g, coef, q, *, f=None, nonlocal_part=True, radius=3.3, sum_rule=True):
    f = np.broadcast_to(toy.f if f is None else f, (len(toy.kpts), len(toy.f)))
    # A second set rides along: the basis must serve both.
    theta, _, atoms, kernels, _, _ = _averages(toy, np.stack([f, np.ones_like(f)]), radius,
                                               nonlocal_part)
    coef, waves, _, plan = _padded(g, coef, q, atoms)
    sets = [btf.OrbitalSet(t, btf.constant_field_rows(
        t, k, atoms, G_CART, grid=GRID, long_waves=LONG_WAVES) * (1.0 if sum_rule else 0.0), k)
        for t, k in zip(theta, kernels)]
    right = btf.right_factors(coef, waves, sets, atoms, plan)
    return np.asarray(jnp.einsum("mx,knx->kmn", jnp.conj(coef), right[0]))


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("q", [(0.31, -0.12, 0.22), (0.0, 0.0, 0.0)])
def test_closure_moments_match_brute_force(ns, q):
    toy, q = _toy(ns), np.asarray(q)
    g, coef, fields = _fields(np.random.default_rng(7), q)
    ref = toy.brute(fields, q)
    got = _closure(toy, g, coef, q)
    err = [np.linalg.norm(got[m] - ref[m]) / np.linalg.norm(ref[m]) for m in range(4)]
    assert err[0] < 1e-12
    assert max(err[1:]) < 2e-4, err                               # sphere of 3.3 bohr
    # Control: without the nonlocal kernels the moments must be visibly wrong.
    bare = _closure(toy, g, coef, q, nonlocal_part=False, sum_rule=False)
    off = [np.linalg.norm(bare[m] - ref[m]) / np.linalg.norm(ref[m]) for m in range(1, 4)]
    assert min(off) > 50 * max(err[1:]), (off, err)


def test_a_constant_potential_does_nothing():
    """``M_1 .. M_3`` of a nearly constant field are tiny, and stay so with cut spheres.

    At small q such a field has amplitude 1/q; without the sum rule the error of a sphere
    that is too small would exceed the moments themselves."""
    toy, q = _toy(1), np.array([0.02, 0.01, -0.015])
    rng = np.random.default_rng(3)
    g, coef, _ = _fields(rng, q)
    coef = 0.02 * coef
    coef[0], coef[0, np.flatnonzero((g == 0).all(axis=1))] = 0.0, 1.0           # e^{iqr}
    box = np.zeros((len(coef), N, N, N), complex)
    box[:, g[:, 0] % N, g[:, 1] % N, g[:, 2] % N] = coef
    ref = toy.brute(_ifft(box), q)
    small = _closure(toy, g, coef, q, radius=2.2)
    without = _closure(toy, g, coef, q, radius=2.2, sum_rule=False)
    for m in (2, 3):
        good, bad = (abs(x[m, 0, 0] - ref[m, 0, 0]) / abs(ref[m, 0, 0]) for x in (small, without))
        assert good < 0.1 * bad, (m, good, bad)
        row = [np.linalg.norm(x[m, 0] - ref[m, 0]) / np.linalg.norm(ref[m, 0]) for x in (small, without)]
        assert row[0] < 0.2 * row[1], (m, row)
    np.testing.assert_allclose(small[0], ref[0], atol=1e-10)


def _real_fields(rng, q, n=6):
    """Fields that are real functions of r: possible where q and -q differ by a G."""
    g, coef, _ = _fields(rng, q, n)
    slot = {tuple(x): i for i, x in enumerate(g)}
    partner = np.array([slot[tuple(-x - np.rint(2 * np.asarray(q)).astype(int))] for x in g])
    coef = 0.5 * (coef + coef[:, partner].conj())
    return g, coef


@pytest.mark.parametrize("q", [(0.0, 0.0, 0.0), (0.5, 0.0, -0.5)])
def test_two_real_fields_share_one_transform(q):
    """At q = -q pairs of fields give the same moments, as real numbers, and the same pull."""
    toy, q, rng = _toy(1), np.asarray(q), np.random.default_rng(17)
    f = np.broadcast_to(toy.f, (2, len(toy.f)))
    theta, _, atoms, kernels, _, _ = _averages(toy, f[None])
    g, coef = _real_fields(rng, q)
    coef, waves, paired, plan = _padded(g, coef, q, atoms)
    assert paired
    sets = [btf.OrbitalSet(theta[0], jnp.zeros((3, N**3)), kernels[0])]
    want = jnp.einsum("mx,knx->kmn", jnp.conj(coef), btf.right_factors(coef, waves, sets, atoms, plan)[0])
    pairs = btf.right_factors(btf._pair(coef), waves, sets, atoms, plan)[0]
    got = jnp.einsum("mx,knx->kmn", btf.real_rows(coef), btf._unpair(pairs, waves.partner))
    assert got.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-10 * np.abs(want).max())
    s = rng.standard_normal((4, len(coef), len(coef)))
    s = jnp.asarray(s + np.swapaxes(s, -1, -2))
    full = btf.pull_block(btf.empty_pull(N**3, atoms), s @ coef, coef, waves, atoms, plan)
    half = btf.pull_block(btf.empty_pull(N**3, atoms), btf._pair_real(
        s @ btf.real_rows(coef), waves.partner), btf._pair(coef), waves, atoms, plan)
    for a, b in zip(jax.tree.leaves(full), jax.tree.leaves(half)):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), atol=1e-10 * np.abs(a).max())


@pytest.mark.parametrize("ns", [1, 2])
def test_single_states_from_the_transposed_closure(ns):
    """``sum_kappa Tr[S_kappa M_kappa]`` and its slope for every orbital by itself."""
    toy, q = _toy(ns).in_sphere(3.0), np.array([0.31, -0.12, 0.22])
    rng = np.random.default_rng(11)
    g, coef, fields = _fields(rng, q)
    m = len(fields)
    s = rng.standard_normal((4, m, m)) + 1j * rng.standard_normal((4, m, m))
    s = s + np.conj(np.swapaxes(s, -1, -2))
    s *= np.array([1.0, 0.3, 0.05, 0.01])[:, None, None]
    both = np.stack([s, np.stack([(k + 1) * s[k + 1] if k < 3 else 0 * s[0] for k in range(4)])])
    n, ref = len(toy.f), np.zeros((2, len(toy.f)))
    for i in range(n):
        alone = copy.copy(toy)
        alone.states = [(*st[:3], (np.arange(n) == i) * 1.0, st[4]) for st in toy.states]
        ref[:, i] = np.einsum("ekvm,kmv->e", both, alone.brute(fields, q, eigenstates=True)).real
    sets = np.stack([np.broadcast_to(toy.f, (2, n)), np.ones((2, n))])
    _, _, atoms, _, states, ham = _averages(toy, sets)
    coef, waves, _, plan = _padded(g, coef, q, atoms)

    def pull(matrices):
        y = jnp.einsum("kvm,mx->kvx", jnp.conj(jnp.asarray(matrices)), coef)
        return btf.pulled_tables(btf.pull_block(btf.empty_pull(N**3, atoms), y, coef, waves,
                                                atoms, plan))
    pulled = pull(both[0])
    # The slope comes out of the same accumulators; made by itself it is the same.
    for a, b in zip(pulled, pull(both[1])):
        np.testing.assert_allclose(np.asarray(a[1]), np.asarray(b[0]), atol=1e-11 * np.abs(b[0]).max())
    table, kernel = btf.fold_constant(*pulled, atoms, G_CART, grid=GRID, long_waves=LONG_WAVES)
    got = np.stack([np.asarray(btm.table_values(table, x)) for x in _functions(toy, ham)], axis=1)
    local = got.mean(axis=1)
    got = got + btm.atom_state_values(kernel, states).reshape(got.shape)
    # The tables hold the time-reversal average, i.e. the mean over k and -k.
    err = np.abs(got.mean(axis=1) - ref).max(axis=1) / np.abs(ref).max(axis=1)
    assert err.max() < 1e-3, (err, got.mean(axis=1), ref)
    # Control: the nonlocal part is needed.
    assert np.abs(local - ref).max() / np.abs(ref).max() > 50 * err.max()


@pytest.mark.parametrize("ns", [1, 2])
def test_orbitals_of_a_small_sphere_count_as_eigenstates(ns):
    """Orbitals in a finite plane-wave sphere leave ``(H - eps) psi = r`` beyond it.

    GaAs at 40 Ry has r = 2 Ry for the 3d shell.  ``r`` is no transition: the moments must
    be those of ``[H, F] psi``.  Then a constant potential does nothing, and M_2 is a
    Gram matrix, whatever the cutoff."""
    toy, q = _toy(ns).in_sphere(3.0), np.array([0.31, -0.12, 0.22])
    g, coef, fields = _fields(np.random.default_rng(7), q)
    ref = toy.brute(fields, q, eigenstates=True)
    got = _closure(toy, g, coef, q, sum_rule=False)
    err = [np.linalg.norm(got[m] - ref[m]) / np.linalg.norm(ref[m]) for m in range(4)]
    assert max(err) < 1e-3, err
    raw = toy.brute(fields, q)                                      # control: r matters here
    assert min(np.linalg.norm(raw[m] - ref[m]) / np.linalg.norm(ref[m]) for m in (1, 2, 3)) > 10 * max(err)
    f = np.broadcast_to(toy.f, (2, len(toy.f)))
    _, spill, *_ = _averages(toy, f[None])
    want = sum(f * np.sum(np.abs(toy.apply(u, k, e))**2) / N**3 for k, gk, c, fs, es in toy.states
               for f, e, u in zip(fs, es, toy.periodic(gk, c))) / 2
    assert abs(float(spill[0]) - want) < 1e-3 * want


def test_overlapping_spheres_add_up_on_the_grid():
    """The gather table that replaces a scatter-add, spheres of different length included."""
    rng = np.random.default_rng(0)
    index, counts = rng.integers(0, 20, (3, 9)), np.array([9, 4, 7])
    values = rng.standard_normal((2, 3, 9))
    want = np.zeros((2, 20))
    for a, n in enumerate(counts):
        for s in range(n):
            want[:, index[a, s]] += values[:, a, s]
    got = btm.spread(jnp.asarray(values), jnp.asarray(btm.cover_table(index, counts, 20)))
    np.testing.assert_allclose(np.asarray(got), want, atol=1e-13)


def test_streamed_sphere_kernels_parity_mp_weights_p_invariance_and_nan_refusal(monkeypatch):
    """P0-1 & P0-7: streamed chunks match single-chunk, MP negative weights, P-invariance, NaN & cap gates."""
    import distrib_la
    import runtime.tiles as tiles

    toy = _toy(1)
    ham, points = _hamiltonian(toy, 3.3, True)
    n = len(toy.f)
    weights = np.broadcast_to(toy.f, (2, n)).reshape(1, -1) / len(toy.states)
    u_list = [np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index])
              for g in _functions(toy, ham)]
    u = np.moveaxis(np.concatenate(u_list, axis=1), 3, 0)
    atoms = []
    for a, (idx, pos) in enumerate(points):
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        atoms.append((a, idx, pos, b, c))
        u[a, ..., len(idx):] = 0.0
    k_of = np.repeat(np.arange(len(toy.kpts)), n)
    band_of = np.tile(np.arange(n), len(toy.kpts))
    eps = np.concatenate([st[4] for st in toy.states])
    orbitals = (np.array(toy.kpts), k_of, eps, u)
    n_s = u.shape[-1]

    # Single-chunk reference.
    b_ref, k_ref, _, lo_ref = btm.sphere_kernels(
        orbitals, atoms, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
        weights=weights, band_of=band_of)
    assert lo_ref < 1e-6

    # Multi-chunk streamed (force block = 2 via tiny PJRT_DOUBLE_BUF_BYTES) + extra P-dependent padding.
    pad_u = np.pad(u, ((0, 0), (0, 0), (0, 3), (0, 0), (0, 0)))
    pad_orb = (np.array(toy.kpts), np.pad(k_of, (0, 3)), np.pad(eps, (0, 3)), pad_u)
    pad_w = np.pad(weights, ((0, 0), (0, 3)))
    pad_band = np.pad(band_of, (0, 3), constant_values=-1)
    with monkeypatch.context() as mp:
        mp.setattr(tiles, "PJRT_DOUBLE_BUF_BYTES", 16 * 2 * 1 * n_s * 2)  # block = 2
        b_str, k_str, _, lo_str = btm.sphere_kernels(
            pad_orb, atoms, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
            weights=pad_w, band_of=pad_band)
    assert lo_str < 1e-6
    # Operator reconstruction B K B^T must match to high precision (block/P invariant).
    for a in range(2):
        for kappa in range(3):
            m_ref = b_ref.basis[a] @ k_ref[0, kappa, a] @ b_ref.basis[a].T
            m_str = b_str.basis[a] @ k_str[0, kappa, a] @ b_str.basis[a].T
            np.testing.assert_allclose(m_str, m_ref, rtol=1e-8, atol=1e-9 * np.abs(m_ref).max())

    # Methfessel-Paxton negative weights must remain finite (never sqrt(<0) -> NaN).
    mp_weights = weights.copy()
    mp_weights[0, -1] = -0.02
    b_mp, k_mp, _, lo_mp = btm.sphere_kernels(
        orbitals, atoms, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
        weights=mp_weights, band_of=band_of)
    assert np.isfinite(b_mp.basis).all() and np.isfinite(k_mp).all() and np.isfinite(lo_mp)

    # NaN from eigh_local must be refused with GATE w_band_tail_orbitals (never silently swallowed).
    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "eigh_local",
                   lambda a: (jnp.full(a.shape[:-1], jnp.nan), jnp.full_like(a, jnp.nan)))
        btm._local_orth_program.cache_clear()
        btm._atom_kernel_program.cache_clear()
        with pytest.raises(ValueError, match="GATE w_band_tail_orbitals: got: non-finite"):
            btm.sphere_kernels(orbitals, atoms, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
                               weights=weights, band_of=band_of)
    btm._local_orth_program.cache_clear()
    btm._atom_kernel_program.cache_clear()

    # Final-tier saturation must refuse with GATE w_band_tail_orbitals (never silently truncate).
    with monkeypatch.context() as mp:
        mp.setattr(btm, "_SIZES", ((4, 4, 4),))
        with pytest.raises(ValueError, match="GATE w_band_tail_orbitals: got: nonlocal sphere"):
            btm.sphere_kernels(orbitals, atoms, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
                               weights=weights, band_of=band_of)


def test_max_atom_projector_overlap():
    """P0-2: inter-atomic normalized projector overlap matches exact dense reference."""
    rng = np.random.default_rng(21)
    n_r, n_s, n_beta = 64, 8, 3
    beta = rng.standard_normal((2, n_beta, n_s))
    # Disjoint spheres -> zero overlap.
    idx_sep = np.array([np.arange(0, 8), np.arange(16, 24)], dtype=np.int32)
    proj_sep = btm.Projectors(
        jnp.asarray(idx_sep), jnp.zeros((2, n_s, 3)), jnp.asarray(beta),
        jnp.zeros((2, 1, 1, n_beta, n_beta)), jnp.asarray(btm.cover_table(idx_sep, [n_s, n_s], n_r)))
    assert btm.max_atom_projector_overlap(proj_sep) == 0.0

    # Overlapping spheres sharing 5 grid points -> matches exact normalized spectral norm.
    idx_ov = np.array([np.arange(0, 8), np.arange(3, 11)], dtype=np.int32)
    proj_ov = btm.Projectors(
        jnp.asarray(idx_ov), jnp.zeros((2, n_s, 3)), jnp.asarray(beta),
        jnp.zeros((2, 1, 1, n_beta, n_beta)), jnp.asarray(btm.cover_table(idx_ov, [n_s, n_s], n_r)))
    full_u = np.zeros((2, n_beta, n_r))
    for a in range(2):
        u_a = beta[a] / np.linalg.norm(beta[a], axis=1, keepdims=True)
        full_u[a, :, idx_ov[a]] = u_a.T
    want = float(np.linalg.norm(full_u[0] @ full_u[1].T, ord=2))
    got = btm.max_atom_projector_overlap(proj_ov)
    assert got == pytest.approx(want, rel=1e-12) and got > 1e-2


@pytest.mark.parametrize("q", [(0.5, 0.0, 0.0), (0.1, -0.2, 0.3)])
def test_moment_program_multi_row_tile_and_make_waves_edge_cases(cpu_mesh_2x2, monkeypatch, q):
    """P0-8, P1-6 & P2-1: multi-row-tile moment_program parity, traced long_waves, make_waves edges."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    rng, grid, n_mu, block = np.random.default_rng(9), (8, 7, 8), 24, 2
    cart = np.eye(3) + 0.1
    freq = [np.arange(-(n // 2), n // 2 + 1) for n in grid]
    g = np.stack(np.meshgrid(*freq, indexing="ij"), -1).reshape(-1, 3)
    g = g[(((g + np.asarray(q)) @ cart) ** 2).sum(1) <= 5.5]
    n_g, pad = len(g), 3
    g, live = np.pad(g, ((0, pad), (0, 0))), np.arange(n_g + pad) < n_g
    plan = SphereBoxPlan.from_gvecs(g[:, 0], g[:, 1], g[:, 2], grid, mask=live)
    n_r, n_at, n_s, r = int(np.prod(grid)), 2, 11, 5
    index = np.stack([rng.choice(n_r, n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    position = np.stack(np.unravel_index(index, grid), -1) / np.asarray(grid)
    atoms = btf.Atoms(*(jnp.asarray(x) for x in (
        index, position, rng.standard_normal((n_at, n_s, r)),
        btm.cover_table(index, [n_s, n_s], n_r))))
    kmat = rng.standard_normal((3, n_at, r, r))
    oset = btf.OrbitalSet(
        jnp.asarray(rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))),
        jnp.asarray(rng.standard_normal((3, n_r))),
        jnp.asarray(kmat + np.swapaxes(kmat, -1, -2)))
    waves, paired = btf.make_waves(q, g, live, cart=cart, plan=plan, position=position)
    f = (rng.standard_normal((n_mu, n_g + pad)) + 1j * rng.standard_normal((n_mu, n_g + pad))) * live
    if paired:
        f = f + np.conj(f[:, waves.partner])

    def put(x, spec=P()):
        return jax.tree.map(lambda a: jax.device_put(jnp.asarray(a), NamedSharding(cpu_mesh_2x2, spec)), x)

    field = put(f[None], P(None, ("x", "y"), None))
    w_on, s_on, a_on = put(waves), (put(oset),), put(atoms)
    right = np.asarray(btf.right_factors(jnp.asarray(f), jax.tree.map(jnp.asarray, waves), [oset],
                                         atoms, plan))
    want = np.conj(np.swapaxes(np.einsum("mx,sknx->skmn", np.conj(f), right).reshape(4, n_mu, n_mu),
                               1, 2))

    # Force multi-row super-blocks (blocks_per_tile = 1 -> n_super >= 3 on 2x2 mesh).
    btf.moment_program.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_R_SUPER_TILE_BYTES", 1)
        got = btf.moment_program(cpu_mesh_2x2, plan, block, paired, 1, True)(
            field, w_on, s_on, a_on)
    btf.moment_program.cache_clear()
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-9, atol=1e-9 * np.abs(want).max())

    # Traced long_waves: calling with two distinct cutoffs reuses 1 cache entry (no recompile).
    btf._constant_field_rows_program.cache_clear()
    g_cart = jnp.asarray(btm.box_momenta(grid, cart))
    c1 = btf.constant_field_rows(oset.theta, oset.kernel, atoms, g_cart, grid=grid, long_waves=2.0)
    c2 = btf.constant_field_rows(oset.theta, oset.kernel, atoms, g_cart, grid=grid, long_waves=3.5)
    assert btf._constant_field_rows_program.cache_info().currsize == 1
    assert not np.allclose(np.asarray(c1), np.asarray(c2))

    # make_waves edge cases: large |2q| and empty live mask (all padded).
    w_bigq, _ = btf.make_waves(np.array([1.5, -1.0, 0.5]), g, live, cart=cart, plan=plan)
    assert w_bigq.partner.shape == (len(g),)
    w_empty, paired_empty = btf.make_waves(
        np.array([0.0, 0.0, 0.0]), g, np.zeros(len(g), dtype=bool), cart=cart, plan=plan)
    assert not paired_empty and w_empty.partner.shape == (len(g),)


def test_atom_kernel_program_cuda_hlo_has_no_vmap_unconditional_jacobi_or_callback(monkeypatch):
    """Critic 2 P0: batched eigh_local in _atom_kernel_program keeps lax.cond as HLO conditional
    with zero unconditional Jacobi eigensolves or debug_callbacks in ENTRY main."""
    import re
    import distrib_la._result_check as rc
    import distrib_la.local_eigh as le

    n_local, n_probe, rank = 8, 8, 12
    n_s, n_i, ns, n_sets, n_b3 = 16, 6, 1, 2, 12
    args = (
        jax.ShapeDtypeStruct((n_local, n_s), jnp.float64),
        jax.ShapeDtypeStruct((2, n_i, ns, n_local), jnp.complex128),
        jax.ShapeDtypeStruct((n_sets, n_i), jnp.float64),
        jax.ShapeDtypeStruct((n_i,), jnp.float64),
        jax.ShapeDtypeStruct((n_b3, n_s), jnp.float64),
        jax.ShapeDtypeStruct((3, ns, ns, n_b3, n_b3), jnp.complex128),
        jax.ShapeDtypeStruct((), jnp.float64),
    )

    with monkeypatch.context() as mp:
        mp.setattr(le, "_process_leg_key", lambda: "CUDA")
        mp.setattr(rc, "_traced_notice_callback_safe", lambda: False)
        btm._atom_kernel_program.cache_clear()
        hlo_cuda = btm._atom_kernel_program(n_local, n_probe, rank).trace(*args).lower(
            lowering_platforms=("cuda",)).as_text("hlo")
    btm._atom_kernel_program.cache_clear()
    entry_cuda = re.search(r"ENTRY main[^\n]*\n(.*?\n\})", hlo_cuda, re.S).group(1)
    assert entry_cuda.count("conditional(") >= 3
    for tok in ("syevj", "heevj", "jacobi", "callback"):
        assert tok not in entry_cuda.lower(), f"unexpected {tok} in ENTRY main"

    with monkeypatch.context() as mp:
        mp.setattr(le, "_process_leg_key", lambda: "CUDA")
        mp.setattr(rc, "_traced_notice_callback_safe", lambda: True)
        mp.setattr(le, "eigh_local_jacobi", lambda a: jnp.linalg.eigh(a))
        btm._atom_kernel_program.cache_clear()
        hlo_cb = btm._atom_kernel_program(n_local, n_probe, rank).lower(*args).as_text("hlo")
    btm._atom_kernel_program.cache_clear()
    entry_cb = re.search(r"ENTRY main[^\n]*\n(.*?\n\})", hlo_cb, re.S).group(1)
    assert entry_cb.count("conditional(") >= 3
    assert "callback" not in entry_cb.lower()


def test_sphere_kernels_with_local_only_atom_alongside_nonlocal_atom():
    """Critics 1 & 2 P1-3: a local-only atom (b==0, coupling==0) alongside a nonlocal atom
    must yield left_out <= tol (not 1.0) and finite zero kernel on the local-only atom."""
    toy = _toy(1)
    ham, points = _hamiltonian(toy, 3.3, True)
    n = len(toy.f)
    weights = np.broadcast_to(toy.f, (2, n)).reshape(1, -1) / len(toy.states)
    u_list = [np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index])
              for g in _functions(toy, ham)]
    u = np.moveaxis(np.concatenate(u_list, axis=1), 3, 0)
    atoms = []
    for a, (idx, pos) in enumerate(points):
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        if a == 1:
            b = np.zeros_like(b)
            c = np.zeros_like(c)
        atoms.append((a, idx, pos, b, c))
        u[a, ..., len(idx):] = 0.0
    k_of = np.repeat(np.arange(len(toy.kpts)), n)
    eps = np.concatenate([st[4] for st in toy.states])
    orbitals = (np.array(toy.kpts), k_of, eps, u)
    tol = 1.0e-3
    basis, kernels, _, left_out = btm.sphere_kernels(
        orbitals, atoms, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=u.shape[-1],
        weights=weights, tol=tol)
    assert np.isfinite(left_out) and left_out <= tol, left_out
    assert np.isfinite(basis.basis).all() and np.isfinite(kernels).all()
    np.testing.assert_array_equal(kernels[:, :, 1], 0.0)
