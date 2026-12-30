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
from tests._band_tail_tools import clear_programs, closure_moments, electron_pull  # noqa: E402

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


def _own_atoms(atoms_list, n_s: int) -> btm.OwnAtoms:
    """Pack test ``(atom, idx, pos, b, c)`` tuples into stacked device :class:`btm.OwnAtoms`."""
    n_own = len(atoms_list)
    idx_pad = np.zeros((n_own, n_s), dtype=np.int32)
    pos_pad = np.zeros((n_own, n_s, 3), dtype=np.float64)
    b_list, c_list = [], []
    for i, (_, idx, pos, b, c) in enumerate(atoms_list):
        pad = n_s - len(idx)
        idx_pad[i, :len(idx)], pos_pad[i, :len(idx)] = idx, pos
        b_arr = np.asarray(b)
        b_list.append(b_arr if pad == 0 else np.pad(b_arr, ((0, 0), (0, pad))))
        c_list.append(np.asarray(c))
    return btm.OwnAtoms(tuple(x[0] for x in atoms_list), idx_pad, pos_pad,
                        jnp.asarray(np.stack(b_list)), jnp.asarray(np.stack(c_list)))


def _fold_constant_ref(table, constant, kernel, atoms, g_cart, grid, long_waves: float):
    """Pure-math reference folding ``constant`` rows into ``(table, kernel)``."""
    grid_t = tuple(int(n) for n in grid)
    n_r = int(np.prod(grid_t))
    gc = np.asarray(g_cart, dtype=np.float64).reshape(3, *grid_t)
    q2 = np.sum(gc * gc, axis=0)
    first = np.stack([q2 + 0j, np.ones(grid_t, dtype=np.complex128), *(-2j * gc[a] for a in range(3))])
    lw = max(float(long_waves), np.finfo(np.float64).tiny)
    w = np.cos(0.5 * np.pi * np.clip((np.sqrt(q2) / lw - 0.7) / 0.3, 0.0, 1.0)) ** 2
    c_np = np.asarray(constant, dtype=np.float64)
    n_e = int(c_np.shape[0])
    c_g = w * np.fft.fftn(c_np.reshape(n_e, 3, *grid_t), axes=(-3, -2, -1), norm="forward")
    c0_lp = np.fft.ifftn(c_g[:, 0], axes=(-3, -2, -1), norm="forward").real.reshape(n_e, n_r)
    grad1 = np.fft.ifftn(first[None] * c_g[:, 1:2], axes=(-3, -2, -1), norm="forward").real.reshape(
        n_e, btm.N_LEFT, n_r)
    grad2 = np.fft.ifftn(first[None] * c_g[:, 2:3], axes=(-3, -2, -1), norm="forward").real.reshape(
        n_e, btm.N_LEFT, n_r)
    tab_out = np.asarray(table, dtype=np.float64).copy()
    tab_out[:, 0, 1] += c0_lp
    tab_out[:, :, 1] += grad1
    tab_out[:, :, 5] += grad2
    if atoms is None:
        return jnp.asarray(tab_out), None
    c_lp = np.stack([c0_lp, grad1[:, 1], grad2[:, 1]], axis=1)
    bas = np.asarray(atoms.basis, dtype=np.float64)
    idx = np.asarray(atoms.index, dtype=np.int32)
    a = n_r * np.einsum("asr,epas->epar", bas, c_lp[:, :, idx])
    one = np.einsum("epar,aq->eparq", a, np.sum(bas, axis=1))
    ker_out = np.asarray(kernel, dtype=np.float64) + 0.5 * (one + np.swapaxes(one, -1, -2))
    return jnp.asarray(tab_out), jnp.asarray(ker_out)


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
        orbitals, _own_atoms(atoms, u.shape[-1]), n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=u.shape[-1],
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
    table, kernel = _fold_constant_ref(*pulled, atoms, G_CART, GRID, LONG_WAVES)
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


def test_all_ranks_cut_the_bases_of_their_atoms_alike(monkeypatch):
    """Another rank's atom needs more functions: this one keeps as many, or the ranks would compile different programs."""
    toy, widths, cut = _toy(1), [], btm._cut_kernels_program
    ham, points = _hamiltonian(toy, 3.3, True)
    n, atoms = len(toy.f), []
    u = np.moveaxis(np.concatenate([np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index])
                                    for g in _functions(toy, ham)], axis=1), 3, 0)
    for a, (idx, pos) in enumerate(points):
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        atoms.append((a, idx, pos, b, c))
        u[a, ..., len(idx):] = 0.0
    monkeypatch.setattr(btm, "_cut_kernels_program", lambda rank: widths.append(rank) or cut(rank))
    btm.sphere_kernels(
        (np.array(toy.kpts), np.repeat(np.arange(len(toy.kpts)), n), np.concatenate([st[4] for st in toy.states]), u),
        _own_atoms(atoms, u.shape[-1]), n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=u.shape[-1],
        weights=np.broadcast_to(toy.f, (2, n)).reshape(1, -1) / len(toy.states), band_of=np.tile(np.arange(n), len(toy.kpts)),
        reduce=lambda value, op: max(value, 150) if op == "max" and isinstance(value, int) else value)
    assert widths == [192, 192, 152, 152]                       # atom by atom, then all of them to one size


def test_both_routes_to_the_atomic_kernels_reach_equally_far():
    """A crystal must not be refused at the tolerance of the band tail because its k points form a wedge."""
    assert (btm._SIZES[-1][0], btm._SIZES[-1][2]) == (btm._LOCAL_FUNCTIONS[-1], btm._COLUMNS[-1])
    assert all(a[0] < b[0] and a[1] <= b[1] and a[2] <= b[2] for a, b in zip(btm._SIZES, btm._SIZES[1:]))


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
    own = _own_atoms(atoms, n_s)

    # Single-chunk reference.
    b_ref, k_ref, _, lo_ref = btm.sphere_kernels(
        orbitals, own, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
        weights=weights, band_of=band_of)
    assert lo_ref < 1e-6

    # Orbitals of one atom in blocks (block = 2 through a tiny work cap) + extra P-dependent padding.
    pad_u = np.pad(u, ((0, 0), (0, 0), (0, 3), (0, 0), (0, 0)))
    pad_orb = (np.array(toy.kpts), np.pad(k_of, (0, 3)), np.pad(eps, (0, 3)), pad_u)
    pad_w = np.pad(weights, ((0, 0), (0, 3)))
    pad_band = np.pad(band_of, (0, 3), constant_values=-1)
    with monkeypatch.context() as mp:
        mp.setattr(tiles, "static_cap_bytes", lambda *_a, **_k: 16 * 8 * 1 * n_s * 2)
        b_str, k_str, _, lo_str = btm.sphere_kernels(
            pad_orb, own, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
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
        orbitals, own, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
        weights=mp_weights, band_of=band_of)
    assert np.isfinite(b_mp.basis).all() and np.isfinite(k_mp).all() and np.isfinite(lo_mp)

    # NaN from eigh_local must be refused with GATE w_band_tail_orbitals (never silently swallowed).
    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "eigh_local",
                   lambda a: (jnp.full(a.shape[:-1], jnp.nan), jnp.full_like(a, jnp.nan)))
        btm._local_orth_program.cache_clear()
        btm._atom_kernel_program.cache_clear()
        btm._atom_kernels_program.cache_clear()
        btm._sphere_tier_batched_program.cache_clear()
        with pytest.raises(ValueError, match="GATE w_band_tail_orbitals: got: non-finite"):
            btm.sphere_kernels(orbitals, own, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
                               weights=weights, band_of=band_of)
    btm._local_orth_program.cache_clear()
    btm._atom_kernel_program.cache_clear()
    btm._atom_kernels_program.cache_clear()
    btm._sphere_tier_batched_program.cache_clear()

    # Final-tier saturation must refuse with GATE w_band_tail_orbitals (never silently truncate).
    with monkeypatch.context() as mp:
        mp.setattr(btm, "_SIZES", ((4, 4, 4),))
        mp.setattr(btm, "_COLUMNS", (4,))
        with pytest.raises(ValueError, match="GATE w_band_tail_orbitals: got: nonlocal sphere"):
            btm.sphere_kernels(orbitals, own, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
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
    basis_np = rng.standard_normal((n_at, n_s, r))
    atoms = btf.Atoms(*(jnp.asarray(x) for x in (
        index, position, basis_np,
        btm.cover_table(index, [n_s, n_s], n_r))))
    g_cart = jnp.asarray(btm.box_momenta(grid, cart))
    long_waves = 2.0
    theta_np = rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))
    theta_np[:btm.N_LEFT, :btm.N_LEFT] = 0.5 * (
        theta_np[:btm.N_LEFT, :btm.N_LEFT] + np.swapaxes(theta_np[:btm.N_LEFT, :btm.N_LEFT], 0, 1))
    kmat = rng.standard_normal((3, n_at, r, r))
    kmat_sym = kmat + np.swapaxes(kmat, -1, -2)
    oset = btf.OrbitalSet(
        jnp.asarray(theta_np),
        btf.constant_field_rows(jnp.asarray(theta_np), jnp.asarray(kmat_sym), atoms, g_cart,
                                grid=grid, long_waves=long_waves),
        jnp.asarray(kmat_sym))
    waves, paired = btf.make_waves(q, g, live, cart=cart, plan=plan, position=position)
    f = (rng.standard_normal((n_mu, n_g + pad)) + 1j * rng.standard_normal((n_mu, n_g + pad))) * live
    if paired:
        f = f + np.conj(f[:, waves.partner])

    def put(x, spec=P()):
        return jax.tree.map(lambda a: jax.device_put(jnp.asarray(a), NamedSharding(cpu_mesh_2x2, spec)), x)

    field = put(f[None], P(None, ("x", "y"), None))
    w_on = put(waves)
    g_grid = btf.S2ZetaGrid.from_plan(plan, cart, int(cpu_mesh_2x2.size), full_box=True)
    g_tables = g_grid.device_tables(cpu_mesh_2x2)
    atoms_sh = btf.build_sharded_atoms(
        index, basis_np, np.full(n_at, n_s, dtype=np.int32),
        cpu_mesh_2x2, grid=grid, n_atoms=n_at
    )
    sets_g = tuple(btf.build_orbital_sets_g(
        theta_np[None], kmat_sym[None], atoms_sh, g_grid, g_tables,
        mesh=cpu_mesh_2x2, long_waves=long_waves, alias_free=False,
    ))
    right = np.asarray(btf.right_factors(jnp.asarray(f), jax.tree.map(jnp.asarray, waves), [oset],
                                         atoms, plan))
    want = np.conj(np.swapaxes(np.einsum("mx,sknx->skmn", np.conj(f), right).reshape(4, n_mu, n_mu),
                               1, 2))

    # Force multi-row super-blocks (blocks_per_tile = 1 -> n_super >= 3 on 2x2 mesh).
    clear_programs()
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_R_SUPER_TILE_BYTES", 1)
        got = closure_moments(cpu_mesh_2x2, plan, block, paired, field, w_on, sets_g, atoms_sh)
    clear_programs()
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-9, atol=1e-9 * np.abs(want).max())

    # Traced long_waves: calling with two distinct cutoffs reuses 1 cache entry (no recompile).
    btf._constant_field_rows_program.cache_clear()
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
    # 3 conditionals in ENTRY main for n_s=16 (k_v=16): 2 batched_chol_qr2 (v0, pl) + 1 eigh_local retry.
    assert entry_cuda.count("conditional(") == 3
    # Non-dilationary single eigh_local: only 1 primary syevd + 1 Jacobi retry on (1, 16, 16) (no 76x76 dil).
    assert hlo_cuda.count("cusolver_syevd_ffi") == 2
    assert "f64[1,16,16]" in hlo_cuda and "f64[1,76,76]" not in hlo_cuda
    for tok in ("syevj", "heevj", "jacobi", "callback", "gesvd", "geqrf"):
        assert tok not in entry_cuda.lower(), f"unexpected {tok} in ENTRY main"

    # For production-like n_s=128 >= n_cols=60 (k_v=60), 3 conditionals in ENTRY main
    # (2 batched_chol_qr2 + 1 eigh_local retry), single non-dilationary (1, 60, 60) syevd.
    args_128 = (
        jax.ShapeDtypeStruct((n_local, 128), jnp.float64),
        jax.ShapeDtypeStruct((2, n_i, ns, n_local), jnp.complex128),
        jax.ShapeDtypeStruct((n_sets, n_i), jnp.float64),
        jax.ShapeDtypeStruct((n_i,), jnp.float64),
        jax.ShapeDtypeStruct((n_b3, 128), jnp.float64),
        jax.ShapeDtypeStruct((3, ns, ns, n_b3, n_b3), jnp.complex128),
        jax.ShapeDtypeStruct((), jnp.float64),
    )
    with monkeypatch.context() as mp:
        mp.setattr(le, "_process_leg_key", lambda: "CUDA")
        mp.setattr(rc, "_traced_notice_callback_safe", lambda: False)
        btm._atom_kernel_program.cache_clear()
        hlo_128 = btm._atom_kernel_program(n_local, n_probe, rank).trace(*args_128).lower(
            lowering_platforms=("cuda",)).as_text("hlo")
    btm._atom_kernel_program.cache_clear()
    entry_128 = re.search(r"ENTRY main[^\n]*\n(.*?\n\})", hlo_128, re.S).group(1)
    assert entry_128.count("conditional(") == 3
    assert hlo_128.count("cusolver_syevd_ffi") == 2
    assert "f64[1,60,60]" in hlo_128 and "f64[1,120,120]" not in hlo_128
    for tok in ("syevj", "heevj", "jacobi", "callback", "gesvd", "geqrf"):
        assert tok not in entry_128.lower(), f"unexpected {tok} in ENTRY main (n_s=128)"

    with monkeypatch.context() as mp:
        mp.setattr(le, "_process_leg_key", lambda: "CUDA")
        mp.setattr(rc, "_traced_notice_callback_safe", lambda: True)
        mp.setattr(le, "eigh_local_jacobi", lambda a: jnp.linalg.eigh(a))
        btm._atom_kernel_program.cache_clear()
        hlo_cb = btm._atom_kernel_program(n_local, n_probe, rank).lower(*args).as_text("hlo")
    btm._atom_kernel_program.cache_clear()
    entry_cb = re.search(r"ENTRY main[^\n]*\n(.*?\n\})", hlo_cb, re.S).group(1)
    assert entry_cb.count("conditional(") == 3
    assert "callback" not in entry_cb.lower()

    # _local_functions_batched_program uses batched_chol_qr2 (2 conditionals: power loop + final;
    # zero unconditional geqrf in ENTRY main, zero eigh anywhere).
    loc_args = (
        jax.ShapeDtypeStruct((4, 2, n_i, ns, n_s), jnp.float64),
        jax.ShapeDtypeStruct((4, n_s, 3), jnp.float64),
        jax.ShapeDtypeStruct((1, 3), jnp.float64),
        jax.ShapeDtypeStruct((n_i,), jnp.int32),
        jax.ShapeDtypeStruct((n_i,), jnp.float64),
        jax.ShapeDtypeStruct((n_i,), jnp.int32),
        jax.ShapeDtypeStruct((4, n_b3, n_s), jnp.float64),
        jax.ShapeDtypeStruct((), jnp.float64),
        jax.ShapeDtypeStruct((), jax.random.key(0).dtype),
    )
    btm._local_functions_batched_program.cache_clear()
    hlo_loc = btm._local_functions_batched_program(n_local, True).trace(*loc_args).lower(
        lowering_platforms=("cuda",)).as_text("hlo")
    btm._local_functions_batched_program.cache_clear()
    entry_loc = re.search(r"ENTRY main[^\n]*\n(.*?\n\})", hlo_loc, re.S).group(1)
    assert hlo_loc.count("conditional(") == 2 and entry_loc.count("conditional(") == 1
    assert "geqrf" not in entry_loc.lower()
    assert "syev" not in hlo_loc.lower() and "eigh" not in hlo_loc.lower()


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
        orbitals, _own_atoms(atoms, u.shape[-1]), n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=u.shape[-1],
        weights=weights, tol=tol)
    assert np.isfinite(left_out) and left_out <= tol, left_out
    assert np.isfinite(basis.basis).all() and np.isfinite(kernels).all()
    np.testing.assert_array_equal(kernels[:, :, 1], 0.0)


def test_max_atom_projector_overlap_device_and_host_parity():
    """Host sort-slice path and device segment_sum path match exact dense reference (< 1e-13)."""
    rng = np.random.default_rng(77)
    n_at, n_beta, n_s, n_r = 6, 4, 16, 48
    beta = rng.standard_normal((n_at, n_beta, n_s))
    # Build overlapping spheres with 3-way overlaps at several points.
    indices = np.stack([np.arange(a * 6, a * 6 + n_s) % n_r for a in range(n_at)]).astype(np.int32)
    counts = np.array([n_s, n_s - 2, n_s, n_s - 1, n_s, n_s - 3], dtype=int)
    for a, c in enumerate(counts):
        beta[a, :, c:] = 0.0
    cover = btm.cover_table(indices, counts, n_r)
    proj = btm.Projectors(
        jnp.asarray(indices), jnp.zeros((n_at, n_s, 3)), jnp.asarray(beta),
        jnp.zeros((n_at, 1, 1, n_beta, n_beta)), jnp.asarray(cover))

    # Exact dense reference on full grid.
    norms = np.linalg.norm(beta, axis=2, keepdims=True)
    unit = np.where(norms > 1e-14, beta / np.where(norms > 1e-14, norms, 1.0), 0.0)
    dense = np.zeros((n_at, n_beta, n_r), dtype=np.float64)
    for a in range(n_at):
        dense[a, :, indices[a, :counts[a]]] = unit[a, :, :counts[a]].T
    want = 0.0
    for a in range(n_at):
        for b in range(a + 1, n_at):
            want = max(want, float(np.linalg.norm(dense[a] @ dense[b].T, ord=2)))

    got_host = btm.max_atom_projector_overlap(proj, beta_host=beta, cover_host=cover)
    np.testing.assert_allclose(got_host, want, rtol=1e-13, atol=1e-13)

    # Explicitly exercise the zero-segment_sum device block-GEMM path on CPU and inspect CUDA HLO.
    sentinel = n_at * n_s
    rows = cover[cover[:, 1] < sentinel]
    lo_ss, hi_ss, keys_l = [], [], []
    for i in range(rows.shape[1] - 1):
        for j in range(i + 1, rows.shape[1]):
            valid = (rows[:, i] < sentinel) & (rows[:, j] < sentinel)
            if not bool(valid.any()):
                continue
            s1, s2 = rows[valid, i], rows[valid, j]
            a1, a2 = s1 // n_s, s2 // n_s
            swap = a1 > a2
            lo_a, hi_a = np.where(swap, a2, a1), np.where(swap, a1, a2)
            lo_s, hi_s = np.where(swap, s2, s1), np.where(swap, s1, s2)
            diff = lo_a != hi_a
            lo_ss.append(lo_s[diff]); hi_ss.append(hi_s[diff])
            keys_l.append(lo_a[diff] * n_at + hi_a[diff])
    lo_s_all = np.concatenate(lo_ss); hi_s_all = np.concatenate(hi_ss)
    keys = np.concatenate(keys_l)
    order = np.argsort(keys)
    keys_s = keys[order]
    breaks = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [keys_s.size]))
    got_dev = btm._max_atom_projector_overlap_device(
        jnp.asarray(beta), lo_s_all[order], hi_s_all[order], starts, ends, sentinel)
    np.testing.assert_allclose(got_dev, want, rtol=1e-13, atol=1e-13)
    hlo_ov = btm._overlap_block_gemm_program().trace(
        jax.ShapeDtypeStruct((n_at, n_beta, n_s), jnp.float64),
        jax.ShapeDtypeStruct((16, 16), jnp.int32),
        jax.ShapeDtypeStruct((16, 16), jnp.int32),
    ).lower(lowering_platforms=("cuda",)).as_text("hlo")
    assert "scatter" not in hlo_ov and "while(" not in hlo_ov and "dot(" in hlo_ov


def test_nonlocal_powers_real_paired_and_batched_parity():
    """2-FFT real-paired and batched nonlocal_powers match 4-FFT complex reference (< 1e-13)."""
    rng = np.random.default_rng(88)
    grid = (8, 8, 8)
    n_r = int(np.prod(grid))
    cart_ortho = np.diag([0.7, 0.8, 0.9])
    assert btm._is_t_even(grid, cart_ortho)
    assert not btm._is_t_even(grid, CART)  # skew cell on even grid must NOT pair

    v_loc = jnp.asarray(rng.standard_normal(grid))
    # Build real-in-r-space projectors (strictly Hermitian on non-Nyquist cells).
    n_at, n_beta = 3, 5
    real_p = rng.standard_normal((n_at, n_beta, *grid))
    z_full = np.fft.fftn(real_p, axes=(-3, -2, -1), norm="forward")
    # Zero Nyquist planes so z(-G) = conj(z(G)) cleanly on cells.
    z_full[:, :, grid[0] // 2, :, :] = 0.0
    z_full[:, :, :, grid[1] // 2, :] = 0.0
    z_full[:, :, :, :, grid[2] // 2] = 0.0
    z_all = z_full.reshape(n_at, n_beta, n_r)
    cells = np.arange(n_r, dtype=np.int32)
    couplings = []
    for _ in range(n_at):
        m = rng.standard_normal((n_beta, n_beta))
        couplings.append((0.5 * (m + m.T))[None, None].astype(np.complex128))
    indices = np.stack([rng.choice(n_r, size=24, replace=False) for _ in range(n_at)]).astype(np.int32)
    counts = np.array([24, 20, 18], dtype=np.int32)

    # Compare z_is_real=True (2 FFTs) vs z_is_real=False (4 FFTs) on orthogonal cell.
    b_ref_list, c_ref_list = [], []
    for a in range(n_at):
        b_c, c_c = btm.nonlocal_powers(
            z_all[a], cells, couplings[a], v_loc, cart=cart_ortho, index=indices[a], z_is_real=False)
        b_r, c_r = btm.nonlocal_powers(
            z_all[a], cells, couplings[a], v_loc, cart=cart_ortho, index=indices[a], z_is_real=True)
        np.testing.assert_allclose(b_r, b_c.real, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(c_r, c_c, rtol=1e-13, atol=1e-13)
        b_c[:, counts[a]:] = 0.0
        b_ref_list.append(b_c.real)
        c_ref_list.append(c_c)

    # Batched real-paired path matches per-atom complex reference to < 1e-13.
    b_bat, c_bat = btm.nonlocal_powers_batch(
        z_all, cells, couplings, v_loc, cart=cart_ortho,
        indices=indices, counts=counts, z_is_real=True)
    np.testing.assert_allclose(np.asarray(b_bat), np.stack(b_ref_list), rtol=1e-13, atol=1e-13)
    for a in range(n_at):
        np.testing.assert_allclose(c_bat[a], c_ref_list[a], rtol=1e-13, atol=1e-13)

    # Skew cell on even grid safely runs 4-FFT complex path with exact parity.
    b_sk_ref, c_sk_ref = btm.nonlocal_powers(
        z_all[0], cells, couplings[0], v_loc, cart=CART, index=indices[0], z_is_real=False)
    b_sk_got, c_sk_got = btm.nonlocal_powers(
        z_all[0], cells, couplings[0], v_loc, cart=CART, index=indices[0], z_is_real=True)
    np.testing.assert_allclose(b_sk_got, b_sk_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(c_sk_got, c_sk_ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("nb,with_proj", [(4, True), (5, True), (5, False)])
def test_orbital_functions_real_gamma_parity(nb, with_proj):
    """2-for-1 real-orbital pairing at Gamma matches complex orbital_functions inside tables & values."""
    rng = np.random.default_rng(101 + nb + int(with_proj))
    grid = (8, 8, 8)
    n_r = int(np.prod(grid))
    # Build real orbitals strictly inside Nyquist (no Nyquist G-vectors).
    gx = np.fft.fftfreq(grid[0], 1.0 / grid[0]).astype(int)
    gy = np.fft.fftfreq(grid[1], 1.0 / grid[1]).astype(int)
    gz = np.fft.fftfreq(grid[2], 1.0 / grid[2]).astype(int)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    inside = (np.abs(Gx) <= 2) & (np.abs(Gy) <= 2) & (np.abs(Gz) <= 2)
    flat_idx = np.flatnonzero(inside.ravel()).astype(np.int32)
    psi_r = rng.standard_normal((nb, 1, *grid))
    coeff_box = np.fft.fftn(psi_r, axes=(-3, -2, -1), norm="forward")
    coeff_box[:, :, ~inside] = 0.0
    coeff = jnp.asarray(coeff_box.reshape(nb, 1, n_r)[:, :, flat_idx])
    eps = jnp.asarray(rng.uniform(-1.0, 1.0, size=nb))

    v_loc = jnp.asarray(rng.standard_normal(grid))
    proj = None
    if with_proj:
        n_at, n_beta, n_s = 2, 3, 20
        idx = np.stack([np.arange(0, n_s), np.arange(10, 10 + n_s)]).astype(np.int32)
        beta = rng.standard_normal((n_at, n_beta, n_s))
        m = rng.standard_normal((n_at, n_beta, n_beta))
        coup = (0.5 * (m + np.swapaxes(m, -1, -2)))[:, None, None].astype(np.complex128)
        proj = btm.Projectors(
            jnp.asarray(idx), jnp.zeros((n_at, n_s, 3)), jnp.asarray(beta),
            jnp.asarray(coup), jnp.asarray(btm.cover_table(idx, [n_s, n_s], n_r)))
    # Test on skew CART even grid to verify exact Nyquist Hermitian symmetrization!
    ham = btm.Hamiltonian(btm.box_momenta_device(grid, CART), jnp.asarray(CART), v_loc, proj)
    index_dev = jnp.asarray(flat_idx)
    g_c = btm.orbital_functions(coeff, index_dev, jnp.zeros(3), eps, ham)
    g_r = btm.orbital_functions(coeff, index_dev, None, eps, ham, real_gamma=True)
    assert not jnp.iscomplexobj(g_r)
    assert not hasattr(btm, "orbital_functions_real") and not hasattr(btm, "_real_dot")

    weights = jnp.asarray(rng.uniform(0.1, 1.0, size=(2, nb)))
    th_c, sp_c = btm.add_tables(
        jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros(2), g_c, weights)
    th_r, sp_r = btm.add_tables(
        jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros(2), g_r, weights)
    np.testing.assert_allclose(np.asarray(th_r), np.asarray(th_c), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sp_r), np.asarray(sp_c), rtol=1e-12, atol=1e-12)

    pull = jnp.asarray(rng.standard_normal((2, btm.N_LEFT, btm.N_ORB, n_r)))
    np.testing.assert_allclose(
        np.asarray(btm.table_values(pull, g_r)),
        np.asarray(btm.table_values(pull, g_c)),
        rtol=1e-12, atol=1e-12,
    )


def test_lane_b_tiled_fields_real_rows_hoisted_mirror_and_fused_constant_parity(
        cpu_mesh_2x2, monkeypatch):
    """4-device parity (< 1e-11) for L2-tiled right_factors/pull_block (non-multiple n_r),
    float64 real_rows(F), hoisted _mirrored(left), Gamma phase=None, and fused constant FFTs."""
    from types import SimpleNamespace
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.sphere_fft import SphereBoxPlan
    from gw import band_tail_fields as btf

    rng = np.random.default_rng(20261227)
    # Non-multiple n_r = 7 * 7 * 10 = 490 -> r_chunk = 256 exercises overlapping tail clamping!
    grid = (7, 7, 10)
    n_r = int(np.prod(grid))
    g_raw = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)],
                     dtype=np.int32)
    n_g = len(g_raw)
    pad = 3
    g = np.concatenate([g_raw, np.zeros((pad, 3), dtype=np.int32)], axis=0)
    live = np.concatenate([np.ones(n_g, dtype=bool), np.zeros(pad, dtype=bool)])
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)

    n_at, n_s, r = 2, 11, 3
    at_idx = np.stack([rng.choice(n_r, size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    at_pos = rng.uniform(-0.4, 0.4, size=(n_at, n_s, 3))
    at_basis = rng.standard_normal((n_at, n_s, r))
    atoms = btf.Atoms(
        jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(at_basis),
        jnp.asarray(btm.cover_table(at_idx, [n_s, n_s], n_r)),
    )
    g_cart = jnp.asarray(btm.box_momenta(grid, CART))
    cut = 2.1
    thetas_np = rng.standard_normal((2, btm.N_LEFT, btm.N_ORB, n_r))
    thetas_np[:, :btm.N_LEFT, :btm.N_LEFT] = 0.5 * (
        thetas_np[:, :btm.N_LEFT, :btm.N_LEFT] + np.swapaxes(thetas_np[:, :btm.N_LEFT, :btm.N_LEFT], 1, 2))
    km_raw = rng.standard_normal((2, 3, n_at, r, r))
    kers_np = km_raw + np.swapaxes(km_raw, -1, -2)
    osets = [
        btf.OrbitalSet(
            jnp.asarray(thetas_np[i]),
            btf.constant_field_rows(
                jnp.asarray(thetas_np[i]), jnp.asarray(kers_np[i]), atoms, g_cart,
                grid=grid, long_waves=cut),
            jnp.asarray(kers_np[i]),
        )
        for i in range(2)
    ]

    def put(x, spec=P()):
        return jax.tree.map(
            lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(cpu_mesh_2x2, spec)),
            x,
        )

    # 1. Fused constant_field_rows parity against un-fused NumPy reference + exact adjoint.
    got_const = np.asarray(btf.constant_field_rows(
        osets[0].theta, osets[0].kernel, atoms, g_cart, grid=grid, long_waves=cut))
    gc_box = np.asarray(g_cart, dtype=np.float64).reshape(3, *grid)
    q2_box = np.sum(gc_box * gc_box, axis=0)
    first_box = np.stack([q2_box + 0j, np.ones(grid, dtype=np.complex128), *(-2j * gc_box[a] for a in range(3))])
    lp_w = np.cos(0.5 * np.pi * np.clip((np.sqrt(q2_box) / cut - 0.7) / 0.3, 0.0, 1.0)) ** 2
    def _div_ref(v_arr):
        vg = np.fft.fftn(np.asarray(v_arr).reshape(btm.N_LEFT, *grid), axes=(-3, -2, -1))
        return np.fft.ifftn(np.sum(np.conj(first_box) * vg, axis=0), axes=(-3, -2, -1)).real.reshape(n_r)
    def _low_pass_ref(arr):
        arr_np = np.asarray(arr, dtype=np.float64)
        g_arr = np.fft.fftn(arr_np.reshape(*arr_np.shape[:-1], *grid), axes=(-3, -2, -1))
        return np.fft.ifftn(lp_w * g_arr, axes=(-3, -2, -1)).real.reshape(arr_np.shape)
    one_at = np.sum(at_basis, axis=1)
    atom_c = n_r * np.asarray(btm.spread(
        jnp.asarray(np.einsum("asr,parq,aq->pas", at_basis, np.asarray(osets[0].kernel), one_at)),
        atoms.cover,
    ))
    c_raw_ref = np.stack([
        np.asarray(osets[0].theta[0, 1]) + atom_c[0],
        _div_ref(osets[0].theta[:, 1]) + atom_c[1],
        _div_ref(osets[0].theta[:, 5]) + atom_c[2],
    ], axis=0)
    c_ref = _low_pass_ref(c_raw_ref)
    np.testing.assert_allclose(got_const, c_ref, rtol=1e-12, atol=1e-12 * np.abs(c_ref).max())

    # Exact linear adjoint <const(th, K), c> == <(th, K), fold(c)>.
    c_in = rng.standard_normal((2, 3, n_r))
    got_t, got_k = _fold_constant_ref(
        np.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), c_in, np.zeros((2, 3, n_at, r, r)),
        atoms, g_cart, grid, cut)
    lhs_adj = float(np.sum(got_const * c_in[0]))
    rhs_adj = float(np.sum(np.asarray(osets[0].theta) * np.asarray(got_t[0]))
                    + np.sum(np.asarray(osets[0].kernel) * np.asarray(got_k[0])))
    np.testing.assert_allclose(lhs_adj, rhs_adj, rtol=1e-12, atol=1e-12 * abs(lhs_adj))

    # Build Arch P-G sharded orbital sets & atoms once for 4-device moment/pull tests.
    g_grid = btf.S2ZetaGrid.from_plan(plan, CART, int(cpu_mesh_2x2.size), full_box=True)
    g_tables = g_grid.device_tables(cpu_mesh_2x2)
    atoms_sh = btf.build_sharded_atoms(
        at_idx, at_basis, np.full(n_at, n_s, dtype=np.int32),
        cpu_mesh_2x2, grid=grid, n_atoms=n_at
    )
    sets_g = tuple(btf.build_orbital_sets_g(
        thetas_np, kers_np, atoms_sh, g_grid, g_tables,
        mesh=cpu_mesh_2x2, long_waves=cut, alias_free=False,
    ))
    crys_stub = SimpleNamespace(g_grid=g_grid, g_tables=g_tables, atoms=atoms_sh, grid=grid)

    # 2. L2-tiled right_factors & pull_block on non-multiple n_r = 490 (r_chunk = 256 vs untiled).
    n_mu = 8
    block = 2
    for q_crys, skip_zero in [(np.array([0.0, 0.0, 0.0]), True),
                              (np.array([0.0, 0.0, 0.0]), False),
                              (np.array([0.5, 0.0, 0.0]), False),
                              (np.array([0.25, 0.0, 0.0]), False)]:
        waves_np, paired = btf.make_waves(
            q_crys, g, live, cart=CART, plan=plan, position=at_pos, skip_zero_phase=skip_zero)
        if skip_zero and np.all(q_crys == 0.0):
            assert waves_np.phase is None
        waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
        f = (rng.standard_normal((n_mu, n_g + pad)) + 1j * rng.standard_normal((n_mu, n_g + pad))) * live
        if paired:
            f = 0.5 * (f + np.conj(f[:, waves_np.partner]))
        s_mat = rng.standard_normal((4, n_mu, n_mu)) + (0.0 if paired else 1j * rng.standard_normal((4, n_mu, n_mu)))
        y_ref = np.einsum("kmn,ng->kmg", np.conj(s_mat), f)

        # Untiled vs multi-chunk tiled right_factors & pull_block (with atoms and without atoms)
        for cur_atoms in (atoms, None):
            with monkeypatch.context() as mp:
                mp.setattr(btf, "_R_L2_TARGET_BYTES", 1 << 30)
                rf_untiled = np.asarray(btf.right_factors(jnp.asarray(f), waves_j, osets, cur_atoms, plan))
                pb_untiled = btf.pull_block(
                    btf.empty_pull(n_r, cur_atoms), jnp.asarray(y_ref), jnp.asarray(f), waves_j, cur_atoms, plan)
                mp.setattr(btf, "_R_L2_TARGET_BYTES", 1)
                rf_tiled = np.asarray(btf.right_factors(jnp.asarray(f), waves_j, osets, cur_atoms, plan))
                pb_tiled = btf.pull_block(
                    btf.empty_pull(n_r, cur_atoms), jnp.asarray(y_ref), jnp.asarray(f), waves_j, cur_atoms, plan)
            np.testing.assert_allclose(rf_tiled, rf_untiled, rtol=1e-13, atol=1e-13 * np.abs(rf_untiled).max())
            np.testing.assert_allclose(np.asarray(pb_tiled.table), np.asarray(pb_untiled.table),
                                       rtol=1e-13, atol=1e-13 * np.abs(np.asarray(pb_untiled.table)).max())
            if cur_atoms is not None:
                np.testing.assert_allclose(np.asarray(pb_tiled.kernel), np.asarray(pb_untiled.kernel),
                                           rtol=1e-13, atol=1e-13 * np.abs(np.asarray(pb_untiled.kernel)).max())

        # 3. 4-device Arch P-G moment_program & pull_program + finish_and_fold_pull_g_program
        #    (real rows f64 + complex128, one and many panels and tiles).
        w_on = put(waves_np)
        rf_exact = np.asarray(btf.right_factors(jnp.asarray(f), waves_j, osets, atoms, plan))
        want_m = np.conj(np.swapaxes(np.einsum("mx,sknx->skmn", np.conj(f), rf_exact), 2, 3)).reshape(
            -1, n_mu, n_mu)
        if paired:
            want_m = want_m.real

        f_inputs = [put(f[None], P(None, ("x", "y"), None))]
        if paired:
            z_raw = (rng.standard_normal((n_mu, n_g + pad)) + 1j * rng.standard_normal((n_mu, n_g + pad))) * live
            v_sc = np.abs(rng.standard_normal(n_g + pad)) + 0.5
            v_sc = 0.5 * (v_sc + v_sc[waves_np.partner])
            h_m = rng.standard_normal((n_mu, n_mu))
            h_m = 0.5 * (h_m + h_m.T)
            mirror = np.conj(z_raw[:, waves_np.partner])
            by_row = P(None, ("x", "y"), None)
            rows, odd = btf.even_rows_program(cpu_mesh_2x2)(
                put(np.zeros((1, *z_raw.shape)), by_row), put(np.float64(0.0)), put(z_raw[None], by_row),
                w_on.partner, put(np.int32(0)))
            f_rr = btf.field_program(cpu_mesh_2x2)(rows, put(h_m[None], P(None, "x", "y")), put(v_sc))
            assert f_rr.dtype == jnp.float64
            np.testing.assert_allclose(float(odd), np.sqrt(np.max(
                np.sum(np.abs(z_raw - mirror) ** 2, axis=1) / np.sum(np.abs(z_raw) ** 2, axis=1))), rtol=1e-12)
            np.testing.assert_allclose(
                np.asarray(f_rr)[0], btf.real_rows(h_m @ (0.5 * (z_raw + mirror)) * v_sc), rtol=1e-12, atol=1e-12)
            f_r64 = put(btf.real_rows(f)[None], P(None, ("x", "y"), None))
            f_inputs.append(f_r64)

        for f_dev in f_inputs:
            for cap_val in (1 << 30, 1):
                clear_programs()
                with monkeypatch.context() as mp:
                    mp.setattr(btf, "_R_SUPER_TILE_BYTES", 1)
                    import runtime.tiles as _lxt
                    mp.setattr(_lxt, "TILE_BYTES", cap_val)
                    got_m = closure_moments(cpu_mesh_2x2, plan, block, paired, f_dev, w_on, sets_g, atoms_sh)
                np.testing.assert_allclose(
                    np.asarray(got_m), want_m, rtol=1e-11, atol=1e-11 * np.abs(want_m).max())

        # Arch P-G pull_program + finish_and_fold_pull_g_program on 4 devices
        acc_ref = btf.pull_block(
            btf.empty_pull(n_r, atoms), jnp.asarray(y_ref), jnp.asarray(f), waves_j, atoms, plan)
        assert len(jax.tree.leaves(acc_ref)) == 2
        assert acc_ref.t0.shape == (n_r,) and acc_ref.t1.shape == (5, n_r)
        assert len(acc_ref.t2) == 5 and len(acc_ref.t3) == 5
        ref_t, ref_k = _fold_constant_ref(*btf.pulled_tables(acc_ref), atoms, g_cart, grid, cut)
        s_dev = put(s_mat, P(None, "x", "y"))
        for f_dev in f_inputs:
            clear_programs()
            acc_g = btf.empty_pull_for_crystal(cpu_mesh_2x2, crys_stub, plan=plan)
            acc_g = electron_pull(cpu_mesh_2x2, plan, block, paired, acc_g, f_dev, s_dev, w_on, atoms_sh)
            tab_g, ker_g = btf.finish_and_fold_pull_g_program(cpu_mesh_2x2, g_grid, True)(
                acc_g, atoms_sh, cut)
            got_t = np.asarray(btf.expand_table_g_to_rbox_program(cpu_mesh_2x2, g_grid)(tab_g, g_tables))
            got_k = np.moveaxis(np.asarray(ker_g)[:n_at], 0, 2)
            np.testing.assert_allclose(
                got_t, np.asarray(ref_t),
                rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(np.asarray(ref_t)).max())))
            np.testing.assert_allclose(
                got_k, np.asarray(ref_k),
                rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(np.asarray(ref_k)).max())))
    clear_programs()


def test_negate_box_cells_and_z_inversion_error_edge_cases():
    """Verify negate_box_cells involution/empty handling and sparse z_inversion_error edge cases."""
    from common.gvec_fft_box import negate_box_cells

    # Empty array & arbitrary shape preservation
    empty = negate_box_cells(np.empty((0, 3), dtype=np.int32), (6, 5, 4))
    assert empty.shape == (0, 3) and empty.dtype == np.int32

    # Even and odd grids: -(-G) == G, G=0 maps to 0, Nyquist self-negates.
    for grid in ((6, 4, 8), (5, 7, 3)):
        n_r = int(np.prod(grid))
        all_c = np.arange(n_r, dtype=np.int32)
        neg = negate_box_cells(all_c, grid)
        assert neg.dtype == np.int32 and neg[0] == 0
        np.testing.assert_array_equal(negate_box_cells(neg, grid), all_c)
        c3 = np.unravel_index(all_c, grid)
        n3 = np.unravel_index(neg, grid)
        for ax, n in enumerate(grid):
            np.testing.assert_array_equal((c3[ax] + n3[ax]) % n, 0)

    # Sparse z_inversion_error: Hermitian -> ~0, broken -> >0.1, unclosed cells -> 1.0, empty -> 0.0.
    grid = (6, 6, 6)
    n_r = int(np.prod(grid))
    rng = np.random.default_rng(42)
    real_r = rng.standard_normal((2, 3, *grid))
    z_box = np.fft.fftn(real_r, axes=(-3, -2, -1), norm="forward").reshape(2, 3, n_r)
    all_c = np.arange(n_r, dtype=np.int32)
    assert btm.z_inversion_error(z_box, all_c, grid) < 1.0e-13
    assert btm.z_inversion_error(np.zeros((0, 3, n_r), np.complex128), all_c, grid) == 0.0
    assert btm.z_inversion_error(np.zeros((2, 3, n_r), np.complex128), all_c, grid) == 0.0

    # Non-Hermitian Z (imaginary real-space part) -> error > 0.1
    z_bad = z_box + 0.5j * np.fft.fftn(rng.standard_normal((2, 3, *grid)),
                                       axes=(-3, -2, -1), norm="forward").reshape(2, 3, n_r)
    assert btm.z_inversion_error(z_bad, all_c, grid) > 0.1

    # Cells not closed under -G -> returns 1.0 cleanly (disables real pairing).
    unclosed = np.array([0, 1, 2], dtype=np.int32)  # -1 = 5 is missing
    assert btm.z_inversion_error(z_box[:, :, unclosed], unclosed, grid) == 1.0
    # Out-of-box pad cell -> returns 1.0 cleanly.
    padded = np.array([0, n_r], dtype=np.int32)
    assert btm.z_inversion_error(z_box[:, :, :2], padded, grid) == 1.0
    # Device-array z_inversion_error matches host path to machine precision.
    assert btm.z_inversion_error(jnp.asarray(z_box), all_c, grid) < 1.0e-13
    np.testing.assert_allclose(
        btm.z_inversion_error(jnp.asarray(z_bad), all_c, grid),
        btm.z_inversion_error(z_bad, all_c, grid),
        rtol=1e-13, atol=1e-13,
    )


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("nb", [4, 16, 18])
def test_r2_lane5_add_tables_and_table_values_hlo_and_parity(is_complex, ns, nb):
    """add_tables & table_values have zero DUS/scatter/transpose/dot in CUDA HLO and exact parity."""
    rng = np.random.default_rng(701 + nb + 10 * ns + 100 * int(is_complex))
    n_sets, n_r = 2, 128
    theta0 = rng.standard_normal((n_sets, btm.N_LEFT, btm.N_ORB, n_r))
    spill0 = rng.uniform(0.0, 1.0, size=n_sets)
    weights = rng.standard_normal((n_sets, nb))
    if is_complex:
        funcs = rng.standard_normal((btm.N_ORB, nb, ns, n_r)) + 1j * rng.standard_normal(
            (btm.N_ORB, nb, ns, n_r))
    else:
        funcs = rng.standard_normal((btm.N_ORB, nb, ns, n_r))
    pull = rng.standard_normal((n_sets, btm.N_LEFT, btm.N_ORB, n_r))

    # Exact NumPy reference
    want_theta = theta0.copy()
    for i in range(btm.N_LEFT):
        prod = (np.sum(funcs[i].real * funcs.real + funcs[i].imag * funcs.imag, axis=-2)
                if is_complex else np.sum(funcs[i] * funcs, axis=-2))
        want_theta[:, i] += np.einsum("sb,jbr->sjr", weights, prod)
    rem = 2.0 * (funcs[15] - funcs[1])
    want_spill = spill0 + weights @ np.sum(np.mean(np.abs(rem) ** 2, axis=-1), axis=-1)
    want_tv = np.zeros((n_sets, nb), dtype=np.float64)
    for i in range(btm.N_LEFT):
        prod = (np.sum(funcs[i].real * funcs.real + funcs[i].imag * funcs.imag, axis=-2)
                if is_complex else np.sum(funcs[i] * funcs, axis=-2))
        want_tv += np.einsum("ejr,jbr->eb", pull[:, i], prod)

    got_theta, got_spill = btm.add_tables(
        jnp.asarray(theta0), jnp.asarray(spill0), jnp.asarray(funcs), jnp.asarray(weights))
    got_tv = btm.table_values(jnp.asarray(pull), jnp.asarray(funcs))
    np.testing.assert_allclose(np.asarray(got_theta), want_theta, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(got_spill), want_spill, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(got_tv), want_tv, rtol=1e-12, atol=1e-12)

    if nb == 16:
        fn_add = jax.jit(btm.add_tables, donate_argnums=(0, 1))
        hlo_add = fn_add.trace(
            jax.ShapeDtypeStruct((n_sets, btm.N_LEFT, btm.N_ORB, n_r), jnp.float64),
            jax.ShapeDtypeStruct((n_sets,), jnp.float64),
            jax.ShapeDtypeStruct((btm.N_ORB, nb, ns, n_r), jnp.complex128 if is_complex else jnp.float64),
            jax.ShapeDtypeStruct((n_sets, nb), jnp.float64),
        ).lower(lowering_platforms=("cuda",)).as_text("hlo")
        for forbidden in ("dynamic-update-slice", "scatter", "transpose(", "dot("):
            assert forbidden not in hlo_add, f"unexpected {forbidden} in add_tables HLO"
        fn_tv = jax.jit(btm.table_values)
        hlo_tv = fn_tv.trace(
            jax.ShapeDtypeStruct((n_sets, btm.N_LEFT, btm.N_ORB, n_r), jnp.float64),
            jax.ShapeDtypeStruct((btm.N_ORB, nb, ns, n_r), jnp.complex128 if is_complex else jnp.float64),
        ).lower(lowering_platforms=("cuda",)).as_text("hlo")
        for forbidden in ("dynamic-update-slice", "scatter", "transpose(", "dot("):
            assert forbidden not in hlo_tv, f"unexpected {forbidden} in table_values HLO"


def test_r2_lane5_sphere_kernels_own_atoms_p4_vs_p1_and_dummy_ranks():
    """OwnAtoms stacked path + fused tier program match P=1 vs P=4 (including n_atoms < P dummy ranks)."""
    toy = _toy(1)
    ham, points = _hamiltonian(toy, 3.3, True)
    n = len(toy.f)
    weights = np.broadcast_to(toy.f, (2, n)).reshape(1, -1) / len(toy.states)
    u_list = [np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index])
              for g in _functions(toy, ham)]
    u = np.moveaxis(np.concatenate(u_list, axis=1), 3, 0)
    n_s = u.shape[-1]
    idx_pad = np.zeros((2, n_s), dtype=np.int32)
    pos_pad = np.zeros((2, n_s, 3), dtype=np.float64)
    b_list, c_list = [], []
    atoms_legacy = []
    for a, (idx, pos) in enumerate(points):
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        pad = n_s - len(idx)
        idx_pad[a, :len(idx)] = idx
        pos_pad[a, :len(idx)] = pos
        b_list.append(np.pad(b.real, ((0, 0), (0, pad))))
        c_list.append(c)
        atoms_legacy.append((a, idx, pos, b, c))
        u[a, ..., len(idx):] = 0.0
    k_of = np.repeat(np.arange(len(toy.kpts)), n)
    band_of = np.tile(np.arange(n), len(toy.kpts))
    eps = np.concatenate([st[4] for st in toy.states])

    # P=1 reference with host u + complex-b OwnAtoms
    b_p1, k_p1, st_p1, lo_p1 = btm.sphere_kernels(
        (np.array(toy.kpts), k_of, eps, u), _own_atoms(atoms_legacy, n_s),
        n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s, weights=weights, band_of=band_of)
    assert isinstance(st_p1.g, jax.Array) and isinstance(st_p1.fold, jax.Array)

    # P=1 with OwnAtoms stacked on device + gathered_index_pos
    own_p1 = btm.OwnAtoms(
        (0, 1), idx_pad, pos_pad,
        jnp.asarray(np.stack(b_list, axis=0)),
        jnp.asarray(np.stack(c_list, axis=0)),
    )
    b_own, k_own, st_own, lo_own = btm.sphere_kernels(
        (np.array(toy.kpts), k_of, eps, jnp.asarray(u)), own_p1,
        n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s, weights=weights, band_of=band_of,
        gathered_index_pos=(idx_pad, pos_pad))
    assert lo_own == pytest.approx(lo_p1, rel=1e-12, abs=1e-12)
    for a in range(2):
        for kappa in range(3):
            m_ref = b_p1.basis[a] @ k_p1[0, kappa, a] @ b_p1.basis[a].T
            m_got = b_own.basis[a] @ k_own[0, kappa, a] @ b_own.basis[a].T
            np.testing.assert_allclose(m_got, m_ref, rtol=1e-11, atol=1e-12 * np.abs(m_ref).max())

    # Simulate P=4 with n_atoms=2 < P (ranks 0,1 own atoms 0,1; ranks 2,3 own dummy None atoms!).
    # Use a shared two-pass max across the 4 ranks just like cross-rank reduce_scalar_processes / pmax.
    b_zero = np.zeros_like(b_list[0])
    c_zero = np.zeros_like(c_list[0])
    u_zero = np.zeros_like(u[0])
    p1_rank = int(b_p1.basis.shape[-1])
    per_rank_b, per_rank_k = {}, {}
    for rank in range(4):
        if rank < 2:
            own_r = btm.OwnAtoms(
                (rank,), idx_pad[rank:rank + 1], pos_pad[rank:rank + 1],
                jnp.asarray(b_list[rank:rank + 1]), jnp.asarray(c_list[rank:rank + 1]))
            u_r = jnp.asarray(u[rank:rank + 1])
        else:
            own_r = btm.OwnAtoms(
                (None,), idx_pad[:1], pos_pad[:1],
                jnp.asarray(b_zero[None]), jnp.asarray(c_zero[None]))
            u_r = jnp.asarray(u_zero[None])
        # Simulate cross-rank agreed max(need) == p1_rank (while preserving real finiteness/left_out checks).
        def _sim_reduce(val, op):
            if op == "max" and isinstance(val, int):
                return max(val, p1_rank)
            return val
        br, kr, _, lor = btm.sphere_kernels(
            (np.array(toy.kpts), k_of, eps, u_r), own_r,
            n_atoms=1, n_r=N**3, e_ref=E_REF, n_s=n_s, weights=weights, band_of=band_of,
            reduce=_sim_reduce,
            gather=lambda vals, _nums: np.stack(vals),
            gathered_index_pos=(idx_pad[:1], pos_pad[:1]))
        assert np.isfinite(br.basis).all() and np.isfinite(kr).all() and np.isfinite(lor)
        if rank < 2:
            per_rank_b[rank] = br.basis[0]
            per_rank_k[rank] = kr[0, :, 0]
        else:
            np.testing.assert_array_equal(kr, 0.0)
    for a in range(2):
        for kappa in range(3):
            m_p1 = b_p1.basis[a] @ k_p1[0, kappa, a] @ b_p1.basis[a].T
            m_p4 = per_rank_b[a] @ per_rank_k[a][kappa] @ per_rank_b[a].T
            np.testing.assert_allclose(m_p4, m_p1, rtol=1e-8, atol=1e-9 * np.abs(m_p1).max())
            assert np.linalg.norm(m_p4 - m_p1) <= 2.0e-9 * np.linalg.norm(m_p1)


def test_r3_lane3_ill_conditioned_atom_kernel_qr_overlap_cap_and_nan_metrics(monkeypatch, cpu_mesh_2x2):
    """Verify P1-1 QR range-finder on kappa(f)~1e7, P1-2 overlap block HBM cap,
    NaN-safe _sphere_tier_metrics_body, non-donated _reduce_sum_vec_program, and dev_cap a_batch."""
    import runtime.tiles as tiles
    from jax.sharding import NamedSharding, PartitionSpec as P

    rng = np.random.default_rng(909)

    # 1. P1-1: Ill-conditioned f (kappa ~ 1e7) in BOTH n_s > m_dim and n_s <= m_dim branches
    #    must produce strictly finite, accurate basis & kernel (normal-equation Cholesky would NaN).
    for n_s_ic, n_local_ic, n_b_ic in ((96, 4, 6), (20, 4, 6)):
        n_i_ic, n_sets_ic, rank_ic = 6, 2, 12
        # Build phi and b so f = (phi * b_tilde) has condition number ~ 1e7.
        q_s, _ = np.linalg.qr(rng.standard_normal((n_s_ic, max(n_local_ic, n_b_ic))))
        phi_ic = (q_s[:, :n_local_ic] * np.geomspace(1.0, 1.0e-7, n_local_ic)).T.copy()
        b_ic = (q_s[:, :n_b_ic] * np.geomspace(1.0, 1.0e-3, n_b_ic)).T.copy()
        g_ic = rng.standard_normal((2, n_i_ic, 1, n_local_ic))
        c_raw = rng.standard_normal((3, 1, 1, n_b_ic, n_b_ic))
        c_ic = (0.5 * (c_raw + np.swapaxes(c_raw, -1, -2))).astype(np.complex128)
        w_ic = rng.uniform(0.1, 1.0, size=(n_sets_ic, n_i_ic))
        sh_ic = rng.uniform(0.5, 2.0, size=(n_i_ic,))
        out = btm._atom_kernel_body(
            jnp.asarray(phi_ic[None]), jnp.asarray(g_ic[None]),
            jnp.asarray(w_ic), jnp.asarray(sh_ic),
            jnp.asarray(b_ic[None]), jnp.asarray(c_ic[None]),
            jnp.asarray(float(N**3)),
            n_local=n_local_ic, n_probe=16, rank=rank_ic, phi_is_weighted=False,
        )
        for key_name in ("basis", "kernel", "weight", "fold", "kernel_err"):
            arr = np.asarray(out[key_name])
            assert np.isfinite(arr).all(), f"non-finite {key_name} for n_s={n_s_ic}"
        assert float(out["kernel_err"][0]) < 1.0e-6

    # Verify dead custom helpers were deleted and rank-deficient _orth_tilde_qr stays finite.
    for dead_name in ("_chol_whiten_branchless", "_orth_tilde_chol", "_inverse_root"):
        assert not hasattr(btm, dead_name), f"dead helper {dead_name} should be removed"
    rank_def = jnp.zeros((2, 16, 64), dtype=jnp.float64).at[:, :3, :16].set(
        jnp.asarray(rng.standard_normal((2, 3, 16))))
    orth_q = btm._orth_tilde_qr(rank_def, 16)
    assert np.isfinite(np.asarray(orth_q)).all()

    # 2. P1-2: _max_atom_projector_overlap_device caps blocks accounting for n_beta (ua/ub + part).
    n_at_ov, n_beta_ov, n_s_ov, n_r_ov = 12, 24, 32, 128
    idx_ov = np.stack([(np.arange(n_s_ov) + 4 * a) % n_r_ov for a in range(n_at_ov)]).astype(np.int32)
    beta_ov = rng.standard_normal((n_at_ov, n_beta_ov, n_s_ov))
    cov_ov = btm.cover_table(idx_ov, [n_s_ov] * n_at_ov, n_r_ov)
    proj_ov = btm.Projectors(
        jnp.asarray(idx_ov), jnp.zeros((n_at_ov, n_s_ov, 3)),
        jnp.asarray(beta_ov), jnp.zeros((n_at_ov, 1, 1, n_beta_ov, n_beta_ov)),
        jnp.asarray(cov_ov),
    )
    ref_ov = btm.max_atom_projector_overlap(proj_ov, beta_host=beta_ov, cover_host=cov_ov)
    call_shapes = []
    real_prog = btm._overlap_block_gemm_program()

    def _recording_prog(beta_d, sa_d, sb_d):
        call_shapes.append(tuple(int(d) for d in sa_d.shape))
        return real_prog(beta_d, sa_d, sb_d)

    with monkeypatch.context() as mp:
        # Budget large enough for 16 blocks at n_beta=24 (16 * (16*32*24 + 8*24^2) = ~270 KiB),
        # small enough to force multiple chunks (whereas old 8*blk budget would run 1 giant call).
        mp.setattr(tiles, "PJRT_DOUBLE_BUF_BYTES", 300 << 10)
        mp.setattr(btm, "_overlap_block_gemm_program", lambda: _recording_prog)
        import lxkit
        mp.setattr(lxkit, "device_vendor", lambda _dev: "cuda")
        got_ov = btm.max_atom_projector_overlap(proj_ov, cover_host=cov_ov)
    assert got_ov == pytest.approx(ref_ov, rel=1e-12)
    assert len(call_shapes) >= 2 and all(sh[0] <= 16 for sh in call_shapes), call_shapes

    # 3. Critic P1: _sphere_tier_metrics_body keeps metrics[1:4] finite when NaN appears.
    w_nan = jnp.array([[1.0, 0.5, jnp.nan], [1.0, 0.2, 0.1]])
    b_ok = jnp.ones((2, 4, 3))
    k_ok = jnp.ones((2, 1, 3, 3, 3))
    lo_nan = jnp.array([jnp.nan, 0.01])
    ke_nan = jnp.array([0.02, jnp.nan])
    # Live atom 0 has NaN -> not_finite == 1.0 AND metrics[1:4] strictly finite.
    m_live_nan = np.asarray(btm._sphere_tier_metrics_body(
        jnp.array([True, True]), w_nan, b_ok, k_ok, lo_nan, ke_nan, jnp.asarray(1e-3)))
    assert m_live_nan[0] == 1.0 and np.isfinite(m_live_nan[1:]).all()
    # Padded atom 0 has NaN, live atom 1 is clean -> not_finite == 0.0 AND metrics[1:4] finite.
    m_pad_nan = np.asarray(btm._sphere_tier_metrics_body(
        jnp.array([False, True]), w_nan, b_ok, k_ok,
        jnp.array([jnp.nan, 0.01]), jnp.array([jnp.nan, 0.02]), jnp.asarray(1e-3)))
    assert m_pad_nan[0] == 0.0 and m_pad_nan[2] == pytest.approx(0.01) and m_pad_nan[3] == pytest.approx(0.02)

    # 4. Critic P1: _reduce_sum_vec_program does NOT donate/delete input buffer.
    vec = jax.device_put(jnp.arange(12, dtype=jnp.float64).reshape(4, 3),
                         NamedSharding(cpu_mesh_2x2, P(("x", "y"), None)))
    summed = btm._reduce_sum_vec_program(cpu_mesh_2x2)(vec)
    assert not vec.is_deleted()
    np.testing.assert_allclose(np.asarray(summed), np.arange(12, dtype=np.float64).reshape(4, 3).sum(axis=0))

    # 5. Finding A: dev_cap allows a_batch == n_own fused call even when work_per_atom > TILE_BYTES.
    toy = _toy(1)
    ham, points = _hamiltonian(toy, 3.3, True)
    n = len(toy.f)
    weights = np.broadcast_to(toy.f, (2, n)).reshape(1, -1) / len(toy.states)
    u_list = [np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index])
              for g in _functions(toy, ham)]
    u = np.moveaxis(np.concatenate(u_list, axis=1), 3, 0)
    n_s = u.shape[-1]
    idx_pad = np.zeros((2, n_s), dtype=np.int32)
    pos_pad = np.zeros((2, n_s, 3), dtype=np.float64)
    b_list, c_list = [], []
    for a, (idx, pos) in enumerate(points):
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        pad = n_s - len(idx)
        idx_pad[a, :len(idx)] = idx
        pos_pad[a, :len(idx)] = pos
        b_list.append(np.pad(b.real, ((0, 0), (0, pad))))
        c_list.append(c)
        u[a, ..., len(idx):] = 0.0
    own_dev = btm.OwnAtoms((0, 1), idx_pad, pos_pad,
                           jnp.asarray(np.stack(b_list)), jnp.asarray(np.stack(c_list)))
    k_of = np.repeat(np.arange(len(toy.kpts)), n)
    band_of = np.tile(np.arange(n), len(toy.kpts))
    eps = np.concatenate([st[4] for st in toy.states])
    seen_n_cols = []
    real_atom_prog = btm._atom_kernels_program

    def _spy_atom_prog(n_columns):
        seen_n_cols.append(int(n_columns))
        return real_atom_prog(n_columns)

    with monkeypatch.context() as mp:
        # Shrink TILE_BYTES tiny while keeping static_cap_bytes large: device u routes cleanly through _atom_kernels_program.
        mp.setattr(tiles, "TILE_BYTES", 1024)
        mp.setattr(tiles, "static_cap_bytes", lambda _frac, default=0: 512 << 20)
        mp.setattr(btm, "_atom_kernels_program", _spy_atom_prog)
        b_sp, k_sp, _, lo_sp = btm.sphere_kernels(
            (np.array(toy.kpts), k_of, eps, jnp.asarray(u)), own_dev,
            n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s, weights=weights, band_of=band_of,
            gathered_index_pos=(idx_pad, pos_pad))
    assert seen_n_cols and np.isfinite(b_sp.basis).all() and np.isfinite(k_sp).all() and np.isfinite(lo_sp)

    # 6. atom_state_values parity for real g (real_gamma) and complex g (ns=1, 2) with None padding.
    for g_cplx, ns_v in ((False, 1), (True, 1), (True, 2)):
        n_at_v, n_i_v, n_loc_v, n_bv, r_v, n_ev = 3, 10, 5, 6, 4, 2
        pull_v = rng.standard_normal((n_ev, 3, n_at_v, r_v, r_v))
        fold_v = rng.standard_normal((n_at_v + 1, n_loc_v, n_bv, r_v))
        c_v = rng.standard_normal((n_at_v + 1, 3, ns_v, ns_v, n_bv, n_bv)) + 1j * rng.standard_normal(
            (n_at_v + 1, 3, ns_v, ns_v, n_bv, n_bv))
        g_v = rng.standard_normal((n_at_v + 1, 2, n_i_v, ns_v, n_loc_v))
        if g_cplx:
            g_v = g_v + 1j * rng.standard_normal((n_at_v + 1, 2, n_i_v, ns_v, n_loc_v))
        sh_v = rng.uniform(0.3, 2.0, size=(n_i_v,))
        st_v = btm.AtomStates((0, 1, 2, None), jnp.asarray(g_v), jnp.asarray(fold_v),
                              jnp.asarray(c_v), sh_v, N**3)
        got_v = btm.atom_state_values(jnp.asarray(pull_v), st_v)
        # Explicit reference loop over _POWERS on live atoms 0..2.
        d_ref = np.asarray(btm._pair_coefficients(jnp.asarray(sh_v)))
        want_v = np.zeros((n_ev, n_i_v), dtype=np.float64)
        for a in range(n_at_v):
            p_a = 0.5 * (pull_v[:, :, a] + np.swapaxes(pull_v[:, :, a], -1, -2))
            half_a = np.einsum("axr,ekrq->ekaxq", fold_v[a], p_a)
            cf_a = np.einsum("mstxy,byq->mstbxq", c_v[a], fold_v[a])
            for n_p, (kap, m_p) in enumerate(btm._POWERS):
                core_a = np.einsum("eaxq,stbxq->estab", half_a[:, kap - 1], cf_a[m_p - 1])
                kg_a = np.einsum("estab,zitb->ezisa", core_a, g_v[a])
                pp = np.einsum("isa,eisa->ei", np.conj(g_v[a, 0]), kg_a[:, 0]).real
                pr = np.einsum("isa,eisa->ei", np.conj(g_v[a, 0]), kg_a[:, 1]).real
                rr = np.einsum("isa,eisa->ei", np.conj(g_v[a, 1]), kg_a[:, 1]).real
                want_v += d_ref[n_p, 0] * pp + 2.0 * d_ref[n_p, 1] * pr + d_ref[n_p, 2] * rr
        want_v /= (N**3) ** 2
        np.testing.assert_allclose(got_v, want_v, rtol=1e-13, atol=1e-13 * np.abs(want_v).max())


def test_r4_orth_tilde_qr_uses_batched_chol_qr2_and_matches_exact_qr(monkeypatch):
    """_orth_tilde_qr routes through distrib_la.batched_chol_qr2 and matches exact QR (< 1e-13)
    across full-rank, rank-deficient, ill-conditioned, n_s < n_local, and all-zero atoms."""
    import distrib_la

    rng = np.random.default_rng(20261228)
    calls = []
    real_chol_qr2 = distrib_la.batched_chol_qr2

    def _spy_chol_qr2(a, **kw):
        calls.append((tuple(int(d) for d in a.shape), dict(kw)))
        return real_chol_qr2(a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "batched_chol_qr2", _spy_chol_qr2)

        # 1. Full-rank well-conditioned batch (hits CholQR2 fast path)
        a_full = rng.standard_normal((3, 12, 48))
        got_full = np.asarray(btm._orth_tilde_qr(jnp.asarray(a_full), 12))
        assert got_full.shape == (3, 12, 48)
        for i in range(3):
            q_ref = np.linalg.qr(a_full[i].T, mode="reduced")[0].T
            np.testing.assert_allclose(got_full[i] @ got_full[i].T, np.eye(12), atol=1e-13)
            np.testing.assert_allclose(got_full[i].T @ got_full[i], q_ref.T @ q_ref, atol=1e-13)

        # 2. Rank-deficient batch (automatic QR fallback inside batched_chol_qr2)
        a_rd = np.zeros((2, 12, 48))
        a_rd[:, :4, :] = rng.standard_normal((2, 4, 48))
        got_rd = np.asarray(btm._orth_tilde_qr(jnp.asarray(a_rd), 12))
        assert got_rd.shape == (2, 12, 48) and np.isfinite(got_rd).all()
        for i in range(2):
            q_ref = np.linalg.qr(a_rd[i].T, mode="reduced")[0].T
            np.testing.assert_allclose(got_rd[i] @ got_rd[i].T, np.eye(12), atol=1e-13)
            # Row span contains the 4 nonzero rows identically to exact QR.
            proj = got_rd[i].T @ got_rd[i]
            np.testing.assert_allclose(a_rd[i] @ proj, a_rd[i], atol=1e-13)
            np.testing.assert_allclose(got_rd[i, :4].T @ got_rd[i, :4], q_ref[:4].T @ q_ref[:4], atol=1e-13)

        # 3. Ill-conditioned (kappa = 1e12)
        u_ic, _ = np.linalg.qr(rng.standard_normal((48, 10)))
        v_ic, _ = np.linalg.qr(rng.standard_normal((10, 10)))
        a_ic = ((u_ic * np.geomspace(1.0, 1e-12, 10)) @ v_ic.T).T[None]
        got_ic = np.asarray(btm._orth_tilde_qr(jnp.asarray(a_ic), 10))
        q_ic_ref = np.linalg.qr(a_ic[0].T, mode="reduced")[0].T
        np.testing.assert_allclose(got_ic[0] @ got_ic[0].T, np.eye(10), atol=1e-13)
        np.testing.assert_allclose(got_ic[0].T @ got_ic[0], q_ic_ref.T @ q_ic_ref, atol=1e-13)

        # 4. n_s < n_local (zero-padded trailing rows)
        a_small = rng.standard_normal((2, 12, 7))
        got_small = np.asarray(btm._orth_tilde_qr(jnp.asarray(a_small), 12))
        assert got_small.shape == (2, 12, 7)
        for i in range(2):
            np.testing.assert_allclose(got_small[i, :7] @ got_small[i, :7].T, np.eye(7), atol=1e-13)
            np.testing.assert_array_equal(got_small[i, 7:], 0.0)

        # 5. Mixed live + all-zero (dead/local-only) atom + NaN propagation
        a_mix = np.stack([a_full[0], np.zeros((12, 48))], axis=0)
        got_mix = np.asarray(btm._orth_tilde_qr(jnp.asarray(a_mix), 12))
        np.testing.assert_allclose(got_mix[0] @ got_mix[0].T, np.eye(12), atol=1e-13)
        np.testing.assert_array_equal(got_mix[1], 0.0)

        a_nan = np.stack([a_full[0], np.full((12, 48), np.nan)], axis=0)
        got_nan = np.asarray(btm._orth_tilde_qr(jnp.asarray(a_nan), 12))
        np.testing.assert_allclose(got_nan[0] @ got_nan[0].T, np.eye(12), atol=1e-13)
        assert np.isnan(got_nan[1]).all()

    assert len(calls) == 6 and all(kw.get("return_r") is False for _, kw in calls)


def test_r4_atom_kernel_body_batch_parity_and_edge_cases(monkeypatch):
    """Non-dilationary single-eigh_local direct Rayleigh-Ritz eliminates Jordan-Wielandt dilation
    and 10^4x normal-equation amplification: a_batch=1 vs a_batch=2 parity (< 1e-12) across
    n_s > m_dim and n_s <= m_dim, Toy P=4 vs P=1 parity (< 1e-12), n_s < rank (k_v < rank),
    rank-deficient / local-only (c == 0) zero padding, and NaN propagation."""
    import distrib_la

    assert not hasattr(btm, "_masked_chol_orth"), "_masked_chol_orth should be removed"
    rng = np.random.default_rng(20261229)

    # 1. a_batch=1 vs a_batch=2 parity on ill-conditioned spectrum crossing old 3.16e-7 cliff,
    #    in BOTH n_s > m_dim and n_s <= m_dim regimes.
    for label, n_s_c, n_loc_c, n_b_c, rank_c in (
        ("n_s>m_dim", 128, 6, 9, 32),    # m_dim = 54 < n_s = 128
        ("n_s<=m_dim", 48, 8, 9, 32),    # m_dim = 72 >= n_s = 48
    ):
        n_i_c, n_sets_c = 6, 2
        phi = np.zeros((2, n_loc_c, n_s_c))
        b_arr = np.zeros((2, n_b_c, n_s_c))
        for a in range(2):
            qp, _ = np.linalg.qr(rng.standard_normal((n_s_c, n_loc_c)))
            qb, _ = np.linalg.qr(rng.standard_normal((n_s_c, n_b_c)))
            # Deliberately place modes spanning 1.0 .. 1e-7 across old ev/ev[0] ~ 1e-13 cliff!
            phi[a] = (qp * np.geomspace(1.0, 1.0e-7, n_loc_c)).T
            b_arr[a] = (qb * np.geomspace(1.0, 1.0e-4, n_b_c)).T
        g_arr = (rng.standard_normal((2, 2, n_i_c, 1, n_loc_c))
                 + 1j * rng.standard_normal((2, 2, n_i_c, 1, n_loc_c)))
        c_raw = rng.standard_normal((2, 3, 1, 1, n_b_c, n_b_c))
        c_arr = (0.5 * (c_raw + np.swapaxes(c_raw, -1, -2))).astype(np.complex128)
        w_arr = rng.uniform(0.1, 1.0, size=(n_sets_c, n_i_c))
        sh_arr = rng.uniform(0.5, 2.0, size=(n_i_c,))
        nr = jnp.asarray(float(N**3))

        fn = btm._atom_kernel_program(n_loc_c, 16, rank_c, phi_is_weighted=False)
        o2 = fn(jnp.asarray(phi), jnp.asarray(g_arr), jnp.asarray(w_arr),
                jnp.asarray(sh_arr), jnp.asarray(b_arr), jnp.asarray(c_arr), nr)
        for a in range(2):
            o1 = fn(jnp.asarray(phi[a:a + 1]), jnp.asarray(g_arr[a:a + 1]),
                    jnp.asarray(w_arr), jnp.asarray(sh_arr),
                    jnp.asarray(b_arr[a:a + 1]), jnp.asarray(c_arr[a:a + 1]), nr)
            for p in range(n_sets_c):
                for kap in range(3):
                    m2 = np.asarray(o2["basis"][a] @ o2["kernel"][a, p, kap] @ o2["basis"][a].T)
                    m1 = np.asarray(o1["basis"][0] @ o1["kernel"][0, p, kap] @ o1["basis"][0].T)
                    rel = np.linalg.norm(m2 - m1) / max(np.linalg.norm(m2), 1.0e-30)
                    assert rel < 1.0e-12, f"{label} atom={a} set={p} kap={kap}: rel={rel:.3e}"

    # 2. Toy crystal P=4 (a_batch=1) vs P=1 (a_batch=2) parity must be < 1e-12 (was ~6.4e-10).
    toy = _toy(1)
    ham, points = _hamiltonian(toy, 3.3, True)
    n = len(toy.f)
    weights = np.broadcast_to(toy.f, (2, n)).reshape(1, -1) / len(toy.states)
    u_list = [np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index])
              for g in _functions(toy, ham)]
    u = np.moveaxis(np.concatenate(u_list, axis=1), 3, 0)
    n_s = u.shape[-1]
    idx_pad = np.zeros((2, n_s), dtype=np.int32)
    pos_pad = np.zeros((2, n_s, 3), dtype=np.float64)
    b_list, c_list = [], []
    for a, (idx, pos) in enumerate(points):
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        pad = n_s - len(idx)
        idx_pad[a, :len(idx)] = idx
        pos_pad[a, :len(idx)] = pos
        b_list.append(np.pad(b.real, ((0, 0), (0, pad))))
        c_list.append(c)
        u[a, ..., len(idx):] = 0.0
    k_of = np.repeat(np.arange(len(toy.kpts)), n)
    band_of = np.tile(np.arange(n), len(toy.kpts))
    eps = np.concatenate([st[4] for st in toy.states])
    own_p1 = btm.OwnAtoms((0, 1), idx_pad, pos_pad,
                          jnp.asarray(np.stack(b_list)), jnp.asarray(np.stack(c_list)))
    b_p1, k_p1, _, _ = btm.sphere_kernels(
        (np.array(toy.kpts), k_of, eps, jnp.asarray(u)), own_p1,
        n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s, weights=weights, band_of=band_of,
        gathered_index_pos=(idx_pad, pos_pad))
    p1_rank = int(b_p1.basis.shape[-1])
    for a in range(2):
        own_r = btm.OwnAtoms((a,), idx_pad[a:a + 1], pos_pad[a:a + 1],
                             jnp.asarray(b_list[a:a + 1]), jnp.asarray(c_list[a:a + 1]))
        br, kr, _, _ = btm.sphere_kernels(
            (np.array(toy.kpts), k_of, eps, jnp.asarray(u[a:a + 1])), own_r,
            n_atoms=1, n_r=N**3, e_ref=E_REF, n_s=n_s, weights=weights, band_of=band_of,
            reduce=lambda val, op: max(val, p1_rank) if (op == "max" and isinstance(val, int)) else val,
            gather=lambda vals, _nums: np.stack(vals),
            gathered_index_pos=(idx_pad[:1], pos_pad[:1]))
        for kap in range(3):
            m_p1 = b_p1.basis[a] @ k_p1[0, kap, a] @ b_p1.basis[a].T
            m_p4 = br.basis[0] @ kr[0, kap, 0] @ br.basis[0].T
            rel = np.linalg.norm(m_p4 - m_p1) / np.linalg.norm(m_p1)
            assert rel < 1.0e-12, f"Toy P=4 vs P=1 atom={a} kap={kap}: rel={rel:.3e}"

    # 3. Single non-dilationary eigh_local spy + n_s < rank (k_v < rank) + local-only (c == 0).
    n_s_e, n_loc_e, n_b_e, rank_e, n_i_e, n_sets_e = 10, 4, 6, 24, 5, 2
    phi_e = rng.standard_normal((2, n_loc_e, n_s_e))
    b_e = rng.standard_normal((2, n_b_e, n_s_e))
    g_e = rng.standard_normal((2, 2, n_i_e, 1, n_loc_e)) + 1j * rng.standard_normal((2, 2, n_i_e, 1, n_loc_e))
    c_raw_e = rng.standard_normal((2, 3, 1, 1, n_b_e, n_b_e))
    c_e = (0.5 * (c_raw_e + np.swapaxes(c_raw_e, -1, -2))).astype(np.complex128)
    c_e[1] = 0.0  # atom 1 is local-only (c == 0, non-zero b/phi)
    w_e = rng.uniform(0.1, 1.0, size=(n_sets_e, n_i_e))
    sh_e = rng.uniform(0.5, 2.0, size=(n_i_e,))
    eigh_shapes = []
    real_eigh = distrib_la.eigh_local

    def _spy_eigh(mat):
        eigh_shapes.append(tuple(int(d) for d in mat.shape))
        assert bool(jnp.all(jnp.isfinite(mat))), "eigh_local must never receive NaN"
        return real_eigh(mat)

    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "eigh_local", _spy_eigh)
        out_e = btm._atom_kernel_body(
            jnp.asarray(phi_e), jnp.asarray(g_e), jnp.asarray(w_e), jnp.asarray(sh_e),
            jnp.asarray(b_e), jnp.asarray(c_e), jnp.asarray(float(N**3)),
            n_local=n_loc_e, n_probe=8, rank=rank_e, phi_is_weighted=False,
        )
    # Exactly ONE eigh_local call of non-dilationary shape (2, k_v=10, k_v=10).
    assert eigh_shapes == [(2, n_s_e, n_s_e)], eigh_shapes
    assert out_e["basis"].shape == (2, n_s_e, rank_e)
    assert out_e["kernel"].shape == (2, n_sets_e, 3, rank_e, rank_e)
    assert out_e["weight"].shape == (2, rank_e)
    assert out_e["fold"].shape == (2, n_loc_e, n_b_e, rank_e)
    for k_name in ("basis", "kernel", "weight", "fold", "kernel_err"):
        assert np.isfinite(np.asarray(out_e[k_name])).all(), f"non-finite {k_name}"
    # Atom 0 has at most k_v = n_s_e = 10 active modes; trailing columns are exact zero.
    np.testing.assert_allclose(np.asarray(out_e["basis"][0, :, :n_s_e]).T
                               @ np.asarray(out_e["basis"][0, :, :n_s_e]), np.eye(n_s_e), atol=1e-12)
    np.testing.assert_array_equal(np.asarray(out_e["basis"][0, :, n_s_e:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_e["weight"][0, n_s_e:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_e["kernel"][0, :, :, n_s_e:, :]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_e["kernel"][0, :, :, :, n_s_e:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_e["fold"][0, :, :, n_s_e:]), 0.0)
    # Atom 1 (c == 0) has strictly zero basis, kernel, weight, fold, and kernel_err.
    np.testing.assert_array_equal(np.asarray(out_e["basis"][1]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_e["kernel"][1]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_e["weight"][1]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_e["fold"][1]), 0.0)
    assert float(out_e["kernel_err"][1]) == 0.0

    # 4. Rank-deficient active subspace (n_s=48 >= rank=24, exact low rank <= 3) + NaN propagation
    #    (NaN on atom 1 poisons all 5 outputs on atom 1 without passing NaN into eigh_local
    #    or contaminating healthy atom 0).
    n_s_rd, n_loc_rd, n_b_rd, rank_rd = 48, 6, 6, 24
    phi_rd = rng.standard_normal((2, n_loc_rd, n_s_rd))
    b_rd = rng.standard_normal((2, n_b_rd, n_s_rd))
    g_rd = (rng.standard_normal((2, 2, n_i_e, 1, n_loc_rd))
            + 1j * rng.standard_normal((2, 2, n_i_e, 1, n_loc_rd)))
    # Rank-1 projector coupling c (so K has exact low rank <= 6 < rank_rd=24).
    u_c = rng.standard_normal((2, 3, n_b_rd, 1))
    c_rd = (u_c @ np.swapaxes(u_c, -1, -2))[:, :, None, None, :, :].astype(np.complex128)
    eigh_shapes.clear()
    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "eigh_local", _spy_eigh)
        out_rd = btm._atom_kernel_body(
            jnp.asarray(phi_rd), jnp.asarray(g_rd), jnp.asarray(w_e), jnp.asarray(sh_e),
            jnp.asarray(b_rd), jnp.asarray(c_rd), jnp.asarray(float(N**3)),
            n_local=n_loc_rd, n_probe=8, rank=rank_rd, phi_is_weighted=False,
        )
    assert len(eigh_shapes) == 1 and eigh_shapes[0] == (2, n_s_rd, n_s_rd), eigh_shapes
    assert float(out_rd["kernel_err"][0]) < 1.0e-12
    # Active basis columns are orthonormal and inactive columns are exact zero -> B^T B is idempotent.
    b_rd0 = np.asarray(out_rd["basis"][0])
    gram_b0 = b_rd0.T @ b_rd0
    np.testing.assert_allclose(gram_b0 @ gram_b0, gram_b0, atol=1e-12)

    # Inject NaN into atom 1's phi: eigh_local still sees strictly finite inputs, atom 0 stays
    # finite and matches out_rd, and all 5 outputs on atom 1 are NaN.
    phi_nan = phi_rd.copy()
    phi_nan[1, 0, 0] = np.nan
    eigh_shapes.clear()
    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "eigh_local", _spy_eigh)
        out_nan = btm._atom_kernel_body(
            jnp.asarray(phi_nan), jnp.asarray(g_rd), jnp.asarray(w_e), jnp.asarray(sh_e),
            jnp.asarray(b_rd), jnp.asarray(c_rd), jnp.asarray(float(N**3)),
            n_local=n_loc_rd, n_probe=8, rank=rank_rd, phi_is_weighted=False,
        )
    assert len(eigh_shapes) == 1
    for k_name in ("basis", "kernel", "weight", "fold", "kernel_err"):
        arr_n = np.asarray(out_nan[k_name])
        assert np.isfinite(arr_n[0]).all(), f"atom 0 contaminated on {k_name}"
        assert np.isnan(arr_n[1]).all(), f"atom 1 NaN not propagated on {k_name}"
    np.testing.assert_allclose(np.asarray(out_nan["weight"][0]), np.asarray(out_rd["weight"][0]), atol=1e-12)


def test_r4_atom_state_values_tile_units_equal_width_chunking(monkeypatch):
    """atom_state_values uses runtime.tiles.tile_units with equal-width clamped chunks
    (1 unique batch shape / 1 compile even when n_own % chunk != 0) and exact parity (< 1e-13)."""
    import runtime.tiles as tiles

    rng = np.random.default_rng(20261230)
    n_at, n_own, n_i, n_loc, n_b, r, n_e, ns = 5, 7, 8, 5, 6, 4, 2, 1
    own = (0, 1, 2, None, 3, 4, None)
    pull = rng.standard_normal((n_e, 3, n_at, r, r))
    fold = rng.standard_normal((n_own, n_loc, n_b, r))
    c_arr = (rng.standard_normal((n_own, 3, ns, ns, n_b, n_b))
             + 1j * rng.standard_normal((n_own, 3, ns, ns, n_b, n_b)))
    g_arr = (rng.standard_normal((n_own, 2, n_i, ns, n_loc))
             + 1j * rng.standard_normal((n_own, 2, n_i, ns, n_loc)))
    shift = rng.uniform(0.2, 2.0, size=(n_i,))
    states = btm.AtomStates(own, jnp.asarray(g_arr), jnp.asarray(fold), jnp.asarray(c_arr), shift, N**3)

    ref = btm.atom_state_values(jnp.asarray(pull), states)
    seen_shapes = []
    real_prog = btm._atom_values_batched_program()

    def _spy_prog(pull_d, idx_d, fold_d, c_d, g_d, sh_d, mask_d, inv_nr2):
        seen_shapes.append(int(idx_d.shape[0]))
        return real_prog(pull_d, idx_d, fold_d, c_d, g_d, sh_d, mask_d, inv_nr2)

    # Shrink TILE_BYTES so tile_units picks chunk = 3 for n_own = 7 (non-multiple: 3 chunks of width 3).
    with monkeypatch.context() as mp:
        mp.setattr(tiles, "TILE_BYTES", 3 * (16 * n_e * 3 * r * r + 8 * n_e * 3 * n_loc * n_b * r
                                             + 16 * 3 * n_loc * n_b * r + 16 * n_e * 6 * n_loc * n_loc
                                             + 16 * n_e * 5 * n_i * n_loc + 16 * 3 * n_b * n_b))
        mp.setattr(btm, "_atom_values_batched_program", lambda: _spy_prog)
        got = btm.atom_state_values(jnp.asarray(pull), states)
    assert len(seen_shapes) >= 2 and len(set(seen_shapes)) == 1, seen_shapes
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13 * np.abs(ref).max())


def test_wyckoff_sphere_kernels_multirank_simulation_and_equivariance():
    """Wyckoff sphere_kernels matches full-BZ across P=1 and simulated P=4 atom splits (including dummy ranks)."""
    from types import SimpleNamespace
    from common import collectives
    from symmetry_maps import (
        SymMaps,
        build_wyckoff_atom_orbits,
        recover_atomic_space_group,
        star_wedge_rows,
        symmetrized_sphere_points,
    )

    # Si-diamond Fd-3m: 2 atoms in 1 Wyckoff orbit, 48 spatial ops, 2x2x2 k-grid.
    a = 8.0
    avec = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    atom_crys = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64)
    atom_z = np.array([14, 14], dtype=np.int32)
    grid = (8, 8, 8)
    n_r = int(np.prod(grid))
    R, _, tau_frac = recover_atomic_space_group(avec, atom_crys, atom_z)
    n_spatial = int(R.shape[0])
    assert n_spatial == 48

    kg = np.array([2, 2, 2], dtype=np.int32)
    kx, ky, kz = np.meshgrid(np.arange(2) / 2.0, np.arange(2) / 2.0, np.arange(2) / 2.0, indexing="ij")
    full_kpts = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=1)
    ops_k = np.concatenate([np.transpose(R, (0, 2, 1)), -np.transpose(R, (0, 2, 1))], axis=0)
    seen = np.zeros(len(full_kpts), dtype=bool)
    ibz_rows = []
    for idx in range(len(full_kpts)):
        if seen[idx]:
            continue
        ibz_rows.append(idx)
        imgs = np.mod(full_kpts[idx] @ np.transpose(ops_k, (0, 2, 1)), 1.0)
        for img in imgs:
            d = full_kpts - img[None, :]
            d -= np.rint(d)
            seen[np.flatnonzero(np.max(np.abs(d), axis=1) < 1.0e-6)] = True
    wfn_stub = SimpleNamespace(
        trs_holds=True, ntran=n_spatial, nspinor=1, sym_matrices=R.astype(np.int32),
        translations=(2.0 * np.pi) * tau_frac, avec=avec, bvec=bvec, kgrid=kg,
        shift=np.zeros(3), nkpts=len(ibz_rows), kpoints=full_kpts[ibz_rows],
        atom_crys=atom_crys, atom_types=atom_z,
    )
    sym = SymMaps(wfn_stub)
    _, irr_idx_wedge = star_wedge_rows(sym)
    orbits = build_wyckoff_atom_orbits(sym, atom_crys, atom_z, grid)
    assert orbits.reps == (0,)
    sym_spheres = symmetrized_sphere_points(orbits, atom_crys, avec, np.array([2.2, 2.2]), grid)
    n_s = int(sym_spheres.index.shape[1])

    # Build space-group-invariant projectors on sym_spheres and random star-wedge u_star.
    rng = np.random.default_rng(1234)
    n_beta = 4
    g3_axes = [np.rint(np.fft.fftfreq(n) * n).astype(np.int32) for n in grid]
    G3 = np.stack(np.meshgrid(*g3_axes, indexing="ij"), axis=-1)
    nyq = ((2 * np.abs(G3[..., 0]) == grid[0])
           | (2 * np.abs(G3[..., 1]) == grid[1])
           | (2 * np.abs(G3[..., 2]) == grid[2]))
    G2_box = np.sum((G3 @ bvec) ** 2, axis=-1)
    g_proj = G3[(~nyq) & (G2_box <= 0.99 * float(np.max(G2_box[~nyq])))]
    cells_p = np.ravel_multi_index(tuple((g_proj % np.asarray(grid)).T), grid).astype(np.int32)
    g_cart = g_proj.astype(np.float64) @ bvec
    env_p = np.exp(-0.25 * np.sum(g_cart ** 2, axis=1))
    z_all = np.empty((2, n_beta, g_proj.shape[0]), dtype=np.complex128)
    for a_i in range(2):
        ph = np.exp(-2j * np.pi * (g_proj @ atom_crys[a_i]))
        z_all[a_i, 0] = ph * env_p
        for mu in range(3):
            z_all[a_i, 1 + mu] = 1j * ph * g_cart[:, mu] * env_p
    e_diag = np.diag([0.7, -0.3, -0.3, -0.3]).astype(np.complex128)
    couplings = np.broadcast_to(e_diag[None, None, None], (2, 1, 1, n_beta, n_beta)).copy()
    v_zero = jnp.zeros(grid, dtype=jnp.float64)
    b_dev, c_dev = btm.nonlocal_powers_batch(
        jnp.asarray(z_all), cells_p, couplings, v_zero,
        cart=bvec, indices=sym_spheres.index, counts=sym_spheres.counts, z_is_real=True,
    )
    n_k_star, n_b = len(ibz_rows), 4
    k_crys_star = full_kpts[ibz_rows]
    k_of = np.repeat(np.arange(n_k_star, dtype=np.int32), n_b)
    band_of = np.tile(np.arange(n_b, dtype=np.int32), n_k_star)
    eps = np.linspace(-0.5, 0.5, n_k_star * n_b)
    star_counts = np.bincount(irr_idx_wedge, minlength=n_k_star).astype(np.float64)
    w_star = np.repeat(star_counts, n_b)[None, :] / float(len(full_kpts))
    u_star = (rng.standard_normal((2, 2, n_k_star * n_b, 1, n_s))
              + 1j * rng.standard_normal((2, 2, n_k_star * n_b, 1, n_s)))
    u_star[:, :, :, :, sym_spheres.counts[0]:] = 0.0

    # P=1 Wyckoff run
    own_p1 = btm.OwnAtoms((0, 1), sym_spheres.index, sym_spheres.position, b_dev, c_dev)
    bas_w, ker_w, _, _ = btm.sphere_kernels(
        (k_crys_star, k_of, eps, jnp.asarray(u_star)), own_p1,
        n_atoms=2, n_r=n_r, e_ref=1.0, n_s=n_s, weights=w_star,
        band_of=band_of, sym_spheres=sym_spheres, orbits=orbits, tol=1.0e-5,
    )
    b_w = np.asarray(bas_w.basis)
    k_w = np.asarray(ker_w)
    # Exact Wyckoff equivariance: atom 1 basis == permuted atom 0 basis, kernels identical.
    t1 = int(orbits.op_from_rep[1])
    np.testing.assert_array_equal(b_w[1], b_w[0, sym_spheres.perm[t1, 1, :], :])
    np.testing.assert_array_equal(k_w[:, :, 1], k_w[:, :, 0])

    # Explicit dense reference: compute star kernel K_star[b] for each atom b and average over all 48 ops!
    bas_s, ker_s, _, _ = btm.sphere_kernels(
        (k_crys_star, k_of, eps, jnp.asarray(u_star)), own_p1,
        n_atoms=2, n_r=n_r, e_ref=1.0, n_s=n_s, weights=w_star,
        band_of=band_of, tol=1.0e-6,
    )
    b_s, k_s = np.asarray(bas_s.basis), np.asarray(ker_s)
    for kap in range(3):
        k_star_ops = [b_s[b] @ k_s[0, kap, b] @ b_s[b].T for b in range(2)]
        for a_i in range(2):
            ref_op = np.zeros((n_s, n_s), dtype=np.float64)
            for s_op in range(n_spatial):
                b_src = int(orbits.inv_atom_map[s_op, a_i])
                p_sa = sym_spheres.perm[s_op, a_i, :]
                ref_op += k_star_ops[b_src][np.ix_(p_sa, p_sa)]
            ref_op /= float(n_spatial)
            got_op = b_w[a_i] @ k_w[0, kap, a_i] @ b_w[a_i].T
            np.testing.assert_allclose(
                got_op, ref_op, rtol=1e-5, atol=1e-5 * max(1.0, float(np.abs(ref_op).max())),
            )

    # Verify dummy padded atom slots (as on P=4 with n_atoms=2 < 4) leave Wyckoff result invariant!
    idx_pad4 = np.concatenate([sym_spheres.index, np.zeros((2, n_s), dtype=np.int32)], axis=0)
    pos_pad4 = np.concatenate([sym_spheres.position, np.zeros((2, n_s, 3), dtype=np.float64)], axis=0)
    b_pad4 = jnp.concatenate([b_dev, jnp.zeros_like(b_dev)], axis=0)
    c_pad4 = jnp.concatenate([c_dev, jnp.zeros_like(c_dev)], axis=0)
    u_pad4 = jnp.concatenate([jnp.asarray(u_star), jnp.zeros_like(jnp.asarray(u_star))], axis=0)
    own_pad4 = btm.OwnAtoms((0, 1, None, None), idx_pad4, pos_pad4, b_pad4, c_pad4)
    bas_p4, ker_p4, _, _ = btm.sphere_kernels(
        (k_crys_star, k_of, eps, u_pad4), own_pad4,
        n_atoms=2, n_r=n_r, e_ref=1.0, n_s=n_s, weights=w_star,
        band_of=band_of, sym_spheres=sym_spheres, orbits=orbits, tol=1.0e-5,
    )
    np.testing.assert_allclose(np.asarray(bas_p4.basis), b_w, atol=1e-13)
    np.testing.assert_allclose(np.asarray(ker_p4), k_w, atol=1e-13)
    assert hasattr(collectives, "broadcast_from_process")


def test_lane_a3_fused_wyckoff_compile_count_multirank_shard_map_and_tiling(cpu_mesh_2x2, monkeypatch):
    """Fused single-shard_map Wyckoff sphere_kernels compiles <= 1 program per tier (not 17!),
    matches P=4 shard_map vs P=1 (< 1e-12) and full-BZ (< 1e-5), tiles k_chunk & single_chunk=False,
    handles multi-orbit crystals (n_reps > 1), and enforces projector-reality / NaN / rank gates."""
    import re
    from types import SimpleNamespace
    import distrib_la
    import runtime.tiles as tiles
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import put_local_device_shards
    from symmetry_maps import (
        SymMaps,
        build_wyckoff_atom_orbits,
        recover_atomic_space_group,
        star_wedge_rows,
        symmetrized_sphere_points,
    )

    def _build_fcc_problem(atom_z_list, *, seed=1234):
        a = 8.0
        avec = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
        bvec = 2.0 * np.pi * np.linalg.inv(avec).T
        atom_crys = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64)
        atom_z = np.array(atom_z_list, dtype=np.int32)
        grid = (8, 8, 8)
        n_r = int(np.prod(grid))
        R, _, tau_frac = recover_atomic_space_group(avec, atom_crys, atom_z)
        n_spatial = int(R.shape[0])
        kg = np.array([2, 2, 2], dtype=np.int32)
        kx, ky, kz = np.meshgrid(np.arange(2) / 2.0, np.arange(2) / 2.0, np.arange(2) / 2.0, indexing="ij")
        full_kpts = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=1)
        ops_k = np.concatenate([np.transpose(R, (0, 2, 1)), -np.transpose(R, (0, 2, 1))], axis=0)
        seen = np.zeros(len(full_kpts), dtype=bool)
        ibz_rows = []
        for idx in range(len(full_kpts)):
            if seen[idx]:
                continue
            ibz_rows.append(idx)
            imgs = np.mod(full_kpts[idx] @ np.transpose(ops_k, (0, 2, 1)), 1.0)
            for img in imgs:
                d = full_kpts - img[None, :]
                d -= np.rint(d)
                seen[np.flatnonzero(np.max(np.abs(d), axis=1) < 1.0e-6)] = True
        wfn_stub = SimpleNamespace(
            trs_holds=True, ntran=n_spatial, nspinor=1, sym_matrices=R.astype(np.int32),
            translations=(2.0 * np.pi) * tau_frac, avec=avec, bvec=bvec, kgrid=kg,
            shift=np.zeros(3), nkpts=len(ibz_rows), kpoints=full_kpts[ibz_rows],
            atom_crys=atom_crys, atom_types=atom_z,
        )
        sym = SymMaps(wfn_stub)
        _, irr_idx_wedge = star_wedge_rows(sym)
        orbits = build_wyckoff_atom_orbits(sym, atom_crys, atom_z, grid)
        sym_spheres = symmetrized_sphere_points(orbits, atom_crys, avec, np.array([2.2, 2.2]), grid)
        n_s = int(sym_spheres.index.shape[1])

        rng = np.random.default_rng(seed)
        n_beta = 4
        g3_axes = [np.rint(np.fft.fftfreq(n) * n).astype(np.int32) for n in grid]
        G3 = np.stack(np.meshgrid(*g3_axes, indexing="ij"), axis=-1)
        nyq = ((2 * np.abs(G3[..., 0]) == grid[0])
               | (2 * np.abs(G3[..., 1]) == grid[1])
               | (2 * np.abs(G3[..., 2]) == grid[2]))
        G2_box = np.sum((G3 @ bvec) ** 2, axis=-1)
        g_proj = G3[(~nyq) & (G2_box <= 0.99 * float(np.max(G2_box[~nyq])))]
        cells_p = np.ravel_multi_index(tuple((g_proj % np.asarray(grid)).T), grid).astype(np.int32)
        g_cart = g_proj.astype(np.float64) @ bvec
        env_p = np.exp(-0.25 * np.sum(g_cart ** 2, axis=1))
        z_all = np.empty((2, n_beta, g_proj.shape[0]), dtype=np.complex128)
        for a_i in range(2):
            ph = np.exp(-2j * np.pi * (g_proj @ atom_crys[a_i]))
            z_all[a_i, 0] = ph * env_p
            for mu in range(3):
                z_all[a_i, 1 + mu] = 1j * ph * g_cart[:, mu] * env_p
        e0 = np.diag([0.7, -0.3, -0.3, -0.3]).astype(np.complex128)
        e1 = (e0 if atom_z_list[0] == atom_z_list[1]
              else np.diag([-0.55, 0.25, 0.25, 0.25]).astype(np.complex128))
        couplings = np.stack([e0[None, None], e1[None, None]], axis=0)
        b_dev, c_dev = btm.nonlocal_powers_batch(
            jnp.asarray(z_all), cells_p, couplings, jnp.zeros(grid, dtype=jnp.float64),
            cart=bvec, indices=sym_spheres.index, counts=sym_spheres.counts, z_is_real=True,
        )
        n_k_star, n_b = len(ibz_rows), 4
        k_crys_star = full_kpts[ibz_rows]
        k_of = np.repeat(np.arange(n_k_star, dtype=np.int32), n_b)
        band_of = np.tile(np.arange(n_b, dtype=np.int32), n_k_star)
        eps = np.linspace(-0.5, 0.5, n_k_star * n_b)
        star_counts = np.bincount(irr_idx_wedge, minlength=n_k_star).astype(np.float64)
        w_star = np.repeat(star_counts, n_b)[None, :] / float(len(full_kpts))
        u_star = (rng.standard_normal((2, 2, n_k_star * n_b, 1, n_s))
                  + 1j * rng.standard_normal((2, 2, n_k_star * n_b, 1, n_s)))
        for a_i in range(2):
            u_star[a_i, :, :, :, sym_spheres.counts[a_i]:] = 0.0
        return SimpleNamespace(
            orbits=orbits, sym_spheres=sym_spheres, n_spatial=n_spatial, n_r=n_r, n_s=n_s,
            b_dev=b_dev, c_dev=c_dev, k_crys_star=k_crys_star, k_of=k_of, band_of=band_of,
            eps=eps, w_star=w_star, u_star=u_star,
        )

    # 1. Si-diamond (1 Wyckoff orbit, 48 ops, k_atom=24): verify <= 1 fused compile per tier!
    si = _build_fcc_problem([14, 14], seed=2026)
    assert si.orbits.reps == (0,) and si.n_spatial == 48
    u_dev = jnp.asarray(si.u_star)
    own_p1 = btm.OwnAtoms((0, 1), si.sym_spheres.index, si.sym_spheres.position, si.b_dev, si.c_dev)

    # Non-Wyckoff dense reference for < 1e-5 parity check.
    bas_ref, ker_ref, _, _ = btm.sphere_kernels(
        (si.k_crys_star, si.k_of, si.eps, u_dev), own_p1,
        n_atoms=2, n_r=si.n_r, e_ref=1.0, n_s=si.n_s, weights=si.w_star,
        band_of=si.band_of, tol=1.0e-6,
    )

    compile_events = []

    def _on_event(name, **_kw):
        if "compile_requests_use_cache" in name:
            compile_events.append(name)

    btm._wyckoff_tier_local_program.cache_clear()
    btm._wyckoff_tier_shard_program.cache_clear()
    btm._check_nonreal_b_program.cache_clear()
    btm._c_real_bounds_program.cache_clear()
    btm._c_real_part_program.cache_clear()
    jax.monitoring.register_event_listener(_on_event)
    try:
        # Use a single-tier cap matching convergence (80, 128, 384) to verify exact 1 tier compile.
        with monkeypatch.context() as mp:
            mp.setattr(btm, "_SIZES", ((80, 128, 384),))
            bas_w, ker_w, st_w, lo_w = btm.sphere_kernels(
                (si.k_crys_star, si.k_of, si.eps, u_dev), own_p1,
                n_atoms=2, n_r=si.n_r, e_ref=1.0, n_s=si.n_s, weights=si.w_star,
                band_of=si.band_of, sym_spheres=si.sym_spheres, orbits=si.orbits, tol=1.0e-5,
            )
    finally:
        jax.monitoring.unregister_event_listener(_on_event)

    # Exactly 1 fused program compiled for the tier (zero separate b-check, c-check, or apply_* compiles!).
    assert btm._wyckoff_tier_local_program.cache_info().misses == 1
    assert btm._check_nonreal_b_program.cache_info().misses == 0
    assert btm._c_real_bounds_program.cache_info().misses == 0
    assert btm._c_real_part_program.cache_info().misses == 0
    # Total XLA compiles <= 2 (1 fused tier program + at most 1 final fold slice when r < rank).
    assert len(compile_events) <= 2, f"expected <= 2 compiles (1 fused tier + slice), got {len(compile_events)}"
    assert st_w.c.dtype == jnp.float64
    assert lo_w < 1.0e-5

    # Verify Wyckoff matches non-Wyckoff full-BZ averaged operator to < 1e-5.
    b_s, k_s = np.asarray(bas_ref.basis), np.asarray(ker_ref)
    b_w, k_w = np.asarray(bas_w.basis), np.asarray(ker_w)
    for kap in range(3):
        k_star_ops = [b_s[b] @ k_s[0, kap, b] @ b_s[b].T for b in range(2)]
        for a_i in range(2):
            ref_op = np.zeros((si.n_s, si.n_s), dtype=np.float64)
            for s_op in range(si.n_spatial):
                b_src = int(si.orbits.inv_atom_map[s_op, a_i])
                p_sa = si.sym_spheres.perm[s_op, a_i, :]
                ref_op += k_star_ops[b_src][np.ix_(p_sa, p_sa)]
            ref_op /= float(si.n_spatial)
            got_op = b_w[a_i] @ k_w[0, kap, a_i] @ b_w[a_i].T
            np.testing.assert_allclose(
                got_op, ref_op, rtol=1e-5, atol=1e-5 * max(1.0, float(np.abs(ref_op).max())),
            )

    # 2. Real 4-device shard_map on cpu_mesh_2x2 (dev0=atom0, dev1=atom1, dev2=None, dev3=None):
    #    1 single fused shard_map compile, < 1e-12 parity vs P=1, zero while() in slot-batched GEMM!
    devs = list(cpu_mesh_2x2.local_devices)
    axes = tuple(cpu_mesh_2x2.axis_names)
    b_np, c_np = np.asarray(si.b_dev), np.asarray(si.c_dev)
    id_perm = np.arange(si.n_s, dtype=np.int32)
    k_atom = 24

    def _pack4(per_dev):
        arr = np.concatenate(per_dev, axis=0)
        spec = P(axes, *((None,) * (arr.ndim - 1)))
        return put_local_device_shards(arr.shape, NamedSharding(cpu_mesh_2x2, spec), list(zip(devs, per_dev)))

    def _rep4(x):
        arr = np.asarray(x)
        return put_local_device_shards(arr.shape, NamedSharding(cpu_mesh_2x2, P()), [(d, arr) for d in devs])

    u_4 = _pack4([si.u_star[0:1], si.u_star[1:2], np.zeros_like(si.u_star[0:1]), np.zeros_like(si.u_star[0:1])])
    pos_4 = _pack4([si.sym_spheres.position[0:1], si.sym_spheres.position[1:2],
                    np.zeros((1, si.n_s, 3)), np.zeros((1, si.n_s, 3))])
    b_4 = _pack4([b_np[0:1], b_np[1:2], np.zeros_like(b_np[0:1]), np.zeros_like(b_np[0:1])])
    c_4 = _pack4([c_np[0:1], c_np[1:2], np.zeros_like(c_np[0:1]), np.zeros_like(c_np[0:1])])
    live_4 = _pack4([np.array([True]), np.array([True]), np.array([False]), np.array([False])])
    rep_idx_4 = _pack4([np.array([0], dtype=np.int32)] * 4)
    own_perm_4 = _pack4([
        si.sym_spheres.perm[int(si.orbits.op_from_rep[0]), 0:1, :],
        si.sym_spheres.perm[int(si.orbits.op_from_rep[1]), 1:2, :],
        id_perm[None, :], id_perm[None, :],
    ])
    op_slots_4 = _pack4([np.zeros((1, 1), dtype=np.int32)] * 4)
    masks_4, perms_4, fperms_4 = [], [], []
    for r_i in range(4):
        m = np.zeros((1, 1, k_atom), dtype=bool)
        p = np.broadcast_to(id_perm[None, None, None, :], (1, 1, k_atom, si.n_s)).copy()
        fp = np.broadcast_to(id_perm[None, None, None, :], (1, 1, k_atom, si.n_s)).copy()
        if r_i < 2:
            ops_b = np.flatnonzero(si.orbits.inv_atom_map[:, 0] == r_i)
            m[0, 0, :len(ops_b)] = True
            p[0, 0, :len(ops_b), :] = si.sym_spheres.perm[ops_b, 0, :]
            fp[0, 0, :len(ops_b), :] = si.sym_spheres.forward_perm[ops_b, r_i, :]
        masks_4.append(m)
        perms_4.append(p)
        fperms_4.append(fp)
    op_mask_4 = _pack4(masks_4)
    op_perm_4 = _pack4(perms_4)
    op_fperm_4 = _pack4(fperms_4)
    abs_w = np.abs(si.w_star)
    w_basis = np.max(abs_w / np.maximum(abs_w.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny), axis=0)
    orb_ids = (si.k_of.astype(np.int64) * (int(si.band_of.max()) + 1) + si.band_of).astype(np.int32)
    shift_si = 1.0 - si.eps
    args_4 = (
        u_4, pos_4, b_4, c_4, live_4, rep_idx_4, own_perm_4,
        op_slots_4, op_mask_4, op_perm_4, op_fperm_4,
        _rep4(si.k_crys_star), _rep4(si.k_of), _rep4(w_basis), _rep4(orb_ids),
        _rep4(si.w_star), _rep4(shift_si), _rep4(np.float64(si.n_r)), _rep4(np.float64(1.0)),
        _rep4(np.float64(1.0 / si.n_spatial)), _rep4(np.float64(1.0e-5)),
        _rep4(np.array([int(si.sym_spheres.counts[0])], dtype=np.int32)),
    )

    compile_events.clear()
    btm._wyckoff_tier_shard_program.cache_clear()
    shard_fn = btm._wyckoff_tier_shard_program(cpu_mesh_2x2, 80, 128, 384, 1, False, k_atom, True)
    jax.monitoring.register_event_listener(_on_event)
    try:
        b4, k4, st4, fold4, g4, cr4 = shard_fn(*args_4)
    finally:
        jax.monitoring.unregister_event_listener(_on_event)
    assert len(compile_events) == 1, f"expected exact 1 fused shard_map compile, got {len(compile_events)}"
    assert btm._wyckoff_tier_shard_program.cache_info().misses == 1
    assert st4.dtype == jnp.float64 and cr4.dtype == jnp.float64
    st4_np = np.asarray(st4.addressable_data(0))
    assert st4_np[0] == 0.0 and st4_np[1] == 0.0 and st4_np[2] < 1.0e-5 and st4_np[4] < 1.0e-5

    r_w = int(b_w.shape[-1])
    b4_0 = np.asarray(b4.addressable_data(0))[0, :, :r_w]
    k4_0 = np.asarray(k4.addressable_data(0))[0, :, :, :r_w, :r_w]
    for kap in range(3):
        op_p1 = b_w[0] @ k_w[0, kap, 0] @ b_w[0].T
        op_p4 = b4_0 @ k4_0[0, kap] @ b4_0.T
        rel = np.linalg.norm(op_p4 - op_p1) / np.linalg.norm(op_p1)
        assert rel < 1.0e-12, f"P=4 vs P=1 kap={kap}: rel={rel:.3e}"
    # Verify atom_state_values parity between P=4 shard_map AtomStates and P=1 AtomStates.
    rng_p = np.random.default_rng(777)
    pull_s = rng_p.standard_normal((2, 3, 2, si.n_s, si.n_s))
    pull_s = 0.5 * (pull_s + np.swapaxes(pull_s, -1, -2))
    b4_all = np.stack([
        b4_0[si.sym_spheres.perm[int(si.orbits.op_from_rep[a_i]), a_i, :], :] for a_i in range(2)
    ], axis=0)
    pull_p1 = np.einsum("asr,ekast,atq->ekarq", b_w, pull_s, b_w)
    pull_p4 = np.einsum("asr,ekast,atq->ekarq", b4_all, pull_s, b4_all)
    st_p4 = btm.AtomStates(
        (0, 1, None, None), jnp.asarray(np.asarray(g4)),
        jnp.asarray(np.asarray(fold4)[:, :, :, :r_w]), jnp.asarray(np.asarray(cr4)),
        shift_si, si.n_r,
    )
    assert np.all(np.asarray(fold4)[2:] == 0.0)
    v_p1 = btm.atom_state_values(jnp.asarray(pull_p1), st_w)
    v_p4 = btm.atom_state_values(jnp.asarray(pull_p4), st_p4)
    np.testing.assert_allclose(v_p4, v_p1, rtol=1e-12, atol=1e-12 * np.abs(v_p1).max())

    # CUDA HLO check: 1 while() (only 3-step power iteration; 0 while loops in slot-batched GEMM!),
    # zero unconditional syevj/geqrf/gesvd in ENTRY main.
    hlo_w = shard_fn.trace(*args_4).lower(lowering_platforms=("cuda",)).as_text("hlo")
    entry_w = re.search(r"ENTRY main[^\n]*\n(.*?\n\})", hlo_w, re.S).group(1)
    assert hlo_w.count("while(") == 1, f"expected 1 while() (power loop only), got {hlo_w.count('while(')}"
    for tok in ("syevj", "heevj", "jacobi", "gesvd", "geqrf"):
        assert tok not in entry_w.lower(), f"unexpected {tok} in Wyckoff ENTRY main"

    # 3. Tiled k_chunk (non-divisor k_chunk=5 and k_chunk=1) + streamed single_chunk=False parity!
    with monkeypatch.context() as mp:
        mp.setattr(btm, "_SIZES", ((80, 128, 384),))
        mp.setattr(tiles, "TILE_BYTES", 1)                         # forces k_chunk = 1
        bas_t1, ker_t1, _, _ = btm.sphere_kernels(
            (si.k_crys_star, si.k_of, si.eps, u_dev), own_p1,
            n_atoms=2, n_r=si.n_r, e_ref=1.0, n_s=si.n_s, weights=si.w_star,
            band_of=si.band_of, sym_spheres=si.sym_spheres, orbits=si.orbits, tol=1.0e-5,
        )
        mp.setattr(tiles, "TILE_BYTES", 1 << 30)
        mp.setattr(tiles, "static_cap_bytes", lambda *_a, **_k: 16 * 8 * 1 * si.n_s * 2)  # single_chunk=False
        bas_st, ker_st, _, _ = btm.sphere_kernels(
            (si.k_crys_star, si.k_of, si.eps, si.u_star), own_p1,
            n_atoms=2, n_r=si.n_r, e_ref=1.0, n_s=si.n_s, weights=si.w_star,
            band_of=si.band_of, sym_spheres=si.sym_spheres, orbits=si.orbits, tol=1.0e-5,
        )
    for label, bas_c, ker_c in (("k_chunk=1", bas_t1, ker_t1), ("single_chunk=False", bas_st, ker_st)):
        bc, kc_arr = np.asarray(bas_c.basis), np.asarray(ker_c)
        for kap in range(3):
            op_ref = b_w[0] @ k_w[0, kap, 0] @ b_w[0].T
            op_got = bc[0] @ kc_arr[0, kap, 0] @ bc[0].T
            rel_c = np.linalg.norm(op_got - op_ref) / np.linalg.norm(op_ref)
            assert rel_c < 1.0e-12, f"{label} kap={kap}: rel={rel_c:.3e}"

    # Non-divisor k_chunk = 5 directly on 4-device shard_map (k_atom=24 -> 5 tiles with 1 padded op).
    shard_k5 = btm._wyckoff_tier_shard_program(cpu_mesh_2x2, 80, 128, 384, 1, False, 5, True)
    b4_k5, k4_k5, *_ = shard_k5(*args_4)
    b4_k5_0 = np.asarray(b4_k5.addressable_data(0))[0, :, :r_w]
    k4_k5_0 = np.asarray(k4_k5.addressable_data(0))[0, :, :, :r_w, :r_w]
    op_k5 = b4_k5_0 @ k4_k5_0[0, 0] @ b4_k5_0.T
    op_ref0 = b_w[0] @ k_w[0, 0, 0] @ b_w[0].T
    assert np.linalg.norm(op_k5 - op_ref0) / np.linalg.norm(op_ref0) < 1.0e-12

    # 4. Multi-Wyckoff-orbit crystal (Zincblende GaAs: 2 species -> n_reps=2, 24 spatial ops)!
    zb = _build_fcc_problem([31, 33], seed=4096)
    assert zb.orbits.reps == (0, 1) and zb.n_spatial == 24
    own_zb = btm.OwnAtoms((0, 1), zb.sym_spheres.index, zb.sym_spheres.position, zb.b_dev, zb.c_dev)
    u_zb = jnp.asarray(zb.u_star)
    btm._wyckoff_tier_local_program.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(btm, "_SIZES", ((80, 128, 384),))
        bas_zw, ker_zw, st_zw, lo_zw = btm.sphere_kernels(
            (zb.k_crys_star, zb.k_of, zb.eps, u_zb), own_zb,
            n_atoms=2, n_r=zb.n_r, e_ref=1.0, n_s=zb.n_s, weights=zb.w_star,
            band_of=zb.band_of, sym_spheres=zb.sym_spheres, orbits=zb.orbits, tol=1.0e-5,
        )
    assert btm._wyckoff_tier_local_program.cache_info().misses == 1
    assert st_zw.c.dtype == jnp.float64 and lo_zw < 1.0e-5
    bas_zr, ker_zr, _, _ = btm.sphere_kernels(
        (zb.k_crys_star, zb.k_of, zb.eps, u_zb), own_zb,
        n_atoms=2, n_r=zb.n_r, e_ref=1.0, n_s=zb.n_s, weights=zb.w_star,
        band_of=zb.band_of, tol=1.0e-6,
    )
    b_zr, k_zr = np.asarray(bas_zr.basis), np.asarray(ker_zr)
    b_zw, k_zw = np.asarray(bas_zw.basis), np.asarray(ker_zw)
    for kap in range(3):
        k_ops_z = [b_zr[b] @ k_zr[0, kap, b] @ b_zr[b].T for b in range(2)]
        for a_i in range(2):
            ref_op = np.zeros((zb.n_s, zb.n_s), dtype=np.float64)
            for s_op in range(zb.n_spatial):
                b_src = int(zb.orbits.inv_atom_map[s_op, a_i])
                p_sa = zb.sym_spheres.perm[s_op, a_i, :]
                ref_op += k_ops_z[b_src][np.ix_(p_sa, p_sa)]
            ref_op /= float(zb.n_spatial)
            got_op = b_zw[a_i] @ k_zw[0, kap, a_i] @ b_zw[a_i].T
            np.testing.assert_allclose(
                got_op, ref_op, rtol=1e-5, atol=1e-5 * max(1.0, float(np.abs(ref_op).max())),
            )

    # 5. Negative controls on fused Wyckoff path: non-real b, NaN eigh, and rank saturation.
    own_bad_b = btm.OwnAtoms(
        (0, 1), si.sym_spheres.index, si.sym_spheres.position,
        si.b_dev.astype(jnp.complex128) + 0.5j, si.c_dev,
    )
    with pytest.raises(ValueError, match="GATE band_tail_projectors: got: projectors that are not real"):
        btm.sphere_kernels(
            (si.k_crys_star, si.k_of, si.eps, u_dev), own_bad_b,
            n_atoms=2, n_r=si.n_r, e_ref=1.0, n_s=si.n_s, weights=si.w_star,
            band_of=si.band_of, sym_spheres=si.sym_spheres, orbits=si.orbits, tol=1.0e-5,
        )

    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "eigh_local",
                   lambda mat: (jnp.full(mat.shape[:-1], jnp.nan), jnp.full_like(mat, jnp.nan)))
        btm._wyckoff_tier_local_program.cache_clear()
        with pytest.raises(ValueError, match="GATE w_band_tail_orbitals: got: non-finite"):
            btm.sphere_kernels(
                (si.k_crys_star, si.k_of, si.eps, u_dev), own_p1,
                n_atoms=2, n_r=si.n_r, e_ref=1.0, n_s=si.n_s, weights=si.w_star,
                band_of=si.band_of, sym_spheres=si.sym_spheres, orbits=si.orbits, tol=1.0e-5,
            )
    btm._wyckoff_tier_local_program.cache_clear()

    with monkeypatch.context() as mp:
        mp.setattr(btm, "_SIZES", ((4, 4, 4),))
        with pytest.raises(ValueError, match="GATE w_band_tail_orbitals: got: nonlocal sphere"):
            btm.sphere_kernels(
                (si.k_crys_star, si.k_of, si.eps, u_dev), own_p1,
                n_atoms=2, n_r=si.n_r, e_ref=1.0, n_s=si.n_s, weights=si.w_star,
                band_of=si.band_of, sym_spheres=si.sym_spheres, orbits=si.orbits, tol=1.0e-5,
            )


def test_lane_a3_atom_states_c_float64_downcast_and_real_split_values():
    """AtomStates.c stores float64 when coupling powers are real (and preserves complex128 for SOC),
    and atom_state_values executes real-split f64 contractions with < 1e-13 parity vs complex c."""
    # 1. Real vs complex SOC AtomStates.c dtype on non-Wyckoff sphere_kernels.
    for ns, want_dtype in ((1, jnp.float64), (2, jnp.complex128)):
        toy = _toy(ns)
        f = np.broadcast_to(toy.f, (len(toy.kpts), len(toy.f)))
        _, _, _, _, states, _ = _averages(toy, f[None])
        assert states.c.dtype == want_dtype, f"ns={ns}: got {states.c.dtype}, want {want_dtype}"

    # 2. atom_state_values parity for float64 c + complex128 g vs complex128 c + complex128 g,
    #    plus CUDA HLO check proving zero c128 dot() promotion when c is float64.
    rng = np.random.default_rng(20261231)
    n_at, n_i, n_loc, n_b, r, n_e, ns = 3, 12, 6, 8, 5, 2, 1
    pull = rng.standard_normal((n_e, 3, n_at, r, r))
    fold = rng.standard_normal((n_at + 1, n_loc, n_b, r))
    c_real = rng.standard_normal((n_at + 1, 3, ns, ns, n_b, n_b))
    c_cplx = c_real.astype(np.complex128)
    g_cplx = rng.standard_normal((n_at + 1, 2, n_i, ns, n_loc)) + 1j * rng.standard_normal(
        (n_at + 1, 2, n_i, ns, n_loc))
    shift = rng.uniform(0.2, 2.0, size=(n_i,))
    st_r = btm.AtomStates((0, 1, 2, None), jnp.asarray(g_cplx), jnp.asarray(fold),
                          jnp.asarray(c_real), shift, N**3)
    st_c = btm.AtomStates((0, 1, 2, None), jnp.asarray(g_cplx), jnp.asarray(fold),
                          jnp.asarray(c_cplx), shift, N**3)
    got_r = btm.atom_state_values(jnp.asarray(pull), st_r)
    got_c = btm.atom_state_values(jnp.asarray(pull), st_c)
    np.testing.assert_allclose(got_r, got_c, rtol=1e-13, atol=1e-13 * np.abs(got_c).max())

    hlo_r = btm._atom_values_batched_program().trace(
        jax.ShapeDtypeStruct((n_e, 3, n_at, r, r), jnp.float64),
        jax.ShapeDtypeStruct((n_at + 1,), jnp.int32),
        jax.ShapeDtypeStruct((n_at + 1, n_loc, n_b, r), jnp.float64),
        jax.ShapeDtypeStruct((n_at + 1, 3, ns, ns, n_b, n_b), jnp.float64),
        jax.ShapeDtypeStruct((n_at + 1, 2, n_i, ns, n_loc), jnp.complex128),
        jax.ShapeDtypeStruct((n_i,), jnp.float64),
        jax.ShapeDtypeStruct((n_at + 1,), jnp.float64),
        jax.ShapeDtypeStruct((), jnp.float64),
    ).lower(lowering_platforms=("cuda",)).as_text("hlo")
    assert "c128[" not in hlo_r or not any(
        "dot(" in ln and "c128[" in ln for ln in hlo_r.splitlines()
    ), "float64 AtomStates.c must not promote dot() to c128"


def test_sphere_kernels_canonical_slot_order_bit_exact():
    """Shuffled band_sphere_spec slot ordering + padded band_of < 0 slots must match canonical
    (k, band) order bit-for-bit on B @ K @ B^T and preserve AtomStates slot alignment."""
    toy = _toy(1)
    ham, points = _hamiltonian(toy, 3.3, True)
    sets = np.stack([
        np.broadcast_to(toy.f, (len(toy.kpts), len(toy.f))),
        np.ones((len(toy.kpts), len(toy.f))),
    ])
    weights = np.asarray(sets, float) / len(toy.states)
    u_parts = [
        np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index])
        for g in _functions(toy, ham)
    ]
    u_can_np = np.moveaxis(np.concatenate(u_parts, axis=1), 3, 0)
    atoms = []
    for a, (idx, pos) in enumerate(points):
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        atoms.append((a, idx, pos, b, c))
        u_can_np[a, ..., len(idx):] = 0.0
    n_b = len(toy.f)
    n_k = len(toy.kpts)
    k_crys = np.array(toy.kpts)
    k_of = np.repeat(np.arange(n_k, dtype=np.int32), n_b)
    band_of = np.tile(np.arange(n_b, dtype=np.int32), n_k)
    eps = np.concatenate([st[4] for st in toy.states])
    w_flat = weights.reshape(len(weights), -1)
    n_live = int(k_of.size)
    n_pad = 3
    rng = np.random.default_rng(20261228)
    perm = rng.permutation(n_live)
    n_tot = n_live + n_pad
    live_pos = np.sort(rng.choice(n_tot, size=n_live, replace=False))
    k_shuf = np.zeros(n_tot, dtype=np.int32)
    b_shuf = np.full(n_tot, -1, dtype=np.int32)
    eps_shuf = np.zeros(n_tot, dtype=np.float64)
    w_shuf = np.zeros((w_flat.shape[0], n_tot), dtype=np.float64)
    u_shuf = np.zeros((u_can_np.shape[0], u_can_np.shape[1], n_tot, u_can_np.shape[3], u_can_np.shape[4]),
                      dtype=u_can_np.dtype)
    k_shuf[live_pos] = k_of[perm]
    b_shuf[live_pos] = band_of[perm]
    eps_shuf[live_pos] = eps[perm]
    w_shuf[:, live_pos] = w_flat[:, perm]
    u_shuf[:, :, live_pos] = u_can_np[:, :, perm]

    own_can = _own_atoms(atoms, u_can_np.shape[-1])
    bas_c, ker_c, st_c, _ = btm.sphere_kernels(
        (k_crys, k_of, eps, jnp.asarray(u_can_np)), own_can,
        n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=u_can_np.shape[-1],
        weights=w_flat, band_of=band_of, tol=1.0e-5,
    )
    bas_s, ker_s, st_s, _ = btm.sphere_kernels(
        (k_crys, k_shuf, eps_shuf, jnp.asarray(u_shuf)), own_can,
        n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=u_can_np.shape[-1],
        weights=w_shuf, band_of=b_shuf, tol=1.0e-5,
    )
    bk_c = np.einsum("asr,pkarq,atq->apkst", np.asarray(bas_c.basis), np.asarray(ker_c), np.asarray(bas_c.basis))
    bk_s = np.einsum("asr,pkarq,atq->apkst", np.asarray(bas_s.basis), np.asarray(ker_s), np.asarray(bas_s.basis))
    assert np.array_equal(bk_c, bk_s), f"max_abs={np.max(np.abs(bk_c - bk_s)):.3e}"
    assert st_s.g.shape[2] == n_tot and st_s.shift.shape == (n_tot,)
    pull_test = rng.standard_normal((2, 3, 2, bas_c.basis.shape[-1], bas_c.basis.shape[-1]))
    val_c = np.asarray(btm.atom_state_values(pull_test, st_c))
    val_s = np.asarray(btm.atom_state_values(pull_test, st_s))
    np.testing.assert_allclose(val_s[:, live_pos], val_c[:, perm], rtol=1e-14, atol=1e-14)
    assert np.all(val_s[:, b_shuf < 0] == 0.0)



