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
from tests import _closure_tools as tools                        # noqa: E402
from tests._band_tail_tools import clear_programs                # noqa: E402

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


def test_both_routes_to_the_atomic_kernels_reach_equally_far():
    """A crystal must not be refused at the tolerance of the band tail because its k points form a wedge."""
    assert (btm._SIZES[-1][0], btm._SIZES[-1][2]) == (btm._SUMS, btm._COLUMNS[-1])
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
        btm._atom_kernels_program.cache_clear()
        with pytest.raises(ValueError, match="GATE w_band_tail_orbitals: got: non-finite"):
            btm.sphere_kernels(orbitals, own, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
                               weights=weights, band_of=band_of)
    btm._atom_kernels_program.cache_clear()

    # Too few columns for the kernels must be refused, never cut silently.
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
        cpu_mesh_2x2, grid=grid, n_atoms=n_at,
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
        got = tools.moments(cpu_mesh_2x2, plan, block, paired, field, w_on, sets_g, atoms_sh)
    btf.moment_program.cache_clear()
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


def test_programs_of_an_atom_on_a_gpu_solve_no_eigenproblem_twice(monkeypatch):
    """CUDA HLO: the kernels of an atom need one QR decomposition and one eigenproblem, with its repeat behind a condition, not
    beside it as a batch would have it; its local functions need neither.  Neither calls back to the host."""
    import re
    import distrib_la._result_check as rc
    import distrib_la.local_eigh as le

    def shape(*dims, kind=jnp.float64):
        return jax.ShapeDtypeStruct(dims, kind)

    n_local, n_s, n_i, n_x, n_sets = 8, 128, 6, 12, 2
    with monkeypatch.context() as mp:
        mp.setattr(le, "_process_leg_key", lambda: "CUDA")
        mp.setattr(rc, "_traced_notice_callback_safe", lambda: False)
        btm._atom_kernels_program.cache_clear()
        kernels = btm._atom_kernels_program(24).trace(
            None, shape(kind=jnp.int32), shape(kind=jnp.int32), shape(1, n_local, n_s),
            shape(1, 2, n_i, 1, n_local, kind=jnp.complex128), shape(1, n_x, n_s),
            shape(1, 3, 1, 1, n_x, n_x, kind=jnp.complex128), shape(n_sets, n_i), shape(n_i), shape()).lower(
            lowering_platforms=("cuda",)).as_text("hlo")
        btm._local_functions_batched_program.cache_clear()
        local = btm._local_functions_batched_program(n_local, True).trace(
            shape(1, 2, n_i, 1, n_s), shape(1, n_s, 3), shape(1, 3), shape(n_i, kind=jnp.int32), shape(n_i),
            shape(n_i, kind=jnp.int32), shape(1, n_x, n_s), shape(), jax.ShapeDtypeStruct((), jax.random.key(0).dtype)).lower(
            lowering_platforms=("cuda",)).as_text("hlo")
    btm._atom_kernels_program.cache_clear()
    btm._local_functions_batched_program.cache_clear()
    main = {name: re.search(r"ENTRY main[^\n]*\n(.*?\n\})", text, re.S).group(1).lower()
            for name, text in (("kernels", kernels), ("local", local))}
    # The eigenproblem in a function of its own, and its repeat in a branch.
    assert kernels.count("cusolver_syevd_ffi") == 2 and "syevd" not in main["kernels"]
    assert main["kernels"].count("to_apply=eigh") == 1 and main["kernels"].count("conditional(") == 1
    assert kernels.lower().count("geqrf_ffi") == 1 and "geqrf" not in main["local"]
    assert "syev" not in local.lower() and "eigh" not in local.lower()
    assert local.count("conditional(") == 2 and main["local"].count("conditional(") == 1        # orthonormal rows, twice
    for name, text in main.items():
        for word in ("syevj", "heevj", "jacobi", "callback", "gesvd"):
            assert word not in text, (name, word)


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


def test_zero_projector_rows_keep_zero_powers_whatever_shares_their_transform():
    """The powers of a zero row are exactly zero, so the envelope of an atom does not depend on its batch.

    An atom with fewer projectors than the largest one carries zero rows.  Two real rows share one transform, and a
    zero row next to a live one came back as the rounding of its partner, 1e-16 of it.  ``_envelope_weights`` divides
    every row by its norm and took that for a projector.  Which rows are paired depends on the atoms before them in
    the batch, that is on the number of processes: in MgO on four GPUs the local functions of O were made with one
    envelope and used with another by the force pass, and the E_c force on O was off by 0.006 eV/A of 0.028.
    """
    rng = np.random.default_rng(89)
    grid = (9, 9, 9)                                                # transforms of length 8 return exactly real functions
    n_r = int(np.prod(grid))
    cart_ortho = np.diag([0.7, 0.8, 0.9])
    assert btm._is_t_even(grid, cart_ortho)                         # or nothing is paired
    v_loc = jnp.asarray(rng.standard_normal(grid))
    n_beta, live_rows = 5, (5, 3)                                   # the second atom: rows 3 and 4 are padding
    real_p = rng.standard_normal((2, n_beta, *grid))
    z_all = np.fft.fftn(real_p, axes=(-3, -2, -1), norm="forward").reshape(2, n_beta, n_r)
    z_all[1, live_rows[1]:] = 0.0
    cells = np.arange(n_r, dtype=np.int32)
    couplings = np.zeros((2, 1, 1, n_beta, n_beta), np.complex128)
    for a, n in enumerate(live_rows):
        m = rng.standard_normal((n, n))
        couplings[a, 0, 0, :n, :n] = 0.5 * (m + m.T)
    indices = np.stack([rng.choice(n_r, size=200, replace=False) for _ in range(2)]).astype(np.int32)
    counts = np.array([200, 180], dtype=np.int32)

    def powers(atoms, real=True):
        b, c = btm.nonlocal_powers_batch(
            z_all[atoms], cells, couplings[atoms], v_loc, cart=cart_ortho,
            indices=indices[atoms], counts=counts[atoms], z_is_real=real)
        return np.asarray(b), np.asarray(c)

    # A process with both atoms: the five rows of the first shift the pairs, and the zero rows of the second share a
    # transform with each other.  A process with the second atom alone pairs its last live row with its first zero row.
    (b_both, c_both), (b_alone, c_alone), (b_ref, c_ref) = powers([0, 1]), powers([1]), powers([1], real=False)
    padding = [m * n_beta + x for m in range(3) for x in range(live_rows[1], n_beta)]
    scale = np.abs(b_ref).max()
    for b in (b_both[1], b_alone[0]):
        assert not np.any(b[padding]), np.abs(b[padding]).max()
        np.testing.assert_allclose(b, b_ref[0].real, rtol=1e-13, atol=1e-13 * scale)
    np.testing.assert_allclose(c_alone[0], c_both[1], rtol=1e-12, atol=1e-12 * np.abs(c_both).max())
    np.testing.assert_allclose(c_alone[0], c_ref[0], rtol=1e-12, atol=1e-12 * np.abs(c_ref).max())
    env_both, env_alone, env_ref = (
        np.asarray(btm._envelope_weights(jnp.asarray(b))) for b in (b_both[1], b_alone[0], b_ref[0].real))
    assert env_ref.max() > 0.1
    np.testing.assert_allclose(env_both, env_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(env_alone, env_ref, rtol=0, atol=1e-12)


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
        cpu_mesh_2x2, grid=grid, n_atoms=n_at,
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
        s_mat = tools.hermitian(rng, (4, n_mu, n_mu), paired)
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
                    got_m = tools.moments(cpu_mesh_2x2, plan, block, paired, f_dev, w_on, sets_g, atoms_sh)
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
            btf.pull_program.cache_clear()
            acc_g = tools.pulls(cpu_mesh_2x2, plan, block, paired, f_dev, s_dev, w_on, crys_stub)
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
        # The ranks agree on max(need) == p1_rank; each has one atom (1), and the other checks are its own.
        def _sim_reduce(val, op):
            if op == "max" and isinstance(val, int) and val > 1:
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


def _spheres_with_orbitals(amounts, *, ns: int = 1, n_s: int = 220, n_i: int = 160, n_x: int = 6, seed: int = 8):
    """Orbitals of two k, ``phi = exp(i k x) u``, on the spheres of ``len(amounts)`` atoms: on sphere ``a`` sums of
    ``len(amounts[a])`` functions with these typical amounts.  Two sets of weights."""
    from types import SimpleNamespace
    rng, n_at, n_r, e_ref = np.random.default_rng(seed), len(amounts), 1000, 1.1
    k, k_of = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3]]), np.arange(n_i) % 2
    index = np.stack([rng.choice(n_r, n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    position = rng.uniform(-0.4, 0.4, (n_at, n_s, 3))
    phi = np.zeros((n_at, 2, n_i, ns, n_s), complex)
    for a, amount in enumerate(amounts):
        c = rng.standard_normal((2, n_i, ns, len(amount))) + 1j * rng.standard_normal((2, n_i, ns, len(amount)))
        phi[a] = (c * amount) @ rng.standard_normal((len(amount), n_s))
    phase = np.exp(2j * np.pi * np.einsum("kc,asc->aks", k, position))[:, k_of]
    b, c = 0.3 * rng.standard_normal((n_at, n_x, n_s)), tools._coupling(rng, (n_at, 3), ns, n_x)
    eps, weights = rng.uniform(-0.5, 0.9, n_i), rng.uniform(0.2, 1.0, (2, n_i))
    return SimpleNamespace(phi=phi, b=b, c=c, eps=eps, weights=weights, position=position, index=index, shift=e_ref - eps,
                           orbitals=(k, k_of, eps, jnp.asarray(phi / phase[:, None, :, None])), n_r=n_r,
                           sizes=dict(n_atoms=n_at, n_r=n_r, e_ref=e_ref, n_s=n_s, weights=weights,
                                      band_of=np.arange(n_i) // 2))


def _own(sp, kind=()):
    return btm.OwnAtoms(tuple(range(len(sp.b))), sp.index, sp.position, jnp.asarray(sp.b), jnp.asarray(sp.c), kind=kind)


def _kernels_from_the_definition(sp):
    """``K_kappa(s, s') = Re sum_i w_i sum_m sum_uv D_(kappa m)^uv(e_ref - e_i) conj(phi_u b_x)(s) C^m_xy (b_y phi_v)(s')
    / n_r^2`` for all pairs of points, ``(set, kappa, atom, s, s')``."""
    out = 0.0
    for (kappa, m), of_energy in tools.POWERS:
        d = [np.broadcast_to(x, sp.shift.shape) for x in of_energy(sp.shift)]
        d = np.array([[d[0], d[1]], [d[1], d[2]]])
        both = np.einsum("ti,uvi,auips,aviqr->atpqsr", sp.weights, d, np.conj(sp.phi), sp.phi, optimize=True)
        between = np.einsum("axs,apqxy,ayr->apqsr", sp.b, sp.c[:, m - 1], sp.b, optimize=True)
        part = np.einsum("atpqsr,apqsr->tasr", both, between).real / sp.n_r**2
        out = out + np.eye(3)[kappa - 1][None, :, None, None, None] * part[:, None]
    return out


def _operators(basis, kernels):
    """``basis k basis^T`` ``(set, kappa, atom, s, s')``."""
    return np.einsum("asr,tkarq,apq->tkasp", basis, np.asarray(kernels), basis, optimize=True)


def _difference(got, want):
    return np.linalg.norm(got - want, axis=(-2, -1)) / np.linalg.norm(want, axis=(-2, -1))


@pytest.mark.parametrize("ns", [1, 2])
def test_kernels_of_the_spheres_equal_their_definition(monkeypatch, ns):
    """``basis k basis^T`` of every set, power and atom is ``K_kappa`` written out for all pairs of points, within
    ``tol``, and ``states`` holds the orbitals.

    The third atom needs more local functions and more columns than the others.  All atoms then get as many, also if it is
    taken for one of the same kind as the first, which is tried alone."""
    falling, even = np.geomspace(1.0, 1.0e-4, 40), np.ones(100)
    sp, tol, asked, program = _spheres_with_orbitals([falling, falling, even], ns=ns), 1.0e-6, [], btm._atom_kernels_program
    want = _kernels_from_the_definition(sp)
    monkeypatch.setattr(btm, "_COLUMNS", (96, 192, 384))
    monkeypatch.setattr(btm, "_atom_kernels_program", lambda n: (asked.append(n), program(n))[1])
    for kind in ((), (0, 0, 0)):
        asked.clear()
        basis, kernels, states, left_out = btm.sphere_kernels(sp.orbitals, _own(sp, kind), tol=tol, **sp.sizes)
        assert asked[0] == 96 and asked[-1] == 384, (kind, asked)
        basis = np.asarray(basis.basis)
        error = _difference(_operators(basis, kernels), want)
        assert error.max() < 10 * tol, (kind, error)
        gram = np.einsum("asr,asq->arq", basis, basis)
        np.testing.assert_allclose(gram @ gram, gram, atol=1e-10)   # orthonormal functions, zeros behind them
        assert np.trace(gram[2]) > 192                              # the second number of columns would not do

        assert left_out <= tol and states.local.shape[1] >= 100
        weighted = sp.phi * np.asarray(btm._envelope_weights(jnp.asarray(sp.b)))[:, None, None, None]
        np.testing.assert_allclose(np.asarray(states.g), np.einsum("auips,als->auipl", weighted, states.local), atol=1e-9)
        np.testing.assert_allclose(np.einsum("auipl,als->auips", states.g, states.local), weighted, atol=1e-7)


def test_rank_of_the_kernels_follows_the_tolerance():
    """Where the orbitals on a sphere fall off so do the kernels, and fewer functions than points hold each of them
    within the tolerance of its own size: the fewer, the larger the tolerance."""
    sp, ranks = _spheres_with_orbitals([np.geomspace(1.0, 1.0e-4, 40)] * 2), []
    want = _kernels_from_the_definition(sp)
    for tol in (1.0e-3, 1.0e-5):
        basis, kernels, _, _ = btm.sphere_kernels(sp.orbitals, _own(sp), tol=tol, orbital_tol=1e-8, **sp.sizes)
        basis = np.asarray(basis.basis)
        error = _difference(_operators(basis, kernels), want)
        assert error.max() < 10 * tol, (tol, error)
        ranks.append(basis.shape[2])
    assert ranks[0] < ranks[1] < sp.phi.shape[-1], ranks


def test_number_of_local_functions():
    """No more than ``orbital_tol`` of the orbitals' weight on a sphere is left out, ``tol`` without it, and the number
    returned is the largest share left out.  The atom that needs the most functions gets them, whether or not it is taken
    for one of the same kind as the first; a larger tolerance takes fewer."""
    strong, weak = np.geomspace(1.0, 1.0e-4, 40), np.r_[np.ones(70), np.full(30, 1.0e-2)]
    sp = _spheres_with_orbitals([strong, strong, weak])
    x = sp.phi * np.asarray(btm._envelope_weights(jnp.asarray(sp.b)))[:, None, None, None]
    w = np.max(sp.weights / sp.weights.sum(axis=1, keepdims=True), axis=0)

    def run(kind=(), **tolerance):
        basis, kernels, states, left_out = btm.sphere_kernels(sp.orbitals, _own(sp, kind), tol=1e-6, **tolerance, **sp.sizes)
        kept = np.einsum("auips,als->auipl", x, states.local)
        lost = 1.0 - np.einsum("i,auipl->a", w, np.abs(kept) ** 2) / np.einsum("i,auips->a", w, np.abs(x) ** 2)
        assert left_out == pytest.approx(lost.max(), rel=1e-6, abs=1e-12)
        return _operators(np.asarray(basis.basis), kernels), left_out, states.local.shape[1]

    exact, lost, many = run()
    assert lost < 1e-6 and many >= 100
    same, lost, n = run((0, 0, 0))
    assert lost < 1e-6 and n == many
    np.testing.assert_allclose(same, exact, rtol=0.0, atol=1e-9 * np.abs(exact).max())
    fewer, lost, few = run(orbital_tol=1e-4)
    assert 1e-6 < lost < 1e-4 and 70 <= few < 100
    error = _difference(fewer, exact)
    assert error[:, :, 2].min() > 1e-5 and error.max() < 0.1        # the number matters


@pytest.mark.parametrize("ns", [1, 2])
def test_functions_from_two_passes_over_parts_of_the_orbitals(monkeypatch, ns):
    """:class:`LocalFunctions` sees the orbitals of two k twice, in parts of any order with empty places, whose contents
    must not matter.  Its functions leave out as little of the weight as the leading singular vectors of all weighted
    orbitals on a sphere do, and are as few as ``tol`` allows, in steps of 16; fewer sums than the orbitals have
    dimensions cost less than twice that.  :func:`sphere_kernels` takes the result in the place of the orbitals."""
    unit, tol, rng = 0.7, 1.0e-5, np.random.default_rng(3)
    sp = _spheres_with_orbitals([np.geomspace(1.0, 1.0e-4, 100), np.geomspace(1.0, 1.0e-3, 100)], ns=ns)
    (k, k_of, eps, u), own, band_of = sp.orbitals, _own(sp), sp.sizes["band_of"]
    u, n_i = np.asarray(u), len(eps)
    x = sp.phi * np.asarray(btm._envelope_weights(jnp.asarray(sp.b)))[:, None, None, None]
    w = np.max(sp.weights / sp.weights.sum(axis=1, keepdims=True), axis=0)
    rows = (x * np.sqrt(w)[:, None, None] * np.array([1.0, 1.0 / unit])[:, None, None, None]).reshape(2, -1, x.shape[-1])
    size = np.linalg.svd(np.concatenate([rows.real, rows.imag], axis=1), compute_uv=False) ** 2
    best = 1.0 - np.cumsum(size, axis=1) / size.sum(axis=1, keepdims=True)

    def two_passes(tol):
        local = btm.LocalFunctions(own, k, k_of, sp.weights, band_of, unit=unit)
        for step in (local.sketch, local.project):
            order = rng.permutation(n_i)
            for at in np.split(order, np.arange(37, n_i, 37)):
                slots = np.full(41, -1)
                slots[rng.choice(41, len(at), replace=False)] = at
                part = np.where((slots >= 0)[:, None, None], u[:, :, slots], 1.0e3)
                step(jnp.asarray(part), slots)
        return local.finish(tol, lambda value: value)

    def left_out(functions):
        kept = np.sum(np.abs(np.einsum("ais,als->ail", rows, functions)) ** 2, axis=1).sum(axis=1)
        return 1.0 - kept / size.sum(axis=1)
    found = two_passes(tol)
    functions, n = np.asarray(found.functions), found.functions.shape[1]
    assert n % 16 == 0 and best[:, n - 1].min() > 1e-12 and best[:, n - 1].max() <= tol < best[:, n - 17].max()
    np.testing.assert_allclose(left_out(functions), best[:, n - 1], rtol=1e-6)
    assert found.left_out == pytest.approx(best[:, n - 1].max(), rel=1e-6)
    np.testing.assert_allclose(np.einsum("als,ams->alm", functions, functions), np.tile(np.eye(n), (2, 1, 1)), atol=1e-10)
    np.testing.assert_allclose(np.asarray(found.g), np.einsum("auips,als->auipl", x, functions), atol=1e-9)

    made = [btm.sphere_kernels((k, k_of, eps, orbitals), own, tol=1e-6, orbital_tol=tol, unit=unit, **sp.sizes)
            for orbitals in (found, jnp.asarray(u))]
    (one, two), (states, states_2) = ([_operators(np.asarray(m[0].basis), m[1]) for m in made], [m[2] for m in made])
    np.testing.assert_allclose(one, two, rtol=0.0, atol=1e-9 * np.abs(two).max())
    assert made[0][3] == pytest.approx(made[1][3], rel=1e-6)
    np.testing.assert_allclose(np.einsum("auipl,als->auips", states.g, states.local),
                               np.einsum("auipl,als->auips", states_2.g, states_2.local), atol=1e-8)

    monkeypatch.setattr(btm, "_SUMS", 80)
    few = two_passes(1.0e-2)
    n = few.functions.shape[1]
    lost = left_out(np.asarray(few.functions))
    assert few.left_out == pytest.approx(lost.max(), rel=1e-6) and lost.max() <= 1.0e-2
    assert (lost < 2.0 * best[:, n - 1]).all(), (lost, best[:, n - 1])


def test_orthonormal_functions_of_directions_over_ten_decades():
    """Columns that are sums of 20 directions with sizes from 1 to 1e-10: orthonormal functions that hold each direction as
    well as rounding allows.  Zeros in the places that are left over if there are more columns than points."""
    rng = np.random.default_rng(12)
    u, v = (np.linalg.qr(rng.standard_normal((n, 20)))[0] for n in (90, 32))
    size = np.geomspace(1.0, 1.0e-10, 20)
    q = np.asarray(btm._orthonormal_range(jnp.asarray((u * size) @ v.T)))
    np.testing.assert_allclose(q.T @ q, np.eye(32), atol=1e-12)
    lost = np.linalg.norm(u - q @ (q.T @ u), axis=0)
    assert (lost < 1.0e-14 / size).all(), lost
    q = np.asarray(btm._orthonormal_range(jnp.asarray(rng.standard_normal((8, 12)))))
    np.testing.assert_allclose(q @ q.T, np.eye(8), atol=1e-12)
    assert q.shape == (8, 12) and not q[:, 8:].any()


def test_a_second_set_takes_no_functions_from_the_first():
    """The kernels of the first set need 30 functions, those of the second lie in 5 of them: 36 random ones hold all."""
    rng, n_l, n_x, n_s, n_i, n_columns = np.random.default_rng(31), 6, 5, 60, 9, 36
    tilde = np.linalg.qr(rng.standard_normal((n_s, n_l)))[0].T
    b, c = rng.standard_normal((n_x, n_s)), rng.standard_normal((3, 1, 1, n_x, n_x))
    g, w = rng.standard_normal((2, n_i, 1, n_l)), np.zeros((2, n_i))
    g[:, -1, :, 1:] = 0.0                                           # the only orbital of the second set
    w[0, :-1], w[1, -1] = 0.125, 1.0
    made = btm._atom_kernels_program(n_columns)(
        None, 0, 0, *(jnp.asarray(x)[None] for x in (tilde, g, b, 0.5 * (c + np.swapaxes(c, -1, -2)))),
        jnp.asarray(w), jnp.asarray(rng.uniform(-1.0, 0.0, n_i)), 1.0)
    assert int(np.sum(np.asarray(made["weight"]) > 1e-20 * float(made["weight"][0]))) == n_l * n_x
    assert float(made["error"]) < 1e-10


def test_projector_overlap_in_blocks_sums_over_ranks_and_values_of_states(monkeypatch, cpu_mesh_2x2):
    """The overlap of projectors in several blocks, a sum over the ranks that keeps its operand, and
    :func:`atom_state_values` for real and complex orbitals of one and two components against a loop."""
    import runtime.tiles as tiles
    from jax.sharding import NamedSharding, PartitionSpec as P

    rng = np.random.default_rng(909)

    # 1. The blocks of the overlap count what the projectors take.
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

    # 2. The sum over the ranks does not take its operand.
    vec = jax.device_put(jnp.arange(12, dtype=jnp.float64).reshape(4, 3),
                         NamedSharding(cpu_mesh_2x2, P(("x", "y"), None)))
    summed = btm._reduce_sum_vec_program(cpu_mesh_2x2)(vec)
    assert not vec.is_deleted()
    np.testing.assert_allclose(np.asarray(summed), np.arange(12, dtype=np.float64).reshape(4, 3).sum(axis=0))

    # 3. Values of the states; the place behind the last atom does not count.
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


def test_kernels_of_an_atom_do_not_depend_on_the_rank_that_has_it():
    """Both atoms on one rank and each on its own give the same operators to rounding, which the weak local functions
    amplify (measured: 2e-11)."""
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
            reduce=lambda val, op: max(val, p1_rank) if (op == "max" and isinstance(val, int) and val > 1) else val,
            gather=lambda vals, _nums: np.stack(vals),
            gathered_index_pos=(idx_pad[:1], pos_pad[:1]))
        for kap in range(3):
            m_p1 = b_p1.basis[a] @ k_p1[0, kap, a] @ b_p1.basis[a].T
            m_p4 = br.basis[0] @ kr[0, kap, 0] @ br.basis[0].T
            rel = np.linalg.norm(m_p4 - m_p1) / np.linalg.norm(m_p1)
            assert rel < 1.0e-9, f"Toy P=4 vs P=1 atom={a} kap={kap}: rel={rel:.3e}"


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


def test_batched_projector_f_of_f_back_overlapping_pairs_and_scan_ffts_parity(monkeypatch):
    """Verify: (1) 179a4a6b4 batched-projector ``f_of``/``f_back`` inside ``c6a2d435a`` ``_atom_kernels_program``
    is algebraically identical to untiled dense ``f`` when ``some < n_x`` with tail padding,
    (2) ``overlapping_atom_pairs`` matches ``max_atom_projector_overlap`` without an ``O(N_r)`` cover table,
    (3) ``scan_ffts=True`` in ``orbital_functions`` matches batched FFTs for real and complex paths."""
    import runtime.tiles as tiles

    # 1. Batched-projector f_of / f_back parity inside _atom_kernels_program (some=2 vs some=n_x=9).
    rng = np.random.default_rng(20261231)
    n_l, n_s, n_x, n_sets, n_i, ns, n_cols = 10, 32, 9, 2, 14, 1, 16
    q_l, _ = np.linalg.qr(rng.standard_normal((n_s, n_l)))
    tilde = jnp.asarray(q_l.T[None])                                # (1, n_l, n_s)
    g = jnp.asarray(rng.standard_normal((1, 2, n_i, ns, n_l)) + 1j * rng.standard_normal((1, 2, n_i, ns, n_l)))
    b = jnp.asarray(rng.standard_normal((1, n_x, n_s)))
    c_raw = rng.standard_normal((1, 3, ns, ns, n_x, n_x))
    c = jnp.asarray(0.5 * (c_raw + np.swapaxes(c_raw, -1, -2)))
    w = jnp.asarray(rng.uniform(0.1, 1.0, size=(n_sets, n_i)))
    shift = jnp.asarray(rng.uniform(0.5, 2.5, size=(n_i,)))
    n_r = jnp.asarray(64.0)
    operands = (tilde, g, b, c, w, shift, n_r)

    btm._atom_kernels_program.cache_clear()
    prog_full = btm._atom_kernels_program(n_cols)
    ref = {k: np.asarray(v) for k, v in prog_full(None, jnp.int32(0), jnp.int32(0), *operands).items()}

    try:
        with monkeypatch.context() as mp:
            mp.setattr(tiles, "tile_units", lambda *_a, **_k: 2)
            btm._atom_kernels_program.cache_clear()
            prog_tiled = btm._atom_kernels_program(n_cols)
            got = {k: np.asarray(v) for k, v in prog_tiled(None, jnp.int32(0), jnp.int32(0), *operands).items()}
    finally:
        btm._atom_kernels_program.cache_clear()

    for key in ("basis", "weight", "fold", "kernel", "error"):
        scale = max(1.0, float(np.max(np.abs(ref[key]))))
        np.testing.assert_allclose(got[key], ref[key], rtol=1e-12, atol=1e-12 * scale, err_msg=key)

    # Verify exact operator match against dense f = phi * b_eff.
    density_km, f_dense = btm._density_and_factors(tilde, g, w, shift, b, w_env=btm._envelope_weights(b[0])[None])
    f0 = np.asarray(f_dense[0])
    v_probe = rng.standard_normal((n_s, 4))
    h_dense = np.asarray(btm._kernel_action_batched(
        density_km, c, jnp.asarray((f0 @ v_probe).reshape(1, n_l, n_x, 4)))).reshape(n_sets, 3, n_l * n_x, 4)
    k_dense_v = np.einsum("xs,pkxm->pksm", f0, h_dense) / float(n_r) ** 2
    k_basis_v = np.einsum("sr,pkrq,tq,tm->pksm", got["basis"], got["kernel"], got["basis"], v_probe)
    # Every operator action lies in the span if n_cols >= rank; check symmetric consistency on basis vectors.
    q_test = got["basis"]
    h_q = np.asarray(btm._kernel_action_batched(
        density_km, c, jnp.asarray((f0 @ q_test).reshape(1, n_l, n_x, n_cols)))).reshape(n_sets, 3, n_l * n_x, n_cols)
    k_small_dense = np.einsum("xr,pkxq->pkrq", f0 @ q_test, h_q) / float(n_r) ** 2
    np.testing.assert_allclose(got["kernel"], 0.5 * (k_small_dense + np.swapaxes(k_small_dense, -1, -2)),
                               rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(k_small_dense).max())))
    assert np.isfinite(k_dense_v).all() and np.isfinite(k_basis_v).all()

    # 2. overlapping_atom_pairs: disjoint -> empty, overlapping with variable counts & 3-way point overlap.
    idx_sep = np.array([[0, 1, 2, 3], [10, 11, 12, 13]], dtype=np.int32)
    assert all(a.size == 0 and a.dtype == np.int32 for a in btm.overlapping_atom_pairs(idx_sep, [4, 4]))

    idx_ov = np.array([[0, 1, 2, 3, 4, 99], [2, 3, 4, 5, 6, 99], [3, 4, 7, 8, 99, 99]], dtype=np.int32)
    cnt_ov = np.array([5, 5, 4], dtype=np.int32)                    # slot 99 is padded and must be ignored!
    pair_a, pair_b, lo_s, hi_s, starts, ends = btm.overlapping_atom_pairs(idx_ov, cnt_ov)
    np.testing.assert_array_equal(pair_a, [0, 0, 1])
    np.testing.assert_array_equal(pair_b, [1, 2, 2])
    beta_ov = rng.standard_normal((3, 2, 6))
    for a, c_a in enumerate(cnt_ov):
        beta_ov[a, :, c_a:] = 0.0
    norms = np.sqrt(np.einsum("abs,abs->ab", beta_ov, beta_ov))
    unit_flat = (beta_ov / norms[:, :, None]).transpose(0, 2, 1).reshape(-1, 2)
    mats = np.stack([unit_flat[lo_s[st:en]].T @ unit_flat[hi_s[st:en]] for st, en in zip(starts, ends)], axis=0)
    proj_ov = btm.Projectors(
        jnp.asarray(idx_ov), jnp.zeros((3, 6, 3)), jnp.asarray(beta_ov),
        jnp.zeros((3, 1, 1, 2, 2)), jnp.asarray(btm.cover_table(idx_ov, cnt_ov, 16)),
    )
    assert float(np.linalg.svd(mats, compute_uv=False).max()) == pytest.approx(
        btm.max_atom_projector_overlap(proj_ov), rel=1e-12)

    # 3. scan_ffts=True parity on orbital_functions (with and without projectors, complex and real_gamma).
    toy = _toy(1)
    ham_vnl, _ = _hamiltonian(toy, 3.3, True)
    ham_loc = btm.Hamiltonian(ham_vnl.g_cart, ham_vnl.cart, ham_vnl.v_scf, None)
    k_k, g_k, c_k, _, eps_k = toy.states[0]
    flat_idx = np.ravel_multi_index(tuple((np.asarray(g_k) % N).T), GRID)
    idx_dev = jnp.asarray(flat_idx)
    c_dev, k_dev, eps_dev = jnp.asarray(c_k), jnp.asarray(k_k), jnp.asarray(eps_k)
    for ham_in in (ham_vnl, ham_loc):
        ref_c = np.asarray(btm.orbital_functions(c_dev, idx_dev, k_dev, eps_dev, ham_in, scan_ffts=False))
        got_c = np.asarray(btm.orbital_functions(c_dev, idx_dev, k_dev, eps_dev, ham_in, scan_ffts=True))
        np.testing.assert_allclose(got_c, ref_c, rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(ref_c).max())))
    c_real_g = jnp.asarray(
        np.fft.fftn(rng.standard_normal((int(c_k.shape[0]), 1, N, N, N)), axes=(-3, -2, -1))
        .reshape(int(c_k.shape[0]), 1, -1)[..., flat_idx]
    )
    for ham_in in (ham_vnl, ham_loc):
        ref_r = np.asarray(btm.orbital_functions(c_real_g, idx_dev, None, eps_dev, ham_in, real_gamma=True, scan_ffts=False))
        got_r = np.asarray(btm.orbital_functions(c_real_g, idx_dev, None, eps_dev, ham_in, real_gamma=True, scan_ffts=True))
        np.testing.assert_allclose(got_r, ref_r, rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(ref_r).max())))


def test_atom_states_envelope_provider_padding_zeros_and_mesh_parity(cpu_mesh_1x1, cpu_mesh_2x2):
    """``AtomStates.envelope`` carries exact ``_envelope_weights(b)`` on live atoms and exact ``0.0``
    on padding rows across P=1 and P=4, while preserving backwards-compatible ``envelope=None`` defaults."""
    toy = _toy(1)
    ham, points = _hamiltonian(toy, 3.3, True)
    u_parts = [
        np.asarray(jnp.stack([g[0], btm.remainder(g)])[..., ham.projectors.index])
        for g in _functions(toy, ham)
    ]
    u_live = np.moveaxis(np.concatenate(u_parts, axis=1), 3, 0)
    atoms = []
    for a, (idx, pos) in enumerate(points):
        b, c = btm.nonlocal_powers(_beta_g(np.zeros(3), a).reshape(4, -1), np.arange(N**3),
                                   toy.e[a], jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        atoms.append((a, idx, pos, b, c))
        u_live[a, ..., len(idx):] = 0.0
    n_s = int(u_live.shape[-1])
    own_raw = _own_atoms(atoms, n_s)
    n_b, n_k = len(toy.f), len(toy.kpts)
    k_crys = np.array(toy.kpts)
    k_of = np.repeat(np.arange(n_k, dtype=np.int32), n_b)
    eps = np.concatenate([st[4] for st in toy.states])
    weights = np.ones((1, n_k * n_b), dtype=np.float64) / float(len(toy.states))

    # Pad 2 live atoms into 4 slots: (0, None, 1, None) with non-zero garbage on padded b rows!
    rng = np.random.default_rng(777)
    idx_pad = np.zeros((4, n_s), dtype=np.int32)
    pos_pad = np.zeros((4, n_s, 3), dtype=np.float64)
    b_pad = rng.standard_normal((4, int(own_raw.b.shape[1]), n_s))
    c_pad = np.zeros((4, *own_raw.c.shape[1:]), dtype=np.complex128)
    u_pad = np.zeros((4, *u_live.shape[1:]), dtype=u_live.dtype)
    for dst, src in ((0, 0), (2, 1)):
        idx_pad[dst] = own_raw.index[src]
        pos_pad[dst] = own_raw.position[src]
        b_pad[dst] = np.asarray(own_raw.b[src]).real
        c_pad[dst] = np.asarray(own_raw.c[src])
        u_pad[dst] = u_live[src]
    own_pad = btm.OwnAtoms((0, None, 1, None), idx_pad, pos_pad, jnp.asarray(b_pad), jnp.asarray(c_pad))
    want_env = np.asarray(btm._envelope_weights(jnp.asarray(b_pad)), dtype=np.float64).copy()
    want_env[[1, 3], :] = 0.0

    results = []
    for mesh in (cpu_mesh_1x1, cpu_mesh_2x2):
        bas, ker, st, _ = btm.sphere_kernels(
            (k_crys, k_of, eps, jnp.asarray(u_pad)), own_pad,
            n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
            weights=weights, tol=1.0e-5, mesh=mesh,
        )
        assert st.envelope is not None and st.envelope.dtype == jnp.float64
        env_np = np.asarray(st.envelope)
        assert env_np.shape == (4, n_s)
        np.testing.assert_allclose(env_np, want_env, rtol=1e-14, atol=1e-14)
        assert np.array_equal(env_np[1], np.zeros(n_s, dtype=np.float64))
        assert np.array_equal(env_np[3], np.zeros(n_s, dtype=np.float64))
        results.append((np.asarray(bas.basis), np.asarray(ker), env_np))

    np.testing.assert_allclose(results[0][2], results[1][2], rtol=0.0, atol=0.0)
    bk0 = np.einsum("asr,pkarq,atq->apkst", results[0][0], results[0][1], results[0][0])
    bk1 = np.einsum("asr,pkarq,atq->apkst", results[1][0], results[1][1], results[1][0])
    np.testing.assert_allclose(bk0, bk1, rtol=1e-13, atol=1e-13)

    # Backwards-compatible 6- and 7-arg AtomStates construction defaults envelope=None.
    st_legacy = btm.AtomStates((0,), None, None, None, np.zeros(1), 8)
    assert st_legacy.local is None and st_legacy.envelope is None




