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


def _projectors(toy, radius=3.3):
    """The toy's nonlocal potential on spheres of FFT grid points."""
    points = [btm.sphere_points(TAU[a], radius, (N,) * 3, AVEC) for a in range(2)]
    n_s = max(len(x[0]) for x in points)
    index, position = np.zeros((2, n_s), np.int32), np.zeros((2, n_s, 3))
    beta = np.zeros((2, 4, n_s))
    for a, (idx, pos) in enumerate(points):
        index[a, :len(idx)], position[a, :len(idx)] = idx, pos
        beta[a, :, :len(idx)] = _ifft(_beta_g(np.zeros(3), a)).reshape(4, -1)[:, idx].real
    return btm.Projectors(*(jnp.asarray(x) for x in (index, position, beta, np.stack(toy.e))))


def _spheres(toy, weights, radius=3.3):
    """The nonlocal kernels for the orbital sets ``weights`` (set, k, n), and the state data."""
    points = [btm.sphere_points(TAU[a], radius, (N,) * 3, AVEC) for a in range(2)]
    n_s = max(len(x[0]) for x in points)
    projectors, atoms = _projectors(toy, radius), []
    u = btm.states_at_points(toy.states, jnp.asarray(toy.v), projectors.index, cart=CART,
                             projectors=projectors)
    for a, (idx, pos) in enumerate(points):
        # The kernels want functions normalized like u: mean |u|^2 = 1.
        b, c = btm.nonlocal_powers(_ifft(_beta_g(np.zeros(3), a)), toy.e[a],
                                   jnp.asarray(toy.v - E_REF), cart=CART, index=idx)
        atoms.append((a, idx, pos, b, c))
        u[a, ..., len(idx):] = 0.0
    n = len(toy.f)
    orbitals = (np.array(toy.kpts), np.repeat(np.arange(len(toy.kpts)), n),
                np.concatenate([st[4] for st in toy.states]), u)
    return btm.sphere_kernels(orbitals, atoms, n_atoms=2, n_r=N**3, e_ref=E_REF, n_s=n_s,
                              weights=np.asarray(weights).reshape(len(weights), -1))


def _padded(g, coef, pad=7):
    """Pad the G list as the zeta sphere does: zero coefficients, a sentinel vector."""
    plan = SphereBoxPlan.from_gvecs(g[:, 0], g[:, 1], g[:, 2], (N,) * 3)
    mask = np.arange(len(g) + pad) < len(g)
    g = np.concatenate([g, np.full((pad, 3), 10**6)])
    return (jnp.asarray(np.pad(coef, ((0, 0), (0, pad)))), jnp.asarray(g),
            dict(mask=jnp.asarray(mask), plan=plan, grid=(N,) * 3))


def _arrays(kern):
    return None if kern is None else tuple(
        jnp.asarray(x) for x in (kern.index, kern.position, kern.basis, kern.kernel))


def _closure(toy, g, coef, q, *, f=None, nonlocal_part=True, radius=3.3, sum_rule=True):
    f = np.broadcast_to(toy.f if f is None else f, (len(toy.kpts), len(toy.f)))
    states = [(*st[:3], f[k], st[4]) for k, st in enumerate(toy.states)]
    theta, _ = btm.orbital_tables(
        states, jnp.asarray(toy.v), cart=CART, n_k=len(states),
        projectors=_projectors(toy, radius) if nonlocal_part else None)
    # A second set rides along: the basis must serve both.
    sets = np.stack([f, np.ones_like(f)]) / len(states)
    kern = _spheres(toy, sets, radius)[0][0] if nonlocal_part else None
    coef, g, kw = _padded(g, coef)
    constant = btm.constant_field_rows(theta, _arrays(kern), (N,) * 3, CART, LONG_WAVES)
    left, right = btm.closure_rows(
        coef, g, jnp.asarray(q), cart=jnp.asarray(CART),
        sets=[(theta, _arrays(kern), constant if sum_rule else 0.0 * constant)], **kw)
    return np.asarray(jnp.einsum("mx,knx->kmn", jnp.conj(left), right[0]))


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


@pytest.mark.parametrize("ns", [1, 2])
def test_single_states_from_the_transposed_closure(ns):
    """``sum_kappa Tr[S_kappa M_kappa]`` of every orbital by itself, from tables without mu."""
    toy, q = _toy(ns).in_sphere(3.0), np.array([0.31, -0.12, 0.22])
    rng = np.random.default_rng(11)
    g, coef, fields = _fields(rng, q)
    m = len(fields)
    s = rng.standard_normal((2, 4, m, m)) + 1j * rng.standard_normal((2, 4, m, m))
    s = s + np.conj(np.swapaxes(s, -1, -2))
    s *= np.array([1.0, 0.3, 0.05, 0.01])[None, :, None, None]
    n, ref = len(toy.f), np.zeros((2, len(toy.f)))
    for i in range(n):
        alone = copy.copy(toy)
        alone.states = [(*st[:3], (np.arange(n) == i) * 1.0, st[4]) for st in toy.states]
        ref[:, i] = np.einsum("ekvm,kmv->e", s, alone.brute(fields, q, eigenstates=True)).real
    sets = np.stack([np.broadcast_to(toy.f, (2, n)), np.ones((2, n))]) / 2
    (kern, _), states, left_out = _spheres(toy, sets)
    assert left_out < 1e-6
    coef, g_int, kw = _padded(g, coef)
    sphere = _arrays(kern)
    left = btm.closure_left(coef, g_int, jnp.asarray(q), sphere=sphere, **kw)
    y = jnp.einsum("ekmv,mx->ekvx", jnp.asarray(s), left)
    pulled = btm.closure_pull(y, coef, g_int, jnp.asarray(q), sphere=sphere,
                              cart=jnp.asarray(CART), **kw)
    table, kernel = btm.fold_constant(*pulled, sphere=sphere[:3], grid=(N,) * 3, cart=CART,
                                      long_waves=LONG_WAVES)
    got = btm.state_values(table, toy.states, jnp.asarray(toy.v), cart=CART,
                           projectors=_projectors(toy))
    local = got.mean(axis=1)
    got = got + btm.atom_state_values(kernel, states).reshape(got.shape)
    # The tables hold the time-reversal average, i.e. the mean over k and -k.
    err = np.abs(got.mean(axis=1) - ref).max() / np.abs(ref).max()
    assert err < 2e-4, (err, got.mean(axis=1), ref)
    # Control: the nonlocal part is needed.
    assert np.abs(local - ref).max() / np.abs(ref).max() > 50 * err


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
    _, spill = btm.orbital_tables(toy.states, jnp.asarray(toy.v), cart=CART, n_k=2,
                                  projectors=_projectors(toy))
    want = sum(f * np.sum(np.abs(toy.apply(u, k, e))**2) / N**3 for k, gk, c, fs, es in toy.states
               for f, e, u in zip(fs, es, toy.periodic(gk, c))) / 2
    assert abs(spill - want) < 1e-3 * want
