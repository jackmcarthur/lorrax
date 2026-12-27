"""Closure moments of the density response from the occupied orbitals alone.

For fields ``F_nu`` (functions on the FFT grid with crystal momentum q) this module
evaluates, for kappa = 0..3 and WITHOUT empty states,

    M_kappa[mu, nu] = (1/N_k) sum_{ik} f_ik <F_mu psi_ik| (H - eps_ik)^kappa |F_nu psi_ik>.

The sum over final states is complete, so subtracting the stored bands
(:mod:`gw.band_tail`) leaves the bands that are not stored.  Energies in Ry,
``H = p^2 + V(r) + V_NL``, ``p = -i grad``.

Local part.  Write ``h = p^2 + V - eps``.  A plane wave only shifts the momentum,

    (h) e^{iQr} psi = e^{iQr} (h + 2 Q.p + Q^2) psi,

so powers are polynomials in Q times derivatives of the orbital.  With the orbital
functions ``g_I`` of :data:`ORBITAL_FUNCTIONS` and the filtered fields ``w_J F``

    M_kappa = sum_{IJ} int conj(w_I F_mu) Theta_IJ(r) (w_J F_nu),
    Theta_IJ(r) = (1/N_k) sum_ik f_ik Re conj(g_I) g_J .

The tables ``Theta`` are built once; they do not depend on q.

Nonlocal part.  ``V_NL`` acts inside spheres around the atoms.  There

    (H - eps)^kappa - (h)^kappa = sum_m binom(kappa, m) (-eps)^(kappa-m) N_m,
    N_m = H_0^m - h_0^m   (eps = 0),

and the orbital sum collapses into one matrix per atom on the grid points ``s`` of the
sphere, again independent of q and of low rank:

    K_kappa(s, s') = sum_m binom(kappa, m) [sum_ik f (-eps)^(kappa-m) conj(psi(s)) psi(s')] N_m(s, s').

Nothing is stored or summed for pairs (k, q).  Cost per q: 27 FFTs per field and one
product ``N_mu^2 (N_G + N_sphere)`` per moment.

Time-reversal symmetry is assumed (the tables and kernels are real); the caller
refuses magnetic runs.  Spinor orbitals and spin-orbit projectors are supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from common.fft_helpers import SphereBoxPlan

#: The orbital functions, in table order.  ``d`` is the Cartesian gradient.
ORBITAL_FUNCTIONS = (
    "psi", "h psi", "d_x psi", "d_y psi", "d_z psi", "h h psi",
    "{h, d_x} psi", "{h, d_y} psi", "{h, d_z} psi",
    "d_x d_x psi", "d_x d_y psi", "d_x d_z psi",
    "d_y d_y psi", "d_y d_z psi", "d_z d_z psi")
_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
N_LEFT = 5
N_ORB = len(ORBITAL_FUNCTIONS)
N_MOMENTS = 4


# ---------------------------------------------------------------------------
# Tables of the occupied orbitals
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _orbital_table_program(grid: tuple[int, int, int]):
    """``Theta += weight * sum_{i, spin} f_i Re conj(g_I) g_J`` for one k point."""
    functions = _orbital_functions(grid)

    @jax.jit
    def add(theta, c_box, k_cart, f, eps, v_loc):
        # The spin sum is part of the orbital sum.
        g = functions(c_box, k_cart, eps, v_loc).reshape(N_ORB, -1, int(np.prod(grid)))
        w = jnp.repeat(f, c_box.shape[1])
        left = g[:N_LEFT] * w[None, :, None]
        return theta + jnp.real(jnp.einsum("Iir,Jir->IJr", jnp.conj(left), g))

    return add


@lru_cache(maxsize=8)
def _orbital_functions(grid: tuple[int, int, int]):
    """:data:`ORBITAL_FUNCTIONS` of a block of orbitals: ``(N_ORB, nb, ns, N_r)``."""
    full = SphereBoxPlan.full(grid)

    def functions(c_box, k_cart, eps, v_loc):
        # c_box (nb, ns, *grid): plane-wave coefficients; k_cart (3, *grid) = (k+G).
        def to_r(x):
            return full.compact_to_rbox(x, norm="forward")

        def to_g(x):
            return full.rbox_to_compact(x, norm="forward")
        e = eps[:, None, None, None, None]
        t = jnp.sum(k_cart * k_cart, axis=0)
        ik = 1j * k_cart
        psi = to_r(c_box)
        h_g = (t - e) * c_box + to_g(v_loc * psi)
        h_r = to_r(h_g)
        funcs = [psi, h_r]
        grads = [to_r(ik[a] * c_box) for a in range(3)]
        funcs += grads
        funcs.append(to_r((t - e) * h_g) + v_loc * h_r)
        for a in range(3):
            funcs.append(to_r(ik[a] * h_g + (t - e) * ik[a] * c_box) + v_loc * grads[a])
        funcs += [to_r(ik[a] * ik[b] * c_box) for a, b in _PAIRS]
        return jnp.stack([x.reshape(*c_box.shape[:2], int(np.prod(grid))) for x in funcs])

    return functions


@lru_cache(maxsize=8)
def _orbital_value_program(grid: tuple[int, int, int]):
    """``sum_IJr pull[e, I, J, r] Re conj(g_I) g_J`` orbital by orbital: ``(e, nb)``."""
    functions = _orbital_functions(grid)

    @jax.jit
    def values(pull, c_box, k_cart, eps, v_loc):
        g = functions(c_box, k_cart, eps, v_loc)
        return jax.lax.map(lambda t: jnp.sum(jnp.real(
            jnp.conj(g[:N_LEFT]) * jnp.einsum("IJr,Jnsr->Insr", t, g)), axis=(0, 2, 3)), pull)

    return values


def orbital_tables(orbitals, v_loc, *, cart, n_k: int, block: int = 16):
    """``Theta[I, J, r]`` (Ry units, float64) of all occupied orbitals.

    ``orbitals`` yields per k point ``(k_crys, g_int, coeff, f, eps)`` over the FULL
    k grid: ``coeff`` is ``(n_occ, n_spin, n_G)`` on the integer vectors ``g_int``
    (``n_G``, 3).  ``v_loc`` is the local Kohn-Sham potential on the FFT grid and
    ``cart`` turns crystal into Cartesian momenta (``K_cart = K_crys @ cart``).
    """
    grid = tuple(int(n) for n in v_loc.shape)
    add = _orbital_table_program(grid)
    axes = [np.fft.fftfreq(n, 1.0 / n) for n in grid]
    g_box = np.stack(np.meshgrid(*axes, indexing="ij"))
    theta = jnp.zeros((N_LEFT, N_ORB, int(np.prod(grid))), dtype=jnp.float64)
    v = jnp.asarray(v_loc, dtype=jnp.float64)
    full = SphereBoxPlan.full(grid)
    for k_crys, g_int, coeff, f, eps in orbitals:
        k_cart = jnp.asarray(np.einsum("cxyz,cd->dxyz",
                                       g_box + np.asarray(k_crys)[:, None, None, None], cart))
        g_int = np.asarray(g_int)
        for lo in range(0, coeff.shape[0], block):
            c = jnp.asarray(coeff[lo:lo + block], dtype=jnp.complex128)
            box = full.scatter_gvecs(c, g_int[:, 0], g_int[:, 1], g_int[:, 2])
            theta = add(theta, box, k_cart, jnp.asarray(f[lo:lo + block], jnp.float64),
                        jnp.asarray(eps[lo:lo + block], jnp.float64), v)
    return theta / float(n_k)


def impulse_moments(q2, kinetic, floor, weights, *, spread: float = 2.5):
    """Moments of the energy a momentum transfer gives to an orbital, above a threshold.

    Impulse approximation: ``e^{iQr} psi_n`` has energies ``Q^2 + 2 Q.p`` above ``psi_n``,
    a Gaussian around ``Q^2`` with variance ``spread * (4/3) T_n Q^2``.  Returns
    ``sum_n weights_n int_{floor_n}^inf x^l N(x) dx`` for l = 0..3: ``(4, *q2.shape)``, Ry.
    ``spread`` above 1 stands for the momentum tails of localized orbitals.
    """
    from math import pi

    from scipy.special import erfc
    q2 = np.asarray(q2, float)
    grid = np.linspace(0.0, float(np.sqrt(q2.max())) * 1.0001 + 1.0e-6, 600)[1:]
    mu = (grid**2)[:, None]
    kinetic, floor, weights = (np.asarray(x, float).reshape(1, -1)
                               for x in (kinetic, floor, weights))
    s = np.sqrt(spread * (4.0 / 3.0) * kinetic * mu)
    z = (floor - mu) / s
    p = np.exp(-0.5 * z * z) / np.sqrt(2.0 * pi)
    q0, q1 = 0.5 * erfc(z / np.sqrt(2.0)), p
    q2_, q3 = z * p + q0, (z * z + 2.0) * p
    m = np.stack([q0, mu * q0 + s * q1, mu**2 * q0 + 2 * mu * s * q1 + s**2 * q2_,
                  mu**3 * q0 + 3 * mu**2 * s * q1 + 3 * mu * s**2 * q2_ + s**3 * q3])
    m = np.sum(m * weights, axis=-1)
    return np.stack([np.interp(np.sqrt(q2), np.r_[0.0, grid], np.r_[0.0, x]) for x in m])


def state_values(pull, orbitals, v_loc, *, cart, block: int = 16):
    """``sum_IJr pull[e, I, J, r] theta_n[I, J, r]`` of single orbitals ``n``: ``(e, k, n)``.

    ``theta_n`` is the table :func:`orbital_tables` builds from orbital ``n`` alone with
    ``f = N_k = 1``, so this is that function's transpose.  ``orbitals`` as there.
    """
    grid = tuple(int(n) for n in v_loc.shape)
    values = _orbital_value_program(grid)
    axes = [np.fft.fftfreq(n, 1.0 / n) for n in grid]
    g_box = np.stack(np.meshgrid(*axes, indexing="ij"))
    v, pull = jnp.asarray(v_loc, dtype=jnp.float64), jnp.asarray(pull)
    full = SphereBoxPlan.full(grid)
    out = []
    for k_crys, g_int, coeff, _, eps in orbitals:
        k_cart = jnp.asarray(np.einsum("cxyz,cd->dxyz",
                                       g_box + np.asarray(k_crys)[:, None, None, None], cart))
        g_int, n = np.asarray(g_int), int(coeff.shape[0])
        pad = -n % block
        c = np.pad(np.asarray(coeff), ((0, pad), (0, 0), (0, 0)))
        e = np.pad(np.asarray(eps, float), (0, pad))
        got = []
        for lo in range(0, n + pad, block):
            box = full.scatter_gvecs(jnp.asarray(c[lo:lo + block], dtype=jnp.complex128),
                                     g_int[:, 0], g_int[:, 1], g_int[:, 2])
            got.append(np.asarray(values(pull, box, k_cart, jnp.asarray(e[lo:lo + block]), v)))
        out.append(np.concatenate(got, axis=1)[:, :n])
    return np.stack(out, axis=1)


# ---------------------------------------------------------------------------
# Nonlocal part: one matrix per atom and power
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SphereKernels:
    """``K_kappa`` of every atom in a small real basis on its projector sphere.

    ``index`` (n_at, n_s) points into the flattened FFT grid, ``position`` (n_at, n_s, 3)
    is the crystal position of the point itself (not wrapped into the cell).  ``basis``
    ``(n_at, n_s, r)`` has orthonormal columns and ``kernel`` ``(3, n_at, r, r)`` holds
    ``basis^T K_kappa basis`` for kappa = 1, 2, 3.  Short spheres and small ranks are
    zero padded.
    """

    index: np.ndarray
    position: np.ndarray
    basis: np.ndarray
    kernel: np.ndarray

    @property
    def rows(self) -> int:
        return int(self.basis.shape[0] * self.basis.shape[2])


def sphere_points(tau_crys, radius: float, grid, avec_cart):
    """Grid points within ``radius`` (bohr) of ``tau_crys``: flat index and crystal position."""
    grid = np.asarray(grid)
    inv = np.linalg.inv(np.asarray(avec_cart, float))
    reach = np.ceil(radius * np.linalg.norm(inv, axis=0) * grid).astype(int) + 1
    centre = np.rint(np.asarray(tau_crys) * grid).astype(int)
    m = np.stack(np.meshgrid(*[np.arange(c - r, c + r + 1) for c, r in zip(centre, reach)],
                             indexing="ij"), -1).reshape(-1, 3)
    d = (m / grid - np.asarray(tau_crys)) @ np.asarray(avec_cart, float)
    m = m[np.einsum("ij,ij->i", d, d) <= radius * radius]
    wrapped = m % grid
    flat = (wrapped[:, 0] * grid[1] + wrapped[:, 1]) * grid[2] + wrapped[:, 2]
    if np.unique(flat).size != flat.size:
        raise ValueError(
            f"GATE band_tail_sphere: got: projector sphere of {radius:.2f} bohr overlaps its own "
            "periodic image; want: a sphere inside one cell; why: the nonlocal kernel is built "
            "per atom; fix: use a larger cell or band_tail = off.")
    return flat.astype(np.int32), m / grid


def nonlocal_powers(beta_r, coupling, v_loc, *, cart, index):
    """``N_m = H_0^m - h_0^m`` of one atom as ``sum_xy b_x C_m b_y^dagger``.

    ``beta_r`` (n_beta, *grid): the projectors as periodic grid functions (K = 0);
    ``coupling`` (ns, ns, n_beta, n_beta) in Ry; ``index`` the atom's sphere points.
    Returns ``b`` (3 n_beta, n_s) = ``(beta, h_0 beta, h_0^2 beta)`` at those points and
    ``C`` (3, ns, ns, 3 n_beta, 3 n_beta).
    """
    grid = tuple(int(n) for n in v_loc.shape)
    full = SphereBoxPlan.full(grid)
    n_r = int(np.prod(grid))
    g_box = np.stack(np.meshgrid(*[np.fft.fftfreq(n, 1.0 / n) for n in grid], indexing="ij"))
    t = jnp.asarray((np.einsum("cxyz,cd->dxyz", g_box, cart) ** 2).sum(0))
    b = [jnp.asarray(beta_r)]
    for _ in range(2):
        g = full.rbox_to_compact(b[-1], norm="forward")
        b.append(full.compact_to_rbox(t * g, norm="forward") + v_loc * b[-1])
    b = [x.reshape(int(beta_r.shape[0]), n_r) for x in b]
    e = np.asarray(coupling)
    ns, nb = e.shape[0], e.shape[2]
    # <beta | h_0^p | beta>, spin diagonal; products run over (projector, spin).
    gam = [np.asarray(jnp.conj(b[0]) @ b[p].T) / n_r for p in range(2)]
    flat = e.transpose(2, 0, 3, 1).reshape(nb * ns, nb * ns)
    g0, g1 = (np.kron(x, np.eye(ns)) for x in gam)
    t1 = flat @ g0 @ flat
    t2 = t1 @ g0 @ flat + flat @ g1 @ flat
    zero = np.zeros_like(flat)
    c = np.stack([np.block([[flat, zero, zero], [zero] * 3, [zero] * 3]),
                  np.block([[t1, flat, zero], [flat, zero, zero], [zero] * 3]),
                  np.block([[t2, t1, flat], [t1, flat, zero], [flat, zero, zero]])])
    c = c.reshape(3, 3 * nb, ns, 3 * nb, ns).transpose(0, 2, 4, 1, 3)
    idx = jnp.asarray(index)
    return np.concatenate([np.asarray(x[:, idx]) for x in b]), c


# Sizes of the per-atom program.  Fixed numbers, not data dependent: every rank must
# compile the same programs.
_N_LOCAL = 40                       # local orbital functions per sphere
_N_PROBE = 64                       # random vectors per kernel
_RANK = 192                         # basis functions kept before the common cut


def _kernel_action(theta, c, y):
    """``core_kappa y`` for every orbital set and kappa = 1, 2, 3; ``y`` ``(a, x, v)``.

    ``theta`` ``(set, power, s, t, a, b)``, ``c`` ``(3, s, t, x, y)``.  Returns
    ``(set, 3, a, x, v)``, real.
    """
    cy = jnp.einsum("mstxy,byv->mstbxv", c, y)
    out = []
    for kappa in (1, 2, 3):
        out.append(sum(comb(kappa, m) * jnp.einsum(
            "pstab,stbxv->paxv", theta[:, kappa - m], cy[m - 1]).real
            for m in range(1, kappa + 1)))
    return jnp.stack(out, axis=1)


@partial(jax.jit, static_argnames=("n_local", "n_probe", "rank"))
def _atom_program(x, w_basis, w, b, c, n_r, *, n_local, n_probe, rank):
    """``K_kappa`` of one atom for several orbital sets, in one common basis.

    ``x`` ``(i, spin, s)`` are the orbitals on the sphere, ``w`` ``(set, 3, i)`` their
    weights ``f (-eps)^p`` and ``w_basis`` ``(i,)`` the weights that select the basis.
    The orbitals are first expanded in a few local functions, ``psi = sum_a g_a phi_a``;
    every kernel then lives in the span of the products ``phi_a(s) b_x(s)``.  Both
    spaces are found with random vectors, so all shapes are fixed.
    """
    from distrib_la import eigh_local
    n_s = x.shape[-1]
    keys = jax.random.split(jax.random.key(7), 2)

    def inverse_root(gram, keep):
        ev, u = eigh_local(gram)
        ev, u = ev[::-1][:keep], u[:, ::-1][:, :keep]
        ok = ev > 1.0e-13 * jnp.maximum(ev[0], jnp.finfo(ev.dtype).tiny)
        return u * jnp.where(ok, 1.0 / jnp.sqrt(jnp.where(ok, ev, 1.0)), 0.0)
    # Every term carries a projector, so the orbitals matter where the projectors are:
    # phi is orthonormal in the metric of their envelope.
    norm = jnp.linalg.norm(b, axis=1, keepdims=True)
    metric = jnp.sum((b / jnp.where(norm > 0, norm, 1.0)) ** 2, axis=0)
    rows = (x * jnp.sqrt(w_basis)[:, None, None]).reshape(-1, n_s)
    rows = jnp.concatenate([rows.real, rows.imag])
    phi = jax.random.normal(keys[0], (n_local, rows.shape[0]), rows.dtype) @ rows
    for _ in range(3):
        phi = inverse_root((phi * metric) @ phi.T, n_local).T @ phi
        phi = ((rows * metric) @ phi.T).T @ rows
    phi = inverse_root((phi * metric) @ phi.T, n_local).T @ phi
    caught = jnp.sum(((rows * metric) @ phi.T) ** 2)
    left_out = 1.0 - caught / jnp.maximum(jnp.sum(rows**2 * metric), jnp.finfo(rows.dtype).tiny)
    g = (x * metric) @ phi.T
    theta = jnp.einsum("pqi,isa,itb->pqstab", w, jnp.conj(g), g)
    f = (phi[:, None, :] * b[None]).reshape(-1, n_s)                    # (a x, s)
    shape = (n_local, b.shape[0], -1)
    gram = f @ f.T
    probe = f @ jax.random.normal(keys[1], (n_s, n_probe), f.dtype)
    h = _kernel_action(theta, c, probe.reshape(shape))                  # (set, 3, a, x, v)
    size = jnp.sqrt(jnp.sum(h**2, axis=(2, 3, 4), keepdims=True))
    h = h / jnp.where(size > 0, size, 1.0)
    h = jnp.moveaxis(h, (2, 3), (0, 1)).reshape(f.shape[0], -1)
    dual = h @ inverse_root(h.T @ gram @ h, rank)                       # basis = f^T dual
    fold = gram @ dual                                                  # f = fold basis^T
    small = jnp.einsum("axr,pkaxq->pkrq", fold.reshape(shape),
                       _kernel_action(theta, c, fold.reshape(shape))) / n_r**2
    small = 0.5 * (small + jnp.swapaxes(small, -1, -2))
    size = jnp.sqrt(jnp.sum(small**2, axis=(2, 3), keepdims=True))
    k = (small / jnp.where(size > 0, size, 1.0)).reshape(-1, *small.shape[2:])
    ev, u = eigh_local(jnp.sum(k @ k, axis=0))
    ev, u = ev[::-1], u[:, ::-1]
    return dict(basis=(f.T @ dual) @ u, kernel=jnp.einsum("ar,pkab,bq->pkrq", u, small, u),
                weight=ev, fold=(fold @ u).reshape(shape), g=g, left_out=left_out)


@dataclass(frozen=True)
class AtomStates:
    """What a rank keeps of its own atoms to evaluate single states later."""

    own: tuple                      # global atom numbers (None: a repeat, not counted)
    g: list                         # (i, spin, a): the states in the local functions
    fold: list                      # (a, x, r): products phi_a b_x in the kernel basis
    c: list                         # (3, spin, spin, x, y)
    shift: np.ndarray               # (i,): e_ref - eps
    n_r: int


def sphere_kernels(orbitals, atoms, *, n_atoms: int, n_r: int, e_ref: float, weights,
                   n_s: int, tol: float = 1.0e-6, reduce=None):
    """``K_kappa`` of every atom for each orbital set, and what single states need.

    ``atoms`` is a list of ``(number, index, position, b, c)`` for the atoms THIS rank
    works on (number None: computed to keep the ranks in step, not counted): the points of :func:`sphere_points` with the powers of
    :func:`nonlocal_powers` (``b`` at those points) built with ``v_loc - e_ref``.
    ``orbitals`` is ``(k_crys (n_k, 3), k_of (i,), eps (i,), u)``; ``u[a]`` ``(i, n_spin,
    n_s)`` are the periodic parts at the points of own atom ``a``, zero padded to ``n_s``
    points and normalized to ``mean |u|^2 = 1``.  ``weights`` ``(set, i)`` are the
    occupations over ``N_k`` of each set; the basis serves all sets.  ``tol`` is the
    relative weight the common basis size may drop.  ``reduce(array, op)`` combines the
    ranks (``op`` 'sum' or 'max'); None on a single process.

    Returns ``(SphereKernels per set, AtomStates, worst orbital weight left out)``.
    """
    reduce = reduce or (lambda a, op: a)
    k_crys, k_of, eps, u = orbitals
    weights = np.asarray(weights, float)
    shift = e_ref - np.asarray(eps)
    w = weights[:, None, :] * shift[None, None, :] ** np.arange(3)[None, :, None]
    w_basis = np.max(weights / weights.sum(axis=1, keepdims=True), axis=0)
    built = []
    for a, (_, index, position, b, c) in enumerate(atoms):
        if np.abs(b[: b.shape[0] // 3].imag).max() > 1.0e-6 * np.abs(b.real).max():
            raise ValueError("band tail: projectors on the grid must be real functions")
        # h_0 beta and h_0^2 beta are real too, up to |G|^2 on the Nyquist planes of a skew cell.
        pad = n_s - len(index)
        pos = np.pad(position, ((0, pad), (0, 0)))
        phase = np.exp(2j * np.pi * (np.asarray(k_crys) @ pos.T))
        built.append(_atom_program(
            jnp.asarray(u[a]) * jnp.asarray(phase)[jnp.asarray(k_of)][:, None, :],
            jnp.asarray(w_basis), jnp.asarray(w), jnp.asarray(np.pad(b.real, ((0, 0), (0, pad)))),
            jnp.asarray(c), float(n_r), n_local=_N_LOCAL, n_probe=_N_PROBE, rank=_RANK))
    # From here on host arrays only: an array operation on some ranks and not on others
    # would be a rank-divergent compilation.
    built = [{k: np.asarray(v) for k, v in x.items()} for x in built]
    need = [int(np.sum(x["weight"] > tol**2 * x["weight"][0])) for x in built]
    r = int(reduce(np.asarray(max(need, default=1), np.int64), "max"))
    r = min(-(-r // 8) * 8, _RANK)
    left_out = float(reduce(np.asarray(max([float(x["left_out"]) for x in built], default=0.0)),
                            "max"))
    n_set = weights.shape[0]
    index = np.zeros((n_atoms, n_s), np.int64)
    position = np.zeros((n_atoms, n_s, 3))
    basis = np.zeros((n_atoms, n_s, r))
    kernel = np.zeros((n_set, 3, n_atoms, r, r))
    for (number, idx, pos, _, _), x in zip(atoms, built):
        if number is None:
            continue
        index[number, : len(idx)], position[number, : len(idx)] = idx, pos
        basis[number] = x["basis"][:, :r]
        kernel[:, :, number] = x["kernel"][:, :, :r, :r]
    index, position, basis, kernel = (reduce(x, "sum") for x in (index, position, basis, kernel))
    states = AtomStates(tuple(x[0] for x in atoms), [x["g"] for x in built],
                        [x["fold"][:, :, :r] for x in built], [np.asarray(x[4]) for x in atoms],
                        shift, n_r)
    return ([SphereKernels(index.astype(np.int32), position, basis, kernel[k])
             for k in range(n_set)], states, left_out)


@jax.jit
def _atom_values(pull, fold, c, g, shift):
    p = jnp.einsum("axr,ekrq,byq->ekaxby", fold, pull, fold)
    out = 0.0
    for kappa in (1, 2, 3):
        for m in range(1, kappa + 1):
            q = comb(kappa, m) * jnp.einsum("stxy,eaxby->estab", c[m - 1], p[:, kappa - 1])
            out = out + shift ** (kappa - m) * jnp.einsum(
                "isa,estab,itb->ei", jnp.conj(g), q, g).real
    return out


def atom_state_values(pull, states: AtomStates):
    """Nonlocal part of :func:`state_values` from this rank's atoms: ``(e, i)``.

    ``pull`` ``(e, 3, n_at, r, r)`` is the kernel part of :func:`closure_pull`.
    """
    pull = np.asarray(pull)
    total = np.zeros((int(pull.shape[0]), len(states.shift)))
    for a, g, fold, c in zip(states.own, states.g, states.fold, states.c):
        # Every rank runs the program the same number of times.
        part = np.asarray(_atom_values(*(jnp.asarray(x) for x in (
            pull[:, :, a or 0], fold, c, g, states.shift))))
        if a is not None:
            total += part
    return total / states.n_r**2


# ---------------------------------------------------------------------------
# One block of fields at one q
# ---------------------------------------------------------------------------

def _field_weights(q_cart):
    """``w_J(Q)`` of the filtered fields: 5 for the first power, 15 for the second."""
    q2 = jnp.sum(q_cart * q_cart, axis=0)
    miq = -1j * q_cart
    one = jnp.ones_like(q2).astype(jnp.complex128)
    first = jnp.stack([q2.astype(jnp.complex128), one, *(2.0 * miq[a] for a in range(3))])
    second = [q2 * q2 + 0j, 2.0 * q2 + 0j, *(4.0 * q2 * miq[a] for a in range(3)), one]
    second += [2.0 * miq[a] for a in range(3)]
    second += [4.0 * miq[a] * miq[b] * (1.0 if a == b else 2.0) for a, b in _PAIRS]
    return first, jnp.stack(second)


def constant_field_rows(theta, sphere, grid, cart):
    """What the tables give for a constant potential: ``c`` ``(3, N_r)``, kappa = 1, 2, 3.

    ``(H - eps)^kappa`` annihilates ``F psi`` when ``F`` is constant, so every function
    ``c_kappa(r) = Re conj(psi) (H - eps)^kappa psi`` must vanish.  It does not quite,
    because the projector spheres are cut and the orbitals end at a plane-wave cutoff.
    At small q the ``G = 0`` part of a field is nearly constant and large (1/q), and the
    leftover would swamp ``M_3``.  :func:`closure_rows` takes ``c_kappa`` out of every
    matrix element with that part (:func:`constant_on_sphere`), which makes the
    statement exact and leaves the elements between short waves alone.
    """
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))
    first = _field_weights(_box_momenta(grid, cart))[0].reshape(N_LEFT, *grid)

    def divergence(t):                                  # int conj(w_I F) t_I = int conj(F) c
        g = full.rbox_to_compact(t.reshape(N_LEFT, *grid) + 0j, norm="forward")
        return jnp.real(full.compact_to_rbox(
            jnp.sum(jnp.conj(first) * g, axis=0), norm="forward")).reshape(n_r)
    c = jnp.stack([theta[0, 1], divergence(theta[:, 1]), divergence(theta[:, 5])])
    if sphere is not None:
        index, _, basis, kernel = sphere
        on_s = jnp.einsum("asr,parq,aq->pas", basis, kernel, jnp.sum(basis, axis=1))
        c = c.at[:, index.reshape(-1)].add(n_r * on_s.reshape(3, -1))
    return c


def constant_on_sphere(c, g_int, grid, mask):
    """``c_kappa(G)`` of :func:`constant_field_rows` on a sphere, ``(3, n_G)``."""
    full = SphereBoxPlan.full(grid)
    c_g = full.rbox_to_compact(c.reshape(3, *grid) + 0j, norm="forward")
    g = [jnp.mod(jnp.where(mask, g_int[:, a], 0), n) for a, n in enumerate(grid)]
    return jnp.where(mask, c_g[:, g[0], g[1], g[2]], 0.0)


def _box_momenta(grid, cart):
    axes = [np.fft.fftfreq(n, 1.0 / n) for n in grid]
    g = np.stack(np.meshgrid(*axes, indexing="ij")).reshape(3, -1)
    return jnp.asarray(cart).T @ jnp.asarray(g)


def closure_rows(f_g, g_int, q_crys, *, theta, sphere, constant, grid, cart, plan: SphereBoxPlan,
                 mask=None):
    """Left and right factors of the four moments for a block of fields.

    ``f_g`` ``(b, n_G)`` are plane-wave coefficients ``F(r) = sum_G f_g e^{i(q+G)r}``;
    ``mask`` marks the live entries of a padded ``g_int`` (``f_g`` is zero elsewhere).
    ``sphere`` is ``None`` or the four arrays of :class:`SphereKernels`, ``constant`` the
    ``(3, n_G)`` coefficients of :func:`constant_on_sphere`.  Returns ``left``
    ``(b, n_G + n_sph)`` and ``right`` ``(4, b, n_G + n_sph)`` with

        M_kappa[mu, nu] = sum_x conj(left[mu, x]) right[kappa, nu, x] .

    Traceable; every rank runs it on its own fields.
    """
    n_r = int(np.prod(grid))
    if mask is not None:
        g_int = jnp.where(mask[:, None], g_int, 0)
    gx, gy, gz = g_int[:, 0], g_int[:, 1], g_int[:, 2]
    q_cart = ((g_int + q_crys[None, :]) @ cart).T
    first, second = _field_weights(q_cart)

    def to_r(x):
        return plan.to_rbox(x, Gx=gx, Gy=gy, Gz=gz, mask=mask,
                            norm="forward").reshape(*x.shape[:-1], n_r)

    def to_g(x):
        return plan.from_rbox(x.reshape(*x.shape[:-1], *grid), Gx=gx, Gy=gy, Gz=gz,
                              mask=mask, norm="forward")
    # The table's column J holds psi, h psi, d psi, ... ; the fields follow that order.
    e1 = to_r(first[:, None, :] * f_g[None])                     # (5, b, N_r)
    s0 = theta[0, 0] * e1[1]
    s1 = jnp.einsum("Jr,Jbr->br", theta[0, :N_LEFT], e1)
    s2 = jnp.einsum("IJr,Jbr->Ibr", theta[:, :N_LEFT], e1)
    e2 = to_r(second[:, None, :] * f_g[None])                    # (15, b, N_r)
    s3 = jnp.einsum("IJr,Jbr->Ibr", theta, e2)
    r0, r1 = to_g(jnp.stack([s0, s1]))
    conj_first = jnp.conj(first)[:, None, :]
    r2 = jnp.sum(conj_first * to_g(s2), axis=0)
    r3 = jnp.sum(conj_first * to_g(s3), axis=0)
    right = jnp.stack([r0, r1, r2, r3])
    # C[G, G'] = c(G - G') where G = 0 or G' = 0, and nowhere else.
    zero = _zero_vector(g_int, mask)
    f0 = f_g @ zero
    head = jnp.einsum("bg,kg->kb", f_g, jnp.conj(constant)) - (constant @ zero)[:, None] * f0
    right = right.at[1:].add(-constant[:, None, :] * f0[None, :, None]
                             - head[:, :, None] * zero[None, None, :])
    if sphere is None:
        return f_g, right
    index, position, basis, kernel = sphere
    phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", position, q_crys))
    on_s = e1[1][:, index] * phase[None]                         # (b, n_at, n_s)
    on_b = jnp.einsum("asr,bas->bar", basis, on_s)
    k_on = jnp.einsum("pars,bas->pbar", kernel, on_b)
    b = f_g.shape[0]
    left = jnp.concatenate([f_g, on_b.reshape(b, -1)], axis=-1)
    zero = jnp.zeros((1, b, on_b[0].size), dtype=f_g.dtype)
    right = jnp.concatenate(
        [right, jnp.concatenate([zero, k_on.reshape(3, b, -1)])], axis=-1)
    return left, right


def _zero_vector(g_int, mask):
    """1 at ``G = 0``, 0 elsewhere."""
    zero = jnp.all(g_int == 0, axis=1)
    return (zero if mask is None else zero & mask).astype(jnp.float64)


def closure_left(f_g, g_int, q_crys, *, sphere, grid, plan: SphereBoxPlan, mask=None):
    """The ``left`` factor of :func:`closure_rows` alone."""
    if sphere is None:
        return f_g
    if mask is not None:
        g_int = jnp.where(mask[:, None], g_int, 0)
    index, position, basis = sphere[:3]
    f_r = plan.to_rbox(f_g, Gx=g_int[:, 0], Gy=g_int[:, 1], Gz=g_int[:, 2], mask=mask,
                       norm="forward").reshape(f_g.shape[0], int(np.prod(grid)))
    phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", position, q_crys))
    on_b = jnp.einsum("asr,bas->bar", basis, f_r[:, index] * phase[None])
    return jnp.concatenate([f_g, on_b.reshape(f_g.shape[0], -1)], axis=-1)


def closure_pull(y, f_g, g_int, q_crys, *, sphere, grid, cart, plan: SphereBoxPlan, mask=None):
    """The transpose of :func:`closure_rows`: tables that evaluate traces for any orbital.

    For matrices ``S[e, kappa]`` and ``y[e, kappa, nu, x] = sum_mu S[mu, nu] left[mu, x]``
    (``S`` Hermitian; ``left`` of :func:`closure_left`)

        sum_kappa Tr[S_kappa M_kappa] = <table, Theta> + <kernel, K>

    summed over the blocks of ``nu``.  Returns ``table`` ``(e, N_LEFT, N_ORB, N_r)``,
    ``constant`` ``(e, 3, n_G)``, with ``Re sum_G constant c(G)`` its share, and ``kernel``
    ``(e, 3, n_at, r, r)`` (or None).  Line by line the transpose of that routine: a
    transform to G becomes the transform to r of ``y``.  :func:`fold_constant` turns
    ``constant`` into parts of the other two.
    """
    n_r, n_g = int(np.prod(grid)), f_g.shape[1]
    if mask is not None:
        g_int = jnp.where(mask[:, None], g_int, 0)
    gx, gy, gz = g_int[:, 0], g_int[:, 1], g_int[:, 2]
    q_cart = ((g_int + q_crys[None, :]) @ cart).T
    first, second = _field_weights(q_cart)

    def to_r(x):
        return plan.to_rbox(x, Gx=gx, Gy=gy, Gz=gz, mask=mask,
                            norm="forward").reshape(*x.shape[:-1], n_r)
    e1 = to_r(first[:, None, :] * f_g[None])
    e2 = to_r(second[:, None, :] * f_g[None])
    zero = _zero_vector(g_int, mask)
    f0 = f_g @ zero
    if sphere is not None:
        index, position, basis = sphere[:3]
        phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", position, q_crys))
        on_b = jnp.einsum("asr,bas->bar", basis, e1[1][:, index] * phase[None])

    def pull(y_e):
        y0, y1, y2, y3 = y_e[..., :n_g]
        t0, t1 = jnp.conj(to_r(jnp.stack([y0, y1])))
        t2 = jnp.conj(to_r(first[:, None, :] * y2[None]))
        t3 = jnp.conj(to_r(first[:, None, :] * y3[None]))
        table = jnp.real(jnp.einsum("Ibr,Jbr->IJr", t3, e2))
        low = jnp.real(jnp.einsum("Ibr,Jbr->IJr", t2, e1))
        low = low.at[0].add(jnp.real(jnp.einsum("br,Jbr->Jr", t1, e1)))
        low = low.at[0, 0].add(jnp.real(jnp.sum(t0 * e1[1], axis=0)))
        table = table.at[:, :N_LEFT].add(low) / n_r
        y_g = jnp.stack([y1, y2, y3])
        y_0 = y_g @ zero
        constant = -(jnp.einsum("kbg,b->kg", jnp.conj(y_g), f0)
                     + jnp.einsum("kb,bg->kg", y_0, jnp.conj(f_g))
                     - jnp.einsum("kb,b->k", jnp.conj(y_0), f0)[:, None] * zero)
        if sphere is None:
            return table, constant
        y_on = y_e[1:, :, n_g:].reshape(3, *on_b.shape)
        return table, constant, jnp.real(jnp.einsum("pbar,bas->pars", jnp.conj(y_on), on_b))
    out = jax.lax.map(pull, y)
    return out[0], out[1], (out[2] if sphere is not None else None)


def constant_to_box(constant, g_int, grid, mask):
    """``x (e, 3, N_r)`` with ``sum_r x c(r) = Re sum_G constant(G) c(G)``."""
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))
    g = [jnp.mod(jnp.where(mask, g_int[:, a], 0), n) for a, n in enumerate(grid)]
    box = jnp.zeros((*constant.shape[:2], *grid), constant.dtype).at[:, :, g[0], g[1], g[2]].add(
        jnp.where(mask, jnp.conj(constant), 0.0))
    return jnp.real(full.compact_to_rbox(box, norm="forward")).reshape(
        *constant.shape[:2], n_r) / n_r


def fold_constant(table, constant, kernel, *, sphere, grid, cart):
    """``(table, kernel)`` with the ``constant`` part (:func:`constant_to_box`) folded in.

    ``c_kappa`` is linear in the orbital tables and the kernels
    (:func:`constant_field_rows`); this is the transpose of that map.
    """
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))
    first = _field_weights(_box_momenta(grid, cart))[0].reshape(N_LEFT, *grid)

    def gradient(x):
        g = full.rbox_to_compact(x.reshape(grid) + 0j, norm="forward")
        return jnp.real(full.compact_to_rbox(first * g[None], norm="forward")).reshape(N_LEFT, n_r)
    table = jnp.stack([
        t.at[0, 1].add(c[0]).at[:, 1].add(gradient(c[1])).at[:, 5].add(gradient(c[2]))
        for t, c in zip(table, constant)])
    if kernel is None:
        return table, None
    index, _, basis = sphere[:3]
    a = n_r * jnp.einsum("asr,epas->epar", basis, constant[:, :, index])
    one = jnp.einsum("epar,aq->eparq", a, jnp.sum(basis, axis=1))
    return table, kernel + 0.5 * (one + jnp.swapaxes(one, -1, -2))
