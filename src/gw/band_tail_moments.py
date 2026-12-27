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
from functools import lru_cache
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
    full = SphereBoxPlan.full(grid)

    @jax.jit
    def add(theta, c_box, k_cart, f, eps, v_loc):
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
        # (N_ORB, nb*ns, N_r); the spin sum is part of the orbital sum.
        g = jnp.stack([x.reshape(-1, int(np.prod(grid))) for x in funcs])
        w = jnp.repeat(f, c_box.shape[1])
        left = g[:N_LEFT] * w[None, :, None]
        return theta + jnp.real(jnp.einsum("Iir,Jir->IJr", jnp.conj(left), g))

    return add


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


@jax.jit
def _row_gram(rows, metric):
    return (rows * metric) @ rows.T


@jax.jit
def _local_orbitals(coeff, rows, x, metric):
    """``phi = coeff rows`` and the expansion ``g`` of the orbitals ``x`` in it."""
    phi = coeff @ rows
    return phi, (x * metric) @ phi.T


@jax.jit
def _product_gram(phi, b):
    f = (phi[:, None, :] * b[None]).reshape(-1, b.shape[-1])
    return f @ f.T


@jax.jit
def _product_basis(u, phi, b):
    f = (phi[:, None, :] * b[None]).reshape(-1, b.shape[-1])
    return f.T @ u


def _up(n: int, step: int) -> int:
    return -(-int(n) // step) * step


def _kept_factor(gram, tol: float, step: int):
    """``u ev^-1/2`` of the directions above ``tol``, zero padded to a multiple of ``step``."""
    from distrib_la import eigh_local
    ev, u = (np.asarray(x) for x in eigh_local(gram))
    keep = np.flatnonzero(ev > max(tol, 1.0e-7) ** 2 * ev[-1])
    out = np.zeros((len(ev), min(_up(len(keep), step), len(ev))))
    out[:, : len(keep)] = u[:, keep] / np.sqrt(ev[keep])
    return out


def _atom_kernel(x, w, b, c, *, n_r: int, tol: float):
    """``(basis (n_s, r), kernel (3, r, r))``, real, of one atom.

    ``x`` ``(i, spin, s)`` are the orbitals on the sphere, ``w`` ``(3, i)`` their weights
    ``f (-eps)^p / N_k``.  The orbitals are first expanded in a few local functions,
    ``psi = sum_a g_a phi_a``; every kernel then lives in the span of the products
    ``phi_a(s) b_x(s)``.  No matrix over pairs of grid points is formed.
    """
    beta = b[: b.shape[0] // 3]
    if np.abs(beta.imag).max() > 1.0e-6 * np.abs(beta.real).max():
        raise ValueError("band tail: projectors on the grid must be real functions")
    # h_0 beta and h_0^2 beta are real too, up to |G|^2 on the Nyquist planes of a skew cell.
    b = b.real
    n_i, ns, m = x.shape
    # Every term carries a projector, so the orbitals matter where the projectors are:
    # phi is orthonormal in the metric of their envelope.  The kernels are quadratic in
    # the orbitals: an amplitude dropped at sqrt(tol) costs tol.
    metric = jnp.asarray(np.sum((b / np.linalg.norm(b, axis=1, keepdims=True)) ** 2, axis=0))
    rows = (x * np.sqrt(w[0])[:, None, None]).reshape(n_i * ns, m)
    rows = jnp.asarray(np.concatenate([rows.real, rows.imag]))
    coeff = _kept_factor(_row_gram(rows, metric), tol**0.5, 16).T
    b_dev = jnp.asarray(b)
    phi, g = _local_orbitals(jnp.asarray(coeff), rows, jnp.asarray(x), metric)
    g = np.asarray(g)
    gram = _product_gram(phi, b_dev)
    whiten = _kept_factor(gram, 0.01 * tol, 32)                        # f^T whiten: orthonormal
    coeff = np.asarray(gram) @ whiten                                  # f = coeff (f^T whiten)^T
    n_f = coeff.shape[0]
    small = np.zeros((3, coeff.shape[1], coeff.shape[1]))
    for kappa in (1, 2, 3):
        core = np.zeros((n_f, n_f))
        for p in range(1, kappa + 1):
            theta = np.einsum("i,isa,itb->stab", w[kappa - p], g.conj(), g, optimize=True)
            core += comb(kappa, p) * np.einsum(
                "stab,stxy->axby", theta, c[p - 1], optimize=True).real.reshape(n_f, n_f)
        small[kappa - 1] = coeff.T @ (0.5 * (core + core.T)) @ coeff / n_r**2
    scaled = [k / s for k, s in zip(small, np.linalg.norm(small.reshape(3, -1), axis=1)) if s > 0]
    if not scaled:
        return np.zeros((m, 1)), np.zeros((3, 1, 1))
    ev, u = np.linalg.eigh(sum(k @ k for k in scaled))
    u = u[:, ev > tol**2 * ev[-1]]
    lift = np.zeros((n_f, _up(u.shape[1], 32)))
    lift[:, : u.shape[1]] = whiten @ u
    basis = np.asarray(_product_basis(jnp.asarray(lift), phi, b_dev))[:, : u.shape[1]]
    return basis, np.stack([u.T @ k @ u for k in small])


def sphere_kernels(orbitals, atoms, *, n_k: int, n_r: int, e_ref: float,
                   tol: float = 1.0e-6) -> SphereKernels:
    """Assemble ``K_kappa`` of every atom, in a small basis, from the occupied orbitals.

    ``atoms`` is a list of ``(index, position, b, c)``: the points of
    :func:`sphere_points` with the powers of :func:`nonlocal_powers` (``b`` at those
    points) built with ``v_loc - e_ref``.  ``orbitals`` is a sequence of
    ``(k_crys, u, f, eps)`` per k point of the full grid; ``u[a]`` is
    ``(n_occ, n_spin, n_s)``, the periodic parts at the points of atom ``a``, normalized
    to ``mean |u|^2 = 1``.  ``tol`` is the relative weight dropped by the basis.

    Every rank builds every atom: the array shapes depend on the data, and ranks that
    compile different programs deadlock.  Spheres are padded to one size.
    """
    w = np.concatenate([np.asarray(f)[None] * (e_ref - np.asarray(eps))[None]
                        ** np.arange(3)[:, None] for _, _, f, eps in orbitals], axis=1) / n_k
    n_s = max(len(a[0]) for a in atoms)
    built = []
    for a, (idx, pos, b, c) in enumerate(atoms):
        x = np.concatenate([u[a] * np.exp(2j * np.pi * (pos @ np.asarray(k)))
                            for k, u, _, _ in orbitals])
        pad = n_s - len(idx)
        built.append(_atom_kernel(np.pad(x, ((0, 0), (0, 0), (0, pad))), w,
                                  np.pad(b, ((0, 0), (0, pad))), c, n_r=n_r, tol=tol))
    r = max(u.shape[1] for u, _ in built)
    index = np.zeros((len(atoms), n_s), np.int32)
    position = np.zeros((len(atoms), n_s, 3))
    basis = np.zeros((len(atoms), n_s, r))
    kernel = np.zeros((3, len(atoms), r, r))
    for a, (points, (u, k3)) in enumerate(zip(atoms, built)):
        m, q = len(points[0]), u.shape[1]
        index[a, :m], position[a, :m], basis[a, :, :q] = points[0], points[1], u
        kernel[:, a, :q, :q] = k3
    return SphereKernels(index, position, basis, kernel)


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


def closure_rows(f_g, g_int, q_crys, *, theta, sphere, grid, cart, plan: SphereBoxPlan,
                 mask=None):
    """Left and right factors of the four moments for a block of fields.

    ``f_g`` ``(b, n_G)`` are plane-wave coefficients ``F(r) = sum_G f_g e^{i(q+G)r}``;
    ``mask`` marks the live entries of a padded ``g_int`` (``f_g`` is zero elsewhere).
    ``sphere`` is ``None`` or the four arrays of :class:`SphereKernels`.  Returns ``left``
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
