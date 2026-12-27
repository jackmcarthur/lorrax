"""Closure moments of the density response from the occupied orbitals alone.

For fields ``F_nu`` (functions on the FFT grid with crystal momentum q) the band tail needs,
for kappa = 0..3 and WITHOUT empty states,

    M_kappa[mu, nu] = (1/N_k) sum_{ik} f_ik <F_mu psi_ik| (H - eps_ik)^kappa |F_nu psi_ik>.

The sum over final states is complete, so subtracting the stored bands
(:mod:`gw.band_tail`) leaves the bands that are not stored.  Energies in Ry,
``H = p^2 + V(r) + V_NL``, ``p = -i grad``.  This module holds what does not depend on q: the
orbital tables and the atomic matrices.  :mod:`gw.band_tail_fields` contracts them with the
fields; :mod:`gw.band_tail_orbitals` splits the orbitals over the ranks.

Local part.  Write ``h = p^2 + V - eps``.  A plane wave only shifts the momentum,

    (h) e^{iQr} psi = e^{iQr} (h + 2 Q.p + Q^2) psi,

so powers are polynomials in Q times derivatives of the orbital.  With the orbital
functions ``g_I`` of :data:`ORBITAL_FUNCTIONS` and the filtered fields ``w_J F``

    M_kappa = sum_{IJ} int conj(w_I F_mu) Theta_IJ(r) (w_J F_nu),
    Theta_IJ(r) = (1/N_k) sum_ik f_ik Re conj(g_I) g_J .

The orbitals count as eigenstates.  In a finite plane-wave sphere they leave
``r = (H - eps) psi`` beyond it, which is no transition.  ``(H - eps) F psi`` is
therefore replaced by ``c = [H, F] psi = (H - eps) F psi - F r``:

    M_1 = <F psi|c>,   M_2 = <c|c>,   M_3 = <c|H - eps|c> .

A constant potential then does nothing, and ``M_2`` is a Gram matrix.  In the tables
``-V_NL psi`` takes the place of ``h psi``; the matrices below get products with ``r``.

Nonlocal part.  ``V_NL`` acts inside spheres around the atoms.  There

    (H - eps)^kappa - (h)^kappa = sum_m binom(kappa, m) (-eps)^(kappa-m) N_m,
    N_m = H_0^m - h_0^m   (eps = 0),

and the orbital sum collapses into one matrix per atom on the grid points ``s`` of the
sphere, again independent of q and of low rank:

    K_kappa(s, s') = sum_m binom(kappa, m) [sum_ik f (-eps)^(kappa-m) conj(psi(s)) psi(s')] N_m(s, s').

Nothing is stored or summed for pairs (k, q).

Time-reversal symmetry is assumed (the tables and kernels are real); the caller
refuses magnetic runs.  Spinor orbitals and spin-orbit projectors are supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from common.fft_helpers import SphereBoxPlan

#: The orbital functions, in table order.  ``d`` is the Cartesian gradient, ``h`` the local
#: part of ``H - eps`` and ``p = -V_nl psi`` what ``h psi`` is for an eigenstate.
ORBITAL_FUNCTIONS = (
    "psi", "p", "d_x psi", "d_y psi", "d_z psi", "h p",
    "h d_x psi + d_x p", "h d_y psi + d_y p", "h d_z psi + d_z p",
    "d_x d_x psi", "d_x d_y psi", "d_x d_z psi",
    "d_y d_y psi", "d_y d_z psi", "d_z d_z psi", "(h psi + p) / 2")
_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
N_LEFT = 5
N_ORB = len(ORBITAL_FUNCTIONS)
#: Columns behind the 15 weights of the second power; the first power uses 0 .. 4.
SECOND_POWER = np.array([0, 15, *range(2, 15)])
N_MOMENTS = 4


# ---------------------------------------------------------------------------
# Tables of the occupied orbitals
# ---------------------------------------------------------------------------

def cover_table(index, counts, n_r: int) -> np.ndarray:
    """Which sphere slots ``atom * n_s + s`` lie on each grid point: ``(n_r, m)``.

    ``index`` ``(n_at, n_s)`` are the spheres' grid points, the first ``counts[a]`` of them
    real.  Free places hold ``n_at * n_s``.  :func:`spread` sums over them by gathers:
    a scatter-add of overlapping spheres is slow on GPUs and its order is not fixed.
    """
    index = np.asarray(index)
    n_at, n_s = index.shape
    live = np.arange(n_s)[None] < np.asarray(counts)[:, None]
    slot = np.flatnonzero(live.ravel())
    point = index.ravel()[slot]
    order = np.argsort(point, kind="stable")
    slot, point = slot[order], point[order]
    place = np.arange(len(point)) - np.searchsorted(point, point, side="left")
    out = np.full((int(n_r), int(place.max(initial=0)) + 1), n_at * n_s, np.int32)
    out[point, place] = slot
    return out


def spread(values, cover):
    """Sphere values ``(..., n_at, n_s)`` summed onto the grid, ``(..., n_r)``."""
    flat = values.reshape(*values.shape[:-2], -1)
    flat = jnp.concatenate([flat, jnp.zeros((*flat.shape[:-1], 1), flat.dtype)], axis=-1)
    return sum(jnp.take(flat, cover[:, j], axis=-1) for j in range(cover.shape[1]))


class Projectors(NamedTuple):
    """The nonlocal potential of all atoms on their spheres of FFT grid points.

    ``index`` (n_at, n_s) points into the flattened grid and ``position`` (n_at, n_s, 3)
    is the crystal position of the point (not wrapped).  ``beta`` (n_at, n_beta, n_s) are
    real, ``coupling`` (n_at, ns, ns, n_beta, n_beta) in Ry.  Zero padded.  ``cover`` is
    the :func:`cover_table`.
    """

    index: jax.Array
    position: jax.Array
    beta: jax.Array
    coupling: jax.Array
    cover: jax.Array


class Hamiltonian(NamedTuple):
    """What :func:`orbital_functions` applies: ``p^2 + v_loc + projectors``, on the FFT grid."""

    g_cart: jax.Array                   # (3, n_r), Cartesian G of the box, FFT order
    cart: jax.Array                     # K_cart = K_crys @ cart
    v_loc: jax.Array                    # (nx, ny, nz), Ry
    projectors: Projectors | None


def box_momenta(grid, cart) -> np.ndarray:
    """Cartesian G of every cell of the FFT box, ``(3, n_r)``."""
    axes = [np.fft.fftfreq(n, 1.0 / n) for n in grid]
    return np.asarray(cart, float).T @ np.stack(np.meshgrid(*axes, indexing="ij")).reshape(3, -1)


def nonlocal_action(psi, k_crys, projectors: Projectors):
    """``V_NL`` on the periodic parts ``psi`` ``(nb, ns, n_r)`` of orbitals on the FFT grid."""
    at, position, beta, coupling, cover = projectors
    phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", position, k_crys))
    on = psi[..., at] * phase / psi.shape[-1]
    on = jnp.einsum("astxy,ayr,ntar->nsax", coupling, beta, on)
    return spread(jnp.einsum("nsax,axr->nsar", on, beta) * jnp.conj(phase), cover)


def orbital_functions(coeff, index, k_crys, eps, ham: Hamiltonian, extra=None):
    """:data:`ORBITAL_FUNCTIONS` of a block of orbitals: ``(N_ORB, nb, ns, n_r)``.

    ``coeff`` ``(nb, ns, n_G)`` are plane-wave coefficients, ``index`` ``(n_G,)`` their flat
    cells in the box (pads outside it).  ``extra`` ``(nb, ns, n_r)`` is ``(H - eps) psi`` of states
    that are not eigenstates with energy ``eps``: ``p`` then stands for ``extra - V_nl psi``.
    """
    grid = ham.v_loc.shape
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def to_r(x):
        return full.compact_to_rbox(x, norm="forward")

    def to_g(x):
        return full.rbox_to_compact(x, norm="forward")
    c_box = full.scatter_to_compact(coeff, index, compact_index=True)
    k_cart = (ham.g_cart + (k_crys @ ham.cart)[:, None]).reshape(3, *grid)
    t = jnp.sum(k_cart * k_cart, axis=0) - eps[:, None, None, None, None]
    ik = 1j * k_cart
    psi = to_r(c_box)
    p = jnp.zeros_like(psi)
    if ham.projectors is not None:
        p = -nonlocal_action(psi.reshape(*psi.shape[:2], n_r), k_crys, ham.projectors
                             ).reshape(psi.shape)
    if extra is not None:
        p = p + extra.reshape(psi.shape)
    p_g = to_g(p)
    grads = [to_r(ik[a] * c_box) for a in range(3)]
    out = [psi, p, *grads, to_r(t * p_g) + ham.v_loc * p]
    out += [to_r(ik[a] * p_g + t * ik[a] * c_box) + ham.v_loc * grads[a] for a in range(3)]
    out += [to_r(ik[a] * ik[b] * c_box) for a, b in _PAIRS]
    out.append(0.5 * (to_r(t * c_box) + ham.v_loc * psi + p))
    return jnp.stack([x.reshape(*c_box.shape[:2], n_r) for x in out])


def remainder(functions):
    """``r = (H - eps) psi``: what an orbital in a finite plane-wave sphere leaves over."""
    return 2.0 * (functions[15] - functions[1])


def _real_dot(a, b, weights):
    """``sum_{orbital, spin} w Re conj(a) b``: ``a`` (nb, ns, n_r), ``b`` (..., nb, ns, n_r)."""
    return jnp.sum(weights[:, None, None] * (a.real * b.real + a.imag * b.imag), axis=(-3, -2))


def add_tables(theta, spill, functions, weights):
    """``Theta[set, I, J, r] += sum f Re conj(g_I) g_J`` and ``spill[set] += sum f |r|^2``.

    ``weights`` ``(set, nb)`` are the occupations over ``N_k``.  Written out term by term: as
    one contraction it would become a tiny matrix product per grid point.
    """
    left = remainder(functions)
    size = jnp.sum(jnp.mean(left.real**2 + left.imag**2, axis=-1), axis=-1)
    for s in range(theta.shape[0]):
        for i in range(N_LEFT):
            theta = theta.at[s, i].add(_real_dot(functions[i], functions, weights[s]))
    return theta, spill + weights @ size


def table_values(pull, functions):
    """``sum_IJr pull[e, I, J, r] Re conj(g_I) g_J`` orbital by orbital: ``(e, nb)``.

    The transpose of :func:`add_tables` for one orbital with ``f = 1``.
    """
    out = []
    for t in pull:
        rows = [sum(t[i, j] * functions[j] for j in range(N_ORB)) for i in range(N_LEFT)]
        out.append(sum(jnp.sum(functions[i].real * r.real + functions[i].imag * r.imag, axis=(1, 2))
                       for i, r in enumerate(rows)))
    return jnp.stack(out)


# ---------------------------------------------------------------------------
# Nonlocal part: one matrix per atom and power
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SphereBasis:
    """A small real basis on every atom's projector sphere, the same for all orbital sets.

    ``index`` (n_at, n_s) points into the flattened FFT grid, ``position`` (n_at, n_s, 3)
    is the crystal position of the point itself (not wrapped into the cell).  ``basis``
    ``(n_at, n_s, r)`` has orthonormal columns.  Short spheres and small ranks are zero
    padded.
    """

    index: np.ndarray
    position: np.ndarray
    basis: np.ndarray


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
            "per atom; fix: use a larger cell, or set w_band_tail = false.")
    return flat.astype(np.int32), m / grid


@partial(jax.jit, static_argnames=("grid",))
def _power_step(z, cells, t, v_loc, index, *, grid):
    """``(beta, h_0 beta, h_0^2 beta)`` of a few projectors at the points ``index``, and the
    plane waves ``cells`` of ``h_0 beta``."""
    full = SphereBoxPlan.full(grid)
    b = [full.compact_to_rbox(full.scatter_to_compact(z, cells, compact_index=True),
                              norm="forward")]
    for _ in range(2):
        g = full.rbox_to_compact(b[-1], norm="forward")
        b.append(full.compact_to_rbox(t * g, norm="forward") + v_loc * b[-1])
    first = full.gather_from_compact(full.rbox_to_compact(b[1], norm="forward"), cells,
                                     compact_index=True)
    return jnp.stack([x.reshape(z.shape[0], -1)[:, index] for x in b]), first


def nonlocal_powers(z, cells, coupling, v_loc, *, cart, index):
    """``N_m = H_0^m - h_0^m`` of one atom as ``sum_xy b_x C_m b_y^dagger``.

    ``z`` ``(n_beta, n_G)`` are the projectors at K = 0 in plane waves, ``cells`` ``(n_G,)`` their
    flat cells in the FFT box; ``coupling`` (ns, ns, n_beta, n_beta) in Ry; ``index`` the atom's
    sphere points.  Returns ``b`` (3 n_beta, n_s) = ``(beta, h_0 beta, h_0^2 beta)`` at those
    points and ``C`` (3, ns, ns, 3 n_beta, 3 n_beta).  A few projectors at a time: each needs
    seven functions on the grid.
    """
    from runtime.tiles import tile_units
    grid = tuple(int(n) for n in v_loc.shape)
    t = jnp.sum(jnp.asarray(box_momenta(grid, cart)) ** 2, axis=0).reshape(grid)
    e, z, index = np.asarray(coupling), jnp.asarray(z), jnp.asarray(index)
    ns, nb, cells = e.shape[0], e.shape[2], jnp.asarray(cells, jnp.int32)
    width = tile_units(16.0 * 7 * int(np.prod(grid)), nb)
    b, gam = np.zeros((3, nb, len(index)), np.complex128), np.zeros((2, nb, nb), np.complex128)
    gam[0] = np.asarray(jnp.conj(z) @ z.T)
    for lo in (min(k, nb - width) for k in range(0, nb, width)):    # equal tiles
        on, first = _power_step(z[lo:lo + width], cells, t, v_loc, index, grid=grid)
        b[:, lo:lo + width] = np.asarray(on)
        gam[1][:, lo:lo + width] = np.asarray(jnp.conj(z) @ first.T)
    # <beta | h_0^p | beta>, spin diagonal; products run over (projector, spin).
    flat = e.transpose(2, 0, 3, 1).reshape(nb * ns, nb * ns)
    g0, g1 = (np.kron(x, np.eye(ns)) for x in gam)
    t1 = flat @ g0 @ flat
    t2 = t1 @ g0 @ flat + flat @ g1 @ flat
    zero = np.zeros_like(flat)
    c = np.stack([np.block([[flat, zero, zero], [zero] * 3, [zero] * 3]),
                  np.block([[t1, flat, zero], [flat, zero, zero], [zero] * 3]),
                  np.block([[t2, t1, flat], [t1, flat, zero], [flat, zero, zero]])])
    c = c.reshape(3, 3 * nb, ns, 3 * nb, ns).transpose(0, 2, 4, 1, 3)
    return b.reshape(3 * nb, -1), c


# Sizes of the per-atom program: local orbital functions per sphere, random vectors per
# kernel, basis functions kept before the common cut.  The first that reaches the
# tolerance for every atom is used.  All ranks take the same one: they must compile the
# same programs.
_SIZES = ((40, 64, 192), (80, 128, 384), (160, 256, 768))


#: ``K_kappa = sum_m D_(kappa, m) N_m``: the pairs (kappa, m) in the order of ``D``.
_POWERS = ((1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3))


def _pair_coefficients(s):
    """``D_(kappa, m)`` in ``(psi* psi, r* psi + psi* r, r* r)`` of one orbital: ``(6, 3, i)``.

    ``s = e_ref - eps``.  The nonlocal parts of ``<c|c>`` and ``<c|H - eps|c>`` with
    ``c = (H - eps) F psi - F r = [H, F] psi``, expanded in ``N_m``.
    """
    one, zero = jnp.ones_like(s), jnp.zeros_like(s)
    return jnp.stack([jnp.stack(x) for x in (
        (one, zero, zero),
        (2.0 * s, -one, zero), (one, zero, zero),
        (3.0 * s * s, -2.0 * s, one), (3.0 * s, -one, zero), (one, zero, zero))])


def _kernel_action(density, c, y):
    """``core_kappa y`` for every orbital set and kappa = 1, 2, 3; ``y`` ``(a, x, v)``.

    ``density`` ``(set, pair of _POWERS, s, t, a, b)``, ``c`` ``(3, s, t, x, y)``.
    Returns ``(set, 3, a, x, v)``, real.
    """
    cy = jnp.einsum("mstxy,byv->mstbxv", c, y)
    out = [0.0, 0.0, 0.0]
    for n, (kappa, m) in enumerate(_POWERS):
        out[kappa - 1] = out[kappa - 1] + jnp.einsum(
            "pstab,stbxv->paxv", density[:, n], cy[m - 1]).real
    return jnp.stack(out, axis=1)


def _inverse_root(gram, keep: int):
    from distrib_la import eigh_local
    ev, u = eigh_local(gram)
    ev, u = ev[::-1][:keep], u[:, ::-1][:, :keep]
    ok = ev > 1.0e-13 * jnp.maximum(ev[0], jnp.finfo(ev.dtype).tiny)
    return u * jnp.where(ok, 1.0 / jnp.sqrt(jnp.where(ok, ev, 1.0)), 0.0)


def _local_functions(u, phase, k_of, w_basis, b, unit, key, *, n_local: int, block: int):
    """A few functions ``phi`` that hold the orbitals and their remainders on one sphere.

    Returns ``phi (n_local, s)``, the coefficients ``g (2, i, spin, a)`` with ``psi = sum_a g_a
    phi_a``, and the share of the weight left out.  Found with random vectors, the orbitals
    ``block`` at a time.
    """
    n_i, n_spin, n_s = u.shape[1:]
    # Every term carries a projector, so the orbitals matter where the projectors are:
    # phi is orthonormal in the metric of their envelope.
    norm = jnp.linalg.norm(b, axis=1, keepdims=True)
    metric = jnp.sum((b / jnp.where(norm > 0, norm, 1.0)) ** 2, axis=0)
    size = jnp.array([1.0, 1.0 / unit])
    starts = jnp.arange(0, n_i, block)

    def orbitals(lo):                                               # periodic parts times phase
        def cut(a, axis):
            return jax.lax.dynamic_slice_in_dim(a, lo, block, axis)
        x = cut(u, 1) * phase[cut(k_of, 0)][None, :, None, :]
        return x, cut(w_basis, 0)

    def rows(lo):                                                   # real, with their weights
        x, w = orbitals(lo)
        x = x * jnp.sqrt(w)[None, :, None, None] * size[:, None, None, None]
        return jnp.stack([x.real, x.imag]).reshape(-1, n_s)

    def total(f, zero):
        def add(carry, lo):
            return jax.tree.map(jnp.add, carry, f(lo)), None
        return jax.lax.scan(add, zero, starts)[0]
    empty = jnp.zeros((n_local, n_s))
    phi = total(lambda lo: jax.random.normal(
        jax.random.fold_in(key, lo), (n_local, 4 * block * n_spin), jnp.float64) @ rows(lo), empty)
    for _ in range(3):
        phi = _inverse_root((phi * metric) @ phi.T, n_local).T @ phi

        def back(lo, phi=phi):
            r = rows(lo)
            return (r @ (phi * metric).T).T @ r
        phi = total(back, empty)
    phi = _inverse_root((phi * metric) @ phi.T, n_local).T @ phi

    def weight(lo):
        r = rows(lo)
        return jnp.sum((r @ (phi * metric).T) ** 2), jnp.sum(r**2 @ metric)
    caught, whole = total(weight, (jnp.zeros(()), jnp.zeros(())))
    g = jax.lax.map(lambda lo: orbitals(lo)[0] @ (phi * metric).T, starts)
    g = jnp.moveaxis(g, 0, 1).reshape(2, n_i, n_spin, n_local)
    return phi, g, 1.0 - caught / jnp.maximum(whole, jnp.finfo(whole.dtype).tiny)


@partial(jax.jit, static_argnames=("n_local", "n_probe", "rank", "block"))
def _atom_program(u, phase, k_of, w_basis, w, shift, b, c, n_r, unit, *, n_local, n_probe, rank,
                  block):
    """``K_kappa`` of one atom for several orbital sets, in one common basis.

    ``u`` ``(2, i, spin, s)`` are the periodic parts of the orbitals ``psi`` and of their
    remainders ``(H - eps) psi`` (Ry) on the sphere, ``phase`` ``(k, s)`` their Bloch phases,
    ``k_of`` ``(i,)`` their k, ``w`` ``(set, i)`` their weights, ``shift``
    ``(i,)`` is ``e_ref - eps`` and ``w_basis`` ``(i,)`` selects the basis.  Both are
    first expanded in a few local functions (:func:`_local_functions`).  The remainder
    counts in units of ``unit``, the energy that divides it in the moments;
    every kernel then lives in the span of the products ``phi_a(s) b_x(s)``.  Both
    spaces are found with random vectors, so all shapes are fixed.
    """
    from distrib_la import eigh_local
    n_s = u.shape[-1]
    keys = jax.random.split(jax.random.key(7), 2)
    phi, g, left_out = _local_functions(u, phase, k_of, w_basis, b, unit, keys[0],
                                        n_local=n_local, block=block)
    d = _pair_coefficients(shift)
    mixed = d[:, 0, :, None, None] * g[0] + d[:, 1, :, None, None] * g[1]
    rest = d[:, 1, :, None, None] * g[0] + d[:, 2, :, None, None] * g[1]
    density = (jnp.einsum("pi,isa,nitb->pnstab", w, jnp.conj(g[0]), mixed)
               + jnp.einsum("pi,isa,nitb->pnstab", w, jnp.conj(g[1]), rest))
    f = (phi[:, None, :] * b[None]).reshape(-1, n_s)                    # (a x, s)
    shape = (n_local, b.shape[0], -1)
    gram = f @ f.T
    probe = f @ jax.random.normal(keys[1], (n_s, n_probe), f.dtype)
    h = _kernel_action(density, c, probe.reshape(shape))                # (set, 3, a, x, v)
    size = jnp.sqrt(jnp.sum(h**2, axis=(2, 3, 4), keepdims=True))
    h = h / jnp.where(size > 0, size, 1.0)
    h = jnp.moveaxis(h, (2, 3), (0, 1)).reshape(f.shape[0], -1)
    dual = h @ _inverse_root(h.T @ gram @ h, rank)                      # basis = f^T dual
    fold = gram @ dual                                                  # f = fold basis^T
    small = jnp.einsum("axr,pkaxq->pkrq", fold.reshape(shape),
                       _kernel_action(density, c, fold.reshape(shape))) / n_r**2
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
    g: list                         # (2, i, spin, a): psi and (H - eps) psi in the local functions
    fold: list                      # (a, x, r): products phi_a b_x in the kernel basis
    c: list                         # (3, spin, spin, x, y)
    shift: np.ndarray               # (i,): e_ref - eps
    n_r: int


def sphere_kernels(orbitals, atoms, *, n_atoms: int, n_r: int, e_ref: float, weights,
                   n_s: int, unit: float = 1.0, tol: float = 1.0e-6, reduce=None, gather=None):
    """``K_kappa`` of every atom for each orbital set, and what single states need.

    ``atoms`` is a list of ``(number, index, position, b, c)`` for the atoms THIS rank
    works on (number None: computed to keep the ranks in step, not counted): the points
    of :func:`sphere_points` with the powers of :func:`nonlocal_powers` (``b`` at those
    points) built with ``v_loc - e_ref``.  ``orbitals`` is ``(k_crys (n_k, 3), k_of (i,),
    eps (i,), u)``; ``u[a]`` ``(2, i, n_spin, n_s)`` are ``psi`` and ``(H - eps) psi``
    (periodic parts) at the points of own atom ``a``, zero padded to ``n_s`` points and
    normalized to ``mean |psi|^2 = 1``.  ``weights`` ``(set, i)`` are the occupations over
    ``N_k`` of each set; the basis serves all sets.  ``unit`` (Ry) is the edge, in which the
    remainders count.  ``tol`` is the relative weight a basis may drop.
    ``reduce(number, op)`` combines the ranks ('max', 'or'), ``gather(values, numbers)``
    collects one block per atom; None on a single process.

    Returns ``(SphereBasis, kernels (set, 3, n_at, r, r), AtomStates, worst orbital weight
    left out)``.
    """
    reduce = reduce or (lambda a, op: a)
    if gather is None:
        def gather(values, numbers):
            return np.stack([values[numbers.index(a)] for a in range(n_atoms)])
    from runtime.tiles import tile_units
    k_crys, k_of, eps, u = orbitals
    weights = np.asarray(weights, float)
    shift, n_i = e_ref - np.asarray(eps), len(eps)
    block = tile_units(16.0 * 8 * int(u[0].shape[2]) * n_s, n_i, balanced=True)
    n_i += -n_i % block                                             # equal blocks of orbitals
    w_basis = np.max(weights / weights.sum(axis=1, keepdims=True), axis=0)
    # Decided together: an exception on one rank alone would leave the others waiting.
    if reduce(bool(any(np.abs(b[: b.shape[0] // 3].imag).max() > 1.0e-6 * np.abs(b.real).max()
                       for _, _, _, b, _ in atoms)), "or"):
        raise ValueError(
            "GATE band_tail_projectors: got: projectors that are not real on the FFT grid; want: "
            "real ones; why: the atomic matrices assume it; fix: set w_band_tail = false and "
            "report the pseudopotential.")

    def program(a, sizes):
        """One atom at a time on the device."""
        _, index, position, b, c = atoms[a]
        pad = n_s - len(index)
        phase = np.exp(2j * np.pi * (np.asarray(k_crys) @ np.pad(position, ((0, pad), (0, 0))).T))
        n_local, n_probe, rank = sizes

        def even(x, axis=-1):
            tail = [(0, 0)] * x.ndim
            tail[axis] = (0, n_i - x.shape[axis])
            return jnp.asarray(np.pad(x, tail))
        # h_0 beta and h_0^2 beta are real too, up to |G|^2 on the Nyquist planes of a skew cell.
        out = _atom_program(
            even(u[a], 1), jnp.asarray(phase), even(np.asarray(k_of)), even(w_basis), even(weights),
            even(shift), jnp.asarray(np.pad(b.real, ((0, 0), (0, pad)))), jnp.asarray(c),
            float(n_r), float(unit), n_local=n_local, n_probe=n_probe, rank=rank, block=block)
        out = {key: np.asarray(x) for key, x in out.items()}
        return dict(out, g=out["g"][:, :len(shift)])
    for sizes in _SIZES:
        built = [program(a, sizes) for a in range(len(atoms))]
        real = [x for x, atom in zip(built, atoms) if atom[0] is not None]
        need = [int(np.sum(x["weight"] > tol**2 * x["weight"][0])) for x in real]
        need = int(reduce(max(need, default=1), "max"))
        left_out = float(reduce(max([float(x["left_out"]) for x in real], default=0.0), "max"))
        if left_out <= tol and need < sizes[2]:
            break
    r = min(-(-need // 8) * 8, sizes[2])
    numbers = [x[0] for x in atoms]
    pads = [n_s - len(x[1]) for x in atoms]
    basis = SphereBasis(
        gather([np.pad(np.asarray(x[1], np.int64), (0, p)) for x, p in zip(atoms, pads)],
               numbers).astype(np.int32),
        gather([np.pad(x[2], ((0, p), (0, 0))) for x, p in zip(atoms, pads)], numbers),
        gather([x["basis"][:, :r] for x in built], numbers))
    kernels = np.moveaxis(gather([x["kernel"][:, :, :r, :r] for x in built], numbers), 0, 2)
    states = AtomStates(tuple(numbers), [x["g"] for x in built],
                        [x["fold"][:, :, :r] for x in built], [np.asarray(x[4]) for x in atoms],
                        shift, n_r)
    return basis, kernels, states, left_out


@jax.jit
def _atom_values(pull, fold, c, g, shift):
    pull = 0.5 * (pull + jnp.swapaxes(pull, -1, -2))
    half = jnp.einsum("axr,ekrq->ekaxq", fold, pull)
    d = _pair_coefficients(shift)
    out = 0.0
    for n, (kappa, m) in enumerate(_POWERS):
        # Through the kernel basis r, q: products of local functions and projectors never pair.
        core = jnp.einsum("eaxq,stbxq->estab", half[:, kappa - 1],
                          jnp.einsum("stxy,byq->stbxq", c[m - 1], fold))
        k_g = jnp.einsum("estab,zitb->ezisa", core, g)
        pp, pr, rr = (jnp.einsum("isa,eisa->ei", jnp.conj(g[u]), k_g[:, v]).real
                      for u, v in ((0, 0), (0, 1), (1, 1)))
        out = out + d[n, 0] * pp + 2.0 * d[n, 1] * pr + d[n, 2] * rr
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
