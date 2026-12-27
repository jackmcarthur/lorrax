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
from functools import lru_cache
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
    return sum(jnp.take(flat, cover[:, j], axis=-1, mode="fill", fill_value=0)
               for j in range(cover.shape[1]))


def max_atom_projector_overlap(projectors: Projectors) -> float:
    """Max normalized inter-atomic projector overlap ``max_{a != b} ||<beta_a|beta_b>||_2``.

    Computed directly over shared grid points recorded in ``projectors.cover`` in
    O(N_at) nearest-neighbor work, alerting when short covalent bonds have non-negligible
    cross-atom ``V_a V_b`` overlap omitted from the per-atom nonlocal kernels.
    """
    beta = np.asarray(projectors.beta, dtype=np.float64)
    cover = np.asarray(projectors.cover, dtype=np.int64)
    n_at, n_beta, n_s = beta.shape
    if n_at < 2 or n_beta == 0 or cover.ndim != 2 or cover.shape[1] < 2:
        return 0.0
    sentinel = n_at * n_s
    multi = cover[:, 1] < sentinel
    if not bool(multi.any()):
        return 0.0
    norms = np.linalg.norm(beta, axis=2, keepdims=True)
    unit = np.where(norms > 1.0e-14, beta / np.where(norms > 1.0e-14, norms, 1.0), 0.0)
    rows = cover[multi]
    pair_mats: dict[tuple[int, int], np.ndarray] = {}
    ncols = rows.shape[1]
    for i in range(ncols - 1):
        s1 = rows[:, i]
        for j in range(i + 1, ncols):
            s2 = rows[:, j]
            valid = s2 < sentinel
            if not bool(valid.any()):
                continue
            a1, p1 = s1[valid] // n_s, s1[valid] % n_s
            a2, p2 = s2[valid] // n_s, s2[valid] % n_s
            swap = a1 > a2
            lo_a = np.where(swap, a2, a1)
            hi_a = np.where(swap, a1, a2)
            lo_p = np.where(swap, p2, p1)
            hi_p = np.where(swap, p1, p2)
            # Only distinct atoms (sphere_points guarantees unique points per atom).
            diff = lo_a != hi_a
            if not bool(diff.any()):
                continue
            lo_a, hi_a, lo_p, hi_p = lo_a[diff], hi_a[diff], lo_p[diff], hi_p[diff]
            pair_keys = lo_a * n_at + hi_a
            for pk in np.unique(pair_keys):
                sel = pair_keys == pk
                a_i, b_i = int(pk // n_at), int(pk % n_at)
                # unit[a_i, :, lo_p[sel]] @ unit[b_i, :, hi_p[sel]].T -> (n_beta, n_beta)
                contrib = unit[a_i][:, lo_p[sel]] @ unit[b_i][:, hi_p[sel]].T
                key = (a_i, b_i)
                if key in pair_mats:
                    pair_mats[key] += contrib
                else:
                    pair_mats[key] = contrib
    if not pair_mats:
        return 0.0
    return max(float(np.linalg.norm(mat, ord=2)) for mat in pair_mats.values())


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


def orbital_functions(coeff, index, k_crys, eps, ham: Hamiltonian, *,
                      plan: SphereBoxPlan | None = None):
    """:data:`ORBITAL_FUNCTIONS` of a block of orbitals: ``(N_ORB, nb, ns, n_r)``.

    ``coeff`` ``(nb, ns, n_G)`` are plane-wave coefficients, ``index`` ``(n_G,)`` their flat
    cells in ``plan``'s compact box (full FFT box when ``plan is None``; pads outside it).
    Batches the 11 ``ecutwfc``-sphere IFFTs into one pruned batched transform and the 4
    ``p_g``-dependent IFFTs into one full-box batched transform.
    """
    grid = ham.v_loc.shape
    full = SphereBoxPlan.full(grid)
    wfn_plan = full if plan is None else plan
    n_r = int(np.prod(grid))
    nb, ns = int(coeff.shape[0]), int(coeff.shape[1])

    c_box = wfn_plan.scatter_to_compact(coeff, index, compact_index=True)
    k_cart = (ham.g_cart + (k_crys @ ham.cart)[:, None]).reshape(3, *grid)
    k_c = wfn_plan.extract_compact_from_box(k_cart)
    t_c = jnp.sum(k_c * k_c, axis=0) - eps[:, None, None, None, None]
    ik_c = 1j * k_c

    c_terms = [
        c_box,
        *(ik_c[a] * c_box for a in range(3)),
        *(ik_c[a] * ik_c[b] * c_box for a, b in _PAIRS),
        t_c * c_box,
    ]
    if ham.projectors is None:
        c_terms += [t_c * ik_c[a] * c_box for a in range(3)]
        r_all = wfn_plan.compact_to_rbox(jnp.stack(c_terms, axis=0), norm="forward")
        psi = r_all[0]
        p = jnp.zeros_like(psi)
        grads = (r_all[1], r_all[2], r_all[3])
        d2 = [r_all[4 + i] for i in range(6)]
        t_psi = r_all[10]
        out = [
            psi, p, *grads, p,
            *(r_all[11 + a] + ham.v_loc * grads[a] for a in range(3)),
            *d2,
            0.5 * (t_psi + ham.v_loc * psi),
        ]
        return jnp.stack([x.reshape(nb, ns, n_r) for x in out])

    r11 = wfn_plan.compact_to_rbox(jnp.stack(c_terms, axis=0), norm="forward")
    psi = r11[0]
    grads = (r11[1], r11[2], r11[3])
    d2 = [r11[4 + i] for i in range(6)]
    t_psi = r11[10]

    at, position, beta, coupling, cover = ham.projectors
    phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", position, k_crys))
    on = psi.reshape(nb, ns, n_r)[..., at] * phase / n_r
    on = jnp.einsum("astxy,ayr,ntar->nsax", coupling, beta, on)
    p = -spread(jnp.einsum("nsax,axr->nsar", on, beta) * jnp.conj(phase), cover).reshape(
        nb, ns, *grid)

    p_g = full.rbox_to_compact(p, norm="forward")
    t_full = jnp.sum(k_cart * k_cart, axis=0) - eps[:, None, None, None, None]
    ik_full = 1j * k_cart
    c_full = wfn_plan.embed_compact_to_box(c_box)
    batch4 = jnp.stack([
        t_full * p_g,
        *(ik_full[a] * p_g + t_full * ik_full[a] * c_full for a in range(3)),
    ], axis=0)
    r4 = full.compact_to_rbox(batch4, norm="forward")

    out = [
        psi, p, *grads,
        r4[0] + ham.v_loc * p,
        *(r4[1 + a] + ham.v_loc * grads[a] for a in range(3)),
        *d2,
        0.5 * (t_psi + ham.v_loc * psi + p),
    ]
    return jnp.stack([x.reshape(nb, ns, n_r) for x in out])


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


@lru_cache(maxsize=8)
def _power_step_program(grid: tuple):
    """``(beta, h_0 beta, h_0^2 beta)`` of a few projectors at ``index``, and ``h_0 beta`` on ``cells``."""
    full = SphereBoxPlan.full(grid)

    def _step(z, cells, t, v_loc, index):
        b = [full.compact_to_rbox(full.scatter_to_compact(z, cells, compact_index=True),
                                  norm="forward")]
        for _ in range(2):
            g = full.rbox_to_compact(b[-1], norm="forward")
            b.append(full.compact_to_rbox(t * g, norm="forward") + v_loc * b[-1])
        first = full.gather_from_compact(full.rbox_to_compact(b[1], norm="forward"), cells,
                                         compact_index=True)
        return jnp.stack([x.reshape(z.shape[0], -1)[:, index] for x in b]), first

    return jax.jit(_step)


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
    power_step = _power_step_program(grid)
    for lo in (min(k, nb - width) for k in range(0, nb, width)):    # equal tiles
        on, first = power_step(z[lo:lo + width], cells, t, v_loc, index)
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
#: Oversampling probes added per operator for range-finder stability.
_PROBE_OVERSAMPLE = 16
#: Independent test probes used to verify the kernel range residual.
_PROBE_TEST = 16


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


def _kernel_action_per_op(density, c, y):
    """``core_(p, kappa) y_(p, kappa)``: ``y`` ``(set, 3, a, x, v)`` -> ``(set, 3, a, x, v)``."""
    out = [0.0, 0.0, 0.0]
    for n, (kappa, m) in enumerate(_POWERS):
        cy = jnp.einsum("stxy,pbyv->pstbxv", c[m - 1], y[:, kappa - 1])
        out[kappa - 1] = out[kappa - 1] + jnp.einsum(
            "pstab,pstbxv->paxv", density[:, n], cy).real
    return jnp.stack(out, axis=1)


def _inverse_root(gram, keep: int):
    from distrib_la import eigh_local
    ev, u = eigh_local(gram)
    ev, u = ev[..., ::-1][..., :keep], u[..., ::-1][..., :keep]
    ok = ev > 1.0e-13 * jnp.maximum(ev[..., :1], jnp.finfo(ev.dtype).tiny)
    scale = jnp.where(ok, 1.0 / jnp.sqrt(jnp.where(ok, ev, 1.0)), 0.0)
    return u * scale[..., None, :]


@lru_cache(maxsize=8)
def _local_sketch_program(n_local: int):
    """Initial canonical-ID random sketch step over one bounded orbital chunk."""
    def _step(phi_acc, u_chunk, phase, k_chunk, w_chunk, id_chunk, unit, key):
        x = u_chunk * phase[k_chunk][None, :, None, :]              # (2, blk, ns, n_s)
        w_safe = jnp.sqrt(jnp.maximum(w_chunk, 0.0))
        scale = jnp.array([1.0, 1.0 / unit])
        xw = x * w_safe[None, :, None, None] * scale[:, None, None, None]
        # (2 re/im, 2 part, blk, ns, n_s) -> (blk, 4 * ns, n_s)
        blk, ns, n_s = xw.shape[1], xw.shape[2], xw.shape[3]
        rows = jnp.transpose(jnp.stack([xw.real, xw.imag], axis=0), (2, 0, 1, 3, 4)).reshape(
            blk, 4 * ns, n_s)
        omega = jax.vmap(
            lambda oid: jax.random.normal(
                jax.random.fold_in(key, oid), (n_local, 4 * ns), jnp.float64)
        )(id_chunk)                                                 # (blk, n_local, 4 * ns)
        return phi_acc + jnp.einsum("blc,bcs->ls", omega, rows)

    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=8)
def _local_orth_program(n_local: int):
    """Orthonormalize ``phi (n_local, n_s)`` in the projector envelope ``metric``."""
    def _orth(phi, metric):
        return _inverse_root((phi * metric) @ phi.T, n_local).T @ phi

    return jax.jit(_orth)


@lru_cache(maxsize=4)
def _local_power_program():
    """One subspace power-iteration accumulation step over a bounded orbital chunk."""
    def _step(phi_acc, phi_m, u_chunk, phase, k_chunk, w_chunk, unit):
        x = u_chunk * phase[k_chunk][None, :, None, :]
        w_safe = jnp.sqrt(jnp.maximum(w_chunk, 0.0))
        scale = jnp.array([1.0, 1.0 / unit])
        xw = x * w_safe[None, :, None, None] * scale[:, None, None, None]
        rows = jnp.stack([xw.real, xw.imag], axis=0).reshape(-1, xw.shape[-1])
        return phi_acc + (rows @ phi_m).T @ rows

    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=4)
def _local_project_program():
    """Project one bounded orbital chunk onto ``phi`` and accumulate captured weight."""
    def _step(caught, whole, phi_m, metric, u_chunk, phase, k_chunk, w_chunk, unit):
        x = u_chunk * phase[k_chunk][None, :, None, :]
        g_chunk = x @ phi_m                                         # (2, blk, ns, n_local)
        w_pos = jnp.maximum(w_chunk, 0.0)
        scale2 = jnp.array([1.0, 1.0 / (unit * unit)])
        weight_factor = w_pos[None, :, None, None] * scale2[:, None, None, None]
        c_add = jnp.sum(weight_factor * (g_chunk.real**2 + g_chunk.imag**2))
        w_add = jnp.sum((weight_factor * (x.real**2 + x.imag**2)) @ metric)
        return caught + c_add, whole + w_add, g_chunk

    return jax.jit(_step, donate_argnums=(0, 1))


def _stream_local_functions(u_atom, phase_dev, k_of_np, w_basis_np, orb_ids_np, b_dev, unit: float,
                            key, *, n_local: int, block: int, n_s: int):
    """Stream ``u_atom (2, n_i, ns, n_s_in)`` from host in ``<= 256 MiB`` chunks.

    Returns ``(phi_dev (n_local, n_s), g_dev (2, n_i, ns, n_local), left_out_float)``.
    Avoids ever padding or transferring the full ``u_atom`` monolith to device.
    """
    n_orig, ns, n_s_in = int(u_atom.shape[1]), int(u_atom.shape[2]), int(u_atom.shape[3])
    pad_s = n_s - n_s_in
    norm = jnp.linalg.norm(b_dev, axis=1, keepdims=True)
    metric = jnp.sum((b_dev / jnp.where(norm > 0, norm, 1.0)) ** 2, axis=0)
    unit_dev = jnp.asarray(float(unit), dtype=jnp.float64)

    n_chunks = max(1, -(-n_orig // block))
    single_chunk = (n_chunks == 1)

    def _pack_chunk(lo: int):
        hi = min(lo + block, n_orig)
        m = hi - lo
        u_sl = u_atom[:, lo:hi]
        if m == block and pad_s == 0:
            u_c = np.ascontiguousarray(u_sl)
            k_c = np.ascontiguousarray(k_of_np[lo:hi], dtype=np.int32)
            w_c = np.ascontiguousarray(w_basis_np[lo:hi], dtype=np.float64)
            id_c = np.ascontiguousarray(orb_ids_np[lo:hi], dtype=np.int32)
        else:
            u_c = np.zeros((2, block, ns, n_s), dtype=u_atom.dtype)
            u_c[:, :m, :, :n_s_in] = u_sl
            k_c = np.zeros(block, dtype=np.int32)
            k_c[:m] = k_of_np[lo:hi]
            w_c = np.zeros(block, dtype=np.float64)
            w_c[:m] = w_basis_np[lo:hi]
            id_c = np.zeros(block, dtype=np.int32)
            id_c[:m] = orb_ids_np[lo:hi]
        return (jnp.asarray(u_c), jnp.asarray(k_c), jnp.asarray(w_c), jnp.asarray(id_c), m)

    cached_single = _pack_chunk(0) if single_chunk else None
    sketch_fn = _local_sketch_program(n_local)
    orth_fn = _local_orth_program(n_local)
    power_fn = _local_power_program()
    proj_fn = _local_project_program()

    def _iter_chunks():
        if single_chunk:
            yield 0, cached_single
            return
        for lo in range(0, n_orig, block):
            pkg = _pack_chunk(lo)
            try:
                yield lo, pkg
            finally:
                for arr in pkg[:4]:
                    if isinstance(arr, jax.Array) and not arr.is_deleted():
                        arr.delete()

    try:
        phi = jnp.zeros((n_local, n_s), dtype=jnp.float64)
        for _, (u_d, k_d, w_d, id_d, _) in _iter_chunks():
            phi = sketch_fn(phi, u_d, phase_dev, k_d, w_d, id_d, unit_dev, key)

        for _ in range(3):
            phi = orth_fn(phi, metric)
            phi_m = (phi * metric).T
            phi_next = jnp.zeros((n_local, n_s), dtype=jnp.float64)
            for _, (u_d, k_d, w_d, _, _) in _iter_chunks():
                phi_next = power_fn(phi_next, phi_m, u_d, phase_dev, k_d, w_d, unit_dev)
            phi = phi_next

        phi = orth_fn(phi, metric)
        phi_m = (phi * metric).T
        caught = jnp.zeros((), dtype=jnp.float64)
        whole = jnp.zeros((), dtype=jnp.float64)
        g_host = np.empty((2, n_orig, ns, n_local), dtype=np.complex128)
        for lo, (u_d, k_d, w_d, _, m) in _iter_chunks():
            caught, whole, g_c = proj_fn(
                caught, whole, phi_m, metric, u_d, phase_dev, k_d, w_d, unit_dev)
            g_host[:, lo:lo + m] = np.asarray(g_c)[:, :m]
            if isinstance(g_c, jax.Array) and not g_c.is_deleted():
                g_c.delete()
    finally:
        if cached_single is not None:
            for arr in cached_single[:4]:
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()

    caught_f, whole_f = float(caught), float(whole)
    left_out = 0.0 if whole_f <= 1.0e-30 else max(0.0, 1.0 - caught_f / whole_f)
    return phi, jnp.asarray(g_host), left_out


@lru_cache(maxsize=8)
def _atom_kernel_program(n_local: int, n_probe: int, rank: int):
    """``K_kappa`` of one atom from compressed orbital coefficients ``g (2, i, spin, n_local)``.

    Uses oversampled randomized range finding with 1 subspace power iteration and an
    independent test-probe residual check ``kernel_err``.
    """
    from distrib_la import eigh_local
    n_pow = int(n_probe) + _PROBE_OVERSAMPLE

    def _run(phi, g, w, shift, b, c, n_r):
        n_s = phi.shape[-1]
        n_sets = w.shape[0]
        keys = jax.random.split(jax.random.key(7), 3)
        d = _pair_coefficients(shift)
        mixed = d[:, 0, :, None, None] * g[0] + d[:, 1, :, None, None] * g[1]
        rest = d[:, 1, :, None, None] * g[0] + d[:, 2, :, None, None] * g[1]
        density = (jnp.einsum("pi,isa,nitb->pnstab", w, jnp.conj(g[0]), mixed)
                   + jnp.einsum("pi,isa,nitb->pnstab", w, jnp.conj(g[1]), rest))
        f = (phi[:, None, :] * b[None]).reshape(-1, n_s)                # (a x, s)
        m_dim = f.shape[0]
        shape = (n_local, b.shape[0], -1)
        gram = f @ f.T

        # Oversampled range-finder + 1 subspace power iteration h_1 = K(Q_0).
        probe = f @ jax.random.normal(keys[1], (n_s, n_pow), f.dtype)
        h0 = _kernel_action(density, c, probe.reshape(shape))           # (set, 3, a, x, n_pow)
        h0_m = h0.reshape(n_sets * 3, m_dim, n_pow)
        g_batch = jnp.einsum("mji,jk,mkl->mil", h0_m, gram, h0_m)
        inv_r = _inverse_root(g_batch, n_pow)
        q0_m = jnp.einsum("mij,mjk->mik", h0_m, inv_r)
        y0 = jnp.einsum("ij,mjk->mik", gram, q0_m).reshape(n_sets, 3, n_local, b.shape[0], n_pow)
        h1 = _kernel_action_per_op(density, c, y0)
        size = jnp.sqrt(jnp.sum(h1**2, axis=(2, 3, 4), keepdims=True))
        h1 = h1 / jnp.where(size > 0, size, 1.0)
        h = jnp.moveaxis(h1, (2, 3), (0, 1)).reshape(m_dim, -1)
        dual = h @ _inverse_root(h.T @ gram @ h, rank)                  # basis = f^T dual
        fold = gram @ dual                                              # f = fold basis^T
        basis_raw = f.T @ dual                                          # (n_s, rank)

        # Independent test-probe residual check: ||(I - Q Q^T) K V||_F / ||K V||_F.
        v_test = jax.random.normal(keys[2], (n_s, _PROBE_TEST), f.dtype)
        h_test = _kernel_action(density, c, (f @ v_test).reshape(shape))
        z_exact = jnp.einsum("ms,pkmv->pksv", f, h_test.reshape(n_sets, 3, m_dim, _PROBE_TEST))
        z_proj = jnp.einsum("sr,pkvr->pksv", basis_raw,
                            jnp.einsum("sr,pksv->pkvr", basis_raw, z_exact))
        err_num = jnp.sum((z_exact - z_proj) ** 2, axis=(2, 3))
        err_den = jnp.sum(z_exact ** 2, axis=(2, 3))
        kernel_err = jnp.sqrt(jnp.max(jnp.where(
            err_den > 1.0e-30, err_num / jnp.maximum(err_den, 1.0e-30), 0.0)))

        small = jnp.einsum("axr,pkaxq->pkrq", fold.reshape(shape),
                           _kernel_action(density, c, fold.reshape(shape))) / n_r**2
        small = 0.5 * (small + jnp.swapaxes(small, -1, -2))
        size = jnp.sqrt(jnp.sum(small**2, axis=(2, 3), keepdims=True))
        k = (small / jnp.where(size > 0, size, 1.0)).reshape(-1, *small.shape[2:])
        ev, u = eigh_local(jnp.sum(k @ k, axis=0))
        ev, u = ev[::-1], u[:, ::-1]
        return dict(basis=basis_raw @ u, kernel=jnp.einsum("ar,pkab,bq->pkrq", u, small, u),
                    weight=ev, fold=(fold @ u).reshape(shape), kernel_err=kernel_err)

    return jax.jit(_run)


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
                   n_s: int, unit: float = 1.0, tol: float = 1.0e-6, reduce=None, gather=None,
                   band_of=None):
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
    collects one block per atom; None on a single process.  ``band_of`` ``(i,)`` (optional,
    ``-1`` on padded slots) gives canonical ``(k, band)`` PRNG keys for P-invariance.

    Returns ``(SphereBasis, kernels (set, 3, n_at, r, r), AtomStates, worst orbital weight
    left out)``.
    """
    reduce = reduce or (lambda a, op: a)
    if gather is None:
        def gather(values, numbers):
            return np.stack([values[numbers.index(a)] for a in range(n_atoms)])
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, TILE_BYTES, tile_units
    k_crys, k_of, eps, u = orbitals
    k_of_np = np.asarray(k_of, dtype=np.int32)
    weights = np.asarray(weights, float)
    shift, n_i = e_ref - np.asarray(eps, dtype=np.float64), len(eps)
    ns = int(u[0].shape[2])
    # Cap each H2D chunk of u[a] (2 * block * ns * n_s * 16 B) to <= 256 MiB and working set <= TILE_BYTES.
    h2d_per_orb = 16.0 * 2 * ns * n_s
    work_per_orb = 16.0 * 8 * ns * n_s
    block = min(
        tile_units(h2d_per_orb, n_i, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True),
        tile_units(work_per_orb, n_i, cap_bytes=TILE_BYTES, balanced=True),
    )
    # MP-smearing weights may be slightly negative: use |weights| for the non-negative basis metric.
    abs_w = np.abs(weights)
    denom = np.maximum(abs_w.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny)
    w_basis = np.max(abs_w / denom, axis=0)
    if band_of is not None:
        band_arr = np.asarray(band_of, dtype=np.int64)
        live_slots = band_arr >= 0
        w_basis = np.where(live_slots, w_basis, 0.0)
        n_b_stride = int(band_arr.max(initial=0)) + 1
        orb_ids = np.where(live_slots, k_of_np.astype(np.int64) * n_b_stride + band_arr, 0).astype(
            np.int32)
    else:
        orb_ids = np.arange(n_i, dtype=np.int32)
    # Decided together: an exception on one rank alone would leave the others waiting.
    if reduce(bool(any(np.abs(b[: b.shape[0] // 3].imag).max() > 1.0e-6 * np.abs(b.real).max()
                       for _, _, _, b, _ in atoms)), "or"):
        raise ValueError(
            "GATE band_tail_projectors: got: projectors that are not real on the FFT grid; want: "
            "real ones; why: the atomic matrices assume it; fix: set w_band_tail = false and "
            "report the pseudopotential.")

    w_dev = jnp.asarray(weights, dtype=jnp.float64)
    shift_dev = jnp.asarray(shift, dtype=jnp.float64)
    n_r_dev = jnp.asarray(float(n_r), dtype=jnp.float64)
    local_key = jax.random.split(jax.random.key(7), 2)[0]

    def program(a, sizes):
        """One atom at a time on the device, with ``u[a]`` streamed in bounded chunks."""
        _, index, position, b, c = atoms[a]
        pad = n_s - len(index)
        phase = np.exp(2j * np.pi * (np.asarray(k_crys) @ np.pad(position, ((0, pad), (0, 0))).T))
        n_local, n_probe, rank = sizes
        phase_dev = jnp.asarray(phase)
        # h_0 beta and h_0^2 beta are real too, up to |G|^2 on the Nyquist planes of a skew cell.
        b_dev = jnp.asarray(np.pad(b.real, ((0, 0), (0, pad))))
        c_dev = jnp.asarray(c)
        phi_dev, g_dev, left_out = _stream_local_functions(
            u[a], phase_dev, k_of_np, w_basis, orb_ids, b_dev, float(unit), local_key,
            n_local=n_local, block=block, n_s=n_s)
        out = _atom_kernel_program(n_local, n_probe, rank)(
            phi_dev, g_dev, w_dev, shift_dev, b_dev, c_dev, n_r_dev)
        res = {key: np.asarray(x) for key, x in out.items()}
        res["g"] = np.asarray(g_dev)
        res["left_out"] = float(left_out)
        return res

    converged, need, left_out, k_err = False, 1, 0.0, 0.0
    for sizes in _SIZES:
        built = [program(a, sizes) for a in range(len(atoms))]
        real = [x for x, atom in zip(built, atoms) if atom[0] is not None]
        finite_local = all(
            bool(np.isfinite(x["weight"]).all()
                 and np.isfinite(x["basis"]).all()
                 and np.isfinite(x["kernel"]).all()
                 and np.isfinite(x["left_out"])
                 and np.isfinite(x["kernel_err"]))
            for x in real)
        if reduce(not finite_local, "or"):
            raise ValueError(
                "GATE w_band_tail_orbitals: got: non-finite eigenvalue, basis, or kernel in "
                "sphere_kernels; want: finite per-atom nonlocal kernels; why: a local eigh "
                "or range-finder step failed numerically; fix: check pseudopotentials and "
                "WFN occupations, or set w_band_tail = false.")
        need = [int(np.sum(x["weight"] > tol**2 * x["weight"][0])) for x in real]
        need = int(reduce(max(need, default=1), "max"))
        left_out = float(reduce(max([float(x["left_out"]) for x in real], default=0.0), "max"))
        k_err = float(reduce(max([float(x["kernel_err"]) for x in real], default=0.0), "max"))
        if left_out <= tol and need < sizes[2] and k_err <= 10.0 * tol:
            converged = True
            break
    if not converged and (need >= sizes[2] or k_err > 10.0 * tol):
        raise ValueError(
            f"GATE w_band_tail_orbitals: got: nonlocal sphere kernel rank saturated at "
            f"need={need}/{sizes[2]} (probe residual {k_err:.2e}, orbital weight left out "
            f"{left_out:.2e}); want: rank strictly below {sizes[2]} and probe residual <= "
            f"{10.0 * tol:g}; why: the fixed per-atom basis cap is too small to represent "
            "the nonlocal kernels accurately; fix: add a larger tier to "
            "band_tail_moments._SIZES or set w_band_tail = false.")
    r = min(-(-max(need, 1) // 8) * 8, sizes[2])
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


@lru_cache(maxsize=4)
def _atom_values_program():
    def _run(pull, fold, c, g, shift):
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

    return jax.jit(_run)


def atom_state_values(pull, states: AtomStates):
    """Nonlocal part of :func:`state_values` from this rank's atoms: ``(e, i)``.

    ``pull`` ``(e, 3, n_at, r, r)`` is the kernel part of :func:`closure_pull`.
    """
    pull = np.asarray(pull)
    total = np.zeros((int(pull.shape[0]), len(states.shift)))
    atom_values_fn = _atom_values_program()
    for a, g, fold, c in zip(states.own, states.g, states.fold, states.c):
        # Every rank runs the program the same number of times.
        part = np.asarray(atom_values_fn(*(jnp.asarray(x) for x in (
            pull[:, :, a or 0], fold, c, g, states.shift))))
        if a is not None:
            total += part
    return total / states.n_r**2
