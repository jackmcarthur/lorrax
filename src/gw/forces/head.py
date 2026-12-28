"""The cell of the q grid around Gamma: what the Coulomb matrices leave out at ``q + G = 0``, and its slope.

At ``q -> 0`` a pair of an empty state ``n`` and an occupied one ``i`` has the element ``q . v_ni / (e_n - e_i)``, ``v``
the velocity.  With the wings between it and the Coulomb-orthonormal fields the macroscopic dielectric function is

    eps(q, i nu) = 1 + v(q) q . A(nu) . q ,      A_ab = H_ab - w_a^+ (1 + K)^-1 w_b ,

which is LorraX's ``S`` tensor with the wings folded in (``A = -S``), and two energies need its average over the cell:

* ``E_x + E_c``: ``int dnu/2pi <ln eps(q, i nu)>``.  ``E_c`` alone also has ``- Tr K`` there.  Exact exchange has the
  same finite term with the other sign, as ``sum_i' |<i'|e^iqr|i>|^2 = 1 - sum_n |<n|e^iqr|i>|^2``.
* a carrier: ``+-(1/2) <v (1/eps - 1)>`` at ``nu = 0`` and ``-<v>`` for occupied states.  It cancels for a neutral pair
  against the attraction, so excitons leave it out.

Backwards, ``w`` and ``K`` meet the pairs through ``t_b = (1 + K)^-1 w_b``, which needs no slope: at fixed ``t``

    dA_ab = dH_ab - dw_a^+ t_b - t_a^+ dw_b + t_a^+ dK t_b .

The last term is a matrix of rank three in the cotangent of ``K`` (:func:`gw.forces.matrices.frequency_stage`).  The
others are sums over pairs of stored bands, :meth:`Cell.follow`.  The omitted bands are those parts of ``v |i>`` that no
stored band has, ``|r_i>``, all of an occupied state at their mean energy: high states still have a velocity.

Theory: docs/theory/rpa-forces.md.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding

from common import collectives

from ..band_tail_crystal import everywhere, here
from .kernel import _plane_waves_program
from .meanfield import _projector_program, conjugate_gradients
from .planewaves import FACE, REP, ROWS, _compiled, at_points, combine, overlaps, row_products


#: Stored bands this far (Ry) below the omitted ones follow the atoms through them.
_BELOW_BORDER = 1.0


def cell_nodes(bvec, kgrid, *, slab: bool, volume: float) -> tuple:
    """``(weight, v weight, v q q)`` of the directions (and lengths) ``q`` in the cell around Gamma.

    The cell is the Wigner-Seitz cell of the reciprocal lattice ``bvec`` (rows, 1/bohr) over ``kgrid``.  In three
    dimensions ``v q q`` depends on the direction alone, and the radial integrals are exact.  The weights with ``v``
    include ``1/volume``.
    """
    fine = np.asarray(bvec, float) / np.asarray(kgrid, float)[:, None]
    axes = 2 if slab else 3
    n = np.stack(np.meshgrid(*[np.arange(-3, 4)] * axes, indexing="ij"), -1).reshape(-1, axes)
    planes = n[np.any(n, axis=1)] @ fine[:axes]
    half = 0.5 * np.sum(planes**2, axis=1)

    def reach(u):
        along = u @ planes.T
        return np.min(np.where(along > 1.0e-12, half / np.maximum(along, 1.0e-12), np.inf), axis=1)
    if not slab:                                                    # half of the sphere: q and -q are the same
        (z, wz), phi = np.polynomial.legendre.leggauss(64), 2.0 * np.pi * (np.arange(128) + 0.5) / 128
        z, wz, one = 0.5 * (z + 1.0), 0.5 * wz, np.ones(128)
        s = np.sqrt(1.0 - z**2)
        u = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)), np.outer(z, one)], -1).reshape(-1, 3)
        r, solid = reach(u), np.outer(wz, one * 4.0 * np.pi / 128).reshape(-1)
        cell = solid @ r**3 / 3.0
        return (solid * r**3 / 3.0 / cell, 8.0 * np.pi * solid * r / cell / volume,
                8.0 * np.pi * u[:, :, None] * u[:, None])
    from vcoul import Slab2D
    height = Slab2D._truncation_half_height_from_bvec(np.asarray(bvec, float))
    phi, (x, wx) = np.pi * (np.arange(48) + 0.5) / 48, np.polynomial.legendre.leggauss(16)
    u = np.stack([np.cos(phi), np.sin(phi), 0.0 * phi], -1)
    r = reach(u)
    q = 0.5 * (x[:, None] + 1.0) * r
    area = (0.5 * wx[:, None] * r * q * 2.0 * np.pi / 48).reshape(-1)
    q, u = q.reshape(-1), np.tile(u, (len(x), 1))
    v = 8.0 * np.pi / q**2 * (1.0 - np.exp(-q * height))
    return area / area.sum(), area * v / area.sum() / volume, (v * q**2)[:, None, None] * u[:, :, None] * u[:, None]


def cell_slope(a, weight, dyads, logarithm: bool, xp=np) -> tuple:
    """``(value, d value / dA)`` of ``sum weight ln eps`` or of ``sum weight (1/eps - 1)``; ``a`` ``(..., 3, 3)``."""
    eps = 1.0 + xp.einsum("...ab,...jab->...j", a, dyads)
    if logarithm:
        return xp.sum(weight * xp.log(eps), axis=-1), xp.einsum("...j,...jab->...ab", weight / eps, dyads)
    return xp.sum(weight * (1.0 / eps - 1.0), axis=-1), -xp.einsum("...j,...jab->...ab", weight / eps**2, dyads)


def _weights(x, nu) -> tuple:
    """``1 / [x (x^2 + nu^2)]`` and ``1 / (x^2 + nu^2)``, then their slopes in ``x``."""
    s = x * x + nu * nu
    return 1.0 / (x * s), 1.0 / s, -(3.0 * x * x + nu * nu) / (x * s) ** 2, -2.0 * x / s**2


# ---------------------------------------------------------------------------
# Pairs of an empty stored band and an occupied one, as faces (k, n, i): all stored bands by the occupied.
# Three of them, one per direction, are a tuple.
# ---------------------------------------------------------------------------

def _pairs(energy, n_occ, shape):
    """``e_n - e_i`` of this tile, one where the pair does not count, and where it does."""
    rows, cols = (lax.axis_index(s) * n + jnp.arange(n) for s, n in zip(("x", "y"), shape[-2:]))
    live = (rows >= n_occ)[:, None] & (cols < n_occ)
    return jnp.where(live, energy[:, rows][:, :, None] - energy[:, cols][:, None], 1.0), live


@lru_cache(maxsize=2)
def _forward_program(mesh, n_occ: int):
    """``(sum conj(v_a) v_b / [d (d^2 + nu^2)], v_a / (d^2 + nu^2))``."""
    from lxkit import ordered_psum

    def local(v, energy, nu):
        v = jnp.stack(v)
        d, live = _pairs(energy, n_occ, v.shape)
        f = live / (d * d + nu * nu)
        return (ordered_psum(jnp.einsum("akni,bkni->ab", jnp.conj(v), v * (f / d)), ("x", "y")), tuple(v * f))
    return _compiled(mesh, local, (FACE, REP, REP), (REP, FACE))


@lru_cache(maxsize=2)
def _backward_program(mesh, n_occ: int):
    """Slopes of ``sum_ab b_ab Re sum_ni {conj(v_a) v_b f_1 - 2 conj(v_a) r_b f_2}`` in ``v``, ``r`` and ``e_n - e_i``.

    ``dE = 2 Re sum conj(dv_a) v_bar_a + 2 Re sum conj(dr_b) r_bar_b + sum dd e_bar``.
    """
    def local(v, r, energy, nu, b):
        v, r = jnp.stack(v), jnp.stack(r)
        d, live = _pairs(energy, n_occ, v.shape)
        s = d * d + nu * nu
        f_1, f_2 = live / (d * s), live / s
        bv, br = jnp.einsum("ab,bkni->akni", b, v), jnp.einsum("ab,bkni->akni", b, r)
        e_bar = jnp.sum((jnp.conj(v) * bv).real, axis=0) * (-(3.0 * d * d + nu * nu) / (d * s) * f_1)
        e_bar = e_bar + jnp.sum((jnp.conj(v) * br).real, axis=0) * (4.0 * d / s * f_2)
        return tuple(bv * f_1 - br * f_2), tuple(-bv * f_2), e_bar
    return _compiled(mesh, local, (FACE, FACE, REP, REP, REP), (FACE, FACE, FACE))


@lru_cache(maxsize=2)
def _point_sum_program(mesh, spins: int):
    """``sum_kn a_n(mu) b_n(mu)`` at every interpolation point, summed over the components."""
    from lxkit import ordered_psum

    def local(a, b):
        own = jnp.sum(jnp.sum(a * b, axis=(0, 1)).reshape(-1, spins), axis=1)
        return lax.all_gather(ordered_psum(own, "x"), "y", tiled=True)
    return _compiled(mesh, local, (FACE, FACE), REP)


@lru_cache(maxsize=2)
def _row_sum_program(mesh):
    """``Re sum_mu conj(a_n(mu)) b_n(mu)`` of every row."""
    from lxkit import ordered_psum

    def local(a, b):
        own = ordered_psum(jnp.sum((jnp.conj(a) * b).real, axis=2), "y")
        return lax.all_gather(own.T, "x", axis=0, tiled=True).T
    return _compiled(mesh, local, (FACE, FACE), REP)


@lru_cache(maxsize=2)
def _times_points_program(mesh, spins: int):
    """``a_n(mu) u(mu)``, all components alike."""
    def local(a, u):
        n = a.shape[2] // spins
        return a * jnp.repeat(lax.dynamic_slice_in_dim(u, lax.axis_index("y") * n, n), spins)
    return _compiled(mesh, local, (FACE, REP), FACE)


@lru_cache(maxsize=2)
def _band_slopes_program(mesh):
    """``sum_i x_ni - sum_n' x_n'n`` of every band ``n``, the second for the occupied ones."""
    from lxkit import ordered_psum

    def local(x):
        rows = lax.all_gather(ordered_psum(jnp.sum(x, axis=2), "y").T, "x", axis=0, tiled=True)
        cols = lax.all_gather(ordered_psum(jnp.sum(x, axis=1), "x").T, "y", axis=0, tiled=True)
        return rows.at[:len(cols)].add(-cols).T
    return _compiled(mesh, local, (FACE,), REP)


@lru_cache(maxsize=2)
def _mixing_program(mesh):
    """``(r - r^+) / (e_n - e_m)``, the slope in the energies on the diagonal, nothing between equal energies."""
    def local(r, r_adjoint, energy, slope):
        rows, cols = (lax.axis_index(a) * n + jnp.arange(n) for a, n in zip(("x", "y"), r.shape[1:]))
        d = energy[:, cols][:, None] - energy[:, rows][:, :, None]
        same = jnp.abs(d) < 1.0e-6
        out = jnp.where(same, 0.0, (r - r_adjoint) / jnp.where(same, 1.0, d))
        return jnp.where(rows[:, None] == cols, slope[:, rows][:, :, None], out)
    return _compiled(mesh, local, (FACE, FACE, REP, REP), FACE)


@lru_cache(maxsize=4)
def _select_program(mesh, shape: tuple):
    """The identity ``(n_k, n, m)`` as a face: rows of one set of orbitals from those of another."""
    def local():
        rows, cols = (lax.axis_index(a) * (n // mesh.shape[a]) + jnp.arange(n // mesh.shape[a])
                      for a, n in zip(("x", "y"), shape[1:]))
        return jnp.broadcast_to((rows[:, None] == cols) * (1.0 + 0.0j), (shape[0], len(rows), len(cols)))
    return _compiled(mesh, local, (), FACE)


# ---------------------------------------------------------------------------
# Velocity
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _velocity_program(mesh):
    """LorraX's ``dH/dk`` on rows, one array per direction."""
    from psp.dft_operators import apply_kinetic_velocity_to_ket
    from psp.vnl_ops import apply_vnl_velocity_to_ket

    def local(rows, g, k, b, z, coupling, live):
        def one(args):
            c, g, k, z, live = args
            psi = c.reshape(len(c), -1, len(g))
            return ((apply_kinetic_velocity_to_ket(psi, g, k, b)
                     + apply_vnl_velocity_to_ket(psi, z[0], z[1:], coupling)) * live).reshape(3, *c.shape)
        moved = lax.map(one, (rows, g, k, z, live))
        return tuple(moved[:, a] for a in range(3))
    return _compiled(mesh, local, (ROWS, *([REP] * 6)), ROWS)


@lru_cache(maxsize=2)
def _to_rows_program(mesh):
    """A face (bands, points) as rows of whole bands."""
    from lxkit import all_to_all

    def local(x):
        return all_to_all(x, "y", split_axis=1, concat_axis=2, tiled=True)
    return _compiled(mesh, local, (FACE,), ROWS)


# ---------------------------------------------------------------------------

class Cell:
    """One energy of the cell around Gamma, forwards when made, backwards with :meth:`follow`.

    ``nu`` and ``share``: imaginary frequencies (Ry) and their weights.  ``charge`` ``(electrons, holes)`` per cell of
    the crystal makes it that of carriers, at one frequency; without it, it is that of ``E_x + E_c``.
    """

    def __init__(self, work, nu, share, *, charge=None):
        prep, stored, field = work.prep, work.stored, work.field
        self.prep, self.stored, self.field, self.charge = prep, stored, field, charge
        self.nu, self.share = np.asarray(nu, float), np.asarray(share, float)
        self.row = int(np.flatnonzero(prep.qids == 0)[0])
        self.n_k, self.logarithm = len(prep.energy), charge is None
        wfn, spheres, mesh = prep.wfn, stored.spheres, prep.mesh
        self.volume = float(wfn.cell_volume)
        weight, coulomb, self.dyads = cell_nodes(
            float(wfn.blat) * np.asarray(wfn.bvec, float), spheres.kgrid, slab=int(prep.meta.sys_dim) == 2,
            volume=self.volume)
        self.weight = weight if charge is None else 0.5 * sum(charge) * coulomb
        self.constant = 0.0 if charge is None else charge[1] * float(coulomb.sum())
        self.columns = -(-3 // int(mesh.shape["y"])) * int(mesh.shape["y"])
        self.energy = everywhere(stored.bands.energy, mesh)
        moved = self.velocity(stored.occupied.rows, self._tables())
        self.v = tuple(overlaps(stored.bands.rows, x, mesh) for x in moved)
        # The omitted bands: |r_i>, (H - e_i)|r_i>, <r_a|r_b> and the mean energy of every occupied state.
        self.far = tuple(self.outside(x) for x in moved)
        self.raised = tuple(field.shifted(x, stored.occupied) for x in self.far)
        self.shape = np.array([[row_products(a, b, mesh) for b in self.far] for a in self.far])
        self.norm = np.maximum(np.einsum("aaki->ki", self.shape), 1.0e-30)
        self.mean = sum(row_products(a, b, mesh) for a, b in zip(self.far, self.raised)) / self.norm
        self.mean = np.where(self.mean > 0.0, self.mean, 1.0)
        self.far_points = tuple(at_points(x, spheres, prep.meta, mesh) for x in self.far)
        self.direct, self.wing = np.zeros((len(self.nu), 3, 3)), np.zeros((len(self.nu), prep.n_mu, 3), complex)
        scale, points, occupied = 2.0 * prep.g_s / self.n_k, stored.bands.points, stored.occupied.points
        at_each = _point_sum_program(mesh, spheres.spins)
        for i, x in enumerate(self.nu):
            direct, f = _forward_program(mesh, prep.n_occ)(self.v, self.energy, everywhere(x, mesh))
            f_1, f_2 = _weights(self.mean, x)[:2]
            self.direct[i] = scale / self.volume * (
                np.asarray(here(direct)).real + np.einsum("abki,ki->ab", self.shape, f_1))
            for a in range(3):
                near = at_each(points, self._product(f[a], jnp.conj(occupied)))
                far = at_each(self.far_points[a] * jnp.asarray(f_2)[..., None], jnp.conj(occupied))
                self.wing[i, :, a] = scale / np.sqrt(self.volume) * np.asarray(here(near + far))
        #: Time reversal makes the wings imaginary where the matrices are real; the stage gets them real.
        self.phase = 1.0j if prep.real[self.row] else 1.0
        self.tensor, self.slope, self.potential = np.zeros_like(self.direct), np.zeros_like(self.direct), {}

    def _tables(self):
        """Projectors and their slopes in k ``(k, 1 + 3, projector, G)``; on the devices as long as they are used."""
        from psp.vnl_ops import build_vnl_kdata_traced
        spheres = self.stored.spheres
        return everywhere(np.stack([np.asarray(build_vnl_kdata_traced(
            jnp.asarray(k), jnp.asarray(g, jnp.int32), self.field.setup, compute_dZ=True).Z_dZ * live)
            for g, k, live in zip(spheres.g, spheres.k_crys, spheres.live)]), self.prep.mesh)

    def velocity(self, rows, z):
        field, put = self.field, self.field.put
        return _velocity_program(self.prep.mesh)(
            rows, field.g, put(self.stored.spheres.k_crys), put(np.asarray(field.setup.B)), z, field.coupling,
            field.live)

    def outside(self, x):
        """The part of rows that no stored band has."""
        rows, mesh = self.stored.bands.rows, self.prep.mesh
        return x - combine(overlaps(x, rows, mesh), rows, mesh, conj=True)

    def _product(self, a, b, **turn):
        from distrib_la import matmul
        return matmul(a, b, mesh=self.prep.mesh, batched_route="auto", **turn)

    # -- In the loop over q and frequencies ----------------------------------

    def operands(self, i: int, rows) -> tuple:
        """``([wings as a face], tables, options)`` for :func:`gw.forces.matrices.frequency_stage`; zero at other q."""
        from common.collectives import device_put_process_local
        n, at, mesh = len(rows), self.row - rows.start, self.prep.mesh
        wing = np.zeros((n, self.prep.n_mu, self.columns), complex)
        wing[at, :, :3] = self.wing[i] / self.phase
        wing = wing.real if self.prep.real[rows.start:rows.stop].all() else wing
        direct = np.zeros((n, 9))
        direct[at] = self.direct[i].reshape(-1)
        weight = np.zeros((n, len(self.weight)))
        weight[at] = self.weight
        dyads = np.tile(self.dyads.reshape(1, -1), (n, 1))
        return ([device_put_process_local(wing, NamedSharding(mesh, FACE))],
                tuple(everywhere(x, mesh) for x in (direct, weight, dyads)),
                dict(share=float(self.share[i]), logarithm=self.logarithm))

    def take(self, i: int, rows, out) -> float:
        """What the stage found at Gamma; returns the energy (Ry per cell), its weight of q included."""
        at = self.row - rows.start
        fold = np.asarray(collectives.gather_to_host(out["fold"]))[at, :3, :3]
        self.potential[i] = self.phase * np.asarray(collectives.gather_to_host(out["potential"]))[at, :, :3]
        self.tensor[i] = self.direct[i] - 0.5 * (fold + fold.conj().T).real
        value, self.slope[i] = cell_slope(self.tensor[i], self.weight, self.dyads, self.logarithm)
        return float(self.prep.q_weight[self.row] * (self.share[i] * value + self.constant))

    # -- Backwards ------------------------------------------------------------

    def follow(self, back, slope) -> None:
        """What velocity, wings and energies leave on the stored bands and on the projectors.

        Joins ``back`` (:class:`gw.forces.bands.Backward`) as the stored bands do: mixing among themselves, and the
        occupied ones with all states above.  The empty bands also mix with the omitted ones, by one linear solve: the
        lowest of them make the static response, and they move with the atoms.
        """
        from distrib_la import adjoint_face
        prep, mesh, field, spheres = self.prep, self.prep.mesh, self.field, self.stored.spheres
        bands, occupied, root = self.stored.bands, self.stored.occupied, 1.0 / np.sqrt(self.volume)
        times = _times_points_program(mesh, spheres.spins)
        v_bar, e_bar = [0.0] * 3, 0.0
        at_empty, at_occupied = jnp.zeros_like(bands.points), jnp.zeros_like(occupied.points)
        at_far, energy_far, mix_far = [0.0] * 3, np.zeros(self.mean.shape), np.zeros(self.shape.shape)
        for i, x in enumerate(self.nu):
            u = [everywhere(self.potential[i][:, b] / root, mesh) for b in range(3)]
            r = tuple(self._product(jnp.conj(bands.points), times(occupied.points, y), transb="T") for y in u)
            b_ab = self.slope[i] * (2.0 * prep.g_s * prep.q_weight[self.row] / self.n_k / self.volume * self.share[i])
            v, r_bar, e = _backward_program(mesh, prep.n_occ)(
                self.v, r, self.energy, everywhere(x, mesh), everywhere(b_ab, mesh))
            v_bar, e_bar = [a + b for a, b in zip(v_bar, v)], e_bar + e
            for b in range(3):
                at_empty = at_empty + times(self._product(jnp.conj(r_bar[b]), occupied.points), u[b])
                at_occupied = at_occupied + times(
                    self._product(r_bar[b], bands.points, transa="T"), jnp.conj(u[b]))
            # The same for |r_i> at its mean energy.
            f_1, f_2, df_1, df_2 = _weights(self.mean, x)
            mix_far += b_ab[:, :, None, None] * f_1
            energy_far += np.einsum("ab,abki->ki", b_ab, self.shape) * df_1
            for a in range(3):
                seen = times(occupied.points, sum(b_ab[a, b] * u[b] for b in range(3)))
                energy_far -= 2.0 * df_2 * np.asarray(here(_row_sum_program(mesh)(self.far_points[a], seen)))
                at_far[a] = at_far[a] - seen * jnp.asarray(f_2)[..., None]
                at_occupied = at_occupied - times(self.far_points[a], jnp.conj(
                    sum(b_ab[a, b] * u[b] for b in range(3)))) * jnp.asarray(f_2)[..., None]
        points = [everywhere(a, mesh) for a in (
            spheres.k_crys[:, None] + spheres.g, spheres.live * 1.0,
            prep.meta.mu_basis.packed_indices / np.asarray(prep.meta.mu_basis.lattice, float))]

        def waves(x):
            return _plane_waves_program(mesh)(_to_rows_program(mesh)(x / np.sqrt(np.prod(spheres.grid))), *points)
        opened, of_occupied, z = waves(at_empty), waves(at_occupied), self._tables()
        moved, atom = self.velocity(occupied.rows, z), field.put(np.asarray(field.setup.row_atom_idx))
        n_atoms, projector, per_norm = int(field.setup.atom_tau.shape[0]), 0.0, energy_far / self.norm
        place = np.arange(bands.rows.shape[1])
        empty = jnp.asarray((place >= prep.n_occ) & (place < bands.count))[None, :, None] * 1.0
        for a in range(3):
            opened = opened + combine(v_bar[a], moved[a], mesh, conj=True)
            # What |r_i> has to follow: its own weights, the wings, and its mean energy.
            far = sum(self.far[b] * jnp.asarray(mix_far[a, b])[..., None] for b in range(3))
            far = far + self.outside(waves(at_far[a])) + (
                self.raised[a] - self.far[a] * jnp.asarray(self.mean)[..., None]) * jnp.asarray(per_norm)[..., None]
            slope.pairs.append((replace(occupied, rows=self.far[a]),
                                self.far[a] * jnp.asarray(0.5 * per_norm)[..., None]))
            of_occupied = of_occupied - combine(overlaps(occupied.rows, moved[a], mesh), far, mesh, conj=True)
            opened = opened - combine(self.v[a], far, mesh, conj=True) * empty
            g = far + combine(collectives.transpose_xy(v_bar[a], mesh), bands.rows, mesh)
            of_occupied = of_occupied + self.velocity(g, z)[a]
            for left, right in ((1 + a, 0), (0, 1 + a)):            # the projectors move, inside the velocity too
                projector = projector + np.asarray(here(_projector_program(mesh, n_atoms)(
                    occupied.rows, g, z[:, left], z[:, right], field.momentum, field.coupling, atom)))
        slope.projector = slope.projector + projector
        # Bands close to the first omitted one count little, and would make the solve slow.
        low = jnp.asarray(bands.energy < bands.energy.max(axis=1).min() - _BELOW_BORDER)[..., None]
        chi, steps = conjugate_gradients(
            lambda x: self.outside(field.shifted(x, bands)), -1.0 * self.outside(opened * low),
            lambda r: self.outside(r * field.short_waves), mesh,
            what="mixing of the empty bands with the omitted ones")
        slope.pairs.append((bands, chi))
        prep.receipt["steps_cell"] = steps
        back.final = back.final + of_occupied
        opened = opened + combine(_select_program(
            mesh, (self.n_k, bands.rows.shape[1], occupied.rows.shape[1]))(), of_occupied, mesh)
        r, own = overlaps(bands.rows, opened, mesh), np.array(here(_band_slopes_program(mesh)(e_bar)))
        own[:, :energy_far.shape[1]] -= energy_far
        back.mixing = back.mixing + _mixing_program(mesh)(
            r, adjoint_face(r, mesh=mesh), self.energy, everywhere(own, mesh))
