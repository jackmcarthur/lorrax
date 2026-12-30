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
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives

from psp.vnl_ops import (
    _VNL_STREAM_CAP_BYTES,
    _quantize_vnl_stream_cap_bytes,
    vnl_follow_velocity_and_gradient_program,
    vnl_projector_gradient_streamed_program,
)
from vcoul import minibz_cell_nodes as cell_nodes

from ..band_tail_crystal import everywhere, here
from ..wave_rows import real_rows_sharded_program
from .planewaves import (
    FACE, REP, ROWS, _add_leading_rows_local_program, _compiled, _energy_diff_program, at_points, combine,
    from_points, is_hybrid_occ_prefix, overlaps, project_out_rows, row_products)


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
    """``e_n - e_i`` of this tile (contiguous bands), one where the pair does not count, and where it does."""
    rows, cols = (lax.axis_index(s) * n + jnp.arange(n) for s, n in zip(("x", "y"), shape[-2:]))
    live = (rows >= n_occ)[:, None] & (cols < n_occ)
    return jnp.where(live, energy[:, rows][:, :, None] - energy[:, cols][:, None], 1.0), live


def _pairs_masked(e_bands, e_occ, empty_mask, occ_mask, shape):
    """``e_n - e_i`` of this tile using slot-aware ``(e_bands, e_occ, empty_mask, occ_mask)``."""
    rows, cols = (lax.axis_index(s) * n + jnp.arange(n) for s, n in zip(("x", "y"), shape[-2:]))
    live = empty_mask[rows][:, None] & occ_mask[cols][None, :]
    return jnp.where(live, e_bands[:, rows][:, :, None] - e_occ[:, cols][:, None], 1.0), live


@lru_cache(maxsize=2)
def _forward_program(mesh, n_occ: int):
    """``(sum conj(v_a) v_b / [d (d^2 + nu^2)], v_a / (d^2 + nu^2))`` (contiguous bands)."""
    from lxkit import ordered_psum

    def local(v, energy, nu):
        v = jnp.stack(v)
        d, live = _pairs(energy, n_occ, v.shape)
        f = live / (d * d + nu * nu)
        return (ordered_psum(jnp.einsum("akni,bkni->ab", jnp.conj(v), v * (f / d)), ("x", "y")), tuple(v * f))
    return _compiled(mesh, local, (FACE, REP, REP), (REP, FACE))


@lru_cache(maxsize=2)
def _forward_masked_program(mesh):
    """Slot-aware ``(sum conj(v_a) v_b / [d (d^2 + nu^2)], v_a / (d^2 + nu^2))`` for any band ordering."""
    from lxkit import ordered_psum

    def local(v, e_bands, e_occ, empty_mask, occ_mask, nu):
        v = jnp.stack(v)
        d, live = _pairs_masked(e_bands, e_occ, empty_mask, occ_mask, v.shape)
        f = live / (d * d + nu * nu)
        return (ordered_psum(jnp.einsum("akni,bkni->ab", jnp.conj(v), v * (f / d)), ("x", "y")), tuple(v * f))
    return _compiled(mesh, local, (FACE, REP, REP, REP, REP, REP), (REP, FACE))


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
def _backward_masked_program(mesh):
    """Slot-aware slopes of ``sum_ab b_ab Re sum_ni {conj(v_a) v_b f_1 - 2 conj(v_a) r_b f_2}``."""
    def local(v, r, e_bands, e_occ, empty_mask, occ_mask, nu, b):
        v, r = jnp.stack(v), jnp.stack(r)
        d, live = _pairs_masked(e_bands, e_occ, empty_mask, occ_mask, v.shape)
        s = d * d + nu * nu
        f_1, f_2 = live / (d * s), live / s
        bv, br = jnp.einsum("ab,bkni->akni", b, v), jnp.einsum("ab,bkni->akni", b, r)
        e_bar = jnp.sum((jnp.conj(v) * bv).real, axis=0) * (-(3.0 * d * d + nu * nu) / (d * s) * f_1)
        e_bar = e_bar + jnp.sum((jnp.conj(v) * br).real, axis=0) * (4.0 * d / s * f_2)
        return tuple(bv * f_1 - br * f_2), tuple(-bv * f_2), e_bar
    return _compiled(mesh, local, (FACE, FACE, REP, REP, REP, REP, REP, REP), (FACE, FACE, FACE))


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
def _band_slopes_parts_program(mesh):
    """Return ``(sum_i x_ni, sum_n' x_n'i)`` separately for slot-aware host subtraction via ``slots_of``."""
    from lxkit import ordered_psum

    def local(x):
        rows = lax.all_gather(ordered_psum(jnp.sum(x, axis=2), "y").T, "x", axis=0, tiled=True)
        cols = lax.all_gather(ordered_psum(jnp.sum(x, axis=1), "x").T, "y", axis=0, tiled=True)
        return rows.T, cols.T
    return _compiled(mesh, local, (FACE,), (REP, REP))


@lru_cache(maxsize=2)
def _real_imag_rows_program(mesh):
    """``real_rows(-1j * x) = x.real + x.imag`` on ``ROWS`` (exact ``float64`` velocity rows in real Gamma gauge)."""
    return _compiled(mesh, lambda x: x.real + x.imag, (ROWS,), ROWS)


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

@lru_cache(maxsize=8)
def _velocity_program_cached(mesh, all_axes: bool, cap_bytes: int):
    """LorraX's ``dH/dk`` on rows: 3-tuple (``all_axes=True``) or dynamic-axis single axis (``all_axes=False``)."""
    from psp.dft_operators import apply_kinetic_velocity_to_ket
    from psp.vnl_ops import _apply_vnl_streamed_core_one_k

    if all_axes:
        def local_all(rows, g, k, live, pack):
            def one(args):
                c, g_k, k_k, live_k = args
                psi = c.reshape(len(c), -1, len(g_k))
                live_f = jnp.asarray(live_k, dtype=jnp.float64)
                kin = apply_kinetic_velocity_to_ket(psi, g_k, k_k, pack.B) * live_f
                vnl = _apply_vnl_streamed_core_one_k(
                    psi, g_k, k_k, live_f, pack, basis_mode="vel_all", axis=0, cap_bytes=cap_bytes)
                return (kin + vnl).reshape(3, *c.shape)
            moved = lax.map(one, (rows, g, k, live))
            return tuple(moved[:, a] for a in range(3))
        return _compiled(mesh, local_all, (ROWS, *([REP] * 4)), (ROWS, ROWS, ROWS))

    def local_axis(rows, g, k, live, pack, axis_idx):
        def one(args):
            c, g_k, k_k, live_k = args
            psi = c.reshape(len(c), -1, len(g_k))
            live_f = jnp.asarray(live_k, dtype=jnp.float64)
            k_a = (2.0 * ((g_k.astype(jnp.float64) + k_k[None, :]) @ pack.B[:, axis_idx])) * live_f
            kin = k_a[None, None, :] * psi
            vnl = _apply_vnl_streamed_core_one_k(
                psi, g_k, k_k, live_f, pack, basis_mode="vel_axis", axis=axis_idx, cap_bytes=cap_bytes)
            return (kin + vnl).reshape(c.shape)
        return lax.map(one, (rows, g, k, live))
    return _compiled(mesh, local_axis, (ROWS, *([REP] * 5)), ROWS)


def _velocity_program(mesh, axis: int | None = None, *, cap_bytes: int = _VNL_STREAM_CAP_BYTES):
    """LorraX's ``dH/dk`` on rows: 3-tuple for ``axis=None``, or single axis ``0/1/2`` (1 shared compile)."""
    cap = max(1, int(cap_bytes))
    if axis is None:
        return _velocity_program_cached(mesh, True, cap)
    if isinstance(axis, bool) or int(axis) not in (0, 1, 2):
        raise ValueError(f"_velocity_program: axis must be None or 0/1/2; got {axis!r}")
    from common.collectives import device_put_process_local_cached

    prog = _velocity_program_cached(mesh, False, cap)
    axis_dev = device_put_process_local_cached(np.int32(int(axis)), NamedSharding(mesh, REP))

    def _bound(rows, g, k, live, pack):
        return prog(rows, g, k, live, pack, axis_dev)

    return _bound


@lru_cache(maxsize=4)
def _from_points_real_gamma_program(mesh, plan, lattice, scale: float, unique_points: bool = False):
    """2-for-1 real Gamma ``from_points``: real ``float64`` ``ROWS`` ``(1, n_b, n_mu)`` -> complex ``ROWS``."""
    from runtime.tiles import tile_units
    from ..wave_rows import pack_real_pairs

    def local(values, index, points, partner):
        v_real, ix, part = values[0], index[0], partner[0]
        n_b, n_mu, n_g = int(v_real.shape[0]), int(points.shape[0]), int(index.shape[1])
        pairs, n_even = pack_real_pairs(v_real)
        n_pairs = n_even // 2
        few = tile_units(16.0 * 3 * plan.full_size, n_pairs, balanced=True)
        batched = jnp.pad(pairs, ((0, -n_pairs % few), (0, 0))).reshape(-1, few, n_mu)
        z_g = lax.map(
            lambda x: plan.from_points(
                x, ix, r_mu=points, lattice=lattice, kvecs_frac=None,
                norm="forward", mesh=mesh, compact_index=True, unique_points=unique_points,
            ),
            batched,
        ).reshape(-1, n_g)[:n_pairs] * scale
        z_neg = jnp.conj(jnp.take(z_g, part, axis=-1))
        even = 0.5 * (z_g + z_neg)
        odd = -0.5j * (z_g - z_neg)
        return jnp.stack([even, odd], axis=1).reshape(n_even, n_g)[:n_b][None]

    return _compiled(mesh, local, (ROWS, REP, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _to_rows_program(mesh):
    """A face (bands, points) as rows of whole bands."""
    from lxkit import all_to_all

    def local(x):
        return all_to_all(x, "y", split_axis=1, concat_axis=2, tiled=True)
    return _compiled(mesh, local, (FACE,), ROWS)


#: Stack of ``n_keep`` compressed-basis ``FACE`` tiles ``(n_keep, n_k, m, n)``, sharded on ``('x', 'y')``.
_BASIS_FACE = P(None, None, "x", "y")


@lru_cache(maxsize=2)
def _set_basis_slice_program(mesh):
    """Write one ``FACE`` tile into slot ``k`` of a ``_BASIS_FACE`` stack in place (0 collectives)."""
    return _compiled(mesh, lambda stack, face, k: stack.at[k].set(face),
                     (_BASIS_FACE, FACE, REP), _BASIS_FACE, donate_argnums=(0,))


@lru_cache(maxsize=2)
def _get_basis_slice_program(mesh):
    """Extract slot ``k`` of a ``_BASIS_FACE`` stack as a ``FACE`` tile (0 collectives)."""
    return _compiled(mesh, lambda stack, k: stack[k], (_BASIS_FACE, REP), FACE)


@lru_cache(maxsize=2)
def _combine_basis_program(mesh):
    """``r[b] = sum_k c_all[k, i, b] * r_basis[k]`` on rank-local ``FACE`` tiles (1 dispatch, 0 collectives)."""
    def local(r_basis, c_all, i):
        out = jnp.tensordot(c_all[:, i, :], r_basis, axes=([0], [0]))
        return out[0], out[1], out[2]
    return _compiled(mesh, local, (_BASIS_FACE, REP, REP), (FACE, FACE, FACE))


@lru_cache(maxsize=2)
def _accum_basis_program(mesh):
    """``r_bar_basis[k] += sum_b conj(c_all[k, i, b]) * r_bar[b]`` in place on ``_BASIS_FACE`` (0 collectives)."""
    def local(r_bar_basis, r_bar, c_all, i):
        rb = jnp.stack(r_bar, axis=0)
        return r_bar_basis + jnp.tensordot(jnp.conj(c_all[:, i, :]), rb, axes=([1], [0]))
    return _compiled(mesh, local, (_BASIS_FACE, FACE, REP, REP), _BASIS_FACE, donate_argnums=(0,))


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
        self._real_gamma = bool(
            getattr(stored.bands, "real_gamma", False)
            and getattr(stored.occupied, "real_gamma", False)
            and bool(prep.real[self.row])
            and spheres.spins == 1
        )
        k_dev = getattr(field, "k_crys", None)
        self._k_crys = field.put(np.asarray(spheres.k_crys, np.float64)) if k_dev is None else k_dev
        self.energy = everywhere(stored.bands.energy, mesh)
        self._occ_energy = everywhere(stored.occupied.energy, mesh)
        self._empty_mask = everywhere(
            np.asarray(stored.bands.live & (stored.bands.band_indices >= prep.n_occ), dtype=bool), mesh,
        )
        self._occ_mask = everywhere(
            np.asarray(stored.occupied.live & (stored.occupied.band_indices < prep.n_occ), dtype=bool), mesh,
        )
        moved = self.velocity(stored.occupied.rows)
        self._moved = moved
        if self._real_gamma:
            from common.host_spill import safe_delete
            own_split = stored.bands.split is None
            b_split = real_rows_sharded_program(mesh, ROWS)(stored.bands.rows) if own_split else stored.bands.split
            to_real_v = _real_imag_rows_program(mesh)
            v_real = []
            try:
                for x in moved:
                    xr = to_real_v(x)
                    try:
                        v_real.append(overlaps(b_split, xr, mesh))
                    finally:
                        safe_delete(xr)
            finally:
                if own_split:
                    safe_delete(b_split)
            self.v = tuple(v_real)
        else:
            self.v = tuple(overlaps(stored.bands.rows, x, mesh) for x in moved)
        # The omitted bands: |r_i>, (H - e_i)|r_i>, <r_a|r_b> and the mean energy of every occupied state.
        # Reuse MeanField's fast dense Z cache across the 3 shifted calls, then rest() before determinants.
        self.far = tuple(self.outside(x) for x in moved)
        try:
            self.raised = tuple(field.shifted(x, stored.occupied) for x in self.far)
        finally:
            if hasattr(field, "rest"):
                field.rest()
        self.shape = np.array([[row_products(a, b, mesh) for b in self.far] for a in self.far])
        self.norm = np.maximum(np.einsum("aaki->ki", self.shape), 1.0e-30)
        self.mean = sum(row_products(a, b, mesh) for a, b in zip(self.far, self.raised)) / self.norm
        self.mean = np.where(self.mean > 0.0, self.mean, 1.0)
        self.far_points = (
            tuple(at_points(-1.0j * x, spheres, prep.meta, mesh, real_gamma=True) for x in self.far)
            if self._real_gamma
            else tuple(at_points(x, spheres, prep.meta, mesh) for x in self.far)
        )
        self.direct, self.wing = np.zeros((len(self.nu), 3, 3)), np.zeros((len(self.nu), prep.n_mu, 3), complex)
        scale = 2.0 * prep.g_s / self.n_k
        if self._real_gamma:
            points, occ_pts = stored.bands.points, stored.occupied.points
        else:
            points, occ_pts = self._points(stored.bands), jnp.conj(self._points(stored.occupied))
        at_each = _point_sum_program(mesh, spheres.spins)
        for i, x in enumerate(self.nu):
            direct, f = _forward_masked_program(mesh)(
                self.v, self.energy, self._occ_energy, self._empty_mask, self._occ_mask, everywhere(x, mesh),
            )
            f_1, f_2 = _weights(self.mean, x)[:2]
            f_2_dev = everywhere(f_2[..., None], mesh)
            self.direct[i] = scale / self.volume * (
                np.asarray(here(direct)).real + np.einsum("abki,ki->ab", self.shape, f_1))
            wing_scale = (1.0j if self._real_gamma else 1.0) * scale / np.sqrt(self.volume)
            for a in range(3):
                near = at_each(points, self._product(f[a], occ_pts))
                far = at_each(self.far_points[a] * f_2_dev, occ_pts)
                self.wing[i, :, a] = wing_scale * np.asarray(here(near + far))
        #: Time reversal makes the wings imaginary where the matrices are real; the stage gets them real.
        self.phase = 1.0j if prep.real[self.row] else 1.0
        self.tensor, self.slope, self.potential = np.zeros_like(self.direct), np.zeros_like(self.direct), {}

    @staticmethod
    def _points(orbitals):
        """Complex128 view of ``orbitals.points`` without mutating or retaining persistent copies."""
        p = orbitals.points
        return p if jnp.iscomplexobj(p) else p.astype(jnp.complex128)

    def velocity(self, rows, *, axis: int | None = None):
        field = self.field
        axis_i = None if axis is None else int(axis)
        cap = _quantize_vnl_stream_cap_bytes(budget_bytes=getattr(self.prep, "device_budget", None))
        return _velocity_program(self.prep.mesh, axis_i, cap_bytes=cap)(
            rows, field.g, self._k_crys, field.live, field.vnl_pack)

    def _can_dense_follow_single_k(self, nb_loc: int, spins: int) -> bool:
        """Whether single-k ``(Z, dZ_x, dZ_y, dZ_z)`` + moved buffers fit ``<= min(0.08 * room, 2 GiB)``."""
        from lxkit import memory
        pack = getattr(self.field, "vnl_pack", None)
        if pack is None or int(getattr(pack, "total_R", 0)) == 0:
            return False
        n_g = int(self.field.g.shape[1])
        need_bytes = (4 * int(pack.total_R) * n_g * 16) + (256 * int(nb_loc) * int(spins) * n_g)
        override = getattr(self, "_follow_dense_cap_bytes", None)
        if override is not None:
            return need_bytes <= int(override)
        avail = memory.room_or_none(bucketed=True)
        if avail is None:
            avail = getattr(self.prep, "device_budget", None)
        if avail is None:
            cap = 256 << 20
        else:
            if float(avail) <= 0.0:
                return False
            cap = min(int(0.08 * float(avail)), 2 << 30)
        return need_bytes <= cap

    def outside(self, x):
        """The part of rows that no stored band has."""
        return project_out_rows(x, self.stored.bands.rows, self.prep.mesh)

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

    @staticmethod
    def _compress_potentials(u_raw: np.ndarray, mesh, *, is_real: bool, tol: float = 1.0e-13) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic thin SVD ``U = Q C`` of ``(n_nu, n_mu, 3)`` wing potentials (rank-0 SVD + broadcast)."""
        n_nu, n_mu, _ = u_raw.shape
        dt = np.float64 if is_real else np.complex128
        u_mat = np.ascontiguousarray(np.moveaxis(u_raw, 0, 1).reshape(n_mu, 3 * n_nu), dtype=dt)
        rank_p, world = collectives.process_rank_world()
        if rank_p == 0:
            from runtime.blas_env import blas_thread_pool
            with blas_thread_pool(cap=16):
                q_svd, s_svd, vh_svd = np.linalg.svd(u_mat, full_matrices=False)
            n_keep = int(np.sum(s_svd > tol * float(s_svd[0]))) if s_svd.size and s_svd[0] > 0.0 else 0
            q_basis = np.ascontiguousarray(q_svd[:, :n_keep], dtype=dt)
            c_coeff = np.ascontiguousarray((s_svd[:n_keep, None] * vh_svd[:n_keep, :]).reshape(n_keep, n_nu, 3), dtype=dt)
        else:
            n_keep, q_basis, c_coeff = 0, None, None
        if world > 1:
            n_keep = int(collectives.broadcast_from_process(np.array([n_keep], dtype=np.int64), mesh=mesh)[0])
            if n_keep > 0:
                q_in = q_basis if rank_p == 0 else np.empty((n_mu, n_keep), dtype=dt)
                c_in = c_coeff if rank_p == 0 else np.empty((n_keep, n_nu, 3), dtype=dt)
                q_basis = np.ascontiguousarray(collectives.broadcast_from_process(q_in, mesh=mesh), dtype=dt)
                c_coeff = np.ascontiguousarray(collectives.broadcast_from_process(c_in, mesh=mesh), dtype=dt)
            else:
                q_basis, c_coeff = np.zeros((n_mu, 0), dtype=dt), np.zeros((0, n_nu, 3), dtype=dt)
        return q_basis, c_coeff

    # -- Backwards ------------------------------------------------------------

    def follow(self, back, slope) -> None:
        """What velocity, wings and energies leave on the stored bands and on the projectors.

        Joins ``back`` (:class:`gw.forces.bands.Backward`) as the stored bands do: mixing among themselves, and the
        occupied ones with all states above.  What the empty bands leave on the omitted ones goes to ``back.open``.
        """
        from common.collectives import device_put_process_local_cached
        from common.host_spill import safe_delete
        from distrib_la import adjoint_face
        prep, mesh, field, spheres = self.prep, self.prep.mesh, self.field, self.stored.spheres
        bands, occupied, root = self.stored.bands, self.stored.occupied, 1.0 / np.sqrt(self.volume)
        real_follow = bool(
            getattr(self, "_real_gamma", False)
            and all(
                float(np.max(np.abs(p.real))) <= 1.0e-12 * max(float(np.max(np.abs(p))), 1.0)
                for p in self.potential.values()
            )
        )
        if real_follow:
            b_pts, o_pts = bands.points, occupied.points
            v_use, far_pts_use = self.v, self.far_points
            u_raw = np.stack([self.potential[i].imag / root for i in range(len(self.nu))], axis=0)
        else:
            b_pts, o_pts = self._points(bands), self._points(occupied)
            v_use = tuple(1.0j * x for x in self.v) if getattr(self, "_real_gamma", False) else self.v
            far_pts_use = (
                tuple(1.0j * x for x in self.far_points) if getattr(self, "_real_gamma", False) else self.far_points
            )
            u_raw = np.stack([self.potential[i] / root for i in range(len(self.nu))], axis=0)
        times = _times_points_program(mesh, spheres.spins)
        q_basis, c_coeff = self._compress_potentials(u_raw, mesh, is_real=real_follow)
        n_keep = int(q_basis.shape[1])
        use_svd = 0 < n_keep < int(0.75 * 3 * len(self.nu))
        b_pts_conj = b_pts if real_follow else jnp.conj(b_pts)
        rep_sh = NamedSharding(mesh, REP)
        idx_i32 = lambda val: device_put_process_local_cached(np.int32(val), rep_sh)
        if use_svd:
            q_dev = [everywhere(q_basis[:, k], mesh) for k in range(n_keep)]
            basis_sh = NamedSharding(mesh, _BASIS_FACE)
            r_basis = jnp.zeros((n_keep, *v_use[0].shape), dtype=v_use[0].dtype, device=basis_sh)
            set_slice = _set_basis_slice_program(mesh)
            for k in range(n_keep):
                rk = self._product(b_pts_conj, times(o_pts, q_dev[k]), transb="T")
                r_basis = set_slice(r_basis, rk, idx_i32(k))
                safe_delete(rk)
            r_bar_basis = jnp.zeros((n_keep, *v_use[0].shape), dtype=v_use[0].dtype, device=basis_sh)
            c_dev = everywhere(c_coeff, mesh)
            combine_basis = _combine_basis_program(mesh)
            accum_basis = _accum_basis_program(mesh)
        else:
            q_dev = ()
            r_basis = r_bar_basis = c_dev = combine_basis = accum_basis = None
        del q_basis, c_coeff
        v_bar, e_bar = [0.0] * 3, 0.0
        at_empty, at_occupied = jnp.zeros_like(b_pts), jnp.zeros_like(o_pts)
        at_far, energy_far, mix_far = [0.0] * 3, np.zeros(self.mean.shape), np.zeros(self.shape.shape)
        zero_r = jnp.zeros_like(v_use[0]) if n_keep == 0 else None
        for i, x in enumerate(self.nu):
            u = [everywhere(u_raw[i, :, b], mesh) for b in range(3)]
            if use_svd:
                idx_i = idx_i32(i)
                r = combine_basis(r_basis, c_dev, idx_i)
            elif n_keep > 0:
                r = tuple(self._product(b_pts_conj, times(o_pts, u[b]), transb="T") for b in range(3))
            else:
                r = (zero_r, zero_r, zero_r)
            b_ab = self.slope[i] * (2.0 * prep.g_s * prep.q_weight[self.row] / self.n_k / self.volume * self.share[i])
            v, r_bar, e = _backward_masked_program(mesh)(
                v_use, r, self.energy, self._occ_energy, self._empty_mask, self._occ_mask,
                everywhere(x, mesh), everywhere(b_ab, mesh),
            )
            v_bar, e_bar = [a + b for a, b in zip(v_bar, v)], e_bar + e
            if use_svd:
                r_bar_basis = accum_basis(r_bar_basis, r_bar, c_dev, idx_i)
                safe_delete(*r, *r_bar)
            elif n_keep > 0:
                for b in range(3):
                    at_empty = at_empty + times(
                        self._product(r_bar[b] if real_follow else jnp.conj(r_bar[b]), o_pts), u[b])
                    at_occupied = at_occupied + times(
                        self._product(r_bar[b], b_pts, transa="T"), u[b] if real_follow else jnp.conj(u[b]))
                safe_delete(*r, *r_bar)
            # The same for |r_i> at its mean energy.
            f_1, f_2, df_1, df_2 = _weights(self.mean, x)
            f_2_dev = everywhere(f_2[..., None], mesh)
            mix_far += b_ab[:, :, None, None] * f_1
            energy_far += np.einsum("ab,abki->ki", b_ab, self.shape) * df_1
            for a in range(3):
                w_u = sum(b_ab[a, b] * u[b] for b in range(3))
                seen = times(o_pts, w_u)
                energy_far -= 2.0 * df_2 * np.asarray(here(_row_sum_program(mesh)(far_pts_use[a], seen)))
                at_far[a] = at_far[a] - seen * f_2_dev
                at_occupied = at_occupied - times(far_pts_use[a], w_u if real_follow else jnp.conj(w_u)) * f_2_dev
        safe_delete(r_basis, c_dev, zero_r)
        if use_svd:
            get_slice = _get_basis_slice_program(mesh)
            for k in range(n_keep):
                ak = get_slice(r_bar_basis, idx_i32(k))
                at_empty = at_empty + times(self._product(ak if real_follow else jnp.conj(ak), o_pts), q_dev[k])
                at_occupied = at_occupied + times(
                    self._product(ak, b_pts, transa="T"), q_dev[k] if real_follow else jnp.conj(q_dev[k]))
                safe_delete(ak)
        safe_delete(r_bar_basis)
        del q_dev
        basis = prep.meta.mu_basis
        can_pair_waves = bool(
            real_follow
            and spheres.partner is not None
            and len(spheres.k_crys) == 1
            and np.allclose(spheres.k_crys, 0.0, atol=1.0e-12)
        )
        if can_pair_waves:
            from common.fft_helpers import SphereBoxPlan
            pts = np.asarray(basis.packed_indices, np.int32)
            lat_t = tuple(int(n) for n in basis.lattice)
            box = spheres.grid
            if lat_t != spheres.grid and np.any(spheres.live):
                max_g = np.max(np.abs(spheres.g[spheres.live]), axis=0)
                box = tuple(max(int(n), 2 * int(m) + 2) for n, m in zip(spheres.grid, max_g))
            w_plan, w_index = SphereBoxPlan.from_gvecs_with_index(spheres.g, box, spheres.live)
            w_scale = 1.0 / np.sqrt(np.prod(spheres.grid))
            w_unique = False
            if lat_t == box and len(pts) > 0:
                bx, by, bz = box
                flat_pts = ((pts[:, 0] % bx) * by + (pts[:, 1] % by)) * bz + (pts[:, 2] % bz)
                w_unique = (np.unique(flat_pts).size == flat_pts.size)
            w_prog = _from_points_real_gamma_program(mesh, w_plan, lat_t, w_scale, unique_points=w_unique)
            w_args = (everywhere(w_index, mesh), everywhere(pts, mesh), everywhere(spheres.partner, mesh))

        def waves(x):
            if can_pair_waves and not jnp.iscomplexobj(x):
                return w_prog(_to_rows_program(mesh)(x), *w_args)
            x_c = x.astype(jnp.complex128) if not jnp.iscomplexobj(x) else x
            return from_points(_to_rows_program(mesh)(x_c), spheres, basis.packed_indices, basis.lattice, mesh)

        opened, of_occupied = waves(at_empty), waves(at_occupied)
        moved = self._moved if getattr(self, "_moved", None) is not None else self.velocity(occupied.rows)
        self._moved = None
        projector, per_norm = 0.0, energy_far / self.norm
        empty = everywhere((bands.live & (bands.band_indices >= prep.n_occ))[None, :, None] * 1.0, mesh)
        mean_dev = everywhere(self.mean[..., None], mesh)
        per_norm_dev = everywhere(per_norm[..., None], mesh)
        half_per_norm_dev = everywhere((0.5 * per_norm)[..., None], mesh)
        g_axes = []
        for a in range(3):
            if real_follow:
                opened = opened - 1.0j * combine(v_bar[a], moved[a], mesh)
                far_w = 1.0j * waves(at_far[a])
            else:
                opened = opened + combine(v_bar[a], moved[a], mesh, conj=True)
                far_w = waves(at_far[a])
            # What |r_i> has to follow: its own weights, the wings, and its mean energy.
            far = sum(self.far[b] * everywhere(mix_far[a, b][..., None], mesh) for b in range(3))
            far = far + self.outside(far_w) + (
                self.raised[a] - self.far[a] * mean_dev) * per_norm_dev
            slope.pairs.append((replace(occupied, rows=self.far[a]),
                                self.far[a] * half_per_norm_dev))
            of_occupied = of_occupied - combine(overlaps(occupied.rows, moved[a], mesh), far, mesh, conj=True)
            # |r_i> stays orthogonal to the stored bands when they move, and the wings see what this takes from it.
            opened = opened - combine(overlaps(bands.rows, far_w, mesh), self.far[a], mesh, conj=True) * empty
            of_occupied = of_occupied - combine(overlaps(occupied.rows, far_w, mesh), self.far[a], mesh, conj=True)
            if real_follow:
                opened = opened + 1.0j * combine(v_use[a], far, mesh) * empty
                g = far + 1.0j * combine(collectives.transpose_xy(v_bar[a], mesh), bands.rows, mesh)
            else:
                opened = opened - combine(v_use[a], far, mesh, conj=True) * empty
                g = far + combine(collectives.transpose_xy(v_bar[a], mesh), bands.rows, mesh)
            g_axes.append(g)
        cap = _quantize_vnl_stream_cap_bytes(budget_bytes=getattr(prep, "device_budget", None))
        try:
            if type(self).velocity is Cell.velocity and "velocity" not in self.__dict__:
                nb_loc = max(1, int(occupied.rows.shape[1]) // max(1, int(mesh.size)))
                dense_1k = self._can_dense_follow_single_k(nb_loc, spheres.spins)
                delta_occ, proj_dev = vnl_follow_velocity_and_gradient_program(
                    mesh, dense_single_k=dense_1k, cap_bytes=cap)(
                    occupied.rows, g_axes[0], g_axes[1], g_axes[2],
                    field.g, self._k_crys, field.live, field.vnl_pack)
                try:
                    of_occupied = of_occupied + delta_occ
                    projector = np.asarray(here(proj_dev))
                finally:
                    safe_delete(delta_occ)
            else:
                for a in range(3):
                    of_occupied = of_occupied + self.velocity(g_axes[a], axis=a)
                    projector = projector + np.asarray(here(vnl_projector_gradient_streamed_program(
                        mesh, mode="velocity", axis=a, cap_bytes=cap)(
                        occupied.rows, g_axes[a], field.g, self._k_crys, field.live, field.vnl_pack)))
        finally:
            safe_delete(*g_axes)
        slope.projector = slope.projector + projector
        back.open = back.open + opened
        back.final = back.final + of_occupied
        if is_hybrid_occ_prefix(bands, occupied, mesh):
            opened = _add_leading_rows_local_program(mesh)(opened, of_occupied)
        else:
            opened = opened + combine(_select_program(
                mesh, (self.n_k, bands.rows.shape[1], occupied.rows.shape[1]))(), of_occupied, mesh)
        r = overlaps(bands.rows, opened, mesh)
        row_s, col_s = (np.array(here(a)) for a in _band_slopes_parts_program(mesh)(e_bar))
        own = row_s
        occ_slots = bands.slots_of(occupied)
        valid_occ = occ_slots >= 0
        own[:, occ_slots[valid_occ]] -= (col_s + energy_far)[:, valid_occ]
        back.mixing = back.mixing + _energy_diff_program(mesh, "diagonal")(
            r, adjoint_face(r, mesh=mesh), self.energy, everywhere(own, mesh))
