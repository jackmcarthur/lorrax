"""The closure's part of the RPA force: the program of the closure moments, run backwards.

The energy changes with the closure moments by ``dE = sum_q sum_kappa Tr[s_kappa dM_kappa]``
(:mod:`gw.rpa_algebra`).  Contracted with the ``s_kappa`` and summed over q, the fields leave tables
on the FFT grid and matrices on the atoms' spheres (:func:`gw.band_tail_fields.pull_block`), so

    L = (1/N_k) sum_ik f_ik  { sum_IJ int T_IJ(r) Re g_I^* g_J  +  sum_atoms <psi_ik| Q_atom |psi_ik> } .

This module differentiates L, exactly as the closure is computed: with respect to

* the orbitals: right-hand sides ``R_i`` for the empty part of ``dpsi_i``, and the operator that
  belongs to rotations among the occupied orbitals, ``d/dE_i`` of the same form;
* the local potential on the grid;
* the positions of the projectors.  The commutator ``[V_NL, F]`` does not vanish, so the closure
  changes when an atom moves even if no orbital does: 1 to 2 % of the force in silicon.

In the atomic matrices one leg of every pair is the varied function.  It lies outside the small
basis made for the matrices themselves, so that leg is kept on all points of the sphere.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import PartitionSpec as P

from common import collectives

from . import band_tail as bt, band_tail_fields as btf, band_tail_moments as btm
from .band_tail_crystal import here
from .band_tail_orbitals import _summed
from .rpa_rows import _BY_ROW, _REP, _compiled, _everywhere, combine, overlaps


@dataclass
class ClosureResponse:
    """``dL = sum_i 2 Re <dpsi_i|rhs_i> + 2 Re <psi_i|dH|chi_i> + sum_r potential dV + projector dR``."""

    rhs: jax.Array                      # rows of the occupied orbitals
    chi: jax.Array
    potential: np.ndarray               # (n_r,)
    projector: np.ndarray               # (n_at, 3), Ry / bohr
    value: float                        # L itself


def _powers(d):
    """``D_(kappa, m)`` ``(6, 3, i)`` as ``(kappa, m, 3, i)``, both counted from 0."""
    out = jnp.zeros((3, 3, *d.shape[1:]))
    for n, (kappa, m) in enumerate(btm._POWERS):
        out = out.at[kappa - 1, m - 1].set(d[n])
    return out


def _energy_slope(d):
    """The coefficients of ``dL/dE_i``: those of the second moment with the matrix of the third.

    ``(H - E)`` enters the commutator form only in ``<c|H - E|c>``.
    """
    second = btm._POWERS.index((2, 1)), btm._POWERS.index((2, 2))
    third = btm._POWERS.index((3, 1)), btm._POWERS.index((3, 2))
    return jnp.zeros_like(d).at[jnp.asarray(third)].set(-d[jnp.asarray(second)])


def _slope_table(table):
    """``dT/dE``: the functions 5 .. 8 and 15 contain ``H - E`` once."""
    out = jnp.zeros_like(table).at[:, 0].set(-0.5 * table[:, 15]).at[:, 1].set(-table[:, 5])
    return out.at[:, 2:5].set(-table[:, 6:9])


def _atom_action(phi, d, d_slope, weight, b, c, half, basis):
    """One atom.  ``phi`` ``(2, i, s)`` are the orbitals and their remainders on its sphere.

    Returns ``Q phi`` for ``d`` and ``d_slope`` ``(2, 2, i, s)``, the values ``(i,)``, the cotangent
    of ``b`` ``(x, s)`` and that of the block ``<beta|h_0|beta>`` before the couplings.
    """
    left = phi[:, :, None] * b                                      # (2, i, x, s)
    small = left @ basis                                            # (2, i, x, q)
    cw = jnp.einsum("mxy,uiyq->muixq", c, small)

    def act(dd):
        p = _powers(dd)                                             # (kappa, m, 3, i)
        u0 = (jnp.einsum("kmi,mixq->kixq", p[:, :, 0], cw[:, 0])
              + jnp.einsum("kmi,mixq->kixq", p[:, :, 1], cw[:, 1]))
        u1 = (jnp.einsum("kmi,mixq->kixq", p[:, :, 1], cw[:, 0])
              + jnp.einsum("kmi,mixq->kixq", p[:, :, 2], cw[:, 1]))
        return jnp.stack([jnp.einsum("kixq,ksq->ixs", u, half) for u in (u0, u1)])
    z = act(d)
    value = jnp.sum(jnp.real(jnp.conj(left) * z), axis=(0, 2, 3))
    b_bar = 2.0 * jnp.real(jnp.einsum("i,uis,uixs->xs", weight, jnp.conj(phi), z))
    n_beta = b.shape[0] // 3
    third = jnp.einsum("iyq,sq->iys", small[0, :, :n_beta], half[2])
    c_bar = jnp.real(jnp.einsum("i,ixs,iys->xy", weight, jnp.conj(left[0, :, :n_beta]), third))
    slope = act(d_slope)
    q_phi = jnp.stack([jnp.sum(x * b, axis=2) for x in (z, slope)])
    return q_phi, value, b_bar, c_bar


@lru_cache(maxsize=4)
def _gradient_program(mesh, grid):
    from lxkit import ordered_psum
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(grid))

    def local(rows, index, k_crys, energy, weight, ham, table, atoms, powers, half, e_ref):
        n_k, n, n_g = rows.shape
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n)
        few = tile_units(16.0 * 4 * btm.N_ORB * n_r, n, balanced=True,
                         cap_bytes=static_cap_bytes(0.15))
        tables = jnp.stack([table, _slope_table(table)])

        def orbitals(c, k, ix, eps):
            def make(c, v_loc, beta):
                projectors = None if beta is None else ham.projectors._replace(beta=beta)
                return btm.orbital_functions(
                    c[:, None], ix, k, eps, ham._replace(v_loc=v_loc, projectors=projectors))
            return jax.vjp(make, c, ham.v_loc, None if atoms is None else ham.projectors.beta)

        def one(carry, args):
            c, eps, w, k, ix = args
            g, back = orbitals(c, k, ix, eps)
            spread = jnp.zeros((2, 2, few, 1, n_r), g.dtype)
            atomic, b_bar, c_bar = 0.0, carry[2], carry[3]
            if atoms is not None:
                d = btm._pair_coefficients(e_ref - eps)
                phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", atoms.position, k))
                phi = jnp.stack([g[0], btm.remainder(g)])[:, :, 0][..., atoms.index] * phase
                q_phi, atomic, db, dc = lax.map(
                    lambda x: _atom_action(x[0], d, _energy_slope(d), w, *x[1:]),
                    (jnp.moveaxis(phi, 2, 0), *powers, jnp.moveaxis(half, 1, 0), atoms.basis))
                q_phi = jnp.moveaxis(q_phi, 0, 3) * jnp.conj(phase) / n_r**2    # (2, 2, i, a, s)
                spread = btm.spread(q_phi, atoms.cover)[:, :, :, None]
                atomic = jnp.sum(atomic, axis=0) / n_r**2
                b_bar, c_bar = b_bar + db / n_r**2, c_bar + dc / n_r**2

            def form(g, t, x):
                """A real function whose derivative is that of table ``t`` plus the atoms' ``x``."""
                linear = 2.0 * jnp.sum(jnp.real(
                    jnp.conj(g[0]) * x[0] + jnp.conj(btm.remainder(g)) * x[1]), axis=(1, 2))
                return jnp.sum(w * (btm.table_values(t[None], g)[0] + linear))
            value = jnp.sum(w * (btm.table_values(table[None], g)[0] + atomic))
            dc, dv, dbeta = back(jax.grad(form)(g, tables[0], spread[0]))
            slope, _, _ = back(jax.grad(form)(g, tables[1], spread[1]))
            v_bar, beta_bar = carry[0] + dv, carry[1]
            if atoms is not None:
                beta_bar = beta_bar + dbeta
            # dL = Re sum (dc) dcoeff = 2 Re <dcoeff|R>
            return ((v_bar, beta_bar, b_bar, c_bar, carry[4] + value),
                    (0.5 * jnp.conj(dc), 0.5 * jnp.conj(slope)))

        def batches(a, axis=1):
            pad = [(0, 0)] * a.ndim
            pad[axis] = (0, -n % few)
            a = jnp.pad(a, pad)
            return a.reshape(n_k * (a.shape[1] // few), few, *a.shape[2:])
        m = -(-n // few)
        zero = (jnp.zeros(ham.v_loc.shape),
                0.0 if atoms is None else jnp.zeros_like(ham.projectors.beta),
                0.0 if atoms is None else jnp.zeros_like(powers[0]),
                0.0 if atoms is None else jnp.zeros((
                    powers[0].shape[0], *(powers[0].shape[1] // 3,) * 2)), 0.0)
        total, (rhs, slope) = lax.scan(one, zero, (
            batches(rows), batches(energy[:, own]), batches(weight[:, own]),
            jnp.repeat(k_crys, m, axis=0), jnp.repeat(index, m, axis=0)))
        rhs, slope = (x.reshape(n_k, m * few, n_g)[:, :n] for x in (rhs, slope))
        return rhs, slope, jax.tree.map(
            lambda a: ordered_psum(jnp.asarray(a), ("x", "y")), total)
    rep = _REP
    return _compiled(mesh, local, (_BY_ROW, *([rep] * 10)),
                     (_BY_ROW, _BY_ROW, (rep, rep, rep, rep, rep)))


@partial(jax.jit, static_argnames=("grid",))
def _projector_step(z, cells, momentum, t, v_loc, index, b_bar, g1_bar, *, grid):
    """One atom: ``dE/dR (3,)`` and ``dE/dV (grid)`` from the cotangents of its functions.

    The projectors move as ``z(G) -> z(G) exp(-i G dR)``; ``g1`` is ``<beta|h_0|beta>``.
    """
    def functions(z, v_loc):
        b, first = btm._power_step(z, cells, t, v_loc, index, grid=grid)
        return jnp.real(b), jnp.real(jnp.conj(z) @ first.T)
    _, back = jax.vjp(functions, z, v_loc)
    z_bar, v_bar = back((b_bar, g1_bar))
    return jnp.stack([jnp.sum(jnp.real(z_bar * (-1j * momentum[:, a]) * z)) for a in range(3)]), v_bar


def _projector_part(crystal, b_bar, c_bar, mesh_xy) -> tuple:
    """``(dE/dR (n_at, 3), dE/dV (n_r,))`` through the projectors, own atoms first, then summed."""
    share, rows, own = crystal.projector_source
    ham, grid = crystal.hamiltonian, crystal.grid
    v0 = jnp.asarray(ham.v_loc) - crystal.levels.top_ry
    t = jnp.sum(jnp.asarray(ham.g_cart) ** 2, axis=0).reshape(grid)
    cells = jnp.asarray(np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid), jnp.int32)
    momentum = jnp.asarray(rows.g @ np.asarray(ham.cart))
    force, potential = np.zeros((share.n_atoms, 3)), jnp.zeros(grid)
    for a, index, *_ in own:
        z, coupling = rows.atom(a)
        e = np.real(np.asarray(coupling)[0, 0])
        n_beta = z.shape[0]
        g1_bar = e @ np.asarray(c_bar[a or 0]) @ e
        df, dv = _projector_step(z, cells, momentum, t, v0, jnp.asarray(index),
                                 b_bar[a or 0].reshape(3, n_beta, -1), jnp.asarray(g1_bar),
                                 grid=grid)
        if a is not None:                                           # a repeat is not counted
            force[a] += np.asarray(df)
            potential = potential + dv
    return (np.asarray(collectives.psum_replicate(force, mesh_xy)),
            _summed(potential, mesh_xy).reshape(-1))


def closure_response(energy, occupied, spheres, mesh_xy, *, lap=None) -> ClosureResponse:
    """``energy`` a :class:`gw.rpa_energy.RpaEnergy` with its derivative weights, ``occupied`` the
    :class:`gw.rpa_rows.Orbitals` the result refers to."""
    lap = lap or bt.Laps({})
    crystal, fields, levels = energy.crystal, energy.potentials, energy.levels
    atoms, ham, grid, n_r = crystal.atoms, crystal.hamiltonian, crystal.grid, int(
        np.prod(crystal.grid))
    acc = btf.empty_pull_program(
        mesh_xy, n_r, None if atoms is None else tuple(atoms.basis.shape), True)()
    for iq, (f, paired) in enumerate(energy.fields):
        i, pull = energy.pull[iq]
        s = bt._weighted_program(mesh_xy, paired)(pull, np.int32(i), np.float64(1.0))
        acc = btf.pull_program(
            mesh_xy, fields.plan, fields.block(paired), paired, atoms is not None, True)(
                acc, collectives.restore_from_host(f), s, fields.waves(iq)[0], atoms)
    lap("closure: tables", acc)
    table, constant, half = jax.tree.map(here, btf.finish_pull_program(mesh_xy)(acc))
    del acc
    table = btf.fold_constant(table[:1], constant[:1], None, None, ham.g_cart, grid=grid,
                              long_waves=crystal.long_waves)[0][0]
    powers = None
    if atoms is not None:
        share, rows, own = crystal.projector_source
        local = btf.Atoms(*map(here, atoms))
        half = _fold_constant_half(half[0], constant[0], local, ham.g_cart, n_r, grid=grid,
                                   long_waves=crystal.long_waves)
        powers = tuple(_everywhere(share.gather([np.real(np.asarray(x)) for x in part]), mesh_xy)
                       for part in ([x[3] for x in own], [x[4][:, 0, 0] for x in own]))
        half = _everywhere(np.asarray(half), mesh_xy)
    put = partial(_everywhere, mesh=mesh_xy)
    n, n_k = occupied.rows.shape[1], len(levels.energy)
    weight = np.zeros((n_k, n))
    m = min(n, levels.occupation.shape[1])
    weight[:, :m] = levels.occupation[:, :m] / n_k
    ham_everywhere = jax.tree.map(lambda a: put(np.asarray(here(a))), ham)
    rhs, slope, (v_bar, beta_bar, b_bar, c_bar, value) = _gradient_program(mesh_xy, grid)(
        occupied.rows, *(put(a) for a in (spheres.index, spheres.k_crys, occupied.energy,
                                          weight * occupied.live)),
        ham_everywhere, put(np.asarray(table)), atoms, powers, half,
        put(np.float64(levels.top_ry)))
    lap("closure: orbitals", rhs)
    v_bar, projector = np.asarray(here(v_bar)).reshape(-1), np.zeros((0, 3))
    if atoms is not None:
        b_bar = np.array(here(b_bar))
        beta_bar = np.asarray(here(beta_bar))
        b_bar[:, :beta_bar.shape[1]] += beta_bar                    # the tables' V_NL psi
        b_bar *= np.asarray(btf._live_points(btf.Atoms(*map(here, atoms))))[:, None]
        projector, more = _projector_part(crystal, jnp.asarray(b_bar), here(c_bar), mesh_xy)
        v_bar = v_bar + more
        lap("closure: projectors")
    mix = overlaps(occupied.rows, slope, mesh_xy)                   # <psi_m| dQ/dE |psi_n>
    from .band_tail_algebra import _herm_program
    chi = 0.5 * combine(_herm_program(mesh_xy)(mix), occupied.rows, mesh_xy, conj=True)
    return ClosureResponse(rhs, chi, v_bar, projector, float(here(value)))


@partial(jax.jit, static_argnames=("n_r", "grid", "long_waves"))
def _fold_constant_half(half, constant, atoms, g_cart, n_r, *, grid, long_waves):
    """:func:`gw.band_tail_fields.fold_constant` for matrices with the left leg on all points."""
    live = btf._live_points(atoms) * 1.0
    a = n_r * btf._low_pass(constant, grid, g_cart, long_waves)[:, atoms.index] * live
    one = jnp.sum(atoms.basis, axis=1)
    return half + 0.5 * (
        a[..., None] * one[None, :, None, :]
        + live[None, ..., None] * jnp.einsum("kas,asr->kar", a, atoms.basis)[:, :, None, :])
