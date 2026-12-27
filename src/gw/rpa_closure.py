"""The closure's part of a many-body force: the program of the closure moments, run backwards.

The scalar changes with the closure moments by ``dE = sum_q sum_kappa Tr[s_kappa dM_kappa]``
(:mod:`gw.rpa_algebra`).  Contracted with the ``s_kappa`` and summed over q, the fields leave tables
on the FFT grid and matrices on the atoms' spheres (:func:`gw.band_tail_fields.pull_block`), so

    L = sum_ik w_ik  { sum_IJ int T_IJ(r) Re g_I^* g_J  +  sum_atoms <psi_ik| Q_atom |psi_ik> } .

This module differentiates L, exactly as the closure is computed: with respect to

* the orbitals: right-hand sides ``R_i`` for the empty part of ``dpsi_i``, and the operator that
  belongs to rotations among the occupied orbitals, ``d/dE_i`` of the same form;
* ``(H - E) psi``, which the closure takes to be zero.  States that do NOT follow the Hamiltonian,
  the external states of a self-energy, see its change through this one;
* the local potential on the grid;
* the positions of the projectors.  The commutator ``[V_NL, F]`` does not vanish, so the closure
  changes when an atom moves even if no orbital does: 1 to 2 % of the RPA force in silicon.

In the atomic matrices one leg of every pair is the varied function.  It lies outside the small
basis made for the matrices themselves, so that leg is kept on all points of the sphere.

:func:`orbital_sets` makes the tables of states that are not bands, for the way forwards.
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

from . import band_tail_fields as btf, band_tail_moments as btm
from .band_tail_crystal import here
from .band_tail_orbitals import _summed
from .rpa_rows import _BY_ROW, _REP, _compiled, _everywhere, _transforms, combine, overlaps


@dataclass
class ClosureStates:
    """The states a closure is taken over."""

    rows: jax.Array                     # (n_k, n, n_G)
    energy: np.ndarray                  # (n_k, n), Ry
    weight: np.ndarray                  # (n_k, n), any sign, everything included
    atoms: btf.Atoms | None             # the spheres with the basis made for these states
    #: Rows of ``(H - E) psi`` and ``(H - E)^2 psi`` where the states are not eigenstates with ``E``.
    extra: tuple | None = None


@dataclass
class ClosureResponse:
    """``dL = sum_i 2 Re <dpsi_i|rhs_i> + sum_ij 2 Re <psi_i|dH|psi_j> <psi_j|slope_i> / 2``
    ``+ sum_i 2 Re <d[(H - E) psi_i]|beside_i> + sum_r potential dV + projector dR``."""

    rhs: jax.Array                      # rows
    slope: jax.Array
    beside: jax.Array
    potential: np.ndarray               # (n_r,)
    projector: np.ndarray               # (n_at, 3), Ry / bohr
    value: float                        # L itself

    def rotation(self, rows, mesh_xy):
        """``chi`` with ``sum_i 2 Re <psi_i|dH|chi_i>`` for rotations among these states."""
        from .band_tail_algebra import _herm_program
        mix = overlaps(rows, self.slope, mesh_xy)                   # <psi_m| dQ/dE |psi_n>
        return 0.5 * combine(_herm_program(mesh_xy)(mix), rows, mesh_xy, conj=True)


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

    def local(rows, extra, second, index, k_crys, energy, weight, ham, table, constant, atoms,
              powers, half, e_ref):
        n_k, n, n_g = rows.shape
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n)
        few = tile_units(16.0 * 4 * btm.N_ORB * n_r, n, balanced=True,
                         cap_bytes=static_cap_bytes(0.15))
        tables = jnp.stack([table, _slope_table(table)])

        to_grid, _ = _transforms(grid)

        def orbitals(c, extra, k, ix, eps):
            def make(c, extra, v_loc, beta):
                projectors = None if beta is None else ham.projectors._replace(beta=beta)
                eta = to_grid(extra, ix)
                return btm.orbital_functions(
                    c[:, None], ix, k, eps, ham._replace(v_loc=v_loc, projectors=projectors),
                    extra=eta), eta
            return jax.vjp(make, c, extra, ham.v_loc,
                           None if atoms is None else ham.projectors.beta)

        def one(carry, args):
            c, more, twice, eps, w, k, ix = args
            (g, eta), back = orbitals(c, more, k, ix, eps)
            zeta = to_grid(twice, ix)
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
            def own(psi, eta, zeta):
                """What a constant field gives these states themselves (:func:`orbital_sets`)."""
                return jnp.sum(w * jnp.sum(jnp.real(jnp.conj(psi) * eta) * constant[0]
                                           + jnp.real(jnp.conj(eta) * zeta) * constant[2]
                                           + (eta.real**2 + eta.imag**2) * constant[1], axis=1))
            psi = g[0][:, 0]
            value = jnp.sum(w * (btm.table_values(table[None], g)[0] + atomic)) - own(
                psi, eta, zeta)
            ct_g = jax.grad(form)(g, tables[0], spread[0])
            ct_psi, ct_eta = jax.grad(own, argnums=(0, 1))(psi, eta, 2.0 * zeta)
            dc, beside, dv, dbeta = back((ct_g.at[0, :, 0].add(-ct_psi), -ct_eta))
            slope = back((jax.grad(form)(g, tables[1], spread[1]), jnp.zeros_like(eta)))[0]
            v_bar, beta_bar = carry[0] + dv, carry[1]
            if atoms is not None:
                beta_bar = beta_bar + dbeta
            # dL = Re sum (dc) dcoeff = 2 Re <dcoeff|R>
            return ((v_bar, beta_bar, b_bar, c_bar, carry[4] + value),
                    tuple(0.5 * jnp.conj(x) for x in (dc, slope, beside)))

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
        total, out = lax.scan(one, zero, (
            batches(rows), batches(extra), batches(second), batches(energy[:, own]),
            batches(weight[:, own]), jnp.repeat(k_crys, m, axis=0), jnp.repeat(index, m, axis=0)))
        return (tuple(x.reshape(n_k, m * few, n_g)[:, :n] for x in out),
                jax.tree.map(lambda a: ordered_psum(jnp.asarray(a), ("x", "y")), total))
    return _compiled(mesh, local, (_BY_ROW, _BY_ROW, _BY_ROW, *([_REP] * 11)),
                     ((_BY_ROW,) * 3, (_REP,) * 5))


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
    """``(dE/dR (n_at, 3), dE/dV (n_r,))`` through the projectors, in WFN order; summed over ranks."""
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
    return (crystal.in_wfn_order(np.asarray(collectives.psum_replicate(force, mesh_xy))),
            _summed(potential, mesh_xy).reshape(-1))


def closure_response(preparation, pull, states: ClosureStates, spheres) -> ClosureResponse:
    """``pull``: four stores ``(n_q, nu, mu)`` of ``s_kappa``, weights of q included."""
    prep, mesh = preparation, preparation.mesh
    crystal, fields, atoms = prep.crystal, prep.potentials, states.atoms
    ham, grid, n_r = crystal.hamiltonian, crystal.grid, int(np.prod(crystal.grid))
    acc = btf.empty_pull_program(
        mesh, n_r, None if atoms is None else tuple(atoms.basis.shape), True)()
    for iq, (f, paired) in enumerate(prep.fields):
        s = _pull_matrices(mesh, paired)(*(x.get_device(iq, iq + 1) for x in pull))
        acc = btf.pull_program(
            mesh, fields.plan, fields.block(paired), paired, atoms is not None, True)(
                acc, collectives.restore_from_host(f), s, fields.waves(iq)[0], atoms)
    table, constant, half = jax.tree.map(here, btf.finish_pull_program(mesh)(acc))
    del acc
    table = btf.fold_constant(table[:1], constant[:1], None, None, ham.g_cart, grid=grid,
                              long_waves=crystal.long_waves)[0][0]
    powers, put = None, partial(_everywhere, mesh=mesh)
    constant_low = btf._low_pass(constant[0], grid, ham.g_cart, crystal.long_waves)
    if atoms is not None:
        share, _, own = crystal.projector_source
        half = _fold_constant_half(half[0], constant[0], btf.Atoms(*map(here, atoms)), ham.g_cart,
                                   n_r, grid=grid, long_waves=crystal.long_waves)
        powers = tuple(put(share.gather([np.real(np.asarray(x)) for x in part]))
                       for part in ([x[3] for x in own], [x[4][:, 0, 0] for x in own]))
        half = put(np.asarray(half))
    rows, (v_bar, beta_bar, b_bar, c_bar, value) = _gradient_program(mesh, grid)(
        states.rows, *_extra_rows(states), *(put(a) for a in (
            spheres.index, spheres.k_crys, states.energy, states.weight)),
        jax.tree.map(lambda a: put(np.asarray(here(a))), ham), put(np.asarray(table)),
        put(np.asarray(constant_low)), atoms, powers, half, put(np.float64(crystal.levels.top_ry)))
    v_bar, projector = np.asarray(here(v_bar)).reshape(-1), np.zeros((0, 3))
    if atoms is not None:
        b_bar, beta_bar = np.array(here(b_bar)), np.asarray(here(beta_bar))
        b_bar[:, :beta_bar.shape[1]] += beta_bar                    # the tables' V_NL psi
        b_bar *= np.asarray(btf._live_points(btf.Atoms(*map(here, atoms))))[:, None]
        projector, more = _projector_part(crystal, jnp.asarray(b_bar), here(c_bar), mesh)
        v_bar = v_bar + more
    return ClosureResponse(*rows, v_bar, projector, float(here(value)))


def _extra_rows(states: ClosureStates) -> tuple:
    zero = jnp.zeros_like(states.rows)
    return (zero, zero) if states.extra is None else states.extra


@lru_cache(maxsize=4)
def _pull_matrices(mesh, real: bool):
    from jax.sharding import NamedSharding

    def stack(*parts):
        x = jnp.concatenate(parts)
        return jnp.real(x) if real else x + 0j
    return jax.jit(stack, out_shardings=NamedSharding(mesh, P(None, "x", "y")))


@partial(jax.jit, static_argnames=("n_r", "grid", "long_waves"))
def _fold_constant_half(half, constant, atoms, g_cart, n_r, *, grid, long_waves):
    """:func:`gw.band_tail_fields.fold_constant` for matrices with the left leg on all points."""
    live = btf._live_points(atoms) * 1.0
    a = n_r * btf._low_pass(constant, grid, g_cart, long_waves)[:, atoms.index] * live
    one = jnp.sum(atoms.basis, axis=1)
    return half + 0.5 * (
        a[..., None] * one[None, :, None, :]
        + live[None, ..., None] * jnp.einsum("kas,asr->kar", a, atoms.basis)[:, :, None, :])


# ---------------------------------------------------------------------------
# Tables of states that are not bands
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _table_program(mesh, grid):
    from lxkit import ordered_psum
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(grid))

    def local(rows, extra, second, index, k_crys, energy, weights, ham, at):
        n_k, n, n_g = rows.shape
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n)
        few = tile_units(16.0 * 2 * btm.N_ORB * n_r, n, balanced=True,
                         cap_bytes=static_cap_bytes(0.15))
        to_grid, _ = _transforms(grid)

        def one(carry, args):
            c, more, twice, eps, w, k, ix = args
            eta, zeta = to_grid(more, ix), to_grid(twice, ix)
            g = btm.orbital_functions(c[:, None], ix, k, eps, ham, extra=eta)
            theta, _ = btm.add_tables(carry[0], jnp.zeros(w.shape[1]), g, w.T)
            own = carry[1] + jnp.stack([w.T @ x for x in (
                jnp.real(jnp.conj(g[0][:, 0]) * eta), eta.real**2 + eta.imag**2,
                jnp.real(jnp.conj(eta) * zeta))], axis=1)
            on = None if at is None else jnp.stack([g[0], btm.remainder(g)])[:, :, 0][..., at]
            return (theta, own), None if at is None else jnp.moveaxis(on, 1, 0)

        def batches(a):
            a = jnp.pad(a, [(0, 0), (0, -n % few)] + [(0, 0)] * (a.ndim - 2))
            return a.reshape(-1, few, *a.shape[2:])
        m = -(-n // few)
        n_set = weights.shape[2]
        zero = jnp.zeros((n_set, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros((n_set, 3, n_r))
        tables, on = lax.scan(one, zero, (
            batches(rows), batches(extra), batches(second), batches(energy[:, own]),
            batches(weights[:, own]), jnp.repeat(k_crys, m, axis=0),
            jnp.repeat(index, m, axis=0)))
        if at is not None:                                          # (own state, k, 2, atom, point)
            on = on.reshape(n_k, m * few, *on.shape[2:])[:, :n]
            on = lax.all_gather(jnp.moveaxis(on, 1, 0), ("x", "y"), axis=0, tiled=True)
        return tuple(ordered_psum(x, ("x", "y")) for x in tables), on
    return _compiled(mesh, local, (_BY_ROW, _BY_ROW, _BY_ROW, *([_REP] * 6)),
                     ((_REP, _REP), _REP))


def orbital_sets(preparation, states: ClosureStates, weights, spheres, *, unit: float) -> tuple:
    """``(Atoms, [OrbitalSet])`` for ``weights`` ``(set, n_k, n)``, none negative.

    As :func:`gw.band_tail_crystal.build_crystal` does for occupied bands; ``states.weight`` and
    ``states.atoms`` are not read.  ``unit`` (Ry) is the edge of these states' transitions.

    A constant field has no commutator with ``H``, and what the tables give for one is taken out
    (:func:`gw.band_tail_fields.constant_field_rows`).  States that are not eigenstates with the
    energy ``E`` they are read at keep their own part of it, ``(H - E) psi``: that part stays.
    """
    from .band_tail_crystal import _KERNEL_TOL, _largest, everywhere
    prep, mesh = preparation, preparation.mesh
    crystal, put = prep.crystal, partial(_everywhere, mesh=preparation.mesh)
    grid, ham, levels = crystal.grid, crystal.hamiltonian, crystal.levels
    n_k, n = states.energy.shape
    at = None if crystal.projector_source is None else put(np.asarray(here(ham.projectors.index)))
    (theta, own_constant), on = _table_program(mesh, grid)(
        states.rows, *_extra_rows(states), *(put(a) for a in (
            spheres.index, spheres.k_crys, states.energy, np.moveaxis(np.asarray(weights), 0, 2))),
        jax.tree.map(lambda a: put(np.asarray(here(a))), ham), at)
    theta, atoms, kernels = here(theta), None, [None] * len(weights)
    if at is not None:
        share, _, own = crystal.projector_source
        on = np.asarray(here(on))                                   # (n, k, 2, atom, point)
        u = [np.moveaxis(on[:, :, :, a or 0], 2, 0).transpose(0, 2, 1, 3).reshape(
            2, n_k * n, 1, -1) for a in share.own]
        flat = np.asarray(weights).reshape(len(weights), -1)
        some = flat.sum(axis=1) > 0.0                               # a set may be empty
        basis, found, _, left_out = btm.sphere_kernels(
            (spheres.k_crys, np.repeat(np.arange(n_k), n), states.energy.reshape(-1), u), own,
            n_atoms=share.n_atoms, n_r=int(np.prod(grid)), e_ref=levels.top_ry,
            weights=flat[some], n_s=len(own[0][1]), unit=unit, tol=_KERNEL_TOL,
            reduce=lambda x, _op: _largest(x), gather=share.gather)
        kernels = np.zeros((len(weights), *found.shape[1:]))
        kernels[some] = found
        if not left_out <= 10.0 * _KERNEL_TOL:
            raise ValueError(
                f"GATE sigma_density_orbitals: got: {left_out:.1e} of the external states' weight on "
                f"a projector sphere left out; want: below {10.0 * _KERNEL_TOL:g}; why: the local "
                "basis is too small for them; fix: fewer external states.")
        atoms = btf.Atoms(*(jnp.asarray(x) for x in (basis.index, basis.position, basis.basis)),
                          jnp.asarray(here(ham.projectors.cover)))
    out, g_cart = [], jnp.asarray(ham.g_cart)
    for t, k, mine in zip(theta, kernels, here(own_constant)):
        k = None if k is None else jnp.asarray(k)
        constant = btf.constant_field_rows(
            t, k, atoms, g_cart, grid=grid, long_waves=crystal.long_waves) - btf._low_pass(
                mine, grid, g_cart, crystal.long_waves)
        out.append(btf.OrbitalSet(*jax.tree.map(lambda x: everywhere(x, mesh), (t, constant, k))))
    return jax.tree.map(lambda x: everywhere(x, mesh), atoms), out


def moments_of_sets(preparation, atoms, sets) -> object:
    """Closure moments of :func:`orbital_sets`: a store, row ``(4 set + kappa) n_q + iq``."""
    prep, mesh, fields = preparation, preparation.mesh, preparation.potentials
    store = prep.store(4 * len(sets) * prep.n_q)
    for iq, (f, paired) in enumerate(prep.fields):
        m = btf.moment_program(
            mesh, fields.plan, fields.block(paired), paired, len(sets), atoms is not None)(
                collectives.restore_from_host(f), fields.waves(iq)[0], tuple(sets), atoms)
        prep.put_moments(store, iq, m)
    return store
