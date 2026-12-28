"""The omitted bands: how an energy changes with the closure moments' own ingredients.

``dE = sum_q sum_kappa Tr[s_kappa dM_kappa]``.  Contracted with the ``s_kappa`` and summed over q, the fields
leave one table on the FFT grid (:func:`gw.band_tail_fields.pull_program`) and matrices on the atoms' spheres, so

    E = sum_n w_n value(psi_n, e_n; V, projectors),

``value`` being LorraX's functions of one orbital (:func:`gw.band_tail_moments.orbital_functions`,
:func:`~gw.band_tail_moments.table_values`, the projector powers).  JAX differentiates them:

* with respect to the orbital: ``dE = sum_n 2 Re <dn|open_n>``;
* the same again with respect to ``e_n``, which is what rotations among the outer states need.  ``M_1`` and
  ``M_2`` do not depend on it and ``M_3`` is linear, so the slope is exact between any two of them;
* with respect to the potential and to the projectors.  ``[V_NL, F]`` does not vanish: the closure changes
  when an atom moves even if no orbital does, 1 to 2 % of the RPA force in silicon.

**Atoms.**  The moments need the matrices only in a small basis, the products of occupied orbitals with
projector functions.  A varied orbital, a moved projector or a changed potential is not in it, and large terms
cancel between them.  So the varied leg keeps every point of the sphere (:func:`_half_program`), ``(n_s, 3, r)``
per atom, for as many atoms at a time as the memory takes.

Reverse mode needs transforms that stay in XLA: the full box does on NVIDIA devices, not on AMD ones.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding

from common import collectives

from .. import band_tail_algebra as algebra, band_tail_fields as btf, band_tail_moments as btm
from ..band_tail_crystal import _ProjectorRows, _Share, everywhere, here
from ..band_tail_fields import _apply_face_to_wave_rows, _padded, _wave_chunks
from .planewaves import FACE, REP, ROWS, Orbitals, _compiled

#: Share of the device budget the matrices with one leg on all points may take, on their way as well.
_HALF_SHARE = 0.2
#: The same for the functions on the atoms' spheres that make them.
_SPHERE_SHARE = 0.05
#: The same for the products of the fields with the pulls, kept for all groups of atoms.
_TURNED_SHARE = 0.15
#: Largest relative difference of the two ways to the closure's value.
_VALUE_ERROR = 1.0e-2


@lru_cache(maxsize=4)
def _turned_program(mesh, paired: bool):
    """``F`` and ``y_kappa = s_kappa^* F``, powers 1 .. 3, as rows ``(4, nu, n_G)``; real ones if ``paired``."""
    p = int(mesh.shape["x"])

    def local(field, s):
        f, s = field[0], s if paired else jnp.conj(s)
        f = btf.real_rows(f) if paired and jnp.iscomplexobj(f) else f
        n, n_g = f.shape
        width, starts = _wave_chunks(n_g, (8.0 if paired else 16.0) * p * n * 4)
        s = jnp.transpose(s.reshape(3, p, n, p * n), (1, 0, 2, 3)).reshape(3 * p * n, p * n)
        y = _apply_face_to_wave_rows(s, _padded(f, width), starts, width, p).reshape(3, n, -1)
        return jnp.concatenate([f[None], y[..., :n_g]])
    return _compiled(mesh, local, (ROWS, FACE), ROWS)


@lru_cache(maxsize=4)
def _half_program(mesh, plan, block: int, many: int, paired: bool):
    """Add one q to ``half[atom, s, kappa, r] = Re sum_nu y_kappa(s)^* [basis^T F_nu](r)``.

    As :func:`gw.band_tail_fields.pull_block` for its atomic part, without the basis on the first leg.  ``block``
    functions per transform; ``many`` such blocks are the inner dimension of the products, which would pass over all
    of ``half`` for a few functions otherwise.
    """
    rows = (2 if paired else 1) * block

    def local(half, fields, waves, atoms):
        fields = jnp.pad(fields, ((0, 0), (0, max(rows - fields.shape[1], 0)), (0, 0)))
        n, live = fields.shape[1], jnp.any(atoms.basis != 0.0, axis=2)

        def on_atoms(start):                                        # the last tile starts early, repeats left out
            first = jnp.minimum(start, n - rows)
            new = (first + jnp.arange(rows) >= start)[:, None]
            x = lax.dynamic_slice_in_dim(fields, first, rows, axis=1) * new
            on = plan.to_rbox(btf._pair_real(x, waves.partner) if paired else x, waves.index, norm="forward",
                              compact_index=True).reshape(4, block, -1)[..., atoms.index]
            on = on * live if waves.phase is None else on * (waves.phase * live)
            return jnp.concatenate([on.real, on.imag], axis=1)

        def one(half, starts):
            on = jnp.moveaxis(lax.map(on_atoms, starts), 0, 1).reshape(4, -1, *live.shape)
            c = jnp.einsum("bas,asr->bar", on[0], atoms.basis)
            return half + jnp.einsum("kbas,bar->askr", on[1:], c), None
        starts = jnp.arange(0, -(-n // (many * rows)) * many * rows, rows).reshape(-1, many)
        return lax.scan(one, half[0], starts, unroll=1)[0][None]
    return _compiled(mesh, local, (btf._ACC, ROWS, REP, REP), btf._ACC, donate_argnums=(0,))


@lru_cache(maxsize=2)
def _summed_half_program(mesh, grid):
    """The halves of all ranks, with the part of a constant field (:func:`gw.band_tail_fields.fold_constant`)."""
    from lxkit import ordered_psum
    n_r = int(np.prod(grid))

    def local(half, constant, atoms, g_cart, long_waves):
        live = jnp.any(atoms.basis != 0.0, axis=2) * 1.0
        a = n_r * btf._low_pass(constant, grid, g_cart, long_waves)[:, atoms.index] * live
        a, one = jnp.moveaxis(a, 0, 2), jnp.sum(atoms.basis, axis=1)    # (atom, s, kappa)
        return ordered_psum(half[0], ("x", "y")) + 0.5 * (
            a[..., None] * one[:, None, None]
            + live[..., None, None] * jnp.einsum("ask,asr->akr", a, atoms.basis)[:, None])
    return _compiled(mesh, local, (btf._ACC, *([REP] * 4)), REP)


def _real_coupling(c):
    """``C`` ``(3, s, t, x, y)`` between real numbers: ``Re sum conj(f_s) C_st g_t = sum f_P C'_PQ g_Q``.

    ``P`` runs over the real parts of all components, then the imaginary ones.  Without spin ``C`` is real and both
    parts have the same: ``(3, 1, 1, x, y)``.
    """
    if c.shape[1] == 1:
        return c.real
    return jnp.concatenate([jnp.concatenate([c.real, -c.imag], axis=2),
                            jnp.concatenate([c.imag, c.real], axis=2)], axis=1)


def _atom_value(phi, right, b, c, half, d):
    """The nonlocal part of ``value`` of a few orbitals from one atom ``(n,)``.

    ``phi`` ``(p, 2, n, s)``: real and imaginary part (``p``) of all components of the orbital and of the remainder
    ``(H - e) psi`` on its sphere; ``b`` ``(x, s)`` and ``c`` (:func:`_real_coupling`) the projector powers; ``right``
    ``(p, 2, n, x, r)``: ``phi b`` in the basis, held fixed; ``half`` ``(s, 3, r)``; ``d``
    :func:`gw.band_tail_moments._pair_coefficients`.  Both legs are the same, so changes of the first one count twice.
    """
    def twice(x):
        return 2.0 * x - lax.stop_gradient(x)
    turned = jnp.einsum("mPQxy,qQunyr->qPmunxr", c, right.reshape(-1, c.shape[2], *right.shape[1:]))
    turned = turned.reshape(-1, *turned.shape[2:])
    left = jnp.einsum("puns,xs->punxs", twice(phi), b) + jnp.einsum(
        "puns,xs->punxs", lax.stop_gradient(phi), twice(b) - b)     # added before the one large product
    form = jnp.einsum("punxkr,pmvnxr->kmuvn", jnp.einsum("punxs,skr->punxkr", left, half), turned)
    return sum(d[i, 0] * f[0, 0] + d[i, 1] * (f[0, 1] + f[1, 0]) + d[i, 2] * f[1, 1]
               for i, f in enumerate(form[k - 1, m - 1] for k, m in btm._POWERS))


@lru_cache(maxsize=2)
def _closure_program(mesh, grid):
    from lxkit import ordered_psum
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(grid))

    def local(rows, index, k_crys, energy, weight, ham, table, half, atoms, b, c, e_ref):
        (n_k, n, n_g), spins = rows.shape, ham.projectors.coupling.shape[1]
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n)
        # The functions of one orbital, their derivatives and the slope of those.
        few = tile_units(16.0 * 20 * btm.N_ORB * spins * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.25))

        def one(total, args):
            coeff, e, w, k, ix = args
            phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", atoms.position, k))

            def functions(coeff, e, v, beta):
                g = btm.orbital_functions(coeff.reshape(len(coeff), spins, -1), ix, k, e, ham._replace(
                    v_scf=v, projectors=replace(ham.projectors, beta=beta)))
                phi = jnp.stack([g[0], btm.remainder(g)])[..., atoms.index] * phase
                phi = jnp.concatenate([phi.real, phi.imag], axis=2)
                return g, jnp.transpose(phi, (3, 2, 0, 1, 4))       # (atom, p, 2, n, s)

            def value(coeff, e, v, beta, b, c, right):
                g, phi = functions(coeff, e, v, beta)
                d = btm._pair_coefficients(e_ref - e)
                # Backwards the products are kept, the matrices ``half`` are not copied.
                on_atoms = lax.map(jax.checkpoint(
                    lambda x: _atom_value(*x, d), policy=jax.checkpoint_policies.dots_saveable),
                    (phi, right, b, c, half))
                return jnp.sum(w * (btm.table_values(table[None], g)[0]
                                    + jnp.sum(on_atoms, axis=0) / n_r**2))

            def gradient(e):
                phi = functions(coeff, e, ham.v_scf, ham.projectors.beta)[1]
                right = lax.map(lambda x: jnp.einsum("puns,xs,sr->punxr", *x), (phi, b, atoms.basis))
                return jax.value_and_grad(value, argnums=(0, 2, 3, 4, 5))(
                    coeff, e, ham.v_scf, ham.projectors.beta, b, c, right)
            (own_value, (first, *parts)), (_, (slope, *_)) = jax.jvp(gradient, (e,), (jnp.ones_like(e),))
            # df = Re sum(first dcoeff) = 2 Re <dcoeff|open>
            return (jax.tree.map(jnp.add, total, (*parts, own_value)),
                    (0.5 * jnp.conj(first), 0.5 * jnp.conj(slope)))

        def batches(a):
            a = jnp.pad(a, [(0, 0), (0, -n % few)] + [(0, 0)] * (a.ndim - 2))
            return a.reshape(-1, few, *a.shape[2:])
        m = -(-n // few)
        zero = (*(jnp.zeros_like(x) for x in (ham.v_scf, ham.projectors.beta, b, c)), 0.0)
        parts, out = lax.scan(one, zero, (
            batches(rows), batches(energy[:, own]), batches(weight[:, own]),
            jnp.repeat(k_crys, m, axis=0), jnp.repeat(index, m, axis=0)), unroll=1)
        return (tuple(x.reshape(n_k, m * few, n_g)[:, :n] for x in out),
                jax.tree.map(lambda a: ordered_psum(a, ("x", "y")), parts))
    return _compiled(mesh, local, (ROWS, *([REP] * 11)), ((ROWS, ROWS), (REP,) * 5))


@lru_cache(maxsize=2)
def _powers_program(grid):
    """``(b, c)`` of one atom, real, from its projectors in plane waves and the potential."""
    step = btm._power_step_program(grid, pair_real=False, with_coupling=True)

    def powers(z, v, cells, t, index, count, coupling):
        b, c = step(z[None], z[None], cells, cells, t, v, index[None], count[None], coupling[None])
        return b[0].real, _real_coupling(c[0])

    @jax.jit
    def backward(z, v, b_bar, c_bar, momentum, *args):
        """``(dE/dR (3,), dE/dV (grid))``: the projectors move as ``z(G) -> z(G) exp(-i G dR)``."""
        _, back = jax.vjp(lambda z, v: powers(z, v, *args), z, v)
        z_bar, v_bar = back((b_bar, c_bar))
        return jnp.sum(z_bar[..., None] * (-1j * momentum) * z[..., None], axis=(0, 1)).real, v_bar
    return jax.jit(powers), backward


class Closure:
    """The closure of one ground state, run backwards for one set of outer states at a time."""

    def __init__(self, prep, setup, spheres):
        self.prep, crystal, mesh = prep, prep.crystal, prep.mesh
        self.crystal, ham = crystal, crystal.hamiltonian
        grid, put = crystal.grid, lambda a: everywhere(np.asarray(a), mesh)
        flat = np.ravel_multi_index(tuple(np.moveaxis(spheres.g % np.asarray(grid), -1, 0)), grid)
        pads = int(np.prod(grid)) + np.arange(flat.shape[1])
        self.index = put(np.where(spheres.live, flat, pads).astype(np.int32))
        self.k_crys = put(spheres.k_crys)
        # The projectors of this rank's atoms and their powers, as build_crystal makes them.
        self.share = share = _Share.of(int(setup.atom_tau.shape[0]), mesh)
        self.rows = rows = _ProjectorRows.of(setup, grid, np.asarray(ham.cart),
                                             4.0 * float(prep.wfn.ecutwfc))
        z, couplings = rows.atoms_batch(share.own)
        index, cover = (np.asarray(here(x)) for x in (ham.projectors.index, ham.projectors.cover))
        count = np.bincount(cover[cover < index.size] // index.shape[1], minlength=len(index))
        cells = jnp.asarray(np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid), jnp.int32)
        t = jnp.sum(jnp.asarray(ham.g_cart) ** 2, axis=0).reshape(grid)
        self.v0 = jnp.asarray(ham.v_scf) - crystal.levels.top_ry
        self.momentum = jnp.asarray(rows.g @ np.asarray(ham.cart))
        self.own = [(a, np.asarray(z[i]), (cells, t, jnp.asarray(index[a or 0]), jnp.asarray(count[a or 0]),
                               jnp.asarray(couplings[i]))) for i, a in enumerate(share.own)]
        self.powers, self.backward = _powers_program(grid)
        made = [self.powers(jnp.asarray(z), self.v0, *args) for _, z, args in self.own]
        self.b, self.c = (np.asarray(share.gather([np.asarray(x[i]) for x in made])) for i in range(2))
        self.hamiltonian = jax.tree.map(lambda a: everywhere(here(a), mesh), ham)

    def __call__(self, pulls, row: int, orbitals: Orbitals, weight) -> tuple:
        """``(open, slope, dE/dV (n_r,), dE/dR (atoms with projectors, 3))``.

        ``pulls``: the stack of ``s_kappa``, weights of q included, in rows ``row .. row + 3``; ``weight``
        ``(n_k, n)`` that of every orbital, everything included.
        """
        prep, mesh, crystal, ham = self.prep, self.prep.mesh, self.crystal, self.hamiltonian
        grid, put = crystal.grid, lambda a: everywhere(a, mesh)
        table, constant = self._table(pulls, row)
        operands = (orbitals.rows, self.index, self.k_crys, put(orbitals.energy + crystal.levels.top_ry),
                    put(weight), ham)
        n_at, n_s, rank = crystal.atoms.basis.shape
        group = max(1, min(n_at, int(_HALF_SHARE * prep.device_budget / (2 * 8.0 * 3 * n_s * rank))))
        group = -(-n_at // -(-n_at // group))                       # equal ones, for one compiled program
        turned, total = self._turned(pulls, row), None
        for start in range(0, n_at, group):                         # the last group starts early, repeats left out
            first = min(start, n_at - group)
            on, new = slice(first, first + group), first + np.arange(group) >= start
            index, position, basis = (x[on] for x in crystal.atoms[:3])
            basis = basis if new.all() else basis * new[:, None, None]
            atoms = btf.Atoms(put(index), put(position), put(basis), ham.projectors.cover)
            rows, parts = _closure_program(mesh, grid)(
                *operands, put(table if start == 0 else np.zeros_like(table)),
                self._half(turned(), on, atoms, constant), atoms, put(self.b[on]), put(self.c[on]),
                put(np.float64(crystal.levels.top_ry)))
            parts = [np.asarray(here(x)) for x in parts]
            found = [*rows, *parts[:2], [parts[2][new]], [parts[3][new]], parts[4]]
            total = found if total is None else [a + b for a, b in zip(total, found)]
        opened, slope, v_bar, beta_bar, b_bar, c_bar, value = total
        self._agrees(float(value), pulls, row)
        b_bar, c_bar = np.concatenate(b_bar), np.concatenate(c_bar)
        b_bar[:, :beta_bar.shape[1]] += beta_bar                    # V_NL psi in the tables
        force, potential = np.zeros((self.share.n_atoms, 3)), np.zeros(grid)
        for a, z, args in self.own:                                 # every rank runs the same programs
            df, dv = self.backward(jnp.asarray(z), self.v0, jnp.asarray(b_bar[a or 0]), jnp.asarray(c_bar[a or 0]),
                                   self.momentum, *args)
            if a is not None:                                       # else a place behind the last atom
                force[a], potential = np.asarray(df), potential + np.asarray(dv)
        force, potential = (np.asarray(collectives.psum_replicate(x, mesh)) for x in (force, potential))
        return opened, slope, (v_bar + potential).reshape(-1), force

    def _every_q(self, pulls, row: int):
        """``(F, [s_0 .. s_3], waves, block, paired)``: where q = -q two real fields share a transform."""
        prep = self.prep
        for iq in range(prep.n_q):
            paired = bool(prep.real[iq])
            yield (prep.fields[iq:iq + 1], [pulls.get(row + kappa, range(iq, iq + 1)) for kappa in range(4)],
                   prep.potentials.waves(iq)[0], prep.potentials.pull_block_size(paired), paired)

    def _table(self, pulls, row: int) -> tuple:
        """The pulls on the FFT grid, and those of a constant field; on the host."""
        mesh, crystal, plan = self.prep.mesh, self.crystal, self.prep.potentials.plan
        acc = btf.empty_pull_program(mesh, int(np.prod(crystal.grid)), None)()
        for f, s, waves, block, paired in self._every_q(pulls, row):
            acc = btf.pull_program(mesh, plan, block, paired, False)(acc, f, jnp.concatenate(s), waves, None)
        table, constant, _ = btf.finish_pull_program(mesh)(acc)
        table, constant = here(table)[:1], here(constant)[:1]
        table = btf.fold_constant(
            table, constant, None, None, here(self.hamiltonian.g_cart), grid=crystal.grid,
            long_waves=np.float64(crystal.long_waves))[0][0]
        return np.asarray(table), np.asarray(constant[0])

    def _turned(self, pulls, row: int):
        """A function that gives :func:`_turned_program` of every q; made once if all fit on the devices."""
        prep = self.prep
        size = (8.0 if prep.real.all() else 16.0) * 4 * float(np.prod(prep.fields.shape)) / prep.mesh.size

        def make():
            for f, s, waves, block, paired in self._every_q(pulls, row):
                yield _turned_program(prep.mesh, paired)(f, jnp.concatenate(s[1:])), waves, block, paired
        kept = list(make()) if size < _TURNED_SHARE * prep.device_budget else None
        return make if kept is None else lambda: kept

    def _half(self, turned, on: slice, atoms, constant):
        """The pulls between the points and the bases of a few atoms ``(atom, s, 3, r)``."""
        mesh, crystal, plan = self.prep.mesh, self.crystal, self.prep.potentials.plan
        n_at, n_s, rank = atoms.basis.shape
        half = jnp.zeros((mesh.size, n_at, n_s, 3, rank), device=NamedSharding(mesh, btf._ACC))
        # Real and imaginary part of four functions on the spheres, twice while they are put in order.
        functions = int(_SPHERE_SHARE * self.prep.device_budget / (8.0 * 4 * 2 * 2 * n_at * n_s))
        for fields, waves, block, paired in turned:
            here_only = waves._replace(
                phase=None if waves.phase is None else everywhere(here(waves.phase)[on], mesh))
            tiles = -(-self.prep.n_mu // (mesh.size * (2 if paired else 1) * block))
            half = _half_program(mesh, plan, block, max(1, min(tiles, functions // block)), paired)(
                half, fields, here_only, atoms)
        return _summed_half_program(mesh, crystal.grid)(
            half, everywhere(constant, mesh), atoms, self.hamiltonian.g_cart,
            everywhere(np.float64(crystal.long_waves), mesh))

    def _agrees(self, value: float, pulls, row: int) -> None:
        """What was differentiated must be what the energy was made of, ``sum_kappa Tr[s_kappa M_kappa]``."""
        made = sum(float(algebra.column_sums(jnp.conj(pulls.get(row + kappa, rows)) * self.prep.closure.get(
            row + kappa, rows), self.prep.mesh).sum()) for rows in self.prep.groups for kappa in range(4))
        error = abs(value - made) / max(abs(made), 1.0e-30)
        self.prep.receipt.setdefault("closure_error", []).append(error)
        if error > _VALUE_ERROR:
            raise ValueError(
                f"GATE forces_closure: got: {value:.6e} Ry from the orbitals and {made:.6e} Ry from the "
                f"moments, {error:.1e} apart; want: at most {_VALUE_ERROR:.0e}; why: the force is the "
                "derivative of the first, the energy uses the second; fix: a defect, please report it.")
