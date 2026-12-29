"""The omitted bands: how an energy changes with the closure moments' own ingredients.

``dE = sum_q sum_kappa Tr[s_kappa dM_kappa]``.  Contracted with the ``s_kappa`` and summed over q, the fields
leave one table on the FFT grid (:func:`gw.band_tail_fields.pull_program`) and matrices on the atoms' spheres
(:func:`gw.band_tail_fields.half_pull_program`), so

    E = sum_n w_n value(psi_n, e_n; V, projectors),

evaluated and differentiated by :func:`gw.band_tail_electrons.closure_orbital_pull`:

* with respect to the orbital: ``dE = sum_n 2 Re <dn|open_n>``;
* the same again with respect to ``e_n``, which is what rotations among the outer states need.  ``M_1`` and
  ``M_2`` do not depend on it and ``M_3`` is linear, so the slope is exact between any two of them;
* with respect to the potential and to the projectors.  ``[V_NL, F]`` does not vanish: the closure changes
  when an atom moves even if no orbital does, 1 to 2 % of the RPA force in silicon.

**Atoms.**  The moments need the matrices only in a small basis, the products of occupied orbitals with
projector functions.  A varied orbital, a moved projector or a changed potential is not in it, and large terms
cancel between them.  So the varied leg keeps every point of the sphere (:func:`gw.band_tail_fields.half_pull_program`),
``(n_s, 3, r)`` per atom, for as many atoms at a time as the memory takes.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives
from common.fft_helpers import SphereBoxPlan
from common.host_spill import safe_delete

from .. import (
    band_tail_algebra as algebra,
    band_tail_electrons as bte,
    band_tail_fields as btf,
    band_tail_moments as btm,
)
from ..band_tail_crystal import _ProjectorRows, _Share, everywhere, here
from ..band_tail_orbitals import ShardedProjectors
from .planewaves import REP, Orbitals, _compiled

#: Backward-compatible re-exports for unit tests referencing ``gw.forces.closure``.
_real_coupling = bte.real_coupling
_atom_value = bte.atom_closure_value

#: One block per rank, summed at the end.
_EACH = P(("x", "y"))
#: Share of the device budget the matrices with one leg on all points may take, on their way as well.
_HALF_SHARE = 0.2
#: The same for the functions on the atoms' spheres that make them.
_SPHERE_SHARE = 0.05
#: The same for the products of the fields with the pulls, kept for all groups of atoms.
_TURNED_SHARE = 0.15
#: Largest relative difference of the two ways to the closure's value.
_VALUE_ERROR = 1.0e-2


@lru_cache(maxsize=4)
def _slice0_rep_program(mesh):
    """Extract leading slice ``x[0]`` on device as replicated ``P()`` (zero D2H/H2D round-trip)."""
    return _compiled(mesh, lambda x: x[0], (REP,), REP)


@lru_cache(maxsize=2)
def _powers_program(grid):
    """``(b, c)`` of one atom, real, from its projectors in plane waves and the potential."""
    step = btm._power_step_program(grid, pair_real=False, with_coupling=True)

    def powers(z, v, cells, t, index, count, coupling):
        b, c = step(z[None], z[None], cells, cells, t, v, index[None], count[None], coupling[None])
        return b[0].real, bte.real_coupling(c[0])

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
        # Unlock pruned 11/15 FFTs via compact sphere indices + Move 7 linear_call transpose.
        self.plan = SphereBoxPlan.from_gvecs_3d(spheres.g, grid, mask=spheres.live) or SphereBoxPlan.full(grid)
        flat = np.ravel_multi_index(tuple(np.moveaxis(spheres.g % np.asarray(grid), -1, 0)), grid)
        pads = self.plan.full_size + np.arange(flat.shape[1])
        self.index = put(self.plan.compact_box_index_np(np.where(spheres.live, flat, pads)).astype(np.int32))
        self.k_crys = put(spheres.k_crys)
        self._partner = put(spheres.partner) if spheres.partner is not None else None
        self._couplings_is_real = bool(getattr(ham.projectors, "couplings_is_real", True))
        # The projectors of this rank's atoms and their powers, as build_crystal makes them.
        cart_np = np.asarray(here(ham.cart), dtype=np.float64)
        self.share = share = _Share.of(int(setup.atom_tau.shape[0]), mesh)
        self.rows = rows = _ProjectorRows.of(setup, grid, cart_np, 4.0 * float(prep.wfn.ecutwfc))
        z, couplings = rows.atoms_batch(share.own)
        proj = ham.projectors
        self._sharded_proj = isinstance(proj, ShardedProjectors)
        if self._sharded_proj:
            n_at_p = int(proj.n_atoms)
            index = np.asarray(collectives.gather_to_host(proj.index), dtype=np.int32)[:n_at_p]
            count = np.asarray(collectives.gather_to_host(proj.counts), dtype=np.int32)[:n_at_p]
            self.hamiltonian = btm.Hamiltonian(
                everywhere(here(ham.g_cart), mesh),
                everywhere(here(ham.cart), mesh),
                everywhere(here(ham.v_scf), mesh),
                proj,
            )
        else:
            index, cover = (np.asarray(here(x)) for x in (proj.index, proj.cover))
            count = np.bincount(cover[cover < index.size] // index.shape[1], minlength=len(index))
            self.hamiltonian = jax.tree.map(lambda a: everywhere(here(a), mesh), ham)
        cells = jnp.asarray(np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid), jnp.int32)
        t = jnp.sum(jnp.asarray(here(ham.g_cart)) ** 2, axis=0).reshape(grid)
        self.v0 = jnp.asarray(here(ham.v_scf)) - crystal.levels.top_ry
        self.momentum = jnp.asarray(rows.g @ cart_np)
        self.own = [(a, np.asarray(z[i]), (cells, t, jnp.asarray(index[a or 0]), jnp.asarray(count[a or 0]),
                               jnp.asarray(couplings[i]))) for i, a in enumerate(share.own)]
        self.powers, self.backward = _powers_program(grid)
        made = [self.powers(jnp.asarray(z), self.v0, *args) for _, z, args in self.own]
        self.b, self.c = (np.asarray(share.gather([np.asarray(x[i]) for x in made])) for i in range(2))

    def _atoms_host_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return host ``(index, position, basis)`` for both ``ShardedAtoms`` and legacy ``Atoms``."""
        atoms = self.crystal.atoms
        if isinstance(atoms, btf.ShardedAtoms):
            n_at = int(atoms.n_atoms)
            idx_h = np.asarray(collectives.gather_to_host(atoms.index), dtype=np.int32)[:n_at]
            bas_h = np.asarray(collectives.gather_to_host(atoms.basis), dtype=np.float64)[:n_at]
            pos_h = self.crystal.atom_positions_for_waves()
            if pos_h is None:
                pos_h = np.asarray(
                    collectives.gather_to_host(self.hamiltonian.projectors.position), dtype=np.float64)[:n_at]
            return idx_h, np.asarray(pos_h, dtype=np.float64)[:n_at], bas_h
        return tuple(np.asarray(x) for x in atoms[:3])

    def __call__(self, pulls, row: int, orbitals: Orbitals, weight) -> tuple:
        """``(open, slope, dE/dV (n_r,), dE/dR (atoms with projectors, 3))``.

        ``pulls``: the stack of ``s_kappa``, weights of q included, in rows ``row .. row + 3``; ``weight``
        ``(n_k, n)`` that of every orbital, everything included.
        """
        prep, mesh, crystal, ham = self.prep, self.prep.mesh, self.crystal, self.hamiltonian
        grid, put = crystal.grid, lambda a: everywhere(a, mesh)
        e_dev = put(orbitals.energy + crystal.levels.top_ry)
        w_dev = put(weight)
        e_ref_dev = put(np.float64(crystal.levels.top_ry))
        use_real_gamma = bool(
            getattr(orbitals, "real_gamma", False)
            and self._partner is not None
            and self._couplings_is_real
            and not jnp.iscomplexobj(ham.v_scf)
        )
        operands = (orbitals.rows, self.index, self.k_crys, e_dev, w_dev, ham)
        atoms_idx_all, atoms_pos_all, atoms_bas_all = self._atoms_host_arrays()
        n_at, n_s, rank = atoms_bas_all.shape
        per_atom = max(1, btf.half_pull_bytes(1, n_s, rank))
        group = max(1, min(n_at, int(_HALF_SHARE * prep.device_budget / per_atom)))
        group = -(-n_at // -(-n_at // group))                       # equal ones, for one compiled program
        n_groups = -(-n_at // group)

        def _atoms_group(start: int):
            first = min(start, n_at - group)
            on, new = slice(first, first + group), first + np.arange(group) >= start
            index, position, basis = (x[on] for x in (atoms_idx_all, atoms_pos_all, atoms_bas_all))
            basis = basis if new.all() else basis * new[:, None, None]
            return on, new, btf.Atoms(put(index), put(position), put(basis), None)

        on0, new0, atoms0 = _atoms_group(0)
        table_dev, constant, half0, kept_turned = self._table_and_first_half(
            pulls, row, on0, atoms0, n_at_tot=n_at, keep_turned=(n_groups > 1))
        total = None
        try:
            for start in range(0, n_at, group):                     # the last group starts early, repeats left out
                with_table = (start == 0)
                if start == 0:
                    on, new, atoms, half = on0, new0, atoms0, half0
                    half0 = None
                else:
                    on, new, atoms = _atoms_group(start)
                    half = self._half(kept_turned, pulls, row, on, atoms, constant, n_at_tot=n_at)
                b_dev, c_dev = put(self.b[on]), put(self.c[on])
                try:
                    rows_out, parts_dev = bte.closure_orbital_pull(
                        mesh, *operands,
                        table_dev if with_table else None,
                        half, atoms, b_dev, c_dev, e_ref_dev,
                        plan=self.plan, with_table=with_table,
                        real_gamma=use_real_gamma,
                        partner=self._partner if use_real_gamma else None,
                    )
                finally:
                    safe_delete(half, b_dev, c_dev)
                    if with_table:
                        safe_delete(table_dev)
                        table_dev = None
                    if start > 0:
                        safe_delete(*jax.tree.leaves(atoms))
                v_bar_d, beta_bar_d, b_bar_d, c_bar_d, val_d = parts_dev
                v_np = np.asarray(here(v_bar_d))
                if self._sharded_proj:
                    beta_np = (np.asarray(beta_bar_d.addressable_data(0))
                               if len(mesh.local_devices) == 1 else np.asarray(beta_bar_d)[:n_at])
                else:
                    beta_np = np.asarray(here(beta_bar_d))
                b_np = np.asarray(here(b_bar_d))
                c_np = np.asarray(here(c_bar_d))
                val_np = np.asarray(here(val_d))
                safe_delete(v_bar_d, beta_bar_d, b_bar_d, c_bar_d, val_d)
                found = [*rows_out, v_np, beta_np, [b_np[new]], [c_np[new]], val_np]
                if total is None:
                    total = found
                else:
                    old_open, old_slope = total[0], total[1]
                    total = [a + b for a, b in zip(total, found)]
                    safe_delete(old_open, old_slope, rows_out[0], rows_out[1])
        finally:
            safe_delete(table_dev, half0, constant, e_dev, w_dev, e_ref_dev, *jax.tree.leaves(atoms0))
            if kept_turned is not None:
                safe_delete(*(t for t, *_ in kept_turned))
        opened, slope, v_bar, beta_bar, b_bar, c_bar, value = total
        self._agrees(float(value), pulls, row)
        b_bar, c_bar = np.concatenate(b_bar), np.concatenate(c_bar)
        if not self._sharded_proj:
            b_bar[:, :beta_bar.shape[1]] += beta_bar                # V_NL psi in the tables
        force, potential = np.zeros((self.share.n_atoms, 3)), np.zeros(grid)
        for i, (a, z, args) in enumerate(self.own):                 # every rank runs the same programs
            b_a = b_bar[a or 0]
            if self._sharded_proj:
                b_a = b_a.copy()
                b_a[:beta_bar.shape[1]] += beta_bar[i]              # V_NL psi from sharded beta_bar_own
            df, dv = self.backward(jnp.asarray(z), self.v0, jnp.asarray(b_a), jnp.asarray(c_bar[a or 0]),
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

    def _slice_waves_phase(self, waves, on: slice, n_at: int):
        if waves.phase is None or (on.start == 0 and on.stop == n_at):
            return waves
        return waves._replace(phase=everywhere(here(waves.phase)[on], self.prep.mesh))

    def _accum_half_q(
        self, half, fields, waves, on: slice, atoms, *,
        n_at_tot: int, block: int, paired: bool, functions: int,
    ):
        """Accumulate one q-point's sphere half-pull onto ``half`` for atom slice ``on``."""
        prep, mesh, plan = self.prep, self.prep.mesh, self.prep.potentials.plan
        here_only = self._slice_waves_phase(waves, on, n_at_tot)
        tiles = -(-prep.n_mu // (mesh.size * (2 if paired else 1) * block))
        many = max(1, min(tiles, functions // block))
        return btf.half_pull_program(mesh, plan, block, many, paired)(half, fields, here_only, atoms)

    def _table_and_first_half(
        self, pulls, row: int, on0: slice, atoms0, *, n_at_tot: int, keep_turned: bool,
    ) -> tuple:
        """Compute ``(table_dev, constant, half0, kept_turned)`` in ONE sweep over q (``y = s F`` once)."""
        prep, mesh, crystal, plan = self.prep, self.prep.mesh, self.crystal, self.prep.potentials.plan
        n_at0, n_s, rank = atoms0.basis.shape
        size = (8.0 if prep.real.all() else 16.0) * 4 * float(np.prod(prep.fields.shape)) / mesh.size
        cache_turned = bool(keep_turned) and (size < _TURNED_SHARE * prep.device_budget)
        kept = [] if cache_turned else None
        acc = btf.empty_pull_for_crystal(mesh, replace(crystal, atoms=None))    # the atoms' part: half_pull
        half = jnp.zeros((mesh.size, n_at0, n_s, 3, rank), device=NamedSharding(mesh, _EACH))
        functions = int(_SPHERE_SHARE * prep.device_budget / (8.0 * 4 * 2 * 2 * n_at0 * n_s))
        for f, s, waves, block, paired in self._every_q(pulls, row):
            acc, turned_q = btf.pull_program(mesh, plan, block, paired, False, return_turned=True)(
                acc, f, jnp.concatenate(s), waves, None)
            half = self._accum_half_q(
                half, turned_q, waves, on0, atoms0,
                n_at_tot=n_at_tot, block=block, paired=paired, functions=functions,
            )
            if cache_turned:
                kept.append((turned_q, waves, block, paired))
            else:
                safe_delete(turned_q)
        table_g, constant = btf.finish_and_fold_pull_g_program(mesh, crystal.g_grid, False, with_constant=True)(
            acc, None, np.float64(crystal.long_waves))
        table_r = btf.expand_table_g_to_rbox_program(mesh, crystal.g_grid)(table_g, crystal.g_tables)
        safe_delete(table_g)
        table_dev = _slice0_rep_program(mesh)(table_r)
        if table_dev is not table_r:
            safe_delete(table_r)
        half0 = btf.summed_half_pull_program(mesh, crystal.grid)(half, constant, atoms0)
        safe_delete(half)
        return table_dev, constant, half0, kept

    def _half(self, kept_turned, pulls, row: int, on: slice, atoms, constant, *, n_at_tot: int):
        """The pulls between the points and the bases of an additional atom group ``(atom, s, 3, r)``."""
        prep, mesh, crystal = self.prep, self.prep.mesh, self.crystal
        n_at, n_s, rank = atoms.basis.shape
        half = jnp.zeros((mesh.size, n_at, n_s, 3, rank), device=NamedSharding(mesh, _EACH))
        functions = int(_SPHERE_SHARE * prep.device_budget / (8.0 * 4 * 2 * 2 * n_at * n_s))
        if kept_turned is not None:
            for fields, waves, block, paired in kept_turned:
                half = self._accum_half_q(
                    half, fields, waves, on, atoms,
                    n_at_tot=n_at_tot, block=block, paired=paired, functions=functions,
                )
        else:
            for f, s, waves, block, paired in self._every_q(pulls, row):
                fields = btf.turn_fields_program(mesh, paired)(f, jnp.concatenate(s[1:]))
                try:
                    half = self._accum_half_q(
                        half, fields, waves, on, atoms,
                        n_at_tot=n_at_tot, block=block, paired=paired, functions=functions,
                    )
                finally:
                    safe_delete(fields)
        out = btf.summed_half_pull_program(mesh, crystal.grid)(half, constant, atoms)
        safe_delete(half)
        return out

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
