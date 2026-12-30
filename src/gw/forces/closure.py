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
``(n_s, 3, r)`` per atom.  In the other leg an orbital is a sum of few functions, the local ones of
:func:`gw.band_tail_moments.sphere_kernels`; with them the atoms become fixed matrices, the same for all orbitals
(:func:`gw.band_tail_electrons.atom_matrices_program`).  Each rank works on its own atoms, as many at a time as the memory
takes.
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
    band_tail_orbitals as bto,
)
from ..band_tail_crystal import _ProjectorRows, _Share, everywhere, here
from .planewaves import Orbitals

#: Share of the device budget the matrices with one leg on all points of a rank's atoms may take.
_HALF_SHARE = 0.25
#: The same for the functions on the atoms' spheres that make them, on their way to the owners.
_SPHERE_SHARE = 0.05
#: The same for the table on the grid; a larger one stays in plane waves.
_TABLE_SHARE = 0.15
#: Largest relative difference of the two ways to the closure's value.
_VALUE_ERROR = 1.0e-2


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
        self.plan, index = SphereBoxPlan.from_gvecs_with_index(spheres.g, grid, spheres.live)
        cells_of_orbitals = np.where(spheres.live, np.ravel_multi_index(
            tuple(np.moveaxis(spheres.g % np.asarray(grid), -1, 0)), grid), int(np.prod(grid)))
        self.compressed = "ch42" if btf.is_alias_free_wfn_grid(cells_of_orbitals, grid) else "ch65"
        self.index, self.k_crys = put(index), put(spheres.k_crys)
        self.partner = put(spheres.partner) if spheres.partner is not None else None
        # The projectors of this rank's atoms and their powers, as build_crystal makes them.
        cart = np.asarray(here(ham.cart), dtype=np.float64)
        self.share = share = _Share.of(int(setup.atom_tau.shape[0]), mesh)
        rows = _ProjectorRows.of(setup, grid, cart, 4.0 * float(prep.wfn.ecutwfc))
        z, couplings = rows.atoms_batch(share.own)
        proj = ham.projectors
        n_at = int(proj.n_atoms)
        at_index, count = (np.asarray(collectives.gather_to_host(x), dtype=np.int32)[:n_at] for x in (proj.index, proj.counts))
        if proj.cover is None and bto._proj_mode_and_chunk(ham, mesh)[0] == "sharded_hoisted":
            cover = bto.build_projector_cover(btf._pad_leading_to_mesh(at_index, int(mesh.size)),
                                              btf._pad_leading_to_mesh(count, int(mesh.size)), int(np.prod(grid)))
            proj = proj if cover is None else replace(proj, cover=everywhere(cover, mesh))
        self.hamiltonian = btm.Hamiltonian(*(everywhere(here(x), mesh) for x in (ham.g_cart, ham.cart, ham.v_scf)), proj)
        self.real_couplings = bool(getattr(proj, "couplings_is_real", True))
        cells = jnp.asarray(np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid), jnp.int32)
        t = jnp.sum(jnp.asarray(here(ham.g_cart)) ** 2, axis=0).reshape(grid)
        self.v0 = jnp.asarray(here(ham.v_scf)) - crystal.levels.top_ry
        self.momentum = jnp.asarray(rows.g @ cart)
        self.own = [(a, np.asarray(z[i]), (cells, t, jnp.asarray(at_index[a or 0]), jnp.asarray(count[a or 0]),
                                           jnp.asarray(couplings[i]))) for i, a in enumerate(share.own)]
        self.powers, self.backward = _powers_program(grid)
        made = [self.powers(jnp.asarray(z), self.v0, *args) for _, z, args in self.own]
        live = np.array([a is not None for a, _, _ in self.own], dtype=float)
        b, c = (jnp.stack([x[i] for x in made]) * live.reshape(-1, *(1,) * made[0][i].ndim) for i in range(2))
        self.b, self.c = self._by_atom(b), self._by_atom(c)
        # The local functions, times the envelope that sphere_kernels takes out of the projectors.
        self.local = self._by_atom(prep.local_functions * btm._envelope_weights(b)[:, None, :])

    def _by_atom(self, own):
        """Blocks of this process's atoms as one array split over the ranks."""
        mesh, devices = self.prep.mesh, list(self.prep.mesh.local_devices)
        spec = NamedSharding(mesh, P(("x", "y"), *(None,) * (own.ndim - 1)))
        if len(devices) == 1:
            return collectives.put_local_device_shards((int(mesh.size) * own.shape[0], *own.shape[1:]), spec, [(devices[0], own)])
        return collectives.device_put_process_local(btf._pad_leading_to_mesh(np.asarray(own), int(mesh.size)), spec)

    def _of_atoms(self, x) -> np.ndarray:
        """The blocks of this process's atoms, on the host."""
        return np.asarray(x.addressable_data(0) if len(self.prep.mesh.local_devices) == 1 else collectives.gather_to_host(x))

    def release(self) -> None:
        """Release the device arrays of the atoms."""
        safe_delete(getattr(self, "b", None), getattr(self, "c", None), getattr(self, "local", None))
        self.b = self.c = self.local = None

    def __call__(self, pulls, row: int, orbitals: Orbitals, weight) -> tuple:
        """``(open, slope, dE/dV (n_r,), dE/dR (atoms with projectors, 3))``.

        ``pulls``: the stack of ``s_kappa``, weights of q included, in rows ``row .. row + 3``; ``weight``
        ``(n_k, n)`` that of every orbital, everything included.
        """
        prep, mesh, crystal, atoms = self.prep, self.prep.mesh, self.crystal, self.crystal.atoms
        own = orbitals.energy - (orbitals.pad(prep.shift) if np.any(prep.shift) else 0.0)
        operands = (orbitals.rows, self.index, self.k_crys, everywhere(own + crystal.levels.top_ry, mesh),
                    everywhere(weight, mesh), self.hamiltonian)
        e_ref = float(crystal.levels.top_ry)
        real = bool(getattr(orbitals, "real_gamma", False) and self.partner is not None and self.real_couplings)
        how = dict(plan=self.plan, real_gamma=real, partner=self.partner if real else None)
        spheres = (atoms.index, self.hamiltonian.projectors.position, self.local)
        table, mode, constant, turned = self._table(pulls, row)
        rho = bte.closure_density(mesh, *operands, e_ref, spheres, int(self.c.shape[2]), **how)
        x, b_bar, c_bar, value = self._atoms(turned, constant, rho)
        safe_delete(rho, constant, *(f for f, *_ in turned))
        stream = dict(g_grid=crystal.g_grid, g_tables=crystal.g_tables) if mode.startswith("stream_") else {}
        (opened, slope), (v_bar, beta_bar, on_grid) = bte.closure_orbital_pull(
            mesh, *operands, table, e_ref, spheres=spheres, x=x, table_mode=mode, **how, **stream)
        safe_delete(table, x)
        self._agrees(float(here(on_grid)) + value, pulls, row)
        b_bar, c_bar, beta_bar = (self._of_atoms(a) for a in (b_bar, c_bar, beta_bar))
        b_bar = b_bar + np.pad(beta_bar, ((0, 0), (0, b_bar.shape[1] - beta_bar.shape[1]), (0, 0)))  # V_NL psi in the tables
        force, potential = np.zeros((self.share.n_atoms, 3)), np.zeros(crystal.grid)
        for i, (a, z, args) in enumerate(self.own):                 # every rank runs the same programs
            df, dv = self.backward(jnp.asarray(z), self.v0, jnp.asarray(b_bar[i]), jnp.asarray(c_bar[i]), self.momentum, *args)
            if a is not None:                                       # else a place behind the last atom
                force[a], potential = np.asarray(df), potential + np.asarray(dv)
        force, potential = (np.asarray(collectives.psum_replicate(x, mesh)) for x in (force, potential))
        return opened, slope, (np.asarray(here(v_bar)) + potential).reshape(-1), force

    def _table(self, pulls, row: int) -> tuple:
        """``(table on the grid, its form, constant part, [([F, y_1, y_2, y_3], waves, block, paired) of every q])``."""
        prep, mesh, crystal = self.prep, self.prep.mesh, self.crystal
        acc, turned = btf.empty_pull_for_crystal(mesh, replace(crystal, atoms=None)), []
        for iq in range(prep.n_q):                                  # where q = -q two real fields share a transform
            paired, (waves, _) = bool(prep.real[iq]), prep.potentials.waves(iq)
            block = prep.potentials.pull_block_size(paired)
            s = jnp.concatenate([pulls.get(row + kappa, range(iq, iq + 1)) for kappa in range(4)])
            acc, fields = btf.pull_program(mesh, prep.potentials.plan, block, paired, False, return_turned=True)(
                acc, prep.fields[iq:iq + 1], s, waves, None)
            turned.append((fields, waves, block, paired))
        table_g, constant = btf.finish_and_fold_pull_g_program(mesh, crystal.g_grid, False, with_constant=True)(
            acc, None, np.float64(crystal.long_waves))
        channels = btf.THETA_COMPRESSED_42 if self.compressed == "ch42" else btf.THETA_COMPRESSED_65
        on_grid = 8 * channels * int(np.prod(crystal.grid)) <= _TABLE_SHARE * prep.device_budget
        make = btf.expand_table_g_value_to_rbox_program if on_grid else btf.compress_pull_table_g_program
        table = make(mesh, crystal.g_grid, self.compressed == "ch42")(table_g, crystal.g_tables)
        safe_delete(table_g)
        return table, self.compressed if on_grid else "stream_" + self.compressed, constant, turned

    def _atoms(self, turned, constant, rho) -> tuple:
        """``(x, b_bar, c_bar, value)`` of :func:`gw.band_tail_electrons.atom_matrices_program` for all atoms."""
        prep, mesh, atoms = self.prep, self.prep.mesh, self.crystal.atoms
        n_own, n_s, rank = (int(d) for d in atoms.basis.addressable_shards[0].data.shape)
        count = max(1, min(n_own, int(_HALF_SHARE * prep.device_budget / btf.half_pull_bytes(1, n_s, rank))))
        count = -(-n_own // -(-n_own // count))                     # equal parts, for one compiled program
        values = 8.0 * 4 * 2 * 2 * count * mesh.size * n_s          # one complex field and its y on the spheres, there and back

        def zeros(n, *shape):
            return jnp.zeros((mesh.size * n, *shape), device=NamedSharding(mesh, P(("x", "y"), *(None,) * len(shape))))
        out = (zeros(n_own, *rho.shape[1:]), zeros(n_own, *self.b.shape[1:]), zeros(n_own, *self.c.shape[1:]), zeros(n_own))
        for first in range(0, n_own, count):                        # the last part starts early and writes some atoms again
            half, at = zeros(count, n_s, 3, rank), everywhere(np.int32(min(first, n_own - count)), mesh)
            for fields, waves, block, paired in turned:
                tiles = -(-prep.n_mu // (mesh.size * (2 if paired else 1) * block))
                many = max(1, min(tiles, int(_SPHERE_SHARE * prep.device_budget / (values * block))))
                half = btf.half_pull_program(mesh, prep.potentials.plan, block, many, paired, count)(
                    half, fields, waves, atoms.index, atoms.basis, at)
            out = bte.atom_matrices_program(mesh, int(np.prod(self.crystal.grid)), count)(
                out, half, constant, at, atoms.index, atoms.basis, self.b, self.c, self.local, rho)
            safe_delete(half)
        return *out[:3], float(np.sum(collectives.gather_to_host(out[3])))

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
