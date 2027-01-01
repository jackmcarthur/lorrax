"""The omitted bands: how an energy changes with the closure moments' own ingredients.

``dE = sum_q sum_kappa Tr[s_kappa dM_kappa]``.  Contracted with the ``s_kappa`` and summed over q, the fields
leave one table on the FFT grid (:func:`gw.band_tail_fields.turned_pull_program`) and matrices on the atoms' spheres
(:func:`gw.band_tail_fields.half_pull_program`), so

    E = sum_n w_n value(psi_n, e_n; V, projectors),

evaluated and differentiated by :func:`gw.band_tail_electrons.closure_orbital_pull` and, on the atoms, by
:func:`gw.band_tail_electrons.closure_on_atoms`:

* with respect to the orbital: ``dE = sum_n 2 Re <dn|open_n>``;
* the same again with respect to ``e_n``, which is what rotations among the outer states need.  ``M_1`` and
  ``M_2`` do not depend on it and ``M_3`` is linear, so the slope is exact between any two of them;
* with respect to the potential and to the projectors.  ``[V_NL, F]`` does not vanish: the closure changes
  when an atom moves even if no orbital does, 1 to 2 % of the RPA force in silicon.

**Atoms.**  The moments need the matrices only in a small basis, the products of occupied orbitals with
projector functions.  A varied orbital, a moved projector or a changed potential is not in it, and large terms
cancel between them.  So the varied leg keeps every point of the sphere, ``(n_s, 3, r)`` per atom.  In the other leg an
orbital is a sum of few functions, the local ones of :func:`gw.band_tail_moments.sphere_kernels`; with them the atoms
become fixed matrices, the same for all orbitals (:func:`gw.band_tail_electrons.atom_matrices_program`).  Each rank works on
its own atoms, as many at a time as the memory takes.

The products ``s_kappa F`` serve the grid and the atoms, so both are pulled in one pass over the fields.
"""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache, partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
from lxkit import memory

from common import collectives
from common.fft_helpers import SphereBoxPlan
from common.host_spill import safe_delete, safe_delete_owned
from common.q_sweep import ParkedArraySet
from runtime.tiles import static_cap_bytes, tile_units

from .. import (
    band_tail_algebra as algebra,
    band_tail_electrons as bte,
    band_tail_fields as btf,
    band_tail_moments as btm,
    band_tail_orbitals as bto,
)
from ..band_tail_crystal import _ProjectorRows, _Share, everywhere, here
from ..stage_inventory import FORCES_ATOMS_FRAC, FORCES_CLOSURE_FREE, FORCES_PASS_FRAC
from ..wave_rows import apply_face_to_wave_rows as _apply_face_to_wave_rows, compiled as _compiled, real_rows as _real_rows
from .planewaves import FACE, REP, ROWS, Orbitals

#: Share of the closure's room that the fields on the atoms' spheres may take on their way to the owners.
_SPHERE_SHARE = 0.05
#: Share of the effective HBM ceiling that the table on the grid may take; a larger one streams in plane waves.
_TABLE_SHARE = 0.05
#: Atoms whose projectors in plane waves are made in one call.
_MADE_AT_ONCE = 4
#: Largest relative difference of the two ways to the closure's value.
_VALUE_ERROR = 1.0e-2


def _aside_needed(prep) -> bool:
    if hasattr(prep, "aside_needed"):
        return bool(prep.aside_needed())
    roomy_fn = getattr(prep, "roomy", None)
    return not (callable(roomy_fn) and roomy_fn())


def _eff_budget(prep) -> float:
    budget = float(getattr(prep, "device_budget", 0.0) or 0.0)
    target = float(getattr(prep, "dyson_target_bytes", budget) or budget)
    return min(budget, target) if budget > 0.0 else target


@lru_cache(maxsize=16)
def _turned_rows_chunk_program(mesh, paired: bool, n_rows: int, chunk_loc: int):
    """Accumulate one ``mu``-row chunk ``f_c`` ``(1, P * chunk_loc, n_G)`` into ``turned`` ``(1 + k, P * n_rows, n_G)``."""
    p = int(mesh.shape["x"])

    def _forces_turned_chunk(acc, f_c, s, start, c_lo):
        n = int(s.shape[1]) // p
        k = int(s.shape[0])
        f0 = f_c[0]
        f_use = _real_rows(f0) if (paired and jnp.iscomplexobj(f0)) else f0
        s_use = (s.real if jnp.iscomplexobj(s) else s) if paired else jnp.conj(s)
        s_5 = s_use.reshape(k, p, n, p, n)
        s_row = jnp.take(s_5, start + jnp.arange(n_rows, dtype=jnp.int32), axis=2, mode="fill", fill_value=0)
        s_sub = jnp.take(s_row, c_lo + jnp.arange(chunk_loc, dtype=jnp.int32), axis=4, mode="fill", fill_value=0)
        s_mat = jnp.transpose(s_sub, (1, 0, 2, 3, 4)).reshape(p * k * n_rows, p * chunk_loc)
        y_delta = _apply_face_to_wave_rows(s_mat, f_use, p).reshape(k, n_rows, -1)
        rel = (start + jnp.arange(n_rows, dtype=jnp.int32)) - c_lo
        in_chunk = (rel >= 0) & (rel < chunk_loc)
        f_delta = jnp.take(f_use, jnp.where(in_chunk, rel, jnp.int32(chunk_loc)), axis=0, mode="fill", fill_value=0)
        delta = jnp.concatenate([f_delta[None], y_delta], axis=0).astype(acc.dtype)
        return acc + delta

    return _compiled(mesh, _forces_turned_chunk, (ROWS, ROWS, FACE, REP, REP), ROWS, donate_argnums=(0,))


@lru_cache(maxsize=2)
def _powers_program(grid):
    """``(b, c)`` of one atom, real, from its projectors in plane waves and the potential."""
    step = btm._power_step_program(grid)

    def powers(z, v, cells, t, index, count, coupling):
        # A few functions at a time: on the way back each takes ten arrays on the grid, 14 GB for all with 368 atoms.
        n, n_g = z.shape
        few = tile_units(160.0 * math.prod(grid), n, balanced=True, cap_bytes=static_cap_bytes(0.08))

        def of_some(some):
            b, *overlaps = step(some[None], z[None], cells, cells, t, v, index[None], count[None])
            return jnp.swapaxes(b[0], 0, 1), *(x[0].T for x in overlaps)
        b, *overlaps = (x.reshape(-1, *x.shape[2:])[:n] for x in jax.lax.map(
            of_some, jnp.pad(z, ((0, -n % few), (0, 0))).reshape(-1, few, n_g)))
        c = btm._coupling_powers_jax(coupling[None], *(x.T[None] for x in overlaps))
        return jnp.swapaxes(b, 0, 1).reshape(3 * n, -1).real, bte.real_coupling(c[0])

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
        self.share = share = _Share.of(
            int(setup.atom_tau.shape[0]), mesh,
            order=getattr(crystal, "atom_order", None),
        )
        self.rows = rows = _ProjectorRows.of(setup, grid, cart, 4.0 * float(prep.wfn.ecutwfc))
        couplings = rows.all_couplings(share.n_atoms)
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
        self.args = [
            (cells, t, jnp.asarray(at_index[s if a is not None else 0]),
             jnp.asarray(count[s if a is not None else 0]),
             jnp.asarray(couplings[a or 0] * float(a is not None)))
            for s, a in zip(share.places, share.own)
        ]
        self.powers, self.backward = _powers_program(grid)
        made = [jax.block_until_ready(self.powers(z, self.v0, *self.args[i])) for i, z in self._projectors()]
        live = np.array([a is not None for a in share.own], dtype=float)
        b, c = (jnp.stack([x[i] for x in made]) * live.reshape(-1, *(1,) * made[0][i].ndim) for i in range(2))
        self.b, self.c = self._by_atom(b), self._by_atom(c)
        # The local functions, times the envelope that sphere_kernels takes out of the projectors.
        loc = prep.local_functions
        self.local = self._by_atom(loc * btm._envelope_weights(b)[:, None, :])
        if getattr(prep, "_local_functions_set0", None) is loc:
            prep._local_functions_set0 = None
        if getattr(prep, "_local_functions_set1", None) is loc:
            prep._local_functions_set1 = None
        safe_delete(loc)                                            # as large as all stored bands; only these are used
        prep.local_functions = None
        self._aside_parked = False
        if hasattr(prep, "_register_closure"):
            prep._register_closure(self)

    def _projectors(self):
        """``(place, projectors)`` of the own atoms in plane waves, made for a few atoms at a time: 0.3 GB for each."""
        own = self.share.own
        for lo in range(0, len(own), _MADE_AT_ONCE):
            some = own[lo:lo + _MADE_AT_ONCE]
            z, _ = self.rows.atoms_batch(some + [None] * (_MADE_AT_ONCE - len(some)))
            yield from ((lo + i, z[i]) for i in range(len(some)))

    def _by_atom(self, own):
        """Blocks of this process's atoms as one array split over the ranks."""
        mesh, devices = self.prep.mesh, list(self.prep.mesh.local_devices)
        spec = NamedSharding(mesh, P(("x", "y"), *(None,) * (own.ndim - 1)))
        if len(devices) == 1:
            return collectives.put_local_device_shards((int(mesh.size) * own.shape[0], *own.shape[1:]), spec, [(devices[0], own)])
        return collectives.device_put_process_local(btf._pad_leading_to_mesh(np.asarray(own), int(mesh.size)), spec)

    @staticmethod
    def _blocks(x) -> np.ndarray:
        """``(device of this process, atom, ...)`` on the host."""
        shards = sorted(x.addressable_shards, key=lambda shard: shard.index[0].start or 0)
        return np.stack([np.asarray(shard.data) for shard in shards])

    def release(self) -> None:
        """Release the device arrays of the atoms."""
        safe_delete(getattr(self, "b", None), getattr(self, "c", None), getattr(self, "local", None))
        self.b = self.c = self.local = None

    def _park_slots(self, targets: list[tuple[object, str]], *, tag: str, kind: str = "other",
                    live_host_bytes: float | None = None):
        """Park live ``jax.Array`` attributes listed in ``targets`` off GPU and return a restore handle."""
        prep = self.prep
        slots: list[tuple[object, str, int]] = []
        unique: list[jax.Array] = []
        seen: dict[int, int] = {}
        for owner, attr in targets:
            if owner is None:
                continue
            val = owner.__dict__.get(attr) if hasattr(owner, "__dict__") else getattr(owner, attr, None)
            if not (isinstance(val, jax.Array) and not val.is_deleted()):
                continue
            uid = id(val)
            idx = seen.get(uid)
            if idx is None:
                idx = len(unique)
                seen[uid] = idx
                unique.append(val)
            slots.append((owner, attr, idx))
        if not unique:
            return None
        for owner, attr, _ in slots:
            object.__setattr__(owner, attr, None)
        try:
            if hasattr(prep, "_park_arrays"):
                parked, host_b = prep._park_arrays(unique, tag=tag, kind=kind, live_host_bytes=live_host_bytes)
                use_prep = True
            else:
                parked = ParkedArraySet.park(
                    unique, mesh=getattr(prep, "mesh", None),
                    live_host_bytes=float(live_host_bytes or 0.0), tag=tag, delete=True,
                )
                host_b = float(parked.host_bytes)
                use_prep = False
        except BaseException:
            for owner, attr, idx in slots:
                if not unique[idx].is_deleted():
                    object.__setattr__(owner, attr, unique[idx])
            raise
        del unique
        return [parked, host_b, slots, kind, use_prep, False]

    def _restore_slots(self, handle) -> None:
        """Idempotently restore arrays parked by :meth:`_park_slots` onto their original attributes."""
        if handle is None or handle[5]:
            return
        parked, host_b, slots, kind, use_prep, _ = handle
        handle[5] = True
        prep = self.prep
        restored = (
            prep._restore_arrays(parked, host_b, kind=kind)
            if use_prep else parked.restore(consume=True)
        )
        for owner, attr, idx in slots:
            object.__setattr__(owner, attr, restored[idx])

    def _pulled_park_targets(self, orbitals=None) -> list[tuple[object, str]]:
        """Attributes of ``self`` and ``orbitals`` that are untouched during :meth:`_pulled`."""
        targets: list[tuple[object, str]] = [(self, "local"), (self, "b"), (self, "c")]
        if orbitals is not None:
            targets.extend([(orbitals, "rows"), (orbitals, "split"), (orbitals, "points")])
            raw_r = orbitals.__dict__.get("rows") if hasattr(orbitals, "__dict__") else None
            raw_s = orbitals.__dict__.get("split") if hasattr(orbitals, "__dict__") else None
            parent = getattr(orbitals, "_parent", None)
            if raw_r is None and raw_s is None and parent is not None:
                targets.extend([(parent, "rows"), (parent, "split")])
        return targets

    def _resident_targets_bytes(self, targets: list[tuple[object, str]]) -> float:
        p_sz = max(1, int(self.prep.mesh.size)) if getattr(self.prep, "mesh", None) is not None else 1
        seen: set[int] = set()
        total = 0.0
        for owner, attr in targets:
            if owner is None:
                continue
            val = owner.__dict__.get(attr) if hasattr(owner, "__dict__") else getattr(owner, attr, None)
            if isinstance(val, jax.Array) and not val.is_deleted() and id(val) not in seen:
                seen.add(id(val))
                total += float(val.nbytes) / float(p_sz)
        return total

    @contextmanager
    def aside(self):
        """The arrays of the atoms wait on host RAM (or scratch disk if tight) if another stage needs room."""
        prep, atoms = self.prep, getattr(self.crystal, "atoms", None)
        if not _aside_needed(prep) or atoms is None or getattr(atoms, "basis", None) is None or self.local is None or self.b is None:
            yield
            return
        basis_arr, local_arr, b_arr = atoms.basis, self.local, self.b
        self.local = self.b = None
        self._aside_parked = True
        try:
            if hasattr(prep, "_park_arrays"):
                parked, host_parked = prep._park_arrays(
                    (basis_arr, local_arr, b_arr), tag="forces_closure_aside", kind="closure",
                )
                use_prep = True
            else:
                live_host = prep._live_host_bytes(exclude_closure=True) if hasattr(prep, "_live_host_bytes") else 0.0
                parked = ParkedArraySet.park(
                    (basis_arr, local_arr, b_arr), mesh=getattr(prep, "mesh", None),
                    live_host_bytes=live_host, tag="forces_closure_aside", delete=True,
                )
                host_parked = float(parked.host_bytes)
                use_prep = False
                if host_parked > 0.0 and hasattr(prep, "_closure_aside_host_bytes"):
                    prep._closure_aside_host_bytes = float(getattr(prep, "_closure_aside_host_bytes", 0.0)) + host_parked
        except BaseException:
            self._aside_parked = False
            if not (isinstance(local_arr, jax.Array) and local_arr.is_deleted()):
                self.local = local_arr
            if not (isinstance(b_arr, jax.Array) and b_arr.is_deleted()):
                self.b = b_arr
            raise
        del basis_arr, local_arr, b_arr
        try:
            yield
        finally:
            self._aside_parked = False
            if use_prep:
                basis, self.local, self.b = prep._restore_arrays(parked, host_parked, kind="closure")
            else:
                if host_parked > 0.0 and hasattr(prep, "_closure_aside_host_bytes"):
                    prep._closure_aside_host_bytes = max(
                        0.0, float(getattr(prep, "_closure_aside_host_bytes", 0.0)) - host_parked,
                    )
                basis, self.local, self.b = parked.restore(consume=True)
            new_atoms = replace(atoms, basis=basis)
            self.crystal = replace(self.crystal, atoms=new_atoms)
            if getattr(prep, "crystal", None) is not None:
                prep.crystal = replace(prep.crystal, atoms=new_atoms)
            if getattr(prep, "potentials", None) is not None:
                prep.potentials.crystal = prep.crystal if prep.crystal is not None else self.crystal
            if getattr(prep, "_atoms_set0", None) is atoms:
                prep._atoms_set0 = new_atoms
            if getattr(prep, "_atoms_set1", None) is atoms:
                prep._atoms_set1 = new_atoms

    def __call__(self, pulls, row: int, orbitals: Orbitals, weight) -> tuple:
        """``(open, slope, dE/dV (n_r,), dE/dR (atoms with projectors, 3))``.

        ``pulls``: the stack of ``s_kappa``, weights of q included, in rows ``row .. row + 3``; ``weight``
        ``(n_k, n)`` that of every orbital, everything included.
        """
        prep, mesh, crystal, atoms = self.prep, self.prep.mesh, self.crystal, self.crystal.atoms
        own = orbitals.energy - (orbitals.pad(prep.shift) if np.any(prep.shift) else 0.0)
        e_dev = everywhere(own + crystal.levels.top_ry, mesh)
        w_dev = everywhere(weight, mesh)
        real = bool(getattr(orbitals, "real_gamma", False) and self.partner is not None and self.real_couplings)
        how = dict(plan=self.plan, real_gamma=real, partner=self.partner if real else None)
        s_of = lambda iq, lowest: jnp.concatenate([pulls.get(row + kappa, range(iq, iq + 1)) for kappa in range(lowest, 4)])
        n_own, n_s = (int(d) for d in atoms.index.addressable_shards[0].data.shape)
        n_mix, n_local, n_r = int(self.c.shape[2]), int(self.local.shape[1]), int(np.prod(crystal.grid))
        b_tail, c_tail = tuple(int(d) for d in self.b.shape[1:]), tuple(int(d) for d in self.c.shape[1:])
        eff_budget = _eff_budget(prep)
        half_est = float(n_own) * 8.0 * float(n_s) * 3.0 * float(atoms.rank)
        park_for_pulled = (
            bool(prep.aside_needed(need_bytes=half_est))
            if hasattr(prep, "aside_needed")
            else _aside_needed(prep)
        )
        pulled_targets = self._pulled_park_targets(orbitals)
        parked_bytes = self._resident_targets_bytes(pulled_targets) if park_for_pulled else 0.0
        free_raw = memory.room_or_none(bucketed=True)               # the least of all ranks, in steps: it sets compiled shapes
        budget_f = float(getattr(prep, "device_budget", 0.0) or 0.0) or eff_budget
        # Guardrail #2: keep k_pass = 1 whenever it fits after parking (local, b, c) & orbitals,
        # while anchoring half's pass ceiling to eff_budget (GW Dyson ceiling).
        free_pass = (
            eff_budget
            if free_raw is None
            else min(eff_budget, free_raw + parked_bytes)
        )
        # Keep few & _SPHERE_SHARE sized from real free room (capped at device_budget) so cards with
        # headroom avoid 2x extra closure_on_atoms 3D-FFT passes and small GEMM K-dims, while tight
        # cards shrink automatically via free_raw.
        self.room = eff_budget if free_raw is None else min(budget_f, float(free_raw) / FORCES_CLOSURE_FREE)
        # Atoms of a rank in one pass over the fields, and of these at a time in the passes over the orbitals.
        many = self._parts(n_own, 8.0 * n_s * 3 * int(atoms.rank), FORCES_PASS_FRAC * free_pass)
        few = self._parts(many, 8.0 * n_s * 2 * len(bte._GROUPS) * n_mix**2 * n_local, FORCES_ATOMS_FRAC * self.room)
        put = lambda x: everywhere(np.int32(x), mesh)
        e_ref, done = everywhere(np.float64(crystal.levels.top_ry), mesh), 0
        for start in self._starts(n_own, many):
            # L4-f: park (local, b, c) + orbitals during _pulled, restoring AFTER _pulled while fields is off GPU.
            park_handle = (
                self._park_slots(pulled_targets, tag="forces_closure_pulled_aside", kind="other")
                if park_for_pulled else None
            )
            half = None
            try:
                half, *grid = self._pulled(s_of, put(start), many, with_table=done == 0)
                with prep.fields_aside(least=0.1):                  # done with for this pass
                    self._restore_slots(park_handle)
                    spheres = (atoms.index, self.hamiltonian.projectors.position, self.local)
                    row_ctx = orbitals.temp_rows() if hasattr(orbitals, "temp_rows") else nullcontext(orbitals.rows)
                    with row_ctx as orb_rows:
                        operands = (orb_rows, self.index, self.k_crys, e_dev, w_dev, self.hamiltonian)
                        if done == 0:
                            table, mode, constant = grid
                            stream = dict(g_grid=crystal.g_grid, g_tables=crystal.g_tables) if mode.startswith("stream_") else {}
                            rows, (v_bar, beta_bar, value) = bte.closure_orbital_pull(
                                mesh, *operands, table, table_mode=mode, **how, **stream)
                            safe_delete(table)
                            value, beta_bar = float(here(value)), self._blocks(beta_bar)
                            b_bar = np.zeros((beta_bar.shape[0], n_own, *b_tail))
                            c_bar = np.zeros((beta_bar.shape[0], n_own, *c_tail))
                        for at in self._starts(many, few):
                            first, skip = start + at, max(0, done - start - at)     # the last part starts early, repeats left out
                            if skip >= few:
                                continue
                            on_atoms = partial(bte.closure_on_atoms, mesh, *operands, e_ref, put(first), few, spheres, n_mix, **how)
                            rho = on_atoms()
                            x, b_part, c_part, v_part = bte.atom_matrices_program(mesh, n_r, few)(
                                put(first), put(at), half, constant, atoms.index, atoms.basis, self.b, self.c, self.local, rho)
                            safe_delete(rho)
                            if skip:
                                x = x * jnp.tile((jnp.arange(few) >= skip) * 1.0, int(mesh.size)).reshape(-1, *(1,) * (x.ndim - 1))
                            more, (v_more, beta_more) = on_atoms(x=x)
                            safe_delete(x)
                            rows, v_bar = tuple(a + b for a, b in zip(rows, more)), v_bar + v_more
                            beta_bar = beta_bar + self._blocks(beta_more)
                            b_bar[:, first:first + few], c_bar[:, first:first + few] = self._blocks(b_part), self._blocks(c_part)
                            value += float(np.sum(np.asarray(collectives.gather_to_host(v_part)).reshape(-1, few)[:, skip:]))
                            done = first + few
            finally:
                safe_delete(half)
                self._restore_slots(park_handle)
        safe_delete(constant)
        self._agrees(value, pulls, row)
        b_bar[:, :, :beta_bar.shape[2]] += beta_bar                 # V_NL psi in the orbital functions
        b_bar, c_bar = (a.reshape(-1, *a.shape[2:]) for a in (b_bar, c_bar))
        moved, potential = [], jnp.zeros(crystal.grid)
        for i, z in self._projectors():                             # every rank runs the same programs
            df, dv = self.backward(z, self.v0, jnp.asarray(b_bar[i]), jnp.asarray(c_bar[i]), self.momentum, *self.args[i])
            moved, potential = [*moved, df], jax.block_until_ready(potential + dv)  # nothing from places behind the last atom
        force = np.zeros((self.share.n_atoms, 3))
        for a, df in zip(self.share.own, moved):
            if a is not None:
                force[a] = np.asarray(df)
        force, potential = (np.asarray(collectives.psum_replicate(np.asarray(x), mesh)) for x in (force, potential))
        return (*rows, (np.asarray(here(v_bar)) + potential).reshape(-1), force)

    @staticmethod
    def _parts(n: int, size: float, room: float) -> int:
        """How many of ``n`` atoms with matrices of ``size`` bytes fit into ``room``, in equal parts."""
        fit = max(1, min(n, int(room / size)))
        return -(-n // -(-n // fit))

    @staticmethod
    def _starts(n: int, size: int) -> list:
        """Parts of one size, for one compiled program: the last one starts early."""
        return [min(i, n - size) for i in range(0, n, size)]

    def _pulled(self, s_of, first, count: int, *, with_table: bool) -> tuple:
        """The matrices ``s_of(iq)`` between the fields, summed over q, for the atoms and (``with_table``) the grid.

        ``half``: the pull of ``count`` atoms of every rank between all points of their spheres and their bases
        ``(atom, s, 3, r)``; then the table on the grid, its form, and the pull of a constant field.
        """
        from common.q_store import is_q_store
        prep, mesh, crystal, atoms = self.prep, self.prep.mesh, self.crystal, self.crystal.atoms
        fields, n_s = prep.potentials, int(atoms.index.shape[1])
        # Direct _pulled calls also park (local, b, c) when not already parked by __call__.
        direct_park = (
            self._park_slots([(self, "local"), (self, "b"), (self, "c")], tag="forces_closure_pulled_aside", kind="other")
            if _aside_needed(prep) else None
        )
        try:
            half = jnp.zeros((mesh.size * count, n_s, 3, int(atoms.basis.shape[2])), device=NamedSharding(mesh, btf._AT_SHARD_4D))
            acc = btf.empty_pull_for_crystal(mesh, replace(crystal, atoms=None)) if with_table else None
            fields_is_qs = is_q_store(prep.fields)
            fields_chunked = bool(hasattr(prep, "fields_is_chunked") and prep.fields_is_chunked())
            stream_chunks = bool(hasattr(prep, "fields_chunks") and fields_chunked)
            fields_own_slice = fields_is_qs or isinstance(prep.fields, jax.Array)
            fields_raw = getattr(prep.fields, "raw", None) if fields_is_qs else prep.fields
            for iq in range(prep.n_q):                                  # where q = -q two real fields share a transform
                paired = bool(prep.real[iq])
                waves = fields.waves(iq)[0]
                s = s_of(iq, 0 if with_table else 1)
                block = fields._block_units(paired, 8.0)
                on_spheres = 8.0 * 4 * 2 * 2 * block * count * mesh.size * n_s      # there, and at the owners
                try:
                    if stream_chunks:
                        f_shape = prep.fields_1q_shape()
                        turned_dt = np.float64 if paired else np.complex128
                        n_turned = 1 + int(s.shape[0])
                        for start, n_rows in fields.row_parts(SimpleNamespace(shape=f_shape), paired):
                            many = max(1, min(-(-n_rows // ((2 if paired else 1) * block)),
                                              int(_SPHERE_SHARE * self.room / on_spheres)))
                            turned = jnp.zeros(
                                (n_turned, int(mesh.size) * n_rows, int(f_shape[2])),
                                turned_dt, device=NamedSharding(mesh, ROWS),
                            )
                            try:
                                for c_lo, _valid_loc, chunk_loc, f_c, owned in prep.fields_chunks(iq):
                                    try:
                                        turned = _turned_rows_chunk_program(mesh, paired, n_rows, chunk_loc)(
                                            turned, f_c, s, start, everywhere(np.int32(c_lo), mesh),
                                        )
                                    finally:
                                        if owned:
                                            safe_delete(f_c)
                                if with_table:
                                    acc = btf.turned_pull_program(mesh, fields.plan, fields.pull_block_size(paired), paired)(
                                        acc, turned, waves)
                                half = btf.half_pull_program(mesh, fields.plan, block, many, paired, count)(
                                    half, turned, waves, atoms.index, atoms.basis, first)
                            finally:
                                safe_delete(turned)
                    else:
                        f = prep.fields.get_device(iq, iq + 1) if fields_is_qs else prep.fields[iq:iq + 1]
                        try:
                            for start, n_rows in fields.row_parts(f, paired):
                                many = max(1, min(-(-n_rows // ((2 if paired else 1) * block)),
                                                  int(_SPHERE_SHARE * self.room / on_spheres)))
                                turned = btf.turned_rows_program(mesh, paired, n_rows)(f, s, start)
                                try:
                                    if with_table:
                                        acc = btf.turned_pull_program(mesh, fields.plan, fields.pull_block_size(paired), paired)(
                                            acc, turned, waves)
                                    half = btf.half_pull_program(mesh, fields.plan, block, many, paired, count)(
                                        half, turned, waves, atoms.index, atoms.basis, first)
                                finally:
                                    safe_delete(turned)
                        finally:
                            if fields_own_slice:
                                safe_delete_owned(f, fields_raw)
                finally:
                    s = None
            if not with_table:
                return (half,)
            table_g, constant = btf.finish_and_fold_pull_g_program(mesh, crystal.g_grid, False, with_constant=True)(
                acc, None, np.float64(crystal.long_waves))
            channels = btf.THETA_COMPRESSED_42 if self.compressed == "ch42" else btf.THETA_COMPRESSED_65
            on_grid = 8 * channels * int(np.prod(crystal.grid)) <= _TABLE_SHARE * _eff_budget(prep)
            make = btf.expand_table_g_value_to_rbox_program if on_grid else btf.compress_pull_table_g_program
            table = make(mesh, crystal.g_grid, self.compressed == "ch42")(table_g, crystal.g_tables)
            safe_delete(table_g)
            return half, table, self.compressed if on_grid else "stream_" + self.compressed, constant
        finally:
            self._restore_slots(direct_park)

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
