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
from common.host_spill import (
    release_spill_tree,
    restore_tree_from_host,
    safe_delete,
    safe_delete_owned,
    spill_tree_to_host,
)

from .. import (
    band_tail_algebra as algebra,
    band_tail_electrons as bte,
    band_tail_fields as btf,
    band_tail_moments as btm,
    band_tail_orbitals as bto,
)
from ..band_tail_crystal import _ProjectorRows, _Share, everywhere, here
from ..band_tail_orbitals import ShardedProjectors
from .planewaves import Orbitals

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
#: Share of the device budget compressed real-space ``table_r`` may take before Regime B streaming.
_TABLE_RBOX_SHARE = 0.15
#: Optional hard byte cap override for compressed ``table_r`` (test hook to force Regime B streaming).
_TABLE_RBOX_CAP_BYTES: int | None = None
#: Share of the device budget below which single-group ``(half, b, c)`` replicate unpadded on device.
_REPLICATED_ATOMS_SHARE = 0.12
#: Share of available device room above which cached dual-reuse base tables spill to host across stages.
_DUAL_REUSE_ROOM_SHARE = 0.10
#: Largest relative difference of the two ways to the closure's value.
_VALUE_ERROR = 1.0e-2


def _owns_pull_get(pulls_obj) -> bool:
    """True when ``pulls_obj.get(...)`` returns an owned copy (real ``Stack``/``Joined``), not a borrowed view."""
    return hasattr(pulls_obj, "store") or hasattr(pulls_obj, "parts")


def _tree_device_bytes(tree, mesh) -> float:
    """Per-device bytes of live ``jax.Array`` leaves in ``tree``."""
    p_sz = max(1, int(mesh.size))
    total = 0.0
    for leaf in jax.tree.leaves(tree):
        if isinstance(leaf, jax.Array) and not leaf.is_deleted():
            sh = getattr(leaf, "sharding", None)
            if sh is not None and hasattr(sh, "shard_shape"):
                total += float(int(np.prod(sh.shard_shape(leaf.shape))) * int(leaf.dtype.itemsize))
            else:
                total += float(leaf.nbytes) / float(p_sz)
    return total


def _gather_atoms_replicated(arr, n_at: int, mesh) -> tuple[jax.Array, bool]:
    """Gather a leading-axis ``P(('x', 'y'), ...)`` atom array to replicated ``P()`` ``(n_at, ...)``.

    Routes multi-rank device gathers through :func:`common.collectives.all_gather_leading_device`
    and returns ``(replicated, owns_buffer)`` so callers never delete a buffer aliased to ``arr``.
    """
    rep_sh = NamedSharding(mesh, P())
    local_devs = list(mesh.local_devices)
    if len(local_devs) == 1:
        gathered = collectives.all_gather_leading_device(arr.addressable_data(0), n_at, mesh)
        out = collectives.put_local_device_shards(gathered.shape, rep_sh, [(local_devs[0], gathered)])
        return out, int(mesh.size) > 1
    out = collectives.device_put_process_local(
        np.ascontiguousarray(np.asarray(collectives.gather_to_host(arr))[:n_at]), rep_sh)
    return out, True


@lru_cache(maxsize=12)
def _scale_add_program(mesh, spec: P, has_delta: bool):
    """Sharding-preserving ``scale * base`` or ``scale * base + delta`` (donating ``delta``) on ``spec``."""
    from jax import shard_map

    if has_delta:
        def _scale_add_local(base, scale, delta):
            return scale * base + delta

        fn = shard_map(_scale_add_local, mesh=mesh, in_specs=(spec, P(), spec), out_specs=spec, check_vma=False)
        return jax.jit(fn, out_shardings=NamedSharding(mesh, spec), donate_argnums=(2,))
    def _scale_local(base, scale):
        return scale * base

    fn = shard_map(_scale_local, mesh=mesh, in_specs=(spec, P()), out_specs=spec, check_vma=False)
    return jax.jit(fn, out_shardings=NamedSharding(mesh, spec))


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

    def __init__(self, prep, setup, spheres, *, field=None):
        self.prep, crystal, mesh = prep, prep.crystal, prep.mesh
        self.crystal, ham = crystal, crystal.hamiltonian
        grid, put = crystal.grid, lambda a: everywhere(np.asarray(a), mesh)
        # Share SphereBoxPlan and sphere indices/k_crys/partner from MeanField when available.
        mf_share = getattr(prep, "_meanfield_share", None)
        if field is not None:
            self.plan = field.plan
            self.index = field.index
            self.k_crys = field.k_crys
            self._partner = (
                field._partner if field._partner is not None
                else (put(spheres.partner) if spheres.partner is not None else None)
            )
        elif mf_share is not None and mf_share[0] == id(spheres):
            _, self.plan, self.index, self.k_crys, shared_partner = mf_share
            self._partner = (
                shared_partner if shared_partner is not None
                else (put(spheres.partner) if spheres.partner is not None else None)
            )
        else:
            self.plan, idx_np = SphereBoxPlan.from_gvecs_with_index(spheres.g, grid, spheres.live)
            self.index = put(idx_np)
            self.k_crys = put(spheres.k_crys)
            self._partner = put(spheres.partner) if spheres.partner is not None else None
        flat_box = np.where(
            spheres.live,
            np.ravel_multi_index(tuple(np.moveaxis(spheres.g % np.asarray(grid), -1, 0)), grid),
            int(np.prod(grid)),
        )
        self._alias_free = bool(btf.is_alias_free_wfn_grid(flat_box, grid))
        proj = ham.projectors
        cir_attr = getattr(proj, "couplings_is_real", None)
        if cir_attr is not None:
            self._couplings_is_real = bool(cir_attr)
        elif proj is None:
            self._couplings_is_real = True
        else:
            c_raw = getattr(proj, "coupling", None)
            if c_raw is None:
                self._couplings_is_real = False
            elif not np.issubdtype(np.dtype(c_raw.dtype), np.complexfloating):
                self._couplings_is_real = True
            else:
                c_h = np.asarray(
                    collectives.gather_to_host(c_raw) if isinstance(proj, ShardedProjectors) else here(c_raw)
                )
                c_max = float(np.max(np.abs(c_h))) if c_h.size else 0.0
                self._couplings_is_real = c_max == 0.0 or float(np.max(np.abs(c_h.imag))) <= 1.0e-12 * c_max

        # The projectors of this rank's atoms and their powers, reused from ForceGroundCache when present.
        cart_np = np.asarray(here(ham.cart), dtype=np.float64)
        self._sharded_proj = isinstance(proj, ShardedProjectors)
        if self._sharded_proj:
            n_at_p = int(proj.n_atoms)
            index_pad = np.asarray(collectives.gather_to_host(proj.index), dtype=np.int32)
            count_pad = np.asarray(collectives.gather_to_host(proj.counts), dtype=np.int32).copy()
            count_pad[n_at_p:] = 0
            index_all, count_all = index_pad[:n_at_p], count_pad[:n_at_p]
            self._owns_cover = False
            if proj.cover is None and bto._proj_mode_and_chunk(ham, mesh)[0] == "sharded_hoisted":
                cov_np = bto.build_projector_cover(index_pad, count_pad, int(np.prod(grid)))
                if cov_np is not None:
                    proj = replace(proj, cover=everywhere(cov_np, mesh))
                    self._owns_cover = True
            self.hamiltonian = btm.Hamiltonian(
                everywhere(here(ham.g_cart), mesh),
                everywhere(here(ham.cart), mesh),
                everywhere(here(ham.v_scf), mesh),
                proj,
            )
        else:
            index_all, cover = (np.asarray(here(x)) for x in (proj.index, proj.cover))
            count_all = np.bincount(cover[cover < index_all.size] // index_all.shape[1], minlength=len(index_all))
            self.hamiltonian = jax.tree.map(lambda a: everywhere(here(a), mesh), ham)

        t = jnp.sum(jnp.asarray(here(ham.g_cart)) ** 2, axis=0).reshape(grid)
        self.v0 = jnp.asarray(here(ham.v_scf)) - crystal.levels.top_ry
        self.powers, self.backward = _powers_program(grid)

        cache = getattr(prep, "_ground_cache", None)
        use_cache = (
            cache is not None
            and cache.share is not None
            and cache.rows is not None
            and cache.z_own_host is not None
            and cache.b_own_host is not None
            and cache.c_own_host is not None
            and cache.indices_own is not None
            and cache.counts_own is not None
            and cache.couplings_own is not None
            and cache.setup is setup
            and int(cache.share.n_atoms) == int(setup.atom_tau.shape[0])
        )
        if use_cache:
            self.share = share = cache.share
            self.rows = rows = cache.rows
            cells = jnp.asarray(np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid), jnp.int32)
            self.momentum = jnp.asarray(rows.g @ cart_np)
            z_host = cache.z_own_host
            couplings = cache.couplings_own
            self.own = [
                (a, np.asarray(z_host[i]), (
                    cells, t, jnp.asarray(cache.indices_own[i]),
                    jnp.asarray(cache.counts_own[i]), jnp.asarray(couplings[i]),
                ))
                for i, a in enumerate(share.own)
            ]
            b_loc = np.asarray(cache.b_own_host, dtype=np.float64)
            c_loc = np.asarray(cache.c_own_host, dtype=np.float64)
        else:
            self.share = share = _Share.of(int(setup.atom_tau.shape[0]), mesh)
            self.rows = rows = _ProjectorRows.of(setup, grid, cart_np, 4.0 * float(prep.wfn.ecutwfc))
            z, couplings = rows.atoms_batch(share.own)
            cells = jnp.asarray(np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid), jnp.int32)
            self.momentum = jnp.asarray(rows.g @ cart_np)
            self.own = [
                (a, np.asarray(z[i]), (
                    cells, t, jnp.asarray(index_all[a or 0]),
                    jnp.asarray(count_all[a or 0]), jnp.asarray(couplings[i]),
                ))
                for i, a in enumerate(share.own)
            ]
            made = [self.powers(jnp.asarray(z_i), self.v0, *args) for _, z_i, args in self.own]
            live_own = np.array([a is not None for a, _, _ in self.own], dtype=bool)
            b_loc = np.stack([np.asarray(x[0], dtype=np.float64) for x in made], axis=0)
            c_loc = np.stack([np.asarray(x[1], dtype=np.float64) for x in made], axis=0)
            if not live_own.all():
                b_loc = np.where(live_own[:, None, None], b_loc, 0.0)
                c_loc = np.where(live_own[:, None, None, None, None, None], c_loc, 0.0)

        p_sz = int(mesh.size)
        local_devs = list(mesh.local_devices)
        ranks = max(1, p_sz // max(1, len(local_devs)))
        sh_b = NamedSharding(mesh, P(("x", "y"), None, None))
        sh_c = NamedSharding(mesh, P(("x", "y"), None, None, None, None, None))
        if ranks > 1 and len(local_devs) == 1:
            self.b_own = collectives.put_local_device_shards(
                (p_sz * int(b_loc.shape[0]), *b_loc.shape[1:]), sh_b, [(local_devs[0], b_loc)])
            self.c_own = collectives.put_local_device_shards(
                (p_sz * int(c_loc.shape[0]), *c_loc.shape[1:]), sh_c, [(local_devs[0], c_loc)])
        elif ranks == 1:
            self.b_own = collectives.device_put_process_local(
                btf._pad_leading_to_mesh(b_loc, p_sz, pad_val=0.0), sh_b)
            self.c_own = collectives.device_put_process_local(
                btf._pad_leading_to_mesh(c_loc, p_sz, pad_val=0.0), sh_c)
        else:
            b_all = np.asarray(share.gather([b_loc[i] for i in range(len(self.own))]), dtype=np.float64)
            c_all = np.asarray(share.gather([c_loc[i] for i in range(len(self.own))]), dtype=np.float64)
            self.b_own = collectives.device_put_process_local(
                btf._pad_leading_to_mesh(b_all, p_sz, pad_val=0.0), sh_b)
            self.c_own = collectives.device_put_process_local(
                btf._pad_leading_to_mesh(c_all, p_sz, pad_val=0.0), sh_c)
        self._b_host: np.ndarray | None = None
        self._c_host: np.ndarray | None = None
        self._dual_reuse: dict | None = None
        rel_gc = getattr(prep, "release_ground_cache", None)
        if callable(rel_gc):
            rel_gc()

    def register_dual_reuse(
        self, base_pulls, base_row: int, target_pulls, target_row: int, *,
        scale: float, delta_qs: tuple[int, ...] = (),
    ) -> None:
        """Register linear dual-forces field-pass reuse from ``(base_pulls, base_row)`` to ``(target_pulls, target_row)``.

        When ``Closure(target_pulls, target_row, ...)`` runs first on ``n_groups == 1``, computes
        ``(table, constant, half)`` once for ``(base_pulls, base_row)``, caches it for the later
        ``Closure(base_pulls, base_row, ...)`` call, and forms the target tables via
        ``scale * base + delta(delta_qs)`` (skipping ``N_q - len(delta_qs)`` full ``N_mu`` passes).
        """
        self.clear_dual_reuse()
        self._dual_reuse = {
            "base_key": (id(base_pulls), int(base_row)),
            "target_key": (id(target_pulls), int(target_row)),
            "base_pulls": base_pulls,
            "base_row": int(base_row),
            "scale": float(scale),
            "delta_qs": tuple(int(q) for q in delta_qs),
            "cached": None,
            "cached_atoms_id": None,
            "spilled": False,
        }

    def clear_dual_reuse(self) -> None:
        """Deterministically free any cached dual-forces ``(table, constant, half)`` buffers (device or host)."""
        plan = getattr(self, "_dual_reuse", None)
        self._dual_reuse = None
        if plan is None:
            return
        cached = plan.get("cached")
        plan["cached"] = None
        plan["cached_atoms_id"] = None
        if cached is not None:
            t_base, _, c_base, h_base = cached[:4]
            release_spill_tree((t_base, c_base, h_base))

    def _park_dual_reuse_base(self, reuse: dict, t_base, table_mode: str, c_base, h_base,
                              use_replicated: bool, atoms_id: int) -> None:
        """Keep dual-reuse base tables on device if <= 10% of room, else host-spill so HBM peak never grows."""
        from lxkit import memory

        room = memory.room_or_none(bucketed=True)
        if room is None:
            room = getattr(self.prep, "device_budget", None)
        reuse_bytes = _tree_device_bytes((t_base, c_base, h_base), self.prep.mesh)
        if room is not None and float(room) <= 0.0:
            safe_delete(t_base, c_base, h_base)
            reuse["cached"] = None
            reuse["cached_atoms_id"] = None
            reuse["spilled"] = False
            return
        if room is not None and reuse_bytes > _DUAL_REUSE_ROOM_SHARE * float(room):
            t_sp, c_sp, h_sp = spill_tree_to_host((t_base, c_base, h_base))
            reuse["cached"] = (t_sp, table_mode, c_sp, h_sp, bool(use_replicated))
            reuse["cached_atoms_id"] = int(atoms_id)
            reuse["spilled"] = True
            return
        reuse["cached"] = (t_base, table_mode, c_base, h_base, bool(use_replicated))
        reuse["cached_atoms_id"] = int(atoms_id)
        reuse["spilled"] = False

    def _scale_and_add_field_tables(
        self, table_base, table_mode: str, const_base, half_base, *,
        scale: float, scatter_atoms: bool, delta_parts=None,
    ) -> tuple:
        """Linearly combine ``scale * base (+ delta)`` preserving exact shardings of ``(table, const, half)``."""
        mesh = self.prep.mesh
        scale_dev = collectives.device_put_process_local_cached(
            np.float64(scale), NamedSharding(mesh, P()))
        table_spec = btf._G_SHARD if table_mode.startswith("stream_") else P()
        half_spec = btf._AT_SHARD_4D if scatter_atoms else P()
        has_delta = delta_parts is not None
        if has_delta:
            t_d, c_d, h_d = delta_parts
            t_out = _scale_add_program(mesh, table_spec, True)(table_base, scale_dev, t_d)
            c_out = _scale_add_program(mesh, P(), True)(const_base, scale_dev, c_d)
            h_out = _scale_add_program(mesh, half_spec, True)(half_base, scale_dev, h_d)
        else:
            t_out = _scale_add_program(mesh, table_spec, False)(table_base, scale_dev)
            c_out = _scale_add_program(mesh, P(), False)(const_base, scale_dev)
            h_out = _scale_add_program(mesh, half_spec, False)(half_base, scale_dev)
        return t_out, c_out, h_out

    def release(self) -> None:
        """Release transient device-side cover/b_own/c_own and dual-reuse buffers owned by this closure."""
        self.clear_dual_reuse()
        if getattr(self, "_owns_cover", False):
            proj = getattr(getattr(self, "hamiltonian", None), "projectors", None)
            if proj is not None and getattr(proj, "cover", None) is not None:
                safe_delete(proj.cover)
                self.hamiltonian = self.hamiltonian._replace(projectors=replace(proj, cover=None))
            self._owns_cover = False
        safe_delete(getattr(self, "b_own", None), getattr(self, "c_own", None))
        self.b_own = self.c_own = None

    @property
    def b(self) -> np.ndarray:
        """Lazily gather host ``b (n_atoms, n_x, n_s)`` (only needed for ``n_groups > 1`` fallback)."""
        if self._b_host is None:
            self._b_host = np.asarray(collectives.gather_to_host(self.b_own), dtype=np.float64)[:self.share.n_atoms]
        return self._b_host

    @property
    def c(self) -> np.ndarray:
        """Lazily gather host ``c (n_atoms, 3, p, p, n_x, n_x)`` (only needed for ``n_groups > 1`` fallback)."""
        if self._c_host is None:
            self._c_host = np.asarray(collectives.gather_to_host(self.c_own), dtype=np.float64)[:self.share.n_atoms]
        return self._c_host

    def _atoms_host_arrays(self, atoms=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return host ``(index, position, basis)`` for both ``ShardedAtoms`` and legacy ``Atoms``."""
        atoms = self.crystal.atoms if atoms is None else atoms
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

    def _extract_parts_host(self, parts_dev, n_at: int, *, use_replicated: bool, local_1: bool) -> tuple:
        """Extract ``(v_bar, beta_bar, b_bar, c_bar, value)`` to host NumPy and free device outputs."""
        v_bar_d, beta_bar_d, b_bar_d, c_bar_d, val_d = parts_dev
        v_bar = np.asarray(here(v_bar_d))
        if self._sharded_proj:
            beta_bar = (np.asarray(beta_bar_d.addressable_data(0))
                        if local_1 else np.asarray(collectives.gather_to_host(beta_bar_d))[:n_at])
        else:
            beta_bar = np.asarray(here(beta_bar_d))
        if use_replicated:
            b_bar = np.asarray(here(b_bar_d))
            c_bar = np.asarray(here(c_bar_d))
        else:
            b_bar = (np.asarray(b_bar_d.addressable_data(0))
                     if local_1 else np.asarray(collectives.gather_to_host(b_bar_d))[:n_at])
            c_bar = (np.asarray(c_bar_d.addressable_data(0))
                     if local_1 else np.asarray(collectives.gather_to_host(c_bar_d))[:n_at])
        value = float(np.asarray(here(val_d)))
        safe_delete(v_bar_d, beta_bar_d, b_bar_d, c_bar_d, val_d)
        return v_bar, beta_bar, b_bar, c_bar, value

    def _finish_atom_backward(self, v_bar, beta_bar, b_bar, c_bar, *,
                              local_1: bool, use_local_bc: bool) -> tuple[np.ndarray, np.ndarray]:
        """Run per-atom ``self.backward`` on ``self.own`` and reduce ``(dE/dV, dE/dR)`` across ranks."""
        grid, mesh = self.crystal.grid, self.prep.mesh
        force, potential = np.zeros((self.share.n_atoms, 3)), np.zeros(grid)
        for i, (a, z, args) in enumerate(self.own):                 # every rank runs the same programs
            idx_own = i if use_local_bc else (a or 0)
            idx_beta = (i if local_1 else (a or 0)) if self._sharded_proj else (a or 0)
            b_a = b_bar[idx_own].copy()
            if a is not None:
                b_a[:beta_bar.shape[1]] += beta_bar[idx_beta]       # V_NL psi in the tables
            df, dv = self.backward(
                jnp.asarray(z), self.v0, jnp.asarray(b_a), jnp.asarray(c_bar[idx_own]),
                self.momentum, *args,
            )
            if a is not None:                                       # else a place behind the last atom
                force[a], potential = np.asarray(df), potential + np.asarray(dv)
        force, potential = (np.asarray(collectives.psum_replicate(x, mesh)) for x in (force, potential))
        return (v_bar + potential).reshape(-1), force

    def __call__(self, pulls, row: int, orbitals: Orbitals, weight) -> tuple:
        """``(open, slope, dE/dV (n_r,), dE/dR (atoms with projectors, 3))``.

        ``pulls``: the stack of ``s_kappa``, weights of q included, in rows ``row .. row + 3``; ``weight``
        ``(n_k, n)`` that of every orbital, everything included.
        """
        prep, mesh, crystal, ham = self.prep, self.prep.mesh, self.crystal, self.hamiltonian
        put = lambda a: everywhere(a, mesh)
        shift = getattr(prep, "shift", 0.0)
        own = orbitals.energy - (orbitals.pad(shift) if np.any(shift) else 0.0)
        e_dev = put(own + crystal.levels.top_ry)
        w_dev = put(weight)
        e_ref_dev = put(np.float64(crystal.levels.top_ry))
        use_real_gamma = bool(
            getattr(orbitals, "real_gamma", False)
            and self._partner is not None
            and self._couplings_is_real
            and not jnp.iscomplexobj(ham.v_scf)
        )
        operands = (orbitals.rows, self.index, self.k_crys, e_dev, w_dev, ham)
        atoms_src = (
            getattr(prep, "_atoms_set1", None)
            if (int(row) >= 4 and getattr(prep, "_atoms_set1", None) is not None)
            else (getattr(prep, "_atoms_set0", None) if getattr(prep, "_atoms_set0", None) is not None else crystal.atoms)
        )
        if isinstance(atoms_src, btf.ShardedAtoms):
            n_at, n_s, rank = int(atoms_src.n_atoms), int(atoms_src.n_s), int(atoms_src.rank)
        else:
            n_at, n_s, rank = (int(d) for d in atoms_src.basis.shape)
        per_atom = max(1, btf.half_pull_bytes(1, n_s, rank))
        group = max(1, min(n_at, int(_HALF_SHARE * prep.device_budget / per_atom)))
        group = -(-n_at // -(-n_at // group))                       # equal ones, for one compiled program
        n_groups = -(-n_at // group)
        local_1 = (len(mesh.local_devices) == 1)

        if n_groups == 1:
            half_bytes = 8 * n_at * n_s * 3 * rank
            b_bytes = 8 * n_at * int(np.prod(self.b_own.shape[1:]))
            c_bytes = 8 * n_at * int(np.prod(self.c_own.shape[1:]))
            use_replicated = (half_bytes + b_bytes + c_bytes) <= (_REPLICATED_ATOMS_SHARE * prep.device_budget)
            owned_temps: list = []
            b_use = c_use = atoms_use = None
            table_dev = constant = half0 = None
            try:
                if use_replicated:
                    # Fast unpadded replicated path: zero atom padding (e.g. 2->4, 38->48),
                    # zero all_to_all/all_gather inside lax.scan, and hoisted right_b!
                    if isinstance(atoms_src, btf.ShardedAtoms):
                        idx_rep, own_i = _gather_atoms_replicated(atoms_src.index, n_at, mesh)
                        if own_i:
                            owned_temps.append(idx_rep)
                        bas_rep, own_b = _gather_atoms_replicated(atoms_src.basis, n_at, mesh)
                        if own_b:
                            owned_temps.append(bas_rep)
                        if self._sharded_proj:
                            pos_rep, own_p = _gather_atoms_replicated(ham.projectors.position, n_at, mesh)
                            if own_p:
                                owned_temps.append(pos_rep)
                        else:
                            pos_h = crystal.atom_positions_for_waves()
                            if pos_h is None:
                                pos_h = here(ham.projectors.position)
                            pos_rep = put(np.asarray(pos_h, dtype=np.float64)[:n_at])
                            owned_temps.append(pos_rep)
                        atoms_use = btf.Atoms(idx_rep, pos_rep, bas_rep, None)
                    else:
                        idx_h, pos_h, bas_h = self._atoms_host_arrays(atoms_src)
                        idx_rep = put(idx_h)
                        owned_temps.append(idx_rep)
                        pos_rep = put(pos_h)
                        owned_temps.append(pos_rep)
                        bas_rep = put(bas_h)
                        owned_temps.append(bas_rep)
                        atoms_use = btf.Atoms(idx_rep, pos_rep, bas_rep, None)
                    b_use, own_bu = _gather_atoms_replicated(self.b_own, n_at, mesh)
                    if own_bu:
                        owned_temps.append(b_use)
                    c_use, own_cu = _gather_atoms_replicated(self.c_own, n_at, mesh)
                    if own_cu:
                        owned_temps.append(c_use)
                elif isinstance(atoms_src, btf.ShardedAtoms) and self._sharded_proj:
                    atoms_use = btf.Atoms(atoms_src.index, ham.projectors.position, atoms_src.basis, None)
                    b_use, c_use = self.b_own, self.c_own
                else:
                    idx_h, pos_h, bas_h = self._atoms_host_arrays(atoms_src)
                    p_sz = int(mesh.size)
                    idx_sh = collectives.device_put_process_local(
                        btf._pad_leading_to_mesh(idx_h, p_sz, 0), NamedSharding(mesh, btf._AT_SHARD_2D))
                    owned_temps.append(idx_sh)
                    pos_sh = collectives.device_put_process_local(
                        btf._pad_leading_to_mesh(pos_h, p_sz, 0.0), NamedSharding(mesh, btf._AT_SHARD_3D))
                    owned_temps.append(pos_sh)
                    bas_sh = collectives.device_put_process_local(
                        btf._pad_leading_to_mesh(bas_h, p_sz, 0.0), NamedSharding(mesh, btf._AT_SHARD_3D))
                    owned_temps.append(bas_sh)
                    atoms_use = btf.Atoms(idx_sh, pos_sh, bas_sh, None)
                    b_use, c_use = self.b_own, self.c_own

                reuse = getattr(self, "_dual_reuse", None)
                call_key = (id(pulls), int(row))
                if reuse is not None and call_key == reuse["target_key"]:
                    if reuse["scale"] == 0.0 and not reuse["delta_qs"]:
                        table_dev, table_mode, constant, half0, _ = self._table_and_first_half(
                            pulls, row, slice(0, n_at), atoms_use,
                            n_at_tot=n_at, keep_turned=False, scatter_atoms=(not use_replicated),
                            q_indices=(),
                        )
                    else:
                        t_base, table_mode, c_base, h_base, _ = self._table_and_first_half(
                            reuse["base_pulls"], reuse["base_row"], slice(0, n_at), atoms_use,
                            n_at_tot=n_at, keep_turned=False, scatter_atoms=(not use_replicated),
                        )
                        try:
                            if reuse["delta_qs"]:
                                t_d, _, c_d, h_d, _ = self._table_and_first_half(
                                    pulls, row, slice(0, n_at), atoms_use,
                                    n_at_tot=n_at, keep_turned=False, scatter_atoms=(not use_replicated),
                                    q_indices=reuse["delta_qs"],
                                    subtract_pulls=(reuse["base_pulls"], reuse["base_row"], reuse["scale"]),
                                )
                                try:
                                    table_dev, constant, half0 = self._scale_and_add_field_tables(
                                        t_base, table_mode, c_base, h_base,
                                        scale=reuse["scale"], scatter_atoms=(not use_replicated),
                                        delta_parts=(t_d, c_d, h_d),
                                    )
                                finally:
                                    safe_delete_owned(t_d, table_dev)
                                    safe_delete_owned(c_d, constant)
                                    safe_delete_owned(h_d, half0)
                            else:
                                table_dev, constant, half0 = self._scale_and_add_field_tables(
                                    t_base, table_mode, c_base, h_base,
                                    scale=reuse["scale"], scatter_atoms=(not use_replicated),
                                )
                            self._park_dual_reuse_base(
                                reuse, t_base, table_mode, c_base, h_base, use_replicated, id(atoms_src),
                            )
                        except BaseException:
                            safe_delete(t_base, c_base, h_base)
                            raise
                elif reuse is not None and call_key == reuse["base_key"] and reuse["cached"] is not None:
                    t_base, table_mode, c_base, h_base, cached_rep = reuse["cached"]
                    cached_atoms_id = reuse.get("cached_atoms_id")
                    was_spilled = bool(reuse.get("spilled", False))
                    reuse["cached"] = None
                    reuse["cached_atoms_id"] = None
                    self._dual_reuse = None
                    if cached_rep == bool(use_replicated) and cached_atoms_id == id(atoms_src):
                        if was_spilled:
                            table_dev, constant, half0 = restore_tree_from_host(
                                (t_base, c_base, h_base), consume=True,
                            )
                        else:
                            table_dev, constant, half0 = t_base, c_base, h_base
                    else:
                        release_spill_tree((t_base, c_base, h_base))
                        table_dev, table_mode, constant, half0, _ = self._table_and_first_half(
                            pulls, row, slice(0, n_at), atoms_use,
                            n_at_tot=n_at, keep_turned=False, scatter_atoms=(not use_replicated),
                        )
                else:
                    table_dev, table_mode, constant, half0, _ = self._table_and_first_half(
                        pulls, row, slice(0, n_at), atoms_use,
                        n_at_tot=n_at, keep_turned=False, scatter_atoms=(not use_replicated),
                    )
                is_stream = table_mode.startswith("stream_")
                rows_out, parts_dev = bte.closure_orbital_pull(
                    mesh, *operands,
                    table_dev, half0, atoms_use, b_use, c_use, e_ref_dev,
                    plan=self.plan, with_table=True,
                    real_gamma=use_real_gamma,
                    partner=self._partner if use_real_gamma else None,
                    atoms_sharded=(not use_replicated),
                    table_mode=table_mode,
                    g_grid=(crystal.g_grid if is_stream else None),
                    g_tables=(crystal.g_tables if is_stream else None),
                )
            finally:
                safe_delete(table_dev, half0, constant, e_dev, w_dev, e_ref_dev, *owned_temps)
            opened, slope = rows_out
            v_bar, beta_bar, b_bar_own, c_bar_own, value = self._extract_parts_host(
                parts_dev, n_at, use_replicated=use_replicated, local_1=local_1,
            )
            self._agrees(value, pulls, row)
            v_out, force = self._finish_atom_backward(
                v_bar, beta_bar, b_bar_own, c_bar_own,
                local_1=local_1, use_local_bc=(not use_replicated) and local_1,
            )
            return opened, slope, v_out, force

        if getattr(self, "_dual_reuse", None) is not None:
            self.clear_dual_reuse()
        atoms_idx_all, atoms_pos_all, atoms_bas_all = self._atoms_host_arrays(atoms_src)

        def _atoms_group(start: int):
            first = min(start, n_at - group)
            on, new = slice(first, first + group), first + np.arange(group) >= start
            index, position, basis = (x[on] for x in (atoms_idx_all, atoms_pos_all, atoms_bas_all))
            basis = basis if new.all() else basis * new[:, None, None]
            return on, new, btf.Atoms(put(index), put(position), put(basis), None)

        on0, new0, atoms0 = _atoms_group(0)
        table_dev, table_mode, constant, half0, kept_turned = self._table_and_first_half(
            pulls, row, on0, atoms0, n_at_tot=n_at, keep_turned=True, scatter_atoms=False)
        is_stream = table_mode.startswith("stream_")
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
                        atoms_sharded=False,
                        table_mode=(table_mode if with_table else None),
                        g_grid=(crystal.g_grid if (with_table and is_stream) else None),
                        g_tables=(crystal.g_tables if (with_table and is_stream) else None),
                    )
                finally:
                    safe_delete(half, b_dev, c_dev)
                    if with_table:
                        safe_delete(table_dev)
                        table_dev = None
                    if start > 0:
                        safe_delete(*jax.tree.leaves(atoms))
                v_np, beta_np, b_np, c_np, val_np = self._extract_parts_host(
                    parts_dev, n_at, use_replicated=True, local_1=local_1,
                )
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
        v_out, force = self._finish_atom_backward(
            v_bar, beta_bar, b_bar, c_bar, local_1=local_1, use_local_bc=False,
        )
        return opened, slope, v_out, force

    def _every_q(self, pulls, row: int, *, q_indices=None, subtract_pulls=None):
        """``(F, [s_0 .. s_3], waves, block, paired)``: where q = -q two real fields share a transform."""
        from common.q_store import is_q_store
        prep = self.prep
        iq_iter = range(prep.n_q) if q_indices is None else q_indices
        ops_face = algebra.face_ops(prep.mesh) if subtract_pulls is not None else None
        owns_pulls = _owns_pull_get(pulls)
        owns_base = _owns_pull_get(subtract_pulls[0]) if subtract_pulls is not None else False
        fields_for = getattr(prep, "fields_for", None)
        fields_qstore = is_q_store(getattr(prep, "fields", None))
        for iq in iq_iter:
            paired = bool(prep.real[iq])
            q_rng = range(iq, iq + 1)
            if subtract_pulls is not None:
                base_pulls, base_row, scale = subtract_pulls
                s = []
                for kappa in range(4):
                    s_k = pulls.get(row + kappa, q_rng)
                    b_k = base_pulls.get(base_row + kappa, q_rng)
                    try:
                        diff_k = ops_face.lin((1.0, s_k), (-float(scale), b_k))
                    finally:
                        if owns_pulls:
                            safe_delete(s_k)
                        if owns_base:
                            safe_delete(b_k)
                    s.append(diff_k)
            else:
                s = [pulls.get(row + kappa, q_rng) for kappa in range(4)]
            f_q = fields_for(q_rng) if callable(fields_for) else prep.fields[iq:iq + 1]
            try:
                yield (f_q, s, prep.potentials.waves(iq)[0], prep.potentials.pull_block_size(paired), paired)
            finally:
                if subtract_pulls is not None or owns_pulls:
                    safe_delete(*s)
                if fields_qstore:
                    safe_delete_owned(f_q, getattr(prep.fields, "raw", None))

    def _slice_waves_phase(self, waves, on: slice, n_at: int):
        if waves.phase is None or (on.start == 0 and on.stop == n_at):
            return waves
        return waves._replace(phase=everywhere(here(waves.phase)[on], self.prep.mesh))

    def _accum_half_q(
        self, half, fields, waves, on: slice, atoms, *,
        n_at_tot: int, block: int, paired: bool, functions: int, atoms_sharded: bool = False,
    ):
        """Accumulate one q-point's sphere half-pull onto ``half`` for atom slice ``on``."""
        prep, mesh, plan = self.prep, self.prep.mesh, self.prep.potentials.plan
        here_only = self._slice_waves_phase(waves, on, n_at_tot)
        tiles = -(-prep.n_mu // (mesh.size * (2 if paired else 1) * block))
        many = max(1, min(tiles, functions // block))
        try:
            return btf.half_pull_program(
                mesh, plan, block, many, paired, atoms_sharded=atoms_sharded,
            )(half, fields, here_only, atoms)
        finally:
            if here_only is not waves and here_only.phase is not None:
                safe_delete(here_only.phase)

    def _table_and_first_half(
        self, pulls, row: int, on0: slice, atoms0, *, n_at_tot: int, keep_turned: bool,
        scatter_atoms: bool = False, q_indices=None, subtract_pulls=None,
    ) -> tuple:
        """Compute ``(table_dev, table_mode, constant, half0, kept_turned)``.

        When ``n_blk == 1``, uses fused 1x-IFFT ``pull_program(..., with_half=True)``.
        When ``n_blk > 1`` (plane-block streaming), separates ``pull_program(..., with_half=False,
        return_turned=True)`` (``n_super = 1``, only ``n_blk`` ``fft_2z`` + ``psum_scatter``) from
        ``half_pull_program`` (4 IFFTs + wide ``h_bas`` GEMMs) to avoid ``n_super``-fold blowup.
        """
        prep, mesh, crystal, plan = self.prep, self.prep.mesh, self.crystal, self.prep.potentials.plan
        n_at0, n_s, rank = (int(d) for d in atoms0.basis.shape)
        size = (8.0 if prep.real.all() else 16.0) * 4 * float(np.prod(prep.fields.shape)) / mesh.size
        cache_turned = bool(keep_turned) and (size < _TURNED_SHARE * prep.device_budget)
        kept = [] if cache_turned else None
        acc = btf.empty_pull_for_crystal(mesh, replace(crystal, atoms=None))    # the atoms' part: half_pull
        half = jnp.zeros((mesh.size, n_at0, n_s, 3, rank), device=NamedSharding(mesh, _EACH))
        functions = int(_SPHERE_SHARE * prep.device_budget / (8.0 * 4 * 2 * 2 * n_at0 * n_s))
        _, _, n_blk = btf.choose_plane_blocks(
            crystal.g_grid.grid, 2, axis=crystal.g_grid.axis, n_channels=btf.ACC_G_ROWS)
        fuse_half = (n_blk == 1)
        for f, s, waves, block, paired in self._every_q(
            pulls, row, q_indices=q_indices, subtract_pulls=subtract_pulls,
        ):
            if fuse_half:
                waves0 = self._slice_waves_phase(waves, on0, n_at_tot)
                tiles = -(-prep.n_mu // (mesh.size * (2 if paired else 1) * block))
                many = max(1, min(tiles, functions // block))
                prog = btf.pull_program(
                    mesh, plan, block, paired, False,
                    return_turned=cache_turned, with_half=True, half_many=many,
                )
                try:
                    res = prog(acc, f, jnp.concatenate(s), waves0, atoms0, half)
                finally:
                    if waves0 is not waves and waves0.phase is not None:
                        safe_delete(waves0.phase)
                if cache_turned:
                    acc, half, turned_q = res
                    kept.append((turned_q, waves, block, paired))
                else:
                    acc, half = res
            else:
                prog = btf.pull_program(
                    mesh, plan, block, paired, False,
                    return_turned=True, with_half=False,
                )
                acc, turned_q = prog(acc, f, jnp.concatenate(s), waves, None)
                try:
                    half = self._accum_half_q(
                        half, turned_q, waves, on0, atoms0,
                        n_at_tot=n_at_tot, block=block, paired=paired,
                        functions=functions, atoms_sharded=scatter_atoms,
                    )
                finally:
                    if not cache_turned:
                        safe_delete(turned_q)
                if cache_turned:
                    kept.append((turned_q, waves, block, paired))
        table_g, constant = btf.finish_and_fold_pull_g_program(mesh, crystal.g_grid, False, with_constant=True)(
            acc, None, np.float64(crystal.long_waves))
        n_ch_val = btf.THETA_COMPRESSED_42 if self._alias_free else btf.THETA_COMPRESSED_65
        n_r = int(np.prod(crystal.grid))
        table_cap = (
            int(_TABLE_RBOX_CAP_BYTES)
            if _TABLE_RBOX_CAP_BYTES is not None
            else int(_TABLE_RBOX_SHARE * prep.device_budget)
        )
        if (8 * n_ch_val * n_r) > table_cap:
            table_dev = btf.compress_pull_table_g_program(
                mesh, crystal.g_grid, self._alias_free, with_slope=False)(table_g, crystal.g_tables)
            table_mode = "stream_ch42" if self._alias_free else "stream_ch65"
        else:
            table_dev = btf.expand_table_g_value_to_rbox_program(
                mesh, crystal.g_grid, self._alias_free)(table_g, crystal.g_tables)
            table_mode = "ch42" if self._alias_free else "ch65"
        safe_delete(table_g)
        half0 = btf.summed_half_pull_program(mesh, crystal.grid, scatter_atoms=scatter_atoms)(half, constant, atoms0)
        safe_delete(half)
        return table_dev, table_mode, constant, half0, kept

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
        mesh = self.prep.mesh
        owns_p = _owns_pull_get(pulls)
        owns_c = _owns_pull_get(self.prep.closure)
        made = 0.0
        col_abs_scale = 0.0
        elem_abs_scale = 0.0
        pulls_abs_sum = 0.0
        for rows in self.prep.groups:
            for kappa in range(4):
                s_k = pulls.get(row + kappa, rows)
                m_k = self.prep.closure.get(row + kappa, rows)
                try:
                    prod = jnp.conj(s_k) * m_k
                    col_r = jnp.real(algebra.column_sums(prod, mesh))
                    made += float(col_r.sum())
                    col_abs_scale += float(jnp.abs(col_r).sum())
                    elem_abs_scale += float(algebra.column_sums(jnp.abs(prod), mesh).sum())
                    pulls_abs_sum += float(algebra.column_sums(jnp.abs(s_k), mesh).sum())
                finally:
                    if owns_p:
                        safe_delete(s_k)
                    if owns_c:
                        safe_delete(m_k)
        if pulls_abs_sum == 0.0 and abs(value) <= 1.0e-12:
            self.prep.receipt.setdefault("closure_error", []).append(0.0)
            return
        abs_term_scale = col_abs_scale if col_abs_scale > 1.0e-12 * elem_abs_scale else elem_abs_scale
        denom = max(abs(made), abs_term_scale, 1.0e-12)
        error = abs(value - made) / denom
        self.prep.receipt.setdefault("closure_error", []).append(error)
        if error > _VALUE_ERROR:
            raise ValueError(
                f"GATE forces_closure: got: {value:.6e} Ry from the orbitals and {made:.6e} Ry from the "
                f"moments (scale {denom:.3e} Ry), {error:.1e} apart; want: at most {_VALUE_ERROR:.0e}; "
                "why: the force is the derivative of the first, the energy uses the second; fix: a defect, "
                "please report it.")
