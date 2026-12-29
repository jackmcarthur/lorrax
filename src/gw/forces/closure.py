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


@lru_cache(maxsize=16)
def _closure_orbital_pull_real_gamma_program(
    mesh,
    plan,
    proj_mode: str,
    a_chunk: int,
    with_table: bool = True,
    has_atoms: bool = True,
    max_batch: int = 64,
    micro_batch: int | None = None,
):
    """Real-gauge Gamma scalar closure pull: 2-for-1 FFTs, ``p = 1`` real spheres, even-projected AD."""
    from jax import lax
    from lxkit import ordered_psum, ordered_psum_scatter
    from psp.dft_operators import local_potential
    from runtime.tiles import static_cap_bytes, tile_units

    from .. import band_tail_orbitals as bto

    grid = tuple(int(v) for v in plan.fft_grid)
    n_r = int(np.prod(grid))
    rows_spec = P(None, ("x", "y"), None)
    rep = P()
    at_shard_3d = P(("x", "y"), None, None)

    def local(rows, index, partner, energy, weight, ham_t, table, half, atoms_t, b, c, e_ref):
        g_cart, cart, v_scf, proj_t = ham_t
        n_k, n, n_g_orb = (int(d) for d in rows.shape)
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n, dtype=jnp.int32)
        part_g = partner[0]
        zero_k = jnp.zeros(3, dtype=jnp.float64)

        hoisted_base = None
        if proj_mode == "sharded_hoisted":
            ic, pc, bc, cc, nc = proj_t
            ag = lambda x: lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
            hoisted_base = (ag(ic), ag(pc), ag(cc), ag(nc))
            beta_init = ag(bc)
        elif proj_mode in ("sharded_stream", "replicated"):
            beta_init = proj_t[2]
        else:
            beta_init = jnp.zeros((), dtype=jnp.float64)

        few = tile_units(
            16.0 * 10 * btm.N_ORB * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.25))
        if micro_batch is not None:
            few = max(1, min(few, int(micro_batch)))
        if has_atoms:
            at_index, _, at_basis = atoms_t
            n_at_g, n_s, rank = (int(d) for d in at_basis.shape)
            n_x = int(b.shape[1])
            bytes_per_orb_at = 4.0 * 8.0 * 2.0 * n_at_g * (n_s + n_x * rank)
            max_b_mem = tile_units(max(1.0, bytes_per_orb_at), n, cap_bytes=static_cap_bytes(0.15))
            cap_b = max(1, min(int(max_batch), max_b_mem))
            few = min(few, cap_b)
            n_micro_tot = -(-n // few)
            max_sub = max(1, cap_b // few)
            n_wide = -(-n_micro_tot // max_sub)
            n_sub = -(-n_micro_tot // n_wide)
            n_batch = n_sub * few
        else:
            n_wide = -(-n // few)
            n_sub = 1
            n_batch = few

        def _project_even(g_c):
            # 2-for-1 real-pair packing couples odd-in-G gradients between paired orbitals;
            # projecting onto the real-space (even-in-G) subspace cancels the cross-term identically.
            op = 0.5 * jnp.conj(g_c)
            return 0.5 * (op + jnp.conj(jnp.take(op, part_g, axis=-1)))

        def one(total, args):
            coeff_w, e_w, w_w, k_i = args
            ix = index[k_i]

            def _eval_g(c_m, e_m, v_in, beta_in):
                c_r = c_m.reshape(few, 1, n_g_orb)
                if proj_mode == "sharded_hoisted":
                    ig, pg, cg, ng = hoisted_base
                    return bto.orbital_functions_sharded(
                        c_r, ix, zero_k, e_m, g_cart, cart, v_in, None,
                        plan=plan, real_gamma=True, a_chunk=a_chunk,
                        hoisted_proj=(ig, pg, beta_in, cg, ng),
                    )
                if proj_mode == "sharded_stream":
                    return bto.orbital_functions_sharded(
                        c_r, ix, zero_k, e_m, g_cart, cart, v_in, proj_t,
                        plan=plan, real_gamma=True, a_chunk=a_chunk,
                        hoisted_proj=None, beta_own=beta_in,
                    )
                proj_obj = (btm.Projectors(proj_t[0], proj_t[1], beta_in, proj_t[3], proj_t[4])
                            if proj_mode == "replicated" else None)
                return btm.orbital_functions(
                    c_r, ix, zero_k, e_m, btm.Hamiltonian(g_cart, cart, v_in, proj_obj),
                    plan=plan, real_gamma=True,
                )

            if not has_atoms:
                def gradient_no_atoms(e_w_in):
                    def _loc_only(c_in, v_in, beta_in):
                        if not with_table:
                            return jnp.asarray(0.0, dtype=jnp.float64)
                        g_m = _eval_g(c_in, e_w_in[0], v_in, beta_in)
                        return jnp.sum(w_w[0] * btm.table_values(table[None], g_m)[0])

                    val_b, (c_bar_b, v_bar_b, beta_bar_b) = jax.value_and_grad(
                        _loc_only, argnums=(0, 1, 2)
                    )(coeff_w[0], v_scf, beta_init)
                    return val_b, (_project_even(c_bar_b), v_bar_b, beta_bar_b, jnp.zeros_like(b), jnp.zeros_like(c))

                (own_val, (first, *parts)), (_, (slope, *_)) = jax.jvp(
                    gradient_no_atoms, (e_w,), (jnp.ones_like(e_w),))
                return jax.tree.map(jnp.add, total, (*parts, own_val)), (first, slope)

            def _eval_phi_raw(c_m, e_m, v_in, beta_in):
                c_r = c_m.reshape(few, 1, n_g_orb)
                c_in, _ = btm._pack_real_pairs(c_r)
                c_box = plan.scatter_to_compact(c_in, ix, compact_index=True)
                k_c = plan.extract_compact_from_box(g_cart.reshape(3, *grid))
                k2_c = jnp.sum(k_c * k_c, axis=0)
                r2 = plan.compact_to_rbox(jnp.stack([c_box, k2_c * c_box], axis=0), norm="forward")
                r2 = btm._unpack_real_pairs(r2, few, axis=1)
                psi, t_psi = r2[0], r2[1]
                psi_flat = psi.reshape(few, 1, n_r)
                if proj_mode == "sharded_hoisted":
                    ig, _, cg, ng = hoisted_base
                    p = bto._apply_vnl_gathered(
                        psi_flat, zero_k, ig, None, beta_in, cg, ng, n_r=n_r, real_gamma=True,
                    ).reshape(few, 1, *grid)
                elif proj_mode == "sharded_stream":
                    proj_use, _ = bto._resolve_sharded_vnl_inputs(proj_t, None, beta_in)
                    p = bto._apply_vnl_streamed(
                        psi_flat, zero_k, proj_use, n_r=n_r, real_gamma=True, a_chunk=a_chunk,
                    ).reshape(few, 1, *grid)
                elif proj_mode == "replicated":
                    at, _, _, coupling, cover = proj_t
                    on = jnp.einsum("astxy,ayr,ntar->nsax", coupling.real, beta_in, psi_flat[..., at] / float(n_r))
                    p = -btm.spread(jnp.einsum("nsax,axr->nsar", on, beta_in), cover).reshape(few, 1, *grid)
                else:
                    p = jnp.zeros_like(psi)
                rem = t_psi + local_potential(psi, v_in) - e_m[:, None, None, None, None] * psi - p
                return jnp.stack([psi_flat, rem.reshape(few, 1, n_r)], axis=0)

            def _to_phi(psi_rem):
                # Real Gamma scalar orbitals have zero imaginary part: p = 1 channel (halves atom GEMMs!).
                return jnp.transpose(psi_rem[..., at_index], (3, 2, 0, 1, 4))

            def gradient(e_w_in):
                if n_sub == 1:
                    phi_b = _to_phi(_eval_phi_raw(coeff_w[0], e_w_in[0], v_scf, beta_init))
                else:
                    phi_sub = lax.map(
                        lambda am: _to_phi(_eval_phi_raw(am[0], am[1], v_scf, beta_init)),
                        (coeff_w, e_w_in),
                    )
                    phi_b = jnp.transpose(phi_sub, (1, 2, 3, 0, 4, 5)).reshape(
                        n_at_g, 1, 2, n_batch, n_s)

                right_b = lax.map(lambda x: jnp.einsum("puns,xs,sr->punxr", *x), (phi_b, b, at_basis))
                e_b = e_w_in.reshape(n_batch)
                w_b = w_w.reshape(n_batch)

                def _atom_energy(phi_arg, b_arg, c_arg):
                    d = btm._pair_coefficients(e_ref - e_b)
                    on_atoms = lax.map(
                        jax.checkpoint(
                            lambda x: bte.atom_closure_value(*x, d),
                            policy=jax.checkpoint_policies.dots_saveable,
                        ),
                        (phi_arg, right_b, b_arg, c_arg, half),
                    )
                    return jnp.sum(w_b * (jnp.sum(on_atoms, axis=0) / float(n_r ** 2)))

                atom_val, (phi_bar_b, b_bar_b, c_bar_b) = jax.value_and_grad(
                    _atom_energy, argnums=(0, 1, 2)
                )(phi_b, b, c)

                def _micro_vg(c_m, e_m, w_m, pb_m):
                    def _micro_loss(c_in, v_in, beta_in):
                        if with_table:
                            g_m = _eval_g(c_in, e_m, v_in, beta_in)
                            phi_m = _to_phi(jnp.stack([g_m[0], btm.remainder(g_m)], axis=0))
                            loc_v = jnp.sum(w_m * btm.table_values(table[None], g_m)[0])
                            return loc_v + jnp.sum(pb_m * phi_m), loc_v
                        phi_m = _to_phi(_eval_phi_raw(c_in, e_m, v_in, beta_in))
                        return jnp.sum(pb_m * phi_m), jnp.asarray(0.0, dtype=jnp.float64)

                    (_, loc_v), (c_bar_m, v_bar_m, beta_bar_m) = jax.value_and_grad(
                        _micro_loss, argnums=(0, 1, 2), has_aux=True
                    )(c_m, v_scf, beta_init)
                    return loc_v, _project_even(c_bar_m), v_bar_m, beta_bar_m

                if n_sub == 1:
                    loc_val_b, first_b, v_bar_b, beta_bar_b = _micro_vg(
                        coeff_w[0], e_w_in[0], w_w[0], phi_bar_b)
                else:
                    phi_bar_sub = jnp.transpose(
                        phi_bar_b.reshape(n_at_g, 1, 2, n_sub, few, n_s),
                        (3, 0, 1, 2, 4, 5),
                    )

                    def _micro_step(m_carry, m_args):
                        v_acc, beta_acc, loc_acc = m_carry
                        c_m, e_m, w_m, pb_m = m_args
                        loc_v, c_bar_m, v_bar_m, beta_bar_m = _micro_vg(c_m, e_m, w_m, pb_m)
                        return (v_acc + v_bar_m, beta_acc + beta_bar_m, loc_acc + loc_v), c_bar_m

                    (v_bar_b, beta_bar_b, loc_val_b), c_bar_sub = lax.scan(
                        _micro_step,
                        (jnp.zeros_like(v_scf), jnp.zeros_like(beta_init), jnp.asarray(0.0, dtype=jnp.float64)),
                        (coeff_w, e_w_in, w_w, phi_bar_sub),
                        unroll=1,
                    )
                    first_b = c_bar_sub.reshape(n_batch, n_g_orb)

                return loc_val_b + atom_val, (first_b, v_bar_b, beta_bar_b, b_bar_b, c_bar_b)

            (own_value, (first, *parts)), (_, (slope, *_)) = jax.jvp(
                gradient, (e_w,), (jnp.ones_like(e_w),))
            return jax.tree.map(jnp.add, total, (*parts, own_value)), (first, slope)

        def batches(a):
            pad_b = n_wide * n_batch - n
            if pad_b > 0:
                a = jnp.pad(a, [(0, 0), (0, pad_b)] + [(0, 0)] * (a.ndim - 2))
            return a.reshape(n_k * n_wide, n_sub, few, *a.shape[2:])

        k_of_step = lax.optimization_barrier(jnp.repeat(jnp.arange(n_k, dtype=jnp.int32), n_wide))
        zero = (jnp.zeros_like(v_scf), jnp.zeros_like(beta_init), jnp.zeros_like(b), jnp.zeros_like(c),
                jnp.asarray(0.0, dtype=jnp.float64))
        parts, out = lax.scan(
            one, zero,
            (batches(rows), batches(energy[:, own]), batches(weight[:, own]), k_of_step),
            unroll=1,
        )
        v_acc, beta_acc, b_acc, c_acc, val_acc = parts
        v_bar = ordered_psum(v_acc, ("x", "y"))
        b_bar = ordered_psum(b_acc, ("x", "y"))
        c_bar = ordered_psum(c_acc, ("x", "y"))
        total_val = ordered_psum(val_acc, ("x", "y"))
        if proj_mode == "sharded_stream":
            beta_bar = beta_acc
        elif proj_mode == "sharded_hoisted":
            beta_bar = ordered_psum_scatter(beta_acc, ("x", "y"), scatter_dimension=0, tiled=True)
        elif proj_mode == "replicated":
            beta_bar = ordered_psum(beta_acc, ("x", "y"))
        else:
            beta_bar = beta_acc
        rows_out = tuple(x.reshape(n_k, n_wide * n_batch, n_g_orb)[:, :n] for x in out)
        return rows_out, (v_bar, beta_bar, b_bar, c_bar, total_val)

    atoms_spec = (rep, rep, rep) if has_atoms else rep
    ham_spec = bto._ham_specs_for_mode(proj_mode)
    beta_out_spec = at_shard_3d if proj_mode in ("sharded_hoisted", "sharded_stream") else rep
    return _compiled(
        mesh, local,
        (rows_spec, rep, rep, rep, rep, ham_spec, rep, rep, atoms_spec, rep, rep, rep),
        ((rows_spec, rows_spec), (rep, beta_out_spec, rep, rep, rep)),
    )


def _closure_orbital_pull_real_gamma(
    mesh, rows, index, partner, energy, weight, ham: btm.Hamiltonian,
    table, half, atoms: btf.Atoms | None, b, c, e_ref, *,
    plan=None, with_table: bool = True, max_batch: int = 64, micro_batch: int | None = None,
):
    """Wrapper invoking :func:`_closure_orbital_pull_real_gamma_program` with packed Hamiltonian & tables."""
    from common.collectives import device_put_process_local_cached
    from .. import band_tail_orbitals as bto

    grid = tuple(int(v) for v in ham.v_scf.shape)
    plan_use = SphereBoxPlan.full(grid) if plan is None else plan
    mode_use, chunk_use = bto._proj_mode_and_chunk(ham, mesh)
    ham_t = bto._pack_ham_for_shard_map(ham, mesh, mode_use)
    rep = NamedSharding(mesh, P())
    zero_s = device_put_process_local_cached(np.float64(0.0), rep)
    table_arg = table if with_table else zero_s
    has_atoms = atoms is not None and half is not None
    atoms_t = (atoms.index, atoms.position, atoms.basis) if has_atoms else zero_s
    half_arg = half if has_atoms else zero_s
    b_arg = b if has_atoms else zero_s
    c_arg = c if has_atoms else zero_s
    e_ref_arg = (e_ref if isinstance(e_ref, jax.Array)
                 else device_put_process_local_cached(np.float64(e_ref), rep))
    prog = _closure_orbital_pull_real_gamma_program(
        mesh, plan_use, mode_use, chunk_use, bool(with_table), bool(has_atoms),
        int(max_batch), micro_batch,
    )
    return prog(
        rows, index, partner, energy, weight, ham_t, table_arg, half_arg, atoms_t, b_arg, c_arg, e_ref_arg,
    )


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
                    if use_real_gamma:
                        rows_out, parts_dev = _closure_orbital_pull_real_gamma(
                            mesh, orbitals.rows, self.index, self._partner, e_dev, w_dev, ham,
                            table_dev if with_table else None,
                            half, atoms, b_dev, c_dev, e_ref_dev,
                            plan=self.plan, with_table=with_table,
                        )
                    else:
                        rows_out, parts_dev = bte.closure_orbital_pull(
                            mesh, *operands,
                            table_dev if with_table else None,
                            half, atoms, b_dev, c_dev, e_ref_dev,
                            plan=self.plan, with_table=with_table,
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
            here_only = self._slice_waves_phase(waves, on0, n_at_tot)
            tiles = -(-prep.n_mu // (mesh.size * (2 if paired else 1) * block))
            many = max(1, min(tiles, functions // block))
            half = btf.half_pull_program(mesh, plan, block, many, paired)(half, turned_q, here_only, atoms0)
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
        prep, mesh, crystal, plan = self.prep, self.prep.mesh, self.crystal, self.prep.potentials.plan
        n_at, n_s, rank = atoms.basis.shape
        half = jnp.zeros((mesh.size, n_at, n_s, 3, rank), device=NamedSharding(mesh, _EACH))
        functions = int(_SPHERE_SHARE * prep.device_budget / (8.0 * 4 * 2 * 2 * n_at * n_s))
        if kept_turned is not None:
            for fields, waves, block, paired in kept_turned:
                here_only = self._slice_waves_phase(waves, on, n_at_tot)
                tiles = -(-prep.n_mu // (mesh.size * (2 if paired else 1) * block))
                many = max(1, min(tiles, functions // block))
                half = btf.half_pull_program(mesh, plan, block, many, paired)(half, fields, here_only, atoms)
        else:
            for f, s, waves, block, paired in self._every_q(pulls, row):
                fields = btf.turn_fields_program(mesh, paired)(f, jnp.concatenate(s[1:]))
                try:
                    here_only = self._slice_waves_phase(waves, on, n_at_tot)
                    tiles = -(-prep.n_mu // (mesh.size * (2 if paired else 1) * block))
                    many = max(1, min(tiles, functions // block))
                    half = btf.half_pull_program(mesh, plan, block, many, paired)(half, fields, here_only, atoms)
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
