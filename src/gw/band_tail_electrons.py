"""Internal electrons above ``number_bands``: the band sum of G closed by moments.

For an external state ``n`` with energy ``E`` the bands ``j > P`` give

    Sigma_n(E) = -(1/N_k) sum_q sum_{j>P} <n|F^+ |j> B(eps_j - E) <j| F |n>,
    B(X) = int_0^inf dnu/pi  X / (X^2 + nu^2)  S(i nu),       S = 1 - V^-1/2 W V^-1/2,

``F`` being the Coulomb-orthonormal fields of :mod:`gw.band_tail`.  At fixed ``n`` this
is the integral of a resolvent over a positive measure.  Its first four moments are
closures minus stored bands, as for W, but a separate problem for every state would be
hopeless.  The stationary functional (:func:`solvers.moment_tail.stationary_moments`)
needs only traces: with the Ritz vectors of the AVERAGE external state as trial, four
matrices ``S_l`` serve all states and the error is of second order,

    Sigma_n(E) = -(1/N_k) sum_q sum_l Tr[ S_l(q) M_l^n(q; E) ],
    M_l^n = <F psi_n| (H - E)^l |F psi_n> - sum_{j<=P} <F psi_n|j> (eps_j - E)^l <j|F psi_n> .

* First term: the closure of :mod:`gw.band_tail_fields` transposed.  Contracted with
  ``S_l`` it leaves tables on the FFT grid and one small matrix per atom, summed over q
  once and then read by every state, each rank its own orbitals.
* Second term: Sigma_x with ``h S_l h^+`` (``V = h h^+``) for the Coulomb matrix and powers
  of the band energies for the occupations.

Charge outside the span of the interpolation vectors is not included, as everywhere in
the ISDF Sigma.  Theory and tests: docs/theory/band-tail.md.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import inspect
from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from common import timing
from common.host_spill import safe_delete
from common.units import RYD_TO_EV

from . import band_tail_fields as btf, band_tail_moments as btm
from .band_tail_crystal import TRIAL_WINDOW_EV, here

#: Real-space ``table_eval (2, 5, 16, n_r)`` byte ceiling above which ``_closure_part`` streams
#: sharded ``table_eval_G`` via ``blocks.values_from_g`` in ``<= 8``-channel chunks (0 monolith).
_TABLE_RBOX_STREAM_BYTES = 256 << 20


def _gather_atoms_leading(arr, n_at: int, mesh):
    """Gather a leading-axis ``P(('x', 'y'), ...)`` sharded atom array to ``(n_at, ...)`` on device.

    Returns ``(gathered, owns_buffer)`` so callers never delete a buffer aliased to ``arr``.
    """
    from common.collectives import all_gather_leading_device
    if len(mesh.local_devices) == 1:
        out = all_gather_leading_device(arr.addressable_data(0), n_at, mesh)
        return out, int(mesh.size) > 1
    return jnp.asarray(np.asarray(arr)[:n_at]), True


def _compressed_value_slope_chunks(alias_free: bool, ch_chunk: int):
    """Build padded ``(n_chunks, c_blk)`` channel tables for compressed ``(value, slope)`` streaming."""
    val_mode = "ch42" if alias_free else "ch65"
    n_slp = btf.PULL_SLOPE_12 if alias_free else btf.PULL_SLOPE_15
    vi, vj, vjs, vhs = btm.theta_channel_spec(val_mode)
    n_val = int(vi.size)
    i_all = np.concatenate([vi, vi[:n_slp]])
    j_all = np.concatenate([vj, vj[:n_slp]])
    js_all = np.concatenate([vjs, vjs[:n_slp]])
    hs_all = np.concatenate([vhs, vhs[:n_slp]])
    e_all = np.concatenate([np.zeros(n_val, dtype=np.int32), np.ones(n_slp, dtype=np.int32)])
    c_blk = max(2, (int(ch_chunk) // 2) * 2)
    n_tot = int(i_all.size)
    n_chunks = -(-n_tot // c_blk)
    pad = n_chunks * c_blk - n_tot
    if pad:
        i_all = np.pad(i_all, (0, pad), constant_values=0)
        j_all = np.pad(j_all, (0, pad), constant_values=0)
        js_all = np.pad(js_all, (0, pad), constant_values=0.0)
        hs_all = np.pad(hs_all, (0, pad), constant_values=0.0)
        e_all = np.pad(e_all, (0, pad), constant_values=0)
    return (
        np.ascontiguousarray(i_all.reshape(n_chunks, c_blk)),
        np.ascontiguousarray(j_all.reshape(n_chunks, c_blk)),
        np.ascontiguousarray(js_all.reshape(n_chunks, c_blk)),
        np.ascontiguousarray(hs_all.reshape(n_chunks, c_blk)),
        np.ascontiguousarray(e_all.reshape(n_chunks, c_blk)),
        n_chunks,
        c_blk,
        n_tot,
    )


@lru_cache(maxsize=16)
def _values_rbox_compressed_scan_program(
    mesh, plan, n_bchunks: int, bw: int, nb_loc: int, n_req: int,
    proj_mode: str, a_chunk: int, pair_real: bool, alias_free: bool,
):
    """Evaluate compressed ``(value, slope)`` real-space table (``54`` or ``80`` ch) on ``band_sphere_spec()``."""
    from jax import lax, shard_map
    from jax.sharding import PartitionSpec as P
    from common.wfn_layout import band_sphere_spec
    from . import band_tail_orbitals as bto

    val_mode = "ch42" if alias_free else "ch65"
    slp_mode = "slope12" if alias_free else "slope15"
    n_val = btf.THETA_COMPRESSED_42 if alias_free else btf.THETA_COMPRESSED_65

    def local(pull_comp, psi_chunk, idx_chunk, k_chunk, eps_chunk, ham_t):
        hoisted_proj, psi_tiles, eps_tiles, k_of_step = bto._hoist_proj_and_tile_bands(
            ham_t, psi_chunk, eps_chunk, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc,
            proj_mode=proj_mode, pair_real=pair_real,
        )

        def _step(_, args):
            c_step, e_step, k_i = args
            g = bto._eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )
            v0 = btm.table_values_compressed(pull_comp[:n_val][None], g, mode=val_mode)[0]
            v1 = btm.table_values_compressed(pull_comp[n_val:][None], g, mode=slp_mode)[0]
            return None, jnp.stack([v0, v1], axis=0)

        _, out_steps = lax.scan(_step, None, (psi_tiles, eps_tiles, k_of_step))
        return bto._gather_band_values(out_steps, int(psi_chunk.shape[0]), n_bchunks, bw, nb_loc, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(), band_sphere_spec(), P(), P(), P(None, ("x", "y")), bto._ham_specs_for_mode(proj_mode)),
        out_specs=P(), check_vma=False,
    ))


@lru_cache(maxsize=16)
def _values_from_g_compressed_scan_program(
    mesh, plan, g_grid, n_bchunks: int, bw: int, nb_loc: int, n_req: int,
    proj_mode: str, a_chunk: int, pair_real: bool, alias_free: bool, ch_chunk: int,
):
    """Stream compressed ``table_comp_G (n_2z_pad, 54 or 80)`` in ``<= ch_chunk`` channels (2.0x-2.96x fewer IFFTs)."""
    from jax import lax, shard_map
    from jax.sharding import PartitionSpec as P
    from common.wfn_layout import band_sphere_spec
    from . import band_tail_orbitals as bto

    plan_2z, n_r = g_grid.sphere_plan_2z, g_grid.n_r
    i_c_np, j_c_np, js_c_np, hs_c_np, e_c_np, n_chunks, c_blk, n_tot = (
        _compressed_value_slope_chunks(alias_free, ch_chunk)
    )
    pad_c = n_chunks * c_blk - n_tot

    def local(table_comp_g, g_tables, psi_chunk, idx_chunk, k_chunk, eps_chunk, ham_t):
        k_c, ns, n_loc = int(psi_chunk.shape[0]), int(psi_chunk.shape[2]), int(table_comp_g.shape[0])
        hoisted_proj, psi_tiles, eps_tiles, k_of_step = bto._hoist_proj_and_tile_bands(
            ham_t, psi_chunk, eps_chunk, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc,
            proj_mode=proj_mode, pair_real=pair_real,
        )
        tg = table_comp_g
        if pad_c > 0:
            tg = jnp.pad(tg, ((0, 0), (0, pad_c)))
        tg_chunks = jnp.transpose(tg.reshape(n_loc, n_chunks, c_blk), (1, 0, 2))
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        sched_meta = lax.optimization_barrier((
            jnp.asarray(i_c_np), jnp.asarray(j_c_np),
            jnp.asarray(js_c_np), jnp.asarray(hs_c_np), jnp.asarray(e_c_np),
        ))
        ch_sched = (tg_chunks, *sched_meta)

        def _step(_, args):
            c_step, e_step, k_i = args
            g = bto._eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )
            is_c = jnp.iscomplexobj(g)
            g15 = g[15]

            def _ch_step(val_acc, ch_args):
                blk_g, ic, jc, jsc, hsc, ec = ch_args
                p_r = btf._g_real_rows_to_rbox(blk_g, g_tables.partner_loc, cell_all, plan_2z, n_r)
                gi, gj = g[ic], g[jc]
                js, hs = jsc[:, None, None], hsc[:, None, None]
                prod = sum(
                    (gi[:, :, sp, :].real * (js * gj[:, :, sp, :].real + hs * g15[None, :, sp, :].real)
                     + gi[:, :, sp, :].imag * (js * gj[:, :, sp, :].imag + hs * g15[None, :, sp, :].imag))
                    if is_c else
                    (gi[:, :, sp, :] * (js * gj[:, :, sp, :] + hs * g15[None, :, sp, :]))
                    for sp in range(ns)
                )
                cb = jnp.einsum("cr,cbr->cb", p_r, prod)
                e_mask = jnp.stack([ec == 0, ec == 1], axis=0).astype(jnp.float64)
                return val_acc + jnp.matmul(e_mask, cb), None

            return None, lax.scan(_ch_step, jnp.zeros((2, bw), dtype=jnp.float64), ch_sched)[0]

        _, out_steps = lax.scan(_step, None, (psi_tiles, eps_tiles, k_of_step))
        return bto._gather_band_values(out_steps, k_c, n_bchunks, bw, nb_loc, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(btf._G_SHARD, btf._G_TABLES_SPEC,
                  band_sphere_spec(), P(), P(), P(None, ("x", "y")), bto._ham_specs_for_mode(proj_mode)),
        out_specs=P(), check_vma=False,
    ))


def values_from_g_compressed(
    blocks, table_eval_g: jax.Array, g_grid, g_tables, ham: btm.Hamiltonian, *,
    n_bands: int | None = None, ch_chunk: int = 8, alias_free: bool = False, k_chunk: int | None = None,
) -> np.ndarray:
    """Compress sharded ``table_eval_G (n_2z_pad, 2, 5, 16)`` -> ``54`` (alias-free) or ``80`` (general) channels
    and stream ``<= ch_chunk`` channels per step directly against orbital functions (2.0x-2.96x fewer IFFTs)."""
    n_req = blocks.n_bands if n_bands is None else min(int(n_bands), blocks.n_bands)
    table_comp_g = btf.compress_pull_table_g_program(
        blocks.mesh, g_grid, bool(alias_free), with_slope=True,
    )(table_eval_g, g_tables)
    try:
        return blocks._run_values_scan(
            n_req, ham, k_chunk,
            lambda n_bc, bw, nb_l, pm, ac, pr: _values_from_g_compressed_scan_program(
                blocks.mesh, blocks.plan, g_grid, n_bc, bw, nb_l, n_req, pm, ac, pr,
                bool(alias_free), int(ch_chunk)),
            (table_comp_g, g_tables),
        )
    finally:
        safe_delete(table_comp_g)


@dataclass(frozen=True)
class ElectronTail:
    """The band-diagonal term, linear in the energy around each state's own (Ry)."""

    value: np.ndarray                   # (n_k, n_band) at E = energy
    slope: np.ndarray                   # dSigma/dE
    energy: np.ndarray

    def relative_to(self, efermi_ry: float) -> "ElectronTail":
        """The same term for energies counted from ``efermi_ry``."""
        return replace(self, energy=self.energy - float(efermi_ry))

    def on_shell(self, omega_kn_ry):
        """``(value, derivative)`` at per-state energies (``OnShellSigma.with_head``)."""
        omega = np.asarray(omega_kn_ry, dtype=np.float64)
        return self.value + self.slope * (omega - self.energy), self.slope


def symmetrized(x, energy, irr_idx) -> np.ndarray:
    """Average ``x`` ``(..., k, n)`` over degenerate levels and over the star of each k.

    The closures are summed over the irreducible q only; averaging over the star of k
    restores the sum over the zone, and the trace over a multiplet its symmetry.  Uses
    :data:`gw.degen_average.TOL_DEGENERACY_RY` (``1e-6 Ry``, BGW exact-degeneracy
    tolerance) so accidental near-crossings are not averaged together.
    """
    from .degen_average import TOL_DEGENERACY_RY, average_within_degenerate_sets
    from .fermi_surface import star_symmetrize_weights
    x = average_within_degenerate_sets(np.asarray(x, float), energy, TOL_DEGENERACY_RY)
    return np.stack([star_symmetrize_weights(part, irr_idx) for part in x])


def _finish_and_fold_pull(acc, crystal, mesh_xy):
    """Reduce Arch P-G :class:`btf.PulledG` accumulators and fold the constant-field correction."""
    if not isinstance(acc, btf.PulledG):
        raise TypeError(f"Expected Arch P-G PulledG accumulator, got {type(acc).__name__}")
    return btf.finish_and_fold_pull_g_program(mesh_xy, acc.g_grid, crystal.atoms is not None)(
        acc, crystal.atoms, crystal.long_waves)


@lru_cache(maxsize=4)
def _symmetrize_atom_pull_program():
    """Dual spatial Reynolds average of pulled per-atom kernels ``(e, 3, n_at, r, r)``."""
    def _run(p_raw, b_full, atom_map, forward_perm):
        def _step(acc, item):
            a_map_t, fperm_t = item                                 # (n_at,), (n_at, n_s)
            b_target = b_full[a_map_t]                              # (n_at, n_s, r)
            b_shifted = jax.vmap(lambda bt, fp: bt[fp])(b_target, fperm_t)
            t_mat = jnp.einsum("bjr,bjq->brq", b_full, b_shifted)
            p_a = jnp.take(p_raw, a_map_t, axis=2)                  # (e, 3, n_at, r, r)
            tmp = jnp.einsum("brp,ekbpq->ekbrq", t_mat, p_a)
            term = jnp.einsum("ekbrq,bsq->ekbrs", tmp, t_mat)
            return acc + term, None

        acc, _ = jax.lax.scan(_step, jnp.zeros_like(p_raw), (atom_map, forward_perm))
        return acc / jnp.asarray(atom_map.shape[0], dtype=p_raw.dtype)

    return jax.jit(_run)


def _closure_part(tail, acc, irr_idx, mesh_xy):
    """``(1/N_k) sum_q sum_l Tr[S_l <F psi_n|(H-E)^l|F psi_n>]`` and its derivative in X."""
    from common.collectives import process_count, psum_replicate
    crystal = tail.crystal
    blocks, ham = crystal.blocks, crystal.hamiltonian
    k_star = getattr(crystal, "k_star", None)
    g_grid = getattr(crystal, "g_grid", None) or acc.g_grid
    g_tables = getattr(crystal, "g_tables", None) or acc.g_tables
    n_ext = int(tail.n_external)
    val_params = inspect.signature(blocks.values).parameters
    val_kw = {"n_bands": n_ext} if "n_bands" in val_params else {}

    table_rep, kernel_rep = _finish_and_fold_pull(acc, crystal, mesh_xy)
    table_eval = None
    kernel = None
    try:
        try:
            n_r = int(np.prod(crystal.grid))
            need_sym = bool(k_star is not None and k_star.needs_spatial_sym)
            if need_sym:
                from symmetry_maps import symmetrize_band_tail_pull_g
                table_sym = symmetrize_band_tail_pull_g(
                    table_rep, k_star.sym, crystal.grid, g_tables.g_int, g_tables.partner_loc,
                    valid=g_tables.valid, mesh=mesh_xy, n_2z_pad=g_grid.n_2z_pad)
                if table_sym is not table_rep:
                    safe_delete(table_rep)
                table_rep = table_sym
            if hasattr(blocks, "_run_values_scan"):
                b_mesh = blocks.mesh
                alias_free = bool(btf.is_alias_free_wfn_grid(
                    blocks.index, crystal.grid, sym=(None if k_star is None else k_star.sym)))
                n_comp_ch = (
                    (btf.THETA_COMPRESSED_42 + btf.PULL_SLOPE_12)
                    if alias_free else (btf.THETA_COMPRESSED_65 + btf.PULL_SLOPE_15)
                )
                table_bytes = n_comp_ch * 8 * n_r
                if table_bytes > int(_TABLE_RBOX_STREAM_BYTES) and b_mesh == mesh_xy:
                    x = values_from_g_compressed(
                        blocks, table_rep, g_grid, g_tables, ham,
                        n_bands=n_ext, ch_chunk=8, alias_free=alias_free,
                    )
                else:
                    n_req = min(n_ext, blocks.n_bands)
                    pull_comp = btf.expand_table_g_compressed_to_rbox_program(
                        mesh_xy, g_grid, alias_free)(table_rep, g_tables)
                    safe_delete(table_rep)
                    table_rep = pull_comp
                    if b_mesh == mesh_xy:
                        pull_eval = pull_comp
                    else:
                        from common.collectives import device_put_process_local
                        from jax.sharding import NamedSharding, PartitionSpec as P
                        pull_eval = device_put_process_local(
                            np.asarray(here(pull_comp), dtype=np.float64), NamedSharding(b_mesh, P()))
                        table_eval = pull_eval
                    x = blocks._run_values_scan(
                        n_req, ham, None,
                        lambda n_bc, bw, nb_l, pm, ac, pr: _values_rbox_compressed_scan_program(
                            b_mesh, blocks.plan, n_bc, bw, nb_l, n_req, pm, ac, pr, alias_free),
                        (pull_eval,),
                    )
            else:
                table_bytes = 2 * btm.N_LEFT * btm.N_ORB * 8 * n_r
                if table_bytes > int(_TABLE_RBOX_STREAM_BYTES) and hasattr(blocks, "values_from_g"):
                    x = blocks.values_from_g(
                        table_rep, g_grid, g_tables, ham, n_bands=n_ext, ch_chunk=8)
                else:
                    table_r_rep = btf.expand_table_g_to_rbox_program(mesh_xy, g_grid)(table_rep, g_tables)
                    safe_delete(table_rep)
                    table_rep = table_r_rep
                    table_eval = here(table_rep)
                    x = blocks.values(table_eval, ham, **val_kw)
        finally:
            safe_delete(table_rep, table_eval)
            table_rep = None
            table_eval = None
            rel_cache = getattr(blocks, "release_device_cache", None)
            if callable(rel_cache):
                rel_cache()
        x = x[..., :n_ext]
        if crystal.atoms is not None and kernel_rep is not None:
            states_use = crystal.atom_states
            n_at = int(crystal.atoms.n_atoms)
            if (k_star is not None and k_star.needs_spatial_sym
                    and k_star.orbits is not None and k_star.sym_spheres is not None):
                ker_all, owns_ker = _gather_atoms_leading(kernel_rep, n_at, mesh_xy)
                bas_all, owns_bas = _gather_atoms_leading(crystal.atoms.basis, n_at, mesh_xy)
                try:
                    ker_full = jnp.transpose(ker_all, (1, 2, 0, 3, 4))
                    kernel = _symmetrize_atom_pull_program()(
                        jnp.asarray(ker_full, dtype=jnp.float64),
                        jnp.asarray(bas_all, dtype=jnp.float64),
                        jnp.asarray(k_star.orbits.atom_map, dtype=jnp.int32),
                        jnp.asarray(k_star.sym_spheres.forward_perm, dtype=jnp.int32),
                    )
                finally:
                    if owns_ker and ker_all is not kernel_rep:
                        safe_delete(ker_all)
                    if owns_bas and bas_all is not crystal.atoms.basis:
                        safe_delete(bas_all)
            elif len(mesh_xy.local_devices) == 1:
                # Rank-local own atoms only: ZERO all_gather of kernel!
                ker_own = kernel_rep.addressable_data(0)
                kernel = jnp.transpose(ker_own, (1, 2, 0, 3, 4))
                local_own = tuple(
                    i if a is not None else None for i, a in enumerate(states_use.own)
                )
                states_use = btm.AtomStates(
                    local_own, states_use.g, states_use.fold, states_use.c,
                    states_use.shift, states_use.n_r,
                )
            else:
                # Single-process multi-device (cpu_mesh_2x2): gather local device shards to (2, 3, n_at, r, r).
                ker_np = np.asarray(kernel_rep)[:n_at]
                kernel = jnp.asarray(np.transpose(ker_np, (1, 2, 0, 3, 4)), dtype=jnp.float64)
            atom_params = inspect.signature(btm.atom_state_values).parameters
            if "mesh_xy" in atom_params:
                part = btm.atom_state_values(kernel, states_use, mesh_xy=mesh_xy)
                x = x + blocks.from_slots(np.asarray(part))[..., :n_ext]
            else:
                part = btm.atom_state_values(kernel, states_use)
                if int(mesh_xy.size) == 1 or int(process_count()) <= 1:
                    reduced = np.asarray(part)
                else:
                    reduced = np.asarray(psum_replicate(np.ascontiguousarray(part), mesh_xy))
                x = x + blocks.from_slots(reduced)[..., :n_ext]
    finally:
        safe_delete(kernel_rep, kernel)
    n = n_ext
    if k_star is not None:
        en_star = crystal.levels.energy[k_star.rep_full_k, :n]
        val_star = symmetrized(
            x[..., :n], en_star, np.arange(len(en_star), dtype=np.int32),
        ) / float(k_star.nk_full)
        return val_star[:, k_star.irr_idx_wedge, :]
    return symmetrized(x[..., :n], crystal.levels.energy[:, :n], irr_idx) / x.shape[1]


# ---------------------------------------------------------------------------
# Closure per orbital: value and slopes (backward twin of _closure_part)
# ---------------------------------------------------------------------------

def real_coupling(c):
    """``C`` ``(3, s, t, x, y)`` between real numbers: ``Re sum conj(f_s) C_st g_t = sum f_P C'_PQ g_Q``.

    ``P`` runs over the real parts of all components, then the imaginary ones.  Without spin ``C`` is real and both
    parts have the same: ``(3, 1, 1, x, y)``.
    """
    if c.shape[1] == 1:
        return c.real
    return jnp.concatenate([jnp.concatenate([c.real, -c.imag], axis=2),
                            jnp.concatenate([c.imag, c.real], axis=2)], axis=1)


#: The six pairs ``(kappa, m)`` of :data:`gw.band_tail_moments._POWERS` depend on the energy in four ways only:
#: group 0 holds (1, 1), (2, 2) and (3, 3), the groups 1, 2 and 3 hold (2, 1), (3, 2) and (3, 1).
_GROUPS = (((1, 1), (2, 2), (3, 3)), ((2, 1),), ((3, 2),), ((3, 1),))


def _group_coefficients(s):
    """``(j, u, v, n)``: what group ``j`` puts between ``psi`` (0) and ``(H - eps) psi`` (1) for ``s = e_ref - eps``."""
    d = btm._pair_coefficients(s)
    rows = [d[btm._POWERS.index(pairs[0])] for pairs in _GROUPS]
    return jnp.stack([jnp.stack([jnp.stack([r[0], r[1]]), jnp.stack([r[1], r[2]])]) for r in rows])


def _on_local_functions(phi, local, e, w, e_ref):
    """``h (atom, u, n, q, j, Q, l)``: the second leg of the closure in the local functions of its atom.

    ``phi`` ``(atom, u, n, q, P, s)``: the orbitals (``u = 0``) and what ``H - eps`` leaves of them; ``local``
    ``(atom, l, s)``: ``phi = sum_l <local_l|phi> local_l / envelope^2``.  ``q``: parts that the coupling treats alike.
    """
    g = jnp.einsum("aunqps,als->aunqpl", phi, local)
    return jnp.einsum("juvn,avnqpl->aunqjpl", _group_coefficients(e_ref - e) * w, g)


def _atom_parts(phi, n_mix: int):
    """``(atom, u, n, p, s)`` as ``(atom, u, n, q, P, s)`` with the ``P`` that the coupling mixes."""
    return phi.reshape(*phi.shape[:3], phi.shape[3] // n_mix, n_mix, phi.shape[4])


@lru_cache(maxsize=16)
def atom_matrices_program(mesh, n_r: int, count: int):
    """The closure on ``count`` of each rank's atoms with one leg in the local functions: matrices for all orbitals alike.

    ``(out, half, constant, first, index, basis, b, c, local, rho) -> out``, with the results ``(x, b_bar, c_bar, value)``
    of the atoms ``first ..`` written into ``out``, for

        value = sum_n w_n sum_(kappa m) D_(kappa m)(e_n) <phi_n b_x| half_kappa basis^T |b_y phi_n> C^m_xy / n_r^2 .

    ``half`` ``(atom, s, 3, r)`` from :func:`gw.band_tail_fields.half_pull_program`, without the part of a ``constant``
    field; ``b`` ``(atom, x, s)`` and ``c`` ``(atom, 3, P, Q, x, y)`` (:func:`real_coupling`).  In the second leg an orbital
    is a sum of the ``local`` functions ``(atom, l, s)``, so what stands between them and a grid point is one matrix ``x``
    ``(atom, j, Q, l, P, s)`` per group of powers, :data:`_GROUPS`.  ``rho`` in the same form is the sum of both legs over
    the orbitals (:func:`closure_density_program`); the slopes in ``b`` and ``c`` and the value need no more than that.
    The work does not grow with the number of orbitals.
    """
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from runtime.tiles import static_cap_bytes, tile_units
    from .wave_rows import compiled
    scale = 1.0 / float(n_r) ** 2

    def one_atom(half, constant, index, basis, b, c, local, rho):
        n_s, r = (int(d) for d in basis.shape)
        n_x, n_l = int(b.shape[0]), int(local.shape[0])
        live, env = jnp.any(basis != 0.0, axis=1) * 1.0, btm._envelope_weights(b)
        flat = n_r * (constant[:, index] * live).T                  # (s, 3): a constant field is no perturbation
        half = half + 0.5 * (flat[..., None] * jnp.sum(basis, axis=0) + live[:, None, None] * jnp.einsum(
            "sk,sr->kr", flat, basis))
        cut = tile_units(8.0 * 4 * n_l * n_x, n_s, cap_bytes=static_cap_bytes(0.02), balanced=True)
        n_cut = -(-n_s // cut)

        def cuts(a, axis):
            a = jnp.moveaxis(a, axis, 0)
            a = jnp.pad(a, [(0, n_cut * cut - n_s)] + [(0, 0)] * (a.ndim - 1))
            return a.reshape(n_cut, cut, *a.shape[1:])
        of_orbital, on_b = cuts(local, 1), cuts(b, 1)
        by_basis = cuts(btm._b_tilde(btm._b_tilde(b, env), env), 1)
        fold, _ = lax.scan(lambda acc, x: (acc + jnp.einsum("sly,sr->lyr", x[0][:, :, None] * x[1][:, None, :], x[2]), None),
                           jnp.zeros((n_l, n_x, r)), (of_orbital, by_basis, cuts(basis, 0)))

        def some_points(_, args):
            h, on, rho_s = args                                     # (s, 3, r), (s, x), (s, j, Q, l, P)
            u = jnp.einsum("skr,lyr->skly", h, fold)
            bc = jnp.einsum("sx,mpqxy->smpqy", on, c)
            x, turned = [], [0.0] * 3
            for j, pairs in enumerate(_GROUPS):
                x.append(sum(jnp.einsum("spqy,sly->sqlp", bc[:, m - 1], u[:, kappa - 1]) for kappa, m in pairs))
                for kappa, m in pairs:
                    turned[m - 1] = turned[m - 1] + jnp.einsum("sqlp,sly->spqy", rho_s[:, j], u[:, kappa - 1])
            turned = jnp.stack(turned, axis=1)                      # (s, 3, P, Q, y)
            return None, (jnp.stack(x, axis=1), jnp.einsum("mpqxy,smpqy->sx", c, turned),
                          jnp.einsum("sx,smpqy->mpqxy", on, turned))
        _, (x, b_bar, c_bar) = lax.scan(some_points, None, (cuts(half, 0), on_b, cuts(rho, 4)))
        x = jnp.moveaxis(x.reshape(-1, *x.shape[2:])[:n_s], 0, 4)
        c_bar = scale * jnp.sum(c_bar, axis=0)
        return 2.0 * scale * x, 2.0 * scale * b_bar.reshape(-1, n_x)[:n_s].T, c_bar, jnp.sum(c * c_bar)

    def local(out, half, constant, first, *own):
        c0 = constant[0] if constant.ndim == 3 else constant
        own = tuple(lax.dynamic_slice_in_dim(a, first, count, axis=0) for a in own)
        made = lax.map(lambda a: one_atom(a[0], c0, *a[1:]), (half, *own))
        return tuple(lax.dynamic_update_slice_in_dim(a, new, first, axis=0) for a, new in zip(out, made))

    def per_atom(ndim):
        return P(("x", "y"), *(None,) * (ndim - 1))
    found = tuple(per_atom(n) for n in (6, 3, 6, 1))
    return compiled(mesh, local, (found, per_atom(4), P(), P(), *(per_atom(n) for n in (2, 3, 3, 6, 3, 6))), found,
                    donate_argnums=(0,))


def _spheres_of_all(at_index, at_pos, real_gamma: bool):
    """Grid points, and positions if the orbitals need their phases, of the atoms of all ranks."""
    from jax import lax

    def every(x):
        return lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
    return every(at_index), None if real_gamma else every(at_pos)


def _at_spheres(psi_rem, at_index, phase):
    """``[psi, (H - eps) psi]`` ``(2, n, spin, n_r)`` on the spheres: ``(atom, 2, n, p, s)``, ``p`` real and imaginary
    part of all components."""
    phi = psi_rem[..., at_index]
    if phase is not None:
        phi = phi * phase
        phi = jnp.concatenate([phi.real, phi.imag], axis=2)
    return jnp.moveaxis(phi, 3, 0)


def _to_owners(phi, p_sz: int, *, back: bool = False):
    """``(all atoms, 2, own orbitals, ...)`` -> ``(own atoms, 2, all orbitals, ...)``, or ``back``."""
    from lxkit import all_to_all
    split, joined = (2, 0) if back else (0, 2)
    return all_to_all(phi, ("x", "y"), split_axis=split, concat_axis=joined, tiled=True) if p_sz > 1 else phi


def _phase_at_k(at_pos, k):
    return None if at_pos is None else jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", at_pos, k))


def _band_steps(n_k: int, n: int, few: int):
    """``(steps, cut)`` of ``n`` orbitals per rank and k, ``few`` at a time; ``cut`` shapes ``(k, n, ...)`` for a scan."""
    n_steps = -(-n // few)

    def cut(a):
        a = jnp.pad(a, [(0, 0), (0, n_steps * few - n)] + [(0, 0)] * (a.ndim - 2))
        return a.reshape(n_k * n_steps, few, *a.shape[2:])
    return n_steps, cut


def _phi_of(proj_mode: str, plan, a_chunk: int, real_gamma: bool, *, all_functions: bool):
    """``(coeff, index, k, eps, g_cart, cart, v, proj_t, hoisted, beta) -> `` the orbital functions, or ``[psi, (H-e) psi]``."""
    from . import band_tail_orbitals as bto
    fn = bto.orbital_functions_sharded if all_functions else bto.orbital_phi_sharded

    def evaluate(coeff, index, k, eps, base, v, proj_t, hoisted, beta):
        if proj_mode == "sharded_hoisted":
            ig, pg, cg, ng, cov = hoisted
            return fn(coeff, index, k, eps, *base, v, None, plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                      hoisted_proj=(ig, pg, beta, cg, ng, cov))
        return fn(coeff, index, k, eps, *base, v, proj_t if proj_mode == "sharded_stream" else None, plan=plan,
                  real_gamma=real_gamma, a_chunk=a_chunk, hoisted_proj=None,
                  beta_own=beta if proj_mode == "sharded_stream" else None)
    return evaluate


def _hoisted(proj_mode: str, proj_t, real_gamma: bool):
    """The projectors of all atoms where they fit every rank: ``((index, position, coupling, counts, cover), beta)``."""
    from jax import lax
    if proj_mode == "none":
        return None, jnp.zeros((), dtype=jnp.float64)
    if proj_mode == "sharded_stream":
        return None, proj_t[2]
    ic, pc, bc, cc, nc, cov = proj_t

    def every(x):
        return lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
    return (every(ic), None if real_gamma else every(pc), every(cc), every(nc), cov), every(bc)


@lru_cache(maxsize=16)
def closure_density_program(mesh, plan, proj_mode: str, a_chunk: int, real_gamma: bool, n_mix: int):
    """``rho`` of :func:`atom_matrices_program`: both legs of all orbitals on every atom's sphere, summed with their weights."""
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from runtime.tiles import static_cap_bytes, tile_units
    from . import band_tail_orbitals as bto
    from .wave_rows import compiled
    p_sz, rep, own3 = int(mesh.size), P(), P(("x", "y"), None, None)
    phi_of = _phi_of(proj_mode, plan, a_chunk, real_gamma, all_functions=False)

    def local(rows, index, k_crys, energy, weight, ham_t, at_index, at_pos, local_f, e_ref):
        g_cart, cart, v_scf, proj_t = ham_t
        n_k, n, ng_tot = (int(d) for d in rows.shape)
        n_g = int(index.shape[1])
        spins, n_r = ng_tot // n_g, int(np.prod(v_scf.shape))
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n, dtype=jnp.int32)
        idx, pos = _spheres_of_all(at_index, at_pos, real_gamma)
        hoisted, beta = _hoisted(proj_mode, proj_t, real_gamma)
        on_atoms = 8.0 * 2 * 2 * (1 if real_gamma else 2 * spins) * int(np.prod(idx.shape))
        few = tile_units(max(16.0 * 8 * spins * n_r, on_atoms), n, floor=min(n, 2), multiple=2 if n > 1 else 1,
                         cap_bytes=static_cap_bytes(0.05))
        n_steps, cut = _band_steps(n_k, n, few)

        def step(rho, args):
            c, e, w, k_i = args
            k = jnp.zeros(3) if real_gamma else k_crys[k_i]
            phi = phi_of(c.reshape(few, spins, n_g), index[k_i], k, e, (g_cart, cart), v_scf, proj_t, hoisted, beta)
            phi = _atom_parts(_to_owners(_at_spheres(phi, idx, _phase_at_k(pos, k)), p_sz), n_mix)
            e_all, w_all = (lax.all_gather(x, ("x", "y"), axis=0, tiled=True) for x in (e, w))
            h = _on_local_functions(phi, local_f, e_all, w_all, e_ref)
            return rho + jnp.einsum("aunqjml,aunqps->ajmlps", h, phi), None

        zero = jnp.zeros((at_index.shape[0], len(_GROUPS), n_mix, local_f.shape[1], n_mix, at_index.shape[1]))
        k_of = lax.optimization_barrier(jnp.repeat(jnp.arange(n_k, dtype=jnp.int32), n_steps))
        return lax.scan(step, zero, (cut(rows), cut(energy[:, own]), cut(weight[:, own]), k_of), unroll=1)[0]

    pos_spec = rep if real_gamma else own3
    return compiled(mesh, local, (P(None, ("x", "y"), None), rep, rep, rep, rep, bto._ham_specs_for_mode(proj_mode),
                                  P(("x", "y"), None), pos_spec, own3, rep),
                    P(("x", "y"), None, None, None, None, None))


@lru_cache(maxsize=16)
def closure_orbital_pull_program(mesh, plan, proj_mode: str, a_chunk: int, has_atoms: bool, real_gamma: bool,
                                 table_mode: str, g_grid=None, ch_chunk: int = 8):
    """Compiled backward pass of the closure through its orbitals, :func:`closure_orbital_pull`.

    The table on the grid is differentiated by JAX through LorraX's orbital functions; the atoms enter with the fixed
    matrices of :func:`atom_matrices_program`.  JAX's forward mode around it gives the slope in the energy.
    """
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum, ordered_psum_scatter
    from runtime.tiles import static_cap_bytes, tile_units
    from . import band_tail_orbitals as bto
    from .wave_rows import compiled

    grid = tuple(int(v) for v in plan.fft_grid)
    n_r, p_sz, rep = int(np.prod(grid)), int(mesh.size), P()
    rows_spec, own2, own3 = P(None, ("x", "y"), None), P(("x", "y"), None), P(("x", "y"), None, None)
    phi_of = _phi_of(proj_mode, plan, a_chunk, real_gamma, all_functions=True)
    is_stream = table_mode in ("stream_ch65", "stream_ch42")
    base_mode = table_mode.removeprefix("stream_")
    if base_mode not in ("full80", "ch65", "ch42") or (is_stream and g_grid is None):
        raise ValueError(f"closure_orbital_pull_program: unknown table_mode {table_mode!r}, or a stream without g_grid.")
    if is_stream:
        c_blk = max(2, (int(ch_chunk) // 2) * 2)
        *channels, n_chunks = btm.theta_channel_chunks(base_mode, c_blk)
        n_ch = btf.THETA_COMPRESSED_42 if base_mode == "ch42" else btf.THETA_COMPRESSED_65

    def local(rows, index, k_crys, energy, weight, ham_t, table, at_index, at_pos, local_f, x, e_ref, partner, g_tables):
        g_cart, cart, v_scf, proj_t = ham_t
        n_k, n, ng_tot = (int(d) for d in rows.shape)
        n_g = int(index.shape[1])
        spins = ng_tot // n_g
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n, dtype=jnp.int32)
        part_g = (partner[0] if partner.ndim == 2 else partner) if real_gamma else None
        hoisted, beta_init = _hoisted(proj_mode, proj_t, real_gamma)
        even = bool(real_gamma and n >= 2)                          # two real orbitals share a transform
        few = tile_units((8.0 if real_gamma else 16.0) * 10.0 * btm.N_ORB * spins * n_r, n, floor=2 if even else 1,
                         balanced=True, multiple=2 if even else 1, cap_bytes=static_cap_bytes(0.25))
        n_steps, cut = _band_steps(n_k, n, few)
        if has_atoms:
            idx, pos = _spheres_of_all(at_index, at_pos, real_gamma)
            n_mix = int(x.shape[2])
        if is_stream:
            tg = jnp.pad(table, ((0, 0), (0, n_chunks * c_blk - n_ch)))
            tg = jnp.transpose(tg.reshape(int(table.shape[0]), n_chunks, c_blk), (1, 0, 2))
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            schedule = (tg, *lax.optimization_barrier(tuple(jnp.asarray(a) for a in channels)))

        def table_value(g, w):
            if table_mode == "full80":
                return jnp.sum(w * btm.table_values(table[None], g)[0])
            return jnp.sum(w * btm.table_values_compressed(table[None], g, mode=table_mode)[0])

        def table_value_and_slope(g, w):
            """The same from a table in plane waves, a few channels at a time: ``(value, d/dg)``."""
            is_c = jnp.iscomplexobj(g)

            def step(acc, args):
                blk, ic, jc, jsc, hsc = args
                pull = btf._g_real_rows_to_rbox(blk, g_tables.partner_loc, cell_all, g_grid.sphere_plan_2z, n_r)

                def value(g_in):
                    js, hs = jsc[:, None, None, None], hsc[:, None, None, None]
                    gi, right = g_in[ic], js * g_in[jc] + hs * g_in[15][None]
                    prod = jnp.sum(gi.real * right.real + gi.imag * right.imag if is_c else gi * right, axis=2)
                    return jnp.sum(pull[:, None, :] * w[None, :, None] * prod)
                v, back = jax.vjp(value, g)
                return (acc[0] + v, acc[1] + back(jnp.asarray(1.0, dtype=jnp.float64))[0]), None
            return lax.scan(step, (jnp.asarray(0.0, dtype=jnp.float64), jnp.zeros_like(g)), schedule, unroll=1)[0]

        def finish(g_c):
            # df = Re sum(first dcoeff) = 2 Re <dcoeff|open>.  Two real orbitals share a transform: the even part in G.
            op = 0.5 * jnp.conj(g_c)
            return 0.5 * (op + jnp.conj(jnp.take(op, part_g, axis=-1))) if real_gamma else op

        def one(total, args):
            coeff, e, w, k_i = args
            k = jnp.zeros(3, dtype=jnp.float64) if real_gamma else k_crys[k_i]
            phase = _phase_at_k(pos, k) if has_atoms else None
            w_all = lax.all_gather(w, ("x", "y"), axis=0, tiled=True)

            def on_atoms(phi, e_in):
                """The slope of the atoms' part in the first leg, twice, since both legs are the same."""
                phi = _atom_parts(phi, n_mix)
                h = _on_local_functions(phi, local_f, lax.all_gather(e_in, ("x", "y"), axis=0, tiled=True), w_all, e_ref)
                out = jnp.einsum("aunqjml,ajmlps->aunqps", h, x)
                return _to_owners(out.reshape(*out.shape[:3], -1, out.shape[5]), p_sz, back=True)

            def gradient(e_in):
                def forward(c_in, v_in, beta_in):
                    g = phi_of(c_in.reshape(few, spins, n_g), index[k_i], k, e_in, (g_cart, cart), v_in, proj_t,
                               hoisted, beta_in)
                    phi = _at_spheres(jnp.stack([g[0], btm.remainder(g)]), idx, phase) if has_atoms else ()
                    return (g if is_stream else table_value(g, w)), phi
                (out, phi), back = jax.vjp(forward, coeff, v_scf, beta_init)
                value, slope = table_value_and_slope(out, w) if is_stream else (out, jnp.ones_like(out))
                phi_bar = on_atoms(_to_owners(phi, p_sz), e_in) if has_atoms else ()
                first, *parts = back((slope, phi_bar))
                return lax.stop_gradient(value), (first, *lax.stop_gradient(tuple(parts)))

            (value, (first, *parts)), (_, (slope, *_)) = jax.jvp(gradient, (e,), (jnp.ones_like(e),))
            return jax.tree.map(jnp.add, total, (*parts, value)), (finish(first), finish(slope))

        k_of = lax.optimization_barrier(jnp.repeat(jnp.arange(n_k, dtype=jnp.int32), n_steps))
        zero = (jnp.zeros_like(v_scf), jnp.zeros_like(beta_init), jnp.asarray(0.0, dtype=jnp.float64))
        (v_bar, beta_bar, value), out = lax.scan(
            one, zero, (cut(rows), cut(energy[:, own]), cut(weight[:, own]), k_of), unroll=1)
        if proj_mode == "sharded_hoisted":                          # "sharded_stream": JAX has summed over the ranks
            beta_bar = ordered_psum_scatter(beta_bar, ("x", "y"), scatter_dimension=0, tiled=True)
        return (tuple(a.reshape(n_k, n_steps * few, ng_tot)[:, :n] for a in out),
                (ordered_psum(v_bar, ("x", "y")), beta_bar, ordered_psum(value, ("x", "y"))))

    atoms = (own2, rep if real_gamma else own3, own3, P(("x", "y"), None, None, None, None, None)) if has_atoms else (rep,) * 4
    return compiled(mesh, local, (
        rows_spec, rep, rep, rep, rep, bto._ham_specs_for_mode(proj_mode), own2 if is_stream else rep, *atoms, rep, rep,
        btf._G_TABLES_SPEC if is_stream else rep), ((rows_spec, rows_spec), (rep, own3 if proj_mode != "none" else rep, rep)))


def _closure_inputs(mesh, ham, plan, real_gamma: bool, partner, rows, index):
    """What :func:`closure_density` and :func:`closure_orbital_pull` share: ``(plan, projector mode, atoms per chunk, ham)``."""
    from common.fft_helpers import SphereBoxPlan
    from . import band_tail_orbitals as bto
    if real_gamma and (partner is None or int(rows.shape[2]) != int(index.shape[1])):
        raise ValueError("closure: real orbitals need the places of -G and one component (nspinor = 1).")
    mode, chunk = bto._proj_mode_and_chunk(ham, mesh)
    plan = SphereBoxPlan.full(tuple(int(v) for v in ham.v_scf.shape)) if plan is None else plan
    return plan, mode, chunk, bto._pack_ham_for_shard_map(ham, mesh, mode)


def _scalar(x, mesh):
    from common.collectives import device_put_process_local_cached
    from jax.sharding import NamedSharding, PartitionSpec as P
    return x if isinstance(x, jax.Array) else device_put_process_local_cached(np.float64(x), NamedSharding(mesh, P()))


def closure_density(mesh, rows, index, k_crys, energy, weight, ham: btm.Hamiltonian, e_ref, spheres, n_mix: int, *,
                    plan=None, real_gamma: bool = False, partner=None):
    """``rho`` for :func:`atom_matrices_program`; ``spheres``: ``(index, position, local functions)`` of the atoms, by rank;
    ``n_mix``: components that the coupling mixes, ``c.shape[2]``."""
    plan, mode, chunk, ham_t = _closure_inputs(mesh, ham, plan, real_gamma, partner, rows, index)
    zero, (at_index, at_pos, local_f) = _scalar(0.0, mesh), spheres
    return closure_density_program(mesh, plan, mode, chunk, bool(real_gamma), int(n_mix))(
        rows, index, zero if k_crys is None else k_crys, energy, weight, ham_t, at_index, zero if real_gamma else at_pos,
        local_f, _scalar(e_ref, mesh))


def closure_orbital_pull(mesh, rows, index, k_crys, energy, weight, ham: btm.Hamiltonian, table, e_ref, *,
                         spheres=None, x=None, plan=None, real_gamma: bool = False, partner=None,
                         table_mode: str = "full80", g_grid=None, g_tables=None, ch_chunk: int = 8):
    """The closure of orbitals ``rows`` ``(k, n, n_G)`` and its slopes: ``((open, slope), (v_bar, beta_bar, value))``.

    ``dE = sum_n 2 Re <dn|open_n>``; ``slope`` is the change of ``open`` with the energy of its orbital; ``v_bar`` and
    ``beta_bar`` ``(atom, beta, s)``, by rank, are the slopes in the potential and in the projectors inside the orbital
    functions.  ``table``: ``(5, 16, n_r)``, compressed ``(42 or 65, n_r)`` (``table_mode`` ``ch42``, ``ch65``), or that in
    plane waves over the ranks (``stream_ch42``, ``stream_ch65``, with ``g_grid`` and ``g_tables``).  ``spheres`` and ``x``:
    the atoms, :func:`closure_density` and :func:`atom_matrices_program`; ``value`` is that of the table alone.
    """
    plan, mode, chunk, ham_t = _closure_inputs(mesh, ham, plan, real_gamma, partner, rows, index)
    zero, has_atoms, stream = _scalar(0.0, mesh), x is not None, table_mode.startswith("stream_")
    at_index, at_pos, local_f = spheres if has_atoms else (zero,) * 3
    return closure_orbital_pull_program(
        mesh, plan, mode, chunk, has_atoms, bool(real_gamma), table_mode, g_grid if stream else None, int(ch_chunk))(
        rows, index, zero if k_crys is None else k_crys, energy, weight, ham_t, table, at_index,
        zero if real_gamma else at_pos, local_f, x if has_atoms else zero, _scalar(e_ref, mesh),
        partner if real_gamma else zero, g_tables if stream else zero)


def _stored_part(tail, low, wfns, meta, mesh_xy, *, room_bytes: int | None = None):
    """The same traces over the stored bands, through the kernel of the bare exchange."""
    from . import cohsex_sigma
    from .qsgw_utils import static_sigma_diag_to_host
    from .v_source import VSource
    levels = tail.crystal.levels
    energy, e0, n = levels.band_energy, levels.top_ry, tail.n_external
    stored = (np.arange(energy.shape[1]) < levels.n_internal)[None] * 1.0
    back = e0 - energy[:, :n]                                           # e0 - E_n
    value, slope = np.zeros_like(back), np.zeros_like(back)
    if (wfns is not None and meta is not None and len(low) > 0
            and cohsex_sigma.compute_sigma_x is cohsex_sigma._CANONICAL_COMPUTE_SIGMA_X):
        weights_list = [stored * (energy - e0) ** m for m in range(len(low))]
        pairs = [(p, m) for p in range(len(low)) for m in range(p + 1)]
        diags = cohsex_sigma.compute_sigma_x_stored_tail(
            wfns, low, tail.wedge, weights_list, pairs, meta, mesh_xy, nb_out=n,
            room_bytes=room_bytes,
        )
        for (power, m), d_raw in zip(pairs, diags):
            d = -np.real(d_raw)[:, :n]
            value += comb(power, m) * back ** (power - m) * d
            if m < power:
                slope += power * comb(power - 1, m) * back ** (power - 1 - m) * d
        return np.stack([value, slope])
    try:
        for power, store in enumerate(low):
            raw = interaction = None
            try:
                raw = store.raw if store.tier == "device" else VSource.of(store, mesh_xy=mesh_xy)
                interaction = tail.wedge.with_values(raw)
                for m in range(power + 1):
                    sx = cohsex_sigma.compute_sigma_x(
                        wfns, interaction, meta, mesh_xy,
                        Gij=stored * (energy - e0) ** m, receipt_label="")
                    d = -np.real(static_sigma_diag_to_host(sx, mesh_xy))[:, :n]
                    value += comb(power, m) * back ** (power - m) * d
                    if m < power:
                        slope += power * comb(power - 1, m) * back ** (power - 1 - m) * d
            finally:
                interaction = None
                raw = None
                store.release()
    finally:
        for store in low:
            store.release()
    return np.stack([value, slope])


def internal_electron_sigma(tail, acc, low, wfns, meta, mesh_xy, *, sym, lap,
                            room_bytes: int | None = None) -> ElectronTail:
    """``Sigma_c`` of every external state from the bands that are not stored.

    ``acc`` are the accumulated tables of the first term (:meth:`gw.band_tail.Potentials.pull`),
    ``low`` the stores of the four matrices of the second.
    """
    irr_idx = np.asarray(sym.irr_idx_k)
    with timing.section("band_tail.electron_closure", announce=True,
                        label="band tail: internal electrons, closure"):
        full = _closure_part(tail, acc, irr_idx, mesh_xy)
        lap("electron values")
    with timing.section("band_tail.electron_stored", announce=True,
                        label="band tail: internal electrons, stored bands"):
        subtracted = (
            _stored_part(tail, low, wfns, meta, mesh_xy)
            if room_bytes is None
            else _stored_part(tail, low, wfns, meta, mesh_xy, room_bytes=room_bytes)
        )
        lap("electron stored bands")
    levels = tail.crystal.levels
    energy = levels.energy[:, : tail.n_external]
    subtracted = symmetrized(subtracted, energy, irr_idx)
    # Sigma = -trace(X), X = eps_j - E: the derivative in E is plus that in X.
    value, slope = subtracted[0] - full[0], full[1] - subtracted[1]
    win = getattr(levels, "window", None)
    if win is not None:
        near = np.asarray(win, dtype=np.float64)[:, : tail.n_external] > 0.0
    else:
        occ = levels.occupation[:, : tail.n_external]
        empty = occ < 0.5
        bottom = float(energy[empty].min()) if empty.any() else levels.top_ry
        reach = TRIAL_WINDOW_EV / RYD_TO_EV
        near = (energy >= levels.top_ry - reach) & (energy <= bottom + reach)
    if not near.any():
        near = np.ones(energy.shape, dtype=bool)
    if not (np.isfinite(value).all() and np.isfinite(slope).all()):
        raise ValueError(
            "GATE sigma_band_tail_finite: got: a term that is not a number; want: finite energies; "
            "why: the moments of the omitted bands do not belong to a positive measure; fix: raise "
            "number_bands or the centroid count, or set sigma_band_tail = false.")
    term = 1000.0 * RYD_TO_EV * value[near]
    tail.receipt.update(electron_term_mev=[round(float(term.min())), round(float(term.max()))],
                        electron_closure_ev=round(RYD_TO_EV * float(np.mean(full[0][near])), 3))
    return ElectronTail(value, slope, energy)
