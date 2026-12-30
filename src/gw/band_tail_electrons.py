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
    if getattr(tail, "outside", None) is not None:
        from .band_tail_outside import add_to_table
        with_outside = add_to_table(table_rep, tail.outside, g_grid, g_tables, mesh_xy)
        safe_delete(table_rep)
        table_rep = with_outside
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


def atom_closure_value(phi, right, b, c, half, d):
    """Nonlocal part of closure ``value`` for a batch of orbitals from one atom ``(n,)``.

    ``phi`` ``(p, 2, n, s)``: real and imaginary part (``p``) of all components of the orbital and of the remainder
    ``(H - e) psi`` on its sphere; ``b`` ``(x, s)`` and ``c`` (:func:`real_coupling`) the projector powers; ``right``
    ``(p, 2, n, x, r)``: ``phi b`` in the basis, held fixed; ``half`` ``(s, 3, r)``; ``d``
    :func:`gw.band_tail_moments._pair_coefficients`.  Both legs are the same, so changes of the first one count twice.
    """
    from jax import lax

    def twice(x):
        return 2.0 * x - lax.stop_gradient(x)

    turned = jnp.einsum("mPQxy,qQunyr->qPmunxr", c, right.reshape(-1, c.shape[2], *right.shape[1:]))
    turned = turned.reshape(-1, *turned.shape[2:])
    left = twice(phi[:, :, :, None, :] * b[None, None, None, :, :])
    form = jnp.einsum("punxkr,pmvnxr->kmuvn", jnp.einsum("punxs,skr->punxkr", left, half), turned)
    return sum(d[i, 0] * f[0, 0] + d[i, 1] * (f[0, 1] + f[1, 0]) + d[i, 2] * f[1, 1]
               for i, f in enumerate(form[k - 1, m - 1] for k, m in btm._POWERS))


def closure_orbital_pull_bytes(
    grid, n_atoms: int, n_s: int, rank: int, n_x: int, *, spins: int = 1, n_batch: int = 16,
    real_gamma: bool = False,
) -> int:
    """Peak per-device working bytes of :func:`closure_orbital_pull` for one orbital micro-batch + atom batch."""
    n_r = int(np.prod(grid))
    p_ch = 1 if real_gamma else 2 * int(spins)
    fft_tape = (8 if real_gamma else 16) * 10 * btm.N_ORB * int(spins) * n_r
    atom_batch = 4 * 8 * (2 * p_ch) * int(n_atoms) * (int(n_s) + int(n_x) * int(rank)) * int(n_batch)
    return int(fft_tape + atom_batch)


def _orbital_phi_replicated(
    coeff, index, k_crys, eps, g_cart, cart, v_scf, proj_t, *, plan=None, real_gamma: bool = False,
):
    """Compute ``[psi, (H - eps) psi]`` (shape ``(2, nb, ns, n_r)``) for legacy replicated/no projectors (2 pruned IFFTs)."""
    n_r = int(np.prod(v_scf.shape))
    apply_vnl = (
        None if proj_t is None
        else lambda psi_flat: btm._apply_vnl_replicated(
            psi_flat, k_crys, proj_t, n_r=n_r, real_gamma=real_gamma)
    )
    return btm._orbital_functions_core(
        coeff, index, k_crys, eps, g_cart, cart, v_scf, apply_vnl,
        plan=plan, real_gamma=real_gamma, phi_only=True,
    )


@lru_cache(maxsize=32)
def closure_orbital_pull_program(
    mesh,
    plan,
    proj_mode: str,
    a_chunk: int,
    with_table: bool = True,
    has_atoms: bool = True,
    max_batch: int = 64,
    micro_batch: int | None = None,
    real_gamma: bool = False,
    atoms_sharded: bool = False,
    atoms_meta_sharded: bool = False,
    table_mode: str = "full80",
    g_grid=None,
    ch_chunk: int = 8,
):
    """Compiled ``shard_map`` backward pass through orbital closure (value + slopes + parameter gradients).

    Decouples the full-grid 15-FFT ``orbital_functions`` micro-batches (``few``) from the wide
    atom-sphere :func:`atom_closure_value` GEMMs (``n_batch <= max_batch``) so ``half`` is read
    once per wide batch rather than once per orbital.  For ``n_sub == 1``, fuses orbital forward
    evaluation and backward differentiation into ONE ``jax.vjp`` pass (zero duplicate FFT/V_NL).

    Supports:
    - ``atoms_sharded=True``: keeps ``half``, ``b``, ``c``, and ``atoms.basis`` sharded on
      ``P(('x', 'y'), ...)``; exchanges ``phi_b <-> phi_own`` via ``lxkit.all_to_all`` outside
      ``value_and_grad`` and scans ``P`` orbital chunks locally (bounded memory at any ``P``).
    - Compressed real-space ``table_mode in ('ch65', 'ch42')`` (2.46x-3.81x less HBM) and
      Regime B G-space streaming ``table_mode in ('stream_ch65', 'stream_ch42')`` (``<= ch_chunk``
      real IFFTs at a time, zero monolithic ``table_r``).
    - ``ShardedProjectors`` in both ``sharded_hoisted`` and ``sharded_stream`` modes.
    """
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from lxkit import all_to_all, ordered_psum, ordered_psum_scatter
    from runtime.tiles import static_cap_bytes, tile_units

    from . import band_tail_orbitals as bto
    from .wave_rows import compiled

    grid = tuple(int(v) for v in plan.fft_grid)
    n_r = int(np.prod(grid))
    p_sz = int(mesh.size)
    rows_spec = P(None, ("x", "y"), None)
    rep = P()
    at_shard_2d = P(("x", "y"), None)
    at_shard_3d = P(("x", "y"), None, None)
    at_shard_4d = P(("x", "y"), None, None, None)
    at_shard_6d = P(("x", "y"), None, None, None, None, None)
    is_stream = bool(with_table and table_mode in ("stream_ch65", "stream_ch42"))
    if is_stream:
        if g_grid is None:
            raise ValueError(f"closure_orbital_pull_program(table_mode={table_mode!r}) requires g_grid.")
        plan_2z = g_grid.sphere_plan_2z
        stream_base_mode = "ch42" if table_mode == "stream_ch42" else "ch65"
        c_blk_s = max(2, (int(ch_chunk) // 2) * 2)
        i_ch_np, j_ch_np, js_ch_np, hs_ch_np, n_ch_chunks = btm.theta_channel_chunks(stream_base_mode, c_blk_s)
        n_ch_s = btf.THETA_COMPRESSED_42 if stream_base_mode == "ch42" else btf.THETA_COMPRESSED_65
        pad_ch_s = n_ch_chunks * c_blk_s - n_ch_s
    elif with_table and table_mode not in ("full80", "ch65", "ch42"):
        raise ValueError(f"Unknown table_mode {table_mode!r}.")

    def local(rows, index, k_crys, energy, weight, ham_t, table, half, atoms_t, b, c, e_ref, partner, g_tables):
        g_cart, cart, v_scf, proj_t = ham_t
        n_k, n, ng_tot = (int(d) for d in rows.shape)
        n_g_orb = int(index.shape[1])
        spins = ng_tot // n_g_orb
        p_ch = 1 if real_gamma else 2 * spins
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n, dtype=jnp.int32)
        part_g = (partner[0] if partner.ndim == 2 else partner) if real_gamma else None
        zero_k = jnp.zeros(3, dtype=jnp.float64) if real_gamma else None

        hoisted_base = None
        if proj_mode == "sharded_hoisted":
            ic, pc, bc, cc, nc, cov = proj_t
            ag = lambda x: lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
            hoisted_base = (ag(ic), None if real_gamma else ag(pc), ag(cc), ag(nc), cov)
            beta_init = ag(bc)
        elif proj_mode in ("sharded_stream", "replicated"):
            beta_init = proj_t[2]
        else:
            beta_init = jnp.zeros((), dtype=jnp.float64)

        cell_all = ch_sched = None
        if is_stream:
            n_loc_g = int(table.shape[0])
            tg = jnp.pad(table, ((0, 0), (0, pad_ch_s))) if pad_ch_s > 0 else table
            tg_chunks = jnp.transpose(tg.reshape(n_loc_g, n_ch_chunks, c_blk_s), (1, 0, 2))
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            ch_meta = lax.optimization_barrier((
                jnp.asarray(i_ch_np), jnp.asarray(j_ch_np), jnp.asarray(js_ch_np), jnp.asarray(hs_ch_np),
            ))
            ch_sched = (tg_chunks, *ch_meta)

        even_rg = bool(real_gamma and n >= 2 and micro_batch is None)
        few = tile_units(
            (8.0 if real_gamma else 16.0) * 10.0 * btm.N_ORB * spins * n_r,
            n,
            floor=(2 if even_rg else 1),
            balanced=True,
            multiple=(2 if even_rg else 1),
            cap_bytes=static_cap_bytes(0.25),
        )
        if even_rg and (few % 2 == 1) and few < n:
            few = min(n, few + 1)
        if micro_batch is not None:
            few = max(1, min(few, int(micro_batch)))
        at_index = at_pos = at_basis = None
        n_at_g = n_s = rank = 0
        if has_atoms:
            at_idx_in, at_pos_in, at_basis = atoms_t
            if atoms_sharded and atoms_meta_sharded:
                at_index = lax.all_gather(at_idx_in, ("x", "y"), axis=0, tiled=True)
                at_pos = None if real_gamma else lax.all_gather(at_pos_in, ("x", "y"), axis=0, tiled=True)
            elif atoms_sharded:
                n_at_pad = int(mesh.size) * int(at_basis.shape[0])
                pad_a = n_at_pad - int(at_idx_in.shape[0])
                if pad_a < 0:
                    raise ValueError(
                        f"closure_orbital_pull: atoms.index leading dim ({int(at_idx_in.shape[0])}) "
                        f"exceeds padded sharded atom count ({n_at_pad})."
                    )
                at_index = jnp.pad(at_idx_in, ((0, pad_a), (0, 0))) if pad_a else at_idx_in
                at_pos = (
                    None if real_gamma
                    else (jnp.pad(at_pos_in, ((0, pad_a), (0, 0), (0, 0))) if pad_a else at_pos_in)
                )
            else:
                at_index = at_idx_in
                at_pos = None if real_gamma else at_pos_in
            n_at_g, n_s = int(at_index.shape[0]), int(at_index.shape[1])
            rank = int(at_basis.shape[2])
            n_x = int(b.shape[1])
            bytes_per_orb_at = 4.0 * 8.0 * (2.0 * p_ch) * n_at_g * (n_s + n_x * rank)
            max_b_mem = tile_units(max(1.0, bytes_per_orb_at), n, cap_bytes=static_cap_bytes(0.15))
            min_b = 2 if (even_rg and int(max_batch) >= 2) else 1
            cap_b = max(min_b, min(int(max_batch), max_b_mem))
            if few > cap_b:
                few = cap_b
                if even_rg and (few % 2 == 1) and few > 2:
                    few -= 1
            cap_b = max(few, cap_b)
            n_micro_tot = -(-n // few)
            max_sub = max(1, cap_b // few)
            n_wide = -(-n_micro_tot // max_sub)
            n_sub = -(-n_micro_tot // n_wide)
            n_batch = n_sub * few
        else:
            n_wide = -(-n // few)
            n_sub = 1
            n_batch = few

        def _finish_grad(g_c):
            # df = Re sum(first dcoeff) = 2 Re <dcoeff|open>; for real-gamma 2-for-1 packing,
            # projecting onto the even-in-G subspace cancels the paired cross-term identically
            # (R-linear in g_c, so applying after jax.jvp matches projecting inside every micro-step).
            op = 0.5 * jnp.conj(g_c)
            return 0.5 * (op + jnp.conj(jnp.take(op, part_g, axis=-1))) if real_gamma else op

        def _local_table_val(g_m, w_m):
            if table_mode == "full80":
                return jnp.sum(w_m * btm.table_values(table[None], g_m)[0])
            return jnp.sum(w_m * btm.table_values_compressed(table[None], g_m, mode=table_mode)[0])

        def _stream_table_g_val_and_grad(g_m, w_m):
            """Regime B streaming: ch_blk real IFFTs at a time -> exact ``(loc_val, g_bar_m)`` (0 table_r)."""
            is_c = jnp.iscomplexobj(g_m)

            def _ch_step(acc, ch_args):
                val_c, gb_c = acc
                blk_g, ic, jc, jsc, hsc = ch_args
                p_r = btf._g_real_rows_to_rbox(blk_g, g_tables.partner_loc, cell_all, plan_2z, n_r)

                def _ch_e(g_in):
                    gi, gj, g15 = g_in[ic], g_in[jc], g_in[15]
                    js, hs = jsc[:, None, None, None], hsc[:, None, None, None]
                    pw = p_r[:, None, :] * w_m[None, :, None]
                    if is_c:
                        rhs_r = js * gj.real + hs * g15[None].real
                        rhs_i = js * gj.imag + hs * g15[None].imag
                        prod = jnp.sum(gi.real * rhs_r + gi.imag * rhs_i, axis=2)
                    else:
                        prod = jnp.sum(gi * (js * gj + hs * g15[None]), axis=2)
                    return jnp.sum(pw * prod)

                v_ch, vjp_ch = jax.vjp(_ch_e, g_m)
                (gb_ch,) = vjp_ch(jnp.asarray(1.0, dtype=jnp.float64))
                return (val_c + v_ch, gb_c + gb_ch), None

            (val_tot, gb_tot), _ = lax.scan(
                _ch_step,
                (jnp.asarray(0.0, dtype=jnp.float64), jnp.zeros_like(g_m)),
                ch_sched,
                unroll=1,
            )
            return val_tot, gb_tot

        def one(total, args):
            coeff_w, e_w, w_w, k_i = args
            k = zero_k if real_gamma else k_crys[k_i]
            ix = index[k_i]

            def _eval_g(c_m, e_m, v_in, beta_in):
                c_r = c_m.reshape(few, spins, n_g_orb)
                if proj_mode == "sharded_hoisted":
                    ig, pg, cg, ng, cov = hoisted_base
                    return bto.orbital_functions_sharded(
                        c_r, ix, k, e_m, g_cart, cart, v_in, None,
                        plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                        hoisted_proj=(ig, pg, beta_in, cg, ng, cov),
                    )
                if proj_mode == "sharded_stream":
                    return bto.orbital_functions_sharded(
                        c_r, ix, k, e_m, g_cart, cart, v_in, proj_t,
                        plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                        hoisted_proj=None, beta_own=beta_in,
                    )
                proj_obj = (btm.Projectors(proj_t[0], proj_t[1], beta_in, proj_t[3], proj_t[4])
                            if proj_mode == "replicated" else None)
                return btm.orbital_functions(
                    c_r, ix, k, e_m, btm.Hamiltonian(g_cart, cart, v_in, proj_obj),
                    plan=plan, real_gamma=real_gamma,
                )

            if not has_atoms:
                def gradient_no_atoms(e_w_in):
                    if not with_table:
                        return (
                            jnp.asarray(0.0, dtype=jnp.float64),
                            (jnp.zeros_like(coeff_w[0]), jnp.zeros_like(v_scf), jnp.zeros_like(beta_init),
                             jnp.zeros_like(b), jnp.zeros_like(c)),
                        )
                    if is_stream:
                        g_m, back_fn = jax.vjp(
                            lambda c_in, v_in, beta_in: _eval_g(c_in, e_w_in[0], v_in, beta_in),
                            coeff_w[0], v_scf, beta_init,
                        )
                        val_b, gb_m = _stream_table_g_val_and_grad(g_m, w_w[0])
                        c_bar_b, v_bar_b, beta_bar_b = back_fn(gb_m)
                    else:
                        def _loc_only(c_in, v_in, beta_in):
                            return _local_table_val(_eval_g(c_in, e_w_in[0], v_in, beta_in), w_w[0])

                        val_b, (c_bar_b, v_bar_b, beta_bar_b) = jax.value_and_grad(
                            _loc_only, argnums=(0, 1, 2)
                        )(coeff_w[0], v_scf, beta_init)
                    return (
                        lax.stop_gradient(val_b),
                        (c_bar_b, *lax.stop_gradient((v_bar_b, beta_bar_b)), jnp.zeros_like(b), jnp.zeros_like(c)),
                    )

                (own_val, (first, *parts)), (_, (slope, *_)) = jax.jvp(
                    gradient_no_atoms, (e_w,), (jnp.ones_like(e_w),))
                return (jax.tree.map(jnp.add, total, (*parts, own_val)),
                        (_finish_grad(first), _finish_grad(slope)))

            phase = None if real_gamma else jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", at_pos, k))

            def _eval_phi_raw(c_m, e_m, v_in, beta_in):
                c_r = c_m.reshape(few, spins, n_g_orb)
                if proj_mode == "sharded_hoisted":
                    ig, pg, cg, ng, cov = hoisted_base
                    return bto.orbital_phi_sharded(
                        c_r, ix, k, e_m, g_cart, cart, v_in, None,
                        plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                        hoisted_proj=(ig, pg, beta_in, cg, ng, cov),
                    )
                if proj_mode == "sharded_stream":
                    return bto.orbital_phi_sharded(
                        c_r, ix, k, e_m, g_cart, cart, v_in, proj_t,
                        plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                        hoisted_proj=None, beta_own=beta_in,
                    )
                p_t = ((proj_t[0], proj_t[1], beta_in, proj_t[3], proj_t[4])
                       if proj_mode == "replicated" else None)
                return _orbital_phi_replicated(
                    c_r, ix, k, e_m, g_cart, cart, v_in, p_t, plan=plan, real_gamma=real_gamma,
                )

            def _to_phi(psi_rem):
                if real_gamma:
                    return jnp.transpose(psi_rem[..., at_index], (3, 2, 0, 1, 4))
                phi = psi_rem[..., at_index] * phase
                phi = jnp.concatenate([phi.real, phi.imag], axis=2)
                return jnp.transpose(phi, (3, 2, 0, 1, 4))          # (atom, p, 2, few, s)

            def _run_atom_energy(phi_b, e_w_in):
                e_b = e_w_in.reshape(n_batch)
                w_b = w_w.reshape(n_batch)
                if not atoms_sharded:
                    right_b = lax.map(lambda x: jnp.einsum("puns,xs,sr->punxr", *x), (phi_b, b, at_basis))

                    def _atom_energy(phi_arg, b_arg, c_arg):
                        d = btm._pair_coefficients(e_ref - e_b)
                        on_atoms = lax.map(
                            jax.checkpoint(
                                lambda x: atom_closure_value(*x, d),
                                policy=jax.checkpoint_policies.dots_saveable,
                            ),
                            (phi_arg, right_b, b_arg, c_arg, half),
                        )
                        return jnp.sum(w_b * (jnp.sum(on_atoms, axis=0) / float(n_r ** 2)))

                    return jax.value_and_grad(_atom_energy, argnums=(0, 1, 2))(phi_b, b, c)

                # atoms_sharded=True: exchange phi across ("x", "y") OUTSIDE value_and_grad,
                # re-chunk P * n_batch into chunks of <= max_batch (1 chunk with 0 lax.scan when
                # P * n_batch <= max_batch!), and hoist right_own OUTSIDE value_and_grad / checkpoint!
                if p_sz > 1:
                    phi_own = all_to_all(phi_b, ("x", "y"), split_axis=0, concat_axis=3, tiled=True)
                    e_all = lax.all_gather(e_b, ("x", "y"), axis=0, tiled=True)
                    w_all = lax.all_gather(w_b, ("x", "y"), axis=0, tiled=True)
                else:
                    phi_own, e_all, w_all = phi_b, e_b, w_b
                n_own_at = int(at_basis.shape[0])
                n_tot_o = p_sz * n_batch
                o_cap = max(1, min(int(max_batch), n_tot_o))
                n_och = -(-n_tot_o // o_cap)
                o_chunk = -(-n_tot_o // n_och)
                pad_o = n_och * o_chunk - n_tot_o

                if n_och == 1:
                    right_own = lax.map(lambda x: jnp.einsum("puns,xs,sr->punxr", *x), (phi_own, b, at_basis))

                    def _atom_energy_sharded_1(phi_arg, b_arg, c_arg):
                        d_all = btm._pair_coefficients(e_ref - e_all)
                        on_atoms = lax.map(
                            jax.checkpoint(
                                lambda x: atom_closure_value(*x, d_all),
                                policy=jax.checkpoint_policies.dots_saveable,
                            ),
                            (phi_arg, right_own, b_arg, c_arg, half),
                        )
                        return jnp.sum(w_all * (jnp.sum(on_atoms, axis=0) / float(n_r ** 2)))

                    atom_val, (phi_bar_own, b_bar_own, c_bar_own) = jax.value_and_grad(
                        _atom_energy_sharded_1, argnums=(0, 1, 2)
                    )(phi_own, b, c)
                else:
                    phi_pad = (
                        jnp.pad(phi_own, ((0, 0), (0, 0), (0, 0), (0, pad_o), (0, 0)))
                        if pad_o > 0 else phi_own
                    )
                    e_pad = jnp.pad(e_all, (0, pad_o)) if pad_o > 0 else e_all
                    w_pad = jnp.pad(w_all, (0, pad_o)) if pad_o > 0 else w_all
                    phi_chunks_fixed = jnp.moveaxis(
                        phi_pad.reshape(n_own_at, p_ch, 2, n_och, o_chunk, n_s), 3, 0)
                    e_chunks = e_pad.reshape(n_och, o_chunk)
                    w_chunks = w_pad.reshape(n_och, o_chunk)
                    right_chunks = lax.map(
                        lambda pc: lax.map(lambda x: jnp.einsum("puns,xs,sr->punxr", *x), (pc, b, at_basis)),
                        phi_chunks_fixed,
                    )

                    def _atom_energy_sharded_n(phi_arg, b_arg, c_arg):
                        phi_arg_chunks = jnp.moveaxis(
                            phi_arg.reshape(n_own_at, p_ch, 2, n_och, o_chunk, n_s), 3, 0)

                        def _o_chunk(acc_v, ch_args):
                            phi_c, right_c, e_c, w_c = ch_args
                            d_c = btm._pair_coefficients(e_ref - e_c)
                            on_atoms = lax.map(
                                jax.checkpoint(
                                    lambda x: atom_closure_value(*x, d_c),
                                    policy=jax.checkpoint_policies.dots_saveable,
                                ),
                                (phi_c, right_c, b_arg, c_arg, half),
                            )
                            return acc_v + jnp.sum(w_c * (jnp.sum(on_atoms, axis=0) / float(n_r ** 2))), None

                        val_tot, _ = lax.scan(
                            _o_chunk,
                            jnp.asarray(0.0, dtype=jnp.float64),
                            (phi_arg_chunks, right_chunks, e_chunks, w_chunks),
                            unroll=1,
                        )
                        return val_tot

                    atom_val, (phi_bar_pad, b_bar_own, c_bar_own) = jax.value_and_grad(
                        _atom_energy_sharded_n, argnums=(0, 1, 2)
                    )(phi_pad, b, c)
                    phi_bar_own = phi_bar_pad[:, :, :, :n_tot_o, :] if pad_o > 0 else phi_bar_pad
                phi_bar_b = (
                    all_to_all(phi_bar_own, ("x", "y"), split_axis=3, concat_axis=0, tiled=True)
                    if p_sz > 1 else phi_bar_own
                )
                return atom_val, (phi_bar_b, b_bar_own, c_bar_own)

            def gradient(e_w_in):
                if n_sub == 1:
                    # 1-pass fused jax.vjp: eliminates duplicate Pass-1 _eval_phi_raw FFTs + V_NL!
                    if with_table and is_stream:
                        def _fwd_stream(c_in, v_in, beta_in):
                            g_m = _eval_g(c_in, e_w_in[0], v_in, beta_in)
                            phi_m = _to_phi(jnp.stack([g_m[0], btm.remainder(g_m)], axis=0))
                            return g_m, phi_m

                        (g_m, phi_b), back_fn = jax.vjp(_fwd_stream, coeff_w[0], v_scf, beta_init)
                        atom_val, (phi_bar_b, b_bar_b, c_bar_b) = _run_atom_energy(phi_b, e_w_in)
                        loc_val_b, gb_m = _stream_table_g_val_and_grad(g_m, w_w[0])
                        first_b, v_bar_b, beta_bar_b = back_fn((gb_m, phi_bar_b))
                    elif with_table:
                        def _fwd_g_and_phi(c_in, v_in, beta_in):
                            g_m = _eval_g(c_in, e_w_in[0], v_in, beta_in)
                            phi_m = _to_phi(jnp.stack([g_m[0], btm.remainder(g_m)], axis=0))
                            return phi_m, _local_table_val(g_m, w_w[0])

                        (phi_b, loc_val_b), back_fn = jax.vjp(_fwd_g_and_phi, coeff_w[0], v_scf, beta_init)
                        atom_val, (phi_bar_b, b_bar_b, c_bar_b) = _run_atom_energy(phi_b, e_w_in)
                        first_b, v_bar_b, beta_bar_b = back_fn((phi_bar_b, jnp.ones_like(loc_val_b)))
                    else:
                        def _fwd_phi(c_in, v_in, beta_in):
                            return _to_phi(_eval_phi_raw(c_in, e_w_in[0], v_in, beta_in))

                        phi_b, back_fn = jax.vjp(_fwd_phi, coeff_w[0], v_scf, beta_init)
                        atom_val, (phi_bar_b, b_bar_b, c_bar_b) = _run_atom_energy(phi_b, e_w_in)
                        first_b, v_bar_b, beta_bar_b = back_fn(phi_bar_b)
                        loc_val_b = jnp.asarray(0.0, dtype=jnp.float64)
                    return (
                        lax.stop_gradient(loc_val_b + atom_val),
                        (first_b, *lax.stop_gradient((v_bar_b, beta_bar_b, b_bar_b, c_bar_b))),
                    )

                # n_sub > 1: micro-batched lax.scan keeps peak orbital tape bounded to `few` orbitals.
                phi_sub = lax.map(
                    lambda am: _to_phi(_eval_phi_raw(am[0], am[1], v_scf, beta_init)),
                    (coeff_w, e_w_in),
                )
                phi_b = jnp.transpose(phi_sub, (1, 2, 3, 0, 4, 5)).reshape(
                    n_at_g, p_ch, 2, n_batch, n_s)
                atom_val, (phi_bar_b, b_bar_b, c_bar_b) = _run_atom_energy(phi_b, e_w_in)

                def _micro_vg(c_m, e_m, w_m, pb_m):
                    if with_table and is_stream:
                        def _fwd_s(c_in, v_in, beta_in):
                            g_m = _eval_g(c_in, e_m, v_in, beta_in)
                            phi_m = _to_phi(jnp.stack([g_m[0], btm.remainder(g_m)], axis=0))
                            return g_m, phi_m

                        (g_m, _), back_s = jax.vjp(_fwd_s, c_m, v_scf, beta_init)
                        loc_v, gb_m = _stream_table_g_val_and_grad(g_m, w_m)
                        c_bar_m, v_bar_m, beta_bar_m = back_s((gb_m, pb_m))
                        return (
                            lax.stop_gradient(loc_v),
                            c_bar_m,
                            lax.stop_gradient(v_bar_m),
                            lax.stop_gradient(beta_bar_m),
                        )

                    def _micro_loss(c_in, v_in, beta_in):
                        if with_table:
                            g_m = _eval_g(c_in, e_m, v_in, beta_in)
                            phi_m = _to_phi(jnp.stack([g_m[0], btm.remainder(g_m)], axis=0))
                            loc_v = _local_table_val(g_m, w_m)
                            return loc_v + jnp.sum(pb_m * phi_m), loc_v
                        phi_m = _to_phi(_eval_phi_raw(c_in, e_m, v_in, beta_in))
                        return jnp.sum(pb_m * phi_m), jnp.asarray(0.0, dtype=jnp.float64)

                    (_, loc_v), (c_bar_m, v_bar_m, beta_bar_m) = jax.value_and_grad(
                        _micro_loss, argnums=(0, 1, 2), has_aux=True
                    )(c_m, v_scf, beta_init)
                    return (
                        lax.stop_gradient(loc_v),
                        c_bar_m,
                        lax.stop_gradient(v_bar_m),
                        lax.stop_gradient(beta_bar_m),
                    )

                phi_bar_sub = jnp.transpose(
                    phi_bar_b.reshape(n_at_g, p_ch, 2, n_sub, few, n_s),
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
                first_b = c_bar_sub.reshape(n_batch, ng_tot)
                return (
                    lax.stop_gradient(loc_val_b + atom_val),
                    (first_b, *lax.stop_gradient((v_bar_b, beta_bar_b, b_bar_b, c_bar_b))),
                )

            (own_value, (first, *parts)), (_, (slope, *_)) = jax.jvp(
                gradient, (e_w,), (jnp.ones_like(e_w),))
            return (jax.tree.map(jnp.add, total, (*parts, own_value)),
                    (_finish_grad(first), _finish_grad(slope)))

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
        if has_atoms and atoms_sharded:
            # Already summed over all ranks' orbitals via all_to_all(phi) and sharded on P(("x", "y"), ...)!
            b_bar, c_bar = b_acc, c_acc
        else:
            b_bar = ordered_psum(b_acc, ("x", "y"))
            c_bar = ordered_psum(c_acc, ("x", "y"))
        total_val = ordered_psum(val_acc, ("x", "y"))
        # CRITICAL DOUBLE-REDUCTION GUARD:
        # - sharded_stream: JAX transposes all_gather(beta_own) -> psum_scatter, so beta_acc is ALREADY
        #   summed over all ranks' orbitals and scattered to each rank's own atoms (do NOT psum!).
        # - sharded_hoisted: differentiated w.r.t. gathered beta_g -> ONE ordered_psum_scatter outside scan.
        # - replicated: differentiated w.r.t. replicated beta -> ordered_psum across ranks.
        if proj_mode == "sharded_stream":
            beta_bar = beta_acc
        elif proj_mode == "sharded_hoisted":
            beta_bar = ordered_psum_scatter(beta_acc, ("x", "y"), scatter_dimension=0, tiled=True)
        elif proj_mode == "replicated":
            beta_bar = ordered_psum(beta_acc, ("x", "y"))
        else:
            beta_bar = beta_acc
        rows_out = tuple(x.reshape(n_k, n_wide * n_batch, ng_tot)[:, :n] for x in out)
        return rows_out, (v_bar, beta_bar, b_bar, c_bar, total_val)

    if not has_atoms:
        atoms_spec = rep
    elif atoms_sharded:
        idx_spec = at_shard_2d if atoms_meta_sharded else rep
        pos_spec = rep if real_gamma else (at_shard_3d if atoms_meta_sharded else rep)
        atoms_spec = (idx_spec, pos_spec, at_shard_3d)
    else:
        atoms_spec = (rep, rep, rep)
    table_spec = at_shard_2d if is_stream else rep
    g_tables_spec = btf._G_TABLES_SPEC if is_stream else rep
    half_spec = at_shard_4d if (has_atoms and atoms_sharded) else rep
    b_spec = at_shard_3d if (has_atoms and atoms_sharded) else rep
    c_spec = at_shard_6d if (has_atoms and atoms_sharded) else rep
    ham_spec = bto._ham_specs_for_mode(proj_mode)
    beta_out_spec = at_shard_3d if proj_mode in ("sharded_hoisted", "sharded_stream") else rep
    b_out_spec = at_shard_3d if (has_atoms and atoms_sharded) else rep
    c_out_spec = at_shard_6d if (has_atoms and atoms_sharded) else rep
    return compiled(
        mesh, local,
        (rows_spec, rep, rep, rep, rep, ham_spec, table_spec, half_spec, atoms_spec,
         b_spec, c_spec, rep, rep, g_tables_spec),
        ((rows_spec, rows_spec), (rep, beta_out_spec, b_out_spec, c_out_spec, rep)),
    )


def closure_orbital_pull(
    mesh,
    rows,
    index,
    k_crys,
    energy,
    weight,
    ham: btm.Hamiltonian,
    table,
    half,
    atoms: btf.Atoms | None,
    b,
    c,
    e_ref,
    *,
    plan=None,
    with_table: bool = True,
    proj_mode: str | None = None,
    a_chunk: int | None = None,
    max_batch: int = 64,
    micro_batch: int | None = None,
    real_gamma: bool = False,
    partner=None,
    atoms_sharded: bool | None = None,
    table_mode: str | None = None,
    g_grid=None,
    g_tables=None,
    ch_chunk: int = 8,
):
    """Evaluate per-orbital closure value and gradients w.r.t. ``(rows, e, v_scf, beta, b, c)``.

    Takes only arrays and small tables (never whole ``Preparation``).  Returns
    ``((opened, slope), (v_bar, beta_bar, b_bar, c_bar, value))`` where ``beta_bar`` is sharded
    on ``P(('x', 'y'), None, None)`` when ``ham.projectors`` is :class:`ShardedProjectors`, and
    ``b_bar``, ``c_bar`` are sharded on ``P(('x', 'y'), ...)`` when ``atoms_sharded=True``
    (auto-detected when ``half`` is sharded on ``('x', 'y')``).

    ``table`` may be:
    - ``(5, 16, n_r)`` replicated (``table_mode='full80'``),
    - ``(65, n_r)`` or ``(42, n_r)`` compressed replicated (``table_mode='ch65'`` / ``'ch42'``),
    - ``(n_2z_pad, 65 or 42)`` G-space sharded (``table_mode='stream_ch65'`` / ``'stream_ch42'``,
      with ``g_grid`` and ``g_tables``) for Regime B streaming.
    """
    from common.collectives import device_put_process_local_cached
    from common.fft_helpers import SphereBoxPlan
    from jax.sharding import NamedSharding, PartitionSpec as P
    from . import band_tail_orbitals as bto

    if real_gamma:
        if partner is None:
            raise ValueError("closure_orbital_pull(..., real_gamma=True) requires partner.")
        if int(rows.shape[2]) != int(index.shape[1]):
            raise ValueError("closure_orbital_pull(..., real_gamma=True) requires scalar (nspinor=1) orbitals.")

    def _is_sharded_xy(arr) -> bool:
        spec = getattr(getattr(arr, "sharding", None), "spec", None)
        return bool(spec is not None and len(spec) >= 1 and spec[0] == ("x", "y"))

    grid = tuple(int(v) for v in ham.v_scf.shape)
    plan_use = SphereBoxPlan.full(grid) if plan is None else plan
    auto_mode, auto_chunk = bto._proj_mode_and_chunk(ham, mesh)
    mode_use = auto_mode if proj_mode is None else str(proj_mode)
    chunk_use = auto_chunk if a_chunk is None else int(a_chunk)
    ham_t = bto._pack_ham_for_shard_map(ham, mesh, mode_use)
    rep = NamedSharding(mesh, P())
    zero_s = device_put_process_local_cached(np.float64(0.0), rep)
    has_atoms = atoms is not None and half is not None
    atoms_sh_use = (_is_sharded_xy(half) if atoms_sharded is None else bool(atoms_sharded)) if has_atoms else False
    atoms_meta_sh = bool(atoms_sh_use and _is_sharded_xy(atoms.index))
    if atoms_sh_use and not real_gamma and _is_sharded_xy(atoms.position) != atoms_meta_sh:
        raise ValueError(
            "closure_orbital_pull: atoms.index and atoms.position must have matching ('x', 'y') sharding "
            "when atoms_sharded=True and real_gamma=False."
        )

    if with_table and table is None:
        raise ValueError("closure_orbital_pull: table must not be None when with_table=True.")
    if not with_table:
        t_mode_use = "full80"
    elif table_mode is not None:
        t_mode_use = str(table_mode)
    elif g_grid is not None and g_tables is not None:
        n_c = int(table.shape[-1])
        if n_c == btf.THETA_COMPRESSED_42:
            t_mode_use = "stream_ch42"
        elif n_c == btf.THETA_COMPRESSED_65:
            t_mode_use = "stream_ch65"
        else:
            raise ValueError(f"closure_orbital_pull: unexpected streamed table channels {n_c} (expected 42 or 65).")
    elif table.ndim == 3:
        t_mode_use = "full80"
    elif table.ndim == 2:
        n_c = int(table.shape[0])
        if n_c == btf.THETA_COMPRESSED_42:
            t_mode_use = "ch42"
        elif n_c == btf.THETA_COMPRESSED_65:
            t_mode_use = "ch65"
        else:
            raise ValueError(f"closure_orbital_pull: unexpected compressed table channels {n_c} (expected 42 or 65).")
    else:
        raise ValueError(f"closure_orbital_pull: unexpected table shape {table.shape}.")

    is_stream = bool(with_table and t_mode_use in ("stream_ch65", "stream_ch42"))
    table_arg = table if with_table else zero_s
    g_tables_arg = g_tables if is_stream else zero_s
    g_grid_arg = g_grid if is_stream else None
    atoms_t = (
        (atoms.index, zero_s if real_gamma else atoms.position, atoms.basis)
        if has_atoms else zero_s
    )
    half_arg = half if has_atoms else zero_s
    b_arg = b if has_atoms else zero_s
    c_arg = c if has_atoms else zero_s
    e_ref_arg = (e_ref if isinstance(e_ref, jax.Array)
                 else device_put_process_local_cached(np.float64(e_ref), rep))
    k_arg = zero_s if (real_gamma and k_crys is None) else k_crys
    partner_arg = partner if real_gamma else zero_s
    prog = closure_orbital_pull_program(
        mesh, plan_use, mode_use, chunk_use, bool(with_table), bool(has_atoms),
        int(max_batch), micro_batch, bool(real_gamma),
        bool(atoms_sh_use), bool(atoms_meta_sh), t_mode_use, g_grid_arg, int(ch_chunk),
    )
    return prog(
        rows, index, k_arg, energy, weight, ham_t, table_arg, half_arg, atoms_t, b_arg, c_arg, e_ref_arg,
        partner_arg, g_tables_arg,
    )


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
        fifth = getattr(tail.crystal, "fifth", None)
        if fifth is not None:
            n_ext = int(tail.n_external)
            x = fifth.states(n_ext)
            full = full + symmetrized(x, tail.crystal.levels.energy[:, :n_ext], irr_idx) / x.shape[1]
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
