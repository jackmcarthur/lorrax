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
                    x = blocks.values_from_g(
                        table_rep, g_grid, g_tables, ham,
                        n_bands=n_ext, ch_chunk=8, alias_free=alias_free,
                    )
                else:
                    pull_comp = btf.expand_table_g_compressed_to_rbox_program(
                        mesh_xy, g_grid, alias_free)(table_rep, g_tables)
                    safe_delete(table_rep)
                    table_rep = pull_comp
                    pull_in = pull_comp if b_mesh == mesh_xy else here(pull_comp)
                    x = blocks.values(
                        pull_in, ham, n_bands=n_ext,
                        table_mode=("ch42" if alias_free else "ch65"),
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


def _dg_de(g):
    """Exact analytical ``d/de_n`` of ``orbital_functions`` (linear in ``e_n``, 0 FFTs)."""
    return jnp.zeros_like(g).at[5].set(-g[1]).at[6:9].set(-g[2:5]).at[15].set(-0.5 * g[0])


def _dphi_de(phi):
    """Exact ``d/de_n`` of ``phi = [psi, (H - e_n) psi]`` on atom spheres (``[0, -psi]``)."""
    return jnp.stack([jnp.zeros_like(phi[:, :, 0]), -phi[:, :, 0]], axis=2)


def _adj_dphi_de(phi_bar):
    """Exact adjoint ``(d/de_n)^T`` on atom-sphere cotangents (``[-phi_bar_1, 0]``)."""
    return jnp.stack([-phi_bar[:, :, 1], jnp.zeros_like(phi_bar[:, :, 1])], axis=2)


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
    remat_orbital: bool = False,
):
    """Compiled ``shard_map`` backward pass through orbital closure (value + slopes + parameter gradients).

    Decouples the full-grid 15-FFT ``orbital_functions`` micro-batches (``few``) from the wide
    atom-sphere :func:`atom_closure_value` GEMMs (``n_batch <= max_batch``) so ``half`` is read
    once per wide batch rather than once per orbital.  For ``n_sub == 1``, fuses orbital forward
    evaluation and backward differentiation into ONE ``jax.vjp`` pass (zero duplicate FFT/V_NL).

    Wall #1 Fix F4: drops the ``real_gamma`` ``floor=2`` constraint whenever ``2 * tape_1 > cap_fft``
    and auto-enables ``remat_orbital`` when ``tape_1 > cap_fft`` (large ``n_r`` grids; 0 runtime cost
    when ``tape_1 <= cap_fft``), combining ``jax.checkpoint`` around the 15-FFT forward with exact
    analytical ``e_n``-linearity to eliminate outer ``jax.jvp``-over-``jax.vjp`` tape doubling (~4-6x
    peak FFT tape reduction).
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

        tape_1 = (8.0 if real_gamma else 16.0) * 10.0 * btm.N_ORB * spins * n_r
        cap_fft = static_cap_bytes(0.25)
        use_remat = bool(remat_orbital) or (tape_1 > float(cap_fft))
        even_rg = bool(real_gamma and n >= 2 and micro_batch is None and (2.0 * tape_1 <= float(cap_fft)))
        few = tile_units(
            tape_1,
            n,
            floor=(2 if even_rg else 1),
            balanced=True,
            multiple=(2 if even_rg else 1),
            cap_bytes=cap_fft,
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
            # projecting onto the even-in-G subspace cancels the paired cross-term identically.
            op = 0.5 * jnp.conj(g_c)
            return 0.5 * (op + jnp.conj(jnp.take(op, part_g, axis=-1))) if real_gamma else op

        def _local_table_val(g_m, w_m):
            if table_mode == "full80":
                return jnp.sum(w_m * btm.table_values(table[None], g_m)[0])
            return jnp.sum(w_m * btm.table_values_compressed(table[None], g_m, mode=table_mode)[0])

        _dg_src_idx = jnp.asarray((0, 0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0), dtype=jnp.int32)
        _dg_src_sc = jnp.asarray(
            (0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5),
            dtype=jnp.float64,
        )

        def _stream_table_g_val_and_grad(g_m, w_m, *, with_de: bool = False):
            """Regime B streaming: ch_blk real IFFTs at a time -> exact ``(loc_val, g_bar_m[, g_bar_dot])``."""
            is_c = jnp.iscomplexobj(g_m)
            one_s = jnp.asarray(1.0, dtype=jnp.float64)

            def _ch_step(acc, ch_args):
                val_c, gb_c, gbd_c = acc
                blk_g, ic, jc, jsc, hsc = ch_args
                p_r = btf._g_real_rows_to_rbox(blk_g, g_tables.partner_loc, cell_all, plan_2z, n_r)
                js, hs = jsc[:, None, None, None], hsc[:, None, None, None]
                pw = p_r[:, None, :] * w_m[None, :, None]

                def _ch_e(gi, gj, g15):
                    if is_c:
                        rhs_r = js * gj.real + hs * g15[None].real
                        rhs_i = js * gj.imag + hs * g15[None].imag
                        prod = jnp.sum(gi.real * rhs_r + gi.imag * rhs_i, axis=2)
                    else:
                        prod = jnp.sum(gi * (js * gj + hs * g15[None]), axis=2)
                    return jnp.sum(pw * prod)

                v_ch, vjp_ch = jax.vjp(_ch_e, g_m[ic], g_m[jc], g_m[15])
                dgi, dgj, dg15 = vjp_ch(one_s)
                gb_next = gb_c.at[ic].add(dgi).at[jc].add(dgj).at[15].add(dg15)
                if with_de:
                    gdi = _dg_src_sc[ic, None, None, None] * g_m[_dg_src_idx[ic]]
                    gdj = _dg_src_sc[jc, None, None, None] * g_m[_dg_src_idx[jc]]
                    _, vjp_d = jax.vjp(_ch_e, gdi, gdj, -0.5 * g_m[0])
                    ddi, ddj, dd15 = vjp_d(one_s)
                    gbd_next = gbd_c.at[ic].add(ddi).at[jc].add(ddj).at[15].add(dd15)
                else:
                    gbd_next = gbd_c
                return (val_c + v_ch, gb_next, gbd_next), None

            gbd_init = jnp.zeros_like(g_m) if with_de else jnp.zeros((), dtype=jnp.float64)
            (val_tot, gb_tot, gbd_tot), _ = lax.scan(
                _ch_step,
                (jnp.asarray(0.0, dtype=jnp.float64), jnp.zeros_like(g_m), gbd_init),
                ch_sched,
                unroll=1,
            )
            return (val_tot, gb_tot, gbd_tot) if with_de else (val_tot, gb_tot)

        def one(total, args):
            coeff_w, e_w, w_w, k_i = args
            k = zero_k if real_gamma else k_crys[k_i]
            ix = index[k_i]
            phase = (None if (not has_atoms or real_gamma)
                     else jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", at_pos, k)))

            def _eval_orb(c_m, e_m, v_in, beta_in, *, phi_only: bool = False, scan_ffts: bool = False):
                c_r = c_m.reshape(few, spins, n_g_orb)
                if proj_mode == "sharded_hoisted":
                    ig, pg, cg, ng, cov = hoisted_base
                    return bto.orbital_functions_sharded(
                        c_r, ix, k, e_m, g_cart, cart, v_in, None,
                        plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                        hoisted_proj=(ig, pg, beta_in, cg, ng, cov),
                        phi_only=phi_only, scan_ffts=scan_ffts,
                    )
                if proj_mode == "sharded_stream":
                    return bto.orbital_functions_sharded(
                        c_r, ix, k, e_m, g_cart, cart, v_in, proj_t,
                        plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                        hoisted_proj=None, beta_own=beta_in,
                        phi_only=phi_only, scan_ffts=scan_ffts,
                    )
                apply_vnl = (
                    None if proj_mode != "replicated"
                    else lambda psi_flat: btm._apply_vnl_replicated(
                        psi_flat, k, (proj_t[0], proj_t[1], beta_in, proj_t[3], proj_t[4]),
                        n_r=n_r, real_gamma=real_gamma,
                    )
                )
                return btm._orbital_functions_core(
                    c_r, ix, k, e_m, g_cart, cart, v_in, apply_vnl,
                    plan=plan, real_gamma=real_gamma, phi_only=phi_only, scan_ffts=scan_ffts,
                )

            def _to_phi(psi_rem):
                if real_gamma:
                    return jnp.transpose(psi_rem[..., at_index], (3, 2, 0, 1, 4))
                phi = psi_rem[..., at_index] * phase
                phi = jnp.concatenate([phi.real, phi.imag], axis=2)
                return jnp.transpose(phi, (3, 2, 0, 1, 4))          # (atom, p, 2, few, s)

            def _eval_atom_chunk(phi_c, right_c, b_arg, c_arg, e_c, w_c):
                d_c = btm._pair_coefficients(e_ref - e_c)
                on_atoms = lax.map(
                    jax.checkpoint(
                        lambda x: atom_closure_value(*x, d_c),
                        policy=jax.checkpoint_policies.dots_saveable,
                    ),
                    (phi_c, right_c, b_arg, c_arg, half),
                )
                return jnp.sum(w_c * (jnp.sum(on_atoms, axis=0) / float(n_r ** 2)))

            def _run_atom_energy(phi_b, e_w_in):
                e_b, w_b = e_w_in.reshape(n_batch), w_w.reshape(n_batch)
                exch = bool(atoms_sharded and p_sz > 1)
                if exch:
                    phi_in = all_to_all(phi_b, ("x", "y"), split_axis=0, concat_axis=3, tiled=True)
                    e_in = lax.all_gather(e_b, ("x", "y"), axis=0, tiled=True)
                    w_in = lax.all_gather(w_b, ("x", "y"), axis=0, tiled=True)
                else:
                    phi_in, e_in, w_in = phi_b, e_b, w_b
                n_tot_o = int(e_in.shape[0])
                o_cap = max(1, min(int(max_batch), n_tot_o)) if atoms_sharded else n_tot_o
                n_och = -(-n_tot_o // o_cap)
                if n_och == 1:
                    right_in = lax.map(lambda x: jnp.einsum("puns,xs,sr->punxr", *x), (phi_in, b, at_basis))
                    atom_val, (phi_bar_in, b_bar_own, c_bar_own) = jax.value_and_grad(
                        lambda pa, ba, ca: _eval_atom_chunk(pa, right_in, ba, ca, e_in, w_in),
                        argnums=(0, 1, 2),
                    )(phi_in, b, c)
                else:
                    n_own_at = int(at_basis.shape[0])
                    o_chunk = -(-n_tot_o // n_och)
                    pad_o = n_och * o_chunk - n_tot_o
                    phi_pad = (jnp.pad(phi_in, ((0, 0), (0, 0), (0, 0), (0, pad_o), (0, 0)))
                               if pad_o > 0 else phi_in)
                    e_chunks = (jnp.pad(e_in, (0, pad_o)) if pad_o > 0 else e_in).reshape(n_och, o_chunk)
                    w_chunks = (jnp.pad(w_in, (0, pad_o)) if pad_o > 0 else w_in).reshape(n_och, o_chunk)
                    to_ch = lambda arr: jnp.moveaxis(arr.reshape(n_own_at, p_ch, 2, n_och, o_chunk, n_s), 3, 0)
                    right_chunks = lax.map(
                        lambda pc: lax.map(lambda x: jnp.einsum("puns,xs,sr->punxr", *x), (pc, b, at_basis)),
                        to_ch(phi_pad),
                    )

                    def _atom_energy_chunked(phi_arg, b_arg, c_arg):
                        val_tot, _ = lax.scan(
                            lambda acc_v, ch: (
                                acc_v + _eval_atom_chunk(ch[0], ch[1], b_arg, c_arg, ch[2], ch[3]), None,
                            ),
                            jnp.asarray(0.0, dtype=jnp.float64),
                            (to_ch(phi_arg), right_chunks, e_chunks, w_chunks),
                            unroll=1,
                        )
                        return val_tot

                    atom_val, (phi_bar_pad, b_bar_own, c_bar_own) = jax.value_and_grad(
                        _atom_energy_chunked, argnums=(0, 1, 2)
                    )(phi_pad, b, c)
                    phi_bar_in = phi_bar_pad[:, :, :, :n_tot_o, :] if pad_o > 0 else phi_bar_pad
                phi_bar_b = (
                    all_to_all(phi_bar_in, ("x", "y"), split_axis=3, concat_axis=0, tiled=True)
                    if exch else phi_bar_in
                )
                return atom_val, (phi_bar_b, b_bar_own, c_bar_own)

            def _vjp_step(c_m, e_m, w_m, *, pb_m=None, run_atoms=None):
                """Unified forward+VJP for one ``few``-orbital micro-batch."""
                need_phi = (pb_m is not None) or (run_atoms is not None)
                if not with_table and not need_phi:
                    return (
                        jnp.asarray(0.0, dtype=jnp.float64),
                        (jnp.zeros_like(c_m), jnp.zeros_like(v_scf), jnp.zeros_like(beta_init)),
                        None,
                    )

                def _fwd(c_in, v_in, beta_in):
                    if with_table:
                        g_m = _eval_orb(c_in, e_m, v_in, beta_in, phi_only=False)
                        phi_m = _to_phi(jnp.stack([g_m[0], btm.remainder(g_m)], axis=0)) if need_phi else None
                        if is_stream:
                            return (g_m, phi_m) if need_phi else g_m
                        loc_v = _local_table_val(g_m, w_m)
                        return (loc_v, phi_m) if need_phi else loc_v
                    return _to_phi(_eval_orb(c_in, e_m, v_in, beta_in, phi_only=True))

                primal, back_fn = jax.vjp(_fwd, c_m, v_scf, beta_init)
                atom_res = None
                if with_table and is_stream:
                    g_m, phi_m = primal if need_phi else (primal, None)
                    if run_atoms is not None:
                        atom_res = run_atoms(phi_m)
                        pb_use = atom_res[1][0]
                    else:
                        pb_use = pb_m
                    loc_v, gb_m = _stream_table_g_val_and_grad(g_m, w_m)
                    grads = back_fn((gb_m, pb_use) if need_phi else gb_m)
                elif with_table:
                    loc_v, phi_m = primal if need_phi else (primal, None)
                    if run_atoms is not None:
                        atom_res = run_atoms(phi_m)
                        pb_use = atom_res[1][0]
                    else:
                        pb_use = pb_m
                    one_l = jnp.ones_like(loc_v)
                    grads = back_fn((one_l, pb_use) if need_phi else one_l)
                else:
                    phi_m = primal
                    if run_atoms is not None:
                        atom_res = run_atoms(phi_m)
                        pb_use = atom_res[1][0]
                    else:
                        pb_use = pb_m
                    loc_v = jnp.asarray(0.0, dtype=jnp.float64)
                    grads = back_fn(pb_use)
                return loc_v, grads, atom_res

            def _remat_step(c_m, e_m, w_m, *, pb_m=None, pb_dot_m=None, run_atoms_jvp=None):
                """Rematerialized 15-FFT VJP + analytical ``e_n``-linear slope (zero outer ``jvp`` on FFTs)."""
                need_phi = (pb_m is not None) or (run_atoms_jvp is not None)
                if not with_table and not need_phi:
                    z_c = jnp.zeros_like(c_m)
                    return (
                        jnp.asarray(0.0, dtype=jnp.float64),
                        (z_c, z_c, jnp.zeros_like(v_scf), jnp.zeros_like(beta_init)),
                        None,
                    )
                phi_only_step = not with_table
                _eval_ckpt = jax.checkpoint(
                    lambda c_in, v_in, beta_in: _eval_orb(
                        c_in, e_m, v_in, beta_in, phi_only=phi_only_step, scan_ffts=True,
                    ),
                    policy=jax.checkpoint_policies.nothing_saveable,
                )

                def _pack_out(out_o):
                    if phi_only_step:
                        return _to_phi(out_o)
                    if need_phi:
                        return out_o, _to_phi(jnp.stack([out_o[0], btm.remainder(out_o)], axis=0))
                    return out_o

                primal, back_fn = jax.vjp(lambda c_i, v_i, b_i: _pack_out(_eval_ckpt(c_i, v_i, b_i)),
                                          c_m, v_scf, beta_init)

                def _c_adj(cot):
                    # _eval_orb is strictly linear in c_in -> VJP w.r.t. c_in has zero forward tape.
                    _, vjp_c = jax.vjp(
                        lambda c_i: _pack_out(_eval_orb(
                            c_i, e_m, v_scf, beta_init, phi_only=phi_only_step, scan_ffts=True,
                        )),
                        c_m,
                    )
                    return vjp_c(cot)[0]

                atom_res = None
                if phi_only_step:
                    phi_m = primal
                    if run_atoms_jvp is not None:
                        atom_res, pb_use, pb_dot_use = run_atoms_jvp(phi_m)
                    else:
                        pb_use, pb_dot_use = pb_m, pb_dot_m
                    slope_c = _c_adj(pb_dot_use + _adj_dphi_de(pb_use))
                    c_bar, v_bar, beta_bar = back_fn(pb_use)
                    return jnp.asarray(0.0, dtype=jnp.float64), (c_bar, slope_c, v_bar, beta_bar), atom_res

                g_m, phi_m = primal if need_phi else (primal, None)
                if run_atoms_jvp is not None:
                    atom_res, pb_use, pb_dot_use = run_atoms_jvp(phi_m)
                else:
                    pb_use, pb_dot_use = pb_m, pb_dot_m
                if is_stream:
                    loc_v, gb_m, gb_dot = _stream_table_g_val_and_grad(g_m, w_m, with_de=True)
                else:
                    @jax.checkpoint
                    def _loc_vg(g_in):
                        v_l, vjp_l = jax.vjp(lambda u: _local_table_val(u, w_m), g_in)
                        return v_l, vjp_l(jnp.asarray(1.0, dtype=jnp.float64))[0]

                    loc_v, gb_m = _loc_vg(g_m)
                    _, gb_dot = _loc_vg(_dg_de(g_m))
                gb_slope = gb_dot.at[0].add(-0.5 * gb_m[15]).at[1].add(-gb_m[5]).at[2:5].add(-gb_m[6:9])
                cot_p = (gb_m, pb_use) if need_phi else gb_m
                cot_s = (gb_slope, pb_dot_use + _adj_dphi_de(pb_use)) if need_phi else gb_slope
                # Run linear c-adjoint FIRST so gb_slope is freed before back_fn recomputes _eval_orb.
                slope_c = _c_adj(cot_s)
                c_bar, v_bar, beta_bar = back_fn(cot_p)
                return loc_v, (c_bar, slope_c, v_bar, beta_bar), atom_res

            if use_remat:
                def _run_atoms_jvp(phi_b):
                    (a_val, (pb, bb, cb)), (_, (pb_dot, _, _)) = jax.jvp(
                        _run_atom_energy, (phi_b, e_w), (_dphi_de(phi_b), jnp.ones_like(e_w)),
                    )
                    return (a_val, (pb, bb, cb)), pb, pb_dot

                if not has_atoms:
                    loc_val_b, (first, slope, v_bar_b, beta_bar_b), _ = _remat_step(coeff_w[0], e_w[0], w_w[0])
                    own_value = loc_val_b
                    parts = (v_bar_b, beta_bar_b, jnp.zeros_like(b), jnp.zeros_like(c))
                elif n_sub == 1:
                    loc_val_b, (first, slope, v_bar_b, beta_bar_b), (atom_val, (_, b_bar_b, c_bar_b)) = (
                        _remat_step(coeff_w[0], e_w[0], w_w[0], run_atoms_jvp=_run_atoms_jvp)
                    )
                    own_value = loc_val_b + atom_val
                    parts = (v_bar_b, beta_bar_b, b_bar_b, c_bar_b)
                else:
                    phi_sub = lax.map(
                        lambda am: _to_phi(_eval_orb(am[0], am[1], v_scf, beta_init, phi_only=True)),
                        (coeff_w, e_w),
                    )
                    phi_b = jnp.transpose(phi_sub, (1, 2, 3, 0, 4, 5)).reshape(n_at_g, p_ch, 2, n_batch, n_s)
                    (atom_val, (_, b_bar_b, c_bar_b)), phi_bar_b, phi_bar_dot_b = _run_atoms_jvp(phi_b)
                    pb_sub = jnp.transpose(phi_bar_b.reshape(n_at_g, p_ch, 2, n_sub, few, n_s), (3, 0, 1, 2, 4, 5))
                    pbd_sub = jnp.transpose(
                        phi_bar_dot_b.reshape(n_at_g, p_ch, 2, n_sub, few, n_s), (3, 0, 1, 2, 4, 5),
                    )

                    def _micro_step_r(m_carry, m_args):
                        v_acc, beta_acc, loc_acc = m_carry
                        c_m, e_m, w_m, pb_m, pbd_m = m_args
                        loc_v, (c_bar_m, slope_m, v_bar_m, beta_bar_m), _ = _remat_step(
                            c_m, e_m, w_m, pb_m=pb_m, pb_dot_m=pbd_m,
                        )
                        return (v_acc + v_bar_m, beta_acc + beta_bar_m, loc_acc + loc_v), (c_bar_m, slope_m)

                    (v_bar_b, beta_bar_b, loc_val_b), (c_bar_sub, slope_sub) = lax.scan(
                        _micro_step_r,
                        (jnp.zeros_like(v_scf), jnp.zeros_like(beta_init), jnp.asarray(0.0, dtype=jnp.float64)),
                        (coeff_w, e_w, w_w, pb_sub, pbd_sub),
                        unroll=1,
                    )
                    first, slope = c_bar_sub.reshape(n_batch, ng_tot), slope_sub.reshape(n_batch, ng_tot)
                    own_value = loc_val_b + atom_val
                    parts = (v_bar_b, beta_bar_b, b_bar_b, c_bar_b)
                return (jax.tree.map(jnp.add, total, (*parts, own_value)),
                        (_finish_grad(first), _finish_grad(slope)))

            def gradient(e_w_in):
                if not has_atoms:
                    loc_val_b, (first_b, v_bar_b, beta_bar_b), _ = _vjp_step(coeff_w[0], e_w_in[0], w_w[0])
                    return (
                        lax.stop_gradient(loc_val_b),
                        (first_b, *lax.stop_gradient((v_bar_b, beta_bar_b)), jnp.zeros_like(b), jnp.zeros_like(c)),
                    )
                if n_sub == 1:
                    loc_val_b, (first_b, v_bar_b, beta_bar_b), (atom_val, (_, b_bar_b, c_bar_b)) = (
                        _vjp_step(coeff_w[0], e_w_in[0], w_w[0], run_atoms=lambda pb: _run_atom_energy(pb, e_w_in))
                    )
                    return (
                        lax.stop_gradient(loc_val_b + atom_val),
                        (first_b, *lax.stop_gradient((v_bar_b, beta_bar_b, b_bar_b, c_bar_b))),
                    )
                phi_sub = lax.map(
                    lambda am: _to_phi(_eval_orb(am[0], am[1], v_scf, beta_init, phi_only=True)),
                    (coeff_w, e_w_in),
                )
                phi_b = jnp.transpose(phi_sub, (1, 2, 3, 0, 4, 5)).reshape(n_at_g, p_ch, 2, n_batch, n_s)
                atom_val, (phi_bar_b, b_bar_b, c_bar_b) = _run_atom_energy(phi_b, e_w_in)
                phi_bar_sub = jnp.transpose(
                    phi_bar_b.reshape(n_at_g, p_ch, 2, n_sub, few, n_s), (3, 0, 1, 2, 4, 5),
                )

                def _micro_step(m_carry, m_args):
                    v_acc, beta_acc, loc_acc = m_carry
                    c_m, e_m, w_m, pb_m = m_args
                    loc_v, (c_bar_m, v_bar_m, beta_bar_m), _ = _vjp_step(c_m, e_m, w_m, pb_m=pb_m)
                    return (
                        v_acc + lax.stop_gradient(v_bar_m),
                        beta_acc + lax.stop_gradient(beta_bar_m),
                        loc_acc + lax.stop_gradient(loc_v),
                    ), c_bar_m

                (v_bar_b, beta_bar_b, loc_val_b), c_bar_sub = lax.scan(
                    _micro_step,
                    (jnp.zeros_like(v_scf), jnp.zeros_like(beta_init), jnp.asarray(0.0, dtype=jnp.float64)),
                    (coeff_w, e_w_in, w_w, phi_bar_sub),
                    unroll=1,
                )
                return (
                    lax.stop_gradient(loc_val_b + atom_val),
                    (c_bar_sub.reshape(n_batch, ng_tot),
                     *lax.stop_gradient((v_bar_b, beta_bar_b, b_bar_b, c_bar_b))),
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
    remat_orbital: bool = False,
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
        bool(remat_orbital),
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
