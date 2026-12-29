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


@lru_cache(maxsize=4)
def _gather_sharded_axis0_program(mesh, ndim: int):
    """Gather a leading-axis ``P(('x', 'y'), ...)`` sharded array to replicated ``P()``."""
    from jax import lax, shard_map
    from jax.sharding import PartitionSpec as P
    spec = P(("x", "y"), *(None,) * (int(ndim) - 1))
    return jax.jit(shard_map(
        lambda a: lax.all_gather(a, ("x", "y"), axis=0, tiled=True),
        mesh=mesh, in_specs=(spec,), out_specs=P(), check_vma=False,
    ))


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
                ker_all = _gather_sharded_axis0_program(mesh_xy, 5)(kernel_rep)
                bas_all = _gather_sharded_axis0_program(mesh_xy, 3)(crystal.atoms.basis)
                try:
                    ker_full = jnp.transpose(here(ker_all)[:n_at], (1, 2, 0, 3, 4))
                    bas_full = here(bas_all)[:n_at]
                    kernel = _symmetrize_atom_pull_program()(
                        jnp.asarray(ker_full, dtype=jnp.float64),
                        jnp.asarray(bas_full, dtype=jnp.float64),
                        jnp.asarray(k_star.orbits.atom_map, dtype=jnp.int32),
                        jnp.asarray(k_star.sym_spheres.forward_perm, dtype=jnp.int32),
                    )
                finally:
                    safe_delete(ker_all, bas_all)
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
    fft_tape = 16 * (10 if real_gamma else 20) * btm.N_ORB * int(spins) * n_r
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


@lru_cache(maxsize=16)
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
):
    """Compiled ``shard_map`` backward pass through orbital closure (value + slopes + parameter gradients).

    Decouples the full-grid 15-FFT ``orbital_functions`` micro-batches (``few``) from the wide
    atom-sphere :func:`atom_closure_value` GEMMs (``n_batch <= max_batch``) so ``half`` is read
    once per wide batch rather than once per orbital.  With ``real_gamma=True`` (real-gauge
    Gamma scalar orbitals), uses 2-for-1 real-pair FFTs, ``p = 1`` real atom-sphere channels,
    and even-in-G gradient projection after ``jax.jvp``.

    Supports ``ShardedProjectors`` in both ``sharded_hoisted`` (differentiate w.r.t. gathered
    ``beta_g`` and reduce once via ``ordered_psum_scatter`` outside the orbital scan) and
    ``sharded_stream`` (differentiate directly w.r.t. sharded ``beta_own`` through
    ``_apply_vnl_streamed``, where JAX's transpose of ``all_gather`` already runs
    ``psum_scatter`` — zero double-reduction!).
    """
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum, ordered_psum_scatter
    from runtime.tiles import static_cap_bytes, tile_units

    from . import band_tail_orbitals as bto
    from .wave_rows import compiled

    grid = tuple(int(v) for v in plan.fft_grid)
    n_r = int(np.prod(grid))
    rows_spec = P(None, ("x", "y"), None)
    rep = P()
    at_shard_3d = P(("x", "y"), None, None)

    def local(rows, index, k_crys, energy, weight, ham_t, table, half, atoms_t, b, c, e_ref, partner):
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
            ic, pc, bc, cc, nc = proj_t
            ag = lambda x: lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
            hoisted_base = (ag(ic), None if real_gamma else ag(pc), ag(cc), ag(nc))
            beta_init = ag(bc)
        elif proj_mode in ("sharded_stream", "replicated"):
            beta_init = proj_t[2]
        else:
            beta_init = jnp.zeros((), dtype=jnp.float64)

        few = tile_units(
            16.0 * (10 if real_gamma else 20) * btm.N_ORB * spins * n_r,
            n, balanced=True, cap_bytes=static_cap_bytes(0.25),
        )
        if micro_batch is not None:
            few = max(1, min(few, int(micro_batch)))
        if has_atoms:
            at_index, at_pos, at_basis = atoms_t
            n_at_g, n_s, rank = (int(d) for d in at_basis.shape)
            n_x = int(b.shape[1])
            bytes_per_orb_at = 4.0 * 8.0 * (2.0 * p_ch) * n_at_g * (n_s + n_x * rank)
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

        def _finish_grad(g_c):
            # df = Re sum(first dcoeff) = 2 Re <dcoeff|open>; for real-gamma 2-for-1 packing,
            # projecting onto the even-in-G subspace cancels the paired cross-term identically
            # (R-linear in g_c, so applying after jax.jvp matches projecting inside every micro-step).
            op = 0.5 * jnp.conj(g_c)
            return 0.5 * (op + jnp.conj(jnp.take(op, part_g, axis=-1))) if real_gamma else op

        def one(total, args):
            coeff_w, e_w, w_w, k_i = args
            k = zero_k if real_gamma else k_crys[k_i]
            ix = index[k_i]

            def _eval_g(c_m, e_m, v_in, beta_in):
                c_r = c_m.reshape(few, spins, n_g_orb)
                if proj_mode == "sharded_hoisted":
                    ig, pg, cg, ng = hoisted_base
                    return bto.orbital_functions_sharded(
                        c_r, ix, k, e_m, g_cart, cart, v_in, None,
                        plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                        hoisted_proj=(ig, pg, beta_in, cg, ng),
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
                    def _loc_only(c_in, v_in, beta_in):
                        if not with_table:
                            return jnp.asarray(0.0, dtype=jnp.float64)
                        g_m = _eval_g(c_in, e_w_in[0], v_in, beta_in)
                        return jnp.sum(w_w[0] * btm.table_values(table[None], g_m)[0])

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
                    ig, pg, cg, ng = hoisted_base
                    return bto.orbital_phi_sharded(
                        c_r, ix, k, e_m, g_cart, cart, v_in, None,
                        plan=plan, real_gamma=real_gamma, a_chunk=a_chunk,
                        hoisted_proj=(ig, pg, beta_in, cg, ng),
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

            def gradient(e_w_in):
                if n_sub == 1:
                    phi_b = _to_phi(_eval_phi_raw(coeff_w[0], e_w_in[0], v_scf, beta_init))
                else:
                    phi_sub = lax.map(
                        lambda am: _to_phi(_eval_phi_raw(am[0], am[1], v_scf, beta_init)),
                        (coeff_w, e_w_in),
                    )
                    phi_b = jnp.transpose(phi_sub, (1, 2, 3, 0, 4, 5)).reshape(
                        n_at_g, p_ch, 2, n_batch, n_s)

                right_b = lax.map(lambda x: jnp.einsum("puns,xs,sr->punxr", *x), (phi_b, b, at_basis))
                e_b = e_w_in.reshape(n_batch)
                w_b = w_w.reshape(n_batch)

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
                    return (
                        lax.stop_gradient(loc_v),
                        c_bar_m,
                        lax.stop_gradient(v_bar_m),
                        lax.stop_gradient(beta_bar_m),
                    )

                if n_sub == 1:
                    loc_val_b, first_b, v_bar_b, beta_bar_b = _micro_vg(
                        coeff_w[0], e_w_in[0], w_w[0], phi_bar_b)
                else:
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

    atoms_spec = (rep, rep, rep) if has_atoms else rep
    ham_spec = bto._ham_specs_for_mode(proj_mode)
    beta_out_spec = at_shard_3d if proj_mode in ("sharded_hoisted", "sharded_stream") else rep
    return compiled(
        mesh, local,
        (rows_spec, rep, rep, rep, rep, ham_spec, rep, rep, atoms_spec, rep, rep, rep, rep),
        ((rows_spec, rows_spec), (rep, beta_out_spec, rep, rep, rep)),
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
):
    """Evaluate per-orbital closure value and gradients w.r.t. ``(rows, e, v_scf, beta, b, c)``.

    Takes only arrays and small tables (never whole ``Preparation``).  Returns
    ``((opened, slope), (v_bar, beta_bar, b_bar, c_bar, value))`` where ``beta_bar`` is sharded
    on ``P(('x', 'y'), None, None)`` when ``ham.projectors`` is :class:`ShardedProjectors`.
    With ``real_gamma=True``, ``partner`` (shape ``(1, n_G)`` or ``(n_G,)``) projects orbital
    gradients onto the real-space (even-in-G) subspace.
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

    grid = tuple(int(v) for v in ham.v_scf.shape)
    plan_use = SphereBoxPlan.full(grid) if plan is None else plan
    auto_mode, auto_chunk = bto._proj_mode_and_chunk(ham, mesh)
    mode_use = auto_mode if proj_mode is None else str(proj_mode)
    chunk_use = auto_chunk if a_chunk is None else int(a_chunk)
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
    k_arg = zero_s if (real_gamma and k_crys is None) else k_crys
    partner_arg = partner if real_gamma else zero_s
    prog = closure_orbital_pull_program(
        mesh, plan_use, mode_use, chunk_use, bool(with_table), bool(has_atoms),
        int(max_batch), micro_batch, bool(real_gamma),
    )
    return prog(
        rows, index, k_arg, energy, weight, ham_t, table_arg, half_arg, atoms_t, b_arg, c_arg, e_ref_arg,
        partner_arg,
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
