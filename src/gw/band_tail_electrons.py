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
from .band_tail_crystal import TRIAL_WINDOW_EV, everywhere, here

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
    """Reduce per-rank pull accumulators and fold the constant-field correction.

    Dispatches cleanly between:
    * Arch P-G :class:`btf.PulledG`: runs 100% rank-local G-space
      :func:`btf.finish_and_fold_pull_g_program` (0 3D FFTs on ``table``!), returning sharded
      ``(table_eval_G, kernel_own_sharded)``.
    * Legacy :class:`btf.Pulled`: runs fused :func:`btf.finish_and_fold_pull_program` (or fallback).
    """
    from common.collectives import device_put_process_local_cached
    from jax.sharding import NamedSharding, PartitionSpec as P
    has_atoms = crystal.atoms is not None
    if isinstance(acc, btf.PulledG):
        return btf.finish_and_fold_pull_g_program(mesh_xy, acc.g_grid, has_atoms)(
            acc, crystal.atoms, crystal.long_waves)
    ham = crystal.hamiltonian
    fused = getattr(btf, "finish_and_fold_pull_program", None)
    if fused is not None:
        rep = NamedSharding(mesh_xy, P())
        g_cart_rep = everywhere(ham.g_cart, mesh_xy)
        atoms_rep = (
            None if not has_atoms else jax.tree.map(
                lambda a: (
                    a if (isinstance(a, jax.Array)
                          and getattr(getattr(a, "sharding", None), "mesh", None) == mesh_xy
                          and getattr(getattr(a, "sharding", None), "spec", None) == P())
                    else everywhere(a, mesh_xy)
                ),
                crystal.atoms,
            )
        )
        lw_rep = device_put_process_local_cached(np.float64(crystal.long_waves), rep)
        try:
            return fused(mesh_xy, crystal.grid, has_atoms)(acc, atoms_rep, g_cart_rep, lw_rep)
        finally:
            if len(mesh_xy.local_devices) > 1:
                if g_cart_rep is not ham.g_cart:
                    safe_delete(g_cart_rep)
                if atoms_rep is not None:
                    for orig, placed in zip(
                        jax.tree.leaves(crystal.atoms), jax.tree.leaves(atoms_rep)
                    ):
                        if placed is not orig:
                            safe_delete(placed)
    atoms = None if not has_atoms else btf.Atoms(*map(here, crystal.atoms))
    table, constant, kernel = jax.tree.map(here, btf.finish_pull_program(mesh_xy)(acc))
    table, kernel = btf.fold_constant(
        table, constant, kernel, atoms, ham.g_cart,
        grid=crystal.grid, long_waves=crystal.long_waves,
    )
    safe_delete(constant)
    return table, kernel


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
    is_g_pull = isinstance(acc, btf.PulledG)
    g_grid = getattr(crystal, "g_grid", None) if is_g_pull else None
    g_tables = getattr(crystal, "g_tables", None) if is_g_pull else None
    if is_g_pull:
        if g_grid is None:
            g_grid = acc.g_grid
        if g_tables is None:
            g_tables = acc.g_tables
    n_ext = int(tail.n_external)
    val_params = inspect.signature(blocks.values).parameters
    val_kw = {"n_bands": n_ext} if "n_bands" in val_params else {}

    table_rep, kernel_rep = _finish_and_fold_pull(acc, crystal, mesh_xy)
    table_eval = None
    kernel = None
    try:
        try:
            if is_g_pull:
                n_r = int(np.prod(crystal.grid))
                need_sym = bool(k_star is not None and k_star.needs_spatial_sym)
                table_bytes = 2 * btm.N_LEFT * btm.N_ORB * 8 * n_r
                if not need_sym and table_bytes > int(_TABLE_RBOX_STREAM_BYTES) and hasattr(blocks, "values_from_g"):
                    x = blocks.values_from_g(
                        table_rep, g_grid, g_tables, ham, n_bands=n_ext, ch_chunk=8)
                else:
                    table_r_rep = btf.expand_table_g_to_rbox_program(mesh_xy, g_grid)(table_rep, g_tables)
                    safe_delete(table_rep)
                    table_rep = table_r_rep
                    table_raw = here(table_rep)
                    if need_sym:
                        from symmetry_maps import symmetrize_band_tail_pull
                        table_eval = symmetrize_band_tail_pull(table_raw, k_star.sym, crystal.grid)
                        if table_eval is not table_raw:
                            safe_delete(table_rep)
                            table_rep = None
                    else:
                        table_eval = table_raw
                    x = blocks.values(table_eval, ham, **val_kw)
            else:
                table_raw = here(table_rep)
                if k_star is not None and k_star.needs_spatial_sym:
                    from symmetry_maps import symmetrize_band_tail_pull
                    table_eval = symmetrize_band_tail_pull(table_raw, k_star.sym, crystal.grid)
                    if table_eval is not table_raw:
                        safe_delete(table_rep)
                        table_rep = None
                else:
                    table_eval = table_raw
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
            if is_g_pull and isinstance(crystal.atoms, btf.ShardedAtoms):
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
            else:
                kernel_raw = here(kernel_rep)
                if (k_star is not None and k_star.needs_spatial_sym
                        and k_star.orbits is not None and k_star.sym_spheres is not None):
                    kernel = _symmetrize_atom_pull_program()(
                        jnp.asarray(kernel_raw, dtype=jnp.float64),
                        jnp.asarray(here(crystal.atoms.basis), dtype=jnp.float64),
                        jnp.asarray(k_star.orbits.atom_map, dtype=jnp.int32),
                        jnp.asarray(k_star.sym_spheres.forward_perm, dtype=jnp.int32),
                    )
                    if kernel is not kernel_raw:
                        safe_delete(kernel_rep)
                        kernel_rep = None
                else:
                    kernel = kernel_raw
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
