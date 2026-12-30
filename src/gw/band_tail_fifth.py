"""The fifth closure moment ``M_4 = <c|(H - eps)^2|c>``, ``c = [H, F] psi``.

:mod:`gw.band_tail_moments` and :mod:`gw.band_tail_fields` form ``M_0 .. M_3``, which give a lower
bound of what the omitted internal electrons contribute to a state.  With ``M_4`` there is an upper one
too (:func:`gw.band_tail_algebra.upper_moments`), and the mean of the two is a central estimate.

``(H - eps) c`` has the same orbital functions as the right side of ``M_3``: with the 14 independent
weights ``w_k`` of the second power (:data:`gw.band_tail_fields._INDEP_SECOND`) and the matching
combinations ``h_k`` of :data:`gw.band_tail_moments.ORBITAL_FUNCTIONS`

    M_4 = sum_kl int conj(w_k F_mu) Theta_kl(r) (w_l F_nu),   Theta_kl = (1/N_k) sum_ik f Re conj(h_k) h_l,

105 tables, and a fourth kernel ``K_4 = sum_(m=1..4) D_m N_m``, ``N_m = H_0^m - h_0^m``, beside the three of
every atom.  The loops over the fields are those of :mod:`gw.band_tail_fields`: the 14 derivatives of a field
serve all moments.  This module makes the tables, the projector powers of ``N_4`` and the values of single
states.  No use of crystal symmetry in the sums over k.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.host_spill import safe_delete

from . import band_tail_fields as btf, band_tail_orbitals as bto

N_FUNC, N_TABLE = btf.N_SECOND, btf.FOURTH_TABLES
_ROW, _COL = btf._ROW4, btf._COL4
#: Column of :data:`btm.ORBITAL_FUNCTIONS` behind each of the 14 weights; three of them take half of
#: the function that belongs to ``2 Q^2`` (the dependent weight).
_FUNC = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
_WITH_KINETIC = btf._KINETIC4
#: Real tables per transform on the way to plane waves.
_FEW = 16


def second_functions(g):
    """The 14 functions ``h_k`` from the orbital functions ``(16, nb, ns, n_r)``."""
    rows = [g[i] - 0.5 * g[15] if k in _WITH_KINETIC else g[i] for k, i in enumerate(_FUNC)]
    return jnp.stack(rows)


# ---------------------------------------------------------------------------
# Tables of the orbitals
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _table_program(mesh, plan, n_sets: int, n_bchunks: int, bw: int, nb_loc: int,
                   proj_mode: str, a_chunk: int, pair_real: bool):
    from common.wfn_layout import band_sphere_spec

    def local(acc, psi, index, k_crys, eps, weight, ham_t):
        hoisted, psi_t, eps_t, w_t, k_of = bto._hoist_proj_and_tile_bands(
            ham_t, psi, eps, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode,
            pair_real=pair_real, w_chunk=weight)

        def step(carry, args):
            c, e, w, k = args
            h = second_functions(bto._eval_orbital_functions_in_smap(
                c, index[k], k_crys[k], e, ham_t, plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted))
            wh = w[:, None, :, None, None] * h[None]                 # (set, 14, nb, ns, n_r)

            def one(_, pair):
                a, b = pair
                x, y = wh[:, a], h[b][None]
                z = (x.real * y.real + x.imag * y.imag) if jnp.iscomplexobj(x) else x * y
                return None, jnp.sum(z, axis=(1, 2))
            _, rows = lax.scan(one, None, (jnp.asarray(_ROW), jnp.asarray(_COL)))
            return carry + jnp.swapaxes(rows, 0, 1), None

        out, _ = lax.scan(step, acc[0], (psi_t, eps_t, w_t, k_of))
        return out[None]

    acc_spec = P(("x", "y"), None, None, None)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(acc_spec, band_sphere_spec(), P(), P(), P(None, ("x", "y")), P(None, None, ("x", "y")),
                  bto._ham_specs_for_mode(proj_mode)),
        out_specs=acc_spec, check_vma=False), donate_argnums=(0,))


@lru_cache(maxsize=4)
def _to_waves_program(mesh, g_grid, n_sets: int):
    """The tables ``(1, set, 105, n_r)`` of all ranks, added up, as plane waves split over the ranks."""
    plan_2z, n_r, n = g_grid.sphere_plan_2z, g_grid.n_r, n_sets * N_TABLE

    def local(acc, g_tables):
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        rows = jnp.pad(acc.reshape(n, n_r), ((0, -n % _FEW), (0, 0))).reshape(-1, _FEW, n_r)
        out = lax.map(lambda x: btf._rbox_real_to_g_psum_scatter(
            x, cell_all, g_tables.partner_loc, plan_2z, g_grid.grid), rows)                    # (step, n_2z_loc, few)
        out = jnp.moveaxis(out, 0, 1).reshape(g_grid.n_2z_loc, -1)[:, :n]
        return jnp.where(g_tables.valid[:, None], out, 0.0).reshape(g_grid.n_2z_loc, n_sets, N_TABLE)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(("x", "y"), None, None, None), btf._G_TABLES_SPEC),
        out_specs=P(("x", "y"), None, None), check_vma=False))


def orbital_tables(blocks, sets, ham, g_grid, g_tables, *, n_k: int, k_chunk: int | None = None):
    """``Theta`` ``(n_2z_pad, set, 105)`` of orbital sets ``(set, n_k, n)``, for :func:`btf.build_orbital_sets_g`."""
    from common.collectives import device_put_process_local
    mesh, n_r = blocks.mesh, int(np.prod(blocks.grid))
    sets = np.asarray(sets, dtype=np.float64) / float(n_k)
    n_sets, nk_rows = int(sets.shape[0]), int(sets.shape[1])
    nb_pad, nb_loc, bw, n_bchunks, proj_mode, a_chunk, ham_t, idx, k_crys, eps, cover = (
        blocks._prepare_scan_inputs(ham, blocks.n_bands))
    w = np.zeros((n_sets, nk_rows, nb_pad))
    w[:, :, : blocks.n_bands] = sets
    w = device_put_process_local(w, NamedSharding(mesh, P(None, None, ("x", "y"))))
    spec = NamedSharding(mesh, P(("x", "y"), None, None, None))
    acc = jax.jit(lambda: jnp.zeros((int(mesh.size), n_sets, N_TABLE, n_r)), out_shardings=spec)()
    program = None
    try:
        for k0, k1, psi in blocks.iter_psi_g_chunks(blocks.n_bands, k_chunk=k_chunk, keep_resident=False):
            if program is None:
                pair_real = blocks._can_pair_real_gamma(ham, psi_g_sample=psi if nk_rows == 1 else None)
                program = _table_program(mesh, blocks.plan, n_sets, n_bchunks, bw, nb_loc,
                                         proj_mode, a_chunk, pair_real)
            acc = program(acc, psi, idx[k0:k1], k_crys[k0:k1], eps[k0:k1], w[:, k0:k1], ham_t)
        return _to_waves_program(mesh, g_grid, n_sets)(acc, g_tables)
    finally:
        safe_delete(eps, w, cover, acc)


# ---------------------------------------------------------------------------
# The nonlocal potential
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _power_program(grid: tuple):
    """``h_0^m beta``, m = 0..3, on the sphere of one atom, and the couplings of ``N_1 .. N_4``."""
    full = SphereBoxPlan.full(grid)

    def run(z, cells, t, v_loc, index, count, e):
        def up(c):
            return full.compact_to_rbox(full.scatter_to_compact(c, cells, compact_index=True), norm="forward")

        def on_sphere(f):
            return jnp.where(jnp.arange(index.shape[0]) < count, f.reshape(f.shape[0], -1)[:, index], 0.0)

        def down(f):
            return full.gather_from_compact(full.rbox_to_compact(f, norm="forward"), cells, compact_index=True)
        t_sphere = full.gather_from_compact(t[None] + 0j, cells, compact_index=True).real
        rows, gram, c = [], [], z
        f = up(z)
        for m in range(4):
            rows.append(on_sphere(f))
            if m < 3:
                gram.append(jnp.conj(z) @ c.T)
                box = full.rbox_to_compact(f, norm="forward")
                f = full.compact_to_rbox(t * box, norm="forward") + v_loc * f
                c = down(f)
        del t_sphere
        nb, ns = int(z.shape[0]), int(e.shape[0])
        flat = jnp.transpose(e, (2, 0, 3, 1)).reshape(nb * ns, nb * ns)
        g = [jnp.einsum("ij,st->isjt", x, jnp.eye(ns, dtype=x.dtype)).reshape(nb * ns, nb * ns) for x in gram]
        t1 = flat @ g[0] @ flat
        t2 = flat @ g[1] @ flat + flat @ g[0] @ t1
        t3 = flat @ g[2] @ flat + flat @ g[1] @ t1 + flat @ g[0] @ t2
        word, zero = [flat, t1, t2, t3], jnp.zeros_like(flat)
        out = []
        for m in range(1, 5):
            block = [[word[m - 1 - i - j] if i + j <= m - 1 else zero for j in range(4)] for i in range(4)]
            out.append(jnp.block(block).reshape(4 * nb, ns, 4 * nb, ns))
        return (jnp.concatenate(rows).real, jnp.max(jnp.abs(jnp.concatenate(rows).imag)),
                jnp.transpose(jnp.stack(out), (0, 2, 4, 1, 3)))            # (m, s, t, x, y)
    return jax.jit(run)


def nonlocal_powers(z_batch, cells, couplings, v_loc, *, t, indices, counts):
    """``(b (n_own, 4 n_beta, n_s), C (n_own, 4, ns, ns, 4 n_beta, 4 n_beta))``: ``N_m = b^T C_m b``."""
    grid = tuple(int(n) for n in v_loc.shape)
    run = _power_program(grid)
    cells = jnp.asarray(cells, jnp.int32)
    b, c = [], []
    for a in range(int(z_batch.shape[0])):
        rows, _, coupling = run(z_batch[a], cells, t, v_loc, jnp.asarray(indices[a], jnp.int32),
                                jnp.int32(counts[a]), jnp.asarray(couplings[a], jnp.complex128))
        b.append(rows)
        c.append(coupling)
    return jnp.stack(b), jnp.stack(c)


# ---------------------------------------------------------------------------
# Single states
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _values_program(mesh, plan, n_bchunks: int, bw: int, nb_loc: int, n_req: int, proj_mode: str,
                    a_chunk: int, pair_real: bool):
    from common.wfn_layout import band_sphere_spec

    def local(value, slope, psi, index, k_crys, eps, ham_t):
        hoisted, psi_t, eps_t, k_of = bto._hoist_proj_and_tile_bands(
            ham_t, psi, eps, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode, pair_real=pair_real)

        def inner(a, b, table):
            z = (a.real * b.real + a.imag * b.imag) if jnp.iscomplexobj(a) else a * b
            return jnp.sum(z * table[None, None], axis=(1, 2))

        def step(_, args):
            c, e, k = args
            g = bto._eval_orbital_functions_in_smap(
                c, index[k], k_crys[k], e, ham_t, plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted)
            h = second_functions(g)

            def pair(total, x):
                i, a, b = x
                return total + inner(h[a], h[b], value[i]), None

            def first(total, x):
                a, b = x
                return total + inner(g[a], h[b], slope[a, b]), None
            zero = jnp.zeros(int(h.shape[1]))
            v0, _ = lax.scan(pair, zero, (jnp.arange(N_TABLE), jnp.asarray(_ROW), jnp.asarray(_COL)))
            ia, ib = np.divmod(np.arange(5 * N_FUNC), N_FUNC)
            v1, _ = lax.scan(first, zero, (jnp.asarray(ia), jnp.asarray(ib)))
            return None, jnp.stack([v0, v1])
        _, out = lax.scan(step, None, (psi_t, eps_t, k_of))
        return bto._gather_band_values(out, int(psi.shape[0]), n_bchunks, bw, nb_loc, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(), P(), band_sphere_spec(), P(), P(), P(None, ("x", "y")),
                                    bto._ham_specs_for_mode(proj_mode)), out_specs=P(), check_vma=False))


@lru_cache(maxsize=4)
def _expand_program(mesh, g_grid):
    """Tables as :func:`btf.finish_and_fold_pull_g_program` returns them, whole on every device: ``(105 + 70, n_r)``."""
    n = N_TABLE + btf.N_LEFT * N_FUNC

    def local(rows, g_tables):
        rows = jnp.pad(rows, ((0, 0), (0, n % 2)))
        return btf._expand_flat_g_chunks_to_rbox(rows, g_tables, g_grid.sphere_plan_2z, g_grid.n_r, _FEW)[:n]
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(btf._G_SHARD, btf._G_TABLES_SPEC), out_specs=P(),
                             check_vma=False))


def state_values(crystal, tables, g_grid, g_tables, n_external: int, mesh) -> np.ndarray:
    """``(value, slope in X)`` of the local part of ``sum_q Tr[S_4 M_4^n]`` for the lowest bands: ``(2, n_k, n)``.

    The slope of ``M_4`` is ``4 M_3``.  The atoms' part comes with the other kernels (:func:`btm.atom_state_values`).
    """
    blocks, n_req = crystal.blocks, min(int(n_external), crystal.blocks.n_bands)
    whole = _expand_program(mesh, g_grid)(tables, g_tables)
    value, slope = whole[:N_TABLE], whole[N_TABLE:].reshape(btf.N_LEFT, N_FUNC, -1)
    try:
        return blocks._run_values_scan(
            n_req, crystal.hamiltonian, None,
            lambda n_bc, bw, nb_l, pm, ac, pr: _values_program(
                mesh, blocks.plan, n_bc, bw, nb_l, n_req, pm, ac, pr), (value, slope))
    finally:
        safe_delete(whole, value, slope)


def stored_moment(wfns, meta, config, levels, qids, mesh, *, store) -> object:
    """``(1/N_k) sum_i f_i (E_a - E_i)^4`` over the stored bands, row ``set n_q + iq``: occupied states, average state."""
    from ._bank_moments import stored_band_products
    from ._bank_quadrature import response_weights
    from .response_bank import _bank_execution
    receipt = dict(seconds={}, memory=[], compiled=[])
    energy, f, u, reference, _ = response_weights(wfns, meta)
    dft = levels.band_energy
    e = np.concatenate([dft, energy[:, dft.shape[1]:]], axis=1) - reference
    window = np.zeros_like(f)
    window[:, : levels.window.shape[1]] = levels.window
    sets = ((f, np.where(f + u > 0.0, 1.0, 0.0)),
            (window, np.broadcast_to((np.arange(e.shape[1]) < levels.n_internal) * 1.0, e.shape)))
    execute, n_q = _bank_execution(meta, mesh, receipt, config), len(qids)
    for i, (first, final) in enumerate(sets):
        for iq in range(n_q):
            total = None
            for terms in ((0, 1, 2, 3), (4,)):
                left, right = np.zeros((4, *e.shape)), np.zeros((4, *e.shape))
                for j, m in enumerate(terms):
                    left[j], right[j] = comb(4, m) * (-e) ** (4 - m) * first, final * e**m
                x = stored_band_products(wfns, meta, left, right, waves=False, mesh_xy=mesh,
                                         q_ids=(int(qids[iq]),), execute=execute)
                part = jnp.sum(x, axis=0)
                safe_delete(x)
                total = part if total is None else total + part
            store.put_device(i * n_q + iq, total, delete=True)
    if not store.is_resident:
        store.flush(agree=True)
    return store
