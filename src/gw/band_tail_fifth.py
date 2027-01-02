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
states using two-regime channel-tiled local 3D pruned FFTs (zero distributed G-vec FFTs, bounded HBM).
No use of crystal symmetry in the sums over k.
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
#: Real tables per transform chunk on the way to/from plane waves in Regime A.
_FEW = 8
#: Real-space tile width for BLAS-3 symmetric Gram / state contractions (L2-resident, zero 105-step HBM thrash).
_R_GRAM_BLK = 2048
#: Real-space ``(175, n_r)`` floor for :func:`state_values` streaming (scaled up to 8% HBM, ceil 4 GiB).
_DEFAULT_TABLE_RBOX_STREAM_BYTES = 256 << 20
_TABLE_RBOX_STREAM_BYTES = _DEFAULT_TABLE_RBOX_STREAM_BYTES


def second_functions(g):
    """The 14 functions ``h_k`` from the orbital functions ``(16, nb, ns, n_r)``."""
    rows = [g[i] - 0.5 * g[15] if k in _WITH_KINETIC else g[i] for k, i in enumerate(_FUNC)]
    return jnp.stack(rows)


def _to_real_mat(arr_t, is_c: bool):
    """``(K, bw, ns, blk) -> (blk, K, bw, n_comp)`` float64 where ``n_comp = (2 if is_c else 1) * ns``."""
    if is_c:
        arr_t = jnp.concatenate([arr_t.real, arr_t.imag], axis=2)
    return jnp.transpose(arr_t, (3, 0, 1, 2))


def _r_tile_schedule(n_r: int, r_blk: int = _R_GRAM_BLK):
    blk = min(int(n_r), int(r_blk))
    starts = np.arange(0, int(n_r), blk, dtype=np.int32)
    r0s = np.minimum(starts, int(n_r) - blk)
    return blk, np.ascontiguousarray(r0s), np.ascontiguousarray(starts)


def _pair_real_dot(ha, hb, *, is_c: bool, ns: int):
    """``sum_s Re(conj(ha) * hb)`` with explicit spin sum: ``(bw, ns, n_r) -> (bw, n_r)`` float64."""
    if is_c:
        return sum(ha[:, sp].real * hb[:, sp].real + ha[:, sp].imag * hb[:, sp].imag for sp in range(ns))
    return sum(ha[:, sp] * hb[:, sp] for sp in range(ns))


def _fifth_channel_chunks(ch_blk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Padded ``(n_ch_blk, ch_blk)`` ``(rows, cols, mask)`` tables for channel-tiled ``M_4`` sweeps."""
    blk = max(2, (int(ch_blk) // 2) * 2)
    n_ch_blk = -(-N_TABLE // blk)
    pad = n_ch_blk * blk - N_TABLE
    rows = np.pad(np.asarray(_ROW, dtype=np.int32), (0, pad), constant_values=0).reshape(n_ch_blk, blk)
    cols = np.pad(np.asarray(_COL, dtype=np.int32), (0, pad), constant_values=0).reshape(n_ch_blk, blk)
    mask = (np.arange(n_ch_blk * blk, dtype=np.int32) < N_TABLE).astype(np.float64).reshape(n_ch_blk, blk)
    return np.ascontiguousarray(rows), np.ascontiguousarray(cols), np.ascontiguousarray(mask), n_ch_blk


# ---------------------------------------------------------------------------
# Tables of the orbitals (Two-Regime Channel-Tiled Local-FFT Flush)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _empty_fifth_rbox_carry_program(mesh, n_sets: int, n_r: int):
    """Cached Regime A R-space carry initializer ``(1, n_sets, 105, n_r)`` on ``P(('x','y'), ...)``."""
    def local():
        return jnp.zeros((1, int(n_sets), N_TABLE, int(n_r)), dtype=jnp.float64)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(), out_specs=P(("x", "y"), None, None, None), check_vma=False))


@lru_cache(maxsize=8)
def _empty_fifth_g_carry_program(mesh, n_ch_blk: int, n_2z_loc: int, n_sets: int, ch_blk: int):
    """Cached Regime B sharded ``acc_g (n_ch_blk, n_2z_loc, n_sets, ch_blk)`` carry initializer."""
    def local():
        return jnp.zeros((int(n_ch_blk), int(n_2z_loc), int(n_sets), int(ch_blk)), dtype=jnp.float64)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(), out_specs=P(None, ("x", "y"), None, None), check_vma=False))


@lru_cache(maxsize=8)
def _table_program(mesh, plan, n_sets: int, n_bchunks: int, bw: int, nb_loc: int,
                   proj_mode: str, a_chunk: int, pair_real: bool):
    """Regime A carry scan accumulating ``(1, n_sets, 105, n_r)`` via tiled BLAS-3 symmetric Gram."""
    from common.wfn_layout import band_sphere_spec

    row_idx_np = np.ascontiguousarray(_ROW, dtype=np.int32)
    col_idx_np = np.ascontiguousarray(_COL, dtype=np.int32)

    def local(acc, psi, index, k_crys, eps, weight, ham_t):
        n_r = int(acc.shape[-1])
        r_blk, r0_np, st_np = _r_tile_schedule(n_r)
        hoisted, psi_t, eps_t, w_t, k_of = bto._hoist_proj_and_tile_bands(
            ham_t, psi, eps, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode,
            pair_real=pair_real, w_chunk=weight)
        row_idx, col_idx = jnp.asarray(row_idx_np), jnp.asarray(col_idx_np)
        r_sched = lax.optimization_barrier((jnp.asarray(r0_np), jnp.asarray(st_np)))

        def step(carry, args):
            c, e, w, k = args
            h = second_functions(bto._eval_orbital_functions_in_smap(
                c, index[k], k_crys[k], e, ham_t, plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted))
            is_c = jnp.iscomplexobj(h)

            def _r_step(acc_r, pair):
                r0, want = pair
                u = _to_real_mat(lax.dynamic_slice_in_dim(h, r0, r_blk, axis=3), is_c)
                n_c = int(u.shape[3])
                u_flat = u.reshape(r_blk, N_FUNC, bw * n_c)
                uw = (w[None, :, None, :, None] * u[:, None]).reshape(r_blk, n_sets * N_FUNC, bw * n_c)
                gram = jnp.matmul(uw, jnp.swapaxes(u_flat, 1, 2)).reshape(r_blk, n_sets, N_FUNC, N_FUNC)
                tile = jnp.transpose(gram[:, :, row_idx, col_idx], (1, 2, 0))
                if n_r % r_blk:
                    tile = jnp.where(r0 + jnp.arange(r_blk, dtype=jnp.int32) >= want, tile, 0.0)
                old = lax.dynamic_slice_in_dim(acc_r, r0, r_blk, axis=2)
                return lax.dynamic_update_slice_in_dim(acc_r, old + tile, r0, axis=2), None

            return lax.scan(_r_step, carry, r_sched)[0], None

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
    """Regime A finalizer: stream ``ch_blk = 8`` channels of ``(1, set, 105, n_r)`` into sharded plane waves."""
    plan_2z, n_r, n = g_grid.sphere_plan_2z, g_grid.n_r, n_sets * N_TABLE
    ch_blk = _FEW
    n_chunks = -(-n // ch_blk)

    def local(acc, g_tables):
        flat_r = acc.reshape(n, n_r)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        starts = lax.optimization_barrier(jnp.arange(n_chunks, dtype=jnp.int32) * ch_blk)

        def _chunk(_, s0):
            idx = s0 + jnp.arange(ch_blk, dtype=jnp.int32)
            blk = jnp.take(flat_r, idx, axis=0, mode="fill", fill_value=0.0)
            return None, btf._rbox_real_to_g_psum_scatter(
                blk, cell_all, g_tables.partner_loc, plan_2z, g_grid.grid)

        _, out_chunks = lax.scan(_chunk, None, starts)              # (n_chunks, n_2z_loc, ch_blk)
        out = jnp.transpose(out_chunks, (1, 0, 2)).reshape(g_grid.n_2z_loc, -1)[:, :n]
        return jnp.where(g_tables.valid[:, None], out, 0.0).reshape(g_grid.n_2z_loc, n_sets, N_TABLE)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(("x", "y"), None, None, None), btf._G_TABLES_SPEC),
        out_specs=P(("x", "y"), None, None), check_vma=False), donate_argnums=(0,))


@lru_cache(maxsize=16)
def _table_g_program(
    mesh, plan, g_grid, n_sets: int, n_bchunks: int, bw: int, nb_loc: int,
    proj_mode: str, a_chunk: int, pair_real: bool, ch_blk: int,
):
    """Regime B zero-distributed-FFT channel-tiled local-FFT carry scan.

    Carries ONLY sharded ``acc_g (n_ch_blk, n_2z_loc, n_sets, ch_blk)`` on ``P(None, ('x','y'), None, None)``.
    Each inner channel tile holds ``n_sets * (ch_blk // 2)`` complex FFT boxes (``<= acc_cap``), contracts
    ``w_step`` directly without materializing ``wh``, runs local 3D pruned FFT + ``ordered_psum_scatter``,
    and accumulates into ``acc_g[c]``.
    """
    from common.wfn_layout import band_sphere_spec
    from lxkit import ordered_psum_scatter

    plan_2z = g_grid.sphere_plan_2z
    grid_t = g_grid.grid
    n_2z_loc = int(g_grid.n_2z_loc)
    blk = max(2, (int(ch_blk) // 2) * 2)
    half_blk = blk // 2
    row_chunks_np, col_chunks_np, mask_chunks_np, _ = _fifth_channel_chunks(blk)

    def local(acc_g, g_tables, psi, index, k_crys, eps, weight, ham_t):
        n_r = int(g_grid.n_r)
        r_blk, r0_np, _ = _r_tile_schedule(n_r)
        hoisted, psi_t, eps_t, w_t, k_of = bto._hoist_proj_and_tile_bands(
            ham_t, psi, eps, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode,
            pair_real=pair_real, w_chunk=weight)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        ch_sched = lax.optimization_barrier((
            jnp.asarray(row_chunks_np), jnp.asarray(col_chunks_np), jnp.asarray(mask_chunks_np)))
        r_sched = lax.optimization_barrier(jnp.asarray(r0_np))

        def step(carry_g, args):
            c, e, w, k = args
            h = second_functions(bto._eval_orbital_functions_in_smap(
                c, index[k], k_crys[k], e, ham_t, plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted))
            is_c = jnp.iscomplexobj(h)

            def ch_step(_, ch_args):
                acc_c, r_b, c_b, m_b = ch_args

                def _r_ch(buf, r0):
                    u = _to_real_mat(lax.dynamic_slice_in_dim(h, r0, r_blk, axis=3), is_c)
                    tile = jnp.einsum("sb,rkb->skr", w, jnp.sum(u[:, r_b] * u[:, c_b], axis=3)) * m_b[None, :, None]
                    return lax.dynamic_update_slice_in_dim(buf, tile, r0, axis=2), None

                delta_blk, _ = lax.scan(_r_ch, jnp.zeros((n_sets, blk, n_r), dtype=jnp.float64), r_sched)
                cplx = lax.complex(delta_blk[:, 0::2], delta_blk[:, 1::2]).reshape(
                    n_sets * half_blk, *grid_t)
                g_box = plan_2z.rbox_to_compact(cplx, norm="forward")
                g_all = jnp.swapaxes(
                    plan_2z.gather_from_compact(g_box, cell_all, compact_index=True), 0, 1)
                g_loc = ordered_psum_scatter(g_all, ("x", "y"), scatter_dimension=0, tiled=True)
                rr = btf._paired_complex_to_real_rows(
                    g_loc, g_tables.partner_loc, n_sets * blk).reshape(n_2z_loc, n_sets, blk)
                return None, acc_c + rr

            _, carry_new = lax.scan(ch_step, None, (carry_g, *ch_sched))
            return carry_new, None

        out_g, _ = lax.scan(step, acc_g, (psi_t, eps_t, w_t, k_of))
        return out_g

    acc_g_spec = P(None, ("x", "y"), None, None)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(acc_g_spec, btf._G_TABLES_SPEC, band_sphere_spec(), P(), P(),
                  P(None, ("x", "y")), P(None, None, ("x", "y")), bto._ham_specs_for_mode(proj_mode)),
        out_specs=acc_g_spec, check_vma=False), donate_argnums=(0,))


@lru_cache(maxsize=8)
def _finalize_fifth_g_program(mesh, n_table: int = N_TABLE):
    """Unpack Regime B sharded ``acc_g`` -> ``(n_2z_loc, n_sets, 105)`` on ``btf._G_SHARD`` (0 FFTs, 0 comms)."""
    def local(acc_g, valid_loc):
        n_loc, n_sets = int(acc_g.shape[1]), int(acc_g.shape[2])
        out = jnp.transpose(acc_g, (1, 2, 0, 3)).reshape(n_loc, n_sets, -1)[:, :, :int(n_table)]
        return jnp.where(valid_loc[:, None, None], out, 0.0)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(None, ("x", "y"), None, None), P(("x", "y"),)),
        out_specs=P(("x", "y"), None, None), check_vma=False))


def orbital_tables(blocks, sets, ham, g_grid, g_tables, *, n_k: int, k_chunk: int | None = None,
                   acc_cap_bytes: int | None = None):
    """``Theta`` ``(n_2z_pad, set, 105)`` of orbital sets ``(set, n_k, n)``, for :func:`btf.build_orbital_sets_g`.

    Two-regime channel-tiled local-FFT flush gated on ``acc_cap = bto._accumulator_cap_bytes()``:
    - **Regime A (``8 * n_sets * 105 * n_r <= acc_cap``):** carries R-space ``(1, n_sets, 105, n_r)`` and flushes
      in 8-channel local-FFT chunks.
    - **Regime B (``> acc_cap``):** carries ONLY sharded ``acc_g (n_ch_blk, n_2z_loc, n_sets, ch_blk)`` and
      flushes even channel tiles ``ch_blk`` (2–4 FFT boxes/rank) through local 3D pruned FFTs +
      ``ordered_psum_scatter``.
    """
    from common.collectives import device_put_process_local

    mesh, n_r = blocks.mesh, int(np.prod(blocks.grid))
    sets = np.asarray(sets, dtype=np.float64) / float(n_k)
    n_sets, nk_rows = int(sets.shape[0]), int(sets.shape[1])
    acc_cap = bto._accumulator_cap_bytes() if acc_cap_bytes is None else max(1, int(acc_cap_bytes))
    stream_g = bool(8 * n_sets * N_TABLE * n_r > acc_cap)
    ch_blk = 2 * max(1, min(8, int(acc_cap) // max(16 * n_sets * n_r, 1))) if stream_g else 0

    nb_pad, nb_loc, bw, n_bchunks, proj_mode, a_chunk, ham_t, idx, k_crys, eps, cover = (
        blocks._prepare_scan_inputs(ham, blocks.n_bands))
    w = np.zeros((n_sets, nk_rows, nb_pad), dtype=np.float64)
    w[:, :, : blocks.n_bands] = sets
    w = device_put_process_local(w, NamedSharding(mesh, P(None, None, ("x", "y"))))
    if stream_g:
        n_ch_blk = -(-N_TABLE // ch_blk)
        acc = _empty_fifth_g_carry_program(mesh, n_ch_blk, int(g_grid.n_2z_loc), n_sets, ch_blk)()
    else:
        acc = _empty_fifth_rbox_carry_program(mesh, n_sets, n_r)()
    program = None
    tables_arg = (g_tables,) if stream_g else ()
    try:
        for k0, k1, psi in blocks.iter_psi_g_chunks(blocks.n_bands, k_chunk=k_chunk, keep_resident=False):
            if program is None:
                pair_real = blocks._can_pair_real_gamma(ham, psi_g_sample=psi if nk_rows == 1 else None)
                program = (
                    _table_g_program(mesh, blocks.plan, g_grid, n_sets, n_bchunks, bw, nb_loc,
                                     proj_mode, a_chunk, pair_real, ch_blk)
                    if stream_g else
                    _table_program(mesh, blocks.plan, n_sets, n_bchunks, bw, nb_loc,
                                   proj_mode, a_chunk, pair_real)
                )
            acc = program(acc, *tables_arg, psi, idx[k0:k1], k_crys[k0:k1], eps[k0:k1], w[:, k0:k1], ham_t)
        if stream_g:
            return _finalize_fifth_g_program(mesh, N_TABLE)(acc, g_tables.valid)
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
        rows, gram, c = [], [], z
        f = up(z)
        for m in range(4):
            rows.append(on_sphere(f))
            if m < 3:
                gram.append(jnp.conj(z) @ c.T)
                box = full.rbox_to_compact(f, norm="forward")
                f = full.compact_to_rbox(t * box, norm="forward") + v_loc * f
                c = down(f)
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
# Single states (Two-Regime Channel-Tiled Local-IFFT Streaming)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _values_program(mesh, plan, n_bchunks: int, bw: int, nb_loc: int, n_req: int, proj_mode: str,
                    a_chunk: int, pair_real: bool):
    """Regime A single-state evaluator reading replicated ``value (105, n_r)`` and ``slope (5, 14, n_r)``."""
    from common.wfn_layout import band_sphere_spec

    row_np = np.ascontiguousarray(_ROW, dtype=np.int32)
    col_np = np.ascontiguousarray(_COL, dtype=np.int32)

    def local(value, slope, psi, index, k_crys, eps, ham_t):
        n_r = int(value.shape[-1])
        r_blk, r0_np, st_np = _r_tile_schedule(n_r)
        hoisted, psi_t, eps_t, k_of = bto._hoist_proj_and_tile_bands(
            ham_t, psi, eps, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode, pair_real=pair_real)
        row_idx, col_idx = jnp.asarray(row_np), jnp.asarray(col_np)
        r_sched = lax.optimization_barrier((jnp.asarray(r0_np), jnp.asarray(st_np)))

        def step(_, args):
            c, e, k = args
            g = bto._eval_orbital_functions_in_smap(
                c, index[k], k_crys[k], e, ham_t, plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted)
            h = second_functions(g)
            is_c = jnp.iscomplexobj(g)

            def _val_step(tot, pair):
                r0, want = pair
                v_t = lax.dynamic_slice_in_dim(value, r0, r_blk, axis=1)
                s_t = lax.dynamic_slice_in_dim(slope, r0, r_blk, axis=2)
                if n_r % r_blk:
                    mask = (r0 + jnp.arange(r_blk, dtype=jnp.int32) >= want).astype(jnp.float64)
                    v_t, s_t = v_t * mask[None, :], s_t * mask[None, None, :]
                m_mat = jnp.transpose(
                    jnp.zeros((N_FUNC, N_FUNC, r_blk), dtype=jnp.float64).at[row_idx, col_idx].set(v_t), (2, 0, 1))
                h_t = _to_real_mat(lax.dynamic_slice_in_dim(h, r0, r_blk, axis=3), is_c)
                g_t = _to_real_mat(lax.dynamic_slice_in_dim(g[:btf.N_LEFT], r0, r_blk, axis=3), is_c)
                n_c = int(h_t.shape[3])
                h_flat = h_t.reshape(r_blk, N_FUNC, bw * n_c)
                mh = jnp.matmul(m_mat, h_flat).reshape(r_blk, N_FUNC, bw, n_c)
                sh = jnp.matmul(jnp.transpose(s_t, (2, 0, 1)), h_flat).reshape(r_blk, btf.N_LEFT, bw, n_c)
                return tot + jnp.stack([jnp.sum(h_t * mh, axis=(0, 1, 3)), jnp.sum(g_t * sh, axis=(0, 1, 3))]), None

            return None, lax.scan(_val_step, jnp.zeros((2, bw), dtype=jnp.float64), r_sched)[0]
        _, out = lax.scan(step, None, (psi_t, eps_t, k_of))
        return bto._gather_band_values(out, int(psi.shape[0]), n_bchunks, bw, nb_loc, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(), P(), band_sphere_spec(), P(), P(), P(None, ("x", "y")),
                                    bto._ham_specs_for_mode(proj_mode)), out_specs=P(), check_vma=False))


@lru_cache(maxsize=4)
def _expand_program(mesh, g_grid):
    """Regime A expander: tables from :func:`btf.finish_and_fold_pull_g_program` -> ``(105 + 70, n_r)``."""
    n = N_TABLE + btf.N_LEFT * N_FUNC

    def local(rows, g_tables):
        rows = jnp.pad(rows, ((0, 0), (0, n % 2)))
        return btf._expand_flat_g_chunks_to_rbox(rows, g_tables, g_grid.sphere_plan_2z, g_grid.n_r, _FEW)[:n]
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(btf._G_SHARD, btf._G_TABLES_SPEC), out_specs=P(),
                             check_vma=False))


def _state_channel_chunks(n_items: int, a_idx: np.ndarray, b_idx: np.ndarray, c_blk: int):
    """Build padded ``(n_chunks, c_blk)`` schedules ``(ia, ib, mask, n_chunks, pad)``."""
    blk = max(2, (int(c_blk) // 2) * 2)
    n_chunks = -(-int(n_items) // blk)
    pad = n_chunks * blk - int(n_items)
    ia = np.pad(np.asarray(a_idx, dtype=np.int32), (0, pad), constant_values=0).reshape(n_chunks, blk)
    ib = np.pad(np.asarray(b_idx, dtype=np.int32), (0, pad), constant_values=0).reshape(n_chunks, blk)
    mask = (np.arange(n_chunks * blk, dtype=np.int32) < int(n_items)).astype(np.float64).reshape(n_chunks, blk)
    return np.ascontiguousarray(ia), np.ascontiguousarray(ib), np.ascontiguousarray(mask), n_chunks, pad


@lru_cache(maxsize=16)
def _values_from_g_program(
    mesh, plan, g_grid, n_bchunks: int, bw: int, nb_loc: int, n_req: int,
    proj_mode: str, a_chunk: int, pair_real: bool, c_blk: int,
):
    """Regime B channel-tiled local-IFFT streaming from sharded ``tables (n_2z_loc, 175)`` on ``btf._G_SHARD``."""
    from common.wfn_layout import band_sphere_spec

    plan_2z, n_r = g_grid.sphere_plan_2z, g_grid.n_r
    blk = max(2, (int(c_blk) // 2) * 2)
    n_slp = btf.N_LEFT * N_FUNC
    v_ia_np, v_ib_np, v_m_np, n_val_ch, pad_val = _state_channel_chunks(N_TABLE, _ROW, _COL, blk)
    s_a_raw, s_b_raw = np.divmod(np.arange(n_slp, dtype=np.int32), N_FUNC)
    s_ia_np, s_ib_np, s_m_np, n_slp_ch, pad_slp = _state_channel_chunks(n_slp, s_a_raw, s_b_raw, blk)

    def local(tables_g, g_tables, psi, index, k_crys, eps, ham_t):
        ns, n_loc = int(psi.shape[2]), int(tables_g.shape[0])
        hoisted, psi_t, eps_t, k_of = bto._hoist_proj_and_tile_bands(
            ham_t, psi, eps, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode, pair_real=pair_real)
        val_g = tables_g[:, :N_TABLE]
        if pad_val:
            val_g = jnp.pad(val_g, ((0, 0), (0, pad_val)))
        val_chunks = jnp.transpose(val_g.reshape(n_loc, n_val_ch, blk), (1, 0, 2))
        slp_g = tables_g[:, N_TABLE:N_TABLE + n_slp]
        if pad_slp:
            slp_g = jnp.pad(slp_g, ((0, 0), (0, pad_slp)))
        slp_chunks = jnp.transpose(slp_g.reshape(n_loc, n_slp_ch, blk), (1, 0, 2))
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        val_meta = lax.optimization_barrier((jnp.asarray(v_ia_np), jnp.asarray(v_ib_np), jnp.asarray(v_m_np)))
        slp_meta = lax.optimization_barrier((jnp.asarray(s_ia_np), jnp.asarray(s_ib_np), jnp.asarray(s_m_np)))

        def step(_, args):
            c, e, k = args
            g = bto._eval_orbital_functions_in_smap(
                c, index[k], k_crys[k], e, ham_t, plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted)
            h = second_functions(g)
            is_c = jnp.iscomplexobj(g)
            zero = jnp.zeros((bw,), dtype=jnp.float64)

            def _contract(left_arr, right_arr, acc_b, ch_args):
                blk_g, ia, ib, mask = ch_args
                p_r = btf._g_real_rows_to_rbox(blk_g, g_tables.partner_loc, cell_all, plan_2z, n_r)

                def _one_ch(tot, item):
                    a_i, b_i, m_i, pr_i = item
                    return tot + m_i * jnp.matmul(_pair_real_dot(left_arr[a_i], right_arr[b_i], is_c=is_c, ns=ns), pr_i), None

                return lax.scan(_one_ch, acc_b, (ia, ib, mask, p_r))[0], None

            v0, _ = lax.scan(lambda acc_b, ca: _contract(h, h, acc_b, ca), zero, (val_chunks, *val_meta))
            v1, _ = lax.scan(lambda acc_b, ca: _contract(g, h, acc_b, ca), zero, (slp_chunks, *slp_meta))
            return None, jnp.stack([v0, v1])

        _, out = lax.scan(step, None, (psi_t, eps_t, k_of))
        return bto._gather_band_values(out, int(psi.shape[0]), n_bchunks, bw, nb_loc, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(btf._G_SHARD, btf._G_TABLES_SPEC, band_sphere_spec(), P(), P(),
                  P(None, ("x", "y")), bto._ham_specs_for_mode(proj_mode)),
        out_specs=P(), check_vma=False))


def state_values(crystal, tables, g_grid, g_tables, n_external: int, mesh, *,
                 stream_cap_bytes: int | None = None) -> np.ndarray:
    """``(value, slope in X)`` of the local part of ``sum_q Tr[S_4 M_4^n]`` for the lowest bands: ``(2, n_k, n)``.

    The slope of ``M_4`` is ``4 M_3``.  The atoms' part comes with the other kernels (:func:`btm.atom_state_values`).
    Switches to Regime B channel-tiled local-IFFT streaming when ``175 * 8 * n_r > cap``
    (default ``static_cap_bytes(0.08, floor=256 MiB, ceil=4 GiB)``).
    """
    from runtime.tiles import static_cap_bytes

    blocks, n_req = crystal.blocks, min(int(n_external), crystal.blocks.n_bands)
    n_r = int(g_grid.n_r)
    n_tot = N_TABLE + btf.N_LEFT * N_FUNC
    if stream_cap_bytes is not None:
        cap = max(1, int(stream_cap_bytes))
    elif int(_TABLE_RBOX_STREAM_BYTES) != _DEFAULT_TABLE_RBOX_STREAM_BYTES:
        cap = max(1, int(_TABLE_RBOX_STREAM_BYTES))
    else:
        cap = static_cap_bytes(0.08, floor=_DEFAULT_TABLE_RBOX_STREAM_BYTES, ceil=4 << 30)
    stream_g = bool((n_tot * 8 * n_r > cap) and (blocks.mesh == mesh))
    if stream_g:
        c_blk = 2 * max(1, min(4, int(cap) // max(16 * n_r, 1)))
        return blocks._run_values_scan(
            n_req, crystal.hamiltonian, None,
            lambda n_bc, bw, nb_l, pm, ac, pr: _values_from_g_program(
                mesh, blocks.plan, g_grid, n_bc, bw, nb_l, n_req, pm, ac, pr, c_blk),
            (tables, g_tables),
        )
    whole = _expand_program(mesh, g_grid)(tables, g_tables)
    value, slope = whole[:N_TABLE], whole[N_TABLE:].reshape(btf.N_LEFT, N_FUNC, -1)
    try:
        return blocks._run_values_scan(
            n_req, crystal.hamiltonian, None,
            lambda n_bc, bw, nb_l, pm, ac, pr: _values_program(
                mesh, blocks.plan, n_bc, bw, nb_l, n_req, pm, ac, pr), (value, slope))
    finally:
        safe_delete(whole, value, slope)


@lru_cache(maxsize=8)
def _sum_fourth_program(mesh, slot: int):
    """Sum ``x03 (4, width, mu, mu)`` over axis 0 and add ``x4[slot] (width, mu, mu)`` on ``_FACE``."""
    s4 = P(None, None, "x", "y")
    return jax.jit(
        shard_map(lambda x03, x4: jnp.sum(x03, axis=0) + x4[int(slot)],
                  mesh=mesh, in_specs=(s4, s4), out_specs=P(None, "x", "y"), check_vma=False),
        out_shardings=NamedSharding(mesh, P(None, "x", "y")))


def stored_moment(wfns, meta, config, levels, qids, mesh, *, store,
                  available_device_bytes: float | None = None) -> object:
    """``(1/N_k) sum_i f_i (E_a - E_i)^4`` over the stored bands, row ``set n_q + iq``: occupied states, average state."""
    from common.gpu_utils import device_budget_bytes
    from ._bank_moments import stored_band_products
    from ._bank_quadrature import response_weights
    from .response_bank import _bank_execution
    try:
        receipt = dict(seconds={}, memory=[], compiled=[])
        energy, f, u, reference, _ = response_weights(wfns, meta)
        dft = levels.band_energy
        e = np.concatenate([dft, energy[:, dft.shape[1]:]], axis=1) - reference
        sets = [(f, np.where(f + u > 0.0, 1.0, 0.0))]
        if getattr(levels, "window", None) is not None:
            window = np.zeros_like(f)
            window[:, : levels.window.shape[1]] = levels.window
            sets.append((window, np.broadcast_to((np.arange(e.shape[1]) < levels.n_internal) * 1.0, e.shape)))
        execute, n_q, n = _bank_execution(meta, mesh, receipt, config), len(qids), int(meta.mu_basis.n_packed)
        avail = float(device_budget_bytes()) if available_device_bytes is None else max(0.0, float(available_device_bytes))
        ranks = max(1, int(mesh.size))
        avail_batch = max(0.0, avail - (16.0 * float(len(sets) * n_q * n * n) / ranks if store.is_resident else 0.0))
        width = min(n_q, max(1, int(0.25 * avail_batch // max(1.0, 16.0 * 9.0 * float(n * n) / ranks))))
        # Pack both sets' m=4 terms into one stored_band_products call per q-batch.
        l4, r4 = np.zeros((4, *e.shape)), np.zeros((4, *e.shape))
        for i, (first, final) in enumerate(sets):
            l4[i], r4[i] = first, final * e**4
        terms03 = [
            (np.stack([comb(4, m) * (-e) ** (4 - m) * first for m in range(4)]),
             np.stack([final * e**m for m in range(4)]))
            for first, final in sets
        ]
        for q0 in (min(q, n_q - width) for q in range(0, n_q, width)):
            q_batch = tuple(int(q) for q in qids[q0:q0 + width])
            x4 = stored_band_products(wfns, meta, l4, r4, waves=False, mesh_xy=mesh, q_ids=q_batch, execute=execute)
            try:
                for i, (left, right) in enumerate(terms03):
                    x03 = stored_band_products(wfns, meta, left, right, waves=False, mesh_xy=mesh,
                                               q_ids=q_batch, execute=execute)
                    try:
                        total = _sum_fourth_program(mesh, i)(x03, x4)
                    finally:
                        safe_delete(x03)
                    store.put_device(i * n_q + q0, total, delete=True)
            finally:
                safe_delete(x4)
        if not store.is_resident:
            store.flush(agree=True)
        return store
    except BaseException:
        store.release()
        raise
