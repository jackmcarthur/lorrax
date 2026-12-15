"""Shared chunked ``f(H)`` evaluation engine for ``bandstructure.bse_setup`` and ``bandstructure.fh_interp``."""
from __future__ import annotations

from functools import partial
import math
import time

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from common.collectives import device_put_process_local
from common.progress import LoopProgress
from runtime.padding import padded_axis


def _mesh_shardings(mesh_xy: Mesh, rank: int | None = None):
    rep = NamedSharding(mesh_xy, P())
    q_mat, q_eig, q_sc = P(("x", "y"), None, None), P(("x", "y"), None), P(("x", "y"),)
    py = int(mesh_xy.shape["y"])
    face_vec = (
        NamedSharding(mesh_xy, P(None, "y", None))
        if (rank is not None and py > 1 and int(rank) % py == 0) else rep
    )
    return (
        rep, q_mat, q_eig, q_sc,
        NamedSharding(mesh_xy, q_mat), NamedSharding(mesh_xy, q_eig),
        NamedSharding(mesh_xy, q_sc), NamedSharding(mesh_xy, P(None, "x", "y")), face_vec,
    )


def should_force_face_route(
    analytic_qbat_new: float, room_bytes: float, *,
    use_low_mem_eigh: bool = False, threshold: float = 0.90,
) -> bool:
    """Single-source-of-truth route gate shared by htransform, bse_setup, and orbital."""
    from lxkit import memory
    if bool(use_low_mem_eigh) or (memory.force_distributed_la() and jax.device_count() > 1):
        return True
    room_f = float(room_bytes) if isinstance(room_bytes, (int, float, np.integer, np.floating)) else 0.0
    return room_f > 0.0 and float(analytic_qbat_new) > float(threshold) * room_f


def size_qbatched_batch(nq: int, ndev: int, per_q_bytes: int, room_bytes: float) -> int:
    """Size ``q-batched`` chunk width: multiple of ``ndev``, bounded to bucketed <= 35% of room."""
    p, nq_i = max(1, int(ndev)), max(1, int(nq))
    max_q_local = max(1, int(math.ceil(nq_i / p)))
    if float(room_bytes) > 0.0:
        from lxkit import memory
        cap = memory.room_cap_bytes(
            0.35, floor=1, ceil=1 << 60, room_bytes=float(room_bytes), sub_octave=2,
        )
        q_local = max(1, min(max_q_local, cap // max(int(per_q_bytes), 1)))
    else:
        q_local = max_q_local
    return p * q_local


def size_face_batch(
    nq: int, face_q_bytes: int, room_bytes: float, *,
    max_batch: int | None = None, cap_fraction: float = 0.35,
) -> int:
    """Size unpadded ``face`` chunk width (never padded to ``P``), capped by bucketed ``cap_fraction * room``."""
    base = max(1, min(int(nq), int(max_batch))) if (max_batch is not None and int(nq) > 0) else int(nq)
    if float(room_bytes) > 0.0 and base > 0:
        from lxkit import memory
        cap = memory.room_cap_bytes(
            float(cap_fraction), floor=1, ceil=1 << 60, room_bytes=float(room_bytes), sub_octave=2,
        )
        return max(1, min(base, cap // max(int(face_q_bytes), 1)))
    return base


def prepare_q_carrier(
    q_all_np: np.ndarray, nq: int, bs_cur: int, rep: NamedSharding, *,
    wrap_cyclic: bool = False, name: str = "q batch", include_valid_mask: bool = False,
):
    """Pad ``q_all_np`` to a multiple of ``bs_cur`` and place on ``rep``."""
    bs_i = int(bs_cur)
    n_pad = int(padded_axis(int(nq), bs_i, name=name).pad)
    q_pad_np = (
        q_all_np[np.arange(int(nq) + n_pad) % int(nq)] if (n_pad and wrap_cyclic)
        else (np.pad(q_all_np, ((0, n_pad), (0, 0))) if n_pad else q_all_np)
    )
    q_pad_dev = device_put_process_local(q_pad_np, rep)
    if not include_valid_mask:
        return bs_i, q_pad_dev
    nq_p = int(q_pad_np.shape[0])
    return bs_i, n_pad, q_pad_dev, nq_p, device_put_process_local(np.arange(nq_p, dtype=np.int32) < int(nq), rep)


def admit_chunk_route_with_face_resize(
    *, bs_qbat: int, bs_face: int, force_face: bool,
    prep_q_fn, admit_fn, log_fn=None, resize_note: str | None = None,
):
    """Admit initial route and re-admit at unpadded ``bs_face`` if q-batched falls back to ``face``."""
    cur_bs = int(bs_face if force_face else bs_qbat)
    carrier = prep_q_fn(cur_bs)
    route, exe = admit_fn(cur_bs, carrier, force_face_only=bool(force_face), compile_only_face=False)
    if (not force_face) and route == "face" and cur_bs != int(bs_face):
        old_bs, cur_bs = cur_bs, int(bs_face)
        carrier = prep_q_fn(cur_bs)
        route, exe = admit_fn(cur_bs, carrier, force_face_only=True, compile_only_face=(cur_bs <= old_bs))
        if log_fn is not None and resize_note is not None:
            log_fn(f"  {resize_note}: resized face q-chunk {old_bs} -> {cur_bs}")
    return route, exe, cur_bs, carrier


def run_chunked_eval(
    n_total: int, bs: int, step_fn, *, nq: int,
    progress_title: str, progress_item: str, progress_fn=None,
    progress_max_updates: int = 10, progress_enabled: bool = True,
    progress_quiet_single: bool = True, count_points: bool = False,
    sync_mode: str = "immediate", log_fn=None, log_prefix: str | None = None,
    top_block_label: str | None = None, top_block_nfit: int = 0, log_top_block_fn=None,
    auto_finish: bool = True,
):
    """Execute a chunked ``f(H)`` loop with ``LoopProgress``, OOM-safe sync, and ``log_top_block``."""
    n_chunks = max(1, (int(n_total) + int(bs) - 1) // int(bs))
    prog_total = int(nq) if count_points else n_chunks
    prog_kw = dict(
        title=progress_title, item_name=progress_item,
        max_updates=min(prog_total, int(progress_max_updates)),
        enabled=bool(progress_enabled), quiet_single=bool(progress_quiet_single),
    )
    prog = (LoopProgress(prog_total, progress_fn, **prog_kw)
            if progress_fn is not None else LoopProgress(prog_total, **prog_kw)).start()
    block_stats, prev_pending, t_loop, logged = [], None, time.time(), 0
    for i in range(0, int(n_total), int(bs)):
        sync_obj, steps, res = step_fn(i)
        block_stats.append((steps, res))
        if sync_mode == "immediate":
            if sync_obj is not None:
                jax.block_until_ready(sync_obj)
        elif sync_mode == "pipeline1":
            if prev_pending is not None:
                jax.block_until_ready(prev_pending)
            prev_pending = sync_obj
        if count_points:
            valid = max(0, min(int(bs), int(nq) - i))
            if valid > 0:
                prog.step(count=valid)
        else:
            prog.step()
        if log_fn is not None and log_prefix is not None:
            done = min(i + int(bs), int(nq))
            if done - logged >= max(32, int(bs)) or done >= int(nq):
                logged, dt = done, time.time() - t_loop
                log_fn(f"    {log_prefix} {done}/{nq} q  {dt:.0f}s  {1e3 * dt / max(done, 1):.0f} ms/q")
    if prev_pending is not None:
        jax.block_until_ready(prev_pending)
    if auto_finish:
        prog.finish()
    if log_top_block_fn is not None and top_block_label is not None and log_fn is not None:
        stats_host = jax.device_get(block_stats)
        log_top_block_fn(log_fn, top_block_label, int(top_block_nfit),
                         [s for s, _ in stats_host], [r for _, r in stats_host])
    return block_stats if auto_finish else (block_stats, prog)


def admit_bse_chunk_program(
    *, mode: str, mesh_xy: Mesh, mesh_id, kgrid_co, bs_cur: int, rank: int,
    t_carrier_n: int, nb_co: int, b_min: int, b_max: int, nspinor: int,
    n_mu: int, mu_out: int, return_coeffs: bool, ibz_for_start, ibz_key,
    q_pad_cur, ctilde, columns, f_params_dev, rep: NamedSharding,
    out_shardings_face, q_shardings_fn, build_q_local_solver_fn, project_fn,
    kernel_cache: dict, admit_fn, compile_and_price_fn, node_routes,
    force_face_only: bool, compile_only_face: bool, analytic_qbat_bytes,
    ws_table: dict, grid_plan=None, box_fH=None, box_L=None,
    fH_R=None, L_R=None, ws_code=None, ws_target=None,
):
    """Unified ``bse_setup`` chunk program admission across ``stream``, ``grid_fft``, and ``fourier``."""
    from . import fh_interp as _fh

    out_sh_q, q_batch_x0 = (None, None) if (force_face_only or compile_only_face) else q_shardings_fn(bs_cur)
    _, _, _, _, q_mat_sh, _, _, face_sh, _ = _mesh_shardings(mesh_xy)

    def _program(route):
        if route == "q-batched":
            sharded_solve = build_q_local_solver_fn()

            def _finish_q(fH_q_raw, L_q, q_batch, ctilde_in, columns_in, f_params_in):
                x0 = jax.lax.with_sharding_constraint(
                    _fh.coarse_start_block(ctilde_in, kgrid_co, q_batch, columns_in, ibz_unfold=ibz_for_start),
                    q_batch_x0)
                out = sharded_solve(fH_q_raw, L_q, x0, f_params_in)
                return out if return_coeffs else (out[0], out[1], None, out[2], out[3], out[4], out[5])

            @partial(jax.jit, out_shardings=out_sh_q)
            def _chunk_q(*args):
                if mode == "stream":
                    fH_q_raw, L_q, q_b, ct_in, col_in, fp_in = args
                    return _finish_q(jax.lax.with_sharding_constraint(fH_q_raw, q_mat_sh),
                                     jax.lax.with_sharding_constraint(L_q, q_mat_sh), q_b, ct_in, col_in, fp_in)
                if mode == "grid_fft":
                    q_b, q_s, bf, bl, ct_in, col_in, fp_in = args
                    kw = dict(route="q-batched", hermitian=False, q_start=q_s, q_count=bs_cur, aligned_start=True)
                    return _finish_q(_fh.node_fourier_grid(bf, grid_plan, ws_table, mesh_xy, **kw),
                                     _fh.node_fourier_grid(bl, grid_plan, ws_table, mesh_xy, **kw),
                                     q_b, ct_in, col_in, fp_in)
                q_b, fr, lr, c_in, tc_in, ct_in, col_in, fp_in = args
                kw = dict(route="q-batched", hermitian=False)
                return _finish_q(_fh.node_fourier(q_b, fr, c_in, ws_table, mesh_xy, **kw),
                                 _fh.node_fourier(q_b, lr, tc_in, ws_table, mesh_xy, **kw),
                                 q_b, ct_in, col_in, fp_in)
            return _chunk_q

        def _face_one(fH_one, L_fn, q_one, ct_in, col_in):
            x0 = _fh.coarse_start_block(ct_in, kgrid_co, q_one, col_in, ibz_unfold=ibz_for_start)
            lam, U, steps, res = _fh.top_block_eigh(fH_one, x0, (b_min, b_max), mesh_xy=mesh_xy)
            lam, psi, c = project_fn(lam, U, L_fn(), b_min, b_max)
            return lam, psi, c if return_coeffs else None, steps, res

        @partial(jax.jit, out_shardings=out_shardings_face)
        def _chunk_face(*args):
            if mode == "stream":
                fH_f, L_f, q_b, ct_in, col_in, _fp = args
                return _fh.node_route_map(
                    "face", lambda fh1, l1, q1: _face_one(fh1, lambda: l1, q1, ct_in, col_in),
                    jax.lax.with_sharding_constraint(fH_f, face_sh),
                    jax.lax.with_sharding_constraint(L_f, face_sh), q_b)
            if mode == "grid_fft":
                q_b, q_s, bf, bl, ct_in, col_in, _fp = args
                return _fh.node_route_map(
                    "face",
                    lambda q, qi: _face_one(
                        _fh.node_fourier_grid(bf, grid_plan, ws_table, mesh_xy, route="face",
                                              hermitian=True, q_start=qi[0], q_count=1),
                        lambda: _fh.node_fourier_grid(bl, grid_plan, ws_table, mesh_xy, route="face",
                                                      hermitian=False, q_start=qi[0], q_count=1),
                        q, ct_in, col_in),
                    q_b, q_s + jnp.arange(bs_cur, dtype=jnp.int32))
            q_b, fr, lr, c_in, tc_in, ct_in, col_in, _fp = args
            return _fh.node_route_map(
                "face",
                lambda q: _face_one(
                    _fh.node_fourier(q, fr, c_in, ws_table, mesh_xy, route="face"),
                    lambda: _fh.node_fourier(q, lr, tc_in, ws_table, mesh_xy, route="face", hermitian=False),
                    q, ct_in, col_in),
                q_b)
        return _chunk_face

    kgrid_t = tuple(int(v) for v in kgrid_co)
    base_key = (int(bs_cur), int(rank), int(nb_co), int(b_min), int(b_max),
                int(nspinor), int(n_mu), int(mu_out), bool(return_coeffs), ibz_key)
    if mode == "stream":
        ckey = ("bse_setup_stream_chunk", mesh_id, kgrid_t, int(t_carrier_n), *base_key)
        probe_sh = face_sh if (force_face_only or compile_only_face) else q_mat_sh
        ops = (jax.ShapeDtypeStruct((bs_cur, rank, rank), ctilde.dtype, sharding=probe_sh),
               jax.ShapeDtypeStruct((bs_cur, t_carrier_n, rank), ctilde.dtype, sharding=probe_sh),
               q_pad_cur[:bs_cur], ctilde, columns, f_params_dev)
        tag = "1-R streamed "
    elif mode == "grid_fft":
        ckey = ("bse_setup_grid_chunk", mesh_id, kgrid_t, grid_plan["cache_key"], *base_key)
        ops = (q_pad_cur[:bs_cur], device_put_process_local(np.int32(0), rep),
               box_fH, box_L, ctilde, columns, f_params_dev)
        tag = "WS-FFT "
    else:
        ckey = ("bse_setup_chunk", mesh_id, kgrid_t, ws_table["_cache_key"], *base_key)
        ops = (q_pad_cur[:bs_cur], fH_R, L_R, ws_code, ws_target, ctilde, columns, f_params_dev)
        tag = ""
    label = f"htransform fine-q fH(q) {tag}top block ({rank}^2, q-chunk {bs_cur})"

    def _cached_program(route):
        k = (ckey, route)
        if k not in kernel_cache:
            kernel_cache[k] = _program(route)
        return kernel_cache[k]

    if compile_only_face:
        ex, _ = compile_and_price_fn((ckey, "face"), lambda: _cached_program("face"), ops)
        return "face", ex
    return admit_fn(
        label, _cached_program, ops, rank=rank, mesh_xy=mesh_xy,
        routes=("face",) if force_face_only else node_routes,
        cache_key=ckey, analytic_bytes=None if force_face_only else analytic_qbat_bytes,
    )


def build_active_eval_kernel(
    *, mesh_xy: Mesh, route: str, streamed: bool, n_qp_corrected: int,
    states: int, nb_keep: int, return_coeffs: bool, rank: int | None, ws_table: dict | None,
):
    """Build active-character scoring kernel for resident (``streamed=False``) or 1-R streamed ``mat_act``."""
    from . import fh_interp as _fh

    rep, q_mat, q_eig, q_sc, _, _, _, _, face_vec_sh = _mesh_shardings(mesh_xy, rank)
    sel_kw = dict(n_physical=states, n_return=nb_keep, return_vectors=return_coeffs)
    if route == "q-batched":
        out_specs = (q_eig, q_eig, q_sc, q_sc, q_eig, q_eig, q_sc) + ((q_mat,) if return_coeffs else ())
        out_sh = tuple(NamedSharding(mesh_xy, sp) for sp in out_specs)
        sharded_select = shard_map(
            lambda lam_l, vec_l, act_l: _fh.select_active_eigenpairs(
                lam_l, vec_l, _fh._herm_q_local(act_l), n_qp_corrected, **sel_kw),
            mesh=mesh_xy, in_specs=(q_eig, q_mat, q_mat), out_specs=out_specs, check_vma=False)

        @partial(jax.jit, out_shardings=out_sh)
        def _active_q(*args):
            if streamed:
                return sharded_select(*args)
            bk, values, vectors, active_R, code = args
            act_raw = _fh.node_fourier(bk, active_R, code, ws_table, mesh_xy, route="q-batched", hermitian=False)
            return sharded_select(values, vectors, act_raw)
        return _active_q

    face_out_sh = (rep,) * 7 + ((face_vec_sh,) if return_coeffs else ())

    @partial(jax.jit, out_shardings=face_out_sh)
    def _active_face(*args):
        if streamed:
            values, vectors, act_face = args
            return _fh.node_route_map(
                "face", lambda lam, vec, m: _fh.select_active_eigenpairs(lam, vec, m, n_qp_corrected, **sel_kw),
                values, vectors, act_face)
        bk, values, vectors, active_R, code = args
        return _fh.node_route_map(
            route, lambda k, lam, vec: _fh.select_active_eigenpairs(
                lam, vec, _fh.node_fourier(k, active_R, code, ws_table, mesh_xy, route=route),
                n_qp_corrected, **sel_kw),
            bk, values, vectors)
    return _active_face


def build_kpath_eval_kernel(
    *, mesh_xy: Mesh, route: str, streamed: bool, kgrid_t: tuple[int, int, int],
    ws_table: dict | None, states: int, nb_keep: int, use_active: bool,
    active_on_device: bool, n_qp_corrected: int, return_coeffs: bool,
    ibz_unfold, rank: int | None,
):
    """Build k-path top-block solver kernel for both resident (``streamed=False``) and 1-R streamed batches."""
    from . import fh_interp as _fh

    rep, q_mat, q_eig, q_sc, batch_mat_sh, batch_eig_sh, batch_sc_sh, face_sh, face_vec_sh = (
        _mesh_shardings(mesh_xy, rank)
    )
    axes = tuple(mesh_xy.axis_names)

    def _sort_keep(e_arr, vecs):
        order = jnp.argsort(e_arr, axis=1, stable=True)
        e_keep = jnp.take_along_axis(e_arr, order, axis=1)[:, :nb_keep]
        if not return_coeffs:
            return e_keep, None
        return e_keep, jnp.take_along_axis(vecs, jnp.broadcast_to(order[:, None, :], vecs.shape), axis=2)[:, :, :nb_keep]

    if route == "q-batched":
        fused_active = bool((not streamed) and use_active and active_on_device)
        spilled_active = bool(use_active and (streamed or not active_on_device))

        def _eigh_pmax(mat_in, x0_l):
            vals, vecs, steps_l, res_l = _fh.top_block_eigh(_fh._herm_q_local(mat_in), x0_l, (0, nb_keep))
            m_vec = lax.pmax(jnp.stack((steps_l.astype(jnp.float64), res_l.astype(jnp.float64))), axis_name=axes)
            return vals[:, :states], vecs[:, :, :states], m_vec[0].astype(jnp.int32), m_vec[1]

        def _x0_q(coeffs, batch_k, columns):
            return jax.lax.with_sharding_constraint(
                _fh.coarse_start_block(coeffs, kgrid_t, batch_k, columns, ibz_unfold=ibz_unfold), batch_mat_sh)

        if fused_active:
            def _local_active(lam_p, v_p, steps_g, res_g, mat_act, fp_l, valid_l):
                sel = _fh.select_active_eigenpairs(
                    lam_p, v_p, _fh._herm_q_local(mat_act), n_qp_corrected,
                    n_physical=states, n_return=nb_keep, return_vectors=return_coeffs)
                lam_s, sel_sc, s_gap, s_tol, c_lam, c_mask, min_out = sel[:7]
                ns, nc = int(lam_s.shape[-1]), int(c_lam.shape[-1])
                e_cat, inv_r = _fh._newton_inv_masked(
                    fp_l[0], fp_l[1], fp_l[2],
                    jnp.concatenate((lam_s.real, c_lam.real, min_out.real[:, None]), axis=-1),
                    mask=valid_l[:, None])
                e_sel, c_e, min_out_e = e_cat[:, :ns], e_cat[:, ns:ns + nc], e_cat[:, ns + nc]
                ret_e, c_ord = _sort_keep(e_sel, sel[7] if return_coeffs else None)
                amb, safe, span, unsafe, min_sel = _fh._active_diag_metrics(
                    s_gap, s_tol, sel_sc, c_e, c_mask, min_out_e, ret_e, valid_l=valid_l)
                m_vec = lax.pmax(jnp.stack((
                    -jnp.min(jnp.where(valid_l, s_gap, jnp.inf)),
                    -jnp.min(jnp.where(valid_l, min_sel, jnp.inf)),
                    -jnp.min(jnp.where(valid_l, min_out_e - ret_e[:, -1], jnp.inf)),
                    jnp.max(jnp.where(valid_l, s_tol, -jnp.inf)),
                    jnp.max(jnp.where(valid_l, min_sel - s_gap, -jnp.inf)),
                    jnp.max(jnp.where(unsafe, span, 0.0)), inv_r.astype(jnp.float64),
                )), axis_name=axes)
                d_sum = _fh.ordered_psum(jnp.stack((jnp.sum(amb.astype(jnp.float64)),
                                                    jnp.sum(safe.astype(jnp.float64)))), axes)
                diag = jnp.stack((-m_vec[0], m_vec[3], -m_vec[1], m_vec[4],
                                  d_sum[0], d_sum[1], m_vec[5], -m_vec[2]))
                return ((ret_e, c_ord) if return_coeffs else (ret_e,)) + (steps_g, res_g, m_vec[6], diag)

            sh_eigh = shard_map(_eigh_pmax, mesh=mesh_xy, in_specs=(q_mat, q_mat),
                                out_specs=(q_eig, q_mat, P(), P()), check_vma=False)
            out_specs = ((q_eig, q_mat) if return_coeffs else (q_eig,)) + (P(),) * 4
            out_sh = ((batch_eig_sh, batch_mat_sh) if return_coeffs else (batch_eig_sh,)) + (rep,) * 4
            sh_act = shard_map(_local_active, mesh=mesh_xy,
                               in_specs=(q_eig, q_mat, P(), P(), q_mat, P(), q_sc),
                               out_specs=out_specs, check_vma=False)

            @partial(jax.jit, out_shardings=out_sh)
            def _kpath_q_fused(bk, fH_R, active_R, code, coeffs, columns, f_params, valid_mask):
                mat_fh = _fh.node_fourier(bk, fH_R, code, ws_table, mesh_xy, route="q-batched", hermitian=False)
                lam_p, v_p, st_g, r_g = sh_eigh(mat_fh, _x0_q(coeffs, bk, columns))
                lam_p, v_p, st_g, r_g, bk_act = jax.lax.optimization_barrier((lam_p, v_p, st_g, r_g, bk))
                mat_act = _fh.node_fourier(bk_act, active_R, code, ws_table, mesh_xy, route="q-batched", hermitian=False)
                return sh_act(lam_p, v_p, st_g, r_g, mat_act, f_params,
                              jax.lax.with_sharding_constraint(valid_mask, batch_sc_sh))
            return _kpath_q_fused

        def _local_q(mat_in, x0_l, *tail):
            if spilled_active:
                return _eigh_pmax(mat_in, x0_l)
            vals, vecs, steps_l, res_l = _fh.top_block_eigh(_fh._herm_q_local(mat_in), x0_l, (0, nb_keep))
            lam_p, v_p = vals[:, :states], vecs[:, :, :states]
            fp_l, valid_l = tail
            e_loc, inv_r = _fh._newton_inv_masked(fp_l[0], fp_l[1], fp_l[2], lam_p.real, mask=valid_l[:, None])
            e_keep, c_keep = _sort_keep(e_loc, v_p)
            m_vec = lax.pmax(jnp.stack((
                steps_l.astype(jnp.float64), res_l.astype(jnp.float64), inv_r.astype(jnp.float64),
            )), axis_name=axes)
            return ((e_keep, c_keep) if return_coeffs else (e_keep,)) + (m_vec[0].astype(jnp.int32), m_vec[1], m_vec[2])

        in_specs = (q_mat, q_mat) if spilled_active else (q_mat, q_mat, P(), q_sc)
        out_specs = (q_eig, q_mat, P(), P()) if spilled_active else (
            ((q_eig, q_mat) if return_coeffs else (q_eig,)) + (P(),) * 3)
        out_sh = (batch_eig_sh, batch_mat_sh, rep, rep) if spilled_active else (
            ((batch_eig_sh, batch_mat_sh) if return_coeffs else (batch_eig_sh,)) + (rep,) * 3)
        sharded = shard_map(_local_q, mesh=mesh_xy, in_specs=in_specs, out_specs=out_specs, check_vma=False)

        @partial(jax.jit, out_shardings=out_sh)
        def _kpath_q(*args):
            if streamed:
                mat_raw, bk, coeffs, columns, *tail = args
                mat_q = jax.lax.with_sharding_constraint(mat_raw, batch_mat_sh)
            else:
                bk, fH_R, code, coeffs, columns, *tail = args
                mat_q = _fh.node_fourier(bk, fH_R, code, ws_table, mesh_xy, route="q-batched", hermitian=False)
            x0 = _x0_q(coeffs, bk, columns)
            if spilled_active:
                return sharded(mat_q, x0)
            fp, vm = tail
            return sharded(mat_q, x0, fp, jax.lax.with_sharding_constraint(vm, batch_sc_sh))
        return _kpath_q

    keep_vecs = bool(use_active or return_coeffs)
    out_sh = (rep, face_vec_sh, rep, rep) if keep_vecs else (rep, rep, rep)

    @partial(jax.jit, out_shardings=out_sh)
    def _kpath_face(*args):
        if streamed:
            mat_face, bk, coeffs, columns, *_tail = args
            mat_s = jax.lax.with_sharding_constraint(mat_face, face_sh)
            vals, vecs, steps, res = _fh.node_route_map(
                "face",
                lambda m1, k1: (lambda v, u, s, r: (v[:, :states], u[:, :, :states], s, r))(
                    *_fh.top_block_eigh(m1, _fh.coarse_start_block(
                        coeffs, kgrid_t, k1, columns, ibz_unfold=ibz_unfold), (0, nb_keep), mesh_xy=mesh_xy)),
                mat_s, bk)
        else:
            bk, fH_R, *rest = args
            code, coeffs, columns = rest[1:4] if (use_active and active_on_device) else rest[:3]
            vals, vecs, steps, res = _fh.node_route_map(
                "face",
                lambda k1: (lambda v, u, s, r: (v[:, :states], u[:, :, :states], s, r))(
                    *_fh.top_block_eigh(
                        _fh.node_fourier(k1, fH_R, code, ws_table, mesh_xy, route="face"),
                        _fh.coarse_start_block(coeffs, kgrid_t, k1, columns, ibz_unfold=ibz_unfold),
                        (0, nb_keep), mesh_xy=mesh_xy)),
                bk)
        return (vals, vecs, steps, res) if keep_vecs else (vals, steps, res)
    return _kpath_face
