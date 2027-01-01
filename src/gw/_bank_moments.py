"""High-frequency exact bare moments, 8-unique-G charge moment kernel, and moment bank stage.

Extracted from :mod:`gw.response_bank` (strangler decomposition). Every public
and tested internal symbol is re-exported by :mod:`gw.response_bank`.
"""
from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
from functools import lru_cache, partial
import sys
import time
import weakref

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import stage_plan as _stage_plan_mod, timing
from common.progress import LoopProgress
from lxkit import ordered_norm

from .subtile_stream import _STREAM_KERNELS, _STREAM_PROGRAMS


def _rb_attr(name: str, default=None):
    """Resolve ``name`` on ``gw.response_bank`` when loaded so monkeypatches take effect."""
    mod = sys.modules.get("gw.response_bank")
    return getattr(mod, name, default) if mod is not None else default


#: Exact moments' correlations ``(c, a, b)``: binomial expansions of (E_u - E_f)^1, ^3
#: (even totals A0, A1) and ^0, ^2 (odd totals O0, O1 of an ordered bank).
EVEN_MOMENT_TERMS = (((-1., 1, 0), (1., 0, 1)),
                     ((-1., 3, 0), (3., 2, 1), (-3., 1, 2), (1., 0, 3)))
ODD_MOMENT_TERMS = (((1., 0, 0),), ((1., 2, 0), (-2., 1, 1), (1., 0, 2)))
#: ``(E_u - E_f)^kappa`` for kappa = 0..3, all summed like the even totals. Used with
#: weight 1 on every stored band for ``u`` (:func:`stored_band_moments`).
CLOSURE_MOMENT_TERMS = (((1., 0, 0),), EVEN_MOMENT_TERMS[0],
                        ((1., 2, 0), (-2., 1, 1), (1., 0, 2)), EVEN_MOMENT_TERMS[1])

_MOMENT_PASS_PLANS: dict = {}


def _charge_moment_passes(wfns, meta, mesh_xy, ordered: bool, n_even: int = 2):
    """Row passes of the 8-unique-G charge moment engine (``gw.subtile_stream.plan_passes``)."""
    parent = wfns.green_parent
    if parent is None:
        return None
    from .subtile_stream import plan_passes
    plan_obj = parent.plan
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    n_rmu = int(meta.mu_basis.n_packed)
    ns = int(meta.nspinor)
    n_band = int(wfns.slices.nb_full)
    key = (mesh_xy, kgrid, plan_obj, n_rmu, ns, n_band, bool(ordered), int(n_even))
    hit = _MOMENT_PASS_PLANS.get(key)
    if hit is not None:
        return hit
    py = int(mesh_xy.shape["y"])
    nk, n_parent = int(np.prod(kgrid)), int(plan_obj.n_parent)
    nu = n_rmu // py
    acc_planes = int(n_even) + (3 if ordered else 1)
    row_bytes = 16 * (2 * n_parent * ns * nu * ns + acc_planes * nk * nu
                      + n_parent * ns * n_band)
    plan = plan_passes(plan_obj.unfold_load_tables(), mesh_xy, ns=ns,
                       row_bytes=lambda _: row_bytes, chunk_bytes=1, n_nodes=1)
    while len(_MOMENT_PASS_PLANS) >= 4:
        _MOMENT_PASS_PLANS.pop(next(iter(_MOMENT_PASS_PLANS)))
    _MOMENT_PASS_PLANS[key] = plan
    return plan


def _effective_moment_band_ranges(f, u, erel, *, tol: float = 1e-17):
    """Half-open band ranges enclosing all moment weights above ``tol`` relative to peak."""
    from .greens_function_kernel import _phase_band_interval
    scale = 1.0 + np.abs(np.asarray(erel, dtype=np.float64)) ** 3
    eff = []
    for arr in (np.asarray(f, dtype=np.float64), np.asarray(u, dtype=np.float64)):
        mag = np.abs(arr) * scale
        peak = float(mag.max()) if mag.size else 0.0
        eff.append(np.where(mag > tol * peak, arr, 0.0) if peak > 0.0 else arr)
    lo_b, hi_b = _phase_band_interval(np.stack(eff))
    ranges = tuple((int(lo.min()), int(hi.max())) for lo, hi in zip(lo_b, hi_b))
    if any(lo >= hi for lo, hi in ranges):
        return None
    return ranges


def _moment_band_ranges(f, u):
    """Exact nonzero half-open band ranges for occupied ``f`` and unoccupied ``u``."""
    from .greens_function_kernel import _phase_band_interval
    lo_b, hi_b = _phase_band_interval(np.stack((np.asarray(f), np.asarray(u))))
    ranges = tuple((int(lo.min()), int(hi.max())) for lo, hi in zip(lo_b, hi_b))
    if any(lo >= hi for lo, hi in ranges):
        return None
    return ranges


def _charge_moment_q_tables(kgrid, selected_q, *, ordered: bool, mesh_xy):
    """Runtime ``int32`` q-selection tables for ``_charge_moment_kernel`` (fixed shape per ``nq``)."""
    from common.collectives import device_put_process_local_cached
    from common.gvec_fft_box import negate_box_cells

    grid = tuple(int(v) for v in kgrid)
    nk = int(np.prod(grid))
    sel = np.asarray(tuple(int(q) for q in selected_q), dtype=np.int32)
    nq = int(sel.shape[0])
    neg = np.asarray(negate_box_cells(sel, grid), dtype=np.int32)
    gather_q = neg if ordered else sel
    reverse_q = sel if ordered else neg

    uniq, inv = np.unique(np.concatenate([sel, neg]), return_inverse=True)
    uniq = uniq.astype(np.int32)
    sel_idx = inv[:nq].astype(np.int32)
    neg_idx = inv[nq:].astype(np.int32)
    n_sel = min(2 * nq, nk)
    if uniq.shape[0] < n_sel:
        # Pad with unused distinct q indices so qsel stays duplicate-free (kconv q_out_idx)
        # and fixed-shape across all equal-width q batches (single XLA compile).
        used = np.zeros(nk, dtype=bool)
        used[uniq] = True
        extra = np.flatnonzero(~used)[: n_sel - uniq.shape[0]].astype(np.int32)
        uniq = np.concatenate([uniq, extra])
    rep = NamedSharding(mesh_xy, P())
    return tuple(
        device_put_process_local_cached(np.ascontiguousarray(a, dtype=np.int32), rep)
        for a in (sel, gather_q, reverse_q, uniq, sel_idx, neg_idx)
    )


def _build_charge_moment_kernel(
    mesh_xy, kgrid, face_shape, *, k_unfold_plan, layout, selected_q, ordered,
    band_ranges, stream_pass, sum_layout, plan, left_is_nmu: bool = False,
    even_terms=EVEN_MOMENT_TERMS, n_left_sets: int = 1,
):
    """Build the 8-unique-G raw-parent charge moment jitted program."""
    import runtime.tiles as _tiles
    from common.fft_helpers import make_flat_k_fftn
    from common.wfn_layout import psi_specs
    from distrib_la import cuda_lhs_jit, gemm_plan
    from symmetry_maps import DeviceLoadTables
    from .greens_function_kernel import build_G_parents, green_right_operand
    from .subtile_stream import (
        _window_table, band_complete, scan_passes, window_load,
        window_mun_rows_from_nmu, window_rows,
    )
    from .w_isdf import _BoundTail, _charge_window_kconv

    grid = tuple(int(v) for v in kgrid)
    nk = int(np.prod(grid))
    nk_shape, nb_full, n_rmu, ns = (int(v) for v in face_shape)
    ordered = bool(ordered)
    n_left_sets = int(n_left_sets)
    if n_left_sets < 1:
        raise ValueError(f"n_left_sets must be >= 1; got {n_left_sets}")
    if n_left_sets > 1 and ordered:
        raise ValueError("multi-set charge moment kernel supports unordered even moments only")
    n_even = len(even_terms)
    n_out = n_left_sets * n_even + (2 if ordered else 0)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    R = int(plan.rows)
    nq = int(selected_q) if isinstance(selected_q, (int, np.integer)) else len(tuple(selected_q))

    base_by_b = [[] for _ in range(4)]
    for o, terms in enumerate(even_terms):
        for c, a, b in terms:
            base_by_b[int(b)].append((int(a), int(o), float(c), False))
    if ordered:
        for o, terms in enumerate(ODD_MOMENT_TERMS):
            for c, a, b in terms:
                base_by_b[int(b)].append((int(a), n_even + int(o), float(c), True))

    # Cache only left-side Gf_a powers reused across multiple b values (at most a=0,1,2;
    # a=3 only ever appears at b=0) when the cached stack fits within TILE_BYTES.
    a_uses = [sum(1 for b in range(4) for a, *_ in base_by_b[b] if a == k) for k in range(4)]
    cached_a = tuple(k for k in range(4) if a_uses[k] > 1)
    g_per_rank_bytes = 16 * nk_shape * R * (n_rmu // py) * ns * ns
    n_cached_g = len(cached_a) * n_left_sets
    cache_gf = (n_cached_g > 0) and (n_cached_g * g_per_rank_bytes <= int(_tiles.TILE_BYTES))
    cache_slot_of = {a: idx for idx, a in enumerate(cached_a)}
    cached_wf_indices_np = np.asarray(
        [s * 4 + a for s in range(n_left_sets) for a in cached_a], dtype=np.int32)

    def _pack_tables(groups):
        max_p = max((len(entries) for entries in groups), default=0)
        cnt = np.asarray([len(entries) for entries in groups], dtype=np.int32)
        pa = np.zeros((4, max(1, max_p)), dtype=np.int32)
        po = np.zeros((4, max(1, max_p)), dtype=np.int32)
        pc = np.zeros((4, max(1, max_p)), dtype=np.float64)
        podd = np.zeros((4, max(1, max_p)), dtype=bool)
        for b, entries in enumerate(groups):
            for j, (a, o, c, is_odd) in enumerate(entries):
                pa[b, j] = a
                po[b, j] = o
                pc[b, j] = c
                podd[b, j] = is_odd
        return cnt, pa, po, pc, podd, max_p

    cached_by_b = [[] for _ in range(4)]
    uncached_by_b = [[] for _ in range(4)]
    for b in range(4):
        for s in range(n_left_sets):
            for a, o, c, is_odd in base_by_b[b]:
                out_o = s * n_even + o if not is_odd else o
                if cache_gf and a in cache_slot_of:
                    cached_by_b[b].append((s * len(cached_a) + cache_slot_of[a], out_o, c, is_odd))
                else:
                    uncached_by_b[b].append((s * 4 + a, out_o, c, is_odd))
    c_cnt_np, c_a_np, c_o_np, c_c_np, c_odd_np, _ = _pack_tables(cached_by_b)
    u_cnt_np, u_a_np, u_o_np, u_c_np, u_odd_np, u_max = _pack_tables(uncached_by_b)
    has_uncached = (u_max > 0)

    kconv, arrays = _charge_window_kconv(
        mesh_xy, grid, k_unfold_plan, R, n_out=1, complete=False)
    use_q_store = bool(getattr(kconv, "q_store", False))
    chi_fftn_batch = (
        None if use_q_store else
        make_flat_k_fftn(mesh_xy, grid, P(None, None, None, None, "x", "y"), norm="ortho")
    )
    pass_gemm = gemm_plan(
        mesh_xy, m=px * R * ns, k=nb_full, n=n_rmu * ns, nq=nk_shape,
        dtype=jnp.complex128, layout=sum_layout,
        enable_active_range=band_ranges is not None, warmup=False)
    pass_active = (
        tuple(pass_gemm.prepare_active_range(*bounds) for bounds in band_ranges)
        if band_ranges is not None and sum_layout == "axis" else (None, None))

    PSI_NMU_SPEC, PSI_MUN_SPEC = psi_specs(layout)
    LEFT_SPEC = PSI_NMU_SPEC if left_is_nmu else PSI_MUN_SPEC
    selected_shard = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    g_shard = NamedSharding(mesh_xy, P(None, "x", None, "y", None))
    g_cache_shard = NamedSharding(mesh_xy, P(None, None, "x", None, "y", None))
    rep3 = NamedSharding(mesh_xy, P(None, None, None))
    rep0 = NamedSharding(mesh_xy, P())
    tail_shard = tuple(NamedSharding(mesh_xy, a.sharding.spec) for a in arrays)

    in_shardings = (
        NamedSharding(mesh_xy, LEFT_SPEC),
        NamedSharding(mesh_xy, PSI_NMU_SPEC),
        (rep0,) * 6,
        rep3, rep3, rep0,
    ) + ((selected_shard, rep0) if stream_pass else ()) + (tail_shard,)

    _mom_jit = (partial(cuda_lhs_jit, mesh_xy) if sum_layout == "face" else jax.jit)

    @partial(
        _mom_jit,
        in_shardings=in_shardings,
        donate_argnums=(6,) if stream_pass else (),
        out_shardings=selected_shard,
    )
    def integrate(psi_mun, psi_nmu, q_tables, wf_stack, wu_stack, pref, *rest):
        selected_q_d, gather_q_d, reverse_q_d, unique_q_d, sel_q_idx_d, neg_q_idx_d = q_tables
        if stream_pass:
            carry, pass_index, tables = rest
        else:
            tables = rest[0]
            pass_index = None
            carry = None

        rows_all, cols_all = (
            band_complete(psi_mun, psi_nmu, mesh_xy, input_layout=layout, left_is_nmu=left_is_nmu)
            if sum_layout == "axis" else (psi_mun, psi_nmu))
        right = green_right_operand(cols_all) if sum_layout == "axis" else None

        def prepare(window):
            if window is None:
                return rows_all, (sum_layout == "face" and left_is_nmu), DeviceLoadTables(*tables), {}
            s, lo, hi = window
            if sum_layout == "face" and left_is_nmu:
                psi_p = window_mun_rows_from_nmu(rows_all, mesh_xy, s, R, input_layout=layout)
                return (psi_p, False, window_load(DeviceLoadTables(*tables), mesh_xy, s, lo, hi, R, ns),
                        dict(live=jnp.stack([lo, hi]).astype(jnp.int32)))
            return (
                window_rows(rows_all, mesh_xy, s, R, axis=2,
                            spec=P(None, None, "x", None if sum_layout == "axis" else "y")),
                False,
                window_load(DeviceLoadTables(*tables), mesh_xy, s, lo, hi, R, ns),
                dict(live=jnp.stack([lo, hi]).astype(jnp.int32)),
            )

        def _add_slice(acc, idx, delta):
            def local(a, i, d):
                i32 = jnp.asarray(i, jnp.int32)
                prev = jax.lax.dynamic_index_in_dim(a, i32, axis=0, keepdims=False)
                return jax.lax.dynamic_update_index_in_dim(a, prev + d, i32, axis=0)
            return jax.shard_map(
                local, mesh=mesh_xy,
                in_specs=(P(None, None, "x", "y"), P(), P(None, "x", "y")),
                out_specs=P(None, None, "x", "y"), check_vma=False)(acc, idx, delta)

        def eval_window(window):
            psi_p, pass_left_nmu, load, live = prepare(window)

            def build_parent(weight, current):
                return build_G_parents(
                    psi_p, cols_all if sum_layout == "face" else None,
                    phases=weight.astype(jnp.complex128),
                    layout=sum_layout, gemm=pass_gemm, k_unfold_plan=k_unfold_plan,
                    real_weights=True,
                    prepared_active_gemm=pass_active[int(current)],
                    band_range=(band_ranges[int(current)]
                                if sum_layout == "face" and band_ranges is not None else None),
                    right=right, left_is_nmu=pass_left_nmu)

            gf_cached = None
            if cache_gf:
                wf_cache_in = jax.lax.optimization_barrier(
                    jnp.take(wf_stack, jnp.asarray(cached_wf_indices_np), axis=0))

                def _build_gf_one(_, w_f):
                    return None, build_parent(w_f, False).G

                _, gf_cached = jax.lax.scan(_build_gf_one, None, wf_cache_in, unroll=1)
                gf_cached = jax.lax.with_sharding_constraint(gf_cached, g_cache_shard)

            if cache_gf:
                c_cnt, c_a, c_o, c_c, c_odd = jax.lax.optimization_barrier((
                    jnp.asarray(c_cnt_np), jnp.asarray(c_a_np), jnp.asarray(c_o_np),
                    jnp.asarray(c_c_np), jnp.asarray(c_odd_np),
                ))
            if has_uncached:
                u_cnt, u_a, u_o, u_c, u_odd = jax.lax.optimization_barrier((
                    jnp.asarray(u_cnt_np), jnp.asarray(u_a_np), jnp.asarray(u_o_np),
                    jnp.asarray(u_c_np), jnp.asarray(u_odd_np),
                ))
            b_idx_tbl = jax.lax.optimization_barrier(jnp.arange(4, dtype=jnp.int32))

            def _run_b_scan(n_axis: int, accum_fn):
                acc_init = jax.lax.with_sharding_constraint(
                    jnp.zeros((n_out, n_axis, px * R, n_rmu), dtype=jnp.complex128),
                    selected_shard)

                def step_b(acc_b, b_in):
                    acc_b, (b_idx, wu_b) = jax.lax.optimization_barrier((acc_b, b_in))
                    Gu_b = build_parent(wu_b, True).G
                    if cache_gf:
                        def step_c(j, acc):
                            slot, o_idx, c_val, is_odd = jax.lax.optimization_barrier((
                                c_a[b_idx, j], c_o[b_idx, j], c_c[b_idx, j], c_odd[b_idx, j]))
                            Gf_a = jax.lax.with_sharding_constraint(
                                jax.lax.dynamic_index_in_dim(gf_cached, slot, axis=0, keepdims=False),
                                g_shard)
                            return accum_fn(acc, Gf_a, Gu_b, o_idx, c_val, is_odd)

                        acc_b = jax.lax.fori_loop(jnp.int32(0), c_cnt[b_idx], step_c, acc_b)
                    if has_uncached:
                        def step_u(j, acc):
                            a_idx, o_idx, c_val, is_odd = jax.lax.optimization_barrier((
                                u_a[b_idx, j], u_o[b_idx, j], u_c[b_idx, j], u_odd[b_idx, j]))
                            w_f = jax.lax.optimization_barrier(
                                jax.lax.dynamic_index_in_dim(wf_stack, a_idx, axis=0, keepdims=False))
                            Gf_a = build_parent(w_f, False).G
                            return accum_fn(acc, Gf_a, Gu_b, o_idx, c_val, is_odd)

                        acc_b = jax.lax.fori_loop(jnp.int32(0), u_cnt[b_idx], step_u, acc_b)
                    return acc_b, None

                out, _ = jax.lax.scan(step_b, acc_init, (b_idx_tbl, wu_stack), unroll=1)
                return out

            if use_q_store:
                c128_one = jnp.ones((1,), dtype=jnp.complex128)

                def _accum_q(acc, Gf_a, Gu_b, o_idx, c_val, is_odd):
                    sel = kconv(None, Gf_a, Gu_b, c128_one, load=load,
                                rows=unique_q_d, **live)[0]
                    v_q = jnp.take(sel, sel_q_idx_d, axis=0)
                    v_neg_q = jnp.take(sel, neg_q_idx_d, axis=0)
                    even_term = v_q + jnp.conj(v_neg_q)
                    term = jnp.where(is_odd, jnp.conj(v_neg_q) - v_q, even_term) if ordered else even_term
                    delta = term * (c_val * pref).astype(jnp.complex128)
                    return _add_slice(acc, o_idx, delta)

                return jax.lax.with_sharding_constraint(_run_b_scan(nq, _accum_q), selected_shard)

            def _accum_r(acc, Gf_a, Gu_b, o_idx, c_val, _is_odd):
                alpha = jnp.reshape((c_val * pref).astype(jnp.complex128), (1,))
                contrib = kconv(None, Gf_a, Gu_b, alpha, load=load, **live)[0]
                return _add_slice(acc, o_idx, contrib)

            acc_r = _run_b_scan(nk, _accum_r)
            n_even_tot = n_left_sets * n_even
            even_r = (2.0 * jnp.real(acc_r[:n_even_tot])).astype(jnp.complex128)
            combined_r = jnp.concatenate((even_r, acc_r[n_even_tot:]), axis=0) if ordered else even_r
            combined_q = jnp.swapaxes(
                chi_fftn_batch(jnp.swapaxes(combined_r, 0, 1)), 0, 1)
            even_q = jnp.take(combined_q[:n_even_tot], selected_q_d, axis=1)
            if ordered:
                odd_v = combined_q[n_even_tot:]
                odd_q = (jnp.conj(jnp.take(odd_v, gather_q_d, axis=1))
                         - jnp.take(odd_v, reverse_q_d, axis=1))
                out = jnp.concatenate((even_q, odd_q), axis=0)
            else:
                out = even_q
            return jax.lax.with_sharding_constraint(out, selected_shard)

        if stream_pass:
            if len(plan.windows) == 1:
                return carry + eval_window(None)
            w = jax.lax.optimization_barrier(
                jax.lax.dynamic_index_in_dim(_window_table(plan.windows), pass_index, keepdims=False))
            return carry + eval_window((w[0], w[1], w[2]))

        if len(plan.windows) == 1:
            return eval_window(None)

        carry = jax.lax.with_sharding_constraint(
            jnp.zeros((n_out, nq, n_rmu, n_rmu), dtype=jnp.complex128),
            selected_shard)

        def add_window(s, lo, hi, acc):
            out = eval_window((s, lo, hi))

            def local(a, o, s0):
                s0 = jnp.asarray(s0, jnp.int32)
                prev = jax.lax.dynamic_slice_in_dim(a, s0, R, axis=2)
                return jax.lax.dynamic_update_slice_in_dim(a, prev + o, s0, axis=2)

            return jax.shard_map(
                local, mesh=mesh_xy,
                in_specs=(P(None, None, "x", "y"), P(None, None, "x", "y"), P()),
                out_specs=P(None, None, "x", "y"), check_vma=False)(acc, out, s)

        return scan_passes(plan.windows, add_window, carry)

    return _BoundTail(integrate, (arrays,))


def _charge_moment_kernel(
    wfns, meta, *, mesh_xy, q_ids, ordered, band_ranges, stream_pass=False,
    _force_sum_layout=None, even_terms=EVEN_MOMENT_TERMS, n_left_sets: int = 1,
):
    """Cached 8-unique-G charge moment program (raw-parent transport) with axis/face selection."""
    from ffi import ffi_dial_key
    from common.fft_helpers import kconv_backend
    from .w_isdf import _release_evicted_programs
    from ._bank_quadrature import _stream_scratch

    stream_kernels = _rb_attr("_STREAM_KERNELS", _STREAM_KERNELS)
    stream_programs = _rb_attr("_STREAM_PROGRAMS", _STREAM_PROGRAMS)
    scratch_fn = _rb_attr("_stream_scratch", _stream_scratch)

    n_left_sets = int(n_left_sets)
    parent = wfns.green_parent.plan
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    face_shape = (int(parent.n_parent), int(wfns.slices.nb_full),
                  int(meta.mu_basis.n_packed), int(meta.nspinor))
    plan = _charge_moment_passes(wfns, meta, mesh_xy, ordered, n_left_sets * len(even_terms))
    selected_q = tuple(int(q) for q in q_ids)
    nq = len(selected_q)
    native = scratch_fn(wfns, meta, mesh_xy, None, rows=int(plan.rows))
    left_is_nmu = (wfns.green_parent.psi_mun is None)
    try:
        parent_key = weakref.ref(parent)
    except TypeError:
        parent_key = parent
    key = ("charge_moments_8g", mesh_xy, kgrid, face_shape, parent_key,
           wfns.layout, nq, bool(ordered), band_ranges, bool(stream_pass),
           ffi_dial_key(), kconv_backend(mesh_xy, kgrid), int(native), _force_sum_layout,
           left_is_nmu, even_terms, n_left_sets)
    kernel = stream_kernels.get(key)
    if kernel is None:
        def build(sum_layout):
            return _build_charge_moment_kernel(
                mesh_xy, kgrid, face_shape, k_unfold_plan=parent,
                layout=wfns.layout, selected_q=nq, ordered=bool(ordered),
                band_ranges=band_ranges, stream_pass=bool(stream_pass),
                sum_layout=sum_layout, plan=plan, left_is_nmu=left_is_nmu,
                even_terms=even_terms, n_left_sets=n_left_sets)
        initial = _force_sum_layout or "axis"
        kernel = build(initial)
        stream_kernels[key] = kernel
        if isinstance(parent_key, weakref.ReferenceType):
            def _evict_moment(_k=key, _sk=stream_kernels, _sp=stream_programs):
                dead = _sk.pop(_k, None)
                if dead is not None:
                    _sp.pop(dead, None)
            weakref.finalize(parent, _evict_moment)
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        nk_s, nb_s, n_mu_s, ns_s = face_shape
        nb_axis = (max((int(hi) - int(lo) for lo, hi in band_ranges), default=nb_s)
                   if band_ranges else nb_s)
        axis_min_bytes = (
            (2 * 16 * nk_s * nb_axis * n_mu_s * ns_s) // px + int(native)
            if py > 1 else 0)
        stream_programs[kernel] = dict(
            mesh=mesh_xy, build=build, native=int(native),
            axis_min_bytes=axis_min_bytes, force=_force_sum_layout,
            variants={initial: kernel}, last_layout=None)
        _release_evicted_programs()
    gp_mun = wfns.green_parent.psi_nmu if left_is_nmu else wfns.green_parent.psi_mun
    q_tables = _charge_moment_q_tables(kgrid, selected_q, ordered=bool(ordered), mesh_xy=mesh_xy)
    return kernel, (gp_mun, wfns.green_parent.psi_nmu, q_tables), plan


def exact_bare_moments(wfns, meta, *, mesh_xy, q_ids, execute, ordered=False,
                       vertex=None, first_pair_only=False):
    """Compute A0/A1 (and O0/O1 when ordered) of scaled chi=A0/s+A1/s^2."""
    from file_io.tangential_store import charge_representation
    from .w_isdf import _w_solve_pref_scalar
    from ._bank_quadrature import _stream_scratch, response_stream, response_weights, stream_weights

    rw_fn = _rb_attr("response_weights", response_weights)
    sw_fn = _rb_attr("stream_weights", stream_weights)
    rs_fn = _rb_attr("response_stream", response_stream)
    scratch_fn = _rb_attr("_stream_scratch", _stream_scratch)

    energy, f, u, reference, census = rw_fn(wfns, meta)
    ordered = ordered or vertex is not None
    if first_pair_only and not ordered:
        raise ValueError("the first signed moment pair requires an ordered response")
    erel = energy - reference
    pref = _w_solve_pref_scalar(meta)
    n_out = 4 if ordered else 2

    if (not first_pair_only and vertex is None
            and charge_representation(meta) and wfns.green_parent is not None):
        wf_stack = sw_fn(wfns, np.stack([f * erel ** a for a in range(4)]),
                         mesh_xy, dtype=np.float64)
        wu_stack = sw_fn(wfns, np.stack([u * erel ** b for b in range(4)]),
                         mesh_xy, dtype=np.float64)
        from common.collectives import device_put_process_local_cached
        pref_d = device_put_process_local_cached(
            np.asarray(pref, dtype=np.float64), NamedSharding(mesh_xy, P()))
        band_ranges = _moment_band_ranges(f, u)
        kernel, fixed, mom_plan = _charge_moment_kernel(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(q_ids), ordered=ordered,
            band_ranges=band_ranges, stream_pass=False)
        raw = execute(kernel, (*fixed, wf_stack, wu_stack, pref_d),
                      "moment_correlation",
                      runtime_bytes=scratch_fn(
                          wfns, meta, mesh_xy, None, rows=int(mom_plan.rows)))
        return (*(raw[o] for o in range(n_out)), census)

    kernel, fixed = rs_fn(wfns, meta, mesh_xy=mesh_xy,
                          q_ids=q_ids, n_outputs=1, ordered=ordered,
                          vertex=vertex)
    totals = []
    for moment_terms in EVEN_MOMENT_TERMS[:1] if first_pair_only else EVEN_MOMENT_TERMS:
        total = None
        for coefficient, a, b in moment_terms:
            weight_f = sw_fn(wfns, f * erel ** a, mesh_xy)
            weight_u = sw_fn(wfns, -1j * u * erel ** b, mesh_xy)
            args = (jnp.asarray([0.]), jnp.asarray([[1. + 0j]]), *fixed,
                    weight_f.astype(jnp.complex128), weight_u,
                    jnp.asarray(reference))
            raw = execute(kernel, args, "moment_correlation",
                          runtime_bytes=scratch_fn(wfns, meta, mesh_xy, vertex))[:, 0]
            term = (pref * coefficient) * raw
            total = term if total is None else total + term
        totals.append(total)
    if not ordered:
        return (*totals, census)
    for moment_terms in ODD_MOMENT_TERMS[:1] if first_pair_only else ODD_MOMENT_TERMS:
        total = None
        for coefficient, a, b in moment_terms:
            weight_f = sw_fn(wfns, f * erel ** a, mesh_xy)
            weight_u = sw_fn(wfns, u * erel ** b, mesh_xy)
            args = (jnp.asarray([0.]), jnp.asarray([[1. + 0j]]), *fixed,
                    weight_f.astype(jnp.complex128), weight_u.astype(jnp.complex128),
                    jnp.asarray(reference))
            raw = execute(kernel, args, "moment_correlation",
                          runtime_bytes=scratch_fn(wfns, meta, mesh_xy, vertex))[:, 0]
            term = (1j * pref * coefficient) * raw
            total = term if total is None else total + term
        totals.append(total)
    return (*totals, census)


def stored_band_moments(wfns, meta, *, mesh_xy, q_ids, execute, left=None, n_final=None,
                        extra_lefts=None, dft_energy=None):
    """``(1/N_k) sum f_i (E_a - E_i)^kappa`` over ALL stored bands ``a``, kappa = 0..3.

    ``left`` ``(n_k, n)`` replaces the occupations ``f`` on the first ``n`` bands (0 above),
    ``n_final`` the number of final bands.  Optional ``extra_lefts`` evaluates additional
    left-weight sets sharing the same final-band mask in ONE fused compiled pass (reusing
    all 4 heavy ``Gu_b`` empty-band Green functions), returning ``(4 * (1 + len(extra_lefts)),
    nq, mu, mu)``.  ``dft_energy`` ``(n_k, n)`` replaces the energies of the lowest ``n`` bands: those of the
    DFT Hamiltonian, when the sums over ``G`` use others (:mod:`gw.start_levels`).

    The occupied bands are among the final states: this is the stored part of a
    completeness sum (:mod:`gw.band_tail`), which knows no Pauli factor.  Returns faces ``X``
    ``(set * 4 + kappa, nq, mu, mu)`` in the orientation of chi0, so that ``H X H`` is the
    moment between Coulomb-orthonormal fields.  Energies in Ry; time-reversal pairs
    q and -q are averaged.
    """
    from common.collectives import device_put_process_local_cached
    from ._bank_quadrature import _stream_scratch, response_weights, stream_weights
    from .w_isdf import _w_solve_pref_scalar

    energy, f, u, reference, _ = response_weights(wfns, meta)
    if wfns.green_parent is None:
        raise ValueError(
            "GATE band_tail_parent: got: a wavefunction bundle without raw parents; want: the "
            "production charge bundle; why: the stored-band moments use its row-pass kernel; "
            "fix: w_band_tail = false.")
    if dft_energy is not None:
        energy = np.concatenate([dft_energy, energy[:, np.shape(dft_energy)[1]:]], axis=1)
    erel = energy - reference
    stored = np.where(f + u > 0.0, 1.0, 0.0)
    if n_final is not None:
        stored = np.broadcast_to((np.arange(energy.shape[1]) < int(n_final)) * 1.0, energy.shape)

    def _left_full(arr):
        if arr is None:
            return f
        out = np.zeros_like(f)
        out[:, : arr.shape[1]] = arr
        return out

    left_sets = [_left_full(left)]
    if extra_lefts:
        left_sets.extend(_left_full(arr) for arr in extra_lefts)
    n_left_sets = len(left_sets)
    f_union = left_sets[0] if n_left_sets == 1 else np.max(np.abs(np.stack(left_sets, axis=0)), axis=0)
    wf_np = np.concatenate(
        [np.stack([lf * erel ** a for a in range(4)], axis=0) for lf in left_sets],
        axis=0,
    )
    wf_stack = stream_weights(wfns, wf_np, mesh_xy, dtype=np.float64)
    wu_stack = stream_weights(wfns, np.stack([stored * erel ** b for b in range(4)]),
                              mesh_xy, dtype=np.float64)
    # The Dyson prefactor turns the kernel's sum into 2 g_s / N_k times it; drop 2 g_s.
    g_s = 2.0 / (max(1, int(getattr(meta, "nspin", 1))) * max(1, int(meta.nspinor_wfnfile)))
    pref = device_put_process_local_cached(
        np.asarray(_w_solve_pref_scalar(meta) / (2.0 * g_s), dtype=np.float64),
        NamedSharding(mesh_xy, P()))
    kernel, fixed, plan = _charge_moment_kernel(
        wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(q_ids), ordered=False,
        band_ranges=_moment_band_ranges(f_union, stored), stream_pass=False,
        even_terms=CLOSURE_MOMENT_TERMS, n_left_sets=n_left_sets)
    raw = execute(kernel, (*fixed, wf_stack, wu_stack, pref), "moment_correlation",
                  runtime_bytes=_stream_scratch(wfns, meta, mesh_xy, None, rows=int(plan.rows)))
    return raw


#: Separate sums of products of two weights: four real ones, or the real and imaginary parts of two
#: complex ones, whose own parts are neighbours in the stacks.
_REAL_PRODUCTS = tuple(((1., n, n),) for n in range(4))
_COMPLEX_PRODUCTS = tuple(terms for n in (0, 2) for terms in (
    ((1., n, n), (-1., n + 1, n + 1)), ((1., n, n + 1), (1., n + 1, n))))


def stored_band_products(wfns, meta, left, right, *, waves: bool, mesh_xy, q_ids, execute):
    """``(1/N_k) sum_ia left[i] right[a] rho_ai rho_ai^+`` for a few pairs of weights: ``(4, nq, mu, mu)``.

    ``left`` and ``right`` ``(4, n_k, n)`` are host weights of the lowest ``n`` bands: four pairs, or with
    ``waves`` two pairs of complex ones, real and imaginary parts in turn, and so are the results.  Same
    kernel, orientation and average over q and -q as :func:`stored_band_moments`.
    """
    from common.collectives import device_put_process_local_cached
    from ._bank_quadrature import _stream_scratch, response_weights, stream_weights
    from .w_isdf import _w_solve_pref_scalar
    more = response_weights(wfns, meta)[0].shape[1] - np.shape(left)[2]
    left, right = (np.pad(np.asarray(w, np.float64), ((0, 0), (0, 0), (0, more))) for w in (left, right))
    g_s = 2.0 / (max(1, int(getattr(meta, "nspin", 1))) * max(1, int(meta.nspinor_wfnfile)))
    pref = device_put_process_local_cached(
        np.asarray(_w_solve_pref_scalar(meta) / (2.0 * g_s), dtype=np.float64),
        NamedSharding(mesh_xy, P()))
    kernel, fixed, plan = _charge_moment_kernel(
        wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(q_ids), ordered=False, stream_pass=False,
        band_ranges=_moment_band_ranges(np.abs(left).max(axis=0), np.abs(right).max(axis=0)),
        even_terms=_COMPLEX_PRODUCTS if waves else _REAL_PRODUCTS)
    return execute(kernel, (*fixed, stream_weights(wfns, left, mesh_xy, dtype=np.float64),
                            stream_weights(wfns, right, mesh_xy, dtype=np.float64), pref),
                   "moment_correlation",
                   runtime_bytes=_stream_scratch(wfns, meta, mesh_xy, None, rows=int(plan.rows)))


def _odd_moment_ratios(M0, M1, M2, M3):
    norm = lambda a: ordered_norm(a, axis=(-2, -1))
    return jnp.stack([2 * norm(M0) / norm(M1), 2 * norm(M2) / norm(M3)], axis=-1)


@lru_cache(maxsize=8)
def _anti_hermitian_ratios(mesh_xy):
    """Per-parent max|A - A^H| / max|A| of face-tiled [b, n, n] stacks, replicated."""
    from common.collectives import transpose_xy

    def ratio(a):
        defect = jnp.max(jnp.abs(a - jnp.conj(transpose_xy(a, mesh_xy))), axis=(-2, -1))
        scale = jnp.max(jnp.abs(a), axis=(-2, -1))
        return jnp.where(scale > 0, defect / jnp.where(scale > 0, scale, 1), 0)

    def anti_hermitian_ratios(*stacks):
        return jnp.stack([ratio(a) for a in stacks])

    return jax.jit(anti_hermitian_ratios, out_shardings=NamedSharding(mesh_xy, P()))


def _bank_strict_diagnostics(config) -> bool:
    """True when extra per-batch GPU->host sync bank diagnostics are explicitly enabled."""
    from runtime import debug_print_enabled
    debug = getattr(config, "debug", None)
    return bool(
        debug_print_enabled()
        or getattr(debug, "sigma_freq_debug_output", False)
        or getattr(debug, "tangential_tr_odd_census", False)
        or getattr(debug, "bank_strict_diagnostics", False)
    )


def _check_bare_hermitian(mesh_xy, q0, receipt, **moments):
    """GATE response_moment_hermiticity on one q batch's even bare moments."""
    from distrib_la import roundoff_tol
    ratios = np.asarray(_run_priced(_anti_hermitian_ratios(mesh_xy), *moments.values(),
                                    label="bare moment Hermiticity check"), dtype=np.float64)
    receipt["bare_anti_hermitian_max"] = max(float(np.nanmax(ratios, initial=0.0)),
                                             receipt.get("bare_anti_hermitian_max", 0.0))
    tol = roundoff_tol(next(iter(moments.values())).shape[-1])
    bad = ~(ratios <= tol)
    if bad.any():
        f, i = (int(v) for v in np.argwhere(bad)[0])
        raise ValueError(
            f"GATE response_moment_hermiticity: got: bare moment {list(moments)[f]} of q parent "
            f"{q0 + i} has max|A-A^H|/max|A| = {ratios[f, i]:.3e} ({int(bad.sum())} of {bad.size} "
            f"(moment, parent) rows above {tol:.1e}); want: <= {tol:.1e}, distrib_la.roundoff_tol "
            "(GPU streams give <= 4e-16); why: the exact moments are Hermitian and the constructor "
            "reads M1's Hermitian part, so an anti-Hermitian input would be dropped unseen")


def _record_odd_moments(q0, M0, M1, M2, M3, receipt):
    """Record a q batch's band-truncation diagnostic ||m0||/||M1||, ||m2||/||M3||."""
    ratios = np.asarray(_odd_moment_ratios(M0, M1, M2, M3), dtype=np.float64)
    rows = [dict(q_parent=int(q0 + i), m0_over_M1_fro=float(r[0]), m2_over_M3_fro=float(r[1]))
            for i, r in enumerate(ratios)]
    receipt.setdefault("odd_moments", []).extend(rows)


@contextmanager
def _moment_phase(receipt, name):
    """One stage of a moment batch: a timing section, its wall summed in ``receipt["seconds"]``."""
    started = time.monotonic()
    with timing.section("bank.moment_" + name):
        yield
    receipt["seconds"][name] = receipt["seconds"].get(name, 0.0) + time.monotonic() - started


@lru_cache(maxsize=8)
def _moment_batch_major(mesh_xy, n_out, width, n_batch):
    """Pass carry ``[n_out, q, m, n]`` -> ``[n_batch * n_out, width, m, n]``, batch-major."""
    spec = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def order(carry):
        pad = n_batch * width - carry.shape[1]
        carry = jnp.pad(carry, ((0, 0), (0, pad), (0, 0), (0, 0)))
        carry = carry.reshape((n_out, n_batch, width) + carry.shape[2:])
        return jnp.swapaxes(carry, 0, 1).reshape((n_batch * n_out, width) + carry.shape[3:])
    return jax.jit(order, out_shardings=spec)


def _run_priced(program, *args, label):
    """Run ``program`` as the executable it books in the open section."""
    from lxkit import memory
    from runtime.aot_memory import compiled_new_bytes
    from gw.tangential_execution import compiled_for
    executable = compiled_for(program, args)
    memory.book(memory.priced(compiled_new_bytes(executable), f"{label} (compiled)", increment=True))
    return executable(*args)


@lru_cache(maxsize=8)
def _moment_batch_split(mesh_xy, n_out, rows):
    """One q batch's bank run ``[n_out, width, m, n]`` -> its ``n_out`` totals ``[rows, m, n]``."""
    face = NamedSharding(mesh_xy, P(None, "x", "y"))

    def split_batch(run):
        return tuple(run[o, :rows] for o in range(n_out))
    return jax.jit(split_batch, out_shardings=(face,) * n_out)


class _DirectMomentCarrier:
    """In-device carry of exact moments from the shared direct-stream executable."""

    def __init__(self, carry, n_total, nq):
        self.carry = carry
        self.n_total = int(n_total)
        self.nq = int(nq)
        self.seconds = {}

    def take_batch(self, q0, q1):
        member_rows_cls = _rb_attr("_MemberRows")
        rows = np.arange(int(q0), int(q1), dtype=np.int64)
        view = member_rows_cls(self.carry, 0)
        totals = tuple(view[o, rows] for o in range(self.n_total))
        if int(q1) >= self.nq:
            self.carry = None
        return totals

    def release(self, *, suppress_error: bool = False):
        self.carry = None


def _batch_totals(run, finish, split):
    """A q batch's totals from its read run."""
    canonical = run if finish is None else _run_priced(finish, run, label="moment canonical order")
    return _run_priced(split, canonical, label="moment correlations")


def ordered_moments(steps, execute, h, a0, a1, o0, o1, *, support=None):
    """M0..M3 of an ordered charge bank from its scaled totals."""
    if support is None:
        return execute(steps.fused, (h, a0, a1, o0, o1), "moment_dyson")
    x0 = execute(steps.term, (h, o0), "moment_dyson")
    x1 = execute(steps.term, (h, a0), "moment_dyson")
    support(x0, x1)
    return execute(steps.tail, (h, x0, x1, o1, a1), "moment_dyson")


def streamed_moment_totals(wfns, meta, *, mesh_xy, qids, width, execute, ordered, receipt, root,
                           vertex=None, stage_plan: _stage_plan_mod.StagePlan | None = None,
                           host_reserved: int = 0):
    """Every parent's exact-moment totals from one pass of the row-pass engine, or ``None``."""
    from common.collectives import device_put_process_local
    from common.gpu_utils import host_bytes_per_process
    from file_io.slab_io import StreamedBank
    from lxkit import memory
    from .w_isdf import _w_solve_pref_scalar
    from ._bank_quadrature import (
        _direct_placed, _group_zeros, _passes_ahead, _stream_scratch,
        response_stream, response_weights, stream_segments, stream_weights,
    )

    rw_fn = _rb_attr("response_weights", response_weights)
    scratch_fn = _rb_attr("_stream_scratch", _stream_scratch)
    sw_fn = _rb_attr("stream_weights", stream_weights)
    rs_fn = _rb_attr("response_stream", response_stream)
    seg_fn = _rb_attr("stream_segments", stream_segments)
    dp_fn = _rb_attr("_direct_placed", _direct_placed)
    gz_fn = _rb_attr("_group_zeros", _group_zeros)
    pa_fn = _rb_attr("_passes_ahead", _passes_ahead)
    reserve_fn = _rb_attr("_reserve")
    cmk_fn = _rb_attr("_charge_moment_kernel", _charge_moment_kernel)

    energy, f, u, reference, _ = rw_fn(wfns, meta)
    erel, pref = energy - reference, _w_solve_pref_scalar(meta)
    totals = ([(terms, -1j) for terms in EVEN_MOMENT_TERMS]
              + ([(terms, 1.) for terms in ODD_MOMENT_TERMS] if ordered else []))
    n_out, nq = len(totals), len(qids)
    n_batch = -(-nq // int(width))
    n_nodes = sum(len(terms) for terms, _ in totals)
    ledger = meta.tangential_capacity
    scratch = scratch_fn(wfns, meta, mesh_xy, vertex)
    cached = getattr(meta, "_last_direct_stream", None)
    can_reuse = (cached is not None and not cached["streamed"]
                 and cached["vertex"] is vertex and cached["ordered"] == ordered
                 and cached["q_ids"] == tuple(qids))
    n_dim_reuse = int(meta.mu_basis.n_packed) if vertex is None else int(vertex.n)
    face_b_reuse = 16 * n_dim_reuse * n_dim_reuse // max(1, int(mesh_xy.size))
    per_q_reuse = (3 if vertex is None else 4) * n_out + 4
    reuse_batch_overhead = (
        0 if n_batch == 1
        else (per_q_reuse * int(width) + 16) * face_b_reuse
    )

    def _run_device_reuse(carry_bytes, run_fn, *, passes_count, extra=None):
        live = ledger.live_stages
        carries, _ = reserve_fn(meta, "moment_pass_carry", 0, carry_bytes, book=False)
        ledger.live_stages = live + (carries,)
        memory.book(memory.priced(carry_bytes, "moment direct device carry", increment=True))
        carry = run_fn()
        ledger.live_stages = live
        receipt["correlation_count"] += n_nodes
        receipt["moment_stream"] = dict(
            residence="device_reuse", passes=passes_count, nodes=n_nodes,
            q_batches=int(n_batch), width=int(width), **(extra or {}))
        return _DirectMomentCarrier(carry, n_out, nq), None

    def _run_streamed_bank(seg_list, tile_shape, common, tail, pass_builder, *, finish,
                           extra=None, scratch_bytes=None):
        eff_scratch = scratch if scratch_bytes is None else int(scratch_bytes)
        from common.collectives import disk_q_spill_policy, tier_pin_policy
        nbytes = n_batch * n_out * 16 * int(width) * sum(r * c for r, c, _ in seg_list)
        disk_pol = disk_q_spill_policy()
        tpin = tier_pin_policy()
        hr = max(0, int(host_reserved))
        host_cap = max(0, (int(host_bytes_per_process()) - hr) // 2)
        if jax.default_backend() == "cpu":
            try:
                cpu_room = (
                    int(stage_plan.entry_room_bytes)
                    if (stage_plan is not None and getattr(stage_plan, "entry_room_bytes", None) is not None)
                    else int(memory.room())
                )
                host_cap = min(host_cap, max(0, (cpu_room - hr) // 2))
            except KeyError:
                pass
        if disk_pol == "on":
            bank_kind = "file"
        elif tpin in ("gpu", "host") or disk_pol == "off":
            bank_kind = "host"
        else:
            bank_kind = "file" if nbytes > host_cap else "host"
        bank = StreamedBank(
            mesh_xy, root=root, label="moments",
            kind=bank_kind,
            n_out=n_batch * n_out, q=int(width), segments=seg_list, tile=tile_shape)
        if not bank.fits:
            return None
        try:
            order = _moment_batch_major(mesh_xy, n_out, int(width), n_batch)
            outputs = [(r, r) for r in range(n_batch * n_out)]
            live = ledger.live_stages
            in_flight = (bank.in_flight * 2 * n_batch * int(width) * n_out * 16
                         * max(r * c for r, c, _ in seg_list))
            carries, _ = reserve_fn(meta, "moment_pass_carry", 0, in_flight, book=False)
            ledger.live_stages = live + (carries,)
            memory.book(memory.priced(
                in_flight, "moment passes in flight (carry and its batch-major copy)",
                increment=True))
            passes = pa_fn(
                bank.shapes, (n_out, nq), mesh_xy, common, tail, pass_builder,
                stage_plan=stage_plan,
            )
            from common.collectives import device_put_process_local_cached
            rep0 = NamedSharding(mesh_xy, P())
            for p, (k_p, fix_p, shape) in enumerate(passes):
                carry = gz_fn(mesh_xy, shape)
                p_d = device_put_process_local_cached(np.int32(p), rep0)
                carry = execute(k_p, common + tuple(fix_p) + tail + (carry, p_d),
                                "moment_correlation", runtime_bytes=eff_scratch)
                bank.put(p, order(carry), outputs)
                del carry
            bank.commit()
            ledger.live_stages = live
        except BaseException:
            bank.release(suppress_error=True)
            raise
        receipt["correlation_count"] += n_nodes
        receipt["moment_stream"] = dict(
            bank.receipt(), passes=len(bank.shapes), nodes=n_nodes,
            q_batches=n_batch, width=int(width), **(extra or {}))
        return bank, finish

    if can_reuse and cached["n_outputs"] >= n_out:
        import minimax
        cap = minimax.RESPONSE_NODE_CAPACITY
        mom_ranges = _effective_moment_band_ranges(f, u, erel)
        cbr = cached["band_ranges"]
        n_dim = int(meta.mu_basis.n_packed) if vertex is None else int(vertex.n)
        carry_bytes = cached["n_outputs"] * nq * (16 * n_dim * n_dim // mesh_xy.size)
        if (n_nodes <= cap and mom_ranges is not None
                and (cbr is None or all(a >= c and b <= d for (a, b), (c, d) in zip(mom_ranges, cbr)))
                and carry_bytes + reuse_batch_overhead <= ledger.room_bytes_per_rank(ledger.live_stages)):
            weights = np.zeros((2, cached["n_outputs"], cap), np.complex128)
            poly = np.zeros((2, 4, cap), np.complex128)
            idx = 0
            for o, (terms, scale) in enumerate(totals):
                for c, a, b in terms:
                    poly[0, a, idx] = 1.0
                    poly[1, b, idx] = -1j if scale == -1j else 1.0
                    weights[0, o, idx] = scale * pref * c
                    weights[1, o, idx] = -scale * pref * c
                    idx += 1
            times_d, weights_d, refs_d, poly_d = dp_fn(
                mesh_xy, np.zeros(cap, np.complex128), weights,
                np.asarray([reference, reference], np.float64), poly)
            tail = (sw_fn(wfns, f, mesh_xy, dtype=np.float64),
                    sw_fn(wfns, u, mesh_xy, dtype=np.float64), refs_d, poly_d)
            kernel, fixed = rs_fn(
                wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), n_outputs=cached["n_outputs"],
                pair_mode="direct", bank_carry=True, ordered=ordered, vertex=vertex,
                band_ranges=cbr, node_poly=True)
            return _run_device_reuse(
                carry_bytes,
                lambda: execute(kernel, (times_d, weights_d) + tuple(fixed) + tail
                                + (gz_fn(mesh_xy, (cached["n_outputs"], nq, n_dim, n_dim)),),
                                "moment_correlation", runtime_bytes=scratch),
                passes_count=1)

    if vertex is None:
        from common.collectives import device_put_process_local_cached
        from file_io.tangential_store import charge_representation
        from .subtile_stream import segment_blocks
        if not charge_representation(meta) or wfns.green_parent is None:
            return None
        plan = _charge_moment_passes(wfns, meta, mesh_xy, ordered)
        if plan is None:
            return None
        mom_scratch = scratch_fn(wfns, meta, mesh_xy, None, rows=int(plan.rows))
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        n_dim = int(meta.mu_basis.n_packed)
        band_ranges = _moment_band_ranges(f, u)
        tail = (
            sw_fn(wfns, np.stack([f * erel ** a for a in range(4)]), mesh_xy, dtype=np.float64),
            sw_fn(wfns, np.stack([u * erel ** b for b in range(4)]), mesh_xy, dtype=np.float64),
            device_put_process_local_cached(np.asarray(pref, np.float64), NamedSharding(mesh_xy, P())),
        )
        if can_reuse:
            carry_bytes = n_out * nq * (16 * n_dim * n_dim // mesh_xy.size)
            if carry_bytes + reuse_batch_overhead <= ledger.room_bytes_per_rank(ledger.live_stages):
                kernel, fixed, _ = cmk_fn(
                    wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), ordered=ordered,
                    band_ranges=band_ranges, stream_pass=False)
                return _run_device_reuse(
                    carry_bytes,
                    lambda: execute(kernel, (*fixed, *tail), "moment_correlation", runtime_bytes=mom_scratch),
                    passes_count=len(plan.passes), extra=dict(unique_greens=8))
        seg_list = tuple(segment_blocks(plan, p, n_dim // py)[1:] for p in range(len(plan.passes)))
        kernel, fixed, _ = cmk_fn(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), ordered=ordered,
            band_ranges=band_ranges, stream_pass=True)
        return _run_streamed_bank(
            seg_list, (n_dim // px, n_dim // py), (), tail,
            lambda _p: (kernel, fixed), finish=None, extra=dict(unique_greens=8),
            scratch_bytes=mom_scratch)

    segments = seg_fn(wfns, meta, mesh_xy, len(qids), vertex)
    if segments is None:
        return None

    lower, upper, columns = [], [], []
    for o, (terms, scale) in enumerate(totals):
        for c, a, b in terms:
            lower.append(f * erel ** a)
            upper.append((-1j if scale == -1j else 1.) * u * erel ** b)
            column = np.zeros((2, len(totals)), np.complex128)
            column[:, o] = scale * pref * c * np.asarray([1., -1.])
            columns.append(column)
    rep1, rep0 = NamedSharding(mesh_xy, P(None)), NamedSharding(mesh_xy, P())
    common = (device_put_process_local(np.zeros(n_nodes, np.complex128), rep1),
              device_put_process_local(np.ascontiguousarray(np.stack(columns, axis=-1)), rep0))
    tail = (sw_fn(wfns, np.stack(lower), mesh_xy, dtype=np.complex128),
            sw_fn(wfns, np.stack(upper), mesh_xy, dtype=np.complex128),
            device_put_process_local(np.asarray([reference, reference], np.float64), rep0))
    return _run_streamed_bank(
        segments[0], segments[1], common, tail,
        lambda p: rs_fn(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), n_outputs=n_out, pair_mode="direct",
            bank_carry=True, ordered=ordered, vertex=vertex, stream_pass=p),
        finish=segments[2])


def compute_moment_bank(wfns, meta, config, *, mesh_xy, sym, bank_io,
                        vertex=None, contact=None, direct_head=None):
    """Stage B: six exact correlations, physical recurrence, scratch write."""
    from file_io.tangential_store import write_tangential_bank
    from ._bank_coulomb import _coulomb_batch, coulomb_is_real
    from ._bank_quadrature import _parent_layer, parent_span, response_weights

    rw_fn = _rb_attr("response_weights", response_weights)
    ctx_fn = _rb_attr("_bank_context")
    rcpt_fn = _rb_attr("_receipt")
    exec_fn = _rb_attr("_bank_execution")
    alg_fn = _rb_attr("response_algebra")
    ps_fn = _rb_attr("parent_span", parent_span)
    pl_fn = _rb_attr("_parent_layer", _parent_layer)
    smt_fn = _rb_attr("streamed_moment_totals", streamed_moment_totals)
    cb_fn = _rb_attr("_coulomb_batch", _coulomb_batch)
    ebm_fn = _rb_attr("exact_bare_moments", exact_bare_moments)
    bt_fn = _rb_attr("_batch_totals", _batch_totals)
    mbs_fn = _rb_attr("_moment_batch_split", _moment_batch_split)
    fin_fn = _rb_attr("_finish_receipt")
    res_fn = _rb_attr("_reserve")
    qsl_fn = _rb_attr("_q_span_slice")

    state = rw_fn(wfns, meta)
    header, qids, census = ctx_fn(wfns, meta, sym, bank_io, mesh_xy, census=state[-1])
    receipt = rcpt_fn("moments", census, bank_io)
    if not bool(sym.trs_allowed):
        receipt["ordered"] = True
    _moment_stage_plan = _stage_plan_mod.plan_stage_memory(
        "response_bank.moment_bank", mesh_xy=mesh_xy, host_budget_override=0,
    )
    execute = exec_fn(
        meta, mesh_xy, receipt, config,
        photon=vertex is not None, stage_plan=_moment_stage_plan,
    )
    ledger = meta.tangential_capacity
    ambient = ledger.live_stages
    started = time.monotonic()
    n = meta.mu_basis.n_packed if vertex is None else vertex.n
    face_bytes = 16 * n ** 2 // mesh_xy.size
    ordered = vertex is not None or not bool(sym.trs_allowed)
    _, _, moments, receipt["algebra"] = alg_fn(
        meta, config, mesh_xy=mesh_xy, n=n, parents=len(qids), ordered=ordered, photon=vertex is not None,
        real_root=vertex is None and coulomb_is_real(bank_io.get("coulomb"), len(qids), mesh_xy))
    support_policy = (header["recipe"].get("tail_compression") or {}).get("physical_support")
    if support_policy is not None:
        from .tangential_ordered_support import POLICY, bounds, norm_program, transition_span
        if support_policy != POLICY or not ordered or vertex is not None:
            raise ValueError("ordered_optical support policy requires ordered scalar charge moments")
        energy, occ = state[:2]
        n_band = census["band_stop"] - census["band_start"]
        gap = transition_span(energy[:, :n_band], occ[:, :n_band])
        support_rows = {}
        receipt["physical_support"] = dict(policy=POLICY, rows=support_rows)
    del state

    def record_support(x0, x1):
        norm = np.asarray(execute(norm_program(mesh_xy), (x0, x1), "support_norm"))
        ids = qids[q0:q1]
        for q, (a, b), upper in zip(ids, norm, bounds(gap, norm), strict=True):
            support_rows[str(int(q))] = dict(transfer_ry=gap, bare_0_upper_ry=float(a),
                                             bare_1_upper_ry2=float(b), upper_ry=float(upper))

    n_total = 4 if ordered else 2
    streamed = finish = None
    streamed_per_q = (3 if vertex is None else 4) * n_total + 4
    moment_room = int(ledger.room_bytes_per_rank(ambient))
    moment_width = lambda per_q: ps_fn(
        len(qids), layer=pl_fn(receipt, mesh_xy),
        parent_bytes=per_q * face_bytes, fixed_bytes=16 * face_bytes,
        room_bytes=moment_room,
    )
    if not np.asarray(header["moment_written"]).any():
        qwidth = moment_width(streamed_per_q)
        _planned_hb_fn = _rb_attr("_planned_host_bank_bytes")
        _mom_host_reserved = (
            int(_planned_hb_fn(bank_io, meta, ordered=ordered, nq=len(qids), mesh_xy=mesh_xy, vertex=vertex))
            if callable(_planned_hb_fn) else 0
        )
        with timing.section("bank.moment_stream"):
            stream_started = time.monotonic()
            _smt_kw = dict(
                mesh_xy=mesh_xy, qids=qids, width=qwidth, execute=execute,
                ordered=ordered, receipt=receipt, root=bank_io["root"],
                vertex=vertex, stage_plan=_moment_stage_plan,
            )
            if smt_fn is streamed_moment_totals:
                _smt_kw["host_reserved"] = _mom_host_reserved
            streamed = smt_fn(wfns, meta, **_smt_kw)
            if streamed is not None:
                streamed, finish = streamed
            receipt["seconds"]["moment_stream"] = time.monotonic() - stream_started
    try:
        per_q = streamed_per_q if streamed is not None else (12 if ordered else 8)
        if streamed is None:
            qwidth = moment_width(per_q)
        receipt["q_width"] = int(qwidth)
        receipt["q_batches"] = [[q0, min(q0 + qwidth, len(qids))] for q0 in range(0, len(qids), qwidth)]
        direct_moments = isinstance(streamed, _DirectMomentCarrier)
        runs = (None if streamed is None or direct_moments else streamed.reader(
            [(j * n_total, (j + 1) * n_total) for j in range(len(receipt["q_batches"]))],
            run=partial(_run_priced, label="moment correlations")))
        q_batches = receipt["q_batches"]
        with (closing(runs) if runs is not None else nullcontext()), timing.section("bank.moment_batches"):
            moment_prog = None
            if q_batches:
                moment_prog = LoopProgress(
                    len(q_batches),
                    title="response moments M1/M3",
                    item_name="q-batch",
                    max_updates=min(len(q_batches), 10),
                    quiet_single=True,
                )
                moment_prog.start()
            _moment_coulomb_plan = (
                _moment_stage_plan
                if (
                    "photon_v" not in bank_io
                    and (not np.asarray(header["moment_written"]).all() or support_policy is not None)
                )
                else None
            )
            for q0 in range(0, len(qids), qwidth):
                q1 = min(q0 + qwidth, len(qids))
                ledger.live_stages = ambient
                # The batch's own matrices; the programs of the algebra price themselves beside them.
                name, _ = res_fn(meta, "bank_outputs_moments", per_q * (q1 - q0) * face_bytes, book=False)
                ledger.live_stages = ambient + (name,)
                complete = np.asarray(header["moment_written"])[q0:q1].all()
                if complete and support_policy is not None:
                    with _moment_phase(receipt, "support_recovery"):
                        _cache_inv_m = (
                            "photon_v" not in bank_io
                            and ((q0 == 0 and q1 == len(qids)) or (q1 - q0) < int(mesh_xy.size))
                        )
                        h, _, _ = cb_fn(
                            meta, config, bank_io, mesh_xy, (q0, q1), execute,
                            need_inv=False, cache_inv=_cache_inv_m, wfns=wfns,
                            stage_plan=_moment_coulomb_plan,
                        )
                        a0, o0, _ = ebm_fn(wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids[q0:q1]),
                                           execute=execute, ordered=True, first_pair_only=True)
                        record_support(execute(moments.term, (h, o0), "moment_dyson"),
                                       execute(moments.term, (h, a0), "moment_dyson"))
                        del h, o0, a0
                        receipt["correlation_count"] += 3
                if not complete:
                    with _moment_phase(receipt, "coulomb"):
                        _cache_inv_m = (
                            "photon_v" not in bank_io
                            and ((q0 == 0 and q1 == len(qids)) or (q1 - q0) < int(mesh_xy.size))
                        )
                        h, hi, ranks = cb_fn(
                            meta, config, bank_io, mesh_xy, (q0, q1), execute,
                            need_inv=False, cache_inv=_cache_inv_m, wfns=wfns,
                            stage_plan=_moment_coulomb_plan,
                        )
                        del hi
                    with _moment_phase(receipt, "correlations"):
                        if direct_moments:
                            totals = streamed.take_batch(q0, q1)
                            a0, a1, o0, o1 = totals if ordered else (*totals, None, None)
                            del totals
                        elif runs is not None:
                            run = next(runs)
                            totals = bt_fn(run, finish, mbs_fn(mesh_xy, n_total, q1 - q0))
                            del run
                            a0, a1, o0, o1 = totals if ordered else (*totals, None, None)
                            del totals
                        elif ordered:
                            a0, a1, o0, o1, _ = ebm_fn(wfns, meta, mesh_xy=mesh_xy,
                                q_ids=tuple(qids[q0:q1]), execute=execute, ordered=True, vertex=vertex)
                        else:
                            a0, a1, _ = ebm_fn(wfns, meta, mesh_xy=mesh_xy,
                                               q_ids=tuple(qids[q0:q1]), execute=execute)
                        timing.stage_wait((a0, a1) + ((o0, o1) if ordered else ()))
                    if _bank_strict_diagnostics(config):
                        with _moment_phase(receipt, "diagnostics"):
                            _check_bare_hermitian(mesh_xy, q0, receipt, A0=a0, A1=a1)
                    operands = (h, a0, a1, o0, o1) if ordered else (h, a0, a1)
                    with _moment_phase(receipt, "dyson"):
                        result = (ordered_moments(moments, execute, *operands,
                                                  support=record_support if support_policy is not None else None)
                                  if ordered and vertex is None
                                  else execute(moments, operands + (() if vertex is None else (contact,)),
                                               "moment_dyson"))
                        timing.stage_wait(result)
                    names = (("constant", "M0", "M1", "M2", "M3") if vertex is not None else
                             (("M0", "M1", "M2", "M3") if ordered else ("M1", "M3")))
                    values = dict(zip(names, result))
                    if direct_head is not None and q0 == 0:
                        if int(qids[0]) != 0:
                            raise ValueError("GATE photon_direct_gamma_parent: Gamma is not the first q parent")
                        from .photon_direct_head import add_direct_gamma_field
                        for name, coefficient in (("constant", direct_head["constant"]),
                                *((f"M{i}", direct_head["moments"][i]) for i in range(4))):
                            values[name] = add_direct_gamma_field(values[name], coefficient,
                                gamma_vectors=direct_head["gamma_vectors"],
                                layout=bank_io["photon_layout"], mesh=mesh_xy)
                    if ordered and _bank_strict_diagnostics(config):
                        with _moment_phase(receipt, "diagnostics"):
                            _record_odd_moments(q0, *(values[name] for name in ("M0", "M1", "M2", "M3")),
                                                receipt)
                    marked = np.asarray(header["moment_written"], bool)[q0:q1]
                    edges = np.r_[0, 1 + np.flatnonzero(np.any(marked[1:] != marked[:-1], axis=1)), q1 - q0]
                    fields = ("M1", "M3", "M0", "M2", "constant")[:marked.shape[1]]
                    for lo, hi in zip(edges[:-1], edges[1:]):
                        if marked[lo].all():
                            continue
                        span = (int(q0 + lo), int(q0 + hi))
                        full_q = (int(lo) == 0 and int(hi) == int(q1 - q0))
                        io_started = time.monotonic()
                        header = write_tangential_bank(bank_io["path"], q_span=span,
                            **{name: (values[name] if full_q else qsl_fn(values[name], int(lo), int(hi), mesh_xy))
                               for i, name in enumerate(fields) if not marked[lo, i]},
                            meta=meta, expected_identity=bank_io["identity"], mesh_xy=mesh_xy)
                        receipt["seconds"]["io"] = receipt["seconds"].get("io", 0.) + time.monotonic() - io_started
                        receipt["batches"].append(dict(q_span=span, support_ranks=ranks[lo:hi]))
                    del h, a0, a1, operands, result, values
                    if ordered:
                        del o0, o1
                    if runs is None and not direct_moments:
                        receipt["correlation_count"] += 10 if ordered else 6
                if moment_prog is not None:
                    moment_prog.step()
            if moment_prog is not None:
                moment_prog.finish()
        if streamed is not None:
            for key, value in streamed.seconds.items():
                receipt["seconds"]["moment_stream_" + key] = value
            streamed.release()
            streamed = None
    finally:
        if streamed is not None:
            streamed.release(suppress_error=True)
    ledger.live_stages = ambient
    receipt["completion"] = bool(np.asarray(header["moment_written"]).all())
    return fin_fn(receipt, meta, header, started)
