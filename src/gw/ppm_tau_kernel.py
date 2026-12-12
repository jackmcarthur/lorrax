"""Shared device tau kernel for dynamic Sigma.

The single-tau integrand kernel plus its cache/AOT machinery:

    σ^τ_nmk(τ) = project[ FFT[ G(τ) · W(τ) / √N_k ] ]
    G(τ)       = diag[ e^{-i(E_A - E_ref_A)·τ} ] · mask_A           (A = val or cond)
    W(τ)       = Σ_pμν B_pq · e^{-i(Ω_pq - E_ref_B)·τ} · selector_p

This is the Σ_PPM file where SPMD / sharding / HLO expertise is required —
the deferred scan / collective-flush notes live here.  The projection tail
itself (the two-stage psum_scatter band reshard, its axis-order/stacking/
de-promotion levers and the gated MKL-GEMM FFI body) is SUBSUMED by the
shared primitive ``common.contract_bands.contract_bands_block_reshard``
(owner directive 2026-07-28) — this module keeps only the Σ-specific
channel algebra and the kernel plumbing around it.

The module-level kernel caches are co-located with the factories that read
them. :func:`_sigma_subtile_kernel` owns the bounded scalar spatial
contraction; :func:`get_shared_sigma_tau_kernel` is the resident pole
route's τ body, and a tangential model's W synthesis rides the same
``sigma_kij`` through ``gw.mpa.sigma.SynthesisTau``.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import dataclasses

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from common.jax_compile_cache import ensure_jax_compile_cache
from common.log import get_logger

log = get_logger(__name__)



_sigma_kij_kernel_cache: dict[tuple[object, ...], Callable[..., jax.Array]] = {}


_sigma_shared_tau_kernel_cache: dict[Callable, Callable] = {}

#: The Σ Green kconv call's placed load tables per (mesh, parent plan); bounded.
#: Plans are run objects, stable across SC maps, so a run places them once.
_SIGMA_KCONV_TABLES: dict = {}


def sigma_kconv_tables(mesh_xy: Mesh, k_unfold_plan):
    """The mode-7 Green kconv call's load tables on the devices, placed once per mesh and plan.

    ``symmetry_maps.device_load_tables`` of ``k_unfold_plan.unfold_load_tables()``.
    The q-wedge Σ kernel (:func:`_sigma_subtile_kernel`) reads them as its
    ``g_load`` argument and cuts them to each row pass on the device
    (``subtile_stream.window_load``), so no Σ program holds table constants:
    baked, every row pass's kconv call carried its own copy of the row/phase tables
    as HLO literals (21 passes at the Fe 20^3 P64-local tile: compile
    24 -> 68.6 s).
    """
    key = (mesh_xy, k_unfold_plan)
    hit = _SIGMA_KCONV_TABLES.get(key)
    if hit is None:
        from symmetry_maps import device_load_tables
        placed = device_load_tables(k_unfold_plan.unfold_load_tables(), mesh_xy)
        while len(_SIGMA_KCONV_TABLES) >= 2:
            _SIGMA_KCONV_TABLES.pop(next(iter(_SIGMA_KCONV_TABLES)))
        # The plan rides along so its id in the key cannot be reused.
        hit = _SIGMA_KCONV_TABLES[key] = (k_unfold_plan, placed)
    return hit[1]


#: The band-bracket plan a caller gets when it asks for none: ONE bracket
#: over every band, and NO leading bracket axis on the output.  This is the
#: MPA / shared-multipole shape and it is what ``brackets=None`` means.
_NO_BRACKETS = None


def bracket_selectors(selector, selectors):
    """Each band bracket's Green selector, band range and liveness: ``(masks, ranges, live)``.

    ``selectors``: ``(None,)`` (one bracket over every band: the selector
    itself, no range, no predicate) or ``(lo, hi)`` rows, ``hi`` None for the
    last band.  ``selector`` is a window's band mask or signed weight with the
    bands on its last axis; each bracket keeps it on ``[lo, hi)``.  A bracket
    with no live band builds an identically zero Green, so ``live`` (a
    replicated predicate) lets the caller skip it.  One owner for the scalar
    Σ τ kernel and the four-current sector node (``gw.mpa.sector_sigma``).
    """
    n_mask = int(selector.shape[-1])
    idx = jnp.arange(n_mask)
    masks, ranges, live = [], [], []
    for bounds in selectors:
        if bounds is None:
            masks.append(selector)
            ranges.append(None)
            live.append(None)
            continue
        lo, hi = bounds[0], n_mask if bounds[1] is None else bounds[1]
        in_range = (idx >= lo) & (idx < hi)
        masked = (selector & in_range if selector.dtype == jnp.bool_
                  else selector * in_range.astype(selector.dtype))
        masks.append(masked)
        ranges.append((lo, hi))
        live.append(jnp.any(masked != 0))
    return masks, ranges, live



def _support_band_interval(enk, sel, *, energy_windows=False,
                           E_min=None, E_max=None, band_range=None):
    """Tau-invariant smallest half-open band interval ``[lo, hi)`` per parent.

    Depends only on window-invariant ``(enk, sel, E_min, E_max, band_range)``
    (never on ``t_node``), so XLA LICM hoists the min/max band reduction out of
    the tau loop and multi-pass row scan instead of firing ``loop_reduce_fusion``
    at every tau node and row pass.
    """
    nb = int(enk.shape[-1])
    index = jnp.arange(nb, dtype=jnp.int32)
    sel_r = jnp.reshape(sel, enk.shape)
    live = sel_r if sel_r.dtype == jnp.bool_ else (sel_r != 0)
    if energy_windows:
        if E_min is not None and E_max is not None:
            live = live & (enk > E_min) & (enk <= E_max)
        elif E_min is not None:
            live = live & (enk > E_min)
        elif E_max is not None:
            live = live & (enk <= E_max)
    lo = jnp.min(jnp.where(live, index, nb), axis=-1)
    hi = jnp.max(jnp.where(live, index + 1, 0), axis=-1)
    if band_range is not None:
        lo = jnp.maximum(lo, band_range[0])
        hi = jnp.minimum(hi, band_range[1])
    return jnp.minimum(lo, hi), hi


def _compact_bracket_intervals(enk, sel, selectors, *, energy_windows=False,
                               E_min=None, E_max=None):
    """Tau-invariant compacted live bracket table ``(n_live, live_idx, live_lo, live_hi)``.

    Computes each bracket's exact active band interval ``[lo_b, hi_b)`` per
    parent k once (independent of ``t_node`` so XLA LICM hoists the reduction
    out of the tau loop and row-pass scan), then deterministically compacts
    live brackets (``any(hi_b > lo_b)``) into the leading ``n_live`` slots so a
    single ``lax.fori_loop(0, n_live, ...)`` executes only live brackets.
    """
    nb = int(enk.shape[-1])
    index = jnp.arange(nb, dtype=jnp.int32)
    sel_r = jnp.reshape(sel, enk.shape)
    live_all = sel_r if sel_r.dtype == jnp.bool_ else (sel_r != 0)
    if energy_windows:
        if E_min is not None and E_max is not None:
            live_all = live_all & (enk > E_min) & (enk <= E_max)
        elif E_min is not None:
            live_all = live_all & (enk > E_min)
        elif E_max is not None:
            live_all = live_all & (enk <= E_max)
    lo_list, hi_list, is_live_list = [], [], []
    for bounds in selectors:
        if bounds is None:
            live_b = live_all
        else:
            r_lo = int(bounds[0])
            r_hi = nb if bounds[1] is None else int(bounds[1])
            live_b = live_all & (index >= r_lo) & (index < r_hi)
        lo_b = jnp.min(jnp.where(live_b, index, nb), axis=-1)
        hi_b = jnp.max(jnp.where(live_b, index + 1, 0), axis=-1)
        lo_b = jnp.minimum(lo_b, hi_b)
        lo_list.append(lo_b)
        hi_list.append(hi_b)
        is_live_list.append(jnp.any(hi_b > lo_b))
    lo_all = jnp.stack(lo_list, axis=0)
    hi_all = jnp.stack(hi_list, axis=0)
    is_live = jnp.stack(is_live_list, axis=0)
    order = jnp.argsort((~is_live).astype(jnp.int32), stable=True).astype(jnp.int32)
    n_live = jnp.sum(is_live, dtype=jnp.int32)
    return n_live, order, lo_all[order], hi_all[order]


def _tau_bracket_phases(E, sel, ref, t, *, energy_windows=False, E_min=None, E_max=None):
    """Single-pass per-band tau phases ``exp(-i*(E-ref)*t)`` gated by ``sel``."""
    from .greens_function_kernel import windowed_exp_iEt
    phases = windowed_exp_iEt(
        E, 1j * t,
        E_min if energy_windows else None,
        E_max if energy_windows else None,
        e_ref=ref)
    sel_r = jnp.reshape(sel, E.shape)
    if sel_r.dtype == jnp.bool_:
        return jnp.where(sel_r, phases, jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))
    weight = sel_r.astype(jnp.result_type(phases, sel_r))
    return jnp.where(weight != 0.0, phases * weight,
                     jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))


def _finish_brackets(finish, accs, n_live, live_idx, n_br, n_parent, nb_sig, mesh_xy):
    """Reduce-scatter stacked bracket partials, shipping 1 bracket when ``n_live == 1``."""
    out_sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    if n_br <= 1:
        return jax.lax.with_sharding_constraint(finish(accs, stacked=True), out_sh)
    part_sh = NamedSharding(mesh_xy, P(None, ("x", "y")))

    def _zero_live(_a):
        return jax.lax.with_sharding_constraint(
            jnp.zeros((n_br, n_parent, nb_sig, nb_sig), accs.dtype), out_sh)

    def _one_live(a):
        b0 = live_idx[0]
        one = jax.lax.with_sharding_constraint(
            jax.lax.dynamic_slice_in_dim(a, b0, 1, axis=0), part_sh)
        red = jax.lax.with_sharding_constraint(finish(one, stacked=True), out_sh)
        zeros = jax.lax.with_sharding_constraint(
            jnp.zeros((n_br, n_parent, nb_sig, nb_sig), red.dtype), out_sh)
        return jax.lax.with_sharding_constraint(
            jax.lax.dynamic_update_slice_in_dim(zeros, red, b0, axis=0), out_sh)

    def _many_live(a):
        return jax.lax.with_sharding_constraint(finish(a, stacked=True), out_sh)

    return jax.lax.switch(
        jnp.minimum(n_live, jnp.int32(2)), (_zero_live, _one_live, _many_live), accs)


def _sigma_row_bytes(*, nk, n_parent, n_w, nb, nb_sig, ns, nu, partner, static, fused_w=False):
    """One local row's live set: the parent Green and its partner, mode 7's
    output, W_prep (zero when fused Mode 9->7 runs), the pass's slices of W and
    its partner, the pass's ψ rows (Green and projection) and the projector's
    ν-contracted rows."""
    return 16 * ((2 + partner) * n_parent * ns * ns * nu
                 + (0 if fused_w else nk * nu)
                 + (1 + int(not static)) * n_w * nu + n_parent * ns * (nb + 2 * nb_sig))


def sigma_row_plan(*, nk, n_parent, n_w, nb, nb_sig, n_rmu, ns, px, py, partner, static, cuts,
                   fused_w=False):
    """``(R, windows)``: the Σ node's row passes (:func:`subtile_stream.plan_windows`).

    Pure in the sizes, so the run (:func:`_sigma_subtile_kernel`) and the memory
    planner (``gw.stage_inventory``) take one plan.  ``cuts()`` gives the admissible
    orbit cuts of the local rows (read only when one tile does not hold them all).
    """
    from .subtile_stream import plan_windows
    row = _sigma_row_bytes(nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig, ns=ns,
                           nu=n_rmu // py, partner=partner, static=static, fused_w=fused_w)
    return plan_windows(n_rmu // px, row, cuts)


def sigma_pass_bytes(*, nk, n_parent, n_w, nb, nb_sig, n_rmu, ns, px, py, partner, static,
                     R, passes, sum_layout, stores_rows_in_kernel, scratch, fused_w=False):
    """The Σ node's new bytes per rank beside its residents, and its stored output blocks.

    ``R`` local rows a pass (:func:`sigma_row_plan`); ``stores_rows_in_kernel`` is the mode-7
    convolution's (``make_kconv_klead_unfold``); ``scratch(rows)`` its run-time scratch
    (:func:`gw.greens_function_kernel.sigma_kconv_scratch`).  Returns the price dict
    the kernel books (``new``), with ``blocks``, the projector's row blocks.
    """
    from common.contract_bands import face_row_blocks
    from runtime.tiles import TILE_BYTES
    local_rows, nu = n_rmu // px, n_rmu // py
    row_bytes = _sigma_row_bytes(nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
                                 ns=ns, nu=nu, partner=partner, static=static, fused_w=fused_w)
    # An indivisible orbit can exceed the input-row target. Keep its Green
    # once, but cap the stored output using the whole-spin row pieces the
    # shared projector owns. CPU/reference FFTs crop only after forming the
    # full output, so subdivision there would repeat work without this saving.
    output_row_bytes = 16 * n_parent * ns * ns * nu
    output_blocks = (None,)
    if stores_rows_in_kernel and R * output_row_bytes > TILE_BYTES:
        divisors = (d for d in range(ns, 0, -1) if ns % d == 0)
        for d in divisors:
            candidate = face_row_blocks(R, py, (ns // d) ** 2)
            output_blocks = candidate
            if max(b[1] * b[3] for b in candidate) * output_row_bytes <= TILE_BYTES:
                break
        if len(output_blocks) == 1:
            output_blocks = (None,)
    stored_rows = R if output_blocks == (None,) else max(b[1] * b[3] for b in output_blocks)
    # ψ rows and columns, the projection faces, and the Green's right operand (in face layout
    # ``face_raw_b=True`` borrows the canonical right face directly with zero extra full-F copy).
    sum_bytes = nb * (local_rows + 2 * nu) if sum_layout == "axis" else 0
    psi_bytes = 16 * n_parent * ns * (sum_bytes + nb_sig * (local_rows + nu))
    scratch = int(scratch(stored_rows))
    return dict(d=ns, ns=ns, passes=int(passes), tile=float(TILE_BYTES), scratch=scratch,
                output_blocks=len(output_blocks), stored_rows=stored_rows, blocks=output_blocks,
                new=float(R * row_bytes - (R - stored_rows) * output_row_bytes + psi_bytes + scratch))


@dataclasses.dataclass(frozen=True)
class SigmaPoleSlabPlan:
    """Orbit-closed host-staged pole-slab partition of each X-shard's local rows.

    Every slab holds ``S_rows`` contiguous local rows (``R <= S_rows <= local_rows``)
    and runs ``<= W_max`` passes of uniform height ``R`` via one shared XLA
    executable.  Each ``slab_windows[k]`` has shape ``(W_max, 4)`` int32 with
    columns ``(s_full, s_rel, lo, hi)``; padded trailing rows have ``lo == hi == 0``
    and are skipped by ``lax.cond(hi > lo, ...)`` (1.00x FLOPs).
    """

    n_slabs: int
    R: int
    S_rows: int
    W_max: int
    slab_starts: tuple[int, ...]
    slab_windows: tuple[np.ndarray, ...]

    @property
    def spec(self) -> tuple[int, int, int]:
        return (int(self.R), int(self.S_rows), int(self.W_max))


def _partition_spans_balanced(spans: list[tuple[int, int]], k: int) -> list[list[tuple[int, int]]]:
    """Partition contiguous ``spans`` into ``k`` non-empty balanced groups minimizing max span."""
    m = len(spans)
    k = max(1, min(int(k), m))
    if k == 1:
        return [list(spans)]
    if k == m:
        return [[s] for s in spans]
    prefix = [spans[0][0]] + [x1 for _, x1 in spans]
    if m <= 256:
        inf = 1 << 60
        dp = [[inf] * (m + 1) for _ in range(k + 1)]
        split = [[0] * (m + 1) for _ in range(k + 1)]
        for j in range(1, m + 1):
            dp[1][j] = prefix[j] - prefix[0]
            split[1][j] = 0
        for g in range(2, k + 1):
            for j in range(g, m + 1):
                best_val = inf
                best_i = g - 1
                for i in range(g - 1, j):
                    val = max(dp[g - 1][i], prefix[j] - prefix[i])
                    if val < best_val:
                        best_val = val
                        best_i = i
                dp[g][j] = best_val
                split[g][j] = best_i
        bounds = []
        j = m
        for g in range(k, 0, -1):
            i = split[g][j]
            bounds.append((i, j))
            j = i
        bounds.reverse()
        return [spans[i:j] for i, j in bounds]
    # O(m log L) fallback for very large pass counts
    lo_h = max(x1 - x0 for x0, x1 in spans)
    hi_h = prefix[-1] - prefix[0]

    def _greedy(limit):
        groups, cur = [], [spans[0]]
        g0 = spans[0][0]
        for s in spans[1:]:
            if s[1] - g0 <= limit:
                cur.append(s)
            else:
                groups.append(cur)
                cur = [s]
                g0 = s[0]
        groups.append(cur)
        return groups

    while lo_h < hi_h:
        mid = (lo_h + hi_h) // 2
        if len(_greedy(mid)) <= k:
            hi_h = mid
        else:
            lo_h = mid + 1
    groups = _greedy(hi_h)
    while len(groups) < k:
        idx = max(range(len(groups)), key=lambda i: (len(groups[i]) > 1, groups[i][-1][1] - groups[i][0][0]))
        if len(groups[idx]) <= 1:
            break
        g = groups[idx]
        half = len(g) // 2
        groups[idx:idx + 1] = [g[:half], g[half:]]
    return groups


def plan_sigma_pole_slabs(
    *,
    k_unfold_plan,
    q_wedge,
    face_shape,
    face_band_extent,
    mesh_xy: Mesh,
    kgrid: tuple[int, int, int],
    target_slabs: int,
) -> SigmaPoleSlabPlan | None:
    """Partition Sigma's orbit-closed row passes into ``K`` uniform-height pole slabs.

    Returns ``None`` when ``target_slabs <= 1`` or the local rows form a single
    indivisible centroid orbit that cannot be split without breaking orbit closure.
    """
    from common.fft_helpers import kconv_backend
    from .greens_function_kernel import has_antiunitary_rows
    from .subtile_stream import orbit_cuts

    target_k = int(target_slabs)
    if target_k <= 1:
        return None
    kgrid = tuple(int(v) for v in kgrid)
    nk = int(np.prod(kgrid))
    _, nb, n_rmu, ns = (int(v) for v in face_shape)
    nb_sig = nb if face_band_extent is None else int(face_band_extent)
    n_parent = int(k_unfold_plan.n_parent)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows = n_rmu // px
    g_tables = k_unfold_plan.unfold_load_tables()
    pair = dataclasses.replace(q_wedge, values=None, load=None, trs_rule="pair_transpose")
    w_tables = pair.load_tables(mesh_xy)
    partner = int(has_antiunitary_rows(k_unfold_plan))
    n_w = int(w_tables.n_parent)
    backend = kconv_backend(mesh_xy, kgrid)
    cuts_fn = lambda: sorted(
        set(orbit_cuts(g_tables.lsrc, px, ns)) & set(orbit_cuts(w_tables.lsrc, px, 1))
    )
    R, windows = sigma_row_plan(
        nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
        n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
        fused_w=(backend == "mathdx"), cuts=cuts_fn,
    )
    win_spans = [(int(s + lo), int(s + hi)) for s, lo, hi in windows]
    if len(win_spans) >= target_k:
        groups = _partition_spans_balanced(win_spans, target_k)
        R_eff = int(R)
        slab_pass_lists = groups
    else:
        all_cuts = cuts_fn()
        blocks = list(zip([0, *all_cuts], [*all_cuts, local_rows]))
        if len(blocks) < 2:
            return None
        k_eff = min(target_k, len(blocks))
        block_groups = _partition_spans_balanced(blocks, k_eff)
        h_max = max(grp[-1][1] - grp[0][0] for grp in block_groups)
        if h_max <= int(R):
            R_eff = int(h_max)
            slab_pass_lists = [[(grp[0][0], grp[-1][1])] for grp in block_groups]
        else:
            R_eff = int(R)
            slab_pass_lists = []
            for grp in block_groups:
                passes = []
                cur_lo, cur_hi = grp[0]
                for b0, b1 in grp[1:]:
                    if b1 - cur_lo <= R_eff:
                        cur_hi = b1
                    else:
                        passes.append((cur_lo, cur_hi))
                        cur_lo, cur_hi = b0, b1
                passes.append((cur_lo, cur_hi))
                slab_pass_lists.append(passes)

    k_eff = len(slab_pass_lists)
    if k_eff < 2:
        return None
    slab_row_spans = [(ps[0][0], ps[-1][1]) for ps in slab_pass_lists]
    S_rows = max(R_eff, max(r1 - r0 for r0, r1 in slab_row_spans))
    if S_rows >= local_rows:
        return None
    W_max = max(len(ps) for ps in slab_pass_lists)
    slab_starts: list[int] = []
    slab_windows: list[np.ndarray] = []
    for (row_lo, row_hi), passes in zip(slab_row_spans, slab_pass_lists):
        slab_start = min(int(row_lo), local_rows - S_rows)
        assert row_hi <= slab_start + S_rows <= local_rows
        tbl = np.zeros((W_max, 4), dtype=np.int32)
        for idx, (x0, x1) in enumerate(passes):
            xr = int(x1 - x0)
            rel_x0 = int(x0 - slab_start)
            s_rel = min(rel_x0, S_rows - R_eff)
            lo = rel_x0 - s_rel
            hi = lo + xr
            s_full = slab_start + s_rel
            assert 0 <= s_rel <= S_rows - R_eff
            assert 0 <= s_full <= local_rows - R_eff
            assert 0 <= lo < hi <= R_eff
            tbl[idx] = (s_full, s_rel, lo, hi)
        slab_starts.append(slab_start)
        slab_windows.append(tbl)
    return SigmaPoleSlabPlan(
        n_slabs=k_eff,
        R=R_eff,
        S_rows=S_rows,
        W_max=W_max,
        slab_starts=tuple(slab_starts),
        slab_windows=tuple(slab_windows),
    )


def _sigma_subtile_kernel(*, mesh_xy, kgrid, brackets, face_shape, face_band_extent,
                          energy_windows, k_unfold_plan, q_wedge, static=False,
                          sum_layout="axis", defer_finish=False,
                          pole_slab_spec: tuple[int, int, int] | None = None,
                          green_operand: bool = False):
    """Σ_k(τ) for W(τ) on the q wedge, row pass by row pass (``gw.subtile_stream``).

        Σ_mn(k) = Σ_{μ ∈ passes} Σ_ν ψ*_m(μ) [G ⋆ W](k)_{μν} ψ_n(ν)

    is linear in the μ rows, so each rank's ``(μ_X, ν_Y)`` tile runs in row
    passes of whole centroid orbits (cuts admissible for both the Green's and
    W's unfold tables, :func:`subtile_stream.orbit_cuts`), every pass one
    window of ``R`` rows (:func:`subtile_stream.plan_windows`) and the passes
    one ``lax.scan`` (:func:`subtile_stream.scan_passes`), so the program does
    not grow with the pass count.  Per pass:

    - W's window rows on its q parents (a traced slice of ``W_q``/``W_pt``)
      enter mathdx mode 9 with the device load cut to the window
      (``subtile_stream.window_load``): ``W_prep`` exists for the window only;
    - the parent Green on the window's ψ rows: one local GEMM over the active
      bands of the band-complete ψ (``layout='axis'``), no exchange;
    - mode 7 with the Green's device load ``g_load`` (:func:`sigma_kconv_tables`)
      cut to the window, its sources -1 outside the pass's live rows, and the
      axis band projection of the window's rows (zero outside the live rows)
      into a rank-local partial;

    and one band-block reduce-scatter per bracket ends the node.  Both
    k-convolutions read their tables as operands, so the program holds no
    table constants.  ``R`` comes from :data:`runtime.tiles.TILE_BYTES`, the
    shapes and the orbit block.  Brackets run inside each pass, so a pass's
    ``W_prep`` serves every bracket.  Returns ``(kernel, price)``; the kernel
    takes ``(..., W_q, W_pt, load, g_load)``.

    ``static``: the same node at τ = 0 for a Hermitian static interaction (V,
    W(0), W − V; ``gw.cohsex_sigma``'s Σ_x, SX and COH).  Its antiunitary rows
    read the interaction by the wedge's conj rule (no partner tile, ``W_pt``
    None) and the Green's real weights give its partner as conj(G) on the
    mode-7 load (no partner GEMM).

    ``green_operand`` (``sigma_high_band``'s T3 tail only): the kernel takes a
    trailing operand ``G_H`` ``(n_parent, n_rmu, ns, n_rmu, ns)`` at
    ``P(None, 'x', None, 'y', None)``, a precomputed parent Green (the excluded
    spectrum between interpolating vectors, ``gw.sigma_high_band``) that each
    pass cuts to its rows and ADDS to the band Green, G = G_bands + G_H.
    ``G_H`` must be Hermitian (a real Laplace node), so its antiunitary partner
    is ``conj(G_H)``.  Dynamic, unbracketed, full-window kernels only; with the
    flag off the program is the one above.
    """
    from common.contract_bands import contract_bands_block_reshard
    from common.fft_helpers import (kconv_backend, klead_unfold_scratch_bytes,
                                    make_kconv_klead_unfold, make_kfft_klead_unfold, x_block_rows)
    from distrib_la import gemm_plan
    from .greens_function_kernel import (build_G_parents, has_antiunitary_rows,
                                         sigma_kconv_scratch)
    from .subtile_stream import (GREEN_ROWS_SPEC, orbit_cuts, projection_complete,
                                 scan_passes, window_green_rows, window_load, window_rows,
                                 window_tables, _window_table)

    kgrid = tuple(int(v) for v in kgrid)
    nk = int(np.prod(kgrid))
    _, nb, n_rmu, ns = (int(v) for v in face_shape)
    nb_sig = nb if face_band_extent is None else int(face_band_extent)
    n_parent = int(k_unfold_plan.n_parent)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows, nu = n_rmu // px, n_rmu // py
    g_tables = k_unfold_plan.unfold_load_tables()
    pair = dataclasses.replace(q_wedge, values=None, load=None,
                               trs_rule="conj" if static else "pair_transpose")
    w_tables = pair.load_tables(mesh_xy)
    if int(w_tables.lsrc.shape[1]) != n_rmu or int(g_tables.lsrc.shape[1]) != n_rmu * ns:
        raise ValueError(
            f"Sigma tau: W's q-wedge tables carry {w_tables.lsrc.shape[1]} left endpoints and "
            f"the Green's {g_tables.lsrc.shape[1]}; the faces carry {n_rmu} centroids x {ns}")
    partner = int(has_antiunitary_rows(k_unfold_plan) and not static)
    n_w = int(w_tables.n_parent)
    if green_operand and (static or energy_windows or brackets is not None
                          or pole_slab_spec is not None):
        raise ValueError("Sigma tau: a precomputed Green operand (green_operand) is served "
                         "by the dynamic, unbracketed, full-window kernel only")
    selectors = (None,) if brackets is None else tuple(
        (int(lo), None if hi is None else int(hi)) for lo, hi in brackets)
    n_br = len(selectors)
    backend = kconv_backend(mesh_xy, kgrid)
    # Fuse Mode 9 scalar W unfold+IFFT directly into Mode 7 on CUDA (zero W_R HBM pass!)
    # and on non-CUDA single-bracket passes; multi-bracket non-CUDA keeps one kconv9 per pass
    # shared across all live brackets inside lax.fori_loop (1.00x spatial HBM, 1x HLO body).
    sizes = dict(nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig, n_rmu=n_rmu, ns=ns,
                 px=px, py=py, partner=partner, static=static)
    use_fused_w_plan = (backend == "mathdx")
    if pole_slab_spec is not None:
        if static or energy_windows:
            raise ValueError("Sigma pole_slab_spec applies only to dynamic pole-store sweeps")
        slab_R, _slab_S, slab_W_max = (int(v) for v in pole_slab_spec)
        R = slab_R
        windows = ((0, 0, slab_R),) * slab_W_max
        whole = False
    else:
        R, windows = sigma_row_plan(**sizes, fused_w=use_fused_w_plan, cuts=lambda: sorted(
            set(orbit_cuts(g_tables.lsrc, px, ns)) & set(orbit_cuts(w_tables.lsrc, px, 1))))
        whole = len(windows) == 1
    mult = -1.0 / np.sqrt(float(nk))
    # One window shape for every pass: the host tables give the k-convolution
    # its shapes, and each pass reads g_load/w_load's cut (subtile_stream.window_load).
    tables = g_tables if whole else window_tables(g_tables, R, px, ns)
    w_win_tables = w_tables if whole else window_tables(w_tables, R, px, 1)
    use_fused_w = (backend == "mathdx") or (n_br == 1)
    kconv9 = None if use_fused_w else make_kfft_klead_unfold(mesh_xy, kgrid, w_tables, norm="ortho")
    # Not warmed: the plan runs inside the window executable.
    gemm = gemm_plan(mesh_xy, m=px * R * ns, k=nb, n=n_rmu * ns, nq=n_parent,
                     dtype=jnp.complex128, layout=sum_layout, enable_active_range=True,
                     warmup=False)
    conv = make_kconv_klead_unfold(mesh_xy, kgrid, tables,
                                   store_rows=k_unfold_plan.parent_full_rows,
                                   norm="ortho", mult=mult,
                                   w_tables=(w_win_tables if use_fused_w else None))
    price = sigma_pass_bytes(
        **sizes, R=R, passes=len(windows), sum_layout=sum_layout,
        stores_rows_in_kernel=conv.stores_rows_in_kernel,
        fused_w=use_fused_w,
        scratch=lambda rows: (
            klead_unfold_scratch_bytes(kgrid, ns, int(rows) * int(nu), fused_w=True)
            if (use_fused_w and backend == "mathdx")
            else sigma_kconv_scratch(kgrid=kgrid, ns=ns, rows=rows, n_right=nu, mesh=mesh_xy)))
    output_blocks, stored_rows = price.pop("blocks"), price["stored_rows"]
    project = contract_bands_block_reshard(
        mesh_xy, channels="none", layout="axis", face_shape=(n_parent, nb, px * R, ns),
        right_face_shape=(n_parent, nb, n_rmu, ns), face_band_extent=face_band_extent,
        row_block=None if output_blocks == (None,) else stored_rows)
    defer_finish = bool(defer_finish) and not bool(static)
    finish = project.finish
    from lxkit import memory
    # A static node is priced in its caller's section (Σ exchange, static COHSEX).
    # A dynamic sweep books its selected full-window price at operand placement.
    label = "Sigma static" if static else "Sigma tau"
    if static:
        memory.book(memory.priced(price["new"],
                                  f"{label}, {len(windows)} row pass(es)", increment=True))
    log.debug(f"{label} stream: {len(windows)} row pass(es) of {R} local rows "
          f"({local_rows} per rank, fused_w={use_fused_w}, n_brackets={n_br})")
    partial_spec = NamedSharding(mesh_xy, P(None, ("x", "y")))
    w_spec = P(None, "x", "y")

    def _run_passes(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                    E_A, mask_A, E_min, E_max, E_ref_A, t_node, load, g_load,
                    pass_w_fn, slab_windows=None, G_H=None):
        if load is None or g_load is None:
            raise ValueError("Sigma tau: W on the q wedge and the Green kconv call need their device "
                             "load tables (load, g_load = sigma_kconv_tables)")
        # Axis operands arrive preformed; face operands remain the borrowed
        # canonical arrays, including the right face's separate spin axis.
        rows_spec = GREEN_ROWS_SPEC if sum_layout == "axis" else P(None, None, "x", "y")
        right_spec = P(None, None, "y") if sum_layout == "axis" else P(None, "x", None, "y")
        rows_all = jax.lax.with_sharding_constraint(psi_coh_xn, NamedSharding(mesh_xy, rows_spec))
        g_right = jax.lax.with_sharding_constraint(psi_coh_yr, NamedSharding(mesh_xy, right_spec))
        left_all, right_all = projection_complete(psi_proj_xr, psi_proj_yn, mesh_xy)
        # Compute tau-invariant compacted live bracket intervals once before
        # one_pass/scan_passes so XLA LICM hoists them out of the tau loop and row scan.
        n_live, live_idx, live_lo, live_hi = _compact_bracket_intervals(
            E_A, mask_A, selectors, energy_windows=energy_windows,
            E_min=E_min, E_max=E_max)
        # Compute tau phases ONCE per tau node; each live bracket's active-range GEMM
        # reads only its own [lo, hi) interval (exact parity even for overlapping brackets).
        phases_all = _tau_bracket_phases(
            E_A, mask_A, E_ref_A, t_node, energy_windows=energy_windows,
            E_min=E_min, E_max=E_max)
        static_rw = bool(static) and not (
            mask_A.dtype != jnp.bool_ and jnp.issubdtype(mask_A.dtype, jnp.complexfloating))
        accs = jax.lax.with_sharding_constraint(
            jnp.zeros((n_br, px * py * n_parent, nb_sig, nb_sig), jnp.complex128), partial_spec)

        rows = rows_all
        faces_right = right_all
        output_bounds = (None if output_blocks == (None,) else _window_table(tuple(
            (b[0], b[0] + (b[3] - 1) * b[2] + b[1]) for b in output_blocks)))

        def one_pass(accs, W, Wt, rows, left, w_load, g_pass, rows_live=None, gh=None):
            # ``rows_live``: a padded window's live rows [lo, hi); the
            # k-convolutions skip the rest and return them zero.
            # ``gh``: the pass's rows of the precomputed Green operand (green_operand).
            # With use_fused_w=True, Mode 9 scalar W unfold+IFFT is fused directly
            # into Mode 7 (zero W_R HBM materialization!).
            w_prep = None if use_fused_w else kconv9(W, Wt, w_load, live=rows_live)
            faces = (left, faces_right)

            def _call_conv(G_in, Gt_in, *, conj_partner, block_rows=None, live_in=None):
                if use_fused_w:
                    return conv(G_in, Gt_in, W, Wt=Wt, conj_partner=conj_partner,
                                rows=block_rows, load=g_pass, w_load=w_load, live=live_in)
                return conv(G_in, Gt_in, w_prep, conj_partner=conj_partner,
                            rows=block_rows, load=g_pass, live=live_in)

            def _eval_bracket(acc, bounds_b):
                G = build_G_parents(
                    rows, g_right if sum_layout == "face" else None,
                    phases=phases_all, layout=sum_layout, gemm=gemm,
                    k_unfold_plan=k_unfold_plan, real_weights=static_rw,
                    band_range=bounds_b, right=g_right if sum_layout == "axis" else None)
                if gh is not None:
                    G = _add_green_operand(G, gh)
                if output_blocks == (None,):
                    sigma = _call_conv(G.G, G.transpose, conj_partner=G.conj_partner,
                                       live_in=rows_live)
                    return project.accumulate(faces, sigma, acc=acc)

                def body(total, j):
                    # The runtime live operand binds each convolution to
                    # its scan iteration, preventing loop-invariant lifting
                    # of all stored outputs beside the whole orbit Green.
                    j, bounds = jax.lax.optimization_barrier((
                        j, jax.lax.dynamic_index_in_dim(output_bounds, j, 0, keepdims=False)))
                    outer = (jnp.asarray((0, R), jnp.int32)
                             if rows_live is None else rows_live)
                    lo_r = jnp.maximum(bounds[0], outer[0])
                    live_rows = jnp.stack((lo_r, jnp.maximum(lo_r, jnp.minimum(bounds[1], outer[1]))))

                    def block(total, block_rows):
                        # The window's live interval is in source rows;
                        # mode 7 masks positions of the selected output.
                        # x blocks list those source rows monotonically.
                        source_rows = jnp.asarray(x_block_rows(block_rows))
                        stored_live = jnp.stack((jnp.sum(source_rows < live_rows[0]),
                                                 jnp.sum(source_rows < live_rows[1]))).astype(jnp.int32)
                        sigma = _call_conv(G.G, G.transpose, conj_partner=G.conj_partner,
                                           block_rows=block_rows, live_in=stored_live)
                        return project.accumulate(faces, sigma, rows=block_rows, acc=total)
                    branches = tuple(partial(block, block_rows=b) for b in output_blocks)
                    return jax.lax.switch(j, branches, total), None
                return jax.lax.scan(body, acc, jnp.arange(len(output_blocks), dtype=jnp.int32),
                                    unroll=1)[0]

            if n_br == 1:
                bounds_0 = (live_lo[0], live_hi[0])
                if brackets is None:
                    return _eval_bracket(accs, bounds_0)
                return jax.lax.cond(
                    n_live > 0, lambda a: _eval_bracket(a, bounds_0), lambda a: a, accs)

            def _bracket_step(j, accs_cur):
                b_id, lo_b, hi_b = jax.lax.optimization_barrier((
                    jax.lax.dynamic_index_in_dim(live_idx, j, axis=0, keepdims=False),
                    jax.lax.dynamic_index_in_dim(live_lo, j, axis=0, keepdims=False),
                    jax.lax.dynamic_index_in_dim(live_hi, j, axis=0, keepdims=False),
                ))
                acc_b = jax.lax.with_sharding_constraint(
                    jax.lax.dynamic_slice_in_dim(accs_cur, b_id, 1, axis=0), partial_spec)
                acc_b = _eval_bracket(acc_b, (lo_b, hi_b))
                return jax.lax.with_sharding_constraint(
                    jax.lax.dynamic_update_slice_in_dim(accs_cur, acc_b, b_id, axis=0),
                    partial_spec)

            return jax.lax.fori_loop(0, n_live, _bracket_step, accs)

        def green_window(s=None):
            if sum_layout == "axis":
                return window_green_rows(rows, mesh_xy, s, None if s is None else R)
            return rows if s is None else window_rows(rows, mesh_xy, s, R, axis=2, spec=rows_spec)

        if slab_windows is not None:
            def _slab_step(accs_cur, row_spec):
                s_full, s_rel, lo, hi = jax.lax.optimization_barrier(
                    (row_spec[0], row_spec[1], row_spec[2], row_spec[3]))

                def _do_pass(a):
                    Wp, Wtp = pass_w_fn(s_rel)
                    return one_pass(
                        a, Wp, Wtp, green_window(s_full),
                        jnp.conj(window_rows(left_all, mesh_xy, s_full, R, axis=3, live=(lo, hi))),
                        window_load(load, mesh_xy, s_full, lo, hi, R),
                        window_load(g_load, mesh_xy, s_full, lo, hi, R, ns),
                        jnp.stack([lo, hi]).astype(jnp.int32),
                    )

                return jax.lax.cond(hi > lo, _do_pass, lambda a: a, accs_cur), None

            accs, _ = jax.lax.scan(_slab_step, accs, slab_windows, unroll=1)
        elif whole:
            Wp, Wtp = pass_w_fn(None)
            accs = one_pass(accs, Wp, Wtp, green_window(), jnp.conj(left_all), load, g_load,
                            gh=G_H)
        else:
            def step(s, lo, hi, accs):
                # The pass's window: W's and the ψ rows, the projection rows
                # zeroed outside the live rows (conjugated per R-row slice so
                # XLA never materializes a second full left_all copy), and both
                # tables cut there.
                Wp, Wtp = pass_w_fn(s)
                return one_pass(accs, Wp, Wtp, green_window(s),
                                jnp.conj(window_rows(left_all, mesh_xy, s, R, axis=3, live=(lo, hi))),
                                window_load(load, mesh_xy, s, lo, hi, R),
                                window_load(g_load, mesh_xy, s, lo, hi, R, ns),
                                jnp.stack([lo, hi]).astype(jnp.int32),
                                gh=None if G_H is None else window_rows(
                                    G_H, mesh_xy, s, R, axis=1, spec=GREEN_OPERAND_SPEC))
            accs = scan_passes(windows, step, accs)
        if defer_finish:
            if brackets is None:
                return jax.lax.with_sharding_constraint(
                    accs[0], NamedSharding(mesh_xy, P(("x", "y"), None, None)))
            return jax.lax.with_sharding_constraint(
                accs, NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)))
        if brackets is None:
            return finish(accs)
        return _finish_brackets(finish, accs, n_live, live_idx, n_br, n_parent, nb_sig, mesh_xy)

    def _kernel_impl(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                     E_A, mask_A, E_min, E_max, E_ref_A, t_node, W_q, W_pt=None, load=None,
                     g_load=None):
        def _pass_w(s):
            if s is None:
                return W_q, W_pt
            return (
                window_rows(W_q, mesh_xy, s, R, axis=1, spec=w_spec),
                None if W_pt is None else window_rows(W_pt, mesh_xy, s, R, axis=1, spec=w_spec),
            )
        return _run_passes(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                           E_A, mask_A, E_min, E_max, E_ref_A, t_node, load, g_load, _pass_w)

    from distrib_la import cuda_lhs_jit
    _sig_jit = (partial(cuda_lhs_jit, mesh_xy) if sum_layout == "face" else jax.jit)
    if green_operand:
        @partial(_sig_jit, donate_argnums=(8, 12))
        def kernel(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                   E_A, mask_A, E_ref_A, t_node, W_q, W_pt, load, g_load, G_H):
            def _pass_w(s):
                if s is None:
                    return W_q, W_pt
                return (window_rows(W_q, mesh_xy, s, R, axis=1, spec=w_spec),
                        None if W_pt is None else window_rows(W_pt, mesh_xy, s, R, axis=1,
                                                              spec=w_spec))
            G_H = jax.lax.with_sharding_constraint(G_H, NamedSharding(mesh_xy, GREEN_OPERAND_SPEC))
            return _run_passes(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                               E_A, mask_A, None, None, E_ref_A, t_node, load, g_load, _pass_w,
                               G_H=G_H)
        return kernel, price
    if energy_windows:
        kernel = partial(_sig_jit, donate_argnums=(10,))(_kernel_impl)
    else:
        @partial(_sig_jit, donate_argnums=(8,))
        def kernel(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                   E_A, mask_A, E_ref_A, t_node, W_q, W_pt=None, load=None, g_load=None):
            return _kernel_impl(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                                E_A, mask_A, None, None, E_ref_A, t_node, W_q, W_pt, load,
                                g_load)
    if not static and not energy_windows:
        w_partner_needed = bool(np.any(np.asarray(w_tables.trs)))
        w_out_sharding = NamedSharding(mesh_xy, w_spec)

        def _pole_tau_impl(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                           E_A, mask_A, B_poles, Omega_poles, pole_indices, bounds,
                           phase_real, E_ref_A, E_ref_B, load, g_load, t_node,
                           active_count=None, slab_windows=None):
            def _pass_w(s):
                rw = None if s is None else (s, R, mesh_xy)
                if w_partner_needed:
                    Wp, Wtp = build_shared_w_tau(
                        B_poles, Omega_poles, pole_indices, bounds,
                        phase_real, E_ref_B, t_node, active_count,
                        with_partner=True, row_window=rw)
                    return (jax.lax.with_sharding_constraint(Wp, w_out_sharding),
                            jax.lax.with_sharding_constraint(Wtp, w_out_sharding))
                Wp = build_shared_w_tau(
                    B_poles, Omega_poles, pole_indices, bounds,
                    phase_real, E_ref_B, t_node, active_count,
                    row_window=rw)
                return jax.lax.with_sharding_constraint(Wp, w_out_sharding), None
            return _run_passes(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                               E_A, mask_A, None, None, E_ref_A, t_node, load, g_load,
                               _pass_w, slab_windows=slab_windows)

        kernel._pole_tau_kernel = _pole_tau_impl
    return kernel, price


#: Placement of a precomputed parent Green operand ``(n_parent, μ, s, ν, s')``:
#: μ on X, ν on Y, the Green build's own centroid-major order.
GREEN_OPERAND_SPEC = P(None, "x", None, "y", None)


def _add_green_operand(G, gh):
    """``G + G_H`` for the band Green ``G`` (:class:`ParentGreen`) and a Hermitian
    precomputed parent tile ``gh`` of the same rows: the partner an antiunitary
    row reads gains ``conj(G_H)`` (``G_H`` is a real-node Green, its weights are real)."""
    from .greens_function_kernel import ParentGreen
    gh = gh.astype(G.G.dtype)
    if G.transpose is None:
        return ParentGreen(G.G + gh, None, G.conj_partner)
    return ParentGreen(G.G + gh, G.transpose + jnp.conj(gh), False)


def _get_sigma_kij_kernel(
    *, mesh_xy: Mesh, kgrid: tuple[int, int, int],
    brackets: tuple[tuple[int, int], ...] | None = _NO_BRACKETS,
    layout: str = "face", face_shape=None, face_band_extent=None,
    energy_windows: bool = False,
    k_unfold_plan=None,
    q_wedge=None,
    static: bool = False,
    sum_layout: str = "axis",
    defer_finish: bool = False,
    pole_slab_spec: tuple[int, int, int] | None = None,
    green_operand: bool = False,
) -> Callable[..., jax.Array]:
    """Cache the bounded scalar spatial node with runtime Green/W load tables.

    ``q_wedge`` names the interaction's typed load, including the identity
    table for a full-zone source. The public scalar executor creates that
    identity metadata without changing the source's storage or read. W and
    its complex antiunitary partner remain runtime operands; every row's
    W preparation serves all band brackets.  ``green_operand``: the kernel
    also takes a precomputed Hermitian parent Green ``G_H`` added to the band
    Green (:func:`_sigma_subtile_kernel`; the T3 Σ tail).
    """
    if layout not in ("face", "axis") or face_shape is None or k_unfold_plan is None:
        raise ValueError("Sigma tau requires canonical face shapes and a typed parent unfold plan.")
    if q_wedge is None:
        raise ValueError("Scalar Sigma node requires typed q metadata; full-zone sources "
                         "use the identity table in the public Sigma executor.")
    from ffi import ffi_dial_key
    from common.fft_helpers import kconv_backend
    defer_finish = bool(defer_finish) and not bool(static)
    slab_key = None if pole_slab_spec is None else tuple(int(v) for v in pole_slab_spec)
    key = (id(mesh_xy), tuple(map(int, kgrid)),
           ffi_dial_key(), kconv_backend(mesh_xy, kgrid), brackets, layout, face_shape,
           face_band_extent, bool(energy_windows),
           k_unfold_plan, q_wedge.wedge_key(), bool(static), sum_layout, defer_finish,
           slab_key) + (("green_operand",) if green_operand else ())
    if key in _sigma_kij_kernel_cache:
        return _sigma_kij_kernel_cache[key]
    kernel, price = _sigma_subtile_kernel(
        mesh_xy=mesh_xy, kgrid=kgrid, brackets=brackets, face_shape=face_shape,
        face_band_extent=face_band_extent, energy_windows=energy_windows,
        k_unfold_plan=k_unfold_plan, q_wedge=q_wedge, static=static, sum_layout=sum_layout,
        defer_finish=defer_finish, pole_slab_spec=slab_key,
        **({"green_operand": True} if green_operand else {}))
    kernel.price = price
    kernel._uses_face_summa = (sum_layout == "face")
    _sigma_kij_kernel_cache[key] = kernel
    return kernel


def sigma_pass_price(kernel):
    """The analytic Σ pass plan behind ``kernel`` (a Σ_kij or spatial kernel), or None."""
    return getattr(kernel, "price", None)


def _wedge_residues(B_poles):
    """``(B, load)``: residues on the q wedge arrive in a carrier with ``values`` and
    the device ``load`` tables their transport reads (jit arguments, never program
    constants): the ISDF ``QirrOperator`` (the mode-9 prep's tables) or the plane-wave
    ``gw.plane_wave_pipeline.SphereResidues`` (the pair convolution's tables).
    Full-zone residues are a plain array and ``None``."""
    if hasattr(B_poles, "values") and hasattr(B_poles, "load"):
        return B_poles.values, B_poles.load
    return B_poles, None


def _pole_exp_selected(omega, b, use_real, e_ref, minus_it, is_complex_omega):
    """Per-pole selection predicate and ``exp(-i*(phase - e_ref)*t)`` factor."""
    if is_complex_omega:
        a = jnp.real(omega)
        gamma = -jnp.imag(omega)
        selected = ((a > b[0]) & (a <= b[1])
                    & (gamma >= b[2]) & (gamma > b[3])
                    & (gamma < b[4]) & (gamma <= b[5]))
        phase = jnp.where(use_real, a + 0.0j, omega)
    else:
        a = omega
        selected = ((a > b[0]) & (a <= b[1])
                    & (0.0 >= b[2]) & (0.0 > b[3])
                    & (0.0 < b[4]) & (0.0 <= b[5]))
        phase = a
    return selected, jnp.exp(minus_it * (phase - e_ref))


def build_shared_w_tau(B_poles, Omega_poles, pole_indices, bounds,
                       phase_real, E_ref_B, t_node, active_count=None,
                       *, conj_b: bool = False, with_partner: bool = False,
                       row_window: tuple | None = None):
    """Build one W(tau) tile (or ``(W_t, W_pt)`` pair) from selected multipole fields.

    ``bounds`` rows are ``(a_gt, a_le, gamma_ge, gamma_gt, gamma_lt,
    gamma_le)``.  Each row selects one pole field; ``phase_real`` chooses
    the accepted near-axis functional ``Re(Omega)`` for that row, otherwise
    the fitted complex pole is used.  Real ``float64`` ``Omega_poles`` (GN/HL-PPM)
    is handled natively with ``gamma = 0`` and no complex cast.  ``conj_b=True``
    fuses ``jnp.conj(residue)`` elementwise without materializing ``conj(B_poles)``;
    ``with_partner=True`` builds ``(W_t, W_pt)`` in a single pass over poles.
    ``row_window=(s, R, mesh_xy)`` dynamically slices each X shard's ``R`` local
    rows ``[s, s + R)`` inside the pole loop so full-face ``W(tau)`` is never
    materialized.  ``active_count`` is a replicated dynamic scalar naming the
    occupied selector prefix; omitted counts evaluate every selector row.
    """
    if row_window is not None:
        s_row, R, mesh_xy = row_window
        R_int = int(R)
        n_q = int(B_poles.shape[1])
        slice_omega = (Omega_poles.ndim == 4
                       and int(Omega_poles.shape[2]) == int(B_poles.shape[2]))
        pole_spec = P(None, None, "x", "y")
        om_spec = pole_spec if slice_omega else P(*((None,) * Omega_poles.ndim))
        out_spec = ((P(None, "x", "y"), P(None, "x", "y"))
                    if with_partner else P(None, "x", "y"))
        n_act = (jnp.asarray(pole_indices.shape[0], dtype=jnp.int32)
                 if active_count is None
                 else jnp.asarray(active_count, dtype=jnp.int32))

        def _local_w(b_loc, om_loc, p_idx, bnds, p_real, e_ref, t_n, n_a, s_in):
            # Pin pole carriers row-major so XLA:GPU slices R local rows directly
            # instead of hoisting full-face pole transposes out of scan_passes.
            from jax.experimental.layout import Layout, with_layout_constraint
            b_loc = with_layout_constraint(b_loc, Layout(major_to_minor=(0, 1, 2, 3)))
            if slice_omega:
                om_loc = with_layout_constraint(om_loc, Layout(major_to_minor=(0, 1, 2, 3)))
            nu_loc = int(b_loc.shape[3])
            is_c = jnp.iscomplexobj(om_loc)
            minus_it = jnp.asarray(-1j, dtype=jnp.complex128) * t_n
            zero = jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128)
            z_tile = jnp.zeros((n_q, R_int, nu_loc), dtype=jnp.complex128)
            s_i32 = s_in.astype(jnp.int32)
            z0 = jnp.int32(0)

            def _add(index, carry):
                pole, b, use_real = jax.lax.optimization_barrier(tuple(
                    jax.lax.dynamic_index_in_dim(a, index, axis=0, keepdims=False)
                    for a in (p_idx, bnds, p_real)))
                p_i32 = pole.astype(jnp.int32)
                residue = jax.lax.dynamic_slice(
                    b_loc, (p_i32, z0, s_i32, z0), (1, n_q, R_int, nu_loc))[0]
                if slice_omega:
                    omega = jax.lax.dynamic_slice(
                        om_loc, (p_i32, z0, s_i32, z0), (1, n_q, R_int, nu_loc))[0]
                else:
                    omega = jax.lax.dynamic_index_in_dim(
                        om_loc, p_i32, axis=0, keepdims=False)
                selected, exp_fac = _pole_exp_selected(
                    omega, b, use_real, e_ref, minus_it, is_c)
                if with_partner:
                    W_t, W_pt = carry
                    return (
                        W_t + jnp.where(selected, residue * exp_fac, zero),
                        W_pt + jnp.where(selected, jnp.conj(residue) * exp_fac, zero),
                    )
                if conj_b:
                    residue = jnp.conj(residue)
                return carry + jnp.where(selected, residue * exp_fac, zero)

            init = (z_tile, z_tile) if with_partner else z_tile
            return jax.lax.fori_loop(0, n_a, _add, init)

        return jax.shard_map(
            _local_w, mesh=mesh_xy,
            in_specs=(pole_spec, om_spec, P(), P(), P(), P(), P(), P(), P()),
            out_specs=out_spec, check_vma=False,
        )(B_poles, Omega_poles, pole_indices, bounds, phase_real,
          E_ref_B, t_node, n_act, s_row)

    is_c = jnp.iscomplexobj(Omega_poles)
    minus_it = jnp.asarray(-1j, dtype=jnp.complex128) * t_node
    zero = jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128)

    def _add(index, carry):
        # The counter-indexed rows are read once, behind a barrier: remat may
        # otherwise clone one after the counter's in-place increment (R82).
        pole, b, use_real = jax.lax.optimization_barrier(tuple(
            jax.lax.dynamic_index_in_dim(a, index, axis=0, keepdims=False)
            for a in (pole_indices, bounds, phase_real)))
        omega = jax.lax.dynamic_index_in_dim(
            Omega_poles, pole, axis=0, keepdims=False)
        residue = jax.lax.dynamic_index_in_dim(
            B_poles, pole, axis=0, keepdims=False)
        selected, exp_fac = _pole_exp_selected(
            omega, b, use_real, E_ref_B, minus_it, is_c)
        if with_partner:
            W_t, W_pt = carry
            return (
                W_t + jnp.where(selected, residue * exp_fac, zero),
                W_pt + jnp.where(selected, jnp.conj(residue) * exp_fac, zero),
            )
        if conj_b:
            residue = jnp.conj(residue)
        return carry + jnp.where(selected, residue * exp_fac, zero)

    z_tile = jnp.zeros_like(B_poles[0], dtype=jnp.complex128)
    init = (z_tile, z_tile) if with_partner else z_tile
    return jax.lax.fori_loop(
        0, (pole_indices.shape[0] if active_count is None else active_count),
        _add, init)


def get_shared_sigma_tau_kernel(
    *, mesh_xy: Mesh, kgrid: tuple[int, int, int],
    brackets: tuple[tuple[int, int], ...] | None = _NO_BRACKETS,
    layout: str = "face", face_shape=None, face_band_extent=None,
    k_unfold_plan=None, _sigma_kij=None,
    q_wedge=None,
    sum_layout: str = "axis",
    defer_finish: bool = False,
    pole_slab_spec: tuple[int, int, int] | None = None,
) -> Callable[..., jax.Array]:
    """Build selected multipole W(tau) tiles for the shared complex Sigma contraction.

    The resident pole route's τ body: W(τ) from the resident residues
    (:func:`build_shared_w_tau`) contracted by the cached ``sigma_kij``.  For
    the scalar ISDF spatial kernel, W(τ) (and its conjugated antiunitary partner
    when required by ``q_wedge``) is synthesized per ``R``-row pass inside
    ``sigma_kij``'s ``scan_passes``, avoiding full-face ``W_t``/``W_pt`` and
    ``conj(B_poles)`` materialization.  A tangential model supplies its own W
    synthesis through ``gw.mpa.sigma.SynthesisTau`` instead, over the same
    ``sigma_kij``.  A custom spatial ``_sigma_kij`` (the plane-wave owner)
    retains its own load contract.
    """
    kgrid = tuple(int(x) for x in kgrid)
    if brackets is not None:
        brackets = tuple((int(lo), None if hi is None else int(hi))
                         for lo, hi in brackets)
    ensure_jax_compile_cache()
    sigma_kij = _sigma_kij if _sigma_kij is not None else _get_sigma_kij_kernel(
        mesh_xy=mesh_xy, kgrid=kgrid,
        brackets=brackets, layout=layout, face_shape=face_shape,
        face_band_extent=face_band_extent,
        k_unfold_plan=k_unfold_plan, q_wedge=q_wedge, sum_layout=sum_layout,
        defer_finish=defer_finish, pole_slab_spec=pole_slab_spec)
    if _sigma_kij is None and sigma_kij in _sigma_shared_tau_kernel_cache:
        return _sigma_shared_tau_kernel_cache[sigma_kij]
    stream_tau = getattr(sigma_kij, "_pole_tau_kernel", None)
    if stream_tau is not None:
        if pole_slab_spec is not None:
            @jax.jit
            def _tau(
                psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                E_A, mask_A, B_poles, Omega_poles, pole_indices, bounds,
                phase_real, E_ref_A, E_ref_B, g_load, slab_windows,
                t_node, active_count=None,
            ):
                B_vals, load = _wedge_residues(B_poles)
                return stream_tau(
                    psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                    E_A, mask_A, B_vals, Omega_poles, pole_indices, bounds,
                    phase_real, E_ref_A, E_ref_B, load, g_load, t_node,
                    active_count, slab_windows)
        else:
            @jax.jit
            def _tau(
                psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                E_A, mask_A, B_poles, Omega_poles, pole_indices, bounds,
                phase_real, E_ref_A, E_ref_B, g_load, t_node, active_count=None,
            ):
                # ``g_load``: the Green kconv call's placed tables on the q wedge
                # (:func:`sigma_kconv_tables`).
                B_vals, load = _wedge_residues(B_poles)
                return stream_tau(
                    psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                    E_A, mask_A, B_vals, Omega_poles, pole_indices, bounds,
                    phase_real, E_ref_A, E_ref_B, load, g_load, t_node, active_count)
    else:
        q_mu_sharding = NamedSharding(mesh_xy, P(None, "x", "y"))
        # On the q wedge W(τ) is read by the pair-transpose rule: an antiunitary
        # row takes the tile built from the conjugated residues (the fitted
        # fields are Hermitian; the time factor is not conjugated).
        partner_needed = False
        if q_wedge is not None:
            _pair = dataclasses.replace(q_wedge, values=None, load=None, trs_rule="pair_transpose")
            partner_needed = bool(np.any(np.asarray(_pair.load_tables(mesh_xy).trs)))

        @jax.jit
        def _tau(
            psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
            E_A, mask_A, B_poles, Omega_poles, pole_indices, bounds,
            phase_real, E_ref_A, E_ref_B, g_load, t_node, active_count=None,
        ):
            # ``g_load``: the Green kconv call's placed tables on the q wedge
            # (:func:`sigma_kconv_tables`), ``None`` otherwise.
            B_vals, load = _wedge_residues(B_poles)
            if partner_needed:
                W_t, W_pt = build_shared_w_tau(
                    B_vals, Omega_poles, pole_indices, bounds,
                    phase_real, E_ref_B, t_node, active_count, with_partner=True)
                W_t = jax.lax.with_sharding_constraint(W_t, q_mu_sharding)
                W_pt = jax.lax.with_sharding_constraint(W_pt, q_mu_sharding)
            else:
                W_t = jax.lax.with_sharding_constraint(
                    build_shared_w_tau(
                        B_vals, Omega_poles, pole_indices, bounds,
                        phase_real, E_ref_B, t_node, active_count),
                    q_mu_sharding)
                W_pt = None
            return sigma_kij(
                psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                E_A, mask_A, E_ref_A, t_node, W_t, W_pt, load,
                *(() if g_load is None else (g_load,)))

    _tau.price = sigma_pass_price(sigma_kij)
    _tau._uses_face_summa = bool(
        getattr(sigma_kij, "_uses_face_summa", sum_layout == "face")
    )
    # The resolved spatial program owns all geometry/provider identity.
    # Never publish a kernel built around a caller's spatial kernel.
    if _sigma_kij is None:
        _sigma_shared_tau_kernel_cache[sigma_kij] = _tau
    return _tau
