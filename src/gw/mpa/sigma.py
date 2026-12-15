"""MPA correlation self-energy Sigma_c(omega) integration driver and facade."""
from __future__ import annotations

import contextlib
import dataclasses
import gc
import math
from dataclasses import replace
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from common import timing
from common.collectives import device_put_process_local, device_put_process_local_cached
from common.log import get_logger
from common.progress import LoopProgress
from common.units import RYD_TO_EV
from file_io.restart_bundle import (
    PoleReader,
    open_pole_reader,
    validate_fit_store,
)
from gw import quadrature_log
from gw.efermi import occupation_floor_reach_ry
from gw.ppm_accumulators import DeviceOmegaAccumulator, _run_priced
from gw.ppm_sigma import BandCountCube, SigmaOmegaResult, _residue_for_space, sigma_band_axis
from gw.ppm_tau_kernel import get_shared_sigma_tau_kernel
from gw.ppm_windows import branches_for_omega_grid
from gw.sigma_box_plan import (
    RUN_SCOPE,
    augment_tangential_pole_summaries,
    crossing_pole_edges,
    plan_sigma_windows,
    pole_edge_selectors,
    sigma_rule_scope,
)
from runtime.padding import pad_to_axis

from .poles import DiskPoleSource
from .sigma_pole_source import (
    _POLE_SOURCE_TYPES,
    MemoryPoleSource,
    _SpilledPole4DSubtileSource,
    _active_mu_fn,
    _array_all_finite,
    _augment_mpa_pole_summaries,
    _census_pole_chunk,
    _concat_p_axis_4d_program,
    _cpu_pool_workers,
    _geometry_residue,
    _logical_mu_fn,
    _merge_pole_summary,
    _nonzero_mask_finite,
    _pad_chunk_has_nonzero,
    _q_host_spill_row_slab,
    _q_host_spill_subtile_2d,
    _refuse_nonfinite_pole_slab,
    _slice_1pq_4d_program,
    _slice_pole_4d_subtile,
    _slice_pole_4d_subtile_program,
    _validate_pole_chunk,
    _zero_and_validate_pole_chunk,
)
from .sigma_synthesis_tau import (
    _SYNTHESIS_TAU,
    SynthesisTau,
    _SigmaWindowSpec,
    _band_count_reduce,
    _band_count_rows_fn,
    _batch_rows,
    _build_on_shell_reduce,
    _build_scalar_row_synthesis_tau,
    _build_scalar_subtile_2d_synthesis_tau,
    _build_scalar_synthesis_tau,
    _build_scalar_windowed_synthesis_tau,
    _compile_synthesis_with_overlap,
    _on_shell_local_reduce,
    _on_shell_reduce,
    _pack_pole_fields,
    _padded_sigma_faces,
    _prepare_batch_window_meta,
    _prepare_synth_window_meta,
    _sigma_face_panel_count,
    _sigma_window_spec,
    _sigma_window_table,
    _unique_synthesis_branches,
    _window_parent_inputs,
    _window_selector,
    _window_selector_cached,
)
from .sigma_tangential import (
    _SYNTHESIS_PROGRAMS,
    _W_LOAD_TRS,
    _W_LOADS,
    _W_PAIR_TILES,
    _WINDOW_AHEAD,
    WSynthesis,
    _admit,
    _band_fence,
    _build_tangential_window_realizer,
    _chunk_major,
    _clear_window_ahead,
    _default_format,
    _default_layout,
    _drain_and_compile_windows,
    _face_factor_format,
    _face_factor_panel,
    _lg_project_csr_tables,
    _lg_segments,
    _lg_stabilizers,
    _numeric_table,
    _require_local_maps,
    _slice_tangential_col_factor_program,
    _squeeze_component_zero,
    _start_window_compile_ahead,
    _static_key,
    _synthesis_program,
    _tangential_at_rows,
    _tangential_contract,
    _tangential_contract_local,
    _tangential_factor_specs,
    _tangential_fixed_q_policy,
    _tangential_lg_cuts,
    _tangential_local_price,
    _tangential_memory_schedule,
    _tangential_omega0_weights,
    _tangential_panel_cost,
    _tangential_panel_realizer,
    _tangential_panel_tables,
    _tangential_q_wedge,
    _tangential_resident_bytes,
    _tangential_row_realizer,
    _tangential_static_key,
    _tangential_subtile_realizer,
    _tangential_w_synthesis,
    _tangential_weights,
    _unfenced,
    _w_extents,
    _w_orientation,
    _window_compiled_key,
    clear_w_loads,
    synthesize_tangential_parents,
    synthesize_tangential_row_window,
    tangential_panel_route,
    tangential_row_window,
    tangential_static_wc,
)
from .sigma_windows import (
    summarize_sigma_poles,
    summarize_tangential_poles,
    tangential_frequencies,
)

log = get_logger("gw")


def _bounded_pole_batch_size(value):
    size = int(value)
    if not 1 <= size <= 8:
        raise ValueError("MPA pole_batch_size must be in [1, 8]")
    return size


def choose_sigma_pole_slabs(
    *,
    mesh_xy,
    kgrid,
    k_unfold_plan,
    q_wedge,
    face_shape,
    face_band_extent,
    n_q_pole: int,
    n_p_batch: int,
    has_odd: bool,
    omega_is_complex: bool,
    F_bytes: float,
    budget_bytes: float | None = None,
    live_room_bytes: float | None = None,
    poles_on_host: bool = False,
    poles_can_spill: bool = True,
    is_tangential_synth: bool = False,
    tangential_has_row_window: bool = False,
    tangential_row_w_extra_col: float = 0.0,
    tangential_row_w_extra_const: float = 0.0,
    extra_row_cuts_fn=None,
    extra_col_cuts_fn=None,
    _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
):
    """Choose an automatic 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` or 1D ``"face"`` pole-slab plan for Sigma.

    3-step zero-knob cascade on GPU (when both row and column orbit tables exist):
      1. If ``1×1`` resident ``"axis"`` (``conj_b=True``) + full poles (or
         tangential W-synthesis work) fits ``room_before_poles``, return
         ``None`` (``1×1`` resident ``"axis"``).
      2. Search ``(N_mu, N_nu)`` with ``1 <= N_nu <= N_mu`` minimizing
         ``(N_mu * N_nu, N_nu, N_mu)`` such that
         ``psi_left(S_mu) + psi_right(S_nu) + proj(S_mu, S_nu) + poles(S_mu, S_nu) + pass_tile(R(S_nu)) <= 0.90 * room_before_poles``,
         then verify the actual orbit-aligned partition against ``room_before_poles``.
      3. If even max orbit-aligned ``(N_mu, N_nu)`` cannot fit (e.g. indivisible
         cubic orbit floor or ``len(col_cuts) == 0`` with huge ``N_b``), fall
         back cleanly to ``"face"`` (with 1D ``K`` row-slabs for pole stores,
         or 1D ``row_window`` for tangential synthesis).

    Hard CPU guard: on CPU (``mesh_platform(mesh_xy) == 'cpu'``), ALWAYS returns
    ``None`` unless internal test-only ``_force_pole_slabs`` or ``_force_subtile_2d``
    is explicitly passed.
    """
    from distrib_la import mesh_platform
    from common.fft_helpers import kconv_backend, klead_unfold_scratch_bytes
    from gw.greens_function_kernel import has_antiunitary_rows, sigma_kconv_scratch
    from gw.ppm_tau_kernel import (
        SigmaSubTile2DPlan, _sigma_row_bytes,
        plan_sigma_pole_slabs, plan_sigma_subtile_2d, sigma_pass_bytes, sigma_row_plan,
    )
    from gw.subtile_stream import SubTile2DGrid, build_subtile_2d_grid, orbit_cuts, plan_windows
    from common.gpu_utils import device_budget_bytes

    platform = str(mesh_platform(mesh_xy)).upper()
    if _force_subtile_2d is None and _force_pole_slabs is None and platform == "CPU":
        return None

    kgrid_t = tuple(int(v) for v in kgrid)
    nk = int(np.prod(kgrid_t))
    _, nb, n_rmu, ns = (int(v) for v in face_shape)
    nb_sig = nb if face_band_extent is None else int(face_band_extent)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows = max(1, n_rmu // px)
    local_cols = max(1, n_rmu // py)

    if _force_pole_slabs is not None and _force_subtile_2d is None:
        target_k = min(local_rows, int(_force_pole_slabs))
        if is_tangential_synth or local_rows < 2 or target_k <= 1:
            return None
        return plan_sigma_pole_slabs(
            k_unfold_plan=k_unfold_plan,
            q_wedge=q_wedge,
            face_shape=face_shape,
            face_band_extent=face_band_extent,
            mesh_xy=mesh_xy,
            kgrid=kgrid,
            target_slabs=target_k,
        )

    n_parent = int(k_unfold_plan.n_parent)
    g_tables = k_unfold_plan.unfold_load_tables()
    pair = dataclasses.replace(q_wedge, values=None, load=None, trs_rule="pair_transpose")
    w_tables = pair.load_tables(mesh_xy)
    n_w = int(w_tables.n_parent)
    partner = int(has_antiunitary_rows(k_unfold_plan))
    backend = kconv_backend(mesh_xy, kgrid_t)
    use_fused_w = (backend == "mathdx")
    g_rsrc = getattr(g_tables, "rsrc", None)
    w_rsrc = getattr(w_tables, "rsrc", None)
    has_2d_tables = (g_rsrc is not None and w_rsrc is not None)

    row_cuts_cache: list[int] | None = None
    col_cuts_cache: list[int] | None = None

    def _get_row_cuts() -> list[int]:
        nonlocal row_cuts_cache
        if row_cuts_cache is None:
            rc = set(orbit_cuts(g_tables.lsrc, px, ns)) & set(orbit_cuts(w_tables.lsrc, px, 1))
            if extra_row_cuts_fn is not None:
                rc &= set(extra_row_cuts_fn())
            row_cuts_cache = sorted(rc)
        return row_cuts_cache

    def _get_col_cuts() -> list[int]:
        nonlocal col_cuts_cache
        if col_cuts_cache is None:
            if not has_2d_tables:
                col_cuts_cache = []
            else:
                cc = set(orbit_cuts(g_rsrc, py, ns)) & set(orbit_cuts(w_rsrc, py, 1))
                if extra_col_cuts_fn is not None:
                    cc &= set(extra_col_cuts_fn())
                col_cuts_cache = sorted(cc)
        return col_cuts_cache

    def _row_w_extra(s_cols: int) -> int:
        if not is_tangential_synth:
            return 0
        return int(math.ceil(
            float(tangential_row_w_extra_col) * float(s_cols) + float(tangential_row_w_extra_const)
        ))

    def _row_plan_for(s_cols: int, cuts_fn):
        if not is_tangential_synth:
            return sigma_row_plan(
                nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
                n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
                fused_w=use_fused_w, cuts=cuts_fn, nu_override=int(s_cols),
            )
        row_b = _sigma_row_bytes(
            nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
            ns=ns, nu=int(s_cols), partner=partner, static=False, fused_w=use_fused_w,
        ) + _row_w_extra(int(s_cols))
        return plan_windows(local_rows, row_b, cuts_fn)

    def _build_subtile_2d(req_r: int, req_c: int):
        if not is_tangential_synth and extra_row_cuts_fn is None and extra_col_cuts_fn is None:
            return plan_sigma_subtile_2d(
                k_unfold_plan=k_unfold_plan,
                q_wedge=q_wedge,
                face_shape=face_shape,
                face_band_extent=face_band_extent,
                mesh_xy=mesh_xy,
                kgrid=kgrid_t,
                target_row_slabs=int(req_r),
                target_col_slabs=int(req_c),
                sum_layout="axis",
                subtile_psi=True,
                row_cuts=_get_row_cuts(),
                col_cuts=_get_col_cuts() if has_2d_tables else None,
            )
        grid = build_subtile_2d_grid(
            local_rows,
            local_cols,
            target_row_slabs=int(req_r),
            target_col_slabs=int(req_c),
            row_cuts=_get_row_cuts,
            col_cuts=(_get_col_cuts if has_2d_tables else None),
            row_plan_fn=_row_plan_for,
        )
        if grid is None:
            return None
        return SigmaSubTile2DPlan(
            **{f.name: getattr(grid, f.name) for f in dataclasses.fields(SubTile2DGrid)},
            sum_layout="axis",
            subtile_psi=True,
        )

    if _force_subtile_2d is not None:
        req_r, req_c = int(_force_subtile_2d[0]), int(_force_subtile_2d[1])
        if (req_r <= 1 and req_c <= 1) or (req_r > 1 and local_rows < 2 and req_c <= 1):
            return None
        return _build_subtile_2d(min(local_rows, max(1, req_r)), min(local_cols, max(1, req_c)))

    budget = float(device_budget_bytes()) if budget_bytes is None else float(budget_bytes)
    ranks = max(1, int(mesh_xy.size))

    from ffi.fft import rocm_kbox_target
    _stores_in_kern = (
        backend == "mathdx"
        or rocm_kbox_target(mesh_xy, kgrid_t, "kconv_klead_unfold", ns) is not None
    )

    def _scratch_for(nu_val: int):
        return lambda rows: (
            klead_unfold_scratch_bytes(kgrid_t, ns, int(rows) * int(nu_val), fused_w=True)
            if use_fused_w
            else sigma_kconv_scratch(kgrid=kgrid_t, ns=ns, rows=rows, n_right=int(nu_val), mesh=mesh_xy)
        )

    # TRS GN/HL-PPM: Omega (8 B) + B (16 B) = 24 B/elem = 1.5*QM.
    # Non-TRS (ordered): Omega (8 B) + B (16 B) + B_odd (16 B) + B_branch (16 B) = 56 B/elem = 3.5*QM.
    # Tangential synthesis: low-rank factors already live in F_bytes -> pole_bytes = 0.
    if is_tangential_synth:
        pole_bytes = 0.0
    else:
        elem_bytes = (16.0 if omega_is_complex else 8.0) + (48.0 if has_odd else 16.0)
        pole_bytes = (
            elem_bytes * float(n_p_batch) * float(n_q_pole) * float(n_rmu) * float(n_rmu)
            / float(ranks)
        )
    if live_room_bytes is not None:
        live_room = max(0.0, float(live_room_bytes))
    elif (poles_on_host or is_tangential_synth) and budget_bytes is None:
        from lxkit import memory as _mem
        live_room = float(_mem.room(bucketed=False)) if _mem.run() else None
    else:
        live_room = None
    room_before_poles = (
        min(budget - float(F_bytes), live_room)
        if live_room is not None
        else (budget - float(F_bytes))
    )

    R_1x1, win_1x1 = _row_plan_for(local_cols, _get_row_cuts)

    effective_live = (
        max(float(F_bytes), float(budget) - live_room)
        if live_room is not None else float(F_bytes)
    )
    headroom_target = max(0.0, 0.84 * float(budget) - effective_live)
    gate_1x1 = min(0.90 * max(0.0, room_before_poles), headroom_target)

    if has_2d_tables:
        # Stage 1: check 1x1 resident "axis" (conj_b=True on CUDA/ROCm) + full poles
        # (or tangential synthesis W work) against the 84% headroom / 90% room pre-gate
        # so near-budget decks try 2D sub-tiles before settling for 1x1 axis.
        axis_1x1 = sigma_pass_bytes(
            nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
            n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
            R=R_1x1, passes=len(win_1x1), sum_layout="axis",
            stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w,
            conj_on_load=True, scratch=_scratch_for(local_cols),
        )
        if is_tangential_synth:
            w_1x1_extra = (
                float(R_1x1) * float(_row_w_extra(local_cols))
                if tangential_has_row_window
                else float(_W_PAIR_TILES) * 16.0 * float(n_q_pole) * float(n_rmu) * float(n_rmu) / float(ranks)
            )
            need_axis_1x1 = w_1x1_extra + float(axis_1x1["new"])
        else:
            need_axis_1x1 = pole_bytes + float(axis_1x1["new"])
        if need_axis_1x1 <= gate_1x1:
            return None

        # Stage 2: 2D (N_mu, N_nu) sub-tile "axis" search with N_nu <= N_mu,
        # minimizing (N_mu * N_nu, N_nu, N_mu) via shared select_subtile_2d_grid.
        if room_before_poles > 0.0:
            from gw.subtile_stream import select_subtile_2d_grid

            row_cuts = _get_row_cuts()
            col_cuts = _get_col_cuts()
            row_plan_cache: dict[int, tuple[int, int]] = {}
            pinned_poles = 0.0 if (is_tangential_synth or poles_on_host or poles_can_spill) else pole_bytes

            def _need_est(est_sm: int, est_sn: int) -> float:
                rp = row_plan_cache.get(est_sn)
                if rp is None:
                    r_e, w_e = _row_plan_for(est_sn, lambda: row_cuts)
                    rp = row_plan_cache[est_sn] = (int(r_e), len(w_e))
                r_est, p_est = rp
                r_est = min(int(r_est), int(est_sm))
                p_est = min(int(p_est), max(1, -(-int(est_sm) // max(1, r_est))))
                pass_est = sigma_pass_bytes(
                    nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
                    n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
                    R=r_est, passes=p_est, sum_layout="axis",
                    stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w,
                    conj_on_load=True, local_rows_override=est_sm, nu_override=est_sn,
                    scratch=_scratch_for(est_sn),
                )
                extra_est = (
                    float(r_est) * float(_row_w_extra(est_sn))
                    if is_tangential_synth
                    else (
                        pinned_poles
                        + pole_bytes * (float(est_sm) / float(local_rows)) * (float(est_sn) / float(local_cols))
                    )
                )
                return extra_est + float(pass_est["new"])

            def _verify_act(cand) -> float:
                pass_act = sigma_pass_bytes(
                    nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
                    n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
                    R=cand.R, passes=cand.W_max, sum_layout="axis",
                    stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w,
                    conj_on_load=True, local_rows_override=cand.S_rows, nu_override=cand.S_cols,
                    scratch=_scratch_for(cand.S_cols),
                )
                extra_act = (
                    float(cand.R) * float(_row_w_extra(cand.S_cols))
                    if is_tangential_synth
                    else (
                        pinned_poles
                        + pole_bytes
                        * (float(cand.S_rows) / float(local_rows))
                        * (float(cand.S_cols) / float(local_cols))
                    )
                )
                return extra_act + float(pass_act["new"])

            chosen = select_subtile_2d_grid(
                local_rows,
                local_cols,
                need_bytes_fn=_need_est,
                room_bytes=room_before_poles,
                safety=0.90,
                max_slabs=32,
                max_row_slabs=len(row_cuts) + 1,
                max_col_slabs=len(col_cuts) + 1,
                ns=ns,
                build_fn=_build_subtile_2d,
                verify_need_fn=_verify_act,
                headroom_target_bytes=headroom_target,
            )
            if chosen is not None:
                return chosen
        if need_axis_1x1 <= room_before_poles:
            return None

    if is_tangential_synth:
        # Stage 3 for tangential: no 1D host pole slabs; fall back cleanly to
        # existing "face" + 1D row_window synthesis.
        return None

    # Stage 3: Clean fallback to "face" (with 1D K row-slabs if full poles don't fit).
    price = sigma_pass_bytes(
        nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
        n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
        R=R_1x1, passes=len(win_1x1), sum_layout="face",
        stores_rows_in_kernel=_stores_in_kern,
        fused_w=use_fused_w,
        scratch=_scratch_for(local_cols),
    )
    from gw.subtile_stream import face_pole_k_slabs

    pass_need = float(price["new"])
    target_k = face_pole_k_slabs(
        local_rows, pole_bytes, pass_need, room_before_poles, gate_1x1=gate_1x1,
    )
    if target_k is None:
        return None
    return plan_sigma_pole_slabs(
        k_unfold_plan=k_unfold_plan,
        q_wedge=q_wedge,
        face_shape=face_shape,
        face_band_extent=face_band_extent,
        mesh_xy=mesh_xy,
        kgrid=kgrid,
        target_slabs=target_k,
    )


def _integrate_sigma_batches(
    wfns,
    batches,
    n_poles,
    plan,
    request,
    meta,
    mesh_xy,
    *,
    pole_batch_size,
    brackets=None,
    band_counts=None,
    odd_residue_off=False,
    w_synthesis=None,
    tau_kernel_factory=None,
    q_wedge=None,
    tau_capacity=None,
    omega_grid_ry=None,
    keep_branches=False,
    matrix_counts=None,
    print_fn,
    consume_poles=False,
    owns_batches=False,
    already_packed=False,
    sector_label=None,
    host_pole_source=None,
    pole_meta=None,
    _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
):
    """One spatial executor for streamed fit slabs: one executable per window.

    Each planned window runs its τ nodes in one device ``fori_loop``
    (:meth:`DeviceOmegaAccumulator.integrate_window`).  A tangential model
    (``w_synthesis``, a :class:`WSynthesis`) synthesizes W(τ) inside that
    body through :class:`SynthesisTau`: the scalar route over the shared
    ``sigma_kij``, a photon sector over its own spatial kconv call
    (``tau_kernel_factory``).

    ``q_wedge``: the slabs are on the q wedge (GN-PPM, owner 2026-09-25);
    W(τ) is built on the wedge and read by the Sigma convolution through the
    wedge's unfold tables (mathdx mode 9), whose device tables ride the
    residue argument. A full-zone scalar source uses the identity table of
    the same row owner; this changes neither source storage nor its read.

    ``request`` (``gw.ppm_sigma.OnShellRequest``): the sweep folds the on-shell
    pair and diagonal slots (``gw.ppm_accumulators``) at its energies; its
    frequency list is the one the windows were planned on.  The result is an
    ``OnShellSigma`` (no brackets) or a ``BandCountCube``.  ``request`` None
    (``sigma_omega_grid_debug``) folds Sigma_c onto ``omega_grid_ry``: the
    result is the ``(n_omega, nk, nb, nb)`` cube or a grid ``BandCountCube``.

    ``keep_branches``: keep the causal branch axis.  Every planned window
    belongs to one branch (``row.space``: ``"cond"``, the particle branch of
    weight 1 - f, or ``"val"``, the hole branch of weight f); each branch folds
    into its own accumulator, so the sweep is the same one sweep (the same
    windows, nodes and compiled runner; one more output buffer per branch) and
    ``SigmaOmegaResult.branches`` maps each space to its Sigma, of the same
    type as ``sigma_c_kij``, which is then their sum
    (docs/theory/td_agw_dynamical.md §1.5: the out- and in-scattering rates
    are the branches' anti-Hermitian parts).  False is the incumbent single
    accumulator, bit for bit."""
    # Band fences are profiling boundaries (see ``_unfenced``).  This executor
    # is shared with the incumbent elementwise-MPA route (``w_synthesis is
    # None``), which is never fenced whatever a harness has installed.
    synthesis = w_synthesis is not None
    fence = _band_fence if synthesis else _unfenced
    fence('tau.setup', sync_ranks=timing.stage_sync())
    with timing.section('tau.setup'):
        scalar_subtile = tau_kernel_factory is None
        can_defer = scalar_subtile or bool(getattr(tau_kernel_factory, "_supports_defer_finish", False))
        spec = _sigma_window_spec(
            wfns, plan, request, omega_grid_ry, mesh_xy, brackets=brackets,
            matrix_counts=matrix_counts, scalar_subtile=scalar_subtile,
            tau_capacity=tau_capacity, defer_ok=can_defer)
        sigma_axis, brackets, bracketed = spec.sigma_axis, spec.brackets, spec.bracketed
        face_kwargs, k_unfold_plan = spec.face_kwargs, spec.k_unfold_plan
        spatial_shape, output_sharding = spec.spatial_shape, spec.output_sharding
        defer_finish = spec.defer_finish
        tau_capacity = spec.tau_capacity
        psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn = _padded_sigma_faces(wfns, sigma_axis)
        if scalar_subtile and not synthesis and q_wedge is None:
            # Full-zone scalar residues use the same bounded row owner as an irreducible wedge.
            from symmetry_maps import QirrOperator
            n_mu = int(face_kwargs["face_shape"][2])
            n_q = int(np.prod((meta.nkx, meta.nky, meta.nkz)))
            q_wedge = dataclasses.replace(QirrOperator.whole_zone(
                jax.ShapeDtypeStruct((n_q, n_mu, n_mu), jnp.complex128)), values=None)
        subtile_faces = ((psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)
                         if scalar_subtile else None)
        if synthesis and not scalar_subtile:
            # Photon sectors retain their own existing axis-layout contract.
            from gw.subtile_stream import green_operand_program
            psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn = green_operand_program(mesh_xy, "axis")(
                psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)

        def new_accumulator():
            if request is None:
                return _grid_accumulator(spec.omega, spatial_shape, output_sharding,
                                         brackets if bracketed else None,
                                         sigma_axis, mesh_xy)
            return DeviceOmegaAccumulator(
                request, carrier=sigma_axis.carrier, sharding=output_sharding,
                reduce=spec.reduce_fn, deferred_reduce=spec.deferred_reduce,
                shape=spec.acc_shape)
        # keep_branches: one total per causal branch, both always present.
        accumulators = ({space: new_accumulator() for space in BRANCH_SPACES}
                        if keep_branches else None)
        accumulator = (new_accumulator() if accumulators is None
                       else accumulators[BRANCH_SPACES[0]])

        kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
        slab_plan = None
        if scalar_subtile:
            _ranks = max(1, int(mesh_xy.size))
            _py_f = max(1, int(mesh_xy.shape["y"]))
            _wf_lay = str(getattr(wfns, "layout", "face") or "face")
            _seen_f: set[int] = set()
            _F_bytes = 0.0
            for _a in (psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn):
                if _a is not None and id(_a) not in _seen_f:
                    _seen_f.add(id(_a))
                    _sh_a = getattr(_a, "sharding", None)
                    if _sh_a is not None and hasattr(_sh_a, "shard_shape"):
                        _F_bytes += float(int(np.prod(_sh_a.shard_shape(_a.shape))) * int(_a.dtype.itemsize))
                    else:
                        _div_a = _py_f if _wf_lay == "axis" else _ranks
                        _F_bytes += float(int(_a.size) * int(_a.dtype.itemsize)) / float(_div_a)
            if not synthesis:
                _pm = pole_meta
                if _pm is None and host_pole_source is not None:
                    _pm = dict(
                        n_q=int(host_pole_source.ledger["n_q"]),
                        has_odd=(host_pole_source.B_odd is not None),
                        omega_is_complex=bool(
                            np.issubdtype(np.dtype(host_pole_source.Omega.dtype), np.complexfloating)
                        ),
                    )
                if _pm is not None or _force_pole_slabs is not None or _force_subtile_2d is not None:
                    _needs_pack = (
                        not already_packed
                        and getattr(meta, "mu_basis", None) is not None
                        and not getattr(meta.mu_basis, "is_identity", False)
                    )
                    slab_plan = choose_sigma_pole_slabs(
                        mesh_xy=mesh_xy,
                        kgrid=kgrid,
                        k_unfold_plan=k_unfold_plan,
                        q_wedge=q_wedge,
                        face_shape=face_kwargs["face_shape"],
                        face_band_extent=face_kwargs.get("face_band_extent"),
                        n_q_pole=int((_pm or {}).get("n_q", int(q_wedge.full_rows.size))),
                        n_p_batch=min(int(n_poles), int(pole_batch_size)),
                        has_odd=bool((_pm or {}).get("has_odd", False)),
                        omega_is_complex=bool((_pm or {}).get("omega_is_complex", False)),
                        F_bytes=_F_bytes,
                        poles_on_host=bool(
                            host_pole_source is not None
                            and (getattr(host_pole_source, "disk_backed", False) or not _needs_pack)
                        ),
                        poles_can_spill=bool(host_pole_source is not None or consume_poles or owns_batches),
                        _force_pole_slabs=_force_pole_slabs,
                        _force_subtile_2d=_force_subtile_2d,
                    )
            else:
                _tan_sub = getattr(w_synthesis, "_subtile_synth", None)
                _tan_qw = getattr(w_synthesis, "q_wedge", None)
                if _tan_sub is not None and _tan_qw is not None:
                    _tan_res_bytes = float(sum(
                        int(a.addressable_shards[0].data.nbytes)
                        for a in jax.tree.leaves(w_synthesis.resident_operands())
                    ))
                    _b_max = max(int(p["count"]) for p in _tan_sub["panels"])
                    _w_extra_col = max(0.0, _W_PAIR_TILES - 2.0) * 16.0 * float(_b_max)
                    _w_extra_const = (
                        16.0 * float(_b_max) * float(_tan_sub["width"])
                        if _tan_sub["layout"] == "axis" else 0.0
                    )
                    _tan_nq = int(_tan_sub["nq"])
                    _tan_hdr = _tan_sub["header"]
                    slab_plan = choose_sigma_pole_slabs(
                        mesh_xy=mesh_xy,
                        kgrid=kgrid,
                        k_unfold_plan=k_unfold_plan,
                        q_wedge=_tan_qw,
                        face_shape=face_kwargs["face_shape"],
                        face_band_extent=face_kwargs.get("face_band_extent"),
                        n_q_pole=_tan_nq,
                        n_p_batch=1,
                        has_odd=False,
                        omega_is_complex=False,
                        F_bytes=_F_bytes + _tan_res_bytes,
                        is_tangential_synth=True,
                        tangential_has_row_window=(getattr(w_synthesis, "_row_synth", None) is not None),
                        tangential_row_w_extra_col=_w_extra_col,
                        tangential_row_w_extra_const=_w_extra_const,
                        extra_row_cuts_fn=lambda: _tangential_lg_cuts(
                            meta, _tan_hdr, (0, _tan_nq), mesh_xy=mesh_xy, axis="x"),
                        extra_col_cuts_fn=lambda: _tangential_lg_cuts(
                            meta, _tan_hdr, (0, _tan_nq), mesh_xy=mesh_xy, axis="y"),
                        _force_subtile_2d=_force_subtile_2d,
                    )
            if slab_plan is not None:
                from gw.production_report import log_stage_row
                if slab_plan.is_2d_axis:
                    log_stage_row(
                        "layout",
                        f"axis ({slab_plan.n_row_slabs}x{slab_plan.n_col_slabs} sub-tiles, "
                        f"S={slab_plan.S_rows}x{slab_plan.S_cols}, R={slab_plan.R})",
                    )
                    log.debug(
                        f"  Sigma 2D sub-tile axis: {slab_plan.n_row_slabs}x{slab_plan.n_col_slabs} "
                        f"(S={slab_plan.S_rows}x{slab_plan.S_cols}, R={slab_plan.R}, W_max={slab_plan.W_max})"
                    )
                else:
                    log_stage_row(
                        "pole staging",
                        f"{slab_plan.n_slabs}-slab host poles "
                        f"(S_rows={slab_plan.S_rows}, R={slab_plan.R})",
                    )
                    log.debug(
                        f"  Sigma pole-store host staging: K={slab_plan.n_slabs} slabs "
                        f"(S_rows={slab_plan.S_rows}, R={slab_plan.R}, W_max={slab_plan.W_max})"
                    )
        is_subtile_2d_axis = (slab_plan is not None and slab_plan.is_2d_axis)
        if subtile_faces is not None and not is_subtile_2d_axis:
            # Overlap Green operand placement XLA compile with sweep/window setup.
            # Even with K-slab host poles, prepare_green_operands may still admit
            # "axis" layout when the smaller slab pole store frees enough HBM.
            from gw.subtile_stream import _compiled_green_placement
            _compiled_green_placement(mesh_xy, "axis", subtile_faces, ahead=True)

        def scalar_tau(sum_layout, prepared):
            if not synthesis:
                return get_shared_sigma_tau_kernel(
                    mesh_xy=mesh_xy, kgrid=kgrid, brackets=brackets,
                    q_wedge=q_wedge, sum_layout=sum_layout,
                    defer_finish=defer_finish,
                    pole_slab_spec=(None if slab_plan is None else slab_plan.spec),
                    **face_kwargs)
            if is_subtile_2d_axis:
                return _build_scalar_subtile_2d_synthesis_tau(
                    spec, w_synthesis, prepared, slab_plan, meta, mesh_xy)
            return _build_scalar_synthesis_tau(spec, w_synthesis, prepared, sum_layout, meta, mesh_xy)

        tau_kernel = (
            None if scalar_subtile else
            (tau_kernel_factory(w_synthesis, sigma_axis, defer_finish=defer_finish)
             if getattr(tau_kernel_factory, "_supports_defer_finish", False)
             else tau_kernel_factory(w_synthesis, sigma_axis)))
        q_pair = (None if q_wedge is None else dataclasses.replace(
            q_wedge, values=None, load=None, trs_rule="pair_transpose").with_load(mesh_xy))
        g_load = None
        if q_wedge is not None and scalar_subtile and not synthesis:
            from gw.ppm_tau_kernel import sigma_kconv_tables
            g_load = sigma_kconv_tables(mesh_xy, k_unfold_plan)
        small = spec.rep_sharding
        window_table = counter = None
        window_index = 0
        if synthesis:
            window_table = _sigma_window_table(accumulator, w_synthesis, plan, tau_capacity)
            counter = accumulator.window_counter()
            if request is not None:
                log.debug(f"  Sigma window table: {len(window_table.nodes)} windows, "
                         f"{window_table.nbytes / 2**20:.2f} MiB per device")

        n_sweeps = n_tau = 0
        batch_size = int(pole_batch_size)
        sweep_started = False
        max_b = max_d = 0.0
        # The same bar as the zeta fit and the W roles (common.progress); the
        # step count is exact because window/batch membership is a pure function
        # of the pole ranges the sweep will visit.  Owner request 2026-09-03.
        total_tau = 0
        if synthesis:
            # A synthesis finishes W inside each τ node: its q/K panels are
            # storage work, never additional state-pole product windows.
            total_tau = sum(len(np.asarray(row.window.nodes.t)) for row in plan)
            if slab_plan is not None:
                total_tau *= int(slab_plan.n_slabs)
        else:
            for _lo in range(0, int(n_poles), batch_size):
                _batch = tuple(range(_lo, min(_lo + batch_size, int(n_poles))))
                for _row in plan:
                    if _batch_rows(_row, _batch) is not None:
                        total_tau += len(np.asarray(_row.window.nodes.t))
            if slab_plan is not None:
                total_tau *= int(slab_plan.n_slabs)
        _sec_tag = f" [{sector_label}]" if sector_label else ""
        if slab_plan is not None:
            _sweep_title = (
                f"Sigma_c PPM ({slab_plan.n_slabs}-slab){_sec_tag}"
                if (not synthesis and int(n_poles) == 1)
                else f"Sigma_c full-freq ({slab_plan.n_slabs}-slab){_sec_tag}"
            )
        else:
            _sweep_title = (
                f"Sigma_c(omega) PPM frequency integration{_sec_tag}"
                if (not synthesis and int(n_poles) == 1)
                else f"Sigma_c(omega) full-frequency integration{_sec_tag}"
            )
        progress = LoopProgress(
            max(1, total_tau), title=_sweep_title,
            item_name="quadrature node", max_updates=10)
        progress.start()

    def _run_batch_windows(lo, width, Omega_cur, B_cur, B_odd_cur,
                           slab_win_dev=None, slab_idx: int | None = None,
                           col_spec_dev=None, prepared_override=None,
                           prepped_windows=None, factors_override=None):
        nonlocal psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn, subtile_faces
        nonlocal tau_kernel, window_index, sweep_started, n_sweeps, n_tau, max_b, max_d
        if B_odd_cur is not None:
            max_b = max(max_b, float(jax.device_get(jnp.max(jnp.abs(B_cur)))))
            max_d = max(max_d, float(jax.device_get(jnp.max(jnp.abs(B_odd_cur)))))
            if odd_residue_off:
                B_odd_cur = jnp.zeros_like(B_odd_cur)
        batch = tuple(range(int(lo), int(lo) + int(width)))
        if prepped_windows is not None and not synthesis:
            iter_items = prepped_windows
        elif prepped_windows is not None and synthesis:
            iter_items = [
                (r, None, None, None, None, None, None, ea_h, sel_h, None, None)
                for (r, ea_h, sel_h) in prepped_windows
            ]
        else:
            iter_items = [(r, None, None, None, None, None, None, None, None, None, None) for r in plan]
        for (row, p_idx_h, bnds_h, ph_r_h, act_h, er_a_h, er_b_h,
             ea_h, sel_h, t_nodes_h, alpha_nodes_h) in iter_items:
            if p_idx_h is None:
                selected = (
                    (row.pole_indices, row.bounds, row.phase_real,
                     np.int32(len(row.pole_indices)))
                    if synthesis else _batch_rows(row, batch))
                if selected is None:
                    continue
            fence('tau.window_arguments', sync_ranks=timing.stage_sync())
            with timing.section('tau.window_arguments'):
                win = row.window
                weight = getattr(row, "band_weight", None)
                if p_idx_h is not None:
                    pole_indices, bounds, phase_real = p_idx_h, bnds_h, ph_r_h
                    active_count, e_ref_a, e_ref_b = act_h, er_a_h, er_b_h
                    E_A_call, selector = ea_h, sel_h
                elif synthesis:
                    # The window's row of the Σ window table, on device behind
                    # the device window counter: no host transfer per window.
                    if window_index >= len(window_table.nodes):
                        raise ValueError("GATE sigma_window_table: a window outside the planned "
                                         "table was visited; want one pass over the plan")
                    t_pad, coeff, n_active, operands, counter_next = accumulator.window_pick(
                        window_table, _counter_box[0])
                    _counter_box[0] = counter_next
                    n_nodes = window_table.nodes[window_index]
                    window_index += 1
                    active_count = operands["active"]
                    e_ref_a, e_ref_b = operands["e_ref_a"], operands["e_ref_b"]
                else:
                    pole_indices, bounds, phase_real, active_count = selected
                    # One of a few window widths: placed once per distinct value.
                    active_count = device_put_process_local_cached(active_count, small)
                    e_ref_a = device_put_process_local_cached(np.float64(win.E_ref_A), small)
                    e_ref_b = device_put_process_local_cached(np.float64(win.E_ref_B), small)
                if ea_h is not None:
                    E_A_call, selector = ea_h, sel_h
                elif p_idx_h is None:
                    interval = win.E_min is not None or win.E_max is not None
                    # Place only the current window's parent support. The host
                    # plan shares branch support and retains no dense mask per
                    # interval; no all-window device bank is constructed either.
                    if (not isinstance(row.E_A, jax.Array)
                            and not isinstance(win.mask_A, jax.Array)
                            and not isinstance(weight, jax.Array)):
                        e_par = np.asarray(k_unfold_plan.parent_rows(row.E_A))
                        m_par = np.asarray(k_unfold_plan.parent_rows(win.mask_A), dtype=bool)
                        E_A_call = device_put_process_local_cached(e_par, small)
                        if interval:
                            lo_b = -np.inf if win.E_min is None else float(win.E_min)
                            hi_b = np.inf if win.E_max is None else float(win.E_max)
                            sel_np = m_par & (e_par > lo_b) & (e_par <= hi_b)
                        else:
                            sel_np = m_par
                        if weight is not None:
                            w_par = np.asarray(
                                k_unfold_plan.parent_rows(weight), dtype=np.float64
                            ).reshape(sel_np.shape)
                            sel_np = sel_np.astype(np.float64) * w_par
                        selector = device_put_process_local(sel_np, small)
                    else:
                        E_A_call, support, parent_weight = _window_parent_inputs(row, k_unfold_plan, small)
                        state_bounds = (operands["state_bounds"] if synthesis else
                                        device_put_process_local_cached(np.asarray((
                                            -np.inf if win.E_min is None else win.E_min,
                                            np.inf if win.E_max is None else win.E_max)), small))
                        selector = _window_selector(weight is not None, interval)(
                            support, E_A_call, parent_weight, state_bounds)
                target = accumulator if accumulators is None else accumulators[row.space]
                if not synthesis:
                    if p_idx_h is None:
                        pole_indices, bounds, phase_real = (
                            device_put_process_local(x, small)
                            for x in (pole_indices, bounds, phase_real))
                    B_branch = _residue_for_space(row.space, B_cur, B_odd_cur, mesh_xy=mesh_xy)
                    if q_wedge is not None:
                        B_branch = dataclasses.replace(q_pair, values=B_branch)

                def arguments(kernel, prepared, space=row.space, _Omega=Omega_cur):
                    xn, yr, xr, yn = prepared
                    if synthesis:
                        return kernel.window_arguments(
                            xn, xr, E_A_call, selector, e_ref_a, e_ref_b, space,
                            operands.get("intervals"),
                            right=((yr, yn) if scalar_subtile else None),
                            factors_override=factors_override,
                            slab_windows=slab_win_dev,
                            col_spec=col_spec_dev)
                    base_args = (xn, yr, xr, yn, E_A_call, selector, B_branch, _Omega,
                                 pole_indices, bounds, phase_real, e_ref_a, e_ref_b, g_load)
                    if slab_win_dev is None:
                        return base_args
                    if col_spec_dev is not None:
                        return (*base_args, slab_win_dev, col_spec_dev)
                    return (*base_args, slab_win_dev)

                if scalar_subtile and tau_kernel is None:
                    from gw.ppm_tau_kernel import sigma_pass_price
                    from gw.subtile_stream import prepare_green_operands

                    if prepared_override is not None:
                        tau_kernel = scalar_tau("axis", prepared_override)
                    else:
                        def build(sum_layout, prepared):
                            kernel = scalar_tau(sum_layout, prepared)
                            if synthesis:
                                programs = _unique_synthesis_branches(
                                    kernel, plan, row.space,
                                    lambda sp: arguments(kernel, prepared, sp))
                                compiled = _compile_synthesis_with_overlap(
                                    kernel,
                                    lambda ov: _drain_and_compile_windows(
                                        target,
                                        [(k, a, t_pad, coeff, n_active, active_count)
                                         for k, a in programs],
                                        antihermitian=(win.project_code == 1), overlap=ov))
                                native = kernel._native
                            else:
                                compiled = [target.integrate_window(
                                    kernel, arguments(kernel, prepared), win.nodes.t, win.nodes.alpha,
                                    active_count=active_count, capacity=tau_capacity,
                                    omega_sign=win.omega_sign, prefactor=win.prefactor,
                                    e_ref_sum=win.E_ref_A + win.E_ref_B,
                                    antihermitian=(win.project_code == 1),
                                    omega_indices=row.omega_idx, omega_values=row.omega_abs,
                                    compile_only=True)]
                                native = int((sigma_pass_price(kernel) or {}).get("scratch", 0))
                            return kernel, compiled, native

                        chosen_layout, prepared, tau_kernel = prepare_green_operands(
                            subtile_faces, mesh_xy, build, label="Sigma",
                            receipt_stage=None if synthesis else "sigma.tau_sweep",
                            materialize_left_face=False)
                        psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn = prepared
                        if synthesis:
                            tau_kernel._right = (psi_coh_yr, psi_proj_yn)
                        subtile_faces = None
                        from gw.production_report import log_stage_row
                        _pr = sigma_pass_price(tau_kernel) or {}
                        _K_rep = 1 if slab_plan is None else int(slab_plan.n_row_slabs)
                        _, _nb_rep, _n_rmu_rep, _ns_rep = (int(v) for v in face_kwargs["face_shape"])
                        _R_rep = int(_pr.get("R", slab_plan.R if slab_plan is not None else _n_rmu_rep // int(mesh_xy.shape["x"])))
                        if chosen_layout == "axis":
                            log_stage_row("layout", f"axis (K={_K_rep}, R={_R_rep})")
                        else:
                            _n_pan = _sigma_face_panel_count(
                                n_parent=int(k_unfold_plan.n_parent), nb=_nb_rep,
                                n_rmu=_n_rmu_rep, ns=_ns_rep, R=_R_rep, mesh_xy=mesh_xy)
                            log_stage_row("layout", f"face (SUMMA, K={_K_rep}, R={_R_rep}, {_n_pan} panels)")
                prepared = (
                    prepared_override if prepared_override is not None
                    else (psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)
                )
                row_kernel = tau_kernel.window_kernel(row.space) if synthesis else tau_kernel
                tau_arguments = arguments(tau_kernel, prepared)
            window_options = dict(
                active_count=active_count, capacity=tau_capacity,
                omega_sign=win.omega_sign, prefactor=win.prefactor,
                e_ref_sum=win.E_ref_A + win.E_ref_B,
                antihermitian=(win.project_code == 1),
                omega_indices=row.omega_idx, omega_values=row.omega_abs,
                overlap=getattr(tau_kernel, "overlap", False))
            target = accumulator if accumulators is None else accumulators[row.space]

            def compile_window(row_kernel=row_kernel, tau_arguments=tau_arguments, ov=None):
                if synthesis:
                    return target.run_window(
                        row_kernel, tau_arguments, t_pad, coeff, n_active, active_count,
                        antihermitian=window_options["antihermitian"],
                        overlap=window_options["overlap"] if ov is None else ov,
                        compile_only=True)
                return target.integrate_window(
                    row_kernel, tau_arguments,
                    win.nodes.t if t_nodes_h is None else t_nodes_h,
                    win.nodes.alpha if alpha_nodes_h is None else alpha_nodes_h,
                    compile_only=True, **window_options)
            if not sweep_started:
                fence('tau.initial_compile_and_probe', sync_ranks=timing.stage_sync())
                with timing.section('tau.initial_compile_and_probe'):
                    if synthesis:
                        programs = _unique_synthesis_branches(
                            tau_kernel, plan, row.space,
                            lambda sp: arguments(tau_kernel, prepared, sp))
                        compiled_all = _compile_synthesis_with_overlap(
                            tau_kernel,
                            lambda ov, _cw=compile_window: [_cw(k, a, ov) for k, a in programs])
                        window_options["overlap"] = tau_kernel.overlap
                        from runtime.aot_memory import aot_kernel_peak_bytes
                        largest = max(range(len(compiled_all)), key=lambda i: int(
                            aot_kernel_peak_bytes(compiled_all[i]).total))
                        tau_kernel.admit(compiled_all[largest], programs[largest][1])
                        del programs
                    else:
                        compile_window(row_kernel, tau_arguments)
                    log.debug(
                        "  MPA Sigma sweep begin: one executable per window "
                        "prewarmed")
                    sweep_started = True
            if synthesis:
                # One executable per window: the node loop runs on device.
                total = target.run_window(
                    row_kernel, tau_arguments, t_pad, coeff, n_active, active_count,
                    antihermitian=window_options["antihermitian"],
                    overlap=window_options["overlap"])
            else:
                if t_nodes_h is not None:
                    t_nodes, alpha_nodes = t_nodes_h, alpha_nodes_h
                else:
                    fence('tau.window_setup', sync_ranks=timing.stage_sync())
                    with timing.section('tau.window_setup'):
                        t_nodes = np.asarray(
                            jax.device_get(win.nodes.t), np.complex128)
                        alpha_nodes = np.asarray(
                            jax.device_get(win.nodes.alpha), np.complex128)
                # One executable per window: the node loop runs on device.
                total = target.integrate_window(
                    row_kernel, tau_arguments, t_nodes, alpha_nodes, **window_options)
                n_nodes = len(t_nodes)
            _step_note = (
                f"slab {slab_idx + 1}/{slab_plan.n_slabs}, "
                f"node {min(total_tau, progress._current + n_nodes)}/{total_tau}"
                if (slab_plan is not None and slab_idx is not None) else None
            )
            progress.step(wait=total, count=n_nodes, note=_step_note)
            n_tau += n_nodes
            n_sweeps += 1
            # Compile-only argument lists/defaults must not pin an old ordered
            # residue branch into the next window's allocation.
            arguments = None
            del compile_window, tau_arguments
            if not synthesis:
                del B_branch

    def _run_subtile_2d_axis_batch(lo, width, *, pole_source=None,
                                   Omega_full=None, B_full=None, B_odd_full=None,
                                   consume_last: bool = False):
        """Execute Col-Outer ``c`` / Row-Inner ``b`` 2D ``(μ_b, ν_c)`` sub-tile ``"axis"``."""
        nonlocal window_index
        from gw.ppm_accumulators import amortized_slab_accumulation
        from gw.subtile_stream import prepare_subtile_2d_gather_programs

        _, _, _, _ns = (int(v) for v in face_kwargs["face_shape"])
        _shared_proj, col_gather, row_gather, proj_xr_src, proj_yn_src, _owned_proj = (
            prepare_subtile_2d_gather_programs(
                wfns, mesh_xy,
                S_rows=slab_plan.S_rows, S_cols=slab_plan.S_cols, ns=_ns,
                proj_nb=int(sigma_axis.carrier), proj_logical=int(sigma_axis.logical),
                shared_proj_ok=True,
                pad_single_face_fn=lambda nmu, _lay: (
                    pad_to_axis(nmu, sigma_axis, axis=1),
                    pad_to_axis(nmu, sigma_axis, axis=1).transpose(0, 2, 3, 1),
                ),
                pad_two_face_fn=lambda mun, nmu, _lay: (
                    pad_to_axis(mun, sigma_axis, axis=3).transpose(0, 3, 1, 2),
                    pad_to_axis(nmu, sigma_axis, axis=1).transpose(0, 2, 3, 1),
                ),
            )
        )
        try:
            if synthesis:
                prepped_wins = _prepare_synth_window_meta(plan, k_unfold_plan, small)
                _tan_sub = w_synthesis._subtile_synth
                _tan_chunked = bool(_tan_sub["chunked"])
                _tan_y_spec = (
                    P(None, *_tan_sub["factor_specs"][1])
                    if _tan_chunked else _tan_sub["factor_specs"][1]
                )
                _tan_y_axis = 2 if _tan_chunked else 1
                _full_factors = w_synthesis.resident_operands()[0]
                _col_factor_slicer = (
                    None if slab_plan.n_col_slabs == 1
                    else _slice_tangential_col_factor_program(
                        mesh_xy, slab_plan.S_cols, _tan_y_spec, _tan_y_axis)
                )
            else:
                batch = tuple(range(int(lo), int(lo) + int(width)))
                prepped_wins = _prepare_batch_window_meta(plan, batch, k_unfold_plan, small)
                _full_factors = None
                _col_factor_slicer = None
            if not prepped_wins:
                return

            _om_keep = getattr(pole_source, "_om_passthrough", None)
            _b_keep = getattr(pole_source, "_b_passthrough", None)
            _d_keep = getattr(pole_source, "_d_passthrough", None)
            _all_accs = (
                list(accumulators.values()) if accumulators is not None else [accumulator]
            )
            with amortized_slab_accumulation(_all_accs):
                for c_idx in range(slab_plan.n_col_slabs):
                    cs = int(slab_plan.col_starts[c_idx])
                    clo, chi = (int(v) for v in slab_plan.col_spans[c_idx])
                    cs_d = device_put_process_local_cached(np.int32(cs), small)
                    clo_d = device_put_process_local_cached(np.int32(clo), small)
                    chi_d = device_put_process_local_cached(np.int32(chi), small)
                    with timing.section("tau.subtile_col_gather"):
                        if _shared_proj:
                            psi_right_c, proj_right_c = col_gather(psi_coh_yr, cs_d, clo_d, chi_d)
                        else:
                            psi_right_c, proj_right_c = col_gather(psi_coh_yr, proj_yn_src, cs_d, clo_d, chi_d)
                    col_spec_dev = (
                        device_put_process_local(np.asarray([cs, clo, chi], dtype=np.int32), small)
                        if (synthesis or slab_plan.n_col_slabs > 1) else None
                    )
                    factors_c = None
                    try:
                        if synthesis:
                            if _col_factor_slicer is None:
                                factors_c = _full_factors
                            else:
                                with timing.section("tau.subtile_col_factor"):
                                    factors_c = tuple(
                                        (bx, _col_factor_slicer(by, cs_d))
                                        for bx, by in _full_factors
                                    )
                        for b_idx in range(slab_plan.n_row_slabs):
                            slab_idx = c_idx * slab_plan.n_row_slabs + b_idx
                            is_last_tile = bool(
                                consume_last
                                and c_idx == slab_plan.n_col_slabs - 1
                                and b_idx == slab_plan.n_row_slabs - 1
                            )
                            rs = int(slab_plan.row_starts[b_idx])
                            rs_d = device_put_process_local_cached(np.int32(rs), small)
                            with timing.section("tau.subtile_row_gather"):
                                if _shared_proj:
                                    psi_left_b, proj_left_b = row_gather(psi_coh_xn, rs_d)
                                else:
                                    psi_left_b, proj_left_b = row_gather(psi_coh_xn, proj_xr_src, rs_d)
                            Omega_bc = B_bc = B_odd_bc = slab_win_dev = None
                            try:
                                if synthesis:
                                    slab_win_dev = device_put_process_local(
                                        slab_plan.row_windows[b_idx], small)
                                    window_index = 0
                                    _counter_box[0] = accumulator.window_counter()
                                    _run_batch_windows(
                                        0, 0, None, None, None,
                                        slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                        col_spec_dev=col_spec_dev,
                                        prepared_override=(psi_left_b, psi_right_c, proj_left_b, proj_right_c),
                                        prepped_windows=prepped_wins,
                                        factors_override=factors_c)
                                else:
                                    with timing.section("tau.pole_slab_h2d"):
                                        if pole_source is not None:
                                            if getattr(pole_source, "disk_backed", False):
                                                Omega_bc, B_bc, B_odd_bc = pole_source.read_subtile_2d(
                                                    rs, slab_plan.S_rows, cs, slab_plan.S_cols,
                                                    include_odd=True, consume=is_last_tile,
                                                    pole_slice=slice(int(lo), int(lo) + int(width)))
                                            else:
                                                Omega_bc, B_bc, B_odd_bc = pole_source.read_subtile_2d(
                                                    rs, slab_plan.S_rows, cs, slab_plan.S_cols,
                                                    include_odd=True, consume=is_last_tile)
                                        else:
                                            Omega_bc = _slice_pole_4d_subtile(
                                                Omega_full, rs, slab_plan.S_rows, cs, slab_plan.S_cols, mesh_xy)
                                            B_bc = _slice_pole_4d_subtile(
                                                B_full, rs, slab_plan.S_rows, cs, slab_plan.S_cols, mesh_xy)
                                            B_odd_bc = _slice_pole_4d_subtile(
                                                B_odd_full, rs, slab_plan.S_rows, cs, slab_plan.S_cols, mesh_xy)
                                        slab_win_dev = device_put_process_local(
                                            slab_plan.row_windows[b_idx], small)
                                    _run_batch_windows(
                                        lo, width, Omega_bc, B_bc, B_odd_bc,
                                        slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                        col_spec_dev=col_spec_dev,
                                        prepared_override=(psi_left_b, psi_right_c, proj_left_b, proj_right_c),
                                        prepped_windows=prepped_wins)
                            finally:
                                for _arr in (psi_left_b, proj_left_b):
                                    if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                        _arr.delete()
                                for _arr, _full, _keep in (
                                    (Omega_bc, Omega_full, _om_keep),
                                    (B_bc, B_full, _b_keep),
                                    (B_odd_bc, B_odd_full, _d_keep),
                                ):
                                    if (isinstance(_arr, jax.Array) and not _arr.is_deleted()
                                            and _arr is not _full and _arr is not _keep):
                                        _arr.delete()
                            del psi_left_b, proj_left_b, Omega_bc, B_bc, B_odd_bc, slab_win_dev
                    finally:
                        if synthesis and factors_c is not None and factors_c is not _full_factors:
                            for (_bx_c, _by_c), (_bx_o, _by_o) in zip(factors_c, _full_factors):
                                if (isinstance(_by_c, jax.Array) and _by_c is not _by_o
                                        and not _by_c.is_deleted()):
                                    _by_c.delete()
                        for _arr in (psi_right_c, proj_right_c):
                            if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                _arr.delete()
                    del psi_right_c, proj_right_c, col_spec_dev, factors_c
                    gc.collect()
        finally:
            for _src in _owned_proj:
                if isinstance(_src, jax.Array) and not _src.is_deleted():
                    _src.delete()

    _counter_box = [counter]
    if host_pole_source is not None and not synthesis:
        needs_pack = (
            not already_packed
            and getattr(meta, "mu_basis", None) is not None
            and not getattr(meta.mu_basis, "is_identity", False)
        )
        _packed_disk_src = None
        if getattr(host_pole_source, "disk_backed", False) and needs_pack:
            # P1-1: stream-pack ALL poles p in range(n_poles) 1-q at a time into a fresh
            # packed DiskPoleSource (O(1) Host RAM, 1-q GPU RAM, clean unlink on exit).
            with timing.section("tau.pole_disk_pack"):
                _packed_disk_src = host_pole_source.pack_to_disk(
                    meta.mu_basis, consume=bool(consume_poles),
                )
            host_pole_source = _packed_disk_src
            needs_pack = False
            consume_poles = True
        _hps_batches = (
            [(lo_p, min(int(pole_batch_size), int(n_poles) - lo_p))
             for lo_p in range(0, int(n_poles), int(pole_batch_size))]
            if getattr(host_pole_source, "disk_backed", False) and int(n_poles) > 1
            else [(0, int(n_poles))]
        )
        try:
            _disk_ctx = (
                _packed_disk_src if _packed_disk_src is not None
                else contextlib.nullcontext()
            )
            with _disk_ctx:
                if slab_plan is not None and is_subtile_2d_axis and not needs_pack:
                    for _b_i, (_lo_p, _w_p) in enumerate(_hps_batches):
                        _is_last_b = (_b_i == len(_hps_batches) - 1)
                        _run_subtile_2d_axis_batch(
                            _lo_p, _w_p, pole_source=host_pole_source,
                            consume_last=bool(consume_poles and _is_last_b))
                    if consume_poles:
                        host_pole_source.release()
                elif slab_plan is not None and not needs_pack:
                    # Direct K-slab streaming from QHostSpill / DiskPoleSource: full pole_store NEVER materializes on GPU!
                    for _b_i, (_lo_p, _w_p) in enumerate(_hps_batches):
                        _is_last_b = (_b_i == len(_hps_batches) - 1)
                        _prepped_wins = _prepare_batch_window_meta(
                            plan, tuple(range(_lo_p, _lo_p + _w_p)), k_unfold_plan, small)
                        if not _prepped_wins:
                            continue
                        from gw.ppm_accumulators import amortized_slab_accumulation
                        _all_accs = list(accumulators.values()) if accumulators is not None else [accumulator]
                        with amortized_slab_accumulation(_all_accs):
                            for slab_idx in range(slab_plan.n_slabs):
                                _consume_last = bool(consume_poles and _is_last_b and slab_idx == slab_plan.n_slabs - 1)
                                with timing.section("tau.pole_slab_h2d"):
                                    if getattr(host_pole_source, "disk_backed", False):
                                        Omega_s, B_s, B_odd_s = host_pole_source.read_row_slab(
                                            slab_plan.slab_starts[slab_idx], slab_plan.S_rows,
                                            include_odd=True, consume=_consume_last,
                                            pole_slice=slice(_lo_p, _lo_p + _w_p))
                                    else:
                                        Omega_s, B_s, B_odd_s = host_pole_source.read_row_slab(
                                            slab_plan.slab_starts[slab_idx], slab_plan.S_rows,
                                            include_odd=True, consume=_consume_last)
                                    slab_win_dev = device_put_process_local(slab_plan.slab_windows[slab_idx], small)
                                try:
                                    _run_batch_windows(
                                        _lo_p, _w_p, Omega_s, B_s, B_odd_s,
                                        slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                        prepped_windows=_prepped_wins)
                                finally:
                                    for _arr in (Omega_s, B_s, B_odd_s):
                                        if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                            _arr.delete()
                                del Omega_s, B_s, B_odd_s, slab_win_dev
                                gc.collect()
                    if consume_poles:
                        host_pole_source.release()
                elif slab_plan is not None and needs_pack:
                    # SF-A: pack 1-q at a time into PJRT-safe QHostSpills so full (Q, mu, mu)
                    # never spikes unpriced on GPU during packing.
                    with timing.section("tau.pole_slab_spill"):
                        spilled_src = _SpilledPole4DSubtileSource.from_host_pole_source_packed(
                            host_pole_source, meta.mu_basis, mesh_xy, consume=bool(consume_poles))
                    try:
                        if is_subtile_2d_axis:
                            _run_subtile_2d_axis_batch(
                                0, 1, pole_source=spilled_src, consume_last=True)
                        else:
                            from gw.ppm_accumulators import amortized_slab_accumulation
                            _prepped_wins = _prepare_batch_window_meta(plan, (0,), k_unfold_plan, small)
                            _all_accs = list(accumulators.values()) if accumulators is not None else [accumulator]
                            with amortized_slab_accumulation(_all_accs):
                                for slab_idx in range(slab_plan.n_slabs):
                                    _is_last = bool(slab_idx == slab_plan.n_slabs - 1)
                                    with timing.section("tau.pole_slab_h2d"):
                                        Omega_s, B_s, B_odd_s = spilled_src.read_subtile_2d(
                                            slab_plan.slab_starts[slab_idx], slab_plan.S_rows,
                                            0, slab_plan.S_cols, include_odd=True, consume=_is_last)
                                        slab_win_dev = device_put_process_local(slab_plan.slab_windows[slab_idx], small)
                                    try:
                                        _run_batch_windows(
                                            0, 1, Omega_s, B_s, B_odd_s,
                                            slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                            prepped_windows=_prepped_wins)
                                    finally:
                                        for _arr, _pt in (
                                            (Omega_s, spilled_src._om_passthrough),
                                            (B_s, spilled_src._b_passthrough),
                                            (B_odd_s, spilled_src._d_passthrough),
                                        ):
                                            if isinstance(_arr, jax.Array) and _arr is not _pt and not _arr.is_deleted():
                                                _arr.delete()
                                    del Omega_s, B_s, B_odd_s, slab_win_dev
                                    gc.collect()
                    finally:
                        spilled_src.release()
                        if consume_poles:
                            host_pole_source.release()
                    del spilled_src
                    gc.collect()
                else:
                    for _b_i, (_lo_p, _w_p) in enumerate(_hps_batches):
                        _is_last_b = (_b_i == len(_hps_batches) - 1)
                        Omega_full, B_full, B_odd_full = host_pole_source.read(
                            slice(_lo_p, _lo_p + _w_p), unfold=False, return_sharded=True, to_unit="Ry",
                            include_odd=True, consume=bool(consume_poles and _is_last_b))
                        if needs_pack:
                            Omega_full, B_full, B_odd_full = _pack_pole_fields(
                                meta.mu_basis, Omega_full, B_full, B_odd_full, consume=True)
                        try:
                            _run_batch_windows(_lo_p, _w_p, Omega_full, B_full, B_odd_full)
                        finally:
                            for _arr in (Omega_full, B_full, B_odd_full):
                                if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                    _arr.delete()
                        del Omega_full, B_full, B_odd_full
                        gc.collect()
        finally:
            if _packed_disk_src is not None:
                _packed_disk_src.release()
    else:
        for lo, Omega, B, B_odd in batches:
            if not synthesis and not already_packed and getattr(meta, 'mu_basis', None) is not None:
                # The pole store keeps the canonical centroid order; the run
                # computes in its packed order.  Pack every operator-shaped pole
                # field once per batch at this read seam.  GN-PPM's pole frequency
                # is per (q, mu, nu) and follows the residues; MPA's scalar poles
                # are left alone.  In-memory PPM sources already arrive packed.
                Omega, B, B_odd = _pack_pole_fields(
                    meta.mu_basis, Omega, B, B_odd, consume=consume_poles)
            width = 0 if synthesis else int(Omega.shape[0])
            if synthesis and slab_plan is not None and is_subtile_2d_axis:
                _run_subtile_2d_axis_batch(0, 0)
            elif not synthesis and slab_plan is not None and is_subtile_2d_axis:
                _del_spilled = bool(consume_poles or owns_batches)
                if _del_spilled:
                    with timing.section("tau.pole_slab_spill"):
                        spilled_src = _SpilledPole4DSubtileSource(
                            Omega, B, B_odd, mesh_xy, delete=True)
                    try:
                        _run_subtile_2d_axis_batch(
                            lo, width, pole_source=spilled_src, consume_last=True)
                    finally:
                        spilled_src.release()
                    del spilled_src
                else:
                    _run_subtile_2d_axis_batch(
                        lo, width, Omega_full=Omega, B_full=B, B_odd_full=B_odd)
            elif not synthesis and slab_plan is not None:
                _del_spilled = bool(consume_poles or owns_batches)
                with timing.section("tau.pole_slab_spill"):
                    spilled_src = _SpilledPole4DSubtileSource(
                        Omega, B, B_odd, mesh_xy, delete=_del_spilled)
                from gw.ppm_accumulators import amortized_slab_accumulation
                _prepped_wins = _prepare_batch_window_meta(
                    plan, tuple(range(int(lo), int(lo) + int(width))), k_unfold_plan, small)
                _all_accs = list(accumulators.values()) if accumulators is not None else [accumulator]
                try:
                    with amortized_slab_accumulation(_all_accs):
                        for slab_idx in range(slab_plan.n_slabs):
                            _is_last = bool(slab_idx == slab_plan.n_slabs - 1)
                            with timing.section("tau.pole_slab_h2d"):
                                Omega_s, B_s, B_odd_s = spilled_src.read_subtile_2d(
                                    slab_plan.slab_starts[slab_idx], slab_plan.S_rows,
                                    0, slab_plan.S_cols, include_odd=True, consume=_is_last)
                                slab_win_dev = device_put_process_local(slab_plan.slab_windows[slab_idx], small)
                            try:
                                _run_batch_windows(
                                    lo, width, Omega_s, B_s, B_odd_s,
                                    slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                    prepped_windows=_prepped_wins)
                            finally:
                                for _arr, _pt in (
                                    (Omega_s, spilled_src._om_passthrough),
                                    (B_s, spilled_src._b_passthrough),
                                    (B_odd_s, spilled_src._d_passthrough),
                                ):
                                    if isinstance(_arr, jax.Array) and _arr is not _pt and not _arr.is_deleted():
                                        _arr.delete()
                            del Omega_s, B_s, B_odd_s, slab_win_dev
                finally:
                    spilled_src.release()
                del spilled_src
            else:
                _run_batch_windows(lo, width, Omega, B, B_odd)
            del B, B_odd, Omega
            gc.collect()
    progress.finish()

    fence('tau.finalize', sync_ranks=timing.stage_sync())
    with timing.section('tau.finalize'):
        def finish(total):
            """One accumulator's fold -> the result's Sigma object."""
            if request is None:
                return _grid_finalize(total, k_unfold_plan.sym, bracketed,
                                      output_sharding, mesh_xy)
            # The counts stay on the wedge; each is unfolded when it is read.
            matrices, diagonals = total
            sym = k_unfold_plan.sym
            full = _wedge_is_full_bz(sym)
            sigma = BandCountCube(
                matrices=list(matrices), slot_diagonals=list(diagonals),
                unfold=((lambda value: value) if full else partial(
                    _run_priced, _on_shell_unfold_fn(sym, output_sharding), mesh=mesh_xy,
                    label="Sigma on-shell output unfold")),
                unfold_rows=((lambda slots: slots) if full else
                             _band_count_rows_fn(sym, mesh_xy)),
                nk=int(sym.nk_tot), fresh=not full, mesh_xy=mesh_xy, request=request,
                matrix_index=(() if matrix_counts is None else
                              tuple(sorted({int(i) for i in matrix_counts}))))
            # One count: the on-shell Sigma itself.
            return sigma if bracketed else sigma.point(0)

        branches = None
        if accumulators is None:
            sigma = finish(accumulator.finalize())
        else:
            branches = {space: finish(acc.finalize()) for space, acc in accumulators.items()}
            sigma = sum_sigma_branches(branches)

        if bracketed:
            if band_counts is None:
                band_counts = tuple(
                    int(wfns.slices.nb_sigma_sum) if hi is None else int(hi)
                    for _lo, hi in brackets)
            else:
                band_counts = tuple(int(count) for count in band_counts)
            if len(band_counts) != len(brackets):
                raise ValueError(
                    "MPA Sigma band_counts must align with band brackets")
        # Synthesis dispatches q sectors; elementwise MPA dispatches poles.
        # Every node runs inside its window's executable, so none is left
        # undispatched.
        log.debug(
            f"  MPA Sigma: {n_tau} tau dispatches in {n_sweeps} sweeps "
            f"({n_poles} {'q sectors' if synthesis else 'poles'}, batches of {batch_size}); "
            f"0 undispatched logical tau; "
            f"panes and product windows used one shared tau kernel")
        ratio = None
        if max_b or max_d:
            ratio = max_d / max_b if max_b else np.inf
            state = "D=0 twin" if odd_residue_off else "enabled"
            log.debug(
                f"  MPA odd Sigma: measured-broken-TR ordered residues; {state}; "
                f"max|D|/max|B|={ratio:.12e}")
        return SigmaOmegaResult(
            sigma_c_kij=sigma,
            band_axis=sigma_axis,
            band_counts=(() if band_counts is None else tuple(band_counts)),
            odd_even_residue_ratio=ratio,
            omega_ry=None if request is not None else spec.omega,
            omega_ev=(None if request is not None else
                      np.asarray(spec.omega * RYD_TO_EV, np.float64)),
            branches=branches)


#: The causal branches of the Sigma sweep (``gw.ppm_windows._iter_branches``'s
#: ``space``): ``cond`` sums the particle propagator (weight 1 - f, residue
#: R_+), ``val`` the hole propagator (weight f, residue R_-).
BRANCH_SPACES = ("cond", "val")


def sum_sigma_branches(branches: dict):
    """The Sigma of a branch-resolved sweep: the sum of its branches (same type).

    ``branches`` maps each of :data:`BRANCH_SPACES` to an ``OnShellSigma``, a
    ``BandCountCube`` or a ``(n_omega, nk, nb, nb)`` cube, all of one request
    or grid; the sum is taken on device in that layout.
    """
    out = None
    for space in BRANCH_SPACES:
        value = branches[space]
        out = value if out is None else out + value
    return out


def _grid_accumulator(omega, spatial_shape, output_sharding, brackets, sigma_axis, mesh_xy):
    """The omega-grid accumulator (``sigma_omega_grid_debug``) of one Sigma sweep.

    Unbracketed it folds the ``(n_omega, n_parent, nb, nb)`` cube; bracketed,
    only what the band counts keep: the matrix of the first and the last
    count and the diagonals between (:func:`_band_count_reduce`).
    """
    shape = (omega.size, *spatial_shape)
    reduce = None
    if brackets is not None:
        reduce = _band_count_reduce(mesh_xy, len(brackets))
        n_between = max(len(brackets) - 2, 0)
        shape = ((shape,) * (len(brackets) - n_between),
                 ((omega.size, spatial_shape[0], sigma_axis.carrier,
                   int(mesh_xy.shape["y"])),) * n_between)
    return DeviceOmegaAccumulator.grid(
        omega, shape=shape, sharding=output_sharding, omega_axis=0, reduce=reduce)


def _grid_finalize(sigma, sym, bracketed, output_sharding, mesh_xy):
    """The grid sweep's result: the full-BZ cube, or the counts kept on the wedge."""
    if not bracketed:
        return _unfold_sigma_cube(sigma, sym, k_axis=1, sharding=output_sharding)
    # The counts stay on the wedge; each is unfolded when it is read.
    matrices, diagonals = sigma
    full = _wedge_is_full_bz(sym)
    return BandCountCube(
        matrices=list(matrices), slot_diagonals=[], diagonals=list(diagonals),
        unfold=((lambda value: value) if full else
                partial(_run_priced, _unfold_sigma_cube_fn(sym, 1, output_sharding),
                        mesh=mesh_xy, label="Sigma grid output unfold")),
        unfold_rows=((lambda slots: slots) if full else
                     _band_count_rows_fn(sym, mesh_xy)),
        nk=int(sym.nk_tot), fresh=not full, mesh_xy=mesh_xy, request=None)


def _unfold_sigma_cube(sigma, sym, *, k_axis, sharding):
    """FILE wedge -> full BZ on the k axis of the Sigma(omega) cube, band axes kept sharded.

    Transpose is complex-linear, so transport follows the complete omega fold
    without conjugating quadrature coefficients or storing tau tiles.  The
    output sharding is PINNED: unpinned, XLA replicated the full-BZ cube on
    every rank (CrI3 16x16, 3 x 65 x 256 x 184^2 c128 = 27 GB/rank plus a
    57 GB temp at P64 -- the map-0 OOM).
    """
    return _run_priced(_unfold_sigma_cube_fn(sym, int(k_axis), sharding), sigma,
                       mesh=sharding.mesh, label="Sigma grid output unfold")


# The two finalize executables are built once per (symmetry table, layout),
# not once per call: a fresh ``jax.jit(lambda ...)`` is a new cache entry, so
# every SC map re-traced and re-compiled both (QUALITY_PATTERNS §5,
# compiled-object lifetime).  Same jaxpr, so the values are bit-identical.
@lru_cache(maxsize=8)
def _unfold_sigma_cube_fn(sym, k_axis, sharding):
    from symmetry_maps import unfold_file_wedge_band_operator

    def _unfold(value):
        return jnp.moveaxis(
            unfold_file_wedge_band_operator(
                sym, jnp.moveaxis(value, k_axis, 0),
                trs_rule="transpose"), 0, k_axis)

    return jax.jit(_unfold, out_shardings=sharding)


def _wedge_is_full_bz(sym) -> bool:
    """The FILE wedge is the full BZ in its own order (a WFN without symmetry)."""
    from symmetry_maps import star_tables_of
    irr, sidx, n_spatial = star_tables_of(sym)
    return (int(sym.nk_red) == irr.size
            and np.array_equal(irr, np.arange(irr.size))
            and not np.any(np.asarray(sidx) >= int(n_spatial)))


@lru_cache(maxsize=8)
def _on_shell_unfold_fn(sym, sharding):
    """FILE wedge -> full BZ for the on-shell pair ``(2, k, nb, nb)``.

    The band operator's transport (:func:`_unfold_sigma_cube_fn`) transposes
    on an antiunitary row: ``Sigma(k') = Sigma(k)^T``.  The pair's slot 0
    carries the frequency of the ROW state and slot 1 that of the COLUMN
    state, and a transpose exchanges them, so there
    ``pair[0](k') = pair[1](k)^T``: an antiunitary row reads the slot-swapped
    pair.  The base transport acts on each slot alone, so the swapped pair's
    transport is the transported pair swapped: one unfold.  A diagonal is
    unchanged (``_band_count_rows_fn``).
    """
    from symmetry_maps import star_tables_of
    base = _unfold_sigma_cube_fn(sym, 1, sharding)
    _, sidx, n_spatial = star_tables_of(sym)
    anti = np.asarray(sidx) >= int(n_spatial)
    if not np.any(anti):
        return base

    def unfold(pair):
        out = base(pair)
        return jnp.where(jnp.asarray(anti)[None, :, None, None], out[::-1], out)
    return jax.jit(unfold, out_shardings=sharding)


def _attach_ordered_odd_sigma(total, even):
    """Attach the exact ordered-residue MPA contribution to ``total``.

    Both inputs must be executions of the same fitted poles, planner and tau
    grid; only the second execution has ``D=0``.  Keeping the subtraction at
    this seam makes ``sigC_odd`` a diagnostic of the production contraction,
    not a separately approximated formula.
    """
    if not np.array_equal(total.omega_ry, even.omega_ry):
        raise ValueError(
            "GATE mpa_odd_sigma_reference: total and D=0 MPA Sigma used "
            "different omega grids")
    if tuple(total.sigma_c_kij.shape) != tuple(even.sigma_c_kij.shape):
        raise ValueError(
            "GATE mpa_odd_sigma_reference: total and D=0 MPA Sigma shapes "
            f"differ: {total.sigma_c_kij.shape} versus "
            f"{even.sigma_c_kij.shape}")
    return replace(
        total,
        sigma_c_odd_kij=total.sigma_c_kij - even.sigma_c_kij)


def integrate_sigma_store(
    wfns,
    fit_src,
    n_poles,
    plan,
    request,
    meta,
    mesh_xy,
    *,
    pole_batch_size=4,
    brackets=None,
    band_counts=None,
    odd_residue_off=False,
    tau_capacity=None,
    tau_kernel_factory=None,
    omega_grid_ry=None,
    keep_branches=False,
    matrix_counts=None,
    print_fn=print,
    consume_source=False,
    _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
):
    """Read, unfold, consume, and release one pole range at a time.

    ``fit_src`` is a store path, or a live
    :class:`~file_io.restart_bundle.PoleReader` whose collective handle the
    caller owns — which is what
    :func:`compute_sigma_c_mpa_omega_grid` passes, so the census walk and
    this executor walk share ONE open handle for the whole iteration
    instead of opening the store once per pole batch (audit A1).  Given a
    path, this function owns a reader for the length of its own walk.

    ``brackets`` optionally partitions the intermediate-state band sum into
    disjoint slices.  The spatial kernel then returns a leading bracket axis;
    this executor folds the cumulative first and last pairs and every count's
    diagonal slots (``_on_shell_reduce``) on the FILE wedge and returns a
    ``BandCountCube``, which unfolds one count at a time.  ``None`` returns
    the ``OnShellSigma`` itself.

    ``tau_kernel_factory`` replaces the resident pole route's τ body (the
    plane-wave path's ``get_shared_sigma_tau_kernel(_sigma_kij=...)``); see
    :func:`_integrate_sigma_batches`, which also owns ``keep_branches``.
    """
    if consume_source and (not isinstance(fit_src, _POLE_SOURCE_TYPES)
                           or int(n_poles) != 1 or fit_src.n_poles != 1):
        raise ValueError("GATE sigma_source_final_read: consumed source must be a "
                         "fresh single-pole MemoryPoleSource/DiskPoleSource; keep consume_source=False "
                         "for stores or multiple reads")
    batch_size = _bounded_pole_batch_size(pole_batch_size)

    q_wedge = getattr(fit_src, "q_wedge", None)

    def batches(reader):
        for lo in range(0, int(n_poles), batch_size):
            hi = min(lo + batch_size, int(n_poles))
            Omega, B, B_odd = reader.read(
                slice(lo, hi), unfold=q_wedge is None, return_sharded=True,
                to_unit="Ry", include_odd=True)
            yield lo, Omega, B, B_odd
            del Omega, B, B_odd
            gc.collect()

    def run(reader):
        is_host_mem = isinstance(reader, _POLE_SOURCE_TYPES) and bool(reader.host_staged)
        ledger_r = getattr(reader, "ledger", {}) or {}
        if isinstance(reader, _POLE_SOURCE_TYPES):
            om_complex = bool(np.issubdtype(np.dtype(reader.Omega.dtype), np.complexfloating))
            has_odd_r = reader.B_odd is not None
            _nq_default = int(
                ledger_r.get(
                    "n_q",
                    reader.Omega.shape[0] if is_host_mem and len(reader.Omega.shape) == 3
                    else (reader.Omega.shape[1] if getattr(reader.Omega, "ndim", 0) >= 2 else 1),
                )
            )
        else:
            om_complex = True
            has_odd_r = bool(ledger_r.get("ordered_residues", False))
            _nq_default = (
                int(np.prod((meta.nkx, meta.nky, meta.nkz)))
                if all(hasattr(meta, a) for a in ("nkx", "nky", "nkz"))
                else int(getattr(meta, "nk_tot", 1))
            )
        p_meta = dict(
            n_q=int(ledger_r.get("n_q", _nq_default)),
            has_odd=has_odd_r,
            omega_is_complex=om_complex,
        )
        return _integrate_sigma_batches(
            wfns, () if is_host_mem else batches(reader), int(n_poles), plan, request, meta,
            mesh_xy, pole_batch_size=batch_size, brackets=brackets,
            band_counts=band_counts, odd_residue_off=odd_residue_off,
            q_wedge=q_wedge, tau_capacity=tau_capacity,
            tau_kernel_factory=tau_kernel_factory, omega_grid_ry=omega_grid_ry,
            keep_branches=keep_branches, matrix_counts=matrix_counts,
            print_fn=print_fn, consume_poles=consume_source,
            owns_batches=(not isinstance(reader, _POLE_SOURCE_TYPES)),
            already_packed=bool(getattr(reader, "already_packed", False)),
            host_pole_source=(reader if is_host_mem else None),
            pole_meta=p_meta,
            _force_pole_slabs=_force_pole_slabs,
            _force_subtile_2d=_force_subtile_2d)

    if isinstance(fit_src, (PoleReader, MemoryPoleSource, DiskPoleSource)):
        return run(fit_src)
    with open_pole_reader(fit_src, mesh_xy=mesh_xy) as reader:
        return run(reader)


def _insulator_branch_arrays(enk_sum, occ_sum, efermi_ry):
    enk_np = np.asarray(enk_sum, dtype=np.float64)
    occ_np = np.asarray(occ_sum, dtype=np.float64)
    energy = enk_np - float(efermi_ry)
    occupied = occ_np > 0.5
    return energy, -energy, ~occupied, occupied


def _metal_branch_arrays(enk_sum, f_sum, mu_ry):
    enk_np = np.asarray(enk_sum, dtype=np.float64)
    f_np = np.asarray(f_sum, dtype=np.float64)
    energy = enk_np - float(mu_ry)
    return energy, -energy, (f_np != 1.0), (f_np != 0.0), 1.0 - f_np, f_np


def _sigma_logical_band_stop(slices) -> int | None:
    """Local logical end of the Sigma band sum when mesh-padded past ``b4_logical``."""
    b4_log = getattr(slices, "b4_logical", None)
    if b4_log is None or int(b4_log) <= 0:
        return None
    b4_sig = int(getattr(slices, "b4_sigma", 0) or getattr(slices, "b4", 0) or 0)
    b0 = int(getattr(slices, "b0", 0) or 0)
    if b4_sig > 0 and int(b4_log) < b4_sig:
        return max(0, min(b4_sig, int(b4_log)) - b0)
    return None


def _branches(wfns, omega, efermi_ry, occupation_state=None):
    """The four causal branches, with occupation and energy kept separate.

    Band axis is ``slices.sigma_sum`` -- the Sigma band count, not the
    chi one -- for the same reason as the psi slices above: these index
    the SAME band axis the causal branches sum over.  That choice is
    orthogonal to the occupation one below: the slice says WHICH bands
    are summed, the weights say with what amplitude.

    ``occupation_state=None`` is the incumbent insulating semantics,
    bit-exact: bool occ>0.5 masks, distances signed against ``efermi_ry``.
    With a state (duck-typed: ``.f_kn``, ``.mu_ry``), the branches carry the
    fractional supports and weights: the val branch sums every band whose
    weight f is in its float64 support at weight f, the cond branch every
    band whose weight 1−f is at weight 1−f.  Nothing is clipped; the
    Fermi-Dirac weights metals use lie in [0, 1], and an MP overshoot
    (f<0 or f>1) would ride through unchanged
    (docs/theory/metallic-mpa-screening.md §5.1).

    ``branches_for_omega_grid`` applies the one support predicate
    (``gw.efermi.band_in_occupation_window``).  Applying it here rather
    than only in the planner keeps ONE support: ``sigma_windows._a_space``
    re-applies the same predicate to the same weights, so the two agree by
    construction instead of by review.
    """
    nb_sig_log = _sigma_logical_band_stop(wfns.slices)
    if occupation_state is None:
        # Do not clip these distances at zero.  In a small-gap or inverted
        # system an unoccupied state may sit below E_F (or an occupied state
        # above it); occupation still chooses the band sum.  A cell whose
        # rectangle then crosses zero is rerouted through the crossing core
        # by the planner's excursion-deepened edge (sigma_windows._geometry).
        E_cond, H_val, cond_mask, val_mask = _insulator_branch_arrays(
            wfns.enk[:, wfns.slices.sigma_sum],
            wfns.occ[:, wfns.slices.sigma_sum],
            float(efermi_ry))
        if nb_sig_log is not None and nb_sig_log < cond_mask.shape[1]:
            cond_mask = np.array(cond_mask, copy=True)
            val_mask = np.array(val_mask, copy=True)
            cond_mask[:, nb_sig_log:] = False
            val_mask[:, nb_sig_log:] = False
        return branches_for_omega_grid(
            omega, E_cond=E_cond, H_val=H_val,
            cond_mask=cond_mask, val_mask=val_mask)
    mu = float(occupation_state.mu_ry)
    if abs(float(efermi_ry) - mu) > 1.0e-12:
        raise ValueError(
            "MPA Sigma got efermi_ry inconsistent with its occupation "
            f"state: efermi_ry={float(efermi_ry):.12g} Ry vs "
            f"occupation_state.mu_ry={mu:.12g} Ry.  One chemical potential "
            "per iteration — pass the state's own mu.")
    f = np.asarray(occupation_state.f_kn, dtype=np.float64).reshape(
        wfns.enk.shape)[:, wfns.slices.sigma_sum]
    E_cond, H_val, cond_mask, val_mask, cond_weight, val_weight = _metal_branch_arrays(
        wfns.enk[:, wfns.slices.sigma_sum], f, mu)
    if nb_sig_log is not None and nb_sig_log < cond_mask.shape[1]:
        cond_mask = np.array(cond_mask, copy=True)
        val_mask = np.array(val_mask, copy=True)
        cond_weight = np.array(cond_weight, copy=True)
        val_weight = np.array(val_weight, copy=True)
        cond_mask[:, nb_sig_log:] = False
        val_mask[:, nb_sig_log:] = False
        cond_weight[:, nb_sig_log:] = 0.0
        val_weight[:, nb_sig_log:] = 0.0
    return branches_for_omega_grid(
        omega, E_cond=E_cond, H_val=H_val,
        cond_mask=cond_mask, val_mask=val_mask,
        cond_weight=cond_weight, val_weight=val_weight)


def _note_sc_fixed_quadrature(geometry, reasons) -> None:
    """An SC map's held Sigma rules: the ``sc.quadrature`` record (JSON
    receipt) and, when some window was rebuilt, the map's ``changes`` row
    (``gw.sc_report``).  Values only; nothing here is computed."""
    from common.log import record
    from gw import sc_report
    windows = [dict(name=w["name"], n_tau=w["node_count"], rule=w["rule_source"])
               for branch in geometry["branches"] for w in branch["windows"]
               if w.get("sc_fixed_rule")]
    rebuilt = geometry["sc_fixed_rebuilds_this_iteration"]
    log.debug("SC fixed quadrature receipt", extra=record(
        "sc.quadrature", iteration=geometry["sc_fixed_iteration"],
        rules=geometry["sc_rule_mode"], plan=geometry["sc_plan_event"],
        escaped=geometry["sc_fixed_escaped_windows"],
        n_windows=geometry["n_windows"], rebuilds_this_iteration=rebuilt,
        rebuilds_total=geometry["sc_fixed_total_rebuild_count"],
        pair_cost=geometry["window_tau_pairs"],
        recompute=dict(sorted(reasons.items())), windows=windows))
    if rebuilt and geometry["sc_rule_mode"] == "frozen":
        run = sc_report.last_run()
        if run is not None:
            run.change(None, "rules", f"Sigma rules: {rebuilt} of "
                                      f"{geometry['n_windows']} windows rebuilt")


def compute_sigma_c_mpa_omega_grid(
    wfns,
    fit_src,
    meta,
    mesh_xy,
    *,
    request=None,
    omega_grid_ry=None,
    efermi_ry,
    regularization_width_ry,
    edge_factor=1.5,
    quadrature_eps,
    omega_grid_step_ry,
    pole_batch_size=4,
    fit_identity=None,
    fit_digest=None,
    expected_screening_diagrams=None,
    occupation_state=None,
    sigma_branches=None,
    band_brackets=None,
    band_counts=None,
    band_matrix_counts=None,
    fixed_quadrature_session=None,
    material_class=None,
    sigma_w_model="mpa",
    analytic_line=False,
    sector_context=None,
    odd_reference=True,
    tau_kernel_factory=None,
    omega_eta_ry=None,
    omega_group=None,
    group_fixed=None,
    linalg=None,
    keep_branches=False,
    print_fn=print,
    consume_source=False,
    _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
):
    """Read a fitted MPA store, derive its windows, and compute Sigma_c.

    ``omega_eta_ry``/``omega_group``/``group_fixed``: the SC coarse windows'
    per-frequency broadening and window labels (``sigma_box_plan.plan_sigma_windows``).
    ``linalg``: the deck's resolved dense layout, which places a tangential
    model's W(τ) synthesis (:func:`_tangential_memory_schedule`).
    ``consume_source=True`` permits the fresh one-pole in-memory source's
    FINAL read to transfer its canonical fields into the packed executor,
    after the census/plan. It requires ``odd_reference=False``; borrowed,
    stored and multi-read sources keep False.
    ``request`` (``gw.ppm_sigma.OnShellRequest``): where Sigma_c is evaluated;
    the windows are planned on its ``frequencies_ry`` (on which
    ``omega_eta_ry``/``omega_group`` are labelled).  ``omega_grid_ry`` in its
    place (``sigma_omega_grid_debug``) evaluates Sigma_c on that grid.

    ``occupation_state`` (duck-typed ``gw.efermi.OccupationState``): None is
    the incumbent insulating semantics, bit-exact.  With a state, the causal
    branches carry exact fractional supports and (f, 1−f) weights, and
    ``efermi_ry`` must equal ``occupation_state.mu_ry``.

    The branch build and both planner entry points read the one support
    predicate (``gw.efermi.band_in_occupation_window``), which keeps the
    branch supports, the pole census and the window build on one support.

    Pole tensors are read collectively in their native sharding.  The box
    planner retains only exact live extrema from each configured pole batch;
    the pane control consumes the same bounded census.  The spatial executor
    then rereads and releases the pole ranges through one shared tau kernel.
    ``sigma_branches`` is an optional already-resolved set of causal branches;
    it lets another pole model retain its established occupation/Fermi policy
    while sharing this planner and executor exactly.  ``band_brackets`` and
    ``band_counts`` similarly carry the optional disjoint band-convergence
    partition.  They change neither pole interpretation nor window planning.
    ``analytic_line`` is the PPM request for its real-pole crossing windows;
    the planner validates the pole and denominator geometry before using it.
    ``tau_kernel_factory`` (the pole route only): the τ body another spatial
    basis supplies, ``factory(w_synthesis, sigma_axis) -> tau_kernel`` with
    the resident route's signature -- the plane-wave path
    (``gw.plane_wave_pipeline``) passes ``get_shared_sigma_tau_kernel`` over
    its own ``_sigma_kij``.  The planner, the windows and the accumulator
    are unchanged.  ``keep_branches`` (:func:`_integrate_sigma_batches`): the
    result also carries the Sigma of each causal branch from the same sweep
    (``SigmaOmegaResult.branches``); the D = 0 observability twin, when it
    runs, is not branch-resolved.
    """
    if sigma_w_model not in ("mpa", "tangential"):
        raise ValueError(f"sigma_w_model must be mpa or tangential; got {sigma_w_model!r}")
    if consume_source and (not isinstance(fit_src, _POLE_SOURCE_TYPES)
                           or fit_src.n_poles != 1 or odd_reference):
        raise ValueError("GATE sigma_source_final_read: want a fresh single-pole "
                         "MemoryPoleSource/DiskPoleSource and odd_reference=False; keep "
                         "consume_source=False for borrowed or repeated reads")
    if (request is None) == (omega_grid_ry is None):
        raise ValueError("compute_sigma_c_mpa_omega_grid: pass request (on shell) or "
                         "omega_grid_ry (the grid), not both")
    from gw.ppm_pipeline import _maybe_release_v_after_fit
    _maybe_release_v_after_fit()
    # The grid sweep folds onto omega_grid_ry; on shell the windows are
    # planned on the request's frequencies.
    grid_ry = omega_grid_ry if request is None else None
    if request is not None:
        omega_grid_ry = request.frequencies_ry
    tangential = sigma_w_model == "tangential"
    if tangential and tau_kernel_factory is not None:
        raise ValueError(
            "compute_sigma_c_mpa_omega_grid: tau_kernel_factory serves the pole "
            "route; a tangential model passes its sector kernel through sector_context")
    fixed_pole_support_ry = None
    support_window_ry = support_top_ev = None
    if tangential:
        from file_io.tangential_store import open_tangential_model, validate_tangential_model
        with timing.section("sigma.model_validate"):
            ledger = validate_tangential_model(
                fit_src, expected_identity=fit_identity, mesh_xy=mesh_xy,
                capacity=meta.tangential_capacity)
        if fit_digest is not None and ledger["digest"] != fit_digest:
            raise ValueError("GATE tangential_identity: screening handle digest differs from model")
        recipe = meta.tangential_recipe
        if not np.isclose(regularization_width_ry * RYD_TO_EV,
                          recipe["eta_ev"], rtol=0, atol=1e-12):
            raise ValueError("GATE tangential_eta: Sigma and current recipe eta differ")
        # W's line support as the model header records it (absolute eV reads).
        header_recipe = ledger.get("recipe") or {}
        if header_recipe.get("support_reads_ev") is not None:
            lo, hi = header_recipe["support_reads_ev"]
            support_window_ry = (lo / RYD_TO_EV - float(efermi_ry), hi / RYD_TO_EV - float(efermi_ry))
            support_top_ev = header_recipe.get("support_top_ev")
        if fixed_quadrature_session is not None:
            fixed_pole_support_ry = (
                recipe.get("sector_pole_treatment") or {}).get("ceiling_ry")
        n_poles = int(ledger["n_q_irr"])
        ordered_residues = False
        with timing.section("sigma.capacity"):
            schedule = (_tangential_memory_schedule(meta, ledger, mesh_xy=mesh_xy, layout=wfns.layout,
                                                     linalg=linalg)
                        if sector_context is None else sector_context["schedule"](ledger))
        log.debug(f"  tangential Sigma capacity: {schedule}")
    elif isinstance(fit_src, _POLE_SOURCE_TYPES):
        # In-memory / scratch-disk GN/HL/MPA poles: no store identity to check.
        ledger = fit_src.ledger
        got = ledger["provenance"].get("screening_diagrams")
        want = (None if expected_screening_diagrams is None else str(getattr(
            expected_screening_diagrams, "value", expected_screening_diagrams)))
        if fit_identity is not None or (want is not None and got != want):
            raise ValueError(
                "GATE memory_pole_source_identity: in-memory poles carry "
                f"screening_diagrams={got!r} (want {want!r}) and no file "
                f"identity (fit_identity={fit_identity!r} requested)")
        n_poles = int(ledger["n_p"])
        ordered_residues = bool(ledger["ordered_residues"])
    else:
        ledger = validate_fit_store(
            fit_src, expected_identity=fit_identity,
            expected_screening_diagrams=expected_screening_diagrams)
        n_poles = int(ledger["n_p"])
        ordered_residues = bool(ledger["ordered_residues"])
    pole_batch_size = _bounded_pole_batch_size(pole_batch_size)
    with timing.section("sigma.branches"):
        branches = (_branches(
            wfns, omega_grid_ry, efermi_ry,
            occupation_state=occupation_state)
            if sigma_branches is None else tuple(sigma_branches))
    # ONE collective handle for the census walk, the planner, and the
    # executor walk — the whole Σ stage of this iteration.  The reader
    # does its h5py reads (ledger, unfold tables) before that handle
    # exists and none after, so no serial-h5py open on this store
    # overlaps or interleaves with the FFI one anywhere inside a Σ stage
    # (audit A1; hdf5_owner enforces it).  The context manager is the
    # release path: a refusal from the planner or the executor must still
    # close the handle on every rank.
    with (open_tangential_model(fit_src, mesh_xy=mesh_xy) if tangential else
          fit_src if isinstance(fit_src, _POLE_SOURCE_TYPES) else
          open_pole_reader(fit_src, mesh_xy=mesh_xy)) as reader:
        # One bounded extrema census serves both routes.  In particular, the
        # production route does not read residues into a host histogram and
        # never constructs a sampled state-pole lattice.
        summaries = []
        certificate = None
        # A route without a pole census reuses rules across the run's plans.
        rule_scope = RUN_SCOPE
        extra_edges = crossing_pole_edges(
            branches, omega_grid_ry, regularization_width_ry,
            edge_factor=edge_factor, omega_group=omega_group)
        if tangential:
            from file_io.tangential_store import read_tangential_census
            with timing.section("sigma.census"):
                poles_device, counts_device = read_tangential_census(
                    reader, header=ledger, capacity=meta.tangential_capacity)
                poles2, counts = map(np.asarray, jax.device_get((poles_device, counts_device)))
                del poles_device, counts_device
                # A sector call scopes its rules by the map's union census
                # (compute_sector_sigma), so sectors reuse each other's fits.
                scope = (sector_context or {}).get("rule_census")
                rule_scope = sigma_rule_scope(
                    ledger["identity"],
                    *((poles2, counts) if scope is None else scope),
                    eta=regularization_width_ry, eps=quadrature_eps)
                frequencies = tangential_frequencies(poles2, counts)
                summaries = summarize_tangential_poles(
                    poles2, counts, branches,
                    regularization_width_ry=regularization_width_ry,
                    edge_factor=edge_factor)
                if extra_edges:
                    summaries = augment_tangential_pole_summaries(
                        summaries, frequencies, extra_edges)
                if scope is not None:
                    # The certificate boxes come from the same union, so the
                    # map's sector calls request one box set: the first fits
                    # it and the others hit (Fe 4^3: 3.3 s per later sector).
                    union_rows, union_counts = scope
                    union2 = np.ones((len(union_rows), max(1, max(map(len, union_rows)))))
                    for q, row in enumerate(union_rows):
                        union2[q, :len(row)] = np.sort(row)
                    union_counts_i64 = np.asarray(union_counts, np.int64)
                    union_freq = (
                        tangential_frequencies(union2, union_counts_i64)
                        if extra_edges else None
                    )
                    certificate = summarize_tangential_poles(
                        union2, union_counts_i64, branches,
                        regularization_width_ry=regularization_width_ry,
                        edge_factor=edge_factor)
                    if extra_edges:
                        certificate = augment_tangential_pole_summaries(
                            certificate, union_freq, extra_edges)
        if not tangential and isinstance(reader, _POLE_SOURCE_TYPES) and reader.host_staged:
            with timing.section("sigma.census"):
                summaries.extend(reader.summarize_host_staged(
                    branches,
                    regularization_width_ry=regularization_width_ry,
                    edge_factor=edge_factor,
                    extra_edges=extra_edges,
                ))
        elif not tangential:
            with timing.section("sigma.census"):
                for lo in range(0, n_poles, int(pole_batch_size)):
                    hi = min(lo + int(pole_batch_size), n_poles)
                    Omega, B, B_odd = reader.read(
                        slice(lo, hi), unfold=getattr(reader, "q_wedge", None) is None,
                        return_sharded=True, to_unit="Ry", include_odd=True)
                    _refuse_nonfinite_pole_slab(lo, Omega, B, B_odd)
                    B_res = _geometry_residue(B, B_odd)
                    slab = summarize_sigma_poles(
                        Omega, B_res, branches,
                        regularization_width_ry=regularization_width_ry,
                        edge_factor=edge_factor, pole_offset=lo)
                    if extra_edges:
                        slab = _augment_mpa_pole_summaries(slab, Omega, B_res, extra_edges)
                    summaries.extend(slab)
                    del Omega, B, B_odd, B_res
                    gc.collect()
        # Overlap Green operand placement compilation with CPU minimax rule planning.
        # Gate out host-staged pole sources: they take the 2D sub-tiled path so a
        # 1x1 "axis" compile is unused and _pre_subtile_faces would pin ~1 GB HBM.
        host_staged = (
            isinstance(reader, _POLE_SOURCE_TYPES) and bool(reader.host_staged)
        )
        _pre_subtile_faces = None
        if ((tangential or not host_staged)
                and _force_subtile_2d is None
                and tau_kernel_factory is None and sector_context is None
                and getattr(wfns, "green_parent", None) is not None):
            from gw.subtile_stream import _compiled_green_placement
            _pre_subtile_faces = _padded_sigma_faces(
                wfns, sigma_band_axis(int(wfns.slices.nb_sigma), mesh_xy, ansatz="dynamic"))
            _compiled_green_placement(mesh_xy, "axis", _pre_subtile_faces, ahead=True)
            if not tangential:
                _pre_subtile_faces = None
        # Rule fitting is its own timing row: on the Si b80/c504 deck the
        # cold fits took ~180 s of a 194 s "Sigma" stage while the tau
        # sweep took 6 s (2026-09-03, runs/DEV/122), and the table
        # could not tell them apart.
        with timing.section("sigma.rule_plan") as _sec_rp:
            plan, geometry = plan_sigma_windows(
                summaries, branches, omega_grid_ry,
                regularization_width_ry,
                eps=quadrature_eps,
                scope=rule_scope,
                print_fn=print_fn, edge_factor=edge_factor,
                fixed_rule_session=fixed_quadrature_session,
                analytic_line=bool(analytic_line),
                material_class=material_class,
                fixed_pole_support_ry=fixed_pole_support_ry,
                certificate_pole_summaries=certificate,
                occupation_reach_ry=occupation_floor_reach_ry(occupation_state),
                omega_eta_ry=omega_eta_ry, omega_group=omega_group,
                group_fixed=group_fixed,
                support_window_ry=support_window_ry, support_top_ev=support_top_ev)
        quadrature_log.record_sigma_plan(geometry)
        from gw.production_report import log_sigma_rules
        log_sigma_rules(
            geometry,
            omega_grid_ry=omega_grid_ry,
            efermi_ev=float(efermi_ry) * RYD_TO_EV,
            elapsed_s=_sec_rp.elapsed,
        )
        log.debug(
            f"  MPA windows [box]: "
            f"eta={geometry['eta_ry'] * RYD_TO_EV:.4f} eV, "
            f"eps={geometry['eps']:.3g}, "
            f"certificate={geometry['rule_eps']:.3g}, "
            f"{geometry['n_windows']} logical windows, "
            f"{geometry['window_tau_pairs']} (window,tau) pairs, "
            f"{geometry['distinct_tau_count']} branch-distinct tau, "
            f"rule_scope={(geometry['rule_scope'] or 'none')[:24]}, "
            f"rules_built={geometry['rules_built']}")
        if geometry["sc_fixed_quadrature"]:
            reasons = geometry.get("sc_fixed_recompute_reasons") or {}
            log.debug(
                "  SC fixed quadrature: "
                f"iteration={geometry['sc_fixed_iteration']}, "
                f"rules={geometry['sc_rule_mode']}, "
                f"initialized={geometry['sc_fixed_initialized']}, "
                f"frozen={geometry['sc_rule_mode'] == 'frozen' and not reasons and geometry['sc_fixed_rebuilds_this_iteration'] == 0}, "
                f"escaped={geometry['sc_fixed_escaped_windows']}/"
                f"{geometry['n_windows']}, "
                f"rebuilds_this_iteration="
                f"{geometry['sc_fixed_rebuilds_this_iteration']}, "
                f"rebuilds_total="
                f"{geometry['sc_fixed_total_rebuild_count']}, "
                f"material_class={geometry.get('sc_fixed_material_class')}, "
                f"pair_cost={geometry['window_tau_pairs']}, "
                f"initial_pair_cost="
                f"{geometry['sc_fixed_initial_window_tau_pairs']}, "
                f"plan={geometry['sc_plan_event']}, "
                f"escape_maps_total={geometry['sc_fixed_escape_maps_total']}, "
                f"state_pad=outer max({geometry['sc_state_edge_padding_ev']:.2f} eV, "
                f"{100.0 * geometry['sc_state_edge_padding_fraction']:.0f}%|E-mu|), "
                f"crossing inner {geometry['sc_inner_state_padding_eta']:g} eta"
                + ("" if geometry['sc_occupation_reach_ry'] is None else
                   f" clipped at -{geometry['sc_occupation_reach_ry'] * RYD_TO_EV:.4f} eV")
                + ", "
                f"pole_pad="
                f"{100.0 * geometry['sc_pole_extent_padding_fraction']:.1f}% "
                f"(far x{geometry['sc_far_pole_factor']:g}), "
                f"tau_capacity={geometry['sc_tau_capacity']}")
            for name, reason in sorted(reasons.items()):
                log.debug(
                    f"    SC fixed quadrature recompute: {name!r} "
                    f"({reason})")
            _note_sc_fixed_quadrature(geometry, reasons)
        for branch in geometry["branches"]:
            for window in branch["windows"]:
                prefix = (
                    "    SC fixed window: "
                    if window["sc_fixed_rule"] else "    ")
                box = tuple(window["box_ry"])
                padded = (
                    "" if not window["sc_fixed_rule"] else
                    f"padded_box="
                    f"{tuple(value * RYD_TO_EV for value in window['sc_fixed_padded_box_ry'])} "
                    "eV, ")
                if window["sc_fixed_rule"]:
                    box = tuple(value * RYD_TO_EV for value in box)
                log.debug(
                    f"{prefix}{window['name']}: "
                    f"n_tau={window['node_count']}, "
                    f"nodes={window['node_digest']}, "
                    f"rule={window['rule_source']}, "
                    f"box={box} "
                    f"{'eV' if window['sc_fixed_rule'] else 'Ry'}, "
                    f"{padded}"
                    f"sup={window['sup_error']:.6g}/"
                    f"{window['eps']:.6g} ({window['criterion']}), "
                    f"kappa_max={window['kappa_max']:.6g}, "
                    f"noise={window['runtime_noise_bound']:.6g}/"
                    f"{window['runtime_noise_budget']:.6g}")
        with timing.section("sigma.tau_sweep"):
            if tangential:
                if (sector_context is None and tau_kernel_factory is None
                        and _pre_subtile_faces is not None and plan):
                    def _on_planned_window0(abs_syn):
                        from gw.subtile_stream import (
                            _compiled_green_placement,
                            _with_borrowed_green_faces,
                        )
                        from gw.ppm_accumulators import _device_window_runner
                        from lxkit import device_vendor, memory
                        from runtime.aot_memory import agreed_chunk, compiled_new_bytes

                        if request is None and (grid_ry is None or not np.asarray(grid_ry).size):
                            return
                        spec = _sigma_window_spec(
                            wfns, plan, request, grid_ry, mesh_xy,
                            brackets=band_brackets, matrix_counts=band_matrix_counts,
                            scalar_subtile=True, tau_capacity=geometry.get("sc_tau_capacity"))
                        if spec.tau_capacity <= 0:
                            return
                        vendor = device_vendor(mesh_xy.devices.flat[0])
                        is_gpu = vendor in ("cuda", "rocm")
                        is_cuda = vendor == "cuda"
                        placement = _compiled_green_placement(mesh_xy, "axis", _pre_subtile_faces)
                        placement_new = -agreed_chunk(-compiled_new_bytes(placement))
                        live_room_a = float(memory.room(bucketed=False)) if memory.run() else None
                        sum_layout = (
                            "axis"
                            if (live_room_a is None or placement_new <= live_room_a)
                            else "face"
                        )
                        if is_gpu and sum_layout != "axis":
                            # Tight GPU runs enter 2D sub-tile "axis" inside _integrate_sigma_batches;
                            # skip speculative 1D "face" compile-ahead.
                            return
                        if is_gpu:
                            # Gate speculative 1x1 "axis" compile-ahead on the real Stage-1
                            # 0.84*B - F headroom + w_1x1_extra check so tight GPU decks that
                            # will enter 2D sub-tiles do not wastefully compile unused 1x1 programs.
                            from common.gpu_utils import device_budget_bytes as _dev_budget_a
                            _budget_a = float(_dev_budget_a())
                            if _budget_a > 0.0:
                                _ranks_a = max(1, int(mesh_xy.size))
                                _py_a = max(1, int(mesh_xy.shape["y"]))
                                _wf_lay_a = str(getattr(wfns, "layout", "face") or "face")
                                _seen_fa: set[int] = set()
                                _f_a = 0.0
                                for _fa in _pre_subtile_faces:
                                    if _fa is not None and id(_fa) not in _seen_fa:
                                        _seen_fa.add(id(_fa))
                                        _sh_fa = getattr(_fa, "sharding", None)
                                        if _sh_fa is not None and hasattr(_sh_fa, "shard_shape"):
                                            _f_a += float(int(np.prod(_sh_fa.shard_shape(_fa.shape))) * int(_fa.dtype.itemsize))
                                        else:
                                            _f_a += float(int(_fa.size) * int(_fa.dtype.itemsize)) / float(_py_a if _wf_lay_a == "axis" else _ranks_a)
                                _res_syn_a = 0.0
                                for _ra in jax.tree.leaves(abs_syn.resident_operands()):
                                    _sh_ra = getattr(_ra, "sharding", None)
                                    if _sh_ra is not None and hasattr(_sh_ra, "shard_shape"):
                                        _res_syn_a += float(int(np.prod(_sh_ra.shard_shape(_ra.shape))) * int(_ra.dtype.itemsize))
                                    elif hasattr(_ra, "size") and hasattr(_ra, "dtype"):
                                        _res_syn_a += float(int(_ra.size) * int(_ra.dtype.itemsize)) / float(_ranks_a)
                                _f_tot_a = _f_a + _res_syn_a
                                _room_a = (
                                    min(_budget_a - _f_tot_a, live_room_a)
                                    if live_room_a is not None else (_budget_a - _f_tot_a)
                                )
                                _eff_live_a = (
                                    max(_f_tot_a, _budget_a - live_room_a)
                                    if live_room_a is not None else _f_tot_a
                                )
                                _gate_1x1_a = min(
                                    0.90 * max(0.0, _room_a),
                                    max(0.0, 0.84 * _budget_a - _eff_live_a),
                                )
                                _tan_sub_a = getattr(abs_syn, "_subtile_synth", None)
                                _tan_row_a = getattr(abs_syn, "_row_synth", None)
                                _n_rmu_a = int(spec.face_kwargs["face_shape"][2])
                                _nq_a = int(
                                    (_tan_sub_a or _tan_row_a or {}).get("nq", int(ledger["n_q_irr"]))
                                )
                                if _tan_row_a is not None:
                                    _b_max_a = max(int(p["count"]) for p in _tan_row_a["panels"])
                                    _col_a = max(0.0, _W_PAIR_TILES - 2.0) * 16.0 * float(_b_max_a)
                                    _const_a = (
                                        16.0 * float(_b_max_a) * float(_tan_row_a["width"])
                                        if _tan_row_a["layout"] == "axis" else 0.0
                                    )
                                    _px_a = max(1, int(mesh_xy.shape["x"]))
                                    _w_1x1_a = float(_n_rmu_a // _px_a) * (_col_a * float(_n_rmu_a // _py_a) + _const_a)
                                    _w_1x1_a = min(_w_1x1_a, float(_W_PAIR_TILES) * 16.0 * float(_nq_a) * float(_n_rmu_a) * float(_n_rmu_a) / float(_ranks_a))
                                else:
                                    _w_1x1_a = float(_W_PAIR_TILES) * 16.0 * float(_nq_a) * float(_n_rmu_a) * float(_n_rmu_a) / float(_ranks_a)
                                if (_w_1x1_a + float(placement_new)) > _gate_1x1_a:
                                    return
                        _mat_left = False
                        if sum_layout != "axis":
                            placement = _compiled_green_placement(
                                mesh_xy, sum_layout, _pre_subtile_faces,
                                materialize_left_face=_mat_left,
                            )
                        out_formats = getattr(placement, "output_formats", None)
                        placed_abs = (
                            jax.tree.map(lambda a, f: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=f),
                                         placement.out_info, out_formats)
                            if out_formats is not None else
                            jax.tree.map(lambda a: jax.ShapeDtypeStruct(
                                a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                                placement.out_info))
                        source_abs = jax.tree.map(
                            lambda a: jax.ShapeDtypeStruct(
                                a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                            _pre_subtile_faces)
                        prepared_abs = _with_borrowed_green_faces(
                            sum_layout, source_abs, placed_abs, materialized_left=_mat_left,
                        )

                        S = jax.ShapeDtypeStruct
                        out_sh, rep_sh = spec.output_sharding, spec.rep_sharding
                        abs_s = lambda sh, dt=jnp.complex128, s=rep_sh: S(
                            sh, dt, sharding=_default_format(len(sh), s))
                        if request is None and not spec.bracketed:
                            abs_total = abs_s(spec.acc_shape, s=out_sh)
                        else:
                            abs_total = tuple(
                                tuple(abs_s(sh, s=out_sh) for sh in grp) for grp in spec.acc_shape)
                        if request is None:
                            abs_coeff = abs_s((spec.tau_capacity, spec.omega.size))
                        else:
                            pad_c = int(spec.sigma_axis.carrier) - int(request.parent_ry.shape[-1])
                            own_sh = request.parent_index.shape[:-1] + (
                                int(request.parent_index.shape[-1]) + pad_c,)
                            om_sh = request.parent_ry.shape[:-1] + (
                                int(request.parent_ry.shape[-1]) + pad_c,)
                            abs_coeff = dict(
                                alpha=abs_s((spec.tau_capacity,)),
                                own=abs_s(own_sh, jnp.bool_),
                                scal=abs_s((4,)),
                                omega=abs_s(om_sh, np.asarray(request.parent_ry).dtype),
                            )
                        syn_tau = _build_scalar_synthesis_tau(
                            spec, abs_syn, prepared_abs, sum_layout, meta, mesh_xy)
                        t_pad_abs = abs_s((spec.tau_capacity,))
                        n_act_abs = abs_s((), jnp.int32)
                        e_ref_abs = abs_s((), jnp.float64)
                        anti_abs = abs_s((), jnp.bool_)
                        seen = set()
                        for r in plan:
                            k_fn = syn_tau.window_kernel(r.space)
                            sig = (id(k_fn), bool(r.band_weight is not None))
                            if sig in seen:
                                continue
                            seen.add(sig)
                            e_par = spec.k_unfold_plan.parent_rows(r.E_A)
                            m_par = spec.k_unfold_plan.parent_rows(r.window.mask_A)
                            e_abs = S(tuple(e_par.shape), e_par.dtype,
                                      sharding=(e_par.format if isinstance(e_par, jax.Array)
                                                else _default_format(e_par.ndim, rep_sh)))
                            sel_abs = abs_s(tuple(m_par.shape),
                                            jnp.float64 if r.band_weight is not None else jnp.bool_)
                            iv0 = np.ascontiguousarray(abs_syn.window_intervals(
                                r.pole_indices, r.bounds))
                            tau_args = syn_tau.window_arguments(
                                prepared_abs[0], prepared_abs[2], e_abs, sel_abs,
                                e_ref_abs, e_ref_abs, r.space, abs_s(iv0.shape, iv0.dtype))
                            run = _device_window_runner(
                                k_fn, out_sh, None, spec.reduce_fn,
                                bool(syn_tau.overlap) and is_cuda, spec.omega_axis,
                                spec.deferred_reduce,
                                lhs=bool(getattr(k_fn, "_uses_face_summa", False)))
                            _start_window_compile_ahead(
                                run, (abs_total, tuple(tau_args), t_pad_abs,
                                      abs_coeff, n_act_abs, n_act_abs, anti_abs))
                else:
                    _on_planned_window0 = None

                _band_fence('tau.synthesis_setup', sync_ranks=timing.stage_sync())
                with timing.section('tau.synthesis_setup'):
                    synthesis = (_tangential_w_synthesis(
                        reader, meta, ledger, frequencies, schedule, mesh_xy=mesh_xy,
                        layout=schedule.get("factor_layout", wfns.layout),
                        on_planned=_on_planned_window0)
                        if sector_context is None else sector_context["synthesis"](
                            reader, ledger, frequencies, schedule))
                    _on_planned_window0 = _pre_subtile_faces = None
                    log.debug("  " + getattr(synthesis, "path_note",
                                            "route Sigma W synthesis: pair (no per-branch orientation)"))
                # A sector's caller owns its synthesis lifetime
                # (compute_sector_sigma); the scalar model's ends here.
                owned = sector_context is None
                try:
                    total = _integrate_sigma_batches(
                        wfns, ((0, None, None, None),), n_poles, plan,
                        request, meta, mesh_xy, pole_batch_size=n_poles,
                        brackets=band_brackets, band_counts=band_counts,
                        matrix_counts=band_matrix_counts,
                        w_synthesis=synthesis,
                        tau_kernel_factory=(None if owned else
                                            sector_context["tau_kernel"]),
                        tau_capacity=geometry.get("sc_tau_capacity"), omega_grid_ry=grid_ry,
                        keep_branches=keep_branches, print_fn=print_fn,
                        sector_label=(sector_context.get("sector_label")
                                      if isinstance(sector_context, dict) else None),
                        _force_pole_slabs=_force_pole_slabs,
                        _force_subtile_2d=_force_subtile_2d)
                except BaseException:
                    if owned:
                        synthesis.close()
                    raise
                if owned:
                    synthesis.close(total.sigma_c_kij)
                del synthesis
            else:
                _pre_subtile_faces = None
                total = integrate_sigma_store(
                    wfns, reader, n_poles, plan, request, meta, mesh_xy,
                    pole_batch_size=pole_batch_size, brackets=band_brackets,
                    band_counts=band_counts,
                    tau_capacity=geometry.get("sc_tau_capacity"),
                    tau_kernel_factory=tau_kernel_factory, omega_grid_ry=grid_ry,
                    keep_branches=keep_branches, matrix_counts=band_matrix_counts,
                    print_fn=print_fn,
                    consume_source=(consume_source and not (ordered_residues and odd_reference)),
                    _force_pole_slabs=_force_pole_slabs,
                    _force_subtile_2d=_force_subtile_2d)
            _pre_subtile_faces = None
        # odd_reference=False: the caller builds its own D=0 reference (the GN
        # arm does, in ppm_pipeline), so a second twin here would be a whole
        # extra sweep whose sigma_c_odd_kij nobody reads.
        try:
            if not ordered_residues or not odd_reference:
                return total
            # Exact observability twin, shared in algebra with the GN arm in
            # ppm_pipeline: Sigma is linear in the fitted residues, so the same
            # plan and compiled contraction with D=0 isolates the ordered term.
            # A debug-off arm deliberately emits a zero twin, letting the public
            # sigC_odd column check its own A/B.
            even = integrate_sigma_store(
                wfns, reader, n_poles, plan, request, meta, mesh_xy,
                pole_batch_size=pole_batch_size, brackets=band_brackets,
                band_counts=band_counts, odd_residue_off=True,
                tau_kernel_factory=tau_kernel_factory, omega_grid_ry=grid_ry,
                matrix_counts=band_matrix_counts,
                print_fn=lambda *args, **kwargs: None,
                consume_source=consume_source,
                _force_pole_slabs=_force_pole_slabs,
                _force_subtile_2d=_force_subtile_2d)
            return _attach_ordered_odd_sigma(total, even)
        finally:
            clear_w_loads()


def assert_head_body_occupation_match(
        head_attrs, occupation_state, *, compatible_occ_hashes=()):
    """Refuse when the head fit and the body Sigma disagree about occupations.

    ``head_attrs`` is the stamp dict a head-fit reader returns.  One
    occupation state per iteration is the rule (ARCHITECTURE W2.d/W3); the
    head's stamped ``occ_hash``/``mu_ry`` must equal the body's.  A legacy
    hash may match only when the caller reproduced it from the live table by
    exact-zero padding and supplies it in ``compatible_occ_hashes``.  A metal
    run with an UNSTAMPED head fit refuses too — an unverifiable stamp is not
    a pass.  Insulating runs (state None) skip the check.
    """
    if occupation_state is None:
        return
    stamped_hash = head_attrs.get("occ_hash")
    stamped_mu = head_attrs.get("mu_ry")
    if stamped_hash is None or stamped_mu is None:
        raise ValueError(
            "metallic MPA Sigma requires an occupation-stamped head fit "
            "(occ_hash + mu_ry attrs); this store has "
            f"occ_hash={stamped_hash!r}, mu_ry={stamped_mu!r}.  Refit the "
            "head with the current iteration's occupation state.")
    hash_exact = str(stamped_hash) == str(occupation_state.occ_hash)
    hash_compatible = str(stamped_hash) in {
        str(value) for value in compatible_occ_hashes}
    if (not (hash_exact or hash_compatible)
            or abs(float(stamped_mu) - float(occupation_state.mu_ry))
            > 1.0e-12):
        raise ValueError(
            "head fit and Sigma body carry different occupation states: "
            f"head (occ_hash={stamped_hash}, mu={float(stamped_mu):.12g}) "
            f"vs body (occ_hash={occupation_state.occ_hash}, "
            f"mu={float(occupation_state.mu_ry):.12g}).  One state per "
            "iteration; rebuild the stale artifact.")
    return "exact" if hash_exact else "legacy_zero_pad"


# Live facade re-exports preserved on ``gw.mpa.sigma`` for existing callers and tests.
_FACADE_REEXPORTS = (
    DiskPoleSource,
    MemoryPoleSource,
    SynthesisTau,
    WSynthesis,
    _SYNTHESIS_PROGRAMS,
    _SYNTHESIS_TAU,
    _SigmaWindowSpec,
    _SpilledPole4DSubtileSource,
    _W_LOAD_TRS,
    _W_LOADS,
    _WINDOW_AHEAD,
    _active_mu_fn,
    _admit,
    _array_all_finite,
    _build_on_shell_reduce,
    _build_scalar_row_synthesis_tau,
    _build_scalar_windowed_synthesis_tau,
    _build_tangential_window_realizer,
    _census_pole_chunk,
    _chunk_major,
    _clear_window_ahead,
    _concat_p_axis_4d_program,
    _cpu_pool_workers,
    _default_layout,
    _face_factor_format,
    _face_factor_panel,
    _lg_project_csr_tables,
    _lg_segments,
    _lg_stabilizers,
    _logical_mu_fn,
    _merge_pole_summary,
    _nonzero_mask_finite,
    _numeric_table,
    _on_shell_local_reduce,
    _on_shell_reduce,
    _pad_chunk_has_nonzero,
    _q_host_spill_row_slab,
    _q_host_spill_subtile_2d,
    _require_local_maps,
    _slice_1pq_4d_program,
    _slice_pole_4d_subtile_program,
    _squeeze_component_zero,
    _static_key,
    _synthesis_program,
    _tangential_at_rows,
    _tangential_contract,
    _tangential_contract_local,
    _tangential_factor_specs,
    _tangential_fixed_q_policy,
    _tangential_local_price,
    _tangential_omega0_weights,
    _tangential_panel_cost,
    _tangential_panel_realizer,
    _tangential_panel_tables,
    _tangential_q_wedge,
    _tangential_resident_bytes,
    _tangential_row_realizer,
    _tangential_static_key,
    _tangential_subtile_realizer,
    _tangential_weights,
    _validate_pole_chunk,
    _w_extents,
    _w_orientation,
    _window_compiled_key,
    _window_selector_cached,
    _zero_and_validate_pole_chunk,
    pole_edge_selectors,
    synthesize_tangential_parents,
    synthesize_tangential_row_window,
    tangential_panel_route,
    tangential_row_window,
    tangential_static_wc,
)

__all__ = [
    "assert_head_body_occupation_match",
    "clear_w_loads",
    "compute_sigma_c_mpa_omega_grid",
    "integrate_sigma_store",
    "_attach_ordered_odd_sigma",
]
