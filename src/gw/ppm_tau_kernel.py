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
import math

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


def _live_band_mask(enk, sel, *, energy_windows=False, E_min=None, E_max=None):
    """Tau-invariant boolean liveness mask over ``enk`` bands."""
    sel_r = jnp.reshape(sel, enk.shape)
    live = sel_r if sel_r.dtype == jnp.bool_ else (sel_r != 0)
    if energy_windows:
        if E_min is not None:
            live = live & (enk > E_min)
        if E_max is not None:
            live = live & (enk <= E_max)
    return live

def _support_band_interval(enk, sel, *, energy_windows=False,
                           E_min=None, E_max=None, band_range=None):
    """Tau-invariant smallest half-open band interval ``[lo, hi)`` per parent."""
    nb = int(enk.shape[-1])
    index = jnp.arange(nb, dtype=jnp.int32)
    live = _live_band_mask(enk, sel, energy_windows=energy_windows, E_min=E_min, E_max=E_max)
    lo = jnp.min(jnp.where(live, index, nb), axis=-1)
    hi = jnp.max(jnp.where(live, index + 1, 0), axis=-1)
    if band_range is not None:
        lo = jnp.maximum(lo, band_range[0])
        hi = jnp.minimum(hi, band_range[1])
    return jnp.minimum(lo, hi), hi


def _compact_bracket_intervals(enk, sel, selectors, *, energy_windows=False,
                               E_min=None, E_max=None):
    """Tau-invariant compacted live bracket table ``(n_live, live_idx, live_lo, live_hi)``."""
    nb = int(enk.shape[-1])
    index = jnp.arange(nb, dtype=jnp.int32)
    live_all = _live_band_mask(enk, sel, energy_windows=energy_windows, E_min=E_min, E_max=E_max)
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


#: Thresholds above which hoisting standalone Mode-9 W-IFFT across brackets
#: beats the ~12 s cold NVRTC tax of compiling a second Mode-7 + Mode-9 cubin.
_SHARE_W_FFT_MIN_NK = 256
_SHARE_W_FFT_MIN_BR = 3


def _should_share_w_fft(
    nk: int,
    n_br: int,
    *,
    static: bool = False,
) -> bool:
    """True iff hoisting Mode-9 W-IFFT across brackets beats the ~12 s cold NVRTC tax.

    Pure in ``(nk, n_br, static)`` so every planner (``choose_sigma_3axis_plan``,
    ``choose_sigma_subtile_plan``, ``sigma_row_plan``) and runtime
    ``_sigma_subtile_kernel`` make the exact same decision; when ``True``, the
    planners explicitly budget ``+16 * nk * nu`` per row for ``W_R``.
    """
    return (
        not bool(static)
        and int(n_br) >= _SHARE_W_FFT_MIN_BR
        and int(nk) >= _SHARE_W_FFT_MIN_NK
    )


def _should_batch_brackets_w_unfold(
    *,
    n_br: int,
    use_fused_w: bool,
    fused_w_capable: bool,
    output_blocks: tuple,
    pole_slab_spec: tuple | None,
    n_parent: int,
    ns: int,
    R: int,
    nu_eff: int,
    partner: int,
    base_pass_new_bytes: float,
    budget_bytes: float | None,
) -> tuple[bool, int]:
    """Static O(1/P) memory-budget gate for rank-6 multi-bracket fused W-unfold.

    When ``use_band_extrapolation=True`` (``2 <= n_br <= 4``) runs with fused
    W-parent convolution (CUDA MathDx or ROCm ``kbox_wparent``), batching ``G``
    into ``[n_br, n_parent, px*R, ns, py*nu_eff, ns]`` loads, unfolds, and IFFTs
    ``W`` ONCE per tau node instead of ``n_br`` times (zero extra RTC compiles).
    Always falls back cleanly to the 1-by-1 bracket loop when memory is tight.
    """
    n_br_i = int(n_br)
    if (
        not (2 <= n_br_i <= 4)
        or not bool(use_fused_w)
        or not bool(fused_w_capable)
        or tuple(output_blocks) != (None,)
        or pole_slab_spec is not None
    ):
        return False, 0
    extra_bytes = (
        (n_br_i - 1)
        * (2 + int(bool(partner)))
        * 16
        * max(1, int(n_parent))
        * max(1, int(ns)) ** 2
        * max(1, int(R))
        * max(1, int(nu_eff))
    )
    budget = 0.0 if budget_bytes is None else float(budget_bytes)
    if budget <= 0.0:
        return False, 0
    if extra_bytes > 0.15 * budget:
        return False, 0
    if float(base_pass_new_bytes) + float(extra_bytes) > 0.60 * budget:
        return False, 0
    return True, int(extra_bytes)


def _sigma_row_bytes(*, nk, n_parent, n_w, nb, nb_sig, ns, nu, partner, static, fused_w=False):
    """One local row's live set: the parent Green and its partner, mode 7's
    output, W_prep (zero when fused Mode 9->7 runs), the pass's slices of W and
    its partner, the pass's sliced Green ψ rows, and the projector's ν-contracted
    rows."""
    return 16 * ((2 + partner) * n_parent * ns * ns * nu
                 + (0 if fused_w else nk * nu)
                 + (1 + int(not static)) * n_w * nu
                 + n_parent * ns * (nb + nb_sig))


def sigma_row_plan(*, nk, n_parent, n_w, nb, nb_sig, n_rmu, ns, px, py, partner, static, cuts,
                   fused_w=False, nu_override: int | None = None, tile_bytes: float | None = None):
    """``(R, windows)``: the Σ node's row passes (:func:`subtile_stream.plan_windows`).

    Pure in the sizes, so the run (:func:`_sigma_subtile_kernel`) and the memory
    planner (``gw.stage_inventory``) take one plan.  ``cuts()`` gives the admissible
    orbit cuts of the local rows (read only when one tile does not hold them all).
    ``nu_override``: when 2D sub-tiling narrows local columns to ``S_nu < n_rmu // py``,
    ``R(S_nu)`` grows taller automatically for higher GEMM intensity.
    """
    from .subtile_stream import plan_windows
    nu = (n_rmu // py) if nu_override is None else int(nu_override)
    row = _sigma_row_bytes(nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig, ns=ns,
                           nu=nu, partner=partner, static=static, fused_w=fused_w)
    return plan_windows(n_rmu // px, row, cuts, tile_bytes=tile_bytes)


def sigma_pass_bytes(*, nk, n_parent, n_w, nb, nb_sig, n_rmu, ns, px, py, partner, static,
                     R, passes, sum_layout, stores_rows_in_kernel, scratch, fused_w=False,
                     conj_on_load: bool = False,
                     local_rows_override: int | None = None,
                     nu_override: int | None = None):
    """The Σ node's new bytes per rank beside its residents, and its stored output blocks.

    ``R`` local rows a pass (:func:`sigma_row_plan`); ``stores_rows_in_kernel`` is the mode-7
    convolution's (``make_kconv_klead_unfold``); ``scratch(rows)`` its run-time scratch
    (:func:`gw.greens_function_kernel.sigma_kconv_scratch`).  Returns the price dict
    the kernel books (``new``), with ``blocks``, the projector's row blocks.
    When ``conj_on_load=True`` (GPU CUDA/ROCm ``device`` route), ``right`` is not
    duplicated by conjugation so ``sum_bytes = nb * (local_rows + nu)``.
    """
    from common.contract_bands import face_row_blocks
    from runtime.tiles import TILE_BYTES
    local_rows = (n_rmu // px) if local_rows_override is None else int(local_rows_override)
    nu = (n_rmu // py) if nu_override is None else int(nu_override)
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
    # ``face_raw_b=True`` borrows the canonical right face directly with zero extra full-F copy;
    # in GPU axis layout ``conj_on_load=True`` conjugates B in registers with zero +psi_1 copy).
    sum_bytes = (nb * (local_rows + (nu if conj_on_load else 2 * nu))
                 if sum_layout == "axis" else 0)
    psi_bytes = 16 * n_parent * ns * (sum_bytes + nb_sig * (local_rows + nu))
    scratch = int(scratch(stored_rows))
    return dict(d=ns, ns=ns, passes=int(passes), tile=float(TILE_BYTES), scratch=scratch,
                output_blocks=len(output_blocks), stored_rows=stored_rows, blocks=output_blocks,
                new=float(R * row_bytes + max(0, stored_rows - R) * output_row_bytes + psi_bytes + scratch))


from .subtile_stream import SubTile2DGrid, build_subtile_2d_grid, partition_spans_balanced


@dataclasses.dataclass(frozen=True)
class SigmaSubTile2DPlan(SubTile2DGrid):
    """Orbit-closed 2D ``(μ_b, ν_c)`` sub-tile / pole-slab plan for Sigma.

    Inherits the shared :class:`gw.subtile_stream.SubTile2DGrid` geometry and adds
    Sigma's ``sum_layout`` / ``subtile_psi`` execution flags.
    Backward-compatible with 1D ``SigmaPoleSlabPlan`` when ``n_col_slabs == 1``.
    """

    sum_layout: str = "axis"
    subtile_psi: bool = True

    @property
    def slab_starts(self) -> tuple[int, ...]:
        return self.row_starts

    @property
    def slab_windows(self) -> tuple[np.ndarray, ...]:
        return self.row_windows

    @property
    def is_2d_axis(self) -> bool:
        return self.sum_layout == "axis" and bool(self.subtile_psi)

    @property
    def spec(self) -> tuple[int, int, int, int, bool]:
        return (int(self.R), int(self.S_rows), int(self.S_cols), int(self.W_max), bool(self.subtile_psi))


SigmaPoleSlabPlan = SigmaSubTile2DPlan
_partition_spans_balanced = partition_spans_balanced


def _sigma_table_setup(k_unfold_plan, q_wedge, face_shape, face_band_extent, mesh_xy, kgrid, *, static: bool = False):
    """Shared geometry + G/W load-table setup for Sigma row planning and kernels."""
    from common.fft_helpers import kconv_backend
    from .greens_function_kernel import has_antiunitary_rows

    kgrid_t = tuple(int(v) for v in kgrid)
    nk = int(np.prod(kgrid_t))
    _, nb, n_rmu, ns = (int(v) for v in face_shape)
    nb_sig = nb if face_band_extent is None else int(face_band_extent)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    g_tables = k_unfold_plan.unfold_load_tables()
    w_tables = dataclasses.replace(
        q_wedge, values=None, load=None, trs_rule=("conj" if static else "pair_transpose"),
    ).load_tables(mesh_xy)
    sizes = dict(
        nk=nk, n_parent=int(k_unfold_plan.n_parent), n_w=int(w_tables.n_parent),
        nb=nb, nb_sig=nb_sig, n_rmu=n_rmu, ns=ns, px=px, py=py,
        partner=0 if static else int(has_antiunitary_rows(k_unfold_plan)), static=bool(static),
    )
    return kgrid_t, sizes, g_tables, w_tables, kconv_backend(mesh_xy, kgrid_t), max(1, n_rmu // px), max(1, n_rmu // py)


def _wrap_subtile_plan(grid, *, sum_layout: str = "axis", subtile_psi: bool = True) -> SigmaSubTile2DPlan | None:
    if grid is None:
        return None
    return SigmaSubTile2DPlan(
        **{f.name: getattr(grid, f.name) for f in dataclasses.fields(SubTile2DGrid)},
        sum_layout=str(sum_layout), subtile_psi=bool(subtile_psi),
    )


def _shared_orbit_cuts(g_src, w_src, div: int, ns: int, extra_fn=None) -> list[int]:
    from .subtile_stream import orbit_cuts
    rc = set(orbit_cuts(g_src, div, ns)) & set(orbit_cuts(w_src, div, 1))
    if extra_fn is not None:
        rc &= set(extra_fn())
    return sorted(rc)


def plan_sigma_subtile_2d(
    *, k_unfold_plan, q_wedge, face_shape, face_band_extent, mesh_xy: Mesh,
    kgrid: tuple[int, int, int], target_row_slabs: int, target_col_slabs: int = 1,
    sum_layout: str = "axis", subtile_psi: bool = True, static: bool = False,
    row_cuts: tuple[int, ...] | list[int] | None = None,
    col_cuts: tuple[int, ...] | list[int] | None = None,
    tile_bytes: float | None = None,
) -> SigmaSubTile2DPlan | None:
    """Partition Sigma's orbit-closed rows and columns into ``(N_mu, N_nu)`` uniform sub-tiles."""
    from ffi.fft import has_fused_w_parent
    kgrid_t, sizes, g_tables, w_tables, backend, local_rows, local_cols = _sigma_table_setup(
        k_unfold_plan, q_wedge, face_shape, face_band_extent, mesh_xy, kgrid, static=static)
    ns, px, py = sizes["ns"], sizes["px"], sizes["py"]
    fused_w_ok = has_fused_w_parent(mesh_xy, kgrid_t, ns, backend=backend)
    g_rsrc, w_rsrc = getattr(g_tables, "rsrc", None), getattr(w_tables, "rsrc", None)
    grid = build_subtile_2d_grid(
        local_rows, local_cols,
        target_row_slabs=int(target_row_slabs), target_col_slabs=int(target_col_slabs),
        row_cuts=(lambda: _shared_orbit_cuts(g_tables.lsrc, w_tables.lsrc, px, ns)) if row_cuts is None else row_cuts,
        col_cuts=(lambda: None if (g_rsrc is None or w_rsrc is None) else _shared_orbit_cuts(g_rsrc, w_rsrc, py, ns))
        if col_cuts is None else col_cuts,
        row_plan_fn=lambda s_cols, cuts_fn: sigma_row_plan(
            **sizes, fused_w=fused_w_ok, cuts=cuts_fn,
            nu_override=s_cols, tile_bytes=tile_bytes),
    )
    return _wrap_subtile_plan(grid, sum_layout=sum_layout, subtile_psi=subtile_psi)


def plan_sigma_pole_slabs(
    *, k_unfold_plan, q_wedge, face_shape, face_band_extent, mesh_xy: Mesh,
    kgrid: tuple[int, int, int], target_slabs: int,
    sum_layout: str = "face", subtile_psi: bool = False,
) -> SigmaSubTile2DPlan | None:
    """Partition Sigma's orbit-closed row passes into ``K`` uniform-height pole slabs (1D)."""
    return plan_sigma_subtile_2d(
        k_unfold_plan=k_unfold_plan, q_wedge=q_wedge, face_shape=face_shape,
        face_band_extent=face_band_extent, mesh_xy=mesh_xy, kgrid=kgrid,
        target_row_slabs=int(target_slabs), target_col_slabs=1,
        sum_layout=sum_layout, subtile_psi=subtile_psi,
    )


def _tangential_micro_row_bytes(
    nk: int,
    n_w: int,
    ns: int,
    nu: int,
    *,
    n_parent: int | None = None,
    partner: int = 1,
    fused_w: bool = True,
    static: bool = False,
) -> float:
    """Exact physical inner ``kconv`` micro-tile bytes per local row."""
    n_par = int(n_w) if n_parent is None else int(n_parent)
    return 16.0 * float(int(nu)) * (
        float((2 + int(partner)) * n_par * int(ns) * int(ns))
        + float(0 if fused_w else int(nk))
        + float((1 + int(not static)) * int(n_w))
    )


def _max_r_fitting(
    s_mu: int,
    s_nu: int,
    rb_micro: float,
    rem: float,
    scr_fn,
) -> int:
    """Integer binary search for max ``r in [1..s_mu]`` with ``r * rb_micro + scr_fn(r * s_nu) <= rem`` (0 if none)."""
    s_m, s_n = max(1, int(s_mu)), max(1, int(s_nu))
    rb_raw, rem_f = float(rb_micro), float(rem)
    if math.isnan(rb_raw):
        return 0
    rb = max(0.0, rb_raw)
    if not (rem_f >= rb + float(scr_fn(s_n))):
        return 0
    lo, hi = 1, s_m
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if float(mid) * rb + float(scr_fn(mid * s_n)) <= rem_f:
            lo = mid
        else:
            hi = mid - 1
    return int(lo)


def choose_sigma_3axis_plan(
    *,
    nk: int,
    n_parent: int,
    n_w: int,
    n_mu: int,
    nb: int,
    nb_sig: int,
    ns: int,
    kmax: int,
    mesh_xy,
    kgrid: tuple[int, int, int],
    budget_bytes: float,
    F_bytes: float | None = None,
    ctx_bytes: float = 0.0,
    linalg: str | None = "local",
    factor_components: int = 1,
    prefer_axis: bool = True,
    conj_on_load: bool = True,
    fused_w: bool = True,
    static: bool = False,
    partner: int | None = None,
    n_br: int = 1,
    row_cuts=None,
    col_cuts=None,
    scratch_fn=None,
    max_slabs: int = 32,
    safety_budget_frac: float = 0.84,
) -> dict:
    """Unified first-principles 3-axis Sigma tiling chooser (pure & warm-cache safe).

    Solves the single peak-memory law with ZERO live ``memory.room`` queries:
      M_peak = M_res(F_1x, W_fac, ctx) + M_psi(S_mu, S_nu) + M_W(S_mu, S_nu)
               + 16 * ns^2 * (2*Nq + Nk) * (R * S_nu) + M_scratch(Nk, ns, R*S_nu)
               <= 0.84 * M_budget

    Returns a dict with ``w_layout``, ``slab_grid`` ``(N_r, N_c)``, ``S_mu``,
    ``S_nu``, ``R``, ``n_r_windows``, ``peak_bytes``, ``budget_bytes``, and the
    exact component breakdown.
    """
    from common.fft_helpers import sigma_kconv_scratch_bytes
    from gw.mpa.sigma_tangential import _tangential_layout_residents
    from gw.subtile_stream import partition_spans_balanced, plan_windows

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = max(1, px * py)
    local_rows = max(1, int(n_mu) // px)
    local_cols = max(1, int(n_mu) // py)
    budget = max(0.0, float(budget_bytes))
    target = float(safety_budget_frac) * budget

    # Axis 1: evaluate all eligible W factor layouts ("axis", "local", "face")
    # under the same (cost, peak <= target) objective so raising budget never
    # causes a discontinuous layout flip that doubles slab count or increases cost.
    res_axis, res_local, res_face = _tangential_layout_residents(
        int(n_w), int(n_mu), int(kmax), mesh_xy=mesh_xy,
    )
    layouts: list[tuple[str, int, int]] = []
    if prefer_axis:
        layouts.append(("axis", res_axis, 0))
        if (
            linalg != "distributed"
            and int(n_w) >= ranks
            and int(factor_components) == 1
            and res_local <= res_face
        ):
            layouts.append(("local", res_local, 1))
    layouts.append(("face", res_face, 2))
    min_res_layout = min(layouts, key=lambda item: (item[1], item[2]))[0]

    _n_faces = 2.0 if (int(ns) == 4 or px != py) else 1.0
    f1x_bytes = (
        _n_faces * 16.0 * float(n_parent) * float(nb) * float(ns) * float(n_mu) / float(ranks)
        if F_bytes is None else float(F_bytes)
    )

    kgrid_t = tuple(int(v) for v in kgrid)
    eff_partner = (0 if static else 1) if partner is None else int(partner)
    eff_fused_w = bool(fused_w) and not _should_share_w_fft(nk, n_br, static=bool(static))
    if scratch_fn is None:
        _scr = lambda pairs: float(sigma_kconv_scratch_bytes(
            kgrid_t, int(ns), max(1, int(pairs)), mesh=mesh_xy, fused_w=bool(eff_fused_w)))
    else:
        _scr = lambda pairs: float(scratch_fn(max(1, int(pairs))))

    rc_list = None if row_cuts is None else sorted(int(c) for c in (row_cuts() if callable(row_cuts) else row_cuts))
    cc_list = None if col_cuts is None else sorted(int(c) for c in (col_cuts() if callable(col_cuts) else col_cuts))

    def _slab_extent(L_side: int, n_slabs: int, cuts_side) -> tuple[int, list[tuple[int, list[int], int]]]:
        """Return ``(s_max, [(slab_len, slab_cuts, max_atomic_block), ...])`` across ALL slabs."""
        if cuts_side is None:
            s_est = int(L_side) if n_slabs <= 1 else max(1, int(math.ceil(L_side / int(n_slabs))))
            return s_est, [(s_est, [], 1)]
        valid_c = [c for c in cuts_side if 0 < c < L_side]
        blocks = list(zip([0, *valid_c], [*valid_c, L_side]))
        if n_slabs <= 1 or len(blocks) < 2:
            max_blk = max((b1 - b0 for b0, b1 in blocks), default=int(L_side))
            return int(L_side), [(int(L_side), valid_c, int(max_blk))]
        groups = partition_spans_balanced(blocks, min(int(n_slabs), len(blocks)))
        slab_infos: list[tuple[int, list[int], int]] = []
        s_max = 0
        for grp in groups:
            lo_g, hi_g = int(grp[0][0]), int(grp[-1][1])
            len_g = hi_g - lo_g
            cuts_g = [c - lo_g for c in valid_c if lo_g < c < hi_g]
            max_blk_g = max(int(b1 - b0) for b0, b1 in grp)
            slab_infos.append((len_g, cuts_g, max_blk_g))
            if len_g > s_max:
                s_max = len_g
        return int(s_max), slab_infos

    cap = max(1, int(max_slabs))
    max_r = min(cap, local_rows if rc_list is None else min(local_rows, len(rc_list) + 1))
    max_c = min(cap, local_cols if cc_list is None else min(local_cols, len(cc_list) + 1))
    candidates = sorted(
        (nr * nc, abs(nr - nc), nc, nr)
        for nr in range(1, max_r + 1)
        for nc in range(1, max_c + 1)
    )
    row_ext_cache: dict[int, tuple[int, list[tuple[int, list[int], int]]]] = {}
    col_ext_cache: dict[int, int] = {}
    fb_win_cache: dict[int, tuple[int, int]] = {}
    fit_win_cache: dict[tuple[int, int], tuple[int, int]] = {}

    def _get_row_ext(nr: int):
        res = row_ext_cache.get(nr)
        if res is None:
            res = row_ext_cache[nr] = _slab_extent(local_rows, nr, rc_list)
        return res

    def _get_col_ext(nc: int) -> int:
        res = col_ext_cache.get(nc)
        if res is None:
            res = col_ext_cache[nc] = _slab_extent(local_cols, nc, cc_list)[0]
        return res

    # Slab overhead weight in micro-tile window units: balances outer slab loads
    # (psi/W synthesis) against inner row-window count ``n_win`` so barely-fitting
    # tiny-R grids (e.g. R=1..24 out of S_mu=4167 -> n_win=174+) yield smoothly to
    # the next slightly finer grid with large R and small n_win, while keeping
    # cost = area * (_SLAB_COST_WEIGHT + n_win) monotonically non-increasing in budget.
    _SLAB_COST_WEIGHT = 3
    best_fit = None
    best_key = None
    fallback_best = None
    for w_layout, w_fac_bytes, layout_rank in layouts:
        m_res = f1x_bytes + float(w_fac_bytes) + float(ctx_bytes)
        if m_res >= target and (best_fit is not None or w_layout != min_res_layout):
            continue
        for area, diff, nc, nr in candidates:
            # Exact branch-and-bound lower bound: even with n_win=1, cost >= area * (_SLAB_COST_WEIGHT + 1).
            if best_key is not None and area * (_SLAB_COST_WEIGHT + 1) > best_key[0]:
                break
            s_mu, slab_infos = _get_row_ext(nr)
            s_nu = _get_col_ext(nc)
            min_block_r = min(int(s_mu), max(info[2] for info in slab_infos))
            sum_b = float(nb) * (float(s_mu) + (float(s_nu) if conj_on_load else 2.0 * float(s_nu)))
            m_psi = 16.0 * float(n_parent) * float(ns) * (sum_b + float(nb_sig) * (float(s_mu) + float(s_nu)))
            m_w = (1.0 + float(not static)) * 16.0 * float(n_w) * float(s_mu) * float(s_nu)
            rb_micro = _tangential_micro_row_bytes(
                nk, n_w, ns, s_nu,
                n_parent=n_parent, partner=eff_partner,
                fused_w=eff_fused_w, static=bool(static),
            )
            # When n_win == 1 (R == s_mu), (W_slab, Wt_slab) IS the single window;
            # never double-count the W slice copy alongside m_w.
            rb_w_slice = 16.0 * float(s_nu) * float((1 + int(not static)) * int(n_w))
            rb_no_w = max(0.0, rb_micro - rb_w_slice)
            rem = target - (m_res + m_psi + m_w)
            if float(s_mu) * rb_no_w + _scr(s_mu * s_nu) <= rem:
                r_val, n_win = int(s_mu), 1
            else:
                r_fit = _max_r_fitting(s_mu, s_nu, rb_micro, rem, _scr)
                if r_fit < min_block_r:
                    if w_layout == min_res_layout and best_fit is None:
                        if rc_list is None:
                            fb_r, fb_n_win = int(min_block_r), max(1, -(-int(s_mu) // int(min_block_r)))
                        else:
                            fb_cached = fb_win_cache.get(nr)
                            if fb_cached is None:
                                fb_r, fb_n_win = 0, 0
                                for len_sp, cuts_sp, _ in slab_infos:
                                    r_sp, wins_sp = plan_windows(
                                        int(len_sp), 1, lambda c=cuts_sp: c, tile_bytes=float(min_block_r),
                                    )
                                    fb_r = max(fb_r, int(r_sp))
                                    fb_n_win = max(fb_n_win, len(wins_sp))
                                fb_cached = fb_win_cache[nr] = (fb_r, fb_n_win)
                            fb_r, fb_n_win = fb_cached
                        fb_micro = float(fb_r) * (rb_no_w if fb_n_win == 1 else rb_micro)
                        fb_scr = _scr(fb_r * s_nu)
                        cand_peak = m_res + m_psi + m_w + fb_micro + fb_scr
                        if fallback_best is None or cand_peak < fallback_best["peak_bytes"]:
                            fallback_best = dict(
                                w_layout=w_layout, slab_grid=(int(nr), int(nc)),
                                S_mu=int(s_mu), S_nu=int(s_nu), R=int(fb_r), n_r_windows=int(fb_n_win),
                                peak_bytes=float(cand_peak), budget_bytes=budget,
                                target_bytes=target, w_fac_bytes=int(w_fac_bytes),
                                m_res=float(m_res), m_psi=float(m_psi), m_w=float(m_w),
                                m_micro=float(fb_micro), m_scratch=float(fb_scr),
                            )
                    continue
                if rc_list is None:
                    r_val = int(r_fit)
                    n_win = max(1, -(-int(s_mu) // r_val))
                else:
                    fit_key = (nr, int(r_fit))
                    fit_cached = fit_win_cache.get(fit_key)
                    if fit_cached is None:
                        r_val, n_win = 0, 0
                        for len_sp, cuts_sp, _ in slab_infos:
                            r_sp, wins_sp = plan_windows(
                                int(len_sp), 1, lambda c=cuts_sp: c, tile_bytes=float(r_fit),
                            )
                            r_val = max(r_val, int(r_sp))
                            n_win = max(n_win, len(wins_sp))
                        fit_cached = fit_win_cache[fit_key] = (r_val, n_win)
                    r_val, n_win = fit_cached
            m_micro = float(r_val) * (rb_no_w if n_win == 1 else rb_micro)
            m_scr = _scr(r_val * s_nu)
            m_peak = m_res + m_psi + m_w + m_micro + m_scr
            entry = dict(
                w_layout=w_layout, slab_grid=(int(nr), int(nc)),
                S_mu=int(s_mu), S_nu=int(s_nu), R=int(r_val), n_r_windows=int(n_win),
                peak_bytes=float(m_peak), budget_bytes=budget,
                target_bytes=target, w_fac_bytes=int(w_fac_bytes),
                m_res=float(m_res), m_psi=float(m_psi), m_w=float(m_w),
                m_micro=float(m_micro), m_scratch=float(m_scr),
            )
            if m_peak <= target:
                cand_key = (area * (_SLAB_COST_WEIGHT + int(n_win)), area, diff, nc, nr, layout_rank)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_fit = entry
            elif w_layout == min_res_layout and (fallback_best is None or m_peak < fallback_best["peak_bytes"]):
                fallback_best = entry
    return best_fit if best_fit is not None else fallback_best


def choose_sigma_subtile_plan(
    *, mesh_xy=None, kgrid=None, k_unfold_plan=None, q_wedge=None,
    face_shape=None, face_band_extent=None, n_q_pole: int = 0, n_p_batch: int = 1,
    has_odd: bool = False, omega_is_complex: bool = False,
    omega_is_scalar: bool = False, F_bytes: float = 0.0,
    budget_bytes: float | None = None, live_room_bytes: float | None = None,
    poles_on_host: bool = False, poles_can_spill: bool = True,
    is_tangential_synth: bool = False, tangential_has_row_window: bool = False,
    tangential_row_w_extra_col: float = 0.0, tangential_row_w_extra_const: float = 0.0,
    extra_row_cuts_fn=None, extra_col_cuts_fn=None, static: bool = False,
    pole_bytes_override: float | None = None, _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None, analytical: bool = False,
    sizes: dict | None = None, platform: str | None = None, base_no_poles: float = 0.0,
    pole_store: float = 0.0, fused_w: bool | None = None,
    stores_rows_in_kernel: bool | None = None, scratch_for=None, cuts_fn=None,
    n_tau_eff: int | None = None, n_br: int = 1,
    max_slab_extents: tuple[int, int] | None = None,
):
    """Canonical 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` / 1D ``"face"`` planner for Sigma.

    Uses the exact 3-axis peak budget equation (explicitly subtracting
    ``sigma_kconv_scratch`` and charging ``M_W = 2 * 16 * Nq * S_mu * S_nu`` with
    zero ``w_col`` bloat for tangential synthesis) and static quantized budget tiers
    (NEVER reads live unbucketed ``memory.room(bucketed=False)``).
    """
    from gw.subtile_stream import (
        face_pole_k_slabs, plan_windows, select_finest_subtile_grid, select_subtile_2d_grid,
    )
    from runtime.tiles import TILE_BYTES as _TILE_BYTES

    del tangential_has_row_window
    has_w_extra = float(tangential_row_w_extra_col) > 0.0 or float(tangential_row_w_extra_const) > 0.0
    max_sr, max_sc = (
        (max(1, int(max_slab_extents[0])), max(1, int(max_slab_extents[1])))
        if max_slab_extents is not None else (None, None)
    )
    if analytical:
        from lxkit import leg_for_platform
        leg = leg_for_platform(platform or "CUDA")
        room_before_poles = float(budget_bytes) - float(base_no_poles)
        if not leg.accelerator:
            return None
        sizes_d = dict(sizes)
        local_rows = max(1, int(sizes_d["n_rmu"]) // int(sizes_d["px"]))
        local_cols = max(1, int(sizes_d["n_rmu"]) // int(sizes_d["py"]))
        use_fused_w = bool(fused_w) and not _should_share_w_fft(
            sizes_d["nk"], n_br, static=bool(static))
        _stores_in_kern = bool(stores_rows_in_kernel)
        conj_on_load = bool(leg.accelerator)
        pinned_poles, pole_bytes = 0.0, float(pole_store)
        headroom_target = max(0.0, 0.84 * float(budget_bytes) - float(base_no_poles))
        _scratch_for, _get_row_cuts, has_2d_tables = scratch_for, cuts_fn, True
    else:
        from distrib_la import mesh_platform
        from common.gpu_utils import device_budget_bytes
        from ffi.fft import (
            has_fused_w_parent,
            sigma_kconv_scratch_bytes,
            sigma_kconv_stores_rows_in_kernel,
        )
        from lxkit import leg_for_platform

        leg = leg_for_platform(mesh_platform(mesh_xy))
        if _force_subtile_2d is None and _force_pole_slabs is None and not leg.accelerator:
            return None
        _n_rmu = int(face_shape[2])
        _lr0 = max(1, _n_rmu // int(mesh_xy.shape["x"]))
        _lc0 = max(1, _n_rmu // int(mesh_xy.shape["y"]))
        if _lr0 < 2 and _lc0 < 2:
            return None
        if _force_pole_slabs is not None and _force_subtile_2d is None and (
            is_tangential_synth or static or _lr0 < 2 or min(_lr0, int(_force_pole_slabs)) <= 1
        ):
            return None
        kgrid_t, sizes_d, g_tables, w_tables, backend, local_rows, local_cols = _sigma_table_setup(
            k_unfold_plan, q_wedge, face_shape, face_band_extent, mesh_xy, kgrid, static=static)
        n_rmu, ns, px, py = sizes_d["n_rmu"], sizes_d["ns"], sizes_d["px"], sizes_d["py"]
        if _force_pole_slabs is not None and _force_subtile_2d is None:
            target_k = min(local_rows, int(_force_pole_slabs))
            if is_tangential_synth or static or local_rows < 2 or target_k <= 1:
                return None
            return plan_sigma_pole_slabs(
                k_unfold_plan=k_unfold_plan, q_wedge=q_wedge, face_shape=face_shape,
                face_band_extent=face_band_extent, mesh_xy=mesh_xy, kgrid=kgrid, target_slabs=target_k)
        fused_w_capable = has_fused_w_parent(mesh_xy, kgrid_t, ns, backend=backend)
        use_fused_w = fused_w_capable and not _should_share_w_fft(
            sizes_d["nk"], n_br, static=bool(static))
        conj_on_load = True
        g_rsrc, w_rsrc = getattr(g_tables, "rsrc", None), getattr(w_tables, "rsrc", None)
        has_2d_tables = (g_rsrc is not None and w_rsrc is not None)
        cuts_cache: dict[str, list[int]] = {}

        def _get_row_cuts() -> list[int]:
            val = cuts_cache.get("r")
            if val is None:
                val = cuts_cache["r"] = _shared_orbit_cuts(
                    g_tables.lsrc, w_tables.lsrc, px, ns, extra_row_cuts_fn,
                )
            return val

        def _get_col_cuts() -> list[int]:
            val = cuts_cache.get("c")
            if val is None:
                val = cuts_cache["c"] = (
                    _shared_orbit_cuts(g_rsrc, w_rsrc, py, ns, extra_col_cuts_fn)
                    if has_2d_tables else []
                )
            return val
        _stores_in_kern = sigma_kconv_stores_rows_in_kernel(
            kgrid_t, ns, mesh=mesh_xy, backend=backend, fused_w=bool(use_fused_w),
        )

        def _scratch_for(nu_val: int):
            return lambda rows: int(sigma_kconv_scratch_bytes(
                kgrid_t, ns, int(rows) * int(nu_val),
                mesh=mesh_xy, backend=backend, fused_w=bool(use_fused_w),
            ))

    _w_extra_for = lambda s_cols: (
        int(math.ceil(float(tangential_row_w_extra_col) * float(s_cols) + float(tangential_row_w_extra_const)))
        if has_w_extra else 0
    )

    def _psi_sub_for(s_m: int, s_n: int) -> float:
        sum_b = float(sizes_d["nb"]) * (float(s_m) + (float(s_n) if conj_on_load else 2.0 * float(s_n)))
        return 16.0 * float(sizes_d["n_parent"]) * float(sizes_d["ns"]) * (
            sum_b + float(sizes_d["nb_sig"]) * (float(s_m) + float(s_n))
        )

    def _row_bytes_for(s_cols: int) -> float:
        if is_tangential_synth:
            rb_tan = _tangential_micro_row_bytes(
                sizes_d["nk"], sizes_d["n_w"], sizes_d["ns"], int(s_cols),
                n_parent=sizes_d["n_parent"], partner=sizes_d["partner"],
                fused_w=use_fused_w, static=bool(static),
            )
            return float(rb_tan + (_w_extra_for(int(s_cols)) if has_w_extra else 0))
        rb_base = _sigma_row_bytes(
            **{k: sizes_d[k] for k in ("nk", "n_parent", "n_w", "nb", "nb_sig", "ns", "partner", "static")},
            nu=int(s_cols), fused_w=use_fused_w,
        )
        return float(rb_base + (_w_extra_for(int(s_cols)) if has_w_extra else 0))

    def _row_plan_for(s_cols: int, c_fn, *, tile_bytes: float | None = None):
        if is_tangential_synth or has_w_extra:
            row_b = int(math.ceil(_row_bytes_for(int(s_cols))))
            return plan_windows(local_rows, row_b, c_fn, tile_bytes=tile_bytes)
        return sigma_row_plan(
            **sizes_d, fused_w=use_fused_w, cuts=c_fn,
            nu_override=int(s_cols), tile_bytes=tile_bytes,
        )

    def _rb_w_slice_for(s_cols: int) -> float:
        return 16.0 * float(int(s_cols)) * float((1 + int(not static)) * int(sizes_d["n_w"]))

    def _row_bytes_no_w_for(s_cols: int) -> float:
        return max(0.0, _row_bytes_for(int(s_cols)) - _rb_w_slice_for(int(s_cols)))

    def _micro_tile_budget_for(s_m: int, s_n: int, target_b: float, *, m_w: float = 0.0) -> float:
        """Exact 3-axis micro-tile budget: max ``r * rb`` solving ``r * rb + scr(r) <= rem``."""
        s_m_i, s_n_i = max(1, int(s_m)), max(1, int(s_n))
        psi_sub = _psi_sub_for(s_m_i, s_n_i)
        rem = float(target_b) - psi_sub - float(m_w)
        rb_n = max(1.0, _row_bytes_for(s_n_i))
        scr_rows = _scratch_for(s_n_i)
        if is_tangential_synth:
            # When the entire slab fits in 1 window (R == s_m), (W_slab, Wt_slab) IS
            # the window; do not double-count the W slice copy alongside m_w.
            # Return full local_rows * ceil(rb_n) so plan_windows(local_rows, ...)
            # takes its O(1) single-window fast path instead of bisecting local_rows
            # into shorter windows (< s_m) and falsely splitting a 1-window slab.
            rb_no_w = _row_bytes_no_w_for(s_n_i)
            if float(s_m_i) * rb_no_w + float(scr_rows(s_m_i)) <= rem:
                return float(local_rows) * float(math.ceil(rb_n))
        r_fit = _max_r_fitting(
            s_m_i, s_n_i, rb_n, rem,
            lambda pairs: float(scr_rows(max(1, int(pairs) // s_n_i))),
        )
        if r_fit < 1:
            return 0.0
        return float(r_fit) * float(math.ceil(rb_n))

    if not analytical:
        def _build_subtile_2d(req_r: int, req_c: int, *, tile_bytes: float | None = None):
            return _wrap_subtile_plan(build_subtile_2d_grid(
                local_rows, local_cols, target_row_slabs=int(req_r), target_col_slabs=int(req_c),
                row_cuts=_get_row_cuts(), col_cuts=(_get_col_cuts() if has_2d_tables else None),
                row_plan_fn=lambda sc, cf: _row_plan_for(sc, cf, tile_bytes=tile_bytes)))

        if _force_subtile_2d is not None:
            req_r, req_c = int(_force_subtile_2d[0]), int(_force_subtile_2d[1])
            if (req_r <= 1 and req_c <= 1) or (req_r > 1 and local_rows < 2 and req_c <= 1):
                return None
            return _build_subtile_2d(min(local_rows, max(1, req_r)), min(local_cols, max(1, req_c)))

        budget = float(device_budget_bytes()) if budget_bytes is None else float(budget_bytes)
        ranks = max(1, int(mesh_xy.size))
        q_face_b = 16.0 * float(n_q_pole) * float(n_rmu) * float(n_rmu) / float(ranks)
        if pole_bytes_override is not None:
            pole_bytes = float(pole_bytes_override)
        elif is_tangential_synth:
            pole_bytes = (1.0 + float(not static)) * 16.0 * float(sizes_d["n_w"]) * float(local_rows) * float(local_cols)
        elif static:
            pole_bytes = q_face_b
        else:
            om_b = 0.0 if omega_is_scalar else (16.0 if omega_is_complex else 8.0)
            pole_bytes = ((om_b + (48.0 if has_odd else 16.0)) / 16.0) * float(n_p_batch) * q_face_b
        # Warm-cache invariant: NEVER read live unbucketed memory.room(bucketed=False).
        # If an external caller (e.g. COHSEX) passes live_room_bytes, quantize via memory.bucket.
        if live_room_bytes is not None and not is_tangential_synth:
            from lxkit import memory as _mem
            live_room = float(_mem.bucket(max(0.0, float(live_room_bytes))))
        else:
            live_room = None
        room_before_poles = min(budget - float(F_bytes), live_room) if live_room is not None else (budget - float(F_bytes))
        effective_live = max(float(F_bytes), float(budget) - live_room) if live_room is not None else float(F_bytes)
        headroom_target = max(0.0, 0.84 * float(budget) - effective_live)
        gate_1x1 = min(0.90 * max(0.0, room_before_poles), headroom_target)
        pinned_poles = 0.0 if (is_tangential_synth or poles_on_host or poles_can_spill) else pole_bytes
        R_1x1, win_1x1 = sigma_row_plan(**sizes_d, fused_w=use_fused_w, cuts=_get_row_cuts)
        slab_cap_exceeded = (
            max_sr is not None and (local_rows > max_sr or local_cols > max_sc)
        )
        if has_2d_tables:
            if is_tangential_synth:
                m_w_1x1 = (1.0 + float(not static)) * 16.0 * float(sizes_d["n_w"]) * float(local_rows) * float(local_cols)
                rb_1x1_eff = (
                    _row_bytes_no_w_for(local_cols)
                    if (len(win_1x1) == 1 or int(R_1x1) >= local_rows)
                    else _row_bytes_for(local_cols)
                )
                need_axis_1x1 = (
                    m_w_1x1 + _psi_sub_for(local_rows, local_cols)
                    + float(R_1x1) * rb_1x1_eff
                    + float(_scratch_for(local_cols)(int(R_1x1)))
                )
            else:
                axis_1x1 = sigma_pass_bytes(
                    **sizes_d, R=R_1x1, passes=len(win_1x1), sum_layout="axis",
                    stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w,
                    conj_on_load=conj_on_load, scratch=_scratch_for(local_cols))
                need_axis_1x1 = pole_bytes + float(axis_1x1["new"])
            if not slab_cap_exceeded and need_axis_1x1 <= gate_1x1:
                return None
            # For tangential 1x1 where full W_slab fits once R narrows below TILE_BYTES:
            if not slab_cap_exceeded and is_tangential_synth and room_before_poles > 0.0:
                tc_1d = _micro_tile_budget_for(local_rows, local_cols, gate_1x1, m_w=m_w_1x1)
                if tc_1d >= _row_bytes_for(local_cols):
                    R_1d, win_1d = _row_plan_for(local_cols, _get_row_cuts, tile_bytes=tc_1d)
                    need_1d = (
                        m_w_1x1 + _psi_sub_for(local_rows, local_cols)
                        + float(R_1d) * _row_bytes_for(local_cols)
                        + float(_scratch_for(local_cols)(int(R_1d)))
                    )
                    if len(win_1d) > 1 and int(R_1d) < local_rows and need_1d <= gate_1x1:
                        tbl_1d = np.zeros((len(win_1d), 4), dtype=np.int32)
                        for _wi, (_s_w, _lo_w, _hi_w) in enumerate(win_1d):
                            tbl_1d[_wi] = (int(_s_w), int(_s_w), int(_lo_w), int(_hi_w))
                        return SigmaSubTile2DPlan(
                            n_row_slabs=1, n_col_slabs=1,
                            R=int(R_1d), S_rows=local_rows, S_cols=local_cols,
                            W_max=len(win_1d),
                            row_starts=(0,), row_spans=((0, local_rows),),
                            row_windows=(tbl_1d,),
                            col_starts=(0,), col_spans=((0, local_cols),),
                            sum_layout="axis", subtile_psi=True,
                        )

    if analytical and is_tangential_synth:
        slab_cap_exceeded = (
            max_sr is not None and (local_rows > max_sr or local_cols > max_sc)
        )
        gate_1x1 = min(0.90 * max(0.0, room_before_poles), headroom_target)
        if not slab_cap_exceeded and room_before_poles > 0.0:
            m_w_1x1 = (1.0 + float(not static)) * 16.0 * float(sizes_d["n_w"]) * float(local_rows) * float(local_cols)
            R_1x1, win_1x1 = sigma_row_plan(**sizes_d, fused_w=use_fused_w, cuts=_get_row_cuts)
            rb_1x1_eff = (
                _row_bytes_no_w_for(local_cols)
                if (len(win_1x1) == 1 or int(R_1x1) >= local_rows)
                else _row_bytes_for(local_cols)
            )
            need_axis_1x1 = (
                m_w_1x1 + _psi_sub_for(local_rows, local_cols)
                + float(R_1x1) * rb_1x1_eff
                + float(_scratch_for(local_cols)(int(R_1x1)))
            )
            if need_axis_1x1 <= gate_1x1:
                return None
            tc_1d = _micro_tile_budget_for(local_rows, local_cols, gate_1x1, m_w=m_w_1x1)
            if tc_1d >= _row_bytes_for(local_cols):
                R_1d, win_1d = _row_plan_for(local_cols, _get_row_cuts, tile_bytes=tc_1d)
                pass_new_1d = (
                    _psi_sub_for(local_rows, local_cols)
                    + float(R_1d) * _row_bytes_for(local_cols)
                    + float(_scratch_for(local_cols)(int(R_1d)))
                )
                if len(win_1d) > 1 and int(R_1d) < local_rows and (m_w_1x1 + pass_new_1d) <= gate_1x1:
                    return dict(
                        subtile_2d=(1, 1),
                        s_mu=local_rows,
                        s_nu=local_cols,
                        R=int(R_1d),
                        poles_sub=float(m_w_1x1),
                        pass_new=float(pass_new_1d),
                    )

    if has_2d_tables:
        row_cuts = None if analytical else _get_row_cuts()
        col_cuts = None if analytical else _get_col_cuts()
        cuts_est = _get_row_cuts if analytical else (lambda: row_cuts)
        row_plan_cache: dict[int, tuple[int, int]] = {}
        est_cache: dict[tuple[int, int], tuple[int, int, float, float]] = {}
        cur_target = [max(0.0, 0.90 * room_before_poles)]

        def _on_pass_target(t_val: float) -> None:
            cur_target[0] = max(0.0, float(t_val))
            est_cache.clear()

        def _poles_sub_for(s_m: int, s_n: int) -> float:
            if is_tangential_synth:
                return (1.0 + float(not static)) * 16.0 * float(sizes_d["n_w"]) * float(s_m) * float(s_n)
            return pinned_poles + pole_bytes * (float(s_m) / float(local_rows)) * (float(s_n) / float(local_cols))

        def _subtile_cost(r_val: int, p_val: int, s_m: int, s_n: int) -> tuple[float, float]:
            poles_sub = _poles_sub_for(s_m, s_n)
            if is_tangential_synth:
                # When p_val == 1 (R >= s_m), (W_slab, Wt_slab) IS the single window;
                # never double-count the W slice copy alongside poles_sub (matches choose_sigma_3axis_plan).
                rb_eff = (
                    _row_bytes_no_w_for(int(s_n))
                    if (int(p_val) == 1 or int(r_val) >= int(s_m))
                    else _row_bytes_for(int(s_n))
                )
                pass_new = (
                    _psi_sub_for(s_m, s_n)
                    + float(r_val) * rb_eff
                    + float(_scratch_for(int(s_n))(int(r_val)))
                )
                return poles_sub, pass_new
            pass_e = sigma_pass_bytes(
                **sizes_d, R=int(r_val), passes=int(p_val), sum_layout="axis",
                stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w,
                conj_on_load=conj_on_load, local_rows_override=int(s_m), nu_override=int(s_n),
                scratch=_scratch_for(int(s_n)))
            pass_new = float(pass_e["new"]) + (float(r_val) * float(_w_extra_for(int(s_n))) if has_w_extra else 0.0)
            return poles_sub, pass_new

        def _need_est(est_sm: int, est_sn: int) -> float:
            if max_sr is not None and (int(est_sm) > max_sr or int(est_sn) > max_sc):
                return float("inf")
            w_s = _poles_sub_for(est_sm, est_sn)
            rb_n = max(1.0, _row_bytes_for(int(est_sn)))
            tc_raw = _micro_tile_budget_for(est_sm, est_sn, cur_target[0], m_w=w_s)
            tc = tc_raw if is_tangential_synth else min(tc_raw, float(_TILE_BYTES))
            if tc < rb_n:
                r_est, p_est = 1, max(1, int(est_sm))
            else:
                row_b_i = max(1, int(math.ceil(rb_n)))
                fit_rows = max(min(1, local_rows), min(local_rows, int(float(tc) // float(row_b_i))))
                if fit_rows >= local_rows:
                    r_est, p_est = int(est_sm), 1
                else:
                    cached_rp = row_plan_cache.get(fit_rows)
                    if cached_rp is None:
                        r_e, w_e = plan_windows(local_rows, 1, cuts_est, tile_bytes=float(fit_rows))
                        cached_rp = row_plan_cache[fit_rows] = (int(r_e), len(w_e))
                    r_est, p_est = cached_rp
                    r_est = min(int(r_est), int(est_sm))
                    p_est = min(int(p_est), max(1, -(-int(est_sm) // max(1, r_est))))
            poles_sub, pass_new = _subtile_cost(r_est, p_est, est_sm, est_sn)
            est_cache[(est_sm, est_sn)] = (r_est, p_est, poles_sub, pass_new)
            return poles_sub + pass_new

        def _sigma_cost_fn(n_r: int, n_c: int, s_m: int, s_n: int, cand) -> float:
            if cand is not None:
                return float(int(cand.n_row_slabs) * int(cand.n_col_slabs) * (3 + int(cand.W_max)))
            entry = est_cache.get((int(s_m), int(s_n)))
            p_est = int(entry[1]) if entry is not None else max(1, int(s_m))
            return float(int(n_r) * int(n_c) * (3 + p_est))

        def _build_adaptive(req_r: int, req_c: int):
            est_sm = max(1, int(math.ceil(local_rows / int(req_r))))
            est_sn = max(1, int(math.ceil(local_cols / int(req_c))))
            tc_raw = _micro_tile_budget_for(est_sm, est_sn, cur_target[0], m_w=_poles_sub_for(est_sm, est_sn))
            tc = max(
                _row_bytes_for(est_sn),
                tc_raw if is_tangential_synth else min(tc_raw, float(_TILE_BYTES)),
            )
            cand = _build_subtile_2d(req_r, req_c, tile_bytes=tc)
            if cand is not None and (cand.S_rows > est_sm or cand.S_cols > est_sn):
                tc_act_raw = _micro_tile_budget_for(
                    cand.S_rows, cand.S_cols, cur_target[0],
                    m_w=_poles_sub_for(cand.S_rows, cand.S_cols))
                tc_act = tc_act_raw if is_tangential_synth else min(tc_act_raw, float(_TILE_BYTES))
                if 0.0 < tc_act < tc:
                    cand = _build_subtile_2d(req_r, req_c, tile_bytes=max(_row_bytes_for(cand.S_cols), tc_act))
            return cand

        _verify_act = None if analytical else (
            lambda c: (
                float("inf")
                if (max_sr is not None and (int(c.S_rows) > max_sr or int(c.S_cols) > max_sc))
                else sum(_subtile_cost(c.R, c.W_max, c.S_rows, c.S_cols))
            )
        )
        sel = select_subtile_2d_grid(
            local_rows, local_cols, need_bytes_fn=_need_est, room_bytes=room_before_poles,
            safety=0.90, max_slabs=32,
            max_row_slabs=(None if analytical else len(row_cuts) + 1),
            max_col_slabs=(None if analytical else len(col_cuts) + 1),
            ns=int(sizes_d["ns"]),
            # No "face" SUMMA fallback is reachable for static / tangential synthesis callers;
            # disable the SUMMA crossover cap so they do not slam into 32x32 R=1.
            n_tau_eff=(None if (static or is_tangential_synth or has_w_extra) else n_tau_eff),
            build_fn=(None if analytical else _build_adaptive),
            verify_need_fn=_verify_act, headroom_target_bytes=headroom_target,
            on_pass_target=_on_pass_target,
            cost_fn=_sigma_cost_fn,
            cost_lb_per_area=4.0)
        if analytical:
            # For mandatory sub-tile callers (tangential synth / static / extra W),
            # never return None into a 1x1 face OOM when 1x1 does not fit the gate.
            # Pole-batch (GN/HL-PPM) keeps returning None so callers enter the lower-memory
            # face_pole_k_slabs fallback instead of duplicating axis banks.
            if sel is None and (is_tangential_synth or static or has_w_extra):
                gate_ana = min(0.90 * max(0.0, room_before_poles), headroom_target)
                need_1x1_ana = _need_est(local_rows, local_cols)
                if room_before_poles <= 0.0 or need_1x1_ana > gate_ana:
                    cur_target[0] = 0.0
                    row_plan_cache.clear()
                    est_cache.clear()
                    sel = select_finest_subtile_grid(
                        local_rows,
                        local_cols,
                        max_slabs=32,
                        ns=int(sizes_d["ns"]),
                    )
            if sel is None:
                return None
            n_mu, n_nu, s_mu, s_nu = sel
            if (s_mu, s_nu) not in est_cache:
                _need_est(s_mu, s_nu)
            if (s_mu, s_nu) in est_cache:
                r_est, _p_est, poles_sub, pass_new = est_cache[(s_mu, s_nu)]
            else:
                r_est = 1
                poles_sub, pass_new = _subtile_cost(r_est, max(1, int(s_mu)), s_mu, s_nu)
            return dict(subtile_2d=(n_mu, n_nu), s_mu=s_mu, s_nu=s_nu, R=r_est, poles_sub=poles_sub, pass_new=pass_new)
        if sel is not None:
            return sel
        # Never fall back to full 1x1 face when room_before_poles <= 0 or when a
        # static/tangential caller exceeded gate_1x1; select the finest valid
        # (N_r, N_c) sub-tile grid available on the orbit cuts.
        if need_axis_1x1 > gate_1x1 and (room_before_poles <= 0.0 or is_tangential_synth or static):
            cur_target[0] = 0.0
            row_plan_cache.clear()
            est_cache.clear()
            cand = select_finest_subtile_grid(
                local_rows,
                local_cols,
                max_slabs=32,
                row_cuts=row_cuts,
                col_cuts=col_cuts,
                ns=int(sizes_d["ns"]),
                build_fn=_build_adaptive,
            )
            if cand is not None:
                return cand

    if analytical or (has_2d_tables and need_axis_1x1 <= room_before_poles) or is_tangential_synth or static:
        return None
    price = sigma_pass_bytes(
        **sizes_d, R=R_1x1, passes=len(win_1x1), sum_layout="face",
        stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w, scratch=_scratch_for(local_cols))
    target_k = face_pole_k_slabs(local_rows, pole_bytes, float(price["new"]), room_before_poles, gate_1x1=gate_1x1)
    if target_k is None:
        return None
    return plan_sigma_pole_slabs(
        k_unfold_plan=k_unfold_plan, q_wedge=q_wedge, face_shape=face_shape,
        face_band_extent=face_band_extent, mesh_xy=mesh_xy, kgrid=kgrid, target_slabs=target_k)


class _FaceLeftDispatch:
    """Shared proxy dispatching between ``psi_nmu`` (1-face) and ``psi_mun`` (2-face) left layouts."""

    def __init__(self, fn_mun, fn_nmu, pick_nmu):
        self._fn_mun, self._fn_nmu, self._pick_nmu = fn_mun, fn_nmu, pick_nmu

    def for_left_nmu(self, left_is_nmu: bool):
        return self._fn_nmu if left_is_nmu else self._fn_mun

    def _pick(self, args, kwargs):
        yr = args[1] if len(args) > 1 else kwargs.get("psi_coh_yr")
        return self._fn_nmu if self._pick_nmu(args[0], yr) else self._fn_mun

    def __call__(self, *args, **kwargs):
        return self._pick(args, kwargs)(*args, **kwargs)

    def lower(self, *args, **kwargs):
        return self._pick(args, kwargs).lower(*args, **kwargs)

    def trace(self, *args, **kwargs):
        return self._pick(args, kwargs).trace(*args, **kwargs)


def _sigma_subtile_kernel(*, mesh_xy, kgrid, brackets, face_shape, face_band_extent,
                          energy_windows, k_unfold_plan, q_wedge, static=False,
                          sum_layout="axis", defer_finish=False,
                          pole_slab_spec: tuple | None = None):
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
    """
    from common.contract_bands import contract_bands_block_reshard
    from common.fft_helpers import (make_kconv_klead_unfold, make_kfft_klead_unfold,
                                    sigma_kconv_scratch_bytes, x_block_rows)
    from distrib_la import gemm_plan
    from ffi.fft import has_fused_w_parent
    from .greens_function_kernel import (build_G_parents, uses_device_conj_b)
    from .subtile_stream import (GREEN_ROWS_SPEC, is_psi_nmu_sharding, orbit_cuts,
                                 projection_complete, scan_passes, window_green_rows,
                                 window_load, window_load_2d, window_mun_rows_from_nmu,
                                 window_rows, window_tables, window_tables_2d, _window_table)

    kgrid, sizes, g_tables, w_tables, backend, local_rows, nu = _sigma_table_setup(
        k_unfold_plan, q_wedge, face_shape, face_band_extent, mesh_xy, kgrid, static=static)
    nk, nb, nb_sig, n_rmu, ns = sizes["nk"], sizes["nb"], sizes["nb_sig"], sizes["n_rmu"], sizes["ns"]
    n_parent, px, py = sizes["n_parent"], sizes["px"], sizes["py"]
    if int(w_tables.lsrc.shape[1]) != n_rmu or int(g_tables.lsrc.shape[1]) != n_rmu * ns:
        raise ValueError(
            f"Sigma tau: W's q-wedge tables carry {w_tables.lsrc.shape[1]} left endpoints and "
            f"the Green's {g_tables.lsrc.shape[1]}; the faces carry {n_rmu} centroids x {ns}")
    selectors = (None,) if brackets is None else tuple((int(lo), None if hi is None else int(hi)) for lo, hi in brackets)
    n_br = len(selectors)
    _share_w_fft = _should_share_w_fft(nk, n_br, static=bool(static))
    fused_w_capable = has_fused_w_parent(mesh_xy, kgrid, ns, backend=backend)
    # Memory-model fused-W flag: True when native fused W-parent (CUDA mathdx or
    # ROCm kbox_wparent) omits standalone W_R materialization (and W IFFT is not hoisted).
    fused_w_mem = fused_w_capable and not _share_w_fft
    # Kernel-dispatch flag: n_br == 1 also passes w_tables on ROCm/CPU so ROCm's
    # fused W-parent kernel (rocm_kbox_wparent_target) stays active.
    use_fused_w = fused_w_mem or (n_br == 1)
    slab_S = local_rows
    nu_eff = nu
    subtile_psi = False
    if pole_slab_spec is not None:
        if energy_windows:
            raise ValueError("Sigma pole_slab_spec does not support energy_windows")
        if len(pole_slab_spec) == 3:
            slab_R, slab_S, slab_W_max = (int(v) for v in pole_slab_spec)
        elif len(pole_slab_spec) == 4:
            slab_R, slab_S, nu_eff, slab_W_max = (int(v) for v in pole_slab_spec)
            subtile_psi = (sum_layout == "axis")
        elif len(pole_slab_spec) == 5:
            slab_R, slab_S, nu_eff, slab_W_max = (int(v) for v in pole_slab_spec[:4])
            subtile_psi = bool(pole_slab_spec[4])
        else:
            raise ValueError(f"Sigma pole_slab_spec expects 3, 4, or 5 entries; got {pole_slab_spec!r}")
        R = slab_R
        windows = ((0, 0, slab_R),) * slab_W_max
        whole = False
    else:
        R, windows = sigma_row_plan(**sizes, fused_w=fused_w_mem, cuts=lambda: sorted(
            set(orbit_cuts(g_tables.lsrc, px, ns)) & set(orbit_cuts(w_tables.lsrc, px, 1))))
        whole = len(windows) == 1
    has_col_subtile = (nu_eff < nu)
    n_right_global = py * nu_eff
    use_conj_right = (sum_layout == "axis" and uses_device_conj_b(mesh_xy))
    mult = -1.0 / np.sqrt(float(nk))
    # One window shape for every pass: the host tables give the k-convolution
    # its shapes, and each pass reads g_load/w_load's cut (window_load / window_load_2d).
    if has_col_subtile:
        tables = window_tables_2d(g_tables, R, nu_eff, px, py, ns)
        w_win_tables = window_tables_2d(w_tables, R, nu_eff, px, py, 1)
    else:
        tables = g_tables if whole else window_tables(g_tables, R, px, ns)
        w_win_tables = w_tables if whole else window_tables(w_tables, R, px, 1)
    # P3: only hoist Mode-9 kconv9(W) across brackets when nk >= 256 and n_br >= 3
    # (exact same predicate as sigma_row_plan / choose_sigma_3axis_plan / choose_sigma_subtile_plan).
    # Single-bracket (n_br == 1) always keeps use_fused_w=True so ROCm Frontier's
    # fused W-parent kernel (rocm_kbox_wparent_target) stays active.
    kconv9 = None if use_fused_w else make_kfft_klead_unfold(
        mesh_xy, kgrid, w_win_tables, norm="ortho")
    # Not warmed: the plan runs inside the window executable.
    gemm = gemm_plan(mesh_xy, m=px * R * ns, k=nb, n=n_right_global * ns, nq=n_parent,
                     dtype=jnp.complex128, layout=sum_layout, enable_active_range=True,
                     warmup=False)
    conv = make_kconv_klead_unfold(mesh_xy, kgrid, tables,
                                   store_rows=k_unfold_plan.parent_full_rows,
                                   norm="ortho", mult=mult,
                                   w_tables=(w_win_tables if use_fused_w else None))
    def _pass_scratch(rows):
        return int(sigma_kconv_scratch_bytes(
            kgrid, ns, int(rows) * int(nu_eff),
            mesh=mesh_xy, backend=backend, fused_w=bool(fused_w_mem),
        ))

    price = sigma_pass_bytes(
        **sizes, R=R, passes=len(windows), sum_layout=sum_layout,
        stores_rows_in_kernel=conv.stores_rows_in_kernel,
        fused_w=fused_w_mem,
        conj_on_load=use_conj_right,
        local_rows_override=(slab_S if subtile_psi else None),
        nu_override=(nu_eff if has_col_subtile else None),
        scratch=_pass_scratch)
    output_blocks, stored_rows = price.pop("blocks"), price["stored_rows"]
    from common.gpu_utils import device_budget_bytes
    batch_brackets, extra_batch_bytes = _should_batch_brackets_w_unfold(
        n_br=n_br,
        use_fused_w=use_fused_w,
        fused_w_capable=fused_w_capable,
        output_blocks=output_blocks,
        pole_slab_spec=pole_slab_spec,
        n_parent=n_parent,
        ns=ns,
        R=R,
        nu_eff=nu_eff,
        partner=sizes["partner"],
        base_pass_new_bytes=float(price["new"]),
        budget_bytes=float(device_budget_bytes()),
    )
    if batch_brackets:
        price["new"] = float(price["new"]) + float(extra_batch_bytes)
    price["batched_brackets"] = bool(batch_brackets)
    project = contract_bands_block_reshard(
        mesh_xy, channels="none", layout="axis", face_shape=(n_parent, nb, px * R, ns),
        right_face_shape=(n_parent, nb, n_right_global, ns), face_band_extent=face_band_extent,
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
          f"({local_rows} per rank, fused_w={use_fused_w}, n_brackets={n_br}, "
          f"batched_brackets={batch_brackets})")
    partial_spec = NamedSharding(mesh_xy, P(None, ("x", "y")))
    w_spec = P(None, "x", "y")
    output_bounds = (None if output_blocks == (None,) else _window_table(tuple(
        (b[0], b[0] + (b[3] - 1) * b[2] + b[1]) for b in output_blocks)))

    def _constrain_operands(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                            left_face_is_nmu: bool):
        # Axis operands arrive preformed; face operands remain the borrowed
        # canonical arrays (1x psi_nmu or 2x psi_mun), including the right face's separate spin axis.
        if sum_layout == "axis":
            rows_spec = GREEN_ROWS_SPEC
        elif left_face_is_nmu:
            rows_spec = P(None, "x", None, "y")
        else:
            rows_spec = P(None, None, "x", "y")
        right_spec = P(None, None, "y") if sum_layout == "axis" else P(None, "x", None, "y")
        rows_all = jax.lax.with_sharding_constraint(psi_coh_xn, NamedSharding(mesh_xy, rows_spec))
        g_right = jax.lax.with_sharding_constraint(psi_coh_yr, NamedSharding(mesh_xy, right_spec))
        left_all, right_all = projection_complete(psi_proj_xr, psi_proj_yn, mesh_xy)
        return rows_all, g_right, left_all, right_all, rows_spec

    def _green_window(rows_all, rows_spec, left_face_is_nmu: bool, s=None):
        if sum_layout == "axis":
            return window_green_rows(rows_all, mesh_xy, s, None if s is None else R), False
        if left_face_is_nmu:
            if s is None:
                return rows_all, True
            return window_mun_rows_from_nmu(rows_all, mesh_xy, s, R, input_layout="face"), False
        return (rows_all if s is None else window_rows(rows_all, mesh_xy, s, R, axis=2, spec=rows_spec)), False

    def _call_conv(G_in, Gt_in, W, Wt, w_prep, w_load, g_pass, *, conj_partner,
                   block_rows=None, live_in=None):
        if use_fused_w:
            return conv(G_in, Gt_in, W, Wt=Wt, conj_partner=conj_partner,
                        rows=block_rows, load=g_pass, w_load=w_load, live=live_in)
        return conv(G_in, Gt_in, w_prep, conj_partner=conj_partner,
                    rows=block_rows, load=g_pass, live=live_in)

    def _convolve_project(G, W, Wt, w_prep, w_load, g_pass, faces, acc, rows_live=None):
        if output_blocks == (None,):
            # On output_blocks == (None,), whole=True already passes rows_live=None
            # and tiled/slabbed paths mask dead rows to lsrc=-1 in window_load(_2d)
            # plus zero dead projection rows in window_rows(..., live=(lo, hi)).
            # Passing live_in=None on mathdx / ROCm kbox_wparent fused-W hits the
            # non-live (kLiveBit=0 / LRX_LIVE=0) image instead of cold-compiling a
            # duplicate live=1 variant.
            sigma = _call_conv(
                G.G, G.transpose, W, Wt, w_prep, w_load, g_pass,
                conj_partner=G.conj_partner,
                live_in=(None if (fused_w_capable and use_fused_w) else rows_live))
            return project.accumulate(faces, sigma, acc=acc)

        out_idx_tbl = jax.lax.optimization_barrier(
            jnp.arange(len(output_blocks), dtype=jnp.int32))

        def body(total, j):
            # The runtime live operand binds each convolution to
            # its scan iteration, preventing loop-invariant lifting
            # of all stored outputs beside the whole orbit Green.
            total, j, bounds = jax.lax.optimization_barrier((
                total, j, jax.lax.dynamic_index_in_dim(output_bounds, j, 0, keepdims=False)))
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
                sigma = _call_conv(G.G, G.transpose, W, Wt, w_prep, w_load, g_pass,
                                   conj_partner=G.conj_partner,
                                   block_rows=block_rows, live_in=stored_live)
                return project.accumulate(faces, sigma, rows=block_rows, acc=total)
            branches = tuple(partial(block, block_rows=b) for b in output_blocks)
            return jax.lax.switch(j, branches, total), None
        return jax.lax.scan(body, acc, out_idx_tbl, unroll=1)[0]

    def _run_passes(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                    E_A, mask_A, E_min, E_max, E_ref_A, t_node, load, g_load,
                    pass_w_fn, slab_windows=None, col_spec=None,
                    left_face_is_nmu: bool = False, pass_windows=None):
        if load is None or g_load is None:
            raise ValueError("Sigma tau: W on the q wedge and the Green kconv call need their device "
                             "load tables (load, g_load = sigma_kconv_tables)")
        rows_all, g_right, left_all, right_all, rows_spec = _constrain_operands(
            psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn, left_face_is_nmu)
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

        def one_pass(accs, W, Wt, rows, left, w_load, g_pass, rows_live=None,
                     pass_left_nmu: bool = False):
            # ``rows_live``: a padded window's live rows [lo, hi); the
            # k-convolutions skip the rest and return them zero.
            # With use_fused_w=True, Mode 9 scalar W unfold+IFFT is fused directly
            # into Mode 7 (zero W_R HBM materialization!).
            w_prep = None if use_fused_w else kconv9(W, Wt, w_load, live=rows_live)
            faces = (left, faces_right)

            def _eval_bracket(acc, bounds_b):
                G = build_G_parents(
                    rows, g_right if sum_layout == "face" else None,
                    phases=phases_all, layout=sum_layout, gemm=gemm,
                    k_unfold_plan=k_unfold_plan, real_weights=static_rw,
                    band_range=bounds_b, right=g_right if sum_layout == "axis" else None,
                    conj_right=use_conj_right, left_is_nmu=pass_left_nmu)
                return _convolve_project(
                    G, W, Wt, w_prep, w_load, g_pass, faces, acc, rows_live)

            if n_br == 1:
                sel0 = selectors[0]
                if sel0 is not None and sel0[1] is not None and sel0[0] >= sel0[1]:
                    return accs
                bounds_0 = (live_lo[0], live_hi[0])
                if brackets is None:
                    return _eval_bracket(accs, bounds_0)
                return jax.lax.cond(
                    jax.lax.optimization_barrier(n_live) > 0,
                    lambda a: _eval_bracket(a, bounds_0), lambda a: a, accs)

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

            if batch_brackets:
                g_br_sh = NamedSharding(mesh_xy, P(None, None, "x", None, "y", None))
                sigma_br_sh = NamedSharding(mesh_xy, P(None, None, "x", None, "y"))

                def _eval_batched(accs_in):
                    def _build_one_g(_carry, bounds_b):
                        lo_b, hi_b = bounds_b
                        g_b = build_G_parents(
                            rows, g_right if sum_layout == "face" else None,
                            phases=phases_all, layout=sum_layout, gemm=gemm,
                            k_unfold_plan=k_unfold_plan, real_weights=static_rw,
                            band_range=(lo_b, hi_b),
                            right=g_right if sum_layout == "axis" else None,
                            conj_right=use_conj_right, left_is_nmu=pass_left_nmu)
                        return None, g_b

                    _, g_stack = jax.lax.scan(
                        _build_one_g,
                        None,
                        jax.lax.optimization_barrier((live_lo, live_hi)),
                        unroll=1,
                    )
                    g_all = jax.lax.with_sharding_constraint(g_stack.G, g_br_sh)
                    gt_all = (
                        None if g_stack.transpose is None
                        else jax.lax.with_sharding_constraint(g_stack.transpose, g_br_sh)
                    )
                    sigma_all = _call_conv(
                        g_all, gt_all, W, Wt, w_prep, w_load, g_pass,
                        conj_partner=g_stack.conj_partner, live_in=None)

                    def _proj_step(j, accs_cur):
                        b_id, sigma_j = jax.lax.optimization_barrier((
                            jax.lax.dynamic_index_in_dim(live_idx, j, axis=0, keepdims=False),
                            jax.lax.with_sharding_constraint(
                                jax.lax.dynamic_index_in_dim(sigma_all, j, axis=0, keepdims=False),
                                sigma_br_sh),
                        ))
                        acc_b = jax.lax.with_sharding_constraint(
                            jax.lax.dynamic_slice_in_dim(accs_cur, b_id, 1, axis=0), partial_spec)
                        acc_b = project.accumulate(faces, sigma_j, acc=acc_b)
                        return jax.lax.with_sharding_constraint(
                            jax.lax.dynamic_update_slice_in_dim(accs_cur, acc_b, b_id, axis=0),
                            partial_spec)

                    return jax.lax.fori_loop(0, n_live, _proj_step, accs_in)

                return jax.lax.cond(
                    jax.lax.optimization_barrier(n_live) > 1,
                    _eval_batched,
                    lambda a: jax.lax.fori_loop(0, n_live, _bracket_step, a),
                    accs,
                )

            return jax.lax.fori_loop(0, n_live, _bracket_step, accs)

        def green_window(s=None):
            return _green_window(rows, rows_spec, left_face_is_nmu, s)

        if slab_windows is not None:
            n_live_w = jnp.sum(slab_windows[:, 3] > slab_windows[:, 2]).astype(jnp.int32)

            def _slab_step(state):
                w_idx, a = state
                row_spec = jax.lax.dynamic_index_in_dim(slab_windows, w_idx, axis=0, keepdims=False)
                s_full, s_rel, lo, hi = jax.lax.optimization_barrier(
                    (row_spec[0], row_spec[1], row_spec[2], row_spec[3]))
                Wp, Wtp = pass_w_fn(s_rel)
                psi_s = s_rel if subtile_psi else s_full
                if has_col_subtile:
                    cs, clo, chi = col_spec[0], col_spec[1], col_spec[2]
                    w_pass = window_load_2d(load, mesh_xy, s_full, lo, hi, R, cs, clo, chi, nu_eff, 1)
                    g_pass = window_load_2d(g_load, mesh_xy, s_full, lo, hi, R, cs, clo, chi, nu_eff, ns)
                else:
                    w_pass = window_load(load, mesh_xy, s_full, lo, hi, R)
                    g_pass = window_load(g_load, mesh_xy, s_full, lo, hi, R, ns)
                g_rows, g_nmu = green_window(psi_s)
                out_a = one_pass(
                    a, Wp, Wtp, g_rows,
                    jnp.conj(window_rows(left_all, mesh_xy, psi_s, R, axis=3, live=(lo, hi))),
                    w_pass,
                    g_pass,
                    jnp.stack([lo, hi]).astype(jnp.int32),
                    pass_left_nmu=g_nmu,
                )
                return w_idx + jnp.int32(1), out_a

            # Padded trailing rows have lo == hi == 0 (SubTile2DGrid); while_loop over the live
            # prefix avoids carrying accs through lax.cond, preserving GPU XLA buffer aliasing.
            _, accs = jax.lax.while_loop(
                lambda st: st[0] < n_live_w, _slab_step, (jnp.zeros((), jnp.int32), accs),
            )
        elif whole:
            Wp, Wtp = pass_w_fn(None)
            g_rows, g_nmu = green_window()
            accs = one_pass(accs, Wp, Wtp, g_rows, jnp.conj(left_all), load, g_load,
                            pass_left_nmu=g_nmu)
        else:
            def step(s, lo, hi, accs):
                # The pass's window: W's and the ψ rows, the projection rows
                # zeroed outside the live rows (conjugated per R-row slice so
                # XLA never materializes a second full left_all copy), and both
                # tables cut there.
                Wp, Wtp = pass_w_fn(s)
                g_rows, g_nmu = green_window(s)
                return one_pass(accs, Wp, Wtp, g_rows,
                                jnp.conj(window_rows(left_all, mesh_xy, s, R, axis=3, live=(lo, hi))),
                                window_load(load, mesh_xy, s, lo, hi, R),
                                window_load(g_load, mesh_xy, s, lo, hi, R, ns),
                                jnp.stack([lo, hi]).astype(jnp.int32),
                                pass_left_nmu=g_nmu)
            accs = scan_passes(windows if pass_windows is None else pass_windows, step, accs)
        all_static_empty = (
            brackets is not None
            and all(sel is not None and sel[1] is not None and sel[0] >= sel[1] for sel in selectors)
        )
        if all_static_empty:
            if defer_finish:
                return jax.lax.with_sharding_constraint(
                    accs, NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)))
            return jax.lax.with_sharding_constraint(
                jnp.zeros((n_br, n_parent, nb_sig, nb_sig), jnp.complex128),
                NamedSharding(mesh_xy, P(None, None, "x", "y")))
        if defer_finish:
            if brackets is None:
                return jax.lax.with_sharding_constraint(
                    accs[0], NamedSharding(mesh_xy, P(("x", "y"), None, None)))
            return jax.lax.with_sharding_constraint(
                accs, NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)))
        if brackets is None:
            return finish(accs)
        return _finish_brackets(finish, accs, n_live, live_idx, n_br, n_parent, nb_sig, mesh_xy)

    def _make_kernel_impl(left_face_is_nmu: bool):
        def _kernel_impl(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                         E_A, mask_A, E_min, E_max, E_ref_A, t_node, W_q, W_pt=None, load=None,
                         g_load=None, slab_windows=None, col_spec=None, pass_windows=None):
            def _pass_w(s):
                if s is None or (pole_slab_spec is not None and R == slab_S):
                    return W_q, W_pt
                return (
                    window_rows(W_q, mesh_xy, s, R, axis=1, spec=w_spec),
                    None if W_pt is None else window_rows(W_pt, mesh_xy, s, R, axis=1, spec=w_spec),
                )
            return _run_passes(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                               E_A, mask_A, E_min, E_max, E_ref_A, t_node, load, g_load, _pass_w,
                               slab_windows=slab_windows, col_spec=col_spec,
                               left_face_is_nmu=left_face_is_nmu, pass_windows=pass_windows)

        from distrib_la import cuda_lhs_jit
        _sig_jit = (partial(cuda_lhs_jit, mesh_xy) if sum_layout == "face" else jax.jit)
        if energy_windows:
            return partial(_sig_jit, donate_argnums=(10,))(_kernel_impl)
        _donate_w = () if static else (8,)

        @partial(_sig_jit, donate_argnums=_donate_w)
        def _k(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
               E_A, mask_A, E_ref_A, t_node, W_q, W_pt=None, load=None, g_load=None,
               slab_windows=None, col_spec=None, pass_windows=None):
            return _kernel_impl(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                                E_A, mask_A, None, None, E_ref_A, t_node, W_q, W_pt, load,
                                g_load, slab_windows=slab_windows, col_spec=col_spec,
                                pass_windows=pass_windows)
        return _k

    _k_mun = _make_kernel_impl(False)
    if sum_layout == "face":
        _k_nmu = _make_kernel_impl(True)

        def _pick_kernel_nmu(psi_coh_xn, psi_coh_yr=None):
            if is_psi_nmu_sharding(psi_coh_xn):
                return True
            return (
                getattr(psi_coh_xn, "sharding", None) is None
                and psi_coh_yr is not None
                and (
                    psi_coh_xn is psi_coh_yr
                    or (
                        tuple(int(v) for v in psi_coh_xn.shape) == tuple(int(v) for v in psi_coh_yr.shape)
                        and tuple(int(v) for v in psi_coh_xn.shape)
                        != (n_parent, ns, int(px * local_rows), int(psi_coh_yr.shape[1]))
                    )
                )
            )

        kernel = _FaceLeftDispatch(_k_mun, _k_nmu, _pick_kernel_nmu)
    else:
        kernel = _k_mun
    if not static and not energy_windows:
        w_partner_needed = bool(np.any(np.asarray(w_tables.trs)))
        w_out_sharding = NamedSharding(mesh_xy, w_spec)

        def _make_pole_tau_impl(left_face_is_nmu: bool):
            def _pole_tau_impl(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                               E_A, mask_A, B_poles, Omega_poles, pole_indices, bounds,
                               phase_real, E_ref_A, E_ref_B, load, g_load, t_node,
                               active_count=None, slab_windows=None, col_spec=None,
                               pass_windows=None):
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
                                   _pass_w, slab_windows=slab_windows, col_spec=col_spec,
                                   left_face_is_nmu=left_face_is_nmu,
                                   pass_windows=pass_windows)
            return _pole_tau_impl

        kernel._pole_tau_kernel = _make_pole_tau_impl(False)
        if sum_layout == "face":
            kernel._pole_tau_kernel_nmu = _make_pole_tau_impl(True)
        kernel._has_col_subtile = has_col_subtile
    elif static and pole_slab_spec is None:
        from .qsgw_utils import _extract_diag_sharded_kernel
        _diag_kernel = _extract_diag_sharded_kernel(mesh_xy)
        _reduced_sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))

        def _make_static_shared_g_impl(left_face_is_nmu: bool):
            def _static_shared_g_impl(
                psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                weights_m, w_tuple, load, g_load,
            ):
                """Evaluate upper-triangular ``(m, p >= m)`` real parent diagonals sharing ``G_m``."""
                if load is None or g_load is None:
                    raise ValueError(
                        "Sigma static: W on the q wedge and the Green kconv call need "
                        "their device load tables (load, g_load = sigma_kconv_tables)")
                rows_all, g_right, left_all, right_all, rows_spec = _constrain_operands(
                    psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn, left_face_is_nmu)
                n_m, n_w = int(weights_m.shape[0]), len(w_tuple)

                def _eval_m(carry, m_in):
                    carry, m_idx, w_m = jax.lax.optimization_barrier((carry, m_in[0], m_in[1]))
                    lo_b, hi_b = _support_band_interval(jnp.zeros(w_m.shape, jnp.float64), w_m)
                    phases_m = w_m.astype(jnp.complex128)
                    accs0 = jax.lax.with_sharding_constraint(
                        jnp.zeros((n_w, px * py * n_parent, nb_sig, nb_sig), jnp.complex128),
                        partial_spec,
                    )

                    def _one_pass(accs, s_win, left, w_pass, g_pass, rows_live, g_rows, g_nmu):
                        G = build_G_parents(
                            g_rows, g_right if sum_layout == "face" else None,
                            phases=phases_m, layout=sum_layout, gemm=gemm,
                            k_unfold_plan=k_unfold_plan, real_weights=True,
                            band_range=(lo_b, hi_b),
                            right=g_right if sum_layout == "axis" else None,
                            conj_right=use_conj_right, left_is_nmu=g_nmu,
                        )
                        faces = (left, right_all)

                        def _step_p(p_i, accs_cur):
                            w_p = jax.lax.switch(p_i, [lambda _w=w: _w for w in w_tuple])
                            if s_win is not None:
                                w_p = window_rows(w_p, mesh_xy, s_win, R, axis=1, spec=w_spec)
                            w_prep = None if use_fused_w else kconv9(w_p, None, w_pass, live=rows_live)
                            acc_p = jax.lax.with_sharding_constraint(
                                jax.lax.dynamic_slice_in_dim(accs_cur, p_i, 1, axis=0),
                                partial_spec,
                            )
                            acc_p = _convolve_project(
                                G, w_p, None, w_prep, w_pass, g_pass, faces, acc_p, rows_live,
                            )
                            return jax.lax.with_sharding_constraint(
                                jax.lax.dynamic_update_slice_in_dim(accs_cur, acc_p, p_i, axis=0),
                                partial_spec,
                            )

                        return jax.lax.fori_loop(m_idx, jnp.int32(n_w), _step_p, accs)

                    if whole:
                        g_rows, g_nmu = _green_window(rows_all, rows_spec, left_face_is_nmu)
                        accs = _one_pass(
                            accs0, None, jnp.conj(left_all), load, g_load, None, g_rows, g_nmu)
                    else:
                        def _win_step(s, lo, hi, accs_in):
                            g_rows, g_nmu = _green_window(rows_all, rows_spec, left_face_is_nmu, s)
                            return _one_pass(
                                accs_in, s,
                                jnp.conj(window_rows(left_all, mesh_xy, s, R, axis=3, live=(lo, hi))),
                                window_load(load, mesh_xy, s, lo, hi, R),
                                window_load(g_load, mesh_xy, s, lo, hi, R, ns),
                                jnp.stack([lo, hi]).astype(jnp.int32),
                                g_rows, g_nmu,
                            )
                        accs = scan_passes(windows, _win_step, accs0)

                    reduced = jax.lax.with_sharding_constraint(
                        finish(accs, stacked=True), _reduced_sh)
                    return carry + jnp.int32(1), _diag_kernel(reduced).real

                m_sched = jax.lax.optimization_barrier((
                    jnp.arange(n_m, dtype=jnp.int32), weights_m,
                ))
                _, diags_par = jax.lax.scan(_eval_m, jnp.int32(0), m_sched, unroll=1)
                return diags_par

            return _static_shared_g_impl

        kernel._static_shared_g_kernel = _make_static_shared_g_impl(False)
        if sum_layout == "face":
            kernel._static_shared_g_kernel_nmu = _make_static_shared_g_impl(True)
    kernel._pass_windows_host = (
        None if (whole or pole_slab_spec is not None)
        else np.asarray(windows, dtype=np.int32)
    )
    price["R"] = int(R)
    price["nu_eff"] = int(nu_eff)
    return kernel, price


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
    pole_slab_spec: tuple | None = None,
) -> Callable[..., jax.Array]:
    """Cache the bounded scalar spatial node with runtime Green/W load tables.

    ``q_wedge`` names the interaction's typed load, including the identity
    table for a full-zone source. The public scalar executor creates that
    identity metadata without changing the source's storage or read. W and
    its complex antiunitary partner remain runtime operands; every row's
    W preparation serves all band brackets.
    """
    if layout not in ("face", "axis") or face_shape is None or k_unfold_plan is None:
        raise ValueError("Sigma tau requires canonical face shapes and a typed parent unfold plan.")
    if q_wedge is None:
        raise ValueError("Scalar Sigma node requires typed q metadata; full-zone sources "
                         "use the identity table in the public Sigma executor.")
    from ffi import ffi_dial_key
    from ffi.fft import wait_prewarm_ready
    from common.fft_helpers import kconv_backend
    wait_prewarm_ready()
    defer_finish = bool(defer_finish) and not bool(static)
    if pole_slab_spec is None:
        slab_key = None
    elif len(pole_slab_spec) == 5:
        slab_key = (*tuple(int(v) for v in pole_slab_spec[:4]), bool(pole_slab_spec[4]))
    else:
        slab_key = tuple(int(v) for v in pole_slab_spec)
    key = (id(mesh_xy), tuple(map(int, kgrid)),
           ffi_dial_key(), kconv_backend(mesh_xy, kgrid), brackets, layout, face_shape,
           face_band_extent, bool(energy_windows),
           k_unfold_plan, q_wedge.wedge_key(), bool(static), sum_layout, defer_finish,
           slab_key)
    if key in _sigma_kij_kernel_cache:
        return _sigma_kij_kernel_cache[key]
    kernel, price = _sigma_subtile_kernel(
        mesh_xy=mesh_xy, kgrid=kgrid, brackets=brackets, face_shape=face_shape,
        face_band_extent=face_band_extent, energy_windows=energy_windows,
        k_unfold_plan=k_unfold_plan, q_wedge=q_wedge, static=static, sum_layout=sum_layout,
        defer_finish=defer_finish, pole_slab_spec=slab_key)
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


def _accum_w_term(carry, residue, selected, exp_fac, zero, *, with_partner: bool, conj_b: bool):
    if with_partner:
        W_t, W_pt = carry
        return (
            W_t + jnp.where(selected, residue * exp_fac, zero),
            W_pt + jnp.where(selected, jnp.conj(residue) * exp_fac, zero),
        )
    if conj_b:
        residue = jnp.conj(residue)
    return carry + jnp.where(selected, residue * exp_fac, zero)


def build_shared_w_tau(B_poles, Omega_poles, pole_indices, bounds,
                       phase_real, E_ref_B, t_node, active_count=None,
                       *, conj_b: bool = False, with_partner: bool = False,
                       row_window: tuple | None = None):
    """Build one W(tau) tile (or ``(W_t, W_pt)`` pair) from selected multipole fields."""
    def _synth_loop(b_arr, om_arr, p_idx, bnds, p_real, e_ref, t_n, n_a, z_tile, fetch_fn):
        is_c = jnp.iscomplexobj(om_arr)
        minus_it = jnp.asarray(-1j, dtype=jnp.complex128) * t_n
        zero = jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128)

        def _add(index, carry):
            pole, b, use_real = jax.lax.optimization_barrier(tuple(
                jax.lax.dynamic_index_in_dim(a, index, axis=0, keepdims=False)
                for a in (p_idx, bnds, p_real)))
            residue, omega = fetch_fn(b_arr, om_arr, pole)
            selected, exp_fac = _pole_exp_selected(omega, b, use_real, e_ref, minus_it, is_c)
            return _accum_w_term(carry, residue, selected, exp_fac, zero,
                                 with_partner=with_partner, conj_b=conj_b)

        return jax.lax.fori_loop(0, n_a, _add, (z_tile, z_tile) if with_partner else z_tile)

    if row_window is not None:
        s_row, R, mesh_xy = row_window
        R_int, n_q = int(R), int(B_poles.shape[1])
        slice_omega = Omega_poles.ndim == 4 and int(Omega_poles.shape[2]) == int(B_poles.shape[2])
        pole_spec = P(None, None, "x", "y")
        om_spec = pole_spec if slice_omega else P(*((None,) * Omega_poles.ndim))
        out_spec = (P(None, "x", "y"), P(None, "x", "y")) if with_partner else P(None, "x", "y")
        n_act = jnp.asarray(pole_indices.shape[0] if active_count is None else active_count, dtype=jnp.int32)

        def _local_w(b_loc, om_loc, p_idx, bnds, p_real, e_ref, t_n, n_a, s_in):
            from jax.experimental.layout import Layout, with_layout_constraint
            b_loc = with_layout_constraint(b_loc, Layout(major_to_minor=(0, 1, 2, 3)))
            if slice_omega:
                om_loc = with_layout_constraint(om_loc, Layout(major_to_minor=(0, 1, 2, 3)))
            nu_loc, s_i32, z0 = int(b_loc.shape[3]), s_in.astype(jnp.int32), jnp.int32(0)

            def _fetch(b_a, o_a, pole):
                p_i32 = pole.astype(jnp.int32)
                res = jax.lax.dynamic_slice(b_a, (p_i32, z0, s_i32, z0), (1, n_q, R_int, nu_loc))[0]
                om = (jax.lax.dynamic_slice(o_a, (p_i32, z0, s_i32, z0), (1, n_q, R_int, nu_loc))[0]
                      if slice_omega else jax.lax.dynamic_index_in_dim(o_a, p_i32, axis=0, keepdims=False))
                return res, om

            return _synth_loop(b_loc, om_loc, p_idx, bnds, p_real, e_ref, t_n, n_a,
                               jnp.zeros((n_q, R_int, nu_loc), dtype=jnp.complex128), _fetch)

        return jax.shard_map(
            _local_w, mesh=mesh_xy, in_specs=(pole_spec, om_spec, P(), P(), P(), P(), P(), P(), P()),
            out_specs=out_spec, check_vma=False,
        )(B_poles, Omega_poles, pole_indices, bounds, phase_real, E_ref_B, t_node, n_act, s_row)

    return _synth_loop(
        B_poles, Omega_poles, pole_indices, bounds, phase_real, E_ref_B, t_node,
        pole_indices.shape[0] if active_count is None else active_count,
        jnp.zeros_like(B_poles[0], dtype=jnp.complex128),
        lambda b_a, o_a, p: (jax.lax.dynamic_index_in_dim(b_a, p, axis=0, keepdims=False),
                             jax.lax.dynamic_index_in_dim(o_a, p, axis=0, keepdims=False)))


def get_shared_sigma_tau_kernel(
    *, mesh_xy: Mesh, kgrid: tuple[int, int, int],
    brackets: tuple[tuple[int, int], ...] | None = _NO_BRACKETS,
    layout: str = "face", face_shape=None, face_band_extent=None,
    k_unfold_plan=None, _sigma_kij=None,
    q_wedge=None,
    sum_layout: str = "axis",
    defer_finish: bool = False,
    pole_slab_spec: tuple | None = None,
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
    from ffi.fft import wait_prewarm_ready
    wait_prewarm_ready()
    sigma_kij = _sigma_kij if _sigma_kij is not None else _get_sigma_kij_kernel(
        mesh_xy=mesh_xy, kgrid=kgrid,
        brackets=brackets, layout=layout, face_shape=face_shape,
        face_band_extent=face_band_extent,
        k_unfold_plan=k_unfold_plan, q_wedge=q_wedge, sum_layout=sum_layout,
        defer_finish=defer_finish, pole_slab_spec=pole_slab_spec)
    if _sigma_kij is None and sigma_kij in _sigma_shared_tau_kernel_cache:
        return _sigma_shared_tau_kernel_cache[sigma_kij]
    stream_tau = getattr(sigma_kij, "_pole_tau_kernel", None)
    stream_tau_nmu = getattr(sigma_kij, "_pole_tau_kernel_nmu", None)
    has_col_subtile = bool(getattr(sigma_kij, "_has_col_subtile", False))
    if stream_tau is not None:
        n_extra = (2 if has_col_subtile else 1) if pole_slab_spec is not None else 0

        def _build_stream_tau(st_fn):
            @jax.jit
            def _t(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                   E_A, mask_A, B_poles, Omega_poles, pole_indices, bounds,
                   phase_real, E_ref_A, E_ref_B, g_load, *tail, active_count=None):
                extra = tail[:n_extra]
                t_node = tail[n_extra]
                act = tail[n_extra + 1] if len(tail) > n_extra + 1 else active_count
                B_vals, load = _wedge_residues(B_poles)
                return st_fn(
                    psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                    E_A, mask_A, B_vals, Omega_poles, pole_indices, bounds,
                    phase_real, E_ref_A, E_ref_B, load, g_load, t_node, act, *extra)
            return _t

        _tau_mun = _build_stream_tau(stream_tau)
        if stream_tau_nmu is not None:
            from .subtile_stream import is_psi_nmu_sharding
            _tau_nmu = _build_stream_tau(stream_tau_nmu)
            _fs_nmu = (int(face_shape[1]), int(face_shape[3]), int(face_shape[2])) if face_shape is not None else None
            _fs_mun = (int(face_shape[3]), int(face_shape[2]), int(face_shape[1])) if face_shape is not None else None

            def _pick_tau_nmu(psi_coh_xn, psi_coh_yr=None):
                if is_psi_nmu_sharding(psi_coh_xn):
                    return True
                return psi_coh_yr is not None and (
                    psi_coh_xn is psi_coh_yr
                    or (
                        _fs_nmu is not None
                        and tuple(int(v) for v in psi_coh_xn.shape[1:]) == _fs_nmu
                        and tuple(int(v) for v in psi_coh_xn.shape[1:]) != _fs_mun
                    )
                )

            _tau = _FaceLeftDispatch(_tau_mun, _tau_nmu, _pick_tau_nmu)
        else:
            _tau = _tau_mun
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
    _tau._has_col_subtile = has_col_subtile
    # The resolved spatial program owns all geometry/provider identity.
    # Never publish a kernel built around a caller's spatial kernel.
    if _sigma_kij is None:
        _sigma_shared_tau_kernel_cache[sigma_kij] = _tau
    return _tau
