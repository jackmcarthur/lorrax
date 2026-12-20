"""Fused tangential W(tau) + Sigma(tau) window kernels, selectors, and bracket reducers (L1)."""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import timing
from common.collectives import device_put_process_local, device_put_process_local_cached
from common.log import get_logger
from gw.ppm_sigma import sigma_band_axis
from gw.ppm_tau_kernel import _get_sigma_kij_kernel
from gw.wavefunction_bundle import parent_sigma_operands, sigma_face_kernel_kwargs
from runtime.padding import pad_to_axis

from .sigma_tangential import (
    _admit,
    _tangential_subtile_realizer,
    synthesize_tangential_slab,
)

log = get_logger("gw")


def _batch_rows(row, batch):
    """Relocalize one window's pole ranges into a fixed batch-width carrier.

    The tau kernel's executable signature must not depend on how many poles a
    particular pane/product window selects.  Inactive rows therefore occupy
    the remaining batch slots with an impossible ``a`` interval.  All windows
    over a resident batch then call the same jitted callable with identical
    shapes, dtypes, and shardings; only the selector values change. The
    returned int32 count bounds the occupied prefix so empty slots do not
    execute the pole-field arithmetic.
    """
    batch = tuple(int(p) for p in batch)
    local = {int(p): i for i, p in enumerate(batch)}
    keep = [i for i, p in enumerate(row.pole_indices) if int(p) in local]
    if not keep:
        return None
    capacity = len(batch)
    if len(keep) > capacity:
        raise ValueError(
            "one MPA window selects a resident pole more than once; "
            f"{len(keep)} selector rows exceed batch width {capacity}")
    count = len(keep)
    pole_indices = np.zeros(capacity, dtype=np.int32)
    pole_indices[:count] = [local[int(row.pole_indices[i])] for i in keep]
    # ``a > +inf`` is false for every finite pole.  Keeping all six values
    # finite-or-infinite (never NaN) also makes the inactive path harmless
    # under XLA predicate motion.
    bounds = np.broadcast_to(
        np.asarray((np.inf, -np.inf, np.inf, np.inf, -np.inf, -np.inf),
                   np.float64),
        (capacity, 6),
    ).copy()
    bounds[:count] = np.asarray(row.bounds[keep], np.float64)
    phase_real = np.zeros(capacity, dtype=bool)
    phase_real[:count] = np.asarray(row.phase_real[keep], bool)
    return (
        pole_indices,
        bounds,
        phase_real,
        np.int32(count),
    )


_SYNTHESIS_TAU = {}


class _SpatialPriceCarrier:
    """Lightweight price carrier when ``SynthesisTau`` dispatches via ``row_spatial_for``."""

    __slots__ = ("price",)

    def __init__(self, price):
        self.price = price


def _cached_windowed_reuse(spatial_key, synthesis_key):
    """Return cached ``(price, lg_host_specs, row_spatial_for)`` from ``_SYNTHESIS_TAU``, else ``None``."""
    for orient in ("pair", "plus", "transpose"):
        key = (spatial_key, synthesis_key) + (() if orient == "pair" else (orient,))
        entry = _SYNTHESIS_TAU.get(key)
        if entry is not None:
            reuse = getattr(entry[1], "_windowed_reuse", None)
            if reuse is not None:
                return reuse
    return None


class SynthesisTau:
    """One τ body for the window executable: W(τ) synthesis and Σ(τ) in one program.

    Serves the scalar tangential route and every photon sector.
    ``window_kernel(space)`` is the traceable ``fn(*arguments, t, active_count)``
    of :meth:`DeviceOmegaAccumulator.integrate_window`: one for both W branches,
    unless the synthesis reads one W orientation per branch
    (``WSynthesis.branch_orientation``), then one per orientation; ``window_arguments`` swaps in the right endpoint's operands and
    the synthesis's per-window operands.  Neither closes over a device
    buffer, so the accumulator's runner cache retains no factors.
    ``kconv_tables`` (the Σ kconv call's placed load tables, ``ppm_tau_kernel.sigma_kconv_tables``,
    or a function of the window's ``space`` returning its branch's tables)
    rides the window arguments too and reaches ``spatial`` as its last
    argument, so no window program holds table constants.  ``overlap``: the
    window runs two nodes per loop trip (``gw.ppm_accumulators.WINDOW_OVERLAP``).
    """

    def __init__(self, spatial, synthesis, right_yr, right_proj, native, stage, meta, key, plans,
                 kconv_tables=None, overlap=False, row_spatial_for=None, uses_face_summa=False,
                 has_slab_args=False, _windowed_reuse=None):
        self._spatial, self._synthesis = spatial, synthesis
        self._row_spatial_for = row_spatial_for
        self._has_slab_args = bool(has_slab_args)
        self._windowed_reuse = _windowed_reuse
        self.overlap = bool(overlap)
        self._uses_face_summa = bool(uses_face_summa)
        self._right = (right_yr, right_proj)
        # Mode 7's run-time split-arm scratch (the pass plan's ``scratch``) is outside the
        # compiled figure, so it joins the native workspace of every check.
        from gw.ppm_tau_kernel import sigma_pass_price
        _sp_price = sigma_pass_price(spatial)
        self.price = _sp_price
        native += int((_sp_price or {}).get("scratch", 0))
        self._native, self._stage, self._meta = native, stage, meta
        self._key, self._plans = key, plans
        self._kconv_tables = kconv_tables
        self._admitted = False

    def window_kernel(self, space=None):
        """The τ body, one function object per static configuration.

        The window runner is cached on this object, so returning the first
        map's body for an equal configuration (same shapes, mesh, layout,
        parent plans and W synthesis) lets every later SC map dispatch the
        compiled window executable instead of recompiling it.
        """
        pick = getattr(self._synthesis, "branch_orientation", None)
        orientation = "pair" if space is None or pick is None else pick(space)
        key = (self._key, self._synthesis.key) + (() if orientation == "pair" else (orientation,))
        if key not in _SYNTHESIS_TAU:
            if self._row_spatial_for is not None and self._has_slab_args:
                subtile_spatial = self._row_spatial_for(orientation)

                def tau(xn, yr, xr, yn, energies, weight, w_operands, e_ref_a, e_ref_b, kconv_tables,
                        slab_windows, col_spec, t, _active):
                    return subtile_spatial(
                        xn, yr, xr, yn, energies, weight, e_ref_a, e_ref_b, t,
                        w_operands, kconv_tables, slab_windows, col_spec)
            elif self._row_spatial_for is not None:
                row_spatial = self._row_spatial_for(orientation)

                def tau(xn, yr, xr, yn, energies, weight, w_operands, e_ref_a, e_ref_b, kconv_tables, t,
                        _active):
                    return row_spatial(xn, yr, xr, yn, energies, weight, e_ref_a, e_ref_b, t,
                                       w_operands, kconv_tables)
            else:
                spatial = self._spatial
                w_kernel = (self._synthesis.w_kernel if orientation == "pair"
                            else self._synthesis.w_kernel_for(space))

                def tau(xn, yr, xr, yn, energies, weight, w_operands, e_ref_a, e_ref_b, kconv_tables, t,
                        _active):
                    interactions = w_kernel(*w_operands, e_ref_b, t)
                    if kconv_tables is None:
                        return spatial(xn, yr, xr, yn, energies, weight, e_ref_a, t, interactions)
                    return spatial(xn, yr, xr, yn, energies, weight, e_ref_a, t, interactions, kconv_tables)
            tau._uses_face_summa = self._uses_face_summa
            if self._windowed_reuse is not None:
                tau._windowed_reuse = self._windowed_reuse
            # The plans ride along so the ids in the key cannot be reused.
            _SYNTHESIS_TAU[key] = (self._plans, tau)
        return _SYNTHESIS_TAU[key][1]

    def window_arguments(self, xn, xr, energies, weight, e_ref_a, e_ref_b, space, intervals,
                         *, right=None, factors_override=None, slab_windows=None, col_spec=None):
        w_operands = self._synthesis.window_operands(space, intervals)
        if factors_override is not None:
            w_operands = (factors_override, *w_operands[1:])
        tables = self._kconv_tables
        r_yr, r_yn = self._right if right is None else right
        base = (xn, r_yr, xr, r_yn, energies, weight, w_operands,
                e_ref_a, e_ref_b, tables(space) if callable(tables) else tables)
        if self._has_slab_args:
            return (*base, slab_windows, col_spec)
        return base

    def fits(self, compiled):
        """Whether ``compiled`` fits the budget beside the live stages.

        :meth:`admit`'s ledger row, priced by ``CapacityLedger.preview`` and
        not recorded, on the largest compiled figure any rank read
        (``runtime.aot_memory.agreed_chunk``), so every rank decides alike.
        """
        from runtime.aot_memory import aot_kernel_peak_bytes, agreed_chunk
        peak = aot_kernel_peak_bytes(compiled)
        workspace = -agreed_chunk(-(int(peak.resident_increment) + int(self._native)))
        ledger = self._meta.tangential_capacity
        row = ledger.preview(resident_bytes_per_rank=0, workspace_bytes_per_rank=workspace,
                             concurrent_with=ledger.live_stages)
        return row["device_budget_status"] == "PASS"

    def admit(self, compiled, arguments):
        """Reserve the first window executable; the resident factors are the synthesis's stage."""
        if self._admitted:
            return
        counted = sum(int(x.addressable_shards[0].data.nbytes)
                      for x in jax.tree.leaves(self._synthesis.resident_operands()))
        from runtime.aot_memory import aot_kernel_peak_bytes
        with timing.section('tau.memcheck'):
            peak = aot_kernel_peak_bytes(compiled)
        if getattr(self._meta, "tangential_capacity", None) is not None:
            _admit(compiled, self._meta, self._stage, native=self._native, counted=counted,
                   peak=peak)
        self._admitted = True
        from gw.ppm_tau_kernel import sigma_pass_price
        plan = sigma_pass_price(self._spatial)
        if plan is not None:
            # The priced row passes, from the window executable
            # (runtime.aot_memory): its new bytes beside the synthesis's resident
            # operands plus the synthesis GEMM's native workspace.
            from lxkit import memory
            got = int(peak.resident_increment) + int(self._native)
            shape = (f"{plan['passes']} row pass(es)" if "passes" in plan
                     else f"d={plan['d']}/{plan['ns']}")
            # Overlapped: the second node's W pair and its synthesis output
            # are live beside the first node's passes.
            second = 3 * self._synthesis.tile_bytes if self.overlap else 0
            if second:
                shape += ", two nodes per trip"
            memory.book(memory.Price(
                operands=memory.Term(float(counted), source="synthesis resident operands "
                                     "(shard bytes)"),
                xla=memory.Term(float(max(plan["new"] + second, got)),
                                source=f"Sigma tau, compiled window {shape}"),
                label="Sigma tau sweep"), stage="sigma.tau_sweep")


def _sigma_window_table(accumulator, synthesis, plan, capacity):
    """The Σ window table of a tangential sweep: every planned window's operands, placed once.

    Rows follow the plan (the sweep's one pass).  Fields: the coefficient
    inputs of :meth:`DeviceOmegaAccumulator.window_table` (nodes padded to
    ``capacity``, the states the window's frequencies own (on the grid, its
    frequencies on the full axis), sign, prefactor, reference sum) and the
    window operands -- the active pole count, the exact state interval,
    the two reference energies and
    the synthesis's pole intervals (``WSynthesis.window_intervals``).
    """
    extras = dict(
        active=[np.int32(len(row.pole_indices)) for row in plan],
        state_bounds=[np.asarray((row.window.E_min if row.window.E_min is not None else -np.inf,
                                  row.window.E_max if row.window.E_max is not None else np.inf))
                      for row in plan],
        e_ref_a=[np.float64(row.window.E_ref_A) for row in plan],
        e_ref_b=[np.float64(row.window.E_ref_B) for row in plan])
    if synthesis.window_intervals is not None:
        extras["intervals"] = [np.ascontiguousarray(synthesis.window_intervals(
            row.pole_indices, row.bounds)) for row in plan]
    windows = [dict(t=row.window.nodes.t, alpha=row.window.nodes.alpha,
                    omega_indices=row.omega_idx, omega_values=row.omega_abs,
                    omega_sign=row.window.omega_sign, prefactor=row.window.prefactor,
                    e_ref_sum=row.window.E_ref_A + row.window.E_ref_B) for row in plan]
    return accumulator.window_table(windows, capacity=capacity, extras=extras)


def _window_parent_inputs(row, plan, sharding):
    """One branch's parent energies, support and signed occupation weight.

    Host support is selected by the typed parent map before its device
    placement; no full-k mask is uploaded just to discard the child rows.
    """
    def place(value):
        value = plan.parent_rows(value)
        return value if isinstance(value, jax.Array) else device_put_process_local(value, sharding)
    return (place(row.E_A), place(row.window.mask_A),
            None if row.band_weight is None else place(row.band_weight))


@lru_cache(maxsize=None)
def _window_selector_cached(weighted: bool):
    """Unified parent-state selector sharing one executable across bounded and ``(-inf, +inf)`` windows."""
    def select(mask, energy, weight, bounds):
        unbounded = jnp.isneginf(bounds[0]) & jnp.isposinf(bounds[1])
        selector = mask & (unbounded | ((energy > bounds[0]) & (energy <= bounds[1])))
        if not weighted:
            return selector
        return selector.astype(jnp.float64) * jnp.reshape(weight, selector.shape)
    return jax.jit(select)


def _window_selector(weighted, interval=True):
    """Current parent-state selector: exact branch support and ``(lo, hi]``.

    Explicit one-window masks pass ``(-inf, +inf)`` bounds so both bounded and
    unbounded windows share one compiled executable while keeping original
    nonfinite-sentinel semantics. A fractional or signed MP weight is
    multiplied only after the same support/interval selection as the box planner.
    """
    del interval
    return _window_selector_cached(bool(weighted))


def _pack_pole_fields(basis, Omega, B, B_odd, *, consume=False):
    """Canonical pole fields to this run's packed centroid face.

    ``consume`` is a final-read handoff after the source census; store and
    borrowed/multi-read inputs keep their buffers. Scalar MPA poles stay
    scalar, while elementwise GN poles follow the residue permutation.
    """
    mu = int(basis.n_canonical)
    B = basis.pack_operator(B, consume=consume)
    if B_odd is not None:
        B_odd = basis.pack_operator(B_odd, consume=consume)
    if Omega.ndim >= 2 and tuple(Omega.shape[-2:]) == (mu, mu):
        Omega = basis.pack_operator(Omega, consume=consume)
    return Omega, B, B_odd


def _padded_sigma_faces(wfns, sigma_axis):
    """Return ``(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)`` padded to ``sigma_axis``."""
    psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn, _, _ = parent_sigma_operands(wfns)
    return (psi_coh_xn, psi_coh_yr,
            pad_to_axis(psi_proj_xr, sigma_axis, axis=1),
            pad_to_axis(psi_proj_yn, sigma_axis, axis=3))


@dataclasses.dataclass(frozen=True)
class _SigmaWindowSpec:
    """Shared window geometry, accumulator spec, and defer-finish policy for Sigma sweeps."""
    sigma_axis: object
    brackets: tuple | None
    bracketed: bool
    face_kwargs: dict
    k_unfold_plan: object
    spatial_shape: tuple
    output_sharding: NamedSharding
    rep_sharding: NamedSharding
    defer_finish: bool
    reduce_fn: object
    deferred_reduce: object
    omega_axis: int | None
    omega: np.ndarray | None
    keep: tuple | None
    n_counts: int
    n_matrix: int
    acc_shape: tuple
    tau_capacity: int


def _sigma_window_spec(
    wfns, plan, request, omega_grid_ry, mesh_xy, *,
    brackets=None, matrix_counts=None, scalar_subtile: bool = True, tau_capacity=None,
    defer_ok: bool | None = None,
) -> _SigmaWindowSpec:
    """Single source of truth for Sigma window setup (shared by compile-ahead and sweep)."""
    sigma_axis = sigma_band_axis(int(wfns.slices.nb_sigma), mesh_xy, ansatz="dynamic")
    bracketed = brackets is not None
    if bracketed:
        brackets = tuple((int(lo), None if hi is None else int(hi)) for lo, hi in brackets)
        if not brackets:
            raise ValueError("MPA Sigma band-bracket plan must be nonempty")
    face_kwargs = sigma_face_kernel_kwargs(wfns)
    face_kwargs["face_band_extent"] = sigma_axis.carrier
    k_unfold_plan = wfns.green_parent.plan
    n_parent = int(k_unfold_plan.n_parent)
    spatial_shape = (n_parent, sigma_axis.carrier, sigma_axis.carrier)
    output_sharding = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    rep_sharding = NamedSharding(mesh_xy, P())
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tau_cap = max(max((len(row.window.nodes.t) for row in plan), default=0), int(tau_capacity or 0))
    if matrix_counts is not None and request is None:
        raise ValueError("MPA Sigma matrix_counts (band_extrapolation_checkpoints) "
                         "needs the on-shell sweep")
    if request is None:
        omega = np.asarray(omega_grid_ry, np.float64)
        if omega.ndim != 1 or not omega.size:
            raise ValueError("omega_grid_ry must be a nonempty vector")
        defer_finish = False
        omega_axis = 0
        keep = None
        n_counts = n_matrix = 0
        if bracketed:
            reduce_fn = _band_count_reduce(mesh_xy, len(brackets))
            n_between = max(len(brackets) - 2, 0)
            acc_shape = (
                ((omega.size, *spatial_shape),) * (len(brackets) - n_between),
                ((omega.size, n_parent, sigma_axis.carrier, py),) * n_between,
            )
        else:
            reduce_fn = None
            acc_shape = (omega.size, *spatial_shape)
        deferred_reduce = None
    else:
        if request.parent_ry.shape[1] != n_parent:
            raise ValueError(f"on-shell Sigma: the request holds {request.parent_ry.shape[1]} "
                             f"parent k rows, the k plan {n_parent}")
        omega = None
        omega_axis = None
        n_counts = len(brackets) if bracketed else 1
        keep = None
        if matrix_counts is not None:
            keep = tuple(sorted({int(i) for i in matrix_counts}))
            if not bracketed or not keep or keep[0] < 0 or keep[-1] >= n_counts:
                raise ValueError(
                    f"MPA Sigma matrix_counts {matrix_counts} must index the "
                    f"{n_counts} band counts of a bracketed on-shell sweep")
        n_matrix = len(keep) if keep is not None else (2 if n_counts > 1 else 1)
        from runtime.tiles import TILE_BYTES
        local_win_bytes = 16 * n_parent * (
            2 * n_matrix * sigma_axis.carrier * sigma_axis.carrier
            + n_counts * int(request.n_slot) * sigma_axis.carrier)
        can_defer = scalar_subtile if defer_ok is None else bool(defer_ok)
        defer_finish = (can_defer and px == py and px * py > 1
                        and local_win_bytes <= TILE_BYTES)
        n_br_key = len(brackets) if bracketed else None
        reduce_fn = _on_shell_reduce(mesh_xy, n_br_key, keep)
        deferred_reduce = (_on_shell_local_reduce(n_br_key, keep) if defer_finish else None)
        acc_shape = (
            ((2, *spatial_shape),) * n_matrix,
            ((int(request.n_slot), n_parent, sigma_axis.carrier, py),) * n_counts,
        )
    return _SigmaWindowSpec(
        sigma_axis=sigma_axis, brackets=brackets, bracketed=bracketed,
        face_kwargs=face_kwargs, k_unfold_plan=k_unfold_plan,
        spatial_shape=spatial_shape, output_sharding=output_sharding,
        rep_sharding=rep_sharding, defer_finish=defer_finish,
        reduce_fn=reduce_fn, deferred_reduce=deferred_reduce,
        omega_axis=omega_axis, omega=omega, keep=keep,
        n_counts=n_counts, n_matrix=n_matrix, acc_shape=acc_shape,
        tau_capacity=tau_cap,
    )


def _build_scalar_synthesis_tau(spec: _SigmaWindowSpec, w_synthesis, prepared, sum_layout,
                                meta, mesh_xy, *, slab_plan=None):
    """Unified slab-aware tangential W(τ) + Σ(τ) builder (``1×1`` and ``N_r×N_c`` slabs).

    Decouples W-synthesis + native ``lorrax_lg_project`` FFI OUT of the inner
    ``R``-window loop:
      - ``slab_plan is None`` (full ``1×1`` panel): synthesizes ``(W, Wt)`` ONCE
        per τ-node via ``w_synthesis.w_kernel`` and delegates the inner ``R``-window
        scan (with traced device ``pass_windows``) to ``_get_sigma_kij_kernel``.
      - ``slab_plan is not None`` (outer ``(S_rows, S_cols)`` slab): synthesizes
        and native-FFI projects ``(W_slab, Wt_slab)`` ONCE per outer slab and τ-node
        (supporting ``"local"``, ``"axis"``, and ``"face"`` layouts), then hands
        ``(W_slab, Wt_slab)`` to ``_get_sigma_kij_kernel(..., pole_slab_spec=slab_plan.spec)``
        so the inner ``R``-window scan ONLY slices ``(W_slab, Wt_slab)`` and runs
        ``build_G -> kconv -> Sigma_c`` (with P3 shared ``kconv9`` across brackets).
    """
    from distrib_la import gemm_plan
    from gw.ppm_accumulators import window_pairing
    from gw.ppm_tau_kernel import sigma_kconv_tables, sigma_pass_price
    from gw.subtile_stream import is_psi_nmu_sharding
    from .sector_sigma import _zeros

    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    is_slab = slab_plan is not None
    eff_sum_layout = "axis" if is_slab else sum_layout
    g_load = sigma_kconv_tables(mesh_xy, spec.k_unfold_plan)
    w_layout_attr = getattr(w_synthesis, "layout", None)

    face_kw = dict(spec.face_kwargs)
    face_kw.setdefault("k_unfold_plan", spec.k_unfold_plan)
    sigma_kij = _get_sigma_kij_kernel(
        mesh_xy=mesh_xy, kgrid=kgrid, brackets=spec.brackets,
        q_wedge=w_synthesis.q_wedge, sum_layout=eff_sum_layout,
        defer_finish=spec.defer_finish,
        pole_slab_spec=(slab_plan.spec if is_slab else None),
        **face_kw)
    left_face_is_nmu = bool((not is_slab) and eff_sum_layout == "face" and is_psi_nmu_sharding(prepared[0]))
    sigma_kij_fn = (
        sigma_kij.for_left_nmu(left_face_is_nmu)
        if (eff_sum_layout == "face" and hasattr(sigma_kij, "for_left_nmu"))
        else sigma_kij
    )

    if not is_slab:
        pass_windows_host = getattr(sigma_kij, "_pass_windows_host", None)
        pass_windows_dev = (
            None if pass_windows_host is None
            else device_put_process_local_cached(pass_windows_host, NamedSharding(mesh_xy, P()))
        )
        if pass_windows_dev is None:
            def scalar_spatial(xn, yr, xr, yn, energies, weight, e_ref, t, interactions,
                               kconv_t, sigma_kij=sigma_kij_fn):
                return sigma_kij(xn, yr, xr, yn, energies, weight, e_ref, t, *interactions, kconv_t)
            kc_tables = g_load
        else:
            def scalar_spatial(xn, yr, xr, yn, energies, weight, e_ref, t, interactions,
                               kconv_t, sigma_kij=sigma_kij_fn):
                g_l, pw_dev = kconv_t
                return sigma_kij(xn, yr, xr, yn, energies, weight, e_ref, t, *interactions,
                                 g_l, pass_windows=pw_dev)
            kc_tables = (g_load, pass_windows_dev)
        scalar_spatial.price = sigma_pass_price(sigma_kij)
        spatial_key = (
            "scalar-parent", mesh_xy, kgrid, spec.brackets, eff_sum_layout,
            bool(left_face_is_nmu), bool(spec.defer_finish), w_synthesis.q_wedge.wedge_key(),
            pass_windows_dev is not None,
            tuple(sorted(spec.face_kwargs.items(), key=lambda kv: kv[0])))
        return SynthesisTau(
            scalar_spatial, w_synthesis, prepared[1], prepared[3], w_synthesis.native,
            "sigma.synthesis.window", meta, spatial_key, (spec.k_unfold_plan,),
            kconv_tables=kc_tables,
            overlap=window_pairing(mesh_xy),
            uses_face_summa=(eff_sum_layout == "face" or w_layout_attr == "face"))

    # Decoupled outer slab (S_rows, S_cols) + inner R-slice.
    rs = getattr(w_synthesis, "_subtile_synth", None)
    if rs is None:
        return None
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    m = int(rs["m"])
    local_rows, nu = m // px, m // py
    n_w = int(rs["nq"])
    S_rows, S_cols, R = int(slab_plan.S_rows), int(slab_plan.S_cols), int(slab_plan.R)
    has_col_subtile = bool(S_cols < nu)
    is_full_1x1 = (S_rows == local_rows and S_cols == nu)
    w_layout = str(rs["layout"])
    is_local_w = (w_layout == "local")
    n_right_global = py * S_cols
    w_synthesis.tile_bytes = 16 * n_w * S_rows * S_cols

    spatial_key = (
        "scalar-parent-slab-synth", mesh_xy, kgrid, spec.brackets, "axis",
        bool(spec.defer_finish), w_synthesis.q_wedge.wedge_key(), slab_plan.spec, w_layout,
        tuple(sorted(spec.face_kwargs.items(), key=lambda kv: kv[0])))
    reuse = _cached_windowed_reuse(spatial_key, w_synthesis.key)
    if reuse is not None:
        price, lg_host_specs, cached_spatial_for = reuse
        placed_lg_tables = tuple(
            tuple(device_put_process_local_cached(a, NamedSharding(mesh_xy, sp))
                  for a, sp in zip(host_t, spec_t))
            for host_t, spec_t in lg_host_specs
        )
        return SynthesisTau(
            _SpatialPriceCarrier(price), w_synthesis, prepared[1], prepared[3], w_synthesis.native,
            "sigma.synthesis.window", meta, spatial_key, (spec.k_unfold_plan,),
            kconv_tables=(g_load, placed_lg_tables),
            overlap=False,
            row_spatial_for=cached_spatial_for,
            uses_face_summa=(w_layout == "face"),
            has_slab_args=True,
            _windowed_reuse=reuse)

    price = dict(sigma_pass_price(sigma_kij) or {})
    price["new"] = float(price.get("new", 0.0)) + 2.0 * 16.0 * float(n_w) * float(S_rows) * float(S_cols)
    price["R"] = int(R)
    price["nu_eff"] = int(S_cols)

    panel_plans = []
    if not is_full_1x1:
        for p in rs["panels"]:
            lo_q, hi_q = p["span"]
            count = int(p["count"])
            pad_count = int(p.get("pad_count", count))
            w_gemm = None if is_local_w else gemm_plan(
                mesh_xy, m=px * S_rows, k=rs["width"], n=n_right_global, nq=pad_count,
                dtype=np.complex128, layout=w_layout, enable_active_range=True, warmup=False)
            slab_realize = _tangential_subtile_realizer(
                meta, rs["header"], (lo_q, hi_q), mesh_xy=mesh_xy, R=S_rows, S_nu=S_cols,
                tables=p["tables"], traced_tables=True,
                pad_to=(pad_count if pad_count > count else None),
                used_ops_override=p.get("used_ops_override"),
                pad_op_entries=p.get("pad_op_entries"),
                force_csr=bool(p.get("force_csr", False)))
            panel_plans.append((lo_q, hi_q, count, pad_count, w_gemm, slab_realize))

    width_k, n_chunks_k, chunked_k = int(rs["width"]), int(rs["n_chunks"]), bool(rs["chunked"])
    weights_fn = rs["weights_fn"]

    def _w_kernel_for_orient(orientation):
        if orientation == "pair":
            return w_synthesis.w_kernel
        pick = getattr(w_synthesis, "branch_orientation", None)
        wk_for = getattr(w_synthesis, "w_kernel_for", None)
        if pick is not None and wk_for is not None:
            for sp in ("cond", "val"):
                if pick(sp) == orientation:
                    return wk_for(sp)
        return w_synthesis.w_kernel

    def _make_slab_spatial(orientation):
        full_w_kernel = _w_kernel_for_orient(orientation) if is_full_1x1 else None

        def _synth_slab(factors_by_panel, poles_by_panel, intervals, lg_tables_list,
                        e_ref_b, t_node, rs_s, rlo_s, rhi_s, cs_s, clo_s, chi_s):
            pair_w = None
            for (lo_q, hi_q, count, pad_count, w_gemm, slab_realize), factors, poles2, rr_lg in zip(
                    panel_plans, factors_by_panel, poles_by_panel, lg_tables_list):
                ranges = intervals[lo_q:hi_q]
                if pad_count > count:
                    ranges = jnp.pad(ranges, ((0, pad_count - count), (0, 0)))
                if pair_w is not None:
                    pair_w, factors, poles2 = jax.lax.optimization_barrier((pair_w, factors, poles2))
                cs_arg = cs_s if is_local_w else None
                snu_arg = S_cols if is_local_w else None
                if not chunked_k:
                    raw_plus, raw_part = synthesize_tangential_slab(
                        *factors, poles2, jnp.clip(ranges, 0, width_k), e_ref_b, t_node,
                        mesh_xy=mesh_xy, gemm=w_gemm, rs=rs_s, S_mu=S_rows,
                        cs=cs_arg, S_nu=snu_arg, layout=w_layout,
                        weights_fn=weights_fn, active_range=True, orientation=orientation)
                else:
                    # Compact active chunk indices and iterate with dynamic-bound fori_loop(0, n_active)
                    # (lowers directly to XLA while_loop with zero lax.cond carrying acc -> 100% aliasing).
                    chunk_ids = jnp.arange(n_chunks_k, dtype=jnp.int32)
                    sel_all = jnp.clip(
                        ranges[None, :, :] - chunk_ids[:, None, None] * jnp.int32(width_k),
                        0, width_k,
                    )
                    chunk_active = jnp.any(sel_all[:, :, 1] > sel_all[:, :, 0], axis=1)
                    n_active = jnp.sum(chunk_active).astype(jnp.int32)
                    active_order = jnp.nonzero(
                        chunk_active, size=n_chunks_k, fill_value=0,
                    )[0].astype(jnp.int32)

                    def _chunk_step(idx, acc, factors=factors, poles2=poles2, sel_all=sel_all,
                                    active_order=active_order, w_gemm=w_gemm,
                                    cs_arg=cs_arg, snu_arg=snu_arg):
                        j = jax.lax.dynamic_index_in_dim(active_order, idx, 0, keepdims=False)
                        selected = jax.lax.dynamic_index_in_dim(sel_all, j, 0, keepdims=False)
                        faces, poles_j, sel_j = jax.lax.optimization_barrier((
                            tuple(jax.lax.dynamic_index_in_dim(f, j, 0, keepdims=False)
                                  for f in factors),
                            jax.lax.dynamic_index_in_dim(poles2, j, 0, keepdims=False),
                            selected))
                        p_plus, p_part = synthesize_tangential_slab(
                            *faces, poles_j, sel_j, e_ref_b, t_node,
                            mesh_xy=mesh_xy, gemm=w_gemm, rs=rs_s, S_mu=S_rows,
                            cs=cs_arg, S_nu=snu_arg, layout=w_layout,
                            weights_fn=weights_fn, active_range=True, orientation=orientation)
                        return acc[0] + p_plus, acc[1] + p_part

                    raw_plus, raw_part = jax.lax.fori_loop(
                        jnp.int32(0), n_active, _chunk_step,
                        (_zeros(mesh_xy, (pad_count, px * S_rows, n_right_global))(),) * 2,
                    )
                if orientation == "pair" or getattr(slab_realize, "is_identity", False):
                    part = slab_realize(raw_plus, raw_part, rs_s, rlo_s, rhi_s, cs_s, clo_s, chi_s, rr_lg)
                else:
                    part = (raw_plus, raw_part)
                if pair_w is None and (lo_q, hi_q) == (0, n_w) and pad_count == count:
                    pair_w = part
                else:
                    base = (_zeros(mesh_xy, (n_w, px * S_rows, n_right_global))(),) * 2 if pair_w is None else pair_w
                    pair_w = tuple(
                        b.at[lo_q:hi_q].add(v[:count] if pad_count > count else v)
                        for b, v in zip(base, part))
            return pair_w

        @jax.jit
        def _kernel(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                    E_A, mask_A, E_ref_A, E_ref_B, t_node, w_operands, kconv_tables,
                    slab_windows, col_spec):
            g_l, lg_tables_list = kconv_tables
            if is_full_1x1:
                W_slab, Wt_slab, w_load = full_w_kernel(*w_operands, E_ref_B, t_node)
            else:
                factors_by_panel, poles_by_panel, intervals, w_load = w_operands[:4]
                cs_s, clo_s, chi_s = col_spec[0], col_spec[1], col_spec[2]
                if int(col_spec.shape[0]) >= 6:
                    rs_s, rlo_s, rhi_s = col_spec[3], col_spec[4], col_spec[5]
                else:
                    # Fallback for 3-int col_spec: recover outer slab [rs, rlo, rhi) from slab_windows.
                    active_w = slab_windows[:, 3] > slab_windows[:, 2]
                    rs_s = slab_windows[0, 0] - slab_windows[0, 1]
                    rlo_s = jnp.min(jnp.where(active_w, slab_windows[:, 1] + slab_windows[:, 2], S_rows))
                    rhi_s = jnp.max(jnp.where(active_w, slab_windows[:, 1] + slab_windows[:, 3], 0))
                W_slab, Wt_slab = _synth_slab(
                    factors_by_panel, poles_by_panel, intervals, lg_tables_list,
                    E_ref_B, t_node, rs_s, rlo_s, rhi_s, cs_s, clo_s, chi_s)
            # Decoupling barrier: (W_slab, Wt_slab) is synthesized & FFI-projected ONCE per
            # outer slab; inner R-window scan inside sigma_kij_fn ONLY slices (W_slab, Wt_slab).
            W_slab, Wt_slab = jax.lax.optimization_barrier((W_slab, Wt_slab))
            return sigma_kij_fn(
                psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                E_A, mask_A, E_ref_A, t_node, W_slab, Wt_slab, w_load, g_l,
                slab_windows=slab_windows,
                col_spec=(col_spec[:3] if has_col_subtile else None),
            )

        _kernel.price = price
        return _kernel

    orient_cache: dict = {}

    def _slab_spatial_for(orientation):
        if orientation not in orient_cache:
            orient_cache[orientation] = _make_slab_spatial(orientation)
        return orient_cache[orientation]

    log.debug(
        f"Sigma tangential decoupled slab synthesis ({w_layout}): "
        f"{slab_plan.n_row_slabs}x{slab_plan.n_col_slabs} "
        f"(S={S_rows}x{S_cols}, R={R}, W_max={slab_plan.W_max})")
    lg_host_specs = tuple((rr.lg_tables_host, rr.lg_tables_specs) for _, _, _, _, _, rr in panel_plans)
    placed_lg_tables = tuple(
        tuple(device_put_process_local_cached(a, NamedSharding(mesh_xy, sp))
              for a, sp in zip(host_t, spec_t))
        for host_t, spec_t in lg_host_specs
    )
    reuse = (price, lg_host_specs, _slab_spatial_for)
    return SynthesisTau(
        _SpatialPriceCarrier(price), w_synthesis, prepared[1], prepared[3], w_synthesis.native,
        "sigma.synthesis.window", meta, spatial_key, (spec.k_unfold_plan,),
        kconv_tables=(g_load, placed_lg_tables),
        overlap=False,
        row_spatial_for=_slab_spatial_for,
        uses_face_summa=(w_layout == "face"),
        has_slab_args=True,
        _windowed_reuse=reuse)


# Unified alias (preserves W31C modular-DAG contract without duplicate builders).
_build_scalar_windowed_synthesis_tau = _build_scalar_synthesis_tau


def _unique_synthesis_branches(kernel, plan, lead_space, args_for_space):
    """Return deduplicated ``(window_kernel, args)`` pairs across ``plan`` from ``lead_space``."""
    unique, seen = [], []
    for space in [lead_space] + sorted({r.space for r in plan} - {lead_space}):
        k = kernel.window_kernel(space)
        if not any(k is s for s in seen):
            seen.append(k)
            unique.append((k, args_for_space(space)))
    return unique


def _compile_synthesis_with_overlap(kernel, compile_all):
    """Compile all unique branch window programs, disabling overlap if memory does not fit."""
    compiled = compile_all(kernel.overlap)
    if (kernel.overlap and not getattr(kernel, "_overlap_verified", False)
            and not all(kernel.fits(c) for c in compiled)):
        kernel.overlap = False
        compiled = compile_all(False)
    kernel._overlap_verified = True
    return compiled


def _sigma_face_panel_count(*, n_parent: int, nb: int, n_rmu: int, ns: int, R: int, mesh_xy) -> int:
    """Compute the exact SUMMA panel count for a ``face``-layout Sigma Green build."""
    from gw.greens_function_kernel import green_panel_bytes
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nu = max(1, int(n_rmu) // py)
    tile_b = green_panel_bytes(
        n_rows=int(n_parent), m=px * int(R) * int(ns), n=int(n_rmu) * int(ns), mesh=mesh_xy)
    per_col = max(1, 16 * int(n_parent) * (int(R) * int(ns) + nu * int(ns)))
    max_panel_k = max(1, int(nb) // max(1, px))
    panel_k = max(1, min(max_panel_k, int(tile_b) // per_col))
    return max(1, int(math.ceil(int(nb) / panel_k)))


def _prepare_batch_window_meta(plan, batch, k_unfold_plan, small):
    """Hoist per-window invariant host/device metadata ONCE outside the ``(c, b)`` slab loop."""
    prepared = []
    for row in plan:
        selected = _batch_rows(row, batch)
        if selected is None:
            continue
        win = row.window
        weight = getattr(row, "band_weight", None)
        pole_indices_np, bounds_np, phase_real_np, active_count_np = selected
        active_count = device_put_process_local_cached(active_count_np, small)
        e_ref_a = device_put_process_local_cached(np.float64(win.E_ref_A), small)
        e_ref_b = device_put_process_local_cached(np.float64(win.E_ref_B), small)
        interval = win.E_min is not None or win.E_max is not None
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
            state_bounds = device_put_process_local_cached(np.asarray((
                -np.inf if win.E_min is None else win.E_min,
                np.inf if win.E_max is None else win.E_max)), small)
            selector = _window_selector(weight is not None, interval)(
                support, E_A_call, parent_weight, state_bounds)
        pole_indices, bounds, phase_real = (
            device_put_process_local(x, small)
            for x in (pole_indices_np, bounds_np, phase_real_np)
        )
        t_nodes = np.asarray(jax.device_get(win.nodes.t), np.complex128)
        alpha_nodes = np.asarray(jax.device_get(win.nodes.alpha), np.complex128)
        prepared.append((
            row, pole_indices, bounds, phase_real, active_count,
            e_ref_a, e_ref_b, E_A_call, selector, t_nodes, alpha_nodes,
        ))
    return prepared


def _prepare_synth_window_meta(plan, k_unfold_plan, small):
    """Hoist per-window ``(E_A_call, selector)`` once outside the 2D ``(c, b)`` slab loop."""
    prepared = []
    for row in plan:
        win = row.window
        weight = getattr(row, "band_weight", None)
        interval = win.E_min is not None or win.E_max is not None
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
            state_bounds = device_put_process_local_cached(np.asarray((
                -np.inf if win.E_min is None else win.E_min,
                np.inf if win.E_max is None else win.E_max)), small)
            selector = _window_selector(weight is not None, interval)(
                support, E_A_call, parent_weight, state_bounds)
        prepared.append((row, E_A_call, selector))
    return prepared


@lru_cache(maxsize=8)
def _band_count_reduce(mesh_xy, n_brackets):
    """``sigma(t)`` on the disjoint brackets -> what the band counts keep.

    ``(matrices, diagonals)``: the cumulative matrix at the first and at the
    last count, and the band diagonal of each count between them.  A diagonal
    stays on the band tiles that own it, ``(k, nb, p_y)`` at
    ``P(None, 'x', 'y')`` with one nonzero slot per band, so the fold is
    rank-local.
    """
    from gw.ppm_sigma import band_diagonal_slots
    diag_slots = band_diagonal_slots(mesh_xy, 3) if n_brackets > 2 else None

    def reduce(sigma):
        running = sigma[0]
        matrices, diagonals = [running], []
        for b in range(1, n_brackets):
            running = running + sigma[b]
            if b < n_brackets - 1:
                diagonals.append(diag_slots(running))
        if n_brackets > 1:
            matrices.append(running)
        return tuple(matrices), tuple(diagonals)

    return reduce


@lru_cache(maxsize=8)
def _band_count_rows_fn(sym, mesh_xy):
    """Diagonal slots on the FILE wedge -> full BZ (a row gather; the
    antiunitary transpose leaves a diagonal unchanged)."""
    from symmetry_maps import star_tables_of
    rows = np.asarray(star_tables_of(sym)[0], dtype=np.int32)

    def _gather_rows(slots):
        return slots[:, jnp.asarray(rows)]

    return jax.jit(_gather_rows,
                   out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def _build_on_shell_reduce(n_brackets, keep, diag_fn):
    """Build cumulative bracket ``(matrices, diagonals)`` reducer using ``diag_fn``."""
    def reduce(sigma):
        if n_brackets is None:
            return (sigma,), (diag_fn(sigma),)
        running = sigma[0]
        if keep is not None:
            matrices, diagonals = [], []
            for b in range(n_brackets):
                if b:
                    running = running + sigma[b]
                if b in keep:
                    matrices.append(running)
                diagonals.append(diag_fn(running))
            return tuple(matrices), tuple(diagonals)
        matrices, diagonals = [running], [diag_fn(running)]
        for b in range(1, n_brackets):
            running = running + sigma[b]
            diagonals.append(diag_fn(running))
        if n_brackets > 1:
            matrices.append(running)
        return tuple(matrices), tuple(diagonals)
    return reduce


@lru_cache(maxsize=8)
def _on_shell_local_reduce(n_brackets, keep=None):
    """Rank-local twin of :func:`_on_shell_reduce` for deferred window-end reduce-scatter."""
    return _build_on_shell_reduce(n_brackets, keep, lambda s: jnp.diagonal(s, axis1=-2, axis2=-1))


@lru_cache(maxsize=8)
def _on_shell_reduce(mesh_xy, n_brackets, keep=None):
    """``sigma(t)`` -> the on-shell fold's ``(matrices, diagonals)``."""
    from gw.ppm_sigma import band_diagonal_slots
    return _build_on_shell_reduce(n_brackets, keep, band_diagonal_slots(mesh_xy, 3))
