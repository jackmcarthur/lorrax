"""Screening-frequency planner + executor.

Each Σ scheme declares the (ω, role) pairs at which W must be available;
:func:`compute_screening` (resident) and :func:`compute_screening_host_staged`
(Tier-2/3 1-q Dyson) turn that declaration into ``{role: W_q}`` (or pre-fitted
PPM poles).  Automatic host-staging planning and psi-face vacation live in
:mod:`gw._screening_plan`; pooled 1-q SlabIO/prefetch/unfold I/O lives in
:mod:`gw._screening_io`; all public and tested internal symbols are re-exported
here.
"""
from __future__ import annotations

import dataclasses
import os
import time as _t
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives, jax_profile, q_store, stage_plan as _stage_plan_mod
from common.log import get_logger
import common.timing as timing
from . import quadrature_log
from .gw_config import (
    ComputeMode,
    ScreeningDiagrams,
    coerce_screening_diagrams,
)
from ._screening_plan import (
    ScreeningHostStagingPlan,
    _SCALAR_HOST_STAGING_MODES,
    _estimate_resident_peak,
    _resident_host_spill_bytes_per_rank,
    _screening_host_bytes,
    _should_host_stage,
    _supports_host_staged_screening,
    _wfns_face_bytes_per_rank,
    driver_persists_w0,
    psi_face_bytes_per_rank,
    screening_host_staging_plan,
    screening_host_staging_plan_for_run,
    should_vacate_psi_faces_for_class2,
    tangential_coulomb_roots_resident_peak,
    tangential_resident_peak_bytes,
    tangential_fit_bytes,
    tangential_stage4_ritz_1q_ws,
    tangential_sweep_peak_bytes,
    vacate_psi_faces_for_class2,
)
from ._screening_io import (
    Prefetched1QSlabReader,
    ScreeningSlabSession,
    _DirectW0Spec,
    _DiskVSpec,
    _POSIX_DIRECT_W0_MIN_FACE_BYTES,
    _POSIX_PREFETCH_MIN_FACE_BYTES,
    _bind_v_rows_to_domain,
    _delete_if_live,
    _disk_v_restart_allowed,
    _dyson_la_route_label,
    _merge_covariance_reports,
    _probe_1q_d2h_overlap_allowed,
    _probe_antihermitian_1q_stats,
    _probe_disk_v,
    _q_conj_pair_stats_1q,
    _q_conjugate_pair_stats_host_staged,
    _release_spills,
    _resolve_direct_w0_spec,
    _slice_or_unfold_q_host,
    _spill_chi0_to_host,
    _stage_v_host_operator,
    _submit_probe_1q_pole_writes,
    _unfold_1q_packed_row,
    fetch_w0_disk_conj_stats,
    release_screening_spills,
)

log = get_logger(__name__)

# Backward-compatible aliases for canonical spill helpers in common.collectives.
_QDiskSpillRowView = collectives.QDiskSpillRowView
_q_spill_view = collectives.view_q_spill_rows


# ---------------------------------------------------------------------------
# Request type & per-scheme declarations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScreeningRequest:
    """One W evaluation a Σ scheme needs (pure real or pure imaginary ``omega_ry``)."""

    omega_ry: complex
    role: str


def screening_requests_for(mode: ComputeMode, config) -> list[ScreeningRequest]:
    """Single source of truth for which W evaluations each Σ scheme needs."""
    if mode is ComputeMode.X_ONLY:
        return []
    static = ScreeningRequest(omega_ry=0.0 + 0.0j, role="static")
    if mode is ComputeMode.COHSEX:
        return [static]
    if mode is ComputeMode.GN_PPM:
        return [static, ScreeningRequest(omega_ry=1j * float(config.ppm.omega_p), role="probe")]
    if mode is ComputeMode.HL_PPM:
        return [static]
    if mode.is_pole_route or mode is ComputeMode.CD:
        return []
    raise ValueError(f"screening_requests_for: unknown compute mode {mode!r}")


# ---------------------------------------------------------------------------
# Shared compiled helpers & role χ₀ / quadrature / sanity builders
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _add_delta_v_high_program(mesh_xy):
    """In-place ``W_scr + (V_bare - V_scr) = V_bare + Wc_scr`` (donates ``W_scr``)."""
    sh = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.jit, donate_argnums=(0,), out_shardings=sh)
    def _fn(w_scr, v_bare, v_scr):
        return w_scr + (v_bare - v_scr)

    return _fn


@lru_cache(maxsize=8)
def _sub_delta_v_high_program(mesh_xy):
    """In-place ``(W_full - V_bare) + V_scr = W_scr`` (donates ``W_full``)."""
    sh = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.jit, donate_argnums=(0,), out_shardings=sh)
    def _fn(w_full, v_bare, v_scr):
        return (w_full - v_bare) + v_scr

    return _fn


@lru_cache(maxsize=8)
def _accum_1q_norm_diff_program(mesh_xy):
    """Fused 1-q ``(|bare[q_i:q_i+1] - v_1q|^2, |v_1q|^2)`` device accumulator (0 per-q host sync)."""
    rep0 = NamedSharding(mesh_xy, P())

    def _accum(bare_all, v_1q, q_i, acc):
        b_1q = jax.lax.dynamic_slice_in_dim(bare_all, q_i, 1, axis=0)
        d2 = jnp.sum(jnp.abs(b_1q - v_1q) ** 2, dtype=jnp.float64)
        r2 = jnp.sum(jnp.abs(v_1q) ** 2, dtype=jnp.float64)
        return acc + jnp.stack((d2, r2))

    return jax.jit(_accum, donate_argnums=(3,), out_shardings=rep0)


def _build_chi0_for_role(
    wfns,
    quad,
    *,
    e_ref: float,
    sym,
    config,
    meta,
    mesh_xy,
    role: str,
    use_ibz_w: bool,
    nq_solve: int,
    q_sel,
    ordered_orientations: bool = False,
    occupation_state=None,
    fermi_surface_swap: jax.Array | None = None,
    return_host_spill: bool = False,
    out_spill=None,
):
    """Unified χ₀ compile + execute for static, ordered-imag, and real/imag probe roles."""
    from .w_isdf import (
        _w_solve_pref_scalar,
        compute_chi0,
        compute_chi0_imag_ordered,
        compute_chi0_matsubara,
        precompile_chi0,
        precompile_chi0_imag_ordered,
    )

    _w = f"W[{role}]"
    _mu = int(meta.n_rmu)
    n_q_lbl = nq_solve if use_ibz_w else int(meta.nk_tot)

    if occupation_state is not None:
        if role != "static":
            raise ValueError("Static finite-temperature screening requires role=static")
        with timing.section("chi.exec", announce=True, label=f"{_w} finite-temperature static response"):
            chi0_q = compute_chi0_matsubara(
                wfns, meta, mesh_xy, occupation_state=occupation_state,
                nu_indices=(0,), rel_tol=config.minimax_config.target_error,
                ordered=not sym.trs_allowed,
            )
            timing.stage_wait(chi0_q)
        if fermi_surface_swap is not None:
            swap = jnp.asarray(fermi_surface_swap)
            expected = (1,) + tuple(int(n) for n in chi0_q.shape[-2:])
            if tuple(swap.shape) != expected:
                raise ValueError(
                    f"GATE static_fermi_surface_swap: got shape {tuple(swap.shape)}; "
                    f"want {expected}, the chi0 carrier"
                )
            with timing.section("chi.gamma_static", announce=True,
                                label=f"{_w} Gamma Fermi-surface block: head measure"):
                chi0_q = chi0_q.at[0].add(swap[0] / _w_solve_pref_scalar(meta))
                timing.stage_wait(chi0_q)
        return chi0_q, False

    spill_kw = {"return_host_spill": True} if return_host_spill else {}
    exec_spill_kw = {"return_host_spill": True, "out_spill": out_spill} if return_host_spill else {}
    if ordered_orientations:
        from ffi import _services
        _services.ensure_on_path()
        from symmetry_maps import q_negation_index
        _q_neg = q_negation_index(tuple(int(v) for v in meta.kgrid))
        with timing.section("chi.compile", announce=True,
                            label=f"{_w} chi0 compile (ordered orientations)"):
            precompile_chi0_imag_ordered(
                wfns, quad, meta, mesh_xy, q_neg_index=_q_neg,
                energy_reference=e_ref, selected_q=q_sel, **spill_kw,
            )
        n_tot_t = len(np.asarray(quad.tau))
        n_odd_t = int(getattr(quad, "n_odd_extra", 0))
        with timing.section(
            "chi.exec", announce=True,
            label=(f"{_w} chi0 build ORDERED ORIENTATIONS (TR-odd channel kept; "
                   f"{n_tot_t} tau nodes = {n_tot_t - n_odd_t} even + {n_odd_t} odd, "
                   f"{n_q_lbl} q, mu={_mu})"),
        ):
            chi0_q = compute_chi0_imag_ordered(
                wfns, quad, meta, mesh_xy, q_neg_index=_q_neg,
                energy_reference=e_ref, selected_q=q_sel, **exec_spill_kw,
            )
            if not collectives.is_host_spill(chi0_q):
                timing.stage_wait(chi0_q)
        return chi0_q, use_ibz_w

    with timing.section("chi.compile", announce=True, label=f"{_w} chi0 compile"):
        precompile_chi0(wfns, quad, meta, mesh_xy, energy_reference=e_ref, selected_q=q_sel, **spill_kw)
    with timing.section(
        "chi.exec", announce=True,
        label=f"{_w} chi0 build ({len(np.asarray(quad.tau))} tau nodes, {n_q_lbl} q, mu={_mu})",
    ):
        chi0_q = compute_chi0(
            wfns, quad, meta, mesh_xy, energy_reference=e_ref, selected_q=q_sel, **exec_spill_kw,
        )
        if not collectives.is_host_spill(chi0_q):
            timing.stage_wait(chi0_q)
    return chi0_q, use_ibz_w


def _build_probe_quadrature(
    req: ScreeningRequest,
    quad,
    config,
    *,
    tr_odd: bool,
    print_fn: Callable,
    caller: str,
    log_broken_tr: bool = False,
):
    """Build single-frequency imag/real probe quadrature and record it in ``quadrature_log``."""
    from .minimax_screening import build_imag_probe_response_rule, build_real_quadrature

    on_imag = abs(req.omega_ry.imag) > 0.0
    on_real = abs(req.omega_ry.real) > 0.0
    if on_imag and on_real:
        raise ValueError(
            f"{caller}: complex-axis ω={req.omega_ry!r} not supported — ω must be pure real or pure imag."
        )
    if on_imag:
        quad_used = build_imag_probe_response_rule(
            quad, abs(req.omega_ry.imag), config.minimax_config,
            print_fn=print_fn, with_odd_kernel=tr_odd,
        )
        if log_broken_tr and tr_odd:
            log.debug(
                f"  W[{req.role}]: measured time-reversal verdict is BROKEN — "
                "χ₀(iω_p) is built with ORDERED particle-hole orientations "
                "(TR-odd anti-Hermitian channel kept; w_isdf.compute_chi0_imag_ordered)."
            )
    else:
        quad_used = build_real_quadrature(
            quad, abs(req.omega_ry.real), config.minimax_config, print_fn=print_fn,
        )
        if log_broken_tr and tr_odd:
            log.debug(
                f"  W[{req.role}]: measured time-reversal verdict is BROKEN, "
                "but a REAL-axis probe cannot carry the TR-odd residue; keeping incumbent even completion."
            )
    quadrature_log.record_minimax(
        "imag" if on_imag else "real", quad_used,
        omega_ry=abs(req.omega_ry.imag if on_imag else req.omega_ry.real),
        target=config.minimax_config.target_error,
    )
    return quad_used, on_imag, on_real


class _Deferred1QChecks:
    """Deferred per-q IBZ covariance projection + finite/Hermitian sanity tracker (0 per-q sync)."""

    def __init__(self, wedge, sym, *, label: str, active_cov: bool, do_sanity: bool) -> None:
        self.label = label
        self.active_cov = bool(active_cov and wedge is not None)
        self.do_sanity = bool(do_sanity)
        self.cov_deferred: list = []
        self.removed_dev: list = []
        self.finite_dev: list = []
        self.herm0_dev = None
        if self.active_cov:
            tables, policy = wedge
            self.policy = policy
            self.q_irr_frac = tables["q_irr_frac"]
            self.sym_perm = tables["sym_perm"]
            self.L_table = tables["L_table"]
            self.sym_mats_k = sym.sym_mats_k
            self.q_full_idx = np.asarray(jax.device_get(sym.q_irr_full_idx), dtype=np.int64)
            n_self_neg = int(np.count_nonzero(policy.self_negative_q[self.q_full_idx]))
            self.ops_budget = max(1, 64 // max(1, n_self_neg))
        else:
            self.policy = None

    def project_and_measure_cov(self, q: int, W_1q: jax.Array) -> jax.Array:
        if not self.active_cov:
            return W_1q
        cov_dev, cov_fin = self.policy.measure_covariance(
            W_1q, q_irr_frac=self.q_irr_frac[q:q + 1],
            q_irr_full_idx=self.q_full_idx[q:q + 1],
            sym_mats_k=self.sym_mats_k, sym_perm=self.sym_perm,
            L_table=self.L_table, ops_budget=self.ops_budget,
            defer_host_sync=True,
        )
        self.cov_deferred.append((cov_dev, cov_fin))
        W_1q, rem_dev = self.policy.project_fixed_q(
            W_1q, self.q_full_idx[q:q + 1], donate=True, defer_host_sync=True,
        )
        if rem_dev is not None:
            self.removed_dev.append(rem_dev)
        return W_1q

    def record_finite(self, q: int, W_1q: jax.Array) -> None:
        if not self.do_sanity:
            return
        from common import sanity
        self.finite_dev.append((
            q, int(W_1q.size),
            sanity.finite_stats_program(W_1q.shape, W_1q.dtype, getattr(W_1q, "sharding", None))(W_1q),
        ))

    def record_herm0(self, w0_2d: jax.Array | None) -> None:
        if self.do_sanity and w0_2d is not None:
            from common import sanity
            self.herm0_dev = sanity._herm_stats(w0_2d)

    def sync_and_report(
        self,
        *extra_dev,
        print_fn: Callable,
        trs_allowed: bool = True,
        cov_timing_section: str | None = None,
    ) -> tuple:
        """Execute ONE batched ``jax.device_get`` for all deferred scalars and report sanity + cov."""
        from common import sanity

        cov_idxs = [i for i, (d, _) in enumerate(self.cov_deferred) if d is not None]
        cov_devs = [self.cov_deferred[i][0] for i in cov_idxs]
        fin_devs = [st for _, _, st in self.finite_dev]
        fetched = jax.device_get((cov_devs, self.removed_dev, fin_devs, self.herm0_dev, *extra_dev))
        cov_host, rem_host, fin_host, herm0_host = fetched[:4]
        extra_host = fetched[4:]

        if self.do_sanity:
            for (q_i, size_q, _), st_host in zip(self.finite_dev, fin_host):
                n_bad, n_nan, max_abs = (float(v) for v in np.asarray(st_host))
                sanity.report_finite_stats(
                    f"{self.label}[q={q_i}]", (int(n_bad), int(n_nan), max_abs, int(size_q)),
                    print_fn=print_fn,
                )
            if herm0_host is not None:
                h_dev, h_scale = (float(v) for v in np.asarray(herm0_host))
                if trs_allowed:
                    sanity.report_hermitian_residual(
                        f"{self.label}[q=0]", h_dev, h_scale, rtol=1e-6, print_fn=print_fn,
                    )
                else:
                    sanity.report_hermitian_residual(
                        f"{self.label}[q=0]", h_dev, h_scale, rtol=1e-6, print_fn=print_fn,
                        measurement=True, cause=_TR_ODD_W_HERMITICITY_CAUSE,
                    )

        if self.active_cov and jax.process_index() == 0:
            def _emit_cov():
                cov_by_i = dict(zip(cov_idxs, cov_host))
                cov_reports = [fin(cov_by_i.get(i)) for i, (_, fin) in enumerate(self.cov_deferred)]
                removed_vals = [float(np.asarray(v)) for v in rem_host]
                cov_merged = _merge_covariance_reports(cov_reports)
                rem_merged = max(removed_vals) if removed_vals else None
                if cov_merged is not None:
                    sanity.report_parent_covariance(
                        f"W[{self.label}] IBZ parents", cov_merged, removed=rem_merged,
                    )

            if cov_timing_section is not None:
                with timing.section(cov_timing_section):
                    _emit_cov()
            else:
                _emit_cov()
        return extra_host


# ---------------------------------------------------------------------------
# Resident static W (IBZ fast path) and multi-role executor
# ---------------------------------------------------------------------------

def compute_static_w(
    wfns,
    V_q: jax.Array,
    quad,
    *,
    e_ref: float,
    sym,
    centroid_indices,
    config,
    meta,
    mesh_xy,
    role: str = "static",
    force_full_bz: bool = False,
    section: str = "chi0_W",
    fermi_surface_swap: jax.Array | None = None,
    head_channel=None,
    ordered_orientations: bool = False,
    occupation_state=None,
    tensors_filename: str | None = None,
    wfn=None,
    V_q_scr=None,
    _gamma_scr_out: list | None = None,
):
    """W = (1 − Vχ₀)⁻¹V, solved and kept on the IBZ wedge when legal."""
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import QirrOperator
    from .gw_init_vcoul import resolve_screened_coulomb
    from .v_q_g_flat import q_wedge
    from .v_source import is_v_source
    from .w_isdf import precompile_solve_w, solve_w

    wedge = None if force_full_bz else q_wedge(
        sym=sym, centroid_indices=centroid_indices, meta=meta,
        context=f"W[{role}] Dyson solve q-grid reduction",
    )
    use_ibz_w = wedge is not None
    nq_solve = int(np.asarray(sym.q_irr_full_idx).shape[0]) if use_ibz_w else int(meta.nk_tot)
    q_sel = sym.q_irr_full_idx if use_ibz_w else None
    _mu = int(meta.n_rmu)
    _w = f"W[{role}]"

    with timing.section(f"gw_jax.{section}"):
        with jax_profile.trace_section(section):
            chi0_q, chi0_on_ibz = _build_chi0_for_role(
                wfns, quad, e_ref=e_ref, sym=sym, config=config, meta=meta, mesh_xy=mesh_xy,
                role=role, use_ibz_w=use_ibz_w, nq_solve=nq_solve, q_sel=q_sel,
                ordered_orientations=ordered_orientations, occupation_state=occupation_state,
                fermi_surface_swap=fermi_surface_swap,
            )
            V_q_scr_eff, split_v_scr = resolve_screened_coulomb(
                V_q, V_q_scr=V_q_scr, config=config, meta=meta,
                tensors_filename=tensors_filename, mesh_xy=mesh_xy,
            )

            def _extract_v_for_dyson(v_input):
                _v_op = QirrOperator.of(v_input)
                _v_store = q_store.wrap_q_store(
                    _v_op.values.store if is_v_source(_v_op.values) else _v_op.values,
                    mesh_xy=mesh_xy,
                )
                if _v_store.is_resident:
                    if isinstance(_v_store, q_store.QStoreRowView):
                        _v_op = dataclasses.replace(_v_op, values=_v_store.get_device(0, _v_store.n_q, mesh_xy=mesh_xy))
                    return (
                        _v_op.restrict(QirrOperator(values=None, **wedge[0])).values
                        if use_ibz_w else _v_op.unfold(mesh_xy)
                    ), False
                _v_base = _v_store.backing if isinstance(_v_store, q_store.QStoreRowView) else _v_store
                _is_hdf5_ro = isinstance(_v_base, q_store.Hdf5ReadOnlyQStore)
                if use_ibz_w or _v_op.is_whole_zone():
                    _sub_st = (
                        _v_store.select_rows(np.asarray(wedge[0]["full_rows"], dtype=np.int64))
                        if (use_ibz_w and _v_op.is_whole_zone()) else _v_store
                    )
                    if _is_hdf5_ro:
                        _raw_h5 = _v_base.raw
                        if hasattr(_raw_h5, "materialize_q_host_spill"):
                            if isinstance(_sub_st, q_store.QStoreRowView):
                                return (
                                    _raw_h5.select_rows(np.asarray(_sub_st.rows, dtype=np.int64)).materialize_q_host_spill()
                                    if use_ibz_w else _sub_st.get_device(0, _sub_st.n_q, mesh_xy=mesh_xy)
                                ), True
                            return _raw_h5.materialize_q_host_spill(), True
                        return _sub_st.get_device(0, _sub_st.n_q, mesh_xy=mesh_xy), True
                    return (
                        collectives.view_q_spill_rows(_sub_st.raw, np.asarray(_sub_st.rows, dtype=np.int64))
                        if isinstance(_sub_st, q_store.QStoreRowView) else _sub_st.raw
                    ), False
                _v_rest = (
                    q_store.wrap_q_store(_v_base.raw.materialize_q_host_spill(), mesh_xy=mesh_xy).materialize_device(consume=True)
                    if (_is_hdf5_ro and hasattr(_v_base.raw, "materialize_q_host_spill"))
                    else _v_store.materialize_device(consume=False)
                )
                _v_unf = dataclasses.replace(_v_op, values=_v_rest).unfold(mesh_xy)
                if _v_unf is not _v_rest and (_is_hdf5_ro or collectives.is_q_spill(_v_base.raw) or not collectives._is_cpu_array(_v_rest)):
                    q_store.wrap_q_store(_v_rest, mesh_xy=mesh_xy).release()
                return _v_unf, True

            if use_ibz_w:
                with timing.section("W.slice_to_ibz"):
                    V_q_solve, _owned_v_solve = _extract_v_for_dyson(V_q_scr_eff)
                    if chi0_on_ibz:
                        chi0_q_solve = chi0_q
                    else:
                        from symmetry_maps import slice_q_full_to_ibz
                        chi0_q_solve = slice_q_full_to_ibz(
                            chi0_q, sym.q_irr_full_idx, out_sharding=NamedSharding(mesh_xy, P(None, "x", "y")),
                        )
                    del chi0_q
                    chi0_q_solve.block_until_ready()
            else:
                V_q_solve, _owned_v_solve = _extract_v_for_dyson(V_q_scr_eff)
                chi0_q_solve = chi0_q

            try:
                with timing.section("W.compile", announce=True, label=f"{_w} Dyson compile"):
                    precompile_solve_w(V_q_solve, chi0_q_solve, meta, mesh_xy)
                if head_channel is None or str(getattr(head_channel, "mode", "off")) == "off":
                    lr = None
                    if role == "static" and not bool(getattr(getattr(config, "screening", None), "w_band_tail", False)):
                        from . import lr_channels
                        with timing.section("W.lr_channels"):
                            lr = lr_channels.begin(
                                chi0_q_solve, config=config, meta=meta, sym=sym,
                                centroid_indices=centroid_indices, wedge=wedge,
                                mesh_xy=mesh_xy, tensors_filename=tensors_filename, wfn=wfn,
                            )
                    with timing.section(
                        "W.exec", announce=True,
                        label=f"{_w} Dyson solve ({nq_solve} q, mu={_mu}, {'IBZ wedge' if use_ibz_w else 'full BZ'})",
                    ):
                        W_q_solve = solve_w(V_q_solve, chi0_q_solve, meta, mesh_xy)
                        del chi0_q_solve
                        timing.stage_wait(W_q_solve)
                    if lr is not None:
                        with timing.section("W.lr_channels"):
                            lr_channels.finish(lr, W_q_solve)
                else:
                    from . import head_channel as _hc
                    q_idx = np.asarray(jax.device_get(sym.q_irr_full_idx), dtype=np.int64) if use_ibz_w else None
                    _v_solve_st = q_store.wrap_q_store(V_q_solve, mesh_xy=mesh_xy)
                    _v_hc_dev = None if _v_solve_st.is_resident else _v_solve_st.materialize_device(consume=False)
                    try:
                        V_body_solve, V_bare_solve = _hc.build_v_arms(
                            _v_hc_dev if _v_hc_dev is not None else _v_solve_st.raw,
                            head_channel, mesh_xy, q_index=q_idx,
                        )
                    finally:
                        if _v_hc_dev is not None and _v_hc_dev is not V_q_solve:
                            q_store.wrap_q_store(_v_hc_dev, mesh_xy=mesh_xy).release()
                    with timing.section(
                        "W.exec", announce=True,
                        label=(f"{_w} Dyson solve x2 (head-channel placement '{head_channel.mode}', "
                               f"{nq_solve} q, mu={_mu}, {'IBZ wedge' if use_ibz_w else 'full BZ'})"),
                    ):
                        W_body0 = solve_w(V_body_solve, chi0_q_solve.copy(), meta, mesh_xy)
                        del V_body_solve
                        W_bare = solve_w(V_bare_solve, chi0_q_solve, meta, mesh_xy)
                        del chi0_q_solve, V_bare_solve
                        W_q_solve = _hc.combine_head_channel(W_body0, W_bare, head_channel, q_index=q_idx)
                        del W_body0, W_bare
                        timing.stage_wait(W_q_solve)

                if split_v_scr:
                    if _gamma_scr_out is not None:
                        _gamma_scr_out.append(collectives.spill_to_q_host(W_q_solve[0:1], delete=False))
                    _v_bare_s, _owned_vb = _extract_v_for_dyson(V_q)
                    _v_bare_st = q_store.wrap_q_store(_v_bare_s, mesh_xy=mesh_xy)
                    _v_scr_st = q_store.wrap_q_store(V_q_solve, mesh_xy=mesh_xy)
                    _v_bare_dev = _v_scr_dev = None
                    try:
                        _v_bare_dev = _v_bare_st.raw if _v_bare_st.is_resident else _v_bare_st.materialize_device(consume=False)
                        _v_scr_dev = _v_scr_st.raw if _v_scr_st.is_resident else _v_scr_st.materialize_device(consume=False)
                        W_q_solve = _add_delta_v_high_program(mesh_xy)(W_q_solve, _v_bare_dev, _v_scr_dev)
                        timing.stage_wait(W_q_solve)
                    finally:
                        if _v_bare_dev is not None and _v_bare_dev is not _v_bare_s:
                            q_store.wrap_q_store(_v_bare_dev, mesh_xy=mesh_xy).release()
                        if _v_scr_dev is not None and _v_scr_dev is not V_q_solve:
                            q_store.wrap_q_store(_v_scr_dev, mesh_xy=mesh_xy).release()
                        if _owned_vb:
                            _v_bare_st.release()
            finally:
                if _owned_v_solve:
                    q_store.wrap_q_store(V_q_solve, mesh_xy=mesh_xy).release()

            if use_ibz_w:
                tables, policy = wedge
                with timing.section("W.wedge_tables"):
                    cov = None if ordered_orientations else policy.measure_covariance(
                        W_q_solve, q_irr_frac=tables["q_irr_frac"],
                        q_irr_full_idx=sym.q_irr_full_idx,
                        sym_mats_k=sym.sym_mats_k, sym_perm=tables["sym_perm"],
                        L_table=tables["L_table"],
                    )
                    try:
                        W_q_solve, removed = policy.project_fixed_q(W_q_solve, sym.q_irr_full_idx, donate=True)
                    except TypeError:
                        W_q_solve, removed = policy.project_fixed_q(W_q_solve, sym.q_irr_full_idx)
                    if jax.process_index() == 0 and cov is not None:
                        from common import sanity
                        sanity.report_parent_covariance(f"W[{_w}] IBZ parents", cov, removed=removed)
                    if role == "static":
                        from .restart_q_storage import deposit_pre_unfold
                        deposit_pre_unfold(
                            "W0_qmunu", W_q_solve, n_rmu_logical=int(meta.n_rmu),
                            q_irr_frac=tables["q_irr_frac"], irr_idx_q=tables["irr_idx"],
                            sym_idx_q=tables["sym_idx"], sym_perm=tables["sym_perm"],
                            L_table=tables["L_table"], n_sym_spatial=tables["n_sym_spatial"],
                            mu_basis=getattr(meta, "mu_basis", None),
                        )
                    W_q = QirrOperator(
                        values=W_q_solve,
                        trs_rule="pair_transpose" if ordered_orientations else "conj",
                        **tables,
                    )
                    del W_q_solve
            else:
                W_q = QirrOperator.whole_zone(W_q_solve)
    return W_q


def compute_screening(
    wfns,
    V_q: jax.Array,
    requests: list[ScreeningRequest],
    *,
    quad,
    e_ref: float,
    sym,
    centroid_indices,
    config,
    meta,
    mesh_xy,
    print_fn: Callable = print,
    head_channel=None,
    iteration_head_response=None,
    occupation_state=None,
    tensors_filename: str | None = None,
    wfn=None,
    V_q_scr=None,
) -> dict[str, jax.Array]:
    """Evaluate W at each requested frequency (resident route with cross-role spill guard)."""
    W_by_role: dict[str, jax.Array] = {}
    if not requests:
        return W_by_role
    from common.gpu_utils import device_budget_bytes
    from .gw_init_vcoul import resolve_screened_coulomb
    from .production_report import log_stage_row

    V_q_scr_eff, split_v_scr = resolve_screened_coulomb(
        V_q, V_q_scr=V_q_scr, config=config, meta=meta,
        tensors_filename=tensors_filename, mesh_xy=mesh_xy,
    )
    _gamma_scr_rows: dict = {}
    _tr_odd = _trs_verdict(sym) is False
    _res_nq = int(V_q.shape[0]) if hasattr(V_q, "shape") else int(getattr(meta, "nk_tot", 1))
    _res_dyson = _dyson_la_route_label("auto", meta, _res_nq, mesh_xy, host_staged_tier=0)
    log_stage_row("screening route", f"resident (batched) · Dyson {_res_dyson}")

    n_requests = len(requests)
    _res_budget = float(device_budget_bytes())
    _res_f_bytes = _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, sym=sym)
    _res_ranks = max(1, int(mesh_xy.size))
    _res_tier_pin = collectives.tier_pin_policy()

    def _store_role(role: str, idx: int, W: jax.Array) -> None:
        if idx == n_requests - 1:
            W_by_role[role] = W
            return
        vals = getattr(W, "values", W)
        w_sh = getattr(vals, "shape", ())
        if len(w_sh) >= 3:
            w_m = 16.0 * float(w_sh[-2]) * float(w_sh[-1]) / float(_res_ranks)
            w_qm = float(w_sh[0]) * w_m
        else:
            w_m = w_qm = 0.0
        est_multi_role_peak = float(idx + 3) * w_qm + 4.0 * w_m + _res_f_bytes
        if (_res_tier_pin == "gpu") or (_res_budget > 0.0 and est_multi_role_peak <= 0.85 * _res_budget):
            W_by_role[role] = W
            return
        W_by_role[role] = dataclasses.replace(W, values=collectives.spill_to_host(W.values))
        from .ppm_pipeline import release_la_workspace
        release_la_workspace(mesh_xy)

    for idx, req in enumerate(requests):
        if req.role == "static":
            from .qsgw_head import static_fermi_surface_swap
            _g_scr_box = [] if split_v_scr else None
            W_static = compute_static_w(
                wfns, V_q, quad, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
                config=config, meta=meta, mesh_xy=mesh_xy, role=req.role,
                head_channel=head_channel, occupation_state=occupation_state,
                fermi_surface_swap=static_fermi_surface_swap(
                    iteration_head_response, wfns, occupation_state, meta=meta, mesh=mesh_xy,
                ),
                tensors_filename=tensors_filename, wfn=wfn,
                V_q_scr=V_q_scr_eff, _gamma_scr_out=_g_scr_box,
            )
            if _g_scr_box:
                _gamma_scr_rows[req.role] = _g_scr_box[0]
            with timing.section("W.gate"):
                _gate_w(W_static, req, mesh_xy=mesh_xy, print_fn=print_fn,
                        kgrid=tuple(meta.kgrid), trs_allowed=_trs_verdict(sym))
            _store_role(req.role, idx, W_static)
            continue

        quad_used, on_imag, on_real = _build_probe_quadrature(
            req, quad, config, tr_odd=_tr_odd, print_fn=print_fn,
            caller="compute_screening", log_broken_tr=True,
        )
        _g_scr_box_p = [] if split_v_scr else None
        W = compute_static_w(
            wfns, V_q, quad_used, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
            config=config, meta=meta, mesh_xy=mesh_xy, role=req.role,
            force_full_bz=bool(on_real), section="chi0_W_probe",
            head_channel=head_channel, ordered_orientations=bool(_tr_odd and on_imag),
            tensors_filename=tensors_filename, V_q_scr=V_q_scr_eff, _gamma_scr_out=_g_scr_box_p,
        )
        if _g_scr_box_p:
            _gamma_scr_rows[req.role] = _g_scr_box_p[0]
        with timing.section("W.gate"):
            _gate_w(W, req, mesh_xy=mesh_xy, print_fn=print_fn, trs_allowed=_trs_verdict(sym))
        _store_role(req.role, idx, W)

    with timing.section("W.restore_spilled_roles"):
        for role, val in W_by_role.items():
            if isinstance(val.values, collectives.HostSpill):
                W_by_role[role] = dataclasses.replace(
                    val, values=collectives.restore_from_host(val.values, consume=True),
                )
    if _gamma_scr_rows:
        W_by_role["_gamma_rows"] = _gamma_scr_rows
    return W_by_role


# ---------------------------------------------------------------------------
# Host-staged 1-q static & probe Dyson + fused 1-q PPM fit
# ---------------------------------------------------------------------------

def _compute_static_w_host_staged(
    wfns,
    V_op_host,
    quad,
    *,
    e_ref: float,
    sym,
    centroid_indices,
    config,
    meta,
    mesh_xy,
    disk_v: _DiskVSpec | None = None,
    V_op_scr_host=None,
    disk_v_scr: _DiskVSpec | None = None,
    direct_w0_path: str | None = None,
    tensors_filename: str | None = None,
    run_dir: str | None = None,
    host_plan: ScreeningHostStagingPlan | None = None,
    direct_w0_state: dict | None = None,
    iteration_head_response=None,
    static_omega_ry: complex = 0.0 + 0.0j,
    folded_head_out: dict | None = None,
    fermi_surface_swap: jax.Array | None = None,
    occupation_state=None,
    chi0_disk_spill=None,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    _force_posix_io: bool | None = None,
    print_fn: Callable = print,
    wfn=None,
):
    """Host-staged static role: ``chi0(0)`` -> ``chi0_host`` -> ``lr_channels`` -> 1-q Dyson -> ``W0_host``."""
    from common import sanity
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import QirrOperator, q_negation_index, unfold_isdf_operator
    from .ppm_pipeline import release_la_workspace
    from .qsgw_head import can_eagerly_fold_screening_head, fold_screening_head_role
    from .v_q_g_flat import q_wedge
    from .w_isdf import solve_w

    wedge = q_wedge(
        sym=sym, centroid_indices=centroid_indices, meta=meta,
        context="W[static] Dyson solve q-grid reduction (host-staged)",
    )
    use_ibz_w = wedge is not None
    nq_solve = int(np.asarray(sym.q_irr_full_idx).shape[0]) if use_ibz_w else int(meta.nk_tot)
    q_sel = sym.q_irr_full_idx if use_ibz_w else None
    _mu = int(meta.n_rmu)
    _w = "W[static]"
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    with timing.section("gw_jax.chi0_W"):
        with jax_profile.trace_section("chi0_W"):
            if occupation_state is None and chi0_disk_spill is not None:
                _st_mu = int(V_op_host.values.shape[1])
                chi0_disk_spill.reset_for_reuse(
                    (nq_solve if use_ibz_w else int(meta.nk_tot), _st_mu, _st_mu), np.complex128, nat,
                )
            chi0_q, chi0_on_ibz = _build_chi0_for_role(
                wfns, quad, e_ref=e_ref, sym=sym, config=config, meta=meta, mesh_xy=mesh_xy,
                role="static", use_ibz_w=use_ibz_w, nq_solve=nq_solve, q_sel=q_sel,
                occupation_state=occupation_state, fermi_surface_swap=fermi_surface_swap,
                return_host_spill=True, out_spill=chi0_disk_spill,
            )

            split_v_scr = bool(V_op_scr_host is not None and V_op_scr_host is not V_op_host)
            v_op_dyson = V_op_scr_host if split_v_scr else V_op_host
            disk_v_dyson = disk_v_scr if split_v_scr else disk_v
            w_full_rows = wedge[0]["full_rows"] if use_ibz_w else None

            def _bind_static_pair():
                bd = _bind_v_rows_to_domain(
                    v_op_dyson, disk_v_dyson, use_ibz=use_ibz_w, wedge_full_rows=w_full_rows,
                    nq_target=nq_solve, allow_unfold=False,
                    label_v="V_q_scr" if split_v_scr else "V_q", context="Host-staged static Dyson",
                )
                bb = (
                    _bind_v_rows_to_domain(
                        V_op_host, disk_v, use_ibz=use_ibz_w, wedge_full_rows=w_full_rows,
                        nq_target=nq_solve, allow_unfold=False,
                        label_v="V_q", context="Host-staged static Dyson",
                    )
                    if split_v_scr else None
                )
                return bd, bb

            if use_ibz_w:
                with timing.section("W.slice_to_ibz"):
                    bound_dyson, bound_bare = _bind_static_pair()
                    if chi0_on_ibz:
                        chi0_q_solve = chi0_q
                    else:
                        from symmetry_maps import slice_q_full_to_ibz
                        chi0_q_solve = slice_q_full_to_ibz(chi0_q, sym.q_irr_full_idx, out_sharding=nat)
                    del chi0_q
                    if not collectives.is_host_spill(chi0_q_solve):
                        chi0_q_solve.block_until_ready()
            else:
                bound_dyson, bound_bare = _bind_static_pair()
                chi0_q_solve = chi0_q

            chi0_host = _spill_chi0_to_host(chi0_q_solve, chi0_disk_spill, nat)
            del chi0_q_solve
            W0_host = None
            fchiw_slices: list = []
            W0_gamma_box: list = [None]
            try:
                lr = None
                if not bool(getattr(getattr(config, "screening", None), "w_band_tail", False)):
                    from . import lr_channels
                    _lr_restart_path = (
                        direct_w0_path or tensors_filename or (disk_v.path if disk_v is not None else None)
                    )
                    with timing.section("W.lr_channels"):
                        lr = lr_channels.begin(
                            chi0_host, config=config, meta=meta, sym=sym,
                            centroid_indices=centroid_indices, wedge=wedge,
                            mesh_xy=mesh_xy, tensors_filename=_lr_restart_path, wfn=wfn,
                        )

                do_sanity = sanity.sanity_enabled()
                checks = _Deferred1QChecks(wedge, sym, label=_w, active_cov=use_ibz_w, do_sanity=do_sanity)
                conj_dev_list: list = []
                deferred_conj_qs: list[int] = []
                q_neg_full = np.asarray(q_negation_index(tuple(int(v) for v in meta.kgrid)), dtype=np.int64)
                tables = wedge[0] if use_ibz_w else None
                if use_ibz_w:
                    q_irr_frac, sym_perm, L_table = tables["q_irr_frac"], tables["sym_perm"], tables["L_table"]
                    n_sym_spatial = tables["n_sym_spatial"]
                    full_rows_s = np.asarray(tables["full_rows"], dtype=np.int64)
                    irr_idx_s = np.asarray(tables["irr_idx"], dtype=np.int64)
                    sym_idx_s = np.asarray(tables["sym_idx"], dtype=np.int64)
                    identity_sym0 = (
                        np.array_equal(np.asarray(sym_perm)[0], np.arange(int(chi0_host.shape[-1])))
                        and not np.any(np.asarray(L_table)[0])
                    )
                else:
                    q_irr_frac = sym_perm = L_table = full_rows_s = irr_idx_s = sym_idx_s = None
                    n_sym_spatial = 0
                    identity_sym0 = False

                _need_static_host = bool(direct_w0_path or disk_v_dyson is not None or (split_v_scr and disk_v is not None))
                _static_stage_plan = (
                    _stage_plan_mod.ensure_stage_plan("screening.static_host_staged", stage_plan=stage_plan, entry_room_override=0)
                    if _need_static_host else stage_plan
                )
                _static_host_avail = float(_static_stage_plan.host_budget_bytes) if _need_static_host else None

                direct_w0 = _resolve_direct_w0_spec(
                    direct_w0_path, chi0_shape=tuple(int(s) for s in chi0_host.shape),
                    use_ibz_w=use_ibz_w, tables=tables, config=config, sym=sym,
                    centroid_indices=centroid_indices, meta=meta, mesh_xy=mesh_xy,
                    disk_v=disk_v_dyson, host_plan=host_plan, host_avail_bytes=_static_host_avail,
                    _force_posix_io=_force_posix_io, print_fn=print_fn,
                )
                if direct_w0 is not None:
                    W0_host = collectives.QHostSpill(
                        shape=tuple(int(s) for s in chi0_host.shape),
                        dtype=np.dtype(np.complex128), sharding=nat,
                        q_shards=[None] * int(chi0_host.shape[0]),
                    )
                    log.info(
                        f"  [screening disk_backed_w0] direct-streaming 1-q W0_qmunu GPU -> "
                        f"{os.path.basename(direct_w0.path)} (0 B W0_host, "
                        f"overlap_dyson={direct_w0.overlap_dyson}"
                        f"{', posix_pwrite' if direct_w0.use_posix_pwrite else ''})"
                    )
                else:
                    from common.q_sweep import allocate_q_spill_output
                    _w0_scratch_hints = (
                        os.path.join(os.path.abspath(str(run_dir)), "tmp") if run_dir else None,
                        os.path.dirname(os.path.abspath(str(tensors_filename))) if tensors_filename else None,
                        chi0_disk_spill,
                        getattr(V_op_host, "values", None),
                    )
                    _w0_force_disk = (
                        True if (
                            host_plan is not None
                            and bool(host_plan.disk_backed_w0)
                            and collectives.disk_q_spill_policy() != "off"
                            and collectives.tier_pin_policy() not in ("gpu", "host")
                        ) else None
                    )
                    # V_op_host and chi0_host are already committed in RAM (absent from MemAvailable),
                    # so pass live_host_bytes=0.0 to avoid Class-4 double-subtraction.
                    W0_host = allocate_q_spill_output(
                        chi0_host.shape, np.complex128, nat,
                        live_host_bytes=0.0,
                        force_disk=_w0_force_disk,
                        source_hint=_w0_scratch_hints,
                        tag="w0_static",
                    )

                eager_fold_static = bool(
                    folded_head_out is not None and can_eagerly_fold_screening_head(iteration_head_response, config)
                )
                bare_static_reader_box: list = [None]

                def _on_static_q(q: int, W_c: jax.Array, V_scr_q: jax.Array | None = None):
                    if lr is not None:
                        fchiw_slices.append(lr_channels.fchiw_slice(lr, q, W_c, admit=(q == 0)))
                    if split_v_scr:
                        if q == 0:
                            w0_scr_2d = W_c[0] if eager_fold_static else None
                            _folded_s = (
                                fold_screening_head_role(
                                    iteration_head_response, static_omega_ry, w0_scr_2d,
                                    meta=meta, config=config, mesh=mesh_xy,
                                )
                                if eager_fold_static else None
                            )
                            if _folded_s is not None:
                                folded_head_out["static"] = _folded_s
                            else:
                                W0_gamma_box[0] = collectives.spill_to_q_host(W_c, delete=False)
                            _delete_if_live(w0_scr_2d)
                        _v_bare_q = bare_static_reader_box[0](q)
                        try:
                            W_c = _add_delta_v_high_program(mesh_xy)(W_c, _v_bare_q, V_scr_q)
                        finally:
                            _delete_if_live(_v_bare_q)
                            del _v_bare_q
                    W_c = checks.project_and_measure_cov(q, W_c)
                    if q == 0:
                        w0_2d = W_c[0] if ((not split_v_scr and eager_fold_static) or do_sanity) else None
                        if not split_v_scr:
                            _folded_s = (
                                fold_screening_head_role(
                                    iteration_head_response, static_omega_ry, w0_2d,
                                    meta=meta, config=config, mesh=mesh_xy,
                                )
                                if eager_fold_static else None
                            )
                            if _folded_s is not None:
                                folded_head_out["static"] = _folded_s
                            elif direct_w0 is not None or collectives.is_disk_spill(W0_host):
                                W0_gamma_box[0] = collectives.spill_to_q_host(W_c, delete=False)
                        checks.record_herm0(w0_2d)
                        _delete_if_live(w0_2d)
                    checks.record_finite(q, W_c)
                    if do_sanity:
                        if use_ibz_w:
                            mq_full = int(q_neg_full[int(full_rows_s[q])])
                            parent_mq = int(irr_idx_s[mq_full])
                            if parent_mq == q:
                                sym_mq = int(sym_idx_s[mq_full])
                                if sym_mq == 0 and identity_sym0:
                                    w_mq = W_c
                                else:
                                    w_mq = unfold_isdf_operator(
                                        W_c, irr_idx=np.asarray([0], dtype=np.int32),
                                        sym_idx=np.asarray([sym_mq], dtype=np.int32),
                                        sym_perm=sym_perm, L_table=L_table,
                                        q_irr_frac=np.asarray(q_irr_frac, dtype=np.float64)[q:q + 1],
                                        mesh_xy=mesh_xy, n_sym_spatial=int(n_sym_spatial), trs_rule="conj",
                                    )
                                conj_dev_list.append(_q_conj_pair_stats_1q(W_c, w_mq))
                                if w_mq is not W_c:
                                    _delete_if_live(w_mq)
                            else:
                                deferred_conj_qs.append(q)
                        elif int(q_neg_full[q]) == q:
                            conj_dev_list.append(_q_conj_pair_stats_1q(W_c, W_c))
                        else:
                            deferred_conj_qs.append(q)
                    return W_c

                _route_notes = ([*(["disk_v"] if disk_v is not None else []),
                                 *(["direct_w0"] if direct_w0 is not None else [])])
                _route_suffix = f", {'+'.join(_route_notes)}" if _route_notes else ""
                _progress_title = (
                    "static Dyson W(0) (1-q disk-V + direct W0)" if (disk_v is not None and direct_w0 is not None) else
                    "static Dyson W(0) (1-q direct W0)" if direct_w0 is not None else
                    "static Dyson W(0) (1-q disk-V)" if disk_v is not None else
                    "static Dyson W(0) (1-q host-staged)"
                )
                with timing.section(
                    "W.exec", announce=True,
                    label=(f"{_w} Dyson solve T2 1-q host-staged ({nq_solve} q, mu={_mu}, "
                           f"{'IBZ wedge' if use_ibz_w else 'full BZ'}{_route_suffix})"),
                ):
                    with ScreeningSlabSession(mesh_xy, force_posix_io=_force_posix_io) as _sess:
                        _w0_writer, _v_pf, _v_pf_avail = _sess.open_static_direct_w0_and_v(
                            direct_w0, disk_v_dyson,
                            chi0_shape=tuple(int(s) for s in chi0_host.shape),
                            mu_logical=int(meta.n_rmu),
                            host_avail_bytes=_static_host_avail,
                        )
                        _v_slice_fn = _sess.open_v_reader_for_bound(
                            bound_dyson, v_op_dyson, disk_v_dyson,
                            nq=nq_solve, on_wedge=use_ibz_w, host_avail_bytes=_v_pf_avail,
                            prefetch_next=True, existing_pf=_v_pf,
                            always_return_fn=False,
                            force_q_store_fn=bool(
                                direct_w0 is not None and direct_w0.use_posix_pwrite and bound_dyson.spill is not None
                            ),
                        )
                        if split_v_scr:
                            bare_static_reader_box[0] = _sess.open_v_reader_for_bound(
                                bound_bare, V_op_host, disk_v,
                                nq=nq_solve, on_wedge=use_ibz_w, host_avail_bytes=_v_pf_avail,
                                prefetch_next=False, always_return_fn=True,
                            )
                        _sh_s = tuple(int(s) for s in chi0_host.shape)
                        _qm_s = (
                            16.0 * float(_sh_s[0]) * float(_sh_s[1]) * float(_sh_s[2]) / float(max(1, int(mesh_xy.size)))
                            if len(_sh_s) == 3 else 0.0
                        )
                        _m_s = _qm_s / float(max(1, _sh_s[0])) if len(_sh_s) == 3 else 0.0
                        _static_est_f = (
                            float(host_plan.dyson_t2_bytes)
                            if (host_plan is not None and float(host_plan.dyson_t2_bytes) > 0.0)
                            else (4.0 * _m_s + _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, sym=sym))
                        )
                        with vacate_psi_faces_for_class2(
                            wfns, mesh_xy,
                            estimated_peak_with_f=_static_est_f,
                            budget_bytes=(float(host_plan.budget_bytes) if (host_plan is not None and float(host_plan.budget_bytes) > 0.0) else None),
                            pending_host_growth_bytes=(0.0 if (direct_w0 is not None or collectives.is_disk_spill(W0_host)) else _qm_s),
                            stage_label="static 1-q Dyson W(0)",
                            stage_plan=_static_stage_plan,
                        ):
                            solve_w(
                                None if (_v_slice_fn is not None) else bound_dyson.spill,
                                chi0_host, meta, mesh_xy,
                                v_slice_fn=_v_slice_fn,
                                on_q_solved=_on_static_q,
                                pass_v_to_callback=split_v_scr,
                                out_host=W0_host,
                                release_chi=True, write_output=True, host_staged_tier=2,
                                async_writer=_w0_writer,
                                progress_title=_progress_title,
                            )
                    _w0_close_extra = _sess.w0_close_extra_s
                if collectives.is_disk_spill(W0_host):
                    W0_host.flush(agree=True)

                (_conj_s_host,) = checks.sync_and_report(
                    conj_dev_list, print_fn=print_fn, trs_allowed=True,
                    cov_timing_section=("W.wedge_tables" if use_ibz_w else None),
                )
                if lr is not None:
                    with timing.section("W.lr_channels"):
                        lr_channels.finish_from_fchiw(lr, fchiw_slices)
                        _delete_if_live(*fchiw_slices)
                        fchiw_slices.clear()
                W0_op_host = (
                    QirrOperator(values=W0_host, trs_rule="conj", **tables)
                    if use_ibz_w else QirrOperator.whole_zone(W0_host)
                )
                with timing.section("W.gate"):
                    if do_sanity:
                        dev = scale = 0.0
                        for st in _conj_s_host:
                            st_arr = np.asarray(st, dtype=np.float64)
                            dev = float(np.maximum(dev, float(st_arr[0])))
                            scale = float(np.maximum(scale, float(st_arr[1])))
                        if deferred_conj_qs:
                            if direct_w0 is not None:
                                dev_rem, scale_rem = fetch_w0_disk_conj_stats(
                                    direct_w0, W0_host, W0_op_host,
                                    meta=meta, mesh_xy=mesh_xy, deferred_conj_qs=deferred_conj_qs,
                                )
                            else:
                                _w0_is_disk = collectives.is_disk_spill(W0_host)
                                dev_rem, scale_rem = _q_conjugate_pair_stats_host_staged(
                                    W0_host, W0_op_host, tuple(meta.kgrid), mesh_xy,
                                    q_indices=deferred_conj_qs,
                                    fetch_row_fn=(
                                        (lambda idx: collectives.slice_host_spill(W0_host, int(idx), int(idx) + 1, agree=True))
                                        if _w0_is_disk else None
                                    ),
                                )
                            dev = float(np.maximum(dev, dev_rem))
                            scale = float(np.maximum(scale, scale_rem))
                        sanity.report_q_conjugate_residual(
                            f"{_w}[all q]", dev, scale, rtol=1e-5, print_fn=print_fn,
                        )
            except BaseException:
                _release_spills(chi0_host, W0_host, W0_gamma_box[0])
                _delete_if_live(*fchiw_slices)
                fchiw_slices.clear()
                raise

            if folded_head_out is not None and "static" in folded_head_out:
                W0_gamma = None
            elif direct_w0 is not None or collectives.is_disk_spill(W0_host):
                W0_gamma = W0_gamma_box[0]
            else:
                W0_gamma = (
                    collectives.view_q_spill_rows(W0_host, [0])
                    if (collectives.is_q_spill(W0_host) and not W0_host.is_deleted())
                    else None
                )

            if use_ibz_w:
                from .restart_q_storage import deposit_pre_unfold
                deposit_pre_unfold(
                    "W0_qmunu", W0_host, n_rmu_logical=int(meta.n_rmu),
                    q_irr_frac=tables["q_irr_frac"], irr_idx_q=tables["irr_idx"],
                    sym_idx_q=tables["sym_idx"], sym_perm=tables["sym_perm"],
                    L_table=tables["L_table"], n_sym_spatial=tables["n_sym_spatial"],
                    mu_basis=getattr(meta, "mu_basis", None),
                )
            if direct_w0 is not None and direct_w0_state is not None:
                direct_w0_state["spec"] = direct_w0
                if _w0_writer is not None:
                    direct_w0_state["elapsed_s"] = float(_w0_writer.elapsed_s) + float(_w0_close_extra)

    release_la_workspace(mesh_xy)
    return W0_op_host, W0_gamma


def compute_screening_host_staged(
    wfns,
    V_q,
    requests: list[ScreeningRequest],
    *,
    quad,
    e_ref: float,
    sym,
    centroid_indices,
    config,
    meta,
    mesh_xy,
    host_plan: ScreeningHostStagingPlan,
    release_v: bool = False,
    release_w0: bool = False,
    allow_direct_w0: bool | None = None,
    tensors_filename: str | None = None,
    run_dir: str | None = None,
    print_fn: Callable = print,
    iteration_head_response=None,
    occupation_state=None,
    _coarsen_extreme_tails: bool | None = None,
    _force_posix_io: bool | None = None,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    wfn=None,
    V_q_scr=None,
) -> dict:
    """Automatic host-staged screening + 1-q Dyson + fused 1-q GN/HL-PPM fit."""
    from common import sanity
    from common.gpu_utils import record_host_hold
    from common.units import RYD_TO_EV
    from distrib_la import mesh_platform
    from ffi import _services
    _services.ensure_on_path()
    from file_io.commit_state import agreed_path_exists
    from file_io.restart_bundle import is_disk_v_source
    from symmetry_maps import QirrOperator, q_negation_index
    from .gw_init_vcoul import resolve_screened_coulomb
    from .gw_output import restart_tensor_writes_enabled
    from .minimax_screening import (
        GN_PPM_EXTREME_TAIL_DIVISOR,
        _accumulate_hist16_int64,
        _extract_local_hist16_host,
        _gn_ppm_fit_1q_from_w,
        _scale_hist16_int64,
        finalize_host_staged_gn_ppm_fit,
    )
    from .ppm_pipeline import release_la_workspace
    from .ppm_sigma import PPMBuildResult
    from .production_report import log_stage_row
    from .qsgw_head import (
        can_eagerly_fold_screening_head,
        fold_screening_head_role,
        static_fermi_surface_swap,
    )
    from .v_q_g_flat import q_wedge
    from .w_isdf import solve_w

    if not requests:
        return {}

    try:
        from distrib_la import Plan
        Plan.record_routing_decision(
            stage="gw_jax.screening", op="host_staged_screening",
            shape=f"{getattr(getattr(V_q, 'values', V_q), 'shape', ())}",
            workspace_bytes=int(host_plan.staged_peak_bytes),
            room_bytes=int(host_plan.budget_bytes),
            route=f"host-staged-T{host_plan.dyson_tier}",
            reason=host_plan.reason, platform=mesh_platform(mesh_xy),
        )
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        log.debug("  [screening] record_routing_decision skipped: %s", exc)
    record_host_hold("screening.host_staged", float(host_plan.host_bytes))
    log.info(
        f"  screening host-staged route: Tier {host_plan.dyson_tier} Dyson "
        f"({host_plan.reason}; est peak {host_plan.staged_peak_bytes / 1e9:.2f} GB "
        f"vs resident {host_plan.resident_peak_bytes / 1e9:.2f} GB)"
    )

    V_q_scr_eff, split_v_scr = resolve_screened_coulomb(
        V_q, V_q_scr=V_q_scr, config=config, meta=meta,
        tensors_filename=tensors_filename, mesh_xy=mesh_xy,
    )
    V_op_in = QirrOperator.of(V_q)
    _v_shape_in = tuple(int(s) for s in V_op_in.values.shape)
    _qm_live = (
        16.0 * float(_v_shape_in[0]) * float(_v_shape_in[1]) * float(_v_shape_in[2]) / float(max(1, int(mesh_xy.size)))
        if len(_v_shape_in) == 3 else 0.0
    )
    _m_live = _qm_live / float(max(1, int(_v_shape_in[0]))) if len(_v_shape_in) == 3 else 0.0

    V_op_host, disk_v, _owns_v_op_host = _stage_v_host_operator(
        V_op_in, ds_name="V_qmunu", can_release=bool(release_v),
        host_plan=host_plan, config=config, meta=meta, mesh_xy=mesh_xy, tensors_filename=tensors_filename,
    )
    if split_v_scr:
        V_op_scr_host, disk_v_scr, _owns_v_op_scr_host = _stage_v_host_operator(
            QirrOperator.of(V_q_scr_eff), ds_name="V_qmunu_scr", can_release=bool(release_v),
            host_plan=host_plan, config=config, meta=meta, mesh_xy=mesh_xy, tensors_filename=tensors_filename,
        )
    else:
        V_op_scr_host, disk_v_scr, _owns_v_op_scr_host = V_op_host, disk_v, False

    static_req = next((r for r in requests if r.role == "static"), None)
    probe_req = next((r for r in requests if r.role == "probe"), None)
    use_disk_poles = bool(probe_req is not None and getattr(host_plan, "disk_backed_poles", False))
    use_disk_chi0 = bool(getattr(host_plan, "disk_backed_chi0", False))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))
    chi0_disk_spill = None
    if use_disk_chi0:
        _chi0_dir = collectives.resolve_scratch_dir(
            os.path.join(os.path.abspath(str(run_dir)), "tmp") if run_dir else None,
            os.path.dirname(os.path.abspath(str(tensors_filename))) if tensors_filename else None,
            fallback=os.path.join(os.getcwd(), "tmp"),
            prefer_non_dvs=True,
        )
        chi0_disk_spill = collectives.allocate_q_disk_spill(
            (max(1, int(_v_shape_in[0])), int(_v_shape_in[1]), int(_v_shape_in[2])),
            np.complex128, nat, scratch_dir=_chi0_dir, tag="chi0",
        )

    def _cleanup_v_w0_gamma(w0_op, g_rows):
        if _owns_v_op_host:
            _release_spills(V_op_host.values)
        if _owns_v_op_scr_host:
            _release_spills(V_op_scr_host.values)
        if w0_op is not None:
            _release_spills(w0_op.values)
        _release_spills(*g_rows.values())
        g_rows.clear()

    try:
        _tensors_exist_live = agreed_path_exists(tensors_filename, mesh=mesh_xy) if tensors_filename is not None else False
        _eff_allow_direct_w0 = (probe_req is not None) if allow_direct_w0 is None else bool(allow_direct_w0)
        _want_direct_w0 = (
            static_req is not None and _eff_allow_direct_w0 and bool(host_plan.disk_backed_w0)
            and tensors_filename is not None and _tensors_exist_live
            and restart_tensor_writes_enabled(config, tensors_filename)
        )
        _disk_notes = [
            lbl for flag, lbl in (
                (disk_v is not None, "disk-V"), (_want_direct_w0, "direct-W0"),
                (use_disk_poles, "disk-poles"), (use_disk_chi0, "disk-chi0"),
            ) if flag
        ]
        _hs_dyson = _dyson_la_route_label(
            "auto", meta, int(_v_shape_in[0]), mesh_xy, host_staged_tier=int(host_plan.dyson_tier),
        )
        log_stage_row("screening route", f"1-q {'+'.join(_disk_notes) if _disk_notes else 'host-staged'} · Dyson {_hs_dyson}")

        W_by_role: dict = {"_host_staging_plan": host_plan, "_host_staged_plan": host_plan}
        for flag, key in (
            (disk_v is not None, "_v_disk_backed"),
            (use_disk_poles, "_poles_disk_backed"),
            (use_disk_chi0, "_chi0_disk_backed"),
        ):
            if flag:
                W_by_role[key] = True
        gamma_rows: dict = {}
        folded_head_terms: dict = {}

        _entry_stage_plan_box: list[_stage_plan_mod.StagePlan | None] = [stage_plan]

        def _get_entry_stage_plan() -> _stage_plan_mod.StagePlan:
            if _entry_stage_plan_box[0] is None:
                _entry_stage_plan_box[0] = _stage_plan_mod.ensure_stage_plan(
                    "screening.host_staged", entry_room_override=0,
                )
            return _entry_stage_plan_box[0]

        if _entry_stage_plan_box[0] is None and (
            _want_direct_w0 or disk_v is not None or disk_v_scr is not None
            or (use_disk_poles and _force_posix_io is not False)
            or str(mesh_platform(mesh_xy)).upper() != "CPU"
        ):
            _get_entry_stage_plan()

        # Step 1: Static role
        direct_w0_state: dict = {}
        W0_op_host = None
        try:
            if static_req is not None:
                W0_op_host, W0_gamma = _compute_static_w_host_staged(
                    wfns, V_op_host, quad, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
                    config=config, meta=meta, mesh_xy=mesh_xy, disk_v=disk_v,
                    V_op_scr_host=(V_op_scr_host if split_v_scr else None),
                    disk_v_scr=(disk_v_scr if split_v_scr else None),
                    direct_w0_path=(tensors_filename if _want_direct_w0 else None),
                    tensors_filename=tensors_filename, run_dir=run_dir, host_plan=host_plan,
                    direct_w0_state=direct_w0_state, iteration_head_response=iteration_head_response,
                    static_omega_ry=static_req.omega_ry, folded_head_out=folded_head_terms,
                    fermi_surface_swap=static_fermi_surface_swap(
                        iteration_head_response, wfns, occupation_state, meta=meta, mesh=mesh_xy,
                    ),
                    occupation_state=occupation_state, chi0_disk_spill=chi0_disk_spill,
                    stage_plan=_entry_stage_plan_box[0], _force_posix_io=_force_posix_io,
                    print_fn=print_fn, wfn=wfn,
                )
                W_by_role["static"] = W0_op_host
                if W0_gamma is not None:
                    gamma_rows["static"] = W0_gamma
        except BaseException:
            _cleanup_v_w0_gamma(W0_op_host, gamma_rows)
            if chi0_disk_spill is not None:
                chi0_disk_spill.close(suppress_error=True, agree=False)
            raise

        if probe_req is None:
            if _owns_v_op_host:
                _release_spills(V_op_host.values)
            if _owns_v_op_scr_host:
                _release_spills(V_op_scr_host.values)
            if chi0_disk_spill is not None:
                chi0_disk_spill.close(suppress_error=True, agree=False)
            _direct_spec_static = direct_w0_state.get("spec")
            if _direct_spec_static is not None and static_req is not None:
                W_by_role["_w0_flushed_to_disk"] = True
                W_by_role["_w0_direct_streamed"] = True
                if "elapsed_s" in direct_w0_state:
                    W_by_role["_w0_direct_elapsed_s"] = float(direct_w0_state["elapsed_s"])
            if _qm_live > 0.0:
                _v_is_disk_static = bool(
                    disk_v is not None
                    or (V_op_host is not None and collectives.is_disk_spill(V_op_host.values))
                )
                _w0_is_disk_static = bool(
                    _direct_spec_static is not None
                    or (W0_op_host is not None and collectives.is_disk_spill(W0_op_host.values))
                )
                record_host_hold(
                    "screening.host_staged",
                    _screening_host_bytes(
                        _qm_live, is_ppm=False, trs_allowed=(_trs_verdict(sym) is not False),
                        disk_backed_v=_v_is_disk_static, disk_backed_w0=_w0_is_disk_static,
                        m_bytes=_m_live, release_v=bool(release_v), release_w0=bool(release_w0),
                        eager_head_fold=bool(folded_head_terms),
                    ),
                )
            if folded_head_terms:
                W_by_role["_folded_head_terms"] = folded_head_terms
            W_by_role["_gamma_rows"] = gamma_rows
            return W_by_role

        # Optional disk-backed W0 flush fallback when direct streaming did not apply.
        disk_w0_active = False
        disk_w0_path = disk_w0_basis = disk_w0_n_can = None
        _direct_spec = direct_w0_state.get("spec")
        if _direct_spec is not None and static_req is not None:
            disk_w0_active = True
            disk_w0_path, disk_w0_basis, disk_w0_n_can = _direct_spec.path, _direct_spec.basis, _direct_spec.n_can
            W_by_role["_w0_flushed_to_disk"] = True
            W_by_role["_w0_direct_streamed"] = True
            if "elapsed_s" in direct_w0_state:
                W_by_role["_w0_direct_elapsed_s"] = float(direct_w0_state["elapsed_s"])
        elif host_plan.disk_backed_w0 and tensors_filename is not None and _tensors_exist_live and static_req is not None:
            from .gw_output import _stream_write_w0_slab
            from .restart_q_storage import resolve_restart_q_storage_for_run
            if restart_tensor_writes_enabled(config, tensors_filename):
                _qirr_res = resolve_restart_q_storage_for_run(
                    config, sym=sym, centroid_indices=centroid_indices,
                    lattice=None if centroid_indices is None else meta.mu_basis.lattice,
                    print_fn=print_fn, context="W0 early disk-backed flush",
                )
                if _qirr_res.store_wedge or W0_op_host.is_whole_zone():
                    disk_w0_basis = getattr(meta, "mu_basis", None)
                    if disk_w0_basis is not None and disk_w0_basis.is_identity:
                        disk_w0_basis = None
                    with timing.section("gw_jax.persist_w0"):
                        _stream_write_w0_slab(
                            tensors_filename, W0_op_host.values, n_rmu_logical=int(meta.n_rmu),
                            mesh=mesh_xy, mu_basis=disk_w0_basis, qirr=None, name="W0_qmunu",
                        )
                    collectives.release_host_spill(W0_op_host.values)
                    disk_w0_active = True
                    disk_w0_path = tensors_filename
                    disk_w0_n_can = int(disk_w0_basis.n_canonical) if disk_w0_basis is not None else int(W0_op_host.values.shape[1])
                    W_by_role["_w0_flushed_to_disk"] = True

        # Step 2: Probe role + fused 1-q Dyson + 1-q raw GN/HL-PPM fit
        trs_allowed = _trs_verdict(sym)
        _tr_odd = trs_allowed is False
        quad_used, on_imag, on_real = _build_probe_quadrature(
            probe_req, quad, config, tr_odd=_tr_odd, print_fn=print_fn,
            caller="compute_screening_host_staged",
        )
        ordered, is_hl = bool(_tr_odd and on_imag), bool(on_real)
        model_label = "HL-PPM" if is_hl else "GN-PPM"
        eager_fold_probe = bool(can_eagerly_fold_screening_head(iteration_head_response, config))
        _v_is_disk = bool(
            disk_v is not None
            or (V_op_host is not None and collectives.is_disk_spill(V_op_host.values))
        )
        _w0_is_disk = bool(
            disk_w0_active
            or (W0_op_host is not None and collectives.is_disk_spill(W0_op_host.values))
        )
        if _qm_live > 0.0:
            _qm_hold_probe = max(_qm_live, float(int(meta.nk_tot)) * _m_live) if is_hl else _qm_live
            record_host_hold(
                "screening.host_staged",
                _screening_host_bytes(
                    _qm_hold_probe, is_ppm=True, trs_allowed=(trs_allowed is not False),
                    disk_backed_v=_v_is_disk, disk_backed_w0=_w0_is_disk,
                    m_bytes=_m_live, release_v=bool(release_v), release_w0=bool(release_w0),
                    eager_head_fold=eager_fold_probe, disk_backed_poles=use_disk_poles,
                    disk_backed_chi0=use_disk_chi0,
                ),
            )

        wedge_probe = None if is_hl else q_wedge(
            sym=sym, centroid_indices=centroid_indices, meta=meta,
            context="W[probe] Dyson solve q-grid reduction (host-staged)",
        )
        use_ibz_probe = wedge_probe is not None
        nq_probe = int(np.asarray(sym.q_irr_full_idx).shape[0]) if use_ibz_probe else int(meta.nk_tot)
        q_sel_probe = sym.q_irr_full_idx if use_ibz_probe else None
        _mu, _w = int(meta.n_rmu), "W[probe]"
        rep0 = NamedSharding(mesh_xy, P())

        with timing.section("gw_jax.chi0_W_probe"):
            with jax_profile.trace_section("chi0_W_probe"):
                try:
                    if chi0_disk_spill is not None:
                        _pr_mu = int(V_op_host.values.shape[1])
                        chi0_disk_spill.reset_for_reuse((nq_probe, _pr_mu, _pr_mu), np.complex128, nat)
                    chi0_probe, _ = _build_chi0_for_role(
                        wfns, quad_used, e_ref=e_ref, sym=sym, config=config, meta=meta, mesh_xy=mesh_xy,
                        role="probe", use_ibz_w=use_ibz_probe, nq_solve=nq_probe, q_sel=q_sel_probe,
                        ordered_orientations=ordered, return_host_spill=True, out_spill=chi0_disk_spill,
                    )
                except BaseException:
                    if chi0_disk_spill is not None:
                        chi0_disk_spill.close(suppress_error=True, agree=False)
                    raise

                on_wedge_fit = (not is_hl) and use_ibz_probe and (not W0_op_host.is_whole_zone())
                probe_shape = tuple(int(s) for s in chi0_probe.shape)
                if is_hl and not use_disk_poles:
                    from .mpa.poles import disk_poles_policy
                    _dp_hl = disk_poles_policy()
                    _tp_hl = collectives.tier_pin_policy()
                    if _dp_hl == "on":
                        use_disk_poles = True
                    elif _dp_hl != "off" and _tp_hl not in ("gpu", "host") and str(mesh_platform(mesh_xy)).upper() != "CPU":
                        _hl_pole_need = (2.5625 if ordered else 1.5625) * float(probe_shape[0]) * _m_live
                        _hl_hcap = float(_get_entry_stage_plan().host_budget_bytes)
                        _hl_over = bool(_hl_hcap > 0.0 and _hl_pole_need > _hl_hcap)
                        if collectives.process_count() > 1:
                            _hl_over = bool(np.any(np.asarray(
                                collectives.all_gather_processes(np.asarray(int(_hl_over), dtype=np.int8))
                            )))
                        if _hl_over:
                            use_disk_poles = True
                    if use_disk_poles:
                        W_by_role["_poles_disk_backed"] = True
                Omega_host = B_host = valid_host = a_odd_host = None
                disk_pole_store = chi_probe_in = None
                W_probe_gamma_box: list = [None]
                hist16_acc_box: list = [None]
                try:
                    if use_disk_poles:
                        from .mpa.poles import (
                            DiskPoleStore,
                            finalize_disk_gn_ppm_fit,
                            make_disk_pole_scratch_path,
                        )
                        _pole_dir = collectives.resolve_scratch_dir(
                            os.path.join(os.path.abspath(str(run_dir)), "tmp") if run_dir else None,
                            os.path.dirname(os.path.abspath(str(tensors_filename))) if tensors_filename else None,
                            fallback=os.path.join(os.getcwd(), "tmp"),
                            prefer_non_dvs=True,
                        )
                        _elems_pole = int(probe_shape[0]) * int(probe_shape[1]) * int(probe_shape[2])
                        _pole_path = make_disk_pole_scratch_path(
                            _pole_dir, tag=("hl_ppm" if is_hl else "gn_ppm"),
                            expected_bytes=_elems_pole * (8 + 16 * (2 if ordered else 1) + 1),
                        )
                        disk_pole_store = DiskPoleStore(
                            _pole_path, n_p=1, n_q=int(probe_shape[0]), n_mu_pad=int(probe_shape[1]),
                            mesh_xy=mesh_xy, omega_dtype=np.float64, ordered=bool(ordered),
                            has_valid=True, owned=True,
                            use_posix=(None if _force_posix_io is None else bool(_force_posix_io)),
                            host_avail_bytes=(
                                float(_get_entry_stage_plan().host_budget_bytes) if _force_posix_io is not False else None
                            ),
                        )
                        disk_pole_store.open_write()
                        _pole_io_tag = "async POSIX pwrite" if disk_pole_store.posix_write_active else "SlabIO"
                        log.info(
                            f"  [screening disk_backed_poles] streaming {model_label} poles directly to "
                            f"{os.path.basename(_pole_path)} via {_pole_io_tag} (0 B pole Host RAM; "
                            f"{disk_pole_store.expected_bytes / 1e9:.2f} GB global)"
                        )
                    else:
                        Omega_host = collectives.allocate_q_host_spill(probe_shape, np.float64, nat, preallocate=True)
                        B_host = collectives.allocate_q_host_spill(probe_shape, np.complex128, nat, preallocate=True)
                        valid_host = collectives.allocate_q_host_spill(probe_shape, bool, nat, preallocate=True)
                        a_odd_host = (
                            collectives.allocate_q_host_spill(probe_shape, np.complex128, nat, preallocate=True)
                            if ordered else None
                        )

                    z_probe = complex(probe_req.omega_ry)
                    fallback_omega = float(config.ppm.fallback_omega)
                    z_j = collectives.device_put_process_local(np.complex128(z_probe), rep0)
                    fb_j = collectives.device_put_process_local(np.float64(fallback_omega), rep0)
                    mu_mask_raw = getattr(meta, "mu_active_mask", None)
                    mu_mask_dev = (
                        None if mu_mask_raw is None
                        else collectives.device_put_process_local(np.asarray(mu_mask_raw, dtype=bool), rep0)
                    )
                    stars_np = np.asarray(W0_op_host.star_sizes(), dtype=np.int64) if on_wedge_fit else np.ones(nq_probe, dtype=np.int64)
                    stars_dev_list = [
                        collectives.device_put_process_local_cached(np.asarray([stars_np[i]], dtype=np.int64), rep0)
                        for i in range(nq_probe)
                    ]

                    v_op_probe = V_op_scr_host if split_v_scr else V_op_host
                    disk_v_probe = disk_v_scr if split_v_scr else disk_v
                    wp_full_rows = wedge_probe[0]["full_rows"] if use_ibz_probe else None
                    bound_probe_v = _bind_v_rows_to_domain(
                        v_op_probe, disk_v_probe, use_ibz=use_ibz_probe, wedge_full_rows=wp_full_rows,
                        nq_target=nq_probe, allow_unfold=True,
                        label_v="V_q", context="Host-staged probe Dyson",
                    )
                    V_probe_spill = bound_probe_v.spill
                    _v_lazy_probe = bound_probe_v.is_lazy
                    can_release_v_per_q = bool(
                        release_v and disk_v_probe is None and not _v_lazy_probe
                        and (V_probe_spill is v_op_probe.values)
                        and (on_wedge_fit or v_op_probe.is_whole_zone())
                        and int(v_op_probe.values.shape[0]) == nq_probe
                    )
                    can_release_w0_per_q = bool(
                        release_w0 and not disk_w0_active
                        and (on_wedge_fit or W0_op_host.is_whole_zone())
                        and int(W0_op_host.values.shape[0]) == nq_probe
                    )
                    prefetch_w0 = (not disk_w0_active) and (on_wedge_fit or W0_op_host.is_whole_zone())

                    t_fit_start = _t.perf_counter()
                    n_good_tot = n_modes_tot = anti_num_max = anti_den_max = 0.0
                    omega_min_raw, omega_max_raw, pair_rel_min = float("inf"), float("-inf"), float("inf")
                    fit_scalars_dev: list = []
                    anti_stats_dev: list = []
                    want_hist16_gpu = (not is_hl) if _coarsen_extreme_tails is None else bool(_coarsen_extreme_tails)
                    hist16_loc_host: np.ndarray | None = None
                    do_sanity_probe = sanity.sanity_enabled()
                    probe_checks = _Deferred1QChecks(
                        wedge_probe, sym, label=_w, active_cov=(use_ibz_probe and not ordered),
                        do_sanity=do_sanity_probe,
                    )
                    w0_reader_box: list = [None]
                    v_probe_reader_box: list = [None]
                    bare_probe_reader_box: list = [None]
                    probe_writer_box: list = [None]

                    def _on_probe_q(q: int, W_probe_q: jax.Array, V_passed: jax.Array | None = None):
                        W0_q = None
                        V_c = V_passed
                        o_q = b_q = g_q = anti_q = None
                        try:
                            W_probe_q = probe_checks.project_and_measure_cov(q, W_probe_q)
                            if q == 0:
                                w0_2d = W_probe_q[0] if ((on_imag and do_sanity_probe) or eager_fold_probe) else None
                                if on_imag:
                                    probe_checks.record_herm0(w0_2d)
                                _folded_p = (
                                    fold_screening_head_role(
                                        iteration_head_response, z_probe, w0_2d,
                                        meta=meta, config=config, mesh=mesh_xy,
                                    )
                                    if eager_fold_probe else None
                                )
                                _delete_if_live(w0_2d)
                                if _folded_p is not None:
                                    folded_head_terms["probe"] = _folded_p
                                else:
                                    W_probe_gamma_box[0] = collectives.spill_to_q_host(W_probe_q, delete=False)

                            # Start async H2D for W0_q and V_c AFTER cov/projection/q==0 spill (<= 3M peak).
                            if prefetch_w0:
                                W0_q = (
                                    collectives.slice_host_spill(W0_op_host.values, q, q + 1, agree=True)
                                    if collectives.is_disk_spill(W0_op_host.values)
                                    else collectives.slice_host_spill(W0_op_host.values, q, q + 1)
                                )
                                if q + 1 < nq_probe and hasattr(W0_op_host.values, "prefetch"):
                                    W0_op_host.values.prefetch(q + 1)
                            if V_c is None and V_probe_spill is not None:
                                V_c = (
                                    collectives.slice_host_spill(V_probe_spill, q, q + 1, agree=True)
                                    if collectives.is_disk_spill(V_probe_spill)
                                    else collectives.slice_host_spill(V_probe_spill, q, q + 1)
                                )
                                if q + 1 < nq_probe and hasattr(V_probe_spill, "prefetch"):
                                    V_probe_spill.prefetch(q + 1)
                            probe_checks.record_finite(q, W_probe_q)

                            with timing.section("gn_ppm.fit"):
                                if ordered:
                                    anti_stats_dev.append(_probe_antihermitian_1q_stats(W_probe_q))
                                if W0_q is None:
                                    W0_q = w0_reader_box[0](q)
                                if V_c is None:
                                    V_c = v_probe_reader_box[0](q)
                                if split_v_scr:
                                    V_bare_p = bare_probe_reader_box[0](q)
                                    try:
                                        W0_q = _sub_delta_v_high_program(mesh_xy)(W0_q, V_bare_p, V_c)
                                    finally:
                                        _delete_if_live(V_bare_p)
                                        del V_bare_p
                                with timing.section("gn_ppm.fit.1q_kernel"):
                                    if want_hist16_gpu:
                                        (o_q, b_q, g_q, anti_q, ng_q, nm_q,
                                         omin_q, omax_q, rmin_q, hist16_q) = _gn_ppm_fit_1q_from_w(
                                            W0_q, W_probe_q, V_c, z_j, fb_j, mu_mask_dev, stars_dev_list[q],
                                            n_log=int(meta.n_rmu), ordered=ordered, xy_mesh=mesh_xy,
                                            return_hist16=True,
                                        )
                                        try:
                                            hist16_acc_box[0] = (
                                                _scale_hist16_int64(hist16_q, stars_dev_list[q])
                                                if hist16_acc_box[0] is None
                                                else _accumulate_hist16_int64(hist16_acc_box[0], hist16_q, stars_dev_list[q])
                                            )
                                        finally:
                                            _delete_if_live(hist16_q)
                                    else:
                                        (o_q, b_q, g_q, anti_q, ng_q, nm_q,
                                         omin_q, omax_q, rmin_q) = _gn_ppm_fit_1q_from_w(
                                            W0_q, W_probe_q, V_c, z_j, fb_j, mu_mask_dev, stars_dev_list[q],
                                            n_log=int(meta.n_rmu), ordered=ordered, xy_mesh=mesh_xy,
                                        )
                                _delete_if_live(W0_q, V_c)
                                W0_q = V_c = None

                                if can_release_v_per_q:
                                    collectives.release_q_slice(v_op_probe.values, q, q + 1)
                                if can_release_w0_per_q:
                                    collectives.release_q_slice(W0_op_host.values, q, q + 1)
                                fit_scalars_dev.append((ng_q, nm_q, omin_q, omax_q, rmin_q))

                                with timing.section("gn_ppm.fit.1q_d2h"):
                                    if disk_pole_store is not None:
                                        disk_pole_store.write_1q(
                                            q, o_q, b_q, g_q, (anti_q if ordered else None), delete=True,
                                        )
                                    else:
                                        _submit_probe_1q_pole_writes(
                                            probe_writer_box[0], q,
                                            Omega_host=Omega_host, B_host=B_host, valid_host=valid_host,
                                            a_odd_host=a_odd_host, o_q=o_q, b_q=b_q, g_q=g_q,
                                            anti_q=anti_q, ordered=ordered,
                                        )
                                    o_q = b_q = g_q = anti_q = None
                        except BaseException:
                            _delete_if_live(W0_q, V_c, o_q, b_q, g_q, anti_q)
                            raise
                        return None

                    chi_probe_in = _spill_chi0_to_host(chi0_probe, chi0_disk_spill, nat)
                    chi0_probe = None

                    probe_progress_title = (
                        f"probe Dyson + {model_label} fit (1-q disk-poles)"
                        if use_disk_poles else
                        f"probe Dyson + {model_label} fit (1-q host-staged)"
                    )
                    with ScreeningSlabSession(mesh_xy, force_posix_io=_force_posix_io) as _psess:
                        _probe_host_avail = (
                            float(_get_entry_stage_plan().host_budget_bytes)
                            if ((disk_w0_active or disk_v_probe is not None or (split_v_scr and disk_v is not None))
                                and _force_posix_io is not False)
                            else None
                        )
                        _w0_need_unfold = (not on_wedge_fit) and (not W0_op_host.is_whole_zone())
                        _w0_pf = None
                        if disk_w0_active:
                            _w0_pf = _psess.open_prefetch(
                                disk_w0_path, "W0_qmunu",
                                n_can=disk_w0_n_can, dtype=np.complex128, host_avail_bytes=_probe_host_avail,
                            )
                            _w0_row_fn = (
                                (lambda q_i: int(W0_op_host.irr_idx[int(q_i)])) if _w0_need_unfold else (lambda q_i: int(q_i))
                            )
                            w0_reader_box[0] = Prefetched1QSlabReader(
                                _w0_pf, n_can=disk_w0_n_can, mu_logical=int(meta.n_rmu),
                                row_fn=_w0_row_fn, nq=nq_probe, prefetch_next=True,
                                basis=disk_w0_basis, unfold_op=(W0_op_host if _w0_need_unfold else None),
                                unfold_parent_fn=_w0_row_fn, mesh_xy=mesh_xy,
                            )
                            if _w0_pf.is_contig:
                                log.info(
                                    "  [screening disk_backed_w0] async 1-q SlabIO contig prefetch "
                                    f"active for W0_qmunu during {model_label} probe Dyson"
                                )
                        else:
                            w0_reader_box[0] = lambda q_i: _slice_or_unfold_q_host(
                                W0_op_host, int(q_i), on_wedge=on_wedge_fit, mesh_xy=mesh_xy,
                            )

                        _v_pf_avail_p = _probe_host_avail
                        if _v_pf_avail_p is not None and _w0_pf is not None and _w0_pf.is_contig:
                            _v_pf_avail_p = max(0.0, _v_pf_avail_p - _m_live)
                        _hl_v_slice_fn = _psess.open_v_reader_for_bound(
                            bound_probe_v, v_op_probe, disk_v_probe,
                            nq=nq_probe, on_wedge=False, host_avail_bytes=_v_pf_avail_p,
                            prefetch_next=True, always_return_fn=False,
                        )
                        v_probe_reader_box[0] = (
                            _hl_v_slice_fn if _hl_v_slice_fn is not None
                            else (lambda q_i: _slice_or_unfold_q_host(v_op_probe, int(q_i), on_wedge=False, mesh_xy=mesh_xy))
                        )
                        if split_v_scr:
                            bound_bare_p = _bind_v_rows_to_domain(
                                V_op_host, disk_v, use_ibz=use_ibz_probe, wedge_full_rows=wp_full_rows,
                                nq_target=nq_probe, allow_unfold=True,
                                label_v="V_q", context="Host-staged probe Dyson",
                            )
                            bare_probe_reader_box[0] = _psess.open_v_reader_for_bound(
                                bound_bare_p, V_op_host, disk_v,
                                nq=nq_probe, on_wedge=on_wedge_fit, host_avail_bytes=_probe_host_avail,
                                prefetch_next=False, always_return_fn=True,
                            )

                        _probe_writer = (
                            None if use_disk_poles else
                            _psess.stack.enter_context(q_store.AsyncQStoreWriter([
                                q_store.wrap_q_store(s, mesh_xy=mesh_xy)
                                for s in (Omega_host, B_host, valid_host, a_odd_host) if s is not None
                            ]))
                        )
                        probe_writer_box[0] = _probe_writer
                        _probe_bits = [
                            *(["disk_v"] if disk_v_probe is not None else []),
                            *(["disk_poles"] if use_disk_poles else []),
                        ]
                        _probe_suffix = f", {'+'.join(_probe_bits)}" if _probe_bits else ""
                        _probe_label = (
                            f"{_w} fused 1-q Dyson + {model_label} fit (T2, {nq_probe} q, mu={_mu}{_probe_suffix})"
                            if (V_probe_spill is not None or disk_v_probe is not None) else
                            f"{_w} fused 1-q full-BZ Dyson + {model_label} fit ({nq_probe} q, mu={_mu}{_probe_suffix})"
                        )
                        _v_releases_host = bool(
                            can_release_v_per_q and not collectives.is_disk_spill(v_op_probe.values)
                        )
                        _w0_releases_host = bool(can_release_w0_per_q and not _w0_is_disk)
                        _probe_host_growth = (
                            0.0 if use_disk_poles else max(
                                0.0,
                                (1.5625 if ordered else 0.5625) * (float(nq_probe) * _m_live)
                                - (_qm_live if _v_releases_host else 0.0)
                                - (_qm_live if _w0_releases_host else 0.0),
                            )
                        )
                        with timing.section("W.exec", announce=True, label=_probe_label):
                            with vacate_psi_faces_for_class2(
                                wfns, mesh_xy,
                                estimated_peak_with_f=(
                                    float(host_plan.dyson_t2_bytes) if float(host_plan.dyson_t2_bytes) > 0.0
                                    else (5.0 * _m_live + _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, sym=sym))
                                ),
                                budget_bytes=(float(host_plan.budget_bytes) if float(host_plan.budget_bytes) > 0.0 else None),
                                pending_host_growth_bytes=_probe_host_growth,
                                stage_label=f"probe 1-q Dyson {model_label}",
                                stage_plan=_entry_stage_plan_box[0],
                            ):
                                solve_w(
                                    V_probe_spill, chi_probe_in, meta, mesh_xy,
                                    v_slice_fn=_hl_v_slice_fn,
                                    on_q_solved=_on_probe_q,
                                    pass_v_to_callback=bool(_hl_v_slice_fn is not None or split_v_scr),
                                    release_chi=True, write_output=False, host_staged_tier=2,
                                    async_writer=_probe_writer, progress_title=probe_progress_title,
                                )
                        probe_writer_box[0] = None

                    if disk_pole_store is not None:
                        disk_pole_store.finish_writes()
                    if hist16_acc_box[0] is not None:
                        try:
                            hist16_loc_host = _extract_local_hist16_host(hist16_acc_box[0])
                        finally:
                            _delete_if_live(hist16_acc_box[0])
                            hist16_acc_box[0] = None

                    _fit_host, _anti_host = probe_checks.sync_and_report(
                        fit_scalars_dev, anti_stats_dev, print_fn=print_fn, trs_allowed=trs_allowed,
                    )
                    for ng_v, nm_v, omin_v, omax_v, rmin_v in _fit_host:
                        n_good_tot += float(ng_v)
                        n_modes_tot += float(nm_v)
                        omega_min_raw = min(omega_min_raw, float(omin_v))
                        omega_max_raw = max(omega_max_raw, float(omax_v))
                        pair_rel_min = min(pair_rel_min, float(rmin_v))
                    for num_v, den_v in _anti_host:
                        anti_num_max = max(anti_num_max, float(num_v))
                        anti_den_max = max(anti_den_max, float(den_v))
                except BaseException:
                    _delete_if_live(hist16_acc_box[0])
                    hist16_acc_box[0] = None
                    _release_spills(
                        chi_probe_in,
                        (chi0_probe if chi0_probe is not chi_probe_in else None),
                        Omega_host, B_host, valid_host, a_odd_host, W_probe_gamma_box[0],
                    )
                    if disk_pole_store is not None:
                        disk_pole_store.release(unlink=True)
                    if chi0_disk_spill is not None:
                        chi0_disk_spill.close(suppress_error=True, agree=False)
                    _cleanup_v_w0_gamma(W0_op_host, gamma_rows)
                    raise

                if chi0_disk_spill is not None:
                    chi0_disk_spill.close(suppress_error=True, agree=False)
                if split_v_scr:
                    if (release_v or _owns_v_op_scr_host) and not can_release_v_per_q and not _v_lazy_probe:
                        _release_spills(V_op_scr_host.values)
                    if (release_v or _owns_v_op_host) and not is_disk_v_source(V_op_host.values):
                        _release_spills(V_op_host.values)
                elif (release_v or _owns_v_op_host) and not can_release_v_per_q and not _v_lazy_probe:
                    _release_spills(V_op_host.values)
                if release_w0 and not can_release_w0_per_q and not disk_w0_active:
                    _release_spills(W0_op_host.values)
    finally:
        if chi0_disk_spill is not None:
            chi0_disk_spill.close(suppress_error=True, agree=False)

    release_la_workspace(mesh_xy)
    if W_probe_gamma_box[0] is not None:
        gamma_rows["probe"] = W_probe_gamma_box[0]

    # Step 3: Global tail coarsening + 1-q odd residue
    n_valid = int(n_good_tot)
    unfulfilled = 1.0 - (n_good_tot / max(n_modes_tot, 1.0))
    if not n_valid:
        omega_min_raw = omega_max_raw = pair_rel_min = float("nan")
    probe_hermiticity_residual = (anti_num_max / anti_den_max if anti_den_max > 0.0 else 0.0) if ordered else None

    q_wedge_template = dataclasses.replace(W0_op_host, values=None, load=None) if on_wedge_fit else None
    q_partner = W0_op_host.minus_q_partner(meta.kgrid, mesh_xy) if on_wedge_fit else None
    q_partner_table = None
    if on_wedge_fit:
        _qn_w = np.asarray(q_negation_index(tuple(int(v) for v in meta.kgrid)), dtype=np.int64)[
            np.asarray(W0_op_host.full_rows, dtype=np.int64)
        ]
        _p_rows = np.asarray(W0_op_host.irr_idx)[_qn_w].astype(np.int32)
        _p_syms = np.asarray(W0_op_host.sym_idx)[_qn_w].astype(np.int32)
        _sym_perm = np.asarray(W0_op_host.sym_perm, dtype=np.int32)
        _used_perm = np.ascontiguousarray(_sym_perm[_p_syms], dtype=np.int32)
        if W0_op_host.is_whole_zone() or np.all(_used_perm == np.arange(int(_sym_perm.shape[1]), dtype=np.int32)[None, :]):
            _used_perm = None
        q_partner_table = (_p_rows, _used_perm)
    q_neg = None if is_hl else q_negation_index(tuple(int(v) for v in meta.kgrid))
    coarsen_tails = (not is_hl) if _coarsen_extreme_tails is None else bool(_coarsen_extreme_tails)

    _fin_kw = dict(
        z_probe=z_probe, fallback_omega=fallback_omega, n_valid=n_valid,
        omega_min_raw=omega_min_raw, omega_max_raw=omega_max_raw,
        coarsen_extreme_tails=coarsen_tails, ordered=ordered, q_neg_index=q_neg,
        q_star=(stars_np if on_wedge_fit else None), q_partner=q_partner,
        q_partner_table=q_partner_table, xy_mesh=mesh_xy, hist16_loc=hist16_loc_host,
    )
    with timing.section("gn_ppm.fit"):
        try:
            if disk_pole_store is not None:
                disk_pole_store, tail_stats = finalize_disk_gn_ppm_fit(disk_pole_store, **_fin_kw)
                B_odd_host = None
            else:
                Omega_host, B_host, B_odd_host, tail_stats = finalize_host_staged_gn_ppm_fit(
                    Omega_host, B_host, valid_host, a_odd_host=a_odd_host, **_fin_kw,
                )
        except BaseException:
            if disk_pole_store is not None:
                disk_pole_store.release(unlink=True)
            _release_spills(Omega_host, B_host, valid_host, a_odd_host)
            _cleanup_v_w0_gamma(W0_op_host, gamma_rows)
            raise

    t_fit_end = _t.perf_counter()
    odd_even_residue_ratio = tail_stats["odd_even_residue_ratio"]
    probe_mag = float(abs(z_probe))

    if print_fn is not None:
        from common.production_report import emit_milestone
        kind = "i omega_p" if abs(z_probe.real) < 1.0e-12 else "Omega"
        if odd_even_residue_ratio is not None:
            log.info(
                f"  {model_label} ORDERED residues (measured-broken-TR deck): "
                f"R± = B ± D; max|D|/max|B| = {odd_even_residue_ratio:.3e}; "
                f"W(iω_p) probe Hermiticity residual = {probe_hermiticity_residual:.3e}."
            )
        log.debug(
            f"  {model_label} host-staged fit: {t_fit_end - t_fit_start:.2f}s, "
            f"{kind}={probe_mag:.4f} Ry, unfulfilled={100.0 * unfulfilled:.2f}%"
        )
        _ppm_details: list[tuple[str, str]] = [
            ("probe", f"{kind} = {probe_mag * RYD_TO_EV:.3f} eV ({probe_mag:.4f} Ry)"),
            ("modes", f"valid {n_valid}, unfulfilled {100.0 * unfulfilled:.2f}%"),
            ("route", (
                f"disk-poles 1-q (Dyson T{host_plan.dyson_tier})"
                if disk_pole_store is not None else
                f"host-staged 1-q (Dyson T{host_plan.dyson_tier})"
            )),
        ]
        if odd_even_residue_ratio is not None:
            _ppm_details.append((
                "broken-TR",
                f"max|D|/max|B| = {odd_even_residue_ratio:.2e}, probe Herm = {probe_hermiticity_residual:.2e}",
            ))
        emit_milestone(
            f"Fitted {model_label} plasmon-pole model",
            elapsed_s=t_fit_end - t_fit_start, details=_ppm_details,
        )
        if coarsen_tails:
            budget_t = n_valid // GN_PPM_EXTREME_TAIL_DIVISOR
            log.debug(
                "  GN user-ruled fitted-pole tail policy: "
                f"low={tail_stats['n_tail_low']}/{budget_t}, high={tail_stats['n_tail_high']}/{budget_t}; "
                f"[{omega_min_raw:.8e}, {omega_max_raw:.8e}] -> "
                f"[{tail_stats['omega_min_after']:.8e}, {tail_stats['omega_max_after']:.8e}] Ry; "
                f"anchor={tail_stats['tail_anchor_omega']:.8e} Ry"
            )

    W_by_role["ppm_prefitted"] = PPMBuildResult(
        omega_p=probe_mag, Wc0_q=None, B_q=B_host, Omega_q=Omega_host, valid_mask_q=valid_host,
        unfulfilled_fraction=unfulfilled, n_nodes_static=int(getattr(quad, "node_count", 0)),
        B_odd_q=B_odd_host, probe_hermiticity_residual=probe_hermiticity_residual,
        odd_even_residue_ratio=odd_even_residue_ratio, q_wedge=q_wedge_template,
        fallback_omega=fallback_omega, host_staged=True, disk_pole_store=disk_pole_store,
    )
    if folded_head_terms:
        W_by_role["_folded_head_terms"] = folded_head_terms
    W_by_role["_gamma_rows"] = gamma_rows
    return W_by_role


# ---------------------------------------------------------------------------
# Top-level model dispatch, imported screening, restart persistence & gates
# ---------------------------------------------------------------------------

def compute_screening_model(
    mode,
    wfns,
    V_q,
    *,
    quad,
    e_ref,
    sym,
    centroid_indices,
    config,
    meta,
    mesh_xy,
    run_dir,
    label,
    wfn=None,
    wfn_fingerprint_binding=None,
    charge_zeta_identity=None,
    wfns_transverse=None,
    bispinor_v_q_path=None,
    mu_bases=None,
    photon_g0_vectors=None,
    photon_head_cache=None,
    photon_head_state=None,
    head_resolver=None,
    head_channel=None,
    mpa_plan=None,
    iteration_head_response=None,
    occupation_state=None,
    material_class,
    static_only=False,
    tensors_filename=None,
    host_staging_plan: ScreeningHostStagingPlan | None = None,
    release_v: bool = False,
    release_w0: bool = False,
    _force_host_staged: bool | None = None,
    _coarsen_extreme_tails: bool | None = None,
    ladder_live_state: dict | None = None,
    print_fn=print,
    V_q_scr=None,
):
    """Build the screening representation consumed by one Σ ansatz (single ``screening_diagrams`` fork)."""
    diagrams = coerce_screening_diagrams(getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    if getattr(config.screening, "source", "compute") == "bgw_epsmat":
        requests = screening_requests_for(mode, config)
        if static_only:
            requests = [r for r in requests if r.role == "static"]
        return read_imported_screening(
            requests, V_q, config=config, sym=sym, meta=meta, mesh_xy=mesh_xy,
            tensors_filename=tensors_filename, head_resolver=head_resolver, print_fn=print_fn,
        )
    if mode is ComputeMode.CD:
        if static_only:
            return {}
        from .gw_init_vcoul import resolve_screened_coulomb
        V_q_scr_cd, _ = resolve_screened_coulomb(
            V_q, V_q_scr=V_q_scr, config=config, meta=meta,
            tensors_filename=tensors_filename, mesh_xy=mesh_xy,
        )
        log.debug("  screening: contour_deformation -- W(z) streamed at CD nodes by gw.cd.sigma")
        return {"cd_stream": dict(
            V_q=V_q, V_q_scr=V_q_scr_cd, imaginary_nodes=int(config.sigma.cd_imaginary_nodes),
            knot_step_ev=float(config.sigma.cd_knot_step_ev),
            residue_reach_ev=config.sigma.cd_residue_reach_ev,
            knot_chunk=int(config.sigma.cd_knot_chunk), band_tile=int(config.sigma.cd_band_tile),
            chi0_rule_tolerance=float(config.sigma.cd_chi0_rule_tolerance),
            chi0_rule_capacity=int(config.sigma.cd_chi0_rule_capacity),
            chi0_rules_file=str(config.sigma.cd_chi0_rules_file),
            chi0_band_windows=str(config.sigma.cd_chi0_band_windows),
            chi0_remote_margin_ev=float(config.sigma.cd_chi0_remote_margin_ev),
            own_energy_band_min=int(config.sigma.cd_own_energy_band_min),
            checkpoint=str(config.sigma.cd_checkpoint), run_dir=run_dir,
        )}
    if mode.is_pole_route:
        if static_only:
            return {}
        from .tangential_screening import screen_tangential_poles
        bank_source = None
        if diagrams is ScreeningDiagrams.W_BSE:
            from .ladder_tangential import make_ladder_tangential_source
            bank_source = make_ladder_tangential_source(
                wfns, V_q, quad=quad, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
                config=config, meta=meta, mesh_xy=mesh_xy, tensors_filename=tensors_filename,
                head_resolver=head_resolver, head_channel=head_channel,
                live_state=ladder_live_state, print_fn=print_fn,
            )
        res = screen_tangential_poles(
            wfns, V_q, meta, config, mesh_xy=mesh_xy, sym=sym, centroid_indices=centroid_indices,
            run_dir=run_dir, label=label, wfn=wfn, wfn_fingerprint_binding=wfn_fingerprint_binding,
            tensors_filename=tensors_filename, occupation_state=occupation_state, print_fn=print_fn,
            head_resolver=head_resolver, mpa_plan=mpa_plan, iteration_head_response=iteration_head_response,
            material_class=material_class, wfns_transverse=wfns_transverse,
            bispinor_v_q_path=bispinor_v_q_path, mu_bases=mu_bases,
            photon_g0_vectors=photon_g0_vectors, photon_head_cache=photon_head_cache,
            photon_head_state=photon_head_state, bank_source=bank_source,
            host_staging_plan=host_staging_plan, V_q_scr=V_q_scr,
        )
        if isinstance(res, dict):
            if host_staging_plan is not None:
                res["_host_staging_plan"] = host_staging_plan
            if tensors_filename is not None:
                res["_tensors_filename"] = tensors_filename
        return res

    if diagrams in (ScreeningDiagrams.W_BSE, ScreeningDiagrams.W_RPA_RESOLVENT):
        from .screening_bse import compute_screening_ladder
        return compute_screening_ladder(
            mode, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
            config=config, meta=meta, mesh_xy=mesh_xy, tensors_filename=tensors_filename,
            head_resolver=head_resolver, head_channel=head_channel, static_only=static_only,
            print_fn=print_fn, include_w=(diagrams is ScreeningDiagrams.W_BSE),
            live_state=ladder_live_state,
        )
    if diagrams is not ScreeningDiagrams.W_RPA:
        raise ValueError(
            f"compute_screening_model: screening_diagrams = {diagrams.value!r} has no branch here. "
            f"Every member of gw_config.ScreeningDiagrams needs one "
            f"({', '.join(d.value for d in ScreeningDiagrams)}); it is refused rather than served the RPA path."
        )

    requests = screening_requests_for(mode, config)
    if static_only:
        requests = [r for r in requests if r.role == "static"]
    plan = host_staging_plan
    if plan is None and requests:
        plan = screening_host_staging_plan_for_run(
            mode, config, meta, mesh_xy, wfns=wfns, V_q=V_q, sym=sym,
            head_channel=head_channel, iteration_head_response=iteration_head_response,
            tensors_filename=tensors_filename, _force_host_staged=_force_host_staged,
        )
    if (plan is not None and plan.mode == "host_staged" and requests
            and ((not static_only and mode in (ComputeMode.GN_PPM, ComputeMode.HL_PPM))
                 or (len(requests) == 1 and requests[0].role == "static"))):
        _is_static_only_route = (len(requests) == 1 and requests[0].role == "static")
        return compute_screening_host_staged(
            wfns, V_q, requests, quad=quad, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
            config=config, meta=meta, mesh_xy=mesh_xy, host_plan=plan,
            release_v=release_v, release_w0=release_w0,
            allow_direct_w0=(False if _is_static_only_route else None),
            tensors_filename=tensors_filename, run_dir=run_dir, print_fn=print_fn,
            iteration_head_response=iteration_head_response, occupation_state=occupation_state,
            _coarsen_extreme_tails=_coarsen_extreme_tails, wfn=wfn, V_q_scr=V_q_scr,
        )
    return compute_screening(
        wfns, V_q, requests, quad=quad, e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
        config=config, meta=meta, mesh_xy=mesh_xy, print_fn=print_fn, head_channel=head_channel,
        iteration_head_response=iteration_head_response, occupation_state=occupation_state,
        tensors_filename=tensors_filename, wfn=wfn, V_q_scr=V_q_scr,
    )


def read_imported_screening(
    requests, V_q, *, config, sym, meta, mesh_xy, tensors_filename, head_resolver, print_fn=print,
):
    """``screening_source = bgw_epsmat``: load projected BerkeleyGW W roles from the restart file."""
    from file_io.restart_bundle import describe_w0_provenance, read_projected_screening, read_w0_provenance
    from symmetry_maps import QirrOperator
    from .v_source import VSource

    if tensors_filename is None:
        raise ValueError(
            "GATE screening_source_restart: got no ISDF tensor file; want restart = true on the "
            "projection's output_dir; why: the projected W is read from it; fix: set restart = true"
        )
    roles = {r.role: complex(r.omega_ry) for r in requests}
    if "probe" in roles and _trs_verdict(sym) is False:
        raise ValueError(
            "GATE screening_source_trs: got a measured time-reversal-broken deck; want time-reversal "
            "symmetry; why: BerkeleyGW's W(i omega_p) carries no odd channel, which the ordered GN "
            "fit of this deck needs; fix: screening_source = compute"
        )
    V_op = QirrOperator.of(V_q)
    wedge = not V_op.is_whole_zone()
    basis = getattr(meta, "mu_basis", None)
    with timing.section("W.read_bgw_epsmat"):
        rows, heads, prov = read_projected_screening(
            tensors_filename, roles, mesh_xy, wedge=wedge, with_bare=True,
        )
        packed = {
            role: (values if basis is None else basis.pack_operator(values, spec=values.sharding.spec))
            for role, values in rows.items()
        }
        bare = packed.pop("bare")
        v_src_imp = VSource.of(V_op.values)
        if tuple(bare.shape) != tuple(v_src_imp.shape):
            err = float("inf")
        elif v_src_imp.is_resident and v_src_imp._row_indices is None:
            err = float(jnp.linalg.norm(bare - v_src_imp.source)) / max(float(jnp.linalg.norm(v_src_imp.source)), 1e-300)
        else:
            nq_v = int(v_src_imp.shape[0])
            rep0 = NamedSharding(mesh_xy, P())
            accum_fn = _accum_1q_norm_diff_program(mesh_xy)
            acc = collectives.device_put_process_local(np.zeros(2, dtype=np.float64), rep0)
            with v_src_imp.open_session(q_order=range(nq_v)):
                for q_i in range(nq_v):
                    v_1q = v_src_imp.read_1q(q_i, mesh_xy)
                    q_dev = collectives.device_put_process_local_cached(np.int32(q_i), rep0)
                    try:
                        acc = accum_fn(bare, v_1q, q_dev, acc)
                    finally:
                        if v_1q is not v_src_imp.source:
                            _delete_if_live(v_1q)
            diff_sq, ref_sq = (float(x) for x in np.asarray(jax.device_get(acc), dtype=np.float64))
            err = float(np.sqrt(diff_sq)) / max(float(np.sqrt(ref_sq)), 1e-300)
        if not err <= 1e-10:
            raise ValueError(
                f"GATE screening_source_basis: got |V_file - V_run|/|V_run| = {err:.3e} after "
                "packing the file rows; want <= 1e-10; why: the projected W rows would be "
                "paired with V in another centroid or q order; fix: project onto this run's "
                "own ISDF tensor file and restart from it"
            )
        W_by_role = {}
        for role, values in packed.items():
            if tuple(values.shape) != tuple(v_src_imp.shape):
                raise ValueError(
                    f"GATE screening_source_q_rows: got {role} W rows {tuple(values.shape)}, "
                    f"V {tuple(v_src_imp.shape)}; want V's q rows and centroid carrier; "
                    "why: W and V are read row by row together; fix: project onto this run's own ISDF tensor file"
                )
            W_by_role[role] = (
                dataclasses.replace(V_op, values=values, load=None) if wedge else QirrOperator.whole_zone(values)
            )
    for req in requests:
        with timing.section("W.gate"):
            _gate_w(W_by_role[req.role], req, mesh_xy=mesh_xy, print_fn=print_fn, trs_allowed=_trs_verdict(sym))
    samples = (
        head_resolver.install_epsinv_heads({roles[role]: heads[role] for role in roles}, source="bgw_eps0mat")
        if head_resolver is not None else []
    )
    for role in roles:
        log.info(
            f"  screening_source = bgw_epsmat: {role} W from {prov[role]['dataset']} at omega = "
            f"{prov[role]['omega_ry']} Ry (BerkeleyGW {prov[role]['bgw_reference']}); eps^-1_00(q0) = {heads[role]:.6f}"
        )
    log.info("  W0 provenance: " + describe_w0_provenance(
        read_w0_provenance(tensors_filename),
        consumer="Sigma's W (screening_source = bgw_epsmat, BerkeleyGW's projected epsilon)",
    ))
    for smp in samples:
        log.info(
            f"  head from BerkeleyGW eps0mat at omega = {smp.omega} Ry: "
            f"v(q->0) = {smp.vc0.real:.4f}, W(q->0) = {smp.wcoul0.real:.4f} a.u."
        )
    from common.production_report import emit_milestone
    emit_milestone(
        "Imported BerkeleyGW screening (bgw_epsmat)",
        details=[
            (f"{role} W", f"{prov[role]['dataset']} at {prov[role]['omega_ry']} Ry "
                          f"(eps^-1_00 = {heads[role]:.5f}; BGW {prov[role]['bgw_reference']})")
            for role in roles
        ] + [("checks", "finite, Herm, q/-q recip PASS")],
    )
    return W_by_role


def restart_static_w(
    mode,
    W_by_role,
    V_q,
    *,
    config,
    meta,
    mesh_xy,
    material_class=None,
    head_source=None,
    print_fn=print,
    static_solve_inputs=None,
    host_staging_plan=None,
    tensors_filename=None,
):
    """Return the static W (or lazy callable for pole routes) that the driver persists as ``W0_qmunu``."""
    if mode is ComputeMode.CD:
        return None
    if not mode.is_pole_route:
        return W_by_role.get("static", V_q)
    band_tail = W_by_role.get("_band_tail") if isinstance(W_by_role, dict) else None
    if band_tail is not None:
        # The static W with the bands above number_bands is V~ + W_c[V~], both built on
        # the tail-weakened Coulomb matrix (docs/theory/band-tail.md, BT 6).
        V_q = band_tail.v_screen
    from .gw_config import folds_scalar_head

    why = None
    if material_class == "metal":
        why = "material_class = metal; this writer does not retain the static metallic head"
    elif folds_scalar_head(config) and not any(
        abs(complex(z)) <= 1.0e-12 for z in getattr(W_by_role.get("iteration_head"), "omegas", ())
    ):
        why = "head_correction = full produced no finalized head sample at omega = 0 on this MPA plan"
    if why is not None:
        from common.production_report import emit_milestone
        log.info(f"  W0_qmunu NOT persisted: {why}.  A BSE on this restart rebuilds the scalar static response.")
        emit_milestone("Skipped W0_qmunu persistence", details=(("reason", why),))
        return None

    eff_plan = (
        host_staging_plan if host_staging_plan is not None
        else (W_by_role.get("_host_staging_plan") if isinstance(W_by_role, dict) else None)
    )
    eff_tensors = (
        tensors_filename if tensors_filename is not None
        else (W_by_role.get("_tensors_filename") if isinstance(W_by_role, dict) else None)
    )
    if static_solve_inputs is not None and not bool(getattr(config, "bispinor", False)):
        _direct_w0_out: dict = {}

        def solve():
            log.debug("  W0 for BSE: static Dyson solve at omega = 0 "
                      "(+1 chi0 build and Dyson solve); srlr channels and "
                      "Gamma head from the same chi0")
            from .static_screening import build_static_screened_w
            s = dict(static_solve_inputs)
            return build_static_screened_w(
                s.pop("wfns"), V_q, config=config, meta=meta, mesh_xy=mesh_xy,
                head_resolver=head_source, quadrature=(s.pop("quad"), s.pop("e_ref")),
                host_staging_plan=eff_plan, tensors_filename=eff_tensors,
                allow_direct_w0=True, direct_w0_out=_direct_w0_out, print_fn=print_fn, **s,
            )

        solve._direct_w0_state = _direct_w0_out
        return solve

    handle = W_by_role["tangential"]

    def evaluate():
        from .static_screening import build_static_screened_w
        W0, _ = build_static_screened_w(
            None, V_q, config=config, meta=meta, mesh_xy=mesh_xy,
            tangential=handle, head_resolver=head_source,
            host_staging_plan=eff_plan, tensors_filename=eff_tensors, print_fn=print_fn,
        )
        return W0

    return evaluate


_TR_ODD_W_HERMITICITY_CAUSE = (
    "TR-odd anti-Hermitian part of W(iω_p).  Hermiticity of W on the "
    "imaginary axis away from ω = 0 is a time-reversal consequence, not a "
    "construction invariant: χ₀(r,r';iω) is real for any system once both "
    "particle-hole orientations are summed, but its real antisymmetric "
    "part 2ω Σ Im[conj(ρ_vc(r)) ρ_vc(r')]/(ω²+Δ²) cancels only when the "
    "reverse transition set is the conjugate of the forward one.  This "
    "deck's measured verdict is trs_allowed = False, so the residual above "
    "is that component — odd in the magnetisation, zero at ω = 0 — and NOT "
    "an index/shard mixing fault.  Judge it against the same run's ω = 0 "
    "role, which is gated unconditionally."
)


def _trs_off_cause(sym) -> tuple[str, str]:
    """``(got, fix)`` explaining why ``SymMaps.trs_allowed`` is false."""
    stage = (
        "stage the data-file-schema.xml of the QE run that wrote the WFN "
        "(its <prefix>.save) and the SCF's <prefix>.save beside the WFN "
        "(its directory or the two above it) and rerun; a nonmagnetic "
        "reference then passes (docs/preprocessing.md#magnetic)"
    )
    binding = getattr(sym, "qe_symmetry_binding", None)
    if binding is None:
        diagnostic = str(getattr(sym, "qe_symmetry_diagnostic", "no QE schema receipt")).rstrip(".")
        return (
            "no evidence either way: this two-component WFN has no matching QE data-file-schema.xml "
            f"beside it ({diagnostic}), and WFN.h5 alone does not say whether the reference is "
            "magnetic, so time reversal is taken as off",
            stage,
        )
    if not getattr(binding, "n_antiunitary", 0) and getattr(binding, "scf_absolute_magnetization", 0.0) is None:
        return (
            "no evidence either way: the WFN's data-file-schema.xml was found, but no SCF schema "
            "whose charge density matches it, so the absolute magnetization is unknown and time "
            "reversal is taken as off",
            stage,
        )
    return (
        "the DFT reference breaks time reversal (the [2c-TRS] line of this log gives QE's reason: "
        "an operation composed with time reversal, an SCF moment of 1e-4 muB/cell or more, or a "
        "failed Kramers check)",
        "use screening_diagrams = w_rpa (or w_rpa_resolvent) until the ladder owns a general "
        "ordered-response construction",
    )


def refuse_w_bse_without_trs(config, sym) -> None:
    """``GATE w_bse_requires_measured_trs``, before any basis, ζ or V."""
    diagrams = coerce_screening_diagrams(getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    if diagrams is ScreeningDiagrams.W_BSE and not _trs_verdict(sym):
        got, fix = _trs_off_cause(sym)
        raise RuntimeError(
            "GATE w_bse_requires_measured_trs: screening_diagrams = w_bse "
            "needs a DFT reference with time reversal, and SymMaps.trs_allowed is false.\n"
            f"  got:  {got}\n"
            "  want: a reference whose time reversal QE's own data establishes\n"
            f"  fix:  {fix}\n"
            "  why:  the ladder uses a time-reversal pair gauge for its anti-resonant channel, "
            "which a reference without time reversal does not license.\n"
            "  doc:  docs/architecture/bse.md, 'What the time-reversal gate excludes'."
        )


def refuse_full_tangential_with_trs(config, sym) -> None:
    """``GATE full_tangential_trs``, before any basis, zeta or V."""
    from .gw_config import uses_full_bispinor_tangential
    if uses_full_bispinor_tangential(config) and _trs_verdict(sym):
        raise ValueError(
            "GATE full_tangential_trs: bispinor_gw = full_tangential on a WFN "
            "with time reversal (SymMaps.trs_allowed); the sector store holds CC "
            "and TT only in the ordered representation, which needs broken time "
            "reversal.  With time reversal the static charge-current coupling "
            "vanishes and the mixed terms are purely dynamical; use bispinor_gw "
            "= bare_transverse (docs/theory/bispinor-gw.md section 10)."
        )


def _trs_verdict(sym) -> bool:
    """Return the deck's required measured time-reversal verdict (``SymMaps.trs_allowed``)."""
    if sym is None or not hasattr(sym, "trs_allowed"):
        raise ValueError(
            "GATE screening_needs_measured_trs: screening requires "
            "SymMaps.trs_allowed; no measured verdict was supplied."
        )
    return bool(sym.trs_allowed)


def _gate_w(
    W_op,
    req: ScreeningRequest,
    *,
    mesh_xy=None,
    print_fn: Callable = print,
    kgrid=None,
    trs_allowed: bool,
) -> None:
    """Stage gate on one solved W: finiteness, ω=0/imag Hermiticity, and q/-q reciprocity."""
    from common import sanity
    from symmetry_maps import QirrOperator

    if not isinstance(trs_allowed, (bool, np.bool_)):
        raise ValueError(
            f"GATE W_gate_needs_measured_trs: _gate_w requires the boolean SymMaps.trs_allowed "
            f"verdict; got {trs_allowed!r}."
        )
    W_op = QirrOperator.of(W_op)
    if mesh_xy is None and not W_op.is_whole_zone():
        raise ValueError(
            "GATE W_gate_needs_mesh: _gate_w reads a reduced q wedge's -q rows through the "
            "unfold, which needs the run's mesh_xy."
        )
    label = f"W[{req.role}]"
    sanity.check_finite(label, W_op.values, print_fn=print_fn)
    W_q0 = W_op.representative_row(0)
    if abs(complex(req.omega_ry).real) == 0.0:
        if abs(complex(req.omega_ry).imag) == 0.0 or trs_allowed:
            sanity.check_hermitian(f"{label}[q=0]", W_q0, rtol=1e-6, print_fn=print_fn)
        else:
            sanity.check_hermitian(
                f"{label}[q=0]", W_q0, rtol=1e-6, print_fn=print_fn,
                measurement=True, cause=_TR_ODD_W_HERMITICITY_CAUSE,
            )
        if kgrid is not None and sanity.sanity_enabled():
            dev, scale = W_op.q_conjugate_pair_stats(kgrid, mesh_xy)
            sanity.report_q_conjugate_residual(f"{label}[all q]", dev, scale, rtol=1e-5, print_fn=print_fn)


__all__ = [
    "_SCALAR_HOST_STAGING_MODES",
    "_supports_host_staged_screening",
    "_estimate_resident_peak",
    "_resident_host_spill_bytes_per_rank",
    "_should_host_stage",
    "_DirectW0Spec",
    "_POSIX_DIRECT_W0_MIN_FACE_BYTES",
    "_POSIX_PREFETCH_MIN_FACE_BYTES",
    "_disk_v_restart_allowed",
    "_probe_1q_d2h_overlap_allowed",
    "_probe_disk_v",
    "_unfold_1q_packed_row",
    "release_screening_spills",
    "ScreeningRequest",
    "ScreeningHostStagingPlan",
    "tangential_resident_peak_bytes",
    "tangential_sweep_peak_bytes",
    "tangential_coulomb_roots_resident_peak",
    "tangential_fit_bytes",
    "tangential_stage4_ritz_1q_ws",
    "screening_host_staging_plan",
    "screening_host_staging_plan_for_run",
    "should_vacate_psi_faces_for_class2",
    "psi_face_bytes_per_rank",
    "vacate_psi_faces_for_class2",
    "screening_requests_for",
    "compute_static_w",
    "compute_screening",
    "compute_screening_host_staged",
    "compute_screening_model",
    "driver_persists_w0",
    "restart_static_w",
]
