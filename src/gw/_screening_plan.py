"""Automatic host-staging planner, memory peak estimators, and Class II psi-face vacation.

Extracted from :mod:`gw.screening` (strangler consolidation); every public and tested
symbol is re-exported from :mod:`gw.screening`.
"""
from __future__ import annotations

import contextlib
import math
import sys
from dataclasses import dataclass

import jax
import numpy as np
from jax.sharding import PartitionSpec as P

from common import collectives, q_store, stage_plan as _stage_plan_mod
from common.log import get_logger
import common.timing as timing
from .gw_config import (
    ComputeMode,
    ScreeningDiagrams,
    coerce_screening_diagrams,
    uses_bare_transverse_tangential,
    uses_full_bispinor_tangential,
)

log = get_logger(__name__)


def driver_persists_w0(mode, config) -> bool:
    """Return True when the GW driver owns persisting ``W0_qmunu`` for this run."""
    if not mode.needs_screening:
        return False
    if getattr(config.screening, "source", "compute") != "compute":
        return False
    diagrams = coerce_screening_diagrams(
        getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA)
    )
    if diagrams is not ScreeningDiagrams.W_RPA:
        return False
    if mode is ComputeMode.CD:
        return False
    if mode.is_pole_route:
        return (
            not bool(getattr(config, "bispinor", False))
            or uses_bare_transverse_tangential(config)
            or uses_full_bispinor_tangential(config)
        )
    return True


def _scr_hook(name: str, default):
    """Resolve optional monkeypatched symbol on ``gw.screening`` before local default."""
    mod = sys.modules.get("gw.screening")
    return getattr(mod, name, default) if mod is not None else default


@dataclass(frozen=True)
class ScreeningHostStagingPlan:
    """Automatic host-staging plan shared by runtime screening and preflight memory planning.

    ``mode`` is ``"resident"`` (incumbent bit-identical path) or ``"host_staged"``.
    ``dyson_tier`` is ``0`` (resident) or ``2`` (both ``V_q`` and ``chi0`` on
    ``QHostSpill``, strictly 1-q Dyson solve).  ``disk_backed_w0``, ``disk_backed_v``,
    ``disk_backed_poles``, and ``disk_backed_chi0`` enable the respective Tier-3 disk
    streaming paths when live host RAM would exceed budget.
    """

    mode: str
    dyson_tier: int
    disk_backed_w0: bool
    reason: str
    resident_peak_bytes: float
    staged_peak_bytes: float
    dyson_t2_bytes: float
    budget_bytes: float
    host_bytes: float
    disk_backed_v: bool = False
    eager_head_fold: bool = False
    disk_backed_poles: bool = False
    disk_backed_chi0: bool = False


#: Single source of truth for scalar compute modes eligible for host-staged screening.
_SCALAR_HOST_STAGING_MODES: frozenset[str] = frozenset(
    {"gn_ppm", "hl_ppm", "cohsex", "tangential"}
)


def _supports_host_staged_screening(
    mode,
    *,
    screening_diagrams=ScreeningDiagrams.W_RPA,
    source: str = "compute",
    observing: bool = False,
    static_photon: bool = False,
    has_head_channel: bool = False,
    bispinor: bool = False,
    frequency_integration: str = "pole_model",
) -> tuple[bool, str]:
    """Single source of truth deciding whether a run supports host-staged screening."""
    mode_s = str(getattr(mode, "value", mode)).strip().lower()
    if mode_s not in _SCALAR_HOST_STAGING_MODES:
        return False, f"unsupported_mode({mode_s})"
    if bool(bispinor):
        return False, "bispinor_carrier"
    if mode_s == "cd" or str(frequency_integration or "pole_model").strip().lower() == "contour_deformation":
        return False, "contour_deformation"
    if bool(observing):
        return False, "observing_window_source"
    diagrams_s = str(getattr(screening_diagrams, "value", screening_diagrams)).strip().lower()
    if diagrams_s != "w_rpa":
        return False, f"diagrams={diagrams_s}"
    source_s = str(source).strip().lower()
    if source_s != "compute":
        return False, f"source={source_s}"
    if bool(static_photon):
        return False, "static_photon_response"
    if bool(has_head_channel):
        return False, "head_channel_active"
    return True, ""


def _resolve_linalg_mode(linalg: str | None, ranks_i: int) -> str:
    if linalg is not None:
        return str(linalg).strip().lower()
    from lxkit import memory as _mem
    return "distributed" if (_mem.force_distributed_la() and ranks_i > 1) else "auto"


def _screening_host_bytes(
    qm_bytes: float,
    *,
    is_ppm: bool,
    trs_allowed: bool,
    disk_backed_v: bool,
    disk_backed_w0: bool,
    m_bytes: float = 0.0,
    release_v: bool = True,
    release_w0: bool = True,
    eager_head_fold: bool = False,
    disk_backed_poles: bool = False,
    disk_backed_chi0: bool = False,
    mode: str | None = None,
    probe_qm_bytes: float | None = None,
) -> float:
    """Per-rank live host-RAM peak (bytes) for host-staged screening."""
    mode_s = "" if mode is None else str(getattr(mode, "value", mode)).strip().lower()
    eff_ppm = bool(is_ppm) and (mode_s != "tangential")
    v_live = 0.0 if disk_backed_v else 1.0
    pqm = float(qm_bytes) if probe_qm_bytes is None else max(float(qm_bytes), float(probe_qm_bytes))
    chi0_live = (
        min(pqm, float(m_bytes) + 0.5e9)
        if disk_backed_chi0 else pqm
    )
    if eff_ppm:
        w0_live = 0.0 if disk_backed_w0 else 1.0
        v_kept = 0.0 if (disk_backed_v or release_v) else 1.0
        w0_kept = 0.0 if (disk_backed_w0 or release_w0) else 1.0
        out_coef = 0.0 if disk_backed_poles else (1.5625 if trs_allowed else 2.5625)
        start_peak = (v_live + w0_live) * float(qm_bytes) + chi0_live
        end_peak = (v_kept + w0_kept) * float(qm_bytes) + out_coef * pqm
        gamma_bytes = 0.0 if eager_head_fold else 2.0 * float(m_bytes)
        return max(start_peak, end_peak) + gamma_bytes
    return v_live * float(qm_bytes) + chi0_live


def _face_m_qm(n_mu: int, n_q: int, ranks: int) -> tuple[int, int, float, float]:
    ranks_i = max(1, int(ranks))
    n_q_i = max(1, int(n_q))
    n_mu_i = max(0, int(n_mu))
    m_b = 16.0 * float(n_mu_i) * float(n_mu_i) / float(ranks_i)
    return ranks_i, n_q_i, m_b, float(n_q_i) * m_b


def _pick_linalg_peak(
    dist_peak: float,
    local_peak: float,
    *,
    linalg: str | None,
    ranks_i: int,
    budget_bytes: float | None,
) -> float:
    if _resolve_linalg_mode(linalg, ranks_i) != "distributed":
        if budget_bytes is None or float(budget_bytes) <= 0.0 or local_peak <= float(budget_bytes):
            return min(local_peak, dist_peak)
    return dist_peak


def tangential_resident_peak_bytes(
    *,
    n_mu: int,
    n_q: int,
    ranks: int,
    F_bytes: float,
    qwidth: int | None = None,
    lu_ws_bytes: float = 0.0,
    contexts_bytes: float = 0.0,
    linalg: str | None = None,
    budget_bytes: float | None = None,
) -> tuple[float, float, float]:
    """Single source of truth for per-rank ``(M, QM, resident_peak)`` in tangential screening."""
    ranks_i, n_q_i, M, QM = _face_m_qm(n_mu, n_q, ranks)
    F, lu, ctx = max(0.0, float(F_bytes)), max(0.0, float(lu_ws_bytes)), max(0.0, float(contexts_bytes))
    qw = n_q_i if qwidth is None else max(1, min(n_q_i, int(qwidth)))
    dist_peak = QM + F + float(2 * qw) * M + max(lu, 2.0 * M) + ctx
    local_peak = QM + F + float(2 * qw) * M + 5.0 * float(ranks_i) * M
    return M, QM, _pick_linalg_peak(
        dist_peak, local_peak, linalg=linalg, ranks_i=ranks_i, budget_bytes=budget_bytes,
    )


def tangential_fit_bytes(mu: int, px: int, py: int, *, n_q: int, trs_allowed: bool, columns: int | None = None,
                         room: float | None = None, platform: str = "CUDA") -> float:
    """Per-rank bytes a scalar run's pole fit takes beside V and the wavefunctions: with time reversal
    V^-1/2, which the passivity check reads, and the even reduction of one q, in float64 where q = 0 is
    the only one; without it the ordered reduction.

    The reduction's two small eigenproblems, of the kept rank and of the iteration's columns, run whole
    on one device where the service finds that faster within ``room`` (``distrib_la.decide_route``):
    eight matrices there, the solver's workspace among them (15 GB at side 15,360, measured).
    """
    if not trs_allowed:
        return tangential_stage4_ritz_1q_ws(mu, px, py)[1]
    import numpy as np
    import distrib_la
    from runtime.padding import ladder_extent
    from .tangential_execution import SUBSPACE_MIN_SIDE, SUBSPACE_OVERSAMPLING
    ranks, real = max(1, int(px) * int(py)), int(n_q) == 1
    root = 16.0 * float(mu) * float(mu) / float(ranks)
    side, fit = tangential_stage4_ritz_1q_ws(mu, px, py, even=True, real=real, columns=columns)
    dtype, edge = np.dtype(np.float64 if real else np.complex128), max(1, int(np.lcm(int(px), int(py))))
    kept = edge * ladder_extent(-(-3 * int(mu) // (4 * edge)))          # the pole budget on its carrier
    small = (kept, int(SUBSPACE_OVERSAMPLING * kept)) if side >= SUBSPACE_MIN_SIDE else (kept,)
    for n in small if ranks > 1 else ():
        whole = 8 * dtype.itemsize * n * n
        if distrib_la.decide_route("eigh", nb=1, n=n, dtype=dtype, ranks=ranks, room=None if room is None else int(room),
                                   workspace_bytes=whole, platform=platform).local_batch:
            held = dtype.itemsize * n * (3 * n + int(mu)) / ranks
            fit = max(fit, whole + held)
    return root + fit


def tangential_sweep_peak_bytes(
    *,
    n_mu: int,
    n_q: int,
    ranks: int,
    F_bytes: float,
    n_samples: int,
    fit_bytes: float,
    budget_bytes: float,
    lu_ws_bytes: float = 0.0,
    contexts_bytes: float = 0.0,
) -> tuple[float, int]:
    """Per-rank ``(peak, samples in a group)`` of the W sweep on the whole mesh (``gw.response_bank``).

    V and its root for every q; for the q at hand value and slope of a sample, six more matrices of products
    and factors, and the LU's buffers (without samples 18.7 GB by this count at 20,000 points on 4 GPUs, 19.2 measured);
    and a group of samples, two matrices each, that grows to what the pole fit takes or to half of the
    samples, as far as the budget allows.
    """
    _, _, M, QM = _face_m_qm(n_mu, n_q, ranks)
    solve = 2.0 * QM + max(0.0, float(F_bytes)) + 8.0 * M + max(0.0, float(lu_ws_bytes)) + max(0.0, float(contexts_bytes))
    pair, budget = max(2.0 * QM, 1.0), float(budget_bytes)
    wanted = max(int(-(-int(n_samples) // 2)), int((max(float(fit_bytes), 0.25 * budget) - solve) // pair))
    group = max(1, min(int(n_samples), wanted, int((budget - solve) // pair)))
    return solve + group * pair, group


def tangential_coulomb_roots_resident_peak(
    *,
    n_mu: int,
    n_q: int,
    ranks: int,
    F_bytes: float,
    lu_ws_bytes: float = 0.0,
    contexts_bytes: float = 0.0,
    linalg: str | None = None,
    budget_bytes: float | None = None,
) -> tuple[float, float, float]:
    """Shared per-rank ``(M, QM, resident_peak)`` for batched tangential Coulomb roots."""
    ranks_i, _, M, QM = _face_m_qm(n_mu, n_q, ranks)
    F, lu, ctx = max(0.0, float(F_bytes)), max(0.0, float(lu_ws_bytes)), max(0.0, float(contexts_bytes))
    dist_peak = F + QM + 4.0 * M + lu + ctx
    local_peak = F + 2.0 * QM + 5.5 * float(ranks_i) * M
    return M, QM, _pick_linalg_peak(
        dist_peak, local_peak, linalg=linalg, ranks_i=ranks_i, budget_bytes=budget_bytes,
    )


def tangential_stage4_ritz_1q_ws(mu: int, px: int, py: int, *, even: bool = False, real: bool = False,
                                 columns: int | None = None) -> tuple[int, float]:
    """Shared Stage 4 (tangential pole fit) ``(r_est, ritz_1q_ws)`` per-rank bytes for one q.

    ``even`` (scalar response with time reversal, on the face): the largest stage of
    ``_face_reduce_even_compact`` (``tangential_capacity.even_reduction_entries``) for ``columns``
    selected directions; without a recipe the compact one's, fourteen line frequencies and their
    conjugates at mu/16, three imaginary ones at mu/4 and mu/8 at infinity: 2.625 mu, of which the pole
    budget keeps 3 mu/4. Below ``SUBSPACE_MIN_SIDE`` the whole Gram eigenproblem is the largest stage.
    ``real``: every q is its own negative, and the fit runs in float64.

    Otherwise (ordered, bispinor) a smooth, strictly monotone formula across all ``mu >= 1``: the
    assembly of ``G`` and ``H`` on ``r_est = max(1, round(2.1 * mu))`` kept directions, taking
    ``6 * r_est^2 + 4 * mu * r_est`` complex128 entries over the mesh plus 32 MiB overhead.
    """
    mu_i = max(1, int(mu))
    px_i, py_i = max(1, int(px)), max(1, int(py))
    ranks = px_i * py_i
    if even:
        from .tangential_capacity import SYEVD_WORKSPACE_TILES, even_reduction_entries
        from .tangential_execution import SUBSPACE_MIN_SIDE
        r_est = max(1, int(round(2.625 * mu_i)) if columns is None else int(columns))
        item = 8 if real else 16
        handed, beside = even_reduction_entries(side=r_est, packed=mu_i, infinity=-(-mu_i // 8), kept=-(-3 * mu_i // 4))
        if r_est < SUBSPACE_MIN_SIDE:
            beside = max(beside, (1.0 + SYEVD_WORKSPACE_TILES[item]) * r_est * r_est)
        return r_est, float(item) * float(handed + beside) / float(ranks) + float(32 << 20)
    r_est = max(1, int(round(2.1 * mu_i)))
    ritz_1q_ws = 16.0 * float(6 * r_est * r_est + 4 * mu_i * r_est) / float(ranks) + float(32 << 20)
    return r_est, float(ritz_1q_ws)


def _estimate_resident_peak(
    *,
    n_mu: int,
    n_q: int,
    ranks: int,
    F_bytes: float,
    qc_res: int,
    lu_ws_res_bytes: float,
    contexts_bytes: float,
    mode_s: str,
    trs_allowed: bool,
    persist_w0: bool,
    lu_ws_1q_bytes: float | None = None,
    qwidth: int | None = None,
    linalg: str | None = None,
    budget_bytes: float | None = None,
) -> tuple[float, float, float]:
    """Single source of truth for per-rank ``(M, QM, resident_peak)`` bytes (Iceberg #3)."""
    if mode_s == "tangential":
        lu_1q = lu_ws_res_bytes if lu_ws_1q_bytes is None else lu_ws_1q_bytes
        return tangential_resident_peak_bytes(
            n_mu=n_mu, n_q=n_q, ranks=ranks, F_bytes=F_bytes,
            qwidth=qwidth, lu_ws_bytes=lu_1q, contexts_bytes=contexts_bytes,
            linalg=linalg, budget_bytes=budget_bytes,
        )
    ranks_i, n_q_i, M, QM = _face_m_qm(n_mu, n_q, ranks)
    is_ppm = (mode_s == "gn_ppm")
    F = max(0.0, float(F_bytes))
    ctx = max(0.0, float(contexts_bytes))
    lu_res = max(0.0, float(lu_ws_res_bytes))
    qc = max(1, min(n_q_i, int(qc_res)))
    qb = max(1, min(qc, (128 << 20) // max(1, int(M))))
    build_over_res = max(0.0, float(6 * qb - qc - 2) * M - lu_res)

    slab_cap = float(256 << 20)
    persist_stage = min(QM, max(M, slab_cap)) + min(QM, slab_cap)
    n_w_persist = 2 if is_ppm else 1

    dist_dyson = 2.0 * QM + float(2 * qc + 2) * M + F + lu_res + ctx + build_over_res
    local_dyson = 3.0 * QM + 5.0 * float(ranks_i) * M + F
    resident_dyson = _pick_linalg_peak(
        dist_dyson, local_dyson, linalg=linalg, ranks_i=ranks_i, budget_bytes=budget_bytes,
    )
    resident_persist = (float(1 + n_w_persist) * QM + F + persist_stage) if persist_w0 else 0.0
    resident_fit = ((4.5625 if trs_allowed else 5.5625) * QM + F + M) if is_ppm else 0.0
    return M, QM, max(resident_dyson, resident_persist, resident_fit)


def _should_host_stage(
    *,
    eligible: bool,
    is_accelerator: bool,
    is_ppm: bool,
    resident_peak: float,
    budget: float,
    tier_pin: str,
    force_host_staged: bool | None,
    force_dp_on: bool,
    force_dq_on: bool,
) -> tuple[bool, str]:
    """Single source of truth for Tier 1 <-> Tier 2 host-staging admission."""
    if force_host_staged is False:
        return False, "forced_resident"
    if not eligible:
        return False, "ineligible"
    if not is_accelerator and force_host_staged is not True:
        return False, "cpu_backend_guard"
    if force_host_staged is None and tier_pin == "gpu":
        return False, "tier_pin_gpu"
    should = (
        (force_host_staged is True)
        or (force_host_staged is None and is_accelerator and tier_pin == "host")
        or (is_accelerator and resident_peak > budget)
        or (is_accelerator and force_dq_on)
        or (is_ppm and force_dp_on and (is_accelerator or force_host_staged is True))
    )
    return (True, "host_staged") if should else (False, "fits_device_budget")


def screening_host_staging_plan(
    *,
    n_mu: int,
    n_q: int,
    ranks: int,
    F_bytes: float,
    budget_bytes: float,
    platform: str,
    mode: str = "gn_ppm",
    trs_allowed: bool = True,
    persist_w0: bool = True,
    persist_v: bool = True,
    release_v: bool = True,
    release_w0: bool | None = None,
    contexts_bytes: float = 0.0,
    lu_ws_res_bytes: float = 0.0,
    lu_ws_t2_bytes: float | None = None,
    qc_res: int | None = None,
    host_budget_bytes: float | None = None,
    observing: bool = False,
    diagrams: str = "w_rpa",
    source: str = "compute",
    static_photon: bool = False,
    has_head_channel: bool = False,
    bispinor: bool = False,
    frequency_integration: str = "pole_model",
    nk_full: int | None = None,
    hl_full_bz_probe: bool = False,
    eager_head_fold: bool = False,
    allow_disk_backed_w0: bool = True,
    linalg: str | None = None,
    tiles_mesh: bool = True,
    host_budget_provider=None,
    _force_host_staged: bool | None = None,
    _force_disk_poles: bool | None = None,
    _force_disk_chi0: bool | None = None,
) -> ScreeningHostStagingPlan:
    """Single source of truth deciding resident vs host-staged screening (Tier 2 1-q Dyson)."""
    from .w_dyson import dyson_q_chunk

    ranks_i, n_q_i, _, QM_est = _face_m_qm(n_mu, n_q, ranks)
    n_mu_i = max(0, int(n_mu))
    mode_s = str(getattr(mode, "value", mode)).strip().lower()
    is_ppm = mode_s in ("gn_ppm", "hl_ppm")
    is_hl_full_bz = bool(mode_s == "hl_ppm" and hl_full_bz_probe and nk_full is not None)
    nk_full_i = max(n_q_i, int(nk_full)) if is_hl_full_bz else n_q_i
    F = max(0.0, float(F_bytes))
    budget = max(0.0, float(budget_bytes))
    ctx = max(0.0, float(contexts_bytes))
    from distrib_la import distributed_tile_multiplier, supports_donated_distributed_la
    donated_lu = supports_donated_distributed_la(platform, "solve_lu")
    qc = (
        max(1, min(n_q_i, int(qc_res))) if qc_res is not None
        else dyson_q_chunk(
            n_mu_i, n_q_i, ranks_i, budget, contexts=ctx,
            allocator_room=max(0.0, budget - 2.0 * QM_est - F),
            donate_lu=donated_lu,
        )
    )
    lu_res = max(0.0, float(lu_ws_res_bytes))
    lu_t2 = lu_res if lu_ws_t2_bytes is None else max(0.0, float(lu_ws_t2_bytes))
    M, QM, resident_peak = _estimate_resident_peak(
        n_mu=n_mu_i, n_q=n_q_i, ranks=ranks_i, F_bytes=F, qc_res=qc,
        lu_ws_res_bytes=lu_res, contexts_bytes=ctx,
        mode_s=mode_s, trs_allowed=trs_allowed, persist_w0=persist_w0,
        lu_ws_1q_bytes=lu_t2, linalg=linalg, budget_bytes=budget,
    )
    slab_cap = float(256 << 20)
    persist_stage = min(QM, max(M, slab_cap)) + min(QM, slab_cap)

    panel_cap_t2 = min(2.0 * M, slab_cap)
    lu_mult = distributed_tile_multiplier(platform, "solve_lu")
    if donated_lu:
        dyson_t2_core = max(lu_mult * M + lu_t2, lu_mult * M + panel_cap_t2)
    else:
        dyson_t2_static = max(lu_mult * M + lu_t2, lu_mult * M + panel_cap_t2)
        dyson_t2_core = max(dyson_t2_static, 5.0 * M + lu_t2) if is_ppm else dyson_t2_static
    dyson_t2_dist = dyson_t2_core + F + ctx

    linalg_mode = _resolve_linalg_mode(linalg, ranks_i)
    n2_est = float(ranks_i) * M
    try:
        import distrib_la as _dla
        _single_dist_thresh = float(getattr(_dla, "SINGLE_MATRIX_DISTRIBUTE_BYTES", float(3 << 29)))
    except ImportError:
        _single_dist_thresh = float(3 << 29)
    dyson_t2_local = F + 3.0 * M + 5.0 * n2_est
    t2_local_fits = (
        linalg_mode != "distributed"
        and bool(tiles_mesh)
        and not (n_q_i < ranks_i and 5.5 * n2_est > _single_dist_thresh)
        and (budget <= 0.0 or dyson_t2_local <= budget)
    )
    dyson_t2 = dyson_t2_local if t2_local_fits else dyson_t2_dist

    def _resident(reason: str) -> ScreeningHostStagingPlan:
        return ScreeningHostStagingPlan(
            mode="resident", dyson_tier=0, disk_backed_w0=False, reason=reason,
            resident_peak_bytes=resident_peak, staged_peak_bytes=resident_peak,
            dyson_t2_bytes=dyson_t2, budget_bytes=budget, host_bytes=0.0,
            eager_head_fold=bool(eager_head_fold),
        )

    if _force_host_staged is False:
        return _resident("forced_resident")

    eligible, deny_reason = _supports_host_staged_screening(
        mode_s, screening_diagrams=diagrams, source=source, observing=observing,
        static_photon=static_photon, has_head_channel=has_head_channel,
        bispinor=bispinor, frequency_integration=frequency_integration,
    )
    if not eligible:
        return _resident(deny_reason)

    is_accelerator = (str(platform or "").strip().upper() != "CPU")
    if not is_accelerator and _force_host_staged is not True:
        return _resident("cpu_backend_guard")

    from .mpa.poles import disk_poles_policy
    _dp_pol = disk_poles_policy()
    _force_dp_on = (_force_disk_poles is True) or (_force_disk_poles is None and _dp_pol == "on")
    _force_dp_off = (_force_disk_poles is False) or (_force_disk_poles is None and _dp_pol == "off")
    _tier_pin = collectives.tier_pin_policy()
    _dq_pol = collectives.disk_q_spill_policy()
    _force_dq_on = (_force_disk_chi0 is True) or (_force_disk_chi0 is None and _dq_pol == "on")

    should_stage, stage_reason = _should_host_stage(
        eligible=eligible, is_accelerator=is_accelerator, is_ppm=is_ppm,
        resident_peak=resident_peak, budget=budget, tier_pin=_tier_pin,
        force_host_staged=_force_host_staged, force_dp_on=_force_dp_on, force_dq_on=_force_dq_on,
    )
    if not should_stage:
        return _resident(stage_reason)

    if host_budget_bytes is None and host_budget_provider is not None:
        host_budget_bytes = host_budget_provider()

    dyson_tier = 2
    release_v_eff = bool(release_v)
    release_w0_eff = (not persist_w0) if release_w0 is None else bool(release_w0)
    eager_hf = bool(eager_head_fold)
    gamma_bytes = 0.0 if eager_hf else ((2.0 * M) if is_ppm else 0.0)
    allow_auto_disk = (_tier_pin not in ("gpu", "host"))
    QM_probe = float(nk_full_i) * M if is_hl_full_bz else QM
    ppm_host_need = _screening_host_bytes(
        QM, is_ppm=is_ppm, trs_allowed=trs_allowed, disk_backed_v=False, disk_backed_w0=False,
        m_bytes=M, release_v=release_v_eff, release_w0=release_w0_eff,
        eager_head_fold=eager_hf, disk_backed_chi0=_force_dq_on,
        probe_qm_bytes=QM_probe,
    )
    disk_backed_w0 = bool(
        allow_disk_backed_w0 and allow_auto_disk and persist_w0 and is_ppm
        and host_budget_bytes is not None and ppm_host_need > float(host_budget_bytes)
    )
    chi0_pre_v = min(QM_probe, M + 0.5e9) if _force_dq_on else QM_probe
    pre_v_start_peak = (
        (1.0 + (1.0 if (is_ppm and not disk_backed_w0) else 0.0)) * QM + chi0_pre_v + gamma_bytes
    )
    disk_backed_v = bool(
        allow_auto_disk and persist_v and release_v_eff and is_accelerator
        and host_budget_bytes is not None and pre_v_start_peak > float(host_budget_bytes)
    )
    _v_kept = 0.0 if (disk_backed_v or release_v_eff) else 1.0
    _w0_kept = 0.0 if (disk_backed_w0 or release_w0_eff) else 1.0
    _out_coef = 1.5625 if trs_allowed else 2.5625
    _f_vacate_reserve = F if (budget > 0.0 and dyson_t2 > 0.85 * budget) else 0.0
    pre_poles_end_peak = (
        (_v_kept + _w0_kept) * QM + _out_coef * QM_probe + gamma_bytes + _f_vacate_reserve
    )
    if _force_dp_on:
        disk_backed_poles = bool(is_ppm)
    elif _force_dp_off or (not allow_auto_disk):
        disk_backed_poles = False
    else:
        disk_backed_poles = bool(
            is_ppm and is_accelerator and host_budget_bytes is not None
            and pre_poles_end_peak > float(host_budget_bytes)
        )
    _chi0_live_before = (
        ((0.0 if disk_backed_v else 1.0) + (0.0 if (not is_ppm or disk_backed_w0) else 1.0)) * QM
        + gamma_bytes + _f_vacate_reserve
    )
    disk_backed_chi0 = collectives.should_use_disk_q_spill(
        qm_bytes=QM_probe, host_budget_bytes=host_budget_bytes,
        live_host_bytes=_chi0_live_before, is_cpu=(not is_accelerator), force=_force_disk_chi0,
    )
    staged_persist = 0.0 if disk_backed_w0 else ((M + F + persist_stage) if persist_w0 else 0.0)
    staged_fit = max(dyson_t2, F + M) if is_ppm else dyson_t2
    staged_peak = max(dyson_t2, staged_persist, staged_fit)
    host_bytes = _screening_host_bytes(
        QM, is_ppm=is_ppm, trs_allowed=trs_allowed, disk_backed_v=disk_backed_v,
        disk_backed_w0=disk_backed_w0, m_bytes=M, release_v=release_v_eff,
        release_w0=release_w0_eff, eager_head_fold=eager_hf,
        disk_backed_poles=disk_backed_poles, disk_backed_chi0=disk_backed_chi0, mode=mode_s,
        probe_qm_bytes=QM_probe,
    )
    if _force_host_staged is True:
        reason = f"forced_host_staged(T{dyson_tier})"
    elif _force_host_staged is None and _tier_pin == "host" and not (is_accelerator and resident_peak > budget):
        reason = f"tier_pin_host(T{dyson_tier})"
    elif is_ppm and _force_dp_on and not (is_accelerator and resident_peak > budget):
        reason = f"forced_disk_poles(T{dyson_tier})"
    elif _force_dq_on and not (is_accelerator and resident_peak > budget):
        reason = f"forced_disk_chi0(T{dyson_tier})"
    else:
        reason = f"resident_peak({resident_peak / 1e9:.2f}GB)>budget({budget / 1e9:.2f}GB)->T{dyson_tier}"
    return ScreeningHostStagingPlan(
        mode="host_staged", dyson_tier=dyson_tier, disk_backed_w0=disk_backed_w0,
        reason=reason, resident_peak_bytes=resident_peak, staged_peak_bytes=staged_peak,
        dyson_t2_bytes=dyson_t2, budget_bytes=budget, host_bytes=host_bytes,
        disk_backed_v=disk_backed_v, eager_head_fold=eager_hf,
        disk_backed_poles=disk_backed_poles, disk_backed_chi0=disk_backed_chi0,
    )


def _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, *, sym=None) -> float:
    """Exact per-rank canonical face bytes ``F`` (1x ``psi_nmu`` or 2x ``psi_nmu + psi_mun``)."""
    ranks = max(1, int(mesh_xy.size))
    carrier = getattr(wfns, "green_parent", None) or wfns if wfns is not None else None
    if carrier is not None:
        psi_mun = getattr(carrier, "psi_mun", None)
        psi_nmu = getattr(carrier, "psi_nmu", None)
        if psi_nmu is not None:
            b1 = int(np.prod(psi_nmu.shape)) * int(np.dtype(psi_nmu.dtype).itemsize)
            b0 = int(np.prod(psi_mun.shape)) * int(np.dtype(psi_mun.dtype).itemsize) if psi_mun is not None else 0
            return float(b0 + b1) / float(ranks)
    from runtime.padding import padded_mu_extent
    n_mu = int(getattr(meta, "n_rmu_padded", 0) or padded_mu_extent(int(meta.n_rmu), mesh_xy))
    n_parent = (
        int(sym.nk_red)
        if (sym is not None
            and getattr(sym, "parent_k_domain", "ibz") == "ibz"
            and getattr(sym, "nk_red", None) is not None)
        else int(getattr(meta, "nk_tot", 1))
    )
    nb = max(1, int(getattr(meta, "b_id_4", 0) or getattr(meta, "nb_sigma", 1)) - int(getattr(meta, "b_id_0", 0) or 0))
    ns = max(1, int(getattr(meta, "nspinor", 1)))
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    n_faces = 1 if (px == py and ns != 4) else 2
    return float(n_faces * 16 * n_parent * nb * ns * n_mu) / float(ranks)


def _resident_host_spill_bytes_per_rank(V_q, ranks: int) -> float:
    """Deterministic per-rank host bytes already occupied by a populated ``V_q`` host spill."""
    v_val = getattr(V_q, "values", V_q)
    store = q_store.try_wrap_q_store(getattr(v_val, "store", v_val)) if v_val is not None else None
    if store is None or store.tier != "host" or store.is_deleted():
        return 0.0
    r = max(1, int(ranks))
    raw = store.raw
    if len(store.shape) >= 2 and hasattr(raw, "slot_valid"):
        rows = store.rows if isinstance(store, q_store.QStoreRowView) else range(store.n_q)
        n_pop = sum(1 for q in rows if raw.slot_valid(q))
        if n_pop <= 0:
            return 0.0
        elem_per_q = math.prod(int(dim) for dim in store.shape[1:])
        return float(n_pop * elem_per_q * int(store.dtype.itemsize)) / float(r)
    return float(store.host_resident_bytes()) / float(r)


def screening_host_staging_plan_for_run(
    mode,
    config,
    meta,
    mesh_xy,
    *,
    wfns=None,
    V_q=None,
    sym=None,
    head_channel=None,
    iteration_head_response=None,
    eager_head_fold: bool | None = None,
    tensors_filename: str | None = None,
    budget_bytes: float | None = None,
    release_v: bool | None = None,
    release_w0: bool | None = None,
    allow_disk_backed_w0: bool = True,
    extra_resident_f_bytes: float = 0.0,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    _force_host_staged: bool | None = None,
    _force_disk_poles: bool | None = None,
    _force_disk_chi0: bool | None = None,
) -> ScreeningHostStagingPlan:
    """Resolve :class:`ScreeningHostStagingPlan` for a live GW run (one-shot or SC)."""
    from common.gpu_utils import device_budget_bytes
    from distrib_la import mesh_platform
    from file_io.commit_state import agreed_path_exists
    from lxkit import memory as _mem
    from runtime.padding import padded_mu_extent
    from .gw_config import (
        folds_scalar_head,
        packed_photon_replaces_charge_sigma,
        uses_static_photon_response,
    )
    from .ppm_pipeline import observing_window_source
    from .qsgw_head import can_eagerly_fold_screening_head
    from .w_dyson import dyson_contexts, dyson_lu_workspace, dyson_q_chunk, dyson_room
    from ._screening_io import _disk_v_restart_allowed

    platform = mesh_platform(mesh_xy)
    ranks = max(1, int(mesh_xy.size))
    budget = float(device_budget_bytes()) if budget_bytes is None else float(budget_bytes)

    mode_s = str(getattr(mode, "value", mode)).strip().lower()
    nk_full = int(getattr(meta, "nk_tot", 1))
    v_val = getattr(V_q, "values", V_q)
    if v_val is not None and hasattr(v_val, "shape") and len(v_val.shape) == 3:
        n_q = int(v_val.shape[0])
        n_mu = int(v_val.shape[1])
    else:
        n_q = (
            int(np.asarray(sym.q_irr_full_idx).shape[0])
            if (sym is not None and getattr(sym, "q_irr_full_idx", None) is not None)
            else nk_full
        )
        n_mu = int(padded_mu_extent(int(meta.n_rmu), mesh_xy))

    f_bytes_fn = _scr_hook("_wfns_face_bytes_per_rank", _wfns_face_bytes_per_rank)
    F_bytes = f_bytes_fn(wfns, meta, mesh_xy, sym=sym) + max(0.0, float(extra_resident_f_bytes))
    trs_allowed = bool(getattr(sym, "trs_allowed", True)) if sym is not None else True
    _tensors_exist = agreed_path_exists(tensors_filename, mesh=mesh_xy) if tensors_filename is not None else True
    persist_w0 = (
        _scr_hook("driver_persists_w0", driver_persists_w0)(mode, config)
        and bool(getattr(config, "write_restart_tensors", True))
        and _tensors_exist
    )
    dv_allowed_fn = _scr_hook("_disk_v_restart_allowed", _disk_v_restart_allowed)
    persist_v = (
        bool(dv_allowed_fn(config, tensors_filename) and _tensors_exist)
        if tensors_filename is not None
        else dv_allowed_fn(config, None)
    )
    diagrams = coerce_screening_diagrams(
        getattr(getattr(config, "screening", None), "diagrams", ScreeningDiagrams.W_RPA)
    )
    source = str(getattr(getattr(config, "screening", None), "source", "compute"))
    static_photon = bool(uses_static_photon_response(config))
    has_hc = head_channel is not None and str(getattr(head_channel, "mode", "off")) != "off"

    from distrib_la import supports_donated_distributed_la
    from lxkit import leg_for_platform
    ctx_term = dyson_contexts(platform) if ranks > 1 else _mem.Term()
    run_info = _mem.run()
    leg = leg_for_platform(platform)
    has_ext_ctx = bool(
        ranks > 1
        and leg.accelerator
        and (
            float(getattr(leg, "distributed_context", (0.0, ""))[0] or 0.0) > 0.0
            or float(getattr(leg, "second_context", (0.0, ""))[0] or 0.0) > 0.0
        )
    )
    sec_ctx = float(run_info.get("second_context", 0.0)) if has_ext_ctx else 0.0
    opened_ctx = float(run_info.get("distributed_context_bytes", 0.0)) if has_ext_ctx else 0.0
    ctx_bytes = float(ctx_term.fixed) + sec_ctx + opened_ctx
    dyson_budget = max(0.0, budget - sec_ctx - opened_ctx)
    qm_bytes = 16.0 * float(n_q) * float(n_mu) * float(n_mu) / float(ranks)
    alloc_room_res = max(0.0, dyson_budget - 2.0 * qm_bytes - F_bytes)
    alloc_room_t2 = max(0.0, dyson_budget - F_bytes)
    qc_res = dyson_q_chunk(
        n_mu, n_q, ranks, dyson_budget, contexts=float(ctx_term.fixed),
        allocator_room=alloc_room_res,
        donate_lu=supports_donated_distributed_la(leg, "solve_lu"),
    )
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])

    def _safe_lu_ws(tier: int) -> float:
        if ranks <= 1 or not leg.accelerator:
            return 0.0
        try:
            rm = dyson_room(
                n_mu, n_q, ranks, dyson_budget, float(ctx_term.fixed),
                allocator_room=(alloc_room_res if tier == 0 else alloc_room_t2),
                q_chunk=(qc_res if tier == 0 else 1), host_staged_tier=tier,
            )
            return float(dyson_lu_workspace(n_mu, px, py, platform=platform, room=rm).at(ranks))
        except (ValueError, RuntimeError):
            return 0.0

    _obs = observing_window_source()
    _lu_ws_res, _lu_ws_t2 = _safe_lu_ws(0), _safe_lu_ws(2)
    _bispinor_run = bool(getattr(config, "bispinor", False))
    _freq_int_run = str(
        getattr(getattr(config, "sigma", None), "frequency_integration", "pole_model")
    ).strip().lower()
    _linalg_run = _resolve_linalg_mode(None, ranks)

    def _resolve_host_budget() -> float:
        if stage_plan is not None:
            return float(stage_plan.host_budget_bytes)
        from runtime.aot_memory import agreed_chunk as _agreed_chunk
        _v_live_agreed = float(-_agreed_chunk(-int(round(_resident_host_spill_bytes_per_rank(V_q, ranks)))))
        return float(_stage_plan_mod.resolve_host_budget(
            "screening.host_staging",
            prior_resident_host_bytes=int(round(0.9 * max(0.0, _v_live_agreed))),
        ))

    _qp_s = str(
        getattr(getattr(config, "qp_solver", None), "value", getattr(config, "qp_solver", ""))
    ).strip().lower()
    release_v_eff = (
        ((not _obs) and (_qp_s != "self_consistent") and (mode_s != "cohsex"))
        if release_v is None else bool(release_v)
    )
    release_w0_eff = (not persist_w0) if release_w0 is None else bool(release_w0)
    if eager_head_fold is not None:
        eager_hf_eff = bool(eager_head_fold)
    elif iteration_head_response is not None:
        eager_hf_eff = bool(can_eagerly_fold_screening_head(iteration_head_response, config))
    else:
        try:
            eager_hf_eff = bool(
                folds_scalar_head(config) and not packed_photon_replaces_charge_sigma(config)
            )
        except (AttributeError, TypeError, ValueError):
            eager_hf_eff = False

    return screening_host_staging_plan(
        n_mu=n_mu, n_q=n_q, ranks=ranks, F_bytes=F_bytes, budget_bytes=budget,
        platform=platform, mode=mode, trs_allowed=trs_allowed, persist_w0=persist_w0,
        persist_v=persist_v, release_v=release_v_eff, release_w0=release_w0_eff,
        contexts_bytes=ctx_bytes, lu_ws_res_bytes=_lu_ws_res, lu_ws_t2_bytes=_lu_ws_t2,
        qc_res=qc_res, host_budget_bytes=None, host_budget_provider=_resolve_host_budget,
        observing=_obs, diagrams=diagrams, source=source, static_photon=static_photon,
        has_head_channel=has_hc, bispinor=_bispinor_run, frequency_integration=_freq_int_run,
        nk_full=nk_full, eager_head_fold=eager_hf_eff,
        allow_disk_backed_w0=bool(allow_disk_backed_w0), linalg=_linalg_run,
        _force_host_staged=_force_host_staged, _force_disk_poles=_force_disk_poles,
        _force_disk_chi0=_force_disk_chi0,
    )


def should_vacate_psi_faces_for_class2(
    *,
    f_bytes: float,
    estimated_peak_with_f: float,
    budget_bytes: float,
    platform: str,
    mesh_shape: tuple[int, int],
    host_avail_bytes: float | None = None,
    pending_host_growth_bytes: float = 0.0,
    green_left_active: bool = False,
    layout: str = "face",
    room_bytes: float | None = None,
    threshold: float = 0.85,
    has_psi_mun: bool = True,
    _force: bool | None = None,
) -> bool:
    """Decide whether to vacate idle canonical ``psi`` face(s) across a Class II stage."""
    if _force is False:
        return False
    f_b = float(f_bytes)
    if f_b <= 0.0 or green_left_active or str(layout or "face").strip().lower() != "face":
        return False
    if int(mesh_shape[0]) != int(mesh_shape[1]):
        return False
    if _force is True:
        return True
    if str(platform or "").strip().upper() == "CPU":
        return False
    budget, peak_f = float(budget_bytes), float(estimated_peak_with_f)
    needs_room = (budget > 0.0 and peak_f > float(threshold) * budget) or (
        room_bytes is not None and (peak_f - f_b) > float(room_bytes)
    )
    if not needs_room:
        return False
    spill_f = (0.5 if has_psi_mun else 1.0) * f_b
    if host_avail_bytes is not None:
        headroom = float(host_avail_bytes) - max(0.0, float(pending_host_growth_bytes))
        if headroom < spill_f:
            return False
    return True


def psi_face_bytes_per_rank(carrier_or_wfns, mesh_xy) -> float:
    """Live per-rank GPU bytes of ``psi_nmu`` (+ optional ``psi_mun``) on a carrier/bundle."""
    if carrier_or_wfns is None or mesh_xy is None:
        return 0.0
    gp = getattr(carrier_or_wfns, "green_parent", None)
    carrier = (
        gp if (gp is not None
               and getattr(carrier_or_wfns, "psi_nmu", None) is None
               and getattr(carrier_or_wfns, "psi_mun", None) is None)
        else carrier_or_wfns
    )
    ranks = max(1, int(mesh_xy.size))
    total = sum(
        int(np.prod(arr.shape)) * int(np.dtype(arr.dtype).itemsize)
        for attr in ("psi_nmu", "psi_mun")
        if isinstance((arr := getattr(carrier, attr, None)), jax.Array) and not arr.is_deleted()
    )
    return float(total) / float(ranks)


@contextlib.contextmanager
def vacate_psi_faces_for_class2(
    carrier_or_wfns,
    mesh_xy,
    *,
    estimated_peak_with_f: float,
    budget_bytes: float | None = None,
    host_avail_bytes: float | None = None,
    pending_host_growth_bytes: float = 0.0,
    room_bytes: float | None = None,
    stage_label: str = "Class II",
    threshold: float = 0.85,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    _force: bool | None = None,
):
    """Context manager vacating idle ``psi`` face(s) across a Class II GPU stage."""
    if carrier_or_wfns is None or mesh_xy is None:
        yield False
        return
    gp = getattr(carrier_or_wfns, "green_parent", None)
    if gp is not None:
        if (getattr(carrier_or_wfns, "psi_nmu", None) is not None
                or getattr(carrier_or_wfns, "psi_mun", None) is not None):
            yield False
            return
        carrier = gp
    else:
        carrier = carrier_or_wfns

    psi_nmu = getattr(carrier, "psi_nmu", None)
    psi_mun = getattr(carrier, "psi_mun", None)
    if not isinstance(psi_nmu, jax.Array) or psi_nmu.is_deleted():
        yield False
        return
    has_psi_mun = psi_mun is not None
    if has_psi_mun and (not isinstance(psi_mun, jax.Array) or psi_mun.is_deleted()):
        yield False
        return
    nmu_spec = getattr(getattr(psi_nmu, "sharding", None), "spec", None)
    mun_spec = getattr(getattr(psi_mun, "sharding", None), "spec", None) if has_psi_mun else None
    if nmu_spec != P(None, "x", None, "y") or (has_psi_mun and mun_spec != P(None, None, "x", "y")):
        yield False
        return

    from common.gpu_utils import device_budget_bytes
    from distrib_la import mesh_platform

    platform = mesh_platform(mesh_xy)
    mesh_shape = (int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"]))
    ranks = max(1, int(mesh_xy.size))
    b_nmu = int(np.prod(psi_nmu.shape)) * int(np.dtype(psi_nmu.dtype).itemsize)
    b_mun = int(np.prod(psi_mun.shape)) * int(np.dtype(psi_mun.dtype).itemsize) if has_psi_mun else 0
    f_bytes = float(b_nmu + b_mun) / float(ranks)
    host_spill_bytes = float(b_nmu) / float(ranks)
    budget = (
        (0.0 if budget_bytes is None else float(budget_bytes))
        if _force is True
        else (float(device_budget_bytes()) if budget_bytes is None else float(budget_bytes))
    )
    vacate_kw = dict(
        f_bytes=f_bytes,
        estimated_peak_with_f=estimated_peak_with_f,
        budget_bytes=budget,
        platform=platform,
        mesh_shape=mesh_shape,
        pending_host_growth_bytes=pending_host_growth_bytes,
        green_left_active=(
            getattr(carrier, "green_left", None) is not None
            or getattr(carrier, "green_right", None) is not None
        ),
        layout=str(getattr(carrier, "layout", "face")),
        room_bytes=room_bytes,
        threshold=threshold,
        has_psi_mun=has_psi_mun,
        _force=_force,
    )
    if _force is True:
        h_avail = host_avail_bytes
    else:
        # Short-circuit cheap local checks BEFORE collective host_bytes_per_process!
        if not should_vacate_psi_faces_for_class2(host_avail_bytes=None, **vacate_kw):
            yield False
            return
        h_avail = (
            float(_stage_plan_mod.resolve_host_budget(
                "screening.vacate_psi_faces", stage_plan=stage_plan, host_fraction=0.85,
            ))
            if (host_avail_bytes is None and str(platform).upper() != "CPU")
            else host_avail_bytes
        )
    if not should_vacate_psi_faces_for_class2(host_avail_bytes=h_avail, **vacate_kw):
        yield False
        return

    nmu_ref, mun_ref = [psi_nmu], [psi_mun]
    del psi_nmu, psi_mun
    nmu_spill = None
    mun_dropped = False
    try:
        with timing.section("vacate_F.spill"):
            nmu_spill = collectives.spill_to_host(nmu_ref[0], delete=True)
        carrier.psi_nmu = None
        nmu_ref[0] = None
        if has_psi_mun:
            carrier.psi_mun = None
            mun_arr = mun_ref[0]
            mun_ref[0] = None
            if hasattr(mun_arr, "delete") and not mun_arr.is_deleted():
                mun_arr.delete()
            del mun_arr
            mun_dropped = True
        log.info(
            f"  [vacate_F] vacated idle psi face{'s' if has_psi_mun else ''} "
            f"(-{f_bytes / 1e9:.2f} GB GPU, +{host_spill_bytes / 1e9:.2f} GB host) "
            f"across {stage_label}"
        )
        yield True
    finally:
        active_exc = sys.exc_info()[1]
        is_oom_or_fatal = active_exc is not None and (
            not isinstance(active_exc, Exception)
            or isinstance(active_exc, MemoryError)
            or "RESOURCE_EXHAUSTED" in str(active_exc).upper()
            or "OUT OF MEMORY" in str(active_exc).upper()
        )
        if is_oom_or_fatal or (active_exc is not None and jax.process_count() > 1):
            if nmu_spill is not None:
                collectives.release_host_spill(nmu_spill)
                nmu_spill = None
            if nmu_ref[0] is not None and carrier.psi_nmu is None:
                carrier.psi_nmu = nmu_ref[0]
            if mun_ref[0] is not None and carrier.psi_mun is None:
                carrier.psi_mun = mun_ref[0]
        else:
            try:
                with timing.section("vacate_F.restore"):
                    if nmu_spill is not None:
                        restored_nmu = collectives.restore_from_host(nmu_spill, consume=True)
                        nmu_spill = None
                        jax.block_until_ready(restored_nmu)
                    else:
                        restored_nmu = nmu_ref[0]
                    carrier.psi_nmu = restored_nmu
                    if has_psi_mun:
                        if not mun_dropped and mun_ref[0] is not None and not mun_ref[0].is_deleted():
                            carrier.psi_mun = mun_ref[0]
                        elif restored_nmu is not None and not restored_nmu.is_deleted():
                            from file_io.restart_bundle import _psi_nmu_to_mun_program
                            rebuilt_mun = _psi_nmu_to_mun_program(mesh_xy, mun_spec)(restored_nmu)
                            jax.block_until_ready(rebuilt_mun)
                            carrier.psi_mun = rebuilt_mun
                    else:
                        carrier.psi_mun = None
            except BaseException as restore_exc:
                if nmu_spill is not None:
                    collectives.release_host_spill(nmu_spill)
                    nmu_spill = None
                if active_exc is not None:
                    from common.log import message as _log_msg
                    log.warning(
                        f"  [vacate_F] suppressed secondary {type(restore_exc).__name__} "
                        f"during restore while unwinding {type(active_exc).__name__}: {restore_exc}",
                        extra=_log_msg(
                            "vacate_f_restore_suppressed",
                            found=("secondary restore error", f"{type(restore_exc).__name__}: {restore_exc}"),
                            lines=(f"suppressed while unwinding {type(active_exc).__name__}",),
                        ),
                    )
                else:
                    raise
