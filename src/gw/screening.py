"""Screening-frequency planner + executor.

Each Σ scheme declares the (ω, role) pairs at which W must be available;
a generic :func:`compute_screening` turns that declaration into a
``{role → W_q}`` dict that the Σ build consumes.  Decouples *which* W's
are needed from *how* Σ is built so adding a new self-energy scheme is
a two-line change:

    1. Extend :func:`screening_requests_for` with the (ω, role) tuples
       the new scheme needs.
    2. Add a dispatch case in :func:`gw.sigma_dispatch.compute_sigma_xc`
       that reads ``W_by_role[role]`` and produces a
       :class:`~gw.sigma_dispatch.SigmaResult`.

No retrofitting of the SC iteration map or main driver is required.

Conventional roles
------------------
``"static"``  W(ω = 0).  Universal — every screened scheme needs it.
``"probe"``   Probe-frequency W for two-point fits:

              * GN-PPM:  ω = i · ω_p   (imag axis)
              * HL-PPM:  Ω = ω_p       (real axis, above all transitions)

Future schemes will introduce their own role labels (e.g.
``"imag_<i>"`` for full-imaginary-axis CD, or ``"real_grid"`` for direct
real-axis Σ on a frequency mesh).  Roles are symbolic — the Σ builder
looks them up by string, so no enum/registry retrofit is needed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import sys

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives, jax_profile, q_store, stage_plan as _stage_plan_mod
from common.log import get_logger

log = get_logger(__name__)

import common.timing as timing
from . import quadrature_log
from .gw_config import (
    ComputeMode, ScreeningDiagrams, coerce_screening_diagrams,
    uses_bare_transverse_tangential,
    uses_full_bispinor_tangential,
)


# ---------------------------------------------------------------------------
# Stage cadence — the screening stage is not allowed to be silent
# ---------------------------------------------------------------------------
# Everything between the end of the ζ-fit and the first ``Started
# sigma[...]`` line used to print NOTHING: the χ₀ build, the Dyson solve
# and — for the dynamic modes — the *entire* probe-ω W ran with no output
# at all, so a healthy run was indistinguishable from a hang (paid for
# three times: AC.2, AF.4c, the 2.5 h silent c2406 screening stage).
#
# The cadence uses the unified timing infrastructure. Potentially long
# compile/build/solve phases announce entry and exit; cheap slices, unfolds
# and gates are measured in the final tree without printing two lines on every
# self-consistency iteration. ``LoopProgress`` supplies cadence over the W
# roles themselves. Print-only: no array is touched.


# ---------------------------------------------------------------------------
# Request type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScreeningRequest:
    """One W evaluation a Σ scheme needs.

    Attributes
    ----------
    omega_ry : complex
        Frequency at which W must be available, in Rydberg.  Pure real
        (``omega_ry.imag == 0``) lands on the real axis;
        pure imaginary on the Matsubara/Wick-rotated axis.  Both branches
        are supported by :func:`compute_screening` via the existing
        ``build_real_quadrature`` / ``build_imag_quadrature`` helpers in
        :mod:`gw.minimax_screening`.
    role : str
        Symbolic label the Σ builder uses to look up this W in the
        screening output dict.  See module docstring for conventions.
    """

    omega_ry: complex
    role: str


# ---------------------------------------------------------------------------
# Automatic GPU budget trigger & CPU backend guard (zero manual switches)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScreeningHostStagingPlan:
    """Automatic host-staging plan shared by runtime screening and preflight memory planning.

    ``mode`` is ``"resident"`` (incumbent bit-identical path) or ``"host_staged"``.
    ``dyson_tier`` is ``0`` (resident) or ``2`` (both ``V_q`` and ``chi0`` on
    ``QHostSpill``, strictly 1-q Dyson solve).  ``disk_backed_w0`` is True when
    the live host-RAM working set (``3 * QM`` for PPM: ``V_host + W0_host +
    chi0_probe_host``) exceeds the per-process host RAM budget and ``persist_w0``
    is active so ``W0_qmunu`` streams directly from GPU into the restart HDF5
    file during static 1-q Dyson (0 B ``W0_host`` resident in RAM, eliminating
    D2H/H2D round-trips).
    ``disk_backed_v`` is True when ``2 * QM`` still exceeds the per-process host
    RAM budget and ``V_qmunu`` is already persisted on disk in the restart HDF5
    file, releasing ``V_op_host`` and streaming 1-q ``V_qmunu`` from disk so
    static screening holds only ``1 * QM`` in host RAM.
    ``disk_backed_poles`` is True when retaining fitted GN/HL-PPM poles
    (``Omega``, ``B``, ``valid_mask``, optional ``B_odd`` = ``1.5625 * QM`` or
    ``2.5625 * QM``) in Host RAM would push peak Host RAM past budget; fitted
    poles then stream directly into a scratch :class:`gw.mpa.poles.DiskPoleStore`
    via shared ``SlabIO`` (``0 B`` full-pole host retention across screening
    and ``Sigma_c``).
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


#: Single source of truth for scalar compute modes eligible for host-staged
#: screening (1-q ``VSource`` / ``DiskVStaticSource`` / ``QHostSpill`` /
#: ``QDiskSpill`` / ``F``-vacation).  Explicitly excludes WBSE
#: (``screening_diagrams != W_RPA``), bispinor/4-current routes, contour
#: deformation, and legacy elementwise MPA.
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
    """Single source of truth deciding whether a run supports host-staged screening.

    Returns ``(eligible, reason)`` where ``reason`` is ``""`` when eligible or a
    short stable code explaining why host staging is disabled (strictly ``False``
    for ``W_BSE``/WBSE, bispinor/4-current, static photon, observing windows,
    contour deformation, head-channel overrides, or unsupported modes).
    """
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
) -> float:
    """Per-rank live host-RAM peak (bytes) for host-staged screening.

    Includes:
    - Static / probe-start live set ``(v_live + w0_live) * QM + chi0_live`` where
      ``chi0_live = min(QM, 1*M + 0.5 GB)`` when ``disk_backed_chi0=True``
      (:class:`file_io.slab_io.QDiskSpill`, O(1) in ``n_q``) else ``QM``
    - Probe-end live set ``(v_kept + w0_kept + out_coef) * QM`` where non-releasable
      ``V_host`` (``release_v=False``, e.g. QSGW) or ``W0_host`` (``release_w0=False``)
      remains resident alongside ``Omega + B + valid`` (``+ a_odd`` when ``not trs_allowed``;
      ``out_coef = 0.0`` when ``disk_backed_poles=True`` streams poles straight to disk).
      For ``mode == "tangential"``, ``pole_host = 0`` (low-rank tangential factors are
      ~0.03 GB GPU-resident, zero dense PPM pole store).
    - Retained ``q = Gamma`` rows ``W0_gamma + W_probe_gamma = +2 * M`` when ``is_ppm``
      and ``not eager_head_fold`` (0 B when eager GPU q=0 head-wing fold is active).
    """
    mode_s = "" if mode is None else str(getattr(mode, "value", mode)).strip().lower()
    eff_ppm = bool(is_ppm) and (mode_s != "tangential")
    v_live = 0.0 if disk_backed_v else 1.0
    chi0_live = (
        min(float(qm_bytes), float(m_bytes) + 0.5e9)
        if disk_backed_chi0 else float(qm_bytes)
    )
    if eff_ppm:
        w0_live = 0.0 if disk_backed_w0 else 1.0
        v_kept = 0.0 if (disk_backed_v or release_v) else 1.0
        w0_kept = 0.0 if (disk_backed_w0 or release_w0) else 1.0
        out_coef = 0.0 if disk_backed_poles else (1.5625 if trs_allowed else 2.5625)
        start_peak = (v_live + w0_live) * float(qm_bytes) + chi0_live
        end_peak = (v_kept + w0_kept + out_coef) * float(qm_bytes)
        gamma_bytes = 0.0 if eager_head_fold else 2.0 * float(m_bytes)
        return max(start_peak, end_peak) + gamma_bytes
    return v_live * float(qm_bytes) + chi0_live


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
    """Single source of truth for per-rank ``(M, QM, resident_peak)`` in tangential screening.

    Decoupled from GN-PPM's all-q Dyson formula (which holds ``2*QM + W0 + Wci``):
    tangential screening holds ``H`` (``QM``) + ``F`` + one sample's ``qwidth``
    ``(chi, dchi)`` pair (``2 * qwidth * M``) + solve workspace
    ``max(lu_ws(1), 2 * M)`` + native contexts ``ctx``.  When
    ``linalg != "distributed"``, compares against the zero-context local route
    (``5 * ranks * M`` workspace, 0 ``ctx``) matching
    :func:`gw.stage_inventory.effective_linalg_resident_peak`.
    """
    from lxkit import memory as _mem

    ranks_i = max(1, int(ranks))
    n_mu_i = max(0, int(n_mu))
    n_q_i = max(1, int(n_q))
    M = 16.0 * float(n_mu_i) * float(n_mu_i) / float(ranks_i)
    QM = float(n_q_i) * M
    F = max(0.0, float(F_bytes))
    lu = max(0.0, float(lu_ws_bytes))
    ctx = max(0.0, float(contexts_bytes))
    qw = n_q_i if qwidth is None else max(1, min(n_q_i, int(qwidth)))
    dist_peak = QM + F + float(2 * qw) * M + max(lu, 2.0 * M) + ctx
    if linalg is None:
        linalg_mode = "distributed" if (_mem.force_distributed_la() and ranks_i > 1) else "auto"
    else:
        linalg_mode = str(linalg).strip().lower()
    if linalg_mode != "distributed":
        local_peak = QM + F + float(2 * qw) * M + 5.0 * float(ranks_i) * M
        if budget_bytes is None or float(budget_bytes) <= 0.0 or local_peak <= float(budget_bytes):
            return M, QM, min(local_peak, dist_peak)
    return M, QM, dist_peak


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
    """Shared per-rank ``(M, QM, resident_peak)`` for batched tangential Coulomb roots.

    Mirrors :func:`tangential_resident_peak_bytes`: distributed-face holds
    ``F + QM + 4 * M + lu_ws + ctx`` while round-chunked local-batch holds
    ``F + 2 * QM + 5.5 * ranks * M`` (zero cuSOLVERMp context).  When
    ``linalg != "distributed"``, compares against the zero-context local route
    before charging ``ctx``.
    """
    from lxkit import memory as _mem

    ranks_i = max(1, int(ranks))
    n_mu_i = max(0, int(n_mu))
    n_q_i = max(1, int(n_q))
    M = 16.0 * float(n_mu_i) * float(n_mu_i) / float(ranks_i)
    QM = float(n_q_i) * M
    F = max(0.0, float(F_bytes))
    lu = max(0.0, float(lu_ws_bytes))
    ctx = max(0.0, float(contexts_bytes))
    dist_peak = F + QM + 4.0 * M + lu + ctx
    if linalg is None:
        linalg_mode = "distributed" if (_mem.force_distributed_la() and ranks_i > 1) else "auto"
    else:
        linalg_mode = str(linalg).strip().lower()
    if linalg_mode != "distributed":
        local_peak = F + 2.0 * QM + 5.5 * float(ranks_i) * M
        if budget_bytes is None or float(budget_bytes) <= 0.0 or local_peak <= float(budget_bytes):
            return M, QM, min(local_peak, dist_peak)
    return M, QM, dist_peak


def tangential_stage4_ritz_1q_ws(mu: int, px: int, py: int) -> tuple[int, float]:
    """Shared Stage 4 (tangential pole fit) ``(r_est, ritz_1q_ws)`` per-rank bytes.

    Used by both :mod:`gw.tangential_screening` (runtime ``vacate_psi_faces_for_class2``)
    and :mod:`common.memory_plan` so the empirical ``20 * M`` floor for ``mu > 256``
    (stacked multi-frequency Gram + passivity ``eigh`` lower bound) is identical
    in planner and runtime.
    """
    mu_i = max(1, int(mu))
    px_i, py_i = max(1, int(px)), max(1, int(py))
    ranks = px_i * py_i
    m_bytes = 16.0 * float(mu_i) * float(mu_i) / float(ranks)
    r_est = (
        mu_i if mu_i <= 256
        else min(mu_i, max(64, (mu_i // 4 // max(px_i, py_i)) * max(px_i, py_i)))
    )
    r_est = max(1, int(r_est))
    ritz_1q_ws = float((4 * r_est * r_est + 2 * mu_i * r_est) * 16) / float(ranks) + float(32 << 20)
    if mu_i >= 4096:
        ritz_1q_ws = max(ritz_1q_ws, 20.0 * m_bytes)
    elif mu_i > 256:
        ritz_1q_ws = max(ritz_1q_ws, 4.0 * m_bytes)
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
    from lxkit import memory as _mem

    ranks_i = max(1, int(ranks))
    n_mu_i = max(0, int(n_mu))
    n_q_i = max(1, int(n_q))
    is_ppm = (mode_s == "gn_ppm")
    M = 16.0 * float(n_mu_i) * float(n_mu_i) / float(ranks_i)
    QM = float(n_q_i) * M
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
    if linalg is None:
        linalg_mode = "distributed" if (_mem.force_distributed_la() and ranks_i > 1) else "auto"
    else:
        linalg_mode = str(linalg).strip().lower()
    if linalg_mode != "distributed":
        # Match gw.w_dyson.dyson_route_prices local route (3*QM + 5*n^2 + F, zero cuSOLVERMp ctx)
        # and gw.stage_inventory.effective_linalg_resident_peak.
        local_dyson = 3.0 * QM + 5.0 * float(ranks_i) * M + F
        if budget_bytes is not None and float(budget_bytes) > 0.0 and local_dyson > float(budget_bytes):
            resident_dyson = dist_dyson
        else:
            resident_dyson = min(local_dyson, dist_dyson)
    else:
        resident_dyson = dist_dyson
    resident_persist = (
        (float(1 + n_w_persist) * QM + F + persist_stage) if persist_w0 else 0.0
    )
    # Account for W_static_arr (+1*QM) beside resident GN-PPM poles during invalid_static / Sigma_c.
    resident_fit = (
        ((4.5625 if trs_allowed else 5.5625) * QM + F + M) if is_ppm else 0.0
    )
    resident_peak = max(resident_dyson, resident_persist, resident_fit)
    return M, QM, resident_peak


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
    if not should:
        return False, "fits_device_budget"
    return True, "host_staged"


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
    eager_head_fold: bool = False,
    allow_disk_backed_w0: bool = True,
    linalg: str | None = None,
    tiles_mesh: bool = True,
    host_budget_provider=None,
    _force_host_staged: bool | None = None,
    _force_disk_poles: bool | None = None,
    _force_disk_chi0: bool | None = None,
) -> ScreeningHostStagingPlan:
    """Single source of truth deciding resident vs host-staged screening (Tier 2 1-q Dyson).

    Hard CPU guard: when ``platform.upper() == "CPU"``, ALWAYS returns
    ``mode="resident"`` (since host RAM == device RAM on CPU) unless the internal
    test-only override ``_force_host_staged=True`` is explicitly passed.
    """
    from .w_dyson import dyson_q_chunk

    ranks_i = max(1, int(ranks))
    n_mu_i = max(0, int(n_mu))
    mode_s = str(getattr(mode, "value", mode)).strip().lower()
    is_ppm = (mode_s == "gn_ppm")
    n_q_i = max(1, int(n_q))
    F = max(0.0, float(F_bytes))
    budget = max(0.0, float(budget_bytes))
    ctx = max(0.0, float(contexts_bytes))
    M_est = 16.0 * float(n_mu_i) * float(n_mu_i) / float(ranks_i)
    QM_est = float(n_q_i) * M_est

    is_cuda_plat = str(platform or "").strip().upper() == "CUDA"
    qc = (max(1, min(n_q_i, int(qc_res))) if qc_res is not None
          else dyson_q_chunk(
              n_mu_i, n_q_i, ranks_i, budget, contexts=ctx,
              allocator_room=max(0.0, budget - 2.0 * QM_est - F),
              donate_lu=is_cuda_plat,
          ))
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

    # Tier 2 1-q Dyson actual Phase 1 (A-build with panel_cap = 256 MiB) / Phase 2 (LU):
    #   CUDA (in-place donated solve_lu, zero C++ transpose scratch):
    #     Static / Probe / Tangential: max(3.0*M + lu_t2, 3.0*M + min(2.0*M, 256 MiB))
    #   ROCm / non-donated:
    #     Static / Tangential: max(4.0*M + lu_t2, 4.0*M + min(2.0*M, 256 MiB))
    #     Probe (PPM, V_c kept live): 5.0*M + lu_t2
    panel_cap_t2 = min(2.0 * M, slab_cap)
    if is_cuda_plat:
        dyson_t2_core = max(3.0 * M + lu_t2, 3.0 * M + panel_cap_t2)
    else:
        dyson_t2_static = max(4.0 * M + lu_t2, 4.0 * M + panel_cap_t2)
        dyson_t2_core = (
            max(dyson_t2_static, 5.0 * M + lu_t2) if is_ppm else dyson_t2_static
        )
    dyson_t2_dist = dyson_t2_core + F + ctx
    # Tier-2 local-batch Dyson (0 B cuSOLVERMp ctx, 0 B relabeled LU):
    # holds F + 3*M + 5*n^2 when linalg != "distributed", mesh-tiled, and
    # not blocked by the small-q single-matrix distribute threshold.
    from lxkit import memory as _lx_mem
    linalg_mode = (
        ("distributed" if (_lx_mem.force_distributed_la() and ranks_i > 1) else "auto")
        if linalg is None else str(linalg).strip().lower()
    )
    n2_est = float(ranks_i) * M
    single_ws_est = 5.5 * n2_est
    try:
        import distrib_la as _dla
        _single_dist_thresh = float(getattr(_dla, "SINGLE_MATRIX_DISTRIBUTE_BYTES", float(3 << 29)))
    except ImportError:
        _single_dist_thresh = float(3 << 29)
    dyson_t2_local = F + 3.0 * M + 5.0 * n2_est
    t2_local_fits = (
        linalg_mode != "distributed"
        and bool(tiles_mesh)
        and not (n_q_i < ranks_i and single_ws_est > _single_dist_thresh)
        and (budget <= 0.0 or dyson_t2_local <= budget)
    )
    dyson_t2 = dyson_t2_local if t2_local_fits else dyson_t2_dist

    def _resident(reason: str) -> ScreeningHostStagingPlan:
        return ScreeningHostStagingPlan(
            mode="resident",
            dyson_tier=0,
            disk_backed_w0=False,
            reason=reason,
            resident_peak_bytes=resident_peak,
            staged_peak_bytes=resident_peak,
            dyson_t2_bytes=dyson_t2,
            budget_bytes=budget,
            host_bytes=0.0,
            eager_head_fold=bool(eager_head_fold),
        )

    if _force_host_staged is False:
        return _resident("forced_resident")

    eligible, deny_reason = _supports_host_staged_screening(
        mode_s,
        screening_diagrams=diagrams,
        source=source,
        observing=observing,
        static_photon=static_photon,
        has_head_channel=has_head_channel,
        bispinor=bispinor,
        frequency_integration=frequency_integration,
    )
    if not eligible:
        return _resident(deny_reason)

    is_accelerator = str(platform or "").strip().upper() != "CPU"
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
        eligible=eligible,
        is_accelerator=is_accelerator,
        is_ppm=is_ppm,
        resident_peak=resident_peak,
        budget=budget,
        tier_pin=_tier_pin,
        force_host_staged=_force_host_staged,
        force_dp_on=_force_dp_on,
        force_dq_on=_force_dq_on,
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
    ppm_host_need = _screening_host_bytes(
        QM,
        is_ppm=is_ppm,
        trs_allowed=trs_allowed,
        disk_backed_v=False,
        disk_backed_w0=False,
        m_bytes=M,
        release_v=release_v_eff,
        release_w0=release_w0_eff,
        eager_head_fold=eager_hf,
        disk_backed_chi0=_force_dq_on,
    )
    disk_backed_w0 = bool(
        allow_disk_backed_w0
        and allow_auto_disk
        and persist_w0
        and is_ppm
        and host_budget_bytes is not None
        and ppm_host_need > float(host_budget_bytes)
    )
    chi0_pre_v = min(QM, M + 0.5e9) if _force_dq_on else QM
    pre_v_start_peak = (
        (1.0 + (1.0 if (is_ppm and not disk_backed_w0) else 0.0)) * QM
        + chi0_pre_v
        + gamma_bytes
    )
    disk_backed_v = bool(
        allow_auto_disk
        and persist_v
        and release_v_eff
        and is_accelerator
        and host_budget_bytes is not None
        and pre_v_start_peak > float(host_budget_bytes)
    )
    _v_kept = 0.0 if (disk_backed_v or release_v_eff) else 1.0
    _w0_kept = 0.0 if (disk_backed_w0 or release_w0_eff) else 1.0
    _out_coef = 1.5625 if trs_allowed else 2.5625
    # Bug 3 fix: reserve vacated F bytes before DiskPoleSource decision when
    # Dyson with F exceeds 0.85 * budget so pole_host never crowds out dyson_vacate_f.
    _f_vacate_reserve = F if (budget > 0.0 and dyson_t2 > 0.85 * budget) else 0.0
    pre_poles_end_peak = (_v_kept + _w0_kept + _out_coef) * QM + gamma_bytes + _f_vacate_reserve
    if _force_dp_on:
        disk_backed_poles = bool(is_ppm)
    elif _force_dp_off or (not allow_auto_disk):
        disk_backed_poles = False
    else:
        disk_backed_poles = bool(
            is_ppm
            and is_accelerator
            and host_budget_bytes is not None
            and pre_poles_end_peak > float(host_budget_bytes)
        )
    _v_live_chi = 0.0 if disk_backed_v else 1.0
    _w0_live_chi = 0.0 if (not is_ppm or disk_backed_w0) else 1.0
    _chi0_live_before = (_v_live_chi + _w0_live_chi) * QM + gamma_bytes + _f_vacate_reserve
    disk_backed_chi0 = collectives.should_use_disk_q_spill(
        qm_bytes=QM,
        host_budget_bytes=host_budget_bytes,
        live_host_bytes=_chi0_live_before,
        is_cpu=(not is_accelerator),
        force=_force_disk_chi0,
    )
    staged_dyson = dyson_t2
    staged_persist = (
        0.0 if disk_backed_w0 else ((M + F + persist_stage) if persist_w0 else 0.0)
    )
    staged_fit = (
        max(staged_dyson, F + M) if is_ppm else staged_dyson
    )
    staged_peak = max(staged_dyson, staged_persist, staged_fit)
    host_bytes = _screening_host_bytes(
        QM,
        is_ppm=is_ppm,
        trs_allowed=trs_allowed,
        disk_backed_v=disk_backed_v,
        disk_backed_w0=disk_backed_w0,
        m_bytes=M,
        release_v=release_v_eff,
        release_w0=release_w0_eff,
        eager_head_fold=eager_hf,
        disk_backed_poles=disk_backed_poles,
        disk_backed_chi0=disk_backed_chi0,
        mode=mode_s,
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
        mode="host_staged",
        dyson_tier=dyson_tier,
        disk_backed_w0=disk_backed_w0,
        reason=reason,
        resident_peak_bytes=resident_peak,
        staged_peak_bytes=staged_peak,
        dyson_t2_bytes=dyson_t2,
        budget_bytes=budget,
        host_bytes=host_bytes,
        disk_backed_v=disk_backed_v,
        eager_head_fold=eager_hf,
        disk_backed_poles=disk_backed_poles,
        disk_backed_chi0=disk_backed_chi0,
    )


def _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, *, sym=None) -> float:
    """Exact per-rank canonical face bytes ``F`` (1× ``psi_nmu`` or 2× ``psi_nmu + psi_mun``)."""
    ranks = max(1, int(mesh_xy.size))
    carrier = getattr(wfns, "green_parent", None) or wfns if wfns is not None else None
    if carrier is not None:
        psi_mun = getattr(carrier, "psi_mun", None)
        psi_nmu = getattr(carrier, "psi_nmu", None)
        if psi_nmu is not None:
            b1 = int(np.prod(psi_nmu.shape)) * int(np.dtype(psi_nmu.dtype).itemsize)
            b0 = (
                int(np.prod(psi_mun.shape)) * int(np.dtype(psi_mun.dtype).itemsize)
                if psi_mun is not None else 0
            )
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
    b_hi = int(getattr(meta, "b_id_4", 0) or getattr(meta, "nb_sigma", 1))
    b_lo = int(getattr(meta, "b_id_0", 0) or 0)
    nb = max(1, b_hi - b_lo)
    ns = max(1, int(getattr(meta, "nspinor", 1)))
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    n_faces = 1 if (px == py and ns != 4) else 2
    return float(n_faces * 16 * n_parent * nb * ns * n_mu) / float(ranks)


def _resident_host_spill_bytes_per_rank(V_q, ranks: int) -> float:
    """Deterministic per-rank host bytes already occupied by a populated ``V_q`` host spill.

    Used by :func:`screening_host_staging_plan_for_run` so already-loaded ``V_q``
    is never double-counted against live ``MemAvailable`` (which already reflects
    ``V_q``'s resident allocation).
    """
    v_val = getattr(V_q, "values", V_q)
    if v_val is None:
        return 0.0
    v_inner = getattr(v_val, "store", v_val)
    try:
        store = q_store.wrap_q_store(v_inner)
    except TypeError:
        return 0.0
    # P0-2: Only host-tier stores occupy resident host RAM; device and disk
    # stores (including QDiskSpill with rank-varying transient nbytes_host)
    # deterministically report 0.0 so they are never added back to host_budget.
    if store.tier != "host" or store.is_deleted():
        return 0.0
    r = max(1, int(ranks))
    raw = store.raw
    if len(store.shape) >= 2 and hasattr(raw, "slot_valid"):
        rows = (
            store.rows
            if isinstance(store, q_store.QStoreRowView)
            else range(store.n_q)
        )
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
    from lxkit import memory as _mem
    from runtime.padding import padded_mu_extent
    from .gw_config import (
        folds_scalar_head,
        packed_photon_replaces_charge_sigma,
        uses_static_photon_response,
    )
    from .ppm_pipeline import observing_window_source
    from .qsgw_head import can_eagerly_fold_screening_head
    from .w_dyson import (
        dyson_contexts,
        dyson_lu_workspace,
        dyson_q_chunk,
        dyson_room,
    )

    platform = mesh_platform(mesh_xy)
    ranks = max(1, int(mesh_xy.size))
    budget = float(device_budget_bytes()) if budget_bytes is None else float(budget_bytes)

    mode_s = str(getattr(mode, "value", mode)).strip().lower()
    nk_full = int(getattr(meta, "nk_tot", 1))
    v_val = getattr(V_q, "values", V_q)
    if v_val is not None and hasattr(v_val, "shape") and len(v_val.shape) == 3:
        n_q_v = int(v_val.shape[0])
        n_mu = int(v_val.shape[1])
    else:
        n_q_v = (int(np.asarray(sym.q_irr_full_idx).shape[0])
                 if (sym is not None and getattr(sym, "q_irr_full_idx", None) is not None)
                 else nk_full)
        n_mu = int(padded_mu_extent(int(meta.n_rmu), mesh_xy))
    # True G-space f-sum-rule HL-PPM runs static screening on the IBZ q-wedge (same n_q as V).
    n_q = n_q_v

    from file_io.commit_state import agreed_path_exists

    F_bytes = (
        _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, sym=sym)
        + max(0.0, float(extra_resident_f_bytes))
    )
    trs_allowed = bool(getattr(sym, "trs_allowed", True)) if sym is not None else True
    _tensors_exist = (
        agreed_path_exists(tensors_filename, mesh=mesh_xy)
        if tensors_filename is not None else True
    )
    persist_w0 = (
        driver_persists_w0(mode, config)
        and bool(getattr(config, "write_restart_tensors", True))
        and _tensors_exist
    )
    persist_v = (
        bool(_disk_v_restart_allowed(config, tensors_filename) and _tensors_exist)
        if tensors_filename is not None
        else _disk_v_restart_allowed(config, None)
    )
    diagrams = coerce_screening_diagrams(
        getattr(getattr(config, "screening", None), "diagrams", ScreeningDiagrams.W_RPA)
    )
    source = str(getattr(getattr(config, "screening", None), "source", "compute"))
    static_photon = bool(uses_static_photon_response(config))
    has_hc = (
        head_channel is not None
        and str(getattr(head_channel, "mode", "off")) != "off"
    )

    ctx_term = dyson_contexts(platform) if ranks > 1 else _mem.Term()
    run_info = _mem.run()
    is_cuda_multi = ranks > 1 and str(platform).upper() == "CUDA"
    sec_ctx = float(run_info.get("second_context", 0.0)) if is_cuda_multi else 0.0
    opened_ctx = float(run_info.get("distributed_context_bytes", 0.0)) if is_cuda_multi else 0.0
    ctx_bytes = float(ctx_term.fixed) + sec_ctx + opened_ctx
    dyson_budget = max(0.0, budget - sec_ctx - opened_ctx)
    qm_bytes = 16.0 * float(n_q) * float(n_mu) * float(n_mu) / float(ranks)
    alloc_room_res = max(0.0, float(dyson_budget) - 2.0 * qm_bytes - float(F_bytes))
    alloc_room_t2 = max(0.0, float(dyson_budget) - float(F_bytes))
    qc_res = dyson_q_chunk(
        n_mu, n_q, ranks, dyson_budget, contexts=float(ctx_term.fixed),
        allocator_room=alloc_room_res,
        donate_lu=(str(platform).upper() == "CUDA"),
    )
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])

    def _safe_lu_ws(tier: int) -> float:
        if ranks <= 1 or str(platform).upper() not in ("CUDA", "ROCM"):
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
    _lu_ws_res = _safe_lu_ws(0)
    _lu_ws_t2 = _safe_lu_ws(2)
    _bispinor_run = bool(getattr(config, "bispinor", False))
    _freq_int_run = str(
        getattr(getattr(config, "sigma", None), "frequency_integration", "pole_model")
    ).strip().lower()
    _linalg_run = (
        "distributed"
        if (_mem.force_distributed_la() and int(ranks) > 1)
        else "auto"
    )

    def _resolve_host_budget() -> float:
        # Invoked inside screening_host_staging_plan ONLY after cheap local
        # resident/ineligibility checks confirm host staging is needed (saves an
        # MPI/JAX all-gather on Tier-1 GPU-resident and CPU runs without duplicating
        # admission evaluation).
        if stage_plan is not None:
            return float(stage_plan.host_budget_bytes)
        from runtime.aot_memory import agreed_chunk as _agreed_chunk

        _v_live_host = _resident_host_spill_bytes_per_rank(V_q, ranks)
        _v_live_agreed = float(-_agreed_chunk(-int(round(_v_live_host))))
        # Live MemAvailable already has V_q's resident host spill deducted;
        # pass 0.9 * V_q (agreed across ranks) as prior_resident_host_bytes to
        # plan_stage_memory so total-demand thresholds never double-count V_q
        # (and DiskQStore always reports 0.0 per P0-2).
        _sp = _stage_plan_mod.plan_stage_memory(
            "screening.host_staging",
            mesh_xy=None,
            prior_resident_host_bytes=int(round(0.9 * max(0.0, _v_live_agreed))),
            entry_room_override=0,
        )
        return float(_sp.host_budget_bytes)

    _qp_s = str(
        getattr(getattr(config, "qp_solver", None), "value", getattr(config, "qp_solver", ""))
    ).strip().lower()
    # P1-5: One-shot COHSEX keeps V_q live for Sigma_x (disk_backed_v is unsupported),
    # so release_v defaults to False for COHSEX unless explicitly requested.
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
        except Exception:
            eager_hf_eff = False

    return screening_host_staging_plan(
        n_mu=n_mu,
        n_q=n_q,
        ranks=ranks,
        F_bytes=F_bytes,
        budget_bytes=budget,
        platform=platform,
        mode=mode,
        trs_allowed=trs_allowed,
        persist_w0=persist_w0,
        persist_v=persist_v,
        release_v=release_v_eff,
        release_w0=release_w0_eff,
        contexts_bytes=ctx_bytes,
        lu_ws_res_bytes=_lu_ws_res,
        lu_ws_t2_bytes=_lu_ws_t2,
        qc_res=qc_res,
        host_budget_bytes=None,
        host_budget_provider=_resolve_host_budget,
        observing=_obs,
        diagrams=diagrams,
        source=source,
        static_photon=static_photon,
        has_head_channel=has_hc,
        bispinor=_bispinor_run,
        frequency_integration=_freq_int_run,
        nk_full=nk_full,
        eager_head_fold=eager_hf_eff,
        allow_disk_backed_w0=bool(allow_disk_backed_w0),
        linalg=_linalg_run,
        _force_host_staged=_force_host_staged,
        _force_disk_poles=_force_disk_poles,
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
    """Decide whether to vacate idle canonical ``psi`` face(s) across a Class II stage.

    With 2× faces (``has_psi_mun=True``): drops ``psi_mun`` (``-F/2``, 0 B PCIe)
    and spills ``psi_nmu`` (``+F/2`` host RAM), reclaiming ``+F`` GPU HBM.
    With 1× face (``has_psi_mun=False``): spills ``psi_nmu`` (``+F`` host RAM),
    reclaiming ``+F`` GPU HBM and restoring ``psi_nmu`` only on exit (zero
    ``psi_mun`` rebuild).
    """
    if _force is False:
        return False
    f_b = float(f_bytes)
    if f_b <= 0.0:
        return False
    if green_left_active:
        return False
    if str(layout or "face").strip().lower() != "face":
        return False
    px, py = int(mesh_shape[0]), int(mesh_shape[1])
    if px != py:
        return False
    if _force is True:
        return True
    if str(platform or "").strip().upper() == "CPU":
        return False
    budget = float(budget_bytes)
    peak_f = float(estimated_peak_with_f)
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
    if gp is not None and (
        getattr(carrier_or_wfns, "psi_nmu", None) is None
        and getattr(carrier_or_wfns, "psi_mun", None) is None
    ):
        carrier = gp
    else:
        carrier = carrier_or_wfns
    ranks = max(1, int(mesh_xy.size))
    total = 0
    for attr in ("psi_nmu", "psi_mun"):
        arr = getattr(carrier, attr, None)
        if isinstance(arr, jax.Array) and not arr.is_deleted():
            total += int(np.prod(arr.shape)) * int(np.dtype(arr.dtype).itemsize)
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
    """Context manager vacating idle ``psi`` face(s) across a Class II GPU stage.

    Supports both 1× (``psi_mun is None``: spills and restores ``psi_nmu`` only)
    and 2× (``psi_mun`` present: drops ``psi_mun``, spills ``psi_nmu``, and
    rebuilds ``psi_mun`` via ``_psi_nmu_to_mun_program`` on exit).  Unconditionally
    restores in ``finally:`` even if the inner stage raises.
    """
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
    green_left_active = (
        getattr(carrier, "green_left", None) is not None
        or getattr(carrier, "green_right", None) is not None
    )
    layout = str(getattr(carrier, "layout", "face"))
    nmu_spec = getattr(getattr(psi_nmu, "sharding", None), "spec", None)
    mun_spec = getattr(getattr(psi_mun, "sharding", None), "spec", None) if has_psi_mun else None
    if nmu_spec != P(None, "x", None, "y"):
        yield False
        return
    if has_psi_mun and mun_spec != P(None, None, "x", "y"):
        yield False
        return

    from common.gpu_utils import device_budget_bytes
    from distrib_la import mesh_platform

    platform = mesh_platform(mesh_xy)
    mesh_shape = (int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"]))
    ranks = max(1, int(mesh_xy.size))
    b_nmu = int(np.prod(psi_nmu.shape)) * int(np.dtype(psi_nmu.dtype).itemsize)
    b_mun = (
        int(np.prod(psi_mun.shape)) * int(np.dtype(psi_mun.dtype).itemsize)
        if has_psi_mun else 0
    )
    f_bytes = float(b_nmu + b_mun) / float(ranks)
    host_spill_bytes = float(b_nmu) / float(ranks)

    if _force is True:
        budget = 0.0 if budget_bytes is None else float(budget_bytes)
        h_avail = host_avail_bytes
    else:
        budget = float(device_budget_bytes()) if budget_bytes is None else float(budget_bytes)
        # Short-circuit cheap local device-budget / eligibility checks BEFORE
        # calling collective host_bytes_per_process(fraction=0.85)!
        if not should_vacate_psi_faces_for_class2(
            f_bytes=f_bytes,
            estimated_peak_with_f=estimated_peak_with_f,
            budget_bytes=budget,
            platform=platform,
            mesh_shape=mesh_shape,
            host_avail_bytes=None,
            pending_host_growth_bytes=pending_host_growth_bytes,
            green_left_active=green_left_active,
            layout=layout,
            room_bytes=room_bytes,
            threshold=threshold,
            has_psi_mun=has_psi_mun,
            _force=_force,
        ):
            yield False
            return
        if host_avail_bytes is None and str(platform).upper() != "CPU":
            if stage_plan is not None:
                h_avail = float(stage_plan.host_budget_bytes) * (0.85 / 0.9)
            else:
                _vac_sp = _stage_plan_mod.plan_stage_memory(
                    "screening.vacate_psi_faces",
                    mesh_xy=None,
                    entry_room_override=0,
                )
                h_avail = float(_vac_sp.host_budget_bytes) * (0.85 / 0.9)
        else:
            h_avail = host_avail_bytes

    if not should_vacate_psi_faces_for_class2(
        f_bytes=f_bytes,
        estimated_peak_with_f=estimated_peak_with_f,
        budget_bytes=budget,
        platform=platform,
        mesh_shape=mesh_shape,
        host_avail_bytes=h_avail,
        pending_host_growth_bytes=pending_host_growth_bytes,
        green_left_active=green_left_active,
        layout=layout,
        room_bytes=room_bytes,
        threshold=threshold,
        has_psi_mun=has_psi_mun,
        _force=_force,
    ):
        yield False
        return

    nmu_ref: list = [psi_nmu]
    mun_ref: list = [psi_mun]
    del psi_nmu, psi_mun
    nmu_spill = None
    mun_dropped = False
    try:
        # 1. Spill psi_nmu to host in <= 512 MiB strips and delete on device.
        with timing.section("vacate_F.spill"):
            nmu_spill = collectives.spill_to_host(nmu_ref[0], delete=True)
        carrier.psi_nmu = None
        nmu_ref[0] = None
        # 2. Drop psi_mun ONLY AFTER spill_to_host succeeds (-F/2 GPU HBM, 0 B PCIe).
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
        # 3. Restore psi_nmu (consume=True); rebuild psi_mun only for 2× carriers.
        # P0-9: When unwinding an active exception (especially OOM/fatal), never
        # let a secondary ResourceExhaustedError mask the real error!
        active_exc = sys.exc_info()[1]
        is_oom_or_fatal = (
            active_exc is not None
            and (
                not isinstance(active_exc, Exception)
                or isinstance(active_exc, MemoryError)
                or "RESOURCE_EXHAUSTED" in str(active_exc).upper()
                or "OUT OF MEMORY" in str(active_exc).upper()
            )
        )
        # P0-3: On P > 1, never enter collective _psi_nmu_to_mun_program during
        # exception teardown (one rank may hit OOM while peers hit another error,
        # which would deadlock peers inside ppermute). Release host spills cleanly.
        skip_restore_on_exc = (
            is_oom_or_fatal
            or (active_exc is not None and jax.process_count() > 1)
        )
        if skip_restore_on_exc:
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
                        if (not mun_dropped and mun_ref[0] is not None
                                and not mun_ref[0].is_deleted()):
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


# ---------------------------------------------------------------------------
# Per-scheme declarations
# ---------------------------------------------------------------------------

def screening_requests_for(
    mode: ComputeMode,
    config,
) -> list[ScreeningRequest]:
    """Single source of truth for which W's each Σ scheme needs.

    Returns an empty list for unscreened schemes (``X_ONLY``); a single
    static request for COHSEX; static + probe for the PPM schemes.

    EVERY MODE IS NAMED HERE.  This
    function is the first place a compute mode turns into work, so a mode
    reaching it without a branch of its own would get its screening plan
    from whichever ``if`` happened to sit last — which is how a new ansatz
    silently becomes a run of an old one.  MPA returns no independent
    requests here because its named model stage owns the shared
    double-parallel frequency walk.  Returning the PPM pair would be wrong
    in a way no downstream stage could detect.

    To add a new scheme, extend the dispatch here AND add a
    corresponding case to ``compute_sigma_xc`` that reads the W's by
    role label.
    """
    if mode is ComputeMode.X_ONLY:
        return []  # bare exchange — no screening
    static = ScreeningRequest(omega_ry=0.0 + 0.0j, role="static")
    if mode is ComputeMode.COHSEX:
        return [static]
    if mode is ComputeMode.GN_PPM:
        return [static, ScreeningRequest(
            omega_ry=1j * float(config.ppm.omega_p), role="probe")]
    if mode is ComputeMode.HL_PPM:
        # True G-space f-sum-rule HL-PPM derives plasmon frequencies from static
        # epsinv(q, 0) and valence rho(G-G'); only static W(0) is needed.
        return [static]
    if mode.is_pole_route or mode is ComputeMode.CD:
        # Tangential builds its shared-pole bank directly; CD streams W(z)
        # on the fly inside gw.cd.sigma. Neither uses discrete PPM requests.
        return []
    raise ValueError(
        f"screening_requests_for: unknown compute mode {mode!r}")


# ---------------------------------------------------------------------------
# Static W with the IBZ fast path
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
    """W = (1 − Vχ₀)⁻¹V, solved and KEPT on the IBZ wedge when legal.

    ``ordered_orientations`` (probe roles on a measured-broken-TR deck):
    build χ₀ through :func:`gw.w_isdf.compute_chi0_imag_ordered`, which
    keeps the time-reversal-odd channel the even Laplace completion deletes.
    Needs ``quad`` built with ``with_odd_kernel=True`` and the full BZ
    (``force_full_bz``); ``False`` is the incumbent path, bit-for-bit.

    One cadence for EVERY W role: AOT compile split (chi.compile /
    chi.exec / W.compile / W.exec), ``block_until_ready`` discipline, and
    the χ₀ donation contract are defined here exactly once.  The static
    role runs the IBZ cascade, the GN probe role too, the HL probe with
    ``force_full_bz=True`` (see :func:`compute_screening`), so the stage
    rows stay directly comparable and a
    cadence/donation change cannot fork between the two paths.

    IBZ cascade for the Dyson solve: V_q and χ₀_q are sliced to IBZ rows
    before :func:`gw.w_isdf.solve_w` so the per-q Cholesky/LU factor runs
    only on ``n_q_ibz`` blocks; W_q comes out at IBZ shape and STAYS there,
    returned as a ``symmetry_maps.QirrOperator`` carrying the unfold tables
    the SAME helper V_q uses (W is bilinear in centroids and rotates by
    centroid double-permute + L-phase + TRS conj under sym).  The Σ
    convolutions unfold it on their transform's load
    (``ffi.fft.make_kfft_klead_unfold``); a consumer that needs the full
    zone calls ``.unfold(mesh_xy)``.  IBZ activation depends on
    orbit-closure of the centroid set, resolved and ANNOUNCED once per run
    in ``gw.qgrid_symmetry`` (reached through ``_resolve_ibz_q_list``).
    Until 2026-08-08 this site passed ``verbose=False`` into that helper
    and a non-closed centroid set dropped the Dyson solve from
    ``n_q_ibz`` blocks to ``n_q_full`` in total silence.

    Parameters
    ----------
    wfns
        ``Wavefunctions`` bundle (DFT or current-QP basis).
    V_q : (nq, μ, μ) jax.Array
        Bare Coulomb in flat-q ISDF basis, ``P(None, 'x', 'y')``.
    quad, e_ref
        Minimax quadrature (static, or a single-frequency probe quad from
        ``build_imag_quadrature`` / ``build_real_quadrature``) + energy
        reference from ``minimax_screening.build_static_quadrature``.
    sym, centroid_indices
        Symmetry tables + ISDF centroid set for the IBZ resolve (unused
        when the full-BZ route is taken).
    config, meta, mesh_xy
        Standard driver scaffolding.
    role
        Label used in the announced cadence lines (``W[<role>] ...``).
    force_full_bz
        Skip the IBZ cascade unconditionally (the real-axis HL probe, whose
        W has no unfold rule).
    section
        Timing/trace node name — ``chi0_W`` (static) or ``chi0_W_probe``,
        so the two roles keep separate rows in the end-of-run stage table.

    Returns
    -------
    W_q : symmetry_maps.QirrOperator
        Screened Coulomb on the IBZ wedge (``values`` ``(n_q_ibz, μ, μ)`` at
        ``P(None, 'x', 'y')``), or on the whole zone with trivial tables
        when the q grid does not reduce (``force_full_bz``, an open
        centroid set).
    """
    from .w_isdf import (
        compute_chi0,
        precompile_chi0,
        precompile_solve_w,
        solve_w,
    )

    # The run's q wedge (the one bare V is held on), and the measured-TRS
    # policy that chose its unfold rows.  TIME REVERSAL IS MEASURED, NEVER
    # ASSUMED — one policy object, shared with bare V and ladder W, and no
    # TRS branch at this site (``gw.qgrid_symmetry.qgrid_trs_policy_for``).
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import QirrOperator
    from .v_q_g_flat import q_wedge
    wedge = (None if force_full_bz else q_wedge(
        sym=sym, centroid_indices=centroid_indices, meta=meta,
        context=f"W[{role}] Dyson solve q-grid reduction"))
    use_ibz_w = wedge is not None

    nq_solve = (int(np.asarray(sym.q_irr_full_idx).shape[0]) if use_ibz_w
                else int(meta.nk_tot))
    q_sel = sym.q_irr_full_idx if use_ibz_w else None
    chi0_on_ibz = False
    _mu = int(meta.n_rmu)
    _w = f"W[{role}]"

    with timing.section(f"gw_jax.{section}"):
        with jax_profile.trace_section(section):
            # Split compile vs exec for χ₀ and W.  Each section's
            # wall time is read off the end-of-run timing report
            # under ``gw_jax.<section>.{chi,W}.{compile,exec}``
            # (section = chi0_W for the static role, chi0_W_probe for
            # the probe roles).  Timing-only waits go through
            # ``timing.stage_wait`` (no-op unless ``LORRAX_STAGE_SYNC=1``)
            # so production GPU execution stays pipelined; only the
            # ``del chi0_q`` release boundary before ``precompile_solve_w``
            # reads allocator room keeps an unconditional sync.
            if occupation_state is not None:
                from .w_isdf import compute_chi0_matsubara
                if role != "static":
                    raise ValueError("Static finite-temperature screening requires role=static")
                with timing.section("chi.exec", announce=True,
                                    label=f"{_w} finite-temperature static response"):
                    chi0_q = compute_chi0_matsubara(
                        wfns, meta, mesh_xy, occupation_state=occupation_state,
                        nu_indices=(0,), rel_tol=config.minimax_config.target_error,
                        ordered=not sym.trs_allowed)
                    timing.stage_wait(chi0_q)
                if fermi_surface_swap is not None:
                    # The q = 0 row's Fermi-surface block takes the head's measure
                    # (qsgw_head.static_fermi_surface_swap, physical units; chi0
                    # carries the Dyson prefactor), so the role's Gamma W is the
                    # static Gamma body of every metal route.
                    from .w_isdf import _w_solve_pref_scalar
                    swap = jnp.asarray(fermi_surface_swap)
                    expected = (1,) + tuple(int(n) for n in chi0_q.shape[-2:])
                    if tuple(swap.shape) != expected:
                        raise ValueError(
                            "GATE static_fermi_surface_swap: got shape "
                            f"{tuple(swap.shape)}; want {expected}, the chi0 carrier")
                    with timing.section(
                            "chi.gamma_static", announce=True,
                            label=f"{_w} Gamma Fermi-surface block: head measure"):
                        chi0_q = chi0_q.at[0].add(swap[0] / _w_solve_pref_scalar(meta))
                        timing.stage_wait(chi0_q)
            elif ordered_orientations:
                # ORDERED ORIENTATIONS (measured-broken-TR deck, imaginary
                # probe): the kernel's own orientation and its q-negated
                # conjugate partner each get their own resolvent weight, so
                # χ₀(iω_p) keeps its anti-Hermitian, magnetisation-odd
                # channel.  When ``use_ibz_w`` holds, ``F_q[q] + conj(F_q[-q])``
                # is accumulated directly onto the IBZ rows inside each row
                # window so no full-BZ ``(nk, μ, μ)`` array is materialized.
                from .w_isdf import (
                    compute_chi0_imag_ordered, precompile_chi0_imag_ordered)
                from ffi import _services
                _services.ensure_on_path()
                from symmetry_maps import q_negation_index
                _q_neg = q_negation_index(tuple(int(v) for v in meta.kgrid))
                with timing.section(
                        "chi.compile", announce=True,
                        label=f"{_w} chi0 compile (ordered orientations)"):
                    precompile_chi0_imag_ordered(
                        wfns, quad, meta, mesh_xy, q_neg_index=_q_neg,
                        energy_reference=e_ref, selected_q=q_sel)
                with timing.section(
                        "chi.exec", announce=True,
                        label=f"{_w} chi0 build ORDERED ORIENTATIONS "
                              f"(TR-odd channel kept; "
                              f"{len(np.asarray(quad.tau))} tau nodes = "
                              f"{len(np.asarray(quad.tau)) - int(quad.n_odd_extra)}"
                              f" even + {int(quad.n_odd_extra)} odd, "
                              f"{nq_solve if use_ibz_w else int(meta.nk_tot)} q, mu={_mu})"):
                    chi0_q = compute_chi0_imag_ordered(
                        wfns, quad, meta, mesh_xy, q_neg_index=_q_neg,
                        energy_reference=e_ref, selected_q=q_sel)
                    timing.stage_wait(chi0_q)
                chi0_on_ibz = use_ibz_w
            else:
                with timing.section("chi.compile", announce=True,
                                    label=f"{_w} chi0 compile"):
                    precompile_chi0(wfns, quad, meta, mesh_xy,
                                    energy_reference=e_ref, selected_q=q_sel)
                with timing.section(
                        "chi.exec", announce=True,
                        label=f"{_w} chi0 build "
                              f"({len(np.asarray(quad.tau))} tau nodes, "
                              f"{nq_solve if use_ibz_w else int(meta.nk_tot)} q, mu={_mu})"):
                    chi0_q = compute_chi0(wfns, quad, meta, mesh_xy,
                                          energy_reference=e_ref, selected_q=q_sel)
                    timing.stage_wait(chi0_q)
                chi0_on_ibz = use_ibz_w
            # IBZ slice on V_q and χ₀_q.  Both retain the canonical
            # ``P(None, 'x', 'y')`` sharding.  V is held on the wedge already;
            # gapped minimax χ₀ already accumulated onto the IBZ rows directly
            # (``chi0_on_ibz=True``), so only finite-temperature Matsubara χ₀
            # still slices full-BZ -> IBZ here.
            from .gw_init_vcoul import resolve_screened_coulomb
            V_q_scr_eff, split_v_scr = resolve_screened_coulomb(
                V_q, V_q_scr=V_q_scr, config=config, meta=meta,
                tensors_filename=tensors_filename, mesh_xy=mesh_xy,
            )
            from .v_source import is_v_source as _is_v_src_csw

            def _extract_v_for_dyson(v_input):
                _v_op = QirrOperator.of(v_input)
                _v_inner = (
                    _v_op.values.store if _is_v_src_csw(_v_op.values)
                    else _v_op.values
                )
                _v_store = q_store.wrap_q_store(_v_inner, mesh_xy=mesh_xy)
                if _v_store.is_resident:
                    if isinstance(_v_store, q_store.QStoreRowView):
                        _v_arr = _v_store.get_device(0, _v_store.n_q, mesh_xy=mesh_xy)
                        _v_op = dataclasses.replace(_v_op, values=_v_arr)
                    if use_ibz_w:
                        return _v_op.restrict(QirrOperator(values=None, **wedge[0])).values, False
                    return _v_op.unfold(mesh_xy), False
                _v_base = (
                    _v_store.backing
                    if isinstance(_v_store, q_store.QStoreRowView)
                    else _v_store
                )
                _is_hdf5_ro = isinstance(_v_base, q_store.Hdf5ReadOnlyQStore)
                if use_ibz_w:
                    _rows_target = (
                        np.asarray(wedge[0]["full_rows"], dtype=np.int64)
                        if _v_op.is_whole_zone() else None
                    )
                    _sub_st = (
                        _v_store.select_rows(_rows_target)
                        if _rows_target is not None else _v_store
                    )
                    if _is_hdf5_ro:
                        _raw_h5 = _v_base.raw
                        if hasattr(_raw_h5, "materialize_q_host_spill"):
                            if isinstance(_sub_st, q_store.QStoreRowView):
                                _sel_h5 = _raw_h5.select_rows(
                                    np.asarray(_sub_st.rows, dtype=np.int64),
                                )
                                return _sel_h5.materialize_q_host_spill(), True
                            return _raw_h5.materialize_q_host_spill(), True
                        return _sub_st.get_device(0, _sub_st.n_q, mesh_xy=mesh_xy), True
                    if isinstance(_sub_st, q_store.QStoreRowView):
                        return collectives.view_q_spill_rows(
                            _sub_st.raw, np.asarray(_sub_st.rows, dtype=np.int64),
                        ), False
                    return _sub_st.raw, False
                if _v_op.is_whole_zone():
                    if _is_hdf5_ro:
                        _raw_h5 = _v_base.raw
                        if (hasattr(_raw_h5, "materialize_q_host_spill")
                                and not isinstance(_v_store, q_store.QStoreRowView)):
                            return _raw_h5.materialize_q_host_spill(), True
                        return _v_store.get_device(0, _v_store.n_q, mesh_xy=mesh_xy), True
                    if isinstance(_v_store, q_store.QStoreRowView):
                        return collectives.view_q_spill_rows(
                            _v_store.raw, np.asarray(_v_store.rows, dtype=np.int64),
                        ), False
                    return _v_store.raw, False
                if _is_hdf5_ro and hasattr(_v_base.raw, "materialize_q_host_spill"):
                    _v_tmp_st = q_store.wrap_q_store(
                        _v_base.raw.materialize_q_host_spill(), mesh_xy=mesh_xy,
                    )
                    _v_rest = _v_tmp_st.materialize_device(consume=True)
                else:
                    _v_rest = _v_store.materialize_device(consume=False)
                _v_unf = dataclasses.replace(_v_op, values=_v_rest).unfold(mesh_xy)
                if (_v_unf is not _v_rest
                        and (_is_hdf5_ro
                             or collectives.is_q_spill(_v_base.raw)
                             or not collectives._is_cpu_array(_v_rest))):
                    q_store.wrap_q_store(_v_rest, mesh_xy=mesh_xy).release()
                return _v_unf, True

            if use_ibz_w:
                with timing.section("W.slice_to_ibz"):
                    V_q_solve, _owned_v_solve = _extract_v_for_dyson(V_q_scr_eff)
                    if chi0_on_ibz:
                        chi0_q_solve = chi0_q
                    else:
                        from symmetry_maps import slice_q_full_to_ibz
                        _nat = NamedSharding(mesh_xy, P(None, 'x', 'y'))
                        chi0_q_solve = slice_q_full_to_ibz(
                            chi0_q, sym.q_irr_full_idx, out_sharding=_nat)
                    del chi0_q
                    chi0_q_solve.block_until_ready()
            else:
                V_q_solve, _owned_v_solve = _extract_v_for_dyson(V_q_scr_eff)
                chi0_q_solve = chi0_q
            try:
                with timing.section("W.compile", announce=True,
                                    label=f"{_w} Dyson compile"):
                    precompile_solve_w(V_q_solve, chi0_q_solve, meta, mesh_xy)
                if (head_channel is None
                        or str(getattr(head_channel, "mode", "off")) == "off"):
                    # W0's dressed long-range channels for the SR/LR densifier
                    # (gw.lr_channels): χ₀'s two skinny products are taken here,
                    # before the solve donates it.
                    lr = None
                    if role == "static":
                        from . import lr_channels
                        with timing.section("W.lr_channels"):
                            lr = lr_channels.begin(
                                chi0_q_solve, config=config, meta=meta, sym=sym,
                                centroid_indices=centroid_indices, wedge=wedge,
                                mesh_xy=mesh_xy, tensors_filename=tensors_filename,
                                wfn=wfn)
                    with timing.section(
                            "W.exec", announce=True,
                            label=f"{_w} Dyson solve ({nq_solve} q, mu={_mu}, "
                                  f"{'IBZ wedge' if use_ibz_w else 'full BZ'})"):
                        W_q_solve = solve_w(
                            V_q_solve, chi0_q_solve, meta, mesh_xy)
                        # χ₀ is donated inside solve_w — the reference is
                        # now invalid.  Do NOT touch ``chi0_q_solve`` after this.
                        del chi0_q_solve
                        timing.stage_wait(W_q_solve)
                    if lr is not None:
                        with timing.section("W.lr_channels"):
                            lr_channels.finish(lr, W_q_solve)
                else:
                    # ── Head-channel Coulomb placement (mc_average_placement) ──
                    # TWO single-V Dyson solves, then ONE real scalar per q-cell.
                    # ``V_body`` has the q != 0 head channel removed; ``V_bare``
                    # has it at the UNAVERAGED v_c.  Their difference IS the head
                    # channel with wings (gw/head_channel.py derives the identity
                    # against head_wing_schur's Schur reduction), so
                    #     W = W_body0 + r (W_bare − W_body0),  r = <v>/v_c
                    # places the mini-BZ average on W's head scalar AFTER the
                    # solve — BerkeleyGW's placement — while every solve here is
                    # still single-V and therefore Hermitian by congruence.
                    # Γ is untouched: its head mask is identically zero, so both
                    # arms and the scalar are the production objects there.
                    from . import head_channel as _hc
                    q_idx = (np.asarray(jax.device_get(sym.q_irr_full_idx),
                                        dtype=np.int64)
                             if use_ibz_w else None)
                    _v_solve_st = q_store.wrap_q_store(V_q_solve, mesh_xy=mesh_xy)
                    _v_hc_dev = (
                        None if _v_solve_st.is_resident
                        else _v_solve_st.materialize_device(consume=False)
                    )
                    _v_hc_in = _v_hc_dev if _v_hc_dev is not None else _v_solve_st.raw
                    try:
                        V_body_solve, V_bare_solve = _hc.build_v_arms(
                            _v_hc_in, head_channel, mesh_xy, q_index=q_idx)
                    finally:
                        if _v_hc_dev is not None and _v_hc_dev is not V_q_solve:
                            q_store.wrap_q_store(_v_hc_dev, mesh_xy=mesh_xy).release()
                    with timing.section(
                            "W.exec", announce=True,
                            label=f"{_w} Dyson solve x2 (head-channel placement "
                                  f"'{head_channel.mode}', {nq_solve} q, "
                                  f"mu={_mu}, "
                                  f"{'IBZ wedge' if use_ibz_w else 'full BZ'})"):
                        # χ₀ is DONATED by solve_w, and we need it twice — so the
                        # body arm gets a copy and the bare arm gets the original.
                        # The copy is the price of the second solve; it is one
                        # (nq, μ, μ) transient, live only across the first LU.
                        W_body0 = solve_w(
                            V_body_solve, chi0_q_solve.copy(), meta, mesh_xy)
                        del V_body_solve
                        W_bare = solve_w(
                            V_bare_solve, chi0_q_solve, meta, mesh_xy)
                        del chi0_q_solve, V_bare_solve
                        W_q_solve = _hc.combine_head_channel(
                            W_body0, W_bare, head_channel, q_index=q_idx)
                        del W_body0, W_bare
                        timing.stage_wait(W_q_solve)
                if split_v_scr:
                    # Woodbury LR channels (lr_channels.finish) already consumed W_scr(0) above.
                    # Capture Gamma row of W_scr for head folding, then add Delta V_high = V_bare - V_scr
                    # so W_q_solve = V_bare + Wc_scr(z) for BSE direct kernel, COHSEX, and PPM.
                    if _gamma_scr_out is not None:
                        _gamma_scr_out.append(collectives.spill_to_q_host(W_q_solve[0:1], delete=False))
                    _v_bare_s, _owned_vb = _extract_v_for_dyson(V_q)
                    _v_bare_st = q_store.wrap_q_store(_v_bare_s, mesh_xy=mesh_xy)
                    _v_scr_st = q_store.wrap_q_store(V_q_solve, mesh_xy=mesh_xy)
                    _v_bare_dev = None
                    _v_scr_dev = None
                    try:
                        _v_bare_dev = (
                            _v_bare_st.raw if _v_bare_st.is_resident
                            else _v_bare_st.materialize_device(consume=False)
                        )
                        _v_scr_dev = (
                            _v_scr_st.raw if _v_scr_st.is_resident
                            else _v_scr_st.materialize_device(consume=False)
                        )
                        W_q_solve = _add_delta_v_high_program(mesh_xy)(
                            W_q_solve, _v_bare_dev, _v_scr_dev
                        )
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
            # The wedge W and the tables of its IBZ → full-BZ unfold
            # (centroid double-permute + L-phase + TRS conj), the same
            # wedge V is held on; nothing is unfolded here.
            if use_ibz_w:
                tables, policy = wedge
                q_irr_frac, full_to_irr_idx = tables["q_irr_frac"], tables["irr_idx"]
                sym_perm, L_table = tables["sym_perm"], tables["L_table"]
                unfold_sym, n_sym_spatial = tables["sym_idx"], tables["n_sym_spatial"]
                with timing.section("W.wedge_tables"):
                    # The covariance measure applies the Hermitian rule; an
                    # ordered (TR-odd) W(iω_p) is legitimately non-Hermitian.
                    cov = None if ordered_orientations else policy.measure_covariance(
                        W_q_solve, q_irr_frac=q_irr_frac,
                        q_irr_full_idx=sym.q_irr_full_idx,
                        sym_mats_k=sym.sym_mats_k, sym_perm=sym_perm,
                        L_table=L_table)
                    try:
                        W_q_solve, removed = policy.project_fixed_q(
                            W_q_solve, sym.q_irr_full_idx, donate=True)
                    except TypeError:
                        W_q_solve, removed = policy.project_fixed_q(
                            W_q_solve, sym.q_irr_full_idx)
                    if jax.process_index() == 0 and cov is not None:
                        from common import sanity
                        sanity.report_parent_covariance(
                            f"W[{_w}] IBZ parents", cov, removed=removed)
                    # W's PRE-UNFOLD BLOCK, offered to whoever is writing
                    # the restart — same contract, same reason, same
                    # no-op-outside-a-scope as the V site in v_q_g_flat.
                    # This is the array ``persist_w0_and_head`` stores when
                    # the resolution says wedge; slicing the unfolded W
                    # instead would be a different array whose equality to
                    # this one depends on the op-selection policy.
                    # Only the static role is W0: a probe role on the wedge
                    # must not overwrite the capture by name.
                    if role == "static":
                        from .restart_q_storage import deposit_pre_unfold
                        deposit_pre_unfold(
                            "W0_qmunu", W_q_solve,
                            n_rmu_logical=int(meta.n_rmu),
                            q_irr_frac=q_irr_frac, irr_idx_q=full_to_irr_idx,
                            sym_idx_q=unfold_sym, sym_perm=sym_perm,
                            L_table=L_table, n_sym_spatial=n_sym_spatial,
                            mu_basis=getattr(meta, 'mu_basis', None))
                    # An ordered (TR-odd) W(iω_p) is not Hermitian: its
                    # antiunitary rows follow Onsager, W_{-q}(μ,ν) = W_q(ν,μ),
                    # the pair-transpose rule, not the conjugate.
                    W_q = QirrOperator(
                        values=W_q_solve,
                        trs_rule="pair_transpose" if ordered_orientations else "conj",
                        **tables)
                    del W_q_solve
            else:
                W_q = QirrOperator.whole_zone(W_q_solve)
    return W_q


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

def compute_screening(
    wfns,
    V_q: jax.Array,
    requests: list[ScreeningRequest],
    *,
    quad,                     # static minimax quad from build_static_quadrature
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
    """Evaluate W at each requested frequency.

    Returns ``{role: W_q}``.  The static role uses the prebuilt minimax
    quadrature ``quad`` and runs through :func:`compute_static_w` — the
    IBZ fast path (slice → per-q Dyson solve on the wedge → unfold).
    Non-static roles build a single-frequency quadrature on the fly
    using the existing :func:`gw.minimax_screening.build_imag_probe_response_rule` (GN probe) /
    :func:`gw.minimax_screening.build_real_quadrature` helpers (chosen by whether
    ``omega_ry`` is on the imag or real axis).  The imaginary-axis (GN) probe
    is solved on the q wedge like the static role and the PPM fit runs there
    (owner, 2026-09-25: W is solved only at q_irr; the goldens re-froze at
    the fit's q-set dependence, measured at a few µeV).  The real-axis (HL)
    probe is solved on the full BZ: a real-axis W is not
    ``W_q = conj(W_{-q})``-reciprocal, so no unfold rule holds for it.

    The static minimax interval ``[x_min, x_max]`` is reused for both
    branches — both probe-quad builders take the same ``quad`` argument
    as the interval source.

    Caller is responsible for matching roles to its Σ build's
    expectations; an unrequested role lookup is a KeyError.

    LIVE-SET BOUND ACROSS ROLES.  Each role's χ₀ build (the
    ``minimax_tau_integrate_chi`` τ-scan in ``gw.w_isdf``) needs an
    ``O(nq·μ²/P)`` scratch arena that is legitimately unchunked over q —
    the flat-k FFT it runs needs the whole q/k axis local on every rank —
    and is therefore the same size for every role regardless of τ-node
    count (a `lax.scan`'s compiled buffer graph is trip-count-independent).
    An EARLIER role's completed W must not still be a live on-device array
    while a LATER role pays that cost: measured on the production 9x9x1
    deck, the static role's chi0 build/Dyson solve completed and the
    probe role's IDENTICAL build then OOM'd with the static role's W still
    resident (repeated request 27,262,284,032 B on two independent
    jobs).  So every role's W but the
    LAST is spilled to host RAM (:func:`common.collectives.spill_to_host`)
    the moment its own gate passes, and restored
    (:func:`~common.collectives.restore_from_host`) only after every
    requested role has been built — a role-serialized schedule, not a
    q-chunked χ₀ kernel (which the FFT constraint above rules out short of
    redesigning the flat-k FFT service).  Bit-exact: a host round trip
    moves bits, it does not touch them.  A single-role scheme (e.g.
    COHSEX) never spills — the loop only ever holds ONE role at a time
    regardless.
    """
    from .minimax_screening import (
        build_imag_probe_response_rule,
        build_real_quadrature,
    )

    W_by_role: dict[str, jax.Array] = {}
    # X_ONLY declares no screening requests — return before any cadence
    # print.  A Started/Finished "screening (chi0 -> W)" pair around zero
    # work is an observable that does not discriminate (QUALITY_PATTERNS
    # addendum); the old ``max(1, len(requests))`` clamp printed exactly
    # that.  (audit fix/zq 2026-07-28)
    if not requests:
        return W_by_role
    from .gw_init_vcoul import resolve_screened_coulomb
    V_q_scr_eff, split_v_scr = resolve_screened_coulomb(
        V_q, V_q_scr=V_q_scr, config=config, meta=meta,
        tensors_filename=tensors_filename, mesh_xy=mesh_xy,
    )
    _gamma_scr_rows: dict = {}
    # ORDERED ORIENTATIONS on the imaginary-axis probe: exactly when the
    # deck's MEASURED time-reversal verdict is false. Missing symmetry tables
    # refuse in ``_trs_verdict`` rather than selecting a branch. See
    # ``docs/theory/gn-ppm-nonhermitian.md``.
    _tr_odd = _trs_verdict(sym) is False
    # Log route once rather than opening an outer LoopProgress bar that would
    # nest with lr_channels.begin/finish progress cards on n_q > 1 decks.
    from .production_report import log_stage_row
    _res_nq = int(V_q.shape[0]) if hasattr(V_q, "shape") else int(getattr(meta, "nk_tot", 1))
    _res_dyson = _dyson_la_route_label(
        "auto", meta, _res_nq, mesh_xy, host_staged_tier=0)
    log_stage_row("screening route", f"resident (batched) · Dyson {_res_dyson}")
    n_requests = len(requests)

    from common.gpu_utils import device_budget_bytes as _res_dev_budget
    _res_budget = float(_res_dev_budget())
    _res_f_bytes = _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, sym=sym)
    _res_ranks = max(1, int(mesh_xy.size))
    _res_tier_pin = collectives.tier_pin_policy()

    def _store_role(role: str, idx: int, W: jax.Array) -> None:
        """Bound the cross-role live set while preserving Tier-1 GPU residency on small decks.

        When keeping all completed roles on GPU alongside the next role's resident
        Dyson working set fits ``<= 0.85 * device_budget_bytes()`` (or when
        ``LORRAX_TIER_PIN=gpu``), skip the unnecessary host spill and cuSOLVERMp
        workspace teardown.  Otherwise spill earlier roles to host RAM and restore
        uniformly after the loop.
        """
        if idx == n_requests - 1:
            W_by_role[role] = W
            return
        vals = getattr(W, "values", W)
        w_sh = getattr(vals, "shape", ())
        if len(w_sh) >= 3:
            w_m = 16.0 * float(w_sh[-2]) * float(w_sh[-1]) / float(_res_ranks)
            w_qm = float(w_sh[0]) * w_m
        else:
            w_m = 0.0
            w_qm = 0.0
        est_multi_role_peak = float(idx + 3) * w_qm + 4.0 * w_m + _res_f_bytes
        if (_res_tier_pin == "gpu") or (_res_budget > 0.0 and est_multi_role_peak <= 0.85 * _res_budget):
            W_by_role[role] = W
            return
        W_by_role[role] = dataclasses.replace(
            W, values=collectives.spill_to_host(W.values))
        # Free cuSOLVERMp persistent device workspace (up to ~2.15 GB on
        # CUDA; quiet no-op on CPU/ROCm) before the next role's chi0 runs.
        from .ppm_pipeline import release_cusolvermp_workspace
        release_cusolvermp_workspace(mesh_xy)

    for idx, req in enumerate(requests):
        _w = f"W[{req.role}]"
        if req.role == "static":
            from .qsgw_head import static_fermi_surface_swap
            _g_scr_box = [] if split_v_scr else None
            W_static = compute_static_w(
                wfns, V_q, quad, e_ref=e_ref,
                sym=sym, centroid_indices=centroid_indices,
                config=config, meta=meta, mesh_xy=mesh_xy,
                role=req.role, head_channel=head_channel,
                occupation_state=occupation_state,
                fermi_surface_swap=static_fermi_surface_swap(
                    iteration_head_response, wfns, occupation_state,
                    meta=meta, mesh=mesh_xy),
                tensors_filename=tensors_filename,
                wfn=wfn,
                V_q_scr=V_q_scr_eff,
                _gamma_scr_out=_g_scr_box)
            if _g_scr_box:
                _gamma_scr_rows[req.role] = _g_scr_box[0]
            with timing.section("W.gate"):
                # On the wedge: the reciprocity half reads each wedge row's
                # -q partner from the unfold tables, not the full zone.
                _gate_w(W_static, req, mesh_xy=mesh_xy, print_fn=print_fn,
                        kgrid=tuple(meta.kgrid),
                        trs_allowed=_trs_verdict(sym))
            _store_role(req.role, idx, W_static)
            continue
        # Pick imag or real axis by which component of ω is non-zero.
        on_imag = abs(req.omega_ry.imag) > 0.0
        on_real = abs(req.omega_ry.real) > 0.0
        if on_imag and on_real:
            raise ValueError(
                f"compute_screening: complex-axis ω={req.omega_ry!r} "
                f"not supported — ω must be pure real or pure imag.")
        if on_imag:
            # GN-PPM probe: times placed by the analytic response rule the
            # tangential bank uses (owner 2026-09-22), not a runtime minimax.
            quad_used = build_imag_probe_response_rule(
                quad, abs(req.omega_ry.imag),
                config.minimax_config, print_fn=print_fn,
                with_odd_kernel=_tr_odd)
            if _tr_odd:
                log.debug(
                    f"  {_w}: measured time-reversal verdict is BROKEN — "
                    "χ₀(iω_p) is built with ORDERED particle-hole "
                    "orientations (TR-odd anti-Hermitian channel kept; "
                    "w_isdf.compute_chi0_imag_ordered).  W(iω_p) is then "
                    "legitimately non-Hermitian; its residual is reported "
                    "by the gate, not refused.")
        else:
            quad_used = build_real_quadrature(
                quad, abs(req.omega_ry.real),
                config.minimax_config, print_fn=print_fn)
            if _tr_odd:
                log.debug(
                    f"  {_w}: measured time-reversal verdict is BROKEN, "
                    "but a REAL-axis probe cannot carry the TR-odd "
                    "residue (W^c(z)^H = W^c(conj z) is Hermitian at real "
                    "z), so this HL probe keeps the incumbent even "
                    "orientation completion; the odd channel of χ₀(Ω) is "
                    "NOT represented here.")
        quadrature_log.record_minimax(
            "imag" if on_imag else "real", quad_used,
            omega_ry=abs(req.omega_ry.imag if on_imag else req.omega_ry.real),
            target=config.minimax_config.target_error)

        # The probe-ω W runs through the SAME cadence function as the
        # static role (compute_static_w: chi.compile → chi.exec →
        # W.compile → W.exec, with the AOT split, block_until_ready
        # discipline and χ₀ donation defined once) under its own
        # ``chi0_W_probe`` timing node.  The imaginary-axis (GN) probe is
        # solved on the q wedge like the static role, and its fit runs
        # there (owner, 2026-09-25: W is solved only at q_irr; the fit's
        # ~0.1 meV q-set dependence is re-frozen).  The real-axis (HL)
        # probe stays on the full zone: a real-axis W is not
        # W_q = conj(W_{-q})-reciprocal, so neither unfold rule applies.
        _g_scr_box_p = [] if split_v_scr else None
        W = compute_static_w(
            wfns, V_q, quad_used, e_ref=e_ref,
            sym=sym, centroid_indices=centroid_indices,
            config=config, meta=meta, mesh_xy=mesh_xy,
            role=req.role, force_full_bz=bool(on_real), section="chi0_W_probe",
            head_channel=head_channel,
            ordered_orientations=bool(_tr_odd and on_imag),
            tensors_filename=tensors_filename,
            V_q_scr=V_q_scr_eff,
            _gamma_scr_out=_g_scr_box_p)
        if _g_scr_box_p:
            _gamma_scr_rows[req.role] = _g_scr_box_p[0]
        with timing.section("W.gate"):
            _gate_w(W, req, mesh_xy=mesh_xy, print_fn=print_fn,
                    trs_allowed=_trs_verdict(sym))
        _store_role(req.role, idx, W)

    # Restore anything spilled during the loop.  Every entry is spilled at
    # most once (the last role's W never was), so this is at most
    # ``n_requests - 1`` host round trips — negligible beside the χ₀/W
    # compute they guard, and zero for a single-role scheme.
    with timing.section("W.restore_spilled_roles"):
        for role, val in W_by_role.items():
            if isinstance(val.values, collectives.HostSpill):
                W_by_role[role] = dataclasses.replace(
                    val, values=collectives.restore_from_host(val.values, consume=True))
    if _gamma_scr_rows:
        W_by_role["_gamma_rows"] = _gamma_scr_rows
    return W_by_role


# Canonical implementations live in ``common.collectives``; keep local aliases
# for backward-compatible test imports.
_QDiskSpillRowView = collectives.QDiskSpillRowView
_q_spill_view = collectives.view_q_spill_rows


def release_screening_spills(W_by_role, *, keep_static: bool = False) -> None:
    """Idempotently release host/disk spills and owned ``DiskPoleStore`` inside ``W_by_role``."""
    if not isinstance(W_by_role, dict):
        return
    from .v_source import is_v_source

    def _release_non_resident(val) -> None:
        if val is None:
            return
        if is_v_source(val):
            if not val.is_resident:
                val.release()
            return
        try:
            st = q_store.wrap_q_store(val)
        except TypeError:
            return
        if not st.is_resident and st.writable:
            st.release()

    ppm = W_by_role.get("ppm_prefitted")
    if ppm is not None:
        store = getattr(ppm, "disk_pole_store", None)
        if store is not None and hasattr(store, "release"):
            store.release()
        for attr in ("Omega_q", "B_q", "valid_mask_q", "B_odd_q"):
            _release_non_resident(getattr(ppm, attr, None))
    roles = ("probe",) if keep_static else ("static", "probe")
    for role in roles:
        if role in W_by_role:
            val = getattr(W_by_role[role], "values", W_by_role[role])
            _release_non_resident(val)
    gamma_rows = W_by_role.get("_gamma_rows")
    if isinstance(gamma_rows, dict):
        for g_val in gamma_rows.values():
            _release_non_resident(g_val)
        gamma_rows.clear()
    W_by_role.pop("_folded_head_terms", None)


def _slice_or_unfold_q_host(op_host, q: int, *, on_wedge: bool, mesh_xy):
    """Stage row ``q`` from a host/disk-staged ``QirrOperator`` (1-q direct slice or 1-q unfold)."""
    from symmetry_maps import unfold_isdf_operator
    from .v_source import VSource

    v_src = VSource.of(op_host.values, mesh_xy=mesh_xy)

    def _read_row(idx: int):
        return v_src.read_1q(int(idx), mesh_xy)

    if on_wedge or op_host.is_whole_zone():
        return _read_row(int(q))
    q_i = int(q)
    parent = int(op_host.irr_idx[q_i])
    sym_i = int(op_host.sym_idx[q_i])
    w_p = _read_row(parent)
    if (sym_i == 0
            and np.array_equal(np.asarray(op_host.sym_perm)[0], np.arange(int(w_p.shape[-1])))
            and not np.any(np.asarray(op_host.L_table)[0])):
        return w_p
    out = unfold_isdf_operator(
        w_p,
        irr_idx=np.asarray([0], dtype=np.int32),
        sym_idx=np.asarray([sym_i], dtype=np.int32),
        sym_perm=op_host.sym_perm,
        L_table=op_host.L_table,
        q_irr_frac=np.asarray(op_host.q_irr_frac, dtype=np.float64)[parent:parent + 1],
        mesh_xy=mesh_xy,
        n_sym_spatial=int(op_host.n_sym_spatial),
        trs_rule=op_host.trs_rule,
    )
    if out is not w_p and isinstance(w_p, jax.Array) and not w_p.is_deleted():
        w_p.delete()
    return out


@jax.jit
def _q_conj_pair_stats_1q(w_q, w_mq):
    """Fused 1-q ``[max|W_q - conj(W_{-q})|, max|W_q|]`` in one XLA module."""
    return jnp.stack([
        jnp.max(jnp.abs(w_q - jnp.conj(w_mq))).astype(jnp.float64),
        jnp.max(jnp.abs(w_q)).astype(jnp.float64),
    ])


def _q_conjugate_pair_stats_host_staged(
    W_host, W_template, kgrid, mesh_xy, *, q_indices=None, fetch_row_fn=None
) -> tuple[float, float]:
    """1-q host-staged (or disk-backed) ``(max|W_q - conj(W_{-q})|, max|W_q|)`` peaking at ``<= 2 * M`` GPU."""
    from symmetry_maps import q_negation_index
    from symmetry_maps import unfold_isdf_operator

    nq = int(W_host.shape[0])
    if nq == 0:
        return 0.0, 0.0
    qs = list(range(nq)) if q_indices is None else [int(q) for q in q_indices]
    if not qs:
        return 0.0, 0.0
    fetch = (
        (lambda idx: collectives.slice_host_spill(W_host, int(idx), int(idx) + 1))
        if fetch_row_fn is None else fetch_row_fn
    )
    q_neg = np.asarray(q_negation_index(tuple(int(v) for v in kgrid)), dtype=np.int64)
    qn = q_neg[np.asarray(W_template.full_rows, dtype=np.int64)]
    whole = W_template.is_whole_zone()
    stats_dev = []
    for q in qs:
        w_q = fetch(q)
        if whole:
            mq = int(qn[q])
            w_mq = w_q if mq == q else fetch(mq)
            stats_dev.append(_q_conj_pair_stats_1q(w_q, w_mq))
            if w_mq is not w_q and isinstance(w_mq, jax.Array) and not w_mq.is_deleted():
                w_mq.delete()
        else:
            parent_mq = int(W_template.irr_idx[int(qn[q])])
            sym_mq = int(W_template.sym_idx[int(qn[q])])
            w_par = (w_q if parent_mq == q else fetch(parent_mq))
            w_mq = unfold_isdf_operator(
                w_par,
                irr_idx=np.asarray([0], dtype=np.int32),
                sym_idx=np.asarray([sym_mq], dtype=np.int32),
                sym_perm=W_template.sym_perm,
                L_table=W_template.L_table,
                q_irr_frac=np.asarray(W_template.q_irr_frac, dtype=np.float64)[parent_mq:parent_mq + 1],
                mesh_xy=mesh_xy,
                n_sym_spatial=int(W_template.n_sym_spatial),
                trs_rule=W_template.trs_rule,
            )
            stats_dev.append(_q_conj_pair_stats_1q(w_q, w_mq))
            if isinstance(w_mq, jax.Array) and not w_mq.is_deleted():
                w_mq.delete()
            if w_mq is not w_par and w_par is not w_q and isinstance(w_par, jax.Array) and not w_par.is_deleted():
                w_par.delete()
        if isinstance(w_q, jax.Array) and not w_q.is_deleted():
            w_q.delete()
    dev = 0.0
    scale = 0.0
    for st in jax.device_get(stats_dev):
        st_arr = np.asarray(st, dtype=np.float64)
        dev = float(np.maximum(dev, float(st_arr[0])))
        scale = float(np.maximum(scale, float(st_arr[1])))
    return dev, scale


@jax.jit
def _probe_antihermitian_1q_stats(W_q_slice):
    """Per-q ``(max|(W - W^H)z|, max|Wz|)`` matching ``ppm_sigma._probe_antihermitian_residual``."""
    n = W_q_slice.shape[-1]
    phase = jnp.mod(jnp.arange(n, dtype=jnp.float64) * 0.6180339887498949, 1.0)
    z = jnp.exp(2j * jnp.pi * phase).astype(W_q_slice.dtype)
    w_z = jnp.einsum("qij,j->qi", W_q_slice, z)
    wh_z = jnp.conj(jnp.einsum("j,qji->qi", jnp.conj(z), W_q_slice))
    return jnp.max(jnp.abs(w_z - wh_z)), jnp.max(jnp.abs(w_z))


def _merge_covariance_reports(reports: list[dict]) -> dict | None:
    """Merge per-q ``policy.measure_covariance`` dicts into one parent-level summary."""
    valid = [r for r in reports if r is not None]
    if not valid:
        return None
    max_abs = 0.0
    scale = 0.0
    worst_rel = float("nan")
    worst_parent = 0
    worst_sym = 0
    n_sampled = 0
    n_avail = 0
    n_parents = 0
    for q_idx, r in enumerate(reports):
        if r is None:
            continue
        n_sampled += int(r.get("n_ops_sampled", 0))
        n_avail += int(r.get("n_ops_available", 0))
        n_parents += int(r.get("n_parents", 0))
        r_abs = float(r.get("max_abs", 0.0))
        r_sc = float(r.get("scale", 0.0))
        r_rel = float(r.get("max_rel", float("nan")))
        if r_sc > scale:
            scale = r_sc
        if np.isfinite(r_rel) and (not np.isfinite(worst_rel) or r_rel > worst_rel):
            worst_rel = r_rel
            max_abs = r_abs
            worst_parent = q_idx
            worst_sym = int(r.get("worst_sym", 0))
    return dict(
        max_rel=worst_rel,
        max_abs=max_abs,
        scale=scale,
        worst_parent=worst_parent,
        worst_sym=worst_sym,
        n_ops_sampled=n_sampled,
        n_ops_available=n_avail,
        n_parents=n_parents,
    )


def _disk_v_restart_allowed(config, tensors_filename: str | None) -> bool:
    """Return True only when ``tensors_filename`` holds this run's authenticated ``V_qmunu``.

    Matches ``disk_w0``'s guard (``restart_tensor_writes_enabled``) plus
    ``config.restart`` so a fresh run with ``write_restart_tensors=False``
    never silently streams a stale ``isdf_tensors*.h5`` left in ``tmp/``.
    """
    if bool(getattr(config, "restart", False)):
        return True
    if tensors_filename is None:
        return bool(getattr(config, "write_restart_tensors", True))
    from .gw_output import restart_tensor_writes_enabled

    return bool(restart_tensor_writes_enabled(config, tensors_filename))


@dataclass(frozen=True)
class _DiskVSpec:
    """Validated descriptor for 1-q streaming reads of ``V_qmunu`` (or ``V_qmunu_scr``) from a restart HDF5 file."""

    path: str
    mu_logical: int
    n_can: int
    dtype: np.dtype
    basis: object | None
    parent_disk_rows: np.ndarray
    full_bz_on_disk: bool
    dataset_name: str = "V_qmunu"


def _probe_disk_v(
    tensors_filename: str | None,
    V_op_in,
    meta,
    mesh_xy,
    *,
    dataset_name: str = "V_qmunu",
) -> _DiskVSpec | None:
    """Validate that ``tensors_filename`` holds a readable ``dataset_name`` matching ``V_op_in``."""
    if not tensors_filename:
        return None
    v_vals = getattr(V_op_in, "values", None)
    if v_vals is None or not hasattr(v_vals, "shape") or len(v_vals.shape) != 3:
        return None
    path_s = os.fspath(tensors_filename)
    ds_name = str(dataset_name)
    ready_attr = "V_scr_ready" if ds_name == "V_qmunu_scr" else "V_ready"

    def _read_meta():
        if not os.path.exists(path_s):
            return None
        from file_io.restart_bundle import open_h5_settled
        from ffi import _services
        _services.ensure_on_path()
        from symmetry_maps import dataset_q_storage, read_tables
        with open_h5_settled(path_s, "r") as f:
            if ds_name not in f:
                return None
            if ds_name == "V_qmunu_scr" and not bool(f.attrs.get("V_scr_ready", False)):
                return None
            ds = f[ds_name]
            if not bool(ds.attrs.get(ready_attr, True)) or ds.ndim != 3:
                return None
            v_shape = tuple(int(s) for s in ds.shape)
            v_dtype = str(ds.dtype)
            try:
                q_storage = dataset_q_storage(ds)
            except Exception:
                return None
            irr_idx_q = None
            q_irr_frac = None
            if q_storage == "ibz":
                try:
                    tbl = read_tables(f, ds_name)
                    irr_idx_q = np.asarray(tbl.irr_idx_q, dtype=np.int64)
                    q_irr_frac = np.asarray(tbl.q_irr_frac, dtype=np.float64)
                except Exception:
                    return None
            return {
                "shape": v_shape,
                "dtype": v_dtype,
                "q_storage": q_storage,
                "irr_idx_q": irr_idx_q,
                "q_irr_frac": q_irr_frac,
            }

    from file_io.commit_state import rank0_read_payload

    info = rank0_read_payload(
        path_s, stage="screening.disk_v_probe", read=_read_meta, mesh=mesh_xy,
    )
    if info is None:
        return None
    nq_disk, mu_d0, mu_d1 = (int(v) for v in info["shape"])
    mu_logical = int(meta.n_rmu)
    if mu_d0 != mu_logical or mu_d1 != mu_logical:
        return None
    if np.dtype(info["dtype"]) != np.dtype(v_vals.dtype):
        return None
    v_basis = getattr(meta, "mu_basis", None)
    if v_basis is not None and getattr(v_basis, "is_identity", False):
        v_basis = None
    v_shape_mem = tuple(int(s) for s in v_vals.shape)
    n_can = int(v_basis.n_canonical) if v_basis is not None else int(v_shape_mem[1])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if n_can < mu_logical or (n_can % px) != 0 or (n_can % py) != 0:
        return None
    nq_mem = int(v_shape_mem[0])
    nk_tot = int(meta.nk_tot)
    if info["q_storage"] == "ibz":
        if V_op_in.is_whole_zone() or nq_disk != nq_mem:
            return None
        if (info["irr_idx_q"] is None
                or not np.array_equal(info["irr_idx_q"], np.asarray(V_op_in.irr_idx, dtype=np.int64))):
            return None
        if (info["q_irr_frac"] is None
                or not np.allclose(info["q_irr_frac"], np.asarray(V_op_in.q_irr_frac, dtype=np.float64), atol=1e-12)):
            return None
        parent_disk_rows = np.arange(nq_mem, dtype=np.int64)
        full_bz_on_disk = False
    else:
        if nq_disk == nk_tot:
            full_rows = np.asarray(V_op_in.full_rows, dtype=np.int64)
            if full_rows.shape != (nq_mem,) or bool(np.any((full_rows < 0) | (full_rows >= nq_disk))):
                return None
            parent_disk_rows = full_rows
            full_bz_on_disk = True
        elif nq_disk == nq_mem and V_op_in.is_whole_zone():
            parent_disk_rows = np.arange(nq_mem, dtype=np.int64)
            full_bz_on_disk = True
        else:
            return None
    return _DiskVSpec(
        path=path_s,
        mu_logical=mu_logical,
        n_can=n_can,
        dtype=np.dtype(info["dtype"]),
        basis=v_basis,
        parent_disk_rows=parent_disk_rows,
        full_bz_on_disk=full_bz_on_disk,
        dataset_name=ds_name,
    )


def _unfold_1q_packed_row(op_meta, row_1q, q_full: int, parent_idx: int, *, mesh_xy):
    """Unfold one packed parent 1-q operator slice onto full-BZ row ``q_full``."""
    sym_i = int(op_meta.sym_idx[int(q_full)])
    if (sym_i == 0
            and np.array_equal(np.asarray(op_meta.sym_perm)[0], np.arange(int(row_1q.shape[-1])))
            and not np.any(np.asarray(op_meta.L_table)[0])):
        return row_1q
    from symmetry_maps import unfold_isdf_operator

    out = unfold_isdf_operator(
        row_1q,
        irr_idx=np.asarray([0], dtype=np.int32),
        sym_idx=np.asarray([sym_i], dtype=np.int32),
        sym_perm=op_meta.sym_perm,
        L_table=op_meta.L_table,
        q_irr_frac=np.asarray(op_meta.q_irr_frac, dtype=np.float64)[int(parent_idx):int(parent_idx) + 1],
        mesh_xy=mesh_xy,
        n_sym_spatial=int(op_meta.n_sym_spatial),
        trs_rule=op_meta.trs_rule,
    )
    if out is not row_1q and isinstance(row_1q, jax.Array) and not row_1q.is_deleted():
        row_1q.delete()
    return out


_POSIX_DIRECT_W0_MIN_FACE_BYTES = 4 * 1024 * 1024
_POSIX_PREFETCH_MIN_FACE_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class _DirectW0Spec:
    """Validated descriptor for direct 1-q GPU -> ``SlabIO``/POSIX streaming of ``W0_qmunu``."""

    path: str
    basis: object | None
    n_can: int
    overlap_dyson: bool
    use_posix_pwrite: bool = False


def _resolve_direct_w0_spec(
    direct_w0_path: str | None,
    *,
    chi0_shape: tuple[int, ...],
    use_ibz_w: bool,
    tables: dict | None,
    config,
    sym,
    centroid_indices,
    meta,
    mesh_xy,
    disk_v: _DiskVSpec | None,
    host_plan: ScreeningHostStagingPlan | None,
    host_avail_bytes: float | None = None,
    _force_posix_io: bool | None = None,
    print_fn: Callable = print,
) -> _DirectW0Spec | None:
    """Return a validated :class:`_DirectW0Spec` when direct 1-q W0 streaming applies, else ``None``."""
    from file_io.commit_state import agreed_path_exists

    if not direct_w0_path or not agreed_path_exists(direct_w0_path, mesh=mesh_xy):
        return None
    if len(chi0_shape) != 3:
        return None
    from runtime.padding import padded_mu_axis
    from .gw_output import restart_tensor_writes_enabled
    from .restart_q_storage import resolve_restart_q_storage_for_run

    if not restart_tensor_writes_enabled(config, direct_w0_path):
        return None
    mu_basis_raw = getattr(meta, "mu_basis", None)
    lattice = (
        None if (centroid_indices is None or mu_basis_raw is None)
        else getattr(mu_basis_raw, "lattice", None)
    )
    qirr_res = resolve_restart_q_storage_for_run(
        config, sym=sym, centroid_indices=centroid_indices,
        lattice=lattice, print_fn=print_fn, context="W0 early disk-backed flush")
    if use_ibz_w and tables is not None:
        irr = np.asarray(tables["irr_idx"])
        sidx = np.asarray(tables["sym_idx"])
        is_whole_zone_w = (
            int(chi0_shape[0]) == int(irr.shape[0])
            and np.array_equal(irr, np.arange(int(irr.shape[0])))
            and not np.any(sidx)
        )
    else:
        is_whole_zone_w = True
    if not (qirr_res.store_wedge or is_whole_zone_w):
        return None

    w0_basis = (
        None if (mu_basis_raw is None or getattr(mu_basis_raw, "is_identity", False))
        else mu_basis_raw
    )
    if w0_basis is not None:
        if not (
            hasattr(w0_basis, "unpack_operator")
            and hasattr(w0_basis, "n_packed")
            and hasattr(w0_basis, "n_canonical")
        ):
            return None
        if (int(chi0_shape[1]) != int(w0_basis.n_packed)
                or int(chi0_shape[2]) != int(w0_basis.n_packed)):
            return None
        n_can = int(w0_basis.n_canonical)
    else:
        n_can = int(chi0_shape[1])
        if int(chi0_shape[2]) != n_can:
            return None

    mu_tag = padded_mu_axis(int(meta.n_rmu), mesh_xy)
    if n_can != int(mu_tag.carrier):
        return None

    ranks_i = max(1, int(mesh_xy.size))
    m_bytes = (
        16.0
        * float(max(int(chi0_shape[1]) * int(chi0_shape[2]), n_can * n_can))
        / float(ranks_i)
    )
    m_can_bytes = 16.0 * float(n_can * n_can) / float(ranks_i)
    has_overlap_room = (
        host_plan is None
        or float(host_plan.budget_bytes) <= 0.0
        or (float(host_plan.dyson_t2_bytes) + m_bytes) <= float(host_plan.budget_bytes)
    )
    has_host_stage_room = (
        True if host_avail_bytes is None
        else (float(host_avail_bytes) >= 1.5 * m_can_bytes)
    )
    can_posix_geom = (n_can % ranks_i == 0) and ((n_can // ranks_i) >= 1)
    if _force_posix_io is False:
        use_posix_pwrite = False
    elif _force_posix_io is True:
        use_posix_pwrite = bool(can_posix_geom and has_host_stage_room)
    else:
        use_posix_pwrite = bool(
            can_posix_geom
            and m_can_bytes > float(_POSIX_DIRECT_W0_MIN_FACE_BYTES)
            and has_host_stage_room
        )
    # Contiguous POSIX pwrite frees GPU W0_q immediately after <=256 MiB host staging
    # and writes disjointly from V_qmunu, so overlap_dyson stays safe even with disk_v
    # or tight HBM.  The SlabIO path keeps GPU W0_q live and shares _CollectiveLane.
    overlap_dyson = True if use_posix_pwrite else bool(disk_v is None and has_overlap_room)
    return _DirectW0Spec(
        path=os.fspath(direct_w0_path),
        basis=w0_basis,
        n_can=n_can,
        overlap_dyson=overlap_dyson,
        use_posix_pwrite=use_posix_pwrite,
    )


def _writer_supports_strip_overlap(writer) -> bool:
    if writer is None:
        return False
    if bool(getattr(writer, "supports_strip_overlap", False)):
        return True
    inner = getattr(writer, "_inner", None)
    return bool(getattr(inner, "supports_strip_overlap", False)) if inner is not None else False


def _probe_1q_d2h_overlap_allowed(
    *arrays,
    limit_bytes: int | None = None,
    writer=None,
) -> bool:
    """Allow async D2H overlap when tensors fit the pinned burst cap or ``writer`` enforces bounded strips."""
    if _writer_supports_strip_overlap(writer):
        return True
    cap = int(
        collectives.PINNED_BURST_FLUSH_BYTES if limit_bytes is None else limit_bytes
    )
    total_bytes = 0
    for arr in arrays:
        if arr is None:
            continue
        shards = getattr(arr, "addressable_shards", None)
        if shards:
            total_bytes += int(shards[0].data.nbytes)
        else:
            total_bytes += int(getattr(arr, "nbytes", 0))
    return total_bytes < cap


def _submit_probe_1q_pole_writes(
    writer,
    q: int,
    *,
    Omega_host,
    B_host,
    valid_host,
    a_odd_host,
    o_q,
    b_q,
    g_q,
    anti_q,
    ordered: bool,
) -> None:
    """Submit 1-q GN/HL-PPM pole D2H writes via ``QStore`` while capping concurrent PJRT pinned bursts."""
    omega_st = q_store.wrap_q_store(Omega_host)
    b_st = q_store.wrap_q_store(B_host)
    valid_st = q_store.wrap_q_store(valid_host)
    odd_st = q_store.wrap_q_store(a_odd_host) if (ordered and anti_q is not None and a_odd_host is not None) else None

    if writer is None:
        omega_st.put_device(q, o_q, delete=True)
        b_st.put_device(q, b_q, delete=True)
        valid_st.put_device(q, g_q, delete=True)
        if odd_st is not None:
            odd_st.put_device(q, anti_q, delete=True)
        return
    # Overlap (Omega, B, valid[, anti_q]) whenever either:
    # (a) writer enforces bounded <= 2 * 256 MiB <= 512 MiB strip-chunked overlap
    #     (AsyncQHostWriter.supports_strip_overlap=True), OR
    # (b) their combined 1-q local shard bytes stay strictly below
    #     PINNED_BURST_FLUSH_BYTES (512 MiB).
    # Otherwise serialize every submit with flush_prior=True and overlap=False.
    is_store_writer = isinstance(writer, q_store.AsyncQStoreWriter)
    strip_overlap = _writer_supports_strip_overlap(writer)
    allow_overlap = _probe_1q_d2h_overlap_allowed(
        o_q, b_q, g_q, anti_q if ordered else None,
        writer=writer,
    )

    def _tgt(st: q_store.QStoreBase, orig):
        return st if is_store_writer else orig

    if odd_st is not None:
        writer.submit(
            _tgt(odd_st, a_odd_host), q, anti_q,
            delete=True,
            overlap=bool(strip_overlap and allow_overlap),
            flush_prior=not allow_overlap,
        )
    ov = bool(allow_overlap)
    fp = not allow_overlap
    writer.submit(_tgt(omega_st, Omega_host), q, o_q, delete=True, overlap=ov, flush_prior=fp)
    writer.submit(_tgt(b_st, B_host), q, b_q, delete=True, overlap=ov, flush_prior=fp)
    writer.submit(_tgt(valid_st, valid_host), q, g_q, delete=True, overlap=ov, flush_prior=fp)


def _dyson_la_route_label(
    dyson_solver,
    meta,
    nq: int,
    mesh_xy,
    *,
    host_staged_tier: int = 0,
    batched_route: str | None = None,
) -> str:
    """Return terse Dyson LA route tag (``'local-batch'`` or ``'dist-face'``) without raising.

    Prefers any realized ``RoutingDecision.route`` for ``solve_lu`` / ``sample_dyson`` /
    ``dyson`` recorded in ``distrib_la``; when queried ahead of ``solve_w``, resolves
    both ``_dyson_route_plan`` and Route C (``batch_reshard`` / ``one_device``) so
    local-batch solves are never mislabeled as ``dist-face``.
    """
    try:
        from distrib_la import routing_decisions
        for dec in reversed(routing_decisions()):
            if getattr(dec, "op", None) in ("solve_lu", "sample_dyson", "dyson"):
                rt = str(getattr(dec, "route", "") or "").strip().lower()
                if rt:
                    return (
                        "local-batch"
                        if ("local" in rt or "batch_reshard" in rt or "one_device" in rt)
                        else "dist-face"
                    )
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        log.debug("  [screening] routing_decisions lookup fallback: %s", exc)
    try:
        from .w_dyson import _dyson_route_plan, _normalize_dyson_mode
        n_rmu = int(getattr(meta, "n_rmu_padded", getattr(meta, "n_rmu", 1)))
        dyson_norm = _normalize_dyson_mode(dyson_solver)
        route, room, _ = _dyson_route_plan(
            dyson_norm, n_rmu, max(1, int(nq)), mesh_xy,
            host_staged_tier=int(host_staged_tier),
        )
        if route == "local":
            return "local-batch"
        eff_br = (
            "auto" if (route != dyson_norm)
            else str(batched_route or "auto").strip().lower()
        )
        if eff_br == "batch_reshard":
            return "local-batch"
        try:
            from distrib_la import resolve_backend
            resolved = str(
                resolve_backend("solve_lu", "distributed", mesh_xy, n=n_rmu, room=room)
            ).strip().lower()
            if resolved == "one_device":
                return "local-batch"
        except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
            log.debug("  [screening] resolve_backend lookup fallback: %s", exc)
        return "dist-face"
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError):
        br_s = str(batched_route or "").strip().lower()
        if br_s == "batch_reshard":
            return "local-batch"
        return "dist-face" if str(dyson_solver or "").strip().lower() == "distributed" else "local-batch"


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
    from .ppm_pipeline import release_cusolvermp_workspace
    from .qsgw_head import can_eagerly_fold_screening_head, fold_screening_head_role
    from .v_q_g_flat import q_wedge
    from .w_isdf import compute_chi0, precompile_chi0, solve_w

    wedge = q_wedge(
        sym=sym, centroid_indices=centroid_indices, meta=meta,
        context="W[static] Dyson solve q-grid reduction (host-staged)",
    )
    use_ibz_w = wedge is not None
    nq_solve = (int(np.asarray(sym.q_irr_full_idx).shape[0]) if use_ibz_w
                else int(meta.nk_tot))
    q_sel = sym.q_irr_full_idx if use_ibz_w else None
    _mu = int(meta.n_rmu)
    _w = "W[static]"
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    with timing.section("gw_jax.chi0_W"):
        with jax_profile.trace_section("chi0_W"):
            if occupation_state is not None:
                from .w_isdf import compute_chi0_matsubara, _w_solve_pref_scalar
                with timing.section("chi.exec", announce=True,
                                    label=f"{_w} finite-temperature static response"):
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
                            "GATE static_fermi_surface_swap: got shape "
                            f"{tuple(swap.shape)}; want {expected}, the chi0 carrier")
                    with timing.section("chi.gamma_static", announce=True,
                                        label=f"{_w} Gamma Fermi-surface block: head measure"):
                        chi0_q = chi0_q.at[0].add(swap[0] / _w_solve_pref_scalar(meta))
                        timing.stage_wait(chi0_q)
                chi0_on_ibz = False
            else:
                if chi0_disk_spill is not None:
                    _st_mu = int(V_op_host.values.shape[1])
                    _st_nq = nq_solve if use_ibz_w else int(meta.nk_tot)
                    chi0_disk_spill.reset_for_reuse((_st_nq, _st_mu, _st_mu), np.complex128, nat)
                with timing.section("chi.compile", announce=True,
                                    label=f"{_w} chi0 compile"):
                    precompile_chi0(wfns, quad, meta, mesh_xy,
                                    energy_reference=e_ref, selected_q=q_sel,
                                    return_host_spill=True)
                with timing.section(
                        "chi.exec", announce=True,
                        label=f"{_w} chi0 build "
                              f"({len(np.asarray(quad.tau))} tau nodes, "
                              f"{nq_solve if use_ibz_w else int(meta.nk_tot)} q, mu={_mu})"):
                    chi0_q = compute_chi0(wfns, quad, meta, mesh_xy,
                                          energy_reference=e_ref, selected_q=q_sel,
                                          return_host_spill=True,
                                          out_spill=chi0_disk_spill)
                    if not collectives.is_host_spill(chi0_q):
                        timing.stage_wait(chi0_q)
                chi0_on_ibz = use_ibz_w

            from file_io.restart_bundle import is_disk_v_source as _is_disk_v_st
            from .v_source import VSource as _VSource_st
            split_v_scr = bool(V_op_scr_host is not None and V_op_scr_host is not V_op_host)
            v_op_dyson = V_op_scr_host if split_v_scr else V_op_host
            disk_v_dyson = disk_v_scr if split_v_scr else disk_v

            def _bind_static_v_source(v_op_arg, disk_v_arg, label_v):
                _v_lazy = (disk_v_arg is None) and _is_disk_v_st(v_op_arg.values)
                v_src_out = None
                v_spill_out = None
                disk_rows_out = None
                if use_ibz_w:
                    w_full_rows = wedge[0]["full_rows"]
                    if np.array_equal(np.asarray(v_op_arg.full_rows), np.asarray(w_full_rows)):
                        if disk_v_arg is not None:
                            disk_rows_out = disk_v_arg.parent_disk_rows
                        elif _v_lazy:
                            v_src_out = _VSource_st.of(v_op_arg.values)
                        else:
                            v_spill_out = v_op_arg.values
                    elif v_op_arg.is_whole_zone():
                        if disk_v_arg is not None:
                            disk_rows_out = disk_v_arg.parent_disk_rows[
                                np.asarray(w_full_rows, dtype=np.int64)
                            ]
                        elif _v_lazy:
                            v_src_out = _VSource_st.of(v_op_arg.values).select_rows(
                                np.asarray(w_full_rows, dtype=np.int64),
                            )
                        else:
                            v_spill_out = collectives.view_q_spill_rows(v_op_arg.values, w_full_rows)
                    else:
                        raise ValueError(f"Host-staged static Dyson: {label_v} wedge disagrees with W wedge")
                else:
                    if not v_op_arg.is_whole_zone():
                        raise ValueError(
                            f"Host-staged static Dyson on full BZ requires whole-zone {label_v}")
                    if disk_v_arg is not None:
                        disk_rows_out = disk_v_arg.parent_disk_rows
                    elif _v_lazy:
                        v_src_out = _VSource_st.of(v_op_arg.values)
                    else:
                        v_spill_out = v_op_arg.values
                return v_spill_out, v_src_out, disk_rows_out

            if use_ibz_w:
                with timing.section("W.slice_to_ibz"):
                    V_solve_spill, v_src_static, static_disk_rows = _bind_static_v_source(
                        v_op_dyson, disk_v_dyson, "V_q_scr" if split_v_scr else "V_q"
                    )
                    if split_v_scr:
                        V_bare_static_spill, v_src_bare_static, bare_static_disk_rows = _bind_static_v_source(
                            V_op_host, disk_v, "V_q"
                        )
                    else:
                        V_bare_static_spill = v_src_bare_static = bare_static_disk_rows = None
                    if chi0_on_ibz:
                        chi0_q_solve = chi0_q
                    else:
                        from symmetry_maps import slice_q_full_to_ibz
                        chi0_q_solve = slice_q_full_to_ibz(
                            chi0_q, sym.q_irr_full_idx, out_sharding=nat)
                    del chi0_q
                    if not collectives.is_host_spill(chi0_q_solve):
                        chi0_q_solve.block_until_ready()
            else:
                V_solve_spill, v_src_static, static_disk_rows = _bind_static_v_source(
                    v_op_dyson, disk_v_dyson, "V_q_scr" if split_v_scr else "V_q"
                )
                if split_v_scr:
                    V_bare_static_spill, v_src_bare_static, bare_static_disk_rows = _bind_static_v_source(
                        V_op_host, disk_v, "V_q"
                    )
                else:
                    V_bare_static_spill = v_src_bare_static = bare_static_disk_rows = None
                chi0_q_solve = chi0_q

            # Spill chi0(0) to QHostSpill BEFORE lr_channels.begin so full-Q chi0
            # is freed from GPU HBM before W.lr_channels runs 1-q contractions;
            # when 2D sub-tile chi0 streamed directly into QHostSpill, reuse it directly.
            if collectives.is_host_spill(chi0_q_solve):
                chi0_host = chi0_q_solve
            elif chi0_disk_spill is not None:
                with timing.section("chi.spill_to_host"):
                    chi0_disk_spill.reset_for_reuse(
                        tuple(int(s) for s in chi0_q_solve.shape),
                        np.dtype(chi0_q_solve.dtype),
                        nat,
                    )
                    collectives.write_q_host_slice(chi0_disk_spill, 0, chi0_q_solve, delete=True)
                    chi0_disk_spill.flush(agree=True)
                    chi0_host = chi0_disk_spill
            else:
                with timing.section("chi.spill_to_host"):
                    chi0_host = collectives.spill_to_q_host(chi0_q_solve, delete=True)
            del chi0_q_solve
            W0_host = None
            fchiw_slices: list = []
            W0_gamma_box: list = [None]
            try:
                from . import lr_channels
                _lr_restart_path = (
                    direct_w0_path
                    or tensors_filename
                    or (disk_v.path if disk_v is not None else None)
                )
                with timing.section("W.lr_channels"):
                    lr = lr_channels.begin(
                        chi0_host, config=config, meta=meta, sym=sym,
                        centroid_indices=centroid_indices, wedge=wedge,
                        mesh_xy=mesh_xy, tensors_filename=_lr_restart_path,
                        wfn=wfn)

                cov_deferred: list = []
                removed_dev_vals: list = []
                finite_dev_list: list = []
                conj_dev_list: list = []
                deferred_conj_qs: list[int] = []
                herm0_dev_box: list = [None]
                do_sanity = sanity.sanity_enabled()
                q_neg_full = np.asarray(
                    q_negation_index(tuple(int(v) for v in meta.kgrid)), dtype=np.int64
                )
                if use_ibz_w:
                    tables, policy = wedge
                    q_irr_frac = tables["q_irr_frac"]
                    sym_perm, L_table = tables["sym_perm"], tables["L_table"]
                    n_sym_spatial = tables["n_sym_spatial"]
                    q_full_idx_arr = np.asarray(jax.device_get(sym.q_irr_full_idx), dtype=np.int64)
                    n_self_neg = int(np.count_nonzero(policy.self_negative_q[q_full_idx_arr]))
                    cov_ops_budget = max(1, 64 // max(1, n_self_neg))
                    full_rows_s = np.asarray(tables["full_rows"], dtype=np.int64)
                    irr_idx_s = np.asarray(tables["irr_idx"], dtype=np.int64)
                    sym_idx_s = np.asarray(tables["sym_idx"], dtype=np.int64)
                    identity_sym0 = (
                        np.array_equal(
                            np.asarray(sym_perm)[0],
                            np.arange(int(chi0_host.shape[-1])),
                        )
                        and not np.any(np.asarray(L_table)[0])
                    )
                else:
                    tables = policy = None
                    q_full_idx_arr = None
                    cov_ops_budget = 64
                    full_rows_s = irr_idx_s = sym_idx_s = None
                    identity_sym0 = False

                _static_stage_plan = stage_plan
                _static_host_avail = None
                if direct_w0_path or disk_v_dyson is not None or (split_v_scr and disk_v is not None):
                    if _static_stage_plan is None:
                        _static_stage_plan = _stage_plan_mod.plan_stage_memory(
                            "screening.static_host_staged",
                            mesh_xy=None,
                            entry_room_override=0,
                        )
                    _static_host_avail = float(_static_stage_plan.host_budget_bytes)

                direct_w0 = _resolve_direct_w0_spec(
                    direct_w0_path,
                    chi0_shape=tuple(int(s) for s in chi0_host.shape),
                    use_ibz_w=use_ibz_w,
                    tables=tables,
                    config=config,
                    sym=sym,
                    centroid_indices=centroid_indices,
                    meta=meta,
                    mesh_xy=mesh_xy,
                    disk_v=disk_v_dyson,
                    host_plan=host_plan,
                    host_avail_bytes=_static_host_avail,
                    _force_posix_io=_force_posix_io,
                    print_fn=print_fn,
                )
                if direct_w0 is not None:
                    # 0 B metadata-only QHostSpill shell (never populates q_shards);
                    # avoids allocate_q_host_spill and skips the full Q*M W0_host RAM buffer.
                    W0_host = collectives.QHostSpill(
                        shape=tuple(int(s) for s in chi0_host.shape),
                        dtype=np.dtype(np.complex128),
                        sharding=nat,
                        q_shards=[None] * int(chi0_host.shape[0]),
                    )
                    log.info(
                        f"  [screening disk_backed_w0] direct-streaming 1-q W0_qmunu GPU -> "
                        f"{os.path.basename(direct_w0.path)} (0 B W0_host, "
                        f"overlap_dyson={direct_w0.overlap_dyson}"
                        f"{', posix_pwrite' if direct_w0.use_posix_pwrite else ''})"
                    )
                else:
                    W0_host = collectives.allocate_q_host_spill(chi0_host.shape, np.complex128, nat)

                eager_fold_static = bool(
                    folded_head_out is not None
                    and can_eagerly_fold_screening_head(iteration_head_response, config)
                )

                bare_static_reader_box: list = [None]

                def _on_static_q(q: int, W_c: jax.Array, V_scr_q: jax.Array | None = None):
                    if lr is not None:
                        # CRITICAL Woodbury invariant: feed W_scr(0) BEFORE adding Delta V_high.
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
                            if isinstance(w0_scr_2d, jax.Array) and not w0_scr_2d.is_deleted():
                                w0_scr_2d.delete()
                        _v_bare_q = bare_static_reader_box[0](q)
                        try:
                            W_c = _add_delta_v_high_program(mesh_xy)(W_c, _v_bare_q, V_scr_q)
                        finally:
                            if isinstance(_v_bare_q, jax.Array) and not _v_bare_q.is_deleted():
                                _v_bare_q.delete()
                            del _v_bare_q
                    if use_ibz_w:
                        cov_dev_q, cov_fin_q = policy.measure_covariance(
                            W_c, q_irr_frac=q_irr_frac[q:q + 1],
                            q_irr_full_idx=q_full_idx_arr[q:q + 1],
                            sym_mats_k=sym.sym_mats_k, sym_perm=sym_perm,
                            L_table=L_table,
                            ops_budget=cov_ops_budget,
                            defer_host_sync=True)
                        cov_deferred.append((cov_dev_q, cov_fin_q))
                        W_c, rem_dev_q = policy.project_fixed_q(
                            W_c, q_full_idx_arr[q:q + 1], donate=True,
                            defer_host_sync=True)
                        if rem_dev_q is not None:
                            removed_dev_vals.append(rem_dev_q)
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
                            elif direct_w0 is not None:
                                W0_gamma_box[0] = collectives.spill_to_q_host(W_c, delete=False)
                        if do_sanity and w0_2d is not None:
                            herm0_dev_box[0] = sanity._herm_stats(w0_2d)
                        if isinstance(w0_2d, jax.Array) and not w0_2d.is_deleted():
                            w0_2d.delete()
                    if do_sanity:
                        finite_dev_list.append((
                            q, int(W_c.size),
                            sanity.finite_stats_program(
                                W_c.shape, W_c.dtype, getattr(W_c, "sharding", None)
                            )(W_c),
                        ))
                        if use_ibz_w:
                            mq_full = int(q_neg_full[int(full_rows_s[q])])
                            parent_mq = int(irr_idx_s[mq_full])
                            if parent_mq == q:
                                sym_mq = int(sym_idx_s[mq_full])
                                if sym_mq == 0 and identity_sym0:
                                    w_mq = W_c
                                else:
                                    w_mq = unfold_isdf_operator(
                                        W_c,
                                        irr_idx=np.asarray([0], dtype=np.int32),
                                        sym_idx=np.asarray([sym_mq], dtype=np.int32),
                                        sym_perm=sym_perm,
                                        L_table=L_table,
                                        q_irr_frac=np.asarray(q_irr_frac, dtype=np.float64)[q:q + 1],
                                        mesh_xy=mesh_xy,
                                        n_sym_spatial=int(n_sym_spatial),
                                        trs_rule="conj",
                                    )
                                conj_dev_list.append(_q_conj_pair_stats_1q(W_c, w_mq))
                                if w_mq is not W_c and isinstance(w_mq, jax.Array) and not w_mq.is_deleted():
                                    w_mq.delete()
                            else:
                                deferred_conj_qs.append(q)
                        else:
                            if int(q_neg_full[q]) == q:
                                conj_dev_list.append(_q_conj_pair_stats_1q(W_c, W_c))
                            else:
                                deferred_conj_qs.append(q)
                    return W_c

                _route_notes = []
                if disk_v is not None:
                    _route_notes.append("disk_v")
                if direct_w0 is not None:
                    _route_notes.append("direct_w0")
                _route_suffix = f", {'+'.join(_route_notes)}" if _route_notes else ""
                _progress_title = (
                    "static Dyson W(0) (1-q disk-V + direct W0)"
                    if (disk_v is not None and direct_w0 is not None) else
                    "static Dyson W(0) (1-q direct W0)"
                    if direct_w0 is not None else
                    "static Dyson W(0) (1-q disk-V)"
                    if disk_v is not None else
                    "static Dyson W(0) (1-q host-staged)"
                )
                with timing.section(
                        "W.exec", announce=True,
                        label=f"{_w} Dyson solve T2 1-q host-staged ({nq_solve} q, mu={_mu}, "
                              f"{'IBZ wedge' if use_ibz_w else 'full BZ'}{_route_suffix})"):
                    import contextlib as _cl
                    import time as _t_w0
                    import types as _types
                    _w0_writer = None
                    _w0_close_extra_s = [0.0]
                    _w0_close_t0 = [None]
                    with _cl.ExitStack() as _static_stack:
                        from file_io.slab_io import SlabIO, SlabPrefetcher

                        _v_pf = None
                        _v_toks: dict[int, object] = {}
                        _use_posix_w0 = bool(direct_w0 is not None and direct_w0.use_posix_pwrite)
                        _pf_min_bytes = (
                            0 if _force_posix_io is True
                            else (1 << 62) if _force_posix_io is False
                            else _POSIX_PREFETCH_MIN_FACE_BYTES
                        )
                        _v_pf_avail = _static_host_avail
                        if _use_posix_w0 and _v_pf_avail is not None:
                            _m_w0_can = (
                                16.0 * float(direct_w0.n_can * direct_w0.n_can)
                                / float(max(1, int(mesh_xy.size)))
                            )
                            _v_pf_avail = max(0.0, _v_pf_avail - _m_w0_can)

                        _same_file = (
                            direct_w0 is not None
                            and disk_v_dyson is not None
                            and os.path.abspath(disk_v_dyson.path) == os.path.abspath(direct_w0.path)
                        )
                        _w0_sio = None
                        if direct_w0 is not None:
                            from .gw_output import DirectW0SlabWriter

                            def _finish_w0_sio_close():
                                if _w0_close_t0[0] is not None:
                                    _w0_close_extra_s[0] += max(0.0, _t_w0.perf_counter() - _w0_close_t0[0])

                            if _same_file:
                                _want_posix_same = bool(_use_posix_w0 and _force_posix_io is not False)
                                _v_probe = None
                                if _want_posix_same:
                                    _v_probe = SlabPrefetcher(
                                        _types.SimpleNamespace(path=disk_v_dyson.path, mesh=mesh_xy),
                                        disk_v_dyson.dataset_name,
                                        partition_spec=P(None, "x", "y"),
                                        shard_shape=(1, disk_v_dyson.n_can, disk_v_dyson.n_can),
                                        dtype=disk_v_dyson.dtype,
                                        host_avail_bytes=_v_pf_avail,
                                        min_face_bytes=_pf_min_bytes,
                                        allow_contig=True,
                                        require_committed=True,
                                    )
                                if _v_probe is not None and _v_probe.is_contig:
                                    _w0_writer = _static_stack.enter_context(
                                        DirectW0SlabWriter(
                                            direct_w0.path,
                                            src_shape=tuple(int(s) for s in chi0_host.shape),
                                            dtype=np.complex128,
                                            n_rmu_logical=int(meta.n_rmu),
                                            mesh=mesh_xy,
                                            mu_basis=direct_w0.basis,
                                            name="W0_qmunu",
                                            slab_io=None,
                                            overlap_dyson=bool(direct_w0.overlap_dyson),
                                            use_posix_pwrite=True,
                                        )
                                    )
                                    _v_pf = _static_stack.enter_context(_v_probe)
                                else:
                                    if _v_probe is not None:
                                        _v_probe.close(suppress_error=True)
                                    _use_posix_w0 = False
                                    _static_stack.callback(_finish_w0_sio_close)
                                    _t_sio_open = _t_w0.perf_counter()
                                    _w0_sio = _static_stack.enter_context(
                                        SlabIO(direct_w0.path, mode="a", mesh=mesh_xy)
                                    )
                                    _w0_close_extra_s[0] += max(0.0, _t_w0.perf_counter() - _t_sio_open)
                                    _v_pf = _static_stack.enter_context(
                                        _w0_sio.open_prefetch(
                                            disk_v_dyson.dataset_name,
                                            partition_spec=P(None, "x", "y"),
                                            shard_shape=(1, disk_v_dyson.n_can, disk_v_dyson.n_can),
                                            dtype=disk_v_dyson.dtype,
                                            host_avail_bytes=_v_pf_avail,
                                            min_face_bytes=_pf_min_bytes,
                                            allow_contig=False,
                                        )
                                    )
                                    _static_stack.callback(lambda: _w0_close_t0.__setitem__(0, _t_w0.perf_counter()))
                                    _w0_writer = _static_stack.enter_context(
                                        DirectW0SlabWriter(
                                            direct_w0.path,
                                            src_shape=tuple(int(s) for s in chi0_host.shape),
                                            dtype=np.complex128,
                                            n_rmu_logical=int(meta.n_rmu),
                                            mesh=mesh_xy,
                                            mu_basis=direct_w0.basis,
                                            name="W0_qmunu",
                                            slab_io=_w0_sio,
                                            overlap_dyson=False,
                                            use_posix_pwrite=False,
                                        )
                                    )
                            else:
                                if _use_posix_w0:
                                    _w0_writer = _static_stack.enter_context(
                                        DirectW0SlabWriter(
                                            direct_w0.path,
                                            src_shape=tuple(int(s) for s in chi0_host.shape),
                                            dtype=np.complex128,
                                            n_rmu_logical=int(meta.n_rmu),
                                            mesh=mesh_xy,
                                            mu_basis=direct_w0.basis,
                                            name="W0_qmunu",
                                            slab_io=None,
                                            overlap_dyson=bool(direct_w0.overlap_dyson),
                                            use_posix_pwrite=True,
                                        )
                                    )
                                else:
                                    _static_stack.callback(_finish_w0_sio_close)
                                    _t_sio_open = _t_w0.perf_counter()
                                    _w0_sio = _static_stack.enter_context(
                                        SlabIO(direct_w0.path, mode="a", mesh=mesh_xy)
                                    )
                                    _w0_close_extra_s[0] += max(0.0, _t_w0.perf_counter() - _t_sio_open)
                                    _static_stack.callback(lambda: _w0_close_t0.__setitem__(0, _t_w0.perf_counter()))
                                    _w0_writer = _static_stack.enter_context(
                                        DirectW0SlabWriter(
                                            direct_w0.path,
                                            src_shape=tuple(int(s) for s in chi0_host.shape),
                                            dtype=np.complex128,
                                            n_rmu_logical=int(meta.n_rmu),
                                            mesh=mesh_xy,
                                            mu_basis=direct_w0.basis,
                                            name="W0_qmunu",
                                            slab_io=_w0_sio,
                                            overlap_dyson=bool(
                                                direct_w0.overlap_dyson and (disk_v_dyson is None)
                                            ),
                                            use_posix_pwrite=False,
                                        )
                                    )
                                if disk_v_dyson is not None:
                                    _v_sio = _static_stack.enter_context(
                                        SlabIO(disk_v_dyson.path, mode="r", mesh=mesh_xy)
                                    )
                                    _v_pf = _static_stack.enter_context(
                                        _v_sio.open_prefetch(
                                            disk_v_dyson.dataset_name,
                                            partition_spec=P(None, "x", "y"),
                                            shard_shape=(1, disk_v_dyson.n_can, disk_v_dyson.n_can),
                                            dtype=disk_v_dyson.dtype,
                                            host_avail_bytes=_v_pf_avail,
                                            min_face_bytes=_pf_min_bytes,
                                            allow_contig=(_force_posix_io is not False),
                                        )
                                    )
                        elif disk_v_dyson is not None:
                            _v_sio = _static_stack.enter_context(
                                SlabIO(disk_v_dyson.path, mode="r", mesh=mesh_xy)
                            )
                            _v_pf = _static_stack.enter_context(
                                _v_sio.open_prefetch(
                                    disk_v_dyson.dataset_name,
                                    partition_spec=P(None, "x", "y"),
                                    shard_shape=(1, disk_v_dyson.n_can, disk_v_dyson.n_can),
                                    dtype=disk_v_dyson.dtype,
                                    host_avail_bytes=_v_pf_avail,
                                    min_face_bytes=_pf_min_bytes,
                                    allow_contig=(_force_posix_io is not False),
                                )
                            )

                        if _v_pf is not None and nq_solve > 0:
                            _v_toks[0] = _v_pf.submit(
                                (int(static_disk_rows[0]), 0, 0),
                                (1, disk_v_dyson.n_can, disk_v_dyson.n_can),
                                valid_shape=(1, disk_v_dyson.mu_logical, disk_v_dyson.mu_logical),
                            )

                        def _read_static_v_q(q: int, _pf=_v_pf, _toks=_v_toks, _dv=disk_v_dyson):
                            q_i = int(q)
                            row_idx = int(static_disk_rows[q_i])
                            tok = _toks.pop(q_i, None)
                            if tok is None:
                                tok = _pf.submit(
                                    (row_idx, 0, 0),
                                    (1, _dv.n_can, _dv.n_can),
                                    valid_shape=(1, _dv.mu_logical, _dv.mu_logical),
                                )
                            v_sl = _pf.get(tok)
                            if q_i + 1 < nq_solve:
                                _toks[q_i + 1] = _pf.submit(
                                    (int(static_disk_rows[q_i + 1]), 0, 0),
                                    (1, _dv.n_can, _dv.n_can),
                                    valid_shape=(1, _dv.mu_logical, _dv.mu_logical),
                                )
                            if _dv.basis is not None:
                                v_pk = _dv.basis.pack_operator(
                                    v_sl, spec=P(None, "x", "y"), consume=True)
                                if v_pk is not v_sl and isinstance(v_sl, jax.Array) and not v_sl.is_deleted():
                                    v_sl.delete()
                                v_sl = v_pk
                            return v_sl

                        if split_v_scr:
                            if disk_v is not None:
                                _bare_same_w0 = (
                                    direct_w0 is not None
                                    and os.path.abspath(disk_v.path) == os.path.abspath(direct_w0.path)
                                )
                                if _bare_same_w0 and _w0_sio is not None:
                                    _vb_pf = _static_stack.enter_context(
                                        _w0_sio.open_prefetch(
                                            disk_v.dataset_name,
                                            partition_spec=P(None, "x", "y"),
                                            shard_shape=(1, disk_v.n_can, disk_v.n_can),
                                            dtype=disk_v.dtype,
                                            host_avail_bytes=_v_pf_avail,
                                            min_face_bytes=_pf_min_bytes,
                                            allow_contig=False,
                                        )
                                    )
                                elif _bare_same_w0 and _use_posix_w0:
                                    _vb_pf = _static_stack.enter_context(
                                        SlabPrefetcher(
                                            _types.SimpleNamespace(path=disk_v.path, mesh=mesh_xy),
                                            disk_v.dataset_name,
                                            partition_spec=P(None, "x", "y"),
                                            shard_shape=(1, disk_v.n_can, disk_v.n_can),
                                            dtype=disk_v.dtype,
                                            host_avail_bytes=_v_pf_avail,
                                            min_face_bytes=_pf_min_bytes,
                                            allow_contig=True,
                                            require_committed=True,
                                        )
                                    )
                                else:
                                    _vb_sio = _static_stack.enter_context(
                                        SlabIO(disk_v.path, mode="r", mesh=mesh_xy)
                                    )
                                    _vb_pf = _static_stack.enter_context(
                                        _vb_sio.open_prefetch(
                                            disk_v.dataset_name,
                                            partition_spec=P(None, "x", "y"),
                                            shard_shape=(1, disk_v.n_can, disk_v.n_can),
                                            dtype=disk_v.dtype,
                                            host_avail_bytes=_v_pf_avail,
                                            min_face_bytes=_pf_min_bytes,
                                            allow_contig=(_force_posix_io is not False),
                                        )
                                    )

                                def _read_bare_disk_q(q: int, _pf=_vb_pf, _dv=disk_v):
                                    row_idx = int(bare_static_disk_rows[int(q)])
                                    tok = _pf.submit(
                                        (row_idx, 0, 0),
                                        (1, _dv.n_can, _dv.n_can),
                                        valid_shape=(1, _dv.mu_logical, _dv.mu_logical),
                                    )
                                    v_sl = _pf.get(tok)
                                    if _dv.basis is not None:
                                        v_pk = _dv.basis.pack_operator(
                                            v_sl, spec=P(None, "x", "y"), consume=True)
                                        if v_pk is not v_sl and isinstance(v_sl, jax.Array) and not v_sl.is_deleted():
                                            v_sl.delete()
                                        v_sl = v_pk
                                    return v_sl

                                bare_static_reader_box[0] = _read_bare_disk_q
                            elif v_src_bare_static is not None:
                                _static_stack.enter_context(
                                    v_src_bare_static.open_session(q_order=range(nq_solve))
                                )
                                bare_static_reader_box[0] = lambda q_i, _vs=v_src_bare_static: _vs.read_1q(q_i, mesh_xy)
                            else:
                                bare_static_reader_box[0] = lambda q_i, _sp=V_bare_static_spill: collectives.slice_host_spill(_sp, int(q_i), int(q_i) + 1)

                        if v_src_static is not None:
                            _static_stack.enter_context(
                                v_src_static.open_session(q_order=range(nq_solve))
                            )
                        _v_slice_fn = (
                            _read_static_v_q if disk_v_dyson is not None else (
                                (lambda q_i, _vs=v_src_static: _vs.read_1q(q_i, mesh_xy))
                                if v_src_static is not None else (
                                    (lambda q_i, _st=q_store.wrap_q_store(V_solve_spill, mesh_xy=mesh_xy):
                                     _st.get_device(int(q_i), int(q_i) + 1, mesh_xy=mesh_xy))
                                    if (direct_w0 is not None and direct_w0.use_posix_pwrite and V_solve_spill is not None)
                                    else None
                                )
                            )
                        )
                        _sh_s = tuple(int(s) for s in chi0_host.shape)
                        _qm_s = (
                            16.0 * float(_sh_s[0]) * float(_sh_s[1]) * float(_sh_s[2])
                            / float(max(1, int(mesh_xy.size)))
                            if len(_sh_s) == 3 else 0.0
                        )
                        _m_s = _qm_s / float(max(1, _sh_s[0])) if len(_sh_s) == 3 else 0.0
                        _static_est_f = (
                            float(host_plan.dyson_t2_bytes)
                            if (host_plan is not None and float(host_plan.dyson_t2_bytes) > 0.0)
                            else (4.0 * _m_s + _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, sym=sym))
                        )
                        _static_growth = 0.0 if direct_w0 is not None else _qm_s
                        with vacate_psi_faces_for_class2(
                            wfns,
                            mesh_xy,
                            estimated_peak_with_f=_static_est_f,
                            budget_bytes=(
                                float(host_plan.budget_bytes)
                                if (host_plan is not None and float(host_plan.budget_bytes) > 0.0)
                                else None
                            ),
                            pending_host_growth_bytes=_static_growth,
                            stage_label="static 1-q Dyson W(0)",
                            stage_plan=_static_stage_plan,
                        ):
                            solve_w(
                                None if (_v_slice_fn is not None) else V_solve_spill,
                                chi0_host, meta, mesh_xy,
                                v_slice_fn=_v_slice_fn,
                                on_q_solved=_on_static_q,
                                pass_v_to_callback=split_v_scr,
                                out_host=W0_host,
                                release_chi=True, write_output=True, host_staged_tier=2,
                                async_writer=_w0_writer,
                                progress_title=_progress_title)

                # ONE batched host sync for all deferred per-q scalars (inside cleanup try/except, P1-4).
                _cov_s_idxs = [i for i, (d, _) in enumerate(cov_deferred) if d is not None]
                _cov_s_devs = [cov_deferred[i][0] for i in _cov_s_idxs]
                _fin_s_devs = [st for _, _, st in finite_dev_list]
                (_cov_s_host, _rem_s_host, _fin_s_host,
                 _conj_s_host, _herm0_host) = jax.device_get((
                    _cov_s_devs, removed_dev_vals, _fin_s_devs,
                    conj_dev_list, herm0_dev_box[0],
                ))
                if do_sanity:
                    for (q_i, size_q, _), st_host in zip(finite_dev_list, _fin_s_host):
                        n_bad, n_nan, max_abs = (float(v) for v in np.asarray(st_host))
                        sanity.report_finite_stats(
                            f"{_w}[q={q_i}]",
                            (int(n_bad), int(n_nan), max_abs, int(size_q)),
                            print_fn=print_fn)
                    if _herm0_host is not None:
                        h_dev, h_scale = (float(v) for v in np.asarray(_herm0_host))
                        sanity.report_hermitian_residual(
                            f"{_w}[q=0]", h_dev, h_scale, rtol=1e-6, print_fn=print_fn)
                if lr is not None:
                    with timing.section("W.lr_channels"):
                        lr_channels.finish_from_fchiw(lr, fchiw_slices)
                        for sl in fchiw_slices:
                            if isinstance(sl, jax.Array) and not sl.is_deleted():
                                sl.delete()
                        fchiw_slices.clear()
                if use_ibz_w:
                    with timing.section("W.wedge_tables"):
                        _cov_s_by_i = dict(zip(_cov_s_idxs, _cov_s_host))
                        cov_reports = [
                            fin(_cov_s_by_i.get(i))
                            for i, (_, fin) in enumerate(cov_deferred)
                        ]
                        removed_vals = [float(np.asarray(v)) for v in _rem_s_host]
                        cov_merged = _merge_covariance_reports(cov_reports)
                        removed_merged = max(removed_vals) if removed_vals else None
                        if jax.process_index() == 0 and cov_merged is not None:
                            sanity.report_parent_covariance(
                                f"W[{_w}] IBZ parents", cov_merged, removed=removed_merged)
                        W0_op_host = QirrOperator(values=W0_host, trs_rule="conj", **tables)
                else:
                    W0_op_host = QirrOperator.whole_zone(W0_host)
                with timing.section("W.gate"):
                    if do_sanity:
                        dev = 0.0
                        scale = 0.0
                        for st in _conj_s_host:
                            st_arr = np.asarray(st, dtype=np.float64)
                            dev = float(np.maximum(dev, float(st_arr[0])))
                            scale = float(np.maximum(scale, float(st_arr[1])))
                        if deferred_conj_qs:
                            if direct_w0 is not None:
                                from file_io.restart_bundle import read_1q_face_sharded
                                from file_io.slab_io import SlabIO
                                with SlabIO(direct_w0.path, mode="r", mesh=mesh_xy) as _conj_sio:
                                    def _fetch_w0_disk_row(row_idx: int):
                                        w0_sl = read_1q_face_sharded(
                                            _conj_sio, "W0_qmunu", int(row_idx),
                                            mu_logical=int(meta.n_rmu),
                                            mu_pad=direct_w0.n_can,
                                            mesh_xy=mesh_xy,
                                            dtype=np.complex128,
                                        )
                                        if direct_w0.basis is not None:
                                            w0_pk = direct_w0.basis.pack_operator(
                                                w0_sl, spec=P(None, "x", "y"), consume=True)
                                            if w0_pk is not w0_sl and isinstance(w0_sl, jax.Array) and not w0_sl.is_deleted():
                                                w0_sl.delete()
                                            w0_sl = w0_pk
                                        return w0_sl

                                    dev_rem, scale_rem = _q_conjugate_pair_stats_host_staged(
                                        W0_host, W0_op_host, tuple(meta.kgrid), mesh_xy,
                                        q_indices=deferred_conj_qs,
                                        fetch_row_fn=_fetch_w0_disk_row)
                            else:
                                dev_rem, scale_rem = _q_conjugate_pair_stats_host_staged(
                                    W0_host, W0_op_host, tuple(meta.kgrid), mesh_xy,
                                    q_indices=deferred_conj_qs)
                            dev = float(np.maximum(dev, dev_rem))
                            scale = float(np.maximum(scale, scale_rem))
                        sanity.report_q_conjugate_residual(
                            f"{_w}[all q]", dev, scale, rtol=1e-5, print_fn=print_fn)
            except BaseException:
                collectives.release_host_spill(chi0_host)
                if W0_host is not None:
                    collectives.release_host_spill(W0_host)
                if W0_gamma_box[0] is not None:
                    collectives.release_host_spill(W0_gamma_box[0])
                for sl in fchiw_slices:
                    if isinstance(sl, jax.Array) and not sl.is_deleted():
                        sl.delete()
                fchiw_slices.clear()
                raise
            if folded_head_out is not None and "static" in folded_head_out:
                W0_gamma = None
            elif direct_w0 is not None:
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
                    "W0_qmunu", W0_host,
                    n_rmu_logical=int(meta.n_rmu),
                    q_irr_frac=tables["q_irr_frac"],
                    irr_idx_q=tables["irr_idx"],
                    sym_idx_q=tables["sym_idx"],
                    sym_perm=tables["sym_perm"],
                    L_table=tables["L_table"],
                    n_sym_spatial=tables["n_sym_spatial"],
                    mu_basis=getattr(meta, "mu_basis", None))

            if direct_w0 is not None and direct_w0_state is not None:
                direct_w0_state["spec"] = direct_w0
                if _w0_writer is not None:
                    direct_w0_state["elapsed_s"] = (
                        float(_w0_writer.elapsed_s) + float(_w0_close_extra_s[0])
                    )

    release_cusolvermp_workspace(mesh_xy)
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
    """Automatic host-staged screening + 1-q Dyson + fused 1-q GN/HL-PPM fit.

    ``V_q`` may be a live ``QirrOperator``/``jax.Array`` (which is immediately
    spilled to ``QHostSpill`` when ``release_v=True`` or copied to ``QHostSpill``
    with ``delete=False`` when borrowed) OR an already host-staged ``QirrOperator``
    whose ``.values`` is a ``QHostSpill`` (QSGW cached ``V_q_host``).
    """
    import time as _t
    from common import sanity
    from common.gpu_utils import record_host_hold
    from common.units import RYD_TO_EV
    from distrib_la import mesh_platform
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import QirrOperator, q_negation_index
    from .minimax_screening import (
        GN_PPM_EXTREME_TAIL_DIVISOR,
        _accumulate_hist16_int64,
        _extract_local_hist16_host,
        _gn_ppm_fit_1q_from_w,
        _scale_hist16_int64,
        build_imag_probe_response_rule,
        build_real_quadrature,
        finalize_host_staged_gn_ppm_fit,
    )
    from .ppm_pipeline import release_cusolvermp_workspace
    from .ppm_sigma import PPMBuildResult
    from .production_report import log_stage_row
    from .qsgw_head import (
        can_eagerly_fold_screening_head,
        fold_screening_head_role,
        static_fermi_surface_swap,
    )
    from .v_q_g_flat import q_wedge
    from .w_isdf import (
        compute_chi0,
        compute_chi0_imag_ordered,
        precompile_chi0,
        precompile_chi0_imag_ordered,
        solve_w,
    )

    if not requests:
        return {}

    try:
        from distrib_la import Plan
        Plan.record_routing_decision(
            stage="gw_jax.screening",
            op="host_staged_screening",
            shape=f"{getattr(getattr(V_q, 'values', V_q), 'shape', ())}",
            workspace_bytes=int(host_plan.staged_peak_bytes),
            room_bytes=int(host_plan.budget_bytes),
            route=f"host-staged-T{host_plan.dyson_tier}",
            reason=host_plan.reason,
            platform=mesh_platform(mesh_xy),
        )
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        log.debug("  [screening] record_routing_decision skipped: %s", exc)
    record_host_hold("screening.host_staged", float(host_plan.host_bytes))
    log.info(
        f"  screening host-staged route: Tier {host_plan.dyson_tier} Dyson "
        f"({host_plan.reason}; est peak {host_plan.staged_peak_bytes / 1e9:.2f} GB "
        f"vs resident {host_plan.resident_peak_bytes / 1e9:.2f} GB)"
    )

    from .gw_init_vcoul import resolve_screened_coulomb
    V_q_scr_eff, split_v_scr = resolve_screened_coulomb(
        V_q, V_q_scr=V_q_scr, config=config, meta=meta,
        tensors_filename=tensors_filename, mesh_xy=mesh_xy,
    )
    V_op_in = QirrOperator.of(V_q)
    _v_shape_in = tuple(int(s) for s in V_op_in.values.shape)
    _qm_live = (
        16.0 * float(_v_shape_in[0]) * float(_v_shape_in[1]) * float(_v_shape_in[2])
        / float(max(1, int(mesh_xy.size)))
        if len(_v_shape_in) == 3
        else 0.0
    )
    _m_live = _qm_live / float(max(1, int(_v_shape_in[0]))) if len(_v_shape_in) == 3 else 0.0
    from file_io.restart_bundle import is_disk_v_source as _is_disk_v_src

    def _stage_v_host_operator(v_op_arg, *, ds_name: str, can_release: bool):
        _is_lazy = _is_disk_v_src(v_op_arg.values)
        _dv_path = v_op_arg.values.path if _is_lazy else tensors_filename
        _dv = (
            _probe_disk_v(_dv_path, v_op_arg, meta, mesh_xy, dataset_name=ds_name)
            if (_dv_path is not None
                and (
                    _is_lazy
                    or (bool(getattr(host_plan, "disk_backed_v", False))
                        and can_release
                        and _disk_v_restart_allowed(config, _dv_path))
                ))
            else None
        )
        if _dv is not None:
            _vsh = tuple(int(s) for s in v_op_arg.values.shape)
            _vdt = np.dtype(v_op_arg.values.dtype)
            _vshd = v_op_arg.values.sharding
            _v_is_q_host = (
                (not _is_lazy)
                and collectives.is_q_spill(v_op_arg.values)
                and q_store.wrap_q_store(v_op_arg.values, mesh_xy=mesh_xy).tier == "host"
            )
            if not _is_lazy:
                q_store.wrap_q_store(v_op_arg.values, mesh_xy=mesh_xy).release()
            if _v_is_q_host:
                _v_host = v_op_arg
            else:
                _v_host = dataclasses.replace(
                    v_op_arg,
                    values=collectives.QHostSpill(
                        shape=_vsh,
                        dtype=_vdt,
                        sharding=_vshd,
                        q_shards=[None] * int(_vsh[0]),
                    ),
                )
            log.info(
                f"  [screening disk_backed_v] "
                f"{'lazy disk-backed' if _is_lazy else 'released host spill'} {ds_name} (0 B live); "
                f"streaming 1-q {ds_name} from {os.path.basename(_dv.path)}"
            )
        elif _is_lazy:
            _v_host = v_op_arg
        else:
            _v_hvals = collectives.ensure_q_host_spill(v_op_arg.values, consume=bool(can_release))
            _v_host = (
                v_op_arg if _v_hvals is v_op_arg.values
                else dataclasses.replace(v_op_arg, values=_v_hvals)
            )
        _owns = bool(
            (_v_host.values is not v_op_arg.values)
            and not _is_disk_v_src(_v_host.values)
            and _dv is None
        )
        return _v_host, _dv, _owns

    V_op_host, disk_v, _owns_v_op_host = _stage_v_host_operator(
        V_op_in, ds_name="V_qmunu", can_release=bool(release_v)
    )
    if split_v_scr:
        V_op_scr_in = QirrOperator.of(V_q_scr_eff)
        V_op_scr_host, disk_v_scr, _owns_v_op_scr_host = _stage_v_host_operator(
            V_op_scr_in, ds_name="V_qmunu_scr", can_release=bool(release_v)
        )
    else:
        V_op_scr_host = V_op_host
        disk_v_scr = disk_v
        _owns_v_op_scr_host = False

    # Step 1: Static role
    static_req = next((r for r in requests if r.role == "static"), None)
    probe_req = next((r for r in requests if r.role == "probe"), None)
    use_disk_poles = bool(
        probe_req is not None and getattr(host_plan, "disk_backed_poles", False)
    )
    use_disk_chi0 = bool(getattr(host_plan, "disk_backed_chi0", False))
    chi0_disk_spill = None
    if use_disk_chi0:
        _chi0_dir = collectives.resolve_scratch_dir(
            os.path.join(os.path.abspath(str(run_dir)), "tmp") if run_dir else None,
            os.path.dirname(os.path.abspath(str(tensors_filename))) if tensors_filename else None,
            fallback=os.path.join(os.getcwd(), "tmp"),
            prefer_non_dvs=True,
        )
        _nat_chi = NamedSharding(mesh_xy, P(None, "x", "y"))
        chi0_disk_spill = collectives.allocate_q_disk_spill(
            (max(1, int(_v_shape_in[0])), int(_v_shape_in[1]), int(_v_shape_in[2])),
            np.complex128,
            _nat_chi,
            scratch_dir=_chi0_dir,
            tag="chi0",
        )

    try:
        from file_io.commit_state import agreed_path_exists
        from .gw_output import restart_tensor_writes_enabled

        _tensors_exist_live = (
            agreed_path_exists(tensors_filename, mesh=mesh_xy)
            if tensors_filename is not None else False
        )
        # P0-6: Gate DirectW0SlabWriter on BOTH restart_tensor_writes_enabled
        # and allow_direct_w0 (default True for PPM, False for COHSEX/static_only
        # unless caller explicitly opts in) so write_restart_tensors=False or
        # allow_direct_w0=False never mutates tensors_filename or leaves an empty shell.
        _eff_allow_direct_w0 = (
            (probe_req is not None) if allow_direct_w0 is None
            else bool(allow_direct_w0)
        )
        _want_direct_w0 = (
            static_req is not None
            and _eff_allow_direct_w0
            and bool(host_plan.disk_backed_w0)
            and tensors_filename is not None
            and _tensors_exist_live
            and restart_tensor_writes_enabled(config, tensors_filename)
        )
        _disk_notes = []
        if disk_v is not None:
            _disk_notes.append("disk-V")
        if _want_direct_w0:
            _disk_notes.append("direct-W0")
        if use_disk_poles:
            _disk_notes.append("disk-poles")
        if use_disk_chi0:
            _disk_notes.append("disk-chi0")
        _disk_tag = "+".join(_disk_notes) if _disk_notes else "host-staged"
        _hs_dyson = _dyson_la_route_label(
            "auto", meta, int(_v_shape_in[0]), mesh_xy, host_staged_tier=int(host_plan.dyson_tier))
        log_stage_row(
            "screening route",
            f"1-q {_disk_tag} · Dyson {_hs_dyson}",
        )

        W_by_role: dict = {
            "_host_staging_plan": host_plan,
            "_host_staged_plan": host_plan,
        }
        if disk_v is not None:
            W_by_role["_v_disk_backed"] = True
        if use_disk_poles:
            W_by_role["_poles_disk_backed"] = True
        if use_disk_chi0:
            W_by_role["_chi0_disk_backed"] = True
        gamma_rows: dict = {}
        folded_head_terms: dict = {}

        _entry_stage_plan_box: list[_stage_plan_mod.StagePlan | None] = [stage_plan]

        def _get_entry_stage_plan() -> _stage_plan_mod.StagePlan:
            if _entry_stage_plan_box[0] is None:
                _entry_stage_plan_box[0] = _stage_plan_mod.plan_stage_memory(
                    "screening.host_staged",
                    mesh_xy=None,
                    entry_room_override=0,
                )
            return _entry_stage_plan_box[0]

        if (
            _entry_stage_plan_box[0] is None
            and (
                _want_direct_w0
                or disk_v is not None
                or disk_v_scr is not None
                or (use_disk_poles and _force_posix_io is not False)
                or str(mesh_platform(mesh_xy)).upper() != "CPU"
            )
        ):
            _get_entry_stage_plan()

        direct_w0_state: dict = {}
        W0_op_host = None
        try:
            if static_req is not None:
                W0_op_host, W0_gamma = _compute_static_w_host_staged(
                    wfns, V_op_host, quad,
                    e_ref=e_ref, sym=sym, centroid_indices=centroid_indices,
                    config=config, meta=meta, mesh_xy=mesh_xy,
                    disk_v=disk_v,
                    V_op_scr_host=(V_op_scr_host if split_v_scr else None),
                    disk_v_scr=(disk_v_scr if split_v_scr else None),
                    direct_w0_path=(tensors_filename if _want_direct_w0 else None),
                    tensors_filename=tensors_filename,
                    host_plan=host_plan,
                    direct_w0_state=direct_w0_state,
                    iteration_head_response=iteration_head_response,
                    static_omega_ry=static_req.omega_ry,
                    folded_head_out=folded_head_terms,
                    fermi_surface_swap=static_fermi_surface_swap(
                        iteration_head_response, wfns, occupation_state,
                        meta=meta, mesh=mesh_xy),
                    occupation_state=occupation_state,
                    chi0_disk_spill=chi0_disk_spill,
                    stage_plan=_entry_stage_plan_box[0],
                    _force_posix_io=_force_posix_io,
                    print_fn=print_fn,
                    wfn=wfn,
                )
                W_by_role["static"] = W0_op_host
                if W0_gamma is not None:
                    gamma_rows["static"] = W0_gamma
        except BaseException:
            if _owns_v_op_host:
                collectives.release_host_spill(V_op_host.values)
            if _owns_v_op_scr_host:
                collectives.release_host_spill(V_op_scr_host.values)
            if W0_op_host is not None:
                collectives.release_host_spill(W0_op_host.values)
            for _g in gamma_rows.values():
                collectives.release_host_spill(_g)
            gamma_rows.clear()
            if chi0_disk_spill is not None:
                chi0_disk_spill.close(suppress_error=True, agree=False)
            raise

        if probe_req is None:
            if _owns_v_op_host:
                collectives.release_host_spill(V_op_host.values)
            if _owns_v_op_scr_host:
                collectives.release_host_spill(V_op_scr_host.values)
            if chi0_disk_spill is not None:
                chi0_disk_spill.close(suppress_error=True, agree=False)
            _direct_spec_static = direct_w0_state.get("spec")
            if _direct_spec_static is not None and static_req is not None:
                W_by_role["_w0_flushed_to_disk"] = True
                W_by_role["_w0_direct_streamed"] = True
                if "elapsed_s" in direct_w0_state:
                    W_by_role["_w0_direct_elapsed_s"] = float(direct_w0_state["elapsed_s"])
            # COHSEX or static_only: keep W0 in QHostSpill (or 0 B direct-streamed); record live host hold.
            if _qm_live > 0.0:
                record_host_hold(
                    "screening.host_staged",
                    _screening_host_bytes(
                        _qm_live,
                        is_ppm=False,
                        trs_allowed=(_trs_verdict(sym) is not False),
                        disk_backed_v=(disk_v is not None),
                        disk_backed_w0=(_direct_spec_static is not None),
                        m_bytes=_m_live,
                        release_v=bool(release_v),
                        release_w0=bool(release_w0),
                        eager_head_fold=bool(folded_head_terms),
                    ),
                )
            if folded_head_terms:
                W_by_role["_folded_head_terms"] = folded_head_terms
            W_by_role["_gamma_rows"] = gamma_rows
            return W_by_role

        # Optional disk-backed W0 flush for ultra-tight host RAM (2*QM > host_budget).
        # Direct streaming inside _compute_static_w_host_staged already wrote W0_qmunu
        # straight from GPU into SlabIO with 0 B W0_host; fall back cleanly to
        # _stream_write_w0_slab only if direct streaming did not apply.
        disk_w0_active = False
        disk_w0_path = None
        disk_w0_basis = None
        disk_w0_n_can = None
        _direct_spec = direct_w0_state.get("spec")
        if _direct_spec is not None and static_req is not None:
            disk_w0_active = True
            disk_w0_path = _direct_spec.path
            disk_w0_basis = _direct_spec.basis
            disk_w0_n_can = _direct_spec.n_can
            W_by_role["_w0_flushed_to_disk"] = True
            W_by_role["_w0_direct_streamed"] = True
            if "elapsed_s" in direct_w0_state:
                W_by_role["_w0_direct_elapsed_s"] = float(direct_w0_state["elapsed_s"])
        elif (host_plan.disk_backed_w0
                and tensors_filename is not None
                and _tensors_exist_live
                and static_req is not None):
            from .gw_output import _stream_write_w0_slab, restart_tensor_writes_enabled
            from .restart_q_storage import resolve_restart_q_storage_for_run
            if restart_tensor_writes_enabled(config, tensors_filename):
                _qirr_res = resolve_restart_q_storage_for_run(
                    config, sym=sym, centroid_indices=centroid_indices,
                    lattice=None if centroid_indices is None else meta.mu_basis.lattice,
                    print_fn=print_fn, context="W0 early disk-backed flush")
                if _qirr_res.store_wedge or W0_op_host.is_whole_zone():
                    disk_w0_basis = getattr(meta, "mu_basis", None)
                    if disk_w0_basis is not None and disk_w0_basis.is_identity:
                        disk_w0_basis = None
                    with timing.section("gw_jax.persist_w0"):
                        _stream_write_w0_slab(
                            tensors_filename, W0_op_host.values,
                            n_rmu_logical=int(meta.n_rmu),
                            mesh=mesh_xy, mu_basis=disk_w0_basis, qirr=None, name="W0_qmunu")
                    collectives.release_host_spill(W0_op_host.values)
                    disk_w0_active = True
                    disk_w0_path = tensors_filename
                    disk_w0_n_can = (int(disk_w0_basis.n_canonical)
                                     if disk_w0_basis is not None else int(W0_op_host.values.shape[1]))
                    W_by_role["_w0_flushed_to_disk"] = True

        # Step 2: Probe role + fused 1-q Dyson + 1-q raw GN/HL-PPM fit
        trs_allowed = _trs_verdict(sym)
        _tr_odd = trs_allowed is False
        on_imag = abs(probe_req.omega_ry.imag) > 0.0
        on_real = abs(probe_req.omega_ry.real) > 0.0
        if on_imag and on_real:
            raise ValueError(
                f"compute_screening_host_staged: complex-axis ω={probe_req.omega_ry!r} not supported")
        ordered = bool(_tr_odd and on_imag)
        is_hl = bool(on_real)
        model_label = "HL-PPM" if is_hl else "GN-PPM"
        eager_fold_probe = bool(can_eagerly_fold_screening_head(iteration_head_response, config))
        if _qm_live > 0.0:
            _qm_hold_probe = (
                max(_qm_live, float(int(meta.nk_tot)) * _m_live) if is_hl else _qm_live
            )
            record_host_hold(
                "screening.host_staged",
                _screening_host_bytes(
                    _qm_hold_probe,
                    is_ppm=True,
                    trs_allowed=(trs_allowed is not False),
                    disk_backed_v=(disk_v is not None),
                    disk_backed_w0=bool(disk_w0_active),
                    m_bytes=_m_live,
                    release_v=bool(release_v),
                    release_w0=bool(release_w0),
                    eager_head_fold=eager_fold_probe,
                    disk_backed_poles=use_disk_poles,
                    disk_backed_chi0=use_disk_chi0,
                ),
            )

        if on_imag:
            quad_used = build_imag_probe_response_rule(
                quad, abs(probe_req.omega_ry.imag),
                config.minimax_config, print_fn=print_fn, with_odd_kernel=_tr_odd)
        else:
            quad_used = build_real_quadrature(
                quad, abs(probe_req.omega_ry.real),
                config.minimax_config, print_fn=print_fn)
        quadrature_log.record_minimax(
            "imag" if on_imag else "real", quad_used,
            omega_ry=abs(probe_req.omega_ry.imag if on_imag else probe_req.omega_ry.real),
            target=config.minimax_config.target_error)

        wedge_probe = (None if is_hl else q_wedge(
            sym=sym, centroid_indices=centroid_indices, meta=meta,
            context="W[probe] Dyson solve q-grid reduction (host-staged)"))
        use_ibz_probe = wedge_probe is not None
        nq_probe = (int(np.asarray(sym.q_irr_full_idx).shape[0]) if use_ibz_probe
                    else int(meta.nk_tot))
        q_sel_probe = sym.q_irr_full_idx if use_ibz_probe else None
        _mu = int(meta.n_rmu)
        _w = "W[probe]"
        nat = NamedSharding(mesh_xy, P(None, "x", "y"))
        rep0 = NamedSharding(mesh_xy, P())

        with timing.section("gw_jax.chi0_W_probe"):
            with jax_profile.trace_section("chi0_W_probe"):
                try:
                    if chi0_disk_spill is not None:
                        # Single-file in-place reuse across chi0_static -> chi0_probe (same path/inode!).
                        _pr_mu = int(V_op_host.values.shape[1])
                        chi0_disk_spill.reset_for_reuse((nq_probe, _pr_mu, _pr_mu), np.complex128, nat)
                    if ordered:
                        _q_neg = q_negation_index(tuple(int(v) for v in meta.kgrid))
                        with timing.section("chi.compile", announce=True,
                                            label=f"{_w} chi0 compile (ordered orientations)"):
                            precompile_chi0_imag_ordered(
                                wfns, quad_used, meta, mesh_xy, q_neg_index=_q_neg,
                                energy_reference=e_ref, selected_q=q_sel_probe,
                                return_host_spill=True)
                        with timing.section(
                                "chi.exec", announce=True,
                                label=f"{_w} chi0 build ORDERED ORIENTATIONS "
                                      f"({nq_probe} q, mu={_mu})"):
                            chi0_probe = compute_chi0_imag_ordered(
                                wfns, quad_used, meta, mesh_xy, q_neg_index=_q_neg,
                                energy_reference=e_ref, selected_q=q_sel_probe,
                                return_host_spill=True,
                                out_spill=chi0_disk_spill)
                            if not collectives.is_host_spill(chi0_probe):
                                timing.stage_wait(chi0_probe)
                    else:
                        with timing.section("chi.compile", announce=True,
                                            label=f"{_w} chi0 compile"):
                            precompile_chi0(wfns, quad_used, meta, mesh_xy,
                                            energy_reference=e_ref, selected_q=q_sel_probe,
                                            return_host_spill=True)
                        with timing.section(
                                "chi.exec", announce=True,
                                label=f"{_w} chi0 build ({len(np.asarray(quad_used.tau))} tau nodes, "
                                      f"{nq_probe} q, mu={_mu})"):
                            chi0_probe = compute_chi0(wfns, quad_used, meta, mesh_xy,
                                                      energy_reference=e_ref, selected_q=q_sel_probe,
                                                      return_host_spill=True,
                                                      out_spill=chi0_disk_spill)
                            if not collectives.is_host_spill(chi0_probe):
                                timing.stage_wait(chi0_probe)
                except BaseException:
                    if chi0_disk_spill is not None:
                        chi0_disk_spill.close(suppress_error=True, agree=False)
                    raise

                # Determine whether the fit runs on W0's wedge (GN-PPM with IBZ) or full zone (HL-PPM / nosym).
                on_wedge_fit = (
                    not is_hl
                    and use_ibz_probe
                    and not W0_op_host.is_whole_zone()
                )
                probe_shape = tuple(int(s) for s in chi0_probe.shape)
                Omega_host = None
                B_host = None
                valid_host = None
                a_odd_host = None
                disk_pole_store = None
                chi_probe_in = None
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
                        _bpe_pole = 8 + 16 * (2 if ordered else 1) + 1
                        _pole_path = make_disk_pole_scratch_path(
                            _pole_dir,
                            tag=("hl_ppm" if is_hl else "gn_ppm"),
                            expected_bytes=_elems_pole * _bpe_pole,
                        )
                        _pole_host_avail = (
                            float(_get_entry_stage_plan().host_budget_bytes)
                            if _force_posix_io is not False else None
                        )
                        disk_pole_store = DiskPoleStore(
                            _pole_path,
                            n_p=1,
                            n_q=int(probe_shape[0]),
                            n_mu_pad=int(probe_shape[1]),
                            mesh_xy=mesh_xy,
                            omega_dtype=np.float64,
                            ordered=bool(ordered),
                            has_valid=True,
                            owned=True,
                            use_posix=(None if _force_posix_io is None else bool(_force_posix_io)),
                            host_avail_bytes=_pole_host_avail,
                        )
                        disk_pole_store.open_write()
                        _pole_io_tag = "async POSIX pwrite" if disk_pole_store.posix_write_active else "SlabIO"
                        log.info(
                            f"  [screening disk_backed_poles] streaming {model_label} poles directly to "
                            f"{os.path.basename(_pole_path)} via {_pole_io_tag} (0 B pole Host RAM; "
                            f"{disk_pole_store.expected_bytes / 1e9:.2f} GB global)"
                        )
                    else:
                        Omega_host = collectives.allocate_q_host_spill(
                            probe_shape, np.float64, nat, preallocate=True)
                        B_host = collectives.allocate_q_host_spill(
                            probe_shape, np.complex128, nat, preallocate=True)
                        valid_host = collectives.allocate_q_host_spill(
                            probe_shape, bool, nat, preallocate=True)
                        a_odd_host = (
                            collectives.allocate_q_host_spill(
                                probe_shape, np.complex128, nat, preallocate=True)
                            if ordered else None
                        )

                    z_probe = complex(probe_req.omega_ry)
                    fallback_omega = float(config.ppm.fallback_omega)
                    z_j = collectives.device_put_process_local(np.complex128(z_probe), rep0)
                    fb_j = collectives.device_put_process_local(np.float64(fallback_omega), rep0)
                    mu_mask_raw = getattr(meta, "mu_active_mask", None)
                    mu_mask_dev = (
                        None if mu_mask_raw is None else
                        collectives.device_put_process_local(np.asarray(mu_mask_raw, dtype=bool), rep0)
                    )
                    stars_np = (
                        np.asarray(W0_op_host.star_sizes(), dtype=np.int64)
                        if on_wedge_fit else np.ones(nq_probe, dtype=np.int64)
                    )
                    stars_dev_list = [
                        collectives.device_put_process_local_cached(
                            np.asarray([stars_np[i]], dtype=np.int64), rep0
                        )
                        for i in range(nq_probe)
                    ]

                    if use_ibz_probe:
                        tables_p, policy_p = wedge_probe
                        q_irr_frac_p = tables_p["q_irr_frac"]
                        sym_perm_p, L_table_p = tables_p["sym_perm"], tables_p["L_table"]
                        q_full_idx_p = np.asarray(jax.device_get(sym.q_irr_full_idx), dtype=np.int64)
                        n_self_neg_p = int(np.count_nonzero(policy_p.self_negative_q[q_full_idx_p]))
                        cov_ops_budget_p = max(1, 64 // max(1, n_self_neg_p))
                    else:
                        tables_p = policy_p = q_full_idx_p = None
                        cov_ops_budget_p = 64

                    # Resolve V_probe_spill BEFORE _on_probe_q so whole-zone V_q restricted to
                    # an IBZ wedge slices full_rows[q] (never raw q) in both Dyson and W - V!
                    from .v_source import VSource as _VSource_pr
                    v_op_probe = V_op_scr_host if split_v_scr else V_op_host
                    disk_v_probe = disk_v_scr if split_v_scr else disk_v
                    _v_lazy_probe = (disk_v_probe is None) and _is_disk_v_src(v_op_probe.values)
                    v_src_probe = None
                    V_probe_spill = None
                    probe_v_disk_rows = None
                    if disk_v_probe is not None:
                        if use_ibz_probe or v_op_probe.is_whole_zone():
                            if use_ibz_probe and not np.array_equal(
                                    np.asarray(v_op_probe.full_rows), np.asarray(wedge_probe[0]["full_rows"])):
                                if not v_op_probe.is_whole_zone():
                                    raise ValueError(
                                        "Host-staged probe Dyson: V_q wedge disagrees with W probe wedge"
                                    )
                                probe_v_disk_rows = disk_v_probe.parent_disk_rows[
                                    np.asarray(wedge_probe[0]["full_rows"], dtype=np.int64)
                                ]
                            else:
                                probe_v_disk_rows = disk_v_probe.parent_disk_rows
                        elif disk_v_probe.full_bz_on_disk:
                            probe_v_disk_rows = np.arange(nq_probe, dtype=np.int64)
                    elif _v_lazy_probe:
                        if use_ibz_probe or v_op_probe.is_whole_zone():
                            if use_ibz_probe and not np.array_equal(
                                    np.asarray(v_op_probe.full_rows), np.asarray(wedge_probe[0]["full_rows"])):
                                if not v_op_probe.is_whole_zone():
                                    raise ValueError(
                                        "Host-staged probe Dyson: V_q wedge disagrees with W probe wedge"
                                    )
                                v_src_probe = _VSource_pr.of(v_op_probe.values).select_rows(
                                    np.asarray(wedge_probe[0]["full_rows"], dtype=np.int64),
                                )
                            else:
                                v_src_probe = _VSource_pr.of(v_op_probe.values)
                    elif use_ibz_probe or v_op_probe.is_whole_zone():
                        if use_ibz_probe and not np.array_equal(
                                np.asarray(v_op_probe.full_rows), np.asarray(wedge_probe[0]["full_rows"])):
                            if not v_op_probe.is_whole_zone():
                                raise ValueError(
                                    "Host-staged probe Dyson: V_q wedge disagrees with W probe wedge"
                                )
                            V_probe_spill = collectives.view_q_spill_rows(v_op_probe.values, wedge_probe[0]["full_rows"])
                        else:
                            V_probe_spill = v_op_probe.values

                    # Can progressively release V_q_scr_host[q] / W0_host[q] when probe accesses rows 1-to-1.
                    can_release_v_per_q = bool(
                        release_v
                        and disk_v_probe is None
                        and not _v_lazy_probe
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
                    n_good_tot = 0.0
                    n_modes_tot = 0.0
                    omega_min_raw = float("inf")
                    omega_max_raw = float("-inf")
                    pair_rel_min = float("inf")
                    anti_num_max = 0.0
                    anti_den_max = 0.0
                    cov_probe_deferred: list = []
                    removed_probe_dev: list = []
                    finite_probe_dev: list = []
                    fit_scalars_dev: list = []
                    anti_stats_dev: list = []
                    herm_probe0_dev: list = [None]
                    want_hist16_gpu = (not is_hl) if _coarsen_extreme_tails is None else bool(_coarsen_extreme_tails)
                    hist16_loc_host: np.ndarray | None = None
                    do_sanity_probe = sanity.sanity_enabled()
                    disk_w0_pf_box: list = [None]
                    disk_v_pf_box: list = [None]
                    bare_probe_reader_box: list = [None]
                    disk_w0_toks: dict[int, object] = {}
                    disk_v_toks: dict[int, object] = {}
                    probe_writer_box: list = [None]
                    _w0_need_unfold = (not on_wedge_fit) and (not W0_op_host.is_whole_zone())

                    def _probe_v_disk_row(q: int) -> int:
                        q_i = int(q)
                        if probe_v_disk_rows is not None:
                            return int(probe_v_disk_rows[q_i])
                        return int(disk_v_probe.parent_disk_rows[int(v_op_probe.irr_idx[q_i])])

                    def _probe_w0_disk_row(q: int) -> int:
                        return int(W0_op_host.irr_idx[int(q)]) if _w0_need_unfold else int(q)

                    def _read_probe_v_q(q: int):
                        q_i = int(q)
                        v_pf = disk_v_pf_box[0]
                        row_idx = _probe_v_disk_row(q_i)
                        tok = disk_v_toks.pop(q_i, None)
                        if tok is None:
                            tok = v_pf.submit(
                                (row_idx, 0, 0),
                                (1, disk_v_probe.n_can, disk_v_probe.n_can),
                                valid_shape=(1, disk_v_probe.mu_logical, disk_v_probe.mu_logical),
                            )
                        v_sl = v_pf.get(tok)
                        if q_i + 1 < nq_probe:
                            disk_v_toks[q_i + 1] = v_pf.submit(
                                (_probe_v_disk_row(q_i + 1), 0, 0),
                                (1, disk_v_probe.n_can, disk_v_probe.n_can),
                                valid_shape=(1, disk_v_probe.mu_logical, disk_v_probe.mu_logical),
                            )
                        if disk_v_probe.basis is not None:
                            v_pk = disk_v_probe.basis.pack_operator(
                                v_sl, spec=P(None, "x", "y"), consume=True)
                            if v_pk is not v_sl and isinstance(v_sl, jax.Array) and not v_sl.is_deleted():
                                v_sl.delete()
                            v_sl = v_pk
                        if probe_v_disk_rows is None:
                            parent_idx = int(v_op_probe.irr_idx[q_i])
                            v_sl = _unfold_1q_packed_row(
                                v_op_probe, v_sl, q_i, parent_idx, mesh_xy=mesh_xy)
                        return v_sl

                    def _read_w0_q(q: int):
                        if disk_w0_active:
                            q_i = int(q)
                            row_idx = _probe_w0_disk_row(q_i)
                            w0_pf = disk_w0_pf_box[0]
                            tok = disk_w0_toks.pop(q_i, None)
                            if tok is None:
                                tok = w0_pf.submit(
                                    (row_idx, 0, 0),
                                    (1, disk_w0_n_can, disk_w0_n_can),
                                    valid_shape=(1, int(meta.n_rmu), int(meta.n_rmu)),
                                )
                            w0_sl = w0_pf.get(tok)
                            if q_i + 1 < nq_probe:
                                disk_w0_toks[q_i + 1] = w0_pf.submit(
                                    (_probe_w0_disk_row(q_i + 1), 0, 0),
                                    (1, disk_w0_n_can, disk_w0_n_can),
                                    valid_shape=(1, int(meta.n_rmu), int(meta.n_rmu)),
                                )
                            if disk_w0_basis is not None:
                                w0_pk = disk_w0_basis.pack_operator(
                                    w0_sl, spec=P(None, "x", "y"), consume=True)
                                if w0_pk is not w0_sl and isinstance(w0_sl, jax.Array) and not w0_sl.is_deleted():
                                    w0_sl.delete()
                                w0_sl = w0_pk
                            if _w0_need_unfold:
                                w0_sl = _unfold_1q_packed_row(
                                    W0_op_host, w0_sl, q_i, row_idx, mesh_xy=mesh_xy)
                            return w0_sl
                        return _slice_or_unfold_q_host(W0_op_host, q, on_wedge=on_wedge_fit, mesh_xy=mesh_xy)

                    def _on_probe_q(q: int, W_probe_q: jax.Array, V_passed: jax.Array | None = None):
                        W0_q = None
                        V_c = V_passed
                        try:
                            if use_ibz_probe and not ordered:
                                cov_dev_q, cov_fin_q = policy_p.measure_covariance(
                                    W_probe_q, q_irr_frac=q_irr_frac_p[q:q + 1],
                                    q_irr_full_idx=q_full_idx_p[q:q + 1],
                                    sym_mats_k=sym.sym_mats_k, sym_perm=sym_perm_p,
                                    L_table=L_table_p,
                                    ops_budget=cov_ops_budget_p,
                                    defer_host_sync=True)
                                cov_probe_deferred.append((cov_dev_q, cov_fin_q))
                                W_probe_q, rem_dev_q = policy_p.project_fixed_q(
                                    W_probe_q, q_full_idx_p[q:q + 1], donate=True,
                                    defer_host_sync=True)
                                if rem_dev_q is not None:
                                    removed_probe_dev.append(rem_dev_q)

                            if q == 0:
                                w0_2d = W_probe_q[0] if ((on_imag and do_sanity_probe) or eager_fold_probe) else None
                                if on_imag and do_sanity_probe and w0_2d is not None:
                                    herm_probe0_dev[0] = sanity._herm_stats(w0_2d)
                                _folded_p = (
                                    fold_screening_head_role(
                                        iteration_head_response, z_probe, w0_2d,
                                        meta=meta, config=config, mesh=mesh_xy,
                                    )
                                    if eager_fold_probe else None
                                )
                                if isinstance(w0_2d, jax.Array) and not w0_2d.is_deleted():
                                    w0_2d.delete()
                                if _folded_p is not None:
                                    folded_head_terms["probe"] = _folded_p
                                else:
                                    W_probe_gamma_box[0] = collectives.spill_to_q_host(
                                        W_probe_q, delete=False)

                            # Start async H2D for W0_q (1M) and V_c (1M, unless reused from
                            # Dyson via pass_v_to_callback) AFTER covariance, fixed-q projection,
                            # and q==0 spill so peak stays <= 3M everywhere, while still hiding
                            # H2D behind finite and anti-Hermitian checks.
                            if prefetch_w0:
                                W0_q = collectives.slice_host_spill(W0_op_host.values, q, q + 1)
                            if V_c is None and V_probe_spill is not None:
                                V_c = collectives.slice_host_spill(V_probe_spill, q, q + 1)

                            if do_sanity_probe:
                                finite_probe_dev.append((
                                    q, int(W_probe_q.size),
                                    sanity.finite_stats_program(
                                        W_probe_q.shape, W_probe_q.dtype,
                                        getattr(W_probe_q, "sharding", None),
                                    )(W_probe_q),
                                ))

                            with timing.section("gn_ppm.fit"):
                                if ordered:
                                    anti_stats_dev.append(_probe_antihermitian_1q_stats(W_probe_q))

                                if W0_q is None:
                                    W0_q = _read_w0_q(q)
                                if V_c is None:
                                    V_c = (
                                        _read_probe_v_q(q) if disk_v_probe is not None else
                                        _slice_or_unfold_q_host(
                                            v_op_probe, q, on_wedge=False, mesh_xy=mesh_xy)
                                    )
                                if split_v_scr:
                                    # W0_q holds W0_full = V_bare + Wc_scr(0); strip Delta V_high so
                                    # W0_scr - V_scr = Wc_scr(0) with zero Delta V_high contamination!
                                    V_bare_p = bare_probe_reader_box[0](q)
                                    try:
                                        W0_q = _sub_delta_v_high_program(mesh_xy)(W0_q, V_bare_p, V_c)
                                    finally:
                                        if isinstance(V_bare_p, jax.Array) and not V_bare_p.is_deleted():
                                            V_bare_p.delete()
                                        del V_bare_p
                                o_q = b_q = g_q = anti_q = None
                                with timing.section("gn_ppm.fit.1q_kernel"):
                                    if want_hist16_gpu:
                                        (o_q, b_q, g_q, anti_q, ng_q, nm_q,
                                         omin_q, omax_q, rmin_q, hist16_q) = _gn_ppm_fit_1q_from_w(
                                            W0_q, W_probe_q, V_c, z_j, fb_j, mu_mask_dev, stars_dev_list[q],
                                            n_log=int(meta.n_rmu), ordered=ordered, xy_mesh=mesh_xy,
                                            return_hist16=True,
                                        )
                                        try:
                                            if hist16_acc_box[0] is None:
                                                hist16_acc_box[0] = _scale_hist16_int64(hist16_q, stars_dev_list[q])
                                            else:
                                                hist16_acc_box[0] = _accumulate_hist16_int64(
                                                    hist16_acc_box[0], hist16_q, stars_dev_list[q],
                                                )
                                        finally:
                                            if isinstance(hist16_q, jax.Array) and not hist16_q.is_deleted():
                                                hist16_q.delete()
                                    else:
                                        (o_q, b_q, g_q, anti_q, ng_q, nm_q,
                                         omin_q, omax_q, rmin_q) = _gn_ppm_fit_1q_from_w(
                                            W0_q, W_probe_q, V_c, z_j, fb_j, mu_mask_dev, stars_dev_list[q],
                                            n_log=int(meta.n_rmu), ordered=ordered, xy_mesh=mesh_xy,
                                        )
                                if isinstance(W0_q, jax.Array) and not W0_q.is_deleted():
                                    W0_q.delete()
                                W0_q = None
                                if isinstance(V_c, jax.Array) and not V_c.is_deleted():
                                    V_c.delete()
                                V_c = None

                                if can_release_v_per_q:
                                    collectives.release_q_slice(v_op_probe.values, q, q + 1)
                                if can_release_w0_per_q:
                                    collectives.release_q_slice(W0_op_host.values, q, q + 1)

                                fit_scalars_dev.append((ng_q, nm_q, omin_q, omax_q, rmin_q))

                                with timing.section("gn_ppm.fit.1q_d2h"):
                                    if disk_pole_store is not None:
                                        disk_pole_store.write_1q(
                                            q,
                                            o_q,
                                            b_q,
                                            g_q,
                                            (anti_q if ordered else None),
                                            delete=True,
                                        )
                                    else:
                                        _submit_probe_1q_pole_writes(
                                            probe_writer_box[0],
                                            q,
                                            Omega_host=Omega_host,
                                            B_host=B_host,
                                            valid_host=valid_host,
                                            a_odd_host=a_odd_host,
                                            o_q=o_q,
                                            b_q=b_q,
                                            g_q=g_q,
                                            anti_q=anti_q,
                                            ordered=ordered,
                                        )
                                    o_q = b_q = g_q = anti_q = None
                        except BaseException:
                            for _arr in (W0_q, V_c, o_q, b_q, g_q, anti_q):
                                if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                    _arr.delete()
                            raise
                        return None

                    if collectives.is_host_spill(chi0_probe):
                        chi_probe_in = chi0_probe
                    elif chi0_disk_spill is not None:
                        with timing.section("chi.spill_to_host"):
                            chi0_disk_spill.reset_for_reuse(
                                tuple(int(s) for s in chi0_probe.shape),
                                np.dtype(chi0_probe.dtype),
                                nat,
                            )
                            collectives.write_q_host_slice(chi0_disk_spill, 0, chi0_probe, delete=True)
                            chi0_disk_spill.flush(agree=True)
                            chi_probe_in = chi0_disk_spill
                    else:
                        with timing.section("chi.spill_to_host"):
                            chi_probe_in = collectives.spill_to_q_host(chi0_probe, delete=True)
                    chi0_probe = None

                    probe_progress_title = (
                        f"probe Dyson + {model_label} fit (1-q disk-poles)"
                        if use_disk_poles else
                        f"probe Dyson + {model_label} fit (1-q host-staged)"
                    )
                    import contextlib as _cl
                    with _cl.ExitStack() as _w0_stack:
                        _probe_pf_min = (
                            0 if _force_posix_io is True
                            else (1 << 62) if _force_posix_io is False
                            else _POSIX_PREFETCH_MIN_FACE_BYTES
                        )
                        _probe_host_avail = None
                        if (disk_w0_active or disk_v_probe is not None or (split_v_scr and disk_v is not None)) and _force_posix_io is not False:
                            _probe_host_avail = float(_get_entry_stage_plan().host_budget_bytes)
                        from file_io.slab_io import SlabIO

                        _probe_w0_sio = None
                        if disk_w0_active:
                            _probe_w0_sio = _w0_stack.enter_context(
                                SlabIO(disk_w0_path, mode="r", mesh=mesh_xy)
                            )
                            _w0_pf = _w0_stack.enter_context(
                                _probe_w0_sio.open_prefetch(
                                    "W0_qmunu",
                                    partition_spec=P(None, "x", "y"),
                                    shard_shape=(1, disk_w0_n_can, disk_w0_n_can),
                                    dtype=np.complex128,
                                    host_avail_bytes=_probe_host_avail,
                                    min_face_bytes=_probe_pf_min,
                                    allow_contig=(_force_posix_io is not False),
                                )
                            )
                            disk_w0_pf_box[0] = _w0_pf
                            if nq_probe > 0:
                                disk_w0_toks[0] = _w0_pf.submit(
                                    (_probe_w0_disk_row(0), 0, 0),
                                    (1, disk_w0_n_can, disk_w0_n_can),
                                    valid_shape=(1, int(meta.n_rmu), int(meta.n_rmu)),
                                )
                            if _w0_pf.is_contig:
                                log.info(
                                    "  [screening disk_backed_w0] async 1-q SlabIO contig prefetch "
                                    f"active for W0_qmunu during {model_label} probe Dyson"
                                )
                        _probe_v_sio = None
                        if disk_v_probe is not None:
                            _v_pf_avail_p = _probe_host_avail
                            if (_v_pf_avail_p is not None
                                    and disk_w0_pf_box[0] is not None
                                    and disk_w0_pf_box[0].is_contig):
                                _v_pf_avail_p = max(0.0, _v_pf_avail_p - _m_live)
                            if (_probe_w0_sio is not None
                                    and disk_w0_path is not None
                                    and os.path.abspath(disk_v_probe.path) == os.path.abspath(disk_w0_path)):
                                _probe_v_sio = _probe_w0_sio
                            else:
                                _probe_v_sio = _w0_stack.enter_context(
                                    SlabIO(disk_v_probe.path, mode="r", mesh=mesh_xy)
                                )
                            _v_pf_p = _w0_stack.enter_context(
                                _probe_v_sio.open_prefetch(
                                    disk_v_probe.dataset_name,
                                    partition_spec=P(None, "x", "y"),
                                    shard_shape=(1, disk_v_probe.n_can, disk_v_probe.n_can),
                                    dtype=disk_v_probe.dtype,
                                    host_avail_bytes=_v_pf_avail_p,
                                    min_face_bytes=_probe_pf_min,
                                    allow_contig=(_force_posix_io is not False),
                                )
                            )
                            disk_v_pf_box[0] = _v_pf_p
                            if nq_probe > 0:
                                disk_v_toks[0] = _v_pf_p.submit(
                                    (_probe_v_disk_row(0), 0, 0),
                                    (1, disk_v_probe.n_can, disk_v_probe.n_can),
                                    valid_shape=(1, disk_v_probe.mu_logical, disk_v_probe.mu_logical),
                                )
                        if split_v_scr:
                            _bare_lazy_p = (disk_v is None) and _is_disk_v_src(V_op_host.values)
                            if disk_v is not None:
                                if (_probe_v_sio is not None and disk_v_probe is not None
                                        and os.path.abspath(disk_v.path) == os.path.abspath(disk_v_probe.path)):
                                    _vb_p_sio = _probe_v_sio
                                elif (_probe_w0_sio is not None and disk_w0_path is not None
                                        and os.path.abspath(disk_v.path) == os.path.abspath(disk_w0_path)):
                                    _vb_p_sio = _probe_w0_sio
                                else:
                                    _vb_p_sio = _w0_stack.enter_context(
                                        SlabIO(disk_v.path, mode="r", mesh=mesh_xy)
                                    )
                                _vb_pf_p = _w0_stack.enter_context(
                                    _vb_p_sio.open_prefetch(
                                        disk_v.dataset_name,
                                        partition_spec=P(None, "x", "y"),
                                        shard_shape=(1, disk_v.n_can, disk_v.n_can),
                                        dtype=disk_v.dtype,
                                        host_avail_bytes=_probe_host_avail,
                                        min_face_bytes=_probe_pf_min,
                                        allow_contig=(_force_posix_io is not False),
                                    )
                                )
                                _bare_p_rows = None
                                if use_ibz_probe or V_op_host.is_whole_zone():
                                    if use_ibz_probe and not np.array_equal(
                                            np.asarray(V_op_host.full_rows), np.asarray(wedge_probe[0]["full_rows"])):
                                        _bare_p_rows = disk_v.parent_disk_rows[
                                            np.asarray(wedge_probe[0]["full_rows"], dtype=np.int64)
                                        ]
                                    else:
                                        _bare_p_rows = disk_v.parent_disk_rows
                                elif disk_v.full_bz_on_disk:
                                    _bare_p_rows = np.arange(nq_probe, dtype=np.int64)

                                def _read_bare_probe_disk(q: int, _pf=_vb_pf_p, _dv=disk_v, _rows=_bare_p_rows):
                                    q_i = int(q)
                                    row_i = (
                                        int(_rows[q_i]) if _rows is not None
                                        else int(_dv.parent_disk_rows[int(V_op_host.irr_idx[q_i])])
                                    )
                                    tok = _pf.submit(
                                        (row_i, 0, 0),
                                        (1, _dv.n_can, _dv.n_can),
                                        valid_shape=(1, _dv.mu_logical, _dv.mu_logical),
                                    )
                                    v_sl = _pf.get(tok)
                                    if _dv.basis is not None:
                                        v_pk = _dv.basis.pack_operator(
                                            v_sl, spec=P(None, "x", "y"), consume=True)
                                        if v_pk is not v_sl and isinstance(v_sl, jax.Array) and not v_sl.is_deleted():
                                            v_sl.delete()
                                        v_sl = v_pk
                                    if _rows is None:
                                        v_sl = _unfold_1q_packed_row(
                                            V_op_host, v_sl, q_i, int(V_op_host.irr_idx[q_i]), mesh_xy=mesh_xy)
                                    return v_sl

                                bare_probe_reader_box[0] = _read_bare_probe_disk
                            elif _bare_lazy_p:
                                _vs_bare_p = _VSource_pr.of(V_op_host.values)
                                if use_ibz_probe and V_op_host.is_whole_zone() and not np.array_equal(
                                        np.asarray(V_op_host.full_rows), np.asarray(wedge_probe[0]["full_rows"])):
                                    _vs_bare_p = _vs_bare_p.select_rows(
                                        np.asarray(wedge_probe[0]["full_rows"], dtype=np.int64)
                                    )
                                _w0_stack.enter_context(_vs_bare_p.open_session())
                                if on_wedge_fit or V_op_host.is_whole_zone():
                                    bare_probe_reader_box[0] = lambda q_i, _vs=_vs_bare_p: _vs.read_1q(int(q_i), mesh_xy)
                                else:
                                    def _read_bare_lazy_unfold(q_i, _vs=_vs_bare_p):
                                        p_i = int(V_op_host.irr_idx[int(q_i)])
                                        v_sl = _vs.read_1q(p_i, mesh_xy)
                                        return _unfold_1q_packed_row(V_op_host, v_sl, int(q_i), p_i, mesh_xy=mesh_xy)
                                    bare_probe_reader_box[0] = _read_bare_lazy_unfold
                            else:
                                if use_ibz_probe and V_op_host.is_whole_zone() and not np.array_equal(
                                        np.asarray(V_op_host.full_rows), np.asarray(wedge_probe[0]["full_rows"])):
                                    _vb_sp = collectives.view_q_spill_rows(
                                        V_op_host.values, wedge_probe[0]["full_rows"]
                                    )
                                    bare_probe_reader_box[0] = lambda q_i, _sp=_vb_sp: collectives.slice_host_spill(_sp, int(q_i), int(q_i) + 1)
                                else:
                                    bare_probe_reader_box[0] = lambda q_i: _slice_or_unfold_q_host(
                                        V_op_host, int(q_i), on_wedge=on_wedge_fit, mesh_xy=mesh_xy
                                    )
                        _probe_writer = (
                            None if use_disk_poles else
                            _w0_stack.enter_context(q_store.AsyncQStoreWriter([
                                q_store.wrap_q_store(s, mesh_xy=mesh_xy)
                                for s in (Omega_host, B_host, valid_host, a_odd_host)
                                if s is not None
                            ]))
                        )
                        probe_writer_box[0] = _probe_writer
                        if _v_lazy_probe:
                            if v_src_probe is not None:
                                _w0_stack.enter_context(
                                    v_src_probe.open_session(q_order=range(nq_probe))
                                )
                            else:
                                _w0_stack.enter_context(
                                    _VSource_pr.of(v_op_probe.values).open_session()
                                )
                        _hl_v_slice_fn = (
                            _read_probe_v_q if disk_v_probe is not None else (
                                (lambda q_i, _vs=v_src_probe: _vs.read_1q(q_i, mesh_xy))
                                if v_src_probe is not None else (
                                    None if V_probe_spill is not None else
                                    (lambda q: _slice_or_unfold_q_host(
                                        v_op_probe, q, on_wedge=False, mesh_xy=mesh_xy))
                                )
                            )
                        )
                        _probe_route_bits = []
                        if disk_v_probe is not None:
                            _probe_route_bits.append("disk_v")
                        if use_disk_poles:
                            _probe_route_bits.append("disk_poles")
                        _probe_suffix = (
                            f", {'+'.join(_probe_route_bits)}" if _probe_route_bits else ""
                        )
                        _probe_label = (
                            f"{_w} fused 1-q Dyson + {model_label} fit (T2, {nq_probe} q, mu={_mu}"
                            f"{_probe_suffix})"
                            if (V_probe_spill is not None or disk_v_probe is not None) else
                            f"{_w} fused 1-q full-BZ Dyson + {model_label} fit ({nq_probe} q, mu={_mu}"
                            f"{_probe_suffix})"
                        )
                        _qm_probe_live = float(nq_probe) * _m_live
                        _probe_host_growth = (
                            0.0 if use_disk_poles else
                            max(
                                0.0,
                                (1.5625 if ordered else 0.5625) * _qm_probe_live
                                - (_qm_live if can_release_v_per_q else 0.0)
                                - (_qm_live if can_release_w0_per_q else 0.0),
                            )
                        )
                        with timing.section("W.exec", announce=True, label=_probe_label):
                            with vacate_psi_faces_for_class2(
                                wfns,
                                mesh_xy,
                                estimated_peak_with_f=(
                                    float(host_plan.dyson_t2_bytes)
                                    if float(host_plan.dyson_t2_bytes) > 0.0
                                    else (5.0 * _m_live + _wfns_face_bytes_per_rank(wfns, meta, mesh_xy, sym=sym))
                                ),
                                budget_bytes=(
                                    float(host_plan.budget_bytes)
                                    if float(host_plan.budget_bytes) > 0.0
                                    else None
                                ),
                                pending_host_growth_bytes=_probe_host_growth,
                                stage_label=f"probe 1-q Dyson {model_label}",
                                stage_plan=_entry_stage_plan_box[0],
                            ):
                                solve_w(
                                    V_probe_spill, chi_probe_in, meta, mesh_xy,
                                    v_slice_fn=_hl_v_slice_fn,
                                    on_q_solved=_on_probe_q,
                                    pass_v_to_callback=bool(_hl_v_slice_fn is not None or split_v_scr),
                                    release_chi=True,
                                    write_output=False,
                                    host_staged_tier=2,
                                    async_writer=_probe_writer,
                                    progress_title=probe_progress_title)
                        probe_writer_box[0] = None
                        disk_v_pf_box[0] = None
                        disk_w0_pf_box[0] = None
                    if disk_pole_store is not None:
                        disk_pole_store.finish_writes()
                    if hist16_acc_box[0] is not None:
                        try:
                            hist16_loc_host = _extract_local_hist16_host(hist16_acc_box[0])
                        finally:
                            if isinstance(hist16_acc_box[0], jax.Array) and not hist16_acc_box[0].is_deleted():
                                hist16_acc_box[0].delete()
                            hist16_acc_box[0] = None

                    # ONE batched host sync for ALL deferred probe-loop scalars.
                    _cov_p_idxs = [i for i, (d, _) in enumerate(cov_probe_deferred) if d is not None]
                    _cov_p_devs = [cov_probe_deferred[i][0] for i in _cov_p_idxs]
                    _fin_p_devs = [st for _, _, st in finite_probe_dev]
                    (_fit_host, _anti_host, _cov_p_host, _rem_p_host,
                     _fin_p_host, _herm_p0_host) = jax.device_get((
                        fit_scalars_dev, anti_stats_dev, _cov_p_devs, removed_probe_dev,
                        _fin_p_devs, herm_probe0_dev[0],
                    ))
                    for ng_v, nm_v, omin_v, omax_v, rmin_v in _fit_host:
                        n_good_tot += float(ng_v)
                        n_modes_tot += float(nm_v)
                        omega_min_raw = min(omega_min_raw, float(omin_v))
                        omega_max_raw = max(omega_max_raw, float(omax_v))
                        pair_rel_min = min(pair_rel_min, float(rmin_v))
                    for num_v, den_v in _anti_host:
                        anti_num_max = max(anti_num_max, float(num_v))
                        anti_den_max = max(anti_den_max, float(den_v))
                    if do_sanity_probe:
                        for (q_i, size_q, _), st_host in zip(finite_probe_dev, _fin_p_host):
                            n_bad, n_nan, max_abs = (float(v) for v in np.asarray(st_host))
                            sanity.report_finite_stats(
                                f"{_w}[q={q_i}]",
                                (int(n_bad), int(n_nan), max_abs, int(size_q)),
                                print_fn=print_fn)
                        if _herm_p0_host is not None:
                            h_dev, h_scale = (float(v) for v in np.asarray(_herm_p0_host))
                            if trs_allowed:
                                sanity.report_hermitian_residual(
                                    f"{_w}[q=0]", h_dev, h_scale, rtol=1e-6, print_fn=print_fn)
                            else:
                                sanity.report_hermitian_residual(
                                    f"{_w}[q=0]", h_dev, h_scale, rtol=1e-6, print_fn=print_fn,
                                    measurement=True, cause=_TR_ODD_W_HERMITICITY_CAUSE)

                    if use_ibz_probe and not ordered and jax.process_index() == 0:
                        _cov_p_by_i = dict(zip(_cov_p_idxs, _cov_p_host))
                        cov_probe_reports = [
                            fin(_cov_p_by_i.get(i))
                            for i, (_, fin) in enumerate(cov_probe_deferred)
                        ]
                        removed_probe_vals = [float(np.asarray(v)) for v in _rem_p_host]
                        cov_p = _merge_covariance_reports(cov_probe_reports)
                        rem_p = max(removed_probe_vals) if removed_probe_vals else None
                        if cov_p is not None:
                            sanity.report_parent_covariance(
                                f"W[{_w}] IBZ parents", cov_p, removed=rem_p)
                except BaseException:
                    if hist16_acc_box[0] is not None:
                        if isinstance(hist16_acc_box[0], jax.Array) and not hist16_acc_box[0].is_deleted():
                            hist16_acc_box[0].delete()
                        hist16_acc_box[0] = None
                    if chi_probe_in is not None:
                        collectives.release_host_spill(chi_probe_in)
                    if chi0_probe is not None and chi0_probe is not chi_probe_in:
                        collectives.release_host_spill(chi0_probe)
                    for _sp in (Omega_host, B_host, valid_host, a_odd_host):
                        if _sp is not None:
                            collectives.release_host_spill(_sp)
                    if W_probe_gamma_box[0] is not None:
                        collectives.release_host_spill(W_probe_gamma_box[0])
                    if disk_pole_store is not None:
                        disk_pole_store.release(unlink=True)
                    if chi0_disk_spill is not None:
                        chi0_disk_spill.close(suppress_error=True, agree=False)
                    if W0_op_host is not None:
                        collectives.release_host_spill(W0_op_host.values)
                    if _owns_v_op_host:
                        collectives.release_host_spill(V_op_host.values)
                    if _owns_v_op_scr_host:
                        collectives.release_host_spill(V_op_scr_host.values)
                    for _g in gamma_rows.values():
                        collectives.release_host_spill(_g)
                    gamma_rows.clear()
                    raise

                if chi0_disk_spill is not None:
                    chi0_disk_spill.close(suppress_error=True, agree=False)
                if split_v_scr:
                    if (release_v or _owns_v_op_scr_host) and not can_release_v_per_q and not _v_lazy_probe:
                        collectives.release_host_spill(V_op_scr_host.values)
                    if (release_v or _owns_v_op_host) and not _is_disk_v_src(V_op_host.values):
                        collectives.release_host_spill(V_op_host.values)
                elif (release_v or _owns_v_op_host) and not can_release_v_per_q and not _v_lazy_probe:
                    collectives.release_host_spill(V_op_host.values)
                if release_w0 and not can_release_w0_per_q and not disk_w0_active:
                    collectives.release_host_spill(W0_op_host.values)

    finally:
        if chi0_disk_spill is not None:
            chi0_disk_spill.close(suppress_error=True, agree=False)

    release_cusolvermp_workspace(mesh_xy)
    if W_probe_gamma_box[0] is not None:
        gamma_rows["probe"] = W_probe_gamma_box[0]

    # Step 3: Global tail coarsening + 1-q odd residue (0.75 * QM GPU peak)
    n_valid = int(n_good_tot)
    unfulfilled = 1.0 - (n_good_tot / max(n_modes_tot, 1.0))
    if not n_valid:
        omega_min_raw = omega_max_raw = pair_rel_min = float("nan")

    probe_hermiticity_residual = (
        (anti_num_max / anti_den_max if anti_den_max > 0.0 else 0.0)
        if ordered else None
    )

    q_wedge_template = (
        dataclasses.replace(W0_op_host, values=None, load=None)
        if on_wedge_fit else None
    )
    q_partner = (
        W0_op_host.minus_q_partner(meta.kgrid, mesh_xy)
        if on_wedge_fit else None
    )
    q_partner_table = None
    if on_wedge_fit:
        _qn_full = np.asarray(
            q_negation_index(tuple(int(v) for v in meta.kgrid)), dtype=np.int64,
        )
        _qn_w = _qn_full[np.asarray(W0_op_host.full_rows, dtype=np.int64)]
        _p_rows = np.asarray(W0_op_host.irr_idx)[_qn_w].astype(np.int32)
        _p_syms = np.asarray(W0_op_host.sym_idx)[_qn_w].astype(np.int32)
        _sym_perm = np.asarray(W0_op_host.sym_perm, dtype=np.int32)
        _used_perm = np.ascontiguousarray(_sym_perm[_p_syms], dtype=np.int32)
        if W0_op_host.is_whole_zone() or np.all(
            _used_perm == np.arange(int(_sym_perm.shape[1]), dtype=np.int32)[None, :]
        ):
            _used_perm = None
        q_partner_table = (_p_rows, _used_perm)
    q_neg = None if is_hl else q_negation_index(tuple(int(v) for v in meta.kgrid))
    coarsen_tails = (not is_hl) if _coarsen_extreme_tails is None else bool(_coarsen_extreme_tails)

    with timing.section("gn_ppm.fit"):
        if disk_pole_store is not None:
            try:
                disk_pole_store, tail_stats = finalize_disk_gn_ppm_fit(
                    disk_pole_store,
                    z_probe=z_probe,
                    fallback_omega=fallback_omega,
                    n_valid=n_valid,
                    omega_min_raw=omega_min_raw,
                    omega_max_raw=omega_max_raw,
                    coarsen_extreme_tails=coarsen_tails,
                    ordered=ordered,
                    q_neg_index=q_neg,
                    q_star=(stars_np if on_wedge_fit else None),
                    q_partner=q_partner,
                    q_partner_table=q_partner_table,
                    xy_mesh=mesh_xy,
                    hist16_loc=hist16_loc_host,
                )
            except BaseException:
                disk_pole_store.release(unlink=True)
                if W0_op_host is not None:
                    collectives.release_host_spill(W0_op_host.values)
                if _owns_v_op_host:
                    collectives.release_host_spill(V_op_host.values)
                for _g in gamma_rows.values():
                    collectives.release_host_spill(_g)
                gamma_rows.clear()
                raise
            B_odd_host = None
        else:
            try:
                Omega_host, B_host, B_odd_host, tail_stats = finalize_host_staged_gn_ppm_fit(
                    Omega_host, B_host, valid_host,
                    a_odd_host=a_odd_host,
                    z_probe=z_probe,
                    fallback_omega=fallback_omega,
                    n_valid=n_valid,
                    omega_min_raw=omega_min_raw,
                    omega_max_raw=omega_max_raw,
                    coarsen_extreme_tails=coarsen_tails,
                    ordered=ordered,
                    q_neg_index=q_neg,
                    q_star=(stars_np if on_wedge_fit else None),
                    q_partner=q_partner,
                    q_partner_table=q_partner_table,
                    xy_mesh=mesh_xy,
                    hist16_loc=hist16_loc_host,
                )
            except BaseException:
                for _sp in (Omega_host, B_host, valid_host, a_odd_host):
                    if _sp is not None:
                        collectives.release_host_spill(_sp)
                if W0_op_host is not None:
                    collectives.release_host_spill(W0_op_host.values)
                if _owns_v_op_host:
                    collectives.release_host_spill(V_op_host.values)
                for _g in gamma_rows.values():
                    collectives.release_host_spill(_g)
                gamma_rows.clear()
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
                f"max|D|/max|B| = {odd_even_residue_ratio:.2e}, "
                f"probe Herm = {probe_hermiticity_residual:.2e}",
            ))
        emit_milestone(
            f"Fitted {model_label} plasmon-pole model",
            elapsed_s=t_fit_end - t_fit_start,
            details=_ppm_details,
        )
        if coarsen_tails:
            budget_t = n_valid // GN_PPM_EXTREME_TAIL_DIVISOR
            log.debug(
                "  GN user-ruled fitted-pole tail policy: "
                f"low={tail_stats['n_tail_low']}/{budget_t}, "
                f"high={tail_stats['n_tail_high']}/{budget_t}; "
                f"[{omega_min_raw:.8e}, {omega_max_raw:.8e}] -> "
                f"[{tail_stats['omega_min_after']:.8e}, {tail_stats['omega_max_after']:.8e}] Ry; "
                f"anchor={tail_stats['tail_anchor_omega']:.8e} Ry"
            )

    ppm_prefitted = PPMBuildResult(
        omega_p=probe_mag,
        Wc0_q=None,
        B_q=B_host,
        Omega_q=Omega_host,
        valid_mask_q=valid_host,
        unfulfilled_fraction=unfulfilled,
        n_nodes_static=int(getattr(quad, "node_count", 0)),
        B_odd_q=B_odd_host,
        probe_hermiticity_residual=probe_hermiticity_residual,
        odd_even_residue_ratio=odd_even_residue_ratio,
        q_wedge=q_wedge_template,
        fallback_omega=fallback_omega,
        host_staged=True,
        disk_pole_store=disk_pole_store,
    )
    W_by_role["ppm_prefitted"] = ppm_prefitted
    if folded_head_terms:
        W_by_role["_folded_head_terms"] = folded_head_terms
    W_by_role["_gamma_rows"] = gamma_rows
    return W_by_role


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
    """Build the screening representation consumed by one Sigma ansatz.

    Ordinary modes return their in-memory ``{role: W_q}`` mapping.  MPA
    returns one disk-backed fit path under ``"mpa_fit"``; its shared
    frequency walk cannot be represented as independent screening requests.
    ``static_only`` is an explicit request for just the ordinary static role;
    MPA has no independent static-role representation and returns nothing.

    THE ``screening_diagrams`` FORK LIVES HERE AND NOWHERE ELSE.  The role
    plan (:func:`screening_requests_for`) and the Σ dispatch are identical
    for every value — the same Σ ansatz wants W at the same frequencies
    either way; only WHICH W satisfies the request changes.  ``w_rpa``
    therefore reaches exactly the statements it reached before the fork
    existed, which is what keeps the frozen Si pins and the 0.644 meV BGW
    cell bit-identical.

    ``w_bse`` and ``w_rpa_resolvent`` reach the SAME stage helper
    (:func:`gw.screening_bse.compute_screening_ladder`) with ``include_w``
    set to whether the ladder's direct rung is in the operator — one
    matvec builder with a kernel switch (``bse.bse_ring_comm.
    build_bse_ring_matvec_full``'s own ``include_W``), not a second
    facade.

    ``tensors_filename`` is the ISDF restart file.  It is unused by the
    ``w_rpa`` path and REQUIRED by ``w_bse``, which persists the RPA W(0)
    into it and then hands the path to the BSE ladder facade; a caller
    that cannot supply it gets a named refusal rather than a fallback.
    """
    diagrams = coerce_screening_diagrams(
        getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    if getattr(config.screening, "source", "compute") == "bgw_epsmat":
        # THE OTHER FORK OF THIS SEAM: which W satisfies the request is
        # BerkeleyGW's, projected into the restart by gw.epsmat_cli.
        requests = screening_requests_for(mode, config)
        if static_only:
            requests = [r for r in requests if r.role == "static"]
        return read_imported_screening(
            requests, V_q, config=config, sym=sym, meta=meta, mesh_xy=mesh_xy,
            tensors_filename=tensors_filename, head_resolver=head_resolver,
            print_fn=print_fn)
    if mode is ComputeMode.CD:
        if static_only:
            return {}
        from .gw_init_vcoul import resolve_screened_coulomb
        V_q_scr_cd, _ = resolve_screened_coulomb(
            V_q, V_q_scr=V_q_scr, config=config, meta=meta,
            tensors_filename=tensors_filename, mesh_xy=mesh_xy,
        )
        # Contour deformation (gw.cd): the ISDF W(z) is streamed by the
        # Sigma consumer from this handle; nothing is fitted or persisted.
        log.debug("  screening: contour_deformation -- W(z) streamed at the CD nodes by "
                 "gw.cd.sigma (bank response-quadrature chi0, bank Dyson pair); no W bank written")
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
            checkpoint=str(config.sigma.cd_checkpoint), run_dir=run_dir)}
    if mode.is_pole_route:
        if static_only:
            return {}
        from .tangential_screening import screen_tangential_poles
        bank_source = None
        if diagrams is ScreeningDiagrams.W_BSE:
            from .ladder_tangential import make_ladder_tangential_source
            bank_source = make_ladder_tangential_source(
                wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=centroid_indices, config=config, meta=meta,
                mesh_xy=mesh_xy, tensors_filename=tensors_filename,
                head_resolver=head_resolver, head_channel=head_channel,
                live_state=ladder_live_state, print_fn=print_fn)
        res = screen_tangential_poles(
            wfns, V_q, meta, config, mesh_xy=mesh_xy, sym=sym,
            centroid_indices=centroid_indices, run_dir=run_dir, label=label,
            wfn=wfn, wfn_fingerprint_binding=wfn_fingerprint_binding,
            tensors_filename=tensors_filename, occupation_state=occupation_state,
            print_fn=print_fn, head_resolver=head_resolver, mpa_plan=mpa_plan,
            iteration_head_response=iteration_head_response,
            material_class=material_class, wfns_transverse=wfns_transverse,
            bispinor_v_q_path=bispinor_v_q_path, mu_bases=mu_bases,
            photon_g0_vectors=photon_g0_vectors,
            photon_head_cache=photon_head_cache,
            photon_head_state=photon_head_state, bank_source=bank_source,
            host_staging_plan=host_staging_plan, V_q_scr=V_q_scr)
        if isinstance(res, dict):
            if host_staging_plan is not None:
                res["_host_staging_plan"] = host_staging_plan
            if tensors_filename is not None:
                res["_tensors_filename"] = tensors_filename
        return res

    if diagrams in (ScreeningDiagrams.W_BSE, ScreeningDiagrams.W_RPA_RESOLVENT):
        from .screening_bse import compute_screening_ladder
        return compute_screening_ladder(
            mode, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=centroid_indices, config=config, meta=meta,
            mesh_xy=mesh_xy, tensors_filename=tensors_filename,
            head_resolver=head_resolver, head_channel=head_channel,
            static_only=static_only, print_fn=print_fn,
            include_w=(diagrams is ScreeningDiagrams.W_BSE),
            live_state=ladder_live_state)
    if diagrams is not ScreeningDiagrams.W_RPA:
        # EXHAUSTIVENESS, not defensive programming.  A member added to
        # ScreeningDiagrams without a branch here would otherwise fall into
        # the RPA path below and produce a complete, plausible W under
        # another diagram set's name — the failure ``compute_mode``'s
        # dispatch audit (16e0c9c0) closed on its own axis.
        raise ValueError(
            f"compute_screening_model: screening_diagrams = "
            f"{diagrams.value!r} has no branch here.  Every member of "
            f"gw_config.ScreeningDiagrams needs one "
            f"({', '.join(d.value for d in ScreeningDiagrams)}); it is "
            f"refused rather than served the RPA path under its name.")

    requests = screening_requests_for(mode, config)
    if static_only:
        requests = [request for request in requests
                    if request.role == "static"]
    plan = host_staging_plan
    if plan is None and requests:
        plan = screening_host_staging_plan_for_run(
            mode, config, meta, mesh_xy,
            wfns=wfns, V_q=V_q, sym=sym, head_channel=head_channel,
            iteration_head_response=iteration_head_response,
            tensors_filename=tensors_filename,
            _force_host_staged=_force_host_staged,
        )
    if (plan is not None
            and plan.mode == "host_staged"
            and requests
            and (
                (not static_only and mode in (ComputeMode.GN_PPM, ComputeMode.HL_PPM))
                or (len(requests) == 1 and requests[0].role == "static")
            )):
        _is_static_only_route = (len(requests) == 1 and requests[0].role == "static")
        return compute_screening_host_staged(
            wfns, V_q, requests, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=centroid_indices, config=config, meta=meta,
            mesh_xy=mesh_xy, host_plan=plan,
            release_v=release_v, release_w0=release_w0,
            allow_direct_w0=(False if _is_static_only_route else None),
            tensors_filename=tensors_filename, run_dir=run_dir,
            print_fn=print_fn,
            iteration_head_response=iteration_head_response,
            occupation_state=occupation_state,
            _coarsen_extreme_tails=_coarsen_extreme_tails,
            wfn=wfn,
            V_q_scr=V_q_scr,
        )
    return compute_screening(
        wfns, V_q, requests, quad=quad, e_ref=e_ref, sym=sym,
        centroid_indices=centroid_indices, config=config, meta=meta,
        mesh_xy=mesh_xy, print_fn=print_fn, head_channel=head_channel,
        iteration_head_response=iteration_head_response,
        occupation_state=occupation_state,
        tensors_filename=tensors_filename,
        wfn=wfn,
        V_q_scr=V_q_scr)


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


def read_imported_screening(requests, V_q, *, config, sym, meta, mesh_xy, tensors_filename,
                            head_resolver, print_fn=print):
    """``screening_source = bgw_epsmat``: the requested W roles from BerkeleyGW's epsilon.

    ``gw.epsmat_cli mode = project`` wrote W_omega = V + Z_eps^H [(eps^-1_omega
    - 1) diag(v)] Z_eps into the restart's ISDF tensor file (``W0_qmunu``
    at omega = 0, ``Wp_qmunu`` at the Godby-Needs i omega_p;
    docs/theory/bgw_epsmat_export.md section 4).  This reads those rows on
    V's q layout (``file_io.restart_bundle.read_projected_screening``) in
    place of chi0 and the Dyson solve, packs them into the run's centroid
    order (``meta.mu_basis``, the step V takes in ``gw_init._coulomb_on_wedge``)
    on V's q rows and tables, gates each like a computed W
    (:func:`_gate_w`), and installs BerkeleyGW's eps^-1_00(q0, omega) as the
    q->0 head at every role's frequency (``HeadResolver.install_epsinv_heads``):
    the projected rows carry no G = 0 row or column at Gamma.  Returns
    ``{role: QirrOperator}`` as :func:`compute_screening` does.
    """
    from file_io.restart_bundle import read_projected_screening
    if tensors_filename is None:
        raise ValueError("GATE screening_source_restart: got no ISDF tensor file; want "
                         "restart = true on the projection's output_dir; why: the projected "
                         "W is read from it; fix: set restart = true")
    roles = {r.role: complex(r.omega_ry) for r in requests}
    if "probe" in roles and _trs_verdict(sym) is False:
        raise ValueError(
            "GATE screening_source_trs: got a measured time-reversal-broken deck; want "
            "time-reversal symmetry; why: BerkeleyGW's W(i omega_p) carries no odd "
            "channel, which the ordered GN fit of this deck needs; fix: "
            "screening_source = compute")
    from symmetry_maps import QirrOperator
    V_op = QirrOperator.of(V_q)
    wedge = not V_op.is_whole_zone()
    basis = getattr(meta, "mu_basis", None)
    with timing.section("W.read_bgw_epsmat"):
        rows, heads, prov = read_projected_screening(
            tensors_filename, roles, mesh_xy, wedge=wedge, with_bare=True)
        packed = {role: (values if basis is None else
                         basis.pack_operator(values, spec=values.sharding.spec))
                  for role, values in rows.items()}
        # Certify the layout step where it is consumed: the file's own V rows,
        # read and packed exactly as the W rows are, must be the run's V.
        from .v_source import VSource as _VSource_imp
        bare = packed.pop("bare")
        v_src_imp = _VSource_imp.of(V_op.values)
        if tuple(bare.shape) != tuple(v_src_imp.shape):
            err = float("inf")
        elif v_src_imp.is_resident and v_src_imp._row_indices is None:
            err = (float(jnp.linalg.norm(bare - v_src_imp.source))
                   / max(float(jnp.linalg.norm(v_src_imp.source)), 1e-300))
        else:
            from common import collectives as _coll_imp
            nq_v = int(v_src_imp.shape[0])
            rep0 = NamedSharding(mesh_xy, P())
            accum_fn = _accum_1q_norm_diff_program(mesh_xy)
            acc = _coll_imp.device_put_process_local(np.zeros(2, dtype=np.float64), rep0)
            with v_src_imp.open_session(q_order=range(nq_v)):
                for q_i in range(nq_v):
                    v_1q = v_src_imp.read_1q(q_i, mesh_xy)
                    q_dev = _coll_imp.device_put_process_local_cached(np.int32(q_i), rep0)
                    try:
                        acc = accum_fn(bare, v_1q, q_dev, acc)
                    finally:
                        if (v_1q is not v_src_imp.source
                                and isinstance(v_1q, jax.Array)
                                and not v_1q.is_deleted()):
                            v_1q.delete()
            diff_sq, ref_sq = (
                float(x) for x in np.asarray(jax.device_get(acc), dtype=np.float64)
            )
            err = float(np.sqrt(diff_sq)) / max(float(np.sqrt(ref_sq)), 1e-300)
        if not err <= 1e-10:
            raise ValueError(
                f"GATE screening_source_basis: got |V_file - V_run|/|V_run| = {err:.3e} after "
                f"packing the file rows; want <= 1e-10; why: the projected W rows would be "
                f"paired with V in another centroid or q order; fix: project onto this run's "
                f"own ISDF tensor file and restart from it")
        W_by_role = {}
        for role, values in packed.items():
            if tuple(values.shape) != tuple(v_src_imp.shape):
                raise ValueError(
                    f"GATE screening_source_q_rows: got {role} W rows {tuple(values.shape)}, "
                    f"V {tuple(v_src_imp.shape)}; want V's q rows and centroid carrier; "
                    f"why: W and V are read row by row together; fix: project onto this "
                    f"run's own ISDF tensor file")
            W_by_role[role] = (dataclasses.replace(V_op, values=values, load=None) if wedge
                               else QirrOperator.whole_zone(values))
    for req in requests:
        with timing.section("W.gate"):
            _gate_w(W_by_role[req.role], req, mesh_xy=mesh_xy, print_fn=print_fn,
                    trs_allowed=_trs_verdict(sym))
    samples = (head_resolver.install_epsinv_heads(
        {roles[role]: heads[role] for role in roles}, source="bgw_eps0mat")
        if head_resolver is not None else [])
    for role in roles:
        log.info(f"  screening_source = bgw_epsmat: {role} W from "
                 f"{prov[role]['dataset']} at omega = {prov[role]['omega_ry']} Ry "
                 f"(BerkeleyGW {prov[role]['bgw_reference']}); "
                 f"eps^-1_00(q0) = {heads[role]:.6f}")
    # Like every reader of a stored W(0): say which series the file holds.
    from file_io.restart_bundle import describe_w0_provenance, read_w0_provenance
    log.info("  W0 provenance: " + describe_w0_provenance(
        read_w0_provenance(tensors_filename),
        consumer="Sigma's W (screening_source = bgw_epsmat, BerkeleyGW's projected epsilon)"))
    for smp in samples:
        log.info(f"  head from BerkeleyGW eps0mat at omega = {smp.omega} Ry: "
                 f"v(q->0) = {smp.vc0.real:.4f}, W(q->0) = {smp.wcoul0.real:.4f} a.u.")
    from common.production_report import emit_milestone
    _bgw_details = [
        (f"{role} W", f"{prov[role]['dataset']} at {prov[role]['omega_ry']} Ry "
                      f"(eps^-1_00 = {heads[role]:.5f}; BGW {prov[role]['bgw_reference']})")
        for role in roles
    ]
    emit_milestone(
        "Imported BerkeleyGW screening (bgw_epsmat)",
        details=_bgw_details + [("checks", "finite, Herm, q/-q recip PASS")],
    )
    return W_by_role


def driver_persists_w0(mode, config) -> bool:
    """Does the DRIVER own the W0 restart flush for this run?

    Four runs answer no:

    * ``compute_mode = x_only`` — it builds no W, so there is nothing to
      persist; BSE reconstructs the scalar static response.
    * ``screening_diagrams = w_bse`` or ``w_rpa_resolvent`` — the stage
      helper has ALREADY persisted, because the RPA W(0) it wrote is the
      restart-handoff input the ladder facade reads back (both arms run
      the identical ``prepare_ladder_restart``).  ``W_by_role["static"]``
      at this point is the RESOLVENT'S W — the ladder W under ``w_bse``,
      the resolvent-RPA W under ``w_rpa_resolvent`` — and re-persisting
      either would stamp it into ``W0_qmunu``, where every downstream
      consumer (BSE, downfold, a later restart) reads that dataset as the
      DYSON-route RPA static screened Coulomb.  Silently writing a
      different operator (or even a value-close but distinctly-computed
      one) under an established dataset's name is the provenance failure
      class (QUALITY_PATTERNS #10), so the answer is "already done", not
      "do it again".
    * ``compute_mode = mpa`` with ``sigma_w_model = mpa`` — its W is a
      per-element Pade fit on disk with no ω = 0 evaluator, so nothing is
      persisted; BSE reconstructs the scalar static response.

    ``compute_mode = mpa`` with ``sigma_w_model = tangential`` (the
    production W) answers yes, one-shot and self-consistent alike: the
    scalar one-shot persists one static Dyson solve at ω = 0, the others
    the model at ω = 0 through the Σ synthesis owner
    (:func:`restart_static_w`).  A self-consistent run evaluates the accepted final
    map's model, once, after the loop (``sc_iteration.run_sc_driver``).
    The bispinor charge route (``bispinor_gw = bare_transverse`` with the
    tangential) is included: its store is the four-component charge
    operator in the scalar representations, so the same evaluator gives
    the charge-sector ``V + Wc(0)`` on the run's charge V.  BSE reads that
    charge W0 only; the bare TT exchange of that route never enters the
    restart, and CT/TT are unscreened there by construction.
    The four-current sector bank (``bispinor_gw = full_tangential``) is
    included too: its W0 is ``V + Wc_CC(0)`` of the CC sector
    (``mpa.sector_sigma.sector_static_wc``, the sector Σ synthesis at the
    ω = 0 coefficient); CT/TC/TT are not stored, so BSE screens with the
    charge sector only there as well.

    Lives here rather than in ``gw_jax`` so the driver keeps one call and
    no mode/diagram arithmetic, and so the reasons sit next to the fork
    that creates them.
    """
    if not mode.needs_screening:
        return False
    if getattr(config.screening, "source", "compute") != "compute":
        # screening_source = bgw_epsmat: the projection wrote W0_qmunu;
        # the driver read it and must not stamp it as its own.
        return False
    diagrams = coerce_screening_diagrams(
        getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    if diagrams is not ScreeningDiagrams.W_RPA:
        return False
    if mode is ComputeMode.CD:
        return False
    if mode.is_pole_route:
        return (not bool(getattr(config, "bispinor", False))
                or uses_bare_transverse_tangential(config)
                or uses_full_bispinor_tangential(config))
    return True


def restart_static_w(mode, W_by_role, V_q, *, config, meta, mesh_xy,
                     material_class=None, head_source=None, print_fn=print,
                     static_solve_inputs=None, host_staging_plan=None,
                     tensors_filename=None):
    """The static W the driver persists as ``W0_qmunu``, or ``None``.

    Non-MPA modes: the ``static`` role, the Dyson W(ω = 0) (``V_q`` when
    the mode screened nothing).  Pole routes return a zero-argument
    callable, so the evaluation runs only after ``persist_w0_and_head`` has
    passed its write-policy preflight: a run that writes no restart pays
    nothing.

    One-shot scalar tangential (``static_solve_inputs`` given: the
    screening ``wfns``, the static minimax ``quad`` and ``e_ref``, ``sym``,
    ``centroid_indices``, ``occupation_state``): ONE static χ₀ build and
    Dyson solve, the static route's own
    (:func:`gw.static_screening.build_static_screened_w`: role ``static``
    through :func:`compute_static_w`, then its q → 0 head fold), so W0, the
    srlr long-range channels (``W0_lr``, :mod:`gw.lr_channels`) and the
    stored Γ head come from the same χ₀(0) and the split W = J + F̃ᴴDF̃ the
    fine-grid BSE uses is exact.  The callable returns ``(W0, head)``.  The tangential support set holds no z = 0 sample (its
    imaginary ladder is geometric, > 0), so the channels cannot be taken
    from the bank.  No head channel is placed: the tangential Σ's W has
    none either.  Σ never reads this W.

    Otherwise (the SC final map, the bispinor charge routes): ``V + Wc(0)``
    on ``V_q``'s own q wedge, with ``Wc(0)`` from
    :func:`gw.mpa.sigma.tangential_static_wc` (the Σ synthesis at the
    ω = 0 coefficient) and its pre-unfold wedge deposited for the restart
    writer exactly as the Dyson route deposits its own; no ``W0_lr``.

    ``None`` is returned, with the reason printed, when the head at ω = 0
    that must be stored beside it does not exist: a metal (this writer
    does not retain its static metallic head) and
    ``head_correction = full`` without a finalized ω = 0 sample.  A BSE on
    that restart rebuilds the scalar static response through its owner.
    """
    if mode is ComputeMode.CD:
        return None
    if not mode.is_pole_route:
        return W_by_role.get("static", V_q)
    from .gw_config import folds_scalar_head
    why = None
    if material_class == "metal":
        why = ("material_class = metal; this writer does not retain the "
               "static metallic head")
    elif folds_scalar_head(config) and not any(
            abs(complex(z)) <= 1.0e-12
            for z in getattr(W_by_role.get("iteration_head"), "omegas", ())):
        why = ("head_correction = full produced no finalized head sample at "
               "omega = 0 on this MPA plan")
    if why is not None:
        from common.production_report import emit_milestone
        log.info(f"  W0_qmunu NOT persisted: {why}.  A BSE on this restart "
                 "rebuilds the scalar static response.")
        emit_milestone(
            "Skipped W0_qmunu persistence",
            details=(("reason", why),),
        )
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
            log.info("  W0 for BSE: static Dyson solve at omega = 0 "
                     "(+1 chi0 build and Dyson solve); srlr channels and "
                     "Gamma head from the same chi0")
            from .static_screening import build_static_screened_w
            s = dict(static_solve_inputs)
            return build_static_screened_w(
                s.pop("wfns"), V_q, config=config, meta=meta, mesh_xy=mesh_xy,
                head_resolver=head_source,
                quadrature=(s.pop("quad"), s.pop("e_ref")),
                host_staging_plan=eff_plan, tensors_filename=eff_tensors,
                allow_direct_w0=True, direct_w0_out=_direct_w0_out,
                print_fn=print_fn, **s)

        solve._direct_w0_state = _direct_w0_out
        return solve
    handle = W_by_role["tangential"]

    def evaluate():
        from .static_screening import build_static_screened_w
        W0, _ = build_static_screened_w(
            None, V_q, config=config, meta=meta, mesh_xy=mesh_xy,
            tangential=handle, head_resolver=head_source,
            host_staging_plan=eff_plan, tensors_filename=eff_tensors,
            print_fn=print_fn)
        return W0

    return evaluate


#: Why a non-Hermitian ``W(iω_p)`` is the answer rather than the bug, on a
#: deck whose measured time-reversal verdict is false.  Passed to
#: ``sanity.report_hermitian_residual``'s ``cause``, which is the one seam
#: for "this residual is a quantity, not a violation" — see ``_gate_w``.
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


def refuse_w_bse_without_trs(config, sym) -> None:
    """``GATE w_bse_requires_measured_trs``, before any basis, ζ or V.

    The verdict is measured from the WFN, so this runs once the symmetry
    tables exist (``gw_jax._load_system_inputs``), not at deck parse.
    """
    diagrams = coerce_screening_diagrams(
        getattr(config.screening, "diagrams", ScreeningDiagrams.W_RPA))
    if diagrams is ScreeningDiagrams.W_BSE and not _trs_verdict(sym):
        got, fix = _trs_off_cause(sym)
        raise RuntimeError(
            "GATE w_bse_requires_measured_trs: screening_diagrams = w_bse "
            "needs a DFT reference with time reversal, and SymMaps.trs_allowed "
            "is false.\n"
            f"  got:  {got}\n"
            "  want: a reference whose time reversal QE's own data establishes\n"
            f"  fix:  {fix}\n"
            "  why:  the ladder uses a time-reversal pair gauge for its "
            "anti-resonant channel, which a reference without time reversal "
            "does not license.\n"
            "  doc:  docs/architecture/bse.md, 'What the time-reversal gate "
            "excludes'.")


def _trs_off_cause(sym) -> tuple[str, str]:
    """``(got, fix)`` of ``GATE w_bse_requires_measured_trs``.

    The verdict is off for two kinds of reason with different fixes
    (``symmetry_maps.density_symmetry_check.qe_trs_off_reason``): QE's data
    says the reference breaks time reversal, or there is no QE data to say
    that it holds.  The second is a two-component WFN staged without its
    ``data-file-schema.xml`` (or without the SCF that fixes the moment):
    ``WFN.h5`` alone does not say whether a spinor reference is magnetic.
    """
    stage = ("stage the data-file-schema.xml of the QE run that wrote the WFN "
             "(its <prefix>.save) and the SCF's <prefix>.save beside the WFN "
             "(its directory or the two above it) and rerun; a nonmagnetic "
             "reference then passes (docs/preprocessing.md#magnetic)")
    binding = getattr(sym, "qe_symmetry_binding", None)
    if binding is None:
        diagnostic = str(getattr(sym, "qe_symmetry_diagnostic",
                                 "no QE schema receipt")).rstrip(".")
        return ("no evidence either way: this two-component WFN has no "
                f"matching QE data-file-schema.xml beside it ({diagnostic}), "
                "and WFN.h5 alone does not say whether the reference is "
                "magnetic, so time reversal is taken as off", stage)
    if (not getattr(binding, "n_antiunitary", 0)
            and getattr(binding, "scf_absolute_magnetization", 0.0) is None):
        return ("no evidence either way: the WFN's data-file-schema.xml was "
                "found, but no SCF schema whose charge density matches it, so "
                "the absolute magnetization is unknown and time reversal is "
                "taken as off", stage)
    return ("the DFT reference breaks time reversal (the [2c-TRS] line of this "
            "log gives QE's reason: an operation composed with time reversal, "
            "an SCF moment of 1e-4 muB/cell or more, or a failed Kramers "
            "check)",
            "use screening_diagrams = w_rpa (or w_rpa_resolvent) until the "
            "ladder owns a general ordered-response construction")


def refuse_full_tangential_with_trs(config, sym) -> None:
    """``GATE full_tangential_trs``, before any basis, zeta or V, as above.

    With time reversal Pi_T0(q, 0) = 0: the CT/TC block is odd in omega and CC,
    TT are even. The sector store writes CC and TT only in the ordered
    representation, which needs broken time reversal
    (``file_io.tangential_store._metadata``), so the run would refuse after
    the screening stage.
    """
    from .gw_config import uses_full_bispinor_tangential
    if uses_full_bispinor_tangential(config) and _trs_verdict(sym):
        raise ValueError(
            "GATE full_tangential_trs: bispinor_gw = full_tangential on a WFN "
            "with time reversal (SymMaps.trs_allowed); the sector store holds CC "
            "and TT only in the ordered representation, which needs broken time "
            "reversal.  With time reversal the static charge-current coupling "
            "vanishes and the mixed terms are purely dynamical; use bispinor_gw "
            "= bare_transverse (docs/theory/bispinor-gw.md section 10).")


def _trs_verdict(sym) -> bool:
    """Return the deck's required MEASURED time-reversal verdict.

    ``SymMaps.trs_allowed`` comes from ``WfnLoader.trs_holds``, which
    ``density_symmetry_check`` obtained from the occupied DFT subspaces —
    the same single measurement ``gw/qgrid_symmetry.qgrid_trs_policy_for``
    consumes, and read the same way. Missing symmetry tables are not a
    physical answer and no longer select an incumbent TRS branch.
    """
    if sym is None or not hasattr(sym, "trs_allowed"):
        raise ValueError(
            "GATE screening_needs_measured_trs: screening requires "
            "SymMaps.trs_allowed; no measured verdict was supplied.")
    return bool(sym.trs_allowed)


def _gate_w(W_op, req: ScreeningRequest, *, mesh_xy=None,
            print_fn: Callable = print, kgrid=None, trs_allowed: bool) -> None:
    """Stage gate on one solved W — the Dyson solve is the fragile seam.

    ``W_op`` is the solved ``QirrOperator``, or a full-zone ``(nq, μ, μ)``
    array (the BSE ladder's W), which is its own trivial wedge; every
    statistic is read on the wedge rows.  ``mesh_xy`` is required only for
    a reduced wedge, whose -q rows are built by the unfold.  Finiteness of
    the wedge is finiteness of the full zone
    (the unfold is a centroid permutation with unit phases), ``W[q=0]`` is
    a wedge representative, and the reciprocity pairs each wedge row with
    the unfold's row at -q (``QirrOperator.at_minus_q``).

    ``W = (1 − Vχ₀)⁻¹V`` is the only place in the GW flow where a matrix
    *inverse* of a near-singular object is taken at production scale, and
    it is where the distributed back-solve work lives.  A flat-mesh column
    sharding bug in exactly this solve produced NaN with ``rc=0`` and was
    caught only downstream by counting floats in ``eqp0.dat``.  One
    finiteness reduction plus one hermiticity residual here names the
    stage instead.

    ``W`` is Hermitian at ω = 0 for any system; the real-axis HL probe is
    *not* Hermitian in general, so hermiticity is never asserted on that
    branch.  At ω = iω_p it is a TIME-REVERSAL consequence rather than a
    construction invariant — see the SCOPE note at the check itself, and
    ``trs_allowed``, which carries this deck's measured verdict.

    THE HERMITICITY CHECK IS NOT THE ONE THE BSE NEEDS, and on its own it
    is how this seam stayed green while broken.  ``W[q=0]`` passes
    :func:`check_hermitian` at 1e-15 on every fixture measured while
    ``W_q = conj(W_{−q})`` — the condition the BSE kernel's own hermiticity
    reduces to, equivalently "``W_R`` is real" — fails at 9.1e-4
    (armA_base480, 2026-08-07).  The two are independent: per-q hermiticity
    is neither necessary nor sufficient for the reciprocity.  Worse, the
    old gate's ``q=0`` restriction makes the *right* property untestable
    too, since ``−0 == 0`` collapses it to "``W[0]`` is real", which holds
    at 1.9e-11 regardless.  Both are now checked, and the reciprocity one
    is checked over the whole flat-q axis.
    """
    from common import sanity

    if not isinstance(trs_allowed, (bool, np.bool_)):
        raise ValueError(
            "GATE W_gate_needs_measured_trs: _gate_w requires the boolean "
            "SymMaps.trs_allowed verdict; got "
            f"{trs_allowed!r}.")
    from symmetry_maps import QirrOperator

    W_op = QirrOperator.of(W_op)
    if mesh_xy is None and not W_op.is_whole_zone():
        raise ValueError(
            "GATE W_gate_needs_mesh: _gate_w reads a reduced q wedge's -q "
            "rows through the unfold, which needs the run's mesh_xy.")
    label = f"W[{req.role}]"
    W = W_op.values
    sanity.check_finite(label, W, print_fn=print_fn)
    W_q0 = W_op.representative_row(0)
    if abs(complex(req.omega_ry).real) == 0.0:
        # HERMITICITY, and the one frequency at which it is unconditional.
        #
        # rtol is generous — this catches structural mixing, not roundoff.
        #
        # SCOPE.  With BOTH particle-hole orientations summed, χ₀(r,r';iω)
        # is REAL for any system, but it is Hermitian in (r,r') only when
        # time reversal holds.  Writing the ordered pair sum out, a v→c
        # transition of gap Δ contributes
        #
        #     [2ω Im(P) − 2Δ Re(P)] / (ω² + Δ²),    P = |ρ_vc⟩⟨ρ_vc|
        #
        # whose second term is real symmetric and whose FIRST term is real
        # ANTIsymmetric.  Im(P) cancels pairwise between k and −k exactly
        # when the reverse transition set is the conjugate of the forward
        # one, i.e. under Θ; on a magnet it survives, is odd in the
        # magnetisation, and carries the TR-odd dynamic screening.  It also
        # carries the factor ω, so it vanishes IDENTICALLY at ω = 0 whatever
        # the deck.  Derivation and a random-state model:
        # reports/four_current_head_frequency_audit_2026-09-01 §F2 (relative
        # anti-Hermitian part 2.9e-1 at z=2i without Θ, 2e-16 with it, 1e-17
        # at z=0 either way).
        #
        # So ω = 0 is gated for every deck, and ω = iω_p is gated only where
        # the deck's MEASURED verdict says Hermiticity is owed.  Elsewhere
        # the same residual is REPORTED, with its number, through the same
        # reducer — the framing ``check_q_conjugate_reciprocity`` below
        # already uses for its own TRS-independent statistic.
        #
        # WHAT THIS DOES NOT COST.  The probe role's W comes off the SAME
        # ``compute_static_w`` → ``solve_w`` path, on the same tiles and the
        # same mesh, as the static role in the same run — and the static
        # role's gate is unconditional.  A column-sharding fault in the
        # Dyson back-solve (the failure this gate was built for: NaN with
        # rc=0, caught downstream by counting floats in eqp0.dat) therefore
        # still refuses, through the ω = 0 role, on a magnet.  What changes
        # is only which of the two roles is allowed to call a residual a
        # defect.  Measured on today's builder the reported number is
        # ~machine-zero anyway: ``w_isdf._complete_static_vertex_orientations``
        # forms ``forward_R + conj(forward_R)``, i.e. χ_q + conj(χ_{−q}),
        # which is Hermitian for every q with no Θ assumption — so the
        # TR-odd channel is absent from χ₀(iω_p) BEFORE W is solved (four
        # bispinor SOC CrI3 GN-PPM runs, all `Time reversal: BROKEN`, all
        # silent at rtol=1e-6: runs 129/142/150/157).  That is a defect in
        # the χ₀ completion, registered separately; this gate must not
        # assert a property only that defect is supplying.
        if abs(complex(req.omega_ry).imag) == 0.0 or trs_allowed:
            sanity.check_hermitian(f"{label}[q=0]", W_q0, rtol=1e-6,
                                   print_fn=print_fn)
        else:
            sanity.check_hermitian(f"{label}[q=0]", W_q0, rtol=1e-6,
                                   print_fn=print_fn, measurement=True,
                                   cause=_TR_ODD_W_HERMITICITY_CAUSE)
        # The load-bearing property, over ALL q.
        #
        # SCOPE.  This sits inside the ω-real == 0 branch deliberately.  On
        # the imaginary axis (ω = 0 and ω = iω_p) χ₀ — and hence W — is real
        # in R-space for a time-reversal-symmetric system, so reciprocity is
        # a true property there.  It is NOT true of the real-axis HL probe:
        # a dynamical W obeys Kramers-Kronig, carries a genuine W'' , and
        # legitimately violates W_q = conj(W_{−q}).  Gating that branch
        # would be checking something false by construction.
        #
        # TOLERANCE, derived from the MEASURED floor rather than from eps.
        # These tiles span |A| ∈ [1.4, 3.8e6] (dyn. range ~50x on the median,
        # max/min ~2.7e6), so an ‖·‖-relative floor is NOT eps: the residual
        # is set by cancellation among large intermediates.  The empirical
        # floor is the orbit-closed IBZ arm, MEASURED there (armB_orbit504,
        # 2026-08-07): 1.13e-7 on this exact statistic.  Its magnitude
        # signature confirms round-off — the per-element relative residual
        # FALLS with |A| (4.9e-7 at <p10 to 3.1e-8 at >p99) while the
        # absolute residual rises.  1e-5 is ~90x above that floor and ~400x
        # below the smallest real break measured (7.8e-4), so it can neither
        # cry wolf nor miss one.
        #
        # THE FLOOR IS A MEASUREMENT, NOT AN IDENTITY.  This comment used to
        # justify itself with "the unfold builds W_{−q} from W_q by symmetry
        # and reciprocity therefore holds BY CONSTRUCTION".  It does not.
        # The unfold applies a SPATIAL operation and reciprocity is a
        # conjugation statement; the two coincide only if the finite ISDF ζ
        # basis is point-group covariant, which is measured FALSE by 1.2e-02
        # on the Na 8×8×8 SOC c464 deck.  1.13e-7 is that deck's covariance,
        # not an arithmetic floor.
        #
        # AND THIS GATE IS BLIND AT q == −q, where the condition collapses to
        # "W_q is real" and reads ~1e-17 regardless.  The discriminating
        # statistic is the little-group covariance of the IBZ parents,
        # measured at the unfold site above via
        # ``QgridTrsPolicy.measure_covariance`` and reported by
        # ``sanity.report_parent_covariance``.  Do not tighten this rtol to
        # compensate: it is measuring a projection.
        #
        # TRS SCOPE.  This statistic is NOT gated on the measured
        # time-reversal verdict and must not be: W_{−q} = conj(W_q) follows
        # from the conjugation-equivariance of the ISDF fit (the pair
        # densities at −q are the conjugates of those at +q with bra and ket
        # relabelled) and from v(|q+G|) being real, neither of which needs Θ.
        # On a magnet the relation simply stops being imposed by the unfold —
        # q and −q are independently solved — so this gate becomes an
        # independent measurement rather than an identity, which is strictly
        # more informative.
        if kgrid is not None and sanity.sanity_enabled():
            dev, scale = W_op.q_conjugate_pair_stats(kgrid, mesh_xy)
            sanity.report_q_conjugate_residual(
                f"{label}[all q]", dev, scale,
                rtol=1e-5, print_fn=print_fn)


__all__ = [
    "_SCALAR_HOST_STAGING_MODES",
    "_supports_host_staged_screening",
    "ScreeningRequest",
    "ScreeningHostStagingPlan",
    "tangential_resident_peak_bytes",
    "tangential_coulomb_roots_resident_peak",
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
