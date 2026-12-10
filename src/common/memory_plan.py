"""Universal top-of-log MEMORY PLAN estimators & renderers for all 8 LORRAX drivers.

Pure analytic byte estimators — zero XLA compiles, zero collectives, decimal GB
(``1e9`` B) everywhere to match ``RESOURCES``, ``TIMING``, ``lxkit.memory``, and
``common.report_blocks.fmt_bytes``.

Every driver builds a :class:`MemoryPlan` as soon as WFN/deck dimensions are
known (before Stage 1) and hands it to :meth:`ProductionReport.memory_plan`.
When the estimated peak approaches (>= 85%) or exceeds the per-device planning
budget or physical allocator limit, an actionable upfront WARNING is emitted
with an estimated minimum square processor grid ``P``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

from common import report_blocks as blocks

#: Decimal gigabyte divisor shared across all LORRAX logs.
GB = 1e9
#: Default streaming tile cap (1 GiB, matching ``runtime.tiles.TILE_BYTES``).
DEFAULT_TILE_BYTES = float(1 << 30)
#: Single-matrix distribution threshold (3 GiB, matching ``distrib_la.SINGLE_MATRIX_DISTRIBUTE_BYTES``).
DEFAULT_SINGLE_DIST_BYTES = float(3 << 30)


def _single_dist_bytes() -> float:
    """Read ``distrib_la.SINGLE_MATRIX_DISTRIBUTE_BYTES`` via the public top-level API."""
    try:
        import distrib_la
        return float(getattr(distrib_la, "SINGLE_MATRIX_DISTRIBUTE_BYTES", DEFAULT_SINGLE_DIST_BYTES))
    except Exception:  # noqa: BLE001
        return DEFAULT_SINGLE_DIST_BYTES


def _tile_bytes_default() -> float:
    """Read ``runtime.tiles.TILE_BYTES`` with safe fallback."""
    try:
        from runtime.tiles import TILE_BYTES
        return float(TILE_BYTES)
    except Exception:  # noqa: BLE001
        return DEFAULT_TILE_BYTES


def fmt_gb(nbytes: float) -> str:
    """Decimal GB string (``0.47 GB``, ``18.42 GB``)."""
    return f"{max(0.0, float(nbytes)) / GB:.2f} GB"


def fmt_headroom_gb(headroom_bytes: float) -> str:
    """Signed decimal GB headroom string (``+47.93 GB``, ``-7.75 GB``)."""
    gb = float(headroom_bytes) / GB
    sign = "+" if gb >= 0.0 else "-"
    return f"{sign}{abs(gb):.2f} GB"


@dataclass(frozen=True)
class StageEstimate:
    """Analytic per-rank device peak for one driver stage."""

    name: str
    peak_bytes: float
    scaling: str
    bottleneck: str
    note: str = ""


@dataclass(frozen=True)
class RouteEstimate:
    """Planned linear-algebra route row (shown in verbose mode)."""

    op: str
    shape: str
    workspace_bytes: float
    route: str
    reason: str


@dataclass(frozen=True)
class MemoryPlan:
    """Top-of-log per-device memory estimate shared across all 8 LORRAX drivers."""

    driver: str
    budget_bytes: float
    limit_bytes: float
    total_bytes: float
    mesh_shape: tuple[int, int]
    backend: str
    linalg: str
    stages: tuple[StageEstimate, ...]
    routes: tuple[RouteEstimate, ...] = ()
    min_square_p: int | None = None
    host_peak_bytes: float | None = None
    scratch_disk_bytes: float | None = None
    tile_bytes: float = DEFAULT_TILE_BYTES

    @property
    def peak_stage(self) -> StageEstimate:
        if not self.stages:
            return StageEstimate("run", 0.0, "O(1)", "-")
        return max(self.stages, key=lambda s: float(s.peak_bytes))

    @property
    def peak_bytes(self) -> float:
        return float(self.peak_stage.peak_bytes)

    @property
    def peak_fraction(self) -> float:
        return (self.peak_bytes / float(self.budget_bytes)) if self.budget_bytes > 0 else 0.0

    @property
    def headroom_bytes(self) -> float:
        return float(self.budget_bytes) - self.peak_bytes

    def to_record(self) -> dict:
        """Structured DEBUG record payload."""
        ps = self.peak_stage
        return {
            "driver": self.driver,
            "budget_gb": round(self.budget_bytes / GB, 3),
            "limit_gb": round(self.limit_bytes / GB, 3),
            "total_gb": round(self.total_bytes / GB, 3),
            "mesh": list(self.mesh_shape),
            "backend": self.backend,
            "linalg": self.linalg,
            "peak_stage": ps.name,
            "peak_gb": round(ps.peak_bytes / GB, 3),
            "pct_budget": round(100.0 * self.peak_fraction, 1),
            "min_square_p": self.min_square_p,
            "stages": [
                {"name": s.name, "peak_gb": round(s.peak_bytes / GB, 3),
                 "scaling": s.scaling, "bottleneck": s.bottleneck}
                for s in self.stages
            ],
        }


def device_memory_limits(
    runtime=None,
    *,
    budget_bytes: float | None = None,
    limit_bytes: float | None = None,
    total_bytes: float | None = None,
) -> tuple[float, float, float, str, tuple[int, int]]:
    """Read ``(budget_bytes, limit_bytes, total_bytes, backend, mesh_shape)``
    without triggering collectives or XLA compiles."""
    facts: Mapping = getattr(runtime, "facts", None) or {}
    mem_facts: Mapping = facts.get("device_memory") or {}
    run_mem: Mapping = {}
    try:
        from lxkit import memory as lx_mem
        run_mem = lx_mem.run() or {}
    except Exception:  # noqa: BLE001
        run_mem = {}

    b = float(
        budget_bytes
        if budget_bytes is not None
        else (run_mem.get("budget") or mem_facts.get("budget") or 0.0)
    )
    lim = float(
        limit_bytes
        if limit_bytes is not None
        else (run_mem.get("limit") or mem_facts.get("limit") or mem_facts.get("reservation") or b)
    )
    tot = float(
        total_bytes
        if total_bytes is not None
        else (run_mem.get("total") or mem_facts.get("total") or lim or b)
    )
    if b <= 0.0 and tot > 0.0:
        b = 0.8 * tot
    if lim <= 0.0 and b > 0.0:
        lim = b
    backend = str(facts.get("backend") or "CPU").upper()
    if backend == "GPU":
        kind = str(facts.get("device_kind") or "").upper()
        backend = "ROCM" if ("MI2" in kind or "MI3" in kind or "AMD" in kind) else "CUDA"
    raw_mesh = facts.get("mesh_shape")
    if raw_mesh is None and runtime is not None and getattr(runtime, "mesh", None) is not None:
        try:
            raw_mesh = tuple(int(v) for v in runtime.mesh.devices.shape)
        except Exception:  # noqa: BLE001
            raw_mesh = None
    if raw_mesh is not None and len(raw_mesh) >= 2:
        mesh_shape = (max(1, int(raw_mesh[0])), max(1, int(raw_mesh[1])))
    else:
        p = max(1, int(facts.get("n_devices") or facts.get("process_count") or 1))
        side = int(math.isqrt(p))
        mesh_shape = (side, p // side) if side * side == p else (p, 1)
    return b, lim, tot, backend, mesh_shape


def find_min_square_p(
    peak_for_p: Callable[[int], float],
    budget_bytes: float,
    *,
    current_p: int = 1,
    max_side: int = 64,
    allow_smaller: bool = False,
) -> int | None:
    """Smallest square processor count ``P = side^2 <= max_side^2`` whose peak fits ``budget_bytes``.

    When ``allow_smaller=True``, searches from ``P = 1`` so the user always sees
    the true minimum square GPU count for the deck (even when ``current_p`` fits).
    """
    if budget_bytes <= 0.0:
        return None
    for side in range(1, int(max_side) + 1):
        p = side * side
        if not allow_smaller and p <= current_p:
            continue
        try:
            if float(peak_for_p(p)) <= float(budget_bytes):
                return p
        except Exception:  # noqa: BLE001
            continue
    return None


def _short_stage(name: str) -> str:
    """Strip leading numeric step prefix ``'3. '`` for prose summaries."""
    parts = str(name).split(". ", 1)
    return parts[1] if len(parts) == 2 and parts[0].isdigit() else str(name)


def memory_plan_lines(plan: MemoryPlan, *, verbose: bool = False) -> list[str]:
    """Render ``MEMORY PLAN`` (7-13 lines default with per-stage peak table;
    full LA route table added when ``verbose=True``), strictly <= 92 cols."""
    px, py = max(1, int(plan.mesh_shape[0])), max(1, int(plan.mesh_shape[1]))
    ranks = px * py
    budget = float(plan.budget_bytes)
    limit = float(plan.limit_bytes)
    total = float(plan.total_bytes)
    ps = plan.peak_stage
    peak_name = _short_stage(ps.name)

    is_cpu_plan = str(plan.backend).upper() == "CPU"
    if budget > 0.0:
        pool_bits = []
        if limit > 0.0 and abs(limit - budget) >= 0.05 * GB:
            pool_bits.append(
                f"node share {fmt_gb(limit)}" if is_cpu_plan else f"pool {fmt_gb(limit)}"
            )
        if total > 0.0 and abs(total - max(limit, budget)) >= 0.05 * GB:
            pool_bits.append(
                f"node share {fmt_gb(total)}" if is_cpu_plan else f"card {fmt_gb(total)}"
            )
        pool_prefix = (", ".join(pool_bits) + "; ") if pool_bits else ""
        budget_tail = (
            f"{pool_prefix}{px}x{py} {plan.backend}, P={ranks}, linalg={plan.linalg}"
            + (f", tile={fmt_gb(plan.tile_bytes)}" if verbose else "")
        )
        pct = 100.0 * ps.peak_bytes / budget
        free_str = fmt_headroom_gb(budget - ps.peak_bytes)
        peak_val = (
            f"{fmt_gb(ps.peak_bytes)}/rank in {peak_name} "
            f"({pct:.0f}% of budget, {free_str} free)"
        )
        rows = [
            ("device budget", f"{fmt_gb(budget)}/rank ({budget_tail})"),
            ("estimated peak", peak_val),
        ]
        if plan.min_square_p is not None:
            s_min = int(math.isqrt(int(plan.min_square_p)))
            suffix = (f" (current P={ranks} over budget)"
                      if int(plan.min_square_p) > ranks else "")
            rows.append((
                "minimum ranks" if is_cpu_plan else "minimum GPUs",
                f"P >= {int(plan.min_square_p)} ({s_min}x{s_min}) at {fmt_gb(budget)}/rank{suffix}",
            ))
    else:
        rows = [
            ("device mesh", f"{px}x{py} {plan.backend}, P={ranks}, linalg={plan.linalg}"),
            ("estimated peak", f"{fmt_gb(ps.peak_bytes)}/rank in {peak_name}"),
        ]
    if plan.routes and not verbose:
        route_summary = "; ".join(
            f"{r.op.split(' ', 1)[0]}: {r.route}" for r in plan.routes
        )
        rows.append(("dense LA routes", route_summary))
    if plan.host_peak_bytes and plan.host_peak_bytes >= 0.5 * GB:
        rows.append(("host peak est.", f"{fmt_gb(plan.host_peak_bytes)}/rank"))
    if plan.scratch_disk_bytes and plan.scratch_disk_bytes >= 0.5 * GB:
        per_r = float(plan.scratch_disk_bytes) / max(1, ranks)
        rows.append((
            "scratch disk",
            f"~{fmt_gb(plan.scratch_disk_bytes)} total ({fmt_gb(per_r)}/rank, streamed chi0/W bank)",
        ))

    lines: list[str] = []
    col = 2 + blocks.LABEL
    for k, v in rows:
        wrapped = blocks.wrap_value(v, first_col=col)
        lines += blocks.kv_lines([(k, wrapped[0])]) + wrapped[1:]

    if plan.stages:
        lines.append("")
        stage_table = [
            (
                s.name[:24],
                fmt_gb(s.peak_bytes),
                f"{100.0 * s.peak_bytes / budget:.0f}%" if budget > 0 else "-",
                fmt_headroom_gb(budget - s.peak_bytes) if budget > 0 else "-",
                s.bottleneck[:34],
            )
            for s in plan.stages
        ]
        lines.extend(blocks.table_lines(
            ("Stage", "Est Peak", "% Budget", "Headroom", "Main Allocation"),
            stage_table,
            widths=(24, 9, 8, 10, 34),
            align="lrrrl",
        ))

    if not verbose:
        return lines

    if plan.routes:
        lines.append("")
        route_table = [
            (
                r.op[:21],
                r.shape[:16],
                fmt_gb(r.workspace_bytes),
                r.route[:16],
                r.reason[:23],
            )
            for r in plan.routes
        ]
        lines.extend(blocks.table_lines(
            ("Stage / Op", "Shape", "Worksp", "Route", "Reason"),
            route_table,
            widths=(21, 16, 9, 16, 23),
            align="llrll",
        ))
    return lines


def memory_plan_warning(plan: MemoryPlan) -> blocks.Message | None:
    """Upfront OOM / near-budget diagnostic emitted inside ``MEMORY PLAN``."""
    budget = float(plan.budget_bytes)
    limit = float(plan.limit_bytes) if plan.limit_bytes > 0 else budget
    if budget <= 0.0:
        return None
    ps = plan.peak_stage
    peak = float(ps.peak_bytes)
    stage = _short_stage(ps.name)
    pct = 100.0 * peak / budget
    ranks = max(1, int(plan.mesh_shape[0])) * max(1, int(plan.mesh_shape[1]))
    rec_p = plan.min_square_p
    if rec_p is not None and int(rec_p) <= ranks and peak >= 0.85 * budget:
        rec_p = (int(math.isqrt(ranks)) + 1) ** 2
    is_cpu_plan = str(plan.backend).upper() == "CPU"
    unit_noun = "ranks" if is_cpu_plan else "GPUs"
    p_hint = (
        f"run on at least P = {rec_p} {unit_noun}"
        if rec_p else f"increase {unit_noun} count (square mesh P)"
    )
    if limit > 0.0 and peak > limit:
        return blocks.Message(
            "WARNING",
            "estimated_memory_over_limit",
            f"estimated peak exceeds physical device memory limit ({pct:.0f}% of budget)",
            found=("estimated peak", f"{fmt_gb(peak)}/rank in {stage}"),
            needs=f"<= {fmt_gb(limit)}/rank device limit (budget {fmt_gb(budget)}/rank)",
            fix=f"{p_hint}, or reduce centroids / band window",
            stage="setup",
        )
    if peak > budget:
        return blocks.Message(
            "WARNING",
            "estimated_memory_over_budget",
            f"estimated peak reaches {pct:.0f}% of the per-device budget",
            found=("estimated peak", f"{fmt_gb(peak)}/rank in {stage}"),
            needs=f"<= {fmt_gb(budget)}/rank",
            fix=f"{p_hint}, or reduce centroids / band window",
            stage="setup",
        )
    if peak >= 0.85 * budget:
        return blocks.Message(
            "WARNING",
            "estimated_memory_near_budget",
            f"estimated peak reaches {pct:.0f}% of the per-device budget",
            found=("estimated peak", f"{fmt_gb(peak)}/rank in {stage} ({fmt_headroom_gb(budget - peak)} free)"),
            needs=f"< 85% of {fmt_gb(budget)}/rank for comfortable headroom",
            fix=f"{p_hint} if OOM occurs during execution",
            stage="setup",
        )
    return None


# ── Per-driver pure MemoryPlan builders ──────────────────────────────────────

def _gw_stages_and_routes(
    *,
    nk: int,
    nq_irr: int,
    nb_sigma: int,
    nb_chi: int,
    n_mu: int,
    nspinor: int,
    mesh_shape: tuple[int, int],
    budget_bytes: float,
    linalg: str,
    backend: str = "CUDA",
    ngkmax: int = 0,
    tile_bytes: float = DEFAULT_TILE_BYTES,
    force_distributed_qp: bool = False,
    compute_mode: str = "tangential",
    bispinor: bool = False,
    n_mu_t: int = 0,
    sys_dim: int = 3,
    n_parent: int | None = None,
    fft_grid: tuple[int, int, int] | None = None,
    kgrid: tuple[int, int, int] | None = None,
    trs_allowed: bool = True,
    n_pole: int = 0,
    persist_w0: bool = True,
    include_hartree: bool = False,
    self_consistent: bool | None = None,
    write_zeta_file: bool = True,
    restart: bool = False,
    for_min_p: bool = False,
) -> tuple[tuple[StageEstimate, ...], tuple[RouteEstimate, ...], float]:
    """Calibrated GWJAX per-stage memory estimator backed by ``gw.stage_inventory``."""
    import warnings as _warnings
    from gw import stage_inventory as inv
    from gw.screening import screening_host_staging_plan
    from gw.w_isdf import dyson_lu_workspace, dyson_q_chunk, dyson_room, dyson_route_prices
    from lxkit import memory as _lx_mem

    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    nk = max(1, int(nk))
    n_par = max(1, int(n_parent if n_parent is not None else nk))
    nq = max(1, int(nq_irr))
    nb_s = max(1, int(nb_sigma))
    nb_c = max(1, int(nb_chi))
    mu_raw = max(1, int(n_mu))
    ns = max(1, int(nspinor))
    mu_t = int(n_mu_t) if (bispinor and n_mu_t > 0) else (mu_raw if bispinor else 0)
    mu_eff = mu_raw + (3 * mu_t if bispinor else 0)
    budget = max(1.0, float(budget_bytes))
    tile = float(tile_bytes)
    layout = str(linalg).strip().lower()
    single_dist_thresh = _single_dist_bytes()
    mode = str(compute_mode or "tangential").strip().lower()
    is_tangential = mode in ("mpa", "tangential", "full_tangential")
    is_ppm = mode in ("gn_ppm", "hl_ppm")
    dim = int(sys_dim)
    c128 = 16.0
    q_per_rank = (nq + ranks - 1) // ranks
    ng = int(ngkmax) if int(ngkmax) > 0 else max(mu_raw * 4, 1)
    fft_ok = bool(fft_grid and len(fft_grid) == 3 and all(int(x) > 1 for x in fft_grid))
    kgrid_ok = bool(kgrid and len(kgrid) == 3 and all(int(x) > 0 for x in kgrid))
    fft_t = tuple(int(x) for x in fft_grid) if fft_ok else (1, 1, 1)
    kgrid_t = tuple(int(x) for x in kgrid) if kgrid_ok else (nk, 1, 1)

    deck = inv.Deck(
        nk=nk, n_parent=n_par, nq=nq, ns=ns, nb=nb_c, nb_qp=nb_s, ng=ng,
        fft=fft_t, nmu=mu_raw, kgrid=kgrid_t, trs=bool(trs_allowed), sys_dim=dim,
        n_pole=int(n_pole), compute_mode=mode, persist_w0=bool(persist_w0),
        write_zeta_file=bool(write_zeta_file),
    )
    u = inv._units(deck, ranks)
    mu = int(u["mu"])
    M, QM, F, PsiG, n2 = u["M"], u["QM"], u["F"], u["PsiG"], u["n2"]
    bisp_extra_f = (2.0 * c128 * n_par * int(u["nb"]) * max(ns, 2) * mu_t / ranks) if bispinor else 0.0
    bisp_extra_v = (6.0 * c128 * nq * mu_t * mu_t / ranks) if bispinor else 0.0
    ctx1, ctx2 = inv._platform_contexts(backend)
    is_cpu = str(backend or "CUDA").strip().upper() == "CPU"
    ctx1_pending = 0.0 if layout == "distributed" else ctx1
    tiles_mesh = (mu_raw % px == 0 and mu_raw % py == 0)

    # 1. Resident psi(n_parent) faces + bare V(q)
    s1_bytes = QM + F + bisp_extra_f + bisp_extra_v
    s1_scale = "O(1)"
    s1_tensor = (f"psi_4c(npar={n_par}) + V_4c(q)/P" if bispinor
                 else f"2*psi(npar={n_par},b,mu)/P + V(q)")

    # 2. Stage 1: ISDF load, zeta C, zeta factor B (eigh), mu-batch, 1-q V(q), Coulomb check
    # Unified coulomb_sqrt (eigh) route shared between Stage 2 zeta B and the LA route table.
    single_eigh_ws = float(5.5 * n2)
    coul_local_ws = float(max(1, q_per_rank) * 5.5 * n2)
    fac_core_loc = F + 2.0 * QM + coul_local_ws
    cpu_eigh_pool = (2.5 * M) if is_cpu else 0.0
    fac_core_dist_res = F + ((nq + 5) * M if nq > 1 else 7.0 * M) + ctx1_pending + cpu_eigh_pool
    fac_dist_1q_host = (not is_cpu) and (nq > 1) and (fac_core_dist_res > budget)
    fac_core_dist = (
        (F + 6.0 * M + ctx1_pending) if fac_dist_1q_host else fac_core_dist_res
    )
    if layout == "distributed":
        coul_local_ok = False
        coul_reason = "linalg=distributed"
    elif layout == "local":
        coul_local_ok = True
        coul_reason = "linalg=local"
    else:
        coul_local_ok = (
            tiles_mesh
            and fac_core_loc <= budget
            and not (nq < ranks and single_eigh_ws > single_dist_thresh)
        )
        if coul_local_ok:
            coul_reason = f"fits budget (<= {fmt_gb(budget)})"
        elif not tiles_mesh:
            coul_reason = "mu not divisible by mesh"
        elif nq < ranks and single_eigh_ws > single_dist_thresh:
            coul_reason = "nq < P, ws > 3 GiB"
        else:
            coul_reason = f"ws {fmt_gb(coul_local_ws)} > budget"
    coul_route = "local-batch" if coul_local_ok else "distributed-face"
    coul_ws_shown = coul_local_ws if coul_local_ok else max(0.0, fac_core_dist - F)

    host_extra = 0.0
    if restart:
        s2_bytes = QM + F + bisp_extra_f + bisp_extra_v
        s2_scale = "O(1)"
        s2_tensor = "restart V(q) + psi(mu) load"
    else:
        if fft_ok:
            z_plan = inv.zeta_plan(deck, ranks, budget=budget, platform=backend, mesh_shape=(px, py))
            psi_dev = (
                PsiG if z_plan.source == "resident"
                else (float(z_plan.breakdown.get("conj ψ(G) slice (device_passes)", 0.0))
                      if z_plan.source == "device_passes" else 0.0)
            )
            mb_base = float(z_plan.min_config_bytes if for_min_p else z_plan.hwm_bytes)
            if is_cpu and z_plan.placement == "host":
                mubatch_b = mb_base + float(z_plan.store_bytes)
            else:
                mubatch_b = mb_base
            b_host_b = float(getattr(z_plan, "b_host_bytes", 0.0))
            if not is_cpu:
                z_stage_host = (
                    (float(z_plan.store_bytes) if z_plan.placement == "host" else 0.0)
                    + float(z_plan.psi_host_bytes)
                    + b_host_b
                )
                host_extra = max(host_extra, z_stage_host)
            b_host_note = ", B host" if getattr(z_plan, "b_host_staged", False) else ""
            if z_plan.source == "resident":
                mb_lbl = f"zeta mu-batch (route G{b_host_note})"
            elif z_plan.source == "host":
                mb_lbl = (
                    f"zeta mu-batch (host psi{b_host_note})"
                    if b_host_note else "zeta mu-batch (host psi stream)"
                )
            else:
                mb_lbl = (
                    f"zeta mu-batch ({z_plan.n_r_passes}-pass{b_host_note})"
                    if b_host_note else f"zeta mu-batch ({z_plan.n_r_passes}-pass stream)"
                )
        else:
            z_plan = None
            psi_dev = PsiG
            mubatch_b = PsiG + F + 2.0 * tile
            mb_lbl = "zeta mu-batch (route G)"

        load_b = psi_dev + F + min(3.0 * PsiG, 2.0 * tile)
        load_lbl = (
            "ISDF psi(G) load (host stream)" if psi_dev == 0.0
            else "ISDF psi(G) load (chunked)"
        )
        cct_ws = min((nk + n_par) * (ns ** 2) * M + F, max(4.0 * tile, 2.0 * M))
        cct_core = F + QM + cct_ws
        cct_spill = (not is_cpu) and (psi_dev > 0.0) and ((psi_dev + cct_core) > 0.75 * budget)
        cct_b = cct_core if cct_spill else (psi_dev + cct_core)
        if coul_local_ok:
            fac_spill = (not is_cpu) and (psi_dev > 0.0) and ((psi_dev + fac_core_loc) > 0.75 * budget)
            factor_b = fac_core_loc if fac_spill else (psi_dev + fac_core_loc)
            factor_scale = "O(P)" if (ranks > 1 and nq <= ranks) else "O(1)"
            factor_lbl = "zeta B eigh (local 5.5*n2)"
        else:
            fac_spill = (not is_cpu) and (psi_dev > 0.0) and ((psi_dev + fac_core_dist) > 0.75 * budget)
            factor_b = fac_core_dist if fac_spill else (psi_dev + fac_core_dist)
            factor_scale = "O(1)"
            factor_lbl = (
                "zeta B eigh (1-q host face)" if fac_dist_1q_host
                else "zeta B eigh (dist 1-q)"
            )
            if fac_dist_1q_host:
                host_extra = max(host_extra, QM)
        if not is_cpu:
            b_will_host = bool(
                fac_dist_1q_host
                or (z_plan is not None and getattr(z_plan, "b_host_staged", False))
            )
            psi_during_fac = (
                float(z_plan.psi_host_bytes)
                if (z_plan is not None and z_plan.source == "host")
                else (psi_dev if fac_spill else 0.0)
            )
            t3_z_live = (
                float(z_plan.store_bytes)
                if (z_plan is not None and z_plan.source == "host_passes" and z_plan.placement == "host")
                else 0.0
            )
            if cct_spill:
                host_extra = max(host_extra, psi_dev)
            if b_will_host:
                host_extra = max(host_extra, psi_during_fac + QM + t3_z_live)
            elif fac_spill:
                host_extra = max(host_extra, psi_dev)

        vq_base, vq_1q_host = inv.vq_1q_route(deck, ranks, budget=budget, platform=backend, mesh_shape=(px, py))
        vq_b = vq_base + bisp_extra_v
        if vq_1q_host:
            host_extra = max(
                host_extra,
                QM + (float(z_plan.store_bytes)
                      if (z_plan is not None and z_plan.placement == "host") else 0.0),
            )
        vq_lbl = "1-q V(q) face GEMM (B host)" if vq_1q_host else "1-q V(q) face GEMM (B+V+M)"
        val_w = inv.validation_width(deck, ranks, budget=budget)
        val_b = QM + F + inv.VALIDATION_PER_Q * val_w * M
        s2_bytes, s2_scale, s2_tensor = max(
            (
                (load_b, "O(1)", load_lbl),
                (cct_b, "O(1)", "zeta C_q column-tiled"),
                (factor_b, factor_scale, factor_lbl),
                (mubatch_b, "O(1)", mb_lbl),
                (vq_b, "O(1)", vq_lbl),
                (val_b, "O(1)", f"Coulomb check ({val_w}q x {inv.VALIDATION_PER_Q}M)"),
            ),
            key=lambda row: row[0],
        )

    room = max(0.0, budget - s1_bytes)
    stages: list[StageEstimate] = [
        StageEstimate("1. Resident psi & V(q)", s1_bytes, s1_scale, s1_tensor),
        StageEstimate("2. ISDF zeta & V(q)", s2_bytes, s2_scale, s2_tensor),
    ]
    routes: list[RouteEstimate] = []
    scr_host_staged = False
    scr_plan = None

    if mode != "x_only":
        routes.append(RouteEstimate(
            "coulomb_sqrt (eigh)", f"({nq},{mu},{mu})", coul_ws_shown, coul_route, coul_reason
        ))
        # 3. Screening chi0 & W (chi0 axis/face + IBZ acc0 + W Dyson + q-chunk persist_w0)
        dyson_contexts = ctx1_pending + ctx2
        # Wave 23 cross-role spill keeps V_q + chi0 + F live during Dyson (not 3*QM).
        alloc_room_est = max(0.0, budget - 2.0 * QM - F)
        qc = dyson_q_chunk(mu, nq, ranks, budget, contexts=dyson_contexts,
                           allocator_room=alloc_room_est)
        def _query_lu_ws(tier: int):
            if ranks <= 1:
                return _lx_mem.Term(source="one rank")
            qc_t = qc if tier == 0 else 1
            ar_t = (alloc_room_est if tier == 0
                    else max(0.0, budget - (QM if tier == 1 else 0.0) - F))
            try:
                d_rm = dyson_room(mu, nq, ranks, budget, dyson_contexts, ar_t,
                                  q_chunk=qc_t, host_staged_tier=tier)
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore", RuntimeWarning)
                    return dyson_lu_workspace(mu, px, py, platform=backend, room=d_rm)
            except ValueError:
                return None
            except RuntimeError:
                return _lx_mem.Term(source="preflight: outside calibrated vendor range")

        lu_ws = _query_lu_ws(0)
        lu_ws_t1 = _query_lu_ws(1)
        lu_ws_t2 = _query_lu_ws(2)
        lu_ws_bytes = float(lu_ws.at(ranks)) if lu_ws is not None else 0.0
        lu_ws_t1_bytes = float(lu_ws_t1.at(ranks)) if lu_ws_t1 is not None else None
        lu_ws_t2_bytes = float(lu_ws_t2.at(ranks)) if lu_ws_t2 is not None else None
        scr_plan = screening_host_staging_plan(
            n_mu=mu, n_q=nq, ranks=ranks, F_bytes=F, budget_bytes=budget,
            platform=backend, mode=mode, trs_allowed=bool(trs_allowed),
            persist_w0=bool(persist_w0), contexts_bytes=dyson_contexts,
            lu_ws_res_bytes=lu_ws_bytes, lu_ws_t1_bytes=lu_ws_t1_bytes,
            lu_ws_t2_bytes=lu_ws_t2_bytes, qc_res=qc,
            host_budget_bytes=(None if is_cpu else inv.HOST_SHARE),
        )
        scr_host_staged = (scr_plan.mode == "host_staged")
        if scr_host_staged and not is_cpu:
            host_extra = max(host_extra, float(scr_plan.host_bytes))

        chi = inv.chi0_route(deck, ranks, budget=budget, tile_bytes=int(tile),
                             mesh_shape=(px, py), v_on_host=scr_host_staged)
        chi_b = float(chi["residents"] + chi["xla"])
        chi_scale = "O(sqrt(P))" if (chi["layout"] == "axis" and ranks > 1) else "O(1)"
        chi_lbl = (
            f"chi0 {chi['layout']} + acc0({nq}M, V host)" if scr_host_staged
            else f"chi0 {chi['layout']} banks + acc0({nq}M)"
        )
        w_slice_b = (QM + F) if scr_host_staged else (2.0 * QM + F)

        loc_p, dist_p = dyson_route_prices(
            mu, nq, ranks, _lx_mem.Term(dyson_contexts, source="contexts"), lu_ws, q_chunk=qc)
        beside_b = F + bisp_extra_v
        dyson_local_total = float(loc_p.bytes()) + beside_b
        dyson_dist_total = float(dist_p.bytes()) + beside_b if lu_ws is not None else dyson_local_total
        dyson_local_ws = max(0.0, dyson_local_total - s1_bytes)
        dyson_local_ok = (
            layout != "distributed"
            and (layout == "local" or tiles_mesh)
            and dyson_local_ws <= room
            and not (nq < ranks and single_eigh_ws > single_dist_thresh and layout != "local")
        )
        staged_lu_ok = (lu_ws_t1 is not None) if scr_plan.dyson_tier == 1 else (lu_ws_t2 is not None)
        if scr_host_staged and (not dyson_local_ok) and staged_lu_ok:
            w_dyson_b = (
                float(scr_plan.dyson_t1_bytes if scr_plan.dyson_tier == 1 else scr_plan.dyson_t2_bytes)
                + bisp_extra_v
            )
            w_dyson_scale = "O(1)"
            w_dyson_lbl = f"1-q host Dyson T{scr_plan.dyson_tier} + LU+ctx"
            dyson_route = "distributed-face"
            dyson_reason = f"host-staged T{scr_plan.dyson_tier} (1-q)"
        elif dyson_local_ok or lu_ws is None:
            w_dyson_b = dyson_local_total
            w_dyson_scale = "O(P)" if (ranks > 1 and nq <= ranks) else "O(1)"
            w_dyson_lbl = "local Dyson 1-round (5*n2+3QM)"
            dyson_route = "local-batch"
            dyson_reason = (f"fits room (<= {fmt_gb(room)})" if dyson_local_ok
                            else f"no dist LU; ws {fmt_gb(dyson_local_ws)} > room")
        else:
            w_dyson_b = dyson_dist_total
            w_dyson_scale = "O(1)"
            w_dyson_lbl = f"dist Dyson qc={qc}/{nq} + LU+ctx"
            dyson_route = "distributed-face"
            dyson_reason = ("linalg=distributed" if layout == "distributed"
                            else f"ws {fmt_gb(dyson_local_ws)} > room"
                            if dyson_local_ws > room else "nq < P, ws > 3 GiB")
        slab_cap = float(256 << 20)
        persist_stage = min(QM, max(M, slab_cap)) + min(QM, slab_cap)
        if persist_w0:
            if scr_host_staged:
                persist_b = M + F + persist_stage + bisp_extra_v
                persist_lbl = "persist_w0 (1-q host stream)"
            else:
                persist_b = QM + (2 if is_ppm else 1) * QM + F + persist_stage + bisp_extra_v
                persist_lbl = "persist_w0 (V+W+F+q_chunk)"
        else:
            persist_b = 0.0
            persist_lbl = "persist_w0"
        s3_bytes, s3_scale, s3_tensor = max(
            (
                (chi_b, chi_scale, chi_lbl),
                (w_slice_b, "O(1)", f"acc0 [{nq},mu,mu]/P (IBZ)"),
                (w_dyson_b, w_dyson_scale, w_dyson_lbl),
                (persist_b, "O(1)", persist_lbl),
            ),
            key=lambda row: row[0],
        )
        stages.append(StageEstimate("3. Screening chi0 & W", s3_bytes, s3_scale, s3_tensor))
        routes.append(RouteEstimate(
            "sample_dyson (LU)", f"({nq},{mu_eff},{mu_eff})", dyson_local_ws, dyson_route, dyson_reason
        ))

        # 4. Pole fit (only tangential / MPA)
        if is_tangential:
            r_est = mu if mu <= 256 else min(mu, max(64, (mu // 4 // max(px, py)) * max(px, py)))
            r_est = max(1, r_est)
            ritz_local_ws = float(q_per_rank * (10 * r_est * r_est + 4 * mu * r_est) * c128 + (32 << 20))
            ritz_face_ws = float(nq * (4 * r_est * r_est + 2 * mu * r_est) * c128) / ranks + (32 << 20)
            ritz_local_ok = (
                (layout == "local" or tiles_mesh)
                and ritz_local_ws <= room
                and not (nq < ranks and (8 * c128 * r_est * r_est) > single_dist_thresh and layout != "local")
            )
            if ritz_local_ok:
                s4_bytes = s1_bytes + ritz_local_ws
                s4_tensor = f"local Gram/Ritz [{q_per_rank},R,R]"
                ritz_route = "local-batch"
                ritz_reason = "fits room (1 a2a in/out)"
            else:
                s4_bytes = s1_bytes + ritz_face_ws
                s4_tensor = "face Gram/Ritz [q,R/Px,R/Py]"
                ritz_route = "distributed-face"
                ritz_reason = f"ws {fmt_gb(ritz_local_ws)} > room"
            stages.append(StageEstimate("4. Pole fit W(q,omega)", s4_bytes, "O(1)", s4_tensor))
            routes.append(RouteEstimate(
                "gram_reduction (Ritz)", f"({nq},{r_est},{r_est})", ritz_local_ws, ritz_route, ritz_reason
            ))

    # 5. Self-energy Sigma (one-shot releases V_q after fit_ppm; tau_sweep picks axis vs face,
    # and auto-slabs host poles into K slabs on accelerators if face still exceeds budget).
    sigma_idx = len(stages) + 1
    is_static_sigma = mode in ("x_only", "cohsex")
    if kgrid_ok and fft_ok:
        sig_pass_axis = inv._sigma_new(
            deck, ranks, static=is_static_sigma, sum_layout="axis",
            platform=backend, mesh_shape=(px, py))
        sig_pass_face = inv._sigma_new(
            deck, ranks, static=is_static_sigma, sum_layout="face",
            platform=backend, mesh_shape=(px, py))
        sig_pass_ex_face = inv._sigma_new(
            deck, ranks, static=True, sum_layout="face",
            platform=backend, mesh_shape=(px, py))
    else:
        sig_pass_face = min(tile, c128 * n_par * nb_s * mu * ns / ranks) + c128 * nk * nb_s * nb_s / ranks
        sig_pass_axis = (px + py) / 2.0 * F + sig_pass_face
        sig_pass_ex_face = sig_pass_face
    keep_v = bool(include_hartree) if self_consistent is None else bool(self_consistent)
    v_kept = QM if keep_v else 0.0
    pole_store = 0.0
    pole_host = 0.0
    if mode == "x_only":
        tau_res = QM + F + bisp_extra_f + bisp_extra_v
        fit_b = 0.0
        fit_lbl = ""
    elif mode == "cohsex":
        tau_res = 2.0 * QM + F + bisp_extra_f + bisp_extra_v
        fit_b = 0.0
        fit_lbl = ""
    elif is_ppm:
        if scr_host_staged:
            # Wave 24C fused 1-q host-staged GN-PPM fit: 0.75*QM tail mask / 1-q invalid static COHSEX.
            fit_b = max(0.75 * QM + F, 1.0 * QM + F + sig_pass_ex_face) + bisp_extra_f + bisp_extra_v
            fit_lbl = "GN-PPM fit (1-q host-staged)"
        else:
            # Wave 23 in-place donated 1-q GN-PPM fit.
            fit_base = max(3.0 * QM + F, (2.5625 if trs_allowed else 3.5625) * QM + F + 2.0 * M)
            fit_b = fit_base + (QM if keep_v else 0.0) + bisp_extra_f + bisp_extra_v
            fit_lbl = "GN-PPM fit (Wc pair, V freed)"
        # Broken-TRS allocates B_branch = B +/- B_odd alongside Omega, B, B_odd (3.5*QM device;
        # only 2.5*QM stored on host since B_branch is materialized on device per branch).
        pole_store = (1.5 if trs_allowed else 3.5) * QM
        pole_host = (1.5 if trs_allowed else 2.5) * QM
        tau_res = v_kept + pole_store + F + bisp_extra_f + bisp_extra_v
    else:
        fit_b = 0.0
        fit_lbl = ""
        if int(n_pole) > 0 and mode != "mpa":
            tan = inv._tangential_route(deck, ranks, budget=max(1.0, budget - (v_kept + QM + F)))
            row_win = tan["row_window"]
            w_pair = 2.0 * c128 * nq * row_win * (mu // py) if row_win is not None else 2.0 * QM
            tan_ws = (tan["workspace"] + w_pair) if row_win is not None else tan["workspace"]
            tau_res = v_kept + QM + F + tan["resident"] + bisp_extra_f + bisp_extra_v
            sig_pass_face = max(sig_pass_face, tan_ws)
            sig_pass_axis = max(sig_pass_axis, tan_ws)
        else:
            tau_res = v_kept + 2.0 * QM + F + bisp_extra_f + bisp_extra_v

    # sigma_pass_bytes already includes sum-band banks for axis (0 for face) + projection faces.
    if (tau_res + sig_pass_axis) <= budget:
        sig_layout = "axis"
        sig_scale = "O(sqrt(P))" if ranks > 1 else "O(1)"
        tau_sweep_b = tau_res + sig_pass_axis
        sig_lbl = ("rho_x + V_q tile (TILE cap)" if mode == "x_only"
                   else "Sigma axis banks + tau sweep")
    elif (not is_cpu) and is_ppm and pole_store > 0.0 and (tau_res + sig_pass_face) > budget:
        # Wave 24C automatic K-slab host-staged pole_store (1x PCIe across all tau nodes).
        base_no_poles = tau_res - pole_store
        avail_poles = max(1.0, budget - base_no_poles - sig_pass_face)
        k_slabs = max(2, int(math.ceil(pole_store / avail_poles)))
        sig_layout = "face"
        sig_scale = "O(1)"
        tau_sweep_b = base_no_poles + pole_store / float(k_slabs) + sig_pass_face
        sig_lbl = f"Sigma face + {k_slabs}-slab host poles"
        host_extra = max(host_extra, pole_host)
    else:
        sig_layout = "face"
        sig_scale = "O(1)"
        tau_sweep_b = tau_res + sig_pass_face
        sig_lbl = ("rho_x + V_q tile (TILE cap)" if mode == "x_only"
                   else "Sigma face (borrowed) + tau sweep")

    sig_cands = [(tau_sweep_b, sig_scale, sig_lbl)]
    if fit_b > 0.0:
        sig_cands.append((fit_b, "O(1)", fit_lbl))
    if include_hartree and fft_ok:
        from gw.qsgw_density import DENSITY_BOX_COPIES, density_band_chunk
        from runtime.tiles import tile_units
        n_r = int(fft_t[0] * fft_t[1] * fft_t[2])
        nb_h = inv._pad(nb_s, ranks)
        nb_loc = nb_h // ranks
        sphere = c128 * n_par * nb_h * ns * ng / ranks
        d_chunk = density_band_chunk(n_loc=nb_loc, k_tile=1, ns=ns, n_grid=n_r)
        density_b = DENSITY_BOX_COPIES * c128 * d_chunk * ns * n_r
        per_band = 4.0 * c128 * ns * n_r
        sw_chunk = -(-nb_loc // -(-nb_loc // tile_units(per_band, nb_loc)))
        sweep_b = 4.0 * c128 * nb_loc * ns * inv._pad(ng, ranks) + 2.0 * c128 * nb_h * nb_h + per_band * sw_chunk
        if scr_host_staged:
            hartree_base = F + bisp_extra_f + bisp_extra_v
        elif is_cpu:
            # On CPU, Hartree runs before fit_ppm while V_q + W roles remain in shared RAM.
            hartree_base = (
                QM + (2.0 * QM if is_ppm else (QM if mode != "x_only" else 0.0))
                + F + bisp_extra_f + bisp_extra_v
            )
        else:
            # Wave 23 spills idle W_by_role across Hartree on accelerators.
            hartree_base = QM + F + bisp_extra_f + bisp_extra_v
        sig_cands.append((hartree_base + sphere + max(density_b, sweep_b), "O(1)", "Sigma Hartree (sphere+box)"))

    s5_bytes, s5_scale, s5_tensor = max(sig_cands, key=lambda row: row[0])
    sigma_label = (
        f"{sigma_idx}. Bare exchange Sigma_x" if mode == "x_only"
        else f"{sigma_idx}. Static COHSEX Sigma" if mode == "cohsex"
        else f"{sigma_idx}. Self-energy Sigma"
    )
    stages.append(StageEstimate(sigma_label, s5_bytes, s5_scale, s5_tensor))

    # 6. QP Hamiltonian diagonalization (matches sc_iteration._SMALL_REPLICATED_QP_MAX_BYTES = 32 MiB)
    qp_idx = len(stages) + 1
    qp_stack_bytes = 1.0 * c128 * nk * nb_s * nb_s
    qp_rep_ws = 3.0 * qp_stack_bytes
    qp_small_host = (nb_s <= 128 and qp_stack_bytes <= float(32 << 20) and not force_distributed_qp)
    if qp_small_host:
        s6_bytes = qp_rep_ws
        s6_scale = "O(1)"
        s6_tensor = f"replicated H_QP [{nk},{nb_s},{nb_s}] (host)"
        qp_route = "replicated"
        qp_reason = "nb <= 128 host LAPACK"
    else:
        s6_bytes = qp_rep_ws / ranks
        s6_scale = "O(1)"
        s6_tensor = f"face H_QP [{nk},{nb_s}/Px,{nb_s}/Py]"
        qp_route = "distributed-face"
        qp_reason = ("forced distributed eigh" if force_distributed_qp
                     else f"nb={nb_s} > 128 distributed")
    stages.append(StageEstimate(f"{qp_idx}. QP Hamiltonian", s6_bytes, s6_scale, s6_tensor))
    routes.append(RouteEstimate(
        "qp_bands (eigh)", f"({nk},{nb_s},{nb_s})",
        qp_rep_ws if qp_small_host else s6_bytes, qp_route, qp_reason,
    ))
    return tuple(stages), tuple(routes), host_extra


def build_gw_memory_plan(
    *,
    nk: int,
    nq_irr: int,
    nb_sigma: int,
    nb_chi: int,
    n_mu: int,
    nspinor: int,
    mesh_shape: tuple[int, int],
    budget_bytes: float,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    linalg: str = "auto",
    backend: str = "CUDA",
    ngkmax: int = 0,
    tile_bytes: float | None = None,
    force_distributed_qp: bool = False,
    compute_mode: str = "tangential",
    bispinor: bool = False,
    n_mu_t: int = 0,
    sys_dim: int = 3,
    n_parent: int | None = None,
    streamed_bank_samples: int = 0,
    fft_grid: tuple[int, int, int] | None = None,
    kgrid: tuple[int, int, int] | None = None,
    trs_allowed: bool = True,
    n_pole: int = 0,
    persist_w0: bool = True,
    include_hartree: bool = False,
    self_consistent: bool | None = None,
    write_zeta_file: bool = True,
    restart: bool = False,
) -> MemoryPlan:
    """Build the universal GWJAX :class:`MemoryPlan`."""
    tile = _tile_bytes_default() if tile_bytes is None else float(tile_bytes)
    common_kw = dict(
        nk=nk, nq_irr=nq_irr, nb_sigma=nb_sigma, nb_chi=nb_chi, n_mu=n_mu,
        nspinor=nspinor, budget_bytes=budget_bytes, linalg=linalg, backend=backend,
        ngkmax=ngkmax, tile_bytes=tile, force_distributed_qp=force_distributed_qp,
        compute_mode=compute_mode, bispinor=bispinor, n_mu_t=n_mu_t,
        sys_dim=sys_dim, n_parent=n_parent, fft_grid=fft_grid, kgrid=kgrid,
        trs_allowed=trs_allowed, n_pole=n_pole, persist_w0=persist_w0,
        include_hartree=include_hartree, self_consistent=self_consistent,
        write_zeta_file=write_zeta_file, restart=restart,
    )
    stages, routes, host_extra = _gw_stages_and_routes(mesh_shape=mesh_shape, **common_kw)
    ranks = max(1, int(mesh_shape[0])) * max(1, int(mesh_shape[1]))
    scratch_disk = None
    if int(streamed_bank_samples) > 0:
        mu_d = max(1, int(n_mu))
        n_rows = max(1, int(nq_irr)) * (4 if bispinor else 1)
        scratch_disk = float(2 * int(streamed_bank_samples) * n_rows * 16 * mu_d * mu_d)
    min_p = None
    if budget_bytes > 0.0:
        def _peak_p(p: int) -> float:
            side = int(math.isqrt(p))
            st, _, _ = _gw_stages_and_routes(mesh_shape=(side, side), for_min_p=True, **common_kw)
            return max((s.peak_bytes for s in st), default=0.0)
        min_p = find_min_square_p(_peak_p, budget_bytes, current_p=ranks, allow_smaller=True)
    is_cpu_plan = str(backend).upper() == "CPU"
    host_peak = None if is_cpu_plan else (host_extra if host_extra >= 0.5 * GB else None)
    return MemoryPlan(
        driver="gw",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))),
        backend=str(backend).upper(),
        linalg=str(linalg),
        stages=stages,
        routes=routes,
        min_square_p=min_p,
        host_peak_bytes=host_peak,
        scratch_disk_bytes=scratch_disk,
        tile_bytes=tile,
    )


def build_htransform_memory_plan(
    *,
    nk_coarse: int,
    nb_fit: int,
    nspinor: int,
    n_nodes: int,
    nk_target: int,
    fft_points: int,
    n_mu_out: int = 0,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    backend: str = "CPU",
    linalg: str = "auto",
) -> MemoryPlan:
    """Build the universal ``htransform`` :class:`MemoryPlan`."""
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    nk_c = max(1, int(nk_coarse))
    nbf = max(1, int(nb_fit))
    ns = max(1, int(nspinor))
    m_pts = max(1, int(n_nodes))
    r_gal = m_pts * ns
    nk_t = max(1, int(nk_target))
    nr = max(1, int(fft_points))
    tile = _tile_bytes_default()

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        side = max(1, int(math.isqrt(p)))
        # 1. Galerkin basis fit: sampled psi(nk_c, nbf, r_gal)/P + Gram + FFT tiles
        s_gal = (
            c128 * nk_c * nbf * r_gal / p
            + 4.0 * c128 * r_gal * r_gal / p
            + min(tile, c128 * nr * ns * 2.0)
        )
        # 2. f(H)_R construction + dense k-point evaluation (f(H)_R [nk_c, R, R]/P + eigh ws)
        fh_bytes = c128 * nk_c * r_gal * r_gal / p
        eval_ws = min(4.0 * tile, 8.0 * c128 * r_gal * r_gal / max(1, side))
        s_eval = fh_bytes + eval_ws
        out = [
            StageEstimate("1. Galerkin basis", s_gal, "O(1)", "Galerkin psi + Gram [R,R]/P"),
            StageEstimate("2. f(H)_R & k-eval", s_eval, "O(1)", f"f(H)_R [{nk_c},{r_gal},{r_gal}]/P + eigh"),
        ]
        if n_mu_out > 0:
            s_fine = c128 * nk_t * nbf * int(n_mu_out) * ns / p
            out.append(StageEstimate("3. Fine-grid export", s_fine, "O(1)", "psi_fine(k',b,mu)/P"))
        return tuple(out)

    stages = _stages_for_p(ranks)
    peak = max((s.peak_bytes for s in stages), default=0.0)
    min_p = (find_min_square_p(lambda p: max(s.peak_bytes for s in _stages_for_p(p)),
                               budget_bytes, current_p=ranks)
             if budget_bytes > 0.0 and peak >= 0.85 * budget_bytes else None)
    return MemoryPlan(
        driver="htransform",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(px, py),
        backend=str(backend).upper(),
        linalg=str(linalg),
        stages=stages,
        min_square_p=min_p,
        tile_bytes=tile,
    )


def build_bse_memory_plan(
    *,
    nk_bse: int,
    n_val: int,
    n_cond: int,
    n_mu: int,
    nspinor: int,
    tda: bool = True,
    n_roots: int = 10,
    max_subspace: int = 60,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    backend: str = "CPU",
    linalg: str = "auto",
    include_w: bool = True,
    densified: bool = False,
    nk_coarse: int | None = None,
) -> MemoryPlan:
    """Build the universal ``bse_jax`` :class:`MemoryPlan`."""
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    nk = max(1, int(nk_bse))
    nv = max(1, int(n_val))
    nc = max(1, int(n_cond))
    mu = max(1, int(n_mu))
    ns = max(1, int(nspinor))
    n_tr = nk * nv * nc * (1 if tda else 2)
    m_max = max(int(max_subspace), 2 * int(n_roots))
    tile = _tile_bytes_default()
    hoist_m_limit = float(256 << 20)
    is_densified = bool(densified) or (nk_coarse is not None and int(nk_coarse) < nk)
    nk_co = max(1, int(nk_coarse)) if (nk_coarse is not None and int(nk_coarse) > 0) else 0

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        side = max(1, int(math.isqrt(p)))
        # 1. Load + W_q -> W_R peak:
        #    - Non-densified: W_q (2*w_r) + complex IFFT temp (2*w_r) + W_R (1*w_r) = 5*w_r
        #      (calibrated on MoS2 8x8: 51.1 GB vs measured 50.92 GB).
        #    - Densified (kgrid_fine): direct float64 W_R_fine (1*w_r) + coarse W_q (2*w_r_co)
        #      + bounded scan tile (<= TILE_BYTES).
        #    Plus V_q0, _W_q0_for_precond, TDA (1/sqrt(P)) or full-BSE (2/sqrt(P)) psi legs,
        #    and hoisted M (<= 256 MiB/rank or non-TDA) vs factorized TDA exchange slices.
        w_r = (8.0 * nk * mu * mu / p) if include_w else 0.0
        w_r_co = (8.0 * nk_co * mu * mu / p) if (include_w and is_densified and nk_co > 0) else 0.0
        v_0 = c128 * mu * mu / p
        w_q0 = ((8.0 if is_densified else c128) * mu * mu / p) if include_w else 0.0
        psi_legs = c128 * nk * (nv + nc) * ns * mu * ((1.0 if tda else 2.0) / side)
        m_full = c128 * nk * nv * nc * mu / p
        factorized = bool(tda) and (m_full > hoist_m_limit)
        m_or_slices = (2.0 * c128 * nk * (nv + nc) * ns * mu / p) if factorized else m_full
        if is_densified:
            w_load_peak = w_r + 2.0 * w_r_co + (min(tile, 2.0 * w_r) if include_w else 0.0)
        else:
            w_load_peak = 5.0 * w_r
        s_load = w_load_peak + v_0 + w_q0 + psi_legs + m_or_slices
        # 2. Davidson solve + tiled exact_diag transient (~0.5 GB hoisted, ~3.5 GB factorized).
        dav_basis = 2.0 * m_max * c128 * n_tr / p
        w_blk = min(tile, 2.0 * w_r) if include_w else 0.0
        diag_ws = (
            min(3.5e9, v_0 + 2.0 * psi_legs + 3.0 * float(128 << 20))
            if factorized else min(0.5e9, 4.0 * m_full)
        )
        s_solve = w_r + w_q0 + v_0 + psi_legs + m_or_slices + max(diag_ws, dav_basis + w_blk)
        if is_densified:
            load_lbl = (
                ("W_R(f64) + V_q0 + factorized psi" if include_w else "V_q0 + factorized psi")
                if factorized else
                ("W_R(f64) densify + M + psi_vc" if include_w else "V_q0 + M + psi_vc")
            )
            load_name = "1. Inputs & W_densify"
        else:
            load_lbl = (
                ("W_q->W_R IFFT + V_q0 + factorized psi" if include_w else "V_q0 + factorized psi")
                if factorized else
                ("W_q->W_R IFFT + M + psi_vc" if include_w else "V_q0 + M + psi_vc")
            )
            load_name = "1. Inputs & W_ifft"
        solve_lbl = (
            f"W_R + exact_diag + Dav ({m_max} vecs)" if include_w
            else f"V_q0 + exact_diag + Dav ({m_max} vecs)"
        )
        return (
            StageEstimate(load_name, s_load,
                          "O(sqrt(P))" if p > 1 and psi_legs > max(w_r, v_0) else "O(1)",
                          load_lbl),
            StageEstimate("2. Davidson solve", s_solve, "O(1)", solve_lbl),
        )

    stages = _stages_for_p(ranks)
    min_p = (find_min_square_p(lambda p: max(s.peak_bytes for s in _stages_for_p(p)),
                               budget_bytes, current_p=ranks, allow_smaller=True)
             if budget_bytes > 0.0 else None)
    return MemoryPlan(
        driver="bse",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(px, py),
        backend=str(backend).upper(),
        linalg=str(linalg),
        stages=stages,
        min_square_p=min_p,
        tile_bytes=tile,
    )


def build_exciton_bands_memory_plan(
    *,
    nk_bse: int,
    nk_coarse: int,
    n_val: int,
    n_cond: int,
    n_mu: int,
    nspinor: int,
    n_q_path: int,
    n_q_cert: int = 0,
    vq_mode: str = "interp",
    tda: bool = True,
    n_roots: int = 10,
    max_subspace: int = 60,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    backend: str = "CPU",
    linalg: str = "auto",
) -> MemoryPlan:
    """Build the universal ``exciton_bands`` :class:`MemoryPlan`."""
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    nk = max(1, int(nk_bse))
    nk_co = max(1, int(nk_coarse))
    nv = max(1, int(n_val))
    nc = max(1, int(n_cond))
    mu = max(1, int(n_mu))
    ns = max(1, int(nspinor))
    nq = max(1, int(n_q_path))
    n_solve = nq + max(0, int(n_q_cert))
    n_tr = nk * nv * nc * (1 if tda else 2)
    m_max = max(int(max_subspace), 2 * int(n_roots))
    tile = _tile_bytes_default()
    keep_vq_full = str(vq_mode).strip().lower() in ("ongrid", "refit")

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        side = max(1, int(math.isqrt(p)))
        w_r = 8.0 * nk * mu * mu / p
        vq_full = (c128 * nk_co * mu * mu / p) if keep_vq_full else 0.0
        psi_v = c128 * nk * nv * ns * mu * (2.0 / side)
        # Path stacks psi_cQ_X, psi_cQ_Y (major O(n_Q / sqrt(P)) resident!)
        path_bands = nc if tda else (nc + nv)
        psi_cq = c128 * nq * nk * path_bands * ns * mu * (2.0 / side)
        v_stack = c128 * n_solve * mu * mu / p
        dav_basis = 2.0 * m_max * c128 * n_tr / p
        m_per_q = min(tile, c128 * nk * nc * nv * mu / p)
        s1 = 2.0 * w_r + vq_full + psi_v
        s2 = w_r + psi_v + psi_cq + min(tile, 4.0 * c128 * mu * mu / p)
        s3 = w_r + psi_v + psi_cq + v_stack + (min(tile, c128 * mu * mu / p) if keep_vq_full else 0.0)
        s4 = w_r + psi_v + psi_cq + v_stack + dav_basis + m_per_q
        scale_path = "O(sqrt(P))" if p > 1 and psi_cq > (w_r + v_stack) else "O(1)"
        return (
            StageEstimate("1. W_R & V_q load", s1, "O(1)", "W_R(R,mu,mu)/P + V_q(co)/P"),
            StageEstimate("2. Path htransform", s2, scale_path, f"psi_c(k+Q) [{nq} Q]/sqrt(P)"),
            StageEstimate("3. Exchange V(Q)", s3, scale_path, f"V_stack [{n_solve},mu,mu]/P + psi_cQ"),
            StageEstimate("4. Q-path BSE solve", s4, scale_path, "W_R + V_stack + psi_cQ + Davidson"),
        )

    stages = _stages_for_p(ranks)
    peak = max((s.peak_bytes for s in stages), default=0.0)
    min_p = (find_min_square_p(lambda p: max(s.peak_bytes for s in _stages_for_p(p)),
                               budget_bytes, current_p=ranks)
             if budget_bytes > 0.0 and peak >= 0.85 * budget_bytes else None)
    return MemoryPlan(
        driver="exciton_bands",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(px, py),
        backend=str(backend).upper(),
        linalg=str(linalg),
        stages=stages,
        min_square_p=min_p,
        tile_bytes=tile,
    )


def build_kmeans_memory_plan(
    *,
    nk_tot: int,
    nb_window: int,
    nspinor: int,
    ngkmax: int,
    fft_points: int,
    n_centroids: int,
    oversample: float = 1.0,
    refine: bool = False,
    n_windows: int = 1,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    backend: str = "CPU",
    linalg: str = "auto",
) -> MemoryPlan:
    """Build the universal ``kmeans_cli`` :class:`MemoryPlan`."""
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    nk = max(1, int(nk_tot))
    nb = max(1, int(nb_window))
    ns = max(1, int(nspinor))
    ng = max(1, int(ngkmax))
    nr = max(1, int(fft_points))
    nc = max(1, int(n_centroids))
    m_cand = max(nc, int(math.ceil(float(oversample) * nc)))
    nw = max(1, int(n_windows))
    tile = _tile_bytes_default()

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        # 1. Feature metric sweep (sampling_metric.py:294-310)
        s_feat = max(
            2.0 * tile,
            tile + c128 * math.ceil(nb / p) * ns * ng + 32.0 * nw * ns * ns * nr,
        )
        # 2. Weighted k-means (grid coords + weights + chunked distances)
        s_km = min(tile, 32.0 * nr + 16.0 * nc * 8.0)
        out = [
            StageEstimate("1. Feature weight", s_feat, "O(P)" if 32.0 * nw * ns * ns * nr > tile else "O(1)",
                          "D_k(r) + FFT wavefunctions"),
            StageEstimate("2. Weighted k-means", s_km, "O(1)", "grid weights + centroids"),
        ]
        # 3. Sketched QRCP prune (sketch_select._memory_proposal)
        if float(oversample) > 1.0:
            r_sk = nc + max(64, int(math.ceil(0.1 * nc)))
            s_qrcp = c128 * r_sk * m_cand / p + 2.0 * tile + c128 * ns * nb * m_cand / p
            out.append(StageEstimate("3. Sketched QRCP", s_qrcp, "O(1)", f"sketch Y [{r_sk},{m_cand}]/P"))
        # 4. Coulomb refinement (refine_stage.device_bytes_estimate)
        if refine:
            psi_dev = c128 * nk * nb * ns * nc / p
            grams = 2.0 * c128 * nc * nc / p
            s_ref = 1.3 * (grams + psi_dev + 2.0 * c128 * nk * nb * ns * nc / p)
            out.append(StageEstimate(f"{len(out) + 1}. Coulomb refine", s_ref, "O(1)",
                                     "psi(k,b,mu)/P + Coulomb Grams"))
        return tuple(out)

    stages = _stages_for_p(ranks)
    peak = max((s.peak_bytes for s in stages), default=0.0)
    min_p = (find_min_square_p(lambda p: max(s.peak_bytes for s in _stages_for_p(p)),
                               budget_bytes, current_p=ranks)
             if budget_bytes > 0.0 and peak >= 0.85 * budget_bytes else None)
    return MemoryPlan(
        driver="centroids",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(px, py),
        backend=str(backend).upper(),
        linalg=str(linalg),
        stages=stages,
        min_square_p=min_p,
        tile_bytes=tile,
    )


def build_kin_ion_memory_plan(
    *,
    nk_irr: int,
    nb: int,
    nspinor: int,
    ngkmax: int,
    fft_points: int,
    n_proj: int = 0,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    backend: str = "CPU",
    linalg: str = "auto",
) -> MemoryPlan:
    """Build the universal ``kin_ion_io`` :class:`MemoryPlan`."""
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    nki = max(1, int(nk_irr))
    nb = max(1, int(nb))
    ns = max(1, int(nspinor))
    ng = max(1, int(ngkmax))
    nr = max(1, int(fft_points))
    nproj = max(1, int(n_proj or nb))
    tile = _tile_bytes_default()

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        v_loc = 8.0 * nr + c128 * nproj * ng / max(1, p)
        panel_ws = min(2.0 * tile, c128 * nb * ns * (ng + nr) / p)
        h_out = c128 * nki * nb * nb / p
        return (
            StageEstimate("1. Potentials & V_NL", v_loc, "O(1)", "V_loc(r) + Kleinman-Bylander beta"),
            StageEstimate("2. T+V_loc+V_NL sweep", panel_ws + h_out, "O(1)",
                          "FFT/V_NL tiles + H_ki(k,b,b)/P"),
        )

    stages = _stages_for_p(ranks)
    peak = max((s.peak_bytes for s in stages), default=0.0)
    min_p = (find_min_square_p(lambda p: max(s.peak_bytes for s in _stages_for_p(p)),
                               budget_bytes, current_p=ranks)
             if budget_bytes > 0.0 and peak >= 0.85 * budget_bytes else None)
    return MemoryPlan(
        driver="kin_ion",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(px, py),
        backend=str(backend).upper(),
        linalg=str(linalg),
        stages=stages,
        min_square_p=min_p,
        tile_bytes=tile,
    )


def build_dipole_memory_plan(
    *,
    nk_full: int,
    nk_irr: int,
    nb_head: int,
    nspinor: int,
    ngkmax: int,
    bispinor: bool = False,
    with_finite_q: bool = False,
    with_parallel_transport: bool = False,
    nb_pt: int = 0,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    backend: str = "CPU",
    linalg: str = "auto",
) -> MemoryPlan:
    """Build the universal ``get_dipole_mtxels`` :class:`MemoryPlan`."""
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    nk = max(1, int(nk_full))
    nki = max(1, int(nk_irr))
    nb = max(1, int(nb_head))
    ns = max(1, int(nspinor))
    ng = max(1, int(ngkmax))
    ncomp = 6 if bispinor else 3
    tile = _tile_bytes_default()

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        # q=0 velocity sweep (streamed by k-tile when large)
        vel_out = c128 * nk * ncomp * nb * nb / p
        k_tile = min(tile, c128 * nb * ns * ng / max(1, p))
        out = [
            StageEstimate("1. q=0 velocity sweep", min(2.0 * tile, vel_out) + k_tile, "O(1)",
                          f"<mk|v|nk> [{ncomp},{nb},{nb}] + k-tile"),
        ]
        if with_finite_q:
            fq_ws = min(2.0 * tile, c128 * nki * nb * nb / p + k_tile)
            out.append(StageEstimate("2. Finite-q overlap", fq_ws, "O(1)", "e^{iq.r} k-tiles (TILE cap)"))
        if with_parallel_transport:
            npt = max(1, int(nb_pt or nb))
            pt_ws = min(2.0 * tile, 6.0 * c128 * npt * npt / p + k_tile)
            out.append(StageEstimate(f"{len(out) + 1}. Berry curvature", pt_ws, "O(1)",
                                     f"Berry overlaps U_k [{npt},{npt}]"))
        return tuple(out)

    stages = _stages_for_p(ranks)
    peak = max((s.peak_bytes for s in stages), default=0.0)
    min_p = (find_min_square_p(lambda p: max(s.peak_bytes for s in _stages_for_p(p)),
                               budget_bytes, current_p=ranks)
             if budget_bytes > 0.0 and peak >= 0.85 * budget_bytes else None)
    return MemoryPlan(
        driver="dipole",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(px, py),
        backend=str(backend).upper(),
        linalg=str(linalg),
        stages=stages,
        min_square_p=min_p,
        tile_bytes=tile,
    )


def build_downfold_memory_plan(
    *,
    mu_large: int,
    mu_small: int,
    nk_parent: int,
    nk_tot: int,
    nq_disk: int,
    nb_window: int,
    nb_parent: int,
    nspinor: int,
    mode: str = "overlap",
    report_residual: bool = False,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    backend: str = "CPU",
    linalg: str = "auto",
) -> MemoryPlan:
    """Build the universal ``downfold`` :class:`MemoryPlan` (1-q ``Q_ibz`` 2D-sharded)."""
    del nk_tot  # 1-q streaming reads raw-parent psi and nq_disk Q_ibz faces only
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    mu_l = max(1, int(mu_large))
    mu_s = max(1, int(mu_small))
    nk_p = max(1, int(nk_parent))
    nq = max(1, int(nq_disk))
    nb_win = max(1, int(nb_window))
    nb_par = max(1, int(nb_parent))
    ns = max(1, int(nspinor))
    is_cur = str(mode or "overlap").strip().lower() == "cur"
    need_res = bool(report_residual)
    strip_bytes = float(64 << 20)
    tile = _tile_bytes_default()

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        sp = float(p) ** 0.5
        m_ll = c128 * mu_l * mu_l / p
        m_sl = c128 * mu_s * mu_l / p
        m_ss = c128 * mu_s * mu_s / p

        psi_l_one = c128 * nk_p * nb_win * ns * mu_l / p
        psi_s_one = c128 * nk_p * nb_win * ns * mu_s / p
        # Live fit-window wavefunctions: nmu (+ mun when S_LL needed) on L, nmu+mun on S.
        psi_live = (2.0 if (is_cur or need_res) else 1.0) * psi_l_one + 2.0 * psi_s_one

        # 1. Fit-window psi & small basis selection/sampling.
        if is_cur:
            # 1-q S_LL(q=0) for orbit-closed CUR selection alongside fit-window psi.
            s1 = psi_live + m_ll
            s1_lbl = "psi_win + 1-q S_LL(q=0)/P"
        else:
            # Fresh psi_S sampling chunk min(256, nb_parent) alongside fit-window psi.
            psi_s_chunk = c128 * min(256, nb_par) * nk_p * ns * mu_s / p
            s1 = psi_live + psi_s_chunk
            s1_lbl = "psi_win + fresh psi_S chunk/P"

        # 2. 1-q Gram & transfer T_q = S_SS^+ S_SL (S_SS + S_SL + T_q + eigh + SUMMA Gram panel).
        gram_panel = min(tile, sp * m_sl)
        s2 = m_ss + 2.0 * m_sl + 3.0 * m_ss + gram_panel + psi_live
        s2_lbl = "1-q S_SS + S_SL + T_q + eigh"

        # 3. 1-q Congruence & I/O: panel_matmul(A_L, T_xy, transb='C') + panel_matmul(T_xy, tmp)
        #    under cuda_lhs_jit holds live args (A_L + T_xy), an XLA/lhs working copy of A_L,
        #    the tiled SUMMA A/B panels capped by TILE_BYTES (min(tile, sqrt(P)*m_ll/m_sl)),
        #    the intermediate tmp (m_sl), output A_S (m_ss), 64 MiB SlabIO strip, and live psi.
        #    Calibrated against Perlmutter P=4 (MoS2 4x4) and P=16 (MoS2 8x8) memtraces (within ~7%).
        io_strip = min(strip_bytes, m_ll)
        a_panel = min(tile, sp * m_ll)
        b_panel = min(tile, sp * m_sl)
        res_extra = (2.0 * m_ll) if need_res else 0.0
        s3 = (
            2.0 * m_ll + a_panel + 2.0 * m_sl + b_panel + m_ss
            + io_strip + psi_live + res_extra
        )
        s3_lbl = (
            f"1-q A_L+S_LL+T_q+A_S ({nq} q)"
            if need_res
            else f"1-q A_L+T_q+SUMMA+A_S ({nq} q)"
        )

        return (
            StageEstimate("1. Fit psi & small basis", s1, "O(1)", s1_lbl),
            StageEstimate("2. 1-q Gram & transfer", s2, "O(1)", s2_lbl),
            StageEstimate("3. 1-q Congruence & I/O", s3, "O(1)", s3_lbl),
        )

    stages = _stages_for_p(ranks)
    min_p = (
        find_min_square_p(
            lambda p: max(s.peak_bytes for s in _stages_for_p(p)),
            budget_bytes,
            current_p=ranks,
            allow_smaller=True,
        )
        if budget_bytes > 0.0
        else None
    )
    return MemoryPlan(
        driver="downfold",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(px, py),
        backend=str(backend).upper(),
        linalg=str(linalg),
        stages=stages,
        min_square_p=min_p,
        tile_bytes=tile,
    )


__all__ = [
    "DEFAULT_SINGLE_DIST_BYTES",
    "DEFAULT_TILE_BYTES",
    "GB",
    "MemoryPlan",
    "RouteEstimate",
    "StageEstimate",
    "build_bse_memory_plan",
    "build_dipole_memory_plan",
    "build_downfold_memory_plan",
    "build_exciton_bands_memory_plan",
    "build_gw_memory_plan",
    "build_htransform_memory_plan",
    "build_kin_ion_memory_plan",
    "build_kmeans_memory_plan",
    "device_memory_limits",
    "find_min_square_p",
    "fmt_gb",
    "fmt_headroom_gb",
    "memory_plan_lines",
    "memory_plan_warning",
]
