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
from dataclasses import dataclass, replace
from typing import Callable, Mapping

from common import report_blocks as blocks

#: Decimal gigabyte divisor shared across all LORRAX logs.
GB = 1e9
#: Default streaming tile cap (1 GiB, matching ``runtime.tiles.TILE_BYTES``).
DEFAULT_TILE_BYTES = float(1 << 30)
#: Single-matrix distribution threshold (1.5 GiB, matching ``distrib_la.SINGLE_MATRIX_DISTRIBUTE_BYTES``).
DEFAULT_SINGLE_DIST_BYTES = float(3 << 29)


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


def _platform_leg(platform: str | None):
    """Resolve the :class:`lxkit.PlatformLeg` for a platform/backend string."""
    from lxkit import leg_for_platform
    return leg_for_platform(platform)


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
    """Analytic per-rank device (and optional host) peak for one driver stage."""

    name: str
    peak_bytes: float
    scaling: str
    bottleneck: str
    note: str = ""
    host_peak_bytes: float | None = None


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
    stages: tuple[StageEstimate, ...]
    routes: tuple[RouteEstimate, ...] = ()
    min_square_p: int | None = None
    host_peak_bytes: float | None = None
    host_budget_bytes: float | None = None
    host_node_total_bytes: float | None = None
    ranks_per_node: int | None = None
    host_peak_stage: str | None = None
    host_policies: tuple[str, ...] = ()
    scratch_disk_bytes: float | None = None
    disk_poles_bytes: float | None = None
    tile_bytes: float = DEFAULT_TILE_BYTES
    scratch_disk_kind: str | None = None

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
        rec = {
            "driver": self.driver,
            "budget_gb": round(self.budget_bytes / GB, 3),
            "limit_gb": round(self.limit_bytes / GB, 3),
            "total_gb": round(self.total_bytes / GB, 3),
            "mesh": list(self.mesh_shape),
            "backend": self.backend,
            "peak_stage": ps.name,
            "peak_gb": round(ps.peak_bytes / GB, 3),
            "pct_budget": round(100.0 * self.peak_fraction, 1),
            "min_square_p": self.min_square_p,
            "stages": [
                {
                    "name": s.name,
                    "peak_gb": round(s.peak_bytes / GB, 3),
                    "scaling": s.scaling,
                    "bottleneck": s.bottleneck,
                    **(
                        {"host_peak_gb": round(float(s.host_peak_bytes) / GB, 3)}
                        if s.host_peak_bytes is not None else {}
                    ),
                }
                for s in self.stages
            ],
        }
        if self.host_peak_bytes is not None:
            rec["host_peak_gb"] = round(float(self.host_peak_bytes) / GB, 3)
        if self.host_budget_bytes is not None:
            rec["host_budget_gb"] = round(float(self.host_budget_bytes) / GB, 3)
        if self.host_node_total_bytes is not None:
            rec["host_node_total_gb"] = round(float(self.host_node_total_bytes) / GB, 3)
        if self.ranks_per_node is not None:
            rec["ranks_per_node"] = int(self.ranks_per_node)
        if self.host_peak_stage:
            rec["host_peak_stage"] = self.host_peak_stage
        if self.host_policies:
            rec["host_policies"] = list(self.host_policies)
        return rec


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
    from lxkit import LEGS as _LEGS, accelerator_legs as _accel_legs, normalize_platform as _norm_plat
    accel_keys = {leg.key.upper() for leg in _accel_legs()}
    known_keys = {k.upper() for k in _LEGS}
    ffi_plat = str(facts.get("ffi_platform") or "").strip().upper()
    raw_backend = str(facts.get("backend") or "").strip().upper()
    live_mesh = getattr(runtime, "mesh", None) if runtime is not None else None
    if ffi_plat in accel_keys:
        backend = ffi_plat
    elif live_mesh is not None and hasattr(live_mesh, "devices"):
        try:
            from distrib_la import mesh_platform as _mesh_platform
            _mp = str(_mesh_platform(live_mesh)).strip().upper()
            backend = _mp if _mp in known_keys else (raw_backend or "CPU")
        except Exception:  # noqa: BLE001
            backend = raw_backend or "CPU"
    elif raw_backend == "GPU":
        norm_gpu = _norm_plat(facts=facts)
        backend = norm_gpu.upper() if norm_gpu is not None else _accel_legs()[0].key.upper()
    else:
        backend = raw_backend or "CPU"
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
            f"{pool_prefix}{px}x{py} {plan.backend}, P={ranks}"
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
            ("device mesh", f"{px}x{py} {plan.backend}, P={ranks}"),
            ("estimated peak", f"{fmt_gb(ps.peak_bytes)}/rank in {peak_name}"),
        ]
    if plan.routes and not verbose:
        route_summary = "; ".join(
            f"{r.op.split(' ', 1)[0]}: {r.route}" for r in plan.routes
        )
        rows.append(("dense LA routes", route_summary))
    if (not is_cpu_plan) and plan.host_peak_bytes and plan.host_peak_bytes >= 0.5 * GB:
        hp = float(plan.host_peak_bytes)
        rpn = int(plan.ranks_per_node) if (plan.ranks_per_node and int(plan.ranks_per_node) > 0) else None
        node_tot = float(plan.host_node_total_bytes) if (plan.host_node_total_bytes and plan.host_node_total_bytes > 0.0) else None
        h_stage = plan.host_peak_stage
        if not h_stage:
            h_stages = [s for s in plan.stages if s.host_peak_bytes is not None]
            if h_stages:
                h_stage = _short_stage(max(h_stages, key=lambda s: float(s.host_peak_bytes)).name)
        hp_val = f"{fmt_gb(hp)}/rank"
        if rpn is not None and node_tot is not None:
            node_hp = hp * float(rpn)
            node_pct = 100.0 * node_hp / node_tot
            hp_val += f" ({node_hp / GB:.1f}/{node_tot / GB:.0f} GB node, {node_pct:.0f}%)"
        elif plan.host_budget_bytes and plan.host_budget_bytes > 0.0:
            hb_pct = 100.0 * hp / float(plan.host_budget_bytes)
            hp_val += f" ({hb_pct:.0f}% of {fmt_gb(plan.host_budget_bytes)} budget)"
        if h_stage:
            # Keep non-verbose host peak est. to a single line (<= 70 chars).
            st_short = h_stage.split(" ", 1)[0] if (not verbose and len(hp_val) + len(h_stage) + 4 > 54) else h_stage
            hp_val += f" in {st_short}"
        if plan.host_policies:
            if verbose:
                hp_val += f" [{', '.join(plan.host_policies)}]"
            else:
                lead_pol = plan.host_policies[0]
                if len(hp_val) + len(lead_pol) + 3 <= 70:
                    hp_val += f" [{lead_pol}]"
        rows.append(("host peak est.", hp_val))
        if verbose and plan.host_budget_bytes and plan.host_budget_bytes > 0.0:
            hb_txt = f"{fmt_gb(plan.host_budget_bytes)}/rank"
            if rpn is not None and node_tot is not None:
                hb_txt += f" ({fmt_gb(node_tot)} node / {rpn} ranks)"
            if plan.host_policies:
                hb_txt += f"; active: {', '.join(plan.host_policies)}"
            rows.append(("host budget", hb_txt))
    if plan.scratch_disk_bytes and plan.scratch_disk_bytes >= 0.5 * GB:
        per_r = float(plan.scratch_disk_bytes) / max(1, ranks)
        disk_kind = plan.scratch_disk_kind or "streamed chi0/W bank"
        rows.append((
            "scratch disk",
            f"~{fmt_gb(plan.scratch_disk_bytes)} total ({fmt_gb(per_r)}/rank, {disk_kind})",
        ))
    elif verbose and plan.disk_poles_bytes and plan.disk_poles_bytes >= 0.5 * GB:
        per_r = float(plan.disk_poles_bytes) / max(1, ranks)
        rows.append((
            "scratch disk",
            f"~{fmt_gb(plan.disk_poles_bytes)} total ({fmt_gb(per_r)}/rank, DiskPoleSource scratch)",
        ))

    lines: list[str] = []
    col = 2 + blocks.LABEL
    for k, v in rows:
        wrapped = blocks.wrap_value(v, first_col=col)
        lines += blocks.kv_lines([(k, wrapped[0])]) + wrapped[1:]

    if plan.stages:
        lines.append("")
        show_host_col = (not is_cpu_plan) and any(s.host_peak_bytes is not None for s in plan.stages)
        nw = 22 if show_host_col else 24
        raw_rows = [
            (
                s.name[:nw],
                fmt_gb(s.peak_bytes),
                f"{100.0 * s.peak_bytes / budget:.0f}%" if budget > 0 else "-",
                fmt_headroom_gb(budget - s.peak_bytes) if budget > 0 else "-",
                *((fmt_gb(s.host_peak_bytes) if s.host_peak_bytes is not None else "-",) if show_host_col else ()),
                str(s.bottleneck),
            )
            for s in plan.stages
        ]
        cols = ("Stage", "Est Peak", "% Budget", "Headroom", *(("Host Est",) if show_host_col else ()), "Main Allocation")
        min_w = (nw, 8, 8, 9, *((8,) if show_host_col else ()))
        fixed_w = [
            max(mw, len(cols[i]), *(len(r[i]) for r in raw_rows))
            for i, mw in enumerate(min_w)
        ]
        # Keep total line width strictly <= blocks.WIDTH (92) even for 3-digit GB peaks/headroom.
        prefix_w = 2 + sum(fixed_w) + len(fixed_w)
        bw = max(15, blocks.WIDTH - prefix_w)
        stage_table = [(*r[:-1], r[-1][:bw]) for r in raw_rows]
        widths = (*fixed_w, bw)
        lines.extend(blocks.table_lines(cols, stage_table, widths=widths, align="lrrrrl" if show_host_col else "lrrrl"))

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


def _setup_warning(code: str, summary: str, found_k: str, found_v: str, needs: str, fix: str) -> blocks.Message:
    return blocks.Message("WARNING", code, summary, found=(found_k, found_v), needs=needs, fix=fix, stage="setup")


def memory_plan_warning(plan: MemoryPlan) -> blocks.Message | None:
    """Upfront OOM / near-budget diagnostic emitted inside ``MEMORY PLAN``."""
    budget = float(plan.budget_bytes)
    limit = float(plan.limit_bytes) if plan.limit_bytes > 0 else budget
    if budget <= 0.0:
        return None
    ps = plan.peak_stage
    peak, stage = float(ps.peak_bytes), _short_stage(ps.name)
    pct = 100.0 * peak / budget
    ranks = max(1, int(plan.mesh_shape[0])) * max(1, int(plan.mesh_shape[1]))
    rec_p = plan.min_square_p
    if rec_p is not None and int(rec_p) <= ranks and peak >= 0.85 * budget:
        rec_p = (int(math.isqrt(ranks)) + 1) ** 2
    unit_noun = "ranks" if str(plan.backend).upper() == "CPU" else "GPUs"
    p_hint = f"run on at least P = {rec_p} {unit_noun}" if rec_p else f"increase {unit_noun} count (square mesh P)"
    if limit > 0.0 and peak > limit:
        return _setup_warning(
            "estimated_memory_over_limit",
            f"estimated peak exceeds physical device memory limit ({pct:.0f}% of budget)",
            "estimated peak", f"{fmt_gb(peak)}/rank in {stage}",
            f"<= {fmt_gb(limit)}/rank device limit (budget {fmt_gb(budget)}/rank)",
            f"{p_hint}, or reduce centroids / band window",
        )
    if peak > budget:
        return _setup_warning(
            "estimated_memory_over_budget",
            f"estimated peak reaches {pct:.0f}% of the per-device budget",
            "estimated peak", f"{fmt_gb(peak)}/rank in {stage}",
            f"<= {fmt_gb(budget)}/rank",
            f"{p_hint}, or reduce centroids / band window",
        )
    if peak >= 0.85 * budget:
        return _setup_warning(
            "estimated_memory_near_budget",
            f"estimated peak reaches {pct:.0f}% of the per-device budget",
            "estimated peak", f"{fmt_gb(peak)}/rank in {stage} ({fmt_headroom_gb(budget - peak)} free)",
            f"< 85% of {fmt_gb(budget)}/rank for comfortable headroom",
            f"{p_hint} if OOM occurs during execution",
        )
    return None


def memory_plan_host_warning(plan: MemoryPlan) -> blocks.Message | None:
    """Upfront Host/CPU RAM bottleneck warning emitted inside ``MEMORY PLAN`` when >= 85% node RAM."""
    if str(plan.backend).upper() == "CPU" or plan.host_peak_bytes is None or float(plan.host_peak_bytes) <= 0.0:
        return None
    hp = float(plan.host_peak_bytes)
    rpn = int(plan.ranks_per_node) if (plan.ranks_per_node and int(plan.ranks_per_node) > 0) else None
    node_tot = (float(plan.host_node_total_bytes)
                if (plan.host_node_total_bytes is not None and float(plan.host_node_total_bytes) > 0.0) else None)
    if rpn is not None and node_tot is not None:
        avail_per_rank = node_tot / float(rpn)
        node_str = f" ({fmt_gb(hp * float(rpn))} / {fmt_gb(node_tot)} node)"
        needs_str = f"< 85% of {fmt_gb(node_tot)} node RAM ({fmt_gb(avail_per_rank)}/rank)"
    elif plan.host_budget_bytes is not None and float(plan.host_budget_bytes) > 0.0:
        avail_per_rank = float(plan.host_budget_bytes) / 0.8
        node_str, needs_str = "", f"< 85% of {fmt_gb(avail_per_rank)}/rank node RAM"
    else:
        return None
    pct = 100.0 * hp / avail_per_rank
    if pct < 85.0:
        return None
    stage = plan.host_peak_stage or _short_stage(plan.peak_stage.name)
    fix_str = (
        "run on more nodes (larger square mesh P) or a larger-RAM node"
        if "DiskPoleSource" in tuple(plan.host_policies or ()) else
        "enable LORRAX_DISK_POLES=1 (DiskPoleSource), or run on more nodes / a larger-RAM node"
    )
    over = hp > avail_per_rank
    return _setup_warning(
        "estimated_host_memory_over_node" if over else "estimated_host_memory_near_node",
        (f"estimated Host RAM exceeds available node RAM ({pct:.0f}%)" if over
         else f"estimated Host RAM reaches {pct:.0f}% of available node RAM"),
        "estimated host peak", f"{fmt_gb(hp)}/rank{node_str} in {stage}",
        f"<= {fmt_gb(avail_per_rank)}/rank available node RAM" if over else needs_str,
        fix_str,
    )


# ── Per-driver pure MemoryPlan builders ──────────────────────────────────────

def tangential_bank_equiv_matrices(
    *,
    n_samples: int = 0,
    w_accuracy: str = "production",
    trs_allowed: bool = True,
    bispinor: bool = False,
    recipe: dict | None = None,
) -> float:
    """Effective full-matrix count for tangential bank disk payload with line-panel compression.

    Matches ``file_io.tangential_store.tangential_bank_payload_bytes``:
    ``2 * N_dense + N_m + N_line * (1 + 2 * S) * cap_frac``, where ``S = 2``
    under TRS (``4`` ordered), ``N_m = 2`` under TRS (``4`` ordered), and
    ``cap_frac = 0.0625`` (``1/16``) for both ``production`` and ``relaxed``.
    """
    ordered = (not bool(trs_allowed)) or bool(bispinor)
    S = 4 if ordered else 2
    N_m = 4 if ordered else 2
    acc = str(w_accuracy or "production").strip().lower()
    rec = recipe if isinstance(recipe, dict) else {}
    cap_frac = float(rec.get("line_direction_cap_fraction", 0.0) or 0.0625)
    if rec and (rec.get("fit_ids") or rec.get("held_ids")):
        fit_ids = rec.get("fit_ids", ())
        held_ids = rec.get("held_ids", ())
        n_tot = len(fit_ids) + len(held_ids)
        roles = rec.get("role", ())
        if roles:
            held_set = {int(i) for i in held_ids}
            n_line = sum(
                1 for idx, r in enumerate(roles)
                if str(r) == "line" and idx not in held_set
            )
            n_dense = max(0, n_tot - n_line)
        else:
            n_line = min(8, n_tot) if acc == "relaxed" else max(0, n_tot - 6)
            n_dense = max(0, n_tot - n_line)
    elif int(n_samples) > 0:
        n_tot = int(n_samples)
        if acc == "relaxed" or n_tot <= 13:
            n_line = min(8, n_tot)
            n_dense = max(0, n_tot - n_line)
        else:
            n_dense = min(6, n_tot)
            n_line = max(0, n_tot - n_dense)
    elif acc == "relaxed":
        # relaxed tier: 8 line + 2 imaginary + 3 held = 13 total (5 dense + 8 line)
        n_dense, n_line = 5, 8
    else:
        # production/compact default: ~6 dense (imaginary + held) + 18 line = 24 total
        n_dense, n_line = 6, 18
    return float(2 * n_dense + N_m) + float(n_line) * float(1 + 2 * S) * cap_frac


@dataclass(frozen=True)
class _GWStageModel:
    """Single-pass GW stage evaluation shared by ``memory_plan`` and ``gw.stage_inventory``."""

    stages: tuple[StageEstimate, ...]
    routes: tuple[RouteEstimate, ...]
    host_extra: float
    host_bytes: float
    inventory: tuple[tuple[str, tuple[tuple[str, object], ...]], ...] = ()
    host_peak_stage: str | None = None
    host_policies: tuple[str, ...] = ()
    disk_poles_bytes: float = 0.0
    scratch_disk_bytes: float = 0.0


def _evaluate_gw_stage_model(
    *,
    deck,
    mesh_shape: tuple[int, int],
    budget_bytes: float,
    linalg: str = "auto",
    backend: str = "CUDA",
    tile_bytes: float = DEFAULT_TILE_BYTES,
    force_distributed_qp: bool = False,
    bispinor: bool = False,
    n_mu_t: int = 0,
    include_hartree: bool = False,
    self_consistent: bool | None = None,
    restart: bool = False,
    for_min_p: bool = False,
    fft_ok: bool | None = None,
    kgrid_ok: bool | None = None,
    build_inventory: bool = False,
    host_budget_bytes: float | None = None,
    vacate_host_cap_bytes: float | None = None,
    sweep_samples: int = 0,
) -> _GWStageModel:
    """Single-source-of-truth GW stage memory, route, inventory, and host-bytes evaluator.

    Computes all GW stage peaks, dense-LA route rows, granular ``gw.stage_inventory``
    ``Price`` entries (when ``build_inventory=True``), and per-rank host RAM peaks in
    one pass so ``common.memory_plan`` and ``gw.stage_inventory`` cannot drift.
    """
    from common.collectives import should_use_disk_q_spill, tier_pin_policy
    from gw import stage_inventory as inv
    from gw.isdf_fitting import _cct_factor_peak_bytes
    from gw.sc_iteration import _SMALL_REPLICATED_QP_MAX_BYTES
    from gw.screening import (
        screening_host_staging_plan,
        should_vacate_psi_faces_for_class2,
        tangential_resident_peak_bytes,
        tangential_fit_bytes,
        tangential_stage4_ritz_1q_ws,
        tangential_sweep_peak_bytes,
    )
    from gw.subtile_stream import face_pole_k_slabs
    from gw.w_dyson import dyson_a_build_q_block, dyson_panel_cap_bytes
    from gw.w_isdf import dyson_lu_workspace, dyson_q_chunk, dyson_room, dyson_route_prices
    from distrib_la import distributed_tile_multiplier, supports_donated_distributed_la
    from lxkit import memory as _lx_mem

    tier_pin = tier_pin_policy()
    if bispinor and not bool(getattr(deck, "bispinor", False)):
        deck = replace(deck, bispinor=True)

    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    nk = max(1, int(deck.nk))
    n_par = max(1, int(deck.n_parent))
    nq = max(1, int(deck.nq))
    nb_s = max(1, int(deck.nb_qp))
    mu_raw = max(1, int(deck.nmu))
    ns = max(1, int(deck.ns))
    ng = max(1, int(deck.ng))
    mu_t_raw = int(n_mu_t) if (bispinor and n_mu_t > 0) else (mu_raw if bispinor else 0)
    mu_t = inv._pad(mu_t_raw, ranks) if bispinor else 0
    mu_eff = mu_raw + (3 * mu_t_raw if bispinor else 0)
    budget = max(1.0, float(budget_bytes))
    tile = float(tile_bytes)
    single_dist_thresh = _single_dist_bytes()
    layout = str(linalg or "auto").strip().lower()
    mode = str(deck.compute_mode or "tangential").strip().lower()
    diagrams_s = str(getattr(deck, "screening_diagrams", "w_rpa") or "w_rpa").strip().lower()
    n_pole = int(deck.n_pole)
    is_tangential = mode in ("tangential", "full_tangential")
    is_scalar_tangential = (
        mode in ("tangential", "full_tangential")
        and (not bispinor)
        and (diagrams_s == "w_rpa")
    )
    is_unified_host_mode = (mode in ("gn_ppm", "hl_ppm", "cohsex") or is_scalar_tangential)
    is_ppm = mode in ("gn_ppm", "hl_ppm") and not n_pole
    trs_allowed = bool(deck.trs)
    persist_w0 = bool(deck.persist_w0)
    c128 = 16.0
    q_per_rank = (nq + ranks - 1) // ranks
    fft_t = tuple(int(x) for x in deck.fft)
    kgrid_t = tuple(int(x) for x in deck.kgrid)
    if fft_ok is None:
        fft_ok = bool(len(fft_t) == 3 and all(x > 1 for x in fft_t))
    if kgrid_ok is None:
        kgrid_ok = bool(len(kgrid_t) == 3 and all(x > 0 for x in kgrid_t))

    u = inv._units(deck, ranks, mesh_shape=(px, py))
    mu = int(u["mu"])
    M, QM, F, F1, PsiG, n2 = u["M"], u["QM"], u["F"], u["F1"], u["PsiG"], u["n2"]
    has_psi_mun = not bool(u["single_face"])
    bisp_extra_f = (2.0 * c128 * n_par * int(u["nb_face"]) * max(ns, 2) * mu_t / ranks) if bispinor else 0.0
    bisp_extra_v = (6.0 * c128 * nq * mu_t * mu_t / ranks) if bispinor else 0.0
    plat_u = str(backend or "CUDA").strip().upper()
    leg = _platform_leg(plat_u)
    is_accel = bool(getattr(leg, "accelerator", False))
    is_cpu = not is_accel
    # Capabilities from distrib_la / lxkit.LEGS:
    # - has_donated_dist_la: native distributed LA provider with in-place buffer donation.
    # - dist_ctx_withheld: BFC arenas withhold outside/peer allowances in pool_reservation
    #   (first_withheld=True), and legs with distributed_context[0] == 0 never incur a
    #   pending external context charge.
    has_donated_dist_la = supports_donated_distributed_la(leg)
    host_base = float(inv.host_base_for_platform(plat_u))
    dist_ctx_base = (
        float(getattr(leg, "distributed_context", (0.0, ""))[0] or 0.0) if is_accel else 0.0
    )
    dist_ctx_withheld = (getattr(leg, "xla_allocator", "") == "bfc") or (dist_ctx_base <= 0.0)
    ctx1, ctx2 = inv._platform_contexts(plat_u, ranks=ranks)
    ctx1_pending = 0.0 if (ranks <= 1 or is_cpu or dist_ctx_withheld) else ctx1
    ctx2_eff = 0.0 if (ranks <= 1 or is_cpu) else ctx2
    tiles_mesh = (mu % px == 0 and mu % py == 0)
    trace = "Wave 24 calibrated inventory"
    st_inv: dict[str, tuple[tuple[str, object], ...]] = {}

    def _put(key: str, stage: str, ops: float, xla: float, s_ops: str, s_xla: str):
        p = inv._p(stage, ops, xla, s_ops, s_xla, ranks)
        st_inv[key] = (("only", p),)
        return p

    def _should_vacate_f(peak_with_f: float, host_cap, pending_host: float) -> bool:
        return should_vacate_psi_faces_for_class2(
            f_bytes=F, estimated_peak_with_f=peak_with_f, budget_bytes=budget,
            platform=plat_u, mesh_shape=(px, py), host_avail_bytes=host_cap,
            pending_host_growth_bytes=pending_host, has_psi_mun=has_psi_mun,
        )

    # 1. Resident psi(n_parent) faces + bare V(q) (updated below once host-staging is resolved).
    res_s1_bytes = QM + F + bisp_extra_f + bisp_extra_v
    s1_scale = "O(1)"

    host_share_explicit = (
        None if (is_cpu or host_budget_bytes is None)
        else max(0.0, float(host_budget_bytes))
    )
    host_share = (
        None if is_cpu
        else (
            host_share_explicit if host_share_explicit is not None
            else max(0.0, inv.host_share_for_platform(plat_u) - host_base)
        )
    )
    vacate_host_cap = (
        None if is_cpu
        else (
            max(0.0, float(vacate_host_cap_bytes))
            if vacate_host_cap_bytes is not None
            else (
                host_share_explicit if host_share_explicit is not None
                else float(inv.host_share_for_platform(plat_u))
            )
        )
    )

    # Pre-resolve screening host-staging plan so Stage 1 (resident V_q), Stage 2
    # (C_q host-stream, 1-q V_q return_host_spill, Coulomb validate), and Stage 5
    # (2D sub-tile Sigma_x) all share the exact same host-staging decision.
    scr_host_staged = False
    scr_plan = None
    is_sc = bool(self_consistent) if self_consistent is not None else False
    dyson_contexts = ctx1_pending + ctx2_eff
    # True G-space f-sum-rule HL-PPM runs static screening on the IBZ q-wedge (same nq as gn_ppm/cohsex).
    n_q_scr = nq
    QM_scr = float(n_q_scr) * M
    alloc_room_est = max(
        0.0,
        budget - (QM_scr if is_scalar_tangential else 2.0 * QM_scr)
        - F - bisp_extra_f - bisp_extra_v,
    )
    qc = 1
    lu_ws = None
    lu_ws_t2 = None
    _query_lu_ws = None
    if mode != "x_only":
        qc = dyson_q_chunk(mu, n_q_scr, ranks, budget, contexts=dyson_contexts,
                           allocator_room=alloc_room_est, donate_lu=has_donated_dist_la)

        def _query_lu_ws(tier: int, *, ar_override: float | None = None):
            if ranks <= 1:
                return _lx_mem.Term(source="one rank")
            qc_t = qc if tier == 0 else 1
            ar_t = (
                alloc_room_est if tier == 0
                else (float(ar_override) if ar_override is not None
                      else max(0.0, budget - F - bisp_extra_f - bisp_extra_v))
            )
            try:
                d_rm = dyson_room(mu, n_q_scr, ranks, budget, dyson_contexts, ar_t,
                                  q_chunk=qc_t, host_staged_tier=tier)
                with inv._quiet():
                    return dyson_lu_workspace(mu, px, py, platform=plat_u, room=d_rm)
            except ValueError:
                return None
            except RuntimeError:
                return _lx_mem.Term(source="preflight: outside calibrated vendor range")

        lu_ws = _query_lu_ws(0)
        lu_ws_t2 = _query_lu_ws(2)
        lu_ws_bytes = float(lu_ws.at(ranks)) if lu_ws is not None else 0.0
        lu_ws_t2_bytes = float(lu_ws_t2.at(ranks)) if lu_ws_t2 is not None else None
        scr_plan = screening_host_staging_plan(
            n_mu=mu, n_q=n_q_scr, ranks=ranks, F_bytes=F + bisp_extra_f, budget_bytes=budget,
            platform=plat_u, mode=("tangential" if is_scalar_tangential else mode),
            trs_allowed=trs_allowed,
            persist_w0=persist_w0, persist_v=bool(persist_w0 or restart),
            release_v=(not is_sc and mode != "cohsex"),
            contexts_bytes=dyson_contexts,
            lu_ws_res_bytes=lu_ws_bytes, lu_ws_t2_bytes=lu_ws_t2_bytes,
            qc_res=qc, host_budget_bytes=host_share,
            diagrams=diagrams_s,
            static_photon=bool(bispinor),
            nk_full=nk, eager_head_fold=True,
            linalg=layout,
            tiles_mesh=tiles_mesh,
        )
        scr_host_staged = (scr_plan.mode == "host_staged")

    # 2. Stage 1: ISDF load, zeta C, zeta factor B (eigh), mu-batch, 1-q V(q), Coulomb check
    # Unified coulomb_sqrt (eigh) route shared between Stage 2 zeta B and the LA route table,
    # aligned directly with distrib_la.analytic_op_bytes & distrib_la.decide_route.
    # Subtract the 2.5*n^2 input/output tiles already accounted for in coul_base_res (F + 2*QM)
    # so incremental per-matrix workspace matches calibrated zeta-factor-B peaks (5.5*n^2).
    from distrib_la import analytic_op_bytes as _dla_op_bytes, decide_route as _dla_decide_route

    single_eigh_ws = max(0.0, float(_dla_op_bytes("eigh", mu, "complex128")) - 2.5 * n2)
    coul_base_res = F + 2.0 * QM
    coul_res_avail = budget - coul_base_res
    coul_res_k_fit = (
        max(1, min(max(1, q_per_rank), int(coul_res_avail // max(single_eigh_ws, 1.0))))
        if (single_eigh_ws > 0.0 and coul_res_avail >= single_eigh_ws)
        else 0
    )
    coul_local_host = False
    if coul_res_k_fit >= 1:
        coul_local_ws = float(coul_res_k_fit) * single_eigh_ws
        fac_core_loc = coul_base_res + coul_local_ws
        coul_room_for_dec = max(0, int(coul_res_avail))
        _coul_per_k = single_eigh_ws
    elif (not is_cpu) and (nq > 1) and (F + single_eigh_ws + 2.0 * n2 <= budget):
        _host_per_k = single_eigh_ws + 2.0 * n2
        _k_host = max(1, min(max(1, q_per_rank), int((budget - F) // max(_host_per_k, 1.0))))
        coul_local_ws = float(_k_host) * single_eigh_ws
        fac_core_loc = F + float(_k_host) * _host_per_k
        coul_local_host = True
        coul_room_for_dec = max(0, int(budget - F))
        _coul_per_k = _host_per_k
    else:
        coul_local_ws = float(max(1, q_per_rank)) * single_eigh_ws
        fac_core_loc = coul_base_res + coul_local_ws
        coul_room_for_dec = max(0, int(coul_res_avail))
        _coul_per_k = single_eigh_ws
    cpu_eigh_pool = (2.5 * M) if is_cpu else 0.0
    dist_eigh_extra = (
        distributed_tile_multiplier(leg, "eigh", n_q=nq) * M
        + ctx1_pending
        + cpu_eigh_pool
    )
    fac_core_dist_res = F + QM + dist_eigh_extra
    fac_dist_1q_host = (not is_cpu) and (nq > 1) and (fac_core_dist_res > budget)
    fac_core_dist = (
        (F + dist_eigh_extra + M) if fac_dist_1q_host else fac_core_dist_res
    )

    def _coul_local_price(_rounds: int, tried: int) -> int:
        # coul_room_for_dec already excludes resident 2*QM (or uses budget - F with
        # per-matrix 2*n2 staging when host-staged), so charge only per-round work.
        return int(tried * _coul_per_k)

    _coul_dec = _dla_decide_route(
        "eigh",
        nb=nq,
        n=mu,
        dtype="complex128",
        ranks=ranks,
        room=coul_room_for_dec,
        whole_mesh_available=(ranks > 1 and tiles_mesh),
        provider_bytes=int(max(0.0, dist_eigh_extra)),
        local_price_fn=_coul_local_price,
        platform=("cpu" if is_cpu else plat_u),
        record=False,
    )
    coul_local_ok = (
        layout != "distributed"
        and tiles_mesh
        and fac_core_loc <= budget
        and bool(_coul_dec.local_batch)
    )
    if coul_local_ok:
        if coul_local_host:
            coul_reason = f"host local-batch (<= {fmt_gb(budget)})"
        elif coul_res_k_fit < max(1, q_per_rank):
            n_rds = (max(1, q_per_rank) + coul_res_k_fit - 1) // coul_res_k_fit
            coul_reason = f"fits budget ({n_rds} rds <= {fmt_gb(budget)})"
        else:
            coul_reason = f"fits budget (<= {fmt_gb(budget)})"
    elif layout == "distributed":
        coul_reason = "linalg=distributed"
    elif not tiles_mesh:
        coul_reason = "mu not divisible by mesh"
    elif fac_core_loc > budget:
        coul_reason = f"ws {fmt_gb(single_eigh_ws)} > budget"
    else:
        coul_reason = str(_coul_dec.reason or f"ws {fmt_gb(single_eigh_ws)} > budget")
    coul_route = "local-batch" if coul_local_ok else "distributed-face"
    coul_ws_shown = coul_local_ws if coul_local_ok else max(0.0, fac_core_dist - F)

    host_extra = 0.0
    s2_host_extra = 0.0
    b_host_staged = False
    v_host_staged = False
    c_q_disk_spill = False
    c_q_host_live = QM
    v_is_disk_backed = bool(
        mode != "cohsex"
        and scr_plan is not None
        and getattr(scr_plan, "disk_backed_v", False)
    )
    z_plan = None
    z_placement = None
    if restart:
        v_host_staged = bool(
            (not is_cpu)
            and (not bispinor)
            and (nq > 1)
            and (
                scr_host_staged
                if is_unified_host_mode
                else ((QM + F > budget) if mode == "x_only" else False)
            )
        )
        if v_host_staged:
            # 1-q strip-chunked V_q load directly into QHostSpill (or lazy
            # DiskVStaticSource from restart.h5 when disk_backed_v=True -> 0 B host).
            s2_bytes = F + 1.0 * M + bisp_extra_f + bisp_extra_v
            s2_tensor = (
                "restart V(q) (disk-V) + psi(mu) load" if v_is_disk_backed
                else "restart V(q) (1-q host) + psi(mu) load"
            )
            _v_rst_host = 0.0 if v_is_disk_backed else QM
            s2_host_extra = max(s2_host_extra, _v_rst_host)
            host_extra = max(host_extra, _v_rst_host)
        else:
            s2_bytes = QM + F + bisp_extra_f + bisp_extra_v
            s2_tensor = "restart V(q) + psi(mu) load"
        s2_scale = "O(1)"
        if build_inventory:
            rload = inv._p(
                "ISDF load",
                (F + bisp_extra_f + bisp_extra_v) if v_host_staged else s2_bytes,
                (1.0 * M) if v_host_staged else 0.0,
                "restart faces (V(q) 1-q host)" if v_host_staged else "restart V(q) + faces",
                "", ranks,
            )
            st_inv["ISDF load"] = (("only", rload),)
            st_inv["ISDF setup + I/O"] = (("only", rload),)
    else:
        if fft_ok:
            z_plan = inv.zeta_plan(
                deck, ranks, budget=budget, platform=backend,
                host_budget=host_share_explicit, mesh_shape=(px, py),
            )
            # Wave 28F Bug 2 + QDiskSpill: when QM exceeds 0.85*host_share,
            # plan_zeta_route_g disables b_host_staged and falls back to
            # source='host' holding C factor on GPU. Promote to Z-before-B
            # ('host_passes') via the single-source-of-truth predicate shared
            # with gw_init so planner and runtime agree 100%.
            from gw.gflat_memory_model import (
                should_promote_host_to_host_passes as _should_promote_hp,
            )
            if _should_promote_hp(
                z_plan,
                n_q_selected=nq,
                is_cpu=is_cpu,
                is_cuda=has_donated_dist_la,
                psi_face_bytes=F,
                m_bytes=M,
                budget_bytes=budget,
                tier_pin=tier_pin,
                ctx1_pending=ctx1_pending,
                ranks=ranks,
                linalg=layout,
                tiles_mesh=tiles_mesh,
            ):
                z_plan = inv.zeta_plan(
                    deck, ranks, budget=budget, platform=backend,
                    host_budget=host_share_explicit, mesh_shape=(px, py),
                    force_source="host_passes",
                )
            psi_dev = (
                PsiG if z_plan.source == "resident"
                else (float(z_plan.breakdown.get("conj ψ(G) slice (device_passes)", 0.0))
                      if z_plan.source == "device_passes" else 0.0)
            )
            z_placement = getattr(z_plan, "placement", None)
            if tier_pin == "host" and z_placement == "disk":
                z_placement = "host"
            z_store_host = float(z_plan.store_bytes) if z_placement == "host" else 0.0
            z_disk_fit_stage = (
                min(float(z_plan.store_bytes), 0.80e9)
                if (not is_cpu and z_placement == "disk") else 0.0
            )
            z_disk_vq_stage = (
                min(float(z_plan.store_bytes), 0.54e9)
                if (not is_cpu and z_placement == "disk") else 0.0
            )
            cpu_zstore = z_store_host if is_cpu else 0.0
            mb_min_base = float(z_plan.min_config_bytes)
            mb_base = mb_min_base if for_min_p else float(z_plan.hwm_bytes)
            mubatch_b = mb_base + cpu_zstore
            b_host_staged = bool((not is_cpu) and getattr(z_plan, "b_host_staged", False))
            if tier_pin == "gpu" and not (fac_dist_1q_host and not coul_local_ok):
                b_host_staged = False
            b_host_b = float(getattr(z_plan, "b_host_bytes", 0.0)) if b_host_staged else 0.0
            z_stage_host = (
                z_store_host
                + z_disk_fit_stage
                + float(getattr(z_plan, "psi_host_bytes", 0.0))
                + b_host_b
            )
            s2_host_extra = max(s2_host_extra, z_stage_host)
            host_extra = max(host_extra, z_stage_host)
            b_host_note = ", B host" if b_host_staged else ""
            if z_plan.source == "resident":
                mb_lbl = f"zeta mu-batch (auto-sized{b_host_note})"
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
            z_store_host = 0.0
            z_disk_fit_stage = 0.0
            z_disk_vq_stage = 0.0
            cpu_zstore = 0.0
            mb_min_base = PsiG + F + 2.0 * tile
            mubatch_b = mb_min_base
            b_host_note = ""
            mb_lbl = "zeta mu-batch (auto-sized)"

        v_host_staged = bool(
            (not is_cpu)
            and (not bispinor)
            and (nq > 1)
            and (
                scr_host_staged
                if is_unified_host_mode
                else (b_host_staged if mode == "x_only" else False)
            )
        )
        _fac_f_reserve = F1 if (fac_core_dist > 0.85 * budget) else 0.0
        _t3_promoted = bool(z_plan is not None and z_plan.source == "host_passes")
        _fac_needs_1q = bool(fac_dist_1q_host and not coul_local_ok)
        c_q_disk_spill = bool(
            (not is_cpu)
            and (nq > 1)
            and (b_host_staged or _fac_needs_1q or _t3_promoted or scr_host_staged)
            and should_use_disk_q_spill(
                qm_bytes=QM,
                host_budget_bytes=host_share,
                live_host_bytes=_fac_f_reserve,
                is_cpu=is_cpu,
            )
        )
        c_q_host_live = min(QM, 1.0 * M + 0.5e9) if c_q_disk_spill else QM
        # Wave 28F Bug 2 fix: decouple c_host_stream from b_host_staged so
        # zeta C_q stays 1-q host/disk-streamed when fac_dist_1q_host or
        # QDiskSpill is active (prevents 88.2k GPU collapse on 251 GiB).
        c_host_stream = bool(
            (not is_cpu)
            and (nq > 1)
            and (b_host_staged or _fac_needs_1q or c_q_disk_spill or _t3_promoted
                 or (coul_local_ok and coul_local_host))
        )

        load_cap = 2.0 * tile
        if budget > (psi_dev + F):
            _load_room = (
                (0.95 * budget - (psi_dev + F))
                if (0.95 * budget > (psi_dev + F))
                else (budget - (psi_dev + F))
            )
            load_cap = min(load_cap, max(0.5 * tile, _load_room))
        load_tmp = min(3.0 * PsiG, load_cap)
        load_b = psi_dev + F + load_tmp
        load_lbl = (
            "ISDF psi(G) load (host stream)" if psi_dev == 0.0
            else "ISDF psi(G) load (chunked)"
        )
        # Align PsiG spill check with runtime isdf_fitting._cct_factor_peak_bytes.
        cct_factor_peak = _cct_factor_peak_bytes(
            nq, mu, px, py, (0,), b_host_staged=c_host_stream,
        )
        psi_cct_spill = (not is_cpu) and (psi_dev > 0.0) and ((psi_dev + F + cct_factor_peak) > 0.75 * budget)
        cct_psi = 0.0 if psi_cct_spill else psi_dev
        cct_base = cct_psi + F + (0.0 if c_host_stream else QM)
        cct_per_col = c128 * max(1, mu // px) * (2.0 * n_par * (min(ns, 2) ** 2) + nq)
        cct_tile_cap = max(4.0 * tile, 2.0 * M)
        # Runtime _cct_column_sizing caps tile work at min(room_for_tile, tile_work_cap)
        # so tight budgets (e.g. 4.5 GB) never reserve 4 * 1 GiB above F + QM.
        if budget > cct_base:
            cct_room_target = (0.85 * budget - cct_base) if (0.85 * budget > cct_base) else (budget - cct_base)
            cct_tile_cap = min(cct_tile_cap, max(cct_per_col, cct_room_target))
        cct_ws = min((nk + n_par) * (ns ** 2) * M + F, cct_tile_cap)
        # Wave 27D: when b_host_staged=True, CCT streams C_q tiles directly to QHostSpill
        # without ever materializing full QM on GPU (GPU peak is F + cct_ws).
        cct_core = (F + cct_ws) if c_host_stream else (F + QM + cct_ws)
        cct_lbl = "zeta C_q host-stream" if c_host_stream else "zeta C_q column-tiled"
        cct_b = cct_psi + cct_core
        # Size local-batch round width against actual live Stage-1 base (including
        # cct_psi and respecting c_host_stream) so MemoryPlan matches runtime!
        _fac_base_live = cct_psi + F + (0.0 if c_host_stream else 2.0 * QM)
        _fac_loc_host = bool(coul_local_host)
        if c_host_stream and (not is_cpu) and (nq > 1):
            _host_per_k = single_eigh_ws + 2.0 * n2
            _avail_h = max(0.0, budget - (cct_psi + F))
            _k_h = max(1, min(max(1, q_per_rank), int(_avail_h // max(_host_per_k, 1.0))))
            fac_loc_b = cct_psi + F + float(_k_h) * _host_per_k
            _fac_loc_host = True
        elif single_eigh_ws > 0.0 and (budget - _fac_base_live) >= single_eigh_ws:
            _k_res = max(
                1, min(max(1, q_per_rank), int((budget - _fac_base_live) // single_eigh_ws))
            )
            fac_loc_b = _fac_base_live + float(_k_res) * single_eigh_ws
        elif (not is_cpu) and (nq > 1) and (cct_psi + F + single_eigh_ws + 2.0 * n2 <= budget):
            _host_per_k = single_eigh_ws + 2.0 * n2
            _k_h = max(
                1, min(max(1, q_per_rank), int((budget - cct_psi - F) // max(_host_per_k, 1.0)))
            )
            fac_loc_b = cct_psi + F + float(_k_h) * _host_per_k
            _fac_loc_host = True
        else:
            fac_loc_b = cct_psi + fac_core_loc
        fac_dist_b = cct_psi + fac_core_dist
        psi_during_fac = (
            float(getattr(z_plan, "psi_host_bytes", 0.0))
            if (z_plan is not None and z_plan.source == "host")
            else (psi_dev if psi_cct_spill else 0.0)
        )
        t3_z_live = (
            z_store_host
            if (z_plan is not None and z_plan.source == "host_passes")
            else 0.0
        )
        b_will_host = bool(_fac_needs_1q or b_host_staged or c_host_stream or (coul_local_ok and _fac_loc_host))
        eigh_host_live = (
            (psi_during_fac + c_q_host_live + t3_z_live) if b_will_host
            else (psi_dev if psi_cct_spill else 0.0)
        )
        fac_vacate_f = (not coul_local_ok) and (not bispinor) and _should_vacate_f(
            fac_dist_b, vacate_host_cap, eigh_host_live)
        if fac_vacate_f:
            fac_dist_b = max(0.0, fac_dist_b - F)
        if coul_local_ok:
            factor_b = fac_loc_b
            factor_scale = "O(P)" if (ranks > 1 and nq <= ranks) else "O(1)"
            factor_lbl = (
                "zeta B eigh (host local-batch)" if _fac_loc_host
                else "zeta B eigh (local 5.5*n2)"
            )
        else:
            factor_b = fac_dist_b
            factor_scale = "O(1)"
            if fac_vacate_f:
                factor_lbl = (
                    "zeta B eigh (1-q host, F vacated)" if fac_dist_1q_host
                    else "zeta B eigh (dist 1-q, F vacated)"
                )
            else:
                factor_lbl = (
                    "zeta B eigh (1-q host face)" if fac_dist_1q_host
                    else "zeta B eigh (dist 1-q)"
                )
            if fac_dist_1q_host:
                s2_host_extra = max(s2_host_extra, c_q_host_live)
                host_extra = max(host_extra, c_q_host_live)
        if not is_cpu:
            if psi_cct_spill:
                s2_host_extra = max(s2_host_extra, psi_dev)
                host_extra = max(host_extra, psi_dev)
            if b_will_host:
                s2_host_extra = max(s2_host_extra, eigh_host_live)
                host_extra = max(host_extra, eigh_host_live)
            if fac_vacate_f:
                s2_host_extra = max(s2_host_extra, eigh_host_live + F1)
                host_extra = max(host_extra, eigh_host_live + F1)

        vq_base, vq_1q_host = inv.vq_1q_route(
            deck, ranks, budget=budget, platform=backend, mesh_shape=(px, py),
            return_host_spill=v_host_staged,
            host_budget=host_share_explicit,
            ctx1_pending=ctx1_pending,
            z_plan_override=z_plan,
            linalg=layout,
        )
        vq_b = vq_base + bisp_extra_f + bisp_extra_v
        vq_op_host = c_q_host_live if c_q_disk_spill else QM
        z_vq_host = z_store_host + z_disk_vq_stage
        vq_host_live = (vq_op_host + z_vq_host) if vq_1q_host else z_vq_host
        vq_vacate_f = (not bispinor) and _should_vacate_f(vq_b, vacate_host_cap, vq_host_live)
        if vq_vacate_f:
            vq_b = max(0.0, vq_b - F)
        if not is_cpu:
            if vq_1q_host:
                s2_host_extra = max(s2_host_extra, vq_host_live)
                host_extra = max(host_extra, vq_host_live)
            if vq_vacate_f:
                s2_host_extra = max(s2_host_extra, vq_host_live + F1)
                host_extra = max(host_extra, vq_host_live + F1)
        if vq_vacate_f:
            vq_lbl = (
                "1-q V(q) face GEMM (host, F vacated)" if (vq_1q_host and v_host_staged)
                else ("1-q V(q) face GEMM (B host, F vacated)" if vq_1q_host
                      else "1-q V(q) face GEMM (F vacated)")
            )
        else:
            vq_lbl = (
                "1-q V(q) face GEMM (host-staged)" if (vq_1q_host and v_host_staged)
                else ("1-q V(q) face GEMM (B host)" if vq_1q_host else "1-q V(q) face GEMM (B+V+M)")
            )
        val_w = inv.validation_width(deck, ranks, budget=budget)
        if v_host_staged:
            # Wave 27D: V_q stays in QHostSpill; validation runs q=0 on GPU (1*M)
            # and all-parent finite checks on host (0 B GPU).
            val_b = F + 1.0 * M
            val_lbl = "Coulomb check (1-q host)"
        else:
            val_b = QM + F + inv.VALIDATION_PER_Q * val_w * M
            val_lbl = f"Coulomb check ({val_w}q x {inv.VALIDATION_PER_Q}M)"
        s2_bytes, s2_scale, s2_tensor = max(
            (
                (load_b, "O(1)", load_lbl),
                (cct_b, "O(1)", cct_lbl),
                (factor_b, factor_scale, factor_lbl),
                (mubatch_b, "O(1)", mb_lbl),
                (vq_b, "O(1)", vq_lbl),
                (val_b, "O(1)", val_lbl),
            ),
            key=lambda row: row[0],
        )
        if build_inventory:
            load_p = _put(
                "ISDF load", "ISDF load", psi_dev + F, load_tmp,
                "psi(G) device slice + faces" if psi_dev > 0 else "faces (psi(G) on host)",
                f"chunked band read + face exchange <= 2*TILE [{trace}]")
            if v_host_staged:
                check_p = _put(
                    "Coulomb all-q validation", "Coulomb all-q validation",
                    F, 1.0 * M, "faces (V_q on host)",
                    f"1-q Gamma check (1*M) + host parent scan [{trace}]")
            else:
                check_p = _put(
                    "Coulomb all-q validation", "Coulomb all-q validation",
                    QM + F, inv.VALIDATION_PER_Q * val_w * M, "V(q) + faces",
                    f"{inv.VALIDATION_PER_Q} M per q, width-{val_w} scan [{trace}]")
            st_inv["ISDF setup + I/O"] = (("only", max(load_p, check_p, key=lambda p: p.bytes())),)
            _put("zeta C = (psi psi)(psi psi)^H", "zeta CCT", cct_psi + F,
                 cct_ws if c_host_stream else (QM + cct_ws),
                 "faces (psi(G) on host)" if cct_psi == 0.0 else "psi(G) slice + faces",
                 (f"C_q host-stream + bounded column-tile ws <= max(4*TILE_BYTES, 2*M) [{trace}]"
                  if c_host_stream else
                  f"C_q + bounded column-tile ws <= max(4*TILE_BYTES, 2*M) [{trace}]"))
            fac_dist_ops = (
                (cct_psi if fac_vacate_f else (cct_psi + F))
                if fac_dist_1q_host
                else ((cct_psi + QM) if fac_vacate_f else (cct_psi + F + QM))
            )
            _fac_loc_ops = (cct_psi + F) if _fac_loc_host else (cct_psi + F + QM)
            st_inv["zeta factor B"] = (
                ("local", inv._p(
                    "zeta factor",
                    _fac_loc_ops,
                    max(0.0, fac_loc_b - _fac_loc_ops),
                    ("faces (C/B host local-batch)" if _fac_loc_host
                     else ("faces + C" if psi_cct_spill else "psi(G) slice + faces + C")),
                    (f"host-staged local-batch 5.5*n^2 (0 B ctx) [{trace}]"
                     if _fac_loc_host
                     else f"5.5 whole mu^2 per q owner + B [{trace}]"),
                    ranks)),
                ("distributed", inv._p(
                    "zeta factor",
                    fac_dist_ops,
                    (dist_eigh_extra + M) if fac_dist_1q_host else dist_eigh_extra,
                    ("F vacated (C/B 1-q host)" if fac_vacate_f
                     else ("faces (C/B 1-q host)" if fac_dist_1q_host else "faces + C/B")),
                    ("1-q host-staged face eigh 4*M + contexts" if has_donated_dist_la
                     else "1-q host-staged face eigh 6*M + contexts")
                     if fac_dist_1q_host else
                    ("1-q in-place face eigh (Q+3) M + contexts" if has_donated_dist_la
                     else "1-q in-place face eigh (Q+5) M + contexts"),
                    ranks)),
            )
            z_src = z_plan.source if z_plan is not None else "resident"
            z_passes = z_plan.n_r_passes if z_plan is not None else 1
            _put("zeta mu-batch", "zeta mu-batch", F + cpu_zstore, max(0.0, mb_min_base - F),
                 "faces + CPU ZStore" if cpu_zstore > 0 else "faces",
                 f"plan_zeta_route_g ({z_src}, {z_passes} pass{b_host_note}) smallest config")
            vq_res = (F if v_host_staged else (QM + F)) if vq_1q_host else (2.0 * QM + F)
            if vq_vacate_f:
                vq_res = max(0.0, vq_res - F)
            g_tile_lbl = z_plan.g_tile if z_plan is not None else 0
            _put("V(q)", "V(q)", min(vq_b, vq_res), max(0.0, vq_b - min(vq_b, vq_res)),
                 ("F vacated (B/V 1-q host)" if (vq_vacate_f and vq_1q_host and v_host_staged)
                  else ("faces (B/V 1-q host)" if (vq_1q_host and v_host_staged)
                        else ("V(q) + faces (B 1-q host)" if vq_1q_host else "B + V accumulator + faces"))),
                 f"plan_zeta_route_g G tile (g_tile={g_tile_lbl}) [{trace}]")

    _psi_cnt = "1*psi" if u["single_face"] else "2*psi"
    s1_bytes = (F + bisp_extra_f + bisp_extra_v) if (v_host_staged or (b_host_staged and mode == "x_only")) else res_s1_bytes
    s1_tensor = (
        f"psi_4c(npar={n_par}) + V_4c(q)/P" if bispinor
        else (f"{_psi_cnt}(npar={n_par},b,mu)/P (V(q) host-staged)" if s1_bytes < res_s1_bytes
              else f"{_psi_cnt}(npar={n_par},b,mu)/P + V(q)")
    )
    _s1_v_host = 0.0 if v_is_disk_backed else (c_q_host_live if c_q_disk_spill else QM)
    s1_host_extra = (
        _s1_v_host if (not is_cpu and (v_host_staged or (is_sc and scr_host_staged))) else 0.0
    )
    if not is_cpu:
        host_extra = max(host_extra, s1_host_extra)
    room = max(0.0, budget - res_s1_bytes)
    stages: list[StageEstimate] = [
        StageEstimate(
            "1. Resident psi & V(q)", s1_bytes, s1_scale, s1_tensor,
            host_peak_bytes=(None if is_cpu else float(host_base + s1_host_extra)),
        ),
        StageEstimate(
            "2. ISDF zeta & V(q)", s2_bytes, s2_scale, s2_tensor,
            host_peak_bytes=(None if is_cpu else float(host_base + s2_host_extra)),
        ),
    ]
    routes: list[RouteEstimate] = []
    s3_host_extra = 0.0

    forces_rpa = bool(getattr(deck, "forces_rpa", False))
    forces_carriers = bool(getattr(deck, "forces_carriers", False))
    forces_enabled = forces_rpa or forces_carriers
    forces_only = bool(getattr(deck, "forces_only", False)) and forces_enabled
    forces_stage_label = (
        "Forces (RPA + carriers)" if (forces_rpa and forces_carriers)
        else ("Forces (carriers)" if forces_carriers else "Forces (RPA)")
    )

    if forces_only:
        if mode != "x_only":
            routes.append(RouteEstimate(
                "coulomb_sqrt (eigh)", f"({nq},{mu},{mu})", coul_ws_shown, coul_route, coul_reason
            ))
        f_plan = inv.forces_plan(
            deck, ranks, mesh_shape=(px, py), tile_bytes=tile,
            budget_bytes=budget, resident_bytes=s1_bytes,
            host_budget_bytes=host_share, is_cpu=is_cpu, linalg=linalg,
            for_min_p=for_min_p,
        )
        f_host_extra = float(f_plan["host_bytes"])
        forces_disk_total = 0.0
        host_policies: list[str] = []
        if not is_cpu:
            host_extra = max(host_extra, f_host_extra)
            forces_disk_total = float(f_plan["disk_bytes"])
            if c_q_disk_spill or forces_disk_total > 0.0:
                host_policies.append("QDiskSpill")
            if v_is_disk_backed:
                host_policies.append("disk-V")
            if z_placement == "disk":
                host_policies.append("disk-ZStore")
            elif z_placement == "host":
                host_policies.append("host-ZStore")
        stages.append(StageEstimate(
            f"3. {forces_stage_label}",
            s1_bytes + float(f_plan["hbm_bytes"]),
            str(f_plan["scaling"]),
            str(f_plan["bottleneck"]),
            host_peak_bytes=(None if is_cpu else float(host_base + f_host_extra)),
        ))
        f_width = int(f_plan.get("q_per_group", 1))
        f_route = str(f_plan.get("route", "distributed-face"))
        f_forced = (
            str(linalg or "auto").strip().lower() == "distributed"
            or bool(_lx_mem.force_distributed_la())
        )
        f_reason = (
            f"width={f_width} static budget"
            if f_width > 1
            else ("forced distributed" if f_forced else "width=1 distributed")
        )
        routes.append(RouteEstimate(
            "forces", f"({nq},{mu},{mu})",
            float(f_plan.get("route_workspace_bytes", f_plan["hbm_bytes"])),
            f_route, f_reason,
        ))
        if build_inventory:
            _put(
                "Forces", "Forces",
                s1_bytes, float(f_plan["hbm_bytes"]),
                "psi faces + V(q)", str(f_plan["bottleneck"]),
            )
        h_peak_stage = None
        if not is_cpu and stages:
            hs = [(idx, s) for idx, s in enumerate(stages) if s.host_peak_bytes is not None]
            if hs:
                if host_extra > 0.0:
                    _, best_s = max(hs, key=lambda item: (round(float(item[1].host_peak_bytes), 3), item[0]))
                else:
                    _, best_s = max(hs, key=lambda item: float(item[1].host_peak_bytes))
                h_peak_stage = _short_stage(best_s.name)
        z_disk_total = (
            float(z_plan.store_bytes) * float(ranks)
            if (not is_cpu and z_placement == "disk" and z_plan is not None) else 0.0
        )
        c_q_disk_total = float(QM) * float(ranks) if (not is_cpu and c_q_disk_spill) else 0.0
        stage_scratch_disk_bytes = max(z_disk_total + c_q_disk_total, forces_disk_total)
        return _GWStageModel(
            stages=tuple(stages),
            routes=tuple(routes),
            host_extra=float(host_extra),
            host_bytes=float(host_base + host_extra),
            inventory=tuple(st_inv.items()),
            host_peak_stage=h_peak_stage,
            host_policies=tuple(host_policies),
            disk_poles_bytes=0.0,
            scratch_disk_bytes=stage_scratch_disk_bytes,
        )

    if mode != "x_only":
        routes.append(RouteEstimate(
            "coulomb_sqrt (eigh)", f"({nq},{mu},{mu})", coul_ws_shown, coul_route, coul_reason
        ))
        # 3. Screening chi0 & W (chi0 axis/face + IBZ acc0 + W Dyson + q-chunk persist_w0)
        if scr_host_staged and not is_cpu:
            host_extra = max(host_extra, float(scr_plan.host_bytes))

        chi = inv.chi0_route(deck, ranks, budget=budget, tile_bytes=int(tile),
                             mesh_shape=(px, py), v_on_host=scr_host_staged,
                             platform=plat_u)
        chi_b = float(chi["residents"] + chi["xla"]) + bisp_extra_f + bisp_extra_v
        chi_sub = chi.get("subtile_2d")
        chi_scale = (
            "O(sqrt(P))" if (chi["layout"] == "axis" and not chi_sub and ranks > 1)
            else "O(1)"
        )
        if chi_sub is not None:
            n_m_c, n_n_c = chi_sub
            chi_lbl = (
                f"chi0 axis {n_m_c}x{n_n_c} sub-tiles (acc0 host)" if scr_host_staged
                else f"chi0 axis {n_m_c}x{n_n_c} sub-tiles + acc0({n_q_scr}M)"
            )
        else:
            chi_lbl = (
                f"chi0 {chi['layout']} + acc0({n_q_scr}M, V host)" if scr_host_staged
                else f"chi0 {chi['layout']} banks + acc0({n_q_scr}M)"
            )
        chi_to_host = bool(scr_host_staged and chi_sub is not None)
        w_slice_b = F if chi_to_host else ((QM_scr + F) if scr_host_staged else (QM + QM_scr + F))

        ctx_term = _lx_mem.Term(dyson_contexts, source=f"lxkit.legs {backend} contexts")
        dyson_room_res = max(0.0, alloc_room_est)
        loc_p, dist_p = dyson_route_prices(
            mu, n_q_scr, ranks, ctx_term, lu_ws, q_chunk=qc,
            donate_cuda=has_donated_dist_la, room_bytes=dyson_room_res,
        )
        beside_b = F + bisp_extra_f + bisp_extra_v
        dyson_local_total = float(loc_p.bytes()) + beside_b
        # Resident distributed Dyson executes jit(_prep) while V_q, chi0, and W_out
        # are all live (3*QM + F + 2*qc*M out + ~3.3*qb*M panel_matmul temp; calibrated on
        # 16-GPU MoS2 8x8 Run A: 43.6 GB est vs 44.55 GB measured).
        qb_res = dyson_a_build_q_block(qc, M, dyson_room_res)
        prep_res_xla = (2.0 * float(qc) + 3.3 * float(qb_res)) * M
        prep_res_total = 3.0 * QM_scr + beside_b + prep_res_xla + dyson_contexts
        dyson_dist_raw = float(dist_p.bytes()) + beside_b if lu_ws is not None else dyson_local_total
        if is_scalar_tangential and not scr_host_staged:
            _, _, tan_res_peak = tangential_resident_peak_bytes(
                n_mu=mu, n_q=n_q_scr, ranks=ranks, F_bytes=beside_b,
                lu_ws_bytes=(float(lu_ws_t2_bytes) if lu_ws_t2_bytes is not None else 0.0),
                contexts_bytes=dyson_contexts,
            )
            dyson_dist_total = tan_res_peak
        else:
            dyson_dist_total = (
                max(dyson_dist_raw, prep_res_total) if lu_ws is not None else dyson_local_total
            )
        dyson_local_ws = max(0.0, dyson_local_total - res_s1_bytes)
        dyson_local_ok = (
            layout != "distributed"
            and tiles_mesh
            and dyson_local_ws <= room
            and not (n_q_scr < ranks and single_eigh_ws > single_dist_thresh)
        )
        dyson_t2_local_ws = 3.0 * M + 5.0 * n2
        dyson_t2_local_total = beside_b + dyson_t2_local_ws
        dyson_t2_local_ok = (
            scr_host_staged
            and layout != "distributed"
            and tiles_mesh
            and not (n_q_scr < ranks and single_eigh_ws > single_dist_thresh)
            and dyson_t2_local_total <= budget
        )
        dyson_t2_raw = (float(scr_plan.dyson_t2_bytes) + bisp_extra_v) if scr_plan is not None else 0.0
        dyson_host_live = float(scr_plan.host_bytes) if scr_plan is not None else 0.0
        # When Dyson already fits GPU budget without vacating F, gate F vacation by dynamic
        # host_share (budget minus HOST_BASE) so we do not push total Host RAM past 80% node share.
        # When Dyson would hard-OOM GPU (> budget), allow up to vacate_host_cap (matching eigh).
        dyson_vacate_cap = vacate_host_cap if (dyson_t2_raw > budget) else host_share
        dyson_vacate_f = (
            scr_host_staged and (not dyson_t2_local_ok) and (not dyson_local_ok) and (not bispinor)
            and _should_vacate_f(dyson_t2_raw, dyson_vacate_cap, dyson_host_live)
        )
        lu_ws_t2_eff = lu_ws_t2
        if dyson_vacate_f and _query_lu_ws is not None:
            lu_ws_t2_eff = _query_lu_ws(2, ar_override=budget)
        staged_lu_ok = lu_ws_t2_eff is not None
        dyson_ws_shown = dyson_local_ws
        if dyson_t2_local_ok:
            w_dyson_b = dyson_t2_local_total
            w_dyson_scale = "O(P)" if (ranks > 1 and n_q_scr <= ranks) else "O(1)"
            w_dyson_lbl = "host Dyson T2 local-batch (5*n2)"
            dyson_route = "local-batch"
            dyson_reason = f"host-staged T2 local-batch (<= {fmt_gb(budget)})"
            dyson_ws_shown = dyson_t2_local_ws
            s3_host_extra = max(s3_host_extra, dyson_host_live)
        elif scr_host_staged and (not dyson_local_ok) and staged_lu_ok:
            if dyson_vacate_f:
                lu_new = float(lu_ws_t2_eff.at(ranks)) if lu_ws_t2_eff is not None else 0.0
                vac_budget = max(0.0, budget - bisp_extra_f - bisp_extra_v)
                dyson_room_vac = float(dyson_room(
                    mu, n_q_scr, ranks, vac_budget, dyson_contexts, vac_budget,
                    q_chunk=1, host_staged_tier=2, donate_lu=has_donated_dist_la,
                ))
                panel_cap_t2 = float(dyson_panel_cap_bytes(M, dyson_room_vac, width=1))
                if has_donated_dist_la:
                    dyson_t2_core_vac = max(3.0 * M + lu_new, 3.0 * M + panel_cap_t2)
                else:
                    dyson_t2_static_vac = max(4.0 * M + lu_new, 4.0 * M + panel_cap_t2)
                    dyson_t2_core_vac = (
                        max(dyson_t2_static_vac, 5.0 * M + lu_new)
                        if is_ppm else dyson_t2_static_vac
                    )
                w_dyson_b = dyson_t2_core_vac + bisp_extra_f + bisp_extra_v + dyson_contexts
                w_dyson_lbl = "1-q host Dyson T2 (F vacated)"
                dyson_reason = "host-staged T2 (1-q, F vacated)"
                s3_host_extra = max(s3_host_extra, dyson_host_live + F1)
                host_extra = max(host_extra, dyson_host_live + F1)
            else:
                w_dyson_b = dyson_t2_raw
                w_dyson_lbl = "1-q host Dyson T2 + LU+ctx"
                dyson_reason = "host-staged T2 (1-q)"
                s3_host_extra = max(s3_host_extra, dyson_host_live)
            w_dyson_scale = "O(1)"
            dyson_route = "distributed-face"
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
            if is_scalar_tangential and not scr_host_staged and int(sweep_samples) > 0 and ranks > 1:
                # What the sweep holds with a group of its samples; the routes above are decided without them.
                # Beside the samples the LU has no room for its one-tile layout.
                with inv._quiet():
                    lu_beside = float(dyson_lu_workspace(mu, px, py, platform=plat_u, room=0.0).at(ranks))
                w_dyson_b, group = tangential_sweep_peak_bytes(
                    n_mu=mu, n_q=n_q_scr, ranks=ranks, F_bytes=beside_b, n_samples=int(sweep_samples),
                    fit_bytes=tangential_fit_bytes(mu, px, py, n_q=nq, trs_allowed=trs_allowed,
                                                   room=budget, platform=plat_u) + QM + F,
                    budget_bytes=budget,
                    lu_ws_bytes=lu_beside, contexts_bytes=dyson_contexts,
                )
                w_dyson_lbl = f"{group} of {int(sweep_samples)} samples + dist Dyson"
            dyson_route = "distributed-face"
            dyson_reason = (f"ws {fmt_gb(dyson_local_ws)} > room"
                            if dyson_local_ws > room else "nq < P, ws > 3 GiB")
        slab_cap = float(256 << 20)
        persist_stage = min(QM, max(M, slab_cap)) + min(QM, slab_cap)
        if persist_w0:
            if scr_host_staged:
                persist_res = M + F + bisp_extra_f + bisp_extra_v
                persist_b = persist_res + persist_stage
                persist_lbl = "persist_w0 (1-q host stream)"
            else:
                persist_res = QM + (2 if (is_ppm and mode != "hl_ppm") else 1) * QM + F + bisp_extra_f + bisp_extra_v
                persist_b = persist_res + persist_stage
                persist_lbl = "persist_w0 (V+W+F+q_chunk)"
        else:
            persist_res = 0.0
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
        if scr_host_staged and not is_cpu:
            s3_host_extra = max(s3_host_extra, float(scr_plan.host_bytes))
        stages.append(StageEstimate(
            "3. Screening chi0 & W", s3_bytes, s3_scale, s3_tensor,
            host_peak_bytes=(None if is_cpu else float(host_base + s3_host_extra)),
        ))
        routes.append(RouteEstimate(
            "sample_dyson (LU)", f"({nq},{mu_eff},{mu_eff})", dyson_ws_shown, dyson_route, dyson_reason
        ))
        if build_inventory:
            v_src = "faces (V_q on host)" if scr_host_staged else "V(q) + faces"
            _put("chi0", "chi0", chi["residents"], chi["xla"], v_src, f"{chi['source']} [{trace}]")
            _put("W slice to IBZ", "W slice to IBZ",
                 F if scr_host_staged else (QM + F),
                 0.0 if chi_to_host else QM,
                 v_src,
                 (f"chi0 streamed directly to IBZ QHostSpill (0 B slice) [{trace}]"
                  if chi_to_host else f"IBZ-sliced chi0 (QM) [{trace}]"))
            beside_p = inv._p("W", beside_b, 0.0, "faces", "", ranks)
            if dyson_t2_local_ok:
                t2_local_price = _lx_mem.Price(
                    operands=_lx_mem.Term(float(beside_b), source="faces (host-staged T2 local-batch)"),
                    xla=_lx_mem.Term(
                        float(dyson_t2_local_ws),
                        source="host-staged T2 local-batch Dyson (3*M + 5*n^2, 0 B ctx)"),
                    ranks=ranks, label="W")
                st_inv["W"] = (("local", t2_local_price),)
            elif scr_host_staged and staged_lu_ok:
                beside_eff = (bisp_extra_f + bisp_extra_v) if dyson_vacate_f else beside_b
                staged_w_tot = float(w_dyson_b)
                lu_t2_at_p = float(lu_ws_t2_eff.at(ranks))
                dist_price = _lx_mem.Price(
                    operands=_lx_mem.Term(
                        float(beside_eff),
                        source="F vacated (1-q host Dyson)" if dyson_vacate_f else "faces (1-q host Dyson)",
                    ),
                    xla=_lx_mem.Term(
                        max(0.0, staged_w_tot - float(beside_eff) - lu_t2_at_p - float(dyson_contexts)),
                        source="Wave 27G host-staged 1-q Dyson T2 workspace"),
                    vendor=lu_ws_t2_eff,
                    outside=ctx_term, ranks=ranks, label="W")
                st_inv["W"] = (("local", loc_p + beside_p), ("distributed", dist_price))
            else:
                if lu_ws is not None:
                    dist_base = dist_p + beside_p
                    if prep_res_total > dyson_dist_raw:
                        dist_res_price = dist_base + _lx_mem.Price(
                            xla=_lx_mem.Term(
                                float(prep_res_total - dyson_dist_raw),
                                source="Dyson jit(_prep) A/B build workspace beyond LU",
                            ),
                            ranks=ranks,
                        )
                    else:
                        dist_res_price = dist_base
                else:
                    dist_res_price = None
                st_inv["W"] = (("local", loc_p + beside_p),) + (
                    () if dist_res_price is None else (("distributed", dist_res_price),))
            if persist_w0:
                _put("W persist", "W persist", persist_res, persist_stage,
                     "1-q W0 slab + faces (QHostSpill)" if scr_host_staged else "V(q) + live W(q) + faces",
                     ("1-q streamed unpack + 256 MiB SlabIO staging" if scr_host_staged
                      else "q-chunk unpack (<= max(M, 256 MiB)) + 256 MiB SlabIO staging"))

        # 4. Pole fit (only tangential)
        if is_tangential:
            r_est, ritz_1q_ws = tangential_stage4_ritz_1q_ws(mu, px, py)
            # Local constructor runs parent_batch = P = 1 parent/rank per round (single_ws),
            # not all q_per_rank parents concurrently.
            ritz_local_ws = float((10 * r_est * r_est + 4 * mu * r_est) * c128 + (32 << 20))
            ritz_face_ws = max(
                float(nq * (6 * r_est * r_est + 4 * mu * r_est) * c128) / ranks + (32 << 20),
                ritz_1q_ws,
            )
            s4_host_extra = s1_host_extra if (is_scalar_tangential and not is_cpu) else 0.0
            s4_base = s1_bytes if is_scalar_tangential else res_s1_bytes
            s4_room = max(0.0, budget - s4_base) if is_scalar_tangential else room
            ritz_local_ok = (
                layout != "distributed"
                and (not (is_scalar_tangential and v_host_staged))
                and (layout == "local" or tiles_mesh)
                and ritz_local_ws <= s4_room
                and not (nq < ranks and (8 * c128 * r_est * r_est) > single_dist_thresh and layout != "local")
            )
            if ritz_local_ok:
                s4_bytes = s4_base + ritz_local_ws
                s4_tensor = "local Gram/Ritz [1/rank,R,R]"
                ritz_route, ritz_reason = "local-batch", "fits room (1 a2a in/out)"
            elif is_scalar_tangential:
                # Wave 29 Seam C: 1-q streamed H_pinv + face_batch=1 + F-vacation if tight.
                s4_with_f = (s4_base + (M if v_host_staged else 0.0)
                             + tangential_fit_bytes(mu, px, py, n_q=nq, trs_allowed=trs_allowed,
                                                    room=budget, platform=plat_u))
                s4_vacate_f = (not is_cpu) and _should_vacate_f(
                    s4_with_f, vacate_host_cap if (s4_with_f > budget) else host_share, s4_host_extra)
                if s4_vacate_f:
                    s4_bytes = max(0.0, s4_with_f - F)
                    s4_tensor, ritz_reason = "face Gram/Ritz [1-q, F vacated]", "1-q host-staged (F vacated)"
                    s4_host_extra = s4_host_extra + F1
                    host_extra = max(host_extra, s4_host_extra)
                else:
                    s4_bytes = s4_with_f
                    s4_tensor = ("face Gram/Ritz [1-q, H_pinv host]" if v_host_staged
                                 else "face Gram/Ritz [1-q,R/Px,R/Py]")
                    ritz_reason = ("1-q host-staged" if v_host_staged
                                   else ("linalg=distributed" if layout == "distributed"
                                         else f"ws {fmt_gb(ritz_local_ws)} > room"))
                ritz_route = "distributed-face"
            else:
                s4_bytes = res_s1_bytes + ritz_face_ws
                s4_tensor, ritz_route = "face Gram/Ritz [q,R/Px,R/Py]", "distributed-face"
                ritz_reason = "linalg=distributed" if layout == "distributed" else f"ws {fmt_gb(ritz_local_ws)} > room"
            stages.append(StageEstimate(
                "4. Pole fit W(q,omega)", s4_bytes, "O(1)", s4_tensor,
                host_peak_bytes=(None if is_cpu else float(host_base + s4_host_extra)),
            ))
            routes.append(RouteEstimate(
                "gram_reduction (Ritz)", f"({nq},{r_est},{r_est})", ritz_local_ws, ritz_route, ritz_reason
            ))

    # 5. Self-energy Sigma (one-shot releases V_q after fit_ppm; tau_sweep picks axis vs face,
    # and auto-slabs host poles into K slabs on accelerators if face still exceeds budget).
    sigma_idx = len(stages) + 1
    is_static_sigma = mode in ("x_only", "cohsex")
    if kgrid_ok and fft_ok:
        _sig_new = lambda sl, st: inv._sigma_new(deck, ranks, static=st, sum_layout=sl, platform=backend, mesh_shape=(px, py))
        sig_pass_axis, sig_pass_face = _sig_new("axis", is_static_sigma), _sig_new("face", is_static_sigma)
        need_ex_pass = build_inventory or ((is_ppm or is_scalar_tangential) and scr_host_staged)
        sig_pass_ex_face = sig_pass_face if is_static_sigma else (_sig_new("face", True) if need_ex_pass else 0.0)
        sig_pass_ex_axis = sig_pass_axis if is_static_sigma else (_sig_new("axis", True) if need_ex_pass else 0.0)
    else:
        sig_pass_face = min(tile, c128 * n_par * nb_s * mu * ns / ranks) + c128 * nk * nb_s * nb_s / ranks
        sig_pass_axis = (px + py) * F1 + sig_pass_face
        sig_pass_ex_face = sig_pass_face
        sig_pass_ex_axis = sig_pass_axis

    def _try_sigma_subtile(
        dk, *, base_no_poles: float, pole_store_b: float, static: bool = False,
        nb_override: int | None = None, row_w_extra_col: float = 0.0,
        row_w_extra_const: float = 0.0, is_tangential_synth: bool = False,
    ):
        if not (kgrid_ok and fft_ok):
            return None
        return inv.sigma_subtile_2d_route(
            dk, ranks, base_no_poles=base_no_poles, pole_store=pole_store_b,
            budget=budget, platform=backend, mesh_shape=(px, py),
            static=static, nb_override=nb_override,
            row_w_extra_col=row_w_extra_col, row_w_extra_const=row_w_extra_const,
            is_tangential_synth=bool(is_tangential_synth),
        )

    def _tan_extra_w_pair(t_info) -> float:
        rw = t_info["row_window"]
        return (
            max(0.0, 2.0 * float(nq - int(t_info["b"])) * c128 * float(rw) * float(mu // py))
            if rw is not None else 0.0
        )

    keep_v = bool(include_hartree) if self_consistent is None else bool(self_consistent)
    v_kept = 0.0 if v_host_staged else (QM if keep_v else 0.0)
    base_ex = F + bisp_extra_f + bisp_extra_v
    ex_res_cpu = (
        QM + (QM if (n_pole and mode != "x_only") else (2.0 * QM if (is_ppm and mode != "hl_ppm") else (QM if mode != "x_only" else 0.0)))
        + base_ex
    )
    sub_ex = None
    if v_host_staged and (not is_cpu):
        # Wave 27D: host-staged V_q streams 2D sub-tiles directly into Sigma_x
        # without ever materializing full 1.0 * QM on GPU.
        sub_ex = _try_sigma_subtile(deck, base_no_poles=base_ex, pole_store_b=QM, static=True)
        if sub_ex is not None:
            ex_res = base_ex + float(sub_ex["poles_sub"])
            sig_ex_new = float(sub_ex["pass_new"])
        else:
            ex_res = base_ex + M
            sig_ex_new = sig_pass_ex_face
    else:
        ex_res = ex_res_cpu if is_cpu else (QM + base_ex)
        ex_room = max(0.0, budget - ex_res)
        ex_gate = min(0.90 * ex_room, max(0.0, 0.84 * budget - ex_res))
        sig_ex_new = (
            sig_pass_ex_axis
            if (sig_pass_ex_axis <= ex_gate or (is_cpu and (ex_res + sig_pass_ex_axis) <= budget))
            else sig_pass_ex_face
        )
    ex_peak = ex_res + sig_ex_new
    pole_store = 0.0
    pole_host = 0.0
    fit_b = 0.0
    fit_lbl = ""
    tan_info = None

    qm_pole = QM
    if mode != "x_only":
        if mode == "hl_ppm":
            # 1-q tiled G-space HL-PPM projection on IBZ nq with room-sized pole
            # batching (K_blk down to 1 -> <= 4*M GPU HBM) and O(N_G^0) host zeta.
            if scr_host_staged:
                fit_ppm_b = max(base_ex + 4.0 * M, ex_peak)
            else:
                fit_ppm_b = 2.0 * QM + F + 4.0 * M + v_kept + bisp_extra_f + bisp_extra_v
        elif scr_host_staged:
            # Wave 27F host-direct radix tail selection uses 0 B GPU + <= 0.25 * M
            # 1-q uint8 orbit interior beside base_ex, while early Sigma_x and
            # invalid_static stream 2D sub-tiles when V_q is host-staged
            # (base_ex + subtile_x instead of QM + base_ex + axis).
            fit_ppm_b = max(base_ex + 0.25 * M, ex_peak)
        else:
            # Wave 23 in-place donated 1-q GN-PPM fit (or 1-q tiled G-space HL-PPM projection on IBZ nq).
            fit_base = max(
                QM + 2.0 * qm_pole + F,
                (2.5625 if trs_allowed else 3.5625) * qm_pole + F + 2.0 * M,
            )
            fit_ppm_b = fit_base + v_kept + bisp_extra_f + bisp_extra_v
    else:
        fit_ppm_b = 0.0

    tan_w_extra_col = 0.0
    tan_w_extra_const = 0.0
    tan_base_no_w = 0.0
    if mode == "x_only":
        tau_res = ex_res if v_host_staged else (QM + base_ex)
    elif mode == "cohsex":
        tau_res = base_ex if v_host_staged else (2.0 * QM + base_ex)
    elif is_ppm:
        fit_b = fit_ppm_b
        ppm_tag = "HL-PPM" if mode == "hl_ppm" else "GN-PPM"
        fit_lbl = (
            f"{ppm_tag} fit (1-q host-staged)" if scr_host_staged
            else (
                "HL-PPM G-space f-sum poles (1-q tiled)"
                if mode == "hl_ppm" else "GN-PPM fit (Wc pair, V freed)"
            )
        )
        if mode == "hl_ppm":
            # SharedPoleSource passes 1D scalar Omega (0 B face overhead); 1-pole batch
            # floor is 1.0 * qm_pole on GPU, while K+1=25 poles stage to QHostSpill/QDiskSpill.
            pole_store = 1.0 * qm_pole
            pole_host = 25.0 * qm_pole
        else:
            # Broken-TRS allocates B_branch = B +/- B_odd alongside Omega, B, B_odd (3.5*qm_pole device;
            # only 2.5*qm_pole stored on host since B_branch is materialized on device per branch).
            pole_store = (1.5 if trs_allowed else 3.5) * qm_pole
            pole_host = (1.5 if trs_allowed else 2.5) * qm_pole
        tau_res = v_kept + pole_store + F + bisp_extra_f + bisp_extra_v
    elif is_scalar_tangential:
        # Wave 29 Seam D: scalar tangential has no dense B(q,mu,nu) pole store;
        # low-rank factors stay GPU-resident and V_q is released/host-staged.
        from gw.mpa.sigma import _W_PAIR_TILES
        _tan_extra_tiles = max(0.0, float(_W_PAIR_TILES) - 2.0)
        tan_budget = max(1.0, budget - (v_kept + F))
        if n_pole > 0:
            tan_info = inv._tangential_route(deck, ranks, budget=tan_budget, mesh_shape=(px, py))
            tan_res = float(tan_info["resident"])
            row_win = tan_info["row_window"]
            tan_b = int(tan_info["b"])
            tan_width = int(tan_info["width"])
            tan_w_extra_col = _tan_extra_tiles * c128 * float(tan_b)
            tan_w_extra_const = (c128 * float(tan_b) * float(tan_width)) if tan_info["layout"] == "axis" else 0.0
            tan_ws = float(tan_info["workspace"]) + _tan_extra_w_pair(tan_info)
        else:
            tan_res = 0.0
            row_win = None
            tan_w_extra_col = _tan_extra_tiles * c128 * float(nq)
            tan_w_extra_const = 0.0
            tan_ws = 0.0
        tan_base_no_w = v_kept + F + tan_res + bisp_extra_f + bisp_extra_v
        # 1x1 Resident fast path holds the synthesized W pair + workspace
        # (_W_PAIR_TILES * QM, matching Stage-2 mpa/sigma.py w_1x1_extra) when
        # row_window is None; when 1x1 exceeds gate_tau, _select_tau_sweep enters
        # 2D sub-tile "axis" with pole_store=0 (R-pass fused synthesis from
        # GPU-resident low-rank factors).
        tau_res = tan_base_no_w + (float(_W_PAIR_TILES) * QM if row_win is None else 0.0)
        sig_pass_face_mp = max(sig_pass_face, tan_ws)
        sig_pass_axis_mp = max(sig_pass_axis, tan_ws) if row_win is not None else sig_pass_axis
    else:
        if n_pole > 0 and mode != "cd":
            tan_budget = max(1.0, budget - (2.0 * QM + F))
            tan_info = inv._tangential_route(deck, ranks, budget=tan_budget, mesh_shape=(px, py))
            tan_ws = float(tan_info["workspace"]) + _tan_extra_w_pair(tan_info)
            tau_res = 2.0 * QM + F + tan_info["resident"] + bisp_extra_f + bisp_extra_v
            sig_pass_face_mp = max(sig_pass_face, tan_ws)
            sig_pass_axis_mp = max(sig_pass_axis, tan_ws)
        else:
            tau_res = v_kept + 2.0 * QM + F + bisp_extra_f + bisp_extra_v
            sig_pass_face_mp = sig_pass_face
            sig_pass_axis_mp = sig_pass_axis

    if mode in ("x_only", "cohsex") or is_ppm:
        sig_pass_face_mp = sig_pass_face
        sig_pass_axis_mp = sig_pass_axis

    # sigma_pass_bytes already includes sum-band banks for axis (0 for face) + projection faces.
    max_slabs = max(1, mu // px)

    disk_backed_poles = bool(scr_plan is not None and getattr(scr_plan, "disk_backed_poles", False))
    if mode == "hl_ppm" and not is_cpu and not disk_backed_poles:
        if host_share is not None and (25.0 * qm_pole) > 0.75 * float(host_share):
            disk_backed_poles = True
    pole_loc_tag = "disk poles" if disk_backed_poles else "host poles"
    is_pole_batch = bool(is_ppm)

    def _select_tau_sweep(res_bytes: float, axis_new: float, face_new: float):
        if is_pole_batch and pole_store > 0.0:
            base_no_poles = res_bytes - pole_store
            need_1x1 = pole_store + axis_new
        elif is_scalar_tangential:
            base_no_poles = tan_base_no_w
            need_1x1 = (res_bytes - tan_base_no_w) + axis_new
        else:
            base_no_poles = res_bytes
            need_1x1 = axis_new
        room_tau = max(0.0, budget - base_no_poles)
        headroom_tau = max(0.0, 0.84 * budget - base_no_poles)
        gate_tau = min(0.90 * room_tau, headroom_tau)
        if need_1x1 <= gate_tau:
            return (
                res_bytes, axis_new, "O(sqrt(P))" if ranks > 1 else "O(1)",
                "rho_x + V_q tile (TILE cap)" if mode == "x_only" else "Sigma axis banks + tau sweep",
                f"axis sum-band + row pass [{trace}]",
                False,
            )
        if (not is_cpu) and is_pole_batch and pole_store > 0.0:
            sub_sig = _try_sigma_subtile(deck, base_no_poles=base_no_poles, pole_store_b=pole_store)
            if sub_sig is not None:
                n_m, n_n = sub_sig["subtile_2d"]
                return (
                    base_no_poles + sub_sig["poles_sub"],
                    sub_sig["pass_new"],
                    "O(1)",
                    f"Sigma axis {n_m}x{n_n} sub-tiles ({pole_loc_tag})",
                    f"axis {n_m}x{n_n} sub-tile + {pole_loc_tag} [{trace}]",
                    True,
                )
        if (not is_cpu) and is_scalar_tangential:
            sub_sig = _try_sigma_subtile(
                deck, base_no_poles=base_no_poles, pole_store_b=0.0,
                row_w_extra_col=tan_w_extra_col, row_w_extra_const=tan_w_extra_const,
                is_tangential_synth=True,
            )
            if sub_sig is not None:
                n_m, n_n = sub_sig["subtile_2d"]
                return (
                    base_no_poles + float(sub_sig["poles_sub"]),
                    float(sub_sig["pass_new"]),
                    "O(1)",
                    f"Sigma axis {n_m}x{n_n} sub-tiles",
                    f"axis {n_m}x{n_n} sub-tile tangential synth [{trace}]",
                    False,
                )
        if (res_bytes + axis_new) <= budget:
            return (
                res_bytes, axis_new, "O(sqrt(P))" if ranks > 1 else "O(1)",
                "rho_x + V_q tile (TILE cap)" if mode == "x_only" else "Sigma axis banks + tau sweep",
                f"axis sum-band + row pass [{trace}]",
                False,
            )
        if ((not is_cpu) and is_pole_batch and pole_store > 0.0
                and max_slabs >= 2):
            # Wave 24C automatic K-slab host-staged pole_store (1x PCIe across all tau nodes),
            # sharing face_pole_k_slabs with runtime choose_sigma_pole_slabs so planner & runtime agree.
            base_no_poles = res_bytes - pole_store
            k_slabs = face_pole_k_slabs(
                max_slabs, pole_store, face_new, max(0.0, budget - base_no_poles),
                gate_1x1=gate_tau,
            )
            if k_slabs is not None:
                return (
                    base_no_poles + pole_store / float(k_slabs), face_new, "O(1)",
                    f"Sigma face + {k_slabs}-slab {pole_loc_tag}",
                    f"face sum-band + {k_slabs}-slab {pole_loc_tag} [{trace}]",
                    True,
                )
        return (
            res_bytes, face_new, "O(1)",
            "rho_x + V_q tile (TILE cap)" if mode == "x_only" else "Sigma face + tau sweep",
            f"face sum-band (borrowed faces) + row pass [{trace}]",
            False,
        )

    if mode == "x_only" and v_host_staged:
        tau_res_eff = ex_res
        tau_xla_eff = sig_ex_new
        sig_scale = "O(1)"
        if sub_ex is not None:
            n_m_x, n_n_x = sub_ex["subtile_2d"]
            sig_lbl = f"Sigma_x axis {n_m_x}x{n_n_x} sub-tiles (V host)"
            sig_inv_desc = f"axis {n_m_x}x{n_n_x} sub-tile + host V(q) [{trace}]"
        else:
            sig_lbl = "Sigma_x 1-q stream (V host)"
            sig_inv_desc = f"1-q streamed host V(q) [{trace}]"
        poles_on_host = False
    elif mode == "cohsex" and v_host_staged and (not is_cpu):
        sub_coh = _try_sigma_subtile(
            deck, base_no_poles=base_ex, pole_store_b=QM, static=True, nb_override=int(u["nb_face"]),
        )
        if sub_coh is not None:
            n_m_c, n_n_c = sub_coh["subtile_2d"]
            tau_res_eff = base_ex + float(sub_coh["poles_sub"])
            tau_xla_eff = float(sub_coh["pass_new"])
            sig_scale = "O(1)"
            sig_lbl = f"COHSEX axis {n_m_c}x{n_n_c} sub-tiles (host W/V)"
            sig_inv_desc = f"axis {n_m_c}x{n_n_c} sub-tile + host W/V [{trace}]"
        else:
            tau_res_eff = base_ex + M
            tau_xla_eff = sig_pass_face_mp
            sig_scale = "O(1)"
            sig_lbl = "COHSEX 1-q stream (host W/V)"
            sig_inv_desc = f"1-q streamed host W/V [{trace}]"
        poles_on_host = False
    else:
        tau_res_eff, tau_xla_eff, sig_scale, sig_lbl, sig_inv_desc, poles_on_host = _select_tau_sweep(
            tau_res, sig_pass_axis_mp, sig_pass_face_mp
        )
    tau_sweep_b = tau_res_eff + tau_xla_eff
    sigma_pole_host = 0.0 if disk_backed_poles else pole_host
    if poles_on_host:
        s5_host_extra = sigma_pole_host + (_s1_v_host if (is_sc and v_host_staged) else 0.0)
        host_extra = max(host_extra, s5_host_extra)
    elif mode == "cohsex" and v_host_staged and not is_cpu:
        s5_host_extra = QM * (1.0 if (scr_plan is not None and scr_plan.disk_backed_v) else 2.0)
        host_extra = max(host_extra, s5_host_extra)
    elif mode == "x_only" and v_host_staged and not is_cpu:
        s5_host_extra = _s1_v_host
        host_extra = max(host_extra, s5_host_extra)
    else:
        s5_host_extra = _s1_v_host if (is_sc and v_host_staged and not is_cpu) else 0.0
        if not is_cpu:
            host_extra = max(host_extra, s5_host_extra)

    sig_cands = [(tau_sweep_b, sig_scale, sig_lbl)]
    if fit_b > 0.0:
        sig_cands.append((fit_b, "O(1)", fit_lbl))
    if is_scalar_tangential and v_host_staged and ex_peak > 0.0:
        ex_lbl = (
            f"Sigma_x axis {sub_ex['subtile_2d'][0]}x{sub_ex['subtile_2d'][1]} sub-tiles (V host)"
            if sub_ex is not None else "Sigma_x 1-q stream (V host)"
        )
        sig_cands.append((ex_peak, "O(1)", ex_lbl))

    hartree_res = 0.0
    hartree_sphere = 0.0
    hartree_xla = 0.0
    if include_hartree and fft_ok:
        from gw.qsgw_density import DENSITY_BOX_COPIES, density_band_chunk
        from runtime.tiles import TILE_BYTES, tile_units
        n_r = int(fft_t[0] * fft_t[1] * fft_t[2])
        nb_h = inv._pad(nb_s, ranks)
        nb_loc = nb_h // ranks
        hartree_sphere = c128 * n_par * nb_h * ns * ng / ranks
        hartree_res = (F + bisp_extra_f + bisp_extra_v) if scr_host_staged else ex_res
        h_unchunked = bool(deck.hartree_unchunked)
        hartree_room = (
            max(0.0, float(budget) - float(hartree_res))
            if float(budget) > 0.0
            else 4.0 * float(TILE_BYTES)
        )
        d_chunk = nb_loc if h_unchunked else (
            1 if hartree_room <= 0.0 else density_band_chunk(
                n_loc=nb_loc, k_tile=1, ns=ns, n_grid=n_r,
                room_bytes=hartree_room)
        )
        density_b = (2 if h_unchunked else DENSITY_BOX_COPIES) * c128 * d_chunk * ns * n_r
        per_band = 4.0 * c128 * ns * n_r
        sw_chunk = -(-nb_loc // -(-nb_loc // tile_units(per_band, nb_loc)))
        sweep_b = 4.0 * c128 * nb_loc * ns * inv._pad(ng, ranks) + 2.0 * c128 * nb_h * nb_h + per_band * sw_chunk
        hartree_xla = max(density_b, sweep_b)
        sig_cands.append((hartree_res + hartree_sphere + hartree_xla, "O(1)", "Sigma Hartree (sphere+box)"))

    s5_bytes, s5_scale, s5_tensor = max(sig_cands, key=lambda row: row[0])
    sigma_label = (
        f"{sigma_idx}. Bare exchange Sigma_x" if mode == "x_only"
        else f"{sigma_idx}. Static COHSEX Sigma" if mode == "cohsex"
        else f"{sigma_idx}. Self-energy Sigma"
    )
    stages.append(StageEstimate(
        sigma_label, s5_bytes, s5_scale, s5_tensor,
        host_peak_bytes=(None if is_cpu else float(host_base + s5_host_extra)),
    ))

    if build_inventory:
        _put("Sigma exchange", "Sigma exchange", ex_res, sig_ex_new,
             ("faces + V(q) sub-tile (QHostSpill)" if v_host_staged
              else ("V(q) + faces (W spilled)" if not is_cpu else "V(q) + live W + faces")),
             (f"axis {sub_ex['subtile_2d'][0]}x{sub_ex['subtile_2d'][1]} sub-tile static Sigma_x [{trace}]"
              if (v_host_staged and sub_ex is not None)
              else f"ppm_tau_kernel.sigma_pass_bytes (static, occ slice) [{trace}]"))
        if mode != "x_only":
            fit_ops = F if scr_host_staged else (2.0 * QM + F)
            _put("GN-PPM fit", "GN-PPM fit", fit_ops, max(0.0, fit_ppm_b - fit_ops),
                 "faces (host-direct 1-q GN-PPM)" if scr_host_staged else "Wc0 + Wci + faces (V_q released)",
                 (f"<=0.25*M 1-q uint8 orbit interior / sub-tiled static COHSEX [{trace}]" if scr_host_staged
                  else f"Wave 23 donated 1-q fit + bool mask [{trace}]"))
        if is_ppm or is_scalar_tangential or mode in ("x_only", "cohsex"):
            inv_tau_res, inv_tau_xla, inv_tau_desc = tau_res_eff, tau_xla_eff, sig_inv_desc
        else:
            inv_tau_res, inv_tau_xla, _, _, inv_tau_desc, _ = _select_tau_sweep(
                ex_res_cpu, sig_pass_axis, sig_pass_face)
        _put("Sigma tau sweep", "Sigma tau sweep", inv_tau_res, inv_tau_xla,
             ("tangential factors + faces" if is_scalar_tangential
              else "GN-PPM poles + faces (V_q & Wc0 freed)"),
             inv_tau_desc)
        if n_pole > 0 and tan_info is not None:
            if is_scalar_tangential:
                _put("Sigma tau sweep (tangential)", "Sigma tau sweep (tangential)",
                     tau_res_eff, tau_xla_eff,
                     f"faces + pole factors ({tan_info['layout']} layout)",
                     sig_inv_desc)
            else:
                row_win = tan_info["row_window"]
                w_pair = 2.0 * c128 * nq * row_win * (mu // py) if row_win is not None else 2.0 * QM
                ws_total = float(tan_info["workspace"]) + _tan_extra_w_pair(tan_info)
                panel_desc = (
                    f"1D row-window R={row_win}/{mu // px} synthesis panel b={tan_info['b']} c={tan_info['c']}"
                    if row_win is not None else f"synthesis panel b={tan_info['b']} c={tan_info['c']}")
                _put("Sigma tau sweep (tangential)", "Sigma tau sweep (tangential)",
                     2.0 * QM + F + tan_info["resident"], max(ws_total, w_pair + sig_pass_face),
                     f"V(q) + B + faces + pole factors ({tan_info['layout']} layout)",
                     f"{panel_desc} (mpa.sigma._tangential_panel_cost), at least the W pair + row pass [{trace}]")
        _put("Sigma other", "Sigma other", inv_tau_res, inv_tau_xla, "Sigma tau residents", inv_tau_desc)
        if include_hartree and fft_ok:
            _put("Sigma Hartree", "Sigma Hartree", hartree_res + hartree_sphere, hartree_xla,
                 "Sigma residents + psi(G) wedge sphere",
                 "max(density step boxes "
                 + ("(all local bands)" if deck.hartree_unchunked else "(band chunk)")
                 + ", V_H sweep k step + boxes)")

    # 6. QP Hamiltonian diagonalization (matches sc_iteration._SMALL_REPLICATED_QP_MAX_BYTES = 32 MiB)
    qp_idx = len(stages) + 1
    qp_stack_bytes = 1.0 * c128 * nk * nb_s * nb_s
    qp_rep_ws = 3.0 * qp_stack_bytes
    qp_small_host = (nb_s <= 128 and qp_stack_bytes <= float(_SMALL_REPLICATED_QP_MAX_BYTES) and not force_distributed_qp)
    if qp_small_host:
        s6_bytes = qp_rep_ws
        s6_scale = "O(1)"
        s6_tensor = f"host H_QP [{nk},{nb_s},{nb_s}]"
        qp_route = "replicated"
        qp_reason = "nb <= 128 host LAPACK"
    else:
        s6_bytes = qp_rep_ws / ranks
        s6_scale = "O(1)"
        s6_tensor = f"face H_QP [{nk},{nb_s}/Px,{nb_s}/Py]"
        qp_route = "distributed-face"
        qp_reason = ("forced distributed eigh" if force_distributed_qp
                     else f"nb={nb_s} > 128 distributed")
    stages.append(StageEstimate(
        f"{qp_idx}. QP Hamiltonian", s6_bytes, s6_scale, s6_tensor,
        host_peak_bytes=(None if is_cpu else float(host_base + (qp_rep_ws if qp_small_host else 0.0))),
    ))
    routes.append(RouteEstimate(
        "qp_bands (eigh)", f"({nk},{nb_s},{nb_s})",
        qp_rep_ws if qp_small_host else s6_bytes, qp_route, qp_reason,
    ))
    host_policies: list[str] = []
    if not is_cpu:
        if disk_backed_poles:
            host_policies.append("DiskPoleSource")
        if c_q_disk_spill or (scr_plan is not None and getattr(scr_plan, "disk_backed_chi0", False)):
            host_policies.append("QDiskSpill")
        if v_is_disk_backed:
            host_policies.append("disk-V")
        if scr_plan is not None and getattr(scr_plan, "disk_backed_w0", False):
            host_policies.append("direct-W0")
        if z_placement == "disk":
            host_policies.append("disk-ZStore")
        elif z_placement == "host":
            host_policies.append("host-ZStore")
        if scr_host_staged and not any(p in host_policies for p in ("DiskPoleSource", "disk-V", "direct-W0")):
            host_policies.append("host-staged")
    band_tail_disk_total = 0.0
    band_tail_screening_disk_total = 0.0
    forces_disk_total = 0.0
    if getattr(deck, "band_tail_sets", 0):
        # Runs between the ISDF and screening stages (with Stage 2 before Sigma_c).
        tail_sets = int(deck.band_tail_sets)
        tail_plan = inv.band_tail_plan(
            deck, ranks, mesh_shape=(px, py), tile_bytes=tile,
            budget_bytes=budget, resident_bytes=s1_bytes,
            host_budget_bytes=host_share, is_cpu=is_cpu, linalg=linalg,
        )
        tail_stage_name = "Band tail (W + Sigma_c)" if tail_sets >= 2 else "Band tail of W"
        tail_host_extra = float(tail_plan["host_bytes"])
        if not is_cpu:
            host_extra = max(host_extra, tail_host_extra)
            band_tail_disk_total = float(tail_plan["disk_bytes"])
            band_tail_screening_disk_total = float(tail_plan.get("screening_disk_bytes", 0.0))
            if band_tail_disk_total > 0.0 and "QDiskSpill" not in host_policies:
                host_policies.append("QDiskSpill")
        stages.insert(
            2,
            StageEstimate(
                tail_stage_name,
                s1_bytes + float(tail_plan["hbm_bytes"]),
                str(tail_plan["scaling"]),
                str(tail_plan["bottleneck"]),
                host_peak_bytes=(None if is_cpu else float(host_base + tail_host_extra)),
            ),
        )
        bt_width = int(tail_plan.get("q_per_group", 1))
        bt_route = str(tail_plan.get("route", "distributed-face"))
        from lxkit import memory as _lx_mem
        bt_forced = (
            str(linalg or "auto").strip().lower() == "distributed"
            or bool(_lx_mem.force_distributed_la())
        )
        bt_reason = (
            f"width={bt_width} static budget"
            if bt_width > 1
            else ("forced distributed" if bt_forced else "width=1 distributed")
        )
        routes.append(RouteEstimate(
            "band_tail", f"({nq},{mu},{mu})",
            float(tail_plan.get("route_workspace_bytes", tail_plan["hbm_bytes"])),
            bt_route, bt_reason,
        ))
    if forces_enabled:
        f_plan = inv.forces_plan(
            deck, ranks, mesh_shape=(px, py), tile_bytes=tile,
            budget_bytes=budget, resident_bytes=s1_bytes,
            host_budget_bytes=host_share, is_cpu=is_cpu, linalg=linalg,
            for_min_p=for_min_p,
        )
        f_host_extra = float(f_plan["host_bytes"])
        if not is_cpu:
            host_extra = max(host_extra, f_host_extra)
            forces_disk_total = float(f_plan["disk_bytes"])
            if forces_disk_total > 0.0 and "QDiskSpill" not in host_policies:
                host_policies.append("QDiskSpill")
        stages.insert(
            2,
            StageEstimate(
                forces_stage_label,
                s1_bytes + float(f_plan["hbm_bytes"]),
                str(f_plan["scaling"]),
                str(f_plan["bottleneck"]),
                host_peak_bytes=(None if is_cpu else float(host_base + f_host_extra)),
            ),
        )
        f_width = int(f_plan.get("q_per_group", 1))
        f_route = str(f_plan.get("route", "distributed-face"))
        f_forced = (
            str(linalg or "auto").strip().lower() == "distributed"
            or bool(_lx_mem.force_distributed_la())
        )
        f_reason = (
            f"width={f_width} static budget"
            if f_width > 1
            else ("forced distributed" if f_forced else "width=1 distributed")
        )
        routes.append(RouteEstimate(
            "forces", f"({nq},{mu},{mu})",
            float(f_plan.get("route_workspace_bytes", f_plan["hbm_bytes"])),
            f_route, f_reason,
        ))
        if build_inventory:
            _put(
                "Forces", "Forces",
                s1_bytes, float(f_plan["hbm_bytes"]),
                "psi faces + V(q)", str(f_plan["bottleneck"]),
            )
    h_peak_stage = None
    if not is_cpu and stages:
        hs = [(idx, s) for idx, s in enumerate(stages) if s.host_peak_bytes is not None]
        if hs:
            if host_extra > 0.0:
                # Prefer the active compute stage (e.g. Screening over Resident) when tied.
                _, best_s = max(hs, key=lambda item: (round(float(item[1].host_peak_bytes), 3), item[0]))
            else:
                _, best_s = max(hs, key=lambda item: float(item[1].host_peak_bytes))
            h_peak_stage = _short_stage(best_s.name)
    disk_poles_bytes = (
        float((25.0 if mode == "hl_ppm" else ((1.5 if trs_allowed else 2.5) + 0.008)) * qm_pole * float(ranks))
        if (not is_cpu and disk_backed_poles and is_ppm) else 0.0
    )
    z_disk_total = (
        float(z_plan.store_bytes) * float(ranks)
        if (not is_cpu and z_placement == "disk" and z_plan is not None) else 0.0
    )
    c_q_disk_total = float(QM) * float(ranks) if (not is_cpu and c_q_disk_spill) else 0.0
    chi_disk_total = (
        float(QM_scr) * float(ranks)
        if (not is_cpu and scr_plan is not None and getattr(scr_plan, "disk_backed_chi0", False))
        else 0.0
    )
    stage_scratch_disk_bytes = max(
        z_disk_total + c_q_disk_total,
        chi_disk_total + disk_poles_bytes + (
            c_q_disk_total if (v_host_staged and not v_is_disk_backed) else 0.0
        ) + band_tail_screening_disk_total,
        band_tail_disk_total,
        forces_disk_total,
    )
    return _GWStageModel(
        stages=tuple(stages),
        routes=tuple(routes),
        host_extra=float(host_extra),
        host_bytes=float(host_base + host_extra),
        inventory=tuple(st_inv.items()),
        host_peak_stage=h_peak_stage,
        host_policies=tuple(host_policies),
        disk_poles_bytes=disk_poles_bytes,
        scratch_disk_bytes=stage_scratch_disk_bytes,
    )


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
    ng_zeta: int | None = None,
    tile_bytes: float | None = None,
    force_distributed_qp: bool = False,
    compute_mode: str = "tangential",
    screening_diagrams: str = "w_rpa",
    bispinor: bool = False,
    n_mu_t: int = 0,
    sys_dim: int = 3,
    n_parent: int | None = None,
    streamed_bank_samples: int = 0,
    sweep_samples: int = 0,
    fft_grid: tuple[int, int, int] | None = None,
    kgrid: tuple[int, int, int] | None = None,
    trs_allowed: bool = True,
    n_pole: int = 0,
    persist_w0: bool = True,
    include_hartree: bool = False,
    self_consistent: bool | None = None,
    write_zeta_file: bool = True,
    restart: bool = False,
    host_budget_bytes: float | None = None,
    ranks_per_node: int | None = None,
    host_node_total_bytes: float | None = None,
    nb_zeta_left: int | None = None,
    w_accuracy: str = "production",
    tangential_recipe: dict | None = None,
    band_tail_sets: int = 0,
    band_tail_moments: int = 4,
    band_tail_outside: bool = False,
    band_tail_exact: bool = False,
    band_tail_indicators: bool = False,
    forces_rpa: bool = False,
    forces_carriers: bool = False,
    forces_only: bool = False,
    forces_outside: bool = False,
    force_frequencies: int = 0,
    n_occ: int | None = None,
) -> MemoryPlan:
    """Build the universal GWJAX :class:`MemoryPlan`."""
    from gw import stage_inventory as inv

    tile = _tile_bytes_default() if tile_bytes is None else float(tile_bytes)
    nk_i = max(1, int(nk))
    n_par = max(1, int(n_parent if n_parent is not None else nk_i))
    mu_raw = max(1, int(n_mu))
    ng = int(ngkmax) if int(ngkmax) > 0 else max(mu_raw * 4, 1)
    fft_ok = bool(fft_grid and len(fft_grid) == 3 and all(int(x) > 1 for x in fft_grid))
    kgrid_ok = bool(kgrid and len(kgrid) == 3 and all(int(x) > 0 for x in kgrid))
    ranks = max(1, int(mesh_shape[0])) * max(1, int(mesh_shape[1]))
    plat_u = str(backend or "CUDA").strip().upper()
    leg = _platform_leg(plat_u)
    is_cpu_plan = not bool(getattr(leg, "accelerator", False))
    if is_cpu_plan:
        rpn_eff = None
        node_tot_eff = None
        host_budget_eff = None
        eval_host_budget = None
    else:
        default_rpn = max(1, int(getattr(leg, "node_devices", 4)))
        rpn_eff = (
            max(1, int(ranks_per_node))
            if (ranks_per_node is not None and int(ranks_per_node) > 0)
            else min(ranks, default_rpn)
        )
        default_node_tot = (float(inv.host_share_for_platform(plat_u)) / 0.8) * float(default_rpn)
        if host_node_total_bytes is not None and float(host_node_total_bytes) > 0.0:
            node_tot_eff = float(host_node_total_bytes)
            host_budget_eff = (
                float(host_budget_bytes)
                if host_budget_bytes is not None
                else (0.8 * node_tot_eff / float(rpn_eff))
            )
            eval_host_budget = (
                float(host_budget_bytes)
                if host_budget_bytes is not None
                else max(0.0, host_budget_eff - inv.host_base_for_platform(plat_u))
            )
        else:
            host_budget_eff = (
                float(host_budget_bytes)
                if host_budget_bytes is not None
                else float(inv.host_share_for_platform(plat_u))
            )
            node_tot_eff = (
                max(default_node_tot, (float(host_budget_bytes) / 0.8) * float(rpn_eff))
                if host_budget_bytes is not None
                else default_node_tot
            )
            eval_host_budget = host_budget_bytes
    deck = inv.Deck(
        nk=nk_i, n_parent=n_par, nq=max(1, int(nq_irr)), ns=max(1, int(nspinor)),
        nb=max(1, int(nb_chi)), nb_qp=max(1, int(nb_sigma)), ng=ng,
        fft=tuple(int(x) for x in fft_grid) if fft_ok else (1, 1, 1),
        nmu=mu_raw, kgrid=tuple(int(x) for x in kgrid) if kgrid_ok else (nk_i, 1, 1),
        trs=bool(trs_allowed), sys_dim=int(sys_dim), n_pole=int(n_pole),
        compute_mode=str(compute_mode or "tangential").strip().lower(),
        persist_w0=bool(persist_w0), write_zeta_file=bool(write_zeta_file),
        ng_zeta=(int(ng_zeta) if (ng_zeta is not None and int(ng_zeta) > 0) else None),
        screening_diagrams=str(screening_diagrams or "w_rpa").strip().lower(),
        nb_zeta_left=(int(nb_zeta_left) if (nb_zeta_left is not None and int(nb_zeta_left) > 0) else None),
        bispinor=bool(bispinor), band_tail_sets=int(band_tail_sets),
        band_tail_moments=int(band_tail_moments),
        band_tail_outside=bool(band_tail_outside),
        band_tail_exact=bool(band_tail_exact),
        band_tail_indicators=bool(band_tail_indicators),
        forces_rpa=bool(forces_rpa), forces_carriers=bool(forces_carriers),
        forces_only=bool(forces_only), forces_outside=bool(forces_outside),
        force_frequencies=int(force_frequencies or 0),
        n_occ=(int(n_occ) if (n_occ is not None and int(n_occ) > 0) else None),
    )
    eval_kw = dict(
        deck=deck, budget_bytes=budget_bytes, linalg=linalg, backend=backend,
        tile_bytes=tile, force_distributed_qp=force_distributed_qp,
        bispinor=bispinor, n_mu_t=n_mu_t, include_hartree=include_hartree,
        self_consistent=self_consistent, restart=restart,
        fft_ok=fft_ok, kgrid_ok=kgrid_ok, build_inventory=False,
        host_budget_bytes=eval_host_budget,
        vacate_host_cap_bytes=host_budget_eff,
        sweep_samples=int(sweep_samples),
    )
    model = _evaluate_gw_stage_model(mesh_shape=mesh_shape, **eval_kw)
    bank_scratch = 0.0
    if int(streamed_bank_samples) > 0 and not (bool(forces_only) and (bool(forces_rpa) or bool(forces_carriers))):
        n_rows = max(1, int(nq_irr)) * (4 if bispinor else 1)
        equiv_m = tangential_bank_equiv_matrices(
            n_samples=int(streamed_bank_samples),
            w_accuracy=w_accuracy,
            trs_allowed=bool(trs_allowed),
            bispinor=bool(bispinor),
            recipe=tangential_recipe,
        )
        bank_scratch = float(equiv_m * n_rows * 16 * mu_raw * mu_raw)
    stage_scratch = float(model.scratch_disk_bytes)
    scratch_disk_tot = max(bank_scratch, stage_scratch)
    scratch_disk = scratch_disk_tot if scratch_disk_tot > 0.0 else None
    if bank_scratch > 0.0:
        scratch_disk_kind = (
            "streamed chi0/W bank + rank-local scratch"
            if stage_scratch > bank_scratch else "streamed chi0/W bank"
        )
    elif stage_scratch > 0.0:
        scratch_disk_kind = "ZDiskSpill/QDiskSpill/DiskPoleStore scratch"
    else:
        scratch_disk_kind = None
    min_p = None
    if budget_bytes > 0.0:
        def _peak_p(p: int) -> float:
            side = int(math.isqrt(p))
            m = _evaluate_gw_stage_model(mesh_shape=(side, side), for_min_p=True, **eval_kw)
            return max((s.peak_bytes for s in m.stages), default=0.0)
        min_p = find_min_square_p(_peak_p, budget_bytes, current_p=ranks, allow_smaller=True)
    host_peak = None if is_cpu_plan else model.host_bytes
    return MemoryPlan(
        driver="gw",
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))),
        backend=plat_u,
        stages=model.stages,
        routes=model.routes,
        min_square_p=min_p,
        host_peak_bytes=host_peak,
        host_budget_bytes=host_budget_eff,
        host_node_total_bytes=node_tot_eff,
        ranks_per_node=rpn_eff,
        host_peak_stage=model.host_peak_stage,
        host_policies=model.host_policies,
        scratch_disk_bytes=scratch_disk,
        disk_poles_bytes=(model.disk_poles_bytes if model.disk_poles_bytes > 0.0 else None),
        tile_bytes=tile,
        scratch_disk_kind=scratch_disk_kind,
    )


def _finish_memory_plan(
    driver: str,
    stages_for_p,
    *,
    px: int,
    py: int,
    budget_bytes: float,
    limit_bytes: float,
    total_bytes: float,
    backend: str,
    tile: float,
    allow_smaller: bool = True,
    min_p_threshold: float = 0.0,
    stages=None,
    **extra,
) -> MemoryPlan:
    """Evaluate stages at ``px*py``, solve ``min_square_p``, and assemble :class:`MemoryPlan`."""
    ranks = px * py
    if stages is None:
        stages = stages_for_p(ranks)
    peak = max((s.peak_bytes for s in stages), default=0.0)
    run_min_p = budget_bytes > 0.0 and (min_p_threshold <= 0.0 or peak >= min_p_threshold * budget_bytes)
    min_p = (
        find_min_square_p(
            lambda p: max(s.peak_bytes for s in stages_for_p(p)),
            budget_bytes, current_p=ranks, allow_smaller=allow_smaller,
        )
        if run_min_p else None
    )
    return MemoryPlan(
        driver=driver,
        budget_bytes=float(budget_bytes),
        limit_bytes=float(limit_bytes or budget_bytes),
        total_bytes=float(total_bytes or limit_bytes or budget_bytes),
        mesh_shape=(px, py),
        backend=str(backend).strip().upper(),
        stages=stages,
        min_square_p=min_p,
        tile_bytes=tile,
        **extra,
    )


def _ws_box_shape_est(kg_co_t, kg_fi_t, nk_co: int, *, fallback_n_box: int):
    if kg_co_t is None:
        return None, fallback_n_box
    box_shape = tuple(
        (min(kg_fi_t[a], 2 * kg_co_t[a] + 1) if kg_fi_t is not None else (2 * kg_co_t[a] + 1))
        if kg_co_t[a] > 1 else 1
        for a in range(3)
    )
    return box_shape, max(nk_co, int(math.prod(box_shape)))


#: Subspace guard pad matching ``bandstructure.fh_interp.TOP_BLOCK_PAD``.
_HT_TOP_BLOCK_PAD = 32


def _ws_grid_uses_fft(
    fine_grid: tuple[int, int, int] | None,
    q_count: int | None,
    aligned_start: bool = True,
) -> bool:
    """Pure-Python mirror of :func:`common.ws_images.pair_ws_grid_plan_uses_fft`."""
    if fine_grid is None or len(fine_grid) != 3:
        return False
    nf0, nf1, nf2 = (max(1, int(v)) for v in fine_grid)
    if q_count is None or int(q_count) >= nf0 * nf1 * nf2:
        return True
    qc = int(q_count)
    for stride in (nf1 * nf2, nf2):
        if stride > 1:
            n_grp = (qc + stride - 1) // stride + (0 if (aligned_start and qc % stride == 0) else 1)
            if n_grp * stride <= max(2 * qc, stride):
                return True
    return False


def _htransform_route_pricing(
    *, r_pad: int, t_car: int, nb_co: int, nk_c: int, p: int, bs_p: int,
    layout: str, budget_bytes: float, base_live: float,
    ws_live: float, op_compact: float,
    use_stream_r: bool = False, allow_grid_fft: bool = True,
    kg_fi_t=None, box_shape_est=None, n_box_est: int | None = None,
    face_r_coeff: float = 3.0, face_vec_div: float = 1.0,
    pass_n_box_always: bool = False,
):
    """Shared htransform k-eval route pricing for ``htransform``, ``bse``, and ``exciton_bands``."""
    c128 = 16.0
    use_grid_fft = False
    fold_peak = 0.0
    box_total = 0.0
    if allow_grid_fft and (not use_stream_r) and layout != "distributed":
        fft_ok = True if kg_fi_t is None else _ws_grid_uses_fft(kg_fi_t, bs_p)
        if fft_ok and n_box_est is not None:
            box_fh = c128 * float(n_box_est) * float(r_pad) * float(r_pad) / float(p)
            box_l = (c128 * float(n_box_est) * float(t_car) * float(r_pad) / float(p)) if t_car > 0 else 0.0
            box_total = box_fh + box_l
            room_ws = max(0.0, float(budget_bytes) - base_live - ws_live - op_compact) if budget_bytes > 0.0 else float("inf")
            if (box_total + box_fh) <= 0.45 * room_ws:
                use_grid_fft = True
                fold_peak = base_live + ws_live + op_compact + box_fh
    op_live = box_total if use_grid_fft else op_compact
    _, qbat_new = estimate_htransform_qbat_bytes(
        rank=r_pad, t_carrier=t_car, nb_co=nb_co, bs=bs_p, ndev=p,
        nk_co=1 if use_stream_r else nk_c, use_grid_fft=use_grid_fft,
        n_box=n_box_est if (use_grid_fft or pass_n_box_always) else None,
        fine_grid=kg_fi_t if (use_grid_fft or pass_n_box_always) else None,
        box_shape=box_shape_est if (use_grid_fft or pass_n_box_always) else None,
    )
    face_new = (
        c128 * (float(face_r_coeff) * float(r_pad) * float(r_pad) + 2.0 * float(t_car) * float(r_pad)) / float(p)
        + 5.0 * c128 * float(r_pad) * float(nb_co + _HT_TOP_BLOCK_PAD) / float(face_vec_div)
    )
    room_qbat = max(0.0, float(budget_bytes) - base_live - ws_live - op_live) if budget_bytes > 0.0 else float("inf")
    use_face = (layout == "distributed") or (budget_bytes > 0.0 and qbat_new > 0.90 * room_qbat)
    return use_grid_fft, fold_peak, op_live, qbat_new, face_new, use_face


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
    kgrid_coarse: tuple[int, int, int] | None = None,
    kgrid_fine: tuple[int, int, int] | None = None,
    q_chunk: int = 0,
    nk_ibz: int | None = None,
    use_active_projector: bool = False,
    stream_r_allowed: bool = True,
) -> MemoryPlan:
    """Build the universal ``htransform`` :class:`MemoryPlan`."""
    from runtime.padding import round_up

    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks, c128 = px * py, 16.0
    nk_c = max(1, int(nk_coarse))
    nk_s1 = max(1, min(nk_c, int(nk_ibz))) if (nk_ibz is not None and int(nk_ibz) > 0) else nk_c
    nbf, ns, m_pts, nk_t, nr = max(1, int(nb_fit)), max(1, int(nspinor)), max(1, int(n_nodes)), max(1, int(nk_target)), max(1, int(fft_points))
    r_gal, tile, layout = m_pts * ns, _tile_bytes_default(), str(linalg or "auto").strip().lower()
    kg_co_t = tuple(int(v) for v in kgrid_coarse) if (kgrid_coarse and len(kgrid_coarse) == 3) else None
    kg_fi_t = tuple(int(v) for v in kgrid_fine) if (kgrid_fine and len(kgrid_fine) == 3) else None
    box_shape_est, n_box_est = _ws_box_shape_est(kg_co_t, kg_fi_t, nk_c, fallback_n_box=nk_c)

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        side = max(1, int(math.isqrt(p)))
        gx, gy = (px, py) if (p == ranks and px * py == p) else (side, side)
        r_div = max(1, int(math.lcm(gx, gy)))
        r_pad = round_up(r_gal, r_div)
        t_car = round_up(int(n_mu_out) * ns, r_div) if int(n_mu_out) > 0 else 0
        s_gal = c128 * nk_s1 * nbf * r_pad / p + 4.0 * c128 * r_pad * r_pad / p + min(tile, c128 * nr * ns * 2.0)
        m_r, m_l = c128 * r_pad * r_pad / p, (c128 * t_car * r_pad / p) if t_car > 0 else 0.0
        fh_bytes = (2.0 if bool(use_active_projector) else 1.0) * nk_c * m_r
        l_bytes = nk_c * m_l
        ws_code_bytes = 2.0 * nk_c * (r_pad * r_pad + t_car * r_pad) / p
        tier1_res = fh_bytes + l_bytes + ws_code_bytes
        tier1_unfold = (2.0 + (float(nk_s1) / float(nk_c) if nk_s1 < nk_c else 0.0)) * (fh_bytes + l_bytes)
        use_stream_r = bool(
            stream_r_allowed and nk_c > 1 and budget_bytes > 0.0
            and (tier1_res > 0.25 * float(budget_bytes) or tier1_unfold > 0.70 * float(budget_bytes))
        )
        bs_p = round_up(max(1, int(q_chunk) if int(q_chunk) > 0 else (nk_c if kg_fi_t is not None else p)), p)
        if use_stream_r:
            build_peak = 2.0 * max(m_r, m_l)
            ws_live, op_compact = 2.0 * (r_pad * r_pad + t_car * r_pad) / p, m_r + m_l
        else:
            build_peak = 2.0 * (nk_c * m_r) + l_bytes + ws_code_bytes
            ws_live, op_compact = ws_code_bytes, fh_bytes + l_bytes
        use_grid_fft, fold_peak, op_live, qbat_new, face_new, use_face = _htransform_route_pricing(
            r_pad=r_pad, t_car=t_car, nb_co=nbf, nk_c=nk_c, p=p, bs_p=bs_p,
            layout=layout, budget_bytes=budget_bytes, base_live=0.0,
            ws_live=ws_live, op_compact=op_compact, use_stream_r=use_stream_r,
            allow_grid_fft=(kg_fi_t is not None), kg_fi_t=kg_fi_t,
            box_shape_est=box_shape_est, n_box_est=n_box_est,
            face_r_coeff=2.0, face_vec_div=float(gy),
        )
        if use_face:
            eval_peak = max(build_peak, ws_live + (op_live if use_stream_r else op_compact) + face_new)
            eval_scale, eval_route = "O(1)", ("face 1-R" if use_stream_r else "face")
        else:
            eval_peak = max(build_peak, fold_peak, ws_live + op_live + qbat_new)
            eval_scale = "O(P)"
            eval_route = "q-batched 1-R" if use_stream_r else ("q-batched WS-FFT" if use_grid_fft else "q-batched")
        out = [
            StageEstimate("1. Galerkin basis", s_gal, "O(1)", "Galerkin psi + Gram [R,R]/P"),
            StageEstimate("2. f(H)_R & k-eval", eval_peak, eval_scale, f"f(H)_R [{nk_c},{r_pad},{r_pad}]/P ({eval_route})"),
        ]
        if n_mu_out > 0:
            out.append(StageEstimate("3. Fine-grid export", c128 * nk_t * nbf * int(n_mu_out) * ns / p, "O(1)", "psi_fine(k',b,mu)/P"))
        return tuple(out)

    return _finish_memory_plan(
        "htransform", _stages_for_p, px=px, py=py,
        budget_bytes=budget_bytes, limit_bytes=limit_bytes, total_bytes=total_bytes,
        backend=backend, tile=tile, allow_smaller=True,
    )


def estimate_htransform_qbat_bytes(
    *,
    rank: int,
    t_carrier: int,
    nb_co: int,
    bs: int,
    ndev: int,
    nk_co: int = 1,
    use_grid_fft: bool = False,
    grid_plan: Mapping | None = None,
    n_box: int | None = None,
    fine_grid: tuple[int, int, int] | None = None,
    box_shape: tuple[int, int, int] | None = None,
    top_block_pad: int = _HT_TOP_BLOCK_PAD,
) -> tuple[float, float]:
    """Single-source-of-truth analytic ``(total_bytes, new_bytes)`` per rank for
    ``bse_setup.compute_wfns_fi`` ``q-batched`` ``_chunk_q``.

    Pure Python arithmetic (zero JAX imports) shared by
    ``bandstructure.bse_setup.estimate_qbat_bytes`` and
    :func:`build_bse_memory_plan`.  ``total_bytes`` includes both the live
    operator operands (``box_fH + box_L`` under ``use_grid_fft=True`` or
    ``fH_R + L_R`` under ``use_grid_fft=False``) and ``new_bytes`` (the
    compiled ``_chunk_q`` executable's ``temp + out`` workspace: pruned WS-FFT
    planes, face->q exchange buffers, raw + Hermitized ``fH_q``, ``L_q``, and
    ``top_block_eigh`` subspace iteration carry).
    """
    p = max(1, int(ndev))
    bs_i = max(1, int(bs))
    q_local = max(1, (bs_i + p - 1) // p)
    r = float(max(1, int(rank)))
    tc = float(max(0, int(t_carrier)))
    c128 = 16.0
    fH_mat = c128 * r * r
    L_mat = c128 * tc * r
    nb_block = float(max(1, int(nb_co)) + max(0, int(top_block_pad)))

    if use_grid_fft:
        nbx = (int(n_box) if n_box is not None
               else int(grid_plan["n_box"]) if grid_plan is not None
               else max(1, int(nk_co)))
        arg_bytes = float(nbx) * (fH_mat + L_mat) / float(p)
        fg = (tuple(int(v) for v in fine_grid) if fine_grid is not None
              else tuple(int(v) for v in grid_plan["fine_grid"]) if grid_plan is not None
              else None)
        bsh = (tuple(int(v) for v in box_shape) if box_shape is not None
               else tuple(int(v) for v in grid_plan["box_shape"]) if grid_plan is not None
               else None)
        if fg is not None and len(fg) == 3:
            nf0, nf1, nf2 = fg
            nq_f = max(1, nf0 * nf1 * nf2)
            plane = max(1, nf1 * nf2)
            s1 = bsh[1] if bsh is not None else min(nf1, max(1, int(nk_co)))
            s2 = bsh[2] if bsh is not None else min(nf2, 1)
            if bs_i >= nq_f:
                fft_q, slab_q = nq_f, 0
            else:
                mp = (bs_i + plane - 1) // plane + (0 if bs_i % plane == 0 else 1)
                if plane > 1 and mp * plane <= max(2 * bs_i, plane):
                    fft_q, slab_q = mp * plane, mp * s1 * s2
                else:
                    mp_z = (bs_i + nf2 - 1) // nf2 + (0 if bs_i % nf2 == 0 else 1)
                    if nf2 > 1 and mp_z * nf2 <= max(2 * bs_i, nf2):
                        fft_q, slab_q = mp_z * nf2, mp_z * s2
                    else:
                        fft_q, slab_q = bs_i, 0
        else:
            fft_q, slab_q = bs_i, 0
        fourier_ws = float(fft_q + slab_q) * fH_mat / float(p)
    else:
        arg_bytes = float(max(1, int(nk_co))) * (fH_mat + L_mat) / float(p)
        fourier_ws = 2.0 * float(bs_i) * fH_mat / float(p)

    # Solve workspace per rank (q_local full matrices): donated in-place
    # _herm_q_local keeps <= (q_local + 1) * fH_mat live (2 * fH_mat for
    # q_local=1, raising the q-batched R ceiling from ~26k to ~32k on 80 GB)
    # plus L_q + top_block_eigh carry.
    # (Face->q all-to-all finishes before Hermitization, so it is not additive.)
    solve_ws = float(q_local + 1) * fH_mat + float(q_local) * (
        L_mat + 5.0 * c128 * r * nb_block
    )
    new_bytes = max(fourier_ws, solve_ws)
    return float(arg_bytes + new_bytes), float(new_bytes)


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
    ht_nb_fit: int | None = None,
    ht_rank: int | None = None,
    wfn_fi_q_chunk: int = 0,
    kgrid_coarse: tuple[int, int, int] | None = None,
    kgrid_fine: tuple[int, int, int] | None = None,
) -> MemoryPlan:
    """Build the universal ``bse_jax`` :class:`MemoryPlan`."""
    from runtime.padding import round_up

    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    nk = max(1, int(nk_bse))
    nv = max(1, int(n_val))
    nc = max(1, int(n_cond))
    mu = max(1, int(n_mu))
    ns = max(1, int(nspinor))
    m_max = max(int(max_subspace), 2 * int(n_roots))
    tile = _tile_bytes_default()
    layout = str(linalg or "auto").strip().lower()
    is_densified = bool(densified) or (nk_coarse is not None and int(nk_coarse) < nk)
    nk_co = max(1, int(nk_coarse)) if (nk_coarse is not None and int(nk_coarse) > 0) else (
        int(math.prod(int(v) for v in kgrid_coarse)) if kgrid_coarse is not None else 0
    )
    nb_ht = (
        max(1, int(ht_nb_fit))
        if (ht_nb_fit is not None and int(ht_nb_fit) > 0)
        else max(nv + nc + _HT_TOP_BLOCK_PAD, nv + nc)
    )
    if ht_rank is not None and int(ht_rank) > 0:
        rank_ht_phys = int(ht_rank)
    elif ht_nb_fit is not None and int(ht_nb_fit) > 0:
        # Phase-space nodal estimate when full coarse fit window is known
        # (~16x spinor bands, matching htransform_node_budget within ~7%).
        w_spinor = (2 // min(ns, 2)) * nb_ht
        rank_ht_phys = max(4 * w_spinor, 16 * w_spinor) * ns
    else:
        # Conservative default when caller omits H-transform details (bounded by mu).
        w_spinor = (2 // min(ns, 2)) * nb_ht
        rank_ht_phys = min(mu * ns, 16 * w_spinor * ns)
    q_chunk_req = max(0, int(wfn_fi_q_chunk))
    kg_co_t = tuple(int(v) for v in kgrid_coarse) if (kgrid_coarse and len(kgrid_coarse) == 3) else None
    kg_fi_t = tuple(int(v) for v in kgrid_fine) if (kgrid_fine and len(kgrid_fine) == 3) else None
    box_shape_est, n_box_est = _ws_box_shape_est(
        kg_co_t, kg_fi_t, nk_co, fallback_n_box=(min(nk, max(1, nk_co) * 5) if nk_co > 0 else 1),
    )

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        side = max(1, int(math.isqrt(p)))
        gx, gy = (px, py) if (p == ranks and px * py == p) else (side, side)
        nv_pad = round_up(nv, gy)
        nc_pad = round_up(nc, gx)
        mu_pad = round_up(mu, p)
        n_tr_pad = nk * nv_pad * nc_pad * (1 if tda else 2)
        # 1. Load + W_q -> W_R peak:
        #    - Non-densified: W_q (2*w_r) + complex IFFT temp (2*w_r) + W_R (1*w_r) = 5*w_r
        #      (calibrated on MoS2 8x8: 51.1 GB vs measured 50.92 GB).
        #    - Densified (kgrid_fine): direct float64 W_R_fine (1*w_r) + coarse W_q (2*w_r_co)
        #      + bounded scan tile (<= TILE_BYTES).
        #    Plus V_q0, _W_q0_for_precond, TDA (1/sqrt(P) + 1/P exchange slices) or
        #    full-BSE (2/sqrt(P) psi legs, zero extra exchange slices — no hoisted M).
        w_r = (8.0 * nk * mu_pad * mu_pad / p) if include_w else 0.0
        w_r_co = (8.0 * nk_co * mu_pad * mu_pad / p) if (include_w and is_densified and nk_co > 0) else 0.0
        v_0 = c128 * mu_pad * mu_pad / p
        w_q0 = ((8.0 if is_densified else c128) * mu_pad * mu_pad / p) if include_w else 0.0
        psi_legs = c128 * nk * (
            (nc_pad / gx + nv_pad / gy) if tda else (nv_pad + nc_pad) * (1.0 / gx + 1.0 / gy)
        ) * ns * mu_pad
        exch_slices = (c128 * nk * (nv_pad + nc_pad) * ns * mu_pad / p) if tda else 0.0
        if is_densified:
            w_load_peak = w_r + 2.0 * w_r_co + (min(tile, 2.0 * w_r) if include_w else 0.0)
        else:
            w_load_peak = 5.0 * w_r
        s_load = w_load_peak + v_0 + w_q0 + psi_legs + exch_slices
        # 2. Davidson solve + tiled factorized exact_diag transient (bounded <= 3.5 GB).
        dav_basis = 2.0 * m_max * c128 * n_tr_pad / p
        w_blk = min(tile, 2.0 * w_r) if include_w else 0.0
        diag_ws = min(3.5e9, v_0 + 2.0 * psi_legs + 3.0 * float(128 << 20))
        s_solve = w_r + w_q0 + v_0 + psi_legs + exch_slices + max(diag_ws, dav_basis + w_blk)
        if is_densified:
            load_lbl = "W_R(f64) + V_q0 + factorized psi" if include_w else "V_q0 + factorized psi"
            load_name = "1. Inputs & W_densify"
        else:
            load_lbl = "W_q->W_R IFFT + V_q0 + factorized psi" if include_w else "V_q0 + factorized psi"
            load_name = "1. Inputs & W_ifft"
        solve_lbl = (
            f"W_R + exact_diag + Dav ({m_max} vecs)" if include_w
            else f"V_q0 + exact_diag + Dav ({m_max} vecs)"
        )
        solve_scale = (
            "O(sqrt(P))" if p > 1 and psi_legs > max(w_r, v_0, dav_basis) else "O(1)"
        )
        if not is_densified:
            return (
                StageEstimate(load_name, s_load,
                              "O(sqrt(P))" if p > 1 and psi_legs > max(w_r, v_0) else "O(1)",
                              load_lbl),
                StageEstimate("2. Davidson solve", s_solve, solve_scale, solve_lbl),
            )

        # Fine-grid H-transform / Galerkin stage (mirrors bse_setup.py WS-box guard & route admission).
        r_div = max(1, int(math.lcm(gx, gy)))
        r_pad, t_carrier, nk_c_eff = round_up(rank_ht_phys, r_div), round_up(mu * ns, r_div), max(1, nk_co)
        bs_p = round_up(q_chunk_req if q_chunk_req > 0 else nk_c_eff, p)
        pair_area = float(nk_c_eff) * (float(r_pad) * float(r_pad) + float(t_carrier) * float(r_pad)) / float(p)
        fH_L_bytes, ws_code_bytes = c128 * pair_area, 2.0 * pair_area
        base_ht_wo_ws = 2.0 * w_r_co + v_0
        base_ht = base_ht_wo_ws + ws_code_bytes
        use_grid_fft_ht, fold_stage_peak, op_bytes, qbat_new, face_new, use_face_ht = _htransform_route_pricing(
            r_pad=r_pad, t_car=t_carrier, nb_co=nb_ht, nk_c=nk_c_eff, p=p, bs_p=bs_p,
            layout=layout, budget_bytes=budget_bytes, base_live=base_ht_wo_ws,
            ws_live=ws_code_bytes, op_compact=fH_L_bytes, allow_grid_fft=True,
            kg_fi_t=kg_fi_t, box_shape_est=box_shape_est, n_box_est=n_box_est,
            face_r_coeff=3.0, face_vec_div=1.0, pass_n_box_always=True,
        )
        galerkin_fit = (
            c128 * float(nk_c_eff) * float(nb_ht) * float(r_pad) / float(p)
            + 4.0 * c128 * float(r_pad) * float(r_pad) / float(p)
            + min(tile, c128 * float(r_pad) * float(r_pad) / float(p))
        )
        s_ht = max(base_ht + galerkin_fit, fold_stage_peak, base_ht + op_bytes + (face_new if use_face_ht else qbat_new))
        ht_route = "face" if use_face_ht else ("q-batched WS-FFT" if use_grid_fft_ht else "q-batched")
        ht_scale = "O(1)" if use_face_ht else "O(P)"
        ht_lbl = f"H-trans rank={rank_ht_phys} ({ht_route})"
        return (
            StageEstimate(load_name, s_load,
                          "O(sqrt(P))" if p > 1 and psi_legs > max(w_r, v_0) else "O(1)",
                          load_lbl),
            StageEstimate("2. Fine-grid htransform", s_ht, ht_scale, ht_lbl),
            StageEstimate("3. Davidson solve", s_solve, solve_scale, solve_lbl),
        )

    return _finish_memory_plan(
        "bse", _stages_for_p, px=px, py=py,
        budget_bytes=budget_bytes, limit_bytes=limit_bytes, total_bytes=total_bytes,
        backend=backend, tile=tile, allow_smaller=True,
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
    ht_nb_fit: int | None = None,
    ht_rank: int | None = None,
    wfn_fi_q_chunk: int = 0,
) -> MemoryPlan:
    """Build the universal ``exciton_bands`` :class:`MemoryPlan`."""
    from runtime.padding import round_up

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
    m_max = max(int(max_subspace), 2 * int(n_roots))
    tile = _tile_bytes_default()
    layout = str(linalg or "auto").strip().lower()
    keep_vq_full = str(vq_mode).strip().lower() in ("ongrid", "refit")
    q_chunk_req = max(0, int(wfn_fi_q_chunk))

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        side = max(1, int(math.isqrt(p)))
        gx, gy = (px, py) if (p == ranks and px * py == p) else (side, side)
        nv_pad = round_up(nv, gy)
        nc_pad = round_up(nc, gx)
        mu_pad = round_up(mu, p)
        nb_ht_p = (
            max(1, int(ht_nb_fit))
            if (ht_nb_fit is not None and int(ht_nb_fit) > 0)
            else max(nv_pad + nc_pad + _HT_TOP_BLOCK_PAD, nv_pad + nc_pad)
        )
        if ht_rank is not None and int(ht_rank) > 0:
            rank_ht_phys_p = int(ht_rank)
        else:
            w_spinor_p = (2 // min(ns, 2)) * nb_ht_p
            rank_ht_phys_p = min(mu_pad * ns, 16 * w_spinor_p * ns)
        n_tr_pad = nk * nv_pad * nc_pad * (1 if tda else 2)
        w_r = 8.0 * nk * mu_pad * mu_pad / p
        vq_full = (c128 * nk_co * mu_pad * mu_pad / p) if keep_vq_full else 0.0
        psi_v = c128 * nk * nv_pad * ns * mu_pad * (1.0 / gx + 1.0 / gy)
        # Path stacks psi_cQ_X, psi_cQ_Y (major O(n_Q / sqrt(P)) resident!)
        path_bands = nc_pad if tda else (nc_pad + nv_pad)
        psi_cq = c128 * nq * nk * path_bands * ns * mu_pad * (1.0 / gx + 1.0 / gy)
        v_stack = c128 * n_solve * mu_pad * mu_pad / p
        dav_basis = 2.0 * m_max * c128 * n_tr_pad / p
        m_per_q = min(tile, c128 * nk * nc_pad * nv_pad * mu_pad / p)
        # Stage 2: honest htransform peak (q-batched O(P) vs face O(1)) beside psi_c(k+Q).
        r_div = max(1, int(math.lcm(gx, gy)))
        r_pad, t_carrier = round_up(rank_ht_phys_p, r_div), round_up(mu * ns, r_div)
        bs_p = round_up(q_chunk_req if q_chunk_req > 0 else nk_co, p)
        pair_area = float(nk_co) * (float(r_pad) * float(r_pad) + float(t_carrier) * float(r_pad)) / float(p)
        fH_L_bytes, ws_code_bytes = c128 * pair_area, 2.0 * pair_area
        base_s2 = w_r + psi_v + psi_cq
        _, _, _, qbat_new, face_new, use_face_ht = _htransform_route_pricing(
            r_pad=r_pad, t_car=t_carrier, nb_co=nb_ht_p, nk_c=nk_co, p=p, bs_p=bs_p,
            layout=layout, budget_bytes=budget_bytes, base_live=base_s2,
            ws_live=ws_code_bytes, op_compact=fH_L_bytes, allow_grid_fft=False,
            face_r_coeff=3.0, face_vec_div=1.0,
        )
        ht_ws = fH_L_bytes + ws_code_bytes + (face_new if use_face_ht else qbat_new)
        ht_route = "face" if use_face_ht else "q-batched"
        s1 = 2.0 * w_r + vq_full + psi_v
        s2 = base_s2 + ht_ws
        s3 = w_r + psi_v + psi_cq + v_stack + (min(tile, c128 * mu_pad * mu_pad / p) if keep_vq_full else 0.0)
        s4 = w_r + psi_v + psi_cq + v_stack + dav_basis + m_per_q
        scale_path = "O(sqrt(P))" if p > 1 and psi_cq > (w_r + v_stack) else "O(1)"
        scale_s2 = "O(P)" if (not use_face_ht and qbat_new > psi_cq) else scale_path
        return (
            StageEstimate("1. W_R & V_q load", s1, "O(1)", "W_R(R,mu,mu)/P + V_q(co)/P"),
            StageEstimate("2. Path htransform", s2, scale_s2, f"psi_c(k+Q) [{nq} Q] + H-trans ({ht_route})"),
            StageEstimate("3. Exchange V(Q)", s3, scale_path, f"V_stack [{n_solve},mu,mu]/P + psi_cQ"),
            StageEstimate("4. Q-path BSE solve", s4, scale_path, "W_R + V_stack + psi_cQ + Davidson"),
        )

    return _finish_memory_plan(
        "exciton_bands", _stages_for_p, px=px, py=py,
        budget_bytes=budget_bytes, limit_bytes=limit_bytes, total_bytes=total_bytes,
        backend=backend, tile=tile, allow_smaller=True,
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
    refine_step: str = "face",
    nk_ibz: int | None = None,
    n_occ: int = 0,
    n_judged: int = 0,
    n_probes: int = 4,
    g_bounds: tuple[int, int, int] | None = None,
    n_windows: int = 1,
    n_vertices: int = 1,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    backend: str = "CPU",
    linalg: str = "auto",
) -> MemoryPlan:
    """Build the universal ``kmeans_cli`` :class:`MemoryPlan` (unified with ``refine_stage``)."""
    del linalg
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    c128 = 16.0
    nk = max(1, int(nk_tot))
    nk_stored = max(1, min(nk, int(nk_ibz))) if nk_ibz else nk
    nb = max(1, int(nb_window))
    ns = max(1, int(nspinor))
    ng = max(1, int(ngkmax))
    nr = max(1, int(fft_points))
    nc = max(1, int(n_centroids))
    m_cand = max(nc, int(math.ceil(float(oversample) * nc)))
    nw = max(1, int(n_windows))
    n_v = max(1, int(n_vertices))
    tile = _tile_bytes_default()
    del refine_step
    lim_ref = float(limit_bytes or total_bytes or budget_bytes or (80e9))
    backend_u = str(backend).upper()
    leg = _platform_leg(backend_u)
    is_accel = bool(getattr(leg, "accelerator", False))
    from distrib_la import supports_donated_distributed_la
    has_dist_chol = supports_donated_distributed_la(leg, "cholesky")
    dist_ctx_base = (
        float(getattr(leg, "distributed_context", (0.0, ""))[0] or 0.0) if is_accel else 0.0
    )

    def _face_refine_bytes(p: int) -> tuple[float, float, str, str]:
        from centroid.refine_face import (
            _EXACT_PHASE_BYTES, _U_GRID_RESIDENT_FRACTION, FACE_L_HOST_FP32,
            _owners_matrix_bytes, grid_bytes_per_device,
        )
        from centroid.refine_sketch import default_sketch, floor_sketch
        from centroid.refine_stage import (
            FACE_GRID_FRACTION, FACE_GRID_MIN_PW, FACE_NUFFT, VALIDATION_PROBES, face_bytes_estimate,
        )

        if p == ranks:
            m_px, m_py = px, py
        else:
            side = max(1, int(round(math.sqrt(p))))
            m_px, m_py = (side, side) if side * side == p else (p, 1)
        nd = m_px * m_py
        k_rule = default_sketch(nc, nk)[0]
        k_floor = floor_sketch(nc, nk)
        n_occ_eff = int(n_occ) if n_occ > 0 else min(nb, max(1, nb // 4))
        n_j_eff = int(n_judged) if n_judged > 0 else min(nb, max(1, n_occ_eff))
        # Determine route (owners vs 1-q mesh Cholesky) using exact multi-q owners peak
        n_q_eff = n_v * nk_stored
        lcm = math.lcm(m_px, m_py)
        n_pad_own = -(-nc // lcm) * lcm
        on_mesh = _owners_matrix_bytes(n_pad_own, n_q_eff, nd) > (0.5 * lim_ref)
        route = "mesh" if on_mesh else "owners"
        use_chol = on_mesh and (m_px == m_py) and is_accel
        ws_b = 0.0
        ctx_b = 0.0
        n_pad_m = -(-nc // nd) * nd
        if on_mesh and has_dist_chol:
            local = max(1, n_pad_m // m_px)
            ws_b = float(max(512 << 20, 10 * (local + 256) * 256 * 16))
            ctx_b = float(1.0e9 if use_chol else 2.0e9) if dist_ctx_base > 0.0 else 0.0
        elif on_mesh and is_accel:
            face_tile = c128 * (n_pad_m // m_px) * (n_pad_m // m_py)
            ws_b = float(2.0 * face_tile) if use_chol else 0.0
            ctx_b = 0.0
        # Estimate g_bounds when not explicitly provided (cube-root of G-sphere)
        if g_bounds is not None:
            gb = tuple(int(v) for v in g_bounds)
        elif ng > 0:
            # Plane-wave cutoff sphere has |G| <= g_max ~ (3*ng / (4*pi))^(1/3)
            r_sph = max(2, int(round((3.0 * ng / (4.0 * math.pi)) ** (1.0 / 3.0))))
            gb = (r_sph, r_sph, max(2, r_sph))
        else:
            gb = (4, 4, 4)

        def _est_for_k(k_val: int) -> tuple[float, float]:
            n_sk = min(nb, 4 * k_val)
            w_n, sig_n = FACE_NUFFT
            u_grid_host_b = 0.0
            if ng >= FACE_GRID_MIN_PW:
                g_b = float(grid_bytes_per_device(nk_stored, n_sk * ns, gb, nd, w_n, sig_n))
                if g_b <= FACE_GRID_FRACTION * lim_ref:
                    res_cap = _U_GRID_RESIDENT_FRACTION * lim_ref
                    orb_b = min(g_b, res_cap) if g_b > res_cap else g_b
                    u_grid_host_b = max(0.0, g_b - orb_b)
                else:
                    orb_b = c128 * (-(-nk_stored // nd)) * n_sk * ns * ng + min(48.0 * ng * nc, float(_EXACT_PHASE_BYTES))
            else:
                orb_b = c128 * (-(-nk_stored // nd)) * n_sk * ns * ng + min(48.0 * ng * nc, float(_EXACT_PHASE_BYTES))
            dev_est = face_bytes_estimate(
                n_k=nk, n_s=ns, n_g=ng, n_points=nc, n_q=n_q_eff, n_probes=int(n_probes),
                n_validation=VALIDATION_PROBES, sketch=(min(n_j_eff, k_val), min(nb, 3 * k_val)),
                n_sketch=n_sk, n_judged=n_j_eff, n_occ=n_occ_eff, mesh_shape=(m_px, m_py),
                orbit_bytes=orb_b, limit_bytes=lim_ref, route=route, q_group=1,
                solver_bytes=ws_b, cholesky_mesh=use_chol, provider_context_bytes=ctx_b,
                n_k_stored=nk_stored,
            )
            # Host-RAM spill peak per rank: u_grid_spill + cached FP32 L_host + overflow all-q Gram spills
            host_est = u_grid_host_b
            if use_chol:
                face_tile = c128 * (n_pad_m // m_px) * (n_pad_m // m_py)
                l_per_q = (0.5 if FACE_L_HOST_FP32 else 1.0) * face_tile
                l_host_b = n_q_eff * l_per_q
                # Overflow Gram spills only occur when n_q_eff face tiles exceed remaining GPU HBM headroom
                gpu_res_headroom = max(0.0, 0.85 * lim_ref - dev_est)
                n_gpu_fit = max(1, min(n_q_eff, int(gpu_res_headroom // max(1.0, face_tile)) + 1))
                g_spill_b = max(0, n_q_eff - n_gpu_fit) * face_tile
                host_est += max(l_host_b, g_spill_b)
            return dev_est, host_est

        k_use = k_rule
        est, host_est = _est_for_k(k_use)
        while k_use > k_floor and est > 0.85 * lim_ref:
            k_use -= 16
            est, host_est = _est_for_k(k_use)
        q_desc = f"{nk_stored} q x {n_v} v" if n_v > 1 else f"{nk_stored} q"
        note = (f"1-q face Cholesky (K={k_use}, {q_desc})" if use_chol else
                f"face {route} (K={k_use}, {q_desc})")
        return est, host_est, "O(1)" if on_mesh else "O(P)", note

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
        # 4. Coulomb refinement (unified with refine_stage.face_bytes_estimate)
        if refine:
            s_ref, host_ref_v, order_ref, note_ref = _face_refine_bytes(p)
            host_ref: float | None = host_ref_v if host_ref_v > 0.0 else None
            out.append(StageEstimate(
                f"{len(out) + 1}. Coulomb refine", s_ref, order_ref, note_ref,
                host_peak_bytes=host_ref,
            ))
        return tuple(out)

    stages = _stages_for_p(ranks)
    host_stages = [s for s in stages if s.host_peak_bytes is not None and s.host_peak_bytes > 0.0]
    if host_stages:
        hp_stage = max(host_stages, key=lambda s: float(s.host_peak_bytes or 0.0))
        host_peak_b: float | None = float(hp_stage.host_peak_bytes or 0.0)
        host_peak_name: str | None = hp_stage.name
        host_pols: tuple[str, ...] = ("unified 55% host spill cap (u_grid + L_host + overflow Gram)",)
    else:
        host_peak_b, host_peak_name, host_pols = None, None, ()
    return _finish_memory_plan(
        "centroids", _stages_for_p, px=px, py=py,
        budget_bytes=budget_bytes, limit_bytes=limit_bytes, total_bytes=total_bytes,
        backend=backend_u, tile=tile,
        allow_smaller=False, min_p_threshold=0.85, stages=stages,
        host_peak_bytes=host_peak_b, host_peak_stage=host_peak_name, host_policies=host_pols,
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
    del linalg
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    c128 = 16.0
    nki = max(1, int(nk_irr))
    nb = max(1, int(nb))
    ns = max(1, int(nspinor))
    ng = max(1, int(ngkmax))
    nr = max(1, int(fft_points))
    nproj = max(1, int(n_proj or nb))
    tile = _tile_bytes_default()

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        p_eff = max(1, p)
        v_loc = 8.0 * nr + c128 * nproj * ng / p_eff
        psi_g = c128 * nki * nb * ns * ng / p_eff
        panel_ws = min(2.0 * tile, c128 * nb * ns * (ng + nr) / p_eff)
        h_out = c128 * nki * nb * nb / p_eff
        return (
            StageEstimate("1. Potentials & V_NL", v_loc, "O(1)", "V_loc(r) + Kleinman-Bylander beta"),
            StageEstimate("2. T+V_loc+V_NL sweep", psi_g + panel_ws + h_out, "O(1)",
                          "psi_G + FFT/V_NL tiles + H_ki/P"),
        )

    return _finish_memory_plan(
        "kin_ion", _stages_for_p, px=px, py=py,
        budget_bytes=budget_bytes, limit_bytes=limit_bytes, total_bytes=total_bytes,
        backend=backend, tile=tile,
        allow_smaller=False, min_p_threshold=0.85,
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
    del linalg
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    c128 = 16.0
    nk = max(1, int(nk_full))
    nki = max(1, int(nk_irr))
    nb = max(1, int(nb_head))
    ns = max(1, int(nspinor))
    ng = max(1, int(ngkmax))
    ncomp = 6 if bispinor else 3
    tile = _tile_bytes_default()

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        # q=0 velocity sweep (matches get_dipole_mtxels.should_stream_dipole_k /
        # dipole_ibz_k_tile + mtxel_sweep psi_tile + psi_g + ket/diag_g panel).
        p_i = max(1, int(p))
        psi_per_k = c128 * nb * ns * ng / p_i
        vel_per_k = c128 * ncomp * nb * nb / p_i
        max_star = max(1, (nk + nki - 1) // max(1, nki))
        stream_needed = (
            nki > 1
            and float(budget_bytes) > 0.0
            and (nki * psi_per_k + nk * vel_per_k) > 0.25 * float(budget_bytes)
        )
        if stream_needed:
            cap = min(float(16 << 30), 0.25 * float(budget_bytes))
            per_ibz_k = psi_per_k + (1.0 + float(max_star)) * vel_per_k
            kt = max(1, min(nki, int(cap // max(per_ibz_k, 1.0))))
        else:
            kt = nki
        psi_tile_b = float(kt) * psi_per_k
        # Live inside sweep_matrix_elements: psi_tile + 1-k G-split psi_g +
        # ket/bra-fused diag_g panel + raw_tile + panel reduce-scatter.
        ket_panel = min(float(ncomp) * psi_per_k, max(psi_per_k, tile))
        sweep_ws = (
            psi_tile_b + psi_per_k + ket_panel
            + float(kt) * vel_per_k + min(tile, 2.0 * vel_per_k)
        )
        unfold_ws = (float(kt) + float(min(nk, kt * max_star))) * vel_per_k
        vel_peak = max(sweep_ws, unfold_ws)
        out = [
            StageEstimate("1. q=0 velocity sweep", vel_peak, "O(1)",
                          f"psi({kt}k)+diag_g+<v> [{ncomp},{nb},{nb}]"),
        ]
        if with_finite_q:
            fq_ws = psi_per_k + c128 * nki * nb * nb / p_i + min(tile, c128 * nb * nb / p_i)
            out.append(StageEstimate("2. Finite-q overlap", fq_ws, "O(1)",
                                     "psi(1k) + e^{iq.r} overlap"))
        if with_parallel_transport:
            npt = max(1, int(nb_pt or nb))
            pt_ws = psi_per_k + 6.0 * c128 * npt * npt / p_i
            out.append(StageEstimate(f"{len(out) + 1}. Berry curvature", pt_ws, "O(1)",
                                     f"Berry overlaps U_k [{npt},{npt}]"))
        return tuple(out)

    return _finish_memory_plan(
        "dipole", _stages_for_p, px=px, py=py,
        budget_bytes=budget_bytes, limit_bytes=limit_bytes, total_bytes=total_bytes,
        backend=backend, tile=tile,
        allow_smaller=False, min_p_threshold=0.85,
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
    nb_projected: int | None = None,
    mode: str = "overlap",
    report_residual: bool = False,
    mu_small_auto: bool = False,
    has_w0_lr: bool = False,
    n_lr_channels: int = 32,
    ngkmax: int = 0,
    mesh_shape: tuple[int, int] = (1, 1),
    budget_bytes: float = 0.0,
    limit_bytes: float = 0.0,
    total_bytes: float = 0.0,
    host_budget_bytes: float = 0.0,
    host_node_total_bytes: float = 0.0,
    ranks_per_node: int = 0,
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
    nb_proj = max(
        1,
        int((nb_par if is_cur else nb_win) if nb_projected is None else nb_projected),
    )
    need_res = bool(report_residual)
    pool_eigh_needed = bool(is_cur and mu_small_auto)
    w0_lr_on = bool(has_w0_lr)
    n_lr = max(1, int(n_lr_channels)) if w0_lr_on else 0
    ng = max(0, int(ngkmax))
    backend_u = str(backend).strip().upper()
    leg = _platform_leg(backend_u)
    is_cpu = not bool(getattr(leg, "accelerator", False))
    from distrib_la import distributed_tile_multiplier
    dist_eigh_mult = distributed_tile_multiplier(leg, "eigh", n_q=1)
    lin_norm = str(linalg or "auto").strip().lower()
    single_dist_thresh = _single_dist_bytes()
    strip_bytes = float(64 << 20)
    tile = _tile_bytes_default()

    def _eigh_price(n_mat: int, p: int) -> tuple[float, str, str, str]:
        m_face = c128 * n_mat * n_mat / p
        local_ws = 5.5 * c128 * n_mat * n_mat
        dist_ws = dist_eigh_mult * m_face
        if lin_norm == "distributed":
            return dist_ws, "O(1)", "distributed-face", "linalg=distributed"
        if lin_norm == "local":
            return local_ws, ("O(1)" if p == 1 else "O(P)"), "local-eigh", "linalg=local"
        use_dist = (p > 1) and (
            local_ws > single_dist_thresh
            or (budget_bytes > 0.0 and local_ws > 0.5 * budget_bytes)
        )
        if use_dist:
            return dist_ws, "O(1)", "distributed-face", f"5.5*n^2 ({fmt_gb(local_ws)}) > room"
        return local_ws, ("O(1)" if p == 1 else "O(P)"), "local-eigh", f"fits room ({fmt_gb(local_ws)})"

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        sp = float(p) ** 0.5
        m_ll = c128 * mu_l * mu_l / p
        m_sl = c128 * mu_s * mu_l / p
        m_ss = c128 * mu_s * mu_s / p

        psi_l_one = c128 * nk_p * nb_win * ns * mu_l / p
        psi_s_one = c128 * nk_p * nb_win * ns * mu_s / p
        # Live fit-window wavefunctions: 1x psi_nmu on L and 1x psi_nmu on S
        # (2x only for ns==4 bispinor, where left_is_nmu=True is unsupported).
        n_faces = 2.0 if ns == 4 else 1.0
        psi_live = n_faces * (psi_l_one + psi_s_one)

        # 1. Fit-window psi & small basis selection/sampling (Stage-3 band-chunk buffer).
        b_chunk = min(256, nb_proj)
        if is_cur:
            # 1-q S_LL(q=0) for orbit-closed CUR selection alongside fit-window psi,
            # plus pool_gram_spectrum eigh(mu_L) when mu_small == "auto",
            # or band-chunked parent->child psi_parent_y stream (psi_c_L + psi_c_S).
            cur_psi_chunk = c128 * b_chunk * nk_p * ns * (mu_l + mu_s) / p
            if pool_eigh_needed:
                pool_ws, pool_scale, _, _ = _eigh_price(mu_l, p)
                cur_work = max(m_ll, cur_psi_chunk, pool_ws)
                s1_scale = pool_scale if pool_ws >= max(m_ll, cur_psi_chunk) else "O(1)"
                s1_lbl = "psi_win + pool_gram eigh(mu_L)"
            else:
                cur_work = max(m_ll, cur_psi_chunk)
                s1_scale = "O(1)"
                s1_lbl = "psi_win + 1-q S_LL(q=0)/P"
            s1 = psi_live + cur_work
            s1_host = None if is_cpu else 0.0
        else:
            # Fresh psi_S sampling band-chunk buffer (single_face=True allocates 1x nmu face).
            psi_s_chunk = c128 * b_chunk * nk_p * ns * mu_s / p
            s1 = psi_live + psi_s_chunk
            s1_scale = "O(1)"
            s1_lbl = "psi_win + fresh psi_S chunk/P"
            if is_cpu:
                s1_host = None
            elif ng > 0:
                wfn_cache_b = c128 * nk_p * nb_win * ns * ng / p
                s1_host = (
                    min(wfn_cache_b, 0.25 * float(host_budget_bytes))
                    if host_budget_bytes > 0.0 else wfn_cache_b
                )
            else:
                s1_host = 0.0

        # 2. 1-q Gram & transfer T_q = S_SS^+ S_SL (S_SS + S_SL + T_q + eigh + SUMMA Gram panel).
        gram_panel = min(tile, sp * m_sl)
        s2 = m_ss + 2.0 * m_sl + 3.0 * m_ss + gram_panel + psi_live
        s2_lbl = "1-q S_SS + S_SL + T_q + eigh"
        # Host RAM spill tier: hoisted QHostSpill holds S_SS + S_SL (+ S_LL if residual) across nq > 1.
        q_spill_host = (
            float(nq) * (m_ss + m_sl + (m_ll if need_res else 0.0))
            if nq > 1 else 0.0
        )
        s2_host = None if is_cpu else q_spill_host

        # 3. 1-q Congruence & I/O: panel_matmul(A_L, T_xy, transb='C') + panel_matmul(T_xy, tmp)
        #    under cuda_lhs_jit holds live args (A_L + T_xy), an XLA/lhs working copy of A_L,
        #    the tiled SUMMA A/B panels capped by TILE_BYTES (min(tile, sqrt(P)*m_ll/m_sl)),
        #    the intermediate tmp (m_sl), output A_S (m_ss), 64 MiB SlabIO strip, 1x psi_live,
        #    and optional 1-q W0_lr Ft_L/Ft_S transport buffers.
        io_strip = min(strip_bytes, m_ll)
        a_panel = min(tile, sp * m_ll)
        b_panel = min(tile, sp * m_sl)
        res_extra = (2.0 * m_ll) if need_res else 0.0
        w0_lr_dev = (c128 * n_lr * (mu_l / sp + mu_s / p)) if w0_lr_on else 0.0
        s3 = (
            2.0 * m_ll + a_panel + 2.0 * m_sl + b_panel + m_ss
            + io_strip + psi_live + res_extra + w0_lr_dev
        )
        if need_res:
            s3_lbl = f"1-q A_L+S_LL+T_q+A_S ({nq} q)"
        elif w0_lr_on:
            s3_lbl = f"1-q A_L+T_q+A_S+W0_lr ({nq} q)"
        else:
            s3_lbl = f"1-q A_L+T_q+SUMMA+A_S ({nq} q)"
        # Host RAM spill tier in Stage 3: QHostSpill + 1-q A_L prefetch + W0_lr P/Ft staging.
        w0_lr_host = (c128 * nq * n_lr * n_lr + c128 * n_lr * mu_l / p) if w0_lr_on else 0.0
        s3_host = None if is_cpu else (q_spill_host + m_ll + w0_lr_host)

        return (
            StageEstimate("1. Fit psi & small basis", s1, s1_scale, s1_lbl, host_peak_bytes=s1_host),
            StageEstimate("2. 1-q Gram & transfer", s2, "O(1)", s2_lbl, host_peak_bytes=s2_host),
            StageEstimate("3. 1-q Congruence & I/O", s3, "O(1)", s3_lbl, host_peak_bytes=s3_host),
        )

    stages = _stages_for_p(ranks)
    routes_list: list[RouteEstimate] = []
    if pool_eigh_needed:
        p_ws, _, p_route, p_reason = _eigh_price(mu_l, ranks)
        routes_list.append(
            RouteEstimate("pool_gram (eigh)", f"(1,{mu_l},{mu_l})", p_ws, p_route, p_reason)
        )
    s_ws, _, s_route, s_reason = _eigh_price(mu_s, ranks)
    routes_list.append(
        RouteEstimate("S_SS (eigh)", f"(1,{mu_s},{mu_s})", s_ws, s_route, s_reason)
    )
    host_peak_b: float | None = None
    host_peak_stage: str | None = None
    host_pols: tuple[str, ...] = ()
    if not is_cpu:
        h_stages = [s for s in stages if s.host_peak_bytes is not None and s.host_peak_bytes > 0.0]
        if h_stages:
            best_h = max(h_stages, key=lambda s: float(s.host_peak_bytes or 0.0))
            host_peak_b = float(best_h.host_peak_bytes or 0.0)
            host_peak_stage = _short_stage(best_h.name)
        pols: list[str] = []
        if nq > 1:
            pols.append("QHostSpill")
        if w0_lr_on:
            pols.append("W0_lr")
        host_pols = tuple(pols)

    return _finish_memory_plan(
        "downfold", _stages_for_p, px=px, py=py,
        budget_bytes=budget_bytes, limit_bytes=limit_bytes, total_bytes=total_bytes,
        backend=backend_u, tile=tile, allow_smaller=True, stages=stages,
        routes=tuple(routes_list),
        host_peak_bytes=host_peak_b,
        host_budget_bytes=(float(host_budget_bytes) if host_budget_bytes > 0.0 else None),
        host_node_total_bytes=(float(host_node_total_bytes) if host_node_total_bytes > 0.0 else None),
        ranks_per_node=(int(ranks_per_node) if int(ranks_per_node) > 0 else None),
        host_peak_stage=host_peak_stage,
        host_policies=host_pols,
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
    "estimate_htransform_qbat_bytes",
    "find_min_square_p",
    "fmt_gb",
    "fmt_headroom_gb",
    "memory_plan_host_warning",
    "memory_plan_lines",
    "memory_plan_warning",
]
