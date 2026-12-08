"""Universal top-of-log MEMORY PLAN estimators & renderers for all 7 LORRAX drivers.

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
    """Top-of-log per-device memory estimate shared across all 7 LORRAX drivers."""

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
) -> int | None:
    """Smallest square processor count ``P = side^2 <= max_side^2`` whose peak fits ``budget_bytes``."""
    if budget_bytes <= 0.0:
        return None
    for side in range(1, int(max_side) + 1):
        p = side * side
        if p <= current_p:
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

    if budget > 0.0:
        pool_bits = []
        if limit > 0.0 and abs(limit - budget) >= 0.05 * GB:
            pool_bits.append(f"pool {fmt_gb(limit)}")
        if total > 0.0 and abs(total - max(limit, budget)) >= 0.05 * GB:
            pool_bits.append(f"card {fmt_gb(total)}")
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
    p_hint = (
        f"run on at least P = {plan.min_square_p} GPUs"
        if plan.min_square_p else "increase GPU count (square mesh P)"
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
    ngkmax: int = 0,
    tile_bytes: float = DEFAULT_TILE_BYTES,
    force_distributed_qp: bool = False,
    compute_mode: str = "tangential",
    bispinor: bool = False,
    n_mu_t: int = 0,
    sys_dim: int = 3,
    n_parent: int | None = None,
) -> tuple[tuple[StageEstimate, ...], tuple[RouteEstimate, ...]]:
    px, py = max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    ranks = px * py
    nk = max(1, int(nk))
    n_par = max(1, int(n_parent if n_parent is not None else nk))
    nq = max(1, int(nq_irr))
    nb_s = max(1, int(nb_sigma))
    nb_c = max(1, int(nb_chi))
    mu = max(1, int(n_mu))
    ns = max(1, int(nspinor))
    mu_eff = mu + (3 * int(n_mu_t) if bispinor and n_mu_t > 0 else (3 * mu if bispinor else 0))
    budget = max(1.0, float(budget_bytes))
    tile = float(tile_bytes)
    layout = str(linalg).strip().lower()
    single_dist_thresh = _single_dist_bytes()
    mode = str(compute_mode or "tangential").strip().lower()
    c128 = 16.0
    q_per_rank = (nq + ranks - 1) // ranks
    tiles_mesh = (mu % px == 0 and mu % py == 0)

    # 1. WFN & ISDF carriers (n_parent stored psi + V_q on q-wedge)
    psi_mun_b = c128 * n_par * nb_c * (mu / px) * ns
    if bispinor and n_mu_t > 0:
        psi_mun_b += c128 * n_par * nb_c * (int(n_mu_t) / px) * max(ns, 2)
    vq_b = c128 * nq * mu * mu / ranks
    if bispinor:
        mu_t = int(n_mu_t) if n_mu_t > 0 else mu
        vq_b += 6.0 * c128 * nq * mu_t * mu_t / ranks
    s1_bytes = psi_mun_b + vq_b
    s1_scale = "O(sqrt(P))" if (ranks > 1 and psi_mun_b > vq_b) else "O(1)"
    s1_tensor = ("psi_4c + V_4c(q,mu,mu)/P" if bispinor
                 else "psi(k,b,mu/Px) + V(q,mu/Px,mu/Py)")

    # 2. ISDF zeta fit (route G): resident floor + 2*TILE_BYTES (2D slab adds 2x Gz pad)
    ng = max(int(ngkmax), mu * 4)
    if int(sys_dim) == 2:
        ng = int(round(ng * 1.25))
    zeta_res = c128 * n_par * nb_c * ns * (ng / ranks) + vq_b
    s2_bytes = min(budget, zeta_res + 2.0 * tile) if zeta_res < budget else zeta_res + tile
    s2_tensor = "C_q + k-conv (2*TILE cap)"

    room = max(0.0, budget - s1_bytes)
    stages: list[StageEstimate] = [
        StageEstimate("1. Resident psi & V(q)", s1_bytes, s1_scale, s1_tensor),
        StageEstimate("2. ISDF basis fit", s2_bytes, "O(1)", s2_tensor),
    ]
    routes: list[RouteEstimate] = []

    single_eigh_ws = float(8 * 16 * mu * mu)
    coul_local_ws = float(max(1, q_per_rank) * 8 * 16 * mu * mu)
    coul_local_ok = (
        (layout == "local" or tiles_mesh)
        and coul_local_ws <= room
        and not (nq < ranks and single_eigh_ws > single_dist_thresh and layout != "local")
    )
    coul_route = "local-batch" if coul_local_ok else "distributed-face"
    coul_reason = (f"fits room (<= {fmt_gb(room)})" if coul_local_ok
                   else f"ws {fmt_gb(coul_local_ws)} > room")

    if mode != "x_only":
        routes.append(RouteEstimate(
            "coulomb_sqrt (eigh)", f"({nq},{mu},{mu})", coul_local_ws, coul_route, coul_reason
        ))
        # 3. Screening chi0 & W
        dyson_factor = 13.0 if mode not in ("cohsex",) else 8.0
        dyson_local_ws = float(q_per_rank * dyson_factor * 16 * mu_eff * mu_eff)
        dyson_face_ws = float((nq + 4) * 16 * mu_eff * mu_eff) / ranks
        dyson_local_ok = (
            (layout == "local" or (mu_eff % px == 0 and mu_eff % py == 0))
            and dyson_local_ws <= room
            and not (nq < ranks and (8 * 16 * mu_eff * mu_eff) > single_dist_thresh and layout != "local")
        )
        if dyson_local_ok:
            s3_bytes = s1_bytes + dyson_local_ws
            s3_tensor = f"local Dyson [{q_per_rank},mu,mu]"
            dyson_route = "local-batch"
            dyson_reason = f"fits room (<= {fmt_gb(room)})"
        else:
            s3_bytes = s1_bytes + dyson_face_ws
            s3_tensor = "face SUMMA + LU [q,mu/Px,mu/Py]"
            dyson_route = "distributed-face"
            dyson_reason = (f"ws {fmt_gb(dyson_local_ws)} > room"
                            if dyson_local_ws > room else "nq < P, ws > 3.2 GB")
        stages.append(StageEstimate("3. Screening chi0 & W", s3_bytes, "O(1)", s3_tensor))
        routes.append(RouteEstimate(
            "sample_dyson (LU)", f"({nq},{mu_eff},{mu_eff})", dyson_local_ws, dyson_route, dyson_reason
        ))

        # 4. Pole fit (only tangential / MPA)
        if mode in ("tangential", "mpa", "full_tangential"):
            r_est = mu if mu <= 256 else min(mu, max(64, (mu // 4 // max(px, py)) * max(px, py)))
            r_est = max(1, r_est)
            ritz_local_ws = float(q_per_rank * (10 * r_est * r_est + 4 * mu * r_est) * 16 + (32 << 20))
            ritz_face_ws = float(nq * (4 * r_est * r_est + 2 * mu * r_est) * 16) / ranks + (32 << 20)
            ritz_local_ok = (
                (layout == "local" or tiles_mesh)
                and ritz_local_ws <= room
                and not (nq < ranks and (8 * 16 * r_est * r_est) > single_dist_thresh and layout != "local")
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

    # 5. Self-energy Sigma
    sigma_idx = len(stages) + 1
    sigma_tile_ws = min(tile, c128 * nk * nb_s * mu * ns / ranks)
    sigma_out_b = c128 * nk * nb_s * nb_s / ranks
    s5_bytes = s1_bytes + sigma_tile_ws + sigma_out_b
    sigma_label = (
        f"{sigma_idx}. Bare exchange Sigma_x" if mode == "x_only"
        else f"{sigma_idx}. Static COHSEX Sigma" if mode == "cohsex"
        else f"{sigma_idx}. Sigma freq integ."
    )
    sigma_tensor = (
        "rho_x + V_q tile (TILE cap)" if mode == "x_only"
        else "G(tau) + W(tau) tile (TILE cap)"
    )
    stages.append(StageEstimate(sigma_label, s5_bytes, "O(1)", sigma_tensor))

    # 6. QP Hamiltonian diagonalization
    qp_idx = len(stages) + 1
    qp_rep_ws = 3.0 * c128 * nk * nb_s * nb_s
    qp_small_host = (nb_s <= 128 and qp_rep_ws <= float(32 << 20) and not force_distributed_qp)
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
    return tuple(stages), tuple(routes)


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
) -> MemoryPlan:
    """Build the universal GWJAX :class:`MemoryPlan`."""
    tile = _tile_bytes_default() if tile_bytes is None else float(tile_bytes)
    stages, routes = _gw_stages_and_routes(
        nk=nk, nq_irr=nq_irr, nb_sigma=nb_sigma, nb_chi=nb_chi, n_mu=n_mu,
        nspinor=nspinor, mesh_shape=mesh_shape, budget_bytes=budget_bytes,
        linalg=linalg, ngkmax=ngkmax, tile_bytes=tile,
        force_distributed_qp=force_distributed_qp, compute_mode=compute_mode,
        bispinor=bispinor, n_mu_t=n_mu_t, sys_dim=sys_dim, n_parent=n_parent,
    )
    ranks = max(1, int(mesh_shape[0])) * max(1, int(mesh_shape[1]))
    peak = max((s.peak_bytes for s in stages), default=0.0)
    scratch_disk = None
    if int(streamed_bank_samples) > 0:
        mu_d = max(1, int(n_mu))
        n_rows = max(1, int(nq_irr)) * (4 if bispinor else 1)
        scratch_disk = float(2 * int(streamed_bank_samples) * n_rows * 16 * mu_d * mu_d)
    min_p = None
    if budget_bytes > 0.0 and peak >= 0.85 * budget_bytes:
        def _peak_p(p: int) -> float:
            side = int(math.isqrt(p))
            st, _ = _gw_stages_and_routes(
                nk=nk, nq_irr=nq_irr, nb_sigma=nb_sigma, nb_chi=nb_chi, n_mu=n_mu,
                nspinor=nspinor, mesh_shape=(side, side), budget_bytes=budget_bytes,
                linalg=linalg, ngkmax=ngkmax, tile_bytes=tile,
                force_distributed_qp=force_distributed_qp, compute_mode=compute_mode,
                bispinor=bispinor, n_mu_t=n_mu_t, sys_dim=sys_dim, n_parent=n_parent,
            )
            return max((s.peak_bytes for s in st), default=0.0)
        min_p = find_min_square_p(_peak_p, budget_bytes, current_p=ranks)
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

    def _stages_for_p(p: int) -> tuple[StageEstimate, ...]:
        side = max(1, int(math.isqrt(p)))
        # 1. Load W(q), V(q), psi(k,b,mu) + densify W_R
        w_r = 8.0 * nk * mu * mu / p       # real/packed W_R or complex W_q during load
        v_0 = c128 * mu * mu / p
        psi_legs = c128 * nk * (nv + nc) * ns * mu * (2.0 / side)
        s_load = 2.0 * w_r + v_0 + psi_legs
        # 2. Davidson / solver + matvec working block
        dav_basis = 2.0 * m_max * c128 * n_tr / p
        matvec_m = min(tile, c128 * nk * nv * nc * mu / p)
        s_solve = w_r + v_0 + psi_legs + dav_basis + matvec_m
        return (
            StageEstimate("1. Kernel & WFN load", s_load, "O(sqrt(P))" if p > 1 and psi_legs > w_r else "O(1)",
                          "W_R/P + psi_vc(k,b,mu)/sqrt(P)"),
            StageEstimate("2. BSE eigensolve", s_solve, "O(1)",
                          f"W_R + Davidson ({m_max} vecs) + W_blk"),
        )

    stages = _stages_for_p(ranks)
    peak = max((s.peak_bytes for s in stages), default=0.0)
    min_p = (find_min_square_p(lambda p: max(s.peak_bytes for s in _stages_for_p(p)),
                               budget_bytes, current_p=ranks)
             if budget_bytes > 0.0 and peak >= 0.85 * budget_bytes else None)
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
            out.append(StageEstimate(f"{len(out) + 1}. Parallel transport", pt_ws, "O(1)",
                                     f"link overlaps U_k [{npt},{npt}]"))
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


__all__ = [
    "DEFAULT_SINGLE_DIST_BYTES",
    "DEFAULT_TILE_BYTES",
    "GB",
    "MemoryPlan",
    "RouteEstimate",
    "StageEstimate",
    "build_bse_memory_plan",
    "build_dipole_memory_plan",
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
