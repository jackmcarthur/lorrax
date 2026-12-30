"""Static up-front stage memory planner (L3).

Replaces ad-hoc mid-loop ``memory.room()`` probing with a single frozen
:class:`StagePlan` decided once at stage entry:

* :class:`StagePlan` / :class:`GWExecutionPlan` — immutable memory, tier, and batching plans
* :func:`choose_q_tier` — deterministic 3-tier selector (ZERO collectives inside)
* :func:`choose_q_batch_width` — room-sized ``B_q = k * P`` for ``ROUTE_BATCH_RESHARD`` sweeps
* :func:`plan_stage_memory` — AT MOST ONE agreed ``memory.room(bucketed=False)`` snapshot at
  stage entry with pre-spill host anchoring (``min(pre_spill, live + prior_resident_host_bytes)``)
* :func:`resolve_room`, :func:`resolve_host_budget`, :func:`ensure_stage_plan` — single-call
  resolvers shared across GW/ISDF stages
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
from types import MappingProxyType
from typing import Any, Literal, Mapping

import jax
import numpy as np

from common import collectives, gpu_utils
from distrib_la import analytic_op_bytes
from lxkit import memory
from runtime import tiles

Tier = Literal["device", "host", "disk"]
_VALID_TIERS = frozenset({"device", "host", "disk"})
_ZERO_ROOM_WARNED: set[tuple[str, int, int]] = set()


def _normalize_tier(tier: str) -> Tier:
    t = str(tier).strip().lower()
    t = "device" if t == "gpu" else t
    if t not in _VALID_TIERS:
        raise ValueError(f"Invalid tier {tier!r}; expected one of {sorted(_VALID_TIERS)}")
    return t  # type: ignore[return-value]


def _mesh_dims(mesh_xy) -> tuple[int, int]:
    if mesh_xy is None:
        return (1, 1)
    if isinstance(mesh_xy, (int, np.integer)):
        return (max(1, int(mesh_xy)), 1)
    if isinstance(mesh_xy, tuple) and len(mesh_xy) == 2:
        return (max(1, int(mesh_xy[0])), max(1, int(mesh_xy[1])))
    shape = getattr(mesh_xy, "shape", None)
    if isinstance(shape, Mapping):
        return (max(1, int(shape.get("x", 1))), max(1, int(shape.get("y", 1))))
    return (max(1, int(getattr(mesh_xy, "size", 1))), 1)


def choose_q_batch_width(
    n_q: int,
    n_ext: int,
    mesh_xy,
    room_bytes: float,
    *,
    matrices_per_q: float = 6.0,
    op: str | None = None,
    dtype=np.complex128,
    allow_batch_reshard: bool = True,
    force_1q: bool = False,
    max_mult: int = 16,
    room_fraction: float = 0.55,
    max_stage_bytes: int | None = None,
    stage: str | None = None,
) -> int:
    """Choose room-sized ``B_q = k * P`` for ``ROUTE_BATCH_RESHARD`` staged sweeps."""
    if force_1q or not allow_batch_reshard:
        return 1
    if float(room_bytes) <= 0.0:
        stage_lbl = str(stage or op or "q_sweep")
        key = (stage_lbl, int(n_q), int(n_ext))
        if key not in _ZERO_ROOM_WARNED:
            _ZERO_ROOM_WARNED.add(key)
            if int(jax.process_index()) == 0:
                logging.getLogger("lorrax.common.q_sweep").warning(
                    "  [q_sweep] %s: room_bytes=%.2f GB <= 0; forcing 1-q serial fallback (n_q=%d, n=%d)",
                    stage_lbl, float(room_bytes) / 1e9, int(n_q), int(n_ext),
                )
        return 1
    n_q_i, n_i = max(1, int(n_q)), int(n_ext)
    if isinstance(mesh_xy, (int, np.integer)):
        p = max(1, int(mesh_xy))
    else:
        p = max(1, int(mesh_xy.size))
        if n_i % int(mesh_xy.shape["x"]) != 0 or n_i % int(mesh_xy.shape["y"]) != 0:
            return 1
    if (op is not None and p <= 1) or n_q_i < (2 if p == 1 else min(p, max(4, p // 2))):
        return 1

    dt = np.dtype(dtype)
    mat_bytes = float(n_i) * float(n_i) * float(dt.itemsize)
    if max_stage_bytes is not None and int(max_stage_bytes) < int(mat_bytes):
        return 1
    budget = float(room_fraction) * float(room_bytes)

    if op is not None:
        per_k = float(analytic_op_bytes(str(op), n_i, dt)) + float(matrices_per_q) * mat_bytes
        if per_k <= 0.0 or budget < per_k:
            return 1
        k = min(int(max_mult), int(budget // per_k), max(1, n_q_i // p))
    else:
        tile, whole_ws = mat_bytes / float(p), 2.0 * mat_bytes
        min_b = p if p > 1 else 2
        if float(matrices_per_q) * float(min_b) * tile + whole_ws > budget:
            return 1
        max_b = int((budget - whole_ws) // max(1.0, float(matrices_per_q) * tile))
        if p == 1:
            k = min(int(max_mult), max_b, n_q_i)
            if max_stage_bytes is not None:
                k = min(k, int(max_stage_bytes) // max(1, int(mat_bytes)))
            return (1 << (k.bit_length() - 1)) if k >= 2 else 1
        k = min(int(max_mult), max_b // p, max(1, n_q_i // p))

    if max_stage_bytes is not None:
        k = min(k, int(max_stage_bytes) // max(1, int(mat_bytes)))
    if k < 1:
        return 1
    if p > 1 and n_q_i < p:
        from distrib_la import decide_route, distributed_backend_available
        needed_ws = (
            int(per_k)
            if op is not None
            else int(float(matrices_per_q) * mat_bytes + 2.0 * mat_bytes)
        )
        devs = None if isinstance(mesh_xy, (int, np.integer)) else getattr(mesh_xy, "devices", None)
        has_real_mesh = (
            not isinstance(mesh_xy, (int, np.integer))
            and hasattr(mesh_xy, "shape")
            and devs is not None
            and hasattr(devs, "flat")
            and getattr(devs, "size", 0) > 0
            and devs.flat[0] is not None
        )
        op_name = str(op or "solve_lu")
        dec = decide_route(
            op_name,
            nb=n_q_i,
            n=n_i,
            dtype=dt,
            mesh=(mesh_xy if has_real_mesh else None),
            ranks=(None if has_real_mesh else p),
            room=int(budget),
            workspace_bytes=needed_ws,
            whole_mesh_available=(
                distributed_backend_available(op_name, mesh_xy, n=n_i)
                if has_real_mesh
                else True
            ),
            stage=str(stage or op or "q_sweep"),
        )
        if not dec.local_batch:
            return 1
    return (1 << (k.bit_length() - 1)) * p


@dataclass(frozen=True)
class StagePlan:
    """Frozen up-front memory, tier, and batching plan for a single execution stage."""

    stage: str
    budget_bytes: int
    entry_room_bytes: int
    bucketed_room_bytes: int
    host_budget_bytes: int
    tiers: Mapping[str, Tier] = field(default_factory=lambda: MappingProxyType({}))
    q_batch: int = 1
    g_tile: int = 0
    band_chunk: int = 0
    w_batch: int = 1
    subtile_grid: tuple[int, int] = (1, 1)
    green_layout: str = "axis"
    la_route: str = "auto"
    vacate_psi_faces: bool = False
    overlap_d2h: bool = True
    scratch_dir: str | None = None
    extra: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "stage", str(self.stage))
        for nm in ("budget_bytes", "entry_room_bytes", "bucketed_room_bytes", "host_budget_bytes", "g_tile", "band_chunk"):
            s(self, nm, max(0, int(getattr(self, nm))))
        for nm in ("q_batch", "w_batch"):
            s(self, nm, max(1, int(getattr(self, nm))))
        s(self, "tiers", MappingProxyType({str(k): _normalize_tier(v) for k, v in dict(self.tiers).items()}))
        s(self, "subtile_grid", (max(1, int(self.subtile_grid[0])), max(1, int(self.subtile_grid[1]))))
        s(self, "green_layout", str(self.green_layout))
        s(self, "la_route", str(self.la_route))
        s(self, "vacate_psi_faces", bool(self.vacate_psi_faces))
        s(self, "overlap_d2h", bool(self.overlap_d2h))
        s(self, "scratch_dir", None if self.scratch_dir is None else str(self.scratch_dir))
        s(self, "extra", MappingProxyType(dict(self.extra)))

    def tier_for(self, role: str, default: Tier = "device") -> Tier:
        """Return the planned storage tier for ``role`` (or ``default`` if absent)."""
        return self.tiers[role] if role in self.tiers else _normalize_tier(default)

    def room_cap(
        self,
        fraction: float,
        floor_bytes: int = 0,
        *,
        ceil_bytes: int | None = None,
        bucketed: bool = False,
    ) -> int:
        """Deterministic byte cap computed strictly from cached stage-entry room (ZERO ``memory.room()``)."""
        base = int(self.bucketed_room_bytes if bucketed else self.entry_room_bytes)
        cap = max(int(floor_bytes), int(float(fraction) * float(max(0, base))))
        return cap if ceil_bytes is None else min(cap, max(int(floor_bytes), int(ceil_bytes)))

    def static_tile_cap(
        self,
        fraction: float = 0.03,
        *,
        floor: int = tiles.MIN_SCALED_TILE_BYTES,
        ceil: int = tiles.MAX_SCALED_TILE_BYTES,
        snap: bool = True,
    ) -> int:
        """Compile-safe static budget cap derived from ``self.budget_bytes`` via :mod:`runtime.tiles`."""
        return tiles.static_cap_bytes(fraction, floor=floor, ceil=ceil, budget_bytes=self.budget_bytes, snap=snap)

    def with_updates(self, **kw: Any) -> "StagePlan":
        """Return a new frozen :class:`StagePlan` with selected fields updated."""
        if "entry_room_bytes" in kw and "bucketed_room_bytes" not in kw:
            kw = {**kw, "bucketed_room_bytes": int(memory.bucket(max(0, int(kw["entry_room_bytes"]))))}
        return replace(self, **kw)


@dataclass(frozen=True)
class GWExecutionPlan:
    """Static startup-derived hardware limits and per-stage :class:`StagePlan` registry."""

    device_budget_bytes: int
    card_bytes: int
    host_ram_bytes: int
    mesh_shape: tuple[int, int]
    stages: Mapping[str, StagePlan] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        s = object.__setattr__
        for nm in ("device_budget_bytes", "card_bytes", "host_ram_bytes"):
            s(self, nm, max(0, int(getattr(self, nm))))
        s(self, "mesh_shape", (max(1, int(self.mesh_shape[0])), max(1, int(self.mesh_shape[1]))))
        s(self, "stages", MappingProxyType(dict(self.stages)))

    def for_stage(self, stage: str) -> StagePlan | None:
        return self.stages.get(str(stage))

    def with_stage(self, plan: StagePlan) -> "GWExecutionPlan":
        return replace(self, stages={**self.stages, plan.stage: plan})


def build_execution_plan(
    mesh_xy,
    *,
    device_budget_bytes: int | float | None = None,
    card_bytes: int | float | None = None,
    host_ram_bytes: int | float | None = None,
    stages: Mapping[str, StagePlan] | None = None,
) -> GWExecutionPlan:
    """Build a static :class:`GWExecutionPlan` from startup-agreed hardware limits."""
    if card_bytes is None or host_ram_bytes is None:
        collectives.warm_mesh_hardware_limits(mesh_xy)
    return GWExecutionPlan(
        device_budget_bytes=int(gpu_utils.device_budget_bytes() if device_budget_bytes is None else device_budget_bytes),
        card_bytes=int(collectives.agreed_card_bytes(mesh_xy) if card_bytes is None else card_bytes),
        host_ram_bytes=int(collectives.agreed_host_ram_bytes(mesh_xy) if host_ram_bytes is None else host_ram_bytes),
        mesh_shape=_mesh_dims(mesh_xy),
        stages=stages or {},
    )


def choose_q_tier(
    nbytes_per_rank: int | float,
    *,
    room_bytes: int | float,
    host_budget_bytes: int | float,
    device_headroom_frac: float = 0.50,
    host_headroom_frac: float = 0.55,
    disk_policy: str | None = None,
    tier_pin: str | None = None,
    scratch_available: bool = True,
    is_cpu: bool = False,
) -> Tier:
    """Deterministic 3-tier selector over already-agreed scalars (ZERO collectives inside)."""
    nb, dev_room, host_cap = max(0.0, float(nbytes_per_rank)), max(0.0, float(room_bytes)), max(0.0, float(host_budget_bytes))
    pin_s = collectives.tier_pin_policy() if tier_pin is None else str(tier_pin).strip().lower()
    if pin_s in ("gpu", "device"):
        return "device"
    if pin_s == "host":
        return "host"
    if pin_s == "disk":
        return "disk" if scratch_available else "host"

    dpol = collectives.disk_q_spill_policy() if disk_policy is None else str(disk_policy).strip().lower()
    if dpol == "on" and scratch_available:
        return "disk"
    if nb <= float(device_headroom_frac) * dev_room:
        return "device"
    if dpol == "off" or bool(is_cpu) or not scratch_available or nb <= float(host_headroom_frac) * host_cap:
        return "host"
    return "disk"


def plan_stage_memory(
    stage: str,
    *,
    mesh_xy,
    role_bytes: Mapping[str, int | float] | None = None,
    device_working_bytes: int | float = 0,
    host_working_bytes: int | float = 0,
    pre_spill_host_bytes: int | float | None = None,
    prior_resident_host_bytes: int | float = 0,
    scratch_dir: str | None = None,
    q_count: int = 0,
    face_bytes_1q: int | float = 0,
    extra: Mapping[str, Any] | None = None,
    execution_plan: GWExecutionPlan | None = None,
    entry_room_override: int | float | None = None,
    host_budget_override: int | float | None = None,
    is_cpu: bool | None = None,
) -> StagePlan:
    """Compute a frozen :class:`StagePlan` ONCE at stage entry (AT MOST ONE ``memory.room(bucketed=False)``)."""
    if is_cpu is None:
        loc_devs = getattr(mesh_xy, "local_devices", None) if mesh_xy is not None else None
        is_cpu_eff = bool(loc_devs and all(getattr(d, "platform", "") == "cpu" for d in loc_devs))
    else:
        is_cpu_eff = bool(is_cpu)
    budget_bytes = int(execution_plan.device_budget_bytes) if execution_plan is not None else max(0, int(gpu_utils.device_budget_bytes()))
    entry_room = max(0, int(memory.room(bucketed=False) if entry_room_override is None else entry_room_override))
    bucketed_room = max(0, int(memory.bucket(entry_room)))

    prior_host = max(0, int(prior_resident_host_bytes))
    if host_budget_override is not None:
        live_host = max(0, int(host_budget_override))
    else:
        n_loc = max(1, len(mesh_xy.local_devices)) if (mesh_xy is not None and hasattr(mesh_xy, "local_devices")) else 1
        live_host = max(0, int(float(gpu_utils.host_bytes_per_process()) / float(n_loc)))
    host_budget = (live_host + prior_host) if pre_spill_host_bytes is None else min(max(0, int(pre_spill_host_bytes)), live_host + prior_host)

    scratch_disabled = isinstance(scratch_dir, str) and scratch_dir == ""
    sdir = None if scratch_disabled else collectives.resolve_scratch_dir(scratch_dir)
    dpol, tpin = collectives.disk_q_spill_policy(), collectives.tier_pin_policy()

    rem_dev = max(0, entry_room - max(0, int(device_working_bytes)))
    rem_host = max(0, host_budget - max(0, int(host_working_bytes)))
    tiers_out: dict[str, Tier] = {}
    for role, raw_nb in (role_bytes or {}).items():
        nb = max(0, int(raw_nb))
        tier = choose_q_tier(
            nb, room_bytes=rem_dev, host_budget_bytes=rem_host,
            disk_policy=dpol, tier_pin=tpin, scratch_available=not scratch_disabled,
            is_cpu=is_cpu_eff,
        )
        tiers_out[str(role)] = tier
        if tier == "device":
            rem_dev = max(0, rem_dev - nb)
        elif tier == "host":
            rem_host = max(0, rem_host - nb)

    q_batch = 1
    if int(q_count) > 0 and float(face_bytes_1q) > 0.0:
        px, py = _mesh_dims(mesh_xy)
        lcm_xy = math.lcm(px, py)
        n_raw = max(1, int(round(math.sqrt(float(face_bytes_1q) * float(px * py) / 16.0))))
        n_ext = max(lcm_xy, ((n_raw + lcm_xy - 1) // lcm_xy) * lcm_xy)
        q_batch = choose_q_batch_width(int(q_count), n_ext, mesh_xy, float(rem_dev), stage=stage)

    return StagePlan(
        stage=str(stage), budget_bytes=budget_bytes, entry_room_bytes=entry_room,
        bucketed_room_bytes=bucketed_room, host_budget_bytes=host_budget,
        tiers=tiers_out, q_batch=q_batch, scratch_dir=sdir, extra=extra or {},
    )


def resolve_room(
    stage: str,
    *,
    mesh_xy=None,
    stage_plan: StagePlan | None = None,
    room_bytes: int | float | None = None,
    shared: bool = False,
) -> tuple[int, int]:
    """Return ``(entry_room_bytes, bucketed_room_bytes)`` from plan, override, or one snapshot."""
    if stage_plan is not None:
        return int(stage_plan.entry_room_bytes), int(stage_plan.bucketed_room_bytes)
    if room_bytes is not None:
        r = max(0, int(room_bytes))
        return r, max(0, int(memory.bucket(r)))
    if shared:
        r = max(0, int(gpu_utils.shared_device_room(stage)))
        return r, max(0, int(memory.bucket(r)))
    sp = plan_stage_memory(stage, mesh_xy=mesh_xy, host_budget_override=0)
    return int(sp.entry_room_bytes), int(sp.bucketed_room_bytes)


def resolve_host_budget(
    stage: str,
    *,
    mesh_xy=None,
    stage_plan: StagePlan | None = None,
    host_budget_bytes: int | float | None = None,
    host_fraction: float | None = None,
    prior_resident_host_bytes: int | float = 0,
) -> int:
    """Return host RAM budget bytes from plan, override, or one ``plan_stage_memory`` snapshot."""
    if stage_plan is not None:
        base = int(stage_plan.host_budget_bytes)
    elif host_budget_bytes is not None:
        base = max(0, int(host_budget_bytes))
    else:
        sp = plan_stage_memory(
            stage, mesh_xy=mesh_xy,
            prior_resident_host_bytes=prior_resident_host_bytes,
            entry_room_override=0,
        )
        base = int(sp.host_budget_bytes)
    return base if host_fraction is None else max(0, int(float(base) * (float(host_fraction) / 0.90)))


def ensure_stage_plan(
    stage: str,
    *,
    mesh_xy=None,
    stage_plan: StagePlan | None = None,
    room_bytes: int | float | None = None,
    **kw: Any,
) -> StagePlan:
    """Return ``stage_plan`` if already bound, else take one ``plan_stage_memory`` snapshot."""
    if stage_plan is not None:
        return stage_plan
    if room_bytes is not None and "entry_room_override" not in kw:
        kw = {**kw, "entry_room_override": max(0, int(room_bytes))}
    return plan_stage_memory(stage, mesh_xy=mesh_xy, **kw)


__all__ = [
    "GWExecutionPlan",
    "StagePlan",
    "Tier",
    "build_execution_plan",
    "choose_q_batch_width",
    "choose_q_tier",
    "ensure_stage_plan",
    "plan_stage_memory",
    "resolve_host_budget",
    "resolve_room",
]
