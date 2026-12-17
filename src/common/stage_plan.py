"""Static up-front stage memory planner (L3).

Replaces ad-hoc mid-loop ``memory.room()`` probing with a single frozen
:class:`StagePlan` decided once at stage entry:

* :class:`StagePlan` — immutable per-stage memory, tier, and batching plan
  carrying both exact ``entry_room_bytes`` and compile-key-safe
  ``bucketed_room_bytes`` (``lxkit.memory.bucket(entry_room_bytes)``)
* :class:`GWExecutionPlan` — static startup-derived hardware limits and stage map
* :func:`choose_q_tier` — canonical deterministic 3-tier selector
  (``"device"`` / ``"host"`` / ``"disk"``) over already-agreed scalars (ZERO
  collectives inside)
* :func:`choose_q_batch_width` — room-sized ``B_q = k * P`` for
  ``ROUTE_BATCH_RESHARD`` staged sweeps (shared downhill with :mod:`common.q_sweep`)
* :func:`plan_stage_memory` — runs AT MOST ONE agreed ``memory.room(bucketed=False)``
  snapshot at stage entry, applies pre-spill host anchoring
  (``min(pre_spill, live + prior_resident_host_bytes)`` — no double subtraction,
  never adding rank-varying ``QDiskSpill`` bytes), assigns tiers sequentially
  across ``role_bytes``, and computes ``q_batch``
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
    if t == "gpu":
        t = "device"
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
    p = max(1, int(getattr(mesh_xy, "size", 1)))
    return (p, 1)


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
    room_fraction: float = 0.25,
    max_stage_bytes: int | None = None,
    stage: str | None = None,
) -> int:
    """Choose room-sized ``B_q = k * P`` for ``ROUTE_BATCH_RESHARD`` staged sweeps.

    Allows a single parallel layer ``B_q = P`` when ``n_q`` fills at least half
    of a large mesh (``P >= 9`` and ``n_q >= P // 2``, e.g. ``Q = 15, P = 16``),
    while keeping ``n_q < P`` serial at ``P = 4`` and respecting ``force_1q`` /
    ``allow_batch_reshard=False``.
    """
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
    n_q_i = max(1, int(n_q))
    n_i = int(n_ext)
    if isinstance(mesh_xy, (int, np.integer)):
        p = max(1, int(mesh_xy))
    else:
        p = max(1, int(mesh_xy.size))
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        if n_i % px != 0 or n_i % py != 0:
            return 1
    if op is not None and p <= 1:
        return 1
    min_q = 2 if p == 1 else min(p, max(4, p // 2))
    if n_q_i < min_q:
        return 1

    dt = np.dtype(dtype)
    mat_bytes = float(n_i) * float(n_i) * float(dt.itemsize)
    tile = mat_bytes / float(p)
    budget = float(room_fraction) * float(room_bytes)

    if op is not None:
        single_ws = float(analytic_op_bytes(str(op), n_i, dt))
        per_k = single_ws + float(matrices_per_q) * mat_bytes
        if per_k <= 0.0 or budget < per_k:
            return 1
        k_fit = int(budget // per_k)
        k_q = max(1, n_q_i // p)
        k = min(int(max_mult), k_fit, k_q)
        if max_stage_bytes is not None:
            k = min(k, max(1, int(max_stage_bytes) // max(1, int(mat_bytes))))
        if k < 1:
            return 1
        return (1 << (k.bit_length() - 1)) * p

    whole_ws = 2.0 * mat_bytes
    min_b = p if p > 1 else 2
    if float(matrices_per_q) * float(min_b) * tile + whole_ws > budget:
        return 1
    max_b = int((budget - whole_ws) // max(1.0, float(matrices_per_q) * tile))
    if p == 1:
        k = min(int(max_mult), max_b, n_q_i)
        return (1 << (k.bit_length() - 1)) if k >= 2 else 1
    k_q = max(1, n_q_i // p)
    k = min(int(max_mult), max_b // p, k_q)
    if max_stage_bytes is not None:
        k = min(k, max(1, int(max_stage_bytes) // max(1, int(mat_bytes))))
    if k < 1:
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
        object.__setattr__(self, "stage", str(self.stage))
        object.__setattr__(self, "budget_bytes", max(0, int(self.budget_bytes)))
        object.__setattr__(self, "entry_room_bytes", max(0, int(self.entry_room_bytes)))
        object.__setattr__(self, "bucketed_room_bytes", max(0, int(self.bucketed_room_bytes)))
        object.__setattr__(self, "host_budget_bytes", max(0, int(self.host_budget_bytes)))
        norm_tiers = {str(k): _normalize_tier(v) for k, v in dict(self.tiers).items()}
        object.__setattr__(self, "tiers", MappingProxyType(norm_tiers))
        object.__setattr__(self, "q_batch", max(1, int(self.q_batch)))
        object.__setattr__(self, "g_tile", max(0, int(self.g_tile)))
        object.__setattr__(self, "band_chunk", max(0, int(self.band_chunk)))
        object.__setattr__(self, "w_batch", max(1, int(self.w_batch)))
        sg = (max(1, int(self.subtile_grid[0])), max(1, int(self.subtile_grid[1])))
        object.__setattr__(self, "subtile_grid", sg)
        object.__setattr__(self, "green_layout", str(self.green_layout))
        object.__setattr__(self, "la_route", str(self.la_route))
        object.__setattr__(self, "vacate_psi_faces", bool(self.vacate_psi_faces))
        object.__setattr__(self, "overlap_d2h", bool(self.overlap_d2h))
        object.__setattr__(
            self,
            "scratch_dir",
            None if self.scratch_dir is None else str(self.scratch_dir),
        )
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))

    def tier_for(self, role: str, default: Tier = "device") -> Tier:
        """Return the planned storage tier for ``role`` (or ``default`` if absent)."""
        if role in self.tiers:
            return self.tiers[role]
        return _normalize_tier(default)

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
        if ceil_bytes is not None:
            cap = min(cap, max(int(floor_bytes), int(ceil_bytes)))
        return cap

    def static_tile_cap(
        self,
        fraction: float = 0.03,
        *,
        floor: int = tiles.MIN_SCALED_TILE_BYTES,
        ceil: int = tiles.MAX_SCALED_TILE_BYTES,
        snap: bool = True,
    ) -> int:
        """Compile-safe static budget cap derived from ``self.budget_bytes`` via :mod:`runtime.tiles`."""
        return tiles.static_cap_bytes(
            fraction,
            floor=floor,
            ceil=ceil,
            budget_bytes=self.budget_bytes,
            snap=snap,
        )

    def with_updates(self, **kw: Any) -> "StagePlan":
        """Return a new frozen :class:`StagePlan` with selected fields updated."""
        if "entry_room_bytes" in kw and "bucketed_room_bytes" not in kw:
            kw = dict(kw)
            kw["bucketed_room_bytes"] = int(memory.bucket(max(0, int(kw["entry_room_bytes"]))))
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
        object.__setattr__(self, "device_budget_bytes", max(0, int(self.device_budget_bytes)))
        object.__setattr__(self, "card_bytes", max(0, int(self.card_bytes)))
        object.__setattr__(self, "host_ram_bytes", max(0, int(self.host_ram_bytes)))
        ms = (max(1, int(self.mesh_shape[0])), max(1, int(self.mesh_shape[1])))
        object.__setattr__(self, "mesh_shape", ms)
        object.__setattr__(self, "stages", MappingProxyType(dict(self.stages)))

    def for_stage(self, stage: str) -> StagePlan | None:
        """Look up the :class:`StagePlan` registered under ``stage`` (or ``None``)."""
        return self.stages.get(str(stage))

    def with_stage(self, plan: StagePlan) -> "GWExecutionPlan":
        """Return a new :class:`GWExecutionPlan` registering ``plan`` under ``plan.stage``."""
        updated = dict(self.stages)
        updated[plan.stage] = plan
        return replace(self, stages=updated)


def build_execution_plan(
    mesh_xy,
    *,
    device_budget_bytes: int | float | None = None,
    card_bytes: int | float | None = None,
    host_ram_bytes: int | float | None = None,
    stages: Mapping[str, StagePlan] | None = None,
) -> GWExecutionPlan:
    """Build a static :class:`GWExecutionPlan` from startup-agreed hardware limits."""
    mesh_shape = _mesh_dims(mesh_xy)
    need_hw = (card_bytes is None) or (host_ram_bytes is None)
    if need_hw:
        collectives.warm_mesh_hardware_limits(mesh_xy)
    dev_b = int(gpu_utils.device_budget_bytes()) if device_budget_bytes is None else int(device_budget_bytes)
    card_b = int(collectives.agreed_card_bytes(mesh_xy)) if card_bytes is None else int(card_bytes)
    host_b = int(collectives.agreed_host_ram_bytes(mesh_xy)) if host_ram_bytes is None else int(host_ram_bytes)
    return GWExecutionPlan(
        device_budget_bytes=dev_b,
        card_bytes=card_b,
        host_ram_bytes=host_b,
        mesh_shape=mesh_shape,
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
) -> Tier:
    """Deterministic 3-tier selector over already-agreed scalars (ZERO collectives inside).

    Precedence:
    1. Explicit ``tier_pin`` (``"gpu"``/``"device"`` -> ``"device"``,
       ``"host"`` -> ``"host"``, ``"disk"`` -> ``"disk"`` if ``scratch_available``
       else ``"host"``).
    2. Explicit ``disk_policy == "on"`` (when ``scratch_available``) -> ``"disk"``.
    3. Device residency when ``nbytes_per_rank <= device_headroom_frac * room_bytes``.
    4. Host RAM spill when ``nbytes_per_rank <= host_headroom_frac * host_budget_bytes``
       (or when ``disk_policy == "off"`` or ``not scratch_available``).
    5. Disk scratch spill (``"disk"``) otherwise.
    """
    nb = max(0.0, float(nbytes_per_rank))
    dev_room = max(0.0, float(room_bytes))
    host_cap = max(0.0, float(host_budget_bytes))

    pin_s = (
        collectives.tier_pin_policy()
        if tier_pin is None
        else str(tier_pin).strip().lower()
    )
    if pin_s in ("gpu", "device"):
        return "device"
    if pin_s == "host":
        return "host"
    if pin_s == "disk":
        return "disk" if scratch_available else "host"

    dpol = (
        collectives.disk_q_spill_policy()
        if disk_policy is None
        else str(disk_policy).strip().lower()
    )
    if dpol == "on" and scratch_available:
        return "disk"

    if nb <= float(device_headroom_frac) * dev_room:
        return "device"

    if dpol == "off" or not scratch_available:
        return "host"

    if nb <= float(host_headroom_frac) * host_cap:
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
) -> StagePlan:
    """Compute a frozen :class:`StagePlan` ONCE at stage entry.

    Executes AT MOST ONE agreed ``lxkit.memory.room(bucketed=False)`` snapshot
    (zero calls when ``entry_room_override`` is supplied) and NEVER probes room
    inside any loop. Pre-spill host anchoring enforces the no-double-subtraction
    invariant ``min(pre_spill, live + prior_resident_host_bytes)`` when anchored;
    callers MUST pass deterministic resident host bytes (e.g.
    ``store.host_resident_bytes()``) and NEVER rank-varying ``QDiskSpill`` bytes.
    """
    if execution_plan is not None:
        budget_bytes = int(execution_plan.device_budget_bytes)
    else:
        budget_bytes = max(0, int(gpu_utils.device_budget_bytes()))

    if entry_room_override is not None:
        entry_room = max(0, int(entry_room_override))
    else:
        entry_room = max(0, int(memory.room(bucketed=False)))
    bucketed_room = max(0, int(memory.bucket(entry_room)))

    prior_host = max(0, int(prior_resident_host_bytes))
    if host_budget_override is not None:
        live_host = max(0, int(host_budget_override))
    else:
        n_loc = (
            max(1, len(mesh_xy.local_devices))
            if (mesh_xy is not None and hasattr(mesh_xy, "local_devices"))
            else 1
        )
        live_host = max(0, int(float(gpu_utils.host_bytes_per_process()) / float(n_loc)))

    if pre_spill_host_bytes is not None:
        pre_spill = max(0, int(pre_spill_host_bytes))
        host_budget = min(pre_spill, live_host + prior_host)
    else:
        host_budget = live_host + prior_host

    scratch_disabled = isinstance(scratch_dir, str) and scratch_dir == ""
    sdir = None if scratch_disabled else collectives.resolve_scratch_dir(scratch_dir)
    scratch_available = not scratch_disabled

    dpol = collectives.disk_q_spill_policy()
    tpin = collectives.tier_pin_policy()

    rem_dev_room = max(0, entry_room - max(0, int(device_working_bytes)))
    rem_host_budget = max(0, host_budget - max(0, int(host_working_bytes)))

    tiers_out: dict[str, Tier] = {}
    if role_bytes:
        for role, raw_nb in role_bytes.items():
            nb = max(0, int(raw_nb))
            tier = choose_q_tier(
                nb,
                room_bytes=rem_dev_room,
                host_budget_bytes=rem_host_budget,
                disk_policy=dpol,
                tier_pin=tpin,
                scratch_available=scratch_available,
            )
            tiers_out[str(role)] = tier
            if tier == "device":
                rem_dev_room = max(0, rem_dev_room - nb)
            elif tier == "host":
                rem_host_budget = max(0, rem_host_budget - nb)

    q_batch = 1
    if int(q_count) > 0 and float(face_bytes_1q) > 0.0:
        px, py = _mesh_dims(mesh_xy)
        ranks = px * py
        lcm_xy = math.lcm(px, py)
        global_1q_bytes = float(face_bytes_1q) * float(ranks)
        n_raw = max(1, int(round(math.sqrt(global_1q_bytes / 16.0))))
        n_ext = max(lcm_xy, ((n_raw + lcm_xy - 1) // lcm_xy) * lcm_xy)
        q_batch = choose_q_batch_width(
            int(q_count),
            n_ext,
            mesh_xy,
            float(rem_dev_room),
            stage=stage,
        )

    return StagePlan(
        stage=str(stage),
        budget_bytes=budget_bytes,
        entry_room_bytes=entry_room,
        bucketed_room_bytes=bucketed_room,
        host_budget_bytes=host_budget,
        tiers=tiers_out,
        q_batch=q_batch,
        scratch_dir=sdir,
        extra=extra or {},
    )


__all__ = [
    "GWExecutionPlan",
    "StagePlan",
    "Tier",
    "build_execution_plan",
    "choose_q_batch_width",
    "choose_q_tier",
    "plan_stage_memory",
]
