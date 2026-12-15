"""The one fixed tile bound every streamed loop sizes against.

A loop that streams over k, q, bands, centroids, samples or rows takes the
most units whose per-rank scaling bytes fit :data:`TILE_BYTES`. The tile
comes from the loop's own shapes alone: it never reads free device memory or
the deck budget, so every rank computes the same tile, and a result never
depends on how much memory a run was given. 1 GiB per rank saturates the
kernels that stream (the mode-11 split-arm scratch is bounded by it).

Planners that still size from the deck budget (``memory_per_device_gb``) are
listed under "Not yet conforming" in docs/architecture/decisions.md
(the fixed-tile ruling); each converts to :func:`tile_units`.
"""

import math

#: Per-rank bytes of one tile's scaling set.
TILE_BYTES = 1 << 30
#: Bounds for budget-scaled tile caps (:func:`static_cap_bytes` / :func:`scaled_tile_bytes`).
MIN_SCALED_TILE_BYTES = 512 << 20
MAX_SCALED_TILE_BYTES = 4 << 30
#: Single-buffered PJRT pinned H2D/D2H staging cap (512 MiB).
PJRT_H2D_CHUNK_BYTES = 512 << 20
#: Double-buffered / per-rank host/disk strip cap (256 MiB).
PJRT_DOUBLE_BUF_BYTES = 256 << 20
#: Collective HDF5 / Lustre / scratch stripe size (64 MiB).
IO_STRIPE_BYTES = 64 << 20
#: CPU L2 scan / POSIX chunk / zero-tile fast-path (16 MiB).
CPU_SCAN_CHUNK_BYTES = 16 << 20


def static_cap_bytes(fraction: float = 0.03, *, floor: int = MIN_SCALED_TILE_BYTES,
                     ceil: int = MAX_SCALED_TILE_BYTES, budget_bytes: float | int | None = None,
                     snap: bool = True, default: int | None = None) -> int:
    """Compile-safe static budget cap (reads ``lxkit.memory.run().get('budget')`` only; zero collectives)."""
    from lxkit import memory
    lo, hi = max(1, int(floor)), max(max(1, int(floor)), int(ceil))
    raw_b = memory.run().get("budget") if budget_bytes is None else (None if isinstance(budget_bytes, bool) else budget_bytes)
    try:
        b = None if raw_b is None else float(raw_b)
    except (TypeError, ValueError):
        b = None
    if b is None or math.isnan(b) or b <= 0.0:
        return lo if default is None else int(default)
    if math.isinf(b):
        return hi
    raw = float(fraction) * b
    return memory.snap_pow2_bucket(raw, floor=lo, ceil=hi) if snap else max(lo, min(hi, int(raw)))


def scaled_tile_bytes(budget_bytes: float | int | None) -> int:
    """Budget-aware tile bound: ``clamp(int(0.03 * budget_bytes), 512 MiB, 4 GiB)``."""
    return static_cap_bytes(0.03, budget_bytes=0 if budget_bytes is None else budget_bytes, snap=False, default=int(TILE_BYTES))


def tile_units(per_unit_bytes: float, n_units: int, *, floor: int = 1,
               cap_bytes: int | None = None, balanced: bool = False, multiple: int = 1) -> int:
    """Units per tile fitting ``cap_bytes`` (default :data:`TILE_BYTES`), in ``[min(floor, n_units), n_units]``."""
    n_units = int(n_units)
    if n_units < 1:
        return 0
    cap = int(TILE_BYTES if cap_bytes is None else cap_bytes)
    raw = max(min(int(floor), n_units), min(n_units, int(max(0, cap) // max(float(per_unit_bytes), 1.0))))
    m = max(1, int(multiple))
    if not balanced:
        return max(min(int(floor), n_units), (raw // m) * m) if (m > 1 and raw < n_units) else raw
    width = -(-n_units // (-(-n_units // max(1, raw))))
    return min(n_units, -(-width // m) * m) if (m > 1 and width < n_units) else width


def tile_plan(per_unit_bytes: float, n_units: int) -> tuple[int, tuple[int, ...]]:
    """``(width, starts)``: equal-width tiles covering ``n_units`` units.

    ``width`` is :func:`tile_units` evened out, so the fewest tiles that fit
    :data:`TILE_BYTES` cover the axis with the least overlap:
    ``n = ceil(n_units / fit)``, ``width = ceil(n_units / n)``.  ``starts``
    are ``j·width`` for ``j < n``, with the last clamped to
    ``n_units − width``, so every tile has the same width and one compiled
    program serves all of them; no tile runs past the end and no pad unit is
    ever introduced.  A unit inside the overlap is computed twice by the same
    program from the same operands and written twice with the same value.
    """
    n_units = int(n_units)
    if n_units < 1:
        raise ValueError(
            f"GATE tile_plan_extent: got: n_units={n_units}; want: >= 1; "
            f"why: an empty axis has no tile")
    fit = tile_units(per_unit_bytes, n_units)
    n_tiles = -(-n_units // fit)
    width = -(-n_units // n_tiles)
    starts = tuple(min(j * width, n_units - width) for j in range(n_tiles))
    return width, starts


__all__ = [
    "TILE_BYTES",
    "MIN_SCALED_TILE_BYTES",
    "MAX_SCALED_TILE_BYTES",
    "PJRT_H2D_CHUNK_BYTES",
    "PJRT_DOUBLE_BUF_BYTES",
    "IO_STRIPE_BYTES",
    "CPU_SCAN_CHUNK_BYTES",
    "static_cap_bytes",
    "scaled_tile_bytes",
    "tile_units",
    "tile_plan",
]
