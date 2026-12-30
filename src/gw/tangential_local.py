"""Rounds of tangential parents, one parent per mesh rank (batch layout).

The round schedule, the column tables and the one round program that packs,
assembles, reduces, gates and sorts every parent of a round on its own rank
with local dense kernels, and the restore of round results to the face.
"""
from functools import lru_cache, partial

# Batch layout: rank x*Py + y owns whole parents; every other axis is unsharded.
BATCH = ('x', 'y')


def parent_rounds(parents, width):
    """Fixed-width rounds of parent slots in canonical order: the one schedule of every route.

    ``parents`` is a parent count or a sequence of parent ids; ``width`` the
    slots of every round (P on the local route, the admitted batch on the
    face). Every parent's minus-q actions are already in its own bank panels,
    so no round needs another parent. A short last round repeats its last
    real parent in the synthetic slots, so every round program sees one
    shape; consumers read the leading ``real`` slots (gates, receipts, the
    writer), and a local synthetic slot is never solved.

    Returns ``[(ids, real, slots)]``: ``ids`` the ``width`` parent ids, ``real``
    the number of leading real slots, ``slots`` the slot index of each slot.
    """
    import numpy as np

    ids = (list(range(int(parents))) if isinstance(parents, (int, np.integer))
           else [int(q) for q in parents])
    width = int(width)
    out = []
    for q0 in range(0, len(ids), width):
        chunk = ids[q0:q0 + width]
        out.append((chunk + [chunk[-1]] * (width - len(chunk)), len(chunk),
                    np.arange(width, dtype=np.int64)))
    return out


@lru_cache(maxsize=64)
def _batch_to_face_full(mesh_xy, out_width: int):
    """[B, m, r] at P(('x','y'), None, None) -> full [B, m_X, out_width_Y] face via y then x all_to_all.

    Keyed only on the ``py``-aligned output width ``out_width``; the live prefix
    column count ``cut_w`` enters as a traced ``int32`` mask so ``width=None``,
    ``width=r``, and every unaligned width sharing the same ``py``-aligned
    carrier reuse ONE compiled collective executable.
    """
    import lxkit
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from jax import shard_map
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    out_w = int(out_width)

    def restore(a, cut_w):
        r_in = int(a.shape[2])
        if r_in > out_w:
            a = a[:, :, :out_w]
        elif r_in < out_w:
            a = jnp.pad(a, ((0, 0), (0, 0), (0, out_w - r_in)))
        mask = jnp.arange(out_w, dtype=jnp.int32)[None, None, :] < cut_w
        a = jnp.where(mask, a, jnp.zeros((), dtype=a.dtype))
        if py > 1:
            a = lxkit.all_to_all(a, 'y', split_axis=2, concat_axis=0, tiled=True)
        if px > 1:
            a = lxkit.all_to_all(a, 'x', split_axis=1, concat_axis=0, tiled=True)
        return a

    mapped = shard_map(restore, mesh=mesh_xy, in_specs=(P(BATCH), P()),
                       out_specs=P(None, 'x', 'y'), check_vma=False)
    return jax.jit(mapped)


def batch_to_face(mesh_xy, real=None, width=None):
    """[B, m, r] at P(('x','y'), None, None) -> the face P(None, 'x', 'y'): y then x all_to_all.

    Optional ``width`` trims/zero-masks columns BEFORE the all_to_all (avoiding wasted
    NCCL traffic on inactive tail columns) while sharing one compiled executable across
    ``width=None``, ``width=r``, and any widths mapping to the same ``py``-aligned width.
    Optional ``real`` slices the leading parent rows after the exchange via L3
    ``common.q_store.slice_q_span`` without recompiling the all_to_all program.
    """
    from common.device_index import device_index
    from common.q_store import slice_q_span
    from runtime.padding import padded_axis
    py = int(mesh_xy.shape['y'])
    cut_w = None if width is None else int(width)
    cut_r = None if real is None else int(real)

    def restore_rows(a):
        target_cut = int(a.shape[2]) if cut_w is None else cut_w
        out_w = (padded_axis(target_cut, py, name='tangential_factor_width').carrier
                 if py > 1 else target_cut)
        out = _batch_to_face_full(mesh_xy, out_w)(a, device_index(mesh_xy, target_cut))
        if cut_r is not None and int(out.shape[0]) != cut_r:
            return slice_q_span(out, 0, cut_r, mesh_xy)
        return out

    return restore_rows


def _clear_batch_to_face_caches():
    _batch_to_face_full.cache_clear()


batch_to_face.cache_clear = _clear_batch_to_face_caches
batch_to_face.cache_info = _batch_to_face_full.cache_info


@lru_cache(maxsize=None)
def batch_stack_to_face(mesh_xy, nq):
    """Fields [B, m, r_f] in batch layout -> one face stack [nq, F, m_X, r_Y].

    The same y-then-x exchange as ``batch_to_face``, applied once to the
    stacked fields (each padded to its own Py-divisible width first) instead
    of once per field; the result's rows are the first ``nq`` batch rows.
    """
    import lxkit
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from jax import shard_map
    from runtime.padding import padded_axis
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])

    def restore(a):
        if py > 1:
            a = lxkit.all_to_all(a, 'y', split_axis=3, concat_axis=0, tiled=True)
        if px > 1:
            a = lxkit.all_to_all(a, 'x', split_axis=2, concat_axis=0, tiled=True)
        return a
    move = shard_map(restore, mesh=mesh_xy, in_specs=P(BATCH), out_specs=P(None, None, 'x', 'y'),
                     check_vma=False)

    def pad(a):
        width = padded_axis(a.shape[2], py, name='tangential_factor_width').pad if py > 1 else 0
        return jnp.pad(a, ((0, 0), (0, 0), (0, width))) if width else a

    def stack_to_face(*fields):
        return move(jnp.stack([pad(f) for f in fields], axis=1))[:nq]

    return jax.jit(stack_to_face,
                   out_shardings=NamedSharding(mesh_xy, P(None, None, 'x', 'y')))


@lru_cache(maxsize=64)
def _face_rows_kernel(mesh_xy, width=None):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    cut_w = None if width is None else int(width)

    def select_face_rows(index, *parts):
        a = parts[0] if len(parts) == 1 else jnp.concatenate(parts)
        a = a[index]
        if cut_w is not None:
            a = a[..., :cut_w]
            if a.shape[-1] < cut_w:
                a = jnp.pad(a, ((0, 0),) * (a.ndim - 1) + ((0, cut_w - a.shape[-1]),))
        return a
    return jax.jit(select_face_rows, out_shardings=NamedSharding(mesh_xy, P(None, 'x', 'y')))


def face_rows(mesh_xy, rows, width=None):
    """Select parent rows of face stacks [B, m_X, r_Y] on their replicated leading axis.

    Several stacks are joined along that axis first; ``width`` keeps the leading
    columns, and a ``width`` past the stacks' own carrier (a held writer
    carrier) appends zero columns. Rows move nothing between ranks, and ``rows``
    enters as a dynamic traced index array so all permutations/slots of the same
    length share ONE compiled XLA executable.
    """
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local_cached

    cut_w = None if width is None else int(width)
    index = tuple(int(r) for r in rows)
    idx_np = np.asarray(index, dtype=np.int32)
    rep = NamedSharding(mesh_xy, P())

    def _select(*parts):
        if (len(parts) == 1
                and index == tuple(range(int(parts[0].shape[0])))
                and (cut_w is None or int(parts[0].shape[-1]) == cut_w)):
            return parts[0]
        eff_w = None if (cut_w is not None and all(int(p.shape[-1]) == cut_w for p in parts)) else cut_w
        return _face_rows_kernel(mesh_xy, eff_w)(device_put_process_local_cached(idx_np, rep), *parts)
    return _select


face_rows.cache_clear = _face_rows_kernel.cache_clear
face_rows.cache_info = _face_rows_kernel.cache_info


@lru_cache(maxsize=None)
def _canonical_factors_kernel(mesh_xy, components=1):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    comp = int(components)

    def stack_canonical(index, *parts):
        width = max(part.shape[-1] for part in parts)
        if len(parts) == 1:
            whole = parts[0]
        else:
            whole = jnp.concatenate([
                part if part.shape[-1] == width
                else jnp.pad(part, ((0, 0), (0, 0), (0, width - part.shape[-1])))
                for part in parts
            ])
        whole = whole[index]
        return whole.reshape(whole.shape[0], whole.shape[1] // comp, comp, width)
    return jax.jit(stack_canonical, out_shardings=NamedSharding(mesh_xy, P(None, 'x', None, 'y')))


def canonical_factors(mesh_xy, order, components=1):
    """Store handoff [nq, mu_X, component, K_Y] from flattened endpoint rows.

    Blocks are padded with zero columns to the widest, joined in round order and
    placed in canonical parent order (``order[i]`` is the joined row of parent i).
    ``order`` enters as a dynamic traced index array so all permutations of the
    same length share ONE compiled executable.
    """
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local_cached

    idx_np = np.asarray(tuple(int(i) for i in order), dtype=np.int32)
    kernel = _canonical_factors_kernel(mesh_xy, int(components))
    rep = NamedSharding(mesh_xy, P())

    def _stack(*parts):
        return kernel(device_put_process_local_cached(idx_np, rep), *parts)
    return _stack


canonical_factors.cache_clear = _canonical_factors_kernel.cache_clear
canonical_factors.cache_info = _canonical_factors_kernel.cache_info


def carrier_history(meta):
    """One model's held writer widths (``held_writer_width``), shared by its SC maps."""
    history = getattr(meta, "_tangential_carrier_history", None)
    if history is None:
        history = {}
        meta._tangential_carrier_history = history
    return history


#: SC hold headroom for tangential round extents and export widths (+10%).
#: Pre-seeded on map 0 when ``max_iter > 1`` (and multi-round one-shot runs) so
#: minor round-to-round or map-to-map Kmax/rank shifts never recompile reduction
#: or export programs.
SC_ROUND_HEADROOM = 0.10
#: Multi-round pencils at or below this total finite side jump straight to the
#: recipe panel capacity on Round 0 (local eigh <= ~30 ms vs seconds to recompile).
FULL_CAPACITY_PENCIL_MAX = 2048


def held_round_width(
    live_width: int,
    kmax: int,
    *,
    column_extent,
    history: dict | None,
    key,
    headroom: float = 0.0,
    max_width: int | None = None,
    events: list | None = None,
) -> int:
    """Grow-only round export width held across rounds and SC maps.

    On one-shot runs (``history is None``), returns ``int(live_width)``.  On SC
    runs, seeds the held width on map 0 with ``headroom`` (aligned through
    ``column_extent`` and optionally capped at ``max_width``), then reuses that
    exact width on subsequent rounds and maps while ``live_width <= held``,
    eliminating map-0 -> map-1 recompiles of ``batch_to_face``, ``face_rows``,
    ``canonical_factors``, and ``store_pole_rows``.
    """
    import numpy as np

    live = int(live_width)
    if history is None:
        return live
    before = int(history.get(key, 0))
    if live <= before:
        return before
    target_k = (
        int(np.ceil(int(kmax) * (1.0 + float(headroom))))
        if float(headroom) > 0.0 else int(kmax)
    )
    grown = max(live, int(column_extent(max(1, target_k))))
    if max_width is not None:
        grown = min(grown, max(live, int(max_width)))
    if before > 0 and events is not None:
        events.append(
            f"tangential round export width ({key}): live width {live} "
            f"(Kmax {int(kmax)}) exceeds held {before}; grown to {grown}")
    history[key] = grown
    return grown


def _canonical_sharding(sharding, ndim: int):
    """Normalize a ``NamedSharding`` spec to exact length ``ndim`` so ``P(BATCH)`` and ``P(BATCH, None, None)`` match."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    if not isinstance(sharding, NamedSharding):
        return sharding
    spec = tuple(sharding.spec)
    nd = int(ndim)
    if len(spec) < nd:
        spec = spec + (None,) * (nd - len(spec))
    elif len(spec) > nd:
        spec = spec[:nd]
    return NamedSharding(sharding.mesh, P(*spec))


@lru_cache(maxsize=64)
def _pad_columns_by_delta(sharding, ndim: int, pad_right: int):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding
    pad = ((0, 0),) * (int(ndim) - 1) + ((0, int(pad_right)),)

    def pad_cols(a):
        return jnp.pad(a, pad)

    if isinstance(sharding, NamedSharding) and len(sharding.spec) == int(ndim) and sharding.spec[-1] is None:
        mapped = jax.shard_map(
            pad_cols, mesh=sharding.mesh, in_specs=sharding.spec, out_specs=sharding.spec,
            check_vma=False,
        )
        return jax.jit(mapped, out_shardings=sharding)
    return jax.jit(pad_cols, out_shardings=sharding)


@lru_cache(maxsize=64)
def _pad_face_local_cols(mesh_xy, ndim: int, pad_loc: int):
    """Zero-comm rank-local trailing pad on each ``y``-shard of a face panel ``P(None, 'x', 'y')``."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    spec = P(None, 'x', 'y') if int(ndim) == 3 else P(*(None,) * (int(ndim) - 2), 'x', 'y')
    pad = ((0, 0),) * (int(ndim) - 1) + ((0, int(pad_loc)),)

    def pad_local(a):
        return jnp.pad(a, pad)

    mapped = jax.shard_map(pad_local, mesh=mesh_xy, in_specs=spec, out_specs=spec, check_vma=False)
    return jax.jit(mapped, out_shardings=NamedSharding(mesh_xy, spec))


def _pad_columns(sharding, shape, width):
    pad_right = int(width) - int(shape[-1])
    if pad_right <= 0:
        return lambda a: a
    ndim = len(shape)
    return _pad_columns_by_delta(_canonical_sharding(sharding, ndim), ndim, pad_right)


def _clear_pad_columns_caches():
    _pad_columns_by_delta.cache_clear()
    _pad_face_local_cols.cache_clear()


_pad_columns.cache_clear = _clear_pad_columns_caches
_pad_columns.cache_info = _pad_columns_by_delta.cache_info


def recipe_panel_widths(roles, states, recipe, *, column_extent, logical_n):
    """Each state's panel carrier from the recipe alone, known before round 1.

    An imaginary support (and its partner, on Q's carrier) carries the recipe's
    imaginary width; a line support (and its conjugate) the line cap; a mirror
    its original's. ``roles`` are one slot's role records (``_roles``), one per
    state. A selection closed over a boundary multiplet can exceed its width;
    such a panel keeps its own, wider carrier.
    """
    widths = []
    for record, state in zip(roles, states):
        kind = record["role"].split(":", 1)[0]
        width = recipe["imaginary_width"] if kind == "imaginary" else (recipe.get("line_direction_cap") or logical_n)
        widths.append(max(column_extent(min(int(logical_n), max(1, int(width)))), int(state[1].shape[-1])))
    return widths


def recipe_infinity_width(infinity, recipe, *, column_extent, logical_n,
                          key=None, history=None, headroom: float = 0.0):
    """The infinity block's carrier: the recipe's infinity width, or the block's own width when wider.

    The leading directions of M1 close over a boundary multiplet, so a block
    can exceed the recipe width (Na, a metal); as a state panel keeps its
    wider carrier (``recipe_panel_widths``), so does the block. With ``key``
    and ``history`` (``carrier_history``) the carrier is grow-only across a
    model's rounds and SC maps, preventing small multiplet fluctuations from
    bouncing ``infinity_width`` and ``side`` up and down and recompiling the
    round and check executables. Decided once, before the tables, and never
    below the block.
    """
    import math
    base_req = min(int(logical_n), max(1, int(recipe["infinity_width"])))
    actual = int(infinity[0].shape[-1])
    grain = max(1, int(column_extent(1)))
    width = max(int(column_extent(base_req)), actual)
    width = -(-width // grain) * grain
    if key is not None:
        if history is None:
            raise ValueError("recipe_infinity_width: a grow-only width needs the model's carrier history")
        name = (key, "infinity_width")
        before = int(history.get(name, (0,))[0])
        if width > before:
            if float(headroom) > 0.0:
                cap = int(column_extent(int(logical_n)))
                req = max(base_req, actual)
                target = min(int(logical_n), math.ceil(req * (1.0 + float(headroom))))
                padded = max(width, int(column_extent(max(1, target))))
                padded = -(-padded // grain) * grain
                width = min(cap, padded)
            history[name] = (width,)
        else:
            width = before
    return width


def pad_states(states, widths, infinity, infinity_width):
    """Zero-pad every state panel and the infinity block to their carriers (inert columns).

    A carrier is a recipe bound or the array's own width when wider
    (``recipe_panel_widths``, ``recipe_infinity_width``); it is never below
    the array, so no panel is ever cut.
    """
    padded = {}          # a panel two states share is padded once

    def pad(a, w):
        if int(a.shape[-1]) > int(w):
            raise ValueError(f"GATE tangential_carrier: got: a panel of {int(a.shape[-1])} columns on a "
                             f"carrier of {int(w)}; want: carrier >= panel; why: a carrier is the recipe "
                             "bound or the panel's own width, never narrower")
        if (id(a), int(w)) not in padded:
            padded[id(a), int(w)] = (a if int(a.shape[-1]) == int(w)
                                     else _pad_columns(a.sharding, a.shape, int(w))(a))
        return padded[id(a), int(w)]
    return ([(st[0], *(pad(a, w) for a in st[1:])) for st, w in zip(states, widths)],
            tuple(pad(a, infinity_width) for a in infinity))


def round_tables(counts, widths, nodes, infinity_counts, infinity_width, *, column_extent, ordered,
                 odd_moments, key=None, history=None, headroom: float = 0.0,
                 full_capacity_below: int = 0, min_extent: int = 0):
    """Host column tables of one round: each slot's states packed into its pencil columns.

    ``counts`` int [P, A] retained widths per slot and state, ``widths`` the A
    panel widths, ``nodes`` the A state nodes (s, or z on the ordered route),
    ``infinity_counts`` [P] retained infinity widths of the [P, n,
    ``infinity_width``] infinity panels. A state keeps its carrier
    ``column_extent(count)`` with the inert tail inside, as a per-parent pack
    does; each slot is compacted in state order and padded with zero columns to
    the round extent. An ordered round packs originals (the first A/2 states)
    and mirrors (the last A/2) as two halves of one extent, so every slot stays
    in the paired layout [X(z); X(-z)].

    The extent is the carrier of the largest selection, at most the panels'
    capacity. With ``key`` and ``history`` (``carrier_history``, in the SC
    session) it is grow-only across the model's rounds and SC maps: the partner
    (TRS-odd) counts have no bound below the capacity, and the capacity costs
    the pencil eigh (capacity / high water)^3 on every round of every map (CrI3
    24x24 at P64: CC 20800 against 17472, TT 32000 against 24832), so the extent
    is discovered in map 0 and held from then on. The hold is keyed by the model
    alone, not by its panel count: the line sites, and so the panels, change
    from map to map, while the q-local round program takes the packed columns
    (``pack_panels``), whose shape is this extent only. (The face programs still
    join the panels themselves, so a new panel count compiles them again.) A held
    extent past this round's capacity is more inert zero columns.

    Returns a dict: ``order`` int32 [P, F] (index sum(widths) is the zero
    column), ``points`` complex128 [P, F], ``active`` bool [P, side] (finite
    columns, then the infinity block; k0 and k1 on an odd-moment ordered round,
    none on a finite-state ordered bank), and ``own`` [P], each slot's Gram
    spectrum length at its own extent, for the receipt; ``extents`` [P, 2]
    carries each finite half and infinity block before round padding.
    """
    import numpy as np

    counts = np.asarray(counts, np.int64)
    ranks, states = counts.shape
    offsets = np.concatenate(([0], np.cumsum(widths))).astype(np.int64)
    carriers = np.asarray([[column_extent(int(c)) for c in row] for row in counts], np.int64)
    halves = (range(states // 2), range(states // 2, states)) if ordered else (range(states),)
    # The state panels sit on their recipe carriers (``recipe_panel_widths``),
    # so a round program's inputs have one shape; only this extent, the pencil
    # side, follows the selection. The padding is inert: zero columns that
    # the zero-row-safe eigensolver keeps out of every spectrum.
    if np.any(carriers > np.asarray(widths, np.int64)[None, :]):
        raise ValueError("GATE tangential_round_tables: got: a state carrier wider than its "
                         "panel; want: column_extent(count) <= panel width; why: its columns "
                         "would index the next state's panel")
    capacity = max(sum(int(widths[a]) for a in half) for half in halves)
    selected = max(int(carriers[:, list(half)].sum(axis=1).max()) for half in halves)
    if int(min_extent) > 0:
        selected = max(selected, min(capacity, int(min_extent)))
    # Never below the selection: an extent function may saturate on a sum.
    extent = min(capacity, max(selected, column_extent(selected)))
    if int(full_capacity_below) > 0 and capacity * len(halves) <= int(full_capacity_below):
        extent = max(extent, capacity)
    # The extent tiles the mesh as every carrier does (a face column block per y rank):
    # rounded up to the smallest carrier, a no-op whenever the panels sit on carriers.
    grain = max(1, int(column_extent(1)))
    extent = -(-extent // grain) * grain
    if key is not None:
        if history is None:
            raise ValueError("round_tables: a grow-only extent needs the model's carrier history")
        name = (key, "extent", len(halves))
        before = int(history.get(name, (0,))[0])
        if extent > before:
            if float(headroom) > 0.0:
                padded_raw = int(np.ceil(extent * (1.0 + float(headroom))))
                padded = max(padded_raw, int(column_extent(padded_raw)))
                padded = -(-padded // grain) * grain
                extent = min(capacity, max(extent, padded))
            history[name] = (extent,)
        else:
            extent = before
    order = np.full((ranks, extent * len(halves)), offsets[-1], np.int32)
    points = np.zeros(order.shape, np.complex128)
    live = np.zeros(order.shape, bool)
    for r in range(ranks):
        for k, half in enumerate(halves):
            at = k * extent
            for a in half:
                c = int(carriers[r, a])
                order[r, at:at + c] = offsets[a] + np.arange(c)
                points[r, at:at + c] = nodes[a]
                live[r, at:at + int(counts[r, a])] = True
                at += c
    blocks = (2 if odd_moments else 0) if ordered else 1
    tail = np.arange(infinity_width)[None, :] < np.asarray(infinity_counts)[:, None]
    finite = carriers[:, list(halves[0])].sum(axis=1)
    infinity = np.asarray([column_extent(int(c)) if blocks else 0 for c in infinity_counts], np.int64)
    return dict(order=order, points=points, active=np.concatenate((live,) + (tail,) * blocks, axis=1),
                own=finite + infinity, extents=np.column_stack((finite, infinity)),
                extent=int(extent), blocks=int(blocks), column_extent=column_extent,
                nodes=tuple(complex(z) for z in nodes))


def pack_panels(fields, order, widths, *, mesh_xy, layout='batch', order_device=None):
    """Each slot's pencil columns, placed from the round's state panels one panel at a time.

    ``fields`` are K lists of the round's S state panels ``[B, n_k, r_s]`` (Q,
    WQ, dWQ, or a cross action), ``order`` the host ``[B, F]`` table of
    ``round_tables`` (column ``order[b, f]`` of the joined panels;
    ``sum(widths)`` is the zero column) and ``widths`` the S panel widths.
    Returns K arrays ``[B, n_k, F]`` with ``out[b, :, f] = panel_s[b, :, j]``
    where ``order[b, f] = offset_s + j`` and zero where it names the zero
    column, in the panels' ``layout``: ``'batch'`` (whole parents per rank,
    ``P(BATCH)``) or ``'face'`` (``P(None, 'x', 'y')``).

    Panel widths > 8 are bucketed onto power-of-2 rungs (aligned to ``py`` in
    face layout, matching :func:`pack_round`), so one compiled ``_pack_place``
    executable serves every width in a rung. Face bucketing pads each ``y``-rank's
    local tile with zero inter-rank communication and maps ``dest`` to the
    corresponding slab column, dropping padded columns via ``dest == extent``.
    """
    import numpy as np
    from common.device_index import device_index
    order = np.asarray(order)
    slots, extent = (int(v) for v in order.shape)
    py = int(mesh_xy.shape['y'])
    offsets = np.concatenate(([0], np.cumsum(widths))).astype(np.int64)
    shapes = tuple((int(panels[0].shape[1]), np.dtype(panels[0].dtype).name) for panels in fields)
    key = (mesh_xy, layout, slots, extent, shapes)
    accs = _pack_start(*key)()
    if layout == 'batch':
        if order_device is None:
            order_device = _batch_put(mesh_xy, order.astype(np.int32))
        # The panel offset is carried on the device: 0 from a compiled constant,
        # advanced by each panel program by its traced actual width, so the offsets
        # never cross from the host while bucketed panels share one executable.
        offset = _pack_offset_zero(mesh_xy)()
    for s, width in enumerate(int(w) for w in widths):
        panels = tuple(panels[s] for panels in fields)
        if layout == 'batch':
            bwidth = _pack_bucket_width(width)
            if bwidth > width:
                panels = tuple(
                    p if int(p.shape[-1]) == bwidth
                    else _pad_columns(p.sharding, p.shape, bwidth)(p)
                    for p in panels
                )
            accs, offset = _pack_place(*key, bwidth)(
                accs, panels, order_device, offset, device_index(mesh_xy, width),
            )
            continue
        bwidth = _pack_face_bucket_width(width, py)
        # dest[b, j]: where slab column j of panel s lands in slot b's pencil, F (dropped) if nowhere.
        b, f = np.nonzero((order >= offsets[s]) & (order < offsets[s] + width))
        dest = np.full((slots, bwidth), extent, np.int32)
        j_glob = order[b, f] - offsets[s]
        if bwidth > width:
            w_loc, bw_loc = width // py, bwidth // py
            panels = tuple(
                p if int(p.shape[-1]) == bwidth
                else _pad_face_local_cols(mesh_xy, p.ndim, bw_loc - w_loc)(p)
                for p in panels
            )
            slab_col = (j_glob // w_loc) * bw_loc + (j_glob % w_loc) if py > 1 else j_glob
        else:
            slab_col = j_glob
        dest[b, slab_col] = f
        accs = _pack_place(*key, bwidth)(accs, panels, dest)
    return _pack_finish(*key)(accs)


def _pack_bucket_width(width: int) -> int:
    """Bucket panel width for ``_pack_round_place`` / ``_pack_place`` to prevent per-multiplet compile storms.

    Tiny unit-test widths (<= 8) stay exact; widths > 8 snap up to the next
    power of 2 so line and imaginary panels share ONE compiled placement
    executable per power-of-2 rung across every round.
    """
    w = int(width)
    if w <= 8:
        return w
    return 1 << (w - 1).bit_length()


def _pack_face_bucket_width(width: int, py: int) -> int:
    """Power-of-2 bucket rung aligned to ``py`` for face-layout ``_pack_place``."""
    bw = _pack_bucket_width(int(width))
    py_i = max(1, int(py))
    if py_i > 1 and bw % py_i != 0:
        bw = -(-bw // py_i) * py_i
    return bw


def pack_round(fields, widths, nodes, infinity, infinity_width, *, extent, halves, blocks, real,
               mesh_xy, column_extent):
    """A batch round's packed pencil columns AND its tables, built on the devices.

    ``fields`` are the K lists of the round's S state panels ``[B, n_k, r_s]`` (Q, WQ, dWQ; Q
    first), ``widths`` their carriers, ``nodes`` the S state nodes, ``infinity`` the round's
    infinity panels (directions first, ``infinity_width`` columns), ``extent`` the per-half
    extent and ``halves`` 2 on the ordered route (originals, then mirrors), else 1; ``blocks``
    the infinity blocks of ``active`` (``round_tables``).  Returns ``(live [B], points [B, F],
    active [B, side], (Q, WQ, dWQ) [B, n_k, F])`` at ``P(BATCH)``: the values
    :func:`round_tables` + :func:`round_operands` + :func:`pack_panels` give, with the retained column counts kept on the devices.

    A state's retained count on each slot is read from its own direction panel, the number
    of its nonzero columns: retained directions are nonzero (unit vectors, or W applied to
    them) with an exact zero tail past the count (the selection's mask, the store's panels,
    ``_times_zero`` for an empty partner), and synthetic slots count none (``live``).  Each
    panel's program places its columns at the slot's running position in its half, on the
    carrier ``column_extent(count)`` (a traced int32 ladder table), sets ``points`` to its node
    (read from the shared frequency array at the panel's device index) and ``active`` on its count,
    and advances the position: the host loop of ``round_tables``, element for element.
    """
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local_cached
    from common.device_index import device_index
    from gw.tangential_directions import device_points
    slots, states = int(fields[0][0].shape[0]), len(widths)
    F = int(extent) * int(halves)
    shapes = tuple((int(panels[0].shape[1]), np.dtype(panels[0].dtype).name) for panels in fields)
    key = (mesh_xy, 'batch', slots, F, shapes)
    accs, state = _pack_round_start(*key, int(halves))()
    live = _live_mask(mesh_xy, slots, int(real))
    table = device_points(mesh_xy, nodes)
    per_half = states // int(halves)
    widths_i = [int(w) for w in widths]
    bucket_widths = [_pack_bucket_width(w) for w in widths_i]
    top = max(max(bucket_widths), int(infinity_width))
    rungs = np.asarray([int(column_extent(c)) if c else 0 for c in range(top + 1)], dtype=np.int32)
    ladder_dev = device_put_process_local_cached(rungs, NamedSharding(mesh_xy, P()))
    for s, (width, bwidth) in enumerate(zip(widths_i, bucket_widths)):
        half = min(s // per_half, int(halves) - 1)
        panel_tuple = tuple(
            panels[s] if int(panels[s].shape[-1]) == bwidth
            else _pad_columns(panels[s].sharding, panels[s].shape, bwidth)(panels[s])
            for panels in fields
        )
        accs, state = _pack_round_place(*key, bwidth, int(halves), int(extent))(
            accs, panel_tuple, live, state, table, ladder_dev,
            device_index(mesh_xy, s), device_index(mesh_xy, half))
    out = _pack_round_finish(*key, int(blocks), int(infinity_width))(accs, state, live, infinity[0])
    return out


def _live_mask(mesh_xy, slots, real):
    """Mark the real parents of a padded round on its batch axis."""
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local_cached
    return device_put_process_local_cached(np.arange(slots) < real, NamedSharding(mesh_xy, P(BATCH)))


@lru_cache(maxsize=None)
def _pack_round_start(mesh_xy, layout, slots, columns, shapes, halves):
    """Combined zero accumulators + round table init in one compiled kernel."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    shard = NamedSharding(mesh_xy, P(BATCH))
    start_accs = _pack_start(mesh_xy, layout, slots, columns, shapes)

    def init_round():
        return (start_accs(), (jnp.zeros((slots, halves), jnp.int32),
                               jnp.zeros((slots, columns), jnp.complex128),
                               jnp.zeros((slots, columns), bool)))
    return jax.jit(init_round, out_shardings=((shard,) * len(shapes), (shard,) * 3))


def _retained_count(panel):
    """Per slot: the nonzero columns of a direction panel [b, n, r] (its retained count)."""
    import jax.numpy as jnp
    return jnp.sum(jnp.any(panel != 0, axis=1), axis=-1).astype(jnp.int32)


@lru_cache(maxsize=None)
def _pack_round_place(mesh_xy, layout, slots, columns, shapes, width, halves, extent):
    """One state panel of :func:`pack_round`: its columns, points and active flags at the slot's
    running position in its half (a device index, so one program serves both halves);
    accumulators and tables donated. ``ladder`` is passed as a traced int32 operand."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from jax import shard_map

    def body(accs, panels, live, state, table, ladder, index, half):
        position, points, active = state
        count = jnp.where(live, _retained_count(panels[0]), 0)
        carrier = ladder[count]
        mine = jnp.arange(halves, dtype=jnp.int32)[None, :] == half
        start = half * extent + jnp.sum(jnp.where(mine, position, 0), axis=1)
        j = jnp.arange(width, dtype=jnp.int32)[None, :]
        dest = jnp.where(j < carrier[:, None], start[:, None] + j, columns).astype(jnp.int32)
        node = jax.lax.dynamic_index_in_dim(table, index, axis=0, keepdims=False)
        # The panel's columns are the contiguous range [start, start + carrier) of each slot, so
        # the tables take dense selects, not scatters (XLA:GPU expands a complex128 scatter into
        # a while loop of kernel launches per scattered row; see _pack_start).
        col = jnp.arange(columns, dtype=jnp.int32)[None, :] - start[:, None]
        held = (col >= 0) & (col < carrier[:, None])
        points = jnp.where(held, node, points)
        active = jnp.where(held, col < count[:, None], active)
        position = position + jnp.where(mine, carrier[:, None], 0)
        return (tuple(_place_rows(a, p, dest, columns) for a, p in zip(accs, panels)),
                (position, points, active))
    batch = P(BATCH)
    specs = ((batch,) * len(shapes), (batch,) * len(shapes), batch, (batch,) * 3, P(), P(), P(), P())
    out = ((batch,) * len(shapes), (batch,) * 3)
    return jax.jit(shard_map(body, mesh=mesh_xy, in_specs=specs, out_specs=out, check_vma=False),
                   donate_argnums=(0, 3))


@lru_cache(maxsize=None)
def _pack_round_finish(mesh_xy, layout, slots, columns, shapes, blocks, infinity_width):
    """The packed columns of :func:`pack_round` back to ``[B, n_k, F]`` and its ``active`` with
    the infinity blocks (the retained count of the infinity directions); accumulators donated."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from jax import shard_map

    def body(accs, state, live, qi):
        _, points, active = state
        count = jnp.where(live, _retained_count(qi), 0)
        tail = jnp.arange(infinity_width)[None, :] < count[:, None]
        packed = tuple(_held_columns(a, dt, columns) for a, (_, dt) in zip(accs, shapes))
        return live, points, jnp.concatenate((active,) + (tail,) * blocks, axis=1), packed
    batch = P(BATCH)
    specs = ((batch,) * len(shapes), (batch,) * 3, batch, batch)
    out = (batch, batch, batch, (batch,) * len(shapes))
    return jax.jit(shard_map(body, mesh=mesh_xy, in_specs=specs, out_specs=out, check_vma=False),
                   donate_argnums=(0,))


def _held(dtype):
    """``(element, pairs)`` of a field's pack accumulator: a complex field's real component
    type and 2 (each value held as its (re, im) reals side by side), a real field's own and 1."""
    import numpy as np
    dtype = np.dtype(dtype)
    return (np.finfo(dtype).dtype, 2) if np.issubdtype(dtype, np.complexfloating) else (dtype, 1)


def _slab_rows(mesh_xy, rows):
    """Rows per rank of a face matrix's slab: its x-tile's rows, padded to Py, split over y."""
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    return -(-(int(rows) // px) // py)


def _place_rows(acc, panel, dest, extent):
    """``acc[b * F + dest[b, j]] = panel[b, :, j]`` on one rank's accumulator rows (both layouts):
    panel [b, rows, r] -> rows [b * r, rows], a complex row as its held (re, im) reals."""
    import jax.numpy as jnp
    b, rows, r = panel.shape
    # A dropped column (dest F) goes past the accumulator, never onto the next slot's first column.
    index = jnp.where(dest < extent, jnp.arange(b)[:, None] * extent + dest, b * extent)
    update = jnp.swapaxes(panel, 1, 2).reshape(b * r, rows)
    if _held(update.dtype)[1] == 2:
        # Each complex row as its held (re, im) reals, so the scatter moves float64.
        update = jnp.stack((update.real, update.imag), axis=-1).reshape(b * r, 2 * rows)
    return acc.at[index.reshape(-1)].set(update, mode='drop')


def _panel_destinations(order, offset, width, extent, actual_width=None):
    """``dest[b, j]`` of one panel on one rank's slots, from its rows of the round's ``order``:
    the packed column f with ``order[b, f] == offset + j`` for ``0 <= j < actual_width``,
    else ``extent`` (dropped). The table names each source column at most once per slot."""
    import jax.numpy as jnp
    b, f = order.shape
    j = order - offset
    limit = width if actual_width is None else actual_width
    taken = (j >= 0) & (j < limit)
    rows = jnp.broadcast_to(jnp.arange(b, dtype=jnp.int32)[:, None], (b, f))
    cols = jnp.where(taken, j, width).astype(jnp.int32)
    column = jnp.broadcast_to(jnp.arange(f, dtype=jnp.int32)[None, :], (b, f))
    return jnp.full((b, width), extent, jnp.int32).at[rows, cols].set(column, mode='drop')


def _held_columns(acc, dtype, extent):
    """One rank's accumulator rows back to ``[slots, rows, F]`` columns of ``dtype``."""
    import jax
    import jax.numpy as jnp
    if _held(dtype)[1] == 2:
        # The held (re, im) reals back to complex values, before the transpose.
        pair = acc.reshape(acc.shape[0], -1, 2)
        acc = jax.lax.complex(pair[..., 0], pair[..., 1])
    return jnp.swapaxes(acc.reshape(-1, extent, acc.shape[-1]), 1, 2)


@lru_cache(maxsize=None)
def _pack_start(mesh_xy, layout, slots, extent, shapes):
    """The K zero accumulators of ``pack_panels``, row-major in the packed column.

    Each holds packed column f of slot b as row ``b * F + f``, so a panel's
    columns land as contiguous rows; along the minor axis every update would
    be a strided column. A complex field's row is held as its (re, im) pairs
    (``_held``). Batch: ``[B * F, n_k]`` at ``P(BATCH)``, rank r holding its
    own slots' rows. Face: ``[B * F, P * s_k]`` at ``P(None, ('x', 'y'))``,
    rank x*Py+y holding s_k = ``_slab_rows`` whole pencil rows (its x-tile's
    rows, padded to a multiple of Py, block y of them) of every slot, so a
    panel's columns land in any packed column without a second exchange.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    if layout == 'batch':
        spec, rows = P(BATCH), [n for n, _ in shapes]
    else:
        spec, rows = P(None, BATCH), [int(mesh_xy.size) * _slab_rows(mesh_xy, n) for n, _ in shapes]
    sharding = NamedSharding(mesh_xy, spec)
    # A complex accumulator is held as float64 (re, im) pairs: XLA:GPU expands a complex128
    # scatter into a while loop of one iteration (several kernel launches) per scattered row.
    held = [(r, *_held(dt)) for r, (_, dt) in zip(rows, shapes)]

    def make_zeros():
        return tuple(jnp.zeros((slots * extent, r * pairs), dt) for r, dt, pairs in held)
    return jax.jit(make_zeros, out_shardings=(sharding,) * len(shapes))


@lru_cache(maxsize=None)
def _pack_place(mesh_xy, layout, slots, extent, shapes, width):
    """``acc[k][b * F + dest[b, j]] = panel_k[b, :, j]`` for one panel width, accumulators donated.

    Batch: whole parents per rank, no exchange. Face: one all_to_all over y
    moves the panel's tile ``[B, m, r/Py]`` to its slab ``[B, s, r]`` (row
    block y of the x-tile, every column of the panel in global order), the
    same bytes as the tile; the scatter is then local.
    """
    import lxkit
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from jax import shard_map
    py = int(mesh_xy.shape['y'])
    if layout == 'batch':
        def body(accs, panels, order, offset, actual_width):
            dest = _panel_destinations(order, offset, width, extent, actual_width)
            return (tuple(_place_rows(a, p, dest, extent) for a, p in zip(accs, panels)),
                    offset + actual_width.astype(offset.dtype))
        specs = ((P(BATCH),) * len(shapes), (P(BATCH),) * len(shapes), P(BATCH), P(), P())
        out = ((P(BATCH),) * len(shapes), P())
    else:
        def body(accs, panels, dest):
            placed = []
            for acc, panel, (n, dt) in zip(accs, panels, shapes):
                rows = int(acc.shape[1]) // _held(dt)[1]
                pad = py * rows - int(panel.shape[1])
                if pad:
                    panel = jnp.pad(panel, ((0, 0), (0, pad), (0, 0)))
                # Face tile -> slab: split the rows over y, join the column blocks in y order.
                if py > 1:
                    panel = lxkit.all_to_all(panel, 'y', split_axis=1, concat_axis=2, tiled=True)
                placed.append(_place_rows(acc, panel, dest, extent))
            return tuple(placed)
        slab = P(None, BATCH)
        specs = ((slab,) * len(shapes), (P(None, 'x', 'y'),) * len(shapes), P())
        out = (slab,) * len(shapes)
    return jax.jit(shard_map(body, mesh=mesh_xy, in_specs=specs, out_specs=out, check_vma=False),
                   donate_argnums=0)


@lru_cache(maxsize=None)
def _pack_offset_zero(mesh_xy):
    """A batch pack's first panel offset, fetched via process-local scalar cache (no live DeviceArray in closure)."""
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local_cached
    sh = NamedSharding(mesh_xy, P())
    return lambda: device_put_process_local_cached(np.int32(0), sh)


@lru_cache(maxsize=None)
def _pack_finish(mesh_xy, layout, slots, extent, shapes):
    """The packed accumulators as ``[B, n_k, F]`` in the panels' layout: each rank turns its rows
    back to columns (one local transpose per field), the accumulators donated; the face then
    takes the inverse all_to_all (slab -> tile) and drops its row padding."""
    import lxkit
    import jax
    from jax.sharding import PartitionSpec as P
    from jax import shard_map
    if layout == 'batch':
        def finish_batch(accs):
            return tuple(_held_columns(a, dt, extent) for a, (_, dt) in zip(accs, shapes))
        return jax.jit(shard_map(finish_batch, mesh=mesh_xy, in_specs=((P(BATCH),) * len(shapes),),
                                 out_specs=(P(BATCH),) * len(shapes), check_vma=False), donate_argnums=0)
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    if extent % py:
        # round_tables rounds every extent to the smallest carrier, which tiles the mesh.
        raise ValueError(f"pack_panels: the extent {extent} must tile the {py} y ranks of the face; "
                         "build the tables with the face's column_extent (round_tables)")

    def body(accs):
        out = []
        for acc, (rows, dt) in zip(accs, shapes):
            columns = _held_columns(acc, dt, extent)
            if py > 1:
                columns = lxkit.all_to_all(columns, 'y', split_axis=2, concat_axis=1, tiled=True)
            out.append(columns[:, :rows // px])
        return tuple(out)
    return jax.jit(shard_map(body, mesh=mesh_xy, in_specs=((P(None, BATCH),) * len(shapes),),
                             out_specs=(P(None, 'x', 'y'),) * len(shapes), check_vma=False), donate_argnums=0)


def own_extent_receipts(reduction, own):
    """Per-slot receipt rows of a round reduction at each parent's own extent.

    A parent's own ascending spectrum carries exact-zero capacity padding.
    Its receipt drops that many exact zeros, reads ``gram_min_relative``, and
    normalizes the metric residual by its own side. ``reduction`` holds host
    arrays [P, ...]; returns one dict of [1, ...] arrays per entry of ``own``.
    """
    import numpy as np

    rows = []
    for slot, side in enumerate(int(v) for v in own):
        row = {key: value[slot:slot + 1] for key, value in reduction.items()}
        spectrum = row["gram_spectrum_relative"][0]
        # Capacity padding contributes exact zeros at their ascending place;
        # drop that many exact zeros to recover the own-extent spectrum.
        pad = spectrum.size - side
        zeros = np.flatnonzero(spectrum == 0)
        kept = np.delete(spectrum, zeros[len(zeros) - pad:] if pad > 0 else [])[:side]
        row["gram_spectrum_relative"] = kept[None]
        row["gram_min_relative"] = kept[:1]
        row["metric_inverse_root_residual_relative"] = row["metric_inverse_root_residual_fro"] / np.sqrt(side)
        rows.append(row)
    return rows


def _batch_put(mesh_xy, a):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    return jax.make_array_from_callback(a.shape, NamedSharding(mesh_xy, P(BATCH)), lambda idx: a[idx])


def round_operands(mesh_xy, tables, real):
    """A round's host tables on the devices in ONE placement: ``(live [P], points [P, F],
    active [P, side], order [P, F] int32)`` at ``P(BATCH)``, exact (``order`` and the flags
    are small integers, held in the real part of one complex128 table and split on the
    device)."""
    import numpy as np
    points = np.asarray(tables["points"], np.complex128)
    active, order = np.asarray(tables["active"]), np.asarray(tables["order"])
    live = (np.arange(len(tables["own"])) < int(real))[:, None]
    table = np.concatenate((live, points, active, order), axis=1, dtype=np.complex128)
    widths = (1, points.shape[1], active.shape[1], order.shape[1])
    return _round_operand_split(mesh_xy, widths)(_batch_put(mesh_xy, table))


@lru_cache(maxsize=None)
def _round_operand_split(mesh_xy, widths):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    edges = np.cumsum((0,) + tuple(widths))

    def split(t):
        live, points, active, order = (t[:, a:b] for a, b in zip(edges[:-1], edges[1:]))
        return (jnp.real(live[:, 0]) != 0, points, jnp.real(active) != 0,
                jnp.real(order).astype(jnp.int32))
    return jax.jit(split, out_shardings=(NamedSharding(mesh_xy, P(BATCH)),) * 4)


def host_tree(tree):
    """:func:`common.host_read.host_tree` (one device-to-host read of a pytree, bit for bit)."""
    from common.host_read import host_tree as read
    return read(tree)


_LOCAL_PRECOMPILED_AHEAD: set = set()


def clear_local_precompile_cache() -> None:
    """Clear cached local precompile-ahead signatures."""
    _LOCAL_PRECOMPILED_AHEAD.clear()


def _local_compile_ahead_once(fn, *args):
    """Deduplicated ``compile_ahead`` for batch-round programs."""
    import jax
    from common.jax_compile_cache import compile_ahead
    sig = (fn, jax.tree.structure(args), tuple(
        (tuple(x.shape), str(x.dtype), getattr(x, "sharding", None))
        if hasattr(x, "shape") else x for x in jax.tree.leaves(args)))
    if sig in _LOCAL_PRECOMPILED_AHEAD:
        return None
    _LOCAL_PRECOMPILED_AHEAD.add(sig)
    return compile_ahead(fn, *args)


def precompile_reduce_round_ahead(
    slots: int, n: int, widths, infinity_width: int, n_infinity_panels: int, tables, *,
    mesh_xy, native_eigh, ordered: bool, odd_moments: bool, keep_budget,
    all_live: bool = False, density_gram=False,
):
    """Overlap ``round_program`` and ``pack_round`` XLA compiles in parallel on helper threads."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    slots, n, infinity_width = int(slots), int(n), int(infinity_width)
    extent = int(tables["extent"])
    halves = int(tables["order"].shape[-1]) // extent
    blocks = int(tables["blocks"])
    F = extent * halves
    side = int(tables["active"].shape[-1])
    widths_i = [int(w) for w in widths]
    shapes = ((n, "complex128"),) * 3
    key = (mesh_xy, "batch", slots, F, shapes)
    S = jax.ShapeDtypeStruct
    bsh = NamedSharding(mesh_xy, P(BATCH))
    rep = NamedSharding(mesh_xy, P())
    futs = []

    # Launch the heaviest executable (round_program) first so it overlaps with
    # pad_states and the smaller pack_round micro-programs.
    budget = None if keep_budget is None else int(keep_budget)
    prog = round_program(mesh_xy, native_eigh, bool(ordered), bool(odd_moments), budget,
                         False, None, budget, density_gram=density_gram, all_live=bool(all_live))
    inf_abs = tuple(
        S((slots, n, infinity_width), jnp.complex128, sharding=bsh)
        for _ in range(int(n_infinity_panels))
    )
    futs.append(_local_compile_ahead_once(
        prog,
        S((slots,), jnp.bool_, sharding=bsh),
        S((slots, F), jnp.complex128, sharding=bsh),
        S((slots, side), jnp.bool_, sharding=bsh),
        S((slots, n, F), jnp.complex128, sharding=bsh),
        S((slots, n, F), jnp.complex128, sharding=bsh),
        S((slots, n, F), jnp.complex128, sharding=bsh),
        inf_abs,
    ))

    futs.append(_local_compile_ahead_once(_pack_round_start(*key, halves)))
    accs_abs = tuple(S((slots * F, 2 * n), jnp.float64, sharding=bsh) for _ in range(3))
    state_abs = (
        S((slots, halves), jnp.int32, sharding=bsh),
        S((slots, F), jnp.complex128, sharding=bsh),
        S((slots, F), jnp.bool_, sharding=bsh),
    )
    live_abs = S((slots,), jnp.bool_, sharding=bsh)
    table_abs = S((len(tables["nodes"]),), jnp.complex128, sharding=rep)
    idx_abs = S((), jnp.int32, sharding=rep)
    bucket_widths = [_pack_bucket_width(w) for w in widths_i]
    top = max(max(bucket_widths), infinity_width)
    ladder_abs = S((top + 1,), jnp.int32, sharding=rep)
    for bw in dict.fromkeys(bucket_widths):
        panels_abs = tuple(S((slots, n, bw), jnp.complex128, sharding=bsh) for _ in range(3))
        futs.append(_local_compile_ahead_once(
            _pack_round_place(*key, bw, halves, extent),
            accs_abs, panels_abs, live_abs, state_abs, table_abs, ladder_abs, idx_abs, idx_abs,
        ))
    qi_abs = S((slots, n, infinity_width), jnp.complex128, sharding=bsh)
    futs.append(_local_compile_ahead_once(
        _pack_round_finish(*key, blocks, infinity_width),
        accs_abs, state_abs, live_abs, qi_abs,
    ))
    return [f for f in futs if f is not None]


def precompile_round_checks_ahead(
    model, signed, qi, *, n_held: int, mesh_xy, native_eigh,
    ordered: bool, all_live: bool = False, lean_checks: bool = False,
):
    """Overlap ``round_checks`` (or lean ``round_passivity``) XLA compile with Coulomb + HDF5 reads."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    slots, n = int(model[0].shape[0]), int(model[0].shape[1])
    S = jax.ShapeDtypeStruct
    bsh = NamedSharding(mesh_xy, P(BATCH))
    rep = NamedSharding(mesh_xy, P())
    check_model = signed if (ordered and signed) else model
    model_abs = jax.tree.map(lambda a: S(a.shape, a.dtype, sharding=a.sharding), check_model)
    mat_abs = S((slots, n, n), jnp.complex128, sharding=bsh)
    if lean_checks:
        prog = round_passivity(mesh_xy, bool(ordered), bool(all_live))
        return _local_compile_ahead_once(
            prog,
            S((slots,), jnp.bool_, sharding=bsh),
            model_abs,
            mat_abs,
            S((), jnp.float64, sharding=rep),
        )
    prog = round_checks(mesh_xy, native_eigh, bool(ordered), bool(all_live))
    signed_abs = jax.tree.map(lambda a: S(a.shape, a.dtype, sharding=a.sharding), signed)
    held_abs = S((slots, int(n_held), n, n), jnp.complex128, sharding=bsh)
    qi_abs = S(qi.shape, qi.dtype, sharding=qi.sharding)
    return _local_compile_ahead_once(
        prog,
        S((slots,), jnp.bool_, sharding=bsh),
        model_abs,
        signed_abs,
        mat_abs,
        held_abs,
        held_abs,
        S((int(n_held),), jnp.complex128, sharding=rep),
        S((), jnp.float64, sharding=rep),
        mat_abs,
        mat_abs,
        qi_abs,
    )


def reduce_round(states, infinity, tables, *, real, mesh_xy, native_eigh, ordered, odd_moments, keep_budget,
                 retain_span=False, gram_keep=None, beside=None, density_gram=False, all_live=False):
    """Run ``round_program`` on one round: host tables in, round-order results out.

    A round solves its kept span on the carrier of its pole budget
    (the keep cut retains at most ``keep_budget`` directions), as the face
    round does on ``face_ritz_carrier``: the carrier is known before the
    first round, so one program serves every round and SC map, and only
    exact-zero columns ever leave the solve.  ``beside`` (the ledger Price of the round's
    operands): the program is admitted and booked at its compiled executable, which then runs.
    """
    widths = [int(st[1].shape[-1]) for st in states]
    halves = int(tables["order"].shape[-1]) // int(tables["extent"])
    live, points, active, (q, o, d) = pack_round(
        tuple([st[k] for st in states] for k in (1, 2, 3)), widths, tables["nodes"],
        tuple(infinity), int(infinity[0].shape[-1]), extent=int(tables["extent"]), halves=halves,
        blocks=int(tables["blocks"]), real=real, mesh_xy=mesh_xy, column_extent=tables["column_extent"])
    args = (live, points, active, q, o, d, tuple(infinity))
    budget = None if keep_budget is None else int(keep_budget)
    program = round_program(mesh_xy, native_eigh, bool(ordered), bool(odd_moments), budget,
                            bool(retain_span), gram_keep, budget,
                            density_gram=density_gram, all_live=bool(all_live))
    if beside is None:
        return program(*args)
    from gw.tangential_execution import compiled_for, price_round
    executable = compiled_for(program, args)
    price_round(executable, mesh_xy, beside, whole=True)
    return executable(*args)


def solve_parent_pencil(points, q, o, d, infinity, active, *, eigh, matmul,
                        gates, ordered, odd_moments, keep_budget, retain_span=False, matrix_sharding=None,
                        gram_keep=None, carrier=None, density_gram=False):
    """One equation owner for local and whole-mesh parent execution.

    Inputs carry one or more independent parents. Execution adapters supply
    service/local products and eigensolve; this function owns the pencil,
    reduction, zero policy and original/retained moment identities.
    """
    import jax.numpy as jnp
    from gw.tangential_gates import (apply_tangential_zero_policy, ordered_moment_identity,
                                     retained_moment_identity)
    from gw.tangential_pencil import (assemble_ordered_paired_pencil, assemble_tangential_pencil,
                                       col_norm2)
    from gw.tangential_reduction import reduce_ordered_tangential_pencil, reduce_tangential_pencil
    finite = [(points, q, o, d)]
    # Support geometry of the even route's Gram validity floor (tangential_reduction.gram_rounding_floor).
    rounding = dict(points=points, derivative_norm=jnp.linalg.norm(d, axis=-2), rows=int(q.shape[-2]))
    if not ordered and density_gram:
        rounding["q_norm2"] = col_norm2(q, matrix_sharding=matrix_sharding)
    if ordered:
        pencil = assemble_ordered_paired_pencil(finite, infinity if odd_moments else None, active,
                                                matmul=matmul, matrix_sharding=matrix_sharding)
        reduced = reduce_ordered_tangential_pencil(
            pencil, active, eigh=eigh, matmul=matmul, gates=gates, keep_budget=keep_budget,
            retain_span=retain_span, matrix_sharding=matrix_sharding, gram_keep=gram_keep, carrier=carrier,
            density_gram=density_gram)
        model, signed, reduction = reduced[:3]
        if retain_span:
            coefficients = reduced[3]
        elif keep_budget is not None and carrier is not None:
            # The signed solve has two halves. output_stage pads its result to
            # the pencil side for the CT span; scalar checks need only those halves.
            signed = tuple(array[..., :2 * max(1, int(carrier))] for array in signed)
        retained = ordered_moment_identity(signed, infinity, matmul=matmul) if odd_moments else {}
        model, zero = apply_tangential_zero_policy(model, gates=gates)
        zero["zero_policy"] = zero["zero_policy"] & reduction["infinite_weight_ok"]
    else:
        pencil = assemble_tangential_pencil(finite, infinity, matmul=matmul)
        model, reduction, coefficients = reduce_tangential_pencil(
            pencil, active, eigh=eigh, matmul=matmul, gates=gates, keep_budget=keep_budget,
            rounding=rounding, matrix_sharding=matrix_sharding, carrier=carrier, density_gram=density_gram)
        model, zero = apply_tangential_zero_policy(model, gates=gates)
        # The infinity block occupies the last r_inf columns of X; slice directly.
        retained = retained_moment_identity(pencil, coefficients, model,
                                            int(infinity[0].shape[-1]), matmul=matmul)
        signed = ()
    result = model, signed, (reduction, zero, retained)
    if retain_span:
        return (*result, coefficients)
    return result


@lru_cache(maxsize=None)
def round_program(mesh_xy, native_eigh, ordered, odd_moments, keep_budget, retain_span=False,
                  gram_keep=None, carrier=None, density_gram=False, all_live=False):
    """Assemble, reduce, gate and sort a round of parents, each on its own rank.

    One program over batch layout: rank r takes slot r's packed Q, WQ, dWQ
    columns (``pack_panels``, at the round's extent; no panel count enters the
    program), assembles the even or ordered pencil, reduces it with the
    local eigensolver ``native_eigh`` (zero-row safe in the service), applies the zero
    policy, forms the retained (even) or original-infinity (ordered, odd
    moments) moment identity and sorts the poles. Every slot solves at the
    round's laddered extent (``round_tables``); its inert columns are exact
    zeros that the eigensolver wrapper keeps out of every spectrum, so rounds
    and SC maps share the program's shapes. A synthetic slot (``live`` False) skips all of it through
    ``lax.cond``. No array crosses ranks: the models stay in batch layout for
    ``round_checks``; only vectors are gathered.

    Arguments ``(live [P], points, active, Q, WQ, dWQ [P, n, F], infinity)``, all
    in batch layout. Returns ``(model, signed, vectors, (reduction, zero,
    retained, permutation))`` in round order: model (b [P, n, K], poles2,
    active) and signed (c, mu, retained; ordered route, else ``()``) in batch
    layout, ``vectors`` = (poles2, active) and the diagnostics replicated. K
    is the reciprocal Ritz carrier or the ordered positive model's full side.
    A budgeted scalar ordered round retains both solved halves in the signed
    factors. A CT round keeps its full signed layout and coefficient span.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from jax import shard_map
    from gw.tangential_gates import sort_tangential_columns
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1, shared_real_pole_gates_v1_r3b

    gates = shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b
    batch, replicated = P(BATCH), NamedSharding(mesh_xy, P())
    # The service eigh deflates exact-zero rows (distrib_la._eigh_safe).
    eigh = native_eigh

    def solve(points, q, o, d, infinity, active):
        return solve_parent_pencil(points, q, o, d, infinity, active,
            eigh=eigh, matmul=_mm, gates=gates, ordered=ordered,
            odd_moments=odd_moments, keep_budget=keep_budget, retain_span=retain_span, gram_keep=gram_keep,
            carrier=carrier, density_gram=density_gram)

    def body(live, points, active, q, o, d, infinity):
        args = (points, q, o, d, infinity, active)

        if all_live:
            reduced = solve(*args)
        else:
            def work(args):
                return solve(*args)
            def skip(args):
                return jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(work, args))
            reduced = jax.lax.cond(live[0], work, skip, args)
        model, signed, diagnostics = reduced[:3]
        model, permutation = sort_tangential_columns(model)
        result = model, signed, (*diagnostics, permutation)
        return (*result, reduced[3]) if retain_span else result

    mapped = shard_map(body, mesh=mesh_xy, in_specs=(batch,) * 7, out_specs=batch, check_vma=False)

    @jax.jit
    def execute(live, points, active, q, o, d, infinity):
        reduced = mapped(live, points, active, q, o, d, infinity)
        model, signed, diagnostics = reduced[:3]
        result = model, signed, _gather(replicated, model[1:]), _gather(replicated, diagnostics)
        if retain_span:
            return (*result, reduced[3])
        return result
    return execute


def _gather(replicated, tree):
    import jax
    return jax.tree.map(lambda a: jax.lax.with_sharding_constraint(a, replicated), tree)


def _mm(a, b, *, transa='N', transb='N'):
    """The rank-local GEMM of the round programs, with the service's transa/transb flags."""
    import jax.numpy as jnp

    def op(value, trans):
        if trans == 'N':
            return value
        value = jnp.swapaxes(value, -1, -2)
        return jnp.conj(value) if trans == 'C' else value
    return jnp.matmul(op(a, transa), op(b, transb))


def book_check_eighs(eigh_plan, n, executable=None):
    """Book the passivity check program as its own part of ``spole.passivity_held``: its
    compiled ``executable`` (the eigh stacks inlined; ``memory_analysis``), never below the
    plan's own stack price (one and two matrices per parent, compiled) that is all a plan-time
    caller has, plus the provider's workspace query off route (c)."""
    import numpy as np
    import distrib_la
    from lxkit import memory
    route = max((eigh_plan.stack_route((b, n, n), np.complex128) for b in (1, 2)),
                key=lambda r: int(r.program_bytes or 0))
    # The stack's program compiled (face-sharded: spread over the mesh); off route (c) its
    # figure holds the provider's workspace query, booked as the vendor term.
    vendor = (0 if route.route == "batch_reshard" else
              distrib_la.workspace_bytes_per_rank(eigh_plan, "eigh", ((n, n),), np.complex128))
    ranks, xla = int(eigh_plan.mesh.size), int(route.program_bytes or 0) - vendor
    if executable is not None:
        from runtime.aot_memory import compiled_new_bytes
        xla = max(xla, int(compiled_new_bytes(executable)))
    memory.book(memory.Price(
        xla=memory.Term(spread=float(xla) * ranks, source=(
            "passivity check program" if executable is not None else "passivity eigh stack")
            + f", eighs {route.route} (compiled, never run)"),
        vendor=memory.Term(float(vendor), source="provider eigh workspace (distrib_la query)"),
        ranks=ranks,         label="passivity eigh stacks"), stage="spole.passivity_held")


@lru_cache(maxsize=64)
def _batch_exact_passivity_fallback_kernel(mesh_xy, native_eigh, ordered: bool):
    """Lazily-compiled rank-local exact dense ``eigh`` fallback for uncertified batch slots.

    Never compiled or traced during normal runs where matrix-free Lanczos certifies
    all slots; invoked eagerly from :func:`check_round` only for slots whose
    ``passivity_uncertified`` flag is True.
    """
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import eigh_local
    from gw.tangential_gates import _exact_passivity_fallback
    from gw.tangential_recipe import (
        shared_real_pole_gates_ordered_v1,
        shared_real_pole_gates_v1_r3b,
    )

    gates = shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b
    eigh_fn = native_eigh if native_eigh is not None else (lambda m, cut=None: eigh_local(m))
    batch, rep = P(BATCH), P()

    def _one(fac, param, act, inv, eta):
        if ordered:
            denom = 1.0 + (eta * param) ** 2
            w = jnp.where(act, 1.0 / jnp.where(act, denom, 1.0), 0.0)
            cw = jnp.where(act, 1.0 / jnp.where(act, 1.0 - 1j * eta * param, 1.0), 0.0)
        else:
            denom = param + eta ** 2
            w = jnp.where(act, 1.0 / jnp.where(act & (denom > 0.0), denom, 1.0), 0.0)
            cw = None
        return _exact_passivity_fallback(
            fac, w, inv, gates=gates, matmul=_mm, eigh=eigh_fn,
            xy_mesh=None, complex_weight=cw,
        )

    def _run_slot(m_flag, fac_1, param_1, act_1, inv_1, eta):
        def _do(args):
            return _one(*args, eta)

        def _skip(_args):
            return {
                "passivity": jnp.zeros((1,), dtype=jnp.bool_),
                "passivity_min": jnp.zeros((1,), dtype=jnp.float64),
                "passivity_max": jnp.zeros((1,), dtype=jnp.float64),
                "passivity_antihermitian_relative": jnp.zeros((1,), dtype=jnp.float64),
            }

        return jax.lax.cond(m_flag, _do, _skip, (fac_1, param_1, act_1, inv_1))

    def _body(mask, check_model, inv, eta):
        fac, param, act = check_model
        local = int(inv.shape[0])
        if local == 1:
            return _run_slot(mask[0], fac, param, act, inv, eta)
        split = lambda a: a.reshape((local, 1) + a.shape[1:])

        def _step(item):
            m_i, f_i, p_i, a_i, v_i = item
            return _run_slot(m_i, f_i, p_i, a_i, v_i, eta)

        rows = jax.lax.map(_step, (mask, split(fac), split(param), split(act), split(inv)))
        return jax.tree.map(lambda a: a.reshape((local * a.shape[1],) + a.shape[2:]), rows)

    mapped = shard_map(
        _body, mesh=mesh_xy, in_specs=(batch, batch, batch, rep),
        out_specs=batch, check_vma=False,
    )
    replicated = NamedSharding(mesh_xy, rep)

    def run_fallback(*args):
        return _gather(replicated, mapped(*args))

    return jax.jit(run_fallback)


def _resolve_uncertified_passivity_host(
    passive: dict, check_model, inverse_coulomb_sqrt, *,
    real: int, eta_ry: float, mesh_xy, eigh_plan, ordered: bool,
    is_face_layout: bool,
) -> dict:
    """Resolve any Lanczos-uncertified live passivity slots eagerly on host via exact ``eigh``.

    Strips ``passivity_uncertified`` so downstream receipts and callers always see the
    canonical 4-key passivity dictionary. On healthy models where Lanczos certifies all
    slots, returns immediately with zero fallback compilation or execution.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    out = {k: np.array(v, copy=True) for k, v in passive.items() if k != "passivity_uncertified"}
    raw_uncert = passive.get("passivity_uncertified")
    if raw_uncert is None:
        return out
    uncert = np.array(np.asarray(raw_uncert, dtype=bool), copy=True)
    uncert[int(real):] = False
    if not bool(np.any(uncert)):
        return out

    from gw.tangential_recipe import (
        shared_real_pole_gates_ordered_v1,
        shared_real_pole_gates_v1_r3b,
    )
    gates = shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b
    if is_face_layout:
        from gw.tangential_execution import face_matmul
        from gw.tangential_gates import _exact_passivity_fallback

        mm_f = face_matmul(mesh_xy)
        eigh_f = None if eigh_plan is None else eigh_plan.batched
        eta_val = np.float64(eta_ry)
        for slot in range(int(real)):
            if not bool(uncert[slot]):
                continue
            pick = partial(_leading_row, slot=slot)
            fac_s, param_s, act_s = jax.tree.map(pick, check_model)
            inv_s = pick(inverse_coulomb_sqrt)
            if ordered:
                denom = 1.0 + (eta_val * param_s) ** 2
                w_s = jnp.where(act_s, 1.0 / jnp.where(act_s, denom, 1.0), 0.0)
                cw_s = jnp.where(act_s, 1.0 / jnp.where(act_s, 1.0 - 1j * eta_val * param_s, 1.0), 0.0)
            else:
                denom = param_s + eta_val ** 2
                w_s = jnp.where(act_s, 1.0 / jnp.where(act_s & (denom > 0.0), denom, 1.0), 0.0)
                cw_s = None
            exact = _exact_passivity_fallback(
                fac_s, w_s, inv_s, gates=gates, matmul=mm_f, eigh=eigh_f,
                xy_mesh=mesh_xy, complex_weight=cw_s,
            )
            for k in out:
                out[k][slot] = np.asarray(jax.device_get(exact[k]))[0]
        return out

    from common.collectives import device_put_process_local, device_put_process_local_cached

    native_eigh = (
        eigh_plan.native_fn
        if (eigh_plan is not None and getattr(eigh_plan, "is_native", False))
        else None
    )
    mask_dev = device_put_process_local(uncert.astype(np.bool_), NamedSharding(mesh_xy, P(BATCH)))
    eta_dev = device_put_process_local_cached(np.float64(eta_ry), NamedSharding(mesh_xy, P()))
    exact_all = host_tree(
        _batch_exact_passivity_fallback_kernel(mesh_xy, native_eigh, bool(ordered))(
            mask_dev, check_model, inverse_coulomb_sqrt, eta_dev,
        )
    )
    for k in out:
        out[k] = np.where(uncert, exact_all[k], out[k])
    return out


def check_round(model, signed, inverse_coulomb_sqrt, held, moments, infinity_directions, *, real, nodes, eta_ry,
                mesh_xy, eigh_plan=None, ordered, room=None, admit_local=None, all_live=False,
                held_omitted: bool = False, room_bytes: int | None = None, stage_plan=None,
                lean_checks: bool = False):
    """Run ``round_checks`` (or lean matrix-free Lanczos passivity) matching the arrays' layout.

    When ``lean_checks=True`` (standard production GW with omitted held samples),
    runs ONLY the matrix-free Lanczos spectral-norm passivity certificate — zero
    ``n x n`` eigensolve, zero held-frequency GEMMs, and zero full-moment GEMMs.
    Even with ``lean_checks=False``, passivity uses matrix-free Lanczos so no
    ``n x n`` distributed eigensolve is ever traced into the check program; any
    rare uncertified slot (e.g. clustered passive metal near ``lambda_max = 1``)
    is resolved eagerly on host via exact ``eigh`` only for that slot.
    """
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    from gw.tangential_execution import is_face
    # Ordered checks evaluate ``signed`` only (``model`` is unused in ``_round_check_equations``);
    # substituting ``signed`` keeps the check program's input signature fixed at ``2 * carrier``
    # even when the pencil side grows across rounds.
    check_model = signed if (ordered and signed) else model
    replicated = NamedSharding(mesh_xy, P())
    if lean_checks:
        from common.collectives import device_put_process_local_cached
        eta = device_put_process_local_cached(np.float64(eta_ry), replicated)
        if is_face(check_model[0]):
            from gw.tangential_execution import face_passivity_program
            prog = face_passivity_program(mesh_xy, bool(ordered))
            dev_rows = []
            for slot in range(int(real)):
                pick = partial(_leading_row, slot=slot)
                dev_rows.append(
                    prog(jax.tree.map(pick, check_model), pick(inverse_coulomb_sqrt), eta)
                )
            rows = host_tree(dev_rows) if dev_rows else []
            passive = jax.tree.map(lambda *v: np.concatenate(v, axis=0), *rows)
            passive = _resolve_uncertified_passivity_host(
                passive, check_model, inverse_coulomb_sqrt,
                real=real, eta_ry=eta_ry, mesh_xy=mesh_xy,
                eigh_plan=eigh_plan, ordered=bool(ordered), is_face_layout=True,
            )
        else:
            prog = round_passivity(mesh_xy, bool(ordered), bool(all_live))
            live = _live_mask(mesh_xy, int(check_model[0].shape[0]), int(real))
            args = (live, check_model, inverse_coulomb_sqrt, eta)
            if admit_local is not None:
                from gw.tangential_execution import compiled_for
                prog = compiled_for(prog, args)
                admit_local(prog)
            passive = host_tree(prog(*args))
            passive = _resolve_uncertified_passivity_host(
                passive, check_model, inverse_coulomb_sqrt,
                real=real, eta_ry=eta_ry, mesh_xy=mesh_xy,
                eigh_plan=eigh_plan, ordered=bool(ordered), is_face_layout=False,
            )
        return passive, np.full((int(real), 2, 0), np.nan, dtype=np.float64), {}, {}

    if is_face(check_model[0]):
        # A face round holds ``real`` physical parents in its leading slots;
        # the gate equations are per parent, so each is checked on its own
        # leading row (no data moves) and the replicated rows are stacked.
        from gw.tangential_execution import (face_check_bytes, face_compiled, face_eigh,
                                              face_round_check_program, plan_room)
        if eigh_plan is not None and eigh_plan.n not in (None, int(check_model[0].shape[-2])):
            raise ValueError('whole-mesh tangential checks need the n x n eigh plan')
        program = lambda plan: face_round_check_program(
            mesh_xy, bool(ordered), plan, plan_room(plan), held_omitted=bool(held_omitted))
        n, rows = int(check_model[0].shape[-2]), []
        if int(real) > 0 and eigh_plan is not None:
            check_price = int(face_check_bytes(mesh_xy, n, int(check_model[0].shape[-1])))
            if stage_plan is not None or room_bytes is not None:
                from common.stage_plan import resolve_room
                from distrib_la import room_or_exhausted
                raw_room, _ = resolve_room("tangential passivity/held checks", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes)
                eigh_room = room_or_exhausted(
                    max(0, raw_room - check_price), stage="tangential passivity/held checks",
                    priced_bytes=check_price, available_bytes=max(0, raw_room),
                )
                eigh_plan, room = face_eigh(mesh_xy, n, room=eigh_room, backend=eigh_plan.requested), None
            elif callable(room):
                # The same deck eigh request as the round's own face plan, hoisted out of the slot loop.
                eigh_plan, room = face_eigh(mesh_xy, n, room=room(check_price), backend=eigh_plan.requested), None
        plan_budget = None if eigh_plan is None else eigh_plan.budget_bytes
        dev_rows = []
        for slot in range(int(real)):
            pick = partial(_leading_row, slot=slot)
            args = (jax.tree.map(pick, check_model), jax.tree.map(pick, signed),
                    pick(inverse_coulomb_sqrt), *(pick(h) for h in held),
                    np.asarray(nodes, np.complex128), np.float64(eta_ry),
                    *(pick(m) for m in moments), pick(infinity_directions))
            executable, run = face_compiled(("check", mesh_xy, bool(ordered), bool(held_omitted), eigh_plan), plan_budget,
                                            lambda _, plan=eigh_plan: program(plan), args)
            dev_rows.append(run(*args))
        rows = host_tree(dev_rows) if dev_rows else []
        passive, held_err, rec, defects = jax.tree.map(lambda *v: np.concatenate(v, axis=0), *rows)
        passive = _resolve_uncertified_passivity_host(
            passive, check_model, inverse_coulomb_sqrt,
            real=real, eta_ry=eta_ry, mesh_xy=mesh_xy,
            eigh_plan=eigh_plan, ordered=bool(ordered), is_face_layout=True,
        )
        return passive, held_err, rec, defects

    # Batch-layout equations run inside shard_map and therefore require the
    # plan's public trace-safe native callable. Face arrays were dispatched
    # above and use the plan's eager ``batched`` surface in their own program.
    native_eigh = (
        eigh_plan.native_fn
        if (eigh_plan is not None and getattr(eigh_plan, "is_native", False))
        else None
    )
    program = round_checks(mesh_xy, native_eigh, bool(ordered), bool(all_live),
                           held_omitted=bool(held_omitted))
    from common.collectives import device_put_process_local_cached
    from gw.tangential_directions import device_points
    live = _live_mask(mesh_xy, int(check_model[0].shape[0]), int(real))
    z = device_points(mesh_xy, nodes)
    eta = device_put_process_local_cached(np.float64(eta_ry), replicated)
    args = (live, check_model, signed, inverse_coulomb_sqrt, *held, z, eta,
            *moments, infinity_directions)
    if admit_local is not None:
        from gw.tangential_execution import compiled_for
        program = compiled_for(program, args)
        admit_local(program)
    passive, held_err, rec, defects = host_tree(program(*args))
    passive = _resolve_uncertified_passivity_host(
        passive, check_model, inverse_coulomb_sqrt,
        real=real, eta_ry=eta_ry, mesh_xy=mesh_xy,
        eigh_plan=eigh_plan, ordered=bool(ordered), is_face_layout=False,
    )
    return passive, held_err, rec, defects


@lru_cache(maxsize=64)
def _store_pole_rows_kernel(mesh_xy, n_blocks: int, width: int):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    w = int(width)
    del n_blocks

    def join_pole_rows(full_perm, keep_cols, poles, active):
        # A local reciprocal factor can be narrower than its mesh-aligned
        # writer block. Resize each block to ``w`` with inert 1.0 padding, gather
        # selected rows via ``full_perm``, and mask columns >= ``keep_cols`` to 1.0
        # so per-round (r, k) shifts never recompile this kernel.
        rows = [
            p[:, :w] if p.shape[-1] >= w
            else jnp.pad(p, ((0, 0), (0, w - p.shape[-1])), constant_values=1.0)
            for p in poles
        ]
        gathered = jnp.concatenate(rows, axis=0)[full_perm]
        mask = jnp.arange(w, dtype=jnp.int32)[None, :] < keep_cols[:, None]
        gathered = jnp.where(mask, gathered, jnp.asarray(1.0, dtype=gathered.dtype))
        counts = jnp.concatenate(
            [a.sum(axis=-1, dtype=jnp.int64) for a in active], axis=0
        )[full_perm]
        return gathered, counts
    rep = NamedSharding(mesh_xy, P())
    return jax.jit(join_pole_rows, out_shardings=(rep, rep))


def store_pole_rows(mesh_xy, blocks, width, order):
    """The model store's poles [nq, width] and counts [nq] int64, replicated, joined on the
    device from each round's sorted pole rows and active flags: round i keeps
    ``blocks[i] = (real, keep)`` rows and columns, padded to ``width`` with 1.0 (the store's
    inert pole), its counts the active flags summed per row, then the parents are put in
    canonical ``order`` (a dynamic traced permutation + traced keep mask so every ordering
    and per-round ``(real, keep)`` table of the same block count and width shares ONE
    compiled executable): the host join of the same rows and the host ``active.sum(axis=-1)``,
    value for value."""
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local_cached

    blks = tuple((int(r), int(k)) for r, k in blocks)
    kernel = _store_pole_rows_kernel(mesh_xy, len(blks), int(width))
    perm_np = np.asarray(tuple(int(i) for i in order), dtype=np.int32)
    rep = NamedSharding(mesh_xy, P())

    def _join(poles, active):
        row_to_full = []
        row_to_keep = []
        full_off = 0
        for p, (r_i, k_i) in zip(poles, blks):
            n_p = int(p.shape[0])
            eff_r = min(max(0, r_i), n_p)
            if eff_r > 0:
                row_to_full.append(np.arange(full_off, full_off + eff_r, dtype=np.int32))
                row_to_keep.append(np.full(eff_r, max(0, k_i), dtype=np.int32))
            full_off += n_p
        map_full = np.concatenate(row_to_full) if row_to_full else np.empty(0, dtype=np.int32)
        map_keep = np.concatenate(row_to_keep) if row_to_keep else np.empty(0, dtype=np.int32)
        full_perm = np.ascontiguousarray(map_full[perm_np], dtype=np.int32)
        keep_cols = np.ascontiguousarray(map_keep[perm_np], dtype=np.int32)
        return kernel(
            device_put_process_local_cached(full_perm, rep),
            device_put_process_local_cached(keep_cols, rep),
            poles, active,
        )
    return _join


store_pole_rows.cache_clear = _store_pole_rows_kernel.cache_clear
store_pole_rows.cache_info = _store_pole_rows_kernel.cache_info


def _leading_row(array, *, slot):
    """Parent ``slot`` of a stack whose leading parent axis is unsharded."""
    from jax.sharding import NamedSharding
    sh = array.sharding
    idx = slot
    if isinstance(sh, NamedSharding):
        from common.device_index import device_index
        idx = device_index(sh.mesh, slot)
    return _leading_row_program(sh)(array, idx)


@lru_cache(maxsize=None)
def _leading_row_program(sharding):
    import jax

    def slice_leading(a, s):
        return jax.lax.dynamic_slice_in_dim(a, s, 1, axis=0)
    return jax.jit(slice_leading, out_shardings=sharding)


def _round_check_equations(model, signed, inverse, wc, dw, z, eta, m1, m3, qi,
                           *, matmul, eigh=None, gates, ordered, return_samples=False,
                           held_omitted: bool = False, mesh=None,
                           include_uncertified: bool = False):
    """Shared gate equations; optionally return the samples already evaluated.

    The default four-result API is unchanged. Scalar-head support selection
    reads the same fitted values from this admitted check, avoiding a second
    pole evaluator or a separate tiny executable.
    """
    import jax
    import jax.numpy as jnp
    from gw.tangential_directions import _model_diagnostics
    from gw.tangential_gates import (tangential_passivity,
                                      tangential_reciprocity,
                                      signed_tangential_passivity)

    # Face programs pass ``mesh`` (or a bound Plan.batched carrying the 2D mesh);
    # local batch checks pass a plain rank-local function inside shard_map (mesh is None).
    face_mesh = mesh if mesh is not None else getattr(getattr(eigh, "__self__", None), "mesh", None)

    factor, poles, active = model
    if ordered:
        factor, mu, kept = signed
        passive = signed_tangential_passivity(
            signed, inverse, eta_ry=eta, matmul=matmul, eigh=eigh,
            gates=gates, mesh=face_mesh, include_uncertified=include_uncertified)
        node = z[:, None]
        weights = jnp.where(kept, 1 / (node * mu - 1), 0)
        slopes = jnp.where(kept, -mu / (node * mu - 1) ** 2 / (2 * node), 0)
        scale = jnp.where(kept, 1 / jnp.where(kept, jnp.abs(mu), 1), 0)
        moment_model = (factor * scale[:, None, :], scale ** 2, kept)
    else:
        passive = tangential_passivity(
            model, inverse, eta_ry=eta, matmul=matmul, eigh=eigh,
            gates=gates, mesh=face_mesh, include_uncertified=include_uncertified)
        weights = jnp.where(active, 1 / ((z ** 2)[:, None] - poles), 0)
        slopes = -weights ** 2
        moment_model = model

    n_held = int(weights.shape[0])
    coeffs = jnp.concatenate((weights, slopes), axis=0)

    def eval_entry(idx):
        is_slope = idx >= n_held
        s_idx = jnp.where(is_slope, idx - n_held, idx)
        coefficient = jax.lax.dynamic_index_in_dim(coeffs, idx, axis=0, keepdims=False)
        value = matmul(factor * coefficient[None, None, :], factor, transb='C')[0]
        if held_omitted:
            err = jnp.asarray(jnp.nan, dtype=jnp.float64)
            # Model-side TRIM reciprocity check against exact symmetric M1 reference.
            rec = {} if ordered else tangential_reciprocity(value, m1[0], gates=gates, mesh=face_mesh)
            return (err, rec, value) if return_samples else (err, rec)
        exact = jax.lax.cond(
            is_slope,
            lambda: jax.lax.dynamic_index_in_dim(dw[0], s_idx, axis=0, keepdims=False),
            lambda: jax.lax.dynamic_index_in_dim(wc[0], s_idx, axis=0, keepdims=False),
        )
        err = (jnp.linalg.norm(value - exact)
               / jnp.maximum(jnp.linalg.norm(exact), jnp.finfo(jnp.float64).tiny))
        rec = {} if ordered else tangential_reciprocity(value, exact, gates=gates, mesh=face_mesh)
        return (err, rec, value) if return_samples else (err, rec)

    result = jax.lax.map(eval_entry, jnp.arange(2 * n_held, dtype=jnp.int32))
    errors, reciprocity = result[:2]
    rows = lambda a: a.reshape((1, 2, n_held))
    defects = _model_diagnostics(moment_model, {'M1': m1, 'M3': m3}, qi,
                                 matmul=matmul)
    checked = (passive, rows(errors), jax.tree.map(rows, reciprocity), defects)
    if return_samples:
        predicted = jnp.swapaxes(result[2].reshape((2, n_held) + result[2].shape[1:]), 0, 1)
        return (*checked, predicted)
    return checked


@lru_cache(maxsize=None)
def round_passivity(mesh_xy, ordered, all_live=False):
    """Lean rank-local matrix-free Lanczos passivity check (zero ``eigh``, zero held/moment GEMMs)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from jax import shard_map
    from gw.tangential_gates import signed_tangential_passivity, tangential_passivity
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1, shared_real_pole_gates_v1_r3b

    gates = shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b
    batch, rep = P(BATCH), P()

    def _one(check_model, inverse, eta):
        if ordered:
            return signed_tangential_passivity(
                check_model, inverse, eta_ry=eta, gates=gates, mesh=None,
                include_uncertified=True)
        return tangential_passivity(
            check_model, inverse, eta_ry=eta, gates=gates, mesh=None,
            include_uncertified=True)

    def body(live, check_model, inverse, eta):
        args = (check_model, inverse, eta)
        if all_live:
            return _one(*args)

        def skip(a):
            return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(_one, *a))
        return jax.lax.cond(live[0], lambda a: _one(*a), skip, args)

    mapped = shard_map(body, mesh=mesh_xy, in_specs=(batch, batch, batch, rep),
                       out_specs=batch, check_vma=False)
    replicated = NamedSharding(mesh_xy, rep)

    def run_passivity(*args):
        return _gather(replicated, mapped(*args))
    return jax.jit(run_passivity)


@lru_cache(maxsize=None)
def round_checks(mesh_xy, native_eigh, ordered, all_live=False, held_omitted=False):
    """Passivity, held W and dW/ds, and moment defects of a round's models, each parent on its own rank.

    Arguments ``(live [P], model, signed, V^-1/2 [P, n, n], Wc and dWc/ds [P, S, n, n]
    at the held nodes z [S], eta, M1, M3 [P, n, n], Q_inf [P, n, r])``, all in
    batch layout except z and eta (replicated). The ordered route checks the
    signed model: -Wc(i eta) = sum c c^H/(1 - i eta mu), Wc(z) = c diag(1/(z mu - 1)) c^H,
    dWc/ds = c diag(-mu/(z mu - 1)^2/(2z)) c^H, moments of (c/|mu|, mu^-2). The
    even route checks W(s) = b (s - Lambda)^-1 b^H, dW/ds = -b (s - Lambda)^-2 b^H at
    s = z^2 and its reciprocity. Held samples are compared one at a time.
    Returns replicated ``(passive, held [P, 2, S], reciprocity [P, 2, S] rows,
    moment_defects)``; rows 0 and 1 of the held axis are W and dW/ds. A synthetic
    slot is skipped.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from jax import shard_map
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1, shared_real_pole_gates_v1_r3b

    gates = shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b
    batch, rep = P(BATCH), P()

    def check(model, signed, inverse, wc, dw, z, eta, m1, m3, qi):
        return _round_check_equations(
            model, signed, inverse, wc, dw, z, eta, m1, m3, qi,
            matmul=_mm, eigh=native_eigh, gates=gates, ordered=ordered,
            held_omitted=bool(held_omitted), include_uncertified=True)

    def parents(model, signed, inverse, wc, dw, z, eta, m1, m3, qi):
        """The check of a rank's local parents: the equations are written for one parent (its
        held samples share the leading broadcast axis), so several local parents are checked one
        each under ``vmap`` (their eighs batched) and their rows joined in slot order."""
        local = int(inverse.shape[0])
        if local == 1:
            return check(model, signed, inverse, wc, dw, z, eta, m1, m3, qi)
        split = lambda a: a.reshape((local, 1) + a.shape[1:])
        one = jax.tree.map(split, (model, signed, inverse, wc, dw, m1, m3, qi))
        rows = jax.vmap(lambda model, signed, inverse, wc, dw, m1, m3, qi: check(
            model, signed, inverse, wc, dw, z, eta, m1, m3, qi))(*one)
        return jax.tree.map(lambda a: a.reshape((local * a.shape[1],) + a.shape[2:]), rows)

    def body(live, model, signed, inverse, wc, dw, z, eta, m1, m3, qi):
        args = (model, signed, inverse, wc, dw, z, eta, m1, m3, qi)
        if all_live:
            return parents(*args)

        def skip(args):
            return jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(parents, *args))
        return jax.lax.cond(live[0], lambda args: parents(*args), skip, args)

    mapped = shard_map(body, mesh=mesh_xy, in_specs=(batch,) * 6 + (rep, rep) + (batch,) * 3, out_specs=batch,
                       check_vma=False)
    replicated = NamedSharding(mesh_xy, rep)

    def run_checks(*args):
        return _gather(replicated, mapped(*args))
    return jax.jit(run_checks)
