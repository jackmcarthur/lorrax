"""Response quadrature rules, frequency stream binding, SubTile2D selection, and group integration.

Extracted from :mod:`gw.response_bank` (strangler decomposition). Every public
and tested internal symbol is re-exported by :mod:`gw.response_bank`.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import sys
import threading
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import stage_plan as _stage_plan_mod, timing
from common.log import get_logger, record
from common.units import RYD_TO_EV

from .efermi import OCCUPATION_WEIGHT_FLOOR, band_in_occupation_window
from .subtile_stream import _STREAM_KERNELS, _STREAM_PROGRAMS

log = get_logger(__name__)


def _rb_attr(name: str, default=None):
    """Resolve ``name`` on ``gw.response_bank`` when loaded so monkeypatches take effect."""
    mod = sys.modules.get("gw.response_bank")
    return getattr(mod, name, default) if mod is not None else default


_RESPONSE_WEIGHTS_CACHE: list = []

_PREWARM_LOCK = threading.Lock()
_PREWARM_THREAD: threading.Thread | None = None

#: Stands in a request's attempt table for a node whose attempt raised.
_REFUSED = object()

#: An idle process's speculative attempt may run this many times the round's longest needed load.
_IDLE_SPECULATION_SPAN = 1.5

#: Energy pad (eV) of a held SC response plan.
RESPONSE_HOLD_PAD_EV = 4.0

#: TD refit chi0 pair blocks (hole space x electron space).
RESPONSE_BLOCKS = ("FF", "FA", "AF", "AA")

#: Per-rank local byte ceiling below which group carries use zero-compile tiles.
_GROUP_ZERO_TILE_BYTES = 16 << 20


def _prewarm_response_imports() -> None:
    """Start importing response-rule SciPy/minimax modules on a background thread."""
    global _PREWARM_THREAD
    if "minimax.response_rules" in sys.modules and "gw.response_pencil" in sys.modules:
        return
    with _PREWARM_LOCK:
        if _PREWARM_THREAD is not None:
            return

        def _load():
            try:
                import minimax
                _ = minimax.response_group_rules
                from . import response_pencil as _rp
                _ = _rp
            except Exception as exc:
                log.debug("optional minimax/response_pencil pre-import skipped: %s", exc)

        thread = threading.Thread(target=_load, name="lorrax-response-prewarm", daemon=True)
        thread.start()
        _PREWARM_THREAD = thread


def _wait_response_imports() -> None:
    """Wait for any in-flight background response-module prewarm."""
    thread = _PREWARM_THREAD
    if thread is not None and thread.is_alive():
        thread.join()


def _replicated_to_host(arr) -> np.ndarray:
    """Fast host read for replicated small JAX arrays."""
    if isinstance(arr, np.ndarray):
        return np.asarray(arr, dtype=np.float64)
    sh = getattr(arr, "sharding", None)
    if getattr(sh, "is_fully_replicated", False):
        shards = getattr(arr, "addressable_shards", None)
        if shards:
            return np.asarray(shards[0].data, dtype=np.float64)
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr), dtype=np.float64)


def response_weights(wfns, meta):
    """Return exact current-state screening-band weights, with carrier bands masked."""
    stop = min(int(meta.b_id_4_chi_user), int(wfns.slices.b4_logical))
    first = int(wfns.slices.b0)
    count = stop - first
    logical_count = int(wfns.slices.b4_logical) - first
    enk_obj, occ_obj = wfns.enk, wfns.occ
    for e_ref, o_ref, f_c, s_c, l_c, cached in _RESPONSE_WEIGHTS_CACHE:
        if e_ref is enk_obj and o_ref is occ_obj and (f_c, s_c, l_c) == (first, stop, logical_count):
            return cached

    energy = _replicated_to_host(enk_obj)
    occupied = _replicated_to_host(occ_obj)
    if (energy.shape != occupied.shape or count <= 0
            or count > energy.shape[1] or not np.isfinite(energy).all()
            or not np.isfinite(occupied).all()):
        raise ValueError("GATE response_occupations: got invalid band table; "
                         "want current finite screening bands; "
                         "why: exact response uses both occupation sectors")
    physical = np.arange(energy.shape[1])[None, :] < count
    f = np.where(physical, occupied, 0.0)
    u = np.where(physical, 1.0 - occupied, 0.0)
    reference = float(np.mean(energy[:, :count]))
    result = (energy, f, u, reference, {
        "band_start": first, "band_stop": stop,
        "band_carrier": energy.shape[1],
        "energy_sha256": hashlib.sha256(energy[:, :logical_count].tobytes()).hexdigest(),
        "occupation_sha256": hashlib.sha256(occupied[:, :logical_count].tobytes()).hexdigest(),
        "energy_min_ry": float(energy[:, :count].min()),
        "energy_max_ry": float(energy[:, :count].max()),
        "occupation_activity_floor": 0.0,
        "discarded_occupation_mass": 0.0,
    })
    if len(_RESPONSE_WEIGHTS_CACHE) >= 4:
        _RESPONSE_WEIGHTS_CACHE.pop(0)
    _RESPONSE_WEIGHTS_CACHE.append((enk_obj, occ_obj, first, stop, logical_count, result))
    return result


def _stream_variant(state, layout):
    variants = state["variants"]
    if layout not in variants:
        variants[layout] = state["build"](layout)
    return variants[layout]


def _resolve_stream_program(
    state,
    args,
    *,
    ahead=False,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Choose 'axis' vs 'face' analytically from stage-entry room BEFORE compiling, then admit ONCE."""
    from lxkit import memory
    prog_compiled_fn = _rb_attr("_program_compiled")
    force = state["force"]
    axis_min = int(state.get("axis_min_bytes", 0))
    native = int(state.get("native", 0))
    room, _ = _stage_plan_mod.resolve_room(
        "response_bank.stream_program", mesh_xy=state["mesh"], stage_plan=stage_plan, room_bytes=room_bytes,
    )
    chosen = force or ("face" if (axis_min and axis_min > room) else "axis")
    if ahead:
        return prog_compiled_fn(_stream_variant(state, chosen), args, ahead=True)
    from common.gpu_utils import device_budget_bytes
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    device_budget_bytes()
    kernel = _stream_variant(state, chosen)
    executable = prog_compiled_fn(kernel, args)
    need = -agreed_chunk(-compiled_new_bytes(executable, extra=native))
    if chosen == "axis" and need > room:
        if force:
            raise ValueError("GATE response_axis_room: forced axis stream exceeds compiled room")
        chosen = "face"
        kernel = _stream_variant(state, chosen)
        executable = prog_compiled_fn(kernel, args)
        need = -agreed_chunk(-compiled_new_bytes(executable, extra=native))
    price = memory.priced(0, f"response {chosen} summed bands, compiled stream + native scratch",
                          spread=need * state["mesh"].size, ranks=state["mesh"].size)
    memory.admit("Response sum-band operands", [(chosen, price)], room)
    if state["last_layout"] != chosen:
        log.debug(f"Response summed bands: {chosen} layout")
        state["last_layout"] = chosen
    return kernel


def _response_stream_kernel(mesh_xy, kgrid, n_outputs, shape, *, _ffi_key,
                            _native_scratch=0, _force_sum_layout=None, **options):
    """Cache programs, never state arrays; window data remain dynamic inputs."""
    from .w_isdf import (_get_chi_fractional_contour_kernel_face,
                         _release_evicted_programs)
    stream_kernels = _rb_attr("_STREAM_KERNELS", _STREAM_KERNELS)
    stream_programs = _rb_attr("_STREAM_PROGRAMS", _STREAM_PROGRAMS)
    key = (mesh_xy, kgrid, n_outputs, shape, _ffi_key, int(_native_scratch),
           _force_sum_layout, tuple(sorted(options.items())))
    kernel = stream_kernels.get(key)
    if kernel is None:
        def build(layout):
            return _get_chi_fractional_contour_kernel_face(
                mesh_xy, kgrid, n_outputs, shape, sum_layout=layout, **options)
        row_stream = (options.get("vertex") is not None and bool(options.get("vertex"))) or (
            options.get("pair_mode") == "direct" and options.get("k_unfold_plan") is not None)
        initial = _force_sum_layout or "axis"
        kernel = stream_kernels[key] = build(initial if row_stream else "axis")
        if row_stream:
            px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            nk_s, nb_s, n_mu_s, ns_s = (int(v) for v in shape)
            br = options.get("band_ranges")
            nb_axis = max((int(hi) - int(lo) for lo, hi in br), default=nb_s) if br else nb_s
            axis_min_bytes = (
                (2 * 16 * nk_s * nb_axis * n_mu_s * ns_s) // px + int(_native_scratch)
                if py > 1 else 0)
            stream_programs[kernel] = dict(
                mesh=mesh_xy, build=build, native=int(_native_scratch),
                axis_min_bytes=axis_min_bytes,
                force=_force_sum_layout, variants={initial: kernel}, last_layout=None)
        _release_evicted_programs()
    return kernel


def response_stream(wfns, meta, *, mesh_xy, q_ids, n_outputs,
                    pair_mode="retarded", bank_carry=False, ordered=False,
                    vertex=None, band_ranges=None, stream_pass=None, _force_sum_layout=None,
                    node_poly=False):
    """Bind the existing one-particle Green/FFT primitive to a q batch."""
    from ffi import ffi_dial_key
    from file_io.tangential_store import charge_representation

    scratch_fn = _rb_attr("_stream_scratch", _stream_scratch)
    if vertex is not None:
        if pair_mode == "laplace":
            raise ValueError("GATE response_vertex: photon Laplace cells must retain odd rows")
        n_input = vertex.families.n_parent
        if stream_pass is not None:
            from .w_isdf import photon_segments
            stream_pass = photon_segments(
                _photon_plans(wfns, meta, mesh_xy, vertex.families, len(q_ids)))[int(stream_pass)][0]
        kernel = _response_stream_kernel(
            mesh_xy, (meta.nkx, meta.nky, meta.nkz), n_outputs,
            (n_input, int(wfns.slices.nb_full), vertex.n, 4),
            _ffi_key=ffi_dial_key(), layout=wfns.layout, selected_q=tuple(q_ids), pair_mode=pair_mode,
            _native_scratch=scratch_fn(wfns, meta, mesh_xy, vertex),
            _force_sum_layout=_force_sum_layout,
            bank_carry=bank_carry, ordered=True, vertex=vertex.families,
            band_ranges=band_ranges if pair_mode == "direct" else None,
            **({} if not node_poly else dict(node_poly=True)),
            **({} if stream_pass is None else dict(stream_pass=int(stream_pass))))
        return kernel, vertex.fixed
    if not charge_representation(meta):
        raise ValueError("GATE response_representation: want an authenticated "
                         "scalar, two-component, or four-component charge carrier")
    carrier = wfns.green_parent
    source = wfns if carrier is None else carrier
    parent = None if carrier is None else carrier.plan
    nk = int(meta.nk_tot) if parent is None else int(parent.n_parent)
    n = int(meta.mu_basis.n_packed)
    source_mun = source.psi_nmu if source.psi_mun is None else source.psi_mun
    kernel = _response_stream_kernel(
        mesh_xy, (meta.nkx, meta.nky, meta.nkz), n_outputs,
        (nk, int(wfns.slices.nb_full), n, int(meta.nspinor)),
        k_unfold_plan=parent, _ffi_key=ffi_dial_key(), layout=wfns.layout, selected_q=tuple(q_ids),
        _native_scratch=scratch_fn(wfns, meta, mesh_xy, None),
        _force_sum_layout=_force_sum_layout,
        pair_mode=pair_mode, bank_carry=bank_carry, ordered=ordered, band_ranges=band_ranges,
        left_is_nmu=(source.psi_mun is None),
        **({} if not node_poly else dict(node_poly=True)),
        **({} if stream_pass is None else dict(stream_pass=0)))
    return kernel, (source_mun, source.psi_nmu, source.enk)


def stream_weights(wfns, weights, mesh_xy, *, dtype=None):
    """Restrict small host band weights to raw parents on CPU before device placement."""
    from common.collectives import device_put_process_local

    arr = np.asarray(weights) if dtype is None else np.asarray(weights, dtype=dtype)
    if wfns.green_parent is not None:
        arr = wfns.green_parent.plan.parent_rows(arr, axis=arr.ndim - 2)
    spec = P(*([None] * arr.ndim))
    return device_put_process_local(np.ascontiguousarray(arr), NamedSharding(mesh_xy, spec))


def bank_points(sample_plan):
    """Deduplicate physical evaluations while preserving the role map."""
    z = np.asarray(sample_plan["z_ry"], dtype=np.complex128)
    ids = np.asarray(sample_plan["distinct_id"], dtype=np.int64)
    held = np.asarray(sample_plan["held"], dtype=bool)
    role = np.asarray(sample_plan["role"])
    if z.ndim != 1 or not (z.shape == ids.shape == held.shape == role.shape):
        raise ValueError("GATE response_sample_plan: mismatched role arrays")
    finite = sorted(set(ids[ids >= 0].tolist()))
    if not finite or finite != list(range(len(finite))):
        raise ValueError("GATE response_sample_plan: noncontiguous evaluation IDs")
    points = []
    for sample_id in finite:
        rows = ids == sample_id
        point = z[rows][0]
        if (not np.isfinite(point) or point.imag <= 0
                or not np.all(z[rows] == point)
                or not np.all(held[rows] == held[rows][0])):
            raise ValueError("GATE response_sample_plan: mixed point/held roles "
                             "or noncausal evaluation")
        points.append(point)
    if len(set(points)) != len(points):
        raise ValueError("GATE response_sample_plan: duplicate physical evaluations")
    return np.asarray(points, dtype=np.complex128)


def response_sample_weights(f, u):
    """The sample weights on the one branch support; exact moments retain every weight."""
    ft = np.where(band_in_occupation_window(f), f, 0.0)
    ut = np.where(band_in_occupation_window(u), u, 0.0)
    return ft, ut, dict(occupation_activity_floor=OCCUPATION_WEIGHT_FLOOR,
        discarded_f_mass=float(np.sum(np.abs(f - ft))),
        discarded_u_mass=float(np.sum(np.abs(u - ut))))


def response_occupation_envelope(energy, f, u, mu):
    """Bound |f_n u_m| by amplitude*min(1, exp(beta*(E_m-E_n)))."""
    bounds, amplitude = [], 1.
    for weight, offset in ((np.abs(f), energy - mu), (np.abs(u), mu - energy)):
        maximum = max(1., float(weight.max()))
        amplitude *= maximum
        tails = (offset > 0) & (weight != 0)
        if np.any(tails):
            bounds.append(float(np.min(np.log(maximum / weight[tails]) / offset[tails])))
    return min(bounds) if bounds else 0., amplitude


def authenticate_sample_plan(sample_plan, header):
    """Compare the caller's actual role plan with the authenticated scratch."""
    stored = header["bank_sample_plan"]
    if sample_plan["role_codes"] != stored["role_codes"]:
        raise ValueError("GATE response_sample_identity: role vocabulary differs")
    for key in ("z_ry", "role", "distinct_id", "held", "support_pair", "fit_ids", "held_ids"):
        values = stored[key]
        if key == "z_ry":
            values = [complex(v["real"], v["imag"]) if isinstance(v, dict)
                      else v for v in values]
        if not np.array_equal(np.asarray(sample_plan[key]),
                              np.asarray(values), equal_nan=True):
            raise ValueError(f"GATE response_sample_identity: stale {key}")
    return header["bank_plan_digest"]


def parent_span(n_q, *, layer, parent_bytes, fixed_bytes=0, room_bytes=None):
    """Balanced parents per round of the bank's per-parent dense stages."""
    from lxkit import memory
    from runtime.tiles import TILE_BYTES, tile_units
    n_q, layer = int(n_q), max(1, int(layer))
    parent_b = max(1, int(parent_bytes))
    if room_bytes is not None and float(room_bytes) > 0.0:
        span_cap = min(
            int(0.80 * float(room_bytes)),
            memory.room_cap_bytes(0.50, floor=TILE_BYTES, ceil=1 << 50, room_bytes=room_bytes, snap=False),
        )
    else:
        span_cap = int(TILE_BYTES)
    avail = max(0, span_cap - int(fixed_bytes))
    if layer > 1 and n_q >= layer:
        if avail < layer * parent_b:
            return tile_units(parent_b, n_q, cap_bytes=avail, balanced=True)
        n_layers_total = -(-n_q // layer)
        layers = tile_units(layer * parent_b, n_layers_total, cap_bytes=avail)
        n_rounds = -(-n_layers_total // layers)
        span_layers = -(-n_layers_total // n_rounds)
        return min(n_q, span_layers * layer)
    return tile_units(parent_b, n_q, cap_bytes=avail, balanced=True)


def _parent_layer(receipt, mesh_xy):
    """Parents per mesh layer of the bank's dense algebra: P when it runs whole matrices per rank."""
    return int(mesh_xy.size) if receipt["algebra"]["execution"] == "local" else 1


def response_groups(z, group_size):
    """Consecutive sample groups: imaginary axis by Im z, then the rest by Re z."""
    order = sorted(range(len(z)), key=lambda i: (z[i].real != 0.,
                   z[i].real if z[i].real != 0. else z[i].imag))
    return [order[i:i + group_size] for i in range(0, len(order), group_size)]


def _attempt_cost(tree, node):
    """Relative wall of one whole-group attempt, reflecting GPU rSVD vs host LAPACK and scan cost."""
    if tree.warm(node):
        return 0.0
    size = float(tree.size(node))
    one = len(node) == 1
    pencil = getattr(tree, "pencil", None)
    if pencil is not None:
        err_fn = getattr(pencil, "sigma_error_for_size", None)
        on_host = bool(callable(err_fn) and err_fn(int(size)) == 0.0)
    else:
        on_host = True
    # Pencil cost: GPU rank-k rSVD is O(size^2 * k) (~10-30 ms/geom), whereas
    # host LAPACK QR+SVD is O(size^3) (~1-4 s/geom at size=1000..1500).
    pencil_cost = 4.0 * (size / 1000.0) ** 3 if on_host else 0.15 * (size / 1000.0) ** 2
    # Scan cost: scales with pole count; single-sample leaves disable stagnation
    # early-exit (patience=None) and may split forward/reverse poles.
    shapes_fn = getattr(tree, "pencil_shapes", None)
    if callable(shapes_fn):
        shapes = shapes_fn(node)
        n_poles = max(1, int(shapes[0][1])) if shapes else max(1, len(node))
    else:
        n_poles = max(1, len(node))
    scan_cost = 2.5 if one else (0.5 + 0.06 * min(n_poles, 32))
    return pencil_cost + scan_cost


def _rule_round(trees, known, world):
    """One round's attempts per process: the serial walks' next nodes, then <= 1 speculative task per idle rank."""
    need = [(i, node) for i, tree in enumerate(trees) for node in tree.pending(known[i])]
    if not need:
        return None
    cost = {}

    def estimate(i, node):
        if (i, node) not in cost:
            cost[i, node] = _attempt_cost(trees[i], node)
        return cost[i, node]

    load, plan = [0.0] * world, [[] for _ in range(world)]
    for task in sorted(need, key=lambda t: (-estimate(*t), t[0], t[1])):
        r = min(range(world), key=lambda r: (load[r], r))
        plan[r].append(task)
        load[r] += estimate(*task)
    if world > 1:
        idle_ranks = [r for r in range(world) if not plan[r]]
        if idle_ranks:
            span = max(load)
            wide = max(float(t.size(t.root)) for t in trees)
            candidates = []

            def descend(i, node, odds, depth):
                tree = trees[i]
                for half in getattr(tree, "speculative_children", tree.children)(node):
                    if trees[i].tried(half):
                        if half not in known[i]:
                            candidates.append((-odds, depth, len(candidates), i, half))
                        elif known[i][half] is not None:
                            continue
                        descend(i, half, odds * min(1.0, trees[i].size(half) / wide), depth + 1)
                    else:
                        descend(i, half, odds, depth + 1)

            for i, node in need:
                descend(i, node, min(1.0, trees[i].size(node) / wide), 1)
            # Cap speculation to strictly <= 1 task per idle rank (not plan[r])
            # so no rank/node is overloaded with 2-3 heavy tasks behind the
            # per-round all_gather barrier while peers sit idle.
            seen = set(need)
            for *_, i, node in sorted(candidates):
                if not idle_ranks:
                    break
                if (i, node) in seen:
                    continue
                est = estimate(i, node)
                if est <= _IDLE_SPECULATION_SPAN * span:
                    r = idle_ranks.pop(0)
                    plan[r].append((i, node))
                    load[r] += est
                    seen.add((i, node))
    return plan


def _rule_gather_chunk_bytes(world: int) -> int:
    """Per-rank byte chunk for rule-tree gathers (bounded >= 4 KiB so P=4096 never drops to 16 B)."""
    w = max(1, int(world))
    return max(4096, min(65536, (16 << 20) // w))


def _gather_rule_shards(
    local: list,
    rank: int,
    world: int,
    *,
    all_gather_fn=None,
    broadcast_fn=None,
) -> list[list]:
    """Gather per-rank rule-tree attempts scalably across ``world`` processes.

    Avoids empty-rank pickle traffic, caps ``chunk_bytes >= 4096`` (preventing the
    ``65536 // 4096 = 16 B`` 33.5M-RPC cliff at ``P = 4096``), and uses O(n_active)
    ``broadcast_from_process`` transfers when ``<= 16`` sparse ranks have large payloads
    at ``world >= 32``.
    """
    import pickle
    from common.collectives import all_gather_processes, broadcast_from_process

    if world <= 1:
        return [local]
    ag = all_gather_processes if all_gather_fn is None else all_gather_fn
    payload = (
        np.frombuffer(pickle.dumps(local, protocol=pickle.HIGHEST_PROTOCOL), np.uint8)
        if local else np.empty(0, np.uint8)
    )
    lengths = np.asarray(ag(np.asarray(payload.size, np.int32)), np.int64).reshape(-1)
    max_len = int(lengths.max())
    if max_len == 0:
        return [[] for _ in range(world)]

    non_empty = [r for r in range(world) if int(lengths[r]) > 0]
    can_sparse_bcast = (
        len(non_empty) <= 16
        and world >= 32
        and max_len > 4096
        and (
            broadcast_fn is not None
            or (all_gather_fn is None and int(jax.process_count()) == world)
        )
    )
    if can_sparse_bcast:
        bcast = broadcast_from_process if broadcast_fn is None else broadcast_fn
        shards: list[list] = [[] for _ in range(world)]
        for src in non_empty:
            n_src = int(lengths[src])
            buf = payload if rank == src else np.empty(n_src, np.uint8)
            got = np.asarray(bcast(buf, src_rank=src), np.uint8).reshape(-1)
            shards[src] = pickle.loads(np.ascontiguousarray(got[:n_src]).tobytes())
        return shards

    chunk_bytes = _rule_gather_chunk_bytes(world)
    if max_len <= chunk_bytes:
        padded = np.zeros(max_len, np.uint8)
        if payload.size > 0:
            padded[:payload.size] = payload
        gathered = np.asarray(ag(padded), np.uint8)
        return [
            (pickle.loads(np.ascontiguousarray(gathered[r, :int(n)]).tobytes()) if int(n) > 0 else [])
            for r, n in enumerate(lengths)
        ]

    chunks_per_rank: list[list[np.ndarray]] = [[] for _ in range(world)]
    for off in range(0, max_len, chunk_bytes):
        width = min(chunk_bytes, max_len - off)
        buf = np.zeros(width, np.uint8)
        if off < payload.size:
            take = min(width, payload.size - off)
            buf[:take] = payload[off:off + take]
        part = np.asarray(ag(buf), np.uint8)
        for r in non_empty:
            chunks_per_rank[r].append(part[r])
    return [
        (pickle.loads(np.concatenate(chunks_per_rank[r])[:int(n)].tobytes()) if int(n) > 0 else [])
        for r, n in enumerate(lengths)
    ]


def _gather_group_rules(requests, tree):
    """Build every request's rule tree across hosts; replicate the small rules."""
    from common.collectives import process_count, process_rank
    rank, world = int(process_rank()), int(process_count())
    trees = [tree(members) for members in requests]
    known = [dict() for _ in trees]
    errors = [dict() for _ in trees]
    while (plan := _rule_round(trees, known, world)) is not None:
        for i, t in enumerate(trees):
            prepare = getattr(getattr(t, "pencil", None), "prepare", None)
            if prepare is not None:
                prepare([shape for position in range(max(map(len, plan)))
                         for tasks in plan if position < len(tasks) and tasks[position][0] == i
                         for shape in t.pencil_shapes(tasks[position][1])])
        local = []
        for i, node in plan[rank]:
            try:
                local.append((i, node, trees[i].attempt(node), None))
            except Exception as error:
                local.append((i, node, None, f"{type(error).__name__}: {error}"))
        shards = _gather_rule_shards(local, rank, world)
        for shard in shards:
            for i, node, rules, error in shard:
                known[i][node] = _REFUSED if error is not None else rules
                if error is not None:
                    errors[i][node] = error
    out = []
    for i, t in enumerate(trees):
        attempts = {node: got for node, got in known[i].items() if got is not _REFUSED}
        refused = [node for node in t.pending(attempts) if node in errors[i]]
        if refused:
            raise ValueError(_response_fit_refusal(t, refused[0], errors[i][refused[0]]))
        out.append(t.rules(attempts))
    return out


def _response_fit_refusal(tree, node, error):
    """The deck-level refusal of a one-sample response fit (the service's text otherwise)."""
    if len(node) != 1 or "response exponential fit failed" not in error:
        return error
    z = complex(np.asarray(tree.z)[node[0]]) * RYD_TO_EV
    lo, hi = tree.lo * RYD_TO_EV, tree.hi * RYD_TO_EV
    gate = error.split("refused by: ", 1)[-1] if "refused by: " in error else "see below"
    return (
        f"GATE tangential_response_fit: got: the W bank sample z = {z.real:.3f} + "
        f"{z.imag:.3f}i eV (Re z / Im z = {z.real / z.imag:.1f}) over the chi0 interval "
        f"[{lo:.3f}, {hi:.3f}] eV, refused by the {gate}; want: a support whose line "
        f"samples keep Re z / Im z below about 26 (NiO, 2.6 eV height: passes to 67.0 eV, "
        f"refused from 67.7 eV); why: this sample's W(z) has no accepted exponential "
        f"rule, so the run cannot build W. The resolver puts its top line site near the "
        f"highest Sigma read, so a wider QP window raises it. Fix: "
        f"sigma_w_support_sites_ev = \"<line eV> | <imaginary eV> | <height eV>\": "
        f"the ladder of a narrower window that ran (its Sigma reads above the top site "
        f"then use the pole model's extrapolation), or a line height of at least "
        f"{z.real / 25.0:.2f} eV for this site. Service text: {error}")


def response_support(wfns, meta, sample_plan, receipt, *, print_fn=print):
    """Occupation weights, transition interval, envelope and band support."""
    from ._bank_moments import _effective_moment_band_ranges
    weights_fn = _rb_attr("response_weights", response_weights)
    energy, f_raw, u_raw, ref_mom, _ = weights_fn(wfns, meta)
    f, u, receipt["sample_activity"] = response_sample_weights(f_raw, u_raw)
    refs = np.array([energy[f != 0].max(), energy[u != 0].min()])
    lo, hi = refs[1] - refs[0], float(energy[u != 0].max() - energy[f != 0].min())
    mu = sample_plan["census"]["mu_ry"]
    decay_rate, amplitude = response_occupation_envelope(energy, f, u, mu)
    from .greens_function_kernel import _phase_band_interval
    lo_band, hi_band = _phase_band_interval(np.stack((np.asarray(f), np.asarray(u))))
    band_ranges = tuple((int(lo.min()), int(hi.max())) for lo, hi in zip(lo_band, hi_band))
    eff_ranges = _effective_moment_band_ranges(f_raw, u_raw, energy - ref_mom)
    if eff_ranges is not None:
        widened = tuple((min(a, c), max(b, d)) for (a, b), (c, d) in zip(band_ranges, eff_ranges))
        if all((wb - wa) - (b - a) <= 8 for (a, b), (wa, wb) in zip(band_ranges, widened)):
            band_ranges = widened
    session = getattr(meta, "tangential_response_rules", None)
    if session is not None:
        held = session.get("band_ranges")
        if held is None or any(a < c or b > d for (a, b), (c, d) in zip(band_ranges, held)):
            pad = RESPONSE_HOLD_PAD_EV / RYD_TO_EV
            hi_f = int(np.flatnonzero(energy.min(axis=0) <= energy[f != 0].max() + pad).max()) + 1
            lo_u = int(np.flatnonzero(energy.max(axis=0) >= energy[u != 0].min() - pad).min())
            padded = ((band_ranges[0][0], max(band_ranges[0][1], hi_f)),
                      (min(band_ranges[1][0], lo_u), band_ranges[1][1]))
            if held is not None:
                padded = tuple((min(a, c), max(b, d)) for (a, b), (c, d) in zip(padded, held))
            session["band_ranges"] = padded
        band_ranges = session["band_ranges"]
    log.debug(f"Response occupied/empty band intervals: {band_ranges} of {f.shape[-1]}")
    support = dict(f=f, u=u, refs=refs, lo=lo, hi=hi, mu=mu, decay_rate=decay_rate,
                   amplitude=amplitude, band_ranges=band_ranges)
    spec = getattr(meta, "tangential_response_blocks", None)
    if spec is not None:
        support["blocks"] = response_blocks(energy, f, u, spec["active"])
    return support


def response_blocks(energy, f, u, active):
    """chi0 as four (hole x electron) blocks, each with its own transition interval."""
    a0, a1 = (int(x) for x in active)
    band = np.arange(energy.shape[1])[None, :]
    live = (f != 0) | (u != 0)
    inside = (band >= a0) & (band < a1)
    A, F = inside & live, ~inside & live
    if not (0 <= a0 < a1 <= energy.shape[1]) or not np.any(A):
        raise ValueError(f"GATE response_blocks_active: got active bands [{a0}, {a1}) of "
                         f"{energy.shape[1]}; want a nonempty range of live chi0 bands")
    bad = F & (((f != 0) & (f != 1)) | ((u != 0) & (u != 1)))
    if np.any(bad):
        k, b = (int(x[0]) for x in np.nonzero(bad))
        raise ValueError("GATE response_blocks_frozen_fractional: got a fractional occupation "
                         f"f = {f[k, b]:.6g} on frozen band {b} (k row {k}) outside the active "
                         f"bands [{a0}, {a1}); want 0/1 on every frozen band; why: the frozen "
                         "blocks' rules are positive-interval rules built once for the run")
    holes, electrons = dict(F=F & (f == 1), A=A), dict(F=F & (u == 1), A=A)
    out = []
    for name in RESPONSE_BLOCKS:
        h, e = holes[name[0]], electrons[name[1]]
        if not np.any(h) or not np.any(e):
            continue
        refs = np.array([energy[h].max(), energy[e].min()])
        lo, hi = float(refs[1] - refs[0]), float(energy[e].max() - energy[h].min())
        if name != "AA" and not lo > 0:
            raise ValueError(f"GATE response_blocks_interval: got the {name} block's interval "
                             f"[{lo * RYD_TO_EV:.6g}, {hi * RYD_TO_EV:.6g}] eV with active bands "
                             f"[{a0}, {a1}); want lo > 0 (a band gap between A and F on that "
                             "side); fix: widen the active range to the next gap")
        out.append(dict(name=name, f=np.where(h, f, 0.), u=np.where(e, u, 0.), refs=refs,
                        lo=lo, hi=hi))
    return out


def _block_quadrature(meta, sample_plan, receipt, support, *, group_size, print_fn=print):
    """Every block's rule (held for the run) and the evaluation groups that add the blocks."""
    import minimax
    from .sigma_box_plan import snap_outward
    from .response_pencil import response_pencil_source
    gather_fn = _rb_attr("_gather_group_rules", _gather_group_rules)
    spec = meta.tangential_response_blocks
    held = spec.setdefault("held", {})
    z = bank_points(sample_plan)
    rel_tol = float(sample_plan["bank_rule_tolerance"])
    pencil = response_pencil_source()
    blocks, plans, reused = support["blocks"], [], []
    for blk in blocks:
        lo, hi = snap_outward(blk["lo"], 1., -1), snap_outward(blk["hi"], 1., +1)
        old = held.get(blk["name"])
        keep = (old is not None and old["lo"] == lo and old["hi"] == hi
                and old["rel_tol"] == rel_tol and np.array_equal(old["z"], z))
        if not keep:
            def tree(members, lo=lo, hi=hi):
                return minimax.ResponseGroupTree(lo, hi, z[members], rel_tol=rel_tol,
                                                 decay_rate=0., pencil=pencil, panels=True)
            requests = response_groups(z, len(z))
            with timing.section("bank.rule_construction", announce=True):
                rule_groups = [dict(rule, members=[members[m] for m in rule["members"]])
                               for members, rules in zip(requests, gather_fn(requests, tree))
                               for rule in rules]
            held[blk["name"]] = old = dict(name=blk["name"], lo=lo, hi=hi, z=z, rel_tol=rel_tol,
                                           reference=lo, rule_groups=rule_groups)
        plans.append(old)
        reused.append(keep)
    order = response_groups(z, len(z))[0]
    groups = []
    for a in range(0, len(order), group_size):
        members = order[a:a + group_size]
        slot = {m: i for i, m in enumerate(members)}
        passes = []
        for b, plan in enumerate(plans):
            for rule in plan["rule_groups"]:
                rows = [(slot[m], j) for j, m in enumerate(rule["members"]) if m in slot]
                if rows:
                    passes.append(dict(block=b, rule=rule, rows=rows))
        error = np.zeros((len(members), 2, 2))
        mass = np.zeros((len(members), 2, 2))
        for p in passes:
            for i, j in p["rows"]:
                error[i] += p["rule"]["sampled_error"][j]
                mass[i] = np.maximum(mass[i], p["rule"]["coefficient_mass"][j])
        groups.append(dict(members=members, passes=passes,
                           count=int(sum(p["rule"]["count"] for p in passes)),
                           sampled_error=error, coefficient_mass=mass))
    receipt["rule_provider"] = ("minimax shared-node group fits per chi0 block (FF, FA, AF positive; "
                                "AA crossing, decay rate 0; closed-form panels where a pencil fails)")
    receipt["rule"] = dict(
        interval_ry=[min(p["lo"] for p in plans), max(p["hi"] for p in plans)],
        group_size=group_size, decay_rate_ry_inv=0., occupation_amplitude=1., reused=all(reused),
        blocks=[dict(name=p["name"], interval_ry=[p["lo"], p["hi"]], reused=r,
                     nodes=int(sum(g["count"] for g in p["rule_groups"])),
                     groups=[dict(members=[int(m) for m in g["members"]], count=int(g["count"]),
                                  panel=g.get("panel"), sampled_error=g["sampled_error"].tolist())
                             for g in p["rule_groups"]])
                for p, r in zip(plans, reused)],
        groups=[dict(members=[int(m) for m in g["members"]], count=g["count"], passes=len(g["passes"]),
                     sampled_error=g["sampled_error"].tolist()) for g in groups])
    receipt["nodes"] = int(sum(g["count"] for g in groups))
    for p, r in zip(plans, reused):
        log.debug(f"Response block {p['name']}: interval (eV) [{p['lo'] * RYD_TO_EV:.8g}, "
                  f"{p['hi'] * RYD_TO_EV:.8g}], {len(p['rule_groups'])} rule group(s), "
                  f"{sum(g['count'] for g in p['rule_groups'])} nodes; "
                  + ("held" if r else "constructed"))
    log.debug(f"Response quadrature: {len(z)} samples in {len(groups)} evaluation group(s) "
              f"(planned size {group_size}), {sum(len(g['passes']) for g in groups)} block passes, "
              f"{receipt['nodes']} total Green-pair evaluations")
    return dict(plan=None, groups=groups, slots=group_size, f=support["f"], u=support["u"],
                refs=support["refs"], band_ranges=support["band_ranges"],
                blocks=[dict(name=blk["name"], f=blk["f"], u=blk["u"], refs=blk["refs"],
                             reference=plan["reference"]) for blk, plan in zip(blocks, plans)])


def response_quadrature(meta, sample_plan, receipt, support, *, group_size, print_fn=print,
                        requests=None, rule_options=None):
    """Plan the shared complex-time rule on every sample; replicate small rules."""
    if "blocks" in support:
        if requests is not None or rule_options is not None:
            raise ValueError('the TD refit block quadrature takes no requests or rule_options')
        return _block_quadrature(meta, sample_plan, receipt, support,
                                 group_size=group_size, print_fn=print_fn)
    import minimax
    from .sigma_box_plan import snap_outward
    from .tangential_recipe import SHARED_LINE_TIME_RULE
    gather_fn = _rb_attr("_gather_group_rules", _gather_group_rules)
    z = bank_points(sample_plan)
    f, u, refs = support["f"], support["u"], support["refs"].copy()
    mu = support["mu"]
    lo, hi = snap_outward(support["lo"], 1., -1), snap_outward(support["hi"], 1., +1)
    decay_rate = snap_outward(support["decay_rate"], 1., -1)
    amplitude = snap_outward(support["amplitude"], 1., +1)
    session = getattr(meta, "tangential_response_rules", None)
    old = None if session is None else session.get("frequency")
    metallic = sample_plan["census"]["partial_at_mu"]
    packet_rule = sample_plan.get("response_time_rule") if requests is None and not rule_options else None
    requests = (response_groups(z, len(z)) if requests is None
                else [[int(m) for m in members] for members in requests])
    options = dict(rule_options or {})
    rule_request = (float(sample_plan["bank_rule_tolerance"]), tuple(map(tuple, requests)), options)
    if packet_rule:
        rule_request += (packet_rule,)
    same_request = old is not None and old.get("rule_request") == rule_request
    failed = [] if old is None else [
        text for text, held in (
            (f"lo {old['lo']:.6g} -> {lo:.6g} Ry", old["lo"] <= lo),
            (f"hi {old['hi']:.6g} -> {hi:.6g} Ry", hi <= old["hi"]),
            (f"decay_rate {old['decay_rate']:.6g} -> {decay_rate:.6g} /Ry",
             old["decay_rate"] <= decay_rate),
            (f"amplitude {old['amplitude']:.6g} -> {amplitude:.6g}", old["amplitude"] >= amplitude),
            (f"metallic {old['metallic']} -> {metallic}", old["metallic"] == metallic),
            ("rule tolerance, member groups or options changed", same_request),
            (f"z moved (max {np.max(np.abs(old['z'] - z)) * RYD_TO_EV:.3g} eV)"
             if np.shape(old["z"]) == np.shape(z) else "z sample count changed",
             np.array_equal(old["z"], z)))
        if not held]
    reuse = old is not None and not failed
    if reuse:
        plan = old
    else:
        if failed and jax.process_index() == 0:
            log.warning("Response rule rebuilt at a held map; failed reuse test: "
                        + "; ".join(failed))
        pad = RESPONSE_HOLD_PAD_EV / RYD_TO_EV if session is not None else 0.
        plan_decay_rate = (
            snap_outward(support["decay_rate"] * 0.90, 1., -1)
            if (session is not None and support["decay_rate"] > 0.0)
            else decay_rate)
        plan_amplitude = (
            snap_outward(support["amplitude"] * 1.10, 1., +1)
            if (session is not None and support["amplitude"] > 0.0)
            else amplitude)
        plan = dict(lo=snap_outward(support["lo"] - pad, 1., -1),
                    hi=snap_outward(support["hi"] + pad, 1., +1), z=z, metallic=metallic,
                    decay_rate=plan_decay_rate, amplitude=plan_amplitude, rule_request=rule_request)
        plan["reference"] = 0. if plan["decay_rate"] else plan["lo"]
        previous = old["rule_groups"] if same_request else []
        from .response_pencil import response_pencil_source
        pencil = response_pencil_source()
        if options.get("capacity") not in (None, minimax.RESPONSE_RULE_CAPACITY):
            pencil = None
        log.debug("Response rule pencils: " + ("device rSVD, decisions on host"
                  if pencil is not None else "host LAPACK"))

        def tree(members):
            local = {m: i for i, m in enumerate(members)}
            warm = [dict(rule, members=[local[m] for m in rule["members"]])
                    for rule in previous if "causal_orders" not in rule and set(rule["members"]) <= set(members)]
            return minimax.ResponseGroupTree(
                plan["lo"], plan["hi"], z[members],
                rel_tol=sample_plan["bank_rule_tolerance"] / plan["amplitude"],
                decay_rate=plan["decay_rate"], previous=warm, pencil=pencil,
                causal_packets=bool(packet_rule),
                share_line=(packet_rule == SHARED_LINE_TIME_RULE and len(members) <= group_size),
                **options)

        with timing.section("bank.rule_construction", announce=True):
            plan["rule_groups"] = [
                dict(rule, members=[members[m] for m in rule["members"]])
                for members, rules in zip(requests, gather_fn(requests, tree))
                for rule in rules]
        if session is not None:
            session["frequency"] = plan
    if plan["decay_rate"]:
        refs[:] = mu
    groups = [dict(rule, **{key: rule[key][a:a + group_size] for key in
                            ("members", "value", "derivative",
                             "sampled_error", "coefficient_mass")})
              for rule in plan["rule_groups"]
              for a in range(0, len(rule["members"]), group_size)]
    receipt["rule_provider"] = ("minimax shared-node group fit (forward t, reverse conj t from "
                                "one Green pair); sampled scalar accuracy")
    if any("shared_line_times" in g for g in groups):
        receipt["rule_provider"] += "; imaginary samples share the off-axis times"
    if any("causal_orders" in g for g in groups):
        receipt["rule_provider"] += "; causal orders mark continuum-bounded Gaussian packets"
    receipt["rule"] = dict(interval_ry=[plan["lo"], plan["hi"]], group_size=group_size,
        groups=[dict(members=[int(m) for m in g["members"]], count=int(g["count"]),
                     sampled_error=g["sampled_error"].tolist(),
                     coefficient_mass=g["coefficient_mass"].tolist(),
                     **({"causal_orders": g["causal_orders"]} if "causal_orders" in g else {})) for g in groups],
        decay_rate_ry_inv=plan["decay_rate"], occupation_amplitude=plan["amplitude"], reused=reuse)
    receipt["nodes"] = int(sum(g["count"] for g in groups))
    if jax.process_index() == 0:
        log.debug(f"Response interval (eV): [{plan['lo'] * RYD_TO_EV:.8g}, {plan['hi'] * RYD_TO_EV:.8g}]")
        log.debug(f"Response quadrature: {len(z)} samples in {len(groups)} shared-node groups "
                  f"(planned size {group_size}); each node is one Green pair serving value, "
                  "ds and both orientations; " + ("reused" if reuse else "constructed"))
        for g in groups:
            points = " ".join(f"{complex(z[m]) * RYD_TO_EV:.4g}" for m in g["members"])
            log.debug(f"Response quadrature: nodes {g['count']:4d}  error {g['sampled_error'].max():.2e}  "
                      f"kappa {g['coefficient_mass'].max():.2e}  z(eV) {points}")
        log.debug(f"Response quadrature: {receipt['nodes']} total Green-pair evaluations "
                  f"(value + derivative, forward + reverse)",
                  extra=record("response.quadrature", samples=len(z), nodes=receipt["nodes"],
                               interval_ev=[plan["lo"] * RYD_TO_EV, plan["hi"] * RYD_TO_EV],
                               z_ev=[[complex(v).real * RYD_TO_EV, complex(v).imag * RYD_TO_EV]
                                     for v in z],
                               reused=bool(reuse), rule=receipt["rule"]))
    return dict(plan=plan, groups=groups, slots=group_size, f=f, u=u, refs=refs,
                band_ranges=support["band_ranges"])


def _group_stream_arguments(rules, group):
    """Shared times and [forward/reverse, value/ds per slot, node] weights."""
    plan, refs = rules["plan"], rules["refs"]
    times = group["t"]
    shift = -(refs[1] - refs[0] - plan["reference"])
    gauge = (np.exp(shift * times), np.exp(shift * np.conj(times)))
    members = len(group["members"])
    weights = np.zeros((2, 2 * max(members, int(rules["slots"])), times.size), np.complex128)
    for side in (0, 1):
        weights[side, 0:2 * members:2] = -group["value"][:, side] * gauge[side]
        weights[side, 1:2 * members:2] = -group["derivative"][:, side] * gauge[side]
    return times, weights


def _block_pass_arguments(rules, group, p):
    """Times and [forward/reverse, value/ds per slot, node] weights of one block pass."""
    blk, rule = rules["blocks"][p["block"]], p["rule"]
    times = rule["t"]
    shift = -(blk["refs"][1] - blk["refs"][0] - blk["reference"])
    gauge = (np.exp(shift * times), np.exp(shift * np.conj(times)))
    weights = np.zeros((2, 2 * max(len(group["members"]), int(rules["slots"])), times.size), np.complex128)
    for side in (0, 1):
        for slot, j in p["rows"]:
            weights[side, 2 * slot] = -rule["value"][j, side] * gauge[side]
            weights[side, 2 * slot + 1] = -rule["derivative"][j, side] * gauge[side]
    return times, weights


@lru_cache(maxsize=8)
def _unit_node_poly(mesh_xy, capacity):
    """Constant unit polynomial [2, 4, capacity] for frequency nodes (erel^0 = 1)."""
    from common.collectives import device_put_process_local
    poly = np.zeros((2, 4, int(capacity)), np.complex128)
    poly[:, 0, :] = 1.0
    return device_put_process_local(poly, NamedSharding(mesh_xy, P()))


def _direct_placed(mesh_xy, times, weights, refs, poly=None):
    """Place direct-stream small host arrays with exact integrate in_shardings."""
    from common.collectives import device_put_process_local
    rep1, rep0 = NamedSharding(mesh_xy, P(None)), NamedSharding(mesh_xy, P())
    t_arr = np.ascontiguousarray(times, dtype=np.complex128)
    t_d = device_put_process_local(t_arr, rep1)
    w_d = device_put_process_local(np.ascontiguousarray(weights, dtype=np.complex128), rep0)
    r_d = device_put_process_local(np.ascontiguousarray(refs, dtype=np.float64), rep0)
    p_d = (_unit_node_poly(mesh_xy, int(t_arr.shape[0])) if poly is None
           else device_put_process_local(np.ascontiguousarray(poly, dtype=np.complex128), rep0))
    return t_d, w_d, r_d, p_d


def _integrate_block_passes(wfns, meta, mesh_xy, rules, group, *, q_ids, execute, receipt,
                            ordered, vertex, bank, outputs):
    """:func:`integrate_response_group` for an evaluation group of chi0 blocks."""
    from common.collectives import device_put_process_local, device_put_process_local_cached
    sw_fn = _rb_attr("stream_weights", stream_weights)
    rs_fn = _rb_attr("response_stream", response_stream)
    scratch_fn = _rb_attr("_stream_scratch", _stream_scratch)
    gz_fn = _rb_attr("_group_zeros", _group_zeros)
    dp_fn = _rb_attr("_direct_placed", _direct_placed)
    rep0 = NamedSharding(mesh_xy, P())
    n = meta.mu_basis.n_packed if vertex is None else vertex.n
    args = [(p["block"], *_block_pass_arguments(rules, group, p)) for p in group["passes"]]
    poly_d = _unit_node_poly(mesh_xy, int(np.asarray(args[0][1]).shape[0]))
    tails = [(sw_fn(wfns, blk["f"], mesh_xy, dtype=np.float64),
              sw_fn(wfns, blk["u"], mesh_xy, dtype=np.float64),
              device_put_process_local(np.ascontiguousarray(blk["refs"], np.float64), rep0),
              poly_d) for blk in rules["blocks"]]
    width = args[0][2].shape[1]
    scratch = scratch_fn(wfns, meta, mesh_xy, vertex)
    receipt["correlation_count"] += int(group["count"])
    if bank is not None:
        t0, w0, _, _ = dp_fn(mesh_xy, args[0][1], args[0][2], rules["blocks"][args[0][0]]["refs"])
        passes = _passes_ahead(bank.shapes, (width, len(q_ids)), mesh_xy,
            (t0, w0), tails[args[0][0]],
            lambda p: rs_fn(wfns, meta, mesh_xy=mesh_xy, q_ids=q_ids,
                n_outputs=width, pair_mode="direct", bank_carry=True, ordered=ordered,
                vertex=vertex, band_ranges=rules["band_ranges"], stream_pass=p, node_poly=True))
        for p, (kernel, fixed, shape) in enumerate(passes):
            raw = gz_fn(mesh_xy, shape)
            p_d = device_put_process_local_cached(np.int32(p), rep0)
            for b, times, weights in args:
                t_d, w_d, _, _ = dp_fn(mesh_xy, times, weights, rules["blocks"][b]["refs"])
                raw = execute(kernel, (t_d, w_d) + tuple(fixed)
                              + tails[b] + (raw, p_d), "direct", runtime_bytes=scratch)
            bank.put(p, raw, outputs)
            del raw
        return None
    kernel, fixed = rs_fn(wfns, meta, mesh_xy=mesh_xy,
        q_ids=q_ids, n_outputs=width, pair_mode="direct", bank_carry=True,
        ordered=ordered, vertex=vertex, band_ranges=rules["band_ranges"], node_poly=True)
    raw = gz_fn(mesh_xy, (width, len(q_ids), n, n))
    for b, times, weights in args:
        t_d, w_d, _, _ = dp_fn(mesh_xy, times, weights, rules["blocks"][b]["refs"])
        raw = execute(kernel, (t_d, w_d) + tuple(fixed) + tails[b]
                      + (raw,), "direct", runtime_bytes=scratch)
    return raw


def _group_zeros(mesh_xy, shape):
    """The donated group carry [member, q, mu_X, nu_Y] (zero-compile tiles when small)."""
    shape = tuple(int(n) for n in shape)
    sharding = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    local_shape = tuple(int(s) for s in sharding.shard_shape(shape))
    if int(np.prod(local_shape, dtype=np.int64)) * 16 <= _GROUP_ZERO_TILE_BYTES:
        from common.collectives import device_put_process_tiles
        buf = np.zeros(local_shape, dtype=np.complex128)
        return device_put_process_tiles(shape, sharding, lambda _idx: buf)
    return _group_zeros_program(mesh_xy, shape)()


@lru_cache(maxsize=16)
def _group_zeros_program(mesh_xy, shape):
    def make_group_zeros():
        return jnp.zeros(shape, jnp.complex128)
    return jax.jit(make_group_zeros,
                   out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def _group_carry(mesh_xy, shape):
    """:func:`_group_zeros`' carry as its abstract value: what a compile needs, no allocation."""
    return jax.ShapeDtypeStruct(shape, jnp.complex128,
                                sharding=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def _passes_ahead(
    shapes, lead, mesh_xy, common, tail, stream, *,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """``(kernel, fixed, carry shape)`` of every row pass of a streamed bank, submitted ahead."""
    compiled_fn = _rb_attr("_compiled")
    stream_programs = _rb_attr("_STREAM_PROGRAMS", _STREAM_PROGRAMS)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    rep0 = NamedSharding(mesh_xy, P())
    p_abstract = jax.ShapeDtypeStruct((), jnp.int32, sharding=rep0)
    passes = [(*stream(p), (*lead, px * rows, py * cols)) for p, (rows, cols) in enumerate(shapes)]
    passes_plan = (
        _stage_plan_mod.ensure_stage_plan(
            "response_bank.passes_ahead", mesh_xy=mesh_xy, stage_plan=stage_plan, host_budget_override=0,
        )
        if (room_bytes is None and any(k in stream_programs for k, _, _ in passes))
        else stage_plan
    )
    for p, (kernel, fixed, shape) in enumerate(passes):
        compiled_fn(
            kernel,
            common + tuple(fixed) + tail + (_group_carry(mesh_xy, shape), p_abstract),
            ahead=True,
            stage_plan=passes_plan,
            room_bytes=room_bytes,
        )
    return passes


def _kconv_table_bytes_for_parent(parent, mesh_xy) -> float:
    """Per-rank bytes of placed ``DeviceLoadTables`` (live cache or analytic pre-placement)."""
    from .w_isdf import charge_kconv_table_bytes

    tbl_b = float(charge_kconv_table_bytes())
    if tbl_b > 0.0:
        return tbl_b
    plan_obj = getattr(parent, "plan", None)
    if plan_obj is None or not hasattr(plan_obj, "unfold_load_tables"):
        return 0.0
    t_host = plan_obj.unfold_load_tables()
    px_t = max(1, int(mesh_xy.shape["x"]))
    py_t = max(1, int(mesh_xy.shape["y"]))
    total = 0
    for attr, div in (
        ("row", 1),
        ("trs", 1),
        ("lsrc", px_t),
        ("rsrc", py_t),
        ("mph", px_t),
        ("nph", py_t),
        ("spin", 1),
    ):
        arr = getattr(t_host, attr, None)
        if arr is not None:
            total += int(np.asarray(arr).nbytes) // div
    spin_r = getattr(t_host, "spin_r", None)
    if spin_r is None:
        spin_r = getattr(t_host, "spin", None)
    if spin_r is not None:
        total += int(np.asarray(spin_r).nbytes)
    return float(total)


def _tangential_subtile_room_bytes(
    wfns, meta, mesh_xy, *, resident_bytes: float | None = None,
) -> tuple[float, float, float]:
    """Return ``(b_eff, res_b, room_q)`` for tangential 2D sub-tile admission (includes psi + kconv tables)."""
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory as _mem
    from .screening import psi_face_bytes_per_rank

    parent = getattr(wfns, "green_parent", None)
    ns = int(meta.nspinor)
    b_eff = float(device_budget_bytes())
    f_b = float(psi_face_bytes_per_rank(wfns, mesh_xy))
    if f_b <= 0.0 and parent is not None:
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        n_faces = 1.0 if (px == py and ns != 4) else 2.0
        f_b = (
            n_faces * 16.0 * float(int(parent.plan.n_parent)) * float(int(wfns.slices.nb_full))
            * float(int(meta.mu_basis.n_packed)) * float(ns) / float(max(1, int(mesh_xy.size)))
        )
    tbl_b = _kconv_table_bytes_for_parent(parent, mesh_xy) if parent is not None else 0.0
    base_res = f_b + tbl_b
    res_b = base_res if resident_bytes is None else max(base_res, float(resident_bytes))
    room_q = float(_mem.bucket(max(0.0, b_eff - res_b)))
    return b_eff, res_b, room_q


def _choose_tangential_subtile_2d(
    wfns, meta, mesh_xy, *, n_out: int, n_q_out: int,
    out_host_spill: bool = False, _force_chi_subtile_2d=None,
    resident_bytes: float | None = None,
):
    """Select an orbit-closed 2D ``(mu_b, nu_c)`` sub-tile ``"axis"`` grid for tangential chi0."""
    parent = getattr(wfns, "green_parent", None)
    if parent is None:
        return None
    from ffi.fft import chi_q_store_ok
    from .w_isdf import choose_chi_subtile_2d
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    ns = int(meta.nspinor)
    face_shape = (
        int(parent.plan.n_parent),
        int(wfns.slices.nb_full),
        int(meta.mu_basis.n_packed),
        ns,
    )
    q_store = bool(chi_q_store_ok(mesh_xy, kgrid, ns, 1))
    b_eff, res_b, room_q = _tangential_subtile_room_bytes(
        wfns, meta, mesh_xy, resident_bytes=resident_bytes,
    )
    return choose_chi_subtile_2d(
        mesh_xy=mesh_xy,
        kgrid=kgrid,
        k_unfold_plan=parent.plan,
        face_shape=face_shape,
        n_out=int(n_out),
        n_q_out=int(n_q_out),
        complex_contour=True,
        real_times=False,
        out_host_spill=bool(out_host_spill),
        budget_bytes=b_eff,
        F_bytes=res_b,
        live_room_bytes=room_q,
        _force_chi_subtile_2d=_force_chi_subtile_2d,
        direct_stream=True,
        q_store=q_store,
    )


def integrate_response_group(wfns, meta, mesh_xy, rules, group, *, q_ids,
                             execute, receipt, ordered=False, vertex=None, bank=None, outputs=(),
                             subtile_2d=None, _force_chi_subtile_2d=None):
    """Donated [value/ds per member, q, mu_X, nu_Y]; one Green/FFT scan per group."""
    from ffi import fft as _ffi_fft
    _ffi_fft.wait_prewarm_ready()
    if "passes" in group:
        return _integrate_block_passes(wfns, meta, mesh_xy, rules, group, q_ids=q_ids,
            execute=execute, receipt=receipt, ordered=ordered, vertex=vertex, bank=bank,
            outputs=outputs)
    sw_fn = _rb_attr("stream_weights", stream_weights)
    rs_fn = _rb_attr("response_stream", response_stream)
    scratch_fn = _rb_attr("_stream_scratch", _stream_scratch)
    gz_fn = _rb_attr("_group_zeros", _group_zeros)
    dp_fn = _rb_attr("_direct_placed", _direct_placed)

    times, weights = _group_stream_arguments(rules, group)
    n = meta.mu_basis.n_packed if vertex is None else vertex.n
    t_d, w_d, refs_d, poly_d = dp_fn(mesh_xy, times, weights, rules["refs"])
    common = (t_d, w_d)
    tail = (sw_fn(wfns, rules["f"], mesh_xy, dtype=np.float64),
            sw_fn(wfns, rules["u"], mesh_xy, dtype=np.float64),
            refs_d, poly_d)
    scratch = scratch_fn(wfns, meta, mesh_xy, vertex)
    receipt["correlation_count"] += int(group["count"])

    grid_2d = subtile_2d
    if (grid_2d is None and _force_chi_subtile_2d is not None
            and vertex is None and getattr(wfns, "green_parent", None) is not None):
        grid_2d = _choose_tangential_subtile_2d(
            wfns, meta, mesh_xy,
            n_out=int(weights.shape[1]), n_q_out=len(q_ids),
            out_host_spill=(bank is not None),
            _force_chi_subtile_2d=_force_chi_subtile_2d,
        )
    if grid_2d is not None and vertex is None and getattr(wfns, "green_parent", None) is not None:
        from .subtile_stream import run_chi_subtile_2d_axis
        from .w_isdf import (
            _get_chi_direct_kernel_subtile_2d,
            _get_chi_direct_resident_zeros_fn,
            _get_chi_direct_subtile_resident_updater,
        )
        source = wfns.green_parent
        psi_mun = source.psi_nmu if source.psi_mun is None else source.psi_mun
        psi_nmu = source.psi_nmu
        ns = int(meta.nspinor)
        face_shape = (int(source.plan.n_parent), int(wfns.slices.nb_full), int(n), ns)
        n_out_g = int(weights.shape[1])
        sub_kern = _get_chi_direct_kernel_subtile_2d(
            mesh_xy, (int(meta.nkx), int(meta.nky), int(meta.nkz)),
            n_out_g, face_shape,
            k_unfold_plan=source.plan,
            plan_2d=grid_2d,
            selected_q=tuple(int(q) for q in q_ids),
            ordered=bool(ordered),
            band_ranges=rules["band_ranges"],
            node_poly=True,
        )
        receipt["subtile_2d"] = dict(
            n_row_slabs=int(grid_2d.n_row_slabs),
            n_col_slabs=int(grid_2d.n_col_slabs),
            S_rows=int(grid_2d.S_rows),
            S_cols=int(grid_2d.S_cols),
            R=int(grid_2d.R),
        )
        _in_layout = getattr(wfns, "layout", "face")
        _secs = receipt.setdefault("seconds", {})
        if bank is not None:
            from common.host_spill import prefetch_small_shards_to_host_async

            _sub_bytes = int(n_out_g) * len(q_ids) * int(grid_2d.S_rows) * int(grid_2d.S_cols) * 16
            _total_tiles = int(grid_2d.n_row_slabs) * int(grid_2d.n_col_slabs)
            _all_gpu = all(getattr(d, "platform", "cpu") != "cpu" for d in mesh_xy.local_devices)
            _peak_est = float(getattr(grid_2d, "peak_bytes", 0.0) or 0.0)
            _room_q_ov = _tangential_subtile_room_bytes(wfns, meta, mesh_xy)[2]
            _overlap_ok = bool(
                _all_gpu
                and _total_tiles > 1
                and 0 < _sub_bytes <= (256 << 20)
                and _room_q_ov > 0.0
                and (_peak_est + float(_sub_bytes)) <= 0.85 * float(_room_q_ov)
            )
            _pending_tile: list[tuple[int, jax.Array] | None] = [None]

            def _drain_pending_tile(*, commit: bool) -> None:
                item = _pending_tile[0]
                if item is None:
                    return
                _pending_tile[0] = None
                p_seg, p_arr = item
                try:
                    if commit:
                        _wt0 = time.monotonic()
                        jax.block_until_ready(p_arr)
                        _secs["direct_dispatch"] = _secs.get("direct_dispatch", 0.0) + time.monotonic() - _wt0
                        bank.put(p_seg, p_arr, outputs)
                finally:
                    if isinstance(p_arr, jax.Array) and not p_arr.is_deleted():
                        p_arr.delete()

            def _on_tile_bank(
                c_idx, b_idx, psi_left_b, psi_right_c, rw_d, cspec_d, **_kw,
            ):
                seg_idx = c_idx * int(grid_2d.n_row_slabs) + b_idx
                _t0 = time.monotonic()
                sub_out = sub_kern(
                    t_d, w_d, psi_left_b, psi_right_c, source.enk,
                    tail[0], tail[1], refs_d, poly_d, rw_d, cspec_d,
                )
                if _overlap_ok:
                    _secs["direct_dispatch"] = _secs.get("direct_dispatch", 0.0) + time.monotonic() - _t0
                    # Overlap completed prior tile's D2H + bank.put with current GPU subtile.
                    if _pending_tile[0] is not None:
                        try:
                            _drain_pending_tile(commit=True)
                        except BaseException:
                            if isinstance(sub_out, jax.Array) and not sub_out.is_deleted():
                                sub_out.delete()
                            raise
                    prefetch_small_shards_to_host_async(sub_out)
                    _pending_tile[0] = (seg_idx, sub_out)
                    return
                jax.block_until_ready(sub_out)
                _secs["direct_dispatch"] = _secs.get("direct_dispatch", 0.0) + time.monotonic() - _t0
                prefetch_small_shards_to_host_async(sub_out)
                try:
                    bank.put(seg_idx, sub_out, outputs)
                except BaseException:
                    if isinstance(sub_out, jax.Array) and not sub_out.is_deleted():
                        sub_out.delete()
                    raise
                del sub_out

            with timing.section("bank.dispatch.direct", announce=True,
                                label="tangential bank direct dispatch"):
                try:
                    run_chi_subtile_2d_axis(
                        psi_mun, psi_nmu, grid_2d,
                        mesh_xy=mesh_xy, ns=ns,
                        on_tile_fn=_on_tile_bank,
                        input_layout=_in_layout,
                    )
                    _drain_pending_tile(commit=True)
                except BaseException:
                    _drain_pending_tile(commit=False)
                    raise
            return None

        acc_box = [_get_chi_direct_resident_zeros_fn(mesh_xy, n_out_g, len(q_ids), int(n))()]
        upd_res = _get_chi_direct_subtile_resident_updater(
            mesh_xy, grid_2d.S_rows, grid_2d.S_cols,
        )
        try:
            def _on_tile_resident(
                _c_idx, _b_idx, psi_left_b, psi_right_c, rw_d, cspec_d,
                *, rs_d, rlo_d, rhi_d, cs_d, clo_d, chi_d, **_kw,
            ):
                sub_out = None
                try:
                    _t0 = time.monotonic()
                    sub_out = sub_kern(
                        t_d, w_d, psi_left_b, psi_right_c, source.enk,
                        tail[0], tail[1], refs_d, poly_d, rw_d, cspec_d,
                    )
                    acc_box[0] = upd_res(
                        acc_box[0], sub_out, rs_d, rlo_d, rhi_d, cs_d, clo_d, chi_d,
                    )
                    jax.block_until_ready(acc_box[0])
                    _secs["direct_dispatch"] = (
                        _secs.get("direct_dispatch", 0.0) + time.monotonic() - _t0
                    )
                finally:
                    if isinstance(sub_out, jax.Array) and not sub_out.is_deleted():
                        sub_out.delete()

            with timing.section("bank.dispatch.direct", announce=True,
                                label="tangential bank direct dispatch"):
                run_chi_subtile_2d_axis(
                    psi_mun, psi_nmu, grid_2d,
                    mesh_xy=mesh_xy, ns=ns,
                    on_tile_fn=_on_tile_resident,
                    input_layout=_in_layout,
                )
            return acc_box[0]
        except BaseException:
            if isinstance(acc_box[0], jax.Array) and not acc_box[0].is_deleted():
                acc_box[0].delete()
            raise

    if bank is not None:
        from common.collectives import device_put_process_local_cached
        rep0 = NamedSharding(mesh_xy, P())
        passes = _passes_ahead(bank.shapes, (weights.shape[1], len(q_ids)), mesh_xy, common, tail,
            lambda p: rs_fn(wfns, meta, mesh_xy=mesh_xy, q_ids=q_ids,
                n_outputs=weights.shape[1], pair_mode="direct", bank_carry=True, ordered=ordered,
                vertex=vertex, band_ranges=rules["band_ranges"], stream_pass=p, node_poly=True))
        for p, (kernel, fixed, shape) in enumerate(passes):
            raw = gz_fn(mesh_xy, shape)
            p_d = device_put_process_local_cached(np.int32(p), rep0)
            raw = execute(kernel, common + tuple(fixed) + tail + (raw, p_d),
                          "direct", runtime_bytes=scratch)
            bank.put(p, raw, outputs)
            del raw
        return None
    kernel, fixed = rs_fn(wfns, meta, mesh_xy=mesh_xy,
        q_ids=q_ids, n_outputs=weights.shape[1], pair_mode="direct", bank_carry=True,
        ordered=ordered, vertex=vertex, band_ranges=rules["band_ranges"], node_poly=True)
    raw = gz_fn(mesh_xy, (weights.shape[1], len(q_ids), n, n))
    return execute(kernel, common + tuple(fixed) + tail + (raw,), "direct", runtime_bytes=scratch)


def _stream_executable(wfns, meta, mesh_xy, support, *, q_ids, n_outputs, ordered, vertex,
                       ahead=False):
    """The group stream at ``n_outputs``, compiled once using abstract ShapeDtypeStructs."""
    import minimax
    rs_fn = _rb_attr("response_stream", response_stream)
    compiled_fn = _rb_attr("_compiled")
    n = meta.mu_basis.n_packed if vertex is None else vertex.n
    kernel, fixed = rs_fn(wfns, meta, mesh_xy=mesh_xy, q_ids=q_ids,
        n_outputs=n_outputs, pair_mode="direct", bank_carry=True, ordered=ordered,
        vertex=vertex, band_ranges=support["band_ranges"], node_poly=True)
    capacity = minimax.RESPONSE_NODE_CAPACITY
    rep1 = NamedSharding(mesh_xy, P(None))
    rep0 = NamedSharding(mesh_xy, P())
    rep2 = NamedSharding(mesh_xy, P(None, None))
    S = jax.ShapeDtypeStruct
    occ_shape = tuple(int(v) for v in fixed[2].shape)
    args = (S((capacity,), jnp.complex128, sharding=rep1),
            S((2, int(n_outputs), capacity), jnp.complex128, sharding=rep0),
            *fixed,
            S(occ_shape, jnp.float64, sharding=rep2),
            S(occ_shape, jnp.float64, sharding=rep2),
            S(np.shape(support["refs"]), jnp.float64, sharding=rep0),
            S((2, 4, capacity), jnp.complex128, sharding=rep0),
            _group_carry(mesh_xy, (n_outputs, len(q_ids), n, n)))
    if ahead:
        return compiled_fn(kernel, args, ahead=True)
    with timing.section('bank.compile.direct', announce=True):
        compiled = compiled_fn(kernel, args)
    if compiled.memory_analysis() is None:
        raise ValueError("GATE response_capacity: compiled memory unavailable")
    return compiled


def _direct_passes(wfns, meta, mesh_xy, q_count):
    """The charge direct stream's row passes, or ``None`` without a raw-parent plan."""
    from .w_isdf import _direct_pass_plan
    import minimax
    parent = wfns.green_parent
    kgrid, ns = (meta.nkx, meta.nky, meta.nkz), int(meta.nspinor)
    if parent is None:
        return None
    return _direct_pass_plan(mesh_xy, kgrid, parent.plan, n_rmu=meta.mu_basis.n_packed, ns=ns,
                             n_band=int(wfns.slices.nb_full), q_count=q_count,
                             n_nodes=minimax.RESPONSE_NODE_CAPACITY)


def stream_segments(wfns, meta, mesh_xy, q_count, vertex, *, subtile_2d=None):
    """The direct stream's segments on the row-pass engine, or ``None`` without the engine."""
    from .subtile_stream import segment_blocks
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if vertex is None:
        n = int(meta.mu_basis.n_packed)
        if subtile_2d is not None:
            segments_2d = []
            for c_idx in range(int(subtile_2d.n_col_slabs)):
                cs = int(subtile_2d.col_starts[c_idx])
                clo, chi_c = (int(v) for v in subtile_2d.col_spans[c_idx])
                for b_idx in range(int(subtile_2d.n_row_slabs)):
                    rs = int(subtile_2d.row_starts[b_idx])
                    rlo, rhi = (int(v) for v in subtile_2d.row_spans[b_idx])
                    rect = (rlo, clo, rs + rlo, cs + clo, rhi - rlo, chi_c - clo)
                    segments_2d.append((int(subtile_2d.S_rows), int(subtile_2d.S_cols), (rect,)))
            return tuple(segments_2d), (n // px, n // py), None
        plan = _direct_passes(wfns, meta, mesh_xy, q_count)
        if plan is None:
            return None
        segments = tuple(segment_blocks(plan, p, n // py)[1:] for p in range(len(plan.passes)))
        return segments, (n // px, n // py), None
    from .w_isdf import photon_segments
    families = vertex.families
    plans = _photon_plans(wfns, meta, mesh_xy, families, q_count)
    segments = tuple(segment_blocks(plans[i], p, 0)[1:] for i, p in photon_segments(plans))
    packed = int(families.packed_layout.packed_extent) // int(families.layout.mesh_side)
    return segments, (packed, packed), _photon_canonical(families, mesh_xy)


def _photon_plans(wfns, meta, mesh_xy, families, q_count):
    """The four-current direct stream's window plans per family pair."""
    import minimax
    from .w_isdf import _photon_pass_plans
    half_plans = tuple(plan.dirac_halves()[0] for plan in families.plans)
    return _photon_pass_plans(mesh_xy, (meta.nkx, meta.nky, meta.nkz), families, half_plans,
                              n_band=int(wfns.slices.nb_full), q_count=int(q_count),
                              n_nodes=minimax.RESPONSE_NODE_CAPACITY)


@lru_cache(maxsize=4)
def _photon_canonical(families, mesh_xy):
    """The packed -> canonical photon order of a ``[n, q, N, N]`` carry (one program)."""
    from .photon_layout import photon_carry_order

    def to_canonical(value):
        return photon_carry_order(value, families, mesh_xy, to_packed=False)
    return jax.jit(to_canonical, out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def _stream_scratch(wfns, meta, mesh_xy, vertex, *, rows=None, cols=None):
    """Run-time scratch of the stream outside its compiled temporaries."""
    from .greens_function_kernel import chi0_kconv_scratch
    kgrid = (meta.nkx, meta.nky, meta.nkz)
    if vertex is not None:
        from .photon_layout import FAMILY_PAIRS, family_channels
        carrier = vertex.families.packed_layout.carrier_extent
        return max(int(chi0_kconv_scratch(
            kgrid=kgrid, n_parent=int(vertex.families.n_parent),
            n_rmu=carrier(family_channels(L)[0]), ns=2, mesh=mesh_xy,
            n_right=carrier(family_channels(R)[0]), q_store=False)) for L, R in FAMILY_PAIRS)
    parent = wfns.green_parent
    if parent is None:
        return 0
    ns = int(meta.nspinor)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    n_rmu_eff = int(meta.mu_basis.n_packed) if rows is None else px * int(rows)
    n_right_eff = None if (rows is None and cols is None) else (
        int(meta.mu_basis.n_packed) if cols is None else py * int(cols)
    )
    return int(chi0_kconv_scratch(kgrid=kgrid, n_parent=int(parent.plan.n_parent),
                                  n_rmu=n_rmu_eff, ns=ns, mesh=mesh_xy,
                                  n_right=n_right_eff))


def _stream_workspace(wfns, meta, mesh_xy, support, *, q_ids, n_outputs, ordered, vertex):
    """(compiled temporaries + run-time scratch of the group stream, its executable)."""
    scratch_fn = _rb_attr("_stream_scratch", _stream_scratch)
    compiled = _stream_executable(wfns, meta, mesh_xy, support, q_ids=q_ids,
                                  n_outputs=n_outputs, ordered=ordered, vertex=vertex)
    return (int(compiled.memory_analysis().temp_size_in_bytes)
            + scratch_fn(wfns, meta, mesh_xy, vertex)), compiled


def sample_q_width(face_bytes, nq, layer, *, room_bytes=None):
    """Parents per q span of a streamed sample's read; ``None`` for one span."""
    width = parent_span(
        nq, layer=layer, parent_bytes=3 * 2 * int(face_bytes), room_bytes=room_bytes,
    )
    return None if width >= int(nq) else width


def _should_defer_line_route(
    *,
    p0: int,
    p1: int,
    carry_per_sample: int,
    room_bytes: int,
    plan_cap: int = 1,
    streamable: bool = True,
) -> bool:
    """Defer pre-``q_width`` ``line_route(len(qids), carry_per_sample)`` whenever ``plan_cap * carry > room``."""
    return bool(
        int(p1) > int(p0)
        and bool(streamable)
        and max(1, int(plan_cap)) * int(carry_per_sample) > int(room_bytes)
    )


#: Flop a device does while one byte goes to the store and back: 15 Tflop/s (A100, complex products)
#: against 8 GB/s to host memory and 0.7 GB/s to the scratch files, each way.
_FLOP_PER_STORED_BYTE = {"host": 2 * 15e12 / 8e9, "file": 2 * 15e12 / 0.7e9}


def sample_pass_costs(*, n_samples, n_q, n_mu, n_parent, n_band, n_nodes):
    """``(one pass over the time nodes, the samples' matrix work, their bytes)`` per matrix element.

    A pass multiplies the wavefunctions at every node for all its samples together, 8 n_parent n_band
    n_nodes flop. Each sample then takes about 60 n_mu flop (Dyson solve, slope, directions) and 32 bytes.
    """
    samples = int(n_samples) * int(n_q)
    return 8. * int(n_parent) * int(n_band) * int(n_nodes), 60. * int(n_mu) * samples, 32. * samples


def passes_beat_store(passes, costs, kind) -> bool:
    """Whether ``passes`` groups of samples on the devices are done before one pass whose samples wait in
    ``kind`` ('host' or 'file') memory."""
    one_pass, _, stored = costs
    return (int(passes) - 1) * one_pass <= stored * _FLOP_PER_STORED_BYTE[kind]


def response_group_size(meta, mesh_xy, *, n_samples, carry_per_sample, stream_workspace,
                        selection=(0, 0), ceiling=None, least=1):
    """Largest sample group whose carry and stream workspace fit, and its room.

    ``ceiling``: device bytes per rank above which a group does not grow past ``least`` samples,
    although the budget has room.
    """
    from common.gpu_utils import device_budget_bytes
    from runtime.aot_memory import agreed_chunk, agreed_chunks
    ledger = meta.tangential_capacity
    neg_ws, *neg_sel, device_room = agreed_chunks(
        -int(stream_workspace),
        *(-int(value) for value in selection),
        int(ledger.room_bytes_per_rank(ledger.live_stages)),
    )
    stream_workspace = -neg_ws
    selection = tuple(-v for v in neg_sel)
    live = int(device_budget_bytes()) - device_room
    fixed = max(int(stream_workspace), int(selection[0]) + int(selection[1]))
    fits = lambda g: (ledger.preview(resident_bytes_per_rank=g * carry_per_sample + int(selection[0]),
        workspace_bytes_per_rank=max(stream_workspace, int(selection[1])),
        concurrent_with=ledger.live_stages)["device_budget_status"] == "PASS"
        and g * carry_per_sample + fixed <= device_room
        and (ceiling is None or g <= int(least) or live + g * carry_per_sample + fixed <= int(ceiling)))
    size = 1
    while size < n_samples and fits(size + 1):
        size += 1
    return agreed_chunk(size), fixed, device_room, live


def response_bank_residence(meta, *, segments, n_samples, carry_per_sample, group_size, host_reserved=0):
    """Where this map's chi bank (value and slope of every sample) lives."""
    from common.collectives import disk_q_spill_policy, tier_pin_policy
    from common.gpu_utils import host_bytes_per_process
    total = int(n_samples) * int(carry_per_sample)
    receipt = dict(bytes_per_rank=total, group_size=int(group_size))
    disk_pol = disk_q_spill_policy()
    tpin = tier_pin_policy()
    if segments is not None:
        if disk_pol == "on":
            receipt["half_host_budget_bytes_per_rank"] = 0
            return "file", dict(receipt, reason="streamed; LORRAX_DISK_Q_SPILL=1 forces per-rank disk tier")
        if tpin == "host":
            hr = max(0, int(host_reserved))
            receipt["half_host_budget_bytes_per_rank"] = max(0, int(host_bytes_per_process() - hr) // 2)
            return "host", dict(receipt, reason="streamed; LORRAX_TIER_PIN=host forces per-rank host tier")
    if int(group_size) >= int(n_samples):
        return "device", dict(receipt, reason="every sample fits one group on the devices")
    if segments is None:
        return "device", dict(receipt, reason="no row-pass engine on this stream; sample groups")
    hr = max(0, int(host_reserved))
    # StreamedBank(kind="host") uses populate=False, so 0% of hr has left MemAvailable yet;
    # subtract hr before halving to cap combined host bank + chi bank below host budget.
    host_cap = max(0, int(host_bytes_per_process() - hr) // 2)
    if jax.default_backend() == "cpu":
        from lxkit import memory as _lx_memory
        from runtime.aot_memory import agreed_chunk
        _cpu_room = int(agreed_chunk(int(_lx_memory.room(bucketed=False))))
        host_cap = min(host_cap, max(0, int(_cpu_room - hr) // 2))
    receipt["half_host_budget_bytes_per_rank"] = host_cap
    if total <= receipt["half_host_budget_bytes_per_rank"]:
        return "host", dict(receipt, reason="streamed; fits half the host budget")
    return "file", dict(receipt, reason="streamed; exceeds half the host budget")


def _sample_members(members, line_span, committed):
    """One dense-first consumption order, retaining each raw carry's row index."""
    p0, p1 = line_span
    order = sorted(enumerate(members), key=lambda member: p0 <= member[1] < p1)
    return order, [(row, sample) for row, sample in order if not committed(sample)]
