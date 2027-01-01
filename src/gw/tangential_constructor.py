"""Tangential Hermite/Ritz construction of the physical tangential W.

The physical convention is W(s) = b (s - Lambda)^-1 b.H, s = z_Ry**2;
S_m = 2 M_(2m+1).  Thus b has units Ry**(3/2), Lambda Ry**2, and
M1/M3 are physical moments in Ry**3/Ry**5, never bare chi coefficients.

Sample matrices are consumed in bounded batches.  Only narrow direction,
output and derivative-action panels survive to the pencil assembly.  Dense
products and eigensolves are supplied by the resolved distrib_la operations;
there is no local vendor or alternative eigensolver in this physics owner.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache, partial
from pathlib import Path
import time
import weakref

import jax
from common import timing
from common.log import get_logger
from gw.tangential_capacity import ConstructorCapacity
from gw.tangential_directions import (_round_kernels, _sample_point, line_panel_states, one_round_extent, port_extent,
                                       select_round_states, infinity_directions)
from gw.tangential_reduction import ORIENTATION_PAIR_REFUSAL

log = get_logger(__name__)


_FACE_AHEAD_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def clear_face_compile_ahead_cache() -> None:
    """Clear deduplicated face compile-ahead futures (test/stage cleanup)."""
    _FACE_AHEAD_CACHE.clear()


def _face_compile_ahead_once(program, *args):
    """Idempotent tree-aware ``compile_ahead`` for face-layout jitted/direct programs."""
    from common.jax_compile_cache import compile_ahead

    jitted = getattr(program, "_jitted", program)
    if not callable(getattr(jitted, "lower", None)):
        return None
    leaves, treedef = jax.tree.flatten(args)
    sig = (
        treedef,
        tuple(
            (tuple(int(d) for d in a.shape), str(a.dtype), getattr(a, "sharding", None))
            if (hasattr(a, "shape") and hasattr(a, "dtype")) else (type(a), a)
            for a in leaves
        ),
    )
    try:
        hash(sig)
        per_prog = _FACE_AHEAD_CACHE.get(jitted)
    except TypeError:
        return compile_ahead(jitted, *args)
    if per_prog is not None:
        fut = per_prog.get(sig)
        if fut is not None and not (fut.done() and fut.exception() is not None):
            return fut
    fut = compile_ahead(jitted, *args)
    try:
        _FACE_AHEAD_CACHE.setdefault(jitted, {})[sig] = fut
    except TypeError:
        pass
    return fut


def _precompile_face_constructor_entry_ahead(
    mesh,
    *,
    n: int,
    logical_n: int,
    n_batch: int,
    n_dense_fit: int,
    recipe,
    eigh_plan=None,
    room_bytes=None,
):
    """Overlap Round-0 face subspace-selection XLA compiles with ``chi0`` / HDF5 opens.

    Mirrors :func:`gw.tangential_directions.leading_response_directions`'s exact
    ``is_face_stack`` routing gates (``_subspace_face_bucket`` and ``_sr_parallel``)
    so it precompiles ``_leading_subspace_face_kernel`` ONLY when the live call will
    actually execute it (zero speculative unused compiles).
    """
    import distrib_la
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.tangential_directions import (
        _SUBSPACE_FACE_BATCH_MIN_N,
        _leading_subspace_face_kernel,
        _subspace_face_bucket,
    )

    n_i, log_n_i = int(n), int(logical_n)
    nb_i, nd_i = int(n_batch), int(n_dense_fit)
    if n_i < 1 or log_n_i < 1 or nb_i < 1:
        return []
    tol = float(recipe["multiplet_relative_tolerance"])
    rcond = float(n_i * np.finfo(np.float64).eps)
    eff_room = getattr(eigh_plan, "budget_bytes", None) if room_bytes is None else room_bytes
    S = jax.ShapeDtypeStruct
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    mat_abs = S((1, n_i, n_i), jnp.complex128, sharding=face_sh)
    herm_abs = S((), jnp.float64, sharding=rep_sh)

    targets = [(min(log_n_i, max(1, int(recipe["infinity_width"]))), nb_i)]
    if nd_i > 0:
        targets.append((min(log_n_i, max(1, int(recipe["imaginary_width"]))), nb_i * nd_i))

    futs = []
    for max_w, n_flat in targets:
        bucket = _subspace_face_bucket(mesh, n_i, max_w, room_bytes=eff_room, itemsize=16)
        if bucket is None:
            continue
        if n_flat >= 2 and n_i < _SUBSPACE_FACE_BATCH_MIN_N:
            if eigh_plan is None:
                continue
            if (
                (getattr(eigh_plan, "budget_bytes", None) is not None
                 or getattr(eigh_plan, "batched_route", None) == distrib_la.ROUTE_BATCH_RESHARD)
                and callable(getattr(eigh_plan, "stack_route", None))
            ):
                try:
                    sr = eigh_plan.stack_route((n_flat, n_i, n_i), jnp.complex128, traced=False)
                except (AttributeError, TypeError, ValueError):
                    sr = None
                if (
                    sr is not None
                    and sr.route == distrib_la.ROUTE_BATCH_RESHARD
                    and int(sr.rounds) < n_flat
                ):
                    continue
        cert_w, ell = bucket
        kernel = _leading_subspace_face_kernel(mesh, n_i, cert_w, ell, rcond, tol, "complex128")
        fut = _face_compile_ahead_once(kernel, mat_abs, herm_abs)
        if fut is not None:
            futs.append(fut)
    return futs


def _precompile_face_reduce_ahead(
    mesh,
    *,
    width_r: int,
    stage: int,
    n: int,
    widths,
    infinity_width: int,
    n_infinity_panels: int,
    tables,
    ordered: bool,
    odd_moments: bool,
    keep_budget,
    carrier=None,
    density_gram=False,
    real_paired: bool = False,
):
    """Overlap the face reduction's Stage-1 and ``pack_panels`` compiles with ``staged_eigh``."""
    import math
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.tangential_execution import _even_stage_programs, _hermitian_stack, _stage_programs
    from gw.tangential_pencil import gram_tiles_program
    from gw.tangential_local import (
        _pack_face_bucket_width,
        _pack_finish,
        _pack_place,
        _pack_start,
        _slab_rows,
    )

    width_r_i = int(width_r)
    w_eff = min(width_r_i, max(1, int(stage)))
    n_i = int(n)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    p_side = math.lcm(px, py)
    F = int(tables["order"].shape[-1])
    side = int(tables["active"].shape[-1])
    if w_eff < 1 or n_i < 1 or F < 1 or side < 1:
        return []

    S = jax.ShapeDtypeStruct
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    slab_sh = NamedSharding(mesh, P(None, ("x", "y")))
    kb = None if keep_budget is None else int(keep_budget)
    carr = None if carrier is None else int(carrier)
    use_real_paired = (
        bool(real_paired)
        and (not ordered)
        and (side >= _COMPACT_EVEN_MIN_SIDE)
        and (F % (2 * p_side) == 0)
    )
    panel_dtype = jnp.float64 if use_real_paired else jnp.complex128
    dtype_name = "float64" if use_real_paired else "complex128"
    pairs = 1 if use_real_paired else 2
    futs = []

    # Stage 1 first (the heaviest executable): the ordered or materialized stage program, or the
    # division program of ``face_even_members``, whose products are small panel kernels.
    if not ordered and side >= _COMPACT_EVEN_MIN_SIDE:
        table = lambda dt: S((w_eff, F), dt)
        nodes = (table(jnp.float64), table(jnp.float64), table(jnp.bool_)) if use_real_paired else (
            table(jnp.complex128),)
        tile = S((w_eff, side, side), panel_dtype, sharding=face_sh)
        s1_prog = gram_tiles_program(mesh, F, use_real_paired, bool(density_gram))
        s1_args = (tile, tile, (S((w_eff, F), jnp.float64, sharding=NamedSharding(mesh, P())),)
                   if density_gram else (), nodes, nodes)
    else:
        if ordered:
            (stage1, _, _, _), _ = _stage_programs(
                mesh, True, bool(odd_moments), kb, False, None, carr,
                density_gram=density_gram,
            )
        else:
            stage1, _, _ = _even_stage_programs(mesh, kb, carr, density_gram=density_gram)
        qod_abs = S((w_eff, n_i, F), panel_dtype, sharding=face_sh)
        n_inf = int(n_infinity_panels) if (odd_moments or not ordered) else 0
        inf_abs = tuple(
            S((w_eff, n_i, int(infinity_width)), panel_dtype, sharding=face_sh)
            for _ in range(n_inf)
        )
        s1_args = (S((w_eff, F), jnp.complex128), S((w_eff, side), jnp.bool_), qod_abs, qod_abs, qod_abs, inf_abs)
        s1_prog = stage1.checked(*s1_args)
    if hasattr(s1_prog, "lower"):
        fut = _face_compile_ahead_once(s1_prog, *s1_args)
        if fut is not None:
            futs.append(fut)

    # Overlap pack_panels (layout='face') micro-programs for the exact bucketed widths.
    eff_widths = [int(w) for w in widths]
    if use_real_paired and isinstance(tables, dict) and "nodes" in tables:
        nodes = tables["nodes"]
        if len(nodes) == len(eff_widths):
            paired_w, real_w = [], []
            idx_w = 0
            while idx_w < len(eff_widths):
                s0 = complex(nodes[idx_w])
                if abs(s0.imag) > 0.0 and idx_w + 1 < len(eff_widths):
                    paired_w.append(2 * eff_widths[idx_w])
                    idx_w += 2
                else:
                    real_w.append(eff_widths[idx_w])
                    idx_w += 1
            eff_widths = paired_w + real_w
    shapes = ((n_i, dtype_name),) * 3
    key = (mesh, "face", w_eff, F, shapes)
    fut = _face_compile_ahead_once(_pack_start(*key))
    if fut is not None:
        futs.append(fut)
    slab_cols = int(mesh.size) * _slab_rows(mesh, n_i) * pairs
    accs_abs = (S((w_eff * F, slab_cols), jnp.float64, sharding=slab_sh),) * 3
    bucket_widths = [_pack_face_bucket_width(int(w), py) for w in eff_widths]
    for bw in dict.fromkeys(bucket_widths):
        panels_abs = (S((w_eff, n_i, bw), panel_dtype, sharding=face_sh),) * 3
        dest_abs = S((w_eff, bw), jnp.int32)
        fut = _face_compile_ahead_once(_pack_place(*key, bw), accs_abs, panels_abs, dest_abs)
        if fut is not None:
            futs.append(fut)
    fut = _face_compile_ahead_once(_pack_finish(*key), accs_abs)
    if fut is not None:
        futs.append(fut)

    if not ordered and side < _COMPACT_EVEN_MIN_SIDE:
        fut = _face_compile_ahead_once(
            _hermitian_stack(mesh),
            S((width_r_i, side, side), panel_dtype, sharding=face_sh),
        )
        if fut is not None:
            futs.append(fut)
    return futs


def _precompile_even_stage3_ahead(stage3, stage, *, mesh, nq: int, width: int):
    """Overlap Stage-3 (``even_output_stage``) XLA compile with ``eigh_ritz``."""
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    if not isinstance(stage, dict) or "t" not in stage:
        return None
    w_eff = min(int(nq), max(1, int(width)))
    r_t = int(stage["t"].shape[-1])
    S = jax.ShapeDtypeStruct
    stage_abs = jax.tree.map(
        lambda x: (
            S(x.shape, x.dtype, sharding=getattr(x, "sharding", None))
            if getattr(x, "ndim", 0) == 0
            else S((w_eff, *x.shape[1:]), x.dtype, sharding=getattr(x, "sharding", None))
        ),
        stage,
    )
    poles_abs = S((w_eff, r_t), jnp.float64, sharding=NamedSharding(mesh, P()))
    rot_abs = S((w_eff, r_t, r_t), stage["t"].dtype, sharding=NamedSharding(mesh, P(None, "x", "y")))
    s3_args = (stage_abs, poles_abs, rot_abs)
    s3_prog = stage3.checked(*s3_args)
    if not hasattr(s3_prog, "lower"):
        return None
    return _face_compile_ahead_once(s3_prog, *s3_args)


def _precompile_face_checks_ahead(
    round_model,
    round_signed,
    *,
    n: int,
    mesh_xy,
    ordered: bool,
    lean_checks: bool,
):
    """Overlap lean ``face_passivity_program`` XLA compile with ``gates`` and Coulomb ``V^{-1/2}``."""
    if not lean_checks:
        return None
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.tangential_execution import face_passivity_program

    check_model = round_signed if (ordered and round_signed) else round_model
    S = jax.ShapeDtypeStruct
    check_model_1 = jax.tree.map(
        lambda a: (
            S((1, *a.shape[1:]), a.dtype, sharding=getattr(a, "sharding", None))
            if getattr(a, "ndim", 0) >= 1
            else S(a.shape, a.dtype, sharding=getattr(a, "sharding", None))
        ),
        check_model,
    )
    inv_sqrt_1 = S((1, int(n), int(n)), jnp.complex128, sharding=NamedSharding(mesh_xy, P(None, "x", "y")))
    eta_abs = S((), jnp.float64, sharding=NamedSharding(mesh_xy, P()))
    prog = face_passivity_program(mesh_xy, bool(ordered))
    return _face_compile_ahead_once(prog, check_model_1, inv_sqrt_1, eta_abs)


@lru_cache(maxsize=16)
def _expand_sample_axis_program(sharding):
    """Cached ``a[:, None]`` adding a unit sample axis without eager ops."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    out_sh = (
        NamedSharding(sharding.mesh, P(sharding.spec[0], None, *sharding.spec[1:]))
        if isinstance(sharding, NamedSharding) and len(sharding.spec) >= 1
        else None
    )

    def expand_sample_axis(a):
        return a[:, None]

    if out_sh is None:
        return jax.jit(expand_sample_axis)
    return jax.jit(expand_sample_axis, out_shardings=out_sh)


@lru_cache(maxsize=32)
def _round_pole_rows_program(mesh_xy, real: int, width: int, slots: tuple[int, ...]):
    """Cached single-round pole/count row extraction for round-by-round model writes."""
    from gw.tangential_local import store_pole_rows
    return store_pole_rows(mesh_xy, ((int(real), int(width)),), int(width), tuple(int(s) for s in slots))


def _contiguous_q_spans(ids, real: int):
    """Canonical contiguous ``(q0, q1, slot_tuple)`` spans for one constructor round."""
    ordered_slots = sorted(range(int(real)), key=lambda slot: int(ids[slot]))
    spans: list[list[int]] = []
    for slot in ordered_slots:
        if not spans or int(ids[slot]) != int(ids[spans[-1][-1]]) + 1:
            spans.append([slot])
        else:
            spans[-1].append(slot)
    return tuple((int(ids[s[0]]), int(ids[s[-1]]) + 1, tuple(s)) for s in spans)


def _round_face_factor(mesh_xy, factor, real: int, width: int, *, is_face_layout: bool):
    """Project one round's factor tensor onto canonical face rows ``[0..real)`` of column width ``width``."""
    from gw.tangential_local import batch_to_face, face_rows
    if is_face_layout:
        return face_rows(mesh_xy, tuple(range(int(real))), int(width))(factor)
    return batch_to_face(mesh_xy, real=int(real), width=int(width))(factor)


def _require_all_parents_placed(placed, nq: int, *, gate: str = "tangential_rounds") -> None:
    if sorted(placed) != list(range(int(nq))):
        raise ValueError(
            f"GATE {gate}: got: parents {sorted(placed)}; "
            f"want: each of {int(nq)} parents once; why: one canonical store"
        )


def _check_round_stationarity(
    round_idx: int,
    *,
    stream_to_file: bool,
    retained_live: int,
    factors_len: int,
    priced_bytes: int | None = None,
    shape_key=None,
    state: dict | None = None,
) -> None:
    """Verify O(1)-round GPU stationarity when ``stream_to_file=True``.

    Raises in strict memory mode (``lxkit.memory.STRICT`` or ``LORRAX_STRICT_MEMORY=1``)
    and emits a single-shot ``RuntimeWarning`` in production if per-round retained bytes
    become nonzero or stationary priced bytes grow across identical-shape rounds.
    """
    if not stream_to_file:
        return
    import os
    import warnings
    from lxkit import memory as _lx_mem

    strict = bool(_lx_mem.STRICT) or os.environ.get("LORRAX_STRICT_MEMORY", "") == "1"
    problems = []
    if int(retained_live) != 0 or int(factors_len) != 0:
        problems.append(
            f"round {int(round_idx)}: stream_to_file=True requires retained_live == 0 and "
            f"len(factors) == 0, got retained_live={int(retained_live)} B, len(factors)={int(factors_len)}"
        )
    if priced_bytes is not None and state is not None:
        base_map = state.setdefault("priced_by_shape", {})
        base = base_map.get(shape_key)
        if base is None:
            base_map[shape_key] = int(priced_bytes)
        elif int(priced_bytes) > int(base) + 1024:
            problems.append(
                f"round {int(round_idx)}: priced bytes grew {int(base)} -> {int(priced_bytes)} B "
                f"at identical shape {shape_key!r}"
            )
    if not problems:
        return
    msg = "GATE tangential_round_stationarity: " + "; ".join(problems)
    if strict:
        raise RuntimeError(msg)
    if state is None or not state.get("warned", False):
        if state is not None:
            state["warned"] = True
        warnings.warn(msg, RuntimeWarning, stacklevel=2)


def _slice_face_rows_host(public_full, span_slots, mesh_xy):
    """Slice leading unsharded parent rows of a 4D ``P(None,'x',None,'y')`` factor without compiling tail XLA."""
    import numpy as np
    from common.collectives import put_local_device_shards
    from file_io.slab_io import detach_host_array
    del mesh_xy
    idx = np.asarray(span_slots, dtype=np.int64)
    out_shape = (int(idx.size),) + tuple(int(d) for d in public_full.shape[1:])
    local_shards = [
        (shard.device, np.ascontiguousarray(detach_host_array(shard.data)[idx]))
        for shard in public_full.addressable_shards
    ]
    return put_local_device_shards(out_shape, public_full.sharding, local_shards)


def constructor_route(meta, config, recipe, *, mesh_xy, ledger, upstream, ordered,
                      odd_moments, nq, header=None, stream_outputs: bool = False):
    """Resolve local or whole-mesh parent execution for one map's bank.

    The single admission the constructor applies before its first bank read,
    also consulted by the map owner before the bank exists (bank residence).
    Returns ``(execution, receipt, column_extent, selection_faces,
    moment_fields)``; ``upstream`` names the accepted live reservations.
    The selection holds the dense fitted samples (W, dW/ds), the moments and
    every line sample's stored panels (``selection_face_count``).
    """
    from gw.tangential_execution import constructor_execution, line_panel_count, selection_face_count
    from file_io.tangential_store import line_panel_geometry

    column_extent = port_extent(mesh_xy)
    moment_fields = ("M0", "M1", "M2", "M3") if odd_moments else ("M1", "M3")
    families, states = line_panel_geometry(meta, ordered=ordered)
    faces = selection_face_count(recipe, n=int(meta.n_rmu_padded), logical_n=int(meta.n_rmu),
        states=states, rows=int(meta.n_rmu_padded), dense_fields=2, moment_fields=len(moment_fields),
        column_extent=column_extent)
    line_panel_counts, line_panel_span = None, None
    if isinstance(header, dict) and isinstance(header.get("line_panels"), dict):
        panels = header["line_panels"]
        if isinstance(panels.get("counts"), dict) and "charge" in panels["counts"]:
            line_panel_counts = panels["counts"]["charge"]
            line_panel_span = tuple(int(v) for v in panels["sample_span"])
    execution, receipt = constructor_execution(
        meta, None, recipe,
        mesh=mesh_xy, ledger=ledger, upstream=upstream, ordered=ordered,
        odd_moments=odd_moments, selection_faces=faces,
        sample_batch=len(recipe["fit_ids"]) - line_panel_count(recipe), parent_count=int(nq),
        column_extent=column_extent,
        ritz_budget=recipe.get("pole_budget") if ordered else None,
        line_panel_counts=line_panel_counts, line_panel_span=line_panel_span,
        stream_outputs=bool(stream_outputs))
    return execution, receipt, column_extent, faces, moment_fields


@contextmanager
def _restored_ledger_room(ledger, live_bytes: int):
    """Temporarily restore already-counted ``live_bytes`` into ``ledger.room_bytes``
    when reserving/pricing stages that charge those live arrays explicitly.

    Leaves ``None`` or exhausted (``<= 0``) rooms untouched so an already-exhausted
    allocator is never artificially raised above zero.
    """
    saved_room = ledger.room_bytes
    if saved_room is not None and saved_room > 0:
        cap = max(0, ledger.device_budget_bytes_per_rank - ledger.baseline_bytes_per_rank)
        ledger.room_bytes = min(cap, saved_room + int(live_bytes))
    try:
        yield
    finally:
        ledger.room_bytes = saved_room


#: Minimum pencil side at which post-``eigh_gram`` Ritz compaction pays for its one-time Stage-2/3 compile.
_COMPACT_EVEN_MIN_SIDE = 1024


def _dense_round_extent_estimate(
    round_roles,
    round_counts,
    widths,
    *,
    half_states: int,
    real: int,
    line_lo: int,
    line_hi: int,
    column_extent,
    execution: str,
    line_headroom: float = 0.25,
) -> int:
    """Upper-bound finite dense-support width for Round-0 multi-round pre-sizing.

    Fixed-width imaginary supports keep their recipe carrier ``widths[a]`` (their
    actual selected count matches ``imaginary_width``). Dynamically cut dense
    supports — on-imaginary-axis ``line`` supports (e.g. ``line:0``, whose cap
    ``ceil(N/16)`` can be 10-20x wider than its actual rank) and ordered conjugate
    partners on ``face`` — use their actual selected width (with ``line_headroom``
    on ``line`` supports, capped at ``widths[a]``) so later rounds absorb modest
    q-variation without rung step-up recompiles or hundreds of dead pencil columns.
    """
    import math

    dense_indices = [
        a for a in range(int(half_states))
        if not (int(line_lo) <= int(round_roles[0][a]["sample_id"]) < int(line_hi))
    ]
    total = 0
    for a in dense_indices:
        rec = round_roles[0][a]
        kind = str(rec.get("role", "")).split(":", 1)[0]
        is_conj = bool(rec.get("conjugate", False))
        cap_w = int(widths[a])
        if kind == "line":
            max_cnt = max(int(round_counts[s, a]) for s in range(int(real)))
            actual_w = max(int(column_extent(int(round_counts[s, a]))) for s in range(int(real)))
            padded_cnt = max(1, int(math.ceil(max_cnt * (1.0 + float(line_headroom)))))
            total += min(cap_w, max(actual_w, int(column_extent(padded_cnt))))
        elif execution != "local" and is_conj:
            total += max(int(column_extent(int(round_counts[s, a]))) for s in range(int(real)))
        else:
            total += cap_w
    return int(total)


def _even_max_kept_upper_bound(gamma, *, cut: float, keep_budget: int | None) -> int:
    """Safe cross-rank-agreed host upper bound on retained Gram columns from ``gamma`` [b, R].

    Closing downward over edge multiplets (``_close_gram_keep`` / ``_within_budget``)
    only lowers the kept count below the raw suffix extent, so taking the earliest
    kept suffix index (with a 1e-12 relative margin below ``cut``), capped by
    ``keep_budget``, and agreeing via cross-process ``max`` is a strict SPMD-safe
    upper bound evaluated in < 0.1 ms with zero XLA compiles.
    """
    import numpy as np
    from common import collectives

    g = np.asarray(jax.device_get(gamma), dtype=np.float64)
    if g.ndim != 2 or g.shape[0] == 0 or g.shape[1] == 0:
        max_raw = 1
    elif not bool(np.all(np.isfinite(g))):
        max_raw = int(g.shape[1])
    else:
        side = int(g.shape[1])
        largest = g[:, -1]
        thresh = float(cut) * (1.0 - 1.0e-12) * largest[:, None]
        raw = (g > thresh) & (largest[:, None] > 0.0)
        has_any = raw.any(axis=-1)
        first_true = np.argmax(raw, axis=-1)
        suffix_extent = np.where(has_any, side - first_true, 0)
        max_raw = int(suffix_extent.max())
        if keep_budget is not None:
            max_raw = min(max_raw, int(keep_budget))
        max_raw = max(1, max_raw)
    if collectives.process_count() > 1:
        max_raw = int(np.max(np.asarray(
            collectives.all_gather_processes(np.asarray(max_raw, dtype=np.int64))
        )))
    return max(1, max_raw)


@lru_cache(maxsize=8)
def _face_real_nd_program(mesh, ndim: int, check_only: bool):
    """Cached ``shard_map`` for ``ndim``-D ``P(..., 'x', 'y')`` real extraction or ``(max|Im|, max|a|)``."""
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    spec = P(*((None,) * (int(ndim) - 2)), "x", "y")
    if check_only:
        def _norms(a):
            return jax.lax.pmax(
                jnp.stack([jnp.max(jnp.abs(a.imag)), jnp.max(jnp.abs(a))]),
                ("x", "y"),
            )
        return jax.jit(
            shard_map(_norms, mesh=mesh, in_specs=spec, out_specs=P(), check_vma=False),
            out_shardings=NamedSharding(mesh, P()),
        )
    return jax.jit(
        shard_map(
            lambda a: jnp.real(a).astype(jnp.float64),
            mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False,
        ),
        out_shardings=NamedSharding(mesh, spec),
    )


def _to_real_face(a, mesh_xy):
    """Extract float64 real part of a 3D/4D ``P(..., 'x', 'y')`` face array."""
    if int(a.ndim) == 3:
        from gw.band_tail_algebra import in_field
        return in_field(a, mesh_xy, real=True)
    return _face_real_nd_program(mesh_xy, int(a.ndim), False)(a)


def _is_real_face_array(a, *, mesh_xy=None, tol: float = 1e-12) -> bool:
    """True when ``a`` is finite and has imaginary part ``<= tol * max|a|``."""
    import jax.numpy as jnp
    import numpy as np
    if not jnp.iscomplexobj(a):
        return True
    if mesh_xy is not None and int(a.ndim) == 3:
        from gw.band_tail_algebra import real_matrices
        return bool(real_matrices(a, mesh_xy, float(tol)).all())
    if mesh_xy is not None:
        im_f, mag_f = map(float, jax.device_get(_face_real_nd_program(mesh_xy, int(a.ndim), True)(a)))
    else:
        im_f, mag_f = map(float, jax.device_get((jnp.max(jnp.abs(jnp.imag(a))), jnp.max(jnp.abs(a)))))
    return bool(np.isfinite(im_f) and np.isfinite(mag_f) and im_f <= float(tol) * max(mag_f, 1.0e-30))


def prepare_real_paired_face_round(
    states,
    infinity,
    counts,
    widths,
    infinity_counts,
    infinity_width,
    *,
    mesh,
    column_extent,
    min_extent: int | None = 0,
    consume: bool = False,
):
    """Convert TRS-even TRIM complex round panels into strictly ``float64`` real-paired face tables.

    Complex conjugate pairs ``[(s, Q, O, D), (conj(s), conj(Q), conj(O), conj(D))]`` become
    single interleaved ``float64`` states of width ``2 * w`` with adjacent ``(sqrt(2) Re, sqrt(2) Im)``
    columns placed FIRST (starting at index 0), followed by real-axis ``float64`` states.
    The finite extent is aligned to a multiple of ``2 * lcm(px, py)`` so every ``2x2`` micro-pair
    remains strictly rank-local on the 2D face. The second state of a pair is read for its node only;
    ``consume`` deletes each complex panel once its real pair is formed.
    """
    import math
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.band_tail_algebra import in_field
    from gw.tangential_pencil import pair_real_state_blocks

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    p_side = math.lcm(int(mesh.shape["x"]), int(mesh.shape["y"]))
    counts_np = np.asarray(counts, dtype=np.int64)
    ranks = int(counts_np.shape[0])
    to_real3 = lambda a: in_field(a, mesh, real=True)

    blocks = pair_real_state_blocks(
        states, matrix_sharding=face_sh, counts=counts_np, widths=widths, to_real=to_real3, consume=consume,
    )
    ordered_entries = []
    for orig_idx, sig_a, omg_a, is_p, st_r, _, w_r in blocks:
        mult = 2 if is_p else 1
        c_base = counts_np[:, orig_idx]
        c_arr = mult * c_base
        carr_arr = np.asarray([mult * int(column_extent(int(c))) for c in c_base], dtype=np.int64)
        ordered_entries.append((sig_a, omg_a, is_p, st_r, w_r, c_arr, carr_arr))
    states_r = [e[3] for e in ordered_entries]
    widths_r = [e[4] for e in ordered_entries]
    offsets = np.concatenate(([0], np.cumsum(widths_r))).astype(np.int64)
    capacity = int(offsets[-1])
    carriers = np.column_stack([e[6] for e in ordered_entries]) if ordered_entries else np.zeros((ranks, 0), np.int64)
    selected = int(carriers.sum(axis=1).max()) if carriers.size else 0
    grain = max(2 * p_side, int(column_extent(1)))
    if grain % (2 * p_side):
        grain = math.lcm(grain, 2 * p_side)
    min_ext = None if (min_extent is None or int(min_extent) <= 0) else int(min_extent)
    if min_ext is not None and min_ext >= selected and min_ext % grain == 0:
        extent = min_ext
    else:
        req = selected if min_ext is None else max(selected, min_ext)
        if req <= 0:
            extent = grain
        else:
            base = max(req, int(column_extent(req)))
            if min_ext is None or min_ext <= capacity:
                # Match round_tables' capacity clamp without ever dropping below req.
                extent = max(req, min(capacity, base))
            else:
                # Preserve grow-only min_extent > capacity without clamping down.
                extent = req
            extent = -(-extent // grain) * grain

    order = np.full((ranks, extent), int(offsets[-1]), dtype=np.int32)
    sigma = np.zeros((ranks, extent), dtype=np.float64)
    omega = np.zeros((ranks, extent), dtype=np.float64)
    pair = np.zeros((ranks, extent), dtype=bool)
    live = np.zeros((ranks, extent), dtype=bool)
    points_cpx = np.zeros((ranks, extent), dtype=np.complex128)

    for r in range(ranks):
        at = 0
        for a, (sig_a, omg_a, is_p, _, _, c_arr, carr_arr) in enumerate(ordered_entries):
            c_carr = int(carr_arr[r])
            c_live = int(c_arr[r])
            order[r, at:at + c_carr] = int(offsets[a]) + np.arange(c_carr, dtype=np.int32)
            sigma[r, at:at + c_carr] = float(sig_a)
            omega[r, at:at + c_carr] = float(omg_a)
            pair[r, at:at + c_carr] = bool(is_p)
            live[r, at:at + c_live] = True
            if is_p:
                signs = np.tile(np.array([1.0, -1.0], dtype=np.float64), c_carr // 2)
                points_cpx[r, at:at + c_carr] = float(sig_a) + 1j * (float(omg_a) * signs)
            else:
                points_cpx[r, at:at + c_carr] = float(sig_a)
            at += c_carr

    tail = np.arange(int(infinity_width))[None, :] < np.asarray(infinity_counts, dtype=np.int64)[:, None]
    active = np.concatenate((live, tail), axis=1)
    finite_own = carriers.sum(axis=1) if carriers.size else np.zeros((ranks,), dtype=np.int64)
    inf_own = np.asarray([int(column_extent(int(c))) for c in infinity_counts], dtype=np.int64)
    infinity_r = tuple(to_real3(a) for a in infinity)
    tables_r = dict(
        order=order,
        points=points_cpx,
        sigma=sigma,
        omega=omega,
        pair=pair,
        active=active,
        own=finite_own + inf_own,
        extents=np.column_stack((finite_own, inf_own)),
        extent=int(extent),
        blocks=1,
        column_extent=column_extent,
    )
    return states_r, infinity_r, tables_r


@lru_cache(maxsize=8)
def _conjugate_program(sharding):
    import jax.numpy as jnp
    return jax.jit(jnp.conj, out_shardings=sharding)


def _complex_states(states, mesh_xy):
    """A real round's states for the complex reduction: c128 panels, and for the second state of a line
    pair, which holds its first state's panels (``_select_face_round``), their conjugates."""
    from gw.band_tail_algebra import in_field
    out = []
    for i, (s, *panels) in enumerate(states):
        if i and panels[0] is states[i - 1][1]:
            out.append((s, *(_conjugate_program(a.sharding)(a) for a in panels)))
        else:
            out.append((s, *(in_field(a, mesh_xy, real=False) for a in panels)))
    return out


class _NotReal(Exception):
    """A round taken for real holds a complex sample or a line pair that is not conjugate."""


def _round_conj_q_mask(ids, real, *, default_mask, by_sample, sid):
    raw = by_sample.get(str(int(sid)), default_mask) if by_sample else default_mask
    if raw is None:
        return None
    import numpy as np
    return np.asarray([bool(raw[q]) and i < real for i, q in enumerate(ids)], dtype=bool)


def _select_face_round(bank_rounds, ids, *, phase, real, real_trim, meta, header, recipe, mesh_xy,
                       partition_spec, eigh_plan, column_extent, logical_n, conjugate_direction, conj_q_mask,
                       conj_q_mask_by_sample=None):
    """States, retained counts and roles of one even face round, one support at a time.

    Each support is read, reduced to its narrow panels and released before the next is read: the
    dense samples W and dW/ds are n x n and there is no moment at which two supports' are needed.
    The result is ``select_round_states``' (states in fit order). With ``real_trim`` a dense sample
    is taken to real arithmetic as soon as it is read, and a line pair keeps the panels of its first
    state only: the second is their conjugate (``certify_trim_line_pair``) and stands for its node.
    Raises :class:`_NotReal` where that does not hold; the caller selects again without it.
    """
    import numpy as np
    from file_io.tangential_store import read_line_panels, read_round_samples
    from gw.tangential_directions import _role_entries, _roles, certify_trim_line_pair
    line_lo, line_hi = (int(v) for v in header["line_panels"]["sample_span"])
    entries, slots = _role_entries(recipe), len(ids)
    where = dict(meta=meta, header=header, q_ids=ids, partition_spec=partition_spec)
    states, counts, roles = [], [], [[] for _ in range(slots)]

    def dense_field(sid, name):
        with bank_rounds.phase() as io:
            a = read_round_samples(io, sample_ids=[sid], fields=(name,), **where)[0][name]
        if real_trim and not _is_real_face_array(a, mesh_xy=mesh_xy):
            raise _NotReal(f"{name} of sample {sid}")
        return _to_real_face(a, mesh_xy) if real_trim else a

    def line_part(sid):
        with phase("sample_batch_read"), bank_rounds.phase() as io:
            panels, kept = read_line_panels(io, family="charge", sample=sid, **where)
        _by_sample = (
            conj_q_mask_by_sample
            if conj_q_mask_by_sample is not None
            else header["line_panels"].get("conj_q_mask_by_sample")
        )
        _sid_mask = (
            _round_conj_q_mask(ids, real, default_mask=None, by_sample=_by_sample, sid=sid)
            if (_by_sample and str(int(sid)) in _by_sample)
            else conj_q_mask
        )
        with phase("direction_selection"):
            pair, _, kept = line_panel_states(
                panels, np.where(np.arange(slots) < real, kept, 0), recipe, sid=sid, ordered=False,
                mesh_xy=mesh_xy, conjugate_direction=conjugate_direction, conj_q_mask=_sid_mask)
            if real_trim:
                if not certify_trim_line_pair(pair[0], pair[1], mesh_xy=mesh_xy)[0]:
                    raise _NotReal(f"line sample {sid}")
                pair = [pair[0], (pair[1][0], *pair[0][1:])]
        records = [(sid, label, i == 1) for s, label in entries if s == sid for i in range(len(pair))]
        widths = [kept] * len(records)
        return (pair * (len(records) // len(pair)), np.asarray(widths, dtype=np.int64).T,
                _roles(records, widths, slots, column_extent))

    def dense_part(sid):
        with phase("sample_batch_read"):
            sample = {name: dense_field(sid, name) for name in ("Wc", "dWc_ds")}
        with phase("direction_selection"):
            return select_round_states(
                sample, dict(recipe, fit_ids=np.asarray([sid], dtype=np.int64)), sample_ids=[sid], real=real,
                mesh_xy=mesh_xy, eigh_plan=eigh_plan, column_extent=column_extent, logical_n=logical_n,
                symmetric_complex=real_trim)

    for sid in (int(i) for i in recipe["fit_ids"]):
        part = line_part(sid) if line_lo <= sid < line_hi else dense_part(sid)
        states += part[0]
        counts.append(part[1])
        for row, more in zip(roles, part[2]):
            row += more
        del part
    return states, np.concatenate(counts, axis=1), roles


@lru_cache(maxsize=32)
def _even_basis_program(mesh, keep_budget, carrier, compact_width: int):
    """The first half of Stage 2 on the face, compacted to ``compact_width`` Ritz columns: the basis of
    the kept directions (``even_kept_basis``). It reads the Gram eigenvectors, which are gone before the
    second half (``face_even_project``) reads the panels."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.tangential_execution import face_matmul, face_program
    from gw.tangential_reduction import even_kept_basis, face_ritz_carrier
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates

    mm = face_matmul(mesh)
    ms = NamedSharding(mesh, P(None, "x", "y"))
    eff_carrier = (
        face_ritz_carrier(mesh, keep_budget)
        if (keep_budget is not None and carrier is None) else carrier
    )
    return face_program(partial(
        even_kept_basis, matmul=mm, gates=gates, keep_budget=keep_budget, matrix_sharding=ms,
        carrier=eff_carrier, compact_width=int(compact_width)), mesh, outputs="mixed")


#: Maximum number of distinct compact Ritz widths cached per constructor key.
_COMPACT_EVEN_MAX_RUNGS = 2


def _select_bounded_compact_width(
    r_keep: int,
    base_width: int,
    cached_rungs: tuple[int, ...] | list[int] = (),
    *,
    max_rungs: int = _COMPACT_EVEN_MAX_RUNGS,
) -> tuple[int, tuple[int, ...]]:
    """Select a compacted Ritz width from a bounded sorted rung cache (strictly ``<= max_rungs``).

    * If ``r_keep`` is already in ``cached_rungs``, reuses it (0 extra compiles).
    * If fewer than ``max_rungs`` rungs are cached, admits ``r_keep`` into the sorted list.
    * Once ``max_rungs`` rungs are cached, snaps ``r_keep`` up to the smallest cached rung
      ``>= r_keep`` (or ``base_width`` if ``r_keep`` exceeds every cached rung, reusing the
      already-admitted uncompacted Stage-2/Ritz program without adding a 3rd compact rung).
    """
    bw = max(1, int(base_width))
    rk = min(bw, max(1, int(r_keep)))
    cap = max(1, int(max_rungs))
    rungs = sorted({int(w) for w in cached_rungs if 0 < int(w) <= bw})[:cap]
    if rk in rungs:
        return rk, tuple(rungs)
    if len(rungs) < cap:
        rungs = sorted(rungs + [rk])
        return rk, tuple(rungs)
    for w in rungs:
        if w >= rk:
            return w, tuple(rungs)
    return bw, tuple(rungs)


def _over_live_room(mesh, price) -> bool:
    """Whether ``price()`` more bytes per rank would not fit beside what is live: 95 % of the agreed live
    room, or of the device budget where no run budget is set. Every rank calls it (``memory.room``).
    Never on the CPU, whose arrays are in host memory already."""
    import distrib_la
    from lxkit import memory
    if distrib_la.mesh_platform(mesh).upper() == "CPU":
        return False
    nbytes = int(price())
    if "budget" in memory.run():
        return nbytes > int(0.95 * memory.room(bucketed=False))
    from common.gpu_utils import device_budget_bytes
    return 0.0 < 0.95 * float(device_budget_bytes()) < nbytes


def _face_reduce_even_compact(
    states,
    infinity,
    tables,
    *,
    mesh,
    eigh_plans,
    width,
    keep_budget,
    carrier=None,
    eigh_rows=None,
    density_gram=False,
    consume_states=False,
    resolve_ritz_plan=None,
    min_side: int = _COMPACT_EVEN_MIN_SIDE,
    shrink_threshold: float = 0.875,
    min_compact_width: int = 0,
    compact_rungs: tuple[int, ...] | list[int] | None = None,
    max_compact_rungs: int = _COMPACT_EVEN_MAX_RUNGS,
    real_paired: bool = False,
    cast_b_complex: bool = False,
    receipt: dict | None = None,
    scratch_dir: str | None = None,
):
    """Decoupled TRS-even face reduction with post-``eigh_gram`` Ritz column compaction.

    Stage 1 is ``face_even_members``, on tile-interleaved pencil axes. A large Gram matrix whose kept
    part is bounded by the pole budget gives it up to ``face_kept_subspace``, a few products and a
    small eigenproblem (``kept_by_iteration``). Otherwise its eigenproblem, the largest object of the
    construction, solves in the matrix's own tile and returns the eigenvectors the pole budget can
    keep; the matrix waits in host memory for the one product the keep stage takes from it
    (``even_gram_action``). The panels wait there too when the solve would not fit beside them. A plan
    that does not solve in place (route (c), another library) keeps everything on the device as long
    as it fits. The replicated spectrum ``gamma`` then sets ``r_keep = compact_ritz_carrier(...)``, the
    width of Stage 2, ``eigh_ritz`` and Stage 3. When ``real_paired=True`` (TRS-even TRIM ``q = -q``)
    every stage runs strictly in real ``float64``. ``receipt`` takes the iteration's own figures.
    """
    from contextlib import nullcontext
    from functools import partial
    import distrib_la
    from common import q_store
    from common.host_spill import (
        release_spill_tree, restore_tree_from_host, safe_delete, spill_to_host,
    )
    from common.q_sweep import allocate_q_spill_output
    from gw.tangential_execution import (
        SUBSPACE_ERROR, _even_stage_programs, _mesh_eigh, _run_stages, even_gram_action_program,
        face_even_members, face_even_project, face_kept_subspace, kept_by_iteration, kept_subspace_bytes,
    )
    from gw.tangential_local import pack_panels
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import compact_ritz_carrier

    nq = int(tables["active"].shape[0])
    side = int(tables["active"].shape[-1])
    widths = [int(s[1].shape[-1]) for s in states]
    kb = None if keep_budget is None else int(keep_budget)
    carr = None if carrier is None else int(carrier)
    run = partial(_run_stages, mesh, nq, width)
    priced = eigh_rows or (lambda k, plan, stack: nullcontext())
    cut = gates["normalized_gram_keep"]["threshold"]
    base_width = compact_ritz_carrier(mesh, side, side, keep_budget=kb, carrier=carr, min_side=side + 1)
    stage3 = _even_stage_programs(mesh, kb, carr, density_gram=density_gram)[2]

    def members(nodes, order, active, qs, os_, ds, inf_in):
        panels = list(pack_panels((qs, os_, ds), order, widths, mesh_xy=mesh, layout="face"))
        if consume_states and int(width) >= nq:
            # The packed columns replace the panels, which take 1.5 times their memory.
            jax.block_until_ready(panels)
            states.clear()
            safe_delete(*qs, *os_, *ds)
        return face_even_members(panels, inf_in, nodes, active, mesh=mesh,
                                 density_gram=density_gram, real_paired=real_paired)

    inputs = (
        (tables["sigma"], tables["omega"], tables["pair"]) if real_paired else (tables["points"],),
        tables["order"], tables["active"],
        tuple(s[1] for s in states), tuple(s[2] for s in states), tuple(s[3] for s in states),
        tuple(infinity),
    )
    with timing.section("decoupled.members"):
        stage = run(members, *inputs)
    del inputs
    if consume_states:
        states.clear()
    else:
        states[:] = [s[:3] for s in states]

    gram_plan, ritz_plan = eigh_plans
    gram = stage.pop("g_eq")
    kept = base_width if kb is None else min(kb, base_width)      # ``base_width`` is ``kb`` padded
    iterate = kept_by_iteration(mesh, side, kept if kb is not None else side, gram_plan, nq)
    in_place = not iterate and gram_plan.solves_in_place(gram.shape, gram.dtype)
    parked = {}

    def _park_array(arr, *, delete: bool, tag: str):
        spec = getattr(getattr(arr, "sharding", None), "spec", None)
        if not (isinstance(arr, jax.Array) and arr.ndim >= 2
                and (spec is None or len(spec) == 0 or spec[0] is None)):
            return spill_to_host(arr, delete=delete)
        # Each completed put_device commits its host pages into Linux RAM before
        # the next allocate_q_spill_output reads MemAvailable (no Class-4 double-sub).
        store = allocate_q_spill_output(
            arr.shape, arr.dtype, arr.sharding,
            live_host_bytes=0.0,
            scratch_dir=scratch_dir,
            tag=tag,
            as_q_store=True,
        )
        try:
            store.put_device(0, arr, delete=delete)
            if store.tier == "disk":
                store.flush(agree=True)
        except BaseException:
            store.release()
            raise
        return store

    def _restore_parked(obj, *, consume: bool = True):
        if q_store.is_q_store(obj):
            agree = (obj.tier == "disk")
            try:
                return obj.get_device(0, obj.n_q, mesh_xy=mesh, consume=consume, agree=agree)
            finally:
                if consume:
                    obj.release()
        return restore_tree_from_host(obj, consume=consume)

    def make_room(gram, stage, iterate, in_place):
        """What waits off-device during the Gram step: G for the product after a solve in its tiles, and
        the wide panels where the step would not fit beside them (the infinity ones are the caller's)."""
        if in_place and "gram" not in parked:
            parked["gram"] = _park_array(gram, delete=False, tag="tan_park_gram")
        need_park = _over_live_room(mesh, lambda: (
            kept_subspace_bytes(mesh, side, kept, parents=nq, item=gram.dtype.itemsize) if iterate
            else distrib_la.eigh_stack_bytes(gram_plan, gram.shape, gram.dtype,
                                             phase="in_place" if in_place else "first")))
        if need_park and "panels" not in parked:
            parked_panels = {}
            parked["panels"] = parked_panels
            for k in ("output_eq", "g_inf", "q_f"):
                if k in stage:
                    arr_k = stage.pop(k)
                    try:
                        parked_panels[k] = _park_array(arr_k, delete=True, tag=f"tan_park_{k}")
                    except BaseException:
                        safe_delete(arr_k)
                        raise
    try:
        with timing.section("decoupled.park"):
            make_room(gram, stage, iterate, in_place)
        if iterate:
            small_plan = (lambda n: resolve_ritz_plan(n)[0]) if resolve_ritz_plan is not None else (
                lambda n: _mesh_eigh(mesh, n, "auto"))
            with timing.section("decoupled.subspace"), priced(0, gram_plan, gram):
                gamma, u, stage["gu"], subspace = face_kept_subspace(
                    gram, base_width, kept=kept, mesh=mesh, eigh_plan=small_plan, cut=cut)
            if receipt is not None:
                receipt["kept_subspace"] = subspace
            if gamma is None:
                # The Gram spectrum is too flat at the budget for the iteration: the eigensolver decides.
                log.info(f"  pole fit: the iteration left the last kept eigenvalue of the Gram matrix uncertain by "
                         f"{subspace['value_error'][-1]:.1e} of itself (accepted: {SUBSPACE_ERROR:.0e}); solving the "
                         f"whole eigenproblem of side {side}")
                del stage["gu"]
                iterate, in_place = False, gram_plan.solves_in_place(gram.shape, gram.dtype)
                make_room(gram, stage, iterate, in_place)
        if not iterate:
            with timing.section("decoupled.eigh_gram"), priced(0, gram_plan, gram):
                gamma, u = gram_plan.batched(
                    gram, cut=cut, **(dict(donate=True, last=base_width,
                                           reload=partial(_restore_parked, parked["gram"], consume=False))
                                      if in_place else {}))

        max_kept = _even_max_kept_upper_bound(gamma, cut=cut, keep_budget=kb)
        r_keep = compact_ritz_carrier(
            mesh, side, max_kept, keep_budget=kb, carrier=carr,
            min_side=min_side, shrink_threshold=shrink_threshold,
        )
        if int(min_compact_width) > 0:
            r_keep = min(base_width, max(r_keep, int(min_compact_width)))
        if compact_rungs is not None:
            r_keep, _ = _select_bounded_compact_width(
                r_keep, base_width, compact_rungs, max_rungs=max_compact_rungs,
            )
        ritz_priced = None
        if r_keep < base_width and resolve_ritz_plan is not None:
            ritz_plan, ritz_priced = resolve_ritz_plan(r_keep)

        with timing.section("decoupled.keep"):
            if not iterate:
                if in_place:
                    gram = _restore_parked(parked.pop("gram"), consume=True)
                stage["gz0"] = run(even_gram_action_program(mesh, kb, r_keep), gram, gamma, u)
                jax.block_until_ready(stage["gz0"])
                safe_delete(gram)
            gram = None                                     # not ``del``: ``make_room`` names it
            vectors = {k: stage.pop(k) for k in ("gu", "gz0") if k in stage}
            basis = run(_even_basis_program(mesh, kb, carr, r_keep),
                        dict(vectors, rounding_bound=stage["rounding_bound"]), gamma, u)
            jax.block_until_ready(basis)
            safe_delete(u, *vectors.values())
            if "panels" in parked:
                restored_panels = parked.pop("panels")
                try:
                    for k in list(restored_panels.keys()):
                        stage[k] = _restore_parked(restored_panels.pop(k), consume=True)
                finally:
                    release_spill_tree(restored_panels)
            stage = run(partial(face_even_project, mesh=mesh), stage, basis)
            del basis, vectors
    finally:
        release_spill_tree(parked)
    del gamma, u

    _precompile_even_stage3_ahead(stage3, stage, mesh=mesh, nq=nq, width=width)

    ritz_ctx = ritz_priced(1, ritz_plan, stage["t"]) if ritz_priced is not None else priced(1, ritz_plan, stage["t"])
    with timing.section("decoupled.eigh_ritz"), ritz_ctx:
        poles, rotation = ritz_plan.batched(stage["t"])
    with timing.section("decoupled.output"):
        result = run(stage3, stage, poles, rotation)
    del poles, rotation
    stage = None                                            # not ``del``: ``make_room`` names it
    model, signed, diagnostics = result[:3]
    if real_paired and cast_b_complex:
        from gw.band_tail_algebra import in_field
        model = (in_field(model[0], mesh, real=False), model[1], model[2])
    return model, signed, model[1:], diagnostics, ritz_plan, r_keep


def construct_tangential_poles(bank, moments, meta, config, *, mesh_xy, output, residence=None):
    """Construct and write a current-state, bounded-batch real-pole model.

    Parameters
    ----------
    bank : mapping
        Authenticated resource descriptor: ``path``, ``identity``, ``tables``,
        ``coulomb`` (response-owner authenticated Coulomb resource). Dense
        workspace is queried from the resolved service plans. A producer
        certificate is carried as ``rule_receipt``. No dense bank is passed
        as a jit argument. The recipe is read only from meta.
    moments : mapping
        ``path`` to committed physical M1/M3 in the same scratch schema.
    meta : Meta
        Current packed centroid basis, scalar representation and the once-
        resolved ``tangential_recipe`` with current state identities.
    config : LorraxConfig
        Cached dense policy is read once, before any per-q plans.
    mesh_xy : Mesh
        Supplied named x/y mesh, never reconstructed by this driver.
    output : path-like
        New immutable compact model file, written by the store owner.
    residence : callable, optional
        The map owner's model residence rule, ``residence(nq, width)`` ->
        ``(ResidentSectorModel or None, receipt)``, asked once the model's
        column width is known and before it is written. A resident target
        replaces ``output`` and its stage stays reserved for the caller; the
        receipt is returned as ``model_residence``.

    Returns
    -------
    dict
        Versioned construction receipt with all gate rows, per-q diagnostics,
        capacity prices and the store header/digest. Structural failures raise
        before the affected q is written; a partial file is never finalized.
    """
    walls = {}

    @contextmanager
    def phase(name):
        """One named constructor stage; its wall adds to ``walls[name]`` (the per-map summary)."""
        started = time.monotonic()
        if getattr(meta, "tangential_capacity", None) is not None:
            meta.tangential_capacity.at_phase()
        with timing.section("spole." + name):
            yield
        walls[name] = walls.get(name, 0.0) + time.monotonic() - started

    with phase("entry"):
        import numpy as np
        from jax.sharding import NamedSharding, PartitionSpec as P
        from file_io.tangential_store import (
            charge_representation, validate_tangential_bank,
            RoundReader, read_round_samples, write_tangential_model,
        )
        from common.staged_reshard import face_to_batch_reshard
        from gw.tangential_local import (canonical_factors, check_round, face_rows,
                                          own_extent_receipts, reduce_round, round_tables,
                                          recipe_panel_widths, recipe_infinity_width, pad_states,
                                          carrier_history, held_round_width, SC_ROUND_HEADROOM,
                                          FULL_CAPACITY_PENCIL_MAX,
                                          precompile_reduce_round_ahead,
                                          precompile_round_checks_ahead)
        from gw.tangential_capacity import _shard_bytes, round_padding_output_bytes

        def _live_panel_bytes(*arrays) -> int:
            return sum(
                _shard_bytes(a)
                for a in {id(a): a for a in arrays if a is not None}.values()
            )
        from gw.tangential_recipe import (
            build_construction_row, charge4_gates, construction_receipt,
            shared_real_pole_gates_v1_r3b,
            shared_real_pole_gates_ordered_v1,
        )
        from common.units import RYD_TO_EV
        from gw.w_isdf import response_coulomb_powers

    with phase("setup"):
        recipe = meta.tangential_recipe
        # Time-reversal-broken scalar states take the ordered particle-hole route.
        ordered = not bool(bank["tables"]["sym"].trs_allowed)
        # Every charge carrier contracts to one mu x mu CC operator.
        if not charge_representation(meta):
            raise ValueError("GATE tangential_representation: expected an authenticated charge carrier")
        charge4 = recipe.get("charge_operator") == "four-component-spin-traced-v1"
        if (int(meta.nspinor) == 4) != charge4:
            raise ValueError("GATE tangential_representation: charge4 recipe and carrier disagree")
        if charge4:
            gates = charge4_gates(ordered)
        elif ordered:
            gates = shared_real_pole_gates_ordered_v1
        else:
            gates = shared_real_pole_gates_v1_r3b
        from gw.tangential_recipe import table_hash
        if recipe["gate_hash"] != table_hash(gates):
            raise ValueError("GATE tangential_representation: recipe gate table differs from charge carrier")
        identity = bank["identity"]
        ledger = meta.tangential_capacity
        upstream = ledger.live_stages
        n = int(meta.n_rmu_padded)
        # Every device byte this construction admits is priced here; the driver
        # below keeps only `budget.retained_panels` and `budget.batch_width`
        # current as it moves from selection to reduction to the model checks.
        header = validate_tangential_bank(bank["path"], expected_identity=identity,
                                           mesh_xy=mesh_xy, require_complete=True)
        moment_header = validate_tangential_bank(moments["path"], expected_identity=identity,
                                                  mesh_xy=mesh_xy)
        # The stored plan must bind the current physical points and role census.
        stored_recipe = header["recipe"]
        for name in ("recipe_hash", "gate_hash", "fit_ids", "held_ids", "role", "role_codes",
                     "distinct_id", "held", "support_pair", "census"):
            current = recipe[name]
            previous = stored_recipe[name]
            if isinstance(current, np.ndarray):
                equal = np.array_equal(current, previous)
            else:
                equal = current == previous
            if not equal:
                raise ValueError(f"GATE tangential_bank_state: got: stale {name}; want: current resolved recipe; why: no frozen SC inputs")
        for sample_id in (*recipe["fit_ids"], *recipe["held_ids"]):
            if _sample_point(recipe, sample_id) != _sample_point(stored_recipe, sample_id):
                raise ValueError("GATE tangential_bank_state: got: changed z; want: current physical sample point; why: recipe hashes alone do not bind resolved points")
        if bool(header.get("ordered", False)) != ordered:
            raise ValueError(f"GATE tangential_representation: got: bank ordered={bool(header.get('ordered', False))} with trs_allowed={not ordered}; want: an ordered bank exactly when time reversal is broken (both orientations, -q as its own parent); why: particle-hole pairing across parents")
        # Odd z-moments M0/M2 certify the ordered infinity block; a finite-state
        # ordered bank builds without it and records the moments NOT_MEASURED.
        odd_moments = ordered and bool(header.get("odd_moments", False))
        logical_n = int(meta.n_rmu)
        from gw.tangential_execution import (
            bank_line_panel_half_extents, constructor_side_upper_bound,
        )
        common_tail = recipe.get('tail_compression', {}).get('policy') == 'common_trace'
        ordered_spec = recipe.get('tail_compression', {}) if ordered else {}
        ordered_tail = ordered_spec.get('policy') == 'ordered_nested'
        # Stream each parent round straight to disk and release its factors immediately
        # whenever no cross-round tail projection is active and target is file-backed,
        # UNCONDITIONALLY on execution == 'face' (preventing +21.7 MB/round GPU accumulation
        # and writer_stack doubling), and on 'local' whenever retained outputs + worst round
        # peak exceed room (or exceed half the device budget / forced disk policy).
        stream_to_file = bool((not common_tail) and (not ordered_tail) and (residence is None))
        store_header = None
        execution, execution_receipt, column_extent, selection_faces, moment_fields = constructor_route(
            meta, config, recipe, mesh_xy=mesh_xy, ledger=ledger, upstream=upstream,
            ordered=ordered, odd_moments=odd_moments,
            nq=int(header['bank_shape']['nq']), header=header,
            stream_outputs=stream_to_file)
        if not stream_to_file and not common_tail and not ordered_tail:
            from common.collectives import disk_q_spill_policy
            _ret_b = int(execution_receipt.get("retained_output_upper_bound_bytes_per_rank", 0))
            _room = max(0, int(ledger.room_bytes_per_rank(upstream)))
            _half_dev = _room // 2
            _worst_round_peak = max(
                (max(0, int(r.get("aggregate_bytes_per_rank", 0)) - _ret_b)
                 for r in (execution_receipt.get("local_selection"), execution_receipt.get("local_reduction"))
                 if isinstance(r, dict)),
                default=0,
            )
            _force_disk = disk_q_spill_policy() == "on"
            if (execution == 'face'
                    or (2 * _ret_b + _worst_round_peak > _room)
                    or _ret_b > _half_dev
                    or _force_disk):
                stream_to_file = True
                execution, execution_receipt, column_extent, selection_faces, moment_fields = constructor_route(
                    meta, config, recipe, mesh_xy=mesh_xy, ledger=ledger, upstream=upstream,
                    ordered=ordered, odd_moments=odd_moments,
                    nq=int(header['bank_shape']['nq']), header=header,
                    stream_outputs=True)
        # Line supports off the imaginary axis arrive as their stored states;
        # the dense fitted samples (imaginary axis) are selected per round.
        line_lo, line_hi = (int(v) for v in header["line_panels"]["sample_span"])
        line_conj_dir = str(header["line_panels"].get("conjugate_direction", "output"))
        line_conj_mask_hdr = header["line_panels"].get("conj_q_mask")
        line_conj_mask_by_sample = header["line_panels"].get("conj_q_mask_by_sample")
        held_omitted = bool(header.get("held_samples_omitted", False))
        lean_checks = bool(
            held_omitted
            and not common_tail
            and not ordered_tail
            and not bool(config.debug.sigma_freq_debug_output)
        )
        dense_fit = [int(i) for i in recipe["fit_ids"] if not line_lo <= int(i) < line_hi]
        budget = ConstructorCapacity(meta, None, mesh_xy=mesh_xy,
                                     ledger=ledger, upstream=upstream,
                                     execution=execution)
        budget.ritz_budget = recipe.get("pole_budget") if ordered and execution == 'local' else None
        # Keep the deck's Coulomb config so batched ROUTE_BATCH_RESHARD runs when
        # b_q = k * P fits (instead of forcing serial 1-q distributed eigh on face).
        coulomb_config = config
        bank_line_counts = (header.get("line_panels", {}).get("counts") or {}).get("charge")
        conservative_side = constructor_side_upper_bound(
            recipe, ordered=ordered, odd_moments=odd_moments,
            logical_n=logical_n, column_extent=column_extent,
            line_panel_counts=bank_line_counts, line_panel_span=(line_lo, line_hi))
        line_half_per_q = bank_line_panel_half_extents(
            recipe, header, column_extent=column_extent, family="charge")
        # A face plan waits for its room (face_eigh_room, below).
        eig = budget.eigenplan(n) if execution != 'face' else None
        receipts, factors, store_poles, store_counts, placed = {}, [], [], [], []
        required_counts, original_low_counts, parent_allowed = {}, {}, {}
        trim = {}
        if common_tail and not ordered:
            from gw.tangential_tail import trim_gauge
            trim = trim_gauge(header["q_irr_full_idx"], (int(meta.nkx), int(meta.nky), int(meta.nkz)),
                (*recipe["fit_ids"], *recipe["held_ids"]), bank.get("trim_input_gauge"),
                bank.get("trim_coulomb_root_gauge"), gates["model_reciprocity"]["threshold"]["model_relative_max"])

        if ordered_tail:
            if not odd_moments:
                raise ValueError('ordered_optical requires all four signed reference moments M0 through M3')
            from gw.tangential_ordered_delivery import ordered_partners, project_ordered_round, check_ordered_delivery
            partners = ordered_partners(header['q_irr_full_idx'], (meta.nkx, meta.nky, meta.nkz))
            from gw.tangential_execution import compiled_for, price_round
            from gw.tangential_ordered_support import POLICY, RELATIVE_MARGIN, mask_tail, supported_count
            support = moments.get('physical_support') or {}
            full_q = np.asarray(header['q_irr_full_idx'])
            if (ordered_spec.get('physical_support') != POLICY or support.get('policy') != POLICY
                    or set(support.get('rows') or {}) != {str(int(q)) for q in full_q}):
                raise ValueError('ordered_optical requires the matching passive two-moment support at every q')
            delivered = {}

        receipt_entry_start = 0

        def retained_models(skip=None):
            if ordered_tail:
                return tuple(a for model in delivered.values() for a in model)
            # During common-cap selection both the factor and its two pole rows survive.
            panels = []
            for i, factor in enumerate(factors):
                if i != skip:
                    panels.append(factor)
                    if common_tail:
                        panels.extend(store_poles[i][0])
            return tuple(panels)
        held_ids = [int(i) for i in recipe["held_ids"]]
        if not held_ids:
            raise ValueError("GATE tangential_held: got: no held samples; want: at least one held support; why: the model checks compare W and dW/ds there")
        held_lo, held_hi = min(held_ids), max(held_ids) + 1
        nq = int(header["bank_shape"]["nq"])
        # A local round runs one parent per rank from its sample read to its
        # sorted model. A face round runs a budget-sized batch of parents over
        # all ranks. Both take fixed-width rounds from the one schedule
        # (``parent_rounds``); a short last round repeats its last parent.
        face_batch = 1
        face_carrier = None
        density_gram = recipe.get('density_gram', False)
        keep_budget = recipe.get("pole_budget")
        # An even face round selects one support at a time (``_select_face_round``).
        budget.one_support = execution == 'face' and not ordered
        dense_batch = 1 if budget.one_support else len(dense_fit)
        if execution == 'face':
            import distrib_la
            from gw.tangential_capacity import face_eigh_room
            from gw.tangential_execution import (
                face_reduction_bytes, face_ritz_carrier,
                staged_eigh, staged_face_batch_width, staged_scalar_bytes, stage_width,
            )
            infinity_cap = column_extent(max(1, int(recipe["infinity_width"])))
            face_carrier = face_ritz_carrier(mesh_xy, keep_budget)
            retained_bound = 0 if stream_to_file else execution_receipt['retained_output_upper_bound_bytes_per_rank']
            face_batch, execution_receipt['face_batch'] = staged_face_batch_width(
                meta, None, mesh=mesh_xy, ledger=ledger, upstream=upstream,
                side=conservative_side, nq=nq, ordered=ordered,
                carrier=face_carrier, infinity_width=infinity_cap,
                held=retained_bound,
                selection=dict(sample_batch=dense_batch, selection_faces=selection_faces),
                held_batch=(1 if held_omitted else len(held_ids)))
            # Keep face_room populated for any face tail-projection eigenplans (common_tail).
            selected = execution_receipt['face_batch']['selection']
            prior_bound = int(execution_receipt['face_batch']['prior_output_bound_per_rank'])
            budget.face_room = face_eigh_room(
                selected,
                retained_bound - prior_bound - int(selected['workspace_bytes_per_rank']),
                stage="tangential constructor selection")
            execution_receipt['face_eigh_room_bytes_per_rank'] = dict(selection=int(budget.face_room))
            sel_stack = (face_batch * max(1, dense_batch), n, n)
            eig = staged_eigh(
                mesh_xy, sel_stack, int(selected['resident_bytes_per_rank']),
                ledger=ledger, live=upstream, label="scalar selection",
                backend="auto")
            # Seed native_queries from the chosen selection plan so budget.plan('selection'|'model')
            # prices without opening whole-mesh providers when route (c) fits.
            budget.native_queries[("eigh", ((face_batch, n, n),))] = int(
                distrib_la.eigh_stack_bytes(eig, (face_batch, n, n), np.complex128, phase="first"))
        from gw.tangential_local import parent_rounds
        # One fixed width per route; a short last round repeats its last real parent.
        rounds = parent_rounds(header['n_q_irr'], mesh_xy.size if execution == 'local' else face_batch)
        # On multi-round runs, schedule full rounds in descending order of their
        # exact bank line-panel width (widest general q first, high-symmetry Gamma
        # later) so Round 0 discovers the high-water extent once without stepping up
        # across rounds. Every round stays contiguous; writer_stack restores canonical order.
        if len(rounds) > 1 and line_half_per_q is not None:
            full_rounds = [r for r in rounds if r[1] == len(r[0])]
            tail_rounds = [r for r in rounds if r[1] != len(r[0])]
            full_rounds.sort(
                key=lambda r: max(int(line_half_per_q[q]) for q in r[0][:r[1]]),
                reverse=True,
            )
            rounds = full_rounds + tail_rounds
        global_max_line_half = int(line_half_per_q.max()) if line_half_per_q is not None else 0
        all_rounds_full = all(r == len(r_ids) for r_ids, r, _ in rounds)
        batch_spec = P(("x", "y"))
        read_spec = batch_spec if execution == 'local' else None
        kernels = _round_kernels(mesh_xy, 'batch' if execution == 'local' else 'face')
        to_batch = face_to_batch_reshard(mesh_xy)
    # Overlap Round-0 direction-selection XLA compiles (both N < 1024 dense eigh
    # and N >= 1024 subspace eigh) with RoundReader HDF5 opens and scratch reads.
    if rounds and execution == 'local':
        from gw.tangential_directions import precompile_constructor_entry_ahead
        precompile_constructor_entry_ahead(
            mesh_xy, n=n, logical_n=logical_n, n_batch=len(rounds[0][0]),
            n_dense_fit=len(dense_fit), recipe=recipe, native_eigh=eig.native_fn)
    elif rounds and execution == 'face':
        _precompile_face_constructor_entry_ahead(
            mesh_xy, n=n, logical_n=logical_n, n_batch=len(rounds[0][0]),
            n_dense_fit=min(dense_batch, len(dense_fit)), recipe=recipe, eigh_plan=eig,
            room_bytes=budget.face_room)
    from common.progress import LoopProgress
    _n_rounds = len(rounds)
    _q_tag = "q" if ordered else "IBZ q"
    _tprog = LoopProgress(
        max(1, 4 * _n_rounds),
        title="tangential pole fit of W(q, omega)",
        item_name="phase",
        max_updates=min(max(1, 4 * _n_rounds), 12),
    ).start()
    # One read handle per bank for every round (RoundReader): the bank and
    # moments files are opened, and their datasets opened, once.
    _stationarity_state: dict = {}
    with RoundReader(bank["path"], mesh_xy=mesh_xy) as bank_rounds, \
            RoundReader(moments["path"], mesh_xy=mesh_xy) as moment_rounds:
        for _r_idx, (ids, real, slots) in enumerate(rounds):
            _r_pfx = f"round {_r_idx + 1}/{_n_rounds} · " if _n_rounds > 1 else ""
            with phase("batch_admission"):
                budget.batch_width = len(ids)
                budget.retained_panels = retained_models()
                budget.plan(
                    conservative_side, phase="selection",
                    sample_batch=dense_batch, selection_faces=selection_faces,
                    runs_in="spole.direction_selection")
                budget.live(())
            with phase("scratch_read"):
                with moment_rounds.phase() as moment_io:
                    exact, _ = read_round_samples(moment_io, meta=meta, header=moment_header,
                                                  q_ids=ids, partition_spec=read_spec,
                                                  fields=moment_fields)
            with phase("infinity_selection"):
                q_grid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
                full_q_ids = header.get("q_irr_full_idx")
                round_all_trim = (
                    (not ordered)
                    and execution == "face"
                    and full_q_ids is not None
                    and all(
                        all((2 * int(c)) % ng == 0
                            for c, ng in zip(np.unravel_index(int(full_q_ids[q]), q_grid), q_grid))
                        for q in ids[:real]
                    )
                )
                round_real_trim = (
                    round_all_trim
                    and _is_real_face_array(exact["M1"], mesh_xy=mesh_xy)
                    and _is_real_face_array(exact["M3"], mesh_xy=mesh_xy)
                )
                width = min(logical_n, max(1, int(recipe["infinity_width"])))
                if round_real_trim:
                    m1_r = _to_real_face(exact["M1"], mesh_xy)
                    m3_r = _to_real_face(exact["M3"], mesh_xy)
                    qi_r, round_infinity_values = infinity_directions(
                        kernels, m1_r, width, eigh_plan=eig, column_extent=column_extent,
                        multiplet_tol=recipe["multiplet_relative_tolerance"],
                        real_rows=None)
                    infinity = (qi_r, kernels.apply(m1_r, qi_r), kernels.apply(m3_r, qi_r))
                    qi = qi_r
                    del m1_r, m3_r, qi_r
                else:
                    qi, round_infinity_values = infinity_directions(
                        kernels, exact["M1"], width, eigh_plan=eig, column_extent=column_extent,
                        multiplet_tol=recipe["multiplet_relative_tolerance"],
                        real_rows=real if execution == 'local' else None)
                    infinity = (qi, *(kernels.apply(exact[name], qi)
                                      for name in moment_fields))
                del exact
            conj_mask = _round_conj_q_mask(
                ids, real, default_mask=line_conj_mask_hdr, by_sample=None, sid=0,
            )
            if execution == 'face' and not ordered:
                budget.live(infinity)
                select = partial(
                    _select_face_round, bank_rounds, ids, phase=phase, real=real, meta=meta, header=header,
                    recipe=recipe, mesh_xy=mesh_xy, partition_spec=read_spec, eigh_plan=eig,
                    column_extent=column_extent, logical_n=logical_n, conjugate_direction=line_conj_dir,
                    conj_q_mask=conj_mask, conj_q_mask_by_sample=line_conj_mask_by_sample)
                picked = None
                try:
                    picked = select(real_trim=round_real_trim)
                except _NotReal:
                    round_real_trim = False
                if picked is None:          # outside the handler, whose traceback holds the first attempt's arrays
                    from gw.band_tail_algebra import in_field
                    infinity = tuple(in_field(a, mesh_xy, real=False) for a in infinity)
                    picked = select(real_trim=False)
                round_states, round_counts, round_roles = picked
                del qi, select, picked
                if lean_checks and hasattr(bank["path"], "release_slab"):
                    # Nothing reads these parents' samples again, and the reduction parks matrices on the host.
                    for q0_rel, q1_rel, _ in _contiguous_q_spans(ids, real):
                        bank["path"].release_slab((q0_rel, q1_rel))
            else:
                with phase("sample_batch_read"):
                    budget.live(infinity)
                    # The round's dense fitted samples and line panels in one
                    # collective read (SlabIO.read_multi) on the rounds' one handle.
                    with bank_rounds.phase() as bank_io:
                        samples, line = read_round_samples(
                            bank_io, meta=meta, header=header, q_ids=ids, partition_spec=read_spec,
                            sample_ids=dense_fit, fields=("Wc", "dWc_ds"),
                            line_family="charge", line_samples=range(line_lo, line_hi))
                    # The store admits this complete bounded scratch batch before
                    # allocation. Charge it while directions/actions are selected;
                    # release it before admitting the dense pencil.
                with phase("direction_selection"):
                    # Synthetic local slots select nothing, as a dense selection's do.
                    line_states = {sid: line_panel_states(panels, np.where(np.arange(len(counts)) < real, counts, 0),
                                                          recipe, sid=sid, ordered=ordered, mesh_xy=mesh_xy,
                                                          conjugate_direction=line_conj_dir,
                                                          conj_q_mask=_round_conj_q_mask(
                                                              ids, real, default_mask=line_conj_mask_hdr,
                                                              by_sample=line_conj_mask_by_sample, sid=sid))
                                   for sid, (panels, counts) in line.items()}
                    line.clear()          # every state has its own columns
                    round_states, round_counts, round_roles = select_round_states(
                        samples, recipe, sample_ids=dense_fit, real=real, mesh_xy=mesh_xy, eigh_plan=eig,
                        column_extent=column_extent, logical_n=logical_n, ordered=ordered,
                        line_states=line_states)
                    del samples, line, line_states, qi
            _tprog.step(note=f"{_r_pfx}direction selection")
            with phase("reduction_admission"):
                infinity_counts = [int(v.shape[-1]) for v in round_infinity_values]
                budget.retained_panels = retained_models()
                budget.batch_width = len(ids)
                # Every state panel is padded to its recipe carrier, so the round
                # program's inputs have one shape; the pencil extent is grow-only
                # over this model's rounds and SC maps (round_tables): discovered
                # in map 0, held from map 1. The table is host metadata, known
                # before any panel is allocated.
                widths = recipe_panel_widths(round_roles[0], round_states, recipe,
                                             column_extent=column_extent, logical_n=logical_n)
                sc_k_cap = getattr(meta, "tangential_k_capacity", None)
                multi_round = len(rounds) > 1 or sc_k_cap is not None
                # Apply SC_ROUND_HEADROOM ONLY on true SC runs (sc_k_cap is not None).
                # One-shot multi-round runs pre-size extent ONCE on Round 0 via
                # global_max_line_half + dense_cap_sum with headroom = 0.0 (zero rung
                # step-up recompiles on Fe AND zero +10%..+23% dead eigh padding on NiO).
                use_headroom = sc_k_cap is not None
                carrier_key = ("scalar", logical_n, ordered, odd_moments)
                infinity_width = recipe_infinity_width(
                    infinity, recipe, column_extent=column_extent, logical_n=logical_n,
                    key=carrier_key if multi_round else None,
                    history=carrier_history(meta) if multi_round else None,
                    headroom=0.05 if use_headroom else 0.0)
                round_min_extent = 0
                if multi_round and line_half_per_q is not None and real > 0:
                    half_states = len(round_states) // 2 if ordered else len(round_states)
                    dense_cap_sum = _dense_round_extent_estimate(
                        round_roles, round_counts, widths,
                        half_states=half_states, real=real,
                        line_lo=line_lo, line_hi=line_hi,
                        column_extent=column_extent, execution=execution,
                    )
                    dense_actual = max(
                        max(0, sum(int(column_extent(int(round_counts[s, a])))
                                   for a in range(half_states)) - int(line_half_per_q[ids[s]]))
                        for s in range(real)
                    )
                    round_min_extent = global_max_line_half + max(dense_cap_sum, dense_actual)
                pencil_extent = column_extent
                if not (multi_round or ordered) and execution == 'face':
                    pencil_extent, round_min_extent = one_round_extent(round_counts, infinity_width, mesh_xy)
                tables = round_tables(
                    round_counts, widths, [st[0] for st in round_states], infinity_counts, infinity_width,
                    column_extent=pencil_extent, ordered=ordered, odd_moments=odd_moments,
                    key=carrier_key, history=carrier_history(meta),
                    headroom=SC_ROUND_HEADROOM if use_headroom else 0.0,
                    full_capacity_below=FULL_CAPACITY_PENCIL_MAX if multi_round else 0,
                    min_extent=round_min_extent)
                side = int(tables["active"].shape[-1])
                local_eigh = budget.eigenplan(side) if execution == 'local' else None
                if execution == 'local':
                    # Overlap round_program and pack_round compiles on helper threads
                    # with budget.plan and pad_states.
                    precompile_reduce_round_ahead(
                        len(ids), n, widths, infinity_width, len(infinity), tables,
                        mesh_xy=mesh_xy, native_eigh=local_eigh.native_fn,
                        ordered=ordered, odd_moments=odd_moments,
                        keep_budget=recipe.get("pole_budget"),
                        all_live=all_rounds_full, density_gram=density_gram)
                    admitted = budget.program_bytes
                    live_local_red = _live_panel_bytes(
                        *budget.retained_panels, *infinity,
                        *(a for st in round_states for a in st[1:]),
                    )
                    try:
                        budget.program_bytes = 0          # the round program: its compiled figure
                        with _restored_ledger_room(ledger, live_local_red):
                            reduction_row = budget.plan(
                                side, phase="reduction",
                                padding_output_bytes_per_rank=round_padding_output_bytes(
                                    round_states, infinity, widths, infinity_width),
                                runs_in="spole.gram_reduction")
                    finally:
                        budget.program_bytes = admitted
                round_states, infinity = pad_states(round_states, widths, infinity, infinity_width)
                if execution == 'face':
                    # Staged face reduction admission: price stacked intermediates, sub-batch
                    # stage width, and each independent eigh stack from the round's actual shapes.
                    ledger.at_phase()
                    width_r = len(ids)
                    retained_live = sum(
                        _shard_bytes(a) for a in {id(a): a for a in budget.retained_panels}.values())
                    held_inf = sum(_shard_bytes(a) for a in infinity)
                    held_states = _live_panel_bytes(*(a for st in round_states for a in st[1:]))
                    live_constructor = sum(
                        _shard_bytes(a) for a in {
                            id(a): a for a in (
                                *budget.retained_panels, *infinity,
                                *(a for st in round_states for a in st[1:]),
                            )
                        }.values())
                    import math as _math
                    _p_side = _math.lcm(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"]))
                    _real_grain = _math.lcm(2 * _p_side, max(1, int(pencil_extent(1))))
                    _pre_real_paired = bool(
                        round_real_trim
                        and not ordered
                        and int(side) >= _COMPACT_EVEN_MIN_SIDE
                        and int(tables["extent"]) % _real_grain == 0
                    )
                    round_dtype = np.dtype(np.float64 if _pre_real_paired else np.complex128)
                    stacks_bytes, boundaries = staged_scalar_bytes(
                        parents=width_r, ranks=mesh_xy.size, side=side,
                        carrier=face_carrier, packed=n, ordered=ordered,
                        infinity_width=infinity_width, item=round_dtype.itemsize)
                    stage_prog = lambda w: face_reduction_bytes(
                        mesh_xy, int(w), rows=n, side=side,
                        carrier=face_carrier, ordered=ordered, item=round_dtype.itemsize,
                    )
                    # An even round that goes through at once has spent its states by the assembly's peak,
                    # and its infinity panels are among the stacks.
                    held_round = held_inf + held_states if ordered or width_r > 1 else 0
                    # Hold stage width constant across multi-round runs using the worst-case
                    # prior-output bound so every round shares one compiled stage shape.
                    _check_round_stationarity(
                        _r_idx,
                        stream_to_file=stream_to_file,
                        retained_live=retained_live,
                        factors_len=len(factors),
                        priced_bytes=int(stacks_bytes + held_round + retained_live),
                        shape_key=(int(side), int(width_r), tuple(int(w) for w in widths), int(infinity_width)),
                        state=_stationarity_state,
                    )
                    stage_retained = (
                        0 if stream_to_file else (
                            max(retained_live, int(execution_receipt['face_batch']['prior_output_bound_per_rank']))
                            if len(rounds) > 1 else retained_live
                        )
                    )
                    # ledger.room_bytes already subtracted live_constructor (round_states,
                    # infinity, retained_panels) which are either explicitly priced below
                    # or freed by consume_states=True before any eigh runs. Restore them
                    # (capped at budget - baseline) so stage_width, staged_eigh, and
                    # eigh_row never double-charge live constructor panels.
                    with _restored_ledger_room(ledger, live_constructor):
                        stage = stage_width(
                            ledger, stacks_bytes + held_round + stage_retained,
                            stage_prog, width_r, live=upstream)
                        _precompile_face_reduce_ahead(
                            mesh_xy,
                            width_r=width_r,
                            stage=stage,
                            n=n,
                            widths=widths,
                            infinity_width=infinity_width,
                            n_infinity_panels=len(infinity),
                            tables=tables,
                            ordered=ordered,
                            odd_moments=odd_moments,
                            keep_budget=keep_budget,
                            carrier=face_carrier,
                            density_gram=density_gram,
                            real_paired=_pre_real_paired,
                        )
                        stack_row = ledger.reserve(
                            f"scalar.staged.stacks.{len(ledger.entries)}",
                            resident_bytes_per_rank=(
                                stacks_bytes + held_round + retained_live + stage_prog(stage)),
                            workspace_bytes_per_rank=0, concurrent_with=upstream,
                            runs_in="spole.gram_reduction")
                        eigh_labels = ('H_vv', 'Schur', 'reduced') if ordered else ('Gram', 'Ritz')
                        # consume_states=True releases round_states right after Stage 1 (members),
                        # before any eigh runs, leaving only infinity + retained_live beside each stack.
                        beside_eigh = held_inf + retained_live
                        eigh_plans = tuple(
                            staged_eigh(
                                mesh_xy, (width_r, m, m), bound + beside_eigh,
                                ledger=ledger, live=upstream,
                                label=f'scalar {label}', backend="auto", dtype=round_dtype,
                                gram_kept=(keep_budget or int(m)) if label == 'Gram' else None)
                            for (m, bound), label in zip(boundaries, eigh_labels))
                    for (m, _), plan in zip(boundaries, eigh_plans):
                        budget.native_queries[("eigh", ((width_r, int(m), int(m)),))] = int(
                            distrib_la.eigh_stack_bytes(plan, (width_r, int(m), int(m)), round_dtype, phase="first"))
            with phase("gram_reduction"):
                if execution == 'face':
                    from gw.tangential_execution import face_reduce_decoupled, staged_eigh_context
                    ambient_stages = ledger.live_stages
                    ledger.live_stages = (*upstream, stack_row['stage'])
                    eigh_row = staged_eigh_context(
                        ledger, "scalar.staged", boundaries, upstream, stack_row['stage'],
                        held_extra=beside_eigh, runs_in="spole.gram_reduction",
                        restore_room_bytes=live_constructor, phase="first",
                        gram_kept=None if ordered else (keep_budget or side),
                    )

                    def _resolve_compact_ritz(r_keep_w: int):
                        from lxkit import memory as _lx_mem_c
                        _, c_bounds = staged_scalar_bytes(
                            parents=width_r, ranks=mesh_xy.size, side=side,
                            carrier=int(r_keep_w), packed=n, ordered=False,
                            infinity_width=infinity_width, item=round_dtype.itemsize,
                        )
                        # If eigh_gram already runs whole-mesh (e.g. cuSOLVERMp), its persistent
                        # native context stays resident on GPU; charge the max of pending contexts()
                        # and already-opened distributed_context_bytes so opening cuSOLVERMp in
                        # eigh_gram never drops the context charge to 0 against pre-context room.
                        _live_ctx_b = (
                            max(
                                int(_lx_mem_c.contexts().at(int(mesh_xy.size))),
                                int(_lx_mem_c.run().get("distributed_context_bytes") or 0.0),
                            )
                            if (
                                eigh_plans[0].batched_route != distrib_la.ROUTE_BATCH_RESHARD
                                and int(mesh_xy.size) > 1
                            )
                            else 0
                        )
                        with _restored_ledger_room(ledger, live_constructor):
                            c_plan = staged_eigh(
                                mesh_xy, (width_r, int(r_keep_w), int(r_keep_w)),
                                c_bounds[1][1] + beside_eigh + _live_ctx_b,
                                ledger=ledger, live=upstream,
                                label="scalar Ritz", backend="auto", dtype=round_dtype,
                            )
                        budget.native_queries[("eigh", ((width_r, int(r_keep_w), int(r_keep_w)),))] = int(
                            distrib_la.eigh_stack_bytes(
                                c_plan, (width_r, int(r_keep_w), int(r_keep_w)),
                                round_dtype, phase="first",
                            )
                        )
                        c_eigh_row = staged_eigh_context(
                            ledger, "scalar.staged", c_bounds, upstream, stack_row["stage"],
                            held_extra=beside_eigh + _live_ctx_b, runs_in="spole.gram_reduction",
                            restore_room_bytes=live_constructor, phase="first",
                        )
                        return c_plan, c_eigh_row

                    use_compact_even = (
                        not ordered
                        and int(side) >= _COMPACT_EVEN_MIN_SIDE
                        and getattr(face_reduce_decoupled, "__module__", "") == "gw.tangential_execution"
                    )
                    if round_real_trim and (not use_compact_even or int(tables["extent"]) % _real_grain != 0):
                        from gw.band_tail_algebra import in_field
                        round_states = _complex_states(round_states, mesh_xy)
                        infinity = tuple(in_field(a, mesh_xy, real=False) for a in infinity)
                        round_real_trim = False
                    actual_plans = eigh_plans
                    actual_ritz_width = int(boundaries[1][0])
                    reduction_receipt = {}
                    try:
                        if use_compact_even:
                            _compact_hist_key = None
                            _compact_rungs: tuple[int, ...] | None = None
                            if len(rounds) > 1 or getattr(meta, "tangential_k_capacity", None) is not None:
                                _ch = carrier_history(meta)
                                _compact_hist_key = (
                                    "even_compact_ritz_width", int(logical_n), int(side),
                                    int(width_r), int(stage), keep_budget, face_carrier,
                                )
                                _prev = _ch.get(_compact_hist_key, ())
                                if isinstance(_prev, (list, tuple)):
                                    _compact_rungs = tuple(int(w) for w in _prev)
                                elif isinstance(_prev, int) and _prev > 0:
                                    _compact_rungs = (int(_prev),)
                                else:
                                    _compact_rungs = ()
                            _compact_max_rungs = (
                                _COMPACT_EVEN_MAX_RUNGS
                                if (len(rounds) >= 4 or getattr(meta, "tangential_k_capacity", None) is not None)
                                else 1
                            )
                            if round_real_trim:
                                r_states, r_inf, r_tables = prepare_real_paired_face_round(
                                    round_states, infinity, round_counts, widths,
                                    infinity_counts, infinity_width,
                                    mesh=mesh_xy, column_extent=pencil_extent,
                                    min_extent=int(tables["extent"]), consume=True,
                                )
                                tables = r_tables
                                round_states = r_states
                                infinity = r_inf
                                del r_states, r_inf, r_tables
                            (
                                round_model, round_signed, vectors, round_diagnostics,
                                ritz_plan_used, actual_ritz_width,
                            ) = _face_reduce_even_compact(
                                round_states, infinity, tables, mesh=mesh_xy,
                                eigh_plans=eigh_plans, width=stage,
                                keep_budget=keep_budget,
                                carrier=face_carrier, density_gram=density_gram,
                                eigh_rows=eigh_row, consume_states=True,
                                resolve_ritz_plan=_resolve_compact_ritz,
                                min_side=_COMPACT_EVEN_MIN_SIDE,
                                compact_rungs=_compact_rungs,
                                max_compact_rungs=_compact_max_rungs,
                                real_paired=round_real_trim,
                                cast_b_complex=round_real_trim,
                                receipt=reduction_receipt,
                                scratch_dir=str(Path(output).parent) if output is not None else None,
                            )
                            if round_real_trim:
                                from gw.band_tail_algebra import in_field
                                infinity = tuple(in_field(a, mesh_xy, real=False) for a in infinity)
                            if _compact_hist_key is not None and int(actual_ritz_width) < int(boundaries[1][0]):
                                _, _updated_rungs = _select_bounded_compact_width(
                                    int(actual_ritz_width), int(boundaries[1][0]),
                                    _compact_rungs or (),
                                    max_rungs=_compact_max_rungs,
                                )
                                carrier_history(meta)[_compact_hist_key] = list(_updated_rungs)
                            actual_plans = (eigh_plans[0], ritz_plan_used)
                        else:
                            round_model, round_signed, vectors, round_diagnostics = face_reduce_decoupled(
                                round_states, infinity, tables, mesh=mesh_xy,
                                eigh_plans=eigh_plans, width=stage,
                                ordered=ordered, odd_moments=odd_moments,
                                keep_budget=keep_budget, retain_span=False,
                                carrier=face_carrier, density_gram=density_gram,
                                eigh_rows=eigh_row, consume_states=True)
                    finally:
                        ledger.live_stages = ambient_stages
                    execution_receipt['staged'] = dict(
                        parents=width_r, side=side, stage=int(stage),
                        eigh_routes=['c' if p.batched_route == distrib_la.ROUTE_BATCH_RESHARD else 'mesh'
                                     for p in actual_plans],
                        stacks_bytes_per_rank=int(stacks_bytes + held_round),
                        **({} if ordered else dict(ritz_width=int(actual_ritz_width), **reduction_receipt)))
                else:
                    round_model, round_signed, vectors, round_diagnostics = reduce_round(
                        round_states, infinity, tables, real=real, mesh_xy=mesh_xy,
                        native_eigh=local_eigh.native_fn, ordered=ordered,
                        odd_moments=odd_moments, keep_budget=recipe.get("pole_budget"),
                        density_gram=density_gram,
                        beside=budget.ledger.price(reduction_row),
                        all_live=all_rounds_full)
                qi = infinity[0]
                # One device-to-host read of the round's replicated diagnostics and vectors.
                from gw.tangential_local import host_tree
                (round_reduction, round_zero, round_retained, round_permutation), (poles, active) = host_tree(
                    (tuple(round_diagnostics), tuple(vectors)))
                # rocSOLVER zheevd can return finite eigenvalues with NaN eigenvectors and info 0
                # (distrib_la.local_eigh). A local round (even or ordered) that reports it is solved once
                # more by Jacobi on the same, still-live inputs (no allocation lies between the solve
                # and this read, so the peak is the round's own); every other round is untouched.
                finite = round_reduction.get("ritz_eigh_finite")
                if execution != 'face' and finite is not None and not all(bool(v) for v in finite[:real]):
                    from distrib_la import native_eigh_jacobi
                    bad = [ids[i] for i in range(real) if not bool(finite[i])]
                    import warnings
                    warnings.warn(f"tangential round: local eigh returned non-finite eigenpairs at q={bad}; "
                                  "re-solved the round by Jacobi", RuntimeWarning, stacklevel=1)
                    del round_model, round_signed, vectors, round_diagnostics
                    round_model, round_signed, vectors, round_diagnostics = reduce_round(
                        round_states, infinity, tables, real=real, mesh_xy=mesh_xy,
                        native_eigh=native_eigh_jacobi, ordered=ordered,
                        odd_moments=odd_moments, keep_budget=recipe.get("pole_budget"),
                        density_gram=density_gram, all_live=all_rounds_full)
                    (round_reduction, round_zero, round_retained, round_permutation), (poles, active) = host_tree(
                        (tuple(round_diagnostics), tuple(vectors)))
                del round_states, infinity
                budget.retained_panels = retained_models()
                if execution == 'local':
                    # Overlap round_checks / lean round_passivity XLA compile with gates,
                    # Coulomb eigensolve, and optional held/moment HDF5 reads.
                    precompile_round_checks_ahead(
                        round_model, round_signed, qi, n_held=len(held_ids),
                        mesh_xy=mesh_xy, native_eigh=local_eigh.native_fn,
                        ordered=ordered, all_live=all_rounds_full,
                        lean_checks=lean_checks)
                elif execution == 'face':
                    _precompile_face_checks_ahead(
                        round_model, round_signed, n=n, mesh_xy=mesh_xy,
                        ordered=ordered, lean_checks=lean_checks)
            with phase("gates"):
                import numpy as np
                # Host-side context for the zero-Ritz refusal: the round's own diagnostics.
                _sp_report = lambda slot: " ".join(
                    f"{k}={np.array2string(np.asarray(d[k][slot]), precision=3, max_line_width=400)}"
                    for d in (round_zero, round_reduction) for k in (
                        "dropped_factor_weight_fraction", "dropped_count", "factor_weight", "retained_rank",
                        "infinite_weight_fraction", "positive_count", "negative_count", "paired_rank",
                        "gram_min_relative", "paired_min_relative", "gram_condition") if k in d)
                for slot, q in enumerate(ids[:real]):
                    if ordered and not round_reduction["orientation_paired"][slot]:
                        raise ValueError(ORIENTATION_PAIR_REFUSAL + f" (q={q})")
                    for name in ("gram_diagonal_positive", "gram_valid", "retained_metric_positive"):
                        if not round_reduction[name][slot]:
                            raise ValueError(
                                f"GATE tangential_{name}: got: failed at q={q}, "
                                f"Gram min/max={round_reduction['gram_min_relative'][slot]}, "
                                f"rounding floor/max={round_reduction['gram_floor_relative'][slot]}, "
                                f"paired Schur S min/max={round_reduction['paired_min_relative'][slot] if ordered else 'n/a'}, "
                                f"metric infinity norm={round_reduction['metric_initial_infinity_norm'][slot]}, "
                                f"inverse-root residual={round_reduction['metric_inverse_root_residual_relative'][slot]}; "
                                f"want: Gram min >= -floor (normalized_gram_validity; even route: the larger of it and gram_rounding_validity) "
                                "and valid diagonal/retained metric; why: no PSD repair")
                    if "ritz_eigh_finite" not in round_reduction:
                        raise ValueError(f"GATE tangential_ritz_eigh_finite: got: missing ritz_eigh_finite diagnostic at q={q}; "
                                         "want: explicit eigenpair finiteness check on every tangential round")
                    if not round_reduction["ritz_eigh_finite"][slot]:
                        raise ValueError(f"GATE tangential_ritz_eigh_finite: got: non-finite Ritz eigenpairs at q={q}; "
                                         "want: finite eigenvalues and eigenvectors of the reduced pencil; "
                                         "why: a silent eigensolver failure, not a physical zero-Ritz weight")
                    if not round_zero["zero_policy"][slot]:
                        raise ValueError(f"GATE tangential_zero_ritz: got: failed at q={q} [{_sp_report(slot)}]; want: finite positive response within dropped-weight budget; why: no pole clipping")
                    # The ordered identity is on the ORIGINAL infinity directions: exact only for the
                    # full Galerkin span, projection accuracy after the keep/retention cuts. It is
                    # reported beside the full_m1/full_m3 diagnostic bands, as the TRS route reports
                    # its original-direction defects; the retained Ritz algebra is the metric gate above.
                    if not ordered and not all(value[slot] <= gates["retained_subspace_moments"]["threshold"]
                                               for value in round_retained.values()):
                        raise ValueError(f"GATE tangential_retained_moments: got: failed at q={q}; want: projected latent moment identity <=1e-10; why: corrected Ritz algebra")
                reductions = own_extent_receipts(round_reduction, tables["own"][:real])
            _tprog.step(note=f"{_r_pfx}Gram / Ritz reduction")
            with phase("coulomb"):
                budget.batch_width = len(ids)
                model_width = int(round_model[0].shape[-1])
                live_model = _live_panel_bytes(
                    *budget.retained_panels, *round_model, *round_signed, qi,
                )
                from gw import _bank_coulomb as _bc_cap
                _coul_res = bank.get("coulomb") if isinstance(bank, dict) else None
                _coul_tok = _coul_res.get("operator") if isinstance(_coul_res, dict) else None
                _coul_cached = bool(
                    _coul_tok is not None
                    and any(
                        isinstance(k, tuple) and len(k) >= 1 and k[0] == _coul_tok
                        for k in _bc_cap._COULOMB_ROOTS
                    )
                )
                with _restored_ledger_room(ledger, live_model):
                    model_row = budget.plan(
                        model_width, phase="model",
                        sample_batch=(1 if held_omitted else len(held_ids)),
                        lean_checks=bool(lean_checks),
                        coulomb_cached=_coul_cached,
                    )
                budget.live((*round_model, *round_signed, qi))
                # V^-1/2 of the round's parents: one owner call per contiguous run of ids, rows in slot order.
                runs = []
                for q in sorted(ids[:real]):
                    if runs and q == runs[-1][1]:
                        runs[-1][1] += 1
                    else:
                        runs.append([q, q + 1])
                parts, coulomb = [], {}
                for lo, hi in runs:
                    coulomb_sqrt, part, receipt = response_coulomb_powers(
                        meta, coulomb_config, mesh_xy=mesh_xy, bank_io=bank,
                        q_span=(lo, hi), need_sqrt=False)
                    parts.append(part)
                    del coulomb_sqrt, part
                    # One parent's support rank and the resource hash; the resource
                    # itself (path, q order) is the bank's, stated once.
                    coulomb.update({q: dict(sha256=receipt["coulomb_identity"].get("sha256"),
                                            support_ranks=receipt["support_ranks"][q - lo:q - lo + 1])
                                    for q in range(lo, hi)})
                sel = tuple(sorted(ids[:real]).index(q) for q in ids)
                inverse_sqrt = (parts[0] if len(parts) == 1 and sel == tuple(range(parts[0].shape[0]))
                                else face_rows(mesh_xy, sel)(*parts))
                if execution == 'local':
                    inverse_sqrt = to_batch(inverse_sqrt)
                del parts
                # Callee I/O admission needs the actual arrays that survive the
                # Coulomb call, not the earlier pre-call live set.
                budget.live((*round_model, *round_signed, qi, inverse_sqrt))
            held = None
            exact = None
            if not held_omitted:
                with phase("sample_batch_read"):
                    # Read here, not with the fitted samples: the held panels would
                    # otherwise stay resident through the reduction.
                    with bank_rounds.phase() as bank_io:
                        held, _ = read_round_samples(bank_io, meta=meta, header=header, q_ids=ids,
                                                     partition_spec=read_spec,
                                                     sample_span=(held_lo, held_hi), fields=("Wc", "dWc_ds"))
                    pick_idx = tuple(i - held_lo for i in held_ids)
                    if pick_idx == tuple(range(held["Wc"].shape[1])):
                        held = (held["Wc"], held["dWc_ds"])
                    else:
                        pick = kernels.take(pick_idx)
                        held = tuple(pick(held[name]) for name in ("Wc", "dWc_ds"))
                    budget.live((*round_model, *round_signed, qi, inverse_sqrt, *held))
            if not lean_checks:
                with phase("moment_read"):
                    with moment_rounds.phase() as moment_io:
                        exact, _ = read_round_samples(moment_io, meta=meta, header=moment_header, q_ids=ids,
                                                      partition_spec=read_spec, fields=("M1", "M3"))
                    if held_omitted:
                        m1_dummy = _expand_sample_axis_program(exact["M1"].sharding)(exact["M1"])
                        held = (m1_dummy, m1_dummy)
                    budget.live((*round_model, *round_signed, qi, inverse_sqrt, *held,
                                 *exact.values()))
            with phase("passivity_held"):
                if lean_checks:
                    # Lean production certificate: matrix-free Lanczos spectral norm on
                    # V^{-1/2} (-W^c(i*eta)) V^{-1/2} directly in the round's current layout.
                    # Zero n x n eigensolve, zero held/M1/M3 disk reads or SUMMA GEMMs.
                    passive, held_errors, reciprocity, moment_defects = check_round(
                        round_model, round_signed, inverse_sqrt, None, None, qi,
                        real=real, nodes=[],
                        eta_ry=recipe["eta_ev"] / RYD_TO_EV,
                        mesh_xy=mesh_xy, eigh_plan=None, ordered=ordered,
                        room=None, all_live=all_rounds_full,
                        held_omitted=True, lean_checks=True)
                elif execution == 'face':
                    from lxkit import memory as _lx_mem
                    from gw.tangential_capacity import _local_eigenplan
                    from gw.tangential_execution import face4_to_batch
                    check_src = round_signed if (ordered and round_signed) else round_model
                    check_cols = int(check_src[0].shape[-1])
                    live_passivity = sum(_shard_bytes(a) for a in {
                        id(a): a for a in (
                            *budget.retained_panels, *round_model, *round_signed,
                            qi, inverse_sqrt, *held, *exact.values(),
                        )
                    }.values())
                    with _restored_ledger_room(ledger, live_passivity):
                        # Batch all `real` parents in parallel via rank-local round_checks
                        # when 1 <= real <= P and the batch check fits HBM; passivity itself
                        # is matrix-free Lanczos in both layouts (zero cuSOLVERMp eigh).
                        use_batch_check = False
                        batch_op_bytes = 0
                        if 1 <= int(real) <= int(mesh_xy.size):
                            batch_op_bytes = 16 * (
                                (3 + (0 if held_omitted else 2 * len(held_ids))) * n * n
                                + n * check_cols
                                + n * int(qi.shape[-1])
                            )
                            batch_row = ledger.preview(
                                resident_bytes_per_rank=live_passivity + batch_op_bytes,
                                workspace_bytes_per_rank=0, concurrent_with=upstream)
                            if batch_row['device_budget_status'] == 'PASS':
                                use_batch_check = (
                                    int(real) > 1
                                    or (int(n) <= 4096 and not (_lx_mem.force_distributed_la() and int(mesh_xy.size) > 1))
                                )
                        if use_batch_check:
                            _lx_mem.book(
                                _lx_mem.priced(
                                    batch_op_bytes,
                                    "batched local passivity check", increment=True,
                                ),
                                stage="spole.passivity_held",
                            )
                            b_src = tuple(distrib_la.batch_layout(a, mesh_xy) for a in check_src)
                            b_signed = b_src if (ordered and round_signed) else ()
                            b_inv = distrib_la.batch_layout(inverse_sqrt, mesh_xy)
                            b_moments = (distrib_la.batch_layout(exact["M1"], mesh_xy),
                                         distrib_la.batch_layout(exact["M3"], mesh_xy))
                            if held_omitted:
                                m1_b_dummy = _expand_sample_axis_program(b_moments[0].sharding)(b_moments[0])
                                b_held = (m1_b_dummy, m1_b_dummy)
                            else:
                                f4b = face4_to_batch(mesh_xy)
                                b_held = tuple(f4b(h) for h in held)
                            b_qi = distrib_la.batch_layout(qi, mesh_xy)
                            passive, held_errors, reciprocity, moment_defects = check_round(
                                b_src, b_signed, b_inv, b_held, b_moments, b_qi,
                                real=real, nodes=[_sample_point(recipe, i) for i in held_ids],
                                eta_ry=recipe["eta_ev"] / RYD_TO_EV,
                                mesh_xy=mesh_xy, eigh_plan=_local_eigenplan(mesh_xy, n),
                                ordered=ordered, room=None, all_live=False,
                                held_omitted=held_omitted)
                            del b_src, b_signed, b_inv, b_held, b_moments, b_qi
                        else:
                            passive, held_errors, reciprocity, moment_defects = check_round(
                                round_model, round_signed, inverse_sqrt, held, (exact["M1"], exact["M3"]), qi,
                                real=real, nodes=[_sample_point(recipe, i) for i in held_ids],
                                eta_ry=recipe["eta_ev"] / RYD_TO_EV,
                                mesh_xy=mesh_xy, eigh_plan=None, ordered=ordered,
                                room=None, all_live=all_rounds_full,
                                held_omitted=held_omitted)
                else:
                    passive, held_errors, reciprocity, moment_defects = check_round(
                        round_model, round_signed, inverse_sqrt, held, (exact["M1"], exact["M3"]), qi,
                        real=real, nodes=[_sample_point(recipe, i) for i in held_ids],
                        eta_ry=recipe["eta_ev"] / RYD_TO_EV,
                        mesh_xy=mesh_xy, eigh_plan=local_eigh, ordered=ordered,
                        room=None, all_live=all_rounds_full,
                        held_omitted=held_omitted)
                del inverse_sqrt, held, exact
            _tprog.step(note=f"{_r_pfx}passivity check" if lean_checks else f"{_r_pfx}passivity + held checks")
            with phase("gates"):
                for slot, q in enumerate(ids[:real]):
                    if not passive["passivity"][slot]:
                        from gw.tangential_gates import passivity_refusal
                        raise ValueError(passivity_refusal(
                            passive, slot, q, gates=gates, eta_ev=float(recipe["eta_ev"]),
                            ordered=ordered, gate_hash=recipe["gate_hash"]))
                    # The globally selected model is checked at the same held nodes after
                    # the common projection. Keep this intermediate parent's measured row.
                    if not ordered and not common_tail and reciprocity and not np.all(reciprocity["passed"][slot]):
                        raise ValueError(f"GATE tangential_model_reciprocity: got: { {k: v[slot].tolist() for k, v in reciprocity.items()} } at q={q}; want: model preserves transpose symmetry of symmetric held data; why: conjugate-port closure must survive reduction")
            with phase("receipts"):
                model_width = int(round_model[0].shape[-1])
                live_receipts = _live_panel_bytes(
                    *budget.retained_panels, *round_model, *round_signed, qi,
                )
                with _restored_ledger_room(ledger, live_receipts):
                    price = budget.plan(
                        model_width, phase="model",
                        lean_checks=bool(lean_checks),
                        coulomb_cached=True,
                    )
                counts = active.sum(axis=-1, dtype=np.int64)
                for slot, q in enumerate(ids[:real]):
                    row_of = lambda tree: {key: value[slot:slot + 1] for key, value in tree.items()}
                    row, measurements = build_construction_row(
                        (None, poles[slot:slot + 1], active[slot:slot + 1]), counts[slot:slot + 1],
                        dict(reduction=reductions[slot], zero=row_of(round_zero), passive=row_of(passive),
                             retained=row_of(round_retained),
                             moment_defects={name: row_of(value) for name, value in moment_defects.items()},
                             held=(
                                 [{"sample_id": sample_id, "Wc": None, "dWc_ds": None}
                                  for sample_id in held_ids]
                                 if held_omitted else
                                 [{"sample_id": sample_id, "Wc": float(held_errors[slot, 0, i]),
                                   "dWc_ds": float(held_errors[slot, 1, i])}
                                  for i, sample_id in enumerate(held_ids)]
                             ),
                             # Preserve the receipt's sample-major W,dW rows, each with one parent.
                             reciprocity={key: value[slot].T.reshape(-1, 1).tolist()
                                          for key, value in reciprocity.items()},
                             permutation=round_permutation[slot:slot + 1]),
                        span=(q, q + 1), roles=round_roles[slot], price=price, coulomb=coulomb[q],
                        native_queries=budget.native_queries, identity=identity,
                        gates=gates, nspinor=int(meta.nspinor), logical_n=logical_n,
                        ordered=ordered, odd_moments=odd_moments,
                        detail=bool(config.debug.sigma_freq_debug_output))
                    receipt = construction_receipt(
                        measurements, capacity=ledger,
                        capacity_entry_start=receipt_entry_start, ordered=ordered,
                        charge4=charge4)
                    receipt.update(identity=identity, constructor=row,
                                   recipe_version=recipe['recipe_version'], recipe_hash=recipe['recipe_hash'])
                    receipts[q] = receipt
                receipt_entry_start = len(ledger.entries)
            if common_tail:
                from gw.tangential_tail import close_trim_round, required_tail_counts, minimum_optical_widths
                with phase('common_tail_selection'):
                    cutoff2 = (recipe['tail_compression']['cutoff_ev'] / RYD_TO_EV)**2
                    low = (active & (poles <= cutoff2)).sum(axis=1)
                    original_low_counts.update((q, int(k)) for q, k in zip(ids[:real], low[:real]))
                    bank_gauge = np.asarray([trim.get(q, {}).get('applied', False) for q in ids])
                    # A checked parent is itself an exact zero-loss candidate. If its
                    # copied pole pairs already fill that width, no tail solve can win.
                    passed = np.asarray(reciprocity['passed'])[:real].reshape((real, -1)).all(axis=1)
                    parent_allowed.update(zip(ids[:real], passed))
                    allowed = np.asarray([parent_allowed[q] for q in ids])
                    compare = ~allowed | (low * np.where(bank_gauge, 2, 1) < counts)
                    round_signed = qi = vectors = None
                    required = counts.copy()
                    if np.any(compare[:real]):
                        budget.live(round_model)
                        trial, (trial_poles, trial_active) = close_trim_round(round_model, poles, active,
                            bank_gauge & compare, mesh=mesh_xy, local=execution == 'local',
                            budget=budget, row=model_row, column_extent=column_extent)
                        budget.live((*round_model, *trial))
                        trace_rank = required_tail_counts(trial, trial_poles, trial_active, recipe,
                            mesh=mesh_xy, local=execution == 'local', budget=budget,
                            row=model_row, column_extent=column_extent)
                        required = minimum_optical_widths(counts, np.where(compare, trace_rank, counts), allowed)
                        del trial, trial_poles, trial_active
                    required_counts.update((q, int(k)) for q, k in zip(ids[:real], required[:real]))
            if ordered_tail:
                with phase('ordered_optical_projection'):
                    del round_signed, qi, vectors
                    children = project_ordered_round(round_model, counts[:real], ids=ids[:real],
                        spec=ordered_spec, mesh=mesh_xy, budget=budget, ledger=ledger,
                        column_extent=column_extent, tolerance=recipe['multiplet_relative_tolerance'],
                        backend="auto")
                    for slot, (q, (child, info)) in enumerate(zip(ids[:real], children, strict=True)):
                        support_row = support['rows'][str(int(full_q[q]))]
                        upper = support_row['upper_ry']
                        parent_count = int(counts[slot])
                        parent_keep = supported_count(poles[slot], parent_count, upper)
                        before = info['delivered_count']
                        count = supported_count(np.asarray(child[1])[0], before, upper)
                        if count == 0:
                            raise ValueError(f'ordered_optical q={q}: no positive poles remain within the physical support')
                        if count < before:
                            from common.collectives import device_put_process_local_cached
                            args = (*child, device_put_process_local_cached(np.int32(count), NamedSharding(mesh_xy, P())))
                            program = compiled_for(mask_tail(mesh_xy), args)
                            budget.live((*round_model, *(a for other, _ in children for a in other), *args))
                            price_round(program, mesh_xy, ledger.price(ledger.entries[-1]))
                            child = program(*args)
                        info.update(delivered_count=count, support=dict(support_row, policy=POLICY,
                            relative_margin=RELATIVE_MARGIN, parent_above=parent_count-parent_keep,
                            projected_count=before, projected_above=before-count))
                        width = int(child[0].shape[-1])
                        delivered[q] = child
                        factors.append(child[0])
                        store_poles.append((child[1:], (1, width)))
                        store_counts.append(np.array([count], dtype=np.int64))
                        placed.append(q)
                        receipt = receipts[q]
                        row = receipt['constructor']
                        receipt['gate_operator'] = 'unreduced parent; delivered signed checks in delivered_ordered_pair'
                        row['ordered_optical'] = info
                        row['diagnostic_operator'] = 'unreduced parent except delivered K, J and storage'
                        row.update(K=[count], J=int(np.unique(np.asarray(child[1])[0,:count]).size),
                                   storage_bytes=count*(16*logical_n+8))
                    del children, round_model, reductions
                    ledger.live_stages = upstream
                    budget.retained_panels = retained_models()
                _tprog.step(note=f"{_r_pfx}ordered projection complete")
                continue
            stream_payload = None
            with phase("export_prepare"):
                # The sorted model is an active prefix: keep the round's widest K, then restore to the face.
                # On SC runs (tangential_k_capacity bound from map 0), hold a fixed padded round width in
                # carrier_history so round 0..R-1 and map 1..N reuse the exact same compiled export kernels.
                live_kmax = int(counts[:real].max())
                live_width = column_extent(live_kmax)
                sc_k_cap = getattr(meta, "tangential_k_capacity", None)
                if not common_tail and (sc_k_cap is not None or len(rounds) > 1):
                    export_key = ("scalar_export_width", logical_n, ordered, odd_moments)
                    cap_cols = int(round_model[0].shape[-1])
                    if keep_budget is not None:
                        cap_cols = min(cap_cols, int(keep_budget))
                    width = held_round_width(
                        live_width,
                        live_kmax,
                        column_extent=column_extent,
                        history=carrier_history(meta),
                        key=export_key,
                        headroom=SC_ROUND_HEADROOM if sc_k_cap is not None else 0.0,
                        max_width=column_extent(max(1, cap_cols)),
                        events=None if sc_k_cap is None else sc_k_cap.setdefault("_events", []),
                    )
                else:
                    width = live_width
                if common_tail:
                    # Keep this round in its solver layout until every physical q has voted.
                    from gw.tangential_directions import _cut_columns
                    factors.append(_cut_columns(round_model[0].sharding, int(width))(round_model[0]))
                    pair = tuple(_cut_columns(a.sharding, int(width))(a) for a in round_model[1:])
                    store_poles.append((pair, (int(real), int(width))))
                    del pair
                elif stream_to_file:
                    # Stream this round straight to disk (mirroring tangential_sectors) and
                    # release its device factors immediately so VRAM stays O(1 round) for large Q.
                    # Keep the export programs at fixed full_slots = len(ids) (P on local,
                    # face_batch on face) and slice partial tail rounds on host/writer so
                    # Round-40 tail rounds compile zero extra batch_to_face / store_pole_rows variants.
                    full_slots = len(ids)
                    full_slot_tuple = tuple(range(full_slots))
                    round_factor = _round_face_factor(
                        mesh_xy, round_model[0], full_slots, width, is_face_layout=(execution == 'face'))
                    public_full = canonical_factors(mesh_xy, full_slot_tuple)(round_factor)
                    del round_factor
                    poles_full, counts_full = _round_pole_rows_program(
                        mesh_xy, int(full_slots), int(width), full_slot_tuple,
                    )((vectors[0],), (vectors[1],))
                    stream_payload = (public_full, poles_full, counts_full, full_slot_tuple)
                    del public_full, poles_full, counts_full
                else:
                    factors.append(_round_face_factor(
                        mesh_xy, round_model[0], real, width, is_face_layout=(execution == 'face')))
                    pair = vectors
                    # The round's sorted poles stay on the device; the writer joins them there.
                    store_poles.append((pair, (int(real), int(width))))
                    del pair
                store_counts.append(counts[:real])
                placed += list(ids[:real])
                del round_model, round_signed, qi, reductions, vectors
            if stream_payload is not None:
                public_full, poles_full, counts_full, full_slot_tuple = stream_payload
                del stream_payload
                with phase("writer"):
                    from common.collectives import device_put_process_local
                    rep_sh = NamedSharding(mesh_xy, P())
                    for q0_s, q1_s, span_slots in _contiguous_q_spans(ids, real):
                        if span_slots == full_slot_tuple:
                            public_s, poles_s, counts_s = public_full, poles_full, counts_full
                        else:
                            idx_list = list(span_slots)
                            public_s = _slice_face_rows_host(public_full, span_slots, mesh_xy)
                            poles_s = device_put_process_local(
                                np.ascontiguousarray(np.asarray(jax.device_get(poles_full))[idx_list]), rep_sh)
                            counts_s = device_put_process_local(
                                np.ascontiguousarray(np.asarray(jax.device_get(counts_full))[idx_list]), rep_sh)
                        k_host_s = np.asarray(counts[:real], dtype=np.int64)[list(span_slots)]
                        store_header = write_tangential_model(
                            output, public_s, poles_s, k_host_s, q_span=(q0_s, q1_s),
                            meta=meta, tables=bank["tables"], recipe=recipe,
                            receipts={
                                "identity": identity,
                                "q_receipts": [receipts[q] for q in range(q0_s, q1_s)],
                            },
                            ordered=ordered, device_counts=counts_s,
                        )
                        if span_slots != full_slot_tuple:
                            del public_s, poles_s, counts_s
                del public_full, poles_full, counts_full
            if not common_tail and not ordered_tail:
                for q0_rel, q1_rel, _ in _contiguous_q_spans(ids, real):
                    if hasattr(bank["path"], "release_slab"):
                        bank["path"].release_slab((q0_rel, q1_rel))
                    if moments["path"] is not bank["path"] and hasattr(moments["path"], "release_slab"):
                        moments["path"].release_slab((q0_rel, q1_rel))
            ledger.live_stages = upstream
            budget.retained_panels = retained_models()
            if stream_to_file:
                from gw.tangential_capacity import _shard_bytes as _ret_shard_bytes
                _ret_end = sum(_ret_shard_bytes(a) for a in {id(a): a for a in budget.retained_panels}.values())
                _check_round_stationarity(
                    _r_idx,
                    stream_to_file=True,
                    retained_live=_ret_end,
                    factors_len=len(factors),
                    state=_stationarity_state,
                )
            _tprog.step(note=(f"{nq} {_q_tag} complete" if _r_idx + 1 == _n_rounds
                              else f"{_r_pfx}exported"))
    _all_k = np.concatenate([np.asarray(c, dtype=np.int64).reshape(-1) for c in store_counts]) if store_counts else np.array([], dtype=np.int64)
    _t_details: list[tuple[str, str]] = []
    if _all_k.size:
        _k_lo, _k_hi = int(_all_k.min()), int(_all_k.max())
        _k_span = str(_k_lo) if _k_lo == _k_hi else f"{_k_lo}-{_k_hi}"
        _n_fit = len(recipe["fit_ids"])
        _n_line = _n_fit - len(dense_fit)
        _fit_desc = (f"{_n_fit} fit supports: {_n_line} line + {len(dense_fit)} imag"
                     if _n_line > 0 else f"{_n_fit} fit supports")
        _t_details.append(("poles", f"{_k_span} real Ritz poles per q on {nq} {_q_tag} ({_fit_desc})"))
    # Surface passivity spectral bound, held-out accuracy (when measured), and Gram conditioning.
    if receipts:
        _wc_errs, _dwc_errs, _g_conds, _recip_vals, _pass_maxs = [], [], [], [], []
        _all_passive = True
        for _rc in receipts.values():
            if not isinstance(_rc, dict):
                continue
            _gates_list = _rc.get("gates")
            if isinstance(_gates_list, list):
                for _g in _gates_list:
                    if not isinstance(_g, dict):
                        continue
                    _gname = _g.get("name")
                    if _gname == "passivity":
                        if _g.get("status") not in (None, "PASS"):
                            _all_passive = False
                        _pv = _g.get("value")
                        if isinstance(_pv, dict) and "passivity_max" in _pv:
                            _pm = np.asarray(_pv["passivity_max"], dtype=np.float64)
                            if _pm.size and np.any(np.isfinite(_pm)):
                                _pass_maxs.append(float(np.nanmax(_pm)))
                    elif _gname == "model_reciprocity":
                        _rv_d = _g.get("value")
                        if isinstance(_rv_d, dict) and "model_relative" in _rv_d:
                            _rv = np.asarray(_rv_d["model_relative"], dtype=np.float64)
                            if _rv.size and np.any(np.isfinite(_rv)):
                                _recip_vals.append(float(np.nanmax(_rv)))
            _ctor = _rc.get("constructor")
            if isinstance(_ctor, dict):
                _gc = _ctor.get("condition")
                if _gc is not None:
                    _g_arr = np.asarray(_gc, dtype=np.float64)
                    if _g_arr.size and np.any(np.isfinite(_g_arr)):
                        _g_conds.append(float(np.nanmax(_g_arr)))
                for _h in (_ctor.get("held_W") or ()):
                    if isinstance(_h, dict):
                        if _h.get("Wc") is not None and np.isfinite(float(_h["Wc"])):
                            _wc_errs.append(float(_h["Wc"]))
                        if _h.get("dWc_ds") is not None and np.isfinite(float(_h["dWc_ds"])):
                            _dwc_errs.append(float(_h["dWc_ds"]))
        if _wc_errs or _dwc_errs:
            _h_s = []
            if _wc_errs:
                _h_s.append(f"W_c(z) {max(_wc_errs):.2e}")
            if _dwc_errs:
                _h_s.append(f"dW_c/ds {max(_dwc_errs):.2e}")
            _t_details.append(("held-out max", ", ".join(_h_s)))
        _pass_str = f"passivity {'PASS' if _all_passive else 'FAIL'}"
        if _pass_maxs:
            _pass_str += f" (max ||V^-1/2 W^c(i*eta) V^-1/2||_2 = {max(_pass_maxs):.4f} <= 1.0)"
        _cert_parts = [_pass_str]
        if _recip_vals:
            _cert_parts.append(f"reciprocity {max(_recip_vals):.2e}")
        if _g_conds:
            _cert_parts.append(f"Gram cond {max(_g_conds):.2e}")
        _t_details.append(("certificate", "; ".join(_cert_parts)))
    _tprog.finish(details=tuple(_t_details))
    if common_tail:
        from gw.tangential_tail import reduce_tail_round, tail_reciprocity_round
        from gw.tangential_recipe import reciprocity_row_verdict, gate_receipt
        from gw.tangential_gates import reciprocity_from_defects
        if sorted(required_counts) != list(range(nq)):
            raise ValueError("GATE common optical width: missing q in far-tail trace counts")
        target = max(required_counts.values())
        if target > logical_n:
            q = max(required_counts, key=required_counts.get)
            raise ValueError(f"Optical W at q={q} needs {target} symmetry-preserving columns. "
                             f"Its parent failed the held symmetry check and the storage limit is "
                             f"{logical_n} centroids. Use contour deformation for this energy window.")
        replicated = NamedSharding(mesh_xy, P())
        from common.collectives import device_put_process_local
        with phase('common_tail_projection'):
            for i, (ids, real, _) in enumerate(rounds):
                parent = (factors[i], *store_poles[i][0])
                budget.batch_width = len(ids)
                budget.retained_panels = retained_models(skip=i)
                model_row = budget.plan(parent[0].shape[-1], phase='model')
                budget.live(parent)
                poles, active = jax.device_get(
                    tuple(device_put_process_local(a, replicated) for a in parent[1:]))
                originals = active.sum(axis=1, dtype=np.int64)
                keep_parent = (originals <= target) & np.asarray([parent_allowed[q] for q in ids])
                real_factors = ~keep_parent & np.asarray([trim.get(q, {}).get('applied', False) for q in ids])
                model_defects = None
                if np.all(keep_parent[:real]):
                    child, bound = parent, np.zeros(len(ids))
                else:
                    trial, (poles, active) = close_trim_round(parent, poles, active, real_factors,
                        mesh=mesh_xy, local=execution == 'local', budget=budget,
                        row=model_row, column_extent=column_extent)
                    budget.live((*parent, *trial))
                    child, (poles, active), bound = reduce_tail_round(
                        trial, poles, active, recipe, target=target, mesh=mesh_xy, local=execution == 'local',
                        budget=budget, row=model_row, column_extent=column_extent)
                    del trial
                    model_defects = tail_reciprocity_round(child, [_sample_point(recipe, j) for j in held_ids],
                        mesh=mesh_xy, local=execution == 'local', budget=budget, row=model_row)
                counts = active[:real].sum(axis=1, dtype=np.int64)
                for slot, q in enumerate(ids[:real]):
                    count = int(counts[slot])
                    if not required_counts[q] <= count <= target:
                        raise ValueError(f"GATE common optical width: q={q} needs {required_counts[q]} "
                                         f"through {target} poles, got {count}")
                    gates_q = receipts[q]['gates']
                    loc = next(j for j, g in enumerate(gates_q) if g['name'] == 'model_reciprocity')
                    old_gate = gates_q[loc]
                    if not keep_parent[slot]:
                        exact = np.asarray(old_gate['value']['reference_relative'])
                        measured = model_defects[slot].reshape(exact.shape)
                        check = {k: np.asarray(v).tolist() for k, v in
                                 reciprocity_from_defects(measured, exact, gates=gates, xp=np).items()}
                        if not np.all(check['passed']):
                            raise ValueError(f"GATE tangential_model_reciprocity: delivered common-width "
                                             f"model fails held W/dW transpose symmetry at q={q}: {check}")
                        gates_q[loc] = gate_receipt('model_reciprocity', check, table=gates,
                            passed=reciprocity_row_verdict(check), reason='delivered common-width W and dW/ds at held nodes')
                    scope = 'delivered parent' if keep_parent[slot] else 'unreduced parent except delivered model_reciprocity'
                    receipts[q]['gate_operator'] = scope
                    row = receipts[q]['constructor']
                    parent_distinct, original_count = row['J'], int(row['K'][0])
                    row['diagnostic_operator'] = scope
                    row.update(K=[count], J=int(np.unique(poles[slot, active[slot]]).size),
                               storage_bytes=count*(16*logical_n + 8))
                    row['positive_tail'] = dict(parent_count=original_count,
                        kept_parent=bool(keep_parent[slot]), used_real_factors=bool(real_factors[slot]),
                        gram_input_count=original_count*(2 if real_factors[slot] else 1),
                        parent_low_count=original_low_counts[q],
                        copied_low_count=original_low_counts[q]*(2 if real_factors[slot] else 1),
                        trim_real_gauge=trim.get(q),
                        parent_distinct_poles=parent_distinct, minimum_count=required_counts[q],
                        common_target=target, delivered_count=count,
                        positive_branch_absolute_bound_ry=float(bound[slot]),
                        positive_branch_bound_method=('twice-parent-far-static-trace' if
                            recipe['tail_compression'].get('charge_criterion') else 'discarded-Hankel-sum'),
                        held_errors_passivity_moments_scope='delivered parent' if keep_parent[slot] else 'unreduced parent',
                        parent_reciprocity=old_gate, reciprocity_scope='delivered model')
                width = column_extent(int(target) if len(rounds) > 1 else int(counts.max()))
                factors[i] = _round_face_factor(
                    mesh_xy, child[0], real, width, is_face_layout=(execution == 'face'))
                store_poles[i] = (
                    tuple(device_put_process_local(a, replicated) for a in child[1:]),
                    (int(real), int(width)))
                store_counts[i] = counts
                del parent, child
                ledger.live_stages = upstream
            budget.retained_panels = retained_models()
    if ordered_tail:
        with phase('delivered_ordered_checks'):
            check_ordered_delivery(delivered, partners, receipts, bank=bank, moments=moments,
                header=header, moment_header=moment_header, meta=meta, config=coulomb_config,
                mesh=mesh_xy, budget=budget, ledger=ledger, recipe=recipe, gates=gates,
                column_extent=column_extent, backend="auto")
            ledger.live_stages = upstream
            del delivered
    _require_all_parents_placed(placed, nq)
    if stream_to_file:
        target, model_residence = output, dict(residence="file")
        budget.retained_panels = ()
        ledger.live_stages = upstream
    else:
        with phase("writer_stack"):
            order = np.argsort(placed)
            width = max(block.shape[-1] for block in factors)
            public_b = canonical_factors(mesh_xy, tuple(int(i) for i in order))(*factors)
            from gw.tangential_local import store_pole_rows
            store_poles, store_device_counts = store_pole_rows(
                mesh_xy, tuple(b for _, b in store_poles), int(width), tuple(int(i) for i in order))(
                tuple(p for (p, _), _ in store_poles), tuple(a for (_, a), _ in store_poles))
            budget.retained_panels = ()
            from gw.tangential_capacity import _shard_bytes as _ws_shard_bytes
            ledger.reserve(
                "writer_stack",
                resident_bytes_per_rank=2 * _ws_shard_bytes(public_b),
                workspace_bytes_per_rank=0,
                concurrent_with=upstream,
                runs_in="spole.writer_stack",
            )
            budget.live((public_b,))
            factors = None
        with phase("writer"):
            target, model_residence = output, dict(residence="file")
            if residence is not None:
                resident, model_residence = residence(nq, width)
                if resident is not None:
                    target = resident
                    ledger.live_stages = (*ledger.live_stages, model_residence["stage"])
            store_header = write_tangential_model(
                target, public_b, store_poles,
                np.concatenate(store_counts)[order], q_span=(0, nq), meta=meta, tables=bank["tables"], recipe=recipe,
                receipts={"identity": identity, "q_receipts": [receipts[q] for q in range(nq)]}, ordered=ordered,
                device_counts=store_device_counts)
            ledger.live_stages = upstream
            del public_b
    with phase("return"):
        # Stage walls summed over the rounds (host clock; a stage that only
        # dispatches lends its device time to the next stage that reads back).
        seconds = {name: round(value, 3) for name, value in walls.items()}
        seconds["rounds"] = len(rounds)
        return {"q_receipts": [receipts[q] for q in range(nq)], "model_header": store_header,
                "model": target if model_residence.get("stage") else str(output),
                "model_residence": model_residence,
                "capacity": ledger.receipt(),
                "identity": identity, "status": "CONSTRUCTED", "seconds": seconds,
                "execution": dict(mode=execution, **execution_receipt)}
