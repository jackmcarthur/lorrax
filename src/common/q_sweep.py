"""Canonical staged q-sweep engine, batch-width sizer, and sharded face-q primitives.

Single owner for Food Web 1 across GW Dyson, ISDF metric factorization,
mu-batched V_q contraction, Coulomb wedge packing, tangential static W0,
and MPA/PPM pole packing:

* :func:`choose_q_batch_width` — room-sized ``B_q = k * P`` for ``ROUTE_BATCH_RESHARD``
* :func:`slice_face_q`, :func:`pad_face_q`, :func:`concat_face_q`,
  :func:`update_face_q`, :func:`copy_face_q` — cached zero-collective face-q programs
* :func:`allocate_q_spill_output` — unified disk-vs-host spill policy + scratch resolution
* :func:`staged_q_sweep` — unified 1-q / ``k*P`` sweep with F-vacation, session
  management, full-chunk disk prefetch, tail-to-``P`` padding, PJRT 512 MiB
  pinned-burst flush guard, donated-retry reload, and deadlock-immune cleanup.
"""
from __future__ import annotations

import contextlib
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives, timing

_FACE_SPEC = P(None, "x", "y")
_BATCH_SPEC = P(("x", "y"), None, None)


def _is_replicated_ragged(arr, mesh_xy) -> bool:
    sh = getattr(arr, "sharding", None)
    if not getattr(sh, "is_fully_replicated", False) or arr.ndim < 3:
        return False
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    return bool((int(arr.shape[1]) % px) or (int(arr.shape[2]) % py))


def is_writable_q_spill(obj) -> bool:
    """True when ``obj`` is a writable :class:`QSpillBase` (not a read-only row view)."""
    return bool(
        collectives.is_q_spill(obj)
        and not hasattr(obj, "_backing")
        and not hasattr(obj, "_refuse_write")
    )


def writer_d2h_done_on_submit(writer) -> bool:
    """True when ``writer.submit()`` finishes GPU D2H synchronously (host-only async I/O)."""
    if writer is None:
        return True
    flag = getattr(writer, "d2h_done_on_submit", None)
    if flag is not None:
        return bool(flag)
    pw = getattr(writer, "_posix_writer", None)
    return bool(getattr(pw, "d2h_done_on_submit", False)) if pw is not None else False


_ZERO_ROOM_WARNED: set[tuple] = set()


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
                import logging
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
        from distrib_la import analytic_op_bytes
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


@lru_cache(maxsize=64)
def _slice_face_q_program(mesh_xy, width: int, replicated: bool = False):
    w_i = int(width)
    spec = P() if replicated else _FACE_SPEC

    def _local(arr, q0):
        return jax.lax.dynamic_slice_in_dim(arr, q0, w_i, axis=0)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh_xy, in_specs=(spec, P()), out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


def slice_face_q(arr, q0: int, width: int, mesh_xy):
    """Cached zero-comm axis-0 slice ``arr[q0:q0 + width]`` on ``P(None, 'x', 'y')``."""
    rep = _is_replicated_ragged(arr, mesh_xy)
    q0_dev = collectives.device_put_process_local_cached(np.int32(q0), NamedSharding(mesh_xy, P()))
    return _slice_face_q_program(mesh_xy, int(width), rep)(arr, q0_dev)


@lru_cache(maxsize=64)
def _pad_face_q_program(mesh_xy, pad_n: int, mode: str, replicated: bool = False):
    p_i = int(pad_n)
    spec = P() if replicated else _FACE_SPEC
    if mode not in ("zero", "edge"):
        raise ValueError(f"pad_face_q: unsupported mode {mode!r}; expected 'zero' or 'edge'")

    def _local(arr):
        pad_w = ((0, p_i),) + ((0, 0),) * (arr.ndim - 1)
        return jnp.pad(arr, pad_w, mode=("constant" if mode == "zero" else "edge"))

    return jax.jit(
        jax.shard_map(_local, mesh=mesh_xy, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


def pad_face_q(arr, target_b: int, mesh_xy, *, mode: str = "zero"):
    """Cached zero-comm axis-0 padding of ``arr`` to ``target_b`` (``'zero'`` or ``'edge'``)."""
    pad_n = int(target_b) - int(arr.shape[0])
    if pad_n <= 0:
        return arr
    return _pad_face_q_program(mesh_xy, pad_n, str(mode), _is_replicated_ragged(arr, mesh_xy))(arr)


@lru_cache(maxsize=16)
def _copy_face_q_program(mesh_xy, replicated: bool = False):
    spec = P() if replicated else _FACE_SPEC
    return jax.jit(
        jax.shard_map(lambda a: jnp.copy(a), mesh=mesh_xy, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


def copy_face_q(arr, mesh_xy):
    """Cached zero-comm sharded copy of a face-q array on ``P(None, 'x', 'y')``."""
    return _copy_face_q_program(mesh_xy, _is_replicated_ragged(arr, mesh_xy))(arr)


@lru_cache(maxsize=16)
def _update_face_q_program(mesh_xy, replicated: bool = False):
    spec = P() if replicated else _FACE_SPEC

    def _local(arr, sl, q0):
        return jax.lax.dynamic_update_slice_in_dim(arr, sl, q0, axis=0)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh_xy, in_specs=(spec, spec, P()), out_specs=spec, check_vma=False),
        donate_argnums=(0,),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


def update_face_q(arr, slice_q, q0: int, mesh_xy):
    """Cached donated in-place axis-0 update ``arr[q0:q0 + w] = slice_q`` on ``P(None, 'x', 'y')``."""
    rep = _is_replicated_ragged(arr, mesh_xy)
    q0_dev = collectives.device_put_process_local_cached(np.int32(q0), NamedSharding(mesh_xy, P()))
    return _update_face_q_program(mesh_xy, rep)(arr, slice_q, q0_dev)


@lru_cache(maxsize=32)
def _concat_face_q_program(mesh_xy, n_parts: int, replicated: bool = False):
    del n_parts
    spec = P() if replicated else _FACE_SPEC

    def _local(*parts):
        return jnp.concatenate(parts, axis=0)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh_xy, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


def concat_face_q(parts, mesh_xy, *, release_parts: bool = False):
    """Cached sharded axis-0 concatenation of face-q arrays (fan-in bounded to <= 16 args)."""
    cur = list(parts)
    if not cur:
        raise ValueError("concat_face_q requires at least one array")
    rep = _is_replicated_ragged(cur[0], mesh_xy)
    if len(cur) == 1:
        return cur[0] if release_parts else _copy_face_q_program(mesh_xy, rep)(cur[0])
    owns_cur = bool(release_parts)
    while len(cur) > 1:
        nxt: list = []
        try:
            for i in range(0, len(cur), 16):
                grp = cur[i : i + 16]
                if len(grp) == 1:
                    nxt.append(grp[0])
                    continue
                merged = _concat_face_q_program(mesh_xy, len(grp), rep)(*grp)
                if owns_cur:
                    for el in grp:
                        if el is not merged:
                            collectives.release_host_spill(el)
                nxt.append(merged)
        except BaseException:
            for el in nxt:
                collectives.release_host_spill(el)
            if owns_cur:
                for el in cur:
                    collectives.release_host_spill(el)
            raise
        cur = nxt
        owns_cur = True
    return cur[0]


def allocate_q_spill_output(
    shape,
    dtype,
    sharding,
    *,
    qm_bytes: float | None = None,
    live_host_bytes: float = 0.0,
    host_fraction: float = 0.75,
    force_disk: bool | None = None,
    source_hint=None,
    scratch_dir: str | None = None,
    tag: str = "qspill",
    preallocate: bool = False,
):
    """Allocate a :class:`QDiskSpill` or :class:`QHostSpill` via unified 3-tier policy."""
    shape_t = tuple(int(s) for s in shape)
    dt = np.dtype(dtype)
    mesh = getattr(sharding, "mesh", None)
    ranks = max(1, int(mesh.size)) if mesh is not None else 1
    if qm_bytes is None:
        qm_bytes = float(math.prod(shape_t) * int(dt.itemsize)) / float(ranks)

    if force_disk is not None:
        use_disk = bool(force_disk)
    else:
        from distrib_la import mesh_is_cpu
        is_cpu = bool(mesh is not None and mesh_is_cpu(mesh))
        pol = collectives.disk_q_spill_policy()
        tpin = collectives.tier_pin_policy()
        if pol == "on":
            use_disk = True
        elif pol == "off" or is_cpu or tpin in ("gpu", "host"):
            use_disk = False
        else:
            from common.gpu_utils import host_bytes_per_process
            n_loc = max(1, len(mesh.local_devices)) if mesh is not None else 1
            hcap = float(host_bytes_per_process(float(host_fraction))) / float(n_loc)
            use_disk = collectives.should_use_disk_q_spill(
                qm_bytes=float(qm_bytes),
                host_budget_bytes=hcap,
                live_host_bytes=float(live_host_bytes),
                is_cpu=is_cpu,
            )

    if use_disk:
        hints = (
            tuple(source_hint) if isinstance(source_hint, (tuple, list))
            else ((source_hint,) if source_hint is not None else ())
        )
        sdir = collectives.resolve_scratch_dir(scratch_dir, *hints)
        return collectives.allocate_q_disk_spill(
            shape_t, dt, sharding, scratch_dir=sdir, tag=str(tag),
        )
    return collectives.allocate_q_host_spill(
        shape_t, dt, sharding, preallocate=bool(preallocate),
    )


def _prefetch_chunk(inp, next_qs: list[int]) -> None:
    if inp is None or not next_qs:
        return
    base = getattr(inp, "_source", inp)
    base = getattr(base, "_backing", base)
    if len(next_qs) > 1:
        scratch = getattr(base, "_scratch", None)
        stride = int(getattr(base, "slot_stride_bytes", 0) or 0)
        if scratch is not None and stride > 0 and hasattr(scratch, "advise_willneed"):
            if not getattr(scratch, "closed", False) and getattr(scratch, "fd", None) is not None:
                map_fn = getattr(inp, "_backing_index", None) or getattr(inp, "_map_q", None)
                ranges = tuple(
                    (int(map_fn(q) if callable(map_fn) else q) * stride, stride)
                    for q in next_qs[1:]
                )
                scratch.advise_willneed(ranges, max_bytes=int(collectives.PINNED_BURST_FLUSH_BYTES))
    pf = getattr(inp, "prefetch", None)
    if callable(pf):
        pf(int(next_qs[0]))


def _read_input_chunk(inp, q_chunk: list[int], mesh_xy):
    if inp is None:
        return None, False
    qn = len(q_chunk)
    is_contig = (qn == 1) or (q_chunk == list(range(q_chunk[0], q_chunk[0] + qn)))
    if hasattr(inp, "read_q_span"):
        if is_contig:
            arr = inp.read_q_span(q_chunk[0], q_chunk[-1] + 1, mesh_xy)
            owned = (not getattr(inp, "is_resident", False)) or (arr is not getattr(inp, "source", None))
            return arr, owned
        parts = [inp.read_1q(q_i, mesh_xy) for q_i in q_chunk]
        return concat_face_q(parts, mesh_xy, release_parts=True), True
    if collectives.is_host_spill(inp):
        if is_contig:
            return collectives.slice_host_spill(inp, q_chunk[0], q_chunk[-1] + 1), True
        parts = [collectives.slice_host_spill(inp, q_i, q_i + 1) for q_i in q_chunk]
        return concat_face_q(parts, mesh_xy, release_parts=True), True
    if is_contig:
        return slice_face_q(inp, q_chunk[0], qn, mesh_xy), True
    parts = [slice_face_q(inp, q_i, 1, mesh_xy) for q_i in q_chunk]
    return concat_face_q(parts, mesh_xy, release_parts=True), True


def _release_input_chunk(inp, q_chunk: list[int]) -> None:
    if inp is None or not collectives.is_q_spill(inp):
        return
    qn = len(q_chunk)
    if qn == 1 or q_chunk == list(range(q_chunk[0], q_chunk[0] + qn)):
        collectives.release_q_slice(inp, q_chunk[0], q_chunk[-1] + 1)
    else:
        for q_i in q_chunk:
            collectives.release_q_slice(inp, q_i, q_i + 1)


def _trim_if_padded(arr, qn: int, target_b: int, mesh_xy):
    if target_b <= qn or not isinstance(arr, jax.Array) or arr.is_deleted():
        return arr
    if int(arr.shape[0]) != int(target_b):
        return arr
    spec = getattr(getattr(arr, "sharding", None), "spec", None)
    if spec == _BATCH_SPEC:
        return arr
    trimmed = slice_face_q(arr, 0, qn, mesh_xy)
    if trimmed is not arr:
        collectives.release_host_spill(arr)
    return trimmed


def staged_q_sweep(
    q_indices,
    *,
    mesh_xy,
    batch_q: int = 1,
    pad_mode: str = "zero",
    inputs=(),
    consume_inputs=frozenset(),
    outputs=(),
    step_fn=None,
    on_chunk_done=None,
    wfns=None,
    vacate_peak_bytes: float | None = None,
    vacate_label: str = "",
    vacate_threshold: float = 0.85,
    force_vacate: bool | None = None,
    overlap_d2h: bool = True,
    async_writer=None,
    progress_title: str | None = None,
    timing_prefix: str | None = None,
    flush_before_h2d_hint: bool = False,
    pinned_burst_bytes: int | None = None,
    cleanup_outputs_on_error: bool = True,
) -> None:
    """Unified 1-q / ``k * P`` staged sweep over ``q_indices`` with spill & F-vacation lifecycle."""
    if step_fn is None:
        raise ValueError("staged_q_sweep requires step_fn")
    q_list = [int(q) for q in q_indices]
    nq = len(q_list)
    b_q = max(1, int(batch_q))
    p_size = max(1, int(mesh_xy.size))
    inputs_t = tuple(inputs)
    outputs_t = tuple(outputs)
    n_outs = len(outputs_t)
    consume_set = frozenset(int(i) for i in consume_inputs)
    disk_outs = [o for o in outputs_t if o is not None and collectives.is_disk_spill(o)]

    max_slice_bytes = 0
    for obj in inputs_t + outputs_t:
        if obj is not None and hasattr(obj, "shape") and len(obj.shape) >= 2:
            dt = np.dtype(getattr(obj, "dtype", np.complex128))
            sb = int(math.prod(int(s) for s in obj.shape[1:])) * int(dt.itemsize) // p_size
            if sb > max_slice_bytes:
                max_slice_bytes = sb

    def _tsec(suffix: str):
        return timing.section(f"{timing_prefix}_{suffix}") if timing_prefix else contextlib.nullcontext()

    def _target_b_for(qn: int) -> int:
        if b_q <= 1 or qn >= b_q:
            return qn
        if b_q > p_size and qn <= p_size:
            return min(b_q, -(-qn // p_size) * p_size)
        return b_q

    try:
        with contextlib.ExitStack() as stack:
            if wfns is not None and (vacate_peak_bytes is not None or force_vacate is True):
                from gw.screening import vacate_psi_faces_for_class2
                stack.enter_context(vacate_psi_faces_for_class2(
                    wfns, mesh_xy,
                    estimated_peak_with_f=float(vacate_peak_bytes or 0.0),
                    stage_label=vacate_label or "staged q sweep",
                    threshold=float(vacate_threshold),
                    _force=force_vacate,
                ))
            seen_sess: set[int] = set()
            for inp in inputs_t:
                if inp is not None and id(inp) not in seen_sess and hasattr(inp, "open_session"):
                    seen_sess.add(id(inp))
                    stack.enter_context(inp.open_session(q_order=q_list))

            if async_writer is not None:
                for ds in disk_outs:
                    if hasattr(async_writer, "register_disk_spill"):
                        async_writer.register_disk_spill(ds)
                writer = async_writer
            elif any(o is not None for o in outputs_t):
                writer = stack.enter_context(collectives.AsyncQHostWriter(disk_spills=disk_outs))
            else:
                writer = None

            d2h_done = writer_d2h_done_on_submit(writer)
            burst_thresh = (
                int(collectives.PINNED_BURST_FLUSH_BYTES)
                if pinned_burst_bytes is None else int(pinned_burst_bytes)
            )
            flush_before_h2d = (writer is not None) and (not d2h_done) and (
                (b_q * max_slice_bytes >= burst_thresh)
                or bool(flush_before_h2d_hint)
            )
            flush_before_solve = (writer is not None) and (not d2h_done) and (not flush_before_h2d)

            prog = None
            if progress_title and nq >= 1:
                from common.progress import LoopProgress
                prog = LoopProgress(
                    nq, title=progress_title, item_name="q-point",
                    max_updates=min(nq, 10), quiet_single=True,
                ).start()

            if nq > 0:
                first_qs = q_list[: min(nq, b_q)]
                for inp in inputs_t:
                    _prefetch_chunk(inp, first_qs)

            try:
                for start in range(0, nq, b_q):
                    stop = min(nq, start + b_q)
                    q_chunk = q_list[start:stop]
                    pos_chunk = list(range(start, stop))
                    qn = len(q_chunk)
                    target_b = _target_b_for(qn)

                    if flush_before_h2d and start > 0:
                        with _tsec("d2h"):
                            writer.flush()

                    chunk_in: list = []
                    owned_in: list[bool] = []
                    out_list: list = []
                    try:
                        with _tsec("h2d"):
                            for inp in inputs_t:
                                raw, owns = _read_input_chunk(inp, q_chunk, mesh_xy)
                                if raw is not None and target_b > qn:
                                    padded = pad_face_q(raw, target_b, mesh_xy, mode=pad_mode)
                                    if owns and padded is not raw:
                                        collectives.release_host_spill(raw)
                                    raw, owns = padded, True
                                chunk_in.append(raw)
                                owned_in.append(owns)
                        if stop < nq:
                            next_qs = q_list[stop : min(nq, stop + b_q)]
                            for inp in inputs_t:
                                _prefetch_chunk(inp, next_qs)
                        if flush_before_solve and start > 0:
                            with _tsec("d2h"):
                                writer.flush()

                        def _reload(idx: int | None = None, _qc=q_chunk, _tb=target_b, _qn=qn):
                            def _one(i: int):
                                r, o = _read_input_chunk(inputs_t[i], _qc, mesh_xy)
                                if r is not None and _tb > _qn:
                                    pd = pad_face_q(r, _tb, mesh_xy, mode=pad_mode)
                                    if o and pd is not r:
                                        collectives.release_host_spill(r)
                                    return pd
                                return r
                            if idx is not None:
                                return _one(int(idx))
                            return tuple(_one(i) for i in range(len(inputs_t)))

                        raw_out = step_fn(tuple(chunk_in), q_chunk, pos_chunk, _reload)

                        if n_outs == 0:
                            trimmed_out = (
                                jax.tree.map(lambda a: _trim_if_padded(a, qn, target_b, mesh_xy), raw_out)
                                if (target_b > qn and raw_out is not None) else raw_out
                            )
                            out_leaves = jax.tree.leaves(trimmed_out)
                            out_ids = {id(x) for x in out_leaves}
                            for arr, owns in zip(chunk_in, owned_in):
                                if owns and arr is not None and id(arr) not in out_ids:
                                    collectives.release_host_spill(arr)
                            chunk_in.clear()
                            owned_in.clear()
                            for idx in consume_set:
                                _release_input_chunk(inputs_t[idx], q_chunk)
                            if on_chunk_done is not None:
                                out_list = list(out_leaves)
                                on_chunk_done(trimmed_out, q_chunk, pos_chunk)
                                out_list.clear()
                            elif trimmed_out is not None:
                                for x in out_leaves:
                                    collectives.release_host_spill(x)
                        else:
                            out_list = [raw_out] if n_outs == 1 else list(raw_out)
                            if target_b > qn:
                                out_list = [_trim_if_padded(o, qn, target_b, mesh_xy) for o in out_list]
                            out_ids = {id(o) for o in out_list if o is not None}
                            for arr, owns in zip(chunk_in, owned_in):
                                if owns and arr is not None and id(arr) not in out_ids:
                                    collectives.release_host_spill(arr)
                            chunk_in.clear()
                            owned_in.clear()
                            for idx in consume_set:
                                _release_input_chunk(inputs_t[idx], q_chunk)
                            if on_chunk_done is not None:
                                cb_in = out_list[0] if n_outs == 1 else tuple(out_list)
                                cb_res = on_chunk_done(cb_in, q_chunk, pos_chunk)
                                if cb_res is not None:
                                    new_list = [cb_res] if n_outs == 1 else list(cb_res)
                                    new_ids = {id(x) for x in new_list if x is not None}
                                    for old in out_list:
                                        if old is not None and id(old) not in new_ids:
                                            collectives.release_host_spill(old)
                                    out_list = new_list
                            for oi, (out_spill, out_arr) in enumerate(zip(outputs_t, out_list)):
                                out_list[oi] = None
                                if out_spill is not None and out_arr is not None:
                                    with _tsec("d2h"):
                                        writer.submit(
                                            out_spill, pos_chunk[0], out_arr,
                                            delete=True, overlap=bool(overlap_d2h),
                                        )
                                elif out_arr is not None:
                                    collectives.release_host_spill(out_arr)
                    except BaseException:
                        for arr, owns in zip(chunk_in, owned_in):
                            if owns and arr is not None:
                                collectives.release_host_spill(arr)
                        for o in out_list:
                            if o is not None:
                                collectives.release_host_spill(o)
                        raise

                    if prog is not None:
                        prog.step(
                            count=qn,
                            note=(f"q {pos_chunk[0] + 1}..{pos_chunk[-1] + 1} / {nq}" if qn > 1 else None),
                        )

                if writer is not None:
                    with _tsec("d2h"):
                        writer.flush()
                for ds in disk_outs:
                    if not getattr(ds, "closed", False):
                        ds.flush(agree=True)
                if prog is not None:
                    prog.finish()
            except BaseException:
                if writer is not None:
                    writer.discard()
                raise
    except BaseException:
        if cleanup_outputs_on_error:
            for o in outputs_t:
                if o is not None and collectives.is_q_spill(o):
                    collectives.release_host_spill(o)
        raise


__all__ = [
    "allocate_q_spill_output",
    "choose_q_batch_width",
    "concat_face_q",
    "copy_face_q",
    "is_writable_q_spill",
    "pad_face_q",
    "slice_face_q",
    "staged_q_sweep",
    "update_face_q",
    "writer_d2h_done_on_submit",
]
