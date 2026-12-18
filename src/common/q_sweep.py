"""Canonical staged q-sweep engine, batch-width sizer, and sharded face-q primitives.

Single owner for Food Web 1 across GW Dyson, ISDF metric factorization,
mu-batched V_q contraction, Coulomb wedge packing, tangential static W0,
and MPA/PPM pole packing:

* :func:`choose_q_batch_width` — room-sized ``B_q = k * P`` for ``ROUTE_BATCH_RESHARD``
  (delegated downhill to L3 :mod:`common.stage_plan`)
* :func:`slice_face_q`, :func:`pad_face_q`, :func:`concat_face_q`,
  :func:`update_face_q`, :func:`copy_face_q` — cached zero-collective face-q programs
  (delegated downhill to L3 :mod:`common.q_store`)
* :func:`allocate_q_spill_output` — unified disk-vs-host spill policy + scratch resolution
* :func:`staged_q_sweep` — unified 1-q / ``k*P`` sweep natively supporting
  :class:`common.q_store.QStore` (``DeviceQStore``, ``HostQStore``, ``DiskQStore``,
  ``Hdf5ReadOnlyQStore``, ``QStoreRowView``) as well as raw ``jax.Array``,
  ``QHostSpill``, ``QDiskSpill``, and ``VSource`` inputs & outputs.
"""
from __future__ import annotations

import contextlib
import math

import jax
import numpy as np
from jax.sharding import PartitionSpec as P

from common import collectives, q_store, stage_plan, timing

_FACE_SPEC = P(None, "x", "y")
_BATCH_SPEC = P(("x", "y"), None, None)

# Share the exact warning-dedup set and canonical batch sizer with L3 stage_plan.
_ZERO_ROOM_WARNED = stage_plan._ZERO_ROOM_WARNED
choose_q_batch_width = stage_plan.choose_q_batch_width


def _is_replicated_ragged(arr, mesh_xy) -> bool:
    return q_store._is_replicated_ragged(arr, mesh_xy)


def is_writable_q_spill(obj) -> bool:
    """True when ``obj`` is a writable spill container or non-device writable :class:`QStore`."""
    if q_store.is_q_store(obj):
        return bool(obj.writable and obj.tier != "device")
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


def _slice_face_q_program(mesh_xy, width: int, replicated: bool = False):
    spec = P() if replicated else _FACE_SPEC
    return q_store._slice_q_program(mesh_xy, spec, int(width))


def slice_face_q(arr, q0: int, width: int, mesh_xy):
    """Cached zero-comm axis-0 slice ``arr[q0:q0 + width]`` on ``P(None, 'x', 'y')``."""
    return q_store.slice_q_span(arr, q0, width, mesh_xy)


def _pad_face_q_program(mesh_xy, pad_n: int, mode: str, replicated: bool = False):
    spec = P() if replicated else _FACE_SPEC
    return q_store._pad_q_program(mesh_xy, spec, int(pad_n), str(mode))


def pad_face_q(arr, target_b: int, mesh_xy, *, mode: str = "zero"):
    """Cached zero-comm axis-0 padding of ``arr`` to ``target_b`` (``'zero'`` or ``'edge'``)."""
    return q_store.pad_q_array(arr, target_b, mesh_xy, mode=mode)


def _copy_face_q_program(mesh_xy, replicated: bool = False):
    spec = P() if replicated else _FACE_SPEC
    return q_store._copy_q_program(mesh_xy, spec)


def copy_face_q(arr, mesh_xy):
    """Cached zero-comm sharded copy of a face-q array on ``P(None, 'x', 'y')``."""
    return q_store.copy_q_array(arr, mesh_xy)


def _update_face_q_program(mesh_xy, replicated: bool = False):
    spec = P() if replicated else _FACE_SPEC
    return q_store._update_q_program(mesh_xy, spec)


def update_face_q(arr, slice_q, q0: int, mesh_xy):
    """Cached donated in-place axis-0 update ``arr[q0:q0 + w] = slice_q`` on ``P(None, 'x', 'y')``."""
    return q_store.update_q_span(arr, slice_q, q0, mesh_xy)


def _concat_face_q_program(mesh_xy, n_parts: int, replicated: bool = False):
    spec = P() if replicated else _FACE_SPEC
    return q_store._concat_q_program(mesh_xy, spec, int(n_parts))


def concat_face_q(parts, mesh_xy, *, release_parts: bool = False):
    """Cached sharded axis-0 concatenation of face-q arrays (fan-in bounded to <= 16 args)."""
    return q_store.concat_q_arrays(parts, mesh_xy, release_parts=release_parts)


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
    as_q_store: bool = False,
    tier: str | None = None,
):
    """Allocate a :class:`QDiskSpill`, :class:`QHostSpill`, or :class:`QStore` via unified 3-tier policy."""
    shape_t = tuple(int(s) for s in shape)
    dt = np.dtype(dtype)
    if tier is not None:
        hints = (
            tuple(source_hint) if isinstance(source_hint, (tuple, list))
            else ((source_hint,) if source_hint is not None else ())
        )
        sdir = collectives.resolve_scratch_dir(scratch_dir, *hints)
        store = q_store.allocate_q_store(
            shape_t, dt, sharding, tier=tier, scratch_dir=sdir, tag=str(tag), preallocate=bool(preallocate),
        )
        return store if as_q_store else store.raw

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
            local_use_disk = collectives.should_use_disk_q_spill(
                qm_bytes=float(qm_bytes),
                host_budget_bytes=hcap,
                live_host_bytes=float(live_host_bytes),
                is_cpu=is_cpu,
            )
            if collectives.process_count() > 1:
                gathered = np.asarray(
                    collectives.all_gather_processes(
                        np.asarray(int(bool(local_use_disk)), dtype=np.int8)
                    )
                )
                use_disk = bool(np.any(gathered))
            else:
                use_disk = bool(local_use_disk)

    if use_disk:
        hints = (
            tuple(source_hint) if isinstance(source_hint, (tuple, list))
            else ((source_hint,) if source_hint is not None else ())
        )
        sdir = collectives.resolve_scratch_dir(scratch_dir, *hints)
        spill = collectives.allocate_q_disk_spill(
            shape_t, dt, sharding, scratch_dir=sdir, tag=str(tag),
        )
        return q_store.wrap_q_store(spill) if as_q_store else spill
    spill = collectives.allocate_q_host_spill(
        shape_t, dt, sharding, preallocate=bool(preallocate),
    )
    return q_store.wrap_q_store(spill) if as_q_store else spill


def _prefetch_chunk(inp, next_qs: list[int]) -> None:
    if inp is None or not next_qs:
        return
    if q_store.is_q_store(inp):
        inp.prefetch(next_qs)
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
    if q_store.is_q_store(inp):
        if is_contig:
            arr = inp.get_device(q_chunk[0], q_chunk[-1] + 1, mesh_xy=mesh_xy)
            owned = (not inp.is_resident) or (arr is not inp.raw)
            return arr, owned
        parts = [inp.get_device(q_i, q_i + 1, mesh_xy=mesh_xy) for q_i in q_chunk]
        return concat_face_q(parts, mesh_xy, release_parts=True), True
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
    if inp is None:
        return
    if q_store.is_q_store(inp):
        qn = len(q_chunk)
        if qn == 1 or q_chunk == list(range(q_chunk[0], q_chunk[0] + qn)):
            inp.release_slot(q_chunk[0], q_chunk[-1] + 1)
        else:
            for q_i in q_chunk:
                inp.release_slot(q_i, q_i + 1)
        return
    if not collectives.is_q_spill(inp):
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


def _is_disk_output(obj) -> bool:
    if obj is None:
        return False
    if q_store.is_q_store(obj):
        return bool(obj.tier == "disk" and obj.writable)
    return bool(collectives.is_disk_spill(obj))


def _raw_disk_spill(obj):
    return obj.raw if q_store.is_q_store(obj) else obj


def _needs_async_host_writer(obj) -> bool:
    if obj is None:
        return False
    if q_store.is_q_store(obj):
        return bool(obj.tier != "device")
    return True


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
    disk_outs = [o for o in outputs_t if _is_disk_output(o)]
    raw_disk_outs = [_raw_disk_spill(o) for o in disk_outs]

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
                registered = False
                for ds in raw_disk_outs:
                    if hasattr(async_writer, "register_disk_spill"):
                        async_writer.register_disk_spill(ds)
                        registered = True
                if raw_disk_outs and not registered:
                    stack.enter_context(collectives.AsyncQHostWriter(disk_spills=raw_disk_outs))
                writer = async_writer
            elif any(_needs_async_host_writer(o) for o in outputs_t):
                writer = stack.enter_context(collectives.AsyncQHostWriter(disk_spills=raw_disk_outs))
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
                                        if q_store.is_q_store(out_spill):
                                            out_spill.put_device(
                                                pos_chunk[0],
                                                out_arr,
                                                delete=True,
                                                writer=None if out_spill.tier == "device" else writer,
                                                overlap=bool(overlap_d2h),
                                            )
                                        else:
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
                if prog is not None:
                    prog.finish()
            except BaseException:
                if writer is not None:
                    writer.discard()
                raise
    except BaseException:
        if cleanup_outputs_on_error:
            for o in outputs_t:
                if async_writer is not None and _is_disk_output(o):
                    continue
                if q_store.is_q_store(o):
                    o.release()
                elif o is not None and collectives.is_q_spill(o):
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
