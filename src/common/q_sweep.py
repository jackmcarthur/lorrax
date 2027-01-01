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
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives, host_spill as _hs, q_store, stage_plan, timing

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


def copy_face_q(arr, mesh_xy):
    """Zero-compile sharded copy of a face-q array along its current sharding."""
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
    hermitian_pack: bool = False,
):
    """Allocate a :class:`QDiskSpill`, :class:`QHostSpill`, or :class:`QStore` via unified 3-tier policy."""
    if hermitian_pack and not as_q_store:
        raise ValueError(
            "allocate_q_spill_output(hermitian_pack=True) requires as_q_store=True "
            "(returning a raw packed spill without PackedHermitianQStore would silently misshape callers)"
        )
    shape_t = tuple(int(s) for s in shape)
    dt = np.dtype(dtype)
    pack_shape = q_store._resolve_hermitian_pack_shape(shape_t, sharding) if hermitian_pack else None
    alloc_shape = (shape_t[0], pack_shape[0], pack_shape[1]) if pack_shape is not None else shape_t
    if tier is not None:
        hints = (
            tuple(source_hint) if isinstance(source_hint, (tuple, list))
            else ((source_hint,) if source_hint is not None else ())
        )
        sdir = collectives.resolve_scratch_dir(scratch_dir, *hints)
        store = q_store.allocate_q_store(
            shape_t, dt, sharding, tier=tier, scratch_dir=sdir, tag=str(tag),
            preallocate=bool(preallocate), hermitian_pack=bool(hermitian_pack),
        )
        return store if as_q_store else store.raw

    mesh = getattr(sharding, "mesh", None)
    ranks = max(1, int(mesh.size)) if mesh is not None else 1
    if qm_bytes is None:
        qm_bytes = float(math.prod(alloc_shape) * int(dt.itemsize)) / float(ranks)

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
            eff_live_host = max(float(live_host_bytes), float(_hs.promised_host_bytes()) / float(n_loc))
            local_use_disk = collectives.should_use_disk_q_spill(
                qm_bytes=float(qm_bytes),
                host_budget_bytes=hcap,
                live_host_bytes=eff_live_host,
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
            alloc_shape, dt, sharding, scratch_dir=sdir, tag=str(tag),
        )
        if not as_q_store:
            return spill
        base = q_store.wrap_q_store(spill)
        return q_store.PackedHermitianQStore(base, n_mu=shape_t[1]) if pack_shape is not None else base
    spill = collectives.allocate_q_host_spill(
        alloc_shape, dt, sharding, preallocate=bool(preallocate),
    )
    if not as_q_store:
        return spill
    base = q_store.wrap_q_store(spill)
    return q_store.PackedHermitianQStore(base, n_mu=shape_t[1]) if pack_shape is not None else base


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


def _is_deferrable_disk_input(inp) -> bool:
    """True for disk-backed sweep inputs that can safely defer agreement to one end-of-sweep barrier.

    ``PackedHermitianQStore`` is excluded because unpacking performs an NCCL ``to_transpose_partner``
    collective that must not run on an unagreed disk read.
    """
    if inp is None:
        return False
    if q_store.is_q_store(inp):
        return bool(inp.tier == "disk" and not getattr(inp, "is_packed", False))
    return bool(collectives.is_disk_spill(inp))


def _disk_zero_fallback(inp, qn: int):
    """Allocate a zero-filled sharded chunk matching ``inp`` for lockstep disk-fault recovery."""
    tail = tuple(int(d) for d in inp.shape[1:])
    return q_store.zeros_sharded((int(qn), *tail), inp.dtype, inp.sharding)


def _read_input_chunk(inp, q_chunk: list[int], mesh_xy, *, defer_disk_error: list | None = None):
    if inp is None:
        return None, False
    qn = len(q_chunk)
    is_contig = (qn == 1) or (q_chunk == list(range(q_chunk[0], q_chunk[0] + qn)))
    if defer_disk_error is not None and _is_deferrable_disk_input(inp):
        if defer_disk_error[0] is not None:
            return _disk_zero_fallback(inp, qn), True
        try:
            if q_store.is_q_store(inp):
                if is_contig:
                    arr = inp.get_device(q_chunk[0], q_chunk[-1] + 1, mesh_xy=mesh_xy, agree=False)
                else:
                    arr = inp.select_rows(q_chunk).get_device(0, qn, mesh_xy=mesh_xy, agree=False)
                owned = (not inp.is_resident) or (arr is not inp.raw)
                return arr, owned
            if is_contig:
                return collectives.slice_host_spill(inp, q_chunk[0], q_chunk[-1] + 1, agree=False), True
            parts = [collectives.slice_host_spill(inp, q_i, q_i + 1, agree=False) for q_i in q_chunk]
            return concat_face_q(parts, mesh_xy, release_parts=True), True
        except OSError as exc:
            defer_disk_error[0] = exc
            raw_sp = _raw_disk_spill(inp)
            _hs._drop_disk_prefetch(raw_sp)
            if callable(clr := getattr(raw_sp, "clear_row_slab_cache", None)):
                clr()
            return _disk_zero_fallback(inp, qn), True
    if q_store.is_q_store(inp):
        is_disk = (inp.tier == "disk")
        if is_contig:
            arr = inp.get_device(q_chunk[0], q_chunk[-1] + 1, mesh_xy=mesh_xy, agree=is_disk)
            owned = (not inp.is_resident) or (arr is not inp.raw)
            return arr, owned
        # Delegate non-contiguous q_chunk through QStoreRowView (handles PackedHermitianQStore
        # safely by reading packed rows inside one agreed disk boundary and unpacking once after,
        # and avoids 2x HBM concat_face_q on all store types).
        arr = inp.select_rows(q_chunk).get_device(0, qn, mesh_xy=mesh_xy, agree=is_disk)
        owned = (not inp.is_resident) or (arr is not inp.raw)
        return arr, owned
    if hasattr(inp, "read_q_span"):
        if is_contig:
            arr = inp.read_q_span(q_chunk[0], q_chunk[-1] + 1, mesh_xy)
            owned = (not getattr(inp, "is_resident", False)) or (arr is not getattr(inp, "source", None))
            return arr, owned
        parts = [inp.read_1q(q_i, mesh_xy) for q_i in q_chunk]
        return concat_face_q(parts, mesh_xy, release_parts=True), True
    if collectives.is_host_spill(inp):
        is_disk = bool(collectives.is_disk_spill(inp))
        if is_contig:
            return collectives.slice_host_spill(inp, q_chunk[0], q_chunk[-1] + 1, agree=is_disk), True
        if is_disk:
            def _gather_disk():
                parts = [collectives.slice_host_spill(inp, q_i, q_i + 1, agree=False) for q_i in q_chunk]
                return concat_face_q(parts, mesh_xy, release_parts=True)
            return _hs._run_agreed_disk_read(inp, "slice", "q_disk_spill.slice", _gather_disk), True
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

            deferred_disk_inputs = [inp for inp in inputs_t if _is_deferrable_disk_input(inp)]
            sweep_disk_err: list = [None]
            defer_slot = sweep_disk_err if deferred_disk_inputs else None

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
                                raw, owns = _read_input_chunk(inp, q_chunk, mesh_xy, defer_disk_error=defer_slot)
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
                                r, o = _read_input_chunk(inputs_t[i], _qc, mesh_xy, defer_disk_error=defer_slot)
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
                if deferred_disk_inputs and nq > 0:
                    # Single end-of-sweep error agreement (O(1) KV/MPI RPC instead of O(nq))
                    # paired with lockstep zero-fallback inside _read_input_chunk.
                    err_out = sweep_disk_err[0]
                    if err_out is None:
                        for _di in deferred_disk_inputs:
                            _we = getattr(_raw_disk_spill(_di), "worker_err", None)
                            if _we is not None:
                                err_out = _we
                                break
                    _hs._agree_disk_spill_io(
                        _raw_disk_spill(deferred_disk_inputs[0]),
                        "slice",
                        context_error=err_out,
                        full_stage="q_disk_spill.slice",
                    )
                    if err_out is not None:
                        raise err_out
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


def _per_device_array_bytes(arr) -> float:
    """Exact per-device byte footprint of ``arr`` (never undercounts replicated or 1D-sharded arrays)."""
    sh = getattr(arr, "sharding", None)
    if sh is not None and hasattr(sh, "shard_shape"):
        try:
            return float(math.prod(int(s) for s in sh.shard_shape(arr.shape)) * int(np.dtype(arr.dtype).itemsize))
        except Exception:  # noqa: BLE001
            pass
    return float(arr.nbytes)


class ParkedArraySet:
    """Agreed host-or-disk parking container for a heterogeneous sequence of sharded arrays.

    Decides host vs disk ONCE across all ranks using the combined per-device byte footprint
    of ``arrays`` so every parked array lands on the same agreed tier (``"host"`` or
    ``"disk"``).  Arrays whose leading axis is sharded (e.g. ``P(('x', 'y'), None, None)``),
    0-D/1-D arrays, or 0-length leading-axis arrays are donated-expanded to ``(1, *shape)``
    via :func:`common.q_store.reshape_lead_axis0` so :class:`HostQStore` / :class:`DiskQStore`
    handle arbitrary layouts uniformly.  Disk writes flush with ``flush(agree=True)`` on
    :meth:`park`, and disk restores agree errors across ranks on :meth:`restore`.
    """

    def __init__(self, *, entries: list[tuple], mesh, tier: str, host_bytes: float) -> None:
        self._entries = entries
        self._mesh = mesh
        self.tier: str = str(tier)
        self.host_bytes: float = float(host_bytes)
        self._released: bool = False

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def is_released(self) -> bool:
        return self._released or all(e[0] is None for e in self._entries)

    @classmethod
    def park(
        cls,
        arrays,
        *,
        mesh,
        live_host_bytes: float = 0.0,
        tag: str = "parked",
        force_disk: bool | None = None,
        scratch_dir: str | None = None,
        delete: bool = True,
        host_fraction: float = 0.75,
    ) -> "ParkedArraySet":
        """Park ``arrays`` to host RAM or scratch disk with one agreed tier decision."""
        arrs = list(arrays)
        if not arrs:
            return cls(entries=[], mesh=mesh, tier="host", host_bytes=0.0)
        # Track last occurrence of each array id so delete=True never deletes an aliased [a, a] early.
        last_idx = {id(a): idx for idx, a in enumerate(arrs)}
        sharded_total_bytes = sum(
            _per_device_array_bytes(a)
            for a in arrs
            if mesh is not None and isinstance(getattr(a, "sharding", None), NamedSharding)
        )
        legacy_host_bytes = 0.0
        entries: list[tuple] = []
        chosen_tier: str | None = None
        try:
            for idx, arr in enumerate(arrs):
                del_this = bool(delete) and (idx == last_idx[id(arr)])
                sh = getattr(arr, "sharding", None)
                if mesh is None or not isinstance(sh, NamedSharding):
                    held = collectives.spill_to_host(arr, delete=del_this)
                    entries.append((held, None, False, True))
                    legacy_host_bytes += _per_device_array_bytes(arr)
                    continue
                spec = P(*sh.spec)
                needs_expand = bool(
                    int(arr.ndim) <= 1
                    or int(arr.shape[0]) == 0
                    or (len(spec) > 0 and spec[0] is not None)
                )
                store_shape = (1, *arr.shape) if needs_expand else tuple(int(s) for s in arr.shape)
                sh_store = NamedSharding(mesh, P(None, *spec)) if needs_expand else sh
                store = allocate_q_spill_output(
                    store_shape,
                    arr.dtype,
                    sh_store,
                    qm_bytes=(sharded_total_bytes if chosen_tier is None else None),
                    live_host_bytes=(float(live_host_bytes) + legacy_host_bytes),
                    host_fraction=float(host_fraction),
                    force_disk=(force_disk if chosen_tier is None else None),
                    scratch_dir=scratch_dir,
                    tag=str(tag),
                    as_q_store=True,
                    tier=chosen_tier,
                )
                if chosen_tier is None:
                    chosen_tier = str(store.tier)
                if store.tier == "host" and hasattr(store, "readonly_ok"):
                    store.readonly_ok = True
                entries.append((store, sh, needs_expand, False))
                if needs_expand:
                    src = arr if del_this else q_store.copy_q_array(arr, mesh)
                    arr_use = q_store.reshape_lead_axis0(src, sh_store, expand=True)
                else:
                    arr_use = arr
                try:
                    store.put_device(0, arr_use, delete=(True if needs_expand else del_this))
                except BaseException:
                    if needs_expand:
                        _hs.safe_delete(arr_use)
                    raise
            for obj, _sh, _exp, is_legacy in entries:
                if (not is_legacy) and obj.tier == "disk":
                    obj.flush(agree=True)
        except BaseException:
            for obj, _sh, _exp, is_legacy in entries:
                if obj is not None:
                    if is_legacy:
                        _hs.release_spill_tree(obj)
                    else:
                        obj.release()
            raise
        tier_out = chosen_tier or "host"
        host_bytes = legacy_host_bytes + (sharded_total_bytes if tier_out == "host" else 0.0)
        return cls(entries=entries, mesh=mesh, tier=tier_out, host_bytes=host_bytes)

    def restore(self, *, consume: bool = True) -> list[jax.Array]:
        """Restore parked arrays onto device with agreed disk reads, optionally releasing stores."""
        out: list[jax.Array] = []
        try:
            for idx, (obj, sh, needs_expand, is_legacy) in enumerate(self._entries):
                if obj is None:
                    raise RuntimeError(f"ParkedArraySet entry {idx} has already been released")
                if is_legacy:
                    arr = collectives.restore_from_host(obj, consume=bool(consume))
                    if consume:
                        self._entries[idx] = (None, sh, needs_expand, is_legacy)
                else:
                    if consume:
                        arr = obj.materialize_device(consume=True)
                        obj.release()
                        self._entries[idx] = (None, sh, needs_expand, is_legacy)
                    else:
                        arr = obj.get_device(
                            0, obj.n_q, mesh_xy=self._mesh, copy_if_resident=True,
                            agree=(obj.tier == "disk"),
                        )
                    if needs_expand:
                        try:
                            arr = q_store.reshape_lead_axis0(arr, sh, expand=False)
                        except BaseException:
                            _hs.safe_delete(arr)
                            raise
                out.append(arr)
        except BaseException:
            _hs.safe_delete(*out)
            if consume:
                self.release()
            raise
        if consume:
            self.host_bytes = 0.0
            self._released = True
        return out

    def release(self) -> None:
        """Idempotently release all parked host/disk stores."""
        for idx, (obj, sh, needs_expand, is_legacy) in enumerate(self._entries):
            if obj is not None:
                self._entries[idx] = (None, sh, needs_expand, is_legacy)
                if is_legacy:
                    _hs.release_spill_tree(obj)
                else:
                    obj.release()
        self.host_bytes = 0.0
        self._released = True

    def __enter__(self) -> "ParkedArraySet":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.release()


__all__ = [
    "ParkedArraySet",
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
