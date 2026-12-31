"""Execution adapters for tangential equations on the complete x/y mesh.

The local adapter lives in tangential_local. This module supplies no new
physics: matrix operations enter through distrib_la, matrix results remain
face tiled, and only spectra, masks and small scalar receipts replicate.
"""
from functools import lru_cache, partial
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from gw.tangential_reduction import face_ritz_carrier


def bank_line_panel_half_extents(recipe, header, *, column_extent=lambda width: width,
                                 family="charge"):
    """Exact per-parent finite-half column carriers of the bank's stored line panels.

    Reads ``header['line_panels']['counts'][family]`` (already loaded by
    ``validate_tangential_bank``; zero extra I/O). Returns a 1-D ``int64`` array
    of length ``nq`` giving each parent's exact stored line-panel contribution to
    one finite half (``2 * column_extent(count)`` per fitted line role in
    ``sample_span``), or ``None`` when the header carries no line-panel counts.
    """
    if not isinstance(header, dict):
        return None
    panels = header.get("line_panels")
    if not isinstance(panels, dict):
        return None
    counts_map = panels.get("counts")
    if not isinstance(counts_map, dict) or family not in counts_map:
        return None
    span = panels.get("sample_span")
    if not span or len(span) != 2:
        return None
    p0, p1 = int(span[0]), int(span[1])
    if p1 <= p0:
        return None
    counts = np.asarray(counts_map[family], dtype=np.int64)
    if counts.ndim != 2 or counts.shape[0] == 0 or counts.shape[1] != (p1 - p0):
        return None
    from gw.tangential_recipe import ROLE_CODES
    line_code = ROLE_CODES["line"]
    held = np.asarray(recipe["held"], dtype=bool)
    roles = np.asarray(recipe["role"], dtype=np.int64)
    dids = np.asarray(recipe["distinct_id"], dtype=np.int64)
    mult = np.zeros(p1 - p0, dtype=np.int64)
    for is_held, role, sid in zip(held, roles, dids):
        if not is_held and int(role) == line_code and p0 <= int(sid) < p1:
            mult[int(sid) - p0] += 1
    out = np.zeros(counts.shape[0], dtype=np.int64)
    for i in range(p1 - p0):
        m = int(mult[i])
        if m <= 0:
            continue
        for q in range(counts.shape[0]):
            c = int(counts[q, i])
            if c > 0:
                out[q] += 2 * m * int(column_extent(c))
    return out


def constructor_side_upper_bound(recipe, *, ordered, odd_moments,
                                 logical_n=None,
                                 column_extent=lambda width: width,
                                 line_panel_counts=None,
                                 line_panel_span=None):
    """Conservative pencil side upper bound before bank arrays are read.

    Line supports can contribute conjugate states, and an ordered bank adds a
    mirrored half. Pure-imaginary ordered supports can also contribute the
    independently selected partner direction. Multiplet closure is carried by
    ``column_extent``. When ``line_panel_counts`` and ``line_panel_span`` are
    supplied from an already-complete bank header, stored line supports use
    their exact maximum per-parent carrier sum across all ``nq`` parents while
    dense imaginary/on-axis supports keep their conservative recipe bounds.
    This is an admission bound, never a retained-rank rule.
    """
    from gw.tangential_recipe import ROLE_CODES

    held = np.asarray(recipe['held'], dtype=bool)
    roles = np.asarray(recipe['role'], dtype=np.int64)
    line_code = ROLE_CODES['line']
    line = int(np.sum((roles == line_code) & ~held))
    imaginary = int(np.sum((roles == ROLE_CODES['imaginary']) & ~held))
    line_cap = recipe.get('line_direction_cap')
    if line_cap is None:
        if logical_n is None:
            raise ValueError('constructor side bound needs logical_n when the line cap is unset')
        line_cap = logical_n
    line_width = column_extent(max(1, int(line_cap)))
    imaginary_width = column_extent(max(1, int(recipe['imaginary_width'])))
    infinity_width = column_extent(max(1, int(recipe['infinity_width'])))
    max_stored_line_half = None
    dense_line = line
    if line_panel_counts is not None and line_panel_span is not None and len(line_panel_span) == 2:
        p0, p1 = int(line_panel_span[0]), int(line_panel_span[1])
        counts = np.asarray(line_panel_counts, dtype=np.int64)
        if p1 > p0 and counts.ndim == 2 and counts.shape[0] > 0 and counts.shape[1] == (p1 - p0):
            dids = np.asarray(recipe['distinct_id'], dtype=np.int64)
            mult = np.zeros(p1 - p0, dtype=np.int64)
            dense_line = 0
            for is_held, role, sid in zip(held, roles, dids):
                if not is_held and int(role) == line_code:
                    if p0 <= int(sid) < p1:
                        mult[int(sid) - p0] += 1
                    else:
                        dense_line += 1
            if np.any(mult > 0):
                per_q = np.zeros(counts.shape[0], dtype=np.int64)
                for i in range(p1 - p0):
                    m = int(mult[i])
                    if m <= 0:
                        continue
                    for q in range(counts.shape[0]):
                        c = int(counts[q, i])
                        if c > 0:
                            per_q[q] += 2 * m * int(column_extent(c))
                max_stored_line_half = int(per_q.max())
    if max_stored_line_half is not None:
        line_half = max_stored_line_half + 2 * dense_line * line_width
    else:
        line_half = 2 * line * line_width
    if ordered:
        finite = 2 * (line_half + 2 * imaginary * imaginary_width)
        infinity = 2 * infinity_width if odd_moments else 0
    else:
        finite = line_half + imaginary * imaginary_width
        infinity = infinity_width
    return int(finite + infinity)


def line_panel_count(recipe):
    """Fitted line supports off the imaginary axis: the samples the bank stores as panels."""
    from gw.tangential_directions import _sample_point
    return sum(1 for sid in recipe['fit_ids'] if _sample_point(recipe, int(sid)).real != 0)


def selection_face_count(recipe, *, n, logical_n, states, rows, dense_fields, moment_fields,
                         column_extent, cross_rows=0):
    """Resident [n,n] face equivalents of one parent's selection inputs.

    ``dense_fields`` faces per dense fitted sample (on the imaginary axis),
    ``moment_fields`` moment faces, and per stored line sample the panel
    [1+2S, rows, r] plus, when ``cross_rows``, the [2S, cross_rows, r] cross
    panel, at r = the carrier of the line cap (``logical_n`` rows when the recipe
    sets none), rounded up to whole faces. An admission bound: a multiplet
    closed past the cap stores its actual width.
    """
    import math
    lines = line_panel_count(recipe)
    dense = len(recipe['fit_ids']) - lines
    cap = recipe.get('line_direction_cap')
    width = int(column_extent(max(1, min(int(logical_n), int(logical_n) if cap is None else int(cap)))))
    panel = lines * ((1 + 2 * int(states)) * int(rows) + 2 * int(states) * int(cross_rows)) * width
    return int(dense_fields) * dense + int(moment_fields) + math.ceil(panel / int(n) ** 2)


def line_selection_price(rows, *, mesh, nq, execution, eigh_backend="auto",
                         line_direction_cap=None):
    """Per-rank bytes of the producer's selection at one line sample: (resident, workspace).

    Live beside the caller's reservations: the selection copies of every
    endpoint block of W and of dW/ds (16 * 2 * sum_fg n_f n_g per parent;
    whole parents per rank, ceil(nq/P) of them, on the local route; tiles on
    the face) and either the rSVD subspace panels + ``(2*ell)^2`` dilation
    workspace (when ``line_direction_cap`` triggers rSVD with ``ell < n // 2``)
    or the largest family's ``n x n`` normal matrix ``W^H W`` with its
    eigenvectors and dense ``eigh`` workspace (no cap, or a small matrix; an
    uncertified subspace falls back to it and books it when it runs).
    """
    import math
    import distrib_la
    from gw.tangential_capacity import constructor_price_plan
    ranks = int(mesh.size)
    blocks = sum(int(a) * int(b) for a in rows for b in rows)
    largest = max(int(r) for r in rows)
    rsvd_ell = None
    if line_direction_cap is not None and int(line_direction_cap) >= 1 and largest >= 64:
        from gw.tangential_directions import _rsvd_oversampled_rank
        rsvd_ell = _rsvd_oversampled_rank(
            largest, int(line_direction_cap), mesh=mesh, face_mode=(execution == 'face'),
        )
    if execution == 'local':
        n_loc = math.ceil(int(nq) / ranks)
        if rsvd_ell is not None:
            dil_side = 2 * rsvd_ell
            resident = 16 * n_loc * (2 * blocks + 2 * largest * rsvd_ell)
            workspace = (
                distrib_la.eigh_stack_proposal(mesh, (int(nq), dil_side, dil_side), np.complex128)
                # _rsvd_batch_kernel, compiled on an A100 at n 4096 to 28368: 12.4 n ell + 14 ell^2.
                + 16 * n_loc * (13 * largest * rsvd_ell + 4 * dil_side ** 2)
            )
        else:
            resident = 16 * 2 * n_loc * (blocks + largest ** 2)
            # The batched local stack's first attempt, proposed (the run's cut and room are its own).
            workspace = distrib_la.eigh_stack_proposal(mesh, (int(nq), largest, largest), np.complex128)
    elif rsvd_ell is not None:
        # The subspace iteration over the mesh, one parent after another: the blocks of W and dW/ds, one
        # more of them while a block is symmetrized, and the panels of ``ell`` columns; its eigenproblem of
        # side 2 ell sits whole on one rank where it fits (``Plan.place``).
        dil_side = 2 * rsvd_ell
        resident = math.ceil(16 * 2 * int(nq) * (blocks + largest * rsvd_ell) / ranks)
        workspace = (math.ceil(16 * (largest ** 2 + 13 * largest * rsvd_ell) / ranks)
                     + distrib_la.eigh_stack_proposal(mesh, (1, dil_side, dil_side), np.complex128))
    else:
        # The whole-mesh kernel forms G = W^H W and its vectors for every
        # parent of the stack at once: 2 nq largest^2 tiles.
        plan = constructor_price_plan(mesh, largest, execution, backend=eigh_backend)
        resident = math.ceil(16 * (2 * int(nq) * blocks + 2 * int(nq) * largest ** 2) / ranks)
        # One parent's eigh as it runs eagerly: its first attempt compiled (Plan.mesh_bytes: +
        # the provider's query); a failed check books its retry program when it runs.
        workspace = max(distrib_la.workspace_bytes_per_rank(plan, "eigh", ((1, largest, largest),), np.complex128),
                        plan.mesh_bytes("eigh", 1, largest, np.complex128, "first") or 0)
    return int(resident), int(workspace)


def whole_parent_execution(price, *, ledger, carry=0, site="tangential whole parents", whole=0,
                           mesh_first=False):
    """'local', whole parents per rank, or 'face': the faster one that fits the ledger beside its
    live stages.

    'local' is the faster one when every rank has a parent; ``mesh_first`` says that the face is
    (``distrib_la.mesh_is_faster``). ``price(execution)`` returns the route's ``(resident, workspace)``
    bytes per rank; ``carry`` is a resident the work runs beside. The face is the full
    mesh, one parent after another, priced only when it is tried (its plan opens the
    provider). Decided and recorded by
    ``lxkit.memory.admit``. Returns ``(execution, resident,
    workspace)``, the prices of the chosen route. ``whole``: the side of the parents a rank holds
    whole on the local route (the face is its distributed backup, ``memory.require_backup``).
    """
    import dataclasses
    from lxkit import memory
    prices = {}

    def aggregate(execution):
        resident, workspace = prices[execution] = price(execution)
        return ledger.preview(resident_bytes_per_rank=resident + int(carry),
                              workspace_bytes_per_rank=workspace,
                              concurrent_with=ledger.live_stages)
    face = ('face', lambda: ledger.price(aggregate('face')) + memory.Price(outside=memory.contexts()))
    if mesh_first:
        base_row = ledger.preview(resident_bytes_per_rank=0, workspace_bytes_per_rank=0,
                                  concurrent_with=ledger.live_stages)
        local = ('local', lambda: dataclasses.replace(ledger.price(aggregate('local')), whole=int(whole)))
        room = int(base_row['available_device_bytes_per_rank']) + int(ledger.baseline_bytes_per_rank)
        routes = (face, local)
    else:
        row = aggregate('local')
        local = ('local', dataclasses.replace(ledger.price(row), whole=int(whole)))
        room = int(row['available_device_bytes_per_rank']) + int(ledger.baseline_bytes_per_rank)
        routes = (local, face)
    execution = memory.admit(site, routes, room)
    if execution not in prices:
        aggregate(execution)
    return (execution, *prices[execution])


def line_selection_execution(rows, *, mesh, ledger, nq, eigh_backend="auto", carry=0,
                             line_direction_cap=None):
    """The producer's line selection with whole parents per rank ('local') or on the 'face'
    (priced on the face plan of the deck's eigh request ``eigh_backend``): products of W with a
    block of columns take its time."""
    import distrib_la
    side = max(map(int, rows))
    return whole_parent_execution(
        lambda execution: line_selection_price(rows, mesh=mesh, nq=nq, execution=execution,
                                               eigh_backend=eigh_backend,
                                               line_direction_cap=line_direction_cap),
        ledger=ledger, carry=carry, site=f"tangential line selection {int(nq)} parents",
        whole=side, mesh_first=distrib_la.mesh_is_faster("matmul", nq, side, mesh))


def line_selection_room(ledger, resident, *, carry=0):
    """Room per rank for a face line selection's eigh stacks (``face_eigh``).

    What the device budget leaves beside the selection's admitted resident
    (``resident`` and ``carry`` beside ``ledger.live_stages``, as
    :func:`line_selection_execution` admits it), with its eigh workspace not
    reserved: distrib_la prices each stack's solve itself (``place``), as
    ``check_eigh_room`` hands that reservation back. A shape price, the same
    on every rank; 0 (no room) refuses by name.
    """
    from gw.tangential_capacity import face_eigh_room
    return face_eigh_room(ledger.preview(resident_bytes_per_rank=int(resident) + int(carry),
                                         workspace_bytes_per_rank=0,
                                         concurrent_with=ledger.live_stages),
                          stage="tangential line selection")


def constructor_execution(meta, resolution, recipe, *, mesh, ledger, upstream,
                          ordered, odd_moments, selection_faces, sample_batch,
                          parent_count=1, retained_output_families=1,
                          cross_original_sides=None, cross_retained_side=None,
                          column_extent=lambda width: width, ritz_budget=None,
                          retain_span=False, carry=0,
                          line_panel_counts=None, line_panel_span=None,
                          stream_outputs: bool = False):
    """Resolve local or whole-mesh execution once, before a constructor read.

    ``selection_faces`` counts the selection's resident [n,n] faces
    (``selection_face_count``) over ``sample_batch`` dense fitted samples.

    Decided once, up front, from the conservative recipe pencil
    (``constructor_side_upper_bound``; decisions.md#no-sub-mesh): local
    parents (one whole parent per rank, R4) when the selection stack and the
    conservative reduction both fit, whatever dense layout the deck names
    (``linalg`` prices the per-matrix service calls, it does not force every
    parent through a whole-mesh eigensolve one at a time); otherwise the face,
    the full mesh, where ``face_batch_width`` sizes the batch. A measured
    pencil is never consulted: a local round could not leave the route once
    its selection is held (CrI3 24x24 at P64, 40 GB: local pencil 64 GB/rank).
    ``ritz_budget`` is the pole budget of a local paired (ordered)
    reduction, priced as that program is (``ConstructorCapacity.ritz_budget``);
    ``retain_span`` adds a sector round's coefficient map. ``carry`` is a
    resident per rank the local round runs beside (an earlier sector's held
    outputs, ``held_sector_bytes``).
    """
    from gw.tangential_capacity import ConstructorCapacity

    if (cross_original_sides is None) != (cross_retained_side is None):
        raise ValueError('cross route requires both original sides and retained side')
    side = (sum(map(int, cross_original_sides)) if cross_original_sides is not None
            else constructor_side_upper_bound(
                recipe, ordered=ordered, odd_moments=odd_moments,
                logical_n=int(meta.n_rmu), column_extent=column_extent,
                line_panel_counts=line_panel_counts, line_panel_span=line_panel_span))
    fit = max(1, int(sample_batch))
    selection_faces = int(selection_faces)
    local = ConstructorCapacity(meta, resolution, mesh_xy=mesh, ledger=ledger,
                                upstream=upstream, execution='local')
    local.batch_width = int(mesh.size)
    local.ritz_budget = ritz_budget
    local.retain_span = bool(retain_span)
    pole_budget = recipe.get('pole_budget')
    if pole_budget is None:
        pole_budget = int(meta.n_rmu)
    output_width = column_extent(max(1, int(pole_budget)))
    # When the constructor streams each parent round straight to disk via
    # write_tangential_model(..., q_span=(q0, q1)) and releases per-round
    # factors immediately, at most one round (<= P parents) is retained live.
    retained_parents = (
        min(int(parent_count), int(mesh.size))
        if stream_outputs else int(parent_count)
    )
    retained_outputs = int(np.ceil(
        16 * retained_parents * int(retained_output_families)
        * int(meta.n_rmu_padded) * output_width / int(mesh.size)))
    carry = int(carry)
    def resident_preview(phase, **kwargs):
        price = local.resident_quote(
            int(cross_retained_side) if phase == 'cross_reduction' else side,
            phase=phase, **kwargs)
        row = ledger.preview(
            resident_bytes_per_rank=(price['resident_bytes_per_rank']
                                     + retained_outputs + carry),
            workspace_bytes_per_rank=0, concurrent_with=upstream)
        row['retained_output_upper_bound_bytes_per_rank'] = retained_outputs
        row['carry_bytes_per_rank'] = carry
        row['native_workspace_query'] = 'NOT_NEEDED_FOR_RESIDENT_LOWER_BOUND'
        return row
    def preview(phase, **kwargs):
        price,native=local.quote(
            int(cross_retained_side) if phase == 'cross_reduction' else side,
            phase=phase,**kwargs)
        row=ledger.preview(
            resident_bytes_per_rank=price['resident_bytes_per_rank']+retained_outputs+carry,
            workspace_bytes_per_rank=sum(native.values()),concurrent_with=upstream)
        row['retained_output_upper_bound_bytes_per_rank']=retained_outputs
        row['carry_bytes_per_rank']=carry
        return row
    selection_args = dict(sample_batch=fit, selection_faces=selection_faces)
    reduction_phase = 'cross_reduction' if cross_original_sides is not None else 'reduction'
    reduction_args = (dict(cross_original_sides=cross_original_sides)
                      if cross_original_sides is not None else {})
    import dataclasses
    from lxkit import memory
    decision = {}

    def admitted(rows):
        # The face's own batch fills the room later (face_batch_width), so its
        # price here is the provider's contexts alone; the caller records the
        # map's final route.
        decision.update(memory.admit('tangential constructor', (
            ('local', dataclasses.replace(ledger.price(max(rows, key=lambda r: r['aggregate_bytes_per_rank'])),
                                          whole=int(side))),
            ('face', memory.Price(outside=memory.contexts()))),
            int(rows[0]['available_device_bytes_per_rank']) + int(ledger.baseline_bytes_per_rank),
            detail=True))
        return decision['route'] == 'local'
    receipt = dict(requested_layout=(getattr(resolution, 'layout', 'auto') if resolution is not None else 'auto'),
                   conservative_pencil_side=side,
                   selection_face_count=selection_faces,
                   retained_output_upper_bound_bytes_per_rank=retained_outputs)
    resident_rows = (resident_preview('selection', **selection_args),
                     resident_preview(reduction_phase, **reduction_args))
    if not admitted(resident_rows):
        return decision['route'], dict(
            receipt, reason='local resident lower bound: ' + decision['reason'],
            warning=decision['warning'],
            local_selection=resident_rows[0], local_reduction=resident_rows[1])
    rows = (preview('selection', **selection_args), preview(reduction_phase, **reduction_args))
    local = admitted(rows)
    return ('local' if local else 'face'), dict(
        receipt, reason=('capacity-admitted local parent: ' if local else
                         'local parent: ') + decision['reason'],
        warning=decision['warning'],
        local_selection=rows[0], local_reduction=rows[1],
        reduction_admission='conservative recipe bound')


def route_summary(mode, receipt):
    """The constructor route and why, for its route record."""
    rows = ", ".join(
        f"{name} {row['aggregate_bytes_per_rank'] / 1e9:.1f}"
        for name, row in (("selection", receipt.get("local_selection")),
                          ("reduction", receipt.get("local_reduction"))) if row)
    budget = next((row['device_budget_bytes_per_rank'] for row in
                   (receipt.get("local_selection"), receipt.get("local_reduction")) if row), None)
    price = "" if budget is None else f"; local parent GB/rank: {rows} of {budget / 1e9:.1f}"
    staged = receipt.get("staged")
    if staged is not None:
        price += (f"; staged: rounds of {staged['parents']}, side {staged['side']}, "
                  + f"stages of {staged['stage']}, eighs " + "/".join(staged['eigh_routes'])
                  + f", stacks {staged['stacks_bytes_per_rank'] / 1e9:.1f} GB/rank"
                  + (f", max |ZAZ-I|/sqrt(R) {staged['keep_residual']:.1e}" if 'keep_residual' in staged else ""))
    batch = receipt.get("face_batch")
    if batch is not None:
        gb = lambda v: "none" if v is None else f"{v / 1e9:.1f}"
        rooms = receipt.get("face_eigh_room_bytes_per_rank") or {}
        if "program_bytes_per_rank" in batch:
            price += f"; face program {gb(batch['program_bytes_per_rank'])} GB/rank priced from the shapes"
        price += f"; face batch {batch['parent_batch']} parent(s)" + "".join(
            f", {phase} eigh room {gb(room)} GB/rank" for phase, room in rooms.items())
    return (f"{receipt['reason']}, conservative pencil side "
            f"{receipt['conservative_pencil_side']}{price}")


def is_face(array):
    spec = tuple(array.sharding.spec)
    return len(spec) == array.ndim and spec[-2:] == ('x', 'y')


#: Local GEMM depth of one interleaved SUMMA panel: ``panel_matmul`` gathers
#: ``p * FACE_PANEL_DEPTH`` contraction columns per step for the whole batch.
FACE_PANEL_DEPTH = 256


class _DirectFaceProgram:
    """Zero-check direct ``jax.jit`` adapter matching ``checked_program``'s callable/compiled contract."""

    __slots__ = ("_jitted", "_compiled", "first_eighs", "__weakref__")

    def __init__(self, jitted):
        self._jitted = jitted
        self._compiled: dict = {}
        self.first_eighs = ()

    @staticmethod
    def _arg_key(args):
        return (
            jax.tree.structure(args),
            tuple(
                (tuple(int(d) for d in a.shape), str(a.dtype), getattr(a, "sharding", None))
                if hasattr(a, "shape") and hasattr(a, "dtype") else a
                for a in jax.tree.leaves(args)
            ),
        )

    def __call__(self, *args):
        if self._compiled and not any(isinstance(a, jax.core.Tracer) for a in jax.tree.leaves(args)):
            try:
                ex = self._compiled.get(self._arg_key(args))
                if ex is not None:
                    return ex(*args)
            except TypeError:
                pass
        return self._jitted(*args)

    def lower(self, *args):
        return self._jitted.lower(*args)

    def runner(self, executable, retry=None):
        del retry
        return executable

    def finish(self, args, result, *, _from_retry: bool = False):
        del args, _from_retry
        return result

    def compiled(self, *args):
        try:
            key = self._arg_key(args)
        except TypeError:
            key = None
        ex = None if key is None else self._compiled.get(key)
        if ex is None:
            ex = self._jitted.lower(*args).compile()
            if key is not None:
                if len(self._compiled) >= 32:
                    self._compiled.pop(next(iter(self._compiled)))
                self._compiled[key] = ex
        return ex, ex


def face_program(fn, mesh, *, outputs='matrices'):
    """Compile glue with an explicit matrix/scalar output contract.

    Matrix-only glue preserves every output's trailing two mesh axes,
    including real matrices. Mixed reducer contracts name their matrix
    leaves explicitly; diagnostics and spectra alone replicate. Its checked
    eighs hold their first attempts; a set flag reruns it whole-chain on the
    whole mesh (``distrib_la.checked_program``). Functions without checked
    eighs take the zero-check single-JIT fast path.
    """
    # ponytail: a failed check reruns the whole round on the whole mesh (one
    # cached compile; CrI3 saw 1-10 failures per map). Upgrade path: retry
    # only the failed stack.
    import distrib_la
    compiled = {}
    def program(*args):
        signature = jax.tree.structure(args), tuple((a.shape,a.dtype) for a in jax.tree.leaves(args))
        if signature not in compiled:
            shapes, first_eighs, first_has_checked = distrib_la.checked_shapes(
                fn, *args, with_eighs=True, with_ops=True)
            rep=NamedSharding(mesh,P())
            def matrix(v):
                if v.ndim < 3:
                    raise ValueError('constructor matrix output must have explicit parent and two face axes')
                return NamedSharding(mesh,P(*([None]*(v.ndim-2)),'x','y'))
            scalar_tree=lambda tree:jax.tree.map(lambda _:rep,tree)
            model=lambda tree:(matrix(tree[0]),rep,rep)
            if outputs == 'matrices':
                out=jax.tree.map(matrix,shapes)
            elif outputs == 'mixed':
                # a stage dict: matrices on the face, per-parent vectors and scalars replicated
                out=jax.tree.map(lambda v:matrix(v) if v.ndim>=3 else rep,shapes)
            elif outputs == 'scalars':
                out=scalar_tree(shapes)
            elif outputs == 'parent':
                out=(model(shapes[0]),model(shapes[1]) if shapes[1] else (),scalar_tree(shapes[2]))
                if len(shapes)==4:out=(*out,matrix(shapes[3]))
            elif outputs == 'cross':
                out=((matrix(shapes[0][0]),matrix(shapes[0][1]),rep,rep),scalar_tree(shapes[1]))
            elif outputs == 'positive_cross':
                out=(tuple(model(m) for m in shapes[0]),scalar_tree(shapes[1]))
            elif outputs == 'compact':
                out=(matrix(shapes[0]),model(shapes[1]))
            else:
                raise ValueError('unknown explicit constructor output contract '+outputs)
            opts = distrib_la.cuda_lhs_compiler_options(mesh)
            if not first_has_checked:
                jit_kw = {"out_shardings": out}
                if opts is not None:
                    jit_kw["compiler_options"] = dict(opts)
                compiled[signature] = _DirectFaceProgram(jax.jit(fn, **jit_kw))
            else:
                compiled[signature]=distrib_la.checked_program(
                    fn,mesh,out,compiler_options=opts)
                compiled[signature].first_eighs = first_eighs
        return compiled[signature]
    run = lambda *args: program(*args)(*args)
    run.checked = program
    return run


@lru_cache(maxsize=None)
def face_matmul(mesh):
    """The whole-mesh constructor's product: ``distrib_la.panel_matmul``, the batched
    2-D SUMMA of the Green builder (one all_gather per operand per panel for the whole
    stack, a panel prefetched, transposed operands by one grid-transpose exchange), so
    a face program holds no distributed-library GEMM and runs on any backend. The
    panel holds ``p * FACE_PANEL_DEPTH`` contraction columns (the mesh is square)."""
    from distrib_la import panel_matmul
    p = int(mesh.shape['x'])

    def product(a, b, *, transa='N', transb='N'):
        q = int(a.shape[0])
        m = int(a.shape[2] if transa != 'N' else a.shape[1])
        n = int(b.shape[1] if transb != 'N' else b.shape[2])
        per_column = a.dtype.itemsize * q * (m // p + n // p)
        return panel_matmul(a, b, mesh=mesh, panel_bytes=per_column * 2 * p * FACE_PANEL_DEPTH,
                            transa=transa, transb=transb)
    return product


@lru_cache(maxsize=None)
def _face_eigh(mesh, n, backend):
    from distrib_la import plan
    return plan('eigh',mesh,n=int(n),backend=backend,budget_bytes=0,price_only=True)


def face_eigh(mesh, n, *, room, backend="auto"):
    """The whole-mesh constructor's n x n eigh plan, deciding each stack in ``room``.

    ``backend`` is the deck's eigh request, ``LinalgResolution.eigh_backend``
    (``gw.gw_config.resolve_linalg``): ``auto`` under ``linalg = local``
    (route (c) where a stack fits, the platform's whole-mesh eigh where it
    does not, refused by name where the leg has none), ``distributed`` under
    ``linalg = distributed`` (refused at plan time where the leg has none).

    ``room`` is required: the caller's device bytes per rank beside its admitted
    live set (``face_eigh_room``), the same on every rank, or
    ``distrib_la.RoomExhausted`` when an admitted over-budget stage left none
    (the whole mesh, with a warning). ``None`` is refused here by name and room
    0 by distrib_la when the plan is built (``GATE distrib_la_room``); a pricing
    caller uses :func:`face_eigh_price`. The room rides on the plan as its
    decision input and is in no cache key: plans that differ only by room are
    equal, so the programs built on them (``face_parent_program`` and the
    others) are shared.
    """
    import dataclasses
    if room is None:
        raise ValueError("GATE tangential_eigh_room: got: face_eigh(room=None); want: the caller's "
                         "room (face_eigh_room) or RoomExhausted; why: a face plan with no room "
                         "refuses every stack; a pricing caller uses face_eigh_price")
    from distrib_la import RoomExhausted
    exhausted = room if isinstance(room, RoomExhausted) else None
    return dataclasses.replace(_face_eigh(mesh, int(n), str(backend)), budget_bytes=int(room),
                               room_exhausted=exhausted, price_only=False)


def face_eigh_price(mesh, n, *, backend="auto"):
    """The whole-mesh n x n eigh plan for pricing only (``distrib_la.workspace_bytes_per_rank``,
    ``known_route``): no room, and distrib_la refuses to decide or run a stack on it."""
    return _face_eigh(mesh, int(n), str(backend))


_COMPILED_ROUNDS: dict = {}


def compiled_for(program, args):
    """``program`` lowered and compiled at ``args`` (never run here), once per signature."""
    import jax
    key = (program, tuple((tuple(a.shape), str(a.dtype), str(getattr(a, "sharding", None)))
                          for a in jax.tree.leaves(args)))
    if key not in _COMPILED_ROUNDS:
        _COMPILED_ROUNDS[key] = program.lower(*args).compile()
    return _COMPILED_ROUNDS[key]


def price_round(executable, mesh, beside, whole=False):
    """Admit and book a reduction round at the executable that runs (``memory_analysis``)
    beside the reservation that holds its operands (``beside``, a ledger Price), in the open
    stage.  A face round's figure is face-sharded; a local round's (``whole``: whole parents per
    rank) holds at any P."""
    from lxkit import memory
    from runtime.aot_memory import compiled_new_bytes
    ranks, got = int(mesh.size), float(compiled_new_bytes(executable))
    part = memory.Price(xla=memory.Term(got if whole else 0.0, 0.0 if whole else got * ranks,
                                        source=f"{'local' if whole else 'face'} round program "
                                               "(memory_analysis temp + outputs - alias)"),
                        ranks=ranks, label="reduction round executable")
    memory.admit("tangential reduction round", beside + part, memory.run()["budget"])
    memory.book(part)


_FACE_COMPILED: dict = {}


def face_compiled(key, room, build, args):
    """``build(room).checked(*args).compiled(*args)`` (executable, run), compiled once per class
    of rooms that decide its eigh stacks alike (``distrib_la.room_class``), so a round that
    repeats a shape in another room runs, or is priced by, the executable already compiled.  An
    exhausted room (or any non-int) compiles per room, as before."""
    import jax
    import distrib_la
    if not (type(room) is int or isinstance(room, np.integer)):
        return build(room).checked(*args).compiled(*args)
    # The executable is the first attempt (its room tests are the class's); the runner retries
    # on this room's own program, so a failed check never runs another room's whole chain.
    spec = lambda a: a.sharding.spec if isinstance(getattr(a, "sharding", None), NamedSharding) else None
    sig = tuple((tuple(a.shape), str(a.dtype), str(spec(a))) for a in jax.tree.leaves(args))
    executable = distrib_la.room_class(_FACE_COMPILED, (key, sig), int(room),
                                       lambda: build(room).checked(*args).compiled(*args)[0])
    return executable, build(room).checked(*args).runner(executable)


def plan_room(room):
    """A face program's cache key for the room its eigh plan decides stacks in (a room, a
    ``RoomExhausted`` or a plan): plans that differ only by room compare equal."""
    room = getattr(room, "budget_bytes", room)
    return (int(room or 0), type(room).__name__)


@lru_cache(maxsize=None)
def face_round_check_program(mesh, ordered, eigh_plan, room=None, *, held_omitted: bool = False):
    """Whole-mesh adapter for the scalar model's existing gate equations.

    Passivity is certified matrix-free via Lanczos (zero ``n x n`` eigensolve);
    ``eigh_plan`` and ``room`` are retained in the signature for compatibility
    with callers passing a face plan.
    """
    from gw.tangential_local import _round_check_equations
    from gw.tangential_recipe import (shared_real_pole_gates_ordered_v1,
                                       shared_real_pole_gates_v1_r3b)
    gates = (shared_real_pole_gates_ordered_v1 if ordered else
             shared_real_pole_gates_v1_r3b)
    eigh_fn = None if eigh_plan is None else eigh_plan.batched
    return face_program(partial(_round_check_equations, matmul=face_matmul(mesh),
                                eigh=eigh_fn, gates=gates, ordered=ordered,
                                held_omitted=bool(held_omitted), mesh=mesh,
                                include_uncertified=True),
                        mesh, outputs='scalars')


@lru_cache(maxsize=None)
def face_passivity_program(mesh, ordered):
    """Lean whole-mesh matrix-free Lanczos passivity program (zero ``eigh``, zero held/moment GEMMs)."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.tangential_gates import signed_tangential_passivity, tangential_passivity
    from gw.tangential_recipe import (shared_real_pole_gates_ordered_v1,
                                       shared_real_pole_gates_v1_r3b)
    gates = (shared_real_pole_gates_ordered_v1 if ordered else
             shared_real_pole_gates_v1_r3b)
    rep = NamedSharding(mesh, P())
    out_sh = {
        "passivity": rep,
        "passivity_min": rep,
        "passivity_max": rep,
        "passivity_antihermitian_relative": rep,
        "passivity_uncertified": rep,
    }

    def _run(check_model, inverse_coulomb_sqrt, eta_ry):
        if ordered:
            return signed_tangential_passivity(
                check_model, inverse_coulomb_sqrt, eta_ry=eta_ry,
                gates=gates, mesh=mesh, include_uncertified=True,
            )
        return tangential_passivity(
            check_model, inverse_coulomb_sqrt, eta_ry=eta_ry,
            gates=gates, mesh=mesh, include_uncertified=True,
        )

    return jax.jit(_run, out_shardings=out_sh)


#: A face program holds each dense operand twice at its peak: the tile the
#: byte model counts ([w, r/Px, r/Py] per rank) and the collective's staged
#: copy of it, in the layout the exchange needs. The optimized HLO of the face
#: parent program (main 0a393dd72, 2x2 mesh, side 1024 and 2048, width 2)
#: holds, beside 230/208 tiles c128[w, r/2, r/2], their regrouped copies
#: c128[w, Px, 1, r/2/Px, r/2] and c128[1, Px, r/2, Py, r/2]: the all-to-all
#: source and destination buffers of the distributed matmul's panel exchange
#: and of the eigh stack's reshard, each the same bytes as the tile it moves,
#: live while the tile itself is. XLA cannot alias a collective's source with
#: its destination, so the second copy is structural, not a fusion accident.
#: Measured against one tiled copy: the probe's temp + output 1.17 (side 1024)
#: and 1.46 (2048); the compiled sizing figures of the P4 Fe 4^3 (0.95, CT
#: 1.09-1.51) and CrI3 6x6 (0.82-1.48) receipts and of the P64 CrI3 24x24
#: receipt (1.57-1.63). Two copies bound every one of them
#: (``tests/test_tangential_face_price.py`` replays those receipts).
FACE_PROGRAM_COPIES = 2


def _face_price(mesh, rows, width, side, phase, **terms):
    """Bytes per rank of one face round program for ``width`` parents: an upper bound.

    ``FACE_PROGRAM_COPIES`` of the byte model that admits every local round
    (``tangential_byte_terms``), tiled over the mesh (``width / P`` copies
    each). The eigh and matmul workspace is quoted beside it
    (``ConstructorCapacity.quote``), as it was beside the compiled figure.
    Nothing is compiled to be measured, and every rank prices the same
    shapes, so the figure is agreed by construction.
    """
    from types import SimpleNamespace
    from gw.tangential_capacity import tangential_byte_terms
    price = tangential_byte_terms(SimpleNamespace(n_rmu_padded=int(rows)), mesh_xy=mesh,
                                   execution='face', pencil_side=int(side),
                                   parent_batch=int(width), sample_batch=1, phase=phase, **terms)
    return FACE_PROGRAM_COPIES * int(price['terms_bytes_per_rank']['phase_dense_temporaries'])


def face_reduction_bytes(mesh, width, *, rows, side, carrier, retain_span=False, ordered=None, item=16):
    """Per-rank bytes the stages of the face reduction hold for ``width`` parents of ``rows`` at pencil
    ``side`` beyond the stacks (``staged_scalar_bytes``): the ``max`` across its sequential stages.

    The ordered route's stage programs are held at ``FACE_PROGRAM_COPIES`` for SUMMA collective
    staging; the even route runs product by product (``face_even_members``, the keep stage), at
    ``item`` bytes per entry.
    """
    p = max(1, int(mesh.shape["x"]) * int(mesh.shape["y"]))
    n = max(1, int(rows))
    r = max(1, int(side))
    w_par = max(1, int(width))
    is_ordered = (carrier is not None or bool(retain_span)) if ordered is None else bool(ordered)
    if is_ordered:
        hvv = max(1, r // 2)
        c = hvv if carrier is None else min(hvv, max(1, int(carrier)))
        two = 2 * c
        # Sequential pure-GEMM stages of _stage_programs (measured on P=16 X64 HLO
        # with slice-pinned SUMMA in _panel_matmul):
        #   Stage 1 (paired_members): 4 half-block SUMMA products + ppermute adjoints
        #     + 6 output blocks (~18.8*hvv^2 + 2*n*hvv + 3*n*r including pack_panels)
        #     -> 2 * (10*hvv^2 + 2*n*hvv + 2*n*r) bounds stage1 peak + arg staging.
        #   Stage 2 (keep_stage): parent_rows sub-batch copy (7*hvv^2 + 2*n*hvv)
        #     + slice-pinned keep_stage temp (~4.4*hvv^2) + restricted outputs
        #     -> 2 * (6*hvv^2 + n*hvv + 2*two^2 + 2*c^2 + hvv*c + n*two).
        #   Stage 3 (paired_stage): 2*two^2 + n*two
        #   Stage 4 (output_stage): n*r + n*two (+ r*span if retain_span)
        s1 = 10 * hvv * hvv + 2 * n * hvv + 2 * n * r
        s2 = 6 * hvv * hvv + n * hvv + 2 * two * two + 2 * c * c + hvv * c + n * two
        s3 = 2 * two * two + n * two
        s4 = n * r + n * two
        if retain_span:
            from gw.tangential_capacity import retained_span_columns
            s4 += r * retained_span_columns(r, two)
        stage_elems = max(s1, s2, s3, s4)
    else:
        kept = r if carrier is None else min(r, max(1, int(carrier)))
        from gw.tangential_capacity import even_reduction_entries
        beside = even_reduction_entries(side=r, packed=n, infinity=0, kept=kept)[1]
        return -(-int(item) * w_par * beside // p)
    return FACE_PROGRAM_COPIES * (-(-16 * w_par * stage_elems // p))


def face_cross_bytes(mesh, width, rows, sides, spans):
    """Price of a CT face program for ``width`` parents, the whole joint reduction (an upper
    bound of the staged pencil and stage programs): the C-by-T pencil at the sectors'
    ``sides`` projected on their retained ``spans`` (the joint side is their sum) on the
    joint basis of ``rows``."""
    return _face_price(mesh, rows, width, sum(map(int, spans)), 'cross_reduction',
                       cross_original_sides=tuple(int(s) for s in sides))


def face_check_bytes(mesh, rows, side):
    """Price of ``face_round_check_program`` for one parent's model of ``rows`` x ``side``."""
    return _face_price(mesh, rows, 1, side, 'model')


@lru_cache(maxsize=None)
def cross_action_program(mesh,mirror,imaginary,conjugate):
    from gw.tangential_sectors import _cross_products
    return face_program(partial(_cross_products,mirror=mirror,imaginary=imaginary,
        conjugate=conjugate,mm=face_matmul(mesh)),mesh)


@lru_cache(maxsize=None)
def positive_cross_program(mesh):
    from gw.tangential_sectors import _positive_cross_equations
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1 as gates
    return face_program(partial(_positive_cross_equations,gates=gates,
        matrix_sharding=NamedSharding(mesh,P(None,"x","y"))),mesh,outputs='positive_cross')


@lru_cache(maxsize=None)
def held_program(mesh):
    from gw.tangential_sectors import _sector_held_equations
    return face_program(partial(_sector_held_equations,mm=face_matmul(mesh)),mesh,outputs='scalars')


@lru_cache(maxsize=None)
def compact_program(mesh,width):
    from gw.tangential_sectors import _compact_sector_equations
    return face_program(partial(_compact_sector_equations,width=width,
        matrix_sharding=NamedSharding(mesh,P(None,"x","y"))),mesh,outputs='compact')


# ---- the staged face route: a round of parents in flight, stage programs over sub-batches ----
#
# The paired reduction is GEMM stages with an eigh between them
# (``tangential_reduction``). A face round of w parents run as one program
# holds eigh stacks of w matrices, so the round count sets the eigh wall: 21
# rounds of 3 at CrI3 24x24 P64 cost 21 serial local eighs (SECTFAST). Here
# each GEMM stage runs as its own program over sub-batches of ``width``
# parents, its outputs stacked for the round's R = min(nq, P) parents, and each
# eigh runs once over the round's stack, one matrix per rank on route (c).
# Nothing between stages is held that the next stage does not read.
# The metric corrections stay Newton-Schulz inside their stage: the paired metric
# Y^H H_r Y is the identity to ~1e-8 by construction, so its bound asks one
# iteration (CrI3 6x6), cheaper than a further eigh of the stack (P64 TT: one
# iteration of 61 parents 10.7 s, the eigh root 25.2 s; claim 3425).


@lru_cache(maxsize=64)
def _init_stack_tree(nq, shardings):
    """Allocate full parent stacks and write the first sub-batch in ONE compiled program."""
    def init_and_write(i0, *parts):
        out = []
        for a in parts:
            full = jnp.zeros((nq, *a.shape[1:]), a.dtype)
            out.append(jax.lax.dynamic_update_slice_in_dim(full, a, i0, axis=0))
        return tuple(out)
    return jax.jit(init_and_write, out_shardings=shardings)


@lru_cache(maxsize=64)
def _write_stack_tree(shardings):
    """Write one sub-batch into preallocated parent stacks in place (donated) in ONE program."""
    def write_slots(i0, fulls, parts):
        return tuple(
            jax.lax.dynamic_update_slice_in_dim(full, part, i0, axis=0)
            for full, part in zip(fulls, parts)
        )
    return jax.jit(write_slots, donate_argnums=1, out_shardings=shardings)


def _assemble(mesh, nq, parts):
    """Allocate the parent stack once and write each ``(offset, tree)`` sub-batch in place."""
    from common.collectives import device_put_process_local_cached
    it = iter(parts)
    first = next(it, None)
    if first is None:
        return None
    i0, part0 = first
    nq_i = int(nq)
    leaves0, treedef = jax.tree.flatten(part0)
    second = None
    if int(i0) == 0 and all(jnp.ndim(a) == 0 or int(a.shape[0]) == nq_i for a in leaves0):
        second = next(it, None)
        if second is None:
            return part0
    rep = NamedSharding(mesh, P())
    dyn_pos = [p for p, a in enumerate(leaves0) if jnp.ndim(a) > 0]
    full_leaves = list(leaves0)
    if dyn_pos:
        shard_tuple = tuple(
            NamedSharding(mesh, P(None, 'x', 'y')) if leaves0[p].ndim >= 3 else rep
            for p in dyn_pos)
        init_vals = _init_stack_tree(nq_i, shard_tuple)(
            device_put_process_local_cached(np.int32(i0), rep),
            *(leaves0[p] for p in dyn_pos))
        for p, v in zip(dyn_pos, init_vals):
            full_leaves[p] = v
        writer = _write_stack_tree(shard_tuple)
    del part0, leaves0
    rest = it if second is None else itertools.chain((second,), it)
    for ik, part_k in rest:
        if dyn_pos:
            leaves_k = treedef.flatten_up_to(part_k)
            new_vals = writer(
                device_put_process_local_cached(np.int32(ik), rep),
                tuple(full_leaves[p] for p in dyn_pos),
                tuple(leaves_k[p] for p in dyn_pos))
            for p, v in zip(dyn_pos, new_vals):
                full_leaves[p] = v
        del part_k
    return jax.tree.unflatten(treedef, full_leaves)


@lru_cache(maxsize=64)
def _rows_tree_program(shardings):
    """Select parent ``index`` rows across a whole stage pytree in ONE compiled program."""
    def select_rows(index, *leaves):
        return tuple(x[index] for x in leaves)
    return jax.jit(select_rows, out_shardings=shardings)


def parent_rows(mesh, tree, index):
    """The ``index`` rows (parents) of every stacked leaf of ``tree`` (matrices on the
    face, other leaves in their own named layout or replicated); 0-d leaves pass through."""
    idx_arr = np.asarray(index, np.int32)
    n_sel = int(idx_arr.shape[0])
    is_identity = bool(n_sel > 0 and np.array_equal(idx_arr, np.arange(n_sel, dtype=np.int32)))
    leaves, treedef = jax.tree.flatten(tree)
    jax_pos, jax_leaves, shardings = [], [], []
    out_leaves = list(leaves)
    for pos, a in enumerate(leaves):
        if jnp.ndim(a) == 0:
            continue
        if isinstance(a, np.ndarray):
            out_leaves[pos] = a if (is_identity and a.shape[0] == n_sel) else a[idx_arr]
            continue
        if is_identity and int(a.shape[0]) == n_sel:
            continue
        own = a.sharding if isinstance(a.sharding, NamedSharding) and a.sharding.mesh == mesh else None
        layout = NamedSharding(mesh, P(None, 'x', 'y')) if a.ndim >= 3 else NamedSharding(mesh, P())
        jax_pos.append(pos)
        jax_leaves.append(a)
        shardings.append(own or layout)
    if jax_leaves:
        from common.collectives import device_put_process_local_cached
        idx_dev = device_put_process_local_cached(idx_arr, NamedSharding(mesh, P()))
        selected = _rows_tree_program(tuple(shardings))(idx_dev, *jax_leaves)
        for pos, val in zip(jax_pos, selected):
            out_leaves[pos] = val
    return jax.tree.unflatten(treedef, out_leaves)


@lru_cache(maxsize=32)
def face4_to_batch(mesh):
    """Volume-preserving face->batch reshard for 4-D stacks ``(B, S, M_x, N_y)``."""
    import lxkit
    from jax import shard_map
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    p = px * py

    def _body(a):
        b, s, m_loc, n_loc = a.shape
        pad = (-b) % p
        if pad:
            a = jnp.pad(a, ((0, pad), (0, 0), (0, 0), (0, 0)))
        if p == 1:
            return a
        local_b = (b + pad) // p
        t = lxkit.all_to_all(
            a.reshape(p, local_b, s, m_loc, n_loc),
            ('x', 'y'), split_axis=0, concat_axis=0, tiled=False,
        )
        return t.reshape(px, py, local_b, s, m_loc, n_loc).transpose(
            2, 3, 0, 4, 1, 5).reshape(local_b, s, px * m_loc, py * n_loc)

    return jax.jit(
        shard_map(_body, mesh=mesh, in_specs=P(None, None, 'x', 'y'),
                  out_specs=P(('x', 'y'), None, None, None), check_vma=False),
        out_shardings=NamedSharding(mesh, P(('x', 'y'), None, None, None)))


@lru_cache(maxsize=None)
def _hermitian_stack(mesh):
    """(A + A^H) / 2 of a face stack, on the face (the eigh input of H'_vv, as the round forms it)."""
    from distrib_la import hermitian_part
    return jax.jit(hermitian_part, out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))


@lru_cache(maxsize=None)
def _mesh_eigh(mesh, n, backend):
    """The whole-mesh plan of a staged stack for the deck's eigh request: an
    explicit ``distributed`` as named; ``auto`` with no room, which is the same
    plan wherever the leg has a whole-mesh eigh and refuses by name where not."""
    import dataclasses
    import distrib_la
    # No room: the staged stack did not fit whole matrices per rank, so the size route
    # (distrib_la resolve guard 1b) may not choose them again. The caller priced the mesh,
    # so the plan names its provider route (a room-0 decision would refuse).
    # Built price-only (room 0 with an 'auto' request is refused at construction), then
    # pinned to its provider route, which no room decides: the room is dropped, and a plan
    # with 'auto' requested and no room takes its provider route for every stack
    # (Plan.stack_route). Writing the resolved route name into requested_batched_route is
    # refused by Plan.batched_route, whose grammar is auto|batch_reshard.
    p = distrib_la.plan('eigh', mesh, n=int(n), backend=backend, budget_bytes=0, price_only=True,
                        **({} if backend == 'auto' else dict(batched_route='auto')))
    return dataclasses.replace(p, budget_bytes=None, price_only=False)


def gram_step_bytes(plan, stack, dtype, kept):
    """Per-rank bytes the Gram step of an even round adds beside the matrices ``stack`` (nb, R, R):
    the iteration on their ``kept`` columns, the eigensolve in their own tiles, or the plan's program."""
    import distrib_la
    nb, side = int(stack[0]), int(stack[-1])
    if kept is not None and kept_by_iteration(plan.mesh, side, kept, plan, nb):
        return kept_subspace_bytes(plan.mesh, side, kept, parents=nb, item=np.dtype(dtype).itemsize)
    in_place = plan.solves_in_place((nb, side, side), dtype)
    return distrib_la.eigh_stack_bytes(plan, stack, dtype, phase="in_place" if in_place else "first")


def staged_eigh(mesh, stack, beside, *, ledger, live, label, backend="auto", dtype=np.complex128, gram_kept=None):
    """The plan of one staged eigh stack ``stack`` (nb, n, n): route (c), whole matrices per rank,
    when its shape price (``distrib_la.eigh_stack_bytes``) beside ``beside`` bytes per rank and
    the ``live`` ledger stages fits the budget AND the 2-D utilization/comm speed crossover
    (``distrib_la.decide_route``) favors local-batch; otherwise the whole mesh
    (``lxkit.memory.admit``, which records the route). Shapes and the
    deck budget only, so every rank decides alike. ``backend`` is the deck's
    eigh request (``LinalgResolution.eigh_backend``) for the whole mesh.
    ``gram_kept``: the stack is an even round's Gram matrix, of which so many
    columns can be kept (``gram_step_bytes``)."""
    import distrib_la
    from lxkit import LibraryNotBuilt, memory
    from gw.tangential_capacity import _local_eigenplan
    nb, n = int(stack[0]), int(stack[-1])
    local = _local_eigenplan(mesh, n)
    # Staged eigh stacks run eagerly: price the first-attempt program (retries price themselves).
    eigh_c = distrib_la.eigh_stack_bytes(local, stack, dtype, phase="first")
    need = int(beside) + eigh_c
    row = ledger.preview(resident_bytes_per_rank=need, workspace_bytes_per_rank=0, concurrent_with=live)
    # ledger.price(row) carries ledger.baseline_bytes_per_rank in operands.fixed while
    # row['available_device_bytes_per_rank'] already subtracted it; add baseline back
    # so admit() tests aggregate <= available without double-charging the driver baseline.
    room_bytes = int(row['available_device_bytes_per_rank']) + int(ledger.baseline_bytes_per_rank)
    local_price = ledger.price(row)
    local_fits = local_price.bytes() <= room_bytes
    req_str = str(backend).strip().lower()
    eigh_room = max(0, int(row['available_device_bytes_per_rank'])
                    - (int(row['aggregate_bytes_per_rank']) - eigh_c))
    whole_avail = (
        int(mesh.size) > 1
        and req_str != "off"
        and distrib_la.distributed_backend_available("eigh", mesh, n=n, backend=req_str)
    )
    dec = distrib_la.decide_route(
        "eigh",
        nb=nb, n=n, dtype=dtype, mesh=mesh,
        room=eigh_room, workspace_bytes=eigh_c,
        whole_mesh_available=whole_avail,
        requested=req_str,
        backend=req_str if req_str in distrib_la.VENDOR_DISTRIBUTED_BACKENDS else None,
        record=False,
    )
    prefer_mesh_speed = local_fits and not dec.local_batch
    mesh_state = {}

    def _mesh_price():
        # Lazily price the whole-mesh backup only when route (c) overflows the room
        # or the 2-D speed crossover prefers the whole mesh, avoiding eager
        # cuSOLVERMp/ScaLAPACK context initialization when route (c) wins.
        if 'price' in mesh_state:
            return mesh_state['price']
        try:
            mesh_plan = _mesh_eigh(mesh, n, str(backend))
            # `beside` already includes the input matrix (`boundaries[k][1]`) and
            # `eigh_stack_bytes(mesh_plan, ...)` already includes `face_out` (Q stack),
            # matching `staged_face_batch_width` and `staged_eigh_context`.
            mesh_need = (row['aggregate_bytes_per_rank'] - need + int(beside)
                         + (distrib_la.eigh_stack_bytes(mesh_plan, stack, dtype, phase="first") if gram_kept is None
                            else gram_step_bytes(mesh_plan, stack, dtype, gram_kept)))
            mesh_state['plan'] = mesh_plan
        except (RuntimeError, LibraryNotBuilt) as refusal:  # no whole-mesh library here: route (c) or that refusal
            mesh_state['refusal'] = refusal
            mesh_need = 0
        mesh_row = dict(row, aggregate_bytes_per_rank=mesh_need, workspace_bytes_per_rank=0,
                        resident_bytes_per_rank=mesh_need - row['aggregate_bytes_per_rank'] + need)
        mesh_state['price'] = ledger.price(mesh_row) + memory.Price(outside=memory.contexts())
        return mesh_state['price']

    site = f"tangential {label} eigh stack {nb} x {n}^2"
    if prefer_mesh_speed:
        _mesh_price()
        mesh_ok = (
            'refusal' not in mesh_state
            and mesh_state['plan'].capacity_refusal is None
            and not mesh_state['plan'].is_native
            and mesh_state['plan'].backend != distrib_la.ONE_DEVICE
        )
        candidates = (
            (('whole mesh', mesh_state['price']), ('route (c)', local_price))
            if mesh_ok else (('route (c)', local_price),)
        )
    else:
        candidates = (('route (c)', local_price), ('whole mesh', _mesh_price))

    if memory.admit(site, candidates, room_bytes) == 'route (c)':
        return local
    if 'refusal' in mesh_state:
        raise mesh_state['refusal']
    mesh_plan = mesh_state['plan']
    mesh_plan.require_capacity(site)
    return mesh_plan


def staged_scalar_bytes(*, parents, ranks, side, carrier, packed, ordered, infinity_width=0, item=16):
    """Per-rank bytes of one scalar round's staged reduction of ``parents`` parents.

    Returns ``(stacks, boundaries)``: peak stacked arrays across the stage boundaries and
    ``((extent, stacks_live_beside_eigh), ...)`` for each decoupled eigensolve
    (``(H'_vv, Schur, reduced)`` when ``ordered``, else ``(Gram, Ritz)``). ``item`` is 8 for a
    round in real arithmetic (even only).
    """
    n = int(packed)
    per_rank = lambda elements: -(-int(item) * int(elements) * int(parents) // int(ranks))
    if ordered:
        hvv = int(side) // 2
        c = min(hvv, max(1, int(carrier))) if carrier is not None else hvv
        two = 2 * c
        members = 6 * hvv * hvv + 2 * n * hvv
        restricted = 2 * two * two + 2 * c * c + n * two
        ritz = 2 * two * two + n * two
        outputs = n * int(side) + n * two
        stacks = max(members + hvv * hvv + restricted,
                     restricted + c * c + 2 * two * two,
                     ritz + two * two + outputs)
        return per_rank(stacks), (
            (hvv, per_rank(members)),
            (c, per_rank(restricted)),
            (two, per_rank(ritz)),
        )
    from gw.tangential_capacity import even_reduction_entries
    r = int(side)
    w = min(r, max(1, int(carrier))) if carrier is not None else r
    # The infinity panels are among the entries handed on; the states are spent by then.
    stacks = even_reduction_entries(side=r, packed=n, infinity=int(infinity_width), kept=w)[0]
    kept_stage = 3 * w * w + n * w + w * int(infinity_width)
    # The Gram step runs beside its own operand: the panels wait on the host when it needs their room.
    return per_rank(stacks), (
        (r, per_rank(r * r)),
        (w, per_rank(kept_stage)),
    )


def staged_face_batch_width(meta, resolution, *, mesh, ledger, upstream, side, nq, ordered,
                            carrier=None, infinity_width=0, held=0, selection=None, max_width=None,
                            held_batch: int = 1):
    """Largest balanced whole-mesh parent batch ``<= min(nq, P, max_width)`` whose selection,
    staged reduction stacks, and model-phase pricing fit the ledger, priced purely from shapes
    (zero XLA compiles).

    Returns ``(width, receipt)`` compatible with :func:`face_batch_width` and
    :func:`route_summary`.
    """
    import distrib_la
    from gw.tangential_capacity import ConstructorCapacity, _local_eigenplan

    nq_i, ranks = max(1, int(nq)), int(mesh.size)
    n = int(meta.n_rmu_padded)
    budget = ConstructorCapacity(meta, resolution, mesh_xy=mesh, ledger=ledger,
                                 upstream=upstream, execution='face')
    budget.one_support = not ordered
    local_n = _local_eigenplan(mesh, n)
    n_dense = max(1, int((selection or {}).get('sample_batch', 1)))
    n_held = max(1, int(held_batch))
    req_str = str(getattr(resolution, 'eigh_backend', 'auto') if resolution is not None else 'auto').strip().lower()
    req_backend = req_str if req_str in distrib_la.VENDOR_DISTRIBUTED_BACKENDS else None
    whole_ok = ranks > 1 and req_str != "off"
    width = min(nq_i, ranks)
    if max_width is not None:
        width = min(width, max(1, int(max_width)))
    from lxkit import memory as _lx_mem

    mesh_plan_cache: dict[int, object | None] = {}

    def _get_mesh_plan(m: int):
        m_i = int(m)
        if m_i not in mesh_plan_cache:
            try:
                mesh_plan_cache[m_i] = _mesh_eigh(mesh, m_i, req_str)
            except (RuntimeError, ValueError):
                mesh_plan_cache[m_i] = None
        return mesh_plan_cache[m_i]

    def _local_eigh_fits(nb_eigh, m):
        return distrib_la.decide_route(
            "eigh", nb=nb_eigh, n=m, dtype=np.complex128, mesh=mesh,
            room=1 << 60, workspace_bytes=1, whole_mesh_available=whole_ok,
            requested=req_str, backend=req_backend, record=False,
        ).local_batch

    def _eigh_ws_n(nb_eigh: int) -> int:
        if _local_eigh_fits(nb_eigh, n):
            return int(distrib_la.eigh_stack_bytes(
                local_n, (int(nb_eigh), n, n), np.complex128, phase="first"))
        mp = _get_mesh_plan(n)
        if mp is not None:
            return int(distrib_la.eigh_stack_bytes(
                mp, (int(nb_eigh), n, n), np.complex128, phase="first"))
        return int(-(-4 * 16 * n * n // ranks))

    model_side = min(int(side), int(carrier)) if carrier is not None else int(side)

    def _eval(w):
        budget.batch_width, budget.program_bytes, budget.resharded_eigh_scratch = w, 0, 0
        prior_outputs = (int(held) * (((nq_i - 1) // w) * w) + nq_i - 1) // nq_i
        model_ws = _eigh_ws_n(w)
        budget.native_queries[("eigh", ((int(w), n, n),))] = int(model_ws)
        sel_row = None
        if selection is not None:
            sel_res = budget.resident_quote(side, phase='selection', **selection)['resident_bytes_per_rank']
            sel_ws = max(model_ws, _eigh_ws_n(w * n_dense))
            sel_row = ledger.preview(
                resident_bytes_per_rank=sel_res + prior_outputs,
                workspace_bytes_per_rank=sel_ws, concurrent_with=upstream)
        model_res = budget.resident_quote(
            model_side, phase='model', sample_batch=n_held,
        )['resident_bytes_per_rank']
        # Passivity is certified matrix-free via Lanczos (zero n x n eigh workspace).
        model_row = ledger.preview(
            resident_bytes_per_rank=model_res + prior_outputs,
            workspace_bytes_per_rank=0, concurrent_with=upstream)
        stacks_b, bounds = staged_scalar_bytes(
            parents=w, ranks=ranks, side=side, carrier=carrier, packed=n,
            ordered=ordered, infinity_width=infinity_width)
        # An even round of one parent has spent its states by the assembly's peak; its infinity panels
        # are among the stacks.
        held_panels = -(-16 * w * (3 * n * int(side) + 5 * n * int(infinity_width)) // ranks) if ordered or w > 1 else 0
        prog_1 = face_reduction_bytes(mesh, 1, rows=n, side=side, carrier=carrier, ordered=ordered)
        red_row = ledger.preview(
            resident_bytes_per_rank=stacks_b + held_panels + prior_outputs + prog_1,
            workspace_bytes_per_rank=0, concurrent_with=upstream)
        # Price every decoupled eigh boundary on the actual route staged_eigh will pick
        # (route (c) local-batch or whole-mesh fallback), so parent_batch steps down
        # cleanly until BOTH GEMM stages AND all decoupled eigh stacks fit the ledger.
        held_inf = -(-16 * w * 5 * n * int(infinity_width) // ranks)
        ctx_outside = int(_lx_mem.contexts().at(ranks)) if whole_ok else 0
        eigh_rows = []
        for k, (m, bound) in enumerate(bounds):
            m_i = int(m)
            base_eigh = int(bound) + held_inf + prior_outputs
            local_row = None
            if _local_eigh_fits(w, m_i):
                local_ws = int(distrib_la.eigh_stack_bytes(
                    _local_eigenplan(mesh, m_i), (int(w), m_i, m_i), np.complex128, phase="first"))
                local_row = ledger.preview(
                    resident_bytes_per_rank=base_eigh + local_ws,
                    workspace_bytes_per_rank=0, concurrent_with=upstream)
                if local_row['device_budget_status'] == 'PASS' or not whole_ok:
                    eigh_rows.append(local_row)
                    continue
            mp = _get_mesh_plan(m_i) if whole_ok else None
            if mp is not None and getattr(mp, "capacity_refusal", None) is None:
                stack = (int(w), m_i, m_i)
                mp_ws = (gram_step_bytes(mp, stack, np.complex128, carrier or m_i) if k == 0 and not ordered
                         else distrib_la.eigh_stack_bytes(mp, stack, np.complex128, phase="first"))
                if mp_ws is None:
                    mp_ws = -(-(int(w) + 3) * 16 * m_i * m_i // ranks)
                mesh_row = ledger.preview(
                    resident_bytes_per_rank=base_eigh + int(mp_ws) + ctx_outside,
                    workspace_bytes_per_rank=0, concurrent_with=upstream)
                if mesh_row['device_budget_status'] != 'PASS':
                    if local_row is not None:
                        cand_local = local_row
                    else:
                        local_ws = int(distrib_la.eigh_stack_bytes(
                            _local_eigenplan(mesh, m_i), (int(w), m_i, m_i), np.complex128, phase="first"))
                        cand_local = ledger.preview(
                            resident_bytes_per_rank=base_eigh + local_ws,
                            workspace_bytes_per_rank=0, concurrent_with=upstream)
                    if (
                        cand_local['device_budget_status'] == 'PASS'
                        or cand_local['aggregate_bytes_per_rank'] < mesh_row['aggregate_bytes_per_rank']
                    ):
                        mesh_row = cand_local
                eigh_rows.append(mesh_row)
            elif local_row is not None:
                eigh_rows.append(local_row)
            else:
                local_ws = int(distrib_la.eigh_stack_bytes(
                    _local_eigenplan(mesh, m_i), (int(w), m_i, m_i), np.complex128, phase="first"))
                eigh_rows.append(ledger.preview(
                    resident_bytes_per_rank=base_eigh + local_ws,
                    workspace_bytes_per_rank=0, concurrent_with=upstream))
        return sel_row, red_row, model_row, eigh_rows, prior_outputs, stacks_b, bounds, prog_1

    def _fits(sel_r, red_r, mod_r, eigh_rs):
        return (
            (sel_r is None or sel_r['device_budget_status'] == 'PASS')
            and red_r['device_budget_status'] == 'PASS'
            and mod_r['device_budget_status'] == 'PASS'
            and all(r['device_budget_status'] == 'PASS' for r in eigh_rs)
        )

    while True:
        sel_row, red_row, model_row, eigh_rows, prior_outputs, stacks_b, bounds, prog_1 = _eval(width)
        if _fits(sel_row, red_row, model_row, eigh_rows) or width == 1:
            break
        ratios = [
            width * row['available_device_bytes_per_rank'] // row['aggregate_bytes_per_rank']
            for row in (sel_row, red_row, model_row, *eigh_rows)
            if row is not None and row['device_budget_status'] != 'PASS' and row['aggregate_bytes_per_rank'] > 0
        ]
        width = max(1, min(width - 1, min(ratios) if ratios else width - 1))

    # Balance round sizes evenly across the chosen round count (no sparse tail rounds).
    n_rounds = -(-nq_i // width)
    balanced = -(-nq_i // n_rounds)
    if balanced != width:
        width = balanced
        sel_row, red_row, model_row, eigh_rows, prior_outputs, stacks_b, bounds, prog_1 = _eval(width)

    # If any decoupled eigh stack barely overflows route (c) at ``width`` (forcing
    # serial whole-mesh cuSOLVERMp/ScaLAPACK), step up the balanced round count
    # while local-batch utilization ``w / P`` still beats 2D distributed efficiency.
    def _route_c_overflow(w, bnds, prior_o):
        held_inf = -(-16 * w * 5 * n * int(infinity_width) // ranks)
        return [
            int(m) for m, bound in bnds
            if ledger.preview(
                resident_bytes_per_rank=(
                    bound + held_inf + prior_o + distrib_la.eigh_stack_bytes(
                        _local_eigenplan(mesh, m), (w, m, m), np.complex128, phase="first")),
                workspace_bytes_per_rank=0, concurrent_with=upstream,
            )['device_budget_status'] != 'PASS'
        ]

    overflow_m = _route_c_overflow(width, bounds, prior_outputs)
    if overflow_m and ranks > 1:
        max_m = max(overflow_m)
        seen = {width}
        for nr in range(n_rounds + 1, nq_i + 1):
            w_c = -(-nq_i // nr)
            if w_c in seen:
                continue
            seen.add(w_c)
            if not _local_eigh_fits(w_c, max_m):
                break
            ev_c = _eval(w_c)
            sel_c, red_c, mod_c, eigh_c, prior_c, _, bounds_c, _ = ev_c
            if _fits(sel_c, red_c, mod_c, eigh_c) and not _route_c_overflow(w_c, bounds_c, prior_c):
                width = w_c
                sel_row, red_row, model_row, eigh_rows, prior_outputs, stacks_b, bounds, prog_1 = ev_c
                break

    receipt = dict(
        parent_batch=int(width),
        program_bytes_per_rank=int(prog_1),
        staged_stacks_bytes_per_rank=int(stacks_b),
        selection=sel_row,
        reduction=red_row,
        model=model_row,
        eigh=eigh_rows,
        prior_output_bound_per_rank=int(prior_outputs),
        resharded_eigh_scratch_per_rank=0,
    )
    return int(width), receipt


def staged_eigh_context(
    ledger,
    prefix: str,
    boundaries,
    base_live,
    stack_stage,
    *,
    held_extra: int = 0,
    runs_in: str | None = None,
    restore_room_bytes: int = 0,
    phase: str | None = None,
    gram_kept: int | None = None,
):
    """Return the ``eigh_rows(k, plan, stack)`` context manager for decoupled face eighs; with
    ``gram_kept`` the first is an even round's Gram step (:func:`gram_step_bytes`)."""
    from contextlib import contextmanager
    import distrib_la

    @contextmanager
    def eigh_row(k, plan, stack):
        saved_room = ledger.room_bytes
        restore = int(restore_room_bytes) > 0 and saved_room is not None and saved_room > 0
        if restore:
            cap = max(0, ledger.device_budget_bytes_per_rank - ledger.baseline_bytes_per_rank)
            ledger.room_bytes = min(cap, saved_room + int(restore_room_bytes))
        try:
            eigh_kw = {} if phase is None else {"phase": phase}
            res_kw = {} if runs_in is None else {"runs_in": runs_in}
            stage_name = ledger.reserve(
                f"{prefix}.eigh{k}.{len(ledger.entries)}",
                resident_bytes_per_rank=(
                    boundaries[k][1] + int(held_extra)
                    + (gram_step_bytes(plan, stack.shape, stack.dtype, gram_kept) if k == 0 and gram_kept is not None
                       else distrib_la.eigh_stack_bytes(plan, stack.shape, stack.dtype, **eigh_kw))
                ),
                workspace_bytes_per_rank=0,
                concurrent_with=base_live,
                **res_kw,
            )["stage"]
        finally:
            if restore:
                ledger.room_bytes = saved_room
        ledger.live_stages = (*base_live, stage_name)
        try:
            yield
        finally:
            ledger.live_stages = (*base_live, stack_stage)

    return eigh_row


def stage_width(ledger, resident, program, width, *, live):
    """The widest of ``width``, ceil(width/2), ... whose stage program (``program(w)`` bytes per
    rank, priced from the shapes) fits beside ``resident`` and the ``live`` stages; at least 1.
    The stage programs batch their parents' face GEMMs, so a wider stage runs the SUMMA panels
    at a higher fraction of peak; the width moves no number."""
    w = int(width)
    while w > 1 and ledger.preview(resident_bytes_per_rank=int(resident) + int(program(w)),
                                   workspace_bytes_per_rank=0,
                                   concurrent_with=live)['device_budget_status'] != 'PASS':
        w = -(-w // 2)
    return w


def _run_stages(mesh, nq, width, program, *stacks):
    """``program`` over every ``width`` parents of the stacks, its outputs written into one stack
    for every parent; clamps the last start so every sub-batch shares one fixed shape."""
    nq_i, w_i = int(nq), int(width)
    if w_i >= nq_i:
        return program(*stacks)

    def parts():
        for i0 in range(0, nq_i, w_i):
            start = min(i0, nq_i - w_i)
            idx = np.arange(start, start + w_i, dtype=np.int32)
            yield start, program(*parent_rows(mesh, stacks, idx))
    return _assemble(mesh, nq_i, parts())


@lru_cache(maxsize=None)
def _stage_programs(mesh, ordered, odd_moments, keep_budget, retain_span, gram_keep, carrier,
                    density_gram=False):
    """The four stage programs of the ordered staged face reduction, each jitted on the face."""
    from gw.tangential_pencil import assemble_ordered_paired_pencil
    from gw.tangential_reduction import paired_members, keep_stage, paired_stage, output_stage
    from gw.tangential_gates import sort_tangential_columns, apply_tangential_zero_policy, ordered_moment_identity
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1 as gates
    if not ordered:
        raise ValueError('_stage_programs is the ordered reduction; even route uses _even_stage_programs')
    mm = face_matmul(mesh)
    ms = NamedSharding(mesh, P(None, 'x', 'y'))

    # The stage dicts cross program boundaries, so they carry arrays only; a stage's
    # static extents are read back from the shapes it holds (R = 2 hvv, half from the
    # inverse nodes, the kept width from its mask) before the equations run. A stage
    # returns only what it computes: the keys it passes through unchanged are named
    # (at trace time, ``passthrough``) and the caller keeps its own stacks for them,
    # so no program copies a held stack.
    arrays = lambda d: {k: v for k, v in d.items() if not isinstance(v, int)}
    passthrough = {}

    def new_only(name, before, after):
        same = tuple(sorted(k for k, v in after.items() if k in before and v is before[k]))
        passthrough[name] = same
        return arrays({k: v for k, v in after.items() if k not in same})

    def extents(stage):
        return dict(stage, side=2 * int(stage['scale'].shape[-1]), half=int(stage['inverse'].shape[-1]),
                    **({'width': int(stage['kept'].shape[-1])} if 'kept' in stage else {}))

    def stage1(points, active, q, o, d, infinity):
        pencil = assemble_ordered_paired_pencil(
            [(points, q, o, d)], infinity if odd_moments else None, active,
            matmul=mm, matrix_sharding=ms)
        stage = paired_members(pencil, active, gates=gates, matrix_sharding=ms,
                               density_gram=density_gram)
        if density_gram == 'incident-2eV':
            from distrib_la import checked_local_eigh
            from gw.tangential_incident import condition_incident_gram
            rep = NamedSharding(mesh, P())
            stage = condition_incident_gram(
                stage, (None, None, None, points), active, gates=gates, matrix_sharding=ms,
                eigh=lambda a: checked_local_eigh(jax.lax.with_sharding_constraint(a, rep)))
        stage['paired'] = jnp.broadcast_to(stage['paired'], (points.shape[0],))
        return arrays(stage)

    def stage2(stage, gamma, u):
        return new_only('keep', stage, keep_stage(extents(stage), gamma, u, matmul=mm, gates=gates,
            keep_budget=keep_budget, retain_span=retain_span, matrix_sharding=ms, gram_keep=gram_keep, carrier=carrier))

    def stage3(stage, gamma_r, u_r):
        return new_only('paired', stage, paired_stage(extents(stage), gamma_r, u_r, matmul=mm, gates=gates,
                                                      matrix_sharding=ms, gram_keep=gram_keep))

    def stage4(stage, mu, rotation, infinity):
        reduced = output_stage(extents(stage), mu, rotation, matmul=mm, gates=gates, retain_span=retain_span,
                               matrix_sharding=ms)
        model, signed, reduction = reduced[:3]
        if not retain_span and keep_budget is not None and carrier is not None:
            # Scalar checks read only the 2*carrier solved halves, keeping check_round's
            # signature fixed when the pencil side varies across rounds.
            signed = tuple(array[..., :2 * max(1, int(carrier))] for array in signed)
        retained = ordered_moment_identity(signed, infinity, matmul=mm) if odd_moments else {}
        model, zero = apply_tangential_zero_policy(model, gates=gates)
        zero['zero_policy'] = zero['zero_policy'] & reduction['infinite_weight_ok']
        model, permutation = sort_tangential_columns(model, matrix_sharding=ms)
        result = model, signed, (reduction, zero, retained, permutation)
        return (*result, reduced[3]) if retain_span else result
    return tuple(face_program(fn, mesh, outputs='mixed' if i < 3 else 'parent')
                 for i, fn in enumerate((stage1, stage2, stage3, stage4))), passthrough


@lru_cache(maxsize=None)
def _even_stage_programs(mesh, keep_budget, carrier, density_gram=False):
    """The three pure-GEMM stage programs of the TRS-even staged face reduction."""
    from gw.tangential_pencil import assemble_tangential_pencil, col_norm2
    from gw.tangential_reduction import even_members, even_keep_stage, even_output_stage
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates

    mm = face_matmul(mesh)
    ms = NamedSharding(mesh, P(None, 'x', 'y'))
    eff_carrier = (face_ritz_carrier(mesh, keep_budget)
                   if (keep_budget is not None and carrier is None) else carrier)

    def stage1(points, active, q, o, d, infinity):
        pencil = assemble_tangential_pencil([(points, q, o, d)], infinity, matmul=mm)
        rounding = dict(points=points, derivative_norm=jnp.linalg.norm(d, axis=-2),
                        rows=int(q.shape[-2]))
        if density_gram:
            rounding["q_norm2"] = col_norm2(q, matrix_sharding=ms)
        return even_members(
            pencil, active, rounding=rounding, matrix_sharding=ms,
            density_gram=density_gram, r_inf=int(infinity[0].shape[-1]))

    def stage2(stage, gamma, u):
        return even_keep_stage(
            stage, gamma, u, matmul=mm, gates=gates, keep_budget=keep_budget,
            matrix_sharding=ms, carrier=eff_carrier)

    def stage3(stage, poles, rotation):
        return even_output_stage(
            stage, poles, rotation, matmul=mm, gates=gates, matrix_sharding=ms)

    return tuple(face_program(fn, mesh, outputs='mixed' if i < 2 else 'parent')
                 for i, fn in enumerate((stage1, stage2, stage3)))


@lru_cache(maxsize=16)
def _even_vector_programs(mesh, finite, r_inf, rows, density_gram, real_paired):
    """The replicated-vector work of :func:`face_even_members`: ``(phase weights, equilibration)``.

    Compiled, not eager: the nodes and the mask are host tables, and a vector formed from them alone
    would live on this process's device only. The tiles' vectors come and go in the tile-interleaved
    order, the equations read the logical one (finite columns, then the infinity block).
    """
    from gw.tangential_pencil import join_vectors, split_vectors
    from gw.tangential_reduction import (even_density_gram_weights, even_density_gram_weights_real_paired,
                                         even_scales)
    ms, p = NamedSharding(mesh, P(None, 'x', 'y')), int(mesh.shape['x'])
    logical = lambda v: jnp.concatenate(split_vectors(v, (finite, r_inf), p), axis=-1)

    def weights(nodes, active, q_norm2):
        if real_paired:
            panel = jax.ShapeDtypeStruct((*q_norm2.shape[:1], rows, finite), jnp.float64)
            return even_density_gram_weights_real_paired(*nodes, (panel, None), active, q_norm2=q_norm2)
        return even_density_gram_weights(*nodes, None, active, q_norm2=q_norm2)

    def equilibrate(nodes, active, diagonal, o_norm2, d_norm2, q_norm2, phases):
        h = dict(q_norm2=q_norm2, phase_terms=tuple(logical(v) for v in phases))
        if real_paired:
            h.update(_real_paired=True, sigma=nodes[0], omega=nodes[1], pair=nodes[2])
        scale, ok, bound = even_scales(
            logical(diagonal), jnp.sqrt(logical(o_norm2)), active, h, matrix_sharding=ms, density_gram=density_gram,
            rounding=dict(points=nodes[0], derivative_norm=jnp.sqrt(d_norm2), rows=rows))
        return join_vectors((scale[:, :finite], scale[:, finite:]), p), ok, bound
    rep = NamedSharding(mesh, P())
    return jax.jit(weights, out_shardings=rep), jax.jit(equilibrate, out_shardings=rep)


def face_even_members(panels, infinity, nodes, active, *, mesh, density_gram, real_paired):
    """Stage 1 of the TRS-even face reduction: the equilibrated Gram matrix and what the later stages read.

    ``panels`` is the caller's list ``[Q, WQ, dWQ]`` of packed columns [b,n,F] and comes back empty:
    each array is deleted when the last product that reads it has run. ``nodes`` are the [b,F] tables
    ``(sigma, omega, pair)`` of real-paired states or ``(s,)``, ``active`` the [b,R] mask, finite
    columns first. Returns the implicit-``H`` stage of ``even_members`` with its pencil axis
    tile-interleaved ([finite | infinity] on every rank).

    Largest live set: the products A and D [R,R] with Q^ and O^ [n,R]; then G, in D's tile, beside A and
    a sixteenth of the division's temporaries (``gram_tiles_program``).
    """
    from gw.tangential_pencil import col_norm2, gram_tiles_program, tile_panels_program
    from gw.tangential_reduction import _face_diagonal_real
    mm, ms = face_matmul(mesh), NamedSharding(mesh, P(None, 'x', 'y'))
    q, o, d = panels
    panels.clear()
    qi, m1qi, m3qi = infinity
    rows, finite, r_inf = int(q.shape[-2]), int(q.shape[-1]), int(qi.shape[-1])
    nodes = tuple(nodes)
    weights, equilibrate = _even_vector_programs(mesh, finite, r_inf, rows, bool(density_gram), bool(real_paired))
    join, scaled = tile_panels_program(mesh, "join"), tile_panels_program(mesh, "both")

    q_norm2, d_norm2 = (col_norm2(x, matrix_sharding=ms) for x in (q, d))
    q_all = _spent(join(q, qi), q)
    d_all = _spent(tile_panels_program(mesh, "pad", r_inf)(d), d)
    gram = _spent(mm(q_all, d_all, transa='C'), d_all)
    o_all = _spent(join(o, 2 * m1qi), o)
    a = jax.block_until_ready(mm(o_all, q_all, transa='C'))
    q = _spent(tile_panels_program(mesh, "head", r_inf)(q_all), q_all)          # the finite columns again
    phase_weights = (weights(nodes, active, q_norm2),) if density_gram else ()
    gram, phases = gram_tiles_program(mesh, finite, bool(real_paired), bool(density_gram))(
        a, gram, phase_weights, nodes, nodes)
    diagonal = _spent(_face_diagonal_real(gram, ms), a)
    scale, diagonal_ok, bound = equilibrate(
        nodes, active, diagonal, col_norm2(o_all, matrix_sharding=ms), d_norm2, q_norm2, phases)
    return dict(
        g_inf=tile_panels_program(mesh, "tail", r_inf)(gram), g_eq=scaled(gram, scale, scale),
        output_eq=tile_panels_program(mesh, "cols")(o_all, scale), scale=scale, diagonal_ok=diagonal_ok,
        rounding_bound=bound, q_f=q, qi=qi, m3qi=m3qi,
        **(dict(zip(('h_sigma', 'h_omega', 'h_pair'), nodes)) if real_paired else dict(h_points=nodes[0])))


@lru_cache(maxsize=16)
def _even_project_programs(mesh):
    import distrib_la
    from gw.tangential_reduction import (_implicit_h_factors, _implicit_h_matrix, even_projected_outputs,
                                         even_ritz_stage)
    ms = NamedSharding(mesh, P(None, 'x', 'y'))
    kw = dict(matmul=face_matmul(mesh), matrix_sharding=ms)
    return (face_program(partial(even_projected_outputs, tiled=True, **kw), mesh, outputs='mixed'),
            distrib_la.cuda_lhs_jit(mesh, partial(_implicit_h_factors, tiled=True, **kw),
                                    out_shardings=(ms, ms), donate_argnums=(0, 1)),
            face_program(partial(_implicit_h_matrix, **kw), mesh),
            face_program(partial(even_ritz_stage, matrix_sharding=ms), mesh, outputs='mixed'))


def face_even_project(stage, basis, *, mesh):
    """``even_project_stage`` on the face, step by step; ``basis["z"]`` and ``basis["gz"]`` are consumed.

    In one program four more [R,K] matrices were live than the two it starts from. The products that
    read ``z`` come first and are small; then ``z`` and ``gz`` turn into the two factors of H in place.
    """
    outputs_of, factors_of, matrix_of, ritz_of = _even_project_programs(mesh)
    panels = {k: stage[k] for k in ('scale', 'output_eq', 'q_f', 'qi', 'm3qi', 'g_inf') if k in stage}
    outputs = jax.block_until_ready(outputs_of(panels, basis['z']))
    nodes = {k: stage[k] for k in ('scale', 'q_f', 'g_inf', 'h_sigma', 'h_omega', 'h_pair', 'h_points') if k in stage}
    factors = factors_of(basis['gz'], basis['z'], nodes)
    h_outputs = outputs.pop('h_outputs')
    h_z = _spent(matrix_of(factors, h_outputs), *factors, *h_outputs)
    return ritz_of(dict(scale=stage['scale'], diagonal_ok=stage['diagonal_ok']),
                   {k: basis[k] for k in ('metric', 'kept', 'scalars')}, outputs, h_z)


@lru_cache(maxsize=32)
def even_gram_action_program(mesh, keep_budget, width):
    """``(G, gamma, U) -> G Z`` on the kept directions (``even_gram_action``), jitted on the face."""
    from gw.tangential_reduction import even_gram_action
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    ms = NamedSharding(mesh, P(None, 'x', 'y'))
    return face_program(partial(even_gram_action, matmul=face_matmul(mesh), gates=gates, keep_budget=keep_budget,
                                width=int(width), matrix_sharding=ms), mesh)


#: The kept subspace of the Gram matrix, and of W at the imaginary supports and infinity, by iteration
#: (``face_kept_subspace``): from this side on (a whole eigensolve of 12,800 takes 3 s, and a fit makes five of
#: them one after the other; the iteration 1 s), the columns carried over the kept number, and the products
#: before the first check. The columns decide the convergence: on a 368-atom cell (20,000 centroids,
#: side 52,736, kept 15,000) the Gram eigenvalue at 1.1 times the kept number is 0.47 of the last kept
#: one, at 1.4 times 0.06, and every product gains that factor.
SUBSPACE_MIN_SIDE = 12288
SUBSPACE_OVERSAMPLING = 1.4
SUBSPACE_PRODUCTS = 5
#: A check costs as much as three products or more (its eigenproblem), so the first one tells how many
#: products are missing (``_next_shifts``); more than SUBSPACE_ROUND cost what the eigensolver does.
SUBSPACE_CHECKS = 3
SUBSPACE_ROUND = 16
#: Columns of an orthonormal basis whose rows a rank gathers at a time to deflate others with.
DEFLATION_COLUMNS = 4096
#: A basis whose overlap matrix is further from the identity than this, on random vectors, is made anew: a
#: thousandth of SUBSPACE_ERROR. On the cell above the bases had 7e-14 (W) and 1.5e-12 (the Gram matrix).
BASIS_DEFECT = 1e-10
#: The subspace is accepted when every kept eigenvalue is exact to this part of itself. The last one
#: before the cut converges last; a multiplet across the cut is then still recognised (relative 1e-6).
#: On the same cell 5e-7 (four products) moved no quasiparticle energy by more than 1.9e-6 eV, and 1.1
#: times the kept number with four products moved them by 1e-5 eV around the gap and 2 meV where Sigma
#: is steep.
SUBSPACE_ERROR = 1e-7
_SUBSPACE_SEED = 20261230


def kept_by_iteration(mesh, side, kept, plan, parents=1):
    """Whether the ``kept`` largest eigenvalues of ``parents`` Gram matrices come from
    :func:`face_kept_subspace`: a side large enough, a subspace of at most half of it, and not a stack
    whose ``plan`` keeps every device busy with a whole matrix of its own."""
    import distrib_la
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    if px != py or getattr(plan, "backend", None) == "off" or getattr(plan, "requested", None) == "off":
        return False
    own_device = plan.batched_route == distrib_la.ROUTE_BATCH_RESHARD and int(parents) >= int(mesh.size)
    return (int(side) >= SUBSPACE_MIN_SIDE and 2 * subspace_columns(mesh, kept) <= int(side)
            and int(mesh.size) > 1 and not own_device)


def kept_subspace_bytes(mesh, side, kept, *, parents=1, item=8):
    """Per-rank bytes :func:`face_kept_subspace` adds beside G: four panels of its columns."""
    return -(-4 * int(parents) * int(item) * int(side) * subspace_columns(mesh, kept) // int(mesh.size))


def subspace_columns(mesh, kept):
    """Columns ``face_kept_subspace`` carries for ``kept`` wanted eigenvectors: whole blocks of 256 per
    rank, the solver's block and a tile that halves evenly."""
    p = int(mesh.shape['x'])
    per_rank = int(np.ceil(SUBSPACE_OVERSAMPLING * int(kept) / p))
    return p * (per_rank if per_rank <= 256 else -(-per_rank // 256) * 256)


@lru_cache(maxsize=16)
def _subspace_programs(mesh):
    """Jitted pieces of :func:`face_kept_subspace` on face panels; the split and the join of columns are
    rank-local (tile-interleaved order, any order serves a subspace)."""
    from types import SimpleNamespace
    import distrib_la
    from common.collectives import ordered_psum
    from gw.tangential_directions import _rsvd_face_probe_local
    from gw.tangential_pencil import col_norm2
    mm, face = face_matmul(mesh), P(None, 'x', 'y')
    named, p = NamedSharding(mesh, face), int(mesh.shape['x'])

    def tiles(fn, n_in, n_out=1, donate=()):
        body = jax.shard_map(fn, mesh=mesh, in_specs=(face,) * n_in, out_specs=face if n_out == 1 else (face,) * n_out,
                             check_vma=False)
        return jax.jit(body, out_shardings=named if n_out == 1 else (named,) * n_out, donate_argnums=donate)

    def deflate(q, c):
        # ``c`` less its part in the span of the orthonormal ``q``, on each rank's own rows: those of q
        # travel along y, a piece of its columns at a time, and the overlaps q^H c are summed over x.
        # The stepped product (``mm``) would exchange once for every p * FACE_PANEL_DEPTH of the n rows.
        # Twice is enough: the second pass removes what the first one's rounding left.
        cols = int(q.shape[-1])
        pieces = next(k for k in range(1, cols + 1) if cols % k == 0 and p * cols <= k * DEFLATION_COLUMNS)

        def step(i, c):
            part = jax.lax.dynamic_slice_in_dim(q, (i % pieces) * (cols // pieces), cols // pieces, axis=2)
            rows = jax.lax.all_gather(jnp.moveaxis(part, 2, 0), 'y', axis=0, tiled=True)
            rows = jnp.moveaxis(rows, 1, 0)                                      # the transpose of q's rows [b,w,n/p]
            return c - jnp.swapaxes(rows, 1, 2) @ ordered_psum(rows.conj() @ c, 'x')
        return jax.lax.fori_loop(0, 2 * pieces, step, c)

    def defect(q):
        # The largest entry of (Q^H Q - 1) z for eight random z, over the columns of q that are not zero.
        key = jax.random.fold_in(jax.random.key(_SUBSPACE_SEED), jax.lax.axis_index('y'))
        live = (ordered_psum(jnp.sum(jnp.abs(q) ** 2, axis=1), 'x') > 0.5)[..., None]
        z = jnp.where(live, jax.random.normal(key, (*q.shape[::2], 8), jnp.float64), 0).astype(q.dtype)
        back = ordered_psum(jnp.swapaxes(q.conj(), 1, 2) @ ordered_psum(q @ z, 'y'), 'x')
        return jax.lax.pmax(jnp.max(jnp.where(live, jnp.abs(back - z), 0)), ('x', 'y'))
    face_jit = lambda fn, **kw: distrib_la.cuda_lhs_jit(mesh, fn, out_shardings=named, **kw)
    @jax.jit
    def residual2(u, gu, theta):
        return col_norm2(gu - u * theta[:, None, -int(u.shape[-1]):], matrix_sharding=named)
    product = face_jit(mm)
    return SimpleNamespace(
        probe=lru_cache(maxsize=4)(lambda n, ell: tiles(partial(
            _rsvd_face_probe_local, m_loc=n // p, k_loc=ell // p, seed=_SUBSPACE_SEED, dtype=jnp.float64), 1)),
        start=face_jit(lambda g, probe: mm(g, probe.astype(g.dtype)), donate_argnums=(1,)),
        product=product, deflate=tiles(deflate, 2, donate=(1,)),
        shifted=jax.jit(lambda y, q, shift: y - shift[:, None, None] * q, out_shardings=named, donate_argnums=(0,)),
        halves=tiles(lambda t: tuple(jnp.split(t, 2, axis=-1)), 1, 2),
        join=tiles(lambda a, b: jnp.concatenate((a, b), axis=-1), 2),
        panel=face_jit(lambda y: distrib_la.face_chol_qr2(y, mesh, fallback_eigh=True, shifted=True)),
        defect=jax.jit(jax.shard_map(defect, mesh=mesh, in_specs=(face,), out_specs=P(), check_vma=False)),
        projected=face_jit(lambda q, y: distrib_la.hermitian_part(mm(q, y, transa='C'))),
        residual2=residual2, p=p,
        last=lambda width: lambda s: s if s.shape[-1] == width else _last_columns(mesh, width)(s),
        spectrum=lru_cache(maxsize=4)(lambda side: jax.jit(
            lambda t: jnp.pad(t, ((0, 0), (side - t.shape[-1], 0))), out_shardings=NamedSharding(mesh, P()))))


@lru_cache(maxsize=16)
def _last_columns(mesh, width):
    return jax.jit(lambda s: s[..., -int(width):], out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))


def _spent(result, *arrays):
    """``result`` once it is computed, with ``arrays`` deleted: an array still read is freed only later."""
    from common.host_spill import safe_delete
    jax.block_until_ready(result)
    safe_delete(*arrays)
    return result


def _orthonormal_columns(y, programs, panel):
    """Orthonormal basis of the columns of the face panel ``y`` [b,n,l], which is consumed.

    By halves: a basis of the first, the second made orthogonal to it, a basis of that. The products
    are l/2 wide; only the last pieces, of at most ``panel`` columns, form a Gram matrix on one process.
    """
    if int(y.shape[-1]) <= panel or (int(y.shape[-1]) // programs.p) % 2:
        return _spent(programs.panel(y), y)
    first, second = _spent(programs.halves(y), y)
    first = _orthonormal_columns(first, programs, panel)
    second = _orthonormal_columns(programs.deflate(first, second), programs, panel)
    return _spent(programs.join(first, second), first, second)


def _orthonormal_basis(y, programs, panel):
    """``(Q, defect)``: :func:`_orthonormal_columns` of ``y``, done again where the first result has a
    ``defect`` above BASIS_DEFECT.

    A column that nearly depends on others of its panel is mostly rounding once they are taken out of it,
    and normalizing it magnifies its overlap with the earlier panels: to 7e-7 where two columns agree to
    1e-10. The second time the columns are nearly orthonormal already, and the basis is exact. A column
    that depends on others entirely comes out as zero.
    """
    q = _orthonormal_columns(y, programs, panel)
    defect = float(np.asarray(programs.defect(q).addressable_data(0)))
    return (q if defect <= BASIS_DEFECT else _orthonormal_columns(q, programs, panel)), defect


def _next_shifts(error, last, edge):
    """Shifts [m,b] for the ``m`` products after a check of ``b`` matrices, None where SUBSPACE_ROUND are too few.

    ``error`` is the relative error of the kept eigenvalues, ``last`` the smallest of them and ``edge``
    the largest eigenvalue outside the block. A product with G shrinks the error by ``(edge/last)^2``.
    With G - s, the s at the roots of the Chebyshev polynomial T_k on [0, edge], k products shrink it
    by ``T_k(2 last/edge - 1)^2``, the most a polynomial of that degree can; for ``last`` far above
    ``edge`` that is 16 times more a product. The first product of a round was done for the check,
    without a shift. The count leaves a factor of four.
    """
    floor = np.maximum(edge, 1e-6 * last)
    ratio = np.divide(last, floor, out=np.full_like(last, 1e6), where=floor > 0)
    rate = np.arccosh(np.maximum(2 * ratio - 1, 1))
    for k in range(SUBSPACE_ROUND):
        if np.all((ratio * np.cosh(k * rate)) ** 2 >= 4 * error / SUBSPACE_ERROR):       # never for NaN
            roots = (1 + np.cos(np.pi * (np.arange(k) + 0.5) / max(k, 1))) / 2
            return np.concatenate((np.zeros((1, len(edge))), roots[:, None] * edge))
    return None


def face_kept_subspace(gram, width, *, mesh, eigh_plan, cut, kept=None, columns=None, products=None):
    """``(gamma, U, G U, receipt)`` of the ``width`` largest eigenvalues of a positive face stack ``gram`` [b,R,R],
    of which the caller keeps at most ``kept`` (default all; ``width`` pads them to the mesh).

    For ``kept`` well below R: the pole budget keeps 0.29 of the pencil's directions, and an eigensolve
    of the whole matrix takes four more of its size on the devices, more than one on every host process
    and most of the pole fit's time. Subspace iteration takes products of G with ``columns`` columns,
    orthonormalized in between, and the eigenproblem of G projected on them.

    The reduction needs a subspace that holds G's large eigenvalues, not G's eigenvectors, so the
    result is judged by its eigenvalues. To second order a Ritz value lies ``|r|^2 / (theta -
    theta_out)`` below its eigenvalue, ``r`` the residual of its vector and ``theta_out`` the largest
    eigenvalue outside the block, read from the block's own lowest Ritz values. The largest of these
    errors among the kept values (above ``cut`` times the largest), relative to the value, has to stay
    below ``SUBSPACE_ERROR``. While it does not, ``_next_shifts`` sets the products that are missing;
    where they are too many, or after the last check, the result is ``None`` beside the receipt and the
    caller's eigensolver decides. The receipt also gives the sum of the errors, the weight of G the
    subspace misses, over the trace the kept values leave out, and per round the largest defect a basis
    had at first (``_orthonormal_basis``).

    ``gamma`` [b,R] is replicated and ascending, zero where no eigenvalue was computed; ``U`` and ``G U``
    [b,R,width] belong to its last entries. ``gram`` is consumed when the subspace is accepted.
    ``eigh_plan(l)`` plans the small problem, ``products`` (default SUBSPACE_PRODUCTS) come before the
    first check. Largest live set: G and four panels of ``columns`` columns.
    """
    import math
    from common import collectives, timing
    from gw.tangential_reduction import _face_diagonal_real
    run, side, width = _subspace_programs(mesh), int(gram.shape[-1]), int(width)
    kept = width if kept is None else min(int(kept), width)
    ell = min(side, max(width, int(columns or subspace_columns(mesh, kept))))
    # A panel's Gram matrix and its factors, ten of them, stay below the process's own tile of the panel.
    panel = math.isqrt(side * ell // (10 * int(mesh.size)))
    receipt = dict(columns=ell, products=1, value_error=[], missed_weight=[], basis_defect=[])
    trace = np.asarray(_face_diagonal_real(gram).addressable_data(0)).sum(axis=-1)
    with timing.section("subspace.products"):
        y, q = jax.block_until_ready(run.start(gram, run.probe(side, ell)(gram))), None
    shifts, edge = np.zeros((int(products or SUBSPACE_PRODUCTS) - 1, 1)), 0.0
    replicated = NamedSharding(mesh, P())
    while shifts is not None:
        receipt["basis_defect"].append(0.0)
        with timing.section("subspace.products"):
            for shift in shifts:
                if q is not None:
                    y = _spent(run.shifted(y, q, collectives.device_put_process_local(shift, replicated))
                               if shift.any() else y, q)
                q, defect = _orthonormal_basis(y, run, panel)
                receipt["basis_defect"][-1] = max(receipt["basis_defect"][-1], defect)
                y = jax.block_until_ready(run.product(gram, q))
                receipt["products"] += 1
        with timing.section("subspace.eigh"):
            small = partial(run.projected, q, y)
            theta, s = eigh_plan(ell).batched(small(), donate=True, last=width, reload=small)
            s = run.last(width)(s)
        with timing.section("subspace.vectors"):
            u = _spent(run.product(q, s), q)
            q, gu = None, run.product(y, s)
            residual2 = np.asarray(run.residual2(u, gu, theta).addressable_data(0))
            values = np.asarray(theta.addressable_data(0))
        # Ritz values converge from below, the lowest last (at 0.85 of its eigenvalue where the spectrum
        # falls slowly): the one a fifth into the extra columns stands for the edge.
        edge = np.maximum(edge, values[:, (ell - kept) // 5])
        top, residual2 = values[:, -kept:], residual2[:, -kept:]
        live = top > np.maximum(cut * values[:, -1:], 0.0)
        below = np.where(live, residual2, 0.0) / np.where(
            live, np.maximum(top - edge[:, None], np.maximum(1e-6 * top, np.finfo(float).tiny)), 1.0
        )
        dropped = np.maximum(trace - np.where(live, top, 0.0).sum(axis=-1), cut * values[:, -1])
        below_sum = below.sum(axis=-1)
        safe_dropped = np.where(dropped > 0.0, dropped, 1.0)
        missed_local = np.where(
            dropped > 0.0,
            below_sum / safe_dropped,
            np.where(below_sum > 0.0, np.inf, 0.0),
        )
        # One decision for every process: the largest error any of them read.
        error, missed, edge, last = np.max(collectives.all_gather_processes(np.stack([
            np.max(below / np.where(live, top, 1.0), axis=-1), missed_local,
            edge, -np.where(live, top, values[:, -1:]).min(axis=-1)])), axis=0)
        receipt["value_error"].append(float(error.max()))
        receipt["missed_weight"].append(float(missed.max()))
        if error.max() <= SUBSPACE_ERROR:            # NaN is no acceptance
            _spent((u, gu), gram, y, s)
            safe_trace = np.where(trace > 0.0, trace, 1.0)
            receipt["dropped_weight"] = float(np.max(np.where(trace > 0.0, dropped / safe_trace, 0.0)))
            return run.spectrum(side)(theta), u, gu, receipt
        _spent((u, gu), s, u, gu)
        shifts = _next_shifts(error, -last, edge) if len(receipt["value_error"]) < SUBSPACE_CHECKS else None
    _spent((), y)
    return None, None, None, receipt


def face_reduce_decoupled(states, infinity, tables, *, mesh, eigh_plans, width, ordered, odd_moments,
                          keep_budget, retain_span=False, gram_keep=None, carrier=None, eigh_rows=None,
                          density_gram=False, consume_states=False):
    """One round's decoupled face reduction: pure-GEMM stage programs over ``width`` parents
    at a time, each eigh once eagerly over the round's stack.

    ``eigh_plans`` are the stacks' plans (``(H'_vv, Schur, reduced)`` when ``ordered``, else
    ``(Gram, Ritz)``: route (c) or whole mesh, ``staged_eigh``). Each eigh runs eagerly and
    retries only its own stack on result-check failure without discarding any SUMMA GEMMs.
    ``states`` is the caller's list: when ``consume_states`` is True, all panels are cleared
    right after Stage 1 before any eigh runs; otherwise only the derivative panels (dW Q)
    are released so (node, Q, O) remain for CT cross assembly. ``eigh_rows(k, plan, stack)``
    (optional) prices eigh stack k while it runs. Returns what ``face_reduce_round`` returns,
    for every parent of the round (and its tile-interleaved original-pencil span when
    ``retain_span``)."""
    from common import timing
    from contextlib import nullcontext
    from gw.tangential_local import pack_panels

    if not ordered and retain_span:
        raise ValueError('decoupled even reduction does not support retain_span')
    if ordered:
        from gw.tangential_pencil import interleave_tables
        tables = interleave_tables(tables, int(mesh.shape['y']))
        from gw.tangential_recipe import shared_real_pole_gates_ordered_v1 as gates
    else:
        from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    nq = int(tables['active'].shape[0])
    widths = [int(s[1].shape[-1]) for s in states]
    kb = None if keep_budget is None else int(keep_budget)
    carr = None if carrier is None else int(carrier)
    run = partial(_run_stages, mesh, nq, width)
    priced = eigh_rows or (lambda k, plan, stack: nullcontext())
    inf_arg = tuple(infinity) if (odd_moments or not ordered) else ()
    cut = gates["normalized_gram_keep"]["threshold"] if gram_keep is None else gram_keep

    if ordered:
        (stage1, stage2, stage3, stage4), passthrough = _stage_programs(
            mesh, True, bool(odd_moments), kb, bool(retain_span), gram_keep, carr,
            density_gram=density_gram)
    else:
        stage1, stage2, stage3 = _even_stage_programs(mesh, kb, carr, density_gram=density_gram)

    def members(points, order, active, qs, os_, ds, inf_in):
        # A sub-batch's packed columns, then stage 1: the pack's shapes are the sub-batch's
        # extent and panel widths only, so a new panel count adds calls, not programs.
        q, o, d = pack_panels((qs, os_, ds), order, widths, mesh_xy=mesh, layout='face')
        return stage1(points, active, q, o, d, inf_in)

    inputs = (tables['points'], tables['order'], tables['active'],
              tuple(s[1] for s in states), tuple(s[2] for s in states), tuple(s[3] for s in states), inf_arg)
    # One timing section per stage and eigh: the report gives each its wall and pool high-water.
    with timing.section('decoupled.members'):
        stage = run(members, *inputs)
    inf_for_output = inputs[6]
    del inputs
    if consume_states:
        states.clear()
    else:
        states[:] = [s[:3] for s in states]

    if not ordered:
        gram_eigh, ritz_eigh = (plan.batched for plan in eigh_plans)
        with timing.section('decoupled.eigh_gram'):
            hermitian = _hermitian_stack(mesh)(stage['g_eq'])
            with priced(0, eigh_plans[0], hermitian):
                gamma, u = gram_eigh(hermitian, cut=cut)
            del hermitian
        with timing.section('decoupled.keep'):
            stage = run(stage2, stage, gamma, u)
        del gamma, u
        with timing.section('decoupled.eigh_ritz'), priced(1, eigh_plans[1], stage['t']):
            poles, rotation = ritz_eigh(stage['t'])
        with timing.section('decoupled.output'):
            result = run(stage3, stage, poles, rotation)
        del stage, poles, rotation
        model, signed, diagnostics = result[:3]
        return model, signed, model[1:], diagnostics

    hvv_eigh, schur_eigh, reduced_eigh = (plan.batched for plan in eigh_plans)

    def advance(name, program, stage, *operands):
        new = run(program, stage, *operands)
        return {**{k: stage[k] for k in passthrough[name]}, **new}

    # stage['h_vv'] is already tile_hermitian from paired_members (zero 7th hvv^2 copy).
    with timing.section('decoupled.eigh_hvv'), priced(0, eigh_plans[0], stage['h_vv']):
        gamma, u = hvv_eigh(stage['h_vv'], cut=cut)
    with timing.section('decoupled.keep'):
        stage = advance('keep', stage2, stage, gamma, u)
    del gamma, u
    with timing.section('decoupled.eigh_schur'), priced(1, eigh_plans[1], stage['schur']):
        gamma_r, u_r = schur_eigh(stage['schur'], cut=cut)
    with timing.section('decoupled.paired'):
        stage = advance('paired', stage3, stage, gamma_r, u_r)
    del gamma_r, u_r
    with timing.section('decoupled.eigh_reduced'), priced(2, eigh_plans[2], stage['reduced']):
        mu, rotation = reduced_eigh(stage['reduced'])
    with timing.section('decoupled.output'):
        result = run(stage4, stage, mu, rotation, inf_for_output)
    del stage, mu, rotation
    model, signed, diagnostics = result[:3]
    output = model, signed, model[1:], diagnostics
    return (*output, result[3]) if retain_span else output


# ---- the staged CT: a round's joint pencils, each eigh once over the round's stack ----
#
# Each CT sub-batch assembles the C-by-T pencil from its own samples; the joint [K, K]
# pencils (metric, value) and the two output panels are stacked for the round, and the
# joint reduction's two eighs (the metric's keep cut, the Ritz step) run once over the
# stack, its two GEMM stages over sub-batches, as the diagonal sectors do.


@lru_cache(maxsize=None)
def cross_pencil_program(mesh):
    """The CT joint pencil (metric, value, O_C, O_T) of a face round, no eigh."""
    from gw.tangential_sectors import _cross_pencil_equations
    return face_program(partial(_cross_pencil_equations, mm=face_matmul(mesh),
                                matrix_sharding=NamedSharding(mesh, P(None, "x", "y"))), mesh)


@lru_cache(maxsize=None)
def _cross_stage_programs(mesh):
    from gw.tangential_sectors import joint_keep_stage, joint_output_stage
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1 as gates
    mm = face_matmul(mesh)
    ms = NamedSharding(mesh, P(None, 'x', 'y'))
    flat = lambda d: {k: v for k, v in d.items() if k != 'diagnostics'} | {'d_' + k: v for k, v in d['diagnostics'].items()}

    # The output panels pass through the keep stage untouched: they stay the caller's stacks.
    def keep(metric, value, oc, ot, gamma, u):
        stage = flat(joint_keep_stage((metric, value, oc, ot), gamma, u, matmul=mm, gates=gates, matrix_sharding=ms))
        return {k: v for k, v in stage.items() if k not in ('oc', 'ot')}

    def output(stage, oc, ot, values, rotation):
        nested = {k: v for k, v in stage.items() if not k.startswith('d_')}
        nested['diagnostics'] = {k[2:]: v for k, v in stage.items() if k.startswith('d_')}
        return joint_output_stage(dict(nested, oc=oc, ot=ot), values, rotation, matmul=mm)
    return face_program(keep, mesh, outputs='mixed'), face_program(output, mesh, outputs='cross')


def face_cross_decoupled(pencil, *, mesh, eigh_plans, width, eigh_rows=None):
    """One round's CT joint reduction from the stacked ``pencil`` (metric, value, O_C, O_T),
    the caller's list: the metric and value members are released (set to None) after the keep stage:
    the keep stage and the output stage over ``width`` parents at a time, the metric's and the
    Ritz step's eighs once over the stack (``staged_eigh`` plans). Returns what the local
    ``reduce_cross_round`` returns, for every parent. ``eigh_rows(k, plan, stack)`` prices eigh k."""
    from contextlib import nullcontext
    from common import timing
    priced = eigh_rows or (lambda k, plan, stack: nullcontext())
    nq = int(pencil[0].shape[0])
    keep, output = _cross_stage_programs(mesh)
    run = partial(_run_stages, mesh, nq, width)
    with timing.section('decoupled.eigh_metric'), priced(0, eigh_plans[0], pencil[0]):
        from gw.tangential_recipe import shared_real_pole_gates_ordered_v1 as gates
        gamma, u = eigh_plans[0].batched(pencil[0], cut=gates["normalized_gram_keep"]["threshold"])
    with timing.section('decoupled.keep'):
        stage = run(keep, *pencil, gamma, u)
    del gamma, u
    pencil[0] = pencil[1] = None
    reduced = stage.pop('reduced')
    with timing.section('decoupled.eigh_ritz'), priced(1, eigh_plans[1], reduced):
        values, rotation = eigh_plans[1].batched(reduced)
    del reduced
    with timing.section('decoupled.output'):
        return run(output, stage, pencil[2], pencil[3], values, rotation)

