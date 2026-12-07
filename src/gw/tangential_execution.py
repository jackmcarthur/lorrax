"""Execution adapters for tangential equations on the complete x/y mesh.

The local adapter lives in tangential_local. This module supplies no new
physics: matrix operations enter through distrib_la, matrix results remain
face tiled, and only spectra, masks and small scalar receipts replicate.
"""
from functools import lru_cache, partial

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


def line_selection_price(rows, *, mesh, nq, execution, eigh_backend):
    """Per-rank bytes of the producer's selection at one line sample: (resident, workspace).

    Live beside the caller's reservations: the selection copies of every
    endpoint block of W and of dW/ds (16 * 2 * sum_fg n_f n_g per parent;
    whole parents per rank, ceil(nq/P) of them, on the local route; tiles on
    the face) and the largest family's n x n normal matrix W^H W with its
    eigenvectors for every parent of the stack (the local route solves its
    ceil(nq/P) parents in one batched eigh), plus the service's eigh
    workspace. The panels are narrow and ride in the same bound.
    """
    import math
    import distrib_la
    from gw.tangential_capacity import constructor_price_plan
    ranks = int(mesh.size)
    blocks = sum(int(a) * int(b) for a in rows for b in rows)
    largest = max(int(r) for r in rows)
    plan = constructor_price_plan(mesh, largest, execution, backend=eigh_backend)
    if execution == 'local':
        resident = 16 * 2 * math.ceil(int(nq) / ranks) * (blocks + largest ** 2)
        # The batched local stack's first attempt, proposed (the run's cut and room are its own).
        workspace = distrib_la.eigh_stack_proposal(mesh, (int(nq), largest, largest), np.complex128)
    else:
        # The whole-mesh kernel forms G = W^H W and its vectors for every
        # parent of the stack at once: 2 nq largest^2 tiles.
        resident = math.ceil(16 * (2 * int(nq) * blocks + 2 * int(nq) * largest ** 2) / ranks)
        # One parent's eigh as it runs eagerly: its first attempt compiled (Plan.mesh_bytes: +
        # the provider's query); a failed check books its retry program when it runs.
        workspace = max(distrib_la.workspace_bytes_per_rank(plan, "eigh", ((1, largest, largest),), np.complex128),
                        plan.mesh_bytes("eigh", 1, largest, np.complex128, "first") or 0)
    return int(resident), int(workspace)


def whole_parent_execution(price, *, ledger, carry=0, site="tangential whole parents", whole=0):
    """'local' when whole parents per rank fit the ledger beside its live stages, else 'face'.

    ``price(execution)`` returns the route's ``(resident, workspace)`` bytes per
    rank; ``carry`` is a resident the work runs beside. The face is the full
    mesh, one parent after another, priced only when the local route does not
    fit (its plan opens the provider). Decided and recorded by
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
    row = aggregate('local')
    execution = memory.admit(site, (
        ('local', dataclasses.replace(ledger.price(row), whole=int(whole))),
        ('face', lambda: ledger.price(aggregate('face'))
         + memory.Price(outside=memory.contexts()))),
        row['available_device_bytes_per_rank'])
    if execution not in prices:
        aggregate(execution)
    return (execution, *prices[execution])


def line_selection_execution(rows, *, mesh, ledger, nq, eigh_backend, carry=0):
    """'local' when the producer's line selection fits with whole parents per rank, else 'face'
    (priced on the face plan of the deck's eigh request ``eigh_backend``)."""
    return whole_parent_execution(
        lambda execution: line_selection_price(rows, mesh=mesh, nq=nq, execution=execution,
                                               eigh_backend=eigh_backend),
        ledger=ledger, carry=carry, site=f"tangential line selection {int(nq)} parents",
        whole=max(map(int, rows)))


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
                          line_panel_counts=None, line_panel_span=None):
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
    if resolution.layout not in ('local', 'distributed', 'auto'):
        raise ValueError('unsupported resolved constructor linalg layout')
    local = ConstructorCapacity(meta, resolution, mesh_xy=mesh, ledger=ledger,
                                upstream=upstream, execution='local')
    local.batch_width = int(mesh.size)
    local.ritz_budget = ritz_budget
    local.retain_span = bool(retain_span)
    pole_budget = recipe.get('pole_budget')
    if pole_budget is None:
        pole_budget = int(meta.n_rmu)
    output_width = column_extent(max(1, int(pole_budget)))
    retained_outputs = int(np.ceil(
        16 * int(parent_count) * int(retained_output_families)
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
            rows[0]['available_device_bytes_per_rank'], detail=True))
        return decision['route'] == 'local'
    receipt = dict(requested_layout=resolution.layout, conservative_pencil_side=side,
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


def face_program(fn, mesh, *, outputs='matrices'):
    """Compile glue with an explicit matrix/scalar output contract.

    Matrix-only glue preserves every output's trailing two mesh axes,
    including real matrices. Mixed reducer contracts name their matrix
    leaves explicitly; diagnostics and spectra alone replicate. Its checked
    eighs hold their first attempts; a set flag reruns it whole-chain on the
    whole mesh (``distrib_la.checked_program``).
    """
    # ponytail: a failed check reruns the whole round on the whole mesh (one
    # cached compile; CrI3 saw 1-10 failures per map). Upgrade path: retry
    # only the failed stack.
    import distrib_la
    compiled = {}
    def program(*args):
        signature = jax.tree.structure(args), tuple((a.shape,a.dtype) for a in jax.tree.leaves(args))
        if signature not in compiled:
            shapes, first_eighs = distrib_la.checked_shapes(fn, *args, with_eighs=True)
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
            compiled[signature]=distrib_la.checked_program(
                fn,mesh,out,compiler_options=distrib_la.cuda_lhs_compiler_options(mesh))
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


def face_eigh(mesh, n, *, room, backend):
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


def face_eigh_price(mesh, n, *, backend):
    """The whole-mesh n x n eigh plan for pricing only (``distrib_la.workspace_bytes_per_rank``,
    ``known_route``): no room, and distrib_la refuses to decide or run a stack on it."""
    return _face_eigh(mesh, int(n), str(backend))


@lru_cache(maxsize=None)
def face_parent_program(mesh,ordered,odd_moments,keep_budget,retain_span,side,gram_keep=None,eigh_plan=None,
                        carrier=None,room=None,density_gram=False):
    """Retained static-layout executable builder; all state values are operands.

    ``eigh_plan`` (``face_eigh`` at the reduction's room) decides the pencil's
    eigh stacks; ``room`` (:func:`plan_room`) keys the program with it, since plan
    equality ignores the room the stacks were decided in. ``carrier``
    (``face_ritz_carrier``) sets the kept-span width of a budgeted pencil. An ordered
    pencil given no carrier keeps the full H'_vv side. The state columns arrive packed
    (``tangential_local.pack_panels``), so the program's shape is the round's
    extent and never its panel count.
    """
    from gw.tangential_local import solve_parent_pencil
    from gw.tangential_gates import sort_tangential_columns
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1, shared_real_pole_gates_v1_r3b
    gates=shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b
    mm=face_matmul(mesh)
    if eigh_plan is None:
        raise ValueError('face_parent_program needs its face_eigh plan (the deck eigh request decides it)')
    eigh=eigh_plan.batched
    def body(points,active,q,o,d,infinity):
        reduced=solve_parent_pencil(points,q,o,d,infinity,active,
            eigh=eigh,matmul=mm,gates=gates,ordered=ordered,odd_moments=odd_moments,
            keep_budget=keep_budget,retain_span=retain_span,gram_keep=gram_keep,
            matrix_sharding=NamedSharding(mesh,P(None,"x","y")),carrier=carrier,density_gram=density_gram)
        model,signed,diagnostics=reduced[:3]
        model,permutation=sort_tangential_columns(model, matrix_sharding=NamedSharding(mesh,P(None,"x","y")))
        result=model,signed,(*diagnostics,permutation)
        return (*result,reduced[3]) if retain_span else result
    return face_program(body,mesh,outputs='parent')


def face_reduce_round(states,infinity,tables,*,mesh,budget,ordered,odd_moments,
                      keep_budget,eigh_backend,room,retain_span=False,admit=True,gram_keep=None,carrier=None,
                      beside=None,density_gram=False,consume_states=False):
    """A fixed-width batch of parents with every matrix tiled over all ranks.

    ``room`` is the room the pencil's eigh stacks are decided against
    (``face_eigh``; the batch admission's row beside its compiled program). ``carrier`` is the kept-span width
    (``face_ritz_carrier``). ``eigh_backend`` is the deck's eigh request (``face_eigh``). A short last round's synthetic slots repeat its last parent
    (``parent_rounds``); callers read only the leading real slots. An ordered round's
    columns enter the tile-interleaved order of the face (``interleave_tables``).
    With ``consume_states=True`` the caller transfers its state list: after packing,
    release the individual panels before the solve, including any solver retries."""
    from gw.tangential_pencil import interleave_tables
    if ordered:
        tables=interleave_tables(tables,int(mesh.shape['y']))
    side=tables['active'].shape[-1]
    if admit:
        budget.plan(side,phase='reduction')
    program=lambda room: face_parent_program(mesh,ordered,odd_moments,keep_budget,retain_span,side,gram_keep,
                                             face_eigh(mesh,side,room=room,backend=eigh_backend),
                                             None if carrier is None else int(carrier),plan_room(room),density_gram)
    from gw.tangential_local import pack_panels
    packed=pack_panels(tuple([s[k] for s in states] for k in (1,2,3)),tables['order'],
                       [int(s[1].shape[-1]) for s in states],mesh_xy=mesh,layout='face')
    if consume_states:
        states.clear()
    args=(tables['points'],tables['active'],*packed,tuple(infinity))
    executable,run=face_compiled(('parent',mesh,ordered,odd_moments,keep_budget,retain_span,side,gram_keep,
                                  str(eigh_backend),carrier,density_gram),room,program,args)
    if beside is not None:
        price_round(executable,mesh,beside)
    result=run(*args)
    model,signed,diagnostics=result[:3]
    output=model,signed,model[1:],diagnostics
    return (*output,result[3]) if retain_span else output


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
def face_round_check_program(mesh, ordered, eigh_plan, room=None):
    """Whole-mesh adapter for the scalar model's existing gate equations.

    ``eigh_plan`` is the n x n plan (``face_eigh``); distrib_la decides from
    its room whether the passivity eighs run on the mesh or one per rank;
    ``room`` (:func:`plan_room`) keys the program with it.
    """
    from gw.tangential_local import _round_check_equations
    from gw.tangential_recipe import (shared_real_pole_gates_ordered_v1,
                                       shared_real_pole_gates_v1_r3b)
    gates = (shared_real_pole_gates_ordered_v1 if ordered else
             shared_real_pole_gates_v1_r3b)
    return face_program(partial(_round_check_equations, matmul=face_matmul(mesh),
                                eigh=eigh_plan.batched, gates=gates, ordered=ordered),
                        mesh, outputs='scalars')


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
                                   resolution=SimpleNamespace(layout='distributed'), pencil_side=int(side),
                                   parent_batch=int(width), sample_batch=1, phase=phase, **terms)
    return FACE_PROGRAM_COPIES * int(price['terms_bytes_per_rank']['phase_dense_temporaries'])


def face_round_compiled_price(mesh, width, *, rows, finite, infinity_width, infinities, ordered,
                              odd_moments, keep_budget, carrier, eigh_backend, room, density_gram=False):
    """Per-rank executable bytes and extra scratch of q-local eighs for ``width`` parents, compiled
    (``compiled_new_bytes``, the largest any rank read; never run) at abstract operands of the round's layout: ``finite`` packed columns of
    ``rows`` rows (Q, WQ, dWQ on the face), ``infinities`` infinity panels of ``infinity_width``,
    the pencil side ``finite`` plus the infinity block, its eighs decided in ``room``."""
    import jax
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    block = (2 * int(infinity_width) if odd_moments else 0) if ordered else int(infinity_width)
    side, b, n = int(finite) + block, int(width), int(rows)
    panel = lambda f: jax.ShapeDtypeStruct((b, n, int(f)), np.complex128, sharding=face)
    args = (jax.ShapeDtypeStruct((b, int(finite)), np.complex128),
            jax.ShapeDtypeStruct((b, side), np.bool_), *(panel(finite) for _ in range(3)),
            tuple(panel(infinity_width) for _ in range(int(infinities))))
    carrier = None if carrier is None else int(carrier)
    program = lambda r: face_parent_program(mesh, bool(ordered), bool(odd_moments), keep_budget, False, side,
                                            None, face_eigh(mesh, side, room=r, backend=eigh_backend), carrier,
                                            plan_room(r), density_gram)
    executable = face_compiled(("parent", mesh, bool(ordered), bool(odd_moments), keep_budget, False, side, None,
                                str(eigh_backend), carrier, density_gram), room, program, args)[0]
    from distrib_la import resharded_eigh_scratch
    checks = program(room).checked(*args).first_eighs
    scratch = resharded_eigh_scratch(face_eigh(mesh, side, room=room, backend=eigh_backend), b, checks)
    return -agreed_chunk(-compiled_new_bytes(executable)), scratch


def face_reduction_bytes(mesh, width, *, rows, side, carrier, retain_span=False):
    """Price of ``face_parent_program`` for ``width`` parents of ``rows`` at a pencil
    ``side``: an ordered pencil's kept span on ``carrier`` columns
    (``face_ritz_carrier``), None (the relaxed tier) solving the whole side."""
    return _face_price(mesh, rows, width, side, 'reduction', ritz_budget=carrier, retain_span=retain_span)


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


def face_batch_width(meta, resolution, *, mesh, ledger, upstream, side, nq, compiled,
                     selection=None, extra=lambda width: 0, eigen_side=None, held=0):
    """Largest whole-mesh parent batch whose selection and reduction fit.

    The scalar face route runs a batch of physical parents per round, every
    matrix tiled over all ranks (``face_reduce_round``); the bispinor sectors
    size their rounds by P instead (``tangential_sectors.sector_route``). Before
    any bank read, at the conservative recipe side, the ``selection`` price
    (its ``quote`` arguments) may reject a width; ``compiled(width, room)`` returns the
    executable bytes and external q-local eigh scratch for that width's abstract operands.
    The eighs are decided in the room beside the operands and ``held`` alone (the largest), then admitted beside
    ``extra(width)`` resident bytes; the receipt's ``eigh_room`` is that room, the one the
    rounds run in, so their stacks decide as they were priced. Every rank compiles the same shapes. Widths start
    at every parent, so a deck that fits runs one round and compiles each program once
    per shape, and step down in proportion to the whole price. The constructor still
    admits every phase at its actual side.
    """
    from gw.tangential_capacity import ConstructorCapacity, face_eigh_room

    budget = ConstructorCapacity(meta, resolution, mesh_xy=mesh, ledger=ledger,
                                 upstream=upstream, execution='face')
    width = int(nq)

    def row(phase, extra=0, **kwargs):
        price, native = budget.quote(side, phase=phase, **kwargs)
        return ledger.preview(resident_bytes_per_rank=price['resident_bytes_per_rank'] + extra,
                              workspace_bytes_per_rank=sum(native.values()), concurrent_with=upstream)
    while True:
        budget.batch_width, budget.program_bytes, budget.resharded_eigh_scratch = width, None, 0
        if selection is not None and width > 1:
            # Workspace is nonnegative. A resident-only rejection cannot be
            # rescued by compiling the selection's standalone eigh stack.
            price = budget.resident_quote(side, phase='selection', **selection)
            optimistic = ledger.preview(
                resident_bytes_per_rank=price['resident_bytes_per_rank'],
                workspace_bytes_per_rank=0, concurrent_with=upstream)
            if optimistic['device_budget_status'] != 'PASS':
                width -= 1
                continue
        picked = None if selection is None else row('selection', **selection)
        if picked is not None and picked['device_budget_status'] != 'PASS' and width > 1:
            width -= 1
            continue
        budget.program_bytes = 0
        # The row reserves the round's eigh stacks as its native workspace: that is their room.
        reduction = row('reduction', extra(width), eigen_side=eigen_side)
        # A nonnegative compiled price cannot increase the proportional next width.
        # When this lower bound already forces one, do not compile a doomed proposal.
        if width > 1 and reduction['aggregate_bytes_per_rank'] > 0 and (
                width * reduction['available_device_bytes_per_rank']
                // reduction['aggregate_bytes_per_rank'] <= 1):
            width = 1
            continue
        if width > 1:
            # Optimistic lower-bound pre-filter before paying a ~6.5 s conservative_side
            # XLA compile: compiled temp+outputs is empirically 0.82-1.63x of
            # phase_dense_temporaries (FACE_PROGRAM_COPIES), so 0.75x never rejects a
            # feasible width while immediately skipping doomed widths (e.g. w=10, w=6).
            prior_parents_lb = ((int(nq) - 1) // width) * width
            prior_outputs_lb = (int(held) * prior_parents_lb + int(nq) - 1) // int(nq)
            q_price, _ = budget.quote(side, phase='reduction', eigen_side=eigen_side)
            dense_tmp = int((q_price.get('terms_bytes_per_rank') or {}).get('phase_dense_temporaries', 0))
            if dense_tmp > 0:
                budget.program_bytes = int(0.75 * dense_tmp)
                optimistic_red = row('reduction', extra(width) + prior_outputs_lb, eigen_side=eigen_side)
                budget.program_bytes = 0
                if optimistic_red['device_budget_status'] != 'PASS' and optimistic_red['aggregate_bytes_per_rank'] > 0:
                    width = max(1, min(width - 1, width * optimistic_red['available_device_bytes_per_rank']
                                       // optimistic_red['aggregate_bytes_per_rank']))
                    continue
        room = face_eigh_room(reduction, held - int(reduction['workspace_bytes_per_rank']),
                              stage="tangential constructor batch admission")
        program, budget.resharded_eigh_scratch = compiled(width, room)
        price = budget.program_bytes = max(1, int(program))
        # The last round retains the factors of each earlier physical parent.
        prior_parents = ((int(nq) - 1) // width) * width
        prior_outputs = (int(held) * prior_parents + int(nq) - 1) // int(nq)
        reduction = row('reduction', extra(width) + prior_outputs, eigen_side=eigen_side)
        receipt = dict(parent_batch=width, program_bytes_per_rank=price, selection=picked, reduction=reduction,
                       prior_output_bound_per_rank=prior_outputs,
                       eigh_room=room, resharded_eigh_scratch_per_rank=budget.resharded_eigh_scratch)
        if reduction['device_budget_status'] == 'PASS' or width == 1:
            return width, receipt
        # Every term of the row grows about linearly in the width, so step by the whole
        # price (the program alone left no room at Ni's 641 and jumped to 1; 16 fit).
        width = max(1, min(width - 1, width * reduction['available_device_bytes_per_rank']
                           // reduction['aggregate_bytes_per_rank']))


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


@lru_cache(maxsize=None)
def _stack_parents(mesh, ndim):
    out = NamedSharding(mesh, P(None, 'x', 'y')) if ndim >= 3 else NamedSharding(mesh, P())

    def concat_parents(*parts):
        return jnp.concatenate(parts, axis=0)
    return jax.jit(concat_parents, out_shardings=out)


def _stack(mesh, parts):
    """Concatenate per-sub-batch outputs along the parent axis; matrices stay on the
    face, a 0-d entry (a side, a count) is the same in every part and passes through."""
    def join(*leaves):
        return leaves[0] if jnp.ndim(leaves[0]) == 0 else _stack_parents(mesh, leaves[0].ndim)(*leaves)
    return jax.tree.map(join, *parts)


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
    """``_stack`` with the stack allocated once and each sub-batch written into it in
    place as it arrives (``parts`` an iterator of (offset, tree)): one stack and one
    sub-batch live, not the sub-batches and their concatenation."""
    from common.collectives import device_put_process_local_cached
    nq_i = int(nq)
    rep = NamedSharding(mesh, P())
    treedef = None
    dyn_pos = None
    shard_tuple = None
    full_leaves = None
    direct = None
    writer = None

    def _init_from(i_start, leaves):
        nonlocal dyn_pos, shard_tuple, full_leaves, writer
        dyn_pos, shardings, full_leaves = [], [], list(leaves)
        for pos, a in enumerate(leaves):
            if jnp.ndim(a) == 0:
                continue
            dyn_pos.append(pos)
            shardings.append(NamedSharding(mesh, P(None, 'x', 'y')) if a.ndim >= 3 else rep)
        shard_tuple = tuple(shardings)
        if dyn_pos:
            i_dev = device_put_process_local_cached(np.int32(i_start), rep)
            init_vals = _init_stack_tree(nq_i, shard_tuple)(
                i_dev, *(leaves[p] for p in dyn_pos))
            for p, v in zip(dyn_pos, init_vals):
                full_leaves[p] = v
            writer = _write_stack_tree(shard_tuple)

    for i0, part in parts:
        if treedef is None:
            leaves, treedef = jax.tree.flatten(part)
            # Zero-copy / zero-compile fast path when a single part already spans all nq rows.
            if int(i0) == 0 and all(jnp.ndim(a) == 0 or int(a.shape[0]) == nq_i for a in leaves):
                direct = (i0, part, leaves)
                continue
            _init_from(i0, leaves)
            del part, leaves
            continue
        if direct is not None:
            d_i0, d_part, d_leaves = direct
            direct = None
            _init_from(d_i0, d_leaves)
            del d_part, d_leaves
        leaves_k = treedef.flatten_up_to(part)
        if dyn_pos:
            ik_dev = device_put_process_local_cached(np.int32(i0), rep)
            cur_fulls = tuple(full_leaves[p] for p in dyn_pos)
            new_vals = writer(ik_dev, cur_fulls, tuple(leaves_k[p] for p in dyn_pos))
            for p, v in zip(dyn_pos, new_vals):
                full_leaves[p] = v
        del part, leaves_k

    if direct is not None:
        return direct[1]
    if treedef is None:
        return None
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
        t = jax.lax.all_to_all(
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


def staged_eigh(mesh, stack, beside, *, ledger, live, label, backend):
    """The plan of one staged eigh stack ``stack`` (nb, n, n): route (c), whole matrices per rank,
    when its shape price (``distrib_la.eigh_stack_bytes``) beside ``beside`` bytes per rank and
    the ``live`` ledger stages fits the budget AND the 2-D utilization/comm speed crossover
    (``distrib_la.decide_route``) favors local-batch; otherwise the whole mesh
    (``lxkit.memory.admit``, which records the route). Shapes and the
    deck budget only, so every rank decides alike. ``backend`` is the deck's
    eigh request (``LinalgResolution.eigh_backend``) for the whole mesh."""
    import distrib_la
    from lxkit import memory
    from gw.tangential_capacity import _local_eigenplan
    nb, n = int(stack[0]), int(stack[-1])
    local = _local_eigenplan(mesh, n)
    # Staged eigh stacks run eagerly: price the first-attempt program (retries price themselves).
    eigh_c = distrib_la.eigh_stack_bytes(local, stack, np.complex128, phase="first")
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
    dec = distrib_la.decide_route(
        "eigh",
        nb=nb, n=n, dtype=np.complex128, mesh=mesh,
        room=eigh_room, workspace_bytes=eigh_c,
        whole_mesh_available=(int(mesh.size) > 1 and req_str != "off"),
        requested=req_str,
        backend=req_str if req_str in ("cusolvermp", "scalapack", "elpa") else None,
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
            mesh_need = (row['aggregate_bytes_per_rank'] - need + int(beside)
                         + -(-16 * int(np.prod(stack)) // int(mesh.size))
                         + distrib_la.eigh_stack_bytes(mesh_plan, stack, np.complex128, phase="first"))
            mesh_state['plan'] = mesh_plan
        except RuntimeError as refusal:      # no whole-mesh library here: route (c) or that refusal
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


def staged_scalar_bytes(*, parents, ranks, side, carrier, packed, ordered, infinity_width=0):
    """Per-rank bytes of one scalar round's staged reduction of ``parents`` parents (complex128).

    Returns ``(stacks, boundaries)``: peak stacked arrays across the stage boundaries and
    ``((extent, stacks_live_beside_eigh), ...)`` for each decoupled eigensolve
    (``(H'_vv, Schur, reduced)`` when ``ordered``, else ``(Gram, Ritz)``).
    """
    n = int(packed)
    per_rank = lambda elements: -(-16 * int(elements) * int(parents) // int(ranks))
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
            (hvv, per_rank(members + hvv * hvv)),
            (c, per_rank(restricted)),
            (two, per_rank(ritz)),
        )
    r = int(side)
    w = min(r, max(1, int(carrier))) if carrier is not None else r
    iw = int(infinity_width)
    members = 2 * r * r + n * r + r * iw
    kept_stage = 3 * w * w + n * w + w * iw
    outputs = n * w
    stacks = max(members + r * r + kept_stage, kept_stage + w * w + outputs)
    return per_rank(stacks), (
        (r, per_rank(members + r * r)),
        (w, per_rank(kept_stage)),
    )


def staged_face_batch_width(meta, resolution, *, mesh, ledger, upstream, side, nq, ordered,
                            carrier=None, infinity_width=0, held=0, selection=None, max_width=None):
    """Largest balanced whole-mesh parent batch ``<= min(nq, P, max_width)`` whose selection and
    staged reduction stacks fit the ledger, priced purely from shapes (zero XLA compiles).

    Returns ``(width, receipt)`` compatible with :func:`face_batch_width` and
    :func:`route_summary`.
    """
    import distrib_la
    from gw.tangential_capacity import ConstructorCapacity, _local_eigenplan

    nq_i, ranks = max(1, int(nq)), int(mesh.size)
    n = int(meta.n_rmu_padded)
    budget = ConstructorCapacity(meta, resolution, mesh_xy=mesh, ledger=ledger,
                                 upstream=upstream, execution='face')
    local_n = _local_eigenplan(mesh, n)
    n_dense = max(1, int((selection or {}).get('sample_batch', 1)))
    req_str = str(resolution.eigh_backend).strip().lower()
    req_backend = req_str if req_str in ("cusolvermp", "scalapack", "elpa") else None
    whole_ok = ranks > 1 and req_str != "off"
    width = min(nq_i, ranks)
    if max_width is not None:
        width = min(width, max(1, int(max_width)))

    def _eval(w):
        budget.batch_width, budget.program_bytes, budget.resharded_eigh_scratch = w, 0, 0
        prior_parents = ((nq_i - 1) // w) * w
        prior_outputs = (int(held) * prior_parents + nq_i - 1) // nq_i
        sel_row = None
        if selection is not None:
            sel_res = budget.resident_quote(side, phase='selection', **selection)['resident_bytes_per_rank']
            sel_dec = distrib_la.decide_route(
                "eigh", nb=w * n_dense, n=n, dtype=np.complex128, mesh=mesh,
                room=1 << 60, workspace_bytes=1, whole_mesh_available=whole_ok,
                requested=req_str, backend=req_backend, record=False,
            )
            sel_ws = (
                distrib_la.eigh_stack_bytes(local_n, (w * n_dense, n, n), np.complex128, phase="first")
                if sel_dec.local_batch else -(-4 * 16 * n * n // ranks)
            )
            sel_row = ledger.preview(
                resident_bytes_per_rank=sel_res + prior_outputs,
                workspace_bytes_per_rank=sel_ws, concurrent_with=upstream)
        stacks_b, _ = staged_scalar_bytes(
            parents=w, ranks=ranks, side=side, carrier=carrier, packed=n,
            ordered=ordered, infinity_width=infinity_width)
        held_panels = -(-16 * w * (3 * n * int(side) + 5 * n * int(infinity_width)) // ranks)
        prog_1 = face_reduction_bytes(
            mesh, 1, rows=n, side=side, carrier=carrier if ordered else None)
        red_row = ledger.preview(
            resident_bytes_per_rank=stacks_b + held_panels + prior_outputs + prog_1,
            workspace_bytes_per_rank=0, concurrent_with=upstream)
        return sel_row, red_row, prior_outputs, stacks_b, prog_1

    while True:
        sel_row, red_row, prior_outputs, stacks_b, prog_1 = _eval(width)
        sel_ok = sel_row is None or sel_row['device_budget_status'] == 'PASS'
        red_ok = red_row['device_budget_status'] == 'PASS'
        if (sel_ok and red_ok) or width == 1:
            break
        ratios = []
        for row in (sel_row, red_row):
            if row is not None and row['device_budget_status'] != 'PASS' and row['aggregate_bytes_per_rank'] > 0:
                ratios.append(width * row['available_device_bytes_per_rank'] // row['aggregate_bytes_per_rank'])
        width = max(1, min(width - 1, min(ratios) if ratios else width - 1))

    # Balance round sizes evenly across the chosen round count (no sparse tail rounds).
    n_rounds = -(-nq_i // width)
    balanced = -(-nq_i // n_rounds)
    if balanced != width:
        width = balanced
        sel_row, red_row, prior_outputs, stacks_b, prog_1 = _eval(width)

    # If any decoupled eigh stack barely overflows route (c) at ``width`` (forcing
    # serial whole-mesh cuSOLVERMp/ScaLAPACK), step up the balanced round count
    # while local-batch utilization ``w / P`` still beats 2D distributed efficiency.
    def _route_c_overflow(w):
        _, bounds = staged_scalar_bytes(
            parents=w, ranks=ranks, side=side, carrier=carrier, packed=n,
            ordered=ordered, infinity_width=infinity_width)
        prior_p = ((nq_i - 1) // w) * w
        prior_o = (int(held) * prior_p + nq_i - 1) // nq_i
        held_inf = -(-16 * w * 5 * n * int(infinity_width) // ranks)
        overflow = []
        for m, bound in bounds:
            eigh_c = distrib_la.eigh_stack_bytes(
                _local_eigenplan(mesh, m), (w, m, m), np.complex128, phase="first")
            if ledger.preview(
                resident_bytes_per_rank=bound + held_inf + prior_o + eigh_c,
                workspace_bytes_per_rank=0, concurrent_with=upstream,
            )['device_budget_status'] != 'PASS':
                overflow.append(int(m))
        return overflow

    overflow_m = _route_c_overflow(width)
    if overflow_m and ranks > 1:
        max_m = max(overflow_m)
        seen = {width}
        for nr in range(n_rounds + 1, nq_i + 1):
            w_c = -(-nq_i // nr)
            if not distrib_la.decide_route(
                "eigh", nb=w_c, n=max_m, dtype=np.complex128, mesh=mesh,
                room=1 << 60, workspace_bytes=1, whole_mesh_available=whole_ok,
                requested=req_str, backend=req_backend, record=False,
            ).local_batch:
                break
            if w_c in seen:
                continue
            seen.add(w_c)
            if not _route_c_overflow(w_c):
                s_c, r_c, p_c, st_c, pr_c = _eval(w_c)
                if ((s_c is None or s_c['device_budget_status'] == 'PASS')
                        and r_c['device_budget_status'] == 'PASS'):
                    width = w_c
                    sel_row, red_row, prior_outputs, stacks_b, prog_1 = s_c, r_c, p_c, st_c, pr_c
                    break

    receipt = dict(
        parent_batch=int(width),
        program_bytes_per_rank=int(prog_1),
        staged_stacks_bytes_per_rank=int(stacks_b),
        selection=sel_row,
        reduction=red_row,
        prior_output_bound_per_rank=int(prior_outputs),
        resharded_eigh_scratch_per_rank=0,
    )
    return int(width), receipt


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
    from gw.tangential_pencil import assemble_ordered_tangential_pencil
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
        pencil = assemble_ordered_tangential_pencil(
            [(points, q, o, d)], infinity if odd_moments else None,
            matmul=mm, matrix_sharding=ms)
        stage = paired_members(pencil, active, gates=gates, matrix_sharding=ms,
                               density_gram=density_gram)
        if density_gram == 'incident-2eV':
            from distrib_la import eigh_local
            from gw.tangential_incident import condition_incident_gram
            rep = NamedSharding(mesh, P())
            stage = condition_incident_gram(
                stage, pencil, active, gates=gates, matrix_sharding=ms,
                eigh=lambda a: eigh_local(jax.lax.with_sharding_constraint(a, rep)))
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
    from gw.tangential_pencil import assemble_tangential_pencil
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

    with timing.section('decoupled.eigh_hvv'):
        hermitian = _hermitian_stack(mesh)(stage['h_vv'])
        with priced(0, eigh_plans[0], hermitian):
            gamma, u = hvv_eigh(hermitian, cut=cut)
        del hermitian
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

