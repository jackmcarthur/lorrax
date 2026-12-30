"""Device-byte accounting for one tangential construction (I 1).

The constructor's physics is the Hermite/Ritz chain in
``gw.tangential_constructor``. Everything that prices it -- the carrier byte
model, the native eigh workspace queries, the map ledger reservations and
the panels that stay live across a stage -- is here, so the driver reads as the
equations and this file reads as the budget.

One :class:`ConstructorCapacity` belongs to one construction. It owns no array:
``retained_panels`` is a view of arrays the driver keeps alive, and the ledger
(``gw.tangential_recipe.CapacityLedger``) owns admission and refusal.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


def retained_span_columns(side, kept):
    """Columns of a rank-local paired round's coefficient map Y (``retain_span``).

    The ordered reduction returns Y [R, 2c] on its solve's own columns
    (``reduce_ordered_tangential_pencil``); ``kept`` = 2 min(R/2, budget)
    bounds 2c (the Ritz carrier is at most the budget). The CT round's
    compacted width of a sector is at most these columns.
    """
    return min(int(side), int(kept))


def held_sector_bytes(n, side, kept):
    """Bytes per parent a finished diagonal sector round keeps for the CT round.

    The positive and signed factors b, c [n, R], the coefficient map Y
    [R, ``retained_span_columns``] and the selected Q, WQ, dWQ and infinity
    panels (at most 3 n R at the conservative side).
    """
    n, side = int(n), int(side)
    return 16 * (5 * n * side + side * retained_span_columns(side, kept))


_SELECTION_SUBSPACE_MIN_N = 1024


def _selection_subspace_ell(
    meta,
    packed: int,
    *,
    pencil_side: int = 0,
    sample_batch: int = 1,
    subspace_ell: int | None = None,
    mesh_xy=None,
    face_mode: bool = False,
) -> int | None:
    """Oversampled rSVD/block-Krylov width ``ell`` for ``phase='selection'`` at ``packed >= 1024``.

    Matches :func:`gw.tangential_directions._rsvd_oversampled_rank` (including
    ``lcm(px, py)`` tile rounding and exact fallback when ``face_mode=True``) so
    large-``n`` direction selection prices its actual ``O(packed * ell + (2*ell)^2)``
    subspace solve instead of legacy full-``n`` ``24 * packed^2 + eigh(n)``.
    """
    n = int(packed)
    if n < _SELECTION_SUBSPACE_MIN_N:
        return None
    cap = None
    if subspace_ell is not None:
        ell = max(1, min(n // 2 - 1, int(subspace_ell)))
    else:
        recipe = getattr(meta, "tangential_recipe", None)
        if isinstance(recipe, dict):
            raw_cap = recipe.get("line_direction_cap")
            if raw_cap is not None and int(raw_cap) >= 1:
                cap = int(raw_cap)
        if cap is None:
            nom_cap = max(1, math.ceil(n / 16))
            if int(pencil_side) > 0:
                per_sample = max(1, int(pencil_side) // max(1, int(sample_batch)))
                cap = min(nom_cap, per_sample) if per_sample >= 32 else nom_cap
            else:
                cap = nom_cap
        if cap + 32 >= n // 2:
            return None
        ell = min(n // 2 - 1, max(cap + 32, 2 * cap))
    if face_mode and mesh_xy is not None:
        step = math.lcm(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"]))
        if step > 1:
            ell_up = -(-ell // step) * step
            ell = ell_up if ell_up < n // 2 else ((n // 2 - 1) // step) * step
            min_ell = (cap + 32) if cap is not None else 1
            if ell < min_ell or ell >= n // 2:
                return None
    return int(ell)


def tangential_byte_terms(meta, *, mesh_xy, execution="local", resolution=None, pencil_side,
                           parent_batch, sample_batch, phase="reduction",
                           selection_faces=None, cross_original_sides=None,
                           padding_output_bytes_per_rank=0, ritz_budget=None,
                           retain_span=False, program_bytes=None,
                           lean_checks=False, coulomb_cached=False, subspace_ell=None,
                           one_support=False):
    """Price constructor carriers; the map CapacityLedger owns admission.

    Selection holds samples, current narrow actions and the n x n direction
    solve (eigh of W^H W); it has no R-by-R pencil. ``selection_faces`` is an internal count
    of the caller's already resident sample and moment faces when that count
    differs from the ordered scalar default. Reduction holds the actual selected
    pencil. Model checks hold factors and bounded samples, with no pencil.
    Native workspace is separately supplied by the service. No threshold
    or independent capacity policy lives in this constructor helper.
    ``ritz_budget`` (the pole budget) prices the rank-local paired (ordered)
    reduction, whose kept span is solved on at most that many columns;
    ``retain_span`` adds its coefficient map output (a bispinor sector round).
    ``program_bytes`` is a face reduction's or CT cross reduction's price per
    rank at the conservative side (``face_batch_width``: these terms tiled over
    the mesh), which replaces its dense temporaries at the actual side.
    ``one_support`` is an even face round's selection (``_select_face_round``): one
    sample's W and dW/ds at a time, and a direction solve its caller prices by plan.
    """
    p = int(mesh_xy.shape["x"]) * int(mesh_xy.shape["y"])
    # Constructor carriers are mu x mu charge operators on every admitted deck.
    packed = int(meta.n_rmu_padded)
    b, a, r = int(parent_batch), int(sample_batch), int(pencil_side)
    if min(packed, b, a) <= 0 or r < 0:
        raise ValueError("GATE tangential_capacity: got: invalid extents; want: positive basis/batches and nonnegative pencil; why: live-set pricing")
    padding_output_bytes_per_rank = int(padding_output_bytes_per_rank)
    if padding_output_bytes_per_rank < 0 or (phase != "reduction" and padding_output_bytes_per_rank):
        raise ValueError("GATE tangential_capacity: round padding outputs require reduction and nonnegative bytes")
    eff_exec = (
        ("local" if getattr(resolution, "layout", "local") == "local" else "face")
        if resolution is not None else str(execution)
    )
    dense_copies = math.ceil(b / p) if eff_exec == "local" else b / p
    if phase == "selection" and one_support:
        dense, sample_faces = 0, 2
    elif phase == "selection":
        sel_ell = _selection_subspace_ell(
            meta, packed, pencil_side=r, sample_batch=a, subspace_ell=subspace_ell,
            mesh_xy=mesh_xy, face_mode=(eff_exec == "face"),
        )
        if sel_ell is not None:
            dil_side = 2 * sel_ell
            dense = packed**2 + 4 * packed * sel_ell + 4 * (dil_side**2)
        else:
            dense = 24 * packed**2
        # Ordered scalar selection keeps its historical two sample faces.
        # A sector caller can supply the number of resident sample AND
        # moment faces from the actual read dictionaries; this prices the
        # four-field photon bank without introducing a user capacity dial.
        sample_faces = (max(2*a, 2) if selection_faces is None
                        else int(selection_faces))
        if sample_faces < 2*a:
            raise ValueError(
                'GATE tangential_capacity: selection_faces underprices '
                f'the {2*a} base sample faces; got {sample_faces}')
    elif phase == "cross_reduction":
        if selection_faces is not None or cross_original_sides is None or len(cross_original_sides) != 2:
            raise ValueError('cross reduction requires two original sides and no selection faces')
        c, t = map(int, cross_original_sides)
        if min(c, t) <= 0:
            raise ValueError('cross reduction original sides must be positive')
        # One parent (per rank on the local route, b/p per rank on the
        # face): the rectangular C-by-T pencil, projected on the two compacted
        # retained spans (r = K_C + K_T) into the joint square, its eigh
        # chain on [r, r] (about 7.3-7.6 r^2 live) and the [n, r] outputs,
        # plus the compacted span maps Y_C [c, K_C], Y_T [t, K_T] the round
        # packs for it. Compiled on one A100-80GB, one parent, at CrI3 (c, t,
        # r) = (23296, 33792, 30720), (18304, 26624, 30720) and its 1/2, 1/4
        # and Fe-4^3-sized shapes (3584, 4608, 3968), spans on the ladder or
        # at 2c, XLA rematerialization on and off: temp + output 0.73-0.82 of
        # this term; with the arguments, 0.80-0.87 of this term plus the
        # narrow actions.
        dense = 0 if program_bytes is not None else c*t + 8 * r*r + 4 * packed * r + max(c, t) * r
        sample_faces = 0
    elif phase == "reduction":
        if selection_faces is not None:
            raise ValueError('selection_faces applies only to selection')
        if program_bytes is not None:
            dense = 0
        elif ritz_budget is None:
            # Compiled even local round programs (P4, one parent per rank),
            # temp + output: 11.7-12.5 side**2 (side 5152/10304, n 896/1792).
            dense = int(math.ceil(12.5 * r * r)) + 12 * packed * r
        else:
            # Paired: the pencil and its paired members, then the kept-span
            # algebra on [2c, 2c], 2c = 2 min(side/2, budget), beside the
            # members. Compiled temp + output per side**2, one parent on one
            # A100, against this price, at (side, n/side, 2c/side): 18304
            # 0.18 0.65: 4.64 vs 8.46; 23296 0.14 0.51: 3.76-4.23 vs 7.51;
            # 10752 0.17 0.48: 3.89 vs 7.68; 10752 0.17 0.80: 6.55 vs 8.92;
            # 5376 0.17 0.60: 7.86 vs 8.08; 5376 and 10752 0.17 1.0: 9.68 vs
            # 10.0; 9984 0.33 1.0: 9.30 vs 12.0. Small sides compile with more
            # side**2 temporaries (no rematerialization), so the side**2 term
            # is not lowered below 5. At 2c = side this is the old 8 side**2.
            kept = 2 * min(r // 2, int(ritz_budget))
            dense = 5 * r*r + 3 * kept*kept + 12 * packed * r
            if retain_span:
                # A sector round also returns Y [R, retained_span_columns].
                # Compiled on one A100-80GB, one parent, CC and TT at CrI3
                # sides 18304-33792, their 1/2 and 1/4 and Fe-4^3-sized
                # (3584, 4608), spans R or 2c, XLA rematerialization on and
                # off: temp + output 0.46-0.96 of this term. The tightest is
                # TT 33792 (0.89-0.96); CC 23296 compiles at 0.46-0.52.
                dense += r * retained_span_columns(r, kept)
        sample_faces = 0
    elif phase == "model":
        if selection_faces is not None:
            raise ValueError('selection_faces applies only to selection')
        if lean_checks:
            dense = (4 * packed * r) if coulomb_cached else (packed**2 + 4 * packed * r)
            sample_faces = 1
        elif coulomb_cached:
            dense = 4 * packed**2 + 4 * packed * r
            sample_faces = max(2*a, 2)
        else:
            dense = 8 * packed**2 + 4 * packed * r
            sample_faces = max(2*a, 2)
    else:
        raise ValueError(f"unknown tangential capacity phase: {phase}")
    action_side = sum(map(int, cross_original_sides)) if phase == 'cross_reduction' else r
    terms = {
        "sample_or_moment_batch": math.ceil(16*b*sample_faces*packed**2/p),
        "narrow_actions": math.ceil(16*b*3*packed*action_side/p),
        # jnp.pad creates new arrays while all source panels still live. The
        # reduction envelope covers the old actions, not these new outputs.
        "round_padding_outputs": padding_output_bytes_per_rank,
        "replicated_scalars": 8*b*(12*action_side+4*packed),
        "phase_dense_temporaries": math.ceil(16*dense_copies*dense) + int(program_bytes or 0),
    }
    return {"terms_bytes_per_rank": terms,
            "resident_bytes_per_rank": sum(terms.values()),
            "layout": eff_exec, "phase": phase, "pencil_side": r,
            "parent_batch": b, "sample_batch": a,
            "sample_face_count": sample_faces}


def constructor_eigenplan(mesh_xy, side, execution, *, room, backend="auto"):
    """The eigh service plan of a constructor layout: whole parents per rank
    ('local', the q-local kernel; ``room`` None) or the complete mesh ('face',
    ``face_eigh``: distrib_la decides each stack against ``room``, required, which
    is in no cache key). Pricing uses :func:`constructor_price_plan`."""
    if execution == "face":
        from gw.tangential_execution import face_eigh
        return face_eigh(mesh_xy, int(side), room=room, backend=backend)
    return _local_eigenplan(mesh_xy, int(side))


def constructor_price_plan(mesh_xy, side, execution, *, backend="auto"):
    """The plan a constructor layout's eigh workspace is priced on: the local
    kernel, or the whole-mesh plan with no room (``face_eigh_price``), which never
    decides or runs a stack."""
    if execution == "face":
        from gw.tangential_execution import face_eigh_price
        return face_eigh_price(mesh_xy, int(side), backend=backend)
    return _local_eigenplan(mesh_xy, int(side))


@lru_cache(maxsize=None)
def _local_eigenplan(mesh_xy, side):
    import distrib_la
    return distrib_la.plan("eigh", mesh_xy, n=side, backend="off", batched_route="batch_reshard")


def even_reduction_entries(*, side, packed, infinity, kept):
    """Matrix entries, over the whole mesh, of one parent's even face reduction: ``(handed on, beside)``.

    ``side`` R counts finite and ``infinity`` I columns, ``packed`` n the rows, ``kept`` K the Ritz carrier.
    The assembly hands on the Gram matrix, O^ [n,R], Q [n,R-I], three infinity panels [n,I] and G's
    infinity columns. Beside them live, at the peak of
    - the assembly: its second product [R,R] and the two copies of a factor [n,R] its exchange makes;
    - the iteration on the kept subspace: four panels of its ``SUBSPACE_OVERSAMPLING`` K columns;
    - the keep stage, which has no G any more: seven [R,K] in all.
    Measured on 2x2 at R 73,728, n 28,000: 3.60 R^2 in the assembly, 3.62 by this count.
    """
    from gw.tangential_execution import SUBSPACE_OVERSAMPLING
    r, n, i, k = int(side), int(packed), int(infinity), min(int(side), int(kept))
    iteration = int(4 * SUBSPACE_OVERSAMPLING * r * k) if 2 * SUBSPACE_OVERSAMPLING * k <= r else 0
    return r * r + 2 * n * (r + i) + r * i, max(r * r + 2 * n * r, iteration, 7 * r * k - r * r)


#: Workspace of cuSOLVERMp's syevd in tiles of the matrix (0.9.1, sides 10,752 and 52,736 on 2x2): the
#: same at every block size in float64; block 256 in complex128, less at smaller blocks.
SYEVD_WORKSPACE_TILES = {8: 3.01, 16: 1.3}


def staged_sector_bytes(*, parents, ranks, side, carrier, packed):
    """Per-rank bytes of one sector's staged reduction of ``parents`` parents (complex128).

    ``side`` is the pencil side R (H'_vv is R/2), ``carrier`` the kept-span columns c (None,
    the relaxed tier: R/2), ``packed`` the rows n. The selected panels are the caller's arrays
    and are not counted here. Returns ``(stacks, boundaries)``: the largest stage run (its
    input stacks, the eigenvectors it reads and the stack it writes: the members; the members,
    U of H'_vv and the restricted pencil; the restricted pencil, U of the Schur complement and
    (Y, Y^H G_r Y); (Y, Y^H G_r Y, O_r, span), the Ritz rotation and the outputs), and for each
    eigh, H'_vv, the Schur complement and Y^H G_r Y, ``(extent, stacks live beside it)``.
    """
    hvv = int(side) // 2
    c = int(carrier or hvv)
    two, n = 2 * c, int(packed)
    per_rank = lambda elements: -(-16 * int(elements) * int(parents) // int(ranks))
    members = 6 * hvv * hvv + 2 * n * hvv
    restricted = 2 * two * two + 2 * c * c + hvv * c + n * two
    ritz = 2 * two * two + hvv * c + n * two
    outputs = int(side) * two + 2 * n * two
    stacks = max(members + hvv * hvv + restricted, restricted + c * c + 2 * two * two,
                 ritz + two * two + outputs)
    return per_rank(stacks), ((hvv, per_rank(members + hvv * hvv)), (c, per_rank(restricted)),
                              (two, per_rank(ritz)))


def staged_cross_bytes(*, parents, ranks, side, rows):
    """Per-rank bytes of one round's staged CT at joint ``side`` K with output ``rows``
    (n_C, n_T), complex128: ``(stacks, boundaries)``. The stacks are the pencil (metric, value,
    O_C, O_T) beside U of the metric and the keep stage's (Y^H V Y, Y); the boundaries are the
    two eighs' live stacks, the metric beside the pencil and the Ritz step beside
    (Y^H V Y, Y, O_C, O_T)."""
    k, n = int(side), sum(int(r) for r in rows)
    per_rank = lambda elements: -(-16 * int(elements) * int(parents) // int(ranks))
    pencil, keep = 2 * k * k + n * k, 2 * k * k
    return per_rank(pencil + k * k + keep), ((k, per_rank(pencil)), (k, per_rank(keep + n * k)))


def face_eigh_room(admission, held=0, *, stage):
    """Room per rank for a face constructor's eigh stacks, or ``distrib_la.RoomExhausted``.

    ``stage`` names the admission. Where the admitted row leaves no room (the
    ledger admitted it over budget and warned), the result is
    ``RoomExhausted(stage, priced, available)``: the stacks take the whole mesh,
    the minimum-footprint route, with a warning (lead ruling 2026-10-19).

    ``admission`` is a face batch admission row (``face_batch_width``) and
    ``held`` what is live beside it that the row does not hold: the receipt's
    upper bound on the factors every parent keeps. Both are shape prices,
    so every rank agrees on the room. It is floored to a whole GiB at or above 1 GiB and
    exact below (``lxkit.memory.bucket``).
    """
    # ponytail: the face programs are keyed on the plan, and so on this
    # floored room; a room that crosses a GiB between SC maps recompiles the
    # face parent program. Upgrade path: key the programs on the decision
    # tuple (route, matrices per rank, rounds) instead of the room.
    available = int(admission['available_device_bytes_per_rank'])
    priced = int(admission['aggregate_bytes_per_rank']) + int(held)
    from lxkit import memory
    from distrib_la import room_or_exhausted
    return room_or_exhausted(memory.bucket(available - priced), stage=stage, priced_bytes=priced,
                             available_bytes=available)


def check_eigh_room(model_row, price):
    """The passivity/held checks' eigh room: beside the model row and ``price`` (the check
    program's proposed size, ``face_check_bytes``), with the row's own reservation of that
    same n x n eigh handed back (the model phase prices it; run30k: 8 GiB without the
    hand-back, 15 with it).  The model row is booked to ``spole.passivity_held``; the check
    program is booked there compiled (``tangential_local.book_check_eighs``)."""
    from lxkit import memory
    held = model_row['aggregate_bytes_per_rank'] - model_row['native_workspace'].get('eigh', 0)
    aggregate = held + price
    geometry = model_row.get('geometry', {})
    ranks = int(geometry.get('px', 1)) * int(geometry.get('py', 1))
    memory.book(memory.Price(
        operands=memory.Term(float(model_row.get('baseline_bytes_per_rank', 0)),
                             source="live outside the ledger at bind"),
        xla=memory.Term(spread=float(held) * ranks, source="model ledger row"),
        ranks=ranks, label="spole.passivity_held"), stage="spole.passivity_held")
    return face_eigh_room(dict(model_row, aggregate_bytes_per_rank=aggregate),
                          stage="tangential passivity/held checks")


def _shard_bytes(array):
    return int(np.prod(array.sharding.shard_shape(array.shape))) * array.dtype.itemsize


def round_padding_output_bytes(states, infinity, widths, infinity_width):
    """Per-rank bytes of new padded panels while every input remains live."""
    def output_bytes(array, width):
        if int(array.shape[-1]) == int(width):
            return 0
        shape = (*array.shape[:-1], int(width))
        return int(np.prod(array.sharding.shard_shape(shape))) * array.dtype.itemsize

    return (sum(output_bytes(array, width)
                for state, width in zip(states, widths) for array in state[1:])
            + sum(output_bytes(array, infinity_width) for array in infinity))


class ConstructorCapacity:
    """Plans, native workspace and ledger rows for one construction.

    Parameters
    ----------
    meta : Meta
        Current packed centroid basis; supplies ``n_rmu_padded`` to the byte
        model and to the eigh extents.
    resolution : LinalgResolution
        The once-resolved dense policy; its layout prices the dense temporaries.
    mesh_xy : Mesh
        The run's named x/y mesh, never reconstructed here.
    ledger : CapacityLedger
        The map's ledger. It owns the budget, the refusal and the receipt.
    upstream : tuple of str
        Stage names already live when the construction starts; every
        reservation is concurrent with exactly these.

    The driver keeps two facts current as it moves through the chain:

    ``retained_panels``
        the narrow panels other parents still hold, charged on every row so
        they are visible storage rather than headroom hidden in a limit;
    ``batch_width``
        the parent batch the next price is for.
    """

    def __init__(self, meta, resolution=None, *, mesh_xy, ledger, upstream, execution="local"):
        self.execution = execution
        self._meta = meta
        self._resolution = resolution
        self._eigh_backend = str(getattr(resolution, "eigh_backend", "auto") if resolution is not None else "auto")
        self._mesh_xy = mesh_xy
        self._ledger = ledger
        self._upstream = tuple(upstream)
        self._n = int(meta.n_rmu_padded)
        self.native_queries = {}
        self._native_maxima = {"eigh": 0}
        self._workspace = 0
        self._side = 0
        self._phase = "selection"
        self.retained_panels = ()
        self.batch_width = 1
        # The pole budget of a rank-local paired reduction, else None: its
        # largest eigh is max(H'_vv, 2 x Ritz width), not the pencil side.
        self.ritz_budget = None
        # A bispinor sector round also returns its coefficient map Y.
        self.retain_span = False
        # An even face round selects one support at a time.
        self.one_support = False
        # Face route: room per rank beside the admitted live set, which
        # distrib_la reads to run an eigh stack one whole matrix per rank.
        self.face_room = None
        # Face route: the reduction program's price per rank (the batch admission).
        self.program_bytes = None
        self.resharded_eigh_scratch = 0

    def eigenplan(self, side):
        """One service plan per configured execution layout and actual side;
        a face plan decides its stacks against ``face_room``, which the face
        admission sets first (``face_eigh_room``; unset is refused by name)."""
        if self.execution == "face" and self.face_room is None:
            raise ValueError("GATE tangential_face_room: got: a face constructor eigh plan before "
                             "its room; want: face_room = face_eigh_room(admission) first; why: "
                             "distrib_la refuses every eigh stack in room 0")
        return constructor_eigenplan(self._mesh_xy, int(side), self.execution,
                                     room=self.face_room if self.execution == "face" else None,
                                     backend=self._eigh_backend)

    def eigh_bytes(self, extent):
        """The eigh stack's compiled figure at ``extent`` (``distrib_la.eigh_stack_bytes``), its
        first attempt: the selection's stacks run eagerly and a face round's inside its
        checked first program; cached and recorded in the receipt's ``native_queries``.
        A local constructor's stacks run on route (c) under the run's own room and cut (a
        selection) or inside its round program (a reduction): proposed, not compiled
        (``distrib_la.eigh_stack_proposal``)."""
        import distrib_la
        shapes = ((self.batch_width, int(extent), int(extent)),)
        if ("eigh", shapes) not in self.native_queries:
            self.native_queries[("eigh", shapes)] = (
                distrib_la.eigh_stack_proposal(self._mesh_xy, shapes[0], np.complex128)
                if self.execution == "local" else distrib_la.eigh_stack_bytes(
                    constructor_price_plan(self._mesh_xy, int(extent), self.execution,
                                           backend=self._eigh_backend),
                    shapes[0], np.complex128, phase="first"))
        return self.native_queries[("eigh", shapes)]

    @property
    def ledger(self):
        """The shared ledger this construction reserves in (``CapacityLedger``)."""
        return self._ledger

    def plan(self, side=None, *, phase=None, sample_batch=1,
             selection_faces=None, eigen_side=None, cross_original_sides=None,
             padding_output_bytes_per_rank=0, runs_in=None,
             lean_checks=False, coulomb_cached=False, subspace_ell=None):
        """Admit this phase's actual live set before allocating it, priced in ``runs_in``.

        ``side`` is the pencil side this price is for; omit it to reprice the
        side already in hand.
        """
        if phase is not None:
            self._phase = phase
        if side is None:
            side = self._side
        self._side = side
        # A local reduction round admits its own executable, eigh stacks included, beside
        # this row (tangential_execution.price_round); the row holds its operands only.
        price, native = self.quote(side, phase=self._phase, eigh=not (
                                       self.execution == "local" and self._phase == "reduction"),
                                   sample_batch=sample_batch,
                                   selection_faces=selection_faces, eigen_side=eigen_side,
                                   cross_original_sides=cross_original_sides,
                                   padding_output_bytes_per_rank=padding_output_bytes_per_rank,
                                   lean_checks=lean_checks, coulomb_cached=coulomb_cached,
                                   subspace_ell=subspace_ell)
        self._workspace = sum(native.values())
        row = self._reserve("constructor.plan", price["resident_bytes_per_rank"], runs_in)
        row['execution'] = self.execution
        return dict(row, price=price, native_workspace=dict(native))

    def quote(self, side, *, phase, eigh=True, sample_batch=1, selection_faces=None, eigen_side=None,
              cross_original_sides=None, padding_output_bytes_per_rank=0,
              lean_checks=False, coulomb_cached=False, subspace_ell=None):
        """Return an unrecorded phase price for route selection/preflight."""
        side = int(side)
        n = self._n
        price = self.resident_quote(
            side, phase=phase, sample_batch=sample_batch,
            selection_faces=selection_faces, cross_original_sides=cross_original_sides,
            padding_output_bytes_per_rank=padding_output_bytes_per_rank,
            lean_checks=lean_checks, coulomb_cached=coulomb_cached,
            subspace_ell=subspace_ell)
        if eigen_side is None and phase == "reduction" and self.ritz_budget is not None:
            eigen_side = max(side // 2, 2 * min(side // 2, int(self.ritz_budget)))
        if phase == "selection":
            sel_ell = _selection_subspace_ell(
                self._meta, n, pencil_side=side, sample_batch=sample_batch,
                subspace_ell=subspace_ell, mesh_xy=self._mesh_xy,
                face_mode=(self.execution == "face"),
            )
            extents = {2 * sel_ell} if sel_ell is not None else {n}
        elif phase in ("reduction", "cross_reduction"):
            extents = {side if eigen_side is None else int(eigen_side)}
        elif phase == "model" and lean_checks and coulomb_cached:
            extents = set()
        else:
            extents = {n}
        # Eigh scratch is transient: replace it at each phase boundary. It is the eigh
        # stack's program compiled at its shape on the whole-mesh plan (never run), plus its
        # provider's workspace query: the room distrib_la reads to run a stack one whole
        # matrix per rank is what this admission leaves over.
        self._native_maxima["eigh"] = (
            max(self.eigh_bytes(e) for e in sorted(extents))
            if (eigh and extents)
            else 0
        )
        if eigh and phase == "reduction":
            self._native_maxima["eigh"] = max(self._native_maxima["eigh"], self.resharded_eigh_scratch)
        self._workspace = sum(self._native_maxima.values())

        return price, dict(self._native_maxima)

    def resident_quote(self, side, *, phase, sample_batch=1,
                       selection_faces=None, cross_original_sides=None,
                       padding_output_bytes_per_rank=0,
                       lean_checks=False, coulomb_cached=False, subspace_ell=None):
        """Price the live arrays without invoking a native workspace query.

        This is an optimistic admission bound. Route selection uses it first
        because a local provider need not support an extent whose resident
        arrays already exceed the device budget; any native workspace can only
        make that route larger.
        """
        side = int(side)
        price = tangential_byte_terms(
            self._meta, mesh_xy=self._mesh_xy, execution=self.execution,
            pencil_side=side, parent_batch=self.batch_width,
            sample_batch=sample_batch, phase=phase,
            selection_faces=selection_faces,
            cross_original_sides=cross_original_sides,
            padding_output_bytes_per_rank=padding_output_bytes_per_rank,
            ritz_budget=self.ritz_budget, retain_span=self.retain_span,
            program_bytes=self.program_bytes if phase in ("reduction", "cross_reduction") else None,
            lean_checks=lean_checks, coulomb_cached=coulomb_cached,
            subspace_ell=subspace_ell, one_support=self.one_support)
        # Other parents' narrow inputs survive selection and each model's
        # checks; they are additional live storage, never hidden in a limit.
        extra = sum(_shard_bytes(a)
                    for a in {id(a): a for a in self.retained_panels}.values())
        price["terms_bytes_per_rank"]["retained_parent_panels"] = extra
        price["resident_bytes_per_rank"] += extra
        return price

    def preview(self, side, *, phase, sample_batch=1, selection_faces=None,
                cross_original_sides=None, padding_output_bytes_per_rank=0, beside=0,
                lean_checks=False, coulomb_cached=False, subspace_ell=None):
        """Preview device admission without appending a ledger row; ``beside`` is a resident
        the price does not hold (other parents' panels)."""
        # A candidate carrier may be rejected in favour of the current
        # round's smaller one.  Its workspace must not become a high-water
        # charge on that fallback: only an admitted plan advances maxima.
        maxima, workspace = dict(self._native_maxima), self._workspace
        try:
            price, native = self.quote(side, phase=phase, sample_batch=sample_batch,
                                       selection_faces=selection_faces,
                                       cross_original_sides=cross_original_sides,
                                       padding_output_bytes_per_rank=padding_output_bytes_per_rank,
                                       lean_checks=lean_checks, coulomb_cached=coulomb_cached,
                                       subspace_ell=subspace_ell)
        finally:
            self._native_maxima, self._workspace = maxima, workspace
        return self._ledger.preview(
            resident_bytes_per_rank=price['resident_bytes_per_rank'] + int(beside),
            workspace_bytes_per_rank=sum(native.values()),
            concurrent_with=self._upstream)

    def live(self, arrays, *, eigen_sides=()):
        """Bind the ledger to these live arrays and any sequential native eigensolves."""
        if eigen_sides:
            self._native_maxima["eigh"] = max(self.eigh_bytes(n) for n in eigen_sides)
            self._workspace = sum(self._native_maxima.values())
        # Callees price only their additional allocations. Supply their
        # exact current inputs instead of the future dense-phase envelope,
        # so a store read does not count its own returned arrays twice.
        unique = {id(array): array for array in (*arrays, *self.retained_panels)}
        row = self._reserve("constructor.live",
                            sum(_shard_bytes(a) for a in unique.values()))
        self._ledger.live_stages = (*self._upstream, row["stage"])

    def _reserve(self, kind, resident_bytes_per_rank, runs_in=None):
        return self._ledger.reserve(
            f"{kind}.{len(self._ledger.entries)}",
            resident_bytes_per_rank=resident_bytes_per_rank,
            workspace_bytes_per_rank=self._workspace,
            concurrent_with=self._upstream, runs_in=runs_in, whole=self.execution != "face")
