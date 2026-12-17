"""Construct and check the positive ordered optical branches before native publication."""

from functools import lru_cache

import jax
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common.units import RYD_TO_EV
from gw.tangential_ordered_tail import (
    OrderedOpticalWindow,
    ordered_gate_factors,
    project_ordered_branch,
)


@lru_cache(maxsize=32)
def _mask_active_face(sharding):
    """Cached sharded zero-mask for inactive columns of a compacted face panel."""
    import jax.numpy as jnp

    def _apply(active, compact_face):
        return jnp.where(active[:, None, :], compact_face, 0.0)

    return jax.jit(_apply, out_shardings=sharding)


def ordered_partners(full_indices, kgrid):
    """Map each explicitly measured positive q row to the explicitly measured −q row."""
    from symmetry_maps import q_negation_index

    indices = np.asarray(full_indices)
    negative = np.asarray(q_negation_index(kgrid))
    if not np.array_equal(np.sort(indices), np.arange(negative.size)):
        raise ValueError(
            "ordered_optical requires every full-grid q in its physical centroid frame"
        )
    return np.argsort(indices)[negative[indices]]


def _ordered_eigh_room(stage: str, *, room_bytes: int | None = None, stage_plan=None):
    """Resolve device room for ordered-delivery eigh, returning ``RoomExhausted`` at 0."""
    from distrib_la import room_or_exhausted
    from lxkit import memory

    if stage_plan is not None:
        raw_room = int(stage_plan.entry_room_bytes)
    elif room_bytes is not None:
        raw_room = int(room_bytes)
    else:
        raw_room = int(memory.room())
    avail = int(memory.run().get("budget", raw_room) or raw_room)
    return room_or_exhausted(
        raw_room,
        stage=stage,
        priced_bytes=max(0, avail - raw_room),
        available_bytes=max(0, avail),
    )


def project_ordered_round(
    model,
    counts,
    *,
    ids,
    spec,
    mesh,
    budget,
    ledger,
    column_extent,
    tolerance,
    backend,
    room_bytes: int | None = None,
    stage_plan=None,
):
    """Project each parent while its carrier is live. Only delivered factors survive the round."""
    from gw.tangential_local import batch_to_face, face_rows
    from gw.tangential_execution import face_eigh, is_face, price_round

    window = OrderedOpticalWindow(**spec["window"])
    rep = NamedSharding(mesh, P())
    if not is_face(model[0]) and spec["exterior_metric"] == "retarded_advanced":
        from gw.tangential_ordered_batch import project_local

        local = project_local(
            model,
            counts,
            ids,
            window=window,
            tolerance=tolerance,
            mesh=mesh,
            budget=budget,
            column_extent=column_extent,
        )
        if local is not None:
            from common.collectives import device_put_process_local
            (b, poles, active), info = local
            face = batch_to_face(mesh)(b)
            poles = device_put_process_local(poles, rep)
            active = device_put_process_local(active, rep)
            return [
                ((face_rows(mesh, (i,))(face), poles[i : i + 1], active[i : i + 1]), r)
                for i, r in enumerate(info)
            ]
    from common.collectives import device_put_process_local, device_put_process_local_cached
    face = model[0] if is_face(model[0]) else batch_to_face(mesh)(model[0])
    poles_rep = device_put_process_local(model[1], rep)
    width = column_extent(window.target)
    _round_room_bytes: int | None = (
        int(stage_plan.entry_room_bytes)
        if stage_plan is not None
        else (int(room_bytes) if room_bytes is not None else None)
    )
    if _round_room_bytes is None and any(int(c) > int(window.target) for c in counts):
        from lxkit import memory as _lx_memory
        _round_room_bytes = int(_lx_memory.room())
    _round_eigh_room = (
        _ordered_eigh_room(
            "ordered_optical branch projection eigh",
            room_bytes=_round_room_bytes,
        )
        if _round_room_bytes is not None
        else None
    )
    result = []
    for slot, (q, count) in enumerate(zip(ids, counts, strict=True)):
        b = face_rows(mesh, (slot,))(face)
        p = poles_rep[slot : slot + 1]

        def admit(executable, arrays):
            previous = tuple(a for child, _ in result for a in child)
            budget.live((*model, face, *previous, *arrays))
            price_round(executable, mesh, ledger.price(ledger.entries[-1]))

        out, squared, keep, record = project_ordered_branch(
            b,
            p,
            int(count),
            window,
            mesh=mesh,
            eigenplan=lambda n: face_eigh(
                mesh, n,
                room=(
                    _round_eigh_room
                    if _round_eigh_room is not None
                    else _ordered_eigh_room("ordered_optical branch projection eigh")
                ),
                backend=backend,
            ),
            column_extent=column_extent,
            admit_stage=admit,
            multiplet_tol=tolerance,
            exterior_metric=spec["exterior_metric"],
        )
        if keep > window.target:
            raise ValueError(
                f"ordered_optical q={q}: {keep} active poles exceed the common capacity {window.target}"
            )
        active = device_put_process_local_cached(np.arange(width)[None] < keep, rep)
        # The source carrier of a checked small parent can itself be narrower than the final capacity.
        # Only the logical active prefix survives a replay, even if a parent had nonzero padding.
        take = min(keep, width)
        import jax.numpy as jnp

        squared = jnp.pad(
            squared[:, :take], ((0, 0), (0, width - take)), constant_values=1.0
        )
        compact_face = face_rows(mesh, (0,), width)(out)
        child = (_mask_active_face(compact_face.sharding)(active, compact_face), squared, active)
        result.append((child, record))
        del b, p, out, squared, active, child
    return result


@lru_cache(maxsize=None)
def _pair(mesh, local=False):
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())

    def pair(plus, minus):
        b, poles, active = minus
        return ordered_gate_factors(plus, (b.conj(), poles, active))

    batch = NamedSharding(mesh, P(("x", "y")))
    return jax.jit(pair, out_shardings=(batch,) * 3 if local else (face, rep, rep))


@lru_cache(maxsize=None)
def _signed_moments(mesh, local):
    """Full and projected absolute errors and reference norms, with the native factor of two."""
    import jax.numpy as jnp
    from gw.tangential_execution import face_matmul
    from gw.tangential_local import BATCH, _mm

    mm = _mm if local else face_matmul(mesh)

    def measure(signed, qi, targets):
        factor, mu, active = signed
        omega = jnp.where(active, 1 / jnp.where(active, mu, 1.0), 0.0)
        rows = []
        for order, reference in enumerate(targets):
            model = (
                mm(factor * (omega ** (order + 1))[:, None, :], factor, transb="C") / 2
            )
            delta = model - reference
            project = lambda x: mm(qi, mm(x, qi), transa="C")
            rows.append(
                jnp.stack(
                    [
                        jnp.linalg.norm(x, axis=(-2, -1))
                        for x in (delta, reference, project(delta), project(reference))
                    ],
                    axis=-1,
                )
            )
        return jnp.stack(rows, axis=1)

    if local:
        measure = jax.shard_map(
            measure,
            mesh=mesh,
            in_specs=(P(BATCH),) * 3,
            out_specs=P(BATCH),
            check_vma=False,
        )
    return jax.jit(measure, out_shardings=NamedSharding(mesh, P()))


def _moment_receipt(rows):
    if not np.isfinite(rows).all():
        raise ValueError("ordered_optical delivered signed moment norm is nonfinite")
    output = {}
    for order, (err, ref, projected, ref_projected) in enumerate(rows):

        def defect(numerator, denominator):
            return dict(
                absolute_fro=float(numerator),
                reference_fro=float(denominator),
                relative=float(numerator / denominator) if denominator > 0 else None,
            )

        output[f"m{order}"] = dict(
            full=defect(err, ref), original_infinity=defect(projected, ref_projected)
        )
    return output


def check_ordered_delivery(
    models,
    partners,
    receipts,
    *,
    bank,
    moments,
    header,
    moment_header,
    meta,
    config,
    mesh,
    budget,
    ledger,
    recipe,
    gates,
    column_extent,
    backend,
    room_bytes: int | None = None,
    stage_plan=None,
):
    """Apply the original signed passivity, held and full-moment equations to the delivered q/−q."""
    from common import timing
    from common.progress import LoopProgress
    from file_io.tangential_store import RoundReader, read_round_samples
    from gw.tangential_capacity import check_eigh_room
    from gw.tangential_directions import (
        _round_kernels,
        _sample_point,
        infinity_directions,
    )
    from gw.tangential_execution import compiled_for, face_eigh, price_round
    from gw.tangential_local import BATCH, check_round, face_rows, parent_rounds
    from common.staged_reshard import face_to_batch_reshard
    from gw.w_isdf import response_coulomb_powers

    held_ids = tuple(map(int, recipe["held_ids"]))
    nodes = [_sample_point(recipe, i) for i in held_ids]
    local = budget.execution == "local"
    width = mesh.size if local else 1
    batch = NamedSharding(mesh, P(BATCH))
    to_batch = face_to_batch_reshard(mesh)
    kernels = _round_kernels(mesh, "batch" if local else "face")

    def stack(ids):
        if not local:
            return models[ids[0]]
        import jax.numpy as jnp

        from common.collectives import device_put_process_local
        members = [models[i] for i in ids]
        factor = face_rows(mesh, tuple(range(len(ids))))(*(m[0] for m in members))
        return (
            to_batch(factor),
            *(
                device_put_process_local(jnp.concatenate([m[j] for m in members]), batch)
                for j in (1, 2)
            ),
        )

    def load(reader, source, ids, fields, **kwargs):
        with reader.phase() as io:
            data, _ = read_round_samples(
                io,
                meta=meta,
                header=source,
                q_ids=ids,
                fields=fields,
                partition_spec=P(BATCH) if local else None,
                **kwargs,
            )
        return data

    budget.batch_width = width
    budget.retained_panels = tuple(a for m in models.values() for a in m)
    delivery_rounds = parent_rounds(len(partners), width)
    _delivery_room_bytes: int | None = (
        int(stage_plan.entry_room_bytes)
        if stage_plan is not None
        else (int(room_bytes) if room_bytes is not None else None)
    )
    if _delivery_room_bytes is None and (not local) and delivery_rounds:
        from lxkit import memory as _lx_memory
        _delivery_room_bytes = int(_lx_memory.room())
    _face_delivery_plan = (
        None
        if (local or not delivery_rounds)
        else face_eigh(
            mesh,
            int(meta.n_rmu_padded),
            room=_ordered_eigh_room(
                "ordered_optical delivery eigh",
                room_bytes=_delivery_room_bytes,
            ),
            backend=backend,
        )
    )
    with timing.section("spole.ordered_delivery"):
        _dprog = LoopProgress(
            max(1, len(delivery_rounds)),
            title="tangential ordered delivery checks",
            item_name="round",
            max_updates=min(max(1, len(delivery_rounds)), 10),
        ).start()
        with (
            RoundReader(bank["path"], mesh_xy=mesh) as bank_reader,
            RoundReader(moments["path"], mesh_xy=mesh) as moment_reader,
        ):
            for ids, real, _ in delivery_rounds:
                budget.live(())
                positive = stack(ids)
                mates = [int(partners[q]) for q in ids]
                partner = stack(mates)
                budget.live((*positive, *partner))
                pair_program = compiled_for(_pair(mesh, local), (positive, partner))
                price_round(
                    pair_program, mesh, ledger.price(ledger.entries[-1]), whole=local
                )
                signed = pair_program(positive, partner)
                del partner
                live = (*positive, *signed)
                budget.live(live)
                root, inverse, _ = response_coulomb_powers(
                    meta,
                    config,
                    mesh_xy=mesh,
                    bank_io=bank,
                    q_span=(ids[0], ids[real - 1] + 1),
                )
                del root
                if local:
                    inverse = to_batch(
                        face_rows(mesh, tuple(q - ids[0] for q in ids))(inverse)
                    )
                live = (*live, inverse)
                budget.live(live)
                h = load(bank_reader, header, ids, ("Wc", "dWc_ds"), sample_ids=held_ids)
                live = (*live, *h.values())
                budget.live(live)
                m = load(moment_reader, moment_header, ids, ("M0", "M1", "M2", "M3"))
                live = (*live, *m.values())
                budget.live(live)
                n = int(meta.n_rmu_padded)
                plan = budget.eigenplan(n) if local else _face_delivery_plan
                qi, _ = infinity_directions(
                    kernels,
                    m["M1"],
                    int(recipe["infinity_width"]),
                    eigh_plan=plan,
                    column_extent=column_extent,
                    multiplet_tol=recipe["multiplet_relative_tolerance"],
                )
                row = budget.plan(
                    positive[0].shape[-1], phase="model", sample_batch=len(nodes)
                )
                budget.live((*live, qi))
                passive_rows, held_rows, _, defect_rows = check_round(
                    positive,
                    signed,
                    inverse,
                    (h["Wc"], h["dWc_ds"]),
                    (m["M1"], m["M3"]),
                    qi,
                    real=real,
                    nodes=nodes,
                    eta_ry=recipe["eta_ev"] / RYD_TO_EV,
                    mesh_xy=mesh,
                    eigh_plan=plan,
                    ordered=True,
                    room=lambda price: check_eigh_room(row, price),
                    admit_local=lambda executable: price_round(
                        executable, mesh, ledger.price(ledger.entries[-1]), whole=True
                    ),
                )
                args = (signed, qi, tuple(m[f"M{i}"] for i in range(4)))
                moment_program = compiled_for(_signed_moments(mesh, local), args)
                price_round(
                    moment_program, mesh, ledger.price(ledger.entries[-1]), whole=local
                )
                norm_rows = np.asarray(moment_program(*args))
                for slot, (q, mate) in enumerate(
                    zip(ids[:real], mates[:real], strict=True)
                ):
                    passive, held, defects = jax.tree.map(
                        lambda a: np.asarray(a)[slot : slot + 1],
                        (passive_rows, held_rows, defect_rows),
                    )
                    receipts[q]["delivered_signed_moments"] = _moment_receipt(
                        norm_rows[slot]
                    )
                    _record_ordered_checks(
                        receipts[q],
                        q,
                        mate,
                        passive,
                        held,
                        defects,
                        held_ids,
                        gates,
                        recipe,
                    )
                del live, positive, signed, inverse, h, m, qi
                _dprog.step()
        _dprog.finish()


def _record_ordered_checks(
    receipt, q, mate, passive, held, defects, held_ids, gates, recipe
):
    from gw.tangential_gates import passivity_refusal

    if not passive["passivity"][0]:
        raise ValueError(
            passivity_refusal(
                passive,
                0,
                q,
                gates=gates,
                eta_ev=recipe["eta_ev"],
                ordered=True,
                gate_hash=recipe["gate_hash"],
            )
        )
    measurements = dict(
        passivity=(
            {k: np.asarray(v).tolist() for k, v in passive.items() if k != "passivity"},
            True,
        ),
        held_w=(
            [
                dict(
                    sample_id=i,
                    Wc=float(held[0, 0, j]),
                    dWc_ds=float(held[0, 1, j]),
                )
                for j, i in enumerate(held_ids)
            ],
            True,
        ),
    )
    for key in ("M1", "M3"):
        name = "full_" + key.lower() + "_defect"
        value = float(defects[key]["full_relative"][0])
        measurements[name] = (value, value <= gates[name]["threshold"])
    from gw.tangential_recipe import gate_receipt, retained_moment_row_passed

    projected = {
        name: values["original_infinity"]["relative"]
        for name, values in receipt["delivered_signed_moments"].items()
    }
    evaluated = all(value is not None for value in projected.values())
    measurements["retained_subspace_moments"] = (
        {name: [value] for name, value in projected.items()},
        retained_moment_row_passed(projected, gates["retained_subspace_moments"])
        if evaluated
        else None,
    )

    parent_gates = []
    for j, gate in enumerate(receipt["gates"]):
        if gate["name"] in measurements:
            name = gate["name"]
            value, passed = measurements[name]
            parent_gates.append(gate)
            receipt["gates"][j] = gate_receipt(
                name,
                value,
                table=gates,
                passed=None if passed is None else bool(passed),
                reason="delivered signed positive q and conjugated negative partner",
            )
    receipt["gate_operator"] = (
        "delivered signed pair: passivity, held W/dW, full M1/M3, projected M0..M3; other gates on parent"
    )
    receipt["ordered_parent_gates"] = parent_gates
    receipt["delivered_ordered_pair"] = dict(
        minus_q=int(mate),
        passivity={k: np.asarray(v)[0].tolist() for k, v in passive.items()},
        held_ids=list(held_ids),
        held_W_dW_ds=np.asarray(held)[0].tolist(),
        moment_defects=jax.tree.map(lambda a: np.asarray(a)[0].tolist(), defects),
    )
    if not np.isfinite(held).all() or not all(
        np.isfinite(a).all() for a in jax.tree.leaves(defects)
    ):
        raise ValueError(
            f"ordered_optical q={q}: nonfinite held response or moment diagnostic"
        )
