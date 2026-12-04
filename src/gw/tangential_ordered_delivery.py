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


def project_ordered_round(
    model, counts, *, ids, spec, mesh, budget, ledger, column_extent, tolerance, backend
):
    """Project each parent while its carrier is live. Only delivered factors survive the round."""
    from gw.tangential_local import batch_to_face, face_rows
    from gw.tangential_execution import face_eigh, is_face, price_round
    from lxkit import memory

    window = OrderedOpticalWindow(**spec["window"])
    rep = NamedSharding(mesh, P())
    face = model[0] if is_face(model[0]) else batch_to_face(mesh)(model[0])
    width = column_extent(window.target)
    result = []
    for slot, (q, count) in enumerate(zip(ids, counts, strict=True)):
        b = face_rows(mesh, (slot,))(face)
        p = jax.device_put(model[1], rep)[slot : slot + 1]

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
            eigenplan=lambda n: face_eigh(mesh, n, room=memory.room(), backend=backend),
            column_extent=column_extent,
            admit_stage=admit,
            multiplet_tol=tolerance,
            exterior_metric=spec["exterior_metric"],
        )
        if keep != window.target:
            raise ValueError(
                f"ordered_optical q={q}: whole multiplets deliver {keep}, common target {window.target}"
            )
        active = jax.device_put(np.arange(width)[None] < keep, rep)
        child = (face_rows(mesh, (0,), width)(out), squared[:, :width], active)
        result.append((child, record))
        del b, p, out, squared, active, child
    return result


@lru_cache(maxsize=None)
def _pair(mesh):
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())

    def pair(plus, minus):
        b, poles, active = minus
        return ordered_gate_factors(plus, (b.conj(), poles, active))

    return jax.jit(pair, out_shardings=(face, rep, rep))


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
):
    """Apply the original signed passivity, held and full-moment equations to the delivered q/−q."""
    from file_io.tangential_store import RoundReader, read_round_samples
    from gw.tangential_capacity import check_eigh_room
    from gw.tangential_directions import (
        _round_kernels,
        _sample_point,
        infinity_directions,
    )
    from gw.tangential_execution import face_eigh, price_round
    from gw.tangential_local import check_round
    from gw.tangential_gates import passivity_refusal
    from gw.w_isdf import response_coulomb_powers
    from lxkit import memory

    held_ids = tuple(map(int, recipe["held_ids"]))
    nodes = [_sample_point(recipe, i) for i in held_ids]
    kernels = _round_kernels(mesh, "face")

    def load(reader, source, q, fields, **kwargs):
        with reader.phase() as io:
            data, _ = read_round_samples(
                io,
                meta=meta,
                header=source,
                q_ids=[q],
                fields=fields,
                partition_spec=None,
                **kwargs,
            )
        return data

    budget.batch_width = 1
    budget.retained_panels = tuple(a for m in models.values() for a in m)
    with (
        RoundReader(bank["path"], mesh_xy=mesh) as bank_reader,
        RoundReader(moments["path"], mesh_xy=mesh) as moment_reader,
    ):
        for q, mate in enumerate(partners):
            budget.live(())
            positive = models[q]
            partner = models[int(mate)]
            pair_program = _pair(mesh).lower(positive, partner).compile()
            price_round(pair_program, mesh, ledger.price(ledger.entries[-1]))
            signed = pair_program(positive, partner)
            budget.live(signed)
            root, inverse, _ = response_coulomb_powers(
                meta, config, mesh_xy=mesh, bank_io=bank, q_span=(q, q + 1)
            )
            del root
            budget.live((*signed, inverse))
            h = load(bank_reader, header, q, ("Wc", "dWc_ds"), sample_ids=held_ids)
            budget.live((*signed, inverse, *h.values()))
            m = load(moment_reader, moment_header, q, ("M1", "M3"))
            budget.live((*signed, inverse, *h.values(), *m.values()))
            plan = face_eigh(
                mesh, int(meta.n_rmu_padded), room=memory.room(), backend=backend
            )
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
            budget.live((*signed, inverse, *h.values(), *m.values(), qi))
            passive, held, _, defects = check_round(
                positive,
                signed,
                inverse,
                (h["Wc"], h["dWc_ds"]),
                (m["M1"], m["M3"]),
                qi,
                real=1,
                nodes=nodes,
                eta_ry=recipe["eta_ev"] / RYD_TO_EV,
                mesh_xy=mesh,
                eigh_plan=plan,
                ordered=True,
                room=lambda price: check_eigh_room(row, price),
            )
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
            receipt = receipts[q]
            measurements = dict(
                passivity=(
                    {
                        k: np.asarray(v).tolist()
                        for k, v in passive.items()
                        if k != "passivity"
                    },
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
            from gw.tangential_recipe import gate_receipt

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
                        passed=bool(passed),
                        reason="delivered signed positive q and conjugated negative partner",
                    )
            receipt["gate_operator"] = (
                "delivered passivity, held W/dW and full moments; other gates on parent"
            )
            receipt["ordered_parent_gates"] = parent_gates
            receipt["delivered_ordered_pair"] = dict(
                minus_q=int(mate),
                passivity={k: np.asarray(v)[0].tolist() for k, v in passive.items()},
                held_ids=list(held_ids),
                held_W_dW_ds=np.asarray(held)[0].tolist(),
                moment_defects=jax.tree.map(
                    lambda a: np.asarray(a)[0].tolist(), defects
                ),
            )
            if not np.isfinite(held).all() or not all(
                np.isfinite(a).all() for a in jax.tree.leaves(defects)
            ):
                raise ValueError(
                    f"ordered_optical q={q}: nonfinite held response or moment diagnostic"
                )
            del signed, inverse, h, m, qi
