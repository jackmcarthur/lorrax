"""Exercise q-local native delivered-gate orchestration with independent raw frequency and moment arrays."""

from types import SimpleNamespace
from contextlib import nullcontext
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from gw.tangential_ordered_delivery import check_ordered_delivery
from gw.tangential_capacity import _local_eigenplan
from gw.tangential_recipe import (
    shared_real_pole_gates_ordered_v1 as gates,
    ORDERED_GATE_HASH,
)


def test_q_local_signed_held_transport(monkeypatch):
    import file_io.tangential_store as store
    from gw import tangential_execution as execution, w_isdf

    if len(jax.devices()) < 4:
        pytest.skip("the short final round requires four virtual CPU devices")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    face, rep, batch = (
        NamedSharding(mesh, s) for s in (P(None, "x", "y"), P(), P(("x", "y")))
    )
    nq, n, k = 5, 4, 6
    partners = [0, 4, 3, 2, 1]
    z = np.array([0.21 + 0.03j, 0.8 + 0.06j])
    rng = np.random.default_rng(726152)
    b = (rng.normal(size=(nq, n, k)) + 1j * rng.normal(size=(nq, n, k))) * 0.04
    t = np.sort(rng.uniform(1, 4, size=(nq, k)), axis=1)

    def circ(c, w):
        return (c * w) @ c.T.conj()

    raw = {k: [] for k in ("Wc", "dWc_ds", "M0", "M1", "M2", "M3")}
    for i, mate in enumerate(partners):
        a, ta = b[i], t[i]
        c, tc = b[mate].conj(), t[mate]
        raw["Wc"].append(
            [
                circ(a, 1 / (2 * ta * (u - ta))) - circ(c, 1 / (2 * tc * (u + tc)))
                for u in z
            ]
        )
        raw["dWc_ds"].append(
            [
                (
                    -circ(a, 1 / (2 * ta * (u - ta) ** 2))
                    + circ(c, 1 / (2 * tc * (u + tc) ** 2))
                )
                / (2 * u)
                for u in z
            ]
        )
        raw["M0"].append((circ(a, 1 / ta) - circ(c, 1 / tc)) / 4)
        raw["M2"].append((circ(a, ta) - circ(c, tc)) / 4)
        raw["M1"].append((circ(a, 1) + circ(c, 1)) / 4)
        raw["M3"].append((circ(a, ta**2) + circ(c, tc**2)) / 4)

    class Reader:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *err):
            pass

        def phase(self):
            return nullcontext(None)

    def load(reader, *, q_ids, fields, partition_spec, **kw):
        assert partition_spec == P(("x", "y"))
        return {
            k: jax.device_put(np.asarray(raw[k])[q_ids], batch) for k in fields
        }, None

    def powers(*args, q_span, **kw):
        return (
            None,
            jax.device_put(
                np.tile(np.eye(n, dtype=complex), (q_span[1] - q_span[0], 1, 1)), face
            ),
            None,
        )

    prices = []
    monkeypatch.setattr(store, "RoundReader", Reader)
    monkeypatch.setattr(store, "read_round_samples", load)
    monkeypatch.setattr(w_isdf, "response_coulomb_powers", powers)
    monkeypatch.setattr(
        execution,
        "price_round",
        lambda executable, mesh, price, **kw: prices.append(kw["whole"]),
    )
    ledger = SimpleNamespace(entries=[0], price=lambda row: row)
    budget = SimpleNamespace(
        execution="local",
        live=lambda arrays: None,
        plan=lambda *a, **kw: 0,
        eigenplan=lambda side: _local_eigenplan(mesh, side),
    )
    with jax.enable_x64(True):
        models = {
            i: (
                jax.device_put(b[i : i + 1], face),
                jax.device_put(t[i : i + 1] ** 2, rep),
                jax.device_put(np.ones((1, k), bool), rep),
            )
            for i in range(nq)
        }
        receipts = [dict(gates=[]) for i in range(nq)]
        check_ordered_delivery(
            models,
            partners,
            receipts,
            bank=dict(path="samples"),
            moments=dict(path="moments"),
            header={},
            moment_header={},
            meta=SimpleNamespace(n_rmu_padded=n),
            config=None,
            mesh=mesh,
            budget=budget,
            ledger=ledger,
            recipe=dict(
                held_ids=[0, 1],
                distinct_id=[0, 1],
                z_ry=z,
                eta_ev=0.25,
                multiplet_relative_tolerance=1.0e-6,
                infinity_width=2,
                gate_hash=ORDERED_GATE_HASH,
            ),
            gates=gates,
            column_extent=lambda side: 2 * ((side + 1) // 2),
            backend="auto",
        )
    assert len(prices) == 6 and all(prices)
    for i, r in enumerate(receipts):
        rows = r["delivered_signed_moments"]
        assert max(rows[n]["full"]["absolute_fro"] for n in rows) < 1.0e-14
        assert max(rows[n]["original_infinity"]["absolute_fro"] for n in rows) < 1.0e-14
        c = r["delivered_ordered_pair"]
        assert c["minus_q"] == partners[i] and c["passivity"]["passivity"]
        assert np.max(c["held_W_dW_ds"]) < 1.0e-13
        assert all(v["full_relative"] < 1.0e-13 for v in c["moment_defects"].values())
