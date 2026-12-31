"""Consolidated LORRAX test suite: ``tests/unit/test_unit_tangential_tails.py``.

Covers: test_tangential_ordered_held_cpu, test_tangential_ordered_support_cpu, test_tangential_ordered_tail_cpu, test_tangential_tail_cpu, test_tangential_transfer_support_cpu.
"""

# ==========================================================================
# Source: tests/test_tangential_ordered_held_cpu.py
# ==========================================================================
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


# ==========================================================================
# Source: tests/test_tangential_ordered_support_cpu.py
# ==========================================================================
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax
import numpy as np
import pytest

from gw.tangential_ordered_support import bounds, mask_tail, norm_program, supported_count, transition_span


def test_population_condition_and_global_energy_envelope():
    e = np.array([[0., 2., 2.], [0.3, 1., 3.]])
    f = np.array([[1., 0.3, 0.2], [0.8, 0.4, 0.]])
    assert transition_span(e, f) == 3.
    f[1, 2] = 0.21
    with pytest.raises(ValueError, match="nonincreasing"):
        transition_span(e, f)


def test_two_native_whitened_moments_bound_a_signed_transition_realization():
    rng = np.random.default_rng(52)
    t = np.array([0.8, 1.3, 2.0, 2.7, 3.4, 4.1])
    sign = np.array([-1, 1, -1, 1, 1, -1])
    b = (rng.normal(size=(3, 6)) + 1j * rng.normal(size=(3, 6))) / 3
    x0 = (b * sign) @ b.conj().T
    x1 = (b * t) @ b.conj().T
    signed = np.diag(sign) @ (np.diag(t) + b.conj().T @ b)
    roots = np.linalg.eigvals(signed)
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    put = lambda x: jax.device_put(x[None], NamedSharding(mesh, P(None, "x", "y")))
    with jax.enable_x64(True):
        norms = np.asarray(norm_program(mesh)(put(x0), put(x1)))
    np.testing.assert_allclose(norms[0], [min(np.linalg.norm(x), np.linalg.norm(x, np.inf)) for x in (x0, x1)], rtol=1e-13)
    ceiling, = bounds(t.max(), norms)
    assert max(abs(roots.imag)) < 1e-12 and max(abs(roots.real)) < ceiling
    np.testing.assert_allclose(bounds(3., [[0.,0.]]),[3.])


def test_prefix_removal_keeps_complete_equal_frequency_poles_and_safe_inactive_columns():
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    p = np.array([[1., 4., 4., 144., 1.]])
    b = np.arange(10.).reshape(1,2,5)
    initial = np.array([[True, True, True, True, False]])
    with jax.enable_x64(True):
        k = supported_count(p[0], 4, 2.)
        rb, rp, active = mask_tail(mesh)(b, p, initial, k)
    assert k == 3
    np.testing.assert_array_equal(np.asarray(rb)[0,:,:k],b[0,:,:k])
    np.testing.assert_array_equal(np.asarray(rb)[0,:,k:],0.)
    np.testing.assert_array_equal(rp,[[1.,4.,4.,1.,1.]])
    np.testing.assert_array_equal(active,[[True,True,True,False,False]])
    with pytest.raises(ValueError, match='sorted'):
        supported_count([1.,9.,4.],3,2.)


# ==========================================================================
# Source: tests/test_tangential_ordered_tail_cpu.py
# ==========================================================================
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from gw.tangential_capacity import _local_eigenplan
from gw.tangential_ordered_tail import OrderedOpticalWindow, exterior_kernel, project_ordered_branch
from common.units import RYD_TO_EV


def test_occupied_and_empty_physical_bounds_ignore_energy_origin():
    en = np.array([-9.0, -4.0, 1.0, 8.0])
    f = np.array([1.0, 1.0 - 1.1e-5, 0.1, 0.0])
    w = OrderedOpticalWindow.from_bands((-2.0, 3.0), [-11.0, 12.0], en, f, eta_ev=0.25, n_centroids=11)
    shifted = OrderedOpticalWindow.from_bands(
        (9.0, 14.0), [0.0, 23.0], en + 11.0, f, eta_ev=0.25, n_centroids=11
    )
    assert w == shifted
    assert (w.transfer_ev, w.cutoff_ev, w.particle_end_ev, w.hole_end_ev, w.target) == (
        7.0,
        7.5,
        16.0,
        12.0,
        16,
    )
    with pytest.raises(ValueError, match="occupations"):
        OrderedOpticalWindow.from_bands((-2.0, 3.0), [1.0], en, [0.0], eta_ev=0.25, n_centroids=11)


def test_analytic_exterior_includes_conjugation_and_repeated_poles():
    t = np.array([0.72, 1.0, 1.0, 1.6, 6.0])
    x, weight = np.polynomial.legendre.leggauss(220)
    x = 0.9 * x + 1.2
    weight = 0.9 * weight
    exact = 1 / (x[:, None] - t[None, :] + 0.13j)
    with jax.enable_x64(True):
        got = np.asarray(exterior_kernel(t, 0.3, 2.1, 0.13))
    np.testing.assert_allclose(got, exact.conj().T @ (weight[:, None] * exact), rtol=5e-13, atol=5e-13)
    assert np.linalg.eigvalsh(got)[0] > -1e-12


def reference(b, t, low, window, *, paired=False, quadrature_order=240):
    high = t[low:]
    a = b[:, low:] / np.sqrt(2 * high)
    transfer, p, m, h = (
        np.array([window.transfer_ev, window.particle_end_ev, window.hole_end_ev, window.eta_ev])
        / RYD_TO_EV
    )
    raw = a.conj().T @ a
    _, u = np.linalg.eigh(raw / (high[None, :] + high[:, None] - 2 * transfer))
    k = window.n_centroids - low
    hold, rem = u[:, -k:], u[:, :-k]
    # Independent weighted-quadrature expression for the physical exterior Gram.
    x, w = np.polynomial.legendre.leggauss(quadrature_order)
    exterior = np.zeros_like(raw)
    signs = (-1, 1) if paired else (1,)
    for end in [p, m]:
        xx = (end + transfer) / 2 + (end - transfer) * x / 2
        for sign in signs:
            rows = 1 / (xx[:, None] - high[None, :] + 1j * h * sign)
            quadrature = w * (end - transfer) / (8 * np.pi * len(signs))
            exterior += raw * (rows.conj().T @ (quadrature[:, None] * rows))
    e, v = np.linalg.eigh(rem.conj().T @ exterior @ rem)
    n = window.target - window.n_centroids
    sub = np.column_stack([hold, rem @ v[:, -n:]])
    om, rot = np.linalg.eigh(sub.conj().T @ (high[:, None] * sub))
    return np.column_stack([b[:, :low], (a @ sub @ rot) * np.sqrt(2 * om)]), np.r_[t[:low], om]


def branch(b, w, z):
    return (b / (2 * w * (z - w))) @ b.conj().T


@pytest.mark.parametrize("metric", ["retarded", "retarded_advanced"])
def test_distributed_signed_branch_and_partner_preserve_the_physical_poles(metric):
    side = 2 if len(jax.devices()) >= 4 else 1
    mesh = Mesh(np.array(jax.devices()[: side * side]).reshape(side, side), ("x", "y"))
    mat = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())

    def extent(n):
        return side * ((n + side - 1) // side)

    rng = np.random.default_rng(84342)
    w = OrderedOpticalWindow.from_bands(
        (-2.0, 3.0),
        [-11.0, 12.0],
        [-9.0, -4.0, 1.0, 8.0],
        [1.0, 0.99, 0.1, 0.0],
        eta_ev=0.25,
        n_centroids=4,
    )
    models = []
    for phase in [0.0, 0.8]:
        t = np.array([0.2, 0.8, 1.1, 1.35, 1.7, 2.0, 2.3, 2.75, 3.1, 4.0]) * (1 + phase * 0.04)
        b = rng.normal(size=(4, 10)) + 1j * rng.normal(size=(4, 10))
        operations = []
        with jax.enable_x64(True):
            child, p2, k, receipt = project_ordered_branch(
                jax.device_put(b[None], mat),
                jax.device_put((t * t)[None], rep),
                10,
                w,
                mesh=mesh,
                eigenplan=lambda n: _local_eigenplan(mesh, n),
                column_extent=extent,
                admit_stage=lambda exe, res: operations.append((exe.memory_analysis(), len(res))),
                multiplet_tol=1.0e-6,
                exterior_metric=metric,
            )
        cb, ct = np.asarray(child)[0, :, :k], np.sqrt(np.asarray(p2)[0, :k])
        gb, gt = reference(b, t, 1, w, paired=metric == "retarded_advanced")
        assert len(operations) == 4 and (k, receipt["copied_low"]) == (6, 1)
        assert receipt["exterior_metric"] == metric
        np.testing.assert_array_equal(cb[:, :1], b[:, :1])
        np.testing.assert_array_equal(ct[:1], t[:1])
        assert np.all(np.asarray(child)[0, :, k:] == 0)
        np.testing.assert_allclose(ct, gt, rtol=5e-10, atol=1e-10)
        for z in [-0.21 + 0.03j, 0.7 + 0.13j, 2.59 + 0.013j]:
            np.testing.assert_allclose(branch(cb, ct, z), branch(gb, gt, z), rtol=1e-8, atol=2e-9)
        models.append((cb, ct, gb, gt))
    z = 0.79 + 0.05j
    a, t, aa, ta = models[0]
    b, u, bb, tb = models[1]
    ordered = branch(a, t, z) + branch(b, u, -z.conjugate()).conj()
    gold = branch(aa, ta, z) + branch(bb, tb, -z.conjugate()).conj()
    np.testing.assert_allclose(ordered, gold, rtol=1e-8, atol=2e-9)
    assert np.linalg.norm(ordered - (branch(a, t, z) + branch(a, t, -z.conjugate()).conj())) > 0.1
    # Reconstruct the exact input signature of the ordered native gates.
    from gw.tangential_ordered_tail import ordered_gate_factors

    plus = (a[None], t[None] ** 2, np.ones((1, len(t)), dtype=bool))
    minus = (b.conj()[None], u[None] ** 2, np.ones((1, len(u)), dtype=bool))
    with jax.enable_x64(True):
        c, mu, on = (np.asarray(x)[0] for x in ordered_gate_factors(plus, minus))
    assert on.all()
    np.testing.assert_allclose((c / (z * mu - 1)) @ c.conj().T, ordered, rtol=3e-13)
    native_slope = (c * (-mu / (2 * z * (z * mu - 1) ** 2))) @ c.conj().T
    actual_slope = (
        -(a / (2 * t * (z - t) ** 2)) @ a.conj().T + (b.conj() / (2 * u * (z + u) ** 2)) @ b.T
    ) / (2 * z)
    np.testing.assert_allclose(native_slope, actual_slope, rtol=3e-13)
    for order in range(4):
        exact = (a * (t ** (order - 1) / 2)) @ a.conj().T + (-1) ** (order + 1) * (
            b.conj() * (u ** (order - 1) / 2)
        ) @ b.T
        np.testing.assert_allclose((c * mu ** (-order - 1)) @ c.conj().T, exact, rtol=3e-13)


def test_multiplet_cannot_be_split_and_small_parent_passes_through():
    from gw.tangential_ordered_tail import _whole_prefix

    assert _whole_prefix([1.0, 0.9, 0.9, 0.3], 2, tolerance=1e-6, far=4) == 1
    with pytest.raises(ValueError, match="complete Gram multiplet"):
        _whole_prefix([1.0, 1.0, 1.0], 2, tolerance=1e-6, far=4)
    with pytest.raises(ValueError, match="indefinite"):
        _whole_prefix([1.0, -1e-3], 1, tolerance=1e-6, far=2)
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    with jax.enable_x64(True):
        b = jax.device_put(np.ones((1, 3, 4), dtype=complex), NamedSharding(mesh, P(None, "x", "y")))
        p = jax.device_put(np.ones((1, 4)), NamedSharding(mesh, P()))

        def unexpected(*args):
            pytest.fail("Small parent unexpectedly requested a reduction")

        w = OrderedOpticalWindow(0.0, 0.0, 0.0, 0.25, 3)
        out, poles, k, info = project_ordered_branch(
            b,
            p,
            3,
            w,
            mesh=mesh,
            eigenplan=unexpected,
            column_extent=unexpected,
            admit_stage=unexpected,
            multiplet_tol=1e-6,
        )
    assert out is b and poles is p and k == 3 and not info["projected"]


def test_native_fused_round_keeps_only_common_output_and_rebuilds_signed_partner(monkeypatch):
    from dataclasses import asdict
    from types import SimpleNamespace
    from gw import tangential_execution as execution
    from gw.tangential_ordered_delivery import _pair, project_ordered_round
    from lxkit import memory

    side = 2 if len(jax.devices()) >= 4 else 1
    mesh = Mesh(np.array(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    face, rep = NamedSharding(mesh, P(None, 'x', 'y')), NamedSharding(mesh, P())
    window = OrderedOpticalWindow(7, 22, 16, .25, 4)
    t = np.tile([.2, .8, 1.1, 1.35, 1.7, 2., 2.3, 2.75, 3.1, 4.], (2, 1))
    t[1] *= 1.02
    rng = np.random.default_rng(7732)
    b = rng.normal(size=(2, 4, 10)) + 1j*rng.normal(size=(2, 4, 10))
    prices = []
    monkeypatch.setattr(memory, 'room', lambda *_a, **_k: 10**9)
    monkeypatch.setattr(execution, 'price_round', lambda executable, *args: prices.append(executable.memory_analysis()))
    monkeypatch.setattr(execution, 'face_eigh', lambda mesh, n, **kwargs: _local_eigenplan(mesh, n))
    def extent(n):
        return side * ((n + side - 1) // side)
    with jax.enable_x64(True):
        parents = jax.device_put(b, face), jax.device_put(t**2, rep), jax.device_put(np.ones_like(t, bool), rep)
        children = project_ordered_round(parents, [10,10], ids=[0,1], mesh=mesh,
            spec=dict(window=asdict(window), exterior_metric='retarded_advanced'),
            budget=SimpleNamespace(live=lambda a: None), ledger=SimpleNamespace(entries=[0],price=lambda x: x),
            column_extent=extent, tolerance=1.e-6, backend='auto')
        plus, minus = (item[0] for item in children)
        c, inverse, active = _pair(mesh)(plus, minus)
        assert len(prices) == 8 and all(item[1]['delivered_count'] == 6 for item in children)
        assert plus[0].shape == minus[0].shape == (1, 4, 6)
        z = 1.2 + .3j
        model = (np.asarray(c)[0] * np.where(np.asarray(active)[0], 1/(z*np.asarray(inverse)[0]-1),0)) @ np.asarray(c)[0].conj().T
        bp,tp = reference(b[0], t[0], 1, window, paired=True, quadrature_order=512)
        bm,tm = reference(b[1], t[1], 1, window, paired=True, quadrature_order=512)
        expected = branch(bp, tp, z) + branch(bm, tm, -z.conjugate()).conj()
        np.testing.assert_allclose(model, expected, rtol=1.e-11, atol=1.e-11)


def test_q_local_round_with_different_low_counts_matches_complex_exterior_quadrature(monkeypatch):
    from types import SimpleNamespace
    from gw import tangential_execution as execution
    from gw.tangential_ordered_batch import project_local
    from gw.tangential_local import BATCH

    if len(jax.devices()) < 4:
        pytest.skip("requires four virtual CPU devices")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    batch = NamedSharding(mesh, P(BATCH))
    rng = np.random.default_rng(73658)
    b = rng.normal(size=(4, 4, 10)) + 1j*rng.normal(size=(4, 4, 10))
    t = np.tile([.2, .55, 1.1, 1.35, 1.7, 2., 2.3, 2.75, 3.1, 4.], (4, 1))
    t[:, 1] = [.35, .8, .51, .9]
    window = OrderedOpticalWindow(7, 22, 16, .25, 4)
    budget = SimpleNamespace(eigenplan=lambda n: _local_eigenplan(mesh,n),
        live=lambda arrays, *, eigen_sides: None,
        ledger=SimpleNamespace(price=lambda row: row, entries=[0]))
    charges = []
    monkeypatch.setattr(execution, "price_round",
        lambda executable, mesh, beside, whole: charges.append((executable.memory_analysis(),whole)))
    with jax.enable_x64(True):
        model = jax.device_put((b,t**2,np.ones_like(t,bool)),batch)
        result, receipts = project_local(model,[10]*4,range(4),window=window,tolerance=1e-6,
            mesh=mesh,budget=budget,column_extent=lambda n: (n+1)//2*2)
    assert len(charges)==1 and charges[0][1]
    assert all(item.sharding.spec==P(BATCH) for item in result)
    assert [r["copied_low"] for r in receipts]==[2,1,2,1]
    assert all(r["delivered_count"]==6 for r in receipts)
    for k,receipt in enumerate(receipts):
        gold_b,gold_t=reference(b[k],t[k],receipt["copied_low"],window,paired=True,quadrature_order=512)
        cb, w2, active=(np.asarray(a)[k] for a in result)
        assert active.all()
        for z in (.6+.13j,1.72+.1j):
            np.testing.assert_allclose(branch(cb,np.sqrt(w2),z),branch(gold_b,gold_t,z),
                                       atol=2.e-10,rtol=2.e-10)


def test_mixed_small_parents_share_width_with_inert_padding(monkeypatch):
    from dataclasses import asdict
    from types import SimpleNamespace
    from gw.tangential_ordered_delivery import project_ordered_round
    from gw.tangential_ordered_tail import ordered_gate_factors

    mesh=Mesh(np.array(jax.devices()[:1]).reshape(1,1),("x","y"))
    rep=NamedSharding(mesh,P())
    face=NamedSharding(mesh,P(None,"x","y"))
    window=OrderedOpticalWindow(7.,22.,16.,.25,4)
    t=np.array([[.2,.9,1.1,1.8],[.3,1.,1.2,2.]])
    b=np.arange(32).reshape(2,4,4).astype(complex)+1j
    with jax.enable_x64(True):
        v=jax.device_put((t**2,np.ones_like(t,bool)),rep)
        data=(jax.device_put(b,face),*v)
        children=project_ordered_round(data,[3,4],ids=[0,1],mesh=mesh,
            spec=dict(window=asdict(window),exterior_metric="retarded_advanced"),
            budget=SimpleNamespace(),ledger=SimpleNamespace(),column_extent=lambda n: n,
            tolerance=1.e-6,backend="auto")
        for i,((factor,squared,active),rec) in enumerate(children):
            k=[3,4][i]
            assert rec["delivered_count"]==k and not rec["projected"]
            assert factor.shape==(1,4,6)
            np.testing.assert_array_equal(np.asarray(factor)[0,:,:k],b[i,:,:k])
            np.testing.assert_array_equal(np.asarray(factor)[0,:,k:],0.)
            np.testing.assert_array_equal(np.asarray(squared)[0,k:],1.)
            np.testing.assert_array_equal(np.asarray(active)[0],np.arange(6)<k)
        plus,minus=(c[0] for c in children)
        c,mu,on=(np.asarray(a)[0] for a in ordered_gate_factors(plus,(minus[0].conj(),*minus[1:])))
        z=.7+.03j
        got=(c*np.where(on,1/(z*mu-1),0))@c.T.conj()
        gold=branch(b[0,:,:3],t[0,:3],z)+branch(b[1],t[1],-z.conjugate()).conj()
        np.testing.assert_allclose(got,gold,rtol=1.e-13,atol=1.e-13)


# ==========================================================================
# Source: tests/test_tangential_tail_cpu.py
# ==========================================================================
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from distrib_la import eigh_local
from gw.tangential_local import _mm
from gw.tangential_tail import balanced_tail


def test_checked_projection_eigh_accepts_hermitian_and_refuses_invalid_input():
    from distrib_la import checked_local_eigh

    with jax.enable_x64(True):
        h = jnp.array([[[3., 1j], [-1j, 2.]]])
        w, v = checked_local_eigh(h)
        np.testing.assert_allclose(h @ v, v * w[:, None, :], atol=1e-13)
        invalid = h.at[0, 0, 1].set(-1j)
        values, _ = checked_local_eigh(invalid)
        assert np.isnan(np.asarray(values)).all()


def test_negative_projected_frequency_cannot_be_hidden_by_squaring():
    def negative_frequency(matrix):
        values, vectors = eigh_local(matrix)
        return -values, vectors

    with jax.enable_x64(True):
        factor = jnp.diag(jnp.array([1., 2., 3., 4.], dtype=jnp.complex128))[None]
        poles = jnp.array([[4., 9., 16., 25.]])
        _, squared, active, _ = balanced_tail(
            factor, poles, jnp.ones_like(poles, dtype=bool), jnp.array([[0, 4, 2]]),
            1., far=4, kept=2, matmul=_mm, eigens=(eigh_local, negative_frequency))
        assert np.isnan(np.asarray(squared)[np.asarray(active)]).all()


def test_positive_tail_matches_independent_resolvent_and_bounds():
    rng = np.random.default_rng(51)
    w = np.array([[.3, .7, 2., 2.5, 3., 5., 7., 10., 1., 1.],
                  [.5, .8, 2., 3., 1., 1., 1., 1., 1., 1.]])
    mask = np.arange(10) < np.array([[8], [4]])
    b = (rng.normal(size=(2,6,10)) + 1j*rng.normal(size=(2,6,10))) * mask[:,None,:]
    with jax.enable_x64(True):
        new, e2, live, bounds = map(np.asarray, balanced_tail(
            jnp.asarray(b), jnp.asarray(w*w), jnp.asarray(mask), jnp.array([[2,6,3],[2,2,0]]),
            1., far=8, kept=4, matmul=_mm, eigens=(eigh_local, eigh_local)))
    np.testing.assert_array_equal(live.sum(axis=-1), [5,4])
    np.testing.assert_allclose(new[0,:,:2], b[0,:,:2], atol=1.e-13)
    np.testing.assert_allclose(new[1], b[1], atol=1.e-13)
    t = w[0,2:8]
    a = b[0,:,2:8] / np.sqrt(2*t)
    values, vectors = np.linalg.eigh(a.conj().T@a / (t[:,None]+t[None,:]-2))
    v = vectors[:,-3:]
    xt, u = np.linalg.eigh(v.conj().T @ (t[:,None]*v))
    av = a@v@u
    np.testing.assert_allclose(bounds[0],2*values[:3].sum(),rtol=3.e-12)
    np.testing.assert_allclose(np.sqrt(e2[0,2:5]),xt,rtol=2.e-12)
    from_model = new[0,:,2:5] / np.sqrt(2*np.sqrt(e2[0,2:5]))
    for z in (1+1j, -.4+2j, .9+.01j):
        model = (from_model/(z-xt)) @ from_model.conj().T
        np.testing.assert_allclose(model, (av/(z-xt))@av.conj().T, rtol=2.e-12, atol=2.e-12)
        assert np.linalg.norm((a/(z-t))@a.conj().T - model, 2) <= bounds[0]


def test_degenerate_tail_has_no_preferred_partial_spatial_subspace():
    # Four identical poles with mutually orthogonal equal residues. Selecting
    # two from the resulting scalar Gram would depend on the eigensolver gauge.
    with jax.enable_x64(True):
        b = jnp.eye(4, dtype=jnp.complex128)[None]
        p = jnp.full((1,4),4.,dtype=jnp.float64)
        active = jnp.ones((1,4),dtype=bool)
        model = balanced_tail(b, p, active, jnp.array([[0,4,2]]), .5, far=4, kept=2,
                              matmul=_mm, eigens=(eigh_local,eigh_local))
    np.testing.assert_array_equal(model[0],b)
    np.testing.assert_array_equal(model[1],p)
    np.testing.assert_array_equal(model[2],active)
    np.testing.assert_array_equal(model[3],0)


def test_face_and_q_owned_positive_tails_represent_the_same_w():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_tail import _program
    if len(jax.devices()) < 4:
        pytest.skip('requires a four-device mesh')
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ('x','y'))
    rng = np.random.default_rng(203)
    b = rng.normal(size=(4,6,10)) + 1j*rng.normal(size=(4,6,10))
    w = np.broadcast_to(np.arange(1,11)**2, (4,10)).astype(float)
    live = np.ones((4,10), bool)
    counts = np.array([[2,8,4],[3,7,3],[2,8,4],[4,6,2]])
    plans = tuple(_local_eigenplan(mesh,n) for n in (8,4))
    kernels = []
    with jax.enable_x64(True):
        for local in (True, False):
            batch = P(('x','y'))
            vec = NamedSharding(mesh, batch if local else P())
            mat = NamedSharding(mesh, batch if local else P(None,'x','y'))
            args = (jax.device_put(b,mat), *(jax.device_put(x,vec) for x in (w,live,counts)),
                    jax.device_put(.3,NamedSharding(mesh,P())))
            program = _program(mesh,8,4,local,plans,(0,'test'),1.e-6)
            bv, pv, active, bounds = map(np.asarray, program(*args))
            z = 1.1j
            kernels.append((bv * np.where(active, 1/(z*z-pv),0)[:,None,:]) @ bv.conj().swapaxes(-1,-2))
    np.testing.assert_allclose(kernels[0],kernels[1],rtol=1e-10,atol=1e-10)


def test_common_trace_uses_all_q_and_fills_whole_multiplets_in_both_layouts():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_tail import _program, _trace_program, projection_counts

    ndev = 4 if len(jax.devices()) >= 4 else 1
    mesh = Mesh(np.array(jax.devices()[:ndev]).reshape((2, 2) if ndev == 4 else (1, 1)), ('x', 'y'))
    # Four high poles at 2 Ry. Their diagonal Gram is proportional to these
    # weights. The second q must include an entire doublet to meet 0.1%.
    weights = [[1000, .3, .2, .1], [900, 40, 40, .05], [1000, .002, .001, .0001], [0, 0, 0, 0]]
    b = np.zeros((4, 6, 6), dtype=complex)
    b[:, 0, 0] = 1
    b[:, np.arange(1, 5), np.arange(1, 5)] = np.sqrt(weights)
    poles = np.tile([.1, 4., 4., 4., 4., 1.], (4, 1))
    totals = np.array([5, 5, 5, 1])
    active = np.arange(6)[None, :] < totals[:, None]
    low = np.ones(4, dtype=int)
    high = totals - low
    plans = tuple(_local_eigenplan(mesh, k) for k in (4, 4))
    with jax.enable_x64(True):
        for local in (True, False):
            batch = P(('x', 'y'))
            vec = NamedSharding(mesh, batch if local else P())
            mat = NamedSharding(mesh, batch if local else P(None, 'x', 'y'))
            ports, energy = jax.device_put(b, mat), jax.device_put(poles, vec)
            limit = jax.device_put(.5, NamedSharding(mesh, P()))
            choose = _trace_program(mesh, 4, local, plans[0], (0, 'test'), 1.e-6, .001)
            minima = np.asarray(choose(ports, energy, jax.device_put(np.stack((low, high, high), axis=1), vec), limit))
            np.testing.assert_array_equal(minima, [2, 4, 2, 1])
            counts = projection_counts(totals, low, minima.max())
            project = _program(mesh, 4, 4, local, plans, (0, 'test'), 1.e-6)
            _, _, live, _ = project(ports, energy, jax.device_put(active, vec), jax.device_put(counts, vec), limit)
            np.testing.assert_array_equal(np.asarray(live).sum(axis=1), [4, 4, 4, 1])


def test_trace_rank_preserves_null_and_indivisible_far_spectra():
    from gw.tangential_tail import _trace_rank

    with jax.enable_x64(True):
        factor = jnp.stack([jnp.diag(jnp.array([1., 0., 0., 0.])), jnp.eye(4)]).astype(jnp.complex128)
        poles = jnp.tile(jnp.array([.1, 4., 4., 4.]), (2, 1))
        counts = jnp.tile(jnp.array([1, 3, 3]), (2, 1))
        width = _trace_rank(factor, poles, counts, .5, far=4, matmul=_mm,
                            eigen=eigh_local, matrix_sharding=None, multiplet_tol=1.e-6, trace_fraction=.001)
        np.testing.assert_array_equal(width, [4, 4])


def test_delivered_held_reciprocity_compares_w_and_derivative_in_both_layouts():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_tail import _reciprocity_program

    ndev = 4 if len(jax.devices()) >= 4 else 1
    mesh = Mesh(np.array(jax.devices()[:ndev]).reshape((2, 2) if ndev == 4 else (1, 1)), ('x', 'y'))
    b = np.tile(np.eye(4, dtype=complex), (4, 1, 1))
    b[1, 0, 1] = .5j
    p = np.tile([.4, 1., 2., 3.], (4, 1))
    z = np.array([2+.2j, 1j])
    expected = np.empty((4, 2, 2))
    for i, node in enumerate(z):
        w = 1 / (node**2-p)
        for j, coeff in enumerate((w, -w*w)):
            val = (b*coeff[:, None, :]) @ b.conj().swapaxes(1, 2)
            expected[:, i, j] = np.linalg.norm(val-val.swapaxes(1,2),axis=(1,2)) / np.linalg.norm(val,axis=(1,2))
    with jax.enable_x64(True):
        for local in (True, False):
            mat = NamedSharding(mesh, P(('x','y')) if local else P(None,'x','y'))
            vec = NamedSharding(mesh, P(('x','y')) if local else P())
            got = _reciprocity_program(mesh,local)(jax.device_put(b,mat),jax.device_put(p,vec),
                jax.device_put(np.ones_like(p,bool),vec),jax.device_put(z,NamedSharding(mesh,P())))
            np.testing.assert_allclose(got,expected,atol=1.e-13)
    assert expected[1].min() > 1.e-3


def test_trim_gauge_requires_full_physical_q_and_every_source_field():
    from gw.tangential_tail import trim_gauge
    full = [0, 1, 21, 129]  # Gamma, (0,0,1/6), (0,1/2,1/2), (1/2,1/2,1/2)
    samples = [0, 1, 2]
    rows = [dict(q_parent=q, q_full=f, sample=j, Wc=2.e-13, dWc_ds=6.e-12)
            for q, f in enumerate(full) for j in samples]
    # An accidentally symmetric generic q; a TRIM with a non-real input gauge;
    # and a complete self-negative boundary q with moderately conditioned slopes.
    rows[0]['Wc'] = .1
    roots = {str(q): 1.e-14 for q in range(4)}
    gauges = trim_gauge(full, (6, 6, 6), samples, rows[:-1], roots, 1.e-8)
    assert 1 not in gauges
    assert [gauges[q]['applied'] for q in (0, 2, 3)] == [False, True, False]
    roots['2'] = .01
    assert not trim_gauge(full, (6, 6, 6), samples, rows, roots, 1.e-8)[2]['applied']


def test_positive_trim_factors_equal_operator_average_and_leave_generic_q_complex():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_tail import _real_trim_program
    ndev = 4 if len(jax.devices()) >= 4 else 1
    mesh = Mesh(np.array(jax.devices()[:ndev]).reshape((2, 2) if ndev == 4 else (1, 1)), ('x','y'))
    rng = np.random.default_rng(252)
    original = rng.normal(size=(4, 6, 4)) + 1j*rng.normal(size=(4, 6, 4))
    energy = np.tile([.04, .08, .08, .5], (4, 1))
    active = np.ones((4, 4), bool)
    active[1, -1] = False
    flags = np.array([True, False, True, False])
    def values(b, p, on, z, derivative):
        c = np.where(on, 1/(z*z-p), 0)
        if derivative:
            c = -c**2
        return (b*c[:, None, :]) @ b.conj().swapaxes(-2, -1)
    with jax.enable_x64(True):
        for local in (True, False):
            vec = NamedSharding(mesh, P(('x','y')) if local else P())
            mat = vec if local else NamedSharding(mesh, P(None, 'x', 'y'))
            args = (jax.device_put(original, mat), *(jax.device_put(a, vec) for a in (energy, active, flags)))
            b, p, on = map(np.asarray, _real_trim_program(mesh, local, 8)(*args))
            np.testing.assert_array_equal(on.sum(axis=1), active.sum(axis=1)*np.where(flags, 2, 1))
            np.testing.assert_array_equal(b[0].imag, 0.)
            np.testing.assert_array_equal(b[3, :, :4], original[3])
            assert np.all(p[on] > 0)
            for z in (.18j, .27+.06j):
                for derivative in (True, False):
                    raw = values(original, energy, active, z, derivative)
                    wanted = np.where(flags[:, None, None], (raw+raw.swapaxes(-2, -1))/2, raw)
                    np.testing.assert_allclose(values(b, p, on, z, derivative), wanted, rtol=2.e-14, atol=3.e-13)


def test_common_width_can_keep_only_a_verified_parent():
    from gw.tangential_tail import minimum_optical_widths, projection_counts
    parents = np.array([7, 9, 4, 3])
    # The real-factor trial at the first q needs 12 columns including 10 copied.
    # The third original fails its held symmetry test and needs the real model.
    required = minimum_optical_widths(parents, [12, 3, 6, 3], [True, True, False, True])
    np.testing.assert_array_equal(required, [7, 3, 6, 3])
    cap = required.max()
    keep_parent = (parents <= cap) & np.array([True, True, False, True])
    np.testing.assert_array_equal(keep_parent, [True, False, False, True])
    # In a shared batch both accepted parents pass through unchanged. The third
    # enters with eight real factors and retains its held-symmetry requirement.
    chosen = projection_counts(np.array([7, 9, 8, 3]), np.array([5, 1, 2, 1]), cap)
    np.testing.assert_array_equal(chosen[:, 2], [0, 6, 5, 0])


def test_equal_optical_and_exterior_charge_basis_matches_continuous_quadrature():
    from scipy.integrate import quad_vec
    from gw.tangential_tail import _trace_rank
    rng = np.random.default_rng(12)
    omega = np.linspace(1.45, 7.1, 9)
    limit, eta = 1., .23
    ends = (4.8, 10.2)
    a = rng.normal(size=(8, 9)) + 1j * rng.normal(size=(8, 9))
    residues = a * np.sqrt(2 * omega)
    raw = a.conj().T @ a
    optical = raw / (omega[:, None] + omega[None, :] - 2 * limit)
    def driven(x):
        h = 1 / (x - omega + 1j * eta)
        return np.outer(h, h.conj()).real * (eta**2 / ((x-limit)**2 + eta**2))
    exterior = raw * sum(quad_vec(driven, limit, end, epsabs=1e-11)[0] for end in ends)
    optical /= np.trace(optical).real
    exterior /= np.trace(exterior).real
    values, v = np.linalg.eigh((optical+exterior)*.5)
    v = v[:, ::-1]
    leaves = lambda g: 1.-(np.diag(v.conj().T @ g @ v).real.cumsum())
    required = int(1+np.flatnonzero(np.maximum(leaves(optical), leaves(exterior)) <= .15)[0])
    with jax.enable_x64(True):
        factors = jnp.asarray(residues[None])
        squared = jnp.asarray(omega[None]**2)
        counts = jnp.array([[0, len(omega), required]])
        args = dict(far=len(omega), matmul=_mm, matrix_sharding=None, multiplet_tol=1e-6, exterior=(*ends,eta))
        rank = _trace_rank(factors,squared,counts,limit,trace_fraction=.15,eigen=eigh_local,**args)
        assert int(rank[0])==required
        b, p, active, bound = map(np.asarray, balanced_tail(factors,squared,jnp.ones_like(squared,bool),counts,
                                  limit,kept=required,eigens=(eigh_local,eigh_local),**args))
    V=v[:,:required]
    reduced=V.conj().T @ (omega[:,None]*V)
    f=b[0,:,active[0]].T/np.sqrt(2*np.sqrt(p[0,active[0]]))
    for z in (.5+.23j, 4+.23j, 9+.23j):
        old=(a@V)@np.linalg.solve(z*np.eye(required)-reduced,(a@V).conj().T)
        new=(f/(z-np.sqrt(p[0,active[0]])))@f.conj().T
        np.testing.assert_allclose(new,old,rtol=2e-11,atol=4e-11)
        if z.real<=limit:
            assert np.linalg.norm(new-(a/(z-omega))@a.conj().T,2)<=bound[0]


# ==========================================================================
# Source: tests/test_tangential_transfer_support_cpu.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest

from common.units import RYD_TO_EV
from gw.efermi import OCCUPATION_WEIGHT_FLOOR
from gw.mpa.sigma import _branches
from gw.tangential_recipe import bind_tangential_census, resolve_tangential_recipe


def resolve(monkeypatch, levels, occupations, *, reads=(-100., 50.), sigma_bands=4,
            override="", tier="compact", state=True, eta=.25, session=None,
            required_reads=None, sys_dim=3, window=(-2.5, 2.5), trs_allowed=True):
    from common import gpu_utils
    from lxkit import memory

    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 10**9)
    monkeypatch.setattr(memory, "room", lambda **kw: 10**9)
    monkeypatch.setattr(memory, "set_nmu", lambda n: None)
    levels = np.atleast_2d(levels) / RYD_TO_EV
    f = np.atleast_2d(np.asarray(occupations, dtype=float))
    slices = SimpleNamespace(b4_logical=levels.shape[1], b0=0, val=slice(0, 2),
                             cond_all_logical=slice(2, None), cond=slice(2, None),
                             sigma_sum=slice(0, sigma_bands), sigma=slice(0, levels.shape[1]))
    occ = SimpleNamespace(f_kn=f, mu_ry=0.0, smearing_family="fixed") if state else None
    # A stale WFN occupation tests the metallic state's precedence.
    wfns = SimpleNamespace(slices=slices, enk=levels, occ=np.ones_like(f) if state else f)
    meta = SimpleNamespace(nk_tot=1, nspinor=1, nspin=1, n_rmu=8, cell_volume=100.)
    bind_tangential_census(wfns, meta, occupation_state=occ, trs_allowed=trs_allowed,
                           state_capacity=2., kweights=[1.])
    config = SimpleNamespace(bispinor=False, sys_dim=sys_dim, sigma=SimpleNamespace(
        w_model="tangential", w_accuracy=tier, regularization_ev=eta, w_support_sites_ev=override, w_qp_window_ev=window))
    recipe = resolve_tangential_recipe(config, wfns, meta, mesh_xy=SimpleNamespace(shape={"x":1,"y":1}),
        print_fn=lambda *a: None, support_reads_ev=reads, occupation_state=occ,
        support_session=session, required_reads_ev=required_reads)

    # Compare the line metadata to the executive's literal masks. Each read
    # can couple to every live intermediate level in the full-k Sigma sum.
    if tier not in ('compact', 'compact_narrow'):
        return recipe
    center = meta.tangential_census["mu_ry"]
    physical = np.asarray(reads if required_reads is None else required_reads)
    branches = _branches(wfns, physical/RYD_TO_EV-center, center, occupation_state=occ)
    expected = {}
    for branch in branches:
        allowed = levels[:, slices.sigma_sum][np.asarray(branch.base_mask_A)]
        signed = (physical[:, None] - allowed * RYD_TO_EV) if allowed.size else np.array([0.])
        values = signed if branch.space == "cond" else -signed
        expected[branch.space] = max(float(np.max(values)), 0.0)
    cov = recipe["transfer_coverage"]
    assert cov["empty_max_ev"] == pytest.approx(expected["cond"])
    assert cov["occupied_max_ev"] == pytest.approx(expected["val"])
    return recipe


@pytest.mark.parametrize("eta", [.25, .05])
def test_equal_fermi_level_both_branches_and_override(monkeypatch, eta):
    levels = [-72., 0., 0., 37., 250.]
    f = [1., .5, .5, 0., .9]  # band five is in chi, outside the Sigma sum
    automatic = resolve(monkeypatch, levels, f, eta=eta)
    cov = automatic["transfer_coverage"]
    assert cov == pytest.approx(dict(empty_max_ev=50., occupied_max_ev=100.,
                                 max_ev=100., line_top_ev=100., beyond_line_ev=0.))
    assert automatic["unique_evaluations"] <= 40
    fixed = resolve(monkeypatch, levels, f, override="2,15,28 | 1,5", eta=eta)
    assert fixed["transfer_coverage"]["beyond_line_ev"] == pytest.approx(72.)
    assert fixed["line_ev"].tolist() == [2., 15., 28.]
    assert fixed["recipe_hash"] != automatic["recipe_hash"]
    narrower = resolve(monkeypatch, levels, f, reads=(-60., 50.), eta=eta)
    assert narrower["recipe_hash"] != automatic["recipe_hash"]


@pytest.mark.parametrize(("f", "expected"), [
    ([.99, 1., 1., -.02], (122., 137.)),  # a hole below mu and a signed MP tail above
    ([1., 1., 1., 0.], (13., 100.)),     # fully occupied Fermi levels have no particle branch
    ([1., 0., 0., 0.], (50., 28.)),     # empty Fermi levels have no hole branch
    ([1., .5, .5, .5*OCCUPATION_WEIGHT_FLOOR], (50., 100.)),
])
def test_exact_causal_branch_membership(monkeypatch, f, expected):
    rec = resolve(monkeypatch, [-72., 0., 0., 37., -2.], [*f, 1.])
    c = rec["transfer_coverage"]
    np.testing.assert_allclose([c["empty_max_ev"],c["occupied_max_ev"]], expected)
    assert c["beyond_line_ev"] == 0.0


def test_classify_before_rounding_and_preserve_exact_edge(monkeypatch):
    rec = resolve(monkeypatch, [-72., -.003, .003, 37.], [1., 1., 1., 0.])
    cov = rec["transfer_coverage"]
    assert cov["empty_max_ev"] == pytest.approx(13.)
    assert cov["occupied_max_ev"] == pytest.approx(100.003)
    assert cov["line_top_ev"] == pytest.approx(100.003)


def test_inverted_step_insulator_uses_the_executors_boolean_mask(monkeypatch):
    # The fixed-occupation step uses >0.5 rather than a fractional weight.
    rec = resolve(monkeypatch, [-72., -.2, .2, 37.], [1., .4, .6, 0.],
                  state=False)
    cov = rec["transfer_coverage"]
    assert cov["empty_max_ev"] == pytest.approx(50.2)
    assert cov["occupied_max_ev"] == pytest.approx(100.2)
    assert cov["beyond_line_ev"] == 0.


def test_held_sc_endpoint_change_is_recorded():
    from gw.tangential_recipe import _held_line_sites

    session = dict(epoch=1, line_count=3, line_ev=(2.6, 5., 10.))
    receipt = dict(status="hit")
    sites, _ = _held_line_sites(lambda n: np.array([2.6, 5.001, 10.002]),
                                3, dict(reach_ev=10.002), receipt, session,
                                minimum_top_ev=10.001)
    np.testing.assert_array_equal(sites, [2.6, 5., 10.001])
    assert tuple(sites) == session["line_ev"]
    assert receipt["epoch"] == session["epoch"] == 2
    assert receipt["status"] == "expanded"


def test_physical_support_inside_existing_row_preserves_all_sites(monkeypatch):
    levels = [-72., -1., 2., 37.]
    options = dict(reads=(-10.,12.), required_reads=(-6.,8.))
    base = resolve(monkeypatch, levels, [1.,1.,0.,0.], **options)
    metal = resolve(monkeypatch, levels, [1.,.9,.1,0.], **options)
    np.testing.assert_array_equal(metal['z_ry'], base['z_ry'])
    assert metal['transfer_design']['placement'] == 'equilibrium'
    assert metal['transfer_coverage']['max_ev'] == pytest.approx(9.)
    assert metal['transfer_design']['padded_empty_max_ev'] == pytest.approx(13.)
    assert metal['transfer_design']['equilibrium_top_ev'] == pytest.approx(10.)


def test_requested_sigma_grid_can_reach_beyond_padded_band_reads(monkeypatch):
    from gw.qp_support import required_transfer_reads_ev
    sigma = SimpleNamespace(omega_step_ev=.25,omega_min_ev=-100.,omega_max_ev=50.)
    limits = required_transfer_reads_ev(sigma, [[-3., 5.]], [[True, True]])
    np.testing.assert_array_equal(limits, [-100., 50.])
    rec = resolve(monkeypatch, [-72., 0., 0., 37.], [1., .5, .5, 0.],
                  reads=(-8., 10.), required_reads=limits)
    assert rec['transfer_coverage']['line_top_ev'] == pytest.approx(100.)
    assert rec['transfer_design']['placement'] == 'extended'


def test_compact_hermite_sites_bounds_overrides_and_restart_identity(monkeypatch):
    levels, occ = [-72., -1., 2., 37.], [1., 1., 0., 0.]
    options = dict(reads=(-10., 12.), required_reads=(-6., 8.))
    native = resolve(monkeypatch, levels, occ, tier="production", **options)
    compact = resolve(monkeypatch, levels, occ, tier='compact', **options)
    trial, line = native['line_ev'], compact['line_ev']
    rule = compact['line_count_rule']
    np.testing.assert_array_equal(trial[rule['indices']], line)
    np.testing.assert_array_equal(line[[0, -1]], trial[[0, -1]])
    np.testing.assert_array_equal(compact['imaginary_ev'], native['imaginary_ev'])
    assert .75 * len(trial) <= len(line) < len(trial) and compact['density_gram']
    assert compact['reciprocal_gram'] == 'measured-phase-charge-v1'
    assert compact['response_time_rule'] == 'shared-packet-projection-v4'
    assert compact['recipe_version'].endswith('+phase-ports')
    z, zj = trial + 1j*compact['height_ev'], line + 1j*compact['height_ev']
    factors = (z[:, None] - zj) / (z[:, None] - zj.conj())
    residual = np.max(np.abs(np.prod(factors, axis=1))**2)
    assert rule['omitted_kernel_error'] == pytest.approx(residual, abs=1.e-18, rel=1.e-12)
    assert residual <= 1.e-3 and compact['pole_budget'] == 6
    explicit = '2.6,9.5,18|1,8,19'
    native_fixed = resolve(monkeypatch, levels, occ, tier="production", override=explicit, **options)
    compact_fixed = resolve(monkeypatch, levels, occ, tier='compact', override=explicit, **options)
    np.testing.assert_array_equal(compact_fixed['z_ry'], native_fixed['z_ry'])
    assert compact_fixed['recipe_hash'] != native_fixed['recipe_hash']


def test_narrow_midpoint_sites_and_explicit_height(monkeypatch):
    levels, occupations = [-8., -.6, .4, 24.], [1, 1, 0, 0]
    options = dict(eta=.05, reads=(-10., 11.), state=False)
    native = resolve(monkeypatch, levels, occupations, tier='production', **options)
    narrow = resolve(monkeypatch, levels, occupations, tier='compact_narrow', **options)
    line = narrow['line_ev']
    np.testing.assert_array_equal(line[[0, -1]], native['line_ev'][[0, -1]])
    np.testing.assert_array_equal(narrow['imaginary_ev'], native['imaginary_ev'][[0, -1]])
    assert len(line) == int(np.ceil(.75 * len(native['line_ev'])))
    midpoint = np.sqrt(.05**2 + np.mean(np.diff(line)**2) / 4)
    h = np.sqrt(midpoint * native['height_ev'])
    reach = narrow['transfer_coverage']['max_ev']
    for z in narrow['z_ry'] * RYD_TO_EV:
        if z.real > 0:
            assert z.imag == pytest.approx(np.hypot(h, max(0., z.real - reach)))
    assert narrow['pole_budget'] == 6 and narrow['reciprocal_gram'] == 'measured-phase-charge-v1'
    interior = set(narrow['fit_ids'])
    assert not interior.intersection(narrow['held_ids'])
    # The support-list height is authoritative even outside the physical transfers.
    explicit = '2,6,17|1,2,5|.65'
    c = resolve(monkeypatch, levels, occupations, tier='compact', override=explicit, **options)
    n = resolve(monkeypatch, levels, occupations, tier='compact_narrow', override=explicit, **options)
    np.testing.assert_array_equal(n['z_ry'], c['z_ry'])
    assert n['recipe_hash'] != c['recipe_hash']


def test_compact_wide_transfer_uses_physical_heights_and_covers_omitted_sites(monkeypatch):
    opts = dict(reads=(-101., 50.), required_reads=(-100., 48.))
    energies, occ = [-104., -2., 5., 57.], [1., 1., 0., 0.]
    base = resolve(monkeypatch, energies, occ, tier="production", **opts)
    compact = resolve(monkeypatch, energies, occ, tier='compact', **opts)
    assert compact['line_height_slope'] == 1/48 and compact['density_gram']
    n = len(compact['line_ev'])
    trial = base['line_ev']
    line = trial[compact['line_count_rule']['indices']]
    assert n >= .875 * len(trial) and n < len(trial)
    def nodes(x):
        return x + 1j*np.hypot(compact['height_ev'], x/48.)
    np.testing.assert_allclose(compact['z_ry'][:n]*RYD_TO_EV, nodes(line), rtol=3.e-8)
    z, sampled = nodes(trial), nodes(line)
    residual = np.max(np.prod(abs((z[:,None]-sampled)/(z[:,None]-sampled.conj()))**2,axis=1))
    assert residual <= compact['line_count_rule']['omitted_kernel_error']+1.e-14

    # The retained line governs both the slope and rank throughout an SC update.
    session = {'reference_complete': True}
    ref = resolve(monkeypatch, energies, occ, tier='compact', session=session, **opts)
    shrunk = resolve(monkeypatch, energies, occ, tier='compact', session=session,
                     reads=(-8., 10.), required_reads=(-5., 7.))
    assert shrunk['line_count_rule']['strip'] < shrunk['line_count_rule']['cap']
    assert shrunk['line_height_slope'] == ref['line_height_slope']
    assert shrunk['pole_budget'] == ref['pole_budget']


@pytest.mark.parametrize(("tier", "line_top"), [("production", 28.), ("relaxed", 100.)])
def test_native_r5_identity_and_fermi_step_endpoint(monkeypatch, tier, line_top):
    # On the same deck compact covers the partially occupied Fermi level up to 100 eV.
    native = resolve(monkeypatch, [-72., 0., 0., 37.], [1., .5, .5, 0.], tier=tier)
    assert native["recipe_version"] == "shared_real_pole_v1_r5"
    assert native["recipe_hash"] == "87d2086785bf0dd8ff98518d3af0dd76004a2fd6ec5016c838a439056ea2cc9f"
    assert native["line_ev"][-1] == pytest.approx(line_top)


def test_fine_takes_spacing_and_height_of_the_line_from_the_broadening(monkeypatch):
    """Wider search space, a line from :func:`resolved_line`, and a restart identity that contains it."""
    from gw.tangential_recipe import resolved_line
    levels, f = [-5., -1., 1., 37.], [1., 1., 0., 0.]
    ref, fine, half = (resolve(monkeypatch, levels, f, tier=t, eta=eta, reads=(-8., 6.)) for t, eta in (
        ("production", .25), ("fine", .25), ("fine", .125)))
    n = ref["n"]
    assert (ref["imaginary_width"], fine["imaginary_width"]) == (-(-n // 4), -(-n // 2))
    assert (ref["pole_budget"], fine["pole_budget"]) == (n, 3 * n)
    assert (ref["bank_rule_tolerance"], fine["bank_rule_tolerance"]) == (1e-8, 1e-10)      # sites this close share more digits
    assert fine["imaginary_direction_floor"] == pytest.approx(1e-6)
    assert ref["imaginary_direction_floor"] is None
    np.testing.assert_array_equal(fine["imaginary_ev"], ref["imaginary_ev"])
    spacing, height = 4.0 * np.pi * .25 / np.log(25.0), .25 * np.log(1e8) / np.log(25.0)
    np.testing.assert_allclose(np.diff(fine["line_ev"]), spacing)
    assert fine["line_ev"][0] == pytest.approx(spacing / 2) and fine["height_ev"] == pytest.approx(height)
    z = np.asarray(fine["z_ry"])[:len(fine["line_ev"])] * RYD_TO_EV
    np.testing.assert_allclose(z.imag, height)
    # Half the broadening: twice as many sites at half the height.
    assert len(half["line_ev"]) in (2 * len(fine["line_ev"]), 2 * len(fine["line_ev"]) - 1)
    assert half["height_ev"] == pytest.approx(height / 2)
    assert len({r["recipe_hash"] for r in (ref, fine, half)}) == 3 and fine["recipe_version"] == ref["recipe_version"] + "+fine"
    sites, _, rule = resolved_line(60.0, .25, .04, 1e-8, 18)            # more than 18 sites: the spacing grows with the energy
    assert len(sites) == 18 and sites[-1] == pytest.approx(60.0) and np.all(np.diff(sites, 2) > 0.0)
    assert sites[1] - sites[0] == pytest.approx(rule["spacing_ev"], rel=.1)
    # There the height follows the spacing.
    far = resolve(monkeypatch, levels, f, tier="fine", reads=(-60., 6.))
    x, z = np.asarray(far["line_ev"]), np.asarray(far["z_ry"])[:18] * RYD_TO_EV
    assert len(x) == 18 and x[-1] == pytest.approx(60.0)
    np.testing.assert_allclose(z.real, x)
    np.testing.assert_allclose(z.imag[1:-1] / height, np.gradient(x)[1:-1] / spacing, rtol=.01)


def test_fine_keeps_its_sites_between_self_consistent_maps(monkeypatch):
    """The sites are multiples of one spacing: a wider range of reads appends sites, a narrower one keeps them all."""
    session, sites = {}, []
    for reads in ((-8., 6.), (-8., 6.), (-4., 3.), (-12., 6.)):
        sites.append(np.asarray(resolve(monkeypatch, [-5., -1., 1., 37.], [1., 1., 0., 0.], tier="fine", reads=reads,
                                        session=session)["line_ev"]))
    np.testing.assert_array_equal(sites[1], sites[0])
    np.testing.assert_array_equal(sites[2], sites[0])
    assert len(sites[3]) > len(sites[0])
    np.testing.assert_allclose(sites[3][:len(sites[0])], sites[0])


@pytest.mark.parametrize("eta", [.1, .25, .5])
def test_error_of_a_resonance_follows_the_time_window_of_the_line(eta):
    """Galerkin model of a dense spectrum: the error is about ``2 exp(-2 eta T)``, whatever sets the window ``T``."""
    from gw.tangential_recipe import resolved_line
    omega = np.linspace(0.0, 40.0, 6001)
    weight = np.full(omega.size, omega[1] - omega[0])

    def error(sites, height, keep):
        x = np.sqrt(weight)[:, None] / (np.r_[sites + 1j * height, sites - 1j * height][None] - omega[:, None])
        x = x / np.linalg.norm(x, axis=0)
        g, u = np.linalg.eigh(x.conj().T @ x)
        z = x @ (u[:, g > keep * g[-1]] / np.sqrt(g[g > keep * g[-1]]))
        theta, y = np.linalg.eigh(z.conj().T @ (omega[:, None] * z))
        b = np.abs(np.sqrt(weight) @ (z @ y)) ** 2
        read = np.linspace(8.0, 12.0, 41) + 1j * eta
        exact = np.array([np.sum(weight / (r - omega)) for r in read])
        return np.abs(np.array([np.sum(b / (r - theta)) for r in read]) - exact).mean() / np.pi

    sites, height, rule = resolved_line(20.0, eta, .04, 1e-8, 1000)
    good = error(sites, height, 1e-8)
    assert .04 < good < 4.0 * .04
    # Four times the sites at the same height, or the same sites at half the height, change little; both together do.
    many = np.arange(.125, 20.0 / rule["spacing_ev"], .25) * rule["spacing_ev"]
    assert error(many, height, 1e-8) > .5 * good and error(sites, height / 2, 1e-8) > .5 * good
    better, lower, _ = resolved_line(20.0, eta, .04**2, 1e-8, 1000)
    assert .04**2 < error(better, lower, 1e-8) < 4.0 * .04**2


def test_large_explicit_window_keeps_the_core_count_budget_and_the_outer_endpoint(monkeypatch):
    from gw import tangential_recipe
    options = dict(reads=(-14., 20.), required_reads=(-100., 50.))
    fitted = resolve(monkeypatch, [-78., -1., 1., 76.], [1., 1., 0., 0.], tier='compact', **options)
    rule = fitted['line_count_rule']
    assert rule['native_line_count'] < rule['original_count']
    # Sharp separated resonances can require more sites than the nominal budget.
    assert rule['nominal_budget'] < rule['native_line_count']
    assert rule['nominal_budget'] < rule['count'] < rule['original_count']
    assert fitted['line_ev'][-1] >= fitted['transfer_coverage']['max_ev']
    assert rule['omitted_kernel_error'] <= 1.e-3
    assert fitted['response_time_rule'] == tangential_recipe.SHARED_LINE_TIME_RULE
    monkeypatch.setattr(tangential_recipe, 'SHARED_LINE_TIME_RULE', 'shared-packet-projection-v4')
    previous = resolve(monkeypatch, [-78., -1., 1., 76.], [1., 1., 0., 0.], tier='compact', **options)
    np.testing.assert_array_equal(fitted['z_ry'], previous['z_ry'])
    assert fitted['recipe_hash'] != previous['recipe_hash']



def test_optical_window_and_parent_have_distinct_restart_identities(monkeypatch):
    from gw.gw_config import parse_w_qp_window_ev
    from gw.qp_support import screening_transfer_reads_ev

    assert parse_w_qp_window_ev("") == (-2.5, 2.5)
    cfg = SimpleNamespace(w_accuracy="optical", w_qp_window_ev=parse_w_qp_window_ev("-8:3"))
    np.testing.assert_allclose(screening_transfer_reads_ev(cfg, [-30, 40], [True, True], 12.), [4., 15.])
    for invalid in ("0", "3:2", "nan:1", "0:inf"):
        with pytest.raises(ValueError, match="sigma_w_qp_window_ev"):
            parse_w_qp_window_ev(invalid)

    # A partially occupied -6 eV state can participate on the empty branch.
    # The declared high read is +3 eV, so near poles must be copied through 9+2eta.
    args = (monkeypatch, [-10., -6., 1., 15.], [1., .95, 0., 0.])
    options = dict(tier="optical", reads=(-20., 19.), required_reads=(-8., 3.), window=(-8., 3.))
    bulk = resolve(*args, **options)
    slab = resolve(*args, **options, sys_dim=2)
    for result, parent in ((bulk, "compact"), (slab, "production")):
        tail = result["tail_compression"]
        assert tail["parent_accuracy"] == parent
        assert tail["policy"] == "common_trace" and tail["trace_fraction"] == .001
        assert tail["projection"] == "positive-joint-charge-v1"
        assert tail["charge_criterion"] == "equal-optical-exterior-v1"
        np.testing.assert_allclose(tail["exterior_trace_endpoints_ev"], [21., 4.])
        assert "target" not in tail
        assert tail["transfer_ev"] == pytest.approx(9.)
        assert tail["cutoff_ev"] == pytest.approx(9.5)
        assert result["recipe_hash"] != tail["parent_recipe_hash"]
    assert bulk["recipe_hash"] != slab["recipe_hash"]


def test_ordered_optical_preserves_compact_acquisition_and_binds_two_transfer_windows(monkeypatch):
    from gw.tangential_ordered_delivery import ordered_partners
    levels = [-12., -2., 1., 9.]
    occ = [1., .99, .01, 0.]
    kw = dict(required_reads=(-12., 9.), reads=(-15., 12.), sigma_bands=3, trs_allowed=False)
    original = resolve(monkeypatch, levels, occ, **kw)
    fitted = resolve(monkeypatch, levels, occ, tier='ordered_optical', **kw)
    np.testing.assert_array_equal(original['z_ry'], fitted['z_ry'])
    assert fitted['recipe_hash'] != original['recipe_hash']
    assert fitted['pole_budget'] == 2*fitted['n']
    assert fitted['tail_compression']['window'] == pytest.approx(dict(
        transfer_ev=4.5, particle_end_ev=11., hole_end_ev=13., eta_ev=.25, n_centroids=8))
    with pytest.raises(ValueError, match='ordered scalar charge'):
        resolve(monkeypatch, levels, occ, tier='ordered_optical')
    np.testing.assert_array_equal(ordered_partners([3, 1, 0, 2], (1, 1, 4)), [1, 0, 2, 3])
    with pytest.raises(ValueError, match='every full-grid q'):
        ordered_partners([0, 1, 2], (1, 1, 4))


@pytest.mark.parametrize("changed", ["head_correction = full", "screening_diagrams = w_bse",
                                    "qp_solver = self_consistent"])
def test_ordered_optical_refuses_unsupported_input_before_spatial_setup(tmp_path, changed):
    from gw.gw_config import read_lorrax_input
    options = ["head_correction = off", "screening_diagrams = w_rpa", "qp_solver = one_shot_dft"]
    key = changed.split(" = ")[0]
    opts = [changed if v.startswith(key) else v for v in options]
    deck = tmp_path / "ordered.in"
    deck.write_text("\n".join(["[cohsex]", "sys_dim = 3", "compute_mode = tangential",
                               "sigma_w_accuracy = ordered_optical", *opts]))
    with pytest.raises(ValueError, match="one_shot_dft, w_rpa and head_correction = off"):
        read_lorrax_input(str(deck))


def test_optical_window_preserves_existing_positional_sigma_config():
    from gw.gw_config import DynamicSigmaConfig
    sigma=DynamicSigmaConfig(None,None,.1,.25,3.,True,"cover","mpa","production","contour_deformation",192)
    assert sigma.frequency_integration == "contour_deformation" and sigma.cd_imaginary_nodes == 192
    assert sigma.w_qp_window_ev == (-2.5,2.5)


def test_automatic_ordered_recipe_matches_explicit_model_header(monkeypatch):
    from file_io.tangential_store import _json, _metadata
    from gw.tangential_screening import _tangential_tables
    from symmetry_maps import SymMaps

    arguments = (monkeypatch, [-12., -2., 1., 9.], [1., .99, .01, 0.])
    options = dict(required_reads=(-12., 9.), reads=(-15., 12.), sigma_bands=3,
                   trs_allowed=False)
    wfn = SimpleNamespace(trs_holds=False, ntran=1, kgrid=np.array([4, 1, 1]),
        nkpts=4, kpoints=np.column_stack((np.arange(4)/4, np.zeros((4, 2)))),
        sym_matrices=np.eye(3, dtype=int)[None], shift=np.zeros(3))
    sym = SymMaps(wfn)
    grid = (8, 1, 1)
    indices = np.column_stack((np.arange(8), np.zeros((8, 2), dtype=int)))
    basis = SimpleNamespace(n_logical=8, canonical_indices=indices, lattice=grid)
    meta = SimpleNamespace(nkx=4, nky=1, nkz=1, fft_grid=grid, nspinor=1, mu_basis=basis)
    tables = _tangential_tables(meta, sym, indices, grid)
    identity = dict.fromkeys(("iteration_id", "hamiltonian", "energies", "occupations",
                              "wavefunctions", "centroids"), "test")
    headers = []
    for tier in ("optical", "ordered_optical"):
        recipe = resolve(*arguments, tier=tier, **options)
        header = _metadata(meta, tables, recipe, identity, ordered=True)
        assert header["representation"] == "scalar-ordered-ph"
        assert header["q_irr_full_idx"] == list(range(4))
        assert header["recipe"]["tail_compression"]["policy"] == "ordered_nested"
        headers.append(_json(header))
    assert headers[0] == headers[1]


@pytest.mark.parametrize(("tier", "trs", "closed", "expected_q"), [
    ("optical", False, True, 4), ("ordered_optical", False, True, 4),
    ("optical", True, True, 2), ("optical", True, False, 4),
    ("compact", False, True, 2)])
def test_wfn_selects_optical_q_and_requested_reads(monkeypatch, tmp_path, tier, trs, closed, expected_q):
    from tests._wave_fixtures import _lazy_import_driver
    gw_jax = _lazy_import_driver("gw.gw_jax")
    from gw import screening
    from gw.gw_config import LorraxConfig
    from gw.qp_support import screening_transfer_reads_ev

    deck = tmp_path / "input.in"
    deck.write_text("\n".join(["[cohsex]", "sys_dim = 3", "compute_mode = tangential",
        "head_correction = off", "screening_diagrams = w_rpa", "qp_solver = one_shot_dft",
        f"sigma_w_accuracy = {tier}"]))
    config = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    full = SimpleNamespace(trs_allowed=trs, q_irr_full_idx=np.arange(4), nk_tot=4, nk_red=4)
    measured = SimpleNamespace(
        trs_allowed=trs, q_irr_full_idx=np.arange(2), nk_tot=4, nk_red=2,
        sym_matrices=np.eye(3, dtype=int)[None], translations=np.zeros((1, 3)),
        kqfull_map=(np.arange(4, dtype=np.int32)[:, None] + np.arange(4, dtype=np.int32)[None, :]) % 4,
        all_unfolded_qpt_ids=np.arange(4, dtype=np.int32),
        kvecs_asints=np.column_stack((np.arange(4, dtype=np.int32), np.zeros((4, 2), dtype=np.int32))),
        trivial_view=lambda: full,
    )
    wfn = SimpleNamespace(occs=np.array([1., 0.]), fft_grid=(4, 1, 1), symmetry=lambda: measured)
    monkeypatch.setattr(gw_jax, "WfnLoader", lambda *a, **k: wfn)
    def centroid(path, fft_grid, *, sym):
        assert sym is measured
        return SimpleNamespace(orbit_closed=closed, path="basis")
    monkeypatch.setattr(gw_jax, "load_centroid_basis", centroid)
    class ReachedBasis(Exception):
        pass
    def check_view(resolved, view):
        assert len(view.q_irr_full_idx) == expected_q
        sigma = resolved.sigma
        ordered = tier != "compact" and not trs
        assert sigma.w_accuracy == ("ordered_optical" if ordered else tier)
        energy, requested = [-30., -8., 1., 20.], [False, True, True, False]
        actual = screening_transfer_reads_ev(sigma, energy, requested, 12.)
        np.testing.assert_allclose(actual, [2., 15.] if ordered or tier == "compact" else [9.5, 14.5])
        raise ReachedBasis
    monkeypatch.setattr(screening, "refuse_w_bse_without_trs", check_view)
    with pytest.raises(ReachedBasis):
        gw_jax._load_system_inputs(config, str(tmp_path), None, None, lambda *_: None, None)


def test_optical_gate_uses_physical_time_reversal(tmp_path):
    from gw.gw_config import LorraxConfig, resolve_optical_config

    deck = tmp_path / "input.in"
    deck.write_text("\n".join(["[cohsex]", "sys_dim = 3", "compute_mode = tangential",
        "sigma_w_accuracy = optical", "head_correction = full", "qp_solver = one_shot_dft"]))
    config = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    assert resolve_optical_config(config, trs_allowed=True) is config
    with pytest.raises(ValueError, match="head_correction = off"):
        resolve_optical_config(config, trs_allowed=False)
