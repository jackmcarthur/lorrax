"""Positive signed branch action and full two-sided ordered response from independent sums."""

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
    monkeypatch.setattr(memory, 'room', lambda: 10**9)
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
