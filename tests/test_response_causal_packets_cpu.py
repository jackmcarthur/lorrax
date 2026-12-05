"""Continuum error, branch orientation, held-node and chunk contracts for the scalar bank."""
import numpy as np


def _terms(z, width):
    # The first (already cheap) rule fixes the maximum simultaneous allocation.
    return [dict(members=list(range(width)), count=4)] + [
        dict(members=[i], count=300) for i in range(width, len(z))]


def test_shared_line_evaluates_both_orientations_and_respects_the_pencil_capacity():
    from ffi import _services
    _services.ensure_on_path()
    from minimax.response_projection import share_line_times

    z = np.array([.4+.35j, 1j, 1.6+.35j, 1.+.35j])
    lo, hi, tol = .3, 2., 1e-8
    from minimax import ResponseGroupTree
    tree = ResponseGroupTree(lo, hi, z, rel_tol=tol, causal_packets=True, share_line=True)
    assert tree.pending({}) == []   # the accepted direct rule bypasses every shift pencil
    merged, = tree.rules()
    times = merged['t'][:merged['count']]
    d = np.linspace(lo, hi, 2003)[:, None]
    for side, sign in enumerate((1., -1.)):
        basis = np.exp(-(d-lo)*(times if side == 0 else times.conj()))
        exact = 1/(d-sign*z)
        value = basis @ merged['value'][:, side, :len(times)].T
        slope = basis @ merged['derivative'][:, side, :len(times)].T
        assert np.max(z.imag*abs(value-exact)) < tol
        assert np.max(z.imag**3*abs(slope-sign*exact**2/(2*z))) < tol
    assert np.max(merged['coefficient_mass'][..., 0]) < 5000.
    assert share_line_times(z, lo, hi, tol, 10, 5000.) is None


def test_causal_packets_both_orientations_and_decay_envelope():
    from ffi import _services
    _services.ensure_on_path()
    import minimax
    from minimax.causal_packets import _common_rule

    low = [.5j, .2+.3j, .4+.28j, .7+.3j]
    line = [3.+.30j, 3.55+.30j, 4.+.32j, 4.6+.29j]
    for targets, lo, beta in ((line, .2, 0.), (line, -.25, .01),
                               ([.3j, 1e-15+.3j, .3+.3j, -.4+.3j], -.25, .01)):
        z = np.array(low+targets)
        merged = _common_rule(z, list(range(4, 8)), lo, 6., 1.e-8, beta)
        assert merged["members"] == [4, 5, 6, 7]
        assert len(merged["causal_orders"]) == (1 if beta else 2)
        t = merged["t"]
        assert t.size == minimax.RESPONSE_NODE_CAPACITY and np.all(t[merged["count"]:] == 0)
        assert not beta or np.all(t.real <= beta)
        x = np.unique(np.r_[np.linspace(lo, 6., 1001), np.real(targets)])
        a = np.exp(-(x[:, None]-merged["reference_ry"])*t)
        p = z[merged["members"]]
        for side, sign in enumerate((1., -1.)):
            basis = a if not side else a.conj()
            expected = 1./(x[:, None]-sign*p)
            err = p.imag*abs(basis@merged["value"][:, side].T-expected)
            derr = p.imag**3*abs(basis@merged["derivative"][:, side].T-sign*expected**2/(2*p))
            bounds = merged["sampled_error"][:, side]
            assert np.all(bounds <= 1.e-8)
            assert np.all(err.max(axis=0) <= bounds[:, 0]+1.e-13)
            assert np.all(derr.max(axis=0) <= bounds[:, 1]+1.e-13)
        assert merged["coefficient_mass"].max() < 1.01
        assert not merged["value"][..., merged["count"]:].any()
    # A broad band can exceed the native node capacity. Retain the original rules.
    assert _common_rule(z, list(range(4, 8)), -20., 2000., 1e-8, .01) is None


def test_held_causal_bank_only_slices_sample_rows(monkeypatch):
    from types import SimpleNamespace
    from gw import response_bank as bank
    import minimax

    z = np.array([.2j, .4j, .6j, .8j, 3.+.30j, 3.55+.30j, 4.+.32j, 4.6+.29j])
    raw = _terms(z, 4)
    for g in raw:
        n = minimax.RESPONSE_NODE_CAPACITY
        g.update(t=np.zeros(n, complex), value=np.zeros((len(g['members']), 2, n), complex),
                 derivative=np.zeros((len(g['members']), 2, n), complex),
                 coefficient_mass=np.zeros((len(g['members']), 2, 2)),
                 sampled_error=np.zeros((len(g['members']), 2, 2)))
    def solve(requests, factory):
        tree = factory(requests[0])
        tree.tried = lambda node: node == tuple(range(4)) or len(node) == 1
        tree._attempt = lambda node: [raw[0]]
        return [tree.rules()]
    monkeypatch.setattr(bank, '_gather_group_rules', solve)
    monkeypatch.setattr(bank, 'response_groups', lambda points, n: [list(range(len(points)))])
    meta = SimpleNamespace(tangential_response_rules={})
    plan = dict(z_ry=z, distinct_id=np.arange(len(z)), held=np.zeros(len(z), bool),
                role=np.zeros(len(z)), bank_rule_tolerance=1.e-8,
                response_time_rule='shared-packet-projection-v4', census=dict(partial_at_mu=False))
    support = dict(lo=.2, hi=6., refs=np.array([0., .2]), mu=0., f=None, u=None,
                   decay_rate=0., amplitude=1., band_ranges=None)
    first, second = {}, {}
    full = bank.response_quadrature(meta, plan, first, support, group_size=4)
    small = bank.response_quadrature(meta, plan, second, support, group_size=1)
    assert second["rule"]["reused"] and full["plan"] is small["plan"]
    assert max(len(g["members"]) for g in full["groups"]) == 4
    for group in full["groups"]:
        for i, m in enumerate(group['members']):
            part = next(g for g in small["groups"] if g["members"] == [m])
            np.testing.assert_array_equal(part['t'], group['t'])
            np.testing.assert_array_equal(part['value'][0], group['value'][i])
            np.testing.assert_array_equal(part['derivative'][0], group['derivative'][i])
            t, w = bank._group_stream_arguments(small, part)
            assert w.shape == (2, 2, t.size) and np.isfinite(w).all()
    assert np.any(full["groups"][-1]["t"].real > 0)


def test_certified_tree_fallback_skips_the_same_descendants_in_serial_and_rounds():
    from ffi import _services
    _services.ensure_on_path()
    from minimax import ResponseGroupTree
    z = np.array([.25j, .4j, .6j, .8j, 3.+.3j, 3.5+.3j, 4.+.3j, 4.5+.3j])
    plans = []
    for distributed in (False, True):
        tree = ResponseGroupTree(0., 6., z, causal_packets=True)
        lower = tuple(range(4))
        tree.tried = lambda node: node == lower or len(node) == 1
        def native(node):
            # The first four sites fit. Both of the upper branch's children
            # would require independent pencils without the fallback.
            assert tuple(node) == lower
            return [dict(members=list(node), count=16)]
        tree._attempt = native
        attempts = {}
        if distributed:
            while pending := tree.pending(attempts):
                assert pending == [lower]
                attempts.update((node, tree.attempt(node)) for node in pending)
            assert tree.speculative_children(tuple(range(4, 8))) == ()
        plans.append(tree.rules(attempts))
    assert plans[0][0] == plans[1][0]
    for key in ("members", "t", "value", "derivative", "causal_orders"):
        np.testing.assert_array_equal(plans[0][1][key], plans[1][1][key])


def test_two_certified_children_can_cost_less_than_their_parent():
    from ffi import _services
    _services.ensure_on_path()
    from minimax.causal_packets import _common_rule, causal_packet_rules
    for lo,hi,z in ((.4, 5., [.8+.2j, 1.1+.2j, 20.+2.5j, 20.2+2.5j]),
                    (.8, 5., [.1+.07j, .2+.07j, 3.+.8j, 3.1+.8j])):
        z = np.asarray(z)
        idx = tuple(range(4))
        parent = _common_rule(z, idx, lo, hi, 1e-8, 0.)
        halves = causal_packet_rules(z, idx, lo, hi, 1e-8, 0.)
        assert [p["members"] for p in halves] == [[0, 1], [2, 3]]
        assert sum(p["count"] for p in halves) < .55*parent["count"]
        if max(z[:2].real) < lo:
            assert not np.any(halves[0]["t"].imag)  # both below-gap branches decay in imaginary time
        for rule in halves:
            p = z[rule["members"]]
            d = np.linspace(lo, hi, 500)[:, None]
            a = np.exp(-(d-lo)*rule["t"])
            for side, sign in enumerate((1., -1.)):
                basis = a if not side else a.conj()
                exact = 1/(d-sign*p)
                value = basis@rule["value"][:,side].T
                ds = basis@rule["derivative"][:,side].T
                assert np.max(p.imag*abs(value-exact)) < 1e-8
                assert np.max(p.imag**3*abs(ds-sign*exact**2/(2*p))) < 1e-8


def test_split_pricing_preserves_the_native_or_analytic_bound_on_each_child():
    from ffi import _services
    _services.ensure_on_path()
    from minimax import ResponseGroupTree

    z = [.025j, .035j, .14j, .25j, .1+.07j, .2+.07j, 3+.8j, 3.1+.8j]
    for distributed in (False, True):
        for left_count in (None, 110):
            tree = ResponseGroupTree(.8, 5., z, causal_packets=True)
            lower = (0, 1, 2, 3)
            counts = {lower: 12, (4, 5): left_count, (6, 7): 9}
            tree.tried = lambda node: node in counts
            called = []
            def native(node):
                called.append(tuple(node))
                n = counts[tuple(node)]
                return None if n is None else [dict(members=list(node), count=n)]
            tree._attempt = native
            attempts = {}
            if distributed:
                while missing := tree.pending(attempts):
                    attempts.update((node, tree.attempt(node)) for node in missing)
            rules = tree.rules(attempts)
            assert set(called) == set(counts)
            assert [rule['count'] for rule in rules] == [12, 29, 9]


def test_shared_projection_scales_both_orientations_and_holds_previous_times():
    from ffi import _services
    _services.ensure_on_path()
    from minimax.complex_response import _poles, _rule, _sampled, _shared_times
    from minimax.response_projection import _joint_fit, trim

    z = np.array([.47j, .66j, .08+.60j, .15+.63j, .21+.66j, .28+.70j])
    poles = _poles(z)
    times = 34j*(1+np.polynomial.legendre.leggauss(52)[0])
    tol = 5e-8
    for lo, decay in ((.45, 0.), (-.05, 2.)):
        hi = 1.3
        fits, _ = _joint_fit(lo, hi, poles, times, tol, decay, 5000.)
        cut, fits = trim(lo, hi, poles, times, fits, tol, decay, 5000.)
        assert 0 < len(cut) < len(times)
        for p, (coef, error, mass) in zip(poles, fits):
            actual_error, actual_mass = _sampled(lo, hi, p, cut, coef, decay)
            np.testing.assert_allclose(error, actual_error, atol=5e-14)
            np.testing.assert_allclose(mass, actual_mass, rtol=2e-15)
        rule = _rule(z, [(cut, poles, fits)])
        d = np.linspace(lo, hi, 721)[:, None]
        amp = np.exp(np.minimum(decay*d, 0.))
        a = amp*np.exp(-(d-(0. if decay else lo))*cut)
        for side, sign in enumerate((1., -1.)):
            mat = a if side == 0 else a.conj()
            exact = 1/(d-sign*z)
            value = mat @ rule['value'][:, side, :len(cut)].T
            slope = mat @ rule['derivative'][:, side, :len(cut)].T
            assert np.max(z.imag*abs(value-amp*exact)) < tol
            assert np.max(z.imag**3*abs(slope-amp*sign*exact**2/(2*z))) < tol

        reused, _ = _shared_times(lo, hi, poles, tol, previous=times, decay_rate=decay, joint=True)
        np.testing.assert_array_equal(reused, times)


def test_only_long_gaussian_packets_are_reprojected_at_the_same_width():
    from ffi import _services
    _services.ensure_on_path()
    from minimax import ResponseGroupTree, RESPONSE_RULE_CAPACITY
    from minimax.causal_packets import _common_rule

    z = np.array([1.4+.22j, 1.9+.23j, 2.6+.24j, 3.4+.25j])
    lo, tol = .35, 1e-8
    for hi in (6., 8.):
        tree = ResponseGroupTree(lo, hi, z, rel_tol=tol, causal_packets=True)
        tree.tried = lambda node: True
        gaussian = _common_rule(z, tree.root, lo, hi, tol, 0.)
        rule, = tree.rules({tree.root: [gaussian]})
        if gaussian['count'] <= RESPONSE_RULE_CAPACITY:
            assert rule is gaussian
            continue
        assert rule['members'] == gaussian['members'] and rule['count'] < gaussian['count']
        assert 'causal_orders' not in rule and rule['sampled_error'].max() <= tol
        assert rule['coefficient_mass'][..., 0].max() <= tree.max_kappa
        d = np.linspace(lo, hi, 4097)[:, None]
        basis = np.exp(-(d-lo)*rule['t'][:rule['count']])
        for side, sign in enumerate((1., -1.)):
            a = basis if not side else basis.conj()
            exact = 1/(d-sign*z)
            value = a @ rule['value'][:, side, :rule['count']].T
            slope = a @ rule['derivative'][:, side, :rule['count']].T
            assert np.max(z.imag*abs(value-exact)) < tol
            assert np.max(z.imag**3*abs(slope-sign*exact**2/(2*z))) < tol


def test_failed_joint_projection_keeps_original_fit(monkeypatch):
    from ffi import _services
    _services.ensure_on_path()
    from minimax import complex_response, response_projection

    z = np.array([.1+.6j, .2+.65j, .3+.7j, .45+.75j])
    poles = complex_response._poles(z)
    times = 30j*(1+np.polynomial.legendre.leggauss(36)[0])
    monkeypatch.setattr(response_projection, '_joint_fit', lambda *args: None)
    args = (.25, 1.15, poles, times, 1e-7, 0.)
    want = complex_response._fits_mass(*args)
    got = response_projection.project(*args, list(range(len(poles))), 5000.)
    assert got[0] is not None
    for expected, actual in zip(want[0], got[0]):
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b)
