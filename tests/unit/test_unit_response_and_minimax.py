"""Consolidated LORRAX test suite: ``tests/unit/test_unit_response_and_minimax.py``.

Covers: test_response_bank_blocks_cpu, test_response_causal_packets_cpu, test_response_fit_refusal_cpu, test_response_group_consensus_cpu, test_response_pencil_upload_cpu, test_response_table_lifetime_cpu, test_minimax_response_rows_cpu, test_w_dyson_price_cpu, test_nonnegative_room_cpu, test_ordered_density_scale_cpu.
"""

# ==========================================================================
# Source: tests/test_response_bank_blocks_cpu.py
# ==========================================================================
import os
import sys
from types import SimpleNamespace

import runtime  # noqa: F401  (before numpy: the repo's bootstrap)
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tests.gates.gate_tdagw_dynsig_sigma as FX  # noqa: E402  (the synthetic GW bundle)

RY = 13.605693122994
#: bands 0, 1 frozen occupied; A = [2, 7) the active bands; 7, 8 frozen empty (NBF = 9).
#: A spans at most 0.5 Ry: at Im z = 0.1 eV the AA closed form needs n ~ 480 > 384 nodes
#: (two panels), with an affordable host pencil (~1300 samples) tried first.
ACTIVE = (2, 7)
Z_EV = (0.1j, 0.5j, 2.0j, 1.0 + 1.0j, 3.0 + 0.5j)
TOL = 1e-8


def _energies(rng, nk):
    e = np.empty((nk, FX.NBF))
    for k in range(nk):
        e[k, 0:2] = np.sort(rng.uniform(-1.4, -1.0, 2))
        e[k, 2:5] = np.sort(rng.uniform(-0.25, -0.05, 3))
        e[k, 5:7] = np.sort(rng.uniform(0.05, 0.25, 2))
        e[k, 7:9] = np.sort(rng.uniform(0.9, 1.4, 2))
    return e


def _occupations(rng, nk, fractional):
    f = np.zeros((nk, FX.NBF))
    f[:, :5] = 1.0
    if fractional:
        f[:, 2:7] = np.clip(f[:, 2:7] + rng.uniform(-0.3, 0.3, (nk, 5)) * np.array([1, 1, 1, 0, 0])
                            + rng.uniform(0.0, 0.3, (nk, 5)) * np.array([0, 0, 0, 1, 1]), 0.0, 1.0)
    return f


def _mesh():
    import jax
    from jax.sharding import Mesh
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("needs 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def system(mesh, seed=20261019, fractional=True):
    """(wfns, meta, kmq, f) of the synthetic bundle with gapped F | A | F energies."""
    rng = np.random.default_rng(seed)
    nk = int(np.prod(FX.KGRID))
    psi = 0.6 * (rng.standard_normal((nk, FX.NBF, FX.NS, FX.NMU))
                 + 1j * rng.standard_normal((nk, FX.NBF, FX.NS, FX.NMU)))
    e = _energies(rng, nk)
    f = _occupations(rng, nk, fractional)
    kf = np.stack(np.unravel_index(np.arange(nk), FX.KGRID), axis=1) / np.asarray(FX.KGRID, float)
    kplan, perm = FX._plan(mesh, kf, rng)
    psi = psi[..., perm]
    wfns, meta = FX._gw_bundle(mesh, psi, e, f, kplan)
    meta.mu_basis = SimpleNamespace(n_packed=FX.NMU, n_logical=FX.NMU)
    if not hasattr(meta, "b_id_4_chi_user"):
        meta.b_id_4_chi_user = FX.NBF
    return wfns, meta, FX._kmq(), f


def sample_plan(z_ry, mu_ry, tol=TOL):
    n = len(z_ry)
    return dict(z_ry=np.asarray(z_ry, np.complex128), distinct_id=np.arange(n), held=np.zeros(n, bool),
                role=np.zeros(n, np.int64), census=dict(mu_ry=float(mu_ry), partial_at_mu=False),
                bank_rule_tolerance=tol)


def bank_chi(wfns, meta, mesh, z_ry, *, blocks=None):
    """The bank's value rows per sample, [n_z, n_q, mu, nu], the rules and the receipt (one stream program)."""
    import jax
    from gw import response_bank as RB
    if blocks is not None:
        meta.tangential_response_blocks = dict(active=tuple(blocks), held={})
    elif hasattr(meta, "tangential_response_blocks"):
        del meta.tangential_response_blocks
    plan = sample_plan(z_ry, 0.0)
    receipt = dict(correlation_count=0)
    say = lambda *a, **k: None
    support = RB.response_support(wfns, meta, plan, receipt, print_fn=say)
    rules = RB.response_quadrature(meta, plan, receipt, support, group_size=len(z_ry), print_fn=say)
    execute = lambda kernel, args, name, runtime_bytes=0: kernel(*args)
    nq = int(meta.nk_tot)
    out = np.zeros((len(z_ry), nq, FX.NMU, FX.NMU), np.complex128)
    for group in rules["groups"]:
        raw = RB.integrate_response_group(wfns, meta, mesh, rules, group, q_ids=list(range(nq)),
                                          execute=execute, receipt=receipt, ordered=True)
        raw = np.asarray(jax.device_get(raw))
        for slot, m in enumerate(group["members"]):
            out[int(m)] = raw[2 * slot]
    return out, rules, receipt


def exact_chi(wfns, meta, mesh, z_ry, f, kmq):
    from gw.w_isdf import compute_chi0_direct_fractional
    nb_pad = int(wfns.slices.nb_full)
    f_p = np.zeros((f.shape[0], nb_pad)); f_p[:, :f.shape[1]] = f
    v = compute_chi0_direct_fractional(wfns, np.asarray(z_ry), meta, mesh,
                                       occupation_state=SimpleNamespace(f_kn=f_p), kminq_rows=kmq,
                                       ordered=True)
    v = np.asarray(v)
    return v if len(z_ry) > 1 else v[None]


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _relative_per_z(a, b):
    return [float(np.max(np.abs(x - y)) / np.max(np.abs(y))) for x, y in zip(a, b)]


def test_four_blocks_match_the_exact_scan():
    """The one-rule bank at a step state, then four blocks at fractional active populations with z
    down to 0.1 eV, against the exact ordered-pair scan."""
    from ffi import fft as F
    mesh = _mesh()

    # the one-rule bank at a step state equals the exact scan (fixes the comparison's convention)
    wfns, meta, kmq, f = system(mesh, fractional=False)
    z = np.asarray(Z_EV[1:]) / RY                 # the one-rule path builds these
    with F.xla_reference():
        bank, _, _ = bank_chi(wfns, meta, mesh, z)
        exact = exact_chi(wfns, meta, mesh, z, f, kmq)
    rel = _relative_per_z(bank, exact)
    print("one-rule vs exact (step):", ["%.2e" % r for r in rel])
    assert max(rel) <= 50 * TOL

    # fractional active populations, z down to 0.1 eV: four blocks vs the exact ordered-pair scan
    wfns, meta, kmq, f = system(mesh, fractional=True)
    z = np.asarray(Z_EV) / RY
    with F.xla_reference():
        bank, rules, receipt = bank_chi(wfns, meta, mesh, z, blocks=ACTIVE)
        exact = exact_chi(wfns, meta, mesh, z, f, kmq)
    rel = _relative_per_z(bank, exact)
    blocks = receipt["rule"]["blocks"]
    print("blocks:", [(b["name"], ["%.4g" % (x * RY) for x in b["interval_ry"]], b["nodes"]) for b in blocks])
    print("four blocks vs exact:", ["%.2e" % r for r in rel], "nodes", receipt["nodes"])
    names = [b["name"] for b in blocks]
    assert names == ["FF", "FA", "AF", "AA"]
    lo = {b["name"]: b["interval_ry"][0] for b in blocks}
    assert lo["FF"] > 0 and lo["FA"] > 0 and lo["AF"] > 0 and lo["AA"] < 0
    aa = next(b for b in blocks if b["name"] == "AA")
    assert any(g.get("panel") for g in aa["groups"])          # the 0.1 eV sample took panels
    assert max(rel) <= 50 * TOL
    # held: a second quadrature on the same spec reuses every block's rules
    from gw import response_bank as RB
    receipt2 = dict(correlation_count=0)
    plan = sample_plan(z, 0.0)
    support = RB.response_support(wfns, meta, plan, receipt2, print_fn=lambda *a, **k: None)
    RB.response_quadrature(meta, plan, receipt2, support, group_size=len(z), print_fn=lambda *a, **k: None)
    assert receipt2["rule"]["reused"] is True


# ==========================================================================
# Source: tests/test_response_causal_packets_cpu.py
# ==========================================================================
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
    assert set(plans[0][1]) == set(plans[1][1])
    for key in ("members", "t", "value", "derivative", "count", "sampled_error", "coefficient_mass"):
        np.testing.assert_array_equal(plans[0][1][key], plans[1][1][key])
    if "causal_orders" in plans[0][1]:
        np.testing.assert_array_equal(plans[0][1]["causal_orders"], plans[1][1]["causal_orders"])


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
    from minimax import ResponseGroupTree
    from minimax.causal_packets import _common_rule

    # Wave 32 lowered trim_causal's reprojection threshold to count >= 48.
    # Exercise both regimes: short packet (< 48, kept verbatim) and long packets (>= 48, reprojected).
    tol = 1e-8
    cases = (
        (0.35, 2.0, np.array([0.5+.6j, 0.7+.6j, 0.9+.6j, 1.1+.6j])),
        (0.35, 6.0, np.array([1.4+.22j, 1.9+.23j, 2.6+.24j, 3.4+.25j])),
        (0.35, 8.0, np.array([1.4+.22j, 1.9+.23j, 2.6+.24j, 3.4+.25j])),
    )
    saw_short = saw_long = False
    for lo, hi, z in cases:
        tree = ResponseGroupTree(lo, hi, z, rel_tol=tol, causal_packets=True)
        tree.tried = lambda node: True
        gaussian = _common_rule(z, tree.root, lo, hi, tol, 0.)
        rule, = tree.rules({tree.root: [gaussian]})
        if gaussian['count'] < 48:
            saw_short = True
            assert rule is gaussian
            continue
        saw_long = True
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
    assert saw_short and saw_long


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


# ==========================================================================
# Source: tests/test_response_fit_refusal_cpu.py
# ==========================================================================
import pytest

RY__response_fit_refusal = 13.605693122994


def _tree(**gate):
    import numpy as np
    from ffi import _services
    _services.ensure_on_path()
    import minimax
    z = np.asarray([(10.0 + 2.6j) / RY__response_fit_refusal])
    return minimax.ResponseGroupTree(0.3162, 3.0, z, rel_tol=1e-8, decay_rate=0., **gate)


def test_response_fit_refusal_names_sample_gate_and_key():
    from gw.response_bank import _gather_group_rules
    rules = _gather_group_rules([[0]], lambda members: _tree())
    assert len(rules) == 1 and rules[0]
    with pytest.raises(ValueError) as refused:
        _gather_group_rules([[0]], lambda members: _tree(max_kappa=1.0))
    text = str(refused.value)
    assert text.startswith("GATE tangential_response_fit")
    assert "10.000 + 2.600i eV" in text
    assert "coefficient-mass gate (kappa <= 1)" in text
    assert "sigma_w_support_sites_ev" in text


def test_held_response_rules_meet_the_current_request():
    """Holding the spectral interval cannot relax a new tolerance, membership or mass limit."""
    from types import SimpleNamespace
    import numpy as np
    from gw.response_bank import response_quadrature

    meta = SimpleNamespace(tangential_response_rules={})
    points = np.array([.64 + .19j, .85 + .22j])
    plan = dict(z_ry=points, distinct_id=np.arange(2), role=np.zeros(2), held=np.zeros(2, bool),
                census=dict(partial_at_mu=False), bank_rule_tolerance=1e-4)
    support = dict(lo=.4, hi=2., decay_rate=0., amplitude=1., mu=0., refs=np.zeros(2),
                   f=np.ones((1, 1)), u=np.ones((1, 1)), band_ranges=None)

    def fit(slots=2, **options):
        receipt = {}
        rules = response_quadrature(meta, plan, receipt, support, group_size=slots, **options)
        return receipt["rule"]["reused"], rules["groups"]

    _, loose = fit()
    plan["bank_rule_tolerance"] = 1e-9
    assert max(g["sampled_error"].max() for g in loose) > plan["bank_rule_tolerance"]
    reused, strict = fit()
    assert not reused and max(g["sampled_error"].max() for g in strict) <= plan["bank_rule_tolerance"]
    assert fit(slots=1)[0]
    reused, subset = fit(requests=[[1]])
    assert not reused and [m for g in subset for m in g["members"]] == [1]
    with pytest.raises(ValueError, match="coefficient-mass gate"):
        fit(requests=[[1]], rule_options=dict(max_kappa=1.))


# ==========================================================================
# Source: tests/test_response_group_consensus_cpu.py
# ==========================================================================
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('minimum', [False, True])
def test_skewed_prices_choose_common_cold_warm_and_minimum_groups(monkeypatch, minimum):
    from gw import response_bank as owner
    from runtime import aot_memory as aot
    from common import gpu_utils
    from lxkit import memory

    # Local previews differ, including one rank with the minimum room.
    rooms = [1000, 900, 950, 920]
    streams = [160, 260, 220, 230] if not minimum else [910, 920, 915, 912]
    residents, workspaces = [10, 30, 20, 15], [50, 100, 90, 80]
    common_stream, common_room = max(streams), min(rooms)
    fixed = max(common_stream, max(residents)+max(workspaces))
    common_size = 1 if minimum else 6
    expected_builds = [1] if minimum else [6, 4]
    monkeypatch.setattr(gpu_utils, 'device_budget_bytes', lambda: 10000)
    monkeypatch.setattr(aot, 'compiled_new_bytes', lambda ex, *, extra=0, **_kw: ex.new+extra)
    warnings = []
    monkeypatch.setattr(memory, 'admit', lambda *a, **k: warnings.append((a, k)))
    all_builds = []

    class Ledger:
        live_stages = ()
        def __init__(self, room): self.room = room
        def room_bytes_per_rank(self, _live): return self.room
        def preview(self, *, resident_bytes_per_rank, workspace_bytes_per_rank, **_kw):
            return dict(device_budget_status=('PASS' if
                resident_bytes_per_rank+workspace_bytes_per_rank <= self.room else 'FAIL'))

    for rank in range(4):
        cache = {};new_compiles = []
        for _warm in range(2):
            proposals = [];builds = []
            # Model one all-rank reduction of each proposal input. Subsequent
            # compiled figures are common because every rank builds the same
            # signature; their existing agreed_chunk calls keep identity.
            reductions = [-common_stream, -max(residents), -max(workspaces), common_room, common_size]
            def agree(value):
                proposals.append(int(value))
                return reductions[len(proposals)-1] if len(proposals)<=len(reductions) else int(value)
            monkeypatch.setattr(aot, 'agreed_chunk', agree)
            meta = SimpleNamespace(tangential_capacity=Ledger(rooms[rank]))
            proposed, actual_fixed, room, _ = owner.response_group_size(meta, None,
                n_samples=8, carry_per_sample=100, stream_workspace=streams[rank],
                selection=(residents[rank], workspaces[rank]))
            assert (proposed, actual_fixed, room)==(common_size, fixed, common_room)

            def build(size):
                # No executable can be built before the common proposal.
                assert len(proposals)>=5
                builds.append(size)
                if size not in cache:
                    new_compiles.append(size)
                    cache[size] = SimpleNamespace(new=fixed+size*150)
                return cache[size]
            check = aot.check_chunk(proposed, build=build, fixed=actual_fixed,
                per_unit=100, room=room, stage='test response proposal')
            assert builds==expected_builds
            assert check.chunk==(1 if minimum else 4)
            assert check.recompiled is (not minimum)
            all_builds.append(builds)
        # Warm controls reuse the same two (or minimum-one) fake compiled
        # signatures, rather than manufacturing another rank-dependent shape.
        assert new_compiles==expected_builds
    assert len({tuple(b) for b in all_builds})==1
    assert bool(warnings) is minimum


# ==========================================================================
# Source: tests/test_response_pencil_upload_cpu.py
# ==========================================================================
import runtime

import numpy as np
import jax

jax.config.update('jax_enable_x64', True)


def pencil_reference(zps, size, columns, steps):
    """Literal wide Hankel SVD, independent of the production QR/dilation."""
    out = []
    rank = min(size, len(zps) * len(columns))
    for padding, step in steps:
        base = -padding + (np.arange(size)[:, None] + columns[None, :]) * step
        h, shifted = [], []
        for z in zps:
            block = 1 / (base - z)
            scale = 1 / np.linalg.norm(block)
            h.append(scale * block)
            shifted.append(scale / (base + step - z))
        u, s, vh = np.linalg.svd(np.hstack(h), full_matrices=False)
        out.append((s[:rank], u[:, :rank].conj().T @ np.hstack(shifted) @ vh[:rank].conj().T))
    return out


def test_prepared_rank_owned_pencils_have_no_new_compiles(monkeypatch):
    from jax._src import compiler
    from gw.response_pencil import DevicePencils
    zps = np.asarray([.13 + .7j, .91 + 1.3j], np.complex128)
    columns = np.asarray([0, 2, 5], np.int64)
    size = 8
    steps = ((.2, .3), (.4, .17))
    source = DevicePencils()
    source.prepare([(size, len(zps), len(columns))])
    for future in source._ready.values():
        future.result()
    original = compiler.compile_or_get_cached
    compiles = []

    def record(*args, **kwargs):
        compiles.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(compiler, 'compile_or_get_cached', record)
    result = list(source(zps, size, columns, steps))
    assert not compiles, 'rank-owned execution requested a new cross-rank compile'
    expected = pencil_reference(zps, size, columns, steps)
    for (s, shift), (s_ref, shift_ref) in zip(result, expected):
        np.testing.assert_allclose(s, s_ref, rtol=3e-12, atol=2e-15)
        # The SVD and dilation bases differ by unitary phases. The projected
        # shift's spectrum is basis independent and fixes the rule nodes.
        actual_roots = np.linalg.eigvals(shift)
        reference_roots = np.linalg.eigvals(shift_ref)
        order = lambda x: x[np.lexsort((x.imag, x.real))]
        np.testing.assert_allclose(order(actual_roots), order(reference_roots), rtol=2e-8, atol=2e-9)
    assert all(np.isfinite(x).all() for pair in result for x in pair)


# ==========================================================================
# Source: tests/test_response_table_lifetime_cpu.py
# ==========================================================================
import gc
import subprocess
import sys
import threading
import weakref
from dataclasses import replace

import runtime
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P



jax.config.update('jax_enable_x64', True)


@pytest.fixture
def owners(monkeypatch):
    from gw import response_bank as RB, subtile_stream as S, w_isdf as W
    # Isolate before any construction, then exercise real insertions/evictions;
    # no cache clearing is used to establish release after turnover.
    for name in ('_chi_minimax_kernel_cache', '_CHARGE_KCONV', '_PHOTON_KCONV'):
        monkeypatch.setattr(W, name, {})
    for name in ('_STREAM_KERNELS', '_STREAM_PROGRAMS', '_COMPILED'):
        shared = {}
        monkeypatch.setattr(W, name, shared, raising=False)
        monkeypatch.setattr(RB, name, shared)
        monkeypatch.setattr(S, name, shared, raising=False)
    return W, RB


def test_response_bank_import_does_not_initialize_a_backend():
    command = '''
import jax
from ffi import _services
_services.ensure_on_path()
from jax._src import xla_bridge
assert not xla_bridge.backends_are_initialized()
import gw.response_bank
assert not xla_bridge.backends_are_initialized()
'''
    run = subprocess.run([sys.executable, '-c', command], capture_output=True,
                         text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr


def _case(mesh, ns, anti, offset=0):
    grid, plan, psi, energy, valence, conduction = fixture(mesh, ns, anti)
    # Same geometry, different actual phase tables: program identity cannot
    # substitute for rebinding the authenticated plan's numerical tables.
    plan = replace(plan, k_parent_frac=plan.k_parent_frac + .037 * offset)
    put = lambda value, spec: jax.device_put(value, NamedSharding(mesh, spec))
    faces = (put(psi, P(None, None, 'x', 'y')),
             put(psi.transpose(0, 3, 1, 2), P(None, 'x', None, 'y')))
    fixed = (*faces, put(valence, P()), put(conduction, P()), put(energy, P()),
             jnp.asarray(energy[valence].max()), jnp.asarray(energy[conduction].min()))
    return grid, plan, psi, energy, valence, conduction, fixed


def _kernel(W, mesh, case):
    grid, plan, psi, *_ = case
    parents, ns, mu, nb = psi.shape
    return W._get_chi_minimax_kernel(mesh, grid, 1, complex_contour=True,
        face_shape=(parents, nb, mu, ns), k_unfold_plan=plan,
        real_times=False, sum_layout='face')


@pytest.mark.parametrize('side,ns,anti', [(2, 1, False), (3, 2, True)])
def test_minimax_reuses_owned_tables_and_releases_retired_plans(owners, side, ns, anti):
    from ffi import fft as F
    from gw.minimax_screening import MinimaxNodes
    W, _ = owners
    if jax.device_count() < side * side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side * side]).reshape(side, side), ('x', 'y'))
    times = np.array([.1 + .07j, .4 - .09j])
    alpha = np.array([[-.3 + .2j, .12 - .03j]])
    nodes = MinimaxNodes(jnp.asarray(times), jnp.asarray(alpha[0]))
    with F.xla_reference():
        for index in range(3):
            case = _case(mesh, ns, anti, index)
            grid, plan, psi, energy, valence, conduction, fixed = case
            kernel = _kernel(W, mesh, case)
            assert _kernel(W, mesh, case) is kernel
            if index == 0:
                tables = [weakref.ref(a) for a in jax.tree.leaves(kernel.tail)]
                program = weakref.ref(kernel)
            actual = np.asarray(kernel(nodes, *fixed))
            expected = numpy_response(grid, plan, psi, energy, valence, conduction,
                                      times, alpha, False, False)[0]
            np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=3e-11)
            del kernel, case, fixed, plan
        gc.collect()
        assert program() is None, 'retired minimax program still owns its table operands'
        assert all(ref() is None for ref in tables), 'retired tables outlived both bounded owners'
        assert len(W._chi_minimax_kernel_cache) == 2


@pytest.mark.parametrize('side,ns,anti', [(2, 1, False), (3, 2, True)])
def test_charge_variants_share_tables_until_the_last_operator_retires(owners, side, ns, anti):
    from ffi import fft as F
    W, _ = owners
    if jax.device_count() < side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    with F.xla_reference():
        grid, first, *_ = fixture(mesh, ns, anti)
        rows = first.n_centroid_packed // side
        stream, held = W._charge_stream_kconv(mesh, grid, first)
        window, shared = W._charge_window_kconv(mesh, grid, first, rows)
        assert stream is window and held is shared and len(W._CHARGE_KCONV) == 1
        _, completed = W._charge_window_kconv(mesh, grid, first, rows, complete=True)
        assert completed is held and len(held) == 8
        unique = {id(a): a for a in held}
        assert W.charge_kconv_table_bytes() == sum(a.addressable_shards[0].data.nbytes
                                                 for a in unique.values())
        references = [weakref.ref(a) for a in held]
        del unique
        grid, second, *_ = fixture(mesh, ns, anti)
        W._charge_window_kconv(mesh, grid, second, rows, complete=False)
        assert W.placed_kconv_tables_live(held), 'one first-plan operator still owns its tables'
        W._charge_window_kconv(mesh, grid, second, rows, complete=True)
        assert not W.placed_kconv_tables_live(held)
        unique = {id(a): a for _, arrays in W._CHARGE_KCONV.values() for a in arrays}
        assert W.charge_kconv_table_bytes() == sum(
            a.addressable_shards[0].data.nbytes for a in unique.values())
        del stream, window, held, shared, completed
        gc.collect()
        assert all(ref() is None for ref in references)


def test_ordinary_turnover_retires_completed_bank_variants_and_executables(owners):
    from ffi import ffi_dial_key
    from ffi import fft as F
    W, RB = owners
    if jax.device_count() < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ('x', 'y'))
    with F.xla_reference():
        case = _case(mesh, 1, False)
        grid, plan, psi, _, _, _, fixed = case
        parents, ns, mu, nb = psi.shape
        kernel = RB._response_stream_kernel(mesh, grid, 1, (parents, nb, mu, ns),
            _ffi_key=ffi_dial_key(), k_unfold_plan=plan, layout='face', selected_q=(0,),
            pair_mode='direct', ordered=True)
        state = RB._STREAM_PROGRAMS[kernel]
        args = (jnp.asarray([.1 + .07j]), jnp.asarray([[[-.3 + .2j]], [[.12 - .03j]]]),
                *fixed[:2], fixed[4], fixed[2], fixed[3], jnp.stack(fixed[5:]))
        outputs, program_refs, executable_refs = [], [], []
        for layout in ('axis', 'face'):
            variant = RB._stream_variant(state, layout)
            executable = RB._program_compiled(variant, args)
            assert RB._program_compiled(variant, args) is executable
            outputs.append(np.asarray(executable(*args)))
            program_refs.append(weakref.ref(variant))
            executable_refs.append(weakref.ref(executable))
            del variant, executable
        np.testing.assert_allclose(*outputs, rtol=1e-12, atol=1e-12)
        tables = [weakref.ref(a) for a in jax.tree.leaves(kernel.tail)]
        del kernel, state, plan, case, args, fixed
        # Empty-tail programs have no placed-table lifetime to retire.
        plain = jax.jit(lambda x: x + 1)
        W._chi_minimax_kernel_cache['plain'] = plain
        for index in (1, 2):
            case = _case(mesh, 1, False, index)
            _kernel(W, mesh, case)
            del case
        gc.collect()
        assert not RB._STREAM_KERNELS and not RB._STREAM_PROGRAMS
        assert not RB._COMPILED
        assert all(ref() is None for ref in tables)
        assert all(ref() is None for ref in program_refs)
        assert all(ref() is None for ref in executable_refs)
        assert W._chi_minimax_kernel_cache['plain'] is plain
        assert RB._STREAM_KERNELS is W._STREAM_KERNELS
        assert RB._COMPILED is W._COMPILED


def test_explicit_retired_program_reuse_does_not_reinsert_an_orphan(owners):
    from ffi import fft as F
    W, RB = owners
    if jax.device_count() < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ('x', 'y'))
    with F.xla_reference():
        grid, plan, *_ = fixture(mesh, 1, False)
        _, arrays = W._charge_stream_kconv(mesh, grid, plan)
        table = arrays[0]
        # A real table-bound compiled program; the independent literal
        # arithmetic keeps this lifecycle control separate from response math.
        program = W._BoundTail(jax.jit(lambda x, t: x + t), (table,))
        W._chi_minimax_kernel_cache['held_control'] = program
        argument = jnp.ones(table.shape, dtype=jnp.complex128)
        expected = np.ones(table.shape, complex) + np.asarray(table)
        first = RB._program_compiled(program, (argument,), ahead=True)
        assert RB._program_compiled(program, (argument,), ahead=True) is first
        np.testing.assert_array_equal(np.asarray(first.result()(argument)), expected)
        for _ in range(2):
            grid, other, *_ = fixture(mesh, 1, False)
            W._charge_stream_kconv(mesh, grid, other)
        assert not W.placed_kconv_tables_live(program.tail)
        assert 'held_control' not in W._chi_minimax_kernel_cache
        assert not RB._COMPILED
        references = [weakref.ref(a) for a in (table, program, first)]
        for _ in range(2):
            future = RB._program_compiled(program, (argument,), ahead=True)
            # No subsequent owner turnover or explicit cleanup is needed.
            assert not RB._COMPILED, 'retired external program became a global orphan owner'
            np.testing.assert_array_equal(np.asarray(future.result()(argument)), expected)
            references.append(weakref.ref(future))
            del future
        del arrays, table, program, first
        gc.collect()
        assert all(ref() is None for ref in references)


def test_pending_compile_retains_its_tables_after_operator_retirement(owners, monkeypatch):
    from common import jax_compile_cache as JCC
    from ffi import fft as F
    W, RB = owners
    if jax.device_count() < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ('x', 'y'))
    started, release = threading.Event(), threading.Event()
    original = JCC._compile_in_slot

    def paused(lowered, entry, *args, **kwargs):
        started.set()
        if not release.wait(10):
            raise TimeoutError('test did not release its pending compile')
        return original(lowered, entry, *args, **kwargs)

    with F.xla_reference():
        grid, plan, *_ = fixture(mesh, 1, False)
        _, arrays = W._charge_stream_kconv(mesh, grid, plan)
        table = arrays[0]
        reference = weakref.ref(table)
        program = W._BoundTail(jax.jit(lambda x, t: x+t), (table,))
        argument = jnp.ones(table.shape, dtype=jnp.complex128)
        expected = np.ones(table.shape, complex)+np.asarray(table)
        monkeypatch.setattr(JCC, '_compile_in_slot', paused)
        try:
            future = RB._program_compiled(program, (argument,), ahead=True)
            assert started.wait(5), 'actual compile worker did not start'
            for _ in range(2):
                grid, other, *_ = fixture(mesh, 1, False)
                W._charge_stream_kconv(mesh, grid, other)
            assert not W.placed_kconv_tables_live(program.tail) and not RB._COMPILED
            del arrays, table, program
            gc.collect()
            assert not future.done() and not future.cancelled() and reference() is not None
            release.set()
            executable = future.result(timeout=30)
            np.testing.assert_array_equal(np.asarray(executable(argument)), expected)
            del executable, future
            gc.collect()
            assert reference() is None
        finally:
            release.set()


# ==========================================================================
# Source: tests/test_minimax_response_rows_cpu.py
# ==========================================================================
import runtime

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


def fixture(mesh, ns, anti):
    from common.grouped_layout import build_square_grouped_shard_layout
    from gw.centroid_k_unfold import CentroidKUnfoldPlan
    rng = np.random.default_rng(379012 + ns)
    grid, nk, parents, nb = (3, 2, 1), 6, 3, 12
    labels = np.arange(19) // 2
    layout = build_square_grouped_shard_layout(labels, tuple(mesh.shape[a] for a in ('x', 'y')))
    mu = layout.axis.n_padded
    canonical = np.tile(np.arange(19), (4, 1))
    for i in range(0, 18, 2):
        canonical[1:, i:i + 2] = [i + 1, i]
    perm = layout.axis.pack_permutations_host(canonical)
    wraps = rng.integers(-1, 2, (4, mu, 3)).astype(float)
    wraps[0] = 0
    wraps[:, ~layout.axis.active_mask] = 0
    irr = np.array([0, 1, 2, 0, 1, 2], np.int32)
    sym = np.array([0, 0, 0, 1, 2, 3], np.int32)
    spin = []
    for k in range(nk):
        a = rng.normal(size=(ns, ns)) + 1j * rng.normal(size=(ns, ns))
        spin.append(np.eye(ns) if k < 3 else np.linalg.qr(a)[0])
    plan = CentroidKUnfoldPlan(mesh, layout, irr, sym, perm, wraps,
        rng.random((parents, 3)), np.asarray(spin), 2 if anti else 4, ns)
    psi = (rng.normal(size=(parents, ns, mu, nb))
           + 1j * rng.normal(size=(parents, ns, mu, nb))) / 3
    psi[:, :, ~layout.axis.active_mask] = 0
    psi[..., 7:] = 0
    e = np.tile(np.linspace(-1.0, 1.0, nb), (parents, 1)) + np.arange(parents)[:, None] * .03
    v = np.zeros((parents, nb), bool); v[:, [0, 2, 3]] = True
    c = np.zeros((parents, nb), bool); c[:, [4, 6]] = True
    # Empty parent support exercises exact-zero active-band ranges.
    c[1] = False
    return grid, plan, psi, e, v, c


def numpy_response(grid, plan, psi, e, v, c, t, alpha, complete, real_times):
    """Independent full parent matrices, literal symmetry action and NumPy FFTs."""
    nk, mu, ns = plan.n_full, psi.shape[2], psi.shape[1]
    out = np.zeros((alpha.shape[0], nk, mu, mu), complex)

    def green(weights):
        raw = np.einsum('pamb,pb,pcnb->pmanc', psi, weights, psi.conj())
        partner = np.einsum('pamb,pb,pcnb->pmanc', psi.conj(), weights, psi)
        full = []
        for k in range(nk):
            p, op = int(plan.irr_idx[k]), int(plan.sym_idx[k])
            idx = plan.sym_perm[op]
            good = idx >= 0
            idx = np.maximum(idx, 0)
            anti = op >= plan.n_sym_spatial
            x = (partner if anti else raw)[p][idx][:, :, idx]
            phase = np.exp(2j * np.pi * (plan.L_table[op] @ plan.k_parent_frac[p]))
            if anti:
                phase = phase.conj()
            x = x * phase[:, None, None, None] * phase.conj()[None, None, :, None]
            x = np.where(good[:, None, None, None] & good[None, None, :, None], x, 0)
            u = plan.spin_action_full[k]
            full.append(np.einsum('ab,mbnc,dc->mand', u, x, u.conj()))
        full = np.asarray(full)
        return np.fft.ifftn(full.reshape(grid + full.shape[1:]), axes=(0, 1, 2), norm='ortho')

    vmax, cmin = e[v].max(), e[c].min()
    for j, time in enumerate(t):
        time = time.real if real_times else time
        gv = green(v * np.exp(time * (e - vmax)))
        gc = green(c * np.exp(-(time if real_times else time.conjugate()) * (e - cmin)))
        pair = (gv * gc.conj()).sum(axis=(4, 6)).reshape(nk, mu, mu)
        if complete:
            pair += pair.conj()
        out += alpha[:, j, None, None, None] * pair[None]
    return np.fft.fftn(out.reshape((len(alpha),) + grid + (mu, mu)), axes=(1, 2, 3),
                       norm='ortho').reshape(len(alpha), nk, mu, mu)


@pytest.mark.parametrize('side,ns,anti,n_out', [(2, 1, False, 2), (2, 2, True, 1),
                                             (2, 2, False, 1), (3, 2, True, 2)])
def test_rows_full_and_independent_reference(monkeypatch, side, ns, anti, n_out):
    from ffi import fft as F
    from gw import w_isdf as W
    from gw.minimax_screening import MinimaxNodes
    from runtime import tiles
    if jax.device_count() < side * side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side * side]).reshape(side, side), ('x', 'y'))
    grid, plan, psi, e, v, c = fixture(mesh, ns, anti)
    np_, _, mu, nb = psi.shape
    put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    pm = put(psi, P(None, None, 'x', 'y'))
    pn = put(psi.transpose(0, 3, 1, 2), P(None, 'x', None, 'y'))
    tail = (pm, pn, put(v, P()), put(c, P()), put(e, P()), jnp.asarray(e[v].max()), jnp.asarray(e[c].min()))
    with F.xla_reference():
        for contour, real_times in ((False, True), (True, True), (True, False)):
            t = np.array([.1, .4, 1.1], complex)
            if not real_times:
                t += np.array([.07, -.09, .11]) * 1j
            alpha = np.array([[-.3, .12, -.08], [.11, -.07, .03]], complex)
            if contour:
                alpha += np.array([[.2, -.03, .09], [-.06, .04, .1]]) * 1j
            alpha = alpha[:n_out]
            nodes = MinimaxNodes(jnp.asarray(t), jnp.asarray(alpha[0] if n_out == 1 else alpha))
            args = (nodes, *tail)
            full = W._get_chi_minimax_kernel_face(mesh, grid, 6, n_out, contour,
                (np_, nb, mu, ns), k_unfold_plan=plan)
            value = full(*args)
            expected_full = np.stack([np.asarray(a) for a in value]) if n_out > 1 else np.asarray(value)[None]
            expected = numpy_response(grid, plan, psi, e, v, c, t, alpha, not contour, real_times)
            np.testing.assert_allclose(expected_full, expected, rtol=5e-12, atol=3e-11,
                                       err_msg=f'full/reference contour={contour} real_times={real_times}')
            for tile in (1 << 30, 8192):
                monkeypatch.setattr(tiles, 'TILE_BYTES', tile)
                from gw.subtile_stream import green_operand_program, _with_borrowed_green_faces
                for layout in ('face', 'axis'):
                    placed = green_operand_program(mesh, layout)(pm, pn)
                    prepared = _with_borrowed_green_faces(layout, (pm, pn), placed)
                    kernel = W._get_chi_minimax_kernel_fused(mesh, grid, 6, n_out, contour,
                        (np_, nb, mu, ns), k_unfold_plan=plan, real_times=real_times,
                        layout=layout)
                    value = kernel(nodes, *prepared, *tail[2:])
                    got = np.stack([np.asarray(a) for a in value]) if n_out > 1 else np.asarray(value)[None]
                    np.testing.assert_allclose(got, expected, rtol=5e-12, atol=3e-11)
                    if tile == 8192:
                        assert len(kernel.row_plan.windows) > 1
                    else:
                        assert len(kernel.row_plan.windows) == 1


@pytest.mark.parametrize('platform', ['cpu', 'ROCM'])
def test_charge_factory_dials_do_not_reuse_another_backend(monkeypatch, platform):
    """A reference/native context change must rebind the shared FFT factory."""
    from common import fft_helpers
    from ffi import fft as F
    from ffi import gate
    from gw import w_isdf as W
    monkeypatch.setattr(gate, 'mesh_ffi_platform', lambda mesh: platform)
    monkeypatch.setattr(F, '_MATHDX_DOWN', [])
    monkeypatch.setattr(F, '_KDFT_DOWN', [])
    if jax.device_count() < 4:
        pytest.skip("needs 4 devices")
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ('x', 'y'))
    grid, plan, *_ = fixture(mesh, 1, False)
    def factory(*args, **kwargs):
        return object()

    monkeypatch.setattr(fft_helpers, 'make_kconv_chi_unfold', factory)
    for owner in (lambda: W._charge_stream_kconv(mesh, grid, plan),
                  lambda: W._charge_window_kconv(mesh, grid, plan, plan.n_centroid_packed // 2)):
        W._CHARGE_KCONV.clear()
        native = owner()[0]
        with F.xla_reference():
            reference = owner()[0]
            assert owner()[0] is reference
        assert native is not reference
        assert owner()[0] is native
        # A startup demotion changes the emitted program even when the
        # vendor's broad backend tag stays unchanged. Failure text itself
        # must not cause a new compilation for the same demoted route.
        for flag in (F._MATHDX_DOWN, F._KDFT_DOWN):
            W._CHARGE_KCONV.clear()
            normal = owner()[0]
            flag.append('startup provider probe failed')
            demoted = owner()[0]
            assert demoted is not normal
            flag[0] = 'another diagnostic for the same demotion'
            assert owner()[0] is demoted
            flag.clear()
            assert owner()[0] is normal
    W._CHARGE_KCONV.clear()


# ==========================================================================
# Source: tests/test_w_dyson_price_cpu.py
# ==========================================================================
import pytest

GB = 1e9
_DYSON_N, _DYSON_STACK, _DYSON_P = 20004, 2, 4
#: Pool high-water per rank: before the solve (V and χ) and its two phases.
MEASURED = {
    "relabeled": dict(room=None, base=6.40, build=18.50, lu=19.66),
    "one tile": dict(room=40e9, base=6.40, build=18.50, lu=49.99),
}


@pytest.mark.parametrize("layout", MEASURED)
def test_distributed_w_dyson_prices_its_measured_peak(layout):
    from lxkit import memory
    from gw.w_isdf import dyson_lu_workspace, dyson_route_prices
    m = MEASURED[layout]
    ws = dyson_lu_workspace(_DYSON_N, 2, 2, room=m["room"])
    _, dist = dyson_route_prices(_DYSON_N, _DYSON_STACK, _DYSON_P, memory.Term(), ws)
    priced = dist.bytes() / GB
    measured = max(m["build"], m["lu"])
    # With 1-q C++ transpose scratch (batched_solve_lu_rm), LU holds (2*stack + 2*qc + 2) tiles
    # (V, chi, A, B + one-q A_T, B_T), vendor beside; relabeled is bound by build (3*stack + 6 tiles).
    tile = 16.0 * _DYSON_N * _DYSON_N / _DYSON_P
    assert dist.operands.at(_DYSON_P) == pytest.approx((4 * _DYSON_STACK + 2) * tile)
    assert (3 * _DYSON_STACK + 6) * tile / GB >= m["build"]
    if layout == "one tile":
        assert 0.9 <= measured / priced <= 1.05, (layout, measured, priced)
    else:
        assert priced >= m["build"], (layout, m["build"], priced)


def test_a_build_binds_a_one_q_stack():
    """One q: V, chi and A (3 tiles) plus the q block's 6 exceed the LU's 6, so the xla term
    carries the difference beyond the vendor workspace."""
    from lxkit import memory
    from gw.w_isdf import dyson_lu_workspace, dyson_route_prices
    ws = dyson_lu_workspace(_DYSON_N, 2, 2)
    _, dist = dyson_route_prices(_DYSON_N, 1, _DYSON_P, memory.Term(), ws)
    tile = 16.0 * _DYSON_N * _DYSON_N / _DYSON_P
    assert dist.bytes() == pytest.approx(max(9 * tile, 6 * tile + ws.at(_DYSON_P)))


def test_room_keeps_what_the_solve_holds():
    """The one-tile decision's room leaves out V, chi, A, B and every q's transposed pair but the
    one ``lu_one_tile_bytes`` prices: the 2x2 one-tile point fits 63.4 GB with its contexts."""
    from gw.w_isdf import dyson_room
    from distrib_la.workspace import lu_one_tile_bytes
    contexts = 5.58e9
    room = dyson_room(_DYSON_N, _DYSON_STACK, _DYSON_P, 63.4e9, contexts)
    assert lu_one_tile_bytes(_DYSON_N, 2, 2) <= room
    assert MEASURED["one tile"]["lu"] * GB + contexts <= 63.4e9
    assert room == int(63.4e9 - 16.0 * _DYSON_N * _DYSON_N * (4 * _DYSON_STACK) / _DYSON_P - contexts)


# ==========================================================================
# Source: tests/test_nonnegative_room_cpu.py
# ==========================================================================
import os
from pathlib import Path
import subprocess
import sys


def _controls():
    import runtime  # Install thread policy and source closure before JAX.
    from runtime.source_closure import ensure_source_closure
    ensure_source_closure()
    import importlib
    import json
    import jax
    import numpy as np
    import pytest
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from lxkit import memory

    jax.config.update("jax_enable_x64", True)
    owner = importlib.import_module("distrib_la.nonnegative")
    resolver = importlib.import_module("distrib_la.resolve")
    local = importlib.import_module("distrib_la._one_device")
    mesh = Mesh(np.array(jax.devices("cpu")[:4]).reshape(2, 2), ("x", "y"))
    face, rows = NamedSharding(mesh, P("x", "y")), NamedSharding(mesh, P("x"))
    monkeypatch = pytest.MonkeyPatch()
    # Only the leg's route table is substituted; the real Plan, redistribution,
    # principal-pivot programs and LU math run on the virtual CPU mesh.
    monkeypatch.setattr(resolver, "mesh_platform", lambda _mesh: "ROCM")
    monkeypatch.setattr(local, "mesh_platform", lambda _mesh: "ROCM")
    original = owner.plan
    decisions = []

    def route(*args, **kwargs):
        assert kwargs["budget_bytes"] is not None and kwargs["budget_bytes"] >= 0
        result = original(*args, **kwargs)
        assert result.backend == "one_device"
        decisions.append(int(kwargs["budget_bytes"]))
        return result

    monkeypatch.setattr(owner, "plan", route)
    errors = []
    for budget in (128 << 20, 64 << 20):
        memory.set_budget(budget)
        for n in (2, 7):
            # Low-symmetry nodes may have one free variable per centroid.
            # The shared room-only LU policy still admits a fitting matrix;
            # a generic backup tag must not veto it after route admission.
            memory.set_nmu(n)
            rng = np.random.default_rng(31+n)
            matrix = rng.normal(size=(2*n, n))
            a = matrix.T @ matrix + np.eye(n)*.2
            truth = rng.random(n)
            truth[::2] = 0.
            dual = np.where(truth == 0., .5+rng.random(n), 0.)
            b = a @ truth - dual
            padded = n + n % 2
            expected = np.pad(truth, (0, padded-n))
            for scale in (1e-8, 1., 1e8):
                aa = jax.device_put(np.pad(a*scale, ((0, padded-n), (0, padded-n))), face)
                bb = jax.device_put(np.pad(b*scale, (0, padded-n)), rows)
                answer = owner.solve_nonnegative_quadratic(aa, bb, mesh=mesh, n_logical=n)
                np.testing.assert_allclose(answer, expected, rtol=2e-11, atol=2e-12)
                assert answer.sharding.is_equivalent_to(rows, 1)
                assert np.all(np.asarray(answer)[expected == 0] == 0)
                errors.append(float(np.max(np.abs(np.asarray(answer)-expected))))
    assert min(decisions[:6]) > max(decisions[6:])  # Current room reaches each new call.
    # A changed live set must select the real mesh provider instead of
    # retaining an oversized whole-matrix executable. Compare actual
    # compiled principal programs, then put the room between their prices.
    monkeypatch.setattr(owner, "plan", original)
    memory.set_budget(64 << 20)
    n = 512
    h = jax.device_put(np.eye(n), face)
    c = jax.device_put(np.linspace(.5, 1.5, n), rows)
    free = jax.device_put(np.ones(n, dtype=bool), rows)
    operands = (h, c, free)
    linear = original("solve_lu", mesh, backend="distributed", n=n,
                      batched_route="auto", budget_bytes=64 << 20)
    whole = owner._programs(mesh, n, n, linear)
    _, local_price = owner._lower(whole[1], operands, mesh, 'test whole', linear=linear)
    distributed = original("solve_lu", mesh, backend="native2d", n=n, batched_route="auto")
    faces = owner._programs(mesh, n, n, distributed)
    _, face_price = owner._lower(faces[1], operands, mesh, 'test face', linear=distributed)
    assert 0 < face_price.bytes() < local_price.bytes()
    room = (face_price.bytes() + local_price.bytes()) / 2
    monkeypatch.setattr(memory, "room", lambda **kwargs: room)
    selected = []
    lower = owner._lower
    def observe(*args, **kwargs):
        result = lower(*args, **kwargs)
        selected.append(kwargs['linear'].backend)
        return result
    monkeypatch.setattr(owner, "_lower", observe)
    solve, *_ = owner._principal(mesh, n, n, linear, operands, whole)
    np.testing.assert_allclose(solve(*operands), np.asarray(c), rtol=0, atol=1e-12)
    assert selected == ['one_device', 'native2d']
    print(json.dumps(dict(cases=len(errors), max_absolute_error=max(errors),
                          budgets=decisions, output_layout="P(x)",
                          centroid_scale_principal_route_admitted=True,
                          compiled_whole_matrix_over_room_uses_mesh=True,
                          local_program_bytes=local_price.bytes(),
                          mesh_program_bytes=face_price.bytes(), fallback_room=room)))


def test_nonnegative_room_route_and_compiled_capacity_on_p4_cpu():
    root = Path(__file__).parents[2]
    pp = os.pathsep.join(
        p for p in (str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")) if p
    )
    env = dict(os.environ, PYTHONPATH=pp, JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_force_host_platform_device_count=4", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--controls"],
                            cwd=root, env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"compiled_whole_matrix_over_room_uses_mesh": true' in result.stdout


# ==========================================================================
# Source: tests/test_ordered_density_scale_cpu.py
# ==========================================================================
import numpy as np


def test_ordered_density_multiplet_and_face_order():
    import jax.numpy as jnp
    from gw.tangential_pencil import join_vectors, split_vectors
    from gw.tangential_reduction import _ordered_density_scale

    rng = np.random.default_rng(811)
    nodes = np.array([.4+1j, .4+1j, .8+1j, .8+1j, .8+1j, .8+1j, -1j, -1j])
    n, side = len(nodes), len(nodes)+2
    live = np.r_[np.ones(side-1, bool), False]
    def random(shape): return rng.normal(size=shape)+1j*rng.normal(size=shape)
    v, ow, ov = (random((12, side)) for _ in range(3))
    a = np.linspace(.1, 4., len(v))[:, None]
    # Original line outputs at columns 3 and 4 form one singular multiplet,
    # directly across the cut between two finite face tiles.
    tangent = np.linalg.qr(random((len(v), 2)))[0]
    ix = np.array([3, 4])
    ow[:, ix] = tangent - nodes[ix]*ov[:, ix]
    v[:, -1] = ow[:, -1] = ov[:, -1] = 0.

    def scales(p):
        def packed(x): return join_vectors((jnp.asarray(x[..., :n]), jnp.asarray(x[..., n:])), p)
        hv, hw = (abs(v)**2).sum(axis=0), (abs(a*v)**2).sum(axis=0)
        result = _ordered_density_scale(packed(hv[None]), packed(hw[None]), packed(ow[None]),
            packed(ov[None]), jnp.asarray(nodes[None]), jnp.asarray(live[None, :n]),
            jnp.asarray(live[None, n:]), p)
        return np.concatenate(split_vectors(result, (n, side-n), p), axis=-1)[0]

    original = scales(1)
    assert original[-1] == 0
    np.testing.assert_allclose(original[[3, 6]], original[[4, 7]], rtol=2e-13)
    for group in (ix, np.array([6, 7])):
        unitary = np.linalg.qr(random((2, 2)))[0]
        for x in (v, ow, ov): x[:, group] = x[:, group]@unitary
    for p in (1, 2): np.testing.assert_allclose(scales(p), original, rtol=2e-13, atol=2e-13)


# ==========================================================================
# Phase-3 Coulomb Routing, Ordered-Pair Dyson, Self-Certified rSVD & CUDA LHS
# ==========================================================================

def test_coulomb_algebra_nq1_supercell_whole_mesh_and_room_exhausted():
    from unittest.mock import patch
    import distrib_la
    from gw import response_bank as rb

    class _FakeCudaDevice:
        def __init__(self, idx):
            self.id = idx
            self.platform = "gpu"
            self.device_kind = "NVIDIA A100-SXM4-80GB"
            self.client = SimpleNamespace(platform="gpu", platform_version="cuda 12.4")

    class _FakeMesh16:
        axis_names = ("x", "y")
        shape = {"x": 4, "y": 4}
        size = 16
        devices = np.array([_FakeCudaDevice(i) for i in range(16)], dtype=object).reshape(4, 4)

    # _quantize_room must preserve RoomExhausted intact (never strip to int 0).
    ex = distrib_la.RoomExhausted("test_stage", 100, 100)
    assert rb._quantize_room(ex) is ex

    mesh16 = _FakeMesh16()
    n, room = 12000, 55 * (1 << 30)
    fake_mesh_plan = SimpleNamespace(
        backend="cusolvermp", is_native=False, capacity_refusal=None,
        mesh=mesh16, op="eigh", budget_bytes=None, price_only=False,
        batched=lambda x, **kw: x,
    )

    def _fake_plan(op, mesh_xy, *, backend="auto", n=None, batched_route=None,
                   budget_bytes=None, price_only=False):
        if budget_bytes == 0 and price_only:
            return fake_mesh_plan
        return SimpleNamespace(
            backend="one_device", is_native=False, capacity_refusal=None,
            mesh=mesh_xy, op=op, budget_bytes=budget_bytes, price_only=price_only,
            admits_local_batch=lambda *a, **kw: (True, "fits"),
            batched=lambda x, **kw: x,
        )

    def _fake_checked(fn, mesh, out_shardings, in_shardings=None,
                      compiler_options=None, donate_argnums=()):
        return SimpleNamespace(fn=fn, compiler_options=compiler_options)

    def _fake_proposal(mesh_xy, shape, dtype):
        nb_s, m_s = int(shape[0]), int(shape[-1])
        share = -(-nb_s // int(mesh_xy.size))
        return int(share * 4 * m_s * m_s * int(np.dtype(dtype).itemsize))

    with (
        patch.object(distrib_la, "eigh_stack_proposal", side_effect=_fake_proposal),
        patch.object(distrib_la, "plan", side_effect=_fake_plan),
        patch.object(distrib_la, "checked_program", side_effect=_fake_checked),
        patch("dataclasses.replace", side_effect=lambda obj, **kw: obj),
        patch.object(rb, "NamedSharding", side_effect=lambda m, p: (m, p)),
    ):
        for layout_name in ("local", "distributed"):
            rb._coulomb_algebra_cached.cache_clear()
            prog = rb._coulomb_algebra_cached(mesh16, n, n, layout_name, room, nb=1)
            assert not isinstance(prog, rb._LocalCoulombProgram)
            assert getattr(prog, "eigh_plan", None) is fake_mesh_plan
            assert getattr(prog, "dense_layout", None) == "distributed"
            assert prog.compiler_options == {
                "xla_gpu_enable_latency_hiding_scheduler": True,
                "xla_gpu_experimental_parallel_collective_overlap_limit": 2}
    rb._coulomb_algebra_cached.cache_clear()


def test_dyson_ordered_pair_kernel_noncentrosymmetric_parity():
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la
    from gw import response_bank as rb
    from gw.w_isdf import dyson_sym_pair

    mesh = _mesh()
    rng = np.random.default_rng(2026)
    n, pref = 16, -0.25
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    for nb in (1, 2, 3, 4):
        H_np = np.zeros((nb, n, n), dtype=np.complex128)
        chi_p_np = np.zeros((nb, n, n), dtype=np.complex128)
        dchi_p_np = np.zeros((nb, n, n), dtype=np.complex128)
        chi_m_np = np.zeros((nb, n, n), dtype=np.complex128)
        dchi_m_np = np.zeros((nb, n, n), dtype=np.complex128)
        for q in range(nb):
            # Non-centrosymmetric complex-Hermitian V(q) != V(-q) = conj(V(q)) with cond(V)=1e8
            u, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
            eigs = np.geomspace(1.0, 1e-8, n)
            H_np[q] = (u * np.sqrt(eigs)[None, :]) @ u.conj().T
            # Magnetic broken-TRS chi(+q) != chi(-q)^T
            chi_p_np[q] = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.05
            dchi_p_np[q] = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.05
            chi_m_np[q] = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.05
            dchi_m_np[q] = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.05

        held = distrib_la.batch_layout(jax.device_put(jnp.asarray(H_np), face_sh), mesh)
        kern = rb._dyson_ordered_pair_kernel(mesh, n, pref, nb)
        (wc_p, dw_p), (wc_m, dw_m) = kern(
            held,
            jax.device_put(jnp.asarray(chi_p_np), face_sh),
            jax.device_put(jnp.asarray(dchi_p_np), face_sh),
            jax.device_put(jnp.asarray(chi_m_np), face_sh),
            jax.device_put(jnp.asarray(dchi_m_np), face_sh),
        )
        mm = lambda a, b: a @ b
        ref_wp, ref_dwp = dyson_sym_pair(jnp.asarray(H_np), jnp.asarray(chi_p_np), jnp.asarray(dchi_p_np),
                                         n=n, pref=pref, mm=mm, solve=jnp.linalg.solve)
        ref_wm, ref_dwm = dyson_sym_pair(jnp.asarray(H_np), jnp.asarray(chi_m_np), jnp.asarray(dchi_m_np),
                                         n=n, pref=pref, mm=mm, solve=jnp.linalg.solve)
        for got, ref in ((wc_p, ref_wp), (dw_p, ref_dwp), (wc_m, ref_wm), (dw_m, ref_dwm)):
            arr = np.asarray(jax.device_get(got))
            assert float(np.max(np.abs(arr[:nb] - np.asarray(ref)))) < 1e-13
            if nb < 4:
                assert float(np.max(np.abs(arr[nb:]))) == 0.0


def test_rsvd_self_certified_batch_and_face_high_dr_and_takagi_parity():
    from unittest.mock import patch
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh()
    rng = np.random.default_rng(123)
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    col_ext = lambda r: max(2, int(-(-r // 2) * 2))

    # 1. Slow-decay Takagi complex-symmetric W = W^T (both batch and face).
    n, cap, tau, nb_real = 128, 16, 1e-3, 3
    W_np = np.zeros((4, n, n), dtype=np.complex128)
    for q in range(nb_real):
        u, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        W_np[q] = (u * (0.88 ** np.arange(n))[None, :]) @ u.T
    W_b = jax.device_put(jnp.asarray(W_np), batch_sh)
    W_f = jax.device_put(jnp.asarray(W_np[:nb_real]), face_sh)
    ep = distrib_la.plan("eigh", mesh, n=n, backend="off")
    Q_ref, S_ref = distrib_la.right_singular_vectors(
        W_b, tau, eigh_plan=ep, column_extent=col_ext, multiplet_tol=1e-6, real_rows=nb_real, max_rank=cap)
    Q_ref_h = np.asarray(jax.device_get(Q_ref))
    for W_in, r_rows in ((W_b, nb_real), (W_f, None)):
        Q_got, S_got = td._randomized_right_singular_vectors(
            W_in, tau, eigh_plan=ep, column_extent=col_ext, multiplet_tol=1e-6, real_rows=r_rows, max_rank=cap)
        Q_got_h = np.asarray(jax.device_get(Q_got))
        for q in range(nb_real):
            c = len(S_got[q])
            assert c == len(S_ref[q])
            assert float(np.max(np.abs(S_got[q] - S_ref[q]))) < 1e-12
            p_got = Q_got_h[q, :, :c] @ Q_got_h[q, :, :c].conj().T
            p_ref = Q_ref_h[q, :, :c] @ Q_ref_h[q, :, :c].conj().T
            assert float(np.linalg.norm(p_got - p_ref)) < 1e-12

    # 2. High-dynamic-range spectrum (n=256, s_min=1.5e-4): ZERO fallback in BOTH batch and face modes!
    n2, cap2 = 256, 20
    W2_np = np.zeros((4, n2, n2), dtype=np.complex128)
    V2_true = np.zeros((4, n2, cap2), dtype=np.complex128)
    S2_true = np.zeros((4, cap2), dtype=np.float64)
    for q in range(4):
        u, _ = np.linalg.qr(rng.standard_normal((n2, n2)) + 1j * rng.standard_normal((n2, n2)))
        s = np.concatenate([np.geomspace(1.0, 1.5e-4, cap2), np.geomspace(1e-5, 1e-10, n2 - cap2)])
        W2_np[q] = (u * s[None, :]) @ u.T
        V2_true[q] = u[:, :cap2].conj()
        S2_true[q] = s[:cap2]
    ep2 = distrib_la.plan("eigh", mesh, n=n2, backend="off")
    with patch.object(distrib_la, "right_singular_vectors", side_effect=AssertionError("Unexpected fallback!")):
        for W_in, r_rows in (
            (jax.device_put(jnp.asarray(W2_np), batch_sh), 4),
            (jax.device_put(jnp.asarray(W2_np), face_sh), None),
        ):
            Q2, S2 = td._randomized_right_singular_vectors(
                W_in, 1e-4, eigh_plan=ep2, column_extent=col_ext, multiplet_tol=1e-6, real_rows=r_rows, max_rank=cap2)
            Q2_h = np.asarray(jax.device_get(Q2))
            for q in range(4):
                c = len(S2[q])
                assert c == cap2
                assert float(np.max(np.abs(S2[q] - S2_true[q]))) < 1e-12
                p_got = Q2_h[q, :, :c] @ Q2_h[q, :, :c].conj().T
                p_true = V2_true[q] @ V2_true[q].conj().T
                # At n=256 and s_min=1.5e-4, even exact np.linalg.svd has ~1.4e-12
                # projector error (vs ~6e-9 for Gram-squaring eigh(W^H W)).
                assert float(np.linalg.norm(p_got - p_true)) < 5e-12


def test_cuda_lhs_compiler_options_and_traced_panel_matmul():
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la

    mesh = _mesh()

    class _Dev:
        def __init__(self, idx, plat, ver):
            self.id = idx
            self.platform = plat
            self.client = SimpleNamespace(platform=plat, platform_version=ver)

    class _M:
        def __init__(self, px, py, plat, ver):
            self.axis_names = ("x", "y")
            self.shape = {"x": px, "y": py}
            self.size = px * py
            self.devices = np.array([_Dev(i, plat, ver) for i in range(px * py)], dtype=object).reshape(px, py)

    assert distrib_la.cuda_lhs_compiler_options(_M(2, 2, "gpu", "cuda 12.4")) == {
        "xla_gpu_enable_latency_hiding_scheduler": True,
        "xla_gpu_experimental_parallel_collective_overlap_limit": 2}
    assert distrib_la.cuda_lhs_compiler_options(_M(1, 1, "gpu", "cuda 12.4")) is None
    assert distrib_la.cuda_lhs_compiler_options(_M(2, 2, "gpu", "rocm 6.2")) is None
    assert distrib_la.cuda_lhs_compiler_options(mesh) is None

    rng = np.random.default_rng(55)
    n = 16
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    A_np = rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))
    B_np = rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))
    w_np = rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))
    A = jax.device_put(jnp.asarray(A_np), face_sh)
    B = jax.device_put(jnp.asarray(B_np), face_sh)
    W = jax.device_put(jnp.asarray(w_np), NamedSharding(mesh, P()))

    @jax.jit
    def outer_traced(x, y, wt):
        return distrib_la.panel_matmul(
            x, y, mesh=mesh, panel_bytes=16 * n * 4, weights=wt,
            compiler_options={"xla_gpu_enable_latency_hiding_scheduler": True})

    C = outer_traced(A, B, W)
    ref = np.einsum("qmk,qk,qkn->qmn", A_np, w_np, B_np)
    assert float(np.max(np.abs(np.asarray(jax.device_get(C)) - ref))) < 1e-13
    # Eager compiler_options=False also succeeds cleanly.
    C2 = distrib_la.panel_matmul(A, B, mesh=mesh, panel_bytes=16 * n * 4, compiler_options=False)
    assert float(np.max(np.abs(np.asarray(jax.device_get(C2)) - (A_np @ B_np)))) < 1e-13


def test_minimax_deterministic_host_finalization_and_rcond_continuity():
    """Nonzero-error pencil sources must finalize via deterministic CPU host_pencils
    and _project must handle ill-conditioned upper-triangular R without a cliff."""
    from minimax import complex_response as cr

    # 1. _resolved returns False for any nonzero sigma_error (even 1e-16), True only at 0.0.
    s_test = np.geomspace(1.0, 1.0e-12, 20)
    assert not cr._resolved(SimpleNamespace(sigma_error=8.0 * np.finfo(float).eps), s_test, 10)
    assert not cr._resolved(SimpleNamespace(sigma_error=1.0e-30), s_test, 10)
    assert cr._resolved(SimpleNamespace(sigma_error=0.0), s_test, 10)

    # 2. Two noisy GPU-like pencil sources produce bit-identical times and coefficient mass
    #    matching deterministic host_pencils.
    z = np.array([0.64 + 0.19j, 0.85 + 0.22j])
    poles = cr._poles(z)
    ref_times, ref_fits = cr._shared_times(0.4, 2.0, poles, tol=1.0e-5, capacity=48)
    assert ref_times is not None

    class _NoisyPencil:
        sigma_error = 8.0 * np.finfo(float).eps

        def __init__(self, seed):
            self._rng = np.random.default_rng(seed)

        def __call__(self, zps, size, columns, steps):
            for s, shift in cr.host_pencils(zps, size, columns, steps, rank=48):
                noise_s = s * (1.0 + 1.0e-12 * self._rng.standard_normal(s.shape))
                noise_sh = shift + 1.0e-12 * (
                    self._rng.standard_normal(shift.shape)
                    + 1j * self._rng.standard_normal(shift.shape))
                yield noise_s, noise_sh

    t1, f1 = cr._shared_times(0.4, 2.0, poles, tol=1.0e-5, pencil=_NoisyPencil(1), capacity=48)
    t2, f2 = cr._shared_times(0.4, 2.0, poles, tol=1.0e-5, pencil=_NoisyPencil(2), capacity=48)
    np.testing.assert_array_equal(t1, ref_times)
    np.testing.assert_array_equal(t2, ref_times)
    for fa, fb, fr in zip(f1, f2, ref_fits):
        np.testing.assert_array_equal(fa[2], fr[2])
        np.testing.assert_array_equal(fb[2], fr[2])

    # 3. _project stays smooth and finite when candidate times are nearly collinear
    #    (rcond crosses 1e-9 into gelsd fallback).
    times_near_dup = np.concatenate([ref_times, ref_times[:1] * (1.0 + 1.0e-10)])
    proj = cr._project(0.4, 2.0, poles[0], times_near_dup)
    assert proj is not None
    assert np.isfinite(proj[0]).all() and np.isfinite(proj[1]).all() and np.isfinite(proj[2]).all()
    assert float(proj[1][0]) < 1.0e-4


def test_rsvd_cert_width_odd_cap_and_multiplet_extension():
    """_rsvd_cert_width must cover full cap for odd caps (e.g. cap=69, ell=103) and
    certify multiplet extensions cleanly."""
    from gw import tangential_directions as td

    # Exact bijection k_cert == cap for every cap in 1..200 (including odd cap=69).
    for cap in range(1, 201):
        ell = cap + max(32, cap // 2)
        assert td._rsvd_cert_width(ell) == cap, f"cap={cap}, ell={ell}"
    assert td._rsvd_cert_width(103) == 69
    assert td._rsvd_cert_width(101) == 67

    # Direct verification on an odd cap=69 (N=256 > 2*ell) with a degenerate pair straddling cap
    # in BOTH batch mode (ell=103 exact) and face mode (ell=104 padded to mesh LCM).
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la
    from unittest.mock import patch

    mesh = _mesh()
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(769)
    n, cap = 256, 69
    u, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    # Place a degenerate doublet at indices 68 and 69 (straddling cap=69) above cutoff,
    # followed by a sharp drop so randomized SVD must certify k_cert >= 69 without fallback.
    s = np.concatenate([
        np.geomspace(1.0, 2.0e-3, cap - 1),
        np.array([1.0e-3, 1.0e-3 * (1.0 - 1.0e-11)]),
        np.geomspace(1.0e-6, 1.0e-10, n - cap - 1),
    ])
    W_np = np.broadcast_to(((u * s[None, :]) @ u.T)[None, :, :], (4, n, n)).copy()
    ep = distrib_la.plan("eigh", mesh, n=n, backend="off")
    with patch.object(distrib_la, "right_singular_vectors", side_effect=AssertionError("Unexpected fallback!")):
        for sh, r_rows in ((batch_sh, 4), (face_sh, None)):
            Q, S = td._randomized_right_singular_vectors(
                jax.device_put(jnp.asarray(W_np), sh), 1.0e-4,
                eigh_plan=ep, column_extent=lambda c: n, multiplet_tol=1.0e-6,
                real_rows=r_rows, max_rank=cap)
            # Doublet straddling cap=69 is kept intact (rank 70, both members within 1e-11 of 1e-3).
            assert len(S[0]) == cap + 1
            assert float(np.max(np.abs(S[0] - s[:cap + 1]))) < 1.0e-11
            Q_h = np.asarray(jax.device_get(Q))[0, :, :cap + 1]
            V_true = u[:, :cap + 1].conj()
            assert float(np.linalg.norm(Q_h @ Q_h.conj().T - V_true @ V_true.conj().T)) < 1.0e-11


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_nonnegative_room_cpu.py
if __name__ == "__main__" and "--controls" in sys.argv:
    _controls()
