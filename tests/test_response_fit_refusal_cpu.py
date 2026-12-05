"""A W bank sample with no accepted complex-time rule refuses by name.

At wide QP windows the tangential resolver raises its top line site with the
highest Sigma read, and one line sample's complex-time fit over the whole
chi0 interval stops passing the coefficient-mass gate (NiO, CONV_NIO T6:
interval [0.3162, 27.858] Ry, height 2.6 eV, rel_tol 1e-8: 67.0 eV passes,
71.89 eV, the window-152 top site, is refused; that fit takes minutes, so
the cell here forces the same gate with a tight mass bound on a short
interval). The refusal names the sample in eV, the gate that refused it and
the deck key that avoids it (``GATE tangential_response_fit``,
``sigma_w_support_sites_ev``); the same sample under the bank's own gate
builds its rule as before.

Host-side rule construction, no device code: a CPU unit cell, exempt from
the four-GPU rule under its unit-and-CPU-cell clause.
"""
import pytest

RY = 13.605693122994


def _tree(**gate):
    import numpy as np
    from ffi import _services
    _services.ensure_on_path()
    import minimax
    z = np.asarray([(10.0 + 2.6j) / RY])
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
