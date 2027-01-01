"""W from samples on the imaginary axis (``gw.band_tail_samples``) against closed forms and dense sums."""
from types import SimpleNamespace

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from common.units import RYD_TO_EV                               # noqa: E402
from gw import band_tail_algebra as algebra                      # noqa: E402
from gw import band_tail_samples as bts                          # noqa: E402
from solvers.moment_tail import local_ops                        # noqa: E402

EV = 1.0 / RYD_TO_EV
#: Largest error of the closure of the omitted internal states in the dense model below (mean of two bounds).
CLOSURE_ERROR = 2.0e-3


def test_frequencies_and_energies_are_the_fixed_ones():
    """80 Ry: zero and a geometric series from 4 eV to 0.4 cutoffs; energies from 5 eV to 1.08 cutoffs."""
    rule = bts.sample_rule(80.0)
    assert np.allclose(rule.nodes / EV, [0.0, 4.0, 8.74, 19.10, 41.73, 91.19, 199.25, 435.38], atol=0.01)
    assert np.allclose(rule.energies / EV, [5.21, 7.05, 11.82, 22.53, 46.51, 102.36, 246.33, 743.49], atol=0.02)
    assert rule.n_energy == 5 and rule.ceiling is None and np.isclose(rule.window / EV, 2.7)
    wide = bts.sample_rule(80.0, 5.0, poles=True)
    assert wide.n_energy == 7 and np.isclose(wide.ceiling / EV, 7.5) and wide.energies[0] > wide.ceiling
    assert 5.0e2 < bts.condition(rule) < 8.0e2
    # The weights invert the values of the energies at the frequencies.
    value = rule.energies[None] ** 2 / (rule.energies[None] ** 2 + rule.nodes[:, None] ** 2)
    assert np.allclose(rule.weights @ value, np.eye(len(rule.nodes)), atol=1.0e-9)
    with pytest.raises(ValueError, match="GATE w_imaginary_samples_cutoff"):
        bts.sample_rule(1.0)


def _line(rule, w, distance):
    """``sum_p D_p g_p / (2 (g_p + X))`` of one excitation ``w`` sampled at the frequencies."""
    d = rule.weights @ (w * w / (w * w + rule.nodes**2))
    return float(np.sum(d * rule.energies / (2.0 * (rule.energies + distance))))


@pytest.mark.parametrize("w_ev", [5.3, 8.0, 20.0, 60.0, 200.0, 700.0, 1000.0])
def test_an_excitation_inside_the_range_is_interpolated(w_ev):
    """Its line ``w / (2 (w + X))`` comes out to 1 % for every distance of the window, exactly at X = 0."""
    rule, w = bts.sample_rule(80.0), w_ev * EV
    assert abs(_line(rule, w, 0.0) / 0.5 - 1.0) < 1.0e-11        # the frequency zero is a sample
    for x_ev in (-2.5, -1.0, 1.0, 2.5, 10.0, 40.0):
        exact = w / (2.0 * (w + x_ev * EV))
        assert abs(_line(rule, w, x_ev * EV) / exact - 1.0) < 1.0e-2, (w_ev, x_ev)


@pytest.mark.parametrize("n", [10, 12, 16])
def test_more_samples_are_fitted_and_change_little(n):
    """The energies stay the eight of the range; the fit neither grows in norm nor loses the excitations of the range."""
    base, rule = bts.sample_rule(80.0), bts.sample_rule(80.0, n=n)
    assert len(rule.nodes) == n and rule.weights.shape == (8, n) and np.array_equal(rule.energies, base.energies)
    # The square inverse of as many energies as samples grows fast with their number; the fit does not.
    assert np.abs(rule.weights).sum(axis=1).max() < 1.5 * np.abs(base.weights).sum(axis=1).max()
    square = np.linalg.inv(bts.markov_energies(rule.nodes, 5.0 * EV, 1.08 * 80.0)[None] ** 2 / (
        bts.markov_energies(rule.nodes, 5.0 * EV, 1.08 * 80.0)[None] ** 2 + rule.nodes[:, None] ** 2))
    assert np.abs(square).sum(axis=1).max() > 3.0 * np.abs(rule.weights).sum(axis=1).max()
    eta, x = 0.25 * EV, np.array([-2.7, -1.0, 0.0, 2.7, 30.0]) * EV
    grown = bts.amplification(rule, -x, np.zeros(len(x), bool), eta) / bts.amplification(base, -x, np.zeros(len(x), bool), eta)
    assert grown.max() < 1.4, grown
    for w_ev in (5.3, 8.0, 20.0, 60.0, 200.0, 700.0):
        w = w_ev * EV
        for x_ev in (-2.5, -1.0, 0.0, 1.0, 2.5, 10.0, 40.0):
            exact = w / (2.0 * (w + x_ev * EV))
            assert abs(_line(rule, w, x_ev * EV) / exact - 1.0) < (3.0e-2 if x_ev < 0.0 else 8.0e-3), (n, w_ev, x_ev)


def test_amplification_of_sample_errors():
    """One for internal states that cannot be reached, below 20 at the end of the window (2.7 eV inside)."""
    rule, eta = bts.sample_rule(80.0), 0.25 * EV
    x = np.array([2.7, 2.0, 1.0, 0.0, -1.0, -10.0, -100.0]) * EV          # E - e_m of an empty internal state
    a = bts.amplification(rule, x, np.zeros(len(x), bool), eta)
    assert np.all(a[3:] < 1.05) and 15.0 < a[0] < 20.0 and 6.0 < a[1] < 10.0 and 2.0 < a[2] < 3.5, a
    # A filled internal state at the mirrored energy reads the samples with the same weights up to the sign.
    assert np.allclose(bts.line_weights(rule, -x, np.ones(len(x), bool), eta), -bts.line_weights(rule, x, np.zeros(len(x), bool), eta))


def test_an_excitation_below_the_lowest_energy_is_not():
    """3.5 eV seen from a state 2.5 eV inside its band: the fixed energies miss it by more than 10 %."""
    rule, w, x = bts.sample_rule(80.0), 3.5 * EV, -2.5 * EV
    assert abs(_line(rule, w, x) / (w / (2.0 * (w + x))) - 1.0) > 0.1


def test_line_weights_are_those_of_broadened_poles():
    rule, eta = bts.sample_rule(80.0), 0.25 * EV
    x = np.linspace(-2.5, 30.0, 27) * EV
    for w_ev in (6.0, 15.0, 90.0, 400.0):
        w = w_ev * EV
        samples = w * w / (w * w + rule.nodes**2)
        for filled in (False, True):
            got = bts.line_weights(rule, x, np.full(x.shape, filled), eta).T @ samples
            # An empty internal state: (w/2) Re 1/(E - e - w + i eta); a filled one: (w/2) Re 1/(E - e + w - i eta).
            exact = (0.5 * w / (x + w - 1.0j * eta)).real if filled else (0.5 * w / (x - w + 1.0j * eta)).real
            inside = x < 2.5 * EV if not filled else x > -2.5 * EV                # the off-resonant side and the window
            assert np.abs(got - exact)[inside].max() < 3.0e-3 * np.abs(exact)[inside].max(), (w_ev, filled)


def test_exponentials_give_the_response_of_every_transition():
    rule = bts.sample_rule(80.0)
    lowest, highest = 0.6 * EV, 45.0 * EV
    tau, c, error = bts.exponential_rule(rule.nodes, lowest, highest)
    assert tau[0] == 0.0 and np.all(np.diff(tau) > 0.0) and error < 2.0e-6
    x = lowest * (highest / lowest) ** np.random.default_rng(3).random(500)
    got = np.exp(-x[:, None] * tau[None]) @ c.T
    exact = x[:, None] / (x[:, None] ** 2 + rule.nodes[None] ** 2)
    assert np.abs(got / exact - 1.0).max() < 3.0e-6
    # A frequency off by 10 % is seen: the same sums against the response at the shifted frequency.
    shifted = rule.nodes * np.where(np.arange(len(rule.nodes)) == 3, 1.1, 1.0)
    wrong = x[:, None] / (x[:, None] ** 2 + shifted[None] ** 2)
    assert np.abs(got / wrong - 1.0)[:, 3].max() > 1.0e-2


def test_window_fit_returns_value_and_slope_and_ends_flat():
    grid = 1.0 + 0.5 * np.cos(np.pi * (np.arange(5) + 0.5) / 5)
    f = lambda e: 0.3 - 0.7 * e + 0.2 * e**2 - 0.05 * e**3 + 0.01 * e**4
    energy = np.array([[0.62, 1.0, 1.37], [1.509, 1.6, 0.2]])
    value, slope = bts.window_fit(energy, f(grid)[:, None, None] * np.ones((1, 2, 3)), grid, 1.0)
    inside = np.abs(energy - 1.0) <= 0.51
    d = -0.7 + 0.4 * energy - 0.15 * energy**2 + 0.04 * energy**3
    assert np.allclose(value[inside], f(energy)[inside], atol=1.0e-12)
    assert np.allclose(slope[inside], d[inside], atol=1.0e-11)
    assert np.allclose(value[~inside], [f(1.51), f(0.49)], atol=1.0e-12) and np.all(slope[~inside] == 0.0)


def _model(seed=0, n=6, n_low=0):
    """Fields ``h``, stored response ``X(i u)`` between centroids and exact tail response in the frame."""
    rng = np.random.default_rng(seed)
    rule = bts.sample_rule(80.0, poles=n_low > 0)
    a = rng.standard_normal((n, n)) + 1.0j * rng.standard_normal((n, n))
    v = a @ a.conj().T + n * np.eye(n)
    h = np.linalg.cholesky(v)
    def pairs(count, low, high):
        b = 0.25 * (rng.standard_normal((count, n)) + 1.0j * rng.standard_normal((count, n)))
        return b, low * (high / low) ** rng.random(count)
    stored, tail = pairs(30, 0.3, 3.0), pairs(40, 3.5, 60.0)
    def response(bx, u):
        b, x = bx
        return np.einsum("im,i,in->mn", b.conj(), x / (x**2 + u**2), b)
    return rule, h, v, stored, tail, response


def test_samples_stage_inverts_the_sum_of_both_responses(monkeypatch):
    """With the exact response of the omitted bands in the place of the closure: S = (1 + K)^-1 K, and V~."""
    rule, h, v, stored, tail, response = _model()
    n, g_s, edge = h.shape[0], 2.0, 3.5
    factor, nodes = 2.0 * g_s / edge, tuple(float(u) / edge for u in rule.nodes)
    k_stored = [2.0 * g_s * response(stored, u) for u in rule.nodes]
    k_tail = [2.0 * g_s * response(tail, u) for u in rule.nodes]
    monkeypatch.setattr(algebra, "omitted_moments", lambda ops, c, s, h_sub, unit, **kw: ([None] * 4, None, None, None))
    monkeypatch.setattr(algebra, "fourth_moment", lambda *a, **k: None)
    # The stage multiplies what the closure returns by 2 g_s / edge.
    monkeypatch.setattr(algebra, "response_mean", lambda ops, m, regular, *, nodes: [
        jax.numpy.asarray(k[None] / factor) for k in k_tail])
    # K_stored = 2 g_s h^+ X h, so X between centroids is h^-+ K_stored h^-1 / (2 g_s).
    h_inv = np.linalg.inv(h)
    between = [h_inv.conj().T @ k @ h_inv / (2.0 * g_s) for k in k_stored]
    operands = [*([None] * 8), jax.numpy.asarray(h[None]), jax.numpy.asarray(v[None]), None, None,
                *(jax.numpy.asarray(x[None]) for x in between)]
    one = tuple(tuple(float(x) for x in row) for row in np.eye(len(nodes)))
    kept, again = list(operands), list(operands)
    out = bts.samples_stage(local_ops(), operands, n_sets=1, g_s=g_s, edge=edge, first=1.0, nodes=nodes,
                            weights=one, with_v=True)
    for a in range(len(nodes)):
        k = k_stored[a] + k_tail[a]
        exact = np.linalg.solve(np.eye(n) + k, k)
        got = np.asarray(([out["weak"]] + out["change"])[a][0])
        assert np.abs(got - exact).max() < 1.0e-10 * np.abs(exact).max(), a
    v_screen = v - h @ np.linalg.solve(np.eye(n) + k_tail[0], k_tail[0]) @ h.conj().T
    assert np.abs(np.asarray(out["v_screen"][0]) - v_screen).max() < 1.0e-10 * np.abs(v).max()
    assert out["tail"].shape == (1,) and float(out["tail"][0]) > 0.0
    # The stored bands count with 2 g_s: with half of it the first sample differs.
    k_wrong = 0.5 * k_stored[0] + k_tail[0]
    assert np.abs(np.asarray(out["weak"][0]) - np.linalg.solve(np.eye(n) + k_wrong, k_wrong)).max() > 1.0e-3
    # With the weights of the rule the stage returns D_p = sum_a C_pa S(i u_a).
    samples = np.stack([np.asarray(x[0]) for x in [out["weak"]] + out["change"]])
    fitted = bts.samples_stage(local_ops(), kept, n_sets=1, g_s=g_s, edge=edge, first=1.0, nodes=nodes,
                               weights=tuple(tuple(float(x) for x in row) for row in rule.weights), with_v=True)
    parts = np.stack([np.asarray(x[0]) for x in [fitted["weak"]] + fitted["change"]])
    exact = np.einsum("pa,amn->pmn", rule.weights, samples)
    assert parts.shape == exact.shape and np.abs(parts - exact).max() < 1.0e-10 * np.abs(exact).max()
    # Functions in the place of the stored bands' matrices, each called once when its sample is formed, give the same.
    called = []
    again[-len(nodes):] = [(lambda x=x, a=a: called.append(a) or x) for a, x in enumerate(again[-len(nodes):])]
    lazy = bts.samples_stage(local_ops(), again, n_sets=1, g_s=g_s, edge=edge, first=1.0, nodes=nodes,
                             weights=one, with_v=True)
    assert called == list(range(len(nodes)))
    for x, y in zip([out["weak"]] + out["change"], [lazy["weak"]] + lazy["change"]):
        assert np.abs(np.asarray(x) - np.asarray(y)).max() < 1.0e-13 * np.abs(np.asarray(x)).max()


def _linear_case(n_low, n_moments, extra=(), run=None):
    """:func:`bts.linear_stage` on a dense model: excitations of W, a few of them below the ceiling, and omitted charges.

    ``extra``: further energies (eV) behind the eight, with matrices of zero.  Returns what the stage gave, the exact
    sum over charges and excitations, and the model."""
    rng = np.random.default_rng(5)
    rule = bts.sample_rule(80.0, poles=n_low > 0)
    n, edge, first = 6, 2.5, 1.2
    a = rng.standard_normal((n, n)) + 1.0j * rng.standard_normal((n, n))
    h = np.linalg.cholesky(a @ a.conj().T + n * np.eye(n))
    # Excitations of W between 6 and 600 eV with vectors y, and a few below the ceiling of 5 eV.
    y = 0.2 * (rng.standard_normal((25, n)) + 1.0j * rng.standard_normal((25, n)))
    w = 6.0 * EV * 100.0 ** rng.random(25)
    y_low = 0.2 * (rng.standard_normal((n_low, n)) + 1.0j * rng.standard_normal((n_low, n)))
    w_low = np.array([1.5, 2.5, 4.0])[:n_low] * EV

    def sample(u, vectors, energies):
        return np.einsum("jm,j,jn->mn", vectors, energies**2 / (energies**2 + u**2), vectors.conj())
    samples = np.stack([sample(u, y, w) + sample(u, y_low, w_low) for u in rule.nodes])
    parts = np.einsum("pa,amn->pmn", rule.weights, samples)
    parts = np.concatenate([parts, np.zeros((len(extra), n, n))])
    # Omitted internal states: 40 charges c with energies from the lowest one up, and their moments over the edge.
    c = rng.standard_normal((40, n)) + 1.0j * rng.standard_normal((40, n))
    x = first * edge * (1.0 + 2.0 * rng.random(40))
    window = [np.einsum("im,i,in->mn", c, (x / edge) ** l, c.conj()) for l in range(n_moments)]
    poles = tuple(float(g) / edge for g in (*rule.energies, *(e * EV for e in extra)))
    operands = [jax.numpy.asarray(h[None])]
    tables, more = (), {}
    if n_low:
        # The W model: two more columns above the ceiling, which must stay in the samples, and an empty one.
        b = np.concatenate([y_low, y[:2], np.zeros((1, n))]).T * np.concatenate([w_low, w[:2], [1.0]])[None]
        operands += [jax.numpy.asarray(np.eye(n)[None] + 0.0j), jax.numpy.asarray(b[None])]
        tables = (jax.numpy.asarray(np.concatenate([w_low, w[:2], [0.0]])[None] ** 2),)
        rows = [*rule.weights, *np.zeros((len(extra), len(rule.nodes)))]
        more = dict(nodes=tuple(float(u) / edge for u in rule.nodes), ceiling=float(rule.ceiling),
                    weights=tuple(tuple(float(t) for t in row) for row in rows))
    operands += [jax.numpy.asarray(d[None]) for d in parts] + [jax.numpy.asarray(m[None]) for m in window]
    if run is None:
        out = bts.linear_stage(local_ops(), operands, *tables, edge=edge, first=first, poles=poles, **more)
    else:
        out = run(operands, tables, dict(edge=edge, first=first, poles=poles, **more))
    # sum_l Tr[S_l M_l] against sum_i c_i^+ B(x_i) c_i, B(x) = sum_j y_j y_j^+ w_j / (2 (x + w_j)).
    moments = [np.einsum("im,i,in->mn", c, x**l, c.conj()) for l in range(n_moments)]
    got = sum(np.trace(np.asarray(s[0]) @ m).real for s, m in zip(out["pull"], moments))
    every, energies = np.concatenate([y, y_low]), np.concatenate([w, w_low])
    exact = np.einsum("im,jm,j,ij,jn,in->", c.conj(), every, 0.5 * energies, 1.0 / (x[:, None] + energies[None]),
                      every.conj(), c).real
    above = np.einsum("pa,amn->pmn", rule.weights, np.stack([sample(u, y, w) for u in rule.nodes]))
    return out, got, exact, h, above


@pytest.mark.parametrize("n_low,n_moments", [(0, 5), (3, 5), (0, 4), (3, 4)])
def test_linear_stage_against_the_sum_over_excitations(n_low, n_moments):
    """Residues are the D_p between centroids; the closure of the omitted internal states is 0.2 % of the exact sum,
    with five moments of the window (mean of two bounds) and with four (one bound; 0.06 % in this model)."""
    out, got, exact, h, above = _linear_case(n_low, n_moments)
    # What is left of the D_p are those of the excitations above the ceiling alone.
    for i in range(len(above)):
        want = h @ above[i] @ h.conj().T
        assert np.abs(np.asarray(out["residues"][i][0]) - want).max() < 1.0e-9 * np.abs(above).max(), i
    if n_low:
        assert float(out["n_low"][0]) == n_low
    assert len(out["pull"]) == n_moments
    assert abs(got / exact - 1.0) < CLOSURE_ERROR, (got, exact, got / exact - 1.0)
    for s, low in zip(out["pull"], out["low"]):
        assert np.abs(np.asarray(low[0]) - h @ np.asarray(s[0]) @ h.conj().T).max() < 1.0e-9 * np.abs(np.asarray(low[0])).max()


def test_trials_of_the_single_poles_do_not_feel_high_energies(monkeypatch):
    """Two more energies with matrices of zero leave the closure as it is, whatever their trial functions are.

    The trial functions of the single poles are interpolated between zero and the lowest three energies.  Between
    all energies (a prototype did that) the weights of the polynomial in w / (1 + w) add up to hundreds for a band
    edge of 11 eV and eight energies, and to 1e5 for twelve: errors of the high trial functions then decide."""
    from solvers.moment_tail import _interpolation
    edge_ev, pole = 11.3, jax.numpy.asarray([1.5 / 11.3])
    for n, least in ((8, 1.0e2), (12, 1.0e4)):
        u = np.concatenate([[0.0], np.geomspace(4.0, 0.4 * 80.0 * RYD_TO_EV, n - 1)]) * EV
        nodes = (0.0, *(bts.markov_energies(u, 5.0 * EV, 1.08 * 80.0) / (edge_ev * EV)))
        assert float(np.abs(np.asarray(_interpolation(nodes, pole))).sum()) > least
        assert float(np.abs(np.asarray(_interpolation(nodes[:bts._POLE_TRIALS], pole))).sum()) < 20.0
    _, plain, exact, _, _ = _linear_case(3, 5)
    assert abs(plain / exact - 1.0) < CLOSURE_ERROR
    # Trial functions of the two added energies that are wrong by a tenth: nothing may read them.
    ritz, top = bts.ritz_vectors, float(bts.sample_rule(80.0).energies[-1]) / 2.5
    def wrong(ops, moments, shift, **kw):
        t0, t1 = ritz(ops, moments, shift, **kw)
        return (t0, t1) if shift <= 1.001 * top else (1.1 * t0, 0.9 * t1)
    monkeypatch.setattr(bts, "ritz_vectors", wrong)
    _, more, _, _, _ = _linear_case(3, 5, extra=(2000.0, 6000.0))
    assert abs(more / plain - 1.0) < 1.0e-10, (more, plain)
    monkeypatch.setattr(bts, "_POLE_TRIALS", None)
    _, every_more, _, _, _ = _linear_case(3, 5, extra=(2000.0, 6000.0))
    assert abs(every_more / plain - 1.0) > 1.0e-6, (every_more, plain)


def test_keys_refuse_without_the_band_tail():
    from gw.gw_config import refuse_unsupported_band_tail
    off = dict(w_band_tail=False, w_samples_without_poles=False)
    config = SimpleNamespace(screening=SimpleNamespace(w_imaginary_samples=True, **off))
    with pytest.raises(ValueError, match="GATE w_imaginary_samples_tail"):
        refuse_unsupported_band_tail(config)
    refuse_unsupported_band_tail(SimpleNamespace(screening=SimpleNamespace(w_imaginary_samples=False, **off)))
    with pytest.raises(ValueError, match="GATE w_imaginary_samples_tail"):
        bts.rule_for_run(None, None, None, None, closures=False)


_DECK = ("[cohsex]", "sys_dim = 3", "bispinor = false", "compute_mode = tangential", "qp_solver = one_shot_dft",
         "number_bands = 60", "nval = 4", "ncond = 4", "w_band_tail = true", "sigma_band_tail = true")
_SAMPLES = ("w_imaginary_samples = true", "head_correction = off", "write_restart_tensors = false")


def _read(tmp_path, *lines):
    from gw.gw_config import LorraxConfig
    deck = tmp_path / "deck.in"
    deck.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *a: None)


def test_the_deck_is_read_with_the_keys(tmp_path):
    config = _read(tmp_path, *_DECK, *_SAMPLES)
    assert config.screening.w_imaginary_samples and not config.screening.w_samples_without_poles
    assert _read(tmp_path, *_DECK, *_SAMPLES, "w_samples_without_poles = true").screening.w_samples_without_poles
    assert not _read(tmp_path, *_DECK).screening.w_imaginary_samples


@pytest.mark.parametrize("lines,gate", [
    (_SAMPLES[:1] + _SAMPLES[2:], "w_imaginary_samples_head: got: head_correction = "),      # the default of the head
    (_SAMPLES[:2], "w_imaginary_samples_static_w: got: write_restart_tensors = true"),         # and of the restart file
    (_SAMPLES + ("write_wfn_h5 = true",), "w_imaginary_samples_diagonal: got: write_wfn_h5 = true"),
    (_SAMPLES + ("write_qsgw_datasets = true",), "w_imaginary_samples_diagonal: got: write_qsgw_datasets = true"),
    (_SAMPLES + ("band_tail_indicators = true",), "w_imaginary_samples_indicators: got: band_tail_indicators = true"),
    (("w_samples_without_poles = true",), "w_samples_without_poles: got: w_samples_without_poles = true without"),
    (_SAMPLES + ("rpa_forces = true", "forces_only = true"),
     "band_tail_outside_forces: got: w_imaginary_samples = true with rpa_forces"),
    (_SAMPLES + ("rpa_forces = true",), "band_tail_outside_forces: got: w_imaginary_samples = true with rpa_forces"),
    (_SAMPLES + ("gw_density_file = w.h5",), "band_tail_outside_forces: got: w_imaginary_samples = true with gw_density_file"),
    (_SAMPLES + ("exciton_weights = 1.0",), "band_tail_outside_forces: got: w_imaginary_samples = true with exciton_weights"),
])
def test_the_deck_alone_refuses(tmp_path, lines, gate):
    """What the samples do not give is refused when the deck is read, before anything is computed: head and wings,
    a static W for a restart, rotated states and matrices of Sigma, the half distance of the two estimates of the
    closure (``band_tail_indicators``), forces (with and without forces_only)."""
    with pytest.raises(ValueError, match=f"GATE {gate}.*want: .*why: .*fix: "):
        _read(tmp_path, *_DECK, *lines)


def test_metals_and_windows(monkeypatch):
    """Single poles below the window half width plus 2.5 eV are asked for when the lowest transition lies less than
    the reach above the half width, also when it lies above it; metals refuse."""
    import gw._bank_quadrature as quadrature
    reach = bts._POLE_REACH_EV

    def table(f, gap):
        energy = np.array([[-0.2, 0.0, gap, gap + 0.8], [-0.3, -0.05, gap + 0.02, gap + 1.0]])
        return lambda wfns, meta: (energy, f, np.where(np.arange(4) < 4, 1.0 - f, 0.0), 0.0, {})
    filled = np.array([[1.0, 1.0, 0.0, 0.0]] * 2)
    config = SimpleNamespace(sigma=SimpleNamespace(w_qp_window_ev=(-2.5, 2.5), w_qp_window_given=False),
                             screening=SimpleNamespace(w_samples_without_poles=False))
    wfn = SimpleNamespace(ecutwfc=80.0)
    monkeypatch.setattr(quadrature, "response_weights", table(filled, 0.1))
    e, f, u, lowest, highest = bts.transitions(None, None)
    assert np.isclose(lowest, 0.1) and np.isclose(highest, 1.4) and e[0, 1] < 0.0 < e[0, 2]
    rule = bts.rule_for_run(None, wfn, None, config, closures=True)                   # gap 1.36 eV, window 2.5 eV
    assert np.isclose(rule.ceiling * RYD_TO_EV, 5.0) and np.isclose(rule.lowest * RYD_TO_EV, 0.1 * RYD_TO_EV)
    config.screening.w_samples_without_poles = True
    assert bts.rule_for_run(None, wfn, None, config, closures=True).ceiling is None
    config.screening.w_samples_without_poles = False
    # A window of 1.2 eV inside the gap of 1.36 eV: a state at its end is 0.16 eV from the lowest excitation.
    config.sigma = SimpleNamespace(w_qp_window_ev=(-1.0, 1.2), w_qp_window_given=True)
    assert np.isclose(bts.rule_for_run(None, wfn, None, config, closures=True).ceiling * RYD_TO_EV, 3.7)
    # The lowest transition just inside and just outside of the reach above the window.
    for beyond, poles in ((-0.05, True), (0.05, False)):
        monkeypatch.setattr(quadrature, "response_weights", table(filled, (1.2 + reach + beyond) / RYD_TO_EV))
        assert (bts.rule_for_run(None, wfn, None, config, closures=True).ceiling is not None) == poles, beyond
    monkeypatch.setattr(quadrature, "response_weights", table(np.array([[1.0, 0.6, 0.4, 0.0]] * 2), 0.1))
    with pytest.raises(ValueError, match="GATE w_imaginary_samples_gap"):
        bts.rule_for_run(None, wfn, None, config, closures=True)


def test_the_matrices_of_sigma_leave_the_file(tmp_path):
    """Band-diagonal Sigma_c: the two matrices go, the marker comes, everything else stays as it was."""
    import h5py
    from file_io.sigma_output import drop_sigma_matrices_h5
    path, rng = tmp_path / "sigma_mnk.h5", np.random.default_rng(3)
    kept = {"sigma_sx_kij_ev": rng.standard_normal((3, 4, 4)), "hartree_kij_ev": rng.standard_normal((3, 4, 4)),
            "sigma_c_onshell_pair_kn_ev": rng.standard_normal((3, 4)), "lorrax_io_committed": np.array([1])}
    with h5py.File(path, "w") as f:
        for name, value in kept.items():
            f.create_dataset(name, data=value)
        for name in ("sigma_c_kij_ev", "sigma_total_kij_ev"):
            f.create_dataset(name, data=rng.standard_normal((2, 3, 4, 4)))
    assert drop_sigma_matrices_h5(str(path)) == ("sigma_total_kij_ev", "sigma_c_kij_ev")
    with h5py.File(path, "r") as f:
        assert set(f) == set(kept) | {"sigma_c_band_diagonal"} and int(f["sigma_c_band_diagonal"][()]) == 1
        for name, value in kept.items():
            assert np.array_equal(f[name][()], value), name
    assert drop_sigma_matrices_h5(str(path)) == ()                                  # a second call finds nothing


def test_the_band_diagonal_is_the_quasiparticle_energy():
    """With the samples the Hamiltonian is not diagonalized: off-diagonal Sigma_x + V_H without those of Sigma_c
    would move the energies (here by 0.1 Ry), and no rotation is returned."""
    from gw import gw_jax
    from jax.sharding import Mesh
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    kin = np.zeros((2, 3, 3), complex)
    kin[:, np.arange(3), np.arange(3)] = np.array([[-0.5, 0.0, 0.4], [-0.6, 0.1, 0.5]])
    sigma = np.zeros((2, 3, 3), complex)
    sigma[:, 0, 1] = sigma[:, 1, 0] = 0.25                                           # what Sigma_c would cancel
    sigma[:, np.arange(3), np.arange(3)] = 0.01
    config = SimpleNamespace(screening=SimpleNamespace(w_imaginary_samples=True), sc=None)
    stages = SimpleNamespace(result=lambda *a, **k: None)
    energy, rotation, _ = gw_jax._diagonalize_qp_hamiltonian(
        None, config, ".", kin, mesh, lambda *a, **k: None, None, sigma, None, stages=stages)
    assert rotation is None
    assert np.allclose(energy, np.array([[-0.49, 0.01, 0.41], [-0.59, 0.11, 0.51]]), atol=1.0e-12)
    assert np.abs(np.linalg.eigvalsh(kin + sigma) - energy).max() > 0.09            # what the full matrix would give


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("n_low", [0, 3])
def test_linear_stage_on_a_mesh_equals_one_device(cpu_mesh_2x2, whole, n_low):
    """The stage through algebra.run_stage on a 2x2 mesh, on faces and with whole matrices per device (where the
    keywords are traced numbers), gives what the local algebra gives: residues, closure and the count of poles."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    face, rep = NamedSharding(cpu_mesh_2x2, P(None, "x", "y")), NamedSharding(cpu_mesh_2x2, P())

    def on_mesh(operands, tables, kw):
        return algebra.run_stage(bts.linear_stage, cpu_mesh_2x2, [jax.device_put(a, face) for a in operands],
                                 *(jax.device_put(t, rep) for t in tables), whole=whole, **kw)
    want, closure, exact, _, _ = _linear_case(n_low, 5)
    got, closure_mesh, _, _, _ = _linear_case(n_low, 5, run=on_mesh)
    assert abs(closure_mesh / closure - 1.0) < 1.0e-9 and abs(closure / exact - 1.0) < CLOSURE_ERROR
    assert jax.tree.structure(want) == jax.tree.structure(got)
    for x, y in zip(jax.tree.leaves(want), jax.tree.leaves(got)):
        np.testing.assert_allclose(np.asarray(y), np.asarray(x), atol=1.0e-8 * max(np.abs(np.asarray(x)).max(), 1.0e-30))


def test_poles_below_the_ceiling_are_a_prefix_with_the_bound_of_the_subtraction():
    """The sweep over the single poles and their subtraction from the samples must count the same poles:
    poles2 < ceiling^2, a pole at the ceiling itself stays in the samples, empty columns (0) never count."""
    from gw.mpa.sigma import poles_below
    poles2 = np.array([[0.04, 0.09, 0.25, 0.49, 0.0], [0.25, 0.36, 0.0, 0.0, 0.0], [0.01, 0.02, 0.03, 0.04, 0.05]])
    counts = np.array([4, 2, 5])
    assert poles_below(poles2, counts, 0.5).tolist() == [2, 0, 5]                  # 0.25 is the ceiling squared
    assert poles_below(poles2, counts, 0.51).tolist() == [3, 1, 5]
    assert poles_below(poles2, counts, 0.05).tolist() == [0, 0, 0]
    for ceiling in (0.5, 0.51, 0.3, 0.05):
        live = np.arange(5)[None] < counts[:, None]
        assert poles_below(poles2, counts, ceiling).tolist() == ((poles2 < ceiling**2) & live).sum(axis=1).tolist()


@pytest.mark.parametrize("room", [None, 1.0])
def test_stored_response_is_the_sum_over_transitions(monkeypatch, room):
    """X(i u_a) = sum of M x / (x^2 + u_a^2) over the transitions between a filled and an empty state, row a n_q + q.

    The kernel is replaced by one that forms sum_k,i,a left_ki right_ka M_q,kia, which is what it computes with the
    charges in the place of M.  A filled state taken for an empty one, a weight of the times in a wrong row, or a q
    in a wrong row changes the result; with no room in memory the q go one at a call and give the same."""
    import gw._bank_moments as bank
    import gw._bank_quadrature as quadrature
    import gw.response_bank as response_bank
    from jax.sharding import Mesh
    rng = np.random.default_rng(11)
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    energy = np.array([[-0.9, -0.3, 0.2, 0.7, 1.6], [-1.1, -0.2, 0.35, 0.9, 1.4]])          # Ry
    f = np.array([[1.0, 1.0, 0.0, 0.0, 0.0]] * 2)
    monkeypatch.setattr(quadrature, "response_weights", lambda wfns, meta: (energy, f, 1.0 - f, 0.0, {}))
    monkeypatch.setattr(response_bank, "_bank_execution", lambda *a, **k: None)
    n_q, n_mu, qids = 3, 4, (5, 7, 9)
    m = rng.standard_normal((n_q, 2, 5, 5, n_mu, n_mu))                                      # q, k, i, a
    calls = []

    def products(wfns, meta, left, right, *, waves, mesh_xy, q_ids, execute):
        calls.append(q_ids)
        rows = [qids.index(q) for q in q_ids]
        return jax.numpy.asarray(np.einsum("jki,jka,qkiamn->jqmn", left, right, m[rows]) + 0.0j)
    monkeypatch.setattr(bank, "stored_band_products", products)
    rows = {}
    store = SimpleNamespace(is_resident=True, release=lambda: None,
                            put_device=lambda row, batch, delete: rows.update(
                                {row + i: np.asarray(x) for i, x in enumerate(batch)}))
    rule = bts.sample_rule(80.0)
    meta = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=n_mu))
    receipt = {}
    bts.stored_response(None, meta, None, qids, mesh, rule.nodes, store=store, receipt=receipt,
                        available_device_bytes=room)
    x = energy[:, None, :] - energy[:, :, None]                                              # e_a - e_i
    pair = (f[:, :, None] > 0.5) & (f[:, None, :] < 0.5)
    assert receipt["sample_q_at_once"] == (3 if room is None else 1) and len(rows) == len(rule.nodes) * n_q
    assert all(len(q) == receipt["sample_q_at_once"] for q in calls)
    for a, u in enumerate(rule.nodes):
        weight = np.where(pair, x / (x**2 + u**2), 0.0)
        for iq in range(n_q):
            want = np.einsum("kia,kiamn->mn", weight, m[iq])
            assert np.abs(rows[a * n_q + iq] - want).max() < 1.0e-5 * np.abs(want).max(), (a, iq)
    # Were an empty state taken as filled, a further transition would count:
    wrong = np.einsum("kia,kiamn->mn", np.where(pair | (np.arange(5)[None, :, None] == 2) & (np.arange(5)[None, None, :] > 2),
                                                 x / (x**2 + rule.nodes[1]**2), 0.0), m[0])
    assert np.abs(rows[1 * n_q] - wrong).max() > 1.0e-2 * np.abs(wrong).max()


def _closure_operands(rng, b, n, five):
    """Moments of a positive measure of omitted bands plus stored bands, a frame h, a Coulomb matrix, and the stored
    bands' response at eight frequencies (falling along the axis), as the first stage gets them."""
    def draw(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    dagger = lambda a: np.conj(np.swapaxes(a, 1, 2))
    edge = 2.5
    a = draw(b, n, 2 * n)
    h = np.linalg.cholesky(a @ dagger(a) / n)
    x, low = 1.0 + rng.gamma(2.0, 0.5, 200), draw(b, n, 30)
    f = draw(b, n, 200) * np.exp(-0.3 * x) / 8
    top = 5 if five else 4
    closure = [((f * (edge * x) ** k) @ dagger(f) + dagger(h) @ (low @ dagger(low)) * 0.02**k @ h) for k in range(top)]
    stored = [(low @ dagger(low)) * 0.02**k for k in range(top)]
    v = h @ dagger(h)
    rule = bts.sample_rule(80.0)
    nodes = tuple(float(u) / (edge * EV) for u in rule.nodes)
    between = [(low / (0.02 + 0.5 * u**2)) @ dagger(low) * 0.01 for u in nodes]
    operands = [*closure[:4], *stored[:4], h, v, *((closure[4], stored[4]) if five else ()), *between]
    kw = dict(n_sets=1, g_s=2.0, edge=edge, first=0.8, nodes=nodes, with_v=True,
              weights=tuple(tuple(float(c) for c in row) for row in rule.weights))
    return operands, kw


@pytest.mark.parametrize("five", [False, True])
@pytest.mark.parametrize("whole", [False, True])
def test_samples_stage_on_a_mesh_equals_one_device(cpu_mesh_2x2, whole, five):
    """The first stage with the closure of four and of five moments through algebra.run_stage on a 2x2 mesh, on faces
    (where the stored bands' matrices may be functions) and with whole matrices per device, against the local algebra."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    operands, kw = _closure_operands(np.random.default_rng(8), 2, 12, five)
    want = bts.samples_stage(local_ops(), [jax.numpy.asarray(a) for a in operands], **kw)
    on_mesh = [jax.device_put(jax.numpy.asarray(a), face) for a in operands]
    if not whole:                                                   # as the run hands them over on faces
        on_mesh[-8:] = [(lambda x=x: x) for x in on_mesh[-8:]]
    got = algebra.run_stage(bts.samples_stage, cpu_mesh_2x2, on_mesh, whole=whole, **kw)
    assert jax.tree.structure(want) == jax.tree.structure(got)
    for x, y in zip(jax.tree.leaves(want), jax.tree.leaves(got)):
        np.testing.assert_allclose(np.asarray(y), np.asarray(x), atol=1.0e-8 * np.abs(np.asarray(x)).max())
    # The D_p are those of samples S = (1 + K)^-1 K with 0 <= S < 1: their sum over p is S(0).
    s0 = sum(np.asarray(d) for d in [want["weak"]] + want["change"])
    eig = np.linalg.eigvalsh(s0)
    assert eig.min() > -1.0e-8 and eig.max() < 1.0


def test_response_lower_gives_the_kernels_of_the_static_stage():
    """With four moments the response of the omitted bands at the common nodes must be the one the pole model's
    first stage builds its kernels from (band_tail_algebra.tail_kernels): the same weak matrix and the same changes."""
    from gw.band_tail_algebra import COMMON_NODES, omitted_moments, response_lower, tail_kernels
    ops = local_ops()
    operands, kw = _closure_operands(np.random.default_rng(9), 2, 12, False)
    edge, factor = kw["edge"], 2.0 * kw["g_s"] / kw["edge"]

    def moments():
        arrays = [jax.numpy.asarray(a) for a in operands]
        return omitted_moments(ops, arrays[:4], arrays[4:8], arrays[8], edge, factor=factor, return_static=True)
    m, regular, k0, static = moments()
    weak, change = tail_kernels(ops, list(m), regular, k0, factor, static_total=static)
    m, regular, k0, static = moments()
    values = response_lower(ops, m, regular, k0, static, factor, tuple(COMMON_NODES))
    assert len(values) == len(COMMON_NODES) == len(change) + 1
    k = [bts.positive_part(ops, ops.lin((factor, values[0])))]
    for value in values[1:]:
        k.append(bts.cap_psd(ops, k[-1], ops.lin((factor, value))))
    n = np.asarray(k[0]).shape[-1]
    mine = np.linalg.inv(np.eye(n)[None] + np.asarray(k[0]))
    assert np.abs(mine - np.asarray(weak)).max() < 1.0e-9 * np.abs(np.asarray(weak)).max()
    for s, d in enumerate(change):
        got = np.asarray(k[s + 1]) - np.asarray(k[0])
        assert np.abs(got - np.asarray(d)).max() < 1.0e-9 * max(np.abs(np.asarray(d)).max(), 1.0e-12), s
        assert np.abs(np.asarray(d)).max() > 1.0e-4 * np.abs(np.asarray(k[0])).max(), s      # the changes are not zero
