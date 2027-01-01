"""Forces from one backward pass (gw.forces): quadratures, matrix derivatives, band sums, rows, files.

Every part is compared with a closed form, with numpy on whole arrays, or with central differences of its
own value.  What the parts give together for a crystal is checked against differences of energies in
docs/theory/rpa-forces.md.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402
from gw.forces import bands, matrices, meanfield, planewaves as pw, quadrature    # noqa: E402
from solvers.moment_tail import dynamic_value_and_vectors, local_ops, ritz_vectors    # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield

EDGE, TOP, ETA = 3.0, 5.0, 0.25 / 13.6057


def _dagger(a):
    return np.conj(np.swapaxes(a, -1, -2))


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _hermitian(rng, *shape):
    a = _random(rng, *shape)
    return 0.5 * (a + _dagger(a))


# ---------------------------------------------------------------------------
# Quadratures
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gap", [0.02, 0.1, 0.5])
def test_chi0_and_the_frequency_integral(gap):
    rule = quadrature.response_rule(gap, TOP)
    x, n = np.geomspace(gap, TOP, 457)[:, None], len(rule.tau)
    exact = x / (x * x + rule.nu**2)
    basis = np.concatenate([np.exp(-x * rule.tau), x ** np.arange(quadrature.N_POWERS)], axis=1)
    error = (np.abs(basis @ rule.c.T - exact).max(axis=0) / exact.max(axis=0)).max()
    assert error < 1.1e-3 and error < 1.1 * rule.error
    np.testing.assert_allclose(basis @ rule.static * x[:, 0].min(), x[:, 0].min() / x[:, 0], atol=1.1 * rule.error)
    # Even powers would count pairs of occupied states.
    assert not rule.c[:, [n, n + 2]].any() and max(n, len(rule.nu)) <= 40
    a, b = np.geomspace(gap, 60.0, 41), np.geomspace(gap, 60.0, 37)
    line_a, line_b = (2.0 * e[:, None] / (e[:, None] ** 2 + rule.nu**2) for e in (a, b))
    np.testing.assert_allclose((line_a * rule.weight) @ line_b.T * (a[:, None] + b), 1.0, atol=1.1e-3)


def _waves(times, x):
    """What the times of a rule stand for, channel by channel."""
    out = []
    for (_, sin), t in zip(quadrature.channels(times), times):
        e = np.exp(1j * t * x)
        out += [e.real] if sin is None else [e.real, e.imag]
    return np.stack(out, axis=1)


def _samples(w, rule, line):
    """An excitation ``w`` of W at the samples of a rule: ``2 w / (w^2 - z^2)``."""
    near = 2.0 * w[:, None] / (w[:, None] ** 2 - line.points**2)
    return np.concatenate([2.0 * w[:, None] / (w[:, None] ** 2 + rule.nu**2), near.real, near.imag], axis=1)


@pytest.fixture(scope="module")
def carrier_rules():
    """``(gap, depth, eta, rule of chi0, rule of the carriers)``: at the edges, and inside the bands.

    ``wide``: deep, but still clear of the poles, as in a wide gap.
    """
    out = {}
    for name, gap, depth in (("shallow", 0.1, (0.05, 0.02)), ("wide", 0.3, (0.25, 0.1)),
                             ("hole", 0.02, (0.0, 0.2)), ("both", 0.1, (0.3, 0.12))):
        eta = ETA if max(depth) > quadrature.REACH * gap else 0.0
        rule = quadrature.response_rule(gap, TOP, deep=eta > 0.0, closest=gap - (0.0 if eta else max(depth)))
        out[name] = gap, depth, eta, rule, quadrature.shared(lambda: quadrature.carrier_rule(
            rule, depth=depth, lowest=gap, far=(TOP - gap, 1.0), edge=EDGE, eta=ETA))
    return out


@pytest.mark.parametrize("name, windows", [("shallow", 1), ("wide", 2), ("hole", 2), ("both", 3)])
def test_the_internal_line_of_a_carrier(carrier_rules, name, windows):
    """``Re 1/(X + w + i eta)`` from times and samples of W, on points between those of the fit."""
    gap, depth, eta, rule, line = carrier_rules[name]
    w = np.concatenate([np.linspace(gap, gap + max(depth) + 0.3, 173), np.geomspace(gap, 20.0, 91)])
    samples, first = _samples(w, rule, line), 0
    assert len(line.windows) == windows and (len(line.points) > 0) == (eta > 0.0)
    for window in line.windows:
        c = line.c[:, first:first + sum(1 if s is None else 2 for _, s in quadrature.channels(window.times))]
        first += c.shape[1]
        for (low, high), own, other, far in ((window.electrons, *depth, TOP - gap), (window.holes, *depth[::-1], 1.0)):
            if high == low:
                continue
            # From a carrier of the same band, and from one of the other.
            x = np.concatenate([np.linspace(low - own, min(high, low + 0.4) + gap + other, 211),
                                np.linspace(low - own, min(high, far) + gap + other, 97)])
            d = x[:, None] + w
            size = np.hypot(d, eta)
            error = np.abs(_waves(window.times, x) @ c.T @ samples.T - d / size**2) * size
            assert error[np.abs(d) >= 4.0 * eta].max() < 0.03 and error[:, w > 1.0].max() < (2e-3 if eta else 4e-3)
            assert error.max() < 1.05 * line.error < (0.05 if eta else 6e-3)
            at_pole = np.abs(d) < 1.5 * eta
            if at_pole.any():                                       # forces: the slope in X and in w
                h = 1.0e-3 * eta
                exact = (eta**2 - d**2) / size**4
                in_x = (_waves(window.times, x + h) - _waves(window.times, x - h)) @ c.T @ samples.T / (2.0 * h)
                in_w = _waves(window.times, x) @ c.T @ (
                    _samples(w + h, rule, line) - _samples(w - h, rule, line)).T / (2.0 * h)
                off = [np.sqrt(np.mean((slope - exact)[at_pole] ** 2)) * eta**2 for slope in (in_x, in_w)]
                print(name, "slopes off by", off, "values", error.max(), line.error, len(line.points))
                assert max(off) < 0.025
    assert first == line.c.shape[1]


def test_chi0_next_to_the_real_axis(carrier_rules):
    gap, _, _, _, line = carrier_rules["both"]
    x, z = np.geomspace(gap, TOP + 1.0 - gap, 311), line.points
    exact = x[:, None] / (x[:, None] ** 2 - z**2)
    found = _waves(line.response_times, x) @ line.response_c.T
    error = np.abs(found[:, :len(z)] + 1j * found[:, len(z):] - exact).max(axis=0) / np.abs(exact).max(axis=0)
    assert error.max() < 1e-5
    # Turned by half the largest phase, every pair of chi0 has a positive real part.
    assert (np.exp(-1j * line.angles) * exact).real.min() > 0.0
    assert carrier_rules["shallow"][-1].response_c.shape == (0, 0)


# ---------------------------------------------------------------------------
# Matrices of one q
# ---------------------------------------------------------------------------

def _measure(rng, x, n=5):
    """``m_k = sum_i x_i^k v_i^+ v_i`` and the function ``f -> sum_i f(x_i) v_i^+ v_i``."""
    v = 0.3 * _random(rng, len(x), n)

    def total(f):
        return (_dagger(v) @ (f(x)[:, None] * v))[None]
    return [total(lambda x, k=k: x**k) for k in range(4)], total


def _trace(pairs):
    """``sum Tr[X dA]``."""
    return sum(float(np.trace(np.asarray(x)[0] @ np.asarray(d)[0]).real) for x, d in pairs)


def _slope(value, operands, change, h=2.0e-4):
    """Central differences with two steps: the error is of fourth order."""
    def difference(h):
        up, down = (value([a + s * h * d for a, d in zip(operands, change)]) for s in (1.0, -1.0))
        return (up - down) / (2.0 * h)
    return (4.0 * difference(0.5 * h) - difference(h)) / 3.0


#: Two energies over the edge: with two trial functions the tail of such a measure is exact.
TWO = np.repeat([1.3, 4.1], 7)


@pytest.mark.parametrize("nu", [0.0, 0.7, 3.0])
def test_the_tail_and_its_derivative(nu):
    rng, ops = np.random.default_rng(3), local_ops()

    def tail(m):
        t0 = ritz_vectors(ops, m, 0.0)
        static = matrices.functional(ops, m, t0)
        t = dynamic_value_and_vectors(ops, m, static, nu)[1]
        return matrices.functional(ops, m, t, nu**2, static), static, t, t0
    m, total = _measure(rng, TWO)
    value, static, *_ = tail(m)
    np.testing.assert_allclose(static, total(lambda x: 1.0 / x), atol=1e-9)
    np.testing.assert_allclose(value, total(lambda x: x / (x * x + nu * nu)), atol=1e-9)
    # Many energies; the trial functions follow the moments, which must not matter.
    m, _ = _measure(rng, rng.uniform(1.0, 6.0, 40))
    w, change = _hermitian(rng, 1, 5, 5), [_hermitian(rng, 1, 5, 5) * np.abs(a).max() for a in m]
    _, _, t, t0 = tail(m)
    found = matrices.closing_stage(ops, [*matrices.pull(ops, w, t, nu**2), *t0])
    slope = _slope(lambda m: _trace([(w, tail(m)[0])]), m, change)
    assert _trace(zip(found, change)) == pytest.approx(slope, rel=1e-4)


def test_an_electron_where_no_state_is_occupied():
    """Omitted bands of an electron on points that the occupied states hardly reach.  With trial vectors of these states alone
    the bound for what the bands do to it is far off, with the electron among them it is close to the best one."""
    rng, ops, n = np.random.default_rng(12), local_ops(), 8

    def moments(size):
        x, v = rng.uniform(1.2, 6.0, 30) * EDGE, _random(rng, n, 30) * size[:, None]
        return [jnp.asarray((v * x**k @ _dagger(v))[None]) for k in range(4)], np.trace(v * (EDGE / x) @ _dagger(v)).real
    there, none, one = np.arange(n) >= n // 2, [jnp.zeros((1, n, n), complex)] * 4, jnp.eye(n, dtype=complex)[None]
    occupied, _ = moments(np.where(there, 1.0e-3, 1.0))
    electron, exact = moments(np.where(there, 1.0, 1.0e-2))

    def bound(states):
        t = matrices.tail_stage(ops, [*states, *none, one], edge=EDGE, factor=4.0 / EDGE)["t"]
        return float(np.trace(np.asarray(matrices.carrier_stage(ops, [*electron, *none, one, *t], edge=EDGE)[4])[0]).real)
    best, both = bound(electron), bound([a + b for a, b in zip(occupied, electron)])
    assert bound(occupied) < 0.5 * best and 0.9 * best < both <= best * (1.0 + 1e-9) and best <= exact * (1.0 + 1e-9)


def test_how_much_of_the_carriers_is_in_the_trial_vectors():
    from gw.forces import energies

    def share(*weights):                                            # N_k p of two occupied and two empty bands
        p = np.array(weights, float)
        return energies._carriers_in_trial(NS(energy=np.zeros(p.shape), carriers=p, n_occ=2, gap=0.1, states=None, receipt={}))
    assert share([-0.14, -0.86, 1.0, 0.0]) == 1.0                    # an exciton at Gamma: the hole's state gives what it has
    assert share([0.0, -8.0, 0.0, 0.0], [0.0, 0.0, 8.0, 0.0]) == 0.125      # one pair in eight cells
    assert share([0.0, 0.0, -1.0, 0.0]) == 0.0 and share([0.5, 0.0, 1.0, 0.0]) == 1.0
    assert share([-0.14, -0.86, 1.0, -1e-3]) == 1.0                 # a hole of quasiparticles has a little of the empty bands


def _stage(carriers, seed=5, n=5):
    """Operands of one q and the sums they stand for: stored pairs between points, a tail at two energies."""
    rng = np.random.default_rng(seed)
    h = np.eye(n) + 0.2 * _random(rng, 1, n, n)
    stored = 0.05 * _measure(rng, np.ones(9), n=n)[0][0]
    trial, _ = _measure(rng, TWO, n=n)
    occupied, of_occupied = _measure(rng, TWO, n=n)
    mine, of_mine = _measure(rng, TWO, n=n)
    ops, tail = local_ops(), []
    for m, total in ((trial, None), (occupied, of_occupied), (mine, of_mine)):
        static = total(lambda x: 1.0 / x) if total else matrices.functional(ops, m, ritz_vectors(ops, m, 0.0))
        tail.append([*m, static])
    line = 0.3 * _hermitian(rng, 1, n, n)
    return rng, h, [stored, h, *tail[0], *tail[1], *((line, *tail[2]) if carriers else ())], of_occupied, of_mine


@pytest.mark.parametrize("kind", ["energy", "carriers", "attraction"])
def test_one_imaginary_frequency(kind):
    """The attraction of electron and hole has ``L`` without omitted bands, at ``nu = 0``, and all of ``W``."""
    nu, weight, g_s = 0.0 if kind == "attraction" else 0.4 * EDGE, 0.3, 2.0
    factor = 2.0 * g_s / EDGE
    rng, h, operands, of_occupied, of_mine = _stage(kind != "energy")
    operands = operands[:13] if kind == "attraction" else operands

    def run(a):
        return matrices.frequency_stage(local_ops(), list(a), nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s)

    def value(a):
        out = np.asarray(run(a)["value"])[0]
        return float((np.diag(out) if kind == "energy" else out).sum().real)

    def dynamic(x):
        return x / (x * x + (nu / EDGE) ** 2)
    out, one = run(operands), np.eye(5)
    k = 2.0 * g_s * _dagger(h) @ operands[0] @ h + factor * of_occupied(dynamic)
    if kind == "energy":
        exact = weight * (np.linalg.slogdet(one + k[0])[1] - np.trace(k[0]).real)
    else:
        line, inverse = _dagger(h) @ operands[12] @ h, np.linalg.inv(one + k)
    if kind == "attraction":
        exact = -np.trace(inverse[0] @ line[0]).real
    if kind == "carriers":
        exact = np.trace((one - inverse[0]) @ (line - 2.0 * weight / EDGE * of_mine(dynamic))[0]).real
        np.testing.assert_allclose(out["s"], one - inverse, atol=1e-9)
    assert value(operands) == pytest.approx(exact, rel=1e-8)
    # One group of operands at a time: the stored bands of K, the moments, and the same for L.
    pulled = {0: 2.0 * g_s * h @ out["k_bar"] @ _dagger(h), **{7 + i: p for i, p in enumerate(out["pull"])}}
    if kind == "carriers":
        pulled |= {12: h @ out["s"] @ _dagger(h), **{13 + i: p for i, p in enumerate(out["carrier_pull"])}}
    for group in ([0], range(7, 12), [12], range(13, 18)):
        if group[0] not in pulled:
            continue
        change = [_hermitian(rng, *a.shape) * np.abs(a).max() if i in group else 0.0 * a
                  for i, a in enumerate(operands)]
        found = _trace((pulled[i], change[i]) for i in group)
        assert found == pytest.approx(_slope(value, operands, change), rel=1e-6), group


@pytest.mark.parametrize("logarithm", [True, False])
def test_the_cell_around_gamma_in_one_frequency(logarithm):
    """``share <ln eps>`` or ``share <v (1/eps - 1)>`` with ``A = direct - w^+ (1 + K)^-1 w``: its slope in ``K``."""
    from gw.forces.head import cell_nodes, cell_slope
    g_s, factor, share = 2.0, 4.0 / EDGE, 0.3
    rng, h, operands, of_occupied, _ = _stage(False)
    weight, coulomb, dyads = cell_nodes(np.eye(3) * 1.1, (2, 2, 2), slab=False, volume=100.0)
    weight = weight if logarithm else coulomb
    wings, direct = 0.1 * _random(rng, 1, 5, 3), 0.05 * _hermitian(rng, 1, 3, 3).real + 2.0 * np.eye(3)
    tables = [jnp.asarray(x) for x in (direct.reshape(1, 9), weight[None], dyads.reshape(1, -1))]

    def run(a, *cell):
        options = dict(share=share, logarithm=logarithm) if cell else {}
        return matrices.frequency_stage(local_ops(), [*a, *([jnp.asarray(wings)] if cell else [])], *cell,
                                        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=factor, g_s=g_s, **options)
    out, plain = run(operands, *tables), run(operands)
    k = (2.0 * g_s * _dagger(h) @ operands[0] @ h + factor * of_occupied(lambda x: x / (x * x + 0.16)))[0]
    w = _dagger(h)[0] @ wings[0]
    np.testing.assert_allclose(out["fold"][0], _dagger(w) @ np.linalg.solve(np.eye(5) + k, w), atol=1e-10)
    np.testing.assert_allclose(out["value"], plain["value"], atol=1e-12)

    def value(k):
        fold = _dagger(w) @ np.linalg.solve(np.eye(5) + k, w)
        return share * cell_slope(direct[0] - 0.5 * (fold + _dagger(fold)).real, weight, dyads, logarithm)[0]
    change = _hermitian(rng, 5, 5)
    slope = (value(k + 1e-5 * change) - value(k - 1e-5 * change)) / 2e-5
    more = np.asarray(out["k_bar"] - plain["k_bar"])[0]
    assert np.trace(more @ change).real == pytest.approx(slope, rel=1e-6)


@pytest.mark.parametrize("logarithm", [True, False])
def test_cell_wings_and_h_dag_on_distributed_face(cpu_mesh_2x2, logarithm):
    """P1-8 & Speedup #0A: Gamma cell wings stay strictly on FACE and match local_ops with precomputed h_dag."""
    from dataclasses import replace
    from gw import band_tail_algebra as algebra
    from gw.forces.head import cell_nodes
    mesh, n, g_s, factor, share = cpu_mesh_2x2, 8, 2.0, 4.0 / EDGE, 0.3
    rng, h, operands, _, _ = _stage(False, seed=31, n=n)
    weight, coulomb, dyads = cell_nodes(np.eye(3) * 1.1, (2, 2, 2), slab=False, volume=100.0)
    weight = weight if logarithm else coulomb
    wings = np.zeros((1, n, 4), complex)
    wings[:, :, :3] = 0.1 * _random(rng, 1, n, 3)
    direct = 0.05 * _hermitian(rng, 1, 3, 3).real + 2.0 * np.eye(3)
    tables_loc = [jnp.asarray(x) for x in (direct.reshape(1, 9), weight[None], dyads.reshape(1, -1))]
    tables_rep = [pw.everywhere(x, mesh) for x in (direct.reshape(1, 9), weight[None], dyads.reshape(1, -1))]
    ref = matrices.frequency_stage(
        local_ops(), [*[jnp.asarray(a) for a in operands], jnp.asarray(wings)], *tables_loc,
        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=factor, g_s=g_s, share=share, logarithm=logarithm)
    ops_base = algebra.face_ops(mesh)
    adj_calls = []

    def counting_adj(a):
        adj_calls.append(a.shape)
        return ops_base.adj(a)

    ops = replace(ops_base, adj=counting_adj)
    face_ops_in = [_face(a, mesh) for a in operands]
    h_dag_face = ops_base.adj(face_ops_in[1])
    for with_h_dag in (False, True):
        adj_calls.clear()
        stage_in = ([face_ops_in[0], face_ops_in[1], h_dag_face, *face_ops_in[2:], _face(wings, mesh)]
                    if with_h_dag else [*face_ops_in, _face(wings, mesh)])
        got = matrices.frequency_stage(
            ops, stage_in, *tables_rep,
            nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=factor, g_s=g_s,
            share=share, logarithm=logarithm, with_h_dag=with_h_dag)
        # Precomputing t_dag = (adj(t0), adj(t1)) uses 2 adj calls; with_h_dag=True avoids the 3rd (adj(h)).
        assert len(adj_calls) == (2 if with_h_dag else 3)
        for key in ("k_bar", "fold", "potential", "value"):
            assert got[key].sharding.spec == pw.FACE
            np.testing.assert_allclose(np.asarray(got[key]), np.asarray(ref[key]), atol=1e-12)
        for a, b in zip(got["pull"], ref["pull"], strict=True):
            assert a.sharding.spec == pw.FACE
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12)


@pytest.mark.parametrize("kind", ["energy", "carriers", "attraction"])
def test_distributed_face_stages_with_block_recursion(cpu_mesh_2x2, monkeypatch, kind):
    """Distributed face_ops with forced 2x2 block recursion & precomputed h_dag matches local_ops to < 1e-12."""
    import importlib
    from gw import band_tail_algebra as algebra
    bi = importlib.import_module("distrib_la.block_inverse")
    monkeypatch.setattr(bi, "_GATHER_EXTENT", 4)
    mesh, n, g_s = cpu_mesh_2x2, 8, 2.0
    nu, weight, factor = (0.0 if kind == "attraction" else 0.4 * EDGE), 0.3, 2.0 * g_s / EDGE
    rng, h, operands, _, _ = _stage(kind != "energy", seed=37, n=n)
    operands = operands[:13] if kind == "attraction" else operands
    ref = matrices.frequency_stage(
        local_ops(), [jnp.asarray(a) for a in operands],
        nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s)
    ops = algebra.face_ops(mesh)
    face_in = [_face(a, mesh) for a in operands]
    h_dag = ops.adj(face_in[1])
    got = matrices.frequency_stage(
        ops, [face_in[0], face_in[1], h_dag, *face_in[2:]],
        nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, with_h_dag=True)
    assert got["value"].sharding.spec == pw.FACE
    if kind == "energy":
        # 2x2 block-cyclic Cholesky permutes the pivot order of L, so log|diag(L)| sums to the same ln det(1+K).
        np.testing.assert_allclose(
            algebra.diagonal(got["value"], mesh).sum(axis=1),
            np.trace(np.asarray(ref["value"]), axis1=1, axis2=2).real,
            atol=1e-12,
        )
    else:
        np.testing.assert_allclose(np.asarray(got["value"]), np.asarray(ref["value"]), atol=1e-12)
    for key in ("k_bar", *(() if kind != "carriers" else ("s",))):
        assert got[key].sharding.spec == pw.FACE
        np.testing.assert_allclose(np.asarray(got[key]), np.asarray(ref[key]), atol=1e-12)
    for list_key in ("pull", *(() if kind != "carriers" else ("carrier_pull",))):
        for a, b in zip(got[list_key], ref[list_key], strict=True):
            assert a.sharding.spec == pw.FACE
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12)
    # Also verify near_axis_stage on distributed FACE with precomputed h_dag & low_inv_dag.
    if kind == "carriers":
        lowest, z = 0.05, 0.11 + 0.03j
        angle = 0.5 * np.angle(1.0 / (lowest**2 - z**2))
        x_vals = np.concatenate([[lowest, 0.109, 0.112], rng.uniform(lowest, 2.0, 30)])
        _, total = _measure(rng, x_vals, n=n)
        of_x = [total(lambda x, part=part: 0.05 * getattr(x / (x * x - z * z), part)) for part in ("real", "imag")]
        near_in = [*of_x, h, _measure(rng, TWO, n=n)[1](lambda x: 1.0 / x), *(_hermitian(rng, 1, n, n) for _ in range(2))]
        ref_n = matrices.near_axis_stage(local_ops(), [jnp.asarray(a) for a in near_in], angle=angle, factor=factor, g_s=g_s)
        near_f = [_face(a, mesh) for a in near_in]
        got_n = matrices.near_axis_stage(
            ops, [near_f[0], near_f[1], near_f[2], ops.adj(near_f[2]), *near_f[3:]],
            angle=angle, factor=factor, g_s=g_s, with_h_dag=True)
        for key in ("value", "static_pull"):
            assert got_n[key].sharding.spec == pw.FACE
            np.testing.assert_allclose(np.asarray(got_n[key]), np.asarray(ref_n[key]), atol=1e-11)
        for list_key in ("s", "k_bar"):
            for a, b in zip(got_n[list_key], ref_n[list_key], strict=True):
                assert a.sharding.spec == pw.FACE
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-11)


@pytest.mark.parametrize("is_complex", [False, True])
def test_gamma_cell_low_rank_eliminates_nmu3_head_gemms(cpu_mesh_2x2, is_complex):
    """The Gamma cell of the RPA energy adds products of its rank-three matrices only."""
    from dataclasses import replace
    from gw import band_tail_algebra as algebra
    from gw.forces.head import cell_nodes
    mesh, n, g_s = cpu_mesh_2x2, 8, 2.0
    nu, weight, factor, share = 0.4 * EDGE, 0.7, 2.0 * g_s / EDGE, 0.3
    rng, _, ops_car, _, _ = _stage(True, seed=53 + int(is_complex), n=n)
    if not is_complex:
        ops_car = [a.real for a in ops_car]
    weight_c, _, dyads = cell_nodes(np.eye(3) * 1.1, (2, 2, 2), slab=False, volume=100.0)
    wings = np.zeros((1, n, 4), complex if is_complex else float)
    wings[:, :, :3] = 0.1 * (_random(rng, 1, n, 3) if is_complex else rng.normal(size=(1, n, 3)))
    direct = 0.05 * _hermitian(rng, 1, 3, 3).real + 2.0 * np.eye(3)
    tables_loc = [jnp.asarray(x) for x in (direct.reshape(1, 9), weight_c[None], dyads.reshape(1, -1))]
    tables_rep = [pw.everywhere(x, mesh) for x in (direct.reshape(1, 9), weight_c[None], dyads.reshape(1, -1))]

    fops = algebra.face_ops(mesh)
    car_face = [_face(a, mesh) for a in ops_car]
    h_dag = fops.adj(car_face[1])

    def _run_counting(with_cell: bool):
        square_gemms = []

        def spy_mm(a, b, **kw):
            if int(a.shape[1]) == n and int(a.shape[2]) == n and int(b.shape[1]) == n and int(b.shape[2]) == n:
                square_gemms.append((a.shape, b.shape, kw.get("ta", "N"), kw.get("tb", "N")))
            return fops.mm(a, b, **kw)

        ops_spy = replace(fops, mm=spy_mm)
        stage_in = [car_face[0], car_face[1], h_dag, *car_face[2:12], *([_face(wings, mesh)] if with_cell else [])]
        out = matrices.frequency_stage(
            ops_spy, stage_in, *(tables_rep if with_cell else ()),
            nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s,
            **(dict(share=share, logarithm=True) if with_cell else {}), with_h_dag=True,
        )
        return out, len(square_gemms)

    _, n_sq_plain = _run_counting(False)
    out_cell, n_sq_cell = _run_counting(True)
    assert n_sq_cell == n_sq_plain, f"Gamma cell added {n_sq_cell - n_sq_plain} N_mu^3 GEMMs!"

    ref_rpa = matrices.frequency_stage(
        local_ops(), [*[jnp.asarray(a) for a in ops_car[:12]], jnp.asarray(wings)], *tables_loc,
        nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, share=share, logarithm=True,
    )
    for key in ("k_bar", "value", "fold", "potential"):
        np.testing.assert_allclose(np.asarray(out_cell[key]), np.asarray(ref_rpa[key]), atol=1e-12, err_msg=key)
    for a, b in zip(out_cell["pull"], ref_rpa["pull"], strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12)

    # Static carrier cell (nu=0, weight=0, no pairs): also uses pull_low_rank with exact parity.
    ref_stat = matrices.frequency_stage(
        local_ops(), [*[jnp.asarray(a) for a in ops_car[:12]], jnp.asarray(wings)], *tables_loc,
        nu=0.0, weight=0.0, edge=EDGE, factor=factor, g_s=g_s, share=share, logarithm=False,
    )
    got_stat = matrices.frequency_stage(
        fops, [car_face[0], car_face[1], h_dag, *car_face[2:12], _face(wings, mesh)], *tables_rep,
        nu=0.0, weight=0.0, edge=EDGE, factor=factor, g_s=g_s, share=share, logarithm=False, with_h_dag=True,
    )
    np.testing.assert_allclose(np.asarray(got_stat["k_bar"]), np.asarray(ref_stat["k_bar"]), atol=1e-12)
    for gp, rp in zip(got_stat["pull"], ref_stat["pull"], strict=True):
        assert gp.sharding.spec == pw.FACE
        np.testing.assert_allclose(np.asarray(gp), np.asarray(rp), atol=1e-12)


def _make_synthetic_workspace(mesh, *, with_cell: bool, with_kernel: bool, whole: bool, deep: bool = False):
    """Lightweight deterministic Workspace on cpu_mesh_2x2 exercising real screening, Stacks, and backward passes."""
    from contextlib import nullcontext
    from gw.forces import energies
    from gw.forces.head import cell_nodes, cell_slope
    from gw.forces.kernel import Kernel
    from gw.forces.preparation import Joined, Preparation, Stack
    rng = np.random.default_rng(71 + 7 * int(with_cell) + 3 * int(with_kernel) + int(deep))
    n_q, n_mu, n_k, n_b, n_occ, n_g = 2, 4, 2, 4, 2, 6
    energy = np.array([[-0.55, -0.10, 0.25, 0.90], [-0.45, -0.05, 0.30, 1.00]])
    gap = float(energy[:, n_occ:].min())
    carriers = np.zeros((n_k, n_b))
    if with_kernel:
        carriers[:, 1] = np.array([-0.4, -0.6])
        carriers[:, 2] = np.array([0.4, 0.6])
    else:
        carriers[:, 1] = np.array([-0.3, -0.2])
        carriers[:, 2] = np.array([0.5, 0.4])

    prep = object.__new__(Preparation)
    prep.mesh, prep.n_q, prep.n_mu, prep.n_occ, prep.gap = mesh, n_q, n_mu, n_occ, gap
    prep.g_s, prep.q_weight, prep.qids = 2.0, np.array([0.4, 0.6]), np.array([0, 1])
    prep.real = np.array([True, False]) if not whole else np.array([False, False])
    prep.energy, prep.carriers = energy, carriers * n_k
    prep.levels = NS(edge_ry=EDGE, n_stored=n_b, top_ry=0.2)
    prep.config = NS(head_correction="full" if with_cell else "off")
    prep.receipt, prep.stacks = {"seconds": {}}, set()
    prep.lap = lambda *_a, **_kw: None
    prep.roomy = lambda size=0.0: True
    prep.fields_aside = lambda: nullcontext()
    prep.blocks = lambda n, rows, held: [np.arange(i, min(i + 2, n)) for i in range(0, n, 2)]
    prep.meta = NS(mu_basis=None)

    # Populate real frame, closure, and stored moment Stacks with positive definite data.
    prep.frame = Stack(prep, 1)
    prep.closure = Stack(prep, 8)
    prep.stored = Stack(prep, 8)
    for iq in range(n_q):
        hq = np.eye(n_mu) + 0.15 * (_random(rng, n_mu, n_mu).real if prep.real[iq] else _random(rng, n_mu, n_mu))
        prep.frame.put(0, range(iq, iq + 1), _face(hq[None], mesh))
        for set_i in range(2):
            low_m, _ = _measure(rng, rng.uniform(0.2, 1.5, 10), n=n_mu)
            high_m, _ = _measure(rng, TWO, n=n_mu)
            if prep.real[iq]:
                low_m = [x.real for x in low_m]
                high_m = [x.real for x in high_m]
            for k in range(4):
                cl = _dagger(hq[None]) @ low_m[k] @ hq[None] + EDGE**k * high_m[k]
                prep.closure.put(4 * set_i + k, range(iq, iq + 1), _face(cl, mesh))
                prep.stored.put(4 * set_i + k, range(iq, iq + 1), _face(low_m[k], mesh))

    # Compact, strictly positive-definite synthetic ResponseRule & CarrierRule (with optional near-axis point).
    nu_arr = np.array([0.4, 1.2, 2.8])
    wt_arr = np.array([0.25, 0.35, 0.40])
    tau_arr = np.array([0.5, 1.8])
    c_rpa = np.array([[0.35, 0.20, 0.0, 0.0, 0.0, 0.0],
                      [0.20, 0.25, 0.0, 0.0, 0.0, 0.0],
                      [0.10, 0.12, 0.0, 0.0, 0.0, 0.0]])
    static_c = np.array([0.40, 0.25, 0.0, 0.0, 0.0, 0.0])
    rule = quadrature.ResponseRule(nu_arr, wt_arr, tau_arr, c_rpa, static_c, 1e-4, 1e-4)

    z_pt = 0.11 + 0.03j
    lowest_near = 0.05
    if deep:
        near_pts = np.array([z_pt], complex)
        resp_times = np.array([0.5j, 1.0 + 0.3j], complex)        # 3 channels: 0 (real), 1 (cos), 2 (sin)
        resp_c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])     # row 0 -> Re X(z), row 1 -> Im X(z)
        c_line = np.array([[0.30, -0.15], [0.22, 0.18], [-0.10, 0.25], [0.15, 0.12], [-0.08, 0.14]])
    else:
        near_pts = np.zeros(0, complex)
        resp_times = np.zeros(0, complex)
        resp_c = np.zeros((0, 0))
        c_line = np.array([[0.30, -0.15], [0.22, 0.18], [-0.10, 0.25]])
    car_rule = quadrature.CarrierRule(
        windows=(quadrature.Window((0.0, np.inf), (0.0, np.inf), np.array([0.6j, 1.5j])),),
        c=c_line, points=near_pts, response_times=resp_times, response_c=resp_c, error=1e-4, lowest=lowest_near)

    def make_psd_stack(n_chan, seed_tag, near_mode: bool = False):
        srng = np.random.default_rng(seed_tag)
        st = Stack(prep, n_chan)
        x_near = np.concatenate([[lowest_near, 0.109, 0.112], srng.uniform(lowest_near, 2.0, 16)])
        for iq in range(n_q):
            if near_mode:
                _, total = _measure(srng, x_near, n=n_mu)
                mats = [total(lambda x: 0.05 * (x / (x * x - z_pt * z_pt)).real),
                        total(lambda x: 0.05 * (x / (x * x - z_pt * z_pt)).imag),
                        0.01 * _measure(srng, np.ones(4), n=n_mu)[0][0]]
            else:
                mats = [0.04 * _measure(srng, np.ones(6), n=n_mu)[0][0] for _ in range(n_chan)]
            for ch in range(n_chan):
                mat = mats[ch].real if prep.real[iq] else mats[ch]
                st.put(ch, range(iq, iq + 1), _face(mat, mesh))
        return st

    prep.band_sums = lambda terms, n, states=None: make_psd_stack(n, 1000 + 37 * n + len(terms), near_mode=(deep and n == 3))
    chi = Joined(make_psd_stack(len(rule.tau), 555), prep.stored, quadrature.N_POWERS)

    # Synthetic orbitals, StoredBands, MeanField, Closure.
    q_orb, _ = np.linalg.qr(_random(rng, n_k, n_g, n_b))
    orb_rows_np = np.swapaxes(q_orb, 1, 2)                           # (n_k, n_b, n_g), orthonormal rows
    orb_pts_np = _random(rng, n_k, n_b, n_mu)
    bands_orb = pw.Orbitals(_rows(orb_rows_np, mesh), _face(orb_pts_np, mesh), energy, 0, n_b)
    occ_pad = np.pad(orb_rows_np[:, :n_occ], ((0, 0), (0, 2), (0, 0)))
    occ_pts_pad = np.pad(orb_pts_np[:, :n_occ], ((0, 0), (0, 2), (0, 0)))
    occ_e_pad = np.pad(energy[:, :n_occ], ((0, 0), (0, 2)), mode="edge")
    occ_orb = pw.Orbitals(_rows(occ_pad, mesh), _face(occ_pts_pad, mesh), occ_e_pad, 0, n_occ)
    proj_vec = _random(rng, n_k, n_b, n_g)

    class _FakeStored:
        def __init__(self):
            self.mesh, self.prep = mesh, prep
            self.bands, self.occupied = bands_orb, occ_orb
            self.frame = prep.frame.all_q(0)
            self.spheres = NS(k_crys=np.zeros((n_k, 3)))

        def load(self, first, stop):
            count = stop - first
            size = -(-count // 4) * 4
            r = np.zeros((n_k, size, n_g), complex)
            pt = np.zeros((n_k, size, n_mu), complex)
            r[:, :count] = orb_rows_np[:, first:stop]
            pt[:, :count] = orb_pts_np[:, first:stop]
            idx = first + np.minimum(np.arange(size), count - 1)
            return pw.Orbitals(_rows(r, mesh), _face(pt, mesh), energy[:, idx], first, count)

        def halves(self, term, mats):
            c_mat = mats.all_q(term.cos)
            if term.sin is None:
                return [(c_mat, False, 1.0)]
            return [(c_mat + 1.0j * mats.all_q(term.sin), False, 1.0)]

        def act(self, halves, outer, f, g, table, **_kw):
            # Deterministic linear map from halves -> (inner=(t_bands, t_occ), y) on ROWS.
            scalars = [float(np.sum(np.asarray(h_m)).real) * 1e-2 for h_m in halves]
            t_b = [jnp.zeros_like(bands_orb.rows) for _ in g]
            t_o = [jnp.zeros_like(occ_orb.rows) for _ in g]
            ys = [jnp.zeros_like(outer.orbitals.rows) for _ in f]
            for c_i, i_f, j_g, share in table:
                w = share * scalars[c_i]
                t_b[j_g] = t_b[j_g] + w * _rows(proj_vec, mesh)
                t_o[j_g] = t_o[j_g] + w * _rows(np.pad(proj_vec[:, :n_occ], ((0, 0), (0, 2), (0, 0))), mesh)
                ys[i_f] = ys[i_f] + w * outer.orbitals.rows
            return list(zip(t_b, t_o)), ys

    h_diag = np.linspace(2.0, 4.0, n_g)
    v_xc_vec = np.linspace(0.1, 0.6, n_g)

    class _FakeField:
        other = None
        _real_gamma = False

        def __init__(self):
            self.short_waves = jnp.asarray(1.0 / h_diag)[None, None, :]

        def rest(self):
            pass

        def v_xc(self):
            return v_xc_vec

        replaced = v_xc

        def on(self, v, orbitals):
            return orbitals.rows * jnp.asarray(v)[None, None, :]

        def hamiltonian(self, x):
            return x * jnp.asarray(h_diag)[None, None, :]

        def shifted(self, x, orbitals):
            shift = jnp.asarray(np.maximum(1.5 - orbitals.energy, 0.5))[..., None]
            return self.hamiltonian(x) + shift * x

        def as_complex(self, rows):
            return rows

        def density(self, orbitals, half):
            return np.sum((np.asarray(orbitals.rows).conj() * np.asarray(half)).real, axis=(0, 1))

    def fake_closure(pulls, row, orbitals, weight):
        s_val = sum((k + 1) * float(np.trace(np.asarray(pulls.all_q(row + k)).sum(axis=0)).real) for k in range(4))
        w_arr = jnp.asarray(weight)[..., None]
        opened = (1e-3 * s_val) * orbitals.rows * w_arr
        slope = (2e-3 * s_val) * orbitals.rows * w_arr
        return opened, slope, np.full((n_g,), 1e-4 * s_val), np.full((2, 3), 5e-4 * s_val)

    fake_closure.aside = contextlib.nullcontext
    # Lightweight fake Cell using real cell_nodes / cell_slope / FACE wings.
    weight_n, coulomb_n, dyads_n = cell_nodes(np.eye(3) * 1.1, (2, 2, 2), slab=False, volume=100.0)
    wing_seed = 0.08 * _random(rng, 16, n_mu, 3)
    direct_seed = 0.04 * _hermitian(rng, 16, 3, 3).real + 2.0 * np.eye(3)

    class _FakeCell:
        def __init__(self, _work, nu_arr_in, share_arr_in, *, charge=None):
            self.nu, self.share = np.asarray(nu_arr_in, float), np.asarray(share_arr_in, float)
            self.row, self.logarithm = 0, charge is None
            self.weight = weight_n if charge is None else 0.5 * sum(charge) * coulomb_n
            self.constant = 0.0 if charge is None else charge[1] * float(coulomb_n.sum())
            self.dyads = dyads_n
            self.columns = 4
            self.direct = direct_seed[:len(self.nu)].copy()
            self.wing = wing_seed[:len(self.nu)].copy()
            self.phase = 1.0j if prep.real[0] else 1.0
            self.tensor = np.zeros_like(self.direct)
            self.slope = np.zeros_like(self.direct)
            self.potential = {}

        def operands(self, i, rows):
            from common.collectives import device_put_process_local
            n_r, at = len(rows), self.row - rows.start
            wing = np.zeros((n_r, n_mu, self.columns), complex)
            wing[at, :, :3] = self.wing[i] / self.phase
            wing = wing.real if prep.real[rows.start:rows.stop].all() else wing
            direct = np.zeros((n_r, 9))
            direct[at] = self.direct[i].reshape(-1)
            w_arr = np.zeros((n_r, len(self.weight)))
            w_arr[at] = self.weight
            dy = np.tile(self.dyads.reshape(1, -1), (n_r, 1))
            return ([device_put_process_local(wing, NamedSharding(mesh, pw.FACE))],
                    tuple(pw.everywhere(x, mesh) for x in (direct, w_arr, dy)),
                    dict(share=float(self.share[i]), logarithm=self.logarithm))

        def take(self, i, rows, out):
            at = self.row - rows.start
            fold = np.asarray(out["fold"])[at, :3, :3]
            self.potential[i] = self.phase * np.asarray(out["potential"])[at, :, :3]
            self.tensor[i] = self.direct[i] - 0.5 * (fold + fold.conj().T).real
            val, self.slope[i] = cell_slope(self.tensor[i], self.weight, self.dyads, self.logarithm)
            return float(prep.q_weight[self.row] * (self.share[i] * val + self.constant))

        def follow(self, back, slope):
            s_tot = float(np.sum(self.slope)) + sum(float(np.abs(v).sum()) for v in self.potential.values())
            slope.projector = slope.projector + np.full((2, 3), 1e-4 * s_tot)
            back.open = back.open + (1e-4 * s_tot) * bands_orb.rows

    kernel = None
    if with_kernel:
        pair_mat = [0.02 * (_measure(rng, np.ones(6), n=n_mu)[0][0].real if prep.real[iq]
                            else _measure(rng, np.ones(6), n=n_mu)[0][0]) for iq in range(n_q)]
        dm = _hermitian(rng, n_k, 2, 2)
        for ik in range(n_k):
            dm[ik, 0, 0], dm[ik, 1, 1] = carriers[ik, 1] / n_k, carriers[ik, 2] / n_k

        class _FakeKernel(Kernel):
            def line(self, p_obj):
                st = Stack(p_obj, 1)
                for iq in range(n_q):
                    st.put(0, range(iq, iq + 1), _face(pair_mat[iq], mesh))
                return st

            def opened(self, orbitals, *_a):                        # its trace over the electrons has to be the energy
                return _rows(self.on_rows(orbitals, (self.exchange + self.direct) / n_k * orb_rows_np[:, 1:3], 1), mesh)

        kernel = _FakeKernel("fake_eg.h5", 1, omega=0.5, bands=0.4, exchange=0.1, direct=0.0,
                             kgrid=(2, 1, 1), density_matrix=dm, energies=energy[:, 1:3], amplitudes=np.zeros((1, n_k, 1, 1)),
                             shares=np.ones(1), exchange_weight=0.0)

    work = energies.Workspace(prep, rule, _FakeStored(), _FakeField(), fake_closure, chi)
    return work, _FakeCell, kernel, car_rule


def _assert_slopes_close(a, b, atol=1e-12):
    np.testing.assert_allclose(np.asarray(a.rhs), np.asarray(b.rhs), atol=atol)
    np.testing.assert_allclose(np.asarray(a.local), np.asarray(b.local), atol=atol)
    np.testing.assert_allclose(np.asarray(a.projector), np.asarray(b.projector), atol=atol)
    np.testing.assert_allclose(np.asarray(a.core), np.asarray(b.core), atol=atol)
    np.testing.assert_allclose(np.asarray(a.xc), np.asarray(b.xc), atol=atol)
    assert len(a.pairs) == len(b.pairs)
    for (oa, xa), (ob, xb) in zip(a.pairs, b.pairs, strict=True):
        assert oa.first == ob.first and oa.count == ob.count
        np.testing.assert_allclose(np.asarray(xa), np.asarray(xb), atol=atol)


@pytest.mark.parametrize("with_cell", [False, True])
def test_rpa_and_carriers_in_one_run_are_those_of_two_runs(cpu_mesh_2x2, monkeypatch, with_cell):
    """One after the other on the same orbitals, fields and sums.  The carriers are in the trial vectors of their own energy
    and not in those of RPA: with them ``E_c`` is no longer at its best value, and its slope misses a term of first order.
    """
    from gw import band_tail_algebra as algebra
    from gw.forces import energies
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: cfg.head_correction == "full")
    monkeypatch.setattr(algebra, "group_width", lambda *_a, **_kw: 1)
    monkeypatch.setattr(energies, "_SAME_SCREENING", (1.0e9, 1.0e9))
    share = [0.4]
    monkeypatch.setattr(energies, "_carriers_in_trial", lambda prep: share[0])

    def run(rpa, carriers):
        work, cell, kernel, car_rule = _make_synthetic_workspace(cpu_mesh_2x2, with_cell=with_cell, with_kernel=True, whole=False)
        monkeypatch.setattr(energies, "Cell", cell)
        monkeypatch.setattr(quadrature, "carrier_rule", lambda *_a, **_kw: car_rule)
        waiting = set(work.prep.stacks)
        out = (energies.rpa_correlation(work) if rpa else None,
               energies.carrier_energy(work, broadening=ETA, kernel=kernel) if carriers else None)
        assert set(work.prep.stacks) == waiting                     # nothing left behind, nothing shared taken away
        for st in (work.prep.frame, work.prep.closure, work.prep.stored, work.chi.parts[0]):
            st.release()
        return out
    (e_c, slope_rpa), (parts, slope) = run(True, True)
    (e_c_alone, slope_rpa_alone), (parts_alone, slope_alone) = run(True, False)[0], run(False, True)[1]
    assert e_c == pytest.approx(e_c_alone, abs=1e-14, rel=1e-14) and set(parts) == set(parts_alone)
    for key in parts:
        assert parts[key] == pytest.approx(parts_alone[key], abs=1e-14, rel=1e-14), key
    _assert_slopes_close(slope_rpa, slope_rpa_alone, atol=1e-14)
    _assert_slopes_close(slope, slope_alone, atol=1e-14)
    share[0] = 0.0                                                  # what the carriers put into the trial vectors
    (e_c_without, slope_rpa_without), (parts_without, _) = run(True, True)
    assert e_c_without == pytest.approx(e_c, abs=1e-14, rel=1e-14)
    _assert_slopes_close(slope_rpa_without, slope_rpa, atol=1e-14)
    assert abs(parts_without["Sigma_c"] - parts["Sigma_c"]) > 1e-9 * abs(parts["Sigma_c"])


@pytest.mark.parametrize("with_cell", [False, True])
@pytest.mark.parametrize("with_kernel", [False, True])
def test_whole_matrices_and_faces_give_the_same(cpu_mesh_2x2, monkeypatch, with_cell, with_kernel):
    """RPA and carriers from screening to slope: two q at a time as whole matrices, and one by one on faces."""
    from dataclasses import replace
    from gw import band_tail_algebra as algebra
    from gw.forces import energies
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: cfg.head_correction == "full")
    monkeypatch.setattr(energies, "_carriers_in_trial", lambda prep: 0.4 if with_kernel else 0.0)

    def run(whole):                                                 # the same matrices for both, complex at either q
        work, cell, kernel, car_rule = _make_synthetic_workspace(
            cpu_mesh_2x2, with_cell=with_cell, with_kernel=with_kernel, whole=True, deep=not (with_cell or with_kernel))
        monkeypatch.setattr(energies, "Cell", cell)
        monkeypatch.setattr(algebra, "group_width", lambda *_a, **_kw: 2 if whole else 1)
        monkeypatch.setattr(quadrature, "carrier_rule", lambda *_a, **_kw: car_rule)
        if kernel is not None:                                      # the attraction of this W, so that the check passes
            monkeypatch.setattr(energies, "_SAME_SCREENING", (1.0e9, 1.0e9))
            parts, _ = energies.carrier_energy(work, broadening=ETA, kernel=kernel)
            kernel = replace(kernel, direct=parts["attraction"])
            monkeypatch.setattr(energies, "_SAME_SCREENING", (0.05, 0.02))
        out = energies.rpa_correlation(work), energies.carrier_energy(work, broadening=ETA, kernel=kernel)
        for st in (work.prep.frame, work.prep.closure, work.prep.stored, work.chi.parts[0]):
            st.release()
        return out
    ((e_c, slope_rpa), (parts, slope)), ((e_c_face, slope_rpa_face), (parts_face, slope_face)) = run(True), run(False)
    assert e_c == pytest.approx(e_c_face, abs=1e-12, rel=1e-12) and set(parts) == set(parts_face)
    for key in parts:
        assert parts[key] == pytest.approx(parts_face[key], abs=1e-12, rel=1e-12), key
    _assert_slopes_close(slope_rpa, slope_rpa_face)
    _assert_slopes_close(slope, slope_face)


def test_the_average_over_the_cell_around_gamma():
    from gw.forces.head import cell_nodes
    weight, coulomb, dyads = cell_nodes(2.0 * np.eye(3), (2, 2, 2), slab=False, volume=5.0)    # a cube of side 1
    assert weight.sum() == pytest.approx(1.0) and np.einsum("j,jab->ab", weight, dyads) == pytest.approx(
        8.0 * np.pi / 3.0 * np.eye(3), abs=5e-3)
    # int d^3q / q^2 over the cube [-1, 1]^3 is 15.34825.
    assert coulomb.sum() == pytest.approx(8.0 * np.pi * 15.34825 / 2.0 / 5.0, rel=5e-4)
    b = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(0.75), 0.0], [0.0, 0.0, 0.2]])
    weight, coulomb, dyads = cell_nodes(b, (3, 3, 1), slab=True, volume=5.0)
    height, q = np.pi / 0.2, np.sqrt(np.trace(dyads, axis1=1, axis2=2))
    assert weight.sum() == pytest.approx(1.0) and not dyads[:, 2].any() and q.min() > 0.0
    # Between the inscribed circle and that of the same area, for v = (8 pi / q^2)(1 - exp(-q height)).
    def disc(r):
        x = np.linspace(0.0, r, 20001)[1:]
        return np.sum(16.0 * np.pi**2 / x * (1.0 - np.exp(-x * height))) * (x[1] - x[0])
    area = np.sqrt(0.75) / 9.0
    assert disc(1.0 / 6.0) / area / 5.0 < coulomb.sum() < 1.001 * disc(np.sqrt(area / np.pi)) / area / 5.0


def test_the_weights_of_the_omitted_bands():
    from gw.forces.head import _weights
    x, nu = np.array([0.3, 1.7, 5.0]), 0.6
    f_1, f_2, df_1, df_2 = _weights(x, nu)
    np.testing.assert_allclose((f_1, f_2), (1.0 / (x * (x * x + nu * nu)), 1.0 / (x * x + nu * nu)))
    for slope, at in ((df_1, 0), (df_2, 1)):
        np.testing.assert_allclose(slope, (_weights(x + 1e-6, nu)[at] - _weights(x - 1e-6, nu)[at]) / 2e-6, rtol=1e-7)


def test_pairs_of_the_cell_around_gamma(cpu_mesh_2x2):
    """The slopes in the velocity, in the potentials of the wings and in the energies, against differences."""
    from gw.forces import head
    rng, mesh, n_occ, nu = np.random.default_rng(18), cpu_mesh_2x2, 3, 0.4
    e, b = np.sort(rng.uniform(-1.0, 2.0, (2, 8)), axis=1), rng.normal(size=(3, 3))
    e[:, n_occ:], b = e[:, n_occ:] + 1.0, b @ b.T
    v, r, dv, dr = (_random(rng, 3, 2, 8, 8) for _ in range(4))
    de = rng.normal(size=e.shape)
    v, r, dv, dr = (x[..., :4] for x in (v, r, dv, dr))              # all bands by the occupied ones, padded
    pairs = (np.arange(8) >= n_occ)[:, None] & (np.arange(4) < n_occ)

    def value(x):
        d = np.where(pairs, (e + x * de)[:, :, None] - (e + x * de)[:, None, :4], 1.0)
        p, q, s = v + x * dv, r + x * dr, d * d + nu * nu
        first = np.einsum("ab,akni,bkni->kni", b, p.conj(), p) / (d * s)
        return np.sum(pairs * (first - 2.0 * np.einsum("ab,akni,bkni->kni", b, p.conj(), q) / s).real)

    def put(x):
        return tuple(_face(a, mesh) for a in x)
    e_dev, e_occ_dev = pw.everywhere(e, mesh), pw.everywhere(e[:, :4], mesh)
    empty_mask = pw.everywhere(np.arange(8) >= n_occ, mesh)
    occ_mask = pw.everywhere(np.arange(4) < n_occ, mesh)
    nu_dev, b_dev = pw.everywhere(nu, mesh), pw.everywhere(b, mesh)
    v_bar, r_bar, e_bar = head._backward_masked_program(mesh)(
        put(v), put(r), e_dev, e_occ_dev, empty_mask, occ_mask, nu_dev, b_dev)
    found = 2.0 * (np.vdot(dv, np.stack(v_bar)) + np.vdot(dr, np.stack(r_bar))).real
    row_s, col_s = (np.array(pw.here(a)) for a in head._band_slopes_parts_program(mesh)(e_bar))
    row_s[:, :4] -= col_s
    found += np.sum(row_s * de)
    assert found == pytest.approx((value(1e-5) - value(-1e-5)) / 2e-5, rel=1e-7)
    direct, f = head._forward_masked_program(mesh)(put(v), e_dev, e_occ_dev, empty_mask, occ_mask, nu_dev)
    d = np.where(pairs, e[:, :, None] - e[:, None, :4], 1.0)
    np.testing.assert_allclose(np.stack(f), pairs * v / (d * d + nu * nu), atol=1e-13)
    np.testing.assert_allclose(
        direct, np.einsum("akni,bkni->ab", v.conj(), pairs * v / (d * (d * d + nu * nu))), atol=1e-11)


def test_a_response_that_is_not_positive_is_seen():
    """Its Cholesky factor is NaN: so must be the energy, or GATE forces_finite never fires."""
    operands = _stage(False)[2]
    operands[0] = -30.0 * operands[0]
    out = matrices.frequency_stage(local_ops(), operands, nu=1.2, weight=0.3, edge=EDGE, factor=4.0 / EDGE, g_s=2.0)
    assert not np.isfinite(np.trace(np.asarray(out["value"])[0]).real)


def test_one_point_next_to_the_real_axis():
    rng, n, g_s, lowest, z = np.random.default_rng(6), 5, 2.0, 0.05, 0.11 + 0.03j
    factor, angle = 2.0 * g_s / EDGE, 0.5 * np.angle(1.0 / (lowest**2 - z**2))
    x = np.concatenate([[lowest, 0.109, 0.112], rng.uniform(lowest, 2.0, 30)])
    _, total = _measure(rng, x)
    h = np.eye(n) + 0.2 * _random(rng, 1, n, n)
    of_x = [total(lambda x, part=part: 0.05 * getattr(x / (x * x - z * z), part)) for part in ("real", "imag")]
    operands = [*of_x, h, _measure(rng, TWO)[1](lambda x: 1.0 / x), *(_hermitian(rng, 1, n, n) for _ in range(2))]

    def run(a):
        return matrices.near_axis_stage(local_ops(), list(a), angle=angle, factor=factor, g_s=g_s)

    def value(a):
        return float(np.asarray(run(a)["value"]).sum().real)
    out, one = run(operands), np.eye(n)
    k = 2.0 * g_s * _dagger(h) @ (of_x[0] + 1j * of_x[1]) @ h + factor * operands[3]
    s, line = one - np.linalg.inv(one + k), [_dagger(h) @ a @ h for a in operands[4:]]
    np.testing.assert_allclose(out["s"][0] + 1j * np.asarray(out["s"][1]), s, atol=1e-10)
    # S = S_R + i S_I with Hermitian parts.
    exact = _trace([(0.5 * (s + _dagger(s)), line[0]), (-0.5j * (s - _dagger(s)), line[1])])
    assert value(operands) == pytest.approx(exact, rel=1e-10)
    pulled = {0: 2.0 * g_s * h @ out["k_bar"][0] @ _dagger(h), 1: 2.0 * g_s * h @ out["k_bar"][1] @ _dagger(h),
              3: out["static_pull"], 4: h @ out["s"][0] @ _dagger(h), 5: h @ out["s"][1] @ _dagger(h)}
    for i, matrix in pulled.items():
        change = [_hermitian(rng, *a.shape) * np.abs(a).max() if j == i else 0.0 * a for j, a in enumerate(operands)]
        assert _trace([(matrix, change[i])]) == pytest.approx(_slope(value, operands, change), rel=1e-6), i


def test_the_stored_bands_are_taken_out_of_the_closure():
    """Closure moments between fields minus stored ones between points, energies over the edge."""
    rng, n = np.random.default_rng(7), 5
    h, closure, stored, above = np.eye(n) + 0.2 * _random(rng, 1, n, n), [], [], []
    for _ in range(2):
        low, _ = _measure(rng, rng.uniform(0.1, 2.0, 12))
        high, total = _measure(rng, TWO)
        closure += [_dagger(h) @ a @ h + EDGE**k * b for k, (a, b) in enumerate(zip(low, high))]
        stored += low
        above.append([*high, total(lambda x: 1.0 / x)])
    first, second = ([jnp.asarray(a) for a in (*closure[i:i + 4], *stored[i:i + 4], h)] for i in (0, 4))
    out = matrices.tail_stage(local_ops(), first, edge=EDGE, factor=1.0)
    carriers = matrices.carrier_stage(local_ops(), [*second, *out["t"]], edge=EDGE)
    for found, exact, loose in zip((out["occupied"], carriers), above, (3e-3, 1e-9)):
        # The occupied moments are made fit to be inverted, which ripples good ones a little; the static
        # value of either set has the trial functions of those.
        for k, (a, b) in enumerate(zip(found, exact)):
            assert np.abs(a - b).max() < (1e-2 if k == 4 else loose) * np.abs(b).max(), k


# ---------------------------------------------------------------------------
# Sums over stored bands
# ---------------------------------------------------------------------------

ENERGY = np.array([[-0.9, -0.41, -0.15, -0.013, 0.113, 0.21, 0.37, 1.7],
                   [-0.8, -0.52, -0.06, -0.031, 0.142, 0.18, 0.58, 2.1]])
N_OCC, GAP = 4, 0.1


def _summed(terms, n_channels):
    """``(channel, k, outer, internal)``: the sum of all terms, and with the derivative of either factor."""
    out = np.zeros((3, n_channels, *ENERGY.shape, ENERGY.shape[1]))
    for t in terms:
        for i, (f, g) in enumerate(((t.f, t.g), (t.df, t.g), (t.f, t.dg))):
            pair = t.share * f[:, :, None] * g[:, None]
            out[i, t.cos] += pair.real
            if t.sin is not None:
                out[i, t.sin] += pair.imag
    return out


def _check_slopes(make, n_channels):
    """``df`` and ``dg`` of every term against differences of the terms."""
    here, h = _summed(make(ENERGY), n_channels), 1e-5
    up, down = (list(make(ENERGY + s * h)) for s in (1.0, -1.0))
    for i, name in ((1, "f"), (2, "g")):
        def swapped(moved):
            return [NS(cos=t.cos, sin=t.sin, share=t.share, f=t.f, g=t.g, df=m.f, dg=m.g)
                    for t, m in zip(make(ENERGY), moved)]
        slope = (_summed(swapped(up), n_channels)[i] - _summed(swapped(down), n_channels)[i]) / (2.0 * h)
        np.testing.assert_allclose(here[i], slope, atol=1e-6 * max(np.abs(slope).max(), 1.0), err_msg=f"d{name}")
    return here[0]


def test_powers_and_exponentials_of_a_transition():
    weight = np.random.default_rng(8).normal(size=ENERGY.shape)
    d = ENERGY[:, None, :] - ENERGY[:, :, None]                     # e_a - e_n
    found = _check_slopes(lambda e: bands.power_terms(e, weight, 2), 6)
    assert not found[:2].any()
    for kappa in range(4):
        np.testing.assert_allclose(found[2 + kappa], weight[:, :, None] * d**kappa, atol=1e-12)
    times = [0.8j, 2.0 + 0.3j, 5.0j]
    found = _check_slopes(lambda e: bands.response_terms(e, N_OCC, times, first=1), 5)
    filled = np.arange(8) < N_OCC
    pairs = filled[:, None] & ~filled
    for channel, exact in ((1, np.exp(-0.8 * d)), (2, np.exp(1j * times[1] * d).real),
                           (3, np.exp(1j * times[1] * d).imag), (4, np.exp(-5.0 * d))):
        np.testing.assert_allclose(found[channel], np.where(pairs, exact, 0.0), atol=1e-12)


@pytest.mark.parametrize("name", ["shallow", "both"])
def test_sigma_of_a_carrier(carrier_rules, name):
    """Internal electrons lower a state, internal holes raise it; an excitation ``w`` screens."""
    gap, depth, eta, rule, line = carrier_rules[name]
    electron = ENERGY - gap
    held = np.where(ENERGY > 0.0, electron <= depth[0], -ENERGY <= depth[1])
    weight = held * np.where(ENERGY > 0.0, 0.7, -0.4)
    assert (weight > 0.0).any() and (weight < 0.0).any()
    found = _check_slopes(lambda e: bands.carrier_terms(e, N_OCC, weight, gap, line), line.c.shape[1])
    w = np.array([gap, 0.17, 0.4, 3.0])
    found = np.einsum("lkna,sl,ws->wkna", found, line.c, _samples(w, rule, line))
    empty = np.arange(8) >= N_OCC
    d = ENERGY[:, None, :] - ENERGY[:, :, None]
    x = np.where(empty, d, -d) + w[:, None, None, None]
    exact = np.where(empty, -1.0, 1.0) * weight[:, :, None] * x / (x * x + eta * eta)
    assert (np.abs(found - exact) * np.hypot(x, eta)).max() < 1.05 * line.error


def _face(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.FACE))


def _rows(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.ROWS))


def test_the_states_follow_the_hamiltonian(cpu_mesh_2x2):
    """``sum_n w(e_n) <n|O|n>`` in the eigenstates of ``H + x D``, two of them degenerate at ``x = 0``."""
    rng, n = np.random.default_rng(9), 8
    e = np.sort(rng.uniform(0.0, 2.0, (2, n)), axis=1)
    e[0, 4] = e[0, 3]
    o, d = _hermitian(rng, 2, n, n), _hermitian(rng, 2, n, n)
    before = _random(rng, 2, n, n)
    t = np.asarray(bands.add_mixing(_face(before, cpu_mesh_2x2), _face(o, cpu_mesh_2x2), e, np.exp(-e), -np.exp(-e),
                                    cpu_mesh_2x2)) - before

    def value(x):
        w, u = np.linalg.eigh(np.eye(n) * e[:, None] + x * d)
        return np.einsum("kn,kmn,kml,kln->", np.exp(-w), u.conj(), o, u).real
    assert np.einsum("kmn,knm->", t, d).real == pytest.approx((value(1e-4) - value(-1e-4)) / 2e-4, rel=1e-6)


# ---------------------------------------------------------------------------
# Rows of plane waves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cap", [None, 2048])
def test_products_of_distributed_rows(cpu_mesh_2x2, monkeypatch, cap):
    """Also with a few plane waves at a time."""
    from runtime import tiles
    mesh, programs = cpu_mesh_2x2, (pw._combine_program, pw._overlap_program)
    if cap:
        monkeypatch.setattr(tiles, "PJRT_DOUBLE_BUF_BYTES", cap)
    for program in programs:
        program.cache_clear()
    rng = np.random.default_rng(10)
    a, b, matrix = _random(rng, 2, 8, 37), _random(rng, 2, 12, 37), _random(rng, 2, 8, 12)
    for conj, m in ((False, matrix), (True, matrix.conj())):
        found = pw.combine(_face(matrix, mesh), _rows(b, mesh), mesh, conj=conj)
        np.testing.assert_allclose(found, m @ b, atol=1e-12)
        assert found.sharding.spec == pw.ROWS
        both = pw.combine_all([_face(x * matrix, mesh) for x in (1.0, -2.0, 0.5)], _rows(b, mesh), mesh, conj=conj)
        for x, found in zip((1.0, -2.0, 0.5), both):
            np.testing.assert_allclose(found, x * m @ b, atol=1e-12)
            assert found.sharding.spec == pw.ROWS
    found = pw.overlaps(_rows(a, mesh), _rows(b, mesh), mesh)
    np.testing.assert_allclose(found, a.conj() @ np.swapaxes(b, 1, 2), atol=1e-12)
    assert found.sharding.spec == pw.FACE
    for program in programs:
        program.cache_clear()


def test_a_part_of_the_points_of_every_rank(cpu_mesh_2x2):
    matrix = _random(np.random.default_rng(11), 2, 16, 32)          # 4 and 8 points on each of 4 ranks
    for axis, size, start, count in ((1, 4, 1, 2), (2, 8, 5, 3), (1, 4, 0, 4)):
        on = (size * np.arange(4)[:, None] + start + np.arange(count)).ravel()
        found = pw.part(_face(matrix, cpu_mesh_2x2), axis, start, count, cpu_mesh_2x2)
        np.testing.assert_array_equal(found, np.take(matrix, on, axis=axis))


@pytest.mark.parametrize("roomy", [False, True])
def test_matrices_that_wait(cpu_mesh_2x2, roomy):
    """Rows of matrices, their mixtures and sums: the same from the host and from the devices."""
    from gw.forces.preparation import Joined, Preparation, Stack
    rng, mesh, n, prep = np.random.default_rng(18), cpu_mesh_2x2, 4, object.__new__(Preparation)
    prep.mesh, prep.n_q, prep.n_mu, prep.real, prep.q_weight = mesh, 3, n, np.zeros(3, bool), np.array([0.5, 0.3, 0.2])
    prep.receipt, prep.stacks, prep.roomy = {}, set(), lambda size=0.0: roomy
    x, w, every_q = _hermitian(rng, 3, 3, n, n), rng.normal(size=(2, 3)), range(3)
    two, one = Stack(prep, 2), Stack(prep, 1)
    assert two.store.tier == ("device" if roomy else "host") and not np.asarray(two.get(1, every_q)).any()
    for rows in (range(0, 2), range(2, 3)):                         # two groups of q
        for row, (stack, at) in enumerate(((two, 0), (two, 1), (one, 0))):
            stack.put(at, rows, _face(x[row, rows.start:rows.stop], mesh))
        got = Joined(two, one).mixed(w, rows)
        np.testing.assert_allclose(np.stack(got), np.einsum("rl,lqmn->rqmn", w, x[:, rows.start:rows.stop]), atol=1e-14)
    from common.hermitian_pack import hermitian_pack_shape
    p_shape = hermitian_pack_shape(n, mesh)
    size = 3 * (float(np.prod(p_shape)) if p_shape is not None else float(n * n)) * 16.0 / mesh.size
    assert (two.promised, two.host_bytes, one.host_bytes) == ((0.0, 0.0, 0.0) if roomy else (0.0, 2 * size, size))
    assert Stack(prep, 1).promised == (0.0 if roomy else size) and len(prep.stacks) == 3
    for _ in range(2):                                              # a stack of one row is all of its array
        one.add(w[:, :1], every_q, [_face(x[0], mesh), _face(x[1], mesh)])
    found = x[2] + 2.0 * prep.q_weight[:, None, None] * (w[0, 0] * x[0] + w[1, 0] * x[1])
    np.testing.assert_allclose(one.all_q(0), found, atol=1e-14)
    np.testing.assert_array_equal(Joined(two, one, 0).n, 2)


@pytest.mark.parametrize("spins", [1, 2])
def test_waves_from_values_at_the_points(cpu_mesh_2x2, spins):
    """``<x|open> = sum_mu conj(x(r_mu)) Q(mu)`` for points between those of the grid."""
    rng, mesh, grid, n_mu = np.random.default_rng(17), cpu_mesh_2x2, (4, 5, 6), 7
    k, g = np.array([[0.0, 0, 0], [0.5, 0, 0.25]]), rng.integers(-2, 3, (2, 9, 3))
    live = np.arange(9) < np.array([9, 6])[:, None]
    basis = NS(canonical_indices=rng.integers(0, 50, (n_mu, 3)), lattice=(50, 40, 60))
    r = basis.canonical_indices / np.asarray(basis.lattice)
    x, q = _random(rng, 2, 4, 9 * spins) * np.tile(live, spins)[:, None], _random(rng, 2, 4, n_mu * spins)
    opened = np.asarray(pw.from_points(_rows(q, mesh), NS(grid=grid, k_crys=k, g=g, live=live), basis.canonical_indices,
                                       basis.lattice, mesh))
    values = np.einsum("knsg,kgm->knms", x.reshape(2, 4, spins, 9), np.exp(
        2j * np.pi * (g + k[:, None]) @ r.T)).reshape(2, 4, -1) / np.sqrt(np.prod(grid))
    np.testing.assert_allclose(np.einsum("kmg,kng->kmn", x.conj(), opened), np.einsum("kmx,knx->kmn", values.conj(), q), atol=1e-12)
    assert not opened[1][:, np.tile(~live[1], spins)].any()


@pytest.mark.parametrize("spins", [1, 2])
def test_products_on_the_grid_summed_over_k(cpu_mesh_2x2, spins):
    """``T_k = sum_q V_(k-q) A_q`` and ``Y_k = sum_q G_(k+q) A_q^*`` against sums over plane waves.

    Of spinors, every component at the point with every component of the function.
    """
    rng, mesh, kgrid, n_mu = np.random.default_rng(12), cpu_mesh_2x2, (3, 1, 2), 4
    n_c = np.asarray(kgrid)
    m = np.stack(np.meshgrid(*map(np.arange, kgrid), indexing="ij"), -1).reshape(-1, 3)
    m = m[rng.permutation(len(m))]                                  # any order of k
    box = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)

    def sphere(m, radius):
        lists = [box[np.sum((box + x / n_c) ** 2, axis=1) < radius**2] for x in m]
        size = max(map(len, lists)) + 1
        return (np.stack([np.pad(g, ((0, size - len(g)), (0, 0))) for g in lists]),
                np.arange(size) < np.array([len(g) for g in lists])[:, None])
    g, live = sphere(m, 1.6)
    q = m[[4, 0, 3]]                                                # a part of the grid
    q_g, q_live = sphere(q, 2.1)
    spheres = pw.Spheres((9, 9, 9), kgrid, m / n_c, pw.grid_place(m / n_c, kgrid), g, live, spins=spins)
    shape = len(m), n_mu, spins, spins, g.shape[1]                  # (k, point, its component, that of the function, G)
    v, inner = (_random(rng, *shape) * live[:, None, None, None] for _ in range(2))
    a = _random(rng, len(q), n_mu, q_g.shape[1]) * q_live[:, None]
    # Every function on the integer momenta of the supercell.
    size = 2 * 8 * n_c + 1

    def cells(m, g):
        return tuple(np.moveaxis((g * n_c + m[:, None]) % size, -1, 0))

    def spread(x, m, g, live):
        out = np.zeros((n_mu, *size), complex)
        for i, on in enumerate(live):
            out[(slice(None), *(c[i, on] for c in cells(m, g)))] = x[i][:, on]
        return out

    def product(x, sign):
        total = np.zeros((n_mu, *size), complex)
        for i, j in zip(*np.nonzero(q_live)):
            shift = tuple(sign * (q_g[i, j] * n_c + q[i]))
            total += (a if sign > 0 else a.conj())[i, :, j, None, None, None] * np.roll(x, shift, axis=(1, 2, 3))
        return np.moveaxis(total[(slice(None), *cells(m, g))], 0, 1) * live[:, None]
    # Two terms: T = V A + 2 V' A and Y = G A^*, Y' = 2 G A^*.
    v_rows, inner_rows = (_rows(x.reshape(len(m), n_mu * spins, -1), mesh) for x in (v, inner))
    found = pw.Convolution(spheres, q / n_c, q_g, q_live, mesh)(
        [_rows(a, mesh)], [v_rows, inner_rows], [inner_rows], ((0, 0, 0, 1.0), (0, 1, 0, 2.0)))
    for x, y, sign in ((found[0][0], v + 2.0 * inner, 1), (found[1][0], inner, -1), (found[1][1], 2.0 * inner, -1)):
        x = np.asarray(x).reshape(shape)
        for i, j in np.ndindex(spins, spins):
            np.testing.assert_allclose(x[:, :, i, j], product(spread(y[:, :, i, j], m, g, live), sign), atol=1e-11)
    with pytest.raises(ValueError, match="GATE forces_kgrid"):
        pw.grid_place(m / n_c + 0.1, kgrid)


def _even_in_time(a, *waves, spins=1):
    """Entry 2 (k = 2/3) becomes the time-reversed entry 1, and entry 0 (Gamma) its own; ``waves``: axes of G.

    For ``spins = 2`` these axes run over both components, and time reversal is ``i sigma_y`` with the conjugate.
    """
    turned = np.conj(a)
    for axis in waves:
        n = a.shape[axis] // spins
        turn = np.kron([[0.0, 1.0], [-1.0, 0.0]] if spins == 2 else [[1.0]], np.eye(n)[::-1])
        turned = np.moveaxis(np.tensordot(turn, turned, (1, axis)), 0, axis)
    return np.stack([0.5 * (a[0] + turned[0]), a[1], turned[1]])


@pytest.mark.parametrize("spins", [1, 2])
@pytest.mark.parametrize("even", [False, True])
def test_the_stored_bands_backwards(cpu_mesh_2x2, even, spins):
    """``sum f(e_n) g(e_a) <a|F|n> Z <F n|a>`` when the Hamiltonian changes, for a crystal of 9 plane waves per k.

    All bands are stored and every point of the grid is an interpolation point, so nothing is left out.  With
    time reversal one half of every complex term is enough.  The bands of spinors are Kramers pairs.
    """
    rng, mesh, times = np.random.default_rng(16), cpu_mesh_2x2, [0.7j, 1.1 + 0.4j]
    n_b, n_occ = 9 * spins, 3 * spins
    k = np.array([[0.0, 0, 0], [1 / 3, 0, 0], [2 / 3, 0, 0]])
    g = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)]) - np.array([0, 0, 1])[:, None, None] * [1, 0, 0]
    r = np.stack(np.meshgrid(np.arange(8) / 8, np.arange(8) / 8, [0.0], indexing="ij"), -1).reshape(-1, 3)
    plus = (np.arange(3)[:, None] + np.arange(3)) % 3               # [k, q]: k + q
    waves = np.exp(2j * np.pi * (g + k[:, None]) @ r.T)             # of the orbitals, and of the fields as well
    fields, h, d = _random(rng, 3, 64, 9), _hermitian(rng, 3, n_b, n_b), 0.1 * _hermitian(rng, 3, n_b, n_b)
    z = 0.01 * _hermitian(rng, 3, 7, 64, 64)                        # (q, channel, nu, nu)
    if even:
        fields, z = _even_in_time(fields, 2), _even_in_time(z)
        h, d = (_even_in_time(x, 1, 2, spins=spins) for x in (h, d))
    f_r, u = fields @ waves, np.linalg.eigh(h)[1]                   # (q, nu, r)
    h = (u * np.repeat([-0.9, -0.4, -0.05, 0.1, 0.3, 0.5, 0.9, 1.4, 1.8], spins)) @ _dagger(u)

    def on_grid(c):
        """Rows of coefficients at all points, components fastest."""
        return np.moveaxis(c.reshape(*c.shape[:2], spins, 9) @ waves[:, None] / 8.0, 2, 3).reshape(*c.shape[:2], -1)

    def terms(e):
        return [*bands.response_terms(e, n_occ, times), *bands.power_terms(e, (np.arange(n_b) < n_occ) + 0.0 * e, 3)]

    def value(x):
        e, c = np.linalg.eigh(h + x * d)
        psi, total = on_grid(np.swapaxes(c, 1, 2)).reshape(3, n_b, -1, spins), 0.0
        for q in range(3):
            b = np.einsum("kars,vr,knrs->kanv", psi[plus[:, q]].conj(), f_r[q], psi, optimize=True)
            zb = np.einsum("kanv,cvw,kanw->ckan", b, z[q], b.conj(), optimize=True).real
            for t in terms(e):
                pair = t.share * t.g[plus[:, q]][:, :, None] * t.f[:, None]
                total += np.sum(pair.real * zb[t.cos]) + (0.0 if t.sin is None else np.sum(pair.imag * zb[t.sin]))
        return total / 3.0
    e, c = np.linalg.eigh(h)
    c = np.swapaxes(c, 1, 2)                                        # rows of coefficients

    def orbitals(count):
        on = np.minimum(np.arange(-(-count // 4) * 4), count - 1)
        rows = c[:, on] * (np.arange(len(on)) < count)[:, None]
        return pw.Orbitals(_rows(rows, mesh), _face(on_grid(rows), mesh), e[:, on], 0, count)
    live, stored = np.ones((3, 9), bool), object.__new__(bands.StoredBands)
    stored.mesh, stored.chunk, stored.wide, stored.opposite = mesh, 5, 13, None
    stored.prep = NS(n_mu=64, n_q=3, even=even, fields=_rows(fields, mesh))
    stored.spheres = pw.Spheres((8, 8, 1), (3, 1, 1), k, np.arange(3), g, live, spins=spins)
    stored.bands, stored.occupied = orbitals(n_b), orbitals(n_occ)
    stored.by_point = _face(np.swapaxes(np.asarray(stored.bands.points), 1, 2), mesh)
    stored.frame = _face(np.swapaxes(f_r, 1, 2), mesh)              # the fields at the points
    stored.convolution = pw.Convolution(stored.spheres, k, g, live, mesh)
    back, outer = bands.Backward(stored), bands.Outer(stored.occupied, mesh)
    back.add(terms(e), NS(all_q=lambda channel: _face(z[:, channel], mesh)), outer)
    # Changes among the stored bands and among the occupied ones, <n|dH|chi_n>, and of those into the empty ones.
    found = sum(2.0 * np.vdot(np.einsum("kgh,knh->kng", d, o.rows), back.rotation(o, x.mixing)).real
                for x, o in ((back, stored.bands), (outer, stored.occupied)))
    turn = c[:, n_occ:].conj() @ d @ np.swapaxes(c[:, :n_occ], 1, 2)    # <a|D|i>
    change = np.einsum("kai,kag->kig", turn / (e[:, None, :n_occ] - e[:, n_occ:, None]), c[:, n_occ:])
    found += 2.0 * np.vdot(change, np.asarray(outer.open)[:, :n_occ]).real
    slope = (8.0 * (value(5e-4) - value(-5e-4)) - (value(1e-3) - value(-1e-3))) / 6e-3
    assert found == pytest.approx(slope, rel=1e-8)


@pytest.mark.parametrize("spins", [1, 2])
def test_the_kernel_of_excitons_when_the_orbitals_change(cpu_mesh_2x2, spins):
    """Exchange and attraction of two excitons, for a crystal of 9 plane waves per k and any change of all orbitals.

    Every point of the grid is an interpolation point: the slope with the changed orbital on the grid is the exact one.
    """
    from gw.forces.kernel import Kernel
    rng, mesh, grid, n_v, n_c, v_weight = np.random.default_rng(23), cpu_mesh_2x2, (8, 8, 1), 2, 3, 0.8
    k = np.array([[0.0, 0, 0], [1 / 3, 0, 0], [2 / 3, 0, 0]])
    g = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)]) - np.array([0, 0, 1])[:, None, None] * [1, 0, 0]
    index = np.stack(np.meshgrid(np.arange(8), np.arange(8), [0], indexing="ij"), -1).reshape(-1, 3)
    waves = np.exp(2j * np.pi * (g + k[:, None]) @ (index / 8.0).T) / 8.0
    plus = (np.arange(3)[:, None] + np.arange(3)) % 3               # [k, q]: k + q
    fields, z = _even_in_time(_random(rng, 3, 64, 9), 2), _even_in_time(0.01 * _hermitian(rng, 3, 64, 64))
    f_r, live, v = 8.0 * fields @ waves, np.ones((3, 9), bool), rng.uniform(size=(3, 9))
    a, shares = _random(rng, 2, 3, n_c, n_v), np.array([0.3, 0.7])
    c, d = _random(rng, 3, n_v + n_c, 9 * spins), _random(rng, 3, n_v + n_c, 9 * spins)

    def on_grid(rows):                                              # (k, n, r, s)
        return np.moveaxis(rows.reshape(3, -1, spins, 9) @ waves[:, None], 2, 3)

    def value(x):
        psi, exchange, attraction = on_grid(c + x * d), 0.0, 0.0
        for share, amp in zip(shares, a):
            rho = np.einsum("kcrs,kcv,kvrs->r", psi[:, n_v:], amp, psi[:, :n_v].conj()).reshape(grid)
            waves_0 = np.fft.fftn(rho)[tuple(g[0].T % np.array(grid)[:, None])]
            exchange += v_weight * share * np.sum(v[0] * np.abs(waves_0) ** 2)
            for q in range(3):
                to = psi[plus[:, q]]
                e, h = (np.einsum("kars,xr,knrs->kanx", to[:, on].conj(), f_r[q], psi[:, on], optimize=True)
                        for on in (slice(n_v, None), slice(0, n_v)))
                # <c'|F|c>^* Z <v'|F|v>, electron and hole from k to k + q
                attraction += share * np.einsum("kcv,kdu,kdcx,xy,kuvy->", amp.conj(), amp[plus[:, q]], e.conj(), z[q].conj(),
                                                h, optimize=True).real
        return exchange, attraction

    def total(x):
        return sum(value(x))
    slope = (8.0 * (total(1e-3) - total(-1e-3)) - (total(2e-3) - total(-2e-3))) / 1.2e-2
    pad = np.pad(c, ((0, 0), (1, 2), (0, 0)))                       # the window begins one band higher
    pad[:, 0] = _random(rng, 3, 9 * spins)
    orbitals = pw.Orbitals(_rows(pad, mesh), _face(on_grid(pad).reshape(3, 8, -1), mesh), np.zeros((3, 8)), 2, 6)
    stored = object.__new__(bands.StoredBands)
    stored.mesh, stored.chunk, stored.wide, stored.opposite = mesh, 5, 13, None
    basis = NS(lattice=grid, packed_indices=index, canonical_indices=index, active_mask=np.ones(64))
    stored.prep = NS(n_mu=64, n_q=3, n_occ=3 + n_v, even=True, fields=_rows(fields, mesh), meta=NS(mu_basis=basis), lap=lambda *_a: None,
                     potentials=NS(q=k, g=np.moveaxis(g, 1, 2), live=live, v=v))
    stored.spheres = pw.Spheres(grid, (3, 1, 1), k, np.arange(3), g, live, spins=spins)
    stored.frame = _face(np.swapaxes(f_r, 1, 2), mesh)              # the fields at the points
    stored.convolution = pw.Convolution(stored.spheres, k, g, live, mesh)

    def times(u, on):
        return np.moveaxis((np.asarray(u).reshape(-1, 1) * on_grid(np.asarray(on.rows))), 3, 2) @ np.swapaxes(waves.conj(), 1, 2)[:, None]
    field = NS(grid=grid, on=lambda u, on: _rows(times(u, on).reshape(3, 8, -1), mesh), density=lambda on, chi: 2.0 * np.sum(
        (on_grid(np.asarray(on.rows)).conj() * on_grid(np.asarray(chi))).real, axis=(0, 1, 3)))
    exchange, attraction = value(0.0)
    kernel = Kernel("", 3, 0.0, 0.0, exchange, attraction, (3, 1, 1), np.zeros((3, 5, 5)), np.zeros((3, 5)), a, shares, v_weight)
    opened = kernel.opened(orbitals, stored, field, NS(all_q=lambda row: _face(z, mesh)), 0)
    assert 2.0 * np.vdot(d, np.asarray(opened)[:, 1:6]).real == pytest.approx(slope, rel=1e-8)
    assert not np.asarray(opened)[:, [0, 6, 7]].any()
    r = kernel.overlaps(orbitals, opened, stored.prep.n_occ, mesh)  # electrons and holes have the two energies each
    np.testing.assert_allclose(np.einsum("knn->n", r)[3:6].sum().real, exchange + attraction, rtol=1e-10)
    turned = pw.Orbitals(orbitals.rows * jnp.asarray(np.exp(1j * np.arange(8)))[:, None], orbitals.points, orbitals.energy, 2, 6)
    with pytest.raises(ValueError, match="GATE exciton_gradient_orbitals"):
        kernel.overlaps(turned, kernel.opened(turned, stored, field, NS(all_q=lambda row: _face(z, mesh)), 0), 5, mesh)


def test_real_functions_take_the_short_way(cpu_mesh_2x2):
    """Where k = -k, real rows and two points per transform give what complex arithmetic gives."""
    rng, mesh, n_b, n_mu, grid = np.random.default_rng(18), cpu_mesh_2x2, 7, 12, (12, 12, 1)
    k, box = np.array([[0.0, 0, 0], [0.5, 0, 0]]), np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    live = np.arange(9) < np.array([[9], [6]])                      # k = 1/2 has G = -1 and 0 along x
    g = box * live[..., None]
    partner = pw.partners(k, g, live, grid)
    np.testing.assert_array_equal(np.take_along_axis(g, partner[..., None], 1)[live],
                                  (-g - np.rint(2.0 * k)[:, None].astype(int))[live])
    assert pw.partners(k + [0.25, 0, 0], g, live, grid) is None

    def even(x):                                                    # coefficients of functions that are real in r
        return 0.5 * (x + np.conj(np.take_along_axis(x, partner[:, None], 2))) * live[:, None]
    waves = np.exp(2j * np.pi * (g + k[:, None]) @ (rng.integers(0, 12, (n_mu, 3)) * [1, 1, 0] / 12).T)
    phase = np.exp(2j * np.pi * rng.uniform(size=(2, n_b, 1)))
    c = np.pad(even(_random(rng, 2, n_b, 9)) * phase, ((0, 0), (0, 1), (0, 0)))
    fields, half = even(_random(rng, 2, n_mu, 9)), rng.normal(size=(2, n_mu, n_mu))
    f, h, spheres = rng.uniform(size=(2, n_b)), rng.uniform(size=(2, n_b)), pw.Spheres(
        grid, (2, 1, 1), k, np.arange(2), g, live, partner)
    places = pw.everywhere(partner, mesh)
    orbitals = pw.Orbitals(_rows(c, mesh), _face(c @ waves, mesh), np.zeros((2, 8)), 0, n_b,
                           pw.split(_rows(c, mesh), places, mesh))
    np.testing.assert_allclose(pw.join(orbitals.split, places, mesh), c, atol=1e-14)

    def act(real):
        stored = object.__new__(bands.StoredBands)
        stored.mesh, stored.spheres = mesh, spheres
        stored.prep = NS(n_mu=n_mu, even=True, fields=_rows(fields.real - fields.imag if real else fields, mesh))
        stored.chunk, stored.wide = 1, 2
        stored.bands = stored.occupied = orbitals
        stored.by_point = _face(np.swapaxes(c @ waves, 1, 2), mesh)
        stored.convolution = pw.Convolution(spheres, k, g, live, mesh)
        stored.opposite = (places, places) if real else None
        inner, y = stored.act([_face(half if real else half + 0.0j, mesh)], bands.Outer(orbitals, mesh), [f], [h],
                              ((0, 0, 0, 1.0),))
        return [*next(inner), y[0]]
    for x, y in zip(act(True), act(False)):
        assert np.abs(y).max() > 0.1
        np.testing.assert_allclose(x, y, atol=1e-11 * np.abs(y).max())


@pytest.mark.parametrize("spins", [1, 2])
def test_coupling_between_real_numbers(spins):
    """``Re sum conj(f_s) C_st g_t`` from real and imaginary parts of all components with the real form of ``C``."""
    from gw import band_tail_electrons as bte
    rng, n_x = np.random.default_rng(23), 5
    f, g = _random(rng, spins, n_x), _random(rng, spins, n_x)
    c = _random(rng, 3, spins, spins, n_x, n_x) if spins == 2 else rng.normal(size=(3, 1, 1, n_x, n_x))
    real = np.asarray(bte.real_coupling(jnp.asarray(c)))
    if spins == 1:                                                  # the same for both parts
        real = np.einsum("pq,mxy->mpqxy", np.eye(2), real[:, 0, 0])
    f_parts, g_parts = (np.concatenate([x.real, x.imag]) for x in (f, g))
    np.testing.assert_allclose(np.einsum("px,mpqxy,qy->m", f_parts, real, g_parts),
                               np.einsum("sx,mstxy,ty->m", f.conj(), c, g).real, rtol=1e-12)


@pytest.mark.parametrize("spins", [1, 2])
def test_one_atom_with_a_coupling_between_the_components(spins):
    """``sum d_i Re <f| b^T C_m b |g>`` over the pull ``half basis^T``, via ``bte.atom_matrices_program``."""
    from jax.sharding import Mesh
    from gw import band_tail_electrons as bte, band_tail_moments as btm
    rng, n_s, n_x, rank, n = np.random.default_rng(23), 11, 5, 4, 3
    phi, b = _random(rng, 2, n, spins, n_s), rng.normal(size=(n_x, n_s))
    c = _random(rng, 3, spins, spins, n_x, n_x) if spins == 2 else rng.normal(size=(3, 1, 1, n_x, n_x))
    half, basis, shift = rng.normal(size=(n_s, 3, rank)), rng.normal(size=(n_s, rank)), jnp.asarray(rng.uniform(size=n))
    mesh = Mesh(np.array(jax.devices("cpu")[:1]).reshape(1, 1), ("x", "y"))
    b_j = jnp.asarray(b)
    env = btm._envelope_weights(b_j)
    local_f = jnp.diag(env)[None]                                   # exact sphere basis (n_l = n_s)
    n_mix = 4 if spins == 2 else 1
    parts = jnp.asarray(np.concatenate([phi.real, phi.imag], axis=2))[None]  # (1, 2, n, 2*spins, n_s)
    phi_parts = bte._atom_parts(parts, n_mix)
    h_leg = bte._on_local_functions(phi_parts, local_f, -shift, jnp.ones(n), 0.0)
    rho = jnp.einsum("aunqjml,aunqps->ajmlps", h_leg, phi_parts)
    c_real = bte.real_coupling(jnp.asarray(c))[None]
    n_r = n_s
    _, _, _, val = bte.atom_matrices_program(mesh, n_r, 1)(
        jnp.int32(0), jnp.int32(0), jnp.asarray(half)[None], jnp.zeros((3, n_r)),
        jnp.arange(n_s, dtype=jnp.int32)[None], jnp.asarray(basis)[None],
        b_j[None], c_real, local_f, rho,
    )
    found = float(np.asarray(val)[0]) * (n_r ** 2)
    each = np.einsum("unis,xs,mijxy,yt,vnjt,skr,tr->kmuvn", phi.conj(), b, c, b, phi, half, basis, optimize=True).real
    d = np.asarray(btm._pair_coefficients(shift))
    exact = sum(d[i, 0] * x[0, 0] + d[i, 1] * (x[0, 1] + x[1, 0]) + d[i, 2] * x[1, 1]
                for i, x in enumerate(each[k - 1, m - 1] for k, m in btm._POWERS))
    np.testing.assert_allclose(found, float(np.sum(exact)), rtol=1e-12)


# ---------------------------------------------------------------------------
# The linear solver
# ---------------------------------------------------------------------------

def test_conjugate_gradients_and_their_refusals(cpu_mesh_2x2):
    rng, mesh, n = np.random.default_rng(13), cpu_mesh_2x2, 12
    a = _random(rng, 2, n, 2 * n)
    a = a @ _dagger(a) + 0.5 * np.eye(n)
    b, inverse = _random(rng, 2, 4, n), 1.0 / np.einsum("kgg->kg", a).real[:, None]

    def solve(a, b, **options):
        return meanfield.conjugate_gradients(
            lambda x: jnp.einsum("kgh,knh->kng", a, x), _rows(b, mesh), lambda r: r * inverse, mesh,
            what="test", **options)
    x, steps = solve(a, b, tol=1e-10)
    np.testing.assert_allclose(x, np.swapaxes(np.linalg.solve(a, np.swapaxes(b, 1, 2)), 1, 2), rtol=1e-7)
    assert 1 < steps < 200 and solve(a, 0.0 * b)[1] == 0
    with pytest.raises(ValueError, match="GATE forces_response: got: a direction of curvature"):
        solve(a - 3.0 * n * np.eye(n), b)
    with pytest.raises(ValueError, match="GATE forces_response: got: a residual of .* after 2 steps"):
        solve(a, b, max_steps=2)
    with pytest.raises(ValueError, match="GATE forces_response"):
        solve(a, b * np.nan)


# ---------------------------------------------------------------------------
# Weights, output, deck keys
# ---------------------------------------------------------------------------

def test_an_exciton_as_electrons_minus_holes(tmp_path):
    from gw.forces import exciton_weights, read_weights
    rng = np.random.default_rng(14)
    a = _random(rng, 3, 2, 4)                                       # k, conduction, valence; both ascend
    p = exciton_weights(a, n_occ=5)
    assert p.shape == (3, 7) and p[:, 5:].sum() == pytest.approx(1.0) and not p[:, 0].any()
    np.testing.assert_allclose(p.sum(axis=1), 0.0, atol=1e-15)
    one = np.zeros((1, 2, 4))
    one[0, 1, 3] = 2.0j.imag                                        # highest valence to second conduction band
    np.testing.assert_allclose(exciton_weights(one, 5), [[0, 0, 0, 0, -1, 0, 1]])
    # The second state of a BerkeleyGW file, whose valence bands descend.
    k, path = np.array([[0.0, 0, 0], [1 / 3, 0, 0], [2 / 3, 0, 0]]), tmp_path / "eigenvectors.h5"
    with h5py.File(path, "w") as f:
        for name, value in dict(use_tda=1, spin_kernel=1, nc=2, nv=4, ns=1).items():
            f[f"exciton_header/params/{name}"] = np.int32(value)
        f["exciton_header/kpoints/nk"], f["exciton_header/kpoints/kpts"] = np.int32(3), k
        states = np.stack([_random(rng, 3, 2, 4), a])[None, ..., ::-1, None]
        f["exciton_data/eigenvalues"] = np.array([1.0, 2.0])
        f["exciton_data/eigenvectors"] = np.stack([states.real, states.imag], axis=-1)
    energy = np.arange(21.0).reshape(3, 7)
    found, name = read_weights(str(path), 2, n_occ=5, k_crys=k, energy=energy, mesh=None)
    np.testing.assert_allclose(found, p, atol=1e-14)
    assert name == "exciton 2 at 2.0000 eV"
    with h5py.File(path, "a") as f:
        f["exciton_header"].attrs["transition_basis"] = "qp_rotations"
    with pytest.raises(ValueError, match="GATE gw_density_file.*quasiparticle"):
        read_weights(str(path), 2, n_occ=5, k_crys=k, energy=energy, mesh=None)


def test_weights_from_a_file(tmp_path):
    from gw.forces import read_weights
    rng, k = np.random.default_rng(15), np.array([[0.0, 0, 0], [0.25, 0, 0], [0.5, 0, 0], [0.75, 0, 0]])
    p, energy = rng.normal(size=(4, 5)), np.sort(rng.uniform(size=(4, 6)), axis=1)
    energy[2, 1] = energy[2, 2]                                     # one degenerate pair
    order, path = np.array([2, 0, 3, 1]), str(tmp_path / "p.h5")

    def write(**data):
        with h5py.File(path, "w") as f:
            f.update(data)

    def read(k_crys=k):
        return read_weights(path, 1, n_occ=3, k_crys=k_crys, energy=energy, mesh=None)[0]
    even = p.copy()
    even[2, 1:3] = p[2, 1:3].mean()
    write(density=p)
    np.testing.assert_allclose(read(), even)
    # A matrix between bands counts with its diagonal; k points in any order and any cell.
    full = _hermitian(rng, 4, 5, 5)
    full[:, np.arange(5), np.arange(5)] = p
    write(density=full[order], kpts=k[order] - np.array([1, 0, 2]))
    np.testing.assert_allclose(read(), even)
    for wrong in (dict(density=p, kpts=k + 0.125), dict(density=p[:3]), dict(weights=p)):
        write(**wrong)
        with pytest.raises(ValueError, match="GATE gw_density_file"):
            read()


def test_weights_that_end_inside_a_degenerate_set(tmp_path):
    from gw.forces import read_weights
    k, energy = np.array([[0.0, 0, 0], [0.5, 0, 0]]), np.array([[0.0, 1, 2, 2, 2], [0.0, 1, 2, 3, 4]])
    with h5py.File(tmp_path / "p.h5", "w") as f:
        f["density"] = np.array([[-1.0, 0, 0.6], [0, 0, 0.4]])
    found = read_weights(str(tmp_path / "p.h5"), 1, n_occ=2, k_crys=k, energy=energy, mesh=None)[0]
    np.testing.assert_allclose(found, [[-1, 0, 0.2, 0.2, 0.2], [0, 0, 0.4, 0, 0]])


def test_small_weights_go_to_the_others():
    from gw.forces import without_small
    p = np.array([[0.6, 0.3995, 0.0005, 0.0], [-0.25, -0.25, -0.001, -0.499]])
    out = without_small(p)
    kept = [[0.6 / 0.9995, 0.3995 / 0.9995, 0, 0], [-0.25 / 0.999, -0.25 / 0.999, 0, -0.499 / 0.999]]
    np.testing.assert_allclose(out, kept)
    same = np.full((1, 1000), 1e-3)                                 # equal ones are not told apart
    np.testing.assert_allclose(without_small(same), same)


def test_a_run_judges_its_own_settings(caplog):
    from gw.forces import driver

    def warned(check, *args):
        caplog.clear()
        check(*args)
        return any(r.levelname == "WARNING" for r in caplog.records)
    force = np.array([[10.0, 0.0, 0.0], [-9.9, 0.0, 0.0]])
    assert not warned(driver.check_edge, 55.0) and warned(driver.check_edge, 30.0)
    assert not warned(driver.check_net_force, "force", force)
    assert warned(driver.check_net_force, "force", force * [[1.0], [0.8]])
    assert not warned(driver.check_net_force, "force", 1.0e-3 * np.eye(2, 3))    # zero by symmetry
    # Small errors of many atoms make a large sum, but no wrong force.
    pairs = np.tile([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]], (100, 1))
    error = np.random.default_rng(3).normal(size=pairs.shape)
    assert not warned(driver.check_net_force, "force", pairs + 0.1 * error)
    assert warned(driver.check_net_force, "force", pairs + 2.0 * error)


def test_the_states_of_an_exciton_between_quasiparticle_states():
    """``rho`` in its eigenstates, on the bands of the window 1 .. 5; the exciton has the quasiparticle states 2 .. 4."""
    from gw.forces.active import States
    rng, n_k = np.random.default_rng(3), 2
    u = np.linalg.qr(_random(rng, n_k, 5, 5))[0]
    a = _random(rng, n_k, 2, 1)
    a /= np.linalg.norm(a)
    p = np.zeros((n_k, 3, 3), complex)
    p[:, 0, 0], p[:, 1:, 1:] = -(np.abs(a) ** 2).sum(axis=(1, 2)), a @ _dagger(a)
    energy = np.sort(rng.normal(size=(n_k, 9)), axis=1)
    states = States.of(NS(first=2, rotation=u, rotation_first=1, density_matrix=p), energy)
    assert states.weight.shape[1] == 2 and np.allclose(states.weight.sum(), 0.0)         # one electron, one hole
    np.testing.assert_allclose((np.maximum(states.weight, 0.0)).sum(), 1.0)
    own = u[:, :, 1:4]
    rho = own @ p @ _dagger(own)
    np.testing.assert_allclose((states.mix * states.weight[:, None]) @ _dagger(states.mix), rho, atol=1e-14)
    np.testing.assert_allclose(states.diagonal()[:, 1:], np.einsum("kii->ki", rho).real, atol=1e-14)
    assert states.diagonal().shape == (n_k, 6) and not states.diagonal()[:, 0].any()
    np.testing.assert_allclose((states.weight * states.energy).sum(axis=1),
                               np.einsum("kii,ki->k", rho, energy[:, 1:6]).real)          # Tr[rho H]


def test_an_exciton_between_filled_and_empty_bands_apart():
    """The energy of an exciton whose states are made of filled, or of empty, DFT orbitals alone, when these turn into each other."""
    from gw.forces.active import across_the_gap
    rng, n, n_occ = np.random.default_rng(8), 5, 2
    h, x, qp, *q = (0.5 * (a + _dagger(a)) for a in _random(rng, 3 + n, n, n))
    h = h + np.diag(np.where(np.arange(n) < n_occ, -4.0, 4.0))                          # a gap
    filled, p = np.arange(n) < n_occ, np.zeros((n, n), complex)
    for s, sign in ((filled, -1.0), (~filled, 1.0)):
        a = _random(rng, s.sum())
        p[np.ix_(s, s)] = sign * np.outer(a, a.conj()) / np.linalg.norm(a) ** 2
    e, c = np.linalg.eigh(h)
    u = np.zeros((n, n), complex)
    for s in (filled, ~filled):
        u[np.ix_(s, s)] = np.linalg.eigh((_dagger(c) @ qp @ c)[np.ix_(s, s)])[1]

    def omega(t):
        """``Tr[rho H_QP] + sum_n <n|q_n|n>``: the spaces of ``h + t x``, and in them what changes least."""
        now = np.linalg.eigh(h + t * x)[1]
        psi = np.zeros((n, n), complex)
        for s in (filled, ~filled):
            v, _, w = np.linalg.svd(now[:, s] @ _dagger(now[:, s]) @ c[:, s], full_matrices=False)
            psi[:, s] = (v @ w) @ u[np.ix_(s, s)]
        return np.trace(p @ _dagger(psi) @ qp @ psi).real + sum((psi[:, i].conj() @ q[i] @ psi[:, i]).real for i in range(n))
    psi, m = c @ u, _dagger(c) @ qp @ c
    r = np.stack([_dagger(psi) @ q[i] @ psi[:, i] for i in range(n)], axis=1)              # <m|Q_n>
    between = np.where(filled[:, None] != filled[None], m, 0.0)
    mixing = across_the_gap(between[None], (u @ p @ _dagger(u))[None], (r - _dagger(r))[None], u[None], e[None], filled)[0]
    found = np.einsum("mn,nm->", mixing, _dagger(c) @ x @ c)
    np.testing.assert_allclose(_dagger(mixing), mixing, atol=1e-13)
    np.testing.assert_allclose(found, (omega(1e-5) - omega(-1e-5)) / 2e-5, rtol=1e-7)


def test_weights_above_the_fitted_bands():
    from gw.forces import driver
    p = np.zeros((2, 9))
    p[0, 2], p[1, 5] = -1.0, 1.0
    driver._refuse_unfitted(p, 6)
    with pytest.raises(ValueError, match="GATE gw_density_window: got: weights up to band 6; want: none above band 5"):
        driver._refuse_unfitted(p, 5)


def test_weights_even_in_time():
    from gw.forces.preparation import uneven_in_time
    wfn = NS(kvecs=lambda k: np.array([[0.0, 0, 0], [0.25, 0.5, 0], [0.5, 0, 0], [0.75, 0.5, 0]]))
    p = np.array([[1.0, 0.0], [0.2, -0.4], [0.3, 0.0], [0.2, -0.4]])
    assert uneven_in_time(wfn, p) == 0.0
    p[3, 1] = -0.3
    assert uneven_in_time(wfn, p) == pytest.approx(0.1)


def test_the_force_file(tmp_path):
    from common.sanity import NonFiniteResultError
    from common.units import BOHR_TO_ANG, RYD_TO_EV
    from gw.forces import write_forces
    a, b = np.arange(6.0).reshape(2, 3), np.full((2, 3), -0.5)
    path = tmp_path / "f.dat"
    write_forces(str(path), NS(atom_types=np.array([5, 7])), {"sum": a + b, "one": a, "two": b}, ("a title",))
    comments = [line for line in path.read_text().splitlines() if line.startswith("#")]
    assert "# a title" in comments
    at = [comments[-1].index(name) for name in ("sum", "one", "two")]
    assert at == sorted(at)
    table = np.loadtxt(path)
    np.testing.assert_array_equal(table[:, :2], [[1, 5], [2, 7]])
    np.testing.assert_allclose(table[:, 2:], np.concatenate([a + b, a, b], axis=1) * RYD_TO_EV / BOHR_TO_ANG,
                               atol=1e-6)
    with pytest.raises(NonFiniteResultError):
        write_forces(str(path), NS(atom_types=np.array([5, 7])), {"one": a * np.nan}, ())


def _config(tmp_path, extra):
    from gw.gw_config import LorraxConfig
    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nwfn_file = WFN.h5\nnumber_bands = 30\nnval = 4\nncond = 4\n"
                    f"compute_mode = tangential\n{extra}")
    return LorraxConfig.from_input_file(
        str(deck), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None)


def test_deck_keys(tmp_path):
    from gw.forces import forces_enabled
    tail = "w_band_tail = true\n"
    assert not forces_enabled(_config(tmp_path, tail))
    config = _config(tmp_path, tail + "rpa_forces = true\nforce_frequencies = 14\n")
    assert forces_enabled(config) and config.forces.rpa and config.forces.frequencies == 14
    config = _config(tmp_path, tail + "gw_density_file = p.h5\ngw_density_state = 3\n")
    assert forces_enabled(config) and not config.forces.rpa
    assert (config.forces.density_file, config.forces.density_state) == ("p.h5", 3)
    for keys, gate in (("rpa_forces = true\n", "forces_need_band_tail"),
                       ("gw_density_file = p.h5\n", "forces_need_band_tail"),
                       (tail + "gw_density_file = p.h5\ngw_density_state = 0\n", "forces_values"),
                       (tail + "rpa_forces = true\nforce_frequencies = -1\n", "forces_values"),
                       (tail + "forces_only = true\n", "forces_only")):
        with pytest.raises(ValueError, match=f"GATE {gate}"):
            _config(tmp_path, keys)


def test_empty_density_refuses_with_gate_and_no_kernel_is_no_nan(tmp_path, cpu_mesh_2x2):
    """P0-9: all-zero or degenerate-cancelling density refuses with GATE gw_density_file; no exchange and attraction is no 0/0."""
    from dataclasses import replace
    from gw.forces import driver, energies
    k = np.array([[0.0, 0, 0], [0.5, 0, 0]])
    energy = np.array([[0.0, 1.0, 1.0, 2.0], [0.0, 1.0, 2.0, 3.0]])
    path = str(tmp_path / "empty.h5")

    # 1. All-zero density dataset refuses in read_weights with GATE gw_density_file.
    with h5py.File(path, "w") as f:
        f["density"] = np.zeros((2, 4))
    with pytest.raises(ValueError, match="GATE gw_density_file"):
        driver.read_weights(path, 1, n_occ=2, k_crys=k, energy=energy, mesh=None)

    # 2. Opposite signs on a degenerate pair average to zero -> refuses with GATE gw_density_file.
    with h5py.File(path, "w") as f:
        f["density"] = np.array([[0.0, 1.0, -1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="GATE gw_density_file"):
        driver.read_weights(path, 1, n_occ=2, k_crys=k, energy=energy, mesh=None)

    # 3. Direct call to _refuse_unfitted with all-zero array refuses cleanly (never raw max() ValueError).
    with pytest.raises(ValueError, match="GATE gw_density_file"):
        driver._refuse_unfitted(np.zeros((2, 4)), 4)

    # 4. An exciton without exchange and attraction does not divide 0/0; with other orbitals it refuses with a finite number.
    work, _, kernel, _ = _make_synthetic_workspace(cpu_mesh_2x2, with_cell=False, with_kernel=True, whole=False)
    try:
        orbitals, nothing = work.stored.load(1, 3), replace(kernel, exchange=0.0, direct=0.0)
        assert not nothing.overlaps(orbitals, jnp.zeros_like(orbitals.rows), 2, cpu_mesh_2x2).any()
        with pytest.raises(ValueError, match=r"GATE exciton_gradient_orbitals: got: exchange and attraction of [0-9]"):
            nothing.overlaps(orbitals, 0.1 * orbitals.rows, 2, cpu_mesh_2x2)
    finally:
        work.release()
        for st in (work.prep.frame, work.prep.closure, work.prep.stored):
            st.release()


def test_try_finally_releases_stacks_and_workspace_on_error(tmp_path, cpu_mesh_2x2, monkeypatch):
    """P0-3: _screen, rpa_correlation, carrier_energy, Workspace, and run_forces release all Stacks on error."""
    from gw import band_tail_algebra as algebra
    from gw.forces import driver, energies
    mesh = cpu_mesh_2x2
    work, FakeCell, kernel, car_rule = _make_synthetic_workspace(
        mesh, with_cell=False, with_kernel=True, whole=False, deep=False)
    monkeypatch.setattr(energies, "Cell", FakeCell)
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: False)
    monkeypatch.setattr(algebra, "group_width", lambda n_q, n, m, *a, **kw: 1)
    monkeypatch.setattr(quadrature, "carrier_rule", lambda *_a, **_kw: car_rule)

    baseline = set(work.prep.stacks)

    # 1. Error inside _screen releases z and pulls immediately (zero leaked Stacks).
    orig_run = work.prep.run

    def boom_on_freq(stage, *args, **kwargs):
        if stage is matrices.frequency_stage:
            raise RuntimeError("injected screening error")
        return orig_run(stage, *args, **kwargs)

    work.prep.run = boom_on_freq
    with pytest.raises(RuntimeError, match="injected screening error"):
        energies.rpa_correlation(work)
    assert set(work.prep.stacks) == baseline

    with pytest.raises(RuntimeError, match="injected screening error"):
        energies.carrier_energy(work, broadening=ETA, kernel=kernel)
    assert set(work.prep.stacks) == baseline

    # 2. Error during backward pass (after _screen succeeds) releases all z/pulls Stacks.
    work.prep.run = orig_run
    monkeypatch.setattr(energies, "_SAME_SCREENING", (1.0e9, 1.0e9))
    orig_closure = work.closure

    def boom_closure(*_a, **_kw):
        raise RuntimeError("injected backward error")

    boom_closure.aside = contextlib.nullcontext
    work.closure = boom_closure
    with pytest.raises(RuntimeError, match="injected backward error"):
        energies.rpa_correlation(work)
    assert set(work.prep.stacks) == baseline

    with pytest.raises(RuntimeError, match="injected backward error"):
        energies.carrier_energy(work, broadening=ETA, kernel=kernel)
    assert set(work.prep.stacks) == baseline

    work.closure = orig_closure

    # 3. Workspace.release() releases chi_tau without releasing prep.stored, and is idempotent.
    chi_tau = work.chi.parts[0]
    assert chi_tau in work.prep.stacks and work.prep.stored in work.prep.stacks
    work.release()
    assert chi_tau not in work.prep.stacks and work.prep.stored in work.prep.stacks
    work.release()                                                   # idempotent second call

    # 4. driver.run_forces releases both work and prep (when prep.release exists) even on error.
    released = []

    class _FakePrep:
        def __init__(self, *_a, **_kw):
            self.levels = NS(n_stored=4)
            self.n_mu = 4
            self.energy = np.array([[0.0, 5.0]])
            self.receipt = {"seconds": {}}

        def lap(self, *_a, **_kw):
            pass

        def release(self):
            released.append("prep")

    class _FakeWork:
        rule = NS(nu=[1.0], tau=[1.0])
        field = NS(force=lambda s, **_kw: np.zeros((1, 3)))

        @classmethod
        def of(cls, *_a, **_kw):
            return cls()

        def release(self):
            released.append("work")

    from gw.forces import preparation as forces_prep
    monkeypatch.setattr(forces_prep, "Preparation", _FakePrep)
    monkeypatch.setattr(energies, "Workspace", _FakeWork)
    monkeypatch.setattr(energies, "rpa_correlation", lambda _w: (_ for _ in ()).throw(RuntimeError("boom run")))
    cfg = NS(input_dir=str(tmp_path), forces=NS(rpa=True, density_file="", density_state=1, frequencies=4),
             sigma=NS(regularization_ev=0.1))
    with pytest.raises(RuntimeError, match="boom run"):
        driver.run_forces(None, None, None, cfg, sym=None, V_q=None, zeta_source=None, mesh_xy=mesh)
    assert released == ["work", "prep"]

    for st in (work.prep.frame, work.prep.closure, work.prep.stored):
        st.release()


def test_unified_energy_diff_program_tolerances(cpu_mesh_2x2):
    """P0-H: unified _energy_diff_program divides cleanly down to 1e-6 Ry when weights differ, and uses s when equal."""
    from gw.forces import energies
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(99)
    # Place energy gaps right across both tolerance boundaries (5e-7, 2e-6, 5e-5, 2e-4, 0.5).
    e_left = np.array([[0.0, 5.0e-7, 2.0e-6, 5.0e-5, 2.0e-4, 0.5, 1.0, 2.0]])
    e_right = e_left.copy()
    r = _random(rng, 1, 8, 8)
    r_adj = _dagger(r)
    s = _random(rng, 1, 8, 8)
    weight = np.array([[1.0, 1.0 + 5e-7, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0]])

    got_mix = np.asarray(energies._energy_diff_program(mesh, "mixing")(
        _face(r, mesh), _face(r_adj, mesh), _face(s, mesh),
        pw.everywhere(e_left, mesh), pw.everywhere(weight, mesh)))
    d = e_right[:, None, :] - e_left[:, :, None]
    same = (np.abs(weight[:, :, None] - weight[:, None, :]) <= 1.0e-6 * np.max(np.abs(weight))) | (np.abs(d) < 1.0e-6)
    ref_mix = np.where(same, s, (r - r_adj) / np.where(same, 1.0, d))
    np.testing.assert_allclose(got_mix, ref_mix, atol=1e-13, rtol=1e-13)

    outside = np.array([True, False, True, True, False, True, True, False])
    got_den = np.asarray(energies._energy_diff_program(mesh, "denominator")(
        _face(r, mesh), pw.everywhere(e_left, mesh), pw.everywhere(e_right, mesh), pw.everywhere(outside, mesh)))
    use = outside[None, :, None] & (np.abs(d) > 1.0e-6)
    ref_den = np.where(use, r / np.where(use, d, 1.0), 0.0)
    np.testing.assert_allclose(got_den, ref_den, atol=1e-14)


def test_wave_rows_and_shared_planewave_helpers(cpu_mesh_2x2):
    """Shared SphereBoxPlan.from_gvecs_with_index, pack/unpack_real_pairs, project_out_rows, and _energy_diff modes."""
    from common.fft_helpers import SphereBoxPlan
    from gw import wave_rows as wr
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(101)

    # 1. SphereBoxPlan.from_gvecs_with_index matches manual construction including padded sentinels.
    grid = (8, 8, 6)
    g = np.array([[[0, 0, 0], [1, 0, 0], [-1, 2, -1], [0, 0, 0]],
                  [[0, 0, 0], [0, -1, 1], [0, 0, 0], [0, 0, 0]]], dtype=np.int64)
    live = np.array([[True, True, True, False], [True, True, False, False]])
    plan, idx = SphereBoxPlan.from_gvecs_with_index(g, grid, live)
    plan_ref = SphereBoxPlan.from_gvecs_3d(g, grid, mask=live)
    flat_ref = np.ravel_multi_index(tuple(np.moveaxis(g % np.asarray(grid), -1, 0)), grid)
    flat_ref = np.where(live, flat_ref, plan_ref.full_size + np.arange(g.shape[1]))
    np.testing.assert_array_equal(idx, plan_ref.compact_box_index_np(flat_ref))
    assert plan.bbox_size == plan_ref.bbox_size

    # 2. pack_real_pairs / unpack_real_pairs exact round-trip for even and odd lengths, real and complex.
    for m in (4, 5, 6):
        x_real = jnp.asarray(rng.normal(size=(m, 7)))
        p_r, n_even = wr.pack_real_pairs(x_real)
        assert n_even == m + (m % 2) and p_r.shape == (n_even // 2, 7) and jnp.iscomplexobj(p_r)
        np.testing.assert_allclose(wr.unpack_real_pairs(p_r, m), x_real, atol=1e-15)
        x_cplx = jnp.asarray(_random(rng, m, 3))
        p_c, _ = wr.pack_real_pairs(x_cplx)
        expected = x_cplx[0::2] + 1j * (
            x_cplx[1::2] if m % 2 == 0 else jnp.pad(x_cplx[1::2], ((0, 1), (0, 0))))
        np.testing.assert_allclose(p_c, expected, atol=1e-15)

    # 3. project_out_rows removes exact basis component on 2x2 ROWS.
    q_mat, _ = np.linalg.qr(_random(rng, 16, 4))
    basis = _rows(q_mat.T[None], mesh)                              # (1, 4, 16) orthonormal rows
    vec = _rows(_random(rng, 1, 8, 16), mesh)
    proj = pw.project_out_rows(vec, basis, mesh)
    np.testing.assert_allclose(np.asarray(pw.overlaps(basis, proj, mesh)), 0.0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(pw.overlaps(proj, basis, mesh)), 0.0, atol=1e-13)

    # 4. _energy_diff_program modes "diagonal" and "weighted" match exact formulas across tolerance edges.
    e = np.array([[0.0, 5.0e-7, 2.0e-6, 5.0e-5, 2.0e-4, 0.5, 1.0, 2.0]])
    r = _random(rng, 1, 8, 8)
    r_adj = _dagger(r)
    slope = rng.normal(size=(1, 8))
    got_diag = np.asarray(pw._energy_diff_program(mesh, "diagonal")(
        _face(r, mesh), _face(r_adj, mesh), pw.everywhere(e, mesh), pw.everywhere(slope, mesh)))
    d = e[:, None, :] - e[:, :, None]
    same_d = np.abs(d) < 1.0e-6
    ref_diag = np.where(same_d, 0.0, (r - r_adj) / np.where(same_d, 1.0, d))
    idx_d = np.arange(8)
    ref_diag[:, idx_d, idx_d] = slope
    np.testing.assert_allclose(got_diag, ref_diag, atol=1e-14)

    total = _random(rng, 1, 8, 8)
    op = _random(rng, 1, 8, 8)
    w = rng.normal(size=(1, 8))
    w[0, 3] = w[0, 2]                                               # equal weights across |d| = 4.8e-5 -> 1e-4 fallback
    dw_slope = rng.normal(size=(1, 8))
    got_w = np.asarray(pw._energy_diff_program(mesh, "weighted")(
        _face(total, mesh), _face(op, mesh), pw.everywhere(e, mesh),
        pw.everywhere(w, mesh), pw.everywhere(dw_slope, mesh)))
    dw = w[:, None, :] - w[:, :, None]
    same_wt = np.abs(dw) <= 1.0e-10 * max(float(np.max(np.abs(w))), 1.0e-30)
    use_fb = (np.abs(d) < 1.0e-6) | ((np.abs(d) < 1.0e-4) & same_wt)
    mean_s = 0.5 * (dw_slope[:, :, None] + dw_slope[:, None, :])
    ref_w = total + op * np.where(use_fb, mean_s, dw / np.where(use_fb, 1.0, d))
    np.testing.assert_allclose(got_w, ref_w, atol=1e-12, rtol=1e-13)


def test_real_gamma_cell_float64_and_svd_compression_parity(cpu_mesh_2x2, monkeypatch):
    """Native float64 RealGammaGauge Cell + _moved reuse + thin SVD compression match uncompressed complex Cell < 1e-12."""
    from gw.forces import head
    rng, mesh = np.random.default_rng(202), cpu_mesh_2x2
    grid = (6, 6, 6)
    g_list = [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    g = np.array([g_list], dtype=np.int64)                          # (1, 27, 3)
    n_g = g.shape[1]
    live = np.ones((1, n_g), dtype=bool)
    k_crys = np.zeros((1, 3), dtype=np.float64)
    partner = pw.partners(k_crys, g, live, grid)
    spheres = pw.Spheres(grid, (1, 1, 1), k_crys, np.array([0]), g, live, partner, spins=1)

    # Build orthonormal real-in-r Gamma orbitals (n_bands=8, n_occ=4; 2x2 mesh -> exact multiple of 4).
    n_b, n_occ, n_mu = 8, 4, 8
    raw = _random(rng, n_b, n_g)
    real_sym = 0.5 * (raw + np.conj(raw[:, partner[0]]))
    q_orth, _ = np.linalg.qr(real_sym.T)                            # real-in-r orthonormal columns
    c_bands = q_orth.T[None]                                        # (1, 8, 27)
    # Re-enforce exact real-in-r symmetry after QR (eliminates any 1e-16 anti-symmetric phase).
    for b in range(n_b):
        c_bands[0, b] = 0.5 * (c_bands[0, b] + np.conj(c_bands[0, b, partner[0]]))
        for prev in range(b):
            c_bands[0, b] -= np.vdot(c_bands[0, prev], c_bands[0, b]) * c_bands[0, prev]
        c_bands[0, b] /= np.linalg.norm(c_bands[0, b])
    assert np.max(np.abs(c_bands[0] - np.conj(c_bands[0][:, partner[0]]))) < 1e-14
    assert np.max(np.abs(c_bands[0].conj() @ c_bands[0].T - np.eye(n_b))) < 1e-13

    energy = np.array([[-1.4, -0.9, -0.5, -0.15, 0.45, 0.85, 1.35, 1.95]])
    pts_idx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                        [2, 1, 0], [1, 2, 0], [0, 2, 1], [3, 1, 2]], dtype=np.int32)
    meta = NS(sys_dim=3, mu_basis=NS(packed_indices=pts_idx, lattice=grid, active_mask=np.ones(n_mu)))
    b_cart = np.diag([0.8, 0.9, 1.1])
    wfn = NS(blat=1.0, bvec=b_cart, cell_volume=42.0)

    # Synthetic TRS-respecting nonlocal projector pack on 2 atoms (nonzero velocity & projector gradient).
    from psp import vnl_ops
    g_cart = g[0] @ b_cart                                          # (n_g, 3)
    taus = np.array([[0.13, -0.27, 0.05], [-0.21, 0.17, -0.09]])
    alphas = np.array([0.15, 0.25])
    q_max, n_q = 8.0, 801
    dq = q_max / (n_q - 1)
    q_grid = np.linspace(0.0, q_max, n_q)
    g_tab = np.stack([np.exp(-a * q_grid * q_grid) for a in alphas])
    gp_tab = np.stack([-2.0 * a * q_grid * np.exp(-a * q_grid * q_grid) for a in alphas])
    ch0 = vnl_ops.ChannelMeta(
        l=0, nbeta=1, msize=1, R=1, tau=taus[0:1].copy(),
        E=np.diag([0.35, 0.35]).reshape(2, 2, 1, 1).astype(np.complex128),
        beta_table_start=0, natoms=1, z_atomic=14,
    )
    ch1 = vnl_ops.ChannelMeta(
        l=0, nbeta=1, msize=1, R=1, tau=taus[1:2].copy(),
        E=np.diag([-0.22, -0.22]).reshape(2, 2, 1, 1).astype(np.complex128),
        beta_table_start=1, natoms=1, z_atomic=16,
    )
    vnl_setup = vnl_ops.VNLSetup(
        channels=[ch0, ch1], dq=dq, n_q=n_q, q_max=q_max,
        G_table=jnp.asarray(g_tab, dtype=jnp.float64),
        Gp_table=jnp.asarray(gp_tab, dtype=jnp.float64),
        prefactor=float(4.0 * np.pi / np.sqrt(42.0)), B=b_cart, cell_volume=42.0,
        total_R=2, nspinor=1, soc=False, l_max=0,
        row_beta_idx=jnp.asarray([0, 1], dtype=jnp.int32),
        row_l=jnp.asarray([0, 0], dtype=jnp.int32),
        row_m=jnp.asarray([0, 0], dtype=jnp.int32),
        row_tau=jnp.asarray(taus, dtype=jnp.float64),
        coupled_row_blocks=((0, 1, 0), (1, 2, 1)),
    )
    vnl_setup.E_compact = vnl_ops.compact_vnl_coupling(vnl_setup)
    vnl_pack = vnl_ops.build_vnl_streaming_pack(vnl_setup, mesh=mesh, grid_max=(1, 1, 1))
    kinetic_diag = 0.5 * np.sum(g_cart**2, axis=1) + 2.5

    def _make_work(real_gamma: bool, prep_real: bool):
        rows_b = _rows(c_bands, mesh)
        rows_o = _rows(c_bands[:, :n_occ], mesh)
        pts_b = pw.at_points(rows_b, spheres, meta, mesh, real_gamma=real_gamma)
        pts_o = pw.at_points(rows_o, spheres, meta, mesh, real_gamma=real_gamma)
        orb_b = pw.Orbitals(rows_b, pts_b, energy, 0, n_b, real_gamma=real_gamma)
        orb_o = pw.Orbitals(rows_o, pts_o, energy[:, :n_occ], 0, n_occ, real_gamma=real_gamma)
        put = lambda a: pw.everywhere(a, mesh)
        kin_dev = put(kinetic_diag[None, None, :])
        field = NS(
            put=put, g=put(g.astype(np.int32)), k_crys=put(k_crys), live=put(live),
            vnl_pack=vnl_pack, setup=vnl_setup,
            shifted=lambda x, orb: x * (kin_dev - put(orb.energy[..., None])),
        )
        prep = NS(
            qids=np.array([0]), energy=energy, n_occ=n_occ, n_mu=n_mu, g_s=2.0,
            q_weight=np.array([1.0]), real=np.array([prep_real]), mesh=mesh, wfn=wfn, meta=meta,
        )
        stored = NS(spheres=spheres, bands=orb_b, occupied=orb_o)
        return NS(prep=prep, stored=stored, field=field)

    nu = np.array([0.1, 0.3, 0.7, 1.3, 2.2, 3.8])                   # 3*6 = 18 cols > n_mu=8 -> SVD strictly compresses
    share = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])

    # Build purely-imaginary rank-4 wing potentials (3*6=18 columns, exact rank 4 < 8) + symmetric slopes.
    q_rank4 = rng.normal(size=(n_mu, 4))
    c_rank4 = rng.normal(size=(4, len(nu), 3))
    pot_imag = {i: 1j * (q_rank4 @ c_rank4[:, i, :]) for i in range(len(nu))}
    slopes = np.array([0.5 * (m + m.T) for m in rng.normal(size=(len(nu), 3, 3))])

    def _run_cell(real_gamma: bool, prep_real: bool, potentials: dict, *, compress: bool = True):
        work = _make_work(real_gamma, prep_real)
        if not compress:
            def _no_svd(u_raw, _mesh, *, is_real, tol=1.0e-13):
                n_f, m_u, _ = u_raw.shape
                dt = np.float64 if is_real else np.complex128
                q_id = np.ascontiguousarray(np.moveaxis(u_raw, 0, 1).reshape(m_u, 3 * n_f), dtype=dt)
                c_id = np.eye(3 * n_f, dtype=dt).reshape(3 * n_f, n_f, 3)
                return q_id, c_id
            monkeypatch.setattr(head.Cell, "_compress_potentials", staticmethod(_no_svd))
        else:
            monkeypatch.undo()
        cell = head.Cell(work, nu, share)
        cell.potential = dict(potentials)
        cell.slope = slopes.copy()
        prod_dtypes, prod_count, vel_calls = [], [0], [0]
        orig_prod, orig_vel = cell._product, cell.velocity

        def spy_prod(a, b, **kw):
            prod_count[0] += 1
            prod_dtypes.append((a.dtype, b.dtype))
            return orig_prod(a, b, **kw)

        def spy_vel(rows, *, axis=None):
            vel_calls[0] += 1
            return orig_vel(rows, axis=axis)

        cell._product = spy_prod
        cell.velocity = spy_vel
        back = NS(
            open=pw.zeros((1, n_b, n_g), pw.ROWS, mesh),
            final=pw.zeros((1, n_occ, n_g), pw.ROWS, mesh),
            mixing=pw.zeros((1, n_b, n_b), pw.FACE, mesh),
        )
        slope = NS(pairs=[], projector=np.zeros((2, 3)))
        cell.follow(back, slope)
        return cell, back, slope, prod_count[0], prod_dtypes, vel_calls[0]

    # Case 1: Reference uncompressed complex Cell (original math).
    ref_cell, ref_back, ref_slope, ref_prods, _, _ = _run_cell(False, True, pot_imag, compress=False)
    # Case 2: RealGammaGauge native float64 Cell + thin SVD compression + _moved reuse.
    rg_cell, rg_back, rg_slope, rg_prods, rg_dtypes, rg_vels = _run_cell(True, True, pot_imag, compress=True)

    assert rg_cell._real_gamma is True
    assert all(v.dtype == jnp.float64 for v in rg_cell.v)
    assert all(fp.dtype == jnp.float64 for fp in rg_cell.far_points)
    assert rg_vels == 3                                             # _moved reused (no 4th call for occupied.rows)
    assert rg_prods == 3 * 4 and ref_prods == 3 * 3 * len(nu)       # 12 float64 GEMMs vs 54 complex GEMMs
    assert all(da == jnp.float64 and db == jnp.float64 for da, db in rg_dtypes)

    np.testing.assert_allclose(rg_cell.direct, ref_cell.direct, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(rg_cell.wing, ref_cell.wing, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(rg_back.open), np.asarray(ref_back.open), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(rg_back.final), np.asarray(ref_back.final), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(rg_back.mixing), np.asarray(ref_back.mixing), atol=1e-12, rtol=1e-12)
    assert np.max(np.abs(ref_slope.projector)) > 1e-4               # nonzero projector gradient exercised
    np.testing.assert_allclose(rg_slope.projector, ref_slope.projector, atol=1e-12, rtol=1e-12)
    for (_, a_chi), (_, b_chi) in zip(rg_slope.pairs, ref_slope.pairs):
        np.testing.assert_allclose(np.asarray(a_chi), np.asarray(b_chi), atol=1e-12, rtol=1e-12)

    # Case 3: Complex (non-imaginary) potentials with SVD compression & float64 points fallback (_points without proxy).
    q_c4 = _random(rng, n_mu, 4)
    c_c4 = _random(rng, 4, len(nu), 3)
    pot_cplx = {i: q_c4 @ c_c4[:, i, :] for i in range(len(nu))}
    c_ref_cell, c_ref_back, c_ref_slope, _, _, _ = _run_cell(False, False, pot_cplx, compress=False)
    c_svd_cell, c_svd_back, c_svd_slope, c_svd_prods, _, _ = _run_cell(True, False, pot_cplx, compress=True)
    assert c_svd_cell._real_gamma is False and c_svd_prods == 3 * 4
    np.testing.assert_allclose(c_svd_cell.wing, c_ref_cell.wing, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(c_svd_back.open), np.asarray(c_ref_back.open), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(c_svd_back.final), np.asarray(c_ref_back.final), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(c_svd_back.mixing), np.asarray(c_ref_back.mixing), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(c_svd_slope.projector, c_ref_slope.projector, atol=1e-12, rtol=1e-12)

    # Case 4 (P2-5): n_keep == 0 (all-zero wing potentials) + direct _combine_basis_program /
    # _accum_basis_program < 1e-14 parity vs explicit Python sums on real & complex _BASIS_FACE.
    pot_zero = {i: np.zeros((n_mu, 3), dtype=np.complex128) for i in range(len(nu))}
    z_ref_cell, z_ref_back, z_ref_slope, _, _, _ = _run_cell(False, True, pot_zero, compress=False)
    z_rg_cell, z_rg_back, z_rg_slope, z_rg_prods, _, _ = _run_cell(True, True, pot_zero, compress=True)
    assert z_rg_prods == 0
    np.testing.assert_allclose(np.asarray(z_rg_back.open), np.asarray(z_ref_back.open), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(z_rg_back.final), np.asarray(z_ref_back.final), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(z_rg_back.mixing), np.asarray(z_ref_back.mixing), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(z_rg_slope.projector, z_ref_slope.projector, atol=1e-13, rtol=1e-13)

    basis_sh = NamedSharding(mesh, head._BASIS_FACE)
    for is_cplx in (False, True):
        r_b_np = _random(rng, 5, 1, n_b, n_occ) if is_cplx else rng.normal(size=(5, 1, n_b, n_occ))
        c_np = _random(rng, 5, 4, 3) if is_cplx else rng.normal(size=(5, 4, 3))
        rb_in_np = [_random(rng, 1, n_b, n_occ) if is_cplx else rng.normal(size=(1, n_b, n_occ)) for _ in range(3)]
        r_b_dev = jax.device_put(jnp.asarray(r_b_np), basis_sh)
        c_dev = pw.everywhere(c_np, mesh)
        rb_dev = tuple(_face(x, mesh) for x in rb_in_np)
        acc_dev = jax.device_put(jnp.zeros_like(r_b_np), basis_sh)
        acc_ref = np.zeros_like(r_b_np)
        for i_f in range(4):
            idx_f = pw.everywhere(np.int32(i_f), mesh)
            got_r = head._combine_basis_program(mesh)(r_b_dev, c_dev, idx_f)
            for b_ax in range(3):
                assert got_r[b_ax].sharding == NamedSharding(mesh, pw.FACE)
                ref_r = sum(c_np[k, i_f, b_ax] * r_b_np[k] for k in range(5))
                np.testing.assert_allclose(np.asarray(got_r[b_ax]), ref_r, atol=1e-14, rtol=1e-14)
            acc_dev = head._accum_basis_program(mesh)(acc_dev, rb_dev, c_dev, idx_f)
            for k in range(5):
                for b_ax in range(3):
                    ck = np.conj(c_np[k, i_f, b_ax]) if is_cplx else c_np[k, i_f, b_ax]
                    acc_ref[k] = acc_ref[k] + ck * rb_in_np[b_ax]
        assert acc_dev.sharding == basis_sh
        np.testing.assert_allclose(np.asarray(acc_dev), acc_ref, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("real_gamma", [False, True])
def test_bands_mirrored_split_cache_and_slice_leading_rows_parity(cpu_mesh_2x2, monkeypatch, real_gamma):
    """Cached mirrored bands/outer splits, _slice_leading_rows, and Gamma Convolution phase-skip match reference < 1e-12."""
    rng, mesh = np.random.default_rng(303), cpu_mesh_2x2

    # 1. Direct _slice_leading_rows check with non-multiple-of-P n_occ (padding must be exact zero).
    full_np = _random(rng, 2, 12, 11)
    sliced = np.asarray(bands._slice_leading_rows(_rows(full_np, mesh), 5, 8, mesh))
    expected = np.zeros((2, 8, 11), dtype=np.complex128)
    expected[:, :5] = full_np[:, :5]
    np.testing.assert_allclose(sliced, expected, atol=1e-15)

    # 2. Gamma StoredBands + Backward.add with n_bands=7 (pad 8), n_occ=3 (pad 4), distinct outer orbitals.
    grid, n_b, n_occ, n_mu = (8, 8, 1), 7, 3, 12
    k = np.array([[0.0, 0.0, 0.0]])
    g = np.array([[[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)]])
    live = np.ones((1, 9), dtype=bool)
    partner = pw.partners(k, g, live, grid)
    spheres = pw.Spheres(grid, (1, 1, 1), k, np.array([0]), g, live, partner, spins=1)
    places = pw.everywhere(partner, mesh)

    def _real_in_r(x):
        return 0.5 * (x + np.conj(np.take_along_axis(x, partner[:, None], 2)))

    r_pts = rng.integers(0, 8, (n_mu, 3)) * [1, 1, 0] / 8.0
    waves = np.exp(2j * np.pi * g @ r_pts.T)                        # (1, 9, n_mu)
    c_raw = _real_in_r(_random(rng, 1, n_b, 9))
    if not real_gamma:
        c_raw = c_raw * np.exp(2j * np.pi * rng.uniform(size=(1, n_b, 1)))
    c_b = np.pad(c_raw, ((0, 0), (0, 1), (0, 0)))                   # (1, 8, 9)
    c_o = np.pad(c_raw[:, :n_occ], ((0, 0), (0, 1), (0, 0)))        # (1, 4, 9)
    e_full = np.array([[-1.2, -0.7, -0.2, 0.4, 0.9, 1.4, 2.0]])
    e_b = e_full[:, np.minimum(np.arange(8), n_b - 1)]
    e_o = e_full[:, np.minimum(np.arange(4), n_occ - 1)]

    def _make_orb(c_arr, e_arr, count):
        r_sh = _rows(c_arr, mesh)
        pts = c_arr @ waves
        if real_gamma:
            from gw.wave_rows import real_rows_sharded_program
            pts_sh = _face(pts.real, mesh)
            sp = real_rows_sharded_program(mesh, pw.ROWS)(r_sh)
        else:
            pts_sh = _face(pts, mesh)
            sp = pw.split(r_sh, places, mesh)
        return pw.Orbitals(r_sh, pts_sh, e_arr, 0, count, sp, real_gamma=real_gamma)

    orb_b = _make_orb(c_b, e_b, n_b)
    orb_o = _make_orb(c_o, e_o, n_occ)
    fields = _real_in_r(_random(rng, 1, n_mu, 9))
    fields_real = fields.real - fields.imag
    z_sym = rng.normal(size=(1, 2, n_mu, n_mu))
    z_sym = 0.5 * (z_sym + np.swapaxes(z_sym, -1, -2))
    frame = rng.normal(size=(1, n_mu, n_mu))

    orig_mirror = bands.mirror_rows

    def _run_backward(allow_mirror: bool, allow_slice_occ: bool, states=None, captured=None):
        stored = object.__new__(bands.StoredBands)
        stored.mesh, stored.spheres = mesh, spheres
        stored.prep = NS(n_mu=n_mu, n_q=1, even=True, fields=_rows(fields_real, mesh),
                         device_budget=1e9 if allow_mirror else 0.0)
        stored.chunk, stored.wide = 2, 4
        stored.bands = orb_b
        stored.occupied = orb_o if allow_slice_occ else pw.Orbitals(
            orb_o.rows, orb_o.points, orb_o.energy, 1, orb_o.count, orb_o.split, real_gamma=orb_o.real_gamma)
        stored.by_point = _face(np.swapaxes(np.asarray(orb_b.points), 1, 2), mesh)
        stored.frame = _face(frame, mesh)
        stored.convolution = pw.Convolution(spheres, k, g, live, mesh)
        stored.opposite = (places, places)
        stored._mirrored_fields = stored._mirrored_fields_src = None
        if not allow_slice_occ:
            # Keep pad() aligned with index 0 while disabling the slice_occ shortcut.
            stored.occupied = NS(
                rows=orb_o.rows, points=orb_o.points, energy=orb_o.energy,
                first=1, count=orb_o.count, split=orb_o.split, real_gamma=orb_o.real_gamma,
                pad=orb_o.pad,
            )
        from lxkit import memory
        monkeypatch.setattr(memory, "room_or_none", lambda **_kw: 1e9 if allow_mirror else 0.0)
        mir_buffers = []

        def spy_mirror(rows_in, m):
            buf = orig_mirror(rows_in, m)
            mir_buffers.append(buf)
            return buf

        monkeypatch.setattr(bands, "mirror_rows", spy_mirror)
        # Keep Outer on a distinct orbitals object (occupied) so BOTH mir_bands and mir_outer are cached & freed.
        outer = bands.Outer(orb_o if states is None else states, mesh)
        back = bands.Backward(stored)
        # Deterministic weights across calls: rebuild with fixed seed.
        w_rng = np.random.default_rng(777)
        terms = [
            bands.Term(c_i, None, w_rng.normal(size=(1, n_b)), w_rng.normal(size=(1, n_b)),
                       w_rng.normal(size=(1, n_b)), w_rng.normal(size=(1, n_b)), share=sh,
                       block=0 if captured is None else c_i)        # what is captured is that of a block with one matrix
            for c_i, sh in ((0, 0.7), (1, 1.3))
        ]
        back.add(terms, NS(all_q=lambda ch: _face(z_sym[:, ch], mesh)), outer, capture_y=captured)
        return back, outer, mir_buffers

    ref_b, ref_o, ref_mirs = _run_backward(allow_mirror=False, allow_slice_occ=False)
    opt_b, opt_o, opt_mirs = _run_backward(allow_mirror=True, allow_slice_occ=True)

    assert len(ref_mirs) == 0
    assert len(opt_mirs) == 3                                       # fields + bands.split + outer.orbitals.split
    assert all(buf.is_deleted() for buf in opt_mirs)                # all mirrored caches deterministically freed
    for a, b in ((opt_b.mixing, ref_b.mixing), (opt_b.final, ref_b.final), (opt_b.open, ref_b.open),
                 (opt_o.mixing, ref_o.mixing), (opt_o.open, ref_o.open)):
        assert np.max(np.abs(np.asarray(b))) > 1e-3
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12, rtol=1e-12)

    # As few outer states as matrices, all real: one state after the other gives what the general way does.
    if real_gamma:
        two = _make_orb(np.pad(c_raw[:, 1:3], ((0, 0), (0, 2), (0, 0))), e_full[:, [1, 2, 2, 2]], 2)
        way, made = bands.Backward.takes_few, {}
        for few in (True, False):
            chosen = []
            monkeypatch.setattr(bands.Backward, "takes_few",
                                lambda self, *a, few=few: (chosen.append(way(self, *a)), few and chosen[-1])[1])
            captured = {0: None, 1: None}
            back, outer, _ = _run_backward(True, True, two, captured)
            assert chosen == [True]
            made[few] = [np.asarray(x) for x in (back.mixing, back.final, back.open, outer.mixing, outer.open)] + [
                np.asarray(captured[c])[:, :2] for c in (0, 1)]
        for got, want in zip(made[True], made[False], strict=True):
            assert np.abs(want).max() > 1e-3
            np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-11 * np.abs(want).max())

    # 3. Gamma Convolution phase-skip (orb_gamma=True, field_gamma=True) matches explicit phase=1 path.
    conv_gamma = pw.Convolution(spheres, k, g, live, mesh)
    assert conv_gamma.program.keywords["orb_gamma"] is True
    assert conv_gamma.program.keywords["field_gamma"] is True
    spheres_shifted = pw.Spheres(grid, (1, 1, 1), np.array([[1.0e-11, 0.0, 0.0]]), np.array([0]), g, live, partner)
    conv_phase = pw.Convolution(spheres_shifted, np.array([[1.0e-11, 0.0, 0.0]]), g, live, mesh)
    assert conv_phase.program.keywords["orb_gamma"] is False
    a_in = [_rows(_random(rng, 1, 4, 9), mesh)]
    v_in = [_rows(_random(rng, 1, 4, 9), mesh)]
    g_in = [_rows(_random(rng, 1, 4, 9), mesh)]
    t_g, y_g = conv_gamma(a_in, v_in, g_in, ((0, 0, 0, 1.0),))
    t_p, y_p = conv_phase(a_in, v_in, g_in, ((0, 0, 0, 1.0),))
    np.testing.assert_allclose(np.asarray(t_g[0]), np.asarray(t_p[0]), atol=1e-10)
    np.testing.assert_allclose(np.asarray(y_g[0]), np.asarray(y_p[0]), atol=1e-10)


# ---------------------------------------------------------------------------
# Feature 2: Exact trial-vector derivative dt = K_hat^-1 (dg_tilde - dK_tilde t)
# and Sub-lever 4a last-use release
# ---------------------------------------------------------------------------

def _well_spread_measure(rng, n: int, *, n_lines: int = 24, lo: float = 1.3, hi: float = 6.5, scale: float = 1.0):
    """Positive matrix measure on [lo, hi] with 1/x^2 spectral weight and t > 0.25 so moment repairs stay inactive."""
    amp = 0.15 / np.sqrt(max(n, 1))
    v_lo = scale * (np.eye(n) + amp * _random(rng, n, n)) / lo
    v_hi = scale * (np.eye(n) + amp * _random(rng, n, n)) / hi
    x_mid = rng.uniform(lo + 0.2, hi - 0.2, n_lines)
    v_mid = scale * (0.10 / np.sqrt(max(n, 1))) * _random(rng, n_lines, n) / x_mid[:, None]
    x = np.concatenate([np.full(n, lo), np.full(n, hi), x_mid])
    v = np.concatenate([v_lo, v_hi, v_mid], axis=0)
    return [(_dagger(v) @ ((x**k)[:, None] * v))[None] for k in range(4)], None


@pytest.mark.parametrize("kind", ["energy", "carriers", "attraction", "alone"])
def test_frequency_stage_trial_derivative_fd(cpu_mesh_2x2, monkeypatch, kind):
    """Exact trial_pull FD (< 1e-10 algebraic; ~1e-7 at production FLOOR=1e-6), distributed 2x2 block
    recursion parity (< 1e-12), pull_sink streaming, and ops.tri_solve=None fallback."""
    monkeypatch.setattr(matrices, "FOLLOW_TRIAL", True)
    from dataclasses import replace
    import importlib
    from gw import band_tail_algebra as algebra
    from gw.forces.head import cell_nodes, cell_slope
    from solvers import moment_tail as mt

    bi = importlib.import_module("distrib_la.block_inverse")
    monkeypatch.setattr(bi, "_GATHER_EXTENT", 4)

    mesh, n, g_s = cpu_mesh_2x2, 8, 2.0
    factor = 2.0 * g_s / EDGE
    nu = 0.0 if kind in ("attraction", "alone") else 0.45 * EDGE
    weight = 0.0 if kind == "alone" else 0.35
    share_cell = 0.3
    rng = np.random.default_rng(701 + ["energy", "carriers", "attraction", "alone"].index(kind))
    ops = local_ops()

    h = np.eye(n) + 0.15 * _random(rng, 1, n, n)
    stored = 0.05 * _measure(rng, np.ones(12), n=n)[0][0]
    trial_m, _ = _well_spread_measure(rng, n, lo=1.2, hi=6.0)
    occ_m, _ = _well_spread_measure(rng, n, lo=2.2, hi=4.2, scale=2.0)
    car_m, _ = _well_spread_measure(rng, n, lo=1.6, hi=5.0, scale=2.0)
    trial_st = np.asarray(mt.functional(ops, trial_m, ritz_vectors(ops, trial_m, 0.0)))
    occ_st = np.asarray(mt.functional(ops, occ_m, ritz_vectors(ops, occ_m, 0.0)))
    car_st = np.asarray(mt.functional(ops, car_m, ritz_vectors(ops, car_m, 0.0)))
    line = 0.25 * _hermitian(rng, 1, n, n)

    if kind == "energy":
        operands = [stored, h, *trial_m, trial_st, *occ_m, occ_st]
    elif kind == "carriers":
        operands = [stored, h, *trial_m, trial_st, *occ_m, occ_st, line, *car_m, car_st]
    elif kind == "attraction":
        operands = [stored, h, *trial_m, trial_st, *occ_m, occ_st, line]
    else:
        operands = [stored, h, *trial_m, trial_st, *occ_m, occ_st]

    cell_tables_loc = cell_tables_rep = ()
    wings = None
    direct_c = weight_c = dyads_c = None
    if kind == "alone":
        _, coulomb_c, dyads_c = cell_nodes(np.eye(3) * 1.1, (2, 2, 2), slab=False, volume=100.0)
        weight_c = coulomb_c
        wings = np.zeros((1, n, 4), complex)
        wings[:, :, :3] = 0.20 * _random(rng, 1, n, 3)
        direct_c = 0.005 * _hermitian(rng, 1, 3, 3).real + 0.45 * np.eye(3)
        cell_tables_loc = tuple(jnp.asarray(x) for x in (direct_c.reshape(1, 9), weight_c[None], dyads_c.reshape(1, -1)))
        cell_tables_rep = tuple(pw.everywhere(x, mesh) for x in (direct_c.reshape(1, 9), weight_c[None], dyads_c.reshape(1, -1)))
        operands = [*operands, wings]

    extra_kw = dict(share=share_cell, logarithm=False) if kind == "alone" else {}
    change = [_hermitian(rng, *a.shape) * (0.2 * np.abs(a).max()) if 2 <= i < 7 else 0.0 * a
              for i, a in enumerate(operands)]

    def eval_scalar(a, use_ops=ops):
        out = matrices.frequency_stage(
            use_ops, [jnp.asarray(x) for x in a], *cell_tables_loc,
            nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, **extra_kw,
        )
        if kind == "alone":
            fold = np.asarray(out["fold"])[0, :3, :3]
            return float(share_cell * cell_slope(direct_c[0] - 0.5 * (fold + fold.conj().T).real,
                                                 weight_c, dyads_c, False)[0])
        val = np.asarray(out["value"])[0]
        return float((np.diag(val) if kind == "energy" else val).sum().real)

    # 1. Exact algebraic FD parity (< 1e-10) when FLOOR=0 (isolating dt = K_hat^-1(dg - dK t)).
    with monkeypatch.context() as mp:
        mp.setattr(mt, "FLOOR", 0.0)
        out_exact = matrices.frequency_stage(
            ops, [jnp.asarray(x) for x in operands], *cell_tables_loc,
            nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, **extra_kw,
        )
        ana_exact = _trace(zip(out_exact["trial_pull"], change[2:7]))
        fd_exact = _slope(eval_scalar, operands, change, h=1.0e-4)
        assert abs(fd_exact) > 1.0e-4
        assert abs(ana_exact - fd_exact) / abs(fd_exact) < 1.0e-10

    # 2. Production FLOOR=1e-6 FD parity (< 5e-6) + ops.tri_solve=None fallback + distributed 2x2 face_ops parity (< 1e-12).
    out_prod = matrices.frequency_stage(
        ops, [jnp.asarray(x) for x in operands], *cell_tables_loc,
        nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, **extra_kw,
    )
    ana_prod = _trace(zip(out_prod["trial_pull"], change[2:7]))
    fd_prod = _slope(eval_scalar, operands, change, h=1.0e-5)
    assert abs(ana_prod - fd_prod) / abs(fd_prod) < 5.0e-6

    ops_notri = replace(ops, tri_solve=None)
    out_notri = matrices.frequency_stage(
        ops_notri, [jnp.asarray(x) for x in operands], *cell_tables_loc,
        nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, **extra_kw,
    )
    for got_m, ref_m in zip(out_notri["trial_pull"], out_prod["trial_pull"], strict=True):
        np.testing.assert_allclose(np.asarray(got_m), np.asarray(ref_m), atol=1e-11, rtol=1e-11)

    fops = algebra.face_ops(mesh)
    face_in = [_face(x, mesh) for x in operands]
    h_dag = fops.adj(face_in[1])
    got_face = matrices.frequency_stage(
        fops, [face_in[0], face_in[1], h_dag, *face_in[2:]], *cell_tables_rep,
        nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, with_h_dag=True, **extra_kw,
    )
    for gp, rp in zip(got_face["trial_pull"], out_prod["trial_pull"], strict=True):
        assert gp.sharding.spec == pw.FACE
        np.testing.assert_allclose(np.asarray(gp), np.asarray(rp), atol=1e-12, rtol=1e-12)

    streamed: dict[str, list[np.ndarray]] = {}
    got_stream = matrices.frequency_stage(
        fops, [face_in[0], face_in[1], h_dag, *face_in[2:]], *cell_tables_rep,
        nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, with_h_dag=True,
        pull_sink=lambda tag, mats: streamed.__setitem__(tag, [np.asarray(m) for m in mats]),
        **extra_kw,
    )
    assert "trial_pull" not in got_stream and "trial_pull" in streamed
    for gm, rm in zip(streamed["trial_pull"], out_prod["trial_pull"], strict=True):
        np.testing.assert_allclose(gm, np.asarray(rm), atol=1e-12, rtol=1e-12)

    # P1-3: pack_mm=True parity on cpu_mesh_2x2 (covers functional+return_residual, pull_trial, pull_dual, residual)
    # and strict 6*m_eff (1x2) vs 14*m_eff (2x2) numeric room_bytes guard in _can_pack_mm.
    got_pack = matrices.frequency_stage(
        fops, [face_in[0], face_in[1], h_dag, *face_in[2:]], *cell_tables_rep,
        nu=nu, weight=weight, edge=EDGE, factor=factor, g_s=g_s, with_h_dag=True,
        pack_mm=True, **extra_kw,
    )
    for gp, rp in zip(got_pack["trial_pull"], out_prod["trial_pull"], strict=True):
        np.testing.assert_allclose(np.asarray(gp), np.asarray(rp), atol=1e-12, rtol=1e-12)
    for gp, rp in zip(got_pack["pull"], out_prod["pull"], strict=True):
        np.testing.assert_allclose(np.asarray(gp), np.asarray(rp), atol=1e-12, rtol=1e-12)
    if kind == "carriers":
        for gp, rp in zip(got_pack["carrier_pull"], out_prod["carrier_pull"], strict=True):
            np.testing.assert_allclose(np.asarray(gp), np.asarray(rp), atol=1e-12, rtol=1e-12)
        _, t_face = mt.dynamic_value_and_vectors(fops, face_in[2:6], face_in[6], nu / EDGE, need_value=False)
        r_nopack = mt.residual(fops, face_in[7:11], t_face, (nu / EDGE) ** 2, face_in[11], pack_mm=False)
        r_pack = mt.residual(fops, face_in[7:11], t_face, (nu / EDGE) ** 2, face_in[11], pack_mm=True)
        for gp, rp in zip(r_pack, r_nopack, strict=True):
            np.testing.assert_allclose(np.asarray(gp), np.asarray(rp), atol=1e-12, rtol=1e-12)
        m_eff = float(face_in[0].nbytes) / float(mesh.size)
        with monkeypatch.context() as mp:
            mp.setattr(mt, "_PACK_MM_MIN_ROOM_BYTES", 0)
            assert mt._can_pack_mm(
                fops, face_in[0], pack_mm=10.0 * m_eff, need_vcat=True, need_hcat=True,
                min_matrices=mt._PACK_MM_MIN_MATRICES,
            )
            assert not mt._can_pack_mm(
                fops, face_in[0], pack_mm=10.0 * m_eff, need_vcat=True, need_hcat=True,
                min_matrices=mt._PACK_MM_DUAL_MIN_MATRICES,
            )
            assert mt._can_pack_mm(
                fops, face_in[0], pack_mm=15.0 * m_eff, need_vcat=True, need_hcat=True,
                min_matrices=mt._PACK_MM_DUAL_MIN_MATRICES,
            )
            assert mt._can_pack_mm(
                fops, face_in[0], pack_mm=True, need_vcat=True, need_hcat=True,
                min_matrices=mt._PACK_MM_DUAL_MIN_MATRICES,
            )
            assert not mt._can_pack_mm(
                fops, face_in[0], pack_mm=False, need_vcat=True, need_hcat=True,
                min_matrices=mt._PACK_MM_MIN_MATRICES,
            )


@pytest.mark.parametrize("distributed", [False, True])
def test_rpa_tail_derivative_fd_across_regular_choices(cpu_mesh_2x2, monkeypatch, distributed):
    """End-to-end RPA tail_stage -> frequency_stage (multi-nu) -> closing_stage + r0_bar FD parity
    across w in (0.003, 0.01, 0.03) + iso=1e-3, negative control without trial_pull, and O(w^2) insensitivity."""
    monkeypatch.setattr(matrices, "FOLLOW_TRIAL", True)
    import importlib
    from gw import band_tail_algebra as algebra
    from solvers import moment_tail as mt

    mesh = cpu_mesh_2x2
    if distributed:
        bi = importlib.import_module("distrib_la.block_inverse")
        monkeypatch.setattr(bi, "_GATHER_EXTENT", 4)
        ops = algebra.face_ops(mesh)
        put = lambda a: _face(a, mesh)
        put_rep = lambda a: pw.everywhere(a, mesh)
        n = 8
    else:
        ops = local_ops()
        put = jnp.asarray
        put_rep = jnp.asarray
        n = 6

    rng = np.random.default_rng(733 + int(distributed))
    g_s, factor = 2.0, 4.0 / EDGE
    h = np.eye(n) + 0.15 * _random(rng, 1, n, n)
    low_m = [0.22 * a for a in _measure(rng, rng.uniform(0.15, 1.4, 24), n=n)[0]]
    high_m, _ = _well_spread_measure(rng, n, n_lines=24, lo=1.3, hi=10.0, scale=3.0)
    # Confirm high_m + regular has t > 0.25 so consistent_third / confine_zeroth are inactive (< 1e-8).
    t_mat = np.eye(n) - np.linalg.solve(high_m[3][0], high_m[2][0] @ np.linalg.solve(high_m[1][0], high_m[2][0]))
    assert float(np.min(np.linalg.eigvalsh(0.5 * (t_mat + t_mat.conj().T)))) > 0.25
    closure_base = [_dagger(h) @ low_m[k] @ h + (EDGE**k) * high_m[k] for k in range(4)]
    stored_base = [low_m[k].copy() for k in range(4)]
    nu_grid = (0.35 * EDGE, 1.05 * EDGE, 2.4 * EDGE)
    wt_grid = (0.45, 0.35, 0.20)
    x_list = [0.05 * _measure(rng, np.ones(12), n=n)[0][0] for _ in nu_grid]

    # Perturb BOTH closure[0..3] and stored[0..3] (including stored[0] which feeds regular!).
    d_closure = [_hermitian(rng, 1, n, n) * (0.15 * np.abs(c).max()) for c in closure_base]
    d_stored = [_hermitian(rng, 1, n, n) * (0.25 * np.abs(s).max()) for s in stored_base]
    # Keep perturbations inside the bare positive-measure cone and check repairs stay inactive.
    c_reg = tuple(sum(w_r * x_r**k for x_r, w_r in algebra._REGULAR) for k in range(4))

    def eval_pipeline(cl_in, st_in, choice_tuple, *, need_grad: bool = False):
        with monkeypatch.context() as mp:
            mp.setattr(algebra, "_REGULAR_CHOICES", (choice_tuple,))
            h_d = put(h)
            tail = matrices.tail_stage(
                ops, [*(put(c) for c in cl_in), *(put(s) for s in st_in), h_d],
                edge=EDGE, factor=factor,
            )
            trial, t0, occupied, choice = tail["trial"], tail["t"], tail["occupied"], tail["choice"]
            if not need_grad:
                e_tot = 0.0
                for nu_i, wt_i, x_i in zip(nu_grid, wt_grid, x_list):
                    out = matrices.frequency_stage(
                        ops, [put(x_i), h_d, *trial, *occupied],
                        nu=nu_i, weight=wt_i, edge=EDGE, factor=factor, g_s=g_s,
                    )
                    val_i = algebra.diagonal(out["value"], mesh).sum() if distributed else np.trace(np.asarray(out["value"])[0]).real
                    e_tot += float(val_i)
                return e_tot

            p_occ_fixed = [None] * 5
            p_occ_full = [None] * 5
            p_m1_trial = None
            reg_bar = None
            for nu_i, wt_i, x_i in zip(nu_grid, wt_grid, x_list):
                out = matrices.frequency_stage(
                    ops, [put(x_i), h_d, *trial, *occupied],
                    nu=nu_i, weight=wt_i, edge=EDGE, factor=factor, g_s=g_s,
                    symmetrize_pull=False,
                )
                for k_i in range(5):
                    p_occ_fixed[k_i] = out["pull"][k_i] if p_occ_fixed[k_i] is None else ops.lin((1.0, p_occ_fixed[k_i]), (1.0, out["pull"][k_i]))
                    p_occ_full[k_i] = out["pull"][k_i] if p_occ_full[k_i] is None else ops.lin((1.0, p_occ_full[k_i]), (1.0, out["pull"][k_i]))
                tp = out["trial_pull"]
                for k_i in range(4):
                    p_occ_full[k_i] = ops.lin((1.0, p_occ_full[k_i]), (1.0, tp[k_i]))
                p_m1_trial = tp[4] if p_m1_trial is None else ops.lin((1.0, p_m1_trial), (1.0, tp[4]))
                r_step = ops.lin(*((c_reg[k_i], tp[k_i]) for k_i in range(4)))
                reg_bar = r_step if reg_bar is None else ops.lin((1.0, reg_bar), (1.0, r_step))

            # Old fixed-t closing (negative control).
            closed_fixed = matrices.closing_stage(ops, [*p_occ_fixed, *t0])
            # New exact-dt closing + r0_bar.
            kept_c, weight_c, iso_c = (np.asarray(v, dtype=np.float64) for v in choice)
            need_r0 = bool(np.any(iso_c > 0.0))
            close_ops = [*p_occ_full, p_m1_trial, reg_bar, *trial[:4], *occupied[:4], *t0]
            if need_r0:
                close_ops.append(matrices._framed(ops, h_d, put(st_in[0])))
            choice_dev = put_rep(np.stack([kept_c, weight_c, iso_c], axis=1))
            closed_full = matrices.closing_stage(ops, close_ops, choice_dev, carriers=False, share=0.0, with_r0=need_r0)
            return closed_full["occupied"], closed_full["r0_bar"], closed_fixed

    def directional(closed_m, r0_bar_m):
        val = 0.0
        for k_i in range(4):
            dm_k = (EDGE**-k_i) * (d_closure[k_i] - _dagger(h) @ d_stored[k_i] @ h)
            val += _trace([(closed_m[k_i], dm_k)])
        if r0_bar_m is not None:
            val += _trace([(r0_bar_m, _dagger(h) @ d_stored[0] @ h)])
        return val

    # Confirm consistent_third / confine_zeroth are inactive on the unperturbed base at w=0.01.
    reg_01 = 0.01 * (_dagger(h) @ stored_base[0] @ h)
    m_pre = [high_m[k] + c_reg[k] * reg_01 for k in range(4)]
    m3_rep = np.asarray(mt.consistent_third(local_ops(), [jnp.asarray(a) for a in m_pre]))
    m0_rep = np.asarray(mt.confine_zeroth(local_ops(), [jnp.asarray(a) for a in m_pre]))
    assert np.max(np.abs(m3_rep - m_pre[3])) / np.max(np.abs(m_pre[3])) < 1.0e-8
    assert np.max(np.abs(m0_rep - m_pre[0])) / np.max(np.abs(m_pre[0])) < 1.0e-8

    def grad_vec(closed_m, r0_bar_m):
        # Full 8-matrix gradient vector (dE/dC_0..3, dE/d(h^H S_0..3 h)) in natural per-moment scale.
        c_blocks = [np.asarray(closed_m[k]) * (EDGE**-k) * np.abs(closure_base[k]).max() for k in range(4)]
        s_blocks = [
            (-np.asarray(closed_m[k]) * (EDGE**-k) + (np.asarray(r0_bar_m) if (k == 0 and r0_bar_m is not None) else 0.0))
            * np.abs(_dagger(h) @ stored_base[k] @ h).max()
            for k in range(4)
        ]
        return np.concatenate([m.ravel() for m in (*c_blocks, *s_blocks)])

    grads_exact: dict[float, np.ndarray] = {}
    grads_fixed: dict[float, np.ndarray] = {}
    for choice_t in ((1.0, 0.003, 0.0), (1.0, 0.01, 0.0), (1.0, 0.03, 0.0), (1.0, 0.01, 1.0e-3)):
        closed_occ, r0_bar, closed_fix = eval_pipeline(closure_base, stored_base, choice_t, need_grad=True)
        ana_full = directional(closed_occ, r0_bar)
        ana_fix = directional(closed_fix, None)
        fd_val = _slope(
            lambda pair: eval_pipeline(pair[:4], pair[4:], choice_t, need_grad=False),
            [*closure_base, *stored_base],
            [*d_closure, *d_stored],
            h=5.0e-5,
        )
        rel_full = abs(ana_full - fd_val) / abs(fd_val)
        rel_fix_dir = abs(ana_fix - fd_val) / abs(fd_val)
        assert rel_full < 1.0e-6, f"choice={choice_t}: rel_full={rel_full:.3e} >= 1e-6 (ana={ana_full}, fd={fd_val})"
        g_ex = grad_vec(closed_occ, r0_bar)
        g_fx = grad_vec(closed_fix, None)
        if choice_t[2] == 0.0:
            grads_exact[choice_t[1]] = g_ex
            grads_fixed[choice_t[1]] = g_fx
        if choice_t == (1.0, 0.03, 0.0):
            # Negative control: fixed-trial derivative has O(w) error (~1e-3 to 1e-2) vs exact < 1e-6!
            rel_fix_mat = float(np.linalg.norm(g_fx - g_ex) / np.linalg.norm(g_ex))
            assert rel_fix_mat > 1.0e-3 and rel_fix_dir > 1.0e-4, (
                f"expected large fixed-trial error at w=3%, got mat={rel_fix_mat:.3e}, dir={rel_fix_dir:.3e}"
            )

    # Quadratic O(w^2) insensitivity across w = 0.003, 0.01, 0.03:
    drift_small = float(np.linalg.norm(grads_exact[0.01] - grads_exact[0.003]))
    drift_large = float(np.linalg.norm(grads_exact[0.03] - grads_exact[0.01]))
    span_exact = float(np.linalg.norm(grads_exact[0.03] - grads_exact[0.003]))
    span_fixed = float(np.linalg.norm(grads_fixed[0.03] - grads_fixed[0.003]))
    assert drift_small / drift_large < 0.2, f"expected quadratic O(w^2) ratio < 0.2, got {drift_small / drift_large:.3f}"
    assert span_fixed / max(span_exact, 1.0e-30) > 20.0, (
        f"expected >20x regularizer insensitivity improvement, got {span_fixed / max(span_exact, 1e-30):.1f}x"
    )


@pytest.mark.parametrize("share,iso", [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.5, 1.0e-3)])
def test_carrier_tail_derivative_fd_with_share(monkeypatch, share, iso):
    """End-to-end carrier tail FD parity (< 1e-6) across share in (0, 0.5, 1.0) and iso=1e-3,
    including near_axis_stage static_pull and perturbations to both occupied and carrier moments."""
    monkeypatch.setattr(matrices, "FOLLOW_TRIAL", True)
    from gw import band_tail_algebra as algebra

    rng, ops, n = np.random.default_rng(757 + int(10 * share) + int(iso > 0.0)), local_ops(), 6
    g_s, factor = 2.0, 4.0 / EDGE
    h = np.eye(n) + 0.15 * _random(rng, 1, n, n)
    low_occ, _ = _measure(rng, rng.uniform(0.15, 1.4, 24), n=n)
    high_occ, _ = _well_spread_measure(rng, n, n_lines=44, lo=1.3, hi=6.0)
    low_car, _ = _measure(rng, rng.uniform(0.15, 1.4, 20), n=n)
    high_car, _ = _well_spread_measure(rng, n, n_lines=40, lo=1.3, hi=6.0)
    cl_occ = [_dagger(h) @ low_occ[k] @ h + (EDGE**k) * high_occ[k] for k in range(4)]
    st_occ = [low_occ[k].copy() for k in range(4)]
    cl_car = [_dagger(h) @ low_car[k] @ h + (EDGE**k) * high_car[k] for k in range(4)]
    st_car = [low_car[k].copy() for k in range(4)]

    nu_grid = (0.3 * EDGE, 1.2 * EDGE)
    wt_grid = (0.55, 0.45)
    x_list = [0.05 * _measure(rng, np.ones(12), n=n)[0][0] for _ in nu_grid]
    l_list = [0.2 * _hermitian(rng, 1, n, n) for _ in nu_grid]
    # Include one near_axis_stage point to exercise static_pull -> t0_bar_0!
    lowest, z_pt = 0.05, 0.11 + 0.03j
    angle = float(0.5 * np.angle(1.0 / (lowest**2 - z_pt**2)))
    _, x_near_tot = _measure(rng, np.concatenate([[lowest, 0.109, 0.112], rng.uniform(lowest, 2.0, 20)]), n=n)
    x_near = [x_near_tot(lambda x, part=p: 0.04 * getattr(x / (x * x - z_pt * z_pt), part)) for p in ("real", "imag")]
    l_near = [0.15 * _hermitian(rng, 1, n, n) for _ in range(2)]

    d_cl_occ = [_hermitian(rng, 1, n, n) * (0.12 * np.abs(c).max()) for c in cl_occ]
    d_st_occ = [_hermitian(rng, 1, n, n) * (0.12 * np.abs(s).max()) for s in st_occ]
    d_cl_car = [_hermitian(rng, 1, n, n) * (0.12 * np.abs(c).max()) for c in cl_car]
    d_st_car = [_hermitian(rng, 1, n, n) * (0.12 * np.abs(s).max()) for s in st_car]
    c_reg = tuple(sum(w_r * x_r**k for x_r, w_r in algebra._REGULAR) for k in range(4))
    choice_t = (1.0, 0.02, iso)

    def eval_carriers(co, so, cc, sc, *, need_grad: bool = False):
        with monkeypatch.context() as mp:
            mp.setattr(algebra, "_REGULAR_CHOICES", (choice_t,))
            h_d = jnp.asarray(h)
            co_in = [jnp.asarray(co[k] + share * cc[k]) for k in range(4)]
            so_in = [jnp.asarray(so[k] + share * sc[k]) for k in range(4)]
            tail = matrices.tail_stage(ops, [*co_in, *so_in, h_d], edge=EDGE, factor=factor)
            trial, t0, occupied, choice = tail["trial"], tail["t"], tail["occupied"], tail["choice"]
            mine = matrices.carrier_stage(ops, [*(jnp.asarray(a) for a in cc), *(jnp.asarray(a) for a in sc), h_d, *t0], edge=EDGE)
            if share != 0.0:
                occupied = [ops.lin((1.0, x), (-share, y)) for x, y in zip(occupied, mine)]
            if not need_grad:
                val = 0.0
                for nu_i, wt_i, x_i, l_i in zip(nu_grid, wt_grid, x_list, l_list):
                    out = matrices.frequency_stage(
                        ops, [jnp.asarray(x_i), h_d, *trial, *occupied, jnp.asarray(l_i), *mine],
                        nu=nu_i, weight=wt_i, edge=EDGE, factor=factor, g_s=g_s,
                    )
                    val += float(np.asarray(out["value"]).sum().real)
                out_n = matrices.near_axis_stage(
                    ops, [jnp.asarray(x_near[0]), jnp.asarray(x_near[1]), h_d, occupied[4],
                          jnp.asarray(l_near[0]), jnp.asarray(l_near[1])],
                    angle=angle, factor=factor, g_s=g_s,
                )
                val += float(np.asarray(out_n["value"]).sum().real)
                return val

            p_occ, p_car = [None] * 5, [None] * 5
            p_m1_trial = reg_bar = None
            kept_c, weight_c, iso_c = (np.asarray(v, dtype=np.float64) for v in choice)
            for nu_i, wt_i, x_i, l_i in zip(nu_grid, wt_grid, x_list, l_list):
                out = matrices.frequency_stage(
                    ops, [jnp.asarray(x_i), h_d, *trial, *occupied, jnp.asarray(l_i), *mine],
                    nu=nu_i, weight=wt_i, edge=EDGE, factor=factor, g_s=g_s, symmetrize_pull=False,
                )
                for k_i in range(5):
                    p_occ[k_i] = out["pull"][k_i] if p_occ[k_i] is None else ops.lin((1.0, p_occ[k_i]), (1.0, out["pull"][k_i]))
                    p_car[k_i] = out["carrier_pull"][k_i] if p_car[k_i] is None else ops.lin((1.0, p_car[k_i]), (1.0, out["carrier_pull"][k_i]))
                tp = out["trial_pull"]
                for k_i in range(4):
                    p_occ[k_i] = ops.lin((1.0, p_occ[k_i]), (1.0, tp[k_i]))
                    if share != 0.0:
                        p_car[k_i] = ops.lin((1.0, p_car[k_i]), (share * kept_c, tp[k_i]))
                p_m1_trial = tp[4] if p_m1_trial is None else ops.lin((1.0, p_m1_trial), (1.0, tp[4]))
                r_step = ops.lin(*((c_reg[k_i], tp[k_i]) for k_i in range(4)))
                reg_bar = r_step if reg_bar is None else ops.lin((1.0, reg_bar), (1.0, r_step))
            out_n = matrices.near_axis_stage(
                ops, [jnp.asarray(x_near[0]), jnp.asarray(x_near[1]), h_d, occupied[4],
                      jnp.asarray(l_near[0]), jnp.asarray(l_near[1])],
                angle=angle, factor=factor, g_s=g_s,
            )
            p_occ[4] = ops.lin((1.0, p_occ[4]), (1.0, out_n["static_pull"]))

            need_r0 = bool(np.any(iso_c > 0.0))
            close_ops = [*p_occ, p_m1_trial, reg_bar, *trial[:4], *occupied[:4], *t0, *p_car, *mine[:4]]
            if need_r0:
                close_ops.append(matrices._framed(ops, h_d, jnp.asarray(so[0] + share * sc[0])))
            choice_dev = jnp.asarray(np.stack([kept_c, weight_c, iso_c], axis=1))
            return matrices.closing_stage(ops, close_ops, choice_dev, carriers=True, share=share, with_r0=need_r0)

    closed = eval_carriers(cl_occ, st_occ, cl_car, st_car, need_grad=True)
    # Test occupied-only, carrier-only, and combined perturbations.
    for tag, (dco, dso, dcc, dsc) in (
        ("occ", (d_cl_occ, d_st_occ, [0.0 * a for a in d_cl_car], [0.0 * a for a in d_st_car])),
        ("car", ([0.0 * a for a in d_cl_occ], [0.0 * a for a in d_st_occ], d_cl_car, d_st_car)),
        ("both", (d_cl_occ, d_st_occ, d_cl_car, d_st_car)),
    ):
        ana = 0.0
        for k_i in range(4):
            ana += _trace([(closed["occupied"][k_i], (EDGE**-k_i) * (dco[k_i] - _dagger(h) @ dso[k_i] @ h))])
            ana += _trace([(closed["carriers"][k_i], (EDGE**-k_i) * (dcc[k_i] - _dagger(h) @ dsc[k_i] @ h))])
        ana += _trace([(closed["r0_bar"], _dagger(h) @ (dso[0] + share * dsc[0]) @ h)])
        fd = _slope(
            lambda all_m: eval_carriers(all_m[0:4], all_m[4:8], all_m[8:12], all_m[12:16], need_grad=False),
            [*cl_occ, *st_occ, *cl_car, *st_car],
            [*dco, *dso, *dcc, *dsc],
            h=5.0e-5,
        )
        assert abs(fd) > 1.0e-5
        assert abs(ana - fd) / abs(fd) < 1.0e-6, f"share={share} iso={iso} tag={tag}: rel={abs(ana - fd)/abs(fd):.3e}"


@pytest.mark.parametrize("follow", [False, True])
def test_sublever_4a_last_use_release(cpu_mesh_2x2, monkeypatch, follow):
    """Sub-lever 4a: carrier line/near/pairs release before closing_stage/settle, and release_forward=True
    releases work.chi (chi_tau) and prep.stored right after screening while respecting _keep_handoff."""
    monkeypatch.setattr(matrices, "FOLLOW_TRIAL", follow)
    from gw import band_tail_algebra as algebra
    from gw.forces import energies

    mesh = cpu_mesh_2x2
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: False)
    monkeypatch.setattr(algebra, "group_width", lambda *_a, **_kw: 1)
    monkeypatch.setattr(energies, "_SAME_SCREENING", (1.0e9, 1.0e9))

    # 1. RPA parity + release_forward=True releases chi_tau and prep.stored before Closure.
    w_ref, FakeCell, kernel_ref, car_rule = _make_synthetic_workspace(mesh, with_cell=False, with_kernel=True, whole=False, deep=True)
    w_rel, _, kernel_rel, _ = _make_synthetic_workspace(mesh, with_cell=False, with_kernel=True, whole=False, deep=True)
    monkeypatch.setattr(energies, "Cell", FakeCell)
    monkeypatch.setattr(quadrature, "carrier_rule", lambda *_a, **_kw: car_rule)

    chi_tau_ref = w_ref.chi.parts[0]
    e_ref, sl_ref = energies.rpa_correlation(w_ref, release_forward=False)
    assert w_ref.chi is not None and chi_tau_ref in w_ref.prep.stacks and w_ref.prep.stored in w_ref.prep.stacks

    seen_at_closure = {}
    orig_clos = w_rel.closure

    def spy_clos(*a, **kw):
        seen_at_closure["chi"] = w_rel.chi
        seen_at_closure["stored"] = w_rel.prep.stored
        return orig_clos(*a, **kw)

    spy_clos.aside = contextlib.nullcontext
    w_rel.closure = spy_clos
    e_rel, sl_rel = energies.rpa_correlation(w_rel, release_forward=True)
    assert seen_at_closure == {"chi": None, "stored": None}
    assert e_rel == pytest.approx(e_ref, abs=1e-14, rel=1e-14)
    _assert_slopes_close(sl_rel, sl_ref, atol=1e-14)

    # 2. Carriers: verify line/near/pairs are released BEFORE closing_stage on last group,
    # and release_forward=True respects _keep_handoff=True (keeps prep.stored, releases chi_tau).
    parts_ref, csl_ref = energies.carrier_energy(w_ref, broadening=ETA, kernel=kernel_ref, release_forward=False)
    w_car, _, kernel_car, _ = _make_synthetic_workspace(mesh, with_cell=False, with_kernel=True, whole=False, deep=True)
    w_car.prep._keep_handoff = True
    orig_closing = matrices.closing_stage
    stacks_at_closing = []

    def spy_closing(*a, **kw):
        stacks_at_closing.append(len(w_car.prep.stacks))
        return orig_closing(*a, **kw)

    monkeypatch.setattr(matrices, "closing_stage", spy_closing)
    parts_rel, csl_rel = energies.carrier_energy(w_car, broadening=ETA, kernel=kernel_car, release_forward=True)
    # On the last q-group (index 1 of 2), near + line + pairs + chi_tau (4 stacks) are already released before closing_stage!
    # With fixed trial vectors the stage runs once per set of outer states, the occupied ones and the carriers.
    each = 1 if follow else 2
    assert len(stacks_at_closing) == 2 * each and max(stacks_at_closing[each:]) <= min(stacks_at_closing[:each]) - 4
    assert w_car.chi is None and w_car.prep.stored is not None and w_car.prep.stored in w_car.prep.stacks
    for k_p in parts_ref:
        assert parts_rel[k_p] == pytest.approx(parts_ref[k_p], abs=1e-14, rel=1e-14), k_p
    _assert_slopes_close(csl_rel, csl_ref, atol=1e-14)

    for wk in (w_ref, w_rel, w_car):
        wk.release()
        for st in (wk.prep.frame, wk.prep.closure, wk.prep.stored):
            if st is not None:
                st.release()


@pytest.mark.parametrize("follow", [False, True])
def test_closing_stage_preserves_caller_operands_and_tiny_mbare_fd(cpu_mesh_2x2, monkeypatch, follow):
    """P0-1 (caller-owned operands survive closing_stage), P1-2 (kept == kept_c on tiny m_bare ~ 1e-15),
    and P2-5 (prep.short accounts for transient trial_acc matrices with the right sign)."""
    monkeypatch.setattr(matrices, "FOLLOW_TRIAL", follow)
    from gw import band_tail_algebra as algebra
    from gw.forces import energies
    from gw.forces.preparation import Stack

    mesh = cpu_mesh_2x2
    fops = algebra.face_ops(mesh)
    n, factor = 8, 4.0 / EDGE
    rng = np.random.default_rng(911)

    # --- P0-1: caller-owned operands (static, p_occ[4], p_m1_trial, p_car[4]) are NOT deleted ---
    h = np.eye(n) + 0.12 * _random(rng, 2, n, n)
    low_m, _ = _measure(rng, rng.uniform(0.2, 1.3, 18), n=n)
    low_m = [np.repeat(0.25 * a, 2, axis=0) for a in low_m]
    high_m, _ = _well_spread_measure(rng, n, n_lines=24, lo=1.3, hi=8.0, scale=2.5)
    high_m = [np.repeat(a, 2, axis=0) for a in high_m]
    cl_m = [_dagger(h) @ low_m[k] @ h + (EDGE**k) * high_m[k] for k in range(4)]
    tail_f = matrices.tail_stage(
        fops, [*(_face(a, mesh) for a in cl_m), *(_face(a, mesh) for a in low_m), _face(h, mesh)],
        edge=EDGE, factor=factor,
    )
    p_occ_f = [_face(_random(rng, 2, n, n), mesh) for _ in range(5)]
    p_m1_trial_f = _face(_random(rng, 2, n, n), mesh)
    reg_bar_f = _face(_random(rng, 2, n, n), mesh)
    p_car_f = [_face(_random(rng, 2, n, n), mesh) for _ in range(5)]
    mine_f = [_face(a, mesh) for a in high_m]
    r0_f = _face(_hermitian(rng, 2, n, n), mesh)
    choice_dev = pw.everywhere(np.array([[1.0, 0.01, 1.0e-3], [0.0, 0.01, 1.0e-3]], dtype=np.float64), mesh)

    # Legacy 7-operand form keeps static alive.
    legacy_static = _face(_random(rng, 2, n, n), mesh)
    legacy_out = matrices.closing_stage(fops, [*p_occ_f[:4], legacy_static, *tail_f["t"]])
    assert not legacy_static.is_deleted() and len(legacy_out) == 4

    # Exact-dt form keeps p_occ[4], p_m1_trial, p_car[4], reg_bar, r0 alive and masks q=1 (kept_c=0) dp_trial.
    close_ops = [
        *p_occ_f, p_m1_trial_f, reg_bar_f,
        *tail_f["trial"][:4], *tail_f["occupied"][:4], *tail_f["t"],
        *p_car_f, *mine_f, r0_f,
    ]
    closed_f = matrices.closing_stage(fops, list(close_ops), choice_dev, carriers=True, share=0.5, with_r0=True)
    for owned in (p_occ_f[4], p_m1_trial_f, p_car_f[4], reg_bar_f, r0_f):
        assert not owned.is_deleted()
    assert len(closed_f["occupied"]) == 4 and len(closed_f["carriers"]) == 4

    # Verify q=1 (kept_c=0) receives zero dp_trial in closed_occ (P1-2 matrices.py:364).
    p_occ_zero = [_face(np.zeros((2, n, n), complex), mesh) for _ in range(5)]
    p_car_zero = [_face(np.zeros((2, n, n), complex), mesh) for _ in range(5)]
    close_zero = [
        *p_occ_zero, p_m1_trial_f, reg_bar_f,
        *tail_f["trial"][:4], *tail_f["occupied"][:4], *tail_f["t"],
        *p_car_zero, *mine_f,
    ]
    choice_zero = pw.everywhere(np.array([[1.0, 0.01, 0.0], [0.0, 0.01, 0.0]], dtype=np.float64), mesh)
    closed_z = matrices.closing_stage(fops, list(close_zero), choice_zero, carriers=True, share=0.5, with_r0=False)
    for k_i in range(4):
        assert np.max(np.abs(np.asarray(closed_z["occupied"][k_i])[1])) < 1.0e-13
        assert np.max(np.abs(np.asarray(closed_z["carriers"][k_i])[1])) < 1.0e-13

    # --- P1-2: tiny m_bare = 1e-15 * high_m (kept_c = 1.0 vs old _ROUNDING=1e-12) matches _screen FD < 1e-6 ---
    w_tiny, _, _, _ = _make_synthetic_workspace(mesh, with_cell=False, with_kernel=False, whole=False)
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: False)
    monkeypatch.setattr(algebra, "group_width", lambda *_a, **_kw: 1)
    monkeypatch.setattr(energies, "_SAME_SCREENING", (1.0e9, 1.0e9))
    prep = w_tiny.prep
    n_q, n_mu = prep.n_q, prep.n_mu
    edge_t = prep.levels.edge_ry
    rng_t = np.random.default_rng(919)
    h_t = np.asarray(prep.frame.all_q(0))
    st_t = [np.asarray(prep.stored.all_q(k)) for k in range(4)]
    hi_t, _ = _well_spread_measure(rng_t, n_mu, n_lines=18, lo=1.3, hi=7.0, scale=2.0)
    hi_t = [np.repeat(a, n_q, axis=0) for a in hi_t]
    tiny_scale = 1.0e-15
    cl_base = [_dagger(h_t) @ st_t[k] @ h_t + (edge_t**k) * (tiny_scale * hi_t[k]) for k in range(4)]
    d_cl = [_hermitian(rng_t, n_q, n_mu, n_mu) * (1.0e-3 * np.abs(st_t[k]).max()) for k in range(4)]
    for q_i in range(n_q):
        if prep.real[q_i]:
            for k_i in range(4):
                d_cl[k_i][q_i] = d_cl[k_i][q_i].real

    def _run_screen_at(cl_list):
        cl_stack = Stack(prep, 4)
        for k_i in range(4):
            for rows in prep.groups:
                cl_stack.put(k_i, rows, _face(cl_list[k_i][rows.start:rows.stop], mesh))
        old_cl = prep.closure
        prep.closure = cl_stack
        try:
            en, z_s, _, pulls_s = energies._screen(w_tiny, w_tiny.chi, w_tiny.rule.c)
            kept_mask = prep.receipt["tail_kept_mask"].copy()
            pulls_arr = [np.asarray(pulls_s.all_q(k_i)) for k_i in range(4)]
            z_s.release()
            pulls_s.release()
            return float(en[0]), kept_mask, pulls_arr
        finally:
            prep.closure = old_cl
            cl_stack.release()

    with monkeypatch.context() as mp:
        mp.setattr(algebra, "_REGULAR_CHOICES", ((1.0, 0.02, 0.0),))
        _, kept_mask, pulls_arr = _run_screen_at(cl_base)
        assert np.all(kept_mask == 1.0), f"expected kept == kept_c == 1.0 on tiny m_bare, got {kept_mask}"
        ana_tiny = sum(float(np.trace((pulls_arr[k_i] @ d_cl[k_i]).sum(axis=0)).real) for k_i in range(4))
        fd_tiny = _slope(lambda a: _run_screen_at(a)[0], cl_base, d_cl, h=1.0e-6)
        assert abs(fd_tiny) > 1.0e-6
        assert abs(ana_tiny - fd_tiny) / abs(fd_tiny) < 1.0e-6

    # --- P2-5: prep.short receives max(0, len(sums) - n_extra) (spills earlier when trial_acc is active) ---
    short_calls: list[int] = []
    orig_short = prep.short

    def spy_short(r_grp, held_arg):
        short_calls.append(int(held_arg))
        return orig_short(r_grp, held_arg)

    monkeypatch.setattr(prep, "short", spy_short)
    # Force multiple frequency blocks so trial_acc has n_extra = 2 during blocks().
    orig_blocks = prep.blocks
    monkeypatch.setattr(prep, "blocks", lambda n_b, r_grp, n_h: [np.array([i]) for i in range(n_b)])
    en_s, z_s, _, p_s = energies._screen(w_tiny, w_tiny.chi, w_tiny.rule.c)
    z_s.release()
    p_s.release()
    monkeypatch.setattr(prep, "blocks", orig_blocks)
    # After 1st frequency, len(sums) == 5 and n_extra == 2 => held_arg == 3 (NOT 7!); with fixed trial vectors n_extra == 0.
    held = 3 if follow else 5
    assert any(h_arg == held for h_arg in short_calls), f"expected held_arg == {held}, got {short_calls}"
    assert max(short_calls) <= held

    w_tiny.release()
    for st in (prep.frame, prep.closure, prep.stored):
        if st is not None:
            st.release()


def test_run_forces_release_forward_wiring(monkeypatch, tmp_path):
    """P1-4: ForceSession threads release_forward to rpa_correlation/carrier_energy and run_forces enables it
    ONLY on the final energy call (never on earlier states or when allow_dynamic_states=True)."""
    from types import SimpleNamespace as NS
    from gw.forces import driver as drv, energies

    # 1. ForceSession.run_rpa and run_state forward release_forward cleanly (and tolerate legacy stubs).
    seen_en: list[tuple[str, bool]] = []
    sess = drv.ForceSession(None, None, None, None, sym=None, V_q=None, zeta_source=None, mesh_xy=None, specs=())
    sess.prep = NS(receipt={}, n_occ=1, fields_aside=contextlib.nullcontext)
    sess.wfn = NS(ntran=1)
    sess.work = NS(field=NS(other=None), closure=NS(aside=contextlib.nullcontext))
    sess._gradient = lambda label, _sl, *, symmetrize=True: (np.zeros((1, 3)), {})

    def _spy_rpa(_work, *, release_forward: bool = False):
        seen_en.append(("rpa", bool(release_forward)))
        return -0.5, NS()

    def _spy_car(_work, *, broadening, kernel=None, release_forward: bool = False):
        seen_en.append(("car", bool(release_forward)))
        return {"e_DFT": 0.2}, NS()

    monkeypatch.setattr(energies, "rpa_correlation", _spy_rpa)
    monkeypatch.setattr(energies, "carrier_energy", _spy_car)
    monkeypatch.setattr(energies, "exchange_minus_xc", lambda _w: (-0.1, NS()))

    sp0 = drv.ForceStateSpec(name="s0", kind="carrier", description="s0", source_file="s0.dat", carriers=np.zeros((1, 2)))
    sess.run_rpa(release_forward=False)
    sess.run_rpa(release_forward=True)
    sess.run_state(sp0, broadening=0.01, is_first=True, release_forward=False)
    sess.run_state(sp0, broadening=0.01, is_first=True, release_forward=True)
    assert seen_en == [("rpa", False), ("rpa", True), ("car", False), ("car", True)]

    # 2. run_forces schedules release_forward=True ONLY on the final energy call across all combinations.
    sp1 = drv.ForceStateSpec(name="s1", kind="carrier", description="s1", source_file="s1.dat", carriers=np.zeros((1, 2)))

    def _exercise_run_forces(*, rpa: bool, specs: list, allow_dynamic: bool) -> list[tuple[str, bool]]:
        calls: list[tuple[str, bool]] = []

        class _FakeSession:
            def __init__(self, *_a, **_kw):
                self.allow_dynamic_states = allow_dynamic
                self.prep = NS(receipt={"seconds": {}}, levels=NS(edge_ry=1.0, top_ry=0.0, n_stored=2), n_q=1, n_occ=1, n_mu=2, gap=0.1, energy=np.zeros((1, 2)), qids=[0], q_weight=[1.0], real=[True])
                self.work = NS(field=NS(other=None), rule=NS(nu=np.array([0.1]), weight=np.array([1.0]), tau=np.array([0.1]), frequency_error=0.0, error=0.0))
                self.note = "test"
                self.records = []
                self.gradients = {}

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def run_rpa(self, *, release_forward: bool = False):
                calls.append(("rpa", bool(release_forward)))
                return {"rpa": np.zeros((1, 3)), "rpa_correlation": np.zeros((1, 3)), "rpa_exchange": np.zeros((1, 3)), "e_c": -0.5, "e_x": -0.1, "record": None}

            def run_state(self, spec, *, broadening, is_first=False, release_forward: bool = False):
                calls.append((f"state:{spec.name}", bool(release_forward)))
                return {"name": spec.name, "description": spec.description, "grad": np.zeros((1, 3)), "parts": {"e_DFT": 0.1}, "total": 0.1, "spec": spec, "record": None}

        with monkeypatch.context() as mp:
            mp.setattr(drv, "ForceSession", _FakeSession)
            mp.setattr(drv, "resolve_state_specs", lambda *_a, **_kw: list(specs))
            mp.setattr(drv, "_write_rpa_dat", lambda *_a, **_kw: str(tmp_path / "rpa.dat"))
            mp.setattr(drv, "_write_carrier_dat", lambda *_a, **_kw: str(tmp_path / "car.dat"))
            mp.setattr("file_io.forces_output.write_forces_h5", lambda *_a, **_kw: str(tmp_path / "forces.h5"))
            mp.setattr("file_io.forces_output.format_forces_state_card", lambda *_a, **_kw: "")
            mp.setattr(drv, "_build_run_metadata", lambda *_a, **_kw: NS())
            cfg = NS(
                input_dir=str(tmp_path),
                forces=NS(rpa=rpa, frequencies=4),
                sigma=NS(regularization_ev=0.1),
            )
            drv.run_forces(None, NS(), NS(), cfg, sym=None, V_q=None, zeta_source=None, mesh_xy=None)
        return calls

    assert _exercise_run_forces(rpa=True, specs=[], allow_dynamic=False) == [("rpa", True)]
    assert _exercise_run_forces(rpa=True, specs=[sp0], allow_dynamic=False) == [("rpa", False), ("state:s0", True)]
    assert _exercise_run_forces(rpa=True, specs=[sp0, sp1], allow_dynamic=False) == [
        ("rpa", False), ("state:s0", False), ("state:s1", True),
    ]
    assert _exercise_run_forces(rpa=False, specs=[sp0, sp1], allow_dynamic=False) == [
        ("state:s0", False), ("state:s1", True),
    ]
    assert _exercise_run_forces(rpa=True, specs=[sp0], allow_dynamic=True) == [
        ("rpa", False), ("state:s0", False),
    ]


@pytest.mark.parametrize("p_size", [1, 4])
@pytest.mark.parametrize("real_gamma", [False, True])
def test_act_excitons_batching_parity_and_potentials_count(cpu_mesh_2x2, monkeypatch, p_size, real_gamma):
    """M4 Task 2: act_excitons matches per-exciton act to <1e-13 on P=1 & P=4 with ceil(M/B) _potentials calls."""
    from copy import copy
    from dataclasses import replace
    from jax.sharding import Mesh
    from gw.forces.kernel import Kernel

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y")) if p_size == 1 else cpu_mesh_2x2
    rng, grid, n_v, n_c, n_mu, m_ex = np.random.default_rng(77 + p_size + int(real_gamma)), (8, 8, 1), 2, 3, 16, 6
    k = np.array([[0.0, 0.0, 0.0]])
    g = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)])[None]
    live = np.ones((1, 9), bool)
    index = np.stack(np.meshgrid(np.arange(4), np.arange(4), [0], indexing="ij"), -1).reshape(-1, 3)
    grid_idx = np.stack(np.meshgrid(np.arange(8), np.arange(8), [0], indexing="ij"), -1).reshape(-1, 3)
    waves_mu = np.exp(2j * np.pi * g[0] @ (index / 8.0).T) / 8.0
    waves_r = np.exp(2j * np.pi * g[0] @ (grid_idx / 8.0).T) / 8.0
    partner = pw.partners(k, g, live, grid)

    def _even_g(x):
        return 0.5 * (x + np.conj(np.take_along_axis(x, partner[:, None], 2)))

    fields_c = _even_g(_random(rng, 1, n_mu, 9))
    f_r = 8.0 * fields_c @ waves_mu
    z_raw = _hermitian(rng, 1, n_mu, n_mu)
    z_mat = 0.02 * (z_raw.real if real_gamma else z_raw)
    c_raw = _even_g(_random(rng, 1, n_v + n_c, 9)) if real_gamma else _random(rng, 1, n_v + n_c, 9)
    pad_n = (-(n_v + n_c + 1)) % p_size
    pad = np.pad(c_raw, ((0, 0), (1, pad_n), (0, 0)))
    pad[:, 0] = (_even_g(_random(rng, 1, 1, 9)) if real_gamma else _random(rng, 1, 1, 9))[:, 0]
    spheres = pw.Spheres(grid, (1, 1, 1), k, np.arange(1), g, live, partner=partner if real_gamma else None, spins=1)
    basis = NS(lattice=grid, packed_indices=index, canonical_indices=index, active_mask=np.ones(n_mu))
    meta = NS(mu_basis=basis)
    rows_dev = _rows(pad, mesh)
    if real_gamma:
        from gw.wave_rows import real_rows_sharded_program
        orbitals = pw.make_real_gamma_orbitals(rows_dev, spheres, np.zeros((1, 10)), 2, n_v + n_c + 1, meta, mesh)
        fields_dev = real_rows_sharded_program(mesh, pw.ROWS)(_rows(fields_c, mesh))
        frame_dev = _face(np.swapaxes(f_r.real, 1, 2), mesh)
    else:
        orbitals = pw.Orbitals(
            rows_dev, pw.at_points(rows_dev, spheres, meta, mesh),
            np.zeros((1, pad.shape[1])), 2, n_v + n_c + 1,
        )
        fields_dev = _rows(fields_c, mesh)
        frame_dev = _face(np.swapaxes(f_r, 1, 2), mesh)

    # Even v_q0 so real-Gamma exchange potential U is strictly real.
    v0 = 1.0 / (1.0 + np.sum(g**2, axis=2))
    stored = object.__new__(bands.StoredBands)
    stored.mesh, stored.chunk, stored.wide = mesh, max(1, n_mu // p_size), max(1, n_mu // p_size)
    stored.spheres = spheres
    stored.frame = frame_dev
    stored.convolution = pw.Convolution(spheres, k, g, live, mesh)
    stored.opposite = (
        tuple(pw.everywhere(x, mesh) for x in (partner, pw.partners(k, g, live, stored.convolution.grid)))
        if real_gamma else None
    )
    stored.prep = NS(
        n_mu=n_mu, n_q=1, n_occ=3 + n_v, even=True, fields=fields_dev, meta=meta,
        lap=lambda *_a: None, device_budget=None,
        potentials=NS(q=k, g=np.moveaxis(g, 1, 2), live=live, v=v0),
    )

    # Pure real amplitudes in real_gamma mode -> exactly M=6 exciton terms (1 real part each).
    amps = rng.normal(size=(m_ex, 1, n_c, n_v)) + (0.0j if real_gamma else 1.0j * rng.normal(size=(m_ex, 1, n_c, n_v)))
    shares = np.linspace(0.1, 0.35, m_ex)
    shares /= shares.sum()
    n_win = 3 + np.arange(n_v + n_c)
    kinds = [np.pad(on * np.ones((1, 1)), ((0, 0), (3, 0))) for on in (n_win >= 3 + n_v, n_win < 3 + n_v)]
    only = [pw.everywhere(orbitals.pad(x)[..., None], mesh) for x in kinds]

    def _on_grid(rows):
        return np.asarray(rows) @ waves_r

    density_calls, on_calls = [], []

    def _spy_density(orb_in, chi):
        density_calls.append(1)
        return 2.0 * np.sum((_on_grid(orb_in.rows).conj() * _on_grid(chi)).real, axis=(0, 1))

    def _spy_on(u, orb_in):
        on_calls.append(np.iscomplexobj(u))
        out_r = (np.asarray(u).reshape(1, 1, -1) * _on_grid(orb_in.rows)) @ waves_r.conj().T
        return _rows(out_r, mesh)

    field = NS(grid=grid, density=_spy_density, on=_spy_on)

    # Build reference via per-exciton StoredBands.act + exchange loop
    from distrib_la import matmul
    z_face = _face(z_mat, mesh)
    half_ref = matmul(stored.frame, z_face, mesh=mesh, batched_route="auto")
    if not real_gamma:
        half_ref = half_ref + 0.0j
    ref_attr = jnp.zeros_like(orbitals.rows)
    ref_total = jnp.zeros_like(orbitals.rows)
    pts_list = []
    kern = Kernel("", 3, 0.0, 0.0, 0.0, 0.0, (1, 1, 1), np.zeros((1, 5, 5)), np.zeros((1, 5)), amps, shares, 0.6)
    for sh, a in zip(shares, amps):
        mix = np.zeros((1, 5, 5), complex)
        mix[:, n_v:, :n_v], mix[:, :n_v, n_v:] = np.conj(a), np.swapaxes(a, 1, 2)
        p_rows = pw.combine(pw.device_face(kern.on_rows(orbitals, kern.on_rows(orbitals, mix, 1), 2), mesh), orbitals.rows, mesh)
        pts = pw.at_points(p_rows, spheres, meta, mesh, real_gamma=real_gamma)
        pts_list.append(pts)
        pair = replace(orbitals, points=pts)
        outer, inside = bands.Outer(pair, mesh), copy(stored)
        inside.bands = inside.occupied = pair
        inside.by_point = outer.by_point
        made = inside.act([half_ref], outer, kinds, kinds, ((0, 0, 0, 1.0), (0, 1, 1, 1.0)), need_t=False)[1]
        ref_attr = ref_attr + float(sh) * sum(x * on for x, on in zip(made, only))
        re_d, im_d = (_spy_density(pair, z * p_rows * only[0]) for z in (1.0, -1.0j))
        from gw.forces.kernel import _potential_at_zero
        u_ref = 0.6 * _potential_at_zero(stored.prep.potentials, 0.5 * (re_d - 1.0j * im_d).reshape(grid))
        made_tot = [x + _spy_on(v, replace(pair, rows=p_rows)) for x, v in zip(made, (u_ref, np.conj(u_ref)))]
        ref_total = ref_total + float(sh) * sum(x * on for x, on in zip(made_tot, only))

    # 1. Direct act_excitons vs per-exciton act parity (< 1e-13)
    got_attr = stored.act_excitons(half_ref, orbitals, pts_list, shares, kinds)
    np.testing.assert_allclose(np.asarray(got_attr), np.asarray(ref_attr), rtol=1e-13, atol=1e-13)

    # 2. Full Kernel.opened parity (< 1e-13) + spy _potentials call count == ceil(M/B) = ceil(6/4) = 2!
    density_calls.clear()
    on_calls.clear()
    pot_calls = []
    orig_pot = stored._potentials

    def _spy_pot(halves, real):
        pot_calls.append(len(halves))
        return orig_pot(halves, real)

    monkeypatch.setattr(stored, "_potentials", _spy_pot)
    got_total = kern.opened(orbitals, stored, field, NS(all_q=lambda _r: z_face), 0)
    np.testing.assert_allclose(np.asarray(got_total), np.asarray(ref_total), rtol=1e-13, atol=1e-13)
    assert len(pot_calls) == -(-m_ex // 4) == 2
    if real_gamma:
        assert len(density_calls) == m_ex
        assert len(on_calls) == m_ex and not any(on_calls)
    else:
        assert len(density_calls) == 2 * m_ex
        assert len(on_calls) == 2 * m_ex



