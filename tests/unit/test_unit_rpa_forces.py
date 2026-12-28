"""Forces from one backward pass: quadratures, matrix derivatives, symmetry, deck keys.

The matrix stages return, next to a value, the matrices its gradient is contracted with.  Here
each of them is compared with central differences of the value.  What the contraction with
orbitals does with them is checked against dense references in docs/theory/rpa-forces.md.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest

from gw.gw_config import LorraxConfig
from gw.rpa_algebra import N_POWERS, energy_stage, frequency_rule, make_rule
from solvers.moment_tail import local_ops

GAP, TOP, EDGE = 0.05, 4.0, 3.0


# ---------------------------------------------------------------------------
# Quadratures
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gap, n, bound", [(0.005, 32, 5e-3), (0.03, 24, 6e-4), (0.12, 16, 2e-3)])
def test_the_frequencies_follow_the_gap(gap, n, bound):
    nu, weight, error = frequency_rule(n, gap)
    assert error < bound
    a, b = gap, 30.0
    exact = np.sum(weight * 4 * a * b / ((a * a + nu**2) * (b * b + nu**2)))
    assert exact == pytest.approx(1.0 / (a + b), rel=2 * bound)


@pytest.mark.parametrize("n_nu", [12, 24])
def test_the_weights_of_chi0(n_nu):
    rule = make_rule(GAP, TOP, n_nu=n_nu)
    x = GAP * (TOP / GAP) ** np.linspace(0.0, 1.0, 211)
    basis = np.concatenate([np.exp(-x[:, None] * rule.tau[None]),
                            np.stack([x**p for p in range(N_POWERS)], 1)], axis=1)
    for weights, top in ((rule.even, x[None]), (rule.odd, rule.nu[:, None])):
        exact = top / (x[None] ** 2 + rule.nu[:, None] ** 2)
        assert (np.abs(weights @ basis.T - exact) / exact.max(axis=1, keepdims=True)).max() < 2e-3
    # Powers that would count pairs of occupied states are absent.
    n = len(rule.tau)
    assert not rule.even[:, [n, n + 2]].any() and not rule.odd[:, [n + 1, n + 3]].any()


@pytest.mark.parametrize("reach", [-0.5, 0.0, 0.5])
def test_the_weights_of_an_internal_electron(reach):
    from gw.sigma_density import make_line
    rule = make_rule(GAP, TOP, n_nu=32)
    line = make_line(rule, reach=reach * GAP, lowest=GAP, x_max=TOP, edge=EDGE, tol=1e-4)
    assert line.lowest == GAP and line.error < 2e-3
    x = -reach * GAP + (TOP + reach * GAP) * np.linspace(0.0, 1.0, 97) ** 2
    w = GAP * (60.0 / GAP) ** np.linspace(0.0, 1.0, 83)
    decay = np.exp(-x[:, None] * line.tau[None])
    s = 2.0 * w[None] / (w[None] ** 2 + rule.nu[:, None] ** 2)
    one = decay @ line.c.T @ s
    assert np.abs(one * (x[:, None] + w[None]) - 1.0)[:, w < 20.0].max() < 1e-2
    for y in (EDGE, 2.5 * EDGE):                                    # next to an omitted band
        d = 2.0 * rule.weight / (y * y + rule.nu**2)
        two = decay @ (line.even.T @ ((d * y)[:, None] * s)
                       - line.odd.T @ ((d * rule.nu)[:, None] * s))
        assert np.abs(two * (x[:, None] + w[None]) * (y + w[None]) - 1.0)[:, w < 20.0].max() < 2e-2


def test_states_deep_inside_the_bands_get_a_bounded_weight():
    from gw.sigma_density import _REACH, make_line
    rule = make_rule(GAP, TOP, n_nu=32)
    line = make_line(rule, reach=4.0 * GAP, lowest=GAP, x_max=TOP, edge=EDGE)
    assert line.lowest == pytest.approx(4.0 * GAP / _REACH)
    x, w = np.array([-4.0 * GAP]), np.linspace(GAP, line.lowest, 40)
    s = 2.0 * w[None] / (w[None] ** 2 + rule.nu[:, None] ** 2)
    value = np.exp(-x[:, None] * line.tau[None]) @ line.c.T @ s
    assert np.abs(value).max() < 5.0 / (line.lowest - 4.0 * GAP)     # a pole would diverge here
    with pytest.raises(ValueError, match="GATE sigma_density_reach"):
        make_line(rule, reach=0.5, lowest=GAP, x_max=TOP, edge=EDGE)


# ---------------------------------------------------------------------------
# Matrix derivatives
# ---------------------------------------------------------------------------

def _model(rule, seed=3, n=5, taus=None, shift=0.0):
    """Moments and sums of random transitions: occupied-occupied pairs, stored, omitted."""
    rng = np.random.default_rng(seed)
    taus = rule.tau if taus is None else taus

    def block(x, size):
        b = size * (rng.normal(size=(len(x), n)) + 1j * rng.normal(size=(len(x), n)))
        return x + shift, b
    parts = [block(np.array([-0.3, 0.0, 0.3]), 0.05), block(rng.uniform(GAP, 2.5, 30), 0.06),
             block(EDGE * rng.uniform(1.0, 6.0, 60), 0.08)]

    def total(f, blocks):
        return sum(np.conj(b.T) @ (f(x)[:, None] * b) for x, b in blocks)[None]
    closure = [total(lambda x, k=k: x**k, parts) for k in range(4)]
    stored = [total(lambda x, k=k: x**k, parts[:2]) for k in range(4)]
    return closure, stored, [total(lambda x, t=t: np.exp(-x * t), parts[1:2]) for t in taus]


def _directions(operands, seed=8):
    """Hermitian changes of every operand, small against it."""
    rng = np.random.default_rng(seed)
    out = []
    for a in operands:
        d = rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape)
        d = 0.5 * (d + np.conj(np.swapaxes(d, 1, 2)))
        out.append(d * np.abs(a).max() * 1.0e-3)
    return out


def _slope(value, operands, change, h=1.0e-2):
    up, down = (value([a + s * h * d for a, d in zip(operands, change)]) for s in (1, -1))
    return (up - down) / (2.0 * h)


def _pairing(matrices, change):
    """``sum Tr[X dA]`` of matrices given as ``X^+`` (``h`` is the identity here)."""
    return sum(float(np.real(np.vdot(np.asarray(x), d))) for x, d in zip(matrices, change)
               if x is not None)


@pytest.fixture
def exact_moments(monkeypatch):
    """The moments as they come.

    The two repairs of noisy ones reproduce good ones up to a ripple of 0.003.  The gradient
    leaves the ripple out on purpose; differences of the value would show its slope.
    """
    from gw import band_tail_algebra
    monkeypatch.setattr(band_tail_algebra, "consistent_third", lambda ops, m: m[3])
    monkeypatch.setattr(band_tail_algebra, "confine_zeroth", lambda ops, m: m[0])


@pytest.mark.parametrize("tail", [True, False])
def test_the_gradient_of_the_rpa_energy(tail, exact_moments):
    with jax.enable_x64(True):
        rule = make_rule(GAP, TOP, n_nu=12)
        closure, stored, exponentials = _model(rule)
        n = closure[0].shape[-1]
        operands = [*(closure if tail else []), *stored, *exponentials]
        static = dict(g_s=2.0, edge=EDGE, rule=rule.key, n_tau=len(rule.tau), tail=tail)

        def run(a, coupled=False):
            return energy_stage(local_ops(), [*map(jax.numpy.asarray, a), np.eye(n)[None] + 0j],
                                coupled=coupled, **static)

        def value(a):
            return float(np.real(np.trace(np.asarray(run(a)["energy"])[0])))
        res, d = run(operands, True), _directions(operands)
        if tail:
            # Exact only where the regular part stays what it is: it follows the stored M_0.
            d[4] = 0.0 * d[4]
        first = 4 if tail else 0
        found = _pairing(res["main"][len(rule.tau):], d[first:first + 4]) + _pairing(
            res["main"][:len(rule.tau)], d[first + 4:])
        if tail:
            found += _pairing(res["pull"], d[:4])
            assert all(x is not None for x in res["first"] + res["second"][:len(rule.tau)])
        assert found == pytest.approx(_slope(value, operands, d), rel=2e-3)


def test_the_gradient_of_a_density_against_sigma(exact_moments, monkeypatch):
    from gw import sigma_density
    from gw.sigma_density import density_stage, make_line
    monkeypatch.setattr(sigma_density, "consistent_third", lambda ops, m: m[3])
    monkeypatch.setattr(sigma_density, "confine_zeroth", lambda ops, m: m[0])
    monkeypatch.setattr(sigma_density, "_TRIAL_CHOICES", ((1.0e-7, 0.0),))
    with jax.enable_x64(True):
        rule = make_rule(GAP, TOP, n_nu=12)
        line = make_line(rule, reach=0.0, lowest=GAP, x_max=TOP, edge=EDGE)
        closure, stored, exponentials = _model(rule)
        n, n_line, unit = closure[0].shape[-1], len(line.tau), 0.9 * EDGE
        electron, hole = (_model(rule, seed=s, taus=line.tau, shift=0.1) for s in (11, 12))
        sums = [0.7 * a - 0.4 * b for a, b in zip(electron[2], hole[2])]
        operands = [*closure, *stored, *exponentials, *sums, sums[0],
                    *electron[0], *hole[0], *electron[1], *hole[1]]
        static = dict(g_s=2.0, edge=EDGE, rule=rule.key, n_tau=len(rule.tau), tail=True,
                      line=line.key, unit=unit, exchange=-1.0)

        def run(a):
            return density_stage(local_ops(), [*map(jax.numpy.asarray, a), np.eye(n)[None] + 0j],
                                 **static)

        def value(a):
            return float(np.real(np.sum(np.asarray(run(a)["value"]))))
        res, d = run(operands), _directions(operands)
        at = np.cumsum([0, 4, 4, len(rule.tau), n_line, 1, 8, 8])
        d[at[1]] = 0.0 * d[at[1]]                                   # the regular part follows it
        for k in range(at[5], at[7]):
            # The trial of the external states is fixed to first order, not exactly.
            d[k] = 0.0 * d[k]
        found = (_pairing(res["pull"], d[:4])
                 + _pairing(res["main"][len(rule.tau):], d[at[1]:at[2]])
                 + _pairing(res["main"][:len(rule.tau)], d[at[2]:at[3]])
                 + _pairing(res["line"], d[at[3]:at[4]]))
        assert found == pytest.approx(_slope(value, operands, d), rel=2e-3)
        # The external moments.  With states of one sign the trial is their own, and the value
        # stationary in it.
        for k in (*range(at[5] + 4, at[6]), *range(at[6] + 4, at[7])):
            operands[k] = 0.0 * operands[k]
        res, d = run(operands), _directions(operands)
        for k in range(at[5]):
            d[k] = 0.0 * d[k]
        found = (_pairing(res["ext_pull"], d[at[5]:at[5] + 4])
                 + _pairing(res["ext_main"][n_line:], d[at[6]:at[6] + 4]))
        assert found == pytest.approx(_slope(value, operands, d), rel=2e-3)


# ---------------------------------------------------------------------------
# Atoms, excitons, k points
# ---------------------------------------------------------------------------

def _trigonal():
    """Two atoms of a hexagonal cell on the threefold axis, mirrored onto each other by C2."""
    turn = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]])
    flip = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    ops = [np.linalg.matrix_power(turn, k) @ f for f in (np.eye(3, dtype=int), flip) for k in range(3)]
    return NS(ntran=6, sym_matrices=np.stack([np.rint(np.linalg.inv(r)) for r in ops]),
              translations=np.zeros((6, 3)), atom_crys=np.array([[0, 0, 0.2], [0, 0, -0.2]]),
              atom_types=np.array([14, 14]),
              avec=np.array([[1, 0, 0], [-0.5, np.sqrt(0.75), 0], [0, 0, 1.6]]))


def test_forces_are_averaged_over_the_space_group():
    from gw.rpa_forces import symmetrize
    wfn = _trigonal()
    out = symmetrize(np.array([[0.3, -0.2, 0.5], [0.1, 0.4, -0.1]]), wfn)
    np.testing.assert_allclose(out, [[0, 0, 0.3], [0, 0, -0.3]], atol=1e-12)
    np.testing.assert_allclose(symmetrize(out, wfn), out, atol=1e-12)
    wfn.atom_types = np.array([14, 6])                              # C2 now maps Si onto C
    with pytest.raises(ValueError, match="GATE rpa_forces_symmetry"):
        symmetrize(out, wfn)


def test_an_exciton_as_electrons_minus_holes():
    from gw.forces import exciton_density
    rng = np.random.default_rng(2)
    a = rng.normal(size=(3, 2, 4)) + 1j * rng.normal(size=(3, 2, 4))
    p = exciton_density(a, n_occ=5)
    assert p.shape == (3, 7, 7) and np.allclose(p, np.conj(np.swapaxes(p, 1, 2)))
    trace = np.trace(p, axis1=1, axis2=2)
    np.testing.assert_allclose(trace, 0.0, atol=1e-14)
    assert np.trace(p[:, 5:, 5:], axis1=1, axis2=2).sum() == pytest.approx(1.0)
    assert not p[:, 0].any() and np.linalg.eigvalsh(p[:, 5:, 5:]).min() > -1e-14
    # One transition fills the band above and empties the one below.
    one = np.zeros((1, 2, 4))
    one[0, 1, 0] = 1.0
    np.testing.assert_allclose(np.diag(exciton_density(one, 5)[0]).real, [0, -1, 0, 0, 0, 0, 1])


def test_deep_states_with_little_weight_do_not_widen_the_window():
    from gw.sigma_density import _reach_of
    energy = np.array([[-0.6, -0.02, 0.0, 0.1, 0.13], [-0.5, -0.3, -0.05, 0.12, 0.4]])
    weight = np.array([[1e-3, 0.0, 1.0, 1.0, 0.0], [0.0, 1e-3, 0.0, 0.3, 1e-3]])
    assert _reach_of(energy, weight, 0.1) == pytest.approx(0.02)    # the state at 0.12
    weight[1, 1] = 0.2
    assert _reach_of(energy, weight, 0.1) == pytest.approx(0.3)


def test_a_density_needs_every_q_or_time_reversal():
    from gw.rpa_rows import grid_place
    from gw.sigma_density import _refuse_partners
    k = np.stack(np.meshgrid(np.arange(3) / 3, [0.0], [0.0], indexing="ij"), -1).reshape(-1, 3)
    spheres = NS(k_crys=k, kgrid=(3, 1, 1), place=grid_place(k, (3, 1, 1)))
    even = np.zeros((3, 2, 2), complex)
    even[1], even[2] = [[0.2, 0.1j], [-0.1j, 0.0]], [[0.2, -0.1j], [0.1j, 0.0]]
    odd = even.copy()
    odd[2] = 0.0
    half = NS(q_weight=np.array([1, 2]) / 3.0, n_q=2, wfn=NS(ntran=1))
    whole = NS(q_weight=np.full(3, 1.0 / 3.0), n_q=3, wfn=NS(ntran=1))
    _refuse_partners(even, half, spheres)
    _refuse_partners(odd, whole, spheres)
    for density, prep in ((odd, half), (even, NS(q_weight=half.q_weight, n_q=2, wfn=NS(ntran=2)))):
        with pytest.raises(ValueError, match="GATE sigma_density_symmetry"):
            _refuse_partners(density, prep, spheres)


# ---------------------------------------------------------------------------
# Deck keys
# ---------------------------------------------------------------------------

def _config(tmp_path, extra=""):
    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nwfn_file = WFN.h5\nnumber_bands = 30\nnval = 4\n"
                    f"ncond = 4\ncompute_mode = tangential\n{extra}")
    return LorraxConfig.from_input_file(
        str(deck), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None)


def test_deck_keys(tmp_path):
    from gw.forces import forces_enabled
    assert not forces_enabled(_config(tmp_path))
    with_tail = "w_band_tail = true\n"
    assert not forces_enabled(_config(tmp_path, with_tail))
    for keys in ("rpa_forces = true\n", "gw_density_file = p.h5\n"):
        config = _config(tmp_path, with_tail + keys)
        assert forces_enabled(config)
        with pytest.raises(ValueError, match="GATE forces_need_band_tail"):
            _config(tmp_path, keys)
    assert _config(tmp_path).forces.density_states == "moving"
    for keys in ("gw_density_state = 0\n", "force_frequencies = 4\n", "gw_density_states = still\n"):
        with pytest.raises(ValueError, match="GATE forces_values"):
            _config(tmp_path, with_tail + "rpa_forces = true\n" + keys)


def test_the_force_file_names_its_parts(tmp_path):
    from common.units import BOHR_TO_ANG, RYD_TO_EV
    from gw.forces import write_forces
    a, b = np.arange(6.0).reshape(2, 3), np.full((2, 3), -0.5)
    path = tmp_path / "f.dat"
    write_forces(path, NS(atom_types=np.array([5, 7])), {"sum": a + b, "one": a, "two": b}, ("title",))
    text = path.read_text().splitlines()
    assert text[0] == "# title" and all(name in text[1] for name in ("sum", "one", "two"))
    table = np.loadtxt(path)
    np.testing.assert_array_equal(table[:, :2], [[1, 5], [2, 7]])
    np.testing.assert_allclose(table[:, 2:5], table[:, 5:8] + table[:, 8:11], atol=2e-6)
    np.testing.assert_allclose(table[:, 5:8], a * RYD_TO_EV / BOHR_TO_ANG, atol=1e-6)


@pytest.mark.parametrize("core", [False, True])
def test_the_xc_potential_and_its_kernel(core):
    """``linear_potential`` is the derivative of ``xc_potential``, and symmetric."""
    pytest.importorskip("jax_xc")
    from gw.rpa_relaxation import Kernel, linear_potential, xc_potential
    from psp.dft_operators import build_G_cart
    with jax.enable_x64(True):
        jnp, n = jax.numpy, 8
        cell = 2.0 * np.pi / 7.0 * np.eye(3)
        g = np.asarray(build_G_cart(n, n, n, cell))
        x = 2.0 * np.pi * np.stack(np.meshgrid(*[np.arange(n) / n] * 3, indexing="ij"))
        smooth = [0.05 * (1.0 + 0.4 * np.cos(x[i] + 0.3 * i)) for i in range(3)]
        n_core = 0.3 * smooth[2] if core else 0.0 * smooth[2]
        kernel = Kernel(*map(jnp.asarray, (
            smooth[0] + n_core, n_core, np.fft.fftn(n_core), g, cell @ cell.T, np.eye(3))))
        a, b = 1e-2 * smooth[1], 1e-2 * np.cos(x[0] - x[1]) * smooth[2]
        first = np.asarray(linear_potential(jnp.asarray(a), kernel, blat=1.0, slab=False, only="xc"))
        h = 1e-3
        up, down = (np.asarray(xc_potential(kernel.density + s * h * a, kernel)) for s in (1, -1))
        np.testing.assert_allclose(first, (up - down) / (2 * h), atol=1e-6 * np.abs(first).max())
        other = linear_potential(jnp.asarray(b), kernel, blat=1.0, slab=False, only="xc")
        assert np.sum(first * b) == pytest.approx(float(np.sum(np.asarray(other) * a)), rel=1e-6)


@pytest.mark.parametrize("mixed", [False, True])
def test_moving_states_turn_a_matrix_into_a_slope(mixed):
    """``sum P_mn <n|A|m>`` in the eigenstates of ``H + x D`` changes by ``sum T_mn <n|D|m>``."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from gw.band_tail_algebra import _herm_program
    from gw.sigma_follow import _rotation_program
    rng, n, n_occ = np.random.default_rng(5), 6, 3
    filled = np.arange(n) < n_occ

    def hermitian():
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        return 0.5 * (a + a.conj().T)
    e = 0.8 * np.arange(n) + 0.1 * rng.normal(size=n) + 1.0 * ~filled   # apart, for the differences
    d, a, p = hermitian(), hermitian(), hermitian()
    p = p * (filled[:, None] == filled[None]) if mixed else np.diag(np.diag(p))

    def value(x):
        _, u = np.linalg.eigh(np.diag(e) + x * d)
        u = u * np.exp(-1j * np.angle(np.diag(u)))                  # the states without a turning phase
        return float(np.real(np.trace(p @ u.conj().T @ a @ u)))
    with jax.enable_x64(True):
        mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
        face = NamedSharding(mesh, PartitionSpec(None, "x", "y"))
        g = a @ p                                                   # <m|Q_n>
        t, lost = _rotation_program(mesh)(
            _herm_program(mesh)(jax.device_put(1j * g[None], face)), e[None], filled, np.zeros((1, n)))
        t = np.asarray(t)[0]
    assert float(lost) == 0.0 and np.allclose(t, t.conj().T)
    assert not t[filled][:, ~filled].any()                          # those go to the occupied response
    source = g[~filled][:, filled] - g[filled][:, ~filled].conj().T
    pairs = d[~filled][:, filled] / (e[filled][None] - e[~filled][:, None])
    slope = np.real(np.sum(t * d.T)) + 2.0 * np.real(np.sum(pairs.conj() * source))
    wide, narrow = ((value(h) - value(-h)) / (2.0 * h) for h in (1e-3, 5e-4))
    assert slope == pytest.approx((4.0 * narrow - wide) / 3.0, rel=1e-8)
