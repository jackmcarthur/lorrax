"""CPU checks for the directional Gauss–Newton correction to the face descent."""
import numpy as np
import pytest

from centroid import refine_descent as rd


def test_reduced_normal_has_factor_two_and_spd_complement():
    # H=I, two orthonormal directions in R³. The unmeasured component stays unchanged.
    Q = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    g = np.array([1.0, -2.0, 0.25])
    normal = np.array([[1.0, 0.1], [0.1, 0.4]])

    def proposal(matrix):
        return rd._subspace_direction(-g, g, (Q, matrix), None, None, None, 0, 0)

    d = proposal(normal)
    expected = np.linalg.solve(4 * normal + np.eye(2), -(2 * normal + 2 * np.eye(2)) @ Q @ g)
    np.testing.assert_allclose(Q @ d, expected, atol=1e-14)
    np.testing.assert_allclose((np.eye(3) - Q.T @ Q) @ (d + g), 0, atol=1e-14)
    np.testing.assert_array_equal(proposal(-normal), -g)
    for scale, factor in ((1e-20, 2.0), (1e12, 0.5)):
        np.testing.assert_allclose(Q @ proposal(scale * normal), -factor * Q @ g, atol=1e-11)


def test_small_objective_first_step_and_one_call_zoom():
    start = np.array([[4, 4, 4]])
    args = (start, (16,) * 3, np.eye(3, dtype=int)[None], np.zeros((1, 3)), 8 * np.eye(3))
    calls = []

    def objective(rows, lattice):
        delta = (rows / lattice - start / 16) * 8
        calls.append(delta[0, 0])
        delta[0, 0] -= 1 / 32
        return 1e-8 * np.sum(delta ** 2), 16e-8 * delta

    def unused(*_):
        pytest.fail("A terminal trial does not need curvature")

    result = rd.refine_points_face(
        objective, *args, fine_lattice=(2**18,) * 3, max_iters=1, stop=(4, 0.01),
        curvature_objective=unused, accept_cap=True)
    # The tiny unscaled gradient would snap to the starting row. Match L-BFGS-B's unit
    # step and recover the quadratic minimum with a single interpolated evaluation.
    assert calls == [0.0, 1.0, 1 / 32]
    assert result.value == 0.0 and result.n_evals == 3


def test_snapped_orbits_and_cartesian_unit_directions():
    # Rotation permutes the three lattice axes. Last site has a one-dimensional stabilizer subspace.
    R = np.eye(3, dtype=int)[[1, 2, 0]]
    ops = np.stack((np.eye(3, dtype=int), R, R @ R))
    cell = np.full((3, 3), 0.3) + 4 * np.eye(3)
    start = np.array([[2, 5, 10], [5, 10, 2], [10, 2, 5], [6, 6, 6]])
    target = np.array([[4, 6, 9], [6, 9, 4], [9, 4, 6], [8, 8, 8]]) / 16
    weights = np.arange(1, 13).reshape(4, 3)
    ranks, steps, evaluations = [], [], []

    def objective(rows, lat):
        evaluations.append(rows)
        r = rows / lat - target
        return np.sum(weights * r ** 2), 2.0 * weights * r

    def measure(rows, lat, directions):
        assert directions.shape == (3, 4, 3)
        for a in (directions, rows[None] / lat):
            np.testing.assert_allclose(a[:, 1], a[:, 0] @ R.T, atol=1e-14)
            np.testing.assert_allclose(a[:, 2], a[:, 1] @ R.T, atol=1e-14)
            np.testing.assert_allclose(a[:, 3], a[:, 3] @ R.T, atol=1e-14)
        cart = (directions @ cell).reshape(3, -1)
        rank = np.linalg.matrix_rank(cart)
        ranks.append(rank)
        np.testing.assert_allclose(cart @ cart.T, np.diag(np.arange(3) < rank), atol=1e-13)
        jac = (directions * np.sqrt(weights)).reshape(3, -1)
        return *objective(rows, lat), jac @ jac.T

    result = rd.refine_points_face(
        objective, start, (16,) * 3, ops, np.zeros((3, 3)), cell,
        fine_lattice=(2**19,) * 3, max_iters=25, stop=(4, 0.001), accept_cap=True,
        curvature_objective=measure, on_iter=lambda i, hist, cap: steps.append((i, hist[-1])))
    assert max(ranks) == 3
    assert result.n_evals == len(evaluations)
    assert steps == list(enumerate(result.history))
    assert np.all(np.diff(result.history) < 0)
    assert result.value == objective(result.rows, result.lattice)[0]
    np.testing.assert_allclose(result.rows / result.lattice, target, atol=2e-5)


@pytest.mark.parametrize("phase_curvature", [False, True])
def test_phase_restart_and_rejected_trial(phase_curvature):
    args = (np.array([[1, 4, 8]]), (16,) * 3, np.eye(3, dtype=int)[None], np.zeros((1, 3)), 5 * np.eye(3))
    switched, evals, accepted = [], [], []

    def objective(rows, lat):
        evals.append("b" if switched else "a")
        diff = rows / lat - (0.3 if switched else 0.25)
        return np.sum(diff ** 2), 2.0 * diff

    def measure(rows, lat, directions):
        value, grad = objective(rows, lat)
        if evals.count("b") == 2:
            raise rd.TrialStepRejected("ill-conditioned trial")
        J = directions[:, 0]
        return value, grad, J @ J.T

    result = rd.refine_points_face(
        objective, *args, fine_lattice=(2**18,) * 3, max_iters=12, stop=(4, 0.01),
        curvature_objective=measure, phase_a_objective=objective,
        phase_a_curvature_objective=measure if phase_curvature else None,
        on_phase_switch=lambda: switched.append(True), met=lambda rows: accepted.append(rows) or True)
    assert switched == [True] and "a" in evals and evals.count("b") >= 3
    assert result.n_evals == len(evals)
    assert result.stop == "tolerance" and result.value < result.value_start
    assert len(accepted) == 1
    np.testing.assert_array_equal(result.rows, accepted[0])


def test_nonfinite_normal_and_fixed_site():
    def objective(rows, lat):
        return 1.0, np.ones_like(rows, dtype=float)

    def broken(rows, lat, directions):
        return *objective(rows, lat), np.full((3, 3), np.nan)

    def solve(ops):
        return rd.refine_points_face(
            objective, np.zeros((1, 3), dtype=int), (8,) * 3, ops, np.zeros((len(ops), 3)), np.eye(3),
            fine_lattice=(2**12,) * 3, max_iters=8, stop=(3, 0.01), curvature_objective=broken)

    ident = np.eye(3, dtype=int)
    with pytest.raises(ValueError, match="GATE refine_curvature"):
        solve([ident])
    assert solve([ident, -ident]).stop == "no free coordinate"


def test_site_metric_respects_orbits_and_secant_scaling():
    # Two symmetry-related images share two coordinates, a distinct site has one.
    I = np.eye(3)
    op = np.array([I, I[[1, 2, 0]], I])
    basis = np.array([np.diag([0.1, 0.2, 0]), np.diag([0.1, 0, 0])])
    ids = np.array([0, 0, 1])
    active = np.any(basis != 0.0, axis=1)
    metric = np.array([I, [[6, 1, 2], [1, 2, 1], [2, 1, 4]], np.diag([1e-20, 10, 100])])
    apply = rd._block_inverse(metric, ids, op, basis, active)
    P = np.stack([apply(e) for e in I])
    np.testing.assert_allclose(P, P.T, atol=1e-14)
    assert np.min(np.linalg.eigvalsh(P)) > 0
    np.testing.assert_allclose(P[2], I[2], atol=1e-14)    # unresolved coordinate stays neutral
    pull = basis[0].T @ (metric[0] + op[1].T @ metric[1] @ op[1]) @ basis[0]
    _, U = np.linalg.eigh(pull[:2, :2])
    M = U.T @ P[:2, :2] @ U
    assert M[0, 0] > M[1, 1] and abs(M[0, 1]) < 1e-14
    assert rd._block_inverse(metric * 0, ids, op, basis, active) is None

    s, y = np.array([0.1, 0.2, 0.3]), np.array([1.0, -0.2, 0.6])
    g = np.array([0.8, 0.7, -0.3])
    sy = s @ y
    L = I - np.outer(s, y) / sy
    H = L @ (P * sy / (y @ P @ y)) @ L.T + np.outer(s, s) / sy
    d = rd._lbfgs_dir_np(g, s[None], y[None], [1 / sy], 1, 1, apply)
    np.testing.assert_allclose(d, -H @ g, atol=1e-14)


def test_block_callback_is_used_only_on_phase_b_start():
    args = (np.array([[1, 5, 7]]), (16,) * 3, np.eye(3, dtype=int)[None], np.zeros((1, 3)), 5 * np.eye(3))
    calls = []

    def objective(rows, lat):
        calls.append("trial")
        diff = rows / lat - 0.25
        return np.sum(diff ** 2), 2 * diff

    def phase_a(rows, lat):
        calls.append("a")
        diff = rows / lat - 0.5
        return np.sum(diff ** 2), 2 * diff

    def first(rows, lat):
        value, grad = objective(rows, lat)
        calls[-1] = "block"
        return value, grad, np.diag([1.0, 0.02, 0.5])[None]

    def solve(**kwargs):
        return rd.refine_points_face(
            objective, *args, fine_lattice=(2**18,) * 3, max_iters=20, stop=(3, 0.01),
            phase_a_objective=phase_a, on_phase_switch=lambda: calls.append("switch"), **kwargs)

    with pytest.raises(ValueError, match="exactly one"):
        solve(curvature_objective=first, block_objective=first)
    default = solve()
    assert default.value < default.value_start and "block" not in calls
    calls.clear()
    result = solve(block_objective=first)
    assert calls.count("block") == 1 and calls[calls.index("switch") + 1] == "block"
    assert calls[0] == "a" and calls[-1] == "trial"
    assert result.n_evals == len(calls) - 1
    np.testing.assert_allclose(result.rows / result.lattice, 0.25, atol=1e-5)
    with pytest.raises(ValueError, match="GATE refine_block_metric"):
        solve(block_objective=lambda r, l: (*objective(r, l), np.eye(3)))
