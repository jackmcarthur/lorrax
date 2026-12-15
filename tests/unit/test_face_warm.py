"""Checks of the NumPy balanced warm-up and reduced-orbit setup."""
import builtins
import numpy as np
import pytest

from centroid import refine_descent as rd


def test_balanced_no_scipy_and_continuous_first_steps(monkeypatch):
    original = builtins.__import__

    def guard(name, *args, **kw):
        if name.startswith("scipy.optimize"):
            pytest.fail("balanced warm-up attempted to load SciPy")
        return original(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", guard)
    phases = [[], []]

    def objective(rows, lattice):
        x = rows / lattice * 64
        phases[0].append(x.copy())
        delta = x - [[29.4, 16.0, 16.0]]
        return 1e-7 * np.sum(delta ** 2), 1e-7 * 128 * delta

    def polish(rows, lattice):
        phases[1].append(rows.copy())
        delta = rows / lattice - 0.3
        return np.sum(delta ** 2), 2 * delta

    res = rd.refine_points_face(
        polish, np.array([[1, 1, 1]]), (4,) * 3, np.eye(3, dtype=int)[None], np.zeros((1, 3)),
        np.eye(3) * 64, fine_lattice=(2**18,) * 3, max_iters=16, stop=(3, 0.03),
        phase_a_objective=objective, phase_a_max_iters=2, accept_cap=True)
    np.testing.assert_allclose(np.array(phases[0])[:3, 0, 0], [16., 17., 21.])
    np.testing.assert_allclose(phases[0][-1], phases[1][0] / res.lattice * 64)
    assert res.n_evals == sum(map(len, phases))
    assert np.all(np.diff(res.history) < 0)
    assert res.value == polish(res.rows, res.lattice)[0]


@pytest.mark.parametrize("mixed", [False, True])
def test_basis_and_pinv_on_repeated_and_mixed_orbits(mixed):
    start = np.array([[1, 2, 3], [7, 2, 3], [4, 6, 5], [0, 7, 4]])
    cell = np.array([[5., 0., 0.], [0., 6., -1.], [0., 0., 4.]])
    ops = np.eye(3, dtype=int)[None]
    if mixed:
        ops = np.concatenate([ops, np.diag([-1, 1, 1])[None]])
    args = start, (8,) * 3, ops, np.zeros((len(ops), 3)), cell, (8,) * 3, True
    result = rd._orbit_setup(*args)
    basis, pinv, active, sizes = result[-4:]
    from symmetry_maps import lattice_orbit_structure
    proj = lattice_orbit_structure(*args[:4])[3]
    ref = np.concatenate([rd.reduced_basis(p[None], cell) for p in proj])
    np.testing.assert_array_equal(basis, ref / np.sqrt(sizes[:, None, None]))
    np.testing.assert_allclose(pinv, np.stack([np.linalg.pinv(b) for b in basis]), atol=1.e-14)
    np.testing.assert_allclose(pinv @ basis, np.eye(3) * active[:, None], atol=1.e-14)


def test_two_phase_honors_total_iteration_cap(monkeypatch):
    from types import SimpleNamespace
    limits = []

    def spend(objective, rows, lattice, *args, max_iters, **kwargs):
        limits.append(max_iters)
        return SimpleNamespace(rows=rows, lattice=lattice, value_start=1., value=0.5,
                               history=np.linspace(1., 0.5, max_iters + 1), n_evals=max_iters + 1, stop="cap")

    monkeypatch.setattr(rd, "_refine_points_host_single", spend)
    rd.refine_points_face(object(), None, None, None, None, None, fine_lattice=None,
                          phase_a_objective=object(), max_iters=8, stop=(5, 0.03))
    assert limits == [2, 6]
