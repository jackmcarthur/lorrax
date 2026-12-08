"""The face step of the Coulomb refinement (``centroid.refine_face``) against the kernel of ``refine_objective``.

The face step computes the same objective ``J = (J_v + J_x) / 2`` and gradient as
``refine_objective.value_and_grad`` with every point-by-point matrix sharded over the 2-D device mesh: the pair
Gram is built tile by tile, whole matrices go to their q owners for one Cholesky and two solves, and the gradient
comes from low-rank contractions.  On the synthetic crystal of ``tests/test_centroid_coulomb_refine.py`` (8 k,
7 bands, C4v; its helpers are the referee's) this file checks:

(a) value, ``J_v``, ``J_x`` (1e-11) and gradient (1e-10) equal the kernel's, on one device and on emulated 2 x 2
    and 3 x 1 meshes (the last pads the k, the q and the point axes), with the orbitals from the plane-wave sum
    and from interpolation grids of 16 points per axis;
(b) the Gram stack rebuilt per q (the route taken when the tiles of every k do not fit a card) is the stack
    built once;
(c) the refusals of the step fire by name.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))


def _reference():
    import test_centroid_coulomb_refine as t
    from centroid.refine_objective import value_and_grad
    probe_miller, xi = t.complete_probes()
    problem = t._problem(t.brute_couplings(xi, probe_miller))
    rows = t._general_rows()
    ref = value_and_grad(problem, rows, t.FINE, mesh=t._mesh((1, 1)), use_nufft_psi=False, ibz=False)
    return t, problem, rows, ref


def test_face_step_is_the_kernels_objective():
    from centroid import refine_face
    from centroid.refine_face import value_and_grad_face
    t, problem, rows, ref = _reference()
    for shape in ((1, 1), (2, 2), (3, 1)):
        mesh = t._mesh(shape)
        for orbitals in ("direct", (8, 2.0)):
            got = value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=orbitals)
            np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11,
                                       err_msg=f"mesh {shape}, orbitals {orbitals}")
            assert got.grad.shape == rows.shape
            assert np.linalg.norm(got.grad - ref.grad) < 1e-10 * np.linalg.norm(ref.grad), (shape, orbitals)
        assert refine_face._STATE["last_route"] == ("owners", False)
        refine_face.release()


def test_gram_rebuilt_per_q_is_the_gram_built_once():
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid import refine_face as rf
    t, problem, rows, _ = _reference()
    mesh = t._mesh((2, 2))
    n = len(rows)
    tab = rf._q_tables(problem, mesh, n)
    src = rf._orbital_source(problem, mesh, "direct")
    u = jax.device_put(rows / np.asarray(t.FINE, dtype=np.float64), NamedSharding(mesh, P()))
    x, _ = rf._orbitals_at(src, u, n, mesh, "direct", 64 << 20)
    args = (x, tab["kq"], tab["idx_x"], tab["idx_y"])
    kept = np.asarray(rf._gram_program(mesh, problem.left, problem.right, n, problem.ridge_rel, False)(*args))
    again = np.asarray(rf._gram_program(mesh, problem.left, problem.right, n, problem.ridge_rel, True)(*args))
    assert kept.shape == (len(problem.kq), tab["n_pad"], tab["n_pad"])
    np.testing.assert_allclose(again, kept, rtol=1e-12, atol=1e-12 * np.abs(kept).max())
    np.testing.assert_allclose(kept, np.conj(np.swapaxes(kept, 1, 2)), atol=1e-12 * np.abs(kept).max())
    rf.release()


def test_face_refusals_fire_by_name(monkeypatch):
    from centroid import refine_face as rf
    t, problem, rows, _ = _reference()
    mesh = t._mesh((1, 1))
    with pytest.raises(ValueError, match="face route must be auto, owners or mesh"):
        rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, route="rows")
    assert rf.factor_route(20, 8, mesh) == "owners" and rf.factor_route(20, 8, mesh, "mesh") == "mesh"
    monkeypatch.setattr(rf, "_rank_hbm_budget_bytes", lambda mesh: 1 << 10)          # a card of one kibibyte
    with pytest.raises(ValueError, match="GATE refine_face_route"):
        rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh)
    rf.release()
    monkeypatch.setattr(rf, "device_matrix_fits", lambda *a, **k: True)
    with pytest.raises(ValueError, match="GATE refine_face_grids"):
        rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=(8, 2.0))
    rf.release()
