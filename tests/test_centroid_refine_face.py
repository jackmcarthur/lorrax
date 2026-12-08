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
(c) the refusals of the step fire by name;
(d) the per-band exchange sums ``RefineValue.band_caps`` of the face step, computed on the q owners for a second
    set of EXACT pairs with the fit coefficients the step already has, equal the kernel's (1e-10) when the
    descent's band axis is the original one, with the exact bands behind the same reader or behind their own,
    with unit q weights and with star multiplicities; ``refine_stage.exchange_score`` of both agrees.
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
            assert got.grad.shape == rows.shape and got.band_caps is None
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


def _same_score(got_caps, ref_caps, n_q):
    from centroid.refine_stage import exchange_score
    near = np.arange(ref_caps.shape[1]) >= 2                               # any fixed choice of "near" bands
    a = exchange_score(got_caps, near, q_weight_sum=float(n_q))
    b = exchange_score(ref_caps, near, q_weight_sum=float(n_q))
    for name in ("near_rms", "near_max", "near_kmean", "all_rms", "near_resid", "near_sx"):
        assert abs(a[name] - b[name]) <= 1e-9 * abs(b[name]) + 1e-12, name
    assert a["near_bands"] == b["near_bands"]
    np.testing.assert_allclose(a["signed"], b["signed"], rtol=1e-9, atol=1e-9 * np.abs(b["signed"]).max())


def test_band_caps_of_the_face_step_are_the_kernels():
    from centroid import refine_face
    from centroid.refine_face import value_and_grad_face
    from centroid.refine_objective import value_and_grad
    t, problem, rows, ref = _reference()
    s = t._system()
    no = t.N_OCC - t.RIGHT[0]
    tiny = 1e-12 * ref.band_caps[..., 0].max()
    assert ref.band_caps.shape == (len(s.kpts), t.LEFT[1] - t.LEFT[0], 3)
    # the exact pairs as a second problem on the same probes: left window x occupied right bands ...
    exact = problem._replace(right=(t.RIGHT[0], t.N_OCC),
                             couplings=np.ascontiguousarray(problem.couplings[..., :no]))
    # ... behind the reader of the descent, or behind their own (a second orbital source)
    own = exact._replace(read_psi_G=lambda k: s.psi[int(k)].copy())
    # one q per star with multiplicities on a closed set: q weights other than one, a padded q on four devices
    probe_miller, xi = t.complete_probes()
    reps, mult = t._stars()
    star = t._problem(t.brute_couplings(xi[reps], probe_miller, reps), reps, mult)
    star_exact = star._replace(right=(t.RIGHT[0], t.N_OCC),
                               couplings=np.ascontiguousarray(star.couplings[..., :no]))
    closed, _ = t._orbits([tuple(int(x) * (t.FINE[0] // t.BOX[0]) + d for x, d in zip(rep, (0, 0, 7)))
                           for rep in t.REPS_BOX], t.FINE)
    star_ref = value_and_grad(star, closed, t.FINE, mesh=t._mesh((1, 1)), use_nufft_psi=False, ibz=False)
    for shape in ((1, 1), (2, 2), (3, 1)):
        mesh = t._mesh(shape)
        for orbitals in ("direct", (8, 2.0)):
            for ex in (exact, own):
                got = value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=orbitals, exact=ex)
                assert got.band_caps.shape == ref.band_caps.shape
                np.testing.assert_allclose(got.band_caps, ref.band_caps, rtol=1e-10, atol=tiny,
                                           err_msg=f"mesh {shape}, orbitals {orbitals}")
                np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
                _same_score(got.band_caps, ref.band_caps, len(problem.kq))
            refine_face.release()
        got = value_and_grad_face(star, closed, t.FINE, mesh=mesh, exact=star_exact)
        np.testing.assert_allclose(got.band_caps, star_ref.band_caps, rtol=1e-10, atol=tiny)
        assert abs(got.value - star_ref.value) < 1e-11 * star_ref.value
        # no occupied right band: zeros, as the kernel
        none = value_and_grad_face(problem, rows, t.FINE, mesh=mesh, exact=exact._replace(n_occ=t.RIGHT[0]))
        assert none.band_caps.shape == ref.band_caps.shape and not np.any(none.band_caps)
        refine_face.release()
    # the columns are the kernel's: col0 - 2 col2 + col1 summed over k and the left bands is the numerator of J_x
    t0, t1, t2 = (ref.band_caps[..., i] for i in range(3))
    np.testing.assert_allclose(np.sum(t0 - 2 * t2 + t1) / np.sum(t0), ref.j_x, rtol=1e-8)
    with pytest.raises(ValueError, match="the exact pairs must use the q and k of the problem"):
        value_and_grad_face(problem, rows, t.FINE, mesh=t._mesh((1, 1)), exact=star_exact)


def test_bounded_transients_change_nothing(monkeypatch):
    """The exchange sums in tiles of left bands and the grids of a k built in channel chunks (the routes taken
    when one piece would not fit) give the numbers of the single piece."""
    from centroid import es_nufft, refine_face as rf
    from centroid.refine_objective import _g_bounds_from_miller
    t, problem, rows, _ = _reference()
    s = t._system()
    no = t.N_OCC - t.RIGHT[0]
    exact = problem._replace(right=(t.RIGHT[0], t.N_OCC),
                             couplings=np.ascontiguousarray(problem.couplings[..., :no]))
    mesh = t._mesh((2, 2))
    whole = rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=(8, 2.0), exact=exact)
    rf.release()
    for key in [k for k in rf._PROGRAMS if k[0] == "caps"]:
        del rf._PROGRAMS[key]
    n_probe, n_left = problem.couplings.shape[1], t.LEFT[1] - t.LEFT[0]
    monkeypatch.setattr(rf, "_CAPS_TILE_BYTES", 4 * n_probe * 1 * len(rows) * 16)    # 4 left bands per tile
    assert n_left == 6                                                               # two tiles, two zero bands
    grid = es_nufft.oversampled_grid(_g_bounds_from_miller(s.miller, s.live), w=8, sigma=2.0)
    monkeypatch.setattr(rf, "_GRID_BUILD_BYTES", 3 * int(np.prod(grid)) * 16)        # 3 of the 7 channels per build
    built = []
    real = es_nufft.prepare_sparse
    monkeypatch.setattr(es_nufft, "prepare_sparse", lambda c, *a, **k: (built.append(c.shape[0]), real(c, *a, **k))[1])
    tiled = rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=(8, 2.0), exact=exact)
    assert built == [3, 3, 1] * 8                                 # 8 k (no padding k on 4 devices), one reader
    np.testing.assert_allclose(tiled.band_caps, whole.band_caps, rtol=1e-12, atol=1e-13 * whole.band_caps.max())
    np.testing.assert_allclose([tiled.value, tiled.j_v, tiled.j_x], [whole.value, whole.j_v, whole.j_x], rtol=1e-13)
    np.testing.assert_allclose(tiled.grad, whole.grad, rtol=1e-11, atol=1e-13 * np.abs(whole.grad).max())
    rf.release()
    for key in [k for k in rf._PROGRAMS if k[0] == "caps"]:
        del rf._PROGRAMS[key]


def test_two_spinor_components_and_arbitrary_couplings():
    """The crystal above has one spin component.  Here: two components, random bands on its plane waves and
    random couplings (the estimator is defined for any couplings), so every spin sum of the face step, of its
    gradient and of the exchange sums is exercised against the kernel."""
    import test_centroid_coulomb_refine as t
    from centroid import refine_face
    from centroid.refine_face import value_and_grad_face
    from centroid.refine_objective import RefineProblem, value_and_grad
    s = t._system()
    rng = np.random.default_rng(17)
    n_k, n_g = s.live.shape
    n_b, n_s, n_p = 6, 2, 3
    psi = rng.standard_normal((n_k, n_b, n_s, n_g)) + 1j * rng.standard_normal((n_k, n_b, n_s, n_g))
    psi = np.where(s.live[:, None, None, :], psi, 0.0)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2, axis=(2, 3), keepdims=True))
    left, right, n_occ = (1, 5), (0, 6), 3
    c = rng.standard_normal((n_k, n_p, n_k, 4, 6)) + 1j * rng.standard_normal((n_k, n_p, n_k, 4, 6))
    problem = RefineProblem(read_psi_G=lambda k: psi[int(k)], miller=s.miller, live=s.live, kpts=s.kpts, kq=s.kq,
                            couplings=c, q_weight=np.ones(n_k), left=left, right=right, n_occ=n_occ,
                            ridge_rel=t.RIDGE)
    exact = problem._replace(right=(0, n_occ), couplings=np.ascontiguousarray(c[..., :n_occ]))
    rows = t._general_rows(n_points=14, seed=8)
    ref = value_and_grad(problem, rows, t.FINE, mesh=t._mesh((1, 1)), use_nufft_psi=False, ibz=False)
    assert 0.0 < ref.j_v < 1.0 and ref.band_caps.shape == (n_k, 4, 3)
    tiny = 1e-12 * ref.band_caps[..., 0].max()
    for shape in ((1, 1), (2, 2)):
        for orbitals in ("direct", (8, 2.0)):
            got = value_and_grad_face(problem, rows, t.FINE, mesh=t._mesh(shape), orbitals=orbitals, exact=exact)
            np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-10)
            assert np.linalg.norm(got.grad - ref.grad) < 1e-9 * np.linalg.norm(ref.grad), (shape, orbitals)
            np.testing.assert_allclose(got.band_caps, ref.band_caps, rtol=1e-9, atol=tiny)
        refine_face.release()
