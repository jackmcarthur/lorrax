"""The face step of the Coulomb refinement (``centroid.refine_face``) against the kernel of ``refine_objective``.

The face step computes the same objective ``J = (J_v + J_x) / 2`` and gradient as
``refine_objective.value_and_grad`` with every point-by-point matrix sharded over the 2-D device mesh: the pair
Gram is built tile by tile, whole matrices go to their q owners for one Cholesky and two solves, and the gradient
comes from low-rank contractions.  On the synthetic crystal of ``tests/unit/test_unit_centroid_refine.py`` (8 k,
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


import numpy as np
import pytest



def _reference():
    from tests.unit import test_unit_centroid_refine as t
    from centroid.refine_objective import value_and_grad
    probe_miller, xi = t.complete_probes()
    problem = t._problem(t.brute_couplings(xi, probe_miller))
    rows = t._general_rows()
    ref = value_and_grad(problem, rows, t.FINE, mesh=t._mesh((1, 1)), use_ub=False, use_kconv=False, ibz=False)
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
    with pytest.raises(ValueError, match="GATE refine_face_route"):        # a card of one kibibyte
        rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, budget=1 << 10)
    rf.release()
    monkeypatch.setattr(rf, "device_matrix_fits", lambda *a, **k: True)
    with pytest.raises(ValueError, match="GATE refine_face_grids"):        # the grids against the same card
        rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=(8, 2.0), budget=1 << 10)
    rf.release()


def test_value_guard_bounds_both_parts(monkeypatch):
    """``GATE refine_face_value``: both parts finite, ``J_v`` in [0, 1], ``J_x`` not negative and at most ``J_v``
    times (all pairs' weight / occupied pairs' weight), since the occupied pairs' residual is part of the whole.
    ``J_x`` above 1 is not refused by itself."""
    from centroid import refine_face as rf
    t, problem, rows, ref = _reference()
    mesh = t._mesh((1, 1))
    tab = rf._q_tables(problem, mesh, len(rows))
    nv, nx = tab["norm_v"], tab["norm_x"]
    assert 0.0 < nx < nv
    assert 0.0 <= ref.j_v <= 1.0 and 0.0 <= ref.j_x <= ref.j_v * nv / nx    # the kernel's values obey them
    rf.check_values(ref.j_v, ref.j_x, nv, nx, "owners")
    rf.check_values(0.2, 1.4, 10.0, 1.0, "owners")                         # J_x above 1, inside its bound of 2
    rf.check_values(0.0, 0.0, nv, nx, "owners")
    rf.check_values(0.3, 0.0, nv, 0.0, "owners")                           # no occupied right band: J_x is 0
    bad = ((0.2, -1e-3), (0.2, float("nan")), (0.2, float("inf")), (0.2, 0.2 * nv / nx + 1e-3), (0.5, -8.5e64),
           (-1e-3, 0.0), (1.001, 0.5), (float("nan"), 0.1), (8.5e64, 0.1))
    for j_v, j_x in bad:
        with pytest.raises(ValueError, match="GATE refine_face_value"):
            rf.check_values(j_v, j_x, nv, nx, "mesh")
    # the step and the solve of the estimate both pass their values through it
    monkeypatch.setattr(rf, "_VALUE_SLACK", -2.0)                          # nothing passes
    with pytest.raises(ValueError, match="GATE refine_face_value: got J_v"):
        rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh)
    with pytest.raises(ValueError, match="GATE refine_face_value: got J_v"):
        rf.exchange_sums_face(problem, problem, rows, t.FINE, mesh=mesh)
    rf.release()


def test_memory_decisions_read_the_card_every_process_agreed_on(monkeypatch):
    """The Gram tiles kept or rebuilt per q and the gate of the route follow the card the caller passes (the
    stage's agreed limit, which the input file's ``memory_per_device_gb`` moves), never this process's own
    card; without one, the smallest card over the processes, agreed once per mesh."""
    import common.collectives as collectives
    from centroid import refine_face as rf
    t, problem, rows, ref = _reference()
    mesh = t._mesh((2, 2))

    def own_card(m):
        raise AssertionError("a memory decision read this process's own card")
    monkeypatch.setattr(rf, "_rank_hbm_budget_bytes", own_card)
    rf.release()
    # 20 points on the 2 x 2 mesh: tiles of 10 x 10, eight k and q.  Kept tiles and the stack: 41600 bytes
    # (rebuilt per q above 0.6 of the card); four whole matrices on an owner: 25600 (the gate at half a card)
    for card, streamed in ((80e9, False), (60000.0, True)):
        got = rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, budget=card)
        assert rf._STATE["last_route"] == ("owners", streamed), card
        np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
        assert np.linalg.norm(got.grad - ref.grad) < 1e-10 * np.linalg.norm(ref.grad)
    with pytest.raises(ValueError, match="GATE refine_face_route"):
        rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, budget=40000.0)
    assert rf.device_matrix_fits(20, 51200.0) and not rf.device_matrix_fits(20, 51199.0)
    rf.release()
    # no card passed: this process's budget and the others', the smallest, asked once per mesh
    monkeypatch.setattr(rf, "_rank_hbm_budget_bytes", lambda m: 80e9)
    asked = []

    def two_processes(x, **kw):
        asked.append(float(np.asarray(x)[0]))
        return np.stack([np.asarray(x), np.array([77e9])])
    monkeypatch.setattr(collectives, "all_gather_processes", two_processes)
    monkeypatch.setattr(rf, "_CARD", {})
    assert rf.card_bytes(mesh) == 77e9 and rf.card_bytes(mesh) == 77e9 and asked == [80e9]
    assert rf.card_bytes(mesh, 40e9) == 40e9 and asked == [80e9]            # a limit given is used as it is


def _same_score(got_caps, ref_caps, n_q):
    from centroid.refine_stage import exchange_score
    near = np.arange(ref_caps.shape[1]) >= 2                               # any fixed choice of "near" bands
    a = exchange_score(got_caps, near, q_weight_sum=float(n_q))
    b = exchange_score(ref_caps, near, q_weight_sum=float(n_q))
    for name in ("near_rms", "near_max", "near_kmean", "all_rms", "near_resid", "near_sx"):
        assert abs(a[name] - b[name]) <= 1e-9 * abs(b[name]) + 1e-12, name
    assert a["near_bands"] == b["near_bands"]
    np.testing.assert_allclose(a["signed"], b["signed"], rtol=1e-9, atol=1e-9 * np.abs(b["signed"]).max())


def _occupied_pairs(problem, t):
    """The exact pairs of ``problem`` the estimate is made for: its left window against its occupied right bands."""
    no = t.N_OCC - t.RIGHT[0]
    return problem._replace(right=(t.RIGHT[0], t.N_OCC), couplings=np.ascontiguousarray(problem.couplings[..., :no]))


def test_exchange_sums_of_the_face_step_are_the_kernels():
    from centroid import refine_face
    from centroid.refine_face import exchange_sums_face
    from centroid.refine_objective import value_and_grad
    t, problem, rows, ref = _reference()
    s = t._system()
    tiny = 1e-12 * ref.band_caps[..., 0].max()
    assert ref.band_caps.shape == (len(s.kpts), t.LEFT[1] - t.LEFT[0], 3)
    # the exact pairs as a second problem on the same probes: left window x occupied right bands ...
    exact = _occupied_pairs(problem, t)
    # ... behind the reader of the descent, or behind their own
    own = exact._replace(read_psi_G=lambda k: s.psi[int(k)].copy())
    # one q per star with multiplicities on a closed set: q weights other than one, a padded q on four devices
    probe_miller, xi = t.complete_probes()
    reps, mult = t._stars()
    star = t._problem(t.brute_couplings(xi[reps], probe_miller, reps), reps, mult)
    star_exact = _occupied_pairs(star, t)
    closed, _ = t._orbits([tuple(int(x) * (t.FINE[0] // t.BOX[0]) + d for x, d in zip(rep, (0, 0, 7)))
                           for rep in t.REPS_BOX], t.FINE)
    star_ref = value_and_grad(star, closed, t.FINE, mesh=t._mesh((1, 1)), use_ub=False, use_kconv=False, ibz=False)
    for shape in ((1, 1), (2, 2), (3, 1)):
        mesh = t._mesh(shape)
        for orbitals in ("direct", (8, 2.0)):
            for ex in (exact, own):
                got = exchange_sums_face(problem, ex, rows, t.FINE, mesh=mesh, orbitals=orbitals)
                assert got.band_caps.shape == ref.band_caps.shape and got.grad is None
                np.testing.assert_allclose(got.band_caps, ref.band_caps, rtol=1e-10, atol=tiny,
                                           err_msg=f"mesh {shape}, orbitals {orbitals}")
                np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
                _same_score(got.band_caps, ref.band_caps, len(problem.kq))
            refine_face.release()
        got = exchange_sums_face(star, star_exact, closed, t.FINE, mesh=mesh)
        np.testing.assert_allclose(got.band_caps, star_ref.band_caps, rtol=1e-10, atol=tiny)
        assert abs(got.value - star_ref.value) < 1e-11 * star_ref.value
        # no occupied right band: zeros, as the kernel
        none = exchange_sums_face(problem, exact._replace(n_occ=t.RIGHT[0]), rows, t.FINE, mesh=mesh)
        assert none.band_caps.shape == ref.band_caps.shape and not np.any(none.band_caps)
        refine_face.release()
    # the columns are the kernel's: col0 - 2 col2 + col1 summed over k and the left bands is the numerator of J_x
    t0, t1, t2 = (ref.band_caps[..., i] for i in range(3))
    np.testing.assert_allclose(np.sum(t0 - 2 * t2 + t1) / np.sum(t0), ref.j_x, rtol=1e-8)
    with pytest.raises(ValueError, match="the exact pairs must use the q and k of the problem"):
        exchange_sums_face(problem, star_exact, rows, t.FINE, mesh=t._mesh((1, 1)))
    with pytest.raises(ValueError, match="the exact pairs must carry the probes of the problem"):
        exchange_sums_face(problem, exact._replace(couplings=exact.couplings[:, :3]), rows, t.FINE,
                           mesh=t._mesh((1, 1)))


def test_estimate_with_validation_probes_against_the_dense_referee():
    """The estimate as the stage makes it: the points were chosen on one set of probes (here: any points), the
    fit is judged on ANOTHER set, for the left bands near the gap only.  Reference: the dense referee of
    ``test_unit_centroid_refine`` (``band_referee``: the projector ``Pi`` of the points by dense linear algebra
    and ``V = sum_p c_p c_p^dag`` of the validation couplings; columns ``V_jj``, ``(Pi V Pi)_jj``, ``Re (Pi V)_jj``
    summed over the occupied right bands), whose column 1 minus column 0 is the exchange error of the fit."""
    from centroid import refine_face
    from centroid.refine_face import exchange_sums_face, value_and_grad_face
    from centroid.refine_objective import RefineProblem, value_and_grad
    from centroid.refine_stage import exchange_score
    t, problem, rows, _ = _reference()                                      # problem: the descent's couplings
    s = t._system()
    lat = np.asarray(t.FINE, dtype=np.float64)
    probe_miller, _ = t.complete_probes()
    rng = np.random.default_rng(23)
    xi_val = rng.standard_normal((8, 8, len(probe_miller))) + 1j * rng.standard_normal((8, 8, len(probe_miller)))
    c_val = t.brute_couplings(xi_val, probe_miller)                        # 8 validation probes per q
    validation = problem._replace(couplings=c_val)
    # the bands judged: the upper three of the six left bands, as rows of their own band axis followed by the
    # occupied right bands (the layout the stage carries)
    near = np.array([3, 4, 5])
    bands = np.concatenate([t.LEFT[0] + near, np.arange(t.RIGHT[0], t.N_OCC)])
    exact = RefineProblem(read_psi_G=lambda k: s.psi[int(k)][bands], miller=s.miller, live=s.live, kpts=s.kpts,
                          kq=problem.kq, couplings=np.ascontiguousarray(c_val[:, :, :, near, :t.N_OCC - t.RIGHT[0]]),
                          q_weight=problem.q_weight, left=(0, 3), right=(3, 3 + t.N_OCC - t.RIGHT[0]),
                          n_occ=3 + t.N_OCC - t.RIGHT[0], ridge_rel=t.RIDGE)
    dense = t.band_referee(rows / lat, couplings=c_val)[:, near]           # (n_k, 3 bands, 3 columns)
    kernel = value_and_grad(validation, rows, t.FINE, mesh=t._mesh((1, 1)), use_ub=False, use_kconv=False, ibz=False)
    np.testing.assert_allclose(kernel.band_caps[:, near], dense, rtol=1e-9, atol=1e-12 * dense[..., 0].max())
    np.testing.assert_allclose(kernel.value, t.referee(rows / lat, couplings=c_val)[0], rtol=1e-9)
    in_sample = value_and_grad_face(problem, rows, t.FINE, mesh=t._mesh((1, 1)))
    for shape in ((1, 1), (2, 2), (3, 1)):
        for orbitals in ("direct", (8, 2.0)):
            got = exchange_sums_face(validation, exact, rows, t.FINE, mesh=t._mesh(shape), orbitals=orbitals)
            assert got.band_caps.shape == (len(s.kpts), 3, 3)
            np.testing.assert_allclose(got.band_caps, dense, rtol=1e-9, atol=1e-12 * dense[..., 0].max(),
                                       err_msg=f"mesh {shape}, orbitals {orbitals}")
            # J of the same fit on the validation probes, not the J the descent sees
            np.testing.assert_allclose([got.value, got.j_v, got.j_x], [kernel.value, kernel.j_v, kernel.j_x],
                                       rtol=1e-10)
            assert abs(got.value - in_sample.value) > 1e-3 * in_sample.value
            want = exchange_score(dense, None, q_weight_sum=8.0)
            mine = exchange_score(got.band_caps, None, q_weight_sum=8.0)
            assert abs(mine["near_rms"] - want["near_rms"]) < 1e-9 * want["near_rms"] and mine["near_bands"] == 3
            # the error itself: fitted minus exact exchange of every (k, band), from the dense columns
            np.testing.assert_allclose(mine["signed"], 1e3 * 13.605693122994 / 8.0 * (dense[..., 1] - dense[..., 0]),
                                       rtol=1e-8, atol=1e-8 * np.abs(want["signed"]).max())
        refine_face.release()


def test_a_plain_evaluation_never_reads_the_exact_bands():
    """An evaluation of the descent reads the bands of the descent and nothing else; the estimate reads the exact
    bands when it is asked, and nothing of them stays on a device after it."""
    from centroid import refine_face as rf
    t, problem, rows, ref = _reference()
    s = t._system()
    mesh = t._mesh((2, 2))
    asked, allowed = [], [False]

    def exact_reader(k):
        if not allowed[0]:
            raise AssertionError("an evaluation of the descent read the exact bands")
        asked.append(int(k))
        return s.psi[int(k)]
    exact = _occupied_pairs(problem, t)._replace(read_psi_G=exact_reader)
    for orbitals in ("direct", (8, 2.0)):
        for _ in range(2):
            out = rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=orbitals)
            assert out.band_caps is None and abs(out.value - ref.value) < 1e-11 * ref.value
        allowed[0] = True
        got = rf.exchange_sums_face(problem, exact, rows, t.FINE, mesh=mesh, orbitals=orbitals)
        allowed[0] = False
        assert sorted(asked) == list(range(len(s.kpts)))                    # every k once per estimate
        asked.clear()
        np.testing.assert_allclose(got.band_caps, ref.band_caps, rtol=1e-10, atol=1e-12 * ref.band_caps.max())
        # what the step keeps on the devices: the orbital source and the q tables of the descent's bands
        assert [src["reader"] for src in rf._STATE["sources"].values()] == [problem.read_psi_G]
        assert set(rf._STATE) <= {"sources", "q_tables", "last_route"}
        out = rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=orbitals)   # and again without them
        assert abs(out.value - ref.value) < 1e-11 * ref.value
        rf.release()
    import inspect
    assert "exact" not in inspect.signature(rf.value_and_grad_face).parameters


def test_bounded_transients_change_nothing(monkeypatch):
    """The exchange sums in tiles of left bands, the exact bands summed in chunks of points, and the grids of a k
    built in channel chunks (the routes taken when one piece would not fit) give the numbers of the single piece."""
    from centroid import es_nufft, refine_face as rf
    from centroid.refine_objective import _g_bounds_from_miller
    t, problem, rows, _ = _reference()
    s = t._system()
    exact = _occupied_pairs(problem, t)
    mesh = t._mesh((2, 2))

    def both():
        plain = rf.value_and_grad_face(problem, rows, t.FINE, mesh=mesh, orbitals=(8, 2.0))
        return plain, rf.exchange_sums_face(problem, exact, rows, t.FINE, mesh=mesh, orbitals=(8, 2.0))

    def forget():
        rf.release()
        for key in [k for k in rf._PROGRAMS if k[0] in ("caps", "x_values")]:
            del rf._PROGRAMS[key]
    whole, whole_sums = both()
    forget()
    n_probe, n_left, n_g = problem.couplings.shape[1], t.LEFT[1] - t.LEFT[0], s.live.shape[1]
    monkeypatch.setattr(rf, "_CAPS_TILE_BYTES", 4 * n_probe * 1 * len(rows) * 16)    # 4 left bands per tile
    assert n_left == 6                                                               # two tiles, two zero bands
    monkeypatch.setattr(rf, "_EXACT_PHASE_BYTES", 48 * n_g * 7)                      # 7 points per chunk
    assert len(rows) == 20                                                           # three chunks, one zero point
    grid = es_nufft.oversampled_grid(_g_bounds_from_miller(s.miller, s.live), w=8, sigma=2.0)
    monkeypatch.setattr(rf, "_GRID_BUILD_BYTES", 3 * int(np.prod(grid)) * 16)        # 3 of the 7 channels per build
    built = []
    real = es_nufft.prepare_sparse
    monkeypatch.setattr(es_nufft, "prepare_sparse", lambda c, *a, **k: (built.append(c.shape[0]), real(c, *a, **k))[1])
    tiled, tiled_sums = both()
    assert built == [3, 3, 1] * 8                                 # 8 k (no padding k on 4 devices), one reader
    assert ("x_values", mesh, 7) in rf._PROGRAMS
    np.testing.assert_allclose(tiled_sums.band_caps, whole_sums.band_caps, rtol=1e-12,
                               atol=1e-13 * whole_sums.band_caps.max())
    np.testing.assert_allclose([tiled.value, tiled.j_v, tiled.j_x], [whole.value, whole.j_v, whole.j_x], rtol=1e-13)
    np.testing.assert_allclose(tiled.grad, whole.grad, rtol=1e-11, atol=1e-13 * np.abs(whole.grad).max())
    forget()


def test_two_spinor_components_and_arbitrary_couplings():
    """The crystal above has one spin component.  Here: two components, random bands on its plane waves and
    random couplings (the estimator is defined for any couplings), so every spin sum of the face step, of its
    gradient and of the exchange sums is exercised against the kernel."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face
    from centroid.refine_face import exchange_sums_face, value_and_grad_face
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
    ref = value_and_grad(problem, rows, t.FINE, mesh=t._mesh((1, 1)), use_ub=False, use_kconv=False, ibz=False)
    assert 0.0 < ref.j_v < 1.0 and ref.band_caps.shape == (n_k, 4, 3)
    tiny = 1e-12 * ref.band_caps[..., 0].max()
    for shape in ((1, 1), (2, 2)):
        for orbitals in ("direct", (8, 2.0)):
            got = value_and_grad_face(problem, rows, t.FINE, mesh=t._mesh(shape), orbitals=orbitals)
            np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-10)
            assert np.linalg.norm(got.grad - ref.grad) < 1e-9 * np.linalg.norm(ref.grad), (shape, orbitals)
            sums = exchange_sums_face(problem, exact, rows, t.FINE, mesh=t._mesh(shape), orbitals=orbitals)
            np.testing.assert_allclose(sums.band_caps, ref.band_caps, rtol=1e-9, atol=tiny)
            assert abs(sums.value - ref.value) < 1e-10 * ref.value
        refine_face.release()
