"""Four-device FACE curvature, compared to an independent dense refit at each displacement."""

import numpy as np
import pytest


def _case():
    """Small complex spinor problem with uneven q weights and padded k, q and point axes."""
    from centroid.refine_objective import RefineProblem

    rng = np.random.default_rng(7439)

    def sample(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    nk, nb, ns = 3, 6, 2
    kpts = np.zeros((nk, 3))
    kpts[:, 0] = np.arange(nk) / nk
    kq = np.add.outer(np.arange(nk), np.arange(nk)).astype(np.int32) % nk
    g = np.indices((3, 3, 3), dtype=np.int32).reshape(3, -1).T - 1
    miller = np.stack([g] * nk)
    psi = np.stack([np.linalg.qr(sample(ns * len(g), nb))[0].T.reshape(nb, ns, -1)
                    for _ in range(nk)])
    problem = RefineProblem(
        read_psi_G=lambda k: psi[int(k)], miller=miller, live=np.ones(miller.shape[:2], bool),
        kpts=kpts, kq=kq, couplings=sample(nk, 3, nk, 4, nb), q_weight=np.array([1., 2., 3.]),
        left=(1, 5), right=(0, nb), n_occ=2, ridge_rel=0.017,
    )
    lattice = (483840, 483840, 483840)
    rows = rng.integers(0, lattice[0], (11, 3), dtype=np.int64)
    directions = rng.standard_normal((3, *rows.shape))
    directions /= np.linalg.norm(directions, axis=(1, 2), keepdims=True)
    return problem, rows, lattice, directions


def _dense_residual(problem, points):
    """Recompute orbitals, fit and weighted residual from scratch, without FACE kernels."""
    x = np.stack([problem.read_psi_G(k) @ np.exp(2j * np.pi * (g + kpt) @ points.T)
                  for k, (g, kpt) in enumerate(zip(problem.miller, problem.kpts))])
    xl = x[:, slice(*problem.left)]
    xr = x[:, slice(*problem.right)]
    occ = np.arange(*problem.right) < problem.n_occ
    w = problem.q_weight
    power = np.abs(problem.couplings) ** 2
    nv = w @ power.sum(axis=(1, 2, 3, 4))
    nx = w @ power[..., occ].sum(axis=(1, 2, 3, 4))
    residual = []
    for kq, weight, couplings in zip(problem.kq, w, problem.couplings):
        y = np.einsum("kmsu,knsu->kmnu", xl, xr[kq].conj()).reshape(-1, len(points))
        c = couplings.reshape(len(couplings), -1).T
        gram = y.conj().T @ y
        lam = problem.ridge_rel * np.trace(gram).real / len(points)
        a = np.linalg.solve(gram + lam * np.eye(len(points)), y.conj().T @ c)
        r = (c - y @ a).T.reshape(couplings.shape)
        weighted = r * np.sqrt(0.5 * weight * (1 / nv + occ / nx))
        residual.extend([weighted.ravel(), np.sqrt(0.5 * weight * lam / nv) * a.ravel()])
    z = np.concatenate(residual)
    return np.concatenate([z.real, z.imag])


@pytest.mark.parametrize("route,orbitals,trs", [
    pytest.param("owners", "direct", False, id="owners-direct"),
    pytest.param("owners", (6, 1.5), False, id="owners-nufft"),
    pytest.param("mesh", "direct", False, id="mesh-direct"),
    pytest.param("mesh", (6, 1.5), False, id="mesh-nufft"),
    pytest.param("mesh", (6, 1.5), True, id="mesh-nufft-trs"),
])
def test_face_curvature_routes(mesh_2x2, monkeypatch, route, orbitals, trs):
    """Check normalization, implicit solves, complex directional terms and both q layouts."""
    from centroid import refine_face as face

    if trs:
        from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture
        problem, _, _, rows, lattice, _ = _build_trs_3x3x1_fixture(ns=2, n_pts=13)
        directions = np.random.default_rng(321).standard_normal((3, *rows.shape))
        directions /= np.linalg.norm(directions, axis=(1, 2), keepdims=True)
        monkeypatch.setattr(face, "FACE_REAL_TRIM_Q", True)
    else:
        problem, rows, lattice, directions = _case()
    u = rows / np.array(lattice)
    f = _dense_residual(problem, u)
    h = 2e-6
    jac = np.stack([(_dense_residual(problem, u + h * v) - _dense_residual(problem, u - h * v))
                    / (2 * h) for v in directions])
    expected = jac @ jac.T
    if route == "mesh":
        monkeypatch.setattr(face, "FACE_MESH_SOLVER", "cholesky")
        monkeypatch.setattr(face, "MESH_SOLVER", "native2d_chol")
    options = dict(mesh=mesh_2x2, orbitals=orbitals, route=route)
    try:
        baseline = face.value_and_grad_face(problem, rows, lattice, **options)
        face.release()
        value, normal = face.value_and_grad_face_with_curvature(problem, rows, lattice, directions, **options)
        assert face._STATE["last_route"][0] == route
        if route == "mesh":
            assert face._STATE["last_mesh"]["algo"] == "cholesky"
            assert face._STATE["last_mesh"]["real_trim_q"] == int(trs)
        np.testing.assert_allclose([value.value, value.j_v, value.j_x],
                                   [baseline.value, baseline.j_v, baseline.j_x], rtol=2e-11)
        np.testing.assert_allclose(value.grad, baseline.grad, atol=1e-10, rtol=1e-9)
        assert normal.shape == expected.shape
        np.testing.assert_allclose(normal, normal.T, rtol=1e-11, atol=1e-12)
        # The NUFFT interpolation has its own derivative error relative to a direct Fourier sum.
        tol = 2e-8 if orbitals == "direct" else 3e-7
        np.testing.assert_allclose(value.value, f @ f, rtol=tol)
        np.testing.assert_allclose(np.einsum("dij,ij->d", directions, value.grad), 2 * jac @ f,
                                   rtol=tol, atol=tol * np.linalg.norm(2 * jac @ f))
        np.testing.assert_allclose(normal, expected, rtol=tol, atol=tol * np.linalg.norm(expected))
    finally:
        face.release()


def test_block_mesh_matches_q_owners(mesh_2x2, monkeypatch):
    """Each point receives each physical q exactly once, even with padded ranks and an uneven q split."""
    from centroid import refine_face as face

    problem, rows, lattice, _ = _case()
    monkeypatch.setattr(face, "FACE_MESH_SOLVER", "cholesky")
    monkeypatch.setattr(face, "MESH_SOLVER", "native2d_chol")
    settings = dict(mesh=mesh_2x2, orbitals=(6, 1.5))
    try:
        ref = face.value_and_grad_face(problem, rows, lattice, route="owners", **settings)
        blocks = []
        for route in ("owners", "mesh"):
            face.release()
            out, metric = face.value_and_grad_face_with_blocks(problem, rows, lattice, route=route, **settings)
            np.testing.assert_allclose(out.value, ref.value, rtol=1e-11)
            np.testing.assert_allclose(out.grad, ref.grad, atol=1e-10, rtol=1e-9)
            assert metric.shape == (len(rows), 3, 3)
            assert np.linalg.eigvalsh(metric).min() > 0.0
            blocks.append(metric)
        np.testing.assert_allclose(*blocks, rtol=1e-10, atol=1e-10)
    finally:
        face.release()
