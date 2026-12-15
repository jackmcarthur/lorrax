"""Forward derivative of face sampling against plane waves and the existing adjoint."""
import numpy as np
import pytest


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("orbitals,stream", [("direct", False), ((6, 1.5), False), ((6, 1.5), True)])
def test_face_orbital_jvp(monkeypatch, sharded, orbitals, stream):
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from centroid import refine_face as face
    from centroid.refine_tangent import tangent_orbitals
    from tests.unit.test_unit_centroid_refine import _mesh
    from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture

    if stream:
        pytest.importorskip("fcntl", reason="The host-spill owner imports the POSIX file utilities.")
    mesh = _mesh((2, 2))
    prob, _, full, rows, lattice, _ = _build_trs_3x3x1_fixture(ns=2 if sharded else 1, n_pts=13)
    if not sharded and not stream:
        prob = full
    monkeypatch.setattr(face, "FACE_U_GRID_STREAM", stream)
    monkeypatch.setattr(face, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(face, "_EXACT_PHASE_BYTES", 2048)
    n, chunk, card = len(rows), 32 << 10, 8 << 30
    rng = np.random.default_rng(23)
    du = rng.standard_normal((2, n, 3))
    pts = rows / lattice
    u = device_put_process_local(pts, NamedSharding(mesh, P()))
    n_pad = face._padded_extent(n, mesh, for_mesh=sharded)
    face.release()
    try:
        src = face._orbital_source(prob, mesh, orbitals, card)
        assert ("u_grid_spill" in src) == stream
        weights = (face._nufft_prepare_weights_program(mesh, src["u_grid_shape"], *orbitals, need_grad=True)(u)
                   if stream else None)
        x, stored = face._orbitals_eval(src, u, n, n_pad, mesh, orbitals, chunk, point_sharded=sharded,
                                       nufft_weights=weights)
        dx = tangent_orbitals(prob, rows, lattice, mesh, orbitals, chunk, "mesh" if sharded else "owners",
                              card, du, context=(src, u, n_pad, sharded) if stream else None,
                              nufft_weights=weights)
        if weights is not None:
            assert all(not buf.is_deleted() for buf in weights)
        assert dx.shape == (len(du),) + x.shape
        spec = P(None, None, None, None, tuple(mesh.axis_names)) if sharded else P()
        assert dx.sharding.is_equivalent_to(NamedSharding(mesh, spec), dx.ndim)
        got = np.asarray(dx)
        np.testing.assert_array_equal(got[..., n:], 0.0)

        # Independent full-BZ sum, including the nonzero k phase and TRS partner spinors.
        for k, kv in enumerate(prob.kpts):
            gk = prob.miller[k] + kv
            ph = np.exp(2j * np.pi * (gk @ pts.T)) * prob.live[k, :, None]
            dph = (2j * np.pi) * ph[None] * np.einsum("ga,dna->dgn", gk, du)
            ref = np.einsum("bsg,dgn->dbsn", prob.read_psi_G(k), dph)
            tol = 2e-13 if orbitals == "direct" else 2e-7
            np.testing.assert_allclose(got[:, k, ..., :n], ref, atol=tol, rtol=tol)

        # Face cotangents follow Re(sum g dX), with no conjugation of g.
        g = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
        gx = device_put_process_local(g, x.sharding)
        pull = face._orbitals_pull(src, u, gx, stored, n, mesh, orbitals, chunk, point_sharded=sharded,
                                   nufft_weights=weights)
        lhs = np.real(np.sum(g[None] * got, axis=(1, 2, 3, 4)))
        np.testing.assert_allclose(lhs, np.einsum("dnr,nr->d", du, pull), atol=2e-10, rtol=2e-12)
    finally:
        face.release()


def test_face_tangent_rejects_wrong_point_axis():
    from centroid.refine_tangent import tangent_orbitals

    with pytest.raises(ValueError, match="face directions"):
        tangent_orbitals(None, np.zeros((7, 3)), None, None, "direct", 1024, "owners", None, np.zeros((2, 6, 3)))
