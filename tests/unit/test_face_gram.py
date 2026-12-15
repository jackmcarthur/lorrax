"""Owner Gram parity for tiled scalar projectors and the original streaming path."""
import numpy as np
import pytest


@pytest.mark.parametrize("grid,trs", [((2, 2), True), ((1, 4), False), ((4, 1), True), ((1, 1), False)])
def test_owner_gram_against_explicit_pairs(grid, trs, monkeypatch):
    """Force mirrored or rectangular edge tiles and change the q order without changing shape."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid import face_gram as fg
    from centroid import refine_face as rf
    from common.collectives import device_put_process_local
    from tests.conftest import get_session_mesh
    from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture

    mesh = get_session_mesh(*grid)
    problem, _, _, rows, lattice, _ = _build_trs_3x3x1_fixture(n_pts=71, trim_paired=False)
    n = len(rows)
    # Explicit Bloch sums, including generic complex Γ orbitals.
    x = np.stack([problem.read_psi_G(k) @ np.exp(2j * np.pi * (g + kp) @ (rows / lattice).T)
                  for k, (g, kp) in enumerate(zip(problem.miller, problem.kpts))])
    if trs:
        keep, parent, flip = rf._extract_trs_k_meta(problem.read_psi_G, len(x))
        x = x[keep][parent]
        x[flip] = x[flip].conj()
    else:
        keep, parent, flip = list(range(len(x))), None, None
        x[2] *= 1.3
    src = dict(k_indices=keep, trs_parent_h=parent, trs_is_conj_h=flip)
    left, right = problem.left, problem.right if trs else problem.left
    n_pad = rf._padded_extent(n, mesh)
    idx = np.arange(n_pad, dtype=np.int32)

    def put(a, spec=P()):
        return device_put_process_local(np.ascontiguousarray(a) if np.ndim(a) else np.asarray(a),
                                        NamedSharding(mesh, spec))

    def no_fallback(*args, **kwargs):
        pytest.fail("The tiled branch must run")

    monkeypatch.setattr(rf, "_gram_program", no_fallback)
    monkeypatch.setattr(fg, "_MAX_TILE_BYTES", 96 << 10)
    t = dict(n_pad=n_pad, idx_x=put(idx, P("x")), idx_y=put(idx, P("y")))
    x_d = put(x)
    for kq, ridge in ((problem.kq, 1e-9), (problem.kq[::-1], 1e-3)):
        t.update(kq_h=kq, kq=put(kq))
        face = fg.gram_owner(mesh, left, right, n, x_d, t, src, put(ridge), room=1e9, stream=False)
        # A singleton mesh direction can be canonicalized to None by JAX.
        assert face.sharding.is_equivalent_to(NamedSharding(mesh, P(None, "x", "y")), 3)
        expected = np.stack([np.eye(n_pad, dtype=complex)] * len(kq))
        for q, partners in enumerate(kq):
            y = np.einsum("kmsi,knsi->kmni", x[:, slice(*left)], x[partners][:, slice(*right)].conj())
            y = y.reshape(-1, n)
            g = y.conj().T @ y
            expected[q, :n, :n] = g + (ridge * g.trace().real / n) * np.eye(n)
        np.testing.assert_allclose(np.asarray(face), expected, rtol=1e-12, atol=1e-11)


def test_owner_gram_guards(mesh_2x2, monkeypatch):
    """Preserve the original stream decision and bound static graph size and scratch."""
    from centroid import face_gram as fg
    from centroid import refine_face as rf

    monkeypatch.setattr(rf, "_gram_program", lambda *a, stream: lambda *b: stream)
    for nk, ns, nq, room, stream in ((9, 2, 5, 1e9, False), (9, 1, 5, 1e9, True),
                                     (9, 1, 5, 100, False), (16, 1, 16, 1e9, False)):
        t = dict(n_pad=100, kq_h=np.zeros((nq, nk), np.int32), kq=None, idx_x=None, idx_y=None)
        x = np.zeros((nk, 4, ns, 100), dtype=complex)
        assert fg.gram_owner(mesh_2x2, (0, 2), (2, 4), 100, x, t, dict(k_indices=list(range(nk))),
                             None, room=room, stream=stream) is stream
    for n in (7800, 13500, 15600):
        si, sj = fg._tile_plan(n // 2, n // 2, 5, 5, 192, 32e9)
        assert si == sj and 0 < si < n // 2
        assert 16 * (24 * si * sj + 4 * 5 * 192 * si) <= fg._MAX_TILE_BYTES


def test_nine_owner_gram_builds_both_triangles_locally(monkeypatch):
    """Use JAX_NUM_CPU_DEVICES=9 to exercise the three-node tile schedule."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid import face_gram as fg, refine_face as rf
    from common.collectives import device_put_process_local
    from tests.conftest import get_session_mesh
    from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture

    mesh = get_session_mesh(3, 3)
    n = 71
    problem, *_ = _build_trs_3x3x1_fixture(n_pts=n)
    keep, parent, flip = rf._extract_trs_k_meta(problem.read_psi_G, 9)
    src = dict(k_indices=keep, trs_parent_h=parent, trs_is_conj_h=flip)
    rng = np.random.default_rng(17)
    shape = (len(keep), 192, 1, n)
    x = (rng.normal(size=shape) + 1j * rng.normal(size=shape))[parent]
    x[flip] = x[flip].conj()

    def put(a, spec=P()):
        return device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))

    idx = np.arange(rf._padded_extent(n, mesh), dtype=np.int32)
    t = dict(n_pad=len(idx), idx_x=put(idx, P("x")), idx_y=put(idx, P("y")),
             kq=put(problem.kq), kq_h=problem.kq)
    args = mesh, (0, 48), (48, 192), n
    values, ridge = put(x), put(1.e-9)
    expected = rf._gram_program(*args)(values, t["kq"], t["idx_x"], t["idx_y"], ridge)
    monkeypatch.setattr(fg, "_MAX_TILE_BYTES", 600 << 10)
    monkeypatch.setattr(fg, "to_transpose_partner", lambda *a: pytest.fail("Unexpected transpose exchange"))
    monkeypatch.setattr(rf, "_gram_program", lambda *a, **kw: pytest.fail("Unexpected fallback"))
    actual = fg.gram_owner(*args, values, t, src, ridge, room=1e9, stream=False)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-12, atol=1e-10)


def test_owner_gram_opt_in(mesh_2x2, monkeypatch):
    """Both continuation phases keep the original objective and analytic gradient."""
    from centroid import face_gram as fg
    from centroid import refine_face as rf
    from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture

    problem, _, _, rows, lattice, _ = _build_trs_3x3x1_fixture(n_pts=53)
    kwargs = dict(mesh=mesh_2x2, orbitals=(6, 1.5), route="owners")
    monkeypatch.setattr(fg, "_MAX_TILE_BYTES", 96 << 10)
    try:
        for p in (rf.build_phase_a_problem(problem, mesh=mesh_2x2)[0], problem):
            with monkeypatch.context() as guard:
                guard.setattr(fg, "gram_owner", lambda *a, **kw: pytest.fail("Unexpected opt-in"))
                ref = rf.value_and_grad_face(p, rows, lattice, **kwargs)
            with monkeypatch.context() as guard:
                guard.setattr(rf, "_gram_program", lambda *a, **kw: pytest.fail("Unexpected fallback"))
                got = rf.value_and_grad_face(p, rows, lattice, reuse_gram=True, **kwargs)
            np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
            np.testing.assert_allclose(got.grad, ref.grad, rtol=1e-9, atol=1e-10)
    finally:
        rf.release()
