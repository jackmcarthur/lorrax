"""The balanced owner path can retain orbital derivatives on the local grid slots."""
import numpy as np
import pytest


@pytest.mark.parametrize("spin,layout", [(1, (1, 1)), (1, (2, 2)), (2, (2, 2)), (2, (1, 4))])
def test_owner_jet_parity(monkeypatch, spin, layout):
    from tests.conftest import get_session_mesh
    mesh = get_session_mesh(*layout)
    from centroid import face_grid as fg, refine_face as rf
    from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture

    p, _, _, rows, lattice, _ = _build_trs_3x3x1_fixture(ns=spin, n_pts=53)
    kw = dict(mesh=mesh, orbitals=(6, 1.5), route="owners", reuse_gram=True, chunk_bytes=98304)
    called = []
    original = fg.pull

    def pull(*args):
        called.append(args[2].shape)
        return original(*args)

    monkeypatch.setattr(fg, "pull", pull)
    try:
        for prob in (p, rf.build_phase_a_problem(p, mesh=mesh)[0]):
            with monkeypatch.context() as guard:
                guard.setattr(fg, "sample", lambda *a: None)
                ref = rf.value_and_grad_face(prob, rows, lattice, **kw)
            n = len(called)
            got = rf.value_and_grad_face(prob, rows, lattice, **kw)
            assert len(called) == n + 1
            assert called[-1][1] == 3 and called[-1][-1] == len(rows)
            np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
            np.testing.assert_allclose(got.grad, ref.grad, rtol=1e-9, atol=1e-10)
    finally:
        rf.release()


def test_owner_jet_fallbacks():
    from tests.conftest import get_session_mesh
    mesh_2x2 = get_session_mesh(2, 2)
    from centroid import face_grid as fg

    u = np.zeros((51, 3))
    source = dict(u_grid=np.empty((4, 2, 2, 2, 2), np.complex128), nk=1, nb=8, ns=1)
    assert fg.sample(source, u, 2, mesh_2x2, "direct", 98304, 80e9) is None
    assert fg.sample(source, u, 2, mesh_2x2, (6, 1.5), 98304, 1024) is None
    # Enough for the local derivative slots alone, with insufficient room
    # for the replicated orbital table and its temporary padded gather.
    assert fg.sample(source, u, 2, mesh_2x2, (6, 1.5), 98304, 600_000) is None
    assert fg.sample(source, u, 2, mesh_2x2, (6, 1.5), 98304, float("nan")) is None
    source["u_grid_spill"] = True
    assert fg.sample(source, u, 2, mesh_2x2, (6, 1.5), 98304, 80e9) is None
