"""Test the Gamma split with all sketch channels on four local devices."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("n,close", [(128, False), (127, True)])
def test_split_owner_matches_complex_reference(n, close, mesh_2x2, monkeypatch):
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid import face_split as gs, refine_face as rf, face_gram
    from common.collectives import device_put_process_local
    from distrib_la import batch_layout
    from tests.conftest import get_session_mesh

    mesh = mesh_2x2

    def put(a, spec=P()):
        return device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))

    k = np.indices((3, 3)).reshape(2, -1).T
    trans = (k[:, None, :] + k[None, :, :]) % 3
    parent = [0, 1, 3, 4, 5]
    kq = ((3 * trans[:, :, 0] + trans[:, :, 1])[parent]).astype(np.int32)
    mirror = np.array([0, 2, 1, 6, 8, 7, 3, 5, 4])
    src = {
        "k_indices": parent,
        "trs_parent_h": np.array([0, 1, 1, 2, 3, 4, 2, 4, 3]),
        "trs_is_conj_h": np.array([0, 0, 1, 0, 0, 0, 1, 1, 1], bool),
    }
    n_pad = rf._padded_extent(n, mesh)
    idx = np.arange(n_pad, dtype=np.int32)
    t = dict(
        kq=put(kq),
        n_pad=n_pad,
        kq_h=kq,
        idx_x=put(idx, P("x")),
        idx_y=put(idx, P("y")),
    )
    left, right = (0, 48), (48, 192)
    key = (mesh, left, right, 96, n)
    ridge = put(np.float64(1.0e-9))
    rng = np.random.default_rng(150)

    def z(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    x = z((9, 192, 1, n))
    x[0] = x[0].real
    for i in parent[1:]:
        x[mirror[i]] = x[i].conj()
    if close:
        x[..., 1] = x[..., 0] + 1.0e-4 * x[..., 1]
    x = put(x)
    gf = face_gram.gram_owner(mesh, left, right, n, x, t, src, ridge, room=31.6e9, stream=False)
    # Compare independently against the original Gram and complex owner route.
    ref = rf._gram_program(mesh, left, right, n, stream=False)(x, t["kq"], t["idx_x"], t["idx_y"], ridge)
    np.testing.assert_allclose(np.asarray(gf), np.asarray(ref), rtol=1.e-12, atol=1.e-10)
    gb = batch_layout(ref, mesh)
    weights = np.array([1.0, 2.0, 2.0, 2.0, 2.0])
    seq = [kq, z((5, 4, 9, 48, 144)), weights * 1.0e-6, weights * 2.0e-6, np.ones(5)]
    args = [batch_layout(put(a), mesh) for a in seq] + [ridge]
    a, b = rf._q_program(*key)(x, gb, *args)
    problem = SimpleNamespace(left=left, right=right, n_occ=96, couplings=seq[1])
    t.update(kq_b=args[0], c_b=args[1], wv_b=args[2], wx_b=args[3])

    def trial(g, card=31.6e9, layout=mesh):
        return gs.try_split(problem, layout, x, g, t, ridge, card, n)

    assert trial(gf, 1.e6) is None
    assert trial(gf, layout=get_session_mesh(1, 4)) is None
    assert trial(gf, layout=get_session_mesh(1, 1)) is None
    with monkeypatch.context() as guard:
        guard.setattr(rf, "FACE_REAL_TRIM_Q", False)
        assert trial(gf) is None
    # A single bad tile must force the same decision on all four ranks.
    assert trial(gf.at[0, n - 1, n - 2].add(1.e-3j)) is None
    assert trial(gf.at[0, 0, 0].set(np.inf)) is None
    # A finite, real but non-positive input must not return an invalid split trial.
    assert trial(gf.at[0, 0, 0].set(-1.0)) is None
    c, d = trial(gf)
    ds = np.linalg.norm(np.asarray(a) - np.asarray(c)) / np.linalg.norm(np.asarray(a))
    dg = np.linalg.norm(np.asarray(b) - np.asarray(d)) / np.linalg.norm(np.asarray(b))
    assert ds < (1.0e-7 if close else 1.0e-11)
    assert dg < (1.0e-5 if close else 1.0e-11)
    rf.release()


def test_split_budget_uses_padded_owner_working_set():
    """Force both planner decisions without allocating full-size matrices."""
    from centroid.face_split import _split_fits

    def fits(n, card):
        face = SimpleNamespace(shape=(5, n, n), nbytes=5 * 16 * n**2)
        x = SimpleNamespace(nbytes=9 * 192 * n * 16)
        c_b = SimpleNamespace(nbytes=8 * 4 * 9 * 48 * 144 * 16)
        return _split_fits(face, x, c_b, card)

    assert fits(7800, 31.6e9)
    assert not fits(7800, 12e9)
    assert not fits(15600, 31.6e9)
    assert not fits(7800, np.nan)
