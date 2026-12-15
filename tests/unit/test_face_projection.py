"""Equivalence and admission checks for the four-card FACE probe layout."""
import numpy as np
import pytest


@pytest.fixture
def inputs():
    from tests.conftest import get_session_mesh
    from centroid import refine_probes as rp
    from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture

    mesh = get_session_mesh(2, 2)
    sk, ex, _, rows, lattice, _ = _build_trs_3x3x1_fixture(n_pts=15)
    np.testing.assert_array_equal(sk.kq, ex.kq)
    ex = ex._replace(kq=sk.kq)
    pm = np.indices((3, 3, 3)).reshape(3, -1).T.astype(np.int32) - 1
    v = np.ones((5, len(pm)))
    xi = rp.draw_probes(v, n_random=7, n_det=1, seed=71)
    both = np.concatenate([xi, rp.draw_probes(v, n_random=3, n_det=1, seed=72)], axis=1)
    args = sk, ex, sk.kpts[sk.kq[:, 0]], pm, both, xi
    return args, dict(mesh=mesh, fft_grid=(12, 12, 12), card_bytes=31.60e9), rows, lattice


def test_project_pair_matches_k_shards_and_exchange(inputs):
    from centroid import face_projection as fp, refine_face as rf, refine_probes as rp

    args, kw, rows, lattice = inputs
    sk, ex, qpts, pm, both, xi = args
    ref = (rp.project_probes(sk, qpts, pm, both, **kw), rp.project_probes(ex, qpts, pm, xi, **kw))
    got = fp.project_pair(*args, **kw)
    assert got is not None

    def caps(values):
        val, _ = rp.split_probe_couplings(values[0], 8, kw["mesh"])
        return rf.exchange_sums_face(sk._replace(couplings=val), ex._replace(couplings=np.asarray(values[1])),
                                     rows, lattice, mesh=kw["mesh"], route="owners", orbitals="direct").band_caps

    try:
        for a, b in zip(got, ref):
            np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(caps(got), caps(ref), atol=1e-10, rtol=1e-10)
    finally:
        rf.release()


def test_fallback_precedes_device_staging(inputs, monkeypatch):
    from centroid import face_projection as fp, refine_probes as rp
    from tests.conftest import get_session_mesh

    args, kw, _, _ = inputs
    sk, ex, qpts, pm, both, xi = args
    monkeypatch.setattr(fp, "device_put_process_local", lambda *a: pytest.fail("unexpected device staging"))
    assert fp.project_pair(*args, **dict(kw, mesh=get_session_mesh(1, 1))) is None
    assert fp.project_pair(*args, **dict(kw, card_bytes=1024)) is None
    assert fp.project_pair(sk, ex, qpts, pm, both[:, :-1], xi, **kw) is None
    assert fp.project_pair(sk, ex._replace(kq=sk.kq.copy()), qpts, pm, both, xi, **kw) is None
    with monkeypatch.context() as guard:
        guard.setattr(rp, "_SHARDED_STAGE_BYTES", both.nbytes - 1)
        assert fp.project_pair(*args, **kw) is None
    with monkeypatch.context() as guard:
        guard.setattr(fp, "all_gather_processes", lambda a: np.stack((a, np.zeros_like(a))))
        assert fp.project_pair(*args, **kw) is None
        guard.setattr(fp, "all_gather_processes", lambda a: np.stack((a, a ^ 255)))
        with pytest.raises(ValueError, match="inconsistent band or FFT layouts"):
            fp.project_pair(*args, **kw)
    monkeypatch.delattr(ex.read_psi_G, "trs_k_indices")
    assert fp.project_pair(*args, **kw) is None


def test_project_pair_staging_failure_releases_device_tables(inputs, monkeypatch):
    from centroid import face_projection as fp
    args, kw, _, _ = inputs
    sk = args[0]
    placed = []
    put = fp.device_put_process_local

    def remember(*a):
        placed.append(put(*a))
        return placed[-1]

    def broken(k):
        raise OSError("bad parent read")

    broken.__dict__.update(sk.read_psi_G.__dict__)
    monkeypatch.setattr(fp, "device_put_process_local", remember)
    with pytest.raises(RuntimeError, match="bad parent read"):
        fp.project_pair(sk._replace(read_psi_G=broken), *args[1:], **kw)
    assert placed and all(a.is_deleted() for a in placed)
