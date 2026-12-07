"""Band sketch of the refinement's right window (centroid.refine_stage.sketch_right_bands): pure numpy.

The sketch replaces the bands above a kept block by random orthogonal combinations scaled so that their projector is
an unbiased estimate of the projector on the replaced bands.  Checked here: kept bands untouched, a full-size sketch
is a unitary mix (the projector is exact), the combinations are orthogonal with the stated norm, the trace is exact
for any size, the mean over seeds tends to the projector, and one seed gives one sketch.
"""
import numpy as np


def _psi(seed=0, n_k=2, n_band=14, n_s=2, n_g=30):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n_k, n_s * n_g, n_band)) + 1j * rng.standard_normal((n_k, n_s * n_g, n_band))
    q = np.stack([np.linalg.qr(a[k])[0].T for k in range(n_k)])          # orthonormal bands as rows
    return np.ascontiguousarray(q.reshape(n_k, n_band, n_s, n_g))


def _projector(rows):
    flat = rows.reshape(rows.shape[0], -1)
    return flat.T @ flat.conj()


def test_kept_bands_untouched_and_full_sketch_is_unitary():
    from centroid.refine_stage import sketch_right_bands
    psi, keep = _psi(), 5
    out = sketch_right_bands(psi, keep, 9, seed=3)                       # 9 = every replaced band
    assert out.shape == psi.shape
    np.testing.assert_array_equal(out[:, :keep], psi[:, :keep])
    for k in range(psi.shape[0]):
        np.testing.assert_allclose(_projector(out[k, keep:]), _projector(psi[k, keep:]), atol=1e-12)
    np.testing.assert_array_equal(out, sketch_right_bands(psi, keep, 9, seed=3))
    assert np.abs(out - sketch_right_bands(psi, keep, 9, seed=4)).max() > 1e-3


def test_sketched_projector_is_unbiased():
    from centroid.refine_stage import sketch_right_bands
    psi, keep, n_v, n_sk = _psi(seed=1, n_k=1, n_band=40, n_s=1, n_g=64), 8, 32, 8
    one = sketch_right_bands(psi, keep, n_sk, seed=0)
    assert one.shape == (1, keep + n_sk, 1, 64)
    phi = one[0, keep:, 0]
    np.testing.assert_allclose(phi @ phi.conj().T, (n_v / n_sk) * np.eye(n_sk), atol=1e-12)   # orthogonal, scaled
    p_true = _projector(psi[0, keep:])
    np.testing.assert_allclose(np.trace(_projector(one[0, keep:])).real, n_v, rtol=1e-12)     # the trace is exact
    mean = np.mean([_projector(sketch_right_bands(psi, keep, n_sk, seed=s)[0, keep:]) for s in range(400)], axis=0)
    assert np.abs(mean - p_true).max() < 0.05 < np.abs(_projector(one[0, keep:]) - p_true).max()
