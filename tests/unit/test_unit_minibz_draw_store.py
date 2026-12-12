"""The persistent q=0 mini-BZ draw store (``vcoul.set_draw_store`` + the GW-side
installation in ``gw.coulomb.base``): a stored draw is the draw a redraw makes, bit
for bit; ``auto`` (resolving to Sobol) and ``sobol`` share one entry; a sampler
edit changes the file name (a stale file is never read)."""
import numpy as np
import pytest

pytest.importorskip("scipy.stats")


def _bvec():
    a = 10.26
    return (2 * np.pi / a) * np.array([[-1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]])


def test_store_round_trip_is_bitwise(tmp_path, monkeypatch):
    monkeypatch.setenv("LORRAX_CACHE_ROOT", str(tmp_path))
    import gw.coulomb.base  # noqa: F401  (installs the store)
    from vcoul import minibz
    kw = dict(nsamples=2**12, method="sobol", qmc_reps=3, nmax=3)
    minibz._DRAW_CACHE.clear()
    fresh = minibz.minibz_voronoi_batches(_bvec(), (4, 4, 4), **kw)
    files = sorted((tmp_path / "minibz_draws").glob("minibz_draw_*.npy"))
    assert len(files) == 1, "the first draw publishes one file"
    # a second process: empty in-memory cache, the file is read, no redraw
    minibz._DRAW_CACHE.clear()
    calls = []
    real = minibz._iter_minibz_voronoi_batches
    monkeypatch.setattr(minibz, "_iter_minibz_voronoi_batches",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    stored = minibz.minibz_voronoi_batches(_bvec(), (4, 4, 4), **kw)
    assert not calls, "a stored draw must not be redrawn"
    assert len(stored) == len(fresh)
    for a, b in zip(stored, fresh):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    # 'auto' resolving to Sobol is the same draw and the same entry
    minibz._DRAW_CACHE.clear()
    auto = minibz.minibz_voronoi_batches(_bvec(), (4, 4, 4), **{**kw, "method": "auto"})
    assert not calls
    assert all(np.array_equal(a, b) for a, b in zip(auto, fresh))
    # without the store the redraw equals the stored arrays (the falsification
    # case: a corrupted file would differ from this)
    minibz.set_draw_store(None, None)
    try:
        minibz._DRAW_CACHE.clear()
        redraw = minibz.minibz_voronoi_batches(_bvec(), (4, 4, 4), **kw)
        assert calls, "with no store the sampler runs"
        assert all(np.array_equal(a, b) for a, b in zip(redraw, stored))
    finally:
        gw.coulomb.base._install_minibz_draw_store()


def test_store_name_binds_the_sampler_source(monkeypatch):
    from vcoul import minibz
    key = (b"x", (4, 4, 4), 4096, "sobol", 3, 3, False, 0)
    name = minibz._store_name(key)
    minibz._sampler_fingerprint.cache_clear()
    monkeypatch.setattr(minibz, "_sampler_fingerprint", lambda: "edited")
    assert minibz._store_name(key) != name
