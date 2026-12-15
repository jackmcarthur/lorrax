"""The band sketch of the Coulomb refinement and its wavefunction intake (``centroid.refine_sketch``).

Each of three band blocks (left window, occupied right bands, empty right bands) is replaced by random orthogonal
combinations scaled so that the block's projector is unbiased.  Host checks (numpy): the layout of the new band
axis and its windows; a block kept exact is copied; a count of zero or of the block size keeps it; the
combinations are orthogonal with the stated norm and their projector has the exact trace and the right mean over
seeds; one seed gives one sketch; the flag's parser; the sizes by rule; the exact bands the estimate carries.

Device checks (emulated 2 x 2 mesh, the programs the stage hands the loader calls to): the combinations formed
from band-sharded chunks (:func:`mix_band_chunks`, any chunking, a window that starts above band 0, bands padded
to the device count) and k by k on the device with the spread between processes (:func:`spread_mixed`, a k count
the devices do not divide) equal the host products.

With every block exact the sketched problem is the original one on a reordered band axis: the face step on it
returns the kernel's objective, gradient and per-band sums.
"""
from __future__ import annotations


import numpy as np
import pytest



def _psi(seed=0, n_band=40, n_s=2, n_g=64):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n_s * n_g, n_band)) + 1j * rng.standard_normal((n_s * n_g, n_band))
    return np.ascontiguousarray(np.linalg.qr(a)[0].T.reshape(n_band, n_s, n_g))      # orthonormal bands


def _projector(rows):
    flat = rows.reshape(rows.shape[0], -1)
    return flat.T @ flat.conj()


def _mesh22():
    import jax
    from jax.sharding import Mesh
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 virtual CPU devices")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def test_layout_windows_and_exact_blocks():
    from centroid.refine_sketch import apply_sketch, sketch_plan
    psi = _psi()
    left, right, n_occ = (0, 12), (0, 40), 10
    blocks, new_left, new_right, new_occ = sketch_plan(left, right, n_occ, (0, 4, 8), seed=1)
    assert [(lo, hi) for lo, hi, _ in blocks] == [(0, 12), (0, 10), (10, 40)]
    assert blocks[0][2] is None and blocks[1][2].shape == (4, 10) and blocks[2][2].shape == (8, 30)
    assert (new_left, new_right, new_occ) == ((0, 12), (12, 24), 16)
    out = apply_sketch(psi, blocks)
    assert out.shape == (24, 2, 64)
    np.testing.assert_array_equal(out[:12], psi[:12])                         # the left block, exact
    # a count of zero or of the block size keeps the block
    same, l2, r2, o2 = sketch_plan(left, right, n_occ, (12, 0, 30), seed=1)
    assert all(m is None for _, _, m in same) and (l2, r2, o2) == ((0, 12), (12, 52), 22)
    np.testing.assert_array_equal(apply_sketch(psi, same), np.concatenate([psi[:12], psi[:10], psi[10:]]))
    # ... and so does a count above it (the rule's K on a small block)
    wide, l3, r3, o3 = sketch_plan(left, right, n_occ, (32, 32, 64), seed=1)
    assert all(m is None for _, _, m in wide) and (l3, r3, o3) == (l2, r2, o2)
    # one seed, one sketch; another seed, another
    again = sketch_plan(left, right, n_occ, (0, 4, 8), seed=1)[0]
    np.testing.assert_array_equal(again[2][2], blocks[2][2])
    assert np.abs(sketch_plan(left, right, n_occ, (0, 4, 8), seed=2)[0][2][2] - blocks[2][2]).max() > 1e-3


def test_block_projectors_are_unbiased():
    from centroid.refine_sketch import apply_sketch, sketch_plan
    psi = _psi(seed=3)
    left, right, n_occ = (0, 12), (0, 40), 10
    blocks, new_left, new_right, new_occ = sketch_plan(left, right, n_occ, (6, 5, 10), seed=0)
    out = apply_sketch(psi, blocks)
    spans = [(0, 6, psi[0:12], 12), (6, 11, psi[0:10], 10), (11, 21, psi[10:40], 30)]
    for a, b, exact, n in spans:
        phi = out[a:b].reshape(b - a, -1)
        np.testing.assert_allclose(phi @ phi.conj().T, (n / (b - a)) * np.eye(b - a), atol=1e-12)
        np.testing.assert_allclose(np.trace(_projector(out[a:b])).real, n, rtol=1e-12)     # the trace is exact
    # only the empty block: the 12 exact bands are held once and the 28 bands above them are sketched
    mean = np.mean([_projector(apply_sketch(psi, sketch_plan(left, right, n_occ, (0, 0, 10), seed=s)[0])[12:])
                    for s in range(400)], axis=0)
    p_true = _projector(psi[12:40])
    one = _projector(apply_sketch(psi, sketch_plan(left, right, n_occ, (0, 0, 10), seed=0)[0])[12:])
    assert np.abs(mean - p_true).max() < 0.05 < np.abs(one - p_true).max()


def test_first_columns_of_a_wider_sketch_are_the_sketch():
    """Bands mixed once with K' combinations per block serve any sketch with K <= K': the draw of a block is
    made column by column from its own generator, so the mixing rows at K are the first K of those at K',
    rescaled by sqrt(K' / K); the projector of the first K combinations is unbiased exactly as that of a sketch
    drawn at K (the checks of ``test_block_projectors_are_unbiased``, on the narrowed bands)."""
    from centroid.refine_sketch import apply_sketch, block_mix, narrow_kept, narrow_reason, sketch_plan
    for n, k, wide in ((30, 10, 20), (144, 32, 64), (300, 96, 128), (12, 5, 11)):
        np.testing.assert_allclose(block_mix(7, 2, n, k), np.sqrt(wide / k) * block_mix(7, 2, n, wide)[:k],
                                   rtol=0.0, atol=1e-12)
    # a block's draw does not depend on the sizes of the other blocks, nor on which block came before
    left, right, n_occ = (0, 12), (0, 40), 10
    a = sketch_plan(left, right, n_occ, (6, 5, 10), seed=4)[0]
    b = sketch_plan(left, right, n_occ, (3, 0, 10), seed=4)[0]
    np.testing.assert_array_equal(a[2][2], b[2][2])
    np.testing.assert_allclose(b[0][2], np.sqrt(6 / 3) * a[0][2][:3], rtol=0.0, atol=1e-12)
    assert np.abs(a[0][2][:5, :10] - a[1][2]).max() > 1e-3                     # blocks draw from other streams

    # kept with (8, 8, 20) combinations; wanted (6, 5, 10): the first columns of every block
    psi = _psi(seed=3)
    kept_blocks = sketch_plan(left, right, n_occ, (8, 8, 20), seed=0)[0]
    blocks, new_left, new_right, new_occ = sketch_plan(left, right, n_occ, (6, 5, 10), seed=0)
    assert narrow_reason(kept_blocks, blocks) is None
    exact = psi[[9, 10, 11, 0, 1]]                                             # rows behind the sketch: not touched
    kept = np.concatenate([apply_sketch(psi, kept_blocks), exact])[None].copy()
    assert narrow_kept(kept, kept_blocks, blocks) == 21
    out = kept[0, :21]
    np.testing.assert_allclose(out, apply_sketch(psi, blocks), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(kept[0, 36:], exact)
    for lo, hi, n in ((0, 6, 12), (6, 11, 10), (11, 21, 30)):
        phi = out[lo:hi].reshape(hi - lo, -1)
        np.testing.assert_allclose(phi @ phi.conj().T, (n / (hi - lo)) * np.eye(hi - lo), atol=1e-12)
        np.testing.assert_allclose(np.trace(_projector(out[lo:hi])).real, n, rtol=1e-12)   # the trace is exact
    # ... and the mean over seeds of the projector of the first 10 of 20 combinations is the block's projector
    def first_ten(seed):
        wide = sketch_plan(left, right, n_occ, (0, 0, 20), seed=seed)[0]
        want = sketch_plan(left, right, n_occ, (0, 0, 10), seed=seed)[0]
        rows = apply_sketch(psi, wide)[None].copy()
        assert narrow_reason(wide, want) is None and narrow_kept(rows, wide, want) == 22
        return _projector(rows[0, 12:22])
    p_true = _projector(psi[12:40])
    mean = np.mean([first_ten(s) for s in range(400)], axis=0)
    assert np.abs(mean - p_true).max() < 0.05 < np.abs(first_ten(0) - p_true).max()

    # a kept block that is exact serves any sketch of it (a host product); exact stays exact, moved forward
    kept_blocks = sketch_plan(left, right, n_occ, (12, 10, 20), seed=0)[0]     # left and occupied exact, empty 20
    assert [m is None for _, _, m in kept_blocks] == [True, True, False]
    for sizes in ((6, 5, 10), (6, 0, 20), (0, 5, 3)):
        blocks = sketch_plan(left, right, n_occ, sizes, seed=0)[0]
        kept = apply_sketch(psi, kept_blocks)[None].copy()
        assert narrow_reason(kept_blocks, blocks) is None
        n_rows = narrow_kept(kept, kept_blocks, blocks)
        np.testing.assert_allclose(kept[0, :n_rows], apply_sketch(psi, blocks), rtol=1e-12, atol=1e-12)
    # what the kept bands cannot give
    kept_blocks = sketch_plan(left, right, n_occ, (8, 8, 20), seed=0)[0]
    why = lambda sizes, seed=0, l=left: narrow_reason(kept_blocks, sketch_plan(l, right, n_occ, sizes, seed=seed)[0])
    assert why((8, 8, 20)) is None and why((1, 1, 1)) is None
    assert why((9, 5, 10)) == "the left block wants 9 combinations, more than the 8 kept"
    assert why((6, 5, 24)) == "the empty block wants 24 combinations, more than the 20 kept"
    assert why((6, 0, 10)) == "the occupied block is wanted exact and was kept as 8 combinations"
    assert why((6, 5, 10), seed=1) == "the left block's combinations are not the first 6 of the 8 kept"
    assert why((6, 5, 10), l=(0, 11)) == "the left block spans bands [0, 11), the kept one [0, 12)"
    # the layout that holds the exact bands once (0,0,V) wants the left block exact
    assert why((0, 0, 10)) == "the left block is wanted exact and was kept as 8 combinations"


def test_parser_and_the_rule():
    from centroid.refine_sketch import (default_sketch, fitted_sketch, floor_sketch, pairs_per_point,
                                        parse_sketch)
    assert parse_sketch(None) is None and parse_sketch('') is None
    assert parse_sketch('0,0,0') == (0, 0, 0)                                  # every block exact, not "unset"
    assert parse_sketch('64,32,128') == (64, 32, 128) and parse_sketch(' 0, 0 ,96') == (0, 0, 96)
    for bad in ('64', '1,2', '1,2,3,4', '8,-1,8', 'a,b,c'):
        with pytest.raises(ValueError, match="--refine-sketch takes three"):
            parse_sketch(bad)
    # K_L = K_O = K, K_V = 2 K; K the smallest multiple of 16, at least 32, with K * 3 K * n_k >= 4 N
    # CrI3 on 9 k: 32 up to 6912 points, 48 from 8748 to 15309, 64 at 17496
    for n, k in ((2187, 32), (4374, 32), (6912, 32), (6913, 48), (8748, 48), (13122, 48), (15309, 48),
                 (15552, 48), (15553, 64), (17496, 64)):
        assert default_sketch(n, 9) == (k, k, 2 * k), n
    assert default_sketch(1618, 8) == (32, 32, 64) and default_sketch(10, 1) == (32, 32, 64)
    assert default_sketch(30000, 1) == (208, 208, 416)
    for n, nk in ((2187, 9), (4374, 9), (8748, 9), (13122, 9), (30000, 1), (30000, 8), (500, 64)):
        k, k_o, k_v = default_sketch(n, nk)
        assert k == k_o and k_v == 2 * k and k % 16 == 0 and k >= 32
        assert k * 3 * k * nk >= 4 * n and (k == 32 or (k - 16) * 3 * (k - 16) * nk < 4 * n)
    # ... lowered in steps of 16 while the step does not fit a card, never below 32; the rule's K is reported
    tried = []
    fits_below = lambda bar: lambda sizes: (tried.append(sizes), sizes[0] < bar)[1]
    assert fitted_sketch(17496, 9, fits_below(1000)) == ((64, 64, 128), None) and tried == [(64, 64, 128)]
    assert fitted_sketch(17496, 9, fits_below(64)) == ((48, 48, 96), 64)
    del tried[:]
    assert fitted_sketch(17496, 9, fits_below(0)) == ((32, 32, 64), 64)        # nothing fits: the smallest, as is
    assert tried == [(64, 64, 128), (48, 48, 96)]                              # K = 32 is not asked: the caller's
    assert fitted_sketch(2187, 9, fits_below(0)) == ((32, 32, 64), None)       # the rule's K is already the smallest
    # ... and never below 1.5 pairs per point: K x 3 K x n_k >= 1.5 N (9 k: 32 up to 18432 points, then 48)
    assert [floor_sketch(n, 9) for n in (10, 17496, 18432, 18433, 21870, 41472, 41473)] == [32, 32, 32, 48, 48, 48, 64]
    for n, nk in ((17496, 9), (21870, 9), (30000, 1), (200000, 8)):
        k = floor_sketch(n, nk)
        assert k % 16 == 0 and k >= 32 and k * 3 * k * nk >= 1.5 * n
        assert k == 32 or (k - 16) * 3 * (k - 16) * nk < 1.5 * n
        assert k <= default_sketch(n, nk)[0]
    del tried[:]
    assert fitted_sketch(21870, 9, fits_below(0)) == ((48, 48, 96), 64)        # the floor, not 32: the caller's
    assert tried == [(64, 64, 128)]
    assert fitted_sketch(21870, 9, fits_below(1000)) == ((64, 64, 128), None)
    # the pairs of the runs that hold at K = 32 on 9 k
    assert [round(pairs_per_point(9, 32, 96, n), 1) for n in (13122, 15309, 17496)] == [2.1, 1.8, 1.6]


def test_only_the_empty_block_shares_the_exact_bands():
    from centroid.refine_sketch import apply_sketch, sketch_plan
    psi = _psi(seed=5)
    blocks, new_left, new_right, new_occ = sketch_plan((0, 12), (0, 40), 10, (0, 0, 8), seed=4)
    assert (new_left, new_right, new_occ) == ((0, 12), (0, 20), 10)          # 12 exact bands once, then 8
    out = apply_sketch(psi, blocks)
    assert out.shape == (20, 2, 64)
    np.testing.assert_array_equal(out[:12], psi[:12])
    phi = out[12:].reshape(8, -1)
    np.testing.assert_allclose(phi @ phi.conj().T, (28 / 8) * np.eye(8), atol=1e-12)
    np.testing.assert_allclose(phi @ psi[:12].reshape(12, -1).conj().T, 0.0, atol=1e-12)    # above the kept bands
    # the occupied bands reaching above the left window are kept too
    _, l2, r2, o2 = sketch_plan((0, 6), (0, 40), 10, (0, 0, 8), seed=4)
    assert (l2, r2, o2) == ((0, 6), (0, 18), 10)


def test_exact_bands_and_carried_rows():
    from centroid.refine_sketch import apply_sketch, carried_rows, exact_bands, mix_matrix, sketch_plan
    both = lambda *a, **k: tuple(v.tolist() for v in exact_bands(*a, **k))
    assert both((0, 12), (0, 40), 10) == (list(range(12)), list(range(10)))    # every left band, the occupied right
    near = np.arange(8) >= 5                                                   # the upper three of a window of eight
    assert both((4, 12), (0, 40), 10, near) == ([9, 10, 11], list(range(10)))
    assert both((4, 12), (2, 40), 20, near) == ([9, 10, 11], list(range(2, 20)))
    assert both((4, 12), (20, 40), 10, near) == ([9, 10, 11], [])              # no occupied right band
    assert both((4, 12), (0, 40), 10, np.zeros(8, dtype=bool)) == (list(range(4, 12)), list(range(10)))   # none marked
    with pytest.raises(ValueError, match="near-gap mask"):
        exact_bands((4, 12), (0, 40), 10, np.ones(5, dtype=bool))
    rng = np.random.default_rng(5)
    psi = rng.standard_normal((40, 2, 31)) + 1j * rng.standard_normal((40, 2, 31))
    blocks, _, _, _ = sketch_plan((4, 12), (0, 40), 9, (5, 4, 7), seed=3)
    bands = np.array([9, 10, 11, 0, 1, 2, 3, 9])                              # judged, then occupied; one twice
    rows = carried_rows(blocks, 40, bands)
    assert rows.shape == (5 + 4 + 7 + 8, 40)
    got = np.einsum("sb,bxg->sxg", rows, psi)
    np.testing.assert_allclose(got[:16], apply_sketch(psi, blocks), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(got[16:], psi[bands])
    np.testing.assert_array_equal(rows[:16], mix_matrix(blocks, 40))


def test_device_mixing_is_the_host_mixing():
    from centroid.refine_sketch import apply_sketch, sketch_plan
    rng = np.random.default_rng(5)
    blocks, _, _, _ = sketch_plan((0, 12), (0, 40), 9, (5, 4, 7), seed=3)
    psi = rng.standard_normal((40, 2, 31)) + 1j * rng.standard_normal((40, 2, 31))
    host = apply_sketch(psi, blocks)
    dev = apply_sketch(psi, blocks, on_device=True)
    assert host.shape == dev.shape == (5 + 4 + 7, 2, 31)
    np.testing.assert_allclose(dev, host, rtol=1e-12, atol=1e-12)


def _band_sharded_loader(psi, mesh, calls):
    """A stand-in for ``WfnLoader.load(bands, k=IBZRows(rows), sharding=band_sphere_spec())``: bands ``[lo, hi)``
    of the rows, padded with zero bands to a multiple of the device count, sharded over the band axis."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec
    n_dev = int(mesh.devices.size)
    sh = NamedSharding(mesh, PartitionSpec(None, tuple(mesh.axis_names), None, None))

    def load(lo, hi, rows):
        calls.append((lo, hi, tuple(rows)))
        n_pad = -(-(hi - lo) // n_dev) * n_dev
        slab = np.zeros((len(rows), n_pad) + psi.shape[2:], dtype=np.complex128)
        slab[:, :hi - lo] = psi[list(rows), lo:hi]
        return jax.device_put(slab, sh)
    return load


def test_mixing_band_sharded_chunks_is_the_host_mixing():
    from centroid.refine_sketch import (apply_sketch, carried_rows, chunk_plan, mix_band_chunks, sketch_plan)
    mesh = _mesh22()
    rng = np.random.default_rng(9)
    nk, ns, ng = 6, 2, 17
    h0, h1 = 4, 47                            # the window of the refinement inside a file of 50 bands
    psi = rng.standard_normal((nk, 50, ns, ng)) + 1j * rng.standard_normal((nk, 50, ns, ng))
    blocks, _, _, _ = sketch_plan((0, 12), (0, 43), 9, (5, 4, 7), seed=3)      # windows relative to h0
    rows = carried_rows(blocks, h1 - h0, np.arange(12))
    k_rows = [3, 0, 5, 1, 4, 2]                                               # the file row of every k
    want = np.stack([np.concatenate([apply_sketch(psi[r, h0:h1], blocks), psi[r, h0:h0 + 12]]) for r in k_rows])
    per_k = rows.shape[0] * ns * ng * 16                                      # mixed bands of one k; one band: 544
    for chunk_bytes, k_chunk, band_chunk in ((1 << 30, 6, 43), (2 * per_k, 2, 43), (3 * 544, 1, 12), (544, 1, 4)):
        assert chunk_plan(nk, h1 - h0, rows.shape[0], ns, ng, 4, chunk_bytes) == (k_chunk, band_chunk)
        calls = []
        got = mix_band_chunks(_band_sharded_loader(psi, mesh, calls), rows, h0, k_rows, ns, ng, mesh,
                              chunk_bytes=chunk_bytes)
        assert got.shape == want.shape == (nk, 28, ns, ng)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
        assert len(calls) == (nk // k_chunk) * -(-(h1 - h0) // band_chunk)
        assert calls[0] == (h0, min(h0 + band_chunk, h1), tuple(k_rows[:k_chunk]))
        assert all(h0 <= lo < hi <= h1 for lo, hi, _ in calls)                # never a band outside the window
    with pytest.raises(ValueError, match="band-sharded load"):
        import jax
        mix_band_chunks(lambda lo, hi, r: jax.numpy.zeros((len(r), hi - lo - 1, ns, ng)), rows, h0, k_rows, ns, ng,
                        mesh)


def _sweep(load, sink, k_rows, lo, hi, k_chunk, band_chunk, skip=()):
    """The calls the weight sweep of the sampling stage makes on its ``band_sink``
    (``sampling_metric.build_feature_metric_diagonal``): per k chunk ``begin(rows)``, one ``add`` per band chunk
    of ``[lo, hi)`` right after its load, ``end()``."""
    for c0 in range(0, len(k_rows), k_chunk):
        rows = tuple(k_rows[c0:c0 + k_chunk])
        sink.begin(rows)
        for b0 in range(lo, hi, band_chunk):
            b1 = min(b0 + band_chunk, hi)
            if (b0, b1) not in skip:
                sink.add(b0, b1, load(b0, b1, rows))
        sink.end()


def test_chunks_of_a_foreign_loop_give_the_intakes_bands():
    """``ChunkMixer`` fed by another loop's band chunks (other k chunks, other band chunks, bands outside the
    window, k chunks in another order) returns what the intake's own read of the file returns; whatever would
    leave the sums wrong makes it decline with a phrase and hold nothing."""
    import jax.numpy as jnp
    from centroid.refine_sketch import ChunkMixer, carried_rows, mix_band_chunks, sketch_plan
    mesh = _mesh22()
    rng = np.random.default_rng(9)
    nk, ns, ng = 6, 2, 17
    h0, h1 = 4, 47
    psi = rng.standard_normal((nk, 50, ns, ng)) + 1j * rng.standard_normal((nk, 50, ns, ng))
    blocks, _, _, _ = sketch_plan((0, 12), (0, 43), 9, (5, 4, 7), seed=3)
    rows = carried_rows(blocks, h1 - h0, np.arange(12))
    load = _band_sharded_loader(psi, mesh, [])
    every_k = list(range(nk))
    want = mix_band_chunks(load, rows, h0, every_k, ns, ng, mesh)             # the intake's read of the file
    for k_chunk, band_chunk in ((3, 7), (2, 50), (6, 16), (1, 3)):            # the sweep reads bands [0, 50)
        mixer = ChunkMixer(rows, h0, nk, ns, ng, mesh)
        _sweep(load, mixer, every_k, 0, 50, k_chunk, band_chunk)
        got = mixer.result()
        assert mixer.declined is None and got.shape == want.shape == (nk, 28, ns, ng)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
        assert mixer.host_bytes == got.nbytes and mixer.seconds > 0.0
    mixer = ChunkMixer(rows, h0, nk, ns, ng, mesh)
    _sweep(load, mixer, [4, 5, 0, 1, 2, 3], 0, 50, 2, 16)                     # begin names the output k
    np.testing.assert_allclose(mixer.result(), want, rtol=1e-12, atol=1e-12)
    mixer.drop()
    assert mixer.result() is None and mixer.out is None

    def declined(run, **kw):
        mixer = ChunkMixer(rows, h0, nk, ns, ng, mesh, **kw)
        run(mixer)
        assert mixer.result() is None and mixer.out is None and mixer._open is None
        mixer.begin((0,)), mixer.add(0, 50, None), mixer.end()                # every later call is nothing
        return mixer.declined
    assert declined(lambda m: _sweep(load, m, every_k, 0, 50, 3, 7, skip=((21, 28),))) == \
        "bands [21, 28) of the window were never shown for k rows [0, 1, 2]"
    assert declined(lambda m: _sweep(load, m, every_k, 0, 40, 3, 7)) == \
        "bands [40, 47) of the window were never shown for k rows [0, 1, 2]"
    assert declined(lambda m: _sweep(load, m, [0, 1, 2, 3], 0, 50, 2, 16)) == "2 of the 6 k were never read to the end"
    assert declined(lambda m: _sweep(load, m, [0, 1, 2, 0, 1, 2], 0, 50, 3, 16)) == \
        "k rows [0, 1, 2] are outside the 6 k of the grid or were read twice"

    def twice(m):
        m.begin((0, 1, 2))
        m.add(0, 16, load(0, 16, (0, 1, 2)))
        m.add(8, 24, load(8, 24, (0, 1, 2)))
    assert declined(twice) == "bands [8, 24) were shown twice for one k chunk"

    def short(m):
        m.begin((0, 1))
        m.add(4, 20, jnp.zeros((2, 15, ns, ng), dtype=jnp.complex128))
    assert declined(short).startswith("band-sharded load of bands [4, 20) returned (2, 15, 2, 17): want (2, at "
                                      "least 16 bands in a multiple of the 4 devices, 2, 17)")
    assert declined(lambda m: m.add(0, 16, load(0, 16, (0, 1)))) == "a band chunk was shown outside a k chunk"
    # a device allowance: three arrays of one k chunk's mixed bands
    per_k = 3 * rows.shape[0] * ns * ng * 16
    fits = ChunkMixer(rows, h0, nk, ns, ng, mesh, device_bytes=2 * per_k)
    _sweep(load, fits, every_k, 0, 50, 2, 16)
    np.testing.assert_allclose(fits.result(), want, rtol=1e-12, atol=1e-12)
    assert declined(lambda m: _sweep(load, m, every_k, 0, 50, 3, 16), device_bytes=2 * per_k).startswith(
        "a k chunk of 3 k needs ")
    # the intake's own mixer is strict: the same faults raise
    with pytest.raises(ValueError, match="were shown twice"):
        twice(ChunkMixer(rows, h0, nk, ns, ng, mesh, strict=True))


def test_mixing_each_process_its_own_k_is_the_host_mixing():
    from centroid.refine_sketch import apply_sketch, sketch_plan, spread_mixed
    mesh = _mesh22()
    rng = np.random.default_rng(11)
    nk, nb, ns, ng = 6, 40, 2, 13                                             # 6 k on 4 devices: two padding k
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    blocks, _, _, _ = sketch_plan((0, 12), (0, 40), 9, (5, 4, 7), seed=3)
    bands = np.array([9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8])                  # judged left bands, then occupied
    want = np.stack([np.concatenate([apply_sketch(psi[k], blocks), psi[k][bands]]) for k in range(nk)])
    for spread in (False, True):                                              # True: the cross-process programs
        read = []
        got = spread_mixed(lambda k: (read.append(k), psi[k])[1], blocks, bands, nk, (nb, ns, ng), mesh,
                           spread=spread)
        assert got.shape == want.shape == (nk, 28, ns, ng) and read == list(range(nk))
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_face_step_on_exact_blocks_is_the_kernel():
    """Every block exact: the sketched band axis is the original bands reordered (left, occupied, empty), the
    couplings are unchanged, and the exact pairs sit behind their own reader."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face
    from centroid.refine_face import value_and_grad_face
    from centroid.refine_probes import RefineProblem
    from centroid.refine_sketch import apply_sketch, carried_rows, exact_bands, sketch_plan
    s = t._system()
    probe_miller, xi = t.complete_probes()
    c = t.brute_couplings(xi, probe_miller)
    original = t._problem(c)
    rows = t._general_rows()
    one = t._mesh((1, 1))
    ref = value_and_grad_face(original, rows, t.FINE, mesh=one, orbitals="direct", route="owners")
    ref_caps = refine_face.exchange_sums_face(original, original, rows, t.FINE, mesh=one, orbitals="direct", route="owners").band_caps
    refine_face.release()
    blocks, left, right, n_occ = sketch_plan(t.LEFT, t.RIGHT, t.N_OCC, (32, 32, 64), seed=0)   # the rule's sizes
    assert all(m is None for _, _, m in blocks) and (left, right, n_occ) == ((0, 6), (6, 13), 10)
    judged, occupied = exact_bands(t.LEFT, t.RIGHT, t.N_OCC)                   # every left band: the kernel's rows
    assert judged.tolist() == list(range(1, 7)) and occupied.tolist() == list(range(4))
    m_rows = carried_rows(blocks, 7, np.concatenate([judged, occupied]))
    carried = np.einsum("sb,kbxg->ksxg", m_rows, s.psi)                        # (n_k, 13 + 6 + 4, 1, n_G)
    np.testing.assert_array_equal(carried[:, :13], np.stack([apply_sketch(p, blocks) for p in s.psi]))
    sketched = original._replace(read_psi_G=lambda k: carried[int(k), :13], left=left, right=right, n_occ=n_occ)
    no = t.N_OCC - t.RIGHT[0]
    exact = RefineProblem(read_psi_G=lambda k: carried[int(k), 13:], miller=s.miller, live=s.live, kpts=s.kpts,
                          kq=original.kq, couplings=np.ascontiguousarray(c[..., :no]), q_weight=original.q_weight,
                          left=(0, 6), right=(6, 10), n_occ=10, ridge_rel=t.RIDGE)
    tiny = 1e-12 * ref_caps[..., 0].max()
    for shape in ((1, 1), (2, 2)):
        for orbitals in ("direct", (8, 2.0)):
            got = value_and_grad_face(sketched, rows, t.FINE, mesh=t._mesh(shape), orbitals=orbitals)
            np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
            assert np.linalg.norm(got.grad - ref.grad) < 1e-10 * np.linalg.norm(ref.grad)
            sums = refine_face.exchange_sums_face(sketched, exact, rows, t.FINE, mesh=t._mesh(shape),
                                                  orbitals=orbitals)
            np.testing.assert_allclose(sums.band_caps, ref_caps, rtol=1e-10, atol=tiny)
        refine_face.release()


# ── the stage's intake (refine_stage.face_bands) against a stand-in loader ───────────────────────────────────────────
class _Loader:
    """The calls of ``WfnLoader`` the intake makes, over full-zone wavefunctions ``psi (n_k, n_band, n_s, n_G)``.

    ``full``: the file stores every full-zone k as its own raw row (identity operation).  Otherwise the file is
    symmetry-reduced (half as many raw rows) and only the loader's unfolding serves a full-zone k.  ``shuffled``:
    the tables say "full grid" but the raw G lists are not the full-zone ones.  ``row_of_k``: the file row that
    holds each k of the grid (the file wrote its k in another order than the symmetry service lists them)."""

    def __init__(self, psi, mesh, *, full=True, shuffled=False, row_of_k=None):
        self.psi, self.mesh, self.full, self.shuffled = psi, mesh, full, shuffled
        nk = psi.shape[0]
        self.row_of_k = np.arange(nk) if row_of_k is None else np.asarray(row_of_k)
        self.k_of_row = np.argsort(self.row_of_k)
        self.nkpts = nk if full else nk // 2
        self.nspinor, self.ngkmax = psi.shape[2], psi.shape[3]
        self._kvecs = np.arange(3 * nk, dtype=np.float64).reshape(nk, 3) / (3 * nk)
        self._cells = np.arange(nk * self.ngkmax, dtype=np.int32).reshape(nk, self.ngkmax)
        self.calls = []

    def symmetry(self):
        from types import SimpleNamespace
        nk = self.psi.shape[0]
        if self.full:
            return SimpleNamespace(irr_idx_k=self.row_of_k.copy(), sym_idx_k=np.zeros(nk, dtype=np.int64))
        return SimpleNamespace(irr_idx_k=np.arange(nk) // 2, sym_idx_k=np.arange(nk) % 2)

    def _rows(self, k):
        """The k of the grid behind the file rows asked for (``None``: the full zone was asked)."""
        from wfn_loader import IBZRows
        return [int(self.k_of_row[r]) for r in k.rows] if isinstance(k, IBZRows) else None

    def kvecs(self, *, k="full_bz"):
        rows = self._rows(k)
        return self._kvecs if rows is None else self._kvecs[rows]

    def box_index(self, *, k="full_bz", cache=True):
        rows = self._rows(k)
        if rows is None:
            return self._cells
        return self._cells[rows][:, ::-1] if self.shuffled else self._cells[rows]

    def load(self, *, bands, k, sharding):
        import jax
        from jax.sharding import NamedSharding
        rows = self._rows(k)
        assert rows is not None and self.full, "a band-sharded read of raw rows needs the full grid in the file"
        lo, hi = bands
        self.calls.append(("load", lo, hi, tuple(rows)))
        n_dev = int(self.mesh.devices.size)
        slab = np.zeros((len(rows), -(-(hi - lo) // n_dev) * n_dev) + self.psi.shape[2:], dtype=np.complex128)
        slab[:, :hi - lo] = self.psi[rows, lo:hi]
        return jax.device_put(slab, NamedSharding(self.mesh, sharding))

    def load_process_local(self, *, bands, k):
        assert self._rows(k) is None and len(k) == 1, "one full-zone k, unfolded by the loader"
        self.calls.append(("local", bands[0], bands[1], tuple(int(v) for v in k)))
        return self.psi[list(k), bands[0]:bands[1]].copy()


def test_stage_intake_reads_band_sharded_chunks_or_each_process_its_own_k():
    from types import SimpleNamespace
    from centroid.refine_sketch import apply_sketch, sketch_plan
    from centroid.refine_stage import face_bands, file_holds_full_grid, full_grid_rows
    mesh = _mesh22()
    rng = np.random.default_rng(21)
    nk, ns, ng = 6, 2, 17
    psi = rng.standard_normal((nk, 50, ns, ng)) + 1j * rng.standard_normal((nk, 50, ns, ng))
    hull, left_rel, right_rel, n_occ_rel = (4, 47), (2, 12), (0, 43), 9
    args = SimpleNamespace(refine_sketch="5,4,7", seed=3)
    blocks, left, right, n_occ = sketch_plan(left_rel, right_rel, n_occ_rel, (5, 4, 7), seed=3)
    want_sk = np.stack([apply_sketch(psi[k, 4:47], blocks) for k in range(nk)])
    near = np.arange(10) >= 6                                   # the upper four of the ten left bands are judged
    exact_file_bands = [4 + 2 + 6, 4 + 2 + 7, 4 + 2 + 8, 4 + 2 + 9] + list(range(4, 13))    # then the 9 occupied
    reasons = dict(full=None, permuted=None,
                   reduced="the file stores 3 k for the 6 k of the grid",
                   shuffled="the plane-wave lists of the file's rows are not those of the grid's k slot by slot")
    for kind, kw in (("full", {}), ("permuted", dict(row_of_k=[4, 0, 5, 2, 1, 3])), ("reduced", dict(full=False)),
                     ("shuffled", dict(shuffled=True))):
        wfn = _Loader(psi, mesh, **kw)
        sym = wfn.symmetry()
        rows_found, why = full_grid_rows(wfn, sym, wfn.kvecs(), wfn.box_index())
        assert why == reasons[kind] and (rows_found is None) == (kind in ("reduced", "shuffled"))
        if rows_found is not None:                                  # the file row of each k of the grid
            assert rows_found.tolist() == ([4, 0, 5, 2, 1, 3] if kind == "permuted" else list(range(nk)))
        assert file_holds_full_grid(wfn, sym, wfn.kvecs(), wfn.box_index()) == (kind in ("full", "permuted"))
        got = face_bands(args, wfn, sym, mesh, hull=hull, left_rel=left_rel, right_rel=right_rel,
                         n_occ_rel=n_occ_rel, kvecs_full=wfn.kvecs(), cells=wfn.box_index(), n_points=2187,
                         near=near)
        assert (got.left, got.right, got.n_occ) == (left, right, n_occ) == ((0, 5), (5, 16), 9)
        assert (got.left_e, got.right_e, got.n_occ_e) == ((0, 4), (4, 13), 13)       # 4 judged bands, 9 occupied
        assert got.judged.tolist() == [6, 7, 8, 9] and (got.n_judged, got.n_exact) == (4, 13)
        assert got.sizes == (5, 4, 7) and not got.by_rule and got.n_sketch == 16
        assert got.blocks == ((10, 5, False), (9, 4, False), (34, 7, False))
        assert got.carried.shape == (nk, 16 + 13, ns, ng)
        np.testing.assert_allclose(got.carried[:, :16], want_sk, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got.carried[:, 16:], psi[:, exact_file_bands], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(got.read_sketch(3), got.carried[3, :16])
        np.testing.assert_array_equal(got.read_exact(5), got.carried[5, 16:])
        kinds = {c[0] for c in wfn.calls}
        assert kinds == ({"load"} if kind in ("full", "permuted") else {"local"})
        assert all(4 <= c[1] < c[2] <= 47 for c in wfn.calls)                        # only the hull is ever read
        if kind in ("full", "permuted"):
            assert got.text().endswith("read as band-sharded chunks of the file, mixed on the devices")
        else:                                   # ... and the line says which condition of the full grid failed
            assert sorted(c[3][0] for c in wfn.calls) == list(range(nk))
            assert got.text().endswith("read as each process the window of its own k (unfolded by the loader), "
                                       f"mixed on its device ({reasons[kind]})")
        assert "blocks of 10, 9 and 34 bands as 5, 4 and 7 (random combinations/random combinations/random " \
               "combinations; sizes 5,4,7 from --refine-sketch); 16 bands in the descent" in got.text()
        assert "the estimate on the 4 left bands within 10 eV of the gap x 9 occupied right bands, exact" \
            in got.text() and "no symmetry reduction" in got.text()
    # the rule: K = 32 at this count; a block with no more bands than its K stays exact
    wfn = _Loader(psi, mesh)
    ruled = face_bands(SimpleNamespace(refine_sketch=None, seed=3), wfn, wfn.symmetry(), mesh, hull=(0, 50),
                       left_rel=(0, 40), right_rel=(0, 50), n_occ_rel=36, kvecs_full=wfn.kvecs(),
                       cells=wfn.box_index(), n_points=100)
    assert ruled.sizes == (32, 32, 64) and ruled.by_rule
    assert ruled.blocks == ((40, 32, False), (36, 32, False), (14, 14, True))
    assert (ruled.left, ruled.right, ruled.n_occ) == ((0, 32), (32, 78), 64)
    assert (ruled.n_judged, ruled.n_exact) == (40, 76)                        # no mask: every left band is judged
    assert "(random combinations/random combinations/exact; sizes 32,32,64 by the rule)" in ruled.text()
    assert ruled.lowered_from is None
    # sizes the stage lowered for memory (face_sketch_sizes): used as given, and the line says so
    kw = dict(hull=(0, 50), left_rel=(0, 40), right_rel=(0, 50), n_occ_rel=36, kvecs_full=wfn.kvecs(),
              cells=wfn.box_index(), n_points=100)
    low = face_bands(SimpleNamespace(refine_sketch=None, seed=3), wfn, wfn.symmetry(), mesh, sizes=(16, 16, 32),
                     lowered_from=48, **kw)
    assert low.sizes == (16, 16, 32) and low.by_rule and low.lowered_from == 48
    assert low.blocks == ((40, 16, False), (36, 16, False), (14, 14, True))
    assert "sizes 16,16,32 by the rule, lowered from 48 to 16 for memory)" in low.text()
    # ... but sizes named on the command line stand
    named = face_bands(SimpleNamespace(refine_sketch="5,4,7", seed=3), wfn, wfn.symmetry(), mesh, sizes=(16, 16, 32),
                       lowered_from=48, **kw)
    assert named.sizes == (5, 4, 7) and not named.by_rule and named.lowered_from is None
    assert "sizes 5,4,7 from --refine-sketch)" in named.text()
    # no occupied band in the right window: the exact set is the left window, with no exact pair
    empty = face_bands(SimpleNamespace(refine_sketch="0,0,0", seed=3), wfn, wfn.symmetry(), mesh, hull=(0, 50),
                       left_rel=(0, 10), right_rel=(20, 50), n_occ_rel=20, kvecs_full=wfn.kvecs(),
                       cells=wfn.box_index(), n_points=100)
    assert (empty.left_e, empty.right_e, empty.n_judged, empty.n_exact) == ((0, 10), (10, 10), 10, 10)
    assert all(b[2] for b in empty.blocks) and empty.sizes == (0, 0, 0) and not empty.by_rule


def test_bands_kept_from_the_weight_sweep_are_the_intakes(monkeypatch):
    """``keep_face_bands`` before the weight sweep, the sweep's calls on its mixer, then ``face_bands(kept=...)``:
    the bands handed over equal those the intake reads from the file, for a sketch whose blocks are the first
    columns of the kept ones, combinations of kept exact bands, or exact; and the file is not read again.
    When the kept bands cannot serve (more combinations wanted than kept, a sweep that missed bands, another
    seed) the intake reads the file and the line says why; nothing is kept on the kernel step, for a file that
    needs unfolding, or above the host allowance."""
    from types import SimpleNamespace
    from centroid import refine_sketch
    from centroid.refine_stage import face_bands, keep_face_bands
    mesh = _mesh22()
    rng = np.random.default_rng(21)
    nk, nb, ns, ng = 6, 120, 2, 17
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    windows = ((2, 52), (0, 120))                # 50 left bands, 40 occupied and 80 empty right bands
    geometry = dict(hull=(0, 120), left_rel=(2, 52), right_rel=(0, 120), n_occ_rel=40)

    row_of_k = []                               # the file row of each k of the grid; [] = the grid's own order

    def loader(**kw):
        wfn = _Loader(psi, mesh, **dict(dict(row_of_k=row_of_k or None), **kw))
        wfn.occs = np.repeat([[1.0] * 40 + [0.0] * 80], nk, axis=0)
        return wfn

    def sweep(wfn, kept, **kw):
        from common.wfn_layout import band_sphere_spec
        from wfn_loader import IBZRows
        load = lambda lo, hi, rows: wfn.load(bands=(lo, hi), k=IBZRows(rows), sharding=band_sphere_spec())
        _sweep(load, kept.mixer, list(range(nk)), 0, nb, kw.pop("k_chunk", 3), kw.pop("band_chunk", 28), **kw)

    def both(args, kept_args=None, sweep_kw=None, **kw):
        """The bands by the intake's read; then kept from a sweep: (intake, handed over, loads after the sweep)."""
        wfn = loader()
        sym = wfn.symmetry()
        common = dict(kvecs_full=wfn.kvecs(), cells=wfn.box_index(), n_points=100, **geometry, **kw)
        ref = face_bands(args, wfn, sym, mesh, **common)
        kept = keep_face_bands(kept_args or args, wfn, sym, mesh, windows=windows, deck=None)
        sweep(wfn, kept, **(sweep_kw or {}))
        before = len(wfn.calls)
        got = face_bands(args, wfn, sym, mesh, kept=kept, **common)
        assert kept.mixer is None                                              # one taker
        return ref, got, len(wfn.calls) - before

    def same_bands(ref, got):
        for name in ("left", "right", "n_occ", "left_e", "right_e", "n_occ_e", "sizes", "by_rule", "blocks",
                     "lowered_from", "n_sketch", "n_exact"):
            assert getattr(got, name) == getattr(ref, name), name
        np.testing.assert_array_equal(got.judged, ref.judged)
        for k in range(nk):
            assert got.read_sketch(k).shape == ref.read_sketch(k).shape == (ref.n_sketch, ns, ng)
            np.testing.assert_allclose(got.read_sketch(k), ref.read_sketch(k), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got.read_exact(k), ref.read_exact(k), rtol=1e-12, atol=1e-12)

    rule = SimpleNamespace(refine_sketch=None, refine_step="face", seed=3)
    # kept with 36, 36 and 72 combinations: the rule's 32, 32, 64 are the first columns of every block
    monkeypatch.setattr(refine_sketch, "SKETCH_KEPT", 36)
    ref, got, reads = both(rule)
    assert ref.sizes == (32, 32, 64) and ref.blocks == ((50, 32, False), (40, 32, False), (80, 64, False))
    same_bands(ref, got)
    assert reads == 0 and got.carried.shape == (nk, 36 + 36 + 72 + 50 + 40, ns, ng)
    assert "read as band-sharded chunks of the file, mixed on the devices" in ref.text()
    assert "read as the bands the weight sweep kept (its band-sharded chunks, mixed on the devices there with " \
           "sketch 36,36,72 in about " in got.text() and got.text().endswith("s; the file is not read again)")
    # ... and so are sizes the stage lowered for memory
    ref, got, reads = both(rule, sizes=(16, 16, 32), lowered_from=48)
    same_bands(ref, got)
    assert reads == 0 and got.blocks == ((50, 16, False), (40, 16, False), (80, 32, False))
    # kept with 44, 44 and 88: the left block's first 32 columns; the occupied and empty bands were kept exact
    # (40 <= 44, 80 <= 88) and their combinations are formed on the host
    monkeypatch.setattr(refine_sketch, "SKETCH_KEPT", 44)
    ref, got, reads = both(rule)
    same_bands(ref, got)
    assert reads == 0 and got.carried.shape == (nk, 44 + 40 + 80 + 50 + 40, ns, ng)
    # the real constant: every block of this file is kept exact (64, 64, 128)
    monkeypatch.undo()
    assert refine_sketch.SKETCH_KEPT == 64
    ref, got, reads = both(rule, sweep_kw=dict(k_chunk=2, band_chunk=50))
    same_bands(ref, got)
    assert reads == 0 and "with sketch 64,64,128 in about" in got.text()
    # sizes named on the command line are known before the sweep: kept as they are, nothing to narrow
    for text in ("5,4,7", "0,0,9", "0,0,0"):
        named = SimpleNamespace(refine_sketch=text, refine_step="face", seed=3)
        ref, got, reads = both(named)
        same_bands(ref, got)
        assert reads == 0 and f"with sketch {text} in about" in got.text()
        assert got.carried.shape[1] == ref.carried.shape[1]                    # the same rows: no slack

    # the kept bands cannot serve: the intake reads the file, and the line says why
    monkeypatch.setattr(refine_sketch, "SKETCH_KEPT", 16)
    ref, got, reads = both(rule)                                               # the rule wants 32 of 16 kept
    same_bands(ref, got)
    assert reads > 0 and got.carried.shape == ref.carried.shape
    assert got.text().endswith("read as band-sharded chunks of the file, mixed on the devices (the bands of the "
                               "weight sweep were not used: the left block wants 32 combinations, more than the "
                               "16 kept)")
    monkeypatch.undo()
    ref, got, reads = both(rule, sweep_kw=dict(skip=((28, 56),)))              # a sweep that missed a band chunk
    same_bands(ref, got)
    assert reads > 0 and "were not used: bands [28, 56) of the window were never shown for k rows [0, 1, 2])" \
        in got.text()
    other_seed = SimpleNamespace(refine_sketch=None, refine_step="face", seed=4)
    ref, got, reads = both(rule, kept_args=other_seed)
    same_bands(ref, got)
    assert reads > 0 and "were not used: they were kept for other windows or another seed)" in got.text()
    monkeypatch.setattr(refine_sketch, "KEEP_DEVICE_BYTES", 1 << 16)           # a device allowance the sweep passes
    ref, got, reads = both(rule)
    same_bands(ref, got)
    assert reads > 0 and "were not used: a k chunk of 3 k needs " in got.text()
    monkeypatch.undo()

    # a file whose rows hold the grid's k in another order: the sweep shows file rows (0, 1, 2, ...), the mixer
    # files each under the k it holds, and the bands handed over are again the intake's, with nothing read after
    row_of_k[:] = [4, 0, 5, 2, 1, 3]
    ref, got, reads = both(rule)
    same_bands(ref, got)
    assert reads == 0 and "read as the bands the weight sweep kept" in got.text()
    plain = _Loader(psi, mesh)
    plain.occs = np.repeat([[1.0] * 40 + [0.0] * 80], nk, axis=0)
    in_order = face_bands(rule, plain, plain.symmetry(), mesh, kvecs_full=plain.kvecs(), cells=plain.box_index(),
                          n_points=100, **geometry)
    np.testing.assert_allclose(got.carried[:, :got.n_sketch], in_order.carried[:, :in_order.n_sketch],
                               rtol=1e-12, atol=1e-12)              # the bands of the grid's k, whatever the file order
    del row_of_k[:]

    # nothing is kept, and nothing runs, where the sweep's chunks cannot serve
    wfn = loader()
    keep = lambda args, w=wfn: keep_face_bands(args, w, w.symmetry(), mesh, windows=windows, deck=None)
    with pytest.raises(ValueError, match="GATE refine_options"):
        keep(SimpleNamespace(refine_sketch=None, refine_step="kernel", seed=3))
    bare = keep(SimpleNamespace(seed=3))                                       # no --refine-step: the face step
    assert bare is not None and bare.mixer is not None
    bare.drop()
    assert keep(rule, loader(full=False)) is None                              # each process reads its own k
    assert keep(rule, loader(shuffled=True)) is None
    kept = keep(rule)
    assert kept is not None and kept.sizes == (64, 64, 128) and kept.mixer.host_bytes == nk * 260 * ns * ng * 16
    kept.drop()
    assert kept.mixer is None and kept.take(blocks=[], bands=kept.bands, seed=3, **geometry)[3] == \
        "they were taken before"
    # Sharded exact-band deduplication shrinks 50 left + 40 occ -> 52 unique exact bands (222 -> 224 padded vs 260):
    monkeypatch.setattr(refine_sketch, "KEEP_HOST_BYTES", nk * 260 * ns * ng * 16 - 1)
    dedup_fit = keep(rule)
    assert dedup_fit is not None and dedup_fit.mixer is not None and dedup_fit.mixer.sharded
    assert dedup_fit.mixer.host_bytes == nk * 224 * ns * ng * 16
    dedup_fit.drop()
    monkeypatch.setattr(refine_sketch, "KEEP_HOST_BYTES", nk * 224 * ns * ng * 16 - 1)
    over = keep(rule)                                                          # above the host allowance: no mixer,
    assert over is not None and over.mixer is None                             # and the reason for the line
    assert over.declined == "they would take 0.0 GiB on the host of every process, above the 0 GiB kept"
    assert not wfn.calls                                                       # deciding reads no band
    common = dict(kvecs_full=wfn.kvecs(), cells=wfn.box_index(), n_points=100, **geometry)
    read = face_bands(rule, wfn, wfn.symmetry(), mesh, kept=over, **common)
    assert read.text().endswith("read as band-sharded chunks of the file, mixed on the devices (the bands of the "
                                "weight sweep were not used: they would take 0.0 GiB on the host of every "
                                "process, above the 0 GiB kept)")


def test_where_the_orbitals_come_from():
    from centroid.refine_stage import FACE_GRID_FRACTION, FACE_GRID_MIN_PW, FACE_NUFFT, orbital_route
    assert (FACE_NUFFT, FACE_GRID_FRACTION, FACE_GRID_MIN_PW) == ((6, 1.5), 0.45, 20000)
    nk = 9
    miller = np.zeros((nk, 20000, 3), dtype=np.int32)
    miller[:, 0], miller[:, 1] = (20, -20, 62), (-20, 20, -62)                # |G| bounds (20, 20, 62)
    big = np.ones((nk, 20000), dtype=bool)
    orbitals, text = orbital_route(big, miller, 272, 2, 4, 80e9)              # balanced (k,b)-sharded across 4 devs
    assert orbitals == (6, 1.5)
    assert "interpolated from grids built once; kernel 12 per axis, oversampling 1.5," in text
    orbitals, text = orbital_route(big, miller, 272, 2, 4, 25e9)              # smaller card -> streamed NUFFT (never direct on large n_pw!)
    assert orbitals == (6, 1.5) and "streamed NUFFT grids" in text
    small = big.copy()
    small[:, 19999:] = False                                                  # one plane wave short of the bar
    orbitals, text = orbital_route(small, miller, 272, 2, 4, 80e9)
    assert orbitals == "direct" and "at most 19999 plane waves per k, fewer than 20000" in text
