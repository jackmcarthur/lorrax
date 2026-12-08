"""Stochastic-orbital sketch of the refinement's band blocks (centroid.refine_stage.sketch_plan / apply_sketch).

Pure numpy.  Each of the three blocks (left window, occupied right bands, empty right bands) is replaced by random
orthogonal combinations scaled so that the block's projector is unbiased.  Checked: the layout of the new band axis
and its windows; a block kept exact is copied; a combination count of the block size or zero keeps it; the
combinations are orthogonal with the stated norm and their projector has the exact trace and the right mean over
seeds; one seed gives one sketch; the flag's parser.
"""
import numpy as np
import pytest


def _psi(seed=0, n_band=40, n_s=2, n_g=64):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n_s * n_g, n_band)) + 1j * rng.standard_normal((n_s * n_g, n_band))
    return np.ascontiguousarray(np.linalg.qr(a)[0].T.reshape(n_band, n_s, n_g))      # orthonormal bands


def _projector(rows):
    flat = rows.reshape(rows.shape[0], -1)
    return flat.T @ flat.conj()


def test_layout_windows_and_exact_blocks():
    from centroid.refine_stage import apply_sketch, sketch_plan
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
    # one seed, one sketch; another seed, another
    again = sketch_plan(left, right, n_occ, (0, 4, 8), seed=1)[0]
    np.testing.assert_array_equal(again[2][2], blocks[2][2])
    assert np.abs(sketch_plan(left, right, n_occ, (0, 4, 8), seed=2)[0][2][2] - blocks[2][2]).max() > 1e-3


def test_block_projectors_are_unbiased():
    from centroid.refine_stage import apply_sketch, sketch_plan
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


def test_parser():
    from centroid.refine_stage import parse_sketch
    assert parse_sketch(None) is None and parse_sketch('') is None and parse_sketch('0,0,0') is None
    assert parse_sketch('64,32,128') == (64, 32, 128) and parse_sketch(' 0, 0 ,96') == (0, 0, 96)
    for bad in ('64', '1,2', '1,2,3,4', '8,-1,8'):
        with pytest.raises(ValueError):
            parse_sketch(bad)


def test_only_the_empty_block_shares_the_exact_bands():
    from centroid.refine_stage import apply_sketch, sketch_plan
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


def test_q_sample_keeps_zero_and_the_expectation():
    from centroid.refine_stage import sample_q
    q_all = np.array([[i / 3.0, j / 3.0, 0.0] for i in range(3) for j in range(3)])[::-1].copy()   # q = 0 is last
    idx, w = sample_q(q_all, 0, seed=0)
    assert list(idx) == list(range(9)) and np.all(w == 1.0)
    idx, w = sample_q(q_all, 4, seed=0)
    assert len(idx) == 4 and 8 in idx and w[list(idx).index(8)] == 1.0
    assert abs(w.sum() - 9.0) < 1e-12 and list(idx) == sorted(idx)
    idx1, _ = sample_q(q_all, 1, seed=0)
    assert list(idx1) == [8]
    # expectation over seeds of the weighted indicator is one for every q
    acc = np.zeros(9)
    for seed in range(2000):
        i, ww = sample_q(q_all, 4, seed=seed)
        acc[i] += ww
    assert np.all(np.abs(acc / 2000 - 1.0) < 0.15)


def test_device_mixing_is_the_host_mixing():
    from centroid.refine_stage import apply_sketch, sketch_plan
    rng = np.random.default_rng(5)
    blocks, _, _, _ = sketch_plan((0, 12), (0, 40), 9, (5, 4, 7), seed=3)
    psi = rng.standard_normal((40, 2, 31)) + 1j * rng.standard_normal((40, 2, 31))
    host = apply_sketch(psi, blocks)
    dev = apply_sketch(psi, blocks, on_device=True)
    assert host.shape == dev.shape == (5 + 4 + 7, 2, 31)
    np.testing.assert_allclose(dev, host, rtol=1e-12, atol=1e-12)


def test_sketch_from_a_band_sharded_stash_is_the_host_sketch():
    import jax
    from jax.sharding import Mesh
    from centroid.refine_stage import _sketch_from_stash, apply_sketch, mix_matrix, sketch_plan
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 virtual CPU devices")
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    rng = np.random.default_rng(9)
    nk, ns, ng = 3, 2, 17
    u_lo, u_hi = 2, 45                       # the stash holds bands [2, 45); the refinement hull is [4, 44)
    h0, h1 = 4, 44
    psi = rng.standard_normal((nk, u_hi, ns, ng)) + 1j * rng.standard_normal((nk, u_hi, ns, ng))
    blocks, _, _, _ = sketch_plan((0, 12), (0, 40), 9, (5, 4, 7), seed=3)
    want = np.stack([apply_sketch(psi[k, h0:h1], blocks) for k in range(nk)])
    np.testing.assert_allclose(np.einsum("sb,kbxg->ksxg", mix_matrix(blocks, h1 - h0), psi[:, h0:h1]), want,
                               rtol=1e-12, atol=1e-12)
    chunks, shards = [], {}
    for c0 in range(0, nk, 2):                # k in chunks of 2, bands in chunks of 16 padded to a multiple of 4
        c1 = min(c0 + 2, nk)
        for lo in range(u_lo, u_hi, 16):
            hi = min(lo + 16, u_hi)
            n_pad = -(-(hi - lo) // 4) * 4
            slab = np.zeros((c1 - c0, n_pad, ns, ng), dtype=np.complex128)
            slab[:, :hi - lo] = psi[c0:c1, lo:hi]
            step = n_pad // 4
            chunks.append((c0, c1, lo, hi, tuple((i * step, (i + 1) * step) for i in range(4)), n_pad))
            shards[(c0, lo)] = [slab[:, i * step:(i + 1) * step].copy() for i in range(4)]
    stash = dict(parents=np.arange(nk), union_lo=u_lo, union_hi=u_hi, nspinor=ns, ngkmax=ng,
                 chunks=chunks, shards=shards)
    got = _sketch_from_stash(stash, blocks, h0, h1, nk, mesh)
    assert got.shape == want.shape and not shards
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_face_step_is_the_kernels_objective():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent / "unit"))
    import test_unit_centroid_refine as t
    from centroid.refine_face import value_and_grad_face
    from centroid.refine_objective import value_and_grad
    probe_miller, xi = t.complete_probes()
    exact = t._problem(t.brute_couplings(xi, probe_miller))
    rows = t._general_rows()
    ref = value_and_grad(exact, rows, t.FINE, mesh=t._mesh((1, 1)), use_nufft_psi=False, ibz=False)
    for shape in ((1, 1), (2, 2)):
        mesh = t._mesh(shape)
        got = value_and_grad_face(exact, rows, t.FINE, mesh=mesh, orbitals="direct")
        np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
        assert np.linalg.norm(got.grad - ref.grad) < 1e-10 * np.linalg.norm(ref.grad)
        grid = value_and_grad_face(exact, rows, t.FINE, mesh=mesh, orbitals=(8, 2.0))
        assert abs(grid.value - ref.value) < 1e-11 * ref.value
        assert np.linalg.norm(grid.grad - ref.grad) < 1e-10 * np.linalg.norm(ref.grad)
