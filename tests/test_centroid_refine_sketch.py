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

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))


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
    """The draw of a block is made column by column from the block's own generator, so the mixing rows at K are
    the first K of those at any K' > K, rescaled by sqrt(K' / K), and do not depend on the other blocks' sizes."""
    from centroid.refine_sketch import block_mix, sketch_plan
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


def test_parser_and_the_rule():
    from centroid.refine_sketch import default_sketch, fitted_sketch, parse_sketch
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
    import test_centroid_coulomb_refine as t
    from centroid import refine_face
    from centroid.refine_face import value_and_grad_face
    from centroid.refine_objective import RefineProblem, value_and_grad
    from centroid.refine_sketch import apply_sketch, carried_rows, exact_bands, sketch_plan
    s = t._system()
    probe_miller, xi = t.complete_probes()
    c = t.brute_couplings(xi, probe_miller)
    original = t._problem(c)
    rows = t._general_rows()
    ref = value_and_grad(original, rows, t.FINE, mesh=t._mesh((1, 1)), use_nufft_psi=False, ibz=False)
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
    tiny = 1e-12 * ref.band_caps[..., 0].max()
    for shape in ((1, 1), (2, 2)):
        for orbitals in ("direct", (8, 2.0)):
            got = value_and_grad_face(sketched, rows, t.FINE, mesh=t._mesh(shape), orbitals=orbitals)
            np.testing.assert_allclose([got.value, got.j_v, got.j_x], [ref.value, ref.j_v, ref.j_x], rtol=1e-11)
            assert np.linalg.norm(got.grad - ref.grad) < 1e-10 * np.linalg.norm(ref.grad)
            sums = refine_face.exchange_sums_face(sketched, exact, rows, t.FINE, mesh=t._mesh(shape),
                                                  orbitals=orbitals)
            np.testing.assert_allclose(sums.band_caps, ref.band_caps, rtol=1e-10, atol=tiny)
        refine_face.release()


# ── the stage's intake (refine_stage.face_bands) against a stand-in loader ───────────────────────────────────────────
class _Loader:
    """The calls of ``WfnLoader`` the intake makes, over full-zone wavefunctions ``psi (n_k, n_band, n_s, n_G)``.

    ``full``: the file stores every full-zone k as its own raw row (identity operation).  Otherwise the file is
    symmetry-reduced (half as many raw rows) and only the loader's unfolding serves a full-zone k.  ``shuffled``:
    the tables say "full grid" but the raw G lists are not the full-zone ones."""

    def __init__(self, psi, mesh, *, full=True, shuffled=False):
        self.psi, self.mesh, self.full, self.shuffled = psi, mesh, full, shuffled
        nk = psi.shape[0]
        self.nkpts = nk if full else nk // 2
        self.nspinor, self.ngkmax = psi.shape[2], psi.shape[3]
        self._kvecs = np.arange(3 * nk, dtype=np.float64).reshape(nk, 3) / (3 * nk)
        self._cells = np.arange(nk * self.ngkmax, dtype=np.int32).reshape(nk, self.ngkmax)
        self.calls = []

    def symmetry(self):
        from types import SimpleNamespace
        nk = self.psi.shape[0]
        if self.full:
            return SimpleNamespace(irr_idx_k=np.arange(nk), sym_idx_k=np.zeros(nk, dtype=np.int64))
        return SimpleNamespace(irr_idx_k=np.arange(nk) // 2, sym_idx_k=np.arange(nk) % 2)

    def _rows(self, k):
        from wfn_loader import IBZRows
        return list(k.rows) if isinstance(k, IBZRows) else None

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
    from centroid.refine_stage import face_bands, file_holds_full_grid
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
    for kind, kw in (("full", {}), ("reduced", dict(full=False)), ("shuffled", dict(shuffled=True))):
        wfn = _Loader(psi, mesh, **kw)
        sym = wfn.symmetry()
        assert file_holds_full_grid(wfn, sym, wfn.kvecs(), wfn.box_index()) == (kind == "full")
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
        assert kinds == ({"load"} if kind == "full" else {"local"})
        assert all(4 <= c[1] < c[2] <= 47 for c in wfn.calls)                        # only the hull is ever read
        if kind == "full":
            assert "band-sharded chunks of the file" in got.text()
        else:
            assert sorted(c[3][0] for c in wfn.calls) == list(range(nk)) and "its own k" in got.text()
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


def test_where_the_orbitals_come_from():
    from centroid.refine_stage import FACE_GRID_FRACTION, FACE_GRID_MIN_PW, FACE_NUFFT, orbital_route
    assert (FACE_NUFFT, FACE_GRID_FRACTION, FACE_GRID_MIN_PW) == ((4, 1.5), 0.45, 20000)
    nk = 9
    miller = np.zeros((nk, 20000, 3), dtype=np.int32)
    miller[:, 0], miller[:, 1] = (20, -20, 62), (-20, 20, -62)                # |G| bounds (20, 20, 62): grid 64 64 192
    big = np.ones((nk, 20000), dtype=bool)
    orbitals, text = orbital_route(big, miller, 272, 2, 4, 80e9)              # 3 k per device, 544 channels
    assert orbitals == (4, 1.5)
    assert text.startswith("  [refine] orbitals at the points: interpolated from grids built once; kernel 8 per "
                           "axis, oversampling 1.5, grid (64, 64, 192), 19.1 GiB per device against 33.5 allowed")
    orbitals, text = orbital_route(big, miller, 272, 2, 4, 40e9)              # the same grids on a 40 GB card
    assert orbitals == "direct" and "the grids do NOT fit" in text and "plane-wave sum" in text
    small = big.copy()
    small[:, 19999:] = False                                                  # one plane wave short of the bar
    orbitals, text = orbital_route(small, miller, 272, 2, 4, 80e9)
    assert orbitals == "direct" and "at most 19999 plane waves per k, fewer than 20000" in text
