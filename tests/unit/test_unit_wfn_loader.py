"""Consolidated LORRAX test suite: ``tests/unit/test_unit_wfn_loader.py``.

Covers: test_wfn_lazy_gvecs, test_wfn_loader_capacity_cpu.
"""

# ==========================================================================
# Source: tests/test_wfn_lazy_gvecs.py
# ==========================================================================
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from ffi import _services
_services.ensure_on_path()
from symmetry_maps import density_symmetry_check as check
from wfn_loader import WfnLoader


def _legacy_digest(loader):
    digest = hashlib.sha256()
    for name in check._STAMP_FIELDS:
        value = np.ascontiguousarray(np.asarray(getattr(loader, name)))
        digest.update(f'{name}|{value.dtype.str}|{value.shape}|'.encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


class _BoundedDataset:
    def __init__(self, dataset):
        self.dataset = dataset
        self.shape, self.dtype = dataset.shape, dataset.dtype
        self.reads = []

    def __array__(self, *args, **kwargs):
        raise AssertionError('whole raw-G materialization is forbidden')

    def __getitem__(self, rows):
        value = self.dataset[rows]
        self.reads.append(value.nbytes)
        assert value.nbytes <= 8 << 20
        return value


def test_streamed_stamp_bytes_match_legacy_and_detect_content_changes(tmp_path):
    path = tmp_path/'raw_g.h5'
    for dtype in ('<i4', '>i4', '<i8', '>i8'):
        with h5py.File(path, 'w') as file:
            raw = (np.arange(800003*3, dtype=np.int64).reshape(-1, 3)-193).astype(dtype)
            dataset = file.create_dataset('gvecs', data=raw)
            values = {name:np.array([1, 3, 7], dtype='>i8') for name in check._STAMP_FIELDS}
            values.update(path=str(path), _gvecs_raw=dataset,
                          energies=np.arange(18, dtype='>f8').reshape(3, 6)[:, ::2],
                          occs=np.array([], dtype='<f8'), alat=np.array(2.5),
                          atom_positions=np.zeros((0, 3), dtype=np.float64))
            loader = SimpleNamespace(**values)
            expected = _legacy_digest(loader)
            assert check._content_digest(loader) == expected
            guarded = _BoundedDataset(dataset)
            loader._gvecs_raw = guarded
            assert check._content_digest(loader) == expected
            assert len(guarded.reads) > 1
            file.flush()
            before_stat = os.stat(path)
            before = check._stamp_identity(loader, 2, 1e-6, 12)
            dataset[0, 0] += 1
            file.flush()
            os.utime(path, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
            after = check._stamp_identity(loader, 2, 1e-6, 12)
            assert before is not None and after is not None
            assert before['content_sha256'] != after['content_sha256']
            assert check._identity_digest(before) != check._identity_digest(after)
            assert {k:v for k,v in before.items() if k != 'content_sha256'} == {
                   k:v for k,v in after.items() if k != 'content_sha256'}


def test_loader_keeps_raw_g_file_backed_and_symmetry_stub_survives_close():
    for fixture in ('fixture_na', 'fixture'):
        path = Path(__file__).parents[1]/'hsuite'/fixture/'WFN.h5'
        with WfnLoader(path, backend='eager') as loader:
            assert isinstance(loader._gvecs_raw, h5py.Dataset)
            assert check._content_digest(loader) == _legacy_digest(loader)
            observed = _BoundedDataset(loader._gvecs_raw)
            loader._gvecs_raw = observed
            loader._parent_g_host_cache = None
            first = loader.get_gvec_nk(0)
            assert loader.get_gvec_nk(0) is first
            assert len(observed.reads) == 1
            if int(loader.nkpts) > 1:
                loader.get_gvec_nk(1)
                loader.get_gvec_nk(0)
                assert len(observed.reads) == 3
            with h5py.File(path) as raw:
                starts = np.concatenate(([0], np.cumsum(np.asarray(loader.ngk))))
                for k in (0, int(loader.nkpts)-1):
                    expected = raw['wfns/gvecs'][starts[k]:starts[k+1]]
                    np.testing.assert_array_equal(loader.get_gvec_nk(k), expected)
            sym = loader.symmetry()
            kpoints = np.asarray(sym.unfolded_kpts).copy()
        assert loader._parent_g_host_cache is None
        np.testing.assert_array_equal(sym.unfolded_kpts, kpoints)


# ==========================================================================
# Source: tests/test_wfn_loader_capacity_cpu.py
# ==========================================================================
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('stream', [False, True])
def test_centroid_scan_respects_current_and_certified_room(monkeypatch, stream):
    from common import gpu_utils, wfn_transforms as owner
    from lxkit import memory
    from runtime.tiles import TILE_BYTES
    monkeypatch.setattr(gpu_utils, 'device_budget_bytes', lambda: None)
    room = [512 << 20]
    monkeypatch.setattr(memory, 'room', lambda **_k: room[0])
    memory.set_budget(1 << 30)
    ns, nr, copies, persistent = 4, 32768, 3, 32 << 20
    row = ns * nr * 16 * copies
    def choose(cert):
        return owner._centroid_fft_scan_chunk(128, 'ibz', cert, 4, nr, 32,
                                              ns, copies, persistent, False, stream)
    broad = choose(1 << 30)
    assert broad * row <= min(TILE_BYTES, room[0] - persistent)
    room[0] = persistent + 3 * row
    tighter = choose(1 << 30)
    assert tighter == 3 < broad
    # An explicitly smaller certificate remains an upper bound even with more live room.
    room[0] = 1 << 30
    assert choose(persistent + 2 * row) == 2
    room[0] = 0
    with pytest.warns(RuntimeWarning, match='over budget'):
        assert choose(1 << 30) == 1


def test_centroid_borrowed_gflat_is_already_in_room():
    from common.wfn_transforms import _centroid_resident_bytes
    mesh = SimpleNamespace(shape={'x': 2, 'y': 3}, axis_names=('x', 'y'))
    kwargs = dict(band_tile=24, bispinor=True, k_tile=2,
        loader=SimpleNamespace(ngkmax=17, nspinor=2, nkpts=3), max_parent_star=4,
        mesh_xy=mesh, n_rmu=11, n_rmu_padded=12, n_rtot=4096,
        nb_accum=24, nb_total=23, nk_accum=3, nk_tot=8, nspinor=4,
        p_band=6, parent_stream_active=True, return_parents=True, stream_tiles=True)
    own = _centroid_resident_bytes(psi_G_flat=None, **kwargs)
    borrowed = _centroid_resident_bytes(psi_G_flat=object(), **kwargs)
    assert own[:2] == borrowed[:2]
    assert own[2] > borrowed[2] > 0
    # New X/Y output and tile faces survive in both figures; only the new G-flat,
    # raw-parent/star and request phase storage is omitted for an existing operand.
    without_parent = _centroid_resident_bytes(
        psi_G_flat=object(), **dict(kwargs, return_parents=False))
    assert without_parent[2] < borrowed[2]


# ==========================================================================
# Source: tests/test_wfn_fft_scan_reference.py (CPU unit test)
# ==========================================================================
def test_flat_box_indices_preserve_large_offsets():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from common.wfn_transforms import _box_kernel, _flat_box_indices

    with jax.enable_x64():
        huge = jnp.array([[0, 1_500_000_000], [1_499_999_999, 1_500_000_000]],
                         dtype=jnp.int32)
        wide = jax.jit(lambda x: _flat_box_indices(x, 1_500_000_000))(huge)
        np.testing.assert_array_equal(wide, [[0, 1_500_000_000], [3_000_000_000, 3_000_000_001]])
        assert wide.dtype == jnp.int64
        clipped = jax.jit(lambda i: jnp.take(jnp.array([11, 17]), i, mode='clip'))(
            jnp.array([3_000_000_001], dtype=jnp.int64))
        np.testing.assert_array_equal(clipped, [17])
        inverse = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
        ordinary = _flat_box_indices(inverse, 3)
        np.testing.assert_array_equal(ordinary, [[0, 1], [6, 7]])
        assert ordinary.dtype == jnp.int32
        for ngk, dtype in ((1_073_741_823, jnp.int32), (1_073_741_824, jnp.int64)):
            boundary = _flat_box_indices(jnp.full((2, 2), ngk, jnp.int32), ngk)
            np.testing.assert_array_equal(boundary, [[ngk, ngk], [2 * ngk + 1, 2 * ngk + 1]])
            assert boundary.dtype == dtype
        # Independent sparse scatter checks the actual ordinary box gather.
        psi = np.arange(2 * 2 * 2 * 3).reshape(2, 2, 2, 3).astype(np.complex128)
        sphere = np.array([[0, 2, 5], [1, 3, 4]], dtype=np.int32)
        expected = np.zeros((2, 2, 2, 6), dtype=np.complex128)
        for k in range(2):
            for g, cell in enumerate(sphere[k]):
                expected[k, :, :, cell] = psi[k, :, :, g]
        actual = jax.jit(lambda x, i: _box_kernel(x, i, fft_grid=(2, 3, 1)))(
            jnp.asarray(psi), jnp.asarray(sphere))
        np.testing.assert_array_equal(actual, expected.reshape(2, 2, 2, 2, 3, 1))


def test_wfn_loader_del_never_calls_collective_slab_io_close():
    """GC finalizer __del__ must only close rank-local HDF5 and warn if _slab_io was leaked."""
    import warnings

    path = Path(__file__).parents[1] / 'hsuite' / 'fixture_na' / 'WFN.h5'
    loader = WfnLoader(path, backend='eager')
    # Touch _file so a real local handle is open, and attach a sentinel collective _slab_io.
    _ = loader._file
    closed = []

    class _CollectiveSentinel:
        def close(self):
            closed.append(True)
            raise AssertionError("collective _slab_io.close() must NEVER be called from __del__")

    loader._slab_io = _CollectiveSentinel()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loader.__del__()
    assert closed == []
    assert any(issubclass(w.category, ResourceWarning) and "SlabIO" in str(w.message)
               for w in caught), [str(w.message) for w in caught]
    assert loader._file_handle is None
    assert loader._gvecs_cache == {} and loader._ngk_valid_cache == {}
    loader._slab_io = None


def test_wfn_loader_refuses_stochastic_pseudobands(tmp_path):
    """WfnLoader refuses non-unit-norm BerkeleyGW stochastic pseudobands at load."""
    import shutil
    import h5py

    src = Path(__file__).parents[1] / "hsuite" / "fixture_na" / "WFN.h5"

    # 1. Exact unit-norm WFN loads cleanly.
    exact = tmp_path / "WFN_exact.h5"
    shutil.copy2(src, exact)
    with WfnLoader(exact, backend="eager") as w:
        assert w.nbands >= 4

    # 2. BGW-style pseudobands (unit norm on band 0, norm >= 2 on upper bands) refused.
    pb = tmp_path / "WFN_pb.h5"
    shutil.copy2(src, pb)
    with h5py.File(pb, "r+") as f:
        nb = int(f["wfns/coeffs"].shape[0])
        ng0 = int(f["mf_header/kpoints/ngk"][0])
        f["wfns/coeffs"][nb // 2 :, :, :ng0, :] *= 2.0  # norm^2 = 4.0
    with pytest.raises(ValueError, match="GATE wfn_pseudobands_unsupported"):
        WfnLoader(pb, backend="eager")

    # 3. BGW-style pseudobands with 2 exact spare bands appended at the top still refused.
    pb_spare = tmp_path / "WFN_pb_spare.h5"
    shutil.copy2(src, pb_spare)
    with h5py.File(pb_spare, "r+") as f:
        nb = int(f["wfns/coeffs"].shape[0])
        ng0 = int(f["mf_header/kpoints/ngk"][0])
        f["wfns/coeffs"][nb // 2 : max(nb // 2 + 1, nb - 2), :, :ng0, :] *= 1.5  # norm^2 = 2.25
    with pytest.raises(ValueError, match="GATE wfn_pseudobands_unsupported"):
        WfnLoader(pb_spare, backend="eager")

    # 4. Synthetic unnormalized fixture (all bands scaled together, band 0 norm != 1) is NOT refused.
    unnorm = tmp_path / "WFN_unnorm.h5"
    shutil.copy2(src, unnorm)
    with h5py.File(unnorm, "r+") as f:
        ng0 = int(f["mf_header/kpoints/ngk"][0])
        f["wfns/coeffs"][:, :, :ng0, :] *= 3.0  # band 0 norm^2 = 9.0
    with WfnLoader(unnorm, backend="eager") as w:
        assert w.nbands >= 4

